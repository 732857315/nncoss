//! 带因果状态的深度可分离一维卷积（Causal Depthwise Conv1d）。
//!
//! 统一服务于线性注意力（如 Gated DeltaNet，`dilation = 1`）与局部词法卷积（如 PLE 短卷积，
//! `dilation = ngram_size`）：批处理 prefill 与逐 token 增量 decode 在同一套数学定义下逐位一致。

use nncoss_core::pool::parallel_chunks_mut;

use super::Activation;
use crate::device::{Array, Param};
#[cfg(nncoss_gpu)]
use crate::device::{gpu_error, optional_on};
use crate::weights::Scope;

/// 因果深度卷积的增量历史状态：保存最近 `(kernel_size - 1) * dilation` 个时间步，
/// 布局为时间主序 `[state_len][channels]`。
#[derive(Debug, Clone)]
pub struct CausalConvState {
    channels: usize,
    state_len: usize,
    data: Vec<f32>,
    // 历史是不可变显存数组的最后 state_len 行。快照共享窗口，下次直接从尾部取数。
    #[cfg(nncoss_gpu)]
    history_gpu: Option<crate::device::DeviceArray>,
}

impl CausalConvState {
    pub fn new(channels: usize, kernel_size: usize, dilation: usize) -> Self {
        let state_len = kernel_size.saturating_sub(1) * dilation;
        Self {
            channels,
            state_len,
            data: vec![0.0; state_len * channels],
            #[cfg(nncoss_gpu)]
            history_gpu: None,
        }
    }

    pub fn reset(&mut self) {
        self.data.clear();
        self.data.resize(self.channels * self.state_len, 0.0);
        #[cfg(nncoss_gpu)]
        {
            self.history_gpu = None;
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn state_len(&self) -> usize {
        self.state_len
    }

    /// 主机历史。使用驻留接口后先调用 [`Self::sync_host`]，常规 `run` 自动同步。
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// 将驻留历史移交主机。只有从 GPU 切换至 CPU 或显式读取时才需要同步。
    pub fn sync_host(&mut self) -> Result<(), String> {
        #[cfg(nncoss_gpu)]
        if let Some(history) = &self.history_gpu {
            let n = self.channels * self.state_len;
            let tail = history
                .context()
                .slice(history, history.len() - n, n)
                .map_err(gpu_error)?;
            self.data = tail.download().map_err(gpu_error)?;
            self.history_gpu = None;
        }
        Ok(())
    }
}

/// 因果深度可分离一维卷积：`groups = channels`，权重形状 `[channels, kernel_size]`。
#[derive(Debug, Clone)]
pub struct CausalDepthwiseConv1d {
    /// 权重按 `[channels][kernel_size]` 存放（CPU 缓存友好布局）。
    weight: Vec<f32>,
    /// 转置权重 `[kernel_size][channels]`，供 GPU `nn_depthwise1d` 复用。
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    weight_gpu: Param,
    bias: Option<Param>,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    activation: Activation,
}

impl CausalDepthwiseConv1d {
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        channels: usize,
        kernel_size: usize,
        dilation: usize,
        activation: Activation,
    ) -> Result<Self, String> {
        if channels == 0 || kernel_size == 0 || dilation == 0 {
            return Err("CausalDepthwiseConv1d 的通道数、卷积核与膨胀率必须大于 0".into());
        }
        if weight.len() != channels * kernel_size {
            return Err(format!(
                "CausalDepthwiseConv1d 权重长度 {} 与 {channels}×{kernel_size} 不符",
                weight.len()
            ));
        }
        if bias.as_ref().is_some_and(|b| b.len() != channels) {
            return Err("CausalDepthwiseConv1d 偏置长度与通道数不符".into());
        }
        let mut weight_t = vec![0.0f32; channels * kernel_size];
        for ch in 0..channels {
            for k in 0..kernel_size {
                weight_t[k * channels + ch] = weight[ch * kernel_size + k];
            }
        }
        Ok(Self {
            weight,
            weight_gpu: Param::from(weight_t),
            bias: bias.map(Param::from),
            channels,
            kernel_size,
            dilation,
            activation,
        })
    }

    /// 读 `{name}.weight`（形状 `[channels, 1, kernel_size]` 或 `[channels, kernel_size]`）
    /// 与可选的 `{name}.bias`。
    pub fn load(
        scope: &Scope,
        name: &str,
        dilation: usize,
        activation: Activation,
    ) -> Result<Self, String> {
        let tensor = scope.load(&format!("{name}.weight"))?;
        let (channels, kernel_size) = match tensor.shape.as_slice() {
            [c, 1, k] | [c, k] => (*c, *k),
            other => {
                return Err(format!(
                    "{} 的形状 {other:?} 不是深度可分离一维卷积",
                    scope.name(&format!("{name}.weight"))
                ));
            }
        };
        let bias = scope.optional(&format!("{name}.bias"), &[channels])?;
        Self::new(
            tensor.data,
            bias,
            channels,
            kernel_size,
            dilation,
            activation,
        )
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    pub fn dilation(&self) -> usize {
        self.dilation
    }

    pub fn new_state(&self) -> CausalConvState {
        CausalConvState::new(self.channels, self.kernel_size, self.dilation)
    }

    /// 对 `[seq_len][channels]` 执行因果卷积，并在给定 `state` 时原地更新历史窗口。
    pub fn forward(
        &self,
        input: &[f32],
        mut state: Option<&mut CausalConvState>,
    ) -> Result<Vec<f32>, String> {
        let c = self.channels;
        if !input.len().is_multiple_of(c) {
            return Err(format!(
                "CausalDepthwiseConv1d 输入长度 {} 不能整除通道数 {c}",
                input.len()
            ));
        }
        let seq_len = input.len() / c;
        let state_len = (self.kernel_size - 1) * self.dilation;
        if let Some(ref s) = state
            && (s.channels != c || s.state_len != state_len)
        {
            return Err(format!(
                "CausalDepthwiseConv1d 状态尺寸 ({}, {}) 与层要求 ({c}, {state_len}) 不符",
                s.channels, s.state_len
            ));
        }
        if seq_len == 0 {
            return Ok(Vec::new());
        }

        if let Some(history) = state.as_deref_mut() {
            history.sync_host()?;
        }
        // 拼接 `[历史状态; 当前输入]`，使得输出时刻 t 的第 k 个采样点精确落在 `t + k * dilation`。
        let history_slice: &[f32] = match &state {
            Some(s) => &s.data,
            None => &[],
        };
        let total_steps = state_len + seq_len;
        let mut combined = vec![0.0f32; total_steps * c];
        if !history_slice.is_empty() {
            combined[..state_len * c].copy_from_slice(history_slice);
        }
        combined[state_len * c..].copy_from_slice(input);

        let k_size = self.kernel_size;
        let dilation = self.dilation;
        let weight = &self.weight;
        let bias = self.bias.as_deref();
        let activation = self.activation;

        let mut output = vec![0.0f32; seq_len * c];
        parallel_chunks_mut(&mut output, c, c * k_size, &|t, out_row| {
            for ch in 0..c {
                let w_row = &weight[ch * k_size..(ch + 1) * k_size];
                let mut sum = bias.map_or(0.0, |b| b[ch]);
                for (k, &wk) in w_row.iter().enumerate() {
                    sum += wk * combined[(t + k * dilation) * c + ch];
                }
                out_row[ch] = activation.apply_one(sum);
            }
        });

        if let Some(s) = state
            && state_len > 0
        {
            let tail_start = (total_steps - state_len) * c;
            s.data.copy_from_slice(&combined[tail_start..]);
        }
        Ok(output)
    }

    /// 在 `input` 所在的设备上执行（GPU 复用 `nn_depthwise1d` 与激活内核，与 CPU 逐位一致）。
    pub fn run(&self, input: &Array, state: Option<&mut CausalConvState>) -> Result<Array, String> {
        self.run_inner(input, state, false)
    }

    /// 增量推理路径，历史窗口跟随输入设备，避免每层、每步读回。
    #[cfg(nncoss_gpu)]
    pub(crate) fn run_gpu_resident(
        &self,
        input: &Array,
        state: &mut CausalConvState,
    ) -> Result<Array, String> {
        self.run_inner(input, Some(state), true)
    }

    fn run_inner(
        &self,
        input: &Array,
        #[cfg_attr(not(nncoss_gpu), allow(unused_mut))] mut state: Option<&mut CausalConvState>,
        #[cfg_attr(not(nncoss_gpu), allow(unused_variables))] resident: bool,
    ) -> Result<Array, String> {
        match input {
            Array::Host(x) => self.forward(x, state).map(Array::Host),
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let c = self.channels;
                if !x.len().is_multiple_of(c) {
                    return Err(format!(
                        "CausalDepthwiseConv1d 输入长度 {} 不能整除通道数 {c}",
                        x.len()
                    ));
                }
                let seq_len = x.len() / c;
                let state_len = (self.kernel_size - 1) * self.dilation;
                if let Some(ref s) = state
                    && (s.channels != c || s.state_len != state_len)
                {
                    return Err(format!(
                        "CausalDepthwiseConv1d 状态尺寸 ({}, {}) 与层要求 ({c}, {state_len}) 不符",
                        s.channels, s.state_len
                    ));
                }
                let context = x.context();
                if seq_len == 0 {
                    return context.upload(&[]).map(Array::Gpu).map_err(gpu_error);
                }
                let n = state_len * c;
                let combined = if n > 0 {
                    if let Some(s) = state.as_deref_mut()
                        && let Some(old) = &s.history_gpu
                        && old.context().id() != context.id()
                    {
                        s.sync_host()?;
                    }
                    // 整段写满后才交给卷积核。历史首次使用或从 CPU 切换时直接
                    // 上传到前缀，后续只复制旧窗口末尾的有效行，不再额外切片。
                    let combined = context
                        .workspace(n.checked_add(x.len()).ok_or("卷积输入长度溢出")?)
                        .map_err(gpu_error)?;
                    if let Some(old) = state.as_ref().and_then(|s| s.history_gpu.as_ref()) {
                        context
                            .copy_range(old, old.len() - n, &combined, 0, n)
                            .map_err(gpu_error)?;
                    } else {
                        let zero;
                        let prefix = match &state {
                            Some(s) => &s.data,
                            None => {
                                zero = vec![0.0; n];
                                &zero
                            }
                        };
                        if prefix.len() != n {
                            return Err("因果卷积主机前缀长度与窗口不符".into());
                        }
                        context
                            .upload_segments_into(&combined, &[(0, nncoss_gpu::bytes_of(prefix))])
                            .map_err(gpu_error)?;
                    }
                    context
                        .copy_range(x, 0, &combined, n, x.len())
                        .map_err(gpu_error)?;
                    combined
                } else {
                    x.clone()
                };
                let conv = context
                    .depthwise1d(
                        &combined,
                        &self.weight_gpu.on(context)?,
                        optional_on(self.bias.as_ref(), context)?.as_ref(),
                        (state_len + seq_len, c, self.kernel_size),
                        (1, self.dilation, 0),
                        seq_len,
                    )
                    .map_err(gpu_error)?;
                let out = self.activation.run(Array::Gpu(conv))?;
                if let Some(s) = state
                    && n > 0
                {
                    // 单步复用 combined，大批预填充只保留末尾窗口，避免整段常驻。
                    // x 是内部投影或归一化的只读结果，历史保留不超过两倍窗口。
                    let history = if x.len() < n {
                        combined
                    } else if x.len() - n <= n {
                        x.clone()
                    } else {
                        context.slice(x, x.len() - n, n).map_err(gpu_error)?
                    };
                    s.history_gpu = Some(history);
                    s.data = Vec::new();
                    if !resident {
                        s.sync_host()?;
                    }
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    #[cfg(nncoss_gpu)]
    #[test]
    fn gpu_history_can_fork_reset_and_switch_devices() {
        let gpu = match crate::device::Device::gpu() {
            Ok(gpu) => gpu,
            Err(err) => {
                assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{err}");
                return;
            }
        };
        for dilation in [1, 3] {
            let channels = 8;
            let conv = CausalDepthwiseConv1d::new(
                test_values(channels * 4, 71),
                Some(test_values(channels, 72)),
                channels,
                4,
                dilation,
                Activation::Identity,
            )
            .unwrap();
            let mut expected = conv.new_state();
            let mut actual = conv.new_state();
            let window = actual.state_len();
            let words = window * channels;
            // 从非零 CPU 历史切到 GPU，再依次经过大批预填充、单步与完整窗口。
            let seed = test_values(channels, 73);
            conv.forward(&seed, Some(&mut expected)).unwrap();
            conv.forward(&seed, Some(&mut actual)).unwrap();
            for n in [2 * window + 1, 1, window, 1] {
                let data = test_values(n * channels, n as u32);
                let cpu = conv.forward(&data, Some(&mut expected)).unwrap();
                let out = conv
                    .run_gpu_resident(&gpu.array(data).unwrap(), &mut actual)
                    .unwrap()
                    .into_vec()
                    .unwrap();
                assert_close(&cpu, &out, if gpu.bit_exact() { 0.0 } else { 1e-5 });
                assert!(actual.data.is_empty());
                let resident = actual.history_gpu.as_ref().unwrap();
                assert!((words..=2 * words).contains(&resident.len()));
            }
            let mut fork = actual.clone();
            let next = gpu.array(test_values(channels, 99)).unwrap();
            conv.run_gpu_resident(&next, &mut actual).unwrap();
            fork.sync_host().unwrap();
            assert_eq!(fork.as_slice(), expected.as_slice());
            actual.reset();
            assert_eq!(actual.as_slice(), vec![0.0; words]);
            assert!(actual.history_gpu.is_none());
            let next = test_values(channels, 100);
            assert_eq!(
                conv.forward(&next, Some(&mut fork)).unwrap(),
                conv.forward(&next, Some(&mut expected)).unwrap()
            );
        }
    }

    #[test]
    fn prefill_matches_incremental_decode_for_unit_and_dilated_conv() {
        for (dilation, act) in [
            (1, Activation::Silu),
            (3, Activation::Silu),
            (2, Activation::Identity),
        ] {
            let channels = 6;
            let kernel = 4;
            let seq = 11;
            let weight = test_values(channels * kernel, 17 + dilation as u32);
            let bias = Some(test_values(channels, 31));
            let conv =
                CausalDepthwiseConv1d::new(weight, bias, channels, kernel, dilation, act).unwrap();
            let input = test_values(seq * channels, 53);

            let mut full_state = conv.new_state();
            let full = conv.forward(&input, Some(&mut full_state)).unwrap();

            let mut step_state = conv.new_state();
            let mut stepped = Vec::with_capacity(input.len());
            for t in 0..seq {
                let token = &input[t * channels..(t + 1) * channels];
                stepped.extend(conv.forward(token, Some(&mut step_state)).unwrap());
            }

            assert_eq!(full.len(), stepped.len());
            for (a, b) in full.iter().zip(&stepped) {
                assert_eq!(a.to_bits(), b.to_bits(), "dilation={dilation} 逐位不同");
            }
            assert_close(full_state.as_slice(), step_state.as_slice(), 0.0);
        }
    }
}
