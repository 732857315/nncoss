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
}

impl CausalConvState {
    pub fn new(channels: usize, kernel_size: usize, dilation: usize) -> Self {
        let state_len = kernel_size.saturating_sub(1) * dilation;
        Self {
            channels,
            state_len,
            data: vec![0.0; state_len * channels],
        }
    }

    pub fn reset(&mut self) {
        self.data.fill(0.0);
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn state_len(&self) -> usize {
        self.state_len
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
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
        state: Option<&mut CausalConvState>,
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
                let combined = if state_len > 0 {
                    let prefix = match &state {
                        Some(s) => context.upload(&s.data).map_err(gpu_error)?,
                        None => context
                            .upload(&vec![0.0f32; state_len * c])
                            .map_err(gpu_error)?,
                    };
                    context.concat(&[&prefix, x]).map_err(gpu_error)?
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
                    && state_len > 0
                {
                    let tail = context
                        .slice(&combined, seq_len * c, state_len * c)
                        .map_err(gpu_error)?;
                    s.data = tail.download().map_err(gpu_error)?;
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
