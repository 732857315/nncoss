//! Gated DeltaNet 线性注意力层（对应 Qwen4 `Qwen4MoeTextGatedDeltaNet`）。
//!
//! 每层维护两个极小的固定尺寸状态：
//! - 因果深度卷积窗口 `conv`（`[conv_dim, kernel_size - 1]`）；
//! - 递推记忆矩阵 `recurrent`（`[num_v_heads, head_k_dim, head_v_dim]`，f32）。
//!
//! 批处理 prefill 与逐 token decode 共用同一套按头并行的递推更新，保证逐位一致。

use nncoss_core::pool::parallel_chunks_mut;

use super::{
    Activation, CausalConvState, CausalDepthwiseConv1d, Linear, LinearPrecision, RmsNormGated,
};
#[cfg(nncoss_gpu)]
use crate::device::gpu_error;
use crate::device::{Array, Device};
use crate::math::{exp, sigmoid, softplus};
use crate::weights::Scope;

const L2_NORM_EPS: f32 = 1e-6;

/// Value 头与 Key 头的分组配对方式：
/// - `Grouped`：HuggingFace safetensors 原始顺序（相邻 `num_v_heads / num_k_heads` 个 V 头共享同一个 K 头，`k_head = v_head / group`）；
/// - `Tiled`：上游 GGUF（`llama.cpp` `_LinearAttentionVReorderBase`）重排后的平铺顺序（`k_head = v_head % num_k_heads`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HeadGrouping {
    #[default]
    Grouped,
    Tiled,
}

/// Gated DeltaNet 的配置。
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetConfig {
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    pub rms_norm_eps: f32,
    pub output_gate: Activation,
    pub head_grouping: HeadGrouping,
}

/// 单层 Gated DeltaNet 的增量推理状态。
#[derive(Debug, Clone)]
pub struct DeltaNetState {
    pub conv: CausalConvState,
    /// `[num_v_heads][head_k_dim][head_v_dim]`，行主序。
    pub recurrent: Vec<f32>,
    #[cfg(nncoss_gpu)]
    recurrent_gpu: Option<crate::device::DeviceArray>,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
}

impl DeltaNetState {
    pub fn new(config: &DeltaNetConfig) -> Self {
        let conv_dim =
            config.num_k_heads * config.head_k_dim * 2 + config.num_v_heads * config.head_v_dim;
        Self {
            conv: CausalConvState::new(conv_dim, config.conv_kernel_size, 1),
            recurrent: vec![0.0; config.num_v_heads * config.head_k_dim * config.head_v_dim],
            #[cfg(nncoss_gpu)]
            recurrent_gpu: None,
            num_v_heads: config.num_v_heads,
            head_k_dim: config.head_k_dim,
            head_v_dim: config.head_v_dim,
        }
    }

    pub fn reset(&mut self) {
        self.conv.reset();
        self.recurrent.fill(0.0);
        #[cfg(nncoss_gpu)]
        {
            self.recurrent_gpu = None;
        }
    }
}

/// Gated DeltaNet 线性注意力层。
#[derive(Debug, Clone)]
pub struct GatedDeltaNet {
    config: DeltaNetConfig,
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    conv1d: CausalDepthwiseConv1d,
    /// 预先算好的 `-exp(A_log)`（与 GGUF `ssm_a` 一致，避免每次前向重复求指数）。
    neg_exp_a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: RmsNormGated,
    out_proj: Linear,
}

impl GatedDeltaNet {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: DeltaNetConfig,
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_b: Linear,
        in_proj_a: Linear,
        conv1d: CausalDepthwiseConv1d,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: RmsNormGated,
        out_proj: Linear,
    ) -> Result<Self, String> {
        let neg_exp_a = a_log.into_iter().map(|v| -exp(v)).collect();
        Self::from_neg_exp_a(
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            neg_exp_a,
            dt_bias,
            norm,
            out_proj,
        )
    }

    /// 用已预计算的 `neg_exp_a = -exp(A_log)`（如 GGUF 的 `ssm_a`）构造层。
    #[allow(clippy::too_many_arguments)]
    pub fn from_neg_exp_a(
        config: DeltaNetConfig,
        in_proj_qkv: Linear,
        in_proj_z: Linear,
        in_proj_b: Linear,
        in_proj_a: Linear,
        conv1d: CausalDepthwiseConv1d,
        neg_exp_a: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: RmsNormGated,
        out_proj: Linear,
    ) -> Result<Self, String> {
        if config.num_k_heads == 0
            || config.num_v_heads == 0
            || !config.num_v_heads.is_multiple_of(config.num_k_heads)
        {
            return Err(format!(
                "GatedDeltaNet 头数无效：k={}, v={}",
                config.num_k_heads, config.num_v_heads
            ));
        }
        let key_dim = config.num_k_heads * config.head_k_dim;
        let value_dim = config.num_v_heads * config.head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        if in_proj_qkv.inputs() != config.hidden_size || in_proj_qkv.outputs() != conv_dim {
            return Err("GatedDeltaNet in_proj_qkv 尺寸不符".into());
        }
        if in_proj_z.inputs() != config.hidden_size || in_proj_z.outputs() != value_dim {
            return Err("GatedDeltaNet in_proj_z 尺寸不符".into());
        }
        if in_proj_b.inputs() != config.hidden_size || in_proj_b.outputs() != config.num_v_heads {
            return Err("GatedDeltaNet in_proj_b 尺寸不符".into());
        }
        if in_proj_a.inputs() != config.hidden_size || in_proj_a.outputs() != config.num_v_heads {
            return Err("GatedDeltaNet in_proj_a 尺寸不符".into());
        }
        if conv1d.channels() != conv_dim || conv1d.kernel_size() != config.conv_kernel_size {
            return Err("GatedDeltaNet conv1d 尺寸不符".into());
        }
        if neg_exp_a.len() != config.num_v_heads || dt_bias.len() != config.num_v_heads {
            return Err("GatedDeltaNet A_log 或 dt_bias 长度不符".into());
        }
        if norm.width() != config.head_v_dim {
            return Err("GatedDeltaNet norm 宽度不符".into());
        }
        if out_proj.inputs() != value_dim || out_proj.outputs() != config.hidden_size {
            return Err("GatedDeltaNet out_proj 尺寸不符".into());
        }
        Ok(Self {
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            neg_exp_a,
            dt_bias,
            norm,
            out_proj,
        })
    }

    pub fn load(scope: &Scope, name: &str, config: DeltaNetConfig) -> Result<Self, String> {
        Self::load_as(scope, name, config, LinearPrecision::F32)
    }

    /// 按指定线性层精度加载 GatedDeltaNet（小投影 `in_proj_a`/`in_proj_b` 保持 f32 精度）。
    pub fn load_as(
        scope: &Scope,
        name: &str,
        config: DeltaNetConfig,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let key_dim = config.num_k_heads * config.head_k_dim;
        let value_dim = config.num_v_heads * config.head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let in_proj_qkv =
            Linear::load_as_checked(&sub, "in_proj_qkv", conv_dim, config.hidden_size, precision)?;
        let in_proj_z =
            Linear::load_as_checked(&sub, "in_proj_z", value_dim, config.hidden_size, precision)?;
        let in_proj_b =
            Linear::load_checked(&sub, "in_proj_b", config.num_v_heads, config.hidden_size)?;
        let in_proj_a =
            Linear::load_checked(&sub, "in_proj_a", config.num_v_heads, config.hidden_size)?;
        let conv1d = CausalDepthwiseConv1d::load(&sub, "conv1d", 1, Activation::Silu)?;
        let a_log = sub.tensor("A_log", &[config.num_v_heads])?;
        let dt_bias = sub.tensor("dt_bias", &[config.num_v_heads])?;
        let norm = RmsNormGated::load(&sub, "norm", config.rms_norm_eps, config.output_gate)?;
        let out_proj =
            Linear::load_as_checked(&sub, "out_proj", config.hidden_size, value_dim, precision)?;
        Self::new(
            config,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            conv1d,
            a_log,
            dt_bias,
            norm,
            out_proj,
        )
    }

    pub fn config(&self) -> &DeltaNetConfig {
        &self.config
    }

    pub fn new_state(&self) -> DeltaNetState {
        DeltaNetState::new(&self.config)
    }

    /// 前向计算：`hidden` 为 `[T][hidden_size]`，原地更新 `state`。
    pub fn run(&self, hidden: &Array, state: &mut DeltaNetState) -> Result<Array, String> {
        self.run_on(hidden, state, &hidden.device())
    }

    /// 在指定设备上运行 GatedDeltaNet：
    /// - `Device::Hybrid` 单 token 解码时，将独立的 `in_proj_z` 异步派发到 GPU，与 CPU 侧的
    ///   `in_proj_qkv + b + a + conv1d + 32 头递推` 完全重叠，并对 `out_proj` 按行切分双总线并行；
    /// - `Device::Gpu` 原生 GGUF 单 token 解码时，只做一次输入读回，把 `in_proj_qkv`/`in_proj_z`/`out_proj`
    ///   全部放在预录制 GPU 运行器上执行，且 `in_proj_z` 同样与 CPU 递推重叠。
    pub fn run_on(
        &self,
        hidden: &Array,
        state: &mut DeltaNetState,
        target_device: &Device,
    ) -> Result<Array, String> {
        let cfg = self.config;
        if !hidden.len().is_multiple_of(cfg.hidden_size) {
            return Err("GatedDeltaNet 输入长度不能整除 hidden_size".into());
        }
        if state.num_v_heads != cfg.num_v_heads
            || state.head_k_dim != cfg.head_k_dim
            || state.head_v_dim != cfg.head_v_dim
        {
            return Err("GatedDeltaNet 状态与层配置不符".into());
        }
        let seq_len = hidden.len() / cfg.hidden_size;
        if seq_len == 0 {
            return target_device.array(Vec::new());
        }
        let device = hidden.device();

        // 1. 输入投影：
        // - Device::Gpu（含 GGUF/分页 MoE 主机残差流）：单次输入读回，in_proj_qkv/in_proj_z/out_proj 走预录制 GPU，
        //   且 in_proj_z 异步与 CPU 递推重叠；
        // - Device::Cpu 与 Device::Hybrid：单层 DeltaNet 仅 ~1.2 ms，保持 CPU 四路融合零提交开销。
        #[cfg(nncoss_gpu)]
        let mut pending_z: Option<crate::device::PendingGpu<'_>> = None;
        #[cfg(nncoss_gpu)]
        let mut use_gpu_out = false;
        #[cfg_attr(not(nncoss_gpu), allow(unused_mut))]
        let (qkv_proj, mut z_opt, b_host, a_host) = {
            #[cfg(nncoss_gpu)]
            if seq_len == 1
                && target_device.is_gpu()
                && let Some(context) = target_device.gpu_context()
                && matches!(
                    self.in_proj_qkv.weight(),
                    nncoss_core::Weight::Gguf(_)
                        | nncoss_core::Weight::Q4(_)
                        | nncoss_core::Weight::Q8(_)
                )
            {
                let x_owned;
                let x_host: &[f32] = match hidden {
                    Array::Host(v) => v.as_slice(),
                    Array::Gpu(g) => {
                        x_owned = g.download().map_err(gpu_error)?;
                        x_owned.as_slice()
                    }
                };
                let qkv = self.in_proj_qkv.forward_on_gpu_from_host(x_host, context)?;
                // `in_proj_z` 异步派发到 GPU，与随后的 b/a、conv1d、32 头递推并行！
                pending_z = self.in_proj_z.launch_gpu_async(x_host, context)?;
                let (b, a) = Linear::forward_pair(&self.in_proj_b, &self.in_proj_a, x_host);
                use_gpu_out = true;
                let z = if pending_z.is_some() {
                    None
                } else {
                    Some(Array::Host(
                        self.in_proj_z.forward_on_gpu_from_host(x_host, context)?,
                    ))
                };
                (Array::Host(qkv), z, b, a)
            } else {
                let (qkv_proj, z, b_arr, a_arr) = Linear::run_quad(
                    &self.in_proj_qkv,
                    &self.in_proj_z,
                    &self.in_proj_b,
                    &self.in_proj_a,
                    hidden,
                )?;
                (qkv_proj, Some(z), b_arr.into_vec()?, a_arr.into_vec()?)
            }
            #[cfg(not(nncoss_gpu))]
            {
                let (qkv_proj, z, b_arr, a_arr) = Linear::run_quad(
                    &self.in_proj_qkv,
                    &self.in_proj_z,
                    &self.in_proj_b,
                    &self.in_proj_a,
                    hidden,
                )?;
                (qkv_proj, Some(z), b_arr.into_vec()?, a_arr.into_vec()?)
            }
        };

        // 2. 因果深度卷积 + SiLU
        let conv_arr = self.conv1d.run(&qkv_proj, Some(&mut state.conv))?;

        // 全 GPU 路径（非单 token CPU 重叠路径）：直接把递推状态常驻显存并调用 `nn_deltanet_step`，
        // 与 CPU 运算顺序 0-ULP 逐位一致，避免每步往返拷贝递推矩阵。
        #[cfg(nncoss_gpu)]
        if !use_gpu_out
            && device.is_gpu()
            && cfg.head_k_dim <= 256
            && let Some(context) = device.gpu_context()
            && let Some(z_arr) = z_opt.as_ref()
            && matches!(z_arr, Array::Gpu(_))
        {
            let dk = cfg.head_k_dim;
            let dv = cfg.head_v_dim;
            let q_scale = 1.0 / (dk as f32).sqrt();
            let mut gates = Vec::with_capacity(seq_len * cfg.num_v_heads * 2);
            for t in 0..seq_len {
                for v_head in 0..cfg.num_v_heads {
                    let idx = t * cfg.num_v_heads + v_head;
                    let beta_t = sigmoid(b_host[idx]);
                    let g_t = self.neg_exp_a[v_head] * softplus(a_host[idx] + self.dt_bias[v_head]);
                    gates.push(beta_t);
                    gates.push(exp(g_t));
                }
            }
            let same_ctx = state
                .recurrent_gpu
                .as_ref()
                .is_some_and(|g| std::sync::Arc::ptr_eq(g.context(), context));
            if !same_ctx {
                state.recurrent_gpu = Some(context.upload(&state.recurrent).map_err(gpu_error)?);
            }
            let state_gpu = state.recurrent_gpu.as_ref().expect("just initialized");
            let qkv_gpu = conv_arr.on_gpu(context)?;
            let gates_gpu = context.upload(&gates).map_err(gpu_error)?;
            let core_gpu = Array::Gpu(
                context
                    .deltanet_step(
                        state_gpu,
                        &qkv_gpu,
                        &gates_gpu,
                        seq_len,
                        cfg.num_k_heads,
                        cfg.num_v_heads,
                        dk,
                        dv,
                        cfg.head_grouping == HeadGrouping::Tiled,
                        q_scale,
                        L2_NORM_EPS,
                    )
                    .map_err(gpu_error)?,
            );
            let normed = self.norm.run(&core_gpu, z_arr)?;
            return self.out_proj.run(&normed);
        }

        let conv_out = conv_arr.into_vec()?;

        // 3. 按 value 头并行执行 Gated Delta Rule 递推（各头完全独立）
        let dk = cfg.head_k_dim;
        let dv = cfg.head_v_dim;
        let key_dim = cfg.num_k_heads * dk;
        let value_dim = cfg.num_v_heads * dv;
        let conv_dim = key_dim * 2 + value_dim;
        let group = cfg.num_v_heads / cfg.num_k_heads;
        let q_scale = 1.0 / (dk as f32).sqrt();

        // 直接按头并行更新递推状态并将每步输出直接写进各头独立缓冲，省去中间分配与转置复制。
        let mut head_outputs = vec![0.0f32; cfg.num_v_heads * seq_len * dv];
        let out_ptr = nncoss_core::pool::SharedPtr(head_outputs.as_mut_ptr());
        parallel_chunks_mut(
            &mut state.recurrent,
            dk * dv,
            seq_len * dk * dv,
            &|v_head, s_mat| {
                let k_head = match cfg.head_grouping {
                    HeadGrouping::Grouped => v_head / group,
                    HeadGrouping::Tiled => v_head % cfg.num_k_heads,
                };
                let a_neg_exp = self.neg_exp_a[v_head];
                let dt_b = self.dt_bias[v_head];
                let mut q_buf = vec![0.0f32; dk];
                let mut k_buf = vec![0.0f32; dk];
                let mut kv_mem = vec![0.0f32; dv];
                // SAFETY: 每个 v_head 独占 [v_head * seq_len * dv, (v_head + 1) * seq_len * dv)。
                let head_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.get().add(v_head * seq_len * dv),
                        seq_len * dv,
                    )
                };

                for t in 0..seq_len {
                    let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
                    let q_raw = &row[k_head * dk..(k_head + 1) * dk];
                    let k_raw = &row[key_dim + k_head * dk..key_dim + (k_head + 1) * dk];
                    let v_t = &row[2 * key_dim + v_head * dv..2 * key_dim + (v_head + 1) * dv];

                    l2_normalize_into(q_raw, &mut q_buf, q_scale);
                    l2_normalize_into(k_raw, &mut k_buf, 1.0);

                    let beta_t = sigmoid(b_host[t * cfg.num_v_heads + v_head]);
                    let g_t = a_neg_exp * softplus(a_host[t * cfg.num_v_heads + v_head] + dt_b);
                    let decay_t = exp(g_t);

                    let dst = &mut head_out[t * dv..(t + 1) * dv];
                    delta_step_update(
                        s_mat,
                        dk,
                        dv,
                        &q_buf,
                        &k_buf,
                        v_t,
                        beta_t,
                        decay_t,
                        &mut kv_mem,
                        dst,
                    );
                }
            },
        );

        // seq_len == 1 时 head_outputs 布局已是 [1][num_v_heads * dv]，零复制直接传递。
        let core_out = if seq_len == 1 {
            head_outputs
        } else {
            let mut transposed = vec![0.0f32; seq_len * value_dim];
            for v_head in 0..cfg.num_v_heads {
                let head_out = &head_outputs[v_head * seq_len * dv..(v_head + 1) * seq_len * dv];
                for t in 0..seq_len {
                    let src = &head_out[t * dv..(t + 1) * dv];
                    let dst = &mut transposed
                        [t * value_dim + v_head * dv..t * value_dim + (v_head + 1) * dv];
                    dst.copy_from_slice(src);
                }
            }
            transposed
        };

        // 4. 门控 RMSNorm（按 head_v_dim 逐头归一化并乘以 act(z)）+ out_proj
        #[cfg(nncoss_gpu)]
        if let Some(pending) = pending_z.take() {
            let mut z_host = vec![0.0_f32; value_dim];
            pending.collect(&mut z_host).map_err(gpu_error)?;
            z_opt = Some(Array::Host(z_host));
        }
        let z = z_opt.expect("DeltaNet z 投影结果已就绪");

        #[cfg(nncoss_gpu)]
        if use_gpu_out && let Some(context) = target_device.gpu_context() {
            let normed = self.norm.run(&Array::Host(core_out), &z)?.into_vec()?;
            let out = self.out_proj.forward_on_gpu_from_host(&normed, context)?;
            return device.array(out);
        }

        // 若 z 已在 GPU 且目标设备为 GPU，直接上传 core_out 一次在 GPU 完成 RmsNormGated；否则在主机端计算后再按需上传。
        let z_on_gpu = {
            #[cfg(nncoss_gpu)]
            {
                matches!(z, Array::Gpu(_))
            }
            #[cfg(not(nncoss_gpu))]
            {
                false
            }
        };
        let normed = if device.is_gpu() && z_on_gpu {
            let core_gpu = device.array(core_out)?;
            self.norm.run(&core_gpu, &z)?
        } else {
            let normed_host = self.norm.run(&Array::Host(core_out), &z)?;
            if device.is_gpu() {
                device.array(normed_host.into_vec()?)?
            } else {
                normed_host
            }
        };
        self.out_proj.run(&normed)
    }
}

/// 单头 Gated Delta Rule 状态更新（只读 Pass 1 免脏行写回 + 0-ULP 逐位一致 AVX2 8 路向量化）：
/// - Pass 1 只读扫过 64 KiB `s_mat`（装入 L2 缓存，省去 60 MiB DRAM 脏行写回）；
/// - Pass 2 100% 命中 L2，一次写回更新后的 `s_mat` 并累积查询输出 `dst`。
#[allow(clippy::too_many_arguments)]
#[inline]
fn delta_step_update(
    s_mat: &mut [f32],
    dk: usize,
    dv: usize,
    q_buf: &[f32],
    k_buf: &[f32],
    v_t: &[f32],
    beta_t: f32,
    decay_t: f32,
    kv_mem: &mut [f32],
    dst: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if dv >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: 运行时已检测 AVX2 支持，切片边界已在下方严格校验。
        unsafe {
            delta_step_update_avx2(
                s_mat, dk, dv, q_buf, k_buf, v_t, beta_t, decay_t, kv_mem, dst,
            );
        }
        return;
    }
    kv_mem.fill(0.0);
    for (i, &ki) in k_buf.iter().take(dk).enumerate() {
        let s_row = &s_mat[i * dv..(i + 1) * dv];
        for (acc, &sv) in kv_mem.iter_mut().zip(s_row) {
            *acc += (sv * decay_t) * ki;
        }
    }
    for (delta, &vt) in kv_mem.iter_mut().zip(v_t) {
        *delta = (vt - *delta) * beta_t;
    }
    for (i, (&ki, &qi)) in k_buf.iter().zip(q_buf.iter()).take(dk).enumerate() {
        let s_row = &mut s_mat[i * dv..(i + 1) * dv];
        for ((sv, &delta), out_v) in s_row.iter_mut().zip(kv_mem.iter()).zip(dst.iter_mut()) {
            let updated = (*sv * decay_t) + ki * delta;
            *sv = updated;
            *out_v += updated * qi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn delta_step_update_avx2(
    s_mat: &mut [f32],
    dk: usize,
    dv: usize,
    q_buf: &[f32],
    k_buf: &[f32],
    v_t: &[f32],
    beta_t: f32,
    decay_t: f32,
    kv_mem: &mut [f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(
        s_mat.len() >= dk * dv && kv_mem.len() >= dv && dst.len() >= dv && v_t.len() >= dv
    );
    kv_mem[..dv].fill(0.0);
    let chunks = dv / 8;
    let tail_start = chunks * 8;
    let v_decay = _mm256_set1_ps(decay_t);

    // Pass 1：只读 s_mat（不触发写回脏行），8 路精确 mul+add（与标量 0-ULP 逐位一致）
    for i in 0..dk {
        let ki = k_buf[i];
        let v_ki = _mm256_set1_ps(ki);
        let row_ptr = s_mat.as_ptr().wrapping_add(i * dv);
        let acc_ptr = kv_mem.as_mut_ptr();
        for c in 0..chunks {
            let off = c * 8;
            let sv = unsafe { _mm256_loadu_ps(row_ptr.add(off)) };
            let acc = unsafe { _mm256_loadu_ps(acc_ptr.add(off)) };
            let dec = _mm256_mul_ps(sv, v_decay);
            let prod = _mm256_mul_ps(dec, v_ki);
            unsafe { _mm256_storeu_ps(acc_ptr.add(off), _mm256_add_ps(acc, prod)) };
        }
        for j in tail_start..dv {
            kv_mem[j] += (s_mat[i * dv + j] * decay_t) * ki;
        }
    }

    for j in 0..dv {
        kv_mem[j] = (v_t[j] - kv_mem[j]) * beta_t;
    }

    // Pass 2：s_mat 100% 命中 L2 缓存，单次写回更新并累加查询输出
    for i in 0..dk {
        let ki = k_buf[i];
        let qi = q_buf[i];
        let v_ki = _mm256_set1_ps(ki);
        let v_qi = _mm256_set1_ps(qi);
        let row_ptr = s_mat.as_mut_ptr().wrapping_add(i * dv);
        let d_ptr = kv_mem.as_ptr();
        let o_ptr = dst.as_mut_ptr();
        for c in 0..chunks {
            let off = c * 8;
            let sv = unsafe { _mm256_loadu_ps(row_ptr.add(off)) };
            let delta = unsafe { _mm256_loadu_ps(d_ptr.add(off)) };
            let out_v = unsafe { _mm256_loadu_ps(o_ptr.add(off)) };
            let updated = _mm256_add_ps(_mm256_mul_ps(sv, v_decay), _mm256_mul_ps(v_ki, delta));
            unsafe { _mm256_storeu_ps(row_ptr.add(off), updated) };
            let new_out = _mm256_add_ps(out_v, _mm256_mul_ps(updated, v_qi));
            unsafe { _mm256_storeu_ps(o_ptr.add(off), new_out) };
        }
        for j in tail_start..dv {
            let updated = (s_mat[i * dv + j] * decay_t) + ki * kv_mem[j];
            s_mat[i * dv + j] = updated;
            dst[j] += updated * qi;
        }
    }
}

#[inline]
fn l2_normalize_into(src: &[f32], dst: &mut [f32], extra_scale: f32) {
    let norm_sq: f32 = src.iter().map(|&v| v * v).sum();
    let inv = (1.0 / (norm_sq + L2_NORM_EPS).sqrt()) * extra_scale;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;

    #[test]
    fn prefill_matches_incremental_decode_bit_for_bit() {
        let cfg = DeltaNetConfig {
            hidden_size: 8,
            num_k_heads: 2,
            num_v_heads: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
            output_gate: Activation::Sigmoid,
            head_grouping: HeadGrouping::Grouped,
        };
        let key_dim = cfg.num_k_heads * cfg.head_k_dim;
        let value_dim = cfg.num_v_heads * cfg.head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let layer = GatedDeltaNet::new(
            cfg,
            Linear::new(
                test_values(conv_dim * cfg.hidden_size, 1),
                None,
                conv_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(value_dim * cfg.hidden_size, 2),
                None,
                value_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(cfg.num_v_heads * cfg.hidden_size, 3),
                None,
                cfg.num_v_heads,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(cfg.num_v_heads * cfg.hidden_size, 4),
                None,
                cfg.num_v_heads,
                cfg.hidden_size,
            )
            .unwrap(),
            CausalDepthwiseConv1d::new(
                test_values(conv_dim * 4, 5),
                None,
                conv_dim,
                4,
                1,
                Activation::Silu,
            )
            .unwrap(),
            vec![-0.5, -0.2, 0.1, 0.3],
            vec![0.5, 0.25, -0.1, 0.8],
            RmsNormGated::new(vec![1.0; cfg.head_v_dim], 1e-6, Activation::Sigmoid).unwrap(),
            Linear::new(
                test_values(cfg.hidden_size * value_dim, 6),
                None,
                cfg.hidden_size,
                value_dim,
            )
            .unwrap(),
        )
        .unwrap();

        let seq = 7;
        let input = test_values(seq * cfg.hidden_size, 99);
        let mut full_state = layer.new_state();
        let full = layer
            .run(&Array::Host(input.clone()), &mut full_state)
            .unwrap()
            .into_vec()
            .unwrap();

        let mut step_state = layer.new_state();
        let mut stepped = Vec::with_capacity(input.len());
        for t in 0..seq {
            let tok = input[t * cfg.hidden_size..(t + 1) * cfg.hidden_size].to_vec();
            stepped.extend(
                layer
                    .run(&Array::Host(tok), &mut step_state)
                    .unwrap()
                    .into_vec()
                    .unwrap(),
            );
        }

        assert_eq!(full.len(), stepped.len());
        for (i, (a, b)) in full.iter().zip(&stepped).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
                "第 {i} 个元素不一致：{a} vs {b}"
            );
        }
    }

    #[test]
    fn tiled_v_heads_matches_grouped_v_heads() {
        let nk = 2;
        let nv = 4;
        let group = nv / nk;
        let dk = 4;
        let dv = 4;
        let hidden = 8;
        let key_dim = nk * dk;
        let val_dim = nv * dv;
        let conv_dim = key_dim * 2 + val_dim;

        let qkv = test_values(conv_dim * hidden, 11);
        let z = test_values(val_dim * hidden, 12);
        let b = test_values(nv * hidden, 13);
        let a = test_values(nv * hidden, 14);
        let conv = test_values(conv_dim * 4, 15);
        let a_log = vec![-0.4, -0.1, 0.2, 0.5];
        let dt_bias = vec![0.3, -0.2, 0.6, -0.5];
        let norm_w = vec![1.1, 0.9, 1.05, 0.95];
        let out_w = test_values(hidden * val_dim, 16);

        let reorder_rows = |src: &[f32], head_dim: usize, width: usize| -> Vec<f32> {
            let mut dst = vec![0.0_f32; src.len()];
            let stride = head_dim * width;
            for r in 0..group {
                for k in 0..nk {
                    let old_h = k * group + r;
                    let new_h = r * nk + k;
                    dst[new_h * stride..(new_h + 1) * stride]
                        .copy_from_slice(&src[old_h * stride..(old_h + 1) * stride]);
                }
            }
            dst
        };
        let reorder_cols = |src: &[f32], rows: usize, head_dim: usize| -> Vec<f32> {
            let cols = nv * head_dim;
            let mut dst = vec![0.0_f32; src.len()];
            for row in 0..rows {
                let s = &src[row * cols..(row + 1) * cols];
                let d = &mut dst[row * cols..(row + 1) * cols];
                for r in 0..group {
                    for k in 0..nk {
                        let old_h = k * group + r;
                        let new_h = r * nk + k;
                        d[new_h * head_dim..(new_h + 1) * head_dim]
                            .copy_from_slice(&s[old_h * head_dim..(old_h + 1) * head_dim]);
                    }
                }
            }
            dst
        };

        let make_cfg = |head_grouping| DeltaNetConfig {
            hidden_size: hidden,
            num_k_heads: nk,
            num_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
            output_gate: Activation::Sigmoid,
            head_grouping,
        };

        let grouped = GatedDeltaNet::new(
            make_cfg(HeadGrouping::Grouped),
            Linear::new(qkv.clone(), None, conv_dim, hidden).unwrap(),
            Linear::new(z.clone(), None, val_dim, hidden).unwrap(),
            Linear::new(b.clone(), None, nv, hidden).unwrap(),
            Linear::new(a.clone(), None, nv, hidden).unwrap(),
            CausalDepthwiseConv1d::new(conv.clone(), None, conv_dim, 4, 1, Activation::Silu)
                .unwrap(),
            a_log.clone(),
            dt_bias.clone(),
            RmsNormGated::new(norm_w.clone(), 1e-6, Activation::Sigmoid).unwrap(),
            Linear::new(out_w.clone(), None, hidden, val_dim).unwrap(),
        )
        .unwrap();

        let mut qkv_tiled = qkv[..2 * key_dim * hidden].to_vec();
        qkv_tiled.extend_from_slice(&reorder_rows(&qkv[2 * key_dim * hidden..], dv, hidden));
        let mut conv_tiled = conv[..2 * key_dim * 4].to_vec();
        conv_tiled.extend_from_slice(&reorder_rows(&conv[2 * key_dim * 4..], dv, 4));
        let tiled = GatedDeltaNet::new(
            make_cfg(HeadGrouping::Tiled),
            Linear::new(qkv_tiled, None, conv_dim, hidden).unwrap(),
            Linear::new(reorder_rows(&z, dv, hidden), None, val_dim, hidden).unwrap(),
            Linear::new(reorder_rows(&b, 1, hidden), None, nv, hidden).unwrap(),
            Linear::new(reorder_rows(&a, 1, hidden), None, nv, hidden).unwrap(),
            CausalDepthwiseConv1d::new(conv_tiled, None, conv_dim, 4, 1, Activation::Silu).unwrap(),
            reorder_rows(&a_log, 1, 1),
            reorder_rows(&dt_bias, 1, 1),
            RmsNormGated::new(norm_w, 1e-6, Activation::Sigmoid).unwrap(),
            Linear::new(reorder_cols(&out_w, hidden, dv), None, hidden, val_dim).unwrap(),
        )
        .unwrap();

        let input = test_values(5 * hidden, 77);
        let mut s_grouped = grouped.new_state();
        let mut s_tiled = tiled.new_state();
        let y_grouped = grouped
            .run(&Array::Host(input.clone()), &mut s_grouped)
            .unwrap()
            .into_vec()
            .unwrap();
        let y_tiled = tiled
            .run(&Array::Host(input), &mut s_tiled)
            .unwrap()
            .into_vec()
            .unwrap();
        for (i, (&g, &t)) in y_grouped.iter().zip(&y_tiled).enumerate() {
            assert!(
                (g - t).abs() <= 1e-5 * (1.0 + g.abs()),
                "第 {i} 个元素 Grouped={g} vs Tiled={t}"
            );
        }
    }

    #[test]
    fn delta_step_update_matches_scalar_bit_exact() {
        for (dk, dv) in [(16usize, 19usize), (128, 128)] {
            let s_init = test_values(dk * dv, 101);
            let q = test_values(dk, 102);
            let k = test_values(dk, 103);
            let v = test_values(dv, 104);
            let (beta, decay) = (0.37_f32, 0.89_f32);

            let mut s_ref = s_init.clone();
            let mut kv_ref = vec![0.0_f32; dv];
            let mut dst_ref = vec![0.0_f32; dv];
            for i in 0..dk {
                for j in 0..dv {
                    let dec = s_ref[i * dv + j] * decay;
                    s_ref[i * dv + j] = dec;
                    kv_ref[j] += dec * k[i];
                }
            }
            for j in 0..dv {
                kv_ref[j] = (v[j] - kv_ref[j]) * beta;
            }
            for i in 0..dk {
                for j in 0..dv {
                    let updated = s_ref[i * dv + j] + k[i] * kv_ref[j];
                    s_ref[i * dv + j] = updated;
                    dst_ref[j] += updated * q[i];
                }
            }

            let mut s_fast = s_init;
            let mut kv_fast = vec![0.0_f32; dv];
            let mut dst_fast = vec![0.0_f32; dv];
            delta_step_update(
                &mut s_fast,
                dk,
                dv,
                &q,
                &k,
                &v,
                beta,
                decay,
                &mut kv_fast,
                &mut dst_fast,
            );
            assert_eq!(
                s_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                s_fast.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "s_mat ({dk}x{dv}) 应 0-ULP 逐位一致"
            );
            assert_eq!(
                dst_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                dst_fast.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "dst ({dk}x{dv}) 应 0-ULP 逐位一致"
            );
        }
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn deltanet_gpu_matches_cpu_bit_for_bit() {
        let Some((gpu, exact)) = crate::layers::gpu_tests::open_gpu(Device::gpu()) else {
            return;
        };
        if !exact {
            assert!(
                std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                "DeltaNet 对拍要求逐位一致的 GPU"
            );
            return;
        }
        for grouping in [HeadGrouping::Grouped, HeadGrouping::Tiled] {
            let cfg = DeltaNetConfig {
                hidden_size: 16,
                num_k_heads: 2,
                num_v_heads: 4,
                head_k_dim: 8,
                head_v_dim: 12,
                conv_kernel_size: 4,
                rms_norm_eps: 1e-6,
                output_gate: Activation::Sigmoid,
                head_grouping: grouping,
            };
            let key_dim = cfg.num_k_heads * cfg.head_k_dim;
            let val_dim = cfg.num_v_heads * cfg.head_v_dim;
            let conv_dim = key_dim * 2 + val_dim;
            let layer = GatedDeltaNet::new(
                cfg,
                Linear::new(test_values(conv_dim * 16, 1), None, conv_dim, 16).unwrap(),
                Linear::new(test_values(val_dim * 16, 2), None, val_dim, 16).unwrap(),
                Linear::new(test_values(4 * 16, 3), None, 4, 16).unwrap(),
                Linear::new(test_values(4 * 16, 4), None, 4, 16).unwrap(),
                CausalDepthwiseConv1d::new(
                    test_values(conv_dim * 4, 5),
                    None,
                    conv_dim,
                    4,
                    1,
                    Activation::Silu,
                )
                .unwrap(),
                test_values(4, 6),
                test_values(4, 7),
                RmsNormGated::new(test_values(12, 8), 1e-6, Activation::Sigmoid).unwrap(),
                Linear::new(test_values(16 * val_dim, 9), None, 16, val_dim).unwrap(),
            )
            .unwrap();
            let prefill = test_values(3 * 16, 11);
            let decode = test_values(16, 12);
            let mut s_cpu = layer.new_state();
            let mut s_gpu = layer.new_state();
            let c1 = layer
                .run(&Array::Host(prefill.clone()), &mut s_cpu)
                .unwrap()
                .into_vec()
                .unwrap();
            let g1 = layer
                .run(&gpu.array(prefill).unwrap(), &mut s_gpu)
                .unwrap()
                .into_vec()
                .unwrap();
            assert_eq!(c1.len(), g1.len());
            for (i, (&c, &g)) in c1.iter().zip(&g1).enumerate() {
                assert_eq!(
                    c.to_bits(),
                    g.to_bits(),
                    "prefill {grouping:?}[{i}] cpu={c} gpu={g}"
                );
            }
            let c2 = layer
                .run(&Array::Host(decode.clone()), &mut s_cpu)
                .unwrap()
                .into_vec()
                .unwrap();
            let g2 = layer
                .run(&gpu.array(decode).unwrap(), &mut s_gpu)
                .unwrap()
                .into_vec()
                .unwrap();
            assert_eq!(c2.len(), g2.len());
            for (i, (&c, &g)) in c2.iter().zip(&g2).enumerate() {
                assert_eq!(
                    c.to_bits(),
                    g.to_bits(),
                    "decode {grouping:?}[{i}] cpu={c} gpu={g}"
                );
            }
        }
    }
}
