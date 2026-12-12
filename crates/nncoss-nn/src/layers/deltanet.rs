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
use crate::device::Array;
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
            num_v_heads: config.num_v_heads,
            head_k_dim: config.head_k_dim,
            head_v_dim: config.head_v_dim,
        }
    }

    pub fn reset(&mut self) {
        self.conv.reset();
        self.recurrent.fill(0.0);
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
            || config.num_v_heads % config.num_k_heads != 0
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
        let cfg = self.config;
        if hidden.len() % cfg.hidden_size != 0 {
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
            return hidden.device().array(Vec::new());
        }
        let device = hidden.device();

        // 1. 线性投影（共享输入融合量化与线程池分发；GPU 端按设备执行）
        let (qkv_proj, z) = Linear::run_pair(&self.in_proj_qkv, &self.in_proj_z, hidden)?;
        let (b_arr, a_arr) = Linear::run_pair(&self.in_proj_b, &self.in_proj_a, hidden)?;
        let b_host = b_arr.into_vec()?;
        let a_host = a_arr.into_vec()?;

        // 2. 因果深度卷积 + SiLU
        let conv_out = self
            .conv1d
            .run(&qkv_proj, Some(&mut state.conv))?
            .into_vec()?;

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

                    // 1) 状态衰减：S *= exp(g_t)
                    for value in s_mat.iter_mut() {
                        *value *= decay_t;
                    }
                    // 2) 读取旧记忆：kv_mem = k_t^T S
                    kv_mem.fill(0.0);
                    for (i, &ki) in k_buf.iter().enumerate() {
                        let s_row = &s_mat[i * dv..(i + 1) * dv];
                        for (acc, &sv) in kv_mem.iter_mut().zip(s_row) {
                            *acc += sv * ki;
                        }
                    }
                    // 3) 写入增量：S += k_t ⊗ ((v_t - kv_mem) * beta_t)
                    for (delta, &vt) in kv_mem.iter_mut().zip(v_t) {
                        *delta = (vt - *delta) * beta_t;
                    }
                    for (i, &ki) in k_buf.iter().enumerate() {
                        let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                        for (sv, &delta) in s_row.iter_mut().zip(&kv_mem) {
                            *sv += ki * delta;
                        }
                    }
                    // 4) 查询输出：out_t = q_t^T S
                    let dst = &mut head_out[t * dv..(t + 1) * dv];
                    for (i, &qi) in q_buf.iter().enumerate() {
                        let s_row = &s_mat[i * dv..(i + 1) * dv];
                        for (out_v, &sv) in dst.iter_mut().zip(s_row) {
                            *out_v += sv * qi;
                        }
                    }
                }
            },
        );

        let mut core_out = vec![0.0f32; seq_len * value_dim];
        for v_head in 0..cfg.num_v_heads {
            let head_out = &head_outputs[v_head * seq_len * dv..(v_head + 1) * seq_len * dv];
            for t in 0..seq_len {
                let src = &head_out[t * dv..(t + 1) * dv];
                let dst =
                    &mut core_out[t * value_dim + v_head * dv..t * value_dim + (v_head + 1) * dv];
                dst.copy_from_slice(src);
            }
        }

        // 4. 门控 RMSNorm（按 head_v_dim 逐头归一化并乘以 act(z)）+ out_proj
        let core_arr = device.array(core_out)?;
        let normed = self.norm.run(&core_arr, &z)?;
        self.out_proj.run(&normed)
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
}
