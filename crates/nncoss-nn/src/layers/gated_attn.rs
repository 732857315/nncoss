//! 通用因果门控分组查询注意力（GQA）：支持独立输出门控 `sigmoid(gate_proj(x))`、
//! 可选每头 Q/K RMSNorm、可选局部／全维 RoPE（`None` 即 NoPE，支持 `HalfSplit` 与
//! `Interleaved`）以及可选滑动窗口（SWA）。
//!
//! 所有特性均由 [`CausalGatedAttnConfig`] 与可选投影／归一化权重驱动，不含单模型硬编码；
//! 线性投影通过 [`Linear::run_quad`] / [`Linear::run_triple`] / [`Linear::run`] 统一在
//! CPU、GPU（Vulkan 原生 `Q4_K`/`Q8`/`Q4`/`F32`）与 WASM 上执行。

use nncoss_core::RopeMode;
use nncoss_core::pool::parallel_chunks_mut;

use super::{Linear, PartialRope, RmsNorm};
use crate::device::{Array, Device};
use crate::math::{exp, sigmoid};

/// 通用因果门控 GQA 层配置。
#[derive(Debug, Clone, Copy)]
pub struct CausalGatedAttnConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_mode: RopeMode,
    /// 可选滑动窗口长度；为 `Some(w)` 时位置 `pos` 仅关注 `[pos + 1 - w, pos]`。
    pub sliding_window: Option<usize>,
}

/// 增量推理 KV 缓存（不依赖权重本身，便于磁盘流式层提前初始化会话）。
#[derive(Debug, Clone)]
pub struct CausalGatedAttnCache {
    num_kv_heads: usize,
    head_dim: usize,
    /// `[seq][num_kv_heads * head_dim]`
    k: Vec<f32>,
    /// `[seq][num_kv_heads * head_dim]`
    v: Vec<f32>,
    len: usize,
}

impl CausalGatedAttnCache {
    pub fn new(num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_kv_heads,
            head_dim,
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}

/// 通用因果门控 GQA 注意力层。
#[derive(Debug, Clone)]
pub struct CausalGatedAttention {
    config: CausalGatedAttnConfig,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    gate_proj: Option<Linear>,
    o_proj: Linear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    rope: Option<PartialRope>,
}

impl CausalGatedAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: CausalGatedAttnConfig,
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        gate_proj: Option<Linear>,
        o_proj: Linear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        rope: Option<PartialRope>,
    ) -> Result<Self, String> {
        if config.hidden_size == 0
            || config.num_heads == 0
            || config.num_kv_heads == 0
            || !config.num_heads.is_multiple_of(config.num_kv_heads)
            || config.head_dim == 0
        {
            return Err("CausalGatedAttention 维度或头数无效".into());
        }
        if config.sliding_window == Some(0) {
            return Err("CausalGatedAttention sliding_window 必须大于 0".into());
        }
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        if q_proj.inputs() != config.hidden_size || q_proj.outputs() != q_dim {
            return Err("CausalGatedAttention q_proj 形状不符".into());
        }
        if k_proj.inputs() != config.hidden_size || k_proj.outputs() != kv_dim {
            return Err("CausalGatedAttention k_proj 形状不符".into());
        }
        if v_proj.inputs() != config.hidden_size || v_proj.outputs() != kv_dim {
            return Err("CausalGatedAttention v_proj 形状不符".into());
        }
        if let Some(gate) = gate_proj.as_ref()
            && (gate.inputs() != config.hidden_size || gate.outputs() != q_dim)
        {
            return Err("CausalGatedAttention gate_proj 形状不符".into());
        }
        if o_proj.inputs() != q_dim || o_proj.outputs() != config.hidden_size {
            return Err("CausalGatedAttention o_proj 形状不符".into());
        }
        if q_norm
            .as_ref()
            .is_some_and(|norm| norm.width() != config.head_dim)
        {
            return Err("CausalGatedAttention q_norm 宽度与 head_dim 不符".into());
        }
        if k_norm
            .as_ref()
            .is_some_and(|norm| norm.width() != config.head_dim)
        {
            return Err("CausalGatedAttention k_norm 宽度与 head_dim 不符".into());
        }
        if rope
            .as_ref()
            .is_some_and(|table| table.rotary_dim() > config.head_dim)
        {
            return Err("CausalGatedAttention RoPE 旋转维超出 head_dim".into());
        }
        Ok(Self {
            config,
            q_proj,
            k_proj,
            v_proj,
            gate_proj,
            o_proj,
            q_norm,
            k_norm,
            rope,
        })
    }

    pub fn config(&self) -> &CausalGatedAttnConfig {
        &self.config
    }

    pub fn new_cache(&self) -> CausalGatedAttnCache {
        CausalGatedAttnCache::new(self.config.num_kv_heads, self.config.head_dim)
    }

    /// 将全部线性投影权重上传至指定 GPU 并释放主机内存副本。
    #[cfg(nncoss_gpu)]
    pub fn offload_to_gpu(
        &mut self,
        context: &std::sync::Arc<crate::device::Context>,
    ) -> Result<bool, String> {
        let mut ok = true;
        ok &= self.q_proj.offload_to_gpu(context)?;
        ok &= self.k_proj.offload_to_gpu(context)?;
        ok &= self.v_proj.offload_to_gpu(context)?;
        if let Some(gate) = self.gate_proj.as_mut() {
            ok &= gate.offload_to_gpu(context)?;
        }
        ok &= self.o_proj.offload_to_gpu(context)?;
        Ok(ok)
    }

    /// 在 `hidden` 所在设备上运行前向。
    pub fn run(&self, hidden: &Array, cache: &mut CausalGatedAttnCache) -> Result<Array, String> {
        self.run_on(hidden, cache, &hidden.device())
    }

    /// 在指定 `target_device` 上运行前向；返回与输入 `hidden` 位于同一设备的 [`Array`]。
    /// GPU 路径直接通过 `Linear::run` 复用原生 K-Quant（如 `NN_MATVEC_Q4K`）核，避免有损重定量化，
    /// 并同时支持 `seq_len = 1` 解码与 `seq_len > 1` prefill。
    pub fn run_on(
        &self,
        hidden: &Array,
        cache: &mut CausalGatedAttnCache,
        target_device: &Device,
    ) -> Result<Array, String> {
        let cfg = self.config;
        if !hidden.len().is_multiple_of(cfg.hidden_size) {
            return Err("CausalGatedAttention 输入长度不能整除 hidden_size".into());
        }
        if cache.num_kv_heads != cfg.num_kv_heads || cache.head_dim != cfg.head_dim {
            return Err("CausalGatedAttention 缓存与层配置不符".into());
        }
        let seq_len = hidden.len() / cfg.hidden_size;
        let out_device = hidden.device();
        if seq_len == 0 {
            return out_device.array(Vec::new());
        }

        let proj_input_owned;
        let proj_input: &Array = if !target_device.is_gpu() {
            match hidden {
                Array::Host(_) => hidden,
                #[cfg(nncoss_gpu)]
                Array::Gpu(_) => {
                    proj_input_owned = Array::Host(hidden.to_vec()?);
                    &proj_input_owned
                }
            }
        } else {
            #[cfg(nncoss_gpu)]
            {
                if hidden.device().is_gpu() {
                    hidden
                } else {
                    proj_input_owned = target_device.array(hidden.to_vec()?)?;
                    &proj_input_owned
                }
            }
            #[cfg(not(nncoss_gpu))]
            {
                proj_input_owned = Array::Host(hidden.to_vec()?);
                &proj_input_owned
            }
        };

        let (mut q, mut k_new, v_new, gate) = if let Some(gate_proj) = self.gate_proj.as_ref() {
            let (qa, ka, va, ga) = Linear::run_quad(
                &self.q_proj,
                &self.k_proj,
                &self.v_proj,
                gate_proj,
                proj_input,
            )?;
            (
                qa.into_vec()?,
                ka.into_vec()?,
                va.into_vec()?,
                Some(ga.into_vec()?),
            )
        } else {
            let (qa, ka, va) =
                Linear::run_triple(&self.q_proj, &self.k_proj, &self.v_proj, proj_input)?;
            (qa.into_vec()?, ka.into_vec()?, va.into_vec()?, None)
        };

        let d = cfg.head_dim;
        let q_dim = cfg.num_heads * d;
        let kv_dim = cfg.num_kv_heads * d;
        let start_pos = cache.len;

        for t in 0..seq_len {
            let pos = start_pos + t;
            let rope_cs = self.rope.as_ref().map(|rope| rope.cos_sin(pos));
            let q_row = &mut q[t * q_dim..(t + 1) * q_dim];
            for h in 0..cfg.num_heads {
                let q_head = &mut q_row[h * d..(h + 1) * d];
                if let Some(norm) = self.q_norm.as_ref() {
                    norm.row(q_head);
                }
                if let (Some(rope), Some((cos, sin))) = (self.rope.as_ref(), rope_cs.as_ref()) {
                    rope.apply_mode_in_place(q_head, cos, sin, cfg.rope_mode);
                }
            }
            let k_row = &mut k_new[t * kv_dim..(t + 1) * kv_dim];
            for h in 0..cfg.num_kv_heads {
                let k_head = &mut k_row[h * d..(h + 1) * d];
                if let Some(norm) = self.k_norm.as_ref() {
                    norm.row(k_head);
                }
                if let (Some(rope), Some((cos, sin))) = (self.rope.as_ref(), rope_cs.as_ref()) {
                    rope.apply_mode_in_place(k_head, cos, sin, cfg.rope_mode);
                }
            }
        }

        cache.k.extend_from_slice(&k_new);
        cache.v.extend_from_slice(&v_new);
        cache.len += seq_len;

        let scaling = 1.0 / (d as f32).sqrt();
        let group = cfg.num_heads / cfg.num_kv_heads;
        let k_cache = &cache.k;
        let v_cache = &cache.v;
        let gate_ref = gate.as_deref();
        let mut attn_out = vec![0.0_f32; seq_len * q_dim];

        parallel_chunks_mut(&mut attn_out, q_dim, q_dim * 16, &|t, out_row| {
            let query_pos = start_pos + t;
            let end_pos = query_pos + 1;
            let first_pos = match cfg.sliding_window {
                Some(window) => end_pos.saturating_sub(window),
                None => 0,
            };
            let span = end_pos - first_pos;
            let mut scores = Vec::with_capacity(span);
            for h in 0..cfg.num_heads {
                let kv_h = h / group;
                let q_h = &q[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                let o_h = &mut out_row[h * d..(h + 1) * d];

                scores.clear();
                let mut max_score = f32::NEG_INFINITY;
                for pos in first_pos..end_pos {
                    let k_h = &k_cache[pos * kv_dim + kv_h * d..pos * kv_dim + (kv_h + 1) * d];
                    let s = q_h.iter().zip(k_h).map(|(a, b)| a * b).sum::<f32>() * scaling;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0_f32;
                for s in &mut scores {
                    let w = exp(*s - max_score);
                    *s = w;
                    denom += w;
                }
                let inv_denom = 1.0 / denom;
                o_h.fill(0.0);
                for (offset, &w) in scores.iter().enumerate() {
                    let pos = first_pos + offset;
                    let weight = w * inv_denom;
                    let v_h = &v_cache[pos * kv_dim + kv_h * d..pos * kv_dim + (kv_h + 1) * d];
                    for i in 0..d {
                        o_h[i] += weight * v_h[i];
                    }
                }
                if let Some(g_all) = gate_ref {
                    let g_h = &g_all[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                    for i in 0..d {
                        o_h[i] *= sigmoid(g_h[i]);
                    }
                }
            }
        });

        let attn_arr = target_device.array(attn_out)?;
        let projected = self.o_proj.run(&attn_arr)?;
        if out_device.is_gpu() == projected.device().is_gpu() {
            Ok(projected)
        } else {
            out_device.array(projected.into_vec()?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    fn make_layer(
        sliding_window: Option<usize>,
        use_rope: bool,
        use_gate: bool,
    ) -> CausalGatedAttention {
        let cfg = CausalGatedAttnConfig {
            hidden_size: 12,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            rope_mode: RopeMode::Interleaved,
            sliding_window,
        };
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        CausalGatedAttention::new(
            cfg,
            Linear::new(
                test_values(q_dim * cfg.hidden_size, 1),
                None,
                q_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(kv_dim * cfg.hidden_size, 2),
                None,
                kv_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(kv_dim * cfg.hidden_size, 3),
                None,
                kv_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            use_gate.then(|| {
                Linear::new(
                    test_values(q_dim * cfg.hidden_size, 4),
                    None,
                    q_dim,
                    cfg.hidden_size,
                )
                .unwrap()
            }),
            Linear::new(
                test_values(cfg.hidden_size * q_dim, 5),
                None,
                cfg.hidden_size,
                q_dim,
            )
            .unwrap(),
            Some(RmsNorm::new(test_values(cfg.head_dim, 6), 1e-5).unwrap()),
            Some(RmsNorm::new(vec![1.0; cfg.head_dim], 1e-5).unwrap()),
            use_rope.then(|| PartialRope::new(cfg.head_dim, 1.0, 500_000.0).unwrap()),
        )
        .unwrap()
    }

    #[test]
    fn prefill_matches_incremental_for_swa_gated_and_nope() {
        for (window, rope, gate) in [
            (Some(3), true, true),
            (None, false, false),
            (None, false, true),
        ] {
            let attn = make_layer(window, rope, gate);
            let h = attn.config().hidden_size;
            let seq = 10;
            let input = test_values(seq * h, 42);

            let mut full_cache = attn.new_cache();
            let full = attn
                .run(&Array::Host(input.clone()), &mut full_cache)
                .unwrap()
                .into_vec()
                .unwrap();

            let mut step_cache = attn.new_cache();
            let mut stepped = Vec::with_capacity(input.len());
            for t in 0..seq {
                let tok = input[t * h..(t + 1) * h].to_vec();
                stepped.extend(
                    attn.run(&Array::Host(tok), &mut step_cache)
                        .unwrap()
                        .into_vec()
                        .unwrap(),
                );
            }
            assert_close(&full, &stepped, 1e-5);
        }
    }
}
