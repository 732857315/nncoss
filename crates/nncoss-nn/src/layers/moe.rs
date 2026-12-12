//! 稀疏专家混合层（Sparse MoE：`TopKRouter` + `ExpertBank` + 门控 `shared_expert`）。
//!
//! 专家存储通过 [`ExpertBank`] trait 抽象，使同一套路由与组合逻辑既支持常驻内存的 f32 专家
//! （小模型与测试），也无缝支持后续按需从磁盘／GGUF 量化块读取并带 LRU 缓存的 35B 级大模型。

use std::sync::Arc;

use rayon::prelude::*;

use super::{Activation, Linear, Mlp};
use crate::device::Array;
use crate::gemm::{Matrix, gemm_serial};
use crate::math::{exp, sigmoid, silu};
use crate::weights::Scope;

/// 专家权重后端接口：负责对选中的单个专家执行 SwiGLU MLP 前向。
pub trait ExpertBank: Send + Sync {
    fn num_experts(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn intermediate_size(&self) -> usize;

    /// 对输入批次 `x`（`[n_tokens][hidden_size]`）计算第 `expert` 个专家的输出并写入 `out`
    ///（`[n_tokens][hidden_size]`）。
    fn forward_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String>;
}

/// 常驻内存的 f32 打包专家权重：
/// - `gate_up_proj`: `[num_experts][2 * intermediate][hidden]`
/// - `down_proj`: `[num_experts][hidden][intermediate]`
#[derive(Debug, Clone)]
pub struct InMemoryExperts {
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    gate_up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

impl InMemoryExperts {
    pub fn new(
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
        gate_up_proj: Vec<f32>,
        down_proj: Vec<f32>,
    ) -> Result<Self, String> {
        let gu_expected = num_experts * 2 * intermediate_size * hidden_size;
        let d_expected = num_experts * hidden_size * intermediate_size;
        if num_experts == 0 || hidden_size == 0 || intermediate_size == 0 {
            return Err("InMemoryExperts 维度必须大于 0".into());
        }
        if gate_up_proj.len() != gu_expected {
            return Err(format!(
                "gate_up_proj 长度 {} 与 {num_experts}×{}×{hidden_size} 不符",
                gate_up_proj.len(),
                2 * intermediate_size
            ));
        }
        if down_proj.len() != d_expected {
            return Err(format!(
                "down_proj 长度 {} 与 {num_experts}×{hidden_size}×{intermediate_size} 不符",
                down_proj.len()
            ));
        }
        Ok(Self {
            num_experts,
            hidden_size,
            intermediate_size,
            gate_up_proj,
            down_proj,
        })
    }

    /// 从 `{name}.gate_up_proj` 与 `{name}.down_proj` 加载三维打包专家权重。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let sub = scope.scope(name);
        let gu = sub.load("gate_up_proj")?;
        let down = sub.load("down_proj")?;
        let (num_experts, two_i, hidden_size) = match gu.shape.as_slice() {
            [e, two_i, h] if two_i % 2 == 0 => (*e, *two_i, *h),
            other => {
                return Err(format!(
                    "{} 的形状 {other:?} 不是 3D 专家 gate_up_proj",
                    sub.name("gate_up_proj")
                ));
            }
        };
        let intermediate_size = two_i / 2;
        if down.shape.as_slice() != [num_experts, hidden_size, intermediate_size] {
            return Err(format!(
                "{} 的形状 {:?} 与期望 [{num_experts}, {hidden_size}, {intermediate_size}] 不符",
                sub.name("down_proj"),
                down.shape
            ));
        }
        Self::new(
            num_experts,
            hidden_size,
            intermediate_size,
            gu.data,
            down.data,
        )
    }
}

impl ExpertBank for InMemoryExperts {
    fn num_experts(&self) -> usize {
        self.num_experts
    }

    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    fn forward_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let h = self.hidden_size;
        let i_dim = self.intermediate_size;
        if expert >= self.num_experts || x.len() % h != 0 || out.len() != x.len() {
            return Err("InMemoryExperts::forward_expert 参数越界或长度不符".into());
        }
        let rows = x.len() / h;
        let gu_stride = 2 * i_dim * h;
        let gu_w = &self.gate_up_proj[expert * gu_stride..(expert + 1) * gu_stride];
        let mut gate_up = vec![0.0f32; rows * 2 * i_dim];
        gemm_serial(
            rows,
            2 * i_dim,
            h,
            Matrix::rows(x, h),
            Matrix::transposed(gu_w, h),
            &mut gate_up,
            2 * i_dim,
            false,
        );

        let mut mid = vec![0.0f32; rows * i_dim];
        for t in 0..rows {
            let row = &gate_up[t * 2 * i_dim..(t + 1) * 2 * i_dim];
            let (g, u) = row.split_at(i_dim);
            let dst = &mut mid[t * i_dim..(t + 1) * i_dim];
            for j in 0..i_dim {
                dst[j] = silu(g[j]) * u[j];
            }
        }

        let down_stride = h * i_dim;
        let down_w = &self.down_proj[expert * down_stride..(expert + 1) * down_stride];
        gemm_serial(
            rows,
            h,
            i_dim,
            Matrix::rows(&mid, i_dim),
            Matrix::transposed(down_w, i_dim),
            out,
            h,
            false,
        );
        Ok(())
    }
}

/// 稀疏专家混合层（对应 `Qwen4MoeTextSparseMoeBlock`）。
#[derive(Clone)]
pub struct SparseMoe {
    top_k: usize,
    norm_topk_prob: bool,
    gate: Linear,
    experts: Arc<dyn ExpertBank>,
    shared_expert: Option<(Mlp, Linear)>,
}

impl SparseMoe {
    pub fn new(
        top_k: usize,
        norm_topk_prob: bool,
        gate: Linear,
        experts: Arc<dyn ExpertBank>,
        shared_expert: Option<(Mlp, Linear)>,
    ) -> Result<Self, String> {
        let num_experts = experts.num_experts();
        let hidden = experts.hidden_size();
        if top_k == 0 || top_k > num_experts {
            return Err(format!("SparseMoe top_k={top_k} 超出专家数 {num_experts}"));
        }
        if gate.inputs() != hidden || gate.outputs() != num_experts {
            return Err("SparseMoe gate 投影尺寸不符".into());
        }
        if let Some((ref mlp, ref s_gate)) = shared_expert {
            let (in_dim, out_dim) = match mlp {
                Mlp::Gated { gate, down, .. } => (gate.inputs(), down.outputs()),
                Mlp::Plain { first, second, .. } => (first.inputs(), second.outputs()),
            };
            if in_dim != hidden
                || out_dim != hidden
                || s_gate.inputs() != hidden
                || s_gate.outputs() != 1
            {
                return Err("SparseMoe shared_expert 或 shared_expert_gate 尺寸不符".into());
            }
        }
        Ok(Self {
            top_k,
            norm_topk_prob,
            gate,
            experts,
            shared_expert,
        })
    }

    /// 从 `{name}.{gate,experts,shared_expert,shared_expert_gate}` 加载常驻内存 MoE 层。
    pub fn load(
        scope: &Scope,
        name: &str,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let experts = Arc::new(InMemoryExperts::load(&sub, "experts")?);
        let gate =
            Linear::load_checked(&sub, "gate", experts.num_experts(), experts.hidden_size())?;
        let shared = if sub.contains("shared_expert.gate_proj.weight") {
            let mlp = Mlp::load(&sub.scope("shared_expert"), Activation::Silu)?;
            let s_gate =
                Linear::load_checked(&sub, "shared_expert_gate", 1, experts.hidden_size())?;
            Some((mlp, s_gate))
        } else {
            None
        };
        Self::new(top_k, norm_topk_prob, gate, experts, shared)
    }

    pub fn hidden_size(&self) -> usize {
        self.experts.hidden_size()
    }

    pub fn run(&self, hidden: &Array) -> Result<Array, String> {
        let h = self.experts.hidden_size();
        if hidden.len() % h != 0 {
            return Err("SparseMoe 输入长度不能整除 hidden_size".into());
        }
        let seq_len = hidden.len() / h;
        if seq_len == 0 {
            return hidden.device().array(Vec::new());
        }
        let device = hidden.device();
        let num_experts = self.experts.num_experts();

        // 1. 路由打分：softmax -> top_k -> 可选重归一化
        let router_logits = self.gate.run(hidden)?.into_vec()?;
        let mut assignments: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];

        for t in 0..seq_len {
            let logits = &router_logits[t * num_experts..(t + 1) * num_experts];
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(f32, usize)> = logits
                .iter()
                .enumerate()
                .map(|(idx, &v)| (exp(v - max_l), idx))
                .collect();
            let denom: f32 = probs.iter().map(|(p, _)| *p).sum();
            let inv_denom = 1.0 / denom;
            for (p, _) in &mut probs {
                *p *= inv_denom;
            }
            probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let top = &mut probs[..self.top_k];
            if self.norm_topk_prob {
                let sum: f32 = top.iter().map(|(p, _)| *p).sum();
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for (p, _) in top.iter_mut() {
                        *p *= inv;
                    }
                }
            }
            for &(weight, expert_idx) in top.iter() {
                per_expert[expert_idx].push((t, weight));
            }
        }
        for (expert_idx, tokens) in per_expert.into_iter().enumerate() {
            if !tokens.is_empty() {
                assignments.push((expert_idx, tokens));
            }
        }

        // 2. 按命中的专家并行计算（只触碰被路由到的专家！）
        type ExpertOutput = (Vec<(usize, f32)>, Vec<f32>);
        let x_host = hidden.to_vec()?;
        let partial_results: Result<Vec<ExpertOutput>, String> = assignments
            .into_par_iter()
            .map(|(expert_idx, tokens)| {
                let mut gathered = vec![0.0f32; tokens.len() * h];
                for (row, &(t, _)) in tokens.iter().enumerate() {
                    gathered[row * h..(row + 1) * h].copy_from_slice(&x_host[t * h..(t + 1) * h]);
                }
                let mut out = vec![0.0f32; tokens.len() * h];
                self.experts
                    .forward_expert(expert_idx, &gathered, &mut out)?;
                Ok((tokens, out))
            })
            .collect();
        let partial_results = partial_results?;

        let mut output = vec![0.0f32; seq_len * h];
        for (tokens, expert_out) in partial_results {
            for (row, &(t, weight)) in tokens.iter().enumerate() {
                let src = &expert_out[row * h..(row + 1) * h];
                let dst = &mut output[t * h..(t + 1) * h];
                for c in 0..h {
                    dst[c] += src[c] * weight;
                }
            }
        }

        // 3. 共享专家 + sigmoid(shared_expert_gate)
        if let Some((ref shared_mlp, ref shared_gate)) = self.shared_expert {
            let shared_out = shared_mlp.run(hidden)?.into_vec()?;
            let gate_logits = shared_gate.run(hidden)?.into_vec()?;
            for t in 0..seq_len {
                let g = sigmoid(gate_logits[t]);
                let src = &shared_out[t * h..(t + 1) * h];
                let dst = &mut output[t * h..(t + 1) * h];
                for c in 0..h {
                    dst[c] += g * src[c];
                }
            }
        }

        device.array(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    #[test]
    fn routes_top_k_experts_and_adds_gated_shared_expert() {
        let (e, h, i_dim, top_k) = (4, 6, 4, 2);
        let gu = test_values(e * 2 * i_dim * h, 10);
        let down = test_values(e * h * i_dim, 20);
        let experts = Arc::new(InMemoryExperts::new(e, h, i_dim, gu, down).unwrap());
        // 构造确定性路由权重：让 expert 2 最高、expert 0 次高
        let mut gate_w = vec![0.0; e * h];
        gate_w[2 * h] = 4.0;
        gate_w[0] = 2.0;
        let gate = Linear::new(gate_w, None, e, h).unwrap();

        let shared_mlp = Mlp::Gated {
            gate: Linear::new(test_values(i_dim * h, 30), None, i_dim, h).unwrap(),
            up: Linear::new(test_values(i_dim * h, 31), None, i_dim, h).unwrap(),
            down: Linear::new(test_values(h * i_dim, 32), None, h, i_dim).unwrap(),
            activation: Activation::Silu,
        };
        let shared_gate = Linear::new(vec![0.0; h], None, 1, h).unwrap();

        let moe = SparseMoe::new(
            top_k,
            true,
            gate,
            experts.clone(),
            Some((shared_mlp.clone(), shared_gate)),
        )
        .unwrap();

        let x = vec![1.0, 0.2, -0.3, 0.5, -0.1, 0.4];
        let actual = moe
            .run(&Array::Host(x.clone()))
            .unwrap()
            .into_vec()
            .unwrap();

        // 手算期望：expert 2 与 expert 0 权重归一化 + 0.5 * shared_mlp(x)
        let e2 = exp(4.0 - 4.0);
        let e0 = exp(2.0 - 4.0);
        let w2 = e2 / (e2 + e0);
        let w0 = e0 / (e2 + e0);
        let mut out2 = vec![0.0; h];
        let mut out0 = vec![0.0; h];
        experts.forward_expert(2, &x, &mut out2).unwrap();
        experts.forward_expert(0, &x, &mut out0).unwrap();
        let shared = shared_mlp.forward(&x);
        let expected: Vec<f32> = (0..h)
            .map(|c| w2 * out2[c] + w0 * out0[c] + 0.5 * shared[c])
            .collect();
        assert_close(&actual, &expected, 1e-6);
    }
}
