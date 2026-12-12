//! 稀疏专家混合层（Sparse MoE：`TopKRouter` + `ExpertBank` + 门控 `shared_expert`）。
//!
//! 专家存储通过 [`ExpertBank`] trait 抽象，使同一套路由与组合逻辑既支持常驻内存的 f32 专家
//! （小模型与测试），也无缝支持后续按需从磁盘／GGUF 量化块读取并带 LRU 缓存的 35B 级大模型。

use std::sync::Arc;

use nncoss_core::Weight;
use nncoss_core::pool::parallel_map;
use nncoss_core::q4::{Activation as QuantActivation, Linear as QuantJob, linear_many};

use super::{Activation, Linear, LinearPrecision, Mlp};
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

/// 常驻内存的专家权重（支持 `F32` / `BF16` / `Q8` / `Q4`）：
/// 每个专家为 `(gate_up_proj [2*intermediate][hidden], down_proj [hidden][intermediate])`。
#[derive(Debug, Clone)]
pub struct InMemoryExperts {
    hidden_size: usize,
    intermediate_size: usize,
    experts: Vec<(Weight, Weight)>,
}

impl InMemoryExperts {
    pub fn new(
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
        gate_up_proj: Vec<f32>,
        down_proj: Vec<f32>,
    ) -> Result<Self, String> {
        let gu_stride = 2 * intermediate_size * hidden_size;
        let d_stride = hidden_size * intermediate_size;
        if num_experts == 0 || hidden_size == 0 || intermediate_size == 0 {
            return Err("InMemoryExperts 维度必须大于 0".into());
        }
        if gate_up_proj.len() != num_experts * gu_stride {
            return Err(format!(
                "gate_up_proj 长度 {} 与 {num_experts}×{}×{hidden_size} 不符",
                gate_up_proj.len(),
                2 * intermediate_size
            ));
        }
        if down_proj.len() != num_experts * d_stride {
            return Err(format!(
                "down_proj 长度 {} 与 {num_experts}×{hidden_size}×{intermediate_size} 不符",
                down_proj.len()
            ));
        }
        let experts = (0..num_experts)
            .map(|e| {
                (
                    Weight::F32(gate_up_proj[e * gu_stride..(e + 1) * gu_stride].to_vec()),
                    Weight::F32(down_proj[e * d_stride..(e + 1) * d_stride].to_vec()),
                )
            })
            .collect();
        Ok(Self {
            hidden_size,
            intermediate_size,
            experts,
        })
    }

    /// 用任意精度的每专家 `(gate_up, down)` 权重列表构造常驻专家库。
    pub fn from_weights(
        hidden_size: usize,
        intermediate_size: usize,
        experts: Vec<(Weight, Weight)>,
    ) -> Result<Self, String> {
        if experts.is_empty() || hidden_size == 0 || intermediate_size == 0 {
            return Err("InMemoryExperts 维度必须大于 0".into());
        }
        let gu_rows = 2 * intermediate_size;
        for (idx, (gu, down)) in experts.iter().enumerate() {
            check_expert_weight(gu, gu_rows, hidden_size, idx, "gate_up_proj")?;
            check_expert_weight(down, hidden_size, intermediate_size, idx, "down_proj")?;
        }
        Ok(Self {
            hidden_size,
            intermediate_size,
            experts,
        })
    }

    /// 从 `{name}.gate_up_proj` 与 `{name}.down_proj` 加载三维打包专家权重（F32）。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let sub = scope.scope(name);
        let gu = sub.load("gate_up_proj")?;
        let down = sub.load("down_proj")?;
        let (num_experts, hidden_size, intermediate_size) =
            parse_expert_shapes(&sub, &gu.shape, &down.shape)?;
        Self::new(
            num_experts,
            hidden_size,
            intermediate_size,
            gu.data,
            down.data,
        )
    }

    /// 从 `{name}.gate_up_proj` 与 `{name}.down_proj` 以紧凑 BF16 直读（节省 50% 内存）。
    pub fn load_bf16(scope: &Scope, name: &str) -> Result<Self, String> {
        let sub = scope.scope(name);
        let gu = sub.load_bf16("gate_up_proj")?;
        let down = sub.load_bf16("down_proj")?;
        let (num_experts, hidden_size, intermediate_size) =
            parse_expert_shapes(&sub, &gu.shape, &down.shape)?;
        let gu_stride = 2 * intermediate_size * hidden_size;
        let d_stride = hidden_size * intermediate_size;
        let experts = (0..num_experts)
            .map(|e| {
                (
                    Weight::BF16(gu.data[e * gu_stride..(e + 1) * gu_stride].to_vec()),
                    Weight::BF16(down.data[e * d_stride..(e + 1) * d_stride].to_vec()),
                )
            })
            .collect();
        Ok(Self {
            hidden_size,
            intermediate_size,
            experts,
        })
    }

    /// 按指定精度加载专家权重：自动识别 3D 打包格式（`gate_up_proj` + `down_proj`）与
    /// 逐专家 2D 格式（`{e}.{gate_proj,up_proj,down_proj}.weight`），`Bf16` 直读、`Q8`/`Q4` 即时量化。
    pub fn load_as(scope: &Scope, name: &str, precision: LinearPrecision) -> Result<Self, String> {
        let sub = scope.scope(name);
        if sub.contains("gate_up_proj") {
            match precision {
                LinearPrecision::F32 => Self::load(scope, name),
                LinearPrecision::Bf16 => Self::load_bf16(scope, name),
                LinearPrecision::Q8(block) => Self::load_bf16(scope, name)?.quantize_q8(block),
                LinearPrecision::Q4 => Self::load_bf16(scope, name)?.quantize_q4(),
            }
        } else if sub.contains("0.gate_proj.weight") {
            Self::load_unfused(&sub, precision)
        } else {
            Err(format!(
                "在 {} 下未找到 3D 打包（gate_up_proj）或逐专家（0.gate_proj.weight）权重",
                sub.prefix()
            ))
        }
    }

    /// 加载逐专家拆分格式：`{e}.gate_proj.weight`、`{e}.up_proj.weight`、`{e}.down_proj.weight`。
    fn load_unfused(sub: &Scope, precision: LinearPrecision) -> Result<Self, String> {
        let mut count = 0usize;
        while sub.contains(&format!("{count}.gate_proj.weight")) {
            count += 1;
        }
        if count == 0 {
            return Err(format!("{} 下没有逐专家权重", sub.prefix()));
        }
        let first_shape = sub.shape("0.gate_proj.weight")?;
        let [intermediate_size, hidden_size] = first_shape[..] else {
            return Err(format!(
                "{} 的形状 {first_shape:?} 不是二维矩阵",
                sub.name("0.gate_proj.weight")
            ));
        };
        let mut experts = Vec::with_capacity(count);
        for e in 0..count {
            let esp = sub.scope(&e.to_string());
            let (gu, down) = match precision {
                LinearPrecision::F32 => {
                    let mut gate =
                        esp.tensor("gate_proj.weight", &[intermediate_size, hidden_size])?;
                    let up = esp.tensor("up_proj.weight", &[intermediate_size, hidden_size])?;
                    gate.extend_from_slice(&up);
                    let down = esp.tensor("down_proj.weight", &[hidden_size, intermediate_size])?;
                    (Weight::F32(gate), Weight::F32(down))
                }
                LinearPrecision::Bf16 => {
                    let mut gate = esp.load_bf16("gate_proj.weight")?;
                    let up = esp.load_bf16("up_proj.weight")?;
                    let down = esp.load_bf16("down_proj.weight")?;
                    if gate.shape != [intermediate_size, hidden_size]
                        || up.shape != [intermediate_size, hidden_size]
                        || down.shape != [hidden_size, intermediate_size]
                    {
                        return Err(format!("专家 {e} 的权重形状不符"));
                    }
                    gate.data.extend_from_slice(&up.data);
                    (Weight::BF16(gate.data), Weight::BF16(down.data))
                }
                LinearPrecision::Q8(block) => {
                    let mut gate =
                        esp.tensor("gate_proj.weight", &[intermediate_size, hidden_size])?;
                    let up = esp.tensor("up_proj.weight", &[intermediate_size, hidden_size])?;
                    gate.extend_from_slice(&up);
                    let down = esp.tensor("down_proj.weight", &[hidden_size, intermediate_size])?;
                    let gu_q =
                        Weight::quantize_q8(&gate, 2 * intermediate_size, hidden_size, block)
                            .map_err(|error| error.to_string())?;
                    let down_q = Weight::quantize_q8(&down, hidden_size, intermediate_size, block)
                        .map_err(|error| error.to_string())?;
                    (gu_q, down_q)
                }
                LinearPrecision::Q4 => {
                    let mut gate =
                        esp.tensor("gate_proj.weight", &[intermediate_size, hidden_size])?;
                    let up = esp.tensor("up_proj.weight", &[intermediate_size, hidden_size])?;
                    gate.extend_from_slice(&up);
                    let down = esp.tensor("down_proj.weight", &[hidden_size, intermediate_size])?;
                    let gu_q = Weight::quantize_q4(&gate, 2 * intermediate_size, hidden_size)
                        .map_err(|error| error.to_string())?;
                    let down_q = Weight::quantize_q4(&down, hidden_size, intermediate_size)
                        .map_err(|error| error.to_string())?;
                    (gu_q, down_q)
                }
            };
            experts.push((gu, down));
        }
        Self::from_weights(hidden_size, intermediate_size, experts)
    }

    /// 量化全部专家权重为 Q8（块长 32 或 64）。
    pub fn quantize_q8(&self, block: usize) -> Result<Self, String> {
        let (h, i_dim) = (self.hidden_size, self.intermediate_size);
        let experts = self
            .experts
            .iter()
            .map(|(gu, down)| {
                let gu_q = Weight::quantize_q8(&gu.clone().into_f32(), 2 * i_dim, h, block)
                    .map_err(|error| error.to_string())?;
                let down_q = Weight::quantize_q8(&down.clone().into_f32(), h, i_dim, block)
                    .map_err(|error| error.to_string())?;
                Ok((gu_q, down_q))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            hidden_size: h,
            intermediate_size: i_dim,
            experts,
        })
    }

    /// 量化全部专家权重为 Q4（每 32 列一组）。
    pub fn quantize_q4(&self) -> Result<Self, String> {
        let (h, i_dim) = (self.hidden_size, self.intermediate_size);
        let experts = self
            .experts
            .iter()
            .map(|(gu, down)| {
                let gu_q = Weight::quantize_q4(&gu.clone().into_f32(), 2 * i_dim, h)
                    .map_err(|error| error.to_string())?;
                let down_q = Weight::quantize_q4(&down.clone().into_f32(), h, i_dim)
                    .map_err(|error| error.to_string())?;
                Ok((gu_q, down_q))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            hidden_size: h,
            intermediate_size: i_dim,
            experts,
        })
    }
}

fn parse_expert_shapes(
    sub: &Scope,
    gu_shape: &[usize],
    down_shape: &[usize],
) -> Result<(usize, usize, usize), String> {
    let (num_experts, two_i, hidden_size) = match gu_shape {
        [e, two_i, h] if two_i % 2 == 0 => (*e, *two_i, *h),
        other => {
            return Err(format!(
                "{} 的形状 {other:?} 不是 3D 专家 gate_up_proj",
                sub.name("gate_up_proj")
            ));
        }
    };
    let intermediate_size = two_i / 2;
    if down_shape != [num_experts, hidden_size, intermediate_size] {
        return Err(format!(
            "{} 的形状 {down_shape:?} 与期望 [{num_experts}, {hidden_size}, {intermediate_size}] 不符",
            sub.name("down_proj"),
        ));
    }
    Ok((num_experts, hidden_size, intermediate_size))
}

fn check_expert_weight(
    weight: &Weight,
    rows: usize,
    columns: usize,
    expert: usize,
    label: &str,
) -> Result<(), String> {
    let expected = rows * columns;
    let valid = match weight {
        Weight::F32(v) => v.len() == expected,
        Weight::BF16(v) => v.len() == expected,
        Weight::Q8(m) => (m.rows, m.columns) == (rows, columns),
        Weight::Q4(m) => (m.rows, m.columns) == (rows, columns),
    };
    if !valid {
        return Err(format!(
            "专家 {expert} 的 {label} 尺寸与 {rows}×{columns} 不符"
        ));
    }
    Ok(())
}

/// 用任意 `Weight` 计算专家的单个投影（F32 走 BLIS `gemm_serial`，其余走 `nncoss-core` 量化核）。
fn run_expert_weight(
    weight: &Weight,
    rows: usize,
    outputs: usize,
    inputs: usize,
    x: &[f32],
    out: &mut [f32],
) {
    match weight {
        Weight::F32(values) => gemm_serial(
            rows,
            outputs,
            inputs,
            Matrix::rows(x, inputs),
            Matrix::transposed(values, inputs),
            out,
            outputs,
            false,
        ),
        other => {
            let mut activations: Vec<QuantActivation> =
                (0..rows).map(|_| QuantActivation::default()).collect();
            linear_many(
                x,
                &mut activations,
                &mut [QuantJob {
                    weight: other,
                    bias: None,
                    output: out,
                }],
            );
        }
    }
}

impl ExpertBank for InMemoryExperts {
    fn num_experts(&self) -> usize {
        self.experts.len()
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
        if expert >= self.experts.len() || x.len() % h != 0 || out.len() != x.len() {
            return Err("InMemoryExperts::forward_expert 参数越界或长度不符".into());
        }
        let rows = x.len() / h;
        let (ref gu_w, ref down_w) = self.experts[expert];
        let mut gate_up = vec![0.0f32; rows * 2 * i_dim];
        run_expert_weight(gu_w, rows, 2 * i_dim, h, x, &mut gate_up);

        let mut mid = vec![0.0f32; rows * i_dim];
        for t in 0..rows {
            let row = &gate_up[t * 2 * i_dim..(t + 1) * 2 * i_dim];
            let (g, u) = row.split_at(i_dim);
            let dst = &mut mid[t * i_dim..(t + 1) * i_dim];
            for j in 0..i_dim {
                dst[j] = silu(g[j]) * u[j];
            }
        }

        run_expert_weight(down_w, rows, h, i_dim, &mid, out);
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

    /// 从 `{name}.{gate,experts,shared_expert,shared_expert_gate}` 加载常驻内存 MoE 层（F32）。
    pub fn load(
        scope: &Scope,
        name: &str,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> Result<Self, String> {
        Self::load_as(scope, name, top_k, norm_topk_prob, LinearPrecision::F32)
    }

    /// 同 [`load`](Self::load)，专家与共享专家以紧凑 BF16 权重直读（节省 50% 内存）。
    pub fn load_bf16(
        scope: &Scope,
        name: &str,
        top_k: usize,
        norm_topk_prob: bool,
    ) -> Result<Self, String> {
        Self::load_as(scope, name, top_k, norm_topk_prob, LinearPrecision::Bf16)
    }

    /// 按指定精度加载常驻内存 MoE 层（路由 gate 与 shared_expert_gate 始终保持 f32）。
    pub fn load_as(
        scope: &Scope,
        name: &str,
        top_k: usize,
        norm_topk_prob: bool,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let experts = Arc::new(InMemoryExperts::load_as(&sub, "experts", precision)?);
        let gate =
            Linear::load_checked(&sub, "gate", experts.num_experts(), experts.hidden_size())?;
        let shared = if sub.contains("shared_expert.gate_proj.weight") {
            let mlp = Mlp::load_as(&sub.scope("shared_expert"), Activation::Silu, precision)?;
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
        let partial_results: Vec<Result<ExpertOutput, String>> = parallel_map(
            assignments.len(),
            h * self.experts.intermediate_size(),
            &|idx| {
                let (expert_idx, ref tokens) = assignments[idx];
                let mut gathered = vec![0.0f32; tokens.len() * h];
                for (row, &(t, _)) in tokens.iter().enumerate() {
                    gathered[row * h..(row + 1) * h].copy_from_slice(&x_host[t * h..(t + 1) * h]);
                }
                let mut out = vec![0.0f32; tokens.len() * h];
                self.experts
                    .forward_expert(expert_idx, &gathered, &mut out)?;
                Ok((tokens.clone(), out))
            },
        );
        let partial_results: Vec<ExpertOutput> =
            partial_results.into_iter().collect::<Result<_, _>>()?;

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

        // 量化专家（Q8 与 Q4）应与 f32 参考一致。
        let experts_q8 = Arc::new(experts.quantize_q8(32).unwrap());
        let moe_q8 = SparseMoe::new(
            top_k,
            true,
            Linear::new(
                {
                    let mut g = vec![0.0; e * h];
                    g[2 * h] = 4.0;
                    g[0] = 2.0;
                    g
                },
                None,
                e,
                h,
            )
            .unwrap(),
            experts_q8,
            Some((
                shared_mlp.clone(),
                Linear::new(vec![0.0; h], None, 1, h).unwrap(),
            )),
        )
        .unwrap();
        let actual_q8 = moe_q8
            .run(&Array::Host(x.clone()))
            .unwrap()
            .into_vec()
            .unwrap();
        assert_close(&actual_q8, &expected, 0.05);

        let experts_q4 = Arc::new(experts.quantize_q4().unwrap());
        let mut out2_q4 = vec![0.0; h];
        experts_q4.forward_expert(2, &x, &mut out2_q4).unwrap();
        assert_close(&out2_q4, &out2, 0.25);
    }
}
