//! 稀疏专家混合层（Sparse MoE：`TopKRouter` + `ExpertBank` + 门控 `shared_expert`）。
//!
//! 专家存储通过 [`ExpertBank`] trait 抽象，使同一套路由与组合逻辑既支持常驻内存的 f32 专家
//! （小模型与测试），也无缝支持后续按需从磁盘／GGUF 量化块读取并带 LRU 缓存的 35B 级大模型。

use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(nncoss_gpu)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

use nncoss_core::Weight;
use nncoss_core::gguf::{GgmlType, Gguf, Q8KActivation, RawGgmlView, dot_row};
use nncoss_core::pool::{SharedPtr, parallel_for, parallel_map};
use nncoss_core::q4::{Activation as QuantActivation, Linear as QuantJob, linear_many};

use super::{Activation, Linear, LinearPrecision, Mlp};
use crate::device::{Array, Device};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error};
use crate::gemm::{Matrix, gemm_serial};
use crate::math::{exp, sigmoid, silu};
use crate::package::{ExpertPagesEntry, Package, QuantEncoding};
use crate::weights::Scope;

#[cfg(nncoss_gpu)]
#[path = "moe_gpu.rs"]
mod gpu;
#[cfg(nncoss_gpu)]
pub use gpu::GroupedGpuStats;

/// 专家权重后端接口：负责对选中的单个专家执行 SwiGLU MLP 前向。
pub trait ExpertBank: Send + Sync {
    fn num_experts(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn intermediate_size(&self) -> usize;

    /// 对输入批次 `x`（`[n_tokens][hidden_size]`）计算第 `expert` 个专家的输出并写入 `out`
    ///（`[n_tokens][hidden_size]`）。
    fn forward_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String>;

    /// 单 token 解码快路径：对已路由的 `selected = [(expert_id, weight)]` 批量执行
    /// 两阶段并发预加载与细粒度按行并行计算，并直接加权累加写入 `out`（长度 `hidden_size`）。
    /// 返回 `Ok(true)` 表示已完成；返回 `Ok(false)` 回退逐专家通用路径。
    fn forward_decode_weighted(
        &self,
        selected: &[(usize, f32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let _ = (selected, x, out);
        Ok(false)
    }

    /// 返回分页布局供设备端合批读取，其他专家库沿用逐矩阵接口。
    #[cfg(nncoss_gpu)]
    fn as_paged(&self) -> Option<&PagedQuantExperts> {
        None
    }

    /// 只检查模型元数据，不读专家页，不分配显存。
    #[cfg(nncoss_gpu)]
    fn validate_gpu(&self) -> Result<(), String> {
        Err("该专家库尚未实现 GPU 分组批处理".into())
    }

    /// 每个条目是专家编号和该专家对应的输入行，返回顺序与输入相同。
    /// 该接口禁止把计算静默交回 CPU。
    #[cfg(nncoss_gpu)]
    fn forward_gpu_batch(
        &self,
        _inputs: &[(usize, DeviceArray)],
    ) -> Result<Vec<DeviceArray>, String> {
        Err("该专家库尚未实现 GPU 分组批处理".into())
    }

    /// 统计当前选中专家中不在内存缓存里的冷专家数量（O(1) 元数据查询，供 CPU+GPU 自适应协同决策）。
    fn count_cache_misses(&self, selected: &[(usize, f32)]) -> Option<usize> {
        let _ = selected;
        None
    }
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
        Weight::Gguf(m) => (m.rows, m.columns) == (rows, columns),
    };
    if !valid {
        return Err(format!(
            "专家 {expert} 的 {label} 尺寸与 {rows}×{columns} 不符"
        ));
    }
    Ok(())
}

/// 用任意 `Weight` 计算专家的单个投影（F32 走 BLIS `gemm_serial`，GGUF 块直接串行融合点积以
/// 避免与外层按专家并行冲突，其余走 `nncoss-core` 量化核）。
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
        Weight::Gguf(matrix) if matrix.uses_q8k() => {
            let mut acts: Vec<Q8KActivation> = Vec::with_capacity(rows);
            for t in 0..rows {
                let mut act = Q8KActivation::default();
                act.quantize(&x[t * inputs..(t + 1) * inputs]);
                acts.push(act);
            }
            unsafe {
                matrix.compute_rows_q8k(&acts, 0..outputs, None, out.as_mut_ptr(), outputs);
            }
        }
        Weight::Gguf(matrix) => {
            for t in 0..rows {
                let x_row = &x[t * inputs..(t + 1) * inputs];
                let dst = &mut out[t * outputs..(t + 1) * outputs];
                for (r, slot) in dst.iter_mut().enumerate() {
                    let row_bytes = &matrix.bytes[r * matrix.row_bytes..(r + 1) * matrix.row_bytes];
                    *slot = dot_row(matrix.ty, row_bytes, x_row);
                }
            }
        }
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

#[derive(Clone)]
struct GgmlRegion {
    ty: GgmlType,
    row_bytes: usize,
    range: std::ops::Range<usize>,
}

impl GgmlRegion {
    #[inline]
    fn slice<'a>(&self, slab: &'a [u8], columns: usize) -> RawGgmlView<'a> {
        RawGgmlView {
            ty: self.ty,
            bytes: &slab[self.range.clone()],
            row_bytes: self.row_bytes,
            columns,
        }
    }
}

#[inline]
fn compute_ggml_view_1tok(
    view: RawGgmlView<'_>,
    input: &[f32],
    act: &QuantActivation,
    rows: std::ops::Range<usize>,
    out: &mut [f32],
) {
    if view.uses_q8k() {
        unsafe {
            view.compute_rows_q8k_single(
                &act.gguf.blocks[..view.columns / 256],
                rows,
                None,
                out.as_mut_ptr(),
            );
        }
    } else {
        for (slot, row) in out.iter_mut().zip(rows) {
            *slot = dot_row(
                view.ty,
                &view.bytes[row * view.row_bytes..(row + 1) * view.row_bytes],
                input,
            );
        }
    }
}

fn compute_ggml_view_many(
    view: RawGgmlView<'_>,
    input: &[f32],
    acts: &[Q8KActivation],
    rows: std::ops::Range<usize>,
    out: &mut [f32],
    stride: usize,
) {
    if view.uses_q8k() {
        unsafe {
            view.compute_rows_q8k(acts, rows, None, out.as_mut_ptr(), stride);
        }
    } else {
        unsafe {
            view.compute_rows_f32(input, rows, None, out.as_mut_ptr(), stride);
        }
    }
}

enum ExpertRef<'a> {
    Fused {
        gate_up: &'a Weight,
        down: &'a Weight,
    },
    Split {
        gate: &'a Weight,
        up: &'a Weight,
        down: &'a Weight,
    },
    /// 零拷贝连续专家整页（`.nncoss` 单次 `pread` 读入的一块连续字节，直接命中 Q8_K AVX2 核）。
    GgmlSlab {
        gate: RawGgmlView<'a>,
        up: Option<RawGgmlView<'a>>,
        down: RawGgmlView<'a>,
    },
}

#[derive(Clone, Copy)]
struct QuantNeeds {
    q4: bool,
    q8_block: Option<usize>,
    q8k: bool,
}

fn inspect_weight_needs(weight: &Weight, needs: &mut QuantNeeds) -> bool {
    match weight {
        Weight::Q4(_) => needs.q4 = true,
        Weight::Q8(m) => {
            if let Some(prev) = needs.q8_block
                && prev != m.block()
            {
                return false;
            }
            needs.q8_block = Some(m.block());
        }
        Weight::Gguf(m) if m.uses_q8k() => needs.q8k = true,
        _ => {}
    }
    true
}

fn quantize_1tok(input: &[f32], needs: QuantNeeds) -> QuantActivation {
    let mut act = QuantActivation::default();
    if needs.q4 {
        act.quantize(input);
    }
    if let Some(block) = needs.q8_block {
        act.int8.quantize(input, block);
    }
    if needs.q8k {
        act.gguf.quantize(input);
    }
    act
}

/// 单 token 细粒度按行并行 MoE 核心：
/// - 输入 `x` 仅量化一次，所有活跃专家共享同一份 `QuantActivation`；
/// - 阶段 1：`gate` + `up` + `silu(g) * u` 按 32 行切块覆盖全部 `k` 个专家，彻底消除按专家分发的尾延迟；
/// - 阶段 2：`down` 按 32 输出行切块并直接在栈上融合 `Σ w_e · down_e(mid_e)`，零中间专家输出分配。
fn run_weighted_experts_decode(
    experts: &[ExpertRef<'_>],
    router_weights: &[f32],
    h: usize,
    i_dim: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    const TILE: usize = 32;
    const MIN_PAR_WORK: usize = 32_768;

    let k = experts.len();
    if k == 0 {
        out.fill(0.0);
        return true;
    }

    let mut gu_needs = QuantNeeds {
        q4: false,
        q8_block: None,
        q8k: false,
    };
    let mut down_needs = QuantNeeds {
        q4: false,
        q8_block: None,
        q8k: false,
    };
    for exp in experts {
        match *exp {
            ExpertRef::Fused { gate_up, down } => {
                if !inspect_weight_needs(gate_up, &mut gu_needs)
                    || !inspect_weight_needs(down, &mut down_needs)
                {
                    return false;
                }
            }
            ExpertRef::Split { gate, up, down } => {
                if !inspect_weight_needs(gate, &mut gu_needs)
                    || !inspect_weight_needs(up, &mut gu_needs)
                    || !inspect_weight_needs(down, &mut down_needs)
                {
                    return false;
                }
            }
            ExpertRef::GgmlSlab { gate, up, down } => {
                if gate.uses_q8k() || up.is_some_and(|u| u.uses_q8k()) {
                    gu_needs.q8k = true;
                }
                if down.uses_q8k() {
                    down_needs.q8k = true;
                }
            }
        }
    }

    let x_act = quantize_1tok(x, gu_needs);
    let work = k.saturating_mul(i_dim).saturating_mul(h);

    // 阶段 1：全部活跃专家的 gate + up + silu(g) * u 写入扁平 mid[k * i_dim]
    let tiles_per_exp = i_dim.div_ceil(TILE);
    let total_gu_tasks = k * tiles_per_exp;
    let mut mid = vec![0.0_f32; k * i_dim];
    let mid_ptr = SharedPtr(mid.as_mut_ptr());
    let run_gu = |task: usize| {
        let e = task / tiles_per_exp;
        let tile = task % tiles_per_exp;
        let r0 = tile * TILE;
        let r1 = (r0 + TILE).min(i_dim);
        let len = r1 - r0;
        let mut g_buf = [0.0_f32; TILE];
        let mut u_buf = [0.0_f32; TILE];
        match &experts[e] {
            ExpertRef::Fused { gate_up, .. } => {
                gate_up.compute_rows_1tok(x, &x_act, r0..r1, None, &mut g_buf[..len]);
                gate_up.compute_rows_1tok(
                    x,
                    &x_act,
                    (i_dim + r0)..(i_dim + r1),
                    None,
                    &mut u_buf[..len],
                );
            }
            ExpertRef::Split { gate, up, .. } => {
                gate.compute_rows_1tok(x, &x_act, r0..r1, None, &mut g_buf[..len]);
                up.compute_rows_1tok(x, &x_act, r0..r1, None, &mut u_buf[..len]);
            }
            ExpertRef::GgmlSlab { gate, up, .. } => {
                compute_ggml_view_1tok(*gate, x, &x_act, r0..r1, &mut g_buf[..len]);
                if let Some(u) = up {
                    compute_ggml_view_1tok(*u, x, &x_act, r0..r1, &mut u_buf[..len]);
                } else {
                    compute_ggml_view_1tok(
                        *gate,
                        x,
                        &x_act,
                        (i_dim + r0)..(i_dim + r1),
                        &mut u_buf[..len],
                    );
                }
            }
        }
        // SAFETY: 每个 (e, tile) 独占 mid[e * i_dim + r0 .. e * i_dim + r1]。
        let dst = unsafe { std::slice::from_raw_parts_mut(mid_ptr.get().add(e * i_dim + r0), len) };
        for j in 0..len {
            dst[j] = silu(g_buf[j]) * u_buf[j];
        }
    };
    if work < MIN_PAR_WORK {
        for task in 0..total_gu_tasks {
            run_gu(task);
        }
    } else {
        parallel_for(total_gu_tasks, &run_gu);
    }

    // 阶段 2：按专家量化 mid[e]（通常仅 8 × 512 浮点），再按输出行 32 行切块融合加权归约
    let mid_acts: Vec<QuantActivation> = (0..k)
        .map(|e| quantize_1tok(&mid[e * i_dim..(e + 1) * i_dim], down_needs))
        .collect();

    let tiles_h = h.div_ceil(TILE);
    let out_ptr = SharedPtr(out.as_mut_ptr());
    let run_down = |tile: usize| {
        let r0 = tile * TILE;
        let r1 = (r0 + TILE).min(h);
        let len = r1 - r0;
        let mut acc = [0.0_f32; TILE];
        let mut tmp = [0.0_f32; TILE];
        for e in 0..k {
            let m = &mid[e * i_dim..(e + 1) * i_dim];
            let w = router_weights[e];
            match &experts[e] {
                ExpertRef::Fused { down, .. } | ExpertRef::Split { down, .. } => {
                    down.compute_rows_1tok(m, &mid_acts[e], r0..r1, None, &mut tmp[..len]);
                }
                ExpertRef::GgmlSlab { down, .. } => {
                    compute_ggml_view_1tok(*down, m, &mid_acts[e], r0..r1, &mut tmp[..len]);
                }
            }
            for j in 0..len {
                acc[j] += w * tmp[j];
            }
        }
        // SAFETY: 每个 tile 独占 out[r0..r1]。
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r0), len) };
        dst.copy_from_slice(&acc[..len]);
    };
    if work < MIN_PAR_WORK {
        for tile in 0..tiles_h {
            run_down(tile);
        }
    } else {
        parallel_for(tiles_h, &run_down);
    }
    true
}

/// 跨全部 MoE 层共享的专家缓存统计信息。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
}

enum CachedExpertWeights {
    Fused {
        gate_up: Weight,
        down: Weight,
    },
    Split {
        gate: Weight,
        up: Weight,
        down: Weight,
    },
    /// `.nncoss` 单次 `pread` 读入的零拷贝连续专家整页（1 次分配、0 次二次拷贝）。
    GgmlSlab {
        bytes: Vec<u8>,
        gate: GgmlRegion,
        up: Option<GgmlRegion>,
        down: GgmlRegion,
    },
}

type ExpertKey = (usize, usize);
// None groups weights that cannot be recycled as a contiguous slab.
type PageClass = Option<usize>;
type Rank = (bool, u64, ExpertKey);

struct LruEntry {
    // Ordinary hits only update the live timestamps. Defer moving the page
    // in the eviction index until it becomes a candidate.
    indexed_stamp: u64,
    indexed_until: u64,
    // A recently reused page can survive a one-pass scan of other experts.
    keep_until: u64,
    weights: Arc<CachedExpertWeights>,
    bytes: usize,
    stamp: u64,
}

/// 回收池中最多保留的已映射专家页缓冲个数（消除大页频繁 `mmap`/`munmap` 与零填充缺页）。
const MAX_RECYCLED_SLABS: usize = 16;

impl LruEntry {
    fn class(&self) -> PageClass {
        match self.weights.as_ref() {
            CachedExpertWeights::GgmlSlab { bytes, .. } => Some(bytes.len()),
            _ => None,
        }
    }

    fn rank(&self, key: ExpertKey) -> Rank {
        (self.indexed_until != 0, self.indexed_stamp, key)
    }
}

struct LruState {
    entries: HashMap<ExpertKey, LruEntry>,
    // One rank per live page and at most one scheduled expiry per rank.
    // Global eviction only needs the head of each distinct page size.
    by_class: BTreeMap<PageClass, BTreeSet<Rank>>,
    expirations: BTreeSet<(u64, ExpertKey)>,
    free_slabs: Vec<Vec<u8>>,
    clock: u64,
    used_bytes: usize,
    budget_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl LruState {
    fn remove(&mut self, key: ExpertKey) -> Option<Arc<CachedExpertWeights>> {
        let entry = self.entries.remove(&key)?;
        let class = entry.class();
        let order = self.by_class.get_mut(&class).unwrap();
        order.remove(&entry.rank(key));
        if order.is_empty() {
            self.by_class.remove(&class);
        }
        if entry.indexed_until != 0 {
            self.expirations.remove(&(entry.indexed_until, key));
        }
        self.used_bytes -= entry.bytes;
        Some(entry.weights)
    }

    fn refresh(&mut self, key: ExpertKey) {
        let entry = self.entries.get_mut(&key).unwrap();
        let order = self.by_class.get_mut(&entry.class()).unwrap();
        order.remove(&entry.rank(key));
        if entry.indexed_until != 0 {
            self.expirations.remove(&(entry.indexed_until, key));
        }
        entry.indexed_stamp = entry.stamp;
        entry.indexed_until = if entry.keep_until > self.clock {
            self.expirations.insert((entry.keep_until, key));
            entry.keep_until
        } else {
            0
        };
        order.insert(entry.rank(key));
    }

    // A hit can only make a page newer or protect it. Expiration is the one
    // exception, so repair expired ranks first. Every remaining rank is then
    // a lower bound: once the earliest eligible rank is current, it wins.
    fn evict(&mut self, recycle_len: Option<usize>) -> Option<Arc<CachedExpertWeights>> {
        while let Some(&(until, key)) = self.expirations.first() {
            if until > self.clock {
                break;
            }
            self.refresh(key);
        }
        loop {
            let &(_, stamp, key) = if let Some(len) = recycle_len {
                self.by_class
                    .get(&Some(len))?
                    .iter()
                    .find(|(_, _, key)| Arc::strong_count(&self.entries[key].weights) == 1)?
            } else {
                self.by_class.values().filter_map(BTreeSet::first).min()?
            };
            if self.entries[&key].stamp == stamp {
                self.evictions += 1;
                return self.remove(key);
            }
            self.refresh(key);
        }
    }
}

/// 跨模型全部 MoE 层共享的有界 LRU 量化专家页缓存（默认上限 2 GiB，可按宿主内存配置）。
///
/// 锁只用于缓存元数据查询与淘汰，磁盘读取、大页内存释放与 SwiGLU 矩阵计算均在锁外并发执行；
/// 被淘汰的 `.nncoss` 连续专家页直接回收到预映射缓冲池，供下一次冷专家 `pread` 零缺页复用。
pub struct PagedExpertCache {
    state: Mutex<LruState>,
    #[cfg(nncoss_gpu)]
    device_pages: gpu::DevicePages,
}

impl PagedExpertCache {
    /// 默认预算：2 GiB（35B-A3B Q4_K 每专家约 1.77 MB，可常驻约 1,150 个热专家）。
    pub const DEFAULT_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

    pub fn new(budget_bytes: usize) -> Self {
        Self {
            #[cfg(nncoss_gpu)]
            device_pages: gpu::DevicePages::new(budget_bytes),
            state: Mutex::new(LruState {
                entries: HashMap::new(),
                by_class: BTreeMap::new(),
                expirations: BTreeSet::new(),
                free_slabs: Vec::new(),
                clock: 0,
                used_bytes: 0,
                budget_bytes,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    pub fn stats(&self) -> ExpertCacheStats {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ExpertCacheStats {
            hits: guard.hits,
            misses: guard.misses,
            evictions: guard.evictions,
            entries: guard.entries.len(),
            used_bytes: guard.used_bytes,
            budget_bytes: guard.budget_bytes,
        }
    }

    fn count_misses(&self, layer_id: usize, selected: &[(usize, f32)]) -> usize {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        selected
            .iter()
            .filter(|&&(expert, _)| !guard.entries.contains_key(&(layer_id, expert)))
            .count()
    }

    fn get(&self, key: (usize, usize)) -> Option<Arc<CachedExpertWeights>> {
        self.lookup(key, false)
    }

    fn lookup(&self, key: (usize, usize), protect: bool) -> Option<Arc<CachedExpertWeights>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.clock = guard.clock.wrapping_add(1);
        let stamp = guard.clock;
        let horizon = stamp.saturating_add(guard.entries.len() as u64 * 2);
        if let Some(entry) = guard.entries.get_mut(&key) {
            entry.stamp = stamp;
            if protect {
                entry.keep_until = horizon;
            }
            let weights = Arc::clone(&entry.weights);
            // Concurrent reclamation can shrink the cache between hits.
            // An earlier deadline would invalidate the indexed lower bound.
            if protect && horizon < entry.indexed_until {
                guard.refresh(key);
            }
            guard.hits += 1;
            return Some(weights);
        }
        guard.misses += 1;
        None
    }

    /// 取出一个长度恰好为 `len` 的已预映射物理页缓冲；若缓存已满且池为空，则就地预淘汰最旧的
    /// 独占 `GgmlSlab` 条目，使下一次 `pread` 零 `mmap`/`munmap`、零内核零填充缺页。
    fn take_slab(&self, len: usize) -> Option<Vec<u8>> {
        let pre_evicted = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.free_slabs.iter().position(|buf| buf.len() == len) {
                return Some(guard.free_slabs.swap_remove(pos));
            }
            if guard.budget_bytes > 0
                && len <= guard.budget_bytes
                && len > guard.budget_bytes - guard.used_bytes
            {
                guard.evict(Some(len))
            } else {
                None
            }
        };
        if let Some(arc) = pre_evicted
            && let Ok(CachedExpertWeights::GgmlSlab { bytes, .. }) = Arc::try_unwrap(arc)
        {
            return Some(bytes);
        }
        None
    }

    fn insert(&self, key: (usize, usize), weights: Arc<CachedExpertWeights>, bytes: usize) {
        let mut evicted: Vec<Arc<CachedExpertWeights>> = Vec::new();
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.budget_bytes == 0 {
                return;
            }
            if let Some(old) = guard.remove(key) {
                evicted.push(old);
            }
            if bytes <= guard.budget_bytes {
                while bytes > guard.budget_bytes - guard.used_bytes {
                    let victim = guard
                        .evict(None)
                        .expect("超出缓存预算时必须存在可淘汰的专家页");
                    evicted.push(victim);
                }
                guard.clock = guard.clock.wrapping_add(1);
                let stamp = guard.clock;
                let entry = LruEntry {
                    indexed_stamp: stamp,
                    indexed_until: 0,
                    keep_until: 0,
                    weights,
                    bytes,
                    stamp,
                };
                guard
                    .by_class
                    .entry(entry.class())
                    .or_default()
                    .insert(entry.rank(key));
                guard.used_bytes += bytes;
                guard.entries.insert(key, entry);
            }
        }
        // 在锁外回收/释放被淘汰的大页，避免持锁触发 munmap
        if !evicted.is_empty() {
            let mut slabs = Vec::new();
            for arc in evicted {
                if let Ok(CachedExpertWeights::GgmlSlab { bytes, .. }) = Arc::try_unwrap(arc) {
                    slabs.push(bytes);
                }
            }
            if !slabs.is_empty() {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                for buf in slabs {
                    if guard.free_slabs.len() < MAX_RECYCLED_SLABS {
                        guard.free_slabs.push(buf);
                    }
                }
            }
        }
    }
}

enum GgufExpertLayout {
    Fused {
        gate_up: String,
        down: String,
    },
    Split {
        gate: String,
        up: String,
        down: String,
    },
}

enum PagedExpertSource {
    Gguf {
        gguf: Arc<Gguf>,
        layout: GgufExpertLayout,
    },
    /// 原生 `.nncoss` 4 KiB 对齐连续专家页（单次无 `bzero` `pread` 读取整个专家）。
    NncossPages {
        package: Arc<Package>,
        entry: ExpertPagesEntry,
    },
}

/// 按需从 `.nncoss` 连续专家页或 GGUF 读取并经共享有界 LRU 缓存执行的量化专家库
/// （支持 35B+ MoE 在小内存主机高速运行）。
pub struct PagedQuantExperts {
    layer_id: usize,
    source: PagedExpertSource,
    cache: Arc<PagedExpertCache>,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
}

impl PagedQuantExperts {
    /// 打开原生 `.nncoss` 模型包中第 `layer_id` 层的 4 KiB 对齐连续专家页（1 次 `pread` / 专家）。
    pub fn open_nncoss_pages(
        layer_id: usize,
        package: Arc<Package>,
        group: &str,
        name: &str,
        cache: Arc<PagedExpertCache>,
    ) -> Result<Self, String> {
        let entry = package
            .expert_pages(group, name)
            .ok_or_else(|| format!("{} 中缺少专家页 {group}:{name}", package.path().display()))?
            .clone();
        let spec = entry.spec;
        Ok(Self {
            layer_id,
            source: PagedExpertSource::NncossPages { package, entry },
            cache,
            num_experts: spec.num_experts,
            hidden_size: spec.hidden,
            intermediate_size: spec.intermediate,
        })
    }

    /// 打开 GGUF 中第 `layer_id` 层的 3D 专家权重：自动识别独立
    /// `{prefix}.ffn_gate_exps.weight` + `{prefix}.ffn_up_exps.weight` 或融合
    /// `{prefix}.ffn_gate_up_exps.weight`，配合 `{prefix}.ffn_down_exps.weight`。
    pub fn open_gguf(
        layer_id: usize,
        gguf: Arc<Gguf>,
        cache: Arc<PagedExpertCache>,
        prefix: &str,
    ) -> Result<Self, String> {
        let down_name = format!("{prefix}.ffn_down_exps.weight");
        let down_info = gguf.tensor_info(&down_name)?;
        let [intermediate_size, hidden_size, num_experts] = down_info.dims[..] else {
            return Err(format!(
                "{down_name} 的形状 {:?} 不是 3D 专家 down 权重",
                down_info.dims
            ));
        };
        let gate_name = format!("{prefix}.ffn_gate_exps.weight");
        let up_name = format!("{prefix}.ffn_up_exps.weight");
        let gate_up_name = format!("{prefix}.ffn_gate_up_exps.weight");

        let layout = if gguf.contains(&gate_name) && gguf.contains(&up_name) {
            let g_info = gguf.tensor_info(&gate_name)?;
            let u_info = gguf.tensor_info(&up_name)?;
            if g_info.dims != [hidden_size, intermediate_size, num_experts]
                || u_info.dims != [hidden_size, intermediate_size, num_experts]
            {
                return Err(format!(
                    "{prefix} 专家 gate/up 形状与 down ({intermediate_size}×{hidden_size}×{num_experts}) 不符"
                ));
            }
            GgufExpertLayout::Split {
                gate: gate_name,
                up: up_name,
                down: down_name,
            }
        } else if gguf.contains(&gate_up_name) {
            let gu_info = gguf.tensor_info(&gate_up_name)?;
            if gu_info.dims != [hidden_size, 2 * intermediate_size, num_experts] {
                return Err(format!(
                    "{gate_up_name} 形状 {:?} 与期望 [{hidden_size}, {}, {num_experts}] 不符",
                    gu_info.dims,
                    2 * intermediate_size
                ));
            }
            GgufExpertLayout::Fused {
                gate_up: gate_up_name,
                down: down_name,
            }
        } else {
            return Err(format!(
                "GGUF 中缺少 {prefix} 的专家权重（ffn_gate_exps / ffn_gate_up_exps）"
            ));
        };

        Ok(Self {
            layer_id,
            source: PagedExpertSource::Gguf { gguf, layout },
            cache,
            num_experts,
            hidden_size,
            intermediate_size,
        })
    }

    fn read_expert_uncached(
        &self,
        expert: usize,
    ) -> Result<(Arc<CachedExpertWeights>, usize), String> {
        match &self.source {
            PagedExpertSource::Gguf { gguf, layout } => match layout {
                GgufExpertLayout::Fused { gate_up, down } => {
                    let gu_mat = gguf.read_expert_slice(gate_up, expert)?;
                    let d_mat = gguf.read_expert_slice(down, expert)?;
                    let bytes = gu_mat.byte_len() + d_mat.byte_len();
                    let weights = CachedExpertWeights::Fused {
                        gate_up: Weight::Gguf(gu_mat),
                        down: Weight::Gguf(d_mat),
                    };
                    Ok((Arc::new(weights), bytes))
                }
                GgufExpertLayout::Split { gate, up, down } => {
                    let g_mat = gguf.read_expert_slice(gate, expert)?;
                    let u_mat = gguf.read_expert_slice(up, expert)?;
                    let d_mat = gguf.read_expert_slice(down, expert)?;
                    let bytes = g_mat.byte_len() + u_mat.byte_len() + d_mat.byte_len();
                    let weights = CachedExpertWeights::Split {
                        gate: Weight::Gguf(g_mat),
                        up: Weight::Gguf(u_mat),
                        down: Weight::Gguf(d_mat),
                    };
                    Ok((Arc::new(weights), bytes))
                }
            },
            PagedExpertSource::NncossPages { package, entry } => {
                // 单次 4 KiB 对齐 pread：优先复用已映射回收页，零 mmap/munmap 与零填充缺页
                let spec = entry.spec;
                let slab = match self.cache.take_slab(spec.page_bytes) {
                    Some(mut recycled) => {
                        package.read_expert_page_into(entry, expert, &mut recycled)?;
                        recycled
                    }
                    None => package.read_expert_page(entry, expert)?,
                };
                let g_end = spec.gate_bytes;
                let u_end = g_end + spec.up_bytes;
                let d_end = u_end + spec.down_bytes;
                // 若三者皆为原生 GGML 块编码（如 Q4_K / Q5_K / Q6_K），直接零拷贝保留整页！
                if let (QuantEncoding::Ggml(gate_ty), QuantEncoding::Ggml(down_ty)) =
                    (spec.gate_encoding, spec.down_encoding)
                    && spec
                        .up_encoding
                        .is_none_or(|enc| matches!(enc, QuantEncoding::Ggml(_)))
                {
                    let gate_rb = gate_ty
                        .row_bytes(spec.hidden)
                        .ok_or("专家页 gate 列宽与块长不兼容")?;
                    let down_rb = down_ty
                        .row_bytes(spec.intermediate)
                        .ok_or("专家页 down 列宽与块长不兼容")?;
                    let up = match spec.up_encoding {
                        Some(QuantEncoding::Ggml(up_ty)) => {
                            let up_rb = up_ty
                                .row_bytes(spec.hidden)
                                .ok_or("专家页 up 列宽与块长不兼容")?;
                            Some(GgmlRegion {
                                ty: up_ty,
                                row_bytes: up_rb,
                                range: g_end..u_end,
                            })
                        }
                        None => None,
                        _ => unreachable!(),
                    };
                    let bytes = slab.len();
                    return Ok((
                        Arc::new(CachedExpertWeights::GgmlSlab {
                            bytes: slab,
                            gate: GgmlRegion {
                                ty: gate_ty,
                                row_bytes: gate_rb,
                                range: 0..g_end,
                            },
                            up,
                            down: GgmlRegion {
                                ty: down_ty,
                                row_bytes: down_rb,
                                range: u_end..d_end,
                            },
                        }),
                        bytes,
                    ));
                }
                // 原生 Q4 / Q8 / 混合编码：由整页切出权重
                let down = spec.down_encoding.into_weight(
                    spec.hidden,
                    spec.intermediate,
                    slab[u_end..d_end].to_vec(),
                )?;
                let weights = match spec.up_encoding {
                    Some(up_enc) => {
                        let gate = spec.gate_encoding.into_weight(
                            spec.intermediate,
                            spec.hidden,
                            slab[0..g_end].to_vec(),
                        )?;
                        let up = up_enc.into_weight(
                            spec.intermediate,
                            spec.hidden,
                            slab[g_end..u_end].to_vec(),
                        )?;
                        CachedExpertWeights::Split { gate, up, down }
                    }
                    None => {
                        let gate_up = spec.gate_encoding.into_weight(
                            2 * spec.intermediate,
                            spec.hidden,
                            slab[0..g_end].to_vec(),
                        )?;
                        CachedExpertWeights::Fused { gate_up, down }
                    }
                };
                Ok((Arc::new(weights), spec.page_bytes))
            }
        }
    }

    #[cfg(nncoss_gpu)]
    fn load_expert_hot(&self, expert: usize) -> Result<Arc<CachedExpertWeights>, String> {
        self.load_cached(expert, true)
    }

    fn load_expert(&self, expert: usize) -> Result<Arc<CachedExpertWeights>, String> {
        self.load_cached(expert, false)
    }

    fn load_cached(
        &self,
        expert: usize,
        protect: bool,
    ) -> Result<Arc<CachedExpertWeights>, String> {
        let key = (self.layer_id, expert);
        if let Some(hit) = self.cache.lookup(key, protect) {
            return Ok(hit);
        }
        let (weights, bytes) = self.read_expert_uncached(expert)?;
        self.cache.insert(key, Arc::clone(&weights), bytes);
        Ok(weights)
    }
}

impl ExpertBank for PagedQuantExperts {
    #[cfg(nncoss_gpu)]
    fn as_paged(&self) -> Option<&PagedQuantExperts> {
        Some(self)
    }

    #[cfg(nncoss_gpu)]
    fn validate_gpu(&self) -> Result<(), String> {
        gpu::validate_paged(self)
    }

    #[cfg(nncoss_gpu)]
    fn forward_gpu_batch(
        &self,
        inputs: &[(usize, DeviceArray)],
    ) -> Result<Vec<DeviceArray>, String> {
        gpu::paged_batch(self, inputs)
    }

    fn num_experts(&self) -> usize {
        self.num_experts
    }

    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    fn count_cache_misses(&self, selected: &[(usize, f32)]) -> Option<usize> {
        Some(self.cache.count_misses(self.layer_id, selected))
    }

    fn forward_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let h = self.hidden_size;
        let i_dim = self.intermediate_size;
        if expert >= self.num_experts || !x.len().is_multiple_of(h) || out.len() != x.len() {
            return Err("PagedQuantExperts::forward_expert 参数越界或长度不符".into());
        }
        let rows = x.len() / h;
        let weights = self.load_expert(expert)?;
        let mut mid = vec![0.0_f32; rows * i_dim];
        match weights.as_ref() {
            CachedExpertWeights::Fused { gate_up, down } => {
                let mut gu_out = vec![0.0_f32; rows * 2 * i_dim];
                run_expert_weight(gate_up, rows, 2 * i_dim, h, x, &mut gu_out);
                for t in 0..rows {
                    let row = &gu_out[t * 2 * i_dim..(t + 1) * 2 * i_dim];
                    let (g, u) = row.split_at(i_dim);
                    let dst = &mut mid[t * i_dim..(t + 1) * i_dim];
                    for j in 0..i_dim {
                        dst[j] = silu(g[j]) * u[j];
                    }
                }
                run_expert_weight(down, rows, h, i_dim, &mid, out);
            }
            CachedExpertWeights::Split { gate, up, down } => {
                let mut g_out = vec![0.0_f32; rows * i_dim];
                let mut u_out = vec![0.0_f32; rows * i_dim];
                run_expert_weight(gate, rows, i_dim, h, x, &mut g_out);
                run_expert_weight(up, rows, i_dim, h, x, &mut u_out);
                for j in 0..rows * i_dim {
                    mid[j] = silu(g_out[j]) * u_out[j];
                }
                run_expert_weight(down, rows, h, i_dim, &mid, out);
            }
            CachedExpertWeights::GgmlSlab {
                bytes,
                gate,
                up,
                down,
            } => {
                let g_slice = gate.slice(bytes, h);
                let u_slice = up.as_ref().map(|u| u.slice(bytes, h));
                let d_slice = down.slice(bytes, i_dim);
                let gu_q8k = g_slice.uses_q8k() || u_slice.is_some_and(|u| u.uses_q8k());
                let x_acts: Vec<Q8KActivation> = if gu_q8k {
                    (0..rows)
                        .map(|t| {
                            let mut act = Q8KActivation::default();
                            act.quantize(&x[t * h..(t + 1) * h]);
                            act
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut g_out = vec![0.0_f32; rows * i_dim];
                let mut u_out = vec![0.0_f32; rows * i_dim];
                // 复用与 GgufMatrix 相同的 128 KiB L2 行条带预填充核，多 token 共享权重 L2 驻留
                compute_ggml_view_many(g_slice, x, &x_acts, 0..i_dim, &mut g_out, i_dim);
                if let Some(u) = u_slice {
                    compute_ggml_view_many(u, x, &x_acts, 0..i_dim, &mut u_out, i_dim);
                } else {
                    compute_ggml_view_many(
                        g_slice,
                        x,
                        &x_acts,
                        i_dim..(2 * i_dim),
                        &mut u_out,
                        i_dim,
                    );
                }
                for j in 0..rows * i_dim {
                    mid[j] = silu(g_out[j]) * u_out[j];
                }
                let m_acts: Vec<Q8KActivation> = if d_slice.uses_q8k() {
                    (0..rows)
                        .map(|t| {
                            let mut act = Q8KActivation::default();
                            act.quantize(&mid[t * i_dim..(t + 1) * i_dim]);
                            act
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                compute_ggml_view_many(d_slice, &mid, &m_acts, 0..h, out, h);
            }
        }
        Ok(())
    }

    fn forward_decode_weighted(
        &self,
        selected: &[(usize, f32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let h = self.hidden_size;
        if x.len() != h || out.len() != h {
            return Err("PagedQuantExperts::forward_decode_weighted 长度不符".into());
        }
        // 阶段 A：先查 LRU 缓存，只把真正未命中的冷专家分发到线程池并发 pread，避免热/冷混跑拖尾。
        let mut loaded: Vec<Option<Arc<CachedExpertWeights>>> = Vec::with_capacity(selected.len());
        let mut misses: Vec<(usize, usize)> = Vec::new();
        for (slot, &(expert, _)) in selected.iter().enumerate() {
            if expert >= self.num_experts {
                return Err(format!("专家编号 {expert} 超出范围 {}", self.num_experts));
            }
            if let Some(hit) = self.cache.get((self.layer_id, expert)) {
                loaded.push(Some(hit));
            } else {
                loaded.push(None);
                misses.push((slot, expert));
            }
        }
        if !misses.is_empty() {
            let io_work = (h * self.intermediate_size).max(65_536);
            let fetched: Vec<Result<(Arc<CachedExpertWeights>, usize), String>> =
                parallel_map(misses.len(), io_work, &|i| {
                    self.read_expert_uncached(misses[i].1)
                });
            for ((slot, expert), item) in misses.into_iter().zip(fetched) {
                let (weights, bytes) = item?;
                self.cache
                    .insert((self.layer_id, expert), Arc::clone(&weights), bytes);
                loaded[slot] = Some(weights);
            }
        }

        // 阶段 B：全部 top-k 专家已常驻内存，执行 100% 均衡的细粒度按行并行计算。
        let owned: Vec<Arc<CachedExpertWeights>> = loaded
            .into_iter()
            .map(|w| w.expect("已装载全部选中专家"))
            .collect();
        let refs: Vec<ExpertRef<'_>> = owned
            .iter()
            .map(|w| match w.as_ref() {
                CachedExpertWeights::Fused { gate_up, down } => ExpertRef::Fused { gate_up, down },
                CachedExpertWeights::Split { gate, up, down } => {
                    ExpertRef::Split { gate, up, down }
                }
                CachedExpertWeights::GgmlSlab {
                    bytes,
                    gate,
                    up,
                    down,
                } => ExpertRef::GgmlSlab {
                    gate: gate.slice(bytes, h),
                    up: up.as_ref().map(|u| u.slice(bytes, h)),
                    down: down.slice(bytes, self.intermediate_size),
                },
            })
            .collect();
        let weights: Vec<f32> = selected.iter().map(|&(_, w)| w).collect();
        Ok(run_weighted_experts_decode(
            &refs,
            &weights,
            h,
            self.intermediate_size,
            x,
            out,
        ))
    }
}

impl ExpertBank for InMemoryExperts {
    #[cfg(nncoss_gpu)]
    fn validate_gpu(&self) -> Result<(), String> {
        for (gu, down) in &self.experts {
            for weight in [gu, down] {
                gpu::validate_resident_weight(weight)?;
            }
        }
        Ok(())
    }

    #[cfg(nncoss_gpu)]
    fn forward_gpu_batch(
        &self,
        inputs: &[(usize, DeviceArray)],
    ) -> Result<Vec<DeviceArray>, String> {
        gpu::resident_batch(self, inputs)
    }

    fn num_experts(&self) -> usize {
        self.experts.len()
    }

    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    fn count_cache_misses(&self, _selected: &[(usize, f32)]) -> Option<usize> {
        Some(0)
    }

    fn forward_expert(&self, expert: usize, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let h = self.hidden_size;
        let i_dim = self.intermediate_size;
        if expert >= self.experts.len() || !x.len().is_multiple_of(h) || out.len() != x.len() {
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

    fn forward_decode_weighted(
        &self,
        selected: &[(usize, f32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let h = self.hidden_size;
        if x.len() != h || out.len() != h {
            return Err("InMemoryExperts::forward_decode_weighted 长度不符".into());
        }
        let mut refs = Vec::with_capacity(selected.len());
        let mut weights = Vec::with_capacity(selected.len());
        for &(expert, weight) in selected {
            let Some((gate_up, down)) = self.experts.get(expert) else {
                return Err(format!("专家编号 {expert} 超出范围 {}", self.experts.len()));
            };
            refs.push(ExpertRef::Fused { gate_up, down });
            weights.push(weight);
        }
        Ok(run_weighted_experts_decode(
            &refs,
            &weights,
            h,
            self.intermediate_size,
            x,
            out,
        ))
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
        self.run_on(hidden, &hidden.device())
    }

    /// GPU 只读回已选专家的编号用于调页，激活、路由权重及归约留在设备。
    /// CPU 和混合模式沿用主机路由和分页专家。
    pub fn run_on(&self, hidden: &Array, target_device: &Device) -> Result<Array, String> {
        let h = self.experts.hidden_size();
        if !hidden.len().is_multiple_of(h) {
            return Err("SparseMoe 输入长度不能整除 hidden_size".into());
        }
        let seq_len = hidden.len() / h;
        if seq_len == 0 {
            return target_device.array(Vec::new());
        }
        let device = hidden.device();
        let num_experts = self.experts.num_experts();

        #[cfg(nncoss_gpu)]
        if let Device::Gpu(context) = target_device {
            return gpu::run(self, hidden, context, None);
        }

        // 仅显式要求混合模式将共享专家卸载时才拆开 CPU 的四路融合。
        #[cfg(nncoss_gpu)]
        if seq_len == 1
            && let Some(gpu) = target_device.hybrid_gpu()
            && hybrid_shared_min_misses() != usize::MAX
            && let Some((ref shared_mlp, ref shared_gate)) = self.shared_expert
        {
            let x_owned;
            let x_slice: &[f32] = match hidden {
                Array::Host(v) => v.as_slice(),
                Array::Gpu(_) => {
                    x_owned = hidden.to_vec()?;
                    x_owned.as_slice()
                }
            };
            let (router_logits, sg_logits) = Linear::forward_pair(&self.gate, shared_gate, x_slice);
            let g = sigmoid(sg_logits[0]);
            let selected = select_topk_experts(
                &router_logits[..num_experts],
                self.top_k,
                self.norm_topk_prob,
            );
            let use_gpu_shared = self
                .experts
                .count_cache_misses(&selected)
                .is_some_and(|misses| misses >= hybrid_shared_min_misses());
            let mut output = vec![0.0_f32; h];
            if !self
                .experts
                .forward_decode_weighted(&selected, x_slice, &mut output)?
            {
                let mut tmp = vec![0.0_f32; h];
                for &(expert_idx, weight) in &selected {
                    self.experts.forward_expert(expert_idx, x_slice, &mut tmp)?;
                    for c in 0..h {
                        output[c] += tmp[c] * weight;
                    }
                }
            }
            let shared_out = if use_gpu_shared {
                gpu::validate_shared(shared_mlp)?;
                let x = gpu.upload(x_slice).map_err(gpu_error)?;
                shared_mlp.gpu(&x)?.download().map_err(gpu_error)?
            } else {
                shared_mlp.forward(x_slice)
            };
            for (dst, &src) in output.iter_mut().zip(&shared_out) {
                *dst += g * src;
            }
            return device.array(output);
        }

        // 单 token CPU 解码融合快路径：将 router + shared(gate, up, gate_inp) 合并为 1 次输入量化与 1 次池派发。
        let mut precomputed_shared: Option<(Vec<f32>, Vec<f32>, f32)> = None;
        let router_logits = if seq_len == 1
            && let Array::Host(x_host) = hidden
            && let Some((
                Mlp::Gated {
                    gate: sh_gate,
                    up: sh_up,
                    ..
                },
                shared_gate,
            )) = &self.shared_expert
        {
            let (r_logits, sh_g, sh_u, sg_logits) =
                Linear::forward_quad(&self.gate, sh_gate, sh_up, shared_gate, x_host);
            precomputed_shared = Some((sh_g, sh_u, sigmoid(sg_logits[0])));
            r_logits
        } else {
            self.gate.run(hidden)?.into_vec()?
        };
        let mut output = vec![0.0f32; seq_len * h];

        if seq_len == 1 {
            // 单 token 解码快路径：零 256 路 Vec 分配，直走两阶段按行并行专家核。
            let selected = select_topk_experts(
                &router_logits[..num_experts],
                self.top_k,
                self.norm_topk_prob,
            );
            #[cfg(nncoss_gpu)]
            let x_owned;
            let x_slice: &[f32] = match hidden {
                Array::Host(v) => v.as_slice(),
                #[cfg(nncoss_gpu)]
                Array::Gpu(_) => {
                    x_owned = hidden.to_vec()?;
                    x_owned.as_slice()
                }
            };
            if !self
                .experts
                .forward_decode_weighted(&selected, x_slice, &mut output)?
            {
                let mut tmp = vec![0.0_f32; h];
                for &(expert_idx, weight) in &selected {
                    self.experts.forward_expert(expert_idx, x_slice, &mut tmp)?;
                    for c in 0..h {
                        output[c] += tmp[c] * weight;
                    }
                }
            }
        } else {
            let mut assignments: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];

            for t in 0..seq_len {
                let top = select_topk_experts(
                    &router_logits[t * num_experts..(t + 1) * num_experts],
                    self.top_k,
                    self.norm_topk_prob,
                );
                for (expert_idx, weight) in top {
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
                        gathered[row * h..(row + 1) * h]
                            .copy_from_slice(&x_host[t * h..(t + 1) * h]);
                    }
                    let mut out = vec![0.0f32; tokens.len() * h];
                    self.experts
                        .forward_expert(expert_idx, &gathered, &mut out)?;
                    Ok((tokens.clone(), out))
                },
            );
            let partial_results: Vec<ExpertOutput> =
                partial_results.into_iter().collect::<Result<_, _>>()?;

            for (tokens, expert_out) in partial_results {
                for (row, &(t, weight)) in tokens.iter().enumerate() {
                    let src = &expert_out[row * h..(row + 1) * h];
                    let dst = &mut output[t * h..(t + 1) * h];
                    for c in 0..h {
                        dst[c] += src[c] * weight;
                    }
                }
            }
        }

        // 3. 共享专家 + sigmoid(shared_expert_gate)
        if let Some((mut sh_g, sh_u, g)) = precomputed_shared {
            if let Some((
                Mlp::Gated {
                    down, activation, ..
                },
                _,
            )) = &self.shared_expert
            {
                activation.apply(&mut sh_g);
                for (gv, uv) in sh_g.iter_mut().zip(&sh_u) {
                    *gv *= *uv;
                }
                let shared_out = down.forward(&sh_g);
                for (dst, src) in output.iter_mut().zip(&shared_out) {
                    *dst += g * *src;
                }
            }
        } else if let Some((ref shared_mlp, ref shared_gate)) = self.shared_expert {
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

#[cfg(nncoss_gpu)]
fn hybrid_shared_min_misses() -> usize {
    static THRESHOLD: OnceLock<usize> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("NNCOSS_HYBRID_SHARED_MIN_MISSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(usize::MAX)
    })
}

fn select_topk_experts(logits: &[f32], top_k: usize, norm_topk_prob: bool) -> Vec<(usize, f32)> {
    let n = logits.len();
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut stack = [(0.0_f32, 0usize); 512];
    let mut heap = Vec::new();
    let probs: &mut [(f32, usize)] = if n <= stack.len() {
        &mut stack[..n]
    } else {
        heap.resize(n, (0.0_f32, 0usize));
        &mut heap[..n]
    };
    let mut denom = 0.0_f32;
    for (idx, (&v, slot)) in logits.iter().zip(probs.iter_mut()).enumerate() {
        let p = exp(v - max_l);
        denom += p;
        *slot = (p, idx);
    }
    let inv_denom = 1.0 / denom;
    for (p, _) in probs.iter_mut() {
        *p *= inv_denom;
    }
    let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    if top_k < n {
        probs.select_nth_unstable_by(top_k, cmp);
    }
    let top = &mut probs[..top_k];
    top.sort_by(cmp);
    if norm_topk_prob {
        let sum: f32 = top.iter().map(|(p, _)| *p).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for (p, _) in top.iter_mut() {
                *p *= inv;
            }
        }
    }
    top.iter().map(|&(w, idx)| (idx, w)).collect()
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

    #[test]
    fn paged_quant_experts_lru_eviction_matches_in_memory() {
        use nncoss_core::gguf::{GgmlType, GgufBuilder};
        use nncoss_core::storage::MemoryStorage;

        let (e, h, i_dim) = (4, 8, 4);
        let gu_ref = test_values(e * 2 * i_dim * h, 41);
        let down_ref = test_values(e * h * i_dim, 42);
        let in_mem = InMemoryExperts::new(e, h, i_dim, gu_ref.clone(), down_ref.clone()).unwrap();

        // 拆成 GGUF 独立的 gate_exps / up_exps / down_exps（每个专家 3 * i_dim * h * 4 = 384 字节）
        let mut gate_bytes = Vec::new();
        let mut up_bytes = Vec::new();
        let mut down_bytes = Vec::new();
        for exp in 0..e {
            let gu_base = exp * 2 * i_dim * h;
            for &v in &gu_ref[gu_base..gu_base + i_dim * h] {
                gate_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &gu_ref[gu_base + i_dim * h..gu_base + 2 * i_dim * h] {
                up_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let d_base = exp * h * i_dim;
            for &v in &down_ref[d_base..d_base + h * i_dim] {
                down_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let gguf_bytes = GgufBuilder::new()
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                vec![h, i_dim, e],
                GgmlType::F32,
                gate_bytes,
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                vec![h, i_dim, e],
                GgmlType::F32,
                up_bytes,
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                vec![i_dim, h, e],
                GgmlType::F32,
                down_bytes,
            )
            .finish();
        let gguf = Arc::new(
            Gguf::from_storage(Arc::new(MemoryStorage::new("paged.gguf", gguf_bytes))).unwrap(),
        );

        // 预算刚好容纳 2 个专家（768 字节），验证访问 4 个专家时严格淘汰且数值逐位对齐
        let cache = Arc::new(PagedExpertCache::new(768));
        let paged = PagedQuantExperts::open_gguf(0, gguf, Arc::clone(&cache), "blk.0").unwrap();
        let x = test_values(2 * h, 55);
        for exp in 0..e {
            let mut expected = vec![0.0; 2 * h];
            let mut actual = vec![0.0; 2 * h];
            in_mem.forward_expert(exp, &x, &mut expected).unwrap();
            paged.forward_expert(exp, &x, &mut actual).unwrap();
            assert_close(&actual, &expected, 1e-6);
        }
        let s1 = cache.stats();
        assert_eq!(s1.entries, 2);
        assert!(s1.used_bytes <= 768);
        assert_eq!(s1.misses, 4);
        assert_eq!(s1.evictions, 2);

        // 再次访问刚缓存的 expert 3 应命中
        let mut out3 = vec![0.0; 2 * h];
        paged.forward_expert(3, &x, &mut out3).unwrap();
        let s2 = cache.stats();
        assert_eq!(s2.hits, 1);
        assert_eq!(s2.misses, 4);

        // 验证两阶段单 token 解码快路径（PagedQuantExperts::forward_decode_weighted）
        // 与逐专家 forward_expert 加权求和逐位一致（含冷热混合命中）
        let selected = [(1usize, 0.6_f32), (3usize, 0.4_f32)];
        let x1 = &x[..h];
        let mut fast_out = vec![0.0_f32; h];
        assert!(
            paged
                .forward_decode_weighted(&selected, x1, &mut fast_out)
                .unwrap()
        );
        let mut ref1 = vec![0.0_f32; h];
        let mut ref3 = vec![0.0_f32; h];
        in_mem.forward_expert(1, x1, &mut ref1).unwrap();
        in_mem.forward_expert(3, x1, &mut ref3).unwrap();
        let expected1: Vec<f32> = (0..h).map(|c| 0.6 * ref1[c] + 0.4 * ref3[c]).collect();
        assert_close(&fast_out, &expected1, 1e-6);
    }
}

#[cfg(test)]
#[path = "moe_cache_tests.rs"]
mod cache_tests;
