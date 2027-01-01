//! Exact, page-aware GPU execution of sparse experts. Only the IDs cross back
//! to the scheduler. All activations, router probabilities and sums stay on the GPU.
use super::*;
use crate::device::{Context, QuantWeight};
use nncoss_gpu::nn::{Activation as GpuActivation, Input};
use nncoss_gpu::{MOE_GATHER, MOE_REDUCE, MOE_ROUTE, MOE_SWIGLU};

#[path = "moe_grouped.rs"]
mod grouped;

const MAX_EXPERTS: usize = 1024; // Workgroup scratch in moe_route.
const MAX_GROUPS: usize = 65_535;

fn grid(width: usize, rows: usize) -> Result<[u32; 3], String> {
    let x = width.div_ceil(64);
    if x == 0
        || x > MAX_GROUPS
        || rows == 0
        || rows > MAX_GROUPS
        || width
            .checked_mul(rows)
            .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(format!("GPU MoE 调度尺寸越界 {rows}×{width}"));
    }
    Ok([x as u32, rows as u32, 1])
}

struct Schedule {
    // (expert, number of tokens), ordered by expert number.
    groups: Vec<(usize, usize)>,
    // Gather token ID, reduction source row, probability slot, expert group.
    order: Vec<u32>,
}

impl Schedule {
    fn from_ids(ids: &[f32], experts: usize, k: usize) -> Result<Self, String> {
        let slots = ids.len();
        if k == 0 || k > experts || !slots.is_multiple_of(k) {
            return Err("GPU 专家路由表长度不符".into());
        }
        let tokens = slots / k;
        let mut buckets = vec![Vec::<usize>::new(); experts];
        for (slot, &raw) in ids.iter().enumerate() {
            let id = raw as usize;
            if id >= experts || id as f32 != raw {
                return Err(format!("无效的 GPU 专家编号 {raw}"));
            }
            if buckets[id].last().is_some_and(|&last| last / k == slot / k) {
                return Err(format!("GPU 路由重复选择专家 {id}"));
            }
            buckets[id].push(slot);
        }
        let mut groups = Vec::new();
        let mut order = vec![0u32; 4 * slots];
        let mut next = vec![0; tokens];
        let mut src = 0;
        for (id, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            groups.push((id, bucket.len()));
            for slot in bucket {
                let token = slot / k;
                // The CPU decoder uses top-k order while prefill groups by expert.
                let dst = if tokens == 1 {
                    slot
                } else {
                    let dst = token * k + next[token];
                    next[token] += 1;
                    dst
                };
                order[src] = token as u32;
                order[slots + dst] = src as u32;
                order[slots * 2 + dst] = slot as u32;
                order[slots * 3 + src] = (groups.len() - 1) as u32;
                src += 1;
            }
        }
        Ok(Self { groups, order })
    }
}

pub(super) fn run(
    moe: &SparseMoe,
    hidden: &Array,
    ctx: &Arc<Context>,
    partition: Option<usize>,
) -> Result<Array, String> {
    let h = moe.hidden_size();
    let tokens = hidden.len() / h;
    let experts = moe.experts.num_experts();
    let k = moe.top_k;
    let out_grid = grid(h, tokens)?;
    moe.validate_gpu()?;
    let slots = tokens * k;
    if h.saturating_mul(slots) > u32::MAX as usize / 4 {
        return Err("GPU MoE 分组输出长度溢出".into());
    }
    let x = match hidden {
        Array::Gpu(x) if x.context().id() == ctx.id() => x.clone(),
        Array::Gpu(_) => return Err("MoE 输入与执行上下文不一致".into()),
        Array::Host(values) => ctx.upload(values).map_err(gpu_error)?,
    };
    let mixed = match moe.shared_expert.as_ref() {
        Some((Mlp::Gated { gate, up, .. }, sg)) => Some([&moe.gate, gate, up, sg]),
        _ => None,
    };
    let projection = nncoss_gpu::nn::ProjectionInput::new(&x);
    let project = |linear: &Linear| match &mixed {
        Some(group) => linear.gpu_mixed(&projection, group),
        None => linear.gpu_projection(&projection),
    };
    let logits = project(&moe.gate)?;
    let routes = ctx
        .compute(
            MOE_ROUTE,
            &[&logits],
            slots * 2,
            &[
                experts as u32,
                k as u32,
                slots as u32,
                u32::from(moe.norm_topk_prob),
            ],
            [tokens as u32, 1, 1],
        )
        .map_err(gpu_error)?;
    let ids = routes.truncate(slots).download().map_err(gpu_error)?;
    let mut plan = Schedule::from_ids(&ids, experts, k)?;
    let shared = if let Some((mlp, gate)) = &moe.shared_expert {
        Some((mlp.gpu_projection(&projection)?, project(gate)?))
    } else {
        None
    };
    let (packed, order) = if let Some(bank) = moe.experts.as_paged()
        && let Some(layout) = grouped::layout(bank)
    {
        grouped::run(bank, layout, &projection, &mut plan, partition)?
    } else {
        let order = ctx.upload_u32(&plan.order).map_err(gpu_error)?;
        (generic_batch(moe, &x, &order, &plan.groups)?, order)
    };
    let (values, gates) = match &shared {
        Some((values, gates)) => (values, gates),
        None => (&x, &x), // Unused bindings in the no-shared-expert variant.
    };
    let result = ctx
        .compute(
            MOE_REDUCE,
            &[&packed, &routes, &order, values, gates],
            x.len(),
            &[
                h as u32,
                k as u32,
                slots as u32,
                u32::from(shared.is_some()),
            ],
            out_grid,
        )
        .map_err(gpu_error)?;
    match hidden {
        Array::Host(_) => result.download().map(Array::Host).map_err(gpu_error),
        Array::Gpu(_) => Ok(Array::Gpu(result)),
    }
}

fn generic_batch(
    moe: &SparseMoe,
    x: &DeviceArray,
    order: &DeviceArray,
    groups: &[(usize, usize)],
) -> Result<DeviceArray, String> {
    let ctx = x.context();
    let h = moe.hidden_size();
    let tokens = x.len() / h;
    let mut offset = 0;
    let mut inputs = Vec::with_capacity(groups.len());
    for &(id, rows) in groups {
        let gathered = if tokens == 1 {
            x.clone()
        } else {
            ctx.compute(
                MOE_GATHER,
                &[x, order],
                rows * h,
                &[h as u32, offset as u32],
                grid(h, rows)?,
            )
            .map_err(gpu_error)?
        };
        inputs.push((id, gathered));
        offset += rows;
    }
    let outputs = moe.experts.forward_gpu_batch(&inputs)?;
    if inputs.len() != outputs.len()
        || inputs
            .iter()
            .zip(&outputs)
            .any(|((_, a), b)| a.len() != b.len() || b.context().id() != ctx.id())
    {
        return Err("GPU 专家批处理返回的行数或设备不一致".into());
    }
    ctx.concat(&outputs.iter().collect::<Vec<_>>())
        .map_err(gpu_error)
}

// Preserve each projection's original precision. Fused gate/up pages share
// the input quantization and use one transfer and one matrix dispatch.
enum Projection {
    Dense(DeviceArray),
    Quant(QuantWeight),
}

impl Projection {
    fn from_raw(
        ctx: &Context,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        bytes: &[u8],
    ) -> Result<Self, String> {
        if ty.row_bytes(cols).and_then(|n| n.checked_mul(rows)) != Some(bytes.len()) {
            return Err("GPU 专家页字节数与矩阵形状不一致".into());
        }
        if let Some(weight) = ctx
            .upload_kquant_bytes(ty, rows, cols, bytes)
            .map_err(gpu_error)?
        {
            return Ok(Self::Quant(weight));
        }
        if ty == GgmlType::F32 {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            return ctx.upload(&data).map(Self::Dense).map_err(gpu_error);
        }
        Err(format!("GPU 分页专家未实现原生 {} 投影", ty.name()))
    }

    fn from_weight(
        ctx: &Context,
        weight: &Weight,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        match weight {
            Weight::F32(values) => ctx.upload(values).map(Self::Dense).map_err(gpu_error),
            Weight::Gguf(matrix) => Self::from_raw(ctx, matrix.ty, rows, cols, &matrix.bytes),
            Weight::Q4(m) => ctx.upload_q4(m).map(Self::Quant).map_err(gpu_error),
            Weight::Q8(m) => ctx.upload_q8(m).map(Self::Quant).map_err(gpu_error),
            Weight::BF16(v) => ctx
                .upload_bf16(v, rows, cols)
                .map(Self::Quant)
                .map_err(gpu_error),
        }
    }

    fn run(&self, x: &DeviceArray, rows: usize, cols: usize) -> Result<DeviceArray, String> {
        let ctx = x.context();
        let tokens = x.len() / cols;
        match self {
            Self::Dense(w) => ctx
                .gemm(x, Input::Rows { offset: 0 }, w, None, (tokens, rows, cols))
                .map_err(gpu_error),
            Self::Quant(w) => ctx
                .quant_linear(x, w, None)
                .map_err(gpu_error)?
                .ok_or_else(|| format!("GPU 专家投影不支持 {tokens}×{cols}×{rows}")),
        }
    }
}

struct Expert {
    gate: Projection,
    up: Option<Projection>,
    down: Projection,
}

impl Expert {
    fn fused(
        ctx: &Context,
        h: usize,
        i: usize,
        gu: &Weight,
        down: &Weight,
    ) -> Result<Self, String> {
        Ok(Self {
            gate: Projection::from_weight(ctx, gu, 2 * i, h)?,
            up: None,
            down: Projection::from_weight(ctx, down, h, i)?,
        })
    }

    fn upload(
        ctx: &Context,
        h: usize,
        i: usize,
        page: &CachedExpertWeights,
    ) -> Result<Self, String> {
        match page {
            CachedExpertWeights::Fused { gate_up, down } => Self::fused(ctx, h, i, gate_up, down),
            CachedExpertWeights::Split { gate, up, down } => Ok(Self {
                gate: Projection::from_weight(ctx, gate, i, h)?,
                up: Some(Projection::from_weight(ctx, up, i, h)?),
                down: Projection::from_weight(ctx, down, h, i)?,
            }),
            CachedExpertWeights::GgmlSlab {
                bytes,
                gate,
                up,
                down,
            } => {
                let (gate, up) = match up {
                    Some(u) if u.ty != gate.ty || u.range.start != gate.range.end => (
                        Projection::from_raw(ctx, gate.ty, i, h, &bytes[gate.range.clone()])?,
                        Some(Projection::from_raw(
                            ctx,
                            u.ty,
                            i,
                            h,
                            &bytes[u.range.clone()],
                        )?),
                    ),
                    _ => {
                        let end = up.as_ref().map_or(gate.range.end, |u| u.range.end);
                        (
                            Projection::from_raw(
                                ctx,
                                gate.ty,
                                2 * i,
                                h,
                                &bytes[gate.range.start..end],
                            )?,
                            None,
                        )
                    }
                };
                Ok(Self {
                    gate,
                    up,
                    down: Projection::from_raw(ctx, down.ty, h, i, &bytes[down.range.clone()])?,
                })
            }
        }
    }

    fn run(&self, x: &DeviceArray, h: usize, i: usize) -> Result<DeviceArray, String> {
        let ctx = x.context();
        let rows = x.len() / h;
        let mid = if let Some(up) = &self.up {
            let gate = self.gate.run(x, i, h)?;
            let up = up.run(x, i, h)?;
            ctx.gated(&gate, &up, GpuActivation::Silu)
                .map_err(gpu_error)?
        } else {
            let dims = grid(i, rows)?;
            let gu = self.gate.run(x, 2 * i, h)?;
            ctx.compute(MOE_SWIGLU, &[&gu], rows * i, &[i as u32], dims)
                .map_err(gpu_error)?
        };
        self.down.run(&mid, h, i)
    }
}

pub(super) fn resident_batch(
    bank: &InMemoryExperts,
    inputs: &[(usize, DeviceArray)],
) -> Result<Vec<DeviceArray>, String> {
    let (h, i) = (bank.hidden_size, bank.intermediate_size);
    inputs
        .iter()
        .map(|(id, x)| {
            let (gu, down) = bank.experts.get(*id).ok_or("GPU 专家编号越界")?;
            if !x.len().is_multiple_of(h) {
                return Err("GPU 专家输入维度不符".into());
            }
            Expert::fused(x.context(), h, i, gu, down)?.run(x, h, i)
        })
        .collect()
}

// Device entries are shared across layers, scoped to the exact Vulkan
// context, and separate from the host page cache. Only native K-quant slabs
// enter this cache. The pool rounds their buffers up by at most 25%.
type PageKey = (u64, usize, usize);

#[derive(Clone)]
enum DevicePage {
    Native(Arc<Expert>),
    Slab(Arc<Mutex<grouped::Slab>>),
}

/// Grouped expert page traffic across all layers and contexts of this cache.
/// Uploads count transfers queued successfully, including prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GroupedGpuStats {
    /// Decode requests served directly from a resident slot.
    pub hits: u64,
    /// Decode requests requiring a transfer, including uncached layers.
    pub misses: u64,
    pub uploads: u64,
    pub uploaded_bytes: u64,
    pub prefill_uploads: u64,
    pub prefill_hits: u64,
    /// Occupied slots replaced by a different expert.
    pub evictions: u64,
    /// Allocated slab bytes, including unused slots and pool alignment.
    pub resident_bytes: u64,
    /// Pages promoted directly from GPU-visible non-local memory.
    pub shared_hits: u64,
    pub shared_bytes: u64,
    pub shared_written_bytes: u64,
}

impl PagedExpertCache {
    /// Returns a snapshot without touching the GPU or synchronizing its queue.
    pub fn grouped_gpu_stats(&self) -> GroupedGpuStats {
        let pages = self
            .device_pages
            .pages
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut stats = pages.grouped;
        stats.shared_bytes = self
            .device_pages
            .shared_used
            .load(std::sync::atomic::Ordering::Relaxed) as u64;
        stats
    }
}

#[derive(Default)]
struct Pages {
    entries: HashMap<PageKey, (DevicePage, usize, u64)>,
    clock: u64,
    used: usize,
    grouped: GroupedGpuStats,
    limits: Option<(u64, usize, usize)>,
}

pub(super) struct DevicePages {
    budget: usize,
    native_budget: usize,
    shared_budget: Option<usize>,
    shared_used: Arc<std::sync::atomic::AtomicUsize>,
    pages: Mutex<Pages>,
}

impl DevicePages {
    pub(super) fn new(host_budget: usize) -> Self {
        let limit = |key| {
            std::env::var(key)
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .and_then(|mb| mb.checked_mul(1 << 20))
        };
        let local = limit("NNCOSS_GPU_EXPERT_CACHE_MB");
        Self {
            budget: local.unwrap_or(usize::MAX),
            native_budget: local.unwrap_or((host_budget / 2).min(1 << 30)),
            shared_budget: limit("NNCOSS_GPU_SHARED_CACHE_MB"),
            shared_used: Arc::default(),
            pages: Mutex::new(Pages::default()),
        }
    }

    // Size the cache once per device after loading the backbone and prefill workspaces.
    fn limits(&self, ctx: &Context) -> (usize, usize) {
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((id, local, shared)) = pages.limits
            && id == ctx.id()
        {
            return (local, shared);
        }
        let (local, shared) = ctx.memory_heaps();
        let local = self
            .budget
            .min(local.saturating_sub(ctx.device_allocated_bytes()));
        // Setting a local-only budget retains the previous opt-in behavior.
        let shared = self
            .shared_budget
            .unwrap_or(if self.budget == usize::MAX { shared } else { 0 })
            .min(shared);
        pages.limits = Some((ctx.id(), local, shared));
        (local, shared)
    }

    fn get(&self, key: PageKey) -> Option<DevicePage> {
        if self.budget == 0 {
            return None;
        }
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        pages.clock = pages.clock.wrapping_add(1);
        let stamp = pages.clock;
        let (entry, _, last) = pages.entries.get_mut(&key)?;
        *last = stamp;
        Some(entry.clone())
    }

    fn insert(&self, key: PageKey, source: &CachedExpertWeights, expert: DevicePage) {
        let CachedExpertWeights::GgmlSlab {
            bytes,
            gate,
            up,
            down,
        } = source
        else {
            return;
        };
        if ![Some(gate), up.as_ref(), Some(down)]
            .into_iter()
            .flatten()
            .all(|r| matches!(r.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K))
        {
            return;
        }
        let cost = bytes
            .len()
            .saturating_add(bytes.len().div_ceil(4))
            .saturating_add(3 * 256);
        if cost > self.native_budget {
            return;
        }
        self.insert_or_get(key, cost, expert, self.native_budget);
    }

    fn insert_or_get(
        &self,
        key: PageKey,
        cost: usize,
        expert: DevicePage,
        limit: usize,
    ) -> DevicePage {
        debug_assert!(cost <= limit);
        let mut retired = Vec::new();
        let mut pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        // Another session may have created the layer's slab concurrently.
        if let Some((existing, _, _)) = pages.entries.get(&key) {
            return existing.clone();
        }
        while pages.used > limit - cost {
            let Some((&old, _)) = pages.entries.iter().min_by_key(|(_, (_, _, stamp))| *stamp)
            else {
                break;
            };
            if let Some((value, size, _)) = pages.entries.remove(&old) {
                pages.used -= size;
                if matches!(value, DevicePage::Slab(_)) {
                    pages.grouped.resident_bytes -= size as u64;
                }
                retired.push(value);
            }
        }
        pages.clock = pages.clock.wrapping_add(1);
        let stamp = pages.clock;
        if matches!(expert, DevicePage::Slab(_)) {
            pages.grouped.resident_bytes += cost as u64;
        }
        pages.entries.insert(key, (expert.clone(), cost, stamp));
        pages.used += cost;
        drop(pages);
        drop(retired);
        expert
    }
}

pub(super) fn paged_batch(
    bank: &PagedQuantExperts,
    inputs: &[(usize, DeviceArray)],
) -> Result<Vec<DeviceArray>, String> {
    let (h, i) = (bank.hidden_size, bank.intermediate_size);
    let Some((_, first)) = inputs.first() else {
        return Ok(Vec::new());
    };
    let ctx = first.context();
    let cache = &bank.cache.device_pages;
    let decode = inputs.iter().all(|(_, x)| x.len() == h);
    let mut result = Vec::with_capacity(inputs.len());
    // Bound live I/O buffers even when a prefill touches all experts. Keep
    // command recording batched: no flush, readback or wait per expert.
    for chunk in inputs.chunks(MAX_RECYCLED_SLABS) {
        let mut resident = Vec::with_capacity(chunk.len());
        let mut misses = Vec::new();
        for (slot, (id, x)) in chunk.iter().enumerate() {
            if *id >= bank.num_experts || !x.len().is_multiple_of(h) || x.context().id() != ctx.id()
            {
                return Err("GPU 分页专家的编号、设备或输入形状无效".into());
            }
            let entry = match cache.get((ctx.id(), bank.layer_id, *id)) {
                Some(DevicePage::Native(expert)) => Some(expert),
                _ => None,
            };
            if entry.is_none() {
                misses.push((slot, *id));
            }
            resident.push(entry);
        }
        if !misses.is_empty() {
            let loaded = parallel_map(misses.len(), h.saturating_mul(i).max(65_536), &|slot| {
                bank.load_expert(misses[slot].1)
            });
            for ((slot, id), page) in misses.into_iter().zip(loaded) {
                let page = page?;
                let expert = Arc::new(Expert::upload(ctx, h, i, &page)?);
                if decode {
                    cache.insert(
                        (ctx.id(), bank.layer_id, id),
                        &page,
                        DevicePage::Native(Arc::clone(&expert)),
                    );
                }
                resident[slot] = Some(expert);
            }
        }
        for (expert, (_, x)) in resident.into_iter().zip(chunk) {
            result.push(expert.ok_or("GPU 专家页未就绪")?.run(x, h, i)?);
        }
    }
    Ok(result)
}

fn check_raw(ty: GgmlType) -> Result<(), String> {
    match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::F32 => Ok(()),
        _ => Err(format!("GPU 分页专家未实现原生 {} 投影", ty.name())),
    }
}

pub(super) fn validate_paged(bank: &PagedQuantExperts) -> Result<(), String> {
    match &bank.source {
        PagedExpertSource::Gguf { gguf, layout } => {
            let check = |name: &str| check_raw(gguf.tensor_info(name)?.ty);
            match layout {
                GgufExpertLayout::Fused { gate_up, down } => {
                    check(gate_up)?;
                    check(down)
                }
                GgufExpertLayout::Split { gate, up, down } => {
                    check(gate)?;
                    check(up)?;
                    check(down)
                }
            }
        }
        PagedExpertSource::NncossPages { entry, .. } => {
            let spec = entry.spec;
            for encoding in [
                Some(spec.gate_encoding),
                spec.up_encoding,
                Some(spec.down_encoding),
            ]
            .into_iter()
            .flatten()
            {
                if let QuantEncoding::Ggml(ty) = encoding {
                    check_raw(ty)?;
                }
            }
            Ok(())
        }
    }
}

pub(super) fn validate_resident_weight(weight: &Weight) -> Result<(), String> {
    match weight {
        Weight::Gguf(matrix) => check_raw(matrix.ty),
        Weight::BF16(_) => Err("GPU MoE 暂不支持批量 BF16 专家".into()),
        _ => Ok(()),
    }
}

fn validate_linear(layer: &Linear) -> Result<(), String> {
    grid(layer.outputs(), 1)?;
    match layer.weight() {
        Weight::Gguf(m) if !m.uses_q8k() => Err(format!("GPU MoE 投影未实现原生 {}", m.ty.name())),
        Weight::BF16(_) => Err("GPU MoE 暂不支持批量 BF16 路由或共享专家".into()),
        _ => Ok(()),
    }
}

pub(super) fn validate_shared(mlp: &Mlp) -> Result<(), String> {
    match mlp {
        Mlp::Gated { gate, up, down, .. } => {
            validate_linear(gate)?;
            validate_linear(up)?;
            validate_linear(down)
        }
        Mlp::Plain { first, second, .. } => {
            validate_linear(first)?;
            validate_linear(second)
        }
    }
}

impl SparseMoe {
    /// 连续 GPU 分区只给实际卸载的层分配专家缓存。
    pub fn run_gpu_partition(
        &self,
        hidden: &Array,
        layers: std::num::NonZeroUsize,
    ) -> Result<Array, String> {
        let Array::Gpu(x) = hidden else {
            return Err("GPU 分区需要设备激活".into());
        };
        if hidden.is_empty() || !hidden.len().is_multiple_of(self.hidden_size()) {
            return Err("GPU 分区的输入长度不符".into());
        }
        run(self, hidden, x.context(), Some(layers.get()))
    }

    /// 预先上传路由与共享专家，分页专家仍按实际路由结果读取。
    pub fn preload_gpu(&self, ctx: &Arc<Context>) -> Result<(), String> {
        self.gate.preload_gpu(ctx)?;
        if let Some((mlp, gate)) = &self.shared_expert {
            mlp.preload_gpu(ctx)?;
            gate.preload_gpu(ctx)?;
        }
        Ok(())
    }

    /// 检查路由、共享专家和分页格式，不能精确卸载时在首次提交之前报错。
    pub fn validate_gpu(&self) -> Result<(), String> {
        let experts = self.experts.num_experts();
        if experts > MAX_EXPERTS {
            return Err(format!("GPU MoE 专家数 {experts} 超过 {MAX_EXPERTS}"));
        }
        grid(self.hidden_size(), 1)?;
        grid(self.experts.intermediate_size().saturating_mul(2), 1)?;
        self.experts.validate_gpu()?;
        validate_linear(&self.gate)?;
        if let Some((mlp, sg)) = &self.shared_expert {
            validate_linear(sg)?;
            validate_shared(mlp)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;
    use crate::package::{ExpertPagesSpec, MAGIC, VERSION};
    use nncoss_core::storage::MemoryStorage;

    fn gpu() -> Option<Device> {
        match Device::gpu() {
            // Kernel counts must be local to this test even under parallel cargo test.
            Ok(device) => Some(Device::Gpu(Context::new(
                device.gpu_context()?.gpu().clone(),
            ))),
            Err(err) => {
                assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{err}");
                None
            }
        }
    }

    fn check(device: &Device, cpu: &[f32], actual: &[f32]) {
        assert_eq!(cpu.len(), actual.len());
        for (i, (&a, &b)) in cpu.iter().zip(actual).enumerate() {
            if device.bit_exact() {
                assert_eq!(a.to_bits(), b.to_bits(), "位置 {i} CPU={a:e} GPU={b:e}");
            } else {
                assert!(
                    (a - b).abs() < 1e-4 * (1.0 + a.abs()),
                    "位置 {i} CPU={a:e} GPU={b:e}"
                );
            }
        }
    }

    #[test]
    fn schedule_preserves_cpu_accumulation_order() {
        let decode = Schedule::from_ids(&[3., 1., 2.], 4, 3).unwrap();
        assert_eq!(decode.groups, [(1, 1), (2, 1), (3, 1)]);
        assert_eq!(decode.order, [0, 0, 0, 2, 0, 1, 0, 1, 2, 0, 1, 2]);
        let batch = Schedule::from_ids(&[3., 1., 0., 3.], 4, 2).unwrap();
        assert_eq!(batch.groups, [(0, 1), (1, 1), (3, 2)]);
        assert_eq!(
            batch.order,
            [1, 0, 0, 1, 1, 2, 0, 3, 1, 0, 2, 3, 0, 1, 2, 2]
        );
        assert!(Schedule::from_ids(&[f32::NAN], 2, 1).is_err());
        assert!(Schedule::from_ids(&[2.], 2, 1).is_err());
        assert!(Schedule::from_ids(&[1., 1.], 2, 2).is_err());
        assert!(Schedule::from_ids(&[0., 1., 0.], 2, 2).is_err());
    }

    #[test]
    fn resident_f32_keeps_expert_math_on_device() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        let (n, h, i) = (5, 13, 11);
        let experts = InMemoryExperts::new(
            n,
            h,
            i,
            test_values(n * 2 * i * h, 83),
            test_values(n * i * h, 89),
        )
        .unwrap();
        let gate = Linear::new(test_values(n * h, 31), None, n, h).unwrap();
        let moe = SparseMoe::new(3, false, gate, Arc::new(experts), None).unwrap();
        for rows in [1, 4] {
            let host = Array::Host(test_values(rows * h, 107));
            let expected = moe.run(&host).unwrap().into_vec().unwrap();
            let actual = moe
                .run(&host.on(&device).unwrap())
                .unwrap()
                .into_vec()
                .unwrap();
            check(&device, &expected, &actual);
        }
        let counts = ctx.completed_kernels();
        for name in ["moe_route", "moe_gather", "moe_swiglu", "moe_reduce"] {
            assert!(
                counts.get(name).copied().unwrap_or(0) > 0,
                "缺少 GPU 调度 {name}"
            );
        }
        assert!(ctx.upload_segments(&[]).is_err());
        assert!(ctx.upload_segments(&[&[1, 2]]).is_err());
        assert!(ctx.workspace(0).is_err());
    }

    #[test]
    fn top_k_matches_cpu_across_lanes_and_ties() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        let (n, k, tokens) = (256, 8, 3);
        let slots = k * tokens;
        let mut logits = test_values(n * tokens, 97);
        logits[..n].fill(0.0);
        logits[n + 129] = 1.75;
        logits[n + 63] = 1.75;
        let x = ctx.upload(&logits).unwrap();
        for norm in [false, true] {
            let routes = ctx
                .compute(
                    MOE_ROUTE,
                    &[&x],
                    slots * 2,
                    &[n as u32, k as u32, slots as u32, u32::from(norm)],
                    [tokens as u32, 1, 1],
                )
                .unwrap()
                .download()
                .unwrap();
            let expected: Vec<_> = logits
                .chunks_exact(n)
                .flat_map(|row| select_topk_experts(row, k, norm))
                .collect();
            for (idx, &(expert, _)) in expected.iter().enumerate() {
                assert_eq!(routes[idx], expert as f32);
            }
            let weights = expected.iter().map(|p| p.1).collect::<Vec<_>>();
            check(&device, &weights, &routes[slots..]);
        }
    }

    fn quant_bytes(ty: GgmlType, rows: usize, seed: usize) -> Vec<u8> {
        let stride = ty.row_bytes(256).unwrap();
        let mut bytes: Vec<_> = (0..rows * stride)
            .map(|j| (seed + 131 * j + (j >> 6)) as u8)
            .collect();
        for block in bytes.chunks_exact_mut(stride) {
            match ty {
                GgmlType::Q4K | GgmlType::Q5K => {
                    block[..2].copy_from_slice(&0x0a00_u16.to_le_bytes());
                    block[2..4].copy_from_slice(&0x0800_u16.to_le_bytes());
                }
                GgmlType::Q6K => block[208..210].copy_from_slice(&0x0400_u16.to_le_bytes()),
                _ => unreachable!(),
            }
        }
        bytes
    }

    // Real .nncoss page reader, including page padding, with no model download.
    fn paged(
        cache: Arc<PagedExpertCache>,
        n: usize,
        h: usize,
        i: usize,
        down: GgmlType,
    ) -> PagedQuantExperts {
        let q4 = QuantEncoding::Ggml(GgmlType::Q4K);
        let down_enc = QuantEncoding::Ggml(down);
        let spec = ExpertPagesSpec::new_split(n, h, i, q4, q4, down_enc).unwrap();
        let manifest = serde_json::json!({
            "kind": "llm", "format": "nncoss-package", "version": VERSION,
            "weights":{"w":{"expert_pages":{"blk.0":{
                "num_experts":spec.num_experts,"hidden":spec.hidden,"intermediate":spec.intermediate,
                "gate_encoding":q4.name(),"up_encoding":q4.name(),"down_encoding":down_enc.name(),
                "gate_bytes":spec.gate_bytes,"up_bytes":spec.up_bytes,"down_bytes":spec.down_bytes,
                "page_bytes":spec.page_bytes,"offset":0,"length":spec.total_bytes().unwrap()
            }}}}
        }).to_string();
        let mut raw = MAGIC.to_vec();
        raw.extend_from_slice(&VERSION.to_le_bytes());
        raw.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
        raw.extend_from_slice(manifest.as_bytes());
        raw.resize(raw.len().next_multiple_of(64), 0);
        for e in 0..spec.num_experts {
            let end = raw.len() + spec.page_bytes;
            raw.extend(quant_bytes(GgmlType::Q4K, h * i / 256, e * 41));
            raw.extend(quant_bytes(GgmlType::Q4K, h * i / 256, e * 41 + 7));
            raw.extend(quant_bytes(down, h * i / 256, e * 41 + 11));
            raw.resize(end, 0);
        }
        let package =
            Package::from_storage(Arc::new(MemoryStorage::new("test.nncoss", raw))).unwrap();
        PagedQuantExperts::open_nncoss_pages(0, Arc::new(package), "w", "blk.0", cache).unwrap()
    }

    /// Use real expert weights with a controlled router. Exercise prefill and
    /// decode under host cache pressure without loading the full backbone.
    #[test]
    #[ignore = "requires NNCOSS_BENCH_PACKAGE with grouped K experts and an exact Vulkan device"]
    fn check_paged_expert_recycling_on_package() {
        let path = std::env::var_os("NNCOSS_BENCH_PACKAGE").unwrap();
        let package = Arc::new(Package::open(std::path::Path::new(&path)).unwrap());
        let device = Device::gpu().unwrap();
        assert!(device.bit_exact());
        println!("{}", device.name());
        let mut tested = BTreeSet::new();
        const K: usize = 8;
        for group in package.groups() {
            for (name, entry) in package.group_expert_pages(group) {
                let spec = entry.spec;
                let (e, h) = (spec.num_experts, spec.hidden);
                if !(2 * K..=h.min(MAX_EXPERTS)).contains(&e) || tested.contains(&spec.page_bytes) {
                    continue;
                }
                let mut cache = PagedExpertCache::new(K * spec.page_bytes);
                // Force GPU uploads through the same bounded host page cache.
                cache.device_pages.budget = 0;
                let cache = Arc::new(cache);
                let bank = PagedQuantExperts::open_nncoss_pages(
                    0,
                    package.clone(),
                    group,
                    name,
                    cache.clone(),
                )
                .unwrap();
                if grouped::layout(&bank).is_none() {
                    continue;
                }
                let mut w = vec![0.; e * h];
                for id in 0..e {
                    w[id * h + id] = 1.;
                }
                let gate = Linear::new(w, None, e, h).unwrap();
                let moe = SparseMoe::new(K, true, gate, Arc::new(bank), None).unwrap();
                for (rows, shift) in [(8, 0), (1, 0), (1, 4), (1, 8), (1, 0)] {
                    let mut x = test_values(rows * h, 109);
                    for (r, row) in x.chunks_exact_mut(h).enumerate() {
                        row[..e].fill(0.);
                        for rank in 0..K {
                            row[r + shift + rank] = (K - rank) as f32 * 0.25;
                        }
                    }
                    let host = Array::Host(x);
                    let expected = moe.run(&host).unwrap().into_vec().unwrap();
                    let actual = moe
                        .run(&host.on(&device).unwrap())
                        .unwrap()
                        .into_vec()
                        .unwrap();
                    check(&device, &expected, &actual);
                }
                let stats = cache.stats();
                assert!(stats.evictions > 0 && stats.hits > 0);
                assert!(stats.used_bytes <= stats.budget_bytes);
                assert!(cache.grouped_gpu_stats().uploads > 0);
                println!("{name} page_bytes={} {stats:?}", spec.page_bytes);
                tested.insert(spec.page_bytes);
            }
        }
        assert!(!tested.is_empty(), "no compatible expert pages");
    }

    #[test]
    fn paged_kquant_matches_cpu_prefill_decode_and_reuses_device_pages() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        let mut cache = PagedExpertCache::new(1 << 20);
        cache.device_pages.budget = 1 << 20;
        let cache = Arc::new(cache);
        let experts = Arc::new(paged(Arc::clone(&cache), 4, 256, 256, GgmlType::Q5K));
        let qlinear = |ty, seed| {
            let bytes = quant_bytes(ty, 256, seed);
            let w = nncoss_core::GgufMatrix::new(ty, 256, 256, bytes).unwrap();
            Linear::from_weight(Weight::Gguf(w), None, 256, 256).unwrap()
        };
        let shared = Mlp::Gated {
            gate: qlinear(GgmlType::Q4K, 7),
            up: qlinear(GgmlType::Q4K, 11),
            down: qlinear(GgmlType::Q6K, 13),
            activation: Activation::Silu,
        };
        let gate = Linear::new(test_values(4 * 256, 19), None, 4, 256).unwrap();
        let sg = Linear::new(test_values(256, 43), None, 1, 256).unwrap();
        let moe = SparseMoe::new(3, true, gate, experts, Some((shared, sg))).unwrap();
        moe.validate_gpu().unwrap();
        for rows in [13, 3, 1] {
            let host = Array::Host(test_values(rows * 256, 77));
            let expected = moe.run(&host).unwrap().into_vec().unwrap();
            let input = host.on(&device).unwrap();
            let strict = moe.run(&input).unwrap();
            assert!(matches!(strict, Array::Gpu(_)));
            check(&device, &expected, &strict.into_vec().unwrap());
            let before = cache.stats();
            let traffic = cache.grouped_gpu_stats();
            let assisted = moe.run_on(&host, &device).unwrap();
            assert!(matches!(assisted, Array::Host(_)));
            check(&device, &expected, &assisted.into_vec().unwrap());
            if rows == 1 {
                assert_eq!(cache.stats(), before, "热解码未复用 GPU 专家页");
                let now = cache.grouped_gpu_stats();
                assert_eq!(now.hits - traffic.hits, 3);
                assert_eq!(now.uploads, traffic.uploads);
                assert_eq!(now.uploaded_bytes, traffic.uploaded_bytes);
            }
        }
        let counts = ctx.completed_kernels();
        // Two prefill and two decode forwards. Each quantizes x once for the
        // gate, up and routed experts, then one shared and one routed hidden.
        assert_eq!(counts["quantize_rows_q8k"], 6 * 3);
        assert!(counts.keys().any(|k| k.starts_with("moe_grouped_k_batch")));
        let grouped_kernel = if ctx.gpu().integer_dot() {
            "moe_grouped_k_dot"
        } else {
            "moe_grouped_k"
        };
        for name in [
            "moe_route",
            grouped_kernel,
            "moe_swiglu",
            "moe_reduce",
            "nn_matvec_q4k",
            "nn_matvec_q6k",
        ] {
            assert!(
                counts.get(name).copied().unwrap_or(0) > 0,
                "未在 GPU 上执行 {name}"
            );
        }
    }

    #[test]
    #[ignore = "requires a discrete GPU; compares native and grouped page dispatches"]
    fn benchmark_grouped_k() {
        use std::time::Instant;
        let device = Device::gpu().expect("benchmark requires a Vulkan device");
        let ctx = device.gpu_context().unwrap();
        const N: usize = 16;
        const H: usize = 2048;
        const I: usize = 512;
        const K: usize = 8;
        for tokens in [1, 32] {
            let slots = tokens * K;
            let selected: Vec<_> = (0..slots).map(|s| ((s + s / K) % N) as f32).collect();
            let x = ctx.upload(&test_values(tokens * H, 123)).unwrap();
            let mut reference: Option<Vec<f32>> = None;
            for (grouped, resident) in [(false, true), (true, false), (true, true)] {
                if tokens > 1 && grouped && resident {
                    continue; // The prefill case measures streaming without retained pages.
                }
                let mut plan = Schedule::from_ids(&selected, N, K).unwrap();
                let mut cache = PagedExpertCache::new(64 << 20);
                cache.device_pages.budget = if resident { 64 << 20 } else { 0 };
                let bank = Arc::new(paged(Arc::new(cache), N, H, I, GgmlType::Q5K));
                let router = Linear::new(vec![0.; N * H], None, N, H).unwrap();
                let moe = SparseMoe::new(K, true, router, bank.clone(), None).unwrap();
                let mut run = || {
                    if grouped {
                        grouped::run(
                            &bank,
                            grouped::layout(&bank).unwrap(),
                            &nncoss_gpu::nn::ProjectionInput::new(&x),
                            &mut plan,
                            None,
                        )
                        .map(|(out, _)| out)
                    } else {
                        let order = ctx.upload_u32(&plan.order).unwrap();
                        generic_batch(&moe, &x, &order, &plan.groups)
                    }
                    .unwrap()
                };
                let actual = run().download().unwrap();
                if let Some(expected) = &reference {
                    check(&device, expected, &actual);
                } else {
                    reference = Some(actual);
                }
                let iter = if tokens == 1 { 24 } else { 5 };
                let before: u64 = ctx.completed_kernels().values().sum();
                let prior = bank.cache.grouped_gpu_stats();
                let mut times = Vec::with_capacity(iter);
                for _ in 0..iter {
                    let start = Instant::now();
                    let out = run();
                    ctx.flush().unwrap();
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                    std::hint::black_box(out);
                }
                times.sort_by(f64::total_cmp);
                let ops = ctx.completed_kernels().values().sum::<u64>() - before;
                let after = bank.cache.grouped_gpu_stats();
                let bytes = (after.uploaded_bytes - prior.uploaded_bytes) / iter as u64;
                eprintln!(
                    "grouped={grouped} cache={resident} tokens={tokens} slots={slots} dispatches={} median_ms={:.3} grouped_upload_bytes={bytes}",
                    ops / iter as u64,
                    times[iter / 2]
                );
                if grouped && resident {
                    assert_eq!(bytes, 0);
                    assert_eq!(after.hits - prior.hits, (slots * iter) as u64);
                }
            }
        }
    }

    #[test]
    fn shared_pages_promote_without_rereading_and_preserve_routing() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        if ctx.memory_heaps().1 == 0 {
            return; // Unified memory has no separate non-local heap.
        }
        const H: usize = 256;
        const E: usize = 4;
        const K: usize = 2;
        let q4 = QuantEncoding::Ggml(GgmlType::Q4K);
        let page = ExpertPagesSpec::new_split(E, H, H, q4, q4, q4)
            .unwrap()
            .page_bytes;
        let mut cache = PagedExpertCache::new(0);
        cache.device_pages.budget = Context::allocation_size(K * page);
        cache.device_pages.shared_budget = Some((E - K) * page);
        let cache = Arc::new(cache);
        let experts = Arc::new(paged(Arc::clone(&cache), E, H, H, GgmlType::Q4K));
        let mut w = vec![0.; E * H];
        for id in 0..E {
            w[id * H + id] = 1.;
        }
        let moe =
            SparseMoe::new(K, true, Linear::new(w, None, E, H).unwrap(), experts, None).unwrap();
        for (step, first) in [0, 2, 0, 1, 2, 0].into_iter().enumerate() {
            let mut x = test_values(H, step as u32 + 9);
            x[..E].fill(0.);
            x[first] = 2.;
            x[first + 1] = 1.;
            let x = Array::Host(x);
            let expected = moe.run(&x).unwrap().into_vec().unwrap();
            let before = cache.stats();
            let actual = moe
                .run(&x.on(&device).unwrap())
                .unwrap()
                .into_vec()
                .unwrap();
            check(&device, &expected, &actual);
            if step >= 2 {
                assert_eq!(cache.stats(), before, "共享命中不应访问主机专家缓存");
            }
        }
        let traffic = cache.grouped_gpu_stats();
        assert_eq!(traffic.uploads, 4);
        assert_eq!(traffic.hits + traffic.shared_hits + traffic.uploads, 12);
        assert!(traffic.shared_hits >= 4);
        assert_eq!(traffic.shared_bytes as usize, (E - K) * page);
    }

    #[test]
    fn grouped_q5_ragged_hot_rows_preserve_order_and_skip_prompt_writeback() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        const H: usize = 256;
        const E: usize = 4;
        let q4 = QuantEncoding::Ggml(GgmlType::Q4K);
        let q5 = QuantEncoding::Ggml(GgmlType::Q5K);
        let page = ExpertPagesSpec::new_split(E, H, H, q4, q4, q5)
            .unwrap()
            .page_bytes;
        let mut cache = PagedExpertCache::new(0);
        cache.device_pages.budget = Context::allocation_size(2 * page);
        assert!(cache.device_pages.budget < 3 * page);
        cache.device_pages.shared_budget = Some(2 * page);
        let cache = Arc::new(cache);
        let experts = Arc::new(paged(cache.clone(), E, H, H, GgmlType::Q5K));
        let mut weights = vec![0.; E * H];
        for id in 0..E {
            weights[id * H + id] = 1.;
        }
        let gate = Linear::new(weights, None, E, H).unwrap();
        let moe = SparseMoe::new(2, true, gate, experts, None).unwrap();
        // IDs 0,1,2,3 serve 7,9,5,11 rows. Only 1 and 3 fit the resident slab.
        let prompt = [
            (3, 1),
            (3, 1),
            (3, 1),
            (3, 1),
            (3, 1),
            (3, 0),
            (3, 0),
            (3, 0),
            (3, 0),
            (3, 2),
            (3, 2),
            (1, 0),
            (1, 0),
            (1, 2),
            (1, 2),
            (0, 2),
        ];
        let run = |pairs: &[(usize, usize)]| {
            let mut x = test_values(pairs.len() * H, 17);
            for (row, &(a, b)) in x.chunks_exact_mut(H).zip(pairs) {
                row[..E].fill(0.);
                row[a] = 2.;
                row[b] = 1.;
            }
            let x = Array::Host(x);
            let expected = moe.run(&x).unwrap().into_vec().unwrap();
            let actual = moe
                .run(&x.on(&device).unwrap())
                .unwrap()
                .into_vec()
                .unwrap();
            check(&device, &expected, &actual);
            cache.grouped_gpu_stats()
        };
        assert_eq!(run(&prompt).uploads, 4);
        let second = run(&prompt);
        assert_eq!((second.prefill_hits, second.uploads), (2, 6));
        let kernels = ctx.completed_kernels();
        assert_eq!(
            kernels
                .iter()
                .filter(|(k, _)| k.starts_with("moe_grouped_k_batch"))
                .map(|(_, n)| *n)
                .sum::<u64>(),
            6
        );
        let cold = run(&[(0, 2)]);
        assert_eq!((cold.misses, cold.shared_written_bytes), (2, 0));
        if ctx.memory_heaps().1 > 0 {
            assert_eq!(run(&[(3, 1)]).shared_written_bytes, (2 * page) as u64);
            assert_eq!(run(&[(0, 2)]).shared_hits, 2);
        }
    }

    #[test]
    fn grouped_k_spans_multiple_page_and_task_batches() {
        let Some(device) = gpu() else { return };
        let ctx = device.gpu_context().unwrap();
        const E: usize = 26;
        const H: usize = 512;
        const I: usize = 256;
        const K: usize = 8;
        let q4 = QuantEncoding::Ggml(GgmlType::Q4K);
        let page = ExpertPagesSpec::new_split(E, H, I, q4, q4, q4)
            .unwrap()
            .page_bytes;
        let budget = Context::allocation_size(K * page);
        assert!(budget < (K + 1) * page);
        let mut cache = PagedExpertCache::new(8 << 20);
        cache.device_pages.budget = budget;
        cache.device_pages.shared_budget = Some(0);
        let cache = Arc::new(cache);
        let experts = Arc::new(paged(Arc::clone(&cache), E, H, I, GgmlType::Q4K));
        let mut w = vec![0.0; E * H];
        for id in 0..E {
            w[id * H + id] = 1.0;
        }
        let gate = Linear::new(w, None, E, H).unwrap();
        let moe = SparseMoe::new(K, true, gate, experts, None).unwrap();
        // Exactly K slots. Test replacement with the cold experts ordered
        // both before and after hits, then prefill between identical decodes.
        let dot = ctx.gpu().integer_dot();
        for (rows, shift, expected_loads, task_batches) in [
            (E, 0, E, if dot { 2 } else { 4 }),
            (1, 0, 0, 1),
            (1, 3, 3, 1),
            (1, 0, 3, 1),
            (E, 0, E - K, if dot { 3 } else { 4 }),
            // With the resident prefix, 192 / 384 / 48 rows must split
            // within the second transfer even at the wider 256-row cap.
            (3 * E, 0, E - K, if dot { 4 } else { 10 }),
            (1, 0, 0, 1),
        ] {
            let mut x = test_values(rows * H, 109);
            for (r, row) in x.chunks_exact_mut(H).enumerate() {
                row[..E].fill(0.0);
                for rank in 0..K {
                    row[(r + shift + rank) % E] = (K - rank) as f32 * 0.25;
                }
            }
            let host = Array::Host(x);
            let expected = moe.run(&host).unwrap().into_vec().unwrap();
            let prior = cache.stats();
            let before = cache.grouped_gpu_stats();
            let counts = ctx.completed_kernels();
            let actual = moe
                .run(&host.on(&device).unwrap())
                .unwrap()
                .into_vec()
                .unwrap();
            check(&device, &expected, &actual);
            let traffic = cache.grouped_gpu_stats();
            assert_eq!(traffic.uploads - before.uploads, expected_loads as u64);
            assert_eq!(
                traffic.uploaded_bytes - before.uploaded_bytes,
                (expected_loads * page) as u64
            );
            if rows == 1 {
                assert_eq!(traffic.resident_bytes, budget as u64);
                assert_eq!(traffic.hits - before.hits, (K - expected_loads) as u64);
                assert_eq!(traffic.misses - before.misses, expected_loads as u64);
                assert_eq!(traffic.prefill_uploads, before.prefill_uploads);
                let replacements = if before.resident_bytes == 0 {
                    0
                } else {
                    expected_loads
                };
                assert_eq!(traffic.evictions - before.evictions, replacements as u64);
            } else {
                assert_eq!(
                    traffic.prefill_uploads - before.prefill_uploads,
                    expected_loads as u64
                );
                assert_eq!(
                    traffic.prefill_hits - before.prefill_hits,
                    (E - expected_loads) as u64
                );
                assert_eq!(traffic.resident_bytes, budget as u64);
                assert_eq!(traffic.evictions, before.evictions);
                assert_eq!(traffic.hits, before.hits);
                assert_eq!(traffic.misses, before.misses);
            }
            let after = cache.stats();
            assert_eq!(
                after.hits + after.misses - prior.hits - prior.misses,
                expected_loads as u64
            );
            let next = ctx.completed_kernels();
            let delta = |name: &str| {
                next.get(name).copied().unwrap_or(0) - counts.get(name).copied().unwrap_or(0)
            };
            assert_eq!(
                delta("moe_grouped_k")
                    + delta("moe_grouped_k_dot")
                    + delta("moe_grouped_k_batch")
                    + delta("moe_grouped_k_batch_dot"),
                2 * task_batches
            );
            if rows > 1 {
                assert_eq!(
                    delta("moe_grouped_k_batch") + delta("moe_grouped_k_batch_dot"),
                    2 * task_batches
                );
            }
            assert_eq!(delta("quantize_rows_q8k"), 1 + task_batches);
            assert_eq!(delta("moe_swiglu"), task_batches);
            assert_eq!(delta("moe_gather"), 0);
        }
    }
}
