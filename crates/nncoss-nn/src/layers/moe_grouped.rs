//! Grouped native Q4_K and Q5_K pages. The task table points to the input
//! row and the expert's slot within a resident slab or streamed batch. No expanded weights,
//! token duplications or per-expert device readbacks are required.
use super::*;
use crate::package::ExpertPagesSpec;
use nncoss_gpu::nn::{ActivationBlocks, ProjectionInput};
use nncoss_gpu::{MOE_GROUPED_K, MOE_GROUPED_K_BATCH, MOE_GROUPED_K_BATCH_DOT, MOE_GROUPED_K_DOT};

const MAX_TRANSFER: usize = 32 << 20;
const MAX_TASKS: usize = 64;
const MAX_MACS: usize = 128 << 20;

pub(super) struct Layout {
    spec: ExpertPagesSpec,
    gate_words: u32,
    down_words: u32,
}

fn block_words(enc: QuantEncoding) -> Option<u32> {
    match enc {
        QuantEncoding::Ggml(GgmlType::Q4K) => Some(36),
        QuantEncoding::Ggml(GgmlType::Q5K) => Some(44),
        _ => None,
    }
}

pub(super) fn layout(bank: &PagedQuantExperts) -> Option<Layout> {
    let PagedExpertSource::NncossPages { entry, .. } = &bank.source else {
        return None;
    };
    let spec = entry.spec;
    if !spec.hidden.is_multiple_of(256)
        || !spec.intermediate.is_multiple_of(256)
        || !spec.page_bytes.is_multiple_of(4)
        || spec.page_bytes > MAX_TRANSFER
        || spec.up_encoding.is_some_and(|up| up != spec.gate_encoding)
        || spec.hidden.div_ceil(8) > MAX_GROUPS
        || (2 * spec.intermediate).div_ceil(8) > MAX_GROUPS
    {
        return None;
    }
    Some(Layout {
        spec,
        gate_words: block_words(spec.gate_encoding)?,
        down_words: block_words(spec.down_encoding)?,
    })
}

// One lazily allocated, fixed-capacity buffer per (context, layer).
// The key is outside the valid expert range and shares the native LRU budget.
const SLAB_KEY: usize = usize::MAX;

// Reserve enough storage for a complete selection before sharing spare bytes.
// If even the minimum does not fit all layers, cache a stable subset in file
// order. Rotation through the global LRU would evict every slot on every step.
fn layer_budget(
    budget: usize,
    requested: usize,
    target: u64,
    layers: impl Iterator<Item = (u64, usize)>,
) -> usize {
    let mut reserve = 0usize;
    let mut count = 0usize;
    let mut own = 0usize;
    let mut earlier = 0usize;
    for (offset, bytes) in layers {
        let Some(size) = requested.checked_mul(bytes).filter(|n| *n <= MAX_TRANSFER) else {
            continue;
        };
        let minimum = Context::allocation_size(size);
        reserve = reserve.saturating_add(minimum);
        if offset == target {
            own = minimum;
        } else if offset < target {
            earlier = earlier.saturating_add(minimum);
        }
        count += 1;
    }
    if own == 0 || own > budget.saturating_sub(earlier) {
        return 0;
    }
    own + budget.saturating_sub(reserve) / count
}

// The shared tier is exclusive: a promoted page no longer occupies a
// shared slot. Allocate blocks only as the device actually evicts pages.
struct SharedPages {
    blocks: Vec<DeviceArray>,
    slots: Vec<(Option<usize>, u64)>,
    capacity: usize,
    per_block: usize,
    words: usize,
    used: Arc<std::sync::atomic::AtomicUsize>,
    limit: usize,
}

impl Drop for SharedPages {
    fn drop(&mut self) {
        self.used.fetch_sub(
            self.slots.len() * self.words * 4,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

impl SharedPages {
    fn grow(&mut self, ctx: &Context) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.per_block.min(self.capacity - self.slots.len());
        let bytes = n * self.words * 4;
        if n == 0 {
            return false;
        }
        // Reserve the whole block before allocation, even when layers grow concurrently.
        let counter = &self.used;
        let mut used = counter.load(Relaxed);
        loop {
            let Some(next) = used.checked_add(bytes).filter(|&b| b <= self.limit) else {
                return false;
            };
            match counter.compare_exchange_weak(used, next, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(current) => used = current,
            }
        }
        match ctx.shared_workspace(n * self.words) {
            Ok(pages) => {
                self.blocks.push(pages);
                self.slots.resize(self.slots.len() + n, (None, 0));
                true
            }
            Err(_) => {
                self.used.fetch_sub(bytes, Relaxed);
                self.capacity = self.slots.len();
                false
            }
        }
    }

    fn victim(&mut self, ctx: &Context, clock: u64) -> Option<usize> {
        if let Some(i) = self
            .slots
            .iter()
            .position(|&(key, stamp)| key.is_none() && stamp != clock)
        {
            return Some(i);
        }
        let first = self.slots.len();
        if self.grow(ctx) {
            return Some(first);
        }
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.1 != clock)
            .min_by_key(|(_, s)| s.1)
            .map(|(i, _)| i)
    }

    // One command per touched buffer. No host mapping or CPU round-trip.
    fn transfer(
        &self,
        local: &DeviceArray,
        moves: &[(usize, usize, usize)],
        promote: bool,
    ) -> Result<(), String> {
        let ctx = local.context();
        let mut by_block = std::collections::BTreeMap::new();
        for &(shared_slot, local_slot, _) in moves {
            let a = shared_slot % self.per_block * self.words;
            let b = local_slot * self.words;
            let region = if promote {
                (a, b, self.words)
            } else {
                (b, a, self.words)
            };
            by_block
                .entry(shared_slot / self.per_block)
                .or_insert_with(Vec::new)
                .push(region);
        }
        for (index, regions) in by_block {
            let shared = &self.blocks[index];
            let (src, dst) = if promote {
                (shared, local)
            } else {
                (local, shared)
            };
            ctx.copy_segments(src, dst, &regions).map_err(gpu_error)?;
        }
        Ok(())
    }
}

pub(super) struct Slab {
    shared: SharedPages,
    pages: DeviceArray,
    slots: Vec<(Option<usize>, u64)>,
    clock: u64,
}

impl Slab {
    fn acquire(
        bank: &PagedQuantExperts,
        ctx: &Context,
        page_bytes: usize,
        requested: usize,
        partition: Option<usize>,
    ) -> Result<Option<Arc<Mutex<Self>>>, String> {
        let cache = &bank.cache.device_pages;
        if cache.budget == 0 {
            return Ok(None);
        }
        let key = (
            ctx.id(),
            bank.layer_id,
            SLAB_KEY - usize::from(partition.is_some()),
        );
        if let Some(DevicePage::Slab(slab)) = cache.get(key) {
            return Ok(Some(slab));
        }
        // Divide by the actual number of paged layers, respecting the pool
        // size classes. Otherwise the first layers evict the last on every step.
        let PagedExpertSource::NncossPages { package, entry } = &bank.source else {
            return Ok(None);
        };
        let mut layers: Vec<_> = package
            .groups()
            .map(|g| package.group_expert_pages(g))
            .find(|entries| entries.iter().any(|(_, e)| e.offset() == entry.offset()))
            .ok_or("缺少专家页所在权重组")?;
        if let Some(n) = partition {
            // Package offsets follow lexical order (blk.10 before blk.2).
            // Select the suffix by logical layer number before sharing bytes.
            layers.sort_unstable_by_key(|(name, _)| {
                std::cmp::Reverse(
                    name.rsplit('.')
                        .next()
                        .and_then(|s| s.parse::<usize>().ok()),
                )
            });
            layers.truncate(n);
        }
        let (local, shared) = cache.limits(ctx);
        let layer_count = layers.len();
        let budget = layer_budget(
            local,
            requested,
            entry.offset(),
            layers
                .into_iter()
                .map(|(_, e)| (e.offset(), e.spec.page_bytes)),
        )
        .min(ctx.storage_buffer_limit());
        let mut capacity = (budget / page_bytes).min(bank.num_experts);
        while capacity >= requested && Context::allocation_size(capacity * page_bytes) > budget {
            capacity -= 1;
        }
        if capacity < requested {
            return Ok(None);
        }
        let pages = loop {
            match ctx.local_workspace(capacity * (page_bytes / 4)) {
                Ok(buffer) => break buffer,
                Err(_) if capacity > requested => capacity = (capacity / 2).max(requested),
                Err(_) => return Ok(None),
            }
        };
        let cost = Context::allocation_size(capacity * page_bytes);
        let slab = Self {
            shared: SharedPages {
                blocks: Vec::new(),
                slots: Vec::new(),
                capacity: (shared / layer_count / page_bytes).min(bank.num_experts - capacity),
                per_block: MAX_TRANSFER / page_bytes,
                words: page_bytes / 4,
                used: Arc::clone(&cache.shared_used),
                limit: shared,
            },
            pages,
            slots: vec![(None, 0); capacity],
            clock: 0,
        };
        let value = DevicePage::Slab(Arc::new(Mutex::new(slab)));
        let DevicePage::Slab(slab) = cache.insert_or_get(key, cost, value, local) else {
            return Err("GPU 专家缓存槽键冲突".into());
        };
        Ok(Some(slab))
    }

    // For a long first prompt, stream in file order. Saving selected pages
    // on the device avoids a separate round of random, synchronous host reads.
    fn initial_slots(
        &self,
        groups: &[(usize, usize)],
        experts: usize,
    ) -> Option<Vec<Option<usize>>> {
        if groups.len() <= self.slots.len() || self.slots.iter().any(|(id, _)| id.is_some()) {
            return None;
        }
        let mut ranked = groups.to_vec();
        ranked.sort_unstable_by_key(|&(id, rows)| (std::cmp::Reverse(rows), id));
        let mut slots = vec![None; experts];
        for (slot, &(id, _)) in ranked.iter().take(self.slots.len()).enumerate() {
            // LRU breaks equal timestamps by increasing slot index.
            slots[id] = Some(self.slots.len() - 1 - slot);
        }
        Some(slots)
    }

    fn save_batch(
        &mut self,
        pages: &DeviceArray,
        groups: &[(usize, usize)],
        slots: &[Option<usize>],
        words: usize,
    ) -> Result<(), String> {
        let moves: Vec<_> = groups
            .iter()
            .enumerate()
            .filter_map(|(i, &(id, _))| slots[id].map(|dst| (i * words, dst * words, words)))
            .collect();
        pages
            .context()
            .copy_segments(pages, &self.pages, &moves)
            .map_err(gpu_error)?;
        for &(id, _) in groups {
            if let Some(slot) = slots[id] {
                self.slots[slot] = (Some(id), 0);
            }
        }
        Ok(())
    }

    // Keep experts used by most prompt rows. Only empty slots are filled:
    // a follow-up prompt cannot evict pages from a previous decoding step.
    fn prefill(
        &mut self,
        bank: &PagedQuantExperts,
        page_bytes: usize,
        plan: &mut Schedule,
    ) -> Result<usize, String> {
        let mut locations = vec![None; bank.num_experts];
        let mut empty = Vec::new();
        for (slot, &(id, _)) in self.slots.iter().enumerate() {
            if let Some(id) = id {
                locations[id] = Some(slot);
            } else {
                empty.push(slot);
            }
        }
        let mut candidates: Vec<_> = plan
            .groups
            .iter()
            .copied()
            .filter(|&(id, _)| locations[id].is_none())
            .collect();
        candidates.sort_unstable_by_key(|&(id, rows)| (std::cmp::Reverse(rows), id));
        let fill: Vec<_> = candidates
            .into_iter()
            .zip(empty.into_iter().rev())
            .map(|((id, _), slot)| (id, slot))
            .collect();
        let per_batch = (MAX_TRANSFER / page_bytes).min(MAX_RECYCLED_SLABS);
        for batch in fill.chunks(per_batch) {
            let pages = parallel_map(batch.len(), page_bytes, &|i| bank.load_expert(batch[i].0))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            let mut chunks = Vec::with_capacity(batch.len());
            for (&(_, slot), page) in batch.iter().zip(&pages) {
                chunks.push((slot * (page_bytes / 4), page_data(page, page_bytes)?));
            }
            self.pages
                .context()
                .upload_segments_into(&self.pages, &chunks)
                .map_err(gpu_error)?;
            for &(id, slot) in batch {
                self.slots[slot] = (Some(id), 0);
                locations[id] = Some(slot);
            }
        }
        // Group resident tasks first. Keep the per-token reduction order and
        // route weights intact by updating only the task -> row indirection.
        let slots = plan.order.len() / 4;
        let mut groups = Vec::with_capacity(plan.groups.len());
        let mut old_to_new = vec![0u32; slots];
        let mut inputs = Vec::with_capacity(slots);
        let mut warm = 0;
        for resident in [true, false] {
            let mut start = 0;
            for &(id, count) in &plan.groups {
                let end = start + count;
                if locations[id].is_some() == resident {
                    let page = locations[id].unwrap_or(groups.len()) as u32;
                    let dst = inputs.len();
                    inputs.extend_from_slice(&plan.order[start..end]);
                    for (j, index) in old_to_new[start..end].iter_mut().enumerate() {
                        *index = (dst + j) as u32;
                    }
                    plan.order[3 * slots + dst..3 * slots + dst + count].fill(page);
                    groups.push((id, count));
                    warm += usize::from(resident);
                }
                start = end;
            }
        }
        plan.order[..slots].copy_from_slice(&inputs);
        for src in &mut plan.order[slots..2 * slots] {
            *src = old_to_new[*src as usize];
        }
        plan.groups = groups;
        record(bank, page_bytes, warm, fill.len(), Traffic::default());
        Ok(warm)
    }

    fn prepare(
        &mut self,
        bank: &PagedQuantExperts,
        page_bytes: usize,
        groups: &[(usize, usize)],
        indices: &mut [u32],
    ) -> Result<(), String> {
        // Pin every hit first. A miss early in task order must never overwrite
        // a resident expert that a later task in this same dispatch will read.
        self.clock += 1;
        let mut misses = Vec::with_capacity(groups.len());
        for (task, &(expert, _)) in groups.iter().enumerate() {
            if let Some(slot) = self.slots.iter().position(|&(id, _)| id == Some(expert)) {
                self.slots[slot].1 = self.clock;
                indices[task] = slot as u32;
            } else {
                misses.push((task, expert, false));
            }
        }
        let mut evicted = 0;
        let mut promoted = Vec::new();
        let mut demoted = Vec::new();
        let mut loads = Vec::new();
        let ctx = self.pages.context();
        // Pin shared hits too, before selecting destinations for evicted pages.
        for (task, expert, reused) in &mut misses {
            let (slot, entry) = self
                .slots
                .iter_mut()
                .enumerate()
                .filter(|(_, entry)| entry.1 != self.clock)
                .min_by_key(|(_, entry)| (entry.0.is_some(), entry.1))
                .ok_or("GPU 专家槽不足")?;
            *reused = entry.1 != 0;
            entry.1 = self.clock;
            indices[*task] = slot as u32;
            *task = slot;
            if let Some(i) = self.shared.slots.iter().position(|s| s.0 == Some(*expert)) {
                self.shared.slots[i].1 = self.clock;
                promoted.push((i, slot, *expert));
            } else {
                loads.push((slot, *expert));
            }
        }
        let cold = parallel_map(loads.len(), page_bytes, &|i| {
            bank.load_expert_hot(loads[i].1)
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        // When both tiers are full, move shared hits to temporary device
        // storage before assigning victims. The freed slots can then accept
        // the evicted pages without losing data in a full-set swap.
        let words = page_bytes / 4;
        let staged = if !promoted.is_empty()
            && self.shared.slots.len() == self.shared.capacity
            && self.shared.slots.iter().filter(|s| s.0.is_none()).count() < misses.len()
        {
            if let Ok(scratch) = ctx.workspace(promoted.len() * words) {
                let moves = promoted
                    .iter()
                    .enumerate()
                    .map(|(j, &(i, _, id))| (i, j, id))
                    .collect::<Vec<_>>();
                self.shared.transfer(&scratch, &moves, true)?;
                for &(i, _, _) in &promoted {
                    self.shared.slots[i] = (None, 0);
                }
                Some(scratch)
            } else {
                None
            }
        } else {
            None
        };
        for &(slot, _, reused) in &misses {
            if let Some(old) = self.slots[slot].0.take() {
                evicted += 1;
                // A page that only served the prompt has no demonstrated
                // decode reuse. Avoid copying it back over the bus on eviction.
                if reused && let Some(i) = self.shared.victim(ctx, self.clock) {
                    self.shared.slots[i] = (None, self.clock);
                    demoted.push((i, slot, old));
                }
            }
        }
        // Save local victims before overwriting them. Publish tags only after
        // the corresponding ordered GPU copy is successfully enqueued.
        self.shared.transfer(&self.pages, &demoted, false)?;
        for &(i, _, old) in &demoted {
            self.shared.slots[i].0 = Some(old);
        }
        if let Some(scratch) = staged {
            let regions = promoted
                .iter()
                .enumerate()
                .map(|(j, &(_, slot, _))| (j * words, slot * words, words))
                .collect::<Vec<_>>();
            ctx.copy_segments(&scratch, &self.pages, &regions)
                .map_err(gpu_error)?;
        } else {
            self.shared.transfer(&self.pages, &promoted, true)?;
            for &(i, _, _) in &promoted {
                self.shared.slots[i] = (None, 0);
            }
        }
        if !cold.is_empty() {
            let mut chunks = Vec::with_capacity(loads.len());
            for (&(slot, _), page) in loads.iter().zip(&cold) {
                chunks.push((slot * (page_bytes / 4), page_data(page, page_bytes)?));
            }
            ctx.upload_segments_into(&self.pages, &chunks)
                .map_err(gpu_error)?;
        }
        for &(slot, expert, _) in &misses {
            self.slots[slot].0 = Some(expert);
        }
        let traffic = Traffic {
            evicted,
            promoted: promoted.len(),
            demoted: demoted.len(),
            decode: true,
        };
        record(bank, page_bytes, groups.len(), loads.len(), traffic);
        Ok(())
    }
}

#[derive(Default)]
struct Traffic {
    evicted: u64,
    promoted: usize,
    demoted: usize,
    decode: bool,
}

fn record(
    bank: &PagedQuantExperts,
    page_bytes: usize,
    requests: usize,
    uploads: usize,
    traffic: Traffic,
) {
    let mut pages = bank
        .cache
        .device_pages
        .pages
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let stats = &mut pages.grouped;
    if traffic.decode {
        let misses = uploads + traffic.promoted;
        stats.hits += (requests - misses) as u64;
        stats.misses += misses as u64;
        stats.evictions += traffic.evicted;
        stats.shared_hits += traffic.promoted as u64;
        stats.shared_written_bytes += (traffic.demoted * page_bytes) as u64;
    } else {
        stats.prefill_uploads += uploads as u64;
        stats.prefill_hits += (requests - uploads) as u64;
    }
    stats.uploads += uploads as u64;
    stats.uploaded_bytes += (uploads * page_bytes) as u64;
}

fn page_data(page: &CachedExpertWeights, page_bytes: usize) -> Result<&[u8], String> {
    match page {
        CachedExpertWeights::GgmlSlab { bytes, .. } if bytes.len() == page_bytes => Ok(bytes),
        _ => Err("MoE 专家页格式或长度与清单不一致".into()),
    }
}

// Buffer a bounded number of compressed batches in host RAM. Queue upload
// and execution on the caller while the producer reads the next pages.
type ResidentPrefix<'a> = (&'a [(usize, usize)], std::sync::MutexGuard<'a, Slab>);
fn stream_batches(
    bank: &PagedQuantExperts,
    ctx: &Context,
    groups: &[(usize, usize)],
    page_bytes: usize,
    prefix: Option<ResidentPrefix<'_>>,
    decode: bool,
    mut submit: impl FnMut(&[(usize, usize)], &DeviceArray) -> Result<(), String>,
) -> Result<(), String> {
    let fetch = |chunk: &[(usize, usize)]| {
        let cold = parallel_map(chunk.len(), page_bytes, &|i| {
            if decode {
                bank.load_expert_hot(chunk[i].0)
            } else {
                bank.load_expert(chunk[i].0)
            }
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
        let slices = cold
            .iter()
            .map(|page| page_data(page, page_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        // Stage on the reader thread so the next host copy overlaps current work.
        // Drop the temporary page references as soon as staging is complete.
        ctx.upload_segments(&slices).map_err(gpu_error)
    };
    let per_batch = (MAX_TRANSFER / page_bytes).min(MAX_RECYCLED_SLABS);
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let worker = if !decode && (groups.len() > per_batch || prefix.is_some()) {
            let worker = std::thread::Builder::new()
                .name("nncoss-expert-read".into())
                .spawn_scoped(scope, move || {
                    for chunk in groups.chunks(per_batch) {
                        let result = fetch(chunk);
                        let failed = result.is_err();
                        if tx.send((chunk, result)).is_err() || failed {
                            break;
                        }
                    }
                })
                .map_err(|err| format!("专家预取线程启动失败：{err}"))?;
            // Dropping the receiver also releases a blocked producer on a device error.
            Some(worker)
        } else {
            None
        };
        // Run the resident prefix while the producer reads the first cold pages.
        if let Some((chunk, slab)) = prefix {
            submit(chunk, &slab.pages)?;
            drop(slab);
            ctx.flush().map_err(gpu_error)?;
        }
        let mut enqueue = |chunk: &[(usize, usize)], packed: DeviceArray| {
            record(
                bank,
                page_bytes,
                chunk.len(),
                chunk.len(),
                Traffic {
                    decode,
                    ..Traffic::default()
                },
            );
            submit(chunk, &packed)
        };
        if let Some(worker) = worker {
            for (chunk, batch) in rx {
                enqueue(chunk, batch?)?;
                ctx.flush().map_err(gpu_error)?;
            }
            worker
                .join()
                .map_err(|_| "专家预取线程意外退出".to_string())
        } else {
            for chunk in groups.chunks(per_batch) {
                enqueue(chunk, fetch(chunk)?)?;
            }
            Ok(())
        }
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Batch {
    rows: usize,
    tiles: usize,
}

// Each descriptor covers up to eight consecutive rows on one page. Stop as
// soon as a sparse run exceeds the tiled kernel's padding budget.
fn pack_tiles(pages: &[u32], descriptors: &mut [u32]) -> Option<usize> {
    let mut row = 0;
    for (n, tile) in descriptors.iter_mut().take(pages.len() / 4).enumerate() {
        let mut count = 1;
        while count < 8 && row + count < pages.len() && pages[row] == pages[row + count] {
            count += 1;
        }
        *tile = ((row as u32) << 8) | count as u32;
        row += count;
        if row == pages.len() {
            return Some(n + 1);
        }
    }
    None
}

// A batch never crosses a transfer boundary or the resident prefix. On
// dot-product devices, try four times as many rows only if they still fit
// within the original number of weight tiles. Sparse batches keep their cap.
fn append_tiles(
    plan: &mut Schedule,
    warm: usize,
    per_batch: usize,
    tasks_per_batch: usize,
    integer_dot: bool,
) -> Vec<Batch> {
    let slots = plan.order.len() / 4;
    plan.order.resize(5 * slots, 0);
    let (order, descriptors) = plan.order.split_at_mut(4 * slots);
    let pages = &order[3 * slots..];
    let mut batches = Vec::new();
    let mut first = 0;
    for groups in std::iter::once(&plan.groups[..warm]).chain(plan.groups[warm..].chunks(per_batch))
    {
        let end = first + groups.iter().map(|&(_, n)| n).sum::<usize>();
        while first < end {
            let mut rows = (end - first).min(if integer_dot {
                4 * tasks_per_batch
            } else {
                tasks_per_batch
            });
            let mut tiles = pack_tiles(&pages[first..first + rows], &mut descriptors[first..]);
            if tiles.is_none() && rows > tasks_per_batch {
                rows = tasks_per_batch;
                tiles = pack_tiles(&pages[first..first + rows], &mut descriptors[first..]);
            }
            batches.push(Batch {
                rows,
                tiles: tiles.unwrap_or(0),
            });
            first += rows;
        }
    }
    batches
}

struct Tasks<'a> {
    pages: &'a DeviceArray,
    order: &'a DeviceArray,
    layout: &'a Layout,
    slots: usize,
    first_group: usize,
    first_task: usize,
    count: usize,
    tiles: usize,
}

impl Tasks<'_> {
    fn project(
        &self,
        x: &ActivationBlocks,
        down: bool,
        output: &DeviceArray,
    ) -> Result<(), String> {
        let spec = self.layout.spec;
        let (rows, columns, block_words, offset) = if down {
            (
                spec.hidden,
                spec.intermediate,
                self.layout.down_words,
                spec.gate_bytes + spec.up_bytes,
            )
        } else {
            (
                2 * spec.intermediate,
                spec.hidden,
                self.layout.gate_words,
                0,
            )
        };
        let ctx = self.pages.context();
        let kernel = match (self.tiles > 0, ctx.gpu().integer_dot()) {
            (true, true) => MOE_GROUPED_K_BATCH_DOT,
            (true, false) => MOE_GROUPED_K_BATCH,
            (false, true) => MOE_GROUPED_K_DOT,
            (false, false) => MOE_GROUPED_K,
        };
        ctx.compute_into(
            kernel,
            &[self.pages, &x.codes, &x.sums, &x.scales, self.order, output],
            1 << 5,
            &[
                rows as u32,
                (columns / 256) as u32,
                block_words,
                (spec.page_bytes / 4) as u32,
                (offset / 4) as u32,
                self.first_task as u32,
                self.slots as u32,
                self.first_group as u32,
                u32::from(down),
            ],
            [
                (rows / 8) as u32,
                if self.tiles > 0 {
                    self.tiles
                } else {
                    self.count
                } as u32,
                1,
            ],
        )
        .map_err(gpu_error)
    }
}

pub(super) fn run(
    bank: &PagedQuantExperts,
    layout: Layout,
    projection: &ProjectionInput<'_>,
    plan: &mut Schedule,
    partition: Option<usize>,
) -> Result<(DeviceArray, DeviceArray), String> {
    let x = projection.values();
    let ctx = x.context();
    let spec = layout.spec;
    let (h, i) = (spec.hidden, spec.intermediate);
    let slots = plan.order.len() / 4;
    let decode = x.len() == h;
    let pages_per_batch = (MAX_TRANSFER / spec.page_bytes).min(MAX_RECYCLED_SLABS);
    let tasks_per_batch = (MAX_MACS / (2 * h * i)).clamp(1, MAX_TASKS);
    let selected = slots / (x.len() / h);
    let slab = if selected <= pages_per_batch {
        Slab::acquire(bank, ctx, spec.page_bytes, selected, partition)?
    } else {
        None
    };
    // Keep this layer locked through its final read dispatch. Concurrent
    // sessions then queue any slot replacement strictly after both projections.
    let mut resident = slab
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()))
        .filter(|s| s.slots.len() >= selected);
    // Keep the guard in resident for cache hits and every decode step.
    let mut save = if !decode
        && let Some(slab) = resident.as_ref()
        && let Some(slots) = slab.initial_slots(&plan.groups, bank.num_experts)
    {
        resident.take().map(|s| (s, slots))
    } else {
        None
    };
    let warm = match &mut resident {
        Some(slab) if decode => {
            slab.prepare(
                bank,
                spec.page_bytes,
                &plan.groups,
                &mut plan.order[3 * slots..],
            )?;
            plan.groups.len()
        }
        Some(slab) => slab.prefill(bank, spec.page_bytes, plan)?,
        None => 0,
    };
    let mut batches = if decode {
        Vec::new()
    } else {
        append_tiles(
            plan,
            warm,
            pages_per_batch,
            tasks_per_batch,
            ctx.gpu().integer_dot(),
        )
    }
    .into_iter();
    let groups = &plan.groups;
    let order = ctx.upload_u32(&plan.order);
    plan.order.truncate(slots * 4);
    let order = order.map_err(gpu_error)?;
    let input = projection.q8k(h).map_err(gpu_error)?;
    let output = ctx.workspace(slots * h).map_err(gpu_error)?;
    let mut first_group = 0;
    let mut first_task = 0;
    let mut submit = |chunk: &[(usize, usize)], pages: &DeviceArray| -> Result<(), String> {
        if let Some((slab, slots)) = &mut save {
            slab.save_batch(pages, chunk, slots, spec.page_bytes / 4)?;
        }
        let mut remaining = chunk.iter().map(|(_, rows)| rows).sum::<usize>();
        while remaining > 0 {
            let Batch { rows: count, tiles } = if decode {
                Batch {
                    rows: remaining.min(tasks_per_batch),
                    tiles: 0,
                }
            } else {
                batches
                    .next()
                    .filter(|b| b.rows <= remaining)
                    .ok_or("GPU 专家预填充分批越界")?
            };
            let tasks = Tasks {
                pages,
                order: &order,
                layout: &layout,
                slots,
                first_group,
                first_task,
                count,
                tiles,
            };
            let gu = ctx.workspace(count * 2 * i).map_err(gpu_error)?;
            tasks.project(input, false, &gu)?;
            let mid = ctx
                .compute(MOE_SWIGLU, &[&gu], count * i, &[i as u32], grid(i, count)?)
                .map_err(gpu_error)?;
            let act = ProjectionInput::new(&mid);
            tasks.project(act.q8k(i).map_err(gpu_error)?, true, &output)?;
            first_task += count;
            remaining -= count;
        }
        first_group += chunk.len();
        Ok(())
    };
    if warm == groups.len() {
        if let Some(slab) = resident {
            submit(groups, &slab.pages)?;
        }
    } else {
        stream_batches(
            bank,
            ctx,
            &groups[warm..],
            spec.page_bytes,
            resident
                .filter(|_| warm > 0)
                .map(|slab| (&groups[..warm], slab)),
            decode,
            submit,
        )?;
    }
    if first_task != slots {
        return Err("GPU 专家调度未覆盖全部输出行".into());
    }
    Ok((output, order))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_batches_respect_page_boundaries_and_retry_sparse_tails() {
        let mut ids = vec![0.; 9];
        ids.extend([1.; 4]);
        ids.extend([2., 3., 4., 5., 6.]);
        for dot in [false, true] {
            let mut plan = Schedule::from_ids(&ids, 7, 1).unwrap();
            let before = plan.order.clone();
            let batches = append_tiles(&mut plan, 1, 6, 4, dot);
            let expected = if dot {
                vec![(9, 2), (4, 1), (4, 0), (1, 0)]
            } else {
                vec![(4, 1), (4, 1), (1, 0), (4, 1), (4, 0), (1, 0)]
            };
            assert_eq!(&plan.order[..before.len()], before);
            let mut first = 0;
            assert_eq!(batches.len(), expected.len());
            for (batch, (rows, tiles)) in batches.into_iter().zip(expected) {
                assert_eq!(batch, Batch { rows, tiles });
                let mut covered = 0;
                for &desc in &plan.order[before.len() + first..][..tiles] {
                    assert_eq!((desc >> 8) as usize, covered);
                    let len = (desc & 255) as usize;
                    assert!((1..=8).contains(&len));
                    let start = first + covered;
                    assert!(ids[start..start + len].iter().all(|&id| id == ids[start]));
                    covered += len;
                }
                if tiles > 0 {
                    assert_eq!(covered, rows);
                }
                first += rows;
            }
            assert_eq!(first, ids.len());
        }
    }

    #[test]
    fn small_cache_keeps_complete_selections_without_rotation() {
        let pages = [(30, 1024), (10, 1024), (20, 2048)];
        let split =
            |bytes| pages.map(|(offset, _)| layer_budget(bytes, 8, offset, pages.into_iter()));
        assert_eq!(split(8191), [0, 0, 0]);
        assert_eq!(split(8192), [0, 8192, 0]);
        assert_eq!(split(24576), [0, 8192, 16384]);
        assert_eq!(split(32768), [8192, 8192, 16384]);
        assert_eq!(split(32768 + 3072), [9216, 9216, 17408]);
    }
}
