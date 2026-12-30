//! QSA Vulkan 路径。数值归约按维度和逻辑位置顺序执行，KV 与完整压缩块保留在显存。
//! 支持 f64 时由设备从常驻频率计算 RoPE，否则主机提供与标量路径相同的常量表。

use std::sync::Arc;

use nncoss_gpu::{
    QSA_EXTRACT, QSA_MEAN, QSA_RANK, QSA_ROPE, QSA_SCORES, QSA_SELECT, QSA_SOFTMAX, QSA_VALUE,
};

use super::{PartialRope, QsaAttention, QsaCache, QsaConfig};
use crate::device::{Array, Context, DeviceArray, gpu_error};

// 每个位置保存一行索引分数和每个查询头的注意力分数。限制批内临时空间，
// 即使调用方一次交给 QSA 很长的提示，也只分配一小段的中间结果。
const TILE: usize = 256;
const LANES: usize = 128;

impl QsaAttention {
    /// 预先上传注意力与索引器的投影，KV 缓存仍按实际输入增长。
    pub fn preload_gpu(&self, ctx: &Arc<Context>) -> Result<(), String> {
        self.q_proj.preload_gpu(ctx)?;
        self.k_proj.preload_gpu(ctx)?;
        self.v_proj.preload_gpu(ctx)?;
        self.indexer.index_qk_proj.preload_gpu(ctx)?;
        self.o_proj.preload_gpu(ctx)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Cache {
    k: DeviceArray,
    v: DeviceArray,
    compressed: DeviceArray,
    // 仅前 (len % ratio) 行有效。其余部分从不读回，也不参与归约。
    tail: DeviceArray,
}

impl Cache {
    fn prepare(ctx: &Context, cache: &QsaCache, end: usize) -> Result<Self, String> {
        let width = cache.num_kv_heads * cache.head_dim;
        let ratio = cache.compress_ratio;
        let d = cache.index_head_dim;
        if let Some(state) = &cache.gpu {
            if state.k.context().id() != ctx.id() {
                return Err("QSA 跨 GPU 使用同一缓存前请先重置会话".into());
            }
            // 克隆会话共享只读前缀。第一次在分叉上追加时复制有效区域，
            // 不能因为旧缓存还有剩余空间而覆盖另一个会话未来要写入的位置。
            if Arc::strong_count(state) == 1 && end <= state.k.len() / width {
                let mut next = state.as_ref().clone();
                let offset = cache.len % ratio;
                // 本次若要覆盖未满块的开头，先分离尾段，以便出错时保留原前缀。
                if offset != 0 && end - cache.len > ratio - offset {
                    next.tail = ctx.workspace(state.tail.len()).map_err(gpu_error)?;
                    ctx.copy_range(&state.tail, 0, &next.tail, 0, offset * d)
                        .map_err(gpu_error)?;
                }
                return Ok(next);
            }
        }
        let cap = end
            .max(64)
            .checked_next_power_of_two()
            .ok_or("QSA 缓存容量溢出")?;
        let kv_len = elements(cap, width)?;
        let index_len = elements((cap / ratio).max(1), d)?;
        // 容量不等于有效长度。下面只迁移有效前缀，forward 先写新行再做因果
        // 注意力，index 只让 rank 读取完整压缩块，restore_host 也按长度截断。
        let k = ctx.workspace(kv_len).map_err(gpu_error)?;
        let v = ctx.workspace(kv_len).map_err(gpu_error)?;
        let compressed = ctx.workspace(index_len).map_err(gpu_error)?;
        let tail = ctx
            .workspace(elements(cap.min(ratio), d)?)
            .map_err(gpu_error)?;
        if let Some(old) = &cache.gpu {
            for (src, dst, n) in [
                (&old.k, &k, cache.len * width),
                (&old.v, &v, cache.len * width),
                (&old.compressed, &compressed, cache.len / ratio * d),
                (&old.tail, &tail, cache.len % ratio * d),
            ] {
                if n != 0 {
                    ctx.copy_range(src, 0, dst, 0, n).map_err(gpu_error)?;
                }
            }
        } else if !cache.is_empty() {
            // 只有调用方显式从主机切到 GPU 时才需要迁移历史状态。
            for (data, target, expected) in [
                (&cache.k, &k, cache.len * width),
                (&cache.v, &v, cache.len * width),
                (&cache.compressed_k, &compressed, cache.len / ratio * d),
                (&cache.raw_tail_k, &tail, cache.len % ratio * d),
            ] {
                if data.len() != expected {
                    return Err("QSA 主机前缀长度与缓存不符".into());
                }
                if !data.is_empty() {
                    ctx.upload_segments_into(target, &[(0, nncoss_gpu::bytes_of(data))])
                        .map_err(gpu_error)?;
                }
            }
        }
        Ok(Self {
            k,
            v,
            compressed,
            tail,
        })
    }
}

impl QsaCache {
    pub(super) fn restore_host(&mut self) -> Result<(), String> {
        let Some(old) = &self.gpu else { return Ok(()) };
        let n = self.len * self.num_kv_heads * self.head_dim;
        let k = old.k.truncate(n);
        let v = old.v.truncate(n);
        let groups = self.len / self.compress_ratio;
        let index = old.compressed.truncate(groups * self.index_head_dim);
        let tail = old
            .tail
            .truncate(self.len % self.compress_ratio * self.index_head_dim);
        let mut data = k
            .context()
            .download_many(&[&k, &v, &index, &tail])
            .map_err(gpu_error)?
            .into_iter();
        self.k = data.next().ok_or("QSA 缺少 K")?;
        self.v = data.next().ok_or("QSA 缺少 V")?;
        self.compressed_k = data.next().ok_or("QSA 缺少压缩块")?;
        self.raw_tail_k = data.next().ok_or("QSA 缺少尾段")?;
        self.tail_start_pos = groups * self.compress_ratio;
        self.gpu = None;
        Ok(())
    }
}

fn elements(rows: usize, width: usize) -> Result<usize, String> {
    rows.checked_mul(width)
        .filter(|n| *n <= u32::MAX as usize / size_of::<f32>())
        .ok_or_else(|| "QSA 单缓冲区容量超出 GPU 索引范围".into())
}

fn grid(width: usize, rows: usize, batch: usize) -> Result<[u32; 3], String> {
    let dims = [width.div_ceil(LANES), rows, batch];
    if dims.iter().any(|&n| n == 0 || n > 65_535) {
        return Err(format!("QSA GPU 工作组超出范围 {dims:?}"));
    }
    Ok(dims.map(|n| n as u32))
}

struct Batch<'a> {
    ctx: &'a Context,
    cfg: QsaConfig,
    start: usize,
    len: usize,
    single_input: bool,
    angles: DeviceArray,
    rotary: usize,
}

impl Batch<'_> {
    fn extract(
        &self,
        src: &DeviceArray,
        width: usize,
        heads: usize,
        stride: usize,
        offset: usize,
    ) -> Result<DeviceArray, String> {
        if self.len == 1 && heads == 1 && offset == 0 {
            return Ok(src.truncate(width));
        }
        self.ctx
            .compute(
                QSA_EXTRACT,
                &[src],
                elements(self.len * heads, width)?,
                &[width as u32, heads as u32, stride as u32, offset as u32],
                grid(width, heads, self.len)?,
            )
            .map_err(gpu_error)
    }

    fn rotate(
        &self,
        input: &DeviceArray,
        d: usize,
        heads: usize,
        step: usize,
        offset: usize,
    ) -> Result<DeviceArray, String> {
        self.ctx
            .compute(
                QSA_ROPE,
                &[input, &self.angles],
                input.len(),
                &[
                    d as u32,
                    heads as u32,
                    self.rotary as u32,
                    step as u32,
                    offset as u32,
                ],
                grid(d, heads, input.len() / d / heads)?,
            )
            .map_err(gpu_error)
    }

    /// 保留未满块的原始 key，只有成为完整块才做均值、RMSNorm 和局部旋转。
    fn index(
        &self,
        layer: &QsaAttention,
        cache: &mut Cache,
        projected: &DeviceArray,
        stride: usize,
    ) -> Result<Option<DeviceArray>, String> {
        let cfg = self.cfg;
        let ratio = cfg.indexer_compress_ratio;
        let width = cfg.indexer_head_dim;
        let heads = cfg.indexer_n_heads;
        let offset = self.start % ratio;
        let first = self.start / ratio;
        let groups = (self.start + self.len) / ratio;
        let complete = groups - first;
        let raw = if self.len == 1 {
            // 单行的 key 在投影末尾，直接追加，不构造 extract + concat 中间数组。
            self.ctx
                .copy_range(projected, heads * width, &cache.tail, offset * width, width)
                .map_err(gpu_error)?;
            cache.tail.truncate((offset + 1) * width)
        } else {
            let rows = self.extract(projected, width, 1, (heads + 1) * width, heads * width)?;
            if complete == 0 {
                self.ctx
                    .copy_range(&rows, 0, &cache.tail, offset * width, rows.len())
                    .map_err(gpu_error)?;
                cache.tail.truncate((offset + self.len) * width)
            } else {
                let rows = if offset == 0 {
                    rows
                } else {
                    let prefix = cache.tail.truncate(offset * width);
                    self.ctx.concat(&[&prefix, &rows]).map_err(gpu_error)?
                };
                let used = complete * ratio * width;
                if rows.len() > used {
                    self.ctx
                        .copy_range(&rows, used, &cache.tail, 0, rows.len() - used)
                        .map_err(gpu_error)?;
                }
                rows
            }
        };
        if complete > 0 {
            let means = self
                .ctx
                .compute(
                    QSA_MEAN,
                    &[&raw],
                    elements(complete, width)?,
                    &[width as u32, ratio as u32, (1.0 / ratio as f32).to_bits()],
                    grid(width, complete, 1)?,
                )
                .map_err(gpu_error)?;
            let norm = layer.indexer.k_layernorm.gpu(&means)?;
            let keys = self.rotate(&norm, width, 1, ratio, 0)?;
            self.ctx
                .copy_range(&keys, 0, &cache.compressed, first * width, keys.len())
                .map_err(gpu_error)?;
        }

        let budget = cfg.indexer_budget / ratio;
        if groups <= budget {
            return Ok(None);
        }
        let queries = self.extract(projected, heads * width, 1, (heads + 1) * width, 0)?;
        let norm = layer.indexer.q_layernorm.gpu(&queries)?;
        let q = self.rotate(&norm, width, heads, 1, offset)?;
        let scores = self
            .ctx
            .compute(
                QSA_RANK,
                &[&q, &cache.compressed],
                elements(self.len, groups)?,
                &[
                    self.start as u32,
                    ratio as u32,
                    budget as u32,
                    heads as u32,
                    width as u32,
                    groups as u32,
                    (1.0 / (width as f32).sqrt()).to_bits(),
                ],
                grid(groups, self.len, 1)?,
            )
            .map_err(gpu_error)?;
        let selected = self
            .ctx
            .compute(
                QSA_SELECT,
                &[&scores],
                elements(self.len, stride)?,
                &[
                    self.start as u32,
                    ratio as u32,
                    budget as u32,
                    groups as u32,
                    stride as u32,
                ],
                [self.len as u32, 1, 1],
            )
            .map_err(gpu_error)?;
        Ok(Some(selected))
    }

    fn forward(
        &self,
        layer: &QsaAttention,
        input: &DeviceArray,
        cache: &mut Cache,
    ) -> Result<DeviceArray, String> {
        let cfg = self.cfg;
        let heads = cfg.num_heads;
        let kv = cfg.num_kv_heads;
        let d = cfg.head_dim;
        let ratio = cfg.indexer_compress_ratio;
        let stride = (self.start + self.len).min(cfg.indexer_budget + ratio - 1);
        let offset = self.start % ratio;
        let projection = nncoss_gpu::nn::ProjectionInput::new(input);
        let qg = layer.q_proj.gpu_projection(&projection)?;
        let k = layer.k_proj.gpu_projection(&projection)?;
        let v = layer.v_proj.gpu_projection(&projection)?;
        // CPU 是否走单行融合取决于完整输入长度。分块预填充的最后一块
        // 即便恰好只有一行，也要沿用批量 GEMM 的归约顺序。
        let idx = if self.single_input {
            layer.indexer.index_qk_proj.gpu_mixed(
                &projection,
                &[
                    &layer.q_proj,
                    &layer.k_proj,
                    &layer.v_proj,
                    &layer.indexer.index_qk_proj,
                ],
            )?
        } else {
            layer.indexer.index_qk_proj.gpu_projection(&projection)?
        };
        let q = self.extract(&qg, d, heads, 2 * d, 0)?;
        let q = self.rotate(&layer.q_norm.gpu(&q)?, d, heads, 1, offset)?;
        let k = self.rotate(&layer.k_norm.gpu(&k)?, d, kv, 1, offset)?;
        let dst = self.start * kv * d;
        self.ctx
            .copy_range(&k, 0, &cache.k, dst, k.len())
            .map_err(gpu_error)?;
        self.ctx
            .copy_range(&v, 0, &cache.v, dst, v.len())
            .map_err(gpu_error)?;

        let selected = self.index(layer, cache, &idx, stride)?;
        // 未超出预算时按自然顺序读取 KV，索引绑定为未使用的占位数组。
        let positions = selected.as_ref().unwrap_or(&idx);
        let params = [
            self.start as u32,
            ratio as u32,
            cfg.indexer_budget as u32,
            stride as u32,
            heads as u32,
            kv as u32,
            d as u32,
            u32::from(selected.is_some()),
            (1.0 / (d as f32).sqrt()).to_bits(),
        ];
        let score_len = elements(self.len * heads, stride)?;
        let scores = self
            .ctx
            .compute(
                QSA_SCORES,
                &[&q, &cache.k, positions],
                score_len,
                &params,
                grid(stride, heads, self.len)?,
            )
            .map_err(gpu_error)?;
        let weights = self
            .ctx
            .compute(
                QSA_SOFTMAX,
                &[&scores],
                score_len,
                &params,
                grid(1, heads, self.len)?,
            )
            .map_err(gpu_error)?;
        let output = self
            .ctx
            .compute(
                QSA_VALUE,
                &[&weights, &cache.v, positions, &qg],
                q.len(),
                &params,
                grid(d, heads, self.len)?,
            )
            .map_err(gpu_error)?;
        layer.o_proj.gpu(&output)
    }
}

pub(super) fn run(
    layer: &QsaAttention,
    ctx: &Context,
    input: &DeviceArray,
    rope: &PartialRope,
    cache: &mut QsaCache,
) -> Result<Array, String> {
    let cfg = layer.config;
    let width = cfg.hidden_size;
    let len = input.len() / width;
    let end = cache.len.checked_add(len).ok_or("QSA 位置溢出")?;
    let ratio = cfg.indexer_compress_ratio;
    let rotary = rope.rotary_dim();
    if input.context().id() != ctx.id() {
        return Err("QSA 输入与目标 GPU 上下文不一致".into());
    }
    if rotary > cfg.head_dim.min(cfg.indexer_head_dim)
        || cfg.head_dim.max(cfg.indexer_head_dim) > nncoss_gpu::nn::MAX_ROW
        || end > u32::MAX as usize
        || cfg.indexer_budget == 0
        || cfg.indexer_budget.saturating_add(ratio) > u32::MAX as usize
        || cfg.indexer_n_heads != layer.indexer.n_heads
        || cfg.indexer_head_dim != layer.indexer.head_dim
        || cfg.indexer_budget != layer.indexer.token_budget
        || ratio != layer.indexer.compress_ratio
    {
        return Err("QSA 的头维度、索引参数或位置超出 GPU 支持范围".into());
    }
    let mut state = Cache::prepare(ctx, cache, end)?;
    let mut outputs = Vec::with_capacity(len.div_ceil(TILE));
    for i in (0..len).step_by(TILE) {
        let start = cache.len + i;
        let count = (len - i).min(TILE);
        let first = start - start % ratio;
        let positions = start + count - first;
        let words = elements(positions, rotary)?;
        let angles = if ctx.gpu().float64() {
            let freq = rope.inv_freq_gpu.get(input.context(), || {
                std::borrow::Cow::Owned(
                    rope.inv_freq
                        .iter()
                        .flat_map(|v| {
                            let bits = v.to_bits();
                            [
                                f32::from_bits(bits as u32),
                                f32::from_bits((bits >> 32) as u32),
                            ]
                        })
                        .collect(),
                )
            })?;
            ctx.compute(
                nncoss_gpu::QSA_ANGLES,
                &[&freq],
                words,
                &[first as u32, (rotary / 2) as u32, positions as u32],
                [(words / 2).div_ceil(64) as u32, 1, 1],
            )
            .map_err(gpu_error)?
        } else {
            let mut table = Vec::with_capacity(words);
            for pos in first..start + count {
                let (cos, sin) = rope.cos_sin(pos);
                table.extend(cos);
                table.extend(sin);
            }
            ctx.upload(&table).map_err(gpu_error)?
        };
        let batch = Batch {
            ctx,
            cfg,
            start,
            len: count,
            single_input: len == 1,
            angles,
            rotary,
        };
        let chunk = if i == 0 {
            input.truncate(count * width)
        } else {
            ctx.slice(input, i * width, count * width)
                .map_err(gpu_error)?
        };
        outputs.push(batch.forward(layer, &chunk, &mut state)?);
    }
    let result = if outputs.len() == 1 {
        outputs.pop().expect("单个 QSA 分块")
    } else {
        ctx.concat(&outputs.iter().collect::<Vec<_>>())
            .map_err(gpu_error)?
    };
    if cache.gpu.is_none() {
        cache.k = Vec::new();
        cache.v = Vec::new();
        cache.compressed_k = Vec::new();
        cache.raw_tail_k = Vec::new();
    }
    cache.gpu = Some(Arc::new(state));
    cache.len = end;
    Ok(Array::Gpu(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;

    #[test]
    fn qsa_gpu_select_merges_tiles_and_breaks_ties_by_group() {
        let device = match Device::gpu() {
            Ok(device) => device,
            Err(err) => {
                assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{err}");
                return;
            }
        };
        let ctx = device.gpu_context().unwrap();
        let groups = 1291u32;
        let scores: Vec<_> = (0..groups).map(|i| ((i * 31) % 17) as f32).collect();
        let mut ids: Vec<_> = (0..groups).collect();
        ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        let input = ctx.upload(&scores).unwrap();
        for k in [512u32, 513] {
            let count = groups * 4 + 3;
            let stride = k * 4 + 3;
            let result = ctx
                .compute(
                    QSA_SELECT,
                    &[&input],
                    stride as usize,
                    &[count - 1, 4, k, groups, stride],
                    [1, 1, 1],
                )
                .unwrap()
                .download()
                .unwrap();
            let expected: Vec<_> = ids
                .iter()
                .take(k as usize)
                .flat_map(|id| id * 4..id * 4 + 4)
                .chain(groups * 4..count)
                .collect();
            assert_eq!(
                result.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected
            );
        }
    }
}
