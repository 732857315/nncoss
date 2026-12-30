//! 只读取当前请求命中的压缩行，统一上传后由 GPU 解量化和缩放。
use std::sync::{Arc, Mutex};

use nncoss_core::pool::parallel_map;

use super::{GgmlType, Package, QuantEncoding, lock};
use crate::device::{Context, DeviceArray, gpu_error};

// 小行直接映射缓存。包内物理偏移和长度完全相同时才可复用，最多缓存 8 MiB 原始数据。
const CACHE_SIZE: usize = 1 << 14;
const CACHE_MAX_BYTES: usize = 512;
type CacheLine = Option<(u64, Arc<[u8]>)>;

#[derive(Default)]
pub(super) struct CompressedCache(Mutex<Vec<CacheLine>>);

impl Package {
    fn compressed_row(&self, offset: u64, len: usize) -> Result<Arc<[u8]>, String> {
        if len > CACHE_MAX_BYTES {
            return self.storage.read_vec(offset, len).map(Arc::from);
        }
        let hash = offset.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let slot = (hash >> (64 - CACHE_SIZE.ilog2())) as usize;
        {
            let cache = lock(&self.row_cache.0);
            if let Some(Some((addr, data))) = cache.get(slot)
                && *addr == offset
                && data.len() == len
            {
                return Ok(Arc::clone(data));
            }
        }
        let data: Arc<[u8]> = self.storage.read_vec(offset, len)?.into();
        let mut cache = lock(&self.row_cache.0);
        if cache.is_empty() {
            cache.resize_with(CACHE_SIZE, || None);
        }
        cache[slot] = Some((offset, Arc::clone(&data)));
        Ok(data)
    }

    /// 从模型包按行读取原始 GGML 块，返回同一显卡上按请求顺序排列的 f32 行。
    /// 不支持的编码返回错误，防止无意间转成主机解量化。
    pub fn read_quant_rows_gpu(
        &self,
        key: &str,
        name: &str,
        rows: &[usize],
        scale: f32,
        context: &Arc<Context>,
    ) -> Result<DeviceArray, String> {
        let entry = self
            .quant_tensor(key, name)
            .ok_or_else(|| format!("{} 的 {key} 中缺少量化张量 {name}", self.path().display()))?;
        let QuantEncoding::Ggml(
            ty @ (GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q5_0
            | GgmlType::Q4_0
            | GgmlType::Q8_0
            | GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16),
        ) = entry.encoding
        else {
            return Err(format!(
                "{name} 的 GPU 行解量化不支持 {}",
                entry.encoding.name()
            ));
        };
        if rows.is_empty() {
            return context.upload(&[]).map_err(gpu_error);
        }
        let row_bytes = ty
            .row_bytes(entry.cols)
            .filter(|&n| n > 0)
            .ok_or("GPU 量化行宽无效")?;
        let count = rows
            .len()
            .checked_mul(entry.cols)
            .filter(|&n| n <= u32::MAX as usize / 4)
            .ok_or("GPU 行解量化输出过大，请分块读取")?;
        let bytes = rows
            .len()
            .checked_mul(row_bytes)
            .and_then(|n| n.checked_next_multiple_of(4))
            .ok_or("GPU 行解量化输入长度溢出")?;
        if let Some(&row) = rows.iter().find(|&&i| i >= entry.rows) {
            return Err(format!("{name} 行号 {row} 越界（共 {} 行）", entry.rows));
        }
        let read = |i: usize| {
            let offset = (rows[i] as u64)
                .checked_mul(row_bytes as u64)
                .and_then(|n| n.checked_add(entry.offset()))
                .ok_or("GPU 量化行偏移溢出")?;
            self.compressed_row(offset, row_bytes)
        };
        let mut packed = Vec::with_capacity(bytes);
        if rows.len() < 4 {
            for i in 0..rows.len() {
                packed.extend_from_slice(&read(i)?);
            }
        } else {
            for data in parallel_map(rows.len(), 32_768, &read) {
                packed.extend_from_slice(&data?);
            }
        }
        packed.resize(bytes, 0);
        let raw = context
            .upload_u32(&nncoss_gpu::words(&packed))
            .map_err(gpu_error)?;
        let gx = count.div_ceil(64).min(65535);
        let stride = gx * 64;
        context
            .compute(
                nncoss_gpu::DEQUANT_ROWS,
                &[&raw],
                count,
                &[ty as u32, count as u32, scale.to_bits(), stride as u32],
                [gx as u32, count.div_ceil(stride) as u32, 1],
            )
            .map_err(gpu_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Device;
    use crate::package::{Group, QuantTensorEntry, Span};
    use crate::storage::MemoryStorage;

    #[test]
    fn quantized_rows_gpu_preserve_order_padding_and_scale() {
        let Ok(gpu) = Device::gpu() else {
            return;
        };
        let context = gpu.gpu_context().unwrap();
        for ty in [
            GgmlType::Q5_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
        ] {
            let width = ty.block_size();
            let bytes = ty.row_bytes(width).unwrap();
            let mut raw: Vec<u8> = (0..bytes * 4).map(|i| (37 * i + 53) as u8).collect();
            for (row, block) in raw.chunks_exact_mut(bytes).enumerate() {
                let d = [0x0001u16, 0x3c00, 0xb410, 0x2488][row];
                block[..2].copy_from_slice(&d.to_le_bytes());
                if matches!(ty, GgmlType::Q4K | GgmlType::Q5K) {
                    block[2..4].copy_from_slice(&0x2080u16.to_le_bytes());
                }
            }
            let mut group = Group::default();
            group.quant_tensors.insert(
                "rows".into(),
                QuantTensorEntry {
                    encoding: QuantEncoding::Ggml(ty),
                    rows: 4,
                    cols: width,
                    span: Span {
                        offset: 0,
                        length: raw.len() as u64,
                    },
                },
            );
            let package = Package {
                storage: Arc::new(MemoryStorage::new("rows", raw)),
                row_cache: CompressedCache::default(),
                kind: "test".into(),
                format_label: None,
                files: Default::default(),
                groups: [("test".into(), group)].into_iter().collect(),
            };
            for rows in [&[2, 0, 3, 1, 0][..], &[3][..]] {
                let actual = package
                    .read_quant_rows_gpu("test", "rows", rows, 0.125, context)
                    .unwrap()
                    .download()
                    .unwrap();
                let mut host = vec![0.0; width];
                for (&row, output) in rows.iter().zip(actual.chunks_exact(width)) {
                    package
                        .read_quant_row_f32("test", "rows", row, &mut host)
                        .unwrap();
                    for (i, (&a, &b)) in output.iter().zip(&host).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            (b * 0.125).to_bits(),
                            "{ty:?} row={row} col={i}"
                        );
                    }
                }
            }
            assert!(
                package
                    .read_quant_rows_gpu("test", "rows", &[4], 1.0, context)
                    .is_err()
            );
        }
    }
}
