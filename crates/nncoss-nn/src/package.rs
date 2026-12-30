//! nncoss 模型包（`.nncoss`）：nncoss 所有模型的文件格式。一个文件装下一个模型的全部内容：
//! 配置与分词器等文件，原样（bf16／f16／f32）保存的张量，以及预先转换好的解码器（每个是一段
//! `.nncossllm` 编码，f32、INT8 或 Q4，加载时直接读入，不再转换与量化）。格式见 docs/format.md。
//!
//! 包由 [`pack`] 生成：按模型自己的加载代码从 Hugging Face 目录加载一次，记录读过的文件与
//! 张量；解码器写出的 `.nncossllm` 存进包里，只有解码器读过的张量不再另存。哪些内容进包由
//! 加载代码决定，不需要为每个模型另写转换程序。加载时经 [`Source`] 读，与目录用同一份代码。
//! 已有的单独 `.nncossllm` 文件由 [`assemble`] 原样装进包里。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use nncoss_core::dense::{Config, HEADER_BYTES, read_header};
use nncoss_core::gguf::{GgmlType, GgufMatrix, dequantize_row};
use nncoss_core::q4::{GROUP_SIZE as Q4_GROUP_SIZE, Q4Matrix, matrix_bytes as q4_matrix_bytes};
use nncoss_core::q8::{Q8Matrix, blocks as q8_blocks, matrix_bytes as q8_matrix_bytes};
use nncoss_core::{Weight, WritePrecision};
use serde_json::{Value, json};

use crate::safetensors::{Dtype, TensorInfo};
use crate::source::{Source, check_name};
use crate::storage::{FileStorage, Storage};
use crate::weights::Weights;

#[cfg(nncoss_gpu)]
#[path = "package_gpu.rs"]
mod gpu;

pub const MAGIC: &[u8; 8] = b"NNCSPKG\0";
pub const VERSION: u32 = 1;
/// 文件扩展名。
pub const EXTENSION: &str = "nncoss";
const FORMAT: &str = "nncoss-package";
/// 数据区与其中每一项的对齐。
const ALIGN: u64 = 64;
/// 稀疏专家按需分页区的页对齐（与主流 SSD / OS 4 KiB 页一致）。
pub const EXPERT_PAGE_ALIGN: u64 = 4096;
/// 清单长度的上限，防止损坏的文件申请过大内存。
const MAX_MANIFEST: u64 = 64 << 20;
/// 写模型包时的缓冲大小。
const CHUNK: usize = 8 << 20;

fn align(offset: u64) -> u64 {
    offset.div_ceil(ALIGN) * ALIGN
}

fn align_to(offset: u64, boundary: u64) -> u64 {
    offset.div_ceil(boundary) * boundary
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

pub fn precision_name(precision: WritePrecision) -> &'static str {
    match precision {
        WritePrecision::F32 => "f32",
        WritePrecision::Int8 => "int8",
        WritePrecision::Q4 => "q4",
    }
}

/// 由名字（q4、int8、f32）得到精度。
pub fn precision_from(name: &str) -> Option<WritePrecision> {
    match name {
        "f32" => Some(WritePrecision::F32),
        "int8" => Some(WritePrecision::Int8),
        "q4" => Some(WritePrecision::Q4),
        _ => None,
    }
}

/// 命令行参数中的精度（q4、int8、f32），名字不对时报错。
pub fn parse_precision(name: &str) -> Result<WritePrecision, String> {
    precision_from(name).ok_or_else(|| format!("精度只能是 q4、int8 或 f32，不是“{name}”"))
}

/// 解码器的格式名（清单中的 `precision`）：q4、int8 或 f32，取自 `.nncossllm` 的头部。
pub fn decoder_format(config: &Config) -> &'static str {
    if config.quantized {
        "q4"
    } else if config.int8 {
        "int8"
    } else {
        "f32"
    }
}

const DECODER_FORMATS: [&str; 3] = ["f32", "int8", "q4"];

/// `.nncoss` 模型包中预量化张量与连续专家页的统一编码。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantEncoding {
    /// 原生 `nncoss_core::Q4Matrix`（每 32 列一组，支持 AVX2 / WASM SIMD128 / Vulkan GPU）。
    Q4,
    /// 原生 `nncoss_core::Q8Matrix`（块长 32，支持 AVX2 / WASM SIMD128 / Vulkan GPU）。
    Q8_32,
    /// 原生 `nncoss_core::Q8Matrix`（块长 64，支持 AVX2 / WASM SIMD128 / Vulkan GPU）。
    Q8_64,
    /// 原样保留的 GGML 分块编码（含 `f32`/`f16`/`bf16`/`q8_0`/`q4_k`/`q5_k`/`q6_k`/`iq4_nl` 等）。
    Ggml(GgmlType),
}

impl QuantEncoding {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q8_32 => "q8_32",
            Self::Q8_64 => "q8_64",
            Self::Ggml(ty) => ty.lower_name(),
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "q4" => Some(Self::Q4),
            "q8_32" => Some(Self::Q8_32),
            "q8_64" => Some(Self::Q8_64),
            other => GgmlType::from_str_name(other).map(Self::Ggml),
        }
    }

    pub fn byte_len(self, rows: usize, cols: usize) -> Option<usize> {
        match self {
            Self::Q4 => q4_matrix_bytes(rows, cols),
            Self::Q8_32 => q8_matrix_bytes(rows, cols, 32),
            Self::Q8_64 => q8_matrix_bytes(rows, cols, 64),
            Self::Ggml(ty) => ty.row_bytes(cols)?.checked_mul(rows),
        }
    }

    pub fn into_weight(self, rows: usize, cols: usize, bytes: Vec<u8>) -> Result<Weight, String> {
        match self {
            Self::Q4 => Q4Matrix::new(rows, cols, bytes)
                .map(Weight::Q4)
                .map_err(|e| e.to_string()),
            Self::Q8_32 => Q8Matrix::new(rows, cols, 32, bytes)
                .map(Weight::Q8)
                .map_err(|e| e.to_string()),
            Self::Q8_64 => Q8Matrix::new(rows, cols, 64, bytes)
                .map(Weight::Q8)
                .map_err(|e| e.to_string()),
            Self::Ggml(ty) => GgufMatrix::new(ty, rows, cols, bytes)
                .map_err(|e| e.to_string())?
                .into_optimal_weight(),
        }
    }

    /// 零全张量内存按行读取并反量化单行 `f32`（用于词表与 20B 级 PLE 磁盘按需查表）。
    pub fn read_row_f32(
        self,
        storage: &dyn Storage,
        base_offset: u64,
        rows: usize,
        cols: usize,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        if row >= rows {
            return Err(format!("张量行号 {row} 越界（共 {rows} 行）"));
        }
        if dst.len() != cols {
            return Err(format!("目标行宽 {} 与张量列宽 {cols} 不符", dst.len()));
        }
        match self {
            Self::Ggml(ty) => {
                let rb = ty
                    .row_bytes(cols)
                    .ok_or_else(|| format!("列宽 {cols} 无法整除 {} 块长", ty.name()))?;
                let off = base_offset
                    .checked_add((row as u64).saturating_mul(rb as u64))
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let mut buf = vec![0u8; rb];
                storage.read_at(off, &mut buf)?;
                dequantize_row(ty, &buf, dst);
                Ok(())
            }
            Self::Q8_32 | Self::Q8_64 => {
                let block = if matches!(self, Self::Q8_32) { 32 } else { 64 };
                let n_blocks = q8_blocks(cols, block);
                let width = n_blocks * block;
                let row_u64 = row as u64;
                let rows_u64 = rows as u64;
                let scales_row_bytes = (n_blocks as u64)
                    .checked_mul(4)
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let scales_base = base_offset
                    .checked_add(
                        row_u64
                            .checked_mul(scales_row_bytes)
                            .ok_or_else(|| "张量行偏移溢出".to_string())?,
                    )
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let codes_base = base_offset
                    .checked_add(
                        rows_u64
                            .checked_mul(scales_row_bytes)
                            .and_then(|s| s.checked_add(row_u64.checked_mul(width as u64)?))
                            .ok_or_else(|| "张量行偏移溢出".to_string())?,
                    )
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let mut scales_raw = vec![0u8; n_blocks * 4];
                let mut codes_raw = vec![0u8; width];
                storage.read_at(scales_base, &mut scales_raw)?;
                storage.read_at(codes_base, &mut codes_raw)?;
                for (c, out) in dst.iter_mut().enumerate() {
                    let b = c / block;
                    let s = f32::from_le_bytes([
                        scales_raw[b * 4],
                        scales_raw[b * 4 + 1],
                        scales_raw[b * 4 + 2],
                        scales_raw[b * 4 + 3],
                    ]);
                    *out = s * f32::from(codes_raw[c] as i8);
                }
                Ok(())
            }
            Self::Q4 => {
                let groups = cols.div_ceil(Q4_GROUP_SIZE);
                let nibble_row = groups * (Q4_GROUP_SIZE / 2);
                let row_u64 = row as u64;
                let rows_u64 = rows as u64;
                let groups_u64 = groups as u64;
                let scale_off = base_offset
                    .checked_add(
                        row_u64
                            .checked_mul(4)
                            .ok_or_else(|| "张量行偏移溢出".to_string())?,
                    )
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let codes_off = base_offset
                    .checked_add(
                        rows_u64
                            .checked_mul(4)
                            .and_then(|s| s.checked_add(row_u64.checked_mul(groups_u64)?))
                            .ok_or_else(|| "张量行偏移溢出".to_string())?,
                    )
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let nibbles_off = base_offset
                    .checked_add(
                        rows_u64
                            .checked_mul(4u64.saturating_add(groups_u64))
                            .and_then(|s| s.checked_add(row_u64.checked_mul(nibble_row as u64)?))
                            .ok_or_else(|| "张量行偏移溢出".to_string())?,
                    )
                    .ok_or_else(|| "张量行偏移溢出".to_string())?;
                let mut scale_raw = [0u8; 4];
                storage.read_at(scale_off, &mut scale_raw)?;
                let scale = f32::from_le_bytes(scale_raw);
                let mut codes = vec![0u8; groups];
                storage.read_at(codes_off, &mut codes)?;
                let mut nibbles = vec![0u8; nibble_row];
                storage.read_at(nibbles_off, &mut nibbles)?;
                for (index, value) in dst.iter_mut().enumerate() {
                    let step = scale * f32::from(codes[index / Q4_GROUP_SIZE] as i8);
                    let byte = nibbles[index / 2];
                    let nibble = if index % 2 == 0 {
                        byte & 0x0f
                    } else {
                        byte >> 4
                    };
                    *value = step * f32::from(i16::from(nibble) - 8);
                }
                Ok(())
            }
        }
    }
}

/// 预量化张量条目（用于 `.nncoss` 模块化／MoE 主干、词表与 PLE 表）。
#[derive(Clone, Debug)]
pub struct QuantTensorEntry {
    pub encoding: QuantEncoding,
    pub rows: usize,
    pub cols: usize,
    span: Span,
}

impl QuantTensorEntry {
    pub fn offset(&self) -> u64 {
        self.span.offset
    }

    pub fn length(&self) -> u64 {
        self.span.length
    }
}

/// 连续对齐的 MoE 专家页元数据：每个专家的 `gate` / `up` / `down` 紧邻存放于单个 `page_bytes` 页内，
/// 运行时只需 1 次无 `bzero` `pread` 即可加载整个冷专家。
#[derive(Clone, Copy, Debug)]
pub struct ExpertPagesSpec {
    pub num_experts: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub gate_encoding: QuantEncoding,
    pub up_encoding: Option<QuantEncoding>,
    pub down_encoding: QuantEncoding,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
    pub page_bytes: usize,
}

impl ExpertPagesSpec {
    pub fn new_split(
        num_experts: usize,
        hidden: usize,
        intermediate: usize,
        gate_encoding: QuantEncoding,
        up_encoding: QuantEncoding,
        down_encoding: QuantEncoding,
    ) -> Result<Self, String> {
        let gate_bytes = gate_encoding
            .byte_len(intermediate, hidden)
            .ok_or("专家 gate 尺寸溢出或与编码块长不兼容")?;
        let up_bytes = up_encoding
            .byte_len(intermediate, hidden)
            .ok_or("专家 up 尺寸溢出或与编码块长不兼容")?;
        let down_bytes = down_encoding
            .byte_len(hidden, intermediate)
            .ok_or("专家 down 尺寸溢出或与编码块长不兼容")?;
        let raw_page = gate_bytes
            .checked_add(up_bytes)
            .and_then(|v| v.checked_add(down_bytes))
            .ok_or("单专家页字节数溢出")?;
        let page_bytes = usize::try_from(align_to(raw_page as u64, EXPERT_PAGE_ALIGN))
            .map_err(|_| "单专家页对齐长度溢出")?;
        Ok(Self {
            num_experts,
            hidden,
            intermediate,
            gate_encoding,
            up_encoding: Some(up_encoding),
            down_encoding,
            gate_bytes,
            up_bytes,
            down_bytes,
            page_bytes,
        })
    }

    pub fn new_fused(
        num_experts: usize,
        hidden: usize,
        intermediate: usize,
        gate_up_encoding: QuantEncoding,
        down_encoding: QuantEncoding,
    ) -> Result<Self, String> {
        let gate_bytes = gate_up_encoding
            .byte_len(2 * intermediate, hidden)
            .ok_or("融合专家 gate_up 尺寸溢出或与编码块长不兼容")?;
        let down_bytes = down_encoding
            .byte_len(hidden, intermediate)
            .ok_or("专家 down 尺寸溢出或与编码块长不兼容")?;
        let raw_page = gate_bytes
            .checked_add(down_bytes)
            .ok_or("单专家页字节数溢出")?;
        let page_bytes = usize::try_from(align_to(raw_page as u64, EXPERT_PAGE_ALIGN))
            .map_err(|_| "单专家页对齐长度溢出")?;
        Ok(Self {
            num_experts,
            hidden,
            intermediate,
            gate_encoding: gate_up_encoding,
            up_encoding: None,
            down_encoding,
            gate_bytes,
            up_bytes: 0,
            down_bytes,
            page_bytes,
        })
    }

    pub fn total_bytes(&self) -> Option<u64> {
        (self.num_experts as u64).checked_mul(self.page_bytes as u64)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_experts == 0 || self.hidden == 0 || self.intermediate == 0 {
            return Err("expert_pages 维度必须大于 0".into());
        }
        let gate_rows = if self.up_encoding.is_some() {
            self.intermediate
        } else {
            self.intermediate.saturating_mul(2)
        };
        if self.gate_encoding.byte_len(gate_rows, self.hidden) != Some(self.gate_bytes) {
            return Err("expert_pages gate_bytes 与编码及维度不符".into());
        }
        let expected_up = match self.up_encoding {
            Some(enc) => enc
                .byte_len(self.intermediate, self.hidden)
                .ok_or("expert_pages up 维度溢出")?,
            None => 0,
        };
        if self.up_bytes != expected_up {
            return Err("expert_pages up_bytes 与编码及维度不符".into());
        }
        if self.down_encoding.byte_len(self.hidden, self.intermediate) != Some(self.down_bytes) {
            return Err("expert_pages down_bytes 与编码及维度不符".into());
        }
        let payload = self
            .gate_bytes
            .checked_add(self.up_bytes)
            .and_then(|v| v.checked_add(self.down_bytes))
            .ok_or("expert_pages 单页长度溢出")?;
        if self.page_bytes < payload {
            return Err("expert_pages page_bytes 小于有效负载长度".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ExpertPagesEntry {
    pub spec: ExpertPagesSpec,
    span: Span,
}

impl ExpertPagesEntry {
    pub fn offset(&self) -> u64 {
        self.span.offset
    }

    pub fn length(&self) -> u64 {
        self.span.length
    }
}

/// 文件中的一段（绝对位置）。
#[derive(Clone, Copy, Debug)]
struct Span {
    offset: u64,
    length: u64,
}

#[derive(Clone, Debug)]
pub struct DecoderEntry {
    /// 见 [`decoder_format`]。
    pub format: String,
    span: Span,
}

impl DecoderEntry {
    pub fn offset(&self) -> u64 {
        self.span.offset
    }

    pub fn length(&self) -> u64 {
        self.span.length
    }
}

#[derive(Default)]
struct Group {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Span)>,
    decoders: BTreeMap<String, DecoderEntry>,
    quant_tensors: BTreeMap<String, QuantTensorEntry>,
    expert_pages: BTreeMap<String, ExpertPagesEntry>,
}

pub struct Package {
    storage: Arc<dyn Storage>,
    #[cfg(nncoss_gpu)]
    row_cache: gpu::CompressedCache,
    kind: String,
    format_label: Option<String>,
    files: BTreeMap<String, Span>,
    groups: BTreeMap<String, Group>,
}

impl Package {
    /// 读文件头与清单（数据按需读取）。
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::from_storage(Arc::new(FileStorage::open(path)?))
    }

    /// 读 `storage` 中的模型包（例如 WASM 中由宿主按位置提供字节的文件）。
    pub fn from_storage(storage: Arc<dyn Storage>) -> Result<Self, String> {
        let path = storage.name().to_path_buf();
        let fail = |message: String| format!("{}：{message}", path.display());
        let total = storage.len();
        let mut head = [0u8; 16];
        if storage.read_at(0, &mut head).is_err() || &head[..8] != MAGIC {
            return Err(fail("不是 nncoss 模型包（.nncoss）".into()));
        }
        let version = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        if version != VERSION {
            return Err(fail(format!("模型包版本为 {version}，只支持 {VERSION}")));
        }
        let length = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as u64;
        if length > MAX_MANIFEST || 16 + length > total {
            return Err(fail("清单长度无效".into()));
        }
        let manifest = storage
            .read_vec(16, length as usize)
            .map_err(|error| fail(format!("读取清单失败：{error}")))?;
        let manifest: Value = serde_json::from_slice(&manifest)
            .map_err(|error| fail(format!("清单不是 JSON：{error}")))?;
        if manifest["format"].as_str() != Some(FORMAT)
            || manifest["version"].as_u64() != Some(VERSION as u64)
        {
            return Err(fail("清单的格式或版本不符".into()));
        }
        let kind = manifest["kind"]
            .as_str()
            .filter(|kind| !kind.is_empty())
            .ok_or_else(|| fail("清单缺少 kind".into()))?
            .to_string();
        let format_label = manifest["format_label"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let data = align(16 + length);
        let span = |name: &str, entry: &Value| -> Result<Span, String> {
            let offset = entry["offset"].as_u64();
            let length = entry["length"].as_u64();
            let (Some(offset), Some(length)) = (offset, length) else {
                return Err(fail(format!("{name} 缺少 offset 或 length")));
            };
            let start = data.checked_add(offset);
            match start.and_then(|start| start.checked_add(length)) {
                Some(end) if end <= total => Ok(Span {
                    offset: data + offset,
                    length,
                }),
                _ => Err(fail(format!("{name} 的数据范围超出文件"))),
            }
        };
        let object =
            |value: &Value, name: &str| -> Result<serde_json::Map<String, Value>, String> {
                match value {
                    Value::Null => Ok(serde_json::Map::new()),
                    Value::Object(map) => Ok(map.clone()),
                    _ => Err(fail(format!("清单的 {name} 不是对象"))),
                }
            };
        let mut files = BTreeMap::new();
        for (name, entry) in object(&manifest["files"], "files")? {
            check_name(&name).map_err(fail)?;
            files.insert(name.clone(), span(&name, &entry)?);
        }
        let mut groups = BTreeMap::new();
        for (key, entry) in object(&manifest["weights"], "weights")? {
            check_name(&key).map_err(fail)?;
            let mut group = Group::default();
            for (name, tensor) in object(&entry["tensors"], "tensors")? {
                let dtype = tensor["dtype"]
                    .as_str()
                    .and_then(Dtype::from_name)
                    .ok_or_else(|| fail(format!("{name} 的 dtype 无效")))?;
                let shape: Vec<usize> = tensor["shape"]
                    .as_array()
                    .and_then(|values| {
                        values
                            .iter()
                            .map(|value| value.as_u64().and_then(|v| usize::try_from(v).ok()))
                            .collect()
                    })
                    .ok_or_else(|| fail(format!("{name} 的 shape 无效")))?;
                let span = span(&name, &tensor)?;
                let elements = shape
                    .iter()
                    .try_fold(1u64, |product, &value| product.checked_mul(value as u64));
                if elements.and_then(|count| count.checked_mul(dtype.size() as u64))
                    != Some(span.length)
                {
                    return Err(fail(format!("{name} 的长度与形状不符")));
                }
                group.tensors.insert(name, (dtype, shape, span));
            }
            for (prefix, decoder) in object(&entry["decoders"], "decoders")? {
                let format = decoder["precision"]
                    .as_str()
                    .filter(|name| DECODER_FORMATS.contains(name))
                    .ok_or_else(|| fail(format!("{prefix} 的 precision 无效")))?
                    .to_string();
                let span = span(&prefix, &decoder)?;
                group.decoders.insert(prefix, DecoderEntry { format, span });
            }
            for (name, qt) in object(&entry["quant_tensors"], "quant_tensors")? {
                let encoding = qt["encoding"]
                    .as_str()
                    .and_then(QuantEncoding::from_name)
                    .ok_or_else(|| fail(format!("{name} 的 encoding 无效")))?;
                let rows = qt["rows"]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| fail(format!("{name} 缺少 rows")))?;
                let cols = qt["cols"]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| fail(format!("{name} 缺少 cols")))?;
                let span = span(&name, &qt)?;
                if encoding.byte_len(rows, cols).map(|b| b as u64) != Some(span.length) {
                    return Err(fail(format!("{name} 的量化长度与形状不符")));
                }
                group.quant_tensors.insert(
                    name,
                    QuantTensorEntry {
                        encoding,
                        rows,
                        cols,
                        span,
                    },
                );
            }
            for (name, ep) in object(&entry["expert_pages"], "expert_pages")? {
                let get_usize = |field: &str| -> Result<usize, String> {
                    ep[field]
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| fail(format!("{name} 缺少 {field}")))
                };
                let gate_encoding = ep["gate_encoding"]
                    .as_str()
                    .and_then(QuantEncoding::from_name)
                    .ok_or_else(|| fail(format!("{name} 的 gate_encoding 无效")))?;
                let up_encoding = match &ep["up_encoding"] {
                    Value::Null => None,
                    Value::String(s) => Some(
                        QuantEncoding::from_name(s)
                            .ok_or_else(|| fail(format!("{name} 的 up_encoding 无效")))?,
                    ),
                    _ => return Err(fail(format!("{name} 的 up_encoding 无效"))),
                };
                let down_encoding = ep["down_encoding"]
                    .as_str()
                    .and_then(QuantEncoding::from_name)
                    .ok_or_else(|| fail(format!("{name} 的 down_encoding 无效")))?;
                let spec = ExpertPagesSpec {
                    num_experts: get_usize("num_experts")?,
                    hidden: get_usize("hidden")?,
                    intermediate: get_usize("intermediate")?,
                    gate_encoding,
                    up_encoding,
                    down_encoding,
                    gate_bytes: get_usize("gate_bytes")?,
                    up_bytes: get_usize("up_bytes")?,
                    down_bytes: get_usize("down_bytes")?,
                    page_bytes: get_usize("page_bytes")?,
                };
                spec.validate().map_err(fail)?;
                let span = span(&name, &ep)?;
                if spec.total_bytes() != Some(span.length) {
                    return Err(fail(format!("{name} 的 expert_pages 长度与页数不符")));
                }
                group
                    .expert_pages
                    .insert(name, ExpertPagesEntry { spec, span });
            }
            groups.insert(key, group);
        }
        Ok(Self {
            storage,
            #[cfg(nncoss_gpu)]
            row_cache: gpu::CompressedCache::default(),
            kind,
            format_label,
            files,
            groups,
        })
    }

    /// 文件路径（WASM 中为宿主给的名字）。
    pub fn path(&self) -> &Path {
        self.storage.name()
    }

    /// 包的字节所在。
    pub fn storage(&self) -> Arc<dyn Storage> {
        Arc::clone(&self.storage)
    }

    /// 模型的种类，例如 asr、tts（由生成它的模型 crate 给出）。
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// 包中的文件名。
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }

    /// 文件在存储中的 `(offset, length)`（供流式重写包时零拷贝复制）。
    pub fn file_span(&self, name: &str) -> Option<(u64, u64)> {
        self.files.get(name).map(|span| (span.offset, span.length))
    }

    /// 清单显式声明的 `format_label`（不含从解码器推断的值）。
    pub fn format_label(&self) -> Option<&str> {
        self.format_label.as_deref()
    }

    /// 权重组名列表（按字典序）。
    pub fn groups(&self) -> impl Iterator<Item = &str> {
        self.groups.keys().map(String::as_str)
    }

    /// 指定权重组中的全部原始浮点张量：`(name, dtype, shape, offset, length)`。
    pub fn group_tensors(&self, key: &str) -> Vec<(&str, Dtype, &[usize], u64, u64)> {
        self.groups
            .get(key)
            .map(|g| {
                g.tensors
                    .iter()
                    .map(|(n, (dt, sh, sp))| (n.as_str(), *dt, sh.as_slice(), sp.offset, sp.length))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 指定权重组中的全部预量化张量。
    pub fn group_quant_tensors(&self, key: &str) -> Vec<(&str, &QuantTensorEntry)> {
        self.groups
            .get(key)
            .map(|g| {
                g.quant_tensors
                    .iter()
                    .map(|(n, e)| (n.as_str(), e))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 指定权重组中的全部 MoE 连续专家页。
    pub fn group_expert_pages(&self, key: &str) -> Vec<(&str, &ExpertPagesEntry)> {
        self.groups
            .get(key)
            .map(|g| {
                g.expert_pages
                    .iter()
                    .map(|(n, e)| (n.as_str(), e))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 指定权重组中的全部解码器条目。
    pub fn group_decoders(&self, key: &str) -> Vec<(&str, &DecoderEntry)> {
        self.groups
            .get(key)
            .map(|g| g.decoders.iter().map(|(n, e)| (n.as_str(), e)).collect())
            .unwrap_or_default()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.files.contains_key(name)
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let span = self
            .files
            .get(name)
            .ok_or_else(|| format!("{} 中没有 {name}", self.path().display()))?;
        self.read_span(*span)
            .map_err(|error| format!("读取 {} 的 {name} 失败：{error}", self.path().display()))
    }

    fn read_span(&self, span: Span) -> Result<Vec<u8>, String> {
        let len = usize::try_from(span.length)
            .map_err(|_| format!("段长度 {} 超出当前平台可寻址范围", span.length))?;
        self.storage.read_vec(span.offset, len)
    }

    /// 包中解码器共同的格式（q4、int8、f32 或清单声明的 format_label）。
    pub fn format(&self) -> Option<&str> {
        if let Some(ref label) = self.format_label {
            return Some(label.as_str());
        }
        let mut found = self
            .groups
            .values()
            .flat_map(|group| group.decoders.values())
            .map(|entry| entry.format.as_str());
        let first = found.next()?;
        found.all(|format| format == first).then_some(first)
    }

    pub fn has_quant_weights(&self, key: &str) -> bool {
        self.groups
            .get(key)
            .is_some_and(|g| !g.quant_tensors.is_empty() || !g.expert_pages.is_empty())
    }

    pub fn quant_tensor(&self, key: &str, name: &str) -> Option<&QuantTensorEntry> {
        self.groups.get(key)?.quant_tensors.get(name)
    }

    pub fn read_quant_weight(
        &self,
        key: &str,
        name: &str,
    ) -> Result<(Weight, usize, usize), String> {
        let entry = self
            .quant_tensor(key, name)
            .ok_or_else(|| format!("{} 的 {key} 中缺少量化张量 {name}", self.path().display()))?;
        let bytes = self.read_span(entry.span)?;
        let weight = entry
            .encoding
            .into_weight(entry.rows, entry.cols, bytes)
            .map_err(|e| format!("{name}：{e}"))?;
        Ok((weight, entry.rows, entry.cols))
    }

    pub fn read_quant_f32(&self, key: &str, name: &str) -> Result<Vec<f32>, String> {
        let (weight, _, _) = self.read_quant_weight(key, name)?;
        Ok(weight.into_f32())
    }

    pub fn read_quant_row_f32(
        &self,
        key: &str,
        name: &str,
        row: usize,
        dst: &mut [f32],
    ) -> Result<(), String> {
        let entry = self
            .quant_tensor(key, name)
            .ok_or_else(|| format!("{} 的 {key} 中缺少量化张量 {name}", self.path().display()))?;
        entry.encoding.read_row_f32(
            self.storage.as_ref(),
            entry.span.offset,
            entry.rows,
            entry.cols,
            row,
            dst,
        )
    }

    /// 统计清单中量化张量与 MoE 专家页的真实总参数量（不读权重数据）。
    pub fn quant_total_parameters(&self, key: &str) -> Option<u64> {
        let group = self.groups.get(key)?;
        if group.quant_tensors.is_empty() && group.expert_pages.is_empty() {
            return None;
        }
        let mut total = 0u64;
        for entry in group.quant_tensors.values() {
            total = total.saturating_add((entry.rows as u64).saturating_mul(entry.cols as u64));
        }
        for ep in group.expert_pages.values() {
            let per_expert = 3u64
                .saturating_mul(ep.spec.hidden as u64)
                .saturating_mul(ep.spec.intermediate as u64);
            total = total.saturating_add(per_expert.saturating_mul(ep.spec.num_experts as u64));
        }
        Some(total)
    }

    pub fn expert_pages(&self, key: &str, name: &str) -> Option<&ExpertPagesEntry> {
        self.groups.get(key)?.expert_pages.get(name)
    }

    /// 单次零 `bzero` `pread` 读取整个对齐的专家页（`gate` + `up` + `down` 连续布局）。
    pub fn read_expert_page(
        &self,
        entry: &ExpertPagesEntry,
        expert: usize,
    ) -> Result<Vec<u8>, String> {
        let offset = expert_page_offset(entry, expert)?;
        self.storage.read_vec(offset, entry.spec.page_bytes)
    }

    /// 单次 `pread` 直接读入调用方复用的预分配缓冲（避免 macOS 大页频繁 `mmap`/`munmap` 与零填充缺页）。
    pub fn read_expert_page_into(
        &self,
        entry: &ExpertPagesEntry,
        expert: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if dst.len() != entry.spec.page_bytes {
            return Err(format!(
                "专家页缓冲长度 {} 与页长 {} 不符",
                dst.len(),
                entry.spec.page_bytes
            ));
        }
        let offset = expert_page_offset(entry, expert)?;
        self.storage.read_at(offset, dst)
    }

    /// 包中解码器共同的精度（f32 或 INT8）；没有解码器、格式不一或是 Q4 时为 None。
    pub fn precision(&self) -> Option<WritePrecision> {
        self.format().and_then(precision_from)
    }

    pub fn decoder(&self, key: &str, prefix: &str) -> Option<&DecoderEntry> {
        self.groups.get(key)?.decoders.get(prefix)
    }

    /// `key` 组中 `prefix` 处解码器的全部字节（`.nncossllm` 编码），例如改写后另存。
    pub fn decoder_bytes(&self, key: &str, prefix: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .decoder(key, prefix)
            .ok_or_else(|| format!("{} 中没有 {key} 的解码器 {prefix}", self.path().display()))?;
        self.read_span(entry.span)
            .map_err(|error| format!("读取 {} 失败：{error}", self.path().display()))
    }

    /// `key` 组中 `prefix` 处解码器的配置（只读它的头部）。
    pub fn decoder_config(&self, key: &str, prefix: &str) -> Result<Config, String> {
        let entry = self
            .decoder(key, prefix)
            .ok_or_else(|| format!("{} 中没有 {key} 的解码器 {prefix}", self.path().display()))?;
        let length = (HEADER_BYTES as u64).min(entry.span.length);
        let header = self
            .read_span(Span {
                offset: entry.span.offset,
                length,
            })
            .map_err(|error| format!("读取 {} 失败：{error}", self.path().display()))?;
        read_header(&header).map_err(|error| format!("{} 的解码器：{error}", self.path().display()))
    }

    /// 一组张量（`key` 为原来的权重文件名，例如 `model.safetensors`）。
    pub(crate) fn weights(self: &Arc<Self>, key: &str) -> Result<Weights, String> {
        let group = self
            .groups
            .get(key)
            .ok_or_else(|| format!("{} 中没有 {key} 的权重", self.path().display()))?;
        let tensors: HashMap<String, TensorInfo> = group
            .tensors
            .iter()
            .map(|(name, (dtype, shape, span))| {
                (
                    name.clone(),
                    TensorInfo {
                        dtype: *dtype,
                        shape: shape.clone(),
                        offset: span.offset,
                        bytes: span.length as usize,
                    },
                )
            })
            .collect();
        Weights::from_package(self, key, tensors)
    }
}

/// 模型包的种类（只读清单）；不是模型包时为 None。
pub fn kind_of(path: &Path) -> Option<String> {
    Package::open(path).ok().map(|package| package.kind)
}

/// `root` 与其下一层子目录中种类为 `kind` 的模型包，按路径排序。
pub fn find(root: &Path, kind: &str) -> Vec<PathBuf> {
    let mut found = find_all(root);
    found.retain(|path| kind_of(path).as_deref() == Some(kind));
    found
}

/// `root` 与其下一层子目录中扩展名为 `.nncoss` 的文件（不检查内容），按路径排序。
pub fn find_all(root: &Path) -> Vec<PathBuf> {
    let is_package = |path: &Path| {
        path.is_file()
            && path
                .extension()
                .is_some_and(|extension| extension == EXTENSION)
    };
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        if path.is_dir() {
            if let Ok(inner) = std::fs::read_dir(&path) {
                found.extend(
                    inner
                        .flatten()
                        .map(|entry| entry.path())
                        .filter(|path| is_package(path)),
                );
            }
        } else if is_package(&path) {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// 生成模型包时的记录：读过的文件与张量，以及写出的解码器。
#[derive(Default)]
pub struct Recorder {
    /// 包中的文件名 → 实际的文件。
    files: Mutex<BTreeMap<String, PathBuf>>,
    /// (权重文件, 张量名) → 是否在建立解码器之外用到。
    tensors: Mutex<BTreeMap<(String, String), bool>>,
    /// 正在建立解码器（可以嵌套）。
    depth: AtomicUsize,
    /// (权重文件, 前缀) → 写出的解码器（`.nncossllm` 编码）。
    decoders: Mutex<BTreeMap<(String, String), Vec<u8>>>,
}

/// 建立解码器期间；离开时恢复。
pub struct PhaseGuard<'a>(&'a Recorder);

impl Drop for PhaseGuard<'_> {
    fn drop(&mut self) {
        self.0.depth.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Recorder {
    pub fn enter(&self) -> PhaseGuard<'_> {
        self.depth.fetch_add(1, Ordering::SeqCst);
        PhaseGuard(self)
    }

    pub(crate) fn file(&self, name: &str, path: &Path) {
        lock(&self.files).insert(name.to_string(), path.to_path_buf());
    }

    pub(crate) fn tensor(&self, key: &str, name: &str) {
        let outside = self.depth.load(Ordering::SeqCst) == 0;
        *lock(&self.tensors)
            .entry((key.to_string(), name.to_string()))
            .or_insert(false) |= outside;
    }

    pub fn decoder(&self, key: &str, prefix: &str, bytes: Vec<u8>) {
        lock(&self.decoders).insert((key.to_string(), prefix.to_string()), bytes);
    }

    /// 记录的内容变成写包的计划：解码器之外用到的张量另存，只在解码器中用到的不存。
    fn into_plan(self) -> Plan<'static> {
        let files = self
            .files
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let tensors = self
            .tensors
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let decoders = self
            .decoders
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let absorbed = tensors.values().filter(|outside| !**outside).count();
        Plan {
            format_label: None,
            files: files
                .into_iter()
                .map(|(name, path)| (name, Content::File(path)))
                .collect(),
            tensors: tensors
                .into_iter()
                .filter_map(|(key, outside)| outside.then_some(key))
                .collect(),
            inline_tensors: BTreeMap::new(),
            absorbed,
            decoders: decoders
                .into_iter()
                .map(|(key, bytes)| (key, Content::Bytes(bytes)))
                .collect(),
            quant_tensors: BTreeMap::new(),
            expert_pages: BTreeMap::new(),
        }
    }
}

/// 写进包的一项内容。
pub enum Content<'a> {
    /// 内存中的字节。
    Bytes(Vec<u8>),
    /// 文件（写包时复制）。
    File(PathBuf),
    /// 写包时才由 `write` 写出的解码器，共 `length` 个字节，格式为 `format`（见
    /// [`decoder_format`]）。例如训练后保存：直接写进包，不在内存或磁盘上另存一份。
    Stream {
        length: u64,
        format: &'static str,
        write: StreamWriter<'a>,
    },
    /// 通用流式字节负载（用于 35B+ 量化张量与连续专家页低内存流式写出）。
    RawStream {
        length: u64,
        write: StreamWriter<'a>,
    },
}

/// [`Content::Stream`] 与 [`Content::RawStream`] 的写出函数。
pub type StreamWriter<'a> = Box<dyn FnOnce(&mut dyn Write) -> Result<(), String> + 'a>;

impl Content<'_> {
    fn length(&self) -> Result<u64, String> {
        match self {
            Content::Bytes(bytes) => Ok(bytes.len() as u64),
            Content::File(path) => std::fs::metadata(path)
                .map(|meta| meta.len())
                .map_err(|error| format!("{}：{error}", path.display())),
            Content::Stream { length, .. } | Content::RawStream { length, .. } => Ok(*length),
        }
    }

    /// 作为解码器时的格式：取自 `.nncossllm` 编码的头部。
    fn decoder_format(&self) -> Result<&'static str, String> {
        let head = match self {
            Content::Bytes(bytes) => bytes[..HEADER_BYTES.min(bytes.len())].to_vec(),
            Content::File(path) => {
                let fail = |error: std::io::Error| format!("{}：{error}", path.display());
                let mut head = Vec::with_capacity(HEADER_BYTES);
                File::open(path)
                    .map_err(fail)?
                    .take(HEADER_BYTES as u64)
                    .read_to_end(&mut head)
                    .map_err(fail)?;
                head
            }
            Content::Stream { format, .. } => return Ok(format),
            Content::RawStream { .. } => {
                return Err("RawStream 不能直接作为解码器，请使用 Content::Stream".into());
            }
        };
        let config = read_header(&head).map_err(|error| format!("不是有效的解码器：{error}"))?;
        Ok(decoder_format(&config))
    }

    fn write_to(self, out: &mut dyn Write) -> Result<(), String> {
        let fail = |error: std::io::Error| error.to_string();
        match self {
            Content::Bytes(bytes) => out.write_all(&bytes).map_err(fail),
            Content::File(path) => File::open(&path)
                .and_then(|mut file| std::io::copy(&mut file, out))
                .map(drop)
                .map_err(|error| format!("{}：{error}", path.display())),
            Content::Stream { write, .. } | Content::RawStream { write, .. } => write(out),
        }
    }
}

fn stream_storage_range(
    storage: &dyn Storage,
    offset: u64,
    length: u64,
    out: &mut dyn Write,
) -> Result<(), String> {
    let mut remaining = length;
    let mut pos = offset;
    let buf_len = usize::try_from(remaining.min(CHUNK as u64)).unwrap_or(CHUNK);
    let mut buf = vec![0u8; buf_len];
    while remaining > 0 {
        let take = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        storage.read_at(pos, &mut buf[..take])?;
        out.write_all(&buf[..take]).map_err(|e| e.to_string())?;
        pos = pos.checked_add(take as u64).ok_or("流式复制存储偏移溢出")?;
        remaining -= take as u64;
    }
    Ok(())
}

/// 构造流式复制 `storage[offset..offset+length]` 的 [`Content`]（按 8 MiB 分块，不缓冲整段）。
pub fn copy_storage_range(storage: Arc<dyn Storage>, offset: u64, length: u64) -> Content<'static> {
    Content::RawStream {
        length,
        write: Box::new(move |out| stream_storage_range(storage.as_ref(), offset, length, out)),
    }
}

/// 构造流式复制解码器段的 [`Content`]（保留原有格式标签）。
pub fn copy_storage_decoder(
    storage: Arc<dyn Storage>,
    offset: u64,
    length: u64,
    format: &str,
) -> Result<Content<'static>, String> {
    let format = DECODER_FORMATS
        .iter()
        .copied()
        .find(|candidate| *candidate == format)
        .ok_or_else(|| format!("不支持的解码器格式：{format}"))?;
    Ok(Content::Stream {
        length,
        format,
        write: Box::new(move |out| stream_storage_range(storage.as_ref(), offset, length, out)),
    })
}

/// 要写的包。
struct Plan<'a> {
    format_label: Option<String>,
    /// 包中的文件名 → 内容。
    files: BTreeMap<String, Content<'a>>,
    /// (组, 张量名)：从模型目录的权重中原样复制的张量。
    tensors: BTreeSet<(String, String)>,
    /// (组, 张量名) → 内存／流式提供的标准浮点张量（供纯 Rust 训练直接导出 `.nncoss`）。
    inline_tensors: BTreeMap<(String, String), (Dtype, Vec<usize>, Content<'a>)>,
    /// 只在解码器中用到、不另存的张量个数。
    absorbed: usize,
    /// (组, 前缀) → 解码器。
    decoders: BTreeMap<(String, String), Content<'a>>,
    /// (组, 张量名) → 预量化张量（编码、行列、流式内容）。
    quant_tensors: BTreeMap<(String, String), (QuantEncoding, usize, usize, Content<'a>)>,
    /// (组, 层名) → 4 KiB 对齐的连续专家页（元数据 + 流式内容）。
    expert_pages: BTreeMap<(String, String), (ExpertPagesSpec, Content<'a>)>,
}

/// 生成的模型包。
#[derive(Debug, Clone)]
pub struct Packed {
    pub path: PathBuf,
    /// 文件大小（字节）。
    pub bytes: u64,
    pub files: usize,
    pub tensors: usize,
    pub tensor_bytes: u64,
    pub decoders: usize,
    pub decoder_bytes: u64,
    /// 只给解码器用、已在解码器中的张量个数（不另存）。
    pub absorbed: usize,
}

/// 由 Hugging Face 模型目录生成模型包：`load` 是模型 crate 的普通加载函数（经 [`Source`]
/// 读一切），按它实际读过的内容写进 `output`。`kind` 记在清单里，加载时用来核对。
pub fn pack<T>(
    directory: &Path,
    output: &Path,
    kind: &str,
    load: impl FnOnce(&Source) -> Result<T, String>,
) -> Result<Packed, String> {
    if !directory.is_dir() {
        return Err(format!("{} 不是模型目录", directory.display()));
    }
    let recorder = Arc::new(Recorder::default());
    let source = Source::recording(directory, Arc::clone(&recorder));
    drop(load(&source)?);
    drop(source);
    let recorder = Arc::try_unwrap(recorder)
        .map_err(|_| "加载的模型仍在使用权重，无法生成模型包".to_string())?;
    write(Some(directory), output, kind, recorder.into_plan())
}

/// 由已有的内容组装模型包：`files` 为（包中的文件名，内容），`decoders` 为（组名，前缀，
/// `.nncossllm` 编码的解码器），格式取自解码器的头部。例如把训练出的解码器与分词器装成对话
/// 模型的包，或者改写包中的解码器后另存。
pub fn assemble<'a>(
    output: &Path,
    kind: &str,
    files: Vec<(String, Content<'a>)>,
    decoders: Vec<(String, String, Content<'a>)>,
) -> Result<Packed, String> {
    let mut plan = Plan {
        format_label: None,
        files: BTreeMap::new(),
        tensors: BTreeSet::new(),
        inline_tensors: BTreeMap::new(),
        absorbed: 0,
        decoders: BTreeMap::new(),
        quant_tensors: BTreeMap::new(),
        expert_pages: BTreeMap::new(),
    };
    for (name, content) in files {
        check_name(&name)?;
        plan.files.insert(name, content);
    }
    for (key, prefix, content) in decoders {
        check_name(&key)?;
        plan.decoders.insert((key, prefix), content);
    }
    write(None, output, kind, plan)
}

/// 流式 `.nncoss` 模型包构建器（支持低内存写出 35B+ 预量化张量与 4 KiB 对齐连续专家页）。
pub struct PackageBuilder<'a> {
    kind: String,
    plan: Plan<'a>,
}

impl<'a> PackageBuilder<'a> {
    pub fn new(kind: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            plan: Plan {
                format_label: None,
                files: BTreeMap::new(),
                tensors: BTreeSet::new(),
                inline_tensors: BTreeMap::new(),
                absorbed: 0,
                decoders: BTreeMap::new(),
                quant_tensors: BTreeMap::new(),
                expert_pages: BTreeMap::new(),
            },
        }
    }

    pub fn format_label(&mut self, label: impl Into<String>) -> &mut Self {
        self.plan.format_label = Some(label.into());
        self
    }

    pub fn file(
        &mut self,
        name: impl Into<String>,
        content: Content<'a>,
    ) -> Result<&mut Self, String> {
        let name = name.into();
        check_name(&name)?;
        self.plan.files.insert(name, content);
        Ok(self)
    }

    /// 写入任意浮点类型（`F32` / `F16` / `BF16`）张量（支持 [`Content::RawStream`] 零缓冲复制）。
    pub fn tensor(
        &mut self,
        group: impl Into<String>,
        name: impl Into<String>,
        dtype: Dtype,
        shape: &[usize],
        content: Content<'a>,
    ) -> Result<&mut Self, String> {
        let group = group.into();
        check_name(&group)?;
        let expected = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .and_then(|count| count.checked_mul(dtype.size() as u64))
            .ok_or("张量字节长度溢出")?;
        if content.length()? != expected {
            return Err(format!(
                "张量字节长度 {} 与形状 {:?} ({}) 的期望 {expected} 不符",
                content.length()?,
                shape,
                dtype.name()
            ));
        }
        self.plan
            .inline_tensors
            .insert((group, name.into()), (dtype, shape.to_vec(), content));
        Ok(self)
    }

    /// 直接写入一个 `f32` 张量（供纯 Rust 训练器零中间文件导出原生 `.nncoss`）。
    pub fn tensor_f32(
        &mut self,
        group: impl Into<String>,
        name: impl Into<String>,
        shape: &[usize],
        data: &[f32],
    ) -> Result<&mut Self, String> {
        let group = group.into();
        check_name(&group)?;
        let expected: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or("f32 张量形状溢出")?;
        if data.len() != expected {
            return Err(format!(
                "f32 张量元素数 {} 与形状 {:?} 不符",
                data.len(),
                shape
            ));
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.plan.inline_tensors.insert(
            (group, name.into()),
            (Dtype::F32, shape.to_vec(), Content::Bytes(bytes)),
        );
        Ok(self)
    }

    pub fn decoder(
        &mut self,
        group: impl Into<String>,
        prefix: impl Into<String>,
        content: Content<'a>,
    ) -> Result<&mut Self, String> {
        let group = group.into();
        check_name(&group)?;
        self.plan.decoders.insert((group, prefix.into()), content);
        Ok(self)
    }

    pub fn quant_tensor(
        &mut self,
        group: impl Into<String>,
        name: impl Into<String>,
        encoding: QuantEncoding,
        rows: usize,
        cols: usize,
        content: Content<'a>,
    ) -> Result<&mut Self, String> {
        let group = group.into();
        check_name(&group)?;
        let expected = encoding
            .byte_len(rows, cols)
            .ok_or_else(|| format!("量化张量尺寸溢出或与编码 {} 不兼容", encoding.name()))?
            as u64;
        if content.length()? != expected {
            return Err(format!(
                "量化张量字节长度 {} 与期望 {expected} 不符",
                content.length()?
            ));
        }
        self.plan
            .quant_tensors
            .insert((group, name.into()), (encoding, rows, cols, content));
        Ok(self)
    }

    pub fn expert_pages(
        &mut self,
        group: impl Into<String>,
        name: impl Into<String>,
        spec: ExpertPagesSpec,
        content: Content<'a>,
    ) -> Result<&mut Self, String> {
        let group = group.into();
        check_name(&group)?;
        spec.validate()?;
        let expected = spec.total_bytes().ok_or("expert_pages 总字节数溢出")?;
        if content.length()? != expected {
            return Err(format!(
                "expert_pages 字节长度 {} 与期望 {expected} 不符",
                content.length()?
            ));
        }
        self.plan
            .expert_pages
            .insert((group, name.into()), (spec, content));
        Ok(self)
    }

    pub fn finish(self, output: &Path) -> Result<Packed, String> {
        write(None, output, &self.kind, self.plan)
    }
}

/// 写出时清单中一组权重的内容。
#[derive(Default)]
struct GroupManifest {
    tensors: BTreeMap<String, Value>,
    decoders: BTreeMap<String, Value>,
    quant_tensors: BTreeMap<String, Value>,
    expert_pages: BTreeMap<String, Value>,
}

enum Item<'a> {
    Content(Content<'a>),
    Tensor(String, String),
}

/// 数着写出字节数的写入器。
struct Counted<W> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = self.inner.write(bytes)?;
        self.written += count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// 排布并写出模型包：文件、各组的张量、各组的解码器，每项按 64 字节对齐。先写到
/// `<输出>.partial`，成功后改名并重新打开检查；失败时删除未写完的文件。
fn write(
    directory: Option<&Path>,
    output: &Path,
    kind: &str,
    plan: Plan,
) -> Result<Packed, String> {
    if kind.is_empty() {
        return Err("模型包的种类不能为空".into());
    }
    let plain = directory.map(Source::open).transpose()?;
    let mut weights: BTreeMap<String, Weights> = BTreeMap::new();
    for (key, _) in &plan.tensors {
        if !weights.contains_key(key) {
            let plain = plain.as_ref().ok_or("只有从模型目录生成时才能保存张量")?;
            weights.insert(key.clone(), plain.weights(key)?);
        }
    }

    let mut offset = 0u64;
    let mut place = |length: u64, boundary: u64| {
        let at = align_to(offset, boundary);
        offset = at + length;
        at
    };
    let mut summary = Packed {
        path: output.to_path_buf(),
        bytes: 0,
        files: plan.files.len(),
        tensors: plan.tensors.len()
            + plan.inline_tensors.len()
            + plan.quant_tensors.len()
            + plan.expert_pages.len(),
        tensor_bytes: 0,
        decoders: plan.decoders.len(),
        decoder_bytes: 0,
        absorbed: plan.absorbed,
    };
    let mut items: Vec<(u64, Item)> = Vec::new();
    let mut files = BTreeMap::new();
    // 键按字母顺序写，清单与 serde_json 是否保持插入顺序无关。
    let mut groups: BTreeMap<String, GroupManifest> = BTreeMap::new();
    for (name, content) in plan.files {
        let length = content.length()?;
        let at = place(length, ALIGN);
        files.insert(name, json!({"length": length, "offset": at}));
        items.push((at, Item::Content(content)));
    }
    for (key, name) in plan.tensors {
        let info = weights[&key].info(&name)?;
        let at = place(info.bytes as u64, ALIGN);
        groups.entry(key.clone()).or_default().tensors.insert(
            name.clone(),
            json!({"dtype": info.dtype.name(), "length": info.bytes, "offset": at, "shape": info.shape}),
        );
        summary.tensor_bytes += info.bytes as u64;
        items.push((at, Item::Tensor(key, name)));
    }
    for ((key, name), (dtype, shape, content)) in plan.inline_tensors {
        let length = content.length()?;
        let at = place(length, ALIGN);
        groups.entry(key).or_default().tensors.insert(
            name,
            json!({"dtype": dtype.name(), "length": length, "offset": at, "shape": shape}),
        );
        summary.tensor_bytes += length;
        items.push((at, Item::Content(content)));
    }
    for ((key, prefix), content) in plan.decoders {
        let format = content
            .decoder_format()
            .map_err(|error| format!("{key} 中的解码器 {prefix}：{error}"))?;
        let length = content.length()?;
        let at = place(length, ALIGN);
        groups.entry(key).or_default().decoders.insert(
            prefix,
            json!({"length": length, "offset": at, "precision": format}),
        );
        summary.decoder_bytes += length;
        items.push((at, Item::Content(content)));
    }
    for ((key, name), (encoding, rows, cols, content)) in plan.quant_tensors {
        let length = content.length()?;
        let at = place(length, ALIGN);
        groups.entry(key).or_default().quant_tensors.insert(
            name,
            json!({
                "cols": cols,
                "encoding": encoding.name(),
                "length": length,
                "offset": at,
                "rows": rows,
            }),
        );
        summary.tensor_bytes += length;
        items.push((at, Item::Content(content)));
    }
    for ((key, name), (spec, content)) in plan.expert_pages {
        let length = content.length()?;
        let at = place(length, EXPERT_PAGE_ALIGN);
        let up_enc = match spec.up_encoding {
            Some(enc) => Value::String(enc.name().to_string()),
            None => Value::Null,
        };
        groups.entry(key).or_default().expert_pages.insert(
            name,
            json!({
                "down_bytes": spec.down_bytes,
                "down_encoding": spec.down_encoding.name(),
                "gate_bytes": spec.gate_bytes,
                "gate_encoding": spec.gate_encoding.name(),
                "hidden": spec.hidden,
                "intermediate": spec.intermediate,
                "length": length,
                "num_experts": spec.num_experts,
                "offset": at,
                "page_bytes": spec.page_bytes,
                "up_bytes": spec.up_bytes,
                "up_encoding": up_enc,
            }),
        );
        summary.tensor_bytes += length;
        items.push((at, Item::Content(content)));
    }
    let groups: serde_json::Map<String, Value> = groups
        .into_iter()
        .map(|(key, group)| {
            let GroupManifest {
                tensors,
                decoders,
                quant_tensors,
                expert_pages,
            } = group;
            let mut map = serde_json::Map::new();
            map.insert("decoders".into(), json!(decoders));
            if !expert_pages.is_empty() {
                map.insert("expert_pages".into(), json!(expert_pages));
            }
            if !quant_tensors.is_empty() {
                map.insert("quant_tensors".into(), json!(quant_tensors));
            }
            map.insert("tensors".into(), json!(tensors));
            (key, Value::Object(map))
        })
        .collect();
    let mut manifest_obj = serde_json::Map::new();
    manifest_obj.insert("files".into(), json!(files));
    manifest_obj.insert("format".into(), json!(FORMAT));
    if let Some(label) = plan.format_label {
        manifest_obj.insert("format_label".into(), json!(label));
    }
    manifest_obj.insert("kind".into(), json!(kind));
    manifest_obj.insert("version".into(), json!(VERSION));
    manifest_obj.insert("weights".into(), Value::Object(groups));
    let manifest = Value::Object(manifest_obj).to_string();

    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("创建 {} 失败：{error}", parent.display()))?;
    }
    let partial = PathBuf::from(format!("{}.partial", output.display()));
    let result = write_items(&partial, &manifest, items, &weights).and_then(|bytes| {
        std::fs::rename(&partial, output)
            .map_err(|error| format!("写入 {} 失败：{error}", output.display()))?;
        Ok(bytes)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    summary.bytes = result?;
    Package::open(output)?;
    Ok(summary)
}

fn write_items(
    partial: &Path,
    manifest: &str,
    items: Vec<(u64, Item)>,
    weights: &BTreeMap<String, Weights>,
) -> Result<u64, String> {
    let fail = |error: std::io::Error| format!("写入 {} 失败：{error}", partial.display());
    let manifest_length = u32::try_from(manifest.len()).map_err(|_| "模型包的清单过长")?;
    let file = File::create(partial).map_err(fail)?;
    let mut out = Counted {
        inner: BufWriter::with_capacity(CHUNK, file),
        written: 0,
    };
    let zeros = [0u8; 4096];
    let pad = |out: &mut Counted<BufWriter<File>>, to: u64| -> Result<(), String> {
        while out.written < to {
            let step = ((to - out.written) as usize).min(zeros.len());
            out.write_all(&zeros[..step]).map_err(fail)?;
        }
        Ok(())
    };
    out.write_all(MAGIC).map_err(fail)?;
    out.write_all(&VERSION.to_le_bytes()).map_err(fail)?;
    out.write_all(&manifest_length.to_le_bytes())
        .map_err(fail)?;
    out.write_all(manifest.as_bytes()).map_err(fail)?;
    let data = align(out.written);
    pad(&mut out, data)?;
    for (at, item) in items {
        pad(&mut out, data + at)?;
        match item {
            Item::Tensor(key, name) => {
                let (_, bytes) = weights[&key].raw(&name)?;
                out.write_all(&bytes).map_err(fail)?;
            }
            Item::Content(content) => {
                let length = content.length()?;
                content.write_to(&mut out)?;
                if out.written != data + at + length {
                    return Err(format!(
                        "写入 {} 时内容的长度与预先给出的 {length} 字节不符",
                        partial.display()
                    ));
                }
            }
        }
    }
    out.flush().map_err(fail)?;
    Ok(out.written)
}

fn expert_page_offset(entry: &ExpertPagesEntry, expert: usize) -> Result<u64, String> {
    if expert >= entry.spec.num_experts {
        return Err(format!(
            "专家编号 {expert} 超出范围 {}",
            entry.spec.num_experts
        ));
    }
    entry
        .span
        .offset
        .checked_add((expert as u64).saturating_mul(entry.spec.page_bytes as u64))
        .ok_or_else(|| "专家页偏移溢出".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packages_hold_read_files_and_tensors_and_reject_corrupted_archives() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-package-{}", std::process::id()));
        let dir = root.join("Tiny-Tensors");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"name":"demo"}"#).unwrap();
        std::fs::write(dir.join("unused.txt"), "不会进包").unwrap();

        let mut data = Vec::new();
        for value in [1.0f32, -2.0, 0.5, 3.0, -0.25, 8.0] {
            data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        for value in [4.0f32, 5.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        crate::safetensors::tests::write(
            &dir.join("model.safetensors"),
            r#"{"used.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"unused.weight":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}}"#,
            &data,
        );

        let load = |source: &Source| -> Result<(String, Vec<f32>), String> {
            source.expect_kind("test")?;
            let cfg = source.json("config.json")?;
            let name = cfg["name"].as_str().unwrap_or_default().to_string();
            let weights = source.weights("model.safetensors")?;
            let used = weights.tensor("used.weight", &[2, 3])?;
            Ok((name, used))
        };

        let output = dir.join("tiny.nncoss");
        let packed = pack(&dir, &output, "test", load).unwrap();
        assert_eq!((packed.files, packed.tensors, packed.decoders), (1, 1, 0));
        assert_eq!(packed.bytes, std::fs::metadata(&output).unwrap().len());

        let package = Package::open(&output).unwrap();
        assert_eq!(package.kind(), "test");
        assert_eq!(package.files().collect::<Vec<_>>(), ["config.json"]);
        let from_dir = load(&Source::open(&dir).unwrap()).unwrap();
        let from_pkg = load(&Source::open(&output).unwrap()).unwrap();
        assert_eq!(from_pkg, from_dir);
        assert_eq!(from_pkg.1, [1.0, -2.0, 0.5, 3.0, -0.25, 8.0]);

        let pkg_src = Source::open(&output).unwrap();
        assert!(pkg_src.expect_kind("asr").is_err());
        assert!(pkg_src.read("unused.txt").is_err());
        assert_eq!(find(&root, "test").len(), 1);
        assert!(find(&root, "asr").is_empty());

        // 同样的输入生成完全一致的包。
        let again = root.join("again.nncoss");
        pack(&dir, &again, "test", load).unwrap();
        assert_eq!(
            std::fs::read(&again).unwrap(),
            std::fs::read(&output).unwrap()
        );

        // 损坏的魔数、版本或截断文件均拒绝。
        let bytes = std::fs::read(&again).unwrap();
        let broken = root.join("broken.nncoss");
        for (index, damaged) in [
            [&b"NOTAPKG\0"[..], &bytes[8..]].concat(),
            [&bytes[..8], &2u32.to_le_bytes()[..], &bytes[12..]].concat(),
            bytes[..bytes.len() - 1].to_vec(),
        ]
        .into_iter()
        .enumerate()
        {
            std::fs::write(&broken, damaged).unwrap();
            assert!(Source::open(&broken).is_err(), "{index}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
