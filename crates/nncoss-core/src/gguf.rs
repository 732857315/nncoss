//! 纯 Rust 分片 GGUF v2/v3 读取器与原生分块量化内核（零外部依赖，原生与 WASM 共用）。
//!
//! 设计原则：
//! - 全部随机读取经 [`Storage`] 完成，既支持本地大文件（含 `*-00001-of-0000N.gguf` 自动多分片
//!   拼装），也支持内存与 WASM 宿主按偏移回调；
//! - 元数据与张量索引在打开时只读头部，权重数据按需读取：
//!   - 单个大矩阵支持原生压缩块常驻（[`GgufMatrix`]），无须膨胀成 `f32`；
//!   - `Q8_0` 块长 32 与 [`Q8Matrix`] 同构，可零精度损失转为 `Weight::Q8` 直接复用 AVX2 / WASM SIMD128 / Vulkan GPU 内核；
//!   - 融合权重（如 `hc_attn_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`）支持按行切片直读，不解量化；
//!   - 3D 稀疏专家权重支持按专家号直读单专家切片（供按需页缓存使用）；
//!   - 超大词表／PLE N-gram 表支持单行按需读取（[`Gguf::read_row_f32`]），零常驻内存。

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::math::{Bf16, f16_to_f32};
use crate::q8::{Q8Matrix, matrix_bytes as q8_matrix_bytes};
use crate::storage::{FileStorage, Storage};
use crate::{Error, Result, Weight};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

/// `IQ4_NL` / `IQ4_XS` 共享的 16 项非线性查表（与 `ggml-quants.c` 的 `kvalues_iq4nl` 逐值一致）。
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// GGUF 支持的 GGML 张量编码类型（编号与上游 `ggml_type` 逐一对应）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ4XS = 23,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(id: u32) -> std::result::Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::IQ4NL),
            23 => Ok(Self::IQ4XS),
            30 => Ok(Self::BF16),
            other => Err(format!("不支持的 GGML 张量类型编号 {other}")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ4XS => "IQ4_XS",
            Self::BF16 => "BF16",
        }
    }

    /// 每个量化块包含的元素个数（`qk`）。
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ4XS => 256,
        }
    }

    /// 单个量化块占用的字节数。
    pub const fn type_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4XS => 136,
        }
    }

    /// 一行（最内维 `ne0 = columns`）占用的字节数；列数不能整除块长时返回 `None`。
    pub fn row_bytes(self, columns: usize) -> Option<usize> {
        let bs = self.block_size();
        if columns % bs != 0 {
            return None;
        }
        (columns / bs).checked_mul(self.type_bytes())
    }

    /// 整个张量占用的字节数（GGUF 形状 `[ne0, ne1, ...]`，其中 `ne0` 为最内连续维）。
    pub fn tensor_bytes(self, dims: &[usize]) -> Option<usize> {
        let (&ne0, rest) = dims.split_first()?;
        let mut total = self.row_bytes(ne0)?;
        for &d in rest {
            total = total.checked_mul(d)?;
        }
        Some(total)
    }
}

/// GGUF 头部键值对的值类型。
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_u64_vec(&self) -> Option<Vec<u64>> {
        self.as_array()?
            .iter()
            .map(MetaValue::as_u64)
            .collect::<Option<Vec<_>>>()
    }

    pub fn as_usize_vec(&self) -> Option<Vec<usize>> {
        self.as_array()?
            .iter()
            .map(MetaValue::as_usize)
            .collect::<Option<Vec<_>>>()
    }

    pub fn as_i64_vec(&self) -> Option<Vec<i64>> {
        self.as_array()?
            .iter()
            .map(MetaValue::as_i64)
            .collect::<Option<Vec<_>>>()
    }

    pub fn as_bool_vec(&self) -> Option<Vec<bool>> {
        self.as_array()?
            .iter()
            .map(MetaValue::as_bool)
            .collect::<Option<Vec<_>>>()
    }

    pub fn as_str_vec(&self) -> Option<Vec<&str>> {
        self.as_array()?
            .iter()
            .map(MetaValue::as_str)
            .collect::<Option<Vec<_>>>()
    }
}

/// 单个张量在所属分片中的定位信息。
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF 原始维度顺序 `[ne0, ne1, ...]`，其中 `ne0` 为最内维（矩阵列数 / 输入维）。
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    /// 所属分片在 [`Gguf::shards`] 中的下标。
    pub shard: usize,
    /// 在分片文件中的绝对字节偏移（`data_offset + relative_offset`）。
    pub offset: u64,
    pub byte_size: usize,
}

/// 内存中持有的原生 GGUF 分块量化矩阵（行主序，`rows × columns`）。
#[derive(Debug, Clone)]
pub struct GgufMatrix {
    pub ty: GgmlType,
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
    pub bytes: Vec<u8>,
}

impl GgufMatrix {
    pub fn new(ty: GgmlType, rows: usize, columns: usize, bytes: Vec<u8>) -> Result<Self> {
        let row_bytes = ty
            .row_bytes(columns)
            .ok_or(Error::InvalidModel("GGUF 矩阵列数不能整除量化块长"))?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or(Error::InvalidModel("GGUF 矩阵字节长度溢出"))?;
        if bytes.len() != expected {
            return Err(Error::InvalidModel("GGUF 矩阵字节长度与形状不符"));
        }
        Ok(Self {
            ty,
            rows,
            columns,
            row_bytes,
            bytes,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_zero(&self) -> bool {
        let mut row = vec![0.0_f32; self.columns];
        for r in 0..self.rows {
            self.dequantize_row(r, &mut row);
            if row.iter().any(|&v| v != 0.0) {
                return false;
            }
        }
        true
    }

    pub fn dequantize_row(&self, row: usize, output: &mut [f32]) {
        debug_assert!(row < self.rows && output.len() == self.columns);
        let start = row * self.row_bytes;
        dequantize_row(self.ty, &self.bytes[start..start + self.row_bytes], output);
    }

    pub fn into_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows * self.columns];
        if self.columns > 0 {
            for (r, dst) in out.chunks_exact_mut(self.columns).enumerate() {
                self.dequantize_row(r, dst);
            }
        }
        out
    }

    /// 按行区间计算矩阵乘：`inputs` 为 `[tokens][columns]`，写入 `output`（每 token 步距 `stride`）。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对所有 `token in 0..tokens` 与 `offset in 0..rows.len()` 均可写。
    pub unsafe fn compute_rows(
        &self,
        inputs: &[f32],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        debug_assert!(rows.end <= self.rows && inputs.len() % self.columns == 0);
        let tokens = inputs.len() / self.columns;
        for (offset, row) in rows.enumerate() {
            let row_bytes = &self.bytes[row * self.row_bytes..(row + 1) * self.row_bytes];
            let b = bias.map_or(0.0_f32, |bias| bias[row]);
            for token in 0..tokens {
                let x = &inputs[token * self.columns..(token + 1) * self.columns];
                let sum = dot_row(self.ty, row_bytes, x) + b;
                unsafe { output.add(token * stride + offset).write(sum) };
            }
        }
    }

    /// 转为统一的 [`Weight`]：
    /// - `F32` -> `Weight::F32`（命中 BLIS GEMM 与 GPU `NN_GEMM`）；
    /// - `BF16` -> `Weight::BF16`（命中 AVX2/WASM BF16 与 GPU `BF16_MATVEC`）；
    /// - `Q8_0`（无 `-128` 码时）-> 零精度损失转为 `Weight::Q8`（块长 32，命中 AVX2/WASM/GPU `GEMM32`）；
    /// - 其余 K-Quant / IQ4 / F16 -> `Weight::Gguf`（保持原始紧凑块，零解压膨胀）。
    pub fn into_optimal_weight(self) -> std::result::Result<Weight, String> {
        match self.ty {
            GgmlType::F32 => Ok(Weight::F32(self.into_f32())),
            GgmlType::BF16 => {
                let mut values = Vec::with_capacity(self.rows * self.columns);
                for chunk in self.bytes.chunks_exact(2) {
                    values.push(Bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                Ok(Weight::BF16(values))
            }
            GgmlType::Q8_0 => match try_q8_0_to_q8_matrix(&self) {
                Some(q8) => Ok(Weight::Q8(q8)),
                None => Ok(Weight::Gguf(self)),
            },
            _ => Ok(Weight::Gguf(self)),
        }
    }

    /// 将同一列宽的两个 `GgufMatrix` 按行拼接（要求量化类型与列数一致）。
    pub fn concat_rows(a: &Self, b: &Self) -> std::result::Result<Self, String> {
        if a.ty != b.ty || a.columns != b.columns {
            return Err(format!(
                "无法拼接不同类型的 GGUF 矩阵：{}×{} vs {}×{}",
                a.ty.name(),
                a.columns,
                b.ty.name(),
                b.columns
            ));
        }
        let mut bytes = Vec::with_capacity(a.bytes.len() + b.bytes.len());
        bytes.extend_from_slice(&a.bytes);
        bytes.extend_from_slice(&b.bytes);
        Self::new(a.ty, a.rows + b.rows, a.columns, bytes).map_err(|e| e.to_string())
    }
}

/// 将 GGUF `Q8_0`（块长 32，f16 scale + 32 i8）无损转换为 [`Q8Matrix`]（块长 32，f32 scale + 32 i8）。
/// 若遇非标准 `-128` 量化码或非有限缩放系数，返回 `None` 以回退 `Weight::Gguf` 精确路径。
fn try_q8_0_to_q8_matrix(matrix: &GgufMatrix) -> Option<Q8Matrix> {
    if matrix.ty != GgmlType::Q8_0 || matrix.columns % 32 != 0 {
        return None;
    }
    let blocks_per_row = matrix.columns / 32;
    let total_bytes = q8_matrix_bytes(matrix.rows, matrix.columns, 32)?;
    let scales_bytes = matrix.rows * blocks_per_row * 4;
    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).ok()?;
    out.resize(total_bytes, 0);

    let (scales_dst, codes_dst) = out.split_at_mut(scales_bytes);
    for row in 0..matrix.rows {
        let src_row = &matrix.bytes[row * matrix.row_bytes..(row + 1) * matrix.row_bytes];
        for b in 0..blocks_per_row {
            let blk = &src_row[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            if !d.is_finite() {
                return None;
            }
            let qs = &blk[2..34];
            if qs.contains(&0x80) {
                return None;
            }
            let s_off = (row * blocks_per_row + b) * 4;
            scales_dst[s_off..s_off + 4].copy_from_slice(&d.to_le_bytes());
            let c_off = (row * blocks_per_row + b) * 32;
            codes_dst[c_off..c_off + 32].copy_from_slice(qs);
        }
    }
    Q8Matrix::new(matrix.rows, matrix.columns, 32, out).ok()
}

/// 单文件或多分片 GGUF 模型视图。
pub struct Gguf {
    path: PathBuf,
    shards: Vec<Arc<dyn Storage>>,
    metadata: HashMap<String, MetaValue>,
    tensors: HashMap<String, TensorInfo>,
}

impl Gguf {
    /// 打开单个 `.gguf` 文件、分片中任意一片（自动发现并按序装载全部 `00001..N` 分片）
    /// 或仅含 `.gguf` 文件的目录。
    pub fn open(path: &Path) -> std::result::Result<Self, String> {
        let shard_paths = discover_gguf_shards(path)?;
        let mut storages: Vec<Arc<dyn Storage>> = Vec::with_capacity(shard_paths.len());
        for shard_path in &shard_paths {
            storages.push(Arc::new(FileStorage::open(shard_path)?));
        }
        Self::from_storages(path.to_path_buf(), storages)
    }

    /// 从单个 [`Storage`] 打开（支持 WASM 与内存测试）。
    pub fn from_storage(storage: Arc<dyn Storage>) -> std::result::Result<Self, String> {
        let path = storage.name().to_path_buf();
        Self::from_storages(path, vec![storage])
    }

    /// 从按序排列的分片 [`Storage`] 列表打开。
    pub fn from_storages(
        path: PathBuf,
        shards: Vec<Arc<dyn Storage>>,
    ) -> std::result::Result<Self, String> {
        if shards.is_empty() {
            return Err("GGUF 分片列表不能为空".into());
        }
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        for (shard_idx, storage) in shards.iter().enumerate() {
            parse_shard_header(
                storage.as_ref(),
                shard_idx,
                shard_idx == 0,
                &mut metadata,
                &mut tensors,
            )?;
        }
        Ok(Self {
            path,
            shards,
            metadata,
            tensors,
        })
    }

    /// 检查给定字节前缀是否为 GGUF 魔数。
    pub fn is_magic(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && &bytes[..4] == GGUF_MAGIC
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn metadata(&self) -> &HashMap<String, MetaValue> {
        &self.metadata
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.meta("general.architecture")
            .and_then(MetaValue::as_str)
    }

    pub fn meta_u64(&self, key: &str) -> std::result::Result<u64, String> {
        self.meta(key)
            .and_then(MetaValue::as_u64)
            .ok_or_else(|| format!("GGUF 缺少整数元数据 {key}"))
    }

    pub fn meta_usize(&self, key: &str) -> std::result::Result<usize, String> {
        self.meta(key)
            .and_then(MetaValue::as_usize)
            .ok_or_else(|| format!("GGUF 缺少整数元数据 {key}"))
    }

    pub fn meta_f32(&self, key: &str) -> std::result::Result<f32, String> {
        self.meta(key)
            .and_then(MetaValue::as_f32)
            .ok_or_else(|| format!("GGUF 缺少浮点元数据 {key}"))
    }

    pub fn meta_f64(&self, key: &str) -> std::result::Result<f64, String> {
        self.meta(key)
            .and_then(MetaValue::as_f64)
            .ok_or_else(|| format!("GGUF 缺少浮点元数据 {key}"))
    }

    pub fn meta_str(&self, key: &str) -> std::result::Result<&str, String> {
        self.meta(key)
            .and_then(MetaValue::as_str)
            .ok_or_else(|| format!("GGUF 缺少字符串元数据 {key}"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> std::result::Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("GGUF {} 中缺少张量 {name}", self.path.display()))
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// 读取整个张量并反量化为行主序 `f32`（适用于 1D 归一化、卷积核与小路由权重）。
    pub fn read_tensor_f32(&self, name: &str) -> std::result::Result<Vec<f32>, String> {
        let info = self.tensor_info(name)?;
        let raw = self.shards[info.shard].read_vec(info.offset, info.byte_size)?;
        let ne0 = *info.dims.first().unwrap_or(&0);
        let row_bytes = info
            .ty
            .row_bytes(ne0)
            .ok_or_else(|| format!("张量 {name} 的最内维 {ne0} 无法整除块长"))?;
        let n_rows: usize = info.dims[1..].iter().product();
        let total = ne0
            .checked_mul(n_rows)
            .ok_or_else(|| format!("张量 {name} 元素数溢出"))?;
        let mut out = vec![0.0_f32; total];
        for r in 0..n_rows {
            let src = &raw[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * ne0..(r + 1) * ne0];
            dequantize_row(info.ty, src, dst);
        }
        Ok(out)
    }

    /// 按行直接从底层存储读取并反量化单行（零全张量内存分配，用于 PLE 与超大词表按需查表）。
    pub fn read_row_f32(
        &self,
        name: &str,
        row: usize,
        dst: &mut [f32],
    ) -> std::result::Result<(), String> {
        let info = self.tensor_info(name)?;
        if info.dims.len() < 2 {
            return Err(format!("张量 {name} 维度 {:?} 不足二维", info.dims));
        }
        let cols = info.dims[0];
        let total_rows: usize = info.dims[1..].iter().product();
        if row >= total_rows {
            return Err(format!("张量 {name} 行号 {row} 越界（共 {total_rows} 行）"));
        }
        if dst.len() != cols {
            return Err(format!(
                "张量 {name} 行宽 {cols} 与目标缓冲区 {} 不符",
                dst.len()
            ));
        }
        let row_bytes = info
            .ty
            .row_bytes(cols)
            .ok_or_else(|| format!("张量 {name} 行宽无法整除块长"))?;
        let row_offset = info
            .offset
            .checked_add((row as u64).saturating_mul(row_bytes as u64))
            .ok_or_else(|| format!("张量 {name} 行偏移溢出"))?;
        let mut buf = vec![0u8; row_bytes];
        self.shards[info.shard].read_at(row_offset, &mut buf)?;
        dequantize_row(info.ty, &buf, dst);
        Ok(())
    }

    /// 以原生压缩格式读取二维矩阵（GGUF `[ne0=cols, ne1=rows]` -> 逻辑 `rows × cols`）。
    /// 一维张量 `[ne0]` 按 `1 × ne0` 矩阵处理（如 `ffn_gate_inp_shexp.weight`）。
    pub fn read_matrix(&self, name: &str) -> std::result::Result<GgufMatrix, String> {
        let info = self.tensor_info(name)?;
        let (cols, rows) = match info.dims.as_slice() {
            [c] => (*c, 1usize),
            [c, r] => (*c, *r),
            other => {
                return Err(format!("张量 {name} 的形状 {other:?} 不是一维或二维矩阵"));
            }
        };
        let bytes = self.shards[info.shard].read_vec(info.offset, info.byte_size)?;
        GgufMatrix::new(info.ty, rows, cols, bytes).map_err(|e| format!("{name}：{e}"))
    }

    /// 零解压按行切片读取二维矩阵的 `[row_start, row_start + row_count)` 行（用于拆分融合权重）。
    pub fn read_matrix_rows(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> std::result::Result<GgufMatrix, String> {
        let info = self.tensor_info(name)?;
        let [cols, total_rows] = info.dims[..] else {
            return Err(format!("张量 {name} 的形状 {:?} 不是二维矩阵", info.dims));
        };
        if row_start.saturating_add(row_count) > total_rows {
            return Err(format!(
                "张量 {name} 行切片 {row_start}..{} 超出总行数 {total_rows}",
                row_start + row_count
            ));
        }
        let row_bytes = info
            .ty
            .row_bytes(cols)
            .ok_or_else(|| format!("张量 {name} 列宽 {cols} 无法整除块长"))?;
        let byte_start = info
            .offset
            .checked_add((row_start as u64).saturating_mul(row_bytes as u64))
            .ok_or_else(|| format!("张量 {name} 切片偏移溢出"))?;
        let byte_len = row_count
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("张量 {name} 切片字节长度溢出"))?;
        let bytes = self.shards[info.shard].read_vec(byte_start, byte_len)?;
        GgufMatrix::new(info.ty, row_count, cols, bytes).map_err(|e| format!("{name}：{e}"))
    }

    /// 从 3D 专家张量 `[ne0=in_cols, ne1=out_rows, ne2=n_experts]` 直接按专家下标读取单个二维压缩矩阵。
    pub fn read_expert_slice(
        &self,
        name: &str,
        expert: usize,
    ) -> std::result::Result<GgufMatrix, String> {
        let info = self.tensor_info(name)?;
        let [cols, rows, num_experts] = info.dims[..] else {
            return Err(format!("专家张量 {name} 的形状 {:?} 不是三维", info.dims));
        };
        if expert >= num_experts {
            return Err(format!(
                "专家编号 {expert} 超出张量 {name} 的专家数 {num_experts}"
            ));
        }
        let row_bytes = info
            .ty
            .row_bytes(cols)
            .ok_or_else(|| format!("专家张量 {name} 列宽 {cols} 无法整除块长"))?;
        let slice_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("专家张量 {name} 单专家字节数溢出"))?;
        let offset = info
            .offset
            .checked_add((expert as u64).saturating_mul(slice_bytes as u64))
            .ok_or_else(|| format!("专家张量 {name} 偏移溢出"))?;
        let bytes = self.shards[info.shard].read_vec(offset, slice_bytes)?;
        GgufMatrix::new(info.ty, rows, cols, bytes).map_err(|e| format!("{name}[{expert}]：{e}"))
    }

    /// 直接读取二维矩阵并自动转为最优 [`Weight`]（`F32`/`BF16`/`Q8`/`Gguf`）。
    pub fn read_weight(&self, name: &str) -> std::result::Result<(Weight, usize, usize), String> {
        let mat = self.read_matrix(name)?;
        let (rows, cols) = (mat.rows, mat.columns);
        Ok((mat.into_optimal_weight()?, rows, cols))
    }

    /// 零解压按行切片读取二维矩阵并自动转为最优 [`Weight`]。
    pub fn read_weight_rows(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> std::result::Result<(Weight, usize, usize), String> {
        let mat = self.read_matrix_rows(name, row_start, row_count)?;
        let (rows, cols) = (mat.rows, mat.columns);
        Ok((mat.into_optimal_weight()?, rows, cols))
    }
}

/// 发现单个或多分片 GGUF 路径（支持 `foo-00001-of-00002.gguf` 与目录自动扫描）。
pub fn discover_gguf_shards(path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("读取目录 {} 失败：{e}", path.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("目录 {} 中没有 .gguf 文件", path.display()));
        }
        // 若目录中含分片序列（如 *-00001-of-00002.gguf），取第一片并展开完整序列。
        if let Some(first_split) = files
            .iter()
            .find(|p| parse_split_pattern(p).is_some_and(|(_, idx, _)| idx == 1))
        {
            return expand_split_siblings(first_split);
        }
        return Ok(vec![files.remove(0)]);
    }
    if !path.is_file() {
        return Err(format!("找不到 GGUF 文件 {}", path.display()));
    }
    if parse_split_pattern(path).is_some() {
        return expand_split_siblings(path);
    }
    Ok(vec![path.to_path_buf()])
}

/// 解析 `<prefix>-<index>-of-<total>.gguf` 分片命名模式（1-based index）。
fn parse_split_pattern(path: &Path) -> Option<(String, usize, usize)> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    let (left, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, index_str) = left.rsplit_once('-')?;
    if total_str.is_empty()
        || index_str.is_empty()
        || !total_str.bytes().all(|b| b.is_ascii_digit())
        || !index_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let total: usize = total_str.parse().ok()?;
    let index: usize = index_str.parse().ok()?;
    if total < 2 || index == 0 || index > total {
        return None;
    }
    Some((prefix.to_string(), index, total))
}

fn expand_split_siblings(path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
    let (prefix, _, total) = parse_split_pattern(path)
        .ok_or_else(|| format!("{} 不是有效的分片 GGUF 文件名", path.display()))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))
        .unwrap_or(name);
    let digits = stem.rsplit_once("-of-").map(|(_, t)| t.len()).unwrap_or(5);
    let mut shards = Vec::with_capacity(total);
    for idx in 1..=total {
        let candidate = parent.join(format!("{prefix}-{idx:0digits$}-of-{total:0digits$}.gguf"));
        if !candidate.is_file() {
            return Err(format!(
                "分片 GGUF 缺少第 {idx}/{total} 片：{}",
                candidate.display()
            ));
        }
        shards.push(candidate);
    }
    Ok(shards)
}

/// 缓冲顺序读取器：用较少的 `Storage::read_at` 调用解析整个 GGUF 头部（即使含 25 万词表也只需几毫秒）。
struct HeaderReader<'a> {
    storage: &'a dyn Storage,
    buf: Vec<u8>,
    buf_base: u64,
    pos: u64,
}

impl<'a> HeaderReader<'a> {
    fn new(storage: &'a dyn Storage) -> Self {
        Self {
            storage,
            buf: Vec::new(),
            buf_base: 0,
            pos: 0,
        }
    }

    fn ensure(&mut self, needed: usize) -> std::result::Result<(), String> {
        let end = self
            .pos
            .checked_add(needed as u64)
            .ok_or_else(|| "GGUF 头部偏移溢出".to_string())?;
        if end > self.storage.len() {
            return Err(format!(
                "{}：GGUF 头部被截断（需要到 {end}，总长 {}）",
                self.storage.name().display(),
                self.storage.len()
            ));
        }
        let buf_end = self.buf_base + self.buf.len() as u64;
        if self.pos >= self.buf_base && end <= buf_end {
            return Ok(());
        }
        let chunk = needed
            .max(256 * 1024)
            .min((self.storage.len() - self.pos) as usize);
        self.buf.resize(chunk, 0);
        self.storage.read_at(self.pos, &mut self.buf)?;
        self.buf_base = self.pos;
        Ok(())
    }

    fn read_exact(&mut self, len: usize) -> std::result::Result<&[u8], String> {
        self.ensure(len)?;
        let start = (self.pos - self.buf_base) as usize;
        self.pos += len as u64;
        Ok(&self.buf[start..start + len])
    }

    fn read_u8(&mut self) -> std::result::Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> std::result::Result<u16, String> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> std::result::Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> std::result::Result<u64, String> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> std::result::Result<String, String> {
        let len =
            usize::try_from(self.read_u64()?).map_err(|_| "GGUF 字符串长度溢出".to_string())?;
        let bytes = self.read_exact(len)?.to_vec();
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn read_value(&mut self, vtype: u32) -> std::result::Result<MetaValue, String> {
        match vtype {
            0 => Ok(MetaValue::U8(self.read_u8()?)),
            1 => Ok(MetaValue::I8(self.read_u8()? as i8)),
            2 => Ok(MetaValue::U16(self.read_u16()?)),
            3 => Ok(MetaValue::I16(self.read_u16()? as i16)),
            4 => Ok(MetaValue::U32(self.read_u32()?)),
            5 => Ok(MetaValue::I32(self.read_u32()? as i32)),
            6 => Ok(MetaValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(MetaValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetaValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| "GGUF 数组长度溢出".to_string())?;
                let mut items = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    items.push(self.read_value(elem_type)?);
                }
                Ok(MetaValue::Array(items))
            }
            10 => Ok(MetaValue::U64(self.read_u64()?)),
            11 => Ok(MetaValue::I64(self.read_u64()? as i64)),
            12 => Ok(MetaValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(format!("不支持的 GGUF 元数据类型 {other}")),
        }
    }
}

fn parse_shard_header(
    storage: &dyn Storage,
    shard_idx: usize,
    merge_meta: bool,
    metadata: &mut HashMap<String, MetaValue>,
    tensors: &mut HashMap<String, TensorInfo>,
) -> std::result::Result<(), String> {
    let mut reader = HeaderReader::new(storage);
    let magic = reader.read_exact(4)?;
    if magic != GGUF_MAGIC {
        return Err(format!("{} 不是 GGUF 文件", storage.name().display()));
    }
    let version = reader.read_u32()?;
    if version != 2 && version != 3 {
        return Err(format!(
            "{} 的 GGUF 版本 {version} 不受支持（仅支持 v2/v3）",
            storage.name().display()
        ));
    }
    let tensor_count =
        usize::try_from(reader.read_u64()?).map_err(|_| "GGUF 张量数量溢出".to_string())?;
    let kv_count =
        usize::try_from(reader.read_u64()?).map_err(|_| "GGUF 元数据数量溢出".to_string())?;

    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = reader.read_string()?;
        let vtype = reader.read_u32()?;
        let val = reader.read_value(vtype)?;
        if key == "general.alignment"
            && let Some(a) = val.as_u64()
            && a > 0
        {
            alignment = a;
        }
        if merge_meta || !metadata.contains_key(&key) {
            metadata.insert(key, val);
        }
    }

    let mut pending = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = reader.read_string()?;
        let ndim = reader.read_u32()? as usize;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let d =
                usize::try_from(reader.read_u64()?).map_err(|_| format!("张量 {name} 维度溢出"))?;
            dims.push(d);
        }
        let ty = GgmlType::from_u32(reader.read_u32()?)?;
        let rel_offset = reader.read_u64()?;
        let byte_size = ty
            .tensor_bytes(&dims)
            .ok_or_else(|| format!("张量 {name} 的形状 {dims:?} 与类型 {} 不兼容", ty.name()))?;
        pending.push((name, dims, ty, rel_offset, byte_size));
    }

    let data_offset = reader.pos.div_ceil(alignment) * alignment;
    for (name, dims, ty, rel_offset, byte_size) in pending {
        let abs_offset = data_offset
            .checked_add(rel_offset)
            .ok_or_else(|| format!("张量 {name} 数据偏移溢出"))?;
        tensors.insert(
            name.clone(),
            TensorInfo {
                name,
                dims,
                ty,
                shard: shard_idx,
                offset: abs_offset,
                byte_size,
            },
        );
    }
    Ok(())
}

// ============================================================================
// 精确 GGML 分块反量化与直接点积核（与 ggml-quants.c 逐项对齐，零堆分配）
// ============================================================================

#[inline(always)]
fn read_le_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline(always)]
fn read_le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[inline]
fn unpack_q3_k_scales(scales: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = read_le_u32(scales, 0);
    let a1 = read_le_u32(scales, 4);
    let tmp = read_le_u32(scales, 8);
    let w0 = (a0 & KMASK2) | ((tmp & KMASK1) << 4);
    let w1 = (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let w2 = ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let w3 = ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    let mut out = [0i8; 16];
    for (idx, word) in [w0, w1, w2, w3].into_iter().enumerate() {
        let bytes = word.to_le_bytes();
        for k in 0..4 {
            out[idx * 4 + k] = (bytes[k] as i32 - 32) as i8;
        }
    }
    out
}

/// 将一行 GGML 编码字节反量化为 `f32`（`dst.len()` 必须是块长的整数倍）。
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    let bs = ty.block_size();
    let tb = ty.type_bytes();
    debug_assert_eq!(dst.len() % bs, 0);
    debug_assert_eq!(src.len(), (dst.len() / bs) * tb);

    match ty {
        GgmlType::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::BF16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = Bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    out[j] = ((b & 0x0f) as i32 - 8) as f32 * d;
                    out[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk, out) in src.chunks_exact(20).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let m = f16_to_f32(read_le_u16(blk, 2));
                let qs = &blk[4..20];
                for j in 0..16 {
                    let b = qs[j];
                    out[j] = (b & 0x0f) as f32 * d + m;
                    out[j + 16] = (b >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, out) in src.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qh = read_le_u32(blk, 2);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let b = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    out[j] = (((b & 0x0f) as u32 | xh0) as i32 - 16) as f32 * d;
                    out[j + 16] = (((b >> 4) as u32 | xh1) as i32 - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (blk, out) in src.chunks_exact(24).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let m = f16_to_f32(read_le_u16(blk, 2));
                let qh = read_le_u32(blk, 4);
                let qs = &blk[8..24];
                for j in 0..16 {
                    let b = qs[j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    out[j] = ((b & 0x0f) as u32 | xh0) as f32 * d + m;
                    out[j + 16] = ((b >> 4) as u32 | xh1) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk, out) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..34];
                for j in 0..32 {
                    out[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q2K => {
            for (blk, out) in src.chunks_exact(84).zip(dst.chunks_exact_mut(256)) {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(read_le_u16(blk, 80));
                let dmin = f16_to_f32(read_le_u16(blk, 82));
                let mut is = 0usize;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for shift in [0u32, 2, 4, 6] {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * f32::from(sc & 0x0f);
                        let ml = dmin * f32::from(sc >> 4);
                        for &qb in &q[..16] {
                            out[y] = dl * f32::from((qb >> shift) & 3) - ml;
                            y += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * f32::from(sc & 0x0f);
                        let ml = dmin * f32::from(sc >> 4);
                        for &qb in &q[16..32] {
                            out[y] = dl * f32::from((qb >> shift) & 3) - ml;
                            y += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (blk, out) in src.chunks_exact(110).zip(dst.chunks_exact_mut(256)) {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let scales = unpack_q3_k_scales(&blk[96..108]);
                let d = f16_to_f32(read_le_u16(blk, 108));
                let mut is = 0usize;
                let mut m = 1u8;
                let mut y = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    for shift in [0u32, 2, 4, 6] {
                        let dl = d * f32::from(scales[is]);
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l] >> shift) & 3) as i32;
                            let hi = if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * (low - hi) as f32;
                            y += 1;
                        }
                        let dl = d * f32::from(scales[is]);
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l + 16] >> shift) & 3) as i32;
                            let hi = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * (low - hi) as f32;
                            y += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (blk, out) in src.chunks_exact(144).zip(dst.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let dmin = f16_to_f32(read_le_u16(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for g in 0..4 {
                    let q = &qs[g * 32..(g + 1) * 32];
                    let (sc0, m0) = get_scale_min_k4(g * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
                    let d1 = d * f32::from(sc0);
                    let min1 = dmin * f32::from(m0);
                    let d2 = d * f32::from(sc1);
                    let min2 = dmin * f32::from(m1);
                    let base = g * 64;
                    for l in 0..32 {
                        let b = q[l];
                        out[base + l] = d1 * f32::from(b & 0x0f) - min1;
                        out[base + 32 + l] = d2 * f32::from(b >> 4) - min2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (blk, out) in src.chunks_exact(176).zip(dst.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let dmin = f16_to_f32(read_le_u16(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for g in 0..4 {
                    let q = &qs[g * 32..(g + 1) * 32];
                    let (sc0, m0) = get_scale_min_k4(g * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
                    let d1 = d * f32::from(sc0);
                    let min1 = dmin * f32::from(m0);
                    let d2 = d * f32::from(sc1);
                    let min2 = dmin * f32::from(m1);
                    let base = g * 64;
                    for l in 0..32 {
                        let b = q[l];
                        let h = qh[l];
                        let q0 = (b & 0x0f) + if (h & u1) != 0 { 16 } else { 0 };
                        let q1 = (b >> 4) + if (h & u2) != 0 { 16 } else { 0 };
                        out[base + l] = d1 * f32::from(q0) - min1;
                        out[base + 32 + l] = d2 * f32::from(q1) - min2;
                    }
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, out) in src.chunks_exact(210).zip(dst.chunks_exact_mut(256)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_to_f32(read_le_u16(blk, 208));
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let base = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[base + l] = d * f32::from(sc_h[is] as i8) * q1 as f32;
                        out[base + l + 32] = d * f32::from(sc_h[is + 2] as i8) * q2 as f32;
                        out[base + l + 64] = d * f32::from(sc_h[is + 4] as i8) * q3 as f32;
                        out[base + l + 96] = d * f32::from(sc_h[is + 6] as i8) * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    out[j] = d * f32::from(KVALUES_IQ4NL[(b & 0x0f) as usize]);
                    out[j + 16] = d * f32::from(KVALUES_IQ4NL[(b >> 4) as usize]);
                }
            }
        }
        GgmlType::IQ4XS => {
            for (blk, out) in src.chunks_exact(136).zip(dst.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let scales_h = read_le_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
                    let ls_hi = ((scales_h >> (2 * ib)) & 3) as u8;
                    let ls = i32::from(ls_lo | (ls_hi << 4));
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let base = ib * 32;
                    for j in 0..16 {
                        let b = q[j];
                        out[base + j] = dl * f32::from(KVALUES_IQ4NL[(b & 0x0f) as usize]);
                        out[base + j + 16] = dl * f32::from(KVALUES_IQ4NL[(b >> 4) as usize]);
                    }
                }
            }
        }
    }
}

/// 融合按块点积：直接将压缩行与输入向量 `x` 做内积，避免中间解压分配与额外带宽。
#[inline]
pub fn dot_row(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    match ty {
        GgmlType::F32 => {
            let mut sum = 0.0_f32;
            for (chunk, &xv) in src.chunks_exact(4).zip(x.iter()) {
                sum += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0_f32;
            for (chunk, &xv) in src.chunks_exact(2).zip(x.iter()) {
                sum += f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) * xv;
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0_f32;
            for (chunk, &xv) in src.chunks_exact(2).zip(x.iter()) {
                sum += Bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32() * xv;
            }
            sum
        }
        GgmlType::Q4_0 => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { dot_row_q4_0_avx2(src, x) };
            }
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..18];
                let mut acc = 0.0_f32;
                for j in 0..16 {
                    let b = qs[j];
                    acc += ((b & 0x0f) as i32 - 8) as f32 * xb[j];
                    acc += ((b >> 4) as i32 - 8) as f32 * xb[j + 16];
                }
                sum += d * acc;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..34];
                let mut acc = 0.0_f32;
                for j in 0..32 {
                    acc += f32::from(qs[j] as i8) * xb[j];
                }
                sum += d * acc;
            }
            sum
        }
        GgmlType::Q4K => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { dot_row_q4_k_avx2(src, x) };
            }
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(144).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let dmin = f16_to_f32(read_le_u16(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for g in 0..4 {
                    let q = &qs[g * 32..(g + 1) * 32];
                    let (sc0, m0) = get_scale_min_k4(g * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
                    let d1 = d * f32::from(sc0);
                    let min1 = dmin * f32::from(m0);
                    let d2 = d * f32::from(sc1);
                    let min2 = dmin * f32::from(m1);
                    let x0 = &xb[g * 64..g * 64 + 32];
                    let x1 = &xb[g * 64 + 32..g * 64 + 64];
                    let (mut qsum0, mut xsum0, mut qsum1, mut xsum1) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    for l in 0..32 {
                        let b = q[l];
                        qsum0 += f32::from(b & 0x0f) * x0[l];
                        xsum0 += x0[l];
                        qsum1 += f32::from(b >> 4) * x1[l];
                        xsum1 += x1[l];
                    }
                    sum += d1 * qsum0 - min1 * xsum0 + d2 * qsum1 - min2 * xsum1;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { dot_row_q5_k_avx2(src, x) };
            }
            let mut tmp = [0.0_f32; 256];
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(176).zip(x.chunks_exact(256)) {
                dequantize_row(GgmlType::Q5K, blk, &mut tmp);
                for i in 0..256 {
                    sum += tmp[i] * xb[i];
                }
            }
            sum
        }
        GgmlType::Q6K => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { dot_row_q6_k_avx2(src, x) };
            }
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_to_f32(read_le_u16(blk, 208));
                let mut block_acc = 0.0_f32;
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let base = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                        block_acc += f32::from(sc_h[is] as i8) * (q1 as f32 * xb[base + l])
                            + f32::from(sc_h[is + 2] as i8) * (q2 as f32 * xb[base + l + 32])
                            + f32::from(sc_h[is + 4] as i8) * (q3 as f32 * xb[base + l + 64])
                            + f32::from(sc_h[is + 6] as i8) * (q4 as f32 * xb[base + l + 96]);
                    }
                }
                sum += d * block_acc;
            }
            sum
        }
        GgmlType::IQ4NL => {
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let qs = &blk[2..18];
                let mut acc = 0.0_f32;
                for j in 0..16 {
                    let b = qs[j];
                    acc += f32::from(KVALUES_IQ4NL[(b & 0x0f) as usize]) * xb[j];
                    acc += f32::from(KVALUES_IQ4NL[(b >> 4) as usize]) * xb[j + 16];
                }
                sum += d * acc;
            }
            sum
        }
        _ => {
            // 其余格式（Q4_1 / Q5_0 / Q5_1 / Q2_K / Q3_K / Q5_K / IQ4_XS）按单块栈缓冲反量化后点积。
            let bs = ty.block_size();
            let tb = ty.type_bytes();
            let mut tmp = [0.0_f32; 256];
            let mut sum = 0.0_f32;
            for (blk, xb) in src.chunks_exact(tb).zip(x.chunks_exact(bs)) {
                dequantize_row(ty, blk, &mut tmp[..bs]);
                for i in 0..bs {
                    sum += tmp[i] * xb[i];
                }
            }
            sum
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let s32 = _mm_add_ss(s64, _mm_movehl_ps(s64, s64));
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_q4_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut total = _mm256_setzero_ps();

    for (blk, xb) in src.chunks_exact(144).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(read_le_u16(blk, 0));
        let dmin = f16_to_f32(read_le_u16(blk, 2));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(g * 2, scales);
            let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = _mm256_set1_ps(d * f32::from(sc0));
            let min1 = _mm256_set1_ps(dmin * f32::from(m0));
            let d2 = _mm256_set1_ps(d * f32::from(sc1));
            let min2 = _mm256_set1_ps(dmin * f32::from(m1));

            unsafe {
                let qv = _mm256_loadu_si256(qs.as_ptr().add(g * 32).cast::<__m256i>());
                let lo = _mm256_and_si256(qv, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_0f);

                let lo_a = _mm256_castsi256_si128(lo);
                let lo_b = _mm256_extracti128_si256::<1>(lo);
                let hi_a = _mm256_castsi256_si128(hi);
                let hi_b = _mm256_extracti128_si256::<1>(hi);

                let xp0 = xb.as_ptr().add(g * 64);
                let xp1 = xp0.add(32);

                let mut qsum0 = _mm256_setzero_ps();
                let mut xsum0 = _mm256_setzero_ps();
                let mut qsum1 = _mm256_setzero_ps();
                let mut xsum1 = _mm256_setzero_ps();

                let lo_chunks = [
                    lo_a,
                    _mm_srli_si128::<8>(lo_a),
                    lo_b,
                    _mm_srli_si128::<8>(lo_b),
                ];
                let hi_chunks = [
                    hi_a,
                    _mm_srli_si128::<8>(hi_a),
                    hi_b,
                    _mm_srli_si128::<8>(hi_b),
                ];
                for c in 0..4 {
                    let x0 = _mm256_loadu_ps(xp0.add(c * 8));
                    let x1 = _mm256_loadu_ps(xp1.add(c * 8));
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_chunks[c]));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_chunks[c]));
                    qsum0 = _mm256_add_ps(qsum0, _mm256_mul_ps(f0, x0));
                    xsum0 = _mm256_add_ps(xsum0, x0);
                    qsum1 = _mm256_add_ps(qsum1, _mm256_mul_ps(f1, x1));
                    xsum1 = _mm256_add_ps(xsum1, x1);
                }

                let t0 = _mm256_sub_ps(_mm256_mul_ps(d1, qsum0), _mm256_mul_ps(min1, xsum0));
                let t1 = _mm256_sub_ps(_mm256_mul_ps(d2, qsum1), _mm256_mul_ps(min2, xsum1));
                total = _mm256_add_ps(total, _mm256_add_ps(t0, t1));
            }
        }
    }
    unsafe { hsum256_ps(total) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_q4_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0f);
    let eight = _mm256_set1_epi32(8);
    let mut total = _mm256_setzero_ps();

    for (blk, xb) in src.chunks_exact(18).zip(x.chunks_exact(32)) {
        let d = _mm256_set1_ps(f16_to_f32(read_le_u16(blk, 0)));
        unsafe {
            let qv = _mm_loadu_si128(blk.as_ptr().add(2).cast::<__m128i>());
            let lo = _mm_and_si128(qv, mask_0f);
            let hi = _mm_and_si128(_mm_srli_epi16(qv, 4), mask_0f);
            let xp = xb.as_ptr();

            let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
            let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)),
                eight,
            ));
            let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
            let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)),
                eight,
            ));

            let mut acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(q1, _mm256_loadu_ps(xp.add(8))));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16))));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(q3, _mm256_loadu_ps(xp.add(24))));
            total = _mm256_add_ps(total, _mm256_mul_ps(d, acc));
        }
    }
    unsafe { hsum256_ps(total) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_q5_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let sixteen = _mm256_set1_epi8(16);
    let mut total = _mm256_setzero_ps();

    for (blk, xb) in src.chunks_exact(176).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(read_le_u16(blk, 0));
        let dmin = f16_to_f32(read_le_u16(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let qhv = unsafe { _mm256_loadu_si256(qh.as_ptr().cast::<__m256i>()) };
        let mut u1 = 1u8;
        let mut u2 = 2u8;

        for g in 0..4 {
            let (sc0, m0) = get_scale_min_k4(g * 2, scales);
            let (sc1, m1) = get_scale_min_k4(g * 2 + 1, scales);
            let d1 = _mm256_set1_ps(d * f32::from(sc0));
            let min1 = _mm256_set1_ps(dmin * f32::from(m0));
            let d2 = _mm256_set1_ps(d * f32::from(sc1));
            let min2 = _mm256_set1_ps(dmin * f32::from(m1));
            let b1 = _mm256_set1_epi8(u1 as i8);
            let b2 = _mm256_set1_epi8(u2 as i8);
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);

            unsafe {
                let qv = _mm256_loadu_si256(qs.as_ptr().add(g * 32).cast::<__m256i>());
                let h0 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, b1), b1), sixteen);
                let h1 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qhv, b2), b2), sixteen);
                let lo = _mm256_add_epi8(_mm256_and_si256(qv, mask_0f), h0);
                let hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_0f), h1);

                let lo_a = _mm256_castsi256_si128(lo);
                let lo_b = _mm256_extracti128_si256::<1>(lo);
                let hi_a = _mm256_castsi256_si128(hi);
                let hi_b = _mm256_extracti128_si256::<1>(hi);

                let xp0 = xb.as_ptr().add(g * 64);
                let xp1 = xp0.add(32);

                let mut qsum0 = _mm256_setzero_ps();
                let mut xsum0 = _mm256_setzero_ps();
                let mut qsum1 = _mm256_setzero_ps();
                let mut xsum1 = _mm256_setzero_ps();

                let lo_chunks = [
                    lo_a,
                    _mm_srli_si128::<8>(lo_a),
                    lo_b,
                    _mm_srli_si128::<8>(lo_b),
                ];
                let hi_chunks = [
                    hi_a,
                    _mm_srli_si128::<8>(hi_a),
                    hi_b,
                    _mm_srli_si128::<8>(hi_b),
                ];
                for c in 0..4 {
                    let x0 = _mm256_loadu_ps(xp0.add(c * 8));
                    let x1 = _mm256_loadu_ps(xp1.add(c * 8));
                    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_chunks[c]));
                    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_chunks[c]));
                    qsum0 = _mm256_add_ps(qsum0, _mm256_mul_ps(f0, x0));
                    xsum0 = _mm256_add_ps(xsum0, x0);
                    qsum1 = _mm256_add_ps(qsum1, _mm256_mul_ps(f1, x1));
                    xsum1 = _mm256_add_ps(xsum1, x1);
                }

                let t0 = _mm256_sub_ps(_mm256_mul_ps(d1, qsum0), _mm256_mul_ps(min1, xsum0));
                let t1 = _mm256_sub_ps(_mm256_mul_ps(d2, qsum1), _mm256_mul_ps(min2, xsum1));
                total = _mm256_add_ps(total, _mm256_add_ps(t0, t1));
            }
        }
    }
    unsafe { hsum256_ps(total) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_q6_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0f);
    let mask_03 = _mm_set1_epi8(0x03);
    let thirty_two = _mm256_set1_epi32(32);
    let mut total = _mm256_setzero_ps();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot16(q16: __m128i, xp: *const f32, scale: f32, thirty_two: __m256i) -> __m256 {
        unsafe {
            let q_lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q16), thirty_two));
            let q_hi = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q16)),
                thirty_two,
            ));
            let p0 = _mm256_mul_ps(q_lo, _mm256_loadu_ps(xp));
            let p1 = _mm256_mul_ps(q_hi, _mm256_loadu_ps(xp.add(8)));
            _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_add_ps(p0, p1))
        }
    }

    for (blk, xb) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(read_le_u16(blk, 208));
        let mut block_acc = _mm256_setzero_ps();

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let base = half * 128;

            for is in 0..2 {
                let off = is * 16;
                unsafe {
                    let ql0 = _mm_loadu_si128(ql_h.as_ptr().add(off).cast::<__m128i>());
                    let ql1 = _mm_loadu_si128(ql_h.as_ptr().add(32 + off).cast::<__m128i>());
                    let qh0 = _mm_loadu_si128(qh_h.as_ptr().add(off).cast::<__m128i>());

                    let h1 = _mm_slli_epi16(_mm_and_si128(qh0, mask_03), 4);
                    let h2 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 2), mask_03), 4);
                    let h3 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 4), mask_03), 4);
                    let h4 = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 6), mask_03), 4);

                    let q1 = _mm_or_si128(_mm_and_si128(ql0, mask_0f), h1);
                    let q2 = _mm_or_si128(_mm_and_si128(ql1, mask_0f), h2);
                    let q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask_0f), h3);
                    let q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask_0f), h4);

                    let xp = xb.as_ptr().add(base + off);
                    let s0 = dot16(q1, xp, f32::from(sc_h[is] as i8), thirty_two);
                    let s1 = dot16(q2, xp.add(32), f32::from(sc_h[is + 2] as i8), thirty_two);
                    let s2 = dot16(q3, xp.add(64), f32::from(sc_h[is + 4] as i8), thirty_two);
                    let s3 = dot16(q4, xp.add(96), f32::from(sc_h[is + 6] as i8), thirty_two);
                    block_acc = _mm256_add_ps(
                        block_acc,
                        _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)),
                    );
                }
            }
        }
        total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_set1_ps(d), block_acc));
    }
    unsafe { hsum256_ps(total) }
}

/// 简易 GGUF v3 内存写入器（供单元测试与本地转换校验使用）。
pub struct GgufBuilder {
    metadata: Vec<(String, MetaValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
    alignment: usize,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: DEFAULT_ALIGNMENT as usize,
        }
    }

    pub fn meta(mut self, key: impl Into<String>, value: MetaValue) -> Self {
        self.metadata.push((key.into(), value));
        self
    }

    pub fn tensor(
        mut self,
        name: impl Into<String>,
        dims: Vec<usize>,
        ty: GgmlType,
        bytes: Vec<u8>,
    ) -> Self {
        self.tensors.push((name.into(), dims, ty, bytes));
        self
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.metadata {
            write_str(&mut out, k);
            write_val(&mut out, v);
        }
        let mut rel_offset = 0u64;
        let align = self.alignment as u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (name, dims, ty, bytes) in &self.tensors {
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&rel_offset.to_le_bytes());
            offsets.push(rel_offset);
            let next = rel_offset + bytes.len() as u64;
            rel_offset = next.div_ceil(align) * align;
        }
        let header_padded = out.len().div_ceil(self.alignment) * self.alignment;
        out.resize(header_padded, 0);
        let data_base = out.len();
        for ((_, _, _, bytes), rel) in self.tensors.into_iter().zip(offsets) {
            let target = data_base + rel as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&bytes);
        }
        out
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn meta_type_id(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => 0,
        MetaValue::I8(_) => 1,
        MetaValue::U16(_) => 2,
        MetaValue::I16(_) => 3,
        MetaValue::U32(_) => 4,
        MetaValue::I32(_) => 5,
        MetaValue::F32(_) => 6,
        MetaValue::Bool(_) => 7,
        MetaValue::String(_) => 8,
        MetaValue::Array(_) => 9,
        MetaValue::U64(_) => 10,
        MetaValue::I64(_) => 11,
        MetaValue::F64(_) => 12,
    }
}

fn write_val(out: &mut Vec<u8>, v: &MetaValue) {
    out.extend_from_slice(&meta_type_id(v).to_le_bytes());
    write_val_payload(out, v);
}

fn write_val_payload(out: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => out.push(*x),
        MetaValue::I8(x) => out.push(*x as u8),
        MetaValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(u8::from(*x)),
        MetaValue::String(s) => write_str(out, s),
        MetaValue::Array(items) => {
            let et = items.first().map_or(4, meta_type_id);
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_val_payload(out, item);
            }
        }
        MetaValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_f16;
    use crate::storage::MemoryStorage;

    #[test]
    fn split_gguf_reads_metadata_rows_slices_and_experts() {
        let shard1_bytes = GgufBuilder::new()
            .meta("general.architecture", MetaValue::String("qwen4exp".into()))
            .meta("qwen4exp.block_count", MetaValue::U32(4))
            .meta(
                "qwen4exp.attention.recurrent_layers",
                MetaValue::Array(vec![
                    MetaValue::Bool(true),
                    MetaValue::Bool(true),
                    MetaValue::Bool(true),
                    MetaValue::Bool(false),
                ]),
            )
            .tensor(
                "fused.weight",
                vec![4, 3],
                GgmlType::F32,
                (0..12)
                    .flat_map(|i| (i as f32).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .tensor(
                "exps.weight",
                vec![4, 2, 2],
                GgmlType::F32,
                (0..16)
                    .flat_map(|i| ((i + 1) as f32).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .finish();

        // Shard 2 存放一个 Q8_0 嵌入表（2 行 × 32 列）
        let mut q8_bytes = Vec::new();
        for row in 0..2 {
            q8_bytes.extend_from_slice(&f32_to_f16(0.5 * (row + 1) as f32).to_le_bytes());
            for c in 0..32 {
                q8_bytes.push(((c as i8) - 16) as u8);
            }
        }
        let shard2_bytes = GgufBuilder::new()
            .meta("split.no", MetaValue::U16(1))
            .tensor("ple.weight", vec![32, 2], GgmlType::Q8_0, q8_bytes)
            .finish();

        let gguf = Gguf::from_storages(
            PathBuf::from("test-00001-of-00002.gguf"),
            vec![
                Arc::new(MemoryStorage::new("s1", shard1_bytes)),
                Arc::new(MemoryStorage::new("s2", shard2_bytes)),
            ],
        )
        .unwrap();

        assert_eq!(gguf.architecture(), Some("qwen4exp"));
        assert_eq!(gguf.meta_usize("qwen4exp.block_count").unwrap(), 4);
        assert_eq!(gguf.shard_count(), 2);

        // 按行切片读取融合矩阵
        let top = gguf.read_matrix_rows("fused.weight", 0, 2).unwrap();
        assert_eq!(top.into_f32(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let bot = gguf.read_matrix_rows("fused.weight", 2, 1).unwrap();
        assert_eq!(bot.into_f32(), vec![8.0, 9.0, 10.0, 11.0]);

        // 按专家切片读取 3D 专家权重
        let e1 = gguf.read_expert_slice("exps.weight", 1).unwrap();
        assert_eq!(
            e1.into_f32(),
            vec![9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
        );

        // 跨分片按行读取 Q8_0
        let mut row1 = vec![0.0f32; 32];
        gguf.read_row_f32("ple.weight", 1, &mut row1).unwrap();
        assert_eq!(row1[0], -16.0);
        assert_eq!(row1[16], 0.0);
        assert_eq!(row1[31], 15.0);

        // Q8_0 无损转 Weight::Q8 并验证与反量化参考一致（激活 int8 量化相对误差 < 0.5%）
        let (w, r, c) = gguf.read_weight("ple.weight").unwrap();
        assert_eq!((r, c), (2, 32));
        assert!(matches!(w, Weight::Q8(_)));
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let y_q8 = crate::q4::linear(&w, 2, 32, &x, None);
        let y_ref = crate::linear::linear(&w.clone().into_f32(), 2, 32, &x, None);
        for (a, b) in y_q8.iter().zip(&y_ref) {
            assert!((a - b).abs() < 0.005 * b.abs().max(1.0), "{a} vs {b}");
        }

        // Weight::Gguf 通过 linear_many 支持多 token 批处理与偏置
        let mat = gguf.read_matrix("ple.weight").unwrap();
        let w_gguf = Weight::Gguf(mat);
        let bias = [0.25f32, -0.5];
        let x2: Vec<f32> = x.iter().copied().chain(x.iter().map(|v| -v)).collect();
        let y_gguf = crate::q4::linear(&w_gguf, 2, 32, &x2, Some(&bias));
        let y_ref2 = crate::linear::linear(&w_gguf.into_f32(), 2, 32, &x2, Some(&bias));
        for (a, b) in y_gguf.iter().zip(&y_ref2) {
            assert!((a - b).abs() < 1e-4 * b.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn all_quant_types_dot_row_matches_dequantized_reference() {
        let all_types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
        ];
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();

        for ty in all_types {
            let row_bytes = ty.row_bytes(cols).unwrap();
            let mut raw = vec![0u8; row_bytes];
            let blocks = cols / ty.block_size();
            let tb = ty.type_bytes();
            let half_one = f32_to_f16(0.25).to_le_bytes();
            let half_min = f32_to_f16(0.125).to_le_bytes();
            for b in 0..blocks {
                let blk = &mut raw[b * tb..(b + 1) * tb];
                // 先填伪随机比特，再把 f16 缩放位写成有限小值，避免 NaN/Inf
                for (i, byte) in blk.iter_mut().enumerate() {
                    *byte = ((b * 37 + i * 73 + 19) & 0xff) as u8;
                }
                match ty {
                    GgmlType::F32 => {
                        blk.copy_from_slice(&((b as f32 - 100.0) * 0.01).to_le_bytes());
                    }
                    GgmlType::F16 => {
                        blk.copy_from_slice(&f32_to_f16((b as f32 - 100.0) * 0.01).to_le_bytes());
                    }
                    GgmlType::BF16 => {
                        blk.copy_from_slice(
                            &Bf16::from_f32((b as f32 - 100.0) * 0.01)
                                .to_bits()
                                .to_le_bytes(),
                        );
                    }
                    GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4NL => {
                        blk[0..2].copy_from_slice(&half_one);
                    }
                    GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => {
                        blk[0..2].copy_from_slice(&half_one);
                        blk[2..4].copy_from_slice(&half_min);
                    }
                    GgmlType::Q2K => {
                        blk[80..82].copy_from_slice(&half_one);
                        blk[82..84].copy_from_slice(&half_min);
                    }
                    GgmlType::Q3K => {
                        blk[108..110].copy_from_slice(&half_one);
                    }
                    GgmlType::Q6K => {
                        blk[208..210].copy_from_slice(&half_one);
                    }
                    GgmlType::IQ4XS => {
                        blk[0..2].copy_from_slice(&half_one);
                    }
                }
            }
            let mut deq = vec![0.0_f32; cols];
            dequantize_row(ty, &raw, &mut deq);
            assert!(
                deq.iter().all(|v| v.is_finite()),
                "{ty:?} produced non-finite"
            );
            let expected: f32 = deq.iter().zip(&x).map(|(w, v)| w * v).sum();
            let actual = dot_row(ty, &raw, &x);
            let scale = expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= 1e-4 * scale,
                "{ty:?}: actual={actual} expected={expected}"
            );
        }
    }
}
