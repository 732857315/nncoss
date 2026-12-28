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

    pub const fn lower_name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
            Self::Q8_0 => "q8_0",
            Self::Q2K => "q2_k",
            Self::Q3K => "q3_k",
            Self::Q4K => "q4_k",
            Self::Q5K => "q5_k",
            Self::Q6K => "q6_k",
            Self::IQ4NL => "iq4_nl",
            Self::IQ4XS => "iq4_xs",
            Self::BF16 => "bf16",
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f32" => Some(Self::F32),
            "f16" => Some(Self::F16),
            "q4_0" => Some(Self::Q4_0),
            "q4_1" => Some(Self::Q4_1),
            "q5_0" => Some(Self::Q5_0),
            "q5_1" => Some(Self::Q5_1),
            "q8_0" => Some(Self::Q8_0),
            "q2_k" => Some(Self::Q2K),
            "q3_k" => Some(Self::Q3K),
            "q4_k" => Some(Self::Q4K),
            "q5_k" => Some(Self::Q5K),
            "q6_k" => Some(Self::Q6K),
            "iq4_nl" => Some(Self::IQ4NL),
            "iq4_xs" => Some(Self::IQ4XS),
            "bf16" => Some(Self::BF16),
            _ => None,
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
        if !columns.is_multiple_of(bs) {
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

/// 零拷贝 GGML 原始压缩行视图，供 `GgufMatrix` 与 `.nncoss` 连续专家页共享同一套 L2 分条预填充与 Q8_K AVX2 核。
#[derive(Clone, Copy)]
pub struct RawGgmlView<'a> {
    pub ty: GgmlType,
    pub bytes: &'a [u8],
    pub row_bytes: usize,
    pub columns: usize,
}

impl RawGgmlView<'_> {
    #[inline]
    pub const fn uses_q8k(&self) -> bool {
        matches!(self.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
            && self.columns.is_multiple_of(256)
    }

    /// 使用单条 `Q8_K` 激活计算 `rows` 区间并写入连续 `output[0..rows.len()]`。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对 `0..rows.len()` 连续可写且 `rows.end * row_bytes <= bytes.len()`。
    #[inline]
    pub unsafe fn compute_rows_q8k_single(
        &self,
        blocks: &[Q8KBlock],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
    ) {
        debug_assert!(self.uses_q8k());
        unsafe {
            compute_raw_rows_q8k_single(
                self.ty,
                self.bytes,
                self.row_bytes,
                blocks,
                rows,
                bias,
                output,
            );
        }
    }

    /// 多 token L2 分条 `Q8_K` 矩阵乘：每条带约 128 KiB，使同一条带权重常驻 L2 服务全部 token。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对所有 `token in 0..activations.len()` 与 `offset in 0..rows.len()` 均可写。
    pub unsafe fn compute_rows_q8k<A: AsRef<[Q8KBlock]>>(
        &self,
        activations: &[A],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        debug_assert!(self.uses_q8k());
        if activations.is_empty() || rows.is_empty() {
            return;
        }
        let n_blocks = self.columns / 256;
        for act in activations {
            assert!(act.as_ref().len() >= n_blocks);
        }
        if activations.len() == 1 {
            unsafe {
                self.compute_rows_q8k_single(
                    &activations[0].as_ref()[..n_blocks],
                    rows,
                    bias,
                    output,
                );
            }
            return;
        }
        let strip = (131_072 / self.row_bytes.max(1))
            .clamp(16, 128)
            .next_multiple_of(4);
        let mut strip_off = 0;
        let total = rows.len();
        while strip_off < total {
            let strip_end = (strip_off + strip).min(total);
            let sub_rows = (rows.start + strip_off)..(rows.start + strip_end);
            for (token, act) in activations.iter().enumerate() {
                unsafe {
                    self.compute_rows_q8k_single(
                        &act.as_ref()[..n_blocks],
                        sub_rows.clone(),
                        bias,
                        output.add(token * stride + strip_off),
                    );
                }
            }
            strip_off = strip_end;
        }
    }

    /// 非 `Q8_K` 类型的通用多 token 标量/SIMD 点积回退。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对所有 `token in 0..tokens` 与 `offset in 0..rows.len()` 均可写。
    pub unsafe fn compute_rows_f32(
        &self,
        inputs: &[f32],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        debug_assert!(inputs.len().is_multiple_of(self.columns));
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

    /// 是否支持 `Q8_K` 整型激活加速路径（`Q4_K` / `Q5_K` / `Q6_K`，与 `llama.cpp` 对齐）。
    pub const fn uses_q8k(&self) -> bool {
        matches!(self.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
            && self.columns.is_multiple_of(256)
    }

    /// 以零拷贝原始视图借用此矩阵。
    #[inline]
    pub fn as_view(&self) -> RawGgmlView<'_> {
        RawGgmlView {
            ty: self.ty,
            bytes: &self.bytes,
            row_bytes: self.row_bytes,
            columns: self.columns,
        }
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
        debug_assert!(rows.end <= self.rows);
        unsafe {
            self.as_view()
                .compute_rows_f32(inputs, rows, bias, output, stride);
        }
    }

    /// 按行区间使用 `Q8_K` 整型激活计算矩阵乘（`Q4_K` / `Q5_K` / `Q6_K` 专用，2 行展开 AVX2 `vpmaddubsw`）。
    ///
    /// - 单 token decode 直接按 2 行一组复用 `Q8KBlock`；
    /// - 多 token prefill 按约 128 KiB L2 行条带外分块，在 L2 中复用同一批权重行。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对所有 `token in 0..activations.len()` 与 `offset in 0..rows.len()` 均可写。
    pub unsafe fn compute_rows_q8k<A: AsRef<[Q8KBlock]>>(
        &self,
        activations: &[A],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        debug_assert!(self.uses_q8k() && rows.end <= self.rows);
        unsafe {
            self.as_view()
                .compute_rows_q8k(activations, rows, bias, output, stride);
        }
    }

    /// 使用单条 `Q8_K` 激活对 `rows` 区间做点积并写入连续的 `output[0..rows.len()]`。
    ///
    /// # Safety
    /// 调用方必须保证 `output` 对 `0..rows.len()` 连续可写。
    pub unsafe fn compute_rows_q8k_single(
        &self,
        blocks: &[Q8KBlock],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
    ) {
        debug_assert!(self.uses_q8k() && rows.end <= self.rows);
        unsafe {
            self.as_view()
                .compute_rows_q8k_single(blocks, rows, bias, output);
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

/// 将 GGUF `Q8_0`（块长 32，f16 scale + 32 i8）无损转换为 [`Q8Matrix`]。
/// 支持 AVX-VNNI 和 F16C 时原样保留 f16 系数，其它平台加载时展开为 f32。
/// 若遇非标准 `-128` 量化码或非有限缩放系数，返回 `None` 以回退 `Weight::Gguf` 精确路径。
fn try_q8_0_to_q8_matrix(matrix: &GgufMatrix) -> Option<Q8Matrix> {
    if matrix.ty != GgmlType::Q8_0 || !matrix.columns.is_multiple_of(32) {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if matrix.columns != 0
        && crate::q8::has_avx_vnni()
        && std::arch::is_x86_feature_detected!("f16c")
    {
        return Q8Matrix::from_gguf_q8_0(matrix.rows, matrix.columns, &matrix.bytes);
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

    /// 元数据声明的全部张量元素总数（只读头部，不读权重）。
    pub fn total_parameters(&self) -> u64 {
        self.tensors
            .values()
            .map(|info| {
                info.dims
                    .iter()
                    .fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
            })
            .fold(0u64, u64::saturating_add)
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

    /// 流式拷贝整个张量的原始编码字节到 `out`（8 MiB 分块，适合 10 GiB+ PLE/词表零峰值内存打包）。
    pub fn copy_tensor_bytes(
        &self,
        name: &str,
        out: &mut dyn std::io::Write,
    ) -> std::result::Result<(), String> {
        let info = self.tensor_info(name)?;
        self.copy_range(info.shard, info.offset, info.byte_size, out)
    }

    /// 流式拷贝二维矩阵 `[row_start, row_start + row_count)` 的原始编码字节到 `out`。
    pub fn copy_matrix_rows(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
        out: &mut dyn std::io::Write,
    ) -> std::result::Result<(), String> {
        let info = self.tensor_info(name)?;
        let [cols, total_rows] = info.dims[..] else {
            return Err(format!("张量 {name} 的形状 {:?} 不是二维矩阵", info.dims));
        };
        if row_start.saturating_add(row_count) > total_rows {
            return Err(format!("张量 {name} 行切片越界"));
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
            .ok_or_else(|| format!("张量 {name} 切片长度溢出"))?;
        self.copy_range(info.shard, byte_start, byte_len, out)
    }

    /// 将 3D 专家张量第 `expert` 个专家的原始编码字节读入可复用的 `scratch` 并写入 `out`。
    pub fn copy_expert_slice(
        &self,
        name: &str,
        expert: usize,
        scratch: &mut Vec<u8>,
        out: &mut dyn std::io::Write,
    ) -> std::result::Result<usize, String> {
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
        scratch.resize(slice_bytes, 0);
        self.shards[info.shard].read_at(offset, scratch)?;
        out.write_all(scratch)
            .map_err(|e| format!("写出 {name}[{expert}] 失败：{e}"))?;
        Ok(slice_bytes)
    }

    fn copy_range(
        &self,
        shard: usize,
        offset: u64,
        length: usize,
        out: &mut dyn std::io::Write,
    ) -> std::result::Result<(), String> {
        const CHUNK: usize = 8 << 20;
        let storage = &self.shards[shard];
        let mut buf = vec![0u8; length.min(CHUNK)];
        let mut done = 0usize;
        while done < length {
            let step = (length - done).min(buf.len());
            storage.read_at(offset + done as u64, &mut buf[..step])?;
            out.write_all(&buf[..step])
                .map_err(|e| format!("流式写出失败：{e}"))?;
            done += step;
        }
        Ok(())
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
        let remaining = self.storage.len() - self.pos;
        let chunk = (needed.max(256 * 1024) as u64).min(remaining) as usize;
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
        const MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
        let len =
            usize::try_from(self.read_u64()?).map_err(|_| "GGUF 字符串长度溢出".to_string())?;
        if len > MAX_STRING_BYTES {
            return Err(format!("GGUF 字符串长度 {len} 超过上限 {MAX_STRING_BYTES}"));
        }
        let bytes = self.read_exact(len)?.to_vec();
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn read_value(&mut self, vtype: u32) -> std::result::Result<MetaValue, String> {
        self.read_value_depth(vtype, 0)
    }

    fn read_value_depth(
        &mut self,
        vtype: u32,
        depth: usize,
    ) -> std::result::Result<MetaValue, String> {
        const MAX_NESTING: usize = 32;
        if depth > MAX_NESTING {
            return Err(format!("GGUF 数组嵌套深度超过上限 {MAX_NESTING}"));
        }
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
                // 每个元素至少占 1 字节，先结合剩余字节数限制，避免畸形头部触发 OOM。
                let remaining = self.storage.len() - self.pos;
                if (count as u64) > remaining {
                    return Err(format!(
                        "GGUF 数组长度 {count} 超出文件剩余字节 {remaining}"
                    ));
                }
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.read_value_depth(elem_type, depth + 1)?);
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

    // 每个张量条目至少包含 8B name_len + 4B ndim + 4B type + 8B offset = 24B。
    const MAX_TENSOR_DIMS: usize = 16;
    let max_possible_tensors = (reader.storage.len() - reader.pos) / 24;
    if (tensor_count as u64) > max_possible_tensors {
        return Err(format!(
            "GGUF 张量数量 {tensor_count} 超出文件剩余长度可容纳上限 {max_possible_tensors}"
        ));
    }
    let mut pending = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = reader.read_string()?;
        let ndim = reader.read_u32()? as usize;
        if ndim > MAX_TENSOR_DIMS {
            return Err(format!(
                "张量 {name} 维度数 {ndim} 超过上限 {MAX_TENSOR_DIMS}"
            ));
        }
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

    let data_offset = reader
        .pos
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| format!("GGUF 数据对齐偏移溢出（alignment={alignment}）"))?;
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

#[inline(always)]
fn unpack_k4_scales(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let sc = [
        scales[0] & 63,
        scales[1] & 63,
        scales[2] & 63,
        scales[3] & 63,
        (scales[8] & 0x0f) | ((scales[0] >> 6) << 4),
        (scales[9] & 0x0f) | ((scales[1] >> 6) << 4),
        (scales[10] & 0x0f) | ((scales[2] >> 6) << 4),
        (scales[11] & 0x0f) | ((scales[3] >> 6) << 4),
    ];
    let m = [
        scales[4] & 63,
        scales[5] & 63,
        scales[6] & 63,
        scales[7] & 63,
        (scales[8] >> 4) | ((scales[4] >> 6) << 4),
        (scales[9] >> 4) | ((scales[5] >> 6) << 4),
        (scales[10] >> 4) | ((scales[6] >> 6) << 4),
        (scales[11] >> 4) | ((scales[7] >> 6) << 4),
    ];
    (sc, m)
}

// ============================================================================
// Q8_K 整型激活与 4 行展开 AVX2 vpmaddubsw K-Quant 点积核（标量与 AVX2 逐位一致）
// ============================================================================

const Q8K_MIN_PEAK: f32 = 1.0e-30;
#[cfg(target_arch = "x86_64")]
const Q8K_PREFETCH_BYTES: usize = 4096;

/// `Q4_K` / `Q5_K` / `Q6_K` 共用的 256 元素整型激活超块（32 字节对齐）。
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(32))]
pub struct Q8KBlock {
    pub qs: [i8; 256],
    /// 每 16 元素的有符号和（供 `Q6_K` 零点修正，范围 `[-2032, 2032]`）。
    pub bsums: [i16; 16],
    /// 每 32 元素的有符号和（供 `Q4_K` / `Q5_K` 的 `min` 项修正，范围 `[-4064, 4064]`）。
    pub bsums32: [i16; 8],
    /// 块缩放系数 `d = peak / 127.0`（全零块为 `0.0`，含非有限值时为 `NaN`）。
    pub d: f32,
}

impl Default for Q8KBlock {
    fn default() -> Self {
        Self {
            qs: [0; 256],
            bsums: [0; 16],
            bsums32: [0; 8],
            d: 0.0,
        }
    }
}

/// 整条输入向量按 256 元素超块量化后的 `Q8_K` 激活缓冲。
#[derive(Debug, Default, Clone)]
pub struct Q8KActivation {
    pub blocks: Vec<Q8KBlock>,
}

impl AsRef<[Q8KBlock]> for Q8KActivation {
    fn as_ref(&self) -> &[Q8KBlock] {
        &self.blocks
    }
}

impl Q8KActivation {
    /// 将长度为 256 整数倍的 `f32` 输入向量量化为 `Q8_K` 超块序列。
    pub fn quantize(&mut self, input: &[f32]) {
        assert_eq!(input.len() % 256, 0, "Q8_K 激活长度必须是 256 的整数倍");
        let n_blocks = input.len() / 256;
        self.blocks.clear();
        self.blocks.resize(n_blocks, Q8KBlock::default());
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            for (chunk, block) in input.chunks_exact(256).zip(self.blocks.iter_mut()) {
                unsafe { quantize_block_q8k_avx2(chunk, block) };
            }
            return;
        }
        for (chunk, block) in input.chunks_exact(256).zip(self.blocks.iter_mut()) {
            quantize_block_q8k_scalar(chunk, block);
        }
    }
}

/// 标量量化单个 256 元素 `Q8_K` 超块（与 AVX2 版本逐位一致）。
pub fn quantize_block_q8k_scalar(input: &[f32], block: &mut Q8KBlock) {
    debug_assert_eq!(input.len(), 256);
    let mut peak = 0.0_f32;
    let mut invalid = 0_u32;
    for &v in input {
        peak = peak.max(v.abs());
        invalid |= u32::from(!v.is_finite());
    }
    if invalid != 0 || peak < Q8K_MIN_PEAK {
        *block = Q8KBlock::default();
        block.d = if invalid != 0 { f32::NAN } else { 0.0 };
        return;
    }
    let inv = 127.0_f32 / peak;
    block.d = peak / 127.0_f32;
    for (dst, &v) in block.qs.iter_mut().zip(input.iter()) {
        *dst = (v * inv).round_ties_even() as i8;
    }
    for k in 0..16 {
        let mut s = 0_i16;
        for &q in &block.qs[k * 16..(k + 1) * 16] {
            s += i16::from(q);
        }
        block.bsums[k] = s;
    }
    for j in 0..8 {
        block.bsums32[j] = block.bsums[j * 2] + block.bsums[j * 2 + 1];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_block_q8k_avx2(input: &[f32], block: &mut Q8KBlock) {
    use std::arch::x86_64::*;

    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let src = input.as_ptr();
    let mut peaks = _mm256_setzero_ps();
    let mut invalid = _mm256_setzero_ps();
    for c in 0..32 {
        let v = unsafe { _mm256_loadu_ps(src.add(c * 8)) };
        peaks = _mm256_max_ps(peaks, _mm256_and_ps(v, abs_mask));
        invalid = _mm256_or_ps(invalid, _mm256_sub_ps(v, v));
    }
    let mut stored = [0.0_f32; 8];
    unsafe { _mm256_storeu_ps(stored.as_mut_ptr(), peaks) };
    let peak = stored.into_iter().fold(0.0_f32, f32::max);
    let inv_i = _mm256_castps_si256(invalid);
    let has_invalid = _mm256_testz_si256(inv_i, inv_i) == 0;
    if has_invalid || peak < Q8K_MIN_PEAK {
        *block = Q8KBlock::default();
        block.d = if has_invalid { f32::NAN } else { 0.0 };
        return;
    }
    let inv = _mm256_set1_ps(127.0_f32 / peak);
    block.d = peak / 127.0_f32;
    let natural = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let qs_ptr = block.qs.as_mut_ptr().cast::<__m256i>();
    for g in 0..8 {
        unsafe {
            let p = src.add(g * 32);
            let r0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), inv));
            let r1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), inv));
            let r2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(16)), inv));
            let r3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(24)), inv));
            let lo = _mm256_packs_epi32(r0, r1);
            let hi = _mm256_packs_epi32(r2, r3);
            let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), natural);
            _mm256_store_si256(qs_ptr.add(g), bytes);

            let p16 = _mm256_maddubs_epi16(ones_u8, bytes);
            let s32 = _mm256_madd_epi16(p16, ones_i16);
            let s32 = _mm256_hadd_epi32(s32, s32);
            let s32 = _mm256_hadd_epi32(s32, s32);
            let b0 = _mm_cvtsi128_si32(_mm256_castsi256_si128(s32)) as i16;
            let b1 = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(s32)) as i16;
            block.bsums[g * 2] = b0;
            block.bsums[g * 2 + 1] = b1;
            block.bsums32[g] = b0 + b1;
        }
    }
}

/// 对任意连续字节切片（如 `GgufMatrix` 或 `.nncoss` 零拷贝专家整页）执行 2 行展开 AVX2+F16C `Q8_K` 点积。
///
/// # Safety
/// 调用方必须保证 `output` 对 `0..rows.len()` 连续可写，且 `bytes.len() >= rows.end * row_bytes`。
pub unsafe fn compute_raw_rows_q8k_single(
    ty: GgmlType,
    bytes: &[u8],
    row_bytes: usize,
    blocks: &[Q8KBlock],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
) {
    debug_assert!(matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K));
    debug_assert!(rows.end * row_bytes <= bytes.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
        let base_ptr = bytes.as_ptr();
        let mut offset = 0;
        let count = rows.len();
        while offset + 2 <= count {
            let r0 = rows.start + offset;
            let p0 = unsafe { base_ptr.add(r0 * row_bytes) };
            let p1 = unsafe { base_ptr.add((r0 + 1) * row_bytes) };
            if r0 + 4 <= rows.end {
                unsafe {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    let next_ptr = base_ptr.add((r0 + 2) * row_bytes);
                    let prefetch_len = (2 * row_bytes).min(Q8K_PREFETCH_BYTES);
                    let mut p = 0;
                    while p < prefetch_len {
                        _mm_prefetch::<_MM_HINT_T0>(next_ptr.add(p).cast());
                        p += 64;
                    }
                }
            }
            let (v0, v1) = unsafe {
                match ty {
                    GgmlType::Q4K => dot_2rows_q4_k_q8_k_avx2(p0, p1, blocks),
                    GgmlType::Q5K => dot_2rows_q5_k_q8_k_avx2(p0, p1, blocks),
                    GgmlType::Q6K => dot_2rows_q6_k_q8_k_avx2(p0, p1, blocks),
                    _ => unreachable!(),
                }
            };
            let b0 = bias.map_or(0.0_f32, |bias| bias[r0]);
            let b1 = bias.map_or(0.0_f32, |bias| bias[r0 + 1]);
            unsafe {
                output.add(offset).write(v0 + b0);
                output.add(offset + 1).write(v1 + b1);
            }
            offset += 2;
        }
        if offset < count {
            let row = rows.start + offset;
            let p0 = unsafe { base_ptr.add(row * row_bytes) };
            let val = unsafe {
                match ty {
                    GgmlType::Q4K => dot_1row_q4_k_q8_k_avx2(p0, blocks),
                    GgmlType::Q5K => dot_1row_q5_k_q8_k_avx2(p0, blocks),
                    GgmlType::Q6K => dot_1row_q6_k_q8_k_avx2(p0, blocks),
                    _ => unreachable!(),
                }
            };
            let b = bias.map_or(0.0_f32, |bias| bias[row]);
            unsafe { output.add(offset).write(val + b) };
        }
        return;
    }
    for (offset, row) in rows.enumerate() {
        let s = &bytes[row * row_bytes..(row + 1) * row_bytes];
        let val = dot_row_q8k_scalar(ty, s, blocks);
        let b = bias.map_or(0.0_f32, |bias| bias[row]);
        unsafe { output.add(offset).write(val + b) };
    }
}

/// 标量整型 `Q8_K` 行点积（支持 `Q4_K` / `Q5_K` / `Q6_K`，与 AVX2 内核 0-ULP 逐位一致）。
pub fn dot_row_q8k_scalar(ty: GgmlType, src: &[u8], blocks: &[Q8KBlock]) -> f32 {
    match ty {
        GgmlType::Q4K => {
            let mut total = 0.0_f32;
            for (blk, xb) in src.chunks_exact(144).zip(blocks.iter()) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let dmin = f16_to_f32(read_le_u16(blk, 2));
                let (sc, m) = unpack_k4_scales(&blk[4..16]);
                let qs = &blk[16..144];
                let mut q_dot = 0_i32;
                for g in 0..4 {
                    let q = &qs[g * 32..(g + 1) * 32];
                    let qx0 = &xb.qs[g * 64..g * 64 + 32];
                    let qx1 = &xb.qs[g * 64 + 32..g * 64 + 64];
                    let (mut s0, mut s1) = (0_i32, 0_i32);
                    for l in 0..32 {
                        let b = q[l];
                        s0 += i32::from(b & 0x0f) * i32::from(qx0[l]);
                        s1 += i32::from(b >> 4) * i32::from(qx1[l]);
                    }
                    q_dot += i32::from(sc[g * 2]) * s0 + i32::from(sc[g * 2 + 1]) * s1;
                }
                let min_sum: i32 = m
                    .iter()
                    .zip(&xb.bsums32)
                    .map(|(&mv, &bs)| i32::from(mv) * i32::from(bs))
                    .sum();
                total += xb.d * (d * (q_dot as f32) - dmin * (min_sum as f32));
            }
            total
        }
        GgmlType::Q5K => {
            let mut total = 0.0_f32;
            for (blk, xb) in src.chunks_exact(176).zip(blocks.iter()) {
                let d = f16_to_f32(read_le_u16(blk, 0));
                let dmin = f16_to_f32(read_le_u16(blk, 2));
                let (sc, m) = unpack_k4_scales(&blk[4..16]);
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut q_dot = 0_i32;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for g in 0..4 {
                    let q = &qs[g * 32..(g + 1) * 32];
                    let qx0 = &xb.qs[g * 64..g * 64 + 32];
                    let qx1 = &xb.qs[g * 64 + 32..g * 64 + 64];
                    let (mut s0, mut s1) = (0_i32, 0_i32);
                    for l in 0..32 {
                        let b = q[l];
                        let h = qh[l];
                        let q0 = (b & 0x0f) | if (h & u1) != 0 { 16 } else { 0 };
                        let q1 = (b >> 4) | if (h & u2) != 0 { 16 } else { 0 };
                        s0 += i32::from(q0) * i32::from(qx0[l]);
                        s1 += i32::from(q1) * i32::from(qx1[l]);
                    }
                    q_dot += i32::from(sc[g * 2]) * s0 + i32::from(sc[g * 2 + 1]) * s1;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
                let min_sum: i32 = m
                    .iter()
                    .zip(&xb.bsums32)
                    .map(|(&mv, &bs)| i32::from(mv) * i32::from(bs))
                    .sum();
                total += xb.d * (d * (q_dot as f32) - dmin * (min_sum as f32));
            }
            total
        }
        GgmlType::Q6K => {
            let mut total = 0.0_f32;
            for (blk, xb) in src.chunks_exact(210).zip(blocks.iter()) {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_to_f32(read_le_u16(blk, 208));
                let mut acc = 0_i32;
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let base = half * 128;
                    for is in 0..2 {
                        let (mut s1, mut s2, mut s3, mut s4) = (0_i32, 0_i32, 0_i32, 0_i32);
                        for l in (is * 16)..(is * 16 + 16) {
                            let q1 = i32::from((ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4));
                            let q2 = i32::from((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4));
                            let q3 = i32::from((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4));
                            let q4 = i32::from((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4));
                            s1 += q1 * i32::from(xb.qs[base + l]);
                            s2 += q2 * i32::from(xb.qs[base + l + 32]);
                            s3 += q3 * i32::from(xb.qs[base + l + 64]);
                            s4 += q4 * i32::from(xb.qs[base + l + 96]);
                        }
                        acc += i32::from(sc_h[is] as i8) * s1
                            + i32::from(sc_h[is + 2] as i8) * s2
                            + i32::from(sc_h[is + 4] as i8) * s3
                            + i32::from(sc_h[is + 6] as i8) * s4;
                    }
                }
                let z_sum: i32 = scales
                    .iter()
                    .zip(&xb.bsums)
                    .map(|(&s, &bs)| i32::from(s as i8) * i32::from(bs))
                    .sum();
                let dot = acc - (z_sum << 5);
                total += xb.d * (d * (dot as f32));
            }
            total
        }
        other => panic!("dot_row_q8k_scalar 不支持类型 {other:?}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128::<8>(s128));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128::<4>(s64));
    _mm_cvtsi128_si32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn f16_pair_to_f32(ptr: *const u8) -> (f32, f32) {
    use std::arch::x86_64::*;
    let bits = unsafe { ptr.cast::<i32>().read_unaligned() };
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    let d = _mm_cvtss_f32(v);
    let dmin = _mm_cvtss_f32(_mm_movehdup_ps(v));
    (d, dmin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn f16_one_to_f32(ptr: *const u8) -> f32 {
    use std::arch::x86_64::*;
    let bits = unsafe { ptr.cast::<u16>().read_unaligned() };
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

/// 纯标量 3 次 u32 位运算解包 `Q4_K`/`Q5_K` 的 12 字节缩放与偏置（11 指令、零 YMM 占用与栈溢出）。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_k4_scales_u64(scales_ptr: *const u8) -> (u64, u64) {
    let a0 = u32::from_le(unsafe { scales_ptr.cast::<u32>().read_unaligned() });
    let a1 = u32::from_le(unsafe { scales_ptr.add(4).cast::<u32>().read_unaligned() });
    let a2 = u32::from_le(unsafe { scales_ptr.add(8).cast::<u32>().read_unaligned() });
    let sc_lo = a0 & 0x3f3f_3f3f;
    let m_lo = a1 & 0x3f3f_3f3f;
    let sc_hi = (a2 & 0x0f0f_0f0f) | ((a0 >> 2) & 0x3030_3030);
    let m_hi = ((a2 >> 4) & 0x0f0f_0f0f) | ((a1 >> 2) & 0x3030_3030);
    (
        u64::from(sc_lo) | (u64::from(sc_hi) << 32),
        u64::from(m_lo) | (u64::from(m_hi) << 32),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn k4_min_dot_sse(m_u64: u64, bs8: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let m8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(m_u64 as i64));
    let mp = _mm_madd_epi16(m8, bs8);
    let mp2 = _mm_add_epi32(mp, _mm_srli_si128::<8>(mp));
    _mm_cvtsi128_si32(_mm_add_epi32(mp2, _mm_srli_si128::<4>(mp2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn q4k_group_acc(
    qs_ptr: *const u8,
    qx0: std::arch::x86_64::__m256i,
    qx1: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
    sc0: i16,
    sc1: i16,
    acc: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let qv = unsafe { _mm256_loadu_si256(qs_ptr.cast::<__m256i>()) };
    let lo = _mm256_and_si256(qv, mask_0f);
    let hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_0f);
    let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, qx0), _mm256_set1_epi16(sc0));
    let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, qx1), _mm256_set1_epi16(sc1));
    _mm256_add_epi32(acc, _mm256_add_epi32(s0, s1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_2rows_q4_k_q8_k_avx2(
    mut p0: *const u8,
    mut p1: *const u8,
    blocks: &[Q8KBlock],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut tot0 = 0.0_f32;
    let mut tot1 = 0.0_f32;

    for block in blocks {
        let (sc0_all, m0_all) = unsafe { unpack_k4_scales_u64(p0.add(4)) };
        let (sc1_all, m1_all) = unsafe { unpack_k4_scales_u64(p1.add(4)) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut sc0_cur = sc0_all;
        let mut sc1_cur = sc1_all;

        for g in 0..4 {
            let (qx0, qx1) = unsafe {
                (
                    _mm256_load_si256(qs_act.add(g * 64).cast::<__m256i>()),
                    _mm256_load_si256(qs_act.add(g * 64 + 32).cast::<__m256i>()),
                )
            };
            unsafe {
                acc0 = q4k_group_acc(
                    p0.add(16 + g * 32),
                    qx0,
                    qx1,
                    mask_0f,
                    (sc0_cur & 0xff) as i16,
                    ((sc0_cur >> 8) & 0xff) as i16,
                    acc0,
                );
                acc1 = q4k_group_acc(
                    p1.add(16 + g * 32),
                    qx0,
                    qx1,
                    mask_0f,
                    (sc1_cur & 0xff) as i16,
                    ((sc1_cur >> 8) & 0xff) as i16,
                    acc1,
                );
            }
            sc0_cur >>= 16;
            sc1_cur >>= 16;
        }
        unsafe {
            let bs8 = _mm_load_si128(block.bsums32.as_ptr().cast::<__m128i>());
            let (d0, dmin0) = f16_pair_to_f32(p0);
            let (d1, dmin1) = f16_pair_to_f32(p1);
            let qd0 = hsum256_epi32(acc0);
            let qd1 = hsum256_epi32(acc1);
            let ms0 = k4_min_dot_sse(m0_all, bs8);
            let ms1 = k4_min_dot_sse(m1_all, bs8);
            tot0 += block.d * (d0 * (qd0 as f32) - dmin0 * (ms0 as f32));
            tot1 += block.d * (d1 * (qd1 as f32) - dmin1 * (ms1 as f32));
            p0 = p0.add(144);
            p1 = p1.add(144);
        }
    }
    (tot0, tot1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_1row_q4_k_q8_k_avx2(mut p0: *const u8, blocks: &[Q8KBlock]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut tot0 = 0.0_f32;

    for block in blocks {
        let (mut sc0_cur, m0_all) = unsafe { unpack_k4_scales_u64(p0.add(4)) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        for g in 0..4 {
            unsafe {
                let qx0 = _mm256_load_si256(qs_act.add(g * 64).cast::<__m256i>());
                let qx1 = _mm256_load_si256(qs_act.add(g * 64 + 32).cast::<__m256i>());
                acc0 = q4k_group_acc(
                    p0.add(16 + g * 32),
                    qx0,
                    qx1,
                    mask_0f,
                    (sc0_cur & 0xff) as i16,
                    ((sc0_cur >> 8) & 0xff) as i16,
                    acc0,
                );
            }
            sc0_cur >>= 16;
        }
        unsafe {
            let bs8 = _mm_load_si128(block.bsums32.as_ptr().cast::<__m128i>());
            let (d0, dmin0) = f16_pair_to_f32(p0);
            let qd0 = hsum256_epi32(acc0);
            let ms0 = k4_min_dot_sse(m0_all, bs8);
            tot0 += block.d * (d0 * (qd0 as f32) - dmin0 * (ms0 as f32));
            p0 = p0.add(144);
        }
    }
    tot0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn q5k_group_acc<const G: usize>(
    qs_ptr: *const u8,
    qhv: std::arch::x86_64::__m256i,
    qx0: std::arch::x86_64::__m256i,
    qx1: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
    sc0: i16,
    sc1: i16,
    acc: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let (h0, h1) = match G {
        0 => (
            _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x01)), 4),
            _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x02)), 3),
        ),
        1 => (
            _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x04)), 2),
            _mm256_slli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x08)), 1),
        ),
        2 => (
            _mm256_and_si256(qhv, _mm256_set1_epi8(0x10)),
            _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x20)), 1),
        ),
        _ => (
            _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x40)), 2),
            _mm256_srli_epi16(_mm256_and_si256(qhv, _mm256_set1_epi8(0x80u8 as i8)), 3),
        ),
    };
    let qv = unsafe { _mm256_loadu_si256(qs_ptr.cast::<__m256i>()) };
    let lo = _mm256_or_si256(_mm256_and_si256(qv, mask_0f), h0);
    let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_0f), h1);
    let s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, qx0), _mm256_set1_epi16(sc0));
    let s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, qx1), _mm256_set1_epi16(sc1));
    _mm256_add_epi32(acc, _mm256_add_epi32(s0, s1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_2rows_q5_k_q8_k_avx2(
    mut p0: *const u8,
    mut p1: *const u8,
    blocks: &[Q8KBlock],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut tot0 = 0.0_f32;
    let mut tot1 = 0.0_f32;

    for block in blocks {
        let (sc0, m0) = unsafe { unpack_k4_scales_u64(p0.add(4)) };
        let (sc1, m1) = unsafe { unpack_k4_scales_u64(p1.add(4)) };
        let qhv0 = unsafe { _mm256_loadu_si256(p0.add(16).cast::<__m256i>()) };
        let qhv1 = unsafe { _mm256_loadu_si256(p1.add(16).cast::<__m256i>()) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();

        unsafe {
            let (qx0, qx1) = (
                _mm256_load_si256(qs_act.cast::<__m256i>()),
                _mm256_load_si256(qs_act.add(32).cast::<__m256i>()),
            );
            acc0 = q5k_group_acc::<0>(
                p0.add(48),
                qhv0,
                qx0,
                qx1,
                mask_0f,
                (sc0 & 0xff) as i16,
                ((sc0 >> 8) & 0xff) as i16,
                acc0,
            );
            acc1 = q5k_group_acc::<0>(
                p1.add(48),
                qhv1,
                qx0,
                qx1,
                mask_0f,
                (sc1 & 0xff) as i16,
                ((sc1 >> 8) & 0xff) as i16,
                acc1,
            );

            let (qx0, qx1) = (
                _mm256_load_si256(qs_act.add(64).cast::<__m256i>()),
                _mm256_load_si256(qs_act.add(96).cast::<__m256i>()),
            );
            acc0 = q5k_group_acc::<1>(
                p0.add(80),
                qhv0,
                qx0,
                qx1,
                mask_0f,
                ((sc0 >> 16) & 0xff) as i16,
                ((sc0 >> 24) & 0xff) as i16,
                acc0,
            );
            acc1 = q5k_group_acc::<1>(
                p1.add(80),
                qhv1,
                qx0,
                qx1,
                mask_0f,
                ((sc1 >> 16) & 0xff) as i16,
                ((sc1 >> 24) & 0xff) as i16,
                acc1,
            );

            let (qx0, qx1) = (
                _mm256_load_si256(qs_act.add(128).cast::<__m256i>()),
                _mm256_load_si256(qs_act.add(160).cast::<__m256i>()),
            );
            acc0 = q5k_group_acc::<2>(
                p0.add(112),
                qhv0,
                qx0,
                qx1,
                mask_0f,
                ((sc0 >> 32) & 0xff) as i16,
                ((sc0 >> 40) & 0xff) as i16,
                acc0,
            );
            acc1 = q5k_group_acc::<2>(
                p1.add(112),
                qhv1,
                qx0,
                qx1,
                mask_0f,
                ((sc1 >> 32) & 0xff) as i16,
                ((sc1 >> 40) & 0xff) as i16,
                acc1,
            );

            let (qx0, qx1) = (
                _mm256_load_si256(qs_act.add(192).cast::<__m256i>()),
                _mm256_load_si256(qs_act.add(224).cast::<__m256i>()),
            );
            acc0 = q5k_group_acc::<3>(
                p0.add(144),
                qhv0,
                qx0,
                qx1,
                mask_0f,
                ((sc0 >> 48) & 0xff) as i16,
                ((sc0 >> 56) & 0xff) as i16,
                acc0,
            );
            acc1 = q5k_group_acc::<3>(
                p1.add(144),
                qhv1,
                qx0,
                qx1,
                mask_0f,
                ((sc1 >> 48) & 0xff) as i16,
                ((sc1 >> 56) & 0xff) as i16,
                acc1,
            );

            let bs8 = _mm_load_si128(block.bsums32.as_ptr().cast::<__m128i>());
            let (d0, dmin0) = f16_pair_to_f32(p0);
            let (d1, dmin1) = f16_pair_to_f32(p1);
            let qd0 = hsum256_epi32(acc0);
            let qd1 = hsum256_epi32(acc1);
            let ms0 = k4_min_dot_sse(m0, bs8);
            let ms1 = k4_min_dot_sse(m1, bs8);
            tot0 += block.d * (d0 * (qd0 as f32) - dmin0 * (ms0 as f32));
            tot1 += block.d * (d1 * (qd1 as f32) - dmin1 * (ms1 as f32));
            p0 = p0.add(176);
            p1 = p1.add(176);
        }
    }
    (tot0, tot1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_1row_q5_k_q8_k_avx2(mut p0: *const u8, blocks: &[Q8KBlock]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mut tot0 = 0.0_f32;

    for block in blocks {
        let (sc0, m0) = unsafe { unpack_k4_scales_u64(p0.add(4)) };
        let qhv0 = unsafe { _mm256_loadu_si256(p0.add(16).cast::<__m256i>()) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        unsafe {
            acc0 = q5k_group_acc::<0>(
                p0.add(48),
                qhv0,
                _mm256_load_si256(qs_act.cast()),
                _mm256_load_si256(qs_act.add(32).cast()),
                mask_0f,
                (sc0 & 0xff) as i16,
                ((sc0 >> 8) & 0xff) as i16,
                acc0,
            );
            acc0 = q5k_group_acc::<1>(
                p0.add(80),
                qhv0,
                _mm256_load_si256(qs_act.add(64).cast()),
                _mm256_load_si256(qs_act.add(96).cast()),
                mask_0f,
                ((sc0 >> 16) & 0xff) as i16,
                ((sc0 >> 24) & 0xff) as i16,
                acc0,
            );
            acc0 = q5k_group_acc::<2>(
                p0.add(112),
                qhv0,
                _mm256_load_si256(qs_act.add(128).cast()),
                _mm256_load_si256(qs_act.add(160).cast()),
                mask_0f,
                ((sc0 >> 32) & 0xff) as i16,
                ((sc0 >> 40) & 0xff) as i16,
                acc0,
            );
            acc0 = q5k_group_acc::<3>(
                p0.add(144),
                qhv0,
                _mm256_load_si256(qs_act.add(192).cast()),
                _mm256_load_si256(qs_act.add(224).cast()),
                mask_0f,
                ((sc0 >> 48) & 0xff) as i16,
                ((sc0 >> 56) & 0xff) as i16,
                acc0,
            );
            let bs8 = _mm_load_si128(block.bsums32.as_ptr().cast::<__m128i>());
            let (d0, dmin0) = f16_pair_to_f32(p0);
            let qd0 = hsum256_epi32(acc0);
            let ms0 = k4_min_dot_sse(m0, bs8);
            tot0 += block.d * (d0 * (qd0 as f32) - dmin0 * (ms0 as f32));
            p0 = p0.add(176);
        }
    }
    tot0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn q6k_scale_pair(lo_sc: u8, hi_sc: u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let lo = _mm_set1_epi16(i16::from(lo_sc as i8));
    let hi = _mm_set1_epi16(i16::from(hi_sc as i8));
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn q6k_half_acc(
    ql_ptr: *const u8,
    qh_ptr: *const u8,
    sc_ptr: *const u8,
    qx0: std::arch::x86_64::__m256i,
    qx1: std::arch::x86_64::__m256i,
    qx2: std::arch::x86_64::__m256i,
    qx3: std::arch::x86_64::__m256i,
    acc: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0c);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mask_c0 = _mm256_set1_epi8(0xc0u8 as i8);
    unsafe {
        let ql0 = _mm256_loadu_si256(ql_ptr.cast::<__m256i>());
        let ql1 = _mm256_loadu_si256(ql_ptr.add(32).cast::<__m256i>());
        let qh0 = _mm256_loadu_si256(qh_ptr.cast::<__m256i>());

        let q1 = _mm256_or_si256(
            _mm256_and_si256(ql0, mask_0f),
            _mm256_slli_epi16(_mm256_and_si256(qh0, mask_03), 4),
        );
        let q2 = _mm256_or_si256(
            _mm256_and_si256(ql1, mask_0f),
            _mm256_slli_epi16(_mm256_and_si256(qh0, mask_0c), 2),
        );
        let q3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
            _mm256_and_si256(qh0, mask_30),
        );
        let q4 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
            _mm256_srli_epi16(_mm256_and_si256(qh0, mask_c0), 2),
        );

        let s1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(q1, qx0),
            q6k_scale_pair(*sc_ptr, *sc_ptr.add(1)),
        );
        let s2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(q2, qx1),
            q6k_scale_pair(*sc_ptr.add(2), *sc_ptr.add(3)),
        );
        let s3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(q3, qx2),
            q6k_scale_pair(*sc_ptr.add(4), *sc_ptr.add(5)),
        );
        let s4 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(q4, qx3),
            q6k_scale_pair(*sc_ptr.add(6), *sc_ptr.add(7)),
        );
        _mm256_add_epi32(
            acc,
            _mm256_add_epi32(_mm256_add_epi32(s1, s2), _mm256_add_epi32(s3, s4)),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_2rows_q6_k_q8_k_avx2(
    mut p0: *const u8,
    mut p1: *const u8,
    blocks: &[Q8KBlock],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mut tot0 = 0.0_f32;
    let mut tot1 = 0.0_f32;

    for block in blocks {
        let bs16 = unsafe { _mm256_load_si256(block.bsums.as_ptr().cast::<__m256i>()) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();

        for half in 0..2 {
            let base = half * 128;
            unsafe {
                let qx0 = _mm256_load_si256(qs_act.add(base).cast::<__m256i>());
                let qx1 = _mm256_load_si256(qs_act.add(base + 32).cast::<__m256i>());
                let qx2 = _mm256_load_si256(qs_act.add(base + 64).cast::<__m256i>());
                let qx3 = _mm256_load_si256(qs_act.add(base + 96).cast::<__m256i>());
                acc0 = q6k_half_acc(
                    p0.add(half * 64),
                    p0.add(128 + half * 32),
                    p0.add(192 + half * 8),
                    qx0,
                    qx1,
                    qx2,
                    qx3,
                    acc0,
                );
                acc1 = q6k_half_acc(
                    p1.add(half * 64),
                    p1.add(128 + half * 32),
                    p1.add(192 + half * 8),
                    qx0,
                    qx1,
                    qx2,
                    qx3,
                    acc1,
                );
            }
        }
        unsafe {
            let sc0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(192).cast()));
            let sc1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(192).cast()));
            let z0 = _mm256_slli_epi32(_mm256_madd_epi16(sc0, bs16), 5);
            let z1 = _mm256_slli_epi32(_mm256_madd_epi16(sc1, bs16), 5);
            let dot0 = hsum256_epi32(_mm256_sub_epi32(acc0, z0));
            let dot1 = hsum256_epi32(_mm256_sub_epi32(acc1, z1));
            let d0 = f16_one_to_f32(p0.add(208));
            let d1 = f16_one_to_f32(p1.add(208));
            tot0 += block.d * (d0 * (dot0 as f32));
            tot1 += block.d * (d1 * (dot1 as f32));
            p0 = p0.add(210);
            p1 = p1.add(210);
        }
    }
    (tot0, tot1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_1row_q6_k_q8_k_avx2(mut p0: *const u8, blocks: &[Q8KBlock]) -> f32 {
    use std::arch::x86_64::*;
    let mut tot0 = 0.0_f32;

    for block in blocks {
        let bs16 = unsafe { _mm256_load_si256(block.bsums.as_ptr().cast::<__m256i>()) };
        let qs_act = block.qs.as_ptr();
        let mut acc0 = _mm256_setzero_si256();
        for half in 0..2 {
            let base = half * 128;
            unsafe {
                let qx0 = _mm256_load_si256(qs_act.add(base).cast::<__m256i>());
                let qx1 = _mm256_load_si256(qs_act.add(base + 32).cast::<__m256i>());
                let qx2 = _mm256_load_si256(qs_act.add(base + 64).cast::<__m256i>());
                let qx3 = _mm256_load_si256(qs_act.add(base + 96).cast::<__m256i>());
                acc0 = q6k_half_acc(
                    p0.add(half * 64),
                    p0.add(128 + half * 32),
                    p0.add(192 + half * 8),
                    qx0,
                    qx1,
                    qx2,
                    qx3,
                    acc0,
                );
            }
        }
        unsafe {
            let sc0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(192).cast()));
            let z0 = _mm256_slli_epi32(_mm256_madd_epi16(sc0, bs16), 5);
            let dot0 = hsum256_epi32(_mm256_sub_epi32(acc0, z0));
            let d0 = f16_one_to_f32(p0.add(208));
            tot0 += block.d * (d0 * (dot0 as f32));
            p0 = p0.add(210);
        }
    }
    tot0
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

    #[test]
    fn q8k_quantize_and_kquant_kernels_match_scalar_bit_for_bit_and_track_f32() {
        let cols = 512usize;
        let rows = 11usize; // 覆盖 4 行展开 + 余数 3 行
        let mut x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.053).sin() * 2.5)
            .collect();
        x[17] = -0.0;
        x[300] = 19.25;

        let mut act = Q8KActivation::default();
        act.quantize(&x);
        let mut ref_blocks = vec![Q8KBlock::default(); cols / 256];
        for (chunk, blk) in x.chunks_exact(256).zip(ref_blocks.iter_mut()) {
            quantize_block_q8k_scalar(chunk, blk);
        }
        assert_eq!(act.blocks.len(), ref_blocks.len());
        for (a, b) in act.blocks.iter().zip(&ref_blocks) {
            assert_eq!(a.qs, b.qs);
            assert_eq!(a.bsums, b.bsums);
            assert_eq!(a.bsums32, b.bsums32);
            assert_eq!(a.d.to_bits(), b.d.to_bits());
        }

        // 还原 Q8_K 量化后的精确浮点向量：Q8_K 整型点积必须与 f32 参考核在 x_q 上高度一致（< 1e-5）。
        let mut x_q = vec![0.0_f32; cols];
        for (b, blk) in act.blocks.iter().enumerate() {
            for i in 0..256 {
                x_q[b * 256 + i] = blk.d * f32::from(blk.qs[i]);
            }
        }

        let bias: Vec<f32> = (0..rows).map(|r| (r as f32 - 5.0) * 0.125).collect();
        let half_one = f32_to_f16(0.25).to_le_bytes();
        let half_min = f32_to_f16(0.125).to_le_bytes();

        for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            let rb = ty.row_bytes(cols).unwrap();
            let tb = ty.type_bytes();
            let n_blocks = cols / 256;
            let mut raw = vec![0u8; rows * rb];
            for r in 0..rows {
                for b in 0..n_blocks {
                    let blk = &mut raw[r * rb + b * tb..r * rb + (b + 1) * tb];
                    for (i, byte) in blk.iter_mut().enumerate() {
                        *byte = ((r * 97 + b * 37 + i * 73 + 19) & 0xff) as u8;
                    }
                    match ty {
                        GgmlType::Q4K | GgmlType::Q5K => {
                            blk[0..2].copy_from_slice(&half_one);
                            blk[2..4].copy_from_slice(&half_min);
                        }
                        GgmlType::Q6K => {
                            blk[208..210].copy_from_slice(&half_one);
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let mat = GgufMatrix::new(ty, rows, cols, raw).unwrap();
            assert!(mat.uses_q8k());

            // 1) 标量 Q8_K 与 AVX2 4 行展开逐位一致（0 ULP）
            let mut dispatched = vec![0.0_f32; rows];
            unsafe {
                mat.compute_rows_q8k(
                    std::slice::from_ref(&act),
                    0..rows,
                    Some(&bias),
                    dispatched.as_mut_ptr(),
                    rows,
                );
            }
            for r in 0..rows {
                let row_bytes = &mat.bytes[r * rb..(r + 1) * rb];
                let expected_q8k = dot_row_q8k_scalar(ty, row_bytes, &ref_blocks) + bias[r];
                assert_eq!(
                    dispatched[r].to_bits(),
                    expected_q8k.to_bits(),
                    "{ty:?} row {r}: dispatched={} vs scalar={expected_q8k}",
                    dispatched[r]
                );
                // 2) 代数恒等式校验：dot_q8k(w, q(x)) == dot_f32(w, dequant(q(x)))（仅浮点舍入差）
                let exact_on_xq = dot_row(ty, row_bytes, &x_q) + bias[r];
                let scale = exact_on_xq.abs().max(1.0);
                assert!(
                    (dispatched[r] - exact_on_xq).abs() <= 1e-4 * scale,
                    "{ty:?} row {r}: q8k={} vs exact_on_xq={exact_on_xq}",
                    dispatched[r]
                );
            }

            // 3) 多 token prefill 路径（经 linear_many）与单 token 逐位一致
            let x2: Vec<f32> = x
                .iter()
                .copied()
                .chain(x.iter().map(|v| -0.5 * v))
                .collect();
            let weight = Weight::Gguf(mat);
            let batched = crate::q4::linear(&weight, rows, cols, &x2, Some(&bias));
            let single0 = crate::q4::linear(&weight, rows, cols, &x2[..cols], Some(&bias));
            let single1 = crate::q4::linear(&weight, rows, cols, &x2[cols..], Some(&bias));
            for i in 0..rows {
                assert_eq!(batched[i].to_bits(), single0[i].to_bits());
                assert_eq!(batched[rows + i].to_bits(), single1[i].to_bits());
            }
        }
    }

    #[test]
    fn rejects_crafted_gguf_oom_and_deep_nesting() {
        use crate::storage::MemoryStorage;
        // 1) tensor_count 远超文件长度。
        let mut huge_tensors = Vec::new();
        huge_tensors.extend_from_slice(b"GGUF");
        huge_tensors.extend_from_slice(&3u32.to_le_bytes());
        huge_tensors.extend_from_slice(&u64::MAX.to_le_bytes()); // tensor_count
        huge_tensors.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        assert!(Gguf::from_storage(Arc::new(MemoryStorage::new("bad", huge_tensors))).is_err());

        // 2) 深度嵌套数组（> 32 层）不得触发栈溢出：vtype=9，重复 40 次 (elem_type=9, count=1)。
        let mut nested = Vec::new();
        nested.extend_from_slice(b"GGUF");
        nested.extend_from_slice(&3u32.to_le_bytes());
        nested.extend_from_slice(&0u64.to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes()); // kv_count = 1
        nested.extend_from_slice(&1u64.to_le_bytes()); // key len = 1
        nested.push(b'k');
        nested.extend_from_slice(&9u32.to_le_bytes());
        for _ in 0..40 {
            nested.extend_from_slice(&9u32.to_le_bytes());
            nested.extend_from_slice(&1u64.to_le_bytes());
        }
        nested.extend_from_slice(&0u32.to_le_bytes());
        nested.extend_from_slice(&0u64.to_le_bytes());
        assert!(Gguf::from_storage(Arc::new(MemoryStorage::new("nest", nested))).is_err());
    }
}
