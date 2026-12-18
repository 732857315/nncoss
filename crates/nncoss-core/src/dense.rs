//! 稠密 `.nncossllm` 模型的只读配置、头部解析、RoPE 表与张量视图抽象。
//!
//! 放进零依赖底座 `nncoss-core` 后，`nncoss-gpu` 与 `nncoss-nn` 无需反向依赖 `nncoss-llm`，
//! 整个框架形成严格无环的金字塔分层：`nncoss-core ← nncoss-gpu ← nncoss-nn ← nncoss-llm`。

use crate::math::{Bf16, pow64, sin_cos64};
use crate::q4::{GROUP_SIZE, Q4Matrix, Weight, groups as q4_groups};
use crate::q8::Q8Matrix;
use crate::{Error, KvPrecision, Result, RopeMode};

pub const MODEL_MAGIC: &[u8; 8] = b"NNCSLLM\0";
pub const MODEL_FORMAT_VERSION: u32 = 1;
pub const MODEL_ARCHITECTURE: u32 = 1;

pub const FLAG_TIED_EMBEDDINGS: u32 = 1;
pub const FLAG_QKV_BIAS: u32 = 2;
pub const FLAG_QK_NORM: u32 = 4;
pub const FLAG_Q4_WEIGHTS: u32 = 8;
/// 7 个投影矩阵为分块 INT8，默认 64 元素一块；嵌入、LM Head 与归一化默认为 f32。
pub const FLAG_INT8_WEIGHTS: u32 = 32;
/// 与 `FLAG_INT8_WEIGHTS` 一起使用：块长改为 32（GGUF Q8_0）。
pub const FLAG_INT8_BLOCK32: u32 = 64;
/// 与 `FLAG_INT8_WEIGHTS` 一起使用：嵌入与 LM Head 也用同样的 INT8 分块。
pub const FLAG_INT8_EMBEDDINGS: u32 = 128;
/// 嵌入与 LM Head 以 bf16 存储，每个值 2 字节。
pub const FLAG_BF16_EMBEDDINGS: u32 = 256;

pub const KNOWN_FLAGS: u32 = FLAG_TIED_EMBEDDINGS
    | FLAG_QKV_BIAS
    | FLAG_QK_NORM
    | FLAG_Q4_WEIGHTS
    | FLAG_INT8_WEIGHTS
    | FLAG_INT8_BLOCK32
    | FLAG_INT8_EMBEDDINGS
    | FLAG_BF16_EMBEDDINGS;

pub const HEADER_BYTES: usize = 64;
/// 头部中中间层宽度字段（`intermediate_size: u32`）的字节偏移。
pub const INTERMEDIATE_SIZE_OFFSET: usize = 24;
/// 头部中层数字段（`layer_count: u32`）的字节偏移。
pub const LAYER_COUNT_OFFSET: usize = 28;
/// CPU 与 GPU 注意力分段合并时每段的位置数。
pub const ATTENTION_CHUNK: usize = 256;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layer_count: usize,
    pub head_count: usize,
    pub kv_head_count: usize,
    pub head_dim: usize,
    pub max_context: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub rope_mode: RopeMode,
    pub tied_embeddings: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub quantized: bool,
    /// 投影矩阵为 INT8；与 Q4（`quantized`）互斥。
    pub int8: bool,
    /// INT8 的块长（32 或 64）；不是 INT8 模型时为 0。
    pub int8_block: usize,
    /// 嵌入与 LM Head 也为 INT8。
    pub int8_embeddings: bool,
    /// 嵌入与 LM Head 为 bf16；与 Q4、INT8 嵌入互斥。
    pub bf16_embeddings: bool,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.layer_count == 0
            || self.head_count == 0
            || self.kv_head_count == 0
            || self.head_dim == 0
            || self.max_context == 0
        {
            return Err(Error::InvalidModel("模型维度必须为非零值"));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(Error::InvalidModel("RoPE head_dim 必须为偶数"));
        }
        if !self.head_count.is_multiple_of(self.kv_head_count) {
            return Err(Error::InvalidModel(
                "head_count 必须能被 kv_head_count 整除",
            ));
        }
        self.head_count
            .checked_mul(self.head_dim)
            .ok_or(Error::InvalidModel("Q 维度溢出"))?;
        self.kv_head_count
            .checked_mul(self.head_dim)
            .ok_or(Error::InvalidModel("K/V 维度溢出"))?;
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Error::InvalidModel("norm_eps 必须为正有限值"));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::InvalidModel("rope_theta 必须为正有限值"));
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.head_count * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_head_count * self.head_dim
    }
}

/// 只读模型文件开头的 [`HEADER_BYTES`] 个字节，得到配置（不加载权重）。
pub fn read_header(bytes: &[u8]) -> Result<Config> {
    parse_header(
        bytes
            .get(..HEADER_BYTES)
            .ok_or(Error::InvalidModel("模型头部被截断"))?,
    )
}

/// 逐字段解析 `.nncossllm` 头部（对截断输入也优先报告已读出的魔数／版本／架构错误）。
pub fn parse_header(bytes: &[u8]) -> Result<Config> {
    let mut pos = 0usize;
    let mut take = |len: usize| -> Result<&[u8]> {
        let end = pos
            .checked_add(len)
            .ok_or(Error::InvalidModel("模型长度溢出"))?;
        if end > bytes.len() {
            return Err(Error::InvalidModel("模型数据被截断"));
        }
        let slice = &bytes[pos..end];
        pos = end;
        Ok(slice)
    };
    if take(MODEL_MAGIC.len())? != MODEL_MAGIC {
        return Err(Error::InvalidModel("magic 不匹配"));
    }
    let mut read_u32 = || -> Result<u32> {
        let b = take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let version = read_u32()?;
    if version != MODEL_FORMAT_VERSION {
        return Err(Error::Unsupported("模型格式版本"));
    }
    let architecture = read_u32()?;
    if architecture != MODEL_ARCHITECTURE {
        return Err(Error::Unsupported("模型架构"));
    }
    let vocab_size = read_u32()? as usize;
    let hidden_size = read_u32()? as usize;
    let intermediate_size = read_u32()? as usize;
    let layer_count = read_u32()? as usize;
    let head_count = read_u32()? as usize;
    let kv_head_count = read_u32()? as usize;
    let head_dim = read_u32()? as usize;
    let max_context = read_u32()? as usize;
    let flags = read_u32()?;
    if flags & !KNOWN_FLAGS != 0 {
        return Err(Error::Unsupported("模型 flags"));
    }
    if flags & FLAG_Q4_WEIGHTS != 0 && flags & FLAG_INT8_WEIGHTS != 0 {
        return Err(Error::InvalidModel("Q4 与 INT8 权重不能同时使用"));
    }
    if flags & FLAG_INT8_WEIGHTS == 0 && flags & (FLAG_INT8_BLOCK32 | FLAG_INT8_EMBEDDINGS) != 0 {
        return Err(Error::InvalidModel("INT8 块长与嵌入标志需要 INT8 权重"));
    }
    if flags & FLAG_BF16_EMBEDDINGS != 0 && flags & (FLAG_Q4_WEIGHTS | FLAG_INT8_EMBEDDINGS) != 0 {
        return Err(Error::InvalidModel(
            "bf16 嵌入不能与 Q4 权重或 INT8 嵌入同时使用",
        ));
    }
    let int8 = flags & FLAG_INT8_WEIGHTS != 0;
    let rope_mode = RopeMode::try_from(read_u32()?)?;
    let norm_eps = f32::from_bits(read_u32()?);
    let rope_theta = f32::from_bits(read_u32()?);
    let config = Config {
        vocab_size,
        hidden_size,
        intermediate_size,
        layer_count,
        head_count,
        kv_head_count,
        head_dim,
        max_context,
        norm_eps,
        rope_theta,
        rope_mode,
        tied_embeddings: flags & FLAG_TIED_EMBEDDINGS != 0,
        qkv_bias: flags & FLAG_QKV_BIAS != 0,
        qk_norm: flags & FLAG_QK_NORM != 0,
        quantized: flags & FLAG_Q4_WEIGHTS != 0,
        int8,
        int8_block: match (int8, flags & FLAG_INT8_BLOCK32 != 0) {
            (false, _) => 0,
            (true, true) => 32,
            (true, false) => 64,
        },
        int8_embeddings: flags & FLAG_INT8_EMBEDDINGS != 0,
        bf16_embeddings: flags & FLAG_BF16_EMBEDDINGS != 0,
    };
    config.validate()?;
    Ok(config)
}

/// 量化模型默认用 f16 KV Cache，f32 模型用 f32。
pub fn default_kv_precision(config: &Config) -> KvPrecision {
    if config.quantized || config.int8 {
        KvPrecision::F16
    } else {
        KvPrecision::F32
    }
}

/// RoPE 逆频率表（跨 CPU / GPU / WASM 逐位一致）。
pub fn rope_frequencies(head_dim: usize, theta: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|index| {
            let power = (2 * index) as f32 / head_dim as f32;
            1.0 / pow64(f64::from(theta), f64::from(power)) as f32
        })
        .collect()
}

/// 第 `position` 个位置的 RoPE 表：`head_dim / 2` 个 `(sin, cos)`。
pub fn rope_table_into(frequencies: &[f32], position: usize, table: &mut Vec<(f32, f32)>) {
    table.clear();
    table.extend(frequencies.iter().map(|frequency| {
        let angle = position as f32 * frequency;
        let (sine, cosine) = sin_cos64(f64::from(angle));
        (sine as f32, cosine as f32)
    }));
}

/// 第 `position` 个位置的 RoPE 表：`head_dim / 2` 个 `(sin, cos)`。
pub fn rope_table(config: &Config, position: usize) -> Vec<(f32, f32)> {
    let frequencies = rope_frequencies(config.head_dim, config.rope_theta);
    let mut table = Vec::with_capacity(frequencies.len());
    rope_table_into(&frequencies, position, &mut table);
    table
}

/// 一个矩阵的只读视图：`rows × columns`，行主序。
#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    pub rows: usize,
    pub columns: usize,
    pub data: Tensor<'a>,
    weight: &'a Weight,
}

impl TensorView<'_> {
    /// 还原成 f32（行主序），与 CPU 推理逐位一致。
    pub fn to_f32(&self) -> Vec<f32> {
        let mut output = vec![0.0; self.rows * self.columns];
        if self.columns > 0 {
            for (row, values) in output.chunks_exact_mut(self.columns).enumerate() {
                self.weight.row_into(row, values);
            }
        }
        output
    }
}

#[derive(Clone, Copy)]
pub enum Tensor<'a> {
    F32(&'a [f32]),
    /// bf16 的位模式。
    Bf16(&'a [u16]),
    Int8(Int8Tensor<'a>),
    Q4(Q4Tensor<'a>),
    Gguf(&'a crate::GgufMatrix),
}

/// INT8 分块矩阵的只读视图。
#[derive(Clone, Copy)]
pub struct Int8Tensor<'a> {
    matrix: &'a Q8Matrix,
}

impl Int8Tensor<'_> {
    pub fn block(&self) -> usize {
        self.matrix.block()
    }

    pub fn blocks(&self) -> usize {
        self.matrix.columns.div_ceil(self.block())
    }

    pub fn row_major(&self) -> (Vec<i8>, Vec<f32>) {
        self.matrix.row_major()
    }
}

/// Q4 矩阵的只读视图。
#[derive(Clone, Copy)]
pub struct Q4Tensor<'a> {
    matrix: &'a Q4Matrix,
}

impl Q4Tensor<'_> {
    pub const GROUP: usize = GROUP_SIZE;

    pub fn groups(&self) -> usize {
        q4_groups(self.matrix.columns)
    }

    pub fn row_scale(&self, row: usize) -> f32 {
        self.matrix.row_scale(row)
    }

    pub fn row_codes(&self, row: usize) -> &[u8] {
        self.matrix.row_codes(row)
    }

    pub fn row_nibbles(&self, row: usize) -> &[u8] {
        self.matrix.row_nibbles(row)
    }
}

pub fn tensor_view(weight: &Weight, rows: usize, columns: usize) -> TensorView<'_> {
    let data = match weight {
        Weight::F32(values) => Tensor::F32(values),
        Weight::BF16(values) => Tensor::Bf16(bf16_bits(values)),
        Weight::Q8(matrix) => Tensor::Int8(Int8Tensor { matrix }),
        Weight::Q4(matrix) => Tensor::Q4(Q4Tensor { matrix }),
        Weight::Gguf(matrix) => Tensor::Gguf(matrix),
    };
    TensorView {
        rows,
        columns,
        data,
        weight,
    }
}

fn bf16_bits(values: &[Bf16]) -> &[u16] {
    // Bf16 是 #[repr(transparent)] 的 u16。
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

/// 一个标准稠密解码层的只读权重视图。
pub struct LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub o: TensorView<'a>,
    pub ffn_norm: &'a [f32],
    pub gate: TensorView<'a>,
    pub up: TensorView<'a>,
    pub down: TensorView<'a>,
    pub attention_skipped: bool,
    pub mlp_skipped: bool,
}

/// 稠密 Transformer 模型的只读视图接口（由 `nncoss_llm::Model` 实现，供 `nncoss-gpu` 上传权重）。
pub trait DenseModelView {
    fn config(&self) -> &Config;
    fn embedding(&self) -> TensorView<'_>;
    fn lm_head(&self) -> TensorView<'_>;
    fn final_norm(&self) -> &[f32];
    fn layer(&self, index: usize) -> LayerView<'_>;
}

impl<T: DenseModelView + ?Sized> DenseModelView for std::sync::Arc<T> {
    fn config(&self) -> &Config {
        (**self).config()
    }

    fn embedding(&self) -> TensorView<'_> {
        (**self).embedding()
    }

    fn lm_head(&self) -> TensorView<'_> {
        (**self).lm_head()
    }

    fn final_norm(&self) -> &[f32] {
        (**self).final_norm()
    }

    fn layer(&self, index: usize) -> LayerView<'_> {
        (**self).layer(index)
    }
}
