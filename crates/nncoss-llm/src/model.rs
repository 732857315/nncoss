use crate::math::Bf16;
use crate::q4::{Weight, matrix_bytes as q4_matrix_bytes};
use crate::q8::matrix_bytes as q8_matrix_bytes;
use crate::sparse::ColumnWeights;
use crate::{Error, MODEL_FORMAT_VERSION, Result};

pub(crate) const MODEL_MAGIC: &[u8; 8] = b"NNCSLLM\0";
const MODEL_ARCHITECTURE: u32 = 1;
const FLAG_TIED_EMBEDDINGS: u32 = 1;
const FLAG_QKV_BIAS: u32 = 2;
const FLAG_QK_NORM: u32 = 4;
const FLAG_Q4_WEIGHTS: u32 = 8;
/// 7 个投影矩阵为分块 INT8（见 q8.rs），默认 64 元素一块；嵌入、LM Head 与归一化默认为 f32。
const FLAG_INT8_WEIGHTS: u32 = 32;
/// 与 FLAG_INT8_WEIGHTS 一起使用：块长改为 32（GGUF Q8_0）。
const FLAG_INT8_BLOCK32: u32 = 64;
/// 与 FLAG_INT8_WEIGHTS 一起使用：嵌入与 LM Head 也用同样的 INT8 分块（GGUF Q8_0 模型的做法）。
const FLAG_INT8_EMBEDDINGS: u32 = 128;
/// 嵌入与 LM Head 以 bf16 存储，每个值 2 字节。ncnn 模型的嵌入本来就是 bf16，原样保留即可，
/// 计算时精确扩展成 f32：结果与存成 f32 的同一模型逐位相同，LM Head 每个 token 少读一半字节。
const FLAG_BF16_EMBEDDINGS: u32 = 256;
const KNOWN_FLAGS: u32 = FLAG_TIED_EMBEDDINGS
    | FLAG_QKV_BIAS
    | FLAG_QK_NORM
    | FLAG_Q4_WEIGHTS
    | FLAG_INT8_WEIGHTS
    | FLAG_INT8_BLOCK32
    | FLAG_INT8_EMBEDDINGS
    | FLAG_BF16_EMBEDDINGS;
const HEADER_LENGTH: usize = 64;
const VALUE_LENGTH: usize = 4;
const BF16_LENGTH: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RopeMode {
    HalfSplit = 0,
    Interleaved = 1,
}

impl TryFrom<u32> for RopeMode {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::HalfSplit),
            1 => Ok(Self::Interleaved),
            _ => Err(Error::Unsupported("RoPE 模式")),
        }
    }
}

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
    fn validate(&self) -> Result<()> {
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
        if self.head_dim % 2 != 0 {
            return Err(Error::InvalidModel("RoPE head_dim 必须为偶数"));
        }
        if self.head_count % self.kv_head_count != 0 {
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

#[derive(Debug, Default)]
pub(crate) struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub q_proj: Weight,
    pub k_proj: Weight,
    pub v_proj: Weight,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub o_proj: Weight,
    pub ffn_norm: Vec<f32>,
    pub gate_proj: Weight,
    pub up_proj: Weight,
    pub down_proj: Weight,
    /// o_proj 全为零：注意力子层的输出恒为零，前向时整块跳过，也不写入这一层的 KV Cache。
    pub attn_skipped: bool,
    /// down_proj 全为零：MLP 子层的输出恒为零，前向时整块跳过。
    pub mlp_skipped: bool,
}

impl LayerWeights {
    /// 根据输出投影是否全为零，标记可以整块跳过的子层。删去子层可用 nncoss-edit 把输出投影置零。
    pub(crate) fn refresh_skips(&mut self) {
        self.attn_skipped = self.o_proj.is_zero();
        self.mlp_skipped = self.down_proj.is_zero();
    }
}

/// 头部中层数字段（`layer_count: u32`）的字节偏移。
pub const LAYER_COUNT_OFFSET: usize = 28;
/// 头部中中间层宽度字段（`intermediate_size: u32`）的字节偏移。
pub const INTERMEDIATE_SIZE_OFFSET: usize = 24;

#[derive(Debug)]
pub struct Model {
    pub(crate) config: Config,
    pub(crate) token_embedding: Weight,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) lm_head: Option<Weight>,
    /// 按列存放的权重副本，按部位（qkv、gate/up、head）惰性建立（见 sparse.rs）。
    pub(crate) columns: ColumnWeights,
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut loader = ModelLoader::new(bytes.len());
        loader.write(bytes)?;
        loader.finish()
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 嵌入表的第 `token` 行（量化存储时还原成 f32），写入长度为 hidden_size 的 `output`。
    pub fn embedding_into(&self, token: u32, output: &mut [f32]) -> Result<()> {
        if token as usize >= self.config.vocab_size {
            return Err(Error::TokenOutOfRange(token));
        }
        if output.len() != self.config.hidden_size {
            return Err(Error::InvalidArgument("输出长度必须等于 hidden_size"));
        }
        self.token_embedding.row_into(token as usize, output);
        Ok(())
    }

    pub(crate) fn head(&self) -> &Weight {
        self.lm_head.as_ref().unwrap_or(&self.token_embedding)
    }

    /// 按列存放的权重副本（按部位惰性建立，只支持 Q4）。
    pub(crate) fn column_qkv(&self) -> Option<&[crate::sparse::ColumnMatrix]> {
        self.columns.qkv(self)
    }

    pub(crate) fn column_gate_up(&self) -> Option<&[crate::sparse::ColumnMatrix]> {
        self.columns.gate_up(self)
    }

    pub(crate) fn column_head(&self) -> Option<&crate::sparse::ColumnMatrix> {
        self.columns.head(self)
    }
}

/// 模型文件开头固定长度的头部字节数（见 [`read_header`]）。
pub const HEADER_BYTES: usize = HEADER_LENGTH;

/// 只读模型文件开头的 [`HEADER_BYTES`] 个字节，得到配置（不加载权重），用于列出与检查模型。
pub fn read_header(bytes: &[u8]) -> Result<Config> {
    parse_header(
        bytes
            .get(..HEADER_LENGTH)
            .ok_or(Error::InvalidModel("模型头部被截断"))?,
    )
}

fn parse_header(bytes: &[u8]) -> Result<Config> {
    let mut reader = Reader::new(bytes);
    if reader.take(MODEL_MAGIC.len())? != MODEL_MAGIC {
        return Err(Error::InvalidModel("magic 不匹配"));
    }
    let version = reader.read_u32()?;
    if version != MODEL_FORMAT_VERSION {
        return Err(Error::Unsupported("模型格式版本"));
    }
    let architecture = reader.read_u32()?;
    if architecture != MODEL_ARCHITECTURE {
        return Err(Error::Unsupported("模型架构"));
    }
    let vocab_size = reader.read_u32()? as usize;
    let hidden_size = reader.read_u32()? as usize;
    let intermediate_size = reader.read_u32()? as usize;
    let layer_count = reader.read_u32()? as usize;
    let head_count = reader.read_u32()? as usize;
    let kv_head_count = reader.read_u32()? as usize;
    let head_dim = reader.read_u32()? as usize;
    let max_context = reader.read_u32()? as usize;
    let flags = reader.read_u32()?;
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
    let rope_mode = RopeMode::try_from(reader.read_u32()?)?;
    let norm_eps = reader.read_f32()?;
    let rope_theta = reader.read_f32()?;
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

fn area(rows: usize, columns: usize) -> Result<usize> {
    rows.checked_mul(columns)
        .ok_or(Error::InvalidModel("张量尺寸溢出"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    TokenEmbedding,
    AttnNorm,
    QProj,
    KProj,
    VProj,
    QBias,
    KBias,
    VBias,
    QNorm,
    KNorm,
    OProj,
    FfnNorm,
    GateProj,
    UpProj,
    DownProj,
    FinalNorm,
    LmHead,
}

impl Slot {
    fn shape(self, config: &Config) -> (usize, usize) {
        let hidden = config.hidden_size;
        match self {
            Self::TokenEmbedding | Self::LmHead => (config.vocab_size, hidden),
            Self::AttnNorm | Self::FfnNorm | Self::FinalNorm => (1, hidden),
            Self::QProj => (config.q_dim(), hidden),
            Self::KProj | Self::VProj => (config.kv_dim(), hidden),
            Self::QBias => (1, config.q_dim()),
            Self::KBias | Self::VBias => (1, config.kv_dim()),
            Self::QNorm | Self::KNorm => (1, config.head_dim),
            Self::OProj => (hidden, config.q_dim()),
            Self::GateProj | Self::UpProj => (config.intermediate_size, hidden),
            Self::DownProj => (hidden, config.intermediate_size),
        }
    }

    fn value_count(self, config: &Config) -> Result<usize> {
        let (rows, columns) = self.shape(config);
        area(rows, columns)
    }

    fn is_matrix(self) -> bool {
        matches!(
            self,
            Self::TokenEmbedding
                | Self::QProj
                | Self::KProj
                | Self::VProj
                | Self::OProj
                | Self::GateProj
                | Self::UpProj
                | Self::DownProj
                | Self::LmHead
        )
    }

    fn is_projection(self) -> bool {
        self.is_matrix() && !matches!(self, Self::TokenEmbedding | Self::LmHead)
    }

    fn is_int8(self, config: &Config) -> bool {
        config.int8 && (self.is_projection() || (config.int8_embeddings && self.is_matrix()))
    }

    fn is_bf16(self, config: &Config) -> bool {
        config.bf16_embeddings && matches!(self, Self::TokenEmbedding | Self::LmHead)
    }

    fn byte_count(self, config: &Config) -> Result<usize> {
        let (rows, columns) = self.shape(config);
        if config.quantized && self.is_matrix() {
            q4_matrix_bytes(rows, columns).ok_or(Error::InvalidModel("Q4 张量尺寸溢出"))
        } else if self.is_int8(config) {
            q8_matrix_bytes(rows, columns, config.int8_block)
                .ok_or(Error::InvalidModel("INT8 张量尺寸溢出"))
        } else if self.is_bf16(config) {
            self.value_count(config)?
                .checked_mul(BF16_LENGTH)
                .ok_or(Error::InvalidModel("张量尺寸溢出"))
        } else {
            self.value_count(config)?
                .checked_mul(VALUE_LENGTH)
                .ok_or(Error::InvalidModel("张量尺寸溢出"))
        }
    }

    fn next(self, config: &Config, finished_layers: usize) -> Option<Self> {
        let after_projections = if config.qk_norm {
            Self::QNorm
        } else {
            Self::OProj
        };
        Some(match self {
            Self::TokenEmbedding => Self::AttnNorm,
            Self::AttnNorm => Self::QProj,
            Self::QProj => Self::KProj,
            Self::KProj => Self::VProj,
            Self::VProj if config.qkv_bias => Self::QBias,
            Self::VProj => after_projections,
            Self::QBias => Self::KBias,
            Self::KBias => Self::VBias,
            Self::VBias => after_projections,
            Self::QNorm => Self::KNorm,
            Self::KNorm => Self::OProj,
            Self::OProj => Self::FfnNorm,
            Self::FfnNorm => Self::GateProj,
            Self::GateProj => Self::UpProj,
            Self::UpProj => Self::DownProj,
            Self::DownProj if finished_layers < config.layer_count => Self::AttnNorm,
            Self::DownProj => Self::FinalNorm,
            Self::FinalNorm if config.tied_embeddings => return None,
            Self::FinalNorm => Self::LmHead,
            Self::LmHead => return None,
        })
    }
}

impl Slot {
    fn name(self) -> &'static str {
        match self {
            Self::TokenEmbedding => "embed_tokens",
            Self::AttnNorm => "input_layernorm",
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::QBias => "q_bias",
            Self::KBias => "k_bias",
            Self::VBias => "v_bias",
            Self::QNorm => "q_norm",
            Self::KNorm => "k_norm",
            Self::OProj => "o_proj",
            Self::FfnNorm => "post_attention_layernorm",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
            Self::FinalNorm => "norm",
            Self::LmHead => "lm_head",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorLayout {
    pub kind: &'static str,
    pub layer: Option<usize>,
    pub offset: usize,
    pub byte_count: usize,
    pub rows: usize,
    pub columns: usize,
    /// Q4 张量。
    pub quantized: bool,
    /// INT8 张量。
    pub int8: bool,
    /// bf16 张量（嵌入与 LM Head）。
    pub bf16: bool,
}

pub fn tensor_layout(bytes: &[u8]) -> Result<(Config, Vec<TensorLayout>)> {
    let header = bytes
        .get(..HEADER_LENGTH)
        .ok_or(Error::InvalidModel("模型数据被截断"))?;
    let config = parse_header(header)?;
    let mut tensors = Vec::new();
    let mut offset = HEADER_LENGTH;
    let mut finished = 0;
    let mut slot = Some(Slot::TokenEmbedding);
    while let Some(current) = slot {
        let (rows, columns) = current.shape(&config);
        let byte_count = current.byte_count(&config)?;
        let global = matches!(
            current,
            Slot::TokenEmbedding | Slot::FinalNorm | Slot::LmHead
        );
        tensors.push(TensorLayout {
            kind: current.name(),
            layer: (!global).then_some(finished),
            offset,
            byte_count,
            rows,
            columns,
            quantized: config.quantized && current.is_matrix(),
            int8: current.is_int8(&config),
            bf16: current.is_bf16(&config),
        });
        offset = offset
            .checked_add(byte_count)
            .ok_or(Error::InvalidModel("模型长度溢出"))?;
        if current == Slot::DownProj {
            finished += 1;
        }
        slot = current.next(&config, finished);
    }
    Ok((config, tensors))
}

#[derive(Debug)]
struct Tensor {
    slot: Slot,
    byte_count: usize,
    rows: usize,
    columns: usize,
    quantized: bool,
    int8: bool,
    int8_block: usize,
    bf16: bool,
    values: Vec<u8>,
}

impl Tensor {
    fn open(slot: Slot, config: &Config, position: usize, total: usize) -> Result<Self> {
        let byte_count = slot.byte_count(config)?;
        let end = position
            .checked_add(byte_count)
            .ok_or(Error::InvalidModel("模型长度溢出"))?;
        if end > total {
            return Err(Error::InvalidModel("模型数据被截断"));
        }
        let (rows, columns) = slot.shape(config);
        let mut values = Vec::new();
        values
            .try_reserve_exact(byte_count)
            .map_err(|_| Error::Allocation)?;
        Ok(Self {
            slot,
            byte_count,
            rows,
            columns,
            quantized: config.quantized && slot.is_matrix(),
            int8: slot.is_int8(config),
            int8_block: config.int8_block,
            bf16: slot.is_bf16(config),
            values,
        })
    }

    fn missing(&self) -> usize {
        self.byte_count - self.values.len()
    }

    fn push(&mut self, bytes: &[u8]) {
        self.values.extend_from_slice(bytes);
    }

    fn into_weight(self) -> Result<Weight> {
        if self.quantized && self.rows * self.columns != 0 {
            let matrix = crate::q4::Q4Matrix::new(self.rows, self.columns, self.values)?;
            return Ok(Weight::Q4(matrix));
        }
        if self.int8 && self.rows * self.columns != 0 {
            let matrix =
                crate::q8::Q8Matrix::new(self.rows, self.columns, self.int8_block, self.values)?;
            return Ok(Weight::Q8(matrix));
        }
        if self.bf16 {
            let mut values = Vec::with_capacity(self.byte_count / BF16_LENGTH);
            for chunk in self.values.chunks_exact(BF16_LENGTH) {
                let value = Bf16(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !value.to_f32().is_finite() {
                    return Err(Error::InvalidModel("权重包含非有限值"));
                }
                values.push(value);
            }
            return Ok(Weight::BF16(values));
        }
        let mut values = Vec::with_capacity(self.byte_count / VALUE_LENGTH);
        for chunk in self.values.chunks_exact(VALUE_LENGTH) {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !value.is_finite() {
                return Err(Error::InvalidModel("权重包含非有限值"));
            }
            values.push(value);
        }
        Ok(Weight::F32(values))
    }
}

#[derive(Debug)]
struct Assembly {
    config: Config,
    token_embedding: Weight,
    layers: Vec<LayerWeights>,
    layer: LayerWeights,
    final_norm: Vec<f32>,
    lm_head: Option<Weight>,
    tensor: Option<Tensor>,
}

impl Assembly {
    fn open(config: Config, position: usize, total: usize) -> Result<Self> {
        let tensor = Tensor::open(Slot::TokenEmbedding, &config, position, total)?;
        Ok(Self {
            config,
            token_embedding: Weight::default(),
            layers: Vec::new(),
            layer: LayerWeights::default(),
            final_norm: Vec::new(),
            lm_head: None,
            tensor: Some(tensor),
        })
    }

    fn store(&mut self, slot: Slot, values: Weight) -> Result<()> {
        match slot {
            Slot::TokenEmbedding => self.token_embedding = values,
            Slot::AttnNorm => self.layer.attn_norm = values.into_f32(),
            Slot::QProj => self.layer.q_proj = values,
            Slot::KProj => self.layer.k_proj = values,
            Slot::VProj => self.layer.v_proj = values,
            Slot::QBias => self.layer.q_bias = Some(values.into_f32()),
            Slot::KBias => self.layer.k_bias = Some(values.into_f32()),
            Slot::VBias => self.layer.v_bias = Some(values.into_f32()),
            Slot::QNorm => self.layer.q_norm = Some(values.into_f32()),
            Slot::KNorm => self.layer.k_norm = Some(values.into_f32()),
            Slot::OProj => self.layer.o_proj = values,
            Slot::FfnNorm => self.layer.ffn_norm = values.into_f32(),
            Slot::GateProj => self.layer.gate_proj = values,
            Slot::UpProj => self.layer.up_proj = values,
            Slot::DownProj => {
                self.layer.down_proj = values;
                self.layers.try_reserve(1).map_err(|_| Error::Allocation)?;
                self.layers.push(std::mem::take(&mut self.layer));
            }
            Slot::FinalNorm => self.final_norm = values.into_f32(),
            Slot::LmHead => self.lm_head = Some(values),
        }
        Ok(())
    }

    fn close_tensor(&mut self, position: usize, total: usize) -> Result<()> {
        let Some(tensor) = self.tensor.take() else {
            return Ok(());
        };
        let slot = tensor.slot;
        let values = tensor.into_weight()?;
        self.store(slot, values)?;
        match slot.next(&self.config, self.layers.len()) {
            Some(slot) => {
                self.tensor = Some(Tensor::open(slot, &self.config, position, total)?);
            }
            None if position != total => {
                return Err(Error::InvalidModel("模型末尾存在多余数据"));
            }
            None => {}
        }
        Ok(())
    }

    fn into_model(self) -> Result<Model> {
        if self.tensor.is_some() {
            return Err(Error::InvalidModel("模型数据被截断"));
        }
        let mut layers = self.layers;
        layers.iter_mut().for_each(LayerWeights::refresh_skips);
        Ok(Model {
            config: self.config,
            token_embedding: self.token_embedding,
            layers,
            final_norm: self.final_norm,
            lm_head: self.lm_head,
            columns: ColumnWeights::default(),
        })
    }
}

/// 以标准的写入接口接收模型数据，例如用 `std::io::copy` 从文件分块读入，或者让
/// [`crate::ModelWriter`] 直接写给加载器，都不在内存中另存整个文件。
impl std::io::Write for ModelLoader {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        ModelLoader::write(self, bytes).map_err(|error| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
enum LoaderState {
    Header,
    Tensors(Box<Assembly>),
    Failed(Error),
}

#[derive(Debug)]
pub struct ModelLoader {
    total: usize,
    position: usize,
    carry: [u8; HEADER_LENGTH],
    carry_length: usize,
    state: LoaderState,
}

impl ModelLoader {
    pub fn new(total_length: usize) -> Self {
        Self {
            total: total_length,
            position: 0,
            carry: [0; HEADER_LENGTH],
            carry_length: 0,
            state: LoaderState::Header,
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn write(&mut self, bytes: &[u8]) -> Result<()> {
        let result = self.consume(bytes);
        if let Err(error) = &result {
            self.state = LoaderState::Failed(error.clone());
        }
        result
    }

    pub fn finish(self) -> Result<Model> {
        match self.state {
            LoaderState::Failed(error) => Err(error),
            LoaderState::Header => {
                parse_header(&self.carry[..self.carry_length])?;
                Err(Error::InvalidModel("模型数据被截断"))
            }
            LoaderState::Tensors(assembly) => assembly.into_model(),
        }
    }

    fn consume(&mut self, mut bytes: &[u8]) -> Result<()> {
        if let LoaderState::Failed(error) = &self.state {
            return Err(error.clone());
        }
        if bytes.len() > self.total - self.position {
            return Err(Error::InvalidArgument("写入长度超过声明的模型长度"));
        }
        if matches!(self.state, LoaderState::Header) {
            bytes = self.fill_carry(bytes, HEADER_LENGTH);
            if self.carry_length < HEADER_LENGTH {
                return Ok(());
            }
            let config = parse_header(&self.carry)?;
            self.carry_length = 0;
            let assembly = Assembly::open(config, self.position, self.total)?;
            self.state = LoaderState::Tensors(Box::new(assembly));
        }
        while !bytes.is_empty() {
            if self.carry_length > 0 || bytes.len() < VALUE_LENGTH {
                bytes = self.fill_carry(bytes, VALUE_LENGTH);
                if self.carry_length < VALUE_LENGTH {
                    return Ok(());
                }
                self.carry_length = 0;
                let value = self.carry;
                self.push_values(&value[..VALUE_LENGTH])?;
            } else {
                let missing = self.missing_values()?;
                let length = (missing.min(bytes.len()) / VALUE_LENGTH) * VALUE_LENGTH;
                let (values, rest) = bytes.split_at(length);
                self.position += length;
                self.push_values(values)?;
                bytes = rest;
            }
        }
        Ok(())
    }

    fn fill_carry<'a>(&mut self, bytes: &'a [u8], target: usize) -> &'a [u8] {
        let length = (target - self.carry_length).min(bytes.len());
        let (head, rest) = bytes.split_at(length);
        self.carry[self.carry_length..self.carry_length + length].copy_from_slice(head);
        self.carry_length += length;
        self.position += length;
        rest
    }

    fn missing_values(&self) -> Result<usize> {
        match &self.state {
            LoaderState::Tensors(assembly) => match &assembly.tensor {
                Some(tensor) => Ok(tensor.missing()),
                None => Err(Error::InvalidModel("模型末尾存在多余数据")),
            },
            _ => Err(Error::InvalidArgument("模型加载器状态无效")),
        }
    }

    fn push_values(&mut self, bytes: &[u8]) -> Result<()> {
        let (position, total) = (self.position, self.total);
        let LoaderState::Tensors(assembly) = &mut self.state else {
            return Err(Error::InvalidArgument("模型加载器状态无效"));
        };
        let Some(tensor) = &mut assembly.tensor else {
            return Err(Error::InvalidModel("模型末尾存在多余数据"));
        };
        tensor.push(bytes);
        if tensor.missing() == 0 {
            assembly.close_tensor(position, total)?;
        }
        Ok(())
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(length)
            .ok_or(Error::InvalidModel("模型长度溢出"))?;
        if end > self.bytes.len() {
            return Err(Error::InvalidModel("模型数据被截断"));
        }
        let output = &self.bytes[self.position..end];
        self.position = end;
        Ok(output)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }
}

/// 一个解码层的 f32 权重（行主序），供 [`write_f32_model`] 写出。
pub struct F32Layer<'a> {
    pub attn_norm: &'a [f32],
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub o: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

/// 写出模型时矩阵的存储方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritePrecision {
    F32,
    /// 全部矩阵（投影、嵌入与 LM Head）为 INT8，32 个元素一块，与 GGUF 的 Q8_0 相同；
    /// 文件约为 f32 的 28%，CPU 与 GPU 都能运行。
    Int8,
}

/// 写出 f32 的 `.nncossllm` 模型，见 [`write_model`]。
pub fn write_f32_model(
    config: &Config,
    embedding: &[f32],
    layers: &[F32Layer<'_>],
    final_norm: &[f32],
    lm_head: Option<&[f32]>,
    out: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    write_model(
        config,
        embedding,
        layers,
        final_norm,
        lm_head,
        WritePrecision::F32,
        out,
    )
}

/// 写出 `.nncossllm` 模型（例如训练后的权重）：给的是 f32 权重，按 `precision` 存储。`config`
/// 中的量化标志不使用；`lm_head` 为 None 时与嵌入共享。各个张量的长度须与 `config` 一致，
/// 先全部检查再写出，出错时不写任何字节。
pub fn write_model(
    config: &Config,
    embedding: &[f32],
    layers: &[F32Layer<'_>],
    final_norm: &[f32],
    lm_head: Option<&[f32]>,
    precision: WritePrecision,
    out: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    config
        .validate()
        .map_err(|error| invalid_input(&error.to_string()))?;
    if layers.len() != config.layer_count {
        return Err(invalid_input("层数与 config 不一致"));
    }
    check_length(embedding, config.vocab_size * config.hidden_size, "嵌入")?;
    check_tail(config, final_norm, lm_head)?;
    for layer in layers {
        check_layer(config, layer)?;
    }
    let mut writer = ModelWriter::new(config, precision, embedding, out)?;
    for layer in layers {
        writer.layer(layer)?;
    }
    writer.finish(final_norm, lm_head)
}

/// 逐层写出 `.nncossllm` 模型：先嵌入（[`ModelWriter::new`]），再按顺序每层一次
/// （[`ModelWriter::layer`]），最后归一化与 LM Head（[`ModelWriter::finish`]）。写出的字节与
/// [`write_model`] 相同，但不必同时持有全部层的 f32 权重，转换大模型时省内存。
/// 每一步只检查自己的张量，出错时已经写出的部分不会撤回。
pub struct ModelWriter<'a> {
    config: Config,
    int8: bool,
    out: &'a mut dyn std::io::Write,
    written_layers: usize,
}

impl<'a> ModelWriter<'a> {
    /// 检查配置，写出头部与嵌入（vocab_size × hidden_size）。
    pub fn new(
        config: &Config,
        precision: WritePrecision,
        embedding: &[f32],
        out: &'a mut dyn std::io::Write,
    ) -> std::io::Result<Self> {
        config
            .validate()
            .map_err(|error| invalid_input(&error.to_string()))?;
        let (vocab, hidden) = (config.vocab_size, config.hidden_size);
        check_length(embedding, vocab * hidden, "嵌入")?;
        let int8 = precision == WritePrecision::Int8;
        let flags = if config.tied_embeddings {
            FLAG_TIED_EMBEDDINGS
        } else {
            0
        } | if config.qkv_bias { FLAG_QKV_BIAS } else { 0 }
            | if config.qk_norm { FLAG_QK_NORM } else { 0 }
            | if int8 {
                FLAG_INT8_WEIGHTS | FLAG_INT8_BLOCK32 | FLAG_INT8_EMBEDDINGS
            } else {
                0
            };
        let mut header = Vec::with_capacity(HEADER_LENGTH);
        header.extend_from_slice(MODEL_MAGIC);
        for value in [
            MODEL_FORMAT_VERSION,
            MODEL_ARCHITECTURE,
            vocab as u32,
            hidden as u32,
            config.intermediate_size as u32,
            config.layer_count as u32,
            config.head_count as u32,
            config.kv_head_count as u32,
            config.head_dim as u32,
            config.max_context as u32,
            flags,
            config.rope_mode as u32,
        ] {
            header.extend_from_slice(&value.to_le_bytes());
        }
        header.extend_from_slice(&config.norm_eps.to_le_bytes());
        header.extend_from_slice(&config.rope_theta.to_le_bytes());
        debug_assert_eq!(header.len(), HEADER_LENGTH);
        out.write_all(&header)?;
        write_matrix(out, embedding, vocab, hidden, int8)?;
        Ok(Self {
            config: config.clone(),
            int8,
            out,
            written_layers: 0,
        })
    }

    /// 按 `config` 与 `precision` 写出的总字节数（`config` 须有效）。边写边交给
    /// [`ModelLoader`] 加载时需要预先知道，这样不必在内存中另存整个文件。
    pub fn encoded_length(config: &Config, precision: WritePrecision) -> usize {
        let int8 = precision == WritePrecision::Int8;
        let matrix = |rows: usize, columns: usize| {
            if int8 {
                crate::q8::matrix_bytes(rows, columns, 32).unwrap_or(usize::MAX)
            } else {
                rows * columns * VALUE_LENGTH
            }
        };
        let vector = |length: usize| length * VALUE_LENGTH;
        let (vocab, hidden, inner) = (
            config.vocab_size,
            config.hidden_size,
            config.intermediate_size,
        );
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        let mut layer = vector(hidden)
            + matrix(q_dim, hidden)
            + 2 * matrix(kv_dim, hidden)
            + matrix(hidden, q_dim)
            + vector(hidden)
            + 2 * matrix(inner, hidden)
            + matrix(hidden, inner);
        if config.qkv_bias {
            layer += vector(q_dim) + 2 * vector(kv_dim);
        }
        if config.qk_norm {
            layer += 2 * vector(config.head_dim);
        }
        let head = if config.tied_embeddings {
            0
        } else {
            matrix(vocab, hidden)
        };
        HEADER_LENGTH + matrix(vocab, hidden) + config.layer_count * layer + vector(hidden) + head
    }

    /// 写出下一层。
    pub fn layer(&mut self, layer: &F32Layer<'_>) -> std::io::Result<()> {
        if self.written_layers == self.config.layer_count {
            return Err(invalid_input("层数超过 config"));
        }
        check_layer(&self.config, layer)?;
        let (hidden, inner) = (self.config.hidden_size, self.config.intermediate_size);
        let (q_dim, kv_dim) = (self.config.q_dim(), self.config.kv_dim());
        let (out, int8) = (&mut *self.out, self.int8);
        write_vector(out, layer.attn_norm)?;
        write_matrix(out, layer.q, q_dim, hidden, int8)?;
        write_matrix(out, layer.k, kv_dim, hidden, int8)?;
        write_matrix(out, layer.v, kv_dim, hidden, int8)?;
        for bias in [layer.q_bias, layer.k_bias, layer.v_bias]
            .into_iter()
            .flatten()
        {
            write_vector(out, bias)?;
        }
        for norm in [layer.q_norm, layer.k_norm].into_iter().flatten() {
            write_vector(out, norm)?;
        }
        write_matrix(out, layer.o, hidden, q_dim, int8)?;
        write_vector(out, layer.ffn_norm)?;
        write_matrix(out, layer.gate, inner, hidden, int8)?;
        write_matrix(out, layer.up, inner, hidden, int8)?;
        write_matrix(out, layer.down, hidden, inner, int8)?;
        self.written_layers += 1;
        Ok(())
    }

    /// 写出最后的归一化与 LM Head（`config` 为共享嵌入时传 None）。
    pub fn finish(self, final_norm: &[f32], lm_head: Option<&[f32]>) -> std::io::Result<()> {
        if self.written_layers != self.config.layer_count {
            return Err(invalid_input("层数与 config 不一致"));
        }
        check_tail(&self.config, final_norm, lm_head)?;
        write_vector(self.out, final_norm)?;
        if let Some(head) = lm_head {
            let (vocab, hidden) = (self.config.vocab_size, self.config.hidden_size);
            write_matrix(self.out, head, vocab, hidden, self.int8)?;
        }
        Ok(())
    }
}

fn invalid_input(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.to_string())
}

fn check_length(values: &[f32], length: usize, name: &str) -> std::io::Result<()> {
    if values.len() == length {
        Ok(())
    } else {
        Err(invalid_input(&format!(
            "{name} 有 {} 个值，应为 {length}",
            values.len()
        )))
    }
}

fn check_optional(
    values: Option<&[f32]>,
    wanted: bool,
    length: usize,
    name: &str,
) -> std::io::Result<()> {
    match values {
        Some(values) if wanted => check_length(values, length, name),
        None if !wanted => Ok(()),
        _ => Err(invalid_input(&format!("{name} 与 config 的标志不一致"))),
    }
}

fn check_tail(config: &Config, final_norm: &[f32], lm_head: Option<&[f32]>) -> std::io::Result<()> {
    let (vocab, hidden) = (config.vocab_size, config.hidden_size);
    check_length(final_norm, hidden, "最后的归一化")?;
    check_optional(lm_head, !config.tied_embeddings, vocab * hidden, "LM Head")
}

fn check_layer(config: &Config, layer: &F32Layer<'_>) -> std::io::Result<()> {
    let (hidden, inner) = (config.hidden_size, config.intermediate_size);
    let (q_dim, kv_dim, head_dim) = (config.q_dim(), config.kv_dim(), config.head_dim);
    check_length(layer.attn_norm, hidden, "attn_norm")?;
    check_length(layer.q, q_dim * hidden, "q")?;
    check_length(layer.k, kv_dim * hidden, "k")?;
    check_length(layer.v, kv_dim * hidden, "v")?;
    check_optional(layer.q_bias, config.qkv_bias, q_dim, "q_bias")?;
    check_optional(layer.k_bias, config.qkv_bias, kv_dim, "k_bias")?;
    check_optional(layer.v_bias, config.qkv_bias, kv_dim, "v_bias")?;
    check_optional(layer.q_norm, config.qk_norm, head_dim, "q_norm")?;
    check_optional(layer.k_norm, config.qk_norm, head_dim, "k_norm")?;
    check_length(layer.o, hidden * q_dim, "o")?;
    check_length(layer.ffn_norm, hidden, "ffn_norm")?;
    check_length(layer.gate, inner * hidden, "gate")?;
    check_length(layer.up, inner * hidden, "up")?;
    check_length(layer.down, hidden * inner, "down")
}

/// 矩阵：INT8 时按 32 个元素一块量化后写出，否则写 f32。
fn write_matrix(
    out: &mut dyn std::io::Write,
    values: &[f32],
    rows: usize,
    columns: usize,
    int8: bool,
) -> std::io::Result<()> {
    if int8 {
        out.write_all(&crate::q8::encode(values, rows, columns, 32))
    } else {
        write_vector(out, values)
    }
}

/// 写出 f32 值（小端），按块转换，不另占一份整个张量大小的内存。
fn write_vector(out: &mut dyn std::io::Write, values: &[f32]) -> std::io::Result<()> {
    let mut buffer = Vec::with_capacity(values.len().min(1 << 18) * VALUE_LENGTH);
    for chunk in values.chunks(1 << 18) {
        buffer.clear();
        for value in chunk {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        out.write_all(&buffer)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{tiny_model, tiny_model_bytes};

    #[test]
    fn streaming_writer_matches_write_model() {
        let model = Model::from_bytes(&tiny_model_bytes()).unwrap();
        let config = model.config.clone();
        let f32 = |weight: &Weight| weight.clone().into_f32();
        let embedding = f32(&model.token_embedding);
        let layers: Vec<_> = model
            .layers
            .iter()
            .map(|layer| {
                [
                    f32(&layer.q_proj),
                    f32(&layer.k_proj),
                    f32(&layer.v_proj),
                    f32(&layer.o_proj),
                    f32(&layer.gate_proj),
                    f32(&layer.up_proj),
                    f32(&layer.down_proj),
                ]
            })
            .collect();
        let views: Vec<_> = model
            .layers
            .iter()
            .zip(&layers)
            .map(|(layer, [q, k, v, o, gate, up, down])| F32Layer {
                attn_norm: &layer.attn_norm,
                q,
                k,
                v,
                q_bias: layer.q_bias.as_deref(),
                k_bias: layer.k_bias.as_deref(),
                v_bias: layer.v_bias.as_deref(),
                q_norm: layer.q_norm.as_deref(),
                k_norm: layer.k_norm.as_deref(),
                o,
                ffn_norm: &layer.ffn_norm,
                gate,
                up,
                down,
            })
            .collect();
        let head = model.lm_head.as_ref().map(f32);
        for precision in [WritePrecision::F32, WritePrecision::Int8] {
            let mut whole = Vec::new();
            write_model(
                &config,
                &embedding,
                &views,
                &model.final_norm,
                head.as_deref(),
                precision,
                &mut whole,
            )
            .unwrap();
            let mut streamed = Vec::new();
            let mut writer =
                ModelWriter::new(&config, precision, &embedding, &mut streamed).unwrap();
            for layer in &views {
                writer.layer(layer).unwrap();
            }
            assert!(writer.layer(&views[0]).is_err());
            writer.finish(&model.final_norm, head.as_deref()).unwrap();
            assert_eq!(whole, streamed);
            assert_eq!(
                ModelWriter::encoded_length(&config, precision),
                streamed.len()
            );
            Model::from_bytes(&streamed).unwrap();
        }
        let mut short = Vec::new();
        let writer =
            ModelWriter::new(&config, WritePrecision::F32, &embedding, &mut short).unwrap();
        assert!(writer.finish(&model.final_norm, head.as_deref()).is_err());
    }

    #[test]
    fn f32_models_are_written_back_byte_for_byte() {
        let bytes = tiny_model_bytes();
        let model = Model::from_bytes(&bytes).unwrap();
        let config = model.config().clone();
        let embedding = model.embedding().to_f32();
        let head = (!config.tied_embeddings).then(|| model.lm_head().to_f32());
        let layers: Vec<_> = (0..config.layer_count)
            .map(|index| {
                let layer = model.layer(index);
                (
                    layer.attn_norm.to_vec(),
                    [
                        layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down,
                    ]
                    .map(|view| view.to_f32()),
                    [
                        layer.q_bias,
                        layer.k_bias,
                        layer.v_bias,
                        layer.q_norm,
                        layer.k_norm,
                    ]
                    .map(|values| values.map(<[f32]>::to_vec)),
                    layer.ffn_norm.to_vec(),
                )
            })
            .collect();
        let views: Vec<F32Layer<'_>> = layers
            .iter()
            .map(
                |(attn_norm, [q, k, v, o, gate, up, down], extra, ffn_norm)| F32Layer {
                    attn_norm,
                    q,
                    k,
                    v,
                    q_bias: extra[0].as_deref(),
                    k_bias: extra[1].as_deref(),
                    v_bias: extra[2].as_deref(),
                    q_norm: extra[3].as_deref(),
                    k_norm: extra[4].as_deref(),
                    o,
                    ffn_norm,
                    gate,
                    up,
                    down,
                },
            )
            .collect();
        let mut written = Vec::new();
        write_f32_model(
            &config,
            &embedding,
            &views,
            model.final_norm(),
            head.as_deref(),
            &mut written,
        )
        .unwrap();
        assert_eq!(written, bytes);
        // INT8：读回的值与原值相差不超过每块最大值的 1/254。
        let mut int8 = Vec::new();
        write_model(
            &config,
            &embedding,
            &views,
            model.final_norm(),
            head.as_deref(),
            WritePrecision::Int8,
            &mut int8,
        )
        .unwrap();
        let quantized = Model::from_bytes(&int8).unwrap();
        assert!(quantized.config().int8 && quantized.config().int8_embeddings);
        assert_eq!(quantized.config().int8_block, 32);
        let (original, restored) = (
            model.layer(0).gate.to_f32(),
            quantized.layer(0).gate.to_f32(),
        );
        let peak = original
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let error = original
            .iter()
            .zip(&restored)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error <= peak / 254.0 + 1e-7, "{error} {peak}");
        assert_eq!(quantized.final_norm(), model.final_norm());
        // 长度不对时报错。
        let mut sink = Vec::new();
        assert!(
            write_f32_model(
                &config,
                &embedding[1..],
                &views,
                model.final_norm(),
                head.as_deref(),
                &mut sink
            )
            .is_err()
        );
    }

    #[test]
    fn loads_valid_model() {
        let model = tiny_model();
        assert_eq!(model.config().vocab_size, 5);
        assert_eq!(model.config().head_count, 2);
        assert!(model.config().qkv_bias);
        assert!(model.config().qk_norm);
    }

    #[test]
    fn rejects_invalid_and_truncated_models() {
        let bytes = tiny_model_bytes();
        for length in [0, 7, 8, 63, 64, bytes.len() - 1] {
            assert!(Model::from_bytes(&bytes[..length]).is_err());
        }
        let mut invalid = bytes.clone();
        invalid[0] ^= 1;
        assert!(Model::from_bytes(&invalid).is_err());
        let mut trailing = bytes;
        trailing.push(0);
        assert!(Model::from_bytes(&trailing).is_err());
    }

    #[test]
    fn header_alone_gives_the_config() {
        use crate::test_utils::TinySpec;
        for spec in TinySpec::wide_variants() {
            let bytes = spec.bytes();
            let config = read_header(&bytes[..HEADER_BYTES]).unwrap();
            assert_eq!(config, *spec.model().config());
        }
        assert!(read_header(&[0; 10]).is_err());
        assert!(read_header(&[0; HEADER_BYTES]).is_err());
    }

    #[test]
    fn tensor_layout_covers_every_byte_in_loader_order() {
        use crate::test_utils::TinySpec;
        for spec in TinySpec::wide_variants() {
            let bytes = spec.bytes();
            let (config, tensors) = tensor_layout(&bytes).unwrap();
            assert_eq!(config, *spec.model().config());
            assert_eq!(tensors[0].kind, "embed_tokens");
            assert_eq!(tensors[0].offset, HEADER_LENGTH);
            for pair in tensors.windows(2) {
                assert_eq!(pair[0].offset + pair[0].byte_count, pair[1].offset);
            }
            let last = tensors.last().unwrap();
            assert_eq!(last.offset + last.byte_count, bytes.len());
            assert_eq!(last.kind, if spec.tied { "norm" } else { "lm_head" });
            let downs: Vec<_> = tensors
                .iter()
                .filter(|t| t.kind == "down_proj")
                .map(|t| t.layer)
                .collect();
            assert_eq!(downs, (0..spec.layers).map(Some).collect::<Vec<_>>());
            assert!(tensors.iter().all(|t| !t.quantized));
        }
        assert!(tensor_layout(&tiny_model_bytes()[..10]).is_err());
    }

    #[test]
    fn rejects_invalid_head_combination() {
        let mut bytes = tiny_model_bytes();
        bytes[36..40].copy_from_slice(&4_u32.to_le_bytes());
        assert!(Model::from_bytes(&bytes).is_err());
    }

    fn patched(offset: usize, value: [u8; 4]) -> Result<Model> {
        let mut bytes = tiny_model_bytes();
        bytes[offset..offset + 4].copy_from_slice(&value);
        Model::from_bytes(&bytes)
    }

    #[test]
    fn rejects_unsupported_header_fields() {
        assert_eq!(
            patched(8, 2_u32.to_le_bytes()).unwrap_err(),
            Error::Unsupported("模型格式版本")
        );
        assert_eq!(
            patched(12, 2_u32.to_le_bytes()).unwrap_err(),
            Error::Unsupported("模型架构")
        );
        assert_eq!(
            patched(48, (6_u32 | 16).to_le_bytes()).unwrap_err(),
            Error::Unsupported("模型 flags")
        );
        assert_eq!(
            patched(52, 2_u32.to_le_bytes()).unwrap_err(),
            Error::Unsupported("RoPE 模式")
        );
    }

    #[test]
    fn rejects_invalid_dimensions_and_scalars() {
        for offset in (16..48).step_by(4) {
            assert!(
                matches!(
                    patched(offset, 0_u32.to_le_bytes()),
                    Err(Error::InvalidModel(_))
                ),
                "zero field at offset {offset} must be rejected"
            );
        }
        assert!(matches!(
            patched(40, 3_u32.to_le_bytes()),
            Err(Error::InvalidModel(_))
        ));
        for value in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                patched(56, value.to_le_bytes()),
                Err(Error::InvalidModel(_))
            ));
            assert!(matches!(
                patched(60, value.to_le_bytes()),
                Err(Error::InvalidModel(_))
            ));
        }
    }

    #[test]
    fn rejects_non_finite_weights() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                patched(64, value.to_le_bytes()).unwrap_err(),
                Error::InvalidModel("权重包含非有限值")
            );
        }
    }

    #[test]
    fn huge_layer_count_fails_as_truncated_model() {
        assert_eq!(
            patched(28, u32::MAX.to_le_bytes()).unwrap_err(),
            Error::InvalidModel("模型数据被截断")
        );
    }

    #[test]
    fn tied_models_omit_the_lm_head_tensor() {
        use crate::test_utils::TinySpec;
        let spec = TinySpec {
            tied: true,
            ..TinySpec::WIDE
        };
        let untied = TinySpec::WIDE.bytes();
        let tied = spec.bytes();
        assert_eq!(untied.len() - tied.len(), spec.vocab * spec.hidden * 4);
        assert!(spec.model().lm_head.is_none());
        assert!(TinySpec::WIDE.model().lm_head.is_some());
    }

    const TRUNCATED: Error = Error::InvalidModel("模型数据被截断");

    const PROJECTIONS: [&str; 7] = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ];

    /// 把 f32 夹具的 7 个投影矩阵改写成 INT8 布局，其余张量原样保留。
    fn int8_bytes(spec: &crate::test_utils::TinySpec) -> Vec<u8> {
        int8_bytes_with(spec, 64, false)
    }

    /// 把 f32 夹具的投影矩阵（`embeddings` 时连同嵌入与 LM Head）改写成给定块长的 INT8 布局。
    fn int8_bytes_with(
        spec: &crate::test_utils::TinySpec,
        block: usize,
        embeddings: bool,
    ) -> Vec<u8> {
        let bytes = spec.bytes();
        let (_, tensors) = tensor_layout(&bytes).unwrap();
        let mut output = bytes[..HEADER_LENGTH].to_vec();
        let mut flags = u32::from_le_bytes(output[48..52].try_into().unwrap()) | FLAG_INT8_WEIGHTS;
        if block == 32 {
            flags |= FLAG_INT8_BLOCK32;
        }
        if embeddings {
            flags |= FLAG_INT8_EMBEDDINGS;
        }
        output[48..52].copy_from_slice(&flags.to_le_bytes());
        for tensor in &tensors {
            let data = &bytes[tensor.offset..tensor.offset + tensor.byte_count];
            let quantize = PROJECTIONS.contains(&tensor.kind)
                || (embeddings && matches!(tensor.kind, "embed_tokens" | "lm_head"));
            if quantize {
                let values: Vec<f32> = data
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect();
                output.extend(crate::q8::test_support::encode(
                    &values,
                    tensor.rows,
                    tensor.columns,
                    block,
                ));
            } else {
                output.extend_from_slice(data);
            }
        }
        output
    }

    #[test]
    fn int8_models_load_in_any_chunking_and_mark_only_projections() {
        use crate::test_utils::TinySpec;
        for spec in TinySpec::wide_variants() {
            let bytes = int8_bytes(&spec);
            let (config, tensors) = tensor_layout(&bytes).unwrap();
            assert!(config.int8 && !config.quantized);
            for tensor in &tensors {
                assert_eq!(
                    tensor.int8,
                    PROJECTIONS.contains(&tensor.kind),
                    "{}",
                    tensor.kind
                );
                assert!(!tensor.quantized);
            }
            let last = tensors.last().unwrap();
            assert_eq!(last.offset + last.byte_count, bytes.len());
            let expected = spec.int8_model();
            for chunk in [1, 3, 4, 64, 1000, bytes.len()] {
                let model = load_chunked(&bytes, bytes.len(), chunk).unwrap();
                assert_eq!(model.config, expected.config);
                for (layer, reference) in model.layers.iter().zip(&expected.layers) {
                    for (weight, reference) in [
                        (&layer.q_proj, &reference.q_proj),
                        (&layer.down_proj, &reference.down_proj),
                        (&layer.gate_proj, &reference.gate_proj),
                    ] {
                        assert!(matches!(weight, Weight::Q8(_)));
                        let bits = |weight: &Weight| {
                            weight
                                .clone()
                                .into_f32()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>()
                        };
                        assert_eq!(bits(weight), bits(reference));
                    }
                }
                assert!(matches!(model.token_embedding, Weight::F32(_)));
            }
        }
    }

    #[test]
    fn q8_0_style_models_quantize_embeddings_with_32_element_blocks() {
        use crate::test_utils::TinySpec;
        for spec in TinySpec::wide_variants() {
            let bytes = int8_bytes_with(&spec, 32, true);
            let (config, tensors) = tensor_layout(&bytes).unwrap();
            assert!(config.int8 && config.int8_embeddings && config.int8_block == 32);
            for tensor in &tensors {
                let expected = PROJECTIONS.contains(&tensor.kind)
                    || matches!(tensor.kind, "embed_tokens" | "lm_head");
                assert_eq!(tensor.int8, expected, "{}", tensor.kind);
            }
            let last = tensors.last().unwrap();
            assert_eq!(last.offset + last.byte_count, bytes.len());
            let expected = spec.int8_model_with(32, true);
            for chunk in [1, 7, 64, bytes.len()] {
                let model = load_chunked(&bytes, bytes.len(), chunk).unwrap();
                assert_eq!(model.config, expected.config);
                let bits = |weight: &Weight| {
                    weight
                        .clone()
                        .into_f32()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                assert!(matches!(model.token_embedding, Weight::Q8(_)));
                assert_eq!(
                    bits(&model.token_embedding),
                    bits(&expected.token_embedding)
                );
                assert_eq!(
                    model.lm_head.as_ref().map(bits),
                    expected.lm_head.as_ref().map(bits)
                );
                assert_eq!(
                    bits(&model.layers[0].up_proj),
                    bits(&expected.layers[0].up_proj)
                );
            }
        }
    }

    #[test]
    fn int8_modifier_flags_require_int8_weights() {
        for modifier in [FLAG_INT8_BLOCK32, FLAG_INT8_EMBEDDINGS] {
            let mut bytes = tiny_model_bytes();
            let flags = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) | modifier;
            bytes[48..52].copy_from_slice(&flags.to_le_bytes());
            assert_eq!(
                Model::from_bytes(&bytes).unwrap_err(),
                Error::InvalidModel("INT8 块长与嵌入标志需要 INT8 权重")
            );
        }
    }

    #[test]
    fn rejects_q4_and_int8_flags_together() {
        let mut bytes = int8_bytes(&crate::test_utils::TinySpec::WIDE);
        let flags = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) | FLAG_Q4_WEIGHTS;
        bytes[48..52].copy_from_slice(&flags.to_le_bytes());
        assert_eq!(
            Model::from_bytes(&bytes).unwrap_err(),
            Error::InvalidModel("Q4 与 INT8 权重不能同时使用")
        );
    }

    fn weight_bytes(model: &Model) -> Vec<u8> {
        let mut tensors: Vec<Vec<f32>> = vec![model.token_embedding.clone().into_f32()];
        for layer in &model.layers {
            tensors.extend([
                layer.attn_norm.clone(),
                layer.q_proj.clone().into_f32(),
                layer.k_proj.clone().into_f32(),
                layer.v_proj.clone().into_f32(),
            ]);
            let optional = [
                &layer.q_bias,
                &layer.k_bias,
                &layer.v_bias,
                &layer.q_norm,
                &layer.k_norm,
            ];
            tensors.extend(optional.into_iter().filter_map(|tensor| tensor.clone()));
            tensors.extend([
                layer.o_proj.clone().into_f32(),
                layer.ffn_norm.clone(),
                layer.gate_proj.clone().into_f32(),
                layer.up_proj.clone().into_f32(),
                layer.down_proj.clone().into_f32(),
            ]);
        }
        tensors.push(model.final_norm.clone());
        tensors.extend(model.lm_head.clone().map(Weight::into_f32));
        tensors
            .into_iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn load_chunked(bytes: &[u8], total: usize, chunk: usize) -> Result<Model> {
        let mut loader = ModelLoader::new(total);
        for part in bytes.chunks(chunk) {
            loader.write(part)?;
        }
        loader.finish()
    }

    #[test]
    fn chunked_loading_reproduces_every_tensor_for_all_variants() {
        use crate::test_utils::TinySpec;
        let mut specs = TinySpec::wide_variants();
        specs.push(TinySpec::BASE);
        for spec in specs {
            let bytes = spec.bytes();
            let expected = spec.model();
            for chunk in [1, 2, 3, 4, 5, 7, 63, 64, 65, 1024, bytes.len()] {
                let model = load_chunked(&bytes, bytes.len(), chunk).unwrap();
                assert_eq!(model.config, expected.config);
                assert_eq!(model.layers.len(), spec.layers);
                assert_eq!(weight_bytes(&model), &bytes[HEADER_LENGTH..]);
            }
        }
    }

    #[test]
    fn every_two_part_split_matches_single_write() {
        let bytes = tiny_model_bytes();
        for split in 0..=bytes.len() {
            let mut loader = ModelLoader::new(bytes.len());
            loader.write(&bytes[..split]).unwrap();
            assert_eq!(loader.position(), split);
            loader.write(&bytes[split..]).unwrap();
            assert_eq!(loader.position(), bytes.len());
            let model = loader.finish().unwrap();
            assert_eq!(weight_bytes(&model), &bytes[HEADER_LENGTH..]);
        }
    }

    #[test]
    fn truncated_streams_fail_at_every_length() {
        let bytes = tiny_model_bytes();
        for length in 0..bytes.len() {
            let prefix = &bytes[..length];
            for chunk in [1, 5, 64, bytes.len()] {
                assert_eq!(
                    load_chunked(prefix, bytes.len(), chunk).unwrap_err(),
                    TRUNCATED,
                    "stream of {length} bytes in chunks of {chunk}"
                );
                assert_eq!(
                    load_chunked(prefix, length, chunk).unwrap_err(),
                    TRUNCATED,
                    "file of {length} bytes in chunks of {chunk}"
                );
            }
        }
    }

    #[test]
    fn stream_errors_are_independent_of_chunking() {
        let bytes = tiny_model_bytes();
        let last = bytes.len() - 4;
        let patches = [
            (0, 0_u32, Error::InvalidModel("magic 不匹配")),
            (8, 2, Error::Unsupported("模型格式版本")),
            (12, 2, Error::Unsupported("模型架构")),
            (16, 0, Error::InvalidModel("模型维度必须为非零值")),
            (48, 22, Error::Unsupported("模型 flags")),
            (52, 2, Error::Unsupported("RoPE 模式")),
            (
                64,
                f32::NAN.to_bits(),
                Error::InvalidModel("权重包含非有限值"),
            ),
            (
                last,
                f32::INFINITY.to_bits(),
                Error::InvalidModel("权重包含非有限值"),
            ),
        ];
        let mut cases: Vec<(Vec<u8>, Error)> = patches
            .into_iter()
            .map(|(offset, value, error)| {
                let mut case = bytes.clone();
                case[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                (case, error)
            })
            .collect();
        let mut trailing = bytes.clone();
        trailing.push(0);
        cases.push((trailing, Error::InvalidModel("模型末尾存在多余数据")));
        for (case, expected) in cases {
            assert_eq!(Model::from_bytes(&case).unwrap_err(), expected);
            for chunk in [1, 3, 4, 64, 100] {
                assert_eq!(
                    load_chunked(&case, case.len(), chunk).unwrap_err(),
                    expected
                );
            }
        }
    }

    #[test]
    fn partial_header_reports_field_errors_before_truncation() {
        let mut bytes = tiny_model_bytes();
        bytes[0] ^= 1;
        let mut loader = ModelLoader::new(bytes.len());
        loader.write(&bytes[..10]).unwrap();
        assert_eq!(
            loader.finish().unwrap_err(),
            Error::InvalidModel("magic 不匹配")
        );
        assert_eq!(
            Model::from_bytes(&bytes[..10]).unwrap_err(),
            Error::InvalidModel("magic 不匹配")
        );
        assert_eq!(Model::from_bytes(&bytes[..7]).unwrap_err(), TRUNCATED);
    }

    #[test]
    fn non_finite_value_is_reported_when_its_tensor_completes() {
        let mut bytes = tiny_model_bytes();
        bytes[64..68].copy_from_slice(&f32::NAN.to_le_bytes());
        let mut loader = ModelLoader::new(bytes.len());
        loader.write(&bytes[..70]).unwrap();
        assert_eq!(loader.finish().unwrap_err(), TRUNCATED);
        let mut loader = ModelLoader::new(bytes.len());
        loader.write(&bytes[..66]).unwrap();
        assert_eq!(
            loader.write(&bytes[66..]).unwrap_err(),
            Error::InvalidModel("权重包含非有限值")
        );
    }

    #[test]
    fn failed_loader_keeps_reporting_its_first_error() {
        let bytes = tiny_model_bytes();
        let mut loader = ModelLoader::new(bytes.len());
        loader.write(&bytes[..100]).unwrap();
        let error = loader.write(&bytes[99..]).unwrap_err();
        assert_eq!(error, Error::InvalidArgument("写入长度超过声明的模型长度"));
        assert_eq!(loader.position(), 100);
        assert_eq!(loader.write(&[]).unwrap_err(), error);
        assert_eq!(loader.finish().unwrap_err(), error);

        let mut invalid = bytes;
        invalid[0] ^= 1;
        let mut loader = ModelLoader::new(invalid.len());
        let error = loader.write(&invalid[..64]).unwrap_err();
        assert_eq!(error, Error::InvalidModel("magic 不匹配"));
        assert_eq!(loader.write(&invalid[64..]).unwrap_err(), error);
        assert_eq!(loader.finish().unwrap_err(), error);
    }

    #[test]
    fn declared_length_rejects_oversized_headers_before_allocating() {
        let mut bytes = tiny_model_bytes();
        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut loader = ModelLoader::new(bytes.len());
        assert_eq!(loader.write(&bytes[..64]).unwrap_err(), TRUNCATED);
        assert_eq!(Model::from_bytes(&bytes).unwrap_err(), TRUNCATED);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn unsatisfiable_tensor_allocation_fails_without_aborting() {
        let mut bytes = tiny_model_bytes();
        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        bytes[20..24].copy_from_slice(&(1_u32 << 20).to_le_bytes());
        let mut loader = ModelLoader::new(usize::MAX);
        assert_eq!(loader.write(&bytes[..64]).unwrap_err(), Error::Allocation);
        assert_eq!(loader.finish().unwrap_err(), Error::Allocation);
    }

    /// 把 f32 夹具的嵌入与 LM Head 改写成 bf16（就近舍入），其余张量原样保留。
    fn bf16_bytes(spec: &crate::test_utils::TinySpec) -> Vec<u8> {
        let bytes = spec.bytes();
        let (_, tensors) = tensor_layout(&bytes).unwrap();
        let mut output = bytes[..HEADER_LENGTH].to_vec();
        let flags = u32::from_le_bytes(output[48..52].try_into().unwrap()) | FLAG_BF16_EMBEDDINGS;
        output[48..52].copy_from_slice(&flags.to_le_bytes());
        for tensor in &tensors {
            let data = &bytes[tensor.offset..tensor.offset + tensor.byte_count];
            if matches!(tensor.kind, "embed_tokens" | "lm_head") {
                for chunk in data.chunks_exact(4) {
                    let value = f32::from_le_bytes(chunk.try_into().unwrap());
                    output.extend_from_slice(&Bf16::from_f32(value).0.to_le_bytes());
                }
            } else {
                output.extend_from_slice(data);
            }
        }
        output
    }

    #[test]
    fn bf16_embeddings_load_in_any_chunking() {
        use crate::test_utils::TinySpec;
        let bits = |weight: &Weight| {
            weight
                .clone()
                .into_f32()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        let rounded = |weight: &Weight| {
            weight
                .clone()
                .into_f32()
                .into_iter()
                .map(|value| Bf16::from_f32(value).to_f32().to_bits())
                .collect::<Vec<_>>()
        };
        for spec in TinySpec::wide_variants() {
            let bytes = bf16_bytes(&spec);
            let (config, tensors) = tensor_layout(&bytes).unwrap();
            assert!(config.bf16_embeddings && !config.int8 && !config.quantized);
            for tensor in &tensors {
                let embedding = matches!(tensor.kind, "embed_tokens" | "lm_head");
                assert_eq!(tensor.bf16, embedding, "{}", tensor.kind);
            }
            let last = tensors.last().unwrap();
            assert_eq!(last.offset + last.byte_count, bytes.len());
            let reference = spec.model();
            for chunk in [1, 3, 64, bytes.len()] {
                let model = load_chunked(&bytes, bytes.len(), chunk).unwrap();
                assert!(matches!(model.token_embedding, Weight::BF16(_)));
                assert_eq!(
                    bits(&model.token_embedding),
                    rounded(&reference.token_embedding)
                );
                assert_eq!(
                    model.lm_head.as_ref().map(bits),
                    reference.lm_head.as_ref().map(rounded)
                );
                assert_eq!(
                    bits(&model.layers[0].q_proj),
                    bits(&reference.layers[0].q_proj)
                );
            }
        }
    }

    #[test]
    fn bf16_embeddings_reject_q4_int8_embeddings_and_non_finite_values() {
        use crate::test_utils::TinySpec;
        let bytes = bf16_bytes(&TinySpec::WIDE);
        for extra in [FLAG_Q4_WEIGHTS, FLAG_INT8_WEIGHTS | FLAG_INT8_EMBEDDINGS] {
            let mut invalid = bytes.clone();
            let flags = u32::from_le_bytes(invalid[48..52].try_into().unwrap()) | extra;
            invalid[48..52].copy_from_slice(&flags.to_le_bytes());
            assert!(matches!(
                Model::from_bytes(&invalid),
                Err(Error::InvalidModel(_))
            ));
        }
        // 嵌入的第一个值改成 bf16 的 +inf（0x7f80）。
        let mut infinite = bytes;
        infinite[HEADER_LENGTH..HEADER_LENGTH + 2].copy_from_slice(&0x7f80_u16.to_le_bytes());
        assert!(matches!(
            Model::from_bytes(&infinite),
            Err(Error::InvalidModel(_))
        ));
    }
}
