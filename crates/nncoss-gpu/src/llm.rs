//! 在 GPU 上运行 nncoss-llm 的 INT8 模型。
//!
//! [`GpuModel`] 把权重改排成分块布局上传到显存：Q/K/V 拼成一个矩阵；gate/up 按组交错（每组前一半
//! 是 gate 行、后一半是对应的 up 行），在同一组里算出 SwiGLU；q_norm 与 k_norm 放在一起。
//! [`GpuSession`] 为一个上下文分配 KV Cache 与中间缓冲区，把一个 token 的整个前向录制成一个命令缓冲；
//! 每个 token 只写入 [位置, token]、提交并读回 logits。
//!
//! 每层 6 次调度：Q/K/V（含 RMSNorm 与量化）、Q/K 归一化与 RoPE、注意力、o_proj（含各段合并与
//! 量化、残差）、gate/up（含 RMSNorm 与量化、SwiGLU）、down_proj（含量化、残差）。各内核逐位复现
//! CPU 的运算（见 `nncoss-gpu-kernels` 的 llm 模块），所以 logits 与 `nncoss_llm::Session` 相同。
//!
//! 支持范围：投影矩阵为 INT8（块长 32 或 64）；嵌入为 bf16、f32 或 INT8；LM Head 为 bf16 或 INT8；
//! f16 KV Cache（INT8 模型的默认精度）；head_dim 为 16 的倍数、2 的幂且不超过 256；hidden ≤ 2048，
//! 补齐后的 q_dim 与 intermediate ≤ 6144。prefill 目前逐个 token 进行。

use nncoss_llm::export::{ATTENTION_CHUNK, Tensor, TensorView, default_kv_precision, rope_table};
use nncoss_llm::{Config, KvPrecision, Model, RopeMode};

use std::collections::HashMap;

use crate::{
    ATTENTION, BF16_MATVEC, Buffer, EMBED_BF16, EMBED_F32, EMBED_Q8, Error, FINISH_ROWS, GEMM32,
    GEMM32_ADD, GEMM64, GEMM64_ADD, Gpu, Kernel, MATVEC_LOADED, MATVEC_LOADED32, MATVEC_MERGE_ADD,
    MATVEC_MERGE_ADD32, MATVEC_NORM, MATVEC_NORM_SWIGLU, MATVEC_NORM_SWIGLU32, MATVEC_NORM32,
    MATVEC_QUANTIZE_ADD, MATVEC_QUANTIZE_ADD32, NORM_ROWS, Pipeline, QK_ROPE_CACHE, RMS_NORM,
    Recording, Result, SWIGLU_ROWS, bytes_of, floats,
};

/// 矩阵乘向量内核的线程数，也是分块布局中一段的项数。
const MATVEC: usize = 256;
/// 内核共享内存决定的上限：RMSNorm 的输入、补齐后的激活长度、每组的项数。
const MAX_HIDDEN: usize = 2048;
const MAX_ACTIVATION: usize = 6144;
const MAX_ITEMS: usize = 2048;

fn unsupported(what: impl Into<String>) -> Error {
    Error(format!("GPU 暂不支持：{}", what.into()))
}

/// 显存中的 INT8 矩阵，分块布局（见内核 `tiled_int8_word`）：每 2^row_shift 行一组。
struct Matrix {
    codes: Buffer,
    descales: Buffer,
    /// 输出的个数（SwiGLU 的 gate/up 矩阵为 intermediate）。
    outputs: usize,
    /// 补齐后的行数（组数 × 每组行数）。
    rows: usize,
    row_shift: u32,
    blocks: usize,
}

impl Matrix {
    fn groups(&self) -> u32 {
        (self.rows >> self.row_shift) as u32
    }
}

/// 行主序的 INT8 矩阵：码（每行 width 字节）与还原系数（每行 blocks 个）。
struct RowMajor {
    codes: Vec<i8>,
    descales: Vec<f32>,
    rows: usize,
    width: usize,
}

impl RowMajor {
    fn new(views: &[TensorView<'_>], block: usize, name: &str) -> Result<Self> {
        let mut matrix = RowMajor {
            codes: Vec::new(),
            descales: Vec::new(),
            rows: 0,
            width: 0,
        };
        for view in views {
            let Tensor::Int8(tensor) = view.data else {
                return Err(unsupported(format!("{name} 不是 INT8")));
            };
            if tensor.block() != block {
                return Err(unsupported(format!("{name} 的块长与模型不同")));
            }
            let (codes, descales) = tensor.row_major();
            let width = tensor.blocks() * block;
            if matrix.width != 0 && width != matrix.width {
                return Err(unsupported(format!("{name} 的各部分列数不同")));
            }
            matrix.width = width;
            matrix.rows += view.rows;
            matrix.codes.extend_from_slice(&codes);
            matrix.descales.extend_from_slice(&descales);
        }
        Ok(matrix)
    }

    fn blocks(&self, block: usize) -> usize {
        self.width / block
    }

    /// 第 row 行（码与还原系数）追加到 target；row 为 None 时追加零行。
    fn push_row(&self, row: Option<usize>, block: usize, target: &mut RowMajor) {
        let blocks = self.blocks(block);
        match row {
            Some(row) => {
                target
                    .codes
                    .extend_from_slice(&self.codes[row * self.width..(row + 1) * self.width]);
                target
                    .descales
                    .extend_from_slice(&self.descales[row * blocks..(row + 1) * blocks]);
            }
            None => {
                target.codes.resize(target.codes.len() + self.width, 0);
                target.descales.resize(target.descales.len() + blocks, 0.0);
            }
        }
        target.rows += 1;
    }
}

/// 每组的行数：2 的幂，不超过 128，使每组的项数（行数 × 块数）尽量不少于 1024。
fn rows_per_group(blocks: usize) -> usize {
    let mut rows = 1;
    while rows * blocks < 1024 && rows < 128 {
        rows *= 2;
    }
    rows
}

/// 改排成分块布局（与内核 `tiled_int8_word` 相同），行数补齐到每组行数的倍数，补齐的行为零。
fn tile_int8(matrix: &RowMajor, block: usize, group_rows: usize) -> (Vec<u8>, Vec<f32>) {
    let blocks = matrix.blocks(block);
    let vectors = block / 16;
    let items = group_rows * blocks;
    let chunks = items.div_ceil(MATVEC);
    let groups = matrix.rows.div_ceil(group_rows);
    let mut tiled = vec![0u8; groups * chunks * MATVEC * block];
    let mut tiled_descales = vec![0.0f32; groups * items];
    for group in 0..groups {
        for item in 0..items {
            let (block_index, slot) = (item / group_rows, item % group_rows);
            let row = group * group_rows + slot;
            if row >= matrix.rows {
                continue;
            }
            tiled_descales[group * items + item] = matrix.descales[row * blocks + block_index];
            let (chunk, lane) = (item / MATVEC, item % MATVEC);
            for part in 0..vectors {
                let unit = ((group * chunks + chunk) * vectors + part) * MATVEC + lane;
                let source = row * matrix.width + block_index * block + part * 16;
                for (target, code) in tiled[unit * 16..unit * 16 + 16]
                    .iter_mut()
                    .zip(&matrix.codes[source..source + 16])
                {
                    *target = *code as u8;
                }
            }
        }
    }
    (tiled, tiled_descales)
}

fn upload_matrix(
    gpu: &Gpu,
    matrix: &RowMajor,
    block: usize,
    group_rows: usize,
    outputs: usize,
    name: &str,
) -> Result<Matrix> {
    let blocks = matrix.blocks(block);
    if group_rows * blocks > MAX_ITEMS || matrix.width > MAX_ACTIVATION {
        return Err(unsupported(format!("{name} 的列数 {}", matrix.width)));
    }
    let (tiled, descales) = tile_int8(matrix, block, group_rows);
    Ok(Matrix {
        codes: gpu.upload(&tiled)?,
        descales: gpu.upload(bytes_of(&descales))?,
        outputs,
        rows: matrix.rows.div_ceil(group_rows) * group_rows,
        row_shift: group_rows.trailing_zeros(),
        blocks,
    })
}

/// 把若干个列数相同的 INT8 矩阵按行拼起来上传。
fn upload_int8(gpu: &Gpu, views: &[TensorView<'_>], block: usize, name: &str) -> Result<Matrix> {
    let matrix = RowMajor::new(views, block, name)?;
    let group_rows = rows_per_group(matrix.blocks(block));
    let outputs = matrix.rows;
    upload_matrix(gpu, &matrix, block, group_rows, outputs, name)
}

/// gate 与 up 按组交错：每组前 R/2 行是 gate 的第 j..j+R/2 行，后 R/2 行是 up 的同样几行。
fn upload_gate_up(
    gpu: &Gpu,
    gate: TensorView<'_>,
    up: TensorView<'_>,
    block: usize,
) -> Result<Matrix> {
    let gate = RowMajor::new(&[gate], block, "gate_proj")?;
    let up = RowMajor::new(&[up], block, "up_proj")?;
    let group_rows = rows_per_group(gate.blocks(block)).max(2);
    let half = group_rows / 2;
    let outputs = gate.rows;
    let mut interleaved = RowMajor {
        codes: Vec::new(),
        descales: Vec::new(),
        rows: 0,
        width: gate.width,
    };
    for group in 0..outputs.div_ceil(half) {
        for source in [&gate, &up] {
            for slot in 0..half {
                let row = group * half + slot;
                source.push_row((row < outputs).then_some(row), block, &mut interleaved);
            }
        }
    }
    upload_matrix(gpu, &interleaved, block, group_rows, outputs, "gate/up")
}

/// prefill 用的 INT8 矩阵：每个线程一行的布局（见内核 `prefill::gemm`），码为 code + 128。
struct RowsMatrix {
    codes: Buffer,
    descales: Buffer,
    rows: usize,
    blocks: usize,
}

impl RowsMatrix {
    fn new(gpu: &Gpu, matrix: &RowMajor, block: usize) -> Result<Self> {
        let blocks = matrix.blocks(block);
        let vectors = block / 16;
        let groups = matrix.rows.div_ceil(64);
        let mut codes = vec![128u8; groups * 64 * matrix.width];
        let mut descales = vec![0.0f32; groups * blocks * 64];
        for row in 0..matrix.rows {
            let (group, slot) = (row / 64, row % 64);
            for index in 0..blocks {
                descales[(group * blocks + index) * 64 + slot] =
                    matrix.descales[row * blocks + index];
                for part in 0..vectors {
                    let unit = ((group * blocks + index) * vectors + part) * 64 + slot;
                    let source = row * matrix.width + index * block + part * 16;
                    for (target, code) in codes[unit * 16..unit * 16 + 16]
                        .iter_mut()
                        .zip(&matrix.codes[source..source + 16])
                    {
                        *target = (*code as i16 + 128) as u8;
                    }
                }
            }
        }
        Ok(Self {
            codes: gpu.upload(&codes)?,
            descales: gpu.upload(bytes_of(&descales))?,
            rows: matrix.rows,
            blocks,
        })
    }

    fn groups(&self) -> u32 {
        self.rows.div_ceil(64) as u32
    }
}

/// 一层的 prefill 权重。gate/up 不交错：输出前 intermediate 个为 gate，后面为 up。
struct PrefillWeights {
    qkv: RowsMatrix,
    o: RowsMatrix,
    gate_up: RowsMatrix,
    down: RowsMatrix,
}

/// 词嵌入表或 LM Head。
enum Table {
    Bf16(Buffer),
    F32(Buffer),
    Int8(Matrix),
}

fn upload_table(gpu: &Gpu, view: TensorView<'_>, block: usize, name: &str) -> Result<Table> {
    Ok(match view.data {
        Tensor::Bf16(bits) => {
            if !view.columns.is_multiple_of(16) {
                return Err(unsupported("hidden 不是 16 的倍数的 bf16 嵌入"));
            }
            Table::Bf16(gpu.upload(bytes_of(&tile_bf16(bits, view.rows, view.columns)))?)
        }
        Tensor::F32(values) => Table::F32(gpu.upload(bytes_of(values))?),
        Tensor::Int8(_) => Table::Int8(upload_int8(gpu, &[view], block, name)?),
        Tensor::Q4 => return Err(unsupported(format!("Q4 的 {name}"))),
    })
}

/// bf16 表改排成分块布局（与内核 `tiled_bf16_word` 相同）：每 32 行一组，组内按 16 列一步，
/// 每步 32 行 × 16 个 bf16 连续存放；行数补齐到 32 的倍数，补齐的行为零。
fn tile_bf16(bits: &[u16], rows: usize, columns: usize) -> Vec<u16> {
    let steps = columns / 16;
    let mut tiled = vec![0u16; rows.div_ceil(32) * 32 * columns];
    for row in 0..rows {
        let (group, slot) = (row / 32, row % 32);
        for step in 0..steps {
            let target = ((group * steps + step) * 32 + slot) * 16;
            let source = row * columns + step * 16;
            tiled[target..target + 16].copy_from_slice(&bits[source..source + 16]);
        }
    }
    tiled
}

struct Layer {
    attn_norm: Buffer,
    qkv: Matrix,
    bias: Option<Buffer>,
    norms: Option<Buffer>,
    o: Matrix,
    ffn_norm: Buffer,
    gate_up: Matrix,
    down: Matrix,
    prefill: PrefillWeights,
    attention_skipped: bool,
    mlp_skipped: bool,
}

struct Pipelines {
    embed: Pipeline,
    norm: Pipeline,
    norm_swiglu: Pipeline,
    quantize_add: Pipeline,
    merge_add: Pipeline,
    loaded: Pipeline,
    rms_norm: Pipeline,
    bf16: Pipeline,
    rope: Pipeline,
    attention: Pipeline,
    norm_rows: Pipeline,
    swiglu_rows: Pipeline,
    finish_rows: Pipeline,
    gemm: Pipeline,
    gemm_add: Pipeline,
}

/// 上传到显存的模型。
pub struct GpuModel {
    gpu: Gpu,
    config: Config,
    block: usize,
    pipelines: Pipelines,
    embedding: Table,
    /// None：与嵌入共享。
    head: Option<Table>,
    final_norm: Buffer,
    layers: Vec<Layer>,
    /// 不使用的绑定。
    dummy: Buffer,
}

impl GpuModel {
    /// 检查模型是否在支持范围内，并把权重上传到显存。
    pub fn new(gpu: &Gpu, model: &Model) -> Result<Self> {
        let config = model.config().clone();
        check(&config)?;
        let block = config.int8_block;
        let embedding = upload_table(gpu, model.embedding(), block, "词嵌入")?;
        let head = if config.tied_embeddings {
            None
        } else {
            Some(upload_table(gpu, model.lm_head(), block, "LM Head")?)
        };
        if matches!(head.as_ref().unwrap_or(&embedding), Table::F32(_)) {
            return Err(unsupported("f32 的 LM Head"));
        }
        let mut layers = Vec::with_capacity(config.layer_count);
        for index in 0..config.layer_count {
            let view = model.layer(index);
            let bias = match (view.q_bias, view.k_bias, view.v_bias) {
                (Some(q), Some(k), Some(v)) => Some(gpu.upload(bytes_of(&[q, k, v].concat()))?),
                (None, None, None) => None,
                _ => return Err(unsupported("只有部分 Q/K/V 有偏置")),
            };
            let norms = match (view.q_norm, view.k_norm) {
                (Some(q), Some(k)) => Some(gpu.upload(bytes_of(&[q, k].concat()))?),
                _ => None,
            };
            let qkv = RowMajor::new(&[view.q, view.k, view.v], block, "Q/K/V")?;
            let o = RowMajor::new(&[view.o], block, "o_proj")?;
            let gate_up = RowMajor::new(&[view.gate, view.up], block, "gate/up")?;
            let down = RowMajor::new(&[view.down], block, "down_proj")?;
            let tiled = |matrix: &RowMajor, name: &str| {
                let group_rows = rows_per_group(matrix.blocks(block));
                upload_matrix(gpu, matrix, block, group_rows, matrix.rows, name)
            };
            layers.push(Layer {
                attn_norm: gpu.upload(bytes_of(view.attn_norm))?,
                qkv: tiled(&qkv, "Q/K/V")?,
                bias,
                norms,
                o: tiled(&o, "o_proj")?,
                ffn_norm: gpu.upload(bytes_of(view.ffn_norm))?,
                gate_up: upload_gate_up(gpu, view.gate, view.up, block)?,
                down: tiled(&down, "down_proj")?,
                prefill: PrefillWeights {
                    qkv: RowsMatrix::new(gpu, &qkv, block)?,
                    o: RowsMatrix::new(gpu, &o, block)?,
                    gate_up: RowsMatrix::new(gpu, &gate_up, block)?,
                    down: RowsMatrix::new(gpu, &down, block)?,
                },
                attention_skipped: view.attention_skipped,
                mlp_skipped: view.mlp_skipped,
            });
        }
        let pick =
            |wide: Kernel, narrow: Kernel| gpu.pipeline(if block == 64 { wide } else { narrow });
        let pipelines = Pipelines {
            embed: gpu.pipeline(match embedding {
                Table::Bf16(_) => EMBED_BF16,
                Table::F32(_) => EMBED_F32,
                Table::Int8(_) => EMBED_Q8,
            })?,
            norm: pick(MATVEC_NORM, MATVEC_NORM32)?,
            norm_swiglu: pick(MATVEC_NORM_SWIGLU, MATVEC_NORM_SWIGLU32)?,
            quantize_add: pick(MATVEC_QUANTIZE_ADD, MATVEC_QUANTIZE_ADD32)?,
            merge_add: pick(MATVEC_MERGE_ADD, MATVEC_MERGE_ADD32)?,
            loaded: pick(MATVEC_LOADED, MATVEC_LOADED32)?,
            rms_norm: gpu.pipeline(RMS_NORM)?,
            bf16: gpu.pipeline(BF16_MATVEC)?,
            rope: gpu.pipeline(QK_ROPE_CACHE)?,
            attention: gpu.pipeline(ATTENTION)?,
            norm_rows: gpu.pipeline(NORM_ROWS)?,
            swiglu_rows: gpu.pipeline(SWIGLU_ROWS)?,
            finish_rows: gpu.pipeline(FINISH_ROWS)?,
            gemm: pick(GEMM64, GEMM32)?,
            gemm_add: pick(GEMM64_ADD, GEMM32_ADD)?,
        };
        Ok(Self {
            gpu: gpu.clone(),
            block,
            pipelines,
            embedding,
            head,
            final_norm: gpu.upload(bytes_of(model.final_norm()))?,
            layers,
            dummy: gpu.zeroed(16)?,
            config,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn shift(&self) -> u32 {
        self.block.trailing_zeros()
    }
}

fn check(config: &Config) -> Result<()> {
    if !config.int8 || config.quantized {
        return Err(unsupported("投影矩阵不是 INT8 的模型"));
    }
    let block = config.int8_block;
    if block != 32 && block != 64 {
        return Err(unsupported("INT8 块长"));
    }
    if default_kv_precision(config) != KvPrecision::F16 {
        return Err(unsupported("f16 以外的 KV Cache"));
    }
    let head_dim = config.head_dim;
    if !head_dim.is_multiple_of(16) || !head_dim.is_power_of_two() || head_dim > 256 {
        return Err(unsupported(format!("head_dim = {head_dim}")));
    }
    if !head_dim.is_multiple_of(block) {
        return Err(unsupported("head_dim 不是块长的倍数"));
    }
    // 注意力内核用 ⌈2^16 / group⌉ 相乘再右移代替除法，head × (group − 1) < 2^16 时精确。
    let group = config.head_count / config.kv_head_count;
    if config.head_count * (group - 1) >= 1 << 16 {
        return Err(unsupported(format!("每个 KV 头对应 {group} 个 Q 头")));
    }
    if config.hidden_size > MAX_HIDDEN {
        return Err(unsupported(format!("hidden = {}", config.hidden_size)));
    }
    // o_proj 的输入在共享内存中合并（2048 个 f32），intermediate 量化时直接读显存。
    if config.q_dim() > MAX_HIDDEN
        || config.intermediate_size.next_multiple_of(block) > MAX_ACTIVATION
    {
        return Err(unsupported("q_dim 超过 2048 或 intermediate 超过 6144"));
    }
    if config.head_count > 32 {
        return Err(unsupported("Q 头超过 32 个"));
    }
    Ok(())
}

/// 一个 token 的前向中的一类调度，用于分别计时（[`GpuSession::profile`]）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Embed,
    Qkv,
    Rope,
    Attention,
    Output,
    GateUp,
    Down,
    Head,
}

impl Stage {
    pub const ALL: [Stage; 8] = [
        Stage::Embed,
        Stage::Qkv,
        Stage::Rope,
        Stage::Attention,
        Stage::Output,
        Stage::GateUp,
        Stage::Down,
        Stage::Head,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Embed => "嵌入",
            Stage::Qkv => "RMSNorm + Q/K/V",
            Stage::Rope => "Q/K 归一化与 RoPE",
            Stage::Attention => "注意力",
            Stage::Output => "合并 + o_proj",
            Stage::GateUp => "RMSNorm + gate/up + SwiGLU",
            Stage::Down => "down_proj",
            Stage::Head => "RMSNorm + LM Head",
        }
    }
}

/// 参数缓冲区在 `Scratch::params` 中的位置。
struct Indices {
    embed: usize,
    norm: usize,
    head_norm: usize,
    rope: usize,
    attention: usize,
    /// 每层的 Q/K/V、o_proj、gate/up、down_proj。
    layers: Vec<[usize; 4]>,
    head: usize,
}

/// 一个上下文的显存：中间结果、KV Cache、RoPE 表与各调度的参数。
struct Scratch {
    state: Buffer,
    normalized: Buffer,
    /// INT8 LM Head 的激活（`norm_rows` 的输出）：码（f32）、每块码之和、每块还原系数。
    head_values: Buffer,
    head_sums: Buffer,
    head_scales: Buffer,
    qkv: Buffer,
    hidden: Buffer,
    partials: Buffer,
    logits: Buffer,
    rope: Buffer,
    caches: Vec<Buffer>,
    params: Vec<Buffer>,
    indices: Indices,
    step: Buffer,
    logits_host: Buffer,
    chunks: usize,
}

/// 一个上下文：KV Cache、中间缓冲区与录制好的一个 token 的前向。
pub struct GpuSession<'m> {
    model: &'m GpuModel,
    capacity: usize,
    position: usize,
    logits: Vec<f32>,
    has_logits: bool,
    seconds: f64,
    recording: Recording,
    scratch: Scratch,
    /// 第一次批量 prefill 时建立。
    prefill: Option<Prefill>,
}

impl<'m> GpuSession<'m> {
    /// 最多 `max_context` 个位置（不超过模型的 max_context）。
    pub fn new(model: &'m GpuModel, max_context: usize) -> Result<Self> {
        let config = &model.config;
        // o_proj 合并各段时，每个头的系数放在共享内存里，最多 16 段。
        if max_context == 0
            || max_context > config.max_context
            || max_context > 16 * ATTENTION_CHUNK
        {
            return Err(Error(format!(
                "上下文长度 {max_context} 超出模型的 {}",
                config.max_context
            )));
        }
        let scratch = Scratch::new(model, max_context)?;
        let recording = scratch.record(model, &|_| true)?;
        Ok(Self {
            model,
            capacity: max_context,
            position: 0,
            logits: Vec::new(),
            has_logits: false,
            seconds: 0.0,
            recording,
            scratch,
            prefill: None,
        })
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// 回到空上下文（KV Cache 中旧的内容不会再被读到）。
    pub fn reset(&mut self) {
        self.position = 0;
        self.has_logits = false;
    }

    /// 处理一个 token，之后 [`GpuSession::last_logits`] 是下一个 token 的 logits。
    pub fn decode(&mut self, token: u32) -> Result<()> {
        let config = &self.model.config;
        if token as usize >= config.vocab_size {
            return Err(Error(format!("token {token} 超出词表")));
        }
        if self.position >= self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        self.scratch
            .step
            .write(0, bytes_of(&[self.position as u32, token]));
        self.seconds = self.model.gpu.run(&self.recording)?;
        let mut bytes = vec![0; config.vocab_size * 4];
        self.scratch.logits_host.read(0, &mut bytes);
        self.logits = floats(&bytes);
        self.position += 1;
        self.has_logits = true;
        Ok(())
    }

    /// 依次处理 `tokens`，之后 [`GpuSession::last_logits`] 是下一个 token 的 logits。
    ///
    /// 每次最多 [`PREFILL_BATCH`] 个 token：权重读一次用于多个 token（见内核 `prefill`）。
    /// 每个 token 的运算与 [`GpuSession::decode`] 相同，结果逐位相同，也与 CPU 的 prefill 相同。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        let config = &self.model.config;
        if self.position + tokens.len() > self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        if let Some(token) = tokens
            .iter()
            .find(|token| **token as usize >= config.vocab_size)
        {
            return Err(Error(format!("token {token} 超出词表")));
        }
        if tokens.len() == 1 {
            return self.decode(tokens[0]);
        }
        if self.prefill.is_none() {
            self.prefill = Some(Prefill::new(self.model, &self.scratch, self.capacity)?);
        }
        let started = std::time::Instant::now();
        for batch in tokens.chunks(PREFILL_BATCH) {
            let prefill = self.prefill.as_mut().expect("刚建立");
            let mut step = vec![self.position as u32];
            step.extend_from_slice(batch);
            prefill.step.write(0, bytes_of(&step));
            let recording = prefill.recording(self.model, &self.scratch, batch.len())?;
            self.model.gpu.run(recording)?;
            self.position += batch.len();
        }
        let prefill = self.prefill.as_ref().expect("刚建立");
        self.model.gpu.run(&prefill.head)?;
        let mut bytes = vec![0; config.vocab_size * 4];
        self.scratch.logits_host.read(0, &mut bytes);
        self.logits = floats(&bytes);
        self.has_logits = true;
        self.seconds = started.elapsed().as_secs_f64();
        Ok(())
    }

    pub fn last_logits(&self) -> Result<&[f32]> {
        if !self.has_logits {
            return Err(Error("还没有 logits".into()));
        }
        Ok(&self.logits)
    }

    /// 上一个 token 在 GPU 上用的秒数（从提交到完成）。
    pub fn last_seconds(&self) -> f64 {
        self.seconds
    }

    /// 录制的调度次数（每个 token）。
    pub fn dispatches(&self) -> usize {
        self.recording.dispatches()
    }

    /// 从当前位置起，对一批 `tokens` 个 token 的 prefill 分别计时每一类调度（毫秒，一批的总时间）。
    /// 会覆盖 KV Cache，之后需 [`GpuSession::reset`] 或丢弃这个上下文。
    pub fn profile_prefill(&mut self, tokens: &[u32], repeat: usize) -> Result<Vec<(Stage, f64)>> {
        if tokens.len() > PREFILL_BATCH || self.position + tokens.len() > self.capacity {
            return Err(Error("profile_prefill：token 太多".into()));
        }
        if self.prefill.is_none() {
            self.prefill = Some(Prefill::new(self.model, &self.scratch, self.capacity)?);
        }
        let prefill = self.prefill.as_ref().expect("刚建立");
        let mut step = vec![self.position as u32];
        step.extend_from_slice(tokens);
        prefill.step.write(0, bytes_of(&step));
        let mut result = Vec::new();
        for stage in Stage::ALL {
            let (recording, _params) =
                prefill.record(self.model, &self.scratch, tokens.len(), &|other| {
                    other == stage
                })?;
            self.model.gpu.run(&recording)?;
            let mut total = 0.0;
            for _ in 0..repeat.max(1) {
                total += self.model.gpu.run(&recording)?;
            }
            result.push((stage, total / repeat.max(1) as f64 * 1e3));
        }
        self.has_logits = false;
        Ok(result)
    }

    /// 在当前位置分别计时每一类调度（各自单独录制、提交 `repeat` 次取平均），返回毫秒。
    /// 会覆盖中间结果与当前位置的 KV Cache，之后需 [`GpuSession::reset`] 或丢弃这个上下文。
    pub fn profile(&mut self, repeat: usize) -> Result<Vec<(Stage, f64)>> {
        let position = self.position.min(self.capacity - 1);
        self.scratch.step.write(0, bytes_of(&[position as u32, 0]));
        let mut result = Vec::new();
        for stage in Stage::ALL {
            let recording = self.scratch.record(self.model, &|other| other == stage)?;
            self.model.gpu.run(&recording)?;
            let mut total = 0.0;
            for _ in 0..repeat.max(1) {
                total += self.model.gpu.run(&recording)?;
            }
            result.push((stage, total / repeat.max(1) as f64 * 1e3));
        }
        self.has_logits = false;
        Ok(result)
    }
}

/// 矩阵乘向量的一次调度：0 码，1 还原系数，2 输入，3 范数权重，4 输出，5 偏置，6 参数，7 step。
struct MatvecCall<'a> {
    pipeline: &'a Pipeline,
    matrix: &'a Matrix,
    input: &'a Buffer,
    norm: &'a Buffer,
    output: &'a Buffer,
    bias: &'a Buffer,
    params: &'a Buffer,
    step: &'a Buffer,
}

impl<'a> MatvecCall<'a> {
    fn buffers(&self) -> [&'a Buffer; 8] {
        [
            &self.matrix.codes,
            &self.matrix.descales,
            self.input,
            self.norm,
            self.output,
            self.bias,
            self.params,
            self.step,
        ]
    }

    fn groups(&self) -> [u32; 3] {
        [self.matrix.groups(), 1, 1]
    }
}

impl Scratch {
    fn new(model: &GpuModel, capacity: usize) -> Result<Self> {
        let config = &model.config;
        let gpu = &model.gpu;
        let (hidden, inner) = (config.hidden_size, config.intermediate_size);
        let (heads, kv_heads, head_dim) =
            (config.head_count, config.kv_head_count, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        let chunks = capacity.div_ceil(ATTENTION_CHUNK);
        let half = head_dim / 2;
        let shift = model.shift();
        let epsilon = config.norm_eps.to_bits();
        let mut table = Vec::with_capacity(capacity * half * 2);
        for position in 0..capacity {
            for (sine, cosine) in rope_table(config, position) {
                table.push(sine);
                table.push(cosine);
            }
        }
        let v_offset = kv_heads * capacity * half;
        let mut caches = Vec::with_capacity(config.layer_count);
        for _ in 0..config.layer_count {
            caches.push(gpu.zeroed(2 * v_offset * 4)?);
        }
        let mut params: Vec<Buffer> = Vec::new();
        let mut constant = |values: &[u32]| -> Result<usize> {
            params.push(gpu.upload(bytes_of(values))?);
            Ok(params.len() - 1)
        };
        let embed = match &model.embedding {
            Table::Int8(matrix) => {
                constant(&[hidden as u32, matrix.row_shift, matrix.blocks as u32, shift])?
            }
            _ => constant(&[hidden as u32])?,
        };
        let norm = constant(&[hidden as u32, epsilon])?;
        let head_width = hidden.next_multiple_of(model.block);
        let head_norm = constant(&[hidden as u32, epsilon, shift, head_width as u32])?;
        let rope = constant(&[
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            capacity as u32,
            u32::from(config.qk_norm),
            match config.rope_mode {
                RopeMode::HalfSplit => 0,
                RopeMode::Interleaved => 1,
            },
            epsilon,
            v_offset as u32,
        ])?;
        let scale = (head_dim as f32).sqrt().recip();
        let attention = constant(&[
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            capacity as u32,
            (65536usize).div_ceil(heads / kv_heads) as u32,
            0,
            scale.to_bits(),
            v_offset as u32,
        ])?;
        // [输出个数, row_shift, blocks, block_shift, 偏置, n, eps 的位, heads, log2(head_dim)]
        let matvec = |matrix: &Matrix, bias: bool, n: usize| {
            [
                matrix.outputs as u32,
                matrix.row_shift,
                matrix.blocks as u32,
                shift,
                u32::from(bias),
                n as u32,
                epsilon,
                heads as u32,
                head_dim.trailing_zeros(),
            ]
        };
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            layers.push([
                constant(&matvec(&layer.qkv, layer.bias.is_some(), hidden))?,
                constant(&matvec(&layer.o, false, q_dim))?,
                constant(&matvec(&layer.gate_up, false, hidden))?,
                constant(&matvec(&layer.down, false, inner))?,
            ]);
        }
        let head = match model.head.as_ref().unwrap_or(&model.embedding) {
            Table::Int8(matrix) => constant(&matvec(matrix, false, hidden))?,
            _ => constant(&[config.vocab_size as u32, hidden as u32])?,
        };
        Ok(Self {
            state: gpu.zeroed(hidden * 4)?,
            normalized: gpu.zeroed(hidden * 4)?,
            qkv: gpu.zeroed((q_dim + 2 * kv_dim) * 4)?,
            hidden: gpu.zeroed(inner * 4)?,
            partials: gpu.zeroed(chunks * heads * (head_dim + 2) * 4)?,
            logits: gpu.zeroed(config.vocab_size * 4)?,
            rope: gpu.upload(bytes_of(&table))?,
            caches,
            params,
            head_values: gpu.zeroed(head_width * 4)?,
            head_sums: gpu.zeroed((head_width / 32) * 4)?,
            head_scales: gpu.zeroed((head_width / 32) * 4)?,
            indices: Indices {
                embed,
                norm,
                head_norm,
                rope,
                attention,
                layers,
                head,
            },
            step: gpu.host_buffer(8)?,
            logits_host: gpu.host_buffer(config.vocab_size * 4)?,
            chunks,
        })
    }

    /// 录制一个 token 的前向中 `keep` 选中的调度。
    fn record(&self, model: &GpuModel, keep: &dyn Fn(Stage) -> bool) -> Result<Recording> {
        let config = &model.config;
        let pipelines = &model.pipelines;
        let hidden = config.hidden_size;
        let (heads, kv_heads) = (config.head_count, config.kv_head_count);
        let dummy = &model.dummy;
        let indices = &self.indices;
        let p = |index: usize| &self.params[index];
        let groups = |count: usize, per: usize| [count.div_ceil(per) as u32, 1, 1];
        let (state, step) = (&self.state, &self.step);
        let call = |pipeline, matrix, input, norm, output, bias, params| MatvecCall {
            pipeline,
            matrix,
            input,
            norm,
            output,
            bias,
            params: p(params),
            step,
        };
        // 嵌入、LM Head（bf16 时另有一次 RMSNorm），每层 6 次。
        let capacity = 3 + model.layers.len() * 6;
        model.gpu.record(capacity, |r| {
            let mut dispatch =
                |stage: Stage, pipeline: &Pipeline, buffers: &[&Buffer], groups: [u32; 3]| {
                    if keep(stage) {
                        r.dispatch(pipeline, buffers, groups)
                    } else {
                        Ok(())
                    }
                };
            match &model.embedding {
                Table::Bf16(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[table, state, step, p(indices.embed)],
                    groups(hidden / 2, 256),
                )?,
                Table::F32(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[table, state, step, p(indices.embed)],
                    groups(hidden, 256),
                )?,
                Table::Int8(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        &matrix.codes,
                        &matrix.descales,
                        state,
                        step,
                        p(indices.embed),
                    ],
                    groups(hidden, 256),
                )?,
            }
            for ((layer, cache), index) in
                model.layers.iter().zip(&self.caches).zip(&indices.layers)
            {
                if !layer.attention_skipped {
                    let bias = layer.bias.as_ref().unwrap_or(dummy);
                    let qkv = call(
                        &pipelines.norm,
                        &layer.qkv,
                        state,
                        &layer.attn_norm,
                        &self.qkv,
                        bias,
                        index[0],
                    );
                    dispatch(Stage::Qkv, qkv.pipeline, &qkv.buffers(), qkv.groups())?;
                    dispatch(
                        Stage::Rope,
                        &pipelines.rope,
                        &[
                            &self.qkv,
                            layer.norms.as_ref().unwrap_or(dummy),
                            &self.rope,
                            cache,
                            step,
                            p(indices.rope),
                        ],
                        [(heads + 2 * kv_heads) as u32, 1, 1],
                    )?;
                    dispatch(
                        Stage::Attention,
                        &pipelines.attention,
                        &[
                            &self.qkv,
                            cache,
                            cache,
                            &self.partials,
                            step,
                            p(indices.attention),
                        ],
                        [self.chunks as u32, heads as u32, 1],
                    )?;
                    let output = call(
                        &pipelines.merge_add,
                        &layer.o,
                        &self.partials,
                        dummy,
                        state,
                        dummy,
                        index[1],
                    );
                    dispatch(
                        Stage::Output,
                        output.pipeline,
                        &output.buffers(),
                        output.groups(),
                    )?;
                }
                if !layer.mlp_skipped {
                    let gate_up = call(
                        &pipelines.norm_swiglu,
                        &layer.gate_up,
                        state,
                        &layer.ffn_norm,
                        &self.hidden,
                        dummy,
                        index[2],
                    );
                    dispatch(
                        Stage::GateUp,
                        gate_up.pipeline,
                        &gate_up.buffers(),
                        gate_up.groups(),
                    )?;
                    let down = call(
                        &pipelines.quantize_add,
                        &layer.down,
                        &self.hidden,
                        dummy,
                        state,
                        dummy,
                        index[3],
                    );
                    dispatch(Stage::Down, down.pipeline, &down.buffers(), down.groups())?;
                }
            }
            match model.head.as_ref().unwrap_or(&model.embedding) {
                Table::Int8(matrix) => {
                    // 先量化一次，各组只读量化好的激活。
                    dispatch(
                        Stage::Head,
                        &pipelines.norm_rows,
                        &[
                            state,
                            &model.final_norm,
                            &self.head_values,
                            &self.head_sums,
                            &self.head_scales,
                            p(indices.head_norm),
                        ],
                        [1, 1, 1],
                    )?;
                    let head = call(
                        &pipelines.loaded,
                        matrix,
                        &self.head_values,
                        &self.head_scales,
                        &self.logits,
                        dummy,
                        indices.head,
                    );
                    dispatch(Stage::Head, head.pipeline, &head.buffers(), head.groups())?;
                }
                Table::Bf16(table) => {
                    dispatch(
                        Stage::Head,
                        &pipelines.rms_norm,
                        &[state, &model.final_norm, &self.normalized, p(indices.norm)],
                        [1, 1, 1],
                    )?;
                    dispatch(
                        Stage::Head,
                        &pipelines.bf16,
                        &[table, &self.normalized, &self.logits, p(indices.head)],
                        groups(config.vocab_size, 32),
                    )?;
                }
                Table::F32(_) => unreachable!("GpuModel::new 已拒绝 f32 的 LM Head"),
            }
            if keep(Stage::Head) {
                r.copy(&self.logits, &self.logits_host, config.vocab_size * 4);
            }
            Ok(())
        })
    }
}

/// 录制时的一次调度（按阶段筛选）。
type Dispatch<'a> = dyn FnMut(Stage, &Pipeline, &[&Buffer], [u32; 3]) -> Result<()> + 'a;

/// 批量 prefill 一次处理的 token 数。
pub const PREFILL_BATCH: usize = 256;

/// 批量 prefill 的显存与按批大小录制的命令。
struct Prefill {
    state: Buffer,
    qkv: Buffer,
    gate_up: Buffer,
    partials: Buffer,
    values: Buffer,
    sums: Buffer,
    scales: Buffer,
    step: Buffer,
    /// 只算 LM Head（读 decode 的 state，最后一批会把最后一个 token 复制过去）。
    head: Recording,
    batches: HashMap<usize, (Recording, Vec<Buffer>)>,
}

impl Prefill {
    fn new(model: &GpuModel, scratch: &Scratch, capacity: usize) -> Result<Self> {
        let config = &model.config;
        let gpu = &model.gpu;
        let batch = PREFILL_BATCH;
        let (hidden, inner, heads) = (
            config.hidden_size,
            config.intermediate_size,
            config.head_count,
        );
        let (q_dim, kv_dim, head_dim) = (config.q_dim(), config.kv_dim(), config.head_dim);
        let block = model.block;
        let width = hidden
            .next_multiple_of(block)
            .max(q_dim)
            .max(inner.next_multiple_of(64));
        let chunks = capacity.div_ceil(ATTENTION_CHUNK);
        // 每个输出缓冲区末尾留一个空位，GEMM 把超出范围的结果写到那里。
        Ok(Self {
            state: gpu.zeroed((batch * hidden + 1) * 4)?,
            qkv: gpu.zeroed((batch * (q_dim + 2 * kv_dim) + 1) * 4)?,
            gate_up: gpu.zeroed((batch * 2 * inner + 1) * 4)?,
            partials: gpu.zeroed(batch * chunks * heads * (head_dim + 2) * 4)?,
            values: gpu.zeroed(batch * width * 4)?,
            sums: gpu.zeroed(batch * (width / 32) * 4)?,
            scales: gpu.zeroed(batch * (width / 32) * 4)?,
            step: gpu.host_buffer((1 + batch) * 4)?,
            head: scratch.record(model, &|stage| stage == Stage::Head)?,
            batches: HashMap::new(),
        })
    }

    /// `tokens` 个 token 一批的命令（第一次用到时录制）。
    fn recording(
        &mut self,
        model: &GpuModel,
        scratch: &Scratch,
        tokens: usize,
    ) -> Result<&Recording> {
        if !self.batches.contains_key(&tokens) {
            let batch = self.record(model, scratch, tokens, &|_| true)?;
            self.batches.insert(tokens, batch);
        }
        Ok(&self.batches[&tokens].0)
    }

    fn record(
        &self,
        model: &GpuModel,
        scratch: &Scratch,
        tokens: usize,
        keep: &dyn Fn(Stage) -> bool,
    ) -> Result<(Recording, Vec<Buffer>)> {
        let config = &model.config;
        let gpu = &model.gpu;
        let pipelines = &model.pipelines;
        let (hidden, inner) = (config.hidden_size, config.intermediate_size);
        let (heads, kv_heads, head_dim) =
            (config.head_count, config.kv_head_count, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        let qkv_dim = q_dim + 2 * kv_dim;
        let block = model.block;
        let shift = model.shift();
        let epsilon = config.norm_eps.to_bits();
        let chunks = scratch.chunks;
        let dummy = &model.dummy;
        let step = &self.step;
        let mut params: Vec<Buffer> = Vec::new();
        let mut constant = |values: &[u32]| -> Result<usize> {
            params.push(gpu.upload(bytes_of(values))?);
            Ok(params.len() - 1)
        };
        let hidden_width = hidden.next_multiple_of(block);
        let inner_width = inner.next_multiple_of(block);
        let norm = constant(&[hidden as u32, epsilon, shift, hidden_width as u32])?;
        let swiglu = constant(&[inner as u32, 0, shift, inner_width as u32])?;
        let finish = constant(&[
            heads as u32,
            head_dim as u32,
            shift,
            q_dim as u32,
            chunks as u32,
        ])?;
        // [rows, blocks, 偏置, tokens, width, 输出每行的长度, 空位]
        let gemm = |matrix: &RowsMatrix, bias: bool, width: usize, stride: usize, spare: usize| {
            [
                matrix.rows as u32,
                matrix.blocks as u32,
                u32::from(bias),
                tokens as u32,
                width as u32,
                stride as u32,
                spare as u32,
            ]
        };
        let mut layers = Vec::new();
        for layer in &model.layers {
            let weights = &layer.prefill;
            layers.push([
                constant(&gemm(
                    &weights.qkv,
                    layer.bias.is_some(),
                    hidden_width,
                    qkv_dim,
                    PREFILL_BATCH * qkv_dim,
                ))?,
                constant(&gemm(
                    &weights.o,
                    false,
                    q_dim,
                    hidden,
                    PREFILL_BATCH * hidden,
                ))?,
                constant(&gemm(
                    &weights.gate_up,
                    false,
                    hidden_width,
                    2 * inner,
                    PREFILL_BATCH * 2 * inner,
                ))?,
                constant(&gemm(
                    &weights.down,
                    false,
                    inner_width,
                    hidden,
                    PREFILL_BATCH * hidden,
                ))?,
            ]);
        }
        let token_groups = tokens.div_ceil(16) as u32;
        let rows = tokens as u32;
        let capacity = 2 + model.layers.len() * 10;
        let recording = gpu.record(capacity, |r| {
            let p = |index: usize| &params[index];
            let mut dispatch =
                |stage: Stage, pipeline: &Pipeline, buffers: &[&Buffer], groups: [u32; 3]| {
                    if keep(stage) {
                        r.dispatch(pipeline, buffers, groups)
                    } else {
                        Ok(())
                    }
                };
            let embed_groups = match &model.embedding {
                Table::Bf16(_) => (hidden / 2).div_ceil(256),
                _ => hidden.div_ceil(256),
            } as u32;
            match &model.embedding {
                Table::Bf16(table) | Table::F32(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        table,
                        &self.state,
                        step,
                        &scratch.params[scratch.indices.embed],
                    ],
                    [embed_groups, rows, 1],
                )?,
                Table::Int8(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        &matrix.codes,
                        &matrix.descales,
                        &self.state,
                        step,
                        &scratch.params[scratch.indices.embed],
                    ],
                    [embed_groups, rows, 1],
                )?,
            }
            let activation = [&self.values, &self.sums, &self.scales];
            for ((layer, cache), index) in model.layers.iter().zip(&scratch.caches).zip(&layers) {
                let weights = &layer.prefill;
                let gemm = |dispatch: &mut Dispatch<'_>,
                            stage: Stage,
                            pipeline: &Pipeline,
                            matrix: &RowsMatrix,
                            output: &Buffer,
                            bias: &Buffer,
                            params: usize| {
                    dispatch(
                        stage,
                        pipeline,
                        &[
                            &matrix.codes,
                            &matrix.descales,
                            activation[0],
                            activation[1],
                            activation[2],
                            output,
                            bias,
                            p(params),
                        ],
                        [matrix.groups(), token_groups, 1],
                    )
                };
                if !layer.attention_skipped {
                    dispatch(
                        Stage::Qkv,
                        &pipelines.norm_rows,
                        &[
                            &self.state,
                            &layer.attn_norm,
                            activation[0],
                            activation[1],
                            activation[2],
                            p(norm),
                        ],
                        [1, rows, 1],
                    )?;
                    gemm(
                        &mut dispatch,
                        Stage::Qkv,
                        &pipelines.gemm,
                        &weights.qkv,
                        &self.qkv,
                        layer.bias.as_ref().unwrap_or(dummy),
                        index[0],
                    )?;
                    dispatch(
                        Stage::Rope,
                        &pipelines.rope,
                        &[
                            &self.qkv,
                            layer.norms.as_ref().unwrap_or(dummy),
                            &scratch.rope,
                            cache,
                            step,
                            &scratch.params[scratch.indices.rope],
                        ],
                        [(heads + 2 * kv_heads) as u32, rows, 1],
                    )?;
                    dispatch(
                        Stage::Attention,
                        &pipelines.attention,
                        &[
                            &self.qkv,
                            cache,
                            cache,
                            &self.partials,
                            step,
                            &scratch.params[scratch.indices.attention],
                        ],
                        [chunks as u32, heads as u32, rows],
                    )?;
                    dispatch(
                        Stage::Output,
                        &pipelines.finish_rows,
                        &[
                            &self.partials,
                            step,
                            activation[0],
                            activation[1],
                            activation[2],
                            p(finish),
                        ],
                        [heads as u32, rows, 1],
                    )?;
                    gemm(
                        &mut dispatch,
                        Stage::Output,
                        &pipelines.gemm_add,
                        &weights.o,
                        &self.state,
                        dummy,
                        index[1],
                    )?;
                }
                if !layer.mlp_skipped {
                    dispatch(
                        Stage::GateUp,
                        &pipelines.norm_rows,
                        &[
                            &self.state,
                            &layer.ffn_norm,
                            activation[0],
                            activation[1],
                            activation[2],
                            p(norm),
                        ],
                        [1, rows, 1],
                    )?;
                    gemm(
                        &mut dispatch,
                        Stage::GateUp,
                        &pipelines.gemm,
                        &weights.gate_up,
                        &self.gate_up,
                        dummy,
                        index[2],
                    )?;
                    dispatch(
                        Stage::Down,
                        &pipelines.swiglu_rows,
                        &[
                            &self.gate_up,
                            dummy,
                            activation[0],
                            activation[1],
                            activation[2],
                            p(swiglu),
                        ],
                        [inner.div_ceil(64) as u32, rows, 1],
                    )?;
                    gemm(
                        &mut dispatch,
                        Stage::Down,
                        &pipelines.gemm_add,
                        &weights.down,
                        &self.state,
                        dummy,
                        index[3],
                    )?;
                }
            }
            // 最后一个 token 的 state 交给 LM Head（decode 的 state）。
            r.copy_region(
                &self.state,
                (tokens - 1) * hidden * 4,
                &scratch.state,
                0,
                hidden * 4,
            );
            Ok(())
        })?;
        Ok((recording, params))
    }
}
