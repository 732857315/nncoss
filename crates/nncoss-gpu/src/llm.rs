//! 在 GPU 上运行 nncoss-llm 的 INT8 模型。
//!
//! [`GpuModel`] 把权重上传到显存：Q/K/V 与 gate/up 各拼成一个矩阵，q_norm 与 k_norm 放在一起。
//! [`GpuSession`] 为一个上下文分配 KV Cache 与中间缓冲区，把一个 token 的整个前向录制成一个命令缓冲；
//! 每个 token 只写入 [位置, token]、提交并读回 logits。各内核逐位复现 CPU 的运算（见
//! `nncoss-gpu-kernels` 的 llm 模块），所以 logits 与 `nncoss_llm::Session` 相同。
//!
//! 支持范围：投影矩阵为 INT8（块长 32 或 64）；嵌入为 bf16、f32 或 INT8；LM Head 为 bf16 或 INT8；
//! f16 KV Cache（INT8 模型的默认精度）；head_dim 为 16 的倍数、2 的幂且不超过 256。
//! prefill 目前逐个 token 进行。

use nncoss_llm::export::{ATTENTION_CHUNK, Tensor, TensorView, default_kv_precision, rope_table};
use nncoss_llm::{Config, KvPrecision, Model, RopeMode};

use crate::{
    ATTENTION, ATTENTION_FINISH, BF16_MATVEC, Buffer, EMBED_BF16, EMBED_F32, EMBED_Q8, Error, Gpu,
    Pipeline, Q8_MATVEC, QK_ROPE_CACHE, RMS_NORM, Recording, Result, SWIGLU_QUANTIZE, bytes_of,
    floats,
};

/// 内核共享内存决定的上限。
const MAX_WIDTH: usize = 8192;

fn unsupported(what: impl Into<String>) -> Error {
    Error(format!("GPU 暂不支持：{}", what.into()))
}

/// 显存中的 INT8 矩阵，分块布局（见内核 `tiled_int8_word`）：每 2^row_shift 行一组。
struct Matrix {
    codes: Buffer,
    descales: Buffer,
    rows: usize,
    row_shift: u32,
    blocks: usize,
}

impl Matrix {
    fn rows_per_group(&self) -> usize {
        1 << self.row_shift
    }
}

/// 每组的行数：2 的幂，不超过 32，使每组的项数（行数 × 块数）尽量不少于 256。
fn rows_per_group(blocks: usize) -> usize {
    let mut rows = 1;
    while rows * blocks < 256 && rows < 32 {
        rows *= 2;
    }
    rows
}

/// 行主序的 INT8 矩阵（每行 width 字节、blocks 个还原系数）改排成分块布局。
fn tile_int8(
    codes: &[i8],
    descales: &[f32],
    rows: usize,
    width: usize,
    block: usize,
    group_rows: usize,
) -> (Vec<u8>, Vec<f32>) {
    let blocks = width / block;
    let vectors = block / 16;
    let items = group_rows * blocks;
    let chunks = items.div_ceil(64);
    let groups = rows.div_ceil(group_rows);
    let mut tiled = vec![0u8; groups * chunks * 64 * block];
    let mut tiled_descales = vec![0.0f32; groups * items];
    for group in 0..groups {
        for item in 0..items {
            let (block_index, slot) = (item / group_rows, item % group_rows);
            let row = group * group_rows + slot;
            if row >= rows {
                continue;
            }
            tiled_descales[group * items + item] = descales[row * blocks + block_index];
            let (chunk, lane) = (item / 64, item % 64);
            for part in 0..vectors {
                let unit = ((group * chunks + chunk) * vectors + part) * 64 + lane;
                let source = row * width + block_index * block + part * 16;
                for (target, code) in tiled[unit * 16..unit * 16 + 16]
                    .iter_mut()
                    .zip(&codes[source..source + 16])
                {
                    *target = *code as u8;
                }
            }
        }
    }
    (tiled, tiled_descales)
}

/// 把若干个列数相同的 INT8 矩阵按行拼起来上传。
fn upload_int8(gpu: &Gpu, views: &[TensorView<'_>], block: usize, name: &str) -> Result<Matrix> {
    let mut codes: Vec<i8> = Vec::new();
    let mut descales: Vec<f32> = Vec::new();
    let mut rows = 0;
    let mut width = 0;
    for view in views {
        let Tensor::Int8(tensor) = view.data else {
            return Err(unsupported(format!("{name} 不是 INT8")));
        };
        if tensor.block() != block {
            return Err(unsupported(format!("{name} 的块长与模型不同")));
        }
        let (part_codes, part_descales) = tensor.row_major();
        let part_width = tensor.blocks() * block;
        if width != 0 && part_width != width {
            return Err(unsupported(format!("{name} 的各部分列数不同")));
        }
        width = part_width;
        rows += view.rows;
        codes.extend_from_slice(&part_codes);
        descales.extend_from_slice(&part_descales);
    }
    let blocks = width / block;
    let group_rows = rows_per_group(blocks);
    if group_rows * blocks > 1024 {
        return Err(unsupported(format!("{name} 的列数 {width}")));
    }
    let (tiled, tiled_descales) = tile_int8(&codes, &descales, rows, width, block, group_rows);
    Ok(Matrix {
        codes: gpu.upload(&tiled)?,
        descales: gpu.upload(bytes_of(&tiled_descales))?,
        rows,
        row_shift: group_rows.trailing_zeros(),
        blocks,
    })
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
    attention_skipped: bool,
    mlp_skipped: bool,
}

struct Pipelines {
    embed: Pipeline,
    rms_norm: Pipeline,
    swiglu: Pipeline,
    matvec: Pipeline,
    bf16: Pipeline,
    rope: Pipeline,
    attention: Pipeline,
    finish: Pipeline,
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
            layers.push(Layer {
                attn_norm: gpu.upload(bytes_of(view.attn_norm))?,
                qkv: upload_int8(gpu, &[view.q, view.k, view.v], block, "Q/K/V")?,
                bias,
                norms,
                o: upload_int8(gpu, &[view.o], block, "o_proj")?,
                ffn_norm: gpu.upload(bytes_of(view.ffn_norm))?,
                gate_up: upload_int8(gpu, &[view.gate, view.up], block, "gate/up")?,
                down: upload_int8(gpu, &[view.down], block, "down_proj")?,
                attention_skipped: view.attention_skipped,
                mlp_skipped: view.mlp_skipped,
            });
        }
        let pipelines = Pipelines {
            embed: gpu.pipeline(match embedding {
                Table::Bf16(_) => EMBED_BF16,
                Table::F32(_) => EMBED_F32,
                Table::Int8(_) => EMBED_Q8,
            })?,
            rms_norm: gpu.pipeline(RMS_NORM)?,
            swiglu: gpu.pipeline(SWIGLU_QUANTIZE)?,
            matvec: gpu.pipeline(Q8_MATVEC)?,
            bf16: gpu.pipeline(BF16_MATVEC)?,
            rope: gpu.pipeline(QK_ROPE_CACHE)?,
            attention: gpu.pipeline(ATTENTION)?,
            finish: gpu.pipeline(ATTENTION_FINISH)?,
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
    if config.int8_block != 32 && config.int8_block != 64 {
        return Err(unsupported("INT8 块长"));
    }
    if default_kv_precision(config) != KvPrecision::F16 {
        return Err(unsupported("f16 以外的 KV Cache"));
    }
    let head_dim = config.head_dim;
    if !head_dim.is_multiple_of(16) || !head_dim.is_power_of_two() || head_dim > 256 {
        return Err(unsupported(format!("head_dim = {head_dim}")));
    }
    if !head_dim.is_multiple_of(config.int8_block) {
        return Err(unsupported("head_dim 不是块长的倍数"));
    }
    let group = config.head_count / config.kv_head_count;
    if !group.is_power_of_two() {
        return Err(unsupported(format!("每个 KV 头对应 {group} 个 Q 头")));
    }
    if config.hidden_size > MAX_WIDTH || config.intermediate_size > MAX_WIDTH {
        return Err(unsupported("hidden 或 intermediate 超过 8192"));
    }
    Ok(())
}

/// 一个 token 的前向中的一类调度，用于分别计时（[`GpuSession::profile`]）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Embed,
    Norm,
    Qkv,
    Rope,
    Attention,
    Finish,
    Output,
    GateUp,
    Swiglu,
    Down,
    Head,
}

impl Stage {
    pub const ALL: [Stage; 11] = [
        Stage::Embed,
        Stage::Norm,
        Stage::Qkv,
        Stage::Rope,
        Stage::Attention,
        Stage::Finish,
        Stage::Output,
        Stage::GateUp,
        Stage::Swiglu,
        Stage::Down,
        Stage::Head,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Embed => "嵌入",
            Stage::Norm => "RMSNorm",
            Stage::Qkv => "Q/K/V",
            Stage::Rope => "Q/K 归一化与 RoPE",
            Stage::Attention => "注意力",
            Stage::Finish => "注意力合并",
            Stage::Output => "o_proj",
            Stage::GateUp => "gate/up",
            Stage::Swiglu => "SwiGLU",
            Stage::Down => "down_proj",
            Stage::Head => "LM Head",
        }
    }
}

/// 参数缓冲区在 `Scratch::params` 中的位置。
struct Indices {
    embed: usize,
    norm_quantize: usize,
    norm_plain: usize,
    rope: usize,
    attention: usize,
    finish: usize,
    swiglu: usize,
    /// 每层的 Q/K/V、o_proj、gate/up、down_proj。
    layers: Vec<[usize; 4]>,
    head: usize,
}

/// 一个上下文的显存：中间结果、KV Cache、RoPE 表与各调度的参数。
struct Scratch {
    state: Buffer,
    normalized: Buffer,
    codes: Buffer,
    descales: Buffer,
    qkv: Buffer,
    attended: Buffer,
    gate_up: Buffer,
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
}

impl<'m> GpuSession<'m> {
    /// 最多 `max_context` 个位置（不超过模型的 max_context）。
    pub fn new(model: &'m GpuModel, max_context: usize) -> Result<Self> {
        let config = &model.config;
        if max_context == 0 || max_context > config.max_context {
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

    /// 依次处理 `tokens`（逐个 token，与 CPU 的批量 prefill 结果逐位相同）。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        if self.position + tokens.len() > self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        for token in tokens {
            self.decode(*token)?;
        }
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

/// INT8 矩阵乘向量的一次调度：管线、7 个绑定与工作组数。`rest` 为激活码、激活还原系数、
/// 输出、偏置与参数。
fn matvec_call<'a>(
    pipelines: &'a Pipelines,
    matrix: &'a Matrix,
    rest: [&'a Buffer; 5],
) -> (&'a Pipeline, [&'a Buffer; 7], [u32; 3]) {
    let [codes, descales, output, bias, params] = rest;
    (
        &pipelines.matvec,
        [
            &matrix.codes,
            &matrix.descales,
            codes,
            descales,
            output,
            bias,
            params,
        ],
        [matrix.rows.div_ceil(matrix.rows_per_group()) as u32, 1, 1],
    )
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
        // 激活最宽为 hidden、q_dim 与 intermediate（补齐到 64）中的最大者。
        let widest = hidden.max(q_dim).max(inner.next_multiple_of(64));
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
        let norm_quantize = constant(&[hidden as u32, epsilon, 1, shift])?;
        let norm_plain = constant(&[hidden as u32, epsilon, 0, shift])?;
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
            (heads / kv_heads).trailing_zeros(),
            0,
            scale.to_bits(),
            v_offset as u32,
        ])?;
        let finish = constant(&[heads as u32, head_dim as u32, shift])?;
        let swiglu = constant(&[inner as u32, shift])?;
        let matvec = |matrix: &Matrix, mode: u32| {
            [
                matrix.rows as u32,
                matrix.row_shift,
                matrix.blocks as u32,
                shift,
                mode,
            ]
        };
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let qkv_mode = if layer.bias.is_some() { 2 } else { 0 };
            layers.push([
                constant(&matvec(&layer.qkv, qkv_mode))?,
                constant(&matvec(&layer.o, 1))?,
                constant(&matvec(&layer.gate_up, 0))?,
                constant(&matvec(&layer.down, 1))?,
            ]);
        }
        let head = match model.head.as_ref().unwrap_or(&model.embedding) {
            Table::Int8(matrix) => constant(&matvec(matrix, 0))?,
            _ => constant(&[config.vocab_size as u32, hidden as u32])?,
        };
        Ok(Self {
            state: gpu.zeroed(hidden * 4)?,
            normalized: gpu.zeroed(hidden * 4)?,
            codes: gpu.zeroed(widest)?,
            descales: gpu.zeroed(widest / 32 * 4 + 16)?,
            qkv: gpu.zeroed((q_dim + 2 * kv_dim) * 4)?,
            attended: gpu.zeroed(q_dim * 4)?,
            gate_up: gpu.zeroed(2 * inner * 4)?,
            partials: gpu.zeroed(chunks * heads * (head_dim + 2) * 4)?,
            logits: gpu.zeroed(config.vocab_size * 4)?,
            rope: gpu.upload(bytes_of(&table))?,
            caches,
            params,
            indices: Indices {
                embed,
                norm_quantize,
                norm_plain,
                rope,
                attention,
                finish,
                swiglu,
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
        let (hidden, inner) = (config.hidden_size, config.intermediate_size);
        let (heads, kv_heads) = (config.head_count, config.kv_head_count);
        let dummy = &model.dummy;
        let indices = &self.indices;
        let p = |index: usize| &self.params[index];
        let groups = |count: usize, per: usize| [count.div_ceil(per) as u32, 1, 1];
        let (state, normalized, codes, descales) =
            (&self.state, &self.normalized, &self.codes, &self.descales);
        let step = &self.step;
        // 嵌入、末尾的 RMSNorm 与 LM Head，每层注意力 6 次、MLP 4 次。
        let capacity = 3 + model.layers.len() * 10;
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
                let matvec = |matrix, output, bias, params| {
                    matvec_call(
                        pipelines,
                        matrix,
                        [codes, descales, output, bias, p(params)],
                    )
                };
                if !layer.attention_skipped {
                    dispatch(
                        Stage::Norm,
                        &pipelines.rms_norm,
                        &[
                            state,
                            &layer.attn_norm,
                            normalized,
                            codes,
                            descales,
                            p(indices.norm_quantize),
                        ],
                        [1, 1, 1],
                    )?;
                    let (pipeline, buffers, size) = matvec(
                        &layer.qkv,
                        &self.qkv,
                        layer.bias.as_ref().unwrap_or(dummy),
                        index[0],
                    );
                    dispatch(Stage::Qkv, pipeline, &buffers, size)?;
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
                    dispatch(
                        Stage::Finish,
                        &pipelines.finish,
                        &[
                            &self.partials,
                            &self.attended,
                            dummy,
                            codes,
                            descales,
                            step,
                            p(indices.finish),
                        ],
                        [heads as u32, 1, 1],
                    )?;
                    let (pipeline, buffers, size) = matvec(&layer.o, state, dummy, index[1]);
                    dispatch(Stage::Output, pipeline, &buffers, size)?;
                }
                if !layer.mlp_skipped {
                    dispatch(
                        Stage::Norm,
                        &pipelines.rms_norm,
                        &[
                            state,
                            &layer.ffn_norm,
                            normalized,
                            codes,
                            descales,
                            p(indices.norm_quantize),
                        ],
                        [1, 1, 1],
                    )?;
                    let (pipeline, buffers, size) =
                        matvec(&layer.gate_up, &self.gate_up, dummy, index[2]);
                    dispatch(Stage::GateUp, pipeline, &buffers, size)?;
                    dispatch(
                        Stage::Swiglu,
                        &pipelines.swiglu,
                        &[
                            &self.gate_up,
                            dummy,
                            dummy,
                            codes,
                            descales,
                            p(indices.swiglu),
                        ],
                        groups(inner, 64),
                    )?;
                    let (pipeline, buffers, size) = matvec(&layer.down, state, dummy, index[3]);
                    dispatch(Stage::Down, pipeline, &buffers, size)?;
                }
            }
            match model.head.as_ref().unwrap_or(&model.embedding) {
                Table::Int8(matrix) => {
                    dispatch(
                        Stage::Norm,
                        &pipelines.rms_norm,
                        &[
                            state,
                            &model.final_norm,
                            normalized,
                            codes,
                            descales,
                            p(indices.norm_quantize),
                        ],
                        [1, 1, 1],
                    )?;
                    let (pipeline, buffers, size) = matvec_call(
                        pipelines,
                        matrix,
                        [codes, descales, &self.logits, dummy, p(indices.head)],
                    );
                    dispatch(Stage::Head, pipeline, &buffers, size)?;
                }
                Table::Bf16(table) => {
                    dispatch(
                        Stage::Norm,
                        &pipelines.rms_norm,
                        &[
                            state,
                            &model.final_norm,
                            normalized,
                            codes,
                            descales,
                            p(indices.norm_plain),
                        ],
                        [1, 1, 1],
                    )?;
                    dispatch(
                        Stage::Head,
                        &pipelines.bf16,
                        &[table, normalized, &self.logits, p(indices.head)],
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
