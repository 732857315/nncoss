use std::sync::Arc;

use crate::KvPrecision;
use crate::Sampler;
use crate::cache::{KvCache, KvLayer};
use crate::model::Model;
use crate::ops::{
    AttentionShape, add_assign, apply_rope_table, attention, hadamard_heads, rms_norm_heads,
    rms_norm_into, rope_frequencies, rope_table, swiglu,
};
use crate::pool::{SharedPtr, parallel_units};
#[cfg(nncoss_gpu)]
use crate::q4::linear_rows_1tok;
use crate::q4::{Activation, Linear, linear_into, linear_many};
use crate::sparse::{ColumnMatrix, InputSparsity, SparseInput, kept_channels};
use crate::{Error, Result, SamplingConfig};

/// 稠密解码器 CPU + GPU 协同加速状态（逐位复现 CPU 推理，零精度损失）：
/// - 将超大词表 LM Head 按行切分：`[0..head_split]` 异步派发到 GPU 独显，同时多核 CPU 计算 `[head_split..vocab]`；
/// - 可选（`NNCOSS_HYBRID_MLP=1`）把每层 `up_proj` 异步派发到 GPU，与 CPU `gate_proj` 并行重叠。
#[cfg(nncoss_gpu)]
pub struct HybridDense {
    head_split: usize,
    head_runner: Option<nncoss_gpu::nn::GpuMatvecRunner>,
    up_runners: Vec<Option<nncoss_gpu::nn::GpuMatvecRunner>>,
}

#[cfg(nncoss_gpu)]
impl std::fmt::Debug for HybridDense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HybridDense")
            .field("head_split", &self.head_split)
            .field("has_head", &self.head_runner.is_some())
            .field("up_layers", &self.up_runners.len())
            .finish()
    }
}

#[cfg(nncoss_gpu)]
impl HybridDense {
    pub fn new(gpu: &nncoss_gpu::Gpu, model: &Model) -> std::result::Result<Self, String> {
        let vocab = model.config.vocab_size;
        let hidden = model.config.hidden_size;
        let head = model.head();
        let head_bytes = match head {
            nncoss_core::Weight::Q8(_) => vocab.saturating_mul(hidden),
            nncoss_core::Weight::Q4(_) => vocab.saturating_mul(hidden) / 2,
            _ => 0,
        };
        // 小于 64 MiB 的极小词表头（如 0.3B Q4 仅 43 MiB，CPU 仅 ~1.2 ms）不值得跨 PCIe 提交；
        // ≥ 64 MiB（如 0.3B Q8_0 82 MiB、0.6B Q4 86 MiB、0.6B Q8_0 165 MiB）开启双总线切分。
        let default_frac = if head_bytes < 64 * 1024 * 1024 {
            0.0_f32
        } else {
            match head {
                nncoss_core::Weight::Q8(_) => 0.48_f32,
                nncoss_core::Weight::Q4(_) => 0.35_f32,
                _ => 0.0_f32,
            }
        };
        let frac = std::env::var("NNCOSS_HYBRID_SPLIT")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.95))
            .unwrap_or(default_frac);
        let enable_mlp = std::env::var("NNCOSS_HYBRID_MLP")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let hybrid = Self::with_split(gpu, model, frac, enable_mlp);
        if head_bytes > 0 && vocab >= 128 && frac > 0.0 && hybrid.head_runner.is_none() {
            return Err("不能创建混合输出投影的 GPU 分片".into());
        }
        Ok(hybrid)
    }

    fn with_split(gpu: &nncoss_gpu::Gpu, model: &Model, frac: f32, enable_mlp: bool) -> Self {
        let vocab = model.config.vocab_size;
        let split = if frac <= 0.0 || vocab < 128 {
            0
        } else {
            let raw = ((vocab as f32 * frac).round() as usize) & !63usize;
            raw.clamp(64, vocab.saturating_sub(64) & !63usize)
        };
        let head_runner = if split >= 64 && split < vocab {
            match model.head() {
                nncoss_core::Weight::Q4(m) => {
                    nncoss_gpu::nn::GpuMatvecRunner::from_q4_rows(gpu, m, 0..split, None).ok()
                }
                nncoss_core::Weight::Q8(m) => {
                    nncoss_gpu::nn::GpuMatvecRunner::from_q8_rows(gpu, m, 0..split, None).ok()
                }
                _ => None,
            }
        } else {
            None
        };
        let up_runners = if enable_mlp {
            let inter = model.config.intermediate_size;
            model
                .layers
                .iter()
                .map(|layer| match &layer.up_proj {
                    nncoss_core::Weight::Q4(m) => {
                        nncoss_gpu::nn::GpuMatvecRunner::from_q4_rows(gpu, m, 0..inter, None).ok()
                    }
                    nncoss_core::Weight::Q8(m) => {
                        nncoss_gpu::nn::GpuMatvecRunner::from_q8_rows(gpu, m, 0..inter, None).ok()
                    }
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            head_split: if head_runner.is_some() { split } else { 0 },
            head_runner,
            up_runners,
        }
    }

    fn compute_head(&self, weight: &nncoss_core::Weight, x: &[f32], out: &mut [f32]) -> bool {
        let Some(runner) = self.head_runner.as_ref() else {
            return false;
        };
        let split = self.head_split;
        let vocab = out.len();
        let Ok(pending) = runner.launch_async(x) else {
            return false;
        };
        linear_rows_1tok(weight, x, split..vocab, None, &mut out[split..]);
        pending.collect(&mut out[..split]).is_ok()
    }
}

const PREFILL_BLOCK: usize = 32;
const DRAFT_NGRAM: usize = 3;
const DRAFT_MIN_NGRAM: usize = 2;
/// 以嵌入向量输入的位置在 token 历史中的占位值（不会与真实 token 相同，推测解码也不会选中它）。
const EMBEDDING_POSITION: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputRows {
    CacheOnly,
    Last,
    All,
}

/// 一次前向的输入：token（查嵌入表）或直接给出的嵌入向量（每个位置 hidden_size 个值）。
#[derive(Clone, Copy)]
enum Input<'a> {
    Tokens(&'a [u32]),
    Embeddings(&'a [f32]),
}

impl Input<'_> {
    fn count(self, hidden: usize) -> usize {
        match self {
            Self::Tokens(tokens) => tokens.len(),
            Self::Embeddings(values) => values.len() / hidden,
        }
    }
}

#[derive(Debug, Default)]
struct Scratch {
    state: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    block_logits: Vec<f32>,
    scores: Vec<f32>,
    activations: Vec<Activation>,
    rope_frequencies: Vec<f32>,
    rope: Vec<(f32, f32)>,
    sparse: SparseInput,
    sparse_second: SparseInput,
    fused: Vec<f32>,
    fused_second: Vec<f32>,
}

impl Scratch {
    fn new(model: &Model) -> Self {
        let config = &model.config;
        Self {
            hidden: vec![0.0; config.hidden_size],
            rope_frequencies: rope_frequencies(config.head_dim, config.rope_theta),
            ..Self::default()
        }
    }

    fn reserve(&mut self, model: &Model, tokens: usize) {
        let config = &model.config;
        let hidden = config.hidden_size;
        for (buffer, width) in [
            (&mut self.state, hidden),
            (&mut self.normalized, hidden),
            (&mut self.query, config.q_dim()),
            (&mut self.key, config.kv_dim()),
            (&mut self.value, config.kv_dim()),
            (&mut self.attended, config.q_dim()),
            (&mut self.projected, hidden),
            (&mut self.gate, config.intermediate_size),
            (&mut self.up, config.intermediate_size),
        ] {
            buffer.resize(tokens * width, 0.0);
        }
        self.activations.resize_with(tokens, Activation::default);
    }
}

#[derive(Debug)]
pub struct Session {
    model: Arc<Model>,
    cache: KvCache,
    max_context: usize,
    logits: Vec<f32>,
    has_logits: bool,
    sampler: Sampler,
    scratch: Scratch,
    history: Vec<u32>,
    /// 为 false 时 prefill／decode 不计算 logits（调用方用 [`Session::hidden_state`] 自己算输出）。
    compute_logits: bool,
    /// `scratch.hidden` 中最后一个位置所在的行；尚未前向时为 None。
    hidden_row: Option<usize>,
    speculation: bool,
    /// decode 时各部分矩阵输入丢弃的通道比例（见 sparse.rs）。
    sparsity: InputSparsity,
    drafted: usize,
    accepted: usize,
    #[cfg(nncoss_gpu)]
    hybrid: Option<Arc<HybridDense>>,
    #[cfg(all(nncoss_gpu, feature = "synthetic"))]
    hybrid_dispatches: (usize, usize),
    #[cfg(test)]
    fail_at_position: Option<usize>,
}

impl Session {
    pub fn new(model: Arc<Model>, max_context: usize) -> Result<Self> {
        let maximum = if max_context == 0 {
            model.config.max_context
        } else {
            max_context
        };
        if maximum > model.config.max_context {
            return Err(Error::ContextLength {
                requested: maximum,
                maximum: model.config.max_context,
            });
        }
        let precision = if model.config.quantized || model.config.int8 {
            KvPrecision::F16
        } else {
            KvPrecision::F32
        };
        Ok(Self {
            cache: KvCache::new(
                model.config.layer_count,
                model.config.kv_head_count,
                model.config.head_dim,
                precision,
            ),
            scratch: Scratch::new(&model),
            model,
            max_context: maximum,
            logits: Vec::new(),
            has_logits: false,
            sampler: Sampler::new(SamplingConfig::default(), 0)?,
            history: Vec::new(),
            compute_logits: true,
            hidden_row: None,
            speculation: true,
            sparsity: InputSparsity::NONE,
            drafted: 0,
            accepted: 0,
            #[cfg(nncoss_gpu)]
            hybrid: None,
            #[cfg(all(nncoss_gpu, feature = "synthetic"))]
            hybrid_dispatches: (0, 0),
            #[cfg(test)]
            fail_at_position: None,
        })
    }

    #[cfg(nncoss_gpu)]
    pub fn set_hybrid(&mut self, hybrid: Option<Arc<HybridDense>>) {
        self.hybrid = hybrid;
    }

    pub fn is_hybrid(&self) -> bool {
        #[cfg(nncoss_gpu)]
        {
            self.hybrid.is_some()
        }
        #[cfg(not(nncoss_gpu))]
        {
            false
        }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn position(&self) -> usize {
        self.cache.len()
    }

    /// 最多的位置数。
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        self.history.clear();
        self.has_logits = false;
        self.hidden_row = None;
    }

    /// 关闭后 prefill／decode 只更新 KV Cache 与隐藏状态，不再用 LM Head 计算 logits
    /// （[`Session::last_logits`] 返回 `NoLogits`）。输出头在模型之外、或只需要隐藏状态时使用，
    /// 例如 TTS 的多码本预测器每一步换一个输出头。默认开启。
    pub fn set_compute_logits(&mut self, enabled: bool) {
        self.compute_logits = enabled;
        if !enabled {
            self.has_logits = false;
        }
    }

    /// 最近一次 prefill／decode 最后一个位置的隐藏状态：经过最终 RMSNorm、尚未乘 LM Head，
    /// 长度为 hidden_size。
    pub fn hidden_state(&self) -> Result<&[f32]> {
        let hidden = self.model.config.hidden_size;
        let row = self.hidden_row.ok_or(Error::NoLogits)?;
        Ok(&self.scratch.hidden[row * hidden..(row + 1) * hidden])
    }

    /// 更换 KV Cache 的存储精度并清空会话。Q4 模型默认 f16，f32 模型默认 f32。
    pub fn set_kv_precision(&mut self, precision: KvPrecision) {
        let config = &self.model.config;
        self.cache = KvCache::new(
            config.layer_count,
            config.kv_head_count,
            config.head_dim,
            precision,
        );
        self.reset();
    }

    pub fn kv_precision(&self) -> KvPrecision {
        self.cache.precision()
    }

    /// decode 与推测解码两 token 校验时，每个 token 只保留各矩阵输入中绝对值最大的一部分通道，
    /// 其余通道对应的权重列不再读取；prefill 仍完整计算。按启用的部位（attn / mlp / head）惰性建立
    /// 按列副本，只支持 Q4 模型。
    pub fn set_input_sparsity(&mut self, sparsity: InputSparsity) -> Result<()> {
        sparsity.validate()?;
        if (sparsity.attention > 0.0 && self.model.column_qkv().is_none())
            || (sparsity.mlp > 0.0 && self.model.column_gate_up().is_none())
            || (sparsity.head > 0.0 && self.model.column_head().is_none())
        {
            return Err(Error::Unsupported("输入稀疏化只支持 Q4 模型"));
        }
        self.sparsity = sparsity;
        Ok(())
    }

    pub fn input_sparsity(&self) -> InputSparsity {
        self.sparsity
    }

    pub fn set_speculation(&mut self, enabled: bool) {
        self.speculation = enabled;
    }

    pub fn speculation_counts(&self) -> (usize, usize) {
        (self.drafted, self.accepted)
    }

    pub fn set_sampler(&mut self, config: SamplingConfig, seed: u64) -> Result<()> {
        self.sampler = Sampler::new(config, seed)?;
        Ok(())
    }

    // INT8 和 Q4 大批量下复用同一份权重，减少逐层读取和线程池同步。
    // 16 MiB 只估算九个主要 f32 工作区，不含 Q4 激活码和点积补偿等临时缓冲。
    // 至少保留原来的 32 行。
    // 稀疏路径可能对单 token 尾批启用剪枝，必须保留原分块。
    fn prefill_block(&self) -> usize {
        let cfg = &self.model.config;
        if !(cfg.int8 || cfg.quantized)
            || self.sparsity.is_enabled()
            || cfg!(target_arch = "wasm32")
        {
            return PREFILL_BLOCK;
        }
        let floats = 3 * cfg.hidden_size + 2 * (cfg.q_dim() + cfg.kv_dim() + cfg.intermediate_size);
        let rows = (16 << 20) / (floats * size_of::<f32>()).max(1);
        rows.clamp(PREFILL_BLOCK, 256) / PREFILL_BLOCK * PREFILL_BLOCK
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("prefill tokens 不能为空"));
        }
        self.validate_tokens(tokens)?;
        let start = self.cache.len();
        self.prefill_blocks(
            start,
            tokens.chunks(self.prefill_block()).map(Input::Tokens),
        )
    }

    fn prefill_blocks<'a>(
        &mut self,
        start: usize,
        blocks: impl ExactSizeIterator<Item = Input<'a>>,
    ) -> Result<()> {
        let last = blocks.len() - 1;
        for (index, block) in blocks.enumerate() {
            // 中间批只追加 KV 和历史，末批成功前保留调用者可见的旧隐藏态与 logits。
            let output = if index == last {
                OutputRows::Last
            } else {
                OutputRows::CacheOnly
            };
            if let Err(error) = self.forward(block, output) {
                self.rewind_to(start);
                return Err(error);
            }
        }
        self.commit_hidden(false);
        Ok(())
    }

    pub fn decode(&mut self, token: u32) -> Result<()> {
        self.validate_tokens(&[token])?;
        self.forward(Input::Tokens(&[token]), OutputRows::Last)?;
        self.commit_hidden(true);
        Ok(())
    }

    /// 与 [`Session::prefill`] 相同，但每个位置的输入直接是嵌入向量（`embeddings` 按位置依次排列，
    /// 每个位置 hidden_size 个值），不查模型的嵌入表。用于输入由多路嵌入相加而成的模型，
    /// 例如 TTS 把文本投影与多个码本的嵌入相加后送入 Transformer。之后可与 token 输入混用。
    pub fn prefill_embeddings(&mut self, embeddings: &[f32]) -> Result<()> {
        let hidden = self.model.config.hidden_size;
        self.validate_embeddings(embeddings)?;
        let start = self.cache.len();
        self.prefill_blocks(
            start,
            embeddings
                .chunks(self.prefill_block() * hidden)
                .map(Input::Embeddings),
        )
    }

    /// 以一个嵌入向量（hidden_size 个值）为输入解码一个位置，见 [`Session::prefill_embeddings`]。
    pub fn decode_embedding(&mut self, embedding: &[f32]) -> Result<()> {
        if embedding.len() != self.model.config.hidden_size {
            return Err(Error::InvalidArgument("嵌入向量的长度必须等于 hidden_size"));
        }
        self.validate_embeddings(embedding)?;
        self.forward(Input::Embeddings(embedding), OutputRows::Last)?;
        self.commit_hidden(true);
        Ok(())
    }

    pub fn last_logits(&self) -> Result<&[f32]> {
        if self.has_logits {
            Ok(&self.logits)
        } else {
            Err(Error::NoLogits)
        }
    }

    pub fn sample_next(&mut self) -> Result<u32> {
        if !self.has_logits {
            return Err(Error::NoLogits);
        }
        self.sampler.sample(&self.logits)
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        self.generate_with(prompt, max_new_tokens, eos_tokens, |_| true)
    }

    /// 与 [`Session::generate`] 相同，每得到一个 token 就调用一次 `on_token`（流式输出）。
    ///
    /// `on_token` 返回 false 时停止生成：这个 token 仍计入结果并写入 KV Cache，之后可以接着
    /// prefill 或 decode。返回的 token 与 `on_token` 收到的依次相同；一直返回 true 时结果与
    /// `generate` 逐个相同。
    pub fn generate_with(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_tokens: &[u32],
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.prefill(prompt)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        if max_new_tokens == 0 {
            return Ok(generated);
        }
        let mut pending = self.sample_next()?;
        loop {
            if eos_tokens.contains(&pending) {
                break;
            }
            generated.push(pending);
            if !on_token(pending) {
                self.decode(pending)?;
                break;
            }
            let draft = if generated.len() < max_new_tokens {
                self.draft(pending)
            } else {
                None
            };
            let Some(draft) = draft else {
                self.decode(pending)?;
                if generated.len() == max_new_tokens {
                    break;
                }
                pending = self.sample_next()?;
                continue;
            };
            self.verify(pending, draft)?;
            self.drafted += 1;
            let vocab = self.model.config.vocab_size;
            let (accepted, token) = self
                .sampler
                .sample_with_draft(&self.scratch.block_logits[..vocab], draft)?;
            if !accepted || eos_tokens.contains(&draft) {
                self.rewind_to(self.cache.len() - 1);
                self.use_block_logits(0);
                if accepted {
                    break;
                }
                pending = token;
                continue;
            }
            self.accepted += 1;
            generated.push(draft);
            self.use_block_logits(1);
            if !on_token(draft) || generated.len() == max_new_tokens {
                break;
            }
            pending = self.sample_next()?;
        }
        Ok(generated)
    }

    fn draft(&self, last: u32) -> Option<u32> {
        if !self.speculation || self.position() + 2 > self.max_context {
            return None;
        }
        draft_token(&self.history, last).filter(|token| *token != EMBEDDING_POSITION)
    }

    fn verify(&mut self, token: u32, draft: u32) -> Result<()> {
        self.validate_tokens(&[token, draft])?;
        self.forward(Input::Tokens(&[token, draft]), OutputRows::All)?;
        let vocab = self.model.config.vocab_size;
        let hidden = self.model.config.hidden_size;
        let Scratch {
            hidden: states,
            block_logits,
            activations,
            sparse,
            sparse_second,
            ..
        } = &mut self.scratch;
        block_logits.clear();
        block_logits.resize(2 * vocab, 0.0);
        let head_sparse = (self.sparsity.head > 0.0)
            .then(|| self.model.column_head())
            .flatten()
            .is_some_and(|head| {
                let (out0, out1) = block_logits.split_at_mut(vocab);
                sparse_multiply_pair(
                    sparse,
                    sparse_second,
                    head,
                    &states[..hidden],
                    &states[hidden..2 * hidden],
                    self.sparsity.head,
                    out0,
                    out1,
                )
            });
        if !head_sparse {
            linear_many(
                &states[..2 * hidden],
                &mut activations[..2],
                &mut [Linear {
                    weight: self.model.head(),
                    bias: None,
                    output: block_logits,
                }],
            );
        }
        Ok(())
    }

    fn use_block_logits(&mut self, row: usize) {
        let vocab = self.model.config.vocab_size;
        self.logits.clear();
        self.logits
            .extend_from_slice(&self.scratch.block_logits[row * vocab..(row + 1) * vocab]);
        self.has_logits = true;
        self.hidden_row = Some(row);
    }

    fn rewind_to(&mut self, length: usize) {
        self.cache.truncate(length);
        self.history.truncate(length);
    }

    fn validate_embeddings(&self, embeddings: &[f32]) -> Result<()> {
        let hidden = self.model.config.hidden_size;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(hidden) {
            return Err(Error::InvalidArgument(
                "嵌入向量的长度必须是 hidden_size 的正整数倍",
            ));
        }
        if embeddings.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument("嵌入向量包含非有限值"));
        }
        self.validate_length(embeddings.len() / hidden)
    }

    fn validate_length(&self, count: usize) -> Result<()> {
        let requested = self
            .position()
            .checked_add(count)
            .ok_or(Error::ContextLength {
                requested: usize::MAX,
                maximum: self.max_context,
            })?;
        if requested > self.max_context {
            return Err(Error::ContextLength {
                requested,
                maximum: self.max_context,
            });
        }
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<()> {
        self.validate_length(tokens.len())?;
        for token in tokens {
            if *token as usize >= self.model.config.vocab_size {
                return Err(Error::TokenOutOfRange(*token));
            }
        }
        Ok(())
    }

    /// 合成对拍用。只统计已从 GPU 成功收回的输出投影分片和 MLP 上投影。
    #[cfg(all(nncoss_gpu, feature = "synthetic"))]
    pub fn hybrid_dispatches(&self) -> (usize, usize) {
        self.hybrid_dispatches
    }

    fn commit_hidden(&mut self, decoding: bool) {
        if !self.compute_logits {
            self.has_logits = false;
            return;
        }
        let config = &self.model.config;
        self.logits.resize(config.vocab_size, 0.0);
        let hidden = self.model.config.hidden_size;
        let head_columns = if decoding && self.sparsity.head > 0.0 {
            self.model.column_head()
        } else {
            None
        };
        let sparse = head_columns.is_some_and(|head| {
            sparse_multiply(
                &mut self.scratch.sparse,
                head,
                &self.scratch.hidden[..hidden],
                self.sparsity.head,
                &mut self.logits,
            )
        });
        if !sparse {
            #[cfg_attr(not(nncoss_gpu), allow(unused_mut))]
            let mut hybrid_done = false;
            #[cfg(nncoss_gpu)]
            if let Some(hybrid) = self.hybrid.as_ref() {
                hybrid_done = hybrid.compute_head(
                    self.model.head(),
                    &self.scratch.hidden[..hidden],
                    &mut self.logits,
                );
            }
            #[cfg(all(nncoss_gpu, feature = "synthetic"))]
            if hybrid_done {
                self.hybrid_dispatches.0 += 1;
            }
            if !hybrid_done {
                linear_into(
                    self.model.head(),
                    &self.scratch.hidden[..hidden],
                    &mut self.logits,
                );
            }
        }
        self.has_logits = true;
    }

    fn forward(&mut self, input: Input<'_>, output: OutputRows) -> Result<()> {
        let every = output == OutputRows::All;
        #[cfg(test)]
        let fail_at_position = self.fail_at_position;
        let Self {
            model,
            cache,
            scratch,
            max_context,
            history,
            sparsity,
            hidden_row,
            #[cfg(nncoss_gpu)]
            hybrid,
            #[cfg(all(nncoss_gpu, feature = "synthetic"))]
            hybrid_dispatches,
            ..
        } = self;
        let config = &model.config;
        let count = input.count(config.hidden_size);
        let sparsity = *sparsity;
        let allow_sparse = (count == 1 || (every && count == 2)) && sparsity.is_enabled();
        let qkv_columns = if allow_sparse && sparsity.attention > 0.0 {
            model.column_qkv()
        } else {
            None
        };
        let mlp_columns = if allow_sparse && sparsity.mlp > 0.0 {
            model.column_gate_up()
        } else {
            None
        };
        let start = cache.len();
        let (hidden, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
        let half = config.head_dim / 2;
        // int8 缓存按行缩放，键里少数离群维度会吃掉其余维度的精度。对 Q、K、V 做同一个
        // 正交 Hadamard 旋转把离群值摊开：Q·K 不变，注意力输出再旋转回来即可。
        let rotate = cache.precision() == KvPrecision::I8 && config.head_dim.is_power_of_two();
        let shape = AttentionShape {
            head_count: config.head_count,
            kv_head_count: config.kv_head_count,
            head_dim: config.head_dim,
        };
        scratch.reserve(model, count);
        scratch.rope.clear();
        let mut table = Vec::with_capacity(half);
        for offset in 0..count {
            rope_table(&scratch.rope_frequencies, start + offset, &mut table);
            scratch.rope.extend_from_slice(&table);
        }
        match input {
            Input::Tokens(tokens) => {
                for (token, state) in tokens.iter().zip(scratch.state.chunks_exact_mut(hidden)) {
                    model.token_embedding.row_into(*token as usize, state);
                }
            }
            Input::Embeddings(values) => scratch.state[..count * hidden].copy_from_slice(values),
        }
        for (layer_index, layer) in model.layers.iter().enumerate() {
            // 最后一层仍需写入全部位置的 K/V。之后每一行只影响自己的输出，
            // 普通 prefill 仅消费末行；推测解码验证则需要保留两行。
            let last_layer = layer_index + 1 == model.layers.len();
            let cache_only = last_layer && output == OutputRows::CacheOnly;
            let first_output = if !every && last_layer { count - 1 } else { 0 };
            let first_query = if cache_only { count } else { first_output };
            let state_range = first_output * hidden..count * hidden;
            // 输出投影全为零的子层对残差没有贡献，跳过它与结果逐位相同（见 LayerWeights::refresh_skips）。
            if !layer.attn_skipped {
                normalize(
                    &scratch.state,
                    &layer.attn_norm,
                    config.norm_eps,
                    &mut scratch.normalized,
                    hidden,
                );
                let sparse = qkv_columns.is_some_and(|layers| {
                    let matrix = &layers[layer_index];
                    scratch.fused.resize(matrix.rows(), 0.0);
                    if count == 1 {
                        sparse_multiply(
                            &mut scratch.sparse,
                            matrix,
                            &scratch.normalized[..hidden],
                            sparsity.attention,
                            &mut scratch.fused,
                        )
                    } else {
                        scratch.fused_second.resize(matrix.rows(), 0.0);
                        sparse_multiply_pair(
                            &mut scratch.sparse,
                            &mut scratch.sparse_second,
                            matrix,
                            &scratch.normalized[..hidden],
                            &scratch.normalized[hidden..2 * hidden],
                            sparsity.attention,
                            &mut scratch.fused,
                            &mut scratch.fused_second,
                        )
                    }
                });
                if sparse {
                    split_rows(
                        &scratch.fused,
                        &mut [
                            (&mut scratch.query[..q_dim], layer.q_bias.as_deref()),
                            (&mut scratch.key[..kv_dim], layer.k_bias.as_deref()),
                            (&mut scratch.value[..kv_dim], layer.v_bias.as_deref()),
                        ],
                    );
                    if count == 2 {
                        split_rows(
                            &scratch.fused_second,
                            &mut [
                                (
                                    &mut scratch.query[q_dim..2 * q_dim],
                                    layer.q_bias.as_deref(),
                                ),
                                (
                                    &mut scratch.key[kv_dim..2 * kv_dim],
                                    layer.k_bias.as_deref(),
                                ),
                                (
                                    &mut scratch.value[kv_dim..2 * kv_dim],
                                    layer.v_bias.as_deref(),
                                ),
                            ],
                        );
                    }
                } else {
                    let mut projections = [
                        Linear {
                            weight: &layer.q_proj,
                            bias: layer.q_bias.as_deref(),
                            output: &mut scratch.query[first_query * q_dim..count * q_dim],
                        },
                        Linear {
                            weight: &layer.k_proj,
                            bias: layer.k_bias.as_deref(),
                            output: &mut scratch.key[..count * kv_dim],
                        },
                        Linear {
                            weight: &layer.v_proj,
                            bias: layer.v_bias.as_deref(),
                            output: &mut scratch.value[..count * kv_dim],
                        },
                    ];
                    let inputs = &scratch.normalized[..count * hidden];
                    let acts = &mut scratch.activations[..count];
                    if first_query == 0 {
                        linear_many(inputs, acts, &mut projections);
                    } else {
                        // KV 覆盖整批。末层只投影最后一行 Q，纯缓存块不投影 Q。
                        let (query, kv) = projections.split_at_mut(1);
                        linear_many(inputs, acts, kv);
                        if first_query < count {
                            linear_many(
                                &inputs[first_query * hidden..],
                                &mut acts[first_query..],
                                query,
                            );
                        }
                    }
                }
                // 每个 token 的 Q/K 归一化、RoPE 与旋转互不相干，prefill 时分给线程池；
                // 写入 KV 缓存要独占缓存，随后按顺序进行。
                let (query_rows, key_rows, value_rows) = (
                    SharedPtr(scratch.query.as_mut_ptr()),
                    SharedPtr(scratch.key.as_mut_ptr()),
                    SharedPtr(scratch.value.as_mut_ptr()),
                );
                let rope = &scratch.rope;
                parallel_units(count, q_dim + 2 * kv_dim, &|range| {
                    for offset in range {
                        let (query, key, value) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(
                                    query_rows.get().add(offset * q_dim),
                                    q_dim,
                                ),
                                std::slice::from_raw_parts_mut(
                                    key_rows.get().add(offset * kv_dim),
                                    kv_dim,
                                ),
                                std::slice::from_raw_parts_mut(
                                    value_rows.get().add(offset * kv_dim),
                                    kv_dim,
                                ),
                            )
                        };
                        if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
                            if offset >= first_query {
                                rms_norm_heads(
                                    query,
                                    config.head_count,
                                    config.head_dim,
                                    q_norm,
                                    config.norm_eps,
                                );
                            }
                            rms_norm_heads(
                                key,
                                config.kv_head_count,
                                config.head_dim,
                                k_norm,
                                config.norm_eps,
                            );
                        }
                        let table = &rope[offset * half..(offset + 1) * half];
                        if offset >= first_query {
                            apply_rope_table(
                                query,
                                config.head_count,
                                config.head_dim,
                                table,
                                config.rope_mode,
                            );
                            if rotate {
                                hadamard_heads(query, config.head_dim);
                            }
                        }
                        apply_rope_table(
                            key,
                            config.kv_head_count,
                            config.head_dim,
                            table,
                            config.rope_mode,
                        );
                        if rotate {
                            hadamard_heads(key, config.head_dim);
                            hadamard_heads(value, config.head_dim);
                        }
                    }
                });
                cache.write(
                    layer_index,
                    start,
                    &scratch.key[..count * kv_dim],
                    &scratch.value[..count * kv_dim],
                    *max_context,
                )?;
                #[cfg(test)]
                if layer_index + 1 == model.layers.len()
                    && fail_at_position
                        .is_some_and(|position| (start..start + count).contains(&position))
                {
                    return Err(Error::Allocation);
                }
                if cache_only {
                    break;
                }
                let queries = &scratch.query[first_output * q_dim..count * q_dim];
                let start = start + first_output;
                let count = count - first_output;
                let attended = &mut scratch.attended[..count * q_dim];
                match cache.layer(layer_index) {
                    KvLayer::F32(view) => {
                        attention(queries, view, shape, start, &mut scratch.scores, attended)
                    }
                    KvLayer::F16(view) => {
                        attention(queries, view, shape, start, &mut scratch.scores, attended)
                    }
                    KvLayer::I8(view) => {
                        attention(queries, view, shape, start, &mut scratch.scores, attended)
                    }
                }
                if rotate {
                    hadamard_heads(attended, config.head_dim);
                }
                linear_many(
                    &scratch.attended[..count * q_dim],
                    &mut scratch.activations[..count],
                    &mut [Linear {
                        weight: &layer.o_proj,
                        bias: None,
                        output: &mut scratch.projected[..count * hidden],
                    }],
                );
                rows_in_parallel(
                    &mut scratch.state[state_range.clone()],
                    &scratch.projected[..count * hidden],
                    hidden,
                    add_assign,
                );
            }
            if !layer.mlp_skipped && !cache_only {
                let count = count - first_output;
                normalize(
                    &scratch.state[state_range.clone()],
                    &layer.ffn_norm,
                    config.norm_eps,
                    &mut scratch.normalized,
                    hidden,
                );
                let intermediate = config.intermediate_size;
                let inner = count * intermediate;
                let sparse = mlp_columns.is_some_and(|layers| {
                    let matrix = &layers[layer_index];
                    scratch.fused.resize(matrix.rows(), 0.0);
                    if count == 1 {
                        sparse_multiply(
                            &mut scratch.sparse,
                            matrix,
                            &scratch.normalized[..hidden],
                            sparsity.mlp,
                            &mut scratch.fused,
                        )
                    } else {
                        scratch.fused_second.resize(matrix.rows(), 0.0);
                        sparse_multiply_pair(
                            &mut scratch.sparse,
                            &mut scratch.sparse_second,
                            matrix,
                            &scratch.normalized[..hidden],
                            &scratch.normalized[hidden..2 * hidden],
                            sparsity.mlp,
                            &mut scratch.fused,
                            &mut scratch.fused_second,
                        )
                    }
                });
                if sparse {
                    split_rows(
                        &scratch.fused,
                        &mut [
                            (&mut scratch.gate[..intermediate], None),
                            (&mut scratch.up[..intermediate], None),
                        ],
                    );
                    if count == 2 {
                        split_rows(
                            &scratch.fused_second,
                            &mut [
                                (&mut scratch.gate[intermediate..2 * intermediate], None),
                                (&mut scratch.up[intermediate..2 * intermediate], None),
                            ],
                        );
                    }
                } else {
                    #[cfg_attr(not(nncoss_gpu), allow(unused_mut))]
                    let mut hybrid_mlp_done = false;
                    #[cfg(nncoss_gpu)]
                    if count == 1
                        && let Some(hybrid_ctx) = hybrid.as_ref()
                        && let Some(Some(up_runner)) = hybrid_ctx.up_runners.get(layer_index)
                        && let Ok(pending_up) =
                            up_runner.launch_async(&scratch.normalized[..hidden])
                    {
                        linear_many(
                            &scratch.normalized[..hidden],
                            &mut scratch.activations[..1],
                            &mut [Linear {
                                weight: &layer.gate_proj,
                                bias: None,
                                output: &mut scratch.gate[..inner],
                            }],
                        );
                        if pending_up.collect(&mut scratch.up[..inner]).is_ok() {
                            hybrid_mlp_done = true;
                            #[cfg(feature = "synthetic")]
                            {
                                hybrid_dispatches.1 += 1;
                            }
                        }
                    }
                    if !hybrid_mlp_done {
                        linear_many(
                            &scratch.normalized[..count * hidden],
                            &mut scratch.activations[..count],
                            &mut [
                                Linear {
                                    weight: &layer.gate_proj,
                                    bias: None,
                                    output: &mut scratch.gate[..inner],
                                },
                                Linear {
                                    weight: &layer.up_proj,
                                    bias: None,
                                    output: &mut scratch.up[..inner],
                                },
                            ],
                        );
                    }
                }
                rows_in_parallel(
                    &mut scratch.gate[..inner],
                    &scratch.up[..inner],
                    config.intermediate_size,
                    swiglu,
                );
                linear_many(
                    &scratch.gate[..inner],
                    &mut scratch.activations[..count],
                    &mut [Linear {
                        weight: &layer.down_proj,
                        bias: None,
                        output: &mut scratch.projected[..count * hidden],
                    }],
                );
                rows_in_parallel(
                    &mut scratch.state[state_range],
                    &scratch.projected[..count * hidden],
                    hidden,
                    add_assign,
                );
            }
        }
        cache.finish_tokens(count);
        match input {
            Input::Tokens(tokens) => history.extend_from_slice(tokens),
            Input::Embeddings(_) => history.resize(history.len() + count, EMBEDDING_POSITION),
        }
        if output == OutputRows::CacheOnly {
            return Ok(());
        }
        let first = if every { 0 } else { count - 1 };
        scratch.hidden.resize((count - first).max(1) * hidden, 0.0);
        normalize(
            &scratch.state[first * hidden..count * hidden],
            &model.final_norm,
            config.norm_eps,
            &mut scratch.hidden,
            hidden,
        );
        *hidden_row = Some(count - 1 - first);
        Ok(())
    }
}

/// 单个 token 只读保留列的乘法；这一部分不稀疏化或输入含非有限值时返回 false，调用方改走稠密路径。
fn sparse_multiply(
    sparse: &mut SparseInput,
    matrix: &ColumnMatrix,
    input: &[f32],
    drop: f32,
    output: &mut [f32],
) -> bool {
    if drop <= 0.0 || !sparse.select(input, kept_channels(input.len(), drop)) {
        return false;
    }
    matrix.multiply(sparse, output);
    true
}

/// 两 token 联合稀疏乘法（推测解码校验）；任一输入含非有限值时返回 false，调用方改走稠密路径。
#[allow(clippy::too_many_arguments)]
fn sparse_multiply_pair(
    first: &mut SparseInput,
    second: &mut SparseInput,
    matrix: &ColumnMatrix,
    in0: &[f32],
    in1: &[f32],
    drop: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) -> bool {
    let keep = kept_channels(in0.len(), drop);
    if drop <= 0.0 || !first.select(in0, keep) || !second.select(in1, keep) {
        return false;
    }
    matrix.multiply_pair(first, second, out0, out1);
    true
}

/// 把按行拼接的结果依次拆回各个输出，并加上偏置。
fn split_rows(fused: &[f32], outputs: &mut [(&mut [f32], Option<&[f32]>)]) {
    let mut start = 0;
    for (output, bias) in outputs.iter_mut() {
        let part = &fused[start..start + output.len()];
        match bias {
            Some(bias) => {
                for ((target, value), bias) in output.iter_mut().zip(part).zip(bias.iter()) {
                    *target = value + bias;
                }
            }
            None => output.copy_from_slice(part),
        }
        start += output.len();
    }
}

fn draft_token(history: &[u32], last: u32) -> Option<u32> {
    let length = history.len() + 1;
    let at = |index: usize| history.get(index).copied().unwrap_or(last);
    for size in (DRAFT_MIN_NGRAM..=DRAFT_NGRAM).rev() {
        if length <= size {
            continue;
        }
        let suffix = length - size;
        'search: for start in (0..suffix).rev() {
            for offset in 0..size {
                if at(start + offset) != at(suffix + offset) {
                    continue 'search;
                }
            }
            return Some(at(start + size));
        }
    }
    None
}

fn normalize(input: &[f32], weight: &[f32], epsilon: f32, output: &mut [f32], width: usize) {
    let rows = (input.len() / width).min(output.len() / width);
    let shared = SharedPtr(output.as_mut_ptr());
    parallel_units(rows, width, &|range| {
        for row in range {
            let output =
                unsafe { std::slice::from_raw_parts_mut(shared.get().add(row * width), width) };
            rms_norm_into(
                &input[row * width..(row + 1) * width],
                weight,
                epsilon,
                output,
            );
        }
    });
}

/// 对每个 token 的一行（宽 `width`）执行 `op(target 行, source 行)`，prefill 时分给线程池。
fn rows_in_parallel(target: &mut [f32], source: &[f32], width: usize, op: fn(&mut [f32], &[f32])) {
    debug_assert_eq!(target.len(), source.len());
    let rows = target.len() / width;
    let shared = SharedPtr(target.as_mut_ptr());
    parallel_units(rows, width, &|range| {
        let (start, length) = (range.start * width, range.len() * width);
        let target = unsafe { std::slice::from_raw_parts_mut(shared.get().add(start), length) };
        op(target, &source[start..start + length]);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RopeMode;
    use crate::ops::{apply_rope, rms_norm, silu, softmax};
    use crate::q4::linear;
    use crate::test_utils::{TinySpec, tiny_model};

    #[cfg(nncoss_gpu)]
    #[test]
    fn hybrid_head_runs_both_slices_without_fallback() {
        let gpu = match nncoss_gpu::Gpu::new(nncoss_gpu::Preference::Discrete) {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                    "要求 GPU：{error}"
                );
                return;
            }
        };
        assert!(gpu.bit_exact() || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
        // 小模型默认不分片。显式分给 GPU 128 行，剩下 67 行交给 CPU。
        let spec = TinySpec {
            vocab: 195,
            hidden: 128,
            intermediate: 128,
            head_dim: 32,
            ..TinySpec::WIDE
        };
        let input: Vec<_> = (0..spec.hidden)
            .map(|i| ((i * 23 + 7) % 53) as f32 / 16.0 - 1.5)
            .collect();
        for model in [
            spec.quantized_model(),
            spec.int8_model_with(32, true),
            spec.int8_model_with(64, true),
        ] {
            let hybrid = HybridDense::with_split(&gpu, &model, 0.75, false);
            assert_eq!(hybrid.head_split, 128);
            let expected = linear(model.head(), spec.vocab, spec.hidden, &input, None);
            let mut actual = vec![f32::NAN; spec.vocab];
            // compute_head 返回 false 时会话会整行回退 CPU，单看 logits 无法发现。
            assert!(hybrid.compute_head(model.head(), &input, &mut actual));
            if gpu.bit_exact() {
                for (row, (cpu, value)) in expected.iter().zip(&actual).enumerate() {
                    assert_eq!(cpu.to_bits(), value.to_bits(), "LM Head 第 {row} 行");
                }
            } else {
                assert_close(&actual, &expected);
            }
        }
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 2e-4, "{actual} != {expected}");
        }
    }

    #[test]
    fn embedding_inputs_match_token_inputs_bit_for_bit() {
        for model in [TinySpec::BASE.model(), TinySpec::WIDE.quantized_model()] {
            let model = Arc::new(model);
            let hidden = model.config.hidden_size;
            let tokens = [1, 2, 3, 0, 4];
            let rows: Vec<f32> = tokens
                .iter()
                .flat_map(|token| {
                    let mut row = vec![0.0; hidden];
                    model.embedding_into(*token, &mut row).unwrap();
                    row
                })
                .collect();
            let mut by_token = Session::new(model.clone(), 0).unwrap();
            by_token.prefill(&tokens[..3]).unwrap();
            by_token.decode(tokens[3]).unwrap();
            by_token.decode(tokens[4]).unwrap();
            let mut by_embedding = Session::new(model.clone(), 0).unwrap();
            by_embedding
                .prefill_embeddings(&rows[..3 * hidden])
                .unwrap();
            by_embedding
                .decode_embedding(&rows[3 * hidden..4 * hidden])
                .unwrap();
            // 嵌入输入之后仍可接 token 输入。
            by_embedding.decode(tokens[4]).unwrap();
            assert_eq!(
                by_token.last_logits().unwrap(),
                by_embedding.last_logits().unwrap()
            );
            assert_eq!(
                by_token.hidden_state().unwrap(),
                by_embedding.hidden_state().unwrap()
            );
            assert_eq!(by_embedding.position(), tokens.len());
        }
    }

    #[test]
    fn hidden_state_times_head_gives_logits_and_logits_can_be_skipped() {
        let model = Arc::new(tiny_model());
        let config = model.config.clone();
        let mut session = Session::new(model.clone(), 0).unwrap();
        assert_eq!(session.hidden_state().unwrap_err(), Error::NoLogits);
        session.prefill(&[1, 2, 3]).unwrap();
        let logits = linear(
            model.head(),
            config.vocab_size,
            config.hidden_size,
            session.hidden_state().unwrap(),
            None,
        );
        assert_eq!(session.last_logits().unwrap(), &logits[..]);
        let mut silent = Session::new(model, 0).unwrap();
        silent.set_compute_logits(false);
        silent.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(silent.last_logits().unwrap_err(), Error::NoLogits);
        assert_eq!(
            silent.hidden_state().unwrap(),
            session.hidden_state().unwrap()
        );
        silent.reset();
        assert_eq!(silent.hidden_state().unwrap_err(), Error::NoLogits);
    }

    #[test]
    fn embedding_inputs_are_validated() {
        let model = Arc::new(tiny_model());
        let hidden = model.config.hidden_size;
        let mut session = Session::new(model, 3).unwrap();
        assert!(session.prefill_embeddings(&[]).is_err());
        assert!(session.prefill_embeddings(&vec![0.5; hidden + 1]).is_err());
        assert!(session.decode_embedding(&vec![0.5; 2 * hidden]).is_err());
        let mut bad = vec![0.5; hidden];
        bad[1] = f32::NAN;
        assert!(session.decode_embedding(&bad).is_err());
        assert!(matches!(
            session.prefill_embeddings(&vec![0.5; 4 * hidden]),
            Err(Error::ContextLength { .. })
        ));
        assert_eq!(session.position(), 0);
    }

    #[test]
    fn cached_decode_matches_uncached_reference() {
        let model = Arc::new(tiny_model());
        let tokens = [1, 2, 3, 0];
        let expected = reference_logits(&model, &tokens);
        let mut prefill = Session::new(model.clone(), 0).unwrap();
        prefill.prefill(&tokens).unwrap();
        assert_close(prefill.last_logits().unwrap(), &expected);
        let mut incremental = Session::new(model, 0).unwrap();
        incremental.prefill(&tokens[..2]).unwrap();
        incremental.decode(tokens[2]).unwrap();
        incremental.decode(tokens[3]).unwrap();
        assert_close(incremental.last_logits().unwrap(), &expected);
        assert_eq!(incremental.position(), tokens.len());
    }

    #[test]
    fn zeroed_sublayers_are_skipped_bit_for_bit() {
        use crate::model::LayerWeights;
        use crate::q4::encode;
        use crate::q4::{Q4Matrix, Weight};

        fn zero(weight: &mut Weight, rows: usize, columns: usize) {
            *weight = match weight {
                Weight::F32(values) => Weight::F32(vec![0.0; values.len()]),
                Weight::Q4(_) => Weight::Q4(
                    Q4Matrix::new(
                        rows,
                        columns,
                        encode(&vec![0.0; rows * columns], rows, columns),
                    )
                    .unwrap(),
                ),
                Weight::Q8(matrix) => {
                    let block = matrix.block();
                    let zeros = vec![0.0; rows * columns];
                    let bytes = crate::q8::encode(&zeros, rows, columns, block);
                    Weight::Q8(crate::q8::Q8Matrix::new(rows, columns, block, bytes).unwrap())
                }
                Weight::BF16(values) => Weight::BF16(vec![crate::math::Bf16(0); values.len()]),
                Weight::Gguf(matrix) => Weight::F32(vec![0.0; matrix.rows * matrix.columns]),
            };
        }
        let tokens = [1, 2, 3, 0, 4, 2];
        for quantized in [false, true] {
            let build = |skip: bool| {
                let mut model = if quantized {
                    TinySpec::WIDE.quantized_model()
                } else {
                    TinySpec::WIDE.model()
                };
                let config = model.config.clone();
                let (hidden, inner) = (config.hidden_size, config.intermediate_size);
                zero(&mut model.layers[0].o_proj, hidden, config.q_dim());
                zero(&mut model.layers[1].down_proj, hidden, inner);
                if skip {
                    model
                        .layers
                        .iter_mut()
                        .for_each(LayerWeights::refresh_skips);
                }
                Arc::new(model)
            };
            let skipped = build(true);
            assert!(skipped.layers[0].attn_skipped && !skipped.layers[0].mlp_skipped);
            assert!(skipped.layers[1].mlp_skipped && !skipped.layers[1].attn_skipped);
            let computed = build(false);
            assert!(!computed.layers[0].attn_skipped && !computed.layers[1].mlp_skipped);
            let run = |model: Arc<Model>| {
                let mut session = Session::new(model, 0).unwrap();
                session.prefill(&tokens[..3]).unwrap();
                for token in &tokens[3..] {
                    session.decode(*token).unwrap();
                }
                session.last_logits().unwrap().to_vec()
            };
            let (fast, full) = (run(skipped), run(computed));
            assert_eq!(
                fast.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                full.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                "quantized={quantized}"
            );
        }
    }

    #[test]
    fn int8_kv_cache_tracks_full_precision_logits() {
        let model = Arc::new(tiny_model());
        let tokens = [1, 2, 3, 0, 4, 2, 1];
        let expected = reference_logits(&model, &tokens);
        let mut session = Session::new(model, 0).unwrap();
        session.set_kv_precision(KvPrecision::I8);
        assert_eq!(session.kv_precision(), KvPrecision::I8);
        session.prefill(&tokens[..3]).unwrap();
        for token in &tokens[3..] {
            session.decode(*token).unwrap();
        }
        let actual = session.last_logits().unwrap();
        let spread = expected
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() < 0.02 * spread,
                "{actual} != {expected}"
            );
        }
        assert_ne!(
            actual,
            expected.as_slice(),
            "int8 缓存应当有量化误差，否则没有生效"
        );
        session.set_kv_precision(KvPrecision::F16);
        assert_eq!(session.position(), 0);
    }

    #[test]
    fn reset_restarts_positions_and_logits() {
        let model = Arc::new(tiny_model());
        let mut session = Session::new(model, 0).unwrap();
        session.prefill(&[1, 2]).unwrap();
        let expected = session.last_logits().unwrap().to_vec();
        session.reset();
        assert_eq!(session.position(), 0);
        assert!(session.last_logits().is_err());
        session.prefill(&[1, 2]).unwrap();
        assert_close(session.last_logits().unwrap(), &expected);
    }

    #[test]
    fn validates_context_and_tokens_before_mutating_state() {
        let model = Arc::new(tiny_model());
        let mut session = Session::new(model, 2).unwrap();
        assert!(session.prefill(&[1, 99]).is_err());
        assert_eq!(session.position(), 0);
        session.prefill(&[1, 2]).unwrap();
        assert!(session.decode(3).is_err());
        assert_eq!(session.position(), 2);
    }

    #[test]
    fn generation_stops_before_eos() {
        let model = Arc::new(tiny_model());
        let mut probe = Session::new(model.clone(), 0).unwrap();
        probe.prefill(&[1]).unwrap();
        let first = probe.sample_next().unwrap();
        let mut session = Session::new(model, 0).unwrap();
        let generated = session.generate(&[1], 4, &[first]).unwrap();
        assert!(generated.is_empty());
        assert_eq!(session.position(), 1);
    }

    #[test]
    fn generation_commits_last_token_before_continuation() {
        let model = Arc::new(tiny_model());
        let mut session = Session::new(model.clone(), 0).unwrap();
        let generated = session.generate(&[1], 2, &[]).unwrap();
        assert_eq!(generated.len(), 2);
        assert_eq!(session.position(), 3);
        let expected = reference_logits(&model, &[1, generated[0], generated[1]]);
        assert_close(session.last_logits().unwrap(), &expected);
        session.prefill(&[2]).unwrap();
        let expected = reference_logits(&model, &[1, generated[0], generated[1], 2]);
        assert_close(session.last_logits().unwrap(), &expected);
    }

    #[test]
    fn every_wide_variant_matches_uncached_reference() {
        let tokens = [3, 7, 1, 10, 0, 5];
        for spec in TinySpec::wide_variants() {
            let model = Arc::new(spec.model());
            let expected = reference_logits(&model, &tokens);
            let mut prefill = Session::new(model.clone(), 0).unwrap();
            prefill.prefill(&tokens).unwrap();
            assert_close(prefill.last_logits().unwrap(), &expected);
            let mut incremental = Session::new(model, 0).unwrap();
            incremental.prefill(&tokens[..2]).unwrap();
            for token in &tokens[2..] {
                incremental.decode(*token).unwrap();
            }
            assert_close(incremental.last_logits().unwrap(), &expected);
        }
    }

    const LONG: TinySpec = TinySpec {
        vocab: 23,
        hidden: 64,
        intermediate: 96,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        max_context: 80,
        ..TinySpec::WIDE
    };

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn batched_prefill_matches_token_by_token_decode_bit_for_bit() {
        let tokens: Vec<u32> = (0..70).map(|index| (index * 7 + 3) % 23).collect();
        for model in [
            LONG.model(),
            LONG.quantized_model(),
            LONG.int8_model(),
            LONG.int8_model_with(32, true),
        ] {
            let model = Arc::new(model);
            let mut batched = Session::new(model.clone(), 0).unwrap();
            batched.prefill(&tokens).unwrap();
            let mut stepped = Session::new(model.clone(), 0).unwrap();
            stepped.prefill(&tokens[..1]).unwrap();
            for token in &tokens[1..] {
                stepped.decode(*token).unwrap();
            }
            assert_eq!(batched.position(), tokens.len());
            assert_eq!(
                bits(batched.last_logits().unwrap()),
                bits(stepped.last_logits().unwrap())
            );
            let mut split = Session::new(model, 0).unwrap();
            split.prefill(&tokens[..5]).unwrap();
            split.prefill(&tokens[5..]).unwrap();
            assert_eq!(
                bits(split.last_logits().unwrap()),
                bits(stepped.last_logits().unwrap())
            );
        }
    }

    #[test]
    fn last_layer_prefill_keeps_every_cached_key_and_value() {
        // 跨过 256 行大块，跨批量 prefill、嵌入 prefill 和后续 decode 检查逐位一致。
        let spec = TinySpec {
            max_context: 320,
            ..LONG
        };
        let tokens: Vec<u32> = (0..277).map(|idx| (idx * 7 + 2) % 23).collect();
        let model = Arc::new(spec.int8_model_with(32, true));
        let mut batched = Session::new(model.clone(), 0).unwrap();
        let mut stepped = Session::new(model.clone(), 0).unwrap();
        batched.prefill(&tokens[..260]).unwrap();
        let mut embeddings = vec![0.0; 17 * spec.hidden];
        for (&token, row) in tokens[260..]
            .iter()
            .zip(embeddings.chunks_exact_mut(spec.hidden))
        {
            model.token_embedding.row_into(token as usize, row);
        }
        batched.prefill_embeddings(&embeddings).unwrap();
        for &token in &tokens {
            stepped.decode(token).unwrap();
        }
        for next in [6, 2, 11] {
            assert_eq!(
                bits(batched.hidden_state().unwrap()),
                bits(stepped.hidden_state().unwrap())
            );
            assert_eq!(
                bits(batched.last_logits().unwrap()),
                bits(stepped.last_logits().unwrap())
            );
            stepped.decode(next).unwrap();
            batched.decode(next).unwrap();
        }
    }

    #[test]
    fn parallel_prefill_matches_serial_prefill_bit_for_bit() {
        let tokens: Vec<u32> = (0..24).map(|index| (index * 5 + 2) % 23).collect();
        for model in [
            LONG.model(),
            LONG.quantized_model(),
            LONG.int8_model(),
            LONG.int8_model_with(32, true),
        ] {
            let model = Arc::new(model);
            let run = |serial: bool| {
                crate::pool::set_force_serial(serial);
                let mut session = Session::new(model.clone(), 0).unwrap();
                session.prefill(&tokens).unwrap();
                session.decode(tokens[0]).unwrap();
                crate::pool::set_force_serial(false);
                session
                    .last_logits()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(run(true), run(false));
        }
    }

    #[test]
    fn bf16_embeddings_match_their_f32_values_bit_for_bit() {
        use crate::math::Bf16;
        use crate::q4::Weight;
        fn round(weight: &mut Weight, as_bf16: bool) {
            let values: Vec<Bf16> = std::mem::take(weight)
                .into_f32()
                .into_iter()
                .map(Bf16::from_f32)
                .collect();
            *weight = if as_bf16 {
                Weight::BF16(values)
            } else {
                Weight::F32(values.into_iter().map(Bf16::to_f32).collect())
            };
        }
        let tokens: Vec<u32> = (0..40).map(|index| (index * 7 + 3) % 23).collect();
        for (spec, int8) in [
            (LONG, false),
            (LONG, true),
            (TinySpec { tied: true, ..LONG }, true),
        ] {
            let build = |as_bf16: bool| {
                let mut model = if int8 {
                    spec.int8_model()
                } else {
                    spec.model()
                };
                model.config.bf16_embeddings = as_bf16;
                round(&mut model.token_embedding, as_bf16);
                if let Some(head) = &mut model.lm_head {
                    round(head, as_bf16);
                }
                model
            };
            let run = |model: Model| {
                let mut session = Session::new(Arc::new(model), 0).unwrap();
                session.prefill(&tokens[..10]).unwrap();
                let mut logits = vec![session.last_logits().unwrap().to_vec()];
                for token in &tokens[10..] {
                    session.decode(*token).unwrap();
                    logits.push(session.last_logits().unwrap().to_vec());
                }
                logits
                    .into_iter()
                    .flatten()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(run(build(true)), run(build(false)), "int8 = {int8}");
        }
    }

    #[test]
    fn int8_model_tracks_its_dequantized_weights() {
        for (block, embeddings) in [(64, false), (32, true), (32, false), (64, true)] {
            int8_variant_tracks_its_dequantized_weights(block, embeddings);
        }
    }

    fn int8_variant_tracks_its_dequantized_weights(block: usize, embeddings: bool) {
        let tokens: Vec<u32> = (0..40).map(|index| (index * 5 + 1) % 23).collect();
        let int8 = LONG.int8_model_with(block, embeddings);
        let mut dequantized = LONG.int8_model_with(block, embeddings);
        dequantized.config.int8 = false;
        dequantized.config.int8_block = 0;
        dequantized.config.int8_embeddings = false;
        dequantized.token_embedding =
            crate::q4::Weight::F32(std::mem::take(&mut dequantized.token_embedding).into_f32());
        if let Some(head) = &mut dequantized.lm_head {
            *head = crate::q4::Weight::F32(std::mem::take(head).into_f32());
        }
        for layer in &mut dequantized.layers {
            for weight in [
                &mut layer.q_proj,
                &mut layer.k_proj,
                &mut layer.v_proj,
                &mut layer.o_proj,
                &mut layer.gate_proj,
                &mut layer.up_proj,
                &mut layer.down_proj,
            ] {
                *weight = crate::q4::Weight::F32(std::mem::take(weight).into_f32());
            }
        }
        let run = |model: Model| {
            let mut session = Session::new(Arc::new(model), 0).unwrap();
            session.prefill(&tokens[..10]).unwrap();
            let mut logits = Vec::new();
            for token in &tokens[10..] {
                session.decode(*token).unwrap();
                logits.push(session.last_logits().unwrap().to_vec());
            }
            logits
        };
        let (int8, reference) = (run(int8), run(dequantized));
        for (step, (int8, reference)) in int8.iter().zip(&reference).enumerate() {
            let peak = reference
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            for (actual, expected) in int8.iter().zip(reference) {
                // 差别只来自激活的 INT8 量化（每块相对误差约 1/254）。
                assert!(
                    (actual - expected).abs() <= 0.03 * peak.max(1.0),
                    "block={block} embeddings={embeddings} step {step}: {actual} != {expected}"
                );
            }
        }
    }

    fn repetitive_prompt() -> Vec<u32> {
        let phrase = [3, 7, 11, 2, 19, 5];
        phrase.iter().cycle().take(30).copied().collect()
    }

    #[test]
    fn speculative_greedy_generation_matches_plain_generation_exactly() {
        for model in [LONG.model(), LONG.quantized_model()] {
            let model = Arc::new(model);
            let prompt = repetitive_prompt();
            let mut plain = Session::new(model.clone(), 0).unwrap();
            plain.set_speculation(false);
            let expected = plain.generate(&prompt, 40, &[]).unwrap();
            let mut fast = Session::new(model, 0).unwrap();
            let actual = fast.generate(&prompt, 40, &[]).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(fast.position(), plain.position());
            assert_eq!(
                bits(fast.last_logits().unwrap()),
                bits(plain.last_logits().unwrap())
            );
            let (drafted, accepted) = fast.speculation_counts();
            assert!(drafted > 0 && accepted > 0, "{drafted} {accepted}");
            assert_eq!(plain.speculation_counts(), (0, 0));
            let more = fast.generate(&[2], 5, &[]).unwrap();
            assert_eq!(more, plain.generate(&[2], 5, &[]).unwrap());
        }
    }

    #[test]
    fn speculative_sampling_leaves_a_consistent_session() {
        let model = Arc::new(LONG.quantized_model());
        let prompt = repetitive_prompt();
        for seed in 0..4 {
            let mut session = Session::new(model.clone(), 0).unwrap();
            session
                .set_sampler(
                    SamplingConfig {
                        temperature: 0.9,
                        top_k: 8,
                        top_p: 0.95,
                    },
                    seed,
                )
                .unwrap();
            let generated = session.generate(&prompt, 30, &[]).unwrap();
            assert_eq!(generated.len(), 30);
            assert_eq!(session.position(), prompt.len() + 30);
            let mut replay = Session::new(model.clone(), 0).unwrap();
            replay.prefill(&prompt).unwrap();
            replay.prefill(&generated).unwrap();
            assert_eq!(
                bits(session.last_logits().unwrap()),
                bits(replay.last_logits().unwrap())
            );
            assert_eq!(session.history, replay.history);
        }
    }

    #[test]
    fn streamed_generation_reports_each_token_and_stops_consistently() {
        let model = Arc::new(LONG.model());
        let prompt = repetitive_prompt();
        let mut plain = Session::new(model.clone(), 0).unwrap();
        let reference = plain.generate(&prompt, 20, &[]).unwrap();
        let mut seen = Vec::new();
        let mut streamed = Session::new(model.clone(), 0).unwrap();
        let generated = streamed
            .generate_with(&prompt, 20, &[], |token| {
                seen.push(token);
                true
            })
            .unwrap();
        assert_eq!(generated, reference);
        assert_eq!(seen, reference);
        // 推测解码打开时，在每个位置停下都只留下已报告的 token，会话可以接着用。
        for stop in 1..20 {
            let mut session = Session::new(model.clone(), 0).unwrap();
            let mut count = 0;
            let generated = session
                .generate_with(&prompt, 20, &[], |_| {
                    count += 1;
                    count < stop
                })
                .unwrap();
            assert_eq!(generated, reference[..stop]);
            assert_eq!(session.position(), prompt.len() + stop);
            let mut replay = Session::new(model.clone(), 0).unwrap();
            replay.prefill(&prompt).unwrap();
            replay.prefill(&generated).unwrap();
            assert_eq!(
                bits(session.last_logits().unwrap()),
                bits(replay.last_logits().unwrap())
            );
        }
    }

    #[test]
    fn speculative_generation_handles_limits_and_eos() {
        let model = Arc::new(LONG.model());
        let prompt = repetitive_prompt();
        let mut session = Session::new(model.clone(), 0).unwrap();
        assert!(session.generate(&prompt, 0, &[]).unwrap().is_empty());
        assert_eq!(session.position(), prompt.len());
        let mut plain = Session::new(model.clone(), 0).unwrap();
        plain.set_speculation(false);
        let reference = plain.generate(&prompt, 12, &[]).unwrap();
        for limit in 1..12 {
            let mut session = Session::new(model.clone(), 0).unwrap();
            let generated = session.generate(&prompt, limit, &[]).unwrap();
            assert_eq!(generated, reference[..limit]);
            assert_eq!(session.position(), prompt.len() + limit);
        }
        for stop in 1..8 {
            let eos = reference[stop];
            if reference[..stop].contains(&eos) {
                continue;
            }
            let mut session = Session::new(model.clone(), 0).unwrap();
            let generated = session.generate(&prompt, 12, &[eos]).unwrap();
            assert_eq!(generated, reference[..stop]);
            assert_eq!(session.position(), prompt.len() + stop);
            let mut replay = Session::new(model.clone(), 0).unwrap();
            replay.prefill(&prompt).unwrap();
            replay.prefill(&generated).unwrap();
            assert_eq!(
                bits(session.last_logits().unwrap()),
                bits(replay.last_logits().unwrap())
            );
        }
    }

    #[test]
    fn draft_lookup_prefers_the_longest_recent_match() {
        assert_eq!(draft_token(&[], 4), None);
        assert_eq!(draft_token(&[4], 5), None);
        assert_eq!(draft_token(&[1, 2, 3, 9, 1, 2], 3), Some(9));
        assert_eq!(draft_token(&[5, 2, 3, 8, 1, 2], 3), Some(8));
        assert_eq!(draft_token(&[7, 3, 6, 3, 4, 2], 3), None);
        assert_eq!(draft_token(&[6, 3, 4, 7, 6], 3), Some(4));
        assert_eq!(draft_token(&[1, 1, 1], 1), Some(1));
    }

    #[test]
    fn quantized_model_tracks_f32_reference() {
        let tokens: Vec<u32> = (0..12).map(|index| (index * 5 + 1) % 23).collect();
        let expected = reference_logits(&LONG.model(), &tokens);
        let mut session = Session::new(Arc::new(LONG.quantized_model()), 0).unwrap();
        session.prefill(&tokens).unwrap();
        let actual = session.last_logits().unwrap();
        let spread = expected
            .iter()
            .fold(0.0_f32, |peak, value| peak.max(value.abs()));
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() < 0.1 * spread,
                "{actual} != {expected}"
            );
        }
    }

    fn decoded_logits(model: &Arc<Model>, drop: f32, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut session = Session::new(model.clone(), 0).unwrap();
        session
            .set_input_sparsity(InputSparsity::uniform(drop))
            .unwrap();
        session.prefill(&tokens[..4]).unwrap();
        tokens[4..]
            .iter()
            .map(|token| {
                session.decode(*token).unwrap();
                session.last_logits().unwrap().to_vec()
            })
            .collect()
    }

    #[test]
    fn sparse_decode_keeping_every_channel_matches_dense_decode() {
        let tokens: Vec<u32> = (0..10).map(|index| (index * 7 + 2) % 23).collect();
        for spec in [LONG, TinySpec { tied: true, ..LONG }] {
            let model = Arc::new(spec.quantized_model());
            let dense = decoded_logits(&model, 0.0, &tokens);
            // 这些宽度下 0.001 四舍五入后一个通道也不丢，只是改用按列存放的权重计算。
            let sparse = decoded_logits(&model, 0.001, &tokens);
            for (sparse, dense) in sparse.iter().zip(&dense) {
                assert_close(sparse, dense);
            }
        }
    }

    #[test]
    fn sparse_decode_drops_channels_but_tracks_dense_logits() {
        let tokens: Vec<u32> = (0..10).map(|index| (index * 7 + 2) % 23).collect();
        let model = Arc::new(LONG.quantized_model());
        let dense = decoded_logits(&model, 0.0, &tokens);
        let sparse = decoded_logits(&model, 0.25, &tokens);
        let mut changed = false;
        for (sparse, dense) in sparse.iter().zip(&dense) {
            let spread = dense
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            for (sparse, dense) in sparse.iter().zip(dense) {
                assert!((sparse - dense).abs() < 0.3 * spread, "{sparse} != {dense}");
                changed |= sparse != dense;
            }
        }
        assert!(changed);
    }

    #[test]
    fn sparse_speculation_matches_single_token_sparse_decode() {
        let model = Arc::new(LONG.quantized_model());
        let prompt = [1, 2, 3, 1, 2, 3, 4, 5];
        let mut plain = Session::new(model.clone(), 0).unwrap();
        plain.set_speculation(false);
        plain
            .set_input_sparsity(InputSparsity::uniform(0.3))
            .unwrap();
        let plain_tokens = plain.generate(&prompt, 16, &[]).unwrap();

        let mut speculative = Session::new(model, 0).unwrap();
        speculative.set_speculation(true);
        speculative
            .set_input_sparsity(InputSparsity::uniform(0.3))
            .unwrap();
        let spec_tokens = speculative.generate(&prompt, 16, &[]).unwrap();

        assert_eq!(spec_tokens, plain_tokens);
        assert_eq!(
            speculative.last_logits().unwrap(),
            plain.last_logits().unwrap()
        );
    }

    #[test]
    fn each_part_can_be_sparsified_on_its_own() {
        let tokens: Vec<u32> = (0..10).map(|index| (index * 7 + 2) % 23).collect();
        let model = Arc::new(LONG.quantized_model());
        let dense = decoded_logits(&model, 0.0, &tokens);
        let parts = [
            InputSparsity {
                attention: 0.4,
                ..InputSparsity::NONE
            },
            InputSparsity {
                mlp: 0.4,
                ..InputSparsity::NONE
            },
            InputSparsity {
                head: 0.4,
                ..InputSparsity::NONE
            },
        ];
        for sparsity in parts {
            let mut session = Session::new(model.clone(), 0).unwrap();
            session.set_input_sparsity(sparsity).unwrap();
            session.prefill(&tokens[..4]).unwrap();
            session.decode(tokens[4]).unwrap();
            assert_ne!(
                session.last_logits().unwrap(),
                dense[0].as_slice(),
                "{sparsity}"
            );
        }
    }

    #[test]
    fn input_sparsity_needs_a_q4_model_and_a_valid_ratio() {
        let mut session = Session::new(Arc::new(LONG.model()), 0).unwrap();
        assert!(matches!(
            session.set_input_sparsity(InputSparsity::uniform(0.25)),
            Err(Error::Unsupported(_))
        ));
        session.set_input_sparsity(InputSparsity::NONE).unwrap();
        let mut session = Session::new(Arc::new(LONG.quantized_model()), 0).unwrap();
        for invalid in [1.0, -0.1, f32::NAN] {
            let sparsity = InputSparsity {
                mlp: invalid,
                ..InputSparsity::NONE
            };
            assert!(session.set_input_sparsity(sparsity).is_err());
        }
        let sparsity = InputSparsity {
            mlp: 0.5,
            head: 0.2,
            ..InputSparsity::NONE
        };
        session.set_input_sparsity(sparsity).unwrap();
        assert_eq!(session.input_sparsity(), sparsity);
    }

    #[test]
    fn failed_int8_prefill_keeps_previous_hidden_state_and_logits() {
        let model = Arc::new(
            TinySpec {
                max_context: 320,
                ..LONG
            }
            .int8_model(),
        );
        let mut session = Session::new(model, 0).unwrap();
        session.fail_at_position = Some(259);
        assert_eq!(session.prefill(&[1; 270]), Err(Error::Allocation));
        assert_eq!(session.hidden_state().unwrap_err(), Error::NoLogits);
        assert_eq!(session.position(), 0);
        session.prefill(&[4, 5]).unwrap();
        let hidden = bits(session.hidden_state().unwrap());
        let logits = bits(session.last_logits().unwrap());
        assert_eq!(session.prefill(&[1; 270]), Err(Error::Allocation));
        assert_eq!(session.position(), 2);
        assert_eq!(bits(session.hidden_state().unwrap()), hidden);
        assert_eq!(bits(session.last_logits().unwrap()), logits);
    }

    #[test]
    fn failure_in_a_later_prefill_block_rolls_back_the_whole_call() {
        let model = Arc::new(LONG.model());
        let tokens: Vec<u32> = (0..50).map(|index| index % 23).collect();
        let mut session = Session::new(model.clone(), 0).unwrap();
        session.prefill(&[1, 2]).unwrap();
        let before = session.last_logits().unwrap().to_vec();
        let hidden_before = bits(session.hidden_state().unwrap());
        session.fail_at_position = Some(2 + PREFILL_BLOCK + 3);
        assert_eq!(session.prefill(&tokens), Err(Error::Allocation));
        assert_eq!(session.position(), 2);
        assert_eq!(session.last_logits().unwrap(), &before[..]);
        assert_eq!(bits(session.hidden_state().unwrap()), hidden_before);
        session.fail_at_position = None;
        session.prefill(&tokens).unwrap();
        let mut expected = Session::new(model, 0).unwrap();
        expected.prefill(&[1, 2]).unwrap();
        for token in &tokens {
            expected.decode(*token).unwrap();
        }
        assert_eq!(
            bits(session.last_logits().unwrap()),
            bits(expected.last_logits().unwrap())
        );
    }

    #[test]
    fn rope_layout_and_theta_change_multi_token_logits() {
        let logits = |spec: TinySpec| {
            let mut session = Session::new(Arc::new(spec.model()), 0).unwrap();
            session.prefill(&[3, 7, 1, 10]).unwrap();
            session.last_logits().unwrap().to_vec()
        };
        let base = logits(TinySpec::WIDE);
        let interleaved = logits(TinySpec {
            rope_mode: RopeMode::Interleaved,
            ..TinySpec::WIDE
        });
        let low_theta = logits(TinySpec {
            rope_theta: 100.0,
            ..TinySpec::WIDE
        });
        let differs =
            |left: &[f32], right: &[f32]| left.iter().zip(right).any(|(l, r)| (l - r).abs() > 1e-5);
        assert!(differs(&base, &interleaved));
        assert!(differs(&base, &low_theta));
    }

    #[test]
    fn grouped_query_heads_read_their_shared_kv_head() {
        let mut cache = KvCache::new(1, 2, 2, KvPrecision::F32);
        cache
            .append(0, &[0.1, 0.2, 0.3, 0.4], &[1.0, 2.0, 3.0, 4.0], 4)
            .unwrap();
        let query = [0.5, -0.5, 1.0, 0.25, -1.0, 2.0, 0.0, 1.0];
        let shape = AttentionShape {
            head_count: 4,
            kv_head_count: 2,
            head_dim: 2,
        };
        let mut scores = vec![0.0; 4];
        let mut output = vec![0.0; 8];
        let KvLayer::F32(view) = cache.layer(0) else {
            unreachable!()
        };
        attention(&query, view, shape, 0, &mut scores, &mut output);
        assert_close(&output, &[1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn failed_prefill_rolls_back_position_and_keeps_previous_logits() {
        let model = Arc::new(TinySpec::WIDE.model());
        let mut session = Session::new(model.clone(), 0).unwrap();
        session.prefill(&[3, 7]).unwrap();
        let before = session.last_logits().unwrap().to_vec();
        session.fail_at_position = Some(3);
        assert_eq!(session.prefill(&[1, 10, 0]), Err(Error::Allocation));
        assert_eq!(session.position(), 2);
        assert_eq!(session.last_logits().unwrap(), &before[..]);
        session.fail_at_position = None;
        session.prefill(&[1, 10, 0]).unwrap();
        assert_close(
            session.last_logits().unwrap(),
            &reference_logits(&model, &[3, 7, 1, 10, 0]),
        );
    }

    #[test]
    fn failed_decode_keeps_position_and_logits() {
        let model = Arc::new(TinySpec::WIDE.model());
        let mut session = Session::new(model.clone(), 0).unwrap();
        session.prefill(&[3, 7]).unwrap();
        let before = session.last_logits().unwrap().to_vec();
        session.fail_at_position = Some(2);
        assert_eq!(session.decode(1), Err(Error::Allocation));
        assert_eq!(session.position(), 2);
        assert_eq!(session.last_logits().unwrap(), &before[..]);
        session.fail_at_position = None;
        session.decode(1).unwrap();
        assert_close(
            session.last_logits().unwrap(),
            &reference_logits(&model, &[3, 7, 1]),
        );
    }

    fn reference_logits(model: &Model, tokens: &[u32]) -> Vec<f32> {
        let config = &model.config;
        let hidden = config.hidden_size;
        let mut states: Vec<Vec<f32>> = tokens
            .iter()
            .map(|token| model.token_embedding.row(*token as usize, hidden))
            .collect();
        for layer in &model.layers {
            let mut queries = Vec::new();
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for (position, state) in states.iter().enumerate() {
                let normalized = rms_norm(state, &layer.attn_norm, config.norm_eps);
                let mut query = linear(
                    &layer.q_proj,
                    config.q_dim(),
                    hidden,
                    &normalized,
                    layer.q_bias.as_deref(),
                );
                let mut key = linear(
                    &layer.k_proj,
                    config.kv_dim(),
                    hidden,
                    &normalized,
                    layer.k_bias.as_deref(),
                );
                let value = linear(
                    &layer.v_proj,
                    config.kv_dim(),
                    hidden,
                    &normalized,
                    layer.v_bias.as_deref(),
                );
                if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
                    rms_norm_heads(
                        &mut query,
                        config.head_count,
                        config.head_dim,
                        q_norm,
                        config.norm_eps,
                    );
                    rms_norm_heads(
                        &mut key,
                        config.kv_head_count,
                        config.head_dim,
                        k_norm,
                        config.norm_eps,
                    );
                }
                apply_rope(
                    &mut query,
                    config.head_count,
                    config.head_dim,
                    position,
                    config.rope_theta,
                    config.rope_mode,
                );
                apply_rope(
                    &mut key,
                    config.kv_head_count,
                    config.head_dim,
                    position,
                    config.rope_theta,
                    config.rope_mode,
                );
                queries.push(query);
                keys.push(key);
                values.push(value);
            }
            let mut next_states = Vec::new();
            for (position, previous_state) in states.iter().enumerate() {
                let attended = reference_attention(
                    config.head_count,
                    config.kv_head_count,
                    config.head_dim,
                    position,
                    &queries,
                    &keys,
                    &values,
                );
                let projected = linear(&layer.o_proj, hidden, config.q_dim(), &attended, None);
                let mut state: Vec<f32> = previous_state
                    .iter()
                    .zip(projected)
                    .map(|(left, right)| left + right)
                    .collect();
                let normalized = rms_norm(&state, &layer.ffn_norm, config.norm_eps);
                let gate = linear(
                    &layer.gate_proj,
                    config.intermediate_size,
                    hidden,
                    &normalized,
                    None,
                );
                let up = linear(
                    &layer.up_proj,
                    config.intermediate_size,
                    hidden,
                    &normalized,
                    None,
                );
                let activated: Vec<f32> = gate
                    .iter()
                    .zip(up)
                    .map(|(left, right)| silu(*left) * right)
                    .collect();
                let projected = linear(
                    &layer.down_proj,
                    hidden,
                    config.intermediate_size,
                    &activated,
                    None,
                );
                for (state, projected) in state.iter_mut().zip(projected) {
                    *state += projected;
                }
                next_states.push(state);
            }
            states = next_states;
        }
        let normalized = rms_norm(states.last().unwrap(), &model.final_norm, config.norm_eps);
        let weights = model.lm_head.as_ref().unwrap_or(&model.token_embedding);
        linear(weights, config.vocab_size, hidden, &normalized, None)
    }

    fn reference_attention(
        head_count: usize,
        kv_head_count: usize,
        head_dim: usize,
        position: usize,
        queries: &[Vec<f32>],
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
    ) -> Vec<f32> {
        let group_size = head_count / kv_head_count;
        let scale = (head_dim as f32).sqrt().recip();
        let mut output = Vec::new();
        for head in 0..head_count {
            let kv_head = head / group_size;
            let query = &queries[position][head * head_dim..(head + 1) * head_dim];
            let mut scores = Vec::new();
            for key in keys.iter().take(position + 1) {
                let key = &key[kv_head * head_dim..(kv_head + 1) * head_dim];
                scores.push(
                    query
                        .iter()
                        .zip(key)
                        .map(|(left, right)| left * right)
                        .sum::<f32>()
                        * scale,
                );
            }
            let probabilities = softmax(&scores);
            let mut context = vec![0.0; head_dim];
            for (value, probability) in values.iter().take(position + 1).zip(&probabilities) {
                let value = &value[kv_head * head_dim..(kv_head + 1) * head_dim];
                for (context, value) in context.iter_mut().zip(value) {
                    *context += probability * value;
                }
            }
            output.extend_from_slice(&context);
        }
        output
    }
}
