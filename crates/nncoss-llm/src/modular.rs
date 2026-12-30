//! 架构驱动的混合／MoE 因果语言模型引擎（统一于 `nncoss-llm` 内部，与稠密快路径共用
//! [`crate::Decoder`]／[`crate::DecoderSession`]／[`crate::TextModel`]）。
//!
//! 完全由 `config.json` 与 `nncoss-nn::layers` 通用部件组装，不含任何单模型硬编码：
//! - 残差结构：`HyperConnection`（`hc_count > 1`）或标准 `PreNorm`（`RmsNorm`）；
//! - 序列混合：`GatedDeltaNet`（`linear_attention`）或 `QsaAttention`（`full_attention`）；
//! - 前馈网络：`SparseMoe`（`num_experts > 0`）或标准 `Mlp`；
//! - 可选逐层 N-gram 哈希嵌入 `NgramPle`（按需从分片权重磁盘查表，零常驻内存）。
//!
//! 通过 `nncoss_nn::Array` 与量化感知 [`Linear`]（`F32` / `BF16` / `Q8` / `Q4`），同一份前向
//! 代码天然在 CPU、GPU（Vulkan/MoltenVK）与 WASM 上运行。

#[cfg(nncoss_gpu)]
use std::sync::Mutex;
use std::sync::{Arc, OnceLock};

use nncoss_nn::clock::Stopwatch;

fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NNCOSS_PROFILE")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0")
    })
}

use nncoss_core::Gguf;
use nncoss_nn::config::{Value, f32_of, usize_of};
use nncoss_nn::device::{Array, Device};
use nncoss_nn::layers::{
    Activation, CausalGatedAttention, CausalGatedAttnCache, DeltaNetConfig, DeltaNetState,
    ExpertCacheStats, GatedDeltaNet, HeadGrouping, HyperConnection, Linear, LinearPrecision, Mlp,
    NgramPle, PagedExpertCache, PartialRope, PleConfig, PleState, QsaAttention, QsaCache,
    QsaConfig, RmsNorm, SparseMoe,
};
use nncoss_nn::source::Source;

use crate::{Config, RopeMode, WritePrecision};

/// 判断 HF `config.json` 是否需要架构驱动的模块化路径（混合注意力、MoE、HyperConnection 或 PLE）。
pub fn is_modular_config(root: &Value) -> bool {
    let text = text_section(root);
    let model_type = text["model_type"]
        .as_str()
        .or_else(|| root["model_type"].as_str())
        .unwrap_or("");
    if matches!(model_type, "qwen4_moe" | "qwen4_moe_text") {
        return true;
    }
    if text["layer_types"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty())
    {
        return true;
    }
    if text["num_experts"].as_u64().unwrap_or(0) > 0 {
        return true;
    }
    if text["hc_count"].as_u64().unwrap_or(1) > 1 {
        return true;
    }
    if text["ple_layer_ids"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty())
    {
        return true;
    }
    false
}

/// 从 `config.json`（含可选 `text_config`）提取全部 `eos_token_id`。
pub fn config_eos_ids(root: &Value) -> Vec<u32> {
    let mut ids = Vec::new();
    for section in [text_section(root), root] {
        match &section["eos_token_id"] {
            Value::Number(n) => {
                if let Some(id) = n.as_u64().and_then(|v| u32::try_from(v).ok())
                    && !ids.contains(&id)
                {
                    ids.push(id);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    if let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok())
                        && !ids.contains(&id)
                    {
                        ids.push(id);
                    }
                }
            }
            _ => {}
        }
    }
    ids
}

fn text_section(root: &Value) -> &Value {
    if root["text_config"].is_object() {
        &root["text_config"]
    } else {
        root
    }
}

/// 每层的序列混合器类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
    GatedAttention,
}

/// 模块化因果语言模型配置（由 `config.json` 解析）。
#[derive(Debug, Clone)]
pub struct ModularConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_context: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rope_mode: RopeMode,
    pub tie_word_embeddings: bool,
    pub hc_count: usize,
    pub layer_types: Vec<LayerKind>,
    pub delta_net: Option<DeltaNetConfig>,
    pub qsa: Option<QsaConfig>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub seed: u64,
    pub eos_token_ids: Vec<u32>,
    pub native_bf16: bool,
}

impl ModularConfig {
    pub fn from_hf(root: &Value) -> Result<Self, String> {
        let text = text_section(root);
        let vocab_size = usize_of(text, "vocab_size")?;
        let hidden_size = usize_of(text, "hidden_size")?;
        let num_layers = usize_of(text, "num_hidden_layers")?;
        let num_heads = usize_of(text, "num_attention_heads")?;
        let num_kv_heads = usize_of(text, "num_key_value_heads").unwrap_or(num_heads);
        let head_dim = text["head_dim"]
            .as_u64()
            .map_or(hidden_size / num_heads.max(1), |v| v as usize);
        let rms_norm_eps = f32_of(text, "rms_norm_eps").unwrap_or(1e-6);
        let max_context = usize_of(text, "max_position_embeddings").unwrap_or(32_768);

        let rope_params = &text["rope_parameters"];
        let rope_theta = rope_params["rope_theta"]
            .as_f64()
            .or_else(|| text["rope_theta"].as_f64())
            .unwrap_or(10_000.0);
        let partial_rotary_factor = rope_params["partial_rotary_factor"]
            .as_f64()
            .or_else(|| text["partial_rotary_factor"].as_f64())
            .unwrap_or(1.0);

        let tie_word_embeddings = text["tie_word_embeddings"]
            .as_bool()
            .or_else(|| root["tie_word_embeddings"].as_bool())
            .unwrap_or(false);

        let model_type = text["model_type"]
            .as_str()
            .or_else(|| root["model_type"].as_str())
            .unwrap_or("");
        let default_hc = if matches!(model_type, "qwen4_moe" | "qwen4_moe_text") {
            4
        } else {
            1
        };
        let hc_count = text["hc_count"].as_u64().map_or(default_hc, |v| v as usize);

        let layer_types = if let Some(arr) = text["layer_types"].as_array() {
            if arr.len() != num_layers {
                return Err(format!(
                    "layer_types 长度 {} 与 num_hidden_layers={num_layers} 不符",
                    arr.len()
                ));
            }
            arr.iter()
                .map(|entry| match entry.as_str() {
                    Some("linear_attention") => Ok(LayerKind::LinearAttention),
                    Some("full_attention" | "indexed_attention") => Ok(LayerKind::FullAttention),
                    other => Err(format!("不支持的 layer_type：{other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            vec![LayerKind::FullAttention; num_layers]
        };

        let has_linear = layer_types.contains(&LayerKind::LinearAttention);
        let has_full = layer_types.contains(&LayerKind::FullAttention);

        let delta_net = if has_linear {
            let output_gate = match text["output_gate_type"].as_str().unwrap_or("silu") {
                "sigmoid" => Activation::Sigmoid,
                "silu" => Activation::Silu,
                other => return Err(format!("不支持的 output_gate_type：{other}")),
            };
            Some(DeltaNetConfig {
                hidden_size,
                num_k_heads: usize_of(text, "linear_num_key_heads")?,
                num_v_heads: usize_of(text, "linear_num_value_heads")?,
                head_k_dim: usize_of(text, "linear_key_head_dim")?,
                head_v_dim: usize_of(text, "linear_value_head_dim")?,
                conv_kernel_size: usize_of(text, "linear_conv_kernel_dim").unwrap_or(4),
                rms_norm_eps,
                output_gate,
                head_grouping: HeadGrouping::Grouped,
            })
        } else {
            None
        };

        let qsa = if has_full {
            Some(QsaConfig {
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                rms_norm_eps,
                indexer_n_heads: usize_of(text, "indexer_n_heads").unwrap_or(4),
                indexer_kv_heads: usize_of(text, "indexer_kv_heads").unwrap_or(1),
                indexer_head_dim: usize_of(text, "indexer_head_dim").unwrap_or(128),
                indexer_budget: usize_of(text, "indexer_budget").unwrap_or(2048),
                indexer_compress_ratio: usize_of(text, "indexer_compress_ratio").unwrap_or(4),
            })
        } else {
            None
        };

        let num_experts = text["num_experts"].as_u64().unwrap_or(0) as usize;
        let num_experts_per_tok = text["num_experts_per_tok"].as_u64().unwrap_or(1) as usize;
        let norm_topk_prob = text["norm_topk_prob"].as_bool().unwrap_or(true);
        let intermediate_size = text["moe_intermediate_size"]
            .as_u64()
            .or_else(|| text["intermediate_size"].as_u64())
            .unwrap_or(hidden_size as u64) as usize;

        let ple_layer_ids: Vec<usize> = text["ple_layer_ids"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|x| x as usize))
                    .collect()
            })
            .unwrap_or_default();
        let ple_embed_dim = text["ple_embed_dim"]
            .as_u64()
            .map_or(hidden_size, |v| v as usize);
        let ple_conv_kernel_size = text["ple_conv_kernel_size"].as_u64().unwrap_or(4) as usize;
        let ngram_size = text["ngram_size"].as_u64().unwrap_or(3) as usize;
        let heads_per_ngram = text["heads_per_ngram"].as_u64().unwrap_or(8) as usize;
        let ngram_vocab_size_base =
            text["ngram_vocab_size_base"].as_u64().unwrap_or(20_000_000) as usize;
        let seed = text["seed"].as_u64().unwrap_or(1234);
        let eos_token_ids = config_eos_ids(root);

        let dtype = text["dtype"]
            .as_str()
            .or_else(|| text["torch_dtype"].as_str())
            .or_else(|| root["dtype"].as_str())
            .unwrap_or("");
        let native_bf16 = matches!(dtype, "bfloat16" | "bf16");

        Ok(Self {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_context,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            rope_mode: RopeMode::HalfSplit,
            tie_word_embeddings,
            hc_count,
            layer_types,
            delta_net,
            qsa,
            num_experts,
            num_experts_per_tok,
            norm_topk_prob,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            seed,
            eos_token_ids,
            native_bf16,
        })
    }

    /// 供统一 [`crate::Decoder::config`] 与信息面板展示的摘要配置。
    pub fn summary_config(&self, precision: LinearPrecision) -> Config {
        let (quantized, int8, int8_block, bf16_embeddings) = match precision {
            LinearPrecision::F32 => (false, false, 0, false),
            LinearPrecision::Bf16 => (false, false, 0, true),
            LinearPrecision::Q8(block) => (false, true, block, false),
            LinearPrecision::Q4 => (true, false, 0, false),
        };
        Config {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            layer_count: self.num_layers,
            head_count: self.num_heads,
            kv_head_count: self.num_kv_heads,
            head_dim: self.head_dim,
            max_context: self.max_context,
            norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta as f32,
            rope_mode: self.rope_mode,
            tied_embeddings: self.tie_word_embeddings,
            qkv_bias: false,
            qk_norm: true,
            quantized,
            int8,
            int8_block,
            int8_embeddings: int8,
            bf16_embeddings,
        }
    }
}

pub(crate) enum Residual {
    Hyper(Box<HyperConnection>),
    PreNorm { pre: RmsNorm, post: Option<RmsNorm> },
}

pub(crate) enum SeqMixer {
    DeltaNet(Box<GatedDeltaNet>),
    Qsa(Box<QsaAttention>),
    GatedAttn(Box<CausalGatedAttention>),
}

/// 磁盘流式层尚未加载前用于初始化会话缓存的轻量规格。
#[derive(Debug, Clone, Copy)]
pub(crate) enum SeqStateSpec {
    GatedAttn {
        num_kv_heads: usize,
        head_dim: usize,
    },
}

pub(crate) type LayerLoaderFn = dyn Fn() -> Result<ModularLayer, String> + Send + Sync;

/// 层槽位：常驻主机内存，或按需从磁盘流式加载（可配合 GPU 卸载并释放主机副本）。
pub(crate) enum LayerSlot {
    Resident(Arc<ModularLayer>),
    Paged {
        spec: SeqStateSpec,
        loader: Arc<LayerLoaderFn>,
        #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
        gpu_candidate: bool,
        #[cfg(nncoss_gpu)]
        gpu: Mutex<Option<(u64, Arc<ModularLayer>)>>,
    },
}

impl LayerSlot {
    pub(crate) fn resident(layer: ModularLayer) -> Self {
        Self::Resident(Arc::new(layer))
    }

    pub(crate) fn paged(
        spec: SeqStateSpec,
        loader: Arc<LayerLoaderFn>,
        gpu_candidate: bool,
    ) -> Self {
        Self::Paged {
            spec,
            loader,
            gpu_candidate,
            #[cfg(nncoss_gpu)]
            gpu: Mutex::new(None),
        }
    }

    fn is_paged(&self) -> bool {
        matches!(self, Self::Paged { .. })
    }

    fn new_state(&self) -> LayerState {
        match self {
            Self::Resident(layer) => LayerState {
                ple: layer.ple.as_ref().map(NgramPle::new_state),
                seq: match &layer.seq_mixer {
                    SeqMixer::DeltaNet(dn) => SeqState::DeltaNet(dn.new_state()),
                    SeqMixer::Qsa(qsa) => SeqState::Qsa(qsa.new_cache()),
                    SeqMixer::GatedAttn(ga) => SeqState::GatedAttn(ga.new_cache()),
                },
            },
            Self::Paged { spec, .. } => LayerState {
                ple: None,
                seq: match *spec {
                    SeqStateSpec::GatedAttn {
                        num_kv_heads,
                        head_dim,
                    } => SeqState::GatedAttn(CausalGatedAttnCache::new(num_kv_heads, head_dim)),
                },
            },
        }
    }

    #[cfg_attr(not(nncoss_gpu), allow(unused_variables))]
    fn acquire(&self, device: &Device) -> Result<(Arc<ModularLayer>, bool), String> {
        match self {
            Self::Resident(layer) => Ok((Arc::clone(layer), false)),
            Self::Paged {
                loader,
                #[cfg(nncoss_gpu)]
                gpu,
                ..
            } => {
                #[cfg(nncoss_gpu)]
                if let Some(ctx) = device.gpu_context() {
                    let guard = gpu.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((id, cached)) = guard.as_ref()
                        && *id == ctx.id()
                    {
                        return Ok((Arc::clone(cached), true));
                    }
                }
                Ok((Arc::new(loader()?), false))
            }
        }
    }
}

/// 输出投影头：常驻主机/显存，或按行分块从 GGUF 磁盘流式计算（算完即释）。
pub(crate) enum LmHead {
    Resident(Arc<Linear>),
    DiskGguf {
        gguf: Arc<Gguf>,
        tensor: String,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl LmHead {
    fn forward_disk(
        gguf: &Gguf,
        tensor: &str,
        vocab_size: usize,
        hidden_size: usize,
        hidden: &[f32],
    ) -> Result<Vec<f32>, String> {
        const CHUNK_ROWS: usize = 16_384;
        let seq_len = hidden.len() / hidden_size.max(1);
        let mut logits = vec![0.0_f32; seq_len * vocab_size];
        let mut start = 0usize;
        while start < vocab_size {
            let count = (vocab_size - start).min(CHUNK_ROWS);
            let (weight, rows, cols) = gguf.read_weight_rows(tensor, start, count)?;
            let linear = Linear::from_weight(weight, None, rows, cols)?;
            let chunk = linear.forward(hidden);
            for t in 0..seq_len {
                let dst = &mut logits[t * vocab_size + start..t * vocab_size + start + count];
                let src = &chunk[t * count..(t + 1) * count];
                dst.copy_from_slice(src);
            }
            start += count;
        }
        Ok(logits)
    }

    fn forward_all(&self, final_hidden: &Array) -> Result<Vec<f32>, String> {
        match self {
            Self::Resident(linear) => linear.run(final_hidden)?.into_vec(),
            Self::DiskGguf {
                gguf,
                tensor,
                vocab_size,
                hidden_size,
            } => {
                let host = final_hidden.to_vec()?;
                Self::forward_disk(gguf, tensor, *vocab_size, *hidden_size, &host)
            }
        }
    }

    #[cfg_attr(not(nncoss_gpu), allow(unused_variables))]
    fn forward_last(
        &self,
        last_hidden: &[f32],
        last_slice: &Array,
        device: &Device,
        host_stream_on_gpu: bool,
        allow_gpu: bool,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Resident(linear) => {
                #[cfg(nncoss_gpu)]
                if allow_gpu {
                    if let Some(gpu) = device.hybrid_gpu() {
                        if matches!(last_slice, Array::Gpu(_)) {
                            return linear.run(last_slice)?.into_vec();
                        }
                        // Keep the native K-quant output matrix resident. Splitting it
                        // via a Q8 runner both changes logits and serializes the tail.
                        if !matches!(
                            linear.weight(),
                            nncoss_core::Weight::Q4(_) | nncoss_core::Weight::Q8(_)
                        ) {
                            let x = gpu.upload(last_hidden).map_err(|e| e.to_string())?;
                            return linear.run(&Array::Gpu(x))?.into_vec();
                        }
                        return linear.forward_hybrid_split(last_hidden, gpu, 0.28);
                    } else if host_stream_on_gpu && let Some(gpu) = device.gpu_context() {
                        let x = gpu.upload(last_hidden).map_err(|e| e.to_string())?;
                        return linear.run(&Array::Gpu(x))?.into_vec();
                    }
                }
                linear.run(last_slice)?.into_vec()
            }
            Self::DiskGguf {
                gguf,
                tensor,
                vocab_size,
                hidden_size,
            } => Self::forward_disk(gguf, tensor, *vocab_size, *hidden_size, last_hidden),
        }
    }
}

pub(crate) enum Ffn {
    SparseMoe(Box<SparseMoe>),
    Dense(Box<Mlp>),
}

pub(crate) enum FinalMixer {
    Hyper(Box<HyperConnection>),
    Norm(RmsNorm),
}

pub(crate) enum EmbeddingLookup {
    Resident(Arc<Linear>),
    /// 磁盘按行查表（独立 `output.weight` 的 GGUF 零常驻内存词嵌入，节省数百 MB 内存）。
    DiskGguf {
        gguf: Arc<Gguf>,
        tensor: String,
    },
    /// `.nncoss` 模型包磁盘按行查表（零常驻内存词嵌入）。
    DiskPackage {
        package: Arc<nncoss_nn::Package>,
        group: String,
        tensor: String,
    },
}

impl EmbeddingLookup {
    fn row_into(&self, row: usize, output: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Resident(linear) => linear.row_into(row, output),
            Self::DiskGguf { gguf, tensor } => gguf.read_row_f32(tensor, row, output),
            Self::DiskPackage {
                package,
                group,
                tensor,
            } => package.read_quant_row_f32(group, tensor, row, output),
        }
    }
}

pub(crate) struct ModularLayer {
    pub(crate) ple: Option<NgramPle>,
    pub(crate) seq_residual: Residual,
    pub(crate) seq_mixer: SeqMixer,
    pub(crate) ffn_residual: Residual,
    pub(crate) ffn: Ffn,
}

impl ModularLayer {
    #[cfg(nncoss_gpu)]
    pub(crate) fn offload_to_gpu(
        &mut self,
        context: &Arc<nncoss_nn::device::Context>,
    ) -> Result<bool, String> {
        let mut ok = true;
        if let SeqMixer::GatedAttn(ga) = &mut self.seq_mixer {
            ok &= ga.offload_to_gpu(context)?;
        }
        if let Ffn::Dense(mlp) = &mut self.ffn {
            ok &= mlp.offload_to_gpu(context)?;
        }
        Ok(ok)
    }
}

pub(crate) struct ModularParts {
    pub(crate) config: ModularConfig,
    pub(crate) summary: Config,
    pub(crate) precision: LinearPrecision,
    pub(crate) format_label: Option<String>,
    pub(crate) embed_tokens: EmbeddingLookup,
    pub(crate) embed_norm: Option<RmsNorm>,
    pub(crate) layers: Vec<LayerSlot>,
    pub(crate) final_mixer: FinalMixer,
    pub(crate) lm_head: LmHead,
    pub(crate) logit_scale: f32,
    pub(crate) final_logit_softcap: Option<f32>,
    pub(crate) rope: PartialRope,
    pub(crate) expert_cache: Option<Arc<PagedExpertCache>>,
}

/// 模块化因果语言模型（持有全部层权重，线程安全共享，可并发创建多个 [`ModularSession`]）。
pub struct ModularModel {
    config: ModularConfig,
    summary: Config,
    precision: LinearPrecision,
    format_label: Option<String>,
    embed_tokens: EmbeddingLookup,
    embed_norm: Option<RmsNorm>,
    layers: Vec<LayerSlot>,
    has_paged_layers: bool,
    final_mixer: FinalMixer,
    lm_head: LmHead,
    logit_scale: f32,
    final_logit_softcap: Option<f32>,
    rope: PartialRope,
    expert_cache: Option<Arc<PagedExpertCache>>,
}

impl ModularModel {
    /// 从 `Source`（HF 目录或 `.nncoss` 模型包）按选项加载模块化模型。
    pub fn load(source: &Source, precision: Option<WritePrecision>) -> Result<Self, String> {
        let root = source.json("config.json")?;
        let config = ModularConfig::from_hf(&root)?;
        let linear_precision = match precision {
            Some(WritePrecision::F32) => LinearPrecision::F32,
            Some(WritePrecision::Int8) => LinearPrecision::Q8(32),
            Some(WritePrecision::Q4) => LinearPrecision::Q4,
            None if config.native_bf16 => LinearPrecision::Bf16,
            None => LinearPrecision::F32,
        };
        Self::load_with_config(source, config, linear_precision)
    }

    /// 使用显式 [`LinearPrecision`] 加载（如 `F32` / `Bf16` / `Q8(32)` / `Q4`）。
    pub fn load_with_precision(
        source: &Source,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let root = source.json("config.json")?;
        let config = ModularConfig::from_hf(&root)?;
        Self::load_with_config(source, config, precision)
    }

    fn load_with_config(
        source: &Source,
        config: ModularConfig,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let weights = Arc::new(source.weights("model.safetensors")?);
        let prefix = if weights.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let model_scope = weights.scope(prefix);
        let root_scope = weights.scope("");

        let embed_tokens = Arc::new(Linear::load_as_checked(
            &model_scope,
            "embed_tokens",
            config.vocab_size,
            config.hidden_size,
            precision,
        )?);

        let lm_head = if !config.tie_word_embeddings && root_scope.contains("lm_head.weight") {
            Arc::new(Linear::load_as_checked(
                &root_scope,
                "lm_head",
                config.vocab_size,
                config.hidden_size,
                precision,
            )?)
        } else {
            Arc::clone(&embed_tokens)
        };

        let rope = PartialRope::new(
            config.head_dim,
            config.partial_rotary_factor,
            config.rope_theta,
        )?;
        let ple_eos = config.eos_token_ids.first().copied().unwrap_or(0);

        let mut layers = Vec::with_capacity(config.num_layers);
        for (layer_idx, &kind) in config.layer_types.iter().enumerate() {
            let scope = model_scope.scope(&format!("layers.{layer_idx}"));

            let ple = if let Some(ple_layer_index) = config
                .ple_layer_ids
                .iter()
                .position(|&id| id == layer_idx + 1)
            {
                let ple_cfg = PleConfig {
                    hidden_size: config.hidden_size,
                    hc_count: config.hc_count,
                    ple_embed_dim: config.ple_embed_dim,
                    ple_conv_kernel_size: config.ple_conv_kernel_size,
                    ngram_size: config.ngram_size,
                    heads_per_ngram: config.heads_per_ngram,
                    ngram_vocab_size_base: config.ngram_vocab_size_base,
                    vocab_size: config.vocab_size,
                    ple_layer_index,
                    seed: config.seed,
                    eos_token_id: ple_eos,
                    rms_norm_eps: config.rms_norm_eps,
                };
                Some(NgramPle::load_as(
                    Arc::clone(&weights),
                    &scope,
                    "ple",
                    ple_cfg,
                    precision,
                )?)
            } else {
                None
            };

            let seq_residual = if config.hc_count > 1 {
                Residual::Hyper(Box::new(HyperConnection::load_as(
                    &scope,
                    "attn_hyper_connection",
                    config.hc_count,
                    config.hidden_size,
                    config.rms_norm_eps,
                    true,
                    precision,
                )?))
            } else {
                Residual::PreNorm {
                    pre: RmsNorm::load(&scope, "input_layernorm", config.rms_norm_eps)?,
                    post: None,
                }
            };

            let seq_mixer = match kind {
                LayerKind::LinearAttention => {
                    let cfg = config
                        .delta_net
                        .ok_or_else(|| "缺少 linear_attention 配置".to_string())?;
                    SeqMixer::DeltaNet(Box::new(GatedDeltaNet::load_as(
                        &scope,
                        "linear_attn",
                        cfg,
                        precision,
                    )?))
                }
                LayerKind::FullAttention => {
                    let cfg = config
                        .qsa
                        .ok_or_else(|| "缺少 full_attention 配置".to_string())?;
                    SeqMixer::Qsa(Box::new(QsaAttention::load_as(
                        &scope,
                        "self_attn",
                        cfg,
                        precision,
                    )?))
                }
                LayerKind::GatedAttention => {
                    return Err("GatedAttention 请通过 GGUF 架构加载器构造".into());
                }
            };

            let ffn_residual = if config.hc_count > 1 {
                Residual::Hyper(Box::new(HyperConnection::load_as(
                    &scope,
                    "mlp_hyper_connection",
                    config.hc_count,
                    config.hidden_size,
                    config.rms_norm_eps,
                    true,
                    precision,
                )?))
            } else {
                Residual::PreNorm {
                    pre: RmsNorm::load(&scope, "post_attention_layernorm", config.rms_norm_eps)?,
                    post: None,
                }
            };

            let ffn = if config.num_experts > 0 {
                Ffn::SparseMoe(Box::new(SparseMoe::load_as(
                    &scope,
                    "mlp",
                    config.num_experts_per_tok,
                    config.norm_topk_prob,
                    precision,
                )?))
            } else {
                Ffn::Dense(Box::new(Mlp::load_as(
                    &scope.scope("mlp"),
                    Activation::Silu,
                    precision,
                )?))
            };

            layers.push(ModularLayer {
                ple,
                seq_residual,
                seq_mixer,
                ffn_residual,
                ffn,
            });
        }

        let final_mixer = if config.hc_count > 1 {
            FinalMixer::Hyper(Box::new(HyperConnection::load_as(
                &model_scope,
                "hyper_connection_mixer",
                config.hc_count,
                config.hidden_size,
                config.rms_norm_eps,
                false,
                precision,
            )?))
        } else {
            FinalMixer::Norm(RmsNorm::load(&model_scope, "norm", config.rms_norm_eps)?)
        };

        let summary = config.summary_config(precision);
        Ok(Self::from_parts(ModularParts {
            config,
            summary,
            precision,
            format_label: None,
            embed_tokens: EmbeddingLookup::Resident(embed_tokens),
            embed_norm: None,
            layers: layers.into_iter().map(LayerSlot::resident).collect(),
            final_mixer,
            lm_head: LmHead::Resident(lm_head),
            logit_scale: 1.0,
            final_logit_softcap: None,
            rope,
            expert_cache: None,
        }))
    }

    pub(crate) fn from_parts(parts: ModularParts) -> Self {
        let has_paged_layers = parts.layers.iter().any(LayerSlot::is_paged);
        Self {
            config: parts.config,
            summary: parts.summary,
            precision: parts.precision,
            format_label: parts.format_label,
            embed_tokens: parts.embed_tokens,
            embed_norm: parts.embed_norm,
            layers: parts.layers,
            has_paged_layers,
            final_mixer: parts.final_mixer,
            lm_head: parts.lm_head,
            logit_scale: parts.logit_scale,
            final_logit_softcap: parts.final_logit_softcap,
            rope: parts.rope,
            expert_cache: parts.expert_cache,
        }
    }

    /// 预热指定设备：对标记为 GPU 卸载的分页层逐层读入、上传至显存并立即释放主机副本。
    /// 若中途显存不足，安全中止后续卸载并退回磁盘流式执行。
    #[cfg_attr(not(nncoss_gpu), allow(unused_variables))]
    pub fn prepare(&self, device: &Device) {
        #[cfg(nncoss_gpu)]
        if let Some(ctx) = device.gpu_context()
            && self.expert_cache.is_some()
            && !self.has_paged_layers
            && let Err(err) = self.preload_backbone(ctx, device.is_gpu())
        {
            eprintln!("[nncoss] 核心投影预加载未完成，将在首次使用时重试：{err}");
        }
        #[cfg(nncoss_gpu)]
        if let Some(ctx) = device.gpu_context()
            && self.has_paged_layers
        {
            let mut uploaded = 0usize;
            for (idx, slot) in self.layers.iter().enumerate() {
                let LayerSlot::Paged {
                    loader,
                    gpu_candidate: true,
                    gpu,
                    ..
                } = slot
                else {
                    continue;
                };
                let mut guard = gpu.lock().unwrap_or_else(|e| e.into_inner());
                if guard.as_ref().is_some_and(|(id, _)| *id == ctx.id()) {
                    uploaded += 1;
                    continue;
                }
                match loader() {
                    Ok(mut layer) => match layer.offload_to_gpu(ctx) {
                        Ok(true) => {
                            *guard = Some((ctx.id(), Arc::new(layer)));
                            uploaded += 1;
                        }
                        Ok(false) => {
                            eprintln!(
                                "[nncoss] 第 {idx} 层含不支持整块显存驻留的投影，保留主机/磁盘路径"
                            );
                        }
                        Err(err) => {
                            eprintln!(
                                "[nncoss] 第 {idx} 层显存卸载中止（已卸载 {uploaded} 层），其余层回退磁盘流式：{err}"
                            );
                            break;
                        }
                    },
                    Err(err) => {
                        eprintln!("[nncoss] 第 {idx} 层读取失败，跳过显存卸载：{err}");
                        break;
                    }
                }
            }
        }
    }

    /// CPU 主算时交给 GPU 的连续尾层数。整层分页等其它布局沿用原有策略。
    pub fn hybrid_gpu_layers(&self) -> usize {
        if self.expert_cache.is_some()
            && matches!(self.embed_tokens, EmbeddingLookup::DiskPackage { .. })
            && matches!(self.lm_head, LmHead::Resident(_))
            && !self.has_paged_layers
            && self.layers.len() >= 3
        {
            // 输出投影也在 GPU 上，主机保留约六成主干层。
            self.layers.len() * 2 / 5
        } else {
            0
        }
    }

    #[cfg(nncoss_gpu)]
    fn preload_backbone(
        &self,
        ctx: &Arc<nncoss_nn::device::Context>,
        full: bool,
    ) -> Result<(), String> {
        if let LmHead::Resident(head) = &self.lm_head {
            head.preload_gpu(ctx)?;
        }
        let suffix = if full { 0 } else { self.hybrid_gpu_layers() };
        for slot in self.layers.iter().skip(if suffix > 0 {
            self.layers.len() - suffix
        } else {
            0
        }) {
            let LayerSlot::Resident(layer) = slot else {
                continue;
            };
            match &layer.seq_mixer {
                SeqMixer::DeltaNet(dn) => dn.preload_gpu(ctx)?,
                SeqMixer::Qsa(qsa) => qsa.preload_gpu(ctx)?,
                SeqMixer::GatedAttn(_) => {}
            }
            if !full && suffix == 0 {
                continue;
            }
            if let Some(ple) = &layer.ple {
                ple.preload_gpu(ctx)?;
            }
            for residual in [&layer.seq_residual, &layer.ffn_residual] {
                if let Residual::Hyper(hc) = residual {
                    hc.preload_gpu(ctx)?;
                }
            }
            match &layer.ffn {
                Ffn::SparseMoe(moe) => moe.preload_gpu(ctx)?,
                Ffn::Dense(mlp) => mlp.preload_gpu(ctx)?,
            }
        }
        if (full || suffix > 0)
            && let FinalMixer::Hyper(hc) = &self.final_mixer
        {
            hc.preload_gpu(ctx)?;
        }
        ctx.flush().map_err(|err| err.to_string())
    }

    pub fn config(&self) -> &Config {
        &self.summary
    }

    pub fn modular_config(&self) -> &ModularConfig {
        &self.config
    }

    pub fn precision(&self) -> LinearPrecision {
        self.precision
    }

    /// 按需分页专家缓存统计（非分页模型为 `None`）。
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.expert_cache.as_deref().map(PagedExpertCache::stats)
    }

    #[cfg(nncoss_gpu)]
    pub fn grouped_gpu_stats(&self) -> Option<nncoss_nn::layers::GroupedGpuStats> {
        self.expert_cache
            .as_deref()
            .map(PagedExpertCache::grouped_gpu_stats)
    }

    pub fn format_name(&self) -> &str {
        if let Some(ref label) = self.format_label {
            return label.as_str();
        }
        match self.precision {
            LinearPrecision::F32 => "f32",
            LinearPrecision::Bf16 => "bf16",
            LinearPrecision::Q8(_) => "int8",
            LinearPrecision::Q4 => "q4",
        }
    }

    pub fn embedding_into(&self, token: u32, output: &mut [f32]) -> Result<(), String> {
        self.embed_tokens.row_into(token as usize, output)
    }

    /// 创建在指定设备（CPU / GPU / WASM）上的推理会话。
    pub fn session(
        self: &Arc<Self>,
        device: &Device,
        max_context: usize,
    ) -> Result<ModularSession, String> {
        let capacity = if max_context == 0 {
            self.config.max_context
        } else {
            max_context.min(self.config.max_context)
        };
        #[cfg(nncoss_gpu)]
        if device.is_hybrid() {
            for slot in self.layers.iter().rev().take(self.hybrid_gpu_layers()) {
                if let LayerSlot::Resident(layer) = slot
                    && let Ffn::SparseMoe(moe) = &layer.ffn
                {
                    moe.validate_gpu()?;
                }
            }
        }
        let layer_states = self.layers.iter().map(LayerSlot::new_state).collect();
        Ok(ModularSession {
            model: Arc::clone(self),
            device: device.clone(),
            max_context: capacity,
            position: 0,
            compute_logits: true,
            #[cfg(nncoss_gpu)]
            gpu_resident: false,
            device_greedy: false,
            #[cfg(nncoss_gpu)]
            total_order: false,
            selected: None,
            layer_states,
            last_hidden: None,
            hidden_readback: OnceLock::new(),
            last_logits: Vec::new(),
            corrupted: false,
        })
    }
}

enum SeqState {
    DeltaNet(DeltaNetState),
    Qsa(QsaCache),
    GatedAttn(CausalGatedAttnCache),
}

struct LayerState {
    ple: Option<PleState>,
    seq: SeqState,
}

/// 模块化模型的一个上下文会话（支持 CPU / GPU / WASM，维护 DeltaNet 递推态、QSA 压缩缓存与 PLE 卷积态）。
pub struct ModularSession {
    model: Arc<ModularModel>,
    device: Device,
    max_context: usize,
    position: usize,
    compute_logits: bool,
    #[cfg(nncoss_gpu)]
    gpu_resident: bool,
    device_greedy: bool,
    #[cfg(nncoss_gpu)]
    total_order: bool,
    selected: Option<u32>,
    layer_states: Vec<LayerState>,
    last_hidden: Option<Array>,
    hidden_readback: OnceLock<Result<Vec<f32>, String>>,
    last_logits: Vec<f32>,
    /// 若某次前向在层中途出错，DeltaNet/QSA/PLE 状态可能处于半更新态；需 `reset()` 后再继续。
    corrupted: bool,
}

impl ModularSession {
    pub fn is_gpu(&self) -> bool {
        self.device.is_gpu()
    }

    pub fn is_hybrid(&self) -> bool {
        self.device.is_hybrid()
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn capacity(&self) -> usize {
        self.max_context
    }

    /// For a paged expert model, keep activations, embedding math and the
    /// recurrent state on the GPU. The host still serves pages by row ID.
    #[cfg(nncoss_gpu)]
    pub fn set_gpu_resident(&mut self, enabled: bool) -> Result<(), String> {
        if self.position != 0 || self.corrupted {
            return Err("切换计算设备前请重置会话".into());
        }
        if enabled {
            if !self.device.is_gpu()
                || self.model.has_paged_layers
                || !matches!(self.model.embed_tokens, EmbeddingLookup::DiskPackage { .. })
                || !matches!(self.model.lm_head, LmHead::Resident(_))
                || self.model.logit_scale != 1.0
                || self.model.final_logit_softcap.is_some()
            {
                return Err("当前设备、嵌入或输出层不支持全 GPU 计算".into());
            }
            for slot in &self.model.layers {
                let LayerSlot::Resident(layer) = slot else {
                    return Err("不支持层级换页".into());
                };
                if let Ffn::SparseMoe(moe) = &layer.ffn {
                    moe.validate_gpu()?;
                }
                if matches!(layer.seq_mixer, SeqMixer::Qsa(_))
                    && !self.device.gpu_context().is_some_and(|c| c.gpu().float64())
                {
                    return Err("GPU 驻留位置编码要求设备支持 shaderFloat64".into());
                }
                if !matches!(layer.seq_mixer, SeqMixer::DeltaNet(_) | SeqMixer::Qsa(_)) {
                    return Err("当前序列层没有驻留实现".into());
                }
            }
        }
        self.gpu_resident = enabled;
        if !enabled {
            self.device_greedy = false;
        }
        Ok(())
    }

    /// Avoid a vocabulary-sized readback when the caller only needs argmax.
    /// When enabled, consume selected_token() instead of last_logits().
    #[cfg(nncoss_gpu)]
    pub fn set_device_greedy(&mut self, enabled: bool) -> Result<(), String> {
        if enabled && !self.gpu_resident {
            return Err("设备选词需要 GPU 驻留会话".into());
        }
        self.device_greedy = enabled;
        self.total_order = false;
        self.selected = None;
        Ok(())
    }

    /// Historical benchmark mode uses max_by(total_cmp), including its tie rule.
    #[cfg(nncoss_gpu)]
    pub fn set_device_argmax_total(&mut self) -> Result<(), String> {
        self.set_device_greedy(true)?;
        self.total_order = true;
        Ok(())
    }

    pub fn selected_token(&self) -> Option<u32> {
        if self.corrupted { None } else { self.selected }
    }

    pub fn set_compute_logits(&mut self, enabled: bool) {
        self.compute_logits = enabled;
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.corrupted = false;
        self.last_hidden = None;
        self.hidden_readback.take();
        self.selected = None;
        self.last_logits.clear();
        for state in &mut self.layer_states {
            if let Some(ple) = state.ple.as_mut() {
                ple.reset();
            }
            match &mut state.seq {
                SeqState::DeltaNet(dn) => dn.reset(),
                SeqState::Qsa(qsa) => qsa.reset(),
                SeqState::GatedAttn(ga) => ga.reset(),
            }
        }
    }

    pub fn last_logits(&self) -> Result<&[f32], String> {
        if self.corrupted {
            return Err("会话已损坏，请先 reset()".into());
        }
        if self.last_logits.is_empty() {
            return Err("当前会话尚未生成 logits".into());
        }
        Ok(&self.last_logits)
    }

    pub fn hidden_state(&self) -> Result<&[f32], String> {
        if self.corrupted {
            return Err("会话已损坏，请先 reset()".into());
        }
        match self
            .last_hidden
            .as_ref()
            .ok_or("当前会话尚未生成隐藏状态")?
        {
            Array::Host(values) => Ok(values),
            #[cfg(nncoss_gpu)]
            value @ Array::Gpu(_) => self
                .hidden_readback
                .get_or_init(|| value.to_vec())
                .as_deref()
                .map_err(Clone::clone),
        }
    }

    /// 批处理 prefill，只对最后一个 token 计算 `lm_head` logits（避免对长提示全词表冗余投影）。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        let _ = self.forward_tokens(tokens, false)?;
        Ok(())
    }

    /// 批处理 prefill 并返回全部 `tokens.len()` 个位置的 logits（`[T][vocab]`），用于数值对拍。
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_tokens(tokens, true)
    }

    /// 单步增量解码。
    pub fn decode(&mut self, token: u32) -> Result<(), String> {
        let _ = self.forward_tokens(&[token], false)?;
        Ok(())
    }

    /// 直接以嵌入向量 prefill（不含 PLE 层的模型可用）。
    pub fn prefill_embeddings(&mut self, embeddings: &[f32]) -> Result<(), String> {
        if !self.model.config.ple_layer_ids.is_empty() {
            return Err("含 PLE 层的模型需要 token id，暂不支持仅传嵌入向量".into());
        }
        let hidden = self.model.config.hidden_size;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(hidden) {
            return Err("嵌入向量长度与 hidden_size 不符".into());
        }
        let seq_len = embeddings.len() / hidden;
        #[cfg(nncoss_gpu)]
        if self.gpu_resident {
            let input = self.device.array(embeddings.to_vec())?;
            nncoss_nn::device::with_resident_dispatch(|| {
                self.forward_hidden(input, None, seq_len, false)
            })?;
            return Ok(());
        }
        self.forward_hidden(Array::Host(embeddings.to_vec()), None, seq_len, false)?;
        Ok(())
    }

    pub fn decode_embedding(&mut self, embedding: &[f32]) -> Result<(), String> {
        self.prefill_embeddings(embedding)
    }

    fn forward_tokens(&mut self, tokens: &[u32], all_logits: bool) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("输入 token 序列不能为空".into());
        }
        if self.corrupted {
            return Err("会话上次前向在层中途失败，内部状态可能不一致，请先 reset() 后重试".into());
        }
        if tokens.len() > self.max_context.saturating_sub(self.position) {
            return Err(format!(
                "上下文超出上限：当前 {} + 新增 {} > 最大 {}",
                self.position,
                tokens.len(),
                self.max_context
            ));
        }
        let cfg = &self.model.config;
        #[cfg(nncoss_gpu)]
        if self.gpu_resident {
            let rows: Vec<_> = tokens.iter().map(|&x| x as usize).collect();
            if rows.iter().any(|&row| row >= cfg.vocab_size) {
                return Err("token 超出词表范围".into());
            }
            let EmbeddingLookup::DiskPackage {
                package,
                group,
                tensor,
            } = &self.model.embed_tokens
            else {
                return Err("嵌入表不支持设备取行".into());
            };
            let ctx = self.device.gpu_context().ok_or("GPU 上下文不可用")?;
            let embeds = package.read_quant_rows_gpu(group, tensor, &rows, 1.0, ctx)?;
            return nncoss_nn::device::with_resident_dispatch(|| {
                self.forward_hidden(Array::Gpu(embeds), Some(tokens), tokens.len(), all_logits)
            });
        }
        let mut embeds = vec![0.0f32; tokens.len() * cfg.hidden_size];
        for (idx, &token) in tokens.iter().enumerate() {
            if token as usize >= cfg.vocab_size {
                return Err(format!(
                    "token {token} 超出词表范围（vocab_size={}）",
                    cfg.vocab_size
                ));
            }
            self.model.embed_tokens.row_into(
                token as usize,
                &mut embeds[idx * cfg.hidden_size..(idx + 1) * cfg.hidden_size],
            )?;
        }
        self.forward_hidden(Array::Host(embeds), Some(tokens), tokens.len(), all_logits)
    }

    fn forward_hidden(
        &mut self,
        embeds: Array,
        token_ids: Option<&[u32]>,
        seq_len: usize,
        all_logits: bool,
    ) -> Result<Vec<f32>, String> {
        if seq_len > self.max_context.saturating_sub(self.position) {
            return Err(format!(
                "上下文超出上限：当前 {} + 新增 {seq_len} > 最大 {}",
                self.position, self.max_context
            ));
        }
        if self.corrupted {
            return Err("会话上次前向在层中途失败，内部状态可能不一致，请先 reset() 后重试".into());
        }
        let cfg = &self.model.config;
        let h = cfg.hidden_size;

        let prof = profile_enabled();
        let t_all = if prof { Some(Stopwatch::start()) } else { None };
        let stats_before = if prof {
            self.model.expert_cache_stats()
        } else {
            None
        };
        let (mut ns_ple, mut ns_seq, mut ns_dn, mut ns_qsa, mut ns_ffn, mut ns_final, mut ns_head) =
            (0u128, 0u128, 0u128, 0u128, 0u128, 0u128, 0u128);

        // 初始隐藏状态：多流复制 hc_count 份，否则保持 [T][H]。
        let paged_model = self.model.has_paged_layers;
        let host_stream_on_gpu = self.device.is_gpu() && paged_model;
        // GPU-primary mode uses CPU embedding, input normalization, stream
        // expansion and sampling. Both GPU modes retain the entire backbone.
        let initial = if let Some(norm) = self.model.embed_norm.as_ref() {
            norm.run(embeds)?
        } else {
            embeds
        };
        let initial = if cfg.hc_count > 1 {
            match initial {
                Array::Host(data) => {
                    Array::Host(HyperConnection::expand_streams(&data, cfg.hc_count, h))
                }
                #[cfg(nncoss_gpu)]
                Array::Gpu(_) => HyperConnection::expand_device(&initial, cfg.hc_count, h)?,
            }
        } else {
            initial
        };
        let mut hidden = if host_stream_on_gpu || !self.device.is_gpu() {
            initial
        } else {
            initial.on(&self.device)?
        };
        // Native paged experts can move with the whole suffix. Other layouts
        // keep the existing per-mixer policy.
        #[cfg(nncoss_gpu)]
        let hybrid_device = self.device.hybrid_gpu().map(|ctx| Device::Gpu(ctx.clone()));
        #[cfg(nncoss_gpu)]
        let partition = if self.device.is_hybrid() {
            std::num::NonZeroUsize::new(self.model.hybrid_gpu_layers())
        } else {
            None
        };
        #[cfg(nncoss_gpu)]
        let attention_device = hybrid_device
            .as_ref()
            .filter(|_| self.model.expert_cache.is_some() && !paged_model && partition.is_none());
        self.corrupted = true;
        for (idx, (slot, state)) in self
            .model
            .layers
            .iter()
            .zip(self.layer_states.iter_mut())
            .enumerate()
        {
            let (layer, layer_on_gpu) = slot
                .acquire(&self.device)
                .map_err(|err| format!("第 {idx} 层载入失败：{err}"))?;
            let mixer_device = if paged_model {
                if layer_on_gpu {
                    // Offloaded projections may have released the host copy.
                    #[cfg(nncoss_gpu)]
                    let target = hybrid_device.as_ref().unwrap_or(&self.device);
                    #[cfg(not(nncoss_gpu))]
                    let target = &self.device;
                    target
                } else {
                    &Device::Cpu
                }
            } else {
                &self.device
            };

            // 在首个卸载层的 PLE 和残差之前迁移主干激活。
            #[cfg(nncoss_gpu)]
            let mixer_device = if let (Some(n), Some(gpu)) = (partition, hybrid_device.as_ref()) {
                let start = self.model.layers.len() - n.get();
                if idx == start {
                    hidden = hidden.on(gpu)?;
                }
                if idx >= start { gpu } else { &Device::Cpu }
            } else {
                mixer_device
            };
            if let (Some(ple), Some(ple_state)) = (&layer.ple, state.ple.as_mut()) {
                let t0 = if prof { Some(Stopwatch::start()) } else { None };
                let ids = token_ids.ok_or_else(|| "PLE 层需要 token id".to_string())?;
                let delta = ple.run(&hidden, ids, ple_state)?;
                hidden = hidden.add(&delta)?;
                if let Some(t0) = t0 {
                    ns_ple += t0.elapsed().as_nanos();
                }
            }

            // 2. 序列混合子层（DeltaNet / QSA / GatedAttn）+ 残差
            let t_seq0 = if prof { Some(Stopwatch::start()) } else { None };
            let is_dn = matches!(layer.seq_mixer, SeqMixer::DeltaNet(_));
            #[cfg(nncoss_gpu)]
            let sequence_device = attention_device.unwrap_or(mixer_device);
            #[cfg(not(nncoss_gpu))]
            let sequence_device = mixer_device;
            hidden = run_sublayer(&layer.seq_residual, hidden, |sub_in| {
                let t_mix = if prof { Some(Stopwatch::start()) } else { None };
                let out = match (&layer.seq_mixer, &mut state.seq) {
                    (SeqMixer::DeltaNet(dn), SeqState::DeltaNet(dn_state)) => {
                        dn.run_on(&sub_in, dn_state, sequence_device)
                    }
                    (SeqMixer::Qsa(qsa), SeqState::Qsa(qsa_cache)) => {
                        if sequence_device.is_gpu()
                            && matches!(sub_in, Array::Host(_))
                            && self.device.is_hybrid()
                        {
                            let x = sub_in.on(sequence_device)?;
                            qsa.run_on(&x, &self.model.rope, qsa_cache, sequence_device)?
                                .on(&Device::Cpu)
                        } else {
                            qsa.run_on(&sub_in, &self.model.rope, qsa_cache, sequence_device)
                        }
                    }
                    (SeqMixer::GatedAttn(ga), SeqState::GatedAttn(ga_cache)) => {
                        ga.run_on(&sub_in, ga_cache, mixer_device)
                    }
                    _ => unreachable!("层类型与状态类型始终匹配"),
                };
                if let Some(t_mix) = t_mix {
                    if is_dn {
                        ns_dn += t_mix.elapsed().as_nanos();
                    } else {
                        ns_qsa += t_mix.elapsed().as_nanos();
                    }
                }
                out
            })?;
            if let Some(t_seq0) = t_seq0 {
                ns_seq += t_seq0.elapsed().as_nanos();
            }

            // 3. 前馈子层（SparseMoE / Dense MLP）+ 残差
            let t_ffn0 = if prof { Some(Stopwatch::start()) } else { None };
            hidden = run_sublayer(&layer.ffn_residual, hidden, |sub_in| match &layer.ffn {
                Ffn::SparseMoe(moe) => {
                    #[cfg(nncoss_gpu)]
                    if let Some(layers) = partition
                        && mixer_device.is_gpu()
                    {
                        return moe.run_gpu_partition(&sub_in, layers);
                    }
                    moe.run_on(&sub_in, mixer_device)
                }
                Ffn::Dense(mlp) if paged_model && layer_on_gpu => {
                    let gpu_in = sub_in.on(mixer_device)?;
                    let gpu_out = mlp.run(&gpu_in)?;
                    Ok(Array::Host(gpu_out.into_vec()?))
                }
                Ffn::Dense(mlp) => mlp.run(&sub_in),
            })?;
            if let Some(t_ffn0) = t_ffn0 {
                ns_ffn += t_ffn0.elapsed().as_nanos();
            }
        }

        // 4. 最终汇聚（HyperConnection mixer 或标准 RmsNorm）
        let t_fin0 = if prof { Some(Stopwatch::start()) } else { None };
        let final_hidden = match &self.model.final_mixer {
            #[cfg(nncoss_gpu)]
            FinalMixer::Hyper(hc) if matches!(hidden, Array::Gpu(_)) => hc.mix_device(&hidden)?.0,
            FinalMixer::Hyper(hc) => hc.mix(&hidden)?.0,
            FinalMixer::Norm(norm) => norm.run(hidden)?,
        };
        if let Some(t_fin0) = t_fin0 {
            ns_final += t_fin0.elapsed().as_nanos();
        }

        let last_offset = (seq_len - 1) * h;
        let last_slice = final_hidden.slice(last_offset, h)?;
        self.hidden_readback.take();
        self.selected = None;

        let t_head0 = if prof { Some(Stopwatch::start()) } else { None };
        let scale = self.model.logit_scale;
        let softcap = self.model.final_logit_softcap;
        let result = if all_logits {
            let mut logits = self.model.lm_head.forward_all(&final_hidden)?;
            apply_logit_post(&mut logits, scale, softcap);
            let vocab = cfg.vocab_size;
            self.last_logits = logits[(seq_len - 1) * vocab..].to_vec();
            Ok(logits)
        } else if self.compute_logits && self.device_greedy {
            #[cfg(nncoss_gpu)]
            {
                let LmHead::Resident(linear) = &self.model.lm_head else {
                    return Err("需要驻留输出层".into());
                };
                let Array::Gpu(logits) = linear.run(&last_slice)? else {
                    return Err("输出层意外回退".into());
                };
                let choice = logits
                    .context()
                    .compute(
                        nncoss_gpu::NNCOSS_GREEDY,
                        &[&logits],
                        1,
                        &[cfg.vocab_size as u32, u32::from(self.total_order)],
                        [1, 1, 1],
                    )
                    .map_err(|e| e.to_string())?;
                let id = choice.download().map_err(|e| e.to_string())?[0].to_bits();
                if id as usize >= cfg.vocab_size {
                    return Err("GPU 输出含非有限值".into());
                }
                self.selected = Some(id);
                self.last_logits.clear();
                Ok(Vec::new())
            }
            #[cfg(not(nncoss_gpu))]
            {
                return Err("当前平台没有 GPU".into());
            }
        } else if self.compute_logits {
            let mut logits = self.model.lm_head.forward_last(
                match &last_slice {
                    Array::Host(data) => data,
                    #[cfg(nncoss_gpu)]
                    Array::Gpu(_) if matches!(self.model.lm_head, LmHead::DiskGguf { .. }) => self
                        .hidden_readback
                        .get_or_init(|| last_slice.to_vec())
                        .as_deref()
                        .map_err(Clone::clone)?,
                    #[cfg(nncoss_gpu)]
                    Array::Gpu(_) => &[],
                },
                &last_slice,
                &self.device,
                host_stream_on_gpu,
                !paged_model,
            )?;
            apply_logit_post(&mut logits, scale, softcap);
            self.last_logits = logits;
            Ok(Vec::new())
        } else {
            self.last_logits.clear();
            Ok(Vec::new())
        };
        self.last_hidden = Some(last_slice);
        self.position += seq_len;
        self.corrupted = false;
        if let Some(t_head0) = t_head0 {
            ns_head += t_head0.elapsed().as_nanos();
        }
        if let Some(t_all) = t_all {
            let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            let hc_seq_ms = ns_seq.saturating_sub(ns_dn + ns_qsa) as f64 / 1e6;
            let cache_str = match (stats_before, self.model.expert_cache_stats()) {
                (Some(b), Some(a)) => format!(
                    " cache(+hit={},+miss={},+evict={},entries={})",
                    a.hits.saturating_sub(b.hits),
                    a.misses.saturating_sub(b.misses),
                    a.evictions.saturating_sub(b.evictions),
                    a.entries
                ),
                _ => String::new(),
            };
            eprintln!(
                "[nncoss-profile] pos={} seq={} total={:.2}ms | ple={:.2} hc_seq={:.2} dn={:.2} qsa={:.2} ffn+hc={:.2} final={:.2} head={:.2}{}",
                self.position,
                seq_len,
                total_ms,
                ns_ple as f64 / 1e6,
                hc_seq_ms,
                ns_dn as f64 / 1e6,
                ns_qsa as f64 / 1e6,
                ns_ffn as f64 / 1e6,
                ns_final as f64 / 1e6,
                ns_head as f64 / 1e6,
                cache_str,
            );
        }
        result
    }
}

fn run_sublayer(
    residual: &Residual,
    hidden: Array,
    body: impl FnOnce(Array) -> Result<Array, String>,
) -> Result<Array, String> {
    match residual {
        Residual::Hyper(hc) => {
            #[cfg(nncoss_gpu)]
            if matches!(hidden, Array::Gpu(_)) {
                let (mixed, inj) = hc.mix_device(&hidden)?;
                let out = body(mixed)?;
                return hc.combine_device(&hidden, &out, &inj.ok_or("子层缺少注回权重")?);
            }
            let (mixed, inj) = hc.mix(&hidden)?;
            let out = body(mixed)?;
            let inj = inj.ok_or_else(|| "子层 HyperConnection 缺少注回权重".to_string())?;
            hc.combine(&hidden, &out, &inj)
        }
        Residual::PreNorm { pre, post } => {
            let normed = pre.run(hidden.clone())?;
            let mut out = body(normed)?;
            if let Some(post_norm) = post {
                out = post_norm.run(out)?;
            }
            hidden.add(&out)
        }
    }
}

fn apply_logit_post(logits: &mut [f32], scale: f32, softcap: Option<f32>) {
    if (scale - 1.0).abs() > 0.0 {
        for v in logits.iter_mut() {
            *v *= scale;
        }
    }
    if let Some(cap) = softcap
        && cap > 0.0
    {
        let inv = 1.0 / cap;
        for v in logits.iter_mut() {
            *v = cap * (*v * inv).tanh();
        }
    }
}
