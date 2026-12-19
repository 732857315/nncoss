//! 统一纯 Rust GGUF 加载器（直通 `nncoss-llm` 唯一 [`Decoder`] 引擎，无平行后端）。
//!
//! 覆盖两类 GGUF 模型：
//! 1. **混合／MoE 架构**（`qwen4exp` / `qwen4moe`，如 `Qwen4-35B-A3B` 与 REAP 剪枝变体）：
//!    - 组装为 [`ModularModel`]（`HyperConnection` + `GatedDeltaNet` + `QsaAttention` +
//!      `SparseMoe` + `NgramPle`）；
//!    - `F32`/`BF16`/`Q8_0` 权重自动无损转为 `Weight::{F32,BF16,Q8}` 以命中 AVX2 / WASM SIMD128 / Vulkan GPU 内核；
//!    - 3D 专家（`Q4_K` 等）走 [`PagedQuantExperts`] + 跨层共享有界 LRU 缓存（默认 2 GiB，可用
//!      `NNCOSS_EXPERT_CACHE_MB` 调整），20B 级 PLE 表走 [`GgufNgramTable`] 零常驻内存按行直读，
//!      独立 `token_embd.weight` 走磁盘按行直读，使 35B-A3B（56.8B 总参）可在 16 GiB 内存主机运行；
//!    - 自动跳过末尾 MTP 草稿层（`blk.{num_layers..block_count}`）。
//! 2. **标准稠密架构**（`llama` / `qwen2` / `qwen3` / `mistral`）：
//!    - 组装为 [`Model`]，直接复用 `nncoss-llm` 稠密执行路径（支持混合 K-Quant 与 `Q8_0` GPU 加速）。

use std::sync::Arc;

use nncoss_core::dense::Config;
pub use nncoss_core::gguf::discover_gguf_shards;
use nncoss_core::gguf::{GgmlType, Gguf, GgufMatrix};
use nncoss_core::{RopeMode, Weight};
use nncoss_nn::layers::{
    Activation, CausalDepthwiseConv1d, CausalGatedAttention, CausalGatedAttnConfig, DeltaNetConfig,
    GatedDeltaNet, GgufNgramTable, GroupedRmsNorm, HeadGrouping, HyperConnection, Linear,
    LinearPrecision, Mlp, NgramPle, PagedExpertCache, PagedQuantExperts, PartialRope, PleConfig,
    QsaAttention, QsaConfig, QsaIndexer, RmsNorm, RmsNormGated, SparseMoe,
};

use crate::decoder::Decoder;
use crate::model::{LayerWeights, Model};
use crate::modular::{
    EmbeddingLookup, Ffn, FinalMixer, LayerKind, LayerSlot, LmHead, ModularConfig, ModularLayer,
    ModularModel, ModularParts, Residual, SeqMixer, SeqStateSpec,
};
use crate::sparse::ColumnWeights;

/// 从已打开的 [`Gguf`] 加载统一 [`Decoder`]（自动分派 `qwen4exp`/`qwen4moe`、`muse-glimmer` 与标准稠密架构）。
pub fn load_gguf_decoder(gguf: Arc<Gguf>) -> Result<Decoder, String> {
    let budget = if matches!(gguf.architecture(), Some("muse-glimmer")) {
        env_layer_cache_budget()
    } else {
        env_expert_cache_budget()
    };
    load_gguf_decoder_with_budget(gguf, budget)
}

/// 同 [`load_gguf_decoder`]，允许显式指定 MoE 专家页缓存或超大稠密层缓存的字节上限。
pub fn load_gguf_decoder_with_budget(
    gguf: Arc<Gguf>,
    expert_cache_budget: usize,
) -> Result<Decoder, String> {
    let arch = gguf
        .architecture()
        .ok_or_else(|| {
            format!(
                "GGUF {} 缺少 general.architecture 元数据",
                gguf.path().display()
            )
        })?
        .to_string();
    match arch.as_str() {
        "qwen4exp" | "qwen4moe" => {
            let model = load_qwen4_gguf(gguf, &arch, expert_cache_budget)?;
            Ok(Decoder::from(model))
        }
        "muse-glimmer" => {
            let model = load_modular_dense_gguf(gguf, &arch, expert_cache_budget)?;
            Ok(Decoder::from(model))
        }
        "llama" | "qwen2" | "qwen3" | "mistral" => {
            let model = load_dense_gguf(&gguf, &arch)?;
            Ok(Decoder::from(model))
        }
        other => Err(format!(
            "GGUF {} 的架构 {other} 暂不支持（支持：qwen4exp、qwen4moe、muse-glimmer、llama、qwen2、qwen3、mistral）",
            gguf.path().display()
        )),
    }
}

/// 仅从 GGUF 头部解析摘要 [`Config`]（不读取权重数据，毫秒级返回）。
pub fn inspect_gguf_config(gguf: &Gguf) -> Result<Config, String> {
    let arch = gguf.architecture().ok_or_else(|| {
        format!(
            "GGUF {} 缺少 general.architecture 元数据",
            gguf.path().display()
        )
    })?;
    match arch {
        "qwen4exp" | "qwen4moe" => {
            let parsed = parse_qwen4_config(gguf, arch)?;
            Ok(parsed.modular.summary_config(LinearPrecision::Q4))
        }
        "muse-glimmer" => {
            let parsed = parse_modular_dense_config(gguf, arch)?;
            Ok(parsed.modular.summary_config(LinearPrecision::Q4))
        }
        _ => parse_dense_config(gguf, arch),
    }
}

/// 当 GGUF 显式声明 `tokenizer.ggml.add_bos_token` 为真时返回 `bos_token_id`。
pub fn gguf_bos_id_if_requested(gguf: &Gguf) -> Option<u32> {
    let add_bos = gguf
        .meta("tokenizer.ggml.add_bos_token")
        .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|n| n != 0)))
        .unwrap_or(false);
    if !add_bos {
        return None;
    }
    gguf.meta("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
}

/// 从 GGUF 元数据提取生成停止用的 EOS / EOT token 列表。
pub fn gguf_eos_ids(gguf: &Gguf) -> Vec<u32> {
    let mut ids = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = gguf
            .meta(key)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

pub(crate) fn env_expert_cache_budget() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(raw) = std::env::var("NNCOSS_EXPERT_CACHE_MB")
        && let Ok(mb) = raw.trim().parse::<usize>()
    {
        return mb.saturating_mul(1024 * 1024);
    }
    #[cfg(target_arch = "wasm32")]
    {
        // wasm32 线性地址空间仅 4 GiB，默认把分页专家缓存限制在 256 MiB 以免耗尽内存。
        256 * 1024 * 1024
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        PagedExpertCache::DEFAULT_BUDGET_BYTES
    }
}

fn env_layer_cache_budget() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(raw) = std::env::var("NNCOSS_LAYER_CACHE_MB")
        && let Ok(mb) = raw.trim().parse::<usize>()
    {
        return mb.saturating_mul(1024 * 1024);
    }
    env_expert_cache_budget()
}

fn env_gpu_layers() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(raw) = std::env::var("NNCOSS_GPU_LAYERS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return n;
    }
    0
}

// ============================================================================
// 通用 GGUF 权重读取辅助
// ============================================================================

fn gguf_linear(
    gguf: &Gguf,
    weight_name: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let (weight, rows, cols) = gguf.read_weight(weight_name)?;
    if (rows, cols) != (expected_out, expected_in) {
        return Err(format!(
            "GGUF 张量 {weight_name} 形状 {rows}×{cols} 与期望 {expected_out}×{expected_in} 不符"
        ));
    }
    let bias = weight_name
        .strip_suffix(".weight")
        .map(|stem| format!("{stem}.bias"))
        .filter(|name| gguf.contains(name))
        .map(|name| gguf.read_tensor_f32(&name))
        .transpose()?;
    Linear::from_weight(weight, bias, rows, cols)
}

fn gguf_linear_rows(
    gguf: &Gguf,
    weight_name: &str,
    row_start: usize,
    row_count: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let (weight, rows, cols) = gguf.read_weight_rows(weight_name, row_start, row_count)?;
    if (rows, cols) != (row_count, expected_in) {
        return Err(format!(
            "GGUF 切片 {weight_name}[{row_start}..{}] 形状 {rows}×{cols} 与期望 {row_count}×{expected_in} 不符",
            row_start + row_count
        ));
    }
    Linear::from_weight(weight, None, rows, cols)
}

fn gguf_linear_concat(
    gguf: &Gguf,
    first_name: &str,
    second_name: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let a = gguf.read_matrix(first_name)?;
    let b = gguf.read_matrix(second_name)?;
    if a.columns != expected_in || b.columns != expected_in || a.rows + b.rows != expected_out {
        return Err(format!(
            "拼接 {first_name}({}×{}) + {second_name}({}×{}) 与期望 {expected_out}×{expected_in} 不符",
            a.rows, a.columns, b.rows, b.columns
        ));
    }
    let weight = if a.ty == b.ty {
        GgufMatrix::concat_rows(&a, &b)?.into_optimal_weight()?
    } else {
        let mut combined = a.into_f32();
        combined.extend_from_slice(&b.into_f32());
        Weight::F32(combined)
    };
    Linear::from_weight(weight, None, expected_out, expected_in)
}

fn gguf_checked_vec(gguf: &Gguf, name: &str, expected: usize) -> Result<Vec<f32>, String> {
    let data = gguf.read_tensor_f32(name)?;
    if data.len() != expected {
        return Err(format!(
            "GGUF 张量 {name} 元素数 {} 与期望 {expected} 不符",
            data.len()
        ));
    }
    Ok(data)
}

// ============================================================================
// 1. Qwen4-MoE (`qwen4exp` / `qwen4moe`) 加载器
// ============================================================================

pub(crate) struct ParsedQwen4 {
    pub(crate) modular: ModularConfig,
    pub(crate) hc_low_rank: usize,
    pub(crate) shared_intermediate: usize,
    pub(crate) ple_layers_0based: Vec<usize>,
    pub(crate) ple_eos: u32,
    pub(crate) ple_multipliers: Option<Vec<i64>>,
    pub(crate) ple_head_offsets: Option<Vec<usize>>,
    pub(crate) ple_head_vocab_sizes: Option<Vec<usize>>,
}

pub(crate) fn parse_qwen4_config(gguf: &Gguf, arch: &str) -> Result<ParsedQwen4, String> {
    let k = |suffix: &str| format!("{arch}.{suffix}");
    let block_count_all = gguf.meta_usize(&k("block_count"))?;
    let nextn = gguf
        .meta(&k("nextn_predict_layers"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let num_layers = block_count_all
        .checked_sub(nextn)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("block_count={block_count_all} 与 nextn={nextn} 无效"))?;

    let hidden_size = gguf.meta_usize(&k("embedding_length"))?;
    let emb_info = gguf.tensor_info("token_embd.weight")?;
    let [emb_cols, vocab_size] = emb_info.dims[..] else {
        return Err(format!(
            "token_embd.weight 形状 {:?} 不是二维",
            emb_info.dims
        ));
    };
    if emb_cols != hidden_size {
        return Err(format!(
            "token_embd.weight 列宽 {emb_cols} 与 embedding_length={hidden_size} 不符"
        ));
    }

    let num_heads = gguf.meta_usize(&k("attention.head_count"))?;
    let num_kv_heads = gguf
        .meta(&k("attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or(num_heads);
    let head_dim = gguf
        .meta(&k("attention.key_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size / num_heads.max(1));
    let max_context = gguf
        .meta(&k("context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(32_768);
    let rms_norm_eps = gguf
        .meta(&k("attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-6);
    let rope_theta = gguf
        .meta(&k("rope.freq_base"))
        .and_then(|v| v.as_f64())
        .unwrap_or(10_000_000.0);
    let rotary_dim = gguf
        .meta(&k("rope.dimension_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(head_dim);
    let partial_rotary_factor = rotary_dim as f64 / head_dim.max(1) as f64;

    let hc_count = gguf
        .meta(&k("hyper_connection.count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(1);
    let hc_low_rank = gguf
        .meta(&k("hyper_connection.low_rank"))
        .and_then(|v| v.as_usize())
        .unwrap_or(256);

    let layer_types: Vec<LayerKind> = if let Some(flags) = gguf
        .meta(&k("attention.recurrent_layers"))
        .and_then(|v| v.as_bool_vec())
    {
        if flags.len() < num_layers {
            return Err(format!(
                "attention.recurrent_layers 长度 {} 小于主干层数 {num_layers}",
                flags.len()
            ));
        }
        flags[..num_layers]
            .iter()
            .map(|&is_recr| {
                if is_recr {
                    LayerKind::LinearAttention
                } else {
                    LayerKind::FullAttention
                }
            })
            .collect()
    } else {
        let interval = gguf
            .meta(&k("full_attention_interval"))
            .and_then(|v| v.as_usize())
            .unwrap_or(4)
            .max(1);
        (0..num_layers)
            .map(|i| {
                if (i + 1) % interval == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect()
    };

    let has_linear = layer_types.contains(&LayerKind::LinearAttention);
    let has_full = layer_types.contains(&LayerKind::FullAttention);

    let delta_net = if has_linear {
        let head_dim_ssm = gguf.meta_usize(&k("ssm.state_size"))?;
        Some(DeltaNetConfig {
            hidden_size,
            num_k_heads: gguf.meta_usize(&k("ssm.group_count"))?,
            num_v_heads: gguf.meta_usize(&k("ssm.time_step_rank"))?,
            head_k_dim: head_dim_ssm,
            head_v_dim: head_dim_ssm,
            conv_kernel_size: gguf
                .meta(&k("ssm.conv_kernel"))
                .and_then(|v| v.as_usize())
                .unwrap_or(4),
            rms_norm_eps,
            // Qwen4 GDN 输出门控固定为 Sigmoid（与上游 qwen4exp.cpp 逐位一致）
            output_gate: Activation::Sigmoid,
            // 上游 llama.cpp 转换器（_LinearAttentionVReorderBase）将 V 头重排为平铺顺序
            head_grouping: HeadGrouping::Tiled,
        })
    } else {
        None
    };

    let qsa = if has_full {
        let compress_ratio = gguf
            .meta(&k("attention.compress_ratios"))
            .and_then(|v| v.as_usize_vec())
            .and_then(|arr| arr.into_iter().find(|&r| r > 0))
            .unwrap_or(4);
        Some(QsaConfig {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            indexer_n_heads: gguf
                .meta(&k("attention.indexer.head_count"))
                .and_then(|v| v.as_usize())
                .unwrap_or(4),
            indexer_kv_heads: 1,
            indexer_head_dim: gguf
                .meta(&k("attention.indexer.key_length"))
                .and_then(|v| v.as_usize())
                .unwrap_or(128),
            indexer_budget: gguf
                .meta(&k("attention.indexer.top_k"))
                .and_then(|v| v.as_usize())
                .unwrap_or(2048),
            indexer_compress_ratio: compress_ratio,
        })
    } else {
        None
    };

    let num_experts = gguf
        .meta(&k("expert_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let num_experts_per_tok = gguf
        .meta(&k("expert_used_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(1);
    let intermediate_size = gguf
        .meta(&k("expert_feed_forward_length"))
        .or_else(|| gguf.meta(&k("feed_forward_length")))
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size);
    let shared_intermediate = gguf
        .meta(&k("expert_shared_feed_forward_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(intermediate_size);

    let ple_layers_0based = gguf
        .meta(&k("ple.layers"))
        .and_then(|v| v.as_usize_vec())
        .unwrap_or_default();
    let ngram_size = gguf
        .meta(&k("ple.ngram_size"))
        .and_then(|v| v.as_usize())
        .unwrap_or(3);
    let heads_per_ngram = gguf
        .meta(&k("ple.heads_per_ngram"))
        .and_then(|v| v.as_usize())
        .unwrap_or(8);
    let ple_conv_kernel_size = gguf
        .meta(&k("ple.conv_kernel"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4);
    let ple_head_dim = gguf
        .meta(&k("embedding_length_per_layer_input"))
        .and_then(|v| v.as_usize())
        .unwrap_or(128);
    let ple_n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    let ple_embed_dim = if ple_n_heads > 0 {
        ple_n_heads * ple_head_dim
    } else {
        hidden_size
    };
    let eos_token_ids = gguf_eos_ids(gguf);
    let ple_eos = gguf
        .meta(&k("ple.eos_token_id"))
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .or_else(|| eos_token_ids.first().copied())
        .unwrap_or(0);
    let ple_multipliers = gguf
        .meta(&k("ple.layer_multipliers"))
        .and_then(|v| v.as_i64_vec());
    let ple_head_offsets = gguf
        .meta(&k("ple.head_offsets"))
        .and_then(|v| v.as_usize_vec());
    let ple_head_vocab_sizes = gguf
        .meta(&k("ple.head_vocab_sizes"))
        .and_then(|v| v.as_usize_vec());

    let tie_word_embeddings = !gguf.contains("output.weight");
    let ple_layer_ids: Vec<usize> = ple_layers_0based.iter().map(|&id| id + 1).collect();

    let modular = ModularConfig {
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
        norm_topk_prob: true,
        ple_layer_ids,
        ple_embed_dim,
        ple_conv_kernel_size,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base: 10_000_000,
        seed: 1234,
        eos_token_ids,
        native_bf16: false,
    };

    Ok(ParsedQwen4 {
        modular,
        hc_low_rank,
        shared_intermediate,
        ple_layers_0based,
        ple_eos,
        ple_multipliers,
        ple_head_offsets,
        ple_head_vocab_sizes,
    })
}

fn load_hc_gguf(
    gguf: &Gguf,
    prefix: &str,
    hc_count: usize,
    hidden_size: usize,
    low_rank: usize,
    eps: f32,
    use_combine: bool,
) -> Result<HyperConnection, String> {
    let hc_hidden = hc_count * hidden_size;
    // GGUF 已在转换阶段把零中心权重折叠为 (1 + w)，直接用标准 GroupedRmsNorm::new。
    let norm_w = gguf_checked_vec(gguf, &format!("{prefix}_norm.weight"), hc_hidden)?;
    let hc_norm = GroupedRmsNorm::new(norm_w, hidden_size, eps)?;

    let merged_name = format!("{prefix}_down_inject.weight");
    let (down, inject) = if use_combine && gguf.contains(&merged_name) {
        let down = gguf_linear_rows(gguf, &merged_name, 0, low_rank, hc_hidden)?;
        let inject = gguf_linear_rows(gguf, &merged_name, low_rank, hc_count, hc_hidden)?;
        (down, Some(inject))
    } else {
        let down = gguf_linear(gguf, &format!("{prefix}_down.weight"), low_rank, hc_hidden)?;
        let inject = if use_combine {
            Some(gguf_linear(
                gguf,
                &format!("{prefix}_inject.weight"),
                hc_count,
                hc_hidden,
            )?)
        } else {
            None
        };
        (down, inject)
    };
    let up = gguf_linear(gguf, &format!("{prefix}_up.weight"), hc_hidden, low_rank)?;
    HyperConnection::new(hc_count, hidden_size, hc_norm, down, up, inject)
}

fn load_deltanet_gguf(
    gguf: &Gguf,
    blk: &str,
    cfg: DeltaNetConfig,
) -> Result<GatedDeltaNet, String> {
    let key_dim = cfg.num_k_heads * cfg.head_k_dim;
    let value_dim = cfg.num_v_heads * cfg.head_v_dim;
    let conv_dim = key_dim * 2 + value_dim;

    let qkvz_name = format!("{blk}.attn_qkv_gate.weight");
    let (in_proj_qkv, in_proj_z) = if gguf.contains(&qkvz_name) {
        (
            gguf_linear_rows(gguf, &qkvz_name, 0, conv_dim, cfg.hidden_size)?,
            gguf_linear_rows(gguf, &qkvz_name, conv_dim, value_dim, cfg.hidden_size)?,
        )
    } else {
        (
            gguf_linear(
                gguf,
                &format!("{blk}.attn_qkv.weight"),
                conv_dim,
                cfg.hidden_size,
            )?,
            gguf_linear(
                gguf,
                &format!("{blk}.attn_gate.weight"),
                value_dim,
                cfg.hidden_size,
            )?,
        )
    };

    let ba_name = format!("{blk}.ssm_beta_alpha.weight");
    let (in_proj_b, in_proj_a) = if gguf.contains(&ba_name) {
        (
            gguf_linear_rows(gguf, &ba_name, 0, cfg.num_v_heads, cfg.hidden_size)?,
            gguf_linear_rows(
                gguf,
                &ba_name,
                cfg.num_v_heads,
                cfg.num_v_heads,
                cfg.hidden_size,
            )?,
        )
    } else {
        (
            gguf_linear(
                gguf,
                &format!("{blk}.ssm_beta.weight"),
                cfg.num_v_heads,
                cfg.hidden_size,
            )?,
            gguf_linear(
                gguf,
                &format!("{blk}.ssm_alpha.weight"),
                cfg.num_v_heads,
                cfg.hidden_size,
            )?,
        )
    };

    let conv_w = gguf_checked_vec(
        gguf,
        &format!("{blk}.ssm_conv1d.weight"),
        conv_dim * cfg.conv_kernel_size,
    )?;
    let conv1d = CausalDepthwiseConv1d::new(
        conv_w,
        None,
        conv_dim,
        cfg.conv_kernel_size,
        1,
        Activation::Silu,
    )?;
    // GGUF 的 ssm_a 已在转换阶段算成 -exp(A_log)
    let neg_exp_a = gguf_checked_vec(gguf, &format!("{blk}.ssm_a"), cfg.num_v_heads)?;
    let dt_bias = gguf_checked_vec(gguf, &format!("{blk}.ssm_dt.bias"), cfg.num_v_heads)?;
    let norm_w = gguf_checked_vec(gguf, &format!("{blk}.ssm_norm.weight"), cfg.head_v_dim)?;
    let norm = RmsNormGated::new(norm_w, cfg.rms_norm_eps, cfg.output_gate)?;
    let out_proj = gguf_linear(
        gguf,
        &format!("{blk}.ssm_out.weight"),
        cfg.hidden_size,
        value_dim,
    )?;

    GatedDeltaNet::from_neg_exp_a(
        cfg,
        in_proj_qkv,
        in_proj_z,
        in_proj_b,
        in_proj_a,
        conv1d,
        neg_exp_a,
        dt_bias,
        norm,
        out_proj,
    )
}

fn load_qsa_gguf(gguf: &Gguf, blk: &str, cfg: QsaConfig) -> Result<QsaAttention, String> {
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let q_proj = gguf_linear(
        gguf,
        &format!("{blk}.attn_q.weight"),
        q_dim * 2,
        cfg.hidden_size,
    )?;
    let k_proj = gguf_linear(
        gguf,
        &format!("{blk}.attn_k.weight"),
        kv_dim,
        cfg.hidden_size,
    )?;
    let v_proj = gguf_linear(
        gguf,
        &format!("{blk}.attn_v.weight"),
        kv_dim,
        cfg.hidden_size,
    )?;
    let o_proj = gguf_linear(
        gguf,
        &format!("{blk}.attn_output.weight"),
        cfg.hidden_size,
        q_dim,
    )?;
    let q_norm = RmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.attn_q_norm.weight"), cfg.head_dim)?,
        cfg.rms_norm_eps,
    )?;
    let k_norm = RmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.attn_k_norm.weight"), cfg.head_dim)?,
        cfg.rms_norm_eps,
    )?;

    let idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let idx_qk = gguf_linear_concat(
        gguf,
        &format!("{blk}.indexer.q_proj.weight"),
        &format!("{blk}.indexer.k_proj.weight"),
        idx_out,
        cfg.hidden_size,
    )?;
    let idx_q_norm = RmsNorm::new(
        gguf_checked_vec(
            gguf,
            &format!("{blk}.indexer.q_norm.weight"),
            cfg.indexer_head_dim,
        )?,
        cfg.rms_norm_eps,
    )?;
    let idx_k_norm = RmsNorm::new(
        gguf_checked_vec(
            gguf,
            &format!("{blk}.indexer.k_norm.weight"),
            cfg.indexer_head_dim,
        )?,
        cfg.rms_norm_eps,
    )?;
    let indexer = QsaIndexer::new(&cfg, idx_qk, idx_q_norm, idx_k_norm)?;
    QsaAttention::new(cfg, q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer)
}

fn load_ple_gguf(
    gguf: &Arc<Gguf>,
    blk: &str,
    parsed: &ParsedQwen4,
    ple_layer_index: usize,
    table: Arc<GgufNgramTable>,
) -> Result<NgramPle, String> {
    let cfg = &parsed.modular;
    let hc_hidden = cfg.hc_count * cfg.hidden_size;
    let ple_cfg = PleConfig {
        hidden_size: cfg.hidden_size,
        hc_count: cfg.hc_count,
        ple_embed_dim: cfg.ple_embed_dim,
        ple_conv_kernel_size: cfg.ple_conv_kernel_size,
        ngram_size: cfg.ngram_size,
        heads_per_ngram: cfg.heads_per_ngram,
        ngram_vocab_size_base: cfg.ngram_vocab_size_base,
        vocab_size: cfg.vocab_size,
        ple_layer_index,
        seed: cfg.seed,
        eos_token_id: parsed.ple_eos,
        rms_norm_eps: cfg.rms_norm_eps,
    };
    let key_proj = gguf_linear(
        gguf,
        &format!("{blk}.ple_key.weight"),
        hc_hidden,
        cfg.ple_embed_dim,
    )?;
    let value_proj = gguf_linear(
        gguf,
        &format!("{blk}.ple_value.weight"),
        cfg.hidden_size,
        cfg.ple_embed_dim,
    )?;
    let norm_key = GroupedRmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.ple_norm_key.weight"), hc_hidden)?,
        cfg.hidden_size,
        cfg.rms_norm_eps,
    )?;
    let norm_query = GroupedRmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.ple_norm_query.weight"), hc_hidden)?,
        cfg.hidden_size,
        cfg.rms_norm_eps,
    )?;
    let norm_conv = GroupedRmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.ple_norm_conv.weight"), hc_hidden)?,
        cfg.hidden_size,
        cfg.rms_norm_eps,
    )?;
    let conv_w = gguf_checked_vec(
        gguf,
        &format!("{blk}.ple_conv1d.weight"),
        hc_hidden * cfg.ple_conv_kernel_size,
    )?;
    let conv1d = CausalDepthwiseConv1d::new(
        conv_w,
        None,
        hc_hidden,
        cfg.ple_conv_kernel_size,
        cfg.ngram_size,
        Activation::Silu,
    )?;

    if let (Some(mults), Some(vocabs), Some(offsets)) = (
        parsed.ple_multipliers.clone(),
        parsed.ple_head_vocab_sizes.clone(),
        parsed.ple_head_offsets.clone(),
    ) {
        NgramPle::with_hash_tables(
            ple_cfg, mults, vocabs, offsets, table, key_proj, value_proj, norm_key, norm_query,
            norm_conv, conv1d,
        )
    } else {
        NgramPle::new(
            ple_cfg, table, key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d,
        )
    }
}

fn load_qwen4_gguf(
    gguf: Arc<Gguf>,
    arch: &str,
    expert_cache_budget: usize,
) -> Result<ModularModel, String> {
    let parsed = parse_qwen4_config(&gguf, arch)?;
    let cfg = &parsed.modular;

    // 独立 output.weight 时，token_embd 仅做按行查表，直接从磁盘按行读（节省 540 MB 内存）。
    let (embed_tokens, lm_head) = if gguf.contains("output.weight") {
        let head = Arc::new(gguf_linear(
            &gguf,
            "output.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?);
        let emb = EmbeddingLookup::DiskGguf {
            gguf: Arc::clone(&gguf),
            tensor: "token_embd.weight".to_string(),
        };
        (emb, head)
    } else {
        let emb = Arc::new(gguf_linear(
            &gguf,
            "token_embd.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?);
        (EmbeddingLookup::Resident(Arc::clone(&emb)), emb)
    };

    let rope = PartialRope::new(cfg.head_dim, cfg.partial_rotary_factor, cfg.rope_theta)?;

    // 零常驻内存 PLE 查表（所有 PLE 层共享同一个 GgufNgramTable）
    let ple_table = if !parsed.ple_layers_0based.is_empty() {
        let scale = if gguf.contains("per_layer_token_embd.scale") {
            gguf_checked_vec(&gguf, "per_layer_token_embd.scale", 1)?[0]
        } else {
            1.0
        };
        Some(Arc::new(GgufNgramTable::open(
            Arc::clone(&gguf),
            "per_layer_token_embd.weight",
            scale,
        )?))
    } else {
        None
    };

    let expert_cache = if cfg.num_experts > 0 {
        Some(Arc::new(PagedExpertCache::new(expert_cache_budget)))
    } else {
        None
    };

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for (layer_idx, &kind) in cfg.layer_types.iter().enumerate() {
        let blk = format!("blk.{layer_idx}");

        let ple = if let Some(ple_layer_index) = parsed
            .ple_layers_0based
            .iter()
            .position(|&id| id == layer_idx)
        {
            let table = Arc::clone(
                ple_table
                    .as_ref()
                    .ok_or_else(|| "缺少 per_layer_token_embd.weight".to_string())?,
            );
            Some(load_ple_gguf(&gguf, &blk, &parsed, ple_layer_index, table)?)
        } else {
            None
        };

        let seq_residual = if cfg.hc_count > 1 {
            Residual::Hyper(Box::new(load_hc_gguf(
                &gguf,
                &format!("{blk}.hc_attn"),
                cfg.hc_count,
                cfg.hidden_size,
                parsed.hc_low_rank,
                cfg.rms_norm_eps,
                true,
            )?))
        } else {
            Residual::PreNorm {
                pre: RmsNorm::new(
                    gguf_checked_vec(&gguf, &format!("{blk}.attn_norm.weight"), cfg.hidden_size)?,
                    cfg.rms_norm_eps,
                )?,
                post: None,
            }
        };

        let seq_mixer = match kind {
            LayerKind::LinearAttention => {
                let dn_cfg = cfg
                    .delta_net
                    .ok_or_else(|| "缺少 linear_attention 配置".to_string())?;
                SeqMixer::DeltaNet(Box::new(load_deltanet_gguf(&gguf, &blk, dn_cfg)?))
            }
            LayerKind::FullAttention => {
                let qsa_cfg = cfg
                    .qsa
                    .ok_or_else(|| "缺少 full_attention 配置".to_string())?;
                SeqMixer::Qsa(Box::new(load_qsa_gguf(&gguf, &blk, qsa_cfg)?))
            }
            LayerKind::GatedAttention => {
                return Err("qwen4 加载器不支持 GatedAttention 层".into());
            }
        };

        let ffn_residual = if cfg.hc_count > 1 {
            Residual::Hyper(Box::new(load_hc_gguf(
                &gguf,
                &format!("{blk}.hc_ffn"),
                cfg.hc_count,
                cfg.hidden_size,
                parsed.hc_low_rank,
                cfg.rms_norm_eps,
                true,
            )?))
        } else {
            Residual::PreNorm {
                pre: RmsNorm::new(
                    gguf_checked_vec(&gguf, &format!("{blk}.ffn_norm.weight"), cfg.hidden_size)?,
                    cfg.rms_norm_eps,
                )?,
                post: None,
            }
        };

        let ffn = if cfg.num_experts > 0 {
            let cache = Arc::clone(expert_cache.as_ref().expect("expert_cache 已初始化"));
            let experts = Arc::new(PagedQuantExperts::open_gguf(
                layer_idx,
                Arc::clone(&gguf),
                cache,
                &blk,
            )?);
            let gate = gguf_linear(
                &gguf,
                &format!("{blk}.ffn_gate_inp.weight"),
                cfg.num_experts,
                cfg.hidden_size,
            )?;
            let shared = if gguf.contains(&format!("{blk}.ffn_gate_shexp.weight")) {
                let sh_dim = parsed.shared_intermediate;
                let mlp = Mlp::Gated {
                    gate: gguf_linear(
                        &gguf,
                        &format!("{blk}.ffn_gate_shexp.weight"),
                        sh_dim,
                        cfg.hidden_size,
                    )?,
                    up: gguf_linear(
                        &gguf,
                        &format!("{blk}.ffn_up_shexp.weight"),
                        sh_dim,
                        cfg.hidden_size,
                    )?,
                    down: gguf_linear(
                        &gguf,
                        &format!("{blk}.ffn_down_shexp.weight"),
                        cfg.hidden_size,
                        sh_dim,
                    )?,
                    activation: Activation::Silu,
                };
                let s_gate = gguf_linear(
                    &gguf,
                    &format!("{blk}.ffn_gate_inp_shexp.weight"),
                    1,
                    cfg.hidden_size,
                )?;
                Some((mlp, s_gate))
            } else {
                None
            };
            Ffn::SparseMoe(Box::new(SparseMoe::new(
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
                gate,
                experts,
                shared,
            )?))
        } else {
            let mlp = Mlp::Gated {
                gate: gguf_linear(
                    &gguf,
                    &format!("{blk}.ffn_gate.weight"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )?,
                up: gguf_linear(
                    &gguf,
                    &format!("{blk}.ffn_up.weight"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )?,
                down: gguf_linear(
                    &gguf,
                    &format!("{blk}.ffn_down.weight"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                )?,
                activation: Activation::Silu,
            };
            Ffn::Dense(Box::new(mlp))
        };

        layers.push(ModularLayer {
            ple,
            seq_residual,
            seq_mixer,
            ffn_residual,
            ffn,
        });
    }

    let final_mixer = if cfg.hc_count > 1 {
        FinalMixer::Hyper(Box::new(load_hc_gguf(
            &gguf,
            "output_hc",
            cfg.hc_count,
            cfg.hidden_size,
            parsed.hc_low_rank,
            cfg.rms_norm_eps,
            false,
        )?))
    } else {
        FinalMixer::Norm(RmsNorm::new(
            gguf_checked_vec(&gguf, "output_norm.weight", cfg.hidden_size)?,
            cfg.rms_norm_eps,
        )?)
    };

    let summary = cfg.summary_config(LinearPrecision::Q4);
    Ok(ModularModel::from_parts(ModularParts {
        config: parsed.modular,
        summary,
        precision: LinearPrecision::Q4,
        format_label: Some("gguf".to_string()),
        embed_tokens,
        embed_norm: None,
        layers: layers.into_iter().map(LayerSlot::resident).collect(),
        final_mixer,
        lm_head: LmHead::Resident(lm_head),
        logit_scale: 1.0,
        final_logit_softcap: None,
        rope,
        expert_cache,
    }))
}

// ============================================================================
// 1b. 通用模块化稠密 GGUF 加载器（门控注意力 + SWA/NoPE + post-norm + 分页流式）
// ============================================================================

struct ParsedModularDense {
    modular: ModularConfig,
    rope_theta_swa: f64,
    sliding_window: Option<usize>,
    is_swa: Vec<bool>,
    post_norm_eps: f32,
    embed_rms_norm: bool,
    logit_scale: f32,
    final_logit_softcap: Option<f32>,
    swa_only_rope: bool,
}

fn parse_modular_dense_config(gguf: &Gguf, arch: &str) -> Result<ParsedModularDense, String> {
    let k = |suffix: &str| format!("{arch}.{suffix}");
    let num_layers = gguf.meta_usize(&k("block_count"))?;
    let hidden_size = gguf.meta_usize(&k("embedding_length"))?;
    let intermediate_size = gguf.meta_usize(&k("feed_forward_length"))?;
    let emb_info = gguf.tensor_info("token_embd.weight")?;
    let [emb_cols, vocab_size] = emb_info.dims[..] else {
        return Err(format!(
            "token_embd.weight 形状 {:?} 不是二维",
            emb_info.dims
        ));
    };
    if emb_cols != hidden_size {
        return Err(format!(
            "token_embd.weight 列宽 {emb_cols} 与 embedding_length={hidden_size} 不符"
        ));
    }
    let num_heads = gguf.meta_usize(&k("attention.head_count"))?;
    let num_kv_heads = gguf
        .meta(&k("attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or(num_heads);
    let head_dim = gguf
        .meta(&k("attention.key_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size / num_heads.max(1));
    let max_context = gguf
        .meta(&k("context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(32_768);
    let rms_norm_eps = gguf
        .meta(&k("attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-5);
    let rope_theta = gguf
        .meta(&k("rope.freq_base"))
        .and_then(|v| v.as_f64())
        .unwrap_or(500_000.0);
    let rope_theta_swa = gguf
        .meta(&k("rope.freq_base_swa"))
        .and_then(|v| v.as_f64())
        .unwrap_or(rope_theta);
    let rotary_dim = gguf
        .meta(&k("rope.dimension_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(head_dim);
    let partial_rotary_factor = rotary_dim as f64 / head_dim.max(1) as f64;
    let sliding_window = gguf
        .meta(&k("attention.sliding_window"))
        .and_then(|v| v.as_usize())
        .filter(|&w| w > 0);
    let is_swa = if let Some(val) = gguf.meta(&k("attention.sliding_window_pattern")) {
        if let Some(flags) = val.as_bool_vec() {
            flags
        } else if let Some(nums) = val.as_i64_vec() {
            nums.into_iter().map(|n| n != 0).collect()
        } else {
            return Err("attention.sliding_window_pattern 类型无效".into());
        }
    } else if sliding_window.is_some() {
        (0..num_layers).map(|i| i % 4 != 3).collect()
    } else {
        vec![false; num_layers]
    };
    if is_swa.len() < num_layers {
        return Err(format!(
            "attention.sliding_window_pattern 长度 {} 小于 block_count={num_layers}",
            is_swa.len()
        ));
    }
    let logit_scale = gguf
        .meta(&k("logit_scale"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let final_logit_softcap = gguf
        .meta(&k("final_logit_softcapping"))
        .and_then(|v| v.as_f32())
        .filter(|&c| c > 0.0);
    let is_muse = arch == "muse-glimmer";
    let rope_mode = if is_muse {
        RopeMode::Interleaved
    } else {
        RopeMode::HalfSplit
    };
    let tie_word_embeddings = !gguf.contains("output.weight");
    let eos_token_ids = gguf_eos_ids(gguf);

    let modular = ModularConfig {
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
        rope_mode,
        tie_word_embeddings,
        hc_count: 1,
        layer_types: vec![LayerKind::GatedAttention; num_layers],
        delta_net: None,
        qsa: None,
        num_experts: 0,
        num_experts_per_tok: 0,
        norm_topk_prob: false,
        ple_layer_ids: Vec::new(),
        ple_embed_dim: 0,
        ple_conv_kernel_size: 0,
        ngram_size: 0,
        heads_per_ngram: 0,
        ngram_vocab_size_base: 0,
        seed: 0,
        eos_token_ids,
        native_bf16: emb_info.ty == GgmlType::BF16,
    };

    Ok(ParsedModularDense {
        modular,
        rope_theta_swa,
        sliding_window,
        is_swa: is_swa[..num_layers].to_vec(),
        post_norm_eps: if is_muse { 1e-8 } else { rms_norm_eps },
        embed_rms_norm: is_muse,
        logit_scale,
        final_logit_softcap,
        swa_only_rope: is_muse,
    })
}

#[derive(Clone)]
struct ModularDenseLayerSpec {
    hidden_size: usize,
    intermediate_size: usize,
    rms_norm_eps: f32,
    post_norm_eps: f32,
    attn: CausalGatedAttnConfig,
    rope: Option<PartialRope>,
}

fn load_modular_dense_layer(
    gguf: &Gguf,
    layer_idx: usize,
    spec: &ModularDenseLayerSpec,
) -> Result<ModularLayer, String> {
    let blk = format!("blk.{layer_idx}");
    let h = spec.hidden_size;
    let q_dim = spec.attn.num_heads * spec.attn.head_dim;
    let kv_dim = spec.attn.num_kv_heads * spec.attn.head_dim;

    let attn_pre = RmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.attn_norm.weight"), h)?,
        spec.rms_norm_eps,
    )?;
    let post_attn_name = format!("{blk}.post_attention_norm.weight");
    let attn_post = if gguf.contains(&post_attn_name) {
        Some(RmsNorm::new(
            gguf_checked_vec(gguf, &post_attn_name, h)?,
            spec.post_norm_eps,
        )?)
    } else {
        None
    };

    let q_proj = gguf_linear(gguf, &format!("{blk}.attn_q.weight"), q_dim, h)?;
    let k_proj = gguf_linear(gguf, &format!("{blk}.attn_k.weight"), kv_dim, h)?;
    let v_proj = gguf_linear(gguf, &format!("{blk}.attn_v.weight"), kv_dim, h)?;
    let gate_name = format!("{blk}.attn_gate.weight");
    let gate_proj = if gguf.contains(&gate_name) {
        Some(gguf_linear(gguf, &gate_name, q_dim, h)?)
    } else {
        None
    };
    let o_proj = gguf_linear(gguf, &format!("{blk}.attn_output.weight"), h, q_dim)?;
    let qn_name = format!("{blk}.attn_q_norm.weight");
    let q_norm = if gguf.contains(&qn_name) {
        Some(RmsNorm::new(
            gguf_checked_vec(gguf, &qn_name, spec.attn.head_dim)?,
            spec.rms_norm_eps,
        )?)
    } else {
        None
    };
    let kn_name = format!("{blk}.attn_k_norm.weight");
    let k_norm = if gguf.contains(&kn_name) {
        Some(RmsNorm::new(
            gguf_checked_vec(gguf, &kn_name, spec.attn.head_dim)?,
            spec.rms_norm_eps,
        )?)
    } else {
        None
    };
    let attn = CausalGatedAttention::new(
        spec.attn,
        q_proj,
        k_proj,
        v_proj,
        gate_proj,
        o_proj,
        q_norm,
        k_norm,
        spec.rope.clone(),
    )?;

    let ffn_pre = RmsNorm::new(
        gguf_checked_vec(gguf, &format!("{blk}.ffn_norm.weight"), h)?,
        spec.rms_norm_eps,
    )?;
    let post_ffn_name = format!("{blk}.post_ffw_norm.weight");
    let ffn_post = if gguf.contains(&post_ffn_name) {
        Some(RmsNorm::new(
            gguf_checked_vec(gguf, &post_ffn_name, h)?,
            spec.post_norm_eps,
        )?)
    } else {
        None
    };
    let mlp = Mlp::Gated {
        gate: gguf_linear(
            gguf,
            &format!("{blk}.ffn_gate.weight"),
            spec.intermediate_size,
            h,
        )?,
        up: gguf_linear(
            gguf,
            &format!("{blk}.ffn_up.weight"),
            spec.intermediate_size,
            h,
        )?,
        down: gguf_linear(
            gguf,
            &format!("{blk}.ffn_down.weight"),
            h,
            spec.intermediate_size,
        )?,
        activation: Activation::Silu,
    };

    Ok(ModularLayer {
        ple: None,
        seq_residual: Residual::PreNorm {
            pre: attn_pre,
            post: attn_post,
        },
        seq_mixer: SeqMixer::GatedAttn(Box::new(attn)),
        ffn_residual: Residual::PreNorm {
            pre: ffn_pre,
            post: ffn_post,
        },
        ffn: Ffn::Dense(Box::new(mlp)),
    })
}

fn estimate_layer_bytes(gguf: &Gguf, layer_idx: usize) -> usize {
    let prefix = format!("blk.{layer_idx}.");
    gguf.tensor_names()
        .filter(|name| name.starts_with(&prefix))
        .filter_map(|name| gguf.tensor_info(name).ok())
        .filter_map(|info| info.ty.tensor_bytes(&info.dims))
        .sum()
}

fn load_modular_dense_gguf(
    gguf: Arc<Gguf>,
    arch: &str,
    layer_cache_budget: usize,
) -> Result<ModularModel, String> {
    let parsed = parse_modular_dense_config(&gguf, arch)?;
    let cfg = &parsed.modular;
    let rope_global = PartialRope::new(cfg.head_dim, cfg.partial_rotary_factor, cfg.rope_theta)?;
    let rope_swa = PartialRope::new(
        cfg.head_dim,
        cfg.partial_rotary_factor,
        parsed.rope_theta_swa,
    )?;

    let mut remaining = layer_cache_budget;
    let (embed_tokens, lm_head, head_disk) = if gguf.contains("output.weight") {
        let head_bytes = gguf
            .tensor_info("output.weight")
            .ok()
            .and_then(|info| info.ty.tensor_bytes(&info.dims))
            .unwrap_or(0);
        let emb = EmbeddingLookup::DiskGguf {
            gguf: Arc::clone(&gguf),
            tensor: "token_embd.weight".to_string(),
        };
        if head_bytes <= remaining / 2 && remaining > 0 {
            remaining = remaining.saturating_sub(head_bytes);
            let head = Arc::new(gguf_linear(
                &gguf,
                "output.weight",
                cfg.vocab_size,
                cfg.hidden_size,
            )?);
            (emb, LmHead::Resident(head), false)
        } else {
            (
                emb,
                LmHead::DiskGguf {
                    gguf: Arc::clone(&gguf),
                    tensor: "output.weight".to_string(),
                    vocab_size: cfg.vocab_size,
                    hidden_size: cfg.hidden_size,
                },
                true,
            )
        }
    } else {
        let emb = Arc::new(gguf_linear(
            &gguf,
            "token_embd.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?);
        (
            EmbeddingLookup::Resident(Arc::clone(&emb)),
            LmHead::Resident(emb),
            false,
        )
    };

    let embed_norm = if parsed.embed_rms_norm {
        Some(RmsNorm::new(vec![1.0; cfg.hidden_size], cfg.rms_norm_eps)?)
    } else {
        None
    };

    let layer_bytes = estimate_layer_bytes(&gguf, 0).max(1);
    let total_layer_bytes = layer_bytes.saturating_mul(cfg.num_layers);
    let gpu_layers = if total_layer_bytes > remaining || head_disk {
        env_gpu_layers().min(cfg.num_layers)
    } else {
        0
    };

    let mut layers = Vec::with_capacity(cfg.num_layers);
    let mut resident_count = 0usize;
    let mut gpu_candidate_count = 0usize;
    let mut disk_count = 0usize;

    for layer_idx in 0..cfg.num_layers {
        let is_swa = parsed.is_swa[layer_idx];
        let rope = if is_swa {
            Some(rope_swa.clone())
        } else if parsed.swa_only_rope {
            None
        } else {
            Some(rope_global.clone())
        };
        let spec = ModularDenseLayerSpec {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            rms_norm_eps: cfg.rms_norm_eps,
            post_norm_eps: parsed.post_norm_eps,
            attn: CausalGatedAttnConfig {
                hidden_size: cfg.hidden_size,
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                rope_mode: cfg.rope_mode,
                sliding_window: is_swa.then_some(parsed.sliding_window).flatten(),
            },
            rope,
        };
        let state_spec = SeqStateSpec::GatedAttn {
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
        };

        if layer_idx < gpu_layers {
            let gguf_clone = Arc::clone(&gguf);
            layers.push(LayerSlot::paged(
                state_spec,
                Arc::new(move || load_modular_dense_layer(&gguf_clone, layer_idx, &spec)),
                true,
            ));
            gpu_candidate_count += 1;
        } else if remaining >= layer_bytes {
            remaining -= layer_bytes;
            layers.push(LayerSlot::resident(load_modular_dense_layer(
                &gguf, layer_idx, &spec,
            )?));
            resident_count += 1;
        } else {
            let gguf_clone = Arc::clone(&gguf);
            layers.push(LayerSlot::paged(
                state_spec,
                Arc::new(move || load_modular_dense_layer(&gguf_clone, layer_idx, &spec)),
                false,
            ));
            disk_count += 1;
        }
    }

    if (gpu_candidate_count > 0 || disk_count > 0 || head_disk) && layer_bytes >= 16 * 1024 * 1024 {
        eprintln!(
            "[nncoss] {arch} 分页加载：共 {} 层（单层约 {:.1} MiB），主机常驻 {} 层，待 GPU 卸载 {} 层，磁盘流式 {} 层，lm_head={}（可用 NNCOSS_LAYER_CACHE_MB / NNCOSS_GPU_LAYERS 调整）",
            cfg.num_layers,
            layer_bytes as f64 / (1024.0 * 1024.0),
            resident_count,
            gpu_candidate_count,
            disk_count,
            if head_disk { "磁盘分块" } else { "常驻" },
        );
    }

    let final_mixer = FinalMixer::Norm(RmsNorm::new(
        gguf_checked_vec(&gguf, "output_norm.weight", cfg.hidden_size)?,
        cfg.rms_norm_eps,
    )?);

    let summary = cfg.summary_config(LinearPrecision::Q4);
    Ok(ModularModel::from_parts(ModularParts {
        config: parsed.modular,
        summary,
        precision: LinearPrecision::Q4,
        format_label: Some("gguf".to_string()),
        embed_tokens,
        embed_norm,
        layers,
        final_mixer,
        lm_head,
        logit_scale: parsed.logit_scale,
        final_logit_softcap: parsed.final_logit_softcap,
        rope: rope_global,
        expert_cache: None,
    }))
}

// ============================================================================
// 2. 标准稠密 GGUF（llama / qwen2 / qwen3 / mistral）加载器
// ============================================================================

pub(crate) fn parse_dense_config(gguf: &Gguf, arch: &str) -> Result<Config, String> {
    let k = |suffix: &str| format!("{arch}.{suffix}");
    let hidden_size = gguf.meta_usize(&k("embedding_length"))?;
    let intermediate_size = gguf.meta_usize(&k("feed_forward_length"))?;
    let layer_count = gguf.meta_usize(&k("block_count"))?;
    let head_count = gguf.meta_usize(&k("attention.head_count"))?;
    let kv_head_count = gguf
        .meta(&k("attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or(head_count);
    let head_dim = gguf
        .meta(&k("attention.key_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size / head_count.max(1));
    let max_context = gguf
        .meta(&k("context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(32_768);
    let norm_eps = gguf
        .meta(&k("attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-6);
    let rope_theta = gguf
        .meta(&k("rope.freq_base"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10_000.0);
    let emb_info = gguf.tensor_info("token_embd.weight")?;
    let [_, vocab_size] = emb_info.dims[..] else {
        return Err(format!(
            "token_embd.weight 形状 {:?} 不是二维",
            emb_info.dims
        ));
    };
    let rope_mode = if arch == "llama" || arch == "mistral" {
        RopeMode::Interleaved
    } else {
        RopeMode::HalfSplit
    };
    let tied_embeddings = !gguf.contains("output.weight");
    let qkv_bias = gguf.contains("blk.0.attn_q.bias");
    let qk_norm = gguf.contains("blk.0.attn_q_norm.weight");

    Ok(Config {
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
        tied_embeddings,
        qkv_bias,
        qk_norm,
        quantized: false,
        int8: false,
        int8_block: 0,
        int8_embeddings: false,
        bf16_embeddings: emb_info.ty == GgmlType::BF16,
    })
}

pub(crate) fn load_dense_gguf(gguf: &Gguf, arch: &str) -> Result<Model, String> {
    let mut config = parse_dense_config(gguf, arch)?;
    let (token_embedding, v_rows, v_cols) = gguf.read_weight("token_embd.weight")?;
    if (v_rows, v_cols) != (config.vocab_size, config.hidden_size) {
        return Err("GGUF token_embd.weight 形状不符".into());
    }
    let lm_head = if !config.tied_embeddings {
        let (w, r, c) = gguf.read_weight("output.weight")?;
        if (r, c) != (config.vocab_size, config.hidden_size) {
            return Err("GGUF output.weight 形状不符".into());
        }
        Some(w)
    } else {
        None
    };
    let final_norm = gguf_checked_vec(gguf, "output_norm.weight", config.hidden_size)?;

    let q_dim = config.head_count * config.head_dim;
    let kv_dim = config.kv_head_count * config.head_dim;
    let mut all_q8_32 = true;
    let mut layers = Vec::with_capacity(config.layer_count);
    for layer in 0..config.layer_count {
        let blk = format!("blk.{layer}");
        let read_proj = |suffix: &str, out_d: usize, in_d: usize| -> Result<Weight, String> {
            let name = format!("{blk}.{suffix}");
            let (w, r, c) = gguf.read_weight(&name)?;
            if (r, c) != (out_d, in_d) {
                return Err(format!("{name} 形状 {r}×{c} 与期望 {out_d}×{in_d} 不符"));
            }
            Ok(w)
        };
        let q_proj = read_proj("attn_q.weight", q_dim, config.hidden_size)?;
        let k_proj = read_proj("attn_k.weight", kv_dim, config.hidden_size)?;
        let v_proj = read_proj("attn_v.weight", kv_dim, config.hidden_size)?;
        let o_proj = read_proj("attn_output.weight", config.hidden_size, q_dim)?;
        let gate_proj = read_proj(
            "ffn_gate.weight",
            config.intermediate_size,
            config.hidden_size,
        )?;
        let up_proj = read_proj(
            "ffn_up.weight",
            config.intermediate_size,
            config.hidden_size,
        )?;
        let down_proj = read_proj(
            "ffn_down.weight",
            config.hidden_size,
            config.intermediate_size,
        )?;
        for w in [
            &q_proj, &k_proj, &v_proj, &o_proj, &gate_proj, &up_proj, &down_proj,
        ] {
            if !matches!(w, Weight::Q8(m) if m.block() == 32) {
                all_q8_32 = false;
            }
        }
        let mut lw = LayerWeights {
            attn_norm: gguf_checked_vec(
                gguf,
                &format!("{blk}.attn_norm.weight"),
                config.hidden_size,
            )?,
            q_proj,
            k_proj,
            v_proj,
            q_bias: config
                .qkv_bias
                .then(|| gguf_checked_vec(gguf, &format!("{blk}.attn_q.bias"), q_dim))
                .transpose()?,
            k_bias: config
                .qkv_bias
                .then(|| gguf_checked_vec(gguf, &format!("{blk}.attn_k.bias"), kv_dim))
                .transpose()?,
            v_bias: config
                .qkv_bias
                .then(|| gguf_checked_vec(gguf, &format!("{blk}.attn_v.bias"), kv_dim))
                .transpose()?,
            q_norm: config
                .qk_norm
                .then(|| {
                    gguf_checked_vec(gguf, &format!("{blk}.attn_q_norm.weight"), config.head_dim)
                })
                .transpose()?,
            k_norm: config
                .qk_norm
                .then(|| {
                    gguf_checked_vec(gguf, &format!("{blk}.attn_k_norm.weight"), config.head_dim)
                })
                .transpose()?,
            o_proj,
            ffn_norm: gguf_checked_vec(
                gguf,
                &format!("{blk}.ffn_norm.weight"),
                config.hidden_size,
            )?,
            gate_proj,
            up_proj,
            down_proj,
            attn_skipped: false,
            mlp_skipped: false,
        };
        lw.refresh_skips();
        layers.push(lw);
    }

    // 若全部投影均为 Q8_0（已无损转成 block=32 的 Weight::Q8）且词表/头非原生 GGUF 块，可直通 GPU 稠密快路径。
    let emb_ok = !matches!(token_embedding, Weight::Gguf(_));
    let head_ok = !matches!(lm_head, Some(Weight::Gguf(_)));
    if all_q8_32 && emb_ok && head_ok {
        config.int8 = true;
        config.int8_block = 32;
        config.int8_embeddings = matches!(token_embedding, Weight::Q8(_));
    }

    Ok(Model {
        config,
        token_embedding,
        layers,
        final_norm,
        lm_head,
        columns: ColumnWeights::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use nncoss_core::gguf::{GgufBuilder, MetaValue};
    use nncoss_core::math::{exp, f32_to_f16};
    use nncoss_core::storage::MemoryStorage;
    use nncoss_nn::device::Device;
    use nncoss_nn::layers::{build_layer_multipliers, find_nth_prime_after};
    use nncoss_nn::source::Source;

    fn det_values(count: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_add(1);
        (0..count)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.25
            })
            .collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect()
    }

    #[test]
    fn split_qwen4_gguf_matches_hf_safetensors_and_bounds_expert_cache() {
        // 构造完整 4 层 Qwen4-MoE（3 DeltaNet + 1 QSA + Layer 1 PLE + 4 Experts + Shared + HC + 跳过第 5 层 MTP）
        // 同步写入 HF safetensors 目录与 2 分片 GGUF（Shard 1 放主体 + 3D 专家，Shard 2 放 PLE 表）
        let vocab = 32usize;
        let hidden = 16usize;
        let hc = 2usize;
        let hc_hidden = hc * hidden; // 32
        let hc_lr = 8usize;
        let num_heads = 2usize;
        let num_kv_heads = 1usize;
        let head_dim = 8usize;
        let dk = 4usize;
        let dv = 4usize;
        let nk = 2usize;
        let nv = 4usize;
        let key_dim = nk * dk; // 8
        let val_dim = nv * dv; // 16
        let conv_dim = key_dim * 2 + val_dim; // 32
        let num_experts = 4usize;
        let top_k = 2usize;
        let moe_inter = 8usize;
        let idx_n_heads = 2usize;
        let idx_head_dim = 8usize;
        let ple_ngram = 3usize;
        let ple_heads_per = 2usize;
        let ple_n_heads = (ple_ngram - 1) * ple_heads_per; // 4
        let ple_head_dim = 4usize;
        let ple_embed_dim = ple_n_heads * ple_head_dim; // 16
        let ple_base = 10usize;
        let ple_eos = 2u32;

        let mut head_vocabs = Vec::new();
        let mut head_offsets = Vec::new();
        let mut total_ple_rows = 0usize;
        for h in 0..ple_n_heads {
            let sz = find_nth_prime_after(ple_base - 1, h + 1);
            head_vocabs.push(sz);
            head_offsets.push(total_ple_rows);
            total_ple_rows += sz;
        }
        let mults = build_layer_multipliers(vocab, ple_ngram, 0, 1234);

        let mut hf_header = serde_json::Map::new();
        let mut hf_data = Vec::new();
        let mut push_hf = |name: &str, shape: Vec<usize>, vals: &[f32]| {
            let start = hf_data.len();
            hf_data.extend_from_slice(&f32_bytes(vals));
            hf_header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, hf_data.len()]}),
            );
        };

        let mut s1 = GgufBuilder::new()
            .meta("general.architecture", MetaValue::String("qwen4exp".into()))
            .meta("qwen4exp.block_count", MetaValue::U32(5)) // 4 trunk + 1 MTP
            .meta("qwen4exp.nextn_predict_layers", MetaValue::U32(1))
            .meta("qwen4exp.context_length", MetaValue::U32(64))
            .meta("qwen4exp.embedding_length", MetaValue::U32(hidden as u32))
            .meta(
                "qwen4exp.attention.head_count",
                MetaValue::U32(num_heads as u32),
            )
            .meta(
                "qwen4exp.attention.head_count_kv",
                MetaValue::U32(num_kv_heads as u32),
            )
            .meta(
                "qwen4exp.attention.key_length",
                MetaValue::U32(head_dim as u32),
            )
            .meta(
                "qwen4exp.attention.layer_norm_rms_epsilon",
                MetaValue::F32(1e-6),
            )
            .meta("qwen4exp.rope.freq_base", MetaValue::F32(10_000.0))
            .meta("qwen4exp.rope.dimension_count", MetaValue::U32(4))
            .meta("qwen4exp.hyper_connection.count", MetaValue::U32(hc as u32))
            .meta(
                "qwen4exp.hyper_connection.low_rank",
                MetaValue::U32(hc_lr as u32),
            )
            .meta("qwen4exp.ssm.conv_kernel", MetaValue::U32(4))
            .meta("qwen4exp.ssm.state_size", MetaValue::U32(dk as u32))
            .meta("qwen4exp.ssm.group_count", MetaValue::U32(nk as u32))
            .meta("qwen4exp.ssm.time_step_rank", MetaValue::U32(nv as u32))
            .meta("qwen4exp.ssm.inner_size", MetaValue::U32(val_dim as u32))
            .meta(
                "qwen4exp.attention.recurrent_layers",
                MetaValue::Array(vec![
                    MetaValue::Bool(true),
                    MetaValue::Bool(true),
                    MetaValue::Bool(true),
                    MetaValue::Bool(false),
                    MetaValue::Bool(false), // MTP layer 4
                ]),
            )
            .meta(
                "qwen4exp.attention.indexer.head_count",
                MetaValue::U32(idx_n_heads as u32),
            )
            .meta(
                "qwen4exp.attention.indexer.key_length",
                MetaValue::U32(idx_head_dim as u32),
            )
            .meta("qwen4exp.attention.indexer.top_k", MetaValue::U32(16))
            .meta(
                "qwen4exp.attention.compress_ratios",
                MetaValue::Array(vec![
                    MetaValue::I32(0),
                    MetaValue::I32(0),
                    MetaValue::I32(0),
                    MetaValue::I32(4),
                    MetaValue::I32(4),
                ]),
            )
            .meta("qwen4exp.expert_count", MetaValue::U32(num_experts as u32))
            .meta("qwen4exp.expert_used_count", MetaValue::U32(top_k as u32))
            .meta(
                "qwen4exp.expert_feed_forward_length",
                MetaValue::U32(moe_inter as u32),
            )
            .meta(
                "qwen4exp.expert_shared_feed_forward_length",
                MetaValue::U32(moe_inter as u32),
            )
            .meta(
                "qwen4exp.ple.layers",
                MetaValue::Array(vec![MetaValue::I32(1)]),
            )
            .meta("qwen4exp.ple.ngram_size", MetaValue::U32(ple_ngram as u32))
            .meta(
                "qwen4exp.ple.heads_per_ngram",
                MetaValue::U32(ple_heads_per as u32),
            )
            .meta("qwen4exp.ple.conv_kernel", MetaValue::U32(4))
            .meta("qwen4exp.ple.eos_token_id", MetaValue::U32(ple_eos))
            .meta(
                "qwen4exp.embedding_length_per_layer_input",
                MetaValue::U32(ple_head_dim as u32),
            )
            .meta(
                "qwen4exp.ple.layer_multipliers",
                MetaValue::Array(mults.iter().map(|&m| MetaValue::U64(m as u64)).collect()),
            )
            .meta(
                "qwen4exp.ple.head_offsets",
                MetaValue::Array(
                    head_offsets
                        .iter()
                        .map(|&o| MetaValue::U64(o as u64))
                        .collect(),
                ),
            )
            .meta(
                "qwen4exp.ple.head_vocab_sizes",
                MetaValue::Array(
                    head_vocabs
                        .iter()
                        .map(|&v| MetaValue::U64(v as u64))
                        .collect(),
                ),
            )
            // 内嵌极简 GPT-2 BPE 分词器元数据
            .meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()))
            .meta(
                "tokenizer.ggml.tokens",
                MetaValue::Array(
                    (0..vocab)
                        .map(|i| {
                            if i == ple_eos as usize {
                                MetaValue::String("<|im_end|>".into())
                            } else {
                                MetaValue::String(format!("t{i}"))
                            }
                        })
                        .collect(),
                ),
            )
            .meta(
                "tokenizer.ggml.token_type",
                MetaValue::Array(
                    (0..vocab)
                        .map(|i| MetaValue::I32(if i == ple_eos as usize { 3 } else { 1 }))
                        .collect(),
                ),
            )
            .meta("tokenizer.ggml.merges", MetaValue::Array(Vec::new()))
            .meta("tokenizer.ggml.eos_token_id", MetaValue::U32(ple_eos));

        let mut seed = 100u32;
        let mut next = |n: usize| {
            seed += 1;
            det_values(n, seed)
        };

        // 词嵌入与输出头（独立权重）
        let emb_w = next(vocab * hidden);
        let head_w = next(vocab * hidden);
        push_hf("model.embed_tokens.weight", vec![vocab, hidden], &emb_w);
        push_hf("lm_head.weight", vec![vocab, hidden], &head_w);
        s1 = s1
            .tensor(
                "token_embd.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                f32_bytes(&emb_w),
            )
            .tensor(
                "output.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                f32_bytes(&head_w),
            );

        // 最终 HyperConnection mixer
        let fh_norm = next(hc_hidden);
        let fh_down = next(hc_lr * hc_hidden);
        let fh_up = next(hc_hidden * hc_lr);
        push_hf(
            "model.hyper_connection_mixer.hc_norm.weight",
            vec![hc_hidden],
            &fh_norm,
        );
        push_hf(
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            vec![hc_lr, hc_hidden],
            &fh_down,
        );
        push_hf(
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            vec![hc_hidden, hc_lr],
            &fh_up,
        );
        let fh_norm_p1: Vec<f32> = fh_norm.iter().map(|v| v + 1.0).collect();
        s1 = s1
            .tensor(
                "output_hc_norm.weight",
                vec![hc_hidden],
                GgmlType::F32,
                f32_bytes(&fh_norm_p1),
            )
            .tensor(
                "output_hc_down.weight",
                vec![hc_hidden, hc_lr],
                GgmlType::F32,
                f32_bytes(&fh_down),
            )
            .tensor(
                "output_hc_up.weight",
                vec![hc_lr, hc_hidden],
                GgmlType::F32,
                f32_bytes(&fh_up),
            );

        // Shard 2：PLE 表
        let ple_table_w = next(total_ple_rows * ple_head_dim);
        push_hf(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
            vec![total_ple_rows, ple_head_dim],
            &ple_table_w,
        );
        let s2 = GgufBuilder::new()
            .meta("split.no", MetaValue::U16(1))
            .tensor(
                "per_layer_token_embd.weight",
                vec![ple_head_dim, total_ple_rows],
                GgmlType::F32,
                f32_bytes(&ple_table_w),
            )
            .finish();

        for l in 0..4 {
            let lp = format!("model.layers.{l}");
            let blk = format!("blk.{l}");
            // 1. PLE on layer 1
            if l == 1 {
                let pk = next(hc_hidden * ple_embed_dim);
                let pv = next(hidden * ple_embed_dim);
                let pnk = next(hc_hidden);
                let pnq = next(hc_hidden);
                let pnc = next(hc_hidden);
                let pconv = next(hc_hidden * 4);
                // 与真实 Qwen4 GGUF 一致：ple_conv1d 存 F16，所以 HF 侧也用 F16 舍入值保证逐位对齐
                let pconv_q: Vec<f32> = pconv
                    .iter()
                    .map(|&v| nncoss_core::math::f16_to_f32(f32_to_f16(v)))
                    .collect();
                push_hf(
                    &format!("{lp}.ple.key_proj.weight"),
                    vec![hc_hidden, ple_embed_dim],
                    &pk,
                );
                push_hf(
                    &format!("{lp}.ple.value_proj.weight"),
                    vec![hidden, ple_embed_dim],
                    &pv,
                );
                push_hf(&format!("{lp}.ple.norm_key.weight"), vec![hc_hidden], &pnk);
                push_hf(
                    &format!("{lp}.ple.norm_query.weight"),
                    vec![hc_hidden],
                    &pnq,
                );
                push_hf(&format!("{lp}.ple.norm_conv.weight"), vec![hc_hidden], &pnc);
                push_hf(
                    &format!("{lp}.ple.conv1d.weight"),
                    vec![hc_hidden, 1, 4],
                    &pconv_q,
                );

                let pnk1: Vec<f32> = pnk.iter().map(|v| v + 1.0).collect();
                let pnq1: Vec<f32> = pnq.iter().map(|v| v + 1.0).collect();
                let pnc1: Vec<f32> = pnc.iter().map(|v| v + 1.0).collect();
                s1 = s1
                    .tensor(
                        format!("{blk}.ple_key.weight"),
                        vec![ple_embed_dim, hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&pk),
                    )
                    .tensor(
                        format!("{blk}.ple_value.weight"),
                        vec![ple_embed_dim, hidden],
                        GgmlType::F32,
                        f32_bytes(&pv),
                    )
                    .tensor(
                        format!("{blk}.ple_norm_key.weight"),
                        vec![hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&pnk1),
                    )
                    .tensor(
                        format!("{blk}.ple_norm_query.weight"),
                        vec![hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&pnq1),
                    )
                    .tensor(
                        format!("{blk}.ple_norm_conv.weight"),
                        vec![hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&pnc1),
                    )
                    .tensor(
                        format!("{blk}.ple_conv1d.weight"),
                        vec![4, hc_hidden],
                        GgmlType::F16,
                        f16_bytes(&pconv),
                    );
            }

            // 2. HyperConnections (attn & mlp，融合 down_inject)
            for (hf_hc, gg_hc) in [
                ("attn_hyper_connection", "hc_attn"),
                ("mlp_hyper_connection", "hc_ffn"),
            ] {
                let norm = next(hc_hidden);
                let down = next(hc_lr * hc_hidden);
                let up = next(hc_hidden * hc_lr);
                let inj = next(hc * hc_hidden);
                push_hf(
                    &format!("{lp}.{hf_hc}.hc_norm.weight"),
                    vec![hc_hidden],
                    &norm,
                );
                push_hf(
                    &format!("{lp}.{hf_hc}.input_mix_weight_down.weight"),
                    vec![hc_lr, hc_hidden],
                    &down,
                );
                push_hf(
                    &format!("{lp}.{hf_hc}.input_mix_weight_up.weight"),
                    vec![hc_hidden, hc_lr],
                    &up,
                );
                push_hf(
                    &format!("{lp}.{hf_hc}.block_inject_weight.weight"),
                    vec![hc, hc_hidden],
                    &inj,
                );

                let norm1: Vec<f32> = norm.iter().map(|v| v + 1.0).collect();
                let mut down_inj = down.clone();
                down_inj.extend_from_slice(&inj);
                s1 = s1
                    .tensor(
                        format!("{blk}.{gg_hc}_norm.weight"),
                        vec![hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&norm1),
                    )
                    .tensor(
                        format!("{blk}.{gg_hc}_down_inject.weight"),
                        vec![hc_hidden, hc_lr + hc],
                        GgmlType::F32,
                        f32_bytes(&down_inj),
                    )
                    .tensor(
                        format!("{blk}.{gg_hc}_up.weight"),
                        vec![hc_lr, hc_hidden],
                        GgmlType::F32,
                        f32_bytes(&up),
                    );
            }

            // 3. Seq mixer
            if l < 3 {
                let qkv = next(conv_dim * hidden);
                let z = next(val_dim * hidden);
                let b = next(nv * hidden);
                let a = next(nv * hidden);
                let conv = next(conv_dim * 4);
                let a_log = next(nv);
                let dt_bias = next(nv);
                let norm = next(dv);
                let out_w = next(hidden * val_dim);
                push_hf(
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_dim, hidden],
                    &qkv,
                );
                push_hf(
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    vec![val_dim, hidden],
                    &z,
                );
                push_hf(
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    vec![nv, hidden],
                    &b,
                );
                push_hf(
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    vec![nv, hidden],
                    &a,
                );
                push_hf(
                    &format!("{lp}.linear_attn.conv1d.weight"),
                    vec![conv_dim, 1, 4],
                    &conv,
                );
                push_hf(&format!("{lp}.linear_attn.A_log"), vec![nv], &a_log);
                push_hf(&format!("{lp}.linear_attn.dt_bias"), vec![nv], &dt_bias);
                push_hf(&format!("{lp}.linear_attn.norm.weight"), vec![dv], &norm);
                push_hf(
                    &format!("{lp}.linear_attn.out_proj.weight"),
                    vec![hidden, val_dim],
                    &out_w,
                );

                // 按上游 llama.cpp `_LinearAttentionVReorderBase` 约定将 V 头从分组顺序重排为平铺顺序。
                let group = nv / nk;
                let reorder_v_rows = |src: &[f32], head_dim: usize, row_width: usize| -> Vec<f32> {
                    let mut out = vec![0.0_f32; src.len()];
                    let block = head_dim * row_width;
                    for r in 0..group {
                        for k in 0..nk {
                            let old_h = k * group + r;
                            let new_h = r * nk + k;
                            out[new_h * block..(new_h + 1) * block]
                                .copy_from_slice(&src[old_h * block..(old_h + 1) * block]);
                        }
                    }
                    out
                };
                let reorder_v_cols = |src: &[f32], rows: usize, head_dim: usize| -> Vec<f32> {
                    let cols = nv * head_dim;
                    let mut out = vec![0.0_f32; src.len()];
                    for row in 0..rows {
                        let s_row = &src[row * cols..(row + 1) * cols];
                        let d_row = &mut out[row * cols..(row + 1) * cols];
                        for r in 0..group {
                            for k in 0..nk {
                                let old_h = k * group + r;
                                let new_h = r * nk + k;
                                d_row[new_h * head_dim..(new_h + 1) * head_dim].copy_from_slice(
                                    &s_row[old_h * head_dim..(old_h + 1) * head_dim],
                                );
                            }
                        }
                    }
                    out
                };

                let mut qkv_gguf = qkv[..2 * key_dim * hidden].to_vec();
                qkv_gguf.extend_from_slice(&reorder_v_rows(
                    &qkv[2 * key_dim * hidden..],
                    dv,
                    hidden,
                ));
                let z_gguf = reorder_v_rows(&z, dv, hidden);
                let mut qkvz = qkv_gguf;
                qkvz.extend_from_slice(&z_gguf);
                let mut ba = reorder_v_rows(&b, 1, hidden);
                ba.extend_from_slice(&reorder_v_rows(&a, 1, hidden));
                let mut conv_gguf = conv[..2 * key_dim * 4].to_vec();
                conv_gguf.extend_from_slice(&reorder_v_rows(&conv[2 * key_dim * 4..], dv, 4));
                let ssm_a: Vec<f32> = reorder_v_rows(&a_log, 1, 1)
                    .into_iter()
                    .map(|v| -exp(v))
                    .collect();
                let dt_bias_gguf = reorder_v_rows(&dt_bias, 1, 1);
                let out_w_gguf = reorder_v_cols(&out_w, hidden, dv);
                s1 = s1
                    .tensor(
                        format!("{blk}.attn_qkv_gate.weight"),
                        vec![hidden, conv_dim + val_dim],
                        GgmlType::F32,
                        f32_bytes(&qkvz),
                    )
                    .tensor(
                        format!("{blk}.ssm_beta_alpha.weight"),
                        vec![hidden, 2 * nv],
                        GgmlType::F32,
                        f32_bytes(&ba),
                    )
                    .tensor(
                        format!("{blk}.ssm_conv1d.weight"),
                        vec![4, conv_dim],
                        GgmlType::F32,
                        f32_bytes(&conv_gguf),
                    )
                    .tensor(
                        format!("{blk}.ssm_a"),
                        vec![nv],
                        GgmlType::F32,
                        f32_bytes(&ssm_a),
                    )
                    .tensor(
                        format!("{blk}.ssm_dt.bias"),
                        vec![nv],
                        GgmlType::F32,
                        f32_bytes(&dt_bias_gguf),
                    )
                    .tensor(
                        format!("{blk}.ssm_norm.weight"),
                        vec![dv],
                        GgmlType::F32,
                        f32_bytes(&norm),
                    )
                    .tensor(
                        format!("{blk}.ssm_out.weight"),
                        vec![val_dim, hidden],
                        GgmlType::F32,
                        f32_bytes(&out_w_gguf),
                    );
            } else {
                let q_dim = num_heads * head_dim;
                let kv_dim = num_kv_heads * head_dim;
                let qw = next(q_dim * 2 * hidden);
                let kw = next(kv_dim * hidden);
                let vw = next(kv_dim * hidden);
                let ow = next(hidden * q_dim);
                let qn = next(head_dim);
                let kn = next(head_dim);
                let idx_q = next(idx_n_heads * idx_head_dim * hidden);
                let idx_k = next(idx_head_dim * hidden);
                let mut idx_qk = idx_q.clone();
                idx_qk.extend_from_slice(&idx_k);
                let idx_qn = next(idx_head_dim);
                let idx_kn = next(idx_head_dim);

                push_hf(
                    &format!("{lp}.self_attn.q_proj.weight"),
                    vec![q_dim * 2, hidden],
                    &qw,
                );
                push_hf(
                    &format!("{lp}.self_attn.k_proj.weight"),
                    vec![kv_dim, hidden],
                    &kw,
                );
                push_hf(
                    &format!("{lp}.self_attn.v_proj.weight"),
                    vec![kv_dim, hidden],
                    &vw,
                );
                push_hf(
                    &format!("{lp}.self_attn.o_proj.weight"),
                    vec![hidden, q_dim],
                    &ow,
                );
                push_hf(
                    &format!("{lp}.self_attn.q_norm.weight"),
                    vec![head_dim],
                    &qn,
                );
                push_hf(
                    &format!("{lp}.self_attn.k_norm.weight"),
                    vec![head_dim],
                    &kn,
                );
                push_hf(
                    &format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                    vec![(idx_n_heads + 1) * idx_head_dim, hidden],
                    &idx_qk,
                );
                push_hf(
                    &format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                    vec![idx_head_dim],
                    &idx_qn,
                );
                push_hf(
                    &format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                    vec![idx_head_dim],
                    &idx_kn,
                );

                let qn1: Vec<f32> = qn.iter().map(|v| v + 1.0).collect();
                let kn1: Vec<f32> = kn.iter().map(|v| v + 1.0).collect();
                let iqn1: Vec<f32> = idx_qn.iter().map(|v| v + 1.0).collect();
                let ikn1: Vec<f32> = idx_kn.iter().map(|v| v + 1.0).collect();
                s1 = s1
                    .tensor(
                        format!("{blk}.attn_q.weight"),
                        vec![hidden, q_dim * 2],
                        GgmlType::F32,
                        f32_bytes(&qw),
                    )
                    .tensor(
                        format!("{blk}.attn_k.weight"),
                        vec![hidden, kv_dim],
                        GgmlType::F32,
                        f32_bytes(&kw),
                    )
                    .tensor(
                        format!("{blk}.attn_v.weight"),
                        vec![hidden, kv_dim],
                        GgmlType::F32,
                        f32_bytes(&vw),
                    )
                    .tensor(
                        format!("{blk}.attn_output.weight"),
                        vec![q_dim, hidden],
                        GgmlType::F32,
                        f32_bytes(&ow),
                    )
                    .tensor(
                        format!("{blk}.attn_q_norm.weight"),
                        vec![head_dim],
                        GgmlType::F32,
                        f32_bytes(&qn1),
                    )
                    .tensor(
                        format!("{blk}.attn_k_norm.weight"),
                        vec![head_dim],
                        GgmlType::F32,
                        f32_bytes(&kn1),
                    )
                    .tensor(
                        format!("{blk}.indexer.q_proj.weight"),
                        vec![hidden, idx_n_heads * idx_head_dim],
                        GgmlType::F32,
                        f32_bytes(&idx_q),
                    )
                    .tensor(
                        format!("{blk}.indexer.k_proj.weight"),
                        vec![hidden, idx_head_dim],
                        GgmlType::F32,
                        f32_bytes(&idx_k),
                    )
                    .tensor(
                        format!("{blk}.indexer.q_norm.weight"),
                        vec![idx_head_dim],
                        GgmlType::F32,
                        f32_bytes(&iqn1),
                    )
                    .tensor(
                        format!("{blk}.indexer.k_norm.weight"),
                        vec![idx_head_dim],
                        GgmlType::F32,
                        f32_bytes(&ikn1),
                    );
            }

            // 4. SparseMoE + shared expert
            let r_gate = next(num_experts * hidden);
            let mut gu_hf = Vec::new();
            let mut g_gg = Vec::new();
            let mut u_gg = Vec::new();
            let mut d_all = Vec::new();
            for _ in 0..num_experts {
                let eg = next(moe_inter * hidden);
                let eu = next(moe_inter * hidden);
                let ed = next(hidden * moe_inter);
                gu_hf.extend_from_slice(&eg);
                gu_hf.extend_from_slice(&eu);
                g_gg.extend_from_slice(&eg);
                u_gg.extend_from_slice(&eu);
                d_all.extend_from_slice(&ed);
            }
            let sg = next(moe_inter * hidden);
            let su = next(moe_inter * hidden);
            let sd = next(hidden * moe_inter);
            let sgate = next(hidden);
            push_hf(
                &format!("{lp}.mlp.gate.weight"),
                vec![num_experts, hidden],
                &r_gate,
            );
            push_hf(
                &format!("{lp}.mlp.experts.gate_up_proj"),
                vec![num_experts, 2 * moe_inter, hidden],
                &gu_hf,
            );
            push_hf(
                &format!("{lp}.mlp.experts.down_proj"),
                vec![num_experts, hidden, moe_inter],
                &d_all,
            );
            push_hf(
                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                vec![moe_inter, hidden],
                &sg,
            );
            push_hf(
                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                vec![moe_inter, hidden],
                &su,
            );
            push_hf(
                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                vec![hidden, moe_inter],
                &sd,
            );
            push_hf(
                &format!("{lp}.mlp.shared_expert_gate.weight"),
                vec![1, hidden],
                &sgate,
            );

            s1 = s1
                .tensor(
                    format!("{blk}.ffn_gate_inp.weight"),
                    vec![hidden, num_experts],
                    GgmlType::F32,
                    f32_bytes(&r_gate),
                )
                .tensor(
                    format!("{blk}.ffn_gate_exps.weight"),
                    vec![hidden, moe_inter, num_experts],
                    GgmlType::F32,
                    f32_bytes(&g_gg),
                )
                .tensor(
                    format!("{blk}.ffn_up_exps.weight"),
                    vec![hidden, moe_inter, num_experts],
                    GgmlType::F32,
                    f32_bytes(&u_gg),
                )
                .tensor(
                    format!("{blk}.ffn_down_exps.weight"),
                    vec![moe_inter, hidden, num_experts],
                    GgmlType::F32,
                    f32_bytes(&d_all),
                )
                .tensor(
                    format!("{blk}.ffn_gate_shexp.weight"),
                    vec![hidden, moe_inter],
                    GgmlType::F32,
                    f32_bytes(&sg),
                )
                .tensor(
                    format!("{blk}.ffn_up_shexp.weight"),
                    vec![hidden, moe_inter],
                    GgmlType::F32,
                    f32_bytes(&su),
                )
                .tensor(
                    format!("{blk}.ffn_down_shexp.weight"),
                    vec![moe_inter, hidden],
                    GgmlType::F32,
                    f32_bytes(&sd),
                )
                .tensor(
                    format!("{blk}.ffn_gate_inp_shexp.weight"),
                    vec![hidden],
                    GgmlType::F32,
                    f32_bytes(&sgate),
                );
        }

        // 写 HF 临时目录并加载参考 ModularModel
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-gguf-qwen4-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let hf_cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 4,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "tie_word_embeddings": false,
            "hc_count": hc,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": nk,
            "linear_num_value_heads": nv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": idx_n_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idx_head_dim,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": true,
            "moe_intermediate_size": moe_inter,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": 4,
            "ngram_size": ple_ngram,
            "heads_per_ngram": ple_heads_per,
            "ngram_vocab_size_base": ple_base,
            "seed": 1234,
            "eos_token_id": ple_eos,
        });
        std::fs::write(root.join("config.json"), hf_cfg.to_string()).unwrap();
        let header_str = serde_json::Value::Object(hf_header).to_string();
        let mut st_bytes = (header_str.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(header_str.as_bytes());
        st_bytes.extend_from_slice(&hf_data);
        std::fs::write(root.join("model.safetensors"), &st_bytes).unwrap();

        let hf_src = Source::open(&root).unwrap();
        let hf_model =
            Arc::new(ModularModel::load(&hf_src, Some(crate::WritePrecision::F32)).unwrap());

        // 打开 2 分片 GGUF（紧缩专家缓存预算 = 4096 字节，仅容 2 个专家以触发真实 LRU 淘汰！）
        let gguf = Arc::new(
            Gguf::from_storages(
                PathBuf::from("synthetic-qwen4-00001-of-00002.gguf"),
                vec![
                    Arc::new(MemoryStorage::new("s1", s1.finish())),
                    Arc::new(MemoryStorage::new("s2", s2)),
                ],
            )
            .unwrap(),
        );
        let gguf_model = Arc::new(load_qwen4_gguf(Arc::clone(&gguf), "qwen4exp", 4096).unwrap());
        assert_eq!(gguf_model.format_name(), "gguf");

        let tokens = [1u32, 5, 9, 2, 7, 13, 4];
        let mut hf_sess = hf_model.session(&Device::Cpu, 64).unwrap();
        let mut gg_sess = gguf_model.session(&Device::Cpu, 64).unwrap();
        let hf_logits = hf_sess.prefill_all_logits(&tokens).unwrap();
        let gg_logits = gg_sess.prefill_all_logits(&tokens).unwrap();
        assert_eq!(hf_logits.len(), gg_logits.len());
        let max_err = hf_logits
            .iter()
            .zip(&gg_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-5,
            "HF vs Split-GGUF Qwen4 最大误差过大：{max_err:e}"
        );

        // 逐 token decode 与批 prefill 对齐
        let mut step_sess = gguf_model.session(&Device::Cpu, 64).unwrap();
        for &tok in &tokens {
            step_sess.decode(tok).unwrap();
        }
        let step_last = step_sess.last_logits().unwrap();
        let batch_last = gg_sess.last_logits().unwrap();
        let step_err = step_last
            .iter()
            .zip(batch_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(step_err < 1e-5, "GGUF prefill vs decode 误差：{step_err:e}");

        // 专家页缓存严格守住 4096 字节上限并发生了真实 LRU 淘汰
        let stats = gguf_model.expert_cache_stats().unwrap();
        assert!(stats.used_bytes <= 4096, "缓存超限：{stats:?}");
        assert!(stats.evictions > 0, "紧缩预算下应触发 LRU 淘汰：{stats:?}");

        // 通过统一 Source::from_gguf + load_any 验证内嵌分词器与统一入口
        let gg_src = Source::from_gguf(gguf);
        let (decoder, tok, eos) = crate::load_any(&gg_src, None).unwrap();
        assert_eq!(decoder.config().layer_count, 4);
        assert_eq!(tok.get_vocab_size(true), vocab);
        assert_eq!(eos, vec![ple_eos]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dense_qwen3_gguf_loads_and_runs_through_unified_decoder() {
        let vocab = 16usize;
        let hidden = 32usize;
        let inter = 64usize;
        let head_count = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let q_dim = head_count * head_dim;
        let kv_dim = kv_heads * head_dim;

        let mut seed = 700u32;
        let mut next = |n: usize| {
            seed += 1;
            det_values(n, seed)
        };
        let bytes = GgufBuilder::new()
            .meta("general.architecture", MetaValue::String("qwen3".into()))
            .meta("qwen3.embedding_length", MetaValue::U32(hidden as u32))
            .meta("qwen3.feed_forward_length", MetaValue::U32(inter as u32))
            .meta("qwen3.block_count", MetaValue::U32(1))
            .meta(
                "qwen3.attention.head_count",
                MetaValue::U32(head_count as u32),
            )
            .meta(
                "qwen3.attention.head_count_kv",
                MetaValue::U32(kv_heads as u32),
            )
            .meta(
                "qwen3.attention.key_length",
                MetaValue::U32(head_dim as u32),
            )
            .meta("qwen3.context_length", MetaValue::U32(32))
            .meta(
                "qwen3.attention.layer_norm_rms_epsilon",
                MetaValue::F32(1e-6),
            )
            .meta("qwen3.rope.freq_base", MetaValue::F32(1_000_000.0))
            .meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()))
            .meta(
                "tokenizer.ggml.tokens",
                MetaValue::Array(
                    (0..vocab)
                        .map(|i| MetaValue::String(format!("w{i}")))
                        .collect(),
                ),
            )
            .meta("tokenizer.ggml.merges", MetaValue::Array(Vec::new()))
            .meta("tokenizer.ggml.eos_token_id", MetaValue::U32(0))
            .tensor(
                "token_embd.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                f32_bytes(&next(vocab * hidden)),
            )
            .tensor(
                "output_norm.weight",
                vec![hidden],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hidden]),
            )
            .tensor(
                "blk.0.attn_norm.weight",
                vec![hidden],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hidden]),
            )
            .tensor(
                "blk.0.attn_q.weight",
                vec![hidden, q_dim],
                GgmlType::F32,
                f32_bytes(&next(q_dim * hidden)),
            )
            .tensor(
                "blk.0.attn_k.weight",
                vec![hidden, kv_dim],
                GgmlType::F32,
                f32_bytes(&next(kv_dim * hidden)),
            )
            .tensor(
                "blk.0.attn_v.weight",
                vec![hidden, kv_dim],
                GgmlType::F32,
                f32_bytes(&next(kv_dim * hidden)),
            )
            .tensor(
                "blk.0.attn_output.weight",
                vec![q_dim, hidden],
                GgmlType::F32,
                f32_bytes(&next(hidden * q_dim)),
            )
            .tensor(
                "blk.0.attn_q_norm.weight",
                vec![head_dim],
                GgmlType::F32,
                f32_bytes(&vec![1.0; head_dim]),
            )
            .tensor(
                "blk.0.attn_k_norm.weight",
                vec![head_dim],
                GgmlType::F32,
                f32_bytes(&vec![1.0; head_dim]),
            )
            .tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hidden]),
            )
            .tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden, inter],
                GgmlType::F32,
                f32_bytes(&next(inter * hidden)),
            )
            .tensor(
                "blk.0.ffn_up.weight",
                vec![hidden, inter],
                GgmlType::F32,
                f32_bytes(&next(inter * hidden)),
            )
            .tensor(
                "blk.0.ffn_down.weight",
                vec![inter, hidden],
                GgmlType::F32,
                f32_bytes(&next(hidden * inter)),
            )
            .finish();

        let src =
            Source::from_storage(Arc::new(MemoryStorage::new("tiny-qwen3.gguf", bytes))).unwrap();
        let (decoder, tok, eos) = crate::load_any(&src, None).unwrap();
        assert_eq!(tok.get_vocab_size(true), vocab);
        assert_eq!(eos, vec![0]);
        let mut session = decoder.session(&Device::Cpu, 32).unwrap();
        session.prefill(&[1, 2, 3]).unwrap();
        let logits = session.last_logits().unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn muse_glimmer_gguf_resident_matches_paged_and_incremental() {
        let vocab = 16usize;
        let hidden = 16usize;
        let inter = 32usize;
        let num_layers = 4usize;
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 4usize;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let softcap = 20.0_f32;
        let mut seed = 0x51a7_u64;
        let mut next = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 33) as f32 / (u32::MAX as f32) - 0.5) * 0.4
                })
                .collect()
        };
        let tokens: Vec<MetaValue> = (0..vocab)
            .map(|i| MetaValue::String(format!("t{i}")))
            .collect();
        let pattern: Vec<MetaValue> = [1i32, 1, 1, 0].into_iter().map(MetaValue::I32).collect();

        let mut builder = GgufBuilder::new()
            .meta(
                "general.architecture",
                MetaValue::String("muse-glimmer".into()),
            )
            .meta(
                "muse-glimmer.block_count",
                MetaValue::U32(num_layers as u32),
            )
            .meta(
                "muse-glimmer.embedding_length",
                MetaValue::U32(hidden as u32),
            )
            .meta(
                "muse-glimmer.feed_forward_length",
                MetaValue::U32(inter as u32),
            )
            .meta(
                "muse-glimmer.attention.head_count",
                MetaValue::U32(num_heads as u32),
            )
            .meta(
                "muse-glimmer.attention.head_count_kv",
                MetaValue::U32(num_kv_heads as u32),
            )
            .meta(
                "muse-glimmer.attention.key_length",
                MetaValue::U32(head_dim as u32),
            )
            .meta(
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                MetaValue::F32(1e-5),
            )
            .meta("muse-glimmer.attention.sliding_window", MetaValue::U32(3))
            .meta(
                "muse-glimmer.attention.sliding_window_pattern",
                MetaValue::Array(pattern),
            )
            .meta("muse-glimmer.rope.freq_base", MetaValue::F32(500_000.0))
            .meta("muse-glimmer.rope.freq_base_swa", MetaValue::F32(500_000.0))
            .meta(
                "muse-glimmer.rope.dimension_count",
                MetaValue::U32(head_dim as u32),
            )
            .meta("muse-glimmer.logit_scale", MetaValue::F32(0.25))
            .meta(
                "muse-glimmer.final_logit_softcapping",
                MetaValue::F32(softcap),
            )
            .meta("muse-glimmer.context_length", MetaValue::U32(64))
            .meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()))
            .meta("tokenizer.ggml.pre", MetaValue::String("inkling2".into()))
            .meta("tokenizer.ggml.tokens", MetaValue::Array(tokens))
            .meta("tokenizer.ggml.merges", MetaValue::Array(Vec::new()))
            .meta("tokenizer.ggml.bos_token_id", MetaValue::U32(0))
            .meta("tokenizer.ggml.eos_token_id", MetaValue::U32(1))
            .meta("tokenizer.ggml.eot_token_id", MetaValue::U32(2))
            .meta("tokenizer.ggml.add_bos_token", MetaValue::U8(1))
            .tensor(
                "token_embd.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                f32_bytes(&next(vocab * hidden)),
            )
            .tensor(
                "output.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                f32_bytes(&next(vocab * hidden)),
            )
            .tensor(
                "output_norm.weight",
                vec![hidden],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hidden]),
            );

        for i in 0..num_layers {
            let b = format!("blk.{i}");
            builder = builder
                .tensor(
                    format!("{b}.attn_norm.weight"),
                    vec![hidden],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; hidden]),
                )
                .tensor(
                    format!("{b}.post_attention_norm.weight"),
                    vec![hidden],
                    GgmlType::F32,
                    f32_bytes(&next(hidden)),
                )
                .tensor(
                    format!("{b}.attn_q.weight"),
                    vec![hidden, q_dim],
                    GgmlType::F32,
                    f32_bytes(&next(q_dim * hidden)),
                )
                .tensor(
                    format!("{b}.attn_k.weight"),
                    vec![hidden, kv_dim],
                    GgmlType::F32,
                    f32_bytes(&next(kv_dim * hidden)),
                )
                .tensor(
                    format!("{b}.attn_v.weight"),
                    vec![hidden, kv_dim],
                    GgmlType::F32,
                    f32_bytes(&next(kv_dim * hidden)),
                )
                .tensor(
                    format!("{b}.attn_gate.weight"),
                    vec![hidden, q_dim],
                    GgmlType::F32,
                    f32_bytes(&next(q_dim * hidden)),
                )
                .tensor(
                    format!("{b}.attn_output.weight"),
                    vec![q_dim, hidden],
                    GgmlType::F32,
                    f32_bytes(&next(hidden * q_dim)),
                )
                .tensor(
                    format!("{b}.attn_q_norm.weight"),
                    vec![head_dim],
                    GgmlType::F32,
                    f32_bytes(&vec![1.2; head_dim]),
                )
                .tensor(
                    format!("{b}.attn_k_norm.weight"),
                    vec![head_dim],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; head_dim]),
                )
                .tensor(
                    format!("{b}.ffn_norm.weight"),
                    vec![hidden],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; hidden]),
                )
                .tensor(
                    format!("{b}.post_ffw_norm.weight"),
                    vec![hidden],
                    GgmlType::F32,
                    f32_bytes(&next(hidden)),
                )
                .tensor(
                    format!("{b}.ffn_gate.weight"),
                    vec![hidden, inter],
                    GgmlType::F32,
                    f32_bytes(&next(inter * hidden)),
                )
                .tensor(
                    format!("{b}.ffn_up.weight"),
                    vec![hidden, inter],
                    GgmlType::F32,
                    f32_bytes(&next(inter * hidden)),
                )
                .tensor(
                    format!("{b}.ffn_down.weight"),
                    vec![inter, hidden],
                    GgmlType::F32,
                    f32_bytes(&next(hidden * inter)),
                );
        }
        let bytes = builder.finish();
        let gguf = Arc::new(
            Gguf::from_storage(Arc::new(MemoryStorage::new("tiny-muse.gguf", bytes))).unwrap(),
        );
        let summary = inspect_gguf_config(&gguf).unwrap();
        assert_eq!(summary.layer_count, num_layers);
        assert_eq!(summary.rope_mode, RopeMode::Interleaved);
        assert_eq!(gguf_bos_id_if_requested(&gguf), Some(0));
        assert_eq!(gguf_eos_ids(&gguf), vec![1, 2]);

        let seq = [0u32, 3, 5, 7, 9, 11];
        let resident =
            load_modular_dense_gguf(Arc::clone(&gguf), "muse-glimmer", usize::MAX).unwrap();
        let paged = load_modular_dense_gguf(Arc::clone(&gguf), "muse-glimmer", 0).unwrap();
        let mut s_res = Arc::new(resident).session(&Device::Cpu, 32).unwrap();
        let mut s_pag = Arc::new(paged).session(&Device::Cpu, 32).unwrap();
        let l_res = s_res.prefill_all_logits(&seq).unwrap();
        let l_pag = s_pag.prefill_all_logits(&seq).unwrap();
        assert_eq!(l_res, l_pag);
        assert!(l_res.iter().all(|v| v.is_finite() && v.abs() < softcap));

        // 逐 token 增量解码跨 SWA 窗口（window=3, seq=6）与整段 prefill 一致
        s_pag.reset();
        let mut stepped = Vec::with_capacity(l_res.len());
        for &tok in &seq {
            s_pag.decode(tok).unwrap();
            stepped.extend_from_slice(s_pag.last_logits().unwrap());
        }
        for (i, (a, b)) in l_res.iter().zip(&stepped).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * (1.0 + a.abs()),
                "第 {i} 个 logit 不一致：{a} vs {b}"
            );
        }
    }
}
