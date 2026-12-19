//! 流式 GGUF → 原生 `.nncoss` 模型包转换器与量化／MoE `.nncoss` 加载器。
//!
//! 设计目标：
//! - 任何单文件或多分片 `.gguf`（无论是 35B-A3B 稀疏 MoE + PLE，还是标准 Llama / Qwen2 / Qwen3 /
//!   Mistral 稠密模型）都可通过 `nncoss pack` 低内存流式打包为原生 `.nncoss` 模型包（32 GiB 模型
//!   打包峰值内存 < 128 MiB）；
//! - 预序列化 `tokenizer.json` 与归一化 `config.json` 写入包内 `files`，消除冷启动时对 25 万词表
//!   GGUF 元数据的重复解析与 JSON 拼装；
//! - MoE 层的 3D 专家（`gate` / `up` / `down`）重排为 4 KiB 页对齐的连续单专家页（`expert_pages`），
//!   运行时冷专家仅需 1 次无 `bzero` `pread` 直入零拷贝 `GgmlSlab`，自动跳过末尾 MTP 草稿层；
//! - 支持 `--precision native`（无损保留 GGML 分块编码，数值与源 GGUF 逐位一致）、`q4`（重排为原生
//!   `nncoss::Q4` 以命中 AVX2 / WASM SIMD128 / Vulkan GPU）、`int8` 与 `f32`。

use std::path::Path;
use std::sync::Arc;

use nncoss_core::dense::Config;
use nncoss_core::gguf::{GgmlType, Gguf, GgufMatrix};
use nncoss_core::{RopeMode, Weight, WritePrecision};
use nncoss_nn::layers::{
    Activation, CausalDepthwiseConv1d, GatedDeltaNet, GroupedRmsNorm, HeadGrouping,
    HyperConnection, Linear, LinearPrecision, Mlp, NgramPle, PackageNgramTable, PagedExpertCache,
    PagedQuantExperts, PartialRope, PleConfig, QsaAttention, QsaIndexer, RmsNorm, RmsNormGated,
    SparseMoe,
};
use nncoss_nn::package::{
    Content, EXPERT_PAGE_ALIGN, ExpertPagesSpec, Package, PackageBuilder, Packed, QuantEncoding,
};
use nncoss_nn::tokenizer::gguf_tokenizer_json;
use serde_json::{Value, json};

use crate::decoder::Decoder;
use crate::gguf::{
    ParsedQwen4, gguf_eos_ids, load_dense_gguf, parse_dense_config, parse_qwen4_config,
};
use crate::model::{LayerWeights, Model, ModelWriter};
use crate::modular::{
    EmbeddingLookup, Ffn, FinalMixer, LayerKind, LayerSlot, LmHead, ModularConfig, ModularLayer,
    ModularModel, ModularParts, Residual, SeqMixer,
};
use crate::sparse::ColumnWeights;
use crate::task::{DECODER, KIND, TOKENIZER, WEIGHTS};

/// `nncoss pack` 打包 GGUF 时的存储精度策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackPrecision {
    /// 无损保留源 GGUF 压缩块，重排为 `.nncoss` 4 KiB 连续专家页与预构建分词器（GGUF 默认）。
    Native,
    /// 重编码为原生 `nncoss::Q4`（每 32 列一组，支持 AVX2 / WASM SIMD128 / Vulkan GPU `GEMM_Q4`）。
    Q4,
    /// 编码为原生 `nncoss` INT8（块长 32；稠密模型写出标准 `.nncossllm` INT8 解码器）。
    Int8,
    /// 编码为 `f32`（稠密模型写出标准 `.nncossllm` f32 解码器，主要用于数值对拍）。
    F32,
}

impl PackPrecision {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Q4 => "q4",
            Self::Int8 => "int8",
            Self::F32 => "f32",
        }
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "native" => Ok(Self::Native),
            "q4" => Ok(Self::Q4),
            "int8" => Ok(Self::Int8),
            "f32" => Ok(Self::F32),
            other => Err(format!("精度只能是 native、q4、int8 或 f32，不是“{other}”")),
        }
    }

    fn target_matrix_encoding(self, src_ty: GgmlType) -> QuantEncoding {
        match self {
            Self::Native => QuantEncoding::Ggml(src_ty),
            Self::Q4 => QuantEncoding::Q4,
            Self::Int8 => QuantEncoding::Q8_32,
            Self::F32 => QuantEncoding::Ggml(GgmlType::F32),
        }
    }
}

/// 将单文件或多分片 GGUF 流式打包为原生 `.nncoss` 模型包。
pub fn pack_gguf(input: &Path, output: &Path, precision: PackPrecision) -> Result<Packed, String> {
    pack_gguf_with_options(input, output, precision, None, None)
}

/// 将单文件或多分片 GGUF 打包为原生 `.nncoss`（支持显式 `--tokenizer` 与 `--max-context` 覆盖）。
pub fn pack_gguf_with_options(
    input: &Path,
    output: &Path,
    precision: PackPrecision,
    tokenizer_override: Option<&Path>,
    max_context_override: Option<usize>,
) -> Result<Packed, String> {
    let gguf = Arc::new(Gguf::open(input)?);
    let arch = gguf
        .architecture()
        .ok_or_else(|| format!("GGUF {} 缺少 general.architecture 元数据", input.display()))?
        .to_string();
    let tokenizer_bytes = if let Some(tok_path) = tokenizer_override {
        std::fs::read(tok_path)
            .map_err(|e| format!("读取分词器 {} 失败：{e}", tok_path.display()))?
    } else {
        gguf_tokenizer_json(&gguf)?
    };

    match arch.as_str() {
        "qwen4exp" | "qwen4moe" => pack_qwen4_gguf(gguf, &arch, tokenizer_bytes, output, precision),
        "llama" | "qwen2" | "qwen3" | "mistral" => pack_dense_gguf(
            gguf,
            &arch,
            tokenizer_bytes,
            output,
            precision,
            max_context_override,
        ),
        other => Err(format!(
            "GGUF {} 的架构 {other} 暂不支持打包（支持：qwen4exp、qwen4moe、llama、qwen2、qwen3、mistral）",
            input.display()
        )),
    }
}

// ============================================================================
// 1. 辅助编码与流式写入
// ============================================================================

fn encode_f32_matrix(
    values: &[f32],
    rows: usize,
    cols: usize,
    enc: QuantEncoding,
) -> Result<Vec<u8>, String> {
    match enc {
        QuantEncoding::Q4 => {
            nncoss_core::q4::encode_least_squares(values, rows, cols).map_err(|e| e.to_string())
        }
        QuantEncoding::Q8_32 => Ok(nncoss_core::q8::encode(values, rows, cols, 32)),
        QuantEncoding::Q8_64 => Ok(nncoss_core::q8::encode(values, rows, cols, 64)),
        QuantEncoding::Ggml(GgmlType::F32) => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        QuantEncoding::Ggml(other) => Err(format!(
            "无法将 f32 矩阵重编码为 GGML 类型 {}（原生块请使用 --precision native）",
            other.name()
        )),
    }
}

fn add_gguf_tensor_raw<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    src_name: &str,
    dst_name: &str,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let info = gguf.tensor_info(src_name)?;
    let enc = QuantEncoding::Ggml(info.ty);
    let length = info.byte_size as u64;
    let g = Arc::clone(gguf);
    let src = src_name.to_string();
    builder.quant_tensor(
        WEIGHTS,
        dst_name,
        enc,
        rows,
        cols,
        Content::RawStream {
            length,
            write: Box::new(move |out| g.copy_tensor_bytes(&src, out)),
        },
    )?;
    Ok(())
}

fn add_gguf_matrix_projected<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    src_name: &str,
    dst_name: &str,
    rows: usize,
    cols: usize,
    precision: PackPrecision,
) -> Result<(), String> {
    let info = gguf.tensor_info(src_name)?;
    let enc = precision.target_matrix_encoding(info.ty);
    let length = enc
        .byte_len(rows, cols)
        .ok_or_else(|| format!("{dst_name} 量化字节长度溢出"))? as u64;
    let g = Arc::clone(gguf);
    let src = src_name.to_string();
    builder.quant_tensor(
        WEIGHTS,
        dst_name,
        enc,
        rows,
        cols,
        Content::RawStream {
            length,
            write: Box::new(move |out| {
                if matches!(precision, PackPrecision::Native) {
                    g.copy_tensor_bytes(&src, out)
                } else {
                    let mat = g.read_matrix(&src)?;
                    let vals = mat.into_f32();
                    let encoded = encode_f32_matrix(&vals, rows, cols, enc)?;
                    out.write_all(&encoded)
                        .map_err(|e| format!("写出 {src} 失败：{e}"))
                }
            }),
        },
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_gguf_rows_projected<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    src_name: &str,
    row_start: usize,
    row_count: usize,
    cols: usize,
    dst_name: &str,
    precision: PackPrecision,
) -> Result<(), String> {
    let info = gguf.tensor_info(src_name)?;
    let enc = precision.target_matrix_encoding(info.ty);
    let length = enc
        .byte_len(row_count, cols)
        .ok_or_else(|| format!("{dst_name} 切片量化长度溢出"))? as u64;
    let g = Arc::clone(gguf);
    let src = src_name.to_string();
    builder.quant_tensor(
        WEIGHTS,
        dst_name,
        enc,
        row_count,
        cols,
        Content::RawStream {
            length,
            write: Box::new(move |out| {
                if matches!(precision, PackPrecision::Native) {
                    g.copy_matrix_rows(&src, row_start, row_count, out)
                } else {
                    let mat = g.read_matrix_rows(&src, row_start, row_count)?;
                    let vals = mat.into_f32();
                    let encoded = encode_f32_matrix(&vals, row_count, cols, enc)?;
                    out.write_all(&encoded)
                        .map_err(|e| format!("写出 {src}[{row_start}..] 失败：{e}"))
                }
            }),
        },
    )?;
    Ok(())
}

fn add_gguf_vec_f32<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    src_name: &str,
    dst_name: &str,
    expected_len: usize,
) -> Result<(), String> {
    let info = gguf.tensor_info(src_name)?;
    let total: usize = info.dims.iter().product();
    if total != expected_len {
        return Err(format!(
            "GGUF 张量 {src_name} 元素数 {total} 与期望 {expected_len} 不符"
        ));
    }
    let length = (expected_len * 4) as u64;
    let g = Arc::clone(gguf);
    let src = src_name.to_string();
    let is_f32 = info.ty == GgmlType::F32;
    builder.quant_tensor(
        WEIGHTS,
        dst_name,
        QuantEncoding::Ggml(GgmlType::F32),
        1,
        expected_len,
        Content::RawStream {
            length,
            write: Box::new(move |out| {
                if is_f32 {
                    g.copy_tensor_bytes(&src, out)
                } else {
                    let vals = g.read_tensor_f32(&src)?;
                    let mut buf = Vec::with_capacity(vals.len() * 4);
                    for v in vals {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    out.write_all(&buf)
                        .map_err(|e| format!("写出 {src} 失败：{e}"))
                }
            }),
        },
    )?;
    Ok(())
}

fn add_hc_gguf<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    prefix: &str,
    parsed: &ParsedQwen4,
    use_combine: bool,
    precision: PackPrecision,
) -> Result<(), String> {
    let hc_count = parsed.modular.hc_count;
    let hidden_size = parsed.modular.hidden_size;
    let low_rank = parsed.hc_low_rank;
    let hc_hidden = hc_count * hidden_size;
    add_gguf_vec_f32(
        builder,
        gguf,
        &format!("{prefix}_norm.weight"),
        &format!("{prefix}_norm.weight"),
        hc_hidden,
    )?;
    let merged = format!("{prefix}_down_inject.weight");
    if use_combine && gguf.contains(&merged) {
        add_gguf_rows_projected(
            builder,
            gguf,
            &merged,
            0,
            low_rank,
            hc_hidden,
            &format!("{prefix}_down.weight"),
            precision,
        )?;
        add_gguf_rows_projected(
            builder,
            gguf,
            &merged,
            low_rank,
            hc_count,
            hc_hidden,
            &format!("{prefix}_inject.weight"),
            PackPrecision::Native, // 小投影保留原精度（通常 F32）
        )?;
    } else {
        add_gguf_matrix_projected(
            builder,
            gguf,
            &format!("{prefix}_down.weight"),
            &format!("{prefix}_down.weight"),
            low_rank,
            hc_hidden,
            precision,
        )?;
        if use_combine {
            add_gguf_matrix_projected(
                builder,
                gguf,
                &format!("{prefix}_inject.weight"),
                &format!("{prefix}_inject.weight"),
                hc_count,
                hc_hidden,
                PackPrecision::Native,
            )?;
        }
    }
    add_gguf_matrix_projected(
        builder,
        gguf,
        &format!("{prefix}_up.weight"),
        &format!("{prefix}_up.weight"),
        hc_hidden,
        low_rank,
        precision,
    )?;
    Ok(())
}

// ============================================================================
// 2. Qwen4-MoE (`qwen4exp` / `qwen4moe`) 流式打包
// ============================================================================

fn infer_qwen4_format_label(gguf: &Gguf, precision: PackPrecision) -> String {
    match precision {
        PackPrecision::Native => {
            // 取专家 gate 或首层权重类型作为直观格式标签，例如 nncoss-q4_k
            let sample_ty = gguf
                .tensor_info("blk.0.ffn_gate_exps.weight")
                .or_else(|_| gguf.tensor_info("blk.0.ffn_gate_up_exps.weight"))
                .or_else(|_| gguf.tensor_info("blk.0.attn_qkv.weight"))
                .or_else(|_| gguf.tensor_info("token_embd.weight"))
                .map(|i| i.ty.lower_name())
                .unwrap_or("native");
            format!("nncoss-{sample_ty}")
        }
        PackPrecision::Q4 => "q4".to_string(),
        PackPrecision::Int8 => "int8".to_string(),
        PackPrecision::F32 => "f32".to_string(),
    }
}

fn build_qwen4_config_json(
    parsed: &ParsedQwen4,
    gguf: &Gguf,
    ple_scale: f32,
    format_label: &str,
) -> Value {
    let cfg = &parsed.modular;
    let layer_types: Vec<&str> = cfg
        .layer_types
        .iter()
        .map(|k| match k {
            LayerKind::LinearAttention => "linear_attention",
            LayerKind::FullAttention => "full_attention",
            LayerKind::GatedAttention => "gated_attention",
        })
        .collect();
    let mut obj = serde_json::Map::new();
    obj.insert("model_type".into(), json!("qwen4_moe_text"));
    obj.insert("nncoss_layout".into(), json!("modular_quant_v1"));
    obj.insert("format_label".into(), json!(format_label));
    obj.insert("vocab_size".into(), json!(cfg.vocab_size));
    obj.insert("hidden_size".into(), json!(cfg.hidden_size));
    obj.insert("num_hidden_layers".into(), json!(cfg.num_layers));
    obj.insert("num_attention_heads".into(), json!(cfg.num_heads));
    obj.insert("num_key_value_heads".into(), json!(cfg.num_kv_heads));
    obj.insert("head_dim".into(), json!(cfg.head_dim));
    obj.insert("moe_intermediate_size".into(), json!(cfg.intermediate_size));
    obj.insert(
        "shared_intermediate_size".into(),
        json!(parsed.shared_intermediate),
    );
    obj.insert("max_position_embeddings".into(), json!(cfg.max_context));
    obj.insert("rms_norm_eps".into(), json!(cfg.rms_norm_eps));
    obj.insert("rope_theta".into(), json!(cfg.rope_theta));
    obj.insert(
        "partial_rotary_factor".into(),
        json!(cfg.partial_rotary_factor),
    );
    obj.insert("tie_word_embeddings".into(), json!(cfg.tie_word_embeddings));
    obj.insert("hc_count".into(), json!(cfg.hc_count));
    obj.insert("hc_low_rank".into(), json!(parsed.hc_low_rank));
    obj.insert("layer_types".into(), json!(layer_types));
    if let Some(dn) = cfg.delta_net {
        obj.insert("linear_num_key_heads".into(), json!(dn.num_k_heads));
        obj.insert("linear_num_value_heads".into(), json!(dn.num_v_heads));
        obj.insert("linear_key_head_dim".into(), json!(dn.head_k_dim));
        obj.insert("linear_value_head_dim".into(), json!(dn.head_v_dim));
        obj.insert("linear_conv_kernel_dim".into(), json!(dn.conv_kernel_size));
        obj.insert(
            "output_gate_type".into(),
            json!(match dn.output_gate {
                Activation::Sigmoid => "sigmoid",
                _ => "silu",
            }),
        );
        obj.insert(
            "head_grouping".into(),
            json!(match dn.head_grouping {
                HeadGrouping::Tiled => "tiled",
                HeadGrouping::Grouped => "grouped",
            }),
        );
    }
    if let Some(qsa) = cfg.qsa {
        obj.insert("indexer_n_heads".into(), json!(qsa.indexer_n_heads));
        obj.insert("indexer_kv_heads".into(), json!(qsa.indexer_kv_heads));
        obj.insert("indexer_head_dim".into(), json!(qsa.indexer_head_dim));
        obj.insert("indexer_budget".into(), json!(qsa.indexer_budget));
        obj.insert(
            "indexer_compress_ratio".into(),
            json!(qsa.indexer_compress_ratio),
        );
    }
    obj.insert("num_experts".into(), json!(cfg.num_experts));
    obj.insert("num_experts_per_tok".into(), json!(cfg.num_experts_per_tok));
    obj.insert("norm_topk_prob".into(), json!(cfg.norm_topk_prob));
    obj.insert("ple_layer_ids".into(), json!(cfg.ple_layer_ids));
    obj.insert("ple_layers_0based".into(), json!(parsed.ple_layers_0based));
    obj.insert("ple_embed_dim".into(), json!(cfg.ple_embed_dim));
    obj.insert(
        "ple_conv_kernel_size".into(),
        json!(cfg.ple_conv_kernel_size),
    );
    obj.insert("ngram_size".into(), json!(cfg.ngram_size));
    obj.insert("heads_per_ngram".into(), json!(cfg.heads_per_ngram));
    obj.insert(
        "ngram_vocab_size_base".into(),
        json!(cfg.ngram_vocab_size_base),
    );
    obj.insert("ple_eos_token_id".into(), json!(parsed.ple_eos));
    obj.insert("ple_scale".into(), json!(ple_scale));
    if let Some(ref v) = parsed.ple_multipliers {
        obj.insert("ple_multipliers".into(), json!(v));
    }
    if let Some(ref v) = parsed.ple_head_offsets {
        obj.insert("ple_head_offsets".into(), json!(v));
    }
    if let Some(ref v) = parsed.ple_head_vocab_sizes {
        obj.insert("ple_head_vocab_sizes".into(), json!(v));
    }
    obj.insert("eos_token_id".into(), json!(cfg.eos_token_ids));
    if let Some(name) = gguf.meta("general.name").and_then(|v| v.as_str()) {
        obj.insert("source_name".into(), json!(name));
    }
    Value::Object(obj)
}

fn pack_qwen4_gguf(
    gguf: Arc<Gguf>,
    arch: &str,
    tokenizer_bytes: Vec<u8>,
    output: &Path,
    precision: PackPrecision,
) -> Result<Packed, String> {
    let parsed = parse_qwen4_config(&gguf, arch)?;
    let cfg = &parsed.modular;
    let ple_scale =
        if !parsed.ple_layers_0based.is_empty() && gguf.contains("per_layer_token_embd.scale") {
            gguf.read_tensor_f32("per_layer_token_embd.scale")?
                .first()
                .copied()
                .unwrap_or(1.0)
        } else {
            1.0
        };
    let format_label = infer_qwen4_format_label(&gguf, precision);
    let config_json = serde_json::to_vec_pretty(&build_qwen4_config_json(
        &parsed,
        &gguf,
        ple_scale,
        &format_label,
    ))
    .map_err(|e| format!("序列化 config.json 失败：{e}"))?;

    let mut builder = PackageBuilder::new(KIND);
    builder.format_label(format_label);
    builder.file("config.json", Content::Bytes(config_json))?;
    builder.file(TOKENIZER, Content::Bytes(tokenizer_bytes))?;

    // 词嵌入：独立 output.weight 时仅按行查表，无损流式直拷（零峰值内存）；共享时按目标精度存储。
    if gguf.contains("output.weight") {
        add_gguf_tensor_raw(
            &mut builder,
            &gguf,
            "token_embd.weight",
            "token_embd.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?;
        // LM Head（在 Q4 模式下使用 Q8_32 保持输出分布高精度并命中 GPU GEMM32，其余走目标精度）
        let head_prec = if matches!(precision, PackPrecision::Q4) {
            PackPrecision::Int8
        } else {
            precision
        };
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            "output.weight",
            "output.weight",
            cfg.vocab_size,
            cfg.hidden_size,
            head_prec,
        )?;
    } else {
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            "token_embd.weight",
            "token_embd.weight",
            cfg.vocab_size,
            cfg.hidden_size,
            precision,
        )?;
    }

    // 20B 级 PLE 表：8 MiB 分块无损流式直拷，运行时零常驻内存单行 pread
    if !parsed.ple_layers_0based.is_empty() {
        let info = gguf.tensor_info("per_layer_token_embd.weight")?;
        let [dim, total_rows] = info.dims[..] else {
            return Err(format!(
                "per_layer_token_embd.weight 形状 {:?} 不是二维表",
                info.dims
            ));
        };
        add_gguf_tensor_raw(
            &mut builder,
            &gguf,
            "per_layer_token_embd.weight",
            "per_layer_token_embd.weight",
            total_rows,
            dim,
        )?;
    }

    // 主干层（仅 0..cfg.num_layers，自动跳过末尾 MTP 草稿层！）
    for (layer_idx, &kind) in cfg.layer_types.iter().enumerate() {
        let blk = format!("blk.{layer_idx}");

        // 1) PLE
        if parsed.ple_layers_0based.contains(&layer_idx) {
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ple_key.weight"),
                &format!("{blk}.ple_key.weight"),
                hc_hidden,
                cfg.ple_embed_dim,
                precision,
            )?;
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ple_value.weight"),
                &format!("{blk}.ple_value.weight"),
                cfg.hidden_size,
                cfg.ple_embed_dim,
                precision,
            )?;
            for norm in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.{norm}.weight"),
                    &format!("{blk}.{norm}.weight"),
                    hc_hidden,
                )?;
            }
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.ple_conv1d.weight"),
                &format!("{blk}.ple_conv1d.weight"),
                hc_hidden * cfg.ple_conv_kernel_size,
            )?;
        }

        // 2) seq_residual
        if cfg.hc_count > 1 {
            add_hc_gguf(
                &mut builder,
                &gguf,
                &format!("{blk}.hc_attn"),
                &parsed,
                true,
                precision,
            )?;
        } else {
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_norm.weight"),
                &format!("{blk}.attn_norm.weight"),
                cfg.hidden_size,
            )?;
        }

        // 3) seq_mixer
        match kind {
            LayerKind::LinearAttention => {
                let dn = cfg.delta_net.ok_or("缺少 linear_attention 配置")?;
                let key_dim = dn.num_k_heads * dn.head_k_dim;
                let value_dim = dn.num_v_heads * dn.head_v_dim;
                let conv_dim = key_dim * 2 + value_dim;

                let qkvz = format!("{blk}.attn_qkv_gate.weight");
                if gguf.contains(&qkvz) {
                    add_gguf_rows_projected(
                        &mut builder,
                        &gguf,
                        &qkvz,
                        0,
                        conv_dim,
                        cfg.hidden_size,
                        &format!("{blk}.attn_qkv.weight"),
                        precision,
                    )?;
                    add_gguf_rows_projected(
                        &mut builder,
                        &gguf,
                        &qkvz,
                        conv_dim,
                        value_dim,
                        cfg.hidden_size,
                        &format!("{blk}.attn_gate.weight"),
                        precision,
                    )?;
                } else {
                    add_gguf_matrix_projected(
                        &mut builder,
                        &gguf,
                        &format!("{blk}.attn_qkv.weight"),
                        &format!("{blk}.attn_qkv.weight"),
                        conv_dim,
                        cfg.hidden_size,
                        precision,
                    )?;
                    add_gguf_matrix_projected(
                        &mut builder,
                        &gguf,
                        &format!("{blk}.attn_gate.weight"),
                        &format!("{blk}.attn_gate.weight"),
                        value_dim,
                        cfg.hidden_size,
                        precision,
                    )?;
                }

                let ba = format!("{blk}.ssm_beta_alpha.weight");
                if gguf.contains(&ba) {
                    add_gguf_rows_projected(
                        &mut builder,
                        &gguf,
                        &ba,
                        0,
                        dn.num_v_heads,
                        cfg.hidden_size,
                        &format!("{blk}.ssm_beta.weight"),
                        PackPrecision::Native,
                    )?;
                    add_gguf_rows_projected(
                        &mut builder,
                        &gguf,
                        &ba,
                        dn.num_v_heads,
                        dn.num_v_heads,
                        cfg.hidden_size,
                        &format!("{blk}.ssm_alpha.weight"),
                        PackPrecision::Native,
                    )?;
                } else {
                    add_gguf_matrix_projected(
                        &mut builder,
                        &gguf,
                        &format!("{blk}.ssm_beta.weight"),
                        &format!("{blk}.ssm_beta.weight"),
                        dn.num_v_heads,
                        cfg.hidden_size,
                        PackPrecision::Native,
                    )?;
                    add_gguf_matrix_projected(
                        &mut builder,
                        &gguf,
                        &format!("{blk}.ssm_alpha.weight"),
                        &format!("{blk}.ssm_alpha.weight"),
                        dn.num_v_heads,
                        cfg.hidden_size,
                        PackPrecision::Native,
                    )?;
                }
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ssm_conv1d.weight"),
                    &format!("{blk}.ssm_conv1d.weight"),
                    conv_dim * dn.conv_kernel_size,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ssm_a"),
                    &format!("{blk}.ssm_a"),
                    dn.num_v_heads,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ssm_dt.bias"),
                    &format!("{blk}.ssm_dt.bias"),
                    dn.num_v_heads,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ssm_norm.weight"),
                    &format!("{blk}.ssm_norm.weight"),
                    dn.head_v_dim,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ssm_out.weight"),
                    &format!("{blk}.ssm_out.weight"),
                    cfg.hidden_size,
                    value_dim,
                    precision,
                )?;
            }
            LayerKind::FullAttention => {
                let qsa = cfg.qsa.ok_or("缺少 full_attention 配置")?;
                let q_dim = qsa.num_heads * qsa.head_dim;
                let kv_dim = qsa.num_kv_heads * qsa.head_dim;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_q.weight"),
                    &format!("{blk}.attn_q.weight"),
                    q_dim * 2,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_k.weight"),
                    &format!("{blk}.attn_k.weight"),
                    kv_dim,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_v.weight"),
                    &format!("{blk}.attn_v.weight"),
                    kv_dim,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_output.weight"),
                    &format!("{blk}.attn_output.weight"),
                    cfg.hidden_size,
                    q_dim,
                    precision,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_q_norm.weight"),
                    &format!("{blk}.attn_q_norm.weight"),
                    qsa.head_dim,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.attn_k_norm.weight"),
                    &format!("{blk}.attn_k_norm.weight"),
                    qsa.head_dim,
                )?;
                let idx_q = qsa.indexer_n_heads * qsa.indexer_head_dim;
                let idx_k = qsa.indexer_kv_heads * qsa.indexer_head_dim;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.indexer.q_proj.weight"),
                    &format!("{blk}.indexer.q_proj.weight"),
                    idx_q,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.indexer.k_proj.weight"),
                    &format!("{blk}.indexer.k_proj.weight"),
                    idx_k,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.indexer.q_norm.weight"),
                    &format!("{blk}.indexer.q_norm.weight"),
                    qsa.indexer_head_dim,
                )?;
                add_gguf_vec_f32(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.indexer.k_norm.weight"),
                    &format!("{blk}.indexer.k_norm.weight"),
                    qsa.indexer_head_dim,
                )?;
            }
            LayerKind::GatedAttention => {
                return Err(
                    "GatedAttention 暂不支持打包为 Qwen4 量化模型包，请直接使用 GGUF".into(),
                );
            }
        }

        // 4) ffn_residual
        if cfg.hc_count > 1 {
            add_hc_gguf(
                &mut builder,
                &gguf,
                &format!("{blk}.hc_ffn"),
                &parsed,
                true,
                precision,
            )?;
        } else {
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.ffn_norm.weight"),
                &format!("{blk}.ffn_norm.weight"),
                cfg.hidden_size,
            )?;
        }

        // 5) ffn（MoE 专家重排为 4 KiB 对齐 1-pread 连续专家页！）
        if cfg.num_experts > 0 {
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ffn_gate_inp.weight"),
                &format!("{blk}.ffn_gate_inp.weight"),
                cfg.num_experts,
                cfg.hidden_size,
                PackPrecision::Native, // 路由权重保留原精度
            )?;
            add_moe_expert_pages(&mut builder, &gguf, &blk, precision)?;

            if gguf.contains(&format!("{blk}.ffn_gate_shexp.weight")) {
                let sh = parsed.shared_intermediate;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ffn_gate_shexp.weight"),
                    &format!("{blk}.ffn_gate_shexp.weight"),
                    sh,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ffn_up_shexp.weight"),
                    &format!("{blk}.ffn_up_shexp.weight"),
                    sh,
                    cfg.hidden_size,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ffn_down_shexp.weight"),
                    &format!("{blk}.ffn_down_shexp.weight"),
                    cfg.hidden_size,
                    sh,
                    precision,
                )?;
                add_gguf_matrix_projected(
                    &mut builder,
                    &gguf,
                    &format!("{blk}.ffn_gate_inp_shexp.weight"),
                    &format!("{blk}.ffn_gate_inp_shexp.weight"),
                    1,
                    cfg.hidden_size,
                    PackPrecision::Native,
                )?;
            }
        } else {
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ffn_gate.weight"),
                &format!("{blk}.ffn_gate.weight"),
                cfg.intermediate_size,
                cfg.hidden_size,
                precision,
            )?;
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ffn_up.weight"),
                &format!("{blk}.ffn_up.weight"),
                cfg.intermediate_size,
                cfg.hidden_size,
                precision,
            )?;
            add_gguf_matrix_projected(
                &mut builder,
                &gguf,
                &format!("{blk}.ffn_down.weight"),
                &format!("{blk}.ffn_down.weight"),
                cfg.hidden_size,
                cfg.intermediate_size,
                precision,
            )?;
        }
    }

    // 最终汇聚层
    if cfg.hc_count > 1 {
        add_hc_gguf(&mut builder, &gguf, "output_hc", &parsed, false, precision)?;
    } else {
        add_gguf_vec_f32(
            &mut builder,
            &gguf,
            "output_norm.weight",
            "output_norm.weight",
            cfg.hidden_size,
        )?;
    }

    builder.finish(output)
}

fn add_moe_expert_pages<'a>(
    builder: &mut PackageBuilder<'a>,
    gguf: &Arc<Gguf>,
    blk: &str,
    precision: PackPrecision,
) -> Result<(), String> {
    let down_name = format!("{blk}.ffn_down_exps.weight");
    let down_info = gguf.tensor_info(&down_name)?;
    let [intermediate, hidden, num_experts] = down_info.dims[..] else {
        return Err(format!(
            "{down_name} 形状 {:?} 不是 3D 专家权重",
            down_info.dims
        ));
    };
    let gate_name = format!("{blk}.ffn_gate_exps.weight");
    let up_name = format!("{blk}.ffn_up_exps.weight");
    let gate_up_name = format!("{blk}.ffn_gate_up_exps.weight");

    let down_enc = precision.target_matrix_encoding(down_info.ty);
    if gguf.contains(&gate_name) && gguf.contains(&up_name) {
        let g_info = gguf.tensor_info(&gate_name)?;
        let u_info = gguf.tensor_info(&up_name)?;
        let g_enc = precision.target_matrix_encoding(g_info.ty);
        let u_enc = precision.target_matrix_encoding(u_info.ty);
        let spec =
            ExpertPagesSpec::new_split(num_experts, hidden, intermediate, g_enc, u_enc, down_enc)?;
        let total = spec.total_bytes().ok_or("expert_pages 长度溢出")?;
        let pad_len = spec.page_bytes - (spec.gate_bytes + spec.up_bytes + spec.down_bytes);
        let g = Arc::clone(gguf);
        builder.expert_pages(
            WEIGHTS,
            blk,
            spec,
            Content::RawStream {
                length: total,
                write: Box::new(move |out| {
                    let zeros = [0u8; EXPERT_PAGE_ALIGN as usize];
                    let mut scratch = Vec::new();
                    for exp in 0..num_experts {
                        if matches!(precision, PackPrecision::Native) {
                            g.copy_expert_slice(&gate_name, exp, &mut scratch, out)?;
                            g.copy_expert_slice(&up_name, exp, &mut scratch, out)?;
                            g.copy_expert_slice(&down_name, exp, &mut scratch, out)?;
                        } else {
                            let gm = g.read_expert_slice(&gate_name, exp)?.into_f32();
                            let um = g.read_expert_slice(&up_name, exp)?.into_f32();
                            let dm = g.read_expert_slice(&down_name, exp)?.into_f32();
                            out.write_all(&encode_f32_matrix(&gm, intermediate, hidden, g_enc)?)
                                .map_err(|e| format!("写出专家 gate 失败：{e}"))?;
                            out.write_all(&encode_f32_matrix(&um, intermediate, hidden, u_enc)?)
                                .map_err(|e| format!("写出专家 up 失败：{e}"))?;
                            out.write_all(&encode_f32_matrix(&dm, hidden, intermediate, down_enc)?)
                                .map_err(|e| format!("写出专家 down 失败：{e}"))?;
                        }
                        if pad_len > 0 {
                            out.write_all(&zeros[..pad_len])
                                .map_err(|e| format!("写出专家页对齐填充失败：{e}"))?;
                        }
                    }
                    Ok(())
                }),
            },
        )?;
    } else if gguf.contains(&gate_up_name) {
        let gu_info = gguf.tensor_info(&gate_up_name)?;
        let gu_enc = precision.target_matrix_encoding(gu_info.ty);
        let spec = ExpertPagesSpec::new_fused(num_experts, hidden, intermediate, gu_enc, down_enc)?;
        let total = spec.total_bytes().ok_or("expert_pages 长度溢出")?;
        let pad_len = spec.page_bytes - (spec.gate_bytes + spec.down_bytes);
        let g = Arc::clone(gguf);
        builder.expert_pages(
            WEIGHTS,
            blk,
            spec,
            Content::RawStream {
                length: total,
                write: Box::new(move |out| {
                    let zeros = [0u8; EXPERT_PAGE_ALIGN as usize];
                    let mut scratch = Vec::new();
                    for exp in 0..num_experts {
                        if matches!(precision, PackPrecision::Native) {
                            g.copy_expert_slice(&gate_up_name, exp, &mut scratch, out)?;
                            g.copy_expert_slice(&down_name, exp, &mut scratch, out)?;
                        } else {
                            let gum = g.read_expert_slice(&gate_up_name, exp)?.into_f32();
                            let dm = g.read_expert_slice(&down_name, exp)?.into_f32();
                            out.write_all(&encode_f32_matrix(
                                &gum,
                                2 * intermediate,
                                hidden,
                                gu_enc,
                            )?)
                            .map_err(|e| format!("写出专家 gate_up 失败：{e}"))?;
                            out.write_all(&encode_f32_matrix(&dm, hidden, intermediate, down_enc)?)
                                .map_err(|e| format!("写出专家 down 失败：{e}"))?;
                        }
                        if pad_len > 0 {
                            out.write_all(&zeros[..pad_len])
                                .map_err(|e| format!("写出专家页对齐填充失败：{e}"))?;
                        }
                    }
                    Ok(())
                }),
            },
        )?;
    } else {
        return Err(format!("GGUF 中缺少 {blk} 的专家权重"));
    }
    Ok(())
}

// ============================================================================
// 3. 标准稠密 GGUF（llama / qwen2 / qwen3 / mistral）打包
// ============================================================================

fn read_gguf_raw(gguf: &Gguf, name: &str) -> Result<Vec<u8>, String> {
    let info = gguf.tensor_info(name)?;
    let mut buf = Vec::with_capacity(info.byte_size);
    gguf.copy_tensor_bytes(name, &mut buf)?;
    Ok(buf)
}

/// 把 GGUF `Q8_0` 张量无损转换为 nncoss INT8（块长 32）：f16 系数无损展开为 f32，int8 码逐字节保留。
fn gguf_q8_0_to_nncoss_int8(
    gguf: &Gguf,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let info = gguf.tensor_info(name)?;
    if info.ty != GgmlType::Q8_0 {
        return Err(format!("{name} 类型为 {}，不是 Q8_0", info.ty.name()));
    }
    let blocks = cols.div_ceil(32);
    let expected = rows * blocks * 34;
    let raw = read_gguf_raw(gguf, name)?;
    if raw.len() != expected {
        return Err(format!("{name} 字节数 {} != {expected}", raw.len()));
    }
    let mut descales = Vec::with_capacity(rows * blocks * 4);
    let mut codes = Vec::with_capacity(rows * blocks * 32);
    for blk in raw.chunks_exact(34) {
        let f16_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let scale = nncoss_core::math::f16_to_f32(f16_bits);
        if !scale.is_finite() {
            return Err(format!("{name}: Q8_0 系数含非有限值"));
        }
        descales.extend_from_slice(&scale.to_le_bytes());
        let q = &blk[2..34];
        if q.contains(&0x80) {
            return Err(format!("{name}: Q8_0 码含 -128，超出 [-127, 127]"));
        }
        codes.extend_from_slice(q);
    }
    descales.extend_from_slice(&codes);
    Ok(descales)
}

/// 当稠密 GGUF 的全部投影矩阵都是 `Q8_0` 且请求 `--precision int8` 时，无损逐码直转为 `.nncossllm` INT8-32。
fn try_pack_lossless_q8_0_gguf(
    gguf: &Gguf,
    arch: &str,
    tokenizer_bytes: &[u8],
    output: &Path,
    max_context_override: Option<usize>,
) -> Result<Option<Packed>, String> {
    let mut cfg = parse_dense_config(gguf, arch)?;
    if let Some(mc) = max_context_override {
        cfg.max_context = mc;
    }
    let projs = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];
    for layer in 0..cfg.layer_count {
        for p in projs {
            let name = format!("blk.{layer}.{p}.weight");
            if gguf.tensor_info(&name).map(|i| i.ty) != Ok(GgmlType::Q8_0) {
                return Ok(None);
            }
        }
    }
    let emb_ty = gguf.tensor_info("token_embd.weight")?.ty;
    let out_exists = gguf.contains("output.weight");
    let tied = if !out_exists {
        true
    } else {
        let out_ty = gguf.tensor_info("output.weight")?.ty;
        out_ty == emb_ty
            && read_gguf_raw(gguf, "output.weight")? == read_gguf_raw(gguf, "token_embd.weight")?
    };
    let int8_embeddings = emb_ty == GgmlType::Q8_0
        && (tied || gguf.tensor_info("output.weight")?.ty == GgmlType::Q8_0);

    let flags: u32 = if tied { 1 } else { 0 }
        | if cfg.qkv_bias { 2 } else { 0 }
        | if cfg.qk_norm { 4 } else { 0 }
        | 32
        | 64
        | if int8_embeddings { 128 } else { 0 };
    let mut decoder = Vec::new();
    decoder.extend_from_slice(b"NNCSLLM\0");
    for v in [
        1_u32,
        1,
        cfg.vocab_size as u32,
        cfg.hidden_size as u32,
        cfg.intermediate_size as u32,
        cfg.layer_count as u32,
        cfg.head_count as u32,
        cfg.kv_head_count as u32,
        cfg.head_dim as u32,
        cfg.max_context as u32,
        flags,
        cfg.rope_mode as u32,
    ] {
        decoder.extend_from_slice(&v.to_le_bytes());
    }
    decoder.extend_from_slice(&cfg.norm_eps.to_le_bytes());
    decoder.extend_from_slice(&cfg.rope_theta.to_le_bytes());

    let write_vec = |buf: &mut Vec<u8>, name: &str| -> Result<(), String> {
        for v in gguf.read_tensor_f32(name)? {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        Ok(())
    };
    let write_mat =
        |buf: &mut Vec<u8>, name: &str, r: usize, c: usize, q8: bool| -> Result<(), String> {
            if q8 {
                buf.extend_from_slice(&gguf_q8_0_to_nncoss_int8(gguf, name, r, c)?);
            } else {
                for v in gguf.read_matrix(name)?.into_f32() {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            Ok(())
        };

    let (h, inner, q_dim, kv_dim) = (
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.q_dim(),
        cfg.kv_dim(),
    );
    write_mat(
        &mut decoder,
        "token_embd.weight",
        cfg.vocab_size,
        h,
        int8_embeddings,
    )?;
    for i in 0..cfg.layer_count {
        let blk = format!("blk.{i}");
        write_vec(&mut decoder, &format!("{blk}.attn_norm.weight"))?;
        write_mat(
            &mut decoder,
            &format!("{blk}.attn_q.weight"),
            q_dim,
            h,
            true,
        )?;
        write_mat(
            &mut decoder,
            &format!("{blk}.attn_k.weight"),
            kv_dim,
            h,
            true,
        )?;
        write_mat(
            &mut decoder,
            &format!("{blk}.attn_v.weight"),
            kv_dim,
            h,
            true,
        )?;
        if cfg.qkv_bias {
            write_vec(&mut decoder, &format!("{blk}.attn_q.bias"))?;
            write_vec(&mut decoder, &format!("{blk}.attn_k.bias"))?;
            write_vec(&mut decoder, &format!("{blk}.attn_v.bias"))?;
        }
        if cfg.qk_norm {
            write_vec(&mut decoder, &format!("{blk}.attn_q_norm.weight"))?;
            write_vec(&mut decoder, &format!("{blk}.attn_k_norm.weight"))?;
        }
        write_mat(
            &mut decoder,
            &format!("{blk}.attn_output.weight"),
            h,
            q_dim,
            true,
        )?;
        write_vec(&mut decoder, &format!("{blk}.ffn_norm.weight"))?;
        write_mat(
            &mut decoder,
            &format!("{blk}.ffn_gate.weight"),
            inner,
            h,
            true,
        )?;
        write_mat(
            &mut decoder,
            &format!("{blk}.ffn_up.weight"),
            inner,
            h,
            true,
        )?;
        write_mat(
            &mut decoder,
            &format!("{blk}.ffn_down.weight"),
            h,
            inner,
            true,
        )?;
    }
    write_vec(&mut decoder, "output_norm.weight")?;
    if !tied {
        write_mat(
            &mut decoder,
            "output.weight",
            cfg.vocab_size,
            h,
            int8_embeddings,
        )?;
    }

    let mut builder = PackageBuilder::new(KIND);
    builder.file(TOKENIZER, Content::Bytes(tokenizer_bytes.to_vec()))?;
    builder.decoder(WEIGHTS, DECODER, Content::Bytes(decoder))?;
    Ok(Some(builder.finish(output)?))
}

fn pack_dense_gguf(
    gguf: Arc<Gguf>,
    arch: &str,
    tokenizer_bytes: Vec<u8>,
    output: &Path,
    precision: PackPrecision,
    max_context_override: Option<usize>,
) -> Result<Packed, String> {
    if matches!(precision, PackPrecision::Int8)
        && let Some(packed) = try_pack_lossless_q8_0_gguf(
            &gguf,
            arch,
            &tokenizer_bytes,
            output,
            max_context_override,
        )?
    {
        return Ok(packed);
    }
    if matches!(
        precision,
        PackPrecision::Int8 | PackPrecision::F32 | PackPrecision::Q4
    ) {
        let model = load_dense_gguf(&gguf, arch)?;
        let write_prec = match precision {
            PackPrecision::F32 => WritePrecision::F32,
            PackPrecision::Int8 => WritePrecision::Int8,
            PackPrecision::Q4 => WritePrecision::Q4,
            PackPrecision::Native => unreachable!(),
        };
        let mut cfg = model.config().clone();
        if let Some(mc) = max_context_override {
            cfg.max_context = mc;
        }
        cfg.quantized = matches!(write_prec, WritePrecision::Q4);
        cfg.int8 = matches!(write_prec, WritePrecision::Int8);
        cfg.int8_block = if cfg.int8 { 32 } else { 0 };
        cfg.int8_embeddings = cfg.int8;
        cfg.bf16_embeddings = false;
        let emb_f32 = model.token_embedding.clone().into_f32();
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("无法创建输出目录 {}：{e}", parent.display()))?;
        }
        let stem = output
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model");
        let pid = std::process::id();
        let mut seq = 0u64;
        let (tmp_path, tmp_file) = loop {
            let candidate = parent.join(format!(".{stem}.{pid}.{seq}.nncossllm.tmp"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => break (candidate, file),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => seq += 1,
                Err(e) => return Err(format!("创建临时解码器文件失败：{e}")),
            }
        };
        struct TempGuard(std::path::PathBuf);
        impl Drop for TempGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _tmp_guard = TempGuard(tmp_path.clone());
        {
            use std::io::Write as _;
            let mut buffered = std::io::BufWriter::with_capacity(8 << 20, tmp_file);
            let mut writer = ModelWriter::new(&cfg, write_prec, &emb_f32, &mut buffered)
                .map_err(|e| e.to_string())?;
            for layer in &model.layers {
                let q = layer.q_proj.clone().into_f32();
                let k = layer.k_proj.clone().into_f32();
                let v = layer.v_proj.clone().into_f32();
                let o = layer.o_proj.clone().into_f32();
                let gate = layer.gate_proj.clone().into_f32();
                let up = layer.up_proj.clone().into_f32();
                let down = layer.down_proj.clone().into_f32();
                let f32_layer = crate::F32Layer {
                    attn_norm: &layer.attn_norm,
                    q: &q,
                    k: &k,
                    v: &v,
                    q_bias: layer.q_bias.as_deref(),
                    k_bias: layer.k_bias.as_deref(),
                    v_bias: layer.v_bias.as_deref(),
                    q_norm: layer.q_norm.as_deref(),
                    k_norm: layer.k_norm.as_deref(),
                    o: &o,
                    ffn_norm: &layer.ffn_norm,
                    gate: &gate,
                    up: &up,
                    down: &down,
                };
                writer.layer(&f32_layer).map_err(|e| e.to_string())?;
            }
            let head_f32 = model.lm_head.as_ref().map(|w| w.clone().into_f32());
            writer
                .finish(&model.final_norm, head_f32.as_deref())
                .map_err(|e| e.to_string())?;
            buffered
                .flush()
                .map_err(|e| format!("刷新临时解码器文件失败：{e}"))?;
        }
        let mut builder = PackageBuilder::new(KIND);
        builder.file(TOKENIZER, Content::Bytes(tokenizer_bytes))?;
        builder.decoder(WEIGHTS, DECODER, Content::File(tmp_path))?;
        return builder.finish(output);
    }

    // Native 稠密 GGUF：流式打包为 quant_tensors + config.json + tokenizer.json
    let mut cfg = parse_dense_config(&gguf, arch)?;
    if let Some(mc) = max_context_override {
        cfg.max_context = mc;
    }
    let sample_ty = gguf
        .tensor_info("blk.0.attn_q.weight")
        .map(|i| i.ty.lower_name())
        .unwrap_or("native");
    let format_label = format!("nncoss-{sample_ty}");
    let eos_ids = gguf_eos_ids(&gguf);
    let config_json = serde_json::to_vec_pretty(&json!({
        "nncoss_layout": "dense_quant_v1",
        "format_label": format_label,
        "architecture": arch,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.layer_count,
        "num_attention_heads": cfg.head_count,
        "num_key_value_heads": cfg.kv_head_count,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.max_context,
        "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta,
        "rope_mode": match cfg.rope_mode { RopeMode::Interleaved => "interleaved", RopeMode::HalfSplit => "half_split" },
        "tie_word_embeddings": cfg.tied_embeddings,
        "qkv_bias": cfg.qkv_bias,
        "qk_norm": cfg.qk_norm,
        "eos_token_id": eos_ids,
    }))
    .map_err(|e| format!("序列化 config.json 失败：{e}"))?;

    let mut builder = PackageBuilder::new(KIND);
    builder.format_label(format_label);
    builder.file("config.json", Content::Bytes(config_json))?;
    builder.file(TOKENIZER, Content::Bytes(tokenizer_bytes))?;
    add_gguf_matrix_projected(
        &mut builder,
        &gguf,
        "token_embd.weight",
        "token_embd.weight",
        cfg.vocab_size,
        cfg.hidden_size,
        precision,
    )?;
    if !cfg.tied_embeddings {
        let head_prec = if matches!(precision, PackPrecision::Q4) {
            PackPrecision::Int8
        } else {
            precision
        };
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            "output.weight",
            "output.weight",
            cfg.vocab_size,
            cfg.hidden_size,
            head_prec,
        )?;
    }
    add_gguf_vec_f32(
        &mut builder,
        &gguf,
        "output_norm.weight",
        "output_norm.weight",
        cfg.hidden_size,
    )?;

    let q_dim = cfg.head_count * cfg.head_dim;
    let kv_dim = cfg.kv_head_count * cfg.head_dim;
    for layer in 0..cfg.layer_count {
        let blk = format!("blk.{layer}");
        add_gguf_vec_f32(
            &mut builder,
            &gguf,
            &format!("{blk}.attn_norm.weight"),
            &format!("{blk}.attn_norm.weight"),
            cfg.hidden_size,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.attn_q.weight"),
            &format!("{blk}.attn_q.weight"),
            q_dim,
            cfg.hidden_size,
            precision,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.attn_k.weight"),
            &format!("{blk}.attn_k.weight"),
            kv_dim,
            cfg.hidden_size,
            precision,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.attn_v.weight"),
            &format!("{blk}.attn_v.weight"),
            kv_dim,
            cfg.hidden_size,
            precision,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.attn_output.weight"),
            &format!("{blk}.attn_output.weight"),
            cfg.hidden_size,
            q_dim,
            precision,
        )?;
        if cfg.qkv_bias {
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_q.bias"),
                &format!("{blk}.attn_q.bias"),
                q_dim,
            )?;
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_k.bias"),
                &format!("{blk}.attn_k.bias"),
                kv_dim,
            )?;
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_v.bias"),
                &format!("{blk}.attn_v.bias"),
                kv_dim,
            )?;
        }
        if cfg.qk_norm {
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_q_norm.weight"),
                &format!("{blk}.attn_q_norm.weight"),
                cfg.head_dim,
            )?;
            add_gguf_vec_f32(
                &mut builder,
                &gguf,
                &format!("{blk}.attn_k_norm.weight"),
                &format!("{blk}.attn_k_norm.weight"),
                cfg.head_dim,
            )?;
        }
        add_gguf_vec_f32(
            &mut builder,
            &gguf,
            &format!("{blk}.ffn_norm.weight"),
            &format!("{blk}.ffn_norm.weight"),
            cfg.hidden_size,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.ffn_gate.weight"),
            &format!("{blk}.ffn_gate.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            precision,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.ffn_up.weight"),
            &format!("{blk}.ffn_up.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            precision,
        )?;
        add_gguf_matrix_projected(
            &mut builder,
            &gguf,
            &format!("{blk}.ffn_down.weight"),
            &format!("{blk}.ffn_down.weight"),
            cfg.hidden_size,
            cfg.intermediate_size,
            precision,
        )?;
    }

    builder.finish(output)
}

// ============================================================================
// 4. `.nncoss` 量化／MoE 模型包加载器与头部检查
// ============================================================================

/// 仅从 `.nncoss` 量化包的 `config.json` 读取摘要 [`Config`]（毫秒级，不读权重）。
pub fn inspect_quant_package(package: &Package) -> Result<Config, String> {
    let cfg: Value = serde_json::from_slice(&package.read("config.json")?)
        .map_err(|e| format!("解析 {} 的 config.json 失败：{e}", package.path().display()))?;
    if cfg["nncoss_layout"].as_str() == Some("dense_quant_v1") {
        return parse_dense_quant_config(&cfg);
    }
    let modular = ModularConfig::from_hf(&cfg)?;
    let precision = match package.format() {
        Some("f32") => LinearPrecision::F32,
        Some("int8") => LinearPrecision::Q8(32),
        _ => LinearPrecision::Q4,
    };
    Ok(modular.summary_config(precision))
}

/// 加载含 `quant_tensors` / `expert_pages` 的原生 `.nncoss` 模型包为统一 [`Decoder`]。
pub fn load_quant_package_decoder(
    package: Arc<Package>,
    expert_cache_budget: usize,
) -> Result<Decoder, String> {
    let cfg: Value = serde_json::from_slice(&package.read("config.json")?)
        .map_err(|e| format!("解析 {} 的 config.json 失败：{e}", package.path().display()))?;
    match cfg["nncoss_layout"].as_str() {
        Some("modular_quant_v1") => {
            let model = load_modular_quant_package(package, &cfg, expert_cache_budget)?;
            Ok(Decoder::from(model))
        }
        Some("dense_quant_v1") => {
            let model = load_dense_quant_package(&package, &cfg)?;
            Ok(Decoder::from(model))
        }
        other => Err(format!(
            "{} 的量化包布局 {other:?} 不受支持",
            package.path().display()
        )),
    }
}

fn pkg_linear(
    pkg: &Package,
    name: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let (weight, rows, cols) = pkg.read_quant_weight(WEIGHTS, name)?;
    if (rows, cols) != (expected_out, expected_in) {
        return Err(format!(
            "模型包张量 {name} 形状 {rows}×{cols} 与期望 {expected_out}×{expected_in} 不符"
        ));
    }
    Linear::from_weight(weight, None, rows, cols)
}

fn pkg_linear_concat(
    pkg: &Package,
    first: &str,
    second: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let (w1, r1, c1) = pkg.read_quant_weight(WEIGHTS, first)?;
    let (w2, r2, c2) = pkg.read_quant_weight(WEIGHTS, second)?;
    if c1 != expected_in || c2 != expected_in || r1 + r2 != expected_out {
        return Err(format!(
            "拼接 {first}({r1}×{c1}) + {second}({r2}×{c2}) 与期望 {expected_out}×{expected_in} 不符"
        ));
    }
    let weight = match (w1, w2) {
        (Weight::Gguf(a), Weight::Gguf(b)) if a.ty == b.ty => {
            GgufMatrix::concat_rows(&a, &b)?.into_optimal_weight()?
        }
        (a, b) => {
            let mut combined = a.into_f32();
            combined.extend_from_slice(&b.into_f32());
            Weight::F32(combined)
        }
    };
    Linear::from_weight(weight, None, expected_out, expected_in)
}

fn pkg_vec(pkg: &Package, name: &str, expected: usize) -> Result<Vec<f32>, String> {
    let vals = pkg.read_quant_f32(WEIGHTS, name)?;
    if vals.len() != expected {
        return Err(format!(
            "模型包向量 {name} 长度 {} 与期望 {expected} 不符",
            vals.len()
        ));
    }
    Ok(vals)
}

fn load_hc_pkg(
    pkg: &Package,
    prefix: &str,
    hc_count: usize,
    hidden_size: usize,
    low_rank: usize,
    eps: f32,
    use_combine: bool,
) -> Result<HyperConnection, String> {
    let hc_hidden = hc_count * hidden_size;
    let hc_norm = GroupedRmsNorm::new(
        pkg_vec(pkg, &format!("{prefix}_norm.weight"), hc_hidden)?,
        hidden_size,
        eps,
    )?;
    let down = pkg_linear(pkg, &format!("{prefix}_down.weight"), low_rank, hc_hidden)?;
    let inject = if use_combine {
        Some(pkg_linear(
            pkg,
            &format!("{prefix}_inject.weight"),
            hc_count,
            hc_hidden,
        )?)
    } else {
        None
    };
    let up = pkg_linear(pkg, &format!("{prefix}_up.weight"), hc_hidden, low_rank)?;
    HyperConnection::new(hc_count, hidden_size, hc_norm, down, up, inject)
}

fn load_modular_quant_package(
    package: Arc<Package>,
    root: &Value,
    expert_cache_budget: usize,
) -> Result<ModularModel, String> {
    let mut cfg = ModularConfig::from_hf(root)?;
    if let Some(dn) = cfg.delta_net.as_mut()
        && root["head_grouping"].as_str() == Some("tiled")
    {
        dn.head_grouping = HeadGrouping::Tiled;
    }
    let hc_low_rank = root["hc_low_rank"].as_u64().unwrap_or(256) as usize;
    let shared_intermediate = root["shared_intermediate_size"]
        .as_u64()
        .map_or(cfg.intermediate_size, |v| v as usize);
    let ple_layers_0based: Vec<usize> = root["ple_layers_0based"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_else(|| {
            cfg.ple_layer_ids
                .iter()
                .map(|&id| id.saturating_sub(1))
                .collect()
        });
    let ple_eos = root["ple_eos_token_id"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .or_else(|| cfg.eos_token_ids.first().copied())
        .unwrap_or(0);
    let ple_scale = root["ple_scale"].as_f64().unwrap_or(1.0) as f32;
    let ple_multipliers: Option<Vec<i64>> = root["ple_multipliers"]
        .as_array()
        .and_then(|a| a.iter().map(|v| v.as_i64()).collect());
    let ple_head_offsets: Option<Vec<usize>> = root["ple_head_offsets"].as_array().and_then(|a| {
        a.iter()
            .map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
            .collect()
    });
    let ple_head_vocab_sizes: Option<Vec<usize>> =
        root["ple_head_vocab_sizes"].as_array().and_then(|a| {
            a.iter()
                .map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                .collect()
        });

    let (embed_tokens, lm_head) = if package.quant_tensor(WEIGHTS, "output.weight").is_some() {
        let head = Arc::new(pkg_linear(
            &package,
            "output.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?);
        let emb = EmbeddingLookup::DiskPackage {
            package: Arc::clone(&package),
            group: WEIGHTS.to_string(),
            tensor: "token_embd.weight".to_string(),
        };
        (emb, head)
    } else {
        let emb = Arc::new(pkg_linear(
            &package,
            "token_embd.weight",
            cfg.vocab_size,
            cfg.hidden_size,
        )?);
        (EmbeddingLookup::Resident(Arc::clone(&emb)), emb)
    };

    let rope = PartialRope::new(cfg.head_dim, cfg.partial_rotary_factor, cfg.rope_theta)?;
    let ple_table = if !ple_layers_0based.is_empty() {
        Some(Arc::new(PackageNgramTable::open(
            Arc::clone(&package),
            WEIGHTS,
            "per_layer_token_embd.weight",
            ple_scale,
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

        let ple = if let Some(ple_layer_index) =
            ple_layers_0based.iter().position(|&id| id == layer_idx)
        {
            let table = Arc::clone(ple_table.as_ref().ok_or("缺少 PLE 嵌入表")?);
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
                eos_token_id: ple_eos,
                rms_norm_eps: cfg.rms_norm_eps,
            };
            let key_proj = pkg_linear(
                &package,
                &format!("{blk}.ple_key.weight"),
                hc_hidden,
                cfg.ple_embed_dim,
            )?;
            let value_proj = pkg_linear(
                &package,
                &format!("{blk}.ple_value.weight"),
                cfg.hidden_size,
                cfg.ple_embed_dim,
            )?;
            let norm_key = GroupedRmsNorm::new(
                pkg_vec(&package, &format!("{blk}.ple_norm_key.weight"), hc_hidden)?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let norm_query = GroupedRmsNorm::new(
                pkg_vec(&package, &format!("{blk}.ple_norm_query.weight"), hc_hidden)?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let norm_conv = GroupedRmsNorm::new(
                pkg_vec(&package, &format!("{blk}.ple_norm_conv.weight"), hc_hidden)?,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let conv1d = CausalDepthwiseConv1d::new(
                pkg_vec(
                    &package,
                    &format!("{blk}.ple_conv1d.weight"),
                    hc_hidden * cfg.ple_conv_kernel_size,
                )?,
                None,
                hc_hidden,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
                Activation::Silu,
            )?;
            if let (Some(mults), Some(vocabs), Some(offsets)) = (
                ple_multipliers.clone(),
                ple_head_vocab_sizes.clone(),
                ple_head_offsets.clone(),
            ) {
                Some(NgramPle::with_hash_tables(
                    ple_cfg, mults, vocabs, offsets, table, key_proj, value_proj, norm_key,
                    norm_query, norm_conv, conv1d,
                )?)
            } else {
                Some(NgramPle::new(
                    ple_cfg, table, key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d,
                )?)
            }
        } else {
            None
        };

        let seq_residual = if cfg.hc_count > 1 {
            Residual::Hyper(Box::new(load_hc_pkg(
                &package,
                &format!("{blk}.hc_attn"),
                cfg.hc_count,
                cfg.hidden_size,
                hc_low_rank,
                cfg.rms_norm_eps,
                true,
            )?))
        } else {
            Residual::PreNorm {
                pre: RmsNorm::new(
                    pkg_vec(
                        &package,
                        &format!("{blk}.attn_norm.weight"),
                        cfg.hidden_size,
                    )?,
                    cfg.rms_norm_eps,
                )?,
                post: None,
            }
        };

        let seq_mixer = match kind {
            LayerKind::LinearAttention => {
                let dn = cfg.delta_net.ok_or("缺少 linear_attention 配置")?;
                let key_dim = dn.num_k_heads * dn.head_k_dim;
                let value_dim = dn.num_v_heads * dn.head_v_dim;
                let conv_dim = key_dim * 2 + value_dim;
                let in_proj_qkv = pkg_linear(
                    &package,
                    &format!("{blk}.attn_qkv.weight"),
                    conv_dim,
                    cfg.hidden_size,
                )?;
                let in_proj_z = pkg_linear(
                    &package,
                    &format!("{blk}.attn_gate.weight"),
                    value_dim,
                    cfg.hidden_size,
                )?;
                let in_proj_b = pkg_linear(
                    &package,
                    &format!("{blk}.ssm_beta.weight"),
                    dn.num_v_heads,
                    cfg.hidden_size,
                )?;
                let in_proj_a = pkg_linear(
                    &package,
                    &format!("{blk}.ssm_alpha.weight"),
                    dn.num_v_heads,
                    cfg.hidden_size,
                )?;
                let conv1d = CausalDepthwiseConv1d::new(
                    pkg_vec(
                        &package,
                        &format!("{blk}.ssm_conv1d.weight"),
                        conv_dim * dn.conv_kernel_size,
                    )?,
                    None,
                    conv_dim,
                    dn.conv_kernel_size,
                    1,
                    Activation::Silu,
                )?;
                let neg_exp_a = pkg_vec(&package, &format!("{blk}.ssm_a"), dn.num_v_heads)?;
                let dt_bias = pkg_vec(&package, &format!("{blk}.ssm_dt.bias"), dn.num_v_heads)?;
                let norm = RmsNormGated::new(
                    pkg_vec(&package, &format!("{blk}.ssm_norm.weight"), dn.head_v_dim)?,
                    dn.rms_norm_eps,
                    dn.output_gate,
                )?;
                let out_proj = pkg_linear(
                    &package,
                    &format!("{blk}.ssm_out.weight"),
                    cfg.hidden_size,
                    value_dim,
                )?;
                SeqMixer::DeltaNet(Box::new(GatedDeltaNet::from_neg_exp_a(
                    dn,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d,
                    neg_exp_a,
                    dt_bias,
                    norm,
                    out_proj,
                )?))
            }
            LayerKind::FullAttention => {
                let qsa = cfg.qsa.ok_or("缺少 full_attention 配置")?;
                let q_dim = qsa.num_heads * qsa.head_dim;
                let kv_dim = qsa.num_kv_heads * qsa.head_dim;
                let q_proj = pkg_linear(
                    &package,
                    &format!("{blk}.attn_q.weight"),
                    q_dim * 2,
                    cfg.hidden_size,
                )?;
                let k_proj = pkg_linear(
                    &package,
                    &format!("{blk}.attn_k.weight"),
                    kv_dim,
                    cfg.hidden_size,
                )?;
                let v_proj = pkg_linear(
                    &package,
                    &format!("{blk}.attn_v.weight"),
                    kv_dim,
                    cfg.hidden_size,
                )?;
                let o_proj = pkg_linear(
                    &package,
                    &format!("{blk}.attn_output.weight"),
                    cfg.hidden_size,
                    q_dim,
                )?;
                let q_norm = RmsNorm::new(
                    pkg_vec(&package, &format!("{blk}.attn_q_norm.weight"), qsa.head_dim)?,
                    qsa.rms_norm_eps,
                )?;
                let k_norm = RmsNorm::new(
                    pkg_vec(&package, &format!("{blk}.attn_k_norm.weight"), qsa.head_dim)?,
                    qsa.rms_norm_eps,
                )?;
                let idx_out = (qsa.indexer_n_heads + qsa.indexer_kv_heads) * qsa.indexer_head_dim;
                let idx_qk = pkg_linear_concat(
                    &package,
                    &format!("{blk}.indexer.q_proj.weight"),
                    &format!("{blk}.indexer.k_proj.weight"),
                    idx_out,
                    cfg.hidden_size,
                )?;
                let idx_q_norm = RmsNorm::new(
                    pkg_vec(
                        &package,
                        &format!("{blk}.indexer.q_norm.weight"),
                        qsa.indexer_head_dim,
                    )?,
                    qsa.rms_norm_eps,
                )?;
                let idx_k_norm = RmsNorm::new(
                    pkg_vec(
                        &package,
                        &format!("{blk}.indexer.k_norm.weight"),
                        qsa.indexer_head_dim,
                    )?,
                    qsa.rms_norm_eps,
                )?;
                let indexer = QsaIndexer::new(&qsa, idx_qk, idx_q_norm, idx_k_norm)?;
                SeqMixer::Qsa(Box::new(QsaAttention::new(
                    qsa, q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer,
                )?))
            }
            LayerKind::GatedAttention => {
                return Err("量化模型包暂不支持 GatedAttention 层，请直接使用 GGUF".into());
            }
        };

        let ffn_residual = if cfg.hc_count > 1 {
            Residual::Hyper(Box::new(load_hc_pkg(
                &package,
                &format!("{blk}.hc_ffn"),
                cfg.hc_count,
                cfg.hidden_size,
                hc_low_rank,
                cfg.rms_norm_eps,
                true,
            )?))
        } else {
            Residual::PreNorm {
                pre: RmsNorm::new(
                    pkg_vec(&package, &format!("{blk}.ffn_norm.weight"), cfg.hidden_size)?,
                    cfg.rms_norm_eps,
                )?,
                post: None,
            }
        };

        let ffn = if cfg.num_experts > 0 {
            let cache = Arc::clone(expert_cache.as_ref().expect("expert_cache 已初始化"));
            let experts = Arc::new(PagedQuantExperts::open_nncoss_pages(
                layer_idx,
                Arc::clone(&package),
                WEIGHTS,
                &blk,
                cache,
            )?);
            let gate = pkg_linear(
                &package,
                &format!("{blk}.ffn_gate_inp.weight"),
                cfg.num_experts,
                cfg.hidden_size,
            )?;
            let shared = if package
                .quant_tensor(WEIGHTS, &format!("{blk}.ffn_gate_shexp.weight"))
                .is_some()
            {
                let mlp = Mlp::Gated {
                    gate: pkg_linear(
                        &package,
                        &format!("{blk}.ffn_gate_shexp.weight"),
                        shared_intermediate,
                        cfg.hidden_size,
                    )?,
                    up: pkg_linear(
                        &package,
                        &format!("{blk}.ffn_up_shexp.weight"),
                        shared_intermediate,
                        cfg.hidden_size,
                    )?,
                    down: pkg_linear(
                        &package,
                        &format!("{blk}.ffn_down_shexp.weight"),
                        cfg.hidden_size,
                        shared_intermediate,
                    )?,
                    activation: Activation::Silu,
                };
                let s_gate = pkg_linear(
                    &package,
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
                gate: pkg_linear(
                    &package,
                    &format!("{blk}.ffn_gate.weight"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )?,
                up: pkg_linear(
                    &package,
                    &format!("{blk}.ffn_up.weight"),
                    cfg.intermediate_size,
                    cfg.hidden_size,
                )?,
                down: pkg_linear(
                    &package,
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
        FinalMixer::Hyper(Box::new(load_hc_pkg(
            &package,
            "output_hc",
            cfg.hc_count,
            cfg.hidden_size,
            hc_low_rank,
            cfg.rms_norm_eps,
            false,
        )?))
    } else {
        FinalMixer::Norm(RmsNorm::new(
            pkg_vec(&package, "output_norm.weight", cfg.hidden_size)?,
            cfg.rms_norm_eps,
        )?)
    };

    let format_label = root["format_label"]
        .as_str()
        .or_else(|| package.format())
        .map(str::to_string);
    let precision = match format_label.as_deref() {
        Some("f32") => LinearPrecision::F32,
        Some("int8") => LinearPrecision::Q8(32),
        _ => LinearPrecision::Q4,
    };
    let summary = cfg.summary_config(precision);

    Ok(ModularModel::from_parts(ModularParts {
        config: cfg,
        summary,
        precision,
        format_label,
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

fn parse_dense_quant_config(cfg: &Value) -> Result<Config, String> {
    let get = |k: &str| -> Result<usize, String> {
        cfg[k]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| format!("config.json 缺少 {k}"))
    };
    let rope_mode = match cfg["rope_mode"].as_str() {
        Some("interleaved") => RopeMode::Interleaved,
        _ => RopeMode::HalfSplit,
    };
    let label = cfg["format_label"].as_str().unwrap_or("");
    Ok(Config {
        vocab_size: get("vocab_size")?,
        hidden_size: get("hidden_size")?,
        intermediate_size: get("intermediate_size")?,
        layer_count: get("num_hidden_layers")?,
        head_count: get("num_attention_heads")?,
        kv_head_count: get("num_key_value_heads")?,
        head_dim: get("head_dim")?,
        max_context: get("max_position_embeddings")?,
        norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10_000.0) as f32,
        rope_mode,
        tied_embeddings: cfg["tie_word_embeddings"].as_bool().unwrap_or(false),
        qkv_bias: cfg["qkv_bias"].as_bool().unwrap_or(false),
        qk_norm: cfg["qk_norm"].as_bool().unwrap_or(false),
        quantized: label == "q4",
        int8: label == "int8",
        int8_block: if label == "int8" { 32 } else { 0 },
        int8_embeddings: false,
        bf16_embeddings: false,
    })
}

fn load_dense_quant_package(package: &Package, cfg_val: &Value) -> Result<Model, String> {
    let mut config = parse_dense_quant_config(cfg_val)?;
    let (token_embedding, vr, vc) = package.read_quant_weight(WEIGHTS, "token_embd.weight")?;
    if (vr, vc) != (config.vocab_size, config.hidden_size) {
        return Err("模型包 token_embd.weight 形状不符".into());
    }
    let lm_head = if !config.tied_embeddings {
        let (w, r, c) = package.read_quant_weight(WEIGHTS, "output.weight")?;
        if (r, c) != (config.vocab_size, config.hidden_size) {
            return Err("模型包 output.weight 形状不符".into());
        }
        Some(w)
    } else {
        None
    };
    let final_norm = pkg_vec(package, "output_norm.weight", config.hidden_size)?;

    let q_dim = config.head_count * config.head_dim;
    let kv_dim = config.kv_head_count * config.head_dim;
    let mut all_q4 = true;
    let mut all_q8_32 = true;
    let mut layers = Vec::with_capacity(config.layer_count);
    for layer in 0..config.layer_count {
        let blk = format!("blk.{layer}");
        let read_w = |suffix: &str, out_d: usize, in_d: usize| -> Result<Weight, String> {
            let name = format!("{blk}.{suffix}");
            let (w, r, c) = package.read_quant_weight(WEIGHTS, &name)?;
            if (r, c) != (out_d, in_d) {
                return Err(format!("{name} 形状 {r}×{c} 与期望 {out_d}×{in_d} 不符"));
            }
            Ok(w)
        };
        let q_proj = read_w("attn_q.weight", q_dim, config.hidden_size)?;
        let k_proj = read_w("attn_k.weight", kv_dim, config.hidden_size)?;
        let v_proj = read_w("attn_v.weight", kv_dim, config.hidden_size)?;
        let o_proj = read_w("attn_output.weight", config.hidden_size, q_dim)?;
        let gate_proj = read_w(
            "ffn_gate.weight",
            config.intermediate_size,
            config.hidden_size,
        )?;
        let up_proj = read_w(
            "ffn_up.weight",
            config.intermediate_size,
            config.hidden_size,
        )?;
        let down_proj = read_w(
            "ffn_down.weight",
            config.hidden_size,
            config.intermediate_size,
        )?;
        for w in [
            &q_proj, &k_proj, &v_proj, &o_proj, &gate_proj, &up_proj, &down_proj,
        ] {
            if !matches!(w, Weight::Q4(_)) {
                all_q4 = false;
            }
            if !matches!(w, Weight::Q8(m) if m.block() == 32) {
                all_q8_32 = false;
            }
        }
        let mut lw = LayerWeights {
            attn_norm: pkg_vec(
                package,
                &format!("{blk}.attn_norm.weight"),
                config.hidden_size,
            )?,
            q_proj,
            k_proj,
            v_proj,
            q_bias: config
                .qkv_bias
                .then(|| pkg_vec(package, &format!("{blk}.attn_q.bias"), q_dim))
                .transpose()?,
            k_bias: config
                .qkv_bias
                .then(|| pkg_vec(package, &format!("{blk}.attn_k.bias"), kv_dim))
                .transpose()?,
            v_bias: config
                .qkv_bias
                .then(|| pkg_vec(package, &format!("{blk}.attn_v.bias"), kv_dim))
                .transpose()?,
            q_norm: config
                .qk_norm
                .then(|| {
                    pkg_vec(
                        package,
                        &format!("{blk}.attn_q_norm.weight"),
                        config.head_dim,
                    )
                })
                .transpose()?,
            k_norm: config
                .qk_norm
                .then(|| {
                    pkg_vec(
                        package,
                        &format!("{blk}.attn_k_norm.weight"),
                        config.head_dim,
                    )
                })
                .transpose()?,
            o_proj,
            ffn_norm: pkg_vec(
                package,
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
    config.quantized = all_q4;
    if all_q8_32 {
        config.int8 = true;
        config.int8_block = 32;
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
    use nncoss_core::gguf::{GgufBuilder, MetaValue};
    use nncoss_nn::device::Device;
    use nncoss_nn::source::Source;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn det_vals(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 9) as f32 / (1u32 << 23) as f32) * 0.4 - 0.2
            })
            .collect()
    }

    #[test]
    fn pack_qwen4_moe_gguf_native_and_q4_matches_gguf_logits() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-pack-qwen4-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();

        let h = 8usize;
        let hc = 2usize;
        let hc_h = hc * h;
        let low_rank = 4usize;
        let vocab = 16usize;
        let num_experts = 4usize;
        let i_dim = 4usize;
        let nk = 2usize;
        let nv = 4usize;
        let dk = 4usize;
        let dv = 4usize;
        let conv_dim = nk * dk * 2 + nv * dv;
        let tokens: Vec<MetaValue> = (0..vocab)
            .map(|i| MetaValue::String(format!("t{i}")))
            .collect();
        let types: Vec<MetaValue> = (0..vocab)
            .map(|i| MetaValue::I32(if i == 0 { 3 } else { 1 }))
            .collect();

        let gguf_bytes = GgufBuilder::new()
            .meta("general.architecture", MetaValue::String("qwen4exp".into()))
            .meta("qwen4exp.block_count", MetaValue::U32(1))
            .meta("qwen4exp.embedding_length", MetaValue::U32(h as u32))
            .meta("qwen4exp.attention.head_count", MetaValue::U32(2))
            .meta("qwen4exp.attention.head_count_kv", MetaValue::U32(1))
            .meta("qwen4exp.attention.key_length", MetaValue::U32(4))
            .meta("qwen4exp.context_length", MetaValue::U32(64))
            .meta("qwen4exp.hyper_connection.count", MetaValue::U32(hc as u32))
            .meta(
                "qwen4exp.hyper_connection.low_rank",
                MetaValue::U32(low_rank as u32),
            )
            .meta(
                "qwen4exp.attention.recurrent_layers",
                MetaValue::Array(vec![MetaValue::Bool(true)]),
            )
            .meta("qwen4exp.ssm.state_size", MetaValue::U32(dk as u32))
            .meta("qwen4exp.ssm.group_count", MetaValue::U32(nk as u32))
            .meta("qwen4exp.ssm.time_step_rank", MetaValue::U32(nv as u32))
            .meta("qwen4exp.ssm.conv_kernel", MetaValue::U32(4))
            .meta("qwen4exp.expert_count", MetaValue::U32(num_experts as u32))
            .meta("qwen4exp.expert_used_count", MetaValue::U32(2))
            .meta(
                "qwen4exp.expert_feed_forward_length",
                MetaValue::U32(i_dim as u32),
            )
            .meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()))
            .meta("tokenizer.ggml.pre", MetaValue::String("qwen4".into()))
            .meta("tokenizer.ggml.tokens", MetaValue::Array(tokens))
            .meta("tokenizer.ggml.token_type", MetaValue::Array(types))
            .meta("tokenizer.ggml.merges", MetaValue::Array(Vec::new()))
            .meta("tokenizer.ggml.eos_token_id", MetaValue::U32(0))
            .tensor(
                "token_embd.weight",
                vec![h, vocab],
                GgmlType::F32,
                f32_bytes(&det_vals(vocab * h, 1)),
            )
            .tensor(
                "output.weight",
                vec![h, vocab],
                GgmlType::F32,
                f32_bytes(&det_vals(vocab * h, 2)),
            )
            .tensor(
                "blk.0.hc_attn_norm.weight",
                vec![hc_h],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hc_h]),
            )
            .tensor(
                "blk.0.hc_attn_down_inject.weight",
                vec![hc_h, low_rank + hc],
                GgmlType::F32,
                f32_bytes(&det_vals((low_rank + hc) * hc_h, 3)),
            )
            .tensor(
                "blk.0.hc_attn_up.weight",
                vec![low_rank, hc_h],
                GgmlType::F32,
                f32_bytes(&det_vals(hc_h * low_rank, 4)),
            )
            .tensor(
                "blk.0.attn_qkv.weight",
                vec![h, conv_dim],
                GgmlType::F32,
                f32_bytes(&det_vals(conv_dim * h, 5)),
            )
            .tensor(
                "blk.0.attn_gate.weight",
                vec![h, nv * dv],
                GgmlType::F32,
                f32_bytes(&det_vals(nv * dv * h, 6)),
            )
            .tensor(
                "blk.0.ssm_beta.weight",
                vec![h, nv],
                GgmlType::F32,
                f32_bytes(&det_vals(nv * h, 7)),
            )
            .tensor(
                "blk.0.ssm_alpha.weight",
                vec![h, nv],
                GgmlType::F32,
                f32_bytes(&det_vals(nv * h, 8)),
            )
            .tensor(
                "blk.0.ssm_conv1d.weight",
                vec![4, conv_dim],
                GgmlType::F32,
                f32_bytes(&det_vals(conv_dim * 4, 9)),
            )
            .tensor(
                "blk.0.ssm_a",
                vec![nv],
                GgmlType::F32,
                f32_bytes(&vec![-0.5; nv]),
            )
            .tensor(
                "blk.0.ssm_dt.bias",
                vec![nv],
                GgmlType::F32,
                f32_bytes(&vec![0.1; nv]),
            )
            .tensor(
                "blk.0.ssm_norm.weight",
                vec![dv],
                GgmlType::F32,
                f32_bytes(&vec![1.0; dv]),
            )
            .tensor(
                "blk.0.ssm_out.weight",
                vec![nv * dv, h],
                GgmlType::F32,
                f32_bytes(&det_vals(h * nv * dv, 10)),
            )
            .tensor(
                "blk.0.hc_ffn_norm.weight",
                vec![hc_h],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hc_h]),
            )
            .tensor(
                "blk.0.hc_ffn_down_inject.weight",
                vec![hc_h, low_rank + hc],
                GgmlType::F32,
                f32_bytes(&det_vals((low_rank + hc) * hc_h, 11)),
            )
            .tensor(
                "blk.0.hc_ffn_up.weight",
                vec![low_rank, hc_h],
                GgmlType::F32,
                f32_bytes(&det_vals(hc_h * low_rank, 12)),
            )
            .tensor(
                "blk.0.ffn_gate_inp.weight",
                vec![h, num_experts],
                GgmlType::F32,
                f32_bytes(&det_vals(num_experts * h, 13)),
            )
            .tensor(
                "blk.0.ffn_gate_exps.weight",
                vec![h, i_dim, num_experts],
                GgmlType::F32,
                f32_bytes(&det_vals(num_experts * i_dim * h, 14)),
            )
            .tensor(
                "blk.0.ffn_up_exps.weight",
                vec![h, i_dim, num_experts],
                GgmlType::F32,
                f32_bytes(&det_vals(num_experts * i_dim * h, 15)),
            )
            .tensor(
                "blk.0.ffn_down_exps.weight",
                vec![i_dim, h, num_experts],
                GgmlType::F32,
                f32_bytes(&det_vals(num_experts * h * i_dim, 16)),
            )
            .tensor(
                "output_hc_norm.weight",
                vec![hc_h],
                GgmlType::F32,
                f32_bytes(&vec![1.0; hc_h]),
            )
            .tensor(
                "output_hc_down.weight",
                vec![hc_h, low_rank],
                GgmlType::F32,
                f32_bytes(&det_vals(low_rank * hc_h, 17)),
            )
            .tensor(
                "output_hc_up.weight",
                vec![low_rank, hc_h],
                GgmlType::F32,
                f32_bytes(&det_vals(hc_h * low_rank, 18)),
            )
            .finish();

        let gguf_path = root.join("tiny-qwen4.gguf");
        std::fs::write(&gguf_path, &gguf_bytes).unwrap();
        let pkg_path = root.join("tiny-qwen4.nncoss");

        let packed = pack_gguf(&gguf_path, &pkg_path, PackPrecision::Native).unwrap();
        assert!(packed.bytes > 0);
        assert_eq!(packed.files, 2);

        // 加载源 GGUF 与打包后的原生 .nncoss，验证 logits 逐位一致！
        let (dec_gguf, tok_gguf, eos_gguf) =
            crate::load_any(&Source::open(&gguf_path).unwrap(), None).unwrap();
        let (dec_pkg, tok_pkg, eos_pkg) =
            crate::load_any(&Source::open(&pkg_path).unwrap(), None).unwrap();
        assert_eq!(tok_gguf.get_vocab_size(true), tok_pkg.get_vocab_size(true));
        assert_eq!(eos_gguf, eos_pkg);
        assert_eq!(dec_pkg.format_name(), "nncoss-f32");

        let mut s_gguf = dec_gguf.session(&Device::Cpu, 16).unwrap();
        let mut s_pkg = dec_pkg.session(&Device::Cpu, 16).unwrap();
        s_gguf.prefill(&[1, 3, 5]).unwrap();
        s_pkg.prefill(&[1, 3, 5]).unwrap();
        assert_eq!(
            s_gguf.last_logits().unwrap(),
            s_pkg.last_logits().unwrap(),
            "prefill logits 应逐位一致"
        );
        s_gguf.decode(7).unwrap();
        s_pkg.decode(7).unwrap();
        assert_eq!(
            s_gguf.last_logits().unwrap(),
            s_pkg.last_logits().unwrap(),
            "decode logits 应逐位一致"
        );

        let inspected = crate::inspect(&pkg_path).unwrap();
        assert_eq!((inspected.layer_count, inspected.hidden_size), (1, h));

        std::fs::remove_dir_all(&root).unwrap();
    }
}
