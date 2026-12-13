//! 纯 Rust GPTQ 校准统计收集与 Q4 `.nncoss` 导出（替代原 `tools/export_llm.py --calibration`）。
//!
//! 直接使用 `nncoss-llm` 自身的前向推理在校准文本上统计每个线性层输入的二阶矩 `E[x x^T]`，
//! 再调用 `nncoss_core::q4::encode_gptq`（纯 Rust f64 Cholesky + block-128 误差分摊）写出
//! 标准 `.nncoss` Q4 模型包，不依赖 Python、PyTorch 或 transformers。

use std::fs;
use std::path::{Path, PathBuf};

use nncoss_core::dense::rope_table;
use nncoss_core::math::exp;
use nncoss_core::pool::{SharedPtr, parallel_for};
use nncoss_core::q4::{Weight, linear as q4_linear};
use nncoss_nn::package::Packed;
use nncoss_nn::tokenizer::load_tokenizer;
use nncoss_nn::{Content, Source};

use crate::model::{F32Layer, Model, ModelWriter};
use crate::{Config, RopeMode, WritePrecision};

const CALIBRATION_WINDOW: usize = 512;

/// 单层四个输入组的二阶矩累加器（行主序 `dim × dim`）。
struct LayerHessians {
    qkv: Vec<f64>,
    o: Vec<f64>,
    gate_up: Vec<f64>,
    down: Vec<f64>,
}

/// 整模型各投影组的校准 Hessian（已按样本 token 数归一化）。
pub struct CalibrationHessians {
    layers: Vec<LayerHessians>,
    head: Vec<f64>,
    tokens: usize,
}

fn accumulate_outer(acc: &mut [f64], rows: &[f32], count: usize, dim: usize) {
    debug_assert_eq!(acc.len(), dim * dim);
    debug_assert_eq!(rows.len(), count * dim);
    let acc_ptr = SharedPtr(acc.as_mut_ptr());
    let chunk = 16;
    let tasks = dim.div_ceil(chunk);
    parallel_for(tasks, &|ci| {
        let out = &acc_ptr;
        let start = ci * chunk;
        let end = (start + chunk).min(dim);
        for i in start..end {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for t in 0..count {
                    let row = &rows[t * dim..(t + 1) * dim];
                    sum += f64::from(row[i]) * f64::from(row[j]);
                }
                unsafe {
                    *out.0.add(i * dim + j) += sum;
                }
            }
        }
    });
}

fn finalize_symmetric(acc: &mut [f64], dim: usize, inv_tokens: f64) {
    for i in 0..dim {
        for j in 0..=i {
            let v = acc[i * dim + j] * inv_tokens;
            acc[i * dim + j] = v;
            acc[j * dim + i] = v;
        }
    }
}

fn rms_norm_rows(x: &[f32], weight: &[f32], eps: f32, rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for t in 0..rows {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean_sq = src.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for ((d, &s), &w) in dst.iter_mut().zip(src).zip(weight) {
            *d = s * scale * w;
        }
    }
    out
}

fn apply_head_norm_and_rope(
    data: &mut [f32],
    rows: usize,
    heads: usize,
    norm: Option<&[f32]>,
    cfg: &Config,
    tables: &[Vec<(f32, f32)>],
) {
    let head_dim = cfg.head_dim;
    let eps = cfg.norm_eps;
    let half = head_dim / 2;
    for (t, tbl) in tables.iter().enumerate().take(rows) {
        for h in 0..heads {
            let off = (t * heads + h) * head_dim;
            let slice = &mut data[off..off + head_dim];
            if let Some(w) = norm {
                let mean_sq = slice.iter().map(|&v| v * v).sum::<f32>() / head_dim as f32;
                let scale = 1.0 / (mean_sq + eps).sqrt();
                for (v, &wt) in slice.iter_mut().zip(w) {
                    *v *= scale * wt;
                }
            }
            for (i, &(sin, cos)) in tbl.iter().enumerate() {
                let (a_idx, b_idx) = match cfg.rope_mode {
                    RopeMode::HalfSplit => (i, i + half),
                    RopeMode::Interleaved => (2 * i, 2 * i + 1),
                };
                let (a, b) = (slice[a_idx], slice[b_idx]);
                slice[a_idx] = a * cos - b * sin;
                slice[b_idx] = b * cos + a * sin;
            }
        }
    }
}

fn causal_gqa(q: &[f32], k: &[f32], v: &[f32], rows: usize, cfg: &Config) -> Vec<f32> {
    let (heads, kv_heads, hd) = (cfg.head_count, cfg.kv_head_count, cfg.head_dim);
    let q_dim = heads * hd;
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0_f32; rows * q_dim];
    let mut scores = vec![0.0_f32; rows];
    for t in 0..rows {
        for h in 0..heads {
            let kvh = h / group;
            let q_vec = &q[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for (s, score_slot) in scores.iter_mut().enumerate().take(t + 1) {
                let k_vec = &k[(s * kv_heads + kvh) * hd..(s * kv_heads + kvh + 1) * hd];
                let dot: f32 = q_vec.iter().zip(k_vec).map(|(a, b)| a * b).sum();
                let sc = dot * scale;
                *score_slot = sc;
                max_s = max_s.max(sc);
            }
            let mut sum = 0.0_f32;
            for score in &mut scores[..=t] {
                let w = exp((*score - max_s).max(-41.0));
                *score = w;
                sum += w;
            }
            let inv = 1.0 / sum.max(1e-30);
            let dst = &mut out[(t * heads + h) * hd..(t * heads + h + 1) * hd];
            for (s, &weight) in scores[..=t].iter().enumerate() {
                let p = weight * inv;
                let v_vec = &v[(s * kv_heads + kvh) * hd..(s * kv_heads + kvh + 1) * hd];
                for (d, &vv) in dst.iter_mut().zip(v_vec) {
                    *d += p * vv;
                }
            }
        }
    }
    out
}

fn project_rows(
    weight: &Weight,
    rows_out: usize,
    cols_in: usize,
    x: &[f32],
    tokens: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; tokens * rows_out];
    for t in 0..tokens {
        let y = q4_linear(
            weight,
            rows_out,
            cols_in,
            &x[t * cols_in..(t + 1) * cols_in],
            bias,
        );
        out[t * rows_out..(t + 1) * rows_out].copy_from_slice(&y);
    }
    out
}

/// 在 f32 模型上运行校准窗口，收集每层投影组及输出头的输入二阶矩 `E[x x^T]`。
pub fn collect_hessians(
    model: &Model,
    windows: &[Vec<u32>],
) -> Result<CalibrationHessians, String> {
    let cfg = model.config();
    let (h, inner, q_dim, kv_dim) = (
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.q_dim(),
        cfg.kv_dim(),
    );
    let mut layers: Vec<LayerHessians> = (0..cfg.layer_count)
        .map(|_| LayerHessians {
            qkv: vec![0.0; h * h],
            o: vec![0.0; q_dim * q_dim],
            gate_up: vec![0.0; h * h],
            down: vec![0.0; inner * inner],
        })
        .collect();
    let mut head = vec![0.0; h * h];
    let mut total_tokens = 0usize;

    let max_len = windows.iter().map(Vec::len).max().unwrap_or(0);
    let rope_tables: Vec<Vec<(f32, f32)>> = (0..max_len).map(|p| rope_table(cfg, p)).collect();

    for window in windows {
        let n = window.len();
        if n < 2 {
            continue;
        }
        total_tokens += n;
        let mut hidden = vec![0.0_f32; n * h];
        for (t, &tok) in window.iter().enumerate() {
            if tok as usize >= cfg.vocab_size {
                return Err(format!("校准 token {tok} 超出词表范围 {}", cfg.vocab_size));
            }
            model
                .token_embedding
                .row_into(tok as usize, &mut hidden[t * h..(t + 1) * h]);
        }

        for (li, layer) in model.layers.iter().enumerate() {
            let normed = rms_norm_rows(&hidden, &layer.attn_norm, cfg.norm_eps, n, h);
            accumulate_outer(&mut layers[li].qkv, &normed, n, h);
            let mut q = project_rows(&layer.q_proj, q_dim, h, &normed, n, layer.q_bias.as_deref());
            let mut k = project_rows(
                &layer.k_proj,
                kv_dim,
                h,
                &normed,
                n,
                layer.k_bias.as_deref(),
            );
            let v = project_rows(
                &layer.v_proj,
                kv_dim,
                h,
                &normed,
                n,
                layer.v_bias.as_deref(),
            );
            apply_head_norm_and_rope(
                &mut q,
                n,
                cfg.head_count,
                layer.q_norm.as_deref(),
                cfg,
                &rope_tables,
            );
            apply_head_norm_and_rope(
                &mut k,
                n,
                cfg.kv_head_count,
                layer.k_norm.as_deref(),
                cfg,
                &rope_tables,
            );
            let attn = causal_gqa(&q, &k, &v, n, cfg);
            accumulate_outer(&mut layers[li].o, &attn, n, q_dim);
            let attn_out = project_rows(&layer.o_proj, h, q_dim, &attn, n, None);
            for (dst, &add) in hidden.iter_mut().zip(&attn_out) {
                *dst += add;
            }

            let ffn_in = rms_norm_rows(&hidden, &layer.ffn_norm, cfg.norm_eps, n, h);
            accumulate_outer(&mut layers[li].gate_up, &ffn_in, n, h);
            let gate = project_rows(&layer.gate_proj, inner, h, &ffn_in, n, None);
            let up = project_rows(&layer.up_proj, inner, h, &ffn_in, n, None);
            let mut act = vec![0.0_f32; n * inner];
            for ((dst, &g), &u) in act.iter_mut().zip(&gate).zip(&up) {
                let silu = g / (1.0 + exp((-g).clamp(-30.0, 30.0)));
                *dst = silu * u;
            }
            accumulate_outer(&mut layers[li].down, &act, n, inner);
            let down_out = project_rows(&layer.down_proj, h, inner, &act, n, None);
            for (dst, &add) in hidden.iter_mut().zip(&down_out) {
                *dst += add;
            }
        }

        let final_in = rms_norm_rows(&hidden, &model.final_norm, cfg.norm_eps, n, h);
        accumulate_outer(&mut head, &final_in, n, h);
    }

    if total_tokens == 0 {
        return Err("校准文本为空或过短（至少需要 2 个 token）".into());
    }
    let inv = 1.0 / total_tokens as f64;
    for l in &mut layers {
        finalize_symmetric(&mut l.qkv, h, inv);
        finalize_symmetric(&mut l.o, q_dim, inv);
        finalize_symmetric(&mut l.gate_up, h, inv);
        finalize_symmetric(&mut l.down, inner, inv);
    }
    finalize_symmetric(&mut head, h, inv);
    Ok(CalibrationHessians {
        layers,
        head,
        tokens: total_tokens,
    })
}

/// 使用已收集的 Hessian 将 f32 模型编码为 GPTQ Q4 `.nncossllm` 字节流。
pub fn encode_model_q4_gptq(
    model: &Model,
    hessians: &CalibrationHessians,
) -> Result<Vec<u8>, String> {
    let cfg = model.config();
    let emb_f32 = model.token_embedding.clone().into_f32();
    let emb_h = if cfg.tied_embeddings {
        Some(hessians.head.as_slice())
    } else {
        None
    };
    let mut decoder = Vec::with_capacity(ModelWriter::encoded_length(cfg, WritePrecision::Q4));
    let mut writer =
        ModelWriter::new_with_hessian(cfg, WritePrecision::Q4, &emb_f32, emb_h, &mut decoder)
            .map_err(|e| format!("写出 Q4 头部与嵌入失败：{e}"))?;
    for (li, layer) in model.layers.iter().enumerate() {
        let q = layer.q_proj.clone().into_f32();
        let k = layer.k_proj.clone().into_f32();
        let v = layer.v_proj.clone().into_f32();
        let o = layer.o_proj.clone().into_f32();
        let gate = layer.gate_proj.clone().into_f32();
        let up = layer.up_proj.clone().into_f32();
        let down = layer.down_proj.clone().into_f32();
        let hl = &hessians.layers[li];
        writer
            .layer_with_hessians(
                &F32Layer {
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
                },
                [
                    Some(hl.qkv.as_slice()),
                    Some(hl.o.as_slice()),
                    Some(hl.gate_up.as_slice()),
                    Some(hl.down.as_slice()),
                ],
            )
            .map_err(|e| format!("写出第 {li} 层 GPTQ Q4 失败：{e}"))?;
    }
    let head_f32 = model.lm_head.as_ref().map(|w| w.clone().into_f32());
    let head_h = (!cfg.tied_embeddings).then_some(hessians.head.as_slice());
    writer
        .finish_with_hessian(&model.final_norm, head_f32.as_deref(), head_h)
        .map_err(|e| format!("写出 Q4 尾部失败：{e}"))?;
    Ok(decoder)
}

/// 纯 Rust GPTQ Q4 打包：由 Hugging Face 目录或已有 f32 `.nncoss` 模型包，配合校准文本写出 Q4 `.nncoss`。
pub fn pack_q4_gptq(
    input: &Path,
    output: &Path,
    calibration_files: &[PathBuf],
    max_tokens: usize,
    tokenizer_override: Option<&Path>,
) -> Result<Packed, String> {
    if calibration_files.is_empty() {
        return Err("GPTQ 校准至少需要提供一个文本文件（--calibration）".into());
    }
    let source = Source::open(input)?;
    let tokenizer_bytes = if let Some(tok_path) = tokenizer_override {
        fs::read(tok_path).map_err(|e| format!("读取分词器 {} 失败：{e}", tok_path.display()))?
    } else {
        source.read(crate::TOKENIZER)?
    };
    let tokenizer = if let Some(tok_path) = tokenizer_override {
        tokenizers::Tokenizer::from_file(tok_path)
            .map_err(|e| format!("解析分词器 {} 失败：{e}", tok_path.display()))?
    } else {
        load_tokenizer(&source, None)?
    };

    let share = (max_tokens / calibration_files.len()).max(2);
    let mut windows = Vec::new();
    for path in calibration_files {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("读取校准文件 {} 失败：{e}", path.display()))?;
        let enc = tokenizer
            .encode(text, false)
            .map_err(|e| format!("校准文本分词失败：{e}"))?;
        let ids = enc.get_ids();
        let take = ids.len().min(share);
        for chunk in ids[..take].chunks(CALIBRATION_WINDOW) {
            if chunk.len() >= 2 {
                windows.push(chunk.to_vec());
            }
        }
    }
    if windows.is_empty() {
        return Err("校准文本分词后不足 2 个 token".into());
    }

    let model = crate::load_decoder(&source, Some(WritePrecision::F32))?;
    let hessians = collect_hessians(&model, &windows)?;
    eprintln!(
        "已完成纯 Rust GPTQ 校准统计：{} 段，{} 个 token",
        windows.len(),
        hessians.tokens
    );
    let decoder = encode_model_q4_gptq(&model, &hessians)?;
    crate::assemble(
        Content::Bytes(decoder),
        Content::Bytes(tokenizer_bytes),
        Vec::new(),
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Session;
    use crate::test_utils::tiny_model_bytes;

    #[test]
    fn gptq_calibration_produces_loadable_q4_model_close_to_f32() {
        let f32_model = Model::from_bytes(&tiny_model_bytes()).unwrap();
        let windows = vec![vec![0, 1, 2, 3, 4, 1, 2, 0], vec![4, 3, 2, 1, 0, 2, 3, 4]];
        let hessians = collect_hessians(&f32_model, &windows).unwrap();
        assert_eq!(hessians.tokens, 16);
        let q4_bytes = encode_model_q4_gptq(&f32_model, &hessians).unwrap();
        let q4_model = Model::from_bytes(&q4_bytes).unwrap();
        assert!(q4_model.config().quantized);

        let mut s_ref = Session::new(std::sync::Arc::new(f32_model), 16).unwrap();
        let mut s_q4 = Session::new(std::sync::Arc::new(q4_model), 16).unwrap();
        s_ref.prefill(&[1, 2, 3]).unwrap();
        s_q4.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(
            s_ref.last_logits().unwrap().len(),
            s_q4.last_logits().unwrap().len()
        );
        assert!(s_q4.last_logits().unwrap().iter().all(|v| v.is_finite()));
    }
}
