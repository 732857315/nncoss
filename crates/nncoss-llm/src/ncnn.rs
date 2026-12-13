//! 纯 Rust `ncnn_llm` INT8 分块量化（块长 64）Qwen3 模型导入器（替代原 `tools/ncnn_int8_to_nncoss.py`）。
//!
//! 直接读取 `model.json`、`qwen3_decoder.ncnn.param/.bin` 与 `qwen3_embed_token.ncnn.bin`，
//! 逐字节保留全部 int8 量化码并将 `scale` 转为 `1 / scale` 还原系数，写出原生 `.nncoss` 模型包。

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use nncoss_nn::Content;
use nncoss_nn::package::Packed;
use serde_json::Value;

const BLOCK_SIZE: usize = 64;
const BF16_TAG: u32 = 0x0134_8B83;
const FLAG_TIED: u32 = 1;
const FLAG_QK_NORM: u32 = 4;
const FLAG_INT8: u32 = 32;
const FLAG_BF16_EMBEDDINGS: u32 = 256;

/// `nncoss pack` 导入 ncnn INT8 目录时的选项。
#[derive(Debug, Clone)]
pub struct NcnnPackOptions {
    pub tokenizer: PathBuf,
    pub rope_theta: Option<f32>,
    pub max_context: usize,
    pub bf16_embeddings: bool,
}

/// 判断目录是否为 `ncnn_llm` 模型目录（含 `model.json` 且其 `params.decoder_param` 非空）。
pub fn is_ncnn_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let meta_path = dir.join("model.json");
    let Ok(text) = fs::read_to_string(meta_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    v.get("params")
        .and_then(|p| p.get("decoder_param"))
        .and_then(Value::as_str)
        .is_some()
}

struct BinReader<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> BinReader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or("decoder.bin 偏移溢出")?;
        if end > self.data.len() {
            return Err("decoder.bin 提前结束".into());
        }
        let part = &self.data[self.offset..end];
        self.offset = end;
        Ok(part)
    }
}

struct NcnnNorm {
    gamma: Vec<f32>,
    eps: f32,
}

struct NcnnGemm {
    name: String,
    rows: usize,
    cols: usize,
    codes: Vec<i8>,
    scales: Vec<f32>,
}

fn parse_param_and_bin(
    param_path: &Path,
    bin_path: &Path,
) -> Result<(Vec<NcnnNorm>, Vec<NcnnGemm>), String> {
    let text = fs::read_to_string(param_path)
        .map_err(|e| format!("读取 {} 失败：{e}", param_path.display()))?;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("7767517") {
        return Err(format!(
            "{} 不是有效的 ncnn param 文件",
            param_path.display()
        ));
    }
    let _counts = lines.next();

    let bin = fs::read(bin_path).map_err(|e| format!("读取 {} 失败：{e}", bin_path.display()))?;
    let mut reader = BinReader {
        data: &bin,
        offset: 0,
    };
    let mut norms = Vec::new();
    let mut gemms = Vec::new();

    for line in lines {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.is_empty() {
            continue;
        }
        let kind = fields[0];
        let name = fields[1];
        let bottoms: usize = fields[2]
            .parse()
            .map_err(|_| format!("{name}: bottoms 无效"))?;
        let tops: usize = fields[3]
            .parse()
            .map_err(|_| format!("{name}: tops 无效"))?;
        let mut params = HashMap::new();
        for item in &fields[4 + bottoms + tops..] {
            if let Some((k, v)) = item.split_once('=')
                && let Ok(ki) = k.parse::<i32>()
            {
                params.insert(ki, v);
            }
        }
        match kind {
            "RMSNorm" => {
                let size: usize = params.get(&0).and_then(|s| s.parse().ok()).unwrap_or(0);
                if params.get(&2).copied() == Some("0") {
                    return Err(format!("{name}: 不带 affine 的 RMSNorm 暂不支持"));
                }
                let raw = reader.take(size * 4)?;
                let gamma: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let eps: f32 = params.get(&1).and_then(|s| s.parse().ok()).unwrap_or(1e-6);
                norms.push(NcnnNorm { gamma, eps });
            }
            "Gemm" => {
                if params.get(&18).copied() != Some("801")
                    || params.get(&5).copied() != Some("1")
                    || params.get(&3).copied() != Some("1")
                {
                    return Err(format!(
                        "{name}: 只支持 18=801（8 bit、64 元素分块）、constantB、transB 的 Gemm"
                    ));
                }
                if params.get(&10).copied().unwrap_or("-1") != "-1" {
                    return Err(format!("{name}: 带 bias 的 Gemm 暂不支持"));
                }
                let rows: usize = params
                    .get(&8)
                    .ok_or_else(|| format!("{name}: 缺少行数 8="))?
                    .parse()
                    .map_err(|_| format!("{name}: 行数无效"))?;
                let cols: usize = params
                    .get(&9)
                    .ok_or_else(|| format!("{name}: 缺少列数 9="))?
                    .parse()
                    .map_err(|_| format!("{name}: 列数无效"))?;
                let count = rows * cols;
                let codes: Vec<i8> = reader.take(count)?.iter().map(|&b| b as i8).collect();
                let pad = (4 - (count % 4)) % 4;
                reader.take(pad)?;
                let blocks = cols.div_ceil(BLOCK_SIZE);
                let scales: Vec<f32> = reader
                    .take(rows * blocks * 4)?
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                gemms.push(NcnnGemm {
                    name: name.to_string(),
                    rows,
                    cols,
                    codes,
                    scales,
                });
            }
            "Input" | "Split" | "Reshape" | "Permute" | "BinaryOp" | "RotaryEmbed" | "Swish"
            | "SDPA" => {}
            other => return Err(format!("{name}: 未知的带权重层 {other}")),
        }
    }
    if reader.offset != reader.data.len() {
        return Err(format!(
            "decoder.bin 剩余 {} 字节未解析",
            reader.data.len() - reader.offset
        ));
    }
    Ok((norms, gemms))
}

fn encode_ncnn_int8(g: &NcnnGemm, out: &mut Vec<u8>) -> Result<(), String> {
    if g.codes.contains(&-128) {
        return Err(format!("{}: 权重码含 -128，超出 [-127, 127]", g.name));
    }
    let blocks = g.cols.div_ceil(BLOCK_SIZE);
    let mut padded = vec![0_i8; g.rows * blocks * BLOCK_SIZE];
    for r in 0..g.rows {
        padded[r * blocks * BLOCK_SIZE..r * blocks * BLOCK_SIZE + g.cols]
            .copy_from_slice(&g.codes[r * g.cols..(r + 1) * g.cols]);
    }
    for (idx, &scale) in g.scales.iter().enumerate() {
        let descaled = if scale != 0.0 {
            (1.0_f64 / f64::from(scale)) as f32
        } else {
            let blk = &padded[idx * BLOCK_SIZE..(idx + 1) * BLOCK_SIZE];
            if blk.iter().any(|&c| c != 0) {
                return Err(format!("{}: scale 为零的块含有非零码", g.name));
            }
            0.0
        };
        out.extend_from_slice(&descaled.to_le_bytes());
    }
    for &c in &padded {
        out.push(c as u8);
    }
    Ok(())
}

/// 将 `ncnn_llm` Qwen3 INT8 目录打包为原生 `.nncoss` 模型包（与原 Python 转换器逐字节一致）。
pub fn pack_ncnn_int8(
    model_dir: &Path,
    output: &Path,
    opts: &NcnnPackOptions,
) -> Result<Packed, String> {
    let meta_text = fs::read_to_string(model_dir.join("model.json"))
        .map_err(|e| format!("读取 model.json 失败：{e}"))?;
    let meta: Value =
        serde_json::from_str(&meta_text).map_err(|e| format!("解析 model.json 失败：{e}"))?;
    if meta.get("type").and_then(Value::as_str) != Some("qwen3") {
        return Err(format!("只支持 qwen3，实际为 {:?}", meta.get("type")));
    }
    let files = meta.get("params").ok_or("model.json 缺少 params")?;
    let embed_bin = files
        .get("embed_token_bin")
        .and_then(Value::as_str)
        .ok_or("model.json 缺少 embed_token_bin")?;
    if files.get("proj_out_bin").and_then(Value::as_str) != Some(embed_bin) {
        return Err("只支持嵌入与 LM Head 共用权重的模型".into());
    }
    let rope = meta
        .get("setting")
        .and_then(|s| s.get("rope"))
        .ok_or("model.json 缺少 setting.rope")?;
    if rope.get("type").and_then(Value::as_str) != Some("RoPE") {
        return Err("只支持标准 RoPE".into());
    }
    let theta = opts.rope_theta.unwrap_or_else(|| {
        rope.get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(100_000.0) as f32
    });
    let head_dim = rope
        .get("rope_head_dim")
        .and_then(Value::as_u64)
        .ok_or("model.json 缺少 rope_head_dim")? as usize;

    let decoder_param = files
        .get("decoder_param")
        .and_then(Value::as_str)
        .ok_or("model.json 缺少 decoder_param")?;
    let decoder_bin = files
        .get("decoder_bin")
        .and_then(Value::as_str)
        .ok_or("model.json 缺少 decoder_bin")?;
    let (norms, gemms) =
        parse_param_and_bin(&model_dir.join(decoder_param), &model_dir.join(decoder_bin))?;
    let layers = gemms.len() / 7;
    if layers == 0 || gemms.len() != layers * 7 || norms.len() != layers * 4 + 1 {
        return Err(format!(
            "层数不符：{} 个 Gemm、{} 个 RMSNorm",
            gemms.len(),
            norms.len()
        ));
    }
    let hidden = norms[0].gamma.len();
    let (q_dim, kv_dim, intermediate) = (gemms[0].rows, gemms[1].rows, gemms[4].rows);
    let (heads, kv_heads) = (q_dim / head_dim, kv_dim / head_dim);
    let epsilon = norms[0].eps;

    let embed_raw = fs::read(model_dir.join(embed_bin))
        .map_err(|e| format!("读取嵌入 {} 失败：{e}", embed_bin))?;
    if embed_raw.len() < 4 {
        return Err("嵌入文件过短".into());
    }
    let tag = u32::from_le_bytes([embed_raw[0], embed_raw[1], embed_raw[2], embed_raw[3]]);
    if tag != BF16_TAG {
        return Err(format!("嵌入不是 ncnn bf16 数据（tag {tag:#x}）"));
    }
    let payload = &embed_raw[4..];
    if payload.len() % (hidden * 2) != 0 {
        return Err("嵌入长度不是 hidden 的整数倍".into());
    }
    let vocab = payload.len() / (hidden * 2);
    for chunk in payload.chunks_exact(2) {
        let bits = u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16;
        if !f32::from_bits(bits).is_finite() {
            return Err("嵌入包含非有限值".into());
        }
    }

    let mut flags = FLAG_TIED | FLAG_QK_NORM | FLAG_INT8;
    if opts.bf16_embeddings {
        flags |= FLAG_BF16_EMBEDDINGS;
    }

    let mut decoder = Vec::new();
    decoder.extend_from_slice(b"NNCSLLM\0");
    for v in [
        1_u32,
        1,
        vocab as u32,
        hidden as u32,
        intermediate as u32,
        layers as u32,
        heads as u32,
        kv_heads as u32,
        head_dim as u32,
        opts.max_context as u32,
        flags,
        0,
    ] {
        decoder.extend_from_slice(&v.to_le_bytes());
    }
    decoder.extend_from_slice(&epsilon.to_le_bytes());
    decoder.extend_from_slice(&theta.to_le_bytes());

    if opts.bf16_embeddings {
        decoder.extend_from_slice(payload);
    } else {
        for chunk in payload.chunks_exact(2) {
            let bits = u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16;
            decoder.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let expected = [
        ("q", q_dim, hidden),
        ("k", kv_dim, hidden),
        ("v", kv_dim, hidden),
        ("o", hidden, q_dim),
        ("gate", intermediate, hidden),
        ("up", intermediate, hidden),
        ("down", hidden, intermediate),
    ];
    let write_f32 = |buf: &mut Vec<u8>, vals: &[f32]| {
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    for layer in 0..layers {
        let g = &gemms[layer * 7..(layer + 1) * 7];
        let n = &norms[layer * 4..(layer + 1) * 4];
        for ((label, er, ec), gemm) in expected.iter().zip(g) {
            if (gemm.rows, gemm.cols) != (*er, *ec) {
                return Err(format!(
                    "第 {layer} 层 {label}（{}）形状 ({}, {}) 应为 ({er}, {ec})",
                    gemm.name, gemm.rows, gemm.cols
                ));
            }
        }
        let norm_lens: Vec<usize> = n.iter().map(|x| x.gamma.len()).collect();
        if norm_lens != [hidden, head_dim, head_dim, hidden] {
            return Err(format!("第 {layer} 层 RMSNorm 尺寸不符：{norm_lens:?}"));
        }
        write_f32(&mut decoder, &n[0].gamma);
        for gemm in &g[..3] {
            encode_ncnn_int8(gemm, &mut decoder)?;
        }
        write_f32(&mut decoder, &n[1].gamma);
        write_f32(&mut decoder, &n[2].gamma);
        encode_ncnn_int8(&g[3], &mut decoder)?;
        write_f32(&mut decoder, &n[3].gamma);
        for gemm in &g[4..] {
            encode_ncnn_int8(gemm, &mut decoder)?;
        }
    }
    write_f32(&mut decoder, &norms[layers * 4].gamma);

    crate::assemble(
        Content::Bytes(decoder),
        Content::File(opts.tokenizer.clone()),
        Vec::new(),
        output,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn parses_and_packs_synthetic_ncnn_int8_dir() {
        let root = std::env::temp_dir().join(format!("nncoss-ncnn-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let (vocab, hidden, inner, heads, kv_heads, hd) = (8, 8, 16, 2, 1, 4);
        let (q_dim, kv_dim) = (heads * hd, kv_heads * hd);
        let meta = serde_json::json!({
            "type": "qwen3",
            "params": {
                "decoder_param": "decoder.param",
                "decoder_bin": "decoder.bin",
                "embed_token_bin": "embed.bin",
                "proj_out_bin": "embed.bin"
            },
            "setting": {
                "rope": { "type": "RoPE", "rope_theta": 100000.0, "rope_head_dim": hd }
            }
        });
        fs::write(root.join("model.json"), meta.to_string()).unwrap();

        // 写 bf16 嵌入
        let mut embed = Vec::new();
        embed.extend_from_slice(&BF16_TAG.to_le_bytes());
        for i in 0..(vocab * hidden) {
            let v = ((i % 7) as f32 - 3.0) * 0.1;
            let bf16 = (v.to_bits() >> 16) as u16;
            embed.extend_from_slice(&bf16.to_le_bytes());
        }
        fs::write(root.join("embed.bin"), embed).unwrap();

        // 写 param + bin（1 层，7 个 Gemm + 5 个 RMSNorm）
        let mut param = String::from("7767517\n12 12\n");
        let mut bin = Vec::new();
        let push_norm = |param: &mut String, bin: &mut Vec<u8>, name: &str, size: usize| {
            param.push_str(&format!("RMSNorm {name} 1 1 a b 0={size} 1=1e-6 2=1\n"));
            for _ in 0..size {
                bin.extend_from_slice(&1.0_f32.to_le_bytes());
            }
        };
        let push_gemm =
            |param: &mut String, bin: &mut Vec<u8>, name: &str, rows: usize, cols: usize| {
                param.push_str(&format!(
                    "Gemm {name} 1 1 a b 3=1 5=1 8={rows} 9={cols} 10=-1 18=801\n"
                ));
                let count = rows * cols;
                bin.extend(std::iter::repeat_n(2_u8, count));
                bin.extend(std::iter::repeat_n(0_u8, (4 - (count % 4)) % 4));
                let blocks = cols.div_ceil(BLOCK_SIZE);
                for _ in 0..(rows * blocks) {
                    bin.extend_from_slice(&10.0_f32.to_le_bytes());
                }
            };
        push_norm(&mut param, &mut bin, "in_norm", hidden);
        push_gemm(&mut param, &mut bin, "q", q_dim, hidden);
        push_norm(&mut param, &mut bin, "q_norm", hd);
        push_gemm(&mut param, &mut bin, "k", kv_dim, hidden);
        push_norm(&mut param, &mut bin, "k_norm", hd);
        push_gemm(&mut param, &mut bin, "v", kv_dim, hidden);
        push_gemm(&mut param, &mut bin, "o", hidden, q_dim);
        push_norm(&mut param, &mut bin, "ffn_norm", hidden);
        push_gemm(&mut param, &mut bin, "gate", inner, hidden);
        push_gemm(&mut param, &mut bin, "up", inner, hidden);
        push_gemm(&mut param, &mut bin, "down", hidden, inner);
        push_norm(&mut param, &mut bin, "out_norm", hidden);
        fs::write(root.join("decoder.param"), param).unwrap();
        fs::write(root.join("decoder.bin"), bin).unwrap();
        fs::write(root.join("tokenizer.json"), "{}").unwrap();

        assert!(is_ncnn_dir(&root));
        let out_pkg = root.join("out.nncoss");
        pack_ncnn_int8(
            &root,
            &out_pkg,
            &NcnnPackOptions {
                tokenizer: root.join("tokenizer.json"),
                rope_theta: None,
                max_context: 512,
                bf16_embeddings: true,
            },
        )
        .unwrap();
        let dec = crate::decoder_bytes(&out_pkg).unwrap();
        let model = Model::from_bytes(&dec).unwrap();
        assert!(model.config().int8);
        assert_eq!(model.config().int8_block, 64);
        assert!(model.config().bf16_embeddings);
        assert_eq!(model.config().rope_theta, 100_000.0);
        let _ = fs::remove_dir_all(&root);
    }
}
