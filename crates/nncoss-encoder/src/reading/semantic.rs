//! Read-only sentence features from a packed dense Q4 model. Only the
//! first attention sublayer is resident. Vocabulary rows are read on demand
//! from the same open package, with no decoder session or output head.
use nncoss_llm::{DECODER, HEADER_BYTES, RopeMode, TOKENIZER, WEIGHTS, tensor_layout};
use nncoss_nn::{
    Device, Package, QuantEncoding,
    layers::{Attention, Linear, Mask, RmsNorm, Rope, RopeTable},
    storage::Storage,
    tokenizer::Tokenizer,
};
use std::{path::Path, sync::Arc};

const TOKENS: usize = 24;
const MAX_TOKENIZER_BYTES: u64 = 64 << 20;

pub struct Semantic {
    tokenizer: Tokenizer,
    storage: Arc<dyn Storage>,
    embedding_offset: u64,
    vocabulary: usize,
    width: usize,
    parameters: usize,
    input: RmsNorm,
    attention: Attention,
    rope: RopeTable,
}

impl Semantic {
    pub fn open(path: &Path) -> Result<Self, String> {
        let package = Package::open(path)?;
        let entry = package
            .decoder(WEIGHTS, DECODER)
            .ok_or("模型包缺少稠密权重")?;
        if entry.length() < HEADER_BYTES as u64 || entry.format != "q4" {
            return Err("语义编码需要完整的 Q4 稠密权重头".into());
        }
        let storage = package.storage();
        let base = entry.offset();
        let header = storage.read_vec(base, HEADER_BYTES)?;
        let (cfg, tensors) = tensor_layout(&header).map_err(|e| e.to_string())?;
        // tensor_layout validates arithmetic against the header. Check the
        // entire layout against the declared span before reading any tensor.
        if !cfg.quantized
            || tensors.last().is_none_or(|t| {
                t.offset.checked_add(t.byte_count).map(|end| end as u64) != Some(entry.length())
            })
        {
            return Err("Q4 权重布局与模型包区间不符".into());
        }
        let tensor = |name: &str| {
            let layer = (name != "embed_tokens").then_some(0);
            tensors
                .iter()
                .find(|t| t.layer == layer && t.kind == name)
                .ok_or_else(|| format!("缺少编码张量 {name}"))
        };
        let embedding = tensor("embed_tokens")?;
        embedding
            .rows
            .checked_mul(embedding.columns)
            .ok_or("嵌入表参数计数溢出")?;
        let mut parameters = 0usize;
        for t in tensors.iter().filter(|t| t.layer == Some(0)) {
            parameters = parameters
                .checked_add(t.rows.checked_mul(t.columns).ok_or("编码张量过大")?)
                .ok_or("编码层参数计数溢出")?;
            if t.kind == "o_proj" {
                break;
            }
        }
        if parameters > 32 * 1024 * 1024 || cfg.hidden_size > 8192 || cfg.q_dim() > 16384 {
            return Err("首层注意力超过当前编码器内存预算".into());
        }
        let values = |name: &str| -> Result<Vec<f32>, String> {
            let t = tensor(name)?;
            if t.quantized || t.rows != 1 || t.byte_count != t.columns * 4 {
                return Err(format!("{name} 应为 f32 向量"));
            }
            let raw = storage.read_vec(base + t.offset as u64, t.byte_count)?;
            let v = raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect::<Vec<_>>();
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("{name} 含非有限参数"));
            }
            Ok(v)
        };
        let norm = |name: &str| RmsNorm::new(values(name)?, cfg.norm_eps);
        let projection = |name: &str, bias: Option<&str>| {
            let t = tensor(name)?;
            let raw = storage.read_vec(base + t.offset as u64, t.byte_count)?;
            let weight = QuantEncoding::Q4.into_weight(t.rows, t.columns, raw)?;
            Linear::from_weight(weight, bias.map(values).transpose()?, t.rows, t.columns)
        };
        let input = norm("input_layernorm")?;
        let attention = Attention::new(
            projection("q_proj", cfg.qkv_bias.then_some("q_bias"))?,
            projection("k_proj", cfg.qkv_bias.then_some("k_bias"))?,
            projection("v_proj", cfg.qkv_bias.then_some("v_bias"))?,
            projection("o_proj", None)?,
            cfg.qk_norm.then(|| norm("q_norm")).transpose()?,
            cfg.qk_norm.then(|| norm("k_norm")).transpose()?,
            cfg.head_count,
            cfg.kv_head_count,
        )?;
        let mode = match cfg.rope_mode {
            RopeMode::HalfSplit => Rope::HalfSplit,
            RopeMode::Interleaved => Rope::Interleaved,
        };
        let rope = RopeTable::new(
            TOKENS.min(cfg.max_context),
            cfg.head_dim,
            cfg.rope_theta,
            mode,
        );
        if !matches!(
            package.file_span(TOKENIZER),
            Some((_, 1..=MAX_TOKENIZER_BYTES))
        ) {
            return Err("模型包缺少分词器或分词器超过内存预算".into());
        }
        let mut tokenizer = Tokenizer::from_bytes(package.read(TOKENIZER)?)
            .map_err(|e| format!("解析分词器失败：{e}"))?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        Ok(Self {
            tokenizer,
            storage,
            embedding_offset: base + embedding.offset as u64,
            vocabulary: cfg.vocab_size,
            width: cfg.hidden_size,
            parameters,
            input,
            attention,
            rope,
        })
    }

    /// Count parameters in the attention sublayer and addressable embedding
    /// table separately. The latter count is independent of resident memory.
    pub fn parameters(&self) -> (usize, usize) {
        (self.parameters, self.vocabulary * self.width)
    }

    /// Encode a compact sequence in source order with bidirectional attention.
    /// The two halves preserve lexical and contextual similarity independently.
    pub fn encode(&self, text: &str, device: &Device) -> Result<Vec<f32>, String> {
        if text.trim().is_empty() || text.len() > 64 * 1024 {
            return Err("编码片段为空或超过 64 KiB".into());
        }
        let encoded = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?;
        let ids = sample(encoded.get_ids(), self.rope.positions());
        if ids.is_empty() {
            return Err("编码片段没有可用词元".into());
        }
        let mut x = vec![0.0; ids.len() * self.width];
        for (id, row) in ids.into_iter().zip(x.chunks_exact_mut(self.width)) {
            QuantEncoding::Q4.read_row_f32(
                self.storage.as_ref(),
                self.embedding_offset,
                self.vocabulary,
                self.width,
                id as usize,
                row,
            )?;
            if row.iter().any(|v| !v.is_finite()) {
                return Err("词嵌入存在非有限参数".into());
            }
        }
        let normalized = self.input.run(device.array(x.clone())?)?;
        let update = self
            .attention
            .run(&normalized, &Mask::Full, Some(&self.rope))?
            .into_vec()?;
        pool(&x, &update, self.width)
    }
}

// Keep both endpoints on long passages. RoPE positions refer to the compact
// token sequence; short passages retain every position unchanged.
fn sample(ids: &[u32], limit: usize) -> Vec<u32> {
    if ids.len() <= limit || limit < 2 {
        return ids[..limit.min(ids.len())].to_vec();
    }
    (0..limit)
        .map(|i| ids[i * (ids.len() - 1) / (limit - 1)])
        .collect()
}

fn pool(input: &[f32], update: &[f32], width: usize) -> Result<Vec<f32>, String> {
    if width == 0 || input.len() != update.len() || !input.len().is_multiple_of(width) {
        return Err("注意力残差形状错误".into());
    }
    let mut out = vec![0.0; width * 2];
    let (lexical, contextual) = out.split_at_mut(width);
    for (row, delta) in input.chunks_exact(width).zip(update.chunks_exact(width)) {
        for i in 0..width {
            lexical[i] += row[i];
            contextual[i] += row[i] + delta[i];
        }
    }
    // Mean pooling followed by L2 normalization cancels the token count.
    // Give each branch half the energy even if the residual scale is large.
    for branch in [lexical, contextual] {
        let energy = branch.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        if !energy.is_finite() || energy == 0.0 {
            return Err("编码向量为空或含非有限值".into());
        }
        let scale = (2.0 * energy).sqrt();
        for v in branch {
            *v = (f64::from(*v) / scale) as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_end_is_shareable_and_sampling_is_distributed() {
        fn shared<T: Send + Sync>() {}
        shared::<Semantic>();
        assert_eq!(sample(&[1, 2], TOKENS), [1, 2]);
        assert_eq!(sample(&[1, 2, 3, 4, 5, 6, 7], 3), [1, 4, 7]);
        assert_eq!(sample(&[7, 8], 1), [7]);
    }

    #[test]
    fn pooling_preserves_lexical_signal_and_rejects_invalid_residuals() {
        let input = [1., 0., 1., 0.];
        let out = pool(&input, &[-1., 100., -1., 100.], 2).unwrap();
        assert_eq!(out[0], out[3]);
        assert_eq!(out[1..3], [0., 0.]);
        assert!((out.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-6);
        assert!(pool(&input, &[0., f32::NAN, 0., 0.], 2).is_err());
        assert!(pool(&input, &[-1., 0., -1., 0.], 2).is_err());
    }
}
