//! 测试用的合成模型（feature `synthetic`）：按真实文件格式写出随机 f32 权重，再按需在内存中
//! 量化成 INT8（嵌入可改为 bf16 或 INT8）或 Q4。供其他 crate（如 nncoss-gpu）与 CPU 推理对拍，
//! 不需要下载模型。

use crate::math::Bf16;
use crate::model::MODEL_MAGIC;
use crate::q4::{Q4Matrix, Weight, test_support::encode as encode_q4};
use crate::q8::{Q8Matrix, test_support::encode};
use crate::{Model, RopeMode};

#[derive(Debug, Clone, Copy)]
pub struct SyntheticSpec {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_context: usize,
    pub tied: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub rope_mode: RopeMode,
    pub rope_theta: f32,
    pub seed: u64,
}

/// 投影矩阵与嵌入的存储方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticWeights {
    F32,
    /// 投影矩阵为 INT8（块长 32 或 64），嵌入与 LM Head 按 `embeddings` 存放。
    Int8 {
        block: usize,
        embeddings: SyntheticEmbeddings,
    },
    /// 全部矩阵（投影、嵌入与 LM Head）为 Q4，与 Q4 模型文件相同。
    Q4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticEmbeddings {
    F32,
    Bf16,
    Int8,
}

impl SyntheticSpec {
    /// 写出 f32 模型文件。权重为 ±1/√列数 量级的伪随机数，范数权重在 1 附近。
    pub fn bytes(&self) -> Vec<u8> {
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        let flags =
            u32::from(self.tied) | (u32::from(self.qkv_bias) << 1) | (u32::from(self.qk_norm) << 2);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MODEL_MAGIC);
        push(&mut bytes, 1);
        push(&mut bytes, 1);
        for value in [
            self.vocab,
            self.hidden,
            self.intermediate,
            self.layers,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.max_context,
        ] {
            push(&mut bytes, value as u32);
        }
        push(&mut bytes, flags);
        push(&mut bytes, self.rope_mode as u32);
        bytes.extend_from_slice(&1e-6_f32.to_le_bytes());
        bytes.extend_from_slice(&self.rope_theta.to_le_bytes());
        let mut state = self.seed | 1;
        let mut matrix = |bytes: &mut Vec<u8>, rows: usize, columns: usize| {
            let scale = 1.7 / (columns as f32).sqrt();
            for _ in 0..rows * columns {
                bytes.extend_from_slice(&(uniform(&mut state) * scale).to_le_bytes());
            }
        };
        let mut norm_state = self.seed.rotate_left(17) | 1;
        let mut norm = |bytes: &mut Vec<u8>, length: usize| {
            for _ in 0..length {
                let value = 1.0 + 0.3 * uniform(&mut norm_state);
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
        matrix(&mut bytes, self.vocab, self.hidden);
        for _ in 0..self.layers {
            norm(&mut bytes, self.hidden);
            matrix(&mut bytes, q_dim, self.hidden);
            matrix(&mut bytes, kv_dim, self.hidden);
            matrix(&mut bytes, kv_dim, self.hidden);
            if self.qkv_bias {
                matrix(&mut bytes, 1, q_dim);
                matrix(&mut bytes, 1, kv_dim);
                matrix(&mut bytes, 1, kv_dim);
            }
            if self.qk_norm {
                norm(&mut bytes, self.head_dim);
                norm(&mut bytes, self.head_dim);
            }
            matrix(&mut bytes, self.hidden, q_dim);
            norm(&mut bytes, self.hidden);
            matrix(&mut bytes, self.intermediate, self.hidden);
            matrix(&mut bytes, self.intermediate, self.hidden);
            matrix(&mut bytes, self.hidden, self.intermediate);
        }
        norm(&mut bytes, self.hidden);
        if !self.tied {
            matrix(&mut bytes, self.vocab, self.hidden);
        }
        bytes
    }

    pub fn model(&self, weights: SyntheticWeights) -> Model {
        let mut model = Model::from_bytes(&self.bytes()).expect("合成模型的格式有效");
        let (block, embeddings) = match weights {
            SyntheticWeights::F32 => return model,
            SyntheticWeights::Q4 => {
                to_q4(&mut model);
                return model;
            }
            SyntheticWeights::Int8 { block, embeddings } => (block, embeddings),
        };
        let config = model.config.clone();
        let (hidden, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
        let inner = config.intermediate_size;
        model.config.int8 = true;
        model.config.int8_block = block;
        for layer in &mut model.layers {
            quantize(&mut layer.q_proj, q_dim, hidden, block);
            quantize(&mut layer.k_proj, kv_dim, hidden, block);
            quantize(&mut layer.v_proj, kv_dim, hidden, block);
            quantize(&mut layer.o_proj, hidden, q_dim, block);
            quantize(&mut layer.gate_proj, inner, hidden, block);
            quantize(&mut layer.up_proj, inner, hidden, block);
            quantize(&mut layer.down_proj, hidden, inner, block);
            layer.refresh_skips();
        }
        let mut heads = vec![&mut model.token_embedding];
        if let Some(head) = &mut model.lm_head {
            heads.push(head);
        }
        for weight in heads {
            match embeddings {
                SyntheticEmbeddings::F32 => {}
                SyntheticEmbeddings::Bf16 => {
                    let values = std::mem::take(weight).into_f32();
                    *weight = Weight::BF16(values.into_iter().map(Bf16::from_f32).collect());
                }
                SyntheticEmbeddings::Int8 => quantize(weight, config.vocab_size, hidden, block),
            }
        }
        model.config.bf16_embeddings = embeddings == SyntheticEmbeddings::Bf16;
        model.config.int8_embeddings = embeddings == SyntheticEmbeddings::Int8;
        model
    }
}

fn to_q4(model: &mut Model) {
    let config = model.config.clone();
    let (hidden, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
    let inner = config.intermediate_size;
    model.config.quantized = true;
    for layer in &mut model.layers {
        quantize_q4(&mut layer.q_proj, q_dim, hidden);
        quantize_q4(&mut layer.k_proj, kv_dim, hidden);
        quantize_q4(&mut layer.v_proj, kv_dim, hidden);
        quantize_q4(&mut layer.o_proj, hidden, q_dim);
        quantize_q4(&mut layer.gate_proj, inner, hidden);
        quantize_q4(&mut layer.up_proj, inner, hidden);
        quantize_q4(&mut layer.down_proj, hidden, inner);
        layer.refresh_skips();
    }
    quantize_q4(&mut model.token_embedding, config.vocab_size, hidden);
    if let Some(head) = &mut model.lm_head {
        quantize_q4(head, config.vocab_size, hidden);
    }
}

fn quantize_q4(weight: &mut Weight, rows: usize, columns: usize) {
    let values = std::mem::take(weight).into_f32();
    let bytes = encode_q4(&values, rows, columns);
    *weight = Weight::Q4(Q4Matrix::new(rows, columns, bytes).expect("合成 Q4 矩阵有效"));
}

fn quantize(weight: &mut Weight, rows: usize, columns: usize, block: usize) {
    let values = std::mem::take(weight).into_f32();
    let bytes = encode(&values, rows, columns, block);
    *weight = Weight::Q8(Q8Matrix::new(rows, columns, block, bytes).expect("合成 INT8 矩阵有效"));
}

/// [-1, 1) 上的伪随机数（xorshift64）。
fn uniform(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

fn push(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}
