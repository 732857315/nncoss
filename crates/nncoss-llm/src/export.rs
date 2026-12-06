//! 只读访问已加载模型的权重，供 GPU、训练等其他后端使用；[`write_f32_model`] 写出 f32 模型。
//!
//! 后端拿到的数值与 CPU 推理使用的完全相同：INT8 矩阵按文件中的行主序布局还原（CPU 内部把它
//! 改排成 8 行一组的面板），bf16 与 f32 直接借用。RoPE 表与 CPU 用同一函数计算。
//! 这是原型阶段的接口，随推理实现一起变化。

use crate::cache::KvPrecision;
use crate::math::Bf16;
use crate::model::{Config, LayerWeights, Model};
pub use crate::model::{F32Layer, ModelWriter, WritePrecision, write_f32_model, write_model};
use crate::ops::{rope_frequencies, rope_table as cpu_rope_table};
use crate::q4::{Q4Matrix, Weight};
use crate::q8::Q8Matrix;

/// 一个矩阵：rows × columns，行主序。
#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    pub rows: usize,
    pub columns: usize,
    pub data: Tensor<'a>,
    weight: &'a Weight,
}

impl TensorView<'_> {
    /// 还原成 f32（行主序）：f32 照抄，bf16 精确扩展，INT8 与 Q4 按块还原，与 CPU 推理用的值相同。
    pub fn to_f32(&self) -> Vec<f32> {
        let mut output = vec![0.0; self.rows * self.columns];
        if self.columns > 0 {
            for (row, values) in output.chunks_exact_mut(self.columns).enumerate() {
                self.weight.row_into(row, values);
            }
        }
        output
    }
}

#[derive(Clone, Copy)]
pub enum Tensor<'a> {
    F32(&'a [f32]),
    /// bf16 的位模式。
    Bf16(&'a [u16]),
    Int8(Int8Tensor<'a>),
    Q4(Q4Tensor<'a>),
}

/// INT8 分块矩阵（见 `q8` 模块）。
#[derive(Clone, Copy)]
pub struct Int8Tensor<'a> {
    matrix: &'a Q8Matrix,
}

impl Int8Tensor<'_> {
    /// 块长（32 或 64）。
    pub fn block(&self) -> usize {
        self.matrix.block()
    }

    /// 每行的块数。
    pub fn blocks(&self) -> usize {
        self.matrix.columns.div_ceil(self.block())
    }

    /// 行主序的码（每行补齐到 blocks × block 个，补齐部分为零）与 rows × blocks 个还原系数。
    pub fn row_major(&self) -> (Vec<i8>, Vec<f32>) {
        self.matrix.row_major()
    }
}

/// Q4 矩阵（见 `q4` 模块）：每行一个 f32 系数；每 32 列一组，每组一个 int8 组码与 16 字节的半字节。
/// 第 c 列（组内第 c % 32 个）在组内第 (c % 32) / 2 个字节，偶数列为低 4 位、奇数列为高 4 位；
/// 还原值为 `(行系数 × 组码) × (半字节 − 8)`。补齐的列半字节为 8（还原为零）。
#[derive(Clone, Copy)]
pub struct Q4Tensor<'a> {
    matrix: &'a Q4Matrix,
}

impl Q4Tensor<'_> {
    /// 每组的列数。
    pub const GROUP: usize = crate::q4::GROUP_SIZE;

    /// 每行的组数。
    pub fn groups(&self) -> usize {
        crate::q4::groups(self.matrix.columns)
    }

    /// 第 row 行的系数。
    pub fn row_scale(&self, row: usize) -> f32 {
        self.matrix.row_scale(row)
    }

    /// 第 row 行各组的组码（int8 的位模式）。
    pub fn row_codes(&self, row: usize) -> &[u8] {
        self.matrix.row_codes(row)
    }

    /// 第 row 行的半字节，每组 16 字节。
    pub fn row_nibbles(&self, row: usize) -> &[u8] {
        self.matrix.row_nibbles(row)
    }
}

fn view(weight: &Weight, rows: usize, columns: usize) -> TensorView<'_> {
    let data = match weight {
        Weight::F32(values) => Tensor::F32(values),
        Weight::BF16(values) => Tensor::Bf16(bf16_bits(values)),
        Weight::Q8(matrix) => Tensor::Int8(Int8Tensor { matrix }),
        Weight::Q4(matrix) => Tensor::Q4(Q4Tensor { matrix }),
    };
    TensorView {
        rows,
        columns,
        data,
        weight,
    }
}

fn bf16_bits(values: &[Bf16]) -> &[u16] {
    // Bf16 是 #[repr(transparent)] 的 u16。
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

/// 一个解码层的全部权重。
pub struct LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub q: TensorView<'a>,
    pub k: TensorView<'a>,
    pub v: TensorView<'a>,
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub o: TensorView<'a>,
    pub ffn_norm: &'a [f32],
    pub gate: TensorView<'a>,
    pub up: TensorView<'a>,
    pub down: TensorView<'a>,
    /// 注意力子层的输出投影全为零：CPU 跳过整个子层，也不写这一层的 KV Cache。
    pub attention_skipped: bool,
    /// MLP 子层的输出投影全为零：CPU 跳过整个子层。
    pub mlp_skipped: bool,
}

impl Model {
    /// 词嵌入：vocab × hidden。
    pub fn embedding(&self) -> TensorView<'_> {
        view(
            &self.token_embedding,
            self.config.vocab_size,
            self.config.hidden_size,
        )
    }

    /// 输出层：vocab × hidden；共享嵌入时与 [`Model::embedding`] 相同。
    pub fn lm_head(&self) -> TensorView<'_> {
        view(self.head(), self.config.vocab_size, self.config.hidden_size)
    }

    pub fn final_norm(&self) -> &[f32] {
        &self.final_norm
    }

    pub fn layer(&self, index: usize) -> LayerView<'_> {
        let config = &self.config;
        let (hidden, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
        let inner = config.intermediate_size;
        let layer: &LayerWeights = &self.layers[index];
        LayerView {
            attn_norm: &layer.attn_norm,
            q: view(&layer.q_proj, q_dim, hidden),
            k: view(&layer.k_proj, kv_dim, hidden),
            v: view(&layer.v_proj, kv_dim, hidden),
            q_bias: layer.q_bias.as_deref(),
            k_bias: layer.k_bias.as_deref(),
            v_bias: layer.v_bias.as_deref(),
            q_norm: layer.q_norm.as_deref(),
            k_norm: layer.k_norm.as_deref(),
            o: view(&layer.o_proj, hidden, q_dim),
            ffn_norm: &layer.ffn_norm,
            gate: view(&layer.gate_proj, inner, hidden),
            up: view(&layer.up_proj, inner, hidden),
            down: view(&layer.down_proj, hidden, inner),
            attention_skipped: layer.attn_skipped,
            mlp_skipped: layer.mlp_skipped,
        }
    }
}

/// 第 `position` 个位置的 RoPE 表：head_dim / 2 个 (sin, cos)，与 CPU 推理逐位相同。
pub fn rope_table(config: &Config, position: usize) -> Vec<(f32, f32)> {
    let frequencies = rope_frequencies(config.head_dim, config.rope_theta);
    let mut table = Vec::with_capacity(frequencies.len());
    cpu_rope_table(&frequencies, position, &mut table);
    table
}

/// `Session::new` 选用的 KV Cache 精度：量化模型用 f16，f32 模型用 f32。
pub fn default_kv_precision(config: &Config) -> KvPrecision {
    if config.quantized || config.int8 {
        KvPrecision::F16
    } else {
        KvPrecision::F32
    }
}

/// CPU 注意力在一段里处理的位置数（不同段之间用在线 softmax 合并）。
pub const ATTENTION_CHUNK: usize = crate::ops::ATTENTION_CHUNK;

/// CPU 推理用的 exp（多项式逼近，注意力与 SiLU 都用它），供其他后端核对。
pub fn exp(value: f32) -> f32 {
    crate::ops::exp(value)
}

/// RoPE 表用的 f64 数学函数：只用 IEEE 754 的基本运算，原生与 WASM 上的结果逐位相同
/// （标准库的 exp、sin 等在不同平台上的实现不同）。
pub use crate::math::{exp as exp64, ln as ln64, pow as pow64, sin_cos as sin_cos64};
