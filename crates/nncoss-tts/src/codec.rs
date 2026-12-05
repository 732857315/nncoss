//! 声码器（Qwen3-TTS-Tokenizer-12Hz 的解码器）：16 个码本的码 → 24 kHz 波形。
//!
//! 结构与官方实现相同：残差向量量化还原（1 个语义码本 + 15 个声学码本）→ 因果卷积 →
//! 8 层滑动窗口（72 帧）Transformer → 2 级 ConvNeXt 上采样（×4）→ 卷积与 4 级 SnakeBeta
//! 反卷积上采样（×480），每帧 1920 个采样点。
//!
//! 激活按时间主序存放（`[T][C]`，每个时间步一行）：卷积按时间切块做 im2col 后交给
//! `nncoss_train::gemm` 的 f32 矩阵乘，各块互不重叠，分给 rayon 的线程。

use std::path::Path;

use nncoss_train::gemm::{Matrix, gemm, gemm_serial};
use rayon::prelude::*;

use crate::config::CodecConfig;
use crate::safetensors::SafeTensors;

/// 一次 im2col 的目标大小（f32 个数）：约 1 MB，留在 L2／L3 中。
const TILE_VALUES: usize = 1 << 18;
const MIN_TILE_ROWS: usize = 16;
const MAX_TILE_ROWS: usize = 512;
/// 转置卷积每块的中间结果大小（f32 个数，约 16 MB）。
const TRANSPOSED_TILE_VALUES: usize = 1 << 22;
/// 官方 `chunked_decode` 的分块：每块 300 帧，带 25 帧左侧上下文。
pub const CHUNK_FRAMES: usize = 300;
pub const CONTEXT_FRAMES: usize = 25;
const LAYER_NORM_EPS: f32 = 1e-6;
const SNAKE_EPS: f32 = 1e-9;
const CODEBOOK_EPS: f32 = 1e-5;
const DEPTHWISE_KERNEL: usize = 7;

fn tile_rows(width: usize) -> usize {
    (TILE_VALUES / width.max(1)).clamp(MIN_TILE_ROWS, MAX_TILE_ROWS)
}

/// 线性层：out (rows×outputs) = x (rows×inputs) · Wᵀ + b，W 为 PyTorch 的 [outputs][inputs]。
struct Linear {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    fn load(
        file: &SafeTensors,
        name: &str,
        outputs: usize,
        inputs: usize,
        bias: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            weight: file.tensor(&format!("{name}.weight"), &[outputs, inputs])?,
            bias: bias
                .then(|| file.tensor(&format!("{name}.bias"), &[outputs]))
                .transpose()?,
            inputs,
            outputs,
        })
    }

    /// 1×1 卷积（权重 [outputs][inputs][1]）当作线性层。
    fn pointwise(
        file: &SafeTensors,
        name: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            weight: file.tensor(name, &[outputs, inputs, 1])?,
            bias: None,
            inputs,
            outputs,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut out = vec![0.0; rows * self.outputs];
        if let Some(bias) = &self.bias {
            for row in out.chunks_exact_mut(self.outputs) {
                row.copy_from_slice(bias);
            }
        }
        gemm(
            rows,
            self.outputs,
            self.inputs,
            Matrix::rows(x, self.inputs),
            Matrix::transposed(&self.weight, self.inputs),
            &mut out,
            self.outputs,
            self.bias.is_some(),
        );
        out
    }
}

/// 因果一维卷积：左侧补 (kernel − 1)·dilation 个零，输出与输入等长。
struct Conv {
    /// [outputs][kernel][inputs]：im2col 一行依次是 kernel 个时间步的输入。
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    dilation: usize,
}

impl Conv {
    fn load(
        file: &SafeTensors,
        name: &str,
        inputs: usize,
        outputs: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        let raw = file.tensor(&format!("{name}.weight"), &[outputs, inputs, kernel])?;
        let mut weight = vec![0.0; raw.len()];
        for output in 0..outputs {
            for input in 0..inputs {
                for tap in 0..kernel {
                    weight[(output * kernel + tap) * inputs + input] =
                        raw[(output * inputs + input) * kernel + tap];
                }
            }
        }
        Ok(Self {
            weight,
            bias: file.tensor(&format!("{name}.bias"), &[outputs])?,
            inputs,
            outputs,
            kernel,
            dilation,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (inputs, outputs, kernel, dilation) =
            (self.inputs, self.outputs, self.kernel, self.dilation);
        let frames = x.len() / inputs;
        let width = kernel * inputs;
        let pad = (kernel - 1) * dilation;
        let mut out = vec![0.0; frames * outputs];
        if outputs == 1 {
            // 输出只有一个通道（最后一层）时矩阵乘不划算，直接逐点计算。
            out.par_iter_mut().enumerate().for_each(|(time, value)| {
                let mut sum = self.bias[0];
                for tap in 0..kernel {
                    let Some(source) = (time + tap * dilation).checked_sub(pad) else {
                        continue;
                    };
                    let weights = &self.weight[tap * inputs..(tap + 1) * inputs];
                    let row = &x[source * inputs..(source + 1) * inputs];
                    sum += weights.iter().zip(row).map(|(w, v)| w * v).sum::<f32>();
                }
                *value = sum;
            });
            return out;
        }
        let rows = tile_rows(width);
        out.par_chunks_mut(rows * outputs)
            .enumerate()
            .for_each(|(tile, out)| {
                let first = tile * rows;
                let count = out.len() / outputs;
                for row in out.chunks_exact_mut(outputs) {
                    row.copy_from_slice(&self.bias);
                }
                if kernel == 1 {
                    gemm_serial(
                        count,
                        outputs,
                        inputs,
                        Matrix::rows(&x[first * inputs..], inputs),
                        Matrix::transposed(&self.weight, inputs),
                        out,
                        outputs,
                        true,
                    );
                    return;
                }
                let mut columns = vec![0.0; count * width];
                for (row, target) in columns.chunks_exact_mut(width).enumerate() {
                    for tap in 0..kernel {
                        if let Some(source) = (first + row + tap * dilation).checked_sub(pad) {
                            target[tap * inputs..(tap + 1) * inputs]
                                .copy_from_slice(&x[source * inputs..(source + 1) * inputs]);
                        }
                    }
                }
                gemm_serial(
                    count,
                    outputs,
                    width,
                    Matrix::rows(&columns, width),
                    Matrix::transposed(&self.weight, width),
                    out,
                    outputs,
                    true,
                );
            });
        out
    }
}

/// 因果转置卷积：步长 `stride`，核长 `kernel`（不超过 2·stride），去掉右侧多出的
/// kernel − stride 个输出，输出长度为输入的 stride 倍。
struct TransConv {
    /// [inputs][kernel][outputs]（PyTorch 的 [inputs][outputs][kernel] 重排）。
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: usize,
}

impl TransConv {
    fn load(
        file: &SafeTensors,
        name: &str,
        inputs: usize,
        outputs: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Self, String> {
        if kernel < stride || kernel > 2 * stride {
            return Err(format!("{name}：转置卷积的核长必须在步长的 1～2 倍之间"));
        }
        let raw = file.tensor(&format!("{name}.weight"), &[inputs, outputs, kernel])?;
        let mut weight = vec![0.0; raw.len()];
        for input in 0..inputs {
            for output in 0..outputs {
                for tap in 0..kernel {
                    weight[(input * kernel + tap) * outputs + output] =
                        raw[(input * outputs + output) * kernel + tap];
                }
            }
        }
        Ok(Self {
            weight,
            bias: file.tensor(&format!("{name}.bias"), &[outputs])?,
            inputs,
            outputs,
            kernel,
            stride,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        // 权重矩阵（inputs × width）可能很大（第一级约 75 MB）：按帧切成较大的块依次计算，
        // 每块用并行的矩阵乘，避免许多小块各自重新打包整个权重。
        let rows = TRANSPOSED_TILE_VALUES / (self.kernel * self.outputs);
        self.forward_in_tiles(x, rows.max(MAX_TILE_ROWS))
    }

    fn forward_in_tiles(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (inputs, outputs, kernel, stride) =
            (self.inputs, self.outputs, self.kernel, self.stride);
        let frames = x.len() / inputs;
        let width = kernel * outputs;
        let mut out = vec![0.0; frames * stride * outputs];
        let mut products = Vec::new();
        for first in (0..frames).step_by(rows) {
            let count = rows.min(frames - first);
            // 这一块的输出还用到前一帧的贡献（核长超过步长时），多算一帧。
            let start = first.saturating_sub(1);
            let span = first + count - start;
            products.clear();
            products.resize(span * width, 0.0);
            gemm(
                span,
                width,
                inputs,
                Matrix::rows(&x[start * inputs..], inputs),
                Matrix::rows(&self.weight, width),
                &mut products,
                width,
                false,
            );
            let products = &products;
            out[first * stride * outputs..(first + count) * stride * outputs]
                .par_chunks_mut(stride * outputs)
                .enumerate()
                .for_each(|(frame, out)| {
                    let time = first + frame;
                    for phase in 0..stride {
                        let target = &mut out[phase * outputs..(phase + 1) * outputs];
                        target.copy_from_slice(&self.bias);
                        let mut back = 0;
                        while phase + back * stride < kernel && time >= start + back {
                            let row = time - back - start;
                            let tap = phase + back * stride;
                            let source = &products[row * width + tap * outputs..][..outputs];
                            for (target, value) in target.iter_mut().zip(source) {
                                *target += value;
                            }
                            back += 1;
                        }
                    }
                });
        }
        out
    }
}

/// SnakeBeta：x + sin²(x·α) / β（α、β 以对数存储，逐通道）。
struct Snake {
    alpha: Vec<f32>,
    inverse_beta: Vec<f32>,
}

impl Snake {
    fn load(file: &SafeTensors, name: &str, channels: usize) -> Result<Self, String> {
        let alpha = file.tensor(&format!("{name}.alpha"), &[channels])?;
        let beta = file.tensor(&format!("{name}.beta"), &[channels])?;
        Ok(Self {
            alpha: alpha.iter().map(|value| value.exp()).collect(),
            inverse_beta: beta
                .iter()
                .map(|value| 1.0 / (value.exp() + SNAKE_EPS))
                .collect(),
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let channels = self.alpha.len();
        let mut out = vec![0.0; x.len()];
        let rows = tile_rows(channels);
        out.par_chunks_mut(rows * channels)
            .zip(x.par_chunks(rows * channels))
            .for_each(|(out, x)| {
                for (out, x) in out.chunks_exact_mut(channels).zip(x.chunks_exact(channels)) {
                    for (((out, x), alpha), inverse_beta) in out
                        .iter_mut()
                        .zip(x)
                        .zip(&self.alpha)
                        .zip(&self.inverse_beta)
                    {
                        *out = x + inverse_beta * sin_squared(x * alpha);
                    }
                }
            });
        out
    }
}

/// sin²(x)：按 π 的整数倍归约到 [−π/2, π/2]（sin² 的周期是 π，不必管符号），再用到 x¹³ 的
/// 泰勒多项式，截断误差小于 1e−9。全是乘加，没有分支与库函数调用，循环可以自动向量化。
#[inline(always)]
fn sin_squared(x: f32) -> f32 {
    // 1.5·2²³：加上再减去，按当前舍入模式（最近偶数）取整，|x/π| < 2²² 时有效。
    const ROUND: f32 = 12_582_912.0;
    const INVERSE_PI: f32 = std::f32::consts::FRAC_1_PI;
    // π 拆成三段（Cody–Waite），减去 k·π 时几乎不损失精度。
    const PI_A: f32 = 3.140_625;
    const PI_B: f32 = 9.670_257_6e-4;
    const PI_C: f32 = 6.278_329_5e-7;
    let k = (x * INVERSE_PI + ROUND) - ROUND;
    let r = ((x - k * PI_A) - k * PI_B) - k * PI_C;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0 + r2 * (1.0 / 6_227_020_800.0)))))));
    s * s
}

/// 高斯误差函数（Abramowitz–Stegun 7.1.26，绝对误差小于 1.5e−7），供精确 GELU 使用。
fn erf(x: f32) -> f32 {
    let value = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.327_591_1 * value);
    let polynomial = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let result = (1.0 - polynomial * (-value * value).exp()) as f32;
    if x < 0.0 { -result } else { result }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// ConvNeXt 块：深度可分离因果卷积（核长 7）→ LayerNorm → 线性 ×4 → GELU → 线性 → γ 缩放 → 残差。
struct ConvNeXt {
    /// [7][channels]。
    depthwise: Vec<f32>,
    depthwise_bias: Vec<f32>,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    expand: Linear,
    project: Linear,
    gamma: Vec<f32>,
}

impl ConvNeXt {
    fn load(file: &SafeTensors, name: &str, channels: usize) -> Result<Self, String> {
        let raw = file.tensor(
            &format!("{name}.dwconv.conv.weight"),
            &[channels, 1, DEPTHWISE_KERNEL],
        )?;
        let mut depthwise = vec![0.0; raw.len()];
        for channel in 0..channels {
            for tap in 0..DEPTHWISE_KERNEL {
                depthwise[tap * channels + channel] = raw[channel * DEPTHWISE_KERNEL + tap];
            }
        }
        Ok(Self {
            depthwise,
            depthwise_bias: file.tensor(&format!("{name}.dwconv.conv.bias"), &[channels])?,
            norm_weight: file.tensor(&format!("{name}.norm.weight"), &[channels])?,
            norm_bias: file.tensor(&format!("{name}.norm.bias"), &[channels])?,
            expand: Linear::load(
                file,
                &format!("{name}.pwconv1"),
                4 * channels,
                channels,
                true,
            )?,
            project: Linear::load(
                file,
                &format!("{name}.pwconv2"),
                channels,
                4 * channels,
                true,
            )?,
            gamma: file.tensor(&format!("{name}.gamma"), &[channels])?,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let channels = self.gamma.len();
        let mut hidden = vec![0.0; x.len()];
        hidden
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(time, row)| {
                row.copy_from_slice(&self.depthwise_bias);
                for tap in 0..DEPTHWISE_KERNEL {
                    let Some(source) = (time + tap).checked_sub(DEPTHWISE_KERNEL - 1) else {
                        continue;
                    };
                    let weights = &self.depthwise[tap * channels..(tap + 1) * channels];
                    let input = &x[source * channels..(source + 1) * channels];
                    for ((value, weight), input) in row.iter_mut().zip(weights).zip(input) {
                        *value += weight * input;
                    }
                }
                let mean = row.iter().sum::<f32>() / channels as f32;
                let variance = row
                    .iter()
                    .map(|value| (value - mean) * (value - mean))
                    .sum::<f32>()
                    / channels as f32;
                let scale = 1.0 / (variance + LAYER_NORM_EPS).sqrt();
                for ((value, weight), bias) in
                    row.iter_mut().zip(&self.norm_weight).zip(&self.norm_bias)
                {
                    *value = (*value - mean) * scale * weight + bias;
                }
            });
        let mut expanded = self.expand.forward(&hidden);
        expanded
            .par_iter_mut()
            .for_each(|value| *value = gelu(*value));
        let mut out = self.project.forward(&expanded);
        out.par_chunks_mut(channels)
            .zip(x.par_chunks(channels))
            .for_each(|(out, x)| {
                for ((value, gamma), input) in out.iter_mut().zip(&self.gamma).zip(x) {
                    *value = input + gamma * *value;
                }
            });
        out
    }
}

fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let width = weight.len();
    x.par_chunks_mut(width).for_each(|row| {
        let mean = row.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (value, weight) in row.iter_mut().zip(weight) {
            *value = weight * (*value * scale);
        }
    });
}

struct TransformerLayer {
    attention_norm: Vec<f32>,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    attention_scale: Vec<f32>,
    mlp_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
    mlp_scale: Vec<f32>,
}

impl TransformerLayer {
    fn load(file: &SafeTensors, name: &str, config: &CodecConfig) -> Result<Self, String> {
        let (hidden, inner) = (config.hidden, config.intermediate);
        let width = config.heads * config.head_dim;
        Ok(Self {
            attention_norm: file.tensor(&format!("{name}.input_layernorm.weight"), &[hidden])?,
            query: Linear::load(
                file,
                &format!("{name}.self_attn.q_proj"),
                width,
                hidden,
                false,
            )?,
            key: Linear::load(
                file,
                &format!("{name}.self_attn.k_proj"),
                width,
                hidden,
                false,
            )?,
            value: Linear::load(
                file,
                &format!("{name}.self_attn.v_proj"),
                width,
                hidden,
                false,
            )?,
            output: Linear::load(
                file,
                &format!("{name}.self_attn.o_proj"),
                hidden,
                width,
                false,
            )?,
            attention_scale: file
                .tensor(&format!("{name}.self_attn_layer_scale.scale"), &[hidden])?,
            mlp_norm: file.tensor(
                &format!("{name}.post_attention_layernorm.weight"),
                &[hidden],
            )?,
            gate: Linear::load(file, &format!("{name}.mlp.gate_proj"), inner, hidden, false)?,
            up: Linear::load(file, &format!("{name}.mlp.up_proj"), inner, hidden, false)?,
            down: Linear::load(file, &format!("{name}.mlp.down_proj"), hidden, inner, false)?,
            mlp_scale: file.tensor(&format!("{name}.mlp_layer_scale.scale"), &[hidden])?,
        })
    }
}

/// 位置 `position` 的 RoPE 表：每个频率一对 (cos, sin)，与 HF 的默认 RoPE 相同（f32 计算）。
fn rope_rows(frames: usize, head_dim: usize, theta: f32) -> Vec<(f32, f32)> {
    let half = head_dim / 2;
    let frequencies: Vec<f32> = (0..half)
        .map(|index| 1.0 / theta.powf((2 * index) as f32 / head_dim as f32))
        .collect();
    let mut table = Vec::with_capacity(frames * half);
    for position in 0..frames {
        for frequency in &frequencies {
            let angle = position as f32 * frequency;
            table.push((angle.cos(), angle.sin()));
        }
    }
    table
}

/// 前一半与后一半配对旋转（HF 的 rotate_half）。
fn apply_rope(row: &mut [f32], head_dim: usize, table: &[(f32, f32)]) {
    let half = head_dim / 2;
    for head in row.chunks_exact_mut(head_dim) {
        let (first, second) = head.split_at_mut(half);
        for ((a, b), (cos, sin)) in first.iter_mut().zip(second.iter_mut()).zip(table) {
            let (x, y) = (*a, *b);
            *a = x * cos - y * sin;
            *b = y * cos + x * sin;
        }
    }
}

struct Transformer {
    input: Linear,
    layers: Vec<TransformerLayer>,
    norm: Vec<f32>,
    output: Linear,
    heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
    window: usize,
}

impl Transformer {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (heads, head_dim) = (self.heads, self.head_dim);
        let width = heads * head_dim;
        let mut state = self.input.forward(x);
        let hidden = self.norm.len();
        let frames = state.len() / hidden;
        let table = rope_rows(frames, head_dim, self.theta);
        let half = head_dim / 2;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for layer in &self.layers {
            let mut normalized = state.clone();
            rms_norm(&mut normalized, &layer.attention_norm, self.eps);
            let mut query = layer.query.forward(&normalized);
            let mut key = layer.key.forward(&normalized);
            let value = layer.value.forward(&normalized);
            for (frame, (query, key)) in query
                .chunks_exact_mut(width)
                .zip(key.chunks_exact_mut(width))
                .enumerate()
            {
                let rows = &table[frame * half..(frame + 1) * half];
                apply_rope(query, head_dim, rows);
                apply_rope(key, head_dim, rows);
            }
            // 每个 (帧, 头) 独立：只看自己与之前 window − 1 帧（HF 的滑动窗口：kv > q − window）。
            let mut attended = vec![0.0; frames * width];
            attended
                .par_chunks_mut(head_dim)
                .enumerate()
                .for_each(|(index, out)| {
                    let (frame, head) = (index / heads, index % heads);
                    let first = (frame + 1).saturating_sub(self.window);
                    let query = &query[frame * width + head * head_dim..][..head_dim];
                    let scores: Vec<f32> = (first..=frame)
                        .map(|source| {
                            let key = &key[source * width + head * head_dim..][..head_dim];
                            query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale
                        })
                        .collect();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights: Vec<f32> =
                        scores.iter().map(|score| (score - maximum).exp()).collect();
                    let total: f32 = weights.iter().sum();
                    out.fill(0.0);
                    for (source, weight) in (first..=frame).zip(&weights) {
                        let value = &value[source * width + head * head_dim..][..head_dim];
                        let weight = weight / total;
                        for (out, value) in out.iter_mut().zip(value) {
                            *out += weight * value;
                        }
                    }
                });
            let projected = layer.output.forward(&attended);
            add_scaled(&mut state, &projected, &layer.attention_scale);
            let mut normalized = state.clone();
            rms_norm(&mut normalized, &layer.mlp_norm, self.eps);
            let mut gate = layer.gate.forward(&normalized);
            let up = layer.up.forward(&normalized);
            gate.par_iter_mut()
                .zip(up.par_iter())
                .for_each(|(gate, up)| {
                    *gate = *gate / (1.0 + (-*gate).exp()) * up;
                });
            let projected = layer.down.forward(&gate);
            add_scaled(&mut state, &projected, &layer.mlp_scale);
        }
        rms_norm(&mut state, &self.norm, self.eps);
        self.output.forward(&state)
    }
}

fn add_scaled(state: &mut [f32], update: &[f32], scale: &[f32]) {
    let width = scale.len();
    state
        .par_chunks_mut(width)
        .zip(update.par_chunks(width))
        .for_each(|(state, update)| {
            for ((state, update), scale) in state.iter_mut().zip(update).zip(scale) {
                *state += scale * update;
            }
        });
}

struct ResidualUnit {
    first: Snake,
    dilated: Conv,
    second: Snake,
    pointwise: Conv,
}

impl ResidualUnit {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let hidden = self.dilated.forward(&self.first.forward(x));
        let mut out = self.pointwise.forward(&self.second.forward(&hidden));
        out.par_iter_mut()
            .zip(x.par_iter())
            .for_each(|(out, x)| *out += x);
        out
    }
}

struct Block {
    snake: Snake,
    upsample: TransConv,
    units: Vec<ResidualUnit>,
}

pub struct SpeechDecoder {
    config: CodecConfig,
    /// 语义码本：[codebook_size][codebook_dim / 2]。
    semantic: Vec<f32>,
    /// 声学码本：[quantizers − 1][codebook_size][codebook_dim / 2]。
    acoustic: Vec<f32>,
    semantic_projection: Linear,
    acoustic_projection: Linear,
    pre_conv: Conv,
    transformer: Transformer,
    upsample: Vec<(TransConv, ConvNeXt)>,
    first_conv: Conv,
    blocks: Vec<Block>,
    last_snake: Snake,
    last_conv: Conv,
}

fn codebook(file: &SafeTensors, name: &str, size: usize, dim: usize) -> Result<Vec<f32>, String> {
    let sum = file.tensor(&format!("{name}._codebook.embedding_sum"), &[size, dim])?;
    let usage = file.tensor(&format!("{name}._codebook.cluster_usage"), &[size])?;
    let mut table = sum;
    for (row, usage) in table.chunks_exact_mut(dim).zip(&usage) {
        let usage = usage.max(CODEBOOK_EPS);
        for value in row {
            *value /= usage;
        }
    }
    Ok(table)
}

impl SpeechDecoder {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let config = CodecConfig::load(dir)?;
        let file = SafeTensors::open(&dir.join("model.safetensors"))?;
        let file = &file;
        let half = config.codebook_dim / 2;
        let size = config.codebook_size;
        let prefix = "decoder.quantizer";
        let semantic = codebook(file, &format!("{prefix}.rvq_first.vq.layers.0"), size, half)?;
        let mut acoustic = Vec::with_capacity((config.quantizers - 1) * size * half);
        for index in 0..config.quantizers - 1 {
            acoustic.extend(codebook(
                file,
                &format!("{prefix}.rvq_rest.vq.layers.{index}"),
                size,
                half,
            )?);
        }
        let latent = config.latent;
        let layers = (0..config.layers)
            .map(|index| {
                TransformerLayer::load(
                    file,
                    &format!("decoder.pre_transformer.layers.{index}"),
                    &config,
                )
            })
            .collect::<Result<_, _>>()?;
        let transformer = Transformer {
            input: Linear::load(
                file,
                "decoder.pre_transformer.input_proj",
                config.hidden,
                latent,
                true,
            )?,
            layers,
            norm: file.tensor("decoder.pre_transformer.norm.weight", &[config.hidden])?,
            output: Linear::load(
                file,
                "decoder.pre_transformer.output_proj",
                latent,
                config.hidden,
                true,
            )?,
            heads: config.heads,
            head_dim: config.head_dim,
            eps: config.norm_eps,
            theta: config.rope_theta,
            window: config.sliding_window,
        };
        let upsample = config
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(index, factor)| {
                Ok((
                    TransConv::load(
                        file,
                        &format!("decoder.upsample.{index}.0.conv"),
                        latent,
                        latent,
                        *factor,
                        *factor,
                    )?,
                    ConvNeXt::load(file, &format!("decoder.upsample.{index}.1"), latent)?,
                ))
            })
            .collect::<Result<_, String>>()?;
        let mut blocks = Vec::new();
        for (index, rate) in config.upsample_rates.iter().enumerate() {
            let name = format!("decoder.decoder.{}.block", index + 1);
            let inputs = config.decoder_dim >> index;
            let outputs = config.decoder_dim >> (index + 1);
            let units = [1, 3, 9]
                .iter()
                .enumerate()
                .map(|(unit, dilation)| {
                    let name = format!("{name}.{}", unit + 2);
                    Ok(ResidualUnit {
                        first: Snake::load(file, &format!("{name}.act1"), outputs)?,
                        dilated: Conv::load(
                            file,
                            &format!("{name}.conv1.conv"),
                            outputs,
                            outputs,
                            7,
                            *dilation,
                        )?,
                        second: Snake::load(file, &format!("{name}.act2"), outputs)?,
                        pointwise: Conv::load(
                            file,
                            &format!("{name}.conv2.conv"),
                            outputs,
                            outputs,
                            1,
                            1,
                        )?,
                    })
                })
                .collect::<Result<_, String>>()?;
            blocks.push(Block {
                snake: Snake::load(file, &format!("{name}.0"), inputs)?,
                upsample: TransConv::load(
                    file,
                    &format!("{name}.1.conv"),
                    inputs,
                    outputs,
                    2 * rate,
                    *rate,
                )?,
                units,
            });
        }
        let last = config.decoder_dim >> config.upsample_rates.len();
        let tail = config.upsample_rates.len() + 1;
        Ok(Self {
            semantic,
            acoustic,
            semantic_projection: Linear::pointwise(
                file,
                &format!("{prefix}.rvq_first.output_proj.weight"),
                config.codebook_dim,
                half,
            )?,
            acoustic_projection: Linear::pointwise(
                file,
                &format!("{prefix}.rvq_rest.output_proj.weight"),
                config.codebook_dim,
                half,
            )?,
            pre_conv: Conv::load(
                file,
                "decoder.pre_conv.conv",
                config.codebook_dim,
                latent,
                3,
                1,
            )?,
            transformer,
            upsample,
            first_conv: Conv::load(
                file,
                "decoder.decoder.0.conv",
                latent,
                config.decoder_dim,
                7,
                1,
            )?,
            blocks,
            last_snake: Snake::load(file, &format!("decoder.decoder.{tail}"), last)?,
            last_conv: Conv::load(
                file,
                &format!("decoder.decoder.{}.conv", tail + 1),
                last,
                1,
                7,
                1,
            )?,
            config,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// 每帧的采样点数。
    pub fn samples_per_frame(&self) -> usize {
        self.config.upsample
    }

    pub fn quantizers(&self) -> usize {
        self.config.quantizers
    }

    /// 与官方 `chunked_decode` 相同：每块 300 帧、带 25 帧左侧上下文。`codes` 按帧排列，
    /// 每帧 quantizers 个码。返回 frames × samples_per_frame 个采样点，范围 [−1, 1]。
    pub fn decode(&self, codes: &[u32]) -> Result<Vec<f32>, String> {
        self.decode_chunked(codes, CHUNK_FRAMES, CONTEXT_FRAMES)
    }

    /// 分块解码：每块 `chunk` 帧，前面带最多 `context` 帧已解码过的帧作为上下文。
    pub fn decode_chunked(
        &self,
        codes: &[u32],
        chunk: usize,
        context: usize,
    ) -> Result<Vec<f32>, String> {
        let groups = self.config.quantizers;
        if codes.len() % groups != 0 {
            return Err(format!("码的个数必须是 {groups} 的倍数"));
        }
        if chunk == 0 {
            return Err("分块帧数必须为正".into());
        }
        let frames = codes.len() / groups;
        let mut samples = Vec::with_capacity(frames * self.config.upsample);
        let mut start = 0;
        while start < frames {
            let end = (start + chunk).min(frames);
            samples.extend(self.decode_window(codes, start, end, context)?);
            start = end;
        }
        Ok(samples)
    }

    /// 解码第 [start, end) 帧，前面带最多 `context` 帧上下文（官方的条件：start 大于 context
    /// 时才带满 context 帧，否则从第 0 帧开始）。只返回 [start, end) 的采样点。
    pub fn decode_window(
        &self,
        codes: &[u32],
        start: usize,
        end: usize,
        context: usize,
    ) -> Result<Vec<f32>, String> {
        let groups = self.config.quantizers;
        let context = if start > context { context } else { start };
        let window = &codes[(start - context) * groups..end * groups];
        let wave = self.forward(window)?;
        Ok(wave[context * self.config.upsample..].to_vec())
    }

    fn forward(&self, codes: &[u32]) -> Result<Vec<f32>, String> {
        let config = &self.config;
        let (groups, size) = (config.quantizers, config.codebook_size);
        let half = config.codebook_dim / 2;
        if let Some(code) = codes.iter().find(|code| **code as usize >= size) {
            return Err(format!("码 {code} 超出码本大小 {size}"));
        }
        let frames = codes.len() / groups;
        let mut semantic = vec![0.0; frames * half];
        let mut acoustic = vec![0.0; frames * half];
        for (frame, codes) in codes.chunks_exact(groups).enumerate() {
            let code = codes[0] as usize;
            semantic[frame * half..(frame + 1) * half]
                .copy_from_slice(&self.semantic[code * half..(code + 1) * half]);
            let target = &mut acoustic[frame * half..(frame + 1) * half];
            for (index, code) in codes[1..].iter().enumerate() {
                let row = &self.acoustic[(index * size + *code as usize) * half..][..half];
                for (target, value) in target.iter_mut().zip(row) {
                    *target += value;
                }
            }
        }
        let mut hidden = self.semantic_projection.forward(&semantic);
        let acoustic = self.acoustic_projection.forward(&acoustic);
        for (hidden, acoustic) in hidden.iter_mut().zip(&acoustic) {
            *hidden += acoustic;
        }
        let hidden = self.pre_conv.forward(&hidden);
        let mut hidden = self.transformer.forward(&hidden);
        for (upsample, block) in &self.upsample {
            hidden = block.forward(&upsample.forward(&hidden));
        }
        let mut wave = self.first_conv.forward(&hidden);
        for block in &self.blocks {
            wave = block.upsample.forward(&block.snake.forward(&wave));
            for unit in &block.units {
                wave = unit.forward(&wave);
            }
        }
        let mut wave = self.last_conv.forward(&self.last_snake.forward(&wave));
        for value in &mut wave {
            *value = value.clamp(-1.0, 1.0);
        }
        Ok(wave)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_squared_matches_the_standard_library() {
        let mut worst = 0.0f32;
        for step in -200_000..=200_000 {
            let x = step as f32 * 1.0e-3;
            let expected = x.sin() * x.sin();
            worst = worst.max((sin_squared(x) - expected).abs());
        }
        assert!(worst < 1e-6, "最大误差 {worst}");
    }

    #[test]
    fn erf_is_accurate() {
        for (x, expected) in [
            (0.0f32, 0.0f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
            (3.5, 0.999_999_3),
        ] {
            assert!((erf(x) - expected).abs() < 3e-7, "erf({x}) = {}", erf(x));
        }
    }

    fn reference_conv(x: &[f32], conv: &Conv) -> Vec<f32> {
        let frames = x.len() / conv.inputs;
        let pad = (conv.kernel - 1) * conv.dilation;
        let mut out = vec![0.0; frames * conv.outputs];
        for time in 0..frames {
            for output in 0..conv.outputs {
                let mut sum = conv.bias[output];
                for tap in 0..conv.kernel {
                    let Some(source) = (time + tap * conv.dilation).checked_sub(pad) else {
                        continue;
                    };
                    for input in 0..conv.inputs {
                        sum += conv.weight[(output * conv.kernel + tap) * conv.inputs + input]
                            * x[source * conv.inputs + input];
                    }
                }
                out[time * conv.outputs + output] = sum;
            }
        }
        out
    }

    fn values(count: usize, seed: u32) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let mixed = (index as u32)
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(seed.wrapping_mul(97));
                ((mixed >> 8) % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn tiled_causal_conv_matches_direct_sum() {
        for (inputs, outputs, kernel, dilation, frames) in [
            (5, 7, 7, 3, 700),
            (3, 4, 1, 1, 50),
            (6, 1, 7, 1, 40),
            (2, 9, 3, 1, 1),
        ] {
            let conv = Conv {
                weight: values(outputs * kernel * inputs, 1),
                bias: values(outputs, 2),
                inputs,
                outputs,
                kernel,
                dilation,
            };
            let x = values(frames * inputs, 3);
            let actual = conv.forward(&x);
            let expected = reference_conv(&x, &conv);
            for (actual, expected) in actual.iter().zip(&expected) {
                assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn transposed_conv_matches_scatter_definition() {
        for (inputs, outputs, kernel, stride, frames) in
            [(4, 3, 6, 3, 600), (3, 5, 2, 2, 37), (2, 2, 3, 3, 9)]
        {
            let conv = TransConv {
                weight: values(inputs * kernel * outputs, 4),
                bias: values(outputs, 5),
                inputs,
                outputs,
                kernel,
                stride,
            };
            let x = values(frames * inputs, 6);
            // PyTorch 的定义：输入第 t 帧散布到输出 t·stride + tap，再截掉右侧多余部分。
            let full = (frames - 1) * stride + kernel;
            let mut expected = vec![0.0; full * outputs];
            for time in 0..frames {
                for tap in 0..kernel {
                    for output in 0..outputs {
                        let mut sum = 0.0;
                        for input in 0..inputs {
                            sum += x[time * inputs + input]
                                * conv.weight[(input * kernel + tap) * outputs + output];
                        }
                        expected[(time * stride + tap) * outputs + output] += sum;
                    }
                }
            }
            for (index, value) in expected.iter_mut().enumerate() {
                *value += conv.bias[index % outputs];
            }
            for actual in [conv.forward(&x), conv.forward_in_tiles(&x, 7)] {
                assert_eq!(actual.len(), frames * stride * outputs);
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
                }
            }
        }
    }
}
