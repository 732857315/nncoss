//! Qwen3 结构的前向与反向传播（f32），与 nncoss-llm 的推理是同一套计算：RMSNorm、Q/K 归一化、
//! RoPE（同一张表）、分组查询注意力（缩放 1/√head_dim）、SwiGLU 与共享或独立的输出层。
//!
//! 一批是若干条序列首尾相接（每行一个位置）：线性层对所有行一起做矩阵乘，注意力在每条序列内部、
//! 按 (序列, 头) 并行。反向时按层倒序，注意力的概率重新计算，不保存 L×L 的矩阵。损失是交叉熵，
//! 只在权重不为零的行上计算 logits（对话数据只学助手的回答，提示部分不算）。

use nncoss_core::pool::{SharedPtr, parallel_chunks_mut, parallel_map, parallel_units};

use nncoss_llm::{Config, RopeMode};
use nncoss_nn::math::{exp, silu};

use crate::gemm::{self, Matrix, gemm_serial};
use crate::params::{Adapter, LayerParams, Lora, Params, projection_shapes};

/// 若干条序列首尾相接的一批。第 i 行输入 `tokens[i]`，预测 `targets[i]`，损失乘以 `weights[i]`
/// （0 为不计）。`segments` 是各条序列的 (起始行, 行数)，位置从 0 开始，注意力不跨序列。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    pub tokens: Vec<u32>,
    pub targets: Vec<u32>,
    pub weights: Vec<f32>,
    pub segments: Vec<(usize, usize)>,
}

impl Batch {
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    pub fn weight(&self) -> f64 {
        self.weights.iter().map(|weight| f64::from(*weight)).sum()
    }

    /// 加入一条序列：`tokens` 中第 i 个预测第 i+1 个，权重取 `weights[i + 1]`。
    pub fn push(&mut self, tokens: &[u32], weights: &[f32]) {
        if tokens.len() < 2 {
            return;
        }
        let start = self.tokens.len();
        self.tokens.extend_from_slice(&tokens[..tokens.len() - 1]);
        self.targets.extend_from_slice(&tokens[1..]);
        self.weights.extend_from_slice(&weights[1..]);
        self.segments.push((start, tokens.len() - 1));
    }

    fn positions(&self) -> Vec<usize> {
        let mut positions = vec![0; self.rows()];
        for &(start, length) in &self.segments {
            for (offset, position) in positions[start..start + length].iter_mut().enumerate() {
                *position = offset;
            }
        }
        positions
    }
}

/// RoPE 的 (sin, cos) 表，与推理用同一个函数计算。
pub struct Rope {
    half: usize,
    mode: RopeMode,
    table: Vec<(f32, f32)>,
}

impl Rope {
    pub fn new(config: &Config, positions: usize) -> Self {
        let mut table = Vec::with_capacity(positions * config.head_dim / 2);
        for position in 0..positions {
            table.extend(nncoss_llm::export::rope_table(config, position));
        }
        Self {
            half: config.head_dim / 2,
            mode: config.rope_mode,
            table,
        }
    }

    pub fn positions(&self) -> usize {
        self.table.len() / self.half.max(1)
    }

    /// 旋转每行的各个头；`inverse` 为真时反向旋转（反向传播用）。
    fn apply(&self, values: &mut [f32], width: usize, positions: &[usize], inverse: bool) {
        let (half, mode) = (self.half, self.mode);
        let head_dim = half * 2;
        parallel_chunks_mut(values, width, width * 4, &|idx, row| {
            let position = positions[idx];
            let table = &self.table[position * half..(position + 1) * half];
            for head in row.chunks_exact_mut(head_dim) {
                for (index, &(sine, cosine)) in table.iter().enumerate() {
                    let sine = if inverse { -sine } else { sine };
                    let (first, second) = match mode {
                        RopeMode::HalfSplit => (index, index + half),
                        RopeMode::Interleaved => (2 * index, 2 * index + 1),
                    };
                    let (a, b) = (head[first], head[second]);
                    head[first] = a * cosine - b * sine;
                    head[second] = b * cosine + a * sine;
                }
            }
        });
    }
}

/// 损失的统计。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Loss {
    /// 加权的交叉熵之和（nat）。
    pub sum: f64,
    /// 权重之和。
    pub weight: f64,
    /// 预测（取最大的 logit）正确的加权行数。
    pub correct: f64,
}

impl Loss {
    pub fn mean(&self) -> f64 {
        if self.weight > 0.0 {
            self.sum / self.weight
        } else {
            0.0
        }
    }

    pub fn accuracy(&self) -> f64 {
        if self.weight > 0.0 {
            self.correct / self.weight
        } else {
            0.0
        }
    }

    pub fn add(&mut self, other: Loss) {
        self.sum += other.sum;
        self.weight += other.weight;
        self.correct += other.correct;
    }
}

/// 要算梯度的参数（都累加，不清零）。
#[derive(Default)]
pub struct Gradients<'a> {
    /// 模型的全部权重（全参数训练）。
    pub params: Option<&'a mut Params>,
    /// LoRA 适配器。
    pub lora: Option<&'a mut Lora>,
}

/// 一层前向时留给反向用的值。
#[derive(Default)]
struct Cache {
    x: Vec<f32>,
    inv1: Vec<f32>,
    h1: Vec<f32>,
    q_pre: Vec<f32>,
    q_inv: Vec<f32>,
    k_pre: Vec<f32>,
    k_inv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attended: Vec<f32>,
    x2: Vec<f32>,
    inv2: Vec<f32>,
    h2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// 各个 LoRA 的 x·Aᵀ（没有适配器的为空）。
    lora_inputs: [Vec<f32>; 7],
}

/// 一次前向（`gradients` 为空时）或前向加反向：返回这一批的损失。梯度按
/// `weight / normalizer` 加权（`normalizer` 通常是一步中全部行的权重之和，于是梯度是平均损失的）。
pub fn run(
    params: &Params,
    lora: Option<&Lora>,
    batch: &Batch,
    rope: &Rope,
    normalizer: f32,
    mut gradients: Gradients<'_>,
) -> Loss {
    let train = gradients.params.is_some() || gradients.lora.is_some();
    let config = &params.config;
    let positions = batch.positions();
    assert!(
        positions
            .iter()
            .all(|position| *position < rope.positions()),
        "序列比 RoPE 表长"
    );
    let mut x = embed(params, &batch.tokens);
    let mut caches = Vec::with_capacity(if train { config.layer_count } else { 0 });
    for (index, layer) in params.layers.iter().enumerate() {
        let adapters = lora.map(|lora| (&lora.layers[index], lora.rank, lora.scale));
        let (next, cache) =
            layer_forward(config, layer, adapters, &x, batch, &positions, rope, train);
        if let Some(cache) = cache {
            caches.push(cache);
        }
        x = next;
    }
    let hidden = config.hidden_size;
    let rows = batch.rows();
    let mut h = vec![0.0; rows * hidden];
    let mut inv = vec![0.0; rows];
    rms_forward(&x, &params.final_norm, config.norm_eps, &mut h, &mut inv);
    let mut dh = train.then(|| vec![0.0; rows * hidden]);
    let head_grad = gradients
        .params
        .as_deref_mut()
        .map(|grads| match &mut grads.lm_head {
            Some(head) => head.as_mut_slice(),
            None => grads.embedding.as_mut_slice(),
        });
    let loss = head_loss(
        params.head(),
        config.vocab_size,
        hidden,
        &h,
        batch,
        normalizer,
        dh.as_deref_mut(),
        head_grad,
    );
    let Some(dh) = dh else {
        return loss;
    };
    // 反向。
    let mut dx = vec![0.0; rows * hidden];
    rms_backward(
        &x,
        &inv,
        &params.final_norm,
        &dh,
        &mut dx,
        false,
        gradients
            .params
            .as_deref_mut()
            .map(|grads| grads.final_norm.as_mut_slice()),
    );
    for index in (0..config.layer_count).rev() {
        let cache = caches.pop().expect("每层一份");
        let adapters = lora.map(|lora| (&lora.layers[index], lora.rank, lora.scale));
        let layer_grads = gradients
            .params
            .as_deref_mut()
            .map(|grads| &mut grads.layers[index]);
        let adapter_grads = gradients
            .lora
            .as_deref_mut()
            .map(|grads| &mut grads.layers[index]);
        dx = layer_backward(
            config,
            &params.layers[index],
            adapters,
            &cache,
            batch,
            &positions,
            rope,
            &dx,
            layer_grads,
            adapter_grads,
        );
    }
    if let Some(grads) = gradients.params {
        for (row, token) in batch.tokens.iter().enumerate() {
            let target =
                &mut grads.embedding[*token as usize * hidden..(*token as usize + 1) * hidden];
            for (slot, value) in target.iter_mut().zip(&dx[row * hidden..(row + 1) * hidden]) {
                *slot += value;
            }
        }
    }
    loss
}

/// 每一行的 logits（rows × vocab），用于与推理对照。
pub fn logits(params: &Params, lora: Option<&Lora>, batch: &Batch, rope: &Rope) -> Vec<f32> {
    let config = &params.config;
    let positions = batch.positions();
    let mut x = embed(params, &batch.tokens);
    for (index, layer) in params.layers.iter().enumerate() {
        let adapters = lora.map(|lora| (&lora.layers[index], lora.rank, lora.scale));
        x = layer_forward(config, layer, adapters, &x, batch, &positions, rope, false).0;
    }
    let (rows, hidden, vocab) = (batch.rows(), config.hidden_size, config.vocab_size);
    let mut h = vec![0.0; rows * hidden];
    let mut inv = vec![0.0; rows];
    rms_forward(&x, &params.final_norm, config.norm_eps, &mut h, &mut inv);
    let mut logits = vec![0.0; rows * vocab];
    gemm::forward(&h, params.head(), rows, hidden, vocab, &mut logits, false);
    logits
}

/// KL 散度蒸馏前向 + 反向：`KL(softmax(teacher_logits) ‖ softmax(student_logits))`，
/// 复用全量反向传播把精确梯度累加到 `grads`，返回平均 KL（nat）。
pub fn run_kl_distill(
    params: &Params,
    batch: &Batch,
    rope: &Rope,
    teacher_logits: &[f32],
    grads: &mut Params,
) -> f64 {
    let config = &params.config;
    let positions = batch.positions();
    let rows = batch.rows();
    let (hidden, vocab) = (config.hidden_size, config.vocab_size);
    assert_eq!(teacher_logits.len(), rows * vocab);

    let mut x = embed(params, &batch.tokens);
    let mut caches = Vec::with_capacity(config.layer_count);
    for layer in &params.layers {
        let (next, cache) = layer_forward(config, layer, None, &x, batch, &positions, rope, true);
        caches.push(cache.expect("训练态每层都有缓存"));
        x = next;
    }
    let mut h = vec![0.0; rows * hidden];
    let mut inv = vec![0.0; rows];
    rms_forward(&x, &params.final_norm, config.norm_eps, &mut h, &mut inv);

    let mut s_logits = vec![0.0; rows * vocab];
    gemm::forward(&h, params.head(), rows, hidden, vocab, &mut s_logits, false);

    let inv_rows = 1.0 / rows.max(1) as f32;
    let s_ptr = SharedPtr(s_logits.as_mut_ptr());
    let kl_parts = parallel_map(rows, vocab * 4, &|row| {
        // SAFETY: 每个 row 独占 [row*vocab .. (row+1)*vocab)。
        let s_row = unsafe { std::slice::from_raw_parts_mut(s_ptr.get().add(row * vocab), vocab) };
        let t_row = &teacher_logits[row * vocab..(row + 1) * vocab];
        let t_max = t_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let t_sum: f64 = t_row.iter().map(|&v| f64::from(v - t_max).exp()).sum();
        let t_log_z = t_sum.ln() + f64::from(t_max);

        let s_max = s_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s_sum: f64 = s_row.iter().map(|&v| f64::from(v - s_max).exp()).sum();
        let s_log_z = s_sum.ln() + f64::from(s_max);

        let mut row_kl = 0.0_f64;
        for (sv, &tv) in s_row.iter_mut().zip(t_row) {
            let log_p = f64::from(tv) - t_log_z;
            let log_q = f64::from(*sv) - s_log_z;
            let p = log_p.exp();
            let q = log_q.exp();
            row_kl += p * (log_p - log_q);
            *sv = ((q - p) as f32) * inv_rows;
        }
        row_kl
    });
    let kl_sum: f64 = kl_parts.into_iter().sum();

    let mut dh = vec![0.0; rows * hidden];
    gemm::backward_input(
        &s_logits,
        params.head(),
        rows,
        vocab,
        hidden,
        &mut dh,
        false,
    );
    let head_grad = match &mut grads.lm_head {
        Some(head) => head.as_mut_slice(),
        None => grads.embedding.as_mut_slice(),
    };
    gemm::backward_weight(&s_logits, &h, rows, vocab, hidden, head_grad, true);

    let mut dx = vec![0.0; rows * hidden];
    rms_backward(
        &x,
        &inv,
        &params.final_norm,
        &dh,
        &mut dx,
        false,
        Some(grads.final_norm.as_mut_slice()),
    );
    for index in (0..config.layer_count).rev() {
        let cache = caches.pop().expect("每层一份");
        dx = layer_backward(
            config,
            &params.layers[index],
            None,
            &cache,
            batch,
            &positions,
            rope,
            &dx,
            Some(&mut grads.layers[index]),
            None,
        );
    }
    for (row, token) in batch.tokens.iter().enumerate() {
        let target = &mut grads.embedding[*token as usize * hidden..(*token as usize + 1) * hidden];
        for (slot, value) in target.iter_mut().zip(&dx[row * hidden..(row + 1) * hidden]) {
            *slot += value;
        }
    }
    kl_sum / rows.max(1) as f64
}

fn embed(params: &Params, tokens: &[u32]) -> Vec<f32> {
    let hidden = params.config.hidden_size;
    let mut x = vec![0.0; tokens.len() * hidden];
    parallel_chunks_mut(&mut x, hidden, hidden, &|idx, row| {
        let token = tokens[idx] as usize;
        row.copy_from_slice(&params.embedding[token * hidden..(token + 1) * hidden]);
    });
    x
}

type Adapters<'a> = (&'a [Option<Adapter>; 7], usize, f32);

/// 线性层（可带偏置与 LoRA）：返回输出与 LoRA 的 x·Aᵀ（没有适配器时为空）。
#[allow(clippy::too_many_arguments)]
fn linear(
    x: &[f32],
    rows: usize,
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: Option<&[f32]>,
    adapter: Option<&Adapter>,
    rank: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0; rows * outputs];
    gemm::forward(x, weight, rows, inputs, outputs, &mut y, false);
    if let Some(bias) = bias {
        parallel_chunks_mut(&mut y, outputs, outputs, &|_, row| {
            for (value, bias) in row.iter_mut().zip(bias) {
                *value += bias;
            }
        });
    }
    let mut xa = Vec::new();
    if let Some(adapter) = adapter {
        xa = vec![0.0; rows * rank];
        gemm::forward(x, &adapter.a, rows, inputs, rank, &mut xa, false);
        let scaled: Vec<f32> = xa.iter().map(|value| value * scale).collect();
        gemm::forward(&scaled, &adapter.b, rows, rank, outputs, &mut y, true);
    }
    (y, xa)
}

/// 线性层的反向：dx (+)= dy·W（含 LoRA 的部分），并累加各个梯度。
#[allow(clippy::too_many_arguments)]
fn linear_backward(
    dy: &[f32],
    x: &[f32],
    rows: usize,
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    adapter: Option<(&Adapter, &[f32], usize, f32)>,
    dx: &mut [f32],
    add: bool,
    dweight: Option<&mut [f32]>,
    dbias: Option<&mut [f32]>,
    dadapter: Option<&mut Adapter>,
) {
    gemm::backward_input(dy, weight, rows, outputs, inputs, dx, add);
    if let Some(dweight) = dweight {
        gemm::backward_weight(dy, x, rows, outputs, inputs, dweight, true);
    }
    if let Some(dbias) = dbias {
        if rows >= 256 {
            let block_rows = 256;
            let blocks = rows.div_ceil(block_rows);
            let partials: Vec<Vec<f32>> = parallel_map(blocks, block_rows * outputs, &|b| {
                let r0 = b * block_rows;
                let r1 = (r0 + block_rows).min(rows);
                let mut partial = vec![0.0f32; outputs];
                for row in dy[r0 * outputs..r1 * outputs].chunks_exact(outputs) {
                    for (slot, value) in partial.iter_mut().zip(row) {
                        *slot += value;
                    }
                }
                partial
            });
            for partial in partials {
                for (slot, value) in dbias.iter_mut().zip(partial) {
                    *slot += value;
                }
            }
        } else {
            for row in dy.chunks_exact(outputs) {
                for (slot, value) in dbias.iter_mut().zip(row) {
                    *slot += value;
                }
            }
        }
    }
    if let Some((adapter, xa, rank, scale)) = adapter {
        // y += scale · (x·Aᵀ)·Bᵀ。
        let mut dxa = vec![0.0; rows * rank];
        gemm::backward_input(dy, &adapter.b, rows, outputs, rank, &mut dxa, false);
        parallel_chunks_mut(&mut dxa, 4096, 4096, &|_, chunk| {
            for value in chunk {
                *value *= scale;
            }
        });
        if let Some(dadapter) = dadapter {
            let mut scaled = vec![0.0f32; xa.len()];
            parallel_chunks_mut(&mut scaled, 4096, 4096, &|idx, chunk| {
                let start = idx * 4096;
                let len = chunk.len();
                for (dst, &src) in chunk.iter_mut().zip(&xa[start..start + len]) {
                    *dst = src * scale;
                }
            });
            gemm::backward_weight(dy, &scaled, rows, outputs, rank, &mut dadapter.b, true);
            gemm::backward_weight(&dxa, x, rows, rank, inputs, &mut dadapter.a, true);
        }
        gemm::backward_input(&dxa, &adapter.a, rows, rank, inputs, dx, true);
    }
}

#[allow(clippy::too_many_arguments)]
fn layer_forward(
    config: &Config,
    layer: &LayerParams,
    adapters: Option<Adapters<'_>>,
    x: &[f32],
    batch: &Batch,
    positions: &[usize],
    rope: &Rope,
    train: bool,
) -> (Vec<f32>, Option<Cache>) {
    let rows = batch.rows();
    let (hidden, inner) = (config.hidden_size, config.intermediate_size);
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
    let shapes = projection_shapes(config);
    let adapter = |index: usize| adapters.and_then(|(adapters, _, _)| adapters[index].as_ref());
    let (rank, scale) = adapters.map_or((0, 0.0), |(_, rank, scale)| (rank, scale));
    let mut cache = train.then(|| Cache {
        x: x.to_vec(),
        ..Cache::default()
    });
    let mut h1 = vec![0.0; rows * hidden];
    let mut inv1 = vec![0.0; rows];
    rms_forward(x, &layer.attn_norm, config.norm_eps, &mut h1, &mut inv1);
    let weights = [&layer.q, &layer.k, &layer.v];
    let biases = [&layer.q_bias, &layer.k_bias, &layer.v_bias];
    let mut projected: Vec<Vec<f32>> = Vec::with_capacity(3);
    for index in 0..3 {
        let (outputs, inputs) = shapes[index];
        let (y, xa) = linear(
            &h1,
            rows,
            weights[index],
            outputs,
            inputs,
            biases[index].as_deref(),
            adapter(index),
            rank,
            scale,
        );
        if let Some(cache) = &mut cache {
            cache.lora_inputs[index] = xa;
        }
        projected.push(y);
    }
    if let Some(cache) = &mut cache {
        cache.h1 = h1;
        cache.inv1 = inv1;
    }
    let mut v = projected.pop().expect("v");
    let mut k = projected.pop().expect("k");
    let mut q = projected.pop().expect("q");
    if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
        let mut q_inv = vec![0.0; rows * config.head_count];
        let mut k_inv = vec![0.0; rows * config.kv_head_count];
        let mut normalized = vec![0.0; q.len()];
        rms_forward(&q, q_norm, config.norm_eps, &mut normalized, &mut q_inv);
        let q_pre = std::mem::replace(&mut q, normalized);
        let mut normalized = vec![0.0; k.len()];
        rms_forward(&k, k_norm, config.norm_eps, &mut normalized, &mut k_inv);
        let k_pre = std::mem::replace(&mut k, normalized);
        if let Some(cache) = &mut cache {
            cache.q_inv = q_inv;
            cache.k_inv = k_inv;
            cache.q_pre = q_pre;
            cache.k_pre = k_pre;
        }
    }
    rope.apply(&mut q, q_dim, positions, false);
    rope.apply(&mut k, kv_dim, positions, false);
    let attended = attention_forward(config, &q, &k, &v, &batch.segments, rows);
    let (mut x2, xa) = linear(
        &attended,
        rows,
        &layer.o,
        hidden,
        q_dim,
        None,
        adapter(3),
        rank,
        scale,
    );
    // 复用投影输出缓冲区原地加残差，省去整份 rows × hidden 拷贝。
    add_into(&mut x2, x);
    let mut h2 = vec![0.0; rows * hidden];
    let mut inv2 = vec![0.0; rows];
    rms_forward(&x2, &layer.ffn_norm, config.norm_eps, &mut h2, &mut inv2);
    let (gate, gate_xa) = linear(
        &h2,
        rows,
        &layer.gate,
        inner,
        hidden,
        None,
        adapter(4),
        rank,
        scale,
    );
    let (up, up_xa) = linear(
        &h2,
        rows,
        &layer.up,
        inner,
        hidden,
        None,
        adapter(5),
        rank,
        scale,
    );
    let mut mixed = vec![0.0; rows * inner];
    parallel_chunks_mut(&mut mixed, 4096, 4096 * 2, &|idx, chunk| {
        let start = idx * 4096;
        let len = chunk.len();
        for ((out, &g), &u) in chunk
            .iter_mut()
            .zip(&gate[start..start + len])
            .zip(&up[start..start + len])
        {
            *out = silu(g) * u;
        }
    });
    let (mut output, down_xa) = linear(
        &mixed,
        rows,
        &layer.down,
        hidden,
        inner,
        None,
        adapter(6),
        rank,
        scale,
    );
    add_into(&mut output, &x2);
    if let Some(cache) = &mut cache {
        cache.lora_inputs[3] = xa;
        cache.lora_inputs[4] = gate_xa;
        cache.lora_inputs[5] = up_xa;
        cache.lora_inputs[6] = down_xa;
        cache.h2 = h2;
        cache.inv2 = inv2;
        cache.q = q;
        cache.k = k;
        cache.v = std::mem::take(&mut v);
        cache.attended = attended;
        cache.x2 = x2;
        cache.gate = gate;
        cache.up = up;
    }
    (output, cache)
}

#[allow(clippy::too_many_arguments)]
fn layer_backward(
    config: &Config,
    layer: &LayerParams,
    adapters: Option<Adapters<'_>>,
    cache: &Cache,
    batch: &Batch,
    positions: &[usize],
    rope: &Rope,
    dout: &[f32],
    mut grads: Option<&mut LayerParams>,
    mut adapter_grads: Option<&mut [Option<Adapter>; 7]>,
) -> Vec<f32> {
    let rows = batch.rows();
    let (hidden, inner) = (config.hidden_size, config.intermediate_size);
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
    let shapes = projection_shapes(config);
    let (rank, scale) = adapters.map_or((0, 0.0), |(_, rank, scale)| (rank, scale));
    let adapter = |index: usize| {
        adapters.and_then(|(adapters, _, _)| {
            adapters[index]
                .as_ref()
                .map(|adapter| (adapter, cache.lora_inputs[index].as_slice(), rank, scale))
        })
    };

    // MLP：out = x2 + down(silu(gate) · up)。
    let mut mixed = vec![0.0; rows * inner];
    parallel_chunks_mut(&mut mixed, 4096, 4096 * 2, &|idx, chunk| {
        let start = idx * 4096;
        let len = chunk.len();
        for ((out, &g), &u) in chunk
            .iter_mut()
            .zip(&cache.gate[start..start + len])
            .zip(&cache.up[start..start + len])
        {
            *out = silu(g) * u;
        }
    });
    let mut dmixed = vec![0.0; rows * inner];
    linear_backward(
        dout,
        &mixed,
        rows,
        &layer.down,
        hidden,
        inner,
        adapter(6),
        &mut dmixed,
        false,
        grads.as_deref_mut().map(|grads| grads.down.as_mut_slice()),
        None,
        adapter_grad(&mut adapter_grads, 6),
    );
    drop(mixed);
    let mut dgate = vec![0.0; rows * inner];
    let mut dup = vec![0.0; rows * inner];
    let dg_ptr = SharedPtr(dgate.as_mut_ptr());
    let du_ptr = SharedPtr(dup.as_mut_ptr());
    let total_mlp = dmixed.len();
    let mlp_chunks = total_mlp.div_ceil(4096);
    parallel_units(mlp_chunks, 4096 * 4, &|range| {
        for c in range {
            let start = c * 4096;
            let len = (total_mlp - start).min(4096);
            // SAFETY: 各块互不重叠。
            let dg = unsafe { std::slice::from_raw_parts_mut(dg_ptr.get().add(start), len) };
            let du = unsafe { std::slice::from_raw_parts_mut(du_ptr.get().add(start), len) };
            for ((((dg, du), &dm), &g), &u) in dg
                .iter_mut()
                .zip(du)
                .zip(&dmixed[start..start + len])
                .zip(&cache.gate[start..start + len])
                .zip(&cache.up[start..start + len])
            {
                let sigmoid = 1.0 / (1.0 + exp(-g));
                let activated = g * sigmoid;
                *du = dm * activated;
                *dg = dm * u * sigmoid * (1.0 + g * (1.0 - sigmoid));
            }
        }
    });
    drop(dmixed);
    let mut dh2 = vec![0.0; rows * hidden];
    linear_backward(
        &dgate,
        &cache.h2,
        rows,
        &layer.gate,
        inner,
        hidden,
        adapter(4),
        &mut dh2,
        false,
        grads.as_deref_mut().map(|grads| grads.gate.as_mut_slice()),
        None,
        adapter_grad(&mut adapter_grads, 4),
    );
    linear_backward(
        &dup,
        &cache.h2,
        rows,
        &layer.up,
        inner,
        hidden,
        adapter(5),
        &mut dh2,
        true,
        grads.as_deref_mut().map(|grads| grads.up.as_mut_slice()),
        None,
        adapter_grad(&mut adapter_grads, 5),
    );
    drop((dgate, dup));
    let mut dx2 = dout.to_vec();
    rms_backward(
        &cache.x2,
        &cache.inv2,
        &layer.ffn_norm,
        &dh2,
        &mut dx2,
        true,
        grads
            .as_deref_mut()
            .map(|grads| grads.ffn_norm.as_mut_slice()),
    );
    drop(dh2);

    // 注意力：x2 = x + o(attention(q, k, v))。
    let mut dattended = vec![0.0; rows * q_dim];
    linear_backward(
        &dx2,
        &cache.attended,
        rows,
        &layer.o,
        hidden,
        q_dim,
        adapter(3),
        &mut dattended,
        false,
        grads.as_deref_mut().map(|grads| grads.o.as_mut_slice()),
        None,
        adapter_grad(&mut adapter_grads, 3),
    );
    let (mut dq, mut dk, dv) = attention_backward(
        config,
        &cache.q,
        &cache.k,
        &cache.v,
        &dattended,
        &batch.segments,
        rows,
    );
    drop(dattended);
    rope.apply(&mut dq, q_dim, positions, true);
    rope.apply(&mut dk, kv_dim, positions, true);
    if let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) {
        let mut dq_pre = vec![0.0; dq.len()];
        rms_backward(
            &cache.q_pre,
            &cache.q_inv,
            q_norm,
            &dq,
            &mut dq_pre,
            false,
            grads
                .as_deref_mut()
                .and_then(|grads| grads.q_norm.as_deref_mut()),
        );
        dq = dq_pre;
        let mut dk_pre = vec![0.0; dk.len()];
        rms_backward(
            &cache.k_pre,
            &cache.k_inv,
            k_norm,
            &dk,
            &mut dk_pre,
            false,
            grads
                .as_deref_mut()
                .and_then(|grads| grads.k_norm.as_deref_mut()),
        );
        dk = dk_pre;
    }
    let mut dh1 = vec![0.0; rows * hidden];
    let derivatives = [&dq, &dk, &dv];
    let weights = [&layer.q, &layer.k, &layer.v];
    for index in 0..3 {
        let (outputs, inputs) = shapes[index];
        let (dweight, dbias) = match grads.as_deref_mut() {
            Some(grads) => {
                let (weight, bias) = match index {
                    0 => (&mut grads.q, &mut grads.q_bias),
                    1 => (&mut grads.k, &mut grads.k_bias),
                    _ => (&mut grads.v, &mut grads.v_bias),
                };
                (Some(weight.as_mut_slice()), bias.as_deref_mut())
            }
            None => (None, None),
        };
        linear_backward(
            derivatives[index],
            &cache.h1,
            rows,
            weights[index],
            outputs,
            inputs,
            adapter(index),
            &mut dh1,
            index > 0,
            dweight,
            dbias,
            adapter_grad(&mut adapter_grads, index),
        );
    }
    let mut dx = dx2;
    rms_backward(
        &cache.x,
        &cache.inv1,
        &layer.attn_norm,
        &dh1,
        &mut dx,
        true,
        grads.map(|grads| grads.attn_norm.as_mut_slice()),
    );
    dx
}

/// 第 `index` 个 LoRA 适配器的梯度（没有时为 None）。
fn adapter_grad<'g>(
    grads: &'g mut Option<&mut [Option<Adapter>; 7]>,
    index: usize,
) -> Option<&'g mut Adapter> {
    grads.as_deref_mut().and_then(|grads| grads[index].as_mut())
}

/// 每条序列、每个头的因果注意力：输出 rows × q_dim。
fn attention_forward(
    config: &Config,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    segments: &[(usize, usize)],
    rows: usize,
) -> Vec<f32> {
    let (heads, head_dim) = (config.head_count, config.head_dim);
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
    let group = heads / config.kv_head_count;
    let jobs: Vec<(usize, usize)> = (0..segments.len())
        .flat_map(|segment| (0..heads).map(move |head| (segment, head)))
        .collect();
    let outputs: Vec<Vec<f32>> = parallel_map(jobs.len(), 65_536, &|idx| {
        let (segment, head) = jobs[idx];
        let (start, length) = segments[segment];
        let kv_head = head / group;
        let probabilities =
            attention_probabilities(q, k, start, length, head, kv_head, head_dim, q_dim, kv_dim);
        let mut out = vec![0.0; length * head_dim];
        gemm_serial(
            length,
            head_dim,
            length,
            Matrix::rows(&probabilities, length),
            Matrix::rows(&v[start * kv_dim + kv_head * head_dim..], kv_dim),
            &mut out,
            head_dim,
            false,
        );
        out
    });
    let mut attended = vec![0.0; rows * q_dim];
    for ((segment, head), out) in jobs.iter().zip(outputs) {
        let start = segments[*segment].0;
        for (offset, values) in out.chunks_exact(head_dim).enumerate() {
            let base = (start + offset) * q_dim + head * head_dim;
            attended[base..base + head_dim].copy_from_slice(values);
        }
    }
    attended
}

/// 一个头在一条序列上的注意力概率（length × length，未来的位置为 0）。
#[allow(clippy::too_many_arguments)]
fn attention_probabilities(
    q: &[f32],
    k: &[f32],
    start: usize,
    length: usize,
    head: usize,
    kv_head: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Vec<f32> {
    let scale = (head_dim as f32).sqrt().recip();
    let mut scores = vec![0.0; length * length];
    gemm_serial(
        length,
        length,
        head_dim,
        Matrix::rows(&q[start * q_dim + head * head_dim..], q_dim),
        Matrix::transposed(&k[start * kv_dim + kv_head * head_dim..], kv_dim),
        &mut scores,
        length,
        false,
    );
    for (row, values) in scores.chunks_exact_mut(length).enumerate() {
        let (past, future) = values.split_at_mut(row + 1);
        let maximum = past.iter().fold(f32::NEG_INFINITY, |maximum, value| {
            maximum.max(value * scale)
        });
        let mut total = 0.0;
        for value in past.iter_mut() {
            *value = exp(*value * scale - maximum);
            total += *value;
        }
        for value in past.iter_mut() {
            *value /= total;
        }
        future.fill(0.0);
    }
    scores
}

/// 一个 (序列, Q 头) 的梯度：该头的 dq 及对共享 KV 头的 dk、dv 贡献。
type HeadGradients = (Vec<f32>, Vec<f32>, Vec<f32>);

/// 注意力的反向：返回 (dq, dk, dv)，都在 RoPE 之后（与前向的 q、k 对应）。
/// 按全部 (序列, Q 头) 并行计算，再按确定性的头序号把 dk、dv 累加到对应的 KV 头。
fn attention_backward(
    config: &Config,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dattended: &[f32],
    segments: &[(usize, usize)],
    rows: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (heads, kv_heads, head_dim) = (config.head_count, config.kv_head_count, config.head_dim);
    let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
    let group = heads / kv_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let jobs: Vec<(usize, usize)> = (0..segments.len())
        .flat_map(|segment| (0..heads).map(move |head| (segment, head)))
        .collect();
    let results: Vec<HeadGradients> = parallel_map(jobs.len(), 65_536, &|idx| {
        let (segment, head) = jobs[idx];
        let (start, length) = segments[segment];
        let kv_head = head / group;
        let key = &k[start * kv_dim + kv_head * head_dim..];
        let value = &v[start * kv_dim + kv_head * head_dim..];
        let probabilities =
            attention_probabilities(q, k, start, length, head, kv_head, head_dim, q_dim, kv_dim);
        let dout = Matrix::rows(&dattended[start * q_dim + head * head_dim..], q_dim);
        // dP = dO·Vᵀ；dV += Pᵀ·dO。
        let mut dprobabilities = vec![0.0; length * length];
        gemm_serial(
            length,
            length,
            head_dim,
            dout,
            Matrix::transposed(value, kv_dim),
            &mut dprobabilities,
            length,
            false,
        );
        let mut dv = vec![0.0; length * head_dim];
        gemm_serial(
            length,
            head_dim,
            length,
            Matrix::transposed(&probabilities, length),
            dout,
            &mut dv,
            head_dim,
            false,
        );
        // dS = P ⊙ (dP − Σ P·dP)，再乘缩放。
        for (row, (dp, p)) in dprobabilities
            .chunks_exact_mut(length)
            .zip(probabilities.chunks_exact(length))
            .enumerate()
        {
            let dot: f32 = dp[..=row].iter().zip(&p[..=row]).map(|(a, b)| a * b).sum();
            for (dp, p) in dp[..=row].iter_mut().zip(&p[..=row]) {
                *dp = p * (*dp - dot) * scale;
            }
            dp[row + 1..].fill(0.0);
        }
        // dQ = dS·K；dK += dSᵀ·Q。
        let mut dq = vec![0.0; length * head_dim];
        gemm_serial(
            length,
            head_dim,
            length,
            Matrix::rows(&dprobabilities, length),
            Matrix::rows(key, kv_dim),
            &mut dq,
            head_dim,
            false,
        );
        let mut dk = vec![0.0; length * head_dim];
        gemm_serial(
            length,
            head_dim,
            length,
            Matrix::transposed(&dprobabilities, length),
            Matrix::rows(&q[start * q_dim + head * head_dim..], q_dim),
            &mut dk,
            head_dim,
            false,
        );
        (dq, dk, dv)
    });
    let mut dq = vec![0.0; rows * q_dim];
    let mut dk = vec![0.0; rows * kv_dim];
    let mut dv = vec![0.0; rows * kv_dim];
    for ((segment, head), (dqh, dkh, dvh)) in jobs.iter().zip(results) {
        let start = segments[*segment].0;
        let kv_head = head / group;
        for (offset, row) in dqh.chunks_exact(head_dim).enumerate() {
            let base = (start + offset) * q_dim + head * head_dim;
            dq[base..base + head_dim].copy_from_slice(row);
        }
        for (offset, (dk_row, dv_row)) in dkh
            .chunks_exact(head_dim)
            .zip(dvh.chunks_exact(head_dim))
            .enumerate()
        {
            let base = (start + offset) * kv_dim + kv_head * head_dim;
            for (slot, value) in dk[base..base + head_dim].iter_mut().zip(dk_row) {
                *slot += value;
            }
            for (slot, value) in dv[base..base + head_dim].iter_mut().zip(dv_row) {
                *slot += value;
            }
        }
    }
    (dq, dk, dv)
}

/// 输出层与交叉熵：只算权重不为零的行，按块计算 logits 以免占用 rows × vocab 的内存。
/// `dh` 不为空时累加对 h 的梯度，`head_grad` 不为空时累加输出层的梯度。
#[allow(clippy::too_many_arguments)]
fn head_loss(
    head: &[f32],
    vocab: usize,
    hidden: usize,
    h: &[f32],
    batch: &Batch,
    normalizer: f32,
    mut dh: Option<&mut [f32]>,
    mut head_grad: Option<&mut [f32]>,
) -> Loss {
    let selected: Vec<usize> = (0..batch.rows())
        .filter(|row| batch.weights[*row] != 0.0)
        .collect();
    // 每块的 logits 不超过约 64 MB。
    let chunk = ((64 << 20) / vocab).clamp(8, 512);
    let mut loss = Loss::default();
    for rows in selected.chunks(chunk) {
        let count = rows.len();
        let mut inputs = vec![0.0; count * hidden];
        for (slot, row) in inputs.chunks_exact_mut(hidden).zip(rows) {
            slot.copy_from_slice(&h[row * hidden..(row + 1) * hidden]);
        }
        let mut logits = vec![0.0; count * vocab];
        gemm::forward(&inputs, head, count, hidden, vocab, &mut logits, false);
        let train = dh.is_some();
        let logits_ptr = SharedPtr(logits.as_mut_ptr());
        let stats: Vec<(f64, f64, f64)> = parallel_map(rows.len(), vocab * 4, &|idx| {
            // SAFETY: 每个 idx 独占 [idx*vocab .. (idx+1)*vocab)。
            let values =
                unsafe { std::slice::from_raw_parts_mut(logits_ptr.get().add(idx * vocab), vocab) };
            let row = &rows[idx];
            let target = batch.targets[*row] as usize;
            let weight = batch.weights[*row];
            let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f64 = values
                .iter()
                .map(|value| f64::from(value - maximum).exp())
                .sum();
            let log_total = total.ln() + f64::from(maximum);
            let cross_entropy = log_total - f64::from(values[target]);
            let correct = values[target] >= maximum;
            if train {
                let factor = weight / normalizer;
                for value in values.iter_mut() {
                    *value = (f64::from(*value) - log_total).exp() as f32 * factor;
                }
                values[target] -= factor;
            }
            (
                cross_entropy * f64::from(weight),
                f64::from(weight),
                if correct { f64::from(weight) } else { 0.0 },
            )
        });
        for (sum, weight, correct) in stats {
            loss.add(Loss {
                sum,
                weight,
                correct,
            });
        }
        let Some(dh) = dh.as_deref_mut() else {
            continue;
        };
        // logits 已换成对它的梯度。
        let mut dinputs = vec![0.0; count * hidden];
        gemm::backward_input(&logits, head, count, vocab, hidden, &mut dinputs, false);
        for (values, row) in dinputs.chunks_exact(hidden).zip(rows) {
            for (slot, value) in dh[row * hidden..(row + 1) * hidden].iter_mut().zip(values) {
                *slot += value;
            }
        }
        if let Some(head_grad) = head_grad.as_deref_mut() {
            gemm::backward_weight(&logits, &inputs, count, vocab, hidden, head_grad, true);
        }
    }
    loss
}

fn add_into(target: &mut [f32], values: &[f32]) {
    parallel_chunks_mut(target, 4096, 4096, &|idx, chunk| {
        let start = idx * 4096;
        let len = chunk.len();
        for (dst, &src) in chunk.iter_mut().zip(&values[start..start + len]) {
            *dst += src;
        }
    });
}

/// RMSNorm：每 `weight.len()` 个值一行，y = x · r · w，r = 1/√(mean(x²) + ε)。
fn rms_forward(x: &[f32], weight: &[f32], epsilon: f32, y: &mut [f32], inv: &mut [f32]) {
    let width = weight.len();
    let rows = inv.len();
    let y_ptr = SharedPtr(y.as_mut_ptr());
    let inv_ptr = SharedPtr(inv.as_mut_ptr());
    parallel_units(rows, width * 2, &|range| {
        for r in range {
            // SAFETY: 每行 r 独占对应输出区间。
            let y_row =
                unsafe { std::slice::from_raw_parts_mut(y_ptr.get().add(r * width), width) };
            let x_row = &x[r * width..(r + 1) * width];
            let mean_square = x_row.iter().map(|value| value * value).sum::<f32>() / width as f32;
            let scale = (mean_square + epsilon).sqrt().recip();
            unsafe { *inv_ptr.get().add(r) = scale };
            for ((y, x), w) in y_row.iter_mut().zip(x_row).zip(weight) {
                *y = x * scale * w;
            }
        }
    });
}

/// RMSNorm 的反向：dx (+)= r·(dy⊙w) − r³·x·Σ(dy⊙w⊙x)/n；dw += Σ dy⊙x·r。
fn rms_backward(
    x: &[f32],
    inv: &[f32],
    weight: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    add: bool,
    dweight: Option<&mut [f32]>,
) {
    let width = weight.len();
    parallel_chunks_mut(dx, width, width * 3, &|r, dx_row| {
        let x_row = &x[r * width..(r + 1) * width];
        let dy_row = &dy[r * width..(r + 1) * width];
        let scale = inv[r];
        let dot: f32 = dy_row
            .iter()
            .zip(weight)
            .zip(x_row)
            .map(|((dy, w), x)| dy * w * x)
            .sum();
        let correction = scale * scale * scale * dot / width as f32;
        for (((dx, dy), w), x) in dx_row.iter_mut().zip(dy_row).zip(weight).zip(x_row) {
            let value = scale * dy * w - correction * x;
            *dx = if add { *dx + value } else { value };
        }
    });
    if let Some(dweight) = dweight {
        // 按行分块求和，再合起来。
        let rows = inv.len();
        let blocks = rows.div_ceil(256);
        let partials: Vec<Vec<f32>> = parallel_map(blocks, 256 * width, &|b| {
            let r0 = b * 256;
            let r1 = (r0 + 256).min(rows);
            let mut partial = vec![0.0f32; width];
            for row in r0..r1 {
                let scale = inv[row];
                let (x, dy) = (
                    &x[row * width..(row + 1) * width],
                    &dy[row * width..(row + 1) * width],
                );
                for ((slot, dy), x) in partial.iter_mut().zip(dy).zip(x) {
                    *slot += dy * x * scale;
                }
            }
            partial
        });
        for partial in partials {
            for (slot, value) in dweight.iter_mut().zip(partial) {
                *slot += value;
            }
        }
    }
}
