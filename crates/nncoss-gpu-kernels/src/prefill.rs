//! prefill：一次处理多个 token。每个 token 的运算与 decode 完全相同（逐位一致），只是一个权重块
//! 读进来后用于多个 token，读权重的次数少得多。
//!
//! 激活的格式（每个 token 一行）：码以 f32 存放（[-127, 127] 的整数），每块一个码之和与一个还原系数。
//! 权重为“每个线程一行”的布局（见 [`gemm`]），码以 code + 128 的无符号字节存放：
//! Σ (w + 128) × a 的每个部分和都是绝对值小于 2^24 的整数，在 f32 中精确，与求和顺序无关；
//! 减去 128 × Σa 就是 CPU 的整数点积，之后的缩放与按块累加的顺序与 CPU 相同。

use crate::gpu::{
    F32Buffer, SharedF32, U32Buffer, U32x4Buffer, barrier, from_bits, group_id, local_id, sqrt,
};
use crate::llm::{
    CHUNK, Lanes, MIN_PEAK, attention_weight, min_u32, not_finite, padded, sum_squares,
};
use crate::math::{abs, max, min, round_away, silu};

/// 暂存一个 token 的激活（下标经 [`padded`]）。hidden ≤ 2048（与 decode 的限制相同）。
type Values = SharedF32<0, 2176>;
type Peaks = SharedF32<2, 128>;
type BlockScales = SharedF32<3, 64>;
type Codes = SharedF32<4, 2048>;

/// 把共享内存 Values 中的 count 个值（元素位置 offset..offset + count，offset 是块长的倍数）按块
/// 量化（CPU `Activation8::quantize`），写出第 token 个 token 的码（f32）、每块码之和与还原系数。
/// width 为整个激活补齐到整块的长度；这一段补齐到整块，超出 count 的码为零。组内所有线程都要调用。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quantize_rows(
    threads: u32,
    token: u32,
    offset: u32,
    count: u32,
    width: u32,
    shift: u32,
    outputs: (F32Buffer<2>, F32Buffer<3>, F32Buffer<4>),
) {
    let (values_out, sums_out, scales_out) = outputs;
    let (values, peaks, block_scales, codes) = (Values {}, Peaks {}, BlockScales {}, Codes {});
    let local = local_id(0);
    let block = 1u32 << shift;
    let span = ((count + block - 1) >> shift) << shift;
    let blocks = span >> shift;
    let all_blocks = width >> shift;
    // 每 16 个元素的峰值（含非有限值时为 +∞）。
    let mut group = local;
    while group < span / 16 {
        let mut peak = 0.0f32;
        let mut k = 0u32;
        while k < 16 {
            let element = group * 16 + k;
            let inside = element < count;
            let value = values.get(padded(if inside { element } else { 0 }));
            let magnitude = if not_finite(value) {
                f32::INFINITY
            } else {
                abs(value)
            };
            peak = if inside { max(peak, magnitude) } else { peak };
            k += 1;
        }
        peaks.set(group, peak);
        group += threads;
    }
    barrier();
    let per_block = block / 16;
    let mut index = local;
    while index < blocks {
        let mut peak = peaks.get(index * per_block);
        let mut k = 1u32;
        while k < per_block {
            peak = max(peak, peaks.get(index * per_block + k));
            k += 1;
        }
        let invalid = peak == f32::INFINITY;
        let empty = invalid | (peak < MIN_PEAK);
        let (descale, scale) = (peak / 127.0, 127.0 / peak);
        let at = token * all_blocks + (offset >> shift) + index;
        scales_out.set(
            at,
            if invalid {
                f32::NAN
            } else if empty {
                0.0
            } else {
                descale
            },
        );
        block_scales.set(index, if empty { 0.0 } else { scale });
        index += threads;
    }
    barrier();
    let mut element = local;
    while element < span {
        let scale = block_scales.get(element >> shift);
        let inside = element < count;
        let value = values.get(padded(if inside { element } else { 0 }));
        // CPU：(value × scale).round().clamp(-127, 127)，这里直接保留成 f32 的整数。
        let code = min(max(round_away(value * scale), -127.0), 127.0);
        let code = if inside & (scale != 0.0) { code } else { 0.0 };
        codes.set(element, code);
        values_out.set(token * width + offset + element, code);
        element += threads;
    }
    barrier();
    let mut index = local;
    while index < blocks {
        let mut sum = 0.0f32;
        let mut k = 0u32;
        while k < block {
            sum += codes.get(index * block + k);
            k += 1;
        }
        sums_out.set(token * all_blocks + (offset >> shift) + index, sum);
        index += threads;
    }
    barrier();
}

/// 每个 token 一组：RMSNorm 后量化。256 个线程。
/// 缓冲区：0 state（[token][n]），1 范数权重，2 码（f32，[token][width]），3 每块码之和，
/// 4 每块还原系数，5 参数 [n, eps 的位, block_shift, width]。n ≤ 2048。
#[unsafe(no_mangle)]
pub extern "C" fn norm_rows() {
    let (state, weight, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<5>);
    let values = Values {};
    let local = local_id(0);
    let token = group_id(1);
    let (n, epsilon, shift, width) = (
        params.get(0),
        from_bits(params.get(1)),
        params.get(2),
        params.get(3),
    );
    let mut index = local;
    while index < n {
        values.set(padded(index), state.get(token * n + index));
        index += 256;
    }
    barrier();
    let scale = 1.0 / sqrt(sum_squares(values, Lanes {}, n) / n as f32 + epsilon);
    let mut index = local;
    while index < n {
        let at = padded(index);
        values.set(at, values.get(at) * scale * weight.get(index));
        index += 256;
    }
    barrier();
    let outputs = (F32Buffer::<2>, F32Buffer::<3>, F32Buffer::<4>);
    quantize_rows(256, token, 0, n, width, shift, outputs);
}

/// 组 (64 个元素, token)：SwiGLU（silu(gate) × up）后量化。64 个线程。
/// 缓冲区：0 gate_up（[token][2 × n]：前 n 个为 gate，后 n 个为 up），2 码，3 每块码之和，
/// 4 每块还原系数，5 参数 [n, 未用, block_shift, width]。
#[unsafe(no_mangle)]
pub extern "C" fn swiglu_rows() {
    let (gate_up, params) = (F32Buffer::<0>, U32Buffer::<5>);
    let values = Values {};
    let local = local_id(0);
    let (first, token) = (group_id(0) * 64, group_id(1));
    let (n, shift, width) = (params.get(0), params.get(2), params.get(3));
    let element = first + local;
    let row = token * 2 * n;
    let value = if element < n {
        silu(gate_up.get(row + element)) * gate_up.get(row + n + element)
    } else {
        0.0
    };
    values.set(padded(local), value);
    barrier();
    let count = if first + 64 < n { 64 } else { n - first };
    let outputs = (F32Buffer::<2>, F32Buffer::<3>, F32Buffer::<4>);
    quantize_rows(64, token, first, count, width, shift, outputs);
}

/// 组 (Q 头, token)：合并注意力各段（CPU `merge_partial` 按段的顺序，再 `finish_partial`）后量化。
/// 128 个线程。缓冲区：0 partials（[token][段][头][最大值, 权重之和, head_dim 维]），1 step，
/// 2 码，3 每块码之和，4 每块还原系数，5 参数 [heads, head_dim, block_shift, width（q_dim）, 段数]。
/// head_dim ≤ 256，且是块长的倍数。
#[unsafe(no_mangle)]
pub extern "C" fn finish_rows() {
    let (partials, step, params) = (F32Buffer::<0>, U32Buffer::<1>, U32Buffer::<5>);
    let values = Values {};
    let local = local_id(0);
    let (head, token) = (group_id(0), group_id(1));
    let (heads, head_dim, shift) = (params.get(0), params.get(1), params.get(2));
    let (width, chunks) = (params.get(3), params.get(4));
    let count = step.get(0) + token + 1;
    let used = (count + CHUNK - 1) / CHUNK;
    let span = head_dim + 2;
    let base = token * chunks * heads * span;
    let mut d = local;
    while d < head_dim {
        let slot = base + head * span;
        let mut state_max = partials.get(slot);
        let mut state_total = partials.get(slot + 1);
        let mut value = partials.get(slot + 2 + d);
        let mut chunk = 1u32;
        while chunk < used {
            let slot = base + (chunk * heads + head) * span;
            let partial_max = partials.get(slot);
            let maximum = max(state_max, partial_max);
            let old = attention_weight(state_max - maximum);
            let new = attention_weight(partial_max - maximum);
            state_max = maximum;
            state_total = state_total * old + partials.get(slot + 1) * new;
            value = value * old + partials.get(slot + 2 + d) * new;
            chunk += 1;
        }
        values.set(padded(d), value / state_total);
        d += 128;
    }
    barrier();
    let outputs = (F32Buffer::<2>, F32Buffer::<3>, F32Buffer::<4>);
    quantize_rows(128, token, head * head_dim, head_dim, width, shift, outputs);
}

/// 一次处理的 token 数。
const TOKENS: u32 = 16;

/// u32 中第 shift 位起的无符号字节转成 f32。
#[inline(always)]
fn byte(word: u32, shift: u32) -> f32 {
    ((word >> shift) & 0xff) as f32
}

/// GEMM 中暂存的激活：一块（最多 64 个码）× 16 个 token（[token][块内位置]），以及这 16 个 token
/// 这一块的码之和与还原系数。
type TileValues = SharedF32<5, 1024>;
type TileSums = SharedF32<6, 16>;
type TileScales = SharedF32<7, 16>;

/// 4 个 u32（16 个无符号字节）与共享内存中 16 个 f32 的点积，结果是整数，在 f32 中精确。
#[inline(always)]
fn dot16(w: (u32, u32, u32, u32), first: u32) -> f32 {
    let tile = TileValues {};
    byte(w.0, 0) * tile.get(first)
        + byte(w.0, 8) * tile.get(first + 1)
        + byte(w.0, 16) * tile.get(first + 2)
        + byte(w.0, 24) * tile.get(first + 3)
        + byte(w.1, 0) * tile.get(first + 4)
        + byte(w.1, 8) * tile.get(first + 5)
        + byte(w.1, 16) * tile.get(first + 6)
        + byte(w.1, 24) * tile.get(first + 7)
        + byte(w.2, 0) * tile.get(first + 8)
        + byte(w.2, 8) * tile.get(first + 9)
        + byte(w.2, 16) * tile.get(first + 10)
        + byte(w.2, 24) * tile.get(first + 11)
        + byte(w.3, 0) * tile.get(first + 12)
        + byte(w.3, 8) * tile.get(first + 13)
        + byte(w.3, 16) * tile.get(first + 14)
        + byte(w.3, 24) * tile.get(first + 15)
}

/// 多个 token 的 INT8 矩阵乘（CPU `Q8Matrix::row_scalar`，每个 token 逐位相同）。组 (64 行, 16 个
/// token)，每组 64 个线程，每个线程一行、16 个 token：每块先由 64 个线程把 16 个 token 的激活读进
/// 共享内存，每个线程读一次自己那一行这一块的权重，依次与 16 个 token 求点积（从共享内存广播读取），
/// 再按块的顺序累加。
///
/// 权重布局：每 64 行一组，第 g 组第 b 块第 k 个 16 字节的 64 行连续存放，位于
/// ((g × blocks + b) × VECTORS + k) × 64 + 行；还原系数为 [组][块][行]。码为 code + 128。
/// MODE：0 写出（参数 2 非零时加偏置），1 加到输出上（残差）。
/// 缓冲区：0 码（u32x4），1 还原系数，2 激活码（f32），3 每块码之和，4 每块还原系数，
/// 5 输出，6 偏置，7 参数 [rows, blocks, 偏置, tokens, width（激活补齐后的长度）, 输出每行的长度,
/// 输出末尾空位的下标]。
#[inline(always)]
fn gemm<const VECTORS: u32, const MODE: u32>() {
    let (weights, params) = (U32x4Buffer::<0>, U32Buffer::<7>);
    let (descales, values, sums, scales) = (
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        F32Buffer::<4>,
    );
    let (tile_values, tile_sums, tile_scales) = (TileValues {}, TileSums {}, TileScales {});
    let (rows, blocks, bias) = (params.get(0), params.get(1), params.get(2));
    let (tokens, width, stride) = (params.get(3), params.get(4), params.get(5));
    let (group, row) = (group_id(0), local_id(0));
    let first_token = group_id(1) * TOKENS;
    let last_token = tokens - 1;
    let block_length = VECTORS * 16;
    let mut t0 = 0.0f32;
    let mut t1 = 0.0f32;
    let mut t2 = 0.0f32;
    let mut t3 = 0.0f32;
    let mut t4 = 0.0f32;
    let mut t5 = 0.0f32;
    let mut t6 = 0.0f32;
    let mut t7 = 0.0f32;
    let mut t8 = 0.0f32;
    let mut t9 = 0.0f32;
    let mut t10 = 0.0f32;
    let mut t11 = 0.0f32;
    let mut t12 = 0.0f32;
    let mut t13 = 0.0f32;
    let mut t14 = 0.0f32;
    let mut t15 = 0.0f32;
    let mut block = 0u32;
    while block < blocks {
        let mut index = row;
        while index < TOKENS * block_length {
            let (i, offset) = (index / block_length, index % block_length);
            let token = min_u32(first_token + i, last_token);
            tile_values.set(
                i * 64 + offset,
                values.get(token * width + block * block_length + offset),
            );
            index += 64;
        }
        if row < TOKENS {
            let at = min_u32(first_token + row, last_token) * blocks + block;
            tile_sums.set(row, sums.get(at));
            tile_scales.set(row, scales.get(at));
        }
        barrier();
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut d7 = 0.0f32;
        let mut d8 = 0.0f32;
        let mut d9 = 0.0f32;
        let mut d10 = 0.0f32;
        let mut d11 = 0.0f32;
        let mut d12 = 0.0f32;
        let mut d13 = 0.0f32;
        let mut d14 = 0.0f32;
        let mut d15 = 0.0f32;
        let mut part = 0u32;
        while part < VECTORS {
            let unit = ((group * blocks + block) * VECTORS + part) * 64 + row;
            let w = (
                weights.get::<0>(unit),
                weights.get::<1>(unit),
                weights.get::<2>(unit),
                weights.get::<3>(unit),
            );
            d0 += dot16(w, part * 16);
            d1 += dot16(w, 64 + part * 16);
            d2 += dot16(w, 128 + part * 16);
            d3 += dot16(w, 192 + part * 16);
            d4 += dot16(w, 256 + part * 16);
            d5 += dot16(w, 320 + part * 16);
            d6 += dot16(w, 384 + part * 16);
            d7 += dot16(w, 448 + part * 16);
            d8 += dot16(w, 512 + part * 16);
            d9 += dot16(w, 576 + part * 16);
            d10 += dot16(w, 640 + part * 16);
            d11 += dot16(w, 704 + part * 16);
            d12 += dot16(w, 768 + part * 16);
            d13 += dot16(w, 832 + part * 16);
            d14 += dot16(w, 896 + part * 16);
            d15 += dot16(w, 960 + part * 16);
            part += 1;
        }
        // 精确的整数点积 = Σ(w + 128)·a − 128·Σa；按块的顺序累加 点积 × (权重系数 × 激活系数)。
        let descale = descales.get((group * blocks + block) * 64 + row);
        t0 += (d0 - 128.0 * tile_sums.get(0)) * (descale * tile_scales.get(0));
        t1 += (d1 - 128.0 * tile_sums.get(1)) * (descale * tile_scales.get(1));
        t2 += (d2 - 128.0 * tile_sums.get(2)) * (descale * tile_scales.get(2));
        t3 += (d3 - 128.0 * tile_sums.get(3)) * (descale * tile_scales.get(3));
        t4 += (d4 - 128.0 * tile_sums.get(4)) * (descale * tile_scales.get(4));
        t5 += (d5 - 128.0 * tile_sums.get(5)) * (descale * tile_scales.get(5));
        t6 += (d6 - 128.0 * tile_sums.get(6)) * (descale * tile_scales.get(6));
        t7 += (d7 - 128.0 * tile_sums.get(7)) * (descale * tile_scales.get(7));
        t8 += (d8 - 128.0 * tile_sums.get(8)) * (descale * tile_scales.get(8));
        t9 += (d9 - 128.0 * tile_sums.get(9)) * (descale * tile_scales.get(9));
        t10 += (d10 - 128.0 * tile_sums.get(10)) * (descale * tile_scales.get(10));
        t11 += (d11 - 128.0 * tile_sums.get(11)) * (descale * tile_scales.get(11));
        t12 += (d12 - 128.0 * tile_sums.get(12)) * (descale * tile_scales.get(12));
        t13 += (d13 - 128.0 * tile_sums.get(13)) * (descale * tile_scales.get(13));
        t14 += (d14 - 128.0 * tile_sums.get(14)) * (descale * tile_scales.get(14));
        t15 += (d15 - 128.0 * tile_sums.get(15)) * (descale * tile_scales.get(15));
        barrier();
        block += 1;
    }
    // 不按条件写：超出 rows 或 tokens 的结果写到输出末尾的一个空位（参数 6）。
    let target = group * 64 + row;
    let output = F32Buffer::<5>;
    let spare = params.get(6);
    let bias_value = F32Buffer::<6>.get(min_u32(target, rows - 1));
    let token = first_token;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t0
    } else if bias != 0 {
        t0 + bias_value
    } else {
        t0
    };
    output.set(at, value);
    let token = first_token + 1;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t1
    } else if bias != 0 {
        t1 + bias_value
    } else {
        t1
    };
    output.set(at, value);
    let token = first_token + 2;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t2
    } else if bias != 0 {
        t2 + bias_value
    } else {
        t2
    };
    output.set(at, value);
    let token = first_token + 3;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t3
    } else if bias != 0 {
        t3 + bias_value
    } else {
        t3
    };
    output.set(at, value);
    let token = first_token + 4;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t4
    } else if bias != 0 {
        t4 + bias_value
    } else {
        t4
    };
    output.set(at, value);
    let token = first_token + 5;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t5
    } else if bias != 0 {
        t5 + bias_value
    } else {
        t5
    };
    output.set(at, value);
    let token = first_token + 6;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t6
    } else if bias != 0 {
        t6 + bias_value
    } else {
        t6
    };
    output.set(at, value);
    let token = first_token + 7;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t7
    } else if bias != 0 {
        t7 + bias_value
    } else {
        t7
    };
    output.set(at, value);
    let token = first_token + 8;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t8
    } else if bias != 0 {
        t8 + bias_value
    } else {
        t8
    };
    output.set(at, value);
    let token = first_token + 9;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t9
    } else if bias != 0 {
        t9 + bias_value
    } else {
        t9
    };
    output.set(at, value);
    let token = first_token + 10;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t10
    } else if bias != 0 {
        t10 + bias_value
    } else {
        t10
    };
    output.set(at, value);
    let token = first_token + 11;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t11
    } else if bias != 0 {
        t11 + bias_value
    } else {
        t11
    };
    output.set(at, value);
    let token = first_token + 12;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t12
    } else if bias != 0 {
        t12 + bias_value
    } else {
        t12
    };
    output.set(at, value);
    let token = first_token + 13;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t13
    } else if bias != 0 {
        t13 + bias_value
    } else {
        t13
    };
    output.set(at, value);
    let token = first_token + 14;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t14
    } else if bias != 0 {
        t14 + bias_value
    } else {
        t14
    };
    output.set(at, value);
    let token = first_token + 15;
    let at = if (token < tokens) & (target < rows) {
        token * stride + target
    } else {
        spare
    };
    let value = if MODE == 1 {
        output.get(at) + t15
    } else if bias != 0 {
        t15 + bias_value
    } else {
        t15
    };
    output.set(at, value);
}

/// 块长 64，写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64() {
    gemm::<4, 0>();
}

/// 块长 64，加到输出上。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64_add() {
    gemm::<4, 1>();
}

/// 块长 32，写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32() {
    gemm::<2, 0>();
}

/// 块长 32，加到输出上。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32_add() {
    gemm::<2, 1>();
}
