//! prefill：一次处理多个 token。每个 token 的运算与 decode 完全相同（逐位一致），只是一个权重块
//! 读进来后用于多个 token，读权重的次数少得多。
//!
//! 激活的格式（每个 token 一行）：码以 f32 存放（[-127, 127] 的整数），每块一个码之和与一个还原系数。
//! 权重为“每个线程一行”的布局（见 [`gemm`]），码以 code + 128 的无符号字节存放：
//! Σ (w + 128) × a 的每个部分和都是绝对值小于 2^24 的整数，在 f32 中精确，与求和顺序无关；
//! 减去 128 × Σa 就是 CPU 的整数点积，之后的缩放与按块累加的顺序与 CPU 相同。

use crate::gpu::{
    F32Buffer, SharedF32, SharedU32, U32Buffer, U32x4Buffer, barrier, dot4_i8, from_bits, group_id,
    local_id, sqrt, to_i32,
};
use crate::llm::{
    CHUNK, Lanes, MIN_PEAK, attention_weight, min_u32, not_finite, padded, sum_squares,
};
use crate::math::{abs, max, min, round_away, silu};

/// 量化时用的共享内存：暂存的激活（下标经 [`padded`]）、每 16 个元素的峰值、每块的系数与码。
/// 各内核按自己最多处理的元素个数声明长度：共享内存占得越多，同时驻留的组越少。
/// 组 (64 个元素, token) 的 swiglu_rows 若按整行声明（约 17 KB），量化反而比之后的 GEMM 还慢。
type Values<const SIZE: u32> = SharedF32<0, SIZE>;
type Peaks<const SIZE: u32> = SharedF32<2, SIZE>;
type BlockScales<const SIZE: u32> = SharedF32<3, SIZE>;
type Codes<const SIZE: u32> = SharedF32<4, SIZE>;

/// 每个 token 一行（norm_rows）：n ≤ 2048（与 decode 的限制相同）。
const ROW: (u32, u32, u32, u32) = (2176, 128, 64, 2048);
/// swiglu_rows 的一组：64 个元素，块长 32 或 64。
const SWIGLU: (u32, u32, u32, u32) = (68, 4, 2, 64);
/// finish_rows 的一组：一个头，head_dim ≤ 256。
const HEAD: (u32, u32, u32, u32) = (272, 16, 8, 256);

/// 把共享内存 Values 中的 count 个值（元素位置 offset..offset + count，offset 是块长的倍数）按块
/// 量化（CPU `Activation8::quantize`），写出第 token 个 token 的码（f32）、每块码之和与还原系数。
/// width 为整个激活补齐到整块的长度；这一段补齐到整块，超出 count 的码为零。组内所有线程都要调用。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn quantize_rows<const VALUES: u32, const PEAKS: u32, const SCALES: u32, const CODES: u32>(
    threads: u32,
    token: u32,
    offset: u32,
    count: u32,
    width: u32,
    shift: u32,
    outputs: (F32Buffer<2>, F32Buffer<3>, F32Buffer<4>),
) {
    let (values_out, sums_out, scales_out) = outputs;
    let (values, peaks) = (Values::<VALUES> {}, Peaks::<PEAKS> {});
    let (block_scales, codes) = (BlockScales::<SCALES> {}, Codes::<CODES> {});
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
    let values = Values::<{ ROW.0 }> {};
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
    quantize_rows::<{ ROW.0 }, { ROW.1 }, { ROW.2 }, { ROW.3 }>(
        256, token, 0, n, width, shift, outputs,
    );
}

/// 组 (64 个元素, token)：SwiGLU（silu(gate) × up）后量化。64 个线程。
/// 缓冲区：0 gate_up（[token][2 × n]：前 n 个为 gate，后 n 个为 up），2 码，3 每块码之和，
/// 4 每块还原系数，5 参数 [n, 未用, block_shift, width]。
#[unsafe(no_mangle)]
pub extern "C" fn swiglu_rows() {
    let (gate_up, params) = (F32Buffer::<0>, U32Buffer::<5>);
    let values = Values::<{ SWIGLU.0 }> {};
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
    quantize_rows::<{ SWIGLU.0 }, { SWIGLU.1 }, { SWIGLU.2 }, { SWIGLU.3 }>(
        64, token, first, count, width, shift, outputs,
    );
}

/// 组 (64 个元素, token)：把一行 f32 激活直接按块量化（CPU `Activation8::quantize`），
/// 写出码（f32，[token][width]）、每块码之和与每块还原系数。64 个线程，支持任意列宽 `n` 与块长 32／64。
/// 缓冲区：0 输入（[token][n]），1 未使用，2 码（f32），3 每块码之和，4 每块还原系数，
/// 5 参数 [n, 0, block_shift, width]。
#[unsafe(no_mangle)]
pub extern "C" fn quantize_rows_q8() {
    let (input, params) = (F32Buffer::<0>, U32Buffer::<5>);
    let values = Values::<{ SWIGLU.0 }> {};
    let local = local_id(0);
    let (first, token) = (group_id(0) * 64, group_id(1));
    let (n, shift, width) = (params.get(0), params.get(2), params.get(3));
    let element = first + local;
    let value = if element < n {
        input.get(token * n + element)
    } else {
        0.0
    };
    values.set(padded(local), value);
    barrier();
    let count = if first + 64 < n { 64 } else { n - first };
    let outputs = (F32Buffer::<2>, F32Buffer::<3>, F32Buffer::<4>);
    quantize_rows::<{ SWIGLU.0 }, { SWIGLU.1 }, { SWIGLU.2 }, { SWIGLU.3 }>(
        64, token, first, count, width, shift, outputs,
    );
}

/// 组 (Q 头, token)：合并注意力各段（CPU `merge_partial` 按段的顺序，再 `finish_partial`）后量化。
/// 128 个线程。缓冲区：0 partials（[token][段][头][最大值, 权重之和, head_dim 维]），1 step，
/// 2 码，3 每块码之和，4 每块还原系数，5 参数 [heads, head_dim, block_shift, width（q_dim）, 段数]。
/// head_dim ≤ 256，且是块长的倍数。
#[unsafe(no_mangle)]
pub extern "C" fn finish_rows() {
    let (partials, step, params) = (F32Buffer::<0>, U32Buffer::<1>, U32Buffer::<5>);
    let values = Values::<{ HEAD.0 }> {};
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
    let offset = head * head_dim;
    quantize_rows::<{ HEAD.0 }, { HEAD.1 }, { HEAD.2 }, { HEAD.3 }>(
        128, token, offset, head_dim, width, shift, outputs,
    );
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

/// 整数点积指令的 GEMM 中暂存的激活：16 个 token × 一块的码，每 4 个码一个 u32（[token][字]）。
type TilePacked = SharedU32<8, 256>;

/// 4 个 u32（16 个有符号字节）与共享内存中 4 个 u32 的整数点积。
#[inline(always)]
fn dot16_packed(w: (u32, u32, u32, u32), first: u32) -> i32 {
    let tile = TilePacked {};
    dot4_i8(w.0, tile.get(first))
        + dot4_i8(w.1, tile.get(first + 1))
        + dot4_i8(w.2, tile.get(first + 2))
        + dot4_i8(w.3, tile.get(first + 3))
}

/// 激活码（f32 的整数）的低 8 位。
#[inline(always)]
fn packed_code(value: f32) -> u32 {
    (to_i32(value) as u32) & 0xff
}

/// GEMM 的一个线程写出结果的位置。
#[derive(Clone, Copy)]
struct Output {
    target: u32,
    rows: u32,
    first_token: u32,
    tokens: u32,
    stride: u32,
    spare: u32,
    bias: u32,
    bias_value: f32,
}

impl Output {
    /// 不按条件写：超出 rows 或 tokens 的结果写到输出末尾的一个空位。
    #[inline(always)]
    fn store<const MODE: u32>(self, offset: u32, total: f32) {
        let output = F32Buffer::<5>;
        let token = self.first_token + offset;
        let at = if (token < self.tokens) & (self.target < self.rows) {
            token * self.stride + self.target
        } else {
            self.spare
        };
        let value = if MODE == 1 {
            output.get(at) + total
        } else if self.bias != 0 {
            total + self.bias_value
        } else {
            total
        };
        output.set(at, value);
    }
}

/// 用整数点积指令的 [`gemm`]：缓冲区、参数与权重布局相同（不读每块码之和）。激活读进共享内存时
/// 每 4 个码打包成一个 u32；权重码减去 128（最高位取反）还原成有符号字节，点积是精确的整数，
/// 之后的缩放与按块累加的顺序与 [`gemm`] 相同。
#[inline(always)]
fn gemm_dot<const VECTORS: u32, const MODE: u32>() {
    const SIGN: u32 = 0x8080_8080;
    let (weights, params) = (U32x4Buffer::<0>, U32Buffer::<7>);
    let (descales, values, scales) = (F32Buffer::<1>, F32Buffer::<2>, F32Buffer::<4>);
    let (tile, tile_scales) = (TilePacked {}, TileScales {});
    let (rows, blocks, bias) = (params.get(0), params.get(1), params.get(2));
    let (tokens, width, stride) = (params.get(3), params.get(4), params.get(5));
    let (group, row) = (group_id(0), local_id(0));
    let first_token = group_id(1) * TOKENS;
    let last_token = tokens - 1;
    let block_length = VECTORS * 16;
    let words = VECTORS * 4;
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
        while index < TOKENS * words {
            let (i, word) = (index / words, index % words);
            let token = min_u32(first_token + i, last_token);
            let at = token * width + block * block_length + word * 4;
            tile.set(
                i * 16 + word,
                packed_code(values.get(at))
                    | (packed_code(values.get(at + 1)) << 8)
                    | (packed_code(values.get(at + 2)) << 16)
                    | (packed_code(values.get(at + 3)) << 24),
            );
            index += 64;
        }
        if row < TOKENS {
            let at = min_u32(first_token + row, last_token) * blocks + block;
            tile_scales.set(row, scales.get(at));
        }
        barrier();
        let mut d0 = 0i32;
        let mut d1 = 0i32;
        let mut d2 = 0i32;
        let mut d3 = 0i32;
        let mut d4 = 0i32;
        let mut d5 = 0i32;
        let mut d6 = 0i32;
        let mut d7 = 0i32;
        let mut d8 = 0i32;
        let mut d9 = 0i32;
        let mut d10 = 0i32;
        let mut d11 = 0i32;
        let mut d12 = 0i32;
        let mut d13 = 0i32;
        let mut d14 = 0i32;
        let mut d15 = 0i32;
        let mut part = 0u32;
        while part < VECTORS {
            let unit = ((group * blocks + block) * VECTORS + part) * 64 + row;
            let w = (
                weights.get::<0>(unit) ^ SIGN,
                weights.get::<1>(unit) ^ SIGN,
                weights.get::<2>(unit) ^ SIGN,
                weights.get::<3>(unit) ^ SIGN,
            );
            d0 += dot16_packed(w, part * 4);
            d1 += dot16_packed(w, 16 + part * 4);
            d2 += dot16_packed(w, 32 + part * 4);
            d3 += dot16_packed(w, 48 + part * 4);
            d4 += dot16_packed(w, 64 + part * 4);
            d5 += dot16_packed(w, 80 + part * 4);
            d6 += dot16_packed(w, 96 + part * 4);
            d7 += dot16_packed(w, 112 + part * 4);
            d8 += dot16_packed(w, 128 + part * 4);
            d9 += dot16_packed(w, 144 + part * 4);
            d10 += dot16_packed(w, 160 + part * 4);
            d11 += dot16_packed(w, 176 + part * 4);
            d12 += dot16_packed(w, 192 + part * 4);
            d13 += dot16_packed(w, 208 + part * 4);
            d14 += dot16_packed(w, 224 + part * 4);
            d15 += dot16_packed(w, 240 + part * 4);
            part += 1;
        }
        let descale = descales.get((group * blocks + block) * 64 + row);
        t0 += d0 as f32 * (descale * tile_scales.get(0));
        t1 += d1 as f32 * (descale * tile_scales.get(1));
        t2 += d2 as f32 * (descale * tile_scales.get(2));
        t3 += d3 as f32 * (descale * tile_scales.get(3));
        t4 += d4 as f32 * (descale * tile_scales.get(4));
        t5 += d5 as f32 * (descale * tile_scales.get(5));
        t6 += d6 as f32 * (descale * tile_scales.get(6));
        t7 += d7 as f32 * (descale * tile_scales.get(7));
        t8 += d8 as f32 * (descale * tile_scales.get(8));
        t9 += d9 as f32 * (descale * tile_scales.get(9));
        t10 += d10 as f32 * (descale * tile_scales.get(10));
        t11 += d11 as f32 * (descale * tile_scales.get(11));
        t12 += d12 as f32 * (descale * tile_scales.get(12));
        t13 += d13 as f32 * (descale * tile_scales.get(13));
        t14 += d14 as f32 * (descale * tile_scales.get(14));
        t15 += d15 as f32 * (descale * tile_scales.get(15));
        barrier();
        block += 1;
    }
    let target = group * 64 + row;
    let out = Output {
        target,
        rows,
        first_token,
        tokens,
        stride,
        spare: params.get(6),
        bias,
        bias_value: F32Buffer::<6>.get(min_u32(target, rows - 1)),
    };
    out.store::<MODE>(0, t0);
    out.store::<MODE>(1, t1);
    out.store::<MODE>(2, t2);
    out.store::<MODE>(3, t3);
    out.store::<MODE>(4, t4);
    out.store::<MODE>(5, t5);
    out.store::<MODE>(6, t6);
    out.store::<MODE>(7, t7);
    out.store::<MODE>(8, t8);
    out.store::<MODE>(9, t9);
    out.store::<MODE>(10, t10);
    out.store::<MODE>(11, t11);
    out.store::<MODE>(12, t12);
    out.store::<MODE>(13, t13);
    out.store::<MODE>(14, t14);
    out.store::<MODE>(15, t15);
}

/// 用整数点积指令的 [`gemm64`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64_dot() {
    gemm_dot::<4, 0>();
}

/// 用整数点积指令的 [`gemm64_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64_add_dot() {
    gemm_dot::<4, 1>();
}

/// 用整数点积指令的 [`gemm32`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32_dot() {
    gemm_dot::<2, 0>();
}

/// 用整数点积指令的 [`gemm32_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32_add_dot() {
    gemm_dot::<2, 1>();
}

// ---------------------------------------------------------------------------------------------
// 4×4 寄存器分块 32-token INT8 Prefill GEMM（每组 128 线程 = 16 行组 × 8 token 组，4× 更少 SMEM 读取）

const TOKENS32: u32 = 32;
const TILE32_STRIDE: u32 = 17; // 步长 17（奇数）消除跨 half-warp bank 冲突
type TilePacked32 = SharedU32<9, 544>; // 32 tokens * 17 u32 (~2.1 KB)
type TileScales32 = SharedF32<10, 32>; // 32 tokens (128 B)

/// 64 行 × 32 token、每线程 4 行 × 4 token 寄存器分块的整数点积 GEMM（0-ULP 逐位一致）。
/// 仅需 ~2.2 KB 共享内存与 32 个累加器寄存器，保持满占用且激活 SMEM 读取量降为 `gemm_dot` 的 1/4。
#[inline(always)]
fn gemm_dot_32<const VECTORS: u32, const MODE: u32>() {
    const SIGN: u32 = 0x8080_8080;
    let (weights, values, params) = (U32x4Buffer::<0>, U32x4Buffer::<2>, U32Buffer::<7>);
    let (descales, scales) = (F32Buffer::<1>, F32Buffer::<4>);
    let (tile_a, tile_scales) = (TilePacked32 {}, TileScales32 {});
    let (rows, blocks, bias) = (params.get(0), params.get(1), params.get(2));
    let (tokens, width, stride) = (params.get(3), params.get(4), params.get(5));
    let (group, local) = (group_id(0), local_id(0));
    let r_base = local & 15;
    let t_quad = local >> 4;
    let block_first_token = group_id(1) * TOKENS32;
    let last_token = tokens - 1;
    let block_length = VECTORS * 16;
    let words = VECTORS * 4;

    // 4 行 × 4 token 累加器（共 16 个 f32，与 gemm_dot 寄存器占用相同）
    let (mut t00, mut t01, mut t02, mut t03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut t10, mut t11, mut t12, mut t13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut t20, mut t21, mut t22, mut t23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut t30, mut t31, mut t32, mut t33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let s_base = t_quad * 4;
    let a_row0 = s_base * TILE32_STRIDE;
    let a_row1 = a_row0 + TILE32_STRIDE;
    let a_row2 = a_row1 + TILE32_STRIDE;
    let a_row3 = a_row2 + TILE32_STRIDE;

    let mut block = 0u32;
    while block < blocks {
        let mut index = local;
        while index < TOKENS32 * words {
            let (i, word) = (index / words, index % words);
            let token = min_u32(block_first_token + i, last_token);
            let unit = (token * width + block * block_length) / 4 + word;
            tile_a.set(
                i * TILE32_STRIDE + word,
                packed_code(from_bits(values.get::<0>(unit)))
                    | (packed_code(from_bits(values.get::<1>(unit))) << 8)
                    | (packed_code(from_bits(values.get::<2>(unit))) << 16)
                    | (packed_code(from_bits(values.get::<3>(unit))) << 24),
            );
            index += 128;
        }
        if local < TOKENS32 {
            let at = min_u32(block_first_token + local, last_token) * blocks + block;
            tile_scales.set(local, scales.get(at));
        }
        barrier();

        let (mut d00, mut d01, mut d02, mut d03) = (0i32, 0i32, 0i32, 0i32);
        let (mut d10, mut d11, mut d12, mut d13) = (0i32, 0i32, 0i32, 0i32);
        let (mut d20, mut d21, mut d22, mut d23) = (0i32, 0i32, 0i32, 0i32);
        let (mut d30, mut d31, mut d32, mut d33) = (0i32, 0i32, 0i32, 0i32);

        let mut part = 0u32;
        while part < VECTORS {
            let p4 = part * 4;
            let (a00, a01, a02, a03) = (
                tile_a.get(a_row0 + p4),
                tile_a.get(a_row0 + p4 + 1),
                tile_a.get(a_row0 + p4 + 2),
                tile_a.get(a_row0 + p4 + 3),
            );
            let (a10, a11, a12, a13) = (
                tile_a.get(a_row1 + p4),
                tile_a.get(a_row1 + p4 + 1),
                tile_a.get(a_row1 + p4 + 2),
                tile_a.get(a_row1 + p4 + 3),
            );
            let (a20, a21, a22, a23) = (
                tile_a.get(a_row2 + p4),
                tile_a.get(a_row2 + p4 + 1),
                tile_a.get(a_row2 + p4 + 2),
                tile_a.get(a_row2 + p4 + 3),
            );
            let (a30, a31, a32, a33) = (
                tile_a.get(a_row3 + p4),
                tile_a.get(a_row3 + p4 + 1),
                tile_a.get(a_row3 + p4 + 2),
                tile_a.get(a_row3 + p4 + 3),
            );

            let base_unit = ((group * blocks + block) * VECTORS + part) * 64 + r_base;

            let (w0, w1, w2, w3) = (
                weights.get::<0>(base_unit) ^ SIGN,
                weights.get::<1>(base_unit) ^ SIGN,
                weights.get::<2>(base_unit) ^ SIGN,
                weights.get::<3>(base_unit) ^ SIGN,
            );
            d00 += dot4_i8(w0, a00) + dot4_i8(w1, a01) + dot4_i8(w2, a02) + dot4_i8(w3, a03);
            d01 += dot4_i8(w0, a10) + dot4_i8(w1, a11) + dot4_i8(w2, a12) + dot4_i8(w3, a13);
            d02 += dot4_i8(w0, a20) + dot4_i8(w1, a21) + dot4_i8(w2, a22) + dot4_i8(w3, a23);
            d03 += dot4_i8(w0, a30) + dot4_i8(w1, a31) + dot4_i8(w2, a32) + dot4_i8(w3, a33);

            let u1 = base_unit + 16;
            let (w0, w1, w2, w3) = (
                weights.get::<0>(u1) ^ SIGN,
                weights.get::<1>(u1) ^ SIGN,
                weights.get::<2>(u1) ^ SIGN,
                weights.get::<3>(u1) ^ SIGN,
            );
            d10 += dot4_i8(w0, a00) + dot4_i8(w1, a01) + dot4_i8(w2, a02) + dot4_i8(w3, a03);
            d11 += dot4_i8(w0, a10) + dot4_i8(w1, a11) + dot4_i8(w2, a12) + dot4_i8(w3, a13);
            d12 += dot4_i8(w0, a20) + dot4_i8(w1, a21) + dot4_i8(w2, a22) + dot4_i8(w3, a23);
            d13 += dot4_i8(w0, a30) + dot4_i8(w1, a31) + dot4_i8(w2, a32) + dot4_i8(w3, a33);

            let u2 = base_unit + 32;
            let (w0, w1, w2, w3) = (
                weights.get::<0>(u2) ^ SIGN,
                weights.get::<1>(u2) ^ SIGN,
                weights.get::<2>(u2) ^ SIGN,
                weights.get::<3>(u2) ^ SIGN,
            );
            d20 += dot4_i8(w0, a00) + dot4_i8(w1, a01) + dot4_i8(w2, a02) + dot4_i8(w3, a03);
            d21 += dot4_i8(w0, a10) + dot4_i8(w1, a11) + dot4_i8(w2, a12) + dot4_i8(w3, a13);
            d22 += dot4_i8(w0, a20) + dot4_i8(w1, a21) + dot4_i8(w2, a22) + dot4_i8(w3, a23);
            d23 += dot4_i8(w0, a30) + dot4_i8(w1, a31) + dot4_i8(w2, a32) + dot4_i8(w3, a33);

            let u3 = base_unit + 48;
            let (w0, w1, w2, w3) = (
                weights.get::<0>(u3) ^ SIGN,
                weights.get::<1>(u3) ^ SIGN,
                weights.get::<2>(u3) ^ SIGN,
                weights.get::<3>(u3) ^ SIGN,
            );
            d30 += dot4_i8(w0, a00) + dot4_i8(w1, a01) + dot4_i8(w2, a02) + dot4_i8(w3, a03);
            d31 += dot4_i8(w0, a10) + dot4_i8(w1, a11) + dot4_i8(w2, a12) + dot4_i8(w3, a13);
            d32 += dot4_i8(w0, a20) + dot4_i8(w1, a21) + dot4_i8(w2, a22) + dot4_i8(w3, a23);
            d33 += dot4_i8(w0, a30) + dot4_i8(w1, a31) + dot4_i8(w2, a32) + dot4_i8(w3, a33);

            part += 1;
        }

        let (s0, s1, s2, s3) = (
            tile_scales.get(s_base),
            tile_scales.get(s_base + 1),
            tile_scales.get(s_base + 2),
            tile_scales.get(s_base + 3),
        );
        let desc_base = (group * blocks + block) * 64 + r_base;
        let desc0 = descales.get(desc_base);
        t00 += d00 as f32 * (desc0 * s0);
        t01 += d01 as f32 * (desc0 * s1);
        t02 += d02 as f32 * (desc0 * s2);
        t03 += d03 as f32 * (desc0 * s3);

        let desc1 = descales.get(desc_base + 16);
        t10 += d10 as f32 * (desc1 * s0);
        t11 += d11 as f32 * (desc1 * s1);
        t12 += d12 as f32 * (desc1 * s2);
        t13 += d13 as f32 * (desc1 * s3);

        let desc2 = descales.get(desc_base + 32);
        t20 += d20 as f32 * (desc2 * s0);
        t21 += d21 as f32 * (desc2 * s1);
        t22 += d22 as f32 * (desc2 * s2);
        t23 += d23 as f32 * (desc2 * s3);

        let desc3 = descales.get(desc_base + 48);
        t30 += d30 as f32 * (desc3 * s0);
        t31 += d31 as f32 * (desc3 * s1);
        t32 += d32 as f32 * (desc3 * s2);
        t33 += d33 as f32 * (desc3 * s3);

        barrier();
        block += 1;
    }

    let first_tok = block_first_token + s_base;
    let spare = params.get(6);
    let r0 = group * 64 + r_base;
    let out0 = Output {
        target: r0,
        rows,
        first_token: first_tok,
        tokens,
        stride,
        spare,
        bias,
        bias_value: F32Buffer::<6>.get(min_u32(r0, rows - 1)),
    };
    out0.store::<MODE>(0, t00);
    out0.store::<MODE>(1, t01);
    out0.store::<MODE>(2, t02);
    out0.store::<MODE>(3, t03);

    let r1 = r0 + 16;
    let out1 = Output {
        target: r1,
        rows,
        first_token: first_tok,
        tokens,
        stride,
        spare,
        bias,
        bias_value: F32Buffer::<6>.get(min_u32(r1, rows - 1)),
    };
    out1.store::<MODE>(0, t10);
    out1.store::<MODE>(1, t11);
    out1.store::<MODE>(2, t12);
    out1.store::<MODE>(3, t13);

    let r2 = r0 + 32;
    let out2 = Output {
        target: r2,
        rows,
        first_token: first_tok,
        tokens,
        stride,
        spare,
        bias,
        bias_value: F32Buffer::<6>.get(min_u32(r2, rows - 1)),
    };
    out2.store::<MODE>(0, t20);
    out2.store::<MODE>(1, t21);
    out2.store::<MODE>(2, t22);
    out2.store::<MODE>(3, t23);

    let r3 = r0 + 48;
    let out3 = Output {
        target: r3,
        rows,
        first_token: first_tok,
        tokens,
        stride,
        spare,
        bias,
        bias_value: F32Buffer::<6>.get(min_u32(r3, rows - 1)),
    };
    out3.store::<MODE>(0, t30);
    out3.store::<MODE>(1, t31);
    out3.store::<MODE>(2, t32);
    out3.store::<MODE>(3, t33);
}

/// 4×4 寄存器分块 32-token `gemm64_dot`。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64_dot32() {
    gemm_dot_32::<4, 0>();
}

/// 4×4 寄存器分块 32-token `gemm64_add_dot`。
#[unsafe(no_mangle)]
pub extern "C" fn gemm64_add_dot32() {
    gemm_dot_32::<4, 1>();
}

/// 4×4 寄存器分块 32-token `gemm32_dot`。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32_dot32() {
    gemm_dot_32::<2, 0>();
}

/// 4×4 寄存器分块 32-token `gemm32_add_dot`。
#[unsafe(no_mangle)]
pub extern "C" fn gemm32_add_dot32() {
    gemm_dot_32::<2, 1>();
}
