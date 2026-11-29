//! f32 权重的矩阵乘：decode 的矩阵乘向量与 prefill 的矩阵乘，逐位复现 CPU 的 `dot_avx2`。
//!
//! CPU 每行 16 路：第 L 路依次累加第 16i + L 列的 输入 × 权重（先乘后加，不合并成乘加），
//! 第 k 路与第 k + 8 路相加后按 `sum_lanes` 合并，再按需加偏置。这里要求列数是 16 的倍数
//! （CPU 把不足 16 的余数最后依次累加，这里不支持）。
//!
//! 权重布局（主机端上传时改排）：每 16 行一组，组内按“步”（16 列）存放，每步 16 行 × 16 个 f32
//! 连续（1 KB）。第 row 行第 column 列的下标为
//! `((row / 16 × steps + column / 16) × 16 + row % 16) × 16 + column % 16`；
//! 行数补齐到 16 的倍数，补齐的行为零。每组 256 个线程：第 local 个线程负责组内
//! 第 local / 16 行的第 local % 16 路，每步 256 个线程读的正好是这一步连续的 1 KB。
//!
//! gate/up 按组交错：每组前 8 行是 gate 的 8 行，后 8 行是对应的 up 行，在同一组里算出 SwiGLU。

use crate::gpu::{F32Buffer, SharedF32, U32Buffer, barrier, group_id, local_id};
use crate::llm::{CHUNK, attention_weight, min_u32, sum_lanes};
use crate::math::{max, silu};

/// 每组的行数与线程数。
const ROWS: u32 = 16;
const THREADS: u32 = 256;

/// 每个线程一路的部分和（decode）。
type Lanes = SharedF32<0, 256>;
/// 每行的结果（SwiGLU 时 gate 与 up 配对用）。
type Totals = SharedF32<1, 16>;

/// 第 k 路与第 k + 8 路相加后按 `sum_lanes` 合并（CPU：low 与 high 相加后 `sum_lanes`）。
/// 第 l 路在共享内存的 first + l × stride。
#[inline(always)]
fn fold<const SLOT: u32, const SIZE: u32>(
    lanes: SharedF32<SLOT, SIZE>,
    first: u32,
    stride: u32,
) -> f32 {
    sum_lanes(
        lanes.get(first) + lanes.get(first + 8 * stride),
        lanes.get(first + stride) + lanes.get(first + 9 * stride),
        lanes.get(first + 2 * stride) + lanes.get(first + 10 * stride),
        lanes.get(first + 3 * stride) + lanes.get(first + 11 * stride),
        lanes.get(first + 4 * stride) + lanes.get(first + 12 * stride),
        lanes.get(first + 5 * stride) + lanes.get(first + 13 * stride),
        lanes.get(first + 6 * stride) + lanes.get(first + 14 * stride),
        lanes.get(first + 7 * stride) + lanes.get(first + 15 * stride),
    )
}

/// f32 权重 × f32 向量。每组 16 行（见模块说明），每个线程一路，每次先读 8 步再按顺序累加，
/// 让读取重叠；输入从显存读（同一路的 16 行读同样的地址，命中缓存）。
/// EPILOGUE：0 写出（参数 2 非零时加偏置），1 加到输出上（残差），2 SwiGLU（组内前 8 行为 gate、
/// 后 8 行为对应的 up，输出 silu(gate) × up，第 g 组写第 8g..8g + 8 个输出）。
/// 缓冲区：0 权重（f32），1 输入，2 输出，3 偏置，4 参数 [输出个数, 列数, 偏置]。
#[inline(always)]
fn matvec<const EPILOGUE: u32>() {
    let (weights, input, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<4>,
    );
    let lanes = Lanes {};
    let local = local_id(0);
    let group = group_id(0);
    let (outputs, columns, bias) = (params.get(0), params.get(1), params.get(2));
    let steps = columns / 16;
    let lane = local % 16;
    let base = group * steps * THREADS + local;
    let mut total = 0.0f32;
    let mut step = 0u32;
    while step + 8 <= steps {
        let (w0, w1, w2, w3) = (
            weights.get(base + step * THREADS),
            weights.get(base + (step + 1) * THREADS),
            weights.get(base + (step + 2) * THREADS),
            weights.get(base + (step + 3) * THREADS),
        );
        let (w4, w5, w6, w7) = (
            weights.get(base + (step + 4) * THREADS),
            weights.get(base + (step + 5) * THREADS),
            weights.get(base + (step + 6) * THREADS),
            weights.get(base + (step + 7) * THREADS),
        );
        let first = step * 16 + lane;
        let (x0, x1, x2, x3) = (
            input.get(first),
            input.get(first + 16),
            input.get(first + 32),
            input.get(first + 48),
        );
        let (x4, x5, x6, x7) = (
            input.get(first + 64),
            input.get(first + 80),
            input.get(first + 96),
            input.get(first + 112),
        );
        total += x0 * w0;
        total += x1 * w1;
        total += x2 * w2;
        total += x3 * w3;
        total += x4 * w4;
        total += x5 * w5;
        total += x6 * w6;
        total += x7 * w7;
        step += 8;
    }
    while step < steps {
        total += input.get(step * 16 + lane) * weights.get(base + step * THREADS);
        step += 1;
    }
    lanes.set(local, total);
    barrier();
    let row_total = if local < ROWS {
        fold(lanes, local * 16, 1)
    } else {
        0.0
    };
    if EPILOGUE == 2 {
        let totals = Totals {};
        if local < ROWS {
            totals.set(local, row_total);
        }
        barrier();
        let target = group * 8 + local;
        if (local < 8) & (target < outputs) {
            output.set(target, silu(totals.get(local)) * totals.get(8 + local));
        }
    } else {
        let target = group * ROWS + local;
        if (local < ROWS) & (target < outputs) {
            if EPILOGUE == 1 {
                output.set(target, output.get(target) + row_total);
            } else if bias != 0 {
                output.set(target, row_total + F32Buffer::<3>.get(target));
            } else {
                output.set(target, row_total);
            }
        }
    }
}

/// Q/K/V 与 LM Head：写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn dense_matvec() {
    matvec::<0>();
}

/// o_proj 与 down_proj：加到残差上。
#[unsafe(no_mangle)]
pub extern "C" fn dense_matvec_add() {
    matvec::<1>();
}

/// gate/up：SwiGLU。
#[unsafe(no_mangle)]
pub extern "C" fn dense_matvec_swiglu() {
    matvec::<2>();
}

/// prefill 每组的 token 数，以及每次暂存进共享内存的步数（256 列）。
const TOKENS: u32 = 16;
const STEPS: u32 = 16;

/// 暂存的激活 [token][256 列]（4096 个），算完之后复用为各路的部分和：
/// 第 r 行第 l 路第 t 个 token 在 (r × 16 + l) × 17 + t（空一位，读写都不集中在同一个存储体）。
type Tile = SharedF32<0, 4352>;

/// 第 at 个部分和的位置为 (行 × 16 + 路) × 17 + token；第 row 行第 token 个 token 合并 16 路。
#[inline(always)]
fn fold_tile(tile: Tile, row: u32, token: u32) -> f32 {
    fold(tile, row * 16 * 17 + token, 17)
}

/// 第 token 个 token、第 row 行的结果写到输出的哪里：超出范围的写到末尾的空位。
#[inline(always)]
fn place(token: u32, row: u32, tokens: u32, rows: u32, stride: u32, spare: u32) -> u32 {
    if (token < tokens) & (row < rows) {
        token * stride + row
    } else {
        spare
    }
}

/// 多个 token 的 f32 矩阵乘（每个 token 与 [`matvec`] 逐位相同）。组 (16 个 token, 16 行)，
/// 每组 256 个线程，每个线程一路、16 个 token：每 256 列先把 16 个 token 的激活读进共享内存，
/// 每个线程每步读一个权重，依次乘上 16 个 token 的激活累加（从共享内存读），最后经共享内存合并
/// 16 路，每个线程写一个 (行, token) 的结果。组的第一维是 token：同一组行的各组同时运行，
/// 权重多从 L2 缓存读到。
/// MODE：0 写出（参数 2 非零时加偏置），1 加到输出上（残差），2 SwiGLU（同 [`matvec`]）。
/// 缓冲区：0 权重，1 输入（[token][输入每行的长度]），2 输出，3 偏置，
/// 4 参数 [输出个数, 列数, 偏置, tokens, 输入每行的长度, 输出每行的长度, 输出末尾空位的下标]。
#[inline(always)]
fn gemm<const MODE: u32>() {
    let (weights, input, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<4>,
    );
    let tile = Tile {};
    let local = local_id(0);
    let (slot, lane) = (local / 16, local % 16);
    let (first_token, group) = (group_id(0) * TOKENS, group_id(1));
    let (outputs, columns, bias) = (params.get(0), params.get(1), params.get(2));
    let (tokens, input_stride) = (params.get(3), params.get(4));
    let (output_stride, spare) = (params.get(5), params.get(6));
    let steps = columns / 16;
    let last_token = tokens - 1;
    let base = group * steps * THREADS + local;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    let mut a8 = 0.0f32;
    let mut a9 = 0.0f32;
    let mut a10 = 0.0f32;
    let mut a11 = 0.0f32;
    let mut a12 = 0.0f32;
    let mut a13 = 0.0f32;
    let mut a14 = 0.0f32;
    let mut a15 = 0.0f32;
    let mut first_step = 0u32;
    while first_step < steps {
        let count = min_u32(STEPS, steps - first_step);
        let inside = local < count * 16;
        let column = first_step * 16 + if inside { local } else { 0 };
        let mut t = 0u32;
        while t < TOKENS {
            let token = min_u32(first_token + t, last_token);
            let value = input.get(token * input_stride + column);
            tile.set(t * THREADS + local, if inside { value } else { 0.0 });
            t += 1;
        }
        barrier();
        let mut s = 0u32;
        while s < count {
            let w = weights.get(base + (first_step + s) * THREADS);
            let at = s * 16 + lane;
            a0 += tile.get(at) * w;
            a1 += tile.get(256 + at) * w;
            a2 += tile.get(512 + at) * w;
            a3 += tile.get(768 + at) * w;
            a4 += tile.get(1024 + at) * w;
            a5 += tile.get(1280 + at) * w;
            a6 += tile.get(1536 + at) * w;
            a7 += tile.get(1792 + at) * w;
            a8 += tile.get(2048 + at) * w;
            a9 += tile.get(2304 + at) * w;
            a10 += tile.get(2560 + at) * w;
            a11 += tile.get(2816 + at) * w;
            a12 += tile.get(3072 + at) * w;
            a13 += tile.get(3328 + at) * w;
            a14 += tile.get(3584 + at) * w;
            a15 += tile.get(3840 + at) * w;
            s += 1;
        }
        barrier();
        first_step += STEPS;
    }
    let at = local * 17;
    tile.set(at, a0);
    tile.set(at + 1, a1);
    tile.set(at + 2, a2);
    tile.set(at + 3, a3);
    tile.set(at + 4, a4);
    tile.set(at + 5, a5);
    tile.set(at + 6, a6);
    tile.set(at + 7, a7);
    tile.set(at + 8, a8);
    tile.set(at + 9, a9);
    tile.set(at + 10, a10);
    tile.set(at + 11, a11);
    tile.set(at + 12, a12);
    tile.set(at + 13, a13);
    tile.set(at + 14, a14);
    tile.set(at + 15, a15);
    barrier();
    // 每个线程一个 (行, token)：相邻线程是相邻的 token。
    let (row, token) = (slot, lane);
    let global_token = first_token + token;
    if MODE == 2 {
        if row < 8 {
            let gate = fold_tile(tile, row, token);
            let up = fold_tile(tile, row + 8, token);
            let at = place(
                global_token,
                group * 8 + row,
                tokens,
                outputs,
                output_stride,
                spare,
            );
            output.set(at, silu(gate) * up);
        }
    } else {
        let total = fold_tile(tile, row, token);
        let target = group * ROWS + row;
        let at = place(global_token, target, tokens, outputs, output_stride, spare);
        let value = if MODE == 1 {
            output.get(at) + total
        } else if bias != 0 {
            total + F32Buffer::<3>.get(min_u32(target, outputs - 1))
        } else {
            total
        };
        output.set(at, value);
    }
}

/// Q/K/V：写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn dense_gemm() {
    gemm::<0>();
}

/// o_proj 与 down_proj：加到残差上。
#[unsafe(no_mangle)]
pub extern "C" fn dense_gemm_add() {
    gemm::<1>();
}

/// gate/up：SwiGLU。
#[unsafe(no_mangle)]
pub extern "C" fn dense_gemm_swiglu() {
    gemm::<2>();
}

/// 组 (Q 头, token)：合并注意力各段（CPU `merge_partial` 按段的顺序，再 `finish_partial`），写出 f32。
/// decode 与 prefill 共用（decode 只有第 0 个 token）。128 个线程。
/// 缓冲区：0 partials（[token][段][头][最大值, 权重之和, head_dim 维]），1 step，2 输出
/// （[token][输出每行的长度]），3 参数 [heads, head_dim, 输出每行的长度, 段数]。head_dim ≤ 256。
#[unsafe(no_mangle)]
pub extern "C" fn merge_rows() {
    let (partials, step, output, params) = (
        F32Buffer::<0>,
        U32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let local = local_id(0);
    let (head, token) = (group_id(0), group_id(1));
    let (heads, head_dim, width, chunks) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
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
        output.set(token * width + head * head_dim + d, value / state_total);
        d += 128;
    }
}
