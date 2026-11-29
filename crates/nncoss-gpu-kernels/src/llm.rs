//! decoder-only 推理（nncoss-llm）的 GPU 内核，单个 token 的 decode。
//!
//! 每个内核都按 nncoss-llm 在 CPU 上的运算顺序计算，结果逐位相同（GPU 把次正规数当作零，
//! 只有涉及次正规数时才可能不同）。对应关系写在各内核的说明里；CPU 一侧改变求和顺序时需同步修改。
//!
//! 约定：
//! - 参数缓冲区（u32）放在最后一个绑定；f32 参数按位存放。
//! - `step` 缓冲区为 [位置, token]，每个 token 由主机写入，命令缓冲区只录制一次。
//! - INT8 激活与权重一样按块量化：码按顺序每 4 个打包成一个 u32（小端），每块一个 f32 还原系数；
//!   块长 32 或 64，用 block_shift（5 或 6）表示。
//! - f16 KV Cache：每个 KV 头 [容量][head_dim] 个 f16，两个打包成一个 u32。

use crate::gpu::{
    F32Buffer, SharedF32, U32Buffer, U32x4Buffer, barrier, from_bits, group_id, local_id, sqrt,
    thread_id, to_i32, unpack_half,
};
use crate::math::{abs, exp, f32_to_f16, max, min, round_away, silu};

/// 小于它的块视为全零，与 CPU 的 MIN_PEAK 相同。
const MIN_PEAK: f32 = 1.0e-30;
/// CPU 注意力中可以忽略的指数（`attention_weight`）。
const NEGLIGIBLE_EXPONENT: f32 = -41.0;
/// CPU 注意力一段的位置数。
const CHUNK: u32 = 256;

/// `attention_weight`：指数小于 -41 时取 0。
#[inline(always)]
fn attention_weight(value: f32) -> f32 {
    if value < NEGLIGIBLE_EXPONENT {
        0.0
    } else {
        exp(value)
    }
}

/// 有限值相减得 0，无穷大与 NaN 得 NaN。
#[inline(always)]
fn not_finite(value: f32) -> bool {
    let difference = value - value;
    difference != 0.0
}

/// 4 对有符号字节的整数点积。
#[inline(always)]
fn dot4(left: u32, right: u32) -> i32 {
    let a0 = ((left << 24) as i32) >> 24;
    let a1 = ((left << 16) as i32) >> 24;
    let a2 = ((left << 8) as i32) >> 24;
    let a3 = (left as i32) >> 24;
    let b0 = ((right << 24) as i32) >> 24;
    let b1 = ((right << 16) as i32) >> 24;
    let b2 = ((right << 8) as i32) >> 24;
    let b3 = (right as i32) >> 24;
    a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
}

/// CPU 的 `sum_lanes`：((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sum_lanes(l0: f32, l1: f32, l2: f32, l3: f32, l4: f32, l5: f32, l6: f32, l7: f32) -> f32 {
    ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))
}

/// 量化成 int8 码（CPU：`(value * scale).round().clamp(-127.0, 127.0) as i8`）的低 8 位。
#[inline(always)]
fn code_byte(value: f32, scale: f32) -> u32 {
    let rounded = min(max(round_away(value * scale), -127.0), 127.0);
    (to_i32(rounded) as u32) & 0xff
}

// ---------------------------------------------------------------------------------------------
// 词嵌入

/// bf16 表的分块布局（[`bf16_matvec`] 读它）：每 32 行一组，组内按“步”（16 列）存放，
/// 每步 32 行 × 16 个 bf16 连续；行数补齐到 32 的倍数，列数是 16 的倍数。
/// 第 row 行第 column 列所在的 u32（两个 bf16）的位置。
#[inline(always)]
fn tiled_bf16_word(row: u32, column: u32, steps: u32) -> u32 {
    let (group, slot) = (row / 32, row % 32);
    let (step, within) = (column / 16, column % 16);
    ((group * steps + step) * 32 + slot) * 8 + within / 2
}

/// state = bf16 词嵌入的第 token 行（分块布局，见 [`tiled_bf16_word`]）。每组 256 个线程，
/// 每个线程两个元素。缓冲区：0 表（u32），1 state（f32），2 step，3 参数 [hidden]。
#[unsafe(no_mangle)]
pub extern "C" fn embed_bf16() {
    let (table, state, step, params) = (
        U32Buffer::<0>,
        F32Buffer::<1>,
        U32Buffer::<2>,
        U32Buffer::<3>,
    );
    let pair = thread_id(0);
    let hidden = params.get(0);
    if pair * 2 < hidden {
        let word = table.get(tiled_bf16_word(step.get(1), pair * 2, hidden / 16));
        state.set(pair * 2, from_bits(word << 16));
        state.set(pair * 2 + 1, from_bits(word & 0xffff_0000));
    }
}

/// state = f32 词嵌入的第 token 行。每组 256 个线程。
/// 缓冲区：0 表（f32），1 state，2 step，3 参数 [hidden]。
#[unsafe(no_mangle)]
pub extern "C" fn embed_f32() {
    let (table, state, step, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        U32Buffer::<2>,
        U32Buffer::<3>,
    );
    let index = thread_id(0);
    let hidden = params.get(0);
    if index < hidden {
        state.set(index, table.get(step.get(1) * hidden + index));
    }
}

/// state = INT8 词嵌入第 token 行的还原值（CPU `dequantize_row`：码 × 还原系数），
/// 表为分块布局（见 [`tiled_int8_word`]）。每组 256 个线程。
/// 缓冲区：0 码（u32），1 还原系数，2 state，3 step，4 参数 [hidden, row_shift, blocks, block_shift]。
#[unsafe(no_mangle)]
pub extern "C" fn embed_q8() {
    let (codes, descales, state, step, params) = (
        U32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
        U32Buffer::<4>,
    );
    let index = thread_id(0);
    let (hidden, row_shift, blocks, block_shift) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    if index < hidden {
        let row = step.get(1);
        let (word, byte) = tiled_int8_word(row, index, row_shift, blocks, block_shift);
        let code = ((codes.get(word) << (24 - byte * 8)) as i32) >> 24;
        let descale = descales.get(tiled_int8_descale(
            row,
            index >> block_shift,
            row_shift,
            blocks,
        ));
        state.set(index, code as f32 * descale);
    }
}

// ---------------------------------------------------------------------------------------------
// RMSNorm 与激活量化

type Values<const SIZE: u32> = SharedF32<0, SIZE>;
type Lanes = SharedF32<1, 64>;
type Scales = SharedF32<2, 256>;

/// 把共享内存 Values[0..n] 按块量化（CPU `Activation8::quantize`），写出码与还原系数。
/// `offset` 是这一段在整个向量中的元素位置（必须是块长的倍数），`threads` 为组内线程数。
/// 调用前 Values 已写好并同步；组内所有线程都要调用。
#[inline(always)]
fn quantize_shared<const SIZE: u32>(
    n: u32,
    offset: u32,
    shift: u32,
    threads: u32,
    codes: U32Buffer<3>,
    descales: F32Buffer<4>,
) {
    let values = Values::<SIZE> {};
    let scales = Scales {};
    let local = local_id(0);
    let block = 1u32 << shift;
    let blocks = (n + block - 1) >> shift;
    let mut index = local;
    while index < blocks {
        let start = index << shift;
        let end = if start + block < n { start + block } else { n };
        let mut peak = 0.0f32;
        let mut invalid = false;
        let mut k = start;
        while k < end {
            let value = values.get(k);
            peak = max(peak, abs(value));
            invalid |= not_finite(value);
            k += 1;
        }
        // 写成选择而不是分支：LLVM 23 的 SPIR-V 后端对循环里的三路分支生成不合法的结构化控制流。
        let (descale, scale) = (peak / 127.0, 127.0 / peak);
        let empty = invalid | (peak < MIN_PEAK);
        let descale = if invalid {
            f32::NAN
        } else if empty {
            0.0
        } else {
            descale
        };
        descales.set((offset >> shift) + index, descale);
        scales.set(index, if empty { 0.0 } else { scale });
        index += threads;
    }
    barrier();
    // 码按 4 个一组打包；超出 n 的部分（补齐到整块）为零。
    let words = (blocks << shift) / 4;
    let mut word = local;
    while word < words {
        let first = word * 4;
        let scale = scales.get(first >> shift);
        let mut packed = 0u32;
        let mut k = 0u32;
        while k < 4 {
            let element = first + k;
            let inside = element < n;
            // 超出 n 的位置读 Values[0]（不越界），结果不用。
            let byte = code_byte(values.get(if inside { element } else { 0 }), scale);
            packed |= if inside & (scale != 0.0) {
                byte << (k * 8)
            } else {
                0
            };
            k += 1;
        }
        codes.set(offset / 4 + word, packed);
        word += threads;
    }
}

/// RMSNorm（CPU `rms_norm_into`），mode 0 写出 f32，mode 1 量化成 INT8 激活。一个工作组，256 个线程。
///
/// 平方和按 CPU 的 8 路：第 l 路依次累加 x[8c + l]²，再按 `sum_lanes` 合并，余下的元素依次累加；
/// scale = 1 / sqrt(均值 + eps)，输出 (x × scale) × weight。n ≤ 8192。
/// 缓冲区：0 输入，1 权重，2 输出（f32），3 码（u32），4 还原系数，5 参数 [n, eps 的位, mode, block_shift]。
#[unsafe(no_mangle)]
pub extern "C" fn rms_norm() {
    let (input, weight, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<5>,
    );
    let values = Values::<8192> {};
    let lanes = Lanes {};
    let local = local_id(0);
    let (n, epsilon, mode, shift) = (
        params.get(0),
        from_bits(params.get(1)),
        params.get(2),
        params.get(3),
    );
    let mut index = local;
    while index < n {
        values.set(index, input.get(index));
        index += 256;
    }
    barrier();
    let full = n / 8;
    if local < 8 {
        let mut lane = 0.0f32;
        let mut chunk = 0u32;
        while chunk < full {
            let value = values.get(chunk * 8 + local);
            lane += value * value;
            chunk += 1;
        }
        lanes.set(local, lane);
    }
    barrier();
    let mut total = sum_lanes(
        lanes.get(0),
        lanes.get(1),
        lanes.get(2),
        lanes.get(3),
        lanes.get(4),
        lanes.get(5),
        lanes.get(6),
        lanes.get(7),
    );
    let mut rest = full * 8;
    while rest < n {
        let value = values.get(rest);
        total += value * value;
        rest += 1;
    }
    let scale = 1.0 / sqrt(total / n as f32 + epsilon);
    // 先全部读完再覆盖 Values（量化时要用归一化后的值）。
    barrier();
    let mut index = local;
    while index < n {
        let normalized = values.get(index) * scale * weight.get(index);
        if mode == 0 {
            output.set(index, normalized);
        } else {
            values.set(index, normalized);
        }
        index += 256;
    }
    barrier();
    if mode != 0 {
        quantize_shared::<8192>(n, 0, shift, 256, U32Buffer::<3>, F32Buffer::<4>);
    }
}

/// SwiGLU（CPU `swiglu`：silu(gate) × up）后量化成 INT8 激活。每组 64 个线程，处理 64 个元素。
/// 缓冲区：0 gate_up（前 n 个为 gate，后 n 个为 up），1 未用，2 未用，3 码，4 还原系数，
/// 5 参数 [n, block_shift]。
#[unsafe(no_mangle)]
pub extern "C" fn swiglu_quantize() {
    let (gate_up, params) = (F32Buffer::<0>, U32Buffer::<5>);
    let values = Values::<64> {};
    let local = local_id(0);
    let (n, shift) = (params.get(0), params.get(1));
    let first = group_id(0) * 64;
    let element = first + local;
    let value = if element < n {
        silu(gate_up.get(element)) * gate_up.get(n + element)
    } else {
        0.0
    };
    values.set(local, value);
    barrier();
    let count = if first + 64 < n { 64 } else { n - first };
    // quantize_shared 以 Values[0..] 为这一段，offset 为段的起点。
    quantize_shared::<64>(count, first, shift, 64, U32Buffer::<3>, F32Buffer::<4>);
}

// ---------------------------------------------------------------------------------------------
// INT8 矩阵乘向量

type Terms = SharedF32<4, 1088>;

/// INT8 矩阵的分块布局（[`q8_matvec`] 与 [`embed_q8`] 读它，主机端上传时改排）：
///
/// 每 R 行（2 的幂）一组，组内有 R × B 个“项”（B 为每行的块数），第 i 项是第 i / R 块、
/// 组内第 i % R 行（先按块、再按行）。项按 64 个一段（最后一段可以不满）；一段里各项第 k 个
/// 16 字节连续存放，于是 64 个线程一次读 1 KB 连续的数据。还原系数也按项的顺序存放。
/// 第 row 行第 column 个码所在的 u32 的位置，以及它在 u32 中的字节序号。
#[inline(always)]
fn tiled_int8_word(
    row: u32,
    column: u32,
    row_shift: u32,
    blocks: u32,
    block_shift: u32,
) -> (u32, u32) {
    let rows_per_group = 1u32 << row_shift;
    let items = rows_per_group * blocks;
    let (group, slot) = (row >> row_shift, row & (rows_per_group - 1));
    let block = column >> block_shift;
    let within = column & ((1u32 << block_shift) - 1);
    let item = (block << row_shift) + slot;
    let vectors = 1u32 << (block_shift - 4);
    let unit = ((group * ((items + 63) / 64) + item / 64) * vectors + within / 16) * 64 + item % 64;
    (unit * 4 + (within % 16) / 4, within % 4)
}

/// 分块布局中第 row 行第 block 块的还原系数的位置。
#[inline(always)]
fn tiled_int8_descale(row: u32, block: u32, row_shift: u32, blocks: u32) -> u32 {
    let rows_per_group = 1u32 << row_shift;
    let (group, slot) = (row >> row_shift, row & (rows_per_group - 1));
    group * rows_per_group * blocks + (block << row_shift) + slot
}

/// INT8 权重 × INT8 激活（CPU `Q8Matrix::row_scalar`）：每块先算精确的整数点积，
/// 再按块的顺序累加 `点积 × (权重系数 × 激活系数)`。
///
/// 权重为分块布局（见 [`tiled_int8_word`]）。每组 64 个线程算 R 行：每个线程独自算若干整块的点积
/// （读 16 字节，相邻线程读相邻地址），乘上系数后写入共享内存；最后每行一个线程按块的顺序求和。
/// mode：0 写出，1 加到输出上（残差），2 加上偏置。
/// 缓冲区：0 码（u32x4），1 还原系数，2 激活码（u32x4），3 激活还原系数，4 输出，5 偏置，
/// 6 参数 [rows, row_shift, blocks, block_shift, mode]。R × blocks ≤ 1024。补齐的项不写出。
#[unsafe(no_mangle)]
pub extern "C" fn q8_matvec() {
    let (weights, descales, codes, scales) = (
        U32x4Buffer::<0>,
        F32Buffer::<1>,
        U32x4Buffer::<2>,
        F32Buffer::<3>,
    );
    let (output, bias, params) = (F32Buffer::<4>, F32Buffer::<5>, U32Buffer::<6>);
    let terms = Terms {};
    let local = local_id(0);
    let (rows, row_shift, blocks) = (params.get(0), params.get(1), params.get(2));
    let (block_shift, mode) = (params.get(3), params.get(4));
    let group = group_id(0);
    let rows_per_group = 1u32 << row_shift;
    let items = rows_per_group * blocks;
    let chunks = (items + 63) / 64;
    let vectors = 1u32 << (block_shift - 4);
    let mut chunk = 0u32;
    while chunk < chunks {
        // 最后一段不满时，多出的线程算补齐的零（结果不用）。
        let item = chunk * 64 + local;
        let block = min_u32(item >> row_shift, blocks - 1);
        let mut dot = 0i32;
        let mut part = 0u32;
        while part < vectors {
            let unit = ((group * chunks + chunk) * vectors + part) * 64 + local;
            let activation = block * vectors + part;
            dot += dot4(weights.get::<0>(unit), codes.get::<0>(activation))
                + dot4(weights.get::<1>(unit), codes.get::<1>(activation))
                + dot4(weights.get::<2>(unit), codes.get::<2>(activation))
                + dot4(weights.get::<3>(unit), codes.get::<3>(activation));
            part += 1;
        }
        let scale = descales.get(group * items + min_u32(item, items - 1)) * scales.get(block);
        terms.set(item, dot as f32 * scale);
        chunk += 1;
    }
    barrier();
    let target = group * rows_per_group + local;
    if local < rows_per_group && target < rows {
        let mut total = 0.0f32;
        let mut block = 0u32;
        while block < blocks {
            total += terms.get((block << row_shift) + local);
            block += 1;
        }
        if mode == 1 {
            output.set(target, output.get(target) + total);
        } else if mode == 2 {
            output.set(target, total + bias.get(target));
        } else {
            output.set(target, total);
        }
    }
}

#[inline(always)]
fn min_u32(left: u32, right: u32) -> u32 {
    if left < right { left } else { right }
}

// ---------------------------------------------------------------------------------------------
// bf16 矩阵乘向量（LM Head）

type RowLanes = SharedF32<6, 512>;

/// bf16 权重 × f32 向量（CPU `dot_bf16_avx2`）：每行 16 路，第 L 路依次累加第 16i + L 列的乘积；
/// 第 k 路与第 k + 8 路相加后按 `sum_lanes` 合并。
///
/// 权重为分块布局（见 [`tiled_bf16_word`]）：每组 64 个线程算 32 行，每行两个线程各负责 8 路
/// （前一半与后一半），每步读 16 字节；同一步 64 个线程读的 1 KB 连续。输入按 16 字节从显存读
/// （各线程读同样的地址，命中缓存），不占共享内存。最后两个线程的 8 路经共享内存合并。
/// 缓冲区：0 权重（u32），1 输入（f32），2 输出，3 参数 [rows, columns]。columns 是 16 的倍数。
#[unsafe(no_mangle)]
pub extern "C" fn bf16_matvec() {
    let (weights, input, output, params) = (
        U32x4Buffer::<0>,
        U32x4Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let lanes = RowLanes {};
    let local = local_id(0);
    let (rows, columns) = (params.get(0), params.get(1));
    let steps = columns / 16;
    let group = group_id(0);
    let (slot, half) = (local / 2, local % 2);
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut step = 0u32;
    while step < steps {
        let unit = (group * steps + step) * 64 + local;
        let (w0, w1, w2, w3) = (
            weights.get::<0>(unit),
            weights.get::<1>(unit),
            weights.get::<2>(unit),
            weights.get::<3>(unit),
        );
        // 输入第 16·step + 8·half 起的 8 个 f32，即 16 字节单元 4·step + 2·half 与下一个。
        let first = step * 4 + half * 2;
        let (x0, x1, x2, x3) = (
            from_bits(input.get::<0>(first)),
            from_bits(input.get::<1>(first)),
            from_bits(input.get::<2>(first)),
            from_bits(input.get::<3>(first)),
        );
        let (x4, x5, x6, x7) = (
            from_bits(input.get::<0>(first + 1)),
            from_bits(input.get::<1>(first + 1)),
            from_bits(input.get::<2>(first + 1)),
            from_bits(input.get::<3>(first + 1)),
        );
        l0 += x0 * from_bits(w0 << 16);
        l1 += x1 * from_bits(w0 & 0xffff_0000);
        l2 += x2 * from_bits(w1 << 16);
        l3 += x3 * from_bits(w1 & 0xffff_0000);
        l4 += x4 * from_bits(w2 << 16);
        l5 += x5 * from_bits(w2 & 0xffff_0000);
        l6 += x6 * from_bits(w3 << 16);
        l7 += x7 * from_bits(w3 & 0xffff_0000);
        step += 1;
    }
    let base = slot * 16 + half * 8;
    lanes.set(base, l0);
    lanes.set(base + 1, l1);
    lanes.set(base + 2, l2);
    lanes.set(base + 3, l3);
    lanes.set(base + 4, l4);
    lanes.set(base + 5, l5);
    lanes.set(base + 6, l6);
    lanes.set(base + 7, l7);
    barrier();
    let target = group * 32 + slot;
    if half == 0 && target < rows {
        let base = slot * 16;
        let total = sum_lanes(
            lanes.get(base) + lanes.get(base + 8),
            lanes.get(base + 1) + lanes.get(base + 9),
            lanes.get(base + 2) + lanes.get(base + 10),
            lanes.get(base + 3) + lanes.get(base + 11),
            lanes.get(base + 4) + lanes.get(base + 12),
            lanes.get(base + 5) + lanes.get(base + 13),
            lanes.get(base + 6) + lanes.get(base + 14),
            lanes.get(base + 7) + lanes.get(base + 15),
        );
        output.set(target, total);
    }
}

// ---------------------------------------------------------------------------------------------
// Q/K 归一化、RoPE 与 KV Cache

type Head = SharedF32<7, 256>;
type HeadLanes = SharedF32<8, 8>;

/// 每组一个头：先是 heads 个 Q 头，再是 kv_heads 个 K 头，最后 kv_heads 个 V 头。每组 128 个线程。
///
/// Q、K：可选的逐头 RMSNorm（CPU `rms_norm_heads`，8 路平方和），再按 RoPE 表旋转
/// （CPU `apply_rope_table`）；Q 写回 qkv，K 转成 f16 写入缓存。V 只转成 f16 写入缓存。
/// 缓冲区：0 qkv（f32：Q、K、V 依次排列），1 范数权重（q_norm 后接 k_norm），
/// 2 RoPE 表（[位置][head_dim/2] 个 (sin, cos)），3 KV 缓存（u32：K 在前，V 从 v_offset 个 u32 起），
/// 4 step，5 参数 [heads, kv_heads, head_dim, 容量, qk_norm, rope_mode（0 前后两半，1 相邻两个），
/// eps 的位, v_offset]。head_dim 为偶数且不超过 256。
///
/// 两种权重、K 与 V 各放在同一个缓冲区里按偏移区分：按条件在两个缓冲区之间选择会让优化器生成
/// 指针的 phi，Vulkan 的 SPIR-V 不允许。
#[unsafe(no_mangle)]
pub extern "C" fn qk_rope_cache() {
    let (qkv, norms, table) = (F32Buffer::<0>, F32Buffer::<1>, F32Buffer::<2>);
    let (cache, step, params) = (U32Buffer::<3>, U32Buffer::<4>, U32Buffer::<5>);
    let values = Head {};
    let lanes = HeadLanes {};
    let local = local_id(0);
    let (heads, kv_heads, head_dim, capacity) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    let (normalize, mode, epsilon) = (params.get(4), params.get(5), from_bits(params.get(6)));
    let v_offset = params.get(7);
    let position = step.get(0);
    let head = group_id(0);
    let half = head_dim / 2;
    let is_query = head < heads;
    let is_key = !is_query && head < heads + kv_heads;
    let rotate = is_query | is_key;
    let start = head * head_dim;
    // K／V 头的编号与它在缓存中的起点（V 在 v_offset 之后）。
    let kv_head = if is_key {
        head - heads
    } else {
        head - heads - kv_heads
    };
    let cache_base = if is_key { 0 } else { v_offset };
    let mut d = local;
    while d < head_dim {
        values.set(d, qkv.get(start + d));
        d += 128;
    }
    barrier();
    // 不提前返回：多个出口会让 LLVM 23 的 SPIR-V 后端生成不合法的结构化控制流。
    // 条件在组内一致，屏障可以放在条件里。
    if rotate & (normalize != 0) {
        let full = head_dim / 8;
        if local < 8 {
            let mut lane = 0.0f32;
            let mut chunk = 0u32;
            while chunk < full {
                let value = values.get(chunk * 8 + local);
                lane += value * value;
                chunk += 1;
            }
            lanes.set(local, lane);
        }
        barrier();
        let mut total = sum_lanes(
            lanes.get(0),
            lanes.get(1),
            lanes.get(2),
            lanes.get(3),
            lanes.get(4),
            lanes.get(5),
            lanes.get(6),
            lanes.get(7),
        );
        let mut rest = full * 8;
        while rest < head_dim {
            let value = values.get(rest);
            total += value * value;
            rest += 1;
        }
        let scale = 1.0 / sqrt(total / head_dim as f32 + epsilon);
        barrier();
        let mut d = local;
        while d < head_dim {
            let weight = norms.get(if is_query { d } else { head_dim + d });
            values.set(d, values.get(d) * scale * weight);
            d += 128;
        }
        barrier();
    }
    // RoPE：每个线程处理一对（head_dim ≤ 256）。
    let pair = local;
    let (first_index, second_index) = if mode == 0 {
        (pair, pair + half)
    } else {
        (pair * 2, pair * 2 + 1)
    };
    let active = rotate & (pair < half);
    let mut first_out = 0.0f32;
    let mut second_out = 0.0f32;
    if active {
        let sine = table.get((position * half + pair) * 2);
        let cosine = table.get((position * half + pair) * 2 + 1);
        let (first, second) = (values.get(first_index), values.get(second_index));
        first_out = first * cosine - second * sine;
        second_out = second * cosine + first * sine;
    }
    barrier();
    if active {
        values.set(first_index, first_out);
        values.set(second_index, second_out);
    }
    barrier();
    if is_query {
        let mut d = local;
        while d < head_dim {
            qkv.set(start + d, values.get(d));
            d += 128;
        }
    } else {
        let mut word = local;
        while word < half {
            let packed =
                f32_to_f16(values.get(word * 2)) | (f32_to_f16(values.get(word * 2 + 1)) << 16);
            cache.set(
                cache_base + (kv_head * capacity + position) * half + word,
                packed,
            );
            word += 128;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 注意力

type Query = SharedF32<9, 256>;
type Probabilities = SharedF32<10, 256>;
type Reduce = SharedF32<11, 128>;
type Small = SharedF32<12, 16>;

/// 16 字节向量（4 个 u32）中的第 element 个 f16；element 为常量，内联后只剩一次转换。
#[inline(always)]
fn half_of(w0: u32, w1: u32, w2: u32, w3: u32, element: u32) -> f32 {
    let word = if element < 2 {
        w0
    } else if element < 4 {
        w1
    } else if element < 6 {
        w2
    } else {
        w3
    };
    if element % 2 == 0 {
        unpack_half::<0>(word)
    } else {
        unpack_half::<1>(word)
    }
}

/// 一个 Q 头对一个 K 行的点积（CPU `dot_rows`：low、high 各 8 路，每次前进 16 维，
/// 最后 `horizontal_sum(low + high)`）。`row` 是这个 K 行第一个 16 字节的位置。
#[inline(always)]
fn key_dot(keys: U32x4Buffer<1>, query: Query, row: u32, head_dim: u32) -> f32 {
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h0, mut h1, mut h2, mut h3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h4, mut h5, mut h6, mut h7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut offset = 0u32;
    while offset < head_dim {
        let low = row + offset / 8;
        let (a0, a1, a2, a3) = (
            keys.get::<0>(low),
            keys.get::<1>(low),
            keys.get::<2>(low),
            keys.get::<3>(low),
        );
        let high = low + 1;
        let (b0, b1, b2, b3) = (
            keys.get::<0>(high),
            keys.get::<1>(high),
            keys.get::<2>(high),
            keys.get::<3>(high),
        );
        l0 += query.get(offset) * half_of(a0, a1, a2, a3, 0);
        l1 += query.get(offset + 1) * half_of(a0, a1, a2, a3, 1);
        l2 += query.get(offset + 2) * half_of(a0, a1, a2, a3, 2);
        l3 += query.get(offset + 3) * half_of(a0, a1, a2, a3, 3);
        l4 += query.get(offset + 4) * half_of(a0, a1, a2, a3, 4);
        l5 += query.get(offset + 5) * half_of(a0, a1, a2, a3, 5);
        l6 += query.get(offset + 6) * half_of(a0, a1, a2, a3, 6);
        l7 += query.get(offset + 7) * half_of(a0, a1, a2, a3, 7);
        h0 += query.get(offset + 8) * half_of(b0, b1, b2, b3, 0);
        h1 += query.get(offset + 9) * half_of(b0, b1, b2, b3, 1);
        h2 += query.get(offset + 10) * half_of(b0, b1, b2, b3, 2);
        h3 += query.get(offset + 11) * half_of(b0, b1, b2, b3, 3);
        h4 += query.get(offset + 12) * half_of(b0, b1, b2, b3, 4);
        h5 += query.get(offset + 13) * half_of(b0, b1, b2, b3, 5);
        h6 += query.get(offset + 14) * half_of(b0, b1, b2, b3, 6);
        h7 += query.get(offset + 15) * half_of(b0, b1, b2, b3, 7);
        offset += 16;
    }
    sum_lanes(
        l0 + h0,
        l1 + h1,
        l2 + h2,
        l3 + h3,
        l4 + h4,
        l5 + h5,
        l6 + h6,
        l7 + h7,
    )
}

/// V 第 position 行第 d 维（f16）。
#[inline(always)]
fn value_at(values: U32Buffer<2>, base: u32, position: u32, half: u32, d: u32) -> f32 {
    let word = values.get(base + position * half + d / 2);
    if d % 2 == 0 {
        unpack_half::<0>(word)
    } else {
        unpack_half::<1>(word)
    }
}

/// 一个 Q 头在一段（最多 256 个位置）上的注意力（CPU `chunk_blocked`，f16 缓存）。
/// 组 (段, Q 头)，每组 128 个线程。
///
/// 分数 = 点积 × scale（[`key_dot`]）；最大值（与顺序无关，两级归约）；权重 = attention_weight(分数 −
/// 最大值)；权重之和按 CPU `sum` 的 8 路；输出第 d 维 = 依次累加的 权重 × V[d]，每次先读 8 个位置
/// 再按顺序累加，让读取重叠。写出 partial = [最大值, 权重之和, 输出 head_dim 维]，由
/// [`attention_finish`] 合并。
/// 缓冲区：0 qkv（Q 部分），1 KV 缓存（按 16 字节读 K），2 同一个 KV 缓存（按 u32 读 V），3 partials，
/// 4 step，5 参数 [heads, kv_heads, head_dim, 容量, group_shift, 未用, scale 的位, v_offset]。
/// head_dim 为 16 的倍数且不超过 256；每个 KV 头对应 2^group_shift 个 Q 头。
#[unsafe(no_mangle)]
pub extern "C" fn attention() {
    let (qkv, keys, values, partials) = (
        F32Buffer::<0>,
        U32x4Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
    );
    let (step, params) = (U32Buffer::<4>, U32Buffer::<5>);
    let query = Query {};
    let probabilities = Probabilities {};
    let reduce = Reduce {};
    let small = Small {};
    let local = local_id(0);
    let (heads, head_dim, capacity) = (params.get(0), params.get(2), params.get(3));
    let (group_shift, scale, v_offset) = (params.get(4), from_bits(params.get(6)), params.get(7));
    let (chunk, head) = (group_id(0), group_id(1));
    let kv_head = head >> group_shift;
    let count = step.get(0) + 1;
    let begin = chunk * CHUNK;
    let length = if count <= begin {
        0
    } else if count - begin < CHUNK {
        count - begin
    } else {
        CHUNK
    };
    let mut d = local;
    while d < head_dim {
        query.set(d, qkv.get(head * head_dim + d));
        d += 128;
    }
    barrier();
    // 分数：每个线程两个位置。
    let vectors = head_dim / 8;
    let mut candidate = f32::NEG_INFINITY;
    let mut j = local;
    while j < length {
        let score = key_dot(
            keys,
            query,
            (kv_head * capacity + begin + j) * vectors,
            head_dim,
        ) * scale;
        probabilities.set(j, score);
        candidate = max(candidate, score);
        j += 128;
    }
    reduce.set(local, candidate);
    barrier();
    if local < 8 {
        let mut part = reduce.get(local * 16);
        let mut k = 1u32;
        while k < 16 {
            part = max(part, reduce.get(local * 16 + k));
            k += 1;
        }
        small.set(local, part);
    }
    barrier();
    let mut maximum = small.get(0);
    let mut k = 1u32;
    while k < 8 {
        maximum = max(maximum, small.get(k));
        k += 1;
    }
    let mut j = local;
    while j < length {
        probabilities.set(j, attention_weight(probabilities.get(j) - maximum));
        j += 128;
    }
    barrier();
    // 权重之和：CPU `sum` 的 8 路。
    let full = length / 8;
    if local < 8 {
        let mut lane = 0.0f32;
        let mut c = 0u32;
        while c < full {
            lane += probabilities.get(c * 8 + local);
            c += 1;
        }
        small.set(8 + local, lane);
    }
    barrier();
    let mut total = sum_lanes(
        small.get(8),
        small.get(9),
        small.get(10),
        small.get(11),
        small.get(12),
        small.get(13),
        small.get(14),
        small.get(15),
    );
    let mut rest = full * 8;
    while rest < length {
        total += probabilities.get(rest);
        rest += 1;
    }
    // 输出：第 d 维依次累加 权重 × V[d]。
    let half = head_dim / 2;
    let base = v_offset + (kv_head * capacity + begin) * half;
    let width = head_dim + 2;
    let slot = (chunk * heads + head) * width;
    let mut d = local;
    while d < head_dim {
        let mut sum = 0.0f32;
        let mut j = 0u32;
        while j + 8 <= length {
            let (v0, v1, v2, v3) = (
                value_at(values, base, j, half, d),
                value_at(values, base, j + 1, half, d),
                value_at(values, base, j + 2, half, d),
                value_at(values, base, j + 3, half, d),
            );
            let (v4, v5, v6, v7) = (
                value_at(values, base, j + 4, half, d),
                value_at(values, base, j + 5, half, d),
                value_at(values, base, j + 6, half, d),
                value_at(values, base, j + 7, half, d),
            );
            sum += probabilities.get(j) * v0;
            sum += probabilities.get(j + 1) * v1;
            sum += probabilities.get(j + 2) * v2;
            sum += probabilities.get(j + 3) * v3;
            sum += probabilities.get(j + 4) * v4;
            sum += probabilities.get(j + 5) * v5;
            sum += probabilities.get(j + 6) * v6;
            sum += probabilities.get(j + 7) * v7;
            j += 8;
        }
        while j < length {
            sum += probabilities.get(j) * value_at(values, base, j, half, d);
            j += 1;
        }
        // 空段（count ≤ begin）也写出：合并时只读用到的段。
        partials.set(slot + 2 + d, sum);
        d += 128;
    }
    if local == 0 {
        partials.set(slot, maximum);
        partials.set(slot + 1, total);
    }
}

/// 合并各段（CPU `merge_partial`，按段的顺序）并除以权重之和（`finish_partial`），
/// 输出写成 f32，同时量化成 INT8 激活供 o_proj 使用。每组一个 Q 头，128 个线程。
/// 缓冲区：0 partials，1 输出（f32），2 未用，3 码，4 还原系数，5 step，
/// 6 参数 [heads, head_dim, block_shift]。head_dim ≤ 256，且是块长的倍数。
#[unsafe(no_mangle)]
pub extern "C" fn attention_finish() {
    let (partials, output, step, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        U32Buffer::<5>,
        U32Buffer::<6>,
    );
    let values = Values::<256> {};
    let local = local_id(0);
    let (heads, head_dim, shift) = (params.get(0), params.get(1), params.get(2));
    let head = group_id(0);
    let count = step.get(0) + 1;
    let used = (count + CHUNK - 1) / CHUNK;
    let width = head_dim + 2;
    let mut d = local;
    while d < head_dim {
        let slot = head * width;
        let mut state_max = partials.get(slot);
        let mut state_total = partials.get(slot + 1);
        let mut value = partials.get(slot + 2 + d);
        let mut chunk = 1u32;
        while chunk < used {
            let slot = (chunk * heads + head) * width;
            let partial_max = partials.get(slot);
            let maximum = max(state_max, partial_max);
            let old = attention_weight(state_max - maximum);
            let new = attention_weight(partial_max - maximum);
            state_max = maximum;
            state_total = state_total * old + partials.get(slot + 1) * new;
            value = value * old + partials.get(slot + 2 + d) * new;
            chunk += 1;
        }
        let finished = value / state_total;
        output.set(head * head_dim + d, finished);
        values.set(d, finished);
        d += 128;
    }
    barrier();
    // 总是量化（多出的工作可以忽略）：放在 `if` 里时 LLVM 23 的 SPIR-V 后端生成不合法的结构化控制流。
    quantize_shared::<256>(
        head_dim,
        head * head_dim,
        shift,
        128,
        U32Buffer::<3>,
        F32Buffer::<4>,
    );
}
