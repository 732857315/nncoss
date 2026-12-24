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
    F32Buffer, SharedF32, SharedU32, U32Buffer, U32x4Buffer, barrier, dot4_i8, fma, from_bits,
    group_id, local_id, sqrt, thread_id, to_bits, to_i32, unpack_half,
};
use crate::math::{abs, exp, f32_to_f16, max, min, round_away, silu};
use core::marker::PhantomData;

/// 小于它的块视为全零，与 CPU 的 MIN_PEAK 相同。
pub(crate) const MIN_PEAK: f32 = 1.0e-30;
/// CPU 注意力中可以忽略的指数（`attention_weight`）。
const NEGLIGIBLE_EXPONENT: f32 = -41.0;
/// CPU 注意力一段的位置数。
pub(crate) const CHUNK: u32 = 256;

/// `attention_weight`：指数小于 -41 时取 0。
#[inline(always)]
pub(crate) fn attention_weight(value: f32) -> f32 {
    if value < NEGLIGIBLE_EXPONENT {
        0.0
    } else {
        exp(value)
    }
}

/// 有限值相减得 0，无穷大与 NaN 得 NaN。
#[inline(always)]
pub(crate) fn not_finite(value: f32) -> bool {
    let difference = value - value;
    difference != 0.0
}

/// 4 对有符号字节的整数点积的算法。用 trait 静态分派而不是常量分支：rustc -O0 的 IR 中不留分支。
pub(crate) trait Dot4 {
    fn dot4(left: u32, right: u32) -> i32;
}

/// 逐字节展开并借助 `f32` FMA 精确求和，任何设备都能用（Polaris 等无 `shaderIntegerDotProduct`
/// 且 32 位整数乘法吞吐为 1/4 的架构上显著更快）。
/// 4 项乘积之和 ∈ `[-65536, 65536] ≪ 2^24`，在 IEEE-754 `f32` 下 0-ULP 逐位精确。
pub(crate) struct Expanded;

impl Dot4 for Expanded {
    #[inline(always)]
    fn dot4(left: u32, right: u32) -> i32 {
        let a0 = (((left << 24) as i32) >> 24) as f32;
        let a1 = (((left << 16) as i32) >> 24) as f32;
        let a2 = (((left << 8) as i32) >> 24) as f32;
        let a3 = ((left as i32) >> 24) as f32;
        let b0 = (((right << 24) as i32) >> 24) as f32;
        let b1 = (((right << 16) as i32) >> 24) as f32;
        let b2 = (((right << 8) as i32) >> 24) as f32;
        let b3 = ((right as i32) >> 24) as f32;
        let sum = fma(a3, b3, fma(a2, b2, fma(a1, b1, a0 * b0)));
        to_i32(sum)
    }
}

/// 整数点积指令（名字以 `_dot` 结尾的内核）。
pub(crate) struct Packed;

impl Dot4 for Packed {
    #[inline(always)]
    fn dot4(left: u32, right: u32) -> i32 {
        dot4_i8(left, right)
    }
}

/// CPU 的 `sum_lanes`：((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sum_lanes(
    l0: f32,
    l1: f32,
    l2: f32,
    l3: f32,
    l4: f32,
    l5: f32,
    l6: f32,
    l7: f32,
) -> f32 {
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
    // 第 t 个 token（prefill 时一次处理多个）：step[1 + t]，写到 state 的第 t 行。
    let token = group_id(1);
    if pair * 2 < hidden {
        let word = table.get(tiled_bf16_word(step.get(1 + token), pair * 2, hidden / 16));
        state.set(token * hidden + pair * 2, from_bits(word << 16));
        state.set(token * hidden + pair * 2 + 1, from_bits(word & 0xffff_0000));
    }
}

/// state = f32 词嵌入的第 token 行。表为 f32 矩阵的分块布局（见 `dense` 模块，LM Head 也读它）：
/// 每 16 行一组，每步 16 行 × 16 列连续。每组 256 个线程。
/// 缓冲区：0 表（f32），1 state，2 step，3 参数 [hidden]。hidden 是 16 的倍数。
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
    let token = group_id(1);
    if index < hidden {
        let row = step.get(1 + token);
        let at = (((row / 16) * (hidden / 16) + index / 16) * 16 + row % 16) * 16 + index % 16;
        state.set(token * hidden + index, table.get(at));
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
    let token = group_id(1);
    if index < hidden {
        let row = step.get(1 + token);
        let (word, byte) = tiled_int8_word(row, index, row_shift, blocks, block_shift);
        let code = ((codes.get(word) << (24 - byte * 8)) as i32) >> 24;
        let descale = descales.get(tiled_int8_descale(
            row,
            index >> block_shift,
            row_shift,
            blocks,
        ));
        state.set(token * hidden + index, code as f32 * descale);
    }
}

// ---------------------------------------------------------------------------------------------
// RMSNorm（LM Head 前，输出 f32）

/// 共享内存中暂存激活时的下标：每 16 个元素后空一个。量化时每个线程读连续的 16 个元素，
/// 相邻线程相隔 16 个 f32，不空位时几乎都落在同一个存储体上（32 个存储体），严重冲突。
#[inline(always)]
pub(crate) fn padded(index: u32) -> u32 {
    index + (index >> 4)
}

type Staging = SharedF32<0, 8704>;
pub(crate) type Lanes = SharedF32<1, 8>;

/// 8 路平方和（CPU `sum_squares`）：第 l 路依次累加 x[8c + l]²，再按 `sum_lanes` 合并，余下的元素
/// 依次累加。values[0..n] 已在共享内存中；组内所有线程都要调用，返回值在所有线程上相同。
#[inline(always)]
pub(crate) fn sum_squares<const SIZE: u32>(
    values: SharedF32<0, SIZE>,
    lanes: Lanes,
    n: u32,
) -> f32 {
    let local = local_id(0);
    let full = n / 8;
    if local < 8 {
        let mut lane = 0.0f32;
        let mut chunk = 0u32;
        // 先读 16 个再依次累加：累加的顺序不变，读取可以重叠。
        while chunk + 16 <= full {
            let base = chunk * 8 + local;
            let (a0, a1, a2, a3) = (
                values.get(padded(base)),
                values.get(padded(base + 8)),
                values.get(padded(base + 16)),
                values.get(padded(base + 24)),
            );
            let (a4, a5, a6, a7) = (
                values.get(padded(base + 32)),
                values.get(padded(base + 40)),
                values.get(padded(base + 48)),
                values.get(padded(base + 56)),
            );
            let (b0, b1, b2, b3) = (
                values.get(padded(base + 64)),
                values.get(padded(base + 72)),
                values.get(padded(base + 80)),
                values.get(padded(base + 88)),
            );
            let (b4, b5, b6, b7) = (
                values.get(padded(base + 96)),
                values.get(padded(base + 104)),
                values.get(padded(base + 112)),
                values.get(padded(base + 120)),
            );
            lane += a0 * a0;
            lane += a1 * a1;
            lane += a2 * a2;
            lane += a3 * a3;
            lane += a4 * a4;
            lane += a5 * a5;
            lane += a6 * a6;
            lane += a7 * a7;
            lane += b0 * b0;
            lane += b1 * b1;
            lane += b2 * b2;
            lane += b3 * b3;
            lane += b4 * b4;
            lane += b5 * b5;
            lane += b6 * b6;
            lane += b7 * b7;
            chunk += 16;
        }
        while chunk < full {
            let value = values.get(padded(chunk * 8 + local));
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
        let value = values.get(padded(rest));
        total += value * value;
        rest += 1;
    }
    total
}

/// RMSNorm（CPU `rms_norm_into`）：scale = 1 / sqrt(平方和 / n + eps)，输出 (x × scale) × weight。
/// 组 (1, token)：每个 token 一个工作组（decode 只有第 0 个），输入与输出每个 token 一行 n 个。
/// 256 个线程，n ≤ 8192。缓冲区：0 输入，1 权重，2 输出，3 参数 [n, eps 的位]。
#[unsafe(no_mangle)]
pub extern "C" fn rms_norm() {
    let (input, weight, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let values = Staging {};
    let local = local_id(0);
    let (n, epsilon) = (params.get(0), from_bits(params.get(1)));
    let row = group_id(1) * n;
    let mut index = local;
    while index < n {
        values.set(padded(index), input.get(row + index));
        index += 256;
    }
    barrier();
    let scale = 1.0 / sqrt(sum_squares(values, Lanes {}, n) / n as f32 + epsilon);
    let mut index = local;
    while index < n {
        output.set(
            row + index,
            values.get(padded(index)) * scale * weight.get(index),
        );
        index += 256;
    }
}

// ---------------------------------------------------------------------------------------------
// INT8 矩阵乘向量（融合激活的计算与量化）

/// 矩阵乘向量的线程数，也是分块布局中一段的项数。
pub(crate) const MATVEC: u32 = 256;

/// INT8 矩阵的分块布局（[`matvec`] 与 [`embed_q8`] 读它，主机端上传时改排）：
///
/// 每 R 行（2 的幂）一组，组内有 R × B 个“项”（B 为每行的块数），第 i 项是第 i / R 块、
/// 组内第 i % R 行（先按块、再按行）。项按 256 个一段（最后一段可以不满）；一段里各项第 k 个
/// 16 字节连续存放，于是 256 个线程一次读 4 KB 连续的数据。还原系数也按项的顺序存放。
/// 返回第 row 行第 column 个码所在的 u32 的位置，以及它在 u32 中的字节序号。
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
    let chunks = (items + MATVEC - 1) / MATVEC;
    let unit = ((group * chunks + item / MATVEC) * vectors + within / 16) * MATVEC + item % MATVEC;
    (unit * 4 + (within % 16) / 4, within % 4)
}

/// 分块布局中第 row 行第 block 块的还原系数的位置。
#[inline(always)]
fn tiled_int8_descale(row: u32, block: u32, row_shift: u32, blocks: u32) -> u32 {
    let rows_per_group = 1u32 << row_shift;
    let (group, slot) = (row >> row_shift, row & (rows_per_group - 1));
    group * rows_per_group * blocks + (block << row_shift) + slot
}

/// 共享内存中的 INT8 激活：码（每 4 个一个 u32）与每块的还原系数。
pub(crate) type Codes = SharedU32<5, 1536>;
pub(crate) type CodeScales = SharedF32<6, 192>;
/// 量化时每 16 个元素的绝对值最大值（含非有限值时为 +∞），以及每块的 127 / 峰值。
type Peaks = SharedF32<2, 384>;
type BlockScales = SharedF32<3, 192>;
/// 每项的 点积 × 系数；RMSNorm 的输入也暂存在这里（两者不同时使用）。
type Terms = SharedF32<0, 2176>;
pub(crate) type RowTotals = SharedF32<7, 128>;

/// 量化前的激活值从哪里来。
pub(crate) trait Source {
    fn value(&self, index: u32) -> f32;
}

/// 已经算好、暂存在共享内存 Terms 中的激活（RMSNorm 的输出、合并后的注意力输出）。
#[derive(Clone, Copy)]
pub(crate) struct Staged;

impl Source for Staged {
    #[inline(always)]
    fn value(&self, index: u32) -> f32 {
        Terms {}.get(padded(index))
    }
}

/// 缓冲区 2 中的 f32（SwiGLU 的输出）。
#[derive(Clone, Copy)]
pub(crate) struct Plain;

impl Source for Plain {
    #[inline(always)]
    fn value(&self, index: u32) -> f32 {
        F32Buffer::<2>.get(index)
    }
}

/// 激活量化成哪种格式（写入共享内存的 Codes 与 CodeScales）：INT8 为 [`Blocks`]，Q4 见 `q4` 模块。
/// 同一个前置步骤（RMSNorm、合并注意力各段）后接不同的格式。
pub(crate) trait Quantizer {
    /// width 为补齐后的长度（INT8 为整块，Q4 为整组），shift 为 INT8 的 block_shift。
    fn quantize<S: Source>(source: S, n: u32, width: u32, shift: u32);
}

/// INT8 的按块量化（[`quantize`]）。
pub(crate) struct Blocks;

impl Quantizer for Blocks {
    #[inline(always)]
    fn quantize<S: Source>(source: S, n: u32, width: u32, shift: u32) {
        quantize(source, n, width, shift);
    }
}

/// 把 source[0..n] 按块量化（CPU `Activation8::quantize`）写入共享内存的 Codes 与 CodeScales。
/// 每块的峰值、码与 CPU 相同：峰值与顺序无关，分给多个线程（每个线程 16 个元素）后再合并。
/// width 为补齐到整块的长度，超出 n 的码为零。组内所有线程都要调用。
#[inline(always)]
fn quantize<S: Source>(source: S, n: u32, width: u32, shift: u32) {
    let (codes, code_scales) = (Codes {}, CodeScales {});
    let (peaks, block_scales) = (Peaks {}, BlockScales {});
    let local = local_id(0);
    let groups = width / 16;
    let blocks = width >> shift;
    let mut group = local;
    while group < groups {
        let mut peak = 0.0f32;
        let mut k = 0u32;
        while k < 16 {
            let element = group * 16 + k;
            let inside = element < n;
            let value = source.value(if inside { element } else { 0 });
            let magnitude = if not_finite(value) {
                f32::INFINITY
            } else {
                abs(value)
            };
            peak = if inside { max(peak, magnitude) } else { peak };
            k += 1;
        }
        peaks.set(group, peak);
        group += MATVEC;
    }
    barrier();
    let per_block = 1u32 << (shift - 4);
    let mut block = local;
    while block < blocks {
        let mut peak = peaks.get(block * per_block);
        let mut k = 1u32;
        while k < per_block {
            peak = max(peak, peaks.get(block * per_block + k));
            k += 1;
        }
        let invalid = peak == f32::INFINITY;
        let empty = invalid | (peak < MIN_PEAK);
        let (descale, scale) = (peak / 127.0, 127.0 / peak);
        code_scales.set(
            block,
            if invalid {
                f32::NAN
            } else if empty {
                0.0
            } else {
                descale
            },
        );
        block_scales.set(block, if empty { 0.0 } else { scale });
        block += MATVEC;
    }
    barrier();
    let mut group = local;
    while group < groups {
        let scale = block_scales.get((group * 16) >> shift);
        let mut word = 0u32;
        while word < 4 {
            let mut packed = 0u32;
            let mut k = 0u32;
            while k < 4 {
                let element = group * 16 + word * 4 + k;
                let inside = element < n;
                let byte = code_byte(source.value(if inside { element } else { 0 }), scale);
                packed |= if inside & (scale != 0.0) {
                    byte << (k * 8)
                } else {
                    0
                };
                k += 1;
            }
            codes.set(group * 4 + word, packed);
            word += 1;
        }
        group += MATVEC;
    }
    barrier();
}

/// 一项（一行的一块）的精确整数点积：块内 VECTORS 个 16 字节，激活在共享内存中。
#[inline(always)]
fn block_dot<const VECTORS: u32, D: Dot4>(
    weights: U32x4Buffer<0>,
    first_unit: u32,
    block: u32,
) -> i32 {
    let codes = Codes {};
    let mut dot = 0i32;
    let mut part = 0u32;
    while part < VECTORS {
        let unit = first_unit + part * MATVEC;
        let activation = (block * VECTORS + part) * 4;
        dot += D::dot4(weights.get::<0>(unit), codes.get(activation))
            + D::dot4(weights.get::<1>(unit), codes.get(activation + 1))
            + D::dot4(weights.get::<2>(unit), codes.get(activation + 2))
            + D::dot4(weights.get::<3>(unit), codes.get(activation + 3));
        part += 1;
    }
    dot
}

/// 一组矩阵乘向量中各线程的位置（内核不能用闭包：rustc -O0 不内联它们）。
#[derive(Clone, Copy)]
struct Shape {
    group: u32,
    local: u32,
    row_shift: u32,
    blocks: u32,
    items: u32,
    chunks: u32,
}

impl Shape {
    /// 第 chunk 段中本线程那一项所在的块；最后一段不满时多出的线程取最后一块（结果不用）。
    #[inline(always)]
    fn block(self, chunk: u32) -> u32 {
        min_u32(
            (chunk * MATVEC + self.local) >> self.row_shift,
            self.blocks - 1,
        )
    }

    /// 第 chunk 段中本线程那一项的第一个 16 字节。
    #[inline(always)]
    fn unit<const VECTORS: u32>(self, chunk: u32) -> u32 {
        (self.group * self.chunks + chunk) * VECTORS * MATVEC + self.local
    }

    /// 写出 点积 × (权重系数 × 激活系数)（CPU：`dot as f32 * (descale_w * descale_a)`）。
    #[inline(always)]
    fn term(self, chunk: u32, dot: i32) {
        let item = chunk * MATVEC + self.local;
        let descale = F32Buffer::<1>.get(self.group * self.items + min_u32(item, self.items - 1));
        let scale = CodeScales {}.get(self.block(chunk));
        Terms {}.set(item, dot as f32 * (descale * scale));
    }

    #[inline(always)]
    fn dot<const VECTORS: u32, D: Dot4>(self, chunk: u32) -> i32 {
        block_dot::<VECTORS, D>(
            U32x4Buffer::<0>,
            self.unit::<VECTORS>(chunk),
            self.block(chunk),
        )
    }
}

/// 每块点积 × 系数之后、按行求和之前的处理方式。
pub(crate) trait Prologue {
    /// 计算并量化激活，写入共享内存。
    fn run(params: U32Buffer<6>);
}

/// RMSNorm：缓冲区 2 为 state，3 为范数权重。参数 5 为 n，6 为 eps 的位。
pub(crate) struct Norm<Q>(PhantomData<Q>);

impl<Q: Quantizer> Prologue for Norm<Q> {
    #[inline(always)]
    fn run(params: U32Buffer<6>) {
        let (n, epsilon, shift) = (params.get(5), from_bits(params.get(6)), params.get(3));
        let width = params.get(2) << shift;
        let staging = Terms {};
        let mut index = local_id(0);
        while index < n {
            staging.set(padded(index), F32Buffer::<2>.get(index));
            index += MATVEC;
        }
        barrier();
        let scale = 1.0 / sqrt(sum_squares(staging, Lanes {}, n) / n as f32 + epsilon);
        // 每个线程只改自己读进来的元素，之后同步再量化。
        let mut index = local_id(0);
        while index < n {
            let at = padded(index);
            staging.set(at, staging.get(at) * scale * F32Buffer::<3>.get(index));
            index += MATVEC;
        }
        barrier();
        Q::quantize(Staged, n, width, shift);
    }
}

/// 缓冲区 2 中的 f32 直接量化。参数 5 为 n。
pub(crate) struct Quantize<Q>(PhantomData<Q>);

impl<Q: Quantizer> Prologue for Quantize<Q> {
    #[inline(always)]
    fn run(params: U32Buffer<6>) {
        let (n, shift) = (params.get(5), params.get(3));
        Q::quantize(Plain, n, params.get(2) << shift, shift);
    }
}

/// 合并注意力各段（CPU `merge_partial` 按段的顺序，再 `finish_partial`）后量化。
/// 缓冲区 2 为 partials：[段][Q 头][最大值, 权重之和, head_dim 维]；缓冲区 7 为 step。
/// 参数 5 为 n（q_dim），7 为 heads，8 为 log2(head_dim)。
///
/// 每段的 old、new 系数与最后的权重之和只取决于头，先由每个头的一个线程按段的顺序算好放进共享内存；
/// 每个输出维度再按同样的顺序 value = value × old + u × new，最后除以权重之和。
pub(crate) struct Merge<Q>(PhantomData<Q>);

/// 每个头每段的 (old, new) 与权重之和：[头][段] 两个 f32，之后是每个头的权重之和。
type Factors = SharedF32<8, 1056>;
/// Factors 中每个头最多的段数（上下文 ≤ 16 × 256）。
const MAX_CHUNKS: u32 = 16;

impl<Q: Quantizer> Prologue for Merge<Q> {
    #[inline(always)]
    fn run(params: U32Buffer<6>) {
        let partials = F32Buffer::<2>;
        let factors = Factors {};
        let staging = Terms {};
        let (n, shift) = (params.get(5), params.get(3));
        let (heads, head_shift) = (params.get(7), params.get(8));
        let head_dim = 1u32 << head_shift;
        let width = head_dim + 2;
        let used = (U32Buffer::<7>.get(0) + 1 + CHUNK - 1) / CHUNK;
        let local = local_id(0);
        if local < heads {
            let mut state_max = partials.get(local * width);
            let mut state_total = partials.get(local * width + 1);
            let mut chunk = 1u32;
            while chunk < used {
                let slot = (chunk * heads + local) * width;
                let partial_max = partials.get(slot);
                let maximum = max(state_max, partial_max);
                let old = attention_weight(state_max - maximum);
                let new = attention_weight(partial_max - maximum);
                state_max = maximum;
                state_total = state_total * old + partials.get(slot + 1) * new;
                factors.set((local * MAX_CHUNKS + chunk) * 2, old);
                factors.set((local * MAX_CHUNKS + chunk) * 2 + 1, new);
                chunk += 1;
            }
            factors.set(heads * MAX_CHUNKS * 2 + local, state_total);
        }
        barrier();
        let mut index = local;
        while index < n {
            let (head, d) = (index >> head_shift, index & (head_dim - 1));
            let mut value = partials.get(head * width + 2 + d);
            let mut chunk = 1u32;
            while chunk < used {
                let old = factors.get((head * MAX_CHUNKS + chunk) * 2);
                let new = factors.get((head * MAX_CHUNKS + chunk) * 2 + 1);
                value = value * old + partials.get((chunk * heads + head) * width + 2 + d) * new;
                chunk += 1;
            }
            staging.set(
                padded(index),
                value / factors.get(heads * MAX_CHUNKS * 2 + head),
            );
            index += MATVEC;
        }
        barrier();
        Q::quantize(Staged, n, params.get(2) << shift, shift);
    }
}

/// 已经量化好的激活（prefill 的 `norm_rows` 的输出：码为 f32）：缓冲区 2 为码，3 为每块还原系数。
/// 只把码打包进共享内存（LM Head 有几千组，每组各算一遍 RMSNorm 太慢）。
struct Loaded;

impl Prologue for Loaded {
    #[inline(always)]
    fn run(params: U32Buffer<6>) {
        let (codes, code_scales) = (Codes {}, CodeScales {});
        let (blocks, shift) = (params.get(2), params.get(3));
        let words = (blocks << shift) / 4;
        let values = F32Buffer::<2>;
        let local = local_id(0);
        let mut word = local;
        while word < words {
            let packed = ((to_i32(values.get(word * 4)) as u32) & 0xff)
                | (((to_i32(values.get(word * 4 + 1)) as u32) & 0xff) << 8)
                | (((to_i32(values.get(word * 4 + 2)) as u32) & 0xff) << 16)
                | (((to_i32(values.get(word * 4 + 3)) as u32) & 0xff) << 24);
            codes.set(word, packed);
            word += MATVEC;
        }
        let mut block = local;
        while block < blocks {
            code_scales.set(block, F32Buffer::<3>.get(block));
            block += MATVEC;
        }
        barrier();
    }
}

/// INT8 权重 × INT8 激活（CPU `Q8Matrix::row_scalar`）：每块先算精确的整数点积，
/// 再按块的顺序累加 `点积 × (权重系数 × 激活系数)`。
///
/// 先由 P 计算并量化激活（写入共享内存，每组各算一遍，省去单独的调度）。权重为分块布局
/// （见 [`tiled_int8_word`]）：每组 256 个线程算 R 行，每个线程独自算若干整块的点积（读 16 字节，
/// 相邻线程读相邻地址；块长是常量，一块的读取全部展开，每次处理两段），乘上系数后写入共享内存；
/// 最后每行一个线程按块的顺序求和，由 EPILOGUE 写出：0 写出（参数 4 非零时加偏置），1 加到输出上
/// （残差），2 SwiGLU（组内前 R/2 行为 gate、后 R/2 行为对应的 up，输出 silu(gate) × up）。
///
/// 缓冲区：0 码（u32x4），1 还原系数，2 输入，3 范数权重，4 输出，5 偏置，6 参数，7 step。
/// 参数：[rows（SwiGLU 时为输出个数）, row_shift, blocks, block_shift, 偏置, n, eps 的位, heads,
/// log2(head_dim)]。R × blocks ≤ 2048，补齐到整块的激活长度 ≤ 6144。
#[inline(always)]
fn matvec<const VECTORS: u32, D: Dot4, P: Prologue, const EPILOGUE: u32>() {
    let params = U32Buffer::<6>;
    P::run(params);
    let local = local_id(0);
    let (rows, row_shift, blocks) = (params.get(0), params.get(1), params.get(2));
    let group = group_id(0);
    let rows_per_group = 1u32 << row_shift;
    let items = rows_per_group * blocks;
    let chunks = (items + MATVEC - 1) / MATVEC;
    let shape = Shape {
        group,
        local,
        row_shift,
        blocks,
        items,
        chunks,
    };
    let mut chunk = 0u32;
    while chunk + 2 <= chunks {
        let first = shape.dot::<VECTORS, D>(chunk);
        let second = shape.dot::<VECTORS, D>(chunk + 1);
        shape.term(chunk, first);
        shape.term(chunk + 1, second);
        chunk += 2;
    }
    if chunk < chunks {
        let dot = shape.dot::<VECTORS, D>(chunk);
        shape.term(chunk, dot);
    }
    barrier();
    let terms = Terms {};
    let mut total = 0.0f32;
    if local < rows_per_group {
        let mut block = 0u32;
        while block < blocks {
            total += terms.get((block << row_shift) + local);
            block += 1;
        }
    }
    let output = F32Buffer::<4>;
    if EPILOGUE == 2 {
        let totals = RowTotals {};
        if local < rows_per_group {
            totals.set(local, total);
        }
        barrier();
        let half = rows_per_group / 2;
        let target = group * half + local;
        if local < half && target < rows {
            output.set(target, silu(totals.get(local)) * totals.get(half + local));
        }
    } else {
        let target = group * rows_per_group + local;
        if local < rows_per_group && target < rows {
            if EPILOGUE == 1 {
                output.set(target, output.get(target) + total);
            } else if params.get(4) != 0 {
                output.set(target, total + F32Buffer::<5>.get(target));
            } else {
                output.set(target, total);
            }
        }
    }
}

/// Q/K/V（与 INT8 的 LM Head）：RMSNorm，写出（可加偏置）。块长 64。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm() {
    matvec::<4, Expanded, Norm<Blocks>, 0>();
}

/// 块长 32 的 [`matvec_norm`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm32() {
    matvec::<2, Expanded, Norm<Blocks>, 0>();
}

/// gate/up：RMSNorm，SwiGLU。块长 64。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm_swiglu() {
    matvec::<4, Expanded, Norm<Blocks>, 2>();
}

/// 块长 32 的 [`matvec_norm_swiglu`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm_swiglu32() {
    matvec::<2, Expanded, Norm<Blocks>, 2>();
}

/// down_proj：量化 SwiGLU 的输出，加到残差上。块长 64。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_quantize_add() {
    matvec::<4, Expanded, Quantize<Blocks>, 1>();
}

/// 块长 32 的 [`matvec_quantize_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_quantize_add32() {
    matvec::<2, Expanded, Quantize<Blocks>, 1>();
}

/// o_proj：合并注意力各段并量化，加到残差上。块长 64。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_merge_add() {
    matvec::<4, Expanded, Merge<Blocks>, 1>();
}

/// 块长 32 的 [`matvec_merge_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_merge_add32() {
    matvec::<2, Expanded, Merge<Blocks>, 1>();
}

/// INT8 的 LM Head：激活已由 `norm_rows` 量化好。块长 64。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_loaded() {
    matvec::<4, Expanded, Loaded, 0>();
}

/// 块长 32 的 [`matvec_loaded`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_loaded32() {
    matvec::<2, Expanded, Loaded, 0>();
}

/// 用整数点积指令的 [`matvec_norm`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm_dot() {
    matvec::<4, Packed, Norm<Blocks>, 0>();
}

/// 用整数点积指令的 [`matvec_norm32`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm32_dot() {
    matvec::<2, Packed, Norm<Blocks>, 0>();
}

/// 用整数点积指令的 [`matvec_norm_swiglu`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm_swiglu_dot() {
    matvec::<4, Packed, Norm<Blocks>, 2>();
}

/// 用整数点积指令的 [`matvec_norm_swiglu32`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_norm_swiglu32_dot() {
    matvec::<2, Packed, Norm<Blocks>, 2>();
}

/// 用整数点积指令的 [`matvec_quantize_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_quantize_add_dot() {
    matvec::<4, Packed, Quantize<Blocks>, 1>();
}

/// 用整数点积指令的 [`matvec_quantize_add32`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_quantize_add32_dot() {
    matvec::<2, Packed, Quantize<Blocks>, 1>();
}

/// 用整数点积指令的 [`matvec_merge_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_merge_add_dot() {
    matvec::<4, Packed, Merge<Blocks>, 1>();
}

/// 用整数点积指令的 [`matvec_merge_add32`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_merge_add32_dot() {
    matvec::<2, Packed, Merge<Blocks>, 1>();
}

/// 用整数点积指令的 [`matvec_loaded`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_loaded_dot() {
    matvec::<4, Packed, Loaded, 0>();
}

/// 用整数点积指令的 [`matvec_loaded32`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_loaded32_dot() {
    matvec::<2, Packed, Loaded, 0>();
}

#[inline(always)]
pub(crate) fn min_u32(left: u32, right: u32) -> u32 {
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
/// （CPU `apply_rope_table`）；Q 写回 qkv，K 写入缓存。V 只写入缓存。f16 缓存（INT8 模型）
/// 两个 f16 打包成一个 u32，f32 缓存（f32 模型）每个 u32 存一个 f32 的位。
/// 缓冲区：0 qkv（f32：Q、K、V 依次排列），1 范数权重（q_norm 后接 k_norm），
/// 2 RoPE 表（[位置][head_dim/2] 个 (sin, cos)），3 KV 缓存（u32：K 在前，V 从 v_offset 个 u32 起），
/// 4 step，5 参数 [heads, kv_heads, head_dim, 容量, qk_norm, rope_mode（0 前后两半，1 相邻两个），
/// eps 的位, v_offset]。head_dim 为偶数且不超过 256。
///
/// 两种权重、K 与 V 各放在同一个缓冲区里按偏移区分：按条件在两个缓冲区之间选择会让优化器生成
/// 指针的 phi，Vulkan 的 SPIR-V 不允许。
#[unsafe(no_mangle)]
pub extern "C" fn qk_rope_cache() {
    qk_rope_cache_with::<false>();
}

/// f32 缓存的 [`qk_rope_cache`]。
#[unsafe(no_mangle)]
pub extern "C" fn qk_rope_cache_f32() {
    qk_rope_cache_with::<true>();
}

#[inline(always)]
fn qk_rope_cache_with<const F32: bool>() {
    let (qkv, norms, table) = (F32Buffer::<0>, F32Buffer::<1>, F32Buffer::<2>);
    let (cache, step, params) = (U32Buffer::<3>, U32Buffer::<4>, U32Buffer::<5>);
    let values = Head {};
    let lanes = HeadLanes {};
    let local = local_id(0);
    let (heads, kv_heads, head_dim, capacity) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    let (normalize, mode, epsilon) = (params.get(4), params.get(5), from_bits(params.get(6)));
    let v_offset = params.get(7);
    // 组 (头, token)：第 t 个 token 在位置 step[0] + t，qkv 每个 token 一行。
    let token = group_id(1);
    let position = step.get(0) + token;
    let head = group_id(0);
    let half = head_dim / 2;
    let is_query = head < heads;
    let is_key = !is_query && head < heads + kv_heads;
    let rotate = is_query | is_key;
    let start = token * (heads + 2 * kv_heads) * head_dim + head * head_dim;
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
    } else if F32 {
        let mut d = local;
        while d < head_dim {
            cache.set(
                cache_base + (kv_head * capacity + position) * head_dim + d,
                to_bits(values.get(d)),
            );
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

/// f32 缓存的 [`key_dot`]：16 字节是 4 个 f32，每次前进 16 维读 4 个 16 字节。
#[inline(always)]
fn key_dot_f32(keys: U32x4Buffer<1>, query: Query, row: u32, head_dim: u32) -> f32 {
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h0, mut h1, mut h2, mut h3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h4, mut h5, mut h6, mut h7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut offset = 0u32;
    while offset < head_dim {
        let unit = row + offset / 4;
        let (a0, a1, a2, a3) = (
            from_bits(keys.get::<0>(unit)),
            from_bits(keys.get::<1>(unit)),
            from_bits(keys.get::<2>(unit)),
            from_bits(keys.get::<3>(unit)),
        );
        let (a4, a5, a6, a7) = (
            from_bits(keys.get::<0>(unit + 1)),
            from_bits(keys.get::<1>(unit + 1)),
            from_bits(keys.get::<2>(unit + 1)),
            from_bits(keys.get::<3>(unit + 1)),
        );
        let (b0, b1, b2, b3) = (
            from_bits(keys.get::<0>(unit + 2)),
            from_bits(keys.get::<1>(unit + 2)),
            from_bits(keys.get::<2>(unit + 2)),
            from_bits(keys.get::<3>(unit + 2)),
        );
        let (b4, b5, b6, b7) = (
            from_bits(keys.get::<0>(unit + 3)),
            from_bits(keys.get::<1>(unit + 3)),
            from_bits(keys.get::<2>(unit + 3)),
            from_bits(keys.get::<3>(unit + 3)),
        );
        l0 += query.get(offset) * a0;
        l1 += query.get(offset + 1) * a1;
        l2 += query.get(offset + 2) * a2;
        l3 += query.get(offset + 3) * a3;
        l4 += query.get(offset + 4) * a4;
        l5 += query.get(offset + 5) * a5;
        l6 += query.get(offset + 6) * a6;
        l7 += query.get(offset + 7) * a7;
        h0 += query.get(offset + 8) * b0;
        h1 += query.get(offset + 9) * b1;
        h2 += query.get(offset + 10) * b2;
        h3 += query.get(offset + 11) * b3;
        h4 += query.get(offset + 12) * b4;
        h5 += query.get(offset + 13) * b5;
        h6 += query.get(offset + 14) * b6;
        h7 += query.get(offset + 15) * b7;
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

/// V 第 position 行第 d 维。f16 缓存每行 head_dim / 2 个 u32，f32 缓存每行 head_dim 个。
#[inline(always)]
fn value_at<const F32: bool>(
    values: U32Buffer<2>,
    base: u32,
    position: u32,
    head_dim: u32,
    d: u32,
) -> f32 {
    if F32 {
        from_bits(values.get(base + position * head_dim + d))
    } else {
        let word = values.get(base + position * (head_dim / 2) + d / 2);
        if d % 2 == 0 {
            unpack_half::<0>(word)
        } else {
            unpack_half::<1>(word)
        }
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
/// 4 step，5 参数 [heads, kv_heads, head_dim, 容量, ⌈2^16 / group⌉, 未用, scale 的位, v_offset]。
/// head_dim 为 16 的倍数且不超过 256；每个 KV 头对应 group 个 Q 头。
#[unsafe(no_mangle)]
pub extern "C" fn attention() {
    attention_with::<false>();
}

/// f32 缓存的 [`attention`]（CPU `chunk_blocked_f32`，与 f16 缓存的运算顺序相同）。
#[unsafe(no_mangle)]
pub extern "C" fn attention_f32() {
    attention_with::<true>();
}

#[inline(always)]
fn attention_with<const F32: bool>() {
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
    let (group_magic, scale, v_offset) = (params.get(4), from_bits(params.get(6)), params.get(7));
    // 组 (段, Q 头, token)：第 t 个 token 看到位置 0..=step[0] + t。
    let (chunk, head, token) = (group_id(0), group_id(1), group_id(2));
    // head / group：group_magic = ⌈2^16 / group⌉，head × (group − 1) < 2^16 时精确。
    let kv_head = (head * group_magic) >> 16;
    let count = step.get(0) + token + 1;
    let kv_heads = params.get(1);
    let chunks = (capacity + CHUNK - 1) / CHUNK;
    let begin = chunk * CHUNK;
    let length = if count <= begin {
        0
    } else if count - begin < CHUNK {
        count - begin
    } else {
        CHUNK
    };
    let row = token * (heads + 2 * kv_heads) * head_dim;
    // 空段（count ≤ begin）在 finish_rows / Merge 中不会被读取，直接跳过全部显存读与屏障。
    if length > 0 {
        let mut d = local;
        while d < head_dim {
            query.set(d, qkv.get(row + head * head_dim + d));
            d += 128;
        }
        barrier();
        // 分数：每个线程两个位置，16 字节向量化加载（零循环内屏障）。
        let vectors = if F32 { head_dim / 4 } else { head_dim / 8 };
        let mut candidate = f32::NEG_INFINITY;
        let mut j = local;
        while j < length {
            let row = (kv_head * capacity + begin + j) * vectors;
            let dot = if F32 {
                key_dot_f32(keys, query, row, head_dim)
            } else {
                key_dot(keys, query, row, head_dim)
            };
            let score = dot * scale;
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
        let row_words = if F32 { head_dim } else { head_dim / 2 };
        let base = v_offset + (kv_head * capacity + begin) * row_words;
        let width = head_dim + 2;
        let slot = ((token * chunks + chunk) * heads + head) * width;
        let mut d = local;
        while d < head_dim {
            let mut sum = 0.0f32;
            let mut j = 0u32;
            while j + 8 <= length {
                let (v0, v1, v2, v3) = (
                    value_at::<F32>(values, base, j, head_dim, d),
                    value_at::<F32>(values, base, j + 1, head_dim, d),
                    value_at::<F32>(values, base, j + 2, head_dim, d),
                    value_at::<F32>(values, base, j + 3, head_dim, d),
                );
                let (v4, v5, v6, v7) = (
                    value_at::<F32>(values, base, j + 4, head_dim, d),
                    value_at::<F32>(values, base, j + 5, head_dim, d),
                    value_at::<F32>(values, base, j + 6, head_dim, d),
                    value_at::<F32>(values, base, j + 7, head_dim, d),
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
                sum += probabilities.get(j) * value_at::<F32>(values, base, j, head_dim, d);
                j += 1;
            }
            partials.set(slot + 2 + d, sum);
            d += 128;
        }
        if local == 0 {
            partials.set(slot, maximum);
            partials.set(slot + 1, total);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 批量 Prefill 分块注意力（8 个查询 token 共享同一段 K/V 合并读取，步长 129 零 bank 冲突，严格 0-ULP 逐位一致）

const PREF_STRIDE: u32 = 129;
type PrefQ = SharedF32<13, 1032>; // 8 queries * 129 stride (零 half-warp bank 冲突)
type PrefK = SharedF32<14, 2064>; // 16 keys * 129 stride (消除 16-way bank 冲突)
type PrefP = SharedF32<15, 2048>; // 8 queries * 256 chunk positions (8 KB)
type PrefRed = SharedF32<16, 128>; // 8 queries * 16 lanes (0.5 KB)

/// 共享内存中 16 路点积（严格复现 `key_dot` / CPU `dot_rows` 的 `l0..l7 / h0..h7 + sum_lanes` 顺序）。
#[inline(always)]
fn key_dot_shared(q_base: u32, k_base: u32, head_dim: u32) -> f32 {
    let (pq, pk) = (PrefQ {}, PrefK {});
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h0, mut h1, mut h2, mut h3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h4, mut h5, mut h6, mut h7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut offset = 0u32;
    while offset < head_dim {
        let qo = q_base + offset;
        let ko = k_base + offset;
        l0 += pq.get(qo) * pk.get(ko);
        l1 += pq.get(qo + 1) * pk.get(ko + 1);
        l2 += pq.get(qo + 2) * pk.get(ko + 2);
        l3 += pq.get(qo + 3) * pk.get(ko + 3);
        l4 += pq.get(qo + 4) * pk.get(ko + 4);
        l5 += pq.get(qo + 5) * pk.get(ko + 5);
        l6 += pq.get(qo + 6) * pk.get(ko + 6);
        l7 += pq.get(qo + 7) * pk.get(ko + 7);
        h0 += pq.get(qo + 8) * pk.get(ko + 8);
        h1 += pq.get(qo + 9) * pk.get(ko + 9);
        h2 += pq.get(qo + 10) * pk.get(ko + 10);
        h3 += pq.get(qo + 11) * pk.get(ko + 11);
        h4 += pq.get(qo + 12) * pk.get(ko + 12);
        h5 += pq.get(qo + 13) * pk.get(ko + 13);
        h6 += pq.get(qo + 14) * pk.get(ko + 14);
        h7 += pq.get(qo + 15) * pk.get(ko + 15);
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

#[inline(always)]
fn query_chunk_len(step0: u32, first_token: u32, q: u32, tokens: u32, begin: u32) -> u32 {
    let tok = first_token + q;
    if tok >= tokens {
        0
    } else {
        let count = step0 + tok + 1;
        if count <= begin {
            0
        } else {
            min_u32(count - begin, CHUNK)
        }
    }
}

/// 批量 prefill 分块注意力（f16 KV 缓存：4 查询 × 32 键打包 f16 共享内存，仅 14.8 KB SMEM = 3 blocks/SM，
/// 2× 更少 K-SMEM 读取、2× 更少屏障，严格 0-ULP 逐位一致；head_dim ≤ 128）。
/// 绑定与 `attention` 相同，参数[5] 为本批 tokens 数；调度组为 (chunks, heads, ceil(tokens / 4))。
type PrefQ4 = SharedF32<18, 516>; // 4 queries * 129 stride (2.0 KB)
type PrefK32U32 = SharedU32<19, 2080>; // 32 keys * 65 u32 packed f16 (8.3 KB, 步长 65 零 bank 冲突)
type PrefP4 = SharedF32<20, 1024>; // 4 queries * 256 chunk positions (4.0 KB)
type PrefRed4 = SharedF32<21, 128>; // 4 queries * 32 lanes (0.5 KB)

const PREF_K32_STRIDE: u32 = 65;

/// 共享内存中 16 路打包 f16 点积（每次 LDS.32 读 2 个 f16，严格复现 `key_dot` 顺序）。
#[inline(always)]
fn key_dot_shared_f16(q_base: u32, k_base: u32, head_dim: u32) -> f32 {
    let (pq, pk) = (PrefQ4 {}, PrefK32U32 {});
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h0, mut h1, mut h2, mut h3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h4, mut h5, mut h6, mut h7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut offset = 0u32;
    while offset < head_dim {
        let qo = q_base + offset;
        let ko = k_base + (offset >> 1);
        let (w0, w1, w2, w3) = (pk.get(ko), pk.get(ko + 1), pk.get(ko + 2), pk.get(ko + 3));
        let (w4, w5, w6, w7) = (
            pk.get(ko + 4),
            pk.get(ko + 5),
            pk.get(ko + 6),
            pk.get(ko + 7),
        );
        l0 += pq.get(qo) * unpack_half::<0>(w0);
        l1 += pq.get(qo + 1) * unpack_half::<1>(w0);
        l2 += pq.get(qo + 2) * unpack_half::<0>(w1);
        l3 += pq.get(qo + 3) * unpack_half::<1>(w1);
        l4 += pq.get(qo + 4) * unpack_half::<0>(w2);
        l5 += pq.get(qo + 5) * unpack_half::<1>(w2);
        l6 += pq.get(qo + 6) * unpack_half::<0>(w3);
        l7 += pq.get(qo + 7) * unpack_half::<1>(w3);
        h0 += pq.get(qo + 8) * unpack_half::<0>(w4);
        h1 += pq.get(qo + 9) * unpack_half::<1>(w4);
        h2 += pq.get(qo + 10) * unpack_half::<0>(w5);
        h3 += pq.get(qo + 11) * unpack_half::<1>(w5);
        h4 += pq.get(qo + 12) * unpack_half::<0>(w6);
        h5 += pq.get(qo + 13) * unpack_half::<1>(w6);
        h6 += pq.get(qo + 14) * unpack_half::<0>(w7);
        h7 += pq.get(qo + 15) * unpack_half::<1>(w7);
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

#[unsafe(no_mangle)]
pub extern "C" fn attention_prefill() {
    let (qkv, keys, values, partials) = (
        F32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
    );
    let (step, params) = (U32Buffer::<4>, U32Buffer::<5>);
    let (pq, pk, pp, pred) = (PrefQ4 {}, PrefK32U32 {}, PrefP4 {}, PrefRed4 {});
    let local = local_id(0);
    let (heads, kv_heads, head_dim, capacity) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    let (group_magic, tokens, scale, v_offset) = (
        params.get(4),
        params.get(5),
        from_bits(params.get(6)),
        params.get(7),
    );
    let (chunk, head, q_tile) = (group_id(0), group_id(1), group_id(2));
    let kv_head = (head * group_magic) >> 16;
    let first_token = q_tile * 4;
    let last_token = min_u32(first_token + 3, tokens - 1);
    let step0 = step.get(0);
    let begin = chunk * CHUNK;
    let max_count = step0 + last_token + 1;

    if begin < max_count {
        let max_len = min_u32(max_count - begin, CHUNK);
        let qkv_stride = (heads + 2 * kv_heads) * head_dim;
        let q_shift = if head_dim == 128 {
            7u32
        } else if head_dim == 64 {
            6
        } else if head_dim == 32 {
            5
        } else {
            4
        };
        let q_mask = head_dim - 1;
        let mut idx = local;
        while idx < (head_dim << 2) {
            let q = idx >> q_shift;
            let d = idx & q_mask;
            let tok = min_u32(first_token + q, tokens - 1);
            pq.set(
                q * PREF_STRIDE + d,
                qkv.get(tok * qkv_stride + head * head_dim + d),
            );
            idx += 128;
        }
        barrier();

        // 2. 按 32 个 K 位置分块加载打包 f16，128 线程并行算 4×32=128 组精确点积（每段最多 8 轮）。
        let row_words = head_dim / 2;
        let row_shift = q_shift - 1;
        let row_mask = row_words - 1;
        let k_head_base = (kv_head * capacity + begin) * row_words;
        let q_idx = local >> 5; // 0..4
        let k_sub = local & 31; // 0..32
        let mut k_base = 0u32;
        while k_base < max_len {
            let tile_k = min_u32(32, max_len - k_base);
            let total_words = tile_k << row_shift;
            let mut w_idx = local;
            while w_idx < total_words {
                let ks = w_idx >> row_shift;
                let w_off = w_idx & row_mask;
                pk.set(
                    ks * PREF_K32_STRIDE + w_off,
                    keys.get(k_head_base + ((k_base + ks) << row_shift) + w_off),
                );
                w_idx += 128;
            }
            barrier();
            let j = k_base + k_sub;
            if j < max_len {
                let score =
                    key_dot_shared_f16(q_idx * PREF_STRIDE, k_sub * PREF_K32_STRIDE, head_dim)
                        * scale;
                pp.set(q_idx * 256 + j, score);
            }
            barrier();
            k_base += 32;
        }

        // 3. 4 个查询并行算最大值、attention_weight 与 CPU 同序 8 路权重和。
        let chunks = (capacity + CHUNK - 1) / CHUNK;
        let width = head_dim + 2;
        let q_len = query_chunk_len(step0, first_token, q_idx, tokens, begin);
        let mut cand = f32::NEG_INFINITY;
        let mut j = k_sub;
        while j < q_len {
            cand = max(cand, pp.get(q_idx * 256 + j));
            j += 32;
        }
        pred.set(q_idx * 32 + k_sub, cand);
        barrier();
        let mut maximum = pred.get(q_idx * 32);
        let mut lane = 1u32;
        while lane < 32 {
            maximum = max(maximum, pred.get(q_idx * 32 + lane));
            lane += 1;
        }
        let mut j = k_sub;
        while j < q_len {
            pp.set(
                q_idx * 256 + j,
                attention_weight(pp.get(q_idx * 256 + j) - maximum),
            );
            j += 32;
        }
        barrier();
        let full = q_len / 8;
        if k_sub < 8 {
            let mut sum_lane = 0.0f32;
            let mut c = 0u32;
            while c < full {
                sum_lane += pp.get(q_idx * 256 + c * 8 + k_sub);
                c += 1;
            }
            pred.set(q_idx * 32 + k_sub, sum_lane);
        }
        barrier();
        if k_sub == 0 && q_len > 0 {
            let mut total = sum_lanes(
                pred.get(q_idx * 32),
                pred.get(q_idx * 32 + 1),
                pred.get(q_idx * 32 + 2),
                pred.get(q_idx * 32 + 3),
                pred.get(q_idx * 32 + 4),
                pred.get(q_idx * 32 + 5),
                pred.get(q_idx * 32 + 6),
                pred.get(q_idx * 32 + 7),
            );
            let mut rest = full * 8;
            while rest < q_len {
                total += pp.get(q_idx * 256 + rest);
                rest += 1;
            }
            let slot = (((first_token + q_idx) * chunks + chunk) * heads + head) * width;
            partials.set(slot, maximum);
            partials.set(slot + 1, total);
        }

        // 4. 合并读取 V，每个 V[j][d] 复用于 4 个查询（仅 4 个累加器，极低寄存器占用）。
        let len0 = query_chunk_len(step0, first_token, 0, tokens, begin);
        let len1 = query_chunk_len(step0, first_token, 1, tokens, begin);
        let len2 = query_chunk_len(step0, first_token, 2, tokens, begin);
        let len3 = query_chunk_len(step0, first_token, 3, tokens, begin);
        if local < head_dim {
            let d = local;
            let v_base = v_offset + k_head_base;
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut j = 0u32;
            let min_len = min_u32(min_u32(len0, len1), min_u32(len2, len3));
            while j + 4 <= min_len {
                let v0 = value_at::<false>(values, v_base, j, head_dim, d);
                let v1 = value_at::<false>(values, v_base, j + 1, head_dim, d);
                let v2 = value_at::<false>(values, v_base, j + 2, head_dim, d);
                let v3 = value_at::<false>(values, v_base, j + 3, head_dim, d);
                s0 += pp.get(j) * v0;
                s0 += pp.get(j + 1) * v1;
                s0 += pp.get(j + 2) * v2;
                s0 += pp.get(j + 3) * v3;
                s1 += pp.get(256 + j) * v0;
                s1 += pp.get(256 + j + 1) * v1;
                s1 += pp.get(256 + j + 2) * v2;
                s1 += pp.get(256 + j + 3) * v3;
                s2 += pp.get(512 + j) * v0;
                s2 += pp.get(512 + j + 1) * v1;
                s2 += pp.get(512 + j + 2) * v2;
                s2 += pp.get(512 + j + 3) * v3;
                s3 += pp.get(768 + j) * v0;
                s3 += pp.get(768 + j + 1) * v1;
                s3 += pp.get(768 + j + 2) * v2;
                s3 += pp.get(768 + j + 3) * v3;
                j += 4;
            }
            while j < max_len {
                let v = value_at::<false>(values, v_base, j, head_dim, d);
                if j < len0 {
                    s0 += pp.get(j) * v;
                }
                if j < len1 {
                    s1 += pp.get(256 + j) * v;
                }
                if j < len2 {
                    s2 += pp.get(512 + j) * v;
                }
                if j < len3 {
                    s3 += pp.get(768 + j) * v;
                }
                j += 1;
            }
            if len0 > 0 {
                partials.set(
                    ((first_token * chunks + chunk) * heads + head) * width + 2 + d,
                    s0,
                );
            }
            if len1 > 0 {
                partials.set(
                    (((first_token + 1) * chunks + chunk) * heads + head) * width + 2 + d,
                    s1,
                );
            }
            if len2 > 0 {
                partials.set(
                    (((first_token + 2) * chunks + chunk) * heads + head) * width + 2 + d,
                    s2,
                );
            }
            if len3 > 0 {
                partials.set(
                    (((first_token + 3) * chunks + chunk) * heads + head) * width + 2 + d,
                    s3,
                );
            }
        }
    }
}

/// f32 KV 缓存的批量 prefill 分块注意力（调度组为 (chunks, heads, ceil(tokens / 8))）。
#[unsafe(no_mangle)]
pub extern "C" fn attention_prefill_f32() {
    attention_prefill_with::<true>();
}

#[inline(always)]
fn attention_prefill_with<const F32: bool>() {
    let (qkv, keys, values, partials) = (
        F32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
    );
    let (step, params) = (U32Buffer::<4>, U32Buffer::<5>);
    let (pq, pk, pp, pred) = (PrefQ {}, PrefK {}, PrefP {}, PrefRed {});
    let local = local_id(0);
    let (heads, kv_heads, head_dim, capacity) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    let (group_magic, tokens, scale, v_offset) = (
        params.get(4),
        params.get(5),
        from_bits(params.get(6)),
        params.get(7),
    );
    let (chunk, head, q_tile) = (group_id(0), group_id(1), group_id(2));
    let kv_head = (head * group_magic) >> 16;
    let first_token = q_tile * 8;
    let last_token = min_u32(first_token + 7, tokens - 1);
    let step0 = step.get(0);
    let begin = chunk * CHUNK;
    let max_count = step0 + last_token + 1;

    // 整块 8 个查询 token 全部在因果段之前时，零显存读零屏障跳过。
    if begin < max_count {
        let max_len = min_u32(max_count - begin, CHUNK);
        let qkv_stride = (heads + 2 * kv_heads) * head_dim;
        // 1. 协作合并读取 8 个 Q 向量进共享内存（head_dim ∈ {16, 32, 64, 128}，无运行时除法）。
        let q_shift = if head_dim == 128 {
            7u32
        } else if head_dim == 64 {
            6
        } else if head_dim == 32 {
            5
        } else {
            4
        };
        let q_mask = head_dim - 1;
        let mut idx = local;
        while idx < (head_dim << 3) {
            let q = idx >> q_shift;
            let d = idx & q_mask;
            let tok = min_u32(first_token + q, tokens - 1);
            pq.set(
                q * PREF_STRIDE + d,
                qkv.get(tok * qkv_stride + head * head_dim + d),
            );
            idx += 128;
        }
        barrier();

        // 2. 按 16 个 K 位置分块合并读取 K，并同时算出 8×16=128 组精确点积（128 线程满载、零 bank 冲突）。
        let row_words = if F32 { head_dim } else { head_dim / 2 };
        let row_shift = if F32 { q_shift } else { q_shift - 1 };
        let row_mask = row_words - 1;
        let k_head_base = (kv_head * capacity + begin) * row_words;
        let q_idx = local >> 4;
        let k_sub = local & 15;
        let mut k_base = 0u32;
        while k_base < max_len {
            let tile_k = min_u32(16, max_len - k_base);
            let total_words = tile_k << row_shift;
            let mut w_idx = local;
            while w_idx < total_words {
                let ks = w_idx >> row_shift;
                let w_off = w_idx & row_mask;
                let word = keys.get(k_head_base + ((k_base + ks) << row_shift) + w_off);
                if F32 {
                    pk.set(ks * PREF_STRIDE + w_off, from_bits(word));
                } else {
                    pk.set(ks * PREF_STRIDE + w_off * 2, unpack_half::<0>(word));
                    pk.set(ks * PREF_STRIDE + w_off * 2 + 1, unpack_half::<1>(word));
                }
                w_idx += 128;
            }
            barrier();
            let j = k_base + k_sub;
            if j < max_len {
                let score =
                    key_dot_shared(q_idx * PREF_STRIDE, k_sub * PREF_STRIDE, head_dim) * scale;
                pp.set(q_idx * 256 + j, score);
            }
            barrier();
            k_base += 16;
        }

        // 3. 8 个查询并行计算精确最大值、attention_weight 与 CPU 同序 8 路权重和。
        let chunks = (capacity + CHUNK - 1) / CHUNK;
        let width = head_dim + 2;
        let q_len = query_chunk_len(step0, first_token, q_idx, tokens, begin);
        let mut cand = f32::NEG_INFINITY;
        let mut j = k_sub;
        while j < q_len {
            cand = max(cand, pp.get(q_idx * 256 + j));
            j += 16;
        }
        pred.set(q_idx * 16 + k_sub, cand);
        barrier();
        let mut maximum = pred.get(q_idx * 16);
        let mut lane = 1u32;
        while lane < 16 {
            maximum = max(maximum, pred.get(q_idx * 16 + lane));
            lane += 1;
        }
        let mut j = k_sub;
        while j < q_len {
            pp.set(
                q_idx * 256 + j,
                attention_weight(pp.get(q_idx * 256 + j) - maximum),
            );
            j += 16;
        }
        barrier();
        let full = q_len / 8;
        if k_sub < 8 {
            let mut sum_lane = 0.0f32;
            let mut c = 0u32;
            while c < full {
                sum_lane += pp.get(q_idx * 256 + c * 8 + k_sub);
                c += 1;
            }
            pred.set(q_idx * 16 + k_sub, sum_lane);
        }
        barrier();
        if k_sub == 0 && q_len > 0 {
            let mut total = sum_lanes(
                pred.get(q_idx * 16),
                pred.get(q_idx * 16 + 1),
                pred.get(q_idx * 16 + 2),
                pred.get(q_idx * 16 + 3),
                pred.get(q_idx * 16 + 4),
                pred.get(q_idx * 16 + 5),
                pred.get(q_idx * 16 + 6),
                pred.get(q_idx * 16 + 7),
            );
            let mut rest = full * 8;
            while rest < q_len {
                total += pp.get(q_idx * 256 + rest);
                rest += 1;
            }
            let slot = (((first_token + q_idx) * chunks + chunk) * heads + head) * width;
            partials.set(slot, maximum);
            partials.set(slot + 1, total);
        }

        // 4. 按维度 d = local 合并读取 V，每个 V[j][d] 在寄存器中复用于全部 8 个查询（严格顺序累加）。
        let len0 = query_chunk_len(step0, first_token, 0, tokens, begin);
        let len1 = query_chunk_len(step0, first_token, 1, tokens, begin);
        let len2 = query_chunk_len(step0, first_token, 2, tokens, begin);
        let len3 = query_chunk_len(step0, first_token, 3, tokens, begin);
        let len4 = query_chunk_len(step0, first_token, 4, tokens, begin);
        let len5 = query_chunk_len(step0, first_token, 5, tokens, begin);
        let len6 = query_chunk_len(step0, first_token, 6, tokens, begin);
        let len7 = query_chunk_len(step0, first_token, 7, tokens, begin);
        if local < head_dim {
            let d = local;
            let v_base = v_offset + k_head_base;
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut j = 0u32;
            // 非对角完整块（所有 8 个查询均看到全部 max_len 个位置）走无分支展开快路径。
            let min_len = min_u32(
                min_u32(min_u32(len0, len1), min_u32(len2, len3)),
                min_u32(min_u32(len4, len5), min_u32(len6, len7)),
            );
            while j + 4 <= min_len {
                let v0 = value_at::<F32>(values, v_base, j, head_dim, d);
                let v1 = value_at::<F32>(values, v_base, j + 1, head_dim, d);
                let v2 = value_at::<F32>(values, v_base, j + 2, head_dim, d);
                let v3 = value_at::<F32>(values, v_base, j + 3, head_dim, d);
                s0 += pp.get(j) * v0;
                s0 += pp.get(j + 1) * v1;
                s0 += pp.get(j + 2) * v2;
                s0 += pp.get(j + 3) * v3;
                s1 += pp.get(256 + j) * v0;
                s1 += pp.get(256 + j + 1) * v1;
                s1 += pp.get(256 + j + 2) * v2;
                s1 += pp.get(256 + j + 3) * v3;
                s2 += pp.get(512 + j) * v0;
                s2 += pp.get(512 + j + 1) * v1;
                s2 += pp.get(512 + j + 2) * v2;
                s2 += pp.get(512 + j + 3) * v3;
                s3 += pp.get(768 + j) * v0;
                s3 += pp.get(768 + j + 1) * v1;
                s3 += pp.get(768 + j + 2) * v2;
                s3 += pp.get(768 + j + 3) * v3;
                s4 += pp.get(1024 + j) * v0;
                s4 += pp.get(1024 + j + 1) * v1;
                s4 += pp.get(1024 + j + 2) * v2;
                s4 += pp.get(1024 + j + 3) * v3;
                s5 += pp.get(1280 + j) * v0;
                s5 += pp.get(1280 + j + 1) * v1;
                s5 += pp.get(1280 + j + 2) * v2;
                s5 += pp.get(1280 + j + 3) * v3;
                s6 += pp.get(1536 + j) * v0;
                s6 += pp.get(1536 + j + 1) * v1;
                s6 += pp.get(1536 + j + 2) * v2;
                s6 += pp.get(1536 + j + 3) * v3;
                s7 += pp.get(1792 + j) * v0;
                s7 += pp.get(1792 + j + 1) * v1;
                s7 += pp.get(1792 + j + 2) * v2;
                s7 += pp.get(1792 + j + 3) * v3;
                j += 4;
            }
            while j < max_len {
                let v = value_at::<F32>(values, v_base, j, head_dim, d);
                if j < len0 {
                    s0 += pp.get(j) * v;
                }
                if j < len1 {
                    s1 += pp.get(256 + j) * v;
                }
                if j < len2 {
                    s2 += pp.get(512 + j) * v;
                }
                if j < len3 {
                    s3 += pp.get(768 + j) * v;
                }
                if j < len4 {
                    s4 += pp.get(1024 + j) * v;
                }
                if j < len5 {
                    s5 += pp.get(1280 + j) * v;
                }
                if j < len6 {
                    s6 += pp.get(1536 + j) * v;
                }
                if j < len7 {
                    s7 += pp.get(1792 + j) * v;
                }
                j += 1;
            }
            if len0 > 0 {
                partials.set(
                    ((first_token * chunks + chunk) * heads + head) * width + 2 + d,
                    s0,
                );
            }
            if len1 > 0 {
                partials.set(
                    (((first_token + 1) * chunks + chunk) * heads + head) * width + 2 + d,
                    s1,
                );
            }
            if len2 > 0 {
                partials.set(
                    (((first_token + 2) * chunks + chunk) * heads + head) * width + 2 + d,
                    s2,
                );
            }
            if len3 > 0 {
                partials.set(
                    (((first_token + 3) * chunks + chunk) * heads + head) * width + 2 + d,
                    s3,
                );
            }
            if len4 > 0 {
                partials.set(
                    (((first_token + 4) * chunks + chunk) * heads + head) * width + 2 + d,
                    s4,
                );
            }
            if len5 > 0 {
                partials.set(
                    (((first_token + 5) * chunks + chunk) * heads + head) * width + 2 + d,
                    s5,
                );
            }
            if len6 > 0 {
                partials.set(
                    (((first_token + 6) * chunks + chunk) * heads + head) * width + 2 + d,
                    s6,
                );
            }
            if len7 > 0 {
                partials.set(
                    (((first_token + 7) * chunks + chunk) * heads + head) * width + 2 + d,
                    s7,
                );
            }
        }
    }
}
