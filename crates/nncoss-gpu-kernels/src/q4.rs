//! Q4 权重的内核（nncoss-llm `q4` 模块）：decode 的矩阵乘向量、prefill 的 GEMM、激活量化与嵌入。
//! 结果与 CPU 逐位相同。
//!
//! CPU 的算法（`Q4Matrix::row_scalar`，AVX2 路径顺序相同）：激活每 32 个一组，按
//! `round_ties_even(x × 127 / 峰值)` 量化成 int8，组内第 c 个元素放在第 c / 2 + (c % 2) × 16 个
//! 槽位；权重每组 16 字节，槽位 s < 16 为第 s 个字节的低 4 位，s ≥ 16 为第 s − 16 个字节的高 4 位。
//! 每行 8 路：第 L 路负责槽位 4L..4L + 4，每组先算精确的整数 Σ (半字节 − 8) × 码，再累加
//! `整数 × (组码 × 激活系数)`；8 路按 `sum_lanes` 合并后乘以行系数（再加偏置）。
//!
//! 激活的格式：每组 8 个 u32，第 w 个是槽位 4w..4w + 4 的码（小端）；每组一个 f32 还原系数
//! （峰值 / 127；含非有限值时为 NaN、峰值过小时为 0，此时码全为零）。
//!
//! 权重的布局（主机端上传时改排，decode 与 prefill 共用）：每 64 行一个行块。缓冲区 0（半字节）中
//! 第 b 个行块第 g 组第 r 行的 16 字节放在第 ((b × G + g) × 64 + r) × 4 个 u32 起；缓冲区 1 先是
//! 组码，第 (b × G + g) × 64 + r 个字节（int8），再从第 scale_offset 个 u32 起每行一个 f32 系数。
//! gate/up 每 16 行交错：前 8 行是 gate 的 8 行，后 8 行是 up 的同样 8 行。

use crate::gpu::{
    F32Buffer, SharedF32, SharedU32, U32Buffer, barrier, dot4_i8, fma, from_bits, group_id,
    local_id, round_even, thread_id, to_i32,
};
use crate::llm::{
    CodeScales, Codes, Expanded, MATVEC, MIN_PEAK, Merge, Norm, Packed, Prologue, Quantize,
    Quantizer, RowTotals, Source, min_u32, not_finite,
};
use crate::math::{abs, max, min, silu};

/// 每组的元素个数。
const GROUP: u32 = 32;
/// 行块的行数。
const BLOCK_ROWS: u32 = 64;

/// 第 group 组的峰值：|x| 的最大值，含非有限值时为 +∞（CPU 另记 invalid，效果相同）。
#[inline(always)]
fn group_peak<S: Source>(source: &S, n: u32, group: u32) -> f32 {
    let mut peak = 0.0f32;
    let mut k = 0u32;
    while k < GROUP {
        let element = group * GROUP + k;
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
    peak
}

/// 峰值是否可以量化（CPU `group_inverse` 返回 Some）。
#[inline(always)]
fn usable(peak: f32) -> bool {
    (peak != f32::INFINITY) & (peak >= MIN_PEAK)
}

/// 每组的还原系数：峰值 / 127，含非有限值时为 NaN，峰值过小时为 0。
#[inline(always)]
fn group_scale(peak: f32) -> f32 {
    if peak == f32::INFINITY {
        f32::NAN
    } else if peak < MIN_PEAK {
        0.0
    } else {
        peak / 127.0
    }
}

/// 第 group 组第 word 个 u32：槽位 4·word..4·word + 4 的码（`round_ties_even(x × inverse)`，
/// 与 Rust 的 `as i8` 一样饱和）。超出 n 的元素码为零。
#[inline(always)]
fn group_word<S: Source>(source: &S, n: u32, group: u32, word: u32, inverse: f32) -> u32 {
    let mut packed = 0u32;
    let mut k = 0u32;
    while k < 4 {
        let slot = word * 4 + k;
        // 槽位 s < 16 是第 2s 个元素，s ≥ 16 是第 2(s − 16) + 1 个。
        let column = if slot < 16 { slot * 2 } else { slot * 2 - 31 };
        let element = group * GROUP + column;
        let inside = element < n;
        let value = source.value(if inside { element } else { 0 });
        let code = min(max(round_even(value * inverse), -128.0), 127.0);
        packed |= if inside {
            ((to_i32(code) as u32) & 0xff) << (k * 8)
        } else {
            0
        };
        k += 1;
    }
    packed
}

/// Q4 激活：按组量化（CPU `Activation::quantize`）写入共享内存的 Codes（每组 8 个 u32）与
/// CodeScales。每个线程一组（组数不超过 192）。组内所有线程都要调用。
pub(crate) struct Groups;

impl Quantizer for Groups {
    #[inline(always)]
    fn quantize<S: Source>(source: S, n: u32, width: u32, _shift: u32) {
        let (codes, code_scales) = (Codes {}, CodeScales {});
        let groups = width / GROUP;
        let group = local_id(0);
        if group < groups {
            let peak = group_peak(&source, n, group);
            let valid = usable(peak);
            let inverse = 127.0 / peak;
            let mut word = 0u32;
            while word < 8 {
                let packed = if valid {
                    group_word(&source, n, group, word, inverse)
                } else {
                    0
                };
                codes.set(group * 8 + word, packed);
                word += 1;
            }
            code_scales.set(group, group_scale(peak));
        }
        barrier();
    }
}

/// 已经量化好的 Q4 激活（`quantize_rows_q4` 的输出）：缓冲区 2 为码（u32），3 为每组还原系数。
/// 只复制进共享内存（LM Head 有几千组，每组各算一遍 RMSNorm 与量化太慢）。参数 2 为组数。
pub(crate) struct LoadedQ4;

impl Prologue for LoadedQ4 {
    #[inline(always)]
    fn run(params: U32Buffer<6>) {
        let (codes, code_scales) = (Codes {}, CodeScales {});
        let groups = params.get(2);
        let local = local_id(0);
        let mut word = local;
        while word < groups * 8 {
            codes.set(word, U32Buffer::<2>.get(word));
            word += MATVEC;
        }
        let mut group = local;
        while group < groups {
            code_scales.set(group, F32Buffer::<3>.get(group));
            group += MATVEC;
        }
        barrier();
    }
}

/// 4 个半字节（每个字节的低 4 位）减 8，成为 4 个有符号字节：低 4 位异或 8 即 4 位补码的
/// (半字节 − 8)，再把第 3 位复制到高 4 位。
#[inline(always)]
fn signed_nibbles(word: u32) -> u32 {
    let flipped = (word & 0x0f0f_0f0f) ^ 0x0808_0808;
    let sign = flipped & 0x0808_0808;
    flipped | (sign << 1) | (sign << 2) | (sign << 3) | (sign << 4)
}

/// 行块中第 slot 行在第 item 项（行块 × G + 组）的组码。
#[inline(always)]
fn group_code(meta: U32Buffer<1>, item: u32, slot: u32) -> f32 {
    let word = meta.get(item * (BLOCK_ROWS / 4) + slot / 4);
    (((word << (24 - (slot % 4) * 8)) as i32) >> 24) as f32
}

/// 一行的 4 个线程各自的两路之和（第 w 个线程为第 w 路与第 w + 4 路）。
type Pairs = SharedF32<4, 256>;

/// Q4 4×(4-bit × i8) 点积：无整数点积指令的显卡（如 AMD Polaris 555X）改用 f32 FMA。
///
/// 单个乘积在 `[-8, 7] × [-128, 127] = [-1024, 1024]`，4 项和在 `[-4096, 4096]`，
/// 远小于 f32 精确整数上限 `2^24`，因此与整数点积再转 f32 逐位一致，同时省去
/// `signed_nibbles` 位扩展与 Polaris 上 1/4 速率的 32 位整数乘法。
trait Q4Dot {
    fn dot4_low(packed: u32, act: u32) -> f32;
    fn dot4_high(packed: u32, act: u32) -> f32;
}

#[inline(always)]
fn dot4_nibble_fma(nibbles: u32, act: u32) -> f32 {
    let w0 = (nibbles & 0x0f) as f32 - 8.0;
    let w1 = ((nibbles >> 8) & 0x0f) as f32 - 8.0;
    let w2 = ((nibbles >> 16) & 0x0f) as f32 - 8.0;
    let w3 = ((nibbles >> 24) & 0x0f) as f32 - 8.0;
    let x0 = (((act << 24) as i32) >> 24) as f32;
    let x1 = (((act << 16) as i32) >> 24) as f32;
    let x2 = (((act << 8) as i32) >> 24) as f32;
    let x3 = ((act as i32) >> 24) as f32;
    fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)))
}

impl Q4Dot for Expanded {
    #[inline(always)]
    fn dot4_low(packed: u32, act: u32) -> f32 {
        dot4_nibble_fma(packed, act)
    }

    #[inline(always)]
    fn dot4_high(packed: u32, act: u32) -> f32 {
        dot4_nibble_fma(packed >> 4, act)
    }
}

impl Q4Dot for Packed {
    #[inline(always)]
    fn dot4_low(packed: u32, act: u32) -> f32 {
        dot4_i8(signed_nibbles(packed), act) as f32
    }

    #[inline(always)]
    fn dot4_high(packed: u32, act: u32) -> f32 {
        dot4_i8(signed_nibbles(packed >> 4), act) as f32
    }
}

/// 一组的两路：低 4 位为第 word 路、高 4 位为第 word + 4 路，各自累加 整数点积 × weight。
#[inline(always)]
fn step<D: Q4Dot>(sums: (f32, f32), packed: u32, weight: f32, group: u32, word: u32) -> (f32, f32) {
    let codes = Codes {};
    let first = D::dot4_low(packed, codes.get(group * 8 + word));
    let second = D::dot4_high(packed, codes.get(group * 8 + word + 4));
    (sums.0 + first * weight, sums.1 + second * weight)
}

/// Q4 权重 × Q4 激活的矩阵乘向量（CPU `Q4Matrix::row_scalar`）。
///
/// 先由 P 计算并量化激活（写入共享内存）。每组 256 个线程算一个行块（64 行），每行 4 个线程：
/// 第 w 个线程读每组 16 字节中的第 w 个 u32，低 4 位是第 w 路、高 4 位是第 w + 4 路，按组的顺序
/// 各自累加；两路之和正是 `sum_lanes` 最里层的 l_w + l_{w+4}，最后按 (p0 + p2) + (p1 + p3) 合并。
/// EPILOGUE：0 写出（参数 4 非零时加偏置），1 加到输出上（残差），2 SwiGLU（每 16 行中前 8 行为
/// gate、后 8 行为对应的 up，输出 silu(gate) × up）。
///
/// 缓冲区：0 半字节（u32），1 组码与行系数（u32），2 输入，3 范数权重，4 输出，5 偏置，6 参数，
/// 7 step。参数：[输出个数, scale_offset, 组数, 5, 偏置, n, eps 的位, heads, log2(head_dim)]。
#[inline(always)]
fn matvec_q4<D: Q4Dot, P: Prologue, const EPILOGUE: u32>() {
    let params = U32Buffer::<6>;
    P::run(params);
    let (nibbles, meta) = (U32Buffer::<0>, U32Buffer::<1>);
    let code_scales = CodeScales {};
    let local = local_id(0);
    let (slot, word) = (local / 4, local % 4);
    let (outputs, scale_offset, groups) = (params.get(0), params.get(1), params.get(2));
    let block = group_id(0);
    let mut sums = (0.0f32, 0.0f32);
    let mut group = 0u32;
    // 每次 4 组：先发出全部读取再依次累加（累加的顺序不变），读取的延迟可以重叠。
    while group + 4 <= groups {
        let item = block * groups + group;
        let (p0, p1, p2, p3) = (
            nibbles.get(item * (BLOCK_ROWS * 4) + local),
            nibbles.get((item + 1) * (BLOCK_ROWS * 4) + local),
            nibbles.get((item + 2) * (BLOCK_ROWS * 4) + local),
            nibbles.get((item + 3) * (BLOCK_ROWS * 4) + local),
        );
        let (c0, c1, c2, c3) = (
            group_code(meta, item, slot),
            group_code(meta, item + 1, slot),
            group_code(meta, item + 2, slot),
            group_code(meta, item + 3, slot),
        );
        sums = step::<D>(sums, p0, c0 * code_scales.get(group), group, word);
        sums = step::<D>(sums, p1, c1 * code_scales.get(group + 1), group + 1, word);
        sums = step::<D>(sums, p2, c2 * code_scales.get(group + 2), group + 2, word);
        sums = step::<D>(sums, p3, c3 * code_scales.get(group + 3), group + 3, word);
        group += 4;
    }
    while group < groups {
        let item = block * groups + group;
        let packed = nibbles.get(item * (BLOCK_ROWS * 4) + local);
        let weight = group_code(meta, item, slot) * code_scales.get(group);
        sums = step::<D>(sums, packed, weight, group, word);
        group += 1;
    }
    let pairs = Pairs {};
    pairs.set(local, sums.0 + sums.1);
    barrier();
    let row = block * BLOCK_ROWS + slot;
    let base = slot * 4;
    let total =
        (pairs.get(base) + pairs.get(base + 2)) + (pairs.get(base + 1) + pairs.get(base + 3));
    let value = from_bits(meta.get(scale_offset + row)) * total;
    let output = F32Buffer::<4>;
    if EPILOGUE == 2 {
        let totals = RowTotals {};
        if word == 0 {
            totals.set(slot, value);
        }
        barrier();
        // 每个行块 32 个输出：第 j 个是第 j / 8 个 16 行中第 j % 8 行（gate）与之后第 8 行（up）。
        if local < BLOCK_ROWS / 2 {
            let gate = (local / 8) * 16 + local % 8;
            let target = block * (BLOCK_ROWS / 2) + local;
            if target < outputs {
                output.set(target, silu(totals.get(gate)) * totals.get(gate + 8));
            }
        }
    } else if (word == 0) & (row < outputs) {
        if EPILOGUE == 1 {
            output.set(row, output.get(row) + value);
        } else if params.get(4) != 0 {
            output.set(row, value + F32Buffer::<5>.get(row));
        } else {
            output.set(row, value);
        }
    }
}

/// Q/K/V：RMSNorm 后量化，写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_norm() {
    matvec_q4::<Expanded, Norm<Groups>, 0>();
}

/// gate/up：RMSNorm 后量化，SwiGLU。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_norm_swiglu() {
    matvec_q4::<Expanded, Norm<Groups>, 2>();
}

/// down_proj：量化 SwiGLU 的输出，加到残差上。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_quantize_add() {
    matvec_q4::<Expanded, Quantize<Groups>, 1>();
}

/// o_proj：合并注意力各段后量化，加到残差上。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_merge_add() {
    matvec_q4::<Expanded, Merge<Groups>, 1>();
}

/// LM Head：激活已由 `quantize_rows_q4` 量化好。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_loaded() {
    matvec_q4::<Expanded, LoadedQ4, 0>();
}

/// 用整数点积指令的 [`matvec_q4_norm`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_norm_dot() {
    matvec_q4::<Packed, Norm<Groups>, 0>();
}

/// 用整数点积指令的 [`matvec_q4_norm_swiglu`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_norm_swiglu_dot() {
    matvec_q4::<Packed, Norm<Groups>, 2>();
}

/// 用整数点积指令的 [`matvec_q4_quantize_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_quantize_add_dot() {
    matvec_q4::<Packed, Quantize<Groups>, 1>();
}

/// 用整数点积指令的 [`matvec_q4_merge_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_merge_add_dot() {
    matvec_q4::<Packed, Merge<Groups>, 1>();
}

/// 用整数点积指令的 [`matvec_q4_loaded`]。
#[unsafe(no_mangle)]
pub extern "C" fn matvec_q4_loaded_dot() {
    matvec_q4::<Packed, LoadedQ4, 0>();
}

// ---------------------------------------------------------------------------------------------
// 激活量化与嵌入

/// 缓冲区 0 中第 base 个 f32 起的一行。
#[derive(Clone, Copy)]
struct Row {
    base: u32,
}

impl Source for Row {
    #[inline(always)]
    fn value(&self, index: u32) -> f32 {
        F32Buffer::<0>.get(self.base + index)
    }
}

/// 每个 token 一行 f32 量化成 Q4 激活。组 (64 个组, token)，每个线程一组，不用共享内存。
/// 缓冲区：0 输入（[token][stride]），1 码（u32，[token][组数 × 8]），2 每组还原系数
/// （[token][组数]），3 参数 [n, 组数, stride]。
#[unsafe(no_mangle)]
pub extern "C" fn quantize_rows_q4() {
    let (codes, scales, params) = (U32Buffer::<1>, F32Buffer::<2>, U32Buffer::<3>);
    let (n, groups, stride) = (params.get(0), params.get(1), params.get(2));
    let (group, token) = (thread_id(0), group_id(1));
    if group < groups {
        let source = Row {
            base: token * stride,
        };
        let peak = group_peak(&source, n, group);
        let valid = usable(peak);
        let inverse = 127.0 / peak;
        let first = (token * groups + group) * 8;
        let mut word = 0u32;
        while word < 8 {
            let packed = if valid {
                group_word(&source, n, group, word, inverse)
            } else {
                0
            };
            codes.set(first + word, packed);
            word += 1;
        }
        scales.set(token * groups + group, group_scale(peak));
    }
}

/// state = Q4 词嵌入第 token 行的还原值（CPU `dequantize_row`：(行系数 × 组码) × (半字节 − 8)）。
/// 每组 256 个线程，每个线程一个元素。
/// 缓冲区：0 半字节，1 组码与行系数，2 state，3 step，4 参数 [hidden, 组数, scale_offset]。
#[unsafe(no_mangle)]
pub extern "C" fn embed_q4() {
    let (nibbles, meta, state, step, params) = (
        U32Buffer::<0>,
        U32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
        U32Buffer::<4>,
    );
    let index = thread_id(0);
    let (hidden, groups, scale_offset) = (params.get(0), params.get(1), params.get(2));
    let token = group_id(1);
    if index < hidden {
        let row = step.get(1 + token);
        let (block, slot) = (row / BLOCK_ROWS, row % BLOCK_ROWS);
        let (group, within) = (index / GROUP, index % GROUP);
        let byte = within / 2;
        let item = block * groups + group;
        let word = nibbles.get((item * BLOCK_ROWS + slot) * 4 + byte / 4);
        let nibble = (word >> ((byte % 4) * 8 + (within % 2) * 4)) & 0xf;
        let step_size = from_bits(meta.get(scale_offset + row)) * group_code(meta, item, slot);
        state.set(
            token * hidden + index,
            step_size * (nibble as i32 - 8) as f32,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// prefill 的 GEMM

/// 一次处理的 token 数。
const TOKENS: u32 = 16;
/// 每次读进共享内存的组数。
const STAGE: u32 = 4;

/// 暂存的激活：[token][组][8 个 u32] 与 [token][组] 个还原系数。
type TileWords = SharedU32<8, 512>;
type TileScales = SharedF32<9, 64>;
/// 每个 (token, 线程) 的两路之和，以及每个 (token, 行) 的结果（SwiGLU 用）。
type TokenPairs = SharedF32<10, 1024>;
type TokenRows = SharedF32<11, 256>;

/// 对每个 token 累加一组：第 t 个 token 的两路为 $low、$high。
macro_rules! accumulate {
    ($stage:expr, $code:expr, $packed:expr, $word:expr;
     $($token:literal $low:ident $high:ident),*) => {$(
        let weight = $code * TileScales {}.get($token * STAGE + $stage);
        let at = ($token * STAGE + $stage) * 8 + $word;
        $low += D::dot4_low($packed, TileWords {}.get(at)) * weight;
        $high += D::dot4_high($packed, TileWords {}.get(at + 4)) * weight;
    )*};
}

/// 每个 token 的两路之和写入共享内存。
macro_rules! store_pairs {
    ($local:expr; $($token:literal $low:ident $high:ident),*) => {$(
        TokenPairs {}.set($token * 64 + $local, $low + $high);
    )*};
}

/// Q4 权重 × 每个 token 一行的 Q4 激活（CPU `Q4Matrix::compute_rows`，每个 (行, token) 的运算与
/// [`matvec_q4`] 相同）。组 (16 行, 16 个 token)，64 个线程，每行 4 个线程（与 decode 相同的分工
/// 与布局）；每 4 组的激活先读进共享内存。超出行数或 token 数的结果写到输出的空位。
/// MODE：0 写出（可加偏置），1 加到输出上，2 SwiGLU（16 行为 8 行 gate 与对应的 8 行 up）。
///
/// 缓冲区：0 半字节，1 组码与行系数，2 激活的码（[token][组数 × 8]），3 激活的还原系数，4 输出，
/// 5 偏置，6 参数 [输出个数, scale_offset, 组数, 偏置, tokens, 输出每行的长度, 空位]。
#[inline(always)]
fn gemm<D: Q4Dot, const MODE: u32>() {
    let (nibbles, meta, params) = (U32Buffer::<0>, U32Buffer::<1>, U32Buffer::<6>);
    let (words, scales) = (U32Buffer::<2>, F32Buffer::<3>);
    let (tile_words, tile_scales) = (TileWords {}, TileScales {});
    let (outputs, scale_offset, groups) = (params.get(0), params.get(1), params.get(2));
    let (bias, tokens, stride, spare) =
        (params.get(3), params.get(4), params.get(5), params.get(6));
    let local = local_id(0);
    let (slot, word) = (local / 4, local % 4);
    let row = group_id(0) * 16 + slot;
    let (block, within) = (row / BLOCK_ROWS, row % BLOCK_ROWS);
    let first_token = group_id(1) * TOKENS;
    let last_token = tokens - 1;
    let (mut l0, mut l1, mut l2, mut l3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l4, mut l5, mut l6, mut l7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l8, mut l9, mut l10, mut l11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut l12, mut l13, mut l14, mut l15) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h0, mut h1, mut h2, mut h3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h4, mut h5, mut h6, mut h7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h8, mut h9, mut h10, mut h11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut h12, mut h13, mut h14, mut h15) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut first_group = 0u32;
    while first_group < groups {
        let mut index = local;
        while index < TOKENS * STAGE * 8 {
            let (token, rest) = (index / (STAGE * 8), index % (STAGE * 8));
            let group = min_u32(first_group + rest / 8, groups - 1);
            let at = min_u32(first_token + token, last_token) * groups * 8 + group * 8 + rest % 8;
            tile_words.set(index, words.get(at));
            index += 64;
        }
        {
            let (token, stage) = (local / STAGE, local % STAGE);
            let group = min_u32(first_group + stage, groups - 1);
            let at = min_u32(first_token + token, last_token) * groups + group;
            tile_scales.set(local, scales.get(at));
        }
        barrier();
        let mut stage = 0u32;
        while (stage < STAGE) & (first_group + stage < groups) {
            let item = block * groups + first_group + stage;
            let packed = nibbles.get((item * BLOCK_ROWS + within) * 4 + word);
            let code = group_code(meta, item, within);
            accumulate!(stage, code, packed, word;
                0 l0 h0, 1 l1 h1, 2 l2 h2, 3 l3 h3, 4 l4 h4, 5 l5 h5, 6 l6 h6, 7 l7 h7,
                8 l8 h8, 9 l9 h9, 10 l10 h10, 11 l11 h11, 12 l12 h12, 13 l13 h13, 14 l14 h14,
                15 l15 h15);
            stage += 1;
        }
        barrier();
        first_group += STAGE;
    }
    store_pairs!(local;
        0 l0 h0, 1 l1 h1, 2 l2 h2, 3 l3 h3, 4 l4 h4, 5 l5 h5, 6 l6 h6, 7 l7 h7,
        8 l8 h8, 9 l9 h9, 10 l10 h10, 11 l11 h11, 12 l12 h12, 13 l13 h13, 14 l14 h14,
        15 l15 h15);
    barrier();
    let (pairs, output) = (TokenPairs {}, F32Buffer::<4>);
    // 16 行 × 16 个 token，每个线程 4 个。
    let mut index = local;
    while index < TOKENS * 16 {
        let (token, slot) = (index / 16, index % 16);
        let base = token * 64 + slot * 4;
        let total =
            (pairs.get(base) + pairs.get(base + 2)) + (pairs.get(base + 1) + pairs.get(base + 3));
        let row = group_id(0) * 16 + slot;
        let value = from_bits(meta.get(scale_offset + row)) * total;
        let token = first_token + token;
        if MODE == 2 {
            TokenRows {}.set(index, value);
        } else {
            let at = if (token < tokens) & (row < outputs) {
                token * stride + row
            } else {
                spare
            };
            let result = if MODE == 1 {
                output.get(at) + value
            } else if bias != 0 {
                value + F32Buffer::<5>.get(min_u32(row, outputs - 1))
            } else {
                value
            };
            output.set(at, result);
        }
        index += 64;
    }
    if MODE == 2 {
        barrier();
        // 16 个 token × 8 个输出，每个线程 2 个。
        let rows = TokenRows {};
        let mut index = local;
        while index < TOKENS * 8 {
            let (token, j) = (index / 8, index % 8);
            let target = group_id(0) * 8 + j;
            let token_index = first_token + token;
            let at = if (token_index < tokens) & (target < outputs) {
                token_index * stride + target
            } else {
                spare
            };
            output.set(
                at,
                silu(rows.get(token * 16 + j)) * rows.get(token * 16 + j + 8),
            );
            index += 64;
        }
    }
}

/// Q/K/V：写出（可加偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4() {
    gemm::<Expanded, 0>();
}

/// o_proj、down_proj：加到输出上。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4_add() {
    gemm::<Expanded, 1>();
}

/// gate/up：SwiGLU。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4_swiglu() {
    gemm::<Expanded, 2>();
}

/// 用整数点积指令的 [`gemm_q4`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4_dot() {
    gemm::<Packed, 0>();
}

/// 用整数点积指令的 [`gemm_q4_add`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4_add_dot() {
    gemm::<Packed, 1>();
}

/// 用整数点积指令的 [`gemm_q4_swiglu`]。
#[unsafe(no_mangle)]
pub extern "C" fn gemm_q4_swiglu_dot() {
    gemm::<Packed, 2>();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_nibbles_subtract_eight_from_each_byte() {
        let word = 0x0f08_0700;
        let signed = signed_nibbles(word);
        let bytes = signed.to_le_bytes().map(|byte| byte as i8);
        assert_eq!(bytes, [-8, -1, 0, 7]);
        // 高 4 位不影响结果。
        assert_eq!(signed_nibbles(word | 0xf0f0_f0f0), signed);
        for nibble in 0..16u32 {
            let signed = signed_nibbles(nibble * 0x0101_0101);
            assert_eq!(signed.to_le_bytes(), [(nibble as i32 - 8) as i8 as u8; 4]);
        }
    }
}
