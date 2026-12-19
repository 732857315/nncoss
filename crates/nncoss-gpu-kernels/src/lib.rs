//! 用普通 Rust 编写的 GPU 内核。
//!
//! `cargo run -p nncoss-gpuc -- build` 把本 crate 编译到 wasm32 的 LLVM IR（rustc -O0，只做
//! `#[inline(always)]` 内联），由 `nncoss-gpuc` 换成 SPIR-V 的资源与内建量，再经 LLVM 优化并生成
//! Vulkan 的 SPIR-V。内核的写法因此有几条约束：
//!
//! - 只通过 [`gpu`] 模块访问缓冲区、共享内存、线程编号与屏障，不使用指针；
//! - 不调用 core 里的函数（rustc -O0 不内联它们）：用 `while` 而不是区间 `for`，
//!   不用切片和数组下标，不用 `min` 等方法，辅助函数标 `#[inline(always)]`；
//! - 屏障必须在组内所有线程都会执行到的位置。
//!
//! 每个内核的说明里写明缓冲区的绑定与每组线程数，主机端（`nncoss-gpu`）按同样的约定调用。
#![cfg_attr(target_arch = "wasm32", no_std)]
// 内核不能调用 core 的方法（见上），Clippy 建议的 is_nan、is_multiple_of、div_ceil 等写法都会
// 变成对 core 的调用，所以关掉这些建议。
#![allow(
    clippy::eq_op,
    clippy::manual_is_multiple_of,
    clippy::manual_div_ceil,
    clippy::manual_range_contains,
    clippy::manual_clamp
)]

mod dense;
pub mod gpu;
mod kquant;
mod llm;
pub mod math;
mod nn;
mod prefill;
mod probe;
mod q4;

use gpu::{F32Buffer, SharedF32, U32Buffer, barrier, group_id, local_id, thread_id};

/// out[i] = a[i] + b[i]。每组 64 个线程。
/// 缓冲区：0 a，1 b，2 out（f32），3 参数 [元素个数]（u32）。
#[unsafe(no_mangle)]
pub extern "C" fn vector_add() {
    let (a, b, out, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let index = thread_id(0);
    if index < params.get(0) {
        out.set(index, a.get(index) + b.get(index));
    }
}

/// 有符号字节：取 u32 中的一个字节并按补码还原成 -128..=127。
#[inline(always)]
fn signed(word: u32, shift: u32) -> f32 {
    (((word >> shift) as i32) << 24 >> 24) as f32
}

/// 不调用 core 的取小值。
#[inline(always)]
fn smaller(left: u32, right: u32) -> u32 {
    if left < right { left } else { right }
}

/// 一行里一个字（4 个码）的贡献：点积乘上所属块的还原系数。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn word_term(
    row: u32,
    word: u32,
    words: u32,
    blocks: u32,
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
) -> f32 {
    let packed = U32Buffer::<0>.get(row * words + word);
    let dot = signed(packed, 0) * x0
        + signed(packed, 8) * x1
        + signed(packed, 16) * x2
        + signed(packed, 24) * x3;
    dot * F32Buffer::<1>.get(row * blocks + word / 16)
}

/// 共享内存：前 1024 个放 x，后 512 个放 8 行 × 64 个 lane 的部分和。
/// 只用一个共享数组，见 [`add_eight`] 上方的说明。
type Shared = SharedF32<0, 1536>;
const PARTIALS: u32 = 1024;

/// total 依次加上共享数组中从 start 起的 8 个值。
#[inline(always)]
fn add_eight(total: f32, start: u32) -> f32 {
    let mut total = total;
    total += Shared {}.get(start);
    total += Shared {}.get(start + 1);
    total += Shared {}.get(start + 2);
    total += Shared {}.get(start + 3);
    total += Shared {}.get(start + 4);
    total += Shared {}.get(start + 5);
    total += Shared {}.get(start + 6);
    total += Shared {}.get(start + 7);
    total
}

/// INT8 分块矩阵乘向量（decode 的线性层与 LM Head），权重布局与 nncoss 的 INT8 文件相同：
/// 每行 columns/64 块，每块一个 f32 还原系数，int8 码按行连续存放。
///
/// out[row] = Σ_块 还原系数[row][块] · Σ_k 码[row][块·64+k] · x[块·64+k]
///
/// 每组 64 个线程算 8 行：x 先协作读入共享内存；线程按 lane、lane+64、… 读字（相邻线程读相邻的字，
/// 访存合并），同一份 x 用于 8 行；部分和写入共享内存后，由每行的一个线程按 lane 顺序求和。
/// 求和顺序固定，主机端可以按同样的顺序逐位核对。
///
/// 缓冲区：0 码（每个 u32 打包 4 个 int8，小端），1 还原系数，2 x，3 输出（f32），
/// 4 参数 [rows, columns]（u32）。columns 是 64 的倍数且不超过 1024；按 rows/8 个工作组调度。
#[unsafe(no_mangle)]
pub extern "C" fn q8_matvec_f32() {
    let (x, out, params) = (F32Buffer::<2>, F32Buffer::<3>, U32Buffer::<4>);
    let shared = Shared {};
    let lane = local_id(0);
    let first = group_id(0) * 8;
    let (rows, columns) = (params.get(0), params.get(1));
    let words = columns / 4;
    let blocks = columns / 64;
    let mut column = lane;
    while column < columns {
        shared.set(column, x.get(column));
        column += 64;
    }
    barrier();
    // 最后一组可能不满 8 行：多出的行读最后一行（不越界），结果不写出。
    let last = rows - 1;
    let (r0, r1, r2, r3) = (
        smaller(first, last),
        smaller(first + 1, last),
        smaller(first + 2, last),
        smaller(first + 3, last),
    );
    let (r4, r5, r6, r7) = (
        smaller(first + 4, last),
        smaller(first + 5, last),
        smaller(first + 6, last),
        smaller(first + 7, last),
    );
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut word = lane;
    while word < words {
        let column = word * 4;
        let (x0, x1, x2, x3) = (
            shared.get(column),
            shared.get(column + 1),
            shared.get(column + 2),
            shared.get(column + 3),
        );
        s0 += word_term(r0, word, words, blocks, x0, x1, x2, x3);
        s1 += word_term(r1, word, words, blocks, x0, x1, x2, x3);
        s2 += word_term(r2, word, words, blocks, x0, x1, x2, x3);
        s3 += word_term(r3, word, words, blocks, x0, x1, x2, x3);
        s4 += word_term(r4, word, words, blocks, x0, x1, x2, x3);
        s5 += word_term(r5, word, words, blocks, x0, x1, x2, x3);
        s6 += word_term(r6, word, words, blocks, x0, x1, x2, x3);
        s7 += word_term(r7, word, words, blocks, x0, x1, x2, x3);
        word += 64;
    }
    shared.set(PARTIALS + lane, s0);
    shared.set(PARTIALS + 64 + lane, s1);
    shared.set(PARTIALS + 128 + lane, s2);
    shared.set(PARTIALS + 192 + lane, s3);
    shared.set(PARTIALS + 256 + lane, s4);
    shared.set(PARTIALS + 320 + lane, s5);
    shared.set(PARTIALS + 384 + lane, s6);
    shared.set(PARTIALS + 448 + lane, s7);
    barrier();
    if lane < 8 && first + lane < rows {
        // 不写成循环：LLVM 23 的 SPIR-V 后端在“循环里读共享内存再写出”的这种形状上崩溃
        // （SPIRVLegalizePointerCast）。依次加 64 个部分和，顺序与循环相同。
        let base = PARTIALS + lane * 64;
        let mut total = 0.0f32;
        total = add_eight(total, base);
        total = add_eight(total, base + 8);
        total = add_eight(total, base + 16);
        total = add_eight(total, base + 24);
        total = add_eight(total, base + 32);
        total = add_eight(total, base + 40);
        total = add_eight(total, base + 48);
        total = add_eight(total, base + 56);
        out.set(first + lane, total);
    }
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
