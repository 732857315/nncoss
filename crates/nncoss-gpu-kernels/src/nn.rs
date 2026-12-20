//! nncoss-nn 各种层的 GPU 内核：矩阵乘（线性层，及隐式 im2col 的一维与二维卷积）、逐行归一化、
//! 逐元素运算、RoPE、窗口内的多头注意力、深度可分离与单输出的一维卷积、转置卷积的重叠相加。
//!
//! 每个内核都照抄 nncoss-nn 在 CPU 上的运算顺序，在除法、开方与乘加都逐位相同的设备上结果与 CPU
//! 逐位相同：
//! - 矩阵乘的每个输出：k 方向每 256 个（CPU 的 KC）一段，段内从 +0 起依次加上乘积（先乘后加），
//!   第一段直接写出（有偏置时加在偏置上），之后的段加到结果上。CPU 的分块与线程数不影响这个顺序。
//! - `Iterator::sum` 从 −0 起依次相加；`fill(0.0)` 之后的累加从 +0 起。
//!
//! 二维的调度：组数超过 65535 时按 [groups_x, ⌈总数 / groups_x⌉] 调度，参数里给出 groups_x。

use crate::gpu::{
    F32Buffer, SharedF32, U32Buffer, barrier, fma, from_bits, group_id, local_id, sqrt, to_i32,
    trunc, udiv, urem,
};
use crate::math::{clamp, exp, gelu, gelu_tanh, max, sigmoid, silu, sin_squared};

/// −0.0：`Iterator::sum` 的起点。
#[inline(always)]
fn negative_zero() -> f32 {
    from_bits(0x8000_0000)
}

#[inline(always)]
fn smaller(left: u32, right: u32) -> u32 {
    if left < right { left } else { right }
}

/// 二维调度中这个组的编号。
#[inline(always)]
fn flat_group(groups_x: u32) -> u32 {
    group_id(1) * groups_x + group_id(0)
}

// ---------------------------------------------------------------------------------------------
// 矩阵乘

/// C 的一块：64 行 × 64 列，每组 256 个线程，每个线程 4 行 × 4 列；k 方向每次 16 个读进共享内存。
const DEPTH: u32 = 16;
/// 共享内存瓦片行步长：64 + 1 消除 32-bank 共享内存冲突（零浮点顺序变化，保持严格 0-ULP 一致）。
const TILE_STRIDE: u32 = 65;
/// CPU 矩阵乘的 KC。
const SEGMENT: u32 = 256;
/// A 的一块：[k][行]（stride=65）；B 的一块：[k][列]（stride=65）。
type TileA = SharedF32<0, 1040>;
type TileB = SharedF32<1, 1040>;

/// 二维卷积的单个元素加载：行列坐标已提前外提，K 内层零整数除法。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn load_conv2d_at(
    row_in: bool,
    col_in: bool,
    sy_base: u32,
    sx_base: u32,
    dy: u32,
    dx: u32,
    channel: u32,
    height: u32,
    width: u32,
    pad_y: u32,
    pad_x: u32,
    inputs: u32,
) -> f32 {
    let source_y = sy_base + dy;
    let source_x = sx_base + dx;
    let valid = row_in
        & col_in
        & (source_y >= pad_y)
        & (source_y < pad_y + height)
        & (source_x >= pad_x)
        & (source_x < pad_x + width);
    let index = if valid {
        ((source_y - pad_y) * width + (source_x - pad_x)) * inputs + channel
    } else {
        0
    };
    let value = F32Buffer::<0>.get(index);
    if valid { value } else { 0.0 }
}

/// 一维卷积的单个元素加载：抽头与通道已提前外提，K 内层每 4 行只除一次。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn load_conv1d_at(
    row_in: bool,
    col_in: bool,
    row_stride: u32,
    tap_d: u32,
    channel: u32,
    frames: u32,
    inputs: u32,
    left: u32,
) -> f32 {
    let source = row_stride + tap_d;
    let valid = row_in & col_in & (source >= left) & (source < left + frames);
    let index = if valid {
        (source - left) * inputs + channel
    } else {
        0
    };
    let value = F32Buffer::<0>.get(index);
    if valid { value } else { 0.0 }
}

/// 行主序 A 或 B 的单个元素加载（基址已提前外提，K 内层零乘法）。
#[inline(always)]
fn load_linear_at<const BUF: u32>(row_in: bool, col_in: bool, row_base: u32, col: u32) -> f32 {
    let inside = row_in & col_in;
    let value = F32Buffer::<BUF>.get(if inside { row_base + col } else { 0 });
    if inside { value } else { 0.0 }
}

/// 一段结束时把部分和并入结果：第一段且没有偏置时直接取部分和。
#[inline(always)]
fn fold(value: f32, partial: f32, first: bool) -> f32 {
    if first { partial } else { value + partial }
}

/// 第 (row, column) 个输出写到 C（每行 n 个，第 c_offset 行起）；超出范围的不写。
#[inline(always)]
fn store_c(row: u32, column: u32, value: f32) {
    let params = U32Buffer::<4>;
    let (m, n) = (params.get(0), params.get(1));
    if (row < m) & (column < n) {
        F32Buffer::<3>.set((params.get(4) + row) * n + column, value);
    }
}

/// 偏置的第 column 个（没有偏置或超出范围时为 0，结果不会用到）。
#[inline(always)]
fn bias_of(column: u32) -> f32 {
    let params = U32Buffer::<4>;
    let (n, has_bias) = (params.get(1), params.get(5));
    let value = F32Buffer::<2>.get(smaller(column, n - 1));
    if has_bias != 0 { value } else { 0.0 }
}

macro_rules! row_of_four {
    ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $x:expr, $w0:ident, $w1:ident, $w2:ident, $w3:ident) => {
        let x = $x;
        $a0 += x * $w0;
        $a1 += x * $w1;
        $a2 += x * $w2;
        $a3 += x * $w3;
    };
}

macro_rules! fold_four {
    ($v0:ident, $v1:ident, $v2:ident, $v3:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $first:ident) => {
        $v0 = fold($v0, $a0, $first);
        $v1 = fold($v1, $a1, $first);
        $v2 = fold($v2, $a2, $first);
        $v3 = fold($v3, $a3, $first);
        $a0 = 0.0;
        $a1 = 0.0;
        $a2 = 0.0;
        $a3 = 0.0;
    };
}

/// C (m × n) = A (m × k) · Bᵀ（+ 偏置），B 为 [n][k] 行主序（线性层的权重）。
/// 缓冲区：0 A 的数据（MODE 见 [`load_a`]），1 B，2 偏置，3 C，4 参数
/// [m, n, k, a_offset, c_offset, 有偏置, 卷积参数……]。组：[⌈n / 64⌉, ⌈m / 64⌉]。
#[inline(always)]
fn gemm<const MODE: u32>() {
    let params = U32Buffer::<4>;
    let (tile_a, tile_b) = (TileA {}, TileB {});
    let (m, n, k, a_offset, has_bias) = (
        params.get(0),
        params.get(1),
        params.get(2),
        params.get(3),
        params.get(5),
    );
    let local = local_id(0);
    let (first_row, first_column) = (group_id(1) * 64, group_id(0) * 64);
    let (row, column) = ((local / 16) * 4, (local % 16) * 4);
    let (b0, b1, b2, b3) = (
        bias_of(first_column + column),
        bias_of(first_column + column + 1),
        bias_of(first_column + column + 2),
        bias_of(first_column + column + 3),
    );
    let (mut v00, mut v01, mut v02, mut v03) = (b0, b1, b2, b3);
    let (mut v10, mut v11, mut v12, mut v13) = (b0, b1, b2, b3);
    let (mut v20, mut v21, mut v22, mut v23) = (b0, b1, b2, b3);
    let (mut v30, mut v31, mut v32, mut v33) = (b0, b1, b2, b3);
    let (mut a00, mut a01, mut a02, mut a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a10, mut a11, mut a12, mut a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a20, mut a21, mut a22, mut a23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a30, mut a31, mut a32, mut a33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    // 预计算每个线程加载的 4 条 A/B 行的循环不变量（p = local % 16 对 q=0..3 恒定）：
    // - MODE=0：外提行基址，K 内层零乘法；
    // - MODE=1/2：外提输出坐标 (y, x)，K 内层每 4 行仅做一次列除法（Conv2d 整数除法骤降 6 倍）。
    let (line0, p_load) = (local / 16, local % 16);
    let tile_off = p_load * TILE_STRIDE + line0;
    let (r0, r1, r2, r3) = (
        first_row + line0,
        first_row + line0 + 16,
        first_row + line0 + 32,
        first_row + line0 + 48,
    );
    let (rm0, rm1, rm2, rm3) = (r0 < m, r1 < m, r2 < m, r3 < m);
    let (c0, c1, c2, c3) = (
        first_column + line0,
        first_column + line0 + 16,
        first_column + line0 + 32,
        first_column + line0 + 48,
    );
    let (bm0, bm1, bm2, bm3) = (c0 < n, c1 < n, c2 < n, c3 < n);
    let (b_base0, b_base1, b_base2, b_base3) = (c0 * k, c1 * k, c2 * k, c3 * k);

    let (a_base0, a_base1, a_base2, a_base3) = if MODE == 0 {
        (
            (a_offset + r0) * k,
            (a_offset + r1) * k,
            (a_offset + r2) * k,
            (a_offset + r3) * k,
        )
    } else if MODE == 1 {
        let stride = params.get(8);
        (
            (a_offset + r0) * stride,
            (a_offset + r1) * stride,
            (a_offset + r2) * stride,
            (a_offset + r3) * stride,
        )
    } else {
        (0, 0, 0, 0)
    };

    let (sy0, sx0, sy1, sx1, sy2, sx2, sy3, sx3) = if MODE == 2 {
        let (out_width, stride_y, stride_x) = (params.get(8), params.get(11), params.get(12));
        let y0 = udiv(r0, out_width);
        let y1 = udiv(r1, out_width);
        let y2 = udiv(r2, out_width);
        let y3 = udiv(r3, out_width);
        (
            y0 * stride_y,
            (r0 - y0 * out_width) * stride_x,
            y1 * stride_y,
            (r1 - y1 * out_width) * stride_x,
            y2 * stride_y,
            (r2 - y2 * out_width) * stride_x,
            y3 * stride_y,
            (r3 - y3 * out_width) * stride_x,
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0)
    };

    let mut depth = 0u32;
    while depth < k {
        let col = depth + p_load;
        let col_in = col < k;
        if MODE == 0 {
            tile_a.set(tile_off, load_linear_at::<0>(rm0, col_in, a_base0, col));
            tile_a.set(tile_off + 16, load_linear_at::<0>(rm1, col_in, a_base1, col));
            tile_a.set(tile_off + 32, load_linear_at::<0>(rm2, col_in, a_base2, col));
            tile_a.set(tile_off + 48, load_linear_at::<0>(rm3, col_in, a_base3, col));
        } else if MODE == 1 {
            let (frames, inputs, dilation, left) =
                (params.get(6), params.get(7), params.get(9), params.get(10));
            let tap = udiv(col, inputs);
            let channel = col - tap * inputs;
            let tap_d = tap * dilation;
            tile_a.set(
                tile_off,
                load_conv1d_at(rm0, col_in, a_base0, tap_d, channel, frames, inputs, left),
            );
            tile_a.set(
                tile_off + 16,
                load_conv1d_at(rm1, col_in, a_base1, tap_d, channel, frames, inputs, left),
            );
            tile_a.set(
                tile_off + 32,
                load_conv1d_at(rm2, col_in, a_base2, tap_d, channel, frames, inputs, left),
            );
            tile_a.set(
                tile_off + 48,
                load_conv1d_at(rm3, col_in, a_base3, tap_d, channel, frames, inputs, left),
            );
        } else {
            let (height, width) = (params.get(6), params.get(7));
            let (inputs, kw) = (params.get(9), params.get(10));
            let (pad_y, pad_x) = (params.get(13), params.get(14));
            let (dilation_y, dilation_x) = (params.get(15), params.get(16));
            let spot = udiv(col, inputs);
            let channel = col - spot * inputs;
            let ki = udiv(spot, kw);
            let kj = spot - ki * kw;
            let dy = ki * dilation_y;
            let dx = kj * dilation_x;
            tile_a.set(
                tile_off,
                load_conv2d_at(
                    rm0, col_in, sy0, sx0, dy, dx, channel, height, width, pad_y, pad_x, inputs,
                ),
            );
            tile_a.set(
                tile_off + 16,
                load_conv2d_at(
                    rm1, col_in, sy1, sx1, dy, dx, channel, height, width, pad_y, pad_x, inputs,
                ),
            );
            tile_a.set(
                tile_off + 32,
                load_conv2d_at(
                    rm2, col_in, sy2, sx2, dy, dx, channel, height, width, pad_y, pad_x, inputs,
                ),
            );
            tile_a.set(
                tile_off + 48,
                load_conv2d_at(
                    rm3, col_in, sy3, sx3, dy, dx, channel, height, width, pad_y, pad_x, inputs,
                ),
            );
        }
        tile_b.set(tile_off, load_linear_at::<1>(bm0, col_in, b_base0, col));
        tile_b.set(tile_off + 16, load_linear_at::<1>(bm1, col_in, b_base1, col));
        tile_b.set(tile_off + 32, load_linear_at::<1>(bm2, col_in, b_base2, col));
        tile_b.set(tile_off + 48, load_linear_at::<1>(bm3, col_in, b_base3, col));
        barrier();
        let count = smaller(DEPTH, k - depth);
        let mut p = 0u32;
        while p < count {
            let at = p * TILE_STRIDE;
            let (w0, w1, w2, w3) = (
                tile_b.get(at + column),
                tile_b.get(at + column + 1),
                tile_b.get(at + column + 2),
                tile_b.get(at + column + 3),
            );
            row_of_four!(a00, a01, a02, a03, tile_a.get(at + row), w0, w1, w2, w3);
            row_of_four!(a10, a11, a12, a13, tile_a.get(at + row + 1), w0, w1, w2, w3);
            row_of_four!(a20, a21, a22, a23, tile_a.get(at + row + 2), w0, w1, w2, w3);
            row_of_four!(a30, a31, a32, a33, tile_a.get(at + row + 3), w0, w1, w2, w3);
            p += 1;
        }
        barrier();
        depth += DEPTH;
        if (depth % SEGMENT == 0) | (depth >= k) {
            // 刚结束的一段从 depth − 256 之前开始：它是第一段时 depth ≤ 256。
            let first = (depth <= SEGMENT) & (has_bias == 0);
            fold_four!(v00, v01, v02, v03, a00, a01, a02, a03, first);
            fold_four!(v10, v11, v12, v13, a10, a11, a12, a13, first);
            fold_four!(v20, v21, v22, v23, a20, a21, a22, a23, first);
            fold_four!(v30, v31, v32, v33, a30, a31, a32, a33, first);
        }
    }
    let (r, c) = (first_row + row, first_column + column);
    store_c(r, c, v00);
    store_c(r, c + 1, v01);
    store_c(r, c + 2, v02);
    store_c(r, c + 3, v03);
    store_c(r + 1, c, v10);
    store_c(r + 1, c + 1, v11);
    store_c(r + 1, c + 2, v12);
    store_c(r + 1, c + 3, v13);
    store_c(r + 2, c, v20);
    store_c(r + 2, c + 1, v21);
    store_c(r + 2, c + 2, v22);
    store_c(r + 2, c + 3, v23);
    store_c(r + 3, c, v30);
    store_c(r + 3, c + 1, v31);
    store_c(r + 3, c + 2, v32);
    store_c(r + 3, c + 3, v33);
}

/// 线性层：A 为行主序。
#[unsafe(no_mangle)]
pub extern "C" fn nn_gemm() {
    gemm::<0>();
}

/// 一维卷积：隐式 im2col。
#[unsafe(no_mangle)]
pub extern "C" fn nn_gemm_conv1d() {
    gemm::<1>();
}

/// 二维卷积：隐式 im2col。
#[unsafe(no_mangle)]
pub extern "C" fn nn_gemm_conv2d() {
    gemm::<2>();
}

/// 高吞吐 128×128 瓦片近似线性矩阵乘（`Precision::Approximate` 专用，每组 256 线程、每线程 8×8 子块）：
/// - 共享内存步长 129 消除 32-bank 冲突，跨步 16 布局使 warp 内 16 线程对 A 广播、对 B/C 单元步长合并访存；
/// - 直接硬件 `fma` 累加，省去 16 个 `SEGMENT=256` 分段折叠寄存器与分支，算术强度翻倍、显存带宽减半。
/// 缓冲区与 `nn_gemm` 相同：0 A，1 B，2 偏置，3 C，4 参数 [m, n, k, a_offset, c_offset, 有偏置]。
/// 组：[⌈n / 128⌉, ⌈m / 128⌉]。
const FAST_DEPTH: u32 = 8;
const FAST_STRIDE: u32 = 129;
type FastTileA = SharedF32<0, 1032>;
type FastTileB = SharedF32<1, 1032>;

macro_rules! fma_row_eight {
    ($v0:ident, $v1:ident, $v2:ident, $v3:ident, $v4:ident, $v5:ident, $v6:ident, $v7:ident,
     $x:expr, $w0:ident, $w1:ident, $w2:ident, $w3:ident, $w4:ident, $w5:ident, $w6:ident, $w7:ident) => {
        let x = $x;
        $v0 = fma(x, $w0, $v0);
        $v1 = fma(x, $w1, $v1);
        $v2 = fma(x, $w2, $v2);
        $v3 = fma(x, $w3, $v3);
        $v4 = fma(x, $w4, $v4);
        $v5 = fma(x, $w5, $v5);
        $v6 = fma(x, $w6, $v6);
        $v7 = fma(x, $w7, $v7);
    };
}

macro_rules! store_row_eight {
    ($r:expr, $c:expr, $v0:ident, $v1:ident, $v2:ident, $v3:ident, $v4:ident, $v5:ident, $v6:ident, $v7:ident) => {
        let rr = $r;
        let cc = $c;
        store_c(rr, cc, $v0);
        store_c(rr, cc + 16, $v1);
        store_c(rr, cc + 32, $v2);
        store_c(rr, cc + 48, $v3);
        store_c(rr, cc + 64, $v4);
        store_c(rr, cc + 80, $v5);
        store_c(rr, cc + 96, $v6);
        store_c(rr, cc + 112, $v7);
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gemm_fast_128() {
    let params = U32Buffer::<4>;
    let (tile_a, tile_b) = (FastTileA {}, FastTileB {});
    let (m, n, k, a_offset) = (params.get(0), params.get(1), params.get(2), params.get(3));
    let local = local_id(0);
    let (first_row, first_column) = (group_id(1) * 128, group_id(0) * 128);
    let (ty, tx) = (local / 16, local % 16);

    let (b0, b1, b2, b3, b4, b5, b6, b7) = (
        bias_of(first_column + tx),
        bias_of(first_column + tx + 16),
        bias_of(first_column + tx + 32),
        bias_of(first_column + tx + 48),
        bias_of(first_column + tx + 64),
        bias_of(first_column + tx + 80),
        bias_of(first_column + tx + 96),
        bias_of(first_column + tx + 112),
    );
    let (mut v00, mut v01, mut v02, mut v03, mut v04, mut v05, mut v06, mut v07) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v10, mut v11, mut v12, mut v13, mut v14, mut v15, mut v16, mut v17) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v20, mut v21, mut v22, mut v23, mut v24, mut v25, mut v26, mut v27) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v30, mut v31, mut v32, mut v33, mut v34, mut v35, mut v36, mut v37) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v40, mut v41, mut v42, mut v43, mut v44, mut v45, mut v46, mut v47) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v50, mut v51, mut v52, mut v53, mut v54, mut v55, mut v56, mut v57) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v60, mut v61, mut v62, mut v63, mut v64, mut v65, mut v66, mut v67) =
        (b0, b1, b2, b3, b4, b5, b6, b7);
    let (mut v70, mut v71, mut v72, mut v73, mut v74, mut v75, mut v76, mut v77) =
        (b0, b1, b2, b3, b4, b5, b6, b7);

    // 256 线程加载 128 × 8 块：每线程负责 4 行，p = local % 8 恒定
    let (l0, p_load) = (local / 8, local % 8);
    let tile_off = p_load * FAST_STRIDE + l0;
    let (r0, r1, r2, r3) = (
        first_row + l0,
        first_row + l0 + 32,
        first_row + l0 + 64,
        first_row + l0 + 96,
    );
    let (rm0, rm1, rm2, rm3) = (r0 < m, r1 < m, r2 < m, r3 < m);
    let (a_base0, a_base1, a_base2, a_base3) = (
        (a_offset + r0) * k,
        (a_offset + r1) * k,
        (a_offset + r2) * k,
        (a_offset + r3) * k,
    );
    let (c0, c1, c2, c3) = (
        first_column + l0,
        first_column + l0 + 32,
        first_column + l0 + 64,
        first_column + l0 + 96,
    );
    let (bm0, bm1, bm2, bm3) = (c0 < n, c1 < n, c2 < n, c3 < n);
    let (b_base0, b_base1, b_base2, b_base3) = (c0 * k, c1 * k, c2 * k, c3 * k);

    let mut depth = 0u32;
    while depth < k {
        let col = depth + p_load;
        let col_in = col < k;
        tile_a.set(tile_off, load_linear_at::<0>(rm0, col_in, a_base0, col));
        tile_a.set(tile_off + 32, load_linear_at::<0>(rm1, col_in, a_base1, col));
        tile_a.set(tile_off + 64, load_linear_at::<0>(rm2, col_in, a_base2, col));
        tile_a.set(tile_off + 96, load_linear_at::<0>(rm3, col_in, a_base3, col));
        tile_b.set(tile_off, load_linear_at::<1>(bm0, col_in, b_base0, col));
        tile_b.set(tile_off + 32, load_linear_at::<1>(bm1, col_in, b_base1, col));
        tile_b.set(tile_off + 64, load_linear_at::<1>(bm2, col_in, b_base2, col));
        tile_b.set(tile_off + 96, load_linear_at::<1>(bm3, col_in, b_base3, col));
        barrier();
        let count = smaller(FAST_DEPTH, k - depth);
        let mut p = 0u32;
        while p < count {
            let at = p * FAST_STRIDE;
            let (w0, w1, w2, w3, w4, w5, w6, w7) = (
                tile_b.get(at + tx),
                tile_b.get(at + tx + 16),
                tile_b.get(at + tx + 32),
                tile_b.get(at + tx + 48),
                tile_b.get(at + tx + 64),
                tile_b.get(at + tx + 80),
                tile_b.get(at + tx + 96),
                tile_b.get(at + tx + 112),
            );
            fma_row_eight!(v00, v01, v02, v03, v04, v05, v06, v07, tile_a.get(at + ty), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v10, v11, v12, v13, v14, v15, v16, v17, tile_a.get(at + ty + 16), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v20, v21, v22, v23, v24, v25, v26, v27, tile_a.get(at + ty + 32), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v30, v31, v32, v33, v34, v35, v36, v37, tile_a.get(at + ty + 48), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v40, v41, v42, v43, v44, v45, v46, v47, tile_a.get(at + ty + 64), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v50, v51, v52, v53, v54, v55, v56, v57, tile_a.get(at + ty + 80), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v60, v61, v62, v63, v64, v65, v66, v67, tile_a.get(at + ty + 96), w0, w1, w2, w3, w4, w5, w6, w7);
            fma_row_eight!(v70, v71, v72, v73, v74, v75, v76, v77, tile_a.get(at + ty + 112), w0, w1, w2, w3, w4, w5, w6, w7);
            p += 1;
        }
        barrier();
        depth += FAST_DEPTH;
    }
    let (rb, cb) = (first_row + ty, first_column + tx);
    store_row_eight!(rb, cb, v00, v01, v02, v03, v04, v05, v06, v07);
    store_row_eight!(rb + 16, cb, v10, v11, v12, v13, v14, v15, v16, v17);
    store_row_eight!(rb + 32, cb, v20, v21, v22, v23, v24, v25, v26, v27);
    store_row_eight!(rb + 48, cb, v30, v31, v32, v33, v34, v35, v36, v37);
    store_row_eight!(rb + 64, cb, v40, v41, v42, v43, v44, v45, v46, v47);
    store_row_eight!(rb + 80, cb, v50, v51, v52, v53, v54, v55, v56, v57);
    store_row_eight!(rb + 96, cb, v60, v61, v62, v63, v64, v65, v66, v67);
    store_row_eight!(rb + 112, cb, v70, v71, v72, v73, v74, v75, v76, v77);
}

// ---------------------------------------------------------------------------------------------
// 逐行归一化

/// 一行（不超过 4096 个）与算出的统计量。
type Row = SharedF32<0, 4096>;
type Stats = SharedF32<1, 4>;

/// 64 线程工作组并行树状最大值归约（IEEE 有限浮点下与串行严格 0-ULP 逐位一致）。
#[inline(always)]
fn reduce_max_64<const SLOT: u32>(local: u32, value: f32) -> f32 {
    let buf = SharedF32::<SLOT, 64>;
    buf.set(local, value);
    barrier();
    let mut step = 32u32;
    while step > 0 {
        if local < step {
            buf.set(local, max(buf.get(local), buf.get(local + step)));
        }
        barrier();
        step >>= 1;
    }
    let out = buf.get(0);
    // 确保所有 warp 均读完 buf[0] 后，后续同槽归约才能覆写该共享内存。
    barrier();
    out
}

/// 64 线程工作组并行树状求和归约（供 `Precision::Approximate` 快速路径使用，64 线程全满载）。
#[inline(always)]
fn reduce_sum_64<const SLOT: u32>(local: u32, value: f32) -> f32 {
    let buf = SharedF32::<SLOT, 64>;
    buf.set(local, value);
    barrier();
    let mut step = 32u32;
    while step > 0 {
        if local < step {
            buf.set(local, buf.get(local) + buf.get(local + step));
        }
        barrier();
        step >>= 1;
    }
    let out = buf.get(0);
    // 确保所有 warp 均读完 buf[0] 后，后续同槽归约才能覆写该共享内存。
    barrier();
    out
}

/// 每组 64 个线程一行：
/// - `FAST == false`：读进共享内存后由第 0 个线程依次求和（与 CPU 的顺序严格逐位相同）；
/// - `FAST == true`：全部 64 个线程并行分段累加 + 6 步树状归约（供 `--approximate` 模式）。
/// KIND 0：LayerNorm（参数 3 的第 0 位为有权重，第 1 位为有偏置）；1：RMSNorm（有权重）；
/// 2：GroupedRMSNorm（参数 3 为每行分组数 `groups_per_row`，按 `row % groups_per_row` 索引权重组）。
/// 缓冲区：0 输入，1 权重，2 偏置，3 输出，4 参数 [rows, width, eps 的位, 标志, groups_x]。
#[inline(always)]
fn norm<const KIND: u32, const FAST: bool>() {
    let (input, weight, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let (row_cache, stats) = (Row {}, Stats {});
    let (rows, width, epsilon) = (params.get(0), params.get(1), from_bits(params.get(2)));
    let flags = params.get(3);
    let local = local_id(0);
    let wanted = flat_group(params.get(4));
    // 多出的组算最后一行，不写出（屏障前不能提前返回）。
    let row = smaller(wanted, rows - 1);
    let base = row * width;
    let count = width as f32;

    if FAST {
        let mut local_sum = 0.0f32;
        let mut c = local;
        while c < width {
            let v = input.get(base + c);
            row_cache.set(c, v);
            if KIND == 0 {
                local_sum += v;
            } else {
                local_sum += v * v;
            }
            c += 64;
        }
        let total = reduce_sum_64::<2>(local, local_sum);
        if KIND == 0 {
            let mean = total / count;
            let mut local_sq = 0.0f32;
            let mut c = local;
            while c < width {
                let d = row_cache.get(c) - mean;
                local_sq += d * d;
                c += 64;
            }
            let total_sq = reduce_sum_64::<2>(local, local_sq);
            if local == 0 {
                stats.set(0, mean);
                stats.set(1, 1.0 / sqrt(total_sq / count + epsilon));
            }
        } else if local == 0 {
            stats.set(0, 0.0);
            stats.set(1, 1.0 / sqrt(total / count + epsilon));
        }
        barrier();
    } else {
        let mut c = local;
        while c < width {
            row_cache.set(c, input.get(base + c));
            c += 64;
        }
        barrier();
        if local == 0 {
            if KIND == 0 {
                let mut sum = negative_zero();
                let mut i = 0u32;
                while i < width {
                    sum += row_cache.get(i);
                    i += 1;
                }
                let mean = sum / count;
                let mut squares = negative_zero();
                let mut i = 0u32;
                while i < width {
                    let difference = row_cache.get(i) - mean;
                    squares += difference * difference;
                    i += 1;
                }
                let variance = squares / count;
                stats.set(0, mean);
                stats.set(1, 1.0 / sqrt(variance + epsilon));
            } else {
                let mut squares = negative_zero();
                let mut i = 0u32;
                while i < width {
                    let value = row_cache.get(i);
                    squares += value * value;
                    i += 1;
                }
                let mean = squares / count;
                stats.set(0, 0.0);
                stats.set(1, 1.0 / sqrt(mean + epsilon));
            }
        }
        barrier();
    }
    let (mean, scale) = (stats.get(0), stats.get(1));
    let (has_weight, has_bias) = (flags & 1 != 0, flags & 2 != 0);
    let mut c = local;
    while c < width {
        let value = row_cache.get(c);
        let result = if KIND == 0 {
            let normalized = (value - mean) * scale;
            // CPU：有权重时 × 权重（再按需 + 偏置）；没有权重时 + 偏置或 + 0.0。
            if has_weight {
                let weighted = normalized * weight.get(c);
                if has_bias {
                    weighted + bias.get(c)
                } else {
                    weighted
                }
            } else {
                let addend = if has_bias { bias.get(c) } else { 0.0 };
                normalized + addend
            }
        } else {
            let weight_base = if KIND == 2 {
                urem(row, flags) * width
            } else {
                0
            };
            weight.get(weight_base + c) * (value * scale)
        };
        if wanted < rows {
            output.set(base + c, result);
        }
        c += 64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_layer_norm() {
    norm::<0, false>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_rms_norm() {
    norm::<1, false>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_grouped_rms_norm() {
    norm::<2, false>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_layer_norm_fast() {
    norm::<0, true>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_rms_norm_fast() {
    norm::<1, true>();
}

// ---------------------------------------------------------------------------------------------
// 逐元素运算

/// 激活函数（nncoss-nn `Activation::apply_one`）：0 恒等，1 ReLU，2 GELU，3 tanh 近似的 GELU，4 SiLU，5 Sigmoid。
#[inline(always)]
fn activate<const ACT: u32>(x: f32) -> f32 {
    if ACT == 0 {
        x
    } else if ACT == 1 {
        max(x, 0.0)
    } else if ACT == 2 {
        gelu(x)
    } else if ACT == 3 {
        gelu_tanh(x)
    } else if ACT == 4 {
        silu(x)
    } else {
        sigmoid(x)
    }
}

/// 每个线程一个元素。OP 0：激活 a；1：激活(a) × b；2：a + b[i % period]；
/// 3：a + c[i % period] × b（层缩放的残差）；4：Snake，a + c[ch] × sin²(a × b[ch])，ch = i % period；
/// 5：限制在 [参数 3, 参数 4]（f32 的位）之间。
/// 缓冲区：0 a，1 b，2 c，3 输出，4 参数 [count, groups_x, period, low, high]。每组 256 个线程。
#[inline(always)]
fn elementwise<const OP: u32, const ACT: u32>() {
    let (a, b, c, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let (count, period) = (params.get(0), params.get(2));
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let x = a.get(index);
        let result = if OP == 0 {
            activate::<ACT>(x)
        } else if OP == 1 {
            activate::<ACT>(x) * b.get(index)
        } else if OP == 2 {
            x + b.get(urem(index, period))
        } else if OP == 3 {
            x + c.get(urem(index, period)) * b.get(index)
        } else if OP == 4 {
            let channel = urem(index, period);
            x + c.get(channel) * sin_squared(x * b.get(channel))
        } else {
            clamp(x, from_bits(params.get(3)), from_bits(params.get(4)))
        };
        output.set(index, result);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_relu() {
    elementwise::<0, 1>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gelu() {
    elementwise::<0, 2>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gelu_tanh() {
    elementwise::<0, 3>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_silu() {
    elementwise::<0, 4>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_sigmoid() {
    elementwise::<0, 5>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_identity() {
    elementwise::<1, 0>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_relu() {
    elementwise::<1, 1>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_gelu() {
    elementwise::<1, 2>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_gelu_tanh() {
    elementwise::<1, 3>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_silu() {
    elementwise::<1, 4>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_gated_sigmoid() {
    elementwise::<1, 5>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_add() {
    elementwise::<2, 0>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_add_scaled() {
    elementwise::<3, 0>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_snake() {
    elementwise::<4, 0>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_clamp() {
    elementwise::<5, 0>();
}

// ---------------------------------------------------------------------------------------------
// RoPE 与注意力

/// 每个线程旋转一对：第 row 行（位置 row）、第 head 个头的第 i 对。表为 [位置][head_dim / 2] 个
/// (cos, sin)。MODE（参数 3）0：前一半与后一半配对；1：相邻的两个配对。
/// 缓冲区：0 输入，1 表，2 输出，3 参数 [rows, width, head_dim, mode, groups_x]。每组 256 个线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_rope() {
    let (input, table, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let (rows, width, head_dim, mode) =
        (params.get(0), params.get(1), params.get(2), params.get(3));
    let half = head_dim / 2;
    let pairs = width / 2;
    let index = flat_group(params.get(4)) * 256 + local_id(0);
    if index < rows * pairs {
        let row = udiv(index, pairs);
        let rest = index - row * pairs;
        let head = udiv(rest, half);
        let i = rest - head * half;
        let start = row * width + head * head_dim;
        let (first, second) = if mode == 0 {
            (start + i, start + half + i)
        } else {
            (start + 2 * i, start + 2 * i + 1)
        };
        let at = (row * half + i) * 2;
        let (cosine, sine) = (table.get(at), table.get(at + 1));
        let (x, y) = (input.get(first), input.get(second));
        output.set(first, x * cosine - y * sine);
        output.set(second, y * cosine + x * sine);
    }
}

/// 一个位置看到的范围最多这么多个位置。
const MAX_SPAN: u32 = 4096;
type Scores = SharedF32<0, 4096>;
/// 缓存当前 (frame, head) 的 Q 向量到共享内存，避免每个 key 重复读全局显存。
type QCache = SharedF32<2, 256>;

/// 组 (Q 头, 位置)，64 个线程：nncoss-nn `Attention::forward` 中一个 (位置, 头) 的计算。
/// - 缓存 Q 向量到共享内存、64 线程并行树状求最大值、提前并行归一化 `scores[s]` 消除内层重复除法；
/// - `FAST == false`：权重总和按第 0 线程左到右累加、`scores[s] / total` 与 CPU 严格 0-ULP 逐位一致；
/// - `FAST == true`：权重总和 64 线程并行树状归约并乘 `1/total`（供 `--approximate` 快速模式）。
/// 缓冲区：0 q（[位置][heads × head_dim]），1 k，2 v（[位置][kv_heads × head_dim]），
/// 3 范围（[位置][first, end]，u32），4 输出，5 参数 [heads, kv_heads, head_dim, scale 的位]。
#[inline(always)]
fn attention_impl<const FAST: bool>() {
    let (query, key, value, ranges, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
        F32Buffer::<4>,
        U32Buffer::<5>,
    );
    let (scores, stats, q_cache) = (Scores {}, Stats {}, QCache {});
    let (heads, kv_heads, head_dim) = (params.get(0), params.get(1), params.get(2));
    let scale = from_bits(params.get(3));
    let local = local_id(0);
    let (head, frame) = (group_id(0), group_id(1));
    let kv_head = udiv(head, udiv(heads, kv_heads));
    let (width, kv_width) = (heads * head_dim, kv_heads * head_dim);
    let kv_off = kv_head * head_dim;
    let first = ranges.get(frame * 2);
    let span = smaller(ranges.get(frame * 2 + 1) - first, MAX_SPAN);
    let q_base = frame * width + head * head_dim;

    let q_cached = smaller(head_dim, 256);
    let mut d = local;
    while d < q_cached {
        q_cache.set(d, query.get(q_base + d));
        d += 64;
    }
    barrier();

    let mut local_max = from_bits(0xff80_0000);
    let mut s = local;
    while s < span {
        let k_base = (first + s) * kv_width + kv_off;
        let mut dot = negative_zero();
        let mut d = 0u32;
        while d < q_cached {
            dot += q_cache.get(d) * key.get(k_base + d);
            d += 1;
        }
        while d < head_dim {
            dot += query.get(q_base + d) * key.get(k_base + d);
            d += 1;
        }
        let sc = dot * scale;
        scores.set(s, sc);
        local_max = max(local_max, sc);
        s += 64;
    }
    let maximum = reduce_max_64::<3>(local, local_max);

    let mut local_sum = 0.0f32;
    let mut s = local;
    while s < span {
        let e = exp(scores.get(s) - maximum);
        scores.set(s, e);
        local_sum += e;
        s += 64;
    }

    let total = if FAST {
        reduce_sum_64::<3>(local, local_sum)
    } else {
        barrier();
        if local == 0 {
            let mut sum = negative_zero();
            let mut s = 0u32;
            while s < span {
                sum += scores.get(s);
                s += 1;
            }
            stats.set(1, sum);
        }
        barrier();
        stats.get(1)
    };

    // 提前在 64 线程上并行归一化权重：彻底消除下方 d × s 内层循环中重复执行 head_dim 倍的浮点除法。
    let inv_total = if FAST { 1.0 / total } else { 0.0 };
    let mut s = local;
    while s < span {
        let w = if FAST {
            scores.get(s) * inv_total
        } else {
            scores.get(s) / total
        };
        scores.set(s, w);
        s += 64;
    }
    barrier();

    let mut d = local;
    while d < head_dim {
        let mut sum = 0.0f32;
        let mut s = 0u32;
        while s < span {
            sum += scores.get(s) * value.get((first + s) * kv_width + kv_off + d);
            s += 1;
        }
        output.set(q_base + d, sum);
        d += 64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_attention() {
    attention_impl::<false>();
}

#[unsafe(no_mangle)]
pub extern "C" fn nn_attention_fast() {
    attention_impl::<true>();
}

// ---------------------------------------------------------------------------------------------
// 一维卷积的特殊情形与转置卷积

/// 输出只有一个通道的一维卷积（nncoss-nn 不用矩阵乘的情形）：每个线程一个输出时刻，
/// 结果 = 偏置（或 0），每个落在输入内的抽头加上 Σ 权重 × 输入（从 −0 起依次相加）。
/// 缓冲区：0 输入 [frames][inputs]，1 权重 [kernel][inputs]，2 偏置，3 输出，
/// 4 参数 [count, groups_x, frames, inputs, kernel, stride, dilation, left, 有偏置]。
#[unsafe(no_mangle)]
pub extern "C" fn nn_conv1d_single() {
    let (input, weight, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let count = params.get(0);
    let (frames, inputs, kernel) = (params.get(2), params.get(3), params.get(4));
    let (stride, dilation, left) = (params.get(5), params.get(6), params.get(7));
    let time = flat_group(params.get(1)) * 256 + local_id(0);
    if time < count {
        let start = bias.get(0);
        let mut sum = if params.get(8) != 0 { start } else { 0.0 };
        let mut tap = 0u32;
        while tap < kernel {
            let source = time * stride + tap * dilation;
            let valid = (source >= left) & (source < left + frames);
            let row = if valid { source - left } else { 0 };
            let mut part = negative_zero();
            let mut c = 0u32;
            while c < inputs {
                part += weight.get(tap * inputs + c) * input.get(row * inputs + c);
                c += 1;
            }
            sum = if valid { sum + part } else { sum };
            tap += 1;
        }
        output.set(time, sum);
    }
}

/// 深度可分离的一维卷积（每个通道单独卷积）：每个线程一个 (时刻, 通道)，从偏置（或 0）起
/// 依次加上落在输入内的抽头的 权重 × 输入。
/// 缓冲区：0 输入 [frames][channels]，1 权重 [kernel][channels]，2 偏置，3 输出，
/// 4 参数 [count, groups_x, frames, channels, kernel, stride, dilation, left, 有偏置]。
#[unsafe(no_mangle)]
pub extern "C" fn nn_depthwise1d() {
    let (input, weight, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let count = params.get(0);
    let (frames, channels, kernel) = (params.get(2), params.get(3), params.get(4));
    let (stride, dilation, left) = (params.get(5), params.get(6), params.get(7));
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let time = udiv(index, channels);
        let channel = index - time * channels;
        let start = bias.get(channel);
        let mut value = if params.get(8) != 0 { start } else { 0.0 };
        let mut tap = 0u32;
        while tap < kernel {
            let source = time * stride + tap * dilation;
            let valid = (source >= left) & (source < left + frames);
            let row = if valid { source - left } else { 0 };
            let term = weight.get(tap * channels + channel) * input.get(row * channels + channel);
            value = if valid { value + term } else { value };
            tap += 1;
        }
        output.set(index, value);
    }
}

/// 转置卷积的重叠相加：输出的第 n 个时刻（完整输出中的 n + trim）= 偏置（或 0）依次加上
/// 输入帧 t, t − 1, … 的乘积中对应抽头的一段（与 CPU 的顺序相同）。乘积为
/// [来源帧][kernel × outputs]，是第 source_first 帧起的一段。每个线程一个 (时刻, 通道)，
/// 处理第 first 个时刻起的 count 个时刻（乘积分块计算时每块一次）。
/// 缓冲区：0 乘积，1 偏置，2 输出 [length][outputs]，3 参数
/// [count × outputs, groups_x, first, outputs, kernel, stride, trim, frames, source_first, 有偏置]。
#[unsafe(no_mangle)]
pub extern "C" fn nn_overlap_add() {
    let (products, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let total = params.get(0);
    let (first, outputs, kernel, stride) =
        (params.get(2), params.get(3), params.get(4), params.get(5));
    let (trim, frames, source_first) = (params.get(6), params.get(7), params.get(8));
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < total {
        let n = first + udiv(index, outputs);
        let channel = urem(index, outputs);
        let position = n + trim;
        let time = udiv(position, stride);
        let phase = position - time * stride;
        let width = kernel * outputs;
        let start = bias.get(channel);
        let mut value = if params.get(9) != 0 { start } else { 0.0 };
        // CPU 依次取 back = 0, 1, …（抽头 phase + back × stride < kernel），跳过来源帧不在输入中的；
        // 这里直接从第一个来源帧 < frames 的 back 开始，到来源帧 < source_first 之前结束，
        // 每次都有效（循环里没有分支），相加的顺序相同。
        let low = if time >= frames { time - frames + 1 } else { 0 };
        // 主机保证 source_first ≤ 这一块的每个时刻（写成饱和减法时 LLVM 生成 SPIR-V 后端不支持的
        // usub.sat）。
        let high = time - source_first;
        let mut back = low;
        while (phase + back * stride < kernel) & (back <= high) {
            let source = time - back;
            let at = (source - source_first) * width + (phase + back * stride) * outputs + channel;
            value += products.get(at);
            back += 1;
        }
        output.set(n * outputs + channel, value);
    }
}

// ---------------------------------------------------------------------------------------------
// 二维深度可分离卷积、池化、上采样、RoIAlign、通道切片/写入与 GroupNorm

/// 深度可分离二维卷积（`groups = inputs = outputs`）：
/// 缓冲区：0 输入 `[H][W][C]`，1 权重 `[kh][kw][C]`，2 偏置 `[C]`，3 输出 `[oh][ow][C]`，
/// 4 参数 `[count, groups_x, H, W, C, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw, has_bias]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_depthwise2d() {
    let (input, weight, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (h, w, c) = (params.get(2), params.get(3), params.get(4));
        let (kh, kw) = (params.get(5), params.get(6));
        let ow = params.get(8);
        let (sh, sw) = (params.get(9), params.get(10));
        let (ph, pw) = (params.get(11), params.get(12));
        let (dh, dw) = (params.get(13), params.get(14));
        let pos = udiv(index, c);
        let ch = index - pos * c;
        let oy = udiv(pos, ow);
        let ox = pos - oy * ow;
        let has_bias = params.get(15) != 0;
        let b_idx = if has_bias { ch } else { 0 };
        let start = bias.get(b_idx);
        let mut acc = if has_bias { start } else { 0.0 };
        let mut i = 0u32;
        while i < kh {
            let sy_p = oy * sh + i * dh;
            let valid_y = (sy_p >= ph) & (sy_p < ph + h);
            let sy = if valid_y { sy_p - ph } else { 0 };
            let mut j = 0u32;
            while j < kw {
                let sx_p = ox * sw + j * dw;
                let valid = valid_y & (sx_p >= pw) & (sx_p < pw + w);
                let sx = if valid { sx_p - pw } else { 0 };
                let term = weight.get((i * kw + j) * c + ch) * input.get((sy * w + sx) * c + ch);
                acc = if valid { acc + term } else { acc };
                j += 1;
            }
            i += 1;
        }
        output.set(index, acc);
    }
}

/// 二维最大池化（`[H][W][C]` → `[oh][ow][C]`）。
/// 缓冲区：0 输入，1 输出，2 参数 `[count, groups_x, H, W, C, kh, kw, ow, sh, sw, ph, pw]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_max_pool2d() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (h, w, c) = (params.get(2), params.get(3), params.get(4));
        let (kh, kw, ow) = (params.get(5), params.get(6), params.get(7));
        let (sh, sw, ph, pw) = (params.get(8), params.get(9), params.get(10), params.get(11));
        let pos = udiv(index, c);
        let ch = index - pos * c;
        let oy = udiv(pos, ow);
        let ox = pos - oy * ow;
        let mut best = from_bits(0xff80_0000);
        let mut i = 0u32;
        while i < kh {
            let sy_p = oy * sh + i;
            let valid_y = (sy_p >= ph) & (sy_p < ph + h);
            let sy = if valid_y { sy_p - ph } else { 0 };
            let mut j = 0u32;
            while j < kw {
                let sx_p = ox * sw + j;
                let valid = valid_y & (sx_p >= pw) & (sx_p < pw + w);
                let sx = if valid { sx_p - pw } else { 0 };
                let s = input.get((sy * w + sx) * c + ch);
                best = if valid & (s > best) { s } else { best };
                j += 1;
            }
            i += 1;
        }
        output.set(index, best);
    }
}

/// 二维平均池化（`[H][W][C]` → `[oh][ow][C]`）。
/// 缓冲区：0 输入，1 输出，2 参数 `[count, groups_x, H, W, C, kh, kw, ow, sh, sw, ph, pw, count_include_pad]`。
#[unsafe(no_mangle)]
pub extern "C" fn nn_avg_pool2d() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (h, w, c) = (params.get(2), params.get(3), params.get(4));
        let (kh, kw, ow) = (params.get(5), params.get(6), params.get(7));
        let (sh, sw, ph, pw) = (params.get(8), params.get(9), params.get(10), params.get(11));
        let include_pad = params.get(12) != 0;
        let pos = udiv(index, c);
        let ch = index - pos * c;
        let oy = udiv(pos, ow);
        let ox = pos - oy * ow;
        let mut sum = 0.0f32;
        let mut valid_count = 0u32;
        let mut i = 0u32;
        while i < kh {
            let sy_p = oy * sh + i;
            let valid_y = (sy_p >= ph) & (sy_p < ph + h);
            let sy = if valid_y { sy_p - ph } else { 0 };
            let mut j = 0u32;
            while j < kw {
                let sx_p = ox * sw + j;
                let valid = valid_y & (sx_p >= pw) & (sx_p < pw + w);
                let sx = if valid { sx_p - pw } else { 0 };
                let s = input.get((sy * w + sx) * c + ch);
                sum = if valid { sum + s } else { sum };
                valid_count = if valid { valid_count + 1 } else { valid_count };
                j += 1;
            }
            i += 1;
        }
        let denom_u = if include_pad {
            kh * kw
        } else if valid_count > 1 {
            valid_count
        } else {
            1
        };
        let inv = 1.0 / (denom_u as f32);
        output.set(index, sum * inv);
    }
}

/// 二维全局平均池化（`[spatial][C]` → `[C]`）。
/// 缓冲区：0 输入，1 输出，2 参数 `[channels, groups_x, spatial]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_global_avg_pool2d() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let channels = params.get(0);
    let spatial = params.get(2);
    let ch = flat_group(params.get(1)) * 256 + local_id(0);
    if ch < channels {
        let mut sum = 0.0f32;
        let mut p = 0u32;
        while p < spatial {
            sum += input.get(p * channels + ch);
            p += 1;
        }
        let inv = if spatial > 0 {
            1.0 / (spatial as f32)
        } else {
            0.0
        };
        output.set(ch, sum * inv);
    }
}

/// 二维最近邻整数倍上采样（`[H][W][C]` → `[H*sh][W*sw][C]`）。
/// 缓冲区：0 输入，1 输出，2 参数 `[count, groups_x, W, C, ow, sh, sw]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_upsample2d() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (w, c, ow, sh, sw) = (
            params.get(2),
            params.get(3),
            params.get(4),
            params.get(5),
            params.get(6),
        );
        let pos = udiv(index, c);
        let ch = index - pos * c;
        let oy = udiv(pos, ow);
        let ox = pos - oy * ow;
        let sy = udiv(oy, sh);
        let sx = udiv(ox, sw);
        output.set(index, input.get((sy * w + sx) * c + ch));
    }
}

/// 标准对齐版 RoIAlign（`aligned = true`；主机保证 `H > 0` 且 `W > 0`）：
/// 缓冲区：0 特征图 `[H][W][C]`，1 候选框 `[R][4]`（x1, y1, x2, y2），2 输出 `[R][oh][ow][C]`，
/// 3 参数 `[count, groups_x, H, W, C, oh, ow, sampling_ratio]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_roi_align2d() {
    let (feat, rois, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (h, w, c) = (params.get(2), params.get(3), params.get(4));
        let (oh, ow, ratio) = (params.get(5), params.get(6), params.get(7));
        let per_roi = oh * ow * c;
        let r_idx = udiv(index, per_roi);
        let rem = index - r_idx * per_roi;
        let pos = udiv(rem, c);
        let ch = rem - pos * c;
        let ph = udiv(pos, ow);
        let pw = pos - ph * ow;
        let rx1 = rois.get(r_idx * 4) - 0.5;
        let ry1 = rois.get(r_idx * 4 + 1) - 0.5;
        let rx2 = rois.get(r_idx * 4 + 2) - 0.5;
        let ry2 = rois.get(r_idx * 4 + 3) - 0.5;
        let rw = max(rx2 - rx1, 0.0);
        let rh = max(ry2 - ry1, 0.0);
        let bin_h = rh / (oh as f32);
        let bin_w = rw / (ow as f32);
        let th = trunc(bin_h);
        let tw = trunc(bin_w);
        let ch_f = th + if bin_h > th { 1.0 } else { 0.0 };
        let cw_f = tw + if bin_w > tw { 1.0 } else { 0.0 };
        let gh_auto = to_i32(max(ch_f, 1.0)) as u32;
        let gw_auto = to_i32(max(cw_f, 1.0)) as u32;
        let grid_h = if ratio > 0 { ratio } else { gh_auto };
        let grid_w = if ratio > 0 { ratio } else { gw_auto };
        let inv_count = 1.0 / ((grid_h * grid_w) as f32);
        let hf = h as f32;
        let wf = w as f32;
        let h_max = (h - 1) as f32;
        let w_max = (w - 1) as f32;
        let mut acc = 0.0f32;
        let total_samples = grid_h * grid_w;
        let mut s = 0u32;
        while s < total_samples {
            let iy = udiv(s, grid_w);
            let ix = s - iy * grid_w;
            let y = ry1 + (ph as f32) * bin_h + ((iy as f32) + 0.5) * bin_h / (grid_h as f32);
            let x = rx1 + (pw as f32) * bin_w + ((ix as f32) + 0.5) * bin_w / (grid_w as f32);
            let inside = (y >= -1.0) & (y <= hf) & (x >= -1.0) & (x <= wf);
            let yc = clamp(y, 0.0, h_max);
            let xc = clamp(x, 0.0, w_max);
            let yl = to_i32(yc) as u32;
            let xl = to_i32(xc) as u32;
            let yh = smaller(yl + 1, h - 1);
            let xh = smaller(xl + 1, w - 1);
            let ly = yc - (yl as f32);
            let lx = xc - (xl as f32);
            let hy = 1.0 - ly;
            let hx = 1.0 - lx;
            let w1 = inv_count * hy * hx;
            let w2 = inv_count * hy * lx;
            let w3 = inv_count * ly * hx;
            let w4 = inv_count * ly * lx;
            let v1 = feat.get((yl * w + xl) * c + ch);
            let v2 = feat.get((yl * w + xh) * c + ch);
            let v3 = feat.get((yh * w + xl) * c + ch);
            let v4 = feat.get((yh * w + xh) * c + ch);
            let val = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
            acc = if inside { acc + val } else { acc };
            s += 1;
        }
        output.set(index, acc);
    }
}

/// 通道切片：`[rows][src_c]` → `[rows][dst_c]`（从 `src_offset` 起）。
/// 缓冲区：0 输入，1 输出，2 参数 `[count, groups_x, src_c, dst_c, src_offset]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_slice_channels() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (src_c, dst_c, off) = (params.get(2), params.get(3), params.get(4));
        let row = udiv(index, dst_c);
        let col = index - row * dst_c;
        output.set(index, input.get(row * src_c + off + col));
    }
}

/// 通道写入：`[rows][src_c]` → `[rows][dst_offset..dst_offset + src_c]`（总宽 `dst_c`）。
/// 缓冲区：0 输入，1 输出，2 参数 `[count, groups_x, src_c, dst_c, dst_offset]`。每组 256 线程。
#[unsafe(no_mangle)]
pub extern "C" fn nn_scatter_channels() {
    let (input, output, params) = (F32Buffer::<0>, F32Buffer::<1>, U32Buffer::<2>);
    let count = params.get(0);
    let index = flat_group(params.get(1)) * 256 + local_id(0);
    if index < count {
        let (src_c, dst_c, off) = (params.get(2), params.get(3), params.get(4));
        let row = udiv(index, src_c);
        let col = index - row * src_c;
        output.set(row * dst_c + off + col, input.get(index));
    }
}

/// GroupNorm 64 路并行归约共享缓冲（0..64 为部分和，64 为均值，65 为 `1/sqrt(var+eps)`）。
/// 合并为单个共享数组并用固定展开相加，规避 LLVM 23 SPIR-V 后端 `SPIRVLegalizePointerCast` 崩溃。
type GnShared = SharedF32<0, 66>;

#[inline(always)]
fn gn_add8(acc: f32, base: u32) -> f32 {
    let s = GnShared {};
    let mut t = acc;
    t += s.get(base);
    t += s.get(base + 1);
    t += s.get(base + 2);
    t += s.get(base + 3);
    t += s.get(base + 4);
    t += s.get(base + 5);
    t += s.get(base + 6);
    t += s.get(base + 7);
    t
}

#[inline(always)]
fn gn_sum64() -> f32 {
    let mut t = 0.0f32;
    t = gn_add8(t, 0);
    t = gn_add8(t, 8);
    t = gn_add8(t, 16);
    t = gn_add8(t, 24);
    t = gn_add8(t, 32);
    t = gn_add8(t, 40);
    t = gn_add8(t, 48);
    gn_add8(t, 56)
}

/// 二维/通用 GroupNorm（`[spatial][channels]`）：每组 64 个线程负责 1 个通道组。
/// 缓冲区：0 输入，1 权重 `[channels]`，2 偏置 `[channels]`，3 输出，
/// 4 参数 `[spatial, channels, group_c, eps_bits, flags]`（flags 位 0=有权重，位 1=有偏置）。
#[unsafe(no_mangle)]
pub extern "C" fn nn_group_norm() {
    let (input, weight, bias, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let shared = GnShared {};
    let (spatial, channels, group_c) = (params.get(0), params.get(1), params.get(2));
    let eps = from_bits(params.get(3));
    let flags = params.get(4);
    let group = group_id(0);
    let local = local_id(0);
    let c_start = group * group_c;
    let total = spatial * group_c;
    let count = total as f32;
    let mut part = 0.0f32;
    let mut idx = local;
    while idx < total {
        let s = udiv(idx, group_c);
        let gc = idx - s * group_c;
        part += input.get(s * channels + c_start + gc);
        idx += 64;
    }
    shared.set(local, part);
    barrier();
    if local == 0 {
        shared.set(64, gn_sum64() / count);
    }
    barrier();
    let mean = shared.get(64);
    let mut vpart = 0.0f32;
    let mut idx = local;
    while idx < total {
        let s = udiv(idx, group_c);
        let gc = idx - s * group_c;
        let diff = input.get(s * channels + c_start + gc) - mean;
        vpart += diff * diff;
        idx += 64;
    }
    shared.set(local, vpart);
    barrier();
    if local == 0 {
        shared.set(65, 1.0 / sqrt(gn_sum64() / count + eps));
    }
    barrier();
    let inv_std = shared.get(65);
    let has_w = (flags & 1) != 0;
    let has_b = (flags & 2) != 0;
    let mut idx = local;
    while idx < total {
        let s = udiv(idx, group_c);
        let gc = idx - s * group_c;
        let ch = c_start + gc;
        let pos = s * channels + ch;
        let norm = (input.get(pos) - mean) * inv_std;
        let wv = weight.get(if has_w { ch } else { 0 });
        let bv = bias.get(if has_b { ch } else { 0 });
        let scaled = if has_w { norm * wv } else { norm };
        let out_v = if has_b { scaled + bv } else { scaled };
        output.set(pos, out_v);
        idx += 64;
    }
}

/// Gated DeltaNet 递推内核的共享内存：`0..dk` 存归一化后的 `q`，`256..256+dk` 存归一化后的 `k`（支持 `dk ≤ 256`）。
type DnShared = SharedF32<0, 512>;

/// Gated DeltaNet 逐头递推更新（`num_v_heads` 个工作组，每组 64 线程，直接原地更新 `state` 并写出
/// `[seq_len][num_v_heads][dv]`，与 CPU `delta_step_update` 运算顺序 0-ULP 逐位一致）。
///
/// 绑定：0 `state`（`[num_v_heads * dk * dv]`，读写），1 `qkv`（`[seq_len * conv_dim]`），
/// 2 `gates`（`[seq_len * num_v_heads * 2]`，每步 `[beta, decay]`），
/// 3 `output`（`[seq_len * num_v_heads * dv]`），
/// 4 `params`（`[seq_len, num_k_heads, num_v_heads, dk, dv, tiled, q_scale_bits, eps_bits]`）。
#[unsafe(no_mangle)]
pub extern "C" fn nn_deltanet_step() {
    let (state, qkv, gates, output, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let shared = DnShared {};
    let seq_len = params.get(0);
    let num_k_heads = params.get(1);
    let num_v_heads = params.get(2);
    let dk = params.get(3);
    let dv = params.get(4);
    let tiled = params.get(5);
    let q_scale = from_bits(params.get(6));
    let eps = from_bits(params.get(7));

    let v_head = group_id(0);
    let local = local_id(0);
    let group = udiv(num_v_heads, num_k_heads);
    let k_head = if tiled != 0 {
        urem(v_head, num_k_heads)
    } else {
        udiv(v_head, group)
    };
    let key_dim = num_k_heads * dk;
    let value_dim = num_v_heads * dv;
    let conv_dim = key_dim * 2 + value_dim;
    let s_base = v_head * dk * dv;

    let mut t = 0u32;
    while t < seq_len {
        let row_base = t * conv_dim;
        if local == 0 {
            let mut q_sq = 0.0f32;
            let mut k_sq = 0.0f32;
            let mut i = 0u32;
            while i < dk {
                let qv = qkv.get(row_base + k_head * dk + i);
                let kv = qkv.get(row_base + key_dim + k_head * dk + i);
                q_sq += qv * qv;
                k_sq += kv * kv;
                i += 1;
            }
            let q_inv = (1.0 / sqrt(q_sq + eps)) * q_scale;
            let k_inv = 1.0 / sqrt(k_sq + eps);
            let mut i = 0u32;
            while i < dk {
                let qv = qkv.get(row_base + k_head * dk + i);
                let kv = qkv.get(row_base + key_dim + k_head * dk + i);
                shared.set(i, qv * q_inv);
                shared.set(256 + i, kv * k_inv);
                i += 1;
            }
        }
        barrier();

        let g_idx = (t * num_v_heads + v_head) * 2;
        let beta = gates.get(g_idx);
        let decay = gates.get(g_idx + 1);
        let v_base = row_base + key_dim * 2 + v_head * dv;
        let o_base = (t * num_v_heads + v_head) * dv;

        let mut j = local;
        while j < dv {
            let mut acc = 0.0f32;
            let mut i = 0u32;
            while i < dk {
                let sv = state.get(s_base + i * dv + j);
                let ki = shared.get(256 + i);
                acc += (sv * decay) * ki;
                i += 1;
            }
            let delta = (qkv.get(v_base + j) - acc) * beta;
            let mut out_v = 0.0f32;
            let mut i = 0u32;
            while i < dk {
                let pos = s_base + i * dv + j;
                let sv = state.get(pos);
                let ki = shared.get(256 + i);
                let qi = shared.get(i);
                let updated = (sv * decay) + ki * delta;
                state.set(pos, updated);
                out_v += updated * qi;
                i += 1;
            }
            output.set(o_base + j, out_v);
            j += 64;
        }
        barrier();
        t += 1;
    }
}
