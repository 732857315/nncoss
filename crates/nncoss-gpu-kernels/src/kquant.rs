//! 原生 GGUF K-Quant（`Q4_K` / `Q5_K` / `Q6_K`）与 `Q8_K` 激活量化的 GPU 内核。
//!
//! 运算顺序与 `nncoss_core::gguf::{quantize_block_q8k_scalar, dot_row_q8k_scalar}` 严格一致
//! （整型 `i32` 精确累加，再乘以块缩放系数 `d` / `dmin` 与 `xb.d`），在支持逐位一致浮点舍入的
//! 设备上与 CPU 标量及 AVX2 路径 0-ULP 逐位相同，直接消费原始压缩超块字节，免除有损重定量化
//! 为 Q8(32) 带来的显存翻倍与精度损失。

use crate::gpu::{F32Buffer, U32Buffer, group_id, local_id, round_even, to_i32, unpack_half};
use crate::llm::not_finite;
use crate::math::{abs, max, min};

const Q8K_MIN_PEAK: f32 = 1.0e-30;

/// 将 `f32` 输入 `[tokens][n_blocks * 256]` 量化为 `Q8_K` 超块：
/// - `qs`：`[tokens][n_blocks][64]` `u32`（每 `u32` 打包 4 个 `i8`，小端）
/// - `bsums`：`[tokens][n_blocks][8]` `u32`（每 `u32` 打包 2 个 16 元素 `i16` 和，小端；两者相加即 `bsums32`）
/// - `d`：`[tokens][n_blocks]` `f32`
///
/// 缓冲区：0 `x`，1 `qs`，2 `bsums`，3 `d`，4 参数 `[n_blocks]`。每组 64 线程，网格 `[ceil(n_blocks/64), tokens, 1]`。
#[unsafe(no_mangle)]
pub extern "C" fn quantize_rows_q8k() {
    let (x, qs_out, bsums_out, d_out, params) = (
        F32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
        U32Buffer::<4>,
    );
    let n_blocks = params.get(0);
    let blk = group_id(0) * 64 + local_id(0);
    let token = group_id(1);
    if blk < n_blocks {
        let global_blk = token * n_blocks + blk;
        let x_base = global_blk * 256;
        let mut peak = 0.0f32;
        let mut invalid = false;
        let mut i = 0u32;
        while i < 256 {
            let v = x.get(x_base + i);
            let bad = not_finite(v);
            invalid |= bad;
            let a = abs(v);
            peak = if bad { peak } else { max(peak, a) };
            i += 1;
        }
        let qs_base = global_blk * 64;
        let bs_base = global_blk * 8;
        let valid = (!invalid) & (peak >= Q8K_MIN_PEAK);
        let inv = if valid { 127.0 / peak } else { 0.0 };
        let d_val = if invalid {
            f32::NAN
        } else if peak < Q8K_MIN_PEAK {
            0.0
        } else {
            peak / 127.0
        };
        d_out.set(global_blk, d_val);
        let mut pair = 0u32;
        while pair < 8 {
            let mut sum_lo = 0i32;
            let mut sum_hi = 0i32;
            let mut w_idx = 0u32;
            while w_idx < 8 {
                let word_off = pair * 8 + w_idx;
                let elem_base = x_base + word_off * 4;
                let mut packed = 0u32;
                let mut k = 0u32;
                while k < 4 {
                    let raw = if valid { x.get(elem_base + k) } else { 0.0 };
                    let c = if valid {
                        to_i32(min(max(round_even(raw * inv), -128.0), 127.0))
                    } else {
                        0
                    };
                    sum_lo += if w_idx < 4 { c } else { 0 };
                    sum_hi += if w_idx >= 4 { c } else { 0 };
                    packed |= ((c as u32) & 0xff) << (k * 8);
                    k += 1;
                }
                qs_out.set(qs_base + word_off, packed);
                w_idx += 1;
            }
            let packed_bs = ((sum_lo as u32) & 0xffff) | (((sum_hi as u32) & 0xffff) << 16);
            bsums_out.set(bs_base + pair, packed_bs);
            pair += 1;
        }
    }
}

#[inline(always)]
fn sbyte(word: u32, idx: u32) -> i32 {
    ((word << (24 - idx * 8)) as i32) >> 24
}

#[inline(always)]
fn ubyte(word: u32, idx: u32) -> i32 {
    ((word >> (idx * 8)) & 0xff) as i32
}

#[inline(always)]
fn load_u8(buf: U32Buffer<0>, byte_off: u32) -> u32 {
    (buf.get(byte_off >> 2) >> ((byte_off & 3) * 8)) & 0xff
}

#[inline(always)]
fn load_s8(buf: U32Buffer<1>, byte_off: u32) -> i32 {
    let w = buf.get(byte_off >> 2);
    ((w << (24 - (byte_off & 3) * 8)) as i32) >> 24
}

#[inline(always)]
fn k4_min_sum(m_lo: u32, m_hi: u32, bsums: U32Buffer<2>, bs_base: u32) -> i32 {
    let mut min_sum = 0i32;
    let mut j = 0u32;
    while j < 8 {
        let mv = if j < 4 {
            ubyte(m_lo, j)
        } else {
            ubyte(m_hi, j - 4)
        };
        let bw = bsums.get(bs_base + j);
        let b0 = ((bw << 16) as i32) >> 16;
        let b1 = (bw as i32) >> 16;
        min_sum += mv * (b0 + b1);
        j += 1;
    }
    min_sum
}

/// 原生 `Q4_K` 矩阵乘（每超块 144 字节 = 36 `u32`）。
/// 缓冲区：0 `weights`，1 `qs`，2 `bsums`，3 `d`，4 `output`，5 `bias`，
/// 6 参数 `[rows, n_blocks, has_bias, stride]`。每组 64 线程，网格 `[ceil(rows/64), tokens, 1]`。
#[unsafe(no_mangle)]
pub extern "C" fn nn_matvec_q4k() {
    let (weights, qs, bsums, d_act, output, bias, params) = (
        U32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
        F32Buffer::<4>,
        F32Buffer::<5>,
        U32Buffer::<6>,
    );
    let rows = params.get(0);
    let n_blocks = params.get(1);
    let has_bias = params.get(2) != 0;
    let stride = params.get(3);
    let row = group_id(0) * 64 + local_id(0);
    let token = group_id(1);
    if row < rows {
        let mut total = 0.0f32;
        let mut b = 0u32;
        while b < n_blocks {
            let wb = (row * n_blocks + b) * 36;
            let dw = weights.get(wb);
            let d = unpack_half::<0>(dw);
            let dmin = unpack_half::<1>(dw);
            let a0 = weights.get(wb + 1);
            let a1 = weights.get(wb + 2);
            let a2 = weights.get(wb + 3);
            let sc_lo = a0 & 0x3f3f_3f3f;
            let sc_hi = (a2 & 0x0f0f_0f0f) | ((a0 >> 2) & 0x3030_3030);
            let m_lo = a1 & 0x3f3f_3f3f;
            let m_hi = ((a2 >> 4) & 0x0f0f_0f0f) | ((a1 >> 2) & 0x3030_3030);
            let gblk = token * n_blocks + b;
            let xb_qs = gblk * 64;
            let mut q_dot = 0i32;
            let mut g = 0u32;
            while g < 4 {
                let mut s0 = 0i32;
                let mut s1 = 0i32;
                let mut k = 0u32;
                while k < 8 {
                    let qw = weights.get(wb + 4 + g * 8 + k);
                    let x0 = qs.get(xb_qs + g * 16 + k);
                    let x1 = qs.get(xb_qs + g * 16 + 8 + k);
                    let mut j = 0u32;
                    while j < 4 {
                        let byte = (qw >> (j * 8)) & 0xff;
                        s0 += (byte & 0x0f) as i32 * sbyte(x0, j);
                        s1 += (byte >> 4) as i32 * sbyte(x1, j);
                        j += 1;
                    }
                    k += 1;
                }
                let sc0 = if g < 2 {
                    ubyte(sc_lo, g * 2)
                } else {
                    ubyte(sc_hi, g * 2 - 4)
                };
                let sc1 = if g < 2 {
                    ubyte(sc_lo, g * 2 + 1)
                } else {
                    ubyte(sc_hi, g * 2 - 3)
                };
                q_dot += sc0 * s0 + sc1 * s1;
                g += 1;
            }
            let min_sum = k4_min_sum(m_lo, m_hi, bsums, gblk * 8);
            let xd = d_act.get(gblk);
            total += xd * (d * (q_dot as f32) - dmin * (min_sum as f32));
            b += 1;
        }
        let bv = if has_bias {
            bias.get(if has_bias { row } else { 0 })
        } else {
            0.0
        };
        output.set(token * stride + row, total + bv);
    }
}

/// 原生 `Q5_K` 矩阵乘（每超块 176 字节 = 44 `u32`）。
#[unsafe(no_mangle)]
pub extern "C" fn nn_matvec_q5k() {
    let (weights, qs, bsums, d_act, output, bias, params) = (
        U32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
        F32Buffer::<4>,
        F32Buffer::<5>,
        U32Buffer::<6>,
    );
    let rows = params.get(0);
    let n_blocks = params.get(1);
    let has_bias = params.get(2) != 0;
    let stride = params.get(3);
    let row = group_id(0) * 64 + local_id(0);
    let token = group_id(1);
    if row < rows {
        let mut total = 0.0f32;
        let mut b = 0u32;
        while b < n_blocks {
            let wb = (row * n_blocks + b) * 44;
            let dw = weights.get(wb);
            let d = unpack_half::<0>(dw);
            let dmin = unpack_half::<1>(dw);
            let a0 = weights.get(wb + 1);
            let a1 = weights.get(wb + 2);
            let a2 = weights.get(wb + 3);
            let sc_lo = a0 & 0x3f3f_3f3f;
            let sc_hi = (a2 & 0x0f0f_0f0f) | ((a0 >> 2) & 0x3030_3030);
            let m_lo = a1 & 0x3f3f_3f3f;
            let m_hi = ((a2 >> 4) & 0x0f0f_0f0f) | ((a1 >> 2) & 0x3030_3030);
            let gblk = token * n_blocks + b;
            let xb_qs = gblk * 64;
            let mut q_dot = 0i32;
            let mut g = 0u32;
            while g < 4 {
                let sh0 = g * 2;
                let sh1 = g * 2 + 1;
                let mut s0 = 0i32;
                let mut s1 = 0i32;
                let mut k = 0u32;
                while k < 8 {
                    let hw = weights.get(wb + 4 + k);
                    let qw = weights.get(wb + 12 + g * 8 + k);
                    let x0 = qs.get(xb_qs + g * 16 + k);
                    let x1 = qs.get(xb_qs + g * 16 + 8 + k);
                    let mut j = 0u32;
                    while j < 4 {
                        let byte = (qw >> (j * 8)) & 0xff;
                        let hb = (hw >> (j * 8)) & 0xff;
                        let q0 = ((byte & 0x0f) | (((hb >> sh0) & 1) << 4)) as i32;
                        let q1 = ((byte >> 4) | (((hb >> sh1) & 1) << 4)) as i32;
                        s0 += q0 * sbyte(x0, j);
                        s1 += q1 * sbyte(x1, j);
                        j += 1;
                    }
                    k += 1;
                }
                let sc0 = if g < 2 {
                    ubyte(sc_lo, g * 2)
                } else {
                    ubyte(sc_hi, g * 2 - 4)
                };
                let sc1 = if g < 2 {
                    ubyte(sc_lo, g * 2 + 1)
                } else {
                    ubyte(sc_hi, g * 2 - 3)
                };
                q_dot += sc0 * s0 + sc1 * s1;
                g += 1;
            }
            let min_sum = k4_min_sum(m_lo, m_hi, bsums, gblk * 8);
            let xd = d_act.get(gblk);
            total += xd * (d * (q_dot as f32) - dmin * (min_sum as f32));
            b += 1;
        }
        let bv = if has_bias {
            bias.get(if has_bias { row } else { 0 })
        } else {
            0.0
        };
        output.set(token * stride + row, total + bv);
    }
}

/// 原生 `Q6_K` 矩阵乘（每超块 210 字节；主机端将总字节数补齐至 4 的倍数）。
#[unsafe(no_mangle)]
pub extern "C" fn nn_matvec_q6k() {
    let (weights, qs, bsums, d_act, output, bias, params) = (
        U32Buffer::<0>,
        U32Buffer::<1>,
        U32Buffer::<2>,
        F32Buffer::<3>,
        F32Buffer::<4>,
        F32Buffer::<5>,
        U32Buffer::<6>,
    );
    let rows = params.get(0);
    let n_blocks = params.get(1);
    let has_bias = params.get(2) != 0;
    let stride = params.get(3);
    let row = group_id(0) * 64 + local_id(0);
    let token = group_id(1);
    if row < rows {
        let mut total = 0.0f32;
        let mut b = 0u32;
        while b < n_blocks {
            let blk_byte = (row * n_blocks + b) * 210;
            let d_byte = blk_byte + 208;
            let dw = weights.get(d_byte >> 2);
            let d = if (d_byte & 2) == 0 {
                unpack_half::<0>(dw)
            } else {
                unpack_half::<1>(dw)
            };
            let gblk = token * n_blocks + b;
            let xb_byte = gblk * 256;
            let mut acc = 0i32;
            let mut half = 0u32;
            while half < 2 {
                let ql_base = blk_byte + half * 64;
                let qh_base = blk_byte + 128 + half * 32;
                let sc_base = blk_byte + 192 + half * 8;
                let base = xb_byte + half * 128;
                let mut is = 0u32;
                while is < 2 {
                    let mut s1 = 0i32;
                    let mut s2 = 0i32;
                    let mut s3 = 0i32;
                    let mut s4 = 0i32;
                    let mut l = is * 16;
                    let end = l + 16;
                    while l < end {
                        let ql0 = load_u8(weights, ql_base + l);
                        let ql1 = load_u8(weights, ql_base + l + 32);
                        let qh = load_u8(weights, qh_base + l);
                        let q1 = ((ql0 & 0x0f) | ((qh & 3) << 4)) as i32;
                        let q2 = ((ql1 & 0x0f) | (((qh >> 2) & 3) << 4)) as i32;
                        let q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) as i32;
                        let q4 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) as i32;
                        s1 += q1 * load_s8(qs, base + l);
                        s2 += q2 * load_s8(qs, base + l + 32);
                        s3 += q3 * load_s8(qs, base + l + 64);
                        s4 += q4 * load_s8(qs, base + l + 96);
                        l += 1;
                    }
                    let sc0 = ((load_u8(weights, sc_base + is) << 24) as i32) >> 24;
                    let sc2 = ((load_u8(weights, sc_base + is + 2) << 24) as i32) >> 24;
                    let sc4 = ((load_u8(weights, sc_base + is + 4) << 24) as i32) >> 24;
                    let sc6 = ((load_u8(weights, sc_base + is + 6) << 24) as i32) >> 24;
                    acc += sc0 * s1 + sc2 * s2 + sc4 * s3 + sc6 * s4;
                    is += 1;
                }
                half += 1;
            }
            let mut z_sum = 0i32;
            let bs_base = gblk * 8;
            let mut k = 0u32;
            while k < 16 {
                let sc = ((load_u8(weights, blk_byte + 192 + k) << 24) as i32) >> 24;
                let bw = bsums.get(bs_base + (k >> 1));
                let bs = if (k & 1) == 0 {
                    ((bw << 16) as i32) >> 16
                } else {
                    (bw as i32) >> 16
                };
                z_sum += sc * bs;
                k += 1;
            }
            let dot = acc - (z_sum << 5);
            total += d_act.get(gblk) * (d * (dot as f32));
            b += 1;
        }
        let bv = if has_bias {
            bias.get(if has_bias { row } else { 0 })
        } else {
            0.0
        };
        output.set(token * stride + row, total + bv);
    }
}
