//! 统一的 F32 / BF16 线性层矩阵乘与向量归约内核（AVX2、WASM SIMD128 与标量逐位一致）。
//!
//! 归约顺序固定为 `((0+4)+(2+6))+((1+5)+(3+7))`，保证 x86_64 AVX2、WASM SIMD128 与
//! 标量路径在任意浮点输入上逐位相同。

use std::ops::Range;

use crate::math::{Bf16, Scalar};

const LANES: usize = 8;

/// F32 权重行切片矩阵乘：`output[t * stride + (row - rows.start)] = dot(inputs[t], weights[row]) + bias`。
///
/// # Safety
/// 调用者须保证 `output` 可安全写入 `tokens * stride` 范围内由 `rows` 映射到的不重叠槽位。
pub unsafe fn linear_rows(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { linear_rows_avx2(weights, columns, inputs, rows, bias, output, stride) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { linear_rows_wasm(weights, columns, inputs, rows, bias, output, stride) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        linear_rows_with(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            dot,
            |_| {},
        )
    };
}

/// BF16 权重行切片矩阵乘：精确扩展为 f32，与先展开再调用 [`linear_rows`] 逐位相同，带宽减半。
///
/// # Safety
/// 同 [`linear_rows`]。
pub unsafe fn linear_rows_bf16(
    weights: &[Bf16],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { linear_rows_bf16_avx2(weights, columns, inputs, rows, bias, output, stride) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { linear_rows_bf16_wasm(weights, columns, inputs, rows, bias, output, stride) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        linear_rows_with(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            dot::<Bf16>,
            |_| {},
        )
    };
}

/// 便捷的单向量 / 多行线性变换（用于测试与轻量调用）。
pub fn linear(
    weights: &[f32],
    rows: usize,
    columns: usize,
    input: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    debug_assert_eq!(weights.len(), rows * columns);
    let tokens = input.len().checked_div(columns).unwrap_or(0);
    let mut output = vec![0.0; tokens * rows];
    unsafe {
        linear_rows(
            weights,
            columns,
            input,
            0..rows,
            bias,
            output.as_mut_ptr(),
            rows,
        )
    };
    output
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_rows_with<W>(
    weights: &[W],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
    dot_fn: impl Fn(&[f32], &[W]) -> f32,
    prefetch: impl Fn(&[W]),
) {
    for (offset, row) in rows.clone().enumerate() {
        if row + 1 < rows.end {
            prefetch(&weights[(row + 1) * columns..(row + 2) * columns]);
        }
        let weights = &weights[row * columns..(row + 1) * columns];
        for (token, input) in inputs.chunks_exact(columns).enumerate() {
            let product = dot_fn(input, weights);
            let value = match bias {
                Some(bias) => product + bias[row],
                None => product,
            };
            unsafe { output.add(token * stride + offset).write(value) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_tile_avx2<W: Scalar, const TOKENS: usize>(
    weights: &[W],
    columns: usize,
    inputs: &[f32],
    first: usize,
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
    load_pair: &impl Fn(*const W) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
    prefetch_step: usize,
) {
    use std::arch::x86_64::*;

    let blocks = columns / (LANES * 2);
    let tail = blocks * LANES * 2;
    let in_ptrs: [*const f32; TOKENS] =
        std::array::from_fn(|t| inputs[(first + t) * columns..].as_ptr());
    for (offset, row) in rows.clone().enumerate() {
        if row + 1 < rows.end {
            let base = weights[(row + 1) * columns..].as_ptr();
            for col in (0..columns).step_by(prefetch_step) {
                _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add(col).cast());
            }
        }
        let row_w = &weights[row * columns..(row + 1) * columns];
        let mut low = [_mm256_setzero_ps(); TOKENS];
        let mut high = [_mm256_setzero_ps(); TOKENS];
        for block in 0..blocks {
            unsafe {
                let col = block * LANES * 2;
                let (w_lo, w_hi) = load_pair(row_w.as_ptr().add(col));
                for t in 0..TOKENS {
                    low[t] = _mm256_add_ps(
                        low[t],
                        _mm256_mul_ps(_mm256_loadu_ps(in_ptrs[t].add(col)), w_lo),
                    );
                    high[t] = _mm256_add_ps(
                        high[t],
                        _mm256_mul_ps(_mm256_loadu_ps(in_ptrs[t].add(col + LANES)), w_hi),
                    );
                }
            }
        }
        for t in 0..TOKENS {
            let mut total = unsafe { horizontal_sum(_mm256_add_ps(low[t], high[t])) };
            let token_in = &inputs[(first + t) * columns..(first + t + 1) * columns];
            for index in tail..columns {
                total += token_in[index] * row_w[index].to_f32();
            }
            let value = match bias {
                Some(bias) => total + bias[row],
                None => total,
            };
            unsafe { output.add((first + t) * stride + offset).write(value) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_rows_tiled_avx2<W: Scalar>(
    weights: &[W],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
    load_pair: impl Fn(*const W) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
    prefetch_step: usize,
) {
    use std::arch::x86_64::*;

    let tokens = inputs.len().checked_div(columns).unwrap_or(0);
    let blocks = columns / (LANES * 2);
    let tail = blocks * LANES * 2;

    if tokens == 1 {
        let input = inputs.as_ptr();
        let count = rows.len();
        let mut offset = 0;
        while offset + 4 <= count {
            let base = rows.start + offset;
            if base + 4 < rows.end {
                let end = (base + 8).min(rows.end);
                for r in base + 4..end {
                    let row_ptr = weights[r * columns..].as_ptr();
                    for col in (0..columns).step_by(prefetch_step) {
                        _mm_prefetch::<_MM_HINT_T0>(row_ptr.wrapping_add(col).cast());
                    }
                }
            }
            let ptrs: [*const W; 4] =
                std::array::from_fn(|r| weights[(base + r) * columns..].as_ptr());
            let mut low = [_mm256_setzero_ps(); 4];
            let mut high = [_mm256_setzero_ps(); 4];
            for block in 0..blocks {
                unsafe {
                    let col = block * LANES * 2;
                    let in_lo = _mm256_loadu_ps(input.add(col));
                    let in_hi = _mm256_loadu_ps(input.add(col + LANES));
                    for r in 0..4 {
                        let (w_lo, w_hi) = load_pair(ptrs[r].add(col));
                        low[r] = _mm256_add_ps(low[r], _mm256_mul_ps(in_lo, w_lo));
                        high[r] = _mm256_add_ps(high[r], _mm256_mul_ps(in_hi, w_hi));
                    }
                }
            }
            for r in 0..4 {
                let row = base + r;
                let mut total = unsafe { horizontal_sum(_mm256_add_ps(low[r], high[r])) };
                let row_w = &weights[row * columns..(row + 1) * columns];
                for index in tail..columns {
                    total += inputs[index] * row_w[index].to_f32();
                }
                let value = match bias {
                    Some(bias) => total + bias[row],
                    None => total,
                };
                unsafe { output.add(offset + r).write(value) };
            }
            offset += 4;
        }
        if offset < count {
            unsafe {
                linear_tile_avx2::<W, 1>(
                    weights,
                    columns,
                    inputs,
                    0,
                    rows.start + offset..rows.end,
                    bias,
                    output.add(offset),
                    stride,
                    &load_pair,
                    prefetch_step,
                );
            }
        }
        return;
    }

    let mut first = 0;
    while first < tokens {
        let width = (tokens - first).min(4);
        unsafe {
            match width {
                1 => linear_tile_avx2::<W, 1>(
                    weights,
                    columns,
                    inputs,
                    first,
                    rows.clone(),
                    bias,
                    output,
                    stride,
                    &load_pair,
                    prefetch_step,
                ),
                2 => linear_tile_avx2::<W, 2>(
                    weights,
                    columns,
                    inputs,
                    first,
                    rows.clone(),
                    bias,
                    output,
                    stride,
                    &load_pair,
                    prefetch_step,
                ),
                3 => linear_tile_avx2::<W, 3>(
                    weights,
                    columns,
                    inputs,
                    first,
                    rows.clone(),
                    bias,
                    output,
                    stride,
                    &load_pair,
                    prefetch_step,
                ),
                _ => linear_tile_avx2::<W, 4>(
                    weights,
                    columns,
                    inputs,
                    first,
                    rows.clone(),
                    bias,
                    output,
                    stride,
                    &load_pair,
                    prefetch_step,
                ),
            }
        }
        first += width;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_rows_avx2(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::_mm256_loadu_ps;

    unsafe {
        linear_rows_tiled_avx2(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            |ptr| (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(LANES))),
            16,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linear_rows_bf16_avx2(
    weights: &[Bf16],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    use std::arch::x86_64::*;

    unsafe {
        linear_rows_tiled_avx2(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            |ptr| {
                let bits = _mm256_loadu_si256(ptr.cast());
                let lo = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    _mm256_castsi256_si128(bits),
                )));
                let hi = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    _mm256_extracti128_si256::<1>(bits),
                )));
                (lo, hi)
            },
            32,
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn sum_lanes_wasm(lo: std::arch::wasm32::v128, hi: std::arch::wasm32::v128) -> f32 {
    use std::arch::wasm32::*;
    let s4 = f32x4_add(lo, hi);
    let s2 = f32x4_add(s4, i32x4_shuffle::<2, 3, 2, 3>(s4, s4));
    f32x4_extract_lane::<0>(s2) + f32x4_extract_lane::<1>(s2)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn linear_rows_tiled_wasm<W: Scalar>(
    weights: &[W],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
    load_quad: impl Fn(*const W) -> [std::arch::wasm32::v128; 4],
) {
    use std::arch::wasm32::*;

    let tokens = inputs.len().checked_div(columns).unwrap_or(0);
    let blocks = columns / (LANES * 2);
    let tail = blocks * LANES * 2;
    let zero = f32x4_splat(0.0);

    if tokens == 1 {
        let input = inputs.as_ptr();
        let count = rows.len();
        let mut offset = 0;
        while offset + 2 <= count {
            let base = rows.start + offset;
            let p0 = weights[base * columns..].as_ptr();
            let p1 = weights[(base + 1) * columns..].as_ptr();
            let mut a0 = [zero; 4];
            let mut a1 = [zero; 4];
            for block in 0..blocks {
                unsafe {
                    let col = block * LANES * 2;
                    let iv: [v128; 4] =
                        std::array::from_fn(|k| v128_load(input.add(col + k * 4).cast()));
                    let w0 = load_quad(p0.add(col));
                    let w1 = load_quad(p1.add(col));
                    for k in 0..4 {
                        a0[k] = f32x4_add(a0[k], f32x4_mul(iv[k], w0[k]));
                        a1[k] = f32x4_add(a1[k], f32x4_mul(iv[k], w1[k]));
                    }
                }
            }
            for (r, acc) in [a0, a1].into_iter().enumerate() {
                let row = base + r;
                let mut total =
                    sum_lanes_wasm(f32x4_add(acc[0], acc[2]), f32x4_add(acc[1], acc[3]));
                let row_w = &weights[row * columns..(row + 1) * columns];
                for index in tail..columns {
                    total += inputs[index] * row_w[index].to_f32();
                }
                let value = match bias {
                    Some(bias) => total + bias[row],
                    None => total,
                };
                unsafe { output.add(offset + r).write(value) };
            }
            offset += 2;
        }
        while offset < count {
            let row = rows.start + offset;
            let row_w = &weights[row * columns..(row + 1) * columns];
            let mut acc = [zero; 4];
            for block in 0..blocks {
                unsafe {
                    let col = block * LANES * 2;
                    let w = load_quad(row_w.as_ptr().add(col));
                    for k in 0..4 {
                        let iv = v128_load(input.add(col + k * 4).cast());
                        acc[k] = f32x4_add(acc[k], f32x4_mul(iv, w[k]));
                    }
                }
            }
            let mut total = sum_lanes_wasm(f32x4_add(acc[0], acc[2]), f32x4_add(acc[1], acc[3]));
            for index in tail..columns {
                total += inputs[index] * row_w[index].to_f32();
            }
            let value = match bias {
                Some(bias) => total + bias[row],
                None => total,
            };
            unsafe { output.add(offset).write(value) };
            offset += 1;
        }
        return;
    }

    let mut first = 0;
    while first < tokens {
        let width = (tokens - first).min(2);
        let in_ptrs: [*const f32; 2] = std::array::from_fn(|t| {
            let token = first + t.min(width - 1);
            inputs[token * columns..].as_ptr()
        });
        for (offset, row) in rows.clone().enumerate() {
            let row_w = &weights[row * columns..(row + 1) * columns];
            let mut acc = [[zero; 4]; 2];
            for block in 0..blocks {
                unsafe {
                    let col = block * LANES * 2;
                    let w = load_quad(row_w.as_ptr().add(col));
                    for t in 0..width {
                        for k in 0..4 {
                            let iv = v128_load(in_ptrs[t].add(col + k * 4).cast());
                            acc[t][k] = f32x4_add(acc[t][k], f32x4_mul(iv, w[k]));
                        }
                    }
                }
            }
            for (t, acc) in acc.iter().enumerate().take(width) {
                let mut total =
                    sum_lanes_wasm(f32x4_add(acc[0], acc[2]), f32x4_add(acc[1], acc[3]));
                let token_in = &inputs[(first + t) * columns..(first + t + 1) * columns];
                for index in tail..columns {
                    total += token_in[index] * row_w[index].to_f32();
                }
                let value = match bias {
                    Some(bias) => total + bias[row],
                    None => total,
                };
                unsafe { output.add((first + t) * stride + offset).write(value) };
            }
        }
        first += width;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn linear_rows_wasm(
    weights: &[f32],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    use std::arch::wasm32::v128_load;

    unsafe {
        linear_rows_tiled_wasm(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            |ptr| std::array::from_fn(|k| v128_load(ptr.add(k * 4).cast())),
        );
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn linear_rows_bf16_wasm(
    weights: &[Bf16],
    columns: usize,
    inputs: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: *mut f32,
    stride: usize,
) {
    use std::arch::wasm32::*;

    unsafe {
        linear_rows_tiled_wasm(
            weights,
            columns,
            inputs,
            rows,
            bias,
            output,
            stride,
            |ptr| {
                let b0 = v128_load(ptr.cast());
                let b1 = v128_load(ptr.add(8).cast());
                [
                    u32x4_shl(u32x4_extend_low_u16x8(b0), 16),
                    u32x4_shl(u32x4_extend_high_u16x8(b0), 16),
                    u32x4_shl(u32x4_extend_low_u16x8(b1), 16),
                    u32x4_shl(u32x4_extend_high_u16x8(b1), 16),
                ]
            },
        );
    }
}

#[inline(always)]
pub fn sum_lanes(lanes: [f32; LANES]) -> f32 {
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// 按 `((0+4)+(2+6))+((1+5)+(3+7))` 顺序横向归约 8 个 f32 lane（与标量 `sum_lanes` 逐位一致）。
///
/// # Safety
/// 调用者须在支持 AVX2 的 `x86_64` CPU 上调用。
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn horizontal_sum(value: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let folded = _mm256_add_ps(value, _mm256_permute2f128_ps::<1>(value, value));
        let low = _mm256_castps256_ps128(folded);
        let pairs = _mm_add_ps(low, _mm_movehl_ps(low, low));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
    }
}

#[inline(always)]
pub fn sum(values: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let mut lo = f32x4_splat(0.0);
        let mut hi = f32x4_splat(0.0);
        let blocks = values.len() / LANES;
        for block in 0..blocks {
            unsafe {
                let ptr = values.as_ptr().add(block * LANES);
                lo = f32x4_add(lo, v128_load(ptr.cast()));
                hi = f32x4_add(hi, v128_load(ptr.add(4).cast()));
            }
        }
        let mut total = sum_lanes_wasm(lo, hi);
        for value in &values[blocks * LANES..] {
            total += value;
        }
        return total;
    }
    #[allow(unreachable_code)]
    {
        let mut lanes = [0.0_f32; LANES];
        let chunks = values.chunks_exact(LANES);
        let rest = chunks.remainder();
        for chunk in chunks {
            for (lane, value) in lanes.iter_mut().zip(chunk) {
                *lane += value;
            }
        }
        let mut total = sum_lanes(lanes);
        for value in rest {
            total += value;
        }
        total
    }
}

#[inline(always)]
pub fn sum_squares(values: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let mut lo = f32x4_splat(0.0);
        let mut hi = f32x4_splat(0.0);
        let blocks = values.len() / LANES;
        for block in 0..blocks {
            unsafe {
                let ptr = values.as_ptr().add(block * LANES);
                let a = v128_load(ptr.cast());
                let b = v128_load(ptr.add(4).cast());
                lo = f32x4_add(lo, f32x4_mul(a, a));
                hi = f32x4_add(hi, f32x4_mul(b, b));
            }
        }
        let mut total = sum_lanes_wasm(lo, hi);
        for value in &values[blocks * LANES..] {
            total += value * value;
        }
        return total;
    }
    #[allow(unreachable_code)]
    {
        let mut lanes = [0.0_f32; LANES];
        let chunks = values.chunks_exact(LANES);
        let rest = chunks.remainder();
        for chunk in chunks {
            for (lane, value) in lanes.iter_mut().zip(chunk) {
                *lane += value * value;
            }
        }
        let mut total = sum_lanes(lanes);
        for value in rest {
            total += value * value;
        }
        total
    }
}

#[inline(always)]
pub fn dot<K: Scalar>(left: &[f32], right: &[K]) -> f32 {
    const WIDE: usize = LANES * 2;
    let mut lanes = [0.0_f32; WIDE];
    let left_chunks = left.chunks_exact(WIDE);
    let right_chunks = right.chunks_exact(WIDE);
    let rest = left_chunks.remainder().iter().zip(right_chunks.remainder());
    for (left, right) in left_chunks.zip(right_chunks) {
        for ((lane, left), right) in lanes.iter_mut().zip(left).zip(right) {
            *lane += left * right.to_f32();
        }
    }
    let mut folded = [0.0_f32; LANES];
    for (index, lane) in folded.iter_mut().enumerate() {
        *lane = lanes[index] + lanes[index + LANES];
    }
    let mut total = sum_lanes(folded);
    for (left, right) in rest {
        total += left * right.to_f32();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(count: usize, step: f32) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 37 % 101) as f32) - 50.0) * step)
            .collect()
    }

    #[test]
    fn f32_linear_paths_match_bit_for_bit_and_track_f64() {
        for (rows, columns, tokens) in [(7, 37, 3), (5, 64, 1), (9, 1024, 4)] {
            let weights = wave(rows * columns, 0.071);
            let inputs = wave(tokens * columns, 0.13);
            let bias = wave(rows, 0.5);
            for bias in [None, Some(&bias[..])] {
                let mut dispatched = vec![0.0; tokens * rows];
                let mut generic = vec![0.0; tokens * rows];
                unsafe {
                    linear_rows(
                        &weights,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        dispatched.as_mut_ptr(),
                        rows,
                    );
                    linear_rows_with(
                        &weights,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        generic.as_mut_ptr(),
                        rows,
                        dot,
                        |_| {},
                    );
                }
                assert_eq!(
                    dispatched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    generic.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                for token in 0..tokens {
                    for row in 0..rows {
                        let expected: f64 = weights[row * columns..(row + 1) * columns]
                            .iter()
                            .zip(&inputs[token * columns..(token + 1) * columns])
                            .map(|(w, x)| f64::from(*w) * f64::from(*x))
                            .sum::<f64>()
                            + bias.map_or(0.0, |b| f64::from(b[row]));
                        let actual = f64::from(dispatched[token * rows + row]);
                        assert!(
                            (actual - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                            "{actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_linear_matches_expanded_f32_bit_for_bit() {
        let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() };
        for (rows, columns, tokens) in [(7, 37, 3), (5, 64, 1), (9, 256, 4)] {
            let weights: Vec<Bf16> = (0..rows * columns)
                .map(|index| Bf16::from_f32(((index * 41 % 89) as f32 - 44.0) * 0.031))
                .collect();
            let expanded: Vec<f32> = weights.iter().map(|w| w.to_f32()).collect();
            let inputs: Vec<f32> = (0..tokens * columns)
                .map(|index| ((index * 53 % 97) as f32 - 48.0) * 0.021)
                .collect();
            let bias: Vec<f32> = (0..rows).map(|row| row as f32 * 0.5 - 1.0).collect();
            for bias in [None, Some(&bias[..])] {
                let mut expected = vec![0.0; tokens * rows];
                let mut actual = vec![0.0; tokens * rows];
                let mut portable = vec![0.0; tokens * rows];
                let mut portable_f32 = vec![0.0; tokens * rows];
                unsafe {
                    linear_rows(
                        &expanded,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        expected.as_mut_ptr(),
                        rows,
                    );
                    linear_rows_bf16(
                        &weights,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        actual.as_mut_ptr(),
                        rows,
                    );
                    linear_rows_with(
                        &weights,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        portable.as_mut_ptr(),
                        rows,
                        dot::<Bf16>,
                        |_| {},
                    );
                    linear_rows_with(
                        &expanded,
                        columns,
                        &inputs,
                        0..rows,
                        bias,
                        portable_f32.as_mut_ptr(),
                        rows,
                        dot::<f32>,
                        |_| {},
                    );
                }
                assert_eq!(bits(&actual), bits(&expected), "columns = {columns}");
                assert_eq!(bits(&portable), bits(&portable_f32), "columns = {columns}");
            }
        }
    }
}
