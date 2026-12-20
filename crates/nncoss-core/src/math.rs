//! 跨平台确定性数学函数与紧凑浮点类型（`Bf16`、`f16` 转换与 [`Scalar`] 抽象）。
//!
//! 全部超越函数仅基于 IEEE 754 基本四则、开方与取整运算，在原生 CPU、WASM 与 GPU 上结果
//! 逐位一致，是全仓唯一的数学与半精度转换真相来源。

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, LN_10};

const LN2_HIGH: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LOW: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const HALF_PI_HIGH: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const HALF_PI_LOW: f64 = f64::from_bits(0x3dd0_b461_1a62_6331);
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
const MAX_ANGLE: f64 = 1.0e6;

/// f64 的 `e^x`（纯 IEEE 754 实现，原生与 WASM 逐位一致）。
pub fn exp64(value: f64) -> f64 {
    if !value.is_finite() {
        return f64::NAN;
    }
    if value > 709.0 {
        return f64::INFINITY;
    }
    if value < -708.0 {
        return 0.0;
    }
    let steps = (value / LN_2).round_ties_even();
    let reduced = (value - steps * LN2_HIGH) - steps * LN2_LOW;
    let mut series = 1.0;
    for order in (1..=14).rev() {
        series = 1.0 + series * reduced / f64::from(order);
    }
    let power = f64::from_bits(((steps as i64 + 1023) as u64) << 52);
    series * power
}

/// f64 的自然对数 `ln(x)`。
pub fn ln64(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 || !value.is_normal() {
        return f64::NAN;
    }
    let bits = value.to_bits();
    let mut exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut mantissa = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if mantissa > 2.0 * FRAC_1_SQRT_2 {
        mantissa /= 2.0;
        exponent += 1;
    }
    let ratio = (mantissa - 1.0) / (mantissa + 1.0);
    let square = ratio * ratio;
    let mut series = 0.0;
    for order in (0..15).rev() {
        series = 1.0 / f64::from(2 * order + 1) + square * series;
    }
    let exponent = exponent as f64;
    exponent * LN2_HIGH + (2.0 * ratio * series + exponent * LN2_LOW)
}

/// f64 的幂函数 `base^power`。
pub fn pow64(base: f64, power: f64) -> f64 {
    exp64(power * ln64(base))
}

/// f64 的 `(sin(x), cos(x))`。
pub fn sin_cos64(value: f64) -> (f64, f64) {
    if !value.is_finite() || value.abs() > MAX_ANGLE {
        return (f64::NAN, f64::NAN);
    }
    let quadrant = (value * TWO_OVER_PI).round_ties_even();
    let reduced = (value - quadrant * HALF_PI_HIGH) - quadrant * HALF_PI_LOW;
    let square = reduced * reduced;
    let mut sine = 0.0;
    for order in (1..=9).rev() {
        sine = 1.0 - square * sine / f64::from((2 * order) * (2 * order + 1));
    }
    let sine = reduced * sine;
    let mut cosine = 0.0;
    for order in (1..=10).rev() {
        cosine = 1.0 - square * cosine / f64::from((2 * order - 1) * (2 * order));
    }
    match (quadrant as i64).rem_euclid(4) {
        0 => (sine, cosine),
        1 => (cosine, -sine),
        2 => (-sine, -cosine),
        _ => (-cosine, sine),
    }
}

pub fn sin64(x: f64) -> f64 {
    sin_cos64(x).0
}

pub fn cos64(x: f64) -> f64 {
    sin_cos64(x).1
}

/// `log₁₀(x)`（`x` 为正规格化 f64）。
pub fn log10_64(x: f64) -> f64 {
    ln64(x) / LN_10
}

/// 跨 CPU / GPU / WASM 逐位一致的 f32 `exp(x)`（多项式逼近，供 softmax、SiLU、Sigmoid 等共用）。
#[inline(always)]
pub fn exp(value: f32) -> f32 {
    use std::f32::consts::LOG2_E;
    const LN2_H: f32 = 0.693_359_4;
    const LN2_L: f32 = -2.121_944_4e-4;
    #[allow(clippy::manual_clamp)]
    let clamped = value.max(-87.0).min(88.0);
    let exponent = (clamped * LOG2_E).round_ties_even();
    let reduced = clamped - exponent * LN2_H - exponent * LN2_L;
    let mut series = 1.987_569_1e-4_f32;
    series = series * reduced + 1.398_199_9e-3;
    series = series * reduced + 8.333_452e-3;
    series = series * reduced + 4.166_579_6e-2;
    series = series * reduced + 1.666_666_5e-1;
    series = series * reduced + 5.0e-1;
    let result = series * (reduced * reduced) + reduced + 1.0;
    let exponent = unsafe { exponent.to_int_unchecked::<i32>() };
    let power = f32::from_bits(((exponent + 127) as u32) << 23);
    result * power + value * 0.0
}

/// `x · σ(x)`。
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// `σ(x) = 1 / (1 + e^{-x})`。
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `softplus(x) = ln(1 + e^x)`（`x > 20` 时直接返回 `x`，与 PyTorch `F.softplus` 一致）。
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        ln64(1.0 + exp64(f64::from(x))) as f32
    }
}

/// 高斯误差函数（Abramowitz–Stegun 7.1.26，误差 < 1.5e-7），仅 f32 运算以保证 GPU 逐位复现。
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn erf(x: f32) -> f32 {
    let value = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * value);
    let polynomial = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let result = 1.0 - polynomial * exp(-value * value);
    with_sign_of(x, result)
}

/// `tanh(x) = (1 - e^{-2|x|}) / (1 + e^{-2|x|})`（保留 `-0.0` 符号位）。
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let e = exp(-2.0 * x.abs());
    let result = (1.0 - e) / (1.0 + e);
    with_sign_of(x, result)
}

#[inline(always)]
fn with_sign_of(x: f32, value: f32) -> f32 {
    f32::from_bits(value.to_bits() ^ (x.to_bits() & 0x8000_0000))
}

/// 精确 GELU：`0.5 * x * (1 + erf(x / √2))`。
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// tanh 近似 GELU（`gelu_new`、`gelu_pytorch_tanh`）。
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    0.5 * x * (1.0 + tanh(C * (x + 0.044_715 * x * x * x)))
}

/// 8 路 AVX2 逐位精确 `exp(x)`（与标量 [`exp`] 及 GPU `exp_approx` 0-ULP 逐位一致）。
///
/// # Safety
/// 调用方须保证当前 CPU 支持 AVX2。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn exp_avx2(value: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    use std::f32::consts::LOG2_E;

    // _mm256_max_ps(value, -87) 在 value 为 NaN 时返回 -87（与 f32::max 相同），
    // 末尾 + value * 0.0 再还原 NaN，对任意 f32 逐位等于标量 exp。
    let clamped = _mm256_min_ps(
        _mm256_max_ps(value, _mm256_set1_ps(-87.0)),
        _mm256_set1_ps(88.0),
    );
    let exponent = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm256_mul_ps(clamped, _mm256_set1_ps(LOG2_E)),
    );
    let reduced = _mm256_sub_ps(
        _mm256_sub_ps(
            clamped,
            _mm256_mul_ps(exponent, _mm256_set1_ps(0.693_359_4)),
        ),
        _mm256_mul_ps(exponent, _mm256_set1_ps(-2.121_944_4e-4)),
    );
    let mut series = _mm256_set1_ps(1.987_569_1e-4);
    series = _mm256_add_ps(
        _mm256_mul_ps(series, reduced),
        _mm256_set1_ps(1.398_199_9e-3),
    );
    series = _mm256_add_ps(_mm256_mul_ps(series, reduced), _mm256_set1_ps(8.333_452e-3));
    series = _mm256_add_ps(
        _mm256_mul_ps(series, reduced),
        _mm256_set1_ps(4.166_579_6e-2),
    );
    series = _mm256_add_ps(
        _mm256_mul_ps(series, reduced),
        _mm256_set1_ps(1.666_666_5e-1),
    );
    series = _mm256_add_ps(_mm256_mul_ps(series, reduced), _mm256_set1_ps(5.0e-1));
    let result = _mm256_add_ps(
        _mm256_add_ps(
            _mm256_mul_ps(series, _mm256_mul_ps(reduced, reduced)),
            reduced,
        ),
        _mm256_set1_ps(1.0),
    );
    let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(exponent),
        _mm256_set1_epi32(127),
    )));
    _mm256_add_ps(
        _mm256_mul_ps(result, power),
        _mm256_mul_ps(value, _mm256_setzero_ps()),
    )
}

/// 8 路 AVX2 逐位精确 `erf(x)`（与标量 [`erf`] 0-ULP 逐位一致）。
///
/// # Safety
/// 调用方须保证当前 CPU 支持 AVX2。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::excessive_precision)]
pub unsafe fn erf_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one = _mm256_set1_ps(1.0);
    let value = _mm256_and_ps(x, abs_mask);
    let t = _mm256_div_ps(
        one,
        _mm256_add_ps(one, _mm256_mul_ps(_mm256_set1_ps(0.327_591_1), value)),
    );
    let mut poly = _mm256_add_ps(
        _mm256_set1_ps(-1.453_152_027),
        _mm256_mul_ps(t, _mm256_set1_ps(1.061_405_429)),
    );
    poly = _mm256_add_ps(_mm256_set1_ps(1.421_413_741), _mm256_mul_ps(t, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(-0.284_496_736), _mm256_mul_ps(t, poly));
    poly = _mm256_add_ps(_mm256_set1_ps(0.254_829_592), _mm256_mul_ps(t, poly));
    poly = _mm256_mul_ps(t, poly);
    let neg_sq = _mm256_mul_ps(_mm256_xor_ps(value, sign_mask), value);
    let result = _mm256_sub_ps(one, _mm256_mul_ps(poly, unsafe { exp_avx2(neg_sq) }));
    _mm256_xor_ps(result, _mm256_and_ps(x, sign_mask))
}

/// 8 路 AVX2 逐位精确 `tanh(x)`（与标量 [`tanh`] 0-ULP 逐位一致）。
///
/// # Safety
/// 调用方须保证当前 CPU 支持 AVX2。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn tanh_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let one = _mm256_set1_ps(1.0);
    let abs_x = _mm256_and_ps(x, abs_mask);
    let e = unsafe { exp_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0), abs_x)) };
    let result = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    _mm256_xor_ps(result, _mm256_and_ps(x, sign_mask))
}

/// 4 路 WASM SIMD128 逐位精确 `exp(x)`（与标量 [`exp`] 0-ULP 逐位一致）。
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn exp_wasm(value: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    use std::f32::consts::LOG2_E;

    let clamped = f32x4_pmin(f32x4_splat(88.0), f32x4_pmax(f32x4_splat(-87.0), value));
    let exponent = f32x4_nearest(f32x4_mul(clamped, f32x4_splat(LOG2_E)));
    let reduced = f32x4_sub(
        f32x4_sub(clamped, f32x4_mul(exponent, f32x4_splat(0.693_359_4))),
        f32x4_mul(exponent, f32x4_splat(-2.121_944_4e-4)),
    );
    let mut series = f32x4_splat(1.987_569_1e-4);
    series = f32x4_add(f32x4_mul(series, reduced), f32x4_splat(1.398_199_9e-3));
    series = f32x4_add(f32x4_mul(series, reduced), f32x4_splat(8.333_452e-3));
    series = f32x4_add(f32x4_mul(series, reduced), f32x4_splat(4.166_579_6e-2));
    series = f32x4_add(f32x4_mul(series, reduced), f32x4_splat(1.666_666_5e-1));
    series = f32x4_add(f32x4_mul(series, reduced), f32x4_splat(5.0e-1));
    let result = f32x4_add(
        f32x4_add(f32x4_mul(series, f32x4_mul(reduced, reduced)), reduced),
        f32x4_splat(1.0),
    );
    let power = u32x4_shl(
        i32x4_add(i32x4_trunc_sat_f32x4(exponent), i32x4_splat(127)),
        23,
    );
    f32x4_add(f32x4_mul(result, power), f32x4_mul(value, f32x4_splat(0.0)))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::excessive_precision)]
fn erf_wasm(x: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;

    let sign_mask = u32x4_splat(0x8000_0000);
    let one = f32x4_splat(1.0);
    let value = f32x4_abs(x);
    let t = f32x4_div(
        one,
        f32x4_add(one, f32x4_mul(f32x4_splat(0.327_591_1), value)),
    );
    let mut poly = f32x4_add(
        f32x4_splat(-1.453_152_027),
        f32x4_mul(t, f32x4_splat(1.061_405_429)),
    );
    poly = f32x4_add(f32x4_splat(1.421_413_741), f32x4_mul(t, poly));
    poly = f32x4_add(f32x4_splat(-0.284_496_736), f32x4_mul(t, poly));
    poly = f32x4_add(f32x4_splat(0.254_829_592), f32x4_mul(t, poly));
    poly = f32x4_mul(t, poly);
    let neg_sq = f32x4_mul(f32x4_neg(value), value);
    let result = f32x4_sub(one, f32x4_mul(poly, exp_wasm(neg_sq)));
    v128_xor(result, v128_and(x, sign_mask))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn tanh_wasm(x: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;

    let sign_mask = u32x4_splat(0x8000_0000);
    let one = f32x4_splat(1.0);
    let e = exp_wasm(f32x4_mul(f32x4_splat(-2.0), f32x4_abs(x)));
    let result = f32x4_div(f32x4_sub(one, e), f32x4_add(one, e));
    v128_xor(result, v128_and(x, sign_mask))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// 批量原地 ReLU（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn relu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { relu_slice_avx2(values) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { relu_slice_wasm(values) };
        return;
    }
    #[allow(unreachable_code)]
    for value in values {
        *value = value.max(0.0);
    }
}

/// 批量原地 SiLU（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn silu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { silu_slice_avx2(values) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { silu_slice_wasm(values) };
        return;
    }
    #[allow(unreachable_code)]
    for value in values {
        *value = silu(*value);
    }
}

/// 批量原地 Sigmoid（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn sigmoid_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { sigmoid_slice_avx2(values) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { sigmoid_slice_wasm(values) };
        return;
    }
    #[allow(unreachable_code)]
    for value in values {
        *value = sigmoid(*value);
    }
}

/// 批量原地精确 GELU（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn gelu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { gelu_slice_avx2(values) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { gelu_slice_wasm(values) };
        return;
    }
    #[allow(unreachable_code)]
    for value in values {
        *value = gelu(*value);
    }
}

/// 批量原地 tanh 近似 GELU（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn gelu_tanh_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { gelu_tanh_slice_avx2(values) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { gelu_tanh_slice_wasm(values) };
        return;
    }
    #[allow(unreachable_code)]
    for value in values {
        *value = gelu_tanh(*value);
    }
}

/// 批量原地 SwiGLU：`gate[i] = silu(gate[i]) * up[i]`（AVX2 / WASM-SIMD128 / 标量 0-ULP 逐位一致）。
pub fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    let len = gate.len().min(up.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { swiglu_slice_avx2(&mut gate[..len], &up[..len]) };
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { swiglu_slice_wasm(&mut gate[..len], &up[..len]) };
        return;
    }
    #[allow(unreachable_code)]
    for (g, &u) in gate[..len].iter_mut().zip(&up[..len]) {
        *g = silu(*g) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn relu_slice_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_ps();
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= values.len() {
        unsafe {
            let v = _mm256_loadu_ps(ptr.add(i));
            _mm256_storeu_ps(ptr.add(i), _mm256_max_ps(v, zero));
        }
        i += 8;
    }
    for v in &mut values[i..] {
        *v = v.max(0.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn silu_slice_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0);
    let sign = _mm256_set1_ps(-0.0);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= values.len() {
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let neg = _mm256_xor_ps(x, sign);
            let out = _mm256_div_ps(x, _mm256_add_ps(one, exp_avx2(neg)));
            _mm256_storeu_ps(ptr.add(i), out);
        }
        i += 8;
    }
    for v in &mut values[i..] {
        *v = silu(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sigmoid_slice_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0);
    let sign = _mm256_set1_ps(-0.0);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= values.len() {
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let neg = _mm256_xor_ps(x, sign);
            let out = _mm256_div_ps(one, _mm256_add_ps(one, exp_avx2(neg)));
            _mm256_storeu_ps(ptr.add(i), out);
        }
        i += 8;
    }
    for v in &mut values[i..] {
        *v = sigmoid(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gelu_slice_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= values.len() {
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let e = erf_avx2(_mm256_mul_ps(x, inv_sqrt2));
            let out = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, e));
            _mm256_storeu_ps(ptr.add(i), out);
        }
        i += 8;
    }
    for v in &mut values[i..] {
        *v = gelu(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gelu_tanh_slice_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let c = _mm256_set1_ps(0.797_884_6);
    let k = _mm256_set1_ps(0.044_715);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= values.len() {
        unsafe {
            let x = _mm256_loadu_ps(ptr.add(i));
            let kx3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(k, x), x), x);
            let inner = _mm256_mul_ps(c, _mm256_add_ps(x, kx3));
            let out = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, tanh_avx2(inner)));
            _mm256_storeu_ps(ptr.add(i), out);
        }
        i += 8;
    }
    for v in &mut values[i..] {
        *v = gelu_tanh(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn swiglu_slice_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0);
    let sign = _mm256_set1_ps(-0.0);
    let g_ptr = gate.as_mut_ptr();
    let u_ptr = up.as_ptr();
    let mut i = 0;
    while i + 8 <= gate.len() {
        unsafe {
            let g = _mm256_loadu_ps(g_ptr.add(i));
            let neg = _mm256_xor_ps(g, sign);
            let s = _mm256_div_ps(g, _mm256_add_ps(one, exp_avx2(neg)));
            _mm256_storeu_ps(
                g_ptr.add(i),
                _mm256_mul_ps(s, _mm256_loadu_ps(u_ptr.add(i))),
            );
        }
        i += 8;
    }
    for idx in i..gate.len() {
        gate[idx] = silu(gate[idx]) * up[idx];
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn relu_slice_wasm(values: &mut [f32]) {
    use std::arch::wasm32::*;
    let zero = f32x4_splat(0.0);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= values.len() {
        unsafe {
            let v = v128_load(ptr.add(i).cast());
            v128_store(ptr.add(i).cast(), f32x4_pmax(zero, v));
        }
        i += 4;
    }
    for v in &mut values[i..] {
        *v = v.max(0.0);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn silu_slice_wasm(values: &mut [f32]) {
    use std::arch::wasm32::*;
    let one = f32x4_splat(1.0);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= values.len() {
        unsafe {
            let x = v128_load(ptr.add(i).cast());
            let out = f32x4_div(x, f32x4_add(one, exp_wasm(f32x4_neg(x))));
            v128_store(ptr.add(i).cast(), out);
        }
        i += 4;
    }
    for v in &mut values[i..] {
        *v = silu(*v);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn sigmoid_slice_wasm(values: &mut [f32]) {
    use std::arch::wasm32::*;
    let one = f32x4_splat(1.0);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= values.len() {
        unsafe {
            let x = v128_load(ptr.add(i).cast());
            let out = f32x4_div(one, f32x4_add(one, exp_wasm(f32x4_neg(x))));
            v128_store(ptr.add(i).cast(), out);
        }
        i += 4;
    }
    for v in &mut values[i..] {
        *v = sigmoid(*v);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn gelu_slice_wasm(values: &mut [f32]) {
    use std::arch::wasm32::*;
    let half = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);
    let inv_sqrt2 = f32x4_splat(std::f32::consts::FRAC_1_SQRT_2);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= values.len() {
        unsafe {
            let x = v128_load(ptr.add(i).cast());
            let e = erf_wasm(f32x4_mul(x, inv_sqrt2));
            let out = f32x4_mul(f32x4_mul(half, x), f32x4_add(one, e));
            v128_store(ptr.add(i).cast(), out);
        }
        i += 4;
    }
    for v in &mut values[i..] {
        *v = gelu(*v);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn gelu_tanh_slice_wasm(values: &mut [f32]) {
    use std::arch::wasm32::*;
    let half = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);
    let c = f32x4_splat(0.797_884_6);
    let k = f32x4_splat(0.044_715);
    let ptr = values.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= values.len() {
        unsafe {
            let x = v128_load(ptr.add(i).cast());
            let kx3 = f32x4_mul(f32x4_mul(f32x4_mul(k, x), x), x);
            let inner = f32x4_mul(c, f32x4_add(x, kx3));
            let out = f32x4_mul(f32x4_mul(half, x), f32x4_add(one, tanh_wasm(inner)));
            v128_store(ptr.add(i).cast(), out);
        }
        i += 4;
    }
    for v in &mut values[i..] {
        *v = gelu_tanh(*v);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn swiglu_slice_wasm(gate: &mut [f32], up: &[f32]) {
    use std::arch::wasm32::*;
    let one = f32x4_splat(1.0);
    let g_ptr = gate.as_mut_ptr();
    let u_ptr = up.as_ptr();
    let mut i = 0;
    while i + 4 <= gate.len() {
        unsafe {
            let g = v128_load(g_ptr.add(i).cast());
            let s = f32x4_div(g, f32x4_add(one, exp_wasm(f32x4_neg(g))));
            v128_store(
                g_ptr.add(i).cast(),
                f32x4_mul(s, v128_load(u_ptr.add(i).cast())),
            );
        }
        i += 4;
    }
    for idx in i..gate.len() {
        gate[idx] = silu(gate[idx]) * up[idx];
    }
}

/// IEEE 754 binary16 位模式转 f32（与硬件 F16C 逐位一致）。
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let magnitude = match exponent {
        0 => {
            let value = mantissa as f32 * f32::from_bits(0x3380_0000);
            value.to_bits()
        }
        0x1f if mantissa == 0 => 0x7f80_0000,
        0x1f => 0x7fc0_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// f32 转 IEEE 754 binary16（就近舍入，平局取偶，与硬件 F16C 逐位一致）。
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0x7f80_0000 {
        let quiet = if mantissa == 0 { 0 } else { 0x0200 };
        return (sign | 0x7c00 | quiet | (mantissa >> 13)) as u16;
    }
    let half_exponent = (exponent >> 23) as i32 - 127 + 15;
    if half_exponent >= 0x1f {
        return (sign | 0x7c00) as u16;
    }
    if half_exponent <= 0 {
        if 14 - half_exponent > 24 {
            return sign as u16;
        }
        let mantissa = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let mut half = mantissa >> shift;
        let round = 1 << (shift - 1);
        if mantissa & round != 0 && mantissa & (3 * round - 1) != 0 {
            half += 1;
        }
        return (sign | half) as u16;
    }
    let half = sign | ((half_exponent as u32) << 10) | (mantissa >> 13);
    let round = 0x1000;
    if mantissa & round != 0 && mantissa & (3 * round - 1) != 0 {
        (half + 1) as u16
    } else {
        half as u16
    }
}

/// bf16：f32 的高 16 位。扩展回 f32 仅补零，完全无损，读取字节减半。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Bf16 {
    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }

    /// 就近舍入，平局取偶；NaN 仍为 NaN。
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        if value.is_nan() {
            return Self((bits >> 16) as u16 | 0x0040);
        }
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        Self((rounded >> 16) as u16)
    }
}

/// 可无损/近似转为 `f32` 的标量存储单元（供点积、线性层与 KV Cache 共用）。
pub trait Scalar: Copy + Default + Send + Sync + 'static {
    fn to_f32(self) -> f32;
}

impl Scalar for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

impl Scalar for Bf16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        Bf16::to_f32(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        let scale = expected.abs().max(f64::MIN_POSITIVE);
        assert!(
            (actual - expected).abs() <= tolerance * scale,
            "{actual:e} != {expected:e}"
        );
    }

    #[test]
    fn exp_and_ln_match_std() {
        let mut value = -700.0;
        while value < 700.0 {
            assert_relative(exp64(value), value.exp(), 4e-15);
            value += 1.37;
        }
        for value in [1e-300, 1e-10, 0.3, 0.7, 1.0, 1.5, 2.0, 1e4, 1e6, 1e300] {
            let expected = f64::ln(value);
            assert!((ln64(value) - expected).abs() <= 4e-16 * expected.abs().max(1.0));
        }
        assert_eq!(exp64(0.0), 1.0);
        assert_eq!(ln64(1.0), 0.0);
        assert!(exp64(f64::NAN).is_nan() && ln64(-1.0).is_nan() && ln64(0.0).is_nan());
        assert_eq!(exp64(1000.0), f64::INFINITY);
        assert_eq!(exp64(-1000.0), 0.0);
    }

    #[test]
    fn pow_and_trig_match_std() {
        for base in [100.0_f64, 10_000.0, 500_000.0, 1_000_000.0] {
            for index in 0..64 {
                let power = f64::from(2 * index) / 128.0;
                assert_relative(pow64(base, power), base.powf(power), 1e-14);
            }
        }
        let mut value = -1.0e5;
        while value < 1.0e5 {
            let (sine, cosine) = sin_cos64(value);
            assert!((sine - value.sin()).abs() < 1e-11, "sin({value})");
            assert!((cosine - value.cos()).abs() < 1e-11, "cos({value})");
            value += 7.123_456_789;
        }
        assert_eq!(sin_cos64(0.0), (0.0, 1.0));
        assert!(sin_cos64(f64::INFINITY).0.is_nan() && sin_cos64(2e6).1.is_nan());
    }

    #[test]
    fn f32_activations_match_reference() {
        for step in -200..=200 {
            let x = step as f32 * 0.1;
            let expected_sig = 1.0 / (1.0 + (-f64::from(x)).exp());
            assert!((f64::from(sigmoid(x)) - expected_sig).abs() < 1e-6);
            let expected_sp = if x > 20.0 {
                f64::from(x)
            } else {
                (1.0 + f64::from(x).exp()).ln()
            };
            assert!((f64::from(softplus(x)) - expected_sp).abs() < 1e-6);
            assert!((f64::from(tanh(x)) - f64::from(x).tanh()).abs() < 5e-7);
        }
        assert!((softplus(25.0) - 25.0).abs() < 1e-6);
        assert_eq!(tanh(-0.0).to_bits(), (-0.0f32).to_bits());
        assert!((erf(0.0)).abs() < 1e-7);
        assert!((erf(1.0) - 0.842_700_8).abs() < 5e-7);
    }

    #[test]
    fn simd_activations_match_scalar_bit_for_bit() {
        let mut inputs: Vec<f32> = (-200..=200).map(|step| step as f32 * 0.13).collect();
        inputs.extend_from_slice(&[
            -100.0,
            -87.0,
            -1e-20,
            -0.0,
            0.0,
            1e-20,
            88.0,
            100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        let up: Vec<f32> = (0..inputs.len()).map(|i| (i as f32 * 0.37).sin()).collect();

        let assert_bits = |name: &str, got: &[f32], want: &[f32]| {
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                if w.is_nan() {
                    assert!(g.is_nan(), "{name}[{i}] expected NaN, got {g}");
                } else {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{name}[{i}] x={}: got {g} ({:#010x}) != want {w} ({:#010x})",
                        inputs[i],
                        g.to_bits(),
                        w.to_bits()
                    );
                }
            }
        };

        let mut v = inputs.clone();
        relu_in_place(&mut v);
        let want: Vec<f32> = inputs.iter().map(|&x| x.max(0.0)).collect();
        assert_bits("relu", &v, &want);

        let mut v = inputs.clone();
        silu_in_place(&mut v);
        let want: Vec<f32> = inputs.iter().map(|&x| silu(x)).collect();
        assert_bits("silu", &v, &want);

        let mut v = inputs.clone();
        sigmoid_in_place(&mut v);
        let want: Vec<f32> = inputs.iter().map(|&x| sigmoid(x)).collect();
        assert_bits("sigmoid", &v, &want);

        let mut v = inputs.clone();
        gelu_in_place(&mut v);
        let want: Vec<f32> = inputs.iter().map(|&x| gelu(x)).collect();
        assert_bits("gelu", &v, &want);

        let mut v = inputs.clone();
        gelu_tanh_in_place(&mut v);
        let want: Vec<f32> = inputs.iter().map(|&x| gelu_tanh(x)).collect();
        assert_bits("gelu_tanh", &v, &want);

        let mut v = inputs.clone();
        swiglu_in_place(&mut v, &up);
        let want: Vec<f32> = inputs.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        assert_bits("swiglu", &v, &want);
    }

    #[test]
    fn f16_and_bf16_round_trip() {
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                assert_eq!(f32_to_f16(value) & 0x7e00, 0x7e00);
            } else {
                assert_eq!(f32_to_f16(value), bits, "{bits:#06x}");
            }
        }
        for bits in (0..=u16::MAX).step_by(7) {
            let value = Bf16(bits);
            if value.to_f32().is_finite() {
                assert_eq!(Bf16::from_f32(value.to_f32()), value);
            }
        }
    }
}
