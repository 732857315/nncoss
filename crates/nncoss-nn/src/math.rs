//! 与平台无关的数学函数。标准库的 exp、ln、sin 等在不同平台上的实现不同（原生调用系统的数学库，
//! WASM 用编进模块的实现），最后一位可能不一样，模型的输出因此在原生与 WASM 上略有差别，逐步生成
//! 的模型（语音合成的码）会走上不同的路。这里的函数只用 IEEE 754 的基本运算（加减乘除、开方、
//! 取整），在原生、WASM 与 GPU 上逐位相同；各种层、音频处理与 GPU 内核都用它们。
//!
//! f32 的 exp 与 f64 的 exp、ln、pow、sin/cos 来自 nncoss-llm（对话模型的 softmax、SiLU 与 RoPE
//! 用的就是它们）。

use std::f64::consts::LN_10;

pub use nncoss_llm::export::{exp, exp64, ln64, pow64, sin_cos64};

/// sin(x)（f64）。
pub fn sin64(x: f64) -> f64 {
    sin_cos64(x).0
}

/// cos(x)（f64）。
pub fn cos64(x: f64) -> f64 {
    sin_cos64(x).1
}

/// log₁₀(x)（f64，x 为正的规格化数）。
pub fn log10_64(x: f64) -> f64 {
    ln64(x) / LN_10
}

/// x·σ(x)。
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// σ(x) = 1 / (1 + e^{−x})。
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// softplus(x) = ln(1 + e^x)，x > 20 时直接返回 x 防止上溢（与 PyTorch `F.softplus` 默认阈值一致）。
#[inline(always)]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        ln64(1.0 + exp64(f64::from(x))) as f32
    }
}

/// 高斯误差函数（Abramowitz–Stegun 7.1.26，近似本身的绝对误差小于 1.5e−7），f32 计算，
/// GPU 没有 f64 也能逐位复现。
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

/// tanh(x) = (1 − e^{−2|x|}) / (1 + e^{−2|x|})，带上 x 的符号。
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let e = exp(-2.0 * x.abs());
    let result = (1.0 - e) / (1.0 + e);
    with_sign_of(x, result)
}

/// value（≥ 0）带上 x 的符号位（与 GPU 内核的写法相同，−0 的输入得到 −0 一侧的结果）。
#[inline(always)]
fn with_sign_of(x: f32, value: f32) -> f32 {
    f32::from_bits(value.to_bits() ^ (x.to_bits() & 0x8000_0000))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_the_standard_library() {
        let mut worst = [0.0f64; 5];
        for step in -4000..=4000 {
            let x = step as f32 * 2.5e-3;
            let wide = f64::from(x);
            worst[0] = worst[0].max((f64::from(erf(x)) - libm_erf(wide)).abs());
            worst[1] = worst[1].max((f64::from(tanh(x)) - wide.tanh()).abs());
            worst[2] = worst[2].max((sin64(wide * 7.0) - (wide * 7.0).sin()).abs());
            worst[3] = worst[3].max((cos64(wide * 7.0) - (wide * 7.0).cos()).abs());
            if x > 0.0 {
                worst[4] = worst[4].max((log10_64(wide) - wide.log10()).abs());
            }
        }
        // 近似本身 1.5e−7，加上 f32 计算的舍入。
        assert!(worst[0] < 5e-7, "erf 最大误差 {}", worst[0]);
        assert!(worst[1] < 2e-7, "tanh 最大误差 {}", worst[1]);
        assert!(
            worst[2] < 1e-14 && worst[3] < 1e-14,
            "sin/cos 最大误差 {worst:?}"
        );
        assert!(worst[4] < 1e-14, "log10 最大误差 {}", worst[4]);
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((sigmoid(4.0) - 0.982_013_76).abs() < 1e-6);
        assert!((sigmoid(-4.0) - 0.017_986_21).abs() < 1e-6);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(25.0), 25.0);
        assert!(softplus(-20.0) > 0.0 && softplus(-20.0) < 1e-8);
    }

    /// 参照：erf 的级数（|x| ≤ 10 时收敛，f64 计算）。
    fn libm_erf(x: f64) -> f64 {
        if x.abs() > 4.0 {
            return x.signum();
        }
        let mut term = x;
        let mut sum = x;
        for n in 1..200 {
            term *= -x * x / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }
}
