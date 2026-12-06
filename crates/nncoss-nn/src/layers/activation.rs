//! 激活函数与 Snake 激活。

use rayon::prelude::*;

use super::tile_rows;
use crate::device::{Array, Param};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error};
use crate::math;
use crate::weights::Scope;

const SNAKE_EPS: f32 = 1e-9;

/// 逐元素的激活函数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
    /// 精确的 GELU：x·Φ(x)（用 erf）。
    Gelu,
    /// tanh 近似的 GELU（`gelu_new`、`gelu_pytorch_tanh`）。
    GeluTanh,
    /// SiLU（swish）：x·σ(x)。
    Silu,
}

impl Activation {
    /// Hugging Face 配置中的激活名（`hidden_act`、`activation_function`）。
    pub fn from_hf(name: &str) -> Result<Self, String> {
        Ok(match name {
            "linear" | "identity" => Self::Identity,
            "relu" => Self::Relu,
            "gelu" => Self::Gelu,
            "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => Self::GeluTanh,
            "silu" | "swish" => Self::Silu,
            other => return Err(format!("不支持的激活函数 {other}")),
        })
    }

    #[inline(always)]
    pub fn apply_one(self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Relu => x.max(0.0),
            Self::Gelu => gelu(x),
            Self::GeluTanh => {
                const C: f32 = 0.797_884_6; // √(2/π)
                0.5 * x * (1.0 + math::tanh(C * (x + 0.044_715 * x * x * x)))
            }
            Self::Silu => silu(x),
        }
    }

    pub fn apply(self, x: &mut [f32]) {
        if self != Self::Identity {
            x.par_iter_mut()
                .for_each(|value| *value = self.apply_one(*value));
        }
    }

    /// 在 `x` 所在的设备上计算（在主机上时原地）。
    pub fn run(self, x: Array) -> Result<Array, String> {
        match x {
            Array::Host(mut data) => {
                self.apply(&mut data);
                Ok(Array::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(&x).map(Array::Gpu),
        }
    }

    /// GPU 内核中的激活（恒等为 None）。
    #[cfg(nncoss_gpu)]
    pub(crate) fn kernel(self) -> Option<nncoss_gpu::nn::Activation> {
        use nncoss_gpu::nn::Activation as Kernel;
        match self {
            Self::Identity => None,
            Self::Relu => Some(Kernel::Relu),
            Self::Gelu => Some(Kernel::Gelu),
            Self::GeluTanh => Some(Kernel::GeluTanh),
            Self::Silu => Some(Kernel::Silu),
        }
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu(self, x: &DeviceArray) -> Result<DeviceArray, String> {
        match self.kernel() {
            None => Ok(x.clone()),
            Some(kernel) => x.context().activation(x, kernel).map_err(gpu_error),
        }
    }
}

pub use crate::math::{erf, silu};

#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// sin²(x)：按 π 的整数倍归约到 [−π/2, π/2]（sin² 的周期是 π，不必管符号），再用到 x¹³ 的
/// 泰勒多项式，截断误差小于 1e−9。全是乘加，没有分支与库函数调用，循环可以自动向量化。
#[inline(always)]
pub fn sin_squared(x: f32) -> f32 {
    // 1.5·2²³：加上再减去，按当前舍入模式（最近偶数）取整，|x/π| < 2²² 时有效。
    const ROUND: f32 = 12_582_912.0;
    const INVERSE_PI: f32 = std::f32::consts::FRAC_1_PI;
    // π 拆成三段（Cody–Waite），减去 k·π 时几乎不损失精度。
    const PI_A: f32 = 3.140_625;
    const PI_B: f32 = 9.670_257_6e-4;
    const PI_C: f32 = 6.278_329_5e-7;
    let k = (x * INVERSE_PI + ROUND) - ROUND;
    let r = ((x - k * PI_A) - k * PI_B) - k * PI_C;
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0
                    + r2 * (-1.0 / 5040.0
                        + r2 * (1.0 / 362_880.0
                            + r2 * (-1.0 / 39_916_800.0 + r2 * (1.0 / 6_227_020_800.0)))))));
    s * s
}

/// Snake／SnakeBeta：x + sin²(x·α) / β，α、β 逐通道（没有 β 时用 α，即 Snake）。
#[derive(Debug, Clone)]
pub struct Snake {
    alpha: Param,
    inverse_beta: Param,
}

impl Snake {
    /// 读 `{name}.alpha` 与可选的 `{name}.beta`；`log_scale` 为 true 时二者以对数存储
    /// （BigVGAN 的 `alpha_logscale`）。
    pub fn load(scope: &Scope, name: &str, log_scale: bool) -> Result<Self, String> {
        let alpha = scope.load(&format!("{name}.alpha"))?.data;
        let beta = scope
            .optional(&format!("{name}.beta"), &[alpha.len()])?
            .unwrap_or_else(|| alpha.clone());
        let scale = |value: &f32| if log_scale { math::exp(*value) } else { *value };
        Ok(Self {
            alpha: alpha.iter().map(scale).collect::<Vec<f32>>().into(),
            inverse_beta: beta
                .iter()
                .map(|value| 1.0 / (scale(value) + SNAKE_EPS))
                .collect::<Vec<f32>>()
                .into(),
        })
    }

    pub fn channels(&self) -> usize {
        self.alpha.len()
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let channels = self.alpha.len();
        let mut out = vec![0.0; x.len()];
        let rows = tile_rows(channels);
        out.par_chunks_mut(rows * channels)
            .zip(x.par_chunks(rows * channels))
            .for_each(|(out, x)| {
                for (out, x) in out.chunks_exact_mut(channels).zip(x.chunks_exact(channels)) {
                    for (((out, x), alpha), inverse_beta) in out
                        .iter_mut()
                        .zip(x)
                        .zip(self.alpha.iter())
                        .zip(self.inverse_beta.iter())
                    {
                        *out = x + inverse_beta * sin_squared(x * alpha);
                    }
                }
            });
        out
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在的设备上计算。
    pub fn run(&self, x: &Array) -> Result<Array, String> {
        match x {
            Array::Host(x) => Ok(Array::Host(self.forward(x))),
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let context = x.context();
                context
                    .snake(x, &self.alpha.on(context)?, &self.inverse_beta.on(context)?)
                    .map(Array::Gpu)
                    .map_err(gpu_error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_squared_matches_the_standard_library() {
        let mut worst = 0.0f32;
        for step in -200_000..=200_000 {
            let x = step as f32 * 1.0e-3;
            let expected = x.sin() * x.sin();
            worst = worst.max((sin_squared(x) - expected).abs());
        }
        assert!(worst < 1e-6, "最大误差 {worst}");
    }

    #[test]
    fn erf_and_activations_are_accurate() {
        for (x, expected) in [
            (0.0f32, 0.0f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
            (3.5, 0.999_999_3),
        ] {
            assert!((erf(x) - expected).abs() < 3e-7, "erf({x}) = {}", erf(x));
        }
        assert!((Activation::Gelu.apply_one(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((Activation::GeluTanh.apply_one(1.0) - 0.841_192).abs() < 1e-5);
        assert!((Activation::Silu.apply_one(1.0) - 0.731_058_6).abs() < 1e-6);
        assert_eq!(Activation::Relu.apply_one(-2.0), 0.0);
        assert_eq!(Activation::from_hf("swish").unwrap(), Activation::Silu);
        assert!(Activation::from_hf("unknown").is_err());
    }
}
