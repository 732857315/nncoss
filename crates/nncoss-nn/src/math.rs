//! 跨平台确定性数学函数：直接转导 [`nncoss_core::math`]，保持全仓单一实现。

pub use nncoss_core::math::{
    Bf16, Scalar, cos64, erf, exp, exp64, f16_to_f32, f32_to_f16, ln64, log10_64, pow64, sigmoid,
    silu, sin_cos64, sin64, softplus, tanh,
};
