//! 跨平台确定性数学函数：直接转导 [`nncoss_core::math`]，保持全仓单一实现。

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use nncoss_core::math::exp_wasm;
pub use nncoss_core::math::{
    Bf16, Scalar, cos64, erf, exp, exp64, f16_to_f32, f32_to_f16, gelu, gelu_in_place, gelu_tanh,
    gelu_tanh_in_place, ln64, log10_64, pow64, relu_in_place, sigmoid, sigmoid_in_place, silu,
    silu_in_place, sin_cos64, sin64, softplus, swiglu_in_place, tanh,
};
#[cfg(target_arch = "x86_64")]
pub use nncoss_core::math::{erf_avx2, exp_avx2, tanh_avx2};
