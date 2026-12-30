// Scalar nncoss-core math. Exact pipelines disable SPIR-V contraction.
fn exact_exp(value: f32) -> f32 {
    let clamped = clamp(value, -87.0, 88.0);
    let exponent = round(clamped * 1.4426950408889634f);
    let reduced = clamped - exponent * 0.6933594f - exponent * (-2.1219444e-4f);
    var series = 1.9875691e-4f;
    series = series * reduced + 1.3981999e-3f;
    series = series * reduced + 8.333452e-3f;
    series = series * reduced + 4.1665796e-2f;
    series = series * reduced + 1.6666665e-1f;
    series = series * reduced + 0.5f;
    let y = series * (reduced * reduced) + reduced + 1.0;
    return y * bitcast<f32>(u32(i32(exponent)+127) << 23u) + value * 0.0;
}
fn exact_sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exact_exp(-x)); }
fn exact_silu(x: f32) -> f32 { return x / (1.0 + exact_exp(-x)); }
