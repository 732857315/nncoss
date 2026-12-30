// include: exact_math.wgsl
// 每线程处理一个 (token, value head)，门控的排列与 nn_deltanet_step 一致。
@group(0) @binding(0) var<storage, read> dn_b: array<f32>;
@group(0) @binding(1) var<storage, read> dn_a: array<f32>;
@group(0) @binding(2) var<storage, read> dn_neg: array<f32>;
@group(0) @binding(3) var<storage, read> dn_dt: array<f32>;
@group(0) @binding(4) var<storage, read_write> dn_out: array<f32>;
@group(0) @binding(5) var<storage, read> dn_params: array<u32>;

// nncoss_core::math::softplus/exp64/ln64。进入多项式的有限输入限于 [-37,20]，
// 故 2^n 均可用正规 f32 的指数位精确构造，无需 64 位整数或跨宽度位转换。
fn dn_power(n: i32) -> f64 {
    return f64(bitcast<f32>(u32(n + 127) << 23u));
}

fn dn_softplus(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    if (x < -37.0) { return 0.0; }
    let one = f64(1.0);
    let ln_hi = f64(0.6931471803691238);
    let ln_lo = f64(1.9082149292705877e-10);
    let steps = round(f64(x) / f64(0.6931471805599453));
    let r = (f64(x) - steps * ln_hi) - steps * ln_lo;
    var series = one;
    for (var k = 14; k > 0; k -= 1) {
        series = one + series * r / f64(k);
    }
    let value = one + series * dn_power(i32(steps));
    // 取近似指数后在 f64 上校正尾数边界，避免 value 转成 f32 时跨过 2 的幂。
    var n = i32(bitcast<u32>(f32(value)) >> 23u) - 127;
    var m = value * dn_power(-n);
    if (m < one) {
        m *= f64(2.0);
        n -= 1;
    }
    if (m > f64(1.4142135623730951)) {
        m *= f64(0.5);
        n += 1;
    }
    let ratio = (m - one) / (m + one);
    let square = ratio * ratio;
    series = f64(0.0);
    for (var k = 29; k > 0; k -= 2) {
        series = one / f64(k) + square * series;
    }
    return f32(f64(n) * ln_hi + (f64(2.0) * ratio * series + f64(n) * ln_lo));
}

@compute @workgroup_size(64)
fn dn_gates_f64(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dn_params[0]) { return; }
    let h = i % dn_params[1];
    let g = dn_neg[h] * dn_softplus(dn_a[i] + dn_dt[h]);
    dn_out[2u * i] = exact_sigmoid(dn_b[i]);
    dn_out[2u * i + 1u] = exact_exp(g);
}
