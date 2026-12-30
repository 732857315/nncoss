// nncoss-core::math::sin_cos64, with the same split half-pi constants.
@group(0) @binding(0) var<storage, read> freq: array<f64>;
@group(0) @binding(1) var<storage, read_write> angles: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn qsa_angles(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let half_dim = p[1];
    if (i >= p[2] * half_dim) { return; }
    let pos = p[0] + i / half_dim;
    let j = i % half_dim;
    let v = f64(pos) * freq[j];
    let index = 2u * (i / half_dim) * half_dim + j;
    if (abs(v) > f64(1000000.0)) {
        angles[index] = bitcast<f32>(0x7fc00000u);
        angles[index + half_dim] = bitcast<f32>(0x7fc00000u);
        return;
    }
    let q = round(v * f64(0.6366197723675814));
    let r = (v - q * f64(1.5707963267341256)) - q * f64(6.077100506506192e-11);
    let sq = r * r;
    var s = f64(0.0);
    var c = f64(0.0);
    for (var k = 18; k >= 2; k -= 2) {
        s = f64(1.0) - sq * s / f64(k * (k + 1));
    }
    s *= r;
    for (var k = 20; k >= 2; k -= 2) {
        c = f64(1.0) - sq * c / f64(k * (k - 1));
    }
    switch (i32(q) & 3) {
        case 0: { angles[index] = f32(c); angles[index + half_dim] = f32(s); }
        case 1: { angles[index] = -f32(s); angles[index + half_dim] = f32(c); }
        case 2: { angles[index] = -f32(c); angles[index + half_dim] = -f32(s); }
        default: { angles[index] = f32(s); angles[index + half_dim] = -f32(c); }
    }
}
