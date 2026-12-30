// include: exact_math.wgsl
// 每线程处理一个 (token, value head)，门控的排列与 nn_deltanet_step 一致。
@group(0) @binding(0) var<storage, read> dn_b: array<f32>;
@group(0) @binding(1) var<storage, read> dn_a: array<f32>;
@group(0) @binding(2) var<storage, read> dn_neg: array<f32>;
@group(0) @binding(3) var<storage, read> dn_dt: array<f32>;
@group(0) @binding(4) var<storage, read_write> dn_out: array<f32>;
@group(0) @binding(5) var<storage, read> dn_params: array<u32>;

// 没有 shaderFloat64 的设备用两个 f32 保存高低位，避免直接计算
// log(1 + exp(x)) 时负区间的小量被吞掉。乘加顺序依赖 NoContraction。
fn dn_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let d = s - a;
    return vec2<f32>(s, (a - (s - d)) + (b - d));
}

fn dn_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = dn_sum(a.x, b.x);
    return dn_sum(s.x, (a.y + b.y) + s.y);
}

fn dn_hi(x: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(x) + 0x800u) & 0xfffff000u);
}

fn dn_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = a.x * b.x;
    let ah = dn_hi(a.x);
    let al = a.x - ah;
    let bh = dn_hi(b.x);
    let bl = b.x - bh;
    let err = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    return dn_sum(p, err + (a.x * b.y + a.y * b.x));
}

fn dn_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q = a.x / b.x;
    let r = dn_add(a, -dn_mul(vec2<f32>(q, 0.0), b));
    return dn_sum(q, r.x / b.x);
}

fn dn_softplus(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    if (x < -37.0) { return 0.0; }
    // softplus(x) = max(x,0) + 2 atanh(exp(-|x|) / (2 + exp(-|x|))).
    let one = vec2<f32>(1.0, 0.0);
    let n = round(-abs(x) * 1.4426950408889634);
    let ln2 = vec2<f32>(0.6931471824645996, -1.904654323148236e-9);
    let r = dn_add(vec2<f32>(-abs(x), 0.0), -dn_mul(vec2<f32>(n, 0.0), ln2));
    var t = one;
    for (var k = 14; k > 0; k -= 1) {
        t = dn_add(one, dn_div(dn_mul(t, r), vec2<f32>(f32(k), 0.0)));
    }
    var e = t * bitcast<f32>(u32(i32(n) + 127) << 23u);
    // CPU 的 1 + exp64(x) 在 x < 0 时量化到 2^-52。
    if (x < 0.0) {
        let units = e * 4503599627370496.0;
        if (units.x < 16777216.0) {
            let whole = floor(units.x);
            let frac = (units.x - whole) + units.y;
            e = vec2<f32>(whole + select(0.0, 1.0, frac > 0.5 ||
                (frac == 0.5 && (u32(whole) & 1u) != 0u)), 0.0) * 2.220446049250313e-16;
        } else {
            e.y = round(units.y) * 2.220446049250313e-16;
        }
    }
    let z = dn_div(e, dn_add(vec2<f32>(2.0, 0.0), e));
    let square = dn_mul(z, z);
    var series = vec2<f32>(0.0);
    for (var k = 29; k > 0; k -= 2) {
        series = dn_add(dn_div(one, vec2<f32>(f32(k), 0.0)), dn_mul(square, series));
    }
    return dn_add(vec2<f32>(max(x, 0.0), 0.0), dn_mul(z * 2.0, series)).x;
}

@compute @workgroup_size(64)
fn dn_gates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= dn_params[0]) { return; }
    let h = i % dn_params[1];
    let g = dn_neg[h] * dn_softplus(dn_a[i] + dn_dt[h]);
    dn_out[2u * i] = exact_sigmoid(dn_b[i]);
    dn_out[2u * i + 1u] = exact_exp(g);
}
