// include: exact_math.wgsl
@group(0) @binding(0) var<storage, read> normed: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

@compute @workgroup_size(128)
fn hc_mix(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 128u * 65535u;
    if (i >= p[0]) { return; }
    let h = p[1];
    let hc = p[2];
    var sum = 0.0f;
    for (var s = 0u; s < hc; s++) {
        let at = ((i / h) * hc + s) * h + i % h;
        sum += exact_sigmoid(up[at]) * normed[at];
    }
    out[i] = sum * bitcast<f32>(p[3]);
}
