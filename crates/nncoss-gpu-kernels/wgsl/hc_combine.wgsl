// include: exact_math.wgsl
@group(0) @binding(0) var<storage, read> residual: array<f32>;
@group(0) @binding(1) var<storage, read> sub: array<f32>;
@group(0) @binding(2) var<storage, read> inject: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

@compute @workgroup_size(128)
fn hc_combine(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 128u * 65535u;
    if (i >= p[0]) { return; }
    let h = p[1];
    let hc = p[2];
    let scale = 2.0 * exact_sigmoid(inject[i / h] * bitcast<f32>(p[3]));
    out[i] = residual[i] + sub[(i / (h * hc)) * h + i % h] * scale;
}
