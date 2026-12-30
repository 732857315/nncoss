// The source starts at the previous incomplete block, if any.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_mean(@builtin(global_invocation_id) tid: vec3<u32>) {
    let d = params[0];
    let ratio = params[1];
    if (tid.x >= d) { return; }
    var sum = 0.0;
    let start = tid.y * ratio;
    for (var j = 0u; j < ratio; j++) {
        sum += src[(start + j) * d + tid.x];
    }
    dst[tid.y * d + tid.x] = sum * bitcast<f32>(params[2]);
}
