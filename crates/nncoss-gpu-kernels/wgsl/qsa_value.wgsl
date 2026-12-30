// include: exact_math.wgsl
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> query_and_gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
@group(0) @binding(5) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_value(@builtin(global_invocation_id) tid: vec3<u32>) {
    let seen = params[0] + tid.z + 1u;
    let count = min(seen, params[2] + (seen % params[1]));
    let stride = params[3];
    let heads = params[4];
    let kv_heads = params[5];
    let d = params[6];
    if (tid.x >= d) { return; }
    let row = tid.z * heads + tid.y;
    let col = tid.y / (heads / kv_heads) * d + tid.x;
    var sum = 0.0;
    for (var i = 0u; i < count; i++) {
        var pos = i;
        if (params[7] != 0u) { pos = positions[tid.z * stride + i]; }
        sum += weights[row * stride + i] * values[pos * kv_heads * d + col];
    }
    let gate = query_and_gate[(2u * row + 1u) * d + tid.x];
    dst[row * d + tid.x] = sum * exact_sigmoid(gate);
}
