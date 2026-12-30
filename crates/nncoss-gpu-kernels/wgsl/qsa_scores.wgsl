@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_scores(@builtin(global_invocation_id) tid: vec3<u32>) {
    let seen = params[0] + tid.z + 1u;
    let count = min(seen, params[2] + (seen % params[1]));
    if (tid.x >= count) { return; }
    let stride = params[3];
    let heads = params[4];
    let kv_heads = params[5];
    let d = params[6];
    var pos = tid.x;
    if (params[7] != 0u) { pos = positions[tid.z * stride + tid.x]; }
    let row = tid.z * heads + tid.y;
    let base = (pos * kv_heads + tid.y / (heads / kv_heads)) * d;
    var sum = 0.0;
    for (var i = 0u; i < d; i++) {
        sum += queries[row * d + i] * keys[base + i];
    }
    scores[row * stride + tid.x] = sum * bitcast<f32>(params[8]);
}
