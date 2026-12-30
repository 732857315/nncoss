// One invocation per query and *complete* causal group. Keep the host's
// dimension-then-head accumulation order, including ReLU before summation.
@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_rank(@builtin(global_invocation_id) tid: vec3<u32>) {
    let groups = (params[0] + tid.y + 1u) / params[1];
    if (tid.x >= groups || groups <= params[2]) { return; }
    let heads = params[3];
    let d = params[4];
    var sum = 0.0;
    for (var h = 0u; h < heads; h++) {
        let base = (tid.y * heads + h) * d;
        var product = 0.0;
        for (var i = 0u; i < d; i++) {
            product += queries[base + i] * keys[tid.x * d + i];
        }
        if (product > 0.0) { sum += product; }
    }
    scores[tid.y * params[5] + tid.x] = sum * bitcast<f32>(params[6]);
}
