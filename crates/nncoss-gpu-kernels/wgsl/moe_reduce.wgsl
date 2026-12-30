// include: exact_math.wgsl
// Rows arrive grouped by expert. Decode reduces in router rank order, while
// batch prefill uses ascending expert ID, matching the CPU's accumulation.
@group(0) @binding(0) var<storage, read> expert_rows: array<f32>;
@group(0) @binding(1) var<storage, read> routes: array<f32>;
@group(0) @binding(2) var<storage, read> permutation: array<u32>;
@group(0) @binding(3) var<storage, read> shared_values: array<f32>;
@group(0) @binding(4) var<storage, read> shared_logits: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;

@compute @workgroup_size(64)
fn moe_reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = params[0];
    let k = params[1];
    let slots = params[2];
    if (id.x >= h) {
        return;
    }
    let at = id.y * h + id.x;
    var sum = 0.0;
    for (var i = 0u; i < k; i++) {
        let dst = id.y * k + i;
        let src = permutation[slots + dst];
        let rank = permutation[2u * slots + dst];
        sum += routes[slots + rank] * expert_rows[src * h + id.x];
    }
    if (params[3] != 0u) {
        sum += exact_sigmoid(shared_logits[id.y]) * shared_values[at];
    }
    y[at] = sum;
}
