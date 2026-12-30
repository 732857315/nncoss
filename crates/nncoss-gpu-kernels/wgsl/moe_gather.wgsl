// Gather the tokens for one expert without downloading the hidden states.
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> permutation: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(64)
fn moe_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = params[0];
    if (id.x < h) {
        let token = permutation[params[1] + id.y];
        y[id.y * h + id.x] = x[token * h + id.x];
    }
}
