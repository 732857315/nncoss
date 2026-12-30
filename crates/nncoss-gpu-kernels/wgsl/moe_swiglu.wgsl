// include: exact_math.wgsl
// A single fused projection has [token][gate | up] rows.
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(64)
fn moe_swiglu(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = params[0];
    if (id.x < width) {
        let at = id.y * width * 2u + id.x;
        y[id.y * width + id.x] = exact_silu(gu[at]) * gu[at + width];
    }
}
