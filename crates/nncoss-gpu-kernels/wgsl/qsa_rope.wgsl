// Half-split RoPE. The table starts on a compression boundary so a group
// completed by the next prefill chunk rotates at the group's first position.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> angles: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_rope(@builtin(global_invocation_id) tid: vec3<u32>) {
    let d = params[0];
    let half_dim = params[2] / 2u;
    let col = tid.x;
    if (col >= d) { return; }
    let row = (tid.z * params[1] + tid.y) * d;
    let pair = (tid.z * params[3] + params[4]) * params[2] + col;
    if (col < half_dim) {
        let a = src[row + col];
        let b = src[row + col + half_dim];
        let c = angles[pair];
        let s = angles[pair + half_dim];
        dst[row + col] = a * c - b * s;
        dst[row + col + half_dim] = b * c + a * s;
    } else if (col >= params[2]) {
        dst[row + col] = src[row + col];
    }
}
