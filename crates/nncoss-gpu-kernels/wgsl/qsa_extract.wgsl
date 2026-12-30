// Take one contiguous field out of each projected row, without materialising it on the host.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(128)
fn qsa_extract(@builtin(global_invocation_id) tid: vec3<u32>) {
    let width = params[0];
    if (tid.x >= width) { return; }
    let row = tid.z * params[1] + tid.y;
    dst[row * width + tid.x] = src[row * params[2] + params[3] + tid.x];
}
