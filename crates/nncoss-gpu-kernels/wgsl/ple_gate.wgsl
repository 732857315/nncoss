// include: exact_math.wgsl
// 每个工作组处理一个 token 的一条残差流，乘法并行、点积按列序累加。
@group(0) @binding(0) var<storage, read> keys: array<f32>;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;
var<workgroup> products: array<f32, 4096>;

@compute @workgroup_size(64)
fn ple_gate(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = params[0];
    let base = (group.y * params[1] + group.x) * width;
    for (var c = lane; c < width; c += 64u) {
        products[c] = keys[base + c] * queries[base + c];
    }
    workgroupBarrier();
    if (lane == 0u) {
        var dot_sum = 0.0;
        for (var c = 0u; c < width; c += 1u) {
            dot_sum += products[c];
        }
        let g = dot_sum * bitcast<f32>(params[2]);
        let direction = select(select(0.0, -1.0, g < 0.0), 1.0, g > 0.0);
        products[0] = exact_sigmoid(sqrt(max(abs(g), 1.0e-6)) * direction);
    }
    workgroupBarrier();
    let gate = products[0];
    for (var c = lane; c < width; c += 64u) {
        output[base + c] = gate * values[group.y * width + c];
    }
}
