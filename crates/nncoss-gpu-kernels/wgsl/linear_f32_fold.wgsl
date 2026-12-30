// Match nncoss_core::linear::dot for the f32 members of a mixed-weight
// single-token job. Sixteen independent sums, folded in the order 8,4,2,1.
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;
var<workgroup> sums: array<f32,64>;

@compute @workgroup_size(64)
fn linear_f32_fold(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.x * 4u + (lane >> 4u);
    let width = p[0];
    let last = width & ~15u;
    let j = lane & 15u;
    let start = row * width;
    var acc = 0.0f;
    if (row < p[1]) {
        for (var col = j; col < last; col += 16u) {
            acc += x[col] * weights[start + col];
        }
    }
    sums[lane] = acc;
    workgroupBarrier();
    for (var step_size = 8u; step_size > 0u; step_size >>= 1u) {
        if (j < step_size) {
            sums[lane] += sums[lane + step_size];
        }
        workgroupBarrier();
    }
    if (j == 0u && row < p[1]) {
        var total = sums[lane];
        for (var col = last; col < width; col++) {
            total += x[col] * weights[start + col];
        }
        if (p[2] != 0u) { total += bias[row]; }
        y[row] = total;
    }
}
