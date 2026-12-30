// include: exact_math.wgsl
// Parallelise exp, but sum the exponentials in selection order.
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> weights: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

var<workgroup> peaks: array<f32, 128>;
var<workgroup> inv: f32;

@compute @workgroup_size(128)
fn qsa_softmax(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let seen = params[0] + wg.z + 1u;
    let count = min(seen, params[2] + (seen % params[1]));
    let offset = (wg.z * params[4] + wg.y) * params[3];
    var peak = bitcast<f32>(0xff800000u);
    for (var i = lane; i < count; i += 128u) {
        let value = scores[offset + i];
        if (value > peak) { peak = value; }
    }
    peaks[lane] = peak;
    workgroupBarrier();
    if (lane == 0u) {
        for (var i = 1u; i < 128u; i++) {
            if (peaks[i] > peak) { peak = peaks[i]; }
        }
        peaks[0] = peak;
    }
    workgroupBarrier();
    for (var i = lane; i < count; i += 128u) {
        weights[offset + i] = exact_exp(scores[offset + i] - peaks[0]);
    }
    storageBarrier();
    if (lane == 0u) {
        var denominator = 0.0;
        for (var i = 0u; i < count; i++) {
            denominator += weights[offset + i];
        }
        inv = 1.0 / denominator;
    }
    workgroupBarrier();
    for (var i = lane; i < count; i += 128u) {
        weights[offset + i] *= inv;
    }
}
