// include: exact_math.wgsl
// A workgroup handles one router row. Sum in expert order, just like the host.
// Route IDs precede weights so the host scheduler reads only the IDs.
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> routes: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

var<workgroup> prob: array<f32, 1024>;
var<workgroup> maxima: array<f32, 64>;
var<workgroup> winners: array<u32, 64>;
var<workgroup> scale: f32;

@compute @workgroup_size(64)
fn moe_route(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let experts = params[0];
    let k = params[1];
    let slots = params[2];
    let row = group.x;
    let start = row * k;
    var peak = -3.402823466e38;
    for (var i = lane; i < experts; i += 64u) {
        peak = max(peak, logits[row * experts + i]);
    }
    maxima[lane] = peak;
    workgroupBarrier();
    if (lane == 0u) {
        for (var i = 1u; i < 64u; i++) {
            peak = max(peak, maxima[i]);
        }
        maxima[0] = peak;
    }
    workgroupBarrier();
    for (var i = lane; i < experts; i += 64u) {
        prob[i] = exact_exp(logits[row * experts + i] - maxima[0]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        var denom = 0.0;
        for (var i = 0u; i < experts; i++) {
            denom += prob[i];
        }
        scale = 1.0 / denom;
    }
    workgroupBarrier();
    for (var i = lane; i < experts; i += 64u) {
        prob[i] *= scale;
    }
    workgroupBarrier();

    var top_sum = 0.0;
    for (var rank = 0u; rank < k; rank++) {
        var best = -1.0;
        var id = experts;
        for (var i = lane; i < experts; i += 64u) {
            if (prob[i] > best) {
                best = prob[i];
                id = i;
            }
        }
        maxima[lane] = best;
        winners[lane] = id;
        workgroupBarrier();
        if (lane == 0u) {
            for (var i = 1u; i < 64u; i++) {
                if (maxima[i] > best || (maxima[i] == best && winners[i] < id)) {
                    best = maxima[i];
                    id = winners[i];
                }
            }
            routes[start + rank] = f32(id);
            routes[slots + start + rank] = best;
            top_sum += best;
            if (id < experts) {
                prob[id] = -1.0;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && params[3] != 0u && top_sum > 0.0) {
        let inv = 1.0 / top_sum;
        for (var i = 0u; i < k; i++) {
            routes[slots + start + i] *= inv;
        }
    }
}
