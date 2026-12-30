// include: dot4.wgsl
// 8 output channels by 8 tokens. Reuse a tile of both matrices for each
// 256-element block. Odd pitches keep neighboring rows off the same bank.
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
@group(0) @binding(2) var<storage, read> bsums: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;

var<workgroup> w: array<u32,360>;
var<workgroup> x: array<u32,520>;
var<workgroup> sums: array<i32,72>;

@compute @workgroup_size(64)
fn kquant_batch(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let rows = params[0];
    let blocks = params[1];
    let tokens = params[3];
    let words = params[4];
    let five = words == 44u;
    let channel = lane & 7u;
    let batch = lane >> 3u;
    let row = group.x * 8u + channel;
    let token = group.y * 8u + batch;
    let wi = channel * 45u;
    let xi = batch * 65u;
    var total = 0.0f;
    for (var b = 0u; b < blocks; b++) {
        for (var j = lane; j < 8u * words; j += 64u) {
            let r = j / words;
            let offset = j % words;
            let src = min(group.x * 8u + r, rows - 1u);
            w[45u * r + offset] = weights[(src * blocks + b) * words + offset];
        }
        for (var j = 0u; j < 8u; j++) {
            let t = min(group.y * 8u + j, tokens - 1u);
            x[65u * j + lane] = qs[(t * blocks + b) * 64u + lane];
        }
        let blk = min(token, tokens - 1u) * blocks + b;
        let packed = bsums[blk * 8u + channel];
        sums[batch * 9u + channel] = (bitcast<i32>(packed << 16u) >> 16u) + (bitcast<i32>(packed) >> 16u);
        workgroupBarrier();
        let d = unpack2x16float(w[wi]);
        let a0 = w[wi + 1u];
        let a1 = w[wi + 2u];
        let a2 = w[wi + 3u];
        let sc_hi = (a2 & 0x0f0f0f0fu) | ((a0 >> 2u) & 0x30303030u);
        let mn_hi = ((a2 >> 4u) & 0x0f0f0f0fu) | ((a1 >> 2u) & 0x30303030u);
        var acc = 0i;
        var correction = 0i;
        for (var g = 0u; g < 4u; g++) {
            var low = 0i;
            var high = 0i;
            let base = wi + select(4u, 12u, five) + 8u * g;
            let off = xi + 16u * g;
            for (var k = 0u; k < 8u; k++) {
                let pair = w[base + k];
                var q0 = pair & 0x0f0f0f0fu;
                var q1 = (pair >> 4u) & 0x0f0f0f0fu;
                if (five) {
                    let h = w[wi + 4u + k] >> (2u * g);
                    q0 |= (h & 0x01010101u) << 4u;
                    q1 |= (h & 0x02020202u) << 3u;
                }
                low += dot4(q0, x[off + k]);
                high += dot4(q1, x[off + k + 8u]);
            }
            let shift = (g & 1u) * 16u;
            let sc = select(a0, sc_hi, g >= 2u) >> shift;
            let mn = select(a1, mn_hi, g >= 2u) >> shift;
            acc += low * i32(sc & 63u) + high * i32((sc >> 8u) & 63u);
            let j = batch * 9u + 2u * g;
            correction += sums[j] * i32(mn & 63u) + sums[j + 1u] * i32((mn >> 8u) & 63u);
        }
        total += scales[blk] * (d.x * f32(acc) - d.y * f32(correction));
        workgroupBarrier();
    }
    if (row < rows && token < tokens) {
        var addend = 0.0f;
        if (params[2] != 0u) { addend = bias[row]; }
        result[token * rows + row] = total + addend;
    }
}
