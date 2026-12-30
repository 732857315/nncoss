// One row is shared by eight lanes. Their partials are pure i32 so the
// reduction order cannot change any float rounding. One lane consumes the
// successive 256-element K-blocks in source order, as in nn_matvec_q4k.
@group(0) @binding(0) var<storage, read> pages: array<u32>;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
@group(0) @binding(2) var<storage, read> bsums: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> permutation: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_rows: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;

var<workgroup> partials: array<vec2<i32>, 64>;

// include: dot4.wgsl

@compute @workgroup_size(64)
fn moe_grouped_k(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let rows = params[0];
    let blocks = params[1];
    let block_words = params[2];
    let task = params[5] + group.y;
    let page = permutation[params[6] * 3u + task] - params[7];
    let down = params[8] != 0u;
    let src = select(permutation[task], group.y, down);
    let dst = select(group.y, task, down);
    let row = group.x * 8u + (lane >> 3u);
    let sub = lane & 7u;
    let index = sub & 3u;
    let shift = index * 8u;
    let is_five = block_words == 44u;
    let page_base = page * params[3] + params[4];
    var total = 0.0;
    for (var b = 0u; b < blocks; b++) {
        let wb = page_base + (row * blocks + b) * block_words;
        let xb = src * blocks + b;
        // Q4_K and Q5_K have the same 12 bytes of packed scales/minima.
        let lo = pages[wb + 1u] >> shift;
        let mn = pages[wb + 2u] >> shift;
        let hi = pages[wb + 3u] >> shift;
        let scale = select(lo & 63u, (hi & 15u) | ((lo >> 2u) & 48u), sub >= 4u);
        let minimum = select(mn & 63u, ((hi >> 4u) & 15u) | ((mn >> 2u) & 48u), sub >= 4u);
        let codes = wb + select(4u, 12u, is_five) + (sub >> 1u) * 8u;
        var dot = 0i;
        for (var i = 0u; i < 8u; i++) {
            var q = (pages[codes + i] >> (4u * (sub & 1u))) & 0x0f0f0f0fu;
            if (is_five) {
                q |= ((pages[wb + 4u + i] >> sub) & 0x01010101u) << 4u;
            }
            dot += dot4(q, qs[xb * 64u + sub * 8u + i]);
        }
        let sums = bsums[xb * 8u + sub];
        let bs = (bitcast<i32>(sums << 16u) >> 16u) + (bitcast<i32>(sums) >> 16u);
        partials[lane] = vec2<i32>(i32(scale) * dot, i32(minimum) * bs);
        workgroupBarrier();
        if (sub == 0u) {
            var pair = vec2<i32>(0);
            for (var j = 0u; j < 8u; j++) {
                pair += partials[lane + j];
            }
            let d = unpack2x16float(pages[wb]);
            total += scales[xb] * (d.x * f32(pair.x) - d.y * f32(pair.y));
        }
        workgroupBarrier();
    }
    // Both dimensions of an eligible expert are multiples of 256.
    if (sub == 0u) {
        out_rows[dst * rows + row] = total + 0.0;
    }
}
