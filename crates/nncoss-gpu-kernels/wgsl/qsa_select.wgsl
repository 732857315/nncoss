// One workgroup per query. Group scores are nonnegative. Ranking by their
// float bits and then by ID reproduces total_cmp + increasing group number.
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read_write> positions: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

var<workgroup> ranked: array<vec2<u32>, 1024>;

fn precedes(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.x > b.x) || (a.x == b.x && a.y < b.y);
}

fn entry(base: u32, id: u32, count: u32) -> vec2<u32> {
    if (id >= count) { return vec2<u32>(0u, 0xffffffffu); }
    return vec2<u32>(bitcast<u32>(scores[base + id]), id);
}

@compute @workgroup_size(128)
fn qsa_select(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let count = params[0] + wg.x + 1u;
    let ratio = params[1];
    let k = params[2];
    let groups = count / ratio;
    let base = wg.x * params[3];
    let dst = wg.x * params[4];
    if (groups <= k) {
        for (var p = lane; p < count; p += 128u) {
            positions[dst + p] = p;
        }
        return;
    }

    // The trailing incomplete block participates unconditionally.
    for (var i = lane; i < count % ratio; i += 128u) {
        positions[dst + k * ratio + i] = groups * ratio + i;
    }

    if (k > 512u) {
        // Generic budgets beyond half the merge tile: rank each candidate
        // independently. Ties have unique ranks, so writing is race free.
        for (var id = lane; id < groups; id += 128u) {
            let a = entry(base, id, groups);
            var rank = 0u;
            for (var j = 0u; j < groups && rank < k; j++) {
                if (precedes(entry(base, j, groups), a)) { rank++; }
            }
            if (rank < k) {
                for (var j = 0u; j < ratio; j++) {
                    positions[dst + rank * ratio + j] = id * ratio + j;
                }
            }
        }
        return;
    }

    // Keep the best 512 between tiles. Fill unused slots with sentinels
    // that sort after real zeros, even when every dot product is negative.
    for (var i = lane; i < 512u; i += 128u) {
        ranked[i] = entry(base, i, groups);
    }
    var block = 512u;
    loop {
        for (var i = lane; i < 512u; i += 128u) {
            ranked[512u + i] = entry(base, block + i, groups);
        }
        workgroupBarrier();
        for (var width = 2u; width <= 1024u; width *= 2u) {
            for (var step = width / 2u; step > 0u; step /= 2u) {
                for (var pair = lane; pair < 512u; pair += 128u) {
                    let a = 2u * pair - (pair & (step - 1u));
                    let b = a + step;
                    let l = ranked[a];
                    let r = ranked[b];
                    let descending = (a & width) == 0u;
                    if (select(precedes(l, r), precedes(r, l), descending)) {
                        ranked[a] = r;
                        ranked[b] = l;
                    }
                }
                workgroupBarrier();
            }
        }
        block += 512u;
        if (block >= groups) { break; }
    }
    for (var p = lane; p < k * ratio; p += 128u) {
        positions[dst + p] = ranked[p / ratio].y * ratio + p % ratio;
    }
}
