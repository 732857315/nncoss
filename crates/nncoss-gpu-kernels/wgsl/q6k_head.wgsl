// include: dot4.wgsl
// 单 token 的大词表 Q6_K 输出投影。每组 16 个 256 列超块，每块 8 线程。
// 只并行规约整数点积，浮点乘法及各超块的累加顺序与 dot_row_q8k_scalar 一致。
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
@group(0) @binding(2) var<storage, read> bsums: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read> params: array<u32>;
var<workgroup> partials: array<i32, 128>;
var<workgroup> terms: array<f32, 16>;

// 原始块长 210 字节，奇数块从 u32 的高两字节开始。
// 最后一个调用读 scales[12..16]，额外访问的字位于该块尾部的 f16 处。
fn q6_word(offset: u32) -> u32 {
    let i = offset >> 2u;
    let word = weights[i];
    return select(word, (word >> 16u) | (weights[i + 1u] << 16u), (offset & 2u) != 0u);
}

// 每线程在一个 128 元素半块内处理四片各 4 个元素。
// 低半字节与高半字节共用 ql，每组 4 个 6 位码均小于 64，可直接送入有符号点积。
fn q6_part(base: u32, act: u32, lane: u32, part: u32) -> i32 {
    let col = 4u * lane;
    let left = q6_word(base + part * 64u + col);
    let right = q6_word(base + part * 64u + col + 32u);
    let high = q6_word(base + 128u + part * 32u + col);
    let low_mask = 0x0f0f0f0fu;
    let high_mask = 0x30303030u;
    let q0 = (left & low_mask) | ((high << 4u) & high_mask);
    let q1 = (right & low_mask) | ((high << 2u) & high_mask);
    let q2 = ((left >> 4u) & low_mask) | (high & high_mask);
    let q3 = ((right >> 4u) & low_mask) | ((high >> 2u) & high_mask);
    let at = act + part * 32u + lane;
    let shift = (lane >> 2u) * 8u;
    let sc = base + 192u + part * 8u;
    let first = bitcast<i32>(q6_word(sc));
    let second = bitcast<i32>(q6_word(sc + 4u));
    return extractBits(first, shift, 8u) * dot4(q0, qs[at])
        + extractBits(first, shift + 16u, 8u) * dot4(q1, qs[at + 8u])
        + extractBits(second, shift, 8u) * dot4(q2, qs[at + 16u])
        + extractBits(second, shift + 16u, 8u) * dot4(q3, qs[at + 24u]);
}

@compute @workgroup_size(128)
fn q6k_head(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let rows = params[0];
    let blocks = params[1];
    let rows_per_group = 16u / blocks;
    let first_row = (group.x + group.y * params[3]) * rows_per_group;
    let valid = min(rows - min(rows, first_row), rows_per_group);
    let blk = lane >> 3u;
    let j = lane & 7u;
    if (blk < valid * blocks) {
        let b = blk % blocks;
        let base = (first_row * blocks + blk) * 210u;
        let dot_sum = q6_part(base, b * 64u, j, 0u) + q6_part(base, b * 64u, j, 1u);
        // 每线程负责一对 16 元素小组的零点修正，共 16 个 scale。
        let packed = bitcast<i32>(q6_word(base + 192u + 4u * (j >> 1u)));
        let shift = (j & 1u) * 16u;
        let sums = bitcast<i32>(bsums[b * 8u + j]);
        let correction = extractBits(packed, shift, 8u) * extractBits(sums, 0u, 16u)
            + extractBits(packed, shift + 8u, 8u) * extractBits(sums, 16u, 16u);
        partials[lane] = dot_sum - correction * 32;
    }
    workgroupBarrier();
    if (lane < valid * blocks) {
        let p = lane * 8u;
        let dot_sum = (partials[p] + partials[p + 1u]) + (partials[p + 2u] + partials[p + 3u])
            + (partials[p + 4u] + partials[p + 5u]) + (partials[p + 6u] + partials[p + 7u]);
        let d_byte = (first_row * blocks + lane) * 210u + 208u;
        let factors = unpack2x16float(weights[d_byte >> 2u]);
        let d = select(factors.x, factors.y, (d_byte & 2u) != 0u);
        terms[lane] = scales[lane % blocks] * (d * f32(dot_sum));
    }
    workgroupBarrier();
    if (lane < valid) {
        var total = 0.0;
        for (var b = 0u; b < blocks; b += 1u) {
            total += terms[lane * blocks + b];
        }
        let row = first_row + lane;
        var extra = 0.0;
        if (params[2] != 0u) { extra = bias[row]; }
        output[row] = total + extra;
    }
}
