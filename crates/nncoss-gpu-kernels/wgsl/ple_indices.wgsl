// 计算 N-gram 哈希和带符号 rem_euclid。vec2<u32> 按低、高位保存 i64。
// 参数 = [总头数, 各阶头数, 最高阶数, EOS, 乘数低高位..., 各头词表大小..., 各头偏移...]。
@group(0) @binding(0) var<storage, read> history: array<u32>;
@group(0) @binding(1) var<storage, read_write> rows: array<u32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

fn multiply64(x: u32, y: vec2<u32>) -> vec2<u32> {
    let a = x & 65535u;
    let b = x >> 16u;
    let c = y.x & 65535u;
    let d = y.x >> 16u;
    let sum = ((a * c) >> 16u) + ((a * d) & 65535u) + ((b * c) & 65535u);
    let hi = b * d + ((a * d) >> 16u) + ((b * c) >> 16u) + (sum >> 16u) + x * y.y;
    return vec2<u32>(x * y.x, hi);
}

fn euclidean_mod(x: vec2<u32>, divisor: u32) -> u32 {
    let negative = (x.y >> 31u) != 0u;
    var lo = x.x;
    var hi = x.y;
    if (negative) {
        lo = ~lo + 1u;
        hi = ~hi + select(0u, 1u, lo == 0u);
    }
    var r = hi % divisor;
    for (var bit = 0u; bit < 32u; bit += 1u) {
        let next = (r << 1u) | (lo >> 31u);
        r = select(next, next - divisor, next >= divisor || r >= 0x80000000u);
        lo <<= 1u;
    }
    return select(r, divisor - r, negative && r != 0u);
}

@compute @workgroup_size(64)
fn ple_indices(@builtin(global_invocation_id) id: vec3<u32>) {
    let head = id.x;
    let heads = params[0];
    if (head >= heads) { return; }
    let n = head / params[1] + 2u;
    let end = id.y + params[2] - 1u;
    let eos = params[3];
    var mixed = vec2<u32>(0u);
    var past_eos = false;
    for (var shift = 0u; shift < n; shift += 1u) {
        let token = select(history[end - shift], eos, past_eos);
        let offset = 4u + 2u * shift;
        mixed ^= multiply64(token, vec2<u32>(params[offset], params[offset + 1u]));
        past_eos = past_eos || (shift != 0u && token == eos);
    }
    let at = 4u + 2u * params[2] + head;
    rows[id.y * heads + head] = euclidean_mod(mixed, params[at]) + params[at + heads];
}
