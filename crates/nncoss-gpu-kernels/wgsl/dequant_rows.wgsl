// 连续拼接的 GGML 行，保持原始块格式。每线程输出一列。
// params = [ggml_type, 元素数, 额外缩放系数位模式, 每排线程数]。
@group(0) @binding(0) var<storage, read> packed_rows: array<u32>;
@group(0) @binding(1) var<storage, read_write> decoded_rows: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

fn octet(at: u32) -> u32 {
    return (packed_rows[at >> 2u] >> ((at & 3u) * 8u)) & 255u;
}

// 块首均有 2 字节对齐，含 Q5_0 的 22 字节块。
fn half_at(at: u32) -> f32 {
    let h = (packed_rows[at >> 2u] >> ((at & 2u) * 8u)) & 65535u;
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 31u;
    let m = h & 1023u;
    if (e == 0u) {
        return bitcast<f32>(s | bitcast<u32>(f32(m) * bitcast<f32>(0x33800000u)));
    }
    if (e == 31u) {
        return bitcast<f32>(s | 0x7f800000u | (m << 13u) | select(0u, 0x400000u, m != 0u));
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn dequant_k(i: u32, five: bool) -> f32 {
    let block_at = (i >> 8u) * select(144u, 176u, five);
    let group = (i >> 5u) & 7u;
    let column = i & 31u;
    let sc = block_at + 4u;
    var d: u32;
    var m: u32;
    if (group < 4u) {
        d = octet(sc + group) & 63u;
        m = octet(sc + group + 4u) & 63u;
    } else {
        let part = octet(sc + group + 4u);
        d = (part & 15u) | ((octet(sc + group - 4u) >> 6u) << 4u);
        m = (part >> 4u) | ((octet(sc + group) >> 6u) << 4u);
    }
    let bytes = block_at + select(16u, 48u, five) + (group >> 1u) * 32u;
    var code = (octet(bytes + column) >> ((group & 1u) * 4u)) & 15u;
    if (five) {
        code |= ((octet(block_at + 16u + column) >> group) & 1u) << 4u;
    }
    return (half_at(block_at) * f32(d)) * f32(code) - half_at(block_at + 2u) * f32(m);
}

fn dequant_element(i: u32, kind: u32) -> f32 {
    if (kind == 0u) { return bitcast<f32>(packed_rows[i]); }
    if (kind == 1u) { return half_at(i * 2u); }
    if (kind == 30u) {
        return bitcast<f32>((packed_rows[i >> 1u] << ((1u - (i & 1u)) * 16u)) & 0xffff0000u);
    }
    if (kind == 12u || kind == 13u) { return dequant_k(i, kind == 13u); }
    let col = i & 31u;
    if (kind == 8u) {
        let block_at = (i >> 5u) * 34u;
        let b = octet(block_at + 2u + col);
        return f32(i32(b ^ 128u) - 128) * half_at(block_at);
    }
    let five = kind == 6u;
    let block_at = (i >> 5u) * select(18u, 22u, five);
    let bits = octet(block_at + select(2u, 6u, five) + (col & 15u));
    var code = (bits >> ((col >> 4u) * 4u)) & 15u;
    if (five) {
        let high = octet(block_at + 2u + (col >> 3u));
        code |= ((high >> (col & 7u)) & 1u) << 4u;
    }
    return f32(i32(code) - select(8, 16, five)) * half_at(block_at);
}

@compute @workgroup_size(64)
fn dequant_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * params[3] + id.x;
    if (i < params[1]) {
        decoded_rows[i] = dequant_element(i, params[0]) * bitcast<f32>(params[2]);
    }
}
