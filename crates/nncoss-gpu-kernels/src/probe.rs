//! 核对设备行为的内核：nncoss-gpu 的测试把结果与 CPU 逐位比较。

use crate::gpu::{
    F32Buffer, U32Buffer, from_bits, lane, local_id, sqrt, subgroup_size, subgroup_sum, thread_id,
    to_bits, unpack_half,
};
use crate::math::{exp, f32_to_f16, max, round_away, silu};

/// 每个输入的 12 个结果，顺序见 nncoss-gpu 的 `probe_math` 测试。每组 64 个线程。
/// 缓冲区：0 a，1 b，2 输出（每个输入 12 个 f32），3 参数 [个数]（u32）。
#[unsafe(no_mangle)]
pub extern "C" fn probe_math() {
    let (a, b, out, params) = (
        F32Buffer::<0>,
        F32Buffer::<1>,
        F32Buffer::<2>,
        U32Buffer::<3>,
    );
    let index = thread_id(0);
    if index >= params.get(0) {
        return;
    }
    let (x, y) = (a.get(index), b.get(index));
    let base = index * 12;
    out.set(base, x / y);
    out.set(base + 1, sqrt(from_bits(to_bits(x) & 0x7fff_ffff)));
    out.set(base + 2, 1.0 / x);
    out.set(base + 3, exp(x));
    out.set(base + 4, silu(x));
    out.set(base + 5, round_away(x));
    out.set(base + 6, from_bits(f32_to_f16(x)));
    out.set(base + 7, unpack_half::<0>(to_bits(x)));
    out.set(base + 8, unpack_half::<1>(to_bits(x)));
    out.set(base + 9, 127.0 / x);
    out.set(base + 10, x * y + x);
    out.set(base + 11, max(x, y));
}

/// 每个线程写 [子组内编号, 子组大小, 子组内编号之和, 组内编号]。每组 64 个线程。
/// 缓冲区：0 输出（u32）。
#[unsafe(no_mangle)]
pub extern "C" fn probe_subgroup() {
    let out = U32Buffer::<0>;
    let index = thread_id(0);
    let own = lane();
    out.set(index * 4, own);
    out.set(index * 4 + 1, subgroup_size());
    out.set(index * 4 + 2, subgroup_sum(own));
    out.set(index * 4 + 3, local_id(0));
}
