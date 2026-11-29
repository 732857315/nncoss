//! 与 nncoss-llm 在 CPU 上逐位相同的标量运算。每个函数都照抄 CPU 实现的运算顺序；
//! 改动 CPU 一侧时需同步修改这里，nncoss-gpu 的测试会在设备上核对。

use crate::gpu::{from_bits, round_even, to_bits, to_i32, trunc};

// 下面的函数都写成“先算出所有值、最后选一个”：短路的 `||` 与嵌套的 if 会留下分支，
// 循环展开后 LLVM 23 的 SPIR-V 后端可能生成不合法的结构化控制流。

/// `f32::max`：一边是 NaN 时取另一边。
#[inline(always)]
pub fn max(left: f32, right: f32) -> f32 {
    let take_left = (left == left) & ((right != right) | (left > right));
    if take_left { left } else { right }
}

/// `f32::min`：一边是 NaN 时取另一边。
#[inline(always)]
pub fn min(left: f32, right: f32) -> f32 {
    let take_left = (left == left) & ((right != right) | (left < right));
    if take_left { left } else { right }
}

/// 绝对值（清除符号位）。
#[inline(always)]
pub fn abs(value: f32) -> f32 {
    from_bits(to_bits(value) & 0x7fff_ffff)
}

/// nncoss-llm `ops::exp`：多项式逼近，范围约束到 [-87, 88]。
#[inline(always)]
pub fn exp(value: f32) -> f32 {
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const LN2_HIGH: f32 = 0.693_359_4;
    const LN2_LOW: f32 = -2.121_944_4e-4;
    let clamped = min(max(value, -87.0), 88.0);
    let exponent = round_even(clamped * LOG2_E);
    let reduced = clamped - exponent * LN2_HIGH - exponent * LN2_LOW;
    let mut series = 1.987_569_1e-4_f32;
    series = series * reduced + 1.398_199_9e-3;
    series = series * reduced + 8.333_452e-3;
    series = series * reduced + 4.166_579_6e-2;
    series = series * reduced + 1.666_666_5e-1;
    series = series * reduced + 5.0e-1;
    let result = series * (reduced * reduced) + reduced + 1.0;
    let power = from_bits(((to_i32(exponent) + 127) as u32) << 23);
    result * power + value * 0.0
}

/// nncoss-llm `ops::silu`。
#[inline(always)]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + exp(-value))
}

/// `f32::round`（平局远离零），按 CPU 量化内核的做法用截断加符号修正实现。
#[inline(always)]
pub fn round_away(value: f32) -> f32 {
    let truncated = trunc(value);
    if abs(value - truncated) >= 0.5 {
        if value < 0.0 {
            truncated - 1.0
        } else {
            truncated + 1.0
        }
    } else {
        truncated
    }
}

/// nncoss-llm `math::f32_to_f16`：就近舍入、平局取偶，含次正规数、溢出与 NaN。
///
/// 结果与 CPU 相同，但写成无分支的形式：LLVM 23 的 SPIR-V 后端在内联后的多个提前返回上
/// 生成不合法的结构化控制流。每种情况都算出来，最后按条件选择。
#[inline(always)]
pub fn f32_to_f16(value: f32) -> u32 {
    let bits = to_bits(value);
    let sign = (bits >> 16) & 0x8000;
    let exponent = bits & 0x7f80_0000;
    let mantissa = bits & 0x007f_ffff;
    let quiet = if mantissa == 0 { 0 } else { 0x0200 };
    let special = sign | 0x7c00 | quiet | (mantissa >> 13);
    let half_exponent = (exponent >> 23) as i32 - 127 + 15;
    // 次正规数：half_exponent <= 0 时移位量在 14..；其他情况下这里的结果不会被选中，只需不越界。
    let shift = clamp_shift(14 - half_exponent);
    let full = mantissa | 0x0080_0000;
    let round = 1u32 << (shift - 1);
    let carry = ((full & round != 0) & (full & (3 * round - 1) != 0)) as u32;
    let subnormal = if 14 - half_exponent > 24 {
        sign
    } else {
        sign | ((full >> shift) + carry)
    };
    let normal = sign | (((half_exponent as u32) & 0x1f) << 10) | (mantissa >> 13);
    let normal_carry = ((mantissa & 0x1000 != 0) & (mantissa & (3 * 0x1000 - 1) != 0)) as u32;
    if exponent == 0x7f80_0000 {
        special
    } else if half_exponent >= 0x1f {
        sign | 0x7c00
    } else if half_exponent <= 0 {
        subnormal
    } else {
        normal + normal_carry
    }
}

/// 把移位量限制在 [1, 31]。
#[inline(always)]
fn clamp_shift(shift: i32) -> u32 {
    if shift < 1 {
        1
    } else if shift > 31 {
        31
    } else {
        shift as u32
    }
}
