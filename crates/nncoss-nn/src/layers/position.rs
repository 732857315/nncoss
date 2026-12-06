//! 正弦位置编码（Whisper 等编码器）。

use crate::math;

/// `length` 个位置、`channels` 维：前一半为 sin，后一半为 cos，频率按几何级数从 1 降到
/// 1 / max_timescale。与 PyTorch 的 f32 计算相同（增量先换成 f32），exp 与正余弦用与平台
/// 无关的函数（[`crate::math`]）。
pub fn sinusoids(length: usize, channels: usize, max_timescale: f64) -> Vec<f32> {
    let half = channels / 2;
    let increment = (math::ln64(max_timescale) / (half.max(2) - 1) as f64) as f32;
    let inverse: Vec<f32> = (0..half)
        .map(|index| math::exp(-increment * index as f32))
        .collect();
    let mut out = vec![0.0; length * channels];
    for (position, row) in out.chunks_exact_mut(channels).enumerate() {
        for (index, inverse) in inverse.iter().enumerate() {
            let angle = position as f32 * inverse;
            let (sine, cosine) = math::sin_cos64(f64::from(angle));
            row[index] = sine as f32;
            row[half + index] = cosine as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_position_and_frequencies() {
        let table = sinusoids(3, 6, 10_000.0);
        assert_eq!(&table[..6], &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        // 位置 1：频率 1、0.01、0.0001。
        let row = &table[6..12];
        assert!((row[0] - 1f32.sin()).abs() < 1e-6);
        assert!((row[1] - 0.01f32.sin()).abs() < 1e-6);
        assert!((row[5] - 0.0001f32.cos()).abs() < 1e-6);
    }
}
