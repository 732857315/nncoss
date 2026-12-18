//! 带限重采样：Kaiser 窗的 sinc 插值（多相），降采样时截止频率随之降低以免混叠。
//!
//! 输出第 n 个采样点对应输入的时刻 n·from/to；采样率之比化成既约分数 M/L 后，小数部分只有
//! L 种（相位），每种相位的滤波器系数预先算好（L 很大时逐点计算）。

use nncoss_core::pool::parallel_chunks_mut;
use nncoss_nn::math::sin64;

/// sinc 在每侧保留的过零点个数（以较低的采样率计）。
const ZERO_CROSSINGS: usize = 24;
/// Kaiser 窗的 β（旁瓣约 −90 dB）。
const KAISER_BETA: f64 = 8.6;
/// 截止频率相对较低奈奎斯特频率的比例（留出过渡带）。
const ROLLOFF: f64 = 0.945;
/// 相位数不超过它时预先算好全部滤波器。
const MAX_TABLE_PHASES: usize = 4096;
/// 预计算多相滤波表的总浮点数上限（约 8 MiB），避免极端采样率比值触发数十 GB 分配。
const MAX_TABLE_FLOATS: usize = 2 * 1024 * 1024;
/// 单侧滤波器最大半宽（限制极端降采样比值下的 CPU/内存消耗）。
const MAX_HALF_WIDTH: usize = 4096;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// 第一类零阶修正贝塞尔函数 I₀。
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..64 {
        term *= half / k as f64;
        let square = term * term;
        sum += square;
        if square < sum * 1e-17 {
            break;
        }
    }
    sum
}

struct Filter {
    /// 截止频率（相对输入采样率的奈奎斯特频率）。
    cutoff: f64,
    /// 每侧的输入采样点数。
    half_width: usize,
    normalizer: f64,
}

impl Filter {
    fn new(from: u32, to: u32) -> Self {
        let cutoff = (ROLLOFF * (to as f64 / from as f64).min(1.0)).max(1.0e-6);
        let half_width = ((ZERO_CROSSINGS as f64 / cutoff).ceil() as usize).min(MAX_HALF_WIDTH);
        Self {
            cutoff,
            half_width,
            normalizer: bessel_i0(KAISER_BETA),
        }
    }

    /// 距离输入采样点 `offset` 个输入间隔处的系数。
    fn tap(&self, offset: f64) -> f64 {
        let ratio = offset / (self.half_width as f64 + 1.0);
        if ratio.abs() >= 1.0 {
            return 0.0;
        }
        let window = bessel_i0(KAISER_BETA * (1.0 - ratio * ratio).sqrt()) / self.normalizer;
        let x = std::f64::consts::PI * self.cutoff * offset;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { sin64(x) / x };
        self.cutoff * sinc * window
    }

    /// 小数部分为 `fraction` 时的全部系数：对应输入 i − half_width + 1 … i + half_width。
    fn taps(&self, fraction: f64) -> Vec<f32> {
        let width = self.half_width as isize;
        (-width + 1..=width)
            .map(|index| self.tap(index as f64 - fraction) as f32)
            .collect()
    }
}

/// 把 `from` Hz 的单声道采样重采样到 `to` Hz。输出长度为 ⌈len·to/from⌉。
/// 若输出长度超出 `MAX_OUTPUT_SAMPLES`（约 128 MiB）或发生溢出，返回空切片以避免 OOM。
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    const MAX_OUTPUT_SAMPLES: usize = 32 * 1024 * 1024;
    if from == to || samples.is_empty() || from == 0 || to == 0 {
        return samples.to_vec();
    }
    let divisor = gcd(from as u64, to as u64);
    let (step, phases) = (from as u64 / divisor, to as u64 / divisor);
    let Some(scaled) = (samples.len() as u128).checked_mul(phases as u128) else {
        return Vec::new();
    };
    let length_u128 = scaled.div_ceil(step as u128);
    let Ok(length) = usize::try_from(length_u128) else {
        return Vec::new();
    };
    if length > MAX_OUTPUT_SAMPLES {
        return Vec::new();
    }
    let filter = Filter::new(from, to);
    let taps_per_phase = filter.half_width.saturating_mul(2);
    let table_floats = (phases as usize).saturating_mul(taps_per_phase);
    let table: Option<Vec<Vec<f32>>> =
        (phases as usize <= MAX_TABLE_PHASES && table_floats <= MAX_TABLE_FLOATS).then(|| {
            (0..phases)
                .map(|phase| filter.taps(phase as f64 / phases as f64))
                .collect()
        });
    let half = filter.half_width as isize;
    let mut out = vec![0.0; length];
    let table = &table;
    let filter = &filter;
    parallel_chunks_mut(&mut out, 1, 2048, &|index, value| {
        let position = index as u64 * step;
        let (base, phase) = ((position / phases) as isize, position % phases);
        let computed;
        let taps = match table {
            Some(table) => &table[phase as usize],
            None => {
                computed = filter.taps(phase as f64 / phases as f64);
                &computed
            }
        };
        let mut sum = 0.0f32;
        for (offset, tap) in (-half + 1..=half).zip(taps) {
            let source = base + offset;
            if source >= 0 && (source as usize) < samples.len() {
                sum += tap * samples[source as usize];
            }
        }
        value[0] = sum;
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frequency: f64, rate: u32, seconds: f64) -> Vec<f32> {
        (0..(rate as f64 * seconds) as usize)
            .map(|index| {
                (2.0 * std::f64::consts::PI * frequency * index as f64 / rate as f64).sin() as f32
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f64 {
        (samples.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
    }

    #[test]
    fn keeps_passband_tones_and_removes_aliases() {
        for (from, to) in [
            (44_100, 16_000),
            (8_000, 16_000),
            (48_000, 16_000),
            (22_050, 24_000),
        ] {
            let input = tone(440.0, from, 0.5);
            let output = resample(&input, from, to);
            assert_eq!(
                output.len(),
                (input.len() as u64 * to as u64).div_ceil(from as u64) as usize
            );
            let expected = tone(440.0, to, 0.5);
            // 去掉两端（滤波器的边缘效应）后与直接生成的正弦一致。
            let skip = to as usize / 20;
            let end = expected.len().min(output.len()) - skip;
            let worst = output[skip..end]
                .iter()
                .zip(&expected[skip..end])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "{from}→{to}：最大误差 {worst}");
        }
        // 12 kHz 的音在 16 kHz 下会混叠，应被滤掉。
        let output = resample(&tone(12_000.0, 48_000, 0.5), 48_000, 16_000);
        assert!(rms(&output[800..7200]) < 1e-3);
        assert_eq!(resample(&[1.0, 2.0], 16_000, 16_000), [1.0, 2.0]);
    }

    #[test]
    fn rejects_extreme_sample_rate_oom_bombs() {
        // 极端降采样（1 采样、高采样率）不得分配数十 GB 多相滤波表。
        let down = resample(&[0.25], 4_000_000_016, 16_000);
        assert_eq!(down.len(), 1);
        // 极端升采样超过 MAX_OUTPUT_SAMPLES 时安全返回空而不是 OOM。
        let up = resample(&vec![0.0; 10_000], 1, 16_000);
        assert!(up.is_empty());
    }
}
