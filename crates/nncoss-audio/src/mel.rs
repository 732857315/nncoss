//! 梅尔频谱：短时傅里叶变换（离散傅里叶变换写成与窗口化的帧相乘的矩阵乘）→ 功率谱 →
//! 梅尔滤波器组。参数与 Hugging Face 的特征提取器（`preprocessor_config.json`）对应；
//! [`MelSpectrogram::whisper_log_mel`] 再按 Whisper 的方式取对数、限制动态范围并缩放。
//!
//! 输出按时间主序：每帧一行，每行 `mels` 个值。

use std::f64::consts::PI;

use nncoss_nn::config::{Value, f32_of, usize_of};
use nncoss_nn::gemm::{Matrix, gemm};
use nncoss_nn::math::{cos64, exp64, ln64, log10_64, pow64, sin_cos64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelScale {
    /// Slaney（librosa 默认、Whisper）：1 kHz 以下线性，以上对数。
    Slaney,
    /// HTK：2595·log₁₀(1 + f/700)。
    Htk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelNorm {
    None,
    /// 每个滤波器除以带宽（面积归一）。
    Slaney,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub mels: usize,
    pub min_frequency: f64,
    pub max_frequency: f64,
    pub scale: MelScale,
    pub norm: MelNorm,
    /// 两侧以反射方式补 n_fft/2 个采样，使第 t 帧以第 t·hop 个采样为中心。
    pub center: bool,
}

impl MelConfig {
    /// Whisper 的特征：16 kHz、25 ms 窗（400）、10 ms 步长（160）、0–8 kHz 的 Slaney 梅尔。
    pub fn whisper(mels: usize) -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 400,
            hop: 160,
            mels,
            min_frequency: 0.0,
            max_frequency: 8_000.0,
            scale: MelScale::Slaney,
            norm: MelNorm::Slaney,
            center: true,
        }
    }

    /// 由 `WhisperFeatureExtractor` 的 `preprocessor_config.json` 读出（缺省项取 Whisper 的值）。
    pub fn from_whisper_preprocessor(value: &Value) -> Result<Self, String> {
        let kind = value["feature_extractor_type"].as_str().unwrap_or("");
        if !kind.is_empty() && kind != "WhisperFeatureExtractor" {
            return Err(format!("不支持的特征提取器 {kind}"));
        }
        let mut config = Self::whisper(usize_of(value, "feature_size").unwrap_or(80));
        config.sample_rate = usize_of(value, "sampling_rate").map_or(16_000, |rate| rate as u32);
        config.n_fft = usize_of(value, "n_fft").unwrap_or(config.n_fft);
        config.hop = usize_of(value, "hop_length").unwrap_or(config.hop);
        config.max_frequency = (config.sample_rate / 2) as f64;
        if f32_of(value, "dither").unwrap_or(0.0) != 0.0 {
            return Err("不支持 dither".into());
        }
        Ok(config)
    }
}

fn hertz_to_mel(frequency: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 2595.0 * log10_64(1.0 + frequency / 700.0),
        MelScale::Slaney => {
            let (min_log_hertz, min_log_mel) = (1000.0, 15.0);
            let logstep = 27.0 / ln64(6.4);
            if frequency >= min_log_hertz {
                min_log_mel + ln64(frequency / min_log_hertz) * logstep
            } else {
                3.0 * frequency / 200.0
            }
        }
    }
}

fn mel_to_hertz(mel: f64, scale: MelScale) -> f64 {
    match scale {
        MelScale::Htk => 700.0 * (pow64(10.0, mel / 2595.0) - 1.0),
        MelScale::Slaney => {
            let (min_log_hertz, min_log_mel) = (1000.0, 15.0);
            let logstep = ln64(6.4) / 27.0;
            if mel >= min_log_mel {
                min_log_hertz * exp64(logstep * (mel - min_log_mel))
            } else {
                200.0 * mel / 3.0
            }
        }
    }
}

fn linspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    if count == 1 {
        return vec![start];
    }
    (0..count)
        .map(|index| start + (end - start) * index as f64 / (count - 1) as f64)
        .collect()
}

/// 三角滤波器组，[bins][mels]（与 transformers 的 `mel_filter_bank` 相同，f64 计算）。
fn filter_bank(config: &MelConfig, bins: usize) -> Vec<f64> {
    let mels = config.mels;
    let mel_points = linspace(
        hertz_to_mel(config.min_frequency, config.scale),
        hertz_to_mel(config.max_frequency, config.scale),
        mels + 2,
    );
    let edges: Vec<f64> = mel_points
        .iter()
        .map(|mel| mel_to_hertz(*mel, config.scale))
        .collect();
    let frequencies = linspace(0.0, (config.sample_rate / 2) as f64, bins);
    let mut bank = vec![0.0; bins * mels];
    for (bin, frequency) in frequencies.iter().enumerate() {
        for mel in 0..mels {
            let down = -(edges[mel] - frequency) / (edges[mel + 1] - edges[mel]);
            let up = (edges[mel + 2] - frequency) / (edges[mel + 2] - edges[mel + 1]);
            let mut value = down.min(up).max(0.0);
            if config.norm == MelNorm::Slaney {
                value *= 2.0 / (edges[mel + 2] - edges[mel]);
            }
            bank[bin * mels + mel] = value;
        }
    }
    bank
}

pub struct MelSpectrogram {
    config: MelConfig,
    /// [n_fft][2·bins]：每个频点一列余弦、一列正弦，已乘上周期 Hann 窗。
    basis: Vec<f32>,
    /// [bins][mels]。
    filters: Vec<f32>,
    bins: usize,
}

impl MelSpectrogram {
    pub fn new(config: MelConfig) -> Result<Self, String> {
        if config.n_fft < 2 || config.hop == 0 || config.mels == 0 {
            return Err("梅尔频谱的参数无效".into());
        }
        let n_fft = config.n_fft;
        let bins = n_fft / 2 + 1;
        let mut basis = vec![0.0; n_fft * 2 * bins];
        for sample in 0..n_fft {
            // 周期 Hann 窗（torch.hann_window 的默认）。
            let window = 0.5 - 0.5 * cos64(2.0 * PI * sample as f64 / n_fft as f64);
            for bin in 0..bins {
                let angle = 2.0 * PI * ((bin * sample) % n_fft) as f64 / n_fft as f64;
                let row = &mut basis[sample * 2 * bins..(sample + 1) * 2 * bins];
                let (sine, cosine) = sin_cos64(angle);
                row[bin] = (window * cosine) as f32;
                row[bins + bin] = (-window * sine) as f32;
            }
        }
        let filters = filter_bank(&config, bins)
            .into_iter()
            .map(|value| value as f32)
            .collect();
        Ok(Self {
            config,
            basis,
            filters,
            bins,
        })
    }

    pub fn config(&self) -> &MelConfig {
        &self.config
    }

    /// 帧数：居中时为 1 + len / hop，否则为 1 + (len − n_fft) / hop。
    pub fn frames(&self, samples: usize) -> usize {
        let (n_fft, hop) = (self.config.n_fft, self.config.hop);
        if self.config.center {
            1 + samples / hop
        } else if samples >= n_fft {
            1 + (samples - n_fft) / hop
        } else {
            0
        }
    }

    /// 补边后的第 `index` 个采样（反射，不重复端点；很短的输入来回反射）。
    fn padded(&self, samples: &[f32], index: isize) -> f32 {
        let length = samples.len() as isize;
        if length == 1 {
            return samples[0];
        }
        let period = 2 * (length - 1);
        let mut position = index.rem_euclid(period);
        if position >= length {
            position = period - position;
        }
        samples[position as usize]
    }

    /// 梅尔功率谱：[frames][mels]。
    pub fn power(&self, samples: &[f32]) -> Vec<f32> {
        let (n_fft, hop, bins, mels) = (
            self.config.n_fft,
            self.config.hop,
            self.bins,
            self.config.mels,
        );
        let frames = self.frames(samples.len());
        if frames == 0 || samples.is_empty() {
            return Vec::new();
        }
        let offset = if self.config.center {
            (n_fft / 2) as isize
        } else {
            0
        };
        let mut windows = vec![0.0; frames * n_fft];
        for (frame, row) in windows.chunks_exact_mut(n_fft).enumerate() {
            let start = (frame * hop) as isize - offset;
            for (index, value) in row.iter_mut().enumerate() {
                *value = self.padded(samples, start + index as isize);
            }
        }
        let mut spectrum = vec![0.0; frames * 2 * bins];
        gemm(
            frames,
            2 * bins,
            n_fft,
            Matrix::rows(&windows, n_fft),
            Matrix::rows(&self.basis, 2 * bins),
            &mut spectrum,
            2 * bins,
            false,
        );
        drop(windows);
        let power: Vec<f32> = spectrum
            .chunks_exact(2 * bins)
            .flat_map(|row| {
                let (real, imaginary) = row.split_at(bins);
                real.iter()
                    .zip(imaginary)
                    .map(|(re, im)| re * re + im * im)
                    .collect::<Vec<f32>>()
            })
            .collect();
        let mut out = vec![0.0; frames * mels];
        gemm(
            frames,
            mels,
            bins,
            Matrix::rows(&power, bins),
            Matrix::rows(&self.filters, mels),
            &mut out,
            mels,
            false,
        );
        out
    }

    /// Whisper 的对数梅尔特征：去掉最后一帧（帧数为 len / hop），log₁₀（下限 1e−10），
    /// 不低于最大值减 8，再 (x + 4) / 4。[frames][mels]。
    pub fn whisper_log_mel(&self, samples: &[f32]) -> Vec<f32> {
        let mels = self.config.mels;
        let mut values = self.power(samples);
        values.truncate(values.len().saturating_sub(mels));
        for value in &mut values {
            *value = log10_64(f64::from(value.max(1e-10))) as f32;
        }
        let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in &mut values {
            *value = (value.max(maximum - 8.0) + 4.0) / 4.0;
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_scale_round_trips() {
        for frequency in [0.0, 200.0, 999.0, 1000.0, 4000.0, 8000.0] {
            for scale in [MelScale::Slaney, MelScale::Htk] {
                let back = mel_to_hertz(hertz_to_mel(frequency, scale), scale);
                assert!(
                    (back - frequency).abs() < 1e-6,
                    "{scale:?} {frequency} → {back}"
                );
            }
        }
        assert!((hertz_to_mel(1000.0, MelScale::Slaney) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn tone_energy_lands_in_its_mel_band() {
        let mel = MelSpectrogram::new(MelConfig::whisper(80)).unwrap();
        let samples: Vec<f32> = (0..16_000)
            .map(|index| (2.0 * PI * 1000.0 * index as f64 / 16_000.0).sin() as f32)
            .collect();
        assert_eq!(mel.frames(samples.len()), 101);
        let power = mel.power(&samples);
        assert_eq!(power.len(), 101 * 80);
        // 中间一帧：能量最大的梅尔带的中心频率接近 1 kHz。
        let row = &power[50 * 80..51 * 80];
        let best = (0..80).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap();
        let low = hertz_to_mel(0.0, MelScale::Slaney);
        let high = hertz_to_mel(8000.0, MelScale::Slaney);
        let center = mel_to_hertz(
            low + (high - low) * (best + 1) as f64 / 81.0,
            MelScale::Slaney,
        );
        assert!((center - 1000.0).abs() < 80.0, "能量集中在 {center} Hz");
        let log_mel = mel.whisper_log_mel(&samples);
        assert_eq!(log_mel.len(), 100 * 80);
        let maximum = log_mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let minimum = log_mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            (maximum - minimum - 2.0).abs() < 1e-5,
            "动态范围限制为 8（缩放后为 2）"
        );
    }
}
