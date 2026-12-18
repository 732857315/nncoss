//! WAV 文件：写出 16 位 PCM 单声道；读入 8／16／24／32 位整数或 32／64 位浮点 PCM（含
//! WAVE_FORMAT_EXTENSIBLE），任意声道数。

use std::path::Path;

/// 读入的音频：交错存放的各声道采样值（[−1, 1]）。
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub channels: usize,
    pub sample_rate: u32,
}

impl Audio {
    /// 各声道取平均，混成单声道。
    pub fn mono(&self) -> Vec<f32> {
        if self.channels <= 1 {
            return self.samples.clone();
        }
        self.samples
            .chunks_exact(self.channels)
            .map(|frame| frame.iter().sum::<f32>() / self.channels as f32)
            .collect()
    }

    /// 时长（秒）。
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.channels.max(1) as f64 / self.sample_rate.max(1) as f64
    }
}

/// 16 位 PCM 单声道 WAV 的完整字节（含 44 字节头部）。采样值先截到 [−1, 1]。
pub fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // 单声道
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("创建目录 {} 失败：{error}", parent.display()))?;
    }
    std::fs::write(path, wav_bytes(samples, sample_rate))
        .map_err(|error| format!("写入 {} 失败：{error}", path.display()))
}

pub fn read_wav(path: &Path) -> Result<Audio, String> {
    let bytes =
        std::fs::read(path).map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
    decode_wav(&bytes).map_err(|error| format!("{}：{error}", path.display()))
}

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xfffe;

/// 解析 WAV 文件的字节。
pub fn decode_wav(bytes: &[u8]) -> Result<Audio, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("不是 WAV 文件".into());
    }
    let mut position = 12;
    let mut format = None;
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size =
            u32::from_le_bytes(bytes[position + 4..position + 8].try_into().unwrap()) as usize;
        // 有的录音程序把 data 块的长度写成 0 或超过文件末尾（边录边写）：取到文件末尾。
        let end = (position + 8).saturating_add(size).min(bytes.len());
        let body = &bytes[position + 8..end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("fmt 块太短".into());
            }
            let mut tag = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]) as usize;
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            if tag == EXTENSIBLE {
                if body.len() < 26 {
                    return Err("WAVE_FORMAT_EXTENSIBLE 的 fmt 块太短".into());
                }
                tag = u16::from_le_bytes([body[24], body[25]]);
            }
            if channels == 0 || channels > 32 || !(1_000..=384_000).contains(&rate) {
                return Err(format!(
                    "声道数或采样率超出支持范围（channels={channels}，rate={rate} Hz）"
                ));
            }
            format = Some((tag, channels, rate, bits));
        } else if id == b"data" {
            let (tag, channels, rate, bits) = format.ok_or("缺少 fmt 块")?;
            let body = if size == 0 {
                &bytes[position + 8..]
            } else {
                body
            };
            let samples = decode_samples(body, tag, bits)?;
            let usable = samples.len() / channels * channels;
            let mut samples = samples;
            samples.truncate(usable);
            return Ok(Audio {
                samples,
                channels,
                sample_rate: rate,
            });
        }
        position = end + (size & 1);
        if end == bytes.len() {
            break;
        }
    }
    Err("缺少 data 块".into())
}

fn decode_samples(body: &[u8], tag: u16, bits: u16) -> Result<Vec<f32>, String> {
    Ok(match (tag, bits) {
        (PCM, 8) => body
            .iter()
            .map(|value| (*value as f32 - 128.0) / 128.0)
            .collect(),
        (PCM, 16) => body
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0)
            .collect(),
        (PCM, 24) => body
            .chunks_exact(3)
            .map(|chunk| {
                let value = i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]) >> 8;
                value as f32 / 8_388_608.0
            })
            .collect(),
        (PCM, 32) => body
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()) as f32 / 2_147_483_648.0)
            .collect(),
        (FLOAT, 32) => body
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect(),
        (FLOAT, 64) => body
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as f32)
            .collect(),
        _ => {
            return Err(format!(
                "不支持的 WAV 编码（格式 {tag}，{bits} 位）；支持 8／16／24／32 位整数与 32／64 位浮点 PCM"
            ));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_reads_back_pcm() {
        let samples = [0.0, 0.5, -0.5, 1.5, -1.0];
        let bytes = wav_bytes(&samples, 24_000);
        assert_eq!(bytes.len(), 44 + 10);
        let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-audio-wav-{}.wav", std::process::id()));
        write_wav(&path, &samples, 24_000).unwrap();
        let audio = read_wav(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (24_000, 1));
        let expected = [0.0, 0.5, -0.5, 1.0, -1.0];
        for (actual, expected) in audio.samples.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }

    /// 由 fmt 参数与数据拼出 WAV（`extensible` 时用 WAVE_FORMAT_EXTENSIBLE 的头）。
    fn wav(tag: u16, channels: u16, bits: u16, data: &[u8], extensible: bool) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&(if extensible { EXTENSIBLE } else { tag }).to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&16_000u32.to_le_bytes());
        let block = channels * bits / 8;
        fmt.extend_from_slice(&(16_000 * block as u32).to_le_bytes());
        fmt.extend_from_slice(&block.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        if extensible {
            fmt.extend_from_slice(&22u16.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&0u32.to_le_bytes());
            fmt.extend_from_slice(&tag.to_le_bytes());
            fmt.extend_from_slice(&[0; 14]);
        }
        let mut bytes = b"RIFF\0\0\0\0WAVE".to_vec();
        // 一个未知的块，应被跳过（奇数长度带填充字节）。
        bytes.extend_from_slice(b"LIST\x03\0\0\0abc\0");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&fmt);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn decodes_formats_and_mixes_channels() {
        // 24 位立体声：左 0.5，右 −0.25。
        let mut data = Vec::new();
        for value in [4_194_304i32, -2_097_152] {
            data.extend_from_slice(&value.to_le_bytes()[..3]);
        }
        let audio = decode_wav(&wav(PCM, 2, 24, &data, true)).unwrap();
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples, [0.5, -0.25]);
        assert_eq!(audio.mono(), [0.125]);
        let audio = decode_wav(&wav(PCM, 1, 8, &[192, 64], false)).unwrap();
        assert_eq!(audio.samples, [0.5, -0.5]);
        let audio = decode_wav(&wav(FLOAT, 1, 64, &0.75f64.to_le_bytes(), false)).unwrap();
        assert_eq!(audio.samples, [0.75]);
        assert!(decode_wav(&wav(2, 1, 4, &[0], false)).is_err());
        assert!(decode_wav(b"not a wav file").is_err());
        // 拒绝极端采样率与声道数（防重采样器 OOM）。
        for bad_rate in [0u32, 1, 999, 384_001, 4_000_000_016] {
            let mut raw = wav(PCM, 1, 8, &[128], false);
            raw[24..28].copy_from_slice(&bad_rate.to_le_bytes());
            assert!(decode_wav(&raw).is_err(), "应拒绝采样率 {bad_rate}");
        }
        assert!(decode_wav(&wav(PCM, 64, 8, &[128; 64], false)).is_err());
    }
}
