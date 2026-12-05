//! WAV 文件：写出 16 位 PCM 单声道；读入 16 位 PCM 或 32 位浮点（对拍与测试用）。

use std::path::Path;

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

/// 读入单声道 WAV（16 位 PCM 或 32 位浮点），返回 (采样值, 采样率)。
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let bytes =
        std::fs::read(path).map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{} 不是 WAV 文件", path.display()));
    }
    let mut position = 12;
    let mut format = None;
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size =
            u32::from_le_bytes(bytes[position + 4..position + 8].try_into().unwrap()) as usize;
        let body = bytes
            .get(position + 8..position + 8 + size)
            .ok_or_else(|| format!("{} 的数据块被截断", path.display()))?;
        if id == b"fmt " && size >= 16 {
            let tag = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            format = Some((tag, channels, rate, bits));
        } else if id == b"data" {
            let (tag, channels, rate, bits) =
                format.ok_or_else(|| format!("{} 缺少 fmt 块", path.display()))?;
            if channels != 1 {
                return Err("只支持单声道 WAV".into());
            }
            let samples = match (tag, bits) {
                (1, 16) => body
                    .chunks_exact(2)
                    .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0)
                    .collect(),
                (3, 32) => body
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect(),
                _ => return Err("只支持 16 位 PCM 或 32 位浮点 WAV".into()),
            };
            return Ok((samples, rate));
        }
        position += 8 + size + (size & 1);
    }
    Err(format!("{} 缺少 data 块", path.display()))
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
            .join(format!("nncoss-tts-wav-{}.wav", std::process::id()));
        write_wav(&path, &samples, 24_000).unwrap();
        let (read, rate) = read_wav(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(rate, 24_000);
        let expected = [0.0, 0.5, -0.5, 1.0, -1.0];
        for (actual, expected) in read.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4);
        }
    }
}
