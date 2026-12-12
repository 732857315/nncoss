//! Qwen3-ASR 模型目录中的配置：config.json（音频编码器、文本解码器与特殊 id）与
//! preprocessor_config.json（梅尔特征）。

use nncoss_audio::MelConfig;
use nncoss_llm::DecoderShape;
use nncoss_nn::Source;
use nncoss_nn::config::{Value, str_of, u32_of, usize_of};
use nncoss_nn::layers::Activation;

/// 音频编码器的尺寸。
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderConfig {
    pub mels: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub activation: Activation,
    /// 卷积每块的梅尔帧数为 2·n_window。
    pub n_window: usize,
    /// 注意力窗口对应的梅尔帧数（n_window_infer / (2·n_window) 块）。
    pub n_window_infer: usize,
    pub max_positions: usize,
    pub output: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AsrConfig {
    pub encoder: EncoderConfig,
    pub text: DecoderShape,
    pub audio_start: u32,
    pub audio_end: u32,
    pub audio_pad: u32,
    /// 规范的语言名（首字母大写），可以强制识别的语言。
    pub languages: Vec<String>,
    pub mel: MelConfig,
}

impl AsrConfig {
    /// 读 config.json 与 preprocessor_config.json（没有时用 Whisper 的默认梅尔参数）。
    pub fn load(source: &Source) -> Result<Self, String> {
        let root = source.json("config.json")?;
        if root["model_type"].as_str() != Some("qwen3_asr") {
            return Err(format!("{} 不是 Qwen3-ASR 模型", source.path().display()));
        }
        let thinker = &root["thinker_config"];
        let audio = &thinker["audio_config"];
        let encoder = EncoderConfig {
            mels: usize_of(audio, "num_mel_bins")?,
            hidden: usize_of(audio, "d_model")?,
            layers: usize_of(audio, "encoder_layers")?,
            heads: usize_of(audio, "encoder_attention_heads")?,
            activation: Activation::from_hf(str_of(audio, "activation_function")?)?,
            n_window: usize_of(audio, "n_window")?,
            n_window_infer: usize_of(audio, "n_window_infer")?,
            max_positions: usize_of(audio, "max_source_positions")?,
            output: usize_of(audio, "output_dim")?,
        };
        if encoder.n_window == 0 || encoder.n_window_infer < 2 * encoder.n_window {
            return Err("音频编码器的窗口配置无效".into());
        }
        let text = DecoderShape::from_hf(&thinker["text_config"])?;
        if text.hidden != encoder.output {
            return Err("音频编码器的输出宽度与文本解码器不同".into());
        }
        let languages = root["support_languages"]
            .as_array()
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let mel = if source.contains("preprocessor_config.json") {
            MelConfig::from_whisper_preprocessor(&source.json("preprocessor_config.json")?)?
        } else {
            MelConfig::whisper(encoder.mels)
        };
        if mel.mels != encoder.mels {
            return Err("梅尔特征的维数与音频编码器不同".into());
        }
        Ok(Self {
            encoder,
            text,
            audio_start: u32_of(thinker, "audio_start_token_id")?,
            audio_end: u32_of(thinker, "audio_end_token_id")?,
            audio_pad: u32_of(thinker, "audio_token_id")?,
            languages,
            mel,
        })
    }

    /// 规范化语言名（首字母大写，其余小写）并检查是否支持。
    pub fn language(&self, name: &str) -> Result<String, String> {
        let name = normalize_language(name);
        if self.languages.is_empty() || self.languages.contains(&name) {
            Ok(name)
        } else {
            Err(format!(
                "不支持的语言 {name}，可选：{}",
                self.languages.join("、")
            ))
        }
    }
}

/// 首字母大写，其余小写（例如 `cHINese` → `Chinese`）。
pub fn normalize_language(name: &str) -> String {
    let name = name.trim();
    let mut chars = name.chars();
    match chars.next() {
        Some(first) => first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

/// 梅尔帧数为 `frames` 时编码器输出的位置数（官方的 `_get_feat_extract_output_lengths`，
/// 每 100 帧得到 13 个位置）。
pub fn encoder_positions(frames: usize, chunk: usize) -> usize {
    let per_chunk = chunk_positions(chunk);
    (frames / chunk) * per_chunk + chunk_positions(frames % chunk)
}

/// 一块 `frames` 帧经三次步长 2 的卷积后的长度。
pub fn chunk_positions(frames: usize) -> usize {
    let mut length = frames;
    for _ in 0..3 {
        length = if length == 0 { 0 } else { (length - 1) / 2 + 1 };
    }
    length
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_lengths_match_the_official_formula() {
        // 官方：leave = L % 100；feat = (leave − 1) // 2 + 1；
        // out = ((feat − 1) // 2 + 1 − 1) // 2 + 1 + (L // 100)·13（Python 的整除向下取整）。
        let official = |frames: i64| {
            let leave = frames % 100;
            let feat = (leave - 1).div_euclid(2) + 1;
            ((feat - 1).div_euclid(2) + 1 - 1).div_euclid(2) + 1 + (frames / 100) * 13
        };
        for frames in [0usize, 1, 2, 7, 8, 9, 99, 100, 101, 250, 3000, 12_345] {
            assert_eq!(
                encoder_positions(frames, 100) as i64,
                official(frames as i64),
                "{frames}"
            );
        }
        assert_eq!(normalize_language("cHINese"), "Chinese");
        assert_eq!(normalize_language(" english "), "English");
    }
}
