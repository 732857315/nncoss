//! Qwen3-TTS 模型目录中的配置：config.json（talker、多码本预测器与特殊 id）、
//! generation_config.json（默认采样参数）与 speech_tokenizer/config.json（声码器）。

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

/// 一个 Qwen3 解码器（talker 或多码本预测器）的尺寸。
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderShape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerConfig {
    pub shape: DecoderShape,
    pub predictor: DecoderShape,
    /// talker 的码本词表（3072：前 2048 为第一个码本的码，其余为控制符与说话人）。
    pub vocab: usize,
    /// 多码本预测器每个码本的词表（2048）。
    pub code_vocab: usize,
    /// 码本个数（16）：talker 预测第 0 个，预测器依次预测其余 15 个。
    pub code_groups: usize,
    pub text_vocab: usize,
    pub text_hidden: usize,
    pub codec_pad: u32,
    pub codec_bos: u32,
    pub codec_eos: u32,
    pub codec_think: u32,
    pub codec_nothink: u32,
    pub codec_think_bos: u32,
    pub codec_think_eos: u32,
    /// 语言名（小写）到码本 id；包含方言。
    pub languages: BTreeMap<String, u32>,
    /// 说话人名（小写）到码本 id。
    pub speakers: BTreeMap<String, u32>,
    /// 方言说话人：说话人名到方言名（语言为中文或自动时改用方言 id）。
    pub dialects: BTreeMap<String, String>,
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub tts_pad: u32,
    /// 模型种类：custom_voice（预置说话人）、base（声音克隆）或 voice_design。
    pub model_type: String,
}

/// 默认采样参数（generation_config.json）。
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub sub_temperature: f32,
    pub sub_top_k: usize,
    pub sub_top_p: f32,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CodecConfig {
    pub sample_rate: u32,
    /// 每帧的采样点数（1920 = 24000 / 12.5）。
    pub upsample: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub quantizers: usize,
    pub latent: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub decoder_dim: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("{} 不是有效的 JSON：{error}", path.display()))
}

fn number(value: &Value, key: &str) -> Result<usize, String> {
    value[key]
        .as_u64()
        .map(|value| value as usize)
        .ok_or_else(|| format!("配置缺少整数 {key}"))
}

fn id(value: &Value, key: &str) -> Result<u32, String> {
    value[key]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| format!("配置缺少 id {key}"))
}

fn float(value: &Value, key: &str) -> Result<f32, String> {
    value[key]
        .as_f64()
        .map(|value| value as f32)
        .ok_or_else(|| format!("配置缺少数值 {key}"))
}

fn usizes(value: &Value, key: &str) -> Result<Vec<usize>, String> {
    value[key]
        .as_array()
        .and_then(|values| {
            values
                .iter()
                .map(|value| value.as_u64().map(|value| value as usize))
                .collect()
        })
        .ok_or_else(|| format!("配置缺少整数数组 {key}"))
}

fn decoder_shape(value: &Value) -> Result<DecoderShape, String> {
    let hidden = number(value, "hidden_size")?;
    let heads = number(value, "num_attention_heads")?;
    Ok(DecoderShape {
        hidden,
        intermediate: number(value, "intermediate_size")?,
        layers: number(value, "num_hidden_layers")?,
        heads,
        kv_heads: number(value, "num_key_value_heads")?,
        head_dim: value["head_dim"]
            .as_u64()
            .map_or(hidden / heads.max(1), |value| value as usize),
        norm_eps: float(value, "rms_norm_eps")?,
        rope_theta: float(value, "rope_theta")?,
    })
}

impl TalkerConfig {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let root = read_json(&dir.join("config.json"))?;
        if root["tokenizer_type"].as_str() != Some("qwen3_tts_tokenizer_12hz") {
            return Err(format!(
                "只支持 12Hz 声码器的 Qwen3-TTS 模型，此模型的 tokenizer_type 为 {}",
                root["tokenizer_type"]
            ));
        }
        let talker = &root["talker_config"];
        let predictor = &talker["code_predictor_config"];
        let map = |key: &str| -> Result<BTreeMap<String, u32>, String> {
            talker[key]
                .as_object()
                .ok_or_else(|| format!("配置缺少 {key}"))?
                .iter()
                .map(|(name, value)| {
                    value
                        .as_u64()
                        .and_then(|value| u32::try_from(value).ok())
                        .map(|value| (name.to_lowercase(), value))
                        .ok_or_else(|| format!("{key}.{name} 不是 id"))
                })
                .collect()
        };
        let dialects = talker["spk_is_dialect"]
            .as_object()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|(name, value)| {
                        value
                            .as_str()
                            .map(|dialect| (name.to_lowercase(), dialect.to_lowercase()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let config = Self {
            shape: decoder_shape(talker)?,
            predictor: decoder_shape(predictor)?,
            vocab: number(talker, "vocab_size")?,
            code_vocab: number(predictor, "vocab_size")?,
            code_groups: number(talker, "num_code_groups")?,
            text_vocab: number(talker, "text_vocab_size")?,
            text_hidden: number(talker, "text_hidden_size")?,
            codec_pad: id(talker, "codec_pad_id")?,
            codec_bos: id(talker, "codec_bos_id")?,
            codec_eos: id(talker, "codec_eos_token_id")?,
            codec_think: id(talker, "codec_think_id")?,
            codec_nothink: id(talker, "codec_nothink_id")?,
            codec_think_bos: id(talker, "codec_think_bos_id")?,
            codec_think_eos: id(talker, "codec_think_eos_id")?,
            languages: map("codec_language_id")?,
            speakers: talker["spk_id"]
                .is_object()
                .then(|| map("spk_id"))
                .transpose()?
                .unwrap_or_default(),
            dialects,
            tts_bos: id(&root, "tts_bos_token_id")?,
            tts_eos: id(&root, "tts_eos_token_id")?,
            tts_pad: id(&root, "tts_pad_token_id")?,
            model_type: root["tts_model_type"].as_str().unwrap_or("").to_string(),
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.shape.hidden != self.predictor.hidden {
            return Err("多码本预测器与 talker 的 hidden_size 不同，暂不支持".into());
        }
        if self.code_groups < 2 || self.code_vocab == 0 || self.code_vocab > self.vocab {
            return Err("码本配置无效".into());
        }
        let ids = [
            self.codec_pad,
            self.codec_bos,
            self.codec_eos,
            self.codec_think,
            self.codec_nothink,
            self.codec_think_bos,
            self.codec_think_eos,
        ];
        let in_range = |id: &u32| (*id as usize) < self.vocab;
        if !ids.iter().all(in_range)
            || !self.languages.values().all(in_range)
            || !self.speakers.values().all(in_range)
        {
            return Err("码本 id 超出 talker 词表".into());
        }
        let text_in_range = |id: u32| (id as usize) < self.text_vocab;
        if ![self.tts_bos, self.tts_eos, self.tts_pad]
            .into_iter()
            .all(text_in_range)
        {
            return Err("文本特殊 id 超出文本词表".into());
        }
        for dialect in self.dialects.values() {
            if !self.languages.contains_key(dialect) {
                return Err(format!("方言 {dialect} 没有对应的语言 id"));
            }
        }
        Ok(())
    }

    /// 提示中说话人与语言的控制码（同时检查二者是否存在，不区分大小写）：
    /// `[think 或 nothink, think_bos, (语言), think_eos, (说话人), pad, bos]`。
    pub fn voice_codes(&self, speaker: Option<&str>, language: &str) -> Result<Vec<u32>, String> {
        let config = self;
        let language = language.to_lowercase();
        let speaker = speaker.map(str::to_lowercase);
        let mut language_id = if language == "auto" {
            None
        } else {
            Some(*config.languages.get(&language).ok_or_else(|| {
                format!(
                    "不支持的语言 {language}，可选：{}",
                    config.language_names().join("、")
                )
            })?)
        };
        let speaker_id = match &speaker {
            Some(name) => Some(*config.speakers.get(name).ok_or_else(|| {
                format!(
                    "没有说话人 {name}，可选：{}",
                    config
                        .speakers
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("、")
                )
            })?),
            None => None,
        };
        // 方言说话人在中文或自动语言下改用方言的语言 id。
        if let Some(dialect) = speaker.as_ref().and_then(|name| config.dialects.get(name)) {
            if language == "chinese" || language == "auto" {
                language_id = config.languages.get(dialect).copied();
            }
        }
        let mut codes = match language_id {
            None => vec![
                config.codec_nothink,
                config.codec_think_bos,
                config.codec_think_eos,
            ],
            Some(id) => vec![
                config.codec_think,
                config.codec_think_bos,
                id,
                config.codec_think_eos,
            ],
        };
        codes.extend(speaker_id);
        codes.extend([config.codec_pad, config.codec_bos]);
        Ok(codes)
    }

    /// 可选的语言：auto 加上配置中的语言（方言只能通过方言说话人使用）。
    pub fn language_names(&self) -> Vec<String> {
        std::iter::once("auto".to_string())
            .chain(
                self.languages
                    .keys()
                    .filter(|name| !name.contains("dialect"))
                    .cloned(),
            )
            .collect()
    }
}

impl GenerationDefaults {
    pub fn load(dir: &Path) -> Self {
        let defaults = Self {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            sub_temperature: 0.9,
            sub_top_k: 50,
            sub_top_p: 1.0,
            max_new_tokens: 2048,
        };
        let Ok(value) = read_json(&dir.join("generation_config.json")) else {
            return defaults;
        };
        let sample = value["do_sample"].as_bool().unwrap_or(true);
        let sub_sample = value["subtalker_dosample"].as_bool().unwrap_or(true);
        let float_or = |key: &str, fallback: f32| float(&value, key).unwrap_or(fallback);
        let number_or = |key: &str, fallback: usize| number(&value, key).unwrap_or(fallback);
        Self {
            temperature: if sample {
                float_or("temperature", defaults.temperature)
            } else {
                0.0
            },
            top_k: number_or("top_k", defaults.top_k),
            top_p: float_or("top_p", defaults.top_p),
            repetition_penalty: float_or("repetition_penalty", defaults.repetition_penalty),
            sub_temperature: if sub_sample {
                float_or("subtalker_temperature", defaults.sub_temperature)
            } else {
                0.0
            },
            sub_top_k: number_or("subtalker_top_k", defaults.sub_top_k),
            sub_top_p: float_or("subtalker_top_p", defaults.sub_top_p),
            max_new_tokens: number_or("max_new_tokens", defaults.max_new_tokens),
        }
    }
}

impl CodecConfig {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let root = read_json(&dir.join("config.json"))?;
        if root["model_type"].as_str() != Some("qwen3_tts_tokenizer_12hz") {
            return Err(format!("{} 不是 12Hz 的 Qwen3-TTS 声码器", dir.display()));
        }
        let decoder = &root["decoder_config"];
        let heads = number(decoder, "num_attention_heads")?;
        if number(decoder, "num_key_value_heads")? != heads {
            return Err("声码器的注意力需要 K/V 头数与 Q 相同".into());
        }
        if number(decoder, "num_semantic_quantizers").unwrap_or(1) != 1 {
            return Err("声码器只支持 1 个语义码本".into());
        }
        let config = Self {
            sample_rate: number(&root, "output_sample_rate")? as u32,
            upsample: number(&root, "decode_upsample_rate")?,
            codebook_size: number(decoder, "codebook_size")?,
            codebook_dim: number(decoder, "codebook_dim")?,
            quantizers: number(decoder, "num_quantizers")?,
            latent: number(decoder, "latent_dim")?,
            hidden: number(decoder, "hidden_size")?,
            intermediate: number(decoder, "intermediate_size")?,
            layers: number(decoder, "num_hidden_layers")?,
            heads,
            head_dim: number(decoder, "head_dim")?,
            norm_eps: float(decoder, "rms_norm_eps")?,
            rope_theta: float(decoder, "rope_theta")?,
            sliding_window: number(decoder, "sliding_window")?,
            decoder_dim: number(decoder, "decoder_dim")?,
            upsample_rates: usizes(decoder, "upsample_rates")?,
            upsampling_ratios: usizes(decoder, "upsampling_ratios")?,
        };
        let total: usize = config
            .upsample_rates
            .iter()
            .chain(&config.upsampling_ratios)
            .product();
        if total != config.upsample || config.decoder_dim >> config.upsample_rates.len() == 0 {
            return Err("声码器的上采样倍数与配置不一致".into());
        }
        if config.codebook_dim % 2 != 0 || config.quantizers < 2 || config.head_dim % 2 != 0 {
            return Err("声码器的码本或注意力尺寸无效".into());
        }
        Ok(config)
    }
}
