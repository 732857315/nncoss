//! 语音识别（ASR）：在 CPU、GPU 或 WASM 上运行 Qwen3-ASR（已验证 0.6B；尺寸都从配置读取）。
//!
//! 直接读取 Hugging Face 上的模型目录（config.json、model.safetensors、vocab.json、merges.txt、
//! preprocessor_config.json），不需要 Python；也可以先用 [`pack`] 生成 nncoss 模型包
//! （`.nncoss`，文本解码器已转换好，加载更快），两者用同一份加载代码：
//!
//! - 音频：16 kHz 单声道 → Whisper 的 128 维对数梅尔特征（nncoss-audio）；
//! - 音频编码器：卷积下采样 + 18 层 Transformer，f32，由 nncoss-nn 的通用层组成（见 [`encoder`]）；
//! - 文本解码器（28 层 Qwen3）在加载时逐层转成 nncoss-llm 模型，默认 INT8；提示中的
//!   `<|audio_pad|>` 换成编码器的输出，以嵌入向量输入，贪心解码。
//!
//! 输出 `language X<asr_text>文本`，解析成语言与文本；长音频在安静处切块逐块识别。
//!
//! 设备（[`AsrModel::on_device`]）只影响在哪里计算：编码器用 nncoss-nn 各层的 `run`，文本
//! 解码器用 nncoss-nn 的 [`Decoder`] 会话，这里没有针对设备的代码。

pub mod cli;
mod config;
pub mod encoder;
mod task;
pub mod text;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use nncoss_audio::MelSpectrogram;
use nncoss_nn::clock::Stopwatch;
use nncoss_nn::config::{ids_of, usize_of};
use nncoss_nn::tokenizer::{self, PreTokenizer, Tokenizer};
use nncoss_nn::{Decoder, DecoderSession, Device, Packed, Source, build_causal_lm};

pub use config::{AsrConfig, EncoderConfig, encoder_positions, normalize_language};
pub use encoder::AudioEncoder;
pub use nncoss_llm::WritePrecision;
pub use task::load_task;

/// 模型包中记录的种类。
pub const KIND: &str = "asr";
/// 模型的采样率。
pub const SAMPLE_RATE: u32 = 16_000;
/// 默认的分块长度（秒）。官方允许 20 分钟一块；CPU 上分得短一些，内存与等待时间都更少。
pub const DEFAULT_CHUNK_SECONDS: f32 = 300.0;
const ASR_TEXT: &str = "<asr_text>";

/// 一次识别的选项。
#[derive(Debug, Clone)]
pub struct Options {
    /// 强制的语言（如 Chinese、English）；None 时由模型判断并输出。
    pub language: Option<String>,
    /// 上下文（系统提示），例如专有名词，帮助识别。
    pub context: String,
    /// 每块最多生成的 token 数；None 时按音频长度估计。
    pub max_new_tokens: Option<usize>,
    /// 长音频的分块长度（秒）。
    pub chunk_seconds: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            language: None,
            context: String::new(),
            max_new_tokens: None,
            chunk_seconds: DEFAULT_CHUNK_SECONDS,
        }
    }
}

/// 识别结果。
#[derive(Debug, Clone, Default)]
pub struct Transcription {
    /// 识别出的语言（多块不同时以逗号连接；无语音时为空）。
    pub language: String,
    pub text: String,
    /// 每块模型的原始输出。
    pub raw: Vec<String>,
    pub audio_seconds: f64,
    /// 生成的 token 数。
    pub tokens: usize,
    /// 特征与音频编码器用时。
    pub encode_time: Duration,
    /// 文本解码器的 prefill 与生成用时。
    pub decode_time: Duration,
    /// 达到 token 上限而截断。
    pub truncated: bool,
}

impl Transcription {
    /// 实时率：计算用时 / 音频时长。
    pub fn real_time_factor(&self) -> f64 {
        if self.audio_seconds == 0.0 {
            return 0.0;
        }
        (self.encode_time + self.decode_time).as_secs_f64() / self.audio_seconds
    }
}

pub struct AsrModel {
    path: PathBuf,
    config: AsrConfig,
    tokenizer: Tokenizer,
    mel: MelSpectrogram,
    encoder: AudioEncoder,
    decoder: Decoder,
    eos: Vec<u32>,
    precision: WritePrecision,
    device: Device,
}

impl AsrModel {
    /// 加载 Qwen3-ASR：Hugging Face 的模型目录或 nncoss 模型包。`precision` 为文本解码器的
    /// 存储方式：`Int8` 或 `F32`（与参考实现对拍用）；None 时模型包按包中的，目录按 INT8。
    pub fn load(path: &Path, precision: Option<WritePrecision>) -> Result<Self, String> {
        Self::from_source(&Source::open(path)?, precision)
    }

    pub fn from_source(source: &Source, precision: Option<WritePrecision>) -> Result<Self, String> {
        source.expect_kind(KIND)?;
        let precision = source.precision(precision);
        let config = AsrConfig::load(source)?;
        // 官方以 fix_mistral_regex=True 加载分词器（与 Qwen3-TTS 相同）。
        let tokenizer = tokenizer::load_tokenizer(source, Some(&PreTokenizer::MistralFixed))?;
        let weights = source.weights("model.safetensors")?;
        let thinker = weights.scope("thinker");
        let encoder = AudioEncoder::load(&thinker.scope("audio_tower"), &config.encoder)?;
        let root = source.json("config.json")?;
        let text = &root["thinker_config"]["text_config"];
        let max_context = usize_of(text, "max_position_embeddings").unwrap_or(32_768);
        let decoder = build_causal_lm(
            &thinker.scope("model"),
            &thinker,
            "lm_head.weight",
            &config.text,
            text["tie_word_embeddings"].as_bool().unwrap_or(false),
            max_context,
            precision,
        )?;
        let mut eos = source
            .json("generation_config.json")
            .map(|value| ids_of(&value, "eos_token_id"))
            .unwrap_or_default();
        if eos.is_empty() {
            eos = ["<|im_end|>", "<|endoftext|>"]
                .iter()
                .filter_map(|token| tokenizer.token_to_id(token))
                .collect();
        }
        Ok(Self {
            path: source.path().to_path_buf(),
            mel: MelSpectrogram::new(config.mel.clone())?,
            config,
            tokenizer,
            encoder,
            decoder: Decoder::from(decoder),
            eos,
            precision,
            device: Device::Cpu,
        })
    }

    /// 在 `device` 上计算（默认 CPU）。文本解码器现在上传，编码器的权重在第一次用到时上传。
    pub fn on_device(mut self, device: Device) -> Self {
        self.decoder.prepare(&device);
        self.device = device;
        self
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// 文本解码器 GPU 不支持时的原因（这时它在 CPU 上运行）。
    pub fn gpu_unsupported(&self) -> Option<String> {
        self.decoder.gpu_unsupported(&self.device)
    }

    /// 模型目录或模型包的路径。
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn config(&self) -> &AsrConfig {
        &self.config
    }

    pub fn precision(&self) -> WritePrecision {
        self.precision
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// 可以强制的语言。
    pub fn languages(&self) -> &[String] {
        &self.config.languages
    }

    /// 与官方相同的音量处理：峰值超过 1 时整体缩小，再截到 [−1, 1]。
    pub fn normalize(samples: &[f32]) -> Vec<f32> {
        let peak = samples
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        let peak = if peak > 1.0 { peak } else { 1.0 };
        samples
            .iter()
            .map(|value| (value / peak).clamp(-1.0, 1.0))
            .collect()
    }

    /// 对数梅尔特征（[帧][mels]），帧数为采样数 / 160。
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        self.mel.whisper_log_mel(samples)
    }

    /// 音频编码器的输出（[位置][hidden]）。
    pub fn encode(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        self.encoder.forward(&self.features(samples), &self.device)
    }

    /// 提示的 token：系统提示（上下文）、`positions` 个音频占位符与助手的开头；强制语言时
    /// 再接上 `language X<asr_text>`。
    pub fn prompt_tokens(
        &self,
        context: &str,
        positions: usize,
        language: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        let mut prompt = format!(
            "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>{}<|audio_end|><|im_end|>\n<|im_start|>assistant\n",
            "<|audio_pad|>".repeat(positions)
        );
        if let Some(language) = language {
            prompt.push_str(&format!("language {language}{ASR_TEXT}"));
        }
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|error| format!("分词失败：{error}"))?;
        let tokens = encoding.get_ids().to_vec();
        let pads = tokens
            .iter()
            .filter(|id| **id == self.config.audio_pad)
            .count();
        if pads != positions {
            return Err(format!(
                "提示中的音频占位符有 {pads} 个，应为 {positions} 个（上下文中不能含特殊 token）"
            ));
        }
        Ok(tokens)
    }

    /// 提示的输入嵌入：普通 token 查嵌入表，音频占位符依次换成编码器的输出。
    pub fn prompt_embeddings(&self, tokens: &[u32], audio: &[f32]) -> Result<Vec<f32>, String> {
        let hidden = self.config.text.hidden;
        let mut embeddings = vec![0.0; tokens.len() * hidden];
        let mut rows = audio.chunks_exact(hidden);
        for (token, row) in tokens.iter().zip(embeddings.chunks_exact_mut(hidden)) {
            if *token == self.config.audio_pad {
                row.copy_from_slice(rows.next().ok_or("音频编码器的输出少于占位符")?);
            } else {
                self.decoder
                    .model()
                    .embedding_into(*token, row)
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(embeddings)
    }

    /// 是否为结束符（generation_config.json 的 eos_token_id）。
    pub fn is_end(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }

    /// 文本解码器的会话，最多 `max_context` 个位置（0 为模型的上限）。
    pub fn new_session(&self, max_context: usize) -> Result<DecoderSession, String> {
        self.decoder.session(&self.device, max_context)
    }

    /// 由提示嵌入贪心生成，直到结束符、`max_tokens` 或 `stop`。`on_token` 每得到一个 token
    /// 调用一次。返回 (生成的 token, 是否因上限截断)。
    pub fn generate(
        &self,
        embeddings: &[f32],
        max_tokens: usize,
        stop: &AtomicBool,
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, bool), String> {
        let positions = embeddings.len() / self.config.text.hidden;
        let needed = positions
            .saturating_add(max_tokens)
            .min(self.decoder.config().max_context);
        let mut session = self.new_session(needed)?;
        session.prefill_embeddings(embeddings)?;
        let mut tokens = Vec::new();
        while tokens.len() < max_tokens {
            if stop.load(Ordering::Relaxed) {
                return Ok((tokens, false));
            }
            let token = argmax(session.last_logits()?);
            if self.is_end(token) {
                return Ok((tokens, false));
            }
            tokens.push(token);
            on_token(token);
            if tokens.len() < max_tokens {
                session.decode(token)?;
            }
        }
        Ok((tokens, true))
    }

    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String, String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|error| format!("解码 token 失败：{error}"))
    }

    /// 识别一段 16 kHz 单声道音频。
    pub fn transcribe(&self, samples: &[f32], options: &Options) -> Result<Transcription, String> {
        self.transcribe_until(samples, options, &AtomicBool::new(false), |_| {})
    }

    /// 同 [`transcribe`](Self::transcribe)，`stop` 变为 true 时尽快停止；每块识别完调用一次
    /// `on_chunk(这一块的文本)`。
    pub fn transcribe_until(
        &self,
        samples: &[f32],
        options: &Options,
        stop: &AtomicBool,
        mut on_chunk: impl FnMut(&str),
    ) -> Result<Transcription, String> {
        let language = options
            .language
            .as_deref()
            .map(|name| self.config.language(name))
            .transpose()?;
        if options.context.contains("<|") {
            return Err("上下文中不能含特殊 token".into());
        }
        let samples = Self::normalize(samples);
        let mut result = Transcription {
            audio_seconds: samples.len() as f64 / SAMPLE_RATE as f64,
            ..Transcription::default()
        };
        let mut languages = Vec::new();
        let chunk_seconds = options.chunk_seconds.max(1.0);
        for (chunk, _) in text::split_audio(&samples, SAMPLE_RATE, chunk_seconds) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let started = Stopwatch::start();
            let audio = self.encode(&chunk)?;
            let positions = audio.len() / self.config.text.hidden;
            let tokens = self.prompt_tokens(&options.context, positions, language.as_deref())?;
            let embeddings = self.prompt_embeddings(&tokens, &audio)?;
            result.encode_time += started.elapsed();
            let started = Stopwatch::start();
            let seconds = chunk.len() as f64 / SAMPLE_RATE as f64;
            let budget = options
                .max_new_tokens
                .unwrap_or(64 + (seconds * 12.0).ceil() as usize);
            let (generated, truncated) = self.generate(&embeddings, budget, stop, |_| {})?;
            result.decode_time += started.elapsed();
            result.tokens += generated.len();
            result.truncated |= truncated;
            let raw = self.decode_tokens(&generated)?;
            let (chunk_language, chunk_text) = text::parse_output(&raw, language.as_deref());
            on_chunk(&chunk_text);
            languages.push(chunk_language);
            result.text.push_str(&chunk_text);
            result.raw.push(raw);
        }
        result.language = text::merge_languages(&languages);
        Ok(result)
    }
}

/// 最大值的下标（相同时取最前，与 torch.argmax 一致）。
pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

/// 由 Hugging Face 模型目录生成 nncoss 模型包，文本解码器按 `precision` 预先转换好。包中只有
/// 加载时实际读过的内容（见 [`nncoss_nn::package`]）。
pub fn pack(directory: &Path, output: &Path, precision: WritePrecision) -> Result<Packed, String> {
    nncoss_nn::pack(directory, output, KIND, |source| {
        AsrModel::from_source(source, Some(precision))
    })
}

/// 在 `root` 下查找 Qwen3-ASR：ASR 的模型包，或名字含 “ASR”、有 config.json 与
/// preprocessor_config.json 的模型目录。优先较小的 0.6B，同一模型优先模型包。
pub fn find_model(root: &Path) -> Option<PathBuf> {
    let mut found = nncoss_nn::find_models(root, KIND, |path| {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        name.to_uppercase().contains("ASR")
            && path.join("config.json").is_file()
            && path.join("preprocessor_config.json").is_file()
    });
    found.sort_by_key(|path| !path.to_string_lossy().to_lowercase().contains("0.6b"));
    found.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY]), 0);
        assert_eq!(AsrModel::normalize(&[2.0, -4.0]), [0.5, -1.0]);
        assert_eq!(AsrModel::normalize(&[0.5, -1.5]), [0.5 / 1.5, -1.0]);
    }
}
