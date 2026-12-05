//! 文本转语音（TTS）：在 CPU 上运行 Qwen3-TTS-12Hz（CustomVoice，预置说话人）。
//!
//! 直接读取 Hugging Face 上的模型目录（config.json、model.safetensors、vocab.json、merges.txt
//! 与 speech_tokenizer/），不需要 Python 或预先转换：
//!
//! - talker（28 层 Qwen3）与多码本预测器（5 层 Qwen3）在加载时逐层转成 nncoss-llm 模型，
//!   默认 INT8（与 `nncoss train --save int8` 相同的 Q8_0 分块），用 nncoss-llm 的 CPU 推理；
//! - 文本投影与声码器（RVQ 还原、滑动窗口 Transformer、ConvNeXt 与 SnakeBeta 卷积上采样）
//!   保持 f32，由 nncoss-nn 的通用层组成。
//!
//! 权重读取、分词器、各种层与 HF 解码器的加载都在 nncoss-nn，WAV 与播放在 nncoss-audio；
//! 这里只描述 Qwen3-TTS 的各部分怎样连接。
//!
//! 输出 24 kHz 单声道波形；[`write_wav`] 写成 16 位 PCM 的 WAV 文件。

pub mod cli;
mod codec;
mod config;
mod narrator;
mod talker;
pub mod text;

use std::path::{Path, PathBuf};

use nncoss_nn::tokenizer::{self, PreTokenizer, Tokenizer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub use codec::{CHUNK_FRAMES, CONTEXT_FRAMES, SpeechDecoder};
pub use config::{CodecConfig, GenerationDefaults, TalkerConfig};
pub use narrator::Narrator;
pub use nncoss_audio::{Player, player, read_wav, wav_bytes, write_wav};
pub use nncoss_llm::WritePrecision;
pub use talker::{Generated, Sampling, Talker};

/// 默认的说话人（中文女声）。
pub const DEFAULT_SPEAKER: &str = "vivian";

/// 由模型目录下的 vocab.json、merges.txt 与 tokenizer_config.json 建立分词器。官方 qwen-tts
/// 以 `fix_mistral_regex=True` 加载，在它固定的 transformers 4.57.3 下换成修正后的预分词正则，
/// 官方推理与微调用的都是它，这里保持一致（见 docs/decisions.md）。
pub fn load_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    tokenizer::load_tokenizer(dir, Some(&PreTokenizer::MistralFixed))
}

/// 一次合成的选项。
#[derive(Debug, Clone)]
pub struct Voice {
    /// 预置说话人（不区分大小写）。
    pub speaker: String,
    /// 语言：auto 或 chinese、english 等（见 [`TtsModel::languages`]）。
    pub language: String,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            speaker: DEFAULT_SPEAKER.to_string(),
            language: "auto".to_string(),
        }
    }
}

/// 一次合成的结果与耗时。
#[derive(Debug, Clone, Default)]
pub struct Speech {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub frames: usize,
    /// 达到帧数上限而截断。
    pub truncated: bool,
    pub generate_time: Duration,
    pub decode_time: Duration,
}

impl Speech {
    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples.len() as f64 / self.sample_rate.max(1) as f64)
    }

    /// 实时率：计算耗时 / 音频时长（小于 1 表示比实时快）。
    pub fn real_time_factor(&self) -> f64 {
        let audio = self.duration().as_secs_f64();
        if audio == 0.0 {
            return 0.0;
        }
        (self.generate_time + self.decode_time).as_secs_f64() / audio
    }
}

pub struct TtsModel {
    directory: PathBuf,
    tokenizer: Tokenizer,
    talker: Talker,
    decoder: SpeechDecoder,
    defaults: GenerationDefaults,
    precision: WritePrecision,
}

impl TtsModel {
    /// 加载 Hugging Face 格式的 Qwen3-TTS-12Hz 模型目录。`precision` 为 talker 与预测器的
    /// 存储方式：`Int8`（默认，约 0.5 GB 内存）或 `F32`（与参考实现对拍用）。
    pub fn load(directory: &Path, precision: WritePrecision) -> Result<Self, String> {
        let config = TalkerConfig::load(directory)?;
        if !config.model_type.is_empty() && config.model_type != "custom_voice" {
            return Err(format!(
                "目前只支持预置说话人的 CustomVoice 模型，此模型为 {}",
                config.model_type
            ));
        }
        let tokenizer = load_tokenizer(directory)?;
        let decoder = SpeechDecoder::load(&directory.join("speech_tokenizer"))?;
        if decoder.quantizers() != config.code_groups {
            return Err("声码器的码本个数与 talker 不一致".into());
        }
        let talker = Talker::load(directory, config, precision)?;
        Ok(Self {
            directory: directory.to_path_buf(),
            tokenizer,
            talker,
            decoder,
            defaults: GenerationDefaults::load(directory),
            precision,
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn precision(&self) -> WritePrecision {
        self.precision
    }

    pub fn sample_rate(&self) -> u32 {
        self.decoder.sample_rate()
    }

    pub fn speakers(&self) -> Vec<String> {
        self.talker.config().speakers.keys().cloned().collect()
    }

    pub fn languages(&self) -> Vec<String> {
        self.talker.config().language_names()
    }

    /// 模型自带的默认采样参数（generation_config.json）。
    pub fn default_sampling(&self) -> Sampling {
        Sampling::from_defaults(&self.defaults)
    }

    pub fn talker(&self) -> &Talker {
        &self.talker
    }

    pub fn decoder(&self) -> &SpeechDecoder {
        &self.decoder
    }

    /// 官方的输入格式：`<|im_start|>assistant\n{文本}<|im_end|>\n<|im_start|>assistant\n`。
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        let prompt = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|error| format!("分词失败：{error}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// 生成一句话的码（每帧 16 个）。
    pub fn generate_codes(
        &self,
        text: &str,
        voice: &Voice,
        sampling: &Sampling,
    ) -> Result<Generated, String> {
        self.generate_until(text, voice, sampling, &AtomicBool::new(false))
    }

    /// 同 [`generate_codes`](Self::generate_codes)，`stop` 变为 true 时在下一帧停止。
    fn generate_until(
        &self,
        text: &str,
        voice: &Voice,
        sampling: &Sampling,
        stop: &AtomicBool,
    ) -> Result<Generated, String> {
        let tokens = self.tokenize(text)?;
        self.talker.generate(
            &tokens,
            Some(&voice.speaker),
            &voice.language,
            sampling,
            |_| !stop.load(Ordering::Relaxed),
        )
    }

    /// 合成一句话：生成码后按官方的分块方式解码成波形。
    pub fn synthesize(
        &self,
        text: &str,
        voice: &Voice,
        sampling: &Sampling,
    ) -> Result<Speech, String> {
        self.synthesize_until(text, voice, sampling, &AtomicBool::new(false))
    }

    fn synthesize_until(
        &self,
        text: &str,
        voice: &Voice,
        sampling: &Sampling,
        stop: &AtomicBool,
    ) -> Result<Speech, String> {
        let started = Instant::now();
        let generated = self.generate_until(text, voice, sampling, stop)?;
        let generate_time = started.elapsed();
        if stop.load(Ordering::Relaxed) {
            return Ok(Speech {
                sample_rate: self.sample_rate(),
                generate_time,
                ..Speech::default()
            });
        }
        let started = Instant::now();
        let samples = self.decoder.decode(&generated.codes)?;
        Ok(Speech {
            frames: generated.codes.len() / self.decoder.quantizers(),
            samples,
            sample_rate: self.sample_rate(),
            truncated: generated.truncated,
            generate_time,
            decode_time: started.elapsed(),
        })
    }

    /// 合成较长的文本：按句切开（见 [`text::sentences`]）逐句合成，每得到一句的波形就调用
    /// 一次 `on_sentence`，它返回 false 或 `stop` 变为 true 时停止（`stop` 在生成的每一帧检查）。
    /// 句子之间不另加停顿（每句自带首尾静音）。返回全部句子连起来的语音。
    pub fn synthesize_sentences(
        &self,
        text: &str,
        voice: &Voice,
        sampling: &Sampling,
        stop: &AtomicBool,
        mut on_sentence: impl FnMut(Spoken) -> bool,
    ) -> Result<Speech, String> {
        let mut total = Speech {
            sample_rate: self.sample_rate(),
            ..Speech::default()
        };
        let sentences = text::sentences(text);
        for (index, sentence) in sentences.iter().enumerate() {
            let mut sampling = sampling.clone();
            sampling.seed = sampling.seed.wrapping_add(index as u64);
            let speech = self.synthesize_until(sentence, voice, &sampling, stop)?;
            if stop.load(Ordering::Relaxed) {
                break;
            }
            total.samples.extend_from_slice(&speech.samples);
            total.frames += speech.frames;
            total.truncated |= speech.truncated;
            total.generate_time += speech.generate_time;
            total.decode_time += speech.decode_time;
            let spoken = Spoken {
                index,
                count: sentences.len(),
                text: sentence,
                speech: &speech,
            };
            if !on_sentence(spoken) {
                break;
            }
        }
        Ok(total)
    }
}

/// [`TtsModel::synthesize_sentences`] 中合成完的一句。
pub struct Spoken<'a> {
    /// 第几句（从 0 开始）与总句数。
    pub index: usize,
    pub count: usize,
    pub text: &'a str,
    pub speech: &'a Speech,
}

/// 在常见位置查找 Qwen3-TTS 模型目录：`model/` 下名字含 “TTS” 且有 config.json 与
/// speech_tokenizer/ 的子目录（优先 CustomVoice）。
pub fn find_model(root: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            name.to_uppercase().contains("TTS")
                && path.join("config.json").is_file()
                && path.join("speech_tokenizer").is_dir()
        })
        .collect();
    found.sort_by_key(|path| {
        let name = path.to_string_lossy().to_lowercase();
        (!name.contains("customvoice"), name)
    });
    found.into_iter().next()
}
