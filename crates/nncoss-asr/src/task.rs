//! 语音识别作为通用的 [`Task`]（见 nncoss_nn::task）：输入一段 WAV（任意采样率与声道，转成
//! 16 kHz 单声道），输出识别出的语言与文本。

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use nncoss_nn::task::{
    Options as LoadOptions, Output, Request, StreamChunk, Task, describe_fields,
};
use nncoss_nn::{Device, Source, package::precision_name};

use crate::{AsrModel, KIND, Options, SAMPLE_RATE};

const FIELDS: [(&str, &str); 4] = [
    (
        "language",
        "强制的语言（如 Chinese、English），默认由模型判断",
    ),
    ("context", "上下文（系统提示），例如专有名词"),
    (
        "max_new_tokens",
        "每块最多生成的 token 数，默认按音频长度估计",
    ),
    ("chunk_seconds", "长音频的分块长度（秒），默认 300"),
];

/// 加载 ASR 模型，作为 [`Task`]。
pub fn load_task(source: &Source, options: &LoadOptions) -> Result<Box<dyn Task>, String> {
    let device = Device::open_with(&options.device_options())?;
    Ok(Box::new(
        AsrModel::from_source(source, options.precision)?.on_device(device),
    ))
}

impl AsrModel {
    fn execute(
        &self,
        request: &Value,
        input: &[u8],
        mut on_chunk: Option<&mut dyn FnMut(&StreamChunk) -> bool>,
    ) -> Result<Output, String> {
        let names = FIELDS.map(|(name, _)| name);
        let request = Request::new(request, &names)?;
        let mut options = Options {
            language: request.string("language")?.map(str::to_string),
            context: request.string("context")?.unwrap_or_default().to_string(),
            max_new_tokens: request.usize("max_new_tokens")?,
            ..Options::default()
        };
        if let Some(seconds) = request.f32("chunk_seconds")? {
            options.chunk_seconds = seconds;
        }
        let audio = nncoss_audio::decode_wav(input)?;
        let samples = nncoss_audio::resample(&audio.mono(), audio.sample_rate, SAMPLE_RATE);
        let stop = AtomicBool::new(false);
        let mut chunk_index = 0usize;
        let result = self.transcribe_until(&samples, &options, &stop, |text| {
            if let Some(callback) = on_chunk.as_mut() {
                let chunk = StreamChunk::json(json!({
                    "index": chunk_index,
                    "text": text,
                }));
                chunk_index += 1;
                if !callback(&chunk) {
                    stop.store(true, Ordering::Relaxed);
                }
            }
        })?;
        Ok(Output::json(json!({
            "language": result.language,
            "text": result.text,
            "raw": result.raw,
            "tokens": result.tokens,
            "audio_seconds": result.audio_seconds,
            "truncated": result.truncated,
            "encode_seconds": result.encode_time.as_secs_f64(),
            "decode_seconds": result.decode_time.as_secs_f64(),
        })))
    }
}

impl Task for AsrModel {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        json!({
            "kind": KIND,
            "device": self.device().name(),
            "bit_exact": self.device().bit_exact(),
            "gpu_unsupported": self.gpu_unsupported(),
            "precision": precision_name(self.precision()),
            "sample_rate": SAMPLE_RATE,
            "languages": self.languages(),
            "request": describe_fields(&FIELDS),
            "input": "WAV 文件的字节（任意采样率与声道）",
            "output": {"language": "识别出的语言", "text": "文本", "raw": "每块模型的原始输出",
                       "tokens": "生成的 token 数", "audio_seconds": "音频时长",
                       "truncated": "是否因 token 上限截断"},
        })
    }

    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        self.execute(request, input, None)
    }

    fn run_stream(
        &self,
        request: &Value,
        input: &[u8],
        on_chunk: &mut dyn FnMut(&StreamChunk) -> bool,
    ) -> Result<Output, String> {
        self.execute(request, input, Some(on_chunk))
    }
}
