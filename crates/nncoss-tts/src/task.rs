//! 语音合成作为通用的 [`Task`]（见 nncoss_nn::task）：输入文本与说话人，输出 WAV（或 f32 采样）。

use std::sync::atomic::AtomicBool;

use serde_json::{Value, json};

use nncoss_nn::task::{Options as LoadOptions, Output, Request, Task, describe_fields};
use nncoss_nn::{Device, Source, package::precision_name};

use crate::{DEFAULT_SPEAKER, KIND, Sampling, TtsModel, Voice, wav_bytes};

const FIELDS: [(&str, &str); 11] = [
    ("text", "要朗读的文本（必填），较长时按句合成"),
    ("speaker", "预置说话人，默认 vivian"),
    ("language", "auto（默认）、chinese、english……"),
    ("seed", "随机种子，默认 0"),
    (
        "temperature",
        "第 0 码本的温度，默认取模型的 generation_config.json",
    ),
    ("top_k", "第 0 码本的 top-k"),
    ("top_p", "第 0 码本的 top-p"),
    ("greedy", "全部取概率最大的码（对拍用），默认 false"),
    ("max_frames", "每句最多的帧数（每帧 80 ms）"),
    (
        "format",
        "输出字节的格式：wav（16 位 PCM，默认）或 f32（小端 f32 采样）",
    ),
    ("codes", "在 JSON 中附上每句生成的码，默认 false"),
];

/// 加载 TTS 模型，作为 [`Task`]。
pub fn load_task(source: &Source, options: &LoadOptions) -> Result<Box<dyn Task>, String> {
    let device = Device::open(options.device)?;
    Ok(Box::new(
        TtsModel::from_source(source, options.precision)?.on_device(device),
    ))
}

impl Task for TtsModel {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        json!({
            "kind": KIND,
            "device": self.device().name(),
            "gpu_unsupported": self.gpu_unsupported(),
            "precision": precision_name(self.precision()),
            "sample_rate": self.sample_rate(),
            "speakers": self.speakers(),
            "languages": self.languages(),
            "request": describe_fields(&FIELDS),
            "input": "不用",
            "output": {"bytes": "WAV 或 f32 采样（见 format）", "sample_rate": "采样率",
                       "frames": "帧数", "seconds": "音频时长", "truncated": "是否达到帧数上限",
                       "codes": "每句的码（codes 为 true 时）"},
        })
    }

    fn run(&self, request: &Value, _input: &[u8]) -> Result<Output, String> {
        let names = FIELDS.map(|(name, _)| name);
        let request = Request::new(request, &names)?;
        let text = request.string("text")?.ok_or("缺少 text")?;
        let voice = Voice {
            speaker: request
                .string("speaker")?
                .unwrap_or(DEFAULT_SPEAKER)
                .to_string(),
            language: request.string("language")?.unwrap_or("auto").to_string(),
        };
        let mut sampling = self.default_sampling();
        if request.bool("greedy")?.unwrap_or(false) {
            sampling = Sampling::greedy(sampling.max_frames);
        }
        if let Some(value) = request.f32("temperature")? {
            sampling.temperature = value;
        }
        if let Some(value) = request.usize("top_k")? {
            sampling.top_k = value;
        }
        if let Some(value) = request.f32("top_p")? {
            sampling.top_p = value;
        }
        if let Some(value) = request.usize("max_frames")? {
            sampling.max_frames = value;
        }
        sampling.seed = request.u64("seed")?.unwrap_or(0);
        let float = match request.string("format")?.unwrap_or("wav") {
            "wav" => false,
            "f32" => true,
            other => return Err(format!("format 只能是 wav 或 f32，不是 {other}")),
        };
        let mut codes = Vec::new();
        let speech = self.synthesize_sentences(
            text,
            &voice,
            &sampling,
            &AtomicBool::new(false),
            |spoken| {
                codes.push(spoken.speech.codes.clone());
                true
            },
        )?;
        let bytes = if float {
            speech
                .samples
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        } else {
            wav_bytes(&speech.samples, speech.sample_rate)
        };
        let mut json = json!({
            "sample_rate": speech.sample_rate,
            "frames": speech.frames,
            "seconds": speech.duration().as_secs_f64(),
            "truncated": speech.truncated,
            "generate_seconds": speech.generate_time.as_secs_f64(),
            "decode_seconds": speech.decode_time.as_secs_f64(),
        });
        if request.bool("codes")?.unwrap_or(false) {
            json["codes"] = json!(codes);
        }
        Ok(Output { json, bytes })
    }
}
