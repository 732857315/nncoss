//! 语音输入（没有 JavaScript）：输入框旁的文件选择（手机上可以直接录音）随表单以
//! `multipart/form-data` 上传；服务端解码（WAV 直接读，其他格式用 ffmpeg 或 afconvert）、
//! 转成 16 kHz 单声道，用 nncoss-asr 识别成文字，作为这一轮的消息。识别模型在第一次上传时
//! 加载，同一时间只识别一段。

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use nncoss_asr::{AsrModel, Options, SAMPLE_RATE};
use nncoss_nn::{Device, DeviceOptions};

pub struct Hearing {
    path: PathBuf,
    device: DeviceOptions,
    model: Mutex<Option<AsrModel>>,
}

/// 识别的结果。
pub struct Heard {
    pub text: String,
    /// 一行说明：文件、音频长度、语言与用时。
    pub notice: String,
}

impl Hearing {
    /// `path` 为 Qwen3-ASR 的模型包或模型目录（此时不加载，默认在 CPU 上运行）。
    pub fn new(path: &Path) -> Self {
        Self::new_on(path, DeviceOptions::default())
    }

    /// 同 [`Self::new`]，按 `device` 选择运行设备（与对话模型共享同一 Vulkan GPU）。
    pub fn new_on(path: &Path, device: DeviceOptions) -> Self {
        Self {
            path: path.to_path_buf(),
            device,
            model: Mutex::new(None),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 识别上传的音频（`name` 为浏览器给出的文件名，只用于说明）。
    pub fn transcribe(&self, name: &str, bytes: &[u8]) -> Result<Heard, String> {
        let samples =
            nncoss_audio::decode_mono(bytes, SAMPLE_RATE, Path::new(nncoss_asr::cli::SCRATCH_DIR))?;
        let mut model = self
            .model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if model.is_none() {
            let device = Device::open_with(&self.device)?;
            *model = Some(AsrModel::load(&self.path, None)?.on_device(device));
        }
        let model = model.as_ref().expect("刚刚加载");
        let started = Instant::now();
        let result = model.transcribe_until(
            &samples,
            &Options::default(),
            &AtomicBool::new(false),
            |_| {},
        )?;
        let text = result.text.trim().to_string();
        if text.is_empty() {
            return Err(format!("{name} 中没有识别出语音"));
        }
        let language = if result.language.is_empty() {
            String::new()
        } else {
            format!("，{}", result.language)
        };
        Ok(Heard {
            text,
            notice: format!(
                "语音 {name}（{:.1} s{language}，识别用时 {:.1} s）",
                result.audio_seconds,
                started.elapsed().as_secs_f64()
            ),
        })
    }
}
