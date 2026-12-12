//! 对话中的语音，命令行与终端界面共用：
//!
//! - 朗读（`/speak` 与 `--speak`）：回答结束后在后台按句合成并播放（nncoss-tts），发出下一条
//!   消息时打断。语音模型取 model/ 下的 Qwen3-TTS。
//! - 语音输入（`/listen <文件>` 与 `--listen`）：把音频文件识别成文字（nncoss-asr），作为这一轮
//!   的消息。识别模型取 model/ 下的 Qwen3-ASR，第一次用到时加载。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use nncoss_asr::{AsrModel, Options as AsrOptions};
use nncoss_nn::{Device, DeviceOptions};
use nncoss_tts::Narrator;
use nncoss_tts::cli::resolve_model;

use crate::commands::Speak;

#[derive(Default)]
pub struct Narration {
    narrator: Option<Narrator>,
    device: DeviceOptions,
    enabled: bool,
}

impl Narration {
    pub fn on_device(device: DeviceOptions) -> Self {
        Self {
            narrator: None,
            device,
            enabled: false,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// 第一次用到时找语音模型与播放器（模型本身在第一次朗读时才加载）。
    fn narrator(&mut self) -> Result<&mut Narrator, String> {
        if self.narrator.is_none() {
            let path = resolve_model(None)?;
            self.narrator = Some(Narrator::new_on(&path, self.device)?);
        }
        Ok(self.narrator.as_mut().expect("刚刚建立"))
    }

    /// 打开朗读，返回说明。
    pub fn enable(&mut self) -> Result<String, String> {
        let narrator = self.narrator()?;
        let notice = format!(
            "朗读：开（说话人 {}；{}发出新消息时停止朗读）",
            narrator.voice().speaker,
            if narrator.is_loaded() {
                ""
            } else {
                "第一次朗读时加载语音模型，需要几秒；"
            }
        );
        self.enabled = true;
        Ok(notice)
    }

    /// 处理 `/speak`，返回说明。
    pub fn command(&mut self, setting: Speak) -> Result<String, String> {
        match setting {
            Speak::Toggle if self.enabled => Ok(self.disable()),
            Speak::Toggle | Speak::Set(true) => self.enable(),
            Speak::Set(false) => Ok(self.disable()),
            Speak::List => {
                let narrator = self.narrator()?;
                let current = narrator.voice().speaker.clone();
                let speakers: Vec<String> = narrator
                    .speakers()
                    .into_iter()
                    .map(|name| {
                        if name == current {
                            format!("{name}（当前）")
                        } else {
                            name
                        }
                    })
                    .collect();
                Ok(format!("可用说话人：{}", speakers.join("、")))
            }
            Speak::Speaker(name) => {
                let name = self.narrator()?.set_speaker(&name)?;
                self.enabled = true;
                Ok(format!("朗读：开，说话人 {name}"))
            }
        }
    }

    fn disable(&mut self) -> String {
        self.enabled = false;
        self.interrupt();
        "朗读：关".into()
    }

    /// 新的一轮开始（或者生成被打断）：停止朗读。
    pub fn interrupt(&self) {
        if let Some(narrator) = &self.narrator {
            narrator.stop();
        }
    }

    /// 一轮结束：朗读回答（Markdown）。
    pub fn reply(&self, text: &str) {
        if let (true, Some(narrator)) = (self.enabled, &self.narrator) {
            narrator.speak(text);
        }
    }

    /// 正在加载、合成或播放。
    pub fn is_active(&self) -> bool {
        self.narrator.as_ref().is_some_and(Narrator::is_active)
    }

    /// 等朗读结束（非交互模式退出之前）。
    pub fn wait(&self) {
        if let Some(narrator) = &self.narrator {
            narrator.wait();
        }
    }

    /// 后台的错误（取走后清空）。
    pub fn take_error(&self) -> Option<String> {
        self.narrator.as_ref().and_then(Narrator::take_error)
    }

    /// `/info` 中的一项，例如“朗读 开（vivian）”。
    pub fn status(&self) -> String {
        match (&self.narrator, self.enabled) {
            (Some(narrator), true) => format!("朗读 开（{}）", narrator.voice().speaker),
            _ => "朗读 关".into(),
        }
    }
}

/// 语音输入：识别模型在第一次用到时加载，之后一直保留。
#[derive(Default)]
pub struct Listener {
    model: Option<AsrModel>,
    device: DeviceOptions,
}

/// 识别出的一段话。
pub struct Heard {
    pub text: String,
    pub language: String,
    pub seconds: f64,
}

impl Listener {
    pub fn on_device(device: DeviceOptions) -> Self {
        Self {
            model: None,
            device,
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.model.is_some()
    }

    /// 加载 model/ 下的识别模型（已加载时什么也不做）。
    pub fn load(&mut self) -> Result<&AsrModel, String> {
        if self.model.is_none() {
            let path = nncoss_asr::cli::resolve_model(None)?;
            let device = Device::open_with(&self.device)?;
            self.model = Some(AsrModel::load(&path, None)?.on_device(device));
        }
        Ok(self.model.as_ref().expect("刚刚加载"))
    }

    /// 识别音频文件（WAV 直接读，其他格式需要 ffmpeg 或 afconvert；没有加载时先加载）。
    /// `stop` 变为 true 时尽快停止并返回错误。
    pub fn transcribe(&mut self, path: &Path, stop: &AtomicBool) -> Result<Heard, String> {
        if !path.is_file() {
            return Err(format!("找不到音频文件 {}", path.display()));
        }
        let model = self.load()?;
        let samples = nncoss_asr::cli::load_audio(path)?;
        let result = model.transcribe_until(&samples, &AsrOptions::default(), stop, |_| {})?;
        if stop.load(Ordering::SeqCst) {
            return Err("已停止识别".into());
        }
        let text = result.text.trim();
        if text.is_empty() {
            return Err(format!("{} 中没有识别出语音", path.display()));
        }
        Ok(Heard {
            text: text.to_string(),
            language: result.language,
            seconds: result.audio_seconds,
        })
    }
}

/// `/listen` 的参数 → 文件路径：去掉两端的引号，还原终端拖入文件时的反斜杠转义，展开 `~/`。
pub fn audio_path(argument: &str) -> PathBuf {
    let argument = argument.trim();
    let quoted = ['"', '\''].iter().any(|quote| {
        argument.len() >= 2 && argument.starts_with(*quote) && argument.ends_with(*quote)
    });
    let text = if quoted {
        argument[1..argument.len() - 1].to_string()
    } else {
        let mut text = String::with_capacity(argument.len());
        let mut chars = argument.chars();
        while let Some(char) = chars.next() {
            match char {
                '\\' => text.extend(chars.next()),
                other => text.push(other),
            }
        }
        text
    };
    match (text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => PathBuf::from(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_paths_accept_quotes_and_escapes() {
        assert_eq!(audio_path(" a.wav "), PathBuf::from("a.wav"));
        assert_eq!(audio_path("'My Voice.m4a'"), PathBuf::from("My Voice.m4a"));
        assert_eq!(audio_path("\"录音 1.wav\""), PathBuf::from("录音 1.wav"));
        assert_eq!(
            audio_path("/tmp/My\\ Voice\\ \\(1\\).m4a"),
            PathBuf::from("/tmp/My Voice (1).m4a")
        );
        if let Some(home) = std::env::var_os("HOME") {
            assert_eq!(audio_path("~/a.wav"), Path::new(&home).join("a.wav"));
        }
    }
}
