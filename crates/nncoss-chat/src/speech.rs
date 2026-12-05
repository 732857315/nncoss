//! 对话中的朗读（`/speak` 与 `--speak`），命令行与终端界面共用：回答结束后在后台按句
//! 合成并播放（nncoss-tts），发出下一条消息时打断。语音模型取 model/ 下的 Qwen3-TTS。

use nncoss_tts::Narrator;
use nncoss_tts::cli::resolve_model;

use crate::commands::Speak;

#[derive(Default)]
pub struct Narration {
    narrator: Option<Narrator>,
    enabled: bool,
}

impl Narration {
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// 第一次用到时找语音模型与播放器（模型本身在第一次朗读时才加载）。
    fn narrator(&mut self) -> Result<&mut Narrator, String> {
        if self.narrator.is_none() {
            let directory = resolve_model(None)?;
            self.narrator = Some(Narrator::new(&directory)?);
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
