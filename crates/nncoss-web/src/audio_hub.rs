//! 语音工作台（`/audio`）：把独立 TTS 文本合成与 ASR 语音识别统一到同一工作台界面。
//!
//! 复用了与对话共享的 [`crate::Speech`] 与 [`crate::Hearing`] 实例（同一设备与缓存，
//! 绝不重复加载第二份模型）。

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use nncoss_tts::{DEFAULT_SPEAKER, Voice};

use crate::listen::{Heard, Hearing};
use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};
use crate::speech::Speech;

const MAX_CLIPS: usize = 12;

const SPEAKERS: &[(&str, &str)] = &[
    ("vivian", "Vivian（中文女声 · 默认）"),
    ("serena", "Serena（中文女声）"),
    ("uncle_fu", "Uncle Fu（中文男声）"),
    ("dylan", "Dylan（北京男声）"),
    ("eric", "Eric（四川男声）"),
    ("ryan", "Ryan（英文男声）"),
    ("aiden", "Aiden（英文男声）"),
    ("ono_anna", "Ono Anna（日语女声）"),
    ("sohee", "Sohee（韩语女声）"),
];

const LANGUAGES: &[(&str, &str)] = &[
    ("auto", "自动识别（auto）"),
    ("chinese", "中文（chinese）"),
    ("english", "英文（english）"),
    ("japanese", "日语（japanese）"),
    ("korean", "韩语（korean）"),
];

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Clone)]
struct TtsClip {
    id: u64,
    text: String,
    speaker: String,
    language: String,
    duration_secs: f64,
    rtf: f64,
    wav: Arc<Vec<u8>>,
}

#[derive(Default)]
struct AudioState {
    clips: VecDeque<TtsClip>,
    last_tts_id: Option<u64>,
    last_asr: Option<Heard>,
    tts_error: Option<String>,
    asr_error: Option<String>,
}

/// 语音工作台状态管理（共享 TTS 合成片段缓存与最近一次识别结果）。
pub struct AudioStudio {
    next_id: AtomicU64,
    state: Mutex<AudioState>,
}

impl Default for AudioStudio {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioStudio {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            state: Mutex::new(AudioState::default()),
        }
    }

    pub fn synthesize(&self, speech: Option<&Speech>, text: &str, speaker: &str, language: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            lock(&self.state).tts_error = Some("请输入要合成朗读的文字。".into());
            return;
        }
        let Some(speech) = speech else {
            lock(&self.state).tts_error =
                Some("未检测到 Qwen3-TTS 模型（下载方式见 docs/models.md）。".into());
            return;
        };
        let voice = Voice {
            speaker: if speaker.is_empty() {
                DEFAULT_SPEAKER.to_string()
            } else {
                speaker.to_string()
            },
            language: if language.is_empty() {
                "auto".to_string()
            } else {
                language.to_string()
            },
        };
        match speech.synthesize_with(trimmed, &voice) {
            Ok((wav, duration_secs, rtf)) => {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut st = lock(&self.state);
                if st.clips.len() >= MAX_CLIPS {
                    st.clips.pop_front();
                }
                st.clips.push_back(TtsClip {
                    id,
                    text: trimmed.to_string(),
                    speaker: voice.speaker,
                    language: voice.language,
                    duration_secs,
                    rtf,
                    wav,
                });
                st.last_tts_id = Some(id);
                st.tts_error = None;
            }
            Err(err) => {
                lock(&self.state).tts_error = Some(format!("合成失败：{err}"));
            }
        }
    }

    pub fn clip(&self, id: u64) -> Option<Arc<Vec<u8>>> {
        lock(&self.state)
            .clips
            .iter()
            .find(|c| c.id == id)
            .map(|c| Arc::clone(&c.wav))
    }

    pub fn transcribe(&self, hearing: Option<&Hearing>, filename: &str, bytes: &[u8]) {
        if bytes.is_empty() {
            lock(&self.state).asr_error = Some("请先选择一个音频文件。".into());
            return;
        }
        let Some(hearing) = hearing else {
            lock(&self.state).asr_error =
                Some("未检测到 Qwen3-ASR 模型（下载方式见 docs/models.md）。".into());
            return;
        };
        let name = if filename.is_empty() {
            "音频文件"
        } else {
            filename
        };
        match hearing.transcribe(name, bytes) {
            Ok(heard) => {
                let mut st = lock(&self.state);
                st.last_asr = Some(heard);
                st.asr_error = None;
            }
            Err(err) => {
                lock(&self.state).asr_error = Some(format!("识别失败：{err}"));
            }
        }
    }

    pub fn render_page(
        &self,
        speech: Option<&Speech>,
        hearing: Option<&Hearing>,
        shell_status: &ShellStatus,
    ) -> String {
        let (last_clip, last_asr, tts_err, asr_err) = {
            let st = lock(&self.state);
            let clip = st
                .last_tts_id
                .and_then(|id| st.clips.iter().find(|c| c.id == id).cloned());
            let asr = st
                .last_asr
                .as_ref()
                .map(|h| (h.text.clone(), h.notice.clone()));
            (clip, asr, st.tts_error.clone(), st.asr_error.clone())
        };

        let tts_pill = match speech {
            Some(s) => format!(
                "<span class=\"pill pill-good\">TTS 就绪 · {}</span>",
                escape_html(
                    &s.path()
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| s.path().display().to_string())
                )
            ),
            None => "<span class=\"pill pill-warn\">TTS 未安装</span>".into(),
        };
        let asr_pill = match hearing {
            Some(h) => format!(
                "<span class=\"pill pill-good\">ASR 就绪 · {}</span>",
                escape_html(
                    &h.path()
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| h.path().display().to_string())
                )
            ),
            None => "<span class=\"pill pill-warn\">ASR 未安装</span>".into(),
        };

        let mut html = shell::start(
            "语音工作台 · nncoss Studio",
            false,
            Section::Audio,
            "stage-scroll",
            shell_status,
        );
        html.push_str(&format!(
            "<header class=\"bar\">\
               <div class=\"bar-heading\">\
                 <h1>语音工作台</h1>\
                 {tts_pill}{asr_pill}\
               </div>\
               <div class=\"bar-actions\">\
                 <a class=\"action-link btn-sm btn-ghost\" href=\"/models\">查看语音模型</a>\
               </div>\
             </header>\n\
             <main class=\"workspace\">\n\
             <div class=\"grid-2\">\n"
        ));

        // 左侧：TTS 文本转语音卡片
        let current_speaker = last_clip
            .as_ref()
            .map(|c| c.speaker.as_str())
            .unwrap_or(DEFAULT_SPEAKER);
        let current_lang = last_clip
            .as_ref()
            .map(|c| c.language.as_str())
            .unwrap_or("auto");
        let default_text = last_clip
            .as_ref()
            .map(|c| c.text.as_str())
            .unwrap_or("欢迎使用吻灵枢统一多模态工作台，这是一段本地合成的中文语音测试。");

        let speaker_options: String = SPEAKERS
            .iter()
            .map(|(val, label)| {
                let sel = if *val == current_speaker {
                    " selected"
                } else {
                    ""
                };
                format!("<option value=\"{val}\"{sel}>{label}</option>")
            })
            .collect();
        let lang_options: String = LANGUAGES
            .iter()
            .map(|(val, label)| {
                let sel = if *val == current_lang {
                    " selected"
                } else {
                    ""
                };
                format!("<option value=\"{val}\"{sel}>{label}</option>")
            })
            .collect();

        let tts_disabled = if speech.is_some() { "" } else { " disabled" };
        html.push_str("<section class=\"card\">\n");
        html.push_str("<div class=\"card-head\"><h2 class=\"card-title\">文本转语音（Qwen3-TTS）</h2><span class=\"pill\">24 kHz WAV</span></div>\n");
        html.push_str("<p class=\"card-sub\">纯 Rust 多码本声码器合成，与对话朗读共享同一懒加载模型与缓存。</p>\n");
        if let Some(err) = tts_err {
            html.push_str(&format!(
                "<div class=\"banner banner-error\">{}</div>\n",
                escape_html(&err)
            ));
        }
        if speech.is_none() {
            html.push_str(
                "<div class=\"banner\">当前 <code>model/</code> 下未放置 Qwen3-TTS 模型包。请参考 <code>docs/models.md</code> 放置 <code>kind=tts</code> 的 <code>.nncoss</code> 或模型目录后重启 <code>nncoss web</code>。</div>\n",
            );
        }
        html.push_str(&format!(
            "<form class=\"field-grid\" method=\"post\" action=\"/audio/tts\">\n\
               <label class=\"field-label\">朗读文本\n\
                 <textarea name=\"text\" rows=\"4\" maxlength=\"2000\" placeholder=\"输入要合成的文字…\"{tts_disabled}>{}</textarea>\n\
               </label>\n\
               <div class=\"field-row\">\n\
                 <label class=\"field-label\">说话人<select name=\"speaker\"{tts_disabled}>{speaker_options}</select></label>\n\
                 <label class=\"field-label\">语言<select name=\"language\"{tts_disabled}>{lang_options}</select></label>\n\
               </div>\n\
               <div class=\"field-row\"><button class=\"btn-primary\" type=\"submit\"{tts_disabled}>合成语音</button></div>\n\
             </form>\n",
            escape_html(default_text),
        ));
        if let Some(clip) = last_clip {
            let stats = if clip.duration_secs > 0.0 {
                format!(
                    "音频 {:.2} s · RTF {:.2}x · {} / {}",
                    clip.duration_secs,
                    clip.rtf,
                    escape_html(&clip.speaker),
                    escape_html(&clip.language)
                )
            } else {
                format!(
                    "命中缓存 · {} / {}",
                    escape_html(&clip.speaker),
                    escape_html(&clip.language)
                )
            };
            html.push_str(&format!(
                "<div class=\"card card-inset\">\
                   <div class=\"card-head\"><span class=\"card-title\">合成结果</span><span class=\"muted\">{stats}</span></div>\
                   <audio class=\"audio-player\" controls autoplay src=\"/audio/tts/clip?id={id}\"></audio>\
                   <div class=\"field-row\">\
                     <a class=\"action-link btn-sm\" href=\"/audio/tts/clip?id={id}\" download=\"nncoss-tts-{id}.wav\">下载 WAV</a>\
                   </div>\
                 </div>\n",
                id = clip.id
            ));
        }
        html.push_str("</section>\n");

        // 右侧：ASR 语音识别卡片
        let asr_disabled = if hearing.is_some() { "" } else { " disabled" };
        html.push_str("<section class=\"card\">\n");
        html.push_str("<div class=\"card-head\"><h2 class=\"card-title\">语音转文字（Qwen3-ASR）</h2><span class=\"pill\">16 kHz Mono</span></div>\n");
        html.push_str("<p class=\"card-sub\">上传 WAV / M4A / MP3 / OGG 录音文件，识别结果可一键转入「智能对话」继续提问。</p>\n");
        if let Some(err) = asr_err {
            html.push_str(&format!(
                "<div class=\"banner banner-error\">{}</div>\n",
                escape_html(&err)
            ));
        }
        if hearing.is_none() {
            html.push_str(
                "<div class=\"banner\">当前 <code>model/</code> 下未放置 Qwen3-ASR 模型包。请参考 <code>docs/models.md</code> 放置 <code>kind=asr</code> 的 <code>.nncoss</code> 或模型目录后重启 <code>nncoss web</code>。</div>\n",
            );
        }
        html.push_str(&format!(
            "<form class=\"field-grid\" method=\"post\" action=\"/audio/asr\" enctype=\"multipart/form-data\">\n\
               <div class=\"file-drop\"><input type=\"file\" name=\"audio\" accept=\"audio/*\" required{asr_disabled}></div>\n\
               <div class=\"field-row\"><button class=\"btn-primary\" type=\"submit\"{asr_disabled}>上传并识别</button></div>\n\
             </form>\n"
        ));
        if let Some((text, notice)) = last_asr {
            html.push_str(&format!(
                "<div class=\"card card-inset\">\
                   <div class=\"card-head\"><span class=\"card-title\">识别结果</span><span class=\"muted\">{}</span></div>\
                   <div class=\"transcript-box\">{}</div>\
                   <form method=\"post\" action=\"/chat\">\
                     <input type=\"hidden\" name=\"prompt\" value=\"{}\">\
                     <button class=\"btn-sm btn-primary\" type=\"submit\">发往智能对话 →</button>\
                   </form>\
                 </div>\n",
                escape_html(&notice),
                escape_html(&text),
                escape_html(&text),
            ));
        }
        html.push_str("</section>\n");

        html.push_str("</div>\n</main>\n");
        html.push_str(shell::END);
        html
    }
}
