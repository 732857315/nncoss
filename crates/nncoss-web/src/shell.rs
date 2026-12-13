//! 统一工作台外壳（App Shell）：左侧导航轨、品牌标识与跨模态状态摘要。

use crate::markdown::escape_html;
use crate::style::STYLE;

/// 统一工作台的四个一级功能区。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Chat,
    Vision,
    Audio,
    Models,
}

/// 侧边栏展示的实时能力摘要（与模型中心共享同一计数口径）。
#[derive(Clone, Debug, Default)]
pub struct ShellStatus {
    pub vision_ready: bool,
    pub vision_streaming: bool,
    pub tts_ready: bool,
    pub asr_ready: bool,
    pub model_count: usize,
    pub gpu_available: bool,
    pub device_label: String,
}

const FAVICON: &str = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0%25' stop-color='%230f766e'/%3E%3Cstop offset='100%25' stop-color='%230284c7'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='8' fill='url(%23g)'/%3E%3Cpath d='M9 22V10h3l6.5 8V10H22v12h-3l-6.5-8v8H9z' fill='white'/%3E%3C/svg%3E";

const LOGO_SVG: &str = r##"<svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 19V5h3.2L15.8 14.4V5H19v14h-3.2L8.2 9.6V19H5z" fill="currentColor"/></svg>"##;
const ICON_CHAT: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>"##;
const ICON_VISION: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>"##;
const ICON_AUDIO: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>"##;
const ICON_MODELS: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>"##;

fn nav_link(
    href: &str,
    icon: &str,
    title: &str,
    desc: &str,
    badge: Option<(&str, bool)>,
    active: bool,
) -> String {
    let cls = if active {
        "nav-item active"
    } else {
        "nav-item"
    };
    let current = if active { " aria-current=\"page\"" } else { "" };
    let badge_html = match badge {
        Some((text, true)) => format!(
            "<span class=\"nav-badge live\">{}</span>",
            escape_html(text)
        ),
        Some((text, false)) => format!("<span class=\"nav-badge\">{}</span>", escape_html(text)),
        None => String::new(),
    };
    format!(
        "<a class=\"{cls}\" href=\"{href}\"{current}>{icon}\
         <span class=\"nav-meta\"><span class=\"nav-title\">{title}</span>\
         <span class=\"nav-desc\">{desc}</span></span>{badge_html}</a>"
    )
}

/// 生成统一 HTML 文档头、左侧导航轨，并开启主舞台容器 `<div class="stage ...">`。
pub fn start(
    title: &str,
    streaming: bool,
    active: Section,
    stage_class: &str,
    status: &ShellStatus,
) -> String {
    let vision_badge = if status.vision_streaming {
        Some(("LIVE", true))
    } else if status.vision_ready {
        Some(("就绪", false))
    } else {
        Some(("未配置", false))
    };
    let audio_badge = match (status.tts_ready, status.asr_ready) {
        (true, true) => Some(("TTS·ASR", false)),
        (true, false) => Some(("TTS", false)),
        (false, true) => Some(("ASR", false)),
        (false, false) => Some(("未配置", false)),
    };
    let model_count_text = (status.model_count > 0).then(|| status.model_count.to_string());
    let model_badge = model_count_text.as_deref().map(|t| (t, false));

    let body_attr = if streaming {
        " class=\"streaming\""
    } else {
        ""
    };
    let runtime_dot = if status.gpu_available {
        "dot good"
    } else {
        "dot warn"
    };
    let runtime_desc = if !status.device_label.is_empty() {
        escape_html(&status.device_label)
    } else if status.gpu_available {
        "Vulkan GPU + CPU · WASM 同构".to_string()
    } else {
        "CPU 多线程 · WASM 同构".to_string()
    };

    format!(
        "<!doctype html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>{}</title>\n\
         <link rel=\"icon\" href=\"{FAVICON}\">\n\
         {STYLE}\n</head>\n<body{body_attr}>\n\
         <div class=\"app\">\n\
         <aside class=\"rail\" aria-label=\"工作台导航\">\n\
           <a class=\"brand\" href=\"/\">\n\
             <span class=\"brand-mark\">{LOGO_SVG}</span>\n\
             <span class=\"brand-text\">\n\
               <div class=\"brand-name\">吻灵枢 · nncoss</div>\n\
               <div class=\"brand-sub\">Unified AI Studio</div>\n\
             </span>\n\
           </a>\n\
           <nav class=\"nav-group\">\n\
             <div class=\"nav-label\">工作台</div>\n\
             {}\n\
             {}\n\
             {}\n\
             {}\n\
           </nav>\n\
           <div class=\"rail-footer\">\n\
             <div class=\"rail-footer-title\"><span class=\"{runtime_dot}\"></span>统一运行时</div>\n\
             <div class=\"rail-footer-sub\">{runtime_desc}<br>纯 Rust · 零 JavaScript</div>\n\
           </div>\n\
         </aside>\n\
         <div class=\"stage {stage_class}\">\n",
        escape_html(title),
        nav_link(
            "/",
            ICON_CHAT,
            "智能对话",
            "LLM · 工具 · 联网 · 知识库",
            None,
            active == Section::Chat,
        ),
        nav_link(
            "/vision",
            ICON_VISION,
            "视觉质检",
            "追踪 · 坏果锁存 · Re-ID",
            vision_badge,
            active == Section::Vision,
        ),
        nav_link(
            "/audio",
            ICON_AUDIO,
            "语音工作台",
            "TTS 合成 · ASR 识别",
            audio_badge,
            active == Section::Audio,
        ),
        nav_link(
            "/models",
            ICON_MODELS,
            "模型中心",
            "本地模型 · 校验与切换",
            model_badge,
            active == Section::Models,
        ),
    )
}

/// 关闭主舞台与统一外壳。
pub const END: &str = "</div></div>\n</body>\n</html>\n";
