//! 统一工作台外壳（App Shell）：左侧导航轨、商业级多对话列表、运行时状态与一键主题切换。

use crate::markdown::escape_html;
use crate::style::STYLE;

/// 统一工作台的六个一级功能区。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Chat,
    Vision,
    Audio,
    Train,
    Models,
    Plugins,
}

/// 界面外观主题（存于 Cookie，全站一键切换，零 JS）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Theme {
    #[default]
    Auto,
    Light,
    Dark,
}

impl Theme {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            "light" => Self::Light,
            "dark" => Self::Dark,
            _ => Self::Auto,
        }
    }
}

/// 左侧栏显示的单个会话摘要。
#[derive(Clone, Debug)]
pub struct ThreadSummary {
    pub id: u64,
    pub title: String,
    pub turns: usize,
    pub active: bool,
}

/// 侧边栏展示的实时能力摘要（与模型中心共享同一计数口径）。
#[derive(Clone, Debug, Default)]
pub struct ShellStatus {
    pub reader_chat: bool,
    pub vision_ready: bool,
    pub vision_streaming: bool,
    pub tts_ready: bool,
    pub asr_ready: bool,
    pub train_running: bool,
    pub model_count: usize,
    pub gpu_available: bool,
    pub device_label: String,
    pub theme: Theme,
    pub current_path: String,
    pub threads: Vec<ThreadSummary>,
}

const FAVICON: &str = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0%25' stop-color='%230f766e'/%3E%3Cstop offset='100%25' stop-color='%230284c7'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='8' fill='url(%23g)'/%3E%3Cpath d='M9 22V10h3l6.5 8V10H22v12h-3l-6.5-8v8H9z' fill='white'/%3E%3C/svg%3E";

const LOGO_SVG: &str = r##"<svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 19V5h3.2L15.8 14.4V5H19v14h-3.2L8.2 9.6V19H5z" fill="currentColor"/></svg>"##;
const ICON_CHAT: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>"##;
const ICON_VISION: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>"##;
const ICON_AUDIO: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>"##;
const ICON_TRAIN: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>"##;
const ICON_MODELS: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>"##;
const ICON_PLUGINS: &str = r##"<svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 22v-5"/><path d="M9 8V2"/><path d="M15 8V2"/><path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z"/></svg>"##;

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

fn render_threads(threads: &[ThreadSummary], current_path: &str) -> String {
    let next = if current_path.is_empty() {
        "/"
    } else {
        current_path
    };
    let mut rows = String::new();
    for item in threads {
        let row_cls = if item.active {
            "thread-row active"
        } else {
            "thread-row"
        };
        let count = if item.turns > 0 {
            format!("<span class=\"nav-badge\">{}</span>", item.turns)
        } else {
            String::new()
        };
        let del = if !item.active {
            format!(
                "<form method=\"post\" action=\"/chat/delete\">\
                   <input type=\"hidden\" name=\"id\" value=\"{}\">\
                   <input type=\"hidden\" name=\"next\" value=\"{}\">\
                   <button class=\"thread-del\" type=\"submit\" title=\"删除此会话\" aria-label=\"删除此会话\">×</button>\
                 </form>",
                item.id,
                escape_html(next),
            )
        } else {
            String::new()
        };
        rows.push_str(&format!(
            "<div class=\"{row_cls}\">\
               <form class=\"thread-select\" method=\"post\" action=\"/chat/select\">\
                 <input type=\"hidden\" name=\"id\" value=\"{}\">\
                 <button class=\"thread-btn\" type=\"submit\" title=\"{}\">\
                   <span class=\"thread-title\">{}</span>{count}\
                 </button>\
               </form>{del}\
             </div>",
            item.id,
            escape_html(&item.title),
            escape_html(&item.title),
        ));
    }
    format!(
        "<section class=\"thread-section\" aria-label=\"对话列表\">\
           <form method=\"post\" action=\"/chat/new\">\
             <button class=\"new-chat-btn\" type=\"submit\">＋ 新建对话</button>\
           </form>\
           <div class=\"thread-list\">{rows}</div>\
         </section>"
    )
}

fn render_theme_switch(theme: Theme, current_path: &str) -> String {
    let next = if current_path.is_empty() {
        "/"
    } else {
        current_path
    };
    let btn = |val: Theme, label: &str| {
        let cls = if theme == val {
            "seg-btn is-active"
        } else {
            "seg-btn"
        };
        format!(
            "<form method=\"post\" action=\"/theme\">\
               <input type=\"hidden\" name=\"theme\" value=\"{}\">\
               <input type=\"hidden\" name=\"next\" value=\"{}\">\
               <button class=\"{cls}\" type=\"submit\">{label}</button>\
             </form>",
            val.as_str(),
            escape_html(next),
        )
    };
    format!(
        "<div class=\"seg-group seg-full\" role=\"group\" aria-label=\"外观主题\">{}{}{}</div>",
        btn(Theme::Light, "浅色"),
        btn(Theme::Auto, "自动"),
        btn(Theme::Dark, "深色"),
    )
}

/// 生成统一 HTML 文档头、左侧导航轨、多对话列表与主题切换，开启主舞台容器。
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
    let train_badge = status.train_running.then_some(("运行中", true));
    let model_count_text = (status.model_count > 0).then(|| status.model_count.to_string());
    let model_badge = model_count_text.as_deref().map(|t| (t, false));

    let body_attr = if streaming {
        " class=\"streaming\""
    } else {
        ""
    };
    let runtime_dot = if status.reader_chat || status.gpu_available {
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

    let threads_html = render_threads(&status.threads, &status.current_path);
    let theme_html = render_theme_switch(status.theme, &status.current_path);

    format!(
        "<!doctype html>\n<html lang=\"zh-CN\" data-theme=\"{}\">\n<head>\n<meta charset=\"utf-8\">\n\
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
             {}\n\
             {}\n\
           </nav>\n\
           {threads_html}\n\
           <div class=\"rail-footer\">\n\
             <div class=\"rail-footer-title\"><span class=\"{runtime_dot}\"></span>统一运行时</div>\n\
             <div class=\"rail-footer-sub\">{runtime_desc}</div>\n\
             {theme_html}\n\
           </div>\n\
         </aside>\n\
         <div class=\"stage {stage_class}\">\n",
        status.theme.as_str(),
        escape_html(title),
        nav_link(
            "/",
            ICON_CHAT,
            "智能对话",
            if status.reader_chat {
                "阅读编码器 · 本地阅读"
            } else {
                "LLM · 工具 · 联网 · 知识库"
            },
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
            "/train",
            ICON_TRAIN,
            "训练与进化",
            "SFT · DPO · 自我进化",
            train_badge,
            active == Section::Train,
        ),
        nav_link(
            "/models",
            ICON_MODELS,
            "模型中心",
            "本地模型 · 校验与切换",
            model_badge,
            active == Section::Models,
        ),
        nav_link(
            "/plugins",
            ICON_PLUGINS,
            "插件中心",
            "动态扩展 · 原生与 WASM",
            None,
            active == Section::Plugins,
        ),
    )
}

/// 关闭主舞台与统一外壳。
pub const END: &str = "</div></div>\n</body>\n</html>\n";
