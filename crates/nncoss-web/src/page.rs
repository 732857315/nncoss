//! 对话工作台页面（纯 Rust + HTML5 + CSS3，零 JavaScript）：
//!
//! - 挂载在 [`crate::shell`] 统一工作台外壳下，空对话自动垂直居中，非空与流式自动锚定底部；
//! - 输入框在文档中排在对话之前（生成时立即显示），通过 `order` 定位在底部；
//! - 生成完毕出现 `#done` 时，零 JS 自动隐藏「停止生成」并立刻展示「重试」「导出 MD」「清空」；
//! - 快捷示例只挑选小参数本地模型擅长且不依赖未训练专有名词的任务，避免首击幻觉。

use nncoss_chat::{Device, ToolUse, Turn};

use crate::ModelChoice;
use crate::markdown::{escape_html, render};
use crate::shell::{self, Section, ShellStatus};
use crate::worker::READER_ID;

/// 对话生成参数（展示于顶栏「参数」浮层，网页内实时可调）。
#[derive(Clone, Debug)]
pub struct ChatSettingsView {
    pub temperature: f32,
    pub max_new_tokens: usize,
    pub system_prompt: String,
    pub device: Device,
    pub gpu_available: bool,
}

impl Default for ChatSettingsView {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            max_new_tokens: 1024,
            system_prompt: String::new(),
            device: Device::Cpu,
            gpu_available: false,
        }
    }
}

/// 文档开头与对话顶栏（默认外壳状态，供单元测试使用）。
#[cfg(test)]
pub fn head(
    description: &str,
    context: Option<(usize, usize)>,
    models: &[ModelChoice],
    current: &str,
    streaming: bool,
) -> String {
    head_with_status(
        description,
        context,
        models,
        current,
        streaming,
        &ChatSettingsView::default(),
        &ShellStatus::default(),
    )
}

fn device_short_label(device: Device) -> &'static str {
    match device {
        Device::Gpu => "GPU",
        Device::Hybrid => "协同",
        Device::Cpu => "CPU",
    }
}

/// 商业级一键设备模式分段控件（GPU / 协同 / CPU，可在 `/` 与 `/models` 共用）。
pub fn device_switcher(active: Device, gpu_available: bool, next_path: &str) -> String {
    let options: &[(Device, &str, bool)] = if gpu_available {
        &[
            (Device::Gpu, "GPU", true),
            (Device::Hybrid, "协同", true),
            (Device::Cpu, "CPU", true),
        ]
    } else {
        &[(Device::Cpu, "CPU", true)]
    };
    let buttons: String = options
        .iter()
        .map(|&(dev, label, enabled)| {
            let cls = if dev == active {
                "seg-btn is-active"
            } else {
                "seg-btn"
            };
            let key = match dev {
                Device::Gpu => "gpu",
                Device::Hybrid => "hybrid",
                Device::Cpu => "cpu",
            };
            let dis = if enabled { "" } else { " disabled" };
            format!(
                "<form method=\"post\" action=\"/device\">\
                   <input type=\"hidden\" name=\"device\" value=\"{key}\">\
                   <input type=\"hidden\" name=\"next\" value=\"{}\">\
                   <button class=\"{cls}\" type=\"submit\"{dis}>{label}</button>\
                 </form>",
                escape_html(next_path),
            )
        })
        .collect();
    format!("<div class=\"seg-group\" role=\"group\" aria-label=\"计算设备\">{buttons}</div>")
}

/// 文档开头与商业级对话顶栏：一键模型切换浮层 + 设备模式切换 + 上下文进度条 + 参数浮层。
pub fn head_with_status(
    description: &str,
    context: Option<(usize, usize)>,
    models: &[ModelChoice],
    current: &str,
    streaming: bool,
    settings: &ChatSettingsView,
    status: &ShellStatus,
) -> String {
    let context_badge = match context {
        Some((used, capacity)) if !status.reader_chat && capacity > 0 => {
            let low = capacity * 60 / 100;
            let high = capacity * 85 / 100;
            format!(
                "<span class=\"ctx-pill\" title=\"当前对话上下文占用\">上下文 {used}/{capacity}\
                 <meter class=\"ctx-meter\" min=\"0\" max=\"{capacity}\" low=\"{low}\" high=\"{high}\" optimum=\"0\" value=\"{used}\"></meter></span>"
            )
        }
        _ => String::new(),
    };

    // The reader ID is a virtual choice, not a file to canonicalize.
    let is_current = |path: &str| {
        if status.reader_chat || path == READER_ID {
            return status.reader_chat && path == READER_ID;
        }
        nncoss_chat::workbench::same_model_path(path.as_ref(), current.as_ref())
    };
    let current_name = models
        .iter()
        .find(|m| is_current(&m.path))
        .map(|m| m.name.as_str())
        .unwrap_or(description);

    // 商业级一键点击切换模型浮层（无需 <select> + 二次点击「切换」按钮）
    let model_popover = if models.len() > 1 {
        let items: String = models
            .iter()
            .map(|model| {
                let is_cur = is_current(&model.path);
                let cls = if is_cur {
                    "menu-item is-active"
                } else {
                    "menu-item"
                };
                let mark = if is_cur {
                    "<span class=\"pill pill-good\">✓ 当前</span>"
                } else if model.path == READER_ID {
                    "<span class=\"pill\">本地阅读 · CPU</span>"
                } else if !model.gpu_supported {
                    "<span class=\"pill pill-warn\">自动协同/CPU</span>"
                } else {
                    "<span class=\"pill\">GPU / CPU</span>"
                };
                format!(
                    "<form method=\"post\" action=\"/model\">\
                       <input type=\"hidden\" name=\"model\" value=\"{}\">\
                       <button class=\"{cls}\" type=\"submit\" title=\"{}\">\
                         <span class=\"menu-item-top\"><span>{}</span>{mark}</span>\
                         <span class=\"menu-item-sub\">{}</span>\
                       </button>\
                     </form>",
                    escape_html(&model.path),
                    escape_html(&model.summary),
                    escape_html(&model.name),
                    escape_html(&model.summary),
                )
            })
            .collect();
        let dev_tag = if status.reader_chat {
            "CPU"
        } else {
            device_short_label(settings.device)
        };
        let note = if models.iter().any(|m| m.path == READER_ID) {
            "<p class=\"menu-item-sub\">在阅读编码器与其他模型之间切换会新建对话，原对话保留在侧栏。</p>"
        } else {
            ""
        };
        format!(
            "<details class=\"popover\">\
               <summary aria-label=\"切换模型\">\
                 <span>{}</span>\
                 <span class=\"pill pill-accent\">{dev_tag}</span>\
                 <span class=\"popover-caret\">▾</span>\
               </summary>\
               <div class=\"popover-menu\">\
                 <div class=\"popover-head\"><span>选择对话模型（点击即切换）</span><a href=\"/models\">管理全部</a></div>\
                 {note}<div class=\"menu-list\">{items}</div>\
               </div>\
             </details>",
            escape_html(current_name),
        )
    } else {
        format!(
            "<span class=\"bar-sub\">{}</span>",
            escape_html(description)
        )
    };

    let dev_bar = if status.reader_chat {
        "<span class=\"pill pill-accent\">本地运行</span>".into()
    } else if settings.gpu_available {
        device_switcher(settings.device, true, "/")
    } else {
        String::new()
    };

    let settings_popover = if status.reader_chat {
        String::new()
    } else {
        generation_settings(settings)
    };
    let title = if status.reader_chat {
        "阅读编码器对话 · nncoss Studio"
    } else {
        "智能对话 · nncoss Studio"
    };
    let mut html = shell::start(title, streaming, Section::Chat, "stage-chat", status);
    html.push_str(&format!(
        "<header class=\"bar\">\
           <div class=\"bar-heading\">\
             <h1>智能对话</h1>\
             {model_popover}\
             {context_badge}\
           </div>\
           <div class=\"bar-actions\">\
             {dev_bar}\
             {settings_popover}\
           </div>\
         </header>\n"
    ));
    html
}

fn generation_settings(settings: &ChatSettingsView) -> String {
    format!(
        "<details class=\"popover popover-right\">\
           <summary aria-label=\"对话参数\">参数 <span class=\"popover-caret\">▾</span></summary>\
           <div class=\"popover-menu\">\
             <div class=\"popover-head\"><span>生成参数与系统提示词</span></div>\
             <form class=\"field-grid\" method=\"post\" action=\"/chat/settings\">\
               <div class=\"field-row\">\
                 <label class=\"field-label\">温度（0 贪心 – 2 创意）\
                   <input type=\"number\" name=\"temperature\" step=\"0.01\" min=\"0\" max=\"2\" value=\"{:.2}\">\
                 </label>\
                 <label class=\"field-label\">最大输出 Token（0 不限）\
                   <input type=\"number\" name=\"max_tokens\" step=\"1\" min=\"0\" max=\"8192\" value=\"{}\">\
                 </label>\
               </div>\
               <label class=\"field-label\">系统提示词（留空使用默认）\
                 <textarea name=\"system\" rows=\"3\" maxlength=\"2000\" placeholder=\"例如：你是一名简洁严谨的 Rust 架构师。\">{}</textarea>\
               </label>\
               <button class=\"btn-primary btn-sm\" type=\"submit\">保存参数</button>\
             </form>\
           </div>\
         </details>",
        settings.temperature,
        settings.max_new_tokens,
        escape_html(&settings.system_prompt),
    )
}

pub fn reader_empty(titles: &[String]) -> String {
    let mut html = String::from(
        r#"<section class="empty-hero">
      <div class="empty-emblem" aria-hidden="true"><svg width="25" height="25" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="M12 6Q8 3 2 5V19Q8 17 12 20Q16 17 22 19V5Q16 3 12 6V20"/></svg></div>
      <h2>想聊点什么？</h2>
      <p class="empty">可以直接输入中文或英文。先讲一件事，再问一个问题。</p>"#,
    );
    if !titles.is_empty() {
        html.push_str(r#"<div class="reader-shelf"><p>读过的书 · 点击填入书名</p><div>"#);
        for (i, title) in titles.iter().enumerate() {
            html.push_str(&format!(
                r#"<a href="/?book={i}">《{}》</a>"#,
                escape_html(title)
            ));
        }
        html.push_str("</div></div>");
    }
    html.push_str(r#"<p class="empty">新对话会加载最新存档。聊天内容只保留在当前浏览器会话里。</p></section>"#);
    html
}

/// 悬浮输入坞：输入框、能力开关（思考／联网／工具）、可选语音输入，以及流式停止与完成后操作。
pub fn composer(
    serial: u64,
    switches: Option<[bool; 3]>,
    book: Option<&str>,
    streaming: bool,
    voice: bool,
    has_turns: bool,
) -> String {
    let [thinking, search, tools] = switches.unwrap_or_default();
    let checked = if thinking { " checked" } else { "" };
    let searching = if search { " checked" } else { "" };
    let tooling = if tools { " checked" } else { "" };
    let stop_form = if streaming {
        "<form class=\"hidden-form\" id=\"stop-form\" method=\"post\" action=\"/stop\"></form>"
    } else {
        ""
    };
    let aux_forms = if streaming || has_turns {
        format!(
            "{stop_form}\
             <form class=\"hidden-form\" id=\"retry-form\" method=\"post\" action=\"/retry\"></form>\
             <form class=\"hidden-form\" id=\"reset-form\" method=\"post\" action=\"/reset\"></form>"
        )
    } else {
        String::new()
    };
    let stop_btn = if streaming {
        "<button class=\"stop btn-sm btn-danger\" type=\"submit\" form=\"stop-form\">停止生成</button>"
    } else {
        ""
    };
    // 标准 HTML5 form 属性：把开关与操作收拢在单行底栏，无需嵌套表单，也无需 display:contents。
    let actions = if streaming || has_turns {
        format!(
            "<div class=\"composer-actions\">{stop_btn}\
             <span class=\"after-done\">\
               <button class=\"btn-sm btn-ghost\" type=\"submit\" form=\"retry-form\" title=\"重新生成上一轮回复\">重试</button>\
               <a class=\"action-link btn-sm btn-ghost\" href=\"/export\" download=\"nncoss-chat.md\" title=\"导出为 Markdown\">导出 MD</a>\
               <button class=\"btn-sm btn-ghost\" type=\"submit\" form=\"reset-form\">清空</button>\
             </span></div>"
        )
    } else {
        String::new()
    };
    let (enctype, required, placeholder, upload) = if voice {
        (
            " enctype=\"multipart/form-data\"",
            "",
            "输入消息或选择语音，按 Enter 发送…",
            "<label class=\"think voice\" title=\"选择或录一段语音，识别成文字后发送（可以同时输入文字）\">\
             语音<input type=\"file\" name=\"audio\" accept=\"audio/*\"></label>",
        )
    } else {
        ("", " required", "输入消息，按 Enter 发送…", "")
    };
    let input = if switches.is_none() {
        // HTML maxlength counts UTF-16 code units. A supplementary character
        // occupies two, while the server counts Unicode scalar values.
        let initial = book
            .map(|t| format!("《{}》", escape_html(t)))
            .unwrap_or_default();
        format!(
            r#"<textarea id="prompt" name="prompt"{required} autofocus autocomplete="off" rows="2" maxlength="{}" spellcheck="false" placeholder="输入消息或粘贴长文，最多 100 万字。回车换行，点击发送。" aria-label="输入消息">{initial}</textarea>"#,
            crate::MAX_READER_CHARS * 2
        )
    } else {
        format!(
            r#"<input type="text" id="prompt" name="prompt"{required} autofocus autocomplete="off" maxlength="4096" placeholder="{placeholder}" aria-label="输入消息">"#
        )
    };
    let controls = if switches.is_some() {
        format!(
            r#"<label class="think"><input type="checkbox" name="think"{checked}>思考</label>
             <label class="think"><input type="checkbox" name="search"{searching}>联网</label>
             <label class="think" title="模型可以调用其他模型、联网搜索、打开网页、计算与查询时间">
             <input type="checkbox" name="tools"{tooling}>工具</label>"#
        )
    } else {
        r#"<span class="bar-sub">用 ？ 或 ? 结尾提问</span>"#.into()
    };
    format!(
        "<footer class=\"composer\"><div class=\"composer-dock\">{aux_forms}\
         <form class=\"send\" method=\"post\" action=\"/chat\"{enctype}>\
         <input type=\"hidden\" name=\"serial\" value=\"{serial}\">\
         <div class=\"send-row\">\
           {input}\
           <button type=\"submit\">发送</button>\
         </div>\
         <div class=\"send-toggles\">\
           <div class=\"toggle-group\">\
             {upload}{controls}\
           </div>\
           {actions}\
         </div>\
         </form>\
         </div></footer>\n"
    )
}

pub const CONVERSATION_START: &str =
    "<main class=\"scroller\"><div class=\"chat\" role=\"log\" aria-live=\"polite\">\n";

pub const CONVERSATION_START_EMPTY: &str = "<main class=\"scroller scroller-empty\"><div class=\"chat\" role=\"log\" aria-live=\"polite\">\n";

pub const PAGE_END: &str = "</div></main>\n</div></div>\n</body>\n</html>\n";

/// 空对话欢迎区（带当前会话序号与开关快照，点击示例卡片防刷新重发且不丢失用户开关）。
pub fn empty(serial: u64, thinking: bool, search: bool, tools: bool, has_model: bool) -> String {
    if !has_model {
        return "<section class=\"empty-hero\">\n\
                  <div class=\"empty-emblem\" aria-hidden=\"true\">\
                    <svg width=\"22\" height=\"22\" viewBox=\"0 0 24 24\" fill=\"none\"><path d=\"M5 19V5h3.2L15.8 14.4V5H19v14h-3.2L8.2 9.6V19H5z\" fill=\"currentColor\"/></svg>\
                  </div>\n\
                  <h2>吻灵枢 · 本地多模态工作台（待机模式）</h2>\n\
                  <p class=\"empty\">还没有消息。当前 <code>model/</code> 下未检测到本地对话模型，但左侧的视觉质检、语音工作台与模型中心均可立即使用；将任意 <code>.nncoss</code> 或 <code>.gguf</code> 模型放入 <code>model/</code> 后，到模型中心即可一键加载，无需重启服务。</p>\n\
                  <div class=\"hero-actions\">\
                    <a class=\"action-link btn-primary\" href=\"/models\">前往模型中心</a>\
                    <a class=\"action-link\" href=\"/vision\">打开视觉质检</a>\
                  </div>\n\
                </section>\n"
            .to_string();
    }
    let mut flags = format!("<input type=\"hidden\" name=\"serial\" value=\"{serial}\">");
    if thinking {
        flags.push_str("<input type=\"hidden\" name=\"think\" value=\"on\">");
    }
    if search {
        flags.push_str("<input type=\"hidden\" name=\"search\" value=\"on\">");
    }
    if tools {
        flags.push_str("<input type=\"hidden\" name=\"tools\" value=\"on\">");
    }
    let cards = [
        (
            "用 Rust 写一个泛型函数，计算切片的平均值与最大值，并附带简短说明。",
            "Rust 代码示例",
            "测试代码排版与本地生成速度",
        ),
        (
            "用简洁的三点对比说明 CPU、GPU 和 WebAssembly 各自最适合的场景。",
            "架构概念对比",
            "CPU / GPU / WASM 分工速览",
        ),
        (
            "甲乙两人相距 18 公里同时相向而行，甲每小时走 4 公里，乙每小时走 5 公里，几小时后相遇？请给出简明步骤。",
            "逻辑与数学推理",
            "检验基础推理与思考过程展示",
        ),
        (
            "把下面这句话润色成自然、简洁的技术文档英文：“这个本地模型推理很快，而且不需要联网。”",
            "技术英文润色",
            "简洁双语翻译与改写",
        ),
    ];
    let starter_html: String = cards
        .iter()
        .map(|(prompt, title, sub)| {
            format!(
                "    <form method=\"post\" action=\"/chat\">{flags}<input type=\"hidden\" name=\"prompt\" value=\"{}\"><button type=\"submit\" class=\"starter-card\"><span class=\"starter-title\">{title}</span><span class=\"starter-sub\">{sub}</span></button></form>\n",
                escape_html(prompt)
            )
        })
        .collect();
    format!(
        "<section class=\"empty-hero\">\n\
           <div class=\"empty-emblem\" aria-hidden=\"true\">\
             <svg width=\"22\" height=\"22\" viewBox=\"0 0 24 24\" fill=\"none\"><path d=\"M5 19V5h3.2L15.8 14.4V5H19v14h-3.2L8.2 9.6V19H5z\" fill=\"currentColor\"/></svg>\
           </div>\n\
           <h2>吻灵枢 · 本地多模态工作台</h2>\n\
           <p class=\"empty\">还没有消息。直接输入问题开始本地对话，或尝试下面几个示例；也可在左侧切换视觉质检与模型中心。</p>\n\
           <div class=\"starter-grid\">\n\
         {starter_html}\
           </div>\n\
         </section>\n"
    )
}

pub fn notice(text: &str) -> String {
    format!("<p class=\"notice\">{}</p>\n", escape_html(text))
}

pub fn user(text: &str) -> String {
    if text.len() > crate::MAX_PROMPT_BYTES {
        // Send only a bounded preview. The complete turn remains available
        // to the reader, Markdown export and replay.
        let first = text.chars().take(240).collect::<String>();
        let end = text.char_indices().rev().nth(119).map_or(0, |(i, _)| i);
        return format!(
            "<section class=\"message user\"><div class=\"who\">你</div>\
             <details class=\"body\"><summary>长文 · {} 字符 · 查看首尾预览</summary>\
             {}\n…\n{}\n（导出 MD 可查看全文）</details></section>\n",
            text.chars().count(),
            escape_html(&first),
            escape_html(&text[end..])
        );
    }
    format!(
        "<section class=\"message user\"><div class=\"who\">你</div><div class=\"body\">{}</div></section>\n",
        escape_html(text)
    )
}

/// 一轮的统计，例如“48 个 token · 52.3 tokens/s · 首个 token 0.11 s”。
pub fn summary(turn: &Turn) -> String {
    turn.summary(false)
}

fn thinking(text: &str) -> String {
    format!(
        "<details class=\"thinking\"><summary>思考过程</summary><div class=\"thought\">{}</div></details>",
        escape_html(text)
    )
}

/// 一次工具调用（历史中收起）。
fn tool_use(item: &ToolUse) -> String {
    let result = match &item.result {
        Ok(text) => escape_html(text),
        Err(error) => format!(
            "<span class=\"error\">{}</span>",
            escape_html(&format!("出错：{error}"))
        ),
    };
    format!(
        "<details class=\"tool\"><summary>⚙ {}</summary><div class=\"tool-output\">{result}</div></details>",
        escape_html(&item.call.summary())
    )
}

/// 回答的语音播放器：按下播放时才请求（合成）；`autoplay` 时页面加载完就开始。
pub fn audio(source: &str, autoplay: bool) -> String {
    format!(
        "<audio class=\"speech\" controls preload=\"none\"{} src=\"{}\" title=\"朗读\"></audio>",
        if autoplay { " autoplay" } else { "" },
        escape_html(source)
    )
}

/// 已完成的一轮（历史中）：思考过程与工具调用收起。`audio` 为语音播放器（没有时为空）。
pub fn turn(turn: &Turn, audio: &str) -> String {
    let mut html = user(&turn.user);
    html.push_str("<section class=\"message assistant\"><div class=\"who\">助手</div>");
    for step in &turn.steps {
        if !step.thinking.is_empty() {
            html.push_str(&thinking(&step.thinking));
        }
        let visible = step.visible_text();
        if !visible.is_empty() {
            html.push_str(&format!("<div class=\"body\">{}</div>", render(&visible)));
        }
        for item in &step.uses {
            html.push_str(&tool_use(item));
        }
    }
    if !turn.thinking.is_empty() {
        html.push_str(&thinking(&turn.thinking));
    }
    html.push_str(&format!(
        "<div class=\"body\">{}</div>{}{audio}<p class=\"meta\">{}</p></section>\n",
        render(&turn.reply),
        sources(turn),
        escape_html(&summary(turn))
    ));
    html
}

/// 联网搜索的来源：编号与回答中的 [1]、[2] 对应，链接在新标签页打开。
pub fn sources(turn: &Turn) -> String {
    let sources = &turn.grounding.sources;
    if sources.is_empty() {
        return String::new();
    }
    let items: String = sources
        .iter()
        .map(|source| {
            let safe = source.url.starts_with("https://") || source.url.starts_with("http://");
            if safe {
                format!(
                    "<li><a href=\"{}\" target=\"_blank\" rel=\"noopener noreferrer\">{}</a></li>",
                    escape_html(&source.url),
                    escape_html(&source.title)
                )
            } else {
                format!("<li>{}</li>", escape_html(&source.title))
            }
        })
        .collect();
    format!("<ol class=\"sources\">{items}</ol>")
}

/// 生成前联网搜索的结果（在回答之前显示）。
pub fn searched(result: &Result<usize, String>) -> String {
    match result {
        Ok(count) => format!("<p class=\"meta\">已联网搜索，找到 {count} 条资料。</p>"),
        Err(error) => format!(
            "<p class=\"meta error\">{}；这一轮不带资料回答。</p>",
            escape_html(error)
        ),
    }
}

/// 生成中的一轮按片段输出：开头、思考与回答的原文、工具调用、结尾。
pub struct Streaming {
    reader: bool,
    in_thinking: bool,
    in_answer: bool,
    /// 这一段回答的原文（调用工具前结束这一段时排版）。
    answer: String,
    in_tool: bool,
    /// 工具已经输出过内容（结果不再重复显示）。
    tool_output: bool,
}

impl Streaming {
    #[cfg(test)]
    pub fn start() -> (Self, String) {
        Self::for_mode(false)
    }
    pub fn for_mode(reader: bool) -> (Self, String) {
        (
            Self {
                reader,
                in_thinking: false,
                in_answer: false,
                answer: String::new(),
                in_tool: false,
                tool_output: false,
            },
            if reader {
                READER_START.to_string()
            } else {
                "<section class=\"message assistant\"><div class=\"who\">助手</div>".to_string()
            },
        )
    }

    pub fn delta(&mut self, thinking: bool, text: &str) -> String {
        let mut html = String::new();
        if thinking && !self.in_thinking && !self.in_answer {
            html.push_str(
                "<details class=\"thinking\" open><summary>思考过程</summary><div class=\"thought\">",
            );
            self.in_thinking = true;
        }
        if !thinking && !self.in_answer {
            if self.in_thinking {
                html.push_str("</div></details>");
                self.in_thinking = false;
            }
            html.push_str("<div class=\"body\"><div class=\"live\">");
            self.in_answer = true;
        }
        if self.in_answer {
            self.answer.push_str(text);
        }
        html.push_str(&escape_html(text));
        html
    }

    /// 关掉这一段的思考与回答（回答换成排好版的）。
    fn close_step(&mut self, html: &mut String) {
        if self.in_thinking {
            html.push_str("</div></details>");
            self.in_thinking = false;
        }
        if self.in_answer {
            // 只是一个漏写了标记的调用时，不显示这段原文（调用显示在下面的块里）。
            let answer = std::mem::take(&mut self.answer);
            let rendered = if nncoss_chat::tools::bare_call(&answer).is_some() {
                String::new()
            } else {
                render(&answer)
            };
            html.push_str(&format!(
                "</div><div class=\"rendered\">{rendered}</div></div>"
            ));
            self.in_answer = false;
        }
    }

    /// 开始调用工具：之后的输出（[`Self::tool_output`]）显示在这一块里。
    pub fn tool_call(&mut self, summary: &str) -> String {
        let mut html = String::new();
        self.close_step(&mut html);
        if self.in_tool {
            html.push_str("</div></details>");
        }
        html.push_str(&format!(
            "<details class=\"tool\" open><summary>⚙ {}</summary><div class=\"tool-output\">",
            escape_html(summary)
        ));
        self.in_tool = true;
        self.tool_output = false;
        html
    }

    pub fn tool_output(&mut self, text: &str) -> String {
        if !self.in_tool {
            return String::new();
        }
        self.tool_output = true;
        escape_html(text)
    }

    /// 调用结束：没有输出过内容时显示结果；出错时显示原因。
    pub fn tool_result(&mut self, result: &Result<String, String>) -> String {
        if !self.in_tool {
            return String::new();
        }
        let mut html = match result {
            Ok(text) if !self.tool_output => escape_html(text),
            Ok(_) => String::new(),
            Err(error) => format!(
                "<span class=\"error\">{}</span>",
                escape_html(&format!("出错：{error}"))
            ),
        };
        html.push_str("</div></details>");
        self.in_tool = false;
        html
    }

    /// 结束：排好版的回答、语音播放器（`audio`，没有时为空）、统计与 `#done`。
    pub fn finish(mut self, turn: &Turn, audio: &str, context: Option<(usize, usize)>) -> String {
        if self.reader {
            return format!("{}<div id=\"done\"></div>\n", reader_answer(turn, audio));
        }
        let mut html = String::new();
        if self.in_tool {
            html.push_str("</div></details>");
        }
        if self.in_thinking {
            html.push_str("</div></details>");
        }
        if !self.in_answer {
            html.push_str("<div class=\"body\"><div class=\"live\">");
            self.in_answer = true;
        }
        let mut meta = summary(turn);
        if let Some((used, capacity)) = context
            && capacity > 0
        {
            meta.push_str(&format!(" · 上下文 {used}/{capacity}"));
        }
        html.push_str(&format!(
            "</div><div class=\"rendered\">{}</div></div>{}{audio}<p class=\"meta\">{}</p></section>\n\
             <div id=\"done\"></div>\n",
            render(&turn.reply),
            sources(turn),
            escape_html(&meta)
        ));
        html
    }

    /// 出错：关掉已打开的部分，显示错误。
    pub fn fail(self, error: &str) -> String {
        let mut html = String::new();
        if self.in_tool {
            html.push_str("</div></details>");
        }
        if self.in_thinking {
            html.push_str("</div></details>");
        }
        if self.in_answer {
            html.push_str("</div></div>");
        }
        html.push_str(&format!(
            "<p class=\"error\">{}</p></section>\n<div id=\"done\"></div>\n",
            escape_html(error)
        ));
        html
    }
}

const READER_START: &str =
    r#"<section class="message assistant"><div class="who">阅读编码器</div>"#;
fn reader_answer(turn: &Turn, audio: &str) -> String {
    if turn.reply.is_empty() {
        return "<p class=\"meta\">本轮没有生成回答或追问。可以补充上下文，再用问号提问。</p></section>\n".into();
    }
    format!(
        "<div class=\"body reader-answer\">{}</div>{audio}<p class=\"meta\">本地响应 · {} ms</p></section>\n",
        escape_html(&turn.reply),
        turn.stats.total.as_millis()
    )
}
pub fn reader_turn(turn: &Turn, audio: &str) -> String {
    format!(
        "{}{READER_START}{}",
        user(&turn.user),
        reader_answer(turn, audio)
    )
}
