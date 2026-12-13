//! 对话工作台页面（纯 Rust + HTML5 + CSS3，零 JavaScript）：
//!
//! - 挂载在 [`crate::shell`] 统一工作台外壳下，与视觉质检、语音工作台、模型中心共享导航与设计系统；
//! - 回复边生成边发给浏览器（[`crate::App`] 的 `/chat`），浏览器逐段显示；
//! - 对话区是 `flex-direction: column-reverse` 的滚动容器，新内容出现时停在底部；
//! - 输入框在文档中排在对话之前（生成时就能看到），用 `order` 显示在底部；
//! - 生成时先显示原文，结束后输出排好版的 Markdown，再由 `:has()` 隐藏原文；
//! - 停止按钮只在生成中的页面上显示（结束时页面末尾出现 `#done`）；
//! - 工具调用是可以展开的一块（生成中展开，历史中收起），在它之前模型说的话照样排版；
//! - 有语音模型时每个回答下面有一个 `<audio>`，按下播放才合成（见 [`crate::speech`]）。

use nncoss_chat::{ToolUse, Turn};

use crate::ModelChoice;
use crate::markdown::{escape_html, render};
use crate::shell::{self, Section, ShellStatus};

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
        &ShellStatus::default(),
    )
}

/// 文档开头与对话顶栏（带实时跨模态外壳状态）。
pub fn head_with_status(
    description: &str,
    context: Option<(usize, usize)>,
    models: &[ModelChoice],
    current: &str,
    streaming: bool,
    status: &ShellStatus,
) -> String {
    let context = match context {
        Some((used, capacity)) if capacity > 0 => format!(" · 上下文 {used}/{capacity}"),
        _ => String::new(),
    };
    let picker = if models.len() > 1 {
        let options: String = models
            .iter()
            .map(|model| {
                format!(
                    "<option value=\"{}\" title=\"{}\"{}>{}</option>",
                    escape_html(&model.path),
                    escape_html(&model.summary),
                    if model.path == current {
                        " selected"
                    } else {
                        ""
                    },
                    escape_html(&model.name)
                )
            })
            .collect();
        format!(
            "<div class=\"bar-actions\">\
             <form method=\"post\" action=\"/model\">\
             <select name=\"model\" aria-label=\"模型\">{options}</select>\
             <button class=\"btn-sm\" type=\"submit\">换模型</button></form></div>"
        )
    } else {
        String::new()
    };
    let mut html = shell::start(
        "智能对话 · nncoss Studio",
        streaming,
        Section::Chat,
        "stage-chat",
        status,
    );
    html.push_str(&format!(
        "<header class=\"bar\">\
         <div class=\"bar-heading\"><h1>智能对话</h1>\
         <span class=\"bar-sub\">{}{context}</span></div>{picker}</header>\n",
        escape_html(description),
    ));
    html
}

/// 悬浮输入坞：输入框、能力开关（思考／联网／工具）、可选语音输入、停止／重试／导出／清空。
///
/// `serial` 防止刷新页面时重复发送；`voice` 为 true 时表单以 `multipart/form-data` 提交，
/// 带一个选择（或录制）语音的文件输入，文字可以不填。
pub fn composer(
    serial: u64,
    thinking: bool,
    search: bool,
    tools: bool,
    streaming: bool,
    voice: bool,
    has_turns: bool,
) -> String {
    let checked = if thinking { " checked" } else { "" };
    let searching = if search { " checked" } else { "" };
    let tooling = if tools { " checked" } else { "" };
    let stop = if streaming {
        "<form class=\"stop\" method=\"post\" action=\"/stop\"><button class=\"btn-sm\" type=\"submit\">停止生成</button></form>"
    } else {
        ""
    };
    let history_actions = if has_turns && !streaming {
        "<form method=\"post\" action=\"/retry\"><button class=\"btn-sm btn-ghost\" type=\"submit\" title=\"重新生成上一轮回复\">重试</button></form>\
         <a class=\"action-link btn-sm btn-ghost\" href=\"/export\" download=\"nncoss-chat.md\" title=\"导出为 Markdown\">导出 MD</a>"
    } else {
        ""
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
    format!(
        "<footer class=\"composer\"><div class=\"composer-dock\">\
         <form class=\"send\" method=\"post\" action=\"/chat\"{enctype}>\
         <input type=\"hidden\" name=\"serial\" value=\"{serial}\">\
         <div class=\"send-row\">\
           <input type=\"text\" id=\"prompt\" name=\"prompt\"{required} autofocus autocomplete=\"off\" \
           maxlength=\"4096\" placeholder=\"{placeholder}\" aria-label=\"输入消息\">\
           <button type=\"submit\">发送</button>\
         </div>\
         <div class=\"toggles\">\
           {upload}\
           <label class=\"think\"><input type=\"checkbox\" name=\"think\"{checked}>思考</label>\
           <label class=\"think\"><input type=\"checkbox\" name=\"search\"{searching}>联网</label>\
           <label class=\"think\" title=\"模型可以调用其他模型、联网搜索、打开网页、计算与查询时间\">\
           <input type=\"checkbox\" name=\"tools\"{tooling}>工具</label>\
         </div>\
         </form>\
         <div class=\"dock-actions\">{stop}{history_actions}\
         <form class=\"reset\" method=\"post\" action=\"/reset\"><button class=\"btn-sm btn-ghost\" type=\"submit\">清空</button></form>\
         </div>\
         </div></footer>\n"
    )
}

pub const CONVERSATION_START: &str =
    "<main class=\"scroller\"><div class=\"chat\" role=\"log\" aria-live=\"polite\">\n";

pub const PAGE_END: &str = "</div></main>\n</div></div>\n</body>\n</html>\n";

pub const EMPTY: &str = concat!(
    "<section class=\"empty-hero\">\n",
    "  <div class=\"empty-emblem\" aria-hidden=\"true\">",
    "<svg width=\"24\" height=\"24\" viewBox=\"0 0 24 24\" fill=\"none\"><path d=\"M5 19V5h3.2L15.8 14.4V5H19v14h-3.2L8.2 9.6V19H5z\" fill=\"currentColor\"/></svg>",
    "</div>\n",
    "  <h2>吻灵枢 · 统一智能工作台</h2>\n",
    "  <p class=\"empty\">还没有消息。直接提问，或点击下方快捷指令开始本地推理；也可在左侧随时切换视觉质检、语音工作台与模型中心。</p>\n",
    "  <div class=\"starter-grid\">\n",
    "    <form method=\"post\" action=\"/chat\"><input type=\"hidden\" name=\"prompt\" value=\"用三句话介绍 nncoss 统一神经网络框架的设计理念。\"><button type=\"submit\" class=\"starter-card\"><span class=\"starter-title\">了解框架定位</span><span class=\"starter-sub\">CPU / Vulkan GPU / WASM 同构设计</span></button></form>\n",
    "    <form method=\"post\" action=\"/chat\"><input type=\"hidden\" name=\"prompt\" value=\"写一段惯用的 Rust 代码：用迭代器计算数组均值与方差。\"><button type=\"submit\" class=\"starter-card\"><span class=\"starter-title\">生成 Rust 示例</span><span class=\"starter-sub\">测试代码排版与本地推理速度</span></button></form>\n",
    "    <form method=\"post\" action=\"/chat\"><input type=\"hidden\" name=\"prompt\" value=\"解释一下板栗质检里不可逆坏果锁存状态机为什么重要。\"><button type=\"submit\" class=\"starter-card\"><span class=\"starter-title\">板栗质检原理</span><span class=\"starter-sub\">结合视觉工作台的锁存与 Re-ID 机制</span></button></form>\n",
    "    <form method=\"post\" action=\"/chat\"><input type=\"hidden\" name=\"prompt\" value=\"帮我列一份 3 条清单：如何在单机 16GB 内存高效运行 Q4 量化大模型。\"><button type=\"submit\" class=\"starter-card\"><span class=\"starter-title\">本地量化调优</span><span class=\"starter-sub\">内存占用、KV Cache 与 GPU 卸载建议</span></button></form>\n",
    "  </div>\n",
    "</section>\n",
);

pub fn notice(text: &str) -> String {
    format!("<p class=\"notice\">{}</p>\n", escape_html(text))
}

pub fn user(text: &str) -> String {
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
    in_thinking: bool,
    in_answer: bool,
    /// 这一段回答的原文（调用工具前结束这一段时排版）。
    answer: String,
    in_tool: bool,
    /// 工具已经输出过内容（结果不再重复显示）。
    tool_output: bool,
}

impl Streaming {
    pub fn start() -> (Self, String) {
        (
            Self {
                in_thinking: false,
                in_answer: false,
                answer: String::new(),
                in_tool: false,
                tool_output: false,
            },
            "<section class=\"message assistant\"><div class=\"who\">助手</div>".to_string(),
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
