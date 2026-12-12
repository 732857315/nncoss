//! 页面的 HTML。没有 JavaScript：
//!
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

const STYLE: &str = r#"<style>
:root {
  color-scheme: light dark;
  font-family: "Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  line-height: 1.6;
  --line: color-mix(in srgb, CanvasText 16%, transparent);
  --soft: color-mix(in srgb, CanvasText 6%, Canvas);
  --accent: #2f7d5b;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { display: flex; flex-direction: column; background: Canvas; color: CanvasText; }
.bar { order: 0; display: flex; gap: 0.75rem; align-items: baseline; flex-wrap: wrap;
  padding: 0.6rem max(1rem, (100% - 48rem) / 2); border-bottom: 1px solid var(--line); }
.bar h1 { margin: 0; font-size: 1.05rem; }
.bar span { font-size: 0.85rem; opacity: 0.7; }
.bar form { margin-left: auto; display: flex; gap: 0.4rem; align-items: center; }
.bar select { max-width: 16rem; padding: 0.3rem; font: inherit; font-size: 0.85rem;
  border: 1px solid color-mix(in srgb, CanvasText 30%, transparent); border-radius: 0.4rem;
  background: Canvas; color: inherit; }
.bar button { padding: 0.3rem 0.7rem; font-size: 0.85rem; }
.notice { margin: 0; text-align: center; font-size: 0.85rem; opacity: 0.75; }
.scroller { order: 1; flex: 1; overflow-y: auto; display: flex; flex-direction: column-reverse; }
.chat { width: min(48rem, 100% - 2rem); margin: 0 auto; padding: 1rem 0; display: grid; gap: 1rem; }
.message { display: grid; gap: 0.25rem; }
.message .who { font-size: 0.8rem; font-weight: 600; opacity: 0.65; }
.user .body { justify-self: end; max-width: 85%; background: var(--soft); border-radius: 0.9rem;
  padding: 0.55rem 0.9rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.user .who { justify-self: end; }
.assistant .body { overflow-wrap: anywhere; }
.assistant .body > :first-child { margin-top: 0; }
.assistant .body > :last-child { margin-bottom: 0; }
.live { white-space: pre-wrap; }
.live::after { content: "▍"; opacity: 0.6; }
.rendered { display: none; }
@supports selector(:has(*)) {
  .rendered { display: block; }
  .live:has(+ .rendered) { display: none; }
}
.thinking { border-left: 3px solid var(--line); padding: 0 0 0 0.75rem; opacity: 0.75; }
.thinking summary { cursor: pointer; font-size: 0.85rem; }
.thought { white-space: pre-wrap; font-size: 0.92rem; }
.tool { border-left: 3px solid #c9a227; padding: 0 0 0 0.75rem; }
.tool summary { cursor: pointer; font-size: 0.85rem; overflow-wrap: anywhere;
  font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
.tool-output { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 0.85rem; opacity: 0.8;
  max-height: 18rem; overflow-y: auto; }
.meta { margin: 0; font-size: 0.78rem; opacity: 0.6; }
.speech { display: block; height: 2rem; width: min(18rem, 100%); }
.sources { margin: 0.25rem 0 0; padding-left: 1.5rem; font-size: 0.8rem; opacity: 0.8; }
.sources a { color: inherit; }
.error { color: #c0392b; }
.empty { opacity: 0.65; text-align: center; padding: 2rem 0; }
pre { background: var(--soft); padding: 0.75rem; border-radius: 0.5rem; overflow-x: auto; }
code { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 0.9em; }
:not(pre) > code { background: var(--soft); padding: 0.1em 0.3em; border-radius: 0.3em; }
table { border-collapse: collapse; }
th, td { border: 1px solid var(--line); padding: 0.3rem 0.6rem; }
blockquote { margin: 0; padding-left: 0.75rem; border-left: 3px solid var(--line); opacity: 0.85; }
.composer { order: 2; border-top: 1px solid var(--line);
  padding: 0.75rem max(1rem, (100% - 48rem) / 2); display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
.action-link { padding: 0.55rem 0.9rem; font: inherit; border-radius: 0.6rem; text-decoration: none;
  border: 1px solid color-mix(in srgb, CanvasText 30%, transparent); background: var(--soft); color: inherit; }
.action-link:hover { filter: brightness(1.1); }
.send { flex: 1; display: flex; gap: 0.5rem; align-items: center; }
.send input[type=text] { flex: 1; min-width: 0; padding: 0.6rem 0.8rem; font: inherit;
  border: 1px solid color-mix(in srgb, CanvasText 30%, transparent); border-radius: 0.6rem;
  background: Canvas; color: inherit; }
.think { font-size: 0.85rem; white-space: nowrap; display: flex; gap: 0.25rem; align-items: center; }
.voice input[type=file] { max-width: 11rem; font-size: 0.75rem; }
button { padding: 0.55rem 1rem; font: inherit; border-radius: 0.6rem; cursor: pointer;
  border: 1px solid color-mix(in srgb, CanvasText 30%, transparent); background: var(--soft); color: inherit; }
.send button { background: var(--accent); border-color: var(--accent); color: white; }
button:hover { filter: brightness(1.1); }
:focus-visible { outline: 3px solid Highlight; outline-offset: 2px; }
.stop { display: none; }
body.streaming:not(:has(#done)) .stop { display: block; }
.stop button { border-color: #c0392b; color: #c0392b; }
form { margin: 0; }
</style>"#;

/// 文档开头与标题栏。`context` 为已用与可用的位置数（未知时为 None）；`models` 不止一个时
/// 标题栏里有选模型的表单（`current` 为当前模型的文件）。
pub fn head(
    description: &str,
    context: Option<(usize, usize)>,
    models: &[ModelChoice],
    current: &str,
    streaming: bool,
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
            "<form method=\"post\" action=\"/model\"><select name=\"model\" aria-label=\"模型\">{options}</select>\
             <button type=\"submit\">换模型</button></form>"
        )
    } else {
        String::new()
    };
    format!(
        "<!doctype html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
         <title>nncoss 本地对话</title>\n\
         <link rel=\"icon\" href=\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Ctext y='13' font-size='14'%3En%3C/text%3E%3C/svg%3E\">\n\
         {STYLE}\n</head>\n<body{}>\n\
         <header class=\"bar\"><h1>nncoss 本地对话</h1><span>{}{context}</span>{picker}</header>\n",
        if streaming {
            " class=\"streaming\""
        } else {
            ""
        },
        escape_html(description),
    )
}

/// 输入框与按钮。`serial` 防止刷新页面时重复发送；`thinking`、`search`、`tools` 是三个选项的
/// 当前状态。
/// 输入区。`voice` 为 true 时表单以 multipart/form-data 提交，带一个选择（或录制）语音的文件
/// 输入，文字可以不填。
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
        "<form class=\"stop\" method=\"post\" action=\"/stop\"><button type=\"submit\">停止</button></form>"
    } else {
        ""
    };
    let history_actions = if has_turns && !streaming {
        "<form method=\"post\" action=\"/retry\"><button type=\"submit\" title=\"重新生成上一轮回复\">重试</button></form>\
         <a class=\"action-link\" href=\"/export\" download=\"nncoss-chat.md\" title=\"导出为 Markdown\">导出</a>"
    } else {
        ""
    };
    let (enctype, required, placeholder, upload) = if voice {
        (
            " enctype=\"multipart/form-data\"",
            "",
            "输入消息或选择语音，按 Enter 发送",
            "<label class=\"think voice\" title=\"选择或录一段语音，识别成文字后发送（可以同时输入文字）\">\
             语音<input type=\"file\" name=\"audio\" accept=\"audio/*\"></label>",
        )
    } else {
        ("", " required", "输入消息，按 Enter 发送", "")
    };
    format!(
        "<footer class=\"composer\">\
         <form class=\"send\" method=\"post\" action=\"/chat\"{enctype}>\
         <input type=\"hidden\" name=\"serial\" value=\"{serial}\">\
         <input type=\"text\" id=\"prompt\" name=\"prompt\"{required} autofocus autocomplete=\"off\" \
         maxlength=\"4096\" placeholder=\"{placeholder}\" aria-label=\"输入消息\">{upload}\
         <label class=\"think\"><input type=\"checkbox\" name=\"think\"{checked}>思考</label>\
         <label class=\"think\"><input type=\"checkbox\" name=\"search\"{searching}>联网</label>\
         <label class=\"think\" title=\"模型可以调用其他模型、联网搜索、打开网页、计算与查询时间\">\
         <input type=\"checkbox\" name=\"tools\"{tooling}>工具</label>\
         <button type=\"submit\">发送</button></form>{stop}{history_actions}\
         <form class=\"reset\" method=\"post\" action=\"/reset\"><button type=\"submit\">清空</button></form>\
         </footer>\n"
    )
}

pub const CONVERSATION_START: &str =
    "<main class=\"scroller\"><div class=\"chat\" role=\"log\" aria-live=\"polite\">\n";

pub const PAGE_END: &str = "</div></main>\n</body>\n</html>\n";

pub const EMPTY: &str = "<p class=\"empty\">还没有消息。</p>\n";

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
