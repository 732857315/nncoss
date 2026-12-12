//! 内置的工具。

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use nncoss_knowledge::{Kind, KnowledgeBase};
use serde_json::json;

use super::{Context, Spec, Tool, ToolCall, calc, truncate};
use crate::search::{CONTEXT_CHARS, listing};
use crate::workbench::Workbench;
use crate::{Device, Finish, GenerationOptions};

/// 被调用的模型不限长度时，最多生成的 token 数。
const ASK_TOKENS: usize = 2048;
/// 打开网页时交回的正文字数。
const PAGE_CHARS: usize = 2800;

/// 列出本地的模型。
pub struct ListModels;

impl Tool for ListModels {
    fn spec(&self) -> Spec {
        Spec {
            name: "list_models".into(),
            description: "List the local language models that ask_model can call, with their \
                          weight format, parameter count and size."
                .into(),
            parameters: json!({"type": "object", "properties": {}, "required": []}),
        }
    }

    fn call(&self, _call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        context.workbench.rescan();
        let device = context.workbench.device();
        let lines: Vec<String> = context
            .workbench
            .models()
            .iter()
            .filter(|model| device == Device::Cpu || model.runs_on_gpu())
            .map(|model| format!("{}: {}", model.name, model.summary()))
            .collect();
        if lines.is_empty() {
            return Err("there are no local models".into());
        }
        Ok(lines.join("\n"))
    }
}

/// 把问题交给另一个本地模型，返回它的回答。
pub struct AskModel {
    /// (名字, 说明)：当前设备能运行的模型。
    models: Vec<(String, String)>,
}

impl AskModel {
    pub fn new(workbench: &Workbench) -> Self {
        let device = workbench.device();
        Self {
            models: workbench
                .models()
                .iter()
                .filter(|model| device == Device::Cpu || model.runs_on_gpu())
                .map(|model| (model.name.clone(), model.summary()))
                .collect(),
        }
    }
}

impl Tool for AskModel {
    fn spec(&self) -> Spec {
        let names: Vec<&str> = self.models.iter().map(|(name, _)| name.as_str()).collect();
        let listed: Vec<String> = self
            .models
            .iter()
            .map(|(name, summary)| format!("{name} ({summary})"))
            .collect();
        let mut model = json!({
            "type": "string",
            "description": format!(
                "Name of the model to ask. Models with more parameters are usually more capable. \
                 Available: {}",
                listed.join("; ")
            ),
        });
        if !names.is_empty() {
            model["enum"] = json!(names);
        }
        Spec {
            name: "ask_model".into(),
            description: "Ask another local language model and return its answer. Use it to \
                          delegate a sub-task, to get a second opinion, or when a larger model \
                          would answer better. The other model does not see this conversation, \
                          so put everything it needs into the prompt."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "model": model,
                    "prompt": {"type": "string", "description": "The complete question or task for that model."},
                    "system": {"type": "string", "description": "Optional system prompt for that model."},
                },
                "required": ["model", "prompt"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        let model = call.required("model")?;
        let prompt = call.required("prompt")?;
        let path = context.workbench.find(model)?;
        if context.workbench.device() == Device::Gpu
            && context
                .workbench
                .info(&path)
                .is_some_and(|info| !info.runs_on_gpu())
        {
            return Err(format!(
                "{model} is outside the GPU's supported range; choose another model"
            ));
        }
        let engine = context.workbench.load(&path)?;
        let mut conversation = engine
            .conversation(call.text("system"))
            .map_err(|error| error.to_string())?;
        let options = GenerationOptions {
            max_new_tokens: match context.options.max_new_tokens {
                0 => ASK_TOKENS,
                limit => limit,
            },
            ..*context.options
        };
        let progress = &mut context.progress;
        let turn = conversation
            .send(prompt, &options, |delta| {
                // 思考不显示，但照样询问是否停止。
                progress(if delta.thinking || delta.call {
                    ""
                } else {
                    delta.text
                })
            })
            .map_err(|error| error.to_string())?;
        match turn.finish {
            Finish::Stopped => Err("stopped by the user".into()),
            Finish::Length => Ok(format!("{}\n…（回答达到长度上限）", turn.reply)),
            Finish::Done => Ok(turn.reply.clone()),
        }
    }
}

/// 用搜索引擎搜索，返回前几条结果与网页摘录。
pub struct WebSearch;

impl Tool for WebSearch {
    fn spec(&self) -> Spec {
        Spec {
            name: "web_search".into(),
            description: "Search the web with a search engine and return the top results \
                          (title, URL and an excerpt). Use it for recent events, current \
                          information, or facts you are not sure about."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                },
                "required": ["query"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        let query = call.required("query")?;
        let (query, sources, pages) = context.searcher.gather(query)?;
        Ok(format!(
            "搜索“{query}”的结果（来自搜索引擎，可能不完整或有误）：\n{}",
            listing(&sources, &pages, CONTEXT_CHARS)
        ))
    }
}

/// 打开网页，返回标题与正文。
pub struct OpenPage;

impl Tool for OpenPage {
    fn spec(&self) -> Spec {
        Spec {
            name: "open_page".into(),
            description: "Open a public web page (http or https) and return its title and main \
                          text, e.g. to read a search result in full."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The address of the page."},
                },
                "required": ["url"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        let url = call.required("url")?;
        let (title, text) = context.searcher.read(url)?;
        if text.is_empty() {
            return Err("the page has no readable text".into());
        }
        Ok(format!("{title}\n{url}\n\n{}", truncate(&text, PAGE_CHARS)))
    }
}

/// 计算数学表达式。
pub struct Calculate;

impl Tool for Calculate {
    fn spec(&self) -> Spec {
        Spec {
            name: "calculate".into(),
            description: "Evaluate a math expression exactly, e.g. 12*(3+4)^2, 2^100, 20!, \
                          sqrt(2), sin(pi/6). Supports + - * / % ^, parentheses, factorial, \
                          functions sqrt cbrt abs exp ln log10 log2 sin cos tan asin acos atan \
                          floor ceil round min max, and constants pi and e. Integers are exact."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The expression to evaluate."},
                },
                "required": ["expression"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, _context: &mut Context<'_>) -> Result<String, String> {
        let expression = call.required("expression")?;
        calc::evaluate(expression).map(|value| format!("{expression} = {value}"))
    }
}

/// 查询当前 UTC 日期与时间（纯 Rust 标准库计算，零外部依赖）。
pub struct CurrentTime;

impl Tool for CurrentTime {
    fn spec(&self) -> Spec {
        Spec {
            name: "current_time".into(),
            description: "Return the current UTC date, time, weekday and Unix timestamp.".into(),
            parameters: json!({"type": "object", "properties": {}, "required": []}),
        }
    }

    fn call(&self, _call: &ToolCall, _context: &mut Context<'_>) -> Result<String, String> {
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_secs();
        let days = (seconds / 86_400) as i64;
        let rem = seconds % 86_400;
        let hour = rem / 3600;
        let minute = (rem % 3600) / 60;
        let second = rem % 60;
        let (year, month, day) = civil_from_days(days);
        const WEEKDAYS: [&str; 7] = [
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
            "Monday",
            "Tuesday",
            "Wednesday",
        ];
        let weekday = WEEKDAYS[days.rem_euclid(7) as usize];
        Ok(format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z ({weekday}, unix={seconds})"
        ))
    }
}

/// Howard Hinnant 公历转换：自 1970-01-01 起的天数 → `(年, 月, 日)`。
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = y + i64::from(month <= 2);
    (year, month, day)
}

/// 检索本地知识库（`--knowledge <目录>`）。
pub struct SearchKnowledge {
    base: Arc<KnowledgeBase>,
}

impl SearchKnowledge {
    pub fn new(base: Arc<KnowledgeBase>) -> Self {
        Self { base }
    }
}

impl Tool for SearchKnowledge {
    fn spec(&self) -> Spec {
        Spec {
            name: "search_knowledge".into(),
            description: "Search the local offline knowledge base (textbooks, algorithm wiki, and \
                          verified notes) and return the most relevant passages."
                .into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or question to search."},
                    "limit": {"type": "integer", "description": "Maximum passages to return (1-8, default 4)."},
                },
                "required": ["query"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, _context: &mut Context<'_>) -> Result<String, String> {
        let query = call.required("query")?;
        let limit = call
            .arguments
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .map(|n| (n as usize).clamp(1, 8))
            .unwrap_or(4);
        let hits = self.base.search(query, limit);
        if hits.is_empty() {
            return Ok(format!("知识库中未找到与“{query}”相关的内容。"));
        }
        let formatted: Vec<String> = hits
            .iter()
            .enumerate()
            .map(|(index, hit)| {
                let kind = match hit.kind {
                    Kind::Note => "笔记",
                    Kind::Passage => "资料",
                };
                format!(
                    "[{}]（{kind} · {}）\n{}",
                    index + 1,
                    hit.source,
                    truncate(&hit.text, 600)
                )
            })
            .collect();
        Ok(formatted.join("\n\n"))
    }
}
