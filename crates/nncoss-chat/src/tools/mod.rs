//! 工具：模型在回答中调用工具（其他模型、联网搜索、打开网页、计算），结果交回模型接着回答。
//!
//! 格式沿用 Qwen3 的聊天模板：可用的工具以 JSON Schema 写进系统提示的 `# Tools` 一节，模型输出
//! `<tool_call>{"name": …, "arguments": {…}}</tool_call>`，结果以
//! `<|im_start|>user\n<tool_response>\n…\n</tool_response><|im_end|>` 交回。一轮之内可以调用
//! 多次（见 [`crate::Conversation::send_with`]），每次调用与结果都记在这一轮里，重新生成、换模型
//! 与重放历史时照样带上。
//!
//! 扩展：实现 [`Tool`] 并加入 [`Toolbox`]；界面用 [`Agent`] 执行调用并收到各种事件。

#[cfg(feature = "browser")]
mod browser_tools;
mod builtin;
pub mod calc;

use std::sync::Arc;

use nncoss_nn::ChatFormat;

use nncoss_knowledge::KnowledgeBase;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::search::Searcher;
use crate::workbench::Workbench;
use crate::{Delta, GenerationOptions};

#[cfg(feature = "browser")]
pub use browser_tools::BrowserControl;
pub use builtin::{
    AskModel, Calculate, CurrentTime, ListModels, OpenPage, SearchKnowledge, WebSearch,
};

/// 一轮中最多调用工具的次数（模型输出工具调用的次数；一次可以调用多个工具）。超过时告诉模型
/// 直接回答，再生成一次（这一次不执行调用）。
pub const MAX_STEPS: usize = 5;
/// 同一轮里重复的调用不再执行，交回这句话。
pub const REPEATED: &str = "this exact call was already made in this turn and its result is above; \
                            use that result and answer the user instead of calling again";
/// 超过 [`MAX_STEPS`] 时交回这句话。
pub const LIMIT: &str = "too many tool calls in this turn; answer the user now with what you have, without calling tools";
/// 交回模型的一个结果最多的字符数（超出的截断并注明）。
pub const RESULT_CHARS: usize = 3000;

/// 模型要调用的一个工具。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// 工具名；模型输出的不是有效的调用时为空。
    pub name: String,
    pub arguments: Value,
    /// `<tool_call>` 与 `</tool_call>` 之间的原文。
    pub raw: String,
}

impl ToolCall {
    pub fn new(name: &str, arguments: Value) -> Self {
        let raw = format!(
            "{{\"name\": {}, \"arguments\": {}}}",
            Value::from(name),
            python_json(&arguments)
        );
        Self {
            name: name.to_string(),
            arguments,
            raw,
        }
    }

    /// 字符串参数（去掉首尾空白，空的视为没有）。
    pub fn text(&self, key: &str) -> Option<&str> {
        self.arguments
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    }

    /// 必需的字符串参数。
    pub fn required(&self, key: &str) -> Result<&str, String> {
        self.text(key)
            .ok_or_else(|| format!("缺少参数 {key}（字符串）"))
    }

    /// 一行说明，例如 `web_search(query="2025 诺贝尔物理学奖")`（参数过长时截断）。
    pub fn summary(&self) -> String {
        if self.name.is_empty() {
            return format!("无效的工具调用：{}", truncate(&self.raw, 80));
        }
        let arguments = match &self.arguments {
            Value::Object(map) => map
                .iter()
                .map(|(key, value)| {
                    let value = match value {
                        Value::String(text) => format!("\"{}\"", truncate(text, 60)),
                        other => truncate(&other.to_string(), 60),
                    };
                    format!("{key}={value}")
                })
                .collect::<Vec<_>>()
                .join(", "),
            Value::Null => String::new(),
            other => truncate(&other.to_string(), 60),
        };
        format!("{}({arguments})", self.name)
    }
}

/// 一次调用与它的结果。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolUse {
    pub call: ToolCall,
    /// 交回模型的结果；出错时为错误说明（同样交回模型）。
    pub result: Result<String, String>,
}

impl ToolUse {
    /// `<tool_response>` 里的文字。
    pub fn response(&self) -> String {
        match &self.result {
            Ok(text) => text.clone(),
            Err(error) => format!("Error: {error}"),
        }
    }
}

/// 一轮中调用工具的一步：模型的输出（思考与含 `<tool_call>` 的原文）与各个调用的结果。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Step {
    pub thinking: String,
    pub text: String,
    pub uses: Vec<ToolUse>,
}

impl Step {
    /// 去掉工具调用后模型说的话（例如“我来搜索一下。”）。
    pub fn visible_text(&self) -> String {
        let text = strip_calls(&self.text);
        if bare_call(&text).is_some() {
            String::new()
        } else {
            text
        }
    }
}

/// 整个回答只是一个调用的 JSON（可以包在 ``` 代码块里）：小模型有时漏写 `<tool_call>`。
pub fn bare_call(text: &str) -> Option<ToolCall> {
    let mut body = text.trim();
    if let Some(fenced) = body.strip_prefix("```") {
        body = fenced
            .trim_start_matches(|character: char| character.is_ascii_alphanumeric())
            .trim_end()
            .strip_suffix("```")?
            .trim();
    }
    if !(body.starts_with('{') && body.ends_with('}')) {
        return None;
    }
    let call = parse_call(body);
    (!call.name.is_empty() && call.arguments.is_object()).then_some(call)
}

/// 找出文字中的工具调用（`<tool_call>` 没有闭合时到结尾为止）。
pub fn parse_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        let (body, next) = match after.find("</tool_call>") {
            Some(end) => (&after[..end], &after[end + "</tool_call>".len()..]),
            None => (after, ""),
        };
        calls.push(parse_call(body.trim()));
        rest = next;
    }
    calls
}

/// 把 JSON 字符串字面量里未转义的反斜杠（如 LaTeX 的 `\frac`、`\alpha`）补成 `\\`。
fn repair_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut chars = text.chars().peekable();
    let mut in_string = false;
    while let Some(ch) = chars.next() {
        if !in_string {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
            continue;
        }
        if ch == '"' {
            in_string = false;
            out.push(ch);
        } else if ch == '\\' {
            match chars.peek().copied() {
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') => {
                    out.push(ch);
                    if let Some(next) = chars.next() {
                        out.push(next);
                    }
                }
                _ => out.push_str("\\\\"),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_json_object(raw: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw)
        .ok()
        .or_else(|| serde_json::from_str::<Value>(&repair_escapes(raw)).ok())
}

fn parse_call(raw: &str) -> ToolCall {
    let invalid = || ToolCall {
        name: String::new(),
        arguments: Value::Null,
        raw: raw.to_string(),
    };
    // 模型有时在 JSON 前后多写几个字，或带未转义 LaTeX 反斜杠：取第一个 { 到最后一个 } 并容错。
    let value = parse_json_object(raw).or_else(|| {
        let start = raw.find('{')?;
        let end = raw.rfind('}')?;
        (start < end)
            .then(|| parse_json_object(&raw[start..=end]))
            .flatten()
    });
    let Some(Value::Object(mut object)) = value else {
        return invalid();
    };
    let Some(Value::String(name)) = object.remove("name") else {
        return invalid();
    };
    let arguments = object
        .remove("arguments")
        .or_else(|| object.remove("parameters"))
        .unwrap_or(Value::Object(Map::new()));
    // 参数写成了 JSON 字符串时解开。
    let arguments = match arguments {
        Value::String(text) => parse_json_object(&text).unwrap_or(Value::String(text)),
        other => other,
    };
    ToolCall {
        name: name.trim().to_string(),
        arguments,
        raw: raw.to_string(),
    }
}

/// 去掉文字中的工具调用。
pub fn strip_calls(text: &str) -> String {
    let mut kept = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        kept.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        rest = match after.find("</tool_call>") {
            Some(end) => &after[end + "</tool_call>".len()..],
            None => "",
        };
    }
    kept.push_str(rest);
    kept.trim().to_string()
}

/// 工具调用结果交回模型的文字（默认沿用 ChatML 模板；跨模板调用请用 [`responses_text_for`]）。
pub fn responses_text(uses: &[ToolUse]) -> String {
    responses_text_for(ChatFormat::ChatMl, uses)
}

/// 按给定 [`ChatFormat`] 把工具调用结果拼成回传给模型的 user/tool 消息。
pub fn responses_text_for(template: ChatFormat, uses: &[ToolUse]) -> String {
    let mut inner = String::new();
    for item in uses {
        if !inner.is_empty() {
            inner.push('\n');
        }
        inner.push_str("<tool_response>\n");
        inner.push_str(&item.response());
        inner.push_str("\n</tool_response>");
    }
    match template {
        ChatFormat::ChatMl => format!("<|im_start|>user\n{inner}<|im_end|>\n"),
        ChatFormat::Llama3 => {
            format!("<|start_header_id|>user<|end_header_id|>\n\n{inner}<|eot_id|>")
        }
        ChatFormat::Harmony => format!("<|start|>user<|message|>{inner}<|eot|>"),
        ChatFormat::Mistral => format!("[INST] {inner} [/INST]"),
        ChatFormat::Raw => format!("User:\n{inner}\n"),
    }
}

/// 前 `limit` 个字符；截断时加省略号。
pub fn truncate(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((index, _)) => format!("{}…", &text[..index]),
        None => text.to_string(),
    }
}

/// 与 Python `json.dumps(ensure_ascii=False)` 相同的写法（`, ` 与 `: ` 分隔），
/// 也就是 Qwen3 模板中 `tojson` 的输出。
pub fn python_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    Value::from(key.as_str()),
                    python_json(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// 工具的说明：名字、给模型看的描述与参数的 JSON Schema。
#[derive(Clone, Debug)]
pub struct Spec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl Spec {
    /// 写进系统提示的一行（OpenAI 的 function 格式）。
    pub fn json(&self) -> String {
        python_json(&json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }))
    }
}

/// 工具运行时能用的东西。
pub struct Context<'a> {
    /// 本地的模型（调用其他模型时加载）。
    pub workbench: &'a mut Workbench,
    pub searcher: &'a Searcher,
    /// 当前的生成设置（调用其他模型时沿用）。
    pub options: &'a GenerationOptions,
    /// 运行中的输出（例如被调用的模型逐段生成的回答），返回 false 时应尽快停止。
    pub progress: &'a mut dyn FnMut(&str) -> bool,
}

/// 一个工具。实现它并加入 [`Toolbox`] 即可让模型调用。
pub trait Tool {
    fn spec(&self) -> Spec;
    /// 执行一次调用，返回交给模型的文字；出错时的说明同样交给模型。
    fn call(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String>;
}

/// 一组工具。
#[derive(Default)]
pub struct Toolbox {
    tools: Vec<Box<dyn Tool>>,
}

impl Toolbox {
    pub fn new() -> Self {
        Self::default()
    }

    /// 内置的全部工具：列出与调用本地模型、联网搜索、打开网页、计算与当前时间；
    /// 给出本地知识库时一并加入 `search_knowledge`。
    pub fn standard(workbench: &Workbench) -> Self {
        Self::with_knowledge(workbench, None)
    }

    pub fn with_knowledge(workbench: &Workbench, knowledge: Option<Arc<KnowledgeBase>>) -> Self {
        let mut toolbox = Self::new();
        toolbox.add(ListModels);
        toolbox.add(AskModel::new(workbench));
        toolbox.add(WebSearch);
        toolbox.add(OpenPage);
        toolbox.add(Calculate);
        toolbox.add(CurrentTime);
        if let Some(base) = knowledge {
            toolbox.add(SearchKnowledge::new(base));
        }
        #[cfg(feature = "browser")]
        if std::env::var_os("NNCOSS_BROWSER_CONTROL").is_some_and(|v| v == "1") {
            let allow_js = std::env::var_os("NNCOSS_BROWSER_JS").is_some_and(|v| v == "1");
            toolbox.add(BrowserControl::new(allow_js));
        }
        toolbox
    }

    /// 显式开启受控 AI 浏览器交互工具（`allow_js` 默认建议为 `false`，开启时仍由 CDP `Fetch` 拦截内网地址）。
    #[cfg(feature = "browser")]
    pub fn with_browser_control(mut self, allow_js: bool) -> Self {
        self.add(BrowserControl::new(allow_js));
        self
    }

    pub fn add(&mut self, tool: impl Tool + 'static) {
        self.tools.push(Box::new(tool));
    }

    pub fn specs(&self) -> Vec<Spec> {
        self.tools.iter().map(|tool| tool.spec()).collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.specs().into_iter().map(|spec| spec.name).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// 系统提示中的 `# Tools` 一节（与 Qwen3 模板的写法相同）。
    pub fn prompt(&self) -> String {
        let mut text = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                        You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
            .to_string();
        for spec in self.specs() {
            text.push('\n');
            text.push_str(&spec.json());
        }
        text.push_str(
            "\n</tools>\n\nFor each function call, return a json object with function name and \
             arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
             {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
        text
    }

    /// 执行一次调用；结果过长时截断。
    pub fn run(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        if call.name.is_empty() {
            return Err(
                "the tool call is not valid JSON of the form {\"name\": ..., \"arguments\": {...}}"
                    .into(),
            );
        }
        let Some(tool) = self.tools.iter().find(|tool| tool.spec().name == call.name) else {
            return Err(format!(
                "no tool named \"{}\"; available tools: {}",
                call.name,
                self.names().join(", ")
            ));
        };
        tool.call(call, context).map(|text| {
            if text.chars().count() > RESULT_CHARS {
                format!(
                    "{}\n…（结果过长，只保留前 {RESULT_CHARS} 个字符）",
                    truncate(&text, RESULT_CHARS).trim_end_matches('…')
                )
            } else {
                text
            }
        })
    }
}

/// 带工具生成时，对话交给界面的事情：显示生成的文字、执行工具调用。
pub trait Host {
    /// 生成的一段文字；返回 false 时停止。
    fn delta(&mut self, delta: Delta<'_>) -> bool;
    /// 执行一次调用。
    fn call(&mut self, call: &ToolCall) -> Result<String, String>;
    /// 没有执行的调用（重复的或超过次数的）与交回模型的说明，供界面显示。
    fn skipped(&mut self, _call: &ToolCall, _result: &Result<String, String>) {}
    /// 执行工具时收到了停止的要求（这一轮就此结束）。
    fn stopped(&self) -> bool {
        false
    }
}

/// [`Agent`] 交给界面的事件。
pub enum Event<'a> {
    /// 生成的一段文字（`delta.call` 为真时是工具调用的原文，界面通常不显示）。
    Delta(Delta<'a>),
    /// 开始执行一次调用。
    Call(&'a ToolCall),
    /// 工具运行中的输出（例如被调用的模型的回答）。
    Output(&'a str),
    /// 调用的结果。
    Result(&'a ToolCall, &'a Result<String, String>),
}

/// 常用的 [`Host`]：用工具箱、工作台与搜索执行调用，界面只处理事件。
/// 事件回调返回 false 表示要求停止。
pub struct Agent<'a, F> {
    pub toolbox: &'a Toolbox,
    pub workbench: &'a mut Workbench,
    pub searcher: &'a Searcher,
    pub options: GenerationOptions,
    pub on_event: F,
    stopped: bool,
}

impl<'a, F: FnMut(Event<'_>) -> bool> Agent<'a, F> {
    pub fn new(
        toolbox: &'a Toolbox,
        workbench: &'a mut Workbench,
        searcher: &'a Searcher,
        options: GenerationOptions,
        on_event: F,
    ) -> Self {
        Self {
            toolbox,
            workbench,
            searcher,
            options,
            on_event,
            stopped: false,
        }
    }
}

impl<F: FnMut(Event<'_>) -> bool> Host for Agent<'_, F> {
    fn delta(&mut self, delta: Delta<'_>) -> bool {
        let keep = (self.on_event)(Event::Delta(delta));
        self.stopped |= !keep;
        keep
    }

    fn call(&mut self, call: &ToolCall) -> Result<String, String> {
        if self.stopped {
            return Err("stopped by the user".into());
        }
        self.stopped |= !(self.on_event)(Event::Call(call));
        let result = {
            let on_event = &mut self.on_event;
            let stopped = &mut self.stopped;
            let mut progress = |text: &str| {
                let keep = on_event(Event::Output(text));
                *stopped |= !keep;
                keep
            };
            let mut context = Context {
                workbench: &mut *self.workbench,
                searcher: self.searcher,
                options: &self.options,
                progress: &mut progress,
            };
            self.toolbox.run(call, &mut context)
        };
        self.stopped |= !(self.on_event)(Event::Result(call, &result));
        result
    }

    fn skipped(&mut self, call: &ToolCall, result: &Result<String, String>) {
        self.stopped |= !(self.on_event)(Event::Call(call));
        self.stopped |= !(self.on_event)(Event::Result(call, result));
    }

    fn stopped(&self) -> bool {
        self.stopped
    }
}

#[cfg(test)]
mod tests;
