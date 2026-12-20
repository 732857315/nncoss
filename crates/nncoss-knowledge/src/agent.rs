use std::collections::HashSet;
use std::net::{IpAddr, ToSocketAddrs};
use std::process::Command;
use std::sync::Arc;

use nncoss_llm::{Decoder, DecoderSession, InputSparsity, KvPrecision, Model, SamplingConfig};
use nncoss_nn::{ChatFormat, Device};
use serde::Serialize;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::index::terms;
use crate::store::{Kind, KnowledgeBase};

pub const EOS_TOKENS: [u32; 2] = [151643, 151645];
const NO_THINK: &str = "<think>\n\n</think>\n\n";
const PASSAGE_CHARS: usize = 360;
const PAGE_CHARS: usize = 4000;
const PREFETCH_CHARS: usize = 300;
const MIN_SUPPORT: f32 = 0.6;
/// 作答之后追问最终选项；模型给 A–D 的概率反映它对自己答案的把握（见 `docs/brain-experiments.md`）。
const CONFIDENCE_QUESTION: &str = "你的最终答案是哪个选项？只回答一个字母。";
const CHOICES: [&str; 4] = ["A", "B", "C", "D"];
const REFERENCE_INTRO: &str =
    "下面是按题目从课本等资料中检索到的几段内容，不一定与题目相关，仅供参考。";
/// 思考写满一轮的 token 仍未结束时，由框架替模型收尾的话（Qwen 推荐的思考预算做法）。
const THINK_CLOSE: &str = "\n\n思考时间有限，我现在根据已有的思考直接给出答案。\n</think>\n\n";
const ROUNDS_USED_UP: &str = "工具调用次数已用完，请根据已有信息直接作答。";
const INSTRUCTION: &str = "你的知识保存在外部知识库里，知识库中有幼儿园到高中的课本、计算机与算法资料，以及你以前记下的笔记。回答需要事实、概念、公式、方法或课文内容的问题时，先用 search_knowledge 查找，再依据查到的内容作答；学到以后用得上的知识时，用 write_note 记下来。";
const BROWSE_INSTRUCTION: &str = "需要网页上的内容时，用 browse 打开网址阅读。";
const LEARN_PROMPT: &str = "请把刚才从资料中学到、以后解决同类问题时用得上的知识归纳成一条简洁的笔记。只写知识本身（概念、规律、公式、方法或事实），不要写本题的答案，也不要写推理过程。";
const SEARCH_TOOL: &str = r#"{"type": "function", "function": {"name": "search_knowledge", "description": "在知识库（课本、计算机与算法资料、你记下的笔记）中检索，返回最相关的几段内容。", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "要检索的关键词或问题"}}, "required": ["query"]}}}"#;
const NOTE_TOOL: &str = r#"{"type": "function", "function": {"name": "write_note", "description": "把一条以后用得上的知识记入知识库，以后检索时可以找到。", "parameters": {"type": "object", "properties": {"content": {"type": "string", "description": "要记下的知识，写成简洁完整的陈述"}}, "required": ["content"]}}}"#;
const BROWSE_TOOL: &str = r#"{"type": "function", "function": {"name": "browse", "description": "打开一个网址，返回网页的正文文字。", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "以 http:// 或 https:// 开头的网址"}}, "required": ["url"]}}}"#;

#[derive(Clone, Debug)]
pub struct AgentConfig {
    pub thinking: bool,
    pub tools: bool,
    pub browse: bool,
    pub learn: bool,
    pub prefetch: bool,
    /// 作答前用题目检索一次，把查到的段落作为参考资料写在问题前面（不经过工具调用）。
    /// 与 `tools: false` 同用时模型只读这些资料，是“大脑 + 书籍”的只读对照。
    pub reference: bool,
    /// `reference` 条件下用来检索的文字；默认用题目本身。对照实验可换成别的题目，
    /// 得到格式与长度相同、但不对题的资料。
    pub reference_query: Option<String>,
    pub turn_tokens: usize,
    /// 思考模式下一轮写满 `turn_tokens` 仍未结束思考时，框架补上结束思考的话，
    /// 再让模型用最多这么多 token 作答；0 表示不补，这一轮就没有可见的回答。
    pub think_answer_tokens: usize,
    pub tool_rounds: usize,
    pub search_limit: usize,
    pub sampling: SamplingConfig,
    pub seed: u64,
    /// KV Cache 精度；None 时用引擎默认（Q4 模型为 f16）。
    pub kv: Option<KvPrecision>,
    /// decode 时各部分矩阵输入丢弃的通道比例；默认不稀疏化。
    pub sparsity: InputSparsity,
    /// 由框架写好的第一轮回复开头（非思考模式下接在空思考块之后），模型从这里接着写；默认为空。
    /// 用来检验读了资料以后先推理再作答的效果，见 docs/decisions.md。
    pub reply_prefix: String,
    /// 设定后先不用工具作答，再追问最终选项（A–D）；最高概率低于这个值时，
    /// 才按其余设置（如 `prefetch`）查资料重新作答。只适用于单选题。
    pub consult_below: Option<f32>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            thinking: false,
            tools: true,
            browse: false,
            learn: true,
            prefetch: false,
            reference: false,
            reference_query: None,
            turn_tokens: 1024,
            think_answer_tokens: 512,
            tool_rounds: 6,
            search_limit: 4,
            sampling: SamplingConfig::default(),
            seed: 0,
            kv: None,
            sparsity: InputSparsity::NONE,
            reply_prefix: String::new(),
            consult_below: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Answer {
    pub reply: String,
    pub transcript: String,
    pub searches: Vec<String>,
    pub pages: Vec<String>,
    pub notes: Vec<u64>,
    pub rejected: usize,
    pub generated: usize,
    /// `consult_below` 模式下，不查资料作答后对最终选项的把握（A–D 中最高的概率）。
    pub confidence: Option<f32>,
    /// `consult_below` 模式下是否因为把握不足而查了资料重新作答。
    pub consulted: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

fn format_user_turn(format: ChatFormat, content: &str) -> String {
    format.non_assistant_turn("user", content)
}

fn format_system_turn(format: ChatFormat, content: &str) -> String {
    format.non_assistant_turn("system", content)
}

pub fn system_prompt_for(format: ChatFormat, config: &AgentConfig) -> String {
    if !config.tools {
        return String::new();
    }
    let mut tools = vec![SEARCH_TOOL, NOTE_TOOL];
    let mut instruction = INSTRUCTION.to_string();
    if config.browse {
        tools.push(BROWSE_TOOL);
        instruction.push_str(BROWSE_INSTRUCTION);
    }
    let body = format!(
        "{instruction}\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
        tools.join("\n")
    );
    if format == ChatFormat::Mistral {
        body
    } else {
        format_system_turn(format, &body)
    }
}

pub fn system_prompt(config: &AgentConfig) -> String {
    system_prompt_for(ChatFormat::ChatMl, config)
}

pub fn assistant_open_for(format: ChatFormat, thinking: bool) -> String {
    let mut out = format.assistant_header().to_string();
    if !thinking && format == ChatFormat::ChatMl {
        out.push_str(NO_THINK);
    }
    out
}

pub fn assistant_open(thinking: bool) -> &'static str {
    if thinking {
        "<|im_start|>assistant\n"
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }
}

/// 思考模式的一轮回复里还没有出现结束思考的标记。
pub fn thinking_unfinished(text: &str) -> bool {
    !text.contains("</think>")
}

pub fn visible(text: &str) -> &str {
    if let Some(position) = text.rfind("</think>") {
        return text[position + "</think>".len()..].trim();
    }
    if text.trim_start().starts_with("<think>") {
        return "";
    }
    text.trim()
}

/// 模型常把题目里的 LaTeX（如 `\quad`、`\left`）原样抄进 JSON 字符串，
/// 这些反斜杠不构成合法转义。把它们改成字面反斜杠后再解析一次。
fn repair_escapes(body: &str) -> String {
    let chars: Vec<char> = body.chars().collect();
    let mut repaired = String::with_capacity(body.len() + 8);
    let mut index = 0;
    while index < chars.len() {
        let current = chars[index];
        if current != '\\' {
            repaired.push(current);
            index += 1;
            continue;
        }
        let next = chars.get(index + 1).copied();
        let unicode = next == Some('u')
            && chars.len() >= index + 6
            && chars[index + 2..index + 6]
                .iter()
                .all(char::is_ascii_hexdigit);
        match next {
            Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {
                repaired.push('\\');
                repaired.push(chars[index + 1]);
                index += 2;
            }
            Some('u') if unicode => {
                repaired.push('\\');
                index += 1;
            }
            _ => {
                repaired.push_str("\\\\");
                index += 1;
            }
        }
    }
    repaired
}

pub fn parse_tool_calls(text: &str) -> Vec<Result<ToolCall, String>> {
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        let (body, next) = match after.find("</tool_call>") {
            Some(end) => (&after[..end], &after[end + "</tool_call>".len()..]),
            None => (after, ""),
        };
        let parsed = serde_json::from_str::<Value>(body.trim())
            .or_else(|error| {
                serde_json::from_str::<Value>(&repair_escapes(body.trim())).map_err(|_| error)
            })
            .map_err(|error| format!("工具调用不是合法的 JSON：{error}"))
            .and_then(|value| {
                let name = value
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("工具调用缺少 name")?
                    .to_string();
                let arguments = value.get("arguments").cloned().unwrap_or(Value::Null);
                Ok(ToolCall { name, arguments })
            });
        calls.push(parsed);
        rest = next;
    }
    calls
}

fn opening_prefix(format: ChatFormat, config: &AgentConfig, user_content: &str) -> String {
    let mut out = String::from(format.conversation_prefix());
    let sys = system_prompt_for(format, config);
    if format == ChatFormat::Mistral && !sys.is_empty() {
        out.push_str(&format_user_turn(
            format,
            &format!("{sys}\n\n{user_content}"),
        ));
    } else {
        out.push_str(&sys);
        out.push_str(&format_user_turn(format, user_content));
    }
    out
}

pub fn opening_prompt_for(format: ChatFormat, config: &AgentConfig, question: &str) -> String {
    format!(
        "{}{}",
        opening_prefix(format, config, question),
        assistant_open_for(format, config.thinking)
    )
}

pub fn opening_prompt(config: &AgentConfig, question: &str) -> String {
    opening_prompt_for(ChatFormat::ChatMl, config, question)
}

pub fn prefetch_turn_for(format: ChatFormat, query: &str, output: &str, thinking: bool) -> String {
    let arguments = serde_json::json!({ "query": query }).to_string();
    let call_body = format!(
        "<tool_call>\n{{\"name\": \"search_knowledge\", \"arguments\": {arguments}}}\n</tool_call>"
    );
    let (prefix, target, tail) = format.assistant_turn(&call_body, true);
    let response_body = format!("<tool_response>\n{output}\n</tool_response>");
    format!(
        "{prefix}{target}{tail}{}{}",
        format_user_turn(format, &response_body),
        assistant_open_for(format, thinking)
    )
}

pub fn prefetch_turn(query: &str, output: &str, thinking: bool) -> String {
    prefetch_turn_for(ChatFormat::ChatMl, query, output, thinking)
}

/// 清理题目里的 LaTeX 控制词与套话，并拆出题干与选项／分条子查询，避免截断丢失后半部分关键实体。
pub fn extract_queries(question: &str) -> Vec<String> {
    let cleaned = strip_exam_noise(question);
    let mut queries = Vec::new();
    let mut current = String::new();
    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let is_option = trimmed.starts_with("A.")
            || trimmed.starts_with("B.")
            || trimmed.starts_with("C.")
            || trimmed.starts_with("D.")
            || trimmed.starts_with("A、")
            || trimmed.starts_with("B、")
            || trimmed.starts_with("C、")
            || trimmed.starts_with("D、")
            || trimmed.starts_with('①')
            || trimmed.starts_with('②')
            || trimmed.starts_with('③')
            || trimmed.starts_with('④');
        if is_option {
            if !current.trim().is_empty() {
                queries.push(std::mem::take(&mut current));
            }
            queries.push(trimmed.to_string());
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(trimmed);
        }
    }
    if !current.trim().is_empty() {
        queries.insert(0, current);
    }
    if queries.is_empty() {
        let fallback = question.trim();
        if !fallback.is_empty() {
            queries.push(fallback.chars().take(PREFETCH_CHARS).collect());
        }
    }
    queries.truncate(6);
    queries
}

fn strip_exam_noise(text: &str) -> String {
    let mut cleaned = text.to_string();
    for noise in [
        "\\quad",
        "\\qquad",
        "\\left",
        "\\right",
        "\\mathrm",
        "\\text",
        "\\displaystyle",
        "下列说法正确的是",
        "下列说法不正确的是",
        "下列说法错误的是",
        "下列叙述正确的是",
        "下列有关说法正确的是",
        "下列关于",
        "不正确的是",
        "正确的是",
        "如图所示",
        "故选",
    ] {
        cleaned = cleaned.replace(noise, " ");
    }
    cleaned
        .chars()
        .map(|ch| match ch {
            '$' | '{' | '}' | '\\' => ' ',
            other => other,
        })
        .collect()
}

/// 围绕最命中的查询词簇截取不超过 `limit` 个字符的句子对齐窗口；短段落原样返回。
fn snippet(text: &str, query: &str, limit: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= limit {
        return text.to_string();
    }
    let query_terms: HashSet<String> = terms(query).into_iter().collect();
    if query_terms.is_empty() {
        return truncate(text, limit);
    }
    // 找每个句子与查询词的命中数，围绕最密集区间展开窗口。
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut start = 0usize;
    for (idx, &ch) in chars.iter().enumerate() {
        let end = idx + 1;
        if matches!(ch, '。' | '！' | '？' | '\n') || end == chars.len() {
            let piece: String = chars[start..end].iter().collect();
            let hits = terms(&piece)
                .into_iter()
                .filter(|term| query_terms.contains(term))
                .count();
            spans.push((start, end, hits));
            start = end;
        }
    }
    let Some(best_idx) = spans
        .iter()
        .enumerate()
        .filter(|(_, (_, _, hits))| *hits > 0)
        .max_by_key(|(_, (_, _, hits))| *hits)
        .map(|(idx, _)| idx)
    else {
        return truncate(text, limit);
    };
    let (mut win_start, mut win_end, _) = spans[best_idx];
    if win_end - win_start > limit {
        let end = (win_start + limit).min(chars.len());
        let mut out: String = chars[win_start..end].iter().collect();
        if win_start > 0 {
            out.insert(0, '…');
        }
        if end < chars.len() {
            out.push('…');
        }
        return out;
    }
    let (mut left, mut right) = (best_idx, best_idx);
    loop {
        let mut expanded = false;
        if right + 1 < spans.len() && spans[right + 1].1 - win_start <= limit {
            right += 1;
            win_end = spans[right].1;
            expanded = true;
        }
        if left > 0 && win_end - spans[left - 1].0 <= limit {
            left -= 1;
            win_start = spans[left].0;
            expanded = true;
        }
        if !expanded {
            break;
        }
    }
    let mut out = String::new();
    if win_start > 0 {
        out.push('…');
    }
    out.extend(&chars[win_start..win_end]);
    if win_end < chars.len() {
        out.push('…');
    }
    out
}

/// 检索知识库并格式化成工具回复；引用到的课本段落记入 `sources`，供笔记依据检查使用。
fn search_output(
    base: &KnowledgeBase,
    query: &str,
    limit: usize,
    sources: &mut Vec<String>,
) -> String {
    format_hits(&base.search(query, limit), query, sources)
}

fn search_output_rrf(
    base: &KnowledgeBase,
    raw_query: &str,
    limit: usize,
    sources: &mut Vec<String>,
) -> String {
    let queries = extract_queries(raw_query);
    format_hits(&base.search_rrf(&queries, limit), raw_query, sources)
}

fn format_hits(hits: &[crate::store::Hit], query: &str, sources: &mut Vec<String>) -> String {
    if hits.is_empty() {
        return "知识库中没有找到相关内容".to_string();
    }
    hits.iter()
        .map(|hit| match hit.kind {
            Kind::Note => format!("[笔记 {}] {}", hit.id, hit.text),
            Kind::Passage => {
                if !sources.contains(&hit.id) {
                    sources.push(hit.id.clone());
                }
                format!(
                    "[{}] {}",
                    hit.source,
                    snippet(&hit.text, query, PASSAGE_CHARS)
                )
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// 预取检索条件下模型开口前看到的完整提示：先用题目（含题干与选项结构化拆解 + RRF）检索一次，
/// 把这次调用和结果写进对话。返回提示和所用的检索词。
pub fn prefetch_prompt_for(
    format: ChatFormat,
    base: &KnowledgeBase,
    config: &AgentConfig,
    question: &str,
    sources: &mut Vec<String>,
) -> (String, String) {
    let query: String = question.chars().take(PREFETCH_CHARS).collect();
    let output = search_output_rrf(base, question, config.search_limit, sources);
    let prompt = format!(
        "{}{}",
        opening_prefix(format, config, question),
        prefetch_turn_for(format, &query, &output, config.thinking)
    );
    (prompt, query)
}

pub fn prefetch_prompt(
    base: &KnowledgeBase,
    config: &AgentConfig,
    question: &str,
    sources: &mut Vec<String>,
) -> (String, String) {
    prefetch_prompt_for(ChatFormat::ChatMl, base, config, question, sources)
}

/// 参考资料条件下模型开口前看到的完整提示：用题目检索一次，把查到的段落写在问题前面。
/// 是否另外提供工具仍由 `tools` 决定。返回提示和所用的检索词。
pub fn reference_prompt_for(
    format: ChatFormat,
    base: &KnowledgeBase,
    config: &AgentConfig,
    question: &str,
    sources: &mut Vec<String>,
) -> (String, String) {
    let source = config.reference_query.as_deref().unwrap_or(question);
    let query: String = source.chars().take(PREFETCH_CHARS).collect();
    let output = search_output_rrf(base, source, config.search_limit, sources);
    let user_body = format!("{REFERENCE_INTRO}\n\n{output}\n\n题目：\n{question}");
    let prompt = format!(
        "{}{}",
        opening_prefix(format, config, &user_body),
        assistant_open_for(format, config.thinking)
    );
    (prompt, query)
}

pub fn reference_prompt(
    base: &KnowledgeBase,
    config: &AgentConfig,
    question: &str,
    sources: &mut Vec<String>,
) -> (String, String) {
    reference_prompt_for(ChatFormat::ChatMl, base, config, question, sources)
}

/// 只在几个选项字母之间归一化时，概率最高的选项的概率。
pub fn top_choice_probability(logits: &[f32]) -> f32 {
    choice_probabilities(logits).into_iter().fold(0.0, f32::max)
}

/// 只在几个选项字母之间归一化的概率。
pub fn choice_probabilities(logits: &[f32]) -> Vec<f32> {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = logits.iter().map(|logit| (logit - peak).exp()).collect();
    let total: f32 = weights.iter().sum();
    weights.into_iter().map(|weight| weight / total).collect()
}

/// 在会话末尾（刚结束的回答之后）追问最终选项，返回 A–D 四个字母的 logits。
fn probe_choice_logits(
    format: ChatFormat,
    tokenizer: &Tokenizer,
    session: &mut DecoderSession,
) -> Result<Vec<f32>, String> {
    let probe = format!(
        "{}{}{}",
        format.turn_end(),
        format_user_turn(format, CONFIDENCE_QUESTION),
        assistant_open_for(format, false)
    );
    let tokens = tokenizer
        .encode(probe, false)
        .map_err(|error| error.to_string())?;
    session.prefill(tokens.get_ids())?;
    let logits = session.last_logits()?;
    CHOICES
        .iter()
        .map(|letter| {
            tokenizer
                .token_to_id(letter)
                .map(|id| logits[id as usize])
                .ok_or_else(|| format!("分词器里没有选项字母 {letter}"))
        })
        .collect()
}

/// 对一段已有的作答记录（`Answer::transcript`，须以作答回复结束，即不含归纳笔记的一轮）
/// 追问最终选项，返回 A–D 的概率。追问与 `consult_below` 相同，用于离线比较作答方式。
pub fn probe_transcript(
    model: Arc<Model>,
    tokenizer: &Tokenizer,
    kv: Option<KvPrecision>,
    transcript: &str,
) -> Result<Vec<f32>, String> {
    let decoder = Decoder::new(model);
    probe_transcript_on(&decoder, &Device::Cpu, tokenizer, kv, transcript)
}

/// 同 [`probe_transcript`]，支持在 CPU 或 GPU 的统一 [`Decoder`] 上运行。
pub fn probe_transcript_on(
    decoder: &Decoder,
    device: &Device,
    tokenizer: &Tokenizer,
    kv: Option<KvPrecision>,
    transcript: &str,
) -> Result<Vec<f32>, String> {
    let format = ChatFormat::detect(tokenizer);
    let context = transcript
        .strip_suffix(format.turn_end())
        .or_else(|| transcript.strip_suffix("<|im_end|>\n"))
        .unwrap_or(transcript);
    let tokens = tokenizer
        .encode(context, false)
        .map_err(|error| error.to_string())?;
    let needed = tokens.get_ids().len().saturating_add(64);
    let mut session = decoder.session(device, needed)?;
    if let (Some(cpu), Some(precision)) = (session.as_cpu_mut(), kv) {
        cpu.set_kv_precision(precision);
    }
    session.prefill(tokens.get_ids())?;
    Ok(choice_probabilities(&probe_choice_logits(
        format,
        tokenizer,
        &mut session,
    )?))
}

fn truncate(text: &str, limit: usize) -> String {
    let mut output: String = text.chars().take(limit).collect();
    if text.chars().count() > limit {
        output.push('…');
    }
    output
}

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" | "#39" => Some('\''),
        "nbsp" => Some(' '),
        _ => {
            let number = entity.strip_prefix('#')?;
            let value = match number.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => number.parse().ok()?,
            };
            char::from_u32(value)
        }
    }
}

pub fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut cleaned = String::with_capacity(html.len());
    let mut position = 0;
    while position < html.len() {
        let skip = ["<script", "<style", "<noscript", "<svg"]
            .iter()
            .filter_map(|tag| lower[position..].find(tag).map(|offset| (offset, *tag)))
            .min();
        let Some((offset, tag)) = skip else {
            cleaned.push_str(&html[position..]);
            break;
        };
        cleaned.push_str(&html[position..position + offset]);
        let closing = format!("</{}", &tag[1..]);
        position = match lower[position + offset..].find(&closing) {
            Some(end) => {
                let after = position + offset + end;
                lower[after..]
                    .find('>')
                    .map(|close| after + close + 1)
                    .unwrap_or(html.len())
            }
            None => html.len(),
        };
    }
    let mut text = String::with_capacity(cleaned.len());
    let mut chars = cleaned.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' => {
                let mut tag = String::new();
                for next in chars.by_ref() {
                    if next == '>' {
                        break;
                    }
                    tag.push(next);
                }
                let name = tag
                    .trim_start_matches('/')
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(
                    name.as_str(),
                    "br" | "p"
                        | "div"
                        | "li"
                        | "tr"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "pre"
                        | "section"
                        | "article"
                ) {
                    text.push('\n');
                } else if matches!(name.as_str(), "td" | "th") {
                    text.push(' ');
                }
            }
            '&' => {
                let mut entity = String::new();
                while let Some(&next) = chars.peek() {
                    if next == ';' || entity.len() > 8 || next.is_whitespace() {
                        break;
                    }
                    entity.push(next);
                    chars.next();
                }
                if chars.peek() == Some(&';') {
                    chars.next();
                    match decode_entity(&entity) {
                        Some(decoded) => text.push(decoded),
                        None => {
                            text.push('&');
                            text.push_str(&entity);
                            text.push(';');
                        }
                    }
                } else {
                    text.push('&');
                    text.push_str(&entity);
                }
            }
            _ => text.push(ch),
        }
    }
    text.lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            !(v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_unspecified()
                || a == 0
                || a >= 240
                || (a == 100 && (64..=127).contains(&b)))
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            let is_v4_compat = segs[..6] == [0; 6] && (segs[6] != 0 || segs[7] > 1);
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_v4_compat
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| !is_public_ip(IpAddr::V4(v4))))
        }
    }
}

/// 校验网址指向公网 HTTP(S) 主机，拦截回环、内网、链路本地与云元数据地址（防 SSRF）。
fn check_public_url(url: &str) -> Result<(), String> {
    let (default_port, rest) = if let Some(rest) = url.strip_prefix("https://") {
        (443u16, rest)
    } else if let Some(rest) = url.strip_prefix("http://") {
        (80u16, rest)
    } else {
        return Err("只支持 http:// 或 https:// 网址".to_string());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    if host_port.is_empty() || host_port.starts_with('-') {
        return Err("网址缺少有效的主机名".to_string());
    }
    let (host, port) = if let Some(rest) = host_port.strip_prefix('[') {
        let (h, after) = rest.split_once(']').ok_or("无效的 IPv6 地址")?;
        let p = after
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(default_port);
        (h, p)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        let port = p.parse::<u16>().map_err(|_| "网址端口无效")?;
        (h, port)
    } else {
        (host_port, default_port)
    };
    let lower = host.to_ascii_lowercase();
    if lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower.ends_with(".internal")
    {
        return Err("只允许访问公网网址（拒绝本机或内网地址）".to_string());
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err("只允许访问公网网址（拒绝本机或内网地址）".to_string());
        }
        return Ok(());
    }
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|error| format!("无法解析主机名（拒绝访问以防绕过公网校验）：{error}"))?;
    for addr in addrs {
        if !is_public_ip(addr.ip()) {
            return Err("只允许访问公网网址（主机解析到非公网地址）".to_string());
        }
    }
    Ok(())
}

pub fn fetch_page(url: &str) -> Result<String, String> {
    const SENTINEL: &str = "\n__NNCOSS_CURL_META__:";
    let mut current = url.to_string();
    for _hop in 0..=5 {
        check_public_url(&current)?;
        let output = Command::new("curl")
            .args([
                "-sS",
                "--globoff",
                "--proto",
                "=http,https",
                "--max-redirs",
                "0",
                "--max-time",
                "30",
                "--max-filesize",
                "8000000",
                "-A",
                "Mozilla/5.0 (nncoss-knowledge)",
                "-w",
                "\n__NNCOSS_CURL_META__:%{http_code}\t%{redirect_url}",
                "--",
                &current,
            ])
            .output()
            .map_err(|error| format!("无法启动 curl：{error}"))?;
        if !output.status.success() {
            return Err(format!(
                "打开网页失败：{}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let raw = String::from_utf8_lossy(&output.stdout);
        let (body, meta) = raw
            .rsplit_once(SENTINEL)
            .ok_or_else(|| "无法解析网页响应状态".to_string())?;
        let (code_str, redirect) = meta.split_once('\t').unwrap_or((meta, ""));
        let status: u16 = code_str.trim().parse().unwrap_or(0);
        if (300..400).contains(&status) {
            let next = redirect.trim();
            if next.is_empty() {
                return Err(format!("HTTP {status} 重定向缺少 Location 头"));
            }
            check_public_url(next)?;
            current = next.to_string();
            continue;
        }
        if !(200..300).contains(&status) {
            return Err(format!("打开网页失败：HTTP {status}"));
        }
        return Ok(html_to_text(body));
    }
    Err("重定向次数过多（超过 5 次）".to_string())
}

pub struct Agent<'a> {
    decoder: Arc<Decoder>,
    device: Device,
    tokenizer: &'a Tokenizer,
    format: ChatFormat,
    eos: Vec<u32>,
    base: &'a mut KnowledgeBase,
    config: AgentConfig,
}

impl<'a> Agent<'a> {
    pub fn new(
        model: Arc<Model>,
        tokenizer: &'a Tokenizer,
        base: &'a mut KnowledgeBase,
        config: AgentConfig,
    ) -> Self {
        Self::on_device(
            Arc::new(Decoder::new(model)),
            Device::Cpu,
            tokenizer,
            base,
            config,
        )
    }

    /// 在指定设备（CPU 或 GPU）的统一 [`Decoder`] 上创建知识代理。
    pub fn on_device(
        decoder: Arc<Decoder>,
        device: Device,
        tokenizer: &'a Tokenizer,
        base: &'a mut KnowledgeBase,
        config: AgentConfig,
    ) -> Self {
        let format = ChatFormat::detect(tokenizer);
        let mut eos = format.eos_ids(tokenizer);
        if eos.is_empty() {
            eos.extend(EOS_TOKENS);
        }
        Self {
            decoder,
            device,
            tokenizer,
            format,
            eos,
            base,
            config,
        }
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| error.to_string())
    }

    fn turn(
        &self,
        session: &mut DecoderSession,
        prompt: &str,
        limit: usize,
        seed: u64,
        answer: &mut Answer,
    ) -> Result<String, String> {
        let tokens = self.encode(prompt)?;
        let generated = session.generate_with(
            self.config.sampling,
            seed,
            &tokens,
            limit,
            &self.eos,
            |_| true,
        )?;
        answer.generated += generated.len();
        self.tokenizer
            .decode(&generated, false)
            .map_err(|error| error.to_string())
    }

    fn record_note(
        &mut self,
        text: &str,
        sources: &[String],
        question: &str,
        answer: &mut Answer,
    ) -> String {
        if sources.is_empty() {
            answer.rejected += 1;
            return "还没有查到任何资料，笔记必须以查到的资料为依据，没有记录".to_string();
        }
        let support = self.base.support(text, sources);
        if support < MIN_SUPPORT {
            answer.rejected += 1;
            return format!(
                "笔记中只有 {:.0}% 的内容能在查到的资料中找到依据，没有记录",
                support * 100.0
            );
        }
        match self
            .base
            .add_note(text, sources.to_vec(), Some(question.to_string()))
        {
            Ok(Some(id)) => {
                answer.notes.push(id);
                format!("已记下笔记 note-{id}")
            }
            Ok(None) => "笔记为空或已经存在，没有重复记录".to_string(),
            Err(error) => format!("记笔记失败：{error}"),
        }
    }

    fn run_tool(
        &mut self,
        call: &ToolCall,
        question: &str,
        sources: &mut Vec<String>,
        answer: &mut Answer,
    ) -> String {
        let argument = |key: &str| {
            call.arguments
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string()
        };
        match call.name.as_str() {
            "search_knowledge" => {
                let query = argument("query");
                if query.is_empty() {
                    return "缺少 query 参数".to_string();
                }
                answer.searches.push(query.clone());
                search_output(self.base, &query, self.config.search_limit, sources)
            }
            "write_note" => {
                let content = argument("content");
                self.record_note(&content, sources, question, answer)
            }
            "browse" if self.config.browse => {
                let url = argument("url");
                answer.pages.push(url.clone());
                match fetch_page(&url) {
                    Ok(text) if text.is_empty() => "网页没有可读的文字".to_string(),
                    Ok(text) => truncate(&text, PAGE_CHARS),
                    Err(error) => error,
                }
            }
            other => format!("没有名为 {other} 的工具"),
        }
    }

    /// 回答一道题。设定了 `consult_below` 时，先由模型自己作答，把握不足才查资料重答：
    /// 两次作答的记录都保留在 transcript 中，reply 取最终采用的那次。
    pub fn ask(&mut self, question: &str) -> Result<Answer, String> {
        let Some(threshold) = self.config.consult_below else {
            return self.attempt(question).map(|(answer, _)| answer);
        };
        let alone = AgentConfig {
            tools: false,
            learn: false,
            reference: false,
            ..self.config.clone()
        };
        let configured = std::mem::replace(&mut self.config, alone);
        let first = self.attempt(question).and_then(|(answer, mut session)| {
            let confidence = self.choice_confidence(&mut session)?;
            Ok((answer, confidence))
        });
        self.config = configured;
        let (mut first, confidence) = first?;
        first.confidence = Some(confidence);
        if confidence >= threshold {
            return Ok(first);
        }
        let (mut second, _) = self.attempt(question)?;
        second.transcript = first.transcript + &second.transcript;
        second.generated += first.generated;
        second.confidence = Some(confidence);
        second.consulted = true;
        Ok(second)
    }

    /// 在会话末尾（刚结束的回答之后）追问最终选项，返回 A–D 中最高的概率。
    fn choice_confidence(&self, session: &mut DecoderSession) -> Result<f32, String> {
        Ok(top_choice_probability(&probe_choice_logits(
            self.format,
            self.tokenizer,
            session,
        )?))
    }

    /// 按当前设置完整作答一次，返回结果和作答后的会话（会话停在最后一次回答末尾）。
    fn attempt(&mut self, question: &str) -> Result<(Answer, DecoderSession), String> {
        let mut session = self.decoder.session(&self.device, 0)?;
        if let Some(cpu) = session.as_cpu_mut() {
            if let Some(precision) = self.config.kv {
                cpu.set_kv_precision(precision);
            }
            cpu.set_input_sparsity(self.config.sparsity)
                .map_err(|error| error.to_string())?;
        }
        let mut answer = Answer::default();
        let mut sources = Vec::new();
        let mut seen_calls: Vec<(String, Value)> = Vec::new();
        let format = self.format;
        let turn_end = format.turn_end();
        let mut prompt = if self.config.reference {
            let (prompt, query) =
                reference_prompt_for(format, self.base, &self.config, question, &mut sources);
            answer.searches.push(query);
            prompt
        } else if self.config.prefetch && self.config.tools {
            let (prompt, query) =
                prefetch_prompt_for(format, self.base, &self.config, question, &mut sources);
            answer.searches.push(query);
            prompt
        } else {
            opening_prompt_for(format, &self.config, question)
        };
        answer.transcript.push_str(&prompt);
        prompt.push_str(&self.config.reply_prefix);
        let mut prefix = self.config.reply_prefix.clone();
        let (mut rounds, mut last_turn) = (0, false);
        let mut step_index = 0u64;
        loop {
            let seed = self.config.seed.wrapping_add(step_index);
            step_index += 1;
            let generated = self.turn(
                &mut session,
                &prompt,
                self.config.turn_tokens,
                seed,
                &mut answer,
            )?;
            let mut text = std::mem::take(&mut prefix) + &generated;
            if self.config.thinking
                && self.config.think_answer_tokens > 0
                && thinking_unfinished(&text)
            {
                let tail_seed = self.config.seed.wrapping_add(step_index);
                step_index += 1;
                let tail = self.turn(
                    &mut session,
                    THINK_CLOSE,
                    self.config.think_answer_tokens,
                    tail_seed,
                    &mut answer,
                )?;
                text.push_str(THINK_CLOSE);
                text.push_str(&tail);
            }
            answer.transcript.push_str(&text);
            answer.transcript.push_str(turn_end);
            let calls = if self.config.tools {
                parse_tool_calls(visible(&text))
            } else {
                Vec::new()
            };
            if calls.is_empty() || last_turn {
                answer.reply = visible(&text).to_string();
                break;
            }
            let outputs: Vec<String> = if rounds >= self.config.tool_rounds {
                last_turn = true;
                vec![ROUNDS_USED_UP.to_string(); calls.len()]
            } else {
                rounds += 1;
                calls
                    .iter()
                    .map(|call| match call {
                        Ok(call) => {
                            let key = (call.name.clone(), call.arguments.clone());
                            if seen_calls.contains(&key) {
                                "此前已执行过完全相同的工具调用，请结合上面的结果直接作答或换用不同的关键词。".to_string()
                            } else {
                                seen_calls.push(key);
                                self.run_tool(call, question, &mut sources, &mut answer)
                            }
                        }
                        Err(error) => error.clone(),
                    })
                    .collect()
            };
            let responses: Vec<String> = outputs
                .into_iter()
                .map(|output| format!("<tool_response>\n{output}\n</tool_response>"))
                .collect();
            let body = format!(
                "{}{}",
                format_user_turn(format, &responses.join("\n")),
                assistant_open_for(format, self.config.thinking)
            );
            answer.transcript.push_str(&body);
            prompt = format!("{turn_end}{body}");
        }
        if self.config.learn && !sources.is_empty() {
            let body = format!(
                "{}{}",
                format_user_turn(format, LEARN_PROMPT),
                assistant_open_for(format, false)
            );
            let learn_seed = self.config.seed.wrapping_add(step_index);
            let text = self.turn(
                &mut session,
                &format!("{turn_end}{body}"),
                320,
                learn_seed,
                &mut answer,
            )?;
            answer.transcript.push_str(&body);
            answer.transcript.push_str(&text);
            let note = visible(&text).to_string();
            for learned in extract_learn_notes(&note) {
                self.record_note(&learned, &sources, question, &mut answer);
            }
        }
        Ok((answer, session))
    }
}

fn extract_learn_notes(visible_text: &str) -> Vec<String> {
    let calls = parse_tool_calls(visible_text);
    if calls.is_empty() {
        let trimmed = visible_text.trim();
        return if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![trimmed.to_string()]
        };
    }
    let mut notes = Vec::new();
    for call in calls.into_iter().flatten() {
        if call.name != "write_note" {
            continue;
        }
        let body = call
            .arguments
            .get("content")
            .or_else(|| call.arguments.get("note"))
            .or_else(|| call.arguments.get("text"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(s) = body {
            notes.push(s.to_string());
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_learn_notes_handles_plain_text_and_write_note_tool_call() {
        assert_eq!(
            extract_learn_notes("  牛顿第二定律：F=ma  "),
            vec!["牛顿第二定律：F=ma".to_string()]
        );
        let tc = r#"<tool_call>{"name": "write_note", "arguments": {"content": "光合作用将光能转化为化学能"}}</tool_call>"#;
        assert_eq!(
            extract_learn_notes(tc),
            vec!["光合作用将光能转化为化学能".to_string()]
        );
        let other =
            r#"<tool_call>{"name": "search_knowledge", "arguments": {"query": "x"}}</tool_call>"#;
        assert!(extract_learn_notes(other).is_empty());
    }

    #[test]
    fn tool_calls_are_parsed_outside_thinking_only() {
        let text = "<think>\n先查一下 <tool_call>{\"name\":\"x\"}</tool_call>\n</think>\n\n<tool_call>\n{\"name\": \"search_knowledge\", \"arguments\": {\"query\": \"光合作用\"}}\n</tool_call>";
        let calls = parse_tool_calls(visible(text));
        assert_eq!(calls.len(), 1);
        let call = calls[0].as_ref().unwrap();
        assert_eq!(call.name, "search_knowledge");
        assert_eq!(call.arguments["query"], "光合作用");
        assert!(parse_tool_calls("<tool_call>{bad json}</tool_call>")[0].is_err());
        let latex = r#"<tool_call>{"name": "search_knowledge", "arguments": {"query": "$(\quad)$ \frac{1}{2}\n一 \underline{x}"}}</tool_call>"#;
        let call = parse_tool_calls(latex).remove(0).unwrap();
        assert_eq!(
            call.arguments["query"],
            "$(\\quad)$ \u{c}rac{1}{2}\n一 \\underline{x}"
        );
        assert!(parse_tool_calls("<tool_call>{\"arguments\": {}}</tool_call>")[0].is_err());
        assert!(parse_tool_calls("没有工具调用").is_empty());
    }

    #[test]
    fn top_choice_probability_normalizes_among_the_choices_only() {
        assert!((top_choice_probability(&[0.0; 4]) - 0.25).abs() < 1e-6);
        assert!(
            (top_choice_probability(&[2.0_f32.ln(), 0.0, 0.0, f32::NEG_INFINITY]) - 0.5).abs()
                < 1e-6
        );
        assert!(top_choice_probability(&[60.0, 0.0, -5.0, 1.0]) > 0.999);
        assert!((top_choice_probability(&[1000.0, 1000.0, -1000.0, -1000.0]) - 0.5).abs() < 1e-6);
        let probabilities = choice_probabilities(&[2.0_f32.ln(), 0.0, 0.0, f32::NEG_INFINITY]);
        let expected = [0.5, 0.25, 0.25, 0.0];
        assert!(
            probabilities
                .iter()
                .zip(expected)
                .all(|(p, e)| (p - e).abs() < 1e-6)
        );
    }

    #[test]
    fn visible_hides_unfinished_thinking() {
        assert!(thinking_unfinished("<think>\n还在想"));
        assert!(!thinking_unfinished("<think>\nx\n</think>\n\n答案是 3"));
        let closed = format!("<think>\n还在想{THINK_CLOSE}答案是 3");
        assert!(!thinking_unfinished(&closed));
        assert_eq!(visible(&closed), "答案是 3");
        assert_eq!(visible("<think>\n还在想"), "");
        assert_eq!(visible("<think>\nx\n</think>\n\n答案是 3"), "答案是 3");
        assert_eq!(visible("直接回答"), "直接回答");
    }

    #[test]
    fn prompts_follow_the_qwen_tool_template() {
        let mut config = AgentConfig::default();
        let prompt = system_prompt(&config);
        assert!(prompt.starts_with("<|im_start|>system\n你的知识保存在外部知识库里"));
        assert!(prompt.contains("\"name\": \"search_knowledge\""));
        assert!(prompt.contains("\"name\": \"write_note\""));
        assert!(!prompt.contains("browse"));
        assert!(prompt.ends_with("</tool_call><|im_end|>\n"));
        config.browse = true;
        assert!(system_prompt(&config).contains("\"name\": \"browse\""));
        config.tools = false;
        assert!(system_prompt(&config).is_empty());
        assert_eq!(
            assistant_open(false),
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(assistant_open(true), "<|im_start|>assistant\n");
    }

    #[test]
    fn prefetched_search_looks_like_a_model_tool_call() {
        let turn = prefetch_turn("钠离子", "[课本] 钠原子失去电子形成钠离子", false);
        assert!(turn.starts_with("<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n"));
        let calls = parse_tool_calls(&turn);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].as_ref().unwrap().arguments["query"], "钠离子");
        assert!(
            turn.contains("<tool_response>\n[课本] 钠原子失去电子形成钠离子\n</tool_response>")
        );
        assert!(turn.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(
            prefetch_turn("x", "y", true)
                .ends_with("</tool_response><|im_end|>\n<|im_start|>assistant\n")
        );
    }

    #[test]
    fn reference_puts_passages_before_the_question_without_tools() {
        let directory =
            std::env::temp_dir().join(format!("nncoss-reference-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        let mut base = KnowledgeBase::open(&directory).unwrap();
        let passages = directory.with_extension("jsonl");
        std::fs::write(
            &passages,
            "{\"id\": \"p1\", \"source\": \"化学\", \"text\": \"钠原子失去一个电子形成钠离子\"}\n",
        )
        .unwrap();
        base.import(&passages).unwrap();
        let config = AgentConfig {
            tools: false,
            reference: true,
            ..AgentConfig::default()
        };
        let mut sources = Vec::new();
        let (prompt, query) = reference_prompt(&base, &config, "钠离子带几个电荷？", &mut sources);
        assert_eq!(query, "钠离子带几个电荷？");
        assert_eq!(sources, ["p1"]);
        assert!(prompt.starts_with("<|im_start|>user\n"));
        let passage = prompt.find("[化学] 钠原子失去一个电子形成钠离子").unwrap();
        assert!(passage < prompt.find("题目：\n钠离子带几个电荷？<|im_end|>").unwrap());
        assert!(!prompt.contains("<tool_call>") && !prompt.contains("<tool_response>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let other = AgentConfig {
            reference_query: Some("光合作用的产物".to_string()),
            ..config
        };
        let (prompt, query) =
            reference_prompt(&base, &other, "钠离子带几个电荷？", &mut Vec::new());
        assert_eq!(query, "光合作用的产物");
        assert!(prompt.contains("知识库中没有找到相关内容"));
        assert!(prompt.contains("题目：\n钠离子带几个电荷？<|im_end|>"));
        std::fs::remove_dir_all(&directory).unwrap();
        std::fs::remove_file(&passages).unwrap();
    }

    #[test]
    fn html_is_reduced_to_readable_text() {
        let html = "<html><head><style>p{color:red}</style><script>var a = '<p>';</script></head><body><h1>A + B &amp; C</h1><p>Input: two integers&nbsp;a, b.</p><p>Output a+b &lt; 10&#94;9 &#x4e2d;</p><div>x<br>y</div></body></html>";
        assert_eq!(
            html_to_text(html),
            "A + B & C\nInput: two integers a, b.\nOutput a+b < 10^9 中\nx\ny"
        );
        assert!(fetch_page("file:///etc/passwd").is_err());
        assert!(fetch_page("http://127.0.0.1:8080/secret").is_err());
        assert!(fetch_page("http://localhost/admin").is_err());
        assert!(fetch_page("http://169.254.169.254/latest/meta-data/").is_err());
        assert!(fetch_page("http://192.168.1.1/").is_err());
        assert!(fetch_page("http://[::1]/").is_err());
    }

    #[test]
    fn snippet_centers_around_query_match_on_long_passages() {
        let prefix = "这是一段无关的引言，重复用来撑开长度。".repeat(30);
        let body = "牛顿第二定律指出物体加速度与合外力成正比，与质量成反比。";
        let suffix = "后面的拓展阅读内容与当前检索词无关。".repeat(15);
        let long = format!("{prefix}{body}{suffix}");
        let window = snippet(&long, "牛顿第二定律 加速度", 120);
        assert!(window.contains("牛顿第二定律"), "{window}");
        assert!(window.starts_with('…') && window.ends_with('…'), "{window}");
    }

    #[test]
    fn extract_queries_splits_stem_and_options() {
        let q =
            "下列关于光合作用的说法正确的是：\nA. 光反应产生ATP\nB. 暗反应在叶绿体类囊体膜上进行";
        let queries = extract_queries(q);
        assert!(queries.len() >= 3, "{queries:?}");
        assert!(queries.iter().any(|s| s.contains("光反应")));
        assert!(queries.iter().any(|s| s.contains("暗反应")));
    }
}
