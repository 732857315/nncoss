//! 训练数据：纯文本（每个 token 都学，切成定长的片段）与对话（JSONL，按分词器自动匹配
//! Qwen／ChatML、Llama 3、Mistral 或纯文本模板，只学助手的回答与回合结束符）。

use std::path::Path;

use nncoss_nn::ChatFormat;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::params::Random;

/// 不思考时 assistant 回合的开头（与 nncoss-chat 相同）。
pub const NO_THINKING: &str = nncoss_nn::QWEN_NO_THINKING;

/// 一条训练样本：token 与每个 token 作为预测目标时的权重（0 为不学）。
#[derive(Clone, Debug, PartialEq)]
pub struct Example {
    pub tokens: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Example {
    /// 计入损失的 token 数。
    pub fn trained(&self) -> usize {
        self.weights
            .iter()
            .skip(1)
            .filter(|weight| **weight != 0.0)
            .count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 纯文本。
    Text,
    /// 每行一个 JSON：`{"messages": [...]}`、`{"prompt": …, "response": …}` 或 `{"text": …}`。
    Chat,
}

impl Format {
    /// 按扩展名判断：.jsonl／.json 为对话，其余为纯文本。
    pub fn of(path: &Path) -> Self {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("jsonl" | "json") => Format::Chat,
            _ => Format::Text,
        }
    }
}

/// 读入并切分数据：每条样本最多 `length + 1` 个 token（`length` 个预测位置）。
pub fn load(
    path: &Path,
    tokenizer: &Tokenizer,
    length: usize,
    format: Format,
) -> Result<Vec<Example>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("无法读取 {}：{error}", path.display()))?;
    let examples = match format {
        Format::Text => text_examples(&text, tokenizer, length)?,
        Format::Chat => chat_examples(&text, tokenizer, length)?,
    };
    if examples.is_empty() {
        return Err(format!("{} 中没有可以训练的内容", path.display()));
    }
    Ok(examples)
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    tokenizer
        .encode(text, false)
        .map(|encoding| encoding.get_ids().to_vec())
        .map_err(|error| format!("分词失败：{error}"))
}

/// 纯文本：按行分批分词后接起来，切成 `length + 1` 个 token 的片段（相邻片段错开 `length` 个，
/// 每个 token 都被预测一次）。
pub fn text_examples(
    text: &str,
    tokenizer: &Tokenizer,
    length: usize,
) -> Result<Vec<Example>, String> {
    let mut tokens = Vec::new();
    let mut piece = String::new();
    for line in text.split_inclusive('\n') {
        piece.push_str(line);
        if piece.len() >= 1 << 16 {
            tokens.extend(encode(tokenizer, &piece)?);
            piece.clear();
        }
    }
    if !piece.is_empty() {
        tokens.extend(encode(tokenizer, &piece)?);
    }
    Ok(windows(&tokens, length))
}

fn windows(tokens: &[u32], length: usize) -> Vec<Example> {
    let mut examples = Vec::new();
    let mut start = 0;
    while start + 1 < tokens.len() {
        let end = (start + length + 1).min(tokens.len());
        examples.push(Example {
            tokens: tokens[start..end].to_vec(),
            weights: vec![1.0; end - start],
        });
        start += length;
    }
    examples
}

/// 按 `ratio`（如 0.1）可复现地把样本切分为 `(训练集, 验证集)`。
pub fn split(
    examples: Vec<Example>,
    ratio: f64,
    seed: u64,
) -> Result<(Vec<Example>, Vec<Example>), String> {
    if !(ratio > 0.0 && ratio < 1.0) {
        return Err("--val-split 必须在 (0, 1) 内".into());
    }
    if examples.len() < 2 {
        return Err("样本少于 2 条，无法切分验证集".into());
    }
    let val_count = ((examples.len() as f64 * ratio).round() as usize).clamp(1, examples.len() - 1);
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut random = Random::new(seed ^ 0x5a17);
    random.shuffle(&mut order);
    let mut is_val = vec![false; examples.len()];
    for &index in &order[..val_count] {
        is_val[index] = true;
    }
    let mut train = Vec::with_capacity(examples.len() - val_count);
    let mut val = Vec::with_capacity(val_count);
    for (index, example) in examples.into_iter().enumerate() {
        if is_val[index] {
            val.push(example);
        } else {
            train.push(example);
        }
    }
    Ok((train, val))
}

/// 对话：每行一个 JSON 对象。
///
/// - `{"messages": [{"role": "system"|"user"|"assistant", "content": "…"}, …]}`：多轮，学每个
///   助手的回答；
/// - `{"prompt"|"instruction"|"question": "…", "response"|"output"|"answer"|"completion": "…",
///   "system": "…"（可选）}`：一问一答；
/// - `{"text": "…"}`：一段纯文本，全部都学。
///
/// 模板按分词器的特殊 token 自动匹配（Qwen／ChatML、Llama 3、Mistral 或纯文本）。
/// ChatML 含 `</think>` 时，不以 `<think>` 开头的助手回答前自动补空思考块（不思考模式）。
pub fn chat_examples(
    text: &str,
    tokenizer: &Tokenizer,
    length: usize,
) -> Result<Vec<Example>, String> {
    let template = ChatFormat::detect(tokenizer);
    let no_thinking = template == ChatFormat::ChatMl && tokenizer.token_to_id("</think>").is_some();
    let conv_prefix = template.conversation_prefix();
    let mut examples = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let at = |message: String| format!("第 {} 行：{message}", index + 1);
        let value: Value =
            serde_json::from_str(line).map_err(|error| at(format!("不是有效的 JSON：{error}")))?;
        if let Some(text) = value.get("text").and_then(Value::as_str) {
            let tokens = encode(tokenizer, text)?;
            examples.extend(windows(&tokens, length));
            continue;
        }
        let messages = messages(&value).map_err(at)?;
        let mut tokens = Vec::new();
        let mut weights = Vec::new();
        let mut push = |text: &str, trained: bool| -> Result<(), String> {
            if text.is_empty() {
                return Ok(());
            }
            let ids = encode(tokenizer, text)?;
            weights.extend(std::iter::repeat_n(
                if trained { 1.0 } else { 0.0 },
                ids.len(),
            ));
            tokens.extend(ids);
            Ok(())
        };
        push(conv_prefix, false)?;
        for (role, content) in &messages {
            match role.as_str() {
                "assistant" => {
                    let (prefix, target, suffix) = template.assistant_turn(content, no_thinking);
                    push(&prefix, false)?;
                    push(&target, true)?;
                    push(suffix, false)?;
                }
                role => push(&template.non_assistant_turn(role, content), false)?,
            }
        }
        tokens.truncate(length + 1);
        weights.truncate(length + 1);
        let example = Example { tokens, weights };
        if example.trained() > 0 {
            examples.push(example);
        }
    }
    Ok(examples)
}

/// 一行对话数据中的各条消息 (角色, 内容)。
fn messages(value: &Value) -> Result<Vec<(String, String)>, String> {
    let text = |value: &Value| value.as_str().map(str::to_string);
    if let Some(list) = value.get("messages").or_else(|| value.get("conversations")) {
        let list = list.as_array().ok_or("messages 应当是数组")?;
        let mut messages = Vec::new();
        for message in list {
            let role = message
                .get("role")
                .or_else(|| message.get("from"))
                .and_then(text)
                .ok_or("消息缺少 role")?;
            let role = match role.as_str() {
                "human" => "user".to_string(),
                "gpt" | "model" => "assistant".to_string(),
                _ => role,
            };
            if !matches!(role.as_str(), "system" | "user" | "assistant") {
                return Err(format!("不支持的角色“{role}”"));
            }
            let content = message
                .get("content")
                .or_else(|| message.get("value"))
                .and_then(text)
                .ok_or("消息缺少 content")?;
            messages.push((role, content));
        }
        if !messages.iter().any(|(role, _)| role == "assistant") {
            return Err("没有助手的回答".into());
        }
        return Ok(messages);
    }
    let field = |names: &[&str]| {
        names
            .iter()
            .find_map(|name| value.get(*name).and_then(text))
            .filter(|text| !text.trim().is_empty())
    };
    // Alpaca 格式：instruction 加上可选的 input。
    let prompt = match (field(&["instruction"]), field(&["input"])) {
        (Some(instruction), Some(input)) => Some(format!("{instruction}\n\n{input}")),
        _ => field(&["prompt", "instruction", "question", "input"]),
    };
    let response = field(&["response", "output", "answer", "completion"]);
    match (prompt, response) {
        (Some(prompt), Some(response)) => {
            let mut messages = Vec::new();
            if let Some(system) = field(&["system"]) {
                messages.push(("system".to_string(), system));
            }
            messages.push(("user".to_string(), prompt));
            messages.push(("assistant".to_string(), response));
            Ok(messages)
        }
        _ => Err("需要 messages、prompt 与 response 或 text 字段".into()),
    }
}
