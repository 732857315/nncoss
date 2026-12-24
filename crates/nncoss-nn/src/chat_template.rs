//! 通用对话模板：按分词器自动识别常见模型（Qwen／ChatML、Llama 3、Mistral 或纯文本），
//! 供 `nncoss-nn::llm`、`nncoss-train`、`nncoss-knowledge` 与 `nncoss-chat` 共用，避免各 crate
//! 重复硬编码特殊 token。

#[cfg(feature = "tokenizer")]
use tokenizers::Tokenizer;

/// Qwen3 关闭思考模式时 assistant 回合的默认前缀。
pub const QWEN_NO_THINKING: &str = "<think>\n\n</think>\n\n";

/// 一条对话消息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// 已识别的对话模板种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// Qwen2 / Qwen3 / ChatML：`<|im_start|>role\ncontent<|im_end|>\n`
    ChatMl,
    /// Llama 3：`<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`
    Llama3,
    /// 通道式对话模板（`<|start|>role<|message|>content<|eot|>`，如 Muse Glimmer / Inkling2 等）。
    Harmony,
    /// Mistral：`[INST] ... [/INST]`
    Mistral,
    /// 未识别到专用模板时的纯文本格式。
    Raw,
}

impl ChatFormat {
    /// 根据分词器词表中的特殊 token 自动推断模板。
    #[cfg(feature = "tokenizer")]
    pub fn detect(tokenizer: &Tokenizer) -> Self {
        if tokenizer.token_to_id("<|im_end|>").is_some()
            && tokenizer.token_to_id("<|im_start|>").is_some()
        {
            Self::ChatMl
        } else if tokenizer.token_to_id("<|eot_id|>").is_some()
            && tokenizer.token_to_id("<|start_header_id|>").is_some()
        {
            Self::Llama3
        } else if tokenizer.token_to_id("<|start|>").is_some()
            && tokenizer.token_to_id("<|message|>").is_some()
            && tokenizer.token_to_id("<|eot|>").is_some()
        {
            Self::Harmony
        } else if tokenizer.token_to_id("[/INST]").is_some()
            && tokenizer.token_to_id("[INST]").is_some()
        {
            Self::Mistral
        } else {
            Self::Raw
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Llama3 => "llama3",
            Self::Harmony => "harmony",
            Self::Mistral => "mistral",
            Self::Raw => "raw",
        }
    }

    /// 收集该模型在分词器中实际存在的结束符 token 编号。
    #[cfg(feature = "tokenizer")]
    pub fn eos_ids(self, tokenizer: &Tokenizer) -> Vec<u32> {
        let candidates: &[&str] = match self {
            Self::ChatMl => &["<|im_end|>", "<|endoftext|>"],
            Self::Llama3 => &["<|eot_id|>", "<|end_of_text|>"],
            Self::Harmony => &["<|eot|>", "<|end_of_text|>"],
            Self::Mistral => &["</s>"],
            Self::Raw => &[
                "<|im_end|>",
                "<|endoftext|>",
                "<|eot_id|>",
                "<|end_of_text|>",
                "</s>",
            ],
        };
        let mut ids = Vec::new();
        for token in candidates {
            if let Some(id) = tokenizer.token_to_id(token)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }

    /// 按模板把消息列表拼成完整提示词。
    /// `add_generation_prompt` 为 true 时在末尾补上助手回复的开头；`thinking` 为 false 且
    /// 模板为 ChatML 且分词器含 `</think>`（由调用方通过 `no_thinking_prefix` 控制）时补空思考块。
    pub fn render(
        self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        no_thinking_prefix: bool,
    ) -> String {
        let mut out = String::new();
        match self {
            Self::ChatMl => {
                for message in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(&message.role);
                    out.push('\n');
                    out.push_str(&message.content);
                    out.push_str("<|im_end|>\n");
                }
                if add_generation_prompt {
                    out.push_str("<|im_start|>assistant\n");
                    if no_thinking_prefix {
                        out.push_str(QWEN_NO_THINKING);
                    }
                }
            }
            Self::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for message in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&message.role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&message.content);
                    out.push_str("<|eot_id|>");
                }
                if add_generation_prompt {
                    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            }
            Self::Harmony => {
                out.push_str("<|begin_of_text|>");
                for message in messages {
                    out.push_str("<|start|>");
                    if message.role == "assistant" {
                        out.push_str("assistant to=user");
                    } else {
                        out.push_str(&message.role);
                    }
                    out.push_str("<|message|>");
                    out.push_str(&message.content);
                    out.push_str("<|eot|>");
                }
                if add_generation_prompt {
                    if no_thinking_prefix {
                        out.push_str("<|start|>assistant to=user<|message|>");
                    } else {
                        out.push_str("<|start|>assistant");
                    }
                }
            }
            Self::Mistral => {
                let mut system = String::new();
                for message in messages {
                    match message.role.as_str() {
                        "system" => {
                            if !system.is_empty() {
                                system.push('\n');
                            }
                            system.push_str(&message.content);
                        }
                        "user" => {
                            out.push_str("[INST] ");
                            if !system.is_empty() {
                                out.push_str(&std::mem::take(&mut system));
                                out.push_str("\n\n");
                            }
                            out.push_str(&message.content);
                            out.push_str(" [/INST]");
                        }
                        _ => {
                            out.push_str(&message.content);
                            out.push_str("</s>");
                        }
                    }
                }
            }
            Self::Raw => {
                for message in messages {
                    out.push_str(&message.role);
                    out.push_str(": ");
                    out.push_str(&message.content);
                    out.push('\n');
                }
                if add_generation_prompt {
                    out.push_str("assistant: ");
                }
            }
        }
        out
    }

    /// 对话开头的公共前缀（Llama 3 为 `<|begin_of_text|>`，其余为空）。
    pub fn conversation_prefix(self) -> &'static str {
        match self {
            Self::Llama3 | Self::Harmony => "<|begin_of_text|>",
            Self::ChatMl | Self::Mistral | Self::Raw => "",
        }
    }

    /// 助手回合的开头引导标记。
    pub fn assistant_header(self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_start|>assistant\n",
            Self::Llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            Self::Harmony => "<|start|>assistant to=user<|message|>",
            Self::Mistral => "",
            Self::Raw => "assistant: ",
        }
    }

    /// 一条消息结尾的终止分隔符。
    pub fn turn_end(self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_end|>\n",
            Self::Llama3 => "<|eot_id|>",
            Self::Harmony => "<|eot|>",
            Self::Mistral => "</s>",
            Self::Raw => "\n",
        }
    }

    /// 单条助手消息在训练时的（前缀, 目标回复+结束符, 结尾分隔符）拆分，供 `nncoss-train` 通用地计算损失掩码：
    /// 只有中间的目标片段计入损失，前缀与结尾分隔符不计入。
    pub fn assistant_turn(
        self,
        content: &str,
        no_thinking_prefix: bool,
    ) -> (String, String, &'static str) {
        match self {
            Self::ChatMl => {
                let prefix = if no_thinking_prefix && !content.trim_start().starts_with("<think>") {
                    format!("<|im_start|>assistant\n{QWEN_NO_THINKING}")
                } else {
                    "<|im_start|>assistant\n".to_string()
                };
                (prefix, format!("{content}<|im_end|>"), "\n")
            }
            Self::Llama3 => (
                "<|start_header_id|>assistant<|end_header_id|>\n\n".to_string(),
                format!("{content}<|eot_id|>"),
                "",
            ),
            Self::Harmony => (
                "<|start|>assistant to=user<|message|>".to_string(),
                format!("{content}<|eot|>"),
                "",
            ),
            Self::Mistral => (String::new(), format!("{content}</s>"), ""),
            Self::Raw => ("assistant: ".to_string(), content.to_string(), "\n"),
        }
    }

    /// 非助手消息（system / user / tool）在训练时的整段文本。
    pub fn non_assistant_turn(self, role: &str, content: &str) -> String {
        match self {
            Self::ChatMl => format!("<|im_start|>{role}\n{content}<|im_end|>\n"),
            Self::Llama3 => {
                format!("<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            }
            Self::Harmony => format!("<|start|>{role}<|message|>{content}<|eot|>"),
            Self::Mistral => format!("[INST] {content} [/INST]"),
            Self::Raw => format!("{role}: {content}\n"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_chatml_and_llama3_consistently() {
        let messages = [
            ChatMessage::new("system", "你是助手"),
            ChatMessage::new("user", "你好"),
        ];
        let qwen = ChatFormat::ChatMl.render(&messages, true, true);
        assert_eq!(
            qwen,
            "<|im_start|>system\n你是助手<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let llama = ChatFormat::Llama3.render(&messages, true, false);
        assert!(llama.starts_with("<|begin_of_text|><|start_header_id|>system"));
        assert!(llama.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        let harmony_direct = ChatFormat::Harmony.render(&messages, true, true);
        assert_eq!(
            harmony_direct,
            "<|begin_of_text|><|start|>system<|message|>你是助手<|eot|><|start|>user<|message|>你好<|eot|><|start|>assistant to=user<|message|>"
        );
        let harmony_think = ChatFormat::Harmony.render(&messages, true, false);
        assert!(harmony_think.ends_with("<|start|>assistant"));
    }
}
