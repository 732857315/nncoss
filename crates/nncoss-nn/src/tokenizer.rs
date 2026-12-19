//! 分词器：优先读 `tokenizer.json`；没有它的模型（只发布 `vocab.json`、`merges.txt` 与
//! `tokenizer_config.json`）按 Hugging Face 的 GPT-2／Qwen2 快速分词器的转换方式组装：
//! NFC 规范化 + 正则预分词 + 字节级 BPE，特殊 token 取自 `added_tokens_decoder`。

use nncoss_core::Gguf;
use serde_json::{Map, Value, json};

use crate::source::Source;

pub use tokenizers::Tokenizer;

/// Qwen2 分词器原来的预分词正则（`tokenizer.json` 中的版本）。
pub const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// transformers 4.57 以 `fix_mistral_regex=True` 加载时换上的正则：大小写交替处切开、不单列
/// 英文缩写。Qwen3-TTS 与 Qwen3-ASR 的官方包都这样加载，推理与微调用的都是它。
pub const MISTRAL_FIXED_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-4o / o200k / Llama 4 / Inkling2（Muse Glimmer 等）通用的预分词正则。
pub const GPT4O_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 由 `vocab.json` + `merges.txt` 组装时用的预分词正则。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreTokenizer {
    /// [`QWEN2_REGEX`]。
    Qwen2,
    /// [`MISTRAL_FIXED_REGEX`]。
    MistralFixed,
    /// [`GPT4O_REGEX`]。
    Gpt4o,
    /// 自定义的正则。
    Regex(String),
}

impl PreTokenizer {
    pub fn regex(&self) -> &str {
        match self {
            Self::Qwen2 => QWEN2_REGEX,
            Self::MistralFixed => MISTRAL_FIXED_REGEX,
            Self::Gpt4o => GPT4O_REGEX,
            Self::Regex(regex) => regex,
        }
    }
}

/// 加载模型（目录或模型包）中的分词器。`pre` 为 None 时优先用 `tokenizer.json`（没有时按
/// Qwen2 的正则组装）；给了 `pre` 时总是由 `vocab.json` + `merges.txt` 组装并使用这个正则。
pub fn load_tokenizer(source: &Source, pre: Option<&PreTokenizer>) -> Result<Tokenizer, String> {
    if let Some(gguf) = source.gguf() {
        return from_gguf(gguf);
    }
    match pre {
        None if source.contains("tokenizer.json") => {
            Tokenizer::from_bytes(source.read("tokenizer.json")?).map_err(|error| {
                format!(
                    "读取 {} 的 tokenizer.json 失败：{error}",
                    source.path().display()
                )
            })
        }
        None if source.contains("tokenizer-compat/tokenizer.json") => Tokenizer::from_bytes(
            source.read("tokenizer-compat/tokenizer.json")?,
        )
        .map_err(|error| {
            format!(
                "读取 {} 的 tokenizer-compat/tokenizer.json 失败：{error}",
                source.path().display()
            )
        }),
        None => byte_level_bpe(source, &PreTokenizer::Qwen2),
        Some(pre) => byte_level_bpe(source, pre),
    }
}

/// 由 `vocab.json`、`merges.txt` 与 `tokenizer_config.json` 组装字节级 BPE 分词器。
pub fn byte_level_bpe(source: &Source, pre: &PreTokenizer) -> Result<Tokenizer, String> {
    let vocab: Value = source.json("vocab.json")?;
    let merges_text = source.read_string("merges.txt")?;
    let merges: Vec<&str> = merges_text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .collect();
    let config: Value = if source.contains("tokenizer_config.json") {
        source.json("tokenizer_config.json")?
    } else {
        Value::Null
    };
    let mut added: Vec<Value> = Vec::new();
    if let Some(tokens) = config["added_tokens_decoder"].as_object() {
        for (id, token) in tokens {
            let id: u64 = id
                .parse()
                .map_err(|_| format!("tokenizer_config.json 的 token id {id} 无效"))?;
            added.push(json!({
                "id": id,
                "content": token["content"],
                "single_word": token["single_word"].as_bool().unwrap_or(false),
                "lstrip": token["lstrip"].as_bool().unwrap_or(false),
                "rstrip": token["rstrip"].as_bool().unwrap_or(false),
                "normalized": token["normalized"].as_bool().unwrap_or(false),
                "special": token["special"].as_bool().unwrap_or(false),
            }));
        }
    }
    added.sort_by_key(|token| token["id"].as_u64());
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
    });
    let definition = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pre.regex()},
             "behavior": "Isolated", "invert": false},
            byte_level,
        ]},
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": merges,
        },
    });
    definition
        .to_string()
        .parse()
        .map_err(|error| format!("建立分词器失败：{error}"))
}

/// 将 GGUF 内嵌元数据（`tokenizer.ggml.{model,tokens,merges,token_type}`）序列化为标准
/// Hugging Face `tokenizer.json` 字节流（供 `nncoss pack` 预打包以消除运行期重复构建开销）。
pub fn gguf_tokenizer_json(gguf: &Gguf) -> Result<Vec<u8>, String> {
    let model_kind = gguf
        .meta("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt2");
    let pre_kind = gguf.meta("tokenizer.ggml.pre").and_then(|v| v.as_str());
    let is_gpt4o_pre = matches!(
        pre_kind,
        Some("gpt-4o" | "llama4" | "inkling2" | "kanana2" | "talkie")
    );
    let ignore_merges = matches!(
        pre_kind,
        Some("qwen4" | "inkling2" | "granite-embed-multi-97m")
    );
    let tokens = gguf
        .meta("tokenizer.ggml.tokens")
        .and_then(|v| v.as_str_vec())
        .ok_or_else(|| format!("GGUF {} 缺少 tokenizer.ggml.tokens", gguf.path().display()))?;
    let token_types: Vec<i64> = gguf
        .meta("tokenizer.ggml.token_type")
        .and_then(|v| v.as_i64_vec())
        .unwrap_or_default();
    let merges: Vec<&str> = gguf
        .meta("tokenizer.ggml.merges")
        .and_then(|v| v.as_str_vec())
        .unwrap_or_default();

    let mut vocab = Map::with_capacity(tokens.len());
    let mut added: Vec<Value> = Vec::new();
    for (id, &token) in tokens.iter().enumerate() {
        vocab.entry(token.to_string()).or_insert_with(|| json!(id));
        let ttype = token_types.get(id).copied().unwrap_or(1);
        // GGML token_type: 3 = CONTROL（特殊控制符）, 4 = USER_DEFINED（用户自定义特殊词元）
        if ttype == 3 || ttype == 4 {
            added.push(json!({
                "id": id,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": ttype == 3,
            }));
        }
    }

    let definition = match model_kind {
        "gpt2" => {
            let split_regex = if is_gpt4o_pre {
                GPT4O_REGEX
            } else {
                QWEN2_REGEX
            };
            let normalizer = if is_gpt4o_pre {
                Value::Null
            } else {
                json!({"type": "NFC"})
            };
            let byte_level = json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            });
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added,
                "normalizer": normalizer,
                "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": split_regex},
                     "behavior": "Isolated", "invert": false},
                    byte_level,
                ]},
                "post_processor": byte_level,
                "decoder": byte_level,
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": null,
                    "continuing_subword_prefix": "",
                    "end_of_word_suffix": "",
                    "fuse_unk": false,
                    "byte_fallback": false,
                    "ignore_merges": ignore_merges,
                    "vocab": vocab,
                    "merges": merges,
                },
            })
        }
        _ => {
            let metaspace = json!({
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "first",
                "split": true,
            });
            let unk_id = gguf
                .meta("tokenizer.ggml.unknown_token_id")
                .and_then(|v| v.as_usize())
                .unwrap_or(0);
            let unk_token = tokens.get(unk_id).copied();
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": added,
                "normalizer": null,
                "pre_tokenizer": metaspace,
                "post_processor": null,
                "decoder": {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
                ]},
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": unk_token,
                    "continuing_subword_prefix": "",
                    "end_of_word_suffix": "",
                    "fuse_unk": true,
                    "byte_fallback": true,
                    "ignore_merges": false,
                    "vocab": vocab,
                    "merges": merges,
                },
            })
        }
    };
    serde_json::to_vec(&definition).map_err(|error| {
        format!(
            "序列化 GGUF {} 的分词器失败：{error}",
            gguf.path().display()
        )
    })
}

/// 直接从 GGUF 内嵌元数据（`tokenizer.ggml.{model,tokens,merges,token_type}`）构造分词器，
/// 无需外部 `tokenizer.json`。
pub fn from_gguf(gguf: &Gguf) -> Result<Tokenizer, String> {
    let bytes = gguf_tokenizer_json(gguf)?;
    Tokenizer::from_bytes(bytes)
        .map_err(|error| format!("从 GGUF {} 组装分词器失败：{error}", gguf.path().display()))
}

/// 一个特殊 token 的 id（必须是单个 token）。
pub fn token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32, String> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| format!("分词器中没有 {token}"))
}
