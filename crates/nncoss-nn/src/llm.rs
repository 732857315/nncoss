//! 对话模型（decoder-only 语言模型）的模型包：种类 `llm`。
//!
//! 包中有分词器 `tokenizer.json`，解码器在 `model.safetensors` 组的 `model` 处，也就是由
//! Hugging Face 目录生成时 [`build_causal_lm`] 所在的位置。因此同一份 [`load`] 可以加载
//! Llama／Qwen 结构的 Hugging Face 目录（加载时转换），也可以加载模型包（直接读入）。
//!
//! 由 Python 导出、训练或改写得到的解码器（`.nncossllm` 编码）用 [`assemble`] 与分词器
//! 装成包；包中的解码器可以是 f32、INT8 或 Q4。

use std::path::Path;

use nncoss_llm::{Config, Model, Sampler, SamplingConfig, WritePrecision};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::chat_template::ChatFormat;
use crate::config::usize_of;
use crate::decoder::{DecoderShape, build_causal_lm, prebuilt_decoder};
use crate::device::Device;
use crate::package::{self, Content, Package, Packed, decoder_format};
use crate::session::Decoder;
use crate::source::Source;
use crate::task::{Options, Output, Request, StreamChunk, Task, describe_fields};
use crate::tokenizer::load_tokenizer;

/// 模型包的种类。
pub const KIND: &str = "llm";
/// 解码器所在的组与前缀。
pub const WEIGHTS: &str = "model.safetensors";
pub const DECODER: &str = "model";
/// 包中的分词器。
pub const TOKENIZER: &str = "tokenizer.json";

/// 加载解码器与分词器：模型包，或者 Hugging Face 目录（解码器按 `precision` 转换，None 时
/// INT8）。给出 `precision` 而模型包中的格式不同时报错。
pub fn load(
    source: &Source,
    precision: Option<WritePrecision>,
) -> Result<(Model, Tokenizer), String> {
    source.expect_kind(KIND)?;
    let model = load_decoder(source, precision)?;
    let tokenizer = load_tokenizer(source, None)?;
    let vocabulary = tokenizer.get_vocab_size(true);
    if vocabulary > model.config().vocab_size {
        return Err(format!(
            "{} 的分词器有 {vocabulary} 个词，模型只有 {} 个，两者不配套",
            source.path().display(),
            model.config().vocab_size
        ));
    }
    Ok((model, tokenizer))
}

/// 只加载解码器（见 [`load`]）。
pub fn load_decoder(source: &Source, precision: Option<WritePrecision>) -> Result<Model, String> {
    source.expect_kind(KIND)?;
    let weights = source.weights(WEIGHTS)?;
    let scope = weights.scope(DECODER);
    if let Some(model) = prebuilt_decoder(&scope, precision)? {
        return Ok(model);
    }
    let config = source.json("config.json")?;
    let shape = DecoderShape::from_hf(&config)?;
    build_causal_lm(
        &scope,
        &weights.scope(""),
        "lm_head.weight",
        &shape,
        config["tie_word_embeddings"].as_bool().unwrap_or(false),
        usize_of(&config, "max_position_embeddings").unwrap_or(32_768),
        source.precision(precision),
    )
}

/// 请求的字段。
const FIELDS: [(&str, &str); 10] = [
    ("prompt", "要续写的文本（与 tokens、messages 三选一）"),
    ("tokens", "提示的 token 编号"),
    (
        "messages",
        "对话消息数组 [{\"role\": \"user\", \"content\": \"...\"}]，自动套用模型的聊天模板",
    ),
    ("thinking", "messages 模式下是否允许思考过程，默认 false"),
    ("max_tokens", "最多生成的 token 数，默认 64"),
    ("temperature", "温度，默认 0（贪心）"),
    ("top_k", "只在概率最高的 k 个中采样，默认 0（不限）"),
    ("top_p", "核采样的累计概率，默认 1"),
    ("seed", "随机种子，默认 0"),
    ("stop", "生成结束符时停止，默认 true"),
];

/// 对话模型作为 [`Task`]：续写文本（或 token、对话消息），支持流式回调。
pub struct TextModel {
    decoder: Decoder,
    device: Device,
    tokenizer: Tokenizer,
    template: ChatFormat,
    has_thinking_tag: bool,
    eos: Vec<u32>,
}

impl TextModel {
    pub fn load(source: &Source, options: &Options) -> Result<Self, String> {
        let device = Device::open_with(&options.device_options())?;
        let (model, tokenizer) = load(source, options.precision)?;
        let template = ChatFormat::detect(&tokenizer);
        let has_thinking_tag = tokenizer.token_to_id("</think>").is_some();
        let eos = template.eos_ids(&tokenizer);
        let decoder = Decoder::from(model);
        decoder.prepare(&device);
        Ok(Self {
            decoder,
            device,
            tokenizer,
            template,
            has_thinking_tag,
            eos,
        })
    }

    fn execute(
        &self,
        request: &Value,
        mut on_chunk: Option<&mut dyn FnMut(&StreamChunk) -> bool>,
    ) -> Result<Output, String> {
        let names = FIELDS.map(|(name, _)| name);
        let request = Request::new(request, &names)?;
        let raw_prompt = request.string("prompt")?;
        let raw_tokens = request.tokens("tokens")?;
        let raw_messages = request.messages("messages")?;
        let provided = usize::from(raw_prompt.is_some())
            + usize::from(raw_tokens.is_some())
            + usize::from(raw_messages.is_some());
        if provided > 1 {
            return Err("prompt、tokens 与 messages 只能给一个".into());
        }
        let prompt = match (raw_prompt, raw_tokens, raw_messages) {
            (Some(text), None, None) => self
                .tokenizer
                .encode(text, false)
                .map_err(|error| format!("分词失败：{error}"))?
                .get_ids()
                .to_vec(),
            (None, Some(tokens), None) => tokens,
            (None, None, Some(messages)) => {
                let thinking = request.bool("thinking")?.unwrap_or(false);
                let rendered =
                    self.template
                        .render(&messages, true, !thinking && self.has_thinking_tag);
                self.tokenizer
                    .encode(rendered.as_str(), false)
                    .map_err(|error| format!("分词失败：{error}"))?
                    .get_ids()
                    .to_vec()
            }
            _ => return Err("缺少 prompt、tokens 或 messages".into()),
        };
        if prompt.is_empty() {
            return Err("提示为空".into());
        }
        let error = |error: nncoss_llm::Error| error.to_string();
        let max_tokens = request.usize("max_tokens")?.unwrap_or(64);
        let config = SamplingConfig {
            temperature: request.f32("temperature")?.unwrap_or(0.0),
            top_k: request.usize("top_k")?.unwrap_or(0),
            top_p: request.f32("top_p")?.unwrap_or(1.0),
        };
        let mut sampler = Sampler::new(config, request.u64("seed")?.unwrap_or(0)).map_err(error)?;
        let stop = request.bool("stop")?.unwrap_or(true);
        // 上下文只留这次要用的（GPU 上 KV Cache 按它分配）。
        let needed =
            (prompt.len().saturating_add(max_tokens)).min(self.decoder.config().max_context);
        let mut session = self.decoder.session(&self.device, needed)?;
        session.prefill(&prompt)?;
        let mut tokens = Vec::new();
        let mut finish = "length";
        let mut emitted = String::new();
        while tokens.len() < max_tokens {
            let token = sampler.sample(session.last_logits()?).map_err(error)?;
            if stop && self.eos.contains(&token) {
                finish = "eos";
                break;
            }
            tokens.push(token);
            if let Some(callback) = on_chunk.as_mut() {
                let decoded = self
                    .tokenizer
                    .decode(&tokens, false)
                    .map_err(|error| format!("解码 token 失败：{error}"))?;
                let delta = decoded
                    .strip_prefix(&emitted)
                    .unwrap_or(&decoded)
                    .to_string();
                if !delta.is_empty() && !delta.ends_with('\u{FFFD}') {
                    emitted.push_str(&delta);
                    let chunk = StreamChunk::json(json!({"token": token, "delta": delta}));
                    if !callback(&chunk) {
                        finish = "stopped";
                        break;
                    }
                }
            }
            if tokens.len() < max_tokens {
                session.decode(token)?;
            }
        }
        let text = self
            .tokenizer
            .decode(&tokens, false)
            .map_err(|error| format!("解码 token 失败：{error}"))?;
        Ok(Output::json(json!({
            "text": text,
            "tokens": tokens,
            "prompt_tokens": prompt.len(),
            "finish": finish,
        })))
    }
}

impl Task for TextModel {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        let config = self.decoder.config();
        json!({
            "kind": KIND,
            "device": self.device.name(),
            "bit_exact": self.device.bit_exact(),
            "template": self.template.name(),
            "gpu_unsupported": self.decoder.gpu_unsupported(&self.device),
            "format": decoder_format(config),
            "vocab": config.vocab_size,
            "layers": config.layer_count,
            "hidden": config.hidden_size,
            "max_context": config.max_context,
            "request": describe_fields(&FIELDS),
            "input": "不用",
            "output": {"text": "生成的文本", "tokens": "生成的 token", "prompt_tokens": "提示的 token 数",
                       "finish": "eos（生成了结束符）、length（达到 max_tokens）或 stopped（流式回调停止）"},
        })
    }

    fn run(&self, request: &Value, _input: &[u8]) -> Result<Output, String> {
        self.execute(request, None)
    }

    fn run_stream(
        &self,
        request: &Value,
        _input: &[u8],
        on_chunk: &mut dyn FnMut(&StreamChunk) -> bool,
    ) -> Result<Output, String> {
        self.execute(request, Some(on_chunk))
    }
}

/// 由 Hugging Face 目录生成对话模型的模型包，解码器按 `precision` 预先转换好。
pub fn pack(directory: &Path, output: &Path, precision: WritePrecision) -> Result<Packed, String> {
    package::pack(directory, output, KIND, |source| {
        load(source, Some(precision))
    })
}

/// 把解码器（`.nncossllm` 编码）与分词器装成对话模型的模型包；`extra` 是另外放进包的文件，
/// 例如训练记录 train.json。
pub fn assemble(
    decoder: Content,
    tokenizer: Content,
    extra: Vec<(String, Content)>,
    output: &Path,
) -> Result<Packed, String> {
    let mut files = vec![(TOKENIZER.to_string(), tokenizer)];
    files.extend(extra);
    package::assemble(
        output,
        KIND,
        files,
        vec![(WEIGHTS.to_string(), DECODER.to_string(), decoder)],
    )
}

/// 对话模型包中解码器的配置（只读清单与解码器的头部）；不是对话模型包时报错。
pub fn inspect(path: &Path) -> Result<Config, String> {
    let package = Package::open(path)?;
    if package.kind() != KIND {
        return Err(format!(
            "{} 是 {} 的模型包，不是对话模型",
            path.display(),
            package.kind()
        ));
    }
    package.decoder_config(WEIGHTS, DECODER)
}

/// 用 `decoder` 替换对话模型包中的解码器，其余文件原样保留，写到 `output`（可以与原来的
/// 包相同）。
pub fn replace_decoder(package: &Path, decoder: Vec<u8>, output: &Path) -> Result<Packed, String> {
    replace_decoder_with_extra(package, decoder, Vec::new(), output)
}

/// 同 [`replace_decoder`]，额外写入或覆盖 `extra` 中的伴随文件（如 `edits.json`）。
pub fn replace_decoder_with_extra(
    package: &Path,
    decoder: Vec<u8>,
    extra: Vec<(String, Content)>,
    output: &Path,
) -> Result<Packed, String> {
    let original = Package::open(package)?;
    if original.kind() != KIND {
        return Err(format!("{} 不是对话模型的模型包", package.display()));
    }
    let extra_names: Vec<&str> = extra.iter().map(|(name, _)| name.as_str()).collect();
    let mut files = original
        .files()
        .filter(|name| !extra_names.contains(name))
        .map(|name| Ok((name.to_string(), Content::Bytes(original.read(name)?))))
        .collect::<Result<Vec<_>, String>>()?;
    files.extend(extra);
    package::assemble(
        output,
        KIND,
        files,
        vec![(
            WEIGHTS.to_string(),
            DECODER.to_string(),
            Content::Bytes(decoder),
        )],
    )
}

/// 对话模型包中解码器的全部字节。
pub fn decoder_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let package = Package::open(path)?;
    if package.kind() != KIND {
        return Err(format!("{} 不是对话模型的模型包", path.display()));
    }
    package.decoder_bytes(WEIGHTS, DECODER)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use nncoss_llm::Session;

    const TOKENIZER_JSON: &str = r#"{"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"a": 0, "b": 1, "[UNK]": 2}, "unk_token": "[UNK]"}}"#;

    fn logits(model: Model) -> Vec<f32> {
        let mut session = Session::new(Arc::new(model), 0).unwrap();
        session.prefill(&[1, 5, 9, 2]).unwrap();
        session.last_logits().unwrap().to_vec()
    }

    fn open(path: &Path, precision: Option<WritePrecision>) -> Result<(Model, Tokenizer), String> {
        load(&Source::open(path)?, precision)
    }

    #[test]
    fn packages_load_like_directories_and_decoders_can_be_replaced() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-llm-{}", std::process::id()));
        let dir = root.join("Tiny-Qwen3");
        package::tests::model_directory(&dir);
        std::fs::write(dir.join(TOKENIZER), TOKENIZER_JSON).unwrap();

        // 由目录生成的包与目录加载出同样的模型与分词器；目录默认按 INT8 转换。
        let int8 = root.join("tiny-int8.nncoss");
        let packed = pack(&dir, &int8, WritePrecision::Int8).unwrap();
        assert_eq!((packed.files, packed.tensors, packed.decoders), (2, 0, 1));
        let (model, tokenizer) = open(&int8, None).unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 3);
        assert_eq!(logits(model), logits(open(&dir, None).unwrap().0));
        let config = inspect(&int8).unwrap();
        assert_eq!((config.layer_count, config.int8), (2, true));
        assert!(open(&int8, Some(WritePrecision::F32)).is_err());

        // 解码器与分词器另外组装，其他文件一起放进包。
        let decoder = decoder_bytes(&int8).unwrap();
        let assembled = root.join("assembled.nncoss");
        assemble(
            Content::Bytes(decoder.clone()),
            Content::File(dir.join(TOKENIZER)),
            vec![("train.json".into(), Content::Bytes(b"{}".to_vec()))],
            &assembled,
        )
        .unwrap();
        assert_eq!(decoder_bytes(&assembled).unwrap(), decoder);

        // 换成 f32 的解码器，其他文件原样保留。
        let f32 = root.join("tiny-f32.nncoss");
        pack(&dir, &f32, WritePrecision::F32).unwrap();
        let replaced = root.join("replaced.nncoss");
        replace_decoder(&assembled, decoder_bytes(&f32).unwrap(), &replaced).unwrap();
        let package = Package::open(&replaced).unwrap();
        assert_eq!(package.format(), Some("f32"));
        assert_eq!(package.read("train.json").unwrap(), b"{}");
        assert_eq!(
            logits(open(&replaced, None).unwrap().0),
            logits(open(&dir, Some(WritePrecision::F32)).unwrap().0)
        );

        // 别的种类的包不是对话模型。
        let other = root.join("other.nncoss");
        package::assemble(
            &other,
            "asr",
            Vec::new(),
            vec![(WEIGHTS.into(), DECODER.into(), Content::Bytes(decoder))],
        )
        .unwrap();
        assert!(inspect(&other).is_err());
        assert!(decoder_bytes(&other).is_err());
        assert!(open(&other, None).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
