//! 统一因果语言模型（种类 `llm`）的加载、打包与 [`Task`] 任务实现。
//!
//! 无论标准稠密模型（Llama / Qwen2 / Qwen3 / MNN-Pocket）还是混合／MoE 架构（Qwen4-MoE 等），
//! 均通过同一 [`KIND`] (`"llm"`)、同一 [`load_any`]／[`TextModel`]／[`pack`] 入口在 CPU、GPU 与
//! WASM 上运行。

use std::path::Path;
use std::sync::Arc;

use nncoss_nn::chat_template::ChatFormat;
use nncoss_nn::config::usize_of;
use nncoss_nn::device::Device;
use nncoss_nn::package::{self, Content, Package, Packed};
use nncoss_nn::source::Source;
use nncoss_nn::task::{Options, Output, Request, StreamChunk, Task, describe_fields};
use nncoss_nn::tokenizer::load_tokenizer;
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::decoder::Decoder;
use crate::gguf::{
    env_expert_cache_budget, gguf_bos_id_if_requested, gguf_eos_ids, inspect_gguf_config,
    load_gguf_decoder,
};
use crate::hf::{DecoderShape, build_causal_lm, prebuilt_decoder};
use crate::modular::{ModularModel, config_eos_ids, is_modular_config};
use crate::package_io::{inspect_quant_package, load_quant_package_decoder};
use crate::{Config, Model, Sampler, SamplingConfig, WritePrecision};

/// 模型包的种类（全部因果语言模型统一使用 `"llm"`）。
pub const KIND: &str = "llm";
/// 解码器所在的组与前缀。
pub const WEIGHTS: &str = "model.safetensors";
pub const DECODER: &str = "model";
/// 包中的分词器。
pub const TOKENIZER: &str = "tokenizer.json";

/// 加载稠密解码器与分词器（供需要底层稠密 [`Model`] 的训练／权重改写等工具使用）。
pub fn load(
    source: &Source,
    precision: Option<WritePrecision>,
) -> Result<(Model, Tokenizer), String> {
    source.expect_kind(KIND)?;
    let model = load_decoder(source, precision)?;
    let tokenizer = load_tokenizer(source, None)?;
    check_vocab(source, &tokenizer, model.config().vocab_size)?;
    Ok((model, tokenizer))
}

/// 只加载稠密解码器（见 [`load`]）。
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

/// 统一加载任意因果语言模型解码器（自动识别 GGUF、预量化／MoE `.nncoss` 包、稠密快路径与 HF 模块化目录）。
pub fn load_any_decoder(
    source: &Source,
    precision: Option<WritePrecision>,
) -> Result<Decoder, String> {
    source.expect_kind(KIND)?;
    if let Some(gguf) = source.gguf() {
        return load_gguf_decoder(Arc::clone(gguf));
    }
    if let Some(pkg) = source.package_arc()
        && pkg.has_quant_weights(WEIGHTS)
    {
        return load_quant_package_decoder(pkg, env_expert_cache_budget());
    }
    let weights = source.weights(WEIGHTS)?;
    let scope = weights.scope(DECODER);
    if let Some(model) = prebuilt_decoder(&scope, precision)? {
        return Ok(Decoder::from(model));
    }
    let config = source.json("config.json")?;
    if is_modular_config(&config) {
        drop(weights);
        let modular = ModularModel::load(source, precision)?;
        return Ok(Decoder::from(modular));
    }
    let shape = DecoderShape::from_hf(&config)?;
    let model = build_causal_lm(
        &scope,
        &weights.scope(""),
        "lm_head.weight",
        &shape,
        config["tie_word_embeddings"].as_bool().unwrap_or(false),
        usize_of(&config, "max_position_embeddings").unwrap_or(32_768),
        source.precision(precision),
    )?;
    Ok(Decoder::from(model))
}

/// 统一加载任意因果语言模型解码器、分词器与配置声明的 EOS 编号列表。
pub fn load_any(
    source: &Source,
    precision: Option<WritePrecision>,
) -> Result<(Decoder, Tokenizer, Vec<u32>), String> {
    source.expect_kind(KIND)?;
    let decoder = load_any_decoder(source, precision)?;
    let tokenizer = load_tokenizer(source, None)?;
    check_vocab(source, &tokenizer, decoder.config().vocab_size)?;
    let config_eos = if let Some(gguf) = source.gguf() {
        gguf_eos_ids(gguf)
    } else {
        source
            .json("config.json")
            .ok()
            .map(|cfg| config_eos_ids(&cfg))
            .unwrap_or_default()
    };
    Ok((decoder, tokenizer, config_eos))
}

fn check_vocab(source: &Source, tokenizer: &Tokenizer, model_vocab: usize) -> Result<(), String> {
    let vocabulary = tokenizer.get_vocab_size(true);
    if vocabulary > model_vocab {
        return Err(format!(
            "{} 的分词器有 {vocabulary} 个词，模型只有 {model_vocab} 个，两者不配套",
            source.path().display(),
        ));
    }
    Ok(())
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
    bos_token: Option<u32>,
    eos: Vec<u32>,
}

impl TextModel {
    pub fn load(source: &Source, options: &Options) -> Result<Self, String> {
        let device = Device::open_with(&options.device_options())?;
        let (decoder, tokenizer, config_eos) = load_any(source, options.precision)?;
        let template = ChatFormat::detect(&tokenizer);
        let has_thinking_tag =
            template == ChatFormat::Harmony || tokenizer.token_to_id("</think>").is_some();
        let bos_token = source
            .gguf()
            .and_then(|gguf| gguf_bos_id_if_requested(gguf));
        let mut eos = template.eos_ids(&tokenizer);
        for id in config_eos {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        decoder.prepare(&device);
        Ok(Self {
            decoder,
            device,
            tokenizer,
            template,
            has_thinking_tag,
            bos_token,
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
            (Some(text), None, None) => {
                let mut ids = self
                    .tokenizer
                    .encode(text, false)
                    .map_err(|error| format!("分词失败：{error}"))?
                    .get_ids()
                    .to_vec();
                if let Some(bos) = self.bos_token
                    && !ids.is_empty()
                    && ids.first() != Some(&bos)
                {
                    ids.insert(0, bos);
                }
                ids
            }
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
        let error = |error: crate::Error| error.to_string();
        let max_tokens = request.usize("max_tokens")?.unwrap_or(64);
        let config = SamplingConfig {
            temperature: request.f32("temperature")?.unwrap_or(0.0),
            top_k: request.usize("top_k")?.unwrap_or(0),
            top_p: request.f32("top_p")?.unwrap_or(1.0),
        };
        let mut sampler = Sampler::new(config, request.u64("seed")?.unwrap_or(0)).map_err(error)?;
        let stop = request.bool("stop")?.unwrap_or(true);
        let needed =
            (prompt.len().saturating_add(max_tokens)).min(self.decoder.config().max_context);
        let mut session = self.decoder.session(&self.device, needed)?;
        let cap_tokens = max_tokens.min(session.capacity().saturating_sub(prompt.len()));
        session.prefill(&prompt)?;
        let mut tokens = Vec::new();
        let mut finish = "length";
        // 用固定 4-token 上下文窗口做 O(1) 增量解码，避免每生成 1 个 token 重解整段序列 O(N²)。
        let mut emitted_tokens = 0usize;
        const DECODE_CTX: usize = 4;
        while tokens.len() < cap_tokens {
            let token = sampler.sample(session.last_logits()?).map_err(error)?;
            if stop && self.eos.contains(&token) {
                finish = "eos";
                break;
            }
            tokens.push(token);
            if let Some(callback) = on_chunk.as_mut() {
                let ctx = emitted_tokens.saturating_sub(DECODE_CTX);
                let base = self
                    .tokenizer
                    .decode(&tokens[ctx..emitted_tokens], false)
                    .map_err(|error| format!("解码 token 失败：{error}"))?;
                let full = self
                    .tokenizer
                    .decode(&tokens[ctx..], false)
                    .map_err(|error| format!("解码 token 失败：{error}"))?;
                let prefix_len = common_utf8_prefix_len(&base, &full);
                let tail = &full[prefix_len..];
                if !tail.is_empty() && !tail.ends_with('\u{FFFD}') {
                    emitted_tokens = tokens.len();
                    let chunk = StreamChunk::json(json!({"token": token, "delta": tail}));
                    if !callback(&chunk) {
                        finish = "stopped";
                        break;
                    }
                }
            }
            if tokens.len() < cap_tokens {
                session.decode(token)?;
            }
        }
        let text = self
            .tokenizer
            .decode(&tokens, false)
            .map_err(|error| format!("解码 token 失败：{error}"))?;
        if finish != "stopped"
            && emitted_tokens < tokens.len()
            && let Some(callback) = on_chunk.as_mut()
        {
            let ctx = emitted_tokens.saturating_sub(DECODE_CTX);
            let base = self
                .tokenizer
                .decode(&tokens[ctx..emitted_tokens], false)
                .map_err(|error| format!("解码 token 失败：{error}"))?;
            let full = self
                .tokenizer
                .decode(&tokens[ctx..], false)
                .map_err(|error| format!("解码 token 失败：{error}"))?;
            let prefix_len = common_utf8_prefix_len(&base, &full);
            let remaining = &full[prefix_len..];
            if !remaining.is_empty()
                && let Some(&last_token) = tokens.last()
            {
                let chunk = StreamChunk::json(json!({"token": last_token, "delta": remaining}));
                let _ = callback(&chunk);
            }
        }
        Ok(Output::json(json!({
            "text": text,
            "tokens": tokens,
            "prompt_tokens": prompt.len(),
            "finish": finish,
        })))
    }
}

fn common_utf8_prefix_len(a: &str, b: &str) -> usize {
    let mut len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca == cb {
            len += ca.len_utf8();
        } else {
            break;
        }
    }
    len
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
            "format": self.decoder.format_name(),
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

/// 供 `nncoss-runtime` 注册的统一 `"llm"` 任务加载入口。
pub fn load_task(source: &Source, options: &Options) -> Result<Box<dyn Task>, String> {
    Ok(Box::new(TextModel::load(source, options)?))
}

/// 由 Hugging Face 目录生成统一 `kind = "llm"` 模型包（稠密转 `.nncossllm`，混合／MoE 存原张量）。
pub fn pack(directory: &Path, output: &Path, precision: WritePrecision) -> Result<Packed, String> {
    package::pack(directory, output, KIND, |source| {
        load_any(source, Some(precision))
    })
}

/// 把解码器（`.nncossllm` 编码）与分词器装成对话模型的模型包。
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

/// 对话模型文件的头部摘要（单次打开即可同时拿到配置、格式标签与 MoE 精确总参数量）。
#[derive(Clone, Debug)]
pub struct InspectSummary {
    pub config: Config,
    pub format_override: Option<String>,
    pub total_parameters: Option<u64>,
}

/// 对话模型包或 GGUF 文件的头部摘要（只读头部，不加载权重）。
pub fn inspect_summary(path: &Path) -> Result<InspectSummary, String> {
    let source = Source::open(path)?;
    if let Some(gguf) = source.gguf() {
        return Ok(InspectSummary {
            config: inspect_gguf_config(gguf)?,
            format_override: None,
            total_parameters: Some(gguf.total_parameters()),
        });
    }
    let package = Package::open(path)?;
    if package.kind() != KIND {
        return Err(format!(
            "{} 是 {} 的模型包，不是对话模型",
            path.display(),
            package.kind()
        ));
    }
    let format_override = package.format().map(str::to_string);
    if package.decoder(WEIGHTS, DECODER).is_some() {
        return Ok(InspectSummary {
            config: package.decoder_config(WEIGHTS, DECODER)?,
            format_override,
            total_parameters: None,
        });
    }
    if package.has_quant_weights(WEIGHTS) {
        return Ok(InspectSummary {
            config: inspect_quant_package(&package)?,
            format_override,
            total_parameters: package.quant_total_parameters(WEIGHTS),
        });
    }
    let config: Value = serde_json::from_slice(&package.read("config.json")?)
        .map_err(|error| format!("解析 {} 的 config.json 失败：{error}", path.display()))?;
    let modular = crate::modular::ModularConfig::from_hf(&config)?;
    let precision = if modular.native_bf16 {
        nncoss_nn::layers::LinearPrecision::Bf16
    } else {
        nncoss_nn::layers::LinearPrecision::F32
    };
    Ok(InspectSummary {
        config: modular.summary_config(precision),
        format_override,
        total_parameters: None,
    })
}

/// 对话模型包或 GGUF 文件中解码器的配置（只读头部，不加载权重）。
pub fn inspect(path: &Path) -> Result<Config, String> {
    inspect_summary(path).map(|summary| summary.config)
}

/// 用 `decoder` 替换对话模型包中的解码器，其余文件原样保留。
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

    use crate::Session;
    use crate::hf::{DecoderSpec, Embedding, Head, build_decoder};

    const CONFIG: &str = r#"{"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "rms_norm_eps": 1e-6, "rope_theta": 10000, "vocab_size": 16}"#;

    const TOKENIZER_JSON: &str = r#"{"version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [], "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"a": 0, "b": 1, "[UNK]": 2}, "unk_token": "[UNK]"}}"#;

    fn write_safetensors(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    fn model_directory(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        std::fs::write(dir.join("unused.txt"), "不会进包").unwrap();
        let mut tensors: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![16, 8]),
            ("model.norm.weight".into(), vec![8]),
            ("lm_head.weight".into(), vec![16, 8]),
        ];
        for layer in 0..2 {
            for (name, shape) in [
                ("input_layernorm.weight", vec![8]),
                ("post_attention_layernorm.weight", vec![8]),
                ("self_attn.q_proj.weight", vec![8, 8]),
                ("self_attn.k_proj.weight", vec![4, 8]),
                ("self_attn.v_proj.weight", vec![4, 8]),
                ("self_attn.o_proj.weight", vec![8, 8]),
                ("self_attn.q_norm.weight", vec![4]),
                ("self_attn.k_norm.weight", vec![4]),
                ("mlp.gate_proj.weight", vec![16, 8]),
                ("mlp.up_proj.weight", vec![16, 8]),
                ("mlp.down_proj.weight", vec![8, 16]),
            ] {
                tensors.push((format!("model.layers.{layer}.{name}"), shape));
            }
        }
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut seed = 1u32;
        for (name, shape) in &tensors {
            let count: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..count {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                data.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                name.clone(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let start = data.len();
        for value in [1.0f32, -2.0, 0.5, 3.0, -0.25, 8.0] {
            data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        header.insert(
            "extra.weight".into(),
            json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [start, data.len()]}),
        );
        write_safetensors(
            &dir.join("model.safetensors"),
            &Value::Object(header).to_string(),
            &data,
        );
    }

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
            .join(format!("nncoss-llm-pkg-{}", std::process::id()));
        let dir = root.join("Tiny-Qwen3");
        model_directory(&dir);
        std::fs::write(dir.join(TOKENIZER), TOKENIZER_JSON).unwrap();

        let int8 = root.join("tiny-int8.nncoss");
        let packed = pack(&dir, &int8, WritePrecision::Int8).unwrap();
        assert_eq!((packed.files, packed.tensors, packed.decoders), (2, 0, 1));
        let (model, tokenizer) = open(&int8, None).unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 3);
        assert_eq!(logits(model), logits(open(&dir, None).unwrap().0));
        let config = inspect(&int8).unwrap();
        assert_eq!((config.layer_count, config.int8), (2, true));
        assert!(open(&int8, Some(WritePrecision::F32)).is_err());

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

    #[test]
    fn embedding_tables_read_from_tensors_match_given_values() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-llm-emb-{}", std::process::id()));
        model_directory(&dir);
        let source = Source::open(&dir).unwrap();
        let shape = DecoderShape::from_hf(&source.json("config.json").unwrap()).unwrap();
        let weights = source.weights("model.safetensors").unwrap();
        let (layers, root) = (weights.scope("model"), weights.scope(""));
        let run = |vocab: usize, embedding: Embedding| {
            let spec = DecoderSpec {
                shape: &shape,
                vocab,
                max_context: 16,
                embedding,
                head: Head::Tied,
                precision: WritePrecision::F32,
            };
            let model = Arc::new(build_decoder(&layers, spec).unwrap());
            let mut session = Session::new(model, 0).unwrap();
            session.prefill(&[1, 5, vocab as u32 - 1, 2]).unwrap();
            session.last_logits().unwrap().to_vec()
        };
        let first = root.tensor("model.embed_tokens.weight", &[16, 8]).unwrap();
        let second = root.tensor("lm_head.weight", &[16, 8]).unwrap();
        let names = vec!["model.embed_tokens.weight".to_string()];
        assert_eq!(
            run(16, Embedding::Tensors(root.clone(), names)),
            run(16, Embedding::Values(first.clone()))
        );
        let names = vec!["model.embed_tokens.weight".into(), "lm_head.weight".into()];
        assert_eq!(
            run(32, Embedding::Tensors(root.clone(), names)),
            run(32, Embedding::Values([first, second].concat()))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
