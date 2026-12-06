//! 把 Hugging Face 的 Llama／Qwen 结构的解码器（`layers.{i}.input_layernorm`、`self_attn.*`、
//! `mlp.*`、`norm`）逐层写成 nncoss-llm 模型，用它的 KV 缓存、INT8 与多线程推理。
//! 偏置（Qwen2）与 QK-norm（Qwen3）按张量是否存在自动识别；嵌入与输出层由调用者给出，
//! 可以是普通的词嵌入，也可以是别的表（例如语音码本的嵌入）。
//!
//! 权重来自 nncoss 模型包时，直接读入包中预先转换好的模型；为生成模型包而加载时，写出的
//! 模型交给包，这期间读的张量只算解码器用的（见 [`crate::package`]）。

use nncoss_llm::{Config, F32Layer, Model, ModelLoader, ModelWriter, RopeMode, WritePrecision};

use crate::config::{Value, f32_of, usize_of};
use crate::package::precision_name;
use crate::weights::Scope;

/// 解码器的尺寸。
#[derive(Debug, Clone, PartialEq)]
pub struct DecoderShape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

impl DecoderShape {
    /// 由 HF 的文本配置（`config.json` 或其中的 `text_config` 等）读出。
    pub fn from_hf(value: &Value) -> Result<Self, String> {
        let hidden = usize_of(value, "hidden_size")?;
        let heads = usize_of(value, "num_attention_heads")?;
        let rope_theta = f32_of(value, "rope_theta")
            .or_else(|_| f32_of(&value["rope_parameters"], "rope_theta"))
            .unwrap_or(10_000.0);
        Ok(Self {
            hidden,
            intermediate: usize_of(value, "intermediate_size")?,
            layers: usize_of(value, "num_hidden_layers")?,
            heads,
            kv_heads: usize_of(value, "num_key_value_heads").unwrap_or(heads),
            head_dim: value["head_dim"]
                .as_u64()
                .map_or(hidden / heads.max(1), |value| value as usize),
            norm_eps: f32_of(value, "rms_norm_eps")?,
            rope_theta,
        })
    }
}

/// 嵌入表（vocab × hidden）的来源。
pub enum Embedding<'a> {
    /// 给出的表。
    Values(Vec<f32>),
    /// `scope` 下的这些张量按行依次拼接；建立解码器时才读，从模型包加载时不读。
    Tensors(Scope<'a>, Vec<String>),
}

/// 输出层（vocab × hidden）的来源。
pub enum Head<'a> {
    /// 与嵌入共享。
    Tied,
    /// 给出的矩阵。
    Values(Vec<f32>),
    /// 最后才读的张量（`scope` 下的名字），避免与嵌入同时占内存；从模型包加载时不读。
    Tensor(Scope<'a>, String),
}

/// 要建立的解码器。
pub struct DecoderSpec<'a> {
    pub shape: &'a DecoderShape,
    /// 嵌入表的行数（输入 token 的个数），也是输出层的行数（与嵌入共享时）。
    pub vocab: usize,
    pub max_context: usize,
    /// 写出后立即释放。
    pub embedding: Embedding<'a>,
    pub head: Head<'a>,
    pub precision: WritePrecision,
}

/// 模型包中 `scope` 处预先转换好的解码器；给出 `precision` 时检查格式相同。不是模型包或
/// 没有时为 None。
pub fn prebuilt_decoder(
    scope: &Scope,
    precision: Option<WritePrecision>,
) -> Result<Option<Model>, String> {
    let Some((package, entry)) = scope.weights().prebuilt(scope.prefix()) else {
        return Ok(None);
    };
    if let Some(precision) = precision {
        if entry.format != precision_name(precision) {
            return Err(format!(
                "{} 中的 {} 是 {}，不能按 {} 加载（请用 Hugging Face 模型目录，或生成 {} 的模型包）",
                package.path().display(),
                scope.prefix(),
                entry.format,
                precision_name(precision),
                precision_name(precision)
            ));
        }
    }
    package.load_decoder(entry).map(Some)
}

/// 同 [`prebuilt_decoder`]，并检查尺寸与模型的配置一致。
fn prebuilt(
    scope: &Scope,
    shape: &DecoderShape,
    vocab: Option<usize>,
    precision: WritePrecision,
) -> Result<Option<Model>, String> {
    let Some(model) = prebuilt_decoder(scope, Some(precision))? else {
        return Ok(None);
    };
    let config = model.config();
    let matches = config.hidden_size == shape.hidden
        && config.intermediate_size == shape.intermediate
        && config.layer_count == shape.layers
        && config.head_count == shape.heads
        && config.kv_head_count == shape.kv_heads
        && config.head_dim == shape.head_dim
        && config.norm_eps == shape.norm_eps
        && config.rope_theta == shape.rope_theta
        && vocab.is_none_or(|vocab| vocab == config.vocab_size);
    if !matches {
        let package = scope
            .weights()
            .prebuilt(scope.prefix())
            .map(|(package, _)| package);
        return Err(format!(
            "{} 中的 {} 与模型的配置不符",
            package
                .map(|package| package.path().display().to_string())
                .unwrap_or_default(),
            scope.prefix()
        ));
    }
    Ok(Some(model))
}

/// 由 `scope`（含 `layers.{i}.*` 与 `norm.weight`，例如 `model`）建立模型：逐层读出、转换并
/// 直接加载，不同时持有全部层的 f32 权重，也不另存整个模型文件。
pub fn build_decoder(scope: &Scope, spec: DecoderSpec) -> Result<Model, String> {
    if let Some(model) = prebuilt(scope, spec.shape, Some(spec.vocab), spec.precision)? {
        return Ok(model);
    }
    let weights = scope.weights();
    let _phase = weights.decoder_phase();
    let shape = spec.shape;
    let first = scope.scope("layers.0");
    let config = Config {
        vocab_size: spec.vocab,
        hidden_size: shape.hidden,
        intermediate_size: shape.intermediate,
        layer_count: shape.layers,
        head_count: shape.heads,
        kv_head_count: shape.kv_heads,
        head_dim: shape.head_dim,
        max_context: spec.max_context,
        norm_eps: shape.norm_eps,
        rope_theta: shape.rope_theta,
        // HF 的 rotate_half：前一半与后一半配对。多模态 RoPE 在各轴位置相同时与之等价。
        rope_mode: RopeMode::HalfSplit,
        tied_embeddings: matches!(spec.head, Head::Tied),
        qkv_bias: first.contains("self_attn.q_proj.bias"),
        qk_norm: first.contains("self_attn.q_norm.weight"),
        quantized: false,
        int8: false,
        int8_block: 0,
        int8_embeddings: false,
        bf16_embeddings: false,
    };
    let embedding = match spec.embedding {
        Embedding::Values(values) => values,
        Embedding::Tensors(table, names) => {
            let mut values: Vec<f32> = Vec::new();
            for name in &names {
                let tensor = table.load(name)?;
                if tensor.shape.len() != 2 || tensor.shape[1] != shape.hidden {
                    return Err(format!("{} 不是宽度为 hidden 的二维表", table.name(name)));
                }
                if values.is_empty() {
                    // 第一张表直接用它的存储，不复制：词嵌入通常只有一张，而且很大（Qwen3 约
                    // 600 MB），复制会让两份同时占内存。其余的表一次留够位置再接在后面。
                    values = tensor.data;
                    values.reserve_exact((spec.vocab * shape.hidden).saturating_sub(values.len()));
                } else {
                    values.extend_from_slice(&tensor.data);
                }
            }
            values
        }
    };
    if embedding.len() != spec.vocab * shape.hidden {
        return Err(format!(
            "{} 的嵌入表大小与 vocab × hidden 不符",
            scope.prefix()
        ));
    }
    let name = scope.prefix().to_string();
    let length = ModelWriter::encoded_length(&config, spec.precision);
    if let Some(recorder) = weights.recorder() {
        let mut bytes = Vec::with_capacity(length);
        write(
            scope,
            &config,
            shape,
            embedding,
            spec.head,
            spec.precision,
            &mut bytes,
        )?;
        let model =
            Model::from_bytes(&bytes).map_err(|error| format!("加载 {name} 失败：{error}"))?;
        recorder.decoder(weights.key(), &name, bytes);
        return Ok(model);
    }
    // 写出的字节直接交给加载器，不在内存中另存整个模型文件。
    let mut loader = ModelLoader::new(length);
    write(
        scope,
        &config,
        shape,
        embedding,
        spec.head,
        spec.precision,
        &mut loader,
    )?;
    loader
        .finish()
        .map_err(|error| format!("加载 {name} 失败：{error}"))
}

/// 写出 `.nncossllm`：头部与嵌入、逐层的权重、最后的 norm 与输出层。
fn write(
    scope: &Scope,
    config: &Config,
    shape: &DecoderShape,
    embedding: Vec<f32>,
    head: Head,
    precision: WritePrecision,
    out: &mut dyn std::io::Write,
) -> Result<(), String> {
    let name = scope.prefix();
    let fail = |error: std::io::Error| format!("建立 {name} 失败：{error}");
    let mut writer = ModelWriter::new(config, precision, &embedding, out).map_err(fail)?;
    drop(embedding);
    let (hidden, inner) = (shape.hidden, shape.intermediate);
    let (q_dim, kv_dim) = (
        shape.heads * shape.head_dim,
        shape.kv_heads * shape.head_dim,
    );
    for index in 0..shape.layers {
        let layer = scope.scope(&format!("layers.{index}"));
        let read = |local: &str, dims: &[usize]| layer.tensor(local, dims);
        let bias = |local: &str, size: usize| -> Result<Option<Vec<f32>>, String> {
            config.qkv_bias.then(|| read(local, &[size])).transpose()
        };
        let norm = |local: &str| -> Result<Option<Vec<f32>>, String> {
            config
                .qk_norm
                .then(|| read(local, &[shape.head_dim]))
                .transpose()
        };
        let attn_norm = read("input_layernorm.weight", &[hidden])?;
        let q = read("self_attn.q_proj.weight", &[q_dim, hidden])?;
        let k = read("self_attn.k_proj.weight", &[kv_dim, hidden])?;
        let v = read("self_attn.v_proj.weight", &[kv_dim, hidden])?;
        let q_bias = bias("self_attn.q_proj.bias", q_dim)?;
        let k_bias = bias("self_attn.k_proj.bias", kv_dim)?;
        let v_bias = bias("self_attn.v_proj.bias", kv_dim)?;
        let q_norm = norm("self_attn.q_norm.weight")?;
        let k_norm = norm("self_attn.k_norm.weight")?;
        let o = read("self_attn.o_proj.weight", &[hidden, q_dim])?;
        let ffn_norm = read("post_attention_layernorm.weight", &[hidden])?;
        let gate = read("mlp.gate_proj.weight", &[inner, hidden])?;
        let up = read("mlp.up_proj.weight", &[inner, hidden])?;
        let down = read("mlp.down_proj.weight", &[hidden, inner])?;
        writer
            .layer(&F32Layer {
                attn_norm: &attn_norm,
                q: &q,
                k: &k,
                v: &v,
                q_bias: q_bias.as_deref(),
                k_bias: k_bias.as_deref(),
                v_bias: v_bias.as_deref(),
                q_norm: q_norm.as_deref(),
                k_norm: k_norm.as_deref(),
                o: &o,
                ffn_norm: &ffn_norm,
                gate: &gate,
                up: &up,
                down: &down,
            })
            .map_err(fail)?;
    }
    let norm = scope.tensor("norm.weight", &[shape.hidden])?;
    let head = match head {
        Head::Tied => None,
        Head::Values(values) => Some(values),
        Head::Tensor(scope, name) => Some(scope.tensor(&name, &[config.vocab_size, hidden])?),
    };
    writer.finish(&norm, head.as_deref()).map_err(fail)
}

/// 普通的因果语言模型：嵌入为 `{model}.embed_tokens.weight`，输出层为 `head` 下的 `head_name`
/// （例如 `lm_head.weight`）。`tied`（配置的 `tie_word_embeddings`）为 true 或输出层不存在时
/// 共享嵌入（与 transformers 加载时的处理相同）。
pub fn build_causal_lm(
    model: &Scope,
    head: &Scope,
    head_name: &str,
    shape: &DecoderShape,
    tied: bool,
    max_context: usize,
    precision: WritePrecision,
) -> Result<Model, String> {
    if let Some(built) = prebuilt(model, shape, None, precision)? {
        return Ok(built);
    }
    let _phase = model.weights().decoder_phase();
    let [vocab, hidden] = model.shape("embed_tokens.weight")?[..] else {
        return Err("词嵌入不是二维的".into());
    };
    if hidden != shape.hidden {
        return Err("词嵌入的宽度与 hidden_size 不同".into());
    }
    let head = if !tied && head.contains(head_name) {
        Head::Tensor(head.clone(), head_name.to_string())
    } else {
        Head::Tied
    };
    build_decoder(
        model,
        DecoderSpec {
            shape,
            vocab,
            max_context,
            embedding: Embedding::Tensors(model.clone(), vec!["embed_tokens.weight".into()]),
            head,
            precision,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_shape_from_hf_config() {
        let value: Value = serde_json::from_str(
            r#"{"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                "num_attention_heads": 4, "rms_norm_eps": 1e-6, "rope_theta": 1000000}"#,
        )
        .unwrap();
        let shape = DecoderShape::from_hf(&value).unwrap();
        assert_eq!((shape.kv_heads, shape.head_dim), (4, 16));
        assert_eq!(shape.rope_theta, 1e6);
    }

    #[test]
    fn embedding_tables_read_from_tensors_match_given_values() {
        use std::sync::Arc;

        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-embedding-{}", std::process::id()));
        crate::package::tests::model_directory(&dir);
        let source = crate::Source::open(&dir).unwrap();
        let shape = DecoderShape::from_hf(&source.json("config.json").unwrap()).unwrap();
        let weights = source.weights("model.safetensors").unwrap();
        let (layers, root) = (weights.scope("model"), weights.scope(""));
        let logits = |vocab: usize, embedding: Embedding| {
            let spec = DecoderSpec {
                shape: &shape,
                vocab,
                max_context: 16,
                embedding,
                head: Head::Tied,
                precision: WritePrecision::F32,
            };
            let model = Arc::new(build_decoder(&layers, spec).unwrap());
            let mut session = nncoss_llm::Session::new(model, 0).unwrap();
            session.prefill(&[1, 5, vocab as u32 - 1, 2]).unwrap();
            session.last_logits().unwrap().to_vec()
        };
        let first = root.tensor("model.embed_tokens.weight", &[16, 8]).unwrap();
        let second = root.tensor("lm_head.weight", &[16, 8]).unwrap();
        // 一张表：直接用读出的存储。
        let names = vec!["model.embed_tokens.weight".to_string()];
        assert_eq!(
            logits(16, Embedding::Tensors(root.clone(), names)),
            logits(16, Embedding::Values(first.clone()))
        );
        // 两张表按行依次拼接。
        let names = vec!["model.embed_tokens.weight".into(), "lm_head.weight".into()];
        assert_eq!(
            logits(32, Embedding::Tensors(root.clone(), names)),
            logits(32, Embedding::Values([first, second].concat()))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
