//! 把 Hugging Face 的 Llama／Qwen 结构的解码器（`layers.{i}.input_layernorm`、`self_attn.*`、
//! `mlp.*`、`norm`）逐层写成 nncoss-llm 模型，用它的 KV 缓存、INT8 与多线程推理。
//! 偏置（Qwen2）与 QK-norm（Qwen3）按张量是否存在自动识别；嵌入与输出层由调用者给出，
//! 可以是普通的词嵌入，也可以是别的表（例如语音码本的嵌入）。

use nncoss_llm::{Config, F32Layer, Model, ModelLoader, ModelWriter, RopeMode, WritePrecision};

use crate::config::{Value, f32_of, usize_of};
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

/// 输出层（vocab × hidden）的来源。
pub enum Head<'a> {
    /// 与嵌入共享。
    Tied,
    /// 给出的矩阵。
    Values(Vec<f32>),
    /// 最后才读的张量（`scope` 下的名字），避免与嵌入同时占内存。
    Tensor(Scope<'a>, String),
}

/// 要建立的解码器。
pub struct DecoderSpec<'a> {
    pub shape: &'a DecoderShape,
    /// 嵌入表的行数（输入 token 的个数），也是输出层的行数（与嵌入共享时）。
    pub vocab: usize,
    pub max_context: usize,
    /// vocab × hidden；写出后立即释放。
    pub embedding: Vec<f32>,
    pub head: Head<'a>,
    pub precision: WritePrecision,
}

/// 把写出的字节直接交给加载器，不在内存中另存整个模型文件。
struct LoaderSink<'a>(&'a mut ModelLoader);

impl std::io::Write for LoaderSink<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.write(bytes).map_err(|error| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
        })?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// 由 `scope`（含 `layers.{i}.*` 与 `norm.weight`，例如 `model`）建立模型：逐层读出、转换并
/// 直接加载，不同时持有全部层的 f32 权重，也不另存整个模型文件。
pub fn build_decoder(scope: &Scope, spec: DecoderSpec) -> Result<Model, String> {
    let shape = spec.shape;
    let first = scope.scope("layers.0");
    let qkv_bias = first.contains("self_attn.q_proj.bias");
    let qk_norm = first.contains("self_attn.q_norm.weight");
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
        qkv_bias,
        qk_norm,
        quantized: false,
        int8: false,
        int8_block: 0,
        int8_embeddings: false,
        bf16_embeddings: false,
    };
    let name = scope.prefix().to_string();
    let fail = |error: std::io::Error| format!("建立 {name} 失败：{error}");
    let mut loader = ModelLoader::new(ModelWriter::encoded_length(&config, spec.precision));
    let mut sink = LoaderSink(&mut loader);
    let mut writer =
        ModelWriter::new(&config, spec.precision, &spec.embedding, &mut sink).map_err(fail)?;
    drop(spec.embedding);
    let (hidden, inner) = (shape.hidden, shape.intermediate);
    let (q_dim, kv_dim) = (
        shape.heads * shape.head_dim,
        shape.kv_heads * shape.head_dim,
    );
    for index in 0..shape.layers {
        let layer = scope.scope(&format!("layers.{index}"));
        let read = |local: &str, dims: &[usize]| layer.tensor(local, dims);
        let bias = |local: &str, size: usize| -> Result<Option<Vec<f32>>, String> {
            qkv_bias.then(|| read(local, &[size])).transpose()
        };
        let norm = |local: &str| -> Result<Option<Vec<f32>>, String> {
            qk_norm.then(|| read(local, &[shape.head_dim])).transpose()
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
    let head = match spec.head {
        Head::Tied => None,
        Head::Values(values) => Some(values),
        Head::Tensor(scope, name) => Some(scope.tensor(&name, &[spec.vocab, shape.hidden])?),
    };
    writer.finish(&norm, head.as_deref()).map_err(fail)?;
    loader
        .finish()
        .map_err(|error| format!("加载 {name} 失败：{error}"))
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
    let embedding = model.load("embed_tokens.weight")?;
    let [vocab, hidden] = embedding.shape[..] else {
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
            embedding: embedding.data,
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
}
