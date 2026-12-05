//! talker 与多码本预测器：两个 Qwen3 解码器，用 nncoss-llm 的 CPU 推理（INT8 或 f32）。
//!
//! 每一帧（80 ms）：talker 由上一帧的 16 个码的嵌入之和（加上文本侧的 tts_pad）预测第 0 个
//! 码本；预测器以 talker 的隐藏状态与第 0 个码开头，依次预测其余 15 个码本，每一步换一个
//! 输出头。talker 的提示由文本投影与控制码嵌入相加而成（与官方 `generate` 的非流式文本输入
//! 相同），因此以嵌入向量输入 Session。

use std::path::Path;
use std::sync::Arc;

use nncoss_llm::{
    Config, F32Layer, Matrix, Model, ModelWriter, RopeMode, Sampler, SamplingConfig, Session,
    WritePrecision,
};
use nncoss_train::gemm::{Matrix as GemmMatrix, gemm};

use crate::config::{DecoderShape, GenerationDefaults, TalkerConfig};
use crate::safetensors::SafeTensors;

/// talker 的上下文上限（位置数）：提示加上生成的帧数。
const TALKER_CONTEXT: usize = 32_768;

/// 生成的采样参数；温度为 0 时取最大值（贪心）。
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// 对已生成的第 0 码本的码施加的重复惩罚（1 为不惩罚）。
    pub repetition_penalty: f32,
    pub sub_temperature: f32,
    pub sub_top_k: usize,
    pub sub_top_p: f32,
    /// 最多生成的帧数（每帧 80 ms）。
    pub max_frames: usize,
    pub seed: u64,
}

impl Sampling {
    pub fn from_defaults(defaults: &GenerationDefaults) -> Self {
        Self {
            temperature: defaults.temperature,
            top_k: defaults.top_k,
            top_p: defaults.top_p,
            repetition_penalty: defaults.repetition_penalty,
            sub_temperature: defaults.sub_temperature,
            sub_top_k: defaults.sub_top_k,
            sub_top_p: defaults.sub_top_p,
            max_frames: defaults.max_new_tokens,
            seed: 0,
        }
    }

    /// 全部贪心（用于与参考实现对拍）。
    pub fn greedy(max_frames: usize) -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.05,
            sub_temperature: 0.0,
            sub_top_k: 0,
            sub_top_p: 1.0,
            max_frames,
            seed: 0,
        }
    }
}

/// 一个 Qwen3 解码器层的张量名前缀，例如 `talker.model.layers.3`。
fn read_layer(
    file: &SafeTensors,
    prefix: &str,
    shape: &DecoderShape,
) -> Result<[Vec<f32>; 11], String> {
    let (hidden, inner) = (shape.hidden, shape.intermediate);
    let (q_dim, kv_dim) = (
        shape.heads * shape.head_dim,
        shape.kv_heads * shape.head_dim,
    );
    let read = |name: &str, dims: &[usize]| file.tensor(&format!("{prefix}.{name}.weight"), dims);
    Ok([
        read("input_layernorm", &[hidden])?,
        read("self_attn.q_proj", &[q_dim, hidden])?,
        read("self_attn.k_proj", &[kv_dim, hidden])?,
        read("self_attn.v_proj", &[kv_dim, hidden])?,
        read("self_attn.q_norm", &[shape.head_dim])?,
        read("self_attn.k_norm", &[shape.head_dim])?,
        read("self_attn.o_proj", &[hidden, q_dim])?,
        read("post_attention_layernorm", &[hidden])?,
        read("mlp.gate_proj", &[inner, hidden])?,
        read("mlp.up_proj", &[inner, hidden])?,
        read("mlp.down_proj", &[hidden, inner])?,
    ])
}

/// 把 safetensors 中的 Qwen3 解码器逐层写成 nncoss-llm 模型（不同时持有全部层的 f32 权重）。
#[allow(clippy::too_many_arguments)]
fn build_decoder(
    file: &SafeTensors,
    prefix: &str,
    shape: &DecoderShape,
    vocab: usize,
    max_context: usize,
    embedding: &[f32],
    head: Option<&[f32]>,
    precision: WritePrecision,
) -> Result<Model, String> {
    let config = Config {
        vocab_size: vocab,
        hidden_size: shape.hidden,
        intermediate_size: shape.intermediate,
        layer_count: shape.layers,
        head_count: shape.heads,
        kv_head_count: shape.kv_heads,
        head_dim: shape.head_dim,
        max_context,
        norm_eps: shape.norm_eps,
        rope_theta: shape.rope_theta,
        // HF 的 rotate_half：前一半与后一半配对。talker 的多模态 RoPE 在三个位置相同时与之等价。
        rope_mode: RopeMode::HalfSplit,
        tied_embeddings: head.is_none(),
        qkv_bias: false,
        qk_norm: true,
        quantized: false,
        int8: false,
        int8_block: 0,
        int8_embeddings: false,
        bf16_embeddings: false,
    };
    let fail = |error: std::io::Error| format!("建立 {prefix} 失败：{error}");
    let mut bytes = Vec::new();
    let mut writer = ModelWriter::new(&config, precision, embedding, &mut bytes).map_err(fail)?;
    for index in 0..shape.layers {
        let [
            attn_norm,
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            ffn_norm,
            gate,
            up,
            down,
        ] = read_layer(file, &format!("{prefix}.layers.{index}"), shape)?;
        writer
            .layer(&F32Layer {
                attn_norm: &attn_norm,
                q: &q,
                k: &k,
                v: &v,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(&q_norm),
                k_norm: Some(&k_norm),
                o: &o,
                ffn_norm: &ffn_norm,
                gate: &gate,
                up: &up,
                down: &down,
            })
            .map_err(fail)?;
    }
    let norm = file.tensor(&format!("{prefix}.norm.weight"), &[shape.hidden])?;
    writer.finish(&norm, head).map_err(fail)?;
    Model::from_bytes(&bytes).map_err(|error| format!("加载 {prefix} 失败：{error}"))
}

/// 文本嵌入（按需从文件读行）与文本投影（两层 MLP：text_hidden → text_hidden → hidden）。
struct TextProjection {
    file: SafeTensors,
    first: Vec<f32>,
    first_bias: Vec<f32>,
    second: Vec<f32>,
    second_bias: Vec<f32>,
    text_hidden: usize,
    hidden: usize,
}

impl TextProjection {
    /// 每个 token 一行投影后的向量（hidden 个值）。
    fn project(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (wide, hidden) = (self.text_hidden, self.hidden);
        let mut embedded = Vec::with_capacity(tokens.len() * wide);
        for token in tokens {
            embedded.extend(
                self.file
                    .row("talker.model.text_embedding.weight", *token as usize)?,
            );
        }
        let rows = tokens.len();
        let mut middle = vec![0.0; rows * wide];
        for row in middle.chunks_exact_mut(wide) {
            row.copy_from_slice(&self.first_bias);
        }
        gemm(
            rows,
            wide,
            wide,
            GemmMatrix::rows(&embedded, wide),
            GemmMatrix::transposed(&self.first, wide),
            &mut middle,
            wide,
            true,
        );
        for value in &mut middle {
            *value /= 1.0 + (-*value).exp();
        }
        let mut out = vec![0.0; rows * hidden];
        for row in out.chunks_exact_mut(hidden) {
            row.copy_from_slice(&self.second_bias);
        }
        gemm(
            rows,
            hidden,
            wide,
            GemmMatrix::rows(&middle, wide),
            GemmMatrix::transposed(&self.second, wide),
            &mut out,
            hidden,
            true,
        );
        Ok(out)
    }
}

pub struct Talker {
    config: TalkerConfig,
    talker: Arc<Model>,
    /// 多码本预测器：词表为 15 个码本首尾相接（第 g 个码本的码 c 记为 (g−1)·2048 + c），
    /// 嵌入表就是 15 个码本嵌入拼起来，输入可以直接用 token。
    predictor: Arc<Model>,
    /// 预测器的 15 个输出头，第 i 个预测第 i + 1 个码本。
    heads: Vec<Matrix>,
    text: TextProjection,
    /// tts_bos、tts_eos、tts_pad 三个文本特殊 token 的投影。
    tts_bos: Vec<f32>,
    tts_eos: Vec<f32>,
    tts_pad: Vec<f32>,
}

/// 一句话的生成结果。
pub struct Generated {
    /// 按帧排列，每帧 code_groups 个码。
    pub codes: Vec<u32>,
    /// 是否因达到帧数上限而截断（没有生成结束符）。
    pub truncated: bool,
}

impl Talker {
    pub fn load(
        dir: &Path,
        config: TalkerConfig,
        precision: WritePrecision,
    ) -> Result<Self, String> {
        let file = SafeTensors::open(&dir.join("model.safetensors"))?;
        let shape = &config.shape;
        let hidden = shape.hidden;
        let codec_embedding = file.tensor(
            "talker.model.codec_embedding.weight",
            &[config.vocab, hidden],
        )?;
        let codec_head = file.tensor("talker.codec_head.weight", &[config.vocab, hidden])?;
        let talker = build_decoder(
            &file,
            "talker.model",
            shape,
            config.vocab,
            TALKER_CONTEXT,
            &codec_embedding,
            Some(&codec_head),
            precision,
        )?;
        drop((codec_embedding, codec_head));
        let groups = config.code_groups - 1;
        let code_vocab = config.code_vocab;
        let mut embeddings = Vec::with_capacity(groups * code_vocab * hidden);
        let mut heads = Vec::with_capacity(groups);
        for index in 0..groups {
            embeddings.extend(file.tensor(
                &format!("talker.code_predictor.model.codec_embedding.{index}.weight"),
                &[code_vocab, hidden],
            )?);
            let head = file.tensor(
                &format!("talker.code_predictor.lm_head.{index}.weight"),
                &[code_vocab, config.predictor.hidden],
            )?;
            heads.push(
                Matrix::new(code_vocab, config.predictor.hidden, &head, precision)
                    .map_err(|error| format!("预测器输出头 {index}：{error}"))?,
            );
        }
        let predictor = build_decoder(
            &file,
            "talker.code_predictor.model",
            &config.predictor,
            groups * code_vocab,
            config.code_groups,
            &embeddings,
            None,
            precision,
        )?;
        drop(embeddings);
        let wide = config.text_hidden;
        let text = TextProjection {
            first: file.tensor("talker.text_projection.linear_fc1.weight", &[wide, wide])?,
            first_bias: file.tensor("talker.text_projection.linear_fc1.bias", &[wide])?,
            second: file.tensor("talker.text_projection.linear_fc2.weight", &[hidden, wide])?,
            second_bias: file.tensor("talker.text_projection.linear_fc2.bias", &[hidden])?,
            text_hidden: wide,
            hidden,
            file,
        };
        let info = text.file.info("talker.model.text_embedding.weight")?;
        if info.shape != [config.text_vocab, wide] {
            return Err(format!("文本嵌入的形状为 {:?}，与配置不一致", info.shape));
        }
        let specials = text.project(&[config.tts_bos, config.tts_eos, config.tts_pad])?;
        Ok(Self {
            tts_bos: specials[..hidden].to_vec(),
            tts_eos: specials[hidden..2 * hidden].to_vec(),
            tts_pad: specials[2 * hidden..].to_vec(),
            config,
            talker: Arc::new(talker),
            predictor: Arc::new(predictor),
            heads,
            text,
        })
    }

    pub fn config(&self) -> &TalkerConfig {
        &self.config
    }

    fn codec_embedding(&self, id: u32) -> Result<Vec<f32>, String> {
        let mut row = vec![0.0; self.config.shape.hidden];
        self.talker
            .embedding_into(id, &mut row)
            .map_err(|error| error.to_string())?;
        Ok(row)
    }

    /// 由说话人与语言选出控制码（官方 `generate` 的 codec_prefill_list + 说话人 + pad、bos）。
    /// talker 的提示（每个位置 hidden 个值）。`tokens` 是
    /// `<|im_start|>assistant\n{文本}<|im_end|>\n<|im_start|>assistant\n` 的分词结果。
    pub fn prompt(
        &self,
        tokens: &[u32],
        speaker: Option<&str>,
        language: &str,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.config.shape.hidden;
        if tokens.len() < 9 {
            return Err("要朗读的文本为空".into());
        }
        let codes = self.config.voice_codes(speaker, language)?;
        let mut prompt = self.text.project(&tokens[..3])?;
        // 控制码（除最后的 bos）各加上文本侧的 tts_pad，最后一个加 tts_bos。
        let controls = codes.len() - 1;
        for (index, code) in codes[..controls].iter().enumerate() {
            let mut row = self.codec_embedding(*code)?;
            let text = if index + 1 == controls {
                &self.tts_bos
            } else {
                &self.tts_pad
            };
            add(&mut row, text);
            prompt.extend(row);
        }
        // 全部文本 token 与 tts_eos，各加上 codec_pad；最后是 tts_pad + codec_bos。
        let pad = self.codec_embedding(self.config.codec_pad)?;
        let text = &tokens[3..tokens.len() - 5];
        let projected = self.text.project(text)?;
        for row in projected.chunks_exact(hidden).chain([&self.tts_eos[..]]) {
            let mut row = row.to_vec();
            add(&mut row, &pad);
            prompt.extend(row);
        }
        let mut last = self.codec_embedding(self.config.codec_bos)?;
        add(&mut last, &self.tts_pad);
        prompt.extend(last);
        Ok(prompt)
    }

    pub fn new_session(&self) -> Result<Session, String> {
        Session::new(self.talker.clone(), 0).map_err(|error| error.to_string())
    }

    pub fn new_predictor(&self) -> Result<Session, String> {
        let mut session =
            Session::new(self.predictor.clone(), 0).map_err(|error| error.to_string())?;
        session.set_compute_logits(false);
        Ok(session)
    }

    /// 由 talker 当前的隐藏状态与第 0 个码预测其余码本，返回一帧的全部码（第 0 个在前）。
    /// `choose(码本序号, logits)` 选出该码本的码。
    pub fn predict_frame(
        &self,
        predictor: &mut Session,
        talker_hidden: &[f32],
        first: u32,
        mut choose: impl FnMut(usize, &[f32]) -> Result<u32, String>,
    ) -> Result<Vec<u32>, String> {
        let hidden = self.config.shape.hidden;
        let vocab = self.config.code_vocab;
        let error = |error: nncoss_llm::Error| error.to_string();
        predictor.reset();
        let mut input = Vec::with_capacity(2 * hidden);
        input.extend_from_slice(talker_hidden);
        input.extend(self.codec_embedding(first)?);
        predictor.prefill_embeddings(&input).map_err(error)?;
        let mut frame = Vec::with_capacity(self.config.code_groups);
        frame.push(first);
        let mut logits = vec![0.0; vocab];
        for (index, head) in self.heads.iter().enumerate() {
            if index > 0 {
                let token = (index - 1) * vocab + frame[index] as usize;
                predictor.decode(token as u32).map_err(error)?;
            }
            let state = predictor.hidden_state().map_err(error)?;
            head.multiply(state, None, &mut logits).map_err(error)?;
            frame.push(choose(index + 1, &logits)?);
        }
        Ok(frame)
    }

    /// talker 下一步的输入：一帧 16 个码的嵌入之和，加上文本侧的 tts_pad。
    pub fn frame_embedding(&self, frame: &[u32]) -> Result<Vec<f32>, String> {
        let hidden = self.config.shape.hidden;
        let vocab = self.config.code_vocab;
        let mut sum = self.codec_embedding(frame[0])?;
        let mut row = vec![0.0; hidden];
        for (index, code) in frame[1..].iter().enumerate() {
            self.predictor
                .embedding_into((index * vocab) as u32 + code, &mut row)
                .map_err(|error| error.to_string())?;
            add(&mut sum, &row);
        }
        add(&mut sum, &self.tts_pad);
        Ok(sum)
    }

    /// 生成整句的码。`on_frame` 每得到一帧调用一次，返回 false 时停止。
    pub fn generate(
        &self,
        tokens: &[u32],
        speaker: Option<&str>,
        language: &str,
        sampling: &Sampling,
        mut on_frame: impl FnMut(&[u32]) -> bool,
    ) -> Result<Generated, String> {
        let config = &self.config;
        let error = |error: nncoss_llm::Error| error.to_string();
        let prompt = self.prompt(tokens, speaker, language)?;
        let mut session = self.new_session()?;
        let mut predictor = self.new_predictor()?;
        session.prefill_embeddings(&prompt).map_err(error)?;
        let mut first_sampler = Sampler::new(
            SamplingConfig {
                temperature: sampling.temperature,
                top_k: sampling.top_k,
                top_p: sampling.top_p,
            },
            sampling.seed,
        )
        .map_err(error)?;
        let mut sub_sampler = Sampler::new(
            SamplingConfig {
                temperature: sampling.sub_temperature,
                top_k: sampling.sub_top_k,
                top_p: sampling.sub_top_p,
            },
            sampling.seed ^ 0x9e37_79b9_7f4a_7c15,
        )
        .map_err(error)?;
        let mut history: Vec<u32> = Vec::new();
        let mut codes = Vec::new();
        let mut truncated = true;
        let mut candidates = Vec::with_capacity(config.code_vocab + 1);
        while history.len() < sampling.max_frames {
            let logits = session.last_logits().map_err(error)?;
            let first = choose_first(
                logits,
                config,
                &history,
                sampling.repetition_penalty,
                &mut first_sampler,
                &mut candidates,
            )?;
            if first == config.codec_eos {
                truncated = false;
                break;
            }
            history.push(first);
            let hidden = session.hidden_state().map_err(error)?.to_vec();
            let frame = self.predict_frame(&mut predictor, &hidden, first, |_, logits| {
                sub_sampler.sample(logits).map_err(error)
            })?;
            codes.extend_from_slice(&frame);
            if !on_frame(&frame) {
                truncated = false;
                break;
            }
            let input = self.frame_embedding(&frame)?;
            session.decode_embedding(&input).map_err(error)?;
        }
        Ok(Generated { codes, truncated })
    }
}

fn add(target: &mut [f32], source: &[f32]) {
    for (target, source) in target.iter_mut().zip(source) {
        *target += source;
    }
}

/// 选第 0 个码本的码，与官方 `generate` 的 logits 处理相同：对已生成的码施加重复惩罚，
/// 屏蔽码本之外的控制符（只留结束符），前 2 帧不许结束，再按温度、top-k、top-p 采样。
fn choose_first(
    logits: &[f32],
    config: &TalkerConfig,
    history: &[u32],
    penalty: f32,
    sampler: &mut Sampler,
    candidates: &mut Vec<f32>,
) -> Result<u32, String> {
    const MIN_FRAMES: usize = 2;
    let codes = config.code_vocab;
    candidates.clear();
    candidates.extend_from_slice(&logits[..codes]);
    let allow_end = history.len() >= MIN_FRAMES;
    if allow_end {
        candidates.push(logits[config.codec_eos as usize]);
    }
    if penalty != 1.0 {
        let mut seen = vec![false; codes];
        for code in history {
            if let Some(flag) = seen.get_mut(*code as usize) {
                if !*flag {
                    *flag = true;
                    let value = &mut candidates[*code as usize];
                    *value = if *value < 0.0 {
                        *value * penalty
                    } else {
                        *value / penalty
                    };
                }
            }
        }
    }
    let index = sampler
        .sample(candidates)
        .map_err(|error| error.to_string())? as usize;
    Ok(if index == codes {
        config.codec_eos
    } else {
        index as u32
    })
}
