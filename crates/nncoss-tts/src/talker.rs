//! talker 与多码本预测器：两个 Qwen3 解码器（INT8 或 f32），经 nncoss-nn 的 [`Decoder`] 在
//! CPU 或 GPU 上推理。
//!
//! 每一帧（80 ms）：talker 由上一帧的 16 个码的嵌入之和（加上文本侧的 tts_pad）预测第 0 个
//! 码本；预测器以 talker 的隐藏状态与第 0 个码开头，依次预测其余 15 个码本，每一步换一个
//! 输出头。talker 的提示由文本投影与控制码嵌入相加而成（与官方 `generate` 的非流式文本输入
//! 相同），因此以嵌入向量输入 Session。

use nncoss_llm::{Matrix, Sampler, SamplingConfig, WritePrecision};
use nncoss_nn::layers::{Activation, Linear};
use nncoss_nn::tensor::add;
use nncoss_nn::{
    Decoder, DecoderSession, DecoderSpec, Device, Embedding, Head, Source, Weights, build_decoder,
};

use crate::config::{GenerationDefaults, TalkerConfig};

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

/// 文本嵌入（按需从文件读行）与文本投影（两层 MLP：text_hidden → text_hidden → hidden，SiLU）。
struct TextProjection {
    weights: Weights,
    first: Linear,
    second: Linear,
}

const TEXT_EMBEDDING: &str = "talker.model.text_embedding.weight";

impl TextProjection {
    /// 每个 token 一行投影后的向量（hidden 个值）。
    fn project(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut embedded = Vec::with_capacity(tokens.len() * self.first.inputs());
        for token in tokens {
            embedded.extend(self.weights.row(TEXT_EMBEDDING, *token as usize)?);
        }
        let mut middle = self.first.forward(&embedded);
        Activation::Silu.apply(&mut middle);
        Ok(self.second.forward(&middle))
    }
}

pub struct Talker {
    config: TalkerConfig,
    talker: Decoder,
    /// 多码本预测器：词表为 15 个码本首尾相接（第 g 个码本的码 c 记为 (g−1)·2048 + c），
    /// 嵌入表就是 15 个码本嵌入拼起来，输入可以直接用 token。
    predictor: Decoder,
    /// 预测器的 15 个输出头，第 i 个预测第 i + 1 个码本。
    heads: Vec<Matrix>,
    text: TextProjection,
    /// tts_bos、tts_eos、tts_pad 三个文本特殊 token 的投影。
    tts_bos: Vec<f32>,
    tts_eos: Vec<f32>,
    tts_pad: Vec<f32>,
    device: Device,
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
        source: &Source,
        config: TalkerConfig,
        precision: WritePrecision,
    ) -> Result<Self, String> {
        let weights = source.weights("model.safetensors")?;
        let shape = &config.shape;
        let hidden = shape.hidden;
        let model = weights.scope("talker.model");
        let talker = build_decoder(
            &model,
            DecoderSpec {
                shape,
                vocab: config.vocab,
                max_context: TALKER_CONTEXT,
                embedding: Embedding::Tensors(model.clone(), vec!["codec_embedding.weight".into()]),
                head: Head::Tensor(weights.scope("talker"), "codec_head.weight".into()),
                precision,
            },
        )?;
        let groups = config.code_groups - 1;
        let code_vocab = config.code_vocab;
        let predictor_scope = weights.scope("talker.code_predictor");
        let predictor_model = predictor_scope.scope("model");
        let tables = (0..groups)
            .map(|index| format!("codec_embedding.{index}.weight"))
            .collect();
        let mut heads = Vec::with_capacity(groups);
        for index in 0..groups {
            let head = predictor_scope.tensor(
                &format!("lm_head.{index}.weight"),
                &[code_vocab, config.predictor.hidden],
            )?;
            heads.push(
                Matrix::new(code_vocab, config.predictor.hidden, &head, precision)
                    .map_err(|error| format!("预测器输出头 {index}：{error}"))?,
            );
        }
        let predictor = build_decoder(
            &predictor_model,
            DecoderSpec {
                shape: &config.predictor,
                vocab: groups * code_vocab,
                max_context: config.code_groups,
                embedding: Embedding::Tensors(predictor_model.clone(), tables),
                head: Head::Tied,
                precision,
            },
        )?;
        let wide = config.text_hidden;
        let projection = weights.scope("talker.text_projection");
        let first = Linear::load_checked(&projection, "linear_fc1", wide, wide)?;
        let second = Linear::load_checked(&projection, "linear_fc2", hidden, wide)?;
        if weights.shape(TEXT_EMBEDDING)? != [config.text_vocab, wide] {
            return Err(format!(
                "文本嵌入的形状为 {:?}，与配置不一致",
                weights.shape(TEXT_EMBEDDING)?
            ));
        }
        if first.bias().is_none() || second.bias().is_none() {
            return Err("文本投影缺少偏置".into());
        }
        let text = TextProjection {
            weights,
            first,
            second,
        };
        let specials = text.project(&[config.tts_bos, config.tts_eos, config.tts_pad])?;
        Ok(Self {
            tts_bos: specials[..hidden].to_vec(),
            tts_eos: specials[hidden..2 * hidden].to_vec(),
            tts_pad: specials[2 * hidden..].to_vec(),
            config,
            talker: Decoder::from(talker),
            predictor: Decoder::from(predictor),
            heads,
            text,
            device: Device::Cpu,
        })
    }

    /// 在 `device` 上推理（默认 CPU），talker 与预测器现在上传。
    pub fn set_device(&mut self, device: Device) {
        self.talker.prepare(&device);
        self.predictor.prepare(&device);
        self.device = device;
    }

    /// talker 或预测器 GPU 不支持时的原因（这时它在 CPU 上运行）。
    pub fn gpu_unsupported(&self) -> Option<String> {
        let talker = self.talker.gpu_unsupported(&self.device);
        let predictor = self.predictor.gpu_unsupported(&self.device);
        match (talker, predictor) {
            (None, None) => None,
            (talker, predictor) => Some(format!(
                "talker：{}；预测器：{}",
                talker.unwrap_or_else(|| "支持".into()),
                predictor.unwrap_or_else(|| "支持".into())
            )),
        }
    }

    pub fn config(&self) -> &TalkerConfig {
        &self.config
    }

    fn codec_embedding(&self, id: u32) -> Result<Vec<f32>, String> {
        let mut row = vec![0.0; self.config.shape.hidden];
        self.talker
            .model()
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

    /// talker 的会话，最多 `max_context` 个位置（0 为模型的上限）。每一步都要用隐藏状态。
    pub fn new_session(&self, max_context: usize) -> Result<DecoderSession, String> {
        let mut session = self.talker.session(&self.device, max_context)?;
        session.set_capture_hidden(true);
        Ok(session)
    }

    /// 预测器的会话：只用隐藏状态（输出头在模型之外，每一步换一个）。
    pub fn new_predictor(&self) -> Result<DecoderSession, String> {
        let mut session = self
            .predictor
            .session(&self.device, self.config.code_groups)?;
        session.set_compute_logits(false);
        session.set_capture_hidden(true);
        Ok(session)
    }

    /// 由 talker 当前的隐藏状态与第 0 个码预测其余码本，返回一帧的全部码（第 0 个在前）。
    /// `choose(码本序号, logits)` 选出该码本的码。
    pub fn predict_frame(
        &self,
        predictor: &mut DecoderSession,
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
        predictor.prefill_embeddings(&input)?;
        let mut frame = Vec::with_capacity(self.config.code_groups);
        frame.push(first);
        let mut logits = vec![0.0; vocab];
        for (index, head) in self.heads.iter().enumerate() {
            if index > 0 {
                let token = (index - 1) * vocab + frame[index] as usize;
                predictor.decode(token as u32)?;
            }
            let state = predictor.hidden_state()?;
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
                .model()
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
        // 上下文只留这次要用的（GPU 上 KV Cache 按它分配）：提示加上每帧一个位置。
        let positions = prompt.len() / config.shape.hidden;
        let needed = positions
            .saturating_add(sampling.max_frames)
            .min(self.talker.config().max_context);
        let mut session = self.new_session(needed)?;
        let mut predictor = self.new_predictor()?;
        session.prefill_embeddings(&prompt)?;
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
            let logits = session.last_logits()?;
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
            let hidden = session.hidden_state()?.to_vec();
            let frame = self.predict_frame(&mut predictor, &hidden, first, |_, logits| {
                sub_sampler.sample(logits).map_err(error)
            })?;
            codes.extend_from_slice(&frame);
            if !on_frame(&frame) {
                truncated = false;
                break;
            }
            if history.len() == sampling.max_frames {
                break;
            }
            let input = self.frame_embedding(&frame)?;
            session.decode_embedding(&input)?;
        }
        Ok(Generated { codes, truncated })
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
