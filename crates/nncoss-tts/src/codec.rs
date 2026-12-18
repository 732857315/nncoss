//! 声码器（Qwen3-TTS-Tokenizer-12Hz 的解码器）：16 个码本的码 → 24 kHz 波形。
//!
//! 结构与官方实现相同：残差向量量化还原（1 个语义码本 + 15 个声学码本）→ 因果卷积 →
//! 8 层滑动窗口（72 帧）Transformer → 2 级 ConvNeXt 上采样（×4）→ 卷积与 4 级 SnakeBeta
//! 反卷积上采样（×480），每帧 1920 个采样点。各个层都是 nncoss-nn 的通用层，这里只描述
//! 它们怎样连接；用各层的 `run` 在数组所在的设备（CPU 或 GPU）上计算。

use nncoss_nn::layers::{
    Activation, Block, BlockConfig, BlockNames, Conv1d, ConvTranspose1d, Embedding, LayerNorm,
    Linear, Mask, NormKind, Padding, RmsNorm, Rope, RopeTable, Snake,
};
use nncoss_nn::{Array, Device, Param, Scope, Source};

use crate::config::CodecConfig;

/// 官方 `chunked_decode` 的分块：每块 300 帧，带 25 帧左侧上下文。
pub const CHUNK_FRAMES: usize = 300;
pub const CONTEXT_FRAMES: usize = 25;
const LAYER_NORM_EPS: f32 = 1e-6;
const CODEBOOK_EPS: f32 = 1e-5;

/// 因果卷积（`{name}.conv`），步长 1。
fn causal_conv(scope: &Scope, name: &str, dilation: usize) -> Result<Conv1d, String> {
    Ok(Conv1d::load(scope, &format!("{name}.conv"), 1)?
        .dilation(dilation)
        .padding(Padding::Causal))
}

/// 因果转置卷积（`{name}.conv`），步长 `stride`，输出为输入的 stride 倍长。
fn causal_upsample(scope: &Scope, name: &str, stride: usize) -> Result<ConvTranspose1d, String> {
    Ok(ConvTranspose1d::load(scope, &format!("{name}.conv"))?
        .stride(stride)
        .padding(Padding::Causal))
}

/// ConvNeXt 块：深度可分离因果卷积 → LayerNorm → 线性 → GELU → 线性 → γ 缩放 → 残差。
struct ConvNeXt {
    depthwise: Conv1d,
    norm: LayerNorm,
    expand: Linear,
    project: Linear,
    gamma: Param,
}

impl ConvNeXt {
    fn load(scope: &Scope) -> Result<Self, String> {
        let channels = scope.shape("gamma")?[0];
        Ok(Self {
            depthwise: Conv1d::load(scope, "dwconv.conv", channels)?.padding(Padding::Causal),
            norm: LayerNorm::load(scope, "norm", LAYER_NORM_EPS)?,
            expand: Linear::load(scope, "pwconv1")?,
            project: Linear::load(scope, "pwconv2")?,
            gamma: scope.tensor("gamma", &[channels])?.into(),
        })
    }

    fn run(&self, x: &Array) -> Result<Array, String> {
        let hidden = self.norm.run(self.depthwise.run(x)?)?;
        let expanded = Activation::Gelu.run(self.expand.run(&hidden)?)?;
        let update = self.project.run(&expanded)?;
        x.clone().add_scaled(&update, &self.gamma)
    }
}

/// 滑动窗口 Transformer：输入投影 → Pre-norm 块（RMSNorm、RoPE、层缩放）→ RMSNorm → 输出投影。
struct Transformer {
    input: Linear,
    blocks: Vec<Block>,
    norm: RmsNorm,
    output: Linear,
    /// 按默认分块上限预计算并复用 RoPE 表，避免每块在 CPU 上重算并在 GPU 上重复上传。
    rope: RopeTable,
    head_dim: usize,
    theta: f32,
    window: usize,
}

impl Transformer {
    fn load(scope: &Scope, config: &CodecConfig) -> Result<Self, String> {
        let block = BlockConfig {
            norm: NormKind::Rms,
            norm_eps: config.norm_eps,
            heads: config.heads,
            kv_heads: config.heads,
            activation: Activation::Silu,
        };
        let names = BlockNames::llama();
        let blocks = (0..config.layers)
            .map(|index| Block::load(&scope.scope(&format!("layers.{index}")), &names, &block))
            .collect::<Result<_, _>>()?;
        let rope = RopeTable::new(
            CHUNK_FRAMES + CONTEXT_FRAMES,
            config.head_dim,
            config.rope_theta,
            Rope::HalfSplit,
        );
        Ok(Self {
            input: Linear::load(scope, "input_proj")?,
            blocks,
            norm: RmsNorm::load(scope, "norm", config.norm_eps)?,
            output: Linear::load(scope, "output_proj")?,
            rope,
            head_dim: config.head_dim,
            theta: config.rope_theta,
            window: config.sliding_window,
        })
    }

    fn run(&self, x: &Array) -> Result<Array, String> {
        let mut state = self.input.run(x)?;
        let frames = state.len() / self.norm.width();
        let extended;
        let rope = if frames <= self.rope.positions() {
            &self.rope
        } else {
            extended = RopeTable::new(frames, self.head_dim, self.theta, Rope::HalfSplit);
            &extended
        };
        let mask = Mask::SlidingWindow(self.window);
        for block in &self.blocks {
            state = block.run(state, &mask, Some(rope))?;
        }
        self.output.run(&self.norm.run(state)?)
    }
}

/// 残差单元：Snake → 膨胀因果卷积（核长 7）→ Snake → 1×1 卷积 → 残差。
struct ResidualUnit {
    first: Snake,
    dilated: Conv1d,
    second: Snake,
    pointwise: Conv1d,
}

impl ResidualUnit {
    fn load(scope: &Scope, dilation: usize) -> Result<Self, String> {
        Ok(Self {
            first: Snake::load(scope, "act1", true)?,
            dilated: causal_conv(scope, "conv1", dilation)?,
            second: Snake::load(scope, "act2", true)?,
            pointwise: causal_conv(scope, "conv2", 1)?,
        })
    }

    fn run(&self, x: &Array) -> Result<Array, String> {
        let hidden = self.dilated.run(&self.first.run(x)?)?;
        self.pointwise.run(&self.second.run(&hidden)?)?.add(x)
    }
}

/// 上采样块：Snake → 因果转置卷积 → 3 个残差单元（膨胀 1、3、9）。
struct UpsampleBlock {
    snake: Snake,
    upsample: ConvTranspose1d,
    units: Vec<ResidualUnit>,
}

pub struct SpeechDecoder {
    config: CodecConfig,
    semantic: Embedding,
    acoustic: Vec<Embedding>,
    semantic_projection: Linear,
    acoustic_projection: Linear,
    pre_conv: Conv1d,
    transformer: Transformer,
    upsample: Vec<(ConvTranspose1d, ConvNeXt)>,
    first_conv: Conv1d,
    blocks: Vec<UpsampleBlock>,
    last_snake: Snake,
    last_conv: Conv1d,
    device: Device,
}

impl SpeechDecoder {
    /// 由模型中的 `folder`（例如 speech_tokenizer）下的 config.json 与 model.safetensors 加载。
    pub fn load(source: &Source, folder: &str) -> Result<Self, String> {
        let config = CodecConfig::load(source, folder)?;
        let weights = source.weights(&format!("{folder}/model.safetensors"))?;
        let decoder = weights.scope("decoder");
        let quantizer = decoder.scope("quantizer");
        let codebook = |name: &str| Embedding::load_ema_codebook(&quantizer, name, CODEBOOK_EPS);
        let semantic = codebook("rvq_first.vq.layers.0._codebook")?;
        let acoustic = (0..config.quantizers - 1)
            .map(|index| codebook(&format!("rvq_rest.vq.layers.{index}._codebook")))
            .collect::<Result<Vec<_>, _>>()?;
        if std::iter::once(&semantic)
            .chain(&acoustic)
            .any(|table| table.count() != config.codebook_size)
        {
            return Err("码本大小与配置不一致".into());
        }
        let upsample = config
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(index, factor)| {
                let stage = decoder.scope(&format!("upsample.{index}"));
                Ok((
                    causal_upsample(&stage, "0", *factor)?,
                    ConvNeXt::load(&stage.scope("1"))?,
                ))
            })
            .collect::<Result<_, String>>()?;
        let layers = decoder.scope("decoder");
        let blocks = config
            .upsample_rates
            .iter()
            .enumerate()
            .map(|(index, rate)| {
                let block = layers.scope(&format!("{}.block", index + 1));
                let units = [1, 3, 9]
                    .iter()
                    .enumerate()
                    .map(|(unit, dilation)| {
                        ResidualUnit::load(&block.scope(&(unit + 2).to_string()), *dilation)
                    })
                    .collect::<Result<_, String>>()?;
                Ok(UpsampleBlock {
                    snake: Snake::load(&block, "0", true)?,
                    upsample: causal_upsample(&block, "1", *rate)?,
                    units,
                })
            })
            .collect::<Result<_, String>>()?;
        let tail = config.upsample_rates.len() + 1;
        let decoder_model = Self {
            semantic,
            acoustic,
            semantic_projection: Linear::load(&quantizer, "rvq_first.output_proj")?,
            acoustic_projection: Linear::load(&quantizer, "rvq_rest.output_proj")?,
            pre_conv: causal_conv(&decoder, "pre_conv", 1)?,
            transformer: Transformer::load(&decoder.scope("pre_transformer"), &config)?,
            upsample,
            first_conv: causal_conv(&layers, "0", 1)?,
            blocks,
            last_snake: Snake::load(&layers, &tail.to_string(), true)?,
            last_conv: causal_conv(&layers, &(tail + 1).to_string(), 1)?,
            config,
            device: Device::Cpu,
        };
        if decoder_model.last_conv.outputs() != 1 {
            return Err("声码器的最后一层应输出单声道".into());
        }
        Ok(decoder_model)
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// 在 `device` 上计算（默认 CPU）。权重在第一次用到时上传。
    pub fn set_device(&mut self, device: Device) {
        self.device = device;
    }

    /// 每帧的采样点数。
    pub fn samples_per_frame(&self) -> usize {
        self.config.upsample
    }

    pub fn quantizers(&self) -> usize {
        self.config.quantizers
    }

    /// 与官方 `chunked_decode` 相同：每块 300 帧、带 25 帧左侧上下文。`codes` 按帧排列，
    /// 每帧 quantizers 个码。返回 frames × samples_per_frame 个采样点，范围 [−1, 1]。
    pub fn decode(&self, codes: &[u32]) -> Result<Vec<f32>, String> {
        self.decode_chunked(codes, CHUNK_FRAMES, CONTEXT_FRAMES)
    }

    /// 分块解码：每块 `chunk` 帧，前面带最多 `context` 帧已解码过的帧作为上下文。
    pub fn decode_chunked(
        &self,
        codes: &[u32],
        chunk: usize,
        context: usize,
    ) -> Result<Vec<f32>, String> {
        let groups = self.config.quantizers;
        if !codes.len().is_multiple_of(groups) {
            return Err(format!("码的个数必须是 {groups} 的倍数"));
        }
        if chunk == 0 {
            return Err("分块帧数必须为正".into());
        }
        let frames = codes.len() / groups;
        let mut samples = Vec::with_capacity(frames * self.config.upsample);
        let mut start = 0;
        while start < frames {
            let end = (start + chunk).min(frames);
            samples.extend(self.decode_window(codes, start, end, context)?);
            start = end;
        }
        Ok(samples)
    }

    /// 解码第 [start, end) 帧，前面带最多 `context` 帧上下文（官方的条件：start 大于 context
    /// 时才带满 context 帧，否则从第 0 帧开始）。只返回 [start, end) 的采样点。
    pub fn decode_window(
        &self,
        codes: &[u32],
        start: usize,
        end: usize,
        context: usize,
    ) -> Result<Vec<f32>, String> {
        let groups = self.config.quantizers;
        let context = if start > context { context } else { start };
        let window = &codes[(start - context) * groups..end * groups];
        let wave = self.forward(window)?;
        Ok(wave[context * self.config.upsample..].to_vec())
    }

    fn forward(&self, codes: &[u32]) -> Result<Vec<f32>, String> {
        let groups = self.config.quantizers;
        let half = self.semantic.dim();
        let frames = codes.len() / groups;
        // 残差向量量化：语义码本一行；声学码本各取一行相加。
        let mut semantic = Vec::with_capacity(frames * half);
        let mut acoustic = vec![0.0; frames * half];
        for (frame, codes) in codes.chunks_exact(groups).enumerate() {
            semantic.extend_from_slice(self.semantic.row(codes[0])?);
            let target = &mut acoustic[frame * half..(frame + 1) * half];
            for (table, code) in self.acoustic.iter().zip(&codes[1..]) {
                table.add_row(*code, target)?;
            }
        }
        let device = &self.device;
        let semantic = self.semantic_projection.run(&device.array(semantic)?)?;
        let acoustic = self.acoustic_projection.run(&device.array(acoustic)?)?;
        let hidden = self.pre_conv.run(&semantic.add(&acoustic)?)?;
        let mut hidden = self.transformer.run(&hidden)?;
        for (upsample, block) in &self.upsample {
            hidden = block.run(&upsample.run(&hidden)?)?;
        }
        let mut wave = self.first_conv.run(&hidden)?;
        for block in &self.blocks {
            wave = block.upsample.run(&block.snake.run(&wave)?)?;
            for unit in &block.units {
                wave = unit.run(&wave)?;
            }
        }
        let wave = self.last_conv.run(&self.last_snake.run(&wave)?)?;
        wave.clamp(-1.0, 1.0)?.into_vec()
    }
}
