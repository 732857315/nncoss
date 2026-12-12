//! 音频编码器（与官方 Qwen3-ASR 相同的结构，各层都是 nncoss-nn 的通用层）：
//!
//! 1. 梅尔特征按 2·n_window（100）帧切块，每块经三次 3×3、步长 2 的二维卷积（GELU），
//!    时间与频率各缩小 8 倍；多于一块时最后一块补零到整块（与官方的批处理相同）。
//! 2. 每个时间步把 [频率][通道] 展平后线性投影到 d_model，加上块内从 0 开始的正弦位置编码，
//!    去掉补零部分对应的位置。
//! 3. 18 层 Pre-norm Transformer（LayerNorm、带偏置的多头注意力、GELU 的 MLP），注意力在
//!    n_window_infer 帧（8 块、104 个位置）的窗口内进行。
//! 4. LayerNorm → 线性 → GELU → 线性，输出文本解码器的宽度。

use rayon::prelude::*;

use nncoss_nn::layers::{
    Activation, Block, BlockConfig, BlockNames, Conv2d, LayerNorm, Linear, Mask, NormKind,
    sinusoids,
};

use nncoss_nn::{Array, Device, Param, Scope};

use crate::config::{EncoderConfig, chunk_positions};

/// PyTorch nn.LayerNorm 的默认 eps。
const LAYER_NORM_EPS: f32 = 1e-5;
const MAX_TIMESCALE: f64 = 10_000.0;

pub struct AudioEncoder {
    config: EncoderConfig,
    /// 三层卷积，激活为 [时间][频率][通道]（交换过 PyTorch 的两个空间轴）。
    convs: [Conv2d; 3],
    /// 输入按 [频率][通道] 排列（加载时重排了 PyTorch 的 [通道][频率]）。
    conv_out: Linear,
    /// 块内正弦位置编码（以 Param 缓存在 GPU 上，避免每块重新上传）。
    positions: Param,
    blocks: Vec<Block>,
    ln_post: LayerNorm,
    proj1: Linear,
    proj2: Linear,
}

impl AudioEncoder {
    pub fn load(scope: &Scope, config: &EncoderConfig) -> Result<Self, String> {
        let conv = |name: &str| -> Result<Conv2d, String> {
            Ok(Conv2d::load(scope, name)?
                .stride((2, 2))
                .padding((1, 1))
                .swap_axes())
        };
        let convs = [conv("conv2d1")?, conv("conv2d2")?, conv("conv2d3")?];
        let channels = convs[2].outputs();
        let frequencies = chunk_positions(config.mels);
        let mut conv_out = Linear::load(scope, "conv_out")?;
        if conv_out.inputs() != channels * frequencies {
            return Err("conv_out 的输入宽度与卷积的输出不符".into());
        }
        // PyTorch 的第 c·F + f 个输入在这里是第 f·C + c 个。
        let order: Vec<usize> = (0..frequencies * channels)
            .map(|index| (index % channels) * frequencies + index / channels)
            .collect();
        conv_out.permute_inputs(&order)?;
        let block = BlockConfig {
            norm: NormKind::Layer,
            norm_eps: LAYER_NORM_EPS,
            heads: config.heads,
            kv_heads: config.heads,
            activation: config.activation,
        };
        let names = BlockNames::whisper();
        let blocks = (0..config.layers)
            .map(|index| Block::load(&scope.scope(&format!("layers.{index}")), &names, &block))
            .collect::<Result<_, _>>()?;
        let encoder = Self {
            positions: Param::from(sinusoids(
                config.max_positions,
                config.hidden,
                MAX_TIMESCALE,
            )),
            convs,
            conv_out,
            blocks,
            ln_post: LayerNorm::load(scope, "ln_post", LAYER_NORM_EPS)?,
            proj1: Linear::load(scope, "proj1")?,
            proj2: Linear::load(scope, "proj2")?,
            config: config.clone(),
        };
        if encoder.conv_out.outputs() != config.hidden || encoder.proj2.outputs() != config.output {
            return Err("音频编码器的投影宽度与配置不符".into());
        }
        Ok(encoder)
    }

    pub fn output_width(&self) -> usize {
        self.config.output
    }

    /// 一块梅尔特征（`frames`×mels，补零后的长度为 `padded`）→ 卷积与投影后的位置（只保留
    /// 有效的部分），已加位置编码。
    fn embed_chunk(
        &self,
        mel: &[f32],
        frames: usize,
        padded: usize,
        device: &Device,
    ) -> Result<Array, String> {
        let (mels, hidden) = (self.config.mels, self.config.hidden);
        let mut padded_mel = vec![0.0; padded * mels];
        padded_mel[..frames * mels].copy_from_slice(&mel[..frames * mels]);
        let mut x = device.array(padded_mel)?;
        let (mut height, mut width) = (padded, mels);
        for conv in &self.convs {
            let (out, h, w) = conv.run(&x, height, width)?;
            x = Activation::Gelu.run(out)?;
            (height, width) = (h, w);
        }
        let valid = chunk_positions(frames) * hidden;
        let positions = self.positions.prefix_on(device, valid)?;
        self.conv_out.run(&x)?.truncate(valid)?.add(&positions)
    }

    /// 梅尔特征（[帧][mels]）→ 文本解码器的输入嵌入（[位置][output]），在 `device` 上计算。
    pub fn forward(&self, mel: &[f32], device: &Device) -> Result<Vec<f32>, String> {
        let mels = self.config.mels;
        let frames = mel.len() / mels;
        if frames == 0 {
            return Err("音频太短".into());
        }
        let chunk = 2 * self.config.n_window;
        let starts: Vec<usize> = (0..frames).step_by(chunk).collect();
        // 只有一块时不补零；多于一块时每块都补到 chunk 帧。
        let padded = if starts.len() == 1 { frames } else { chunk };
        if chunk_positions(padded) > self.config.max_positions {
            return Err("梅尔块超出位置编码的长度".into());
        }
        // CPU 上跨块并行加速；GPU 上复用单一计算队列，顺序提交避免队列锁竞争。
        let embed = |&start: &usize| {
            let length = chunk.min(frames - start);
            let mel = &mel[start * mels..(start + length) * mels];
            self.embed_chunk(mel, length, padded, device)
        };
        let pieces: Vec<Array> = if device.is_gpu() {
            starts.iter().map(embed).collect::<Result<_, _>>()?
        } else {
            starts.par_iter().map(embed).collect::<Result<_, _>>()?
        };
        let mut state = Array::concat(&pieces)?;
        drop(pieces);
        let positions = state.len() / self.config.hidden;
        // 注意力窗口：每 n_window_infer 帧（按块的输出长度换算）一个窗口。
        let window = chunk_positions(padded) * (self.config.n_window_infer / chunk);
        let mut windows = vec![window; positions / window];
        if positions % window != 0 {
            windows.push(positions % window);
        }
        let mask = Mask::Blocks(windows);
        for block in &self.blocks {
            state = block.run(state, &mask, None)?;
        }
        let state = self.ln_post.run(state)?;
        let hidden = self.config.activation.run(self.proj1.run(&state)?)?;
        self.proj2.run(&hidden)?.into_vec()
    }
}
