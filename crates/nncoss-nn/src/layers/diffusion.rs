//! 通用扩散与流匹配（Diffusion / Flow-Matching / DiT）基础部件。
//!
//! 统一支撑现代图像与视频生成模型（如 Z-Image / S3-DiT、Qwen-Image、Flux、SD3 与 Wan/H3），
//! 全部构建于 `nncoss-nn` 通用层之上（[`Linear`]、[`Conv2d`]、[`GroupNorm`]、[`LayerNorm`]、
//! [`Attention`]、[`Activation`]、[`Upsample2d`]），一次编写即可在 CPU、GPU 与 WASM 上运行：
//!
//! - [`FlowMatchEulerScheduler`]：整流流（Rectified Flow）欧拉调度器，支持时间步偏移（`shift`）；
//! - [`TimestepEmbedder`]：正弦时间步编码 + 两层 SiLU MLP；
//! - [`AdaLayerNormZero`]：自适应零初始化层归一化（6 路调制：`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`）；
//! - [`patchify_2d`] / [`unpatchify_2d`]：二维潜空间块切分与还原（`[H][W][C]` ↔ `[N_p][p·p·C]`）；
//! - [`patchify_3d`] / [`unpatchify_3d`]：三维视频潜空间时空块切分与还原（`[T][H][W][C]` ↔ `[N_p][pt·ph·pw·C]`）；
//! - [`VaeResBlock2d`] 与 [`VaeDecoderStage2d`]：VAE 解码器通用残差块（GroupNorm → SiLU → Conv2d）。

use crate::device::Array;
use crate::layers::{Activation, Conv2d, GroupNorm, LayerNorm, Linear, Upsample2d};
use crate::math;

/// 整流流（Flow-Matching）欧拉采样调度器（用于 Z-Image、Qwen-Image、Flux、SD3、Wan/H3）。
///
/// 给定 `steps` 步与偏移系数 `shift`（`shift = 1.0` 为线性；SD3/Z-Image/Qwen-Image 常用 `3.0`）：
/// `sigma_shifted = shift * s / (1 + (shift - 1) * s)`。
#[derive(Clone, Debug)]
pub struct FlowMatchEulerScheduler {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl FlowMatchEulerScheduler {
    pub fn new(steps: usize, shift: f32, num_train_timesteps: f32) -> Result<Self, String> {
        if steps == 0 {
            return Err("FlowMatchEulerScheduler 步数必须大于 0".into());
        }
        if shift <= 0.0 || !shift.is_finite() {
            return Err(format!("FlowMatchEulerScheduler shift 无效：{shift}"));
        }
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mut timesteps = Vec::with_capacity(steps);
        for i in 0..steps {
            let s = 1.0 - (i as f32) / (steps as f32);
            let shifted = (shift * s) / (1.0 + (shift - 1.0) * s);
            sigmas.push(shifted);
            timesteps.push(shifted * num_train_timesteps);
        }
        sigmas.push(0.0);
        Ok(Self { sigmas, timesteps })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    /// 执行第 `step_index` 步欧拉更新：`sample_{t-1} = sample_t + (sigma_next - sigma) * velocity`。
    pub fn step(
        &self,
        sample: &Array,
        velocity: &Array,
        step_index: usize,
    ) -> Result<Array, String> {
        if step_index >= self.timesteps.len() {
            return Err(format!(
                "调度步下标越界：{step_index} >= {}",
                self.timesteps.len()
            ));
        }
        let dt = self.sigmas[step_index + 1] - self.sigmas[step_index];
        let mut out = sample.to_vec()?;
        let v = velocity.to_vec()?;
        if out.len() != v.len() {
            return Err("sample 与 velocity 长度不符".into());
        }
        for (x, &vel) in out.iter_mut().zip(&v) {
            *x += dt * vel;
        }
        sample.device().array(out)
    }

    /// Classifier-Free Guidance 合成：`uncond + scale * (cond - uncond)`。
    pub fn apply_cfg(
        uncond: &[f32],
        cond: &[f32],
        guidance_scale: f32,
    ) -> Result<Vec<f32>, String> {
        if uncond.len() != cond.len() {
            return Err("CFG 条件与无条件输出长度不符".into());
        }
        Ok(uncond
            .iter()
            .zip(cond)
            .map(|(&u, &c)| u + guidance_scale * (c - u))
            .collect())
    }
}

/// 正弦时间步编码（`[cos, sin]`，与 diffusers `Timesteps(flip_sin_to_cos=True)` 一致）。
pub fn timestep_embedding(timestep: f32, dim: usize, max_period: f32) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    if half == 0 {
        return out;
    }
    let log_max = math::ln64(f64::from(max_period));
    for i in 0..half {
        let freq = math::exp((-log_max * (i as f64) / (half as f64)) as f32);
        let arg = f64::from(timestep * freq);
        let (s, c) = math::sin_cos64(arg);
        out[i] = c as f32;
        out[half + i] = s as f32;
    }
    out
}

/// DiT 时间步嵌入器：`sinusoidal(freq_dim) → linear_1 → SiLU → linear_2`。
#[derive(Clone, Debug)]
pub struct TimestepEmbedder {
    pub freq_dim: usize,
    pub max_period: f32,
    pub linear_1: Linear,
    pub linear_2: Linear,
}

impl TimestepEmbedder {
    pub fn run(&self, timestep: f32, reference: &Array) -> Result<Array, String> {
        let emb = timestep_embedding(timestep, self.freq_dim, self.max_period);
        let arr = reference.device().array(emb)?;
        let h = self.linear_1.run(&arr)?;
        let h = Activation::Silu.run(h)?;
        self.linear_2.run(&h)
    }
}

/// 自适应层归一化调制参数（AdaLN-Zero，6 路向量，每路长度 `hidden`）。
#[derive(Clone, Debug)]
pub struct AdaModulation {
    pub shift_msa: Vec<f32>,
    pub scale_msa: Vec<f32>,
    pub gate_msa: Vec<f32>,
    pub shift_mlp: Vec<f32>,
    pub scale_mlp: Vec<f32>,
    pub gate_mlp: Vec<f32>,
}

/// AdaLN-Zero：由条件向量 `cond [hidden]` 经 `SiLU → Linear(hidden → 6*hidden)` 生成调制量。
#[derive(Clone, Debug)]
pub struct AdaLayerNormZero {
    pub norm: LayerNorm,
    pub linear: Linear,
}

impl AdaLayerNormZero {
    pub fn modulate(&self, cond: &Array) -> Result<AdaModulation, String> {
        let hidden = self.norm.width();
        let h = Activation::Silu.run(cond.clone())?;
        let chunks = self.linear.run(&h)?.to_vec()?;
        if chunks.len() != 6 * hidden {
            return Err(format!(
                "AdaLayerNormZero 投影输出长度 {} 须等于 6×{hidden}",
                chunks.len()
            ));
        }
        Ok(AdaModulation {
            shift_msa: chunks[0..hidden].to_vec(),
            scale_msa: chunks[hidden..2 * hidden].to_vec(),
            gate_msa: chunks[2 * hidden..3 * hidden].to_vec(),
            shift_mlp: chunks[3 * hidden..4 * hidden].to_vec(),
            scale_mlp: chunks[4 * hidden..5 * hidden].to_vec(),
            gate_mlp: chunks[5 * hidden..6 * hidden].to_vec(),
        })
    }

    /// 对 `x [rows][hidden]` 执行 `norm(x) * (1 + scale) + shift`。
    pub fn apply(&self, x: &Array, shift: &[f32], scale: &[f32]) -> Result<Array, String> {
        let hidden = self.norm.width();
        let mut normed = self.norm.run(x.clone())?.to_vec()?;
        for row in normed.chunks_exact_mut(hidden) {
            for c in 0..hidden {
                row[c] = row[c] * (1.0 + scale[c]) + shift[c];
            }
        }
        x.device().array(normed)
    }

    /// 门控残差：`residual + gate * branch`。
    pub fn gate_add(residual: &Array, branch: &Array, gate: &[f32]) -> Result<Array, String> {
        let hidden = gate.len();
        let mut out = residual.to_vec()?;
        let br = branch.to_vec()?;
        if out.len() != br.len() || !out.len().is_multiple_of(hidden) {
            return Err("AdaLayerNormZero 门控残差尺寸不符".into());
        }
        for (r_row, b_row) in out.chunks_exact_mut(hidden).zip(br.chunks_exact(hidden)) {
            for c in 0..hidden {
                r_row[c] += gate[c] * b_row[c];
            }
        }
        residual.device().array(out)
    }
}

/// 二维潜空间切块：`[H][W][C]` → `[(H/p)*(W/p)][p*p*C]`。
pub fn patchify_2d(
    x: &[f32],
    height: usize,
    width: usize,
    channels: usize,
    patch: usize,
) -> Result<Vec<f32>, String> {
    if patch == 0 || !height.is_multiple_of(patch) || !width.is_multiple_of(patch) {
        return Err(format!(
            "patchify_2d：{height}×{width} 不能整除 patch={patch}"
        ));
    }
    if x.len() != height * width * channels {
        return Err("patchify_2d 输入长度不符".into());
    }
    let (gh, gw) = (height / patch, width / patch);
    let mut out = Vec::with_capacity(x.len());
    for py in 0..gh {
        for px in 0..gw {
            for dy in 0..patch {
                for dx in 0..patch {
                    let off = ((py * patch + dy) * width + (px * patch + dx)) * channels;
                    out.extend_from_slice(&x[off..off + channels]);
                }
            }
        }
    }
    Ok(out)
}

/// 二维潜空间还原：`[(H/p)*(W/p)][p*p*C]` → `[H][W][C]`。
pub fn unpatchify_2d(
    tokens: &[f32],
    height: usize,
    width: usize,
    channels: usize,
    patch: usize,
) -> Result<Vec<f32>, String> {
    if patch == 0 || !height.is_multiple_of(patch) || !width.is_multiple_of(patch) {
        return Err(format!(
            "unpatchify_2d：{height}×{width} 不能整除 patch={patch}"
        ));
    }
    if tokens.len() != height * width * channels {
        return Err("unpatchify_2d 输入长度不符".into());
    }
    let (gh, gw) = (height / patch, width / patch);
    let mut out = vec![0.0f32; tokens.len()];
    let mut cursor = 0usize;
    for py in 0..gh {
        for px in 0..gw {
            for dy in 0..patch {
                for dx in 0..patch {
                    let off = ((py * patch + dy) * width + (px * patch + dx)) * channels;
                    out[off..off + channels].copy_from_slice(&tokens[cursor..cursor + channels]);
                    cursor += channels;
                }
            }
        }
    }
    Ok(out)
}

/// 三维视频潜空间时空切块：`[T][H][W][C]` → `[(T/pt)*(H/ph)*(W/pw)][pt*ph*pw*C]`。
pub fn patchify_3d(
    x: &[f32],
    (frames, height, width, channels): (usize, usize, usize, usize),
    (pt, ph, pw): (usize, usize, usize),
) -> Result<Vec<f32>, String> {
    if pt == 0
        || ph == 0
        || pw == 0
        || !frames.is_multiple_of(pt)
        || !height.is_multiple_of(ph)
        || !width.is_multiple_of(pw)
    {
        return Err("patchify_3d 维度不能整除 patch 尺寸".into());
    }
    if x.len() != frames * height * width * channels {
        return Err("patchify_3d 输入长度不符".into());
    }
    let mut out = Vec::with_capacity(x.len());
    for ft in 0..frames / pt {
        for fy in 0..height / ph {
            for fx in 0..width / pw {
                for dt in 0..pt {
                    for dy in 0..ph {
                        for dx in 0..pw {
                            let off = (((ft * pt + dt) * height + (fy * ph + dy)) * width
                                + (fx * pw + dx))
                                * channels;
                            out.extend_from_slice(&x[off..off + channels]);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// 三维视频潜空间还原：`[(T/pt)*(H/ph)*(W/pw)][pt*ph*pw*C]` → `[T][H][W][C]`。
pub fn unpatchify_3d(
    tokens: &[f32],
    (frames, height, width, channels): (usize, usize, usize, usize),
    (pt, ph, pw): (usize, usize, usize),
) -> Result<Vec<f32>, String> {
    if pt == 0
        || ph == 0
        || pw == 0
        || !frames.is_multiple_of(pt)
        || !height.is_multiple_of(ph)
        || !width.is_multiple_of(pw)
    {
        return Err("unpatchify_3d 维度不能整除 patch 尺寸".into());
    }
    if tokens.len() != frames * height * width * channels {
        return Err("unpatchify_3d 输入长度不符".into());
    }
    let mut out = vec![0.0f32; tokens.len()];
    let mut cursor = 0usize;
    for ft in 0..frames / pt {
        for fy in 0..height / ph {
            for fx in 0..width / pw {
                for dt in 0..pt {
                    for dy in 0..ph {
                        for dx in 0..pw {
                            let off = (((ft * pt + dt) * height + (fy * ph + dy)) * width
                                + (fx * pw + dx))
                                * channels;
                            out[off..off + channels]
                                .copy_from_slice(&tokens[cursor..cursor + channels]);
                            cursor += channels;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// VAE 解码器 2D 残差块：`GroupNorm → SiLU → Conv2d → GroupNorm → SiLU → Conv2d + shortcut`。
#[derive(Clone, Debug)]
pub struct VaeResBlock2d {
    pub norm1: GroupNorm,
    pub conv1: Conv2d,
    pub norm2: GroupNorm,
    pub conv2: Conv2d,
    pub shortcut: Option<Conv2d>,
}

impl VaeResBlock2d {
    pub fn run(&self, x: &Array, height: usize, width: usize) -> Result<Array, String> {
        let h = self.norm1.run(x.clone())?;
        let h = Activation::Silu.run(h)?;
        let (h, h1, w1) = self.conv1.run(&h, height, width)?;
        let h = self.norm2.run(h)?;
        let h = Activation::Silu.run(h)?;
        let (h, _, _) = self.conv2.run(&h, h1, w1)?;
        let skip = match &self.shortcut {
            Some(conv) => conv.run(x, height, width)?.0,
            None => x.clone(),
        };
        let mut out = h.to_vec()?;
        for (d, s) in out.iter_mut().zip(skip.to_vec()?) {
            *d += s;
        }
        x.device().array(out)
    }
}

/// VAE 解码器单个上采样阶段：若干 [`VaeResBlock2d`] + 可选 `Upsample2d(2×) + Conv2d`。
#[derive(Clone, Debug)]
pub struct VaeDecoderStage2d {
    pub blocks: Vec<VaeResBlock2d>,
    pub upsample_conv: Option<(Upsample2d, Conv2d)>,
}

impl VaeDecoderStage2d {
    pub fn run(
        &self,
        x: &Array,
        height: usize,
        width: usize,
        channels_after_blocks: usize,
    ) -> Result<(Array, usize, usize), String> {
        let mut h = x.clone();
        for block in &self.blocks {
            h = block.run(&h, height, width)?;
        }
        if let Some((up, conv)) = &self.upsample_conv {
            let (u, uh, uw) = up.run(&h, height, width, channels_after_blocks)?;
            conv.run(&u, uh, uw)
        } else {
            Ok((h, height, width))
        }
    }
}

/// 常见扩散/流匹配模型预设（仅描述超参结构，权重须另行下载转换）。
#[derive(Clone, Debug, PartialEq)]
pub struct DiffusionPreset {
    pub name: &'static str,
    pub family: &'static str,
    pub latent_channels: usize,
    pub patch_size: (usize, usize, usize),
    pub default_shift: f32,
    pub default_steps: usize,
    pub default_guidance: f32,
}

pub const PRESETS: &[DiffusionPreset] = &[
    DiffusionPreset {
        name: "z-image-turbo",
        family: "s3-dit-flow",
        latent_channels: 16,
        patch_size: (1, 2, 2),
        default_shift: 3.0,
        default_steps: 8,
        default_guidance: 1.0,
    },
    DiffusionPreset {
        name: "qwen-image",
        family: "mmdit-flow",
        latent_channels: 16,
        patch_size: (1, 2, 2),
        default_shift: 3.0,
        default_steps: 28,
        default_guidance: 4.0,
    },
    DiffusionPreset {
        name: "h3-video",
        family: "dit-3d-flow",
        latent_channels: 16,
        patch_size: (1, 2, 2),
        default_shift: 5.0,
        default_steps: 30,
        default_guidance: 5.0,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;

    #[test]
    fn flow_match_scheduler_shift_and_euler_step() {
        let sched = FlowMatchEulerScheduler::new(4, 3.0, 1000.0).unwrap();
        assert_eq!(sched.sigmas.len(), 5);
        assert!((sched.sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(sched.sigmas[4], 0.0);
        // shift=3.0, s=0.5 -> 1.5 / 2.0 = 0.75
        assert!((sched.sigmas[2] - 0.75).abs() < 1e-6);
        let x0 = Array::Host(vec![1.0, -2.0]);
        let vel = Array::Host(vec![1.0, -2.0]);
        let x1 = sched.step(&x0, &vel, 0).unwrap().to_vec().unwrap();
        let dt = sched.sigmas[1] - sched.sigmas[0];
        assert!((x1[0] - (1.0 + dt)).abs() < 1e-6);
        assert!((x1[1] - (-2.0 - 2.0 * dt)).abs() < 1e-6);
    }

    #[test]
    fn patchify_2d_and_3d_roundtrip() {
        let x2 = test_values(6 * 8 * 4, 1);
        let p2 = patchify_2d(&x2, 6, 8, 4, 2).unwrap();
        assert_eq!(unpatchify_2d(&p2, 6, 8, 4, 2).unwrap(), x2);

        let x3 = test_values(4 * 6 * 8 * 3, 2);
        let p3 = patchify_3d(&x3, (4, 6, 8, 3), (2, 2, 4)).unwrap();
        assert_eq!(unpatchify_3d(&p3, (4, 6, 8, 3), (2, 2, 4)).unwrap(), x3);
    }

    #[test]
    fn adaln_zero_and_vae_resblock_run() {
        let norm = LayerNorm::new(None, None, 4, 1e-5).unwrap();
        let linear = Linear::new(vec![0.0; 24 * 4], Some(vec![0.0; 24]), 24, 4).unwrap();
        let ada = AdaLayerNormZero { norm, linear };
        let cond = Array::Host(vec![0.2, -0.3, 0.5, 0.1]);
        let m = ada.modulate(&cond).unwrap();
        let x = Array::Host(vec![1.0, 2.0, 3.0, 4.0]);
        let y = ada.apply(&x, &m.shift_msa, &m.scale_msa).unwrap();
        let out = AdaLayerNormZero::gate_add(&x, &y, &m.gate_msa)
            .unwrap()
            .to_vec()
            .unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);

        let gn1 = GroupNorm::new(Some(vec![1.0; 4]), Some(vec![0.0; 4]), 4, 2, 1e-5).unwrap();
        let gn2 = gn1.clone();
        let c1 = Conv2d::new(&vec![0.01; 4 * 4 * 9], None, 4, 4, (3, 3))
            .unwrap()
            .padding((1, 1));
        let c2 = Conv2d::new(&vec![0.0; 4 * 4 * 9], None, 4, 4, (3, 3))
            .unwrap()
            .padding((1, 1));
        let blk = VaeResBlock2d {
            norm1: gn1,
            conv1: c1,
            norm2: gn2,
            conv2: c2,
            shortcut: None,
        };
        let img = Array::Host(test_values(4 * 4 * 4, 9));
        assert_eq!(
            blk.run(&img, 4, 4).unwrap().to_vec().unwrap(),
            img.to_vec().unwrap()
        );
    }
}
