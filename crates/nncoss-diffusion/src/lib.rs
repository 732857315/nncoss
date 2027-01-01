//! `nncoss-diffusion`：统一配置驱动的扩散／流匹配（DiT + Flow-Matching + VAE）生成引擎。
//!
//! 全部前向运算均复用 `nncoss-nn` 通用层（[`Linear`]、[`Attention`]、[`LayerNorm`]、[`GroupNorm`]、
//! [`Conv2d`]、[`Upsample2d`]、[`Activation`]、[`FlowMatchEulerScheduler`]、[`TimestepEmbedder`]、
//! [`AdaLayerNormZero`]、[`VaeResBlock2d`]、[`VaeDecoderStage2d`]），一次编写即可在 CPU、Vulkan GPU
//! 与 `wasm32-unknown-unknown` 上运行，并作为 `kind = "diffusion"` 注册在 `nncoss-runtime`。
//!
//! 模型包／目录约定：
//! - `config.json`：[`DiffusionConfig`]；
//! - `model.safetensors`（或模型包内同名权重组）：
//!   - `t_embed.linear_1.{weight,bias}`、`t_embed.linear_2.{weight,bias}`
//!   - 可选 `cond_proj.{weight,bias}`（当 `cond_dim` 非空）
//!   - `patch_in.{weight,bias}`、`final_norm.{weight,bias}`（可选无仿射）、`patch_out.{weight,bias}`
//!   - `blocks.{i}.ada.linear.{weight,bias}`、`blocks.{i}.attn.{q,k,v,o}_proj.*`、
//!     `blocks.{i}.mlp_in.*`、`blocks.{i}.mlp_out.*`
//!   - 可选 VAE（当 `vae_channels` 非空）：`vae.conv_in.*`、`vae.stages.{s}.blocks.{b}.{norm1,conv1,norm2,conv2,shortcut}.*`、
//!     `vae.stages.{s}.upsample.*`、`vae.norm_out.*`、`vae.conv_out.*`

use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder};
use nncoss_nn::layers::diffusion::{
    AdaLayerNormZero, FlowMatchEulerScheduler, TimestepEmbedder, VaeDecoderStage2d, VaeResBlock2d,
    patchify_2d, unpatchify_2d,
};
use nncoss_nn::layers::{
    Activation, Attention, AttentionNames, Conv2d, GroupNorm, LayerNorm, Linear, Mask, Rope,
    RopeTable, Upsample2d,
};
use nncoss_nn::task::{
    Options as LoadOptions, Output, Request, StreamChunk, Task, describe_fields,
};
use nncoss_nn::weights::Scope;
use nncoss_nn::{Array, Device, DeviceKind, Source};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// 在 `nncoss-runtime` 中注册的模型种类名。
pub const KIND: &str = "diffusion";

const FIELDS: [(&str, &str); 9] = [
    (
        "prompt",
        "可选文本提示词（无外部文本编码器且模型启用 cond_dim 时映射为确定性条件向量）",
    ),
    (
        "cond",
        "可选浮点数组：直接传入外部编码器生成的条件向量（长度须等于 cond_dim）",
    ),
    ("width", "输出图像宽度（像素，默认取模型配置）"),
    ("height", "输出图像高度（像素，默认取模型配置）"),
    ("steps", "流匹配欧拉采样步数（默认取模型配置）"),
    ("shift", "时间步偏移系数（默认取模型配置）"),
    (
        "guidance",
        "Classifier-Free Guidance 系数（1.0 表示关闭 CFG）",
    ),
    (
        "seed",
        "随机种子（确定性 splitmix64 + Irwin-Hall 采样，跨平台一致）",
    ),
    ("format", "输出字节格式：png（默认）或 raw（RGB24）"),
];

fn default_patch() -> usize {
    2
}
fn default_vae_groups() -> usize {
    4
}
fn default_one() -> f32 {
    1.0
}
fn default_shift() -> f32 {
    3.0
}
fn default_steps() -> usize {
    8
}
fn default_train_ts() -> f32 {
    1000.0
}
fn default_eps() -> f32 {
    1e-6
}
fn default_resblocks() -> usize {
    1
}
fn default_family() -> String {
    "dit-flow".into()
}

/// 扩散／流匹配模型配置（`config.json`）。
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DiffusionConfig {
    #[serde(default = "default_family")]
    pub family: String,
    pub latent_channels: usize,
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    pub hidden_size: usize,
    pub mlp_hidden: usize,
    pub num_heads: usize,
    #[serde(default)]
    pub num_kv_heads: Option<usize>,
    pub num_layers: usize,
    pub freq_dim: usize,
    /// 若非空则启用 2D VAE 解码器，每项为对应阶段输出通道数（除最后一项外各附一次 2× 上采样）。
    #[serde(default)]
    pub vae_channels: Vec<usize>,
    #[serde(default = "default_resblocks")]
    pub vae_blocks_per_stage: usize,
    #[serde(default = "default_vae_groups")]
    pub vae_groups: usize,
    #[serde(default = "default_one")]
    pub vae_scale: f32,
    #[serde(default)]
    pub vae_shift: f32,
    #[serde(default = "default_shift")]
    pub default_shift: f32,
    #[serde(default = "default_steps")]
    pub default_steps: usize,
    #[serde(default = "default_one")]
    pub default_guidance: f32,
    pub default_height: usize,
    pub default_width: usize,
    #[serde(default = "default_train_ts")]
    pub num_train_timesteps: f32,
    #[serde(default = "default_eps")]
    pub norm_eps: f32,
    #[serde(default)]
    pub cond_dim: Option<usize>,
    #[serde(default)]
    pub use_rope: bool,
    #[serde(default)]
    pub rope_theta: Option<f32>,
}

/// 常见扩散/流匹配模型超参预设（仅描述超参结构，权重须另行下载转换）。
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

impl DiffusionConfig {
    /// 按 `nncoss-diffusion` 内置预设名称（`z-image-turbo`、`qwen-image`、`h3-video`）构造参考超参模板。
    pub fn from_preset(name: &str) -> Option<Self> {
        let preset = PRESETS.iter().find(|p| p.name == name)?;
        Some(Self {
            family: preset.family.into(),
            latent_channels: preset.latent_channels,
            patch_size: preset.patch_size.1,
            hidden_size: 1024,
            mlp_hidden: 4096,
            num_heads: 16,
            num_kv_heads: Some(16),
            num_layers: 24,
            freq_dim: 256,
            vae_channels: vec![512, 256, 128, 128],
            vae_blocks_per_stage: 2,
            vae_groups: 32,
            vae_scale: 0.3611,
            vae_shift: 0.1159,
            default_shift: preset.default_shift,
            default_steps: preset.default_steps,
            default_guidance: preset.default_guidance,
            default_height: 512,
            default_width: 512,
            num_train_timesteps: 1000.0,
            norm_eps: 1e-6,
            cond_dim: Some(1024),
            use_rope: true,
            rope_theta: Some(10_000.0),
        })
    }

    pub fn kv_heads(&self) -> usize {
        self.num_kv_heads.unwrap_or(self.num_heads)
    }

    pub fn vae_downsample_factor(&self) -> usize {
        if self.vae_channels.len() <= 1 {
            1
        } else {
            1usize << (self.vae_channels.len() - 1)
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.latent_channels == 0 || self.patch_size == 0 || self.hidden_size == 0 {
            return Err("DiffusionConfig 的通道数、patch_size 与 hidden_size 必须大于 0".into());
        }
        if self.num_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_heads)
            || !self.num_heads.is_multiple_of(self.kv_heads())
        {
            return Err("DiffusionConfig 的头数与 hidden_size 不匹配".into());
        }
        if self.vae_channels.is_empty() && self.latent_channels < 3 {
            return Err("未配置 VAE 时 latent_channels 至少须为 3（直接输出 RGB）".into());
        }
        if !self.vae_channels.is_empty() && self.vae_blocks_per_stage == 0 {
            return Err("vae_blocks_per_stage 必须大于 0".into());
        }
        for &c in &self.vae_channels {
            if c == 0 || self.vae_groups == 0 || !c.is_multiple_of(self.vae_groups) {
                return Err(format!(
                    "VAE 通道数 {c} 必须能整除 vae_groups={}",
                    self.vae_groups
                ));
            }
        }
        if self.use_rope && !(self.hidden_size / self.num_heads).is_multiple_of(2) {
            return Err("启用 RoPE 时 head_dim 必须为偶数".into());
        }
        if self.vae_scale == 0.0 || !self.vae_scale.is_finite() {
            return Err("vae_scale 必须是非零有限数".into());
        }
        Ok(())
    }

    fn latent_dims(&self, width: usize, height: usize) -> Result<(usize, usize), String> {
        let factor = self.vae_downsample_factor();
        let align = factor * self.patch_size;
        if width == 0
            || height == 0
            || !width.is_multiple_of(align)
            || !height.is_multiple_of(align)
        {
            return Err(format!(
                "输出尺寸 {width}×{height} 必须是 {align}（VAE {factor}× × patch {}）的正整数倍",
                self.patch_size
            ));
        }
        Ok((width / factor, height / factor))
    }
}

/// 单个 DiT Transformer 块（AdaLN-Zero + 多头自注意力 + 两层 SiLU/GELU MLP）。
#[derive(Clone, Debug)]
pub struct DiTBlock {
    pub ada: AdaLayerNormZero,
    pub attn: Attention,
    pub norm_mlp: LayerNorm,
    pub mlp_in: Linear,
    pub mlp_out: Linear,
}

impl DiTBlock {
    fn load(scope: &Scope, cfg: &DiffusionConfig) -> Result<Self, String> {
        let ada = AdaLayerNormZero {
            norm: LayerNorm::new(None, None, cfg.hidden_size, cfg.norm_eps)?,
            linear: Linear::load(scope, "ada.linear")?,
        };
        let attn = Attention::load(
            &scope.scope("attn"),
            &AttentionNames::llama(),
            cfg.num_heads,
            cfg.kv_heads(),
            cfg.norm_eps,
        )?;
        let norm_mlp = LayerNorm::new(None, None, cfg.hidden_size, cfg.norm_eps)?;
        let mlp_in = Linear::load(scope, "mlp_in")?;
        let mlp_out = Linear::load(scope, "mlp_out")?;
        Ok(Self {
            ada,
            attn,
            norm_mlp,
            mlp_in,
            mlp_out,
        })
    }

    fn run(&self, x: &Array, cond: &Array, rope: Option<&RopeTable>) -> Result<Array, String> {
        let m = self.ada.modulate(cond)?;
        let h_attn = self.ada.apply(x, &m.shift_msa, &m.scale_msa)?;
        let h_attn = self.attn.run(&h_attn, &Mask::Full, rope)?;
        let x = AdaLayerNormZero::gate_add(x, &h_attn, &m.gate_msa)?;

        let h_mlp_norm = self.norm_mlp.run(x.clone())?;
        let one_plus =
            nncoss_nn::Param::from(m.scale_mlp.iter().map(|&s| 1.0 + s).collect::<Vec<f32>>());
        let zeros = x.device().array(vec![0.0; h_mlp_norm.len()])?;
        let shift_arr = x.device().array(m.shift_mlp)?;
        let h_mlp = zeros.add_scaled(&h_mlp_norm, &one_plus)?.add(&shift_arr)?;
        let h_mlp = self.mlp_in.run(&h_mlp)?;
        let h_mlp = Activation::GeluTanh.run(h_mlp)?;
        let h_mlp = self.mlp_out.run(&h_mlp)?;
        AdaLayerNormZero::gate_add(&x, &h_mlp, &m.gate_mlp)
    }
}

/// 2D 潜空间 VAE 解码器。
#[derive(Clone, Debug)]
pub struct VaeDecoder2d {
    pub conv_in: Conv2d,
    pub stages: Vec<VaeDecoderStage2d>,
    pub stage_channels: Vec<usize>,
    pub norm_out: GroupNorm,
    pub conv_out: Conv2d,
}

impl VaeDecoder2d {
    fn load(scope: &Scope, cfg: &DiffusionConfig) -> Result<Self, String> {
        let conv_in = Conv2d::load(scope, "conv_in")?.padding((1, 1));
        let mut stages = Vec::with_capacity(cfg.vae_channels.len());
        let mut in_ch = cfg.vae_channels[0];
        for (s, &out_ch) in cfg.vae_channels.iter().enumerate() {
            let mut blocks = Vec::with_capacity(cfg.vae_blocks_per_stage);
            for b in 0..cfg.vae_blocks_per_stage {
                let bscope = scope.scope(&format!("stages.{s}.blocks.{b}"));
                let norm1 = GroupNorm::load(&bscope, "norm1", cfg.vae_groups, cfg.norm_eps)?;
                let conv1 = Conv2d::load(&bscope, "conv1")?.padding((1, 1));
                let norm2 = GroupNorm::load(&bscope, "norm2", cfg.vae_groups, cfg.norm_eps)?;
                let conv2 = Conv2d::load(&bscope, "conv2")?.padding((1, 1));
                let shortcut = if in_ch != out_ch {
                    Some(Conv2d::load(&bscope, "shortcut")?)
                } else {
                    None
                };
                blocks.push(VaeResBlock2d {
                    norm1,
                    conv1,
                    norm2,
                    conv2,
                    shortcut,
                });
                in_ch = out_ch;
            }
            let upsample_conv = if s + 1 < cfg.vae_channels.len() {
                let conv = Conv2d::load(scope, &format!("stages.{s}.upsample"))?.padding((1, 1));
                Some((Upsample2d::new((2, 2)), conv))
            } else {
                None
            };
            stages.push(VaeDecoderStage2d {
                blocks,
                upsample_conv,
            });
        }
        let norm_out = GroupNorm::load(scope, "norm_out", cfg.vae_groups, cfg.norm_eps)?;
        let conv_out = Conv2d::load(scope, "conv_out")?.padding((1, 1));
        Ok(Self {
            conv_in,
            stages,
            stage_channels: cfg.vae_channels.clone(),
            norm_out,
            conv_out,
        })
    }

    fn decode(
        &self,
        latent: &Array,
        height: usize,
        width: usize,
        scale: f32,
        shift: f32,
    ) -> Result<(Array, usize, usize), String> {
        let scaled = if (scale - 1.0).abs() > 0.0 || shift != 0.0 {
            let mut vals = latent.to_vec()?;
            for v in &mut vals {
                *v = *v / scale + shift;
            }
            latent.device().array(vals)?
        } else {
            latent.clone()
        };
        let (mut h, mut cur_h, mut cur_w) = self.conv_in.run(&scaled, height, width)?;
        for (stage, &ch) in self.stages.iter().zip(&self.stage_channels) {
            (h, cur_h, cur_w) = stage.run(&h, cur_h, cur_w, ch)?;
        }
        h = self.norm_out.run(h)?;
        h = Activation::Silu.run(h)?;
        self.conv_out.run(&h, cur_h, cur_w)
    }
}

/// 单次扩散采样的输出。
#[derive(Clone, Debug)]
pub struct GeneratedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub steps: usize,
    pub shift: f32,
    pub guidance: f32,
    pub seed: u64,
}

impl GeneratedImage {
    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        PngEncoder::new(&mut buf)
            .write_image(
                &self.rgb,
                self.width as u32,
                self.height as u32,
                ColorType::Rgb8.into(),
            )
            .map_err(|e| format!("编码扩散输出 PNG 失败：{e}"))?;
        Ok(buf)
    }
}

/// 统一扩散／流匹配模型（DiT 主干 + 可选 2D VAE 解码器）。
#[derive(Clone, Debug)]
pub struct DiffusionModel {
    config: DiffusionConfig,
    device: Device,
    t_embed: TimestepEmbedder,
    cond_proj: Option<Linear>,
    patch_in: Linear,
    blocks: Vec<DiTBlock>,
    final_norm: LayerNorm,
    patch_out: Linear,
    vae: Option<VaeDecoder2d>,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn det_noise(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.max(1);
    let mut u = || ((splitmix(&mut s) >> 40) as f32) / ((1u32 << 24) as f32);
    (0..len)
        .map(|_| (u() + u() + u() - 1.5) * 2.0 * scale)
        .collect()
}

fn prompt_to_cond(prompt: &str, dim: usize) -> Vec<f32> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in prompt.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    det_noise(dim, h.max(1), 0.25)
}

impl DiffusionModel {
    pub fn from_source(source: &Source) -> Result<Self, String> {
        let config_text = source.read_string("config.json")?;
        let config: DiffusionConfig = serde_json::from_str(&config_text)
            .map_err(|e| format!("解析扩散模型 config.json 失败：{e}"))?;
        config.validate()?;
        let weights = source.weights("model.safetensors")?;
        let scope = weights.scope("");

        let t_embed = TimestepEmbedder {
            freq_dim: config.freq_dim,
            max_period: 10_000.0,
            linear_1: Linear::load(&scope, "t_embed.linear_1")?,
            linear_2: Linear::load(&scope, "t_embed.linear_2")?,
        };
        let cond_proj = if config.cond_dim.is_some() {
            Some(Linear::load(&scope, "cond_proj")?)
        } else {
            None
        };
        let patch_in = Linear::load(&scope, "patch_in")?;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            blocks.push(DiTBlock::load(
                &scope.scope(&format!("blocks.{i}")),
                &config,
            )?);
        }
        let final_norm = LayerNorm::load(&scope, "final_norm", config.norm_eps)
            .or_else(|_| LayerNorm::new(None, None, config.hidden_size, config.norm_eps))?;
        let patch_out = Linear::load(&scope, "patch_out")?;
        let vae = if config.vae_channels.is_empty() {
            None
        } else {
            Some(VaeDecoder2d::load(&scope.scope("vae"), &config)?)
        };
        Ok(Self {
            config,
            device: Device::Cpu,
            t_embed,
            cond_proj,
            patch_in,
            blocks,
            final_norm,
            patch_out,
            vae,
        })
    }

    /// 构造小型确定性合成模型（供端到端 CPU/GPU/WASM 对拍与单元测试）。
    pub fn synthetic(config: DiffusionConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut s = seed.max(1);
        let mut mk_lin = |out: usize, inp: usize, scale: f32| -> Result<Linear, String> {
            let w = det_noise(out * inp, splitmix(&mut s), scale);
            let b = vec![0.0; out];
            Linear::new(w, Some(b), out, inp)
        };
        let patch_dim = config.patch_size * config.patch_size * config.latent_channels;
        let t_embed = TimestepEmbedder {
            freq_dim: config.freq_dim,
            max_period: 10_000.0,
            linear_1: mk_lin(config.hidden_size, config.freq_dim, 0.1)?,
            linear_2: mk_lin(config.hidden_size, config.hidden_size, 0.1)?,
        };
        let cond_proj = config
            .cond_dim
            .map(|d| mk_lin(config.hidden_size, d, 0.1))
            .transpose()?;
        let patch_in = mk_lin(config.hidden_size, patch_dim, 0.1)?;
        let head_dim = config.hidden_size / config.num_heads;
        let kv_dim = config.kv_heads() * head_dim;
        let mut blocks = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            let ada = AdaLayerNormZero {
                norm: LayerNorm::new(None, None, config.hidden_size, config.norm_eps)?,
                linear: mk_lin(6 * config.hidden_size, config.hidden_size, 0.05)?,
            };
            let attn = Attention::new(
                mk_lin(config.hidden_size, config.hidden_size, 0.08)?,
                mk_lin(kv_dim, config.hidden_size, 0.08)?,
                mk_lin(kv_dim, config.hidden_size, 0.08)?,
                mk_lin(config.hidden_size, config.hidden_size, 0.08)?,
                None,
                None,
                config.num_heads,
                config.kv_heads(),
            )?;
            blocks.push(DiTBlock {
                ada,
                attn,
                norm_mlp: LayerNorm::new(None, None, config.hidden_size, config.norm_eps)?,
                mlp_in: mk_lin(config.mlp_hidden, config.hidden_size, 0.08)?,
                mlp_out: mk_lin(config.hidden_size, config.mlp_hidden, 0.08)?,
            });
        }
        let final_norm = LayerNorm::new(
            Some(vec![1.0; config.hidden_size]),
            Some(vec![0.0; config.hidden_size]),
            config.hidden_size,
            config.norm_eps,
        )?;
        let patch_out = mk_lin(patch_dim, config.hidden_size, 0.1)?;
        let vae = if config.vae_channels.is_empty() {
            None
        } else {
            let first_ch = config.vae_channels[0];
            let conv_in = Conv2d::new(
                &det_noise(
                    first_ch * config.latent_channels * 9,
                    splitmix(&mut s),
                    0.05,
                ),
                Some(vec![0.0; first_ch]),
                config.latent_channels,
                first_ch,
                (3, 3),
            )?
            .padding((1, 1));
            let mut stages = Vec::new();
            let mut in_ch = first_ch;
            for (si, &out_ch) in config.vae_channels.iter().enumerate() {
                let mut sblocks = Vec::new();
                for _ in 0..config.vae_blocks_per_stage {
                    let norm1 = GroupNorm::new(
                        Some(vec![1.0; in_ch]),
                        Some(vec![0.0; in_ch]),
                        in_ch,
                        config.vae_groups,
                        config.norm_eps,
                    )?;
                    let conv1 = Conv2d::new(
                        &det_noise(out_ch * in_ch * 9, splitmix(&mut s), 0.05),
                        Some(vec![0.0; out_ch]),
                        in_ch,
                        out_ch,
                        (3, 3),
                    )?
                    .padding((1, 1));
                    let norm2 = GroupNorm::new(
                        Some(vec![1.0; out_ch]),
                        Some(vec![0.0; out_ch]),
                        out_ch,
                        config.vae_groups,
                        config.norm_eps,
                    )?;
                    let conv2 = Conv2d::new(
                        &det_noise(out_ch * out_ch * 9, splitmix(&mut s), 0.05),
                        Some(vec![0.0; out_ch]),
                        out_ch,
                        out_ch,
                        (3, 3),
                    )?
                    .padding((1, 1));
                    let shortcut = if in_ch != out_ch {
                        Some(Conv2d::new(
                            &det_noise(out_ch * in_ch, splitmix(&mut s), 0.05),
                            Some(vec![0.0; out_ch]),
                            in_ch,
                            out_ch,
                            (1, 1),
                        )?)
                    } else {
                        None
                    };
                    sblocks.push(VaeResBlock2d {
                        norm1,
                        conv1,
                        norm2,
                        conv2,
                        shortcut,
                    });
                    in_ch = out_ch;
                }
                let upsample_conv = if si + 1 < config.vae_channels.len() {
                    let up = Upsample2d::new((2, 2));
                    let conv = Conv2d::new(
                        &det_noise(out_ch * out_ch * 9, splitmix(&mut s), 0.05),
                        Some(vec![0.0; out_ch]),
                        out_ch,
                        out_ch,
                        (3, 3),
                    )?
                    .padding((1, 1));
                    Some((up, conv))
                } else {
                    None
                };
                stages.push(VaeDecoderStage2d {
                    blocks: sblocks,
                    upsample_conv,
                });
            }
            let norm_out = GroupNorm::new(
                Some(vec![1.0; in_ch]),
                Some(vec![0.0; in_ch]),
                in_ch,
                config.vae_groups,
                config.norm_eps,
            )?;
            let conv_out = Conv2d::new(
                &det_noise(3 * in_ch * 9, splitmix(&mut s), 0.1),
                Some(vec![0.0; 3]),
                in_ch,
                3,
                (3, 3),
            )?
            .padding((1, 1));
            Some(VaeDecoder2d {
                conv_in,
                stages,
                stage_channels: config.vae_channels.clone(),
                norm_out,
                conv_out,
            })
        };
        Ok(Self {
            config,
            device: Device::Cpu,
            t_embed,
            cond_proj,
            patch_in,
            blocks,
            final_norm,
            patch_out,
            vae,
        })
    }

    pub fn on_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    pub fn config(&self) -> &DiffusionConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn predict_velocity(
        &self,
        tokens: &Array,
        timestep: f32,
        cond_vec: Option<&Array>,
        rope: Option<&RopeTable>,
    ) -> Result<Array, String> {
        let mut c = self.t_embed.run(timestep, tokens)?;
        if let (Some(proj), Some(cv)) = (&self.cond_proj, cond_vec) {
            let projected = proj.run(cv)?;
            c = c.add(&projected)?;
        }
        let mut h = self.patch_in.run(tokens)?;
        for block in &self.blocks {
            h = block.run(&h, &c, rope)?;
        }
        h = self.final_norm.run(h)?;
        self.patch_out.run(&h)
    }

    /// 执行完整的流匹配欧拉采样并解码为 RGB24 图像。
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &self,
        width: usize,
        height: usize,
        steps: usize,
        shift: f32,
        guidance: f32,
        seed: u64,
        cond: Option<&[f32]>,
        mut on_step: impl FnMut(usize, usize, f32) -> bool,
    ) -> Result<GeneratedImage, String> {
        let (lat_w, lat_h) = self.config.latent_dims(width, height)?;
        let scheduler =
            FlowMatchEulerScheduler::new(steps, shift, self.config.num_train_timesteps)?;
        let noise = det_noise(lat_h * lat_w * self.config.latent_channels, seed, 1.0);
        let patches = patchify_2d(
            &noise,
            lat_h,
            lat_w,
            self.config.latent_channels,
            self.config.patch_size,
        )?;
        let mut tokens = self.device.array(patches)?;
        let num_tokens = (lat_h / self.config.patch_size) * (lat_w / self.config.patch_size);
        let rope = if self.config.use_rope {
            Some(RopeTable::new(
                num_tokens,
                self.config.hidden_size / self.config.num_heads,
                self.config.rope_theta.unwrap_or(10_000.0),
                Rope::HalfSplit,
            ))
        } else {
            None
        };
        let cond_arr = match (self.config.cond_dim, cond) {
            (Some(dim), Some(v)) => {
                if v.len() != dim {
                    return Err(format!("条件向量长度 {} 须等于 cond_dim={dim}", v.len()));
                }
                Some(self.device.array(v.to_vec())?)
            }
            (Some(dim), None) => Some(self.device.array(vec![0.0; dim])?),
            (None, _) => None,
        };
        let uncond_arr = if (guidance - 1.0).abs() > 1e-6 && cond.is_some() {
            self.config
                .cond_dim
                .map(|dim| self.device.array(vec![0.0; dim]))
                .transpose()?
        } else {
            None
        };

        for (i, &ts) in scheduler.timesteps.iter().enumerate() {
            let vel = if let Some(uc) = &uncond_arr {
                let v_u = self
                    .predict_velocity(&tokens, ts, Some(uc), rope.as_ref())?
                    .to_vec()?;
                let v_c = self
                    .predict_velocity(&tokens, ts, cond_arr.as_ref(), rope.as_ref())?
                    .to_vec()?;
                let merged = FlowMatchEulerScheduler::apply_cfg(&v_u, &v_c, guidance)?;
                self.device.array(merged)?
            } else {
                self.predict_velocity(&tokens, ts, cond_arr.as_ref(), rope.as_ref())?
            };
            tokens = scheduler.step(&tokens, &vel, i)?;
            if !on_step(i + 1, steps, scheduler.sigmas[i + 1]) {
                break;
            }
        }

        let token_vec = tokens.to_vec()?;
        let latent_vec = unpatchify_2d(
            &token_vec,
            lat_h,
            lat_w,
            self.config.latent_channels,
            self.config.patch_size,
        )?;
        let (rgb_f32, out_h, out_w, out_c) = if let Some(vae) = &self.vae {
            let lat_arr = self.device.array(latent_vec)?;
            let (dec, dh, dw) = vae.decode(
                &lat_arr,
                lat_h,
                lat_w,
                self.config.vae_scale,
                self.config.vae_shift,
            )?;
            (dec.to_vec()?, dh, dw, 3usize)
        } else {
            (latent_vec, lat_h, lat_w, self.config.latent_channels)
        };
        let mut rgb = Vec::with_capacity(out_h * out_w * 3);
        for px in rgb_f32.chunks_exact(out_c) {
            for &ch in &px[..3] {
                let norm = ((ch * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round();
                rgb.push(norm as u8);
            }
        }
        Ok(GeneratedImage {
            width: out_w,
            height: out_h,
            rgb,
            steps,
            shift,
            guidance,
            seed,
        })
    }
}

/// 统一 `Task` 封装（供 `nncoss-runtime`、`nncoss run` 与 C/WASM ABI 调用）。
pub struct DiffusionTask {
    model: DiffusionModel,
}

pub fn load_task(source: &Source, options: &LoadOptions) -> Result<Box<dyn Task>, String> {
    let mut dev_opts = options.device_options();
    if dev_opts.kind == DeviceKind::Hybrid {
        dev_opts.kind = DeviceKind::Gpu;
    }
    let device = Device::open_with(&dev_opts)?;
    let model = DiffusionModel::from_source(source)?.on_device(device);
    Ok(Box::new(DiffusionTask { model }))
}

impl DiffusionTask {
    fn execute(
        &self,
        request: &Value,
        on_step: &mut dyn FnMut(usize, usize, f32) -> bool,
    ) -> Result<Output, String> {
        let mut req_obj = request.clone();
        let cond_from_json: Option<Vec<f32>> = match &mut req_obj {
            Value::Object(map) => match map.remove("cond") {
                Some(Value::Null) | None => None,
                Some(val) => Some(
                    serde_json::from_value(val).map_err(|e| format!("cond 必须是浮点数组：{e}"))?,
                ),
            },
            _ => None,
        };
        let names = FIELDS.map(|(n, _)| n);
        let req = Request::new(&req_obj, &names)?;
        let cfg = self.model.config();
        let width = req.usize("width")?.unwrap_or(cfg.default_width);
        let height = req.usize("height")?.unwrap_or(cfg.default_height);
        let steps = req.usize("steps")?.unwrap_or(cfg.default_steps);
        let shift = req.f32("shift")?.unwrap_or(cfg.default_shift);
        let guidance = req.f32("guidance")?.unwrap_or(cfg.default_guidance);
        let seed = req.u64("seed")?.unwrap_or(42);
        let format = req.string("format")?.unwrap_or("png");
        let cond_buf = match (cond_from_json, req.string("prompt")?, cfg.cond_dim) {
            (Some(v), _, _) => Some(v),
            (None, Some(prompt), Some(dim)) => Some(prompt_to_cond(prompt, dim)),
            _ => None,
        };
        let img = self.model.sample(
            width,
            height,
            steps,
            shift,
            guidance,
            seed,
            cond_buf.as_deref(),
            on_step,
        )?;
        let bytes = match format {
            "png" => img.encode_png()?,
            "raw" => img.rgb.clone(),
            other => return Err(format!("不支持的输出格式：{other}（可用：png、raw）")),
        };
        Ok(Output {
            json: json!({
                "kind": KIND,
                "family": cfg.family,
                "width": img.width,
                "height": img.height,
                "steps": img.steps,
                "shift": img.shift,
                "guidance": img.guidance,
                "seed": img.seed,
                "format": format,
                "bytes": bytes.len(),
                "device": self.model.device().name(),
            }),
            bytes,
        })
    }
}

impl Task for DiffusionTask {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        let cfg = self.model.config();
        json!({
            "kind": KIND,
            "family": cfg.family,
            "device": self.model.device().name(),
            "bit_exact": self.model.device().bit_exact(),
            "latent_channels": cfg.latent_channels,
            "patch_size": cfg.patch_size,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
            "has_vae": self.model.vae.is_some(),
            "default_width": cfg.default_width,
            "default_height": cfg.default_height,
            "default_steps": cfg.default_steps,
            "request": describe_fields(&FIELDS),
            "output": "PNG（默认）或原始 RGB24 字节流 + 元数据 JSON",
        })
    }

    fn run(&self, request: &Value, _input: &[u8]) -> Result<Output, String> {
        self.execute(request, &mut |_, _, _| true)
    }

    fn run_stream(
        &self,
        request: &Value,
        _input: &[u8],
        on_chunk: &mut dyn FnMut(&StreamChunk) -> bool,
    ) -> Result<Output, String> {
        self.execute(request, &mut |step, steps, sigma| {
            on_chunk(&StreamChunk::json(json!({
                "step": step,
                "steps": steps,
                "sigma": sigma,
            })))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg(with_vae: bool) -> DiffusionConfig {
        DiffusionConfig {
            family: "dit-flow".into(),
            latent_channels: 4,
            patch_size: 2,
            hidden_size: 8,
            mlp_hidden: 16,
            num_heads: 2,
            num_kv_heads: Some(2),
            num_layers: 1,
            freq_dim: 8,
            vae_channels: if with_vae { vec![4, 4] } else { Vec::new() },
            vae_blocks_per_stage: 1,
            vae_groups: 2,
            vae_scale: 1.0,
            vae_shift: 0.0,
            default_shift: 3.0,
            default_steps: 2,
            default_guidance: 1.0,
            default_height: if with_vae { 8 } else { 4 },
            default_width: if with_vae { 8 } else { 4 },
            num_train_timesteps: 1000.0,
            norm_eps: 1e-5,
            cond_dim: Some(8),
            use_rope: true,
            rope_theta: Some(10_000.0),
        }
    }

    #[test]
    fn presets_validate() {
        for name in ["z-image-turbo", "qwen-image", "h3-video"] {
            let cfg = DiffusionConfig::from_preset(name).expect(name);
            cfg.validate().expect(name);
        }
    }

    #[test]
    fn synthetic_dit_and_vae_generate_deterministic_png() {
        let model = DiffusionModel::synthetic(tiny_cfg(true), 7).unwrap();
        let cond = [0.1f32; 8];
        let mut progress = Vec::new();
        let img1 = model
            .sample(8, 8, 2, 3.0, 2.0, 99, Some(&cond), |s, total, _| {
                progress.push((s, total));
                true
            })
            .unwrap();
        let img2 = model
            .sample(8, 8, 2, 3.0, 2.0, 99, Some(&cond), |_, _, _| true)
            .unwrap();
        assert_eq!(progress, vec![(1, 2), (2, 2)]);
        assert_eq!((img1.width, img1.height), (8, 8));
        assert_eq!(img1.rgb.len(), 8 * 8 * 3);
        assert_eq!(img1.rgb, img2.rgb);
        let png = img1.encode_png().unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn synthetic_task_and_gpu_parity() {
        let model = DiffusionModel::synthetic(tiny_cfg(true), 19).unwrap();
        let cpu_img = model
            .sample(8, 8, 2, 3.0, 1.0, 123, None, |_, _, _| true)
            .unwrap();
        let task = DiffusionTask {
            model: model.clone(),
        };
        let out = task
            .run(&json!({"prompt": "板栗", "seed": 123, "steps": 2}), &[])
            .unwrap();
        assert_eq!(out.json["width"], 8);
        assert_eq!(out.json["height"], 8);
        assert!(out.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        let required = std::env::var_os("NNCOSS_GPU_REQUIRED").is_some();
        let gpu = match Device::gpu() {
            Ok(gpu) if gpu.bit_exact() => gpu,
            Ok(_) if required => panic!("扩散对拍要求逐位一致的 GPU"),
            Err(error) if required => panic!("要求 GPU：{error}"),
            _ => return,
        };
        let gpu_img = model
            .on_device(gpu)
            .sample(8, 8, 2, 3.0, 1.0, 123, None, |_, _, _| true)
            .unwrap();
        assert_eq!(gpu_img.rgb, cpu_img.rgb, "GPU 与 CPU 扩散输出应逐像素一致");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn loads_from_safetensors_directory() {
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-diff-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = tiny_cfg(false);
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        let mut add = |name: &str, shape: &[usize], val: f32| {
            let count: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..count {
                data.extend_from_slice(&val.to_le_bytes());
            }
            let end = data.len();
            header.insert(
                name.into(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        };
        add("t_embed.linear_1.weight", &[8, 8], 0.01);
        add("t_embed.linear_2.weight", &[8, 8], 0.01);
        add("cond_proj.weight", &[8, 8], 0.01);
        add("patch_in.weight", &[8, 16], 0.01);
        add("blocks.0.ada.linear.weight", &[48, 8], 0.0);
        add("blocks.0.attn.q_proj.weight", &[8, 8], 0.01);
        add("blocks.0.attn.k_proj.weight", &[8, 8], 0.01);
        add("blocks.0.attn.v_proj.weight", &[8, 8], 0.01);
        add("blocks.0.attn.o_proj.weight", &[8, 8], 0.01);
        add("blocks.0.mlp_in.weight", &[16, 8], 0.01);
        add("blocks.0.mlp_out.weight", &[8, 16], 0.01);
        add("final_norm.weight", &[8], 1.0);
        add("patch_out.weight", &[16, 8], 0.01);

        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut st = Vec::with_capacity(8 + header_bytes.len() + data.len());
        st.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st.extend_from_slice(&header_bytes);
        st.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), st).unwrap();

        let src = Source::open(&dir).unwrap();
        let task = load_task(&src, &LoadOptions::default()).unwrap();
        assert_eq!(task.kind(), KIND);
        let out = task.run(&json!({"steps": 2, "seed": 5}), &[]).unwrap();
        assert!(out.bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
