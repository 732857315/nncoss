//! Pre-norm 的 Transformer 块：x += [scale ⊙] attention(norm₁(x))；x += [scale ⊙] mlp(norm₂(x))。
//! 各部分的张量名由 [`BlockNames`] 给出（Llama／Qwen 与 Whisper 两种预设），层缩放
//! （layer scale）与偏置、QK-norm 按张量是否存在自动识别。

use super::activation::Activation;
use super::attention::{Attention, AttentionNames, Mask, RopeTable};
use super::mlp::Mlp;
use super::norm::{Norm, NormKind};
use crate::device::{Array, Param};
use crate::tensor::{add_parallel, add_scaled};
use crate::weights::Scope;

/// 块中各部分的张量名（相对块的前缀）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockNames {
    pub attention_norm: String,
    pub attention: String,
    pub attention_names: AttentionNames,
    /// 注意力输出的逐通道缩放（有这个张量时使用）。
    pub attention_scale: String,
    pub mlp_norm: String,
    /// MLP 的前缀（为空表示直接在块下，如 Whisper 的 fc1、fc2）。
    pub mlp: String,
    pub mlp_scale: String,
}

impl BlockNames {
    /// Llama／Qwen：input_layernorm、self_attn、post_attention_layernorm、mlp；层缩放为
    /// self_attn_layer_scale.scale 与 mlp_layer_scale.scale（Mimi 等声码器）。
    pub fn llama() -> Self {
        Self {
            attention_norm: "input_layernorm".into(),
            attention: "self_attn".into(),
            attention_names: AttentionNames::llama(),
            attention_scale: "self_attn_layer_scale.scale".into(),
            mlp_norm: "post_attention_layernorm".into(),
            mlp: "mlp".into(),
            mlp_scale: "mlp_layer_scale.scale".into(),
        }
    }

    /// Whisper 的编码器：self_attn_layer_norm、self_attn（out_proj）、final_layer_norm、fc1、fc2。
    pub fn whisper() -> Self {
        Self {
            attention_norm: "self_attn_layer_norm".into(),
            attention: "self_attn".into(),
            attention_names: AttentionNames::whisper(),
            attention_scale: "self_attn_layer_scale.scale".into(),
            mlp_norm: "final_layer_norm".into(),
            mlp: String::new(),
            mlp_scale: "mlp_layer_scale.scale".into(),
        }
    }

    /// Hugging Face DINOv2 / DINOv2-with-Registers：
    /// `norm1`、`attention`（`attention.{query,key,value}` + `output.dense`）、
    /// `layer_scale1.lambda1`、`norm2`、`mlp`（`fc1`/`fc2`）、`layer_scale2.lambda1`。
    pub fn dinov2() -> Self {
        Self {
            attention_norm: "norm1".into(),
            attention: "attention".into(),
            attention_names: AttentionNames::dinov2(),
            attention_scale: "layer_scale1.lambda1".into(),
            mlp_norm: "norm2".into(),
            mlp: "mlp".into(),
            mlp_scale: "layer_scale2.lambda1".into(),
        }
    }
}

/// 块的超参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockConfig {
    pub norm: NormKind,
    pub norm_eps: f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub activation: Activation,
}

#[derive(Debug, Clone)]
pub struct Block {
    attention_norm: Norm,
    attention: Attention,
    attention_scale: Option<Param>,
    mlp_norm: Norm,
    mlp: Mlp,
    mlp_scale: Option<Param>,
}

impl Block {
    pub fn load(scope: &Scope, names: &BlockNames, config: &BlockConfig) -> Result<Self, String> {
        let attention_norm =
            Norm::load(scope, &names.attention_norm, config.norm, config.norm_eps)?;
        let hidden = attention_norm.width();
        let attention = Attention::load(
            &scope.scope(&names.attention),
            &names.attention_names,
            config.heads,
            config.kv_heads,
            config.norm_eps,
        )?;
        let mlp_norm = Norm::load(scope, &names.mlp_norm, config.norm, config.norm_eps)?;
        let mlp = Mlp::load(&scope.scope(&names.mlp), config.activation)?;
        Ok(Self {
            attention_scale: scope
                .optional(&names.attention_scale, &[hidden])?
                .map(Param::from),
            mlp_scale: scope
                .optional(&names.mlp_scale, &[hidden])?
                .map(Param::from),
            attention_norm,
            attention,
            mlp_norm,
            mlp,
        })
    }

    pub fn hidden(&self) -> usize {
        self.attention_norm.width()
    }

    /// `state` 为 T×hidden，原地更新。
    pub fn forward(&self, state: &mut [f32], mask: &Mask, rope: Option<&RopeTable>) {
        let normalized = self.attention_norm.forward(state);
        let projected = self.attention.forward(&normalized, mask, rope);
        residual(state, &projected, self.attention_scale.as_deref());
        let normalized = self.mlp_norm.forward(state);
        let projected = self.mlp.forward(&normalized);
        residual(state, &projected, self.mlp_scale.as_deref());
    }

    /// 同 [`forward`](Self::forward)，在 `state` 所在的设备上计算（在主机上时原地）。
    pub fn run(
        &self,
        state: Array,
        mask: &Mask,
        rope: Option<&RopeTable>,
    ) -> Result<Array, String> {
        match state {
            Array::Host(mut data) => {
                self.forward(&mut data, mask, rope);
                Ok(Array::Host(data))
            }
            #[cfg(nncoss_gpu)]
            state => self.run_on_device(state, mask, rope),
        }
    }

    /// 用数组的运算组合各部分（GPU 上，数组的克隆不复制数据）。
    #[cfg(nncoss_gpu)]
    fn run_on_device(
        &self,
        state: Array,
        mask: &Mask,
        rope: Option<&RopeTable>,
    ) -> Result<Array, String> {
        let normalized = self.attention_norm.run(state.clone())?;
        let projected = self.attention.run(&normalized, mask, rope)?;
        let state = residual_on(state, &projected, self.attention_scale.as_ref())?;
        let normalized = self.mlp_norm.run(state.clone())?;
        let projected = self.mlp.run(&normalized)?;
        residual_on(state, &projected, self.mlp_scale.as_ref())
    }
}

#[cfg(nncoss_gpu)]
fn residual_on(state: Array, update: &Array, scale: Option<&Param>) -> Result<Array, String> {
    match scale {
        Some(scale) => state.add_scaled(update, scale),
        None => state.add(update),
    }
}

fn residual(state: &mut [f32], update: &[f32], scale: Option<&[f32]>) {
    match scale {
        Some(scale) => add_scaled(state, update, scale),
        None => add_parallel(state, update),
    }
}
