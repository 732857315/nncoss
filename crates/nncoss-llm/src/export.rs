//! 只读访问已加载模型的权重，供 GPU、训练等其他后端使用；[`write_f32_model`] 写出 f32 模型。
//!
//! 只读视图类型统一定义于 `nncoss_core::dense` 并在此重导出；`Model` 实现 [`DenseModelView`]。

pub use crate::model::{F32Layer, ModelWriter, write_f32_model, write_model};
use crate::model::{LayerWeights, Model};
pub use nncoss_core::WritePrecision;
pub use nncoss_core::dense::{
    ATTENTION_CHUNK, DenseModelView, Int8Tensor, LayerView, Q4Tensor, Tensor, TensorView,
    default_kv_precision, rope_table, tensor_view,
};
pub use nncoss_core::math::{exp, exp64, ln64, pow64, sin_cos64};

impl Model {
    /// 词嵌入：vocab × hidden。
    pub fn embedding(&self) -> TensorView<'_> {
        tensor_view(
            &self.token_embedding,
            self.config.vocab_size,
            self.config.hidden_size,
        )
    }

    /// 输出层：vocab × hidden；共享嵌入时与 [`Model::embedding`] 相同。
    pub fn lm_head(&self) -> TensorView<'_> {
        tensor_view(self.head(), self.config.vocab_size, self.config.hidden_size)
    }

    pub fn final_norm(&self) -> &[f32] {
        &self.final_norm
    }

    pub fn layer(&self, index: usize) -> LayerView<'_> {
        let config = &self.config;
        let (hidden, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
        let inner = config.intermediate_size;
        let layer: &LayerWeights = &self.layers[index];
        LayerView {
            attn_norm: &layer.attn_norm,
            q: tensor_view(&layer.q_proj, q_dim, hidden),
            k: tensor_view(&layer.k_proj, kv_dim, hidden),
            v: tensor_view(&layer.v_proj, kv_dim, hidden),
            q_bias: layer.q_bias.as_deref(),
            k_bias: layer.k_bias.as_deref(),
            v_bias: layer.v_bias.as_deref(),
            q_norm: layer.q_norm.as_deref(),
            k_norm: layer.k_norm.as_deref(),
            o: tensor_view(&layer.o_proj, hidden, q_dim),
            ffn_norm: &layer.ffn_norm,
            gate: tensor_view(&layer.gate_proj, inner, hidden),
            up: tensor_view(&layer.up_proj, inner, hidden),
            down: tensor_view(&layer.down_proj, hidden, inner),
            attention_skipped: layer.attn_skipped,
            mlp_skipped: layer.mlp_skipped,
        }
    }
}

impl DenseModelView for Model {
    fn config(&self) -> &nncoss_core::dense::Config {
        &self.config
    }

    fn embedding(&self) -> TensorView<'_> {
        Model::embedding(self)
    }

    fn lm_head(&self) -> TensorView<'_> {
        Model::lm_head(self)
    }

    fn final_norm(&self) -> &[f32] {
        Model::final_norm(self)
    }

    fn layer(&self, index: usize) -> LayerView<'_> {
        Model::layer(self, index)
    }
}
