//! 各种层。都按时间主序的激活计算（一维为 `[T][C]`，二维为 `[H][W][C]`），权重从
//! [`Scope`](crate::Scope) 按相对名字加载，形状取自张量本身，可选的张量（偏置等）自动识别。

mod activation;
mod attention;
mod block;
mod causal_conv;
mod conv;
pub mod deformable;
mod deltanet;
pub mod diffusion;
mod embedding;
mod gated_attn;
#[cfg(all(test, nncoss_gpu))]
mod gpu_tests;
mod hyper;
mod linear;
mod mlp;
mod moe;
mod norm;
mod ple;
mod pool;
mod position;
mod qsa;
pub mod vit;

pub use activation::{Activation, Snake, erf, gelu, silu, sin_squared};
pub use attention::{Attention, AttentionNames, Mask, Rope, RopeTable};
pub use block::{Block, BlockConfig, BlockNames};
pub use causal_conv::{CausalConvState, CausalDepthwiseConv1d};
pub use conv::{Conv1d, Conv2d, ConvTranspose1d, Padding};
pub use deformable::{
    MultiScaleDeformAttn, box_sine_embed, hungarian_assign, ms_deform_attn_backward,
    ms_deform_attn_forward, sine_pos_embed_2d,
};
pub use deltanet::{DeltaNetConfig, DeltaNetState, GatedDeltaNet, HeadGrouping};
pub use embedding::Embedding;
pub use gated_attn::{CausalGatedAttention, CausalGatedAttnCache, CausalGatedAttnConfig};
pub use hyper::HyperConnection;
pub use linear::{Linear, LinearPrecision};
pub use mlp::Mlp;
#[cfg(nncoss_gpu)]
pub use moe::GroupedGpuStats;
pub use moe::{
    ExpertBank, ExpertCacheStats, InMemoryExperts, PagedExpertCache, PagedQuantExperts, SparseMoe,
};
pub use norm::{GroupNorm, GroupedRmsNorm, LayerNorm, Norm, NormKind, RmsNorm, RmsNormGated};
pub use ple::{
    GgufNgramTable, InMemoryNgramTable, NgramPle, NgramTable, PackageNgramTable, PleConfig,
    PleState, WeightsNgramTable, build_layer_multipliers, find_nth_prime_after, splitmix64,
};
pub use pool::{
    AvgPool2d, GlobalAvgPool2d, MaxPool2d, RoiBox, Upsample2d, concat_channels, roi_align2d,
    roi_align2d_array,
};
pub use position::sinusoids;
pub use qsa::{PartialRope, QsaAttention, QsaCache, QsaConfig, QsaIndexer};
pub use vit::{
    IMAGENET_MEAN, IMAGENET_STD, VitBackbone, VitConfig, VitFeatures, interpolate_pos_embed_2d,
    normalize_imagenet_hwc,
};

/// 一次 im2col 或逐行运算的目标大小（f32 个数）：约 1 MB，留在 L2／L3 中。
const TILE_VALUES: usize = 1 << 18;
const MIN_TILE_ROWS: usize = 16;
const MAX_TILE_ROWS: usize = 512;

/// 每块多少行（每行 `width` 个值）。
fn tile_rows(width: usize) -> usize {
    (TILE_VALUES / width.max(1)).clamp(MIN_TILE_ROWS, MAX_TILE_ROWS)
}

/// 测试用的确定性数据：[−1, 1] 内。
#[cfg(test)]
pub(crate) fn test_values(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let mixed = (index as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(97));
            ((mixed >> 8) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "长度不同");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "第 {index} 个：{actual} != {expected}"
        );
    }
}
