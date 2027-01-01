//! 在 Vulkan 上运行 `nncoss-gpu-kernels` 编译出的 SPIR-V 内核。
//!
//! 内核用普通 Rust 编写，经 rustc、`nncoss-gpuc build` 与 LLVM 的 SPIR-V 后端编译（见 docs/gpu.md），
//! 生成的 SPIR-V 嵌在本 crate 里。Vulkan 在运行时动态加载，
//! 没有 Vulkan 的机器上 [`Gpu::new`] 返回错误，其余代码照常编译。macOS 上经 MoltenVK 运行。
//!
//! - [`GpuModel`]／[`GpuSession`]：在 GPU 上运行 INT8、Q4 与 f32 模型的 prefill 与 decode，逐位复现
//!   nncoss-llm 的 CPU 推理；
//! - [`nn`]：nncoss-nn 各种层（矩阵乘、卷积、归一化、激活、注意力……）的 GPU 执行，供所有模型共用；
//! - [`Q8Matvec`]：单独的 INT8 矩阵乘向量，用于测速。

use std::fmt;

mod device;
mod llm;
mod matvec;
pub mod nn;
#[cfg(test)]
mod tests;

pub use device::{
    Buffer, Gpu, Pipeline, Precision, Preference, Recorder, Recording, bytes_of, floats, words,
};
pub use llm::{GpuModel, GpuSession, MAX_CONTEXT, PREFILL_BATCH, SMALL_PREFILL, Stage, supports};
pub use matvec::{Q8Matvec, q8_matvec_reference};

/// 嵌入的内核：入口名、SPIR-V、每组线程数与绑定数。
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub entry: &'static str,
    pub spirv: &'static [u8],
    pub threads: u32,
    pub bindings: usize,
}

macro_rules! kernels {
    ($folder:literal, $($constant:ident = $entry:literal, $threads:literal, $bindings:literal;)*) => {
        $(
            pub const $constant: Kernel = Kernel {
                entry: $entry,
                spirv: include_bytes!(concat!("../kernels/", $folder, $entry, ".spv")),
                threads: $threads,
                bindings: $bindings,
            };
        )*
    };
}

kernels! { "wgsl/",
    // WGSL start
    DEQUANT_ROWS = "dequant_rows", 64, 3;
    DN_GATES = "dn_gates", 64, 6;
    DN_GATES_F64 = "dn_gates_f64", 64, 6;
    HC_ACT = "hc_act", 128, 3;
    HC_COMBINE = "hc_combine", 128, 5;
    HC_EXPAND = "hc_expand", 128, 3;
    HC_MIX = "hc_mix", 128, 4;
    KQUANT_BATCH = "kquant_batch", 64, 7;
    KQUANT_BATCH_DOT = "kquant_batch_dot", 64, 7;
    LINEAR_F32_FOLD = "linear_f32_fold", 64, 5;
    MOE_GATHER = "moe_gather", 64, 4;
    MOE_GROUPED_K = "moe_grouped_k", 64, 7;
    MOE_GROUPED_K_DOT = "moe_grouped_k_dot", 64, 7;
    MOE_GROUPED_K_BATCH = "moe_grouped_k_batch", 64, 7;
    MOE_GROUPED_K_BATCH_DOT = "moe_grouped_k_batch_dot", 64, 7;
    MOE_REDUCE = "moe_reduce", 64, 7;
    MOE_ROUTE = "moe_route", 64, 3;
    MOE_SWIGLU = "moe_swiglu", 64, 3;
    NNCOSS_GREEDY = "nncoss_greedy", 256, 3;
    PLE_GATE = "ple_gate", 64, 5;
    PLE_INDICES = "ple_indices", 64, 3;
    Q6K_HEAD = "q6k_head", 128, 7;
    Q6K_HEAD_DOT = "q6k_head_dot", 128, 7;
    QSA_ANGLES = "qsa_angles", 64, 3;
    QSA_EXTRACT = "qsa_extract", 128, 3;
    QSA_MEAN = "qsa_mean", 128, 3;
    QSA_RANK = "qsa_rank", 128, 4;
    QSA_ROPE = "qsa_rope", 128, 4;
    QSA_SCORES = "qsa_scores", 128, 5;
    QSA_SELECT = "qsa_select", 128, 3;
    QSA_SOFTMAX = "qsa_softmax", 128, 3;
    QSA_VALUE = "qsa_value", 128, 6;
    // WGSL end
}

kernels! { "",
    VECTOR_ADD = "vector_add", 64, 4;
    Q8_MATVEC_F32 = "q8_matvec_f32", 64, 5;
    PROBE_MATH = "probe_math", 64, 4;
    PROBE_SUBGROUP = "probe_subgroup", 64, 1;
    EMBED_BF16 = "embed_bf16", 256, 4;
    EMBED_F32 = "embed_f32", 256, 4;
    EMBED_Q8 = "embed_q8", 256, 5;
    RMS_NORM = "rms_norm", 256, 4;
    MATVEC_NORM = "matvec_norm", 256, 8;
    MATVEC_NORM32 = "matvec_norm32", 256, 8;
    MATVEC_NORM_SWIGLU = "matvec_norm_swiglu", 256, 8;
    MATVEC_NORM_SWIGLU32 = "matvec_norm_swiglu32", 256, 8;
    MATVEC_QUANTIZE_ADD = "matvec_quantize_add", 256, 8;
    MATVEC_QUANTIZE_ADD32 = "matvec_quantize_add32", 256, 8;
    MATVEC_MERGE_ADD = "matvec_merge_add", 256, 8;
    MATVEC_MERGE_ADD32 = "matvec_merge_add32", 256, 8;
    MATVEC_LOADED = "matvec_loaded", 256, 8;
    MATVEC_LOADED32 = "matvec_loaded32", 256, 8;
    BF16_MATVEC = "bf16_matvec", 64, 4;
    QK_ROPE_CACHE = "qk_rope_cache", 128, 6;
    ATTENTION = "attention", 128, 6;
    ATTENTION_GQA2 = "attention_gqa2", 128, 6;
    ATTENTION_PREFILL = "attention_prefill", 128, 6;
    NORM_ROWS = "norm_rows", 256, 6;
    SWIGLU_ROWS = "swiglu_rows", 64, 6;
    QUANTIZE_ROWS_Q8 = "quantize_rows_q8", 64, 6;
    FINISH_ROWS = "finish_rows", 128, 6;
    GEMM64 = "gemm64", 64, 8;
    GEMM64_ADD = "gemm64_add", 64, 8;
    GEMM32 = "gemm32", 64, 8;
    GEMM32_ADD = "gemm32_add", 64, 8;
    QK_ROPE_CACHE_F32 = "qk_rope_cache_f32", 128, 6;
    ATTENTION_F32 = "attention_f32", 128, 6;
    ATTENTION_PREFILL_F32 = "attention_prefill_f32", 128, 6;
    MERGE_ROWS = "merge_rows", 128, 4;
    DENSE_MATVEC = "dense_matvec", 256, 5;
    DENSE_MATVEC_ADD = "dense_matvec_add", 256, 5;
    DENSE_MATVEC_SWIGLU = "dense_matvec_swiglu", 256, 5;
    DENSE_GEMM = "dense_gemm", 256, 5;
    DENSE_GEMM_ADD = "dense_gemm_add", 256, 5;
    DENSE_GEMM_SWIGLU = "dense_gemm_swiglu", 256, 5;
    MATVEC_NORM_DOT = "matvec_norm_dot", 256, 8;
    MATVEC_NORM32_DOT = "matvec_norm32_dot", 256, 8;
    MATVEC_NORM_SWIGLU_DOT = "matvec_norm_swiglu_dot", 256, 8;
    MATVEC_NORM_SWIGLU32_DOT = "matvec_norm_swiglu32_dot", 256, 8;
    MATVEC_QUANTIZE_ADD_DOT = "matvec_quantize_add_dot", 256, 8;
    MATVEC_QUANTIZE_ADD32_DOT = "matvec_quantize_add32_dot", 256, 8;
    MATVEC_MERGE_ADD_DOT = "matvec_merge_add_dot", 256, 8;
    MATVEC_MERGE_ADD32_DOT = "matvec_merge_add32_dot", 256, 8;
    MATVEC_LOADED_DOT = "matvec_loaded_dot", 256, 8;
    MATVEC_LOADED32_DOT = "matvec_loaded32_dot", 256, 8;
    GEMM64_DOT = "gemm64_dot", 64, 8;
    GEMM64_ADD_DOT = "gemm64_add_dot", 64, 8;
    GEMM32_DOT = "gemm32_dot", 64, 8;
    GEMM32_ADD_DOT = "gemm32_add_dot", 64, 8;
    GEMM64_DOT32 = "gemm64_dot32", 128, 8;
    GEMM64_ADD_DOT32 = "gemm64_add_dot32", 128, 8;
    GEMM32_DOT32 = "gemm32_dot32", 128, 8;
    GEMM32_ADD_DOT32 = "gemm32_add_dot32", 128, 8;
    MATVEC_Q4_NORM = "matvec_q4_norm", 256, 8;
    MATVEC_Q4_NORM_SWIGLU = "matvec_q4_norm_swiglu", 256, 8;
    MATVEC_Q4_QUANTIZE_ADD = "matvec_q4_quantize_add", 256, 8;
    MATVEC_Q4_MERGE_ADD = "matvec_q4_merge_add", 256, 8;
    MATVEC_Q4_LOADED = "matvec_q4_loaded", 256, 8;
    MATVEC_Q4_NORM_DOT = "matvec_q4_norm_dot", 256, 8;
    MATVEC_Q4_NORM_SWIGLU_DOT = "matvec_q4_norm_swiglu_dot", 256, 8;
    MATVEC_Q4_QUANTIZE_ADD_DOT = "matvec_q4_quantize_add_dot", 256, 8;
    MATVEC_Q4_MERGE_ADD_DOT = "matvec_q4_merge_add_dot", 256, 8;
    MATVEC_Q4_LOADED_DOT = "matvec_q4_loaded_dot", 256, 8;
    QUANTIZE_ROWS_Q4 = "quantize_rows_q4", 64, 4;
    EMBED_Q4 = "embed_q4", 256, 5;
    GEMM_Q4 = "gemm_q4", 64, 7;
    GEMM_Q4_ADD = "gemm_q4_add", 64, 7;
    GEMM_Q4_SWIGLU = "gemm_q4_swiglu", 64, 7;
    GEMM_Q4_DOT = "gemm_q4_dot", 64, 7;
    GEMM_Q4_ADD_DOT = "gemm_q4_add_dot", 64, 7;
    GEMM_Q4_SWIGLU_DOT = "gemm_q4_swiglu_dot", 64, 7;
    NN_GEMM = "nn_gemm", 256, 5;
    NN_GEMM_FAST = "nn_gemm_fast", 256, 5;
    NN_GEMM_CONV1D = "nn_gemm_conv1d", 256, 5;
    NN_GEMM_CONV2D = "nn_gemm_conv2d", 256, 5;
    NN_GEMM_CONV2D_FAST = "nn_gemm_conv2d_fast", 256, 5;
    NN_GEMM_CONV2D_BATCH = "nn_gemm_conv2d_batch", 256, 5;
    NN_GEMM_CONV2D_BATCH_FAST = "nn_gemm_conv2d_batch_fast", 256, 5;
    NN_LAYER_NORM = "nn_layer_norm", 64, 5;
    NN_RMS_NORM = "nn_rms_norm", 64, 5;
    NN_GROUPED_RMS_NORM = "nn_grouped_rms_norm", 64, 5;
    NN_LAYER_NORM_FAST = "nn_layer_norm_fast", 64, 5;
    NN_RMS_NORM_FAST = "nn_rms_norm_fast", 64, 5;
    NN_RELU = "nn_relu", 256, 5;
    NN_GELU = "nn_gelu", 256, 5;
    NN_GELU_TANH = "nn_gelu_tanh", 256, 5;
    NN_SILU = "nn_silu", 256, 5;
    NN_SIGMOID = "nn_sigmoid", 256, 5;
    NN_GATED_IDENTITY = "nn_gated_identity", 256, 5;
    NN_GATED_RELU = "nn_gated_relu", 256, 5;
    NN_GATED_GELU = "nn_gated_gelu", 256, 5;
    NN_GATED_GELU_TANH = "nn_gated_gelu_tanh", 256, 5;
    NN_GATED_SILU = "nn_gated_silu", 256, 5;
    NN_GATED_SIGMOID = "nn_gated_sigmoid", 256, 5;
    NN_ADD = "nn_add", 256, 5;
    NN_ADD_SCALED = "nn_add_scaled", 256, 5;
    NN_SNAKE = "nn_snake", 256, 5;
    NN_CLAMP = "nn_clamp", 256, 5;
    NN_ROPE = "nn_rope", 256, 4;
    NN_ATTENTION = "nn_attention", 64, 6;
    NN_ATTENTION_FAST = "nn_attention_fast", 64, 6;
    NN_ATTENTION_TILED = "nn_attention_tiled", 64, 6;
    NN_ATTENTION_TILED_FAST = "nn_attention_tiled_fast", 64, 6;
    NN_ATTENTION_TILED64 = "nn_attention_tiled64", 128, 6;
    NN_ATTENTION_TILED64_FAST = "nn_attention_tiled64_fast", 128, 6;
    NN_CONV1D_SINGLE = "nn_conv1d_single", 256, 5;
    NN_DEPTHWISE1D = "nn_depthwise1d", 256, 5;
    NN_OVERLAP_ADD = "nn_overlap_add", 256, 4;
    NN_DEPTHWISE2D = "nn_depthwise2d", 256, 5;
    NN_MAX_POOL2D = "nn_max_pool2d", 256, 3;
    NN_AVG_POOL2D = "nn_avg_pool2d", 256, 3;
    NN_GLOBAL_AVG_POOL2D = "nn_global_avg_pool2d", 256, 3;
    NN_UPSAMPLE2D = "nn_upsample2d", 256, 3;
    NN_ROI_ALIGN2D = "nn_roi_align2d", 256, 4;
    NN_SLICE_CHANNELS = "nn_slice_channels", 256, 3;
    NN_SCATTER_CHANNELS = "nn_scatter_channels", 256, 3;
    NN_GROUP_NORM = "nn_group_norm", 64, 5;
    NN_DELTANET_STEP = "nn_deltanet_step", 64, 5;
    QUANTIZE_ROWS_Q8K = "quantize_rows_q8k", 64, 5;
    NN_MATVEC_Q4K = "nn_matvec_q4k", 64, 7;
    NN_MATVEC_Q5K = "nn_matvec_q5k", 64, 7;
    NN_MATVEC_Q6K = "nn_matvec_q6k", 64, 7;
}

#[derive(Debug)]
pub struct Error(pub(crate) String);

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
