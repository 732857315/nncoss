//! 吻灵枢（nncoss）统一因果语言模型引擎。
//!
//! 整合两条互补执行路径于同一个 crate 与同一套 [`Decoder`]／[`DecoderSession`]／[`TextModel`] 接口：
//! - 稠密融合快路径（[`Model`]／[`Session`]）：标准 Llama / Qwen2 / Qwen3 解码器，支持
//!   INT8 / Q4 / F32、输入稀疏化、推测解码、`nncoss-gpu` 全图命令录制与兼容 C/WASM ABI；
//! - 架构驱动模块化路径（[`ModularModel`]／[`ModularSession`]）：由 `config.json` 与
//!   `nncoss-nn` 量化感知通用层组装，覆盖 Qwen4-MoE 等混合注意力／MoE／HyperConnection／PLE 架构，
//!   在 CPU、GPU 与 WASM 上统一执行。

#![deny(unsafe_op_in_unsafe_fn)]

mod cache;
pub mod decoder;
pub mod export;
pub mod gguf;
#[cfg(not(target_arch = "wasm32"))]
pub mod gptq;
pub mod hf;
mod matrix;
pub mod mmproj;
mod model;
pub mod modular;
#[cfg(not(target_arch = "wasm32"))]
pub mod ncnn;
mod ops;
pub mod package_io;
mod session;
mod sparse;
#[cfg(feature = "synthetic")]
pub mod synthetic;
pub mod task;
#[cfg(test)]
mod test_utils;

pub(crate) use nncoss_core::{math, pool, q4, q8};

pub use decoder::{Decoder, DecoderSession, gpu_context_limit};
pub use gguf::{
    gguf_eos_ids, inspect_gguf_config, load_gguf_decoder, load_gguf_decoder_with_budget,
};
pub use hf::{DecoderShape, DecoderSpec, Embedding, Head, build_causal_lm, build_decoder};
pub use matrix::Matrix;
pub use mmproj::{EncodedImage, VisionProjector, VisionProjectorConfig};
pub use model::{
    Config, F32Layer, HEADER_BYTES, INTERMEDIATE_SIZE_OFFSET, LAYER_COUNT_OFFSET,
    MODEL_FORMAT_VERSION, Model, ModelLoader, ModelWriter, TensorLayout, read_header,
    tensor_layout,
};
pub use modular::{ModularConfig, ModularModel, ModularSession, is_modular_config};
pub use nncoss_core::{
    Error, KvPrecision, Result, RopeMode, Sampler, SamplingConfig, WritePrecision,
};
pub use package_io::{
    PackPrecision, inspect_quant_package, load_quant_package_decoder, pack_gguf,
    pack_gguf_with_options,
};
#[cfg(nncoss_gpu)]
pub use session::HybridDense;
pub use session::Session;
pub use sparse::InputSparsity;
pub use task::{
    DECODER, InspectSummary, KIND, TOKENIZER, TextModel, WEIGHTS, assemble, decoder_bytes, inspect,
    inspect_summary, load, load_any, load_any_decoder, load_decoder, load_task, pack,
    replace_decoder, replace_decoder_with_extra,
};

pub const ABI_VERSION: u32 = 1;
