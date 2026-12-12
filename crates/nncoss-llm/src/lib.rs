#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
mod cache;
pub mod export;
mod matrix;
mod model;
mod ops;
mod session;
mod sparse;
#[cfg(feature = "synthetic")]
pub mod synthetic;
#[cfg(test)]
mod test_utils;

pub(crate) use nncoss_core::{math, pool, q4, q8};

pub use matrix::Matrix;
pub use model::{
    Config, F32Layer, HEADER_BYTES, INTERMEDIATE_SIZE_OFFSET, LAYER_COUNT_OFFSET, Model,
    ModelLoader, ModelWriter, TensorLayout, read_header, tensor_layout,
};
pub use nncoss_core::{
    Error, KvPrecision, Result, RopeMode, Sampler, SamplingConfig, WritePrecision,
};
pub use session::Session;
pub use sparse::InputSparsity;

pub const ABI_VERSION: u32 = 1;
pub const MODEL_FORMAT_VERSION: u32 = 1;
