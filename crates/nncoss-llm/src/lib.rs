#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
mod cache;
mod error;
pub mod export;
mod math;
mod matrix;
mod model;
mod ops;
mod pool;
mod q4;
mod q8;
mod sampler;
mod session;
mod sparse;
#[cfg(feature = "synthetic")]
pub mod synthetic;
#[cfg(test)]
mod test_utils;

pub use cache::KvPrecision;
pub use error::Error;
pub use matrix::Matrix;
pub use model::{
    Config, F32Layer, HEADER_BYTES, INTERMEDIATE_SIZE_OFFSET, LAYER_COUNT_OFFSET, Model,
    ModelLoader, ModelWriter, RopeMode, TensorLayout, WritePrecision, read_header, tensor_layout,
};
pub use sampler::{Sampler, SamplingConfig};
pub use session::Session;
pub use sparse::InputSparsity;

pub type Result<T> = std::result::Result<T, Error>;

pub const ABI_VERSION: u32 = 1;
pub const MODEL_FORMAT_VERSION: u32 = 1;
