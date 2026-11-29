#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
mod cache;
mod error;
pub mod export;
mod math;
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
pub use model::{
    Config, HEADER_BYTES, Model, ModelLoader, RopeMode, TensorLayout, read_header, tensor_layout,
};
pub use sampler::{Sampler, SamplingConfig};
pub use session::Session;
pub use sparse::InputSparsity;

pub type Result<T> = std::result::Result<T, Error>;

pub const ABI_VERSION: u32 = 1;
pub const MODEL_FORMAT_VERSION: u32 = 1;
