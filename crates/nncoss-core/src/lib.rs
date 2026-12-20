//! 吻灵枢（nncoss）零外部依赖的公共底层底座。
//!
//! 为 `nncoss-gpu`、`nncoss-nn`、`nncoss-llm` 与所有上层模型提供单一真相来源：
//! - [`math`]：跨原生、WASM 与 GPU 逐位一致的基础数学与半精度转换（`Bf16`、`f16`）；
//! - [`pool`]：统一的无锁窃取线程池（原生多线程、WASM 单线程，全仓共享同一线程池）；
//! - [`linear`]：F32 / BF16 的 AVX2 与 WASM SIMD128 矩阵乘与归约内核；
//! - [`q8`]、[`q4`]：分块 INT8（32/64）与分组 Q4 量化权重存储（[`Weight`]）及向量化点积核；
//! - [`storage`]：文件、内存与 WASM 宿主回调通用的随机字节读取抽象；
//! - [`sampler`]：可复现的贪心 / top-k / top-p / 推测校验采样器；
//! - [`format`]：跨 crate 共享的精度与位置编码枚举（[`WritePrecision`]、[`RopeMode`]、[`KvPrecision`]）。

#![deny(unsafe_op_in_unsafe_fn)]

pub mod dense;
pub mod error;
pub mod format;
pub mod gguf;
pub mod linear;
pub mod math;
pub mod mem;
pub mod pool;
pub mod q4;
pub mod q8;
pub mod sampler;
pub mod sha256;
pub mod storage;
pub mod verified;

pub use error::{Error, Result};
pub use format::{KvPrecision, RopeMode, WritePrecision};
pub use gguf::{GgmlType, Gguf, GgufMatrix};
pub use math::{Bf16, Scalar};
pub use q4::{Activation, Linear as LinearJob, Q4Matrix, Weight};
pub use q8::{Activation8, Q8Matrix};
pub use sampler::{Sampler, SamplingConfig};
pub use storage::{FileStorage, MemoryStorage, Storage, check_range};
