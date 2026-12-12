//! 随机读存储抽象：直接转导 [`nncoss_core::storage`]，供模型包、safetensors 与 GGUF 共用。

pub use nncoss_core::storage::{FileStorage, MemoryStorage, Storage, check_range};
