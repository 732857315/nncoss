//! nncoss-nn：各个模型共用的神经网络部件。模型的 crate（`nncoss-llm`、`nncoss-vision`、
//! `nncoss-tts`、`nncoss-asr` 等）只描述部件怎样连接，权重读取、通用层计算、分词与聊天模板都在这里，
//! 按张量的形状与配置工作，不针对某一个模型。
//!
//! - [`source`]：模型的来源，Hugging Face 模型目录、`.nncoss` 模型包或 `.gguf` 文件，配置、分词器与权重都经它读；
//! - [`package`]：nncoss 模型包（`.nncoss`，nncoss 所有模型的文件格式）的格式、读取与生成；
//! - [`weights`]：safetensors 文件、Hugging Face 的分片（`*.index.json`）或模型包中的张量，
//!   [`Scope`] 加前缀；
//! - [`config`]：读 Hugging Face 的 JSON 配置；
//! - [`tokenizer`]：由 `tokenizer.json`，或由 `vocab.json` + `merges.txt` 组装字节级 BPE 分词器；
//! - [`chat_template`]：根据分词器自动识别与渲染聊天模板（ChatML、Llama 3、Mistral、Raw）；
//! - [`layers`]：量化感知线性层、一维／二维／转置／因果卷积、池化／上采样／RoIAlign、LayerNorm／RMSNorm／分组与门控范数、
//!   激活、SnakeBeta、嵌入与码本、多头注意力、QSA 稀疏注意力、Gated DeltaNet、HyperConnection、
//!   SparseMoe、N-gram PLE、MLP、Pre-norm 块与正弦位置编码；
//! - [`gemm`]：分块的 f32 矩阵乘（也供 nncoss-train 的训练使用）；
//! - [`device`]：计算设备（CPU、GPU、Hybrid）与设备上的数组 [`Array`]：各种层的 `run` 在数组所在的
//!   设备上计算，模型的前向写一次就能在 CPU、GPU 与 WASM 上运行。
//!
//! 激活统一按时间主序存放：一维序列为 `[T][C]`（每个时间步一行），二维特征为 `[H][W][C]`。

pub mod autograd;
pub mod chat_template;
pub mod clock;
pub mod config;
pub mod device;
pub mod extension;
pub mod gemm;
pub mod layers;
pub mod math;
pub mod onnx;
pub mod package;
pub mod safetensors;
pub mod source;
pub mod storage;
pub mod task;
pub mod tensor;
#[cfg(feature = "tokenizer")]
pub mod tokenizer;
#[cfg(all(feature = "tokenizer", target_arch = "wasm32", target_os = "unknown"))]
mod wasm_random;
pub mod weights;

pub use chat_template::{ChatFormat, ChatMessage, QWEN_NO_THINKING};
pub use device::{
    Array, Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Param, WeightParam,
    supports_gpu,
};
pub use nncoss_core::WritePrecision;
pub use package::{
    Content, ExpertPagesEntry, ExpertPagesSpec, Package, PackageBuilder, Packed, QuantEncoding,
    QuantTensorEntry, pack,
};
pub use source::{MODEL_ROOT, Source, find_models, match_name, resolve_model};
pub use weights::{Bf16Tensor, Scope, Tensor, Weights};
