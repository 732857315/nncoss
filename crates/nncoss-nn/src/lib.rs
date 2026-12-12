//! nncoss-nn：各个模型共用的神经网络部件。模型的 crate（`nncoss-tts`、`nncoss-asr` 等）只描述
//! 部件怎样连接，权重读取、层的计算与解码器的加载都在这里，按张量的形状与配置工作，不针对
//! 某一个模型。
//!
//! - [`source`]：模型的来源，Hugging Face 的模型目录或 nncoss 模型包，配置、分词器与权重都经它读；
//! - [`package`]：nncoss 模型包（`.nncoss`，nncoss 所有模型的文件格式）的格式、读取与生成；
//! - [`llm`]：对话模型（decoder-only 语言模型）的模型包：由 HF 目录或解码器加分词器生成，加载；
//! - [`weights`]：safetensors 文件、Hugging Face 的分片（`*.index.json`）或模型包中的张量，
//!   [`Scope`] 加前缀；
//! - [`config`]：读 Hugging Face 的 JSON 配置；
//! - [`tokenizer`]：由 `tokenizer.json`，或由 `vocab.json` + `merges.txt` 组装字节级 BPE 分词器；
//! - [`chat_template`]：根据分词器自动识别与渲染聊天模板（ChatML、Llama 3、Mistral、Raw）；
//! - [`layers`]：线性层、一维／二维／转置卷积（步长、膨胀、填充、分组）、LayerNorm／RMSNorm、
//!   激活、SnakeBeta、嵌入与码本、多头注意力（RoPE、QK-norm、各种掩码）、MLP、Pre-norm 块、
//!   正弦位置编码；
//! - [`decoder`]：把 Llama／Qwen 结构的 HF 解码器逐层转成 nncoss-llm 模型（INT8 或 f32），
//!   用它的 KV 缓存推理；模型包中是转换好的模型，直接读入；
//! - [`gemm`]：分块的 f32 矩阵乘（也供 nncoss-train 的训练使用）；
//! - [`session`]：解码器在 CPU 或 GPU 上的会话（对话、语音识别与语音合成共用）；
//! - [`device`]：计算设备（CPU、GPU）与设备上的数组 [`Array`]：各种层的 `run` 在数组所在的
//!   设备上计算，模型的前向写一次就能在 CPU、GPU 与 WASM 上运行。
//!
//! 激活统一按时间主序存放：一维序列为 `[T][C]`（每个时间步一行），二维特征为 `[H][W][C]`。

pub mod chat_template;
pub mod clock;
pub mod config;
pub mod decoder;
pub mod device;
pub mod gemm;
pub mod layers;
pub mod llm;
pub mod math;
pub mod package;
pub mod safetensors;
pub mod session;
pub mod source;
pub mod storage;
pub mod task;
pub mod tensor;
pub mod tokenizer;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod wasm_random;
pub mod weights;

pub use chat_template::{ChatFormat, ChatMessage, QWEN_NO_THINKING};
pub use decoder::{DecoderShape, DecoderSpec, Embedding, Head, build_causal_lm, build_decoder};
pub use device::{
    Array, Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Param, WeightParam,
    supports_gpu,
};
pub use nncoss_llm::WritePrecision;
pub use package::{Content, Package, Packed, pack};
pub use session::{Decoder, DecoderSession};
pub use source::{MODEL_ROOT, Source, find_models, match_name, resolve_model};
pub use weights::{Bf16Tensor, Scope, Tensor, Weights};
