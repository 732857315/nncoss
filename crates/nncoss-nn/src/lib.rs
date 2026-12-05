//! nncoss-nn：各个模型共用的神经网络部件。模型的 crate（`nncoss-tts`、`nncoss-asr` 等）只描述
//! 部件怎样连接，权重读取、层的计算与解码器的加载都在这里，按张量的形状与配置工作，不针对
//! 某一个模型。
//!
//! - [`weights`]：safetensors 文件或 Hugging Face 的分片（`*.index.json`），[`Scope`] 加前缀；
//! - [`config`]：读 Hugging Face 的 JSON 配置；
//! - [`tokenizer`]：由 `tokenizer.json`，或由 `vocab.json` + `merges.txt` 组装字节级 BPE 分词器；
//! - [`layers`]：线性层、一维／二维／转置卷积（步长、膨胀、填充、分组）、LayerNorm／RMSNorm、
//!   激活、SnakeBeta、嵌入与码本、多头注意力（RoPE、QK-norm、各种掩码）、MLP、Pre-norm 块、
//!   正弦位置编码；
//! - [`decoder`]：把 Llama／Qwen 结构的 HF 解码器逐层转成 nncoss-llm 模型（INT8 或 f32），
//!   用它的 KV 缓存推理；
//! - [`gemm`]：分块的 f32 矩阵乘（也供 nncoss-train 的训练使用）。
//!
//! 激活统一按时间主序存放：一维序列为 `[T][C]`（每个时间步一行），二维特征为 `[H][W][C]`。

pub mod config;
pub mod decoder;
pub mod gemm;
pub mod layers;
pub mod safetensors;
pub mod tensor;
pub mod tokenizer;
pub mod weights;

pub use decoder::{DecoderShape, DecoderSpec, Head, build_causal_lm, build_decoder};
pub use nncoss_llm::WritePrecision;
pub use weights::{Scope, Tensor, Weights};
