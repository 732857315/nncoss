//! 跨 crate 共享的轻量格式与精度枚举（不绑定具体解码器或运行时）。

use crate::{Error, Result};

/// 写出模型时矩阵的存储精度。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritePrecision {
    F32,
    /// 全部矩阵（投影、嵌入与 LM Head）为 INT8，32 个元素一块，与 GGUF 的 Q8_0 相同；
    /// 文件约为 f32 的 28%，CPU 与 GPU 都能运行。
    Int8,
    /// 全部矩阵为对称 4-bit（每 32 列一组，约 4.25 bit／权重，最小二乘或 GPTQ 步长搜索）。
    Q4,
}

/// RoPE 的成对维度排布方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RopeMode {
    HalfSplit = 0,
    Interleaved = 1,
}

impl TryFrom<u32> for RopeMode {
    type Error = Error;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::HalfSplit),
            1 => Ok(Self::Interleaved),
            _ => Err(Error::Unsupported("RoPE 模式")),
        }
    }
}

/// KV Cache 的存储精度。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPrecision {
    F32,
    F16,
    /// 每个位置、每个 KV 头一个 f32 系数加 int8 数值，比 f16 少读约一半。
    I8,
}
