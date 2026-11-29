//! 在 Vulkan 上运行 `nncoss-gpu-kernels` 编译出的 SPIR-V 内核。
//!
//! 内核用普通 Rust 编写，经 rustc、`nncoss-gpuc` 与 LLVM 的 SPIR-V 后端编译（见 docs/gpu.md 与
//! tools/build_gpu_kernels.py），生成的 SPIR-V 嵌在本 crate 里。Vulkan 在运行时动态加载，
//! 没有 Vulkan 的机器上 [`Gpu::new`] 返回错误，其余代码照常编译。macOS 上经 MoltenVK 运行。
//!
//! - [`GpuModel`]／[`GpuSession`]：在 GPU 上做 INT8 模型的 decode，逐位复现 nncoss-llm 的 CPU 推理；
//! - [`Q8Matvec`]：单独的 INT8 矩阵乘向量，用于测速。

use std::fmt;

mod device;
mod llm;
mod matvec;
#[cfg(test)]
mod tests;

pub use device::{Buffer, Gpu, Pipeline, Preference, Recorder, Recording, bytes_of, floats, words};
pub use llm::{GpuModel, GpuSession, Stage};
pub use matvec::{Q8Matvec, q8_matvec_reference};

/// 嵌入的内核：入口名、SPIR-V、每组线程数与绑定数。
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub entry: &'static str,
    pub spirv: &'static [u8],
    pub threads: u32,
    pub bindings: usize,
}

macro_rules! kernels {
    ($($constant:ident = $entry:literal, $threads:literal, $bindings:literal;)*) => {
        $(
            pub const $constant: Kernel = Kernel {
                entry: $entry,
                spirv: include_bytes!(concat!("../kernels/", $entry, ".spv")),
                threads: $threads,
                bindings: $bindings,
            };
        )*
    };
}

kernels! {
    VECTOR_ADD = "vector_add", 64, 4;
    Q8_MATVEC_F32 = "q8_matvec_f32", 64, 5;
    PROBE_MATH = "probe_math", 64, 4;
    PROBE_SUBGROUP = "probe_subgroup", 64, 1;
    EMBED_BF16 = "embed_bf16", 256, 4;
    EMBED_F32 = "embed_f32", 256, 4;
    EMBED_Q8 = "embed_q8", 256, 5;
    RMS_NORM = "rms_norm", 256, 6;
    SWIGLU_QUANTIZE = "swiglu_quantize", 64, 6;
    Q8_MATVEC = "q8_matvec", 64, 7;
    BF16_MATVEC = "bf16_matvec", 64, 4;
    QK_ROPE_CACHE = "qk_rope_cache", 128, 6;
    ATTENTION = "attention", 128, 6;
    ATTENTION_FINISH = "attention_finish", 128, 7;
}

#[derive(Debug)]
pub struct Error(pub(crate) String);

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
