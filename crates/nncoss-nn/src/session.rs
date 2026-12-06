//! 解码器（nncoss-llm 的模型）在某个设备上的会话。CPU 上是 nncoss-llm 的 `Session`，GPU 上是
//! nncoss-gpu 的 `GpuSession`（模型第一次在 GPU 上用到时上传），两者接口相同、结果逐位相同
//! （见 docs/gpu.md）。对话、语音识别的文本解码器与语音合成的 talker 都经这里，模型的 crate
//! 不必分别处理设备。
//!
//! GPU 不支持的模型（格式或尺寸超出内核的范围，见 nncoss-gpu 的 `supports`）在 CPU 上运行，
//! [`Decoder::gpu_unsupported`] 给出原因。

use std::sync::Arc;
#[cfg(nncoss_gpu)]
use std::sync::OnceLock;

use nncoss_llm::{Config, Model, Session};

use crate::device::Device;

/// 一个解码器模型，以及（用过 GPU 时）它在显存中的副本。
pub struct Decoder {
    model: Arc<Model>,
    #[cfg(nncoss_gpu)]
    gpu: OnceLock<Result<Arc<nncoss_gpu::GpuModel>, String>>,
}

impl From<Model> for Decoder {
    fn from(model: Model) -> Self {
        Self::new(Arc::new(model))
    }
}

impl Decoder {
    pub fn new(model: Arc<Model>) -> Self {
        Self {
            model,
            #[cfg(nncoss_gpu)]
            gpu: OnceLock::new(),
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn config(&self) -> &Config {
        self.model.config()
    }

    /// 显存中的模型（第一次调用时上传）。
    #[cfg(nncoss_gpu)]
    fn on_gpu(
        &self,
        context: &crate::device::Context,
    ) -> Result<Arc<nncoss_gpu::GpuModel>, String> {
        self.gpu
            .get_or_init(|| {
                nncoss_gpu::GpuModel::new(context.gpu(), &self.model)
                    .map(Arc::new)
                    .map_err(|error| error.to_string())
            })
            .clone()
    }

    /// 准备在 `device` 上运行：GPU 上现在就上传模型（不支持时什么也不做，之后在 CPU 上运行），
    /// 第一次运行不再包含上传的时间。
    pub fn prepare(&self, device: &Device) {
        let _ = self.gpu_unsupported(device);
    }

    /// 在 `device` 上运行时 GPU 不支持这个模型的原因（不支持时在 CPU 上运行）；在 CPU 上，或
    /// GPU 支持时为 None。
    pub fn gpu_unsupported(&self, device: &Device) -> Option<String> {
        match device {
            Device::Cpu => None,
            #[cfg(nncoss_gpu)]
            Device::Gpu(context) => self.on_gpu(context).err(),
        }
    }

    /// 在 `device` 上的会话，最多 `max_context` 个位置（0 为模型的上限；GPU 上不超过
    /// [`gpu_context_limit`]）。
    pub fn session(&self, device: &Device, max_context: usize) -> Result<DecoderSession, String> {
        let maximum = if max_context == 0 {
            self.config().max_context
        } else {
            max_context
        };
        match device {
            #[cfg(nncoss_gpu)]
            Device::Gpu(context) => {
                if let Ok(model) = self.on_gpu(context) {
                    let capacity = maximum.min(gpu_context_limit());
                    return nncoss_gpu::GpuSession::new(model, capacity)
                        .map(|session| DecoderSession::Gpu(Box::new(session)))
                        .map_err(|error| error.to_string());
                }
                self.cpu_session(maximum)
            }
            _ => self.cpu_session(maximum),
        }
    }

    fn cpu_session(&self, max_context: usize) -> Result<DecoderSession, String> {
        Session::new(self.model.clone(), max_context)
            .map(|session| DecoderSession::Cpu(Box::new(session)))
            .map_err(|error| error.to_string())
    }
}

/// GPU 上一个会话最多的位置数。
pub fn gpu_context_limit() -> usize {
    #[cfg(nncoss_gpu)]
    {
        nncoss_gpu::MAX_CONTEXT
    }
    #[cfg(not(nncoss_gpu))]
    {
        0
    }
}

/// 一个上下文（KV Cache）。
pub enum DecoderSession {
    Cpu(Box<Session>),
    #[cfg(nncoss_gpu)]
    Gpu(Box<nncoss_gpu::GpuSession>),
}

macro_rules! each {
    ($self:ident, $session:ident => $body:expr) => {
        match $self {
            DecoderSession::Cpu($session) => $body.map_err(|error| error.to_string()),
            #[cfg(nncoss_gpu)]
            DecoderSession::Gpu($session) => $body.map_err(|error| error.to_string()),
        }
    };
}

impl DecoderSession {
    pub fn is_gpu(&self) -> bool {
        !matches!(self, Self::Cpu(_))
    }

    /// 已经处理的位置数。
    pub fn position(&self) -> usize {
        match self {
            Self::Cpu(session) => session.position(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.position(),
        }
    }

    /// 最多的位置数。
    pub fn capacity(&self) -> usize {
        match self {
            Self::Cpu(session) => session.max_context(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.capacity(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Cpu(session) => session.reset(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.reset(),
        }
    }

    /// 是否计算 logits（默认计算）：只需要隐藏状态时关掉。
    pub fn set_compute_logits(&mut self, enabled: bool) {
        match self {
            Self::Cpu(session) => session.set_compute_logits(enabled),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.set_compute_logits(enabled),
        }
    }

    /// 每一步都要用隐藏状态时打开：GPU 上与这一步一起读回，省去一次提交（CPU 上本来就有）。
    pub fn set_capture_hidden(&mut self, enabled: bool) {
        match self {
            Self::Cpu(_) => {
                let _ = enabled;
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.set_capture_hidden(enabled),
        }
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        each!(self, session => session.prefill(tokens))
    }

    pub fn decode(&mut self, token: u32) -> Result<(), String> {
        each!(self, session => session.decode(token))
    }

    /// 每个位置的输入直接是嵌入向量（hidden 个值一个位置）。
    pub fn prefill_embeddings(&mut self, embeddings: &[f32]) -> Result<(), String> {
        each!(self, session => session.prefill_embeddings(embeddings))
    }

    pub fn decode_embedding(&mut self, embedding: &[f32]) -> Result<(), String> {
        each!(self, session => session.decode_embedding(embedding))
    }

    /// 下一个 token 的 logits。
    pub fn last_logits(&self) -> Result<&[f32], String> {
        each!(self, session => session.last_logits())
    }

    /// 最后一个位置经过最终 RMSNorm 的隐藏状态。
    pub fn hidden_state(&mut self) -> Result<&[f32], String> {
        each!(self, session => session.hidden_state())
    }
}
