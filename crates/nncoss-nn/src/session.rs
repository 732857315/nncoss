//! 解码器（nncoss-llm 的模型）在某个设备上的会话。CPU 上是 nncoss-llm 的 `Session`，GPU 上是
//! nncoss-gpu 的 `GpuSession`（模型第一次在 GPU 上用到时上传），两者接口相同、结果逐位相同
//! （见 docs/gpu.md）。对话、语音识别的文本解码器与语音合成的 talker 都经这里，模型的 crate
//! 不必分别处理设备。
//!
//! GPU 不支持的模型（格式或尺寸超出内核的范围，见 nncoss-gpu 的 `supports`）在 CPU 上运行，
//! [`Decoder::gpu_unsupported`] 给出原因。
//!
//! GPU 上建立会话要分配显存、录制命令（Qwen3-0.6B 约 0.1 s），所以用完的会话留给下一次复用：
//! [`Decoder`] 保留最多 [`IDLE_SESSIONS`] 个空闲的会话，容量按 256 个位置取整以便复用。

use std::sync::Arc;
#[cfg(nncoss_gpu)]
use std::sync::{Mutex, Weak};

use nncoss_llm::{Config, Model, SamplingConfig, Session};

use crate::device::Device;

/// 每个解码器最多保留的空闲 GPU 会话。
pub const IDLE_SESSIONS: usize = 2;

/// GPU 会话的容量取整到这个数的倍数（注意力每段的位置数），不同长度的请求可以复用同一个会话。
#[cfg(nncoss_gpu)]
const GPU_CONTEXT_STEP: usize = 256;

#[cfg(nncoss_gpu)]
type Idle = Mutex<Vec<Box<nncoss_gpu::GpuSession>>>;
#[cfg(nncoss_gpu)]
type GpuCacheSlot = Option<(usize, Result<Arc<nncoss_gpu::GpuModel>, String>)>;

/// 一个解码器模型，以及（用过 GPU 时）它在显存中的副本与空闲的会话。
pub struct Decoder {
    config: Config,
    /// 常驻主机内存的权重；经 [`Decoder::into_gpu_only`] 仅保留显存副本时为 None。
    model: Option<Arc<Model>>,
    #[cfg(nncoss_gpu)]
    gpu: Mutex<GpuCacheSlot>,
    #[cfg(nncoss_gpu)]
    idle: Arc<Idle>,
}

impl From<Model> for Decoder {
    fn from(model: Model) -> Self {
        Self::new(Arc::new(model))
    }
}

impl Decoder {
    pub fn new(model: Arc<Model>) -> Self {
        let config = model.config().clone();
        Self {
            config,
            model: Some(model),
            #[cfg(nncoss_gpu)]
            gpu: Mutex::new(None),
            #[cfg(nncoss_gpu)]
            idle: Arc::default(),
        }
    }

    /// 把权重上传到 GPU 后立即释放主机内存中的副本（适合纯 GPU 对话，避免双倍内存占用）。
    pub fn into_gpu_only(model: Model, device: &Device) -> Result<Self, String> {
        #[cfg(nncoss_gpu)]
        {
            let Device::Gpu(context) = device else {
                return Err("into_gpu_only 需要 GPU 设备".into());
            };
            let config = model.config().clone();
            let uploaded = Arc::new(
                nncoss_gpu::GpuModel::new(context.gpu(), &model)
                    .map_err(|error| error.to_string())?,
            );
            let id = context.gpu().device_id();
            drop(model);
            Ok(Self {
                config,
                model: None,
                gpu: Mutex::new(Some((id, Ok(uploaded)))),
                idle: Arc::default(),
            })
        }
        #[cfg(not(nncoss_gpu))]
        {
            let _ = (model, device);
            Err("这个平台（WASM）没有 GPU".into())
        }
    }

    pub fn model(&self) -> Option<&Arc<Model>> {
        self.model.as_ref()
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 取嵌入表的第 `token` 行写入 `output`（需要保留主机权重副本）。
    pub fn embedding_into(&self, token: u32, output: &mut [f32]) -> Result<(), String> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| "该解码器仅保留了 GPU 显存副本，无法在主机上查嵌入表".to_string())?;
        model
            .embedding_into(token, output)
            .map_err(|error| error.to_string())
    }

    /// 显存中的模型（第一次在该设备上调用时上传；切换设备时自动对应缓存）。
    #[cfg(nncoss_gpu)]
    fn on_gpu(
        &self,
        context: &crate::device::Context,
    ) -> Result<Arc<nncoss_gpu::GpuModel>, String> {
        let id = context.gpu().device_id();
        let mut guard = self.gpu.lock().unwrap_or_else(|error| error.into_inner());
        if let Some((cached, result)) = guard.as_ref()
            && *cached == id
        {
            return result.clone();
        }
        let Some(model) = self.model.as_ref() else {
            return Err("该解码器仅保留了另一块 GPU 上的权重副本".into());
        };
        let result = nncoss_gpu::GpuModel::new(context.gpu(), model)
            .map(Arc::new)
            .map_err(|error| error.to_string());
        *guard = Some((id, result.clone()));
        result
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
    /// [`gpu_context_limit`]，并取整到 256 的倍数）。GPU 不支持时自动回退 CPU（若主机副本存在）。
    pub fn session(&self, device: &Device, max_context: usize) -> Result<DecoderSession, String> {
        self.open_session(device, max_context, true)
    }

    /// 同 [`Self::session`]，但在 GPU 设备上绝不静默回退到 CPU。
    pub fn session_strict(
        &self,
        device: &Device,
        max_context: usize,
    ) -> Result<DecoderSession, String> {
        self.open_session(device, max_context, false)
    }

    fn open_session(
        &self,
        device: &Device,
        max_context: usize,
        allow_fallback: bool,
    ) -> Result<DecoderSession, String> {
        let maximum = if max_context == 0 {
            self.config.max_context
        } else {
            max_context
        };
        match device {
            #[cfg(nncoss_gpu)]
            Device::Gpu(context) => match self.on_gpu(context) {
                Ok(model) => {
                    let capacity = maximum
                        .next_multiple_of(GPU_CONTEXT_STEP)
                        .min(self.config.max_context)
                        .min(gpu_context_limit());
                    let session = match self.take_idle(capacity) {
                        Some(session) => session,
                        None => Box::new(
                            nncoss_gpu::GpuSession::new(model, capacity)
                                .map_err(|error| error.to_string())?,
                        ),
                    };
                    Ok(DecoderSession::Gpu(GpuSession {
                        session: Some(session),
                        idle: Arc::downgrade(&self.idle),
                    }))
                }
                Err(error) if !allow_fallback || self.model.is_none() => Err(error),
                Err(_) => self.cpu_session(maximum),
            },
            _ => {
                let _ = allow_fallback;
                self.cpu_session(maximum)
            }
        }
    }

    /// 容量至少为 `capacity` 的空闲会话中最小的一个，回到初始状态。
    #[cfg(nncoss_gpu)]
    fn take_idle(&self, capacity: usize) -> Option<Box<nncoss_gpu::GpuSession>> {
        let mut idle = self.idle.lock().unwrap_or_else(|error| error.into_inner());
        let index = (0..idle.len())
            .filter(|&index| idle[index].capacity() >= capacity)
            .min_by_key(|&index| idle[index].capacity())?;
        let mut session = idle.swap_remove(index);
        session.reset();
        session.set_compute_logits(true);
        session.set_capture_hidden(false);
        Some(session)
    }

    fn cpu_session(&self, max_context: usize) -> Result<DecoderSession, String> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| "该解码器仅保留了 GPU 显存副本，无法创建 CPU 会话".to_string())?;
        Session::new(model.clone(), max_context)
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
    Gpu(GpuSession),
}

/// GPU 上的会话：丢弃时回到 [`Decoder`] 的空闲会话中（解码器已经丢弃时直接释放）。
#[cfg(nncoss_gpu)]
pub struct GpuSession {
    session: Option<Box<nncoss_gpu::GpuSession>>,
    idle: Weak<Idle>,
}

#[cfg(nncoss_gpu)]
impl std::ops::Deref for GpuSession {
    type Target = nncoss_gpu::GpuSession;

    fn deref(&self) -> &Self::Target {
        self.session.as_ref().expect("丢弃前一直存在")
    }
}

#[cfg(nncoss_gpu)]
impl std::ops::DerefMut for GpuSession {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session.as_mut().expect("丢弃前一直存在")
    }
}

#[cfg(nncoss_gpu)]
impl Drop for GpuSession {
    fn drop(&mut self) {
        let (Some(session), Some(idle)) = (self.session.take(), self.idle.upgrade()) else {
            return;
        };
        let mut idle = idle.lock().unwrap_or_else(|error| error.into_inner());
        idle.push(session);
        if idle.len() > IDLE_SESSIONS {
            // 留下容量最大的几个：它们能接住任何较短的请求。
            let smallest = (0..idle.len())
                .min_by_key(|&index| idle[index].capacity())
                .expect("不为空");
            idle.swap_remove(smallest);
        }
    }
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

    /// CPU 会话的可变引用（设置 KV 精度、输入稀疏化或推测解码等 CPU 专属选项时使用）。
    pub fn as_cpu_mut(&mut self) -> Option<&mut Session> {
        match self {
            Self::Cpu(session) => Some(session),
            #[cfg(nncoss_gpu)]
            Self::Gpu(_) => None,
        }
    }

    /// 统一的流式生成（CPU 复用 `Session::generate_with` 以保留推测解码与稀疏化，GPU 走同步循环）：
    /// prefill `prompt` 后逐个采样并回调 `on_token`，回调返回 false 或遇到 `eos` 时停止，
    /// 所有返回的非 EOS token 均已提交进 KV Cache。
    pub fn generate_with(
        &mut self,
        sampling: SamplingConfig,
        seed: u64,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: &[u32],
        #[cfg_attr(not(nncoss_gpu), allow(unused_mut))] mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, String> {
        match self {
            Self::Cpu(session) => {
                session
                    .set_sampler(sampling, seed)
                    .map_err(|error| error.to_string())?;
                session
                    .generate_with(prompt, max_new_tokens, eos, on_token)
                    .map_err(|error| error.to_string())
            }
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => {
                let mut sampler =
                    nncoss_llm::Sampler::new(sampling, seed).map_err(|error| error.to_string())?;
                session.prefill(prompt).map_err(|error| error.to_string())?;
                let mut generated = Vec::new();
                while generated.len() < max_new_tokens {
                    let logits = session.last_logits().map_err(|error| error.to_string())?;
                    let token = sampler.sample(logits).map_err(|error| error.to_string())?;
                    if eos.contains(&token) {
                        break;
                    }
                    generated.push(token);
                    let keep_going = on_token(token);
                    session.decode(token).map_err(|error| error.to_string())?;
                    if !keep_going {
                        break;
                    }
                }
                Ok(generated)
            }
        }
    }
}

#[cfg(all(test, nncoss_gpu))]
mod tests {
    use super::*;
    use nncoss_llm::RopeMode;
    use nncoss_llm::synthetic::{SyntheticSpec, SyntheticWeights};

    const SPEC: SyntheticSpec = SyntheticSpec {
        vocab: 300,
        hidden: 128,
        intermediate: 256,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        max_context: 1024,
        tied: false,
        qkv_bias: false,
        qk_norm: true,
        rope_mode: RopeMode::HalfSplit,
        rope_theta: 1_000_000.0,
        seed: 0x5e55,
    };

    fn greedy(session: &mut DecoderSession, prompt: &[u32], steps: usize) -> Vec<Vec<f32>> {
        session.prefill(prompt).unwrap();
        let mut all = Vec::new();
        for _ in 0..steps {
            let logits = session.last_logits().unwrap().to_vec();
            let best = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap();
            all.push(logits);
            session.decode(best as u32).unwrap();
        }
        all
    }

    /// 用完的 GPU 会话留给下一次：复用的会话从空的上下文开始，设置回到默认，结果与 CPU 相同；
    /// 最多留 IDLE_SESSIONS 个，容量按 256 取整。
    #[test]
    fn gpu_sessions_are_reused_from_a_clean_state() {
        let device = match Device::gpu() {
            Ok(device) => device,
            Err(error) => {
                assert!(
                    std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                    "要求 GPU：{error}"
                );
                eprintln!("跳过：{error}");
                return;
            }
        };
        let Device::Gpu(context) = &device else {
            unreachable!()
        };
        let exact = context.gpu().bit_exact();
        let decoder = Decoder::from(SPEC.model(SyntheticWeights::Q4));
        let prompt = [3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46];
        let mut cpu = decoder.session(&Device::Cpu, 64).unwrap();
        let expected = greedy(&mut cpu, &prompt, 6);
        let compare = |got: &[Vec<f32>]| {
            for (step, (a, b)) in expected.iter().zip(got).enumerate() {
                if exact {
                    assert!(
                        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "第 {step} 步的 logits 与 CPU 不同"
                    );
                } else {
                    let peak = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let error = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                    assert!(error <= 0.05 * peak, "第 {step} 步的 logits 相差 {error}");
                }
            }
        };
        let mut first = decoder.session(&device, 64).unwrap();
        assert!(first.is_gpu());
        assert_eq!(first.capacity(), 256, "容量按 256 取整");
        // 改掉设置并留下内容，复用时应当回到默认。
        first.set_capture_hidden(true);
        first.set_compute_logits(false);
        first.prefill(&prompt[..4]).unwrap();
        drop(first);
        let mut second = decoder.session(&device, 30).unwrap();
        assert_eq!(second.position(), 0, "复用的会话从空的上下文开始");
        assert_eq!(second.capacity(), 256, "复用了容量 256 的会话");
        compare(&greedy(&mut second, &prompt, 6));
        // 同时用的会话不共享；放回时最多留 IDLE_SESSIONS 个。
        let mut third = decoder.session(&device, 300).unwrap();
        assert_eq!(third.capacity(), 512);
        compare(&greedy(&mut third, &prompt, 6));
        let fourth = decoder.session(&device, 10).unwrap();
        drop((second, third, fourth));
        assert_eq!(decoder.idle.lock().unwrap().len(), IDLE_SESSIONS);
        let largest = decoder.session(&device, 400).unwrap();
        assert_eq!(largest.capacity(), 512, "留下的是容量大的会话");
    }
}
