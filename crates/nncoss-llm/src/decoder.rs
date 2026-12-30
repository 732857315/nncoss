//! 统一解码器与会话抽象（[`Decoder`] / [`DecoderSession`]）。
//!
//! 屏蔽底层两条执行路径的差异，为对话（`nncoss-chat`）、语音识别（`nncoss-asr`）、语音合成
//! （`nncoss-tts`）与统一运行时（`nncoss-runtime`）提供同一套设备无关接口：
//! - **稠密融合快路径**（[`Model`]）：Llama / Qwen2 / Qwen3 等标准稠密解码器，CPU 走融合
//!   [`Session`]（含推测解码与输入稀疏化），GPU 走 `nncoss-gpu` 全图命令录制与会话复用池；
//! - **模块化混合／MoE 路径**（[`ModularModel`]）：Qwen4-MoE 等含 DeltaNet / QSA / Hyper /
//!   SparseMoE / PLE 的架构，经 `nncoss-nn` 量化感知通用层统一运行于 CPU、GPU 与 WASM。

use std::sync::Arc;
#[cfg(nncoss_gpu)]
use std::sync::{Mutex, Weak};

use nncoss_nn::device::Device;

use crate::modular::{ModularModel, ModularSession};
use crate::{Config, Model, Sampler, SamplingConfig, Session};

/// 每个稠密解码器最多保留的空闲 GPU 会话。
pub const IDLE_SESSIONS: usize = 2;

/// GPU 会话的容量取整到这个数的倍数（注意力每段的位置数），不同长度的请求可以复用同一个会话。
#[cfg(nncoss_gpu)]
const GPU_CONTEXT_STEP: usize = 256;

#[cfg(nncoss_gpu)]
type Idle = Mutex<Vec<(usize, Box<nncoss_gpu::GpuSession>)>>;
#[cfg(nncoss_gpu)]
#[derive(Default)]
struct GpuCache {
    current: Option<Arc<nncoss_gpu::GpuModel>>,
    // 其它设备只保留弱引用。活跃或空闲会话仍持有权重时，切回去无需再次上传。
    previous: std::collections::HashMap<usize, Weak<nncoss_gpu::GpuModel>>,
}
#[cfg(nncoss_gpu)]
type HybridCacheSlot = Option<(usize, Result<Arc<crate::session::HybridDense>, String>)>;

enum Backend {
    Dense {
        /// 常驻主机内存的权重；经 [`Decoder::into_gpu_only`] 仅保留显存副本时为 None。
        model: Option<Arc<Model>>,
        #[cfg(nncoss_gpu)]
        gpu: Mutex<GpuCache>,
        #[cfg(nncoss_gpu)]
        hybrid: Mutex<HybridCacheSlot>,
        #[cfg(nncoss_gpu)]
        idle: Arc<Idle>,
    },
    Modular(Arc<ModularModel>),
}

/// 统一的因果语言模型解码器（支持稠密融合路径与模块化混合／MoE 路径）。
pub struct Decoder {
    config: Config,
    backend: Backend,
}

impl From<Model> for Decoder {
    fn from(model: Model) -> Self {
        Self::new(Arc::new(model))
    }
}

impl From<ModularModel> for Decoder {
    fn from(model: ModularModel) -> Self {
        Self::from_modular(Arc::new(model))
    }
}

impl Decoder {
    pub fn new(model: Arc<Model>) -> Self {
        let config = model.config().clone();
        Self {
            config,
            backend: Backend::Dense {
                model: Some(model),
                #[cfg(nncoss_gpu)]
                gpu: Mutex::default(),
                #[cfg(nncoss_gpu)]
                hybrid: Mutex::new(None),
                #[cfg(nncoss_gpu)]
                idle: Arc::default(),
            },
        }
    }

    pub fn from_modular(model: Arc<ModularModel>) -> Self {
        let config = model.config().clone();
        Self {
            config,
            backend: Backend::Modular(model),
        }
    }

    /// 把稠密权重上传到 GPU 后立即释放主机内存中的副本（适合纯 GPU 对话，避免双倍内存占用）。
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
            drop(model);
            Ok(Self {
                config,
                backend: Backend::Dense {
                    model: None,
                    gpu: Mutex::new(GpuCache {
                        current: Some(uploaded),
                        ..GpuCache::default()
                    }),
                    hybrid: Mutex::new(None),
                    idle: Arc::default(),
                },
            })
        }
        #[cfg(not(nncoss_gpu))]
        {
            let _ = (model, device);
            Err("这个平台（WASM）没有 GPU".into())
        }
    }

    /// 若当前解码器是稠密主机副本，返回其引用（用于 `nncoss-chat` / `nncoss-train` 等稠密扩展能力）。
    pub fn model(&self) -> Option<&Arc<Model>> {
        match &self.backend {
            Backend::Dense { model, .. } => model.as_ref(),
            Backend::Modular(_) => None,
        }
    }

    pub fn modular(&self) -> Option<&Arc<ModularModel>> {
        match &self.backend {
            Backend::Modular(model) => Some(model),
            Backend::Dense { .. } => None,
        }
    }

    /// 若是稠密解码器则把权重转成仅显存驻留（释放主机内存）；模块化解码器原样保留按层懒上传。
    pub fn into_gpu_preferred(self, device: &Device) -> Result<Self, String> {
        match self.backend {
            Backend::Dense {
                model: Some(model), ..
            } => {
                let owned = Arc::try_unwrap(model)
                    .map_err(|_| "模型仍被其他引用持有，无法转入纯 GPU 模式".to_string())?;
                Self::into_gpu_only(owned, device)
            }
            Backend::Modular(ref model) => {
                model.prepare(device);
                Ok(Self {
                    config: self.config,
                    backend: self.backend,
                })
            }
            backend => Ok(Self {
                config: self.config,
                backend,
            }),
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 模型格式标签（`q4`、`int8`、`bf16`、`f32` 或 `.nncoss` 量化标签）。
    pub fn format_name(&self) -> &str {
        match &self.backend {
            Backend::Dense { .. } => nncoss_nn::package::decoder_format(&self.config),
            Backend::Modular(model) => model.format_name(),
        }
    }

    /// 取嵌入表的第 `token` 行写入 `output`。
    pub fn embedding_into(&self, token: u32, output: &mut [f32]) -> Result<(), String> {
        match &self.backend {
            Backend::Dense { model, .. } => {
                let model = model.as_ref().ok_or_else(|| {
                    "该解码器仅保留了 GPU 显存副本，无法在主机上查嵌入表".to_string()
                })?;
                model
                    .embedding_into(token, output)
                    .map_err(|error| error.to_string())
            }
            Backend::Modular(model) => model.embedding_into(token, output),
        }
    }

    /// 显存中的稠密模型（第一次在该设备上调用时上传；切换设备时自动对应缓存）。
    #[cfg(nncoss_gpu)]
    fn on_gpu(
        &self,
        context: &nncoss_nn::device::Context,
    ) -> Result<Arc<nncoss_gpu::GpuModel>, String> {
        let Backend::Dense { model, gpu, .. } = &self.backend else {
            return Err("模块化解码器直接通过通用层上下文运行在 GPU 上".into());
        };
        let id = context.gpu().device_id();
        let mut guard = gpu.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(current) = &guard.current
            && current.gpu().device_id() == id
        {
            return Ok(Arc::clone(current));
        }
        let weights = if let Some(live) = guard.previous.remove(&id).and_then(|w| w.upgrade()) {
            live
        } else {
            let Some(model) = model.as_ref() else {
                return Err("该解码器仅保留了另一块 GPU 上的权重副本".into());
            };
            Arc::new(
                nncoss_gpu::GpuModel::new(context.gpu(), model.as_ref())
                    .map_err(|error| error.to_string())?,
            )
        };
        // 上传失败时保留原缓存。切换成功后，只有最近一台设备的缓存持有强引用。
        if let Some(old) = guard.current.replace(Arc::clone(&weights)) {
            guard
                .previous
                .insert(old.gpu().device_id(), Arc::downgrade(&old));
        }
        guard
            .previous
            .retain(|_, weights| weights.strong_count() != 0);
        Ok(weights)
    }

    /// 显存中的协同加速状态（按设备 ID 懒建并缓存，多次会话共享同一份显存行切片）。
    #[cfg(nncoss_gpu)]
    fn on_hybrid(
        &self,
        context: &nncoss_nn::device::Context,
    ) -> Result<Arc<crate::session::HybridDense>, String> {
        let Backend::Dense { model, hybrid, .. } = &self.backend else {
            return Err("模块化解码器直接通过通用层上下文运行在协同设备上".into());
        };
        let id = context.gpu().device_id();
        let mut guard = hybrid.lock().unwrap_or_else(|error| error.into_inner());
        if let Some((cached, result)) = guard.as_ref()
            && *cached == id
        {
            return result.clone();
        }
        let Some(model) = model.as_ref() else {
            return Err("该解码器仅保留了 GPU 显存副本，无法启用 CPU+GPU 协同模式".into());
        };
        let result = crate::session::HybridDense::new(context.gpu(), model.as_ref()).map(Arc::new);
        *guard = Some((id, result.clone()));
        result
    }

    /// 准备在 `device` 上运行：稠密模型上传全部权重，模块化模型卸载待 GPU 驻留层并释放主机副本。
    pub fn prepare(&self, device: &Device) {
        if let Backend::Modular(model) = &self.backend {
            model.prepare(device);
        }
        let _ = self.gpu_unsupported(device);
    }

    /// 在 `device` 上运行时 GPU 不支持这个模型的原因；在 CPU 上或 GPU 支持时为 None。
    pub fn gpu_unsupported(&self, device: &Device) -> Option<String> {
        match (&self.backend, device) {
            (_, Device::Cpu) => None,
            #[cfg(nncoss_gpu)]
            (Backend::Modular(_), Device::Gpu(_) | Device::Hybrid(_)) => None,
            #[cfg(nncoss_gpu)]
            (Backend::Dense { .. }, Device::Gpu(context)) => self.on_gpu(context).err(),
            #[cfg(nncoss_gpu)]
            (Backend::Dense { .. }, Device::Hybrid(context)) => self.on_hybrid(context).err(),
        }
    }

    /// 在 `device` 上的会话，最多 `max_context` 个位置（0 为模型上限）。GPU 不支持稠密图时自动回退 CPU。
    pub fn session(&self, device: &Device, max_context: usize) -> Result<DecoderSession, String> {
        self.open_session(device, max_context, true)
    }

    /// 同 [`Self::session`]，但在 GPU 设备上绝不静默回退到 CPU。
    /// 模块化模型的该检查针对会话设备。分页 MoE 若还需要嵌入、
    /// 位置编码与选词也在设备上计算，需对模块化会话启用
    /// `set_gpu_resident(true)` 和 `set_device_greedy(true)`。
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
        match &self.backend {
            Backend::Modular(model) => model
                .session(device, maximum)
                .map(|session| DecoderSession::Modular(Box::new(session))),
            Backend::Dense {
                model: dense_model,
                #[cfg(nncoss_gpu)]
                idle,
                ..
            } => match device {
                #[cfg(nncoss_gpu)]
                Device::Gpu(context) => match self.on_gpu(context) {
                    Ok(gpu_model) => {
                        let capacity = maximum
                            .next_multiple_of(GPU_CONTEXT_STEP)
                            .min(self.config.max_context)
                            .min(gpu_context_limit());
                        let device_id = context.gpu().device_id();
                        let session = match Self::take_idle(idle, device_id, capacity) {
                            Some(session) if session.capacity() < capacity => Box::new(
                                session
                                    .recreate(capacity)
                                    .map_err(|error| error.to_string())?,
                            ),
                            Some(session) => session,
                            None => Box::new(
                                nncoss_gpu::GpuSession::new(gpu_model, capacity)
                                    .map_err(|error| error.to_string())?,
                            ),
                        };
                        Ok(DecoderSession::Gpu(GpuSession {
                            device_id,
                            session: Some(session),
                            idle: Arc::downgrade(idle),
                        }))
                    }
                    Err(error) if !allow_fallback || dense_model.is_none() => Err(error),
                    Err(_) => Self::cpu_session(dense_model.as_ref(), maximum),
                },
                #[cfg(nncoss_gpu)]
                Device::Hybrid(context) => {
                    let hybrid = match self.on_hybrid(context) {
                        Ok(h) => Some(h),
                        Err(error) if !allow_fallback => return Err(error),
                        Err(_) => None,
                    };
                    let model = dense_model.as_ref().ok_or_else(|| {
                        "该解码器仅保留了 GPU 显存副本，无法创建 CPU+GPU 协同会话".to_string()
                    })?;
                    let mut session =
                        Session::new(model.clone(), maximum).map_err(|error| error.to_string())?;
                    session.set_hybrid(hybrid);
                    Ok(DecoderSession::Cpu(Box::new(session)))
                }
                _ => {
                    let _ = allow_fallback;
                    Self::cpu_session(dense_model.as_ref(), maximum)
                }
            },
        }
    }

    /// 返回可直接复用的最小会话，或同卡最大的旧会话供调用方释放后重建。
    #[cfg(nncoss_gpu)]
    fn take_idle(
        idle: &Idle,
        device_id: usize,
        capacity: usize,
    ) -> Option<Box<nncoss_gpu::GpuSession>> {
        let mut idle = idle.lock().unwrap_or_else(|error| error.into_inner());
        let best = (0..idle.len())
            .filter(|&index| idle[index].0 == device_id && idle[index].1.capacity() >= capacity)
            .min_by_key(|&index| idle[index].1.capacity());
        let Some(index) = best else {
            // 同卡的空闲会话都太小。先回收旧 KV 和工作区，再为更长的上下文分配显存。
            // 销毁录制的命令可能等待 GPU 栅栏，不能占着会话池的锁。
            let retired: Vec<_> = idle.extract_if(.., |(id, _)| *id == device_id).collect();
            drop(idle);
            return retired
                .into_iter()
                .map(|(_, session)| session)
                .max_by_key(|s| s.capacity());
        };
        let mut session = idle.swap_remove(index).1;
        drop(idle);
        session.reset();
        session.set_compute_logits(true);
        session.set_capture_hidden(false);
        Some(session)
    }

    fn cpu_session(
        model: Option<&Arc<Model>>,
        max_context: usize,
    ) -> Result<DecoderSession, String> {
        let model =
            model.ok_or_else(|| "该解码器仅保留了 GPU 显存副本，无法创建 CPU 会话".to_string())?;
        Session::new(model.clone(), max_context)
            .map(|session| DecoderSession::Cpu(Box::new(session)))
            .map_err(|error| error.to_string())
    }
}

/// GPU 上稠密融合会话最多的位置数。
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

#[cfg(all(test, nncoss_gpu))]
#[test]
fn switching_back_reuses_live_weights_without_pinning_another_device() {
    use crate::test_utils::TinySpec;
    use nncoss_nn::device::Context;

    let open = || nncoss_gpu::Gpu::new(nncoss_gpu::Preference::Discrete).map(Context::new);
    let a = match open() {
        Ok(context) => context,
        Err(error) => {
            assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{error}");
            return;
        }
    };
    let b = open().unwrap();
    assert_ne!(a.gpu().device_id(), b.gpu().device_id());
    let decoder = Decoder::from(
        TinySpec {
            vocab: 16,
            hidden: 32,
            intermediate: 64,
            head_dim: 16,
            ..TinySpec::BASE
        }
        .model(),
    );
    let first = decoder.on_gpu(&a).unwrap();
    let live = Arc::downgrade(&first);
    let session = nncoss_gpu::GpuSession::new(first, 16).unwrap();
    let other = Arc::downgrade(&decoder.on_gpu(&b).unwrap());
    assert!(other.upgrade().is_some());
    let again = decoder.on_gpu(&a).unwrap();
    assert!(Arc::ptr_eq(&again, &live.upgrade().unwrap()));
    assert!(other.upgrade().is_none());
    drop(again);
    drop(session);
    decoder.on_gpu(&b).unwrap();
    assert!(live.upgrade().is_none());
}

#[cfg(all(test, nncoss_gpu))]
#[test]
fn idle_gpu_sessions_are_reclaimed_only_on_a_miss_for_their_device() {
    use crate::test_utils::TinySpec;
    let gpu = match nncoss_gpu::Gpu::new(nncoss_gpu::Preference::Discrete) {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(),
                "要求 GPU：{error}"
            );
            return;
        }
    };
    let model = TinySpec {
        vocab: 16,
        hidden: 32,
        intermediate: 64,
        head_dim: 16,
        max_context: 1024,
        ..TinySpec::BASE
    }
    .model();
    let weights = Arc::new(nncoss_gpu::GpuModel::new(&gpu, &model).unwrap());
    let session =
        |capacity| Box::new(nncoss_gpu::GpuSession::new(weights.clone(), capacity).unwrap());
    let id = gpu.device_id();
    let idle = Mutex::new(vec![(id, session(512)), (id, session(256))]);
    let small = Decoder::take_idle(&idle, id, 128).unwrap();
    assert_eq!(small.capacity(), 256);
    idle.lock().unwrap().push((id, small));
    let old = Decoder::take_idle(&idle, id, 1024).unwrap();
    assert_eq!(old.capacity(), 512);
    let larger = old.recreate(1024).unwrap();
    assert_eq!(larger.capacity(), 1024);
    assert_eq!(larger.position(), 0);
    assert!(idle.lock().unwrap().is_empty());
    assert!(Decoder::take_idle(&idle, id, 1024).is_none());

    // 只模拟另一设备的池键，不将它的命令提交到本设备。
    let other = id.wrapping_add(1);
    let idle = Mutex::new(vec![(id, session(256)), (other, session(1024))]);
    assert_eq!(Decoder::take_idle(&idle, id, 512).unwrap().capacity(), 256);
    assert_eq!(idle.lock().unwrap().len(), 1);
    assert_eq!(
        Decoder::take_idle(&idle, other, 512).unwrap().capacity(),
        1024
    );
}

/// 统一的解码会话（CPU 稠密 / GPU 稠密 / 通用模块化）。
pub enum DecoderSession {
    Cpu(Box<Session>),
    #[cfg(nncoss_gpu)]
    Gpu(GpuSession),
    Modular(Box<ModularSession>),
}

/// GPU 上的稠密会话：丢弃时回到 [`Decoder`] 的空闲会话中。
#[cfg(nncoss_gpu)]
pub struct GpuSession {
    device_id: usize,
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
        idle.push((self.device_id, session));
        if idle.len() > IDLE_SESSIONS {
            let smallest = (0..idle.len())
                .min_by_key(|&index| idle[index].1.capacity())
                .expect("不为空");
            let retired = idle.swap_remove(smallest);
            drop(idle);
            drop(retired);
        }
    }
}

macro_rules! each {
    ($self:ident, $session:ident => $body:expr) => {
        match $self {
            DecoderSession::Cpu($session) => $body.map_err(|error| error.to_string()),
            #[cfg(nncoss_gpu)]
            DecoderSession::Gpu($session) => $body.map_err(|error| error.to_string()),
            DecoderSession::Modular($session) => $body,
        }
    };
}

impl DecoderSession {
    pub fn is_gpu(&self) -> bool {
        match self {
            Self::Cpu(_) => false,
            #[cfg(nncoss_gpu)]
            Self::Gpu(_) => true,
            Self::Modular(session) => session.is_gpu(),
        }
    }

    pub fn position(&self) -> usize {
        match self {
            Self::Cpu(session) => session.position(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.position(),
            Self::Modular(session) => session.position(),
        }
    }

    pub fn capacity(&self) -> usize {
        match self {
            Self::Cpu(session) => session.max_context(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.capacity(),
            Self::Modular(session) => session.capacity(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Cpu(session) => session.reset(),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.reset(),
            Self::Modular(session) => session.reset(),
        }
    }

    pub fn set_compute_logits(&mut self, enabled: bool) {
        match self {
            Self::Cpu(session) => session.set_compute_logits(enabled),
            #[cfg(nncoss_gpu)]
            Self::Gpu(session) => session.set_compute_logits(enabled),
            Self::Modular(session) => session.set_compute_logits(enabled),
        }
    }

    pub fn set_capture_hidden(&mut self, enabled: bool) {
        match self {
            Self::Cpu(_) | Self::Modular(_) => {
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

    pub fn prefill_embeddings(&mut self, embeddings: &[f32]) -> Result<(), String> {
        each!(self, session => session.prefill_embeddings(embeddings))
    }

    pub fn decode_embedding(&mut self, embedding: &[f32]) -> Result<(), String> {
        each!(self, session => session.decode_embedding(embedding))
    }

    pub fn last_logits(&self) -> Result<&[f32], String> {
        each!(self, session => session.last_logits())
    }

    pub fn hidden_state(&mut self) -> Result<&[f32], String> {
        each!(self, session => session.hidden_state())
    }

    /// 稠密 CPU 会话的可变引用（设置 KV 精度、输入稀疏化或推测解码等专属选项时使用）。
    pub fn as_cpu_mut(&mut self) -> Option<&mut Session> {
        match self {
            Self::Cpu(session) => Some(session),
            #[cfg(nncoss_gpu)]
            Self::Gpu(_) => None,
            Self::Modular(_) => None,
        }
    }

    /// 模块化会话的可变引用（供数值对拍脚本获取整批所有位置的 logits）。
    pub fn as_modular_mut(&mut self) -> Option<&mut ModularSession> {
        match self {
            Self::Modular(session) => Some(session),
            _ => None,
        }
    }

    /// 统一的流式生成（稠密 CPU 保留推测解码与稀疏化，GPU 与模块化走同步采样循环）。
    pub fn generate_with(
        &mut self,
        sampling: SamplingConfig,
        seed: u64,
        prompt: &[u32],
        max_new_tokens: usize,
        eos: &[u32],
        mut on_token: impl FnMut(u32) -> bool,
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
            other => {
                let mut sampler =
                    Sampler::new(sampling, seed).map_err(|error| error.to_string())?;
                other.prefill(prompt)?;
                let mut generated = Vec::new();
                while generated.len() < max_new_tokens {
                    let logits = other.last_logits()?;
                    let token = sampler.sample(logits).map_err(|error| error.to_string())?;
                    if eos.contains(&token) {
                        break;
                    }
                    generated.push(token);
                    let keep_going = on_token(token);
                    other.decode(token)?;
                    if !keep_going {
                        break;
                    }
                }
                Ok(generated)
            }
        }
    }
}
