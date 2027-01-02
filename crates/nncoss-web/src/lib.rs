//! 吻灵枢（nncoss）统一本地浏览器工作台（Unified Studio）：100% 纯 Rust HTTP 服务，零 JavaScript。
//!
//! 单个端口（默认 `http://127.0.0.1:8765/`）统一承载全部模态能力：
//! - **`/` 智能对话**：多会话 KV Cache 保留、纯 HTML 流式输出（`/chat`）、无 JS 重试（`/retry`）
//!   与导出 Markdown（`/export`）、联网搜索、工具调用、本地知识库（`--knowledge`）及语音输入／朗读；
//! - **`/vision` 视觉质检**：直接内置 `nncoss-vision` 实时板栗质检与多目标追踪引擎（单图上传、
//!   一键跨图 Re-ID 复检演示、实时 MJPEG 视频流 + 独立无闪烁遥测面板 `/vision/panel`、
//!   不可逆坏果锁存与三维体积／理论重量估算）；
//! - **`/audio` 语音工作台**：独立 Qwen3-TTS 语音合成试听下载与 Qwen3-ASR 语音转写（一键发往对话）；
//! - **`/models` 模型中心**：自动发现本地全部 LLM / Vision / ASR / TTS `.nncoss` 与 `.gguf` 模型、
//!   查看 CPU/GPU 运行时状态并支持安全范围内的按需 SHA-256 完整性校验与一键切换。

mod audio_hub;
mod form;
mod http;
mod listen;
mod markdown;
mod models_view;
mod page;
mod plugins_view;
mod shell;
mod speech;
mod style;
mod train_hub;
mod vision_hub;
mod worker;

use std::collections::HashMap;
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nncoss_chat::options::{Args, COMMON_OPTIONS};
use nncoss_chat::{Device, GenerationOptions, Turn};
use nncoss_nn::{DeviceKind, DeviceOptions};

use audio_hub::AudioStudio;
use form::Form;
pub use http::Request;
use http::*;
pub use listen::Hearing;
pub use markdown::escape_html;
use models_view::ModelVerifier;
use page::{ChatSettingsView, Streaming};
use shell::{ShellStatus, Theme, ThreadSummary};
pub use speech::Speech;
use train_hub::TrainStudio;
pub use vision_hub::{StreamSource, VisionStudio, VisionTab};
pub use worker::{Backend, ModelChoice};
use worker::{Job, Piece, READER_ID};

const COOKIE_NAME: &str = "nncoss_sid";
const THEME_COOKIE: &str = "nncoss_theme";
const MAX_SAVED_THREADS: usize = 20;
const MAX_BODY: usize = 64 * 1024;
/// multipart 文件上传（语音输入、图片质检、ASR 音频识别）的上限。
const MAX_UPLOAD: usize = 32 * 1024 * 1024;
const MAX_HEADERS: usize = 16 * 1024;
const MAX_REQUEST_LINE: usize = 8 * 1024;
const MAX_HEADER_LINE: usize = 8 * 1024;
/// 最多同时处理的 HTTP 连接数（含 SSE/MJPEG 流），防无上限创建 OS 线程。
const MAX_CONCURRENT_CONNECTIONS: usize = 64;
const MAX_PROMPT_BYTES: usize = 4096;
const MAX_READER_CHARS: usize = 1_000_000;
const MAX_READER_BYTES: usize = MAX_READER_CHARS * 4;
// URL form encoding can expand every UTF-8 byte to three bytes.
const MAX_READER_BODY: usize = MAX_READER_BYTES * 3 + MAX_BODY;

fn prompt_error(text: &str, reading: bool) -> Option<&'static str> {
    if reading {
        (text.len() > MAX_READER_BYTES || text.chars().count() > MAX_READER_CHARS)
            .then_some("阅读编码器每条消息最多 100 万个字符")
    } else {
        (text.len() > MAX_PROMPT_BYTES).then_some("提示词超过 4096 字节")
    }
}
const CONTENT_SECURITY_POLICY: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; media-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'";
const VISION_CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'";
const VISION_PANEL_CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'self'";
/// 等上一轮停下来的最长时间（新消息、停止与清空都会等）。
const WAIT_IDLE: Duration = Duration::from_secs(30);
/// 内存中保留的浏览器会话数上限，超出时淘汰最久未活跃且空闲的会话。
const MAX_CLIENTS: usize = 256;

#[derive(Clone)]
struct SavedThread {
    id: u64,
    title: String,
    turns: Vec<Turn>,
    context: Option<(usize, usize)>,
    model: Option<(String, String)>,
    effective_device: Option<Device>,
}

struct ClientState {
    active_thread_id: u64,
    next_thread_id: u64,
    saved_threads: Vec<SavedThread>,
    turns: Vec<Turn>,
    /// 页面序号：每次发送与清空加一；提交的序号不同时表示是旧页面（刷新重发）。
    serial: u64,
    /// 正在生成这个会话的回复。
    busy: bool,
    stop: Arc<AtomicBool>,
    /// 上一轮结束时已用与可用的位置数。
    context: Option<(usize, usize)>,
    /// 上一次是否勾选了“思考”。
    thinking: Option<bool>,
    /// 上一次是否勾选了“联网”。
    search: Option<bool>,
    /// 上一次是否勾选了“工具”。
    tools: Option<bool>,
    /// 这个会话选的模型（None 为默认模型）与它的说明。
    model: Option<(String, String)>,
    /// 用户主动请求的偏好计算设备（仅由 `/device` 修改，换模型时不覆盖）。
    requested_device: Option<Device>,
    /// 当前加载模型的实际运行设备（大参数模型自动回退 Hybrid/CPU 时与 `requested_device` 区分）。
    effective_device: Option<Device>,
    /// 会话级温度覆盖（None 跟随默认）。
    temperature: Option<f32>,
    /// 会话级最大输出 Token 覆盖（None 跟随默认）。
    max_new_tokens: Option<usize>,
    /// 会话级系统提示词覆盖（None 跟随默认）。
    system_prompt: Option<String>,
    /// 下一次显示页面时的一条提示（换模型／换设备／保存参数的结果）。
    notice: Option<String>,
}

impl Default for ClientState {
    fn default() -> Self {
        Self {
            active_thread_id: 1,
            next_thread_id: 2,
            saved_threads: Vec::new(),
            turns: Vec::new(),
            serial: 0,
            busy: false,
            stop: Arc::new(AtomicBool::new(false)),
            context: None,
            thinking: None,
            search: None,
            tools: None,
            model: None,
            requested_device: None,
            effective_device: None,
            temperature: None,
            max_new_tokens: None,
            system_prompt: None,
            notice: None,
        }
    }
}

impl ClientState {
    // Do not replay an LLM answer as evidence for the reader, or send a
    // private reading exchange to an LLM with optional tools enabled.
    fn start_separate_thread(&mut self) {
        if !self.turns.is_empty() {
            self.archive_active_if_nonempty();
            self.active_thread_id = self.next_thread_id;
            self.next_thread_id += 1;
        }
        self.serial += 1;
        self.context = None;
        self.notice = None;
    }

    fn thread_summaries(&self) -> Vec<ThreadSummary> {
        if self.turns.is_empty() && self.saved_threads.is_empty() {
            return Vec::new();
        }
        let mut list = Vec::with_capacity(self.saved_threads.len() + 1);
        list.push(ThreadSummary {
            id: self.active_thread_id,
            title: thread_title(&self.turns),
            turns: self.turns.len(),
            active: true,
        });
        for saved in &self.saved_threads {
            list.push(ThreadSummary {
                id: saved.id,
                title: saved.title.clone(),
                turns: saved.turns.len(),
                active: false,
            });
        }
        list
    }

    fn archive_active_if_nonempty(&mut self) {
        if self.turns.is_empty() {
            return;
        }
        let saved = SavedThread {
            id: self.active_thread_id,
            title: thread_title(&self.turns),
            turns: std::mem::take(&mut self.turns),
            context: self.context.take(),
            model: self.model.clone(),
            effective_device: self.effective_device,
        };
        self.saved_threads.retain(|t| t.id != saved.id);
        self.saved_threads.insert(0, saved);
        self.saved_threads.truncate(MAX_SAVED_THREADS);
    }
}

fn thread_title(turns: &[Turn]) -> String {
    let Some(first) = turns.first() else {
        return "新对话".into();
    };
    let compact: String = first
        .user
        .split_whitespace()
        .flat_map(|word| word.chars().chain(std::iter::once(' ')))
        .take(24)
        .collect();
    let compact = compact.trim_end();
    if compact.is_empty() {
        return "新对话".into();
    }
    let mut chars = compact.chars();
    let prefix: String = chars.by_ref().take(22).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

#[derive(Default)]
struct Client {
    state: Mutex<ClientState>,
    idle: Condvar,
    last_seen: AtomicU64,
    /// 按浏览器会话隔离的独立语音工作台（随会话淘汰自动释放）。
    audio: AudioStudio,
}

impl Client {
    fn lock(&self) -> MutexGuard<'_, ClientState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// 停止这个会话正在进行的生成并等它结束；若超时后仍在忙碌则返回 `Err(state)`，避免并发破坏状态。
    fn stop_and_wait(&self) -> Result<MutexGuard<'_, ClientState>, MutexGuard<'_, ClientState>> {
        let mut state = self.lock();
        if state.busy {
            state.stop.store(true, Ordering::SeqCst);
            state = self
                .idle
                .wait_timeout_while(state, WAIT_IDLE, |state| state.busy)
                .map(|(state, _)| state)
                .unwrap_or_else(|poisoned| poisoned.into_inner().0);
        }
        if state.busy { Err(state) } else { Ok(state) }
    }

    fn finish(&self, turn: Option<(Turn, usize, usize)>) {
        let mut state = self.lock();
        if let Some((turn, used, capacity)) = turn {
            state.turns.push(turn);
            state.context = Some((used, capacity));
        }
        state.busy = false;
        self.idle.notify_all();
    }
}

struct ScanCache {
    at: Instant,
    choices: Vec<ModelChoice>,
    registered: Arc<Vec<models_view::RegisteredModel>>,
}

struct ReaderChannel {
    device: Device,
    jobs: Sender<Job>,
    titles: Vec<String>,
    description: String,
}

pub struct App {
    jobs: Mutex<Sender<Job>>,
    reader: Option<ReaderChannel>,
    description: String,
    /// 启动参数 --search：没有序号的表单（脚本）是否联网。
    search: bool,
    /// 启动参数 --tools：没有序号的表单是否打开工具，也是页面上的默认值。
    tools: bool,
    /// 默认模型的文件与可选的模型。
    default_model: String,
    default_system: Option<String>,
    is_mock: bool,
    models: Vec<ModelChoice>,
    options: GenerationOptions,
    clients: Mutex<HashMap<String, Arc<Client>>>,
    counter: AtomicU64,
    session_secret: [u8; 32],
    /// 绑定主机名（用于校验 Host/Origin，防 DNS 重绑定与跨站 POST）。
    allowed_host: Option<String>,
    /// 本地 `model/` 扫描缓存（3 秒 TTL），避免每次页面/对话请求持锁反复打开磁盘模型头。
    scan_cache: Mutex<Option<ScanCache>>,
    /// 朗读回答（有语音模型时；支持运行中热发现）。
    pub speech: Mutex<Option<Arc<Speech>>>,
    /// 语音输入（有识别模型时；支持运行中热发现）。
    pub hearing: Mutex<Option<Arc<Hearing>>>,
    /// 语音模型热发现时使用的设备选项与自动朗读开关。
    audio_device: DeviceOptions,
    speak: bool,
    /// 视觉质检工作台（共享同一服务与端口）。
    pub vision: Arc<VisionStudio>,
    /// 训练与自治进化后台任务工作台（`/train`）。
    train_studio: TrainStudio,
    /// 模型 SHA-256 校验调度器（大文件异步计算，防阻塞 HTTP）。
    verifier: Arc<ModelVerifier>,
    /// 默认对话引擎的设备模式（CPU / GPU / Hybrid，各会话可在网页内即时切换）。
    default_device: Device,
    /// 启动时检测到的本机 Vulkan GPU 名称（不可用时为 None）。
    gpu_name: Option<String>,
}

impl App {
    /// 启动推理线程（加载模型）。
    pub fn new(
        backend: Backend,
        system: Option<String>,
        options: GenerationOptions,
    ) -> Result<Self, String> {
        Self::new_with_knowledge(backend, system, None, options)
    }

    /// 同 [`Self::new`]，可选挂接本地知识库。
    pub fn new_with_knowledge(
        backend: Backend,
        system: Option<String>,
        knowledge: Option<PathBuf>,
        options: GenerationOptions,
    ) -> Result<Self, String> {
        if let Backend::Reader(sources) = backend {
            let mut app = Self::new_with_knowledge(
                Backend::Standby(Default::default()),
                system,
                knowledge,
                options,
            )?;
            app.attach_reader(sources, true)?;
            return Ok(app);
        }
        let default_system = system.clone();
        let (jobs, info) = worker::spawn(backend, system, knowledge)?;
        Ok(Self {
            jobs: Mutex::new(jobs),
            reader: None,
            description: info.description,
            search: false,
            tools: false,
            default_model: info.path,
            default_system,
            is_mock: info.is_mock,
            models: info.models,
            options,
            clients: Mutex::new(HashMap::new()),
            counter: AtomicU64::new(1),
            session_secret: generate_session_secret(),
            allowed_host: None,
            scan_cache: Mutex::new(None),
            speech: Mutex::new(None),
            hearing: Mutex::new(None),
            audio_device: DeviceOptions::default(),
            speak: false,
            vision: VisionStudio::new(None, DeviceOptions::default()),
            train_studio: TrainStudio::new(),
            verifier: ModelVerifier::new(),
            default_device: info.device,
            gpu_name: None,
        })
    }

    fn attach_reader(
        &mut self,
        sources: nncoss_encoder::reading::host::Sources,
        default: bool,
    ) -> Result<(), String> {
        let (jobs, info) = worker::spawn(Backend::Reader(sources), None, None)?;
        if default {
            self.default_model = READER_ID.into();
            self.description = info.description.clone();
        }
        self.reader = Some(ReaderChannel {
            device: info.device,
            jobs,
            description: info.description,
            titles: info.reader_titles.unwrap_or_default(),
        });
        Ok(())
    }

    fn reading(&self, state: &ClientState) -> bool {
        self.reader.is_some()
            && state.model.as_ref().map_or(&self.default_model, |(p, _)| p) == READER_ID
    }

    fn speech_arc(&self) -> Option<Arc<Speech>> {
        self.speech
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn hearing_arc(&self) -> Option<Arc<Hearing>> {
        self.hearing
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn invalidate_scan_cache(&self) {
        *self.scan_cache.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// 带 3 秒 TTL 的 `model/` 扫描缓存，同时在刷新时热发现新放入的视觉、TTS 与 ASR 模型（无需重启服务）。
    fn cached_scan(&self) -> (Vec<ModelChoice>, Arc<Vec<models_view::RegisteredModel>>) {
        const TTL: Duration = Duration::from_secs(3);
        if self.is_mock {
            return (self.models.clone(), Arc::new(Vec::new()));
        }
        {
            let guard = self.scan_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ref entry) = *guard
                && entry.at.elapsed() < TTL
            {
                return (entry.choices.clone(), Arc::clone(&entry.registered));
            }
        }
        let root = Path::new(nncoss_nn::MODEL_ROOT);
        let choices: Vec<ModelChoice> = nncoss_chat::workbench::scan(root)
            .into_iter()
            .map(|m| ModelChoice {
                name: m.name.clone(),
                path: m.path.display().to_string(),
                summary: m.summary(),
                gpu_supported: m.runs_on_gpu(),
            })
            .collect();
        let registered = Arc::new(models_view::scan_all_models(root));
        if !self.vision.is_ready()
            && let Some(vpath) = nncoss_vision::find_model(root)
        {
            self.vision.attach_model_if_missing(vpath);
        }
        if self.speech_arc().is_none()
            && let Some(tpath) = nncoss_tts::find_model(Path::new(nncoss_tts::cli::MODEL_ROOT))
        {
            let mut slot = self.speech.lock().unwrap_or_else(|p| p.into_inner());
            if slot.is_none() {
                *slot = Some(Arc::new(Speech::new_on(
                    &tpath,
                    self.speak,
                    self.audio_device,
                )));
            }
        }
        if self.hearing_arc().is_none()
            && let Some(apath) = nncoss_asr::find_model(Path::new(nncoss_asr::cli::MODEL_ROOT))
        {
            let mut slot = self.hearing.lock().unwrap_or_else(|p| p.into_inner());
            if slot.is_none() {
                *slot = Some(Arc::new(Hearing::new_on(&apath, self.audio_device)));
            }
        }
        let mut guard = self.scan_cache.lock().unwrap_or_else(|p| p.into_inner());
        *guard = Some(ScanCache {
            at: Instant::now(),
            choices: choices.clone(),
            registered: Arc::clone(&registered),
        });
        (choices, registered)
    }

    fn current_models(&self) -> Vec<ModelChoice> {
        self.cached_scan().0
    }

    fn chat_choices(&self) -> Vec<ModelChoice> {
        let Some(reader) = &self.reader else {
            return self.current_models();
        };
        // Use the startup inventory or the last explicit Model Center refresh.
        // Do not scan GGUF packages while sending a message.
        let mut list = self
            .scan_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(|| self.models.clone(), |cache| cache.choices.clone());
        list.insert(
            0,
            ModelChoice {
                name: reader.description.clone(),
                path: READER_ID.into(),
                summary: "本地阅读与自主探索 · 独立存档".into(),
                gpu_supported: false,
            },
        );
        list
    }

    fn has_chat_model(&self, state: &ClientState) -> bool {
        self.reading(state)
            || self.is_mock
            || state.model.is_some()
            || !self.default_model.is_empty()
    }

    fn lookup_client(&self, cookie: Option<&str>) -> Option<Arc<Client>> {
        let id = cookie.and_then(valid_session_id)?;
        self.clients
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&id)
            .cloned()
    }

    fn reader_session(&self, cookie: Option<&str>) -> bool {
        self.reader.is_some()
            && self
                .lookup_client(cookie)
                .map_or(self.default_model == READER_ID, |c| self.reading(&c.lock()))
    }

    fn shell_status_for(
        &self,
        theme: Theme,
        current_path: &str,
        state: Option<&ClientState>,
    ) -> ShellStatus {
        // A reader is bound to a snapshot. Listing unrelated model packages
        // solely to paint a badge can stall the first turn after every pause.
        let reader_chat = state.map_or(self.default_model == READER_ID, |st| self.reading(st));
        let scanned_total = if self.reader.is_some() && current_path == "/" {
            Some(0)
        } else {
            (!self.is_mock).then(|| self.cached_scan().1.len())
        };
        let vision_ready = self.vision.is_ready();
        let tts_ready = self.speech_arc().is_some();
        let asr_ready = self.hearing_arc().is_some();
        let gpu_available = self.gpu_name.is_some();
        let active_device = state
            .and_then(|s| s.effective_device.or(s.requested_device))
            .unwrap_or(self.default_device);
        let model_count = if let Some(total) = scanned_total {
            total
        } else {
            self.models.len()
                + usize::from(vision_ready)
                + usize::from(tts_ready)
                + usize::from(asr_ready)
        };
        let device_label = match (active_device, self.gpu_name.as_deref()) {
            _ if reader_chat
                && self
                    .reader
                    .as_ref()
                    .is_some_and(|r| r.device == Device::Gpu) =>
            {
                "阅读编码器对话 · CPU + GPU".into()
            }
            _ if reader_chat => "阅读编码器对话 · CPU".into(),
            (Device::Gpu, Some(name)) => format!("GPU：{name}"),
            (Device::Gpu, None) => "Vulkan GPU · WASM 同构".into(),
            (Device::Hybrid, Some(name)) => format!("协同：{name} + CPU"),
            (Device::Hybrid, None) => "CPU+GPU 协同 · WASM 同构".into(),
            (Device::Cpu, Some(name)) => format!("CPU（可切 GPU：{name}）"),
            (Device::Cpu, None) => "CPU 多线程 · WASM 同构".into(),
        };
        let threads = state.map(ClientState::thread_summaries).unwrap_or_default();
        ShellStatus {
            reader_chat,
            vision_ready,
            vision_streaming: self.vision.is_streaming(),
            tts_ready,
            asr_ready,
            train_running: self.train_studio.is_running(),
            model_count,
            gpu_available,
            device_label,
            theme,
            current_path: current_path.to_string(),
            threads,
        }
    }

    fn shell_status_from_cookie(
        &self,
        theme: Theme,
        current_path: &str,
        cookie: Option<&str>,
    ) -> ShellStatus {
        match self.lookup_client(cookie) {
            Some(client) => {
                let state = client.lock();
                self.shell_status_for(theme, current_path, Some(&state))
            }
            None => self.shell_status_for(theme, current_path, None),
        }
    }

    fn effective_options(&self, state: &ClientState, thinking: bool) -> GenerationOptions {
        let mut options = self.options;
        options.thinking = thinking;
        if let Some(temp) = state.temperature {
            options.sampling.temperature = temp;
        }
        if let Some(max_tokens) = state.max_new_tokens {
            options.max_new_tokens = max_tokens;
        }
        options
    }

    fn settings_view(&self, state: &ClientState) -> ChatSettingsView {
        ChatSettingsView {
            temperature: state
                .temperature
                .unwrap_or(self.options.sampling.temperature),
            max_new_tokens: state.max_new_tokens.unwrap_or(self.options.max_new_tokens),
            system_prompt: state
                .system_prompt
                .clone()
                .or_else(|| self.default_system.clone())
                .unwrap_or_default(),
            device: state
                .effective_device
                .or(state.requested_device)
                .unwrap_or(self.default_device),
            gpu_available: self.gpu_name.is_some(),
        }
    }

    fn send_job(&self, job: Job) -> bool {
        if let Some(reader) = &self.reader {
            match &job {
                Job::Send { model, .. } | Job::Retry { model, .. }
                    if model.as_deref().unwrap_or(&self.default_model) == READER_ID =>
                {
                    return reader.jobs.send(job).is_ok();
                }
                Job::Reset { client } => {
                    let _ = reader.jobs.send(Job::Reset {
                        client: client.clone(),
                    });
                }
                _ => {}
            }
        }
        self.jobs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .send(job)
            .is_ok()
    }

    fn client(&self, cookie: Option<&str>) -> (String, bool, Arc<Client>) {
        let tick = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut clients = self
            .clients
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // 仅复用服务端已签发的会话 ID，拒绝接受未知客户端 Cookie（防会话固定与 MAX_CLIENTS 绕过）。
        if let Some(id) = cookie.and_then(valid_session_id)
            && let Some(client) = clients.get(&id).cloned()
        {
            client.last_seen.store(tick, Ordering::Relaxed);
            return (id, false, client);
        }
        while clients.len() >= MAX_CLIENTS {
            let victim = clients
                .iter()
                .filter(|(_, client)| client.state.try_lock().is_ok_and(|state| !state.busy))
                .min_by_key(|(_, client)| client.last_seen.load(Ordering::Relaxed))
                .map(|(key, _)| key.clone());
            let Some(key) = victim else {
                break;
            };
            clients.remove(&key);
            if self.reader.is_some() {
                self.send_job(Job::Reset { client: key });
            }
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let mut hasher = nncoss_core::sha256::Sha256::new();
        hasher.update(&self.session_secret);
        hasher.update(&tick.to_le_bytes());
        hasher.update(&nanos.to_le_bytes());
        let digest = hasher.finalize();
        let id = nncoss_core::sha256::to_hex(&digest)[..32].to_string();
        let client = Arc::new(Client::default());
        client.last_seen.store(tick, Ordering::Relaxed);
        clients.insert(id.clone(), Arc::clone(&client));
        (id, true, client)
    }

    /// 页面开头：标题栏（含一键选模型、设备切换与参数浮层）与这个会话的模型说明。
    fn head(&self, state: &ClientState, theme: Theme, streaming: bool) -> String {
        let (path, description) = state
            .model
            .as_ref()
            .map(|(path, description)| (path.as_str(), description.as_str()))
            .unwrap_or((self.default_model.as_str(), self.description.as_str()));
        let settings = self.settings_view(state);
        let status = self.shell_status_for(theme, "/", Some(state));
        let models = self.chat_choices();
        page::head_with_status(
            description,
            state.context,
            &models,
            path,
            streaming,
            &settings,
            &status,
        )
    }

    /// 第 `index` 轮回答的语音播放器（没有语音模型或没有可读的文字时为空）。
    fn audio(&self, index: usize, turn: &Turn, autoplay: bool) -> String {
        self.speech_arc()
            .as_deref()
            .and_then(|speech| speech.source(index, &turn.reply))
            .map(|source| page::audio(&source, autoplay))
            .unwrap_or_default()
    }

    /// 完整的页面（不在生成）。显示一次换模型／换设备／参数保存提示。
    fn page(&self, state: &mut ClientState, theme: Theme) -> String {
        self.page_with_book(state, theme, None)
    }

    fn page_with_book(&self, state: &mut ClientState, theme: Theme, book: Option<&str>) -> String {
        let thinking = state.thinking.unwrap_or(self.options.thinking);
        let search = state.search.unwrap_or(self.search);
        let tools = state.tools.unwrap_or(self.tools);
        let reading = self.reading(state);
        let mut html = self.head(state, theme, false);
        html.push_str(&page::composer(
            state.serial,
            (!reading).then_some([thinking, search, tools]),
            book,
            false,
            self.hearing_arc().is_some(),
            !state.turns.is_empty(),
        ));
        if state.turns.is_empty() {
            html.push_str(page::CONVERSATION_START_EMPTY);
        } else {
            html.push_str(page::CONVERSATION_START);
        }
        if let Some(notice) = state.notice.take() {
            html.push_str(&page::notice(&notice));
        }
        if state.turns.is_empty()
            && let Some(reader) = self.reader.as_ref().filter(|_| reading)
        {
            html.push_str(&page::reader_empty(&reader.titles));
        } else if state.turns.is_empty() {
            html.push_str(&page::empty(
                state.serial,
                thinking,
                search,
                tools,
                self.has_chat_model(state),
            ));
        }
        for (index, turn) in state.turns.iter().enumerate() {
            html.push_str(&self.history_turn(turn, index, reading));
        }
        html.push_str(page::PAGE_END);
        html
    }

    fn history_turn(&self, turn: &Turn, index: usize, reading: bool) -> String {
        let audio = self.audio(index, turn, false);
        if reading {
            page::reader_turn(turn, &audio)
        } else {
            page::turn(turn, &audio)
        }
    }

    fn is_allowed_host(&self, host_only: &str) -> bool {
        let h = host_only
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']');
        if h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1" {
            return true;
        }
        match self.allowed_host.as_deref() {
            Some("0.0.0.0" | "::") => !h.is_empty(),
            Some(bound) => {
                h.eq_ignore_ascii_case(bound.trim_start_matches('[').trim_end_matches(']'))
            }
            None => false,
        }
    }

    fn check_request_origin(&self, request: &Request) -> Result<(), (u16, &'static str)> {
        let host_hdr = header(&request.headers, "host");
        if let Some(host_val) = host_hdr {
            let host_only = strip_host_port(host_val);
            if !self.is_allowed_host(host_only) {
                return Err((403, "不允许的 Host 请求头"));
            }
        }
        if request.method != "GET" && request.method != "HEAD" {
            let fetch_site = header(&request.headers, "sec-fetch-site");
            if let Some(site) = fetch_site
                && !site.eq_ignore_ascii_case("same-origin")
                && !site.eq_ignore_ascii_case("none")
            {
                return Err((403, "拒绝跨站请求"));
            }
            if let Some(origin) = header(&request.headers, "origin") {
                if origin.eq_ignore_ascii_case("null") {
                    // 仅当浏览器通过不可伪造的 Fetch Metadata 明确断言同源时放行（兼容旧页或特定隐私模式 POST 表单）；
                    // 沙盒 iframe / file:// / 跨站请求均不会携带 Sec-Fetch-Site: same-origin，仍一律拒绝。
                    if fetch_site.is_some_and(|s| s.eq_ignore_ascii_case("same-origin")) {
                        return Ok(());
                    }
                    return Err((403, "拒绝 null Origin 跨站请求"));
                }
                let origin_authority = origin
                    .strip_prefix("http://")
                    .or_else(|| origin.strip_prefix("https://"))
                    .ok_or((403, "Origin 协议无效"))?;
                if origin_authority.contains(['/', '?', '#', '@']) {
                    return Err((403, "Origin 格式无效"));
                }
                if !self.is_allowed_host(strip_host_port(origin_authority)) {
                    return Err((403, "拒绝跨站 Origin"));
                }
                if let Some(host_val) = host_hdr
                    && !origin_authority.eq_ignore_ascii_case(host_val.trim())
                {
                    return Err((403, "Origin 与 Host 不一致"));
                }
            }
        }
        Ok(())
    }

    /// 处理一个请求，把完整的响应写到 `out`。
    pub fn respond(&self, request: &Request, out: &mut dyn Write) -> io::Result<()> {
        if let Err((status, message)) = self.check_request_origin(request) {
            return Response::text(status, message).write(out);
        }
        let path = request.target.split('?').next().unwrap_or("/");
        let cookie = request_cookie(&request.headers);
        let theme = request_theme(&request.headers);
        match (request.method.as_str(), path) {
            ("GET", "/healthz") => Response::text(200, "ok").write(out),
            ("GET", "/favicon.ico") => Response::text(204, "").write(out),
            ("GET", "/") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let mut state = client.lock();
                let book = request
                    .target
                    .strip_prefix("/?book=")
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|_| self.reading(&state))
                    .and_then(|i| self.reader.as_ref()?.titles.get(i))
                    .map(String::as_str);
                let html = self.page_with_book(&mut state, theme, book);
                Response::html(200, html, set_cookie.then(|| set_cookie_header(&id))).write(out)
            }
            ("POST", "/theme") => {
                let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body)
                else {
                    return Response::text(400, "invalid form").write(out);
                };
                let next_theme = Theme::parse(
                    form.text("theme")
                        .ok()
                        .flatten()
                        .as_deref()
                        .unwrap_or("auto"),
                );
                self.invalidate_scan_cache();
                let next = safe_next_path(form.text("next").ok().flatten().as_deref());
                Response::redirect(next, Some(set_theme_cookie(next_theme))).write(out)
            }
            ("POST", "/device") => self.switch_device(request, cookie.as_deref(), out),
            ("POST", "/chat") => self.chat(request, cookie.as_deref(), theme, out),
            ("POST", "/retry") => self.retry(cookie.as_deref(), theme, out),
            ("POST", "/chat/new") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie_header = set_cookie.then(|| set_cookie_header(&id));
                match client.stop_and_wait() {
                    Ok(mut state) => {
                        if !state.turns.is_empty() {
                            state.archive_active_if_nonempty();
                            state.active_thread_id = state.next_thread_id;
                            state.next_thread_id += 1;
                            state.serial += 1;
                        }
                        // 在释放 state 锁前入队 Reset，避免并发 POST /chat 抢先排在 Reset 之前。
                        self.send_job(Job::Reset { client: id });
                        drop(state);
                    }
                    Err(mut state) => {
                        state.notice = Some("上一个任务仍在执行中，请稍后再新建对话。".into());
                    }
                }
                Response::redirect("/", cookie_header).write(out)
            }
            ("POST", "/chat/select") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie_header = set_cookie.then(|| set_cookie_header(&id));
                let Ok(Some(raw_id)) = form_value(&request.body, "id") else {
                    return Response::text(400, "invalid form").write(out);
                };
                let Ok(target_id) = raw_id.parse::<u64>() else {
                    return Response::text(400, "invalid id").write(out);
                };
                match client.stop_and_wait() {
                    Ok(mut state) => {
                        if target_id != state.active_thread_id
                            && let Some(pos) =
                                state.saved_threads.iter().position(|t| t.id == target_id)
                        {
                            let selected = state.saved_threads.remove(pos);
                            state.archive_active_if_nonempty();
                            state.active_thread_id = selected.id;
                            state.turns = selected.turns;
                            state.context = selected.context;
                            state.model = selected.model;
                            state.effective_device = selected.effective_device;
                            state.serial += 1;
                            self.send_job(Job::Reset { client: id });
                            drop(state);
                        }
                    }
                    Err(mut state) => {
                        state.notice = Some("上一个任务仍在执行中，请稍后再切换对话。".into());
                    }
                }
                Response::redirect("/", cookie_header).write(out)
            }
            ("POST", "/chat/delete") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie_header = set_cookie.then(|| set_cookie_header(&id));
                let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body)
                else {
                    return Response::text(400, "invalid form").write(out);
                };
                let Ok(Some(raw_id)) = form.text("id") else {
                    return Response::text(400, "invalid form").write(out);
                };
                let Ok(target_id) = raw_id.parse::<u64>() else {
                    return Response::text(400, "invalid id").write(out);
                };
                self.invalidate_scan_cache();
                let next = safe_next_path(form.text("next").ok().flatten().as_deref());
                let mut state = client.lock();
                state.saved_threads.retain(|t| t.id != target_id);
                drop(state);
                Response::redirect(next, cookie_header).write(out)
            }
            ("POST", "/chat/settings") => self.chat_settings(request, cookie.as_deref(), out),
            ("GET", "/export") => self.export(cookie.as_deref(), out),
            ("GET", "/speech") => self.speech(request, cookie.as_deref(), out),
            ("POST", "/model") => self.switch_model(request, cookie.as_deref(), out),
            ("POST", "/stop") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                drop(client.stop_and_wait());
                Response::redirect("/", set_cookie.then(|| set_cookie_header(&id))).write(out)
            }
            ("POST", "/reset") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie_header = set_cookie.then(|| set_cookie_header(&id));
                match client.stop_and_wait() {
                    Ok(mut state) => {
                        state.turns.clear();
                        state.context = None;
                        state.serial += 1;
                        // 在释放 state 锁前入队 Reset，避免并发 POST /chat 抢先排在 Reset 之前。
                        self.send_job(Job::Reset { client: id });
                        drop(state);
                    }
                    Err(mut state) => {
                        state.notice = Some("上一个任务仍在执行中，请稍后再清空对话。".into());
                    }
                }
                Response::redirect("/", cookie_header).write(out)
            }
            // ---------------- 视觉质检工作台（/vision） ----------------
            ("GET", "/vision") => {
                let query = request.target.split_once('?').map_or("", |(_, q)| q);
                let tab = VisionTab::parse(
                    form_value(query.as_bytes(), "tab")
                        .ok()
                        .flatten()
                        .as_deref(),
                );
                let src = form_value(query.as_bytes(), "src")
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| "demo".into());
                let current_path = match tab {
                    VisionTab::Inspect => "/vision",
                    VisionTab::Stream => "/vision?tab=stream",
                    VisionTab::Archive => "/vision?tab=archive",
                };
                let status = self.shell_status_from_cookie(theme, current_path, cookie.as_deref());
                let html = self.vision.render_page(tab, &src, &status);
                Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out)
            }
            ("POST", "/vision/device") => {
                self.vision_device(request, cookie.as_deref(), theme, out)
            }
            ("GET", "/vision/panel") => {
                let html = self.vision.render_panel();
                Response::html_with_policy(200, html, None, VISION_PANEL_CSP, "SAMEORIGIN")
                    .write(out)
            }
            ("GET", "/vision/stream.mjpg") => self.vision.write_mjpeg_stream(out),
            ("GET", "/vision/result.png") => match self.vision.latest_png() {
                Some(png) => {
                    let mut resp = Response::new(200, "image/png", png);
                    resp.headers
                        .push(("Cache-Control".to_string(), "no-store".to_string()));
                    resp.write(out)
                }
                None => Response::text(404, "暂无质检结果图像").write(out),
            },
            ("GET", "/vision/status.json") => {
                let body = self.vision.status_json().into_bytes();
                let mut resp = Response::new(200, "application/json; charset=utf-8", body);
                resp.headers
                    .push(("Cache-Control".to_string(), "no-store".to_string()));
                resp.write(out)
            }
            ("GET", "/vision/archive.json") => match self.vision.export_archive_json() {
                Ok(json) => {
                    let mut resp =
                        Response::new(200, "application/json; charset=utf-8", json.into_bytes());
                    resp.headers.push((
                        "Content-Disposition".to_string(),
                        "attachment; filename=\"chestnut-archive.json\"".to_string(),
                    ));
                    resp.headers
                        .push(("Cache-Control".to_string(), "no-store".to_string()));
                    resp.write(out)
                }
                Err(err) => Response::text(404, &err).write(out),
            },
            ("POST", "/vision/inspect") => {
                self.vision_inspect(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/vision/demo-step") => {
                let target_step = form_value(&request.body, "step")
                    .ok()
                    .flatten()
                    .and_then(|v| v.parse::<usize>().ok());
                if let Err(err) = self.vision.step_demo_to(target_step) {
                    let html =
                        self.vision_error_page(&err, VisionTab::Inspect, theme, cookie.as_deref());
                    return Response::html_with_policy(200, html, None, VISION_CSP, "DENY")
                        .write(out);
                }
                Response::redirect("/vision", None).write(out)
            }
            ("POST", "/vision/demo-recheck") => {
                if let Err(err) = self.vision.run_recheck_demo() {
                    let html =
                        self.vision_error_page(&err, VisionTab::Inspect, theme, cookie.as_deref());
                    return Response::html_with_policy(200, html, None, VISION_CSP, "DENY")
                        .write(out);
                }
                Response::redirect("/vision", None).write(out)
            }
            ("POST", "/vision/archive/import") => {
                self.vision_archive_import(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/vision/stream/start") => {
                self.vision_stream_start(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/vision/stream/stop") => {
                self.vision.stop_stream();
                Response::redirect("/vision?tab=stream", None).write(out)
            }
            ("POST", "/vision/archive") => {
                let next = form_value(&request.body, "next")
                    .ok()
                    .flatten()
                    .as_deref()
                    .map(|p| safe_next_path(Some(p)))
                    .unwrap_or("/vision");
                self.vision.archive_active();
                Response::redirect(next, None).write(out)
            }
            ("POST", "/vision/reset") => {
                let next = form_value(&request.body, "next")
                    .ok()
                    .flatten()
                    .as_deref()
                    .map(|p| safe_next_path(Some(p)))
                    .unwrap_or("/vision");
                self.vision.reset_tracker();
                Response::redirect(next, None).write(out)
            }
            ("POST", "/vision/config") => self.vision_config(request, out),
            ("POST", "/vision/self-train/toggle") => {
                self.vision_self_train_toggle(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/vision/self-train/now") => {
                self.vision_self_train_now(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/vision/feedback") => {
                self.vision_feedback(request, cookie.as_deref(), theme, out)
            }
            // ---------------- 语音工作台（/audio，按会话隔离） ----------------
            ("GET", "/audio") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie_header = set_cookie.then(|| set_cookie_header(&id));
                let status = self.shell_status_for(theme, "/audio", Some(&client.lock()));
                let speech = self.speech_arc();
                let hearing = self.hearing_arc();
                let html = client
                    .audio
                    .render_page(speech.as_deref(), hearing.as_deref(), &status);
                Response::html(200, html, cookie_header).write(out)
            }
            ("GET", "/audio/tts/clip") => self.audio_tts_clip(request, cookie.as_deref(), out),
            ("POST", "/audio/tts") => self.audio_tts(request, cookie.as_deref(), out),
            ("POST", "/audio/asr") => self.audio_asr(request, cookie.as_deref(), out),
            // ---------------- 训练与自治进化工作台（/train） ----------------
            ("GET", "/train") => {
                let status = self.shell_status_from_cookie(theme, "/train", cookie.as_deref());
                let html = self.train_studio.render_page(&status);
                Response::html(200, html, None).write(out)
            }
            ("POST", "/train/start") => self.train_start(request, out),
            ("POST", "/train/stop") => {
                self.train_studio.stop();
                Response::redirect("/train", None).write(out)
            }
            // ---------------- 模型与运行时中心（/models） ----------------
            ("GET", "/models") => self.models_page(cookie.as_deref(), theme, None, out),
            ("POST", "/models/verify") => {
                self.models_verify(request, cookie.as_deref(), theme, out)
            }
            // ---------------- 插件中心（/plugins） ----------------
            ("GET", "/plugins") => {
                self.plugins_page(cookie.as_deref(), theme, None, None, None, out)
            }
            ("POST", "/plugins/enable") => {
                self.plugins_toggle(request, cookie.as_deref(), theme, true, out)
            }
            ("POST", "/plugins/disable") => {
                self.plugins_toggle(request, cookie.as_deref(), theme, false, out)
            }
            ("POST", "/plugins/rollback") => {
                self.plugins_rollback(request, cookie.as_deref(), theme, out)
            }
            ("POST", "/plugins/run-op") => {
                self.plugins_run_op(request, cookie.as_deref(), theme, out)
            }
            (
                _,
                "/theme"
                | "/device"
                | "/chat"
                | "/retry"
                | "/chat/new"
                | "/chat/select"
                | "/chat/delete"
                | "/chat/settings"
                | "/stop"
                | "/reset"
                | "/model"
                | "/vision/device"
                | "/vision/inspect"
                | "/vision/demo-step"
                | "/vision/demo-recheck"
                | "/vision/stream/start"
                | "/vision/stream/stop"
                | "/vision/archive"
                | "/vision/archive/import"
                | "/vision/reset"
                | "/vision/config"
                | "/vision/self-train/toggle"
                | "/vision/self-train/now"
                | "/vision/feedback"
                | "/audio/tts"
                | "/audio/asr"
                | "/train/start"
                | "/train/stop"
                | "/models/verify"
                | "/plugins/enable"
                | "/plugins/disable"
                | "/plugins/rollback"
                | "/plugins/run-op",
            ) => Response::text(405, "method not allowed")
                .with_allow("POST")
                .write(out),
            (
                _,
                "/"
                | "/healthz"
                | "/speech"
                | "/export"
                | "/vision"
                | "/vision/panel"
                | "/vision/stream.mjpg"
                | "/vision/result.png"
                | "/vision/status.json"
                | "/vision/archive.json"
                | "/audio"
                | "/audio/tts/clip"
                | "/train"
                | "/models"
                | "/plugins",
            ) => Response::text(405, "method not allowed")
                .with_allow("GET")
                .write(out),
            _ => Response::text(404, "not found").write(out),
        }
    }

    fn switch_model(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let Ok(Some(model)) = form.text("model") else {
            return Response::text(400, "invalid form").write(out);
        };
        let next = safe_next_path(form.text("next").ok().flatten().as_deref());
        if model == READER_ID {
            let Some(reader) = &self.reader else {
                return Response::text(400, "未挂接阅读编码器存档").write(out);
            };
            match client.stop_and_wait() {
                Ok(mut state) if !self.reading(&state) => {
                    state.start_separate_thread();
                    state.model = Some((READER_ID.into(), reader.description.clone()));
                    state.effective_device = Some(Device::Cpu);
                    self.send_job(Job::Reset { client: id });
                }
                Err(mut state) => state.notice = Some("上一轮尚未停止，请稍后重试。".into()),
                _ => {}
            }
            return Response::redirect(next, cookie_header).write(out);
        }
        if self.reader.is_none() {
            self.invalidate_scan_cache();
        }
        // 仅允许切换到已发现的模型、启动时显式指定的默认模型，或 model/ 目录内合法路径（防任意路径探测）。
        let model = if self.is_mock {
            model
        } else {
            let trimmed = model.trim();
            let discovered = self
                .chat_choices()
                .into_iter()
                .find(|m| m.path != READER_ID && (m.path == trimmed || m.name == trimmed))
                .map(|m| m.path);
            let is_default = !self.default_model.is_empty()
                && trimmed == self.default_model
                && trimmed != READER_ID;
            let in_model_root = if let Ok(root) = std::fs::canonicalize(nncoss_nn::MODEL_ROOT)
                && let Ok(cand) = std::fs::canonicalize(trimmed)
                && cand.starts_with(&root)
            {
                Some(cand.display().to_string())
            } else {
                None
            };
            match discovered
                .or_else(|| is_default.then(|| trimmed.to_string()))
                .or(in_model_root)
            {
                Some(allowed) => allowed,
                None => {
                    client.lock().notice =
                        Some("仅允许切换到 model/ 目录内已存在的模型或启动默认模型。".into());
                    return Response::redirect(next, cookie_header).write(out);
                }
            }
        };
        // 标记 busy 后立即释放状态锁，避免阻塞加载模型期间饿死同一会话的其他请求。
        let (wanted_dev, system, history) = match client.stop_and_wait() {
            Ok(mut state) => {
                state.busy = true;
                (
                    state.requested_device.unwrap_or(self.default_device),
                    state.system_prompt.clone(),
                    if self.reading(&state) {
                        Vec::new()
                    } else {
                        state.turns.clone()
                    },
                )
            }
            Err(mut state) => {
                state.notice = Some("上一个任务仍在执行中，请稍后再切换模型。".into());
                return Response::redirect(next, cookie_header).write(out);
            }
        };
        let (replies, reply) = channel();
        let sent = self.send_job(Job::Switch {
            client: id.clone(),
            model,
            device: Some(wanted_dev),
            system,
            history,
            replies,
        });
        let result = if sent {
            reply.recv_timeout(Duration::from_secs(120)).ok()
        } else {
            None
        };
        let mut state = client.lock();
        state.notice = Some(match result {
            Some(Ok(switched)) => {
                let notice = if self.reading(&state) {
                    state.start_separate_thread();
                    if let Some(reader) = &self.reader {
                        let _ = reader.jobs.send(Job::Reset { client: id });
                    }
                    format!("已切换到 {}。", switched.description)
                } else if switched.device != wanted_dev {
                    format!(
                        "已换成 {}（该模型自动使用 {} 模式），对话接着用。",
                        switched.description,
                        device_display_name(switched.device),
                    )
                } else {
                    format!("已换成 {}，对话接着用。", switched.description)
                };
                state.model = Some((switched.path, switched.description));
                // 只记录该模型实际生效的设备，保留用户 requested_device，切回支持 GPU 的模型时自动恢复。
                state.effective_device = Some(switched.device);
                state.context = switched.context;
                notice
            }
            Some(Err(error)) => format!("没有换模型：{error}"),
            None => "推理线程已退出".to_string(),
        });
        state.busy = false;
        drop(state);
        client.idle.notify_all();
        Response::redirect(next, cookie_header).write(out)
    }

    fn switch_device(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let Some(wanted_dev) = form
            .text("device")
            .ok()
            .flatten()
            .as_deref()
            .and_then(parse_device_name)
        else {
            return Response::text(400, "invalid device").write(out);
        };
        self.invalidate_scan_cache();
        let next = safe_next_path(form.text("next").ok().flatten().as_deref());
        // 模拟模式或待机无模型时直接更新会话偏好设备，待加载模型时自动生效。
        let (model_path, system, history) = match client.stop_and_wait() {
            Ok(state) if self.reading(&state) => {
                return Response::text(400, "阅读编码器对话使用存档指定的设备。").write(out);
            }
            Ok(mut state) => {
                let path = state
                    .model
                    .as_ref()
                    .map(|(p, _)| p.clone())
                    .unwrap_or_else(|| self.default_model.clone());
                if self.is_mock || path.is_empty() {
                    state.requested_device = Some(wanted_dev);
                    state.effective_device = Some(wanted_dev);
                    state.notice = Some(format!(
                        "已切换至 {} 模式。",
                        device_display_name(wanted_dev)
                    ));
                    return Response::redirect(next, cookie_header).write(out);
                }
                state.busy = true;
                (path, state.system_prompt.clone(), state.turns.clone())
            }
            Err(mut state) => {
                state.notice = Some("上一个任务仍在执行中，请稍后再切换计算设备。".into());
                return Response::redirect(next, cookie_header).write(out);
            }
        };
        let (replies, reply) = channel();
        let sent = self.send_job(Job::Switch {
            client: id,
            model: model_path,
            device: Some(wanted_dev),
            system,
            history,
            replies,
        });
        let result = if sent {
            reply.recv_timeout(Duration::from_secs(120)).ok()
        } else {
            None
        };
        let mut state = client.lock();
        state.notice = Some(match result {
            Some(Ok(switched)) => {
                let notice = if switched.device == wanted_dev {
                    format!(
                        "已切换至 {}（{}）。",
                        device_display_name(switched.device),
                        switched.description,
                    )
                } else {
                    format!(
                        "当前模型暂不支持纯 {}，已自动运行于 {}（{}）。",
                        device_display_name(wanted_dev),
                        device_display_name(switched.device),
                        switched.description,
                    )
                };
                state.model = Some((switched.path, switched.description));
                state.requested_device = Some(wanted_dev);
                state.effective_device = Some(switched.device);
                state.context = switched.context;
                notice
            }
            Some(Err(error)) => format!("未能切换计算设备：{error}"),
            None => "推理线程已退出".to_string(),
        });
        state.busy = false;
        drop(state);
        client.idle.notify_all();
        Response::redirect(next, cookie_header).write(out)
    }

    fn chat_settings(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let temp = form
            .text("temperature")
            .ok()
            .flatten()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 2.0));
        let max_tokens = form
            .text("max_tokens")
            .ok()
            .flatten()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.min(8192));
        let system = form.text("system").ok().flatten().map(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.chars().take(2000).collect::<String>())
            }
        });
        match client.stop_and_wait() {
            Ok(state) if self.reading(&state) => {
                return Response::text(400, "阅读编码器对话使用存档参数。").write(out);
            }
            Ok(mut state) => {
                if let Some(t) = temp {
                    state.temperature = Some(t);
                }
                if let Some(m) = max_tokens {
                    state.max_new_tokens = Some(m);
                }
                if let Some(sys_opt) = system
                    && state.system_prompt != sys_opt
                {
                    state.system_prompt = sys_opt;
                    self.send_job(Job::Reset { client: id });
                }
                state.notice = Some("已保存对话生成参数。".into());
            }
            Err(mut state) => {
                state.notice = Some("上一个任务仍在执行中，请稍后再保存参数。".into());
            }
        }
        Response::redirect("/", cookie_header).write(out)
    }

    fn vision_device(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let Ok(Some(dev)) = form.text("device") else {
            return Response::text(400, "invalid form").write(out);
        };
        let kind = match dev.as_str() {
            "gpu" => DeviceKind::Gpu,
            "cpu" => DeviceKind::Cpu,
            _ => return Response::text(400, "invalid device").write(out),
        };
        let next = form
            .text("next")
            .ok()
            .flatten()
            .as_deref()
            .map(|p| safe_next_path(Some(p)))
            .unwrap_or("/vision");
        let tab = vision_tab_from_path(next);
        if let Err(err) = self.vision.set_device_kind(kind) {
            let html = self.vision_error_page(&err, tab, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect(next, None).write(out)
    }

    fn vision_inspect(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let archive_before = form.text("archive_before").ok().flatten().is_some();
        let uploaded = form.files("image");
        let batch: Vec<(&str, &[u8])> = uploaded
            .iter()
            .map(|f| (f.filename.as_deref().unwrap_or("image"), f.value.as_slice()))
            .collect();
        if let Err(err) = self.vision.inspect_batch(&batch, archive_before) {
            let html = self.vision_error_page(&err, VisionTab::Inspect, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect("/vision", None).write(out)
    }

    fn vision_archive_import(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let Some(file) = form.file("archive") else {
            let html = self.vision_error_page(
                "请选择要导入的 JSON 档案文件。",
                VisionTab::Archive,
                theme,
                cookie,
            );
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        };
        if let Err(err) = self.vision.import_archive_json(&file.value) {
            let html = self.vision_error_page(&err, VisionTab::Archive, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect("/vision?tab=archive", None).write(out)
    }

    fn vision_stream_start(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let kind = form
            .text("source")
            .ok()
            .flatten()
            .unwrap_or_else(|| "demo".into());
        let target = form.text("target").ok().flatten().unwrap_or_default();
        let target = target.trim();
        let fps = form
            .text("fps")
            .ok()
            .flatten()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(2.0);
        let source = match kind.as_str() {
            "demo" => Ok(StreamSource::Demo { fps }),
            "dir" => {
                if target.is_empty() {
                    Err("请填写本地图片目录路径（例如 tmp/vision_check）".to_string())
                } else {
                    Ok(StreamSource::Dir {
                        path: PathBuf::from(target),
                        fps,
                    })
                }
            }
            "mjpeg" => {
                if !target.starts_with("http://") {
                    Err("请填写以 http:// 开头的局域网 MJPEG 流地址".to_string())
                } else {
                    Ok(StreamSource::MjpegUrl {
                        url: target.to_string(),
                    })
                }
            }
            "camera" => Ok(StreamSource::Camera {
                device: if target.is_empty() {
                    "0".to_string()
                } else {
                    target.to_string()
                },
                fps,
            }),
            other => Err(format!("未知输入源类型：{other}")),
        };
        let result = source.and_then(|src| self.vision.start_stream(src));
        if let Err(err) = result {
            let status = self.shell_status_from_cookie(theme, "/vision?tab=stream", cookie);
            let mut page = self.vision.render_page(VisionTab::Stream, &kind, &status);
            let banner = format!(
                "<main class=\"workspace\">\n<div class=\"banner banner-error\">{}</div>\n",
                escape_html(&err)
            );
            if let Some(pos) = page.find("<main class=\"workspace\">\n") {
                page.replace_range(pos..pos + "<main class=\"workspace\">\n".len(), &banner);
            }
            return Response::html_with_policy(200, page, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect("/vision?tab=stream", None).write(out)
    }

    fn vision_config(&self, request: &Request, out: &mut dyn Write) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let mm_per_px = form
            .text("mm_per_px")
            .ok()
            .flatten()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.5);
        let score = form
            .text("score")
            .ok()
            .flatten()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.45);
        let next = form
            .text("next")
            .ok()
            .flatten()
            .as_deref()
            .map(|p| safe_next_path(Some(p)))
            .unwrap_or("/vision");
        self.vision.update_config(mm_per_px, score);
        Response::redirect(next, None).write(out)
    }

    fn vision_self_train_toggle(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let enable = matches!(
            form.text("enable").ok().flatten().as_deref(),
            Some("on" | "1" | "true")
        );
        let next = form
            .text("next")
            .ok()
            .flatten()
            .as_deref()
            .map(|p| safe_next_path(Some(p)))
            .unwrap_or("/vision");
        let tab = vision_tab_from_path(next);
        if let Err(err) = self.vision.toggle_self_train(enable) {
            let html = self.vision_error_page(&err, tab, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect(next, None).write(out)
    }

    fn vision_self_train_now(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let next = form
            .text("next")
            .ok()
            .flatten()
            .as_deref()
            .map(|p| safe_next_path(Some(p)))
            .unwrap_or("/vision");
        let tab = vision_tab_from_path(next);
        if let Err(err) = self.vision.trigger_self_train_now() {
            let html = self.vision_error_page(&err, tab, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect(next, None).write(out)
    }

    fn vision_feedback(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let Ok(Some(raw_id)) = form.text("obj_id") else {
            return Response::text(400, "invalid form").write(out);
        };
        let Ok(obj_id) = raw_id.parse::<u64>() else {
            return Response::text(400, "invalid obj_id").write(out);
        };
        let actual_is_bad = match form.text("actual").ok().flatten().as_deref() {
            Some("bad") => true,
            Some("good") => false,
            _ => return Response::text(400, "invalid actual").write(out),
        };
        let next = form
            .text("next")
            .ok()
            .flatten()
            .as_deref()
            .map(|p| safe_next_path(Some(p)))
            .unwrap_or("/vision");
        let tab = vision_tab_from_path(next);
        if let Err(err) = self.vision.submit_operator_feedback(obj_id, actual_is_bad) {
            let html = self.vision_error_page(&err, tab, theme, cookie);
            return Response::html_with_policy(200, html, None, VISION_CSP, "DENY").write(out);
        }
        Response::redirect(next, None).write(out)
    }

    fn vision_error_page(
        &self,
        error: &str,
        tab: VisionTab,
        theme: Theme,
        cookie: Option<&str>,
    ) -> String {
        let current_path = match tab {
            VisionTab::Inspect => "/vision",
            VisionTab::Stream => "/vision?tab=stream",
            VisionTab::Archive => "/vision?tab=archive",
        };
        let status = self.shell_status_from_cookie(theme, current_path, cookie);
        let mut page = self.vision.render_page(tab, "demo", &status);
        let banner = format!(
            "<main class=\"workspace\">\n<div class=\"banner banner-error\">{}</div>\n",
            escape_html(error)
        );
        if let Some(pos) = page.find("<main class=\"workspace\">\n") {
            page.replace_range(pos..pos + "<main class=\"workspace\">\n".len(), &banner);
        }
        page
    }

    fn audio_tts(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let text = form.text("text").ok().flatten().unwrap_or_default();
        let speaker = form.text("speaker").ok().flatten().unwrap_or_default();
        let language = form.text("language").ok().flatten().unwrap_or_default();
        client
            .audio
            .synthesize(self.speech_arc(), &text, &speaker, &language);
        Response::redirect("/audio", cookie_header).write(out)
    }

    fn audio_tts_clip(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Some(client) = self.lookup_client(cookie) else {
            return Response::text(404, "音频片段不存在或会话已过期").write(out);
        };
        let query = request
            .target
            .split_once('?')
            .map_or("", |(_, query)| query);
        let Ok(Some(id_str)) = form_value(query.as_bytes(), "id") else {
            return Response::text(400, "缺少 id").write(out);
        };
        let Ok(id) = id_str.parse::<u64>() else {
            return Response::text(400, "id 无效").write(out);
        };
        let Some(wav) = client.audio.clip(id) else {
            return Response::text(404, "音频片段不存在或已过期").write(out);
        };
        let range = header(&request.headers, "range");
        Response::audio(&wav, range).write(out)
    }

    fn audio_asr(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        match form.file("audio") {
            Some(file) => {
                let name = file.filename.as_deref().unwrap_or("audio");
                client
                    .audio
                    .transcribe(self.hearing_arc(), name, &file.value);
            }
            None => {
                client.audio.transcribe(self.hearing_arc(), "", &[]);
            }
        }
        Response::redirect("/audio", cookie_header).write(out)
    }

    fn train_start(&self, request: &Request, out: &mut dyn Write) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let field = |k| form.text(k).ok().flatten().unwrap_or_default();
        self.train_studio.start(
            &field("mode"),
            &field("model"),
            &field("data"),
            &field("out"),
            &field("device"),
            &field("method"),
            &field("proposer"),
            &field("steps"),
            &field("extra"),
        );
        Response::redirect("/train", None).write(out)
    }

    fn models_page(
        &self,
        cookie: Option<&str>,
        theme: Theme,
        verify_error: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let (path, desc, active_device, notice, status) = match self.lookup_client(cookie) {
            Some(client) => {
                let mut state = client.lock();
                let (p, d) = state
                    .model
                    .clone()
                    .unwrap_or_else(|| (self.default_model.clone(), self.description.clone()));
                let dev = state
                    .effective_device
                    .or(state.requested_device)
                    .unwrap_or(self.default_device);
                let note = state.notice.take();
                let st = self.shell_status_for(theme, "/models", Some(&state));
                (p, d, dev, note, st)
            }
            None => (
                self.default_model.clone(),
                self.description.clone(),
                self.default_device,
                None,
                self.shell_status_for(theme, "/models", None),
            ),
        };
        let cached_models = (!self.is_mock).then(|| self.cached_scan().1);
        let html = models_view::render_page(&models_view::ModelsPageCtx {
            current_llm_path: &path,
            current_llm_desc: &desc,
            active_device,
            gpu_name: self.gpu_name.as_deref(),
            verifier: &self.verifier,
            notice: notice.as_deref(),
            verify_error,
            shell_status: &status,
            models: cached_models.as_deref().map(Vec::as_slice),
        });
        Response::html(200, html, None).write(out)
    }

    fn models_verify(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(Some(path)) = form_value(&request.body, "path") else {
            return Response::text(400, "invalid form").write(out);
        };
        match self.verifier.request(&path) {
            Ok(_) => Response::redirect("/models", None).write(out),
            Err(err) => self.models_page(cookie, theme, Some(&err), out),
        }
    }

    fn plugins_page(
        &self,
        cookie: Option<&str>,
        theme: Theme,
        notice: Option<&str>,
        error: Option<&str>,
        op_output: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let status = self.shell_status_from_cookie(theme, "/plugins", cookie);
        let store = nncoss_plugin::PluginStore::open(nncoss_plugin::PluginStore::default_root());
        let (plugins, list_err) = match store.list() {
            Ok(list) => (list, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        let err_ref = error.or(list_err.as_deref());
        let root_str = store.root().display().to_string();
        let builtins = nncoss_runtime::kinds();
        let html = plugins_view::render_page(&plugins_view::PluginsPageCtx {
            plugin_root: &root_str,
            builtin_kinds: &builtins,
            plugins: &plugins,
            notice,
            error: err_ref,
            op_output,
            shell_status: &status,
        });
        Response::html(200, html, None).write(out)
    }

    fn plugins_toggle(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        enable: bool,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(Some(id)) = form_value(&request.body, "id") else {
            return Response::text(400, "invalid form").write(out);
        };
        let store = nncoss_plugin::PluginStore::open(nncoss_plugin::PluginStore::default_root());
        let builtins = nncoss_runtime::kinds();
        let res = if enable {
            store.enable(&id, &builtins)
        } else {
            store.disable(&id, false)
        };
        match res {
            Ok(()) => Response::redirect("/plugins", None).write(out),
            Err(err) => self.plugins_page(cookie, theme, None, Some(&err), None, out),
        }
    }

    fn plugins_rollback(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(Some(id)) = form_value(&request.body, "id") else {
            return Response::text(400, "invalid form").write(out);
        };
        let store = nncoss_plugin::PluginStore::open(nncoss_plugin::PluginStore::default_root());
        let builtins = nncoss_runtime::kinds();
        match store.rollback(&id, &builtins) {
            Ok(rec) => {
                let msg = format!("已回滚插件 {} 至版本 {}", rec.id, rec.active_version);
                self.plugins_page(cookie, theme, Some(&msg), None, None, out)
            }
            Err(err) => self.plugins_page(cookie, theme, None, Some(&err), None, out),
        }
    }

    fn plugins_run_op(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(Some(op)) = form_value(&request.body, "op") else {
            return Response::text(400, "invalid form").write(out);
        };
        let input_raw = form_value(&request.body, "input")
            .ok()
            .flatten()
            .unwrap_or_default();
        let attrs = form_value(&request.body, "attrs")
            .ok()
            .flatten()
            .unwrap_or_default();
        let parsed: Result<Vec<f32>, String> = input_raw
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<f32>()
                    .map_err(|_| format!("无效浮点数：{s}"))
            })
            .collect();
        let vals = match parsed {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                return self.plugins_page(cookie, theme, None, Some("输入向量不能为空"), None, out);
            }
            Err(e) => return self.plugins_page(cookie, theme, None, Some(&e), None, out),
        };
        let store = nncoss_plugin::PluginStore::open(nncoss_plugin::PluginStore::default_root());
        let reg = nncoss_plugin::PluginRegistry::with_store(store);
        let result = reg.resolve_op(&op).and_then(|found| {
            if !found {
                return Err(format!("未找到已启用算子：{op}"));
            }
            let arr = nncoss_nn::Array::Host(vals);
            let out_arrs = reg.ops().invoke(&op, &[&arr], &attrs)?;
            let out_vals = out_arrs[0].to_vec()?;
            Ok(format!("{op} => {out_vals:?}"))
        });
        match result {
            Ok(txt) => {
                self.plugins_page(cookie, theme, Some("算子执行成功"), None, Some(&txt), out)
            }
            Err(err) => self.plugins_page(cookie, theme, None, Some(&err), None, out),
        }
    }

    /// `GET /export`：把当前会话导出为 Markdown 附件。
    fn export(&self, cookie: Option<&str>, out: &mut dyn Write) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let state = client.lock();
        let description = state
            .model
            .as_ref()
            .map(|(_, desc)| desc.as_str())
            .unwrap_or(&self.description);
        let mut md = format!("# nncoss 对话\n\n模型：{description}\n");
        for turn in &state.turns {
            md.push_str(&format!("\n## 你\n\n{}\n\n## 助手\n\n", turn.user));
            if !turn.thinking.is_empty() {
                for line in turn.thinking.lines() {
                    md.push_str(&format!("> {line}\n"));
                }
                md.push('\n');
            }
            md.push_str(&turn.reply);
            md.push('\n');
        }
        drop(state);
        let mut response = Response::new(200, "text/markdown; charset=utf-8", md.into_bytes());
        response.headers.push((
            "Content-Disposition".to_string(),
            "attachment; filename=\"nncoss-chat.md\"".to_string(),
        ));
        response
            .headers
            .push(("Cache-Control".to_string(), "no-store".to_string()));
        if set_cookie {
            response
                .headers
                .push(("Set-Cookie".to_string(), set_cookie_header(&id)));
        }
        response.write(out)
    }

    /// `POST /retry`：重新生成上一轮回复（流式输出，保持零 JS）。
    fn retry(&self, cookie: Option<&str>, theme: Theme, out: &mut dyn Write) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let mut state = match client.stop_and_wait() {
            Ok(state) => state,
            Err(mut state) => {
                state.notice = Some("上一个任务仍在执行中，请稍后再重试。".into());
                return Response::redirect("/", cookie_header).write(out);
            }
        };
        let Some(last) = state.turns.last().cloned() else {
            drop(state);
            return Response::redirect("/", cookie_header).write(out);
        };
        let history = state.turns.clone();
        state.turns.pop();
        let thinking = state.thinking.unwrap_or(self.options.thinking);
        let search = state.search.unwrap_or(self.search);
        let tools = state.tools.unwrap_or(self.tools);
        state.busy = true;
        state.serial += 1;
        state.stop = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&state.stop);
        let model = state.model.clone();
        let device = state.requested_device;
        let system = state.system_prompt.clone();
        let options = self.effective_options(&state, thinking);
        let reading = self.reading(&state);
        let mut html = self.head(&state, theme, true);
        html.push_str(&page::composer(
            state.serial,
            (!reading).then_some([thinking, search, tools]),
            None,
            true,
            self.hearing_arc().is_some(),
            !state.turns.is_empty(),
        ));
        html.push_str(page::CONVERSATION_START);
        for (index, turn) in state.turns.iter().enumerate() {
            html.push_str(&self.history_turn(turn, index, reading));
        }
        let index = state.turns.len();
        drop(state);
        html.push_str(&page::user(&last.user));
        let (streaming, start) = Streaming::for_mode(reading);
        html.push_str(&start);

        let (replies, pieces) = channel();
        if !self.send_job(Job::Retry {
            client: id,
            model: model.map(|(path, _)| path),
            device,
            system,
            options,
            tools,
            history,
            stop: Arc::clone(&stop),
            replies,
        }) {
            let mut state = client.lock();
            state.turns.push(last);
            state.busy = false;
            drop(state);
            client.idle.notify_all();
            return Response::text(500, "推理线程已退出").write(out);
        }
        let mut alive = Response::stream_head(cookie_header)
            .write_head(out)
            .and_then(|()| out.write_all(html.as_bytes()))
            .and_then(|()| out.flush())
            .is_ok();
        if !alive {
            stop.store(true, Ordering::SeqCst);
        }
        let mut write = |text: &str| {
            if alive
                && out
                    .write_all(text.as_bytes())
                    .and_then(|()| out.flush())
                    .is_err()
            {
                alive = false;
                stop.store(true, Ordering::SeqCst);
            }
        };
        let mut streaming = streaming;
        loop {
            match pieces.recv() {
                Ok(Piece::Searched(result)) => write(&page::searched(&result)),
                Ok(Piece::Delta { thinking, text }) => write(&streaming.delta(thinking, &text)),
                Ok(Piece::Call(call)) => write(&streaming.tool_call(&call)),
                Ok(Piece::Output(text)) => write(&streaming.tool_output(&text)),
                Ok(Piece::Result(result)) => write(&streaming.tool_result(&result)),
                Ok(Piece::Done {
                    turn,
                    used,
                    capacity,
                }) => {
                    let autoplay = self.speech_arc().as_deref().is_some_and(Speech::autoplay);
                    let end = streaming.finish(
                        &turn,
                        &self.audio(index, &turn, autoplay),
                        Some((used, capacity)),
                    );
                    client.finish(Some((*turn, used, capacity)));
                    write(&end);
                    write(page::PAGE_END);
                    break;
                }
                Ok(Piece::Failed(error)) => {
                    write(&streaming.fail(&error));
                    write(page::PAGE_END);
                    let mut state = client.lock();
                    state.turns.push(last);
                    state.busy = false;
                    drop(state);
                    client.idle.notify_all();
                    break;
                }
                Err(_) => {
                    write(&streaming.fail("推理线程已退出"));
                    write(page::PAGE_END);
                    let mut state = client.lock();
                    state.turns.push(last);
                    state.busy = false;
                    drop(state);
                    client.idle.notify_all();
                    break;
                }
            }
        }
        Ok(())
    }

    /// `/speech?turn=序号&key=摘要`：这个会话第几轮回答的语音（WAV，支持 Range）。
    fn speech(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Some(speech) = self.speech_arc() else {
            return Response::text(404, "没有语音模型").write(out);
        };
        let query = request
            .target
            .split_once('?')
            .map_or("", |(_, query)| query);
        let field = |name| form_value(query.as_bytes(), name);
        let (Ok(Some(turn)), Ok(Some(key))) = (field("turn"), field("key")) else {
            return Response::text(400, "需要 turn 与 key").write(out);
        };
        let Ok(index) = turn.parse::<usize>() else {
            return Response::text(400, "turn 无效").write(out);
        };
        // 只读已有的会话，不新建。
        let client = cookie.and_then(valid_session_id).and_then(|id| {
            self.clients
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&id)
                .cloned()
        });
        let reply = client
            .and_then(|client| {
                client
                    .lock()
                    .turns
                    .get(index)
                    .map(|turn| turn.reply.clone())
            })
            .filter(|reply| format!("{:016x}", speech.key(reply)) == key);
        let Some(reply) = reply else {
            return Response::text(404, "这段回答已经不在对话中").write(out);
        };
        let wav = match speech.wav(&reply) {
            Ok(wav) => wav,
            Err(error) => return Response::text(500, &format!("朗读失败：{error}")).write(out),
        };
        let range = request
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("range"))
            .map(|(_, value)| value.as_str());
        Response::audio(&wav, range).write(out)
    }

    fn chat(
        &self,
        request: &Request,
        cookie: Option<&str>,
        theme: Theme,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let field = |name| form.text(name);
        let (Ok(prompt), Ok(serial), Ok(think), Ok(search), Ok(tools)) = (
            field("prompt"),
            field("serial"),
            field("think"),
            field("search"),
            field("tools"),
        ) else {
            return Response::text(400, "invalid form").write(out);
        };
        let reading_at_start = self.reader_session(cookie);
        let mut prompt = prompt.unwrap_or_default();
        if reading_at_start && prompt.contains("\r\n") {
            // HTML forms serialize textarea line breaks as CRLF.
            prompt = prompt.replace("\r\n", "\n");
        }
        if let Some(message) = prompt_error(&prompt, reading_at_start) {
            return Response::text(413, message).write(out);
        }
        let (id, set_cookie, client) = self.client(cookie);
        let mut cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let serial = serial.and_then(|serial| serial.parse::<u64>().ok());
        if prompt.trim().len() != prompt.len() {
            prompt = prompt.trim().to_string();
        }
        // 语音：若已加载 ASR，立即先发出流式响应头与“正在识别语音…”提示，避免浏览器在长音频转写期间白屏等待。
        let mut heard_notice = None;
        let mut stream_started = false;
        let mut stream_alive = true;
        if let Some(audio) = form.file("audio")
            && serial.is_none_or(|serial| serial == client.lock().serial)
        {
            let name = audio.filename.as_deref().unwrap_or("");
            let heard = match self.hearing_arc() {
                Some(hearing) => {
                    let mut pre = {
                        let st = client.lock();
                        let thinking = if serial.is_some() {
                            think.is_some()
                        } else {
                            st.thinking.unwrap_or(self.options.thinking)
                        };
                        let search_on = if serial.is_some() {
                            search.is_some()
                        } else {
                            st.search.unwrap_or(self.search)
                        };
                        let tools_on = if serial.is_some() {
                            tools.is_some()
                        } else {
                            st.tools.unwrap_or(self.tools)
                        };
                        let mut h = self.head(&st, theme, true);
                        h.push_str(&page::composer(
                            st.serial + 1,
                            (!self.reading(&st)).then_some([thinking, search_on, tools_on]),
                            None,
                            true,
                            true,
                            !st.turns.is_empty(),
                        ));
                        h.push_str(page::CONVERSATION_START);
                        for (index, turn) in st.turns.iter().enumerate() {
                            h.push_str(&self.history_turn(turn, index, self.reading(&st)));
                        }
                        h
                    };
                    pre.push_str(&page::notice("正在识别语音，请稍候…"));
                    stream_started = true;
                    stream_alive = Response::stream_head(cookie_header.take())
                        .write_head(out)
                        .and_then(|()| out.write_all(pre.as_bytes()))
                        .and_then(|()| out.flush())
                        .is_ok();
                    if !stream_alive {
                        return Ok(());
                    }
                    let audio_bytes = audio.value.clone();
                    let name_owned = name.to_string();
                    let (tx, rx) = channel();
                    let _ = std::thread::Builder::new()
                        .name("nncoss-chat-asr".into())
                        .spawn(move || {
                            let _ = tx.send(hearing.transcribe(&name_owned, &audio_bytes));
                        });
                    rx.recv()
                        .unwrap_or_else(|_| Err("语音识别线程意外退出".into()))
                }
                None => Err("没有语音识别模型（下载方法见 docs/models.md）".into()),
            };
            match heard {
                Ok(heard) => {
                    if !prompt.is_empty() {
                        prompt.push('\n');
                    }
                    prompt.push_str(&heard.text);
                    if let Some(message) = prompt_error(&prompt, reading_at_start) {
                        let message = format!("合并语音转写后，{message}");
                        if stream_started {
                            let _ = out.write_all(page::notice(&message).as_bytes());
                            let _ = out.write_all(page::PAGE_END.as_bytes());
                            let _ = out.flush();
                            return Ok(());
                        }
                        return Response::text(413, &message).write(out);
                    }
                    heard_notice = Some(heard.notice);
                }
                Err(error) => {
                    let msg = format!("语音识别失败：{error}");
                    if stream_started {
                        let _ = out.write_all(page::notice(&msg).as_bytes());
                        let _ = out.write_all(page::PAGE_END.as_bytes());
                        let _ = out.flush();
                        return Ok(());
                    }
                    let mut state = client.lock();
                    state.notice = Some(msg);
                    let html = self.page(&mut state, theme);
                    return Response::html(200, html, cookie_header).write(out);
                }
            }
        }
        let prompt = prompt.as_str();
        let mut state = client.lock();
        // 空消息，或旧页面（刷新时重新提交）：只显示当前的对话。
        if prompt.is_empty() || serial.is_some_and(|serial| serial != state.serial) {
            if stream_started {
                let _ = out.write_all(page::notice("未识别到有效语音内容。").as_bytes());
                let _ = out.write_all(page::PAGE_END.as_bytes());
                let _ = out.flush();
                return Ok(());
            }
            let html = self.page(&mut state, theme);
            return Response::html(200, html, cookie_header).write(out);
        }
        // 上一轮还在生成（另一个标签页或刚离开的页面）：先停下来，重新校验页面序号避免竞态重发。
        if state.busy {
            drop(state);
            state = match client.stop_and_wait() {
                Ok(s) => s,
                Err(mut s) => {
                    if stream_started {
                        let _ = out.write_all(
                            page::notice("上一个任务仍在执行中，请稍后再发送。").as_bytes(),
                        );
                        let _ = out.write_all(page::PAGE_END.as_bytes());
                        let _ = out.flush();
                        return Ok(());
                    }
                    s.notice = Some("上一个任务仍在执行中，请稍后再发送。".into());
                    let html = self.page(&mut s, theme);
                    return Response::html(200, html, cookie_header).write(out);
                }
            };
            if serial.is_some_and(|serial| serial != state.serial) {
                if stream_started {
                    let _ = out.write_all(page::notice("页面已过期，请刷新后重试。").as_bytes());
                    let _ = out.write_all(page::PAGE_END.as_bytes());
                    let _ = out.flush();
                    return Ok(());
                }
                let html = self.page(&mut state, theme);
                return Response::html(200, html, cookie_header).write(out);
            }
        }
        let reading = self.reading(&state);
        // A parallel tab may have switched models during upload, ASR or stop.
        if reading != reading_at_start
            && let Some(message) = prompt_error(prompt, reading)
        {
            return Response::text(413, message).write(out);
        }
        if reading && (think.is_some() || search.is_some() || tools.is_some()) {
            return Response::text(400, "阅读编码器对话不使用生成开关或外部工具。").write(out);
        }
        // 带序号的表单按勾选读取；无序号表单（如语音工作台转发或脚本调用）保留当前会话开关。
        let thinking = if serial.is_some() {
            think.is_some()
        } else {
            state.thinking.unwrap_or(self.options.thinking)
        };
        let search = if serial.is_some() {
            search.is_some()
        } else {
            state.search.unwrap_or(self.search)
        };
        let tools = if serial.is_some() {
            tools.is_some()
        } else {
            state.tools.unwrap_or(self.tools)
        };
        if !reading {
            state.thinking = Some(thinking);
            state.search = Some(search);
            state.tools = Some(tools);
        }
        state.busy = true;
        state.serial += 1;
        state.stop = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&state.stop);
        let history = state.turns.clone();
        let model = state.model.clone();
        let device = state.requested_device;
        let system = state.system_prompt.clone();
        let options = self.effective_options(&state, thinking);
        let mut html = if stream_started {
            String::new()
        } else {
            let mut h = self.head(&state, theme, true);
            h.push_str(&page::composer(
                state.serial,
                (!reading).then_some([thinking, search, tools]),
                None,
                true,
                self.hearing_arc().is_some(),
                !state.turns.is_empty(),
            ));
            h.push_str(page::CONVERSATION_START);
            for (index, turn) in state.turns.iter().enumerate() {
                h.push_str(&self.history_turn(turn, index, reading));
            }
            h
        };
        let index = state.turns.len();
        drop(state);
        if let Some(notice) = &heard_notice {
            html.push_str(&page::notice(notice));
        }
        html.push_str(&page::user(prompt));
        let (streaming, start) = Streaming::for_mode(reading);
        html.push_str(&start);

        let (replies, pieces) = channel();
        if !self.send_job(Job::Send {
            client: id,
            model: model.map(|(path, _)| path),
            device,
            system,
            prompt: prompt.to_string(),
            search,
            tools,
            options,
            history,
            stop: Arc::clone(&stop),
            replies,
        }) {
            client.finish(None);
            return Response::text(500, "推理线程已退出").write(out);
        }
        // 浏览器断开后不再写，但仍等这一轮结束，把它记进历史。
        let mut alive = if stream_started {
            stream_alive
                && out
                    .write_all(html.as_bytes())
                    .and_then(|()| out.flush())
                    .is_ok()
        } else {
            Response::stream_head(cookie_header)
                .write_head(out)
                .and_then(|()| out.write_all(html.as_bytes()))
                .and_then(|()| out.flush())
                .is_ok()
        };
        if !alive {
            stop.store(true, Ordering::SeqCst);
        }
        let mut write = |text: &str| {
            if alive
                && out
                    .write_all(text.as_bytes())
                    .and_then(|()| out.flush())
                    .is_err()
            {
                alive = false;
                stop.store(true, Ordering::SeqCst);
            }
        };
        let mut streaming = streaming;
        loop {
            match pieces.recv() {
                Ok(Piece::Searched(result)) => write(&page::searched(&result)),
                Ok(Piece::Delta { thinking, text }) => write(&streaming.delta(thinking, &text)),
                Ok(Piece::Call(call)) => write(&streaming.tool_call(&call)),
                Ok(Piece::Output(text)) => write(&streaming.tool_output(&text)),
                Ok(Piece::Result(result)) => write(&streaming.tool_result(&result)),
                Ok(Piece::Done {
                    turn,
                    used,
                    capacity,
                }) => {
                    let autoplay = self.speech_arc().as_deref().is_some_and(Speech::autoplay);
                    let end = streaming.finish(
                        &turn,
                        &self.audio(index, &turn, autoplay),
                        Some((used, capacity)),
                    );
                    // 先记进历史：页面上的语音（可能自动播放）随后就会来取这一轮。
                    client.finish(Some((*turn, used, capacity)));
                    write(&end);
                    write(page::PAGE_END);
                    break;
                }
                Ok(Piece::Failed(error)) => {
                    write(&streaming.fail(&error));
                    write(page::PAGE_END);
                    client.finish(None);
                    break;
                }
                Err(_) => {
                    write(&streaming.fail("推理线程已退出"));
                    write(page::PAGE_END);
                    client.finish(None);
                    break;
                }
            }
        }
        Ok(())
    }
}

fn handle_connection(mut stream: TcpStream, app: &App) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    // 流式输出时每段都立即发出。
    let _ = stream.set_nodelay(true);
    let mut reader = DeadlineReader {
        stream: &mut stream,
        deadline: Instant::now() + Duration::from_secs(60),
    };
    let parsed = read_request_for(&mut reader, Some(app));
    match parsed {
        Ok(request) => {
            let _ = app.respond(&request, &mut stream);
        }
        Err((status, message)) => {
            let _ = Response::text(status, message).write(&mut stream);
        }
    }
}

/// 命令行参数：本程序自己的几项，其余与 `nncoss-chat` 相同。
pub struct Options {
    pub host: String,
    pub port: u16,
    pub mock: bool,
    pub reader: Option<nncoss_encoder::reading::host::Sources>,
    pub vision_model: Option<PathBuf>,
    pub vision_self_train: bool,
    pub chat: Args,
}

pub fn usage() -> String {
    // 网页工作台通过多对话会话列表管理历史，不使用命令行 --resume 快照参数。
    let web_common: String = COMMON_OPTIONS
        .lines()
        .filter(|line| !line.trim_start().starts_with("--resume"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "用法: nncoss web [选项]（或 nncoss-web）\n\n\
         吻灵枢统一本地多模态工作台（100% 纯 Rust，零 JavaScript），打开 http://127.0.0.1:8765/ 使用：\n\
         \x20 /         智能对话（多对话历史、模型一键浮层、GPU/协同/CPU 热切、温度/Token/系统提示词实时可调）\n\
         \x20 /vision   实时视觉质检（7 步演示、批量多图、MJPEG 实时流、档案导入导出、GPU/CPU 热切）\n\
         \x20 /audio    语音工作台（Qwen3-TTS 语音合成试听下载 · Qwen3-ASR 语音转写，按会话隔离）\n\
         \x20 /train    训练与自治进化（LLM SFT/LoRA · DPO 偏好对齐 · 无反向传播猜测式自我进化）\n\
         \x20 /models   模型中心（自动扫描全部模态模型、后台 SHA-256 校验与一键切换）\n\n\
         未传 --model 或 --reader 且 model/ 暂无对话模型时，将以待机模式正常启动（视觉/语音/模型中心立即可用）。\n\n\
         选项:\n\
         \x20 --host <地址>          监听地址，默认 127.0.0.1\n\
         \x20 --port <端口>          监听端口，默认 8765\n\
         \x20 --reader <存档目录>    阅读编码器对话，新会话读取最新 reader.json\n\
         \x20 --book <文件>          阅读编码器对话示范，可配合 --feed <目录>\n\
         \x20 --listening <目录>     阅读编码器倾听材料，可配合 --novels <目录> 建立本地小说索引\n\
         \x20 --vision-model <路径>  指定视觉质检 `.nncoss` 模型（默认自动发现 model/ 下视觉包）\n\
         \x20 --vision-self-train    启动时自动开启产线实时视觉自训练（亦可随时在 /vision 网页一键开关）\n\
         \x20 --mock                 不加载模型，回复“MOCK_REPLY:”加上提问（验收用）\n\
         {web_common}"
    )
}

/// 解析参数；`-h`／`--help` 时返回 None。
pub fn parse_args<I>(args: I) -> Result<Option<Options>, String>
where
    I: IntoIterator<Item = String>,
{
    let (mut host, mut port, mut mock) = ("127.0.0.1".to_string(), 8765u16, false);
    let (mut vision_model, mut vision_self_train) = (None, false);
    let (mut state, mut book, mut feed, mut listening, mut novels) = (None, None, None, None, None);
    let mut rest = Vec::new();
    let mut args = args.into_iter();
    while let Some(argument) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{argument} 缺少参数值"));
        match argument.as_str() {
            "--reader" | "--book" | "--feed" | "--listening" | "--novels" => {
                let target = match argument.as_str() {
                    "--reader" => &mut state,
                    "--book" => &mut book,
                    "--feed" => &mut feed,
                    "--listening" => &mut listening,
                    _ => &mut novels,
                };
                let path = value()?;
                if path.is_empty()
                    || path.starts_with("--")
                    || target.replace(PathBuf::from(path)).is_some()
                {
                    return Err(format!("{argument} 需要一个路径且不能重复"));
                }
            }
            "--host" => host = value()?,
            "--port" => {
                port = value()?
                    .parse()
                    .map_err(|_| "--port 必须是有效端口".to_string())?
            }
            "--vision-model" => vision_model = Some(PathBuf::from(value()?)),
            "--vision-self-train" => vision_self_train = true,
            "--mock" => mock = true,
            _ => rest.push(argument),
        }
    }
    let Some(chat) = nncoss_chat::options::parse(rest, false)? else {
        return Ok(None);
    };
    if state.is_none()
        && (book.is_some() || feed.is_some() || listening.is_some() || novels.is_some())
    {
        return Err("对话示范、倾听和小说目录需要 --reader <存档目录>".into());
    }
    if state.is_some() && mock {
        return Err("--reader 不能与 --mock 同时启用".into());
    }
    let reader = state.map(|state| nncoss_encoder::reading::host::Sources {
        state,
        book,
        feed,
        listening,
        novels,
    });
    Ok(Some(Options {
        host,
        port,
        mock,
        reader,
        vision_model,
        vision_self_train,
        chat,
    }))
}

pub fn serve(options: Options) -> Result<(), String> {
    if let Some(threads) = options.chat.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有推理线程。
        let _ = nncoss_core::pool::set_threads(threads);
    }
    let backend = if options.mock {
        Backend::Mock
    } else if options.chat.model_explicit {
        eprintln!(
            "nncoss-web 正在加载模型 {}",
            options.chat.engine.model.display()
        );
        Backend::Engine(options.chat.engine.clone())
    } else if options.reader.is_some() {
        Backend::Standby(options.chat.engine.clone())
    } else {
        if options.chat.engine.model.exists() {
            eprintln!(
                "nncoss-web 正在加载模型 {}",
                options.chat.engine.model.display()
            );
        } else {
            eprintln!("nncoss-web 未在 model/ 下发现对话模型，将以待机模式启动统一工作台");
        }
        Backend::Auto(options.chat.engine.clone())
    };
    let device_options = options.chat.engine.device_options();
    let has_knowledge = options.chat.knowledge.is_some();
    let mut app = App::new_with_knowledge(
        backend,
        options.chat.system.clone(),
        options.chat.knowledge.clone(),
        options.chat.generation,
    )?;
    if let Some(sources) = options.reader {
        eprintln!(
            "nncoss-web 正在挂接阅读编码器存档 {}",
            sources.state.display()
        );
        app.attach_reader(sources, !options.chat.model_explicit)?;
    }
    app.search = options.chat.search;
    app.tools = options.chat.tools || has_knowledge;
    app.allowed_host = Some(options.host.clone());
    if matches!(options.host.as_str(), "0.0.0.0" | "::") {
        eprintln!(
            "警告：nncoss-web 正在监听全部网卡（{}:{}）且未启用身份认证，请勿直接暴露在不可信网络中。",
            options.host, options.port
        );
    }
    if !options.mock {
        app.gpu_name =
            nncoss_nn::Device::gpu_with(device_options.preference, device_options.precision)
                .ok()
                .map(|dev| dev.name());
        let vision_path = options
            .vision_model
            .clone()
            .or_else(|| nncoss_vision::find_model(Path::new(nncoss_nn::MODEL_ROOT)));
        if let Some(ref path) = vision_path {
            eprintln!(
                "nncoss-web 已挂接视觉质检工作台（{}，/vision 首次使用时加载）",
                path.display()
            );
        }
        app.audio_device = device_options;
        app.speak = options.chat.speak;
        app.vision = VisionStudio::new(vision_path, device_options);
        if options.vision_self_train && app.vision.is_ready() {
            if let Err(err) = app.vision.toggle_self_train(true) {
                eprintln!("nncoss-web 启动产线实时自训练失败（已回退待机）：{err}");
            } else {
                eprintln!("nncoss-web 已开启产线实时视觉自训练（零停机热切换）");
            }
        }
        match nncoss_tts::find_model(Path::new(nncoss_tts::cli::MODEL_ROOT)) {
            Some(path) => {
                eprintln!(
                    "nncoss-web 可以朗读回答与语音合成（{}，第一次播放时加载）",
                    path.display()
                );
                *app.speech.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(
                    Speech::new_on(&path, options.chat.speak, device_options),
                ));
            }
            None if options.chat.speak => {
                return Err("--speak 需要 model/ 下的 Qwen3-TTS 模型（见 docs/models.md）".into());
            }
            None => {}
        }
        if let Some(path) = nncoss_asr::find_model(Path::new(nncoss_asr::cli::MODEL_ROOT)) {
            eprintln!(
                "nncoss-web 可以识别语音输入与音频转写（{}，第一次上传时加载）",
                path.display()
            );
            *app.hearing.lock().unwrap_or_else(|p| p.into_inner()) =
                Some(Arc::new(Hearing::new_on(&path, device_options)));
        }
    }
    let app = Arc::new(app);
    let listener = TcpListener::bind((options.host.as_str(), options.port))
        .map_err(|error| format!("无法绑定 {}:{}：{error}", options.host, options.port))?;
    eprintln!(
        "nncoss Studio 统一工作台已就绪（{}），请访问 http://{}:{}/  （/vision · /audio · /train · /models）",
        app.description, options.host, options.port
    );
    struct ConnGuard(Arc<AtomicUsize>);
    impl Drop for ConnGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        let acquired = {
            let mut cur = active.load(Ordering::Acquire);
            loop {
                if cur >= MAX_CONCURRENT_CONNECTIONS {
                    break false;
                }
                match active.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break true,
                    Err(next) => cur = next,
                }
            }
        };
        if !acquired {
            let _ = Response::text(503, "并发连接过多，请稍后重试").write(&mut stream);
            continue;
        }
        let guard = ConnGuard(Arc::clone(&active));
        let app = Arc::clone(&app);
        if std::thread::Builder::new()
            .name("nncoss-http".into())
            .spawn(move || {
                let _guard = guard;
                handle_connection(stream, &app);
            })
            .is_err()
        {
            // guard 在此处释放并回退计数；stream 已移入闭包。
        }
    }
    Ok(())
}

pub fn run_from_args<I>(args: I) -> Result<(), String>
where
    I: IntoIterator<Item = String>,
{
    match parse_args(args)? {
        Some(options) => serve(options),
        None => {
            println!("{}", usage());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
