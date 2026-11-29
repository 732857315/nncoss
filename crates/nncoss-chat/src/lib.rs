//! 本地对话：加载 nncoss-llm 模型与分词器，按 Qwen3 的聊天模板在 CPU 或 GPU 上流式生成。
//!
//! 命令行 `nncoss-chat` 用它，终端界面与网页界面计划改用同一套接口。[`Engine`] 加载一次模型，
//! 可以开多个 [`Conversation`]；[`Conversation::send`] 每生成一个 token 回调一次（思考与回答
//! 分开），回调返回 false 时停止，已生成的部分留在对话里，可以接着说。
//!
//! 对话的 KV Cache 一直保留：每一轮只 prefill 新的部分（上一轮回复的结尾与这一轮的提问）。
//! 生成出错时按文字重放整个对话，恢复到出错前的状态。

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nncoss_gpu::{Gpu, GpuModel, GpuSession, Preference};
use nncoss_llm::{Config, Model, ModelLoader, Sampler, SamplingConfig, Session};
use tokenizers::Tokenizer;

pub mod browser;
pub mod cli;
pub mod commands;
pub mod options;
pub mod search;
pub mod tui;
pub mod workbench;

pub use search::{Grounding, Searcher, Source};
pub use workbench::{ModelInfo, Workbench};

/// 默认模型：已导出的 Q4，否则 f32（CPU）；GPU 默认用 INT8，否则 f32。
pub const DEFAULT_Q4_MODEL: &str = "model/Qwen3-0.6B/qwen3-0.6b-q4.nncossllm";
pub const DEFAULT_INT8_MODEL: &str = "model/Qwen3-0.6B-ncnn-int8/qwen3-0.6b-ncnn-int8.nncossllm";
pub const DEFAULT_F32_MODEL: &str = "model/Qwen3-0.6B/qwen3-0.6b-f32.nncossllm";
/// 模型目录里没有 tokenizer.json 时使用的分词器。
pub const DEFAULT_TOKENIZER: &str = "model/Qwen3-0.6B/tokenizer.json";
/// 不思考时 assistant 回合的开头（Qwen3 模板 enable_thinking=False 的写法）。
pub const NO_THINKING: &str = "<think>\n\n</think>\n\n";
/// GPU 上一个对话默认的最大位置数（GPU 目前最多 4096）。
pub const DEFAULT_GPU_CONTEXT: usize = 4096;

/// 在哪里运行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// 独立显卡（Vulkan）；支持 INT8 与 f32 模型，见 docs/gpu.md。
    Gpu,
}

/// 未指定模型时使用的文件。
pub fn default_model(device: Device) -> PathBuf {
    let candidates: &[&str] = match device {
        Device::Cpu => &[DEFAULT_Q4_MODEL, DEFAULT_F32_MODEL],
        Device::Gpu => &[DEFAULT_INT8_MODEL, DEFAULT_F32_MODEL],
    };
    candidates
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(candidates[candidates.len() - 1]))
}

/// 未指定分词器时依次找：模型同目录的 tokenizer.json；同级目录中名字是本目录名开头的那个
/// （如 `Qwen3-0.6B-ncnn-int8` 用 `Qwen3-0.6B`，`MNN-Pocket-0.3B-GGUF` 用 `MNN-Pocket-0.3B`，
/// 取最长的）；都没有时用 [`DEFAULT_TOKENIZER`]。
pub fn default_tokenizer(model: &Path) -> PathBuf {
    let beside = model.with_file_name("tokenizer.json");
    if beside.is_file() {
        return beside;
    }
    let directory = model.parent();
    let name = directory
        .and_then(Path::file_name)
        .map(|name| name.to_string_lossy().into_owned());
    let siblings = directory
        .and_then(Path::parent)
        .and_then(|root| std::fs::read_dir(root).ok());
    if let (Some(name), Some(siblings)) = (name, siblings) {
        let best = siblings
            .flatten()
            .filter_map(|entry| {
                let sibling = entry.file_name().to_string_lossy().into_owned();
                let tokenizer = entry.path().join("tokenizer.json");
                (sibling != name && name.starts_with(&sibling) && tokenizer.is_file())
                    .then_some((sibling.len(), tokenizer))
            })
            .max_by_key(|(length, _)| *length);
        if let Some((_, tokenizer)) = best {
            return tokenizer;
        }
    }
    PathBuf::from(DEFAULT_TOKENIZER)
}

#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub model: PathBuf,
    /// None：见 [`default_tokenizer`]。
    pub tokenizer: Option<PathBuf>,
    pub device: Device,
    /// GPU 上每个对话的最大位置数（CPU 用模型的上限）。
    pub gpu_context: usize,
    /// 读取模型文件的块大小。
    pub chunk_bytes: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            model: default_model(Device::Cpu),
            tokenizer: None,
            device: Device::Cpu,
            gpu_context: DEFAULT_GPU_CONTEXT,
            chunk_bytes: 1 << 20,
        }
    }
}

/// 一次回复的设置。
#[derive(Clone, Copy, Debug)]
pub struct GenerationOptions {
    /// 回复最多的 token 数（思考也算在内）；0 表示不限，直到模型结束或上下文用满。
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    /// 第 n 轮用 seed + n，同一个对话里每轮的随机数不同、整体可复现。
    pub seed: u64,
    /// 允许模型先思考（Qwen3 的思考模式）。
    pub thinking: bool,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 0,
            sampling: SamplingConfig {
                temperature: 0.6,
                top_k: 20,
                top_p: 0.95,
            },
            seed: 42,
            thinking: false,
        }
    }
}

#[derive(Debug)]
pub enum ChatError {
    /// 对话已经用满上下文，需要清空后再说。
    ContextFull {
        used: usize,
        capacity: usize,
    },
    /// 还没有可以重新生成的回复。
    NoTurns,
    Tokenizer(String),
    Generation(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::ContextFull { used, capacity } => write!(
                formatter,
                "上下文已满（已用 {used} / {capacity} 个位置），请清空对话后再试"
            ),
            ChatError::NoTurns => write!(formatter, "还没有可以重新生成的回复"),
            ChatError::Tokenizer(message) => write!(formatter, "分词失败：{message}"),
            ChatError::Generation(message) => write!(formatter, "生成失败：{message}"),
        }
    }
}

impl std::error::Error for ChatError {}

struct Special {
    eos: Vec<u32>,
    think_start: Option<u32>,
    think_end: Option<u32>,
}

enum Backend {
    Cpu(Arc<Model>),
    /// 模型在进程结束前不释放（对话借用它）。
    Gpu(&'static GpuModel),
}

/// 加载好的模型与分词器。
pub struct Engine {
    backend: Backend,
    config: Config,
    tokenizer: Tokenizer,
    special: Special,
    model_path: PathBuf,
    device_name: String,
    gpu_context: usize,
}

fn load_model(path: &Path, chunk_bytes: usize) -> Result<Model, String> {
    let file =
        File::open(path).map_err(|error| format!("无法打开模型 {}：{error}", path.display()))?;
    let total = file
        .metadata()
        .map_err(|error| format!("无法读取模型信息：{error}"))?
        .len() as usize;
    let mut loader = ModelLoader::new(total);
    let mut reader = BufReader::new(file);
    let mut buffer = vec![0u8; chunk_bytes.max(4096)];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("读取模型失败：{error}"))?;
        if read == 0 {
            break;
        }
        loader
            .write(&buffer[..read])
            .map_err(|error| error.to_string())?;
    }
    loader.finish().map_err(|error| error.to_string())
}

impl Engine {
    /// 从文件加载模型与分词器。
    pub fn load(options: &EngineOptions) -> Result<Self, String> {
        let model = load_model(&options.model, options.chunk_bytes)?;
        let tokenizer_path = options
            .tokenizer
            .clone()
            .unwrap_or_else(|| default_tokenizer(&options.model));
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|error| format!("无法加载分词器 {}：{error}", tokenizer_path.display()))?;
        let vocabulary = tokenizer.get_vocab_size(true);
        if vocabulary > model.config().vocab_size {
            return Err(format!(
                "分词器 {} 有 {vocabulary} 个词，模型只有 {} 个，两者不配套；请用 --tokenizer 指定",
                tokenizer_path.display(),
                model.config().vocab_size
            ));
        }
        Self::from_parts(model, tokenizer, options)
    }

    /// 用已经加载的模型与分词器（`options` 中只用 device、gpu_context 与 model 的文件名）。
    pub fn from_parts(
        model: Model,
        tokenizer: Tokenizer,
        options: &EngineOptions,
    ) -> Result<Self, String> {
        let config = model.config().clone();
        let id = |token: &str| tokenizer.token_to_id(token);
        let Some(end) = id("<|im_end|>") else {
            return Err("分词器中没有 <|im_end|>：目前只支持 Qwen 系列的聊天模型".into());
        };
        let mut eos = vec![end];
        eos.extend(id("<|endoftext|>"));
        let special = Special {
            eos,
            think_start: id("<think>"),
            think_end: id("</think>"),
        };
        let (backend, device_name) = match options.device {
            Device::Cpu => (Backend::Cpu(Arc::new(model)), "CPU".to_string()),
            Device::Gpu => {
                let gpu = Gpu::new(Preference::Discrete).map_err(|error| {
                    format!(
                        "没有可用的 GPU：{error}（macOS 上经 MoltenVK 运行，环境变量见 docs/gpu.md）"
                    )
                })?;
                let name = format!("GPU（{}）", gpu.name());
                let uploaded = GpuModel::new(&gpu, &model).map_err(|error| {
                    format!("{error}（GPU 支持 INT8 与 f32 模型，例如 {DEFAULT_INT8_MODEL}）")
                })?;
                // 权重已在显存中，释放内存中的一份。
                drop(model);
                (Backend::Gpu(Box::leak(Box::new(uploaded))), name)
            }
        };
        Ok(Self {
            backend,
            config,
            tokenizer,
            special,
            model_path: options.model.clone(),
            device_name,
            gpu_context: options.gpu_context,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// 例如“qwen3-0.6b-q4.nncossllm · CPU”。
    pub fn description(&self) -> String {
        let name = self
            .model_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.model_path.display().to_string());
        format!("{name} · {}", self.device_name)
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn device(&self) -> Device {
        match self.backend {
            Backend::Cpu(_) => Device::Cpu,
            Backend::Gpu(_) => Device::Gpu,
        }
    }

    /// 开始一个新对话，可带系统提示。对话持有引擎的引用计数，换模型见 [`Conversation::switch_engine`]。
    pub fn conversation(self: &Arc<Self>, system: Option<&str>) -> Result<Conversation, ChatError> {
        Ok(Conversation {
            engine: Arc::clone(self),
            session: self.new_session()?,
            system: system.map(str::to_string),
            turns: Vec::new(),
            open: false,
        })
    }

    fn new_session(&self) -> Result<Backed, ChatError> {
        Ok(match &self.backend {
            Backend::Cpu(model) => Backed::Cpu(Box::new(
                Session::new(model.clone(), 0)
                    .map_err(|error| ChatError::Generation(error.to_string()))?,
            )),
            Backend::Gpu(model) => {
                let capacity = self.gpu_context.min(self.config.max_context);
                Backed::Gpu(
                    Box::new(
                        GpuSession::new(model, capacity)
                            .map_err(|error| ChatError::Generation(error.to_string()))?,
                    ),
                    capacity,
                )
            }
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| ChatError::Tokenizer(error.to_string()))
    }
}

/// 一个对话的 KV Cache 所在的会话。
enum Backed {
    Cpu(Box<Session>),
    /// GPU 会话与它的位置上限。
    Gpu(Box<GpuSession<'static>>, usize),
}

impl Backed {
    fn position(&self) -> usize {
        match self {
            Backed::Cpu(session) => session.position(),
            Backed::Gpu(session, _) => session.position(),
        }
    }
}

/// 一轮问答的统计。
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// 这一轮 prefill 的 token 数（上一轮的结尾、系统提示与这一轮的提问）。
    pub prompt_tokens: usize,
    /// 生成的 token 数（含思考）。
    pub generated_tokens: usize,
    /// 从发送到第一个 token。
    pub first_token: Duration,
    /// 从发送到生成结束。
    pub total: Duration,
}

impl Stats {
    /// 第一个 token 之后的生成速度（tokens/s）；不到两个 token 时为 None。
    pub fn decode_rate(&self) -> Option<f64> {
        let seconds = (self.total - self.first_token).as_secs_f64();
        (self.generated_tokens > 1 && seconds > 0.0)
            .then(|| (self.generated_tokens - 1) as f64 / seconds)
    }
}

/// 为什么结束。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// 模型输出了结束标记。
    Done,
    /// 达到 max_new_tokens 或上下文的上限。
    Length,
    /// 回调要求停止。
    Stopped,
}

#[derive(Clone, Debug)]
pub struct Turn {
    pub user: String,
    /// 思考的内容（没有思考时为空）。
    pub thinking: String,
    pub reply: String,
    pub stats: Stats,
    pub finish: Finish,
    /// 这一轮放进提问的参考资料（联网搜索；没有时为默认值）。
    pub grounding: Grounding,
}

impl Turn {
    /// 实际发给模型的提问：参考资料在前，问题在后。
    pub fn prompt(&self) -> String {
        format!("{}{}", self.grounding.context, self.user)
    }
}

/// 流式输出的一段文字。多字节字符没凑齐时 `text` 为空，这时也会回调（便于随时停止）。
#[derive(Clone, Copy, Debug)]
pub struct Delta<'a> {
    /// 属于思考还是回答。
    pub thinking: bool,
    pub text: &'a str,
}

pub struct Conversation {
    engine: Arc<Engine>,
    session: Backed,
    system: Option<String>,
    turns: Vec<Turn>,
    /// 上一轮的回复还没以 <|im_end|> 结束（下一轮开头补上）。
    open: bool,
}

impl Conversation {
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// 换一个模型接着说：在新模型上按文字重放系统提示与已有的各轮。
    /// 重放失败（例如历史超出新模型的上下文）时留在原来的模型上并返回错误。
    pub fn switch_engine(&mut self, engine: Arc<Engine>) -> Result<(), ChatError> {
        let previous = std::mem::replace(&mut self.engine, engine);
        match self.rebuild() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.engine = previous;
                self.rebuild()?;
                Err(error)
            }
        }
    }

    /// 去掉最后一轮的回复，用同一个提问重新生成。
    pub fn retry(
        &mut self,
        options: &GenerationOptions,
        on_delta: impl FnMut(Delta<'_>) -> bool,
    ) -> Result<&Turn, ChatError> {
        let last = self.turns.pop().ok_or(ChatError::NoTurns)?;
        if let Err(error) = self.rebuild() {
            self.turns.push(last);
            return Err(error);
        }
        let grounding = last.grounding.clone();
        self.send_grounded(&last.user, grounding, options, on_delta)
    }

    /// 对话的 Markdown 文本（保存用）。
    pub fn transcript(&self) -> String {
        let mut text = format!("# nncoss 对话\n\n模型：{}\n", self.engine.description());
        if let Some(system) = &self.system {
            text.push_str(&format!("\n系统提示：{system}\n"));
        }
        for turn in &self.turns {
            text.push_str(&format!("\n## 你\n\n{}\n\n## 助手\n\n", turn.user));
            if !turn.thinking.is_empty() {
                for line in turn.thinking.lines() {
                    text.push_str(&format!("> {line}\n"));
                }
                text.push('\n');
            }
            text.push_str(&turn.reply);
            text.push('\n');
            if !turn.grounding.sources.is_empty() {
                text.push_str(&format!("\n联网搜索“{}”的来源：\n\n", turn.grounding.query));
                for (index, source) in turn.grounding.sources.iter().enumerate() {
                    text.push_str(&format!(
                        "{}. [{}]({})\n",
                        index + 1,
                        source.title,
                        source.url
                    ));
                }
            }
        }
        text
    }

    pub fn system(&self) -> Option<&str> {
        self.system.as_deref()
    }

    /// 已用与可用的位置数。
    pub fn context(&self) -> (usize, usize) {
        let capacity = match &self.session {
            Backed::Cpu(_) => self.engine.config.max_context,
            Backed::Gpu(_, capacity) => *capacity,
        };
        (self.session.position(), capacity)
    }

    /// 清空对话（保留系统提示）。
    pub fn reset(&mut self) -> Result<(), ChatError> {
        self.session = self.engine.new_session()?;
        self.turns.clear();
        self.open = false;
        Ok(())
    }

    /// 换成给定的各轮（例如之前为省内存释放的对话）：新建会话，按文字重放系统提示与这些轮。
    pub fn restore(&mut self, turns: Vec<Turn>) -> Result<(), ChatError> {
        self.turns = turns;
        let result = self.rebuild();
        if result.is_err() {
            self.turns.clear();
            self.session = self.engine.new_session()?;
        }
        result
    }

    /// 换系统提示并清空对话。
    pub fn set_system(&mut self, system: Option<&str>) -> Result<(), ChatError> {
        self.system = system.map(str::to_string);
        self.reset()
    }

    /// 发送一条消息并流式生成回复，每个 token 调用一次 `on_delta`；返回 false 时停止。
    pub fn send(
        &mut self,
        user: &str,
        options: &GenerationOptions,
        on_delta: impl FnMut(Delta<'_>) -> bool,
    ) -> Result<&Turn, ChatError> {
        self.send_grounded(user, Grounding::default(), options, on_delta)
    }

    /// 带参考资料（如联网搜索的结果）发送：资料放在提问前面，并记在这一轮里（重新生成与
    /// 换模型重放时照样带上）。
    pub fn send_grounded(
        &mut self,
        user: &str,
        grounding: Grounding,
        options: &GenerationOptions,
        on_delta: impl FnMut(Delta<'_>) -> bool,
    ) -> Result<&Turn, ChatError> {
        let engine = Arc::clone(&self.engine);
        let mut text = String::new();
        if self.session.position() == 0 {
            if let Some(system) = &self.system {
                text.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            }
        }
        if self.open {
            text.push_str("<|im_end|>\n");
        }
        text.push_str(&format!(
            "<|im_start|>user\n{}{user}<|im_end|>\n<|im_start|>assistant\n",
            grounding.context
        ));
        if !options.thinking {
            text.push_str(NO_THINKING);
        }
        let prompt = engine.encode(&text)?;
        let (used, capacity) = self.context();
        // 给回复结尾的 <|im_end|> 与换行留两个位置。
        let room = capacity.saturating_sub(used + prompt.len() + 2);
        if room == 0 {
            return Err(ChatError::ContextFull { used, capacity });
        }
        let limit = match options.max_new_tokens {
            0 => room,
            cap => cap.min(room),
        };
        let seed = options.seed.wrapping_add(self.turns.len() as u64);
        let mut stream = Stream::new(&engine, on_delta);
        let started = Instant::now();
        let generated = match &mut self.session {
            Backed::Cpu(session) => session
                .set_sampler(options.sampling, seed)
                .and_then(|()| {
                    session.generate_with(&prompt, limit, &engine.special.eos, |token| {
                        stream.push(token, started)
                    })
                })
                .map_err(|error| error.to_string()),
            Backed::Gpu(session, _) => Sampler::new(options.sampling, seed)
                .map_err(|error| error.to_string())
                .and_then(|mut sampler| {
                    generate_gpu(
                        session,
                        &mut sampler,
                        &prompt,
                        limit,
                        &engine.special.eos,
                        |token| stream.push(token, started),
                    )
                }),
        };
        let generated = match generated {
            Ok(generated) => generated,
            Err(error) => {
                // 会话里可能留下了这一轮的一部分：按文字重放到这一轮之前。
                self.rebuild()?;
                return Err(ChatError::Generation(error));
            }
        };
        let total = started.elapsed();
        let (thinking, reply, first_token, stopped) = stream.finish()?;
        let finish = if stopped {
            Finish::Stopped
        } else if generated.len() == limit {
            Finish::Length
        } else {
            Finish::Done
        };
        self.open = true;
        self.turns.push(Turn {
            user: user.to_string(),
            thinking,
            reply,
            stats: Stats {
                prompt_tokens: prompt.len(),
                generated_tokens: generated.len(),
                first_token: first_token.unwrap_or(total),
                total,
            },
            finish,
            grounding,
        });
        Ok(self.turns.last().expect("刚加入"))
    }

    /// 新建会话，按文字重放系统提示与已有的各轮。
    fn rebuild(&mut self) -> Result<(), ChatError> {
        self.session = self.engine.new_session()?;
        self.open = false;
        let text = history_text(self.system.as_deref(), &self.turns);
        if text.is_empty() {
            return Ok(());
        }
        let tokens = self.engine.encode(&text)?;
        match &mut self.session {
            Backed::Cpu(session) => session.prefill(&tokens).map_err(|error| error.to_string()),
            Backed::Gpu(session, _) => session.prefill(&tokens).map_err(|error| error.to_string()),
        }
        .map_err(ChatError::Generation)
    }
}

/// 对话的完整文字（每一轮都以 <|im_end|> 结束）。
fn history_text(system: Option<&str>, turns: &[Turn]) -> String {
    let mut text = String::new();
    if let Some(system) = system {
        text.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    }
    for turn in turns {
        text.push_str(&format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            turn.prompt()
        ));
        if turn.thinking.is_empty() {
            text.push_str(NO_THINKING);
        } else {
            text.push_str(&format!("<think>\n{}\n</think>\n\n", turn.thinking));
        }
        text.push_str(&turn.reply);
        text.push_str("<|im_end|>\n");
    }
    text
}

/// GPU 上的生成：每个 token 先回调再写入 KV Cache；停止时这个 token 也已写入。
fn generate_gpu(
    session: &mut GpuSession<'_>,
    sampler: &mut Sampler,
    prompt: &[u32],
    limit: usize,
    eos: &[u32],
    mut on_token: impl FnMut(u32) -> bool,
) -> Result<Vec<u32>, String> {
    session.prefill(prompt).map_err(|error| error.to_string())?;
    let mut generated = Vec::new();
    while generated.len() < limit {
        let logits = session.last_logits().map_err(|error| error.to_string())?;
        let token = sampler.sample(logits).map_err(|error| error.to_string())?;
        if eos.contains(&token) {
            break;
        }
        generated.push(token);
        let keep = on_token(token);
        session.decode(token).map_err(|error| error.to_string())?;
        if !keep {
            break;
        }
    }
    Ok(generated)
}

/// 把生成的 token 分成思考与回答两段，各自增量解码成文字。
struct Stream<'e, F> {
    engine: &'e Engine,
    thinking: bool,
    think: Detokenizer,
    answer: Detokenizer,
    on_delta: F,
    first_token: Option<Duration>,
    stopped: bool,
    error: Option<String>,
}

impl<'e, F: FnMut(Delta<'_>) -> bool> Stream<'e, F> {
    fn new(engine: &'e Engine, on_delta: F) -> Self {
        Self {
            engine,
            thinking: false,
            think: Detokenizer::default(),
            answer: Detokenizer::default(),
            on_delta,
            first_token: None,
            stopped: false,
            error: None,
        }
    }

    /// 返回是否继续生成。
    fn push(&mut self, token: u32, started: Instant) -> bool {
        self.first_token.get_or_insert_with(|| started.elapsed());
        let special = &self.engine.special;
        let text = if Some(token) == special.think_start {
            self.thinking = true;
            Ok(String::new())
        } else if Some(token) == special.think_end {
            self.thinking = false;
            self.think.finish(&self.engine.tokenizer)
        } else if self.thinking {
            self.think.push(&self.engine.tokenizer, token)
        } else {
            self.answer.push(&self.engine.tokenizer, token)
        };
        let text = match text {
            Ok(text) => text,
            Err(error) => {
                self.error = Some(error);
                return false;
            }
        };
        let thinking = self.thinking || Some(token) == special.think_end;
        if !(self.on_delta)(Delta {
            thinking,
            text: &text,
        }) {
            self.stopped = true;
        }
        !self.stopped
    }

    /// (思考, 回答, 第一个 token 的时间, 是否被要求停止)。
    #[allow(clippy::type_complexity)]
    fn finish(mut self) -> Result<(String, String, Option<Duration>, bool), ChatError> {
        if let Some(error) = self.error {
            return Err(ChatError::Tokenizer(error));
        }
        let tokenizer = &self.engine.tokenizer;
        for (detokenizer, thinking) in [(&mut self.think, true), (&mut self.answer, false)] {
            let rest = detokenizer
                .finish(tokenizer)
                .map_err(ChatError::Tokenizer)?;
            if !rest.is_empty() {
                (self.on_delta)(Delta {
                    thinking,
                    text: &rest,
                });
            }
        }
        Ok((
            self.think.text.trim_end().to_string(),
            self.answer.text.trim_end().to_string(),
            self.first_token,
            self.stopped,
        ))
    }
}

/// 增量解码：只在新的字节能组成完整的字符时输出，开头的空白不输出。
/// 每次只解码最近的一小段（prefix..），不随回复变长而变慢。
#[derive(Default)]
struct Detokenizer {
    tokens: Vec<u32>,
    prefix: usize,
    read: usize,
    text: String,
    started: bool,
}

impl Detokenizer {
    fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Result<String, String> {
        self.tokens.push(token);
        self.advance(tokenizer, false)
    }

    /// 输出余下的部分（结尾不完整的字节也照样输出）。
    fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String, String> {
        self.advance(tokenizer, true)
    }

    fn advance(&mut self, tokenizer: &Tokenizer, last: bool) -> Result<String, String> {
        let decode = |ids: &[u32]| {
            tokenizer
                .decode(ids, true)
                .map_err(|error| error.to_string())
        };
        let before = decode(&self.tokens[self.prefix..self.read])?;
        let after = decode(&self.tokens[self.prefix..])?;
        let complete = !after.ends_with('\u{FFFD}') || last;
        let Some(new) = after.strip_prefix(before.as_str()) else {
            return Ok(String::new());
        };
        if new.is_empty() || !complete {
            return Ok(String::new());
        }
        let mut delta = new.to_string();
        self.prefix = self.read;
        self.read = self.tokens.len();
        if !self.started {
            let trimmed = delta.trim_start();
            if trimmed.is_empty() {
                return Ok(String::new());
            }
            self.started = true;
            delta = trimmed.to_string();
        }
        self.text.push_str(&delta);
        Ok(delta)
    }
}

#[cfg(test)]
mod tests;
