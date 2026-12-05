//! 本地对话：加载 nncoss-llm 模型与分词器，按 Qwen3 的聊天模板在 CPU 或 GPU 上流式生成。
//!
//! 命令行 `nncoss-chat` 用它，终端界面与网页界面计划改用同一套接口。[`Engine`] 加载一次模型，
//! 可以开多个 [`Conversation`]；[`Conversation::send`] 每生成一个 token 回调一次（思考与回答
//! 分开），回调返回 false 时停止，已生成的部分留在对话里，可以接着说。
//!
//! 对话的 KV Cache 一直保留：每一轮只 prefill 新的部分（上一轮回复的结尾与这一轮的提问）。
//! 生成出错时按文字重放整个对话，恢复到出错前的状态。
//!
//! 打开工具（[`Conversation::set_tools`]）后，[`Conversation::send_with`] 在一轮之内让模型调用
//! 工具（其他模型、联网搜索、打开网页、计算，见 [`tools`]），结果交回模型接着回答。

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
pub mod speech;
pub mod tools;
pub mod tui;
pub mod workbench;

pub use search::{Grounding, Searcher, Source};
pub use tools::{Agent, Host, Step, ToolCall, ToolUse, Toolbox};
pub use workbench::{ModelInfo, Workbench};

/// 默认模型：已导出的 Q4，否则 f32（CPU）；GPU 默认用 INT8，否则 f32（GPU 也能运行 Q4）。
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
    /// 独立显卡（Vulkan）；支持 INT8、Q4 与 f32 模型，见 docs/gpu.md。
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
    call_start: Option<u32>,
    call_end: Option<u32>,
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
            call_start: id("<tool_call>"),
            call_end: id("</tool_call>"),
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
                    format!("{error}（GPU 支持 INT8、Q4 与 f32 模型，例如 {DEFAULT_INT8_MODEL}）")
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
            tools: None,
            tool_names: Vec::new(),
            turns: Vec::new(),
            pending: String::new(),
            #[cfg(test)]
            script: Default::default(),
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
    /// 从发送到生成结束（含执行工具的时间）。
    pub total: Duration,
    /// 执行工具用的时间。
    pub tool_time: Duration,
    /// 各段 prefill 到第一个 token 的时间之和（调用工具后，结果也要 prefill）。
    pub prefill_time: Duration,
}

impl Stats {
    /// 生成速度（tokens/s）：不计 prefill 与执行工具的时间；不到两个 token 时为 None。
    pub fn decode_rate(&self) -> Option<f64> {
        let seconds = self
            .total
            .saturating_sub(self.prefill_time.max(self.first_token))
            .saturating_sub(self.tool_time)
            .as_secs_f64();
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
    /// 最后的思考（没有思考时为空）；调用工具之前的思考在 `steps` 里。
    pub thinking: String,
    /// 最后的回答。
    pub reply: String,
    pub stats: Stats,
    pub finish: Finish,
    /// 这一轮放进提问的参考资料（联网搜索；没有时为默认值）。
    pub grounding: Grounding,
    /// 回答之前调用工具的各步（没有调用时为空）。
    pub steps: Vec<Step>,
}

impl Turn {
    /// 实际发给模型的提问：参考资料在前，问题在后。
    pub fn prompt(&self) -> String {
        format!("{}{}", self.grounding.context, self.user)
    }

    /// 这一轮调用工具的次数。
    pub fn tool_calls(&self) -> usize {
        self.steps.iter().map(|step| step.uses.len()).sum()
    }
}

/// 流式输出的一段文字。多字节字符没凑齐时 `text` 为空，这时也会回调（便于随时停止）。
#[derive(Clone, Copy, Debug)]
pub struct Delta<'a> {
    /// 属于思考还是回答。
    pub thinking: bool,
    /// 工具调用的原文（`<tool_call>…</tool_call>`；只在打开工具时标出），界面通常不显示。
    pub call: bool,
    pub text: &'a str,
}

/// 只处理文字的回调（不执行工具）。
struct Plain<F>(F);

impl<F: FnMut(Delta<'_>) -> bool> Host for Plain<F> {
    fn delta(&mut self, delta: Delta<'_>) -> bool {
        (self.0)(delta)
    }

    fn call(&mut self, _call: &ToolCall) -> Result<String, String> {
        Err("tools are not available here".into())
    }
}

/// 生成的一段（一轮中调用工具前后各是一段）。
struct Output {
    thinking: String,
    reply: String,
    prompt_tokens: usize,
    generated: usize,
    first_token: Option<Duration>,
    finish: Finish,
}

pub struct Conversation {
    engine: Arc<Engine>,
    session: Backed,
    system: Option<String>,
    /// 系统提示中工具的一节（打开工具时）与各个工具的名字。
    tools: Option<String>,
    tool_names: Vec<String>,
    turns: Vec<Turn>,
    /// 已经算在各轮里、还没写进 KV Cache 的文字（下一轮开头先 prefill）：通常是上一轮回复
    /// 结尾的 <|im_end|>。
    pending: String,
    /// 测试用：依次代替模型生成的回答。
    #[cfg(test)]
    script: std::collections::VecDeque<String>,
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
        self.retry_with(options, &mut Plain(on_delta))
    }

    /// 同 [`Self::retry`]，打开工具时可以调用工具（见 [`Self::send_with`]）。
    pub fn retry_with(
        &mut self,
        options: &GenerationOptions,
        host: &mut dyn Host,
    ) -> Result<&Turn, ChatError> {
        let last = self.turns.pop().ok_or(ChatError::NoTurns)?;
        if let Err(error) = self.rebuild() {
            self.turns.push(last);
            return Err(error);
        }
        let grounding = last.grounding.clone();
        self.send_with(&last.user, grounding, options, host)
    }

    /// 对话的 Markdown 文本（保存用）。
    pub fn transcript(&self) -> String {
        let mut text = format!("# nncoss 对话\n\n模型：{}\n", self.engine.description());
        if let Some(system) = &self.system {
            text.push_str(&format!("\n系统提示：{system}\n"));
        }
        for turn in &self.turns {
            text.push_str(&format!("\n## 你\n\n{}\n\n## 助手\n\n", turn.user));
            for step in &turn.steps {
                let visible = step.visible_text();
                if !visible.is_empty() {
                    text.push_str(&format!("{visible}\n\n"));
                }
                for item in &step.uses {
                    text.push_str(&format!(
                        "调用工具 `{}`：\n\n",
                        item.call.summary().replace('`', "'")
                    ));
                    for line in tools::truncate(&item.response(), 800).lines() {
                        text.push_str(&format!("> {line}\n"));
                    }
                    text.push('\n');
                }
            }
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

    /// 清空对话（保留系统提示与工具）。
    pub fn reset(&mut self) -> Result<(), ChatError> {
        self.session = self.engine.new_session()?;
        self.turns.clear();
        self.pending.clear();
        Ok(())
    }

    /// 打开（给出工具箱）或关闭工具。工具写在系统提示里，所以按文字重放已有的各轮；
    /// 重放失败（例如超出上下文）时保持原样并返回错误。
    pub fn set_tools(&mut self, toolbox: Option<&Toolbox>) -> Result<(), ChatError> {
        let toolbox = toolbox.filter(|toolbox| !toolbox.is_empty());
        self.tool_names = toolbox.map(Toolbox::names).unwrap_or_default();
        let tools = toolbox.map(Toolbox::prompt);
        if tools == self.tools {
            return Ok(());
        }
        let previous = std::mem::replace(&mut self.tools, tools);
        if let Err(error) = self.rebuild() {
            self.tools = previous;
            self.rebuild()?;
            return Err(error);
        }
        Ok(())
    }

    pub fn tools_enabled(&self) -> bool {
        self.tools.is_some()
    }

    /// 系统消息的内容：系统提示与工具一节。
    fn system_block(&self) -> Option<String> {
        match (&self.system, &self.tools) {
            (None, None) => None,
            (Some(system), None) => Some(system.clone()),
            (None, Some(tools)) => Some(tools.clone()),
            (Some(system), Some(tools)) => Some(format!("{system}\n\n{tools}")),
        }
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
        self.send_with(user, grounding, options, &mut Plain(on_delta))
    }

    /// 发送并生成回复；打开工具时，模型每输出一次工具调用就由 `host` 执行，结果交回模型
    /// 接着生成，直到模型不再调用工具（最多 [`tools::MAX_STEPS`] 次）。文字经 `host.delta`
    /// 流式输出，返回 false 时停止。
    pub fn send_with(
        &mut self,
        user: &str,
        grounding: Grounding,
        options: &GenerationOptions,
        host: &mut dyn Host,
    ) -> Result<&Turn, ChatError> {
        let mut text = String::new();
        if self.session.position() == 0 {
            if let Some(system) = self.system_block() {
                text.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            }
        }
        text.push_str(&self.pending);
        text.push_str(&format!(
            "<|im_start|>user\n{}{user}<|im_end|>\n<|im_start|>assistant\n",
            grounding.context
        ));
        if !options.thinking {
            text.push_str(NO_THINKING);
        }
        let started = Instant::now();
        let mut steps: Vec<Step> = Vec::new();
        let mut stats = Stats::default();
        let mut first_token = None;
        // 下一轮开头补上的文字：回复结尾的 <|im_end|>；调用工具后被打断时，还有没写进 KV Cache
        // 的工具结果与空的回答（与按文字重放的一样）。
        let mut pending = "<|im_end|>\n".to_string();
        let interrupted = |text: &str| {
            let mut pending = text.to_string();
            if options.thinking {
                pending.push_str(NO_THINKING);
            }
            pending.push_str("<|im_end|>\n");
            pending
        };
        let (thinking, reply, finish) = loop {
            let budget = match options.max_new_tokens {
                0 => 0,
                cap if stats.generated_tokens >= cap => {
                    pending = interrupted(&text);
                    break (String::new(), String::new(), Finish::Length);
                }
                cap => cap - stats.generated_tokens,
            };
            let seed = options
                .seed
                .wrapping_add(self.turns.len() as u64)
                .wrapping_add((steps.len() as u64) << 32);
            let step_started = started.elapsed();
            let output = match self.generate(&text, options, budget, seed, host, started) {
                Ok(output) => output,
                // 调用工具后上下文用满：这一轮到此为止。
                Err(ChatError::ContextFull { .. }) if !steps.is_empty() => {
                    pending = interrupted(&text);
                    break (String::new(), String::new(), Finish::Length);
                }
                Err(error) => return Err(error),
            };
            stats.prompt_tokens += output.prompt_tokens;
            stats.generated_tokens += output.generated;
            if let Some(first) = output.first_token {
                stats.prefill_time += first.saturating_sub(step_started);
            }
            first_token = first_token.or(output.first_token);
            let calls = if self.tools.is_some()
                && output.finish == Finish::Done
                && steps.len() <= tools::MAX_STEPS
            {
                let mut calls = tools::parse_calls(&output.reply);
                if calls.is_empty() {
                    // 漏写了 <tool_call>：整个回答只是对某个工具的调用时也执行。
                    calls.extend(
                        tools::bare_call(&output.reply)
                            .filter(|call| self.tool_names.contains(&call.name)),
                    );
                }
                calls
            } else {
                Vec::new()
            };
            if calls.is_empty() {
                break (output.thinking, output.reply, output.finish);
            }
            let tools_started = Instant::now();
            let mut uses: Vec<ToolUse> = Vec::new();
            for call in calls {
                let repeated = steps
                    .iter()
                    .flat_map(|step| &step.uses)
                    .chain(&uses)
                    .any(|done| {
                        done.call.name == call.name && done.call.arguments == call.arguments
                    });
                let result = if steps.len() == tools::MAX_STEPS || repeated {
                    let result = Err(if steps.len() == tools::MAX_STEPS {
                        tools::LIMIT.to_string()
                    } else {
                        tools::REPEATED.to_string()
                    });
                    host.skipped(&call, &result);
                    result
                } else {
                    host.call(&call)
                };
                uses.push(ToolUse { call, result });
                if host.stopped() {
                    break;
                }
            }
            stats.tool_time += tools_started.elapsed();
            text = format!(
                "<|im_end|>\n{}<|im_start|>assistant\n",
                tools::responses_text(&uses)
            );
            if !options.thinking {
                text.push_str(NO_THINKING);
            }
            steps.push(Step {
                thinking: output.thinking,
                text: output.reply,
                uses,
            });
            if host.stopped() {
                pending = interrupted(&text);
                break (String::new(), String::new(), Finish::Stopped);
            }
        };
        let total = started.elapsed();
        self.pending = pending;
        self.turns.push(Turn {
            user: user.to_string(),
            thinking,
            reply,
            stats: Stats {
                first_token: first_token.unwrap_or(total),
                total,
                ..stats
            },
            finish,
            grounding,
            steps,
        });
        Ok(self.turns.last().expect("刚加入"))
    }

    /// prefill `text` 并生成一段，最多 `budget` 个 token（0 为不限）。
    fn generate(
        &mut self,
        text: &str,
        options: &GenerationOptions,
        budget: usize,
        seed: u64,
        host: &mut dyn Host,
        started: Instant,
    ) -> Result<Output, ChatError> {
        let engine = Arc::clone(&self.engine);
        let prompt = engine.encode(text)?;
        let (used, capacity) = self.context();
        // 给回复结尾的 <|im_end|> 与换行留两个位置。
        let room = capacity.saturating_sub(used + prompt.len() + 2);
        if room == 0 {
            return Err(ChatError::ContextFull { used, capacity });
        }
        let limit = match budget {
            0 => room,
            cap => cap.min(room),
        };
        #[cfg(test)]
        if let Some(reply) = self.script.pop_front() {
            return self.scripted(&prompt, &reply, host, started);
        }
        let mut stream = Stream::new(
            &engine,
            |delta: Delta<'_>| host.delta(delta),
            self.tools.is_some(),
        );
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
        let finished = generated
            .map_err(ChatError::Generation)
            .and_then(|generated| {
                stream
                    .finish()
                    .map(|(thinking, reply, first_token, stopped)| {
                        (generated, thinking, reply, first_token, stopped)
                    })
            });
        let (generated, thinking, reply, first_token, stopped) = match finished {
            Ok(finished) => finished,
            Err(error) => {
                // 会话里可能留下了这一轮的一部分：按文字重放到这一轮之前。
                self.rebuild()?;
                return Err(error);
            }
        };
        let finish = if stopped {
            Finish::Stopped
        } else if generated.len() == limit {
            Finish::Length
        } else {
            Finish::Done
        };
        Ok(Output {
            thinking,
            reply,
            prompt_tokens: prompt.len(),
            generated: generated.len(),
            first_token,
            finish,
        })
    }

    /// 测试用：把给定的回答当作模型生成的（写进 KV Cache，经 `host` 输出）。
    #[cfg(test)]
    fn scripted(
        &mut self,
        prompt: &[u32],
        reply: &str,
        host: &mut dyn Host,
        started: Instant,
    ) -> Result<Output, ChatError> {
        let tokens = self.engine.encode(reply)?;
        let mut all = prompt.to_vec();
        all.extend_from_slice(&tokens);
        match &mut self.session {
            Backed::Cpu(session) => session.prefill(&all).map_err(|error| error.to_string()),
            Backed::Gpu(session, _) => session.prefill(&all).map_err(|error| error.to_string()),
        }
        .map_err(ChatError::Generation)?;
        let stopped = !host.delta(Delta {
            thinking: false,
            call: reply.contains("<tool_call>"),
            text: reply,
        });
        Ok(Output {
            thinking: String::new(),
            reply: reply.to_string(),
            prompt_tokens: prompt.len(),
            generated: tokens.len(),
            first_token: Some(started.elapsed()),
            finish: if stopped {
                Finish::Stopped
            } else {
                Finish::Done
            },
        })
    }

    /// 新建会话，按文字重放系统提示与已有的各轮。
    fn rebuild(&mut self) -> Result<(), ChatError> {
        self.session = self.engine.new_session()?;
        self.pending.clear();
        let text = history_text(self.system_block().as_deref(), &self.turns);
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

/// 对话的完整文字（每一轮都以 <|im_end|> 结束）：调用工具的各步是 assistant 消息加上
/// 交回结果的 user 消息，与 Qwen3 的聊天模板相同。
fn history_text(system: Option<&str>, turns: &[Turn]) -> String {
    let mut text = String::new();
    if let Some(system) = system {
        text.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    }
    for turn in turns {
        text.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", turn.prompt()));
        for step in &turn.steps {
            text.push_str(&assistant_text(&step.thinking, &step.text));
            text.push_str(&tools::responses_text(&step.uses));
        }
        text.push_str(&assistant_text(&turn.thinking, &turn.reply));
    }
    text
}

/// 一条 assistant 消息（没有思考时是空的思考块，同不思考时的开头）。
fn assistant_text(thinking: &str, text: &str) -> String {
    let think = if thinking.is_empty() {
        NO_THINKING.to_string()
    } else {
        format!("<think>\n{thinking}\n</think>\n\n")
    };
    format!("<|im_start|>assistant\n{think}{text}<|im_end|>\n")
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
    /// 标出工具调用的原文（打开工具时）。
    tools: bool,
    in_call: bool,
    thinking: bool,
    think: Detokenizer,
    answer: Detokenizer,
    on_delta: F,
    first_token: Option<Duration>,
    stopped: bool,
    error: Option<String>,
}

impl<'e, F: FnMut(Delta<'_>) -> bool> Stream<'e, F> {
    fn new(engine: &'e Engine, on_delta: F, tools: bool) -> Self {
        Self {
            engine,
            tools,
            in_call: false,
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
        if self.tools && !thinking && Some(token) == special.call_start {
            self.in_call = true;
        }
        let call = self.in_call;
        if Some(token) == special.call_end {
            self.in_call = false;
        }
        if !(self.on_delta)(Delta {
            thinking,
            call,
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
                    call: !thinking && self.in_call,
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
