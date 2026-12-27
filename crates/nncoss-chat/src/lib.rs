//! 本地对话：加载对话模型的 nncoss 模型包（`.nncoss`，解码器与分词器在同一个文件里），按
//! 分词器自动识别的聊天模板（ChatML／Llama 3／Mistral／Raw）经 `nncoss-nn` 在 CPU 或 GPU 上流式生成。
//!
//! 命令行 `nncoss-chat`、终端界面 `nncoss-tui` 与网页界面 `nncoss-web` 共用这一套接口。
//! [`Engine`] 加载一次模型，可以开多个 [`Conversation`]；[`Conversation::send`] 每生成一个 token
//! 回调一次（思考与回答分开），回调返回 false 时停止，已生成的部分留在对话里，可以接着说。
//!
//! 对话的 KV Cache 一直保留：每一轮只 prefill 新的部分（上一轮回复的结尾与这一轮的提问）。
//! 生成出错时按文字重放整个对话，恢复到出错前的状态；支持 [`ConversationSnapshot`] 保存与恢复。
//!
//! 打开工具（[`Conversation::set_tools`]）后，[`Conversation::send_with`] 在一轮之内让模型调用
//! 工具（其他模型、联网搜索、打开网页、计算、查询时间与本地知识库检索，见 [`tools`]），结果交回模型接着回答。

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nncoss_llm::{
    Config, Decoder, DecoderSession, InputSparsity, KvPrecision, Model, SamplingConfig,
};
use nncoss_nn::{
    ChatFormat, Device as NnDevice, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference,
};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[cfg(feature = "browser")]
pub mod browser;
#[cfg(feature = "cli")]
pub mod cli;
#[cfg(any(feature = "cli", feature = "tui"))]
pub mod commands;
pub mod options;
pub mod search;
#[cfg(feature = "speech")]
pub mod speech;
pub mod tools;
#[cfg(feature = "tui")]
pub mod tui;
pub mod workbench;

pub use search::{Grounding, Searcher, Source};
pub use tools::{Agent, Host, Step, ToolCall, ToolUse, Toolbox};
pub use workbench::{ModelInfo, Workbench};

/// 默认模型：Q4，否则 f32（CPU）；GPU 默认用 INT8，否则 f32（GPU 也能运行 Q4）。前两个是
/// Hugging Face 上 w732857315/nncoss-Qwen3-0.6B 下载到 model/Qwen3-0.6B/ 的位置，f32 是
/// `nncoss pack model/Qwen3-0.6B --precision f32` 的默认输出（见 docs/models.md）。
pub const DEFAULT_Q4_MODEL: &str = "model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss";
pub const DEFAULT_INT8_MODEL: &str = "model/Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss";
pub const DEFAULT_F32_MODEL: &str = "model/Qwen3-0.6B-f32.nncoss";
/// 不思考时 assistant 回合的开头（Qwen3 模板 enable_thinking=False 的写法）。
pub const NO_THINKING: &str = "<think>\n\n</think>\n\n";
/// GPU 对话默认保留的最大位置数，显式指定时仍受模型和 GPU 会话上限约束。
pub const DEFAULT_GPU_CONTEXT: usize = 4096;

/// 在哪里运行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// 独立显卡（Vulkan）；支持 INT8、Q4 与 f32 模型，见 docs/gpu.md。
    Gpu,
    /// CPU + GPU 协同加速（多核 CPU 与独立显卡双总线并行）。
    Hybrid,
}

/// 未指定模型时使用的文件（优先默认 Qwen3-0.6B，不存在时回退到本地已发现的第一个对话模型）。
pub fn default_model(device: Device) -> PathBuf {
    let candidates: &[&str] = match device {
        Device::Cpu | Device::Hybrid => &[DEFAULT_Q4_MODEL, DEFAULT_F32_MODEL],
        Device::Gpu => &[DEFAULT_INT8_MODEL, DEFAULT_F32_MODEL],
    };
    if let Some(found) = candidates
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
    {
        return found;
    }
    let discovered = workbench::scan(Path::new(workbench::MODEL_ROOT));
    if let Some(nncoss) = discovered.iter().find(|m| {
        m.path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("nncoss"))
    }) {
        return nncoss.path.clone();
    }
    if let Some(any) = discovered.first() {
        return any.path.clone();
    }
    PathBuf::from(candidates[candidates.len() - 1])
}

#[derive(Clone, Debug)]
pub struct EngineOptions {
    /// 对话模型的模型包（`.nncoss`），或 Hugging Face 的 Qwen3 目录（加载时转成 INT8）。
    pub model: PathBuf,
    pub device: Device,
    /// GPU 上每个对话的最大位置数（CPU 用模型的上限）。
    pub gpu_context: usize,
    /// GPU 允许近似浮点舍入（硬件不支持逐位精确时打开）。
    pub approximate: bool,
    /// GPU 设备偏好：默认优先独立显卡。
    pub gpu_preference: GpuPreference,
    /// CPU 上的 KV Cache 精度（None 使用默认 f32）。
    pub kv_precision: Option<KvPrecision>,
    /// CPU decode 阶段的输入稀疏化配置（None 关闭）。
    pub sparsity: Option<InputSparsity>,
}

impl EngineOptions {
    /// 转换成供 `nncoss-nn`（LLM／TTS／ASR 共用）打开设备的选项。
    pub fn device_options(&self) -> DeviceOptions {
        DeviceOptions {
            kind: match self.device {
                Device::Cpu => DeviceKind::Cpu,
                Device::Gpu => DeviceKind::Gpu,
                Device::Hybrid => DeviceKind::Hybrid,
            },
            precision: if self.approximate {
                GpuPrecision::Approximate
            } else {
                GpuPrecision::Exact
            },
            preference: self.gpu_preference,
        }
    }
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            model: default_model(Device::Cpu),
            device: Device::Cpu,
            gpu_context: DEFAULT_GPU_CONTEXT,
            approximate: false,
            gpu_preference: GpuPreference::Discrete,
            kv_precision: None,
            sparsity: None,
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

/// 加载好的模型与分词器（CPU 与 GPU 共用 `nncoss_llm::Decoder` 与统一设备上下文）。
pub struct Engine {
    decoder: Decoder,
    nn_device: NnDevice,
    device: Device,
    config: Config,
    tokenizer: Tokenizer,
    template: ChatFormat,
    has_thinking_tag: bool,
    special: Special,
    model_path: PathBuf,
    device_name: String,
    gpu_context: usize,
    kv_precision: Option<KvPrecision>,
    sparsity: Option<InputSparsity>,
}

impl Engine {
    /// 加载模型包或 Hugging Face 目录（支持 Qwen2/3/4-MoE、Llama、Mistral 等统一 `llm` 模型）。
    pub fn load(options: &EngineOptions) -> Result<Self, String> {
        let source = nncoss_nn::Source::open(&options.model)?;
        let (decoder, tokenizer, config_eos) = nncoss_llm::load_any(&source, None)?;
        drop(source);
        Self::from_decoder(decoder, tokenizer, config_eos, options)
    }

    /// 用已经加载的稠密模型与分词器（`options` 中只用 device、gpu_context 等选项与 model 的文件名）。
    pub fn from_parts(
        model: Model,
        tokenizer: Tokenizer,
        options: &EngineOptions,
    ) -> Result<Self, String> {
        Self::from_decoder(Decoder::from(model), tokenizer, Vec::new(), options)
    }

    /// 用统一 [`Decoder`]、分词器与可选配置 EOS 构造对话引擎。
    pub fn from_decoder(
        decoder: Decoder,
        tokenizer: Tokenizer,
        config_eos: Vec<u32>,
        options: &EngineOptions,
    ) -> Result<Self, String> {
        let config = decoder.config().clone();
        let template = ChatFormat::detect(&tokenizer);
        let id = |token: &str| tokenizer.token_to_id(token);
        let mut eos = template.eos_ids(&tokenizer);
        for extra in config_eos {
            if !eos.contains(&extra) {
                eos.push(extra);
            }
        }
        let think_start = id("<think>");
        let think_end = id("</think>");
        let has_thinking_tag = template == ChatFormat::Harmony
            || (template == ChatFormat::ChatMl && think_end.is_some());
        let special = Special {
            eos,
            think_start,
            think_end,
            call_start: id("<tool_call>"),
            call_end: id("</tool_call>"),
        };
        let nn_device = NnDevice::open_with(&options.device_options())?;
        let (decoder, device_name) = match options.device {
            Device::Cpu => (decoder, "CPU".to_string()),
            Device::Gpu => {
                // 稠密模型上传显存后释放主机副本；模块化模型通过通用层上下文按需懒上传。
                let decoder = decoder.into_gpu_preferred(&nn_device).map_err(|error| {
                    format!(
                        "{error}（GPU 支持 INT8、Q4、BF16 与 f32 模型，例如 {DEFAULT_INT8_MODEL}）"
                    )
                })?;
                (decoder, nn_device.name())
            }
            Device::Hybrid => {
                decoder.prepare(&nn_device);
                (decoder, nn_device.name())
            }
        };
        Ok(Self {
            decoder,
            nn_device,
            device: options.device,
            config,
            tokenizer,
            template,
            has_thinking_tag,
            special,
            model_path: options.model.clone(),
            device_name,
            gpu_context: options.gpu_context,
            kv_precision: options.kv_precision,
            sparsity: options.sparsity,
        })
    }

    pub fn template(&self) -> ChatFormat {
        self.template
    }

    fn no_thinking_prefix(&self, thinking: bool) -> &'static str {
        if !thinking && self.has_thinking_tag {
            NO_THINKING
        } else {
            ""
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// 例如“qwen3-0.6b-q4.nncoss · CPU”。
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
        self.device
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

    fn new_session(&self) -> Result<DecoderSession, ChatError> {
        let limit = match self.device {
            Device::Cpu | Device::Hybrid => 0,
            Device::Gpu => self.gpu_context.min(self.config.max_context),
        };
        let mut session = self
            .decoder
            .session_strict(&self.nn_device, limit)
            .map_err(ChatError::Generation)?;
        if let Some(cpu) = session.as_cpu_mut() {
            if let Some(precision) = self.kv_precision {
                cpu.set_kv_precision(precision);
            }
            if let Some(sparsity) = self.sparsity {
                cpu.set_input_sparsity(sparsity)
                    .map_err(|error| ChatError::Generation(error.to_string()))?;
            }
        }
        Ok(session)
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| ChatError::Tokenizer(error.to_string()))
    }
}

/// 一轮问答的统计。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Finish {
    /// 模型输出了结束标记。
    Done,
    /// 达到 max_new_tokens 或上下文的上限。
    Length,
    /// 回调要求停止。
    Stopped,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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

    /// 供命令行、终端界面与网页共用的单行统计摘要。
    pub fn summary(&self, include_prefill: bool) -> String {
        let stats = &self.stats;
        let mut parts = vec![format!("{} 个 token", stats.generated_tokens)];
        let calls = self.tool_calls();
        if calls > 0 {
            parts.push(format!(
                "调用工具 {calls} 次（{:.1} s）",
                stats.tool_time.as_secs_f64()
            ));
        }
        if let Some(rate) = stats.decode_rate() {
            parts.push(format!("{rate:.1} tokens/s"));
        }
        if include_prefill {
            parts.push(format!(
                "首个 token {:.2} s（prefill {} 个）",
                stats.first_token.as_secs_f64(),
                stats.prompt_tokens
            ));
        } else {
            parts.push(format!(
                "首个 token {:.2} s",
                stats.first_token.as_secs_f64()
            ));
        }
        match self.finish {
            Finish::Done => {}
            Finish::Length => parts.push("达到长度上限".into()),
            Finish::Stopped => parts.push("已停止".into()),
        }
        parts.join(" · ")
    }
}

/// 可持久化的对话快照（`/save *.json` 与 `/load`／`--resume` 使用）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConversationSnapshot {
    pub version: u32,
    pub model: String,
    pub system: Option<String>,
    pub turns: Vec<Turn>,
}

impl ConversationSnapshot {
    pub const VERSION: u32 = 1;

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("无法读取对话快照 {}：{error}", path.display()))?;
        let snapshot: Self = serde_json::from_str(&text)
            .map_err(|error| format!("对话快照 {} 格式无效：{error}", path.display()))?;
        if snapshot.version != Self::VERSION {
            return Err(format!(
                "不支持的对话快照版本 {}（支持 {}）",
                snapshot.version,
                Self::VERSION
            ));
        }
        Ok(snapshot)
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
    session: DecoderSession,
    system: Option<String>,
    /// 系统提示中工具的一节（打开工具时）与各个工具的名字。
    tools: Option<String>,
    tool_names: Vec<String>,
    turns: Vec<Turn>,
    /// 已经算在各轮里、还没写进 KV Cache 的文字（下一轮开头先 prefill）：通常是上一轮回复
    /// 结尾的模板结束标记与换行（如 ChatML 的 `<|im_end|>`）。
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
        let user = last.user.clone();
        let grounding = last.grounding.clone();
        if let Err(error) = self.send_with(&user, grounding, options, host) {
            self.turns.push(last);
            let _ = self.rebuild();
            return Err(error);
        }
        Ok(self.turns.last().expect("send_with 成功后已追加新回合"))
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

    /// 导出可恢复的结构化快照。
    pub fn snapshot(&self) -> ConversationSnapshot {
        ConversationSnapshot {
            version: ConversationSnapshot::VERSION,
            model: self.engine.model_path().display().to_string(),
            system: self.system.clone(),
            turns: self.turns.clone(),
        }
    }

    /// 按快照恢复系统提示与全部轮次；失败时保持原对话不变。
    pub fn restore_snapshot(&mut self, snapshot: ConversationSnapshot) -> Result<(), ChatError> {
        let prev_system = std::mem::replace(&mut self.system, snapshot.system);
        let prev_turns = std::mem::replace(&mut self.turns, snapshot.turns);
        if let Err(error) = self.rebuild() {
            self.system = prev_system;
            self.turns = prev_turns;
            let _ = self.rebuild();
            return Err(error);
        }
        Ok(())
    }

    pub fn system(&self) -> Option<&str> {
        self.system.as_deref()
    }

    /// 已用与可用的位置数。
    pub fn context(&self) -> (usize, usize) {
        (self.session.position(), self.session.capacity())
    }

    /// 清空对话（保留系统提示与工具）。
    pub fn reset(&mut self) -> Result<(), ChatError> {
        self.session = self.engine.new_session()?;
        self.turns.clear();
        self.pending.clear();
        Ok(())
    }

    /// 打开（给出工具箱）或关闭工具。工具写在系统提示里，所以按文字重放已有的各轮；
    /// 重放失败（例如超出上下文）时保持原样（含工具名列表）并返回错误。
    pub fn set_tools(&mut self, toolbox: Option<&Toolbox>) -> Result<(), ChatError> {
        let toolbox = toolbox.filter(|toolbox| !toolbox.is_empty());
        let names = toolbox.map(Toolbox::names).unwrap_or_default();
        let tools = toolbox.map(Toolbox::prompt);
        if tools == self.tools && names == self.tool_names {
            return Ok(());
        }
        let previous_tools = std::mem::replace(&mut self.tools, tools);
        let previous_names = std::mem::replace(&mut self.tool_names, names);
        if let Err(error) = self.rebuild() {
            self.tools = previous_tools;
            self.tool_names = previous_names;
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
        let template = self.engine.template;
        let has_thinking_tag = self.engine.has_thinking_tag;
        let turn_end = template.turn_end();
        let assistant_header = template.assistant_header();
        let no_think = self.engine.no_thinking_prefix(options.thinking);
        let mut text = String::new();
        if self.session.position() == 0 {
            text.push_str(template.conversation_prefix());
            if let Some(system) = self.system_block() {
                text.push_str(&template.non_assistant_turn("system", &system));
            }
        }
        text.push_str(&self.pending);
        let user_content = format!("{}{user}", grounding.context);
        text.push_str(&template.non_assistant_turn("user", &user_content));
        text.push_str(assistant_header);
        text.push_str(no_think);
        let started = Instant::now();
        let mut steps: Vec<Step> = Vec::new();
        let mut stats = Stats::default();
        let mut first_token = None;
        // 下一轮开头补上的文字：回复结尾的终止符；调用工具后被打断时，还有没写进 KV Cache
        // 的工具结果与空的回答（与按文字重放的一样）。
        let mut pending = turn_end.to_string();
        let interrupted = |text: &str| {
            let mut pending = text.to_string();
            if options.thinking && has_thinking_tag {
                pending.push_str(NO_THINKING);
            }
            pending.push_str(turn_end);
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
                "{turn_end}{}{assistant_header}{no_think}",
                tools::responses_text_for(template, &uses)
            );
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
        // 给回复结尾的模板结束标记与换行留两个位置。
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
        let generated = self.session.generate_with(
            options.sampling,
            seed,
            &prompt,
            limit,
            &engine.special.eos,
            |token| stream.push(token, started),
        );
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
        self.session.prefill(&all).map_err(ChatError::Generation)?;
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
        let text = history_text_for(
            self.engine.template,
            self.engine.has_thinking_tag,
            self.system_block().as_deref(),
            &self.turns,
        );
        if text.is_empty() {
            return Ok(());
        }
        let tokens = self.engine.encode(&text)?;
        self.session.prefill(&tokens).map_err(ChatError::Generation)
    }
}

#[cfg(test)]
fn history_text(system: Option<&str>, turns: &[Turn]) -> String {
    history_text_for(ChatFormat::ChatMl, true, system, turns)
}

/// 按识别的对话模板拼出完整历史文本（每轮以模板终止符结束）。
fn history_text_for(
    template: ChatFormat,
    has_thinking_tag: bool,
    system: Option<&str>,
    turns: &[Turn],
) -> String {
    let mut text = String::new();
    if system.is_some() || !turns.is_empty() {
        text.push_str(template.conversation_prefix());
    }
    if let Some(system) = system {
        text.push_str(&template.non_assistant_turn("system", system));
    }
    for turn in turns {
        text.push_str(&template.non_assistant_turn("user", &turn.prompt()));
        for step in &turn.steps {
            text.push_str(&assistant_text(
                template,
                has_thinking_tag,
                &step.thinking,
                &step.text,
            ));
            text.push_str(&tools::responses_text_for(template, &step.uses));
        }
        text.push_str(&assistant_text(
            template,
            has_thinking_tag,
            &turn.thinking,
            &turn.reply,
        ));
    }
    text
}

/// 一条 assistant 消息（支持思考块的模型无思考时附空思考块）。
fn assistant_text(
    template: ChatFormat,
    has_thinking_tag: bool,
    thinking: &str,
    text: &str,
) -> String {
    let think = if thinking.is_empty() {
        if has_thinking_tag {
            NO_THINKING.to_string()
        } else {
            String::new()
        }
    } else {
        format!("<think>\n{thinking}\n</think>\n\n")
    };
    format!(
        "{}{think}{text}{}",
        template.assistant_header(),
        template.turn_end()
    )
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
