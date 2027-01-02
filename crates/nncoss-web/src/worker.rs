//! 推理线程：持有工作台（模型列表与已加载的模型）与各个浏览器会话的对话，依次处理请求线程交来的任务。
//!
//! 模型与 GPU 会话不能在线程之间共享（GPU 的映射内存是裸指针），所以加载与生成都在这个线程里；
//! 一次只生成一个回复，其他会话的请求排队。对话数超过上限时释放最久没用的一个（GPU 上每个对话
//! 都占一份 KV Cache 显存），这个会话再发消息时按页面保存的历史重放。每个会话可以用不同的模型。
//! 打开工具的会话，模型可以调用其他模型（由同一个工作台加载）、联网搜索、打开网页与计算。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use nncoss_chat::search::{Grounding, Searcher};
use nncoss_chat::tools::{self, Agent, Step, ToolCall, ToolUse, Toolbox};
use nncoss_chat::workbench::{MODEL_ROOT, Workbench};
use nncoss_chat::{Conversation, Device, EngineOptions, Finish, GenerationOptions, Stats, Turn};
use nncoss_knowledge::KnowledgeBase;
use serde_json::json;
mod reader;

/// An opaque menu value. Never resolve it as a file or pass it to Workbench.
pub(crate) const READER_ID: &str = ":local-reader:";

pub enum Backend {
    /// Native pure encoder. Knowledge is external to the per-conversation weights.
    Reader(nncoss_encoder::reading::host::Sources),
    /// Discover available models without loading one while the reader is active.
    Standby(EngineOptions),
    /// 不加载模型，回复“MOCK_REPLY:”加上提问（验收与测试用）。
    Mock,
    /// 显式指定的对话模型（加载失败时直接报错）。
    Engine(EngineOptions),
    /// 自动模式：存在本地对话模型时自动加载；`model/` 为空时仍以待机态启动统一工作台（供 `/vision`、`/audio`、`/models` 使用）。
    Auto(EngineOptions),
}

/// 页面上的模型选项。
#[derive(Clone, Debug)]
pub struct ModelChoice {
    pub name: String,
    pub path: String,
    pub summary: String,
    pub gpu_supported: bool,
}

pub struct Info {
    pub reader_titles: Option<Vec<String>>,
    /// 默认模型的说明与文件（待机模式无对话模型时 path 为空）。
    pub description: String,
    pub path: String,
    pub device: Device,
    pub is_mock: bool,
    pub models: Vec<ModelChoice>,
}

/// 换模型／换设备成功后回报给页面的信息。
pub struct SwitchedModel {
    pub path: String,
    pub description: String,
    pub device: Device,
    pub context: Option<(usize, usize)>,
}

pub enum Job {
    Send {
        client: String,
        /// 这个会话选的模型（None 为默认模型）。
        model: Option<String>,
        /// 这个会话选的运行设备（None 为默认设备）。
        device: Option<Device>,
        /// 会话级系统提示词覆盖（None 为默认提示词）。
        system: Option<String>,
        prompt: String,
        options: GenerationOptions,
        /// 先联网搜索。
        search: bool,
        /// 模型可以调用工具。
        tools: bool,
        /// 推理线程里没有这个会话的对话时，按它重放。
        history: Vec<Turn>,
        stop: Arc<AtomicBool>,
        replies: Sender<Piece>,
    },
    /// 重新生成最后一轮（调用方传入去掉最后一轮前的完整历史及最后一轮的提问）。
    Retry {
        client: String,
        model: Option<String>,
        device: Option<Device>,
        system: Option<String>,
        options: GenerationOptions,
        tools: bool,
        history: Vec<Turn>,
        stop: Arc<AtomicBool>,
        replies: Sender<Piece>,
    },
    /// 换模型或切换运行设备：回复切换后的模型信息、实际设备或错误。
    Switch {
        client: String,
        model: String,
        device: Option<Device>,
        system: Option<String>,
        history: Vec<Turn>,
        replies: Sender<Result<SwitchedModel, String>>,
    },
    Reset {
        client: String,
    },
}

pub enum Piece {
    /// 联网搜索的结果：找到的资料条数，或失败的原因（这一轮不带资料回答）。
    Searched(Result<usize, String>),
    Delta {
        thinking: bool,
        text: String,
    },
    /// 开始调用工具（一行说明）。
    Call(String),
    /// 工具运行中的输出。
    Output(String),
    /// 调用的结果。
    Result(Result<String, String>),
    Done {
        turn: Box<Turn>,
        used: usize,
        capacity: usize,
    },
    Failed(String),
}

/// 启动推理线程，等默认模型加载完成（可选挂接本地知识库以启用 `search_knowledge`）。
pub fn spawn(
    backend: Backend,
    system: Option<String>,
    knowledge: Option<PathBuf>,
) -> Result<(Sender<Job>, Info), String> {
    let (jobs, inbox) = channel::<Job>();
    let (ready, loaded) = channel::<Result<Info, String>>();
    thread::Builder::new()
        .name("nncoss-web-inference".into())
        .spawn(move || match backend {
            Backend::Reader(sources) => reader::serve(sources, inbox, ready),
            Backend::Mock => {
                let _ = ready.send(Ok(Info {
                    reader_titles: None,
                    description: "模拟回复（--mock）".into(),
                    path: String::new(),
                    device: Device::Cpu,
                    is_mock: true,
                    models: Vec::new(),
                }));
                mock(&inbox);
            }
            Backend::Engine(options) => serve(
                options,
                Startup::Explicit,
                system,
                knowledge,
                &inbox,
                &ready,
            ),
            Backend::Auto(options) => {
                serve(options, Startup::Auto, system, knowledge, &inbox, &ready)
            }
            Backend::Standby(options) => serve(
                options,
                Startup::Deferred,
                system,
                knowledge,
                &inbox,
                &ready,
            ),
        })
        .map_err(|error| format!("无法创建推理线程：{error}"))?;
    let info = loaded
        .recv()
        .map_err(|_| "推理线程意外退出".to_string())??;
    Ok((jobs, info))
}

fn mock(inbox: &Receiver<Job>) {
    for job in inbox {
        match job {
            Job::Send {
                prompt,
                replies,
                stop,
                tools,
                ..
            } => {
                // 打开工具时模拟一次计算。
                let mut steps = Vec::new();
                if tools {
                    let call = ToolCall::new("calculate", json!({"expression": "6*7"}));
                    let result = Ok("6*7 = 42".to_string());
                    let _ = replies.send(Piece::Call(call.summary()));
                    let _ = replies.send(Piece::Result(result.clone()));
                    steps.push(Step {
                        thinking: String::new(),
                        text: format!("<tool_call>\n{}\n</tool_call>", call.raw),
                        uses: vec![ToolUse { call, result }],
                    });
                }
                let reply = format!("MOCK_REPLY:{prompt}");
                let _ = replies.send(Piece::Delta {
                    thinking: false,
                    text: reply.clone(),
                });
                let finish = if stop.load(Ordering::SeqCst) {
                    Finish::Stopped
                } else {
                    Finish::Done
                };
                let turn = Turn {
                    user: prompt,
                    thinking: String::new(),
                    reply,
                    stats: Stats {
                        prompt_tokens: 1,
                        generated_tokens: 1,
                        first_token: Duration::ZERO,
                        total: Duration::ZERO,
                        tool_time: Duration::ZERO,
                        prefill_time: Duration::ZERO,
                    },
                    finish,
                    grounding: Grounding::default(),
                    steps,
                };
                let _ = replies.send(Piece::Done {
                    turn: Box::new(turn),
                    used: 0,
                    capacity: 0,
                });
            }
            Job::Retry {
                history,
                replies,
                stop,
                tools,
                ..
            } => {
                let Some(last) = history.last() else {
                    let _ = replies.send(Piece::Failed("还没有可以重新生成的回复".into()));
                    continue;
                };
                let prompt = last.user.clone();
                let mut steps = Vec::new();
                if tools {
                    let call = ToolCall::new("calculate", json!({"expression": "6*7"}));
                    let result = Ok("6*7 = 42".to_string());
                    let _ = replies.send(Piece::Call(call.summary()));
                    let _ = replies.send(Piece::Result(result.clone()));
                    steps.push(Step {
                        thinking: String::new(),
                        text: format!("<tool_call>\n{}\n</tool_call>", call.raw),
                        uses: vec![ToolUse { call, result }],
                    });
                }
                let reply = format!("MOCK_REPLY:{prompt}");
                let _ = replies.send(Piece::Delta {
                    thinking: false,
                    text: reply.clone(),
                });
                let finish = if stop.load(Ordering::SeqCst) {
                    Finish::Stopped
                } else {
                    Finish::Done
                };
                let turn = Turn {
                    user: prompt,
                    thinking: String::new(),
                    reply,
                    stats: Stats::default(),
                    finish,
                    grounding: last.grounding.clone(),
                    steps,
                };
                let _ = replies.send(Piece::Done {
                    turn: Box::new(turn),
                    used: 0,
                    capacity: 0,
                });
            }
            Job::Switch { replies, .. } => {
                let _ = replies.send(Err("模拟模式（--mock）不能换模型".into()));
            }
            Job::Reset { .. } => {}
        }
    }
}

enum Startup {
    Explicit,
    Auto,
    Deferred,
}

fn serve(
    options: EngineOptions,
    startup: Startup,
    system: Option<String>,
    knowledge_path: Option<PathBuf>,
    inbox: &Receiver<Job>,
    ready: &Sender<Result<Info, String>>,
) {
    let limit = match options.device {
        Device::Cpu => 32,
        Device::Gpu | Device::Hybrid => 3,
    };
    let mut workbench = Workbench::new(MODEL_ROOT, options.clone());
    let (mut default, default_device, description) = if matches!(startup, Startup::Deferred) {
        (None, options.device, String::new())
    } else {
        let resolved = workbench.resolve(&options.model);
        match resolved.and_then(|path| workbench.load(&path).map(|e| (path, e))) {
            Ok((path, engine)) => {
                let eff = workbench.effective_device(&path, workbench.device());
                let desc = engine.description();
                (Some(path), eff, desc)
            }
            Err(_) if matches!(startup, Startup::Auto) && workbench.models().is_empty() => (
                None,
                options.device,
                "待机模式（未检测到本地对话模型，请先下载到 model/）".to_string(),
            ),
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        }
    };
    let knowledge = match knowledge_path {
        Some(dir) => match KnowledgeBase::open(&dir) {
            Ok(base) => Some(Arc::new(base)),
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        },
        None => None,
    };
    // 列出全部本地对话模型（包括仅 CPU/Hybrid 可跑的大模型，切换时自动适配设备）。
    let models = workbench
        .models()
        .iter()
        .map(|model| ModelChoice {
            name: model.name.clone(),
            path: model.path.display().to_string(),
            summary: model.summary(),
            gpu_supported: model.runs_on_gpu(),
        })
        .collect();
    let _ = ready.send(Ok(Info {
        reader_titles: None,
        description,
        path: default
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        device: default_device,
        is_mock: false,
        models,
    }));
    // 会话 → (对话, 设备, 系统提示词, 最近使用的序号)。
    let mut conversations: HashMap<String, (Conversation, Device, Option<String>, u64)> =
        HashMap::new();
    let mut clock = 0u64;
    let searcher = Searcher::new();
    let knowledge_path = knowledge.clone();
    let mut toolbox = Toolbox::with_knowledge(&workbench, knowledge);
    for job in inbox {
        clock += 1;
        match job {
            Job::Reset { client } => {
                conversations.remove(&client);
            }
            Job::Switch {
                client,
                model,
                device,
                system: sys_override,
                history,
                replies,
            } => {
                // 每次切换前刷新本地模型目录与工具列表，支持运行期间新放入 model/ 的模型立即加载。
                workbench.rescan();
                toolbox = Toolbox::with_knowledge(&workbench, knowledge_path.clone());
                let wanted_dev = device.unwrap_or(default_device);
                let active_sys = sys_override.or_else(|| system.clone());
                let result = workbench.find(&model).and_then(|path| {
                    let (engine, actual_dev) = workbench.load_on(&path, wanted_dev)?;
                    if default.is_none() {
                        default = Some(path.clone());
                    }
                    let description = engine.description();
                    let context = if let Some((conversation, conv_dev, conv_sys, used)) =
                        conversations.get_mut(&client)
                        && *conv_sys == active_sys
                    {
                        conversation
                            .switch_engine(engine)
                            .map_err(|error| error.to_string())?;
                        *conv_dev = actual_dev;
                        *used = clock;
                        Some(conversation.context())
                    } else {
                        let mut conversation = engine
                            .conversation(active_sys.as_deref())
                            .map_err(|error| error.to_string())?;
                        if !history.is_empty() {
                            conversation
                                .restore(history)
                                .map_err(|error| error.to_string())?;
                        }
                        let context = Some(conversation.context());
                        insert(
                            &mut conversations,
                            limit,
                            client,
                            conversation,
                            actual_dev,
                            active_sys,
                            clock,
                        );
                        context
                    };
                    Ok(SwitchedModel {
                        path: path.display().to_string(),
                        description,
                        device: actual_dev,
                        context,
                    })
                });
                let _ = replies.send(result);
            }
            Job::Retry {
                client,
                model,
                device,
                system: sys_override,
                options,
                tools,
                history,
                stop,
                replies,
            } => {
                let toolbox = tools.then_some(&toolbox);
                let Some(wanted) = model.map(PathBuf::from).or_else(|| default.clone()) else {
                    let _ = replies.send(Piece::Failed(
                        "当前尚未加载对话模型，请将模型包放入 model/ 后在 /models 页面切换加载。"
                            .into(),
                    ));
                    continue;
                };
                let wanted_dev =
                    workbench.effective_device(&wanted, device.unwrap_or(default_device));
                let active_sys = sys_override.or_else(|| system.clone());
                let current =
                    conversations
                        .get(&client)
                        .is_some_and(|(conversation, dev, sys, _)| {
                            nncoss_chat::workbench::same_model_path(
                                conversation.engine().model_path(),
                                &wanted,
                            ) && *dev == wanted_dev
                                && *sys == active_sys
                                && conversation.turns().len() == history.len()
                        });
                if !current {
                    conversations.remove(&client);
                    match start(
                        &mut workbench,
                        &wanted,
                        wanted_dev,
                        active_sys.as_deref(),
                        toolbox,
                        history,
                    ) {
                        Ok((conversation, actual_dev)) => insert(
                            &mut conversations,
                            limit,
                            client.clone(),
                            conversation,
                            actual_dev,
                            active_sys,
                            clock,
                        ),
                        Err(error) => {
                            let _ = replies.send(Piece::Failed(error));
                            continue;
                        }
                    }
                }
                let (conversation, _, _, used) = conversations.get_mut(&client).expect("刚加入");
                *used = clock;
                if conversation.tools_enabled() != tools
                    && let Err(error) = conversation.set_tools(toolbox)
                {
                    let _ = replies.send(Piece::Failed(format!("没有改变工具的设置：{error}")));
                    continue;
                }
                let on_event = |event: tools::Event<'_>| {
                    let _ = match event {
                        tools::Event::Delta(delta) if delta.call || delta.text.is_empty() => Ok(()),
                        tools::Event::Delta(delta) => replies.send(Piece::Delta {
                            thinking: delta.thinking,
                            text: delta.text.to_string(),
                        }),
                        tools::Event::Call(call) => replies.send(Piece::Call(call.summary())),
                        tools::Event::Output("") => Ok(()),
                        tools::Event::Output(text) => replies.send(Piece::Output(text.to_string())),
                        tools::Event::Result(_, result) => {
                            replies.send(Piece::Result(result.clone()))
                        }
                    };
                    !stop.load(Ordering::SeqCst)
                };
                let empty = Toolbox::new();
                let mut agent = Agent::new(
                    toolbox.unwrap_or(&empty),
                    &mut workbench,
                    &searcher,
                    options,
                    on_event,
                );
                let piece = match conversation.retry_with(&options, &mut agent) {
                    Ok(turn) => {
                        let turn = Box::new(turn.clone());
                        let (used, capacity) = conversation.context();
                        Piece::Done {
                            turn,
                            used,
                            capacity,
                        }
                    }
                    Err(error) => Piece::Failed(error.to_string()),
                };
                let _ = replies.send(piece);
            }
            Job::Send {
                client,
                model,
                device,
                system: sys_override,
                prompt,
                options,
                search,
                tools,
                history,
                stop,
                replies,
            } => {
                let toolbox = tools.then_some(&toolbox);
                let Some(wanted) = model.map(PathBuf::from).or_else(|| default.clone()) else {
                    let _ = replies.send(Piece::Failed(
                        "当前尚未加载对话模型，请将模型包放入 model/ 后在 /models 页面切换加载。"
                            .into(),
                    ));
                    continue;
                };
                let wanted_dev =
                    workbench.effective_device(&wanted, device.unwrap_or(default_device));
                let active_sys = sys_override.or_else(|| system.clone());
                let current =
                    conversations
                        .get(&client)
                        .is_some_and(|(conversation, dev, sys, _)| {
                            nncoss_chat::workbench::same_model_path(
                                conversation.engine().model_path(),
                                &wanted,
                            ) && *dev == wanted_dev
                                && *sys == active_sys
                                && conversation.turns().len() == history.len()
                        });
                let mut freshly_started = false;
                if !current {
                    conversations.remove(&client);
                    match start(
                        &mut workbench,
                        &wanted,
                        wanted_dev,
                        active_sys.as_deref(),
                        toolbox,
                        history,
                    ) {
                        Ok((conversation, actual_dev)) => {
                            insert(
                                &mut conversations,
                                limit,
                                client.clone(),
                                conversation,
                                actual_dev,
                                active_sys,
                                clock,
                            );
                            freshly_started = true;
                        }
                        Err(error) => {
                            let _ = replies.send(Piece::Failed(error));
                            continue;
                        }
                    }
                }
                let (conversation, _, _, used) = conversations.get_mut(&client).expect("刚加入");
                *used = clock;
                // 刚刚新建并设置过工具时不再重复 rebuild。
                if !freshly_started
                    && conversation.tools_enabled() != tools
                    && let Err(error) = conversation.set_tools(toolbox)
                {
                    let _ = replies.send(Piece::Failed(format!("没有改变工具的设置：{error}")));
                    continue;
                }
                let grounding = if search {
                    let result = searcher.ground(&prompt);
                    let _ = replies.send(Piece::Searched(
                        result
                            .as_ref()
                            .map(|grounding| grounding.sources.len())
                            .map_err(Clone::clone),
                    ));
                    result.unwrap_or_default()
                } else {
                    Grounding::default()
                };
                let on_event = |event: tools::Event<'_>| {
                    let _ = match event {
                        tools::Event::Delta(delta) if delta.call || delta.text.is_empty() => Ok(()),
                        tools::Event::Delta(delta) => replies.send(Piece::Delta {
                            thinking: delta.thinking,
                            text: delta.text.to_string(),
                        }),
                        tools::Event::Call(call) => replies.send(Piece::Call(call.summary())),
                        tools::Event::Output("") => Ok(()),
                        tools::Event::Output(text) => replies.send(Piece::Output(text.to_string())),
                        tools::Event::Result(_, result) => {
                            replies.send(Piece::Result(result.clone()))
                        }
                    };
                    !stop.load(Ordering::SeqCst)
                };
                let empty = Toolbox::new();
                let mut agent = Agent::new(
                    toolbox.unwrap_or(&empty),
                    &mut workbench,
                    &searcher,
                    options,
                    on_event,
                );
                let result = conversation.send_with(&prompt, grounding, &options, &mut agent);
                let piece = match result {
                    Ok(turn) => {
                        let turn = Box::new(turn.clone());
                        let (used, capacity) = conversation.context();
                        Piece::Done {
                            turn,
                            used,
                            capacity,
                        }
                    }
                    Err(error) => Piece::Failed(error.to_string()),
                };
                let _ = replies.send(piece);
            }
        }
    }
}

/// 在指定的模型与设备上新建对话（打开或不打开工具），按历史重放。
fn start(
    workbench: &mut Workbench,
    model: &Path,
    device: Device,
    system: Option<&str>,
    toolbox: Option<&Toolbox>,
    history: Vec<Turn>,
) -> Result<(Conversation, Device), String> {
    let (engine, actual_dev) = workbench.load_on(model, device)?;
    let mut conversation = engine
        .conversation(system)
        .map_err(|error| error.to_string())?;
    conversation
        .set_tools(toolbox)
        .map_err(|error| error.to_string())?;
    if !history.is_empty() {
        conversation
            .restore(history)
            .map_err(|error| error.to_string())?;
    }
    Ok((conversation, actual_dev))
}

/// 加入一个对话；超过上限时释放最久没用的。
fn insert(
    conversations: &mut HashMap<String, (Conversation, Device, Option<String>, u64)>,
    limit: usize,
    client: String,
    conversation: Conversation,
    device: Device,
    system: Option<String>,
    clock: u64,
) {
    while conversations.len() >= limit {
        let oldest = conversations
            .iter()
            .min_by_key(|(_, (_, _, _, used))| *used)
            .map(|(key, _)| key.clone());
        match oldest {
            Some(oldest) => {
                conversations.remove(&oldest);
            }
            None => break,
        }
    }
    conversations.insert(client, (conversation, device, system, clock));
}
