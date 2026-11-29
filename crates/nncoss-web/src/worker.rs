//! 推理线程：持有工作台（模型列表与已加载的模型）与各个浏览器会话的对话，依次处理请求线程交来的任务。
//!
//! 模型与 GPU 会话不能在线程之间共享（GPU 的映射内存是裸指针），所以加载与生成都在这个线程里；
//! 一次只生成一个回复，其他会话的请求排队。对话数超过上限时释放最久没用的一个（GPU 上每个对话
//! 都占一份 KV Cache 显存），这个会话再发消息时按页面保存的历史重放。每个会话可以用不同的模型。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use nncoss_chat::search::{Grounding, Searcher};
use nncoss_chat::workbench::{MODEL_ROOT, Workbench};
use nncoss_chat::{
    Conversation, Delta, Device, EngineOptions, Finish, GenerationOptions, Stats, Turn,
};

pub enum Backend {
    /// 不加载模型，回复“MOCK_REPLY:”加上提问（验收与测试用）。
    Mock,
    Engine(EngineOptions),
}

/// 页面上的模型选项。
#[derive(Clone, Debug)]
pub struct ModelChoice {
    pub name: String,
    pub path: String,
    pub summary: String,
}

pub struct Info {
    /// 默认模型的说明与文件。
    pub description: String,
    pub path: String,
    pub models: Vec<ModelChoice>,
}

pub enum Job {
    Send {
        client: String,
        /// 这个会话选的模型（None 为默认模型）。
        model: Option<String>,
        prompt: String,
        options: GenerationOptions,
        /// 先联网搜索。
        search: bool,
        /// 推理线程里没有这个会话的对话时，按它重放。
        history: Vec<Turn>,
        stop: Arc<AtomicBool>,
        replies: Sender<Piece>,
    },
    /// 换模型：回复 (文件, 说明) 或错误。
    Switch {
        client: String,
        model: String,
        history: Vec<Turn>,
        replies: Sender<Result<(String, String), String>>,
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
    Done {
        turn: Box<Turn>,
        used: usize,
        capacity: usize,
    },
    Failed(String),
}

/// 启动推理线程，等默认模型加载完成。
pub fn spawn(backend: Backend, system: Option<String>) -> Result<(Sender<Job>, Info), String> {
    let (jobs, inbox) = channel::<Job>();
    let (ready, loaded) = channel::<Result<Info, String>>();
    thread::Builder::new()
        .name("nncoss-web-inference".into())
        .spawn(move || match backend {
            Backend::Mock => {
                let _ = ready.send(Ok(Info {
                    description: "模拟回复（--mock）".into(),
                    path: String::new(),
                    models: Vec::new(),
                }));
                mock(&inbox);
            }
            Backend::Engine(options) => serve(options, system, &inbox, &ready),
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
                ..
            } => {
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
                    },
                    finish,
                    grounding: Grounding::default(),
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

fn serve(
    options: EngineOptions,
    system: Option<String>,
    inbox: &Receiver<Job>,
    ready: &Sender<Result<Info, String>>,
) {
    let limit = match options.device {
        Device::Cpu => 32,
        Device::Gpu => 3,
    };
    let mut workbench = Workbench::new(MODEL_ROOT, options.clone());
    let default = if options.model.is_file() {
        Ok(options.model.clone())
    } else {
        workbench.find(&options.model.to_string_lossy())
    };
    let default = match default.and_then(|path| workbench.load(&path).map(|_| path)) {
        Ok(path) => path,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    let description = workbench
        .load(&default)
        .map(|engine| engine.description())
        .unwrap_or_default();
    let device = workbench.device();
    let models = workbench
        .models()
        .iter()
        .filter(|model| device == Device::Cpu || model.runs_on_gpu())
        .map(|model| ModelChoice {
            name: model.name.clone(),
            path: model.path.display().to_string(),
            summary: model.summary(),
        })
        .collect();
    let _ = ready.send(Ok(Info {
        description,
        path: default.display().to_string(),
        models,
    }));
    // 会话 → (对话, 最近使用的序号)。
    let mut conversations: HashMap<String, (Conversation, u64)> = HashMap::new();
    let mut clock = 0u64;
    let searcher = Searcher::new();
    for job in inbox {
        clock += 1;
        match job {
            Job::Reset { client } => {
                conversations.remove(&client);
            }
            Job::Switch {
                client,
                model,
                history,
                replies,
            } => {
                let result = workbench.find(&model).and_then(|path| {
                    let engine = workbench.load(&path)?;
                    let description = engine.description();
                    if let Some((conversation, used)) = conversations.get_mut(&client) {
                        conversation
                            .switch_engine(engine)
                            .map_err(|error| error.to_string())?;
                        *used = clock;
                    } else {
                        // 还没有对话：先确认历史放得进新模型。
                        let mut conversation = engine
                            .conversation(system.as_deref())
                            .map_err(|error| error.to_string())?;
                        if !history.is_empty() {
                            conversation
                                .restore(history)
                                .map_err(|error| error.to_string())?;
                        }
                        insert(&mut conversations, limit, client, conversation, clock);
                    }
                    Ok((path.display().to_string(), description))
                });
                let _ = replies.send(result);
            }
            Job::Send {
                client,
                model,
                prompt,
                options,
                search,
                history,
                stop,
                replies,
            } => {
                let wanted = model.map(PathBuf::from).unwrap_or_else(|| default.clone());
                let current = conversations.get(&client).is_some_and(|(conversation, _)| {
                    conversation.engine().model_path() == wanted.as_path()
                });
                if !current {
                    conversations.remove(&client);
                    match start(&mut workbench, &wanted, system.as_deref(), history) {
                        Ok(conversation) => insert(
                            &mut conversations,
                            limit,
                            client.clone(),
                            conversation,
                            clock,
                        ),
                        Err(error) => {
                            let _ = replies.send(Piece::Failed(error));
                            continue;
                        }
                    }
                }
                let (conversation, used) = conversations.get_mut(&client).expect("刚加入");
                *used = clock;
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
                let result =
                    conversation.send_grounded(&prompt, grounding, &options, |delta: Delta<'_>| {
                        if !delta.text.is_empty() {
                            let _ = replies.send(Piece::Delta {
                                thinking: delta.thinking,
                                text: delta.text.to_string(),
                            });
                        }
                        !stop.load(Ordering::SeqCst)
                    });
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

/// 在指定的模型上新建对话，按历史重放。
fn start(
    workbench: &mut Workbench,
    model: &Path,
    system: Option<&str>,
    history: Vec<Turn>,
) -> Result<Conversation, String> {
    let engine = workbench.load(model)?;
    let mut conversation = engine
        .conversation(system)
        .map_err(|error| error.to_string())?;
    if !history.is_empty() {
        conversation
            .restore(history)
            .map_err(|error| error.to_string())?;
    }
    Ok(conversation)
}

/// 加入一个对话；超过上限时释放最久没用的。
fn insert(
    conversations: &mut HashMap<String, (Conversation, u64)>,
    limit: usize,
    client: String,
    conversation: Conversation,
    clock: u64,
) {
    while conversations.len() >= limit {
        let oldest = conversations
            .iter()
            .min_by_key(|(_, (_, used))| *used)
            .map(|(key, _)| key.clone());
        match oldest {
            Some(oldest) => {
                conversations.remove(&oldest);
            }
            None => break,
        }
    }
    conversations.insert(client, (conversation, clock));
}
