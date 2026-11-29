//! 后台线程：持有工作台（模型列表与已加载的模型）与对话，界面线程只经通道与它往来。
//!
//! 模型与 GPU 会话不能在线程之间移动（GPU 的映射内存是裸指针），所以加载与生成都在这个线程里。

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Instant;

use crate::commands;
use crate::search::{Grounding, Searcher};
use crate::workbench::{MODEL_ROOT, ModelInfo, Workbench};
use crate::{Conversation, Delta, EngineOptions, GenerationOptions, Turn};

pub enum Command {
    Send {
        text: String,
        options: GenerationOptions,
        /// 先联网搜索。
        search: bool,
    },
    /// 重新生成最后一轮。
    Retry {
        options: GenerationOptions,
    },
    Reset,
    System(Option<String>),
    /// 换模型（名字、路径或部分名字）。
    Switch(String),
    /// 重新扫描模型目录。
    Models,
    Save(Option<String>),
}

pub enum Event {
    Loaded {
        description: String,
        path: String,
        used: usize,
        capacity: usize,
        models: Vec<ModelInfo>,
    },
    LoadFailed(String),
    /// 一段新的文字；tokens 为这一轮到目前为止生成的 token 数。
    Delta {
        thinking: bool,
        text: String,
        tokens: usize,
    },
    Done {
        turn: Box<Turn>,
        used: usize,
        capacity: usize,
    },
    /// 这一轮没有完成（对话保持在这一轮之前）。
    Failed(String),
    Cleared {
        used: usize,
        capacity: usize,
        message: String,
    },
    Models(Vec<ModelInfo>),
    /// 开始加载另一个模型。
    Switching(String),
    Switched {
        description: String,
        path: String,
        used: usize,
        capacity: usize,
        message: String,
    },
    Notice(String),
    Error(String),
}

/// 启动后台线程。`stop` 为真时停止当前的生成。
pub fn spawn(
    options: EngineOptions,
    system: Option<String>,
    stop: Arc<AtomicBool>,
) -> (Sender<Command>, Receiver<Event>) {
    let (commands, inbox) = channel::<Command>();
    let (outbox, events) = channel::<Event>();
    thread::Builder::new()
        .name("nncoss-chat".into())
        .spawn(move || run(options, system, &inbox, &outbox, &stop))
        .expect("无法创建后台线程");
    (commands, events)
}

fn run(
    options: EngineOptions,
    system: Option<String>,
    inbox: &Receiver<Command>,
    outbox: &Sender<Event>,
    stop: &AtomicBool,
) {
    let mut workbench = Workbench::new(MODEL_ROOT, options.clone());
    let path = if options.model.is_file() {
        Ok(options.model.clone())
    } else {
        workbench.find(&options.model.to_string_lossy())
    };
    let engine = match path.and_then(|path| workbench.load(&path)) {
        Ok(engine) => engine,
        Err(error) => {
            let _ = outbox.send(Event::LoadFailed(error));
            return;
        }
    };
    let mut conversation = match engine.conversation(system.as_deref()) {
        Ok(conversation) => conversation,
        Err(error) => {
            let _ = outbox.send(Event::LoadFailed(error.to_string()));
            return;
        }
    };
    let (used, capacity) = conversation.context();
    let _ = outbox.send(Event::Loaded {
        description: engine.description(),
        path: engine.model_path().display().to_string(),
        used,
        capacity,
        models: workbench.models().to_vec(),
    });
    let searcher = Searcher::new();
    for command in inbox {
        let event = match command {
            Command::Send {
                text,
                options,
                search,
            } => {
                let grounding = if search {
                    let _ = outbox.send(Event::Notice(format!("正在联网搜索：{text} …")));
                    match searcher.ground(&text) {
                        Ok(grounding) => {
                            let _ = outbox.send(Event::Notice(format!(
                                "找到 {} 条资料。",
                                grounding.sources.len()
                            )));
                            grounding
                        }
                        Err(error) => {
                            let _ =
                                outbox.send(Event::Error(format!("{error}；这一轮不带资料回答。")));
                            Grounding::default()
                        }
                    }
                } else {
                    Grounding::default()
                };
                generate(&mut conversation, outbox, stop, |conversation, on_delta| {
                    conversation
                        .send_grounded(&text, grounding, &options, on_delta)
                        .cloned()
                })
            }
            Command::Retry { options } => {
                generate(&mut conversation, outbox, stop, |conversation, on_delta| {
                    conversation.retry(&options, on_delta).cloned()
                })
            }
            Command::Reset => match conversation.reset() {
                Ok(()) => cleared(&conversation, "已清空对话。"),
                Err(error) => Event::Error(error.to_string()),
            },
            Command::System(system) => match conversation.set_system(system.as_deref()) {
                Ok(()) => cleared(
                    &conversation,
                    if system.is_some() {
                        "已更换系统提示，对话已清空。"
                    } else {
                        "已去掉系统提示，对话已清空。"
                    },
                ),
                Err(error) => Event::Error(error.to_string()),
            },
            Command::Models => {
                workbench.rescan();
                Event::Models(workbench.models().to_vec())
            }
            Command::Switch(query) => switch(&mut workbench, &mut conversation, outbox, &query),
            Command::Save(file) => {
                match commands::save(&conversation.transcript(), file.as_deref()) {
                    Ok(path) => Event::Notice(format!("已保存到 {}", path.display())),
                    Err(error) => Event::Error(error),
                }
            }
        };
        if outbox.send(event).is_err() {
            return;
        }
    }
}

/// 生成一轮，逐段发出文字，最后返回 Done 或 Failed。
fn generate(
    conversation: &mut Conversation,
    outbox: &Sender<Event>,
    stop: &AtomicBool,
    run: impl FnOnce(
        &mut Conversation,
        &mut dyn FnMut(Delta<'_>) -> bool,
    ) -> Result<Turn, crate::ChatError>,
) -> Event {
    stop.store(false, Ordering::SeqCst);
    let mut tokens = 0;
    let mut on_delta = |delta: Delta<'_>| {
        tokens += 1;
        if !delta.text.is_empty() {
            let _ = outbox.send(Event::Delta {
                thinking: delta.thinking,
                text: delta.text.to_string(),
                tokens,
            });
        }
        !stop.load(Ordering::SeqCst)
    };
    match run(conversation, &mut on_delta) {
        Ok(turn) => {
            let (used, capacity) = conversation.context();
            Event::Done {
                turn: Box::new(turn),
                used,
                capacity,
            }
        }
        Err(error) => Event::Failed(error.to_string()),
    }
}

fn switch(
    workbench: &mut Workbench,
    conversation: &mut Conversation,
    outbox: &Sender<Event>,
    query: &str,
) -> Event {
    let path = match workbench.find(query) {
        Ok(path) => path,
        Err(error) => return Event::Error(error),
    };
    let _ = outbox.send(Event::Switching(display_name(&path)));
    let started = Instant::now();
    let engine = match workbench.load(&path) {
        Ok(engine) => engine,
        Err(error) => return Event::Error(error),
    };
    let description = engine.description();
    match conversation.switch_engine(engine) {
        Ok(()) => {
            let (used, capacity) = conversation.context();
            Event::Switched {
                path: path.display().to_string(),
                used,
                capacity,
                message: format!(
                    "已换成 {description}（{:.1} s），对话接着用（{} 轮）。",
                    started.elapsed().as_secs_f64(),
                    conversation.turns().len()
                ),
                description,
            }
        }
        Err(error) => Event::Error(format!("没有换成 {description}：{error}")),
    }
}

fn display_name(path: &Path) -> String {
    path.file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

fn cleared(conversation: &Conversation, message: &str) -> Event {
    let (used, capacity) = conversation.context();
    Event::Cleared {
        used,
        capacity,
        message: message.to_string(),
    }
}
