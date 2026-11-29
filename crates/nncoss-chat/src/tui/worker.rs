//! 后台线程：加载模型并持有对话，界面线程只经通道与它往来。
//!
//! 模型与 GPU 会话不能在线程之间移动（GPU 的映射内存是裸指针），所以加载与生成都在这个线程里。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;

use nncoss_chat::{Delta, Engine, EngineOptions, GenerationOptions, Turn};

pub enum Command {
    Send {
        text: String,
        options: GenerationOptions,
    },
    Reset,
    System(Option<String>),
}

pub enum Event {
    Loaded {
        description: String,
        used: usize,
        capacity: usize,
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
    let engine = match Engine::load(&options) {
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
        used,
        capacity,
    });
    for command in inbox {
        let event = match command {
            Command::Send { text, options } => {
                stop.store(false, Ordering::SeqCst);
                let mut tokens = 0;
                let result = conversation.send(&text, &options, |delta: Delta<'_>| {
                    tokens += 1;
                    if !delta.text.is_empty() {
                        let _ = outbox.send(Event::Delta {
                            thinking: delta.thinking,
                            text: delta.text.to_string(),
                            tokens,
                        });
                    }
                    !stop.load(Ordering::SeqCst)
                });
                match result {
                    Ok(turn) => {
                        let turn = Box::new(turn.clone());
                        let (used, capacity) = conversation.context();
                        Event::Done {
                            turn,
                            used,
                            capacity,
                        }
                    }
                    Err(error) => Event::Failed(error.to_string()),
                }
            }
            Command::Reset => match conversation.reset() {
                Ok(()) => cleared(&conversation, "已清空对话。"),
                Err(error) => Event::Failed(error.to_string()),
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
                Err(error) => Event::Failed(error.to_string()),
            },
        };
        if outbox.send(event).is_err() {
            return;
        }
    }
}

fn cleared(conversation: &nncoss_chat::Conversation<'_>, message: &str) -> Event {
    let (used, capacity) = conversation.context();
    Event::Cleared {
        used,
        capacity,
        message: message.to_string(),
    }
}
