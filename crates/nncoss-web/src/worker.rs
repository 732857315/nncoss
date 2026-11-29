//! 推理线程：持有模型与各个浏览器会话的对话，依次处理请求线程交来的任务。
//!
//! 模型与 GPU 会话不能在线程之间共享（GPU 的映射内存是裸指针），所以加载与生成都在这个线程里；
//! 一次只生成一个回复，其他会话的请求排队。对话数超过上限时释放最久没用的一个（GPU 上每个对话
//! 都占一份 KV Cache 显存），这个会话再发消息时按页面保存的历史重放。

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use nncoss_chat::{
    ChatError, Conversation, Delta, Device, Engine, EngineOptions, Finish, GenerationOptions,
    Stats, Turn,
};

pub enum Backend {
    /// 不加载模型，回复“MOCK_REPLY:”加上提问（验收与测试用）。
    Mock,
    Engine(EngineOptions),
}

pub struct Info {
    pub description: String,
}

pub enum Job {
    Send {
        client: String,
        prompt: String,
        options: GenerationOptions,
        /// 推理线程里没有这个会话的对话时，按它重放。
        history: Vec<Turn>,
        stop: Arc<AtomicBool>,
        replies: Sender<Piece>,
    },
    Reset {
        client: String,
    },
}

pub enum Piece {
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

/// 启动推理线程，等模型加载完成。
pub fn spawn(backend: Backend, system: Option<String>) -> Result<(Sender<Job>, Info), String> {
    let (jobs, inbox) = channel::<Job>();
    let (ready, loaded) = channel::<Result<Info, String>>();
    thread::Builder::new()
        .name("nncoss-web-inference".into())
        .spawn(move || match backend {
            Backend::Mock => {
                let _ = ready.send(Ok(Info {
                    description: "模拟回复（--mock）".into(),
                }));
                mock(&inbox);
            }
            Backend::Engine(options) => {
                let limit = match options.device {
                    Device::Cpu => 32,
                    Device::Gpu => 3,
                };
                match Engine::load(&options) {
                    Ok(engine) => {
                        let _ = ready.send(Ok(Info {
                            description: engine.description(),
                        }));
                        serve(&engine, system.as_deref(), limit, &inbox);
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                    }
                }
            }
        })
        .map_err(|error| format!("无法创建推理线程：{error}"))?;
    let info = loaded
        .recv()
        .map_err(|_| "推理线程意外退出".to_string())??;
    Ok((jobs, info))
}

fn mock(inbox: &Receiver<Job>) {
    for job in inbox {
        if let Job::Send {
            prompt,
            replies,
            stop,
            ..
        } = job
        {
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
            };
            let _ = replies.send(Piece::Done {
                turn: Box::new(turn),
                used: 0,
                capacity: 0,
            });
        }
    }
}

fn serve(engine: &Engine, system: Option<&str>, limit: usize, inbox: &Receiver<Job>) {
    // 会话 → (对话, 最近使用的序号)。
    let mut conversations: HashMap<String, (Conversation<'_>, u64)> = HashMap::new();
    let mut clock = 0u64;
    for job in inbox {
        match job {
            Job::Reset { client } => {
                conversations.remove(&client);
            }
            Job::Send {
                client,
                prompt,
                options,
                history,
                stop,
                replies,
            } => {
                clock += 1;
                if !conversations.contains_key(&client) {
                    if conversations.len() >= limit {
                        let oldest = conversations
                            .iter()
                            .min_by_key(|(_, (_, used))| *used)
                            .map(|(key, _)| key.clone());
                        if let Some(oldest) = oldest {
                            conversations.remove(&oldest);
                        }
                    }
                    let restored = engine.conversation(system).and_then(|mut conversation| {
                        if !history.is_empty() {
                            conversation.restore(history)?;
                        }
                        Ok(conversation)
                    });
                    match restored {
                        Ok(conversation) => {
                            conversations.insert(client.clone(), (conversation, clock));
                        }
                        Err(error) => {
                            let _ = replies.send(Piece::Failed(message(&error)));
                            continue;
                        }
                    }
                }
                let (conversation, used) = conversations.get_mut(&client).expect("刚加入");
                *used = clock;
                let result = conversation.send(&prompt, &options, |delta: Delta<'_>| {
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
                    Err(error) => Piece::Failed(message(&error)),
                };
                let _ = replies.send(piece);
            }
        }
    }
}

fn message(error: &ChatError) -> String {
    error.to_string()
}
