//! Native reader driver for Studio. Only a user's input is replayed.
//! Questions the reader proposed and quoted book text never become premises.
use super::{Device, Finish, Grounding, Info, Job, Piece, Stats, Turn};
use nncoss_encoder::reading::{
    self, Exchange,
    host::{Library, Sources},
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender},
    },
    time::Instant,
};

fn hear(
    exchange: &mut Exchange,
    input: &str,
    examples: &[Vec<String>],
    stop: &AtomicBool,
) -> Result<reading::Turn, String> {
    if input == "/question" {
        return Ok(reading::Turn {
            question: exchange.question()?,
            ..Default::default()
        });
    }
    if input.starts_with('/') && !input.starts_with("/ask ") {
        return Err("网页对话支持 /ask 和 /question。请用页面按钮清空或新建对话。".into());
    }
    exchange.hear_interruptible(input, examples, &nncoss_nn::Device::Cpu, stop)
}

fn display(turn: &reading::Turn) -> String {
    let mut parts = vec![];
    if let Some(e) = turn.expression.as_ref().filter(|e| e["mode"] == "reading") {
        parts.push(format!("〔长文已读入本次对话 · {} 段〕", e["segments"]));
    }
    if let Some(reply) = &turn.reply {
        if let Some(e) = turn.expression.as_ref().filter(|e| e["mode"] == "story") {
            let kind = match e["kind"].as_str() {
                Some("excerpt") if e["reread"] == true => "回看原文",
                Some("excerpt") => "摘引",
                Some("reworded") => "局部改述",
                _ => "整理",
            };
            let decoder = if e["decoder"]["decisions"].as_u64().is_some_and(|n| n > 0) {
                " · 微型 Transformer"
            } else {
                ""
            };
            parts.push(format!(
                "〔《{}》第 {} 组 · {kind}{decoder}〕",
                e["title"].as_str().unwrap_or_default(),
                e["group"]
            ));
        }
        if let Some(info) = turn
            .expression
            .as_ref()
            .filter(|e| e["mode"] == "joint" && e["work"].is_string())
        {
            parts.push(format!(
                "〔《{}》第 {} 组 · 模型解读〕",
                info["work"].as_str().unwrap_or_default(),
                info["passage"]
            ));
        }
        parts.push(reply.clone());
    }
    if let Some(q) = &turn.question {
        if let Some(e) = &turn.expression {
            if e["comparison"] == "listening" {
                parts.push("〔联想提问 · 书中片段与日常对话〕".into());
            } else if e["comparison"] == "hypothesis" {
                let h = &e["hypothesis"];
                let cues = h["cues"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>();
                parts.push(format!(
                    "〔待核对的联想 · {} 组材料 · {}〕",
                    h["sources"],
                    cues.join("、")
                ));
            }
        }
        parts.push(q.clone());
    }
    parts.join("\n")
}

fn replacement(draft: &reading::Turn, delivered: &str) -> Option<String> {
    if display(draft) == delivered {
        return None;
    }
    // The only annotation added to generated text is the book citation.
    let body = delivered
        .split_once('\n')
        .filter(|(h, _)| h.starts_with("〔《") && h.ends_with(" · 模型解读〕"))
        .map_or(delivered, |(_, body)| body);
    Some(body.to_owned())
}

#[test]
fn annotations_are_not_part_of_dialogue() {
    let turn = reading::Turn {
        reply: Some("原段".into()),
        question: Some("继续吗？".into()),
        ..Default::default()
    };
    assert_eq!(replacement(&turn, "原段\n继续吗？"), None);
    assert_eq!(
        replacement(&turn, "〔《书》第 2 组 · 模型解读〕\n甲\n乙").as_deref(),
        Some("甲\n乙")
    );
}

fn respond(
    library: &Library,
    cached: Option<Exchange>,
    history: &[Turn],
    prompt: String,
    stop: &AtomicBool,
) -> Result<(Exchange, Turn), String> {
    let start = Instant::now();
    let examples = library.examples();
    let check = || {
        if stop.load(Ordering::SeqCst) {
            Err("本次对话已停止".to_string())
        } else {
            Ok(())
        }
    };
    check()?;
    let mut exchange = match cached {
        Some(e) => e,
        None => {
            let mut e = Exchange::new(library.reader()?);
            for t in history {
                check()?;
                if t.user != "/question" {
                    e.replay(&t.user, &examples, |draft| replacement(draft, &t.reply))?;
                }
            }
            e
        }
    };
    let reply = display(&hear(&mut exchange, &prompt, &examples, stop)?);
    check()?;
    let elapsed = start.elapsed();
    Ok((
        exchange,
        Turn {
            user: prompt,
            reply,
            thinking: String::new(),
            finish: Finish::Done,
            stats: Stats {
                total: elapsed,
                first_token: elapsed,
                ..Stats::default()
            },
            grounding: Grounding::default(),
            steps: Vec::new(),
        },
    ))
}

pub(super) fn serve(sources: Sources, inbox: Receiver<Job>, ready: Sender<Result<Info, String>>) {
    let library = match sources.load() {
        Ok(l) => l,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let name = sources
        .state
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("reader.json");
    let _ = ready.send(Ok(Info {
        description: if library.joint_gpu().is_some() {
            format!("阅读编码器 + 联合表达 · {name}")
        } else if library.has_surface() {
            format!("阅读编码器 + 微型 Transformer · {name}")
        } else {
            format!("纯编码器 · {name}")
        },
        reader_titles: Some(library.titles()),
        path: String::new(),
        device: if library.joint_gpu() == Some(true) {
            Device::Gpu
        } else {
            Device::Cpu
        },
        is_mock: false,
        models: vec![],
    }));
    let mut sessions = HashMap::new();
    for job in inbox {
        let (client, history, prompt, stop, replies, cached) = match job {
            Job::Reset { client } => {
                sessions.remove(&client);
                continue;
            }
            Job::Switch { replies, .. } => {
                let _ = replies.send(Err("当前对话已绑定阅读编码器存档".into()));
                continue;
            }
            Job::Send {
                client,
                history,
                prompt,
                stop,
                replies,
                ..
            } => {
                // Remove before mutating so an error cannot leave a half-applied line.
                let cached = sessions.remove(&client);
                (client, history, prompt, stop, replies, cached)
            }
            Job::Retry {
                client,
                mut history,
                stop,
                replies,
                ..
            } => {
                let Some(last) = history.pop() else {
                    let _ = replies.send(Piece::Failed("还没有可以重试的内容".into()));
                    continue;
                };
                (client, history, last.user, stop, replies, None)
            }
        };
        match respond(&library, cached, &history, prompt, &stop) {
            Err(e) => {
                let _ = replies.send(Piece::Failed(e));
            }
            Ok((exchange, turn)) => {
                if replies
                    .send(Piece::Done {
                        turn: Box::new(turn),
                        used: 0,
                        capacity: 0,
                    })
                    .is_ok()
                {
                    sessions.insert(client, exchange);
                }
            }
        }
    }
}
