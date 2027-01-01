//! 交互与空闲探索共用同一个 Task，分别持有会话。自言自语不会写进教材。
use super::{Args, Structure, infer, listen};
use nncoss_encoder::{Brain, Edit};
use nncoss_runtime::Task;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, IsTerminal, Read, Write},
    path::Path,
    time::Duration,
};

fn brain(value: &Value) -> Result<Brain, String> {
    let b: Brain = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    b.validate()?;
    Ok(b)
}

fn load(dir: Option<&Path>) -> Result<(Brain, Option<Brain>), String> {
    if let Some(dir) = dir {
        match File::open(dir.join("brain.json")) {
            Ok(f) => {
                let v: Value =
                    serde_json::from_reader(f.take(256 * 1024)).map_err(|e| e.to_string())?;
                let previous = v
                    .get("previous")
                    .filter(|v| !v.is_null())
                    .map(brain)
                    .transpose()?;
                return Ok((brain(&v["current"])?, previous));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok((Brain::default(), None))
}

fn save(dir: &Path, next: &Brain, prev: &Brain) -> Result<(), String> {
    let tmp = dir.join(format!("brain-{}.tmp", std::process::id()));
    let mut out = File::create_new(&tmp).map_err(|e| e.to_string())?;
    let result =
        writeln!(out, "{}", json!({"current":next,"previous":prev})).and_then(|_| out.sync_all());
    drop(out);
    if let Err(e) = result.and_then(|_| fs::rename(&tmp, dir.join("brain.json"))) {
        let _ = fs::remove_file(tmp);
        return Err(e.to_string());
    }
    Ok(())
}

#[derive(Default)]
struct Session {
    context: Value,
    choices: Value,
    private: Value,
    seed: String,
    seen: BTreeSet<String>,
}

impl Session {
    fn teach(&mut self, text: &str, depth: usize) -> Result<(), String> {
        if text.trim().is_empty() || text.len() > 1024 || text.chars().any(char::is_control) {
            return Err("示范需要 1..1024 字节单行文字".into());
        }
        let history = self.context["heard"].as_array().ok_or("先输入一条消息")?;
        if history.len() < depth {
            return Err("前文不足".into());
        }
        let mut turns = history[history.len() - depth..].to_vec();
        turns.push(json!(text));
        let lessons = self.context["lessons"]
            .as_array_mut()
            .ok_or("缺少会话材料")?;
        if lessons.len() >= 32 {
            lessons.remove(0);
        }
        lessons.push(json!(turns));
        Ok(())
    }

    // 从上一次输出继续；没有新联想时，尝试未出现过的交叉组合。
    fn explore(&mut self, book: &[String]) -> Option<String> {
        if !self.seed.is_empty() && self.seen.insert(self.seed.clone()) {
            return Some(std::mem::take(&mut self.seed));
        }
        for cue in book {
            if self.seen.insert(cue.clone()) {
                self.private = Value::Null;
                return Some(cue.clone());
            }
        }
        None
    }
}

pub(super) fn chat(
    args: &Args,
    phones: bool,
    idle_ms: u64,
    dir: Option<&Path>,
    state: &mut Structure,
    model: Option<&dyn Task>,
) -> Result<(), String> {
    let path = args.input.as_ref().ok_or("缺少 --book")?;
    let mut data = vec![];
    File::open(path)
        .and_then(|f| f.take(512 * 1024 + 1).read_to_end(&mut data))
        .map_err(|e| format!("读取 {} 失败，使用 --book 指定材料：{e}", path.display()))?;
    if data.len() > 512 * 1024 {
        return Err("对话材料超过 512 KiB".into());
    }
    let book: Vec<Vec<String>> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    let mut probes = None;
    let (mut current, mut previous) = load(dir)?;
    let mut session = Session::default();
    let mut event = |state: &mut Structure, input: Option<&str>| -> Result<bool, String> {
        let mut next = current.clone();
        let line = input.unwrap_or("/self").trim();
        let mut active = true;
        match line {
            "" => return Ok(true),
            "/exit" | "/quit" => return Ok(false),
            "/reset" => session = Session::default(),
            "/brain" => println!("{}", json!(current)),
            "/choices" => println!("{}", session.choices),
            "/undo" => next = previous.clone().ok_or("没有可恢复的版本")?,
            "/reflect" => eprintln!("[反思] {:?}", next.reflect()?),
            _ if line.starts_with("/edit ") => {
                let e: Edit = serde_json::from_str(&line[6..]).map_err(|e| e.to_string())?;
                next.edit(e)?;
                eprintln!("[编辑] {e:?}");
            }
            _ if line.starts_with("/prefer ") => {
                let index = line[8..]
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?;
                let row = |i: usize| {
                    serde_json::from_value(session.choices[i]["row"].clone())
                        .map_err(|_| "请用 /choices 查看序号，从 1 开始")
                };
                let yes = row(index.checked_sub(1).ok_or("序号从 1 开始")?)?;
                next.prefer(yes, row(if index == 1 { 1 } else { 0 })?)?;
                eprintln!("[偏好] {:?}", next.reflect()?);
            }
            _ if line.starts_with("/teach ") => session.teach(&line[7..], 1)?,
            _ if line.starts_with("/teach+ ") => session.teach(&line[8..], 2)?,
            _ => {
                let own = line == "/self";
                let prompt = if own {
                    if probes.is_none() {
                        probes = Some(nncoss_encoder::explorations(&book)?);
                    }
                    session.explore(probes.as_deref().unwrap_or_default())
                } else {
                    Some(line.to_owned())
                };
                if let Some(prompt) = prompt {
                    if own {
                        eprintln!("[探问] {prompt}");
                    }
                    let context = if own {
                        &session.private
                    } else {
                        &session.context
                    };
                    let mut req = json!({"chat":prompt,"brain":current,"adapt":true});
                    if !context.is_null() {
                        req["context"] = context.clone();
                    }
                    let result = if let Some(dir) = dir {
                        infer(args, dir, state, &req.to_string())?
                    } else {
                        model.ok_or("缺少编码器")?.run(&req, &data)?.json
                    };
                    next = brain(&result["brain"])?;
                    let reply = result["reply"].as_str().ok_or("编码器未返回文字")?;
                    if !result["change"].is_null() {
                        eprintln!("[进化] {}", result["change"]);
                    }
                    session.seed = reply.to_owned();
                    if own {
                        session.private = result["context"].clone();
                        if !reply.is_empty() && !session.seen.contains(reply) {
                            eprintln!("[自言自语] {reply}");
                        }
                    } else {
                        session.private = Value::Null;
                        session.seen.clear();
                        session.context = result["context"].clone();
                        session.choices = result["choices"].clone();
                        println!("{}", if reply.is_empty() { "[abstain]" } else { reply });
                        if phones {
                            for k in ["input", "output"] {
                                println!(
                                    "  {k}  {}",
                                    result["pronunciation"][k].as_str().unwrap_or("")
                                );
                            }
                        }
                    }
                } else if let Some(edit) = next.reflect()? {
                    eprintln!("[反思] {edit:?}");
                } else {
                    active = false;
                }
            }
        }
        if current != next {
            if let Some(dir) = dir {
                save(dir, &next, &current)?;
            }
            previous = Some(std::mem::replace(&mut current, next));
        }
        Ok(active || input.is_some())
    };
    if let Some(prompt) = &args.request {
        return event(state, Some(prompt)).map(|_| ());
    }
    if io::stdin().is_terminal() {
        eprintln!("吻灵枢 · Ling    /teach 示范    /choices 候选    /self 自言自语    /quit 退出");
    }
    listen(
        dir,
        state,
        Some(Duration::from_millis(idle_ms)),
        |state, line| {
            event(state, line).or_else(|e| {
                eprintln!("{e}");
                Ok(line.is_some())
            })
        },
    )
}
