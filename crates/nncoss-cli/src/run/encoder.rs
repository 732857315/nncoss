//! 原生宿主监督工作进程。数字投影与布尔关系分别持久化。
mod live;
use super::Args;
use nncoss_encoder::Structure;
use serde_json::{Value, json};
use std::io::IsTerminal;
use std::{
    fs::{self, File},
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

fn file(dir: &Path, a: u8, b: u8) -> PathBuf {
    dir.join(format!("link-{a:x}{b:x}.json"))
}

// 每个连接单独落盘。损坏的记录不能覆盖其它已经证实的连接。
fn restore(dir: &Path) -> Result<Structure, String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut state = Structure::default();
    for key in 0..=u8::MAX {
        let (a, b) = (key >> 4, key & 15);
        let path = file(dir, a, b);
        let f = match File::open(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.to_string()),
            Ok(f) => f,
        };
        if let Ok([x, y, m]) = serde_json::from_reader::<_, [u8; 3]>(f.take(128))
            && (x, y) == (a, b)
        {
            state.links.push([a, b, m]);
            if state.validate().is_ok() {
                continue;
            }
            state.links.pop();
        }
        eprintln!("忽略无法核验的连接 {}", path.display());
    }
    Ok(state)
}

fn commit(dir: &Path, state: &mut Structure, next: Structure) -> Result<(), String> {
    next.validate()?;
    if next == *state {
        return Ok(());
    }
    if next.links.len() != state.links.len() + 1 || !next.links.starts_with(&state.links) {
        return Err("候选结构覆盖了已有连接".into());
    }
    let [a, b, m] = next.links[state.links.len()];
    let dest = file(dir, a, b);
    let tmp = dest.with_extension(format!("{}.tmp", std::process::id()));
    let mut out = File::create_new(&tmp).map_err(|e| e.to_string())?;
    let result = writeln!(out, "[{a},{b},{m}]").and_then(|_| out.sync_all());
    drop(out);
    if let Err(e) = result.and_then(|_| fs::rename(&tmp, &dest)) {
        let _ = fs::remove_file(tmp);
        return Err(e.to_string());
    }
    *state = next;
    Ok(())
}

// 在两个独立线程排空管道，避免大请求或结果填满管道阻塞超时检查。
fn worker(command: &mut Command, data: &[u8], timeout: Duration) -> Result<Option<Value>, String> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let start = Instant::now();
    thread::scope(|s| {
        let writer = s.spawn(move || input.write_all(data));
        let reader = s.spawn(move || {
            let mut bytes = Vec::new();
            output.read_to_end(&mut bytes).map(|_| bytes)
        });
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if start.elapsed() < timeout => thread::sleep(Duration::from_millis(2)),
                wait => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return wait.map(|_| None).map_err(|e| e.to_string());
                }
            }
        };
        if !status.success() {
            // run 的普通输入错误由子进程报告，不重放无效请求。
            return if status.code() == Some(1) {
                Err("编码请求失败".into())
            } else {
                Ok(None)
            };
        }
        writer
            .join()
            .map_err(|_| "写入进程中止")?
            .map_err(|e| e.to_string())?;
        let bytes = reader
            .join()
            .map_err(|_| "读取进程中止")?
            .map_err(|e| e.to_string())?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| e.to_string())
    })
}

fn infer(args: &Args, dir: &Path, state: &mut Structure, line: &str) -> Result<Value, String> {
    let mut req: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if !req.is_object() || req.get("evolve").is_some() || req.get("reflect").is_some() {
        return Err("--evolve 需要 JSON 对象，结构由宿主维护".into());
    }
    req["evolve"] = json!(state);
    let data = serde_json::to_vec(&req).map_err(|e| e.to_string())?;
    let timeout = Duration::from_millis(args.timeout_ms.unwrap_or(30000));
    for restart in 0..=1 {
        let mut cmd = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
        cmd.args(["run", "--model"])
            .arg(args.model.as_ref().ok_or("需要 --model")?)
            .args(["--kind", "encoder", "--request", "-"]);
        if let Some(input) = &args.input {
            cmd.arg("--input").arg(input);
        }
        if restart == 0 {
            for (key, v) in &args.options {
                if key != "kind" {
                    cmd.arg(format!("--{key}"))
                        .arg(v.as_str().ok_or("需要字符串选项")?);
                }
            }
        }
        if let Some(mut result) = worker(&mut cmd, &data, timeout)? {
            if let Some(value) = result.pointer("/evolution/state") {
                let next = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                commit(dir, state, next)?;
            }
            result["restarts"] = json!(restart);
            return Ok(result);
        }
        if restart == 0 {
            eprintln!("工作进程异常或超时，从已核验结构重启一次（CPU）");
        }
    }
    Err("重启后仍未正常返回，保留原结构".into())
}

pub(super) fn run(args: &Args, root: &Path) -> Result<(), String> {
    if args.model.is_none()
        || args.info
        || args.out.is_some()
        || args.stream
        || args.timing
        || args.options.iter().any(|(k, v)| match k.as_str() {
            "kind" => v != "encoder",
            "device" | "gpu-preference" | "precision" => false,
            _ => true,
        })
    {
        return Err("--evolve 仅适用于编码器，需 --model，可选 --input、--device、--gpu-preference、--precision".into());
    }
    let dir = root.join("encoder-v1");
    let mut state = restore(&dir)?;
    if let Some(line) = &args.request {
        let mut last = Value::Null;
        for _ in 0..args.repeat.unwrap_or(1) {
            last = infer(args, &dir, &mut state, line)?;
        }
        println!("{last}");
        return Ok(());
    }
    if args.repeat.is_some() {
        return Err("--repeat 需要指定请求".into());
    }
    listen(Some(&dir), &mut state, None, |state, line| {
        let line = line.unwrap();
        let result = infer(args, &dir, state, line).unwrap_or_else(|e| json!({"error":e}));
        println!("{result}");
        Ok(true)
    })
}

pub(super) fn chat(
    args: &Args,
    phones: bool,
    structured: bool,
    idle_ms: u64,
) -> Result<(), String> {
    let dir = args.evolve.as_ref().map(|d| d.join("encoder-v1"));
    let mut state = dir.as_deref().map(restore).transpose()?.unwrap_or_default();
    let model = if dir.is_none() {
        let (_, opts) = nncoss_runtime::parse_options(&Value::Object(args.options.clone()))?;
        Some(nncoss_runtime::open_path(
            args.model.as_ref().ok_or("缺少模型")?,
            Some("encoder"),
            &opts,
        )?)
    } else {
        None
    };
    if !structured {
        return live::chat(
            args,
            phones,
            idle_ms,
            dir.as_deref(),
            &mut state,
            model.as_deref(),
        );
    }
    let mut context = json!({});
    let mut turn = |state: &mut Structure, line: &str| -> Result<bool, String> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(true);
        }
        if matches!(line, "/quit" | "/exit") {
            return Ok(false);
        }
        let chat = if line == "/reset" { "reset" } else { line };
        let mut request = json!({"chat":chat,"context":context,"structured":true});
        let result = if let Some(dir) = dir.as_deref() {
            infer(args, dir, state, &request.to_string())?
        } else {
            request["evolve"] = json!(state);
            let out = model.as_ref().unwrap().run(&request, &[])?.json;
            if let Some(next) = out.pointer("/evolution/state") {
                *state = serde_json::from_value(next.clone()).map_err(|e| e.to_string())?;
            }
            out
        };
        context = result["context"].clone();
        println!("{}", result["reply"].as_str().ok_or("编码器未返回文字")?);
        if phones {
            for key in ["input", "output"] {
                println!(
                    "  {key}  {}",
                    result["pronunciation"][key].as_str().unwrap_or("")
                );
            }
        }
        Ok(true)
    };
    if let Some(prompt) = &args.request {
        return turn(&mut state, prompt).map(|_| ());
    }
    if io::stdin().is_terminal() {
        eprintln!("吻灵枢 · Ling    中文 / English    /reset 清空会话    /quit 退出");
    }
    listen(dir.as_deref(), &mut state, None, |state, line| {
        turn(state, line.unwrap()).or_else(|err| {
            eprintln!("{err}");
            Ok(true)
        })
    })
}

fn listen(
    dir: Option<&Path>,
    state: &mut Structure,
    autonomous: Option<Duration>,
    mut turn: impl FnMut(&mut Structure, Option<&str>) -> Result<bool, String>,
) -> Result<(), String> {
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut idle = !autonomous.is_some_and(|t| t.is_zero());
    loop {
        let next = if idle {
            rx.recv_timeout(autonomous.unwrap_or(Duration::from_secs(1)))
        } else {
            rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        match next {
            Ok(line) => {
                let line = line.map_err(|e| e.to_string())?;
                if !turn(state, Some(&line))? {
                    return Ok(());
                }
                io::stdout().flush().map_err(|e| e.to_string())?;
                idle = !autonomous.is_some_and(|t| t.is_zero());
            }
            Err(RecvTimeoutError::Timeout) if autonomous.is_some() => {
                idle = turn(state, None)?;
            }
            Err(RecvTimeoutError::Timeout) => {
                let mut next = state.clone();
                idle = next.reflect()?;
                if idle {
                    if let Some(dir) = dir {
                        commit(dir, state, next)?;
                    } else {
                        *state = next;
                    }
                    eprintln!("空闲整理完成，已核验 {} 条连接", state.links.len());
                }
            }
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}
