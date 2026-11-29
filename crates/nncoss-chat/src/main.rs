//! nncoss-chat：命令行对话。
//!
//! 交互模式逐行读入消息，流式输出回复；`--prompt` 或从管道读入时只回答后退出，标准输出只有
//! 回答（思考与统计写到标准错误）。Ctrl-C 停止当前的生成，空闲时退出。

use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nncoss_chat::{
    ChatError, Conversation, Delta, Device, Engine, EngineOptions, Finish, GenerationOptions, Turn,
    default_model,
};

/// 正在生成时 Ctrl-C 只停止生成；否则退出。
static GENERATING: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

const USAGE: &str = "\
用法: nncoss-chat [选项]

不给 --prompt 时进入交互对话；标准输入不是终端时，把读到的全部内容作为一条消息回答后退出。

选项:
  --model <路径>         模型文件；默认 CPU 用 model/Qwen3-0.6B/qwen3-0.6b-q4.nncossllm，
                         GPU 用 model/Qwen3-0.6B-ncnn-int8/qwen3-0.6b-ncnn-int8.nncossllm，
                         不存在时都用 model/Qwen3-0.6B/qwen3-0.6b-f32.nncossllm
  --tokenizer <路径>     分词器；默认模型同目录的 tokenizer.json，否则 model/Qwen3-0.6B/tokenizer.json
  --gpu                  在独立显卡上运行（INT8 与 f32 模型；macOS 上的环境变量见 docs/gpu.md）
  --threads <数量>       CPU 线程数（默认全部核心，同 NNCOSS_THREADS）
  --prompt <文本>        回答后退出；可给多次，依次作为同一个对话的多轮
  --system <文本>        系统提示
  --think                允许模型先思考（显示思考过程）
  --decode <数量>        每次回复最多生成的 token 数，默认 1024
  --temperature <值>     采样温度，默认 0.6；0 为贪心
  --top-k <数量>         默认 20
  --top-p <值>           默认 0.95
  --seed <值>            默认 42
  --context <数量>       GPU 上一个对话最多的位置数，默认 4096
  --stats                非交互模式下也在标准错误输出每轮的统计
  -h, --help             显示帮助

交互命令:
  /reset          清空对话          /think on|off   切换思考模式
  /stats on|off   每轮后的统计      /system <文本>  换系统提示并清空对话
  /help           显示命令          /exit           退出（也可以按 Ctrl-D）
  行末加 \\ 换行继续输入；生成时按 Ctrl-C 停止。";

struct Cli {
    engine: EngineOptions,
    generation: GenerationOptions,
    prompts: Vec<String>,
    system: Option<String>,
    threads: Option<usize>,
    stats: bool,
}

fn parse(arguments: Vec<String>) -> Result<Option<Cli>, String> {
    let mut model = None;
    let mut engine = EngineOptions::default();
    let mut generation = GenerationOptions::default();
    let (mut prompts, mut system, mut threads, mut stats) = (Vec::new(), None, None, false);
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} 缺少参数值"))
        };
        fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
            text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
        }
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--tokenizer" => engine.tokenizer = Some(PathBuf::from(value()?)),
            "--gpu" => engine.device = Device::Gpu,
            "--threads" => threads = Some(number(value()?, "--threads")?),
            "--prompt" => prompts.push(value()?),
            "--system" => system = Some(value()?),
            "--think" => generation.thinking = true,
            "--decode" => generation.max_new_tokens = number(value()?, "--decode")?,
            "--temperature" => generation.sampling.temperature = number(value()?, "--temperature")?,
            "--top-k" => generation.sampling.top_k = number(value()?, "--top-k")?,
            "--top-p" => generation.sampling.top_p = number(value()?, "--top-p")?,
            "--seed" => generation.seed = number(value()?, "--seed")?,
            "--context" => engine.gpu_context = number(value()?, "--context")?,
            "--stats" => stats = true,
            other => return Err(format!("未知参数：{other}（--help 查看用法）")),
        }
    }
    engine.model = model.unwrap_or_else(|| default_model(engine.device));
    if threads == Some(0) {
        return Err("--threads 必须大于 0".into());
    }
    Ok(Some(Cli {
        engine,
        generation,
        prompts,
        system,
        threads,
        stats,
    }))
}

/// 终端上的颜色；输出不是终端时为空。
struct Style {
    dim: &'static str,
    user: &'static str,
    assistant: &'static str,
    error: &'static str,
    reset: &'static str,
}

impl Style {
    fn new(color: bool) -> Self {
        if color {
            Self {
                dim: "\x1b[2m",
                user: "\x1b[1;36m",
                assistant: "\x1b[1;32m",
                error: "\x1b[31m",
                reset: "\x1b[0m",
            }
        } else {
            Self {
                dim: "",
                user: "",
                assistant: "",
                error: "",
                reset: "",
            }
        }
    }
}

fn summary(turn: &Turn) -> String {
    let stats = &turn.stats;
    let mut parts = vec![format!("{} 个 token", stats.generated_tokens)];
    if let Some(rate) = stats.decode_rate() {
        parts.push(format!("{rate:.1} tokens/s"));
    }
    parts.push(format!(
        "首个 token {:.2} s（prefill {} 个）",
        stats.first_token.as_secs_f64(),
        stats.prompt_tokens
    ));
    match turn.finish {
        Finish::Done => {}
        Finish::Length => parts.push("达到长度上限".into()),
        Finish::Stopped => parts.push("已停止".into()),
    }
    parts.join(" · ")
}

/// 生成一轮：回答写到 `out`，思考写到 `thinking_out`（交互模式下两者都是终端）。
fn reply(
    conversation: &mut Conversation<'_>,
    prompt: &str,
    options: &GenerationOptions,
    out: &mut dyn Write,
    thinking_out: &mut dyn Write,
    style: &Style,
) -> Result<Turn, ChatError> {
    STOP.store(false, Ordering::SeqCst);
    GENERATING.store(true, Ordering::SeqCst);
    let mut in_thinking = false;
    let mut wrote_thinking = false;
    let result = conversation.send(prompt, options, |delta: Delta<'_>| {
        if !delta.text.is_empty() {
            if delta.thinking {
                if !in_thinking {
                    let _ = write!(thinking_out, "{}", style.dim);
                    in_thinking = true;
                }
                let _ = write!(thinking_out, "{}", delta.text);
                let _ = thinking_out.flush();
                wrote_thinking = true;
            } else {
                if in_thinking {
                    let _ = write!(thinking_out, "{}", style.reset);
                    in_thinking = false;
                }
                if wrote_thinking {
                    let _ = writeln!(thinking_out);
                    let _ = thinking_out.flush();
                    wrote_thinking = false;
                }
                let _ = write!(out, "{}", delta.text);
                let _ = out.flush();
            }
        }
        !STOP.load(Ordering::SeqCst)
    });
    GENERATING.store(false, Ordering::SeqCst);
    if in_thinking {
        let _ = write!(thinking_out, "{}", style.reset);
    }
    result.cloned()
}

fn run(cli: Cli) -> Result<(), String> {
    if let Some(threads) = cli.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有其他线程。
        unsafe { std::env::set_var("NNCOSS_THREADS", threads.to_string()) };
    }
    ctrlc::set_handler(|| {
        if GENERATING.load(Ordering::SeqCst) {
            STOP.store(true, Ordering::SeqCst);
        } else {
            eprintln!("\x1b[0m");
            std::process::exit(130);
        }
    })
    .map_err(|error| format!("无法设置 Ctrl-C 的处理：{error}"))?;

    let interactive = cli.prompts.is_empty() && io::stdin().is_terminal();
    let style = Style::new(interactive && io::stdout().is_terminal());
    let note = Style::new(io::stderr().is_terminal());
    eprintln!(
        "{}正在加载 {} …{}",
        note.dim,
        cli.engine.model.display(),
        note.reset
    );
    let started = Instant::now();
    let engine = Engine::load(&cli.engine)?;
    eprintln!(
        "{}已加载 {}（{:.1} s）{}",
        note.dim,
        engine.description(),
        started.elapsed().as_secs_f64(),
        note.reset
    );
    let mut conversation = engine
        .conversation(cli.system.as_deref())
        .map_err(|error| error.to_string())?;
    if interactive {
        return interactive_loop(&mut conversation, cli.generation, &style);
    }
    let prompts = if cli.prompts.is_empty() {
        let mut text = String::new();
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("读取标准输入失败：{error}"))?;
        vec![text]
    } else {
        cli.prompts
    };
    let (mut stdout, mut stderr) = (io::stdout(), io::stderr());
    for prompt in prompts {
        let prompt = prompt.trim();
        if prompt.is_empty() {
            continue;
        }
        let turn = reply(
            &mut conversation,
            prompt,
            &cli.generation,
            &mut stdout,
            &mut stderr,
            &note,
        )
        .map_err(|error| error.to_string())?;
        println!();
        if cli.stats {
            eprintln!("{}（{}）{}", note.dim, summary(&turn), note.reset);
        }
        if turn.finish == Finish::Stopped {
            break;
        }
    }
    Ok(())
}

/// 读一条消息：行末的反斜杠表示接着下一行。None 表示输入结束（Ctrl-D）。
fn read_message(style: &Style) -> Option<String> {
    let stdin = io::stdin();
    let mut message = String::new();
    let mut first = true;
    loop {
        if first {
            print!("\n{}你>{} ", style.user, style.reset);
        } else {
            print!("{}…{} ", style.dim, style.reset);
        }
        let _ = io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => return (!message.is_empty()).then_some(message),
            Ok(_) => {}
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if let Some(continued) = line.strip_suffix('\\') {
            message.push_str(continued);
            message.push('\n');
            first = false;
            continue;
        }
        message.push_str(line);
        return Some(message);
    }
}

fn interactive_loop(
    conversation: &mut Conversation<'_>,
    mut options: GenerationOptions,
    style: &Style,
) -> Result<(), String> {
    let mut show_stats = true;
    println!(
        "输入消息后回车发送；/help 查看命令，生成时按 Ctrl-C 停止，Ctrl-D 退出。{}",
        if options.thinking {
            "（思考模式）"
        } else {
            ""
        }
    );
    while let Some(message) = read_message(style) {
        let message = message.trim();
        if message.is_empty() {
            continue;
        }
        if let Some(command) = message.strip_prefix('/') {
            let (name, argument) = command
                .split_once(char::is_whitespace)
                .map(|(name, rest)| (name, rest.trim()))
                .unwrap_or((command, ""));
            match (name, argument) {
                ("exit" | "quit", _) => break,
                ("help", _) => println!("{}", USAGE.split("交互命令:").nth(1).unwrap_or("")),
                ("reset" | "clear", _) => match conversation.reset() {
                    Ok(()) => println!("{}已清空对话。{}", style.dim, style.reset),
                    Err(error) => println!("{}{error}{}", style.error, style.reset),
                },
                ("think", "on" | "") => {
                    options.thinking = true;
                    println!("{}思考模式：开{}", style.dim, style.reset);
                }
                ("think", "off") => {
                    options.thinking = false;
                    println!("{}思考模式：关{}", style.dim, style.reset);
                }
                ("stats", "on" | "") => show_stats = true,
                ("stats", "off") => show_stats = false,
                ("system", text) => {
                    let system = (!text.is_empty()).then_some(text);
                    match conversation.set_system(system) {
                        Ok(()) => println!(
                            "{}系统提示已{}，对话已清空。{}",
                            style.dim,
                            if system.is_some() { "更换" } else { "去掉" },
                            style.reset
                        ),
                        Err(error) => println!("{}{error}{}", style.error, style.reset),
                    }
                }
                _ => println!(
                    "{}未知命令 /{name}；/help 查看命令{}",
                    style.error, style.reset
                ),
            }
            continue;
        }
        print!("{}助手>{} ", style.assistant, style.reset);
        let _ = io::stdout().flush();
        let (mut stdout, mut thinking) = (io::stdout(), io::stdout());
        match reply(
            conversation,
            message,
            &options,
            &mut stdout,
            &mut thinking,
            style,
        ) {
            Ok(turn) => {
                println!();
                if show_stats {
                    let (used, capacity) = conversation.context();
                    println!(
                        "{}（{} · 上下文 {used}/{capacity}）{}",
                        style.dim,
                        summary(&turn),
                        style.reset
                    );
                }
            }
            Err(error) => println!("\n{}{error}{}", style.error, style.reset),
        }
    }
    println!();
    Ok(())
}

fn main() -> ExitCode {
    let cli = match parse(std::env::args().skip(1).collect()) {
        Ok(Some(cli)) => cli,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss-chat：{error}");
            return ExitCode::from(2);
        }
    };
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss-chat：{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn options_parse_and_reject_bad_values() {
        let cli = parse(args(&[
            "--model",
            "m.nncossllm",
            "--gpu",
            "--prompt",
            "一",
            "--prompt",
            "二",
            "--think",
            "--decode",
            "16",
            "--temperature",
            "0",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(cli.engine.model, PathBuf::from("m.nncossllm"));
        assert_eq!(cli.engine.device, Device::Gpu);
        assert_eq!(cli.prompts, ["一", "二"]);
        assert!(cli.generation.thinking);
        assert_eq!(cli.generation.max_new_tokens, 16);
        assert_eq!(cli.generation.sampling.temperature, 0.0);
        assert!(parse(args(&["--help"])).unwrap().is_none());
        assert!(parse(args(&["--decode", "x"])).is_err());
        assert!(parse(args(&["--decode"])).is_err());
        assert!(parse(args(&["--threads", "0"])).is_err());
        assert!(parse(args(&["--bogus"])).is_err());
    }
}
