//! 命令行对话（`nncoss-chat`，也是 `nncoss chat`）。
//!
//! 交互模式用 rustyline 编辑输入：方向键移动与翻历史，Tab 补全命令与模型名，历史存在
//! `tmp/nncoss-chat-history.txt`。回复流式输出；`--prompt` 或从管道读入时只回答后退出，
//! 标准输出只有回答（思考、工具调用与统计写到标准错误）。生成时 Ctrl-C 停止。
//! `/tools on`（或 `--tools`）后模型可以调用工具，调用与结果显示在回答之间。

use std::borrow::Cow;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nncoss_knowledge::KnowledgeBase;

use rustyline::completion::{Completer, FilenameCompleter, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{Context, Editor, Helper};

use serde_json::json;

use crate::commands::{self, Command, HELP};
use crate::options::{Args, COMMON_OPTIONS, Prompt, parse};
use crate::search::{Grounding, Searcher};
use crate::speech::{Heard, Listener, Narration, audio_path};
use crate::tools::{self, Agent, Event, ToolCall, Toolbox};
use crate::workbench::{MODEL_ROOT, ModelInfo, Workbench};
use crate::{ChatError, Conversation, ConversationSnapshot, Finish, GenerationOptions, Turn};

/// 正在生成时 Ctrl-C 只停止生成；交互空闲时交由 rustyline 正常返回以执行全部析构函数。
static GENERATING: AtomicBool = AtomicBool::new(false);
static INTERACTIVE: AtomicBool = AtomicBool::new(false);
static STOP: AtomicBool = AtomicBool::new(false);

const HISTORY: &str = "tmp/nncoss-chat-history.txt";

fn usage() -> String {
    format!(
        "用法: nncoss chat [选项]（或 nncoss-chat）\n\n\
         不给 --prompt 时进入交互对话；标准输入不是终端时，把读到的全部内容作为一条消息回答后退出。\n\
         --model 可以是文件路径，也可以是 model/ 下的模型名（nncoss models 列出）。\n\n\
         选项:\n{COMMON_OPTIONS}\n\
         \x20 --prompt <文本>        回答后退出；可给多次，依次作为同一个对话的多轮\n\
         \x20 --listen <音频文件>   同 --prompt，内容为识别出的语音（model/ 下的 Qwen3-ASR），\n\
         \x20                        可以与 --prompt 交替给出\n\
         \x20 --stats                非交互模式下也在标准错误输出每轮的统计\n\n\
         交互命令:\n{HELP}\n\
         \x20 行末加 \\ 换行继续输入；Tab 补全命令与模型名；生成时 Ctrl-C 停止。"
    )
}

/// 终端上的颜色；输出不是终端时为空。
struct Style {
    dim: &'static str,
    user: &'static str,
    assistant: &'static str,
    tool: &'static str,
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
                tool: "\x1b[33m",
                error: "\x1b[31m",
                reset: "\x1b[0m",
            }
        } else {
            Self {
                dim: "",
                user: "",
                assistant: "",
                tool: "",
                error: "",
                reset: "",
            }
        }
    }
}

fn summary(turn: &Turn) -> String {
    turn.summary(true)
}

/// 模型列表，当前的模型前加 *。
pub fn model_table(models: &[ModelInfo], current: Option<&Path>) -> String {
    if models.is_empty() {
        return format!("{MODEL_ROOT}/ 下没有对话模型（.nncoss，下载与生成见 docs/models.md）");
    }
    let width = models
        .iter()
        .map(|model| model.name.chars().count())
        .max()
        .unwrap_or(0);
    models
        .iter()
        .map(|model| {
            let mark = if Some(model.path.as_path()) == current {
                "*"
            } else {
                " "
            };
            let padding = " ".repeat(width - model.name.chars().count());
            format!("{mark} {}{padding}  {}", model.name, model.summary())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// 这一轮做什么：发送新消息（可带参考资料），或重新生成上一轮。
enum Action<'a> {
    Send(&'a str, Grounding),
    Retry,
}

/// 联网搜索；失败时说明原因，这一轮不带资料回答。
fn ground(searcher: &Searcher, query: &str, note: &Style) -> Grounding {
    eprintln!("{}正在联网搜索：{query} …{}", note.dim, note.reset);
    match searcher.ground(query) {
        Ok(grounding) => {
            eprintln!(
                "{}找到 {} 条资料。{}",
                note.dim,
                grounding.sources.len(),
                note.reset
            );
            grounding
        }
        Err(error) => {
            eprintln!("{}{error}；这一轮不带资料回答。{}", note.error, note.reset);
            Grounding::default()
        }
    }
}

/// 这一轮的来源（编号与回答中的 [1]、[2] 对应）。
fn sources(turn: &Turn) -> Option<String> {
    let sources = &turn.grounding.sources;
    (!sources.is_empty()).then(|| {
        let lines: Vec<String> = sources
            .iter()
            .enumerate()
            .map(|(index, source)| format!("[{}] {}  {}", index + 1, source.title, source.url))
            .collect();
        format!("来源：\n{}", lines.join("\n"))
    })
}

/// 执行工具需要的东西。
struct Tools<'a> {
    toolbox: &'a Toolbox,
    workbench: &'a mut Workbench,
    searcher: &'a Searcher,
}

/// 生成一轮：回答写到 `out`，思考与工具调用写到 `side`（交互模式下两者都是终端）。
#[allow(clippy::too_many_arguments)]
fn reply(
    conversation: &mut Conversation,
    action: Action<'_>,
    options: &GenerationOptions,
    tools: Tools<'_>,
    out: &mut dyn Write,
    side: &mut dyn Write,
    style: &Style,
) -> Result<Turn, ChatError> {
    STOP.store(false, Ordering::SeqCst);
    GENERATING.store(true, Ordering::SeqCst);
    let mut in_thinking = false;
    let mut wrote_thinking = false;
    // 当前行已经有文字（写工具调用之前先换行）。
    let mut mid_line = false;
    // 工具输出写到了行中间。
    let mut output_line = false;
    let on_event = |event: Event<'_>| {
        match event {
            Event::Delta(delta) if delta.call || delta.text.is_empty() => {}
            Event::Delta(delta) => {
                if delta.thinking {
                    if !in_thinking {
                        let _ = write!(side, "{}", style.dim);
                        in_thinking = true;
                    }
                    let _ = write!(side, "{}", delta.text);
                    let _ = side.flush();
                    wrote_thinking = true;
                } else {
                    if in_thinking {
                        let _ = write!(side, "{}", style.reset);
                        in_thinking = false;
                    }
                    if wrote_thinking {
                        let _ = writeln!(side);
                        let _ = side.flush();
                        wrote_thinking = false;
                    }
                    let _ = write!(out, "{}", delta.text);
                    let _ = out.flush();
                }
                mid_line = !delta.text.ends_with('\n');
            }
            Event::Call(call) => {
                if in_thinking {
                    let _ = write!(side, "{}", style.reset);
                    in_thinking = false;
                }
                if mid_line || wrote_thinking {
                    let _ = writeln!(side);
                    wrote_thinking = false;
                }
                let _ = writeln!(side, "{}⚙ {}{}", style.tool, call.summary(), style.reset);
                let _ = side.flush();
                mid_line = false;
                output_line = false;
            }
            Event::Output(text) if !text.is_empty() => {
                if !output_line {
                    let _ = write!(side, "{}  │ ", style.dim);
                    output_line = true;
                }
                let _ = write!(
                    side,
                    "{}{}",
                    style.dim,
                    text.replace('\n', &format!("\n{}  │ ", style.dim))
                );
                let _ = side.flush();
            }
            Event::Output(_) => {}
            Event::Result(_, result) => {
                if output_line {
                    let _ = writeln!(side, "{}", style.reset);
                }
                match result {
                    Ok(text) if !output_line => {
                        for line in text.lines().filter(|line| !line.trim().is_empty()).take(3) {
                            let _ = writeln!(
                                side,
                                "{}  → {}{}",
                                style.dim,
                                tools::truncate(line.trim(), 100),
                                style.reset
                            );
                        }
                    }
                    Ok(_) => {}
                    Err(error) => {
                        let _ = writeln!(side, "{}  ✗ {error}{}", style.error, style.reset);
                    }
                }
                let _ = side.flush();
                output_line = false;
                mid_line = false;
            }
        }
        !STOP.load(Ordering::SeqCst)
    };
    let mut agent = Agent::new(
        tools.toolbox,
        tools.workbench,
        tools.searcher,
        *options,
        on_event,
    );
    let result = match action {
        Action::Send(prompt, grounding) => conversation
            .send_with(prompt, grounding, options, &mut agent)
            .cloned(),
        Action::Retry => conversation.retry_with(options, &mut agent).cloned(),
    };
    GENERATING.store(false, Ordering::SeqCst);
    let _ = write!(side, "{}", style.reset);
    result
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let args = match parse(arguments, true) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{}", usage());
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss chat：{error}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss chat：{error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<(), String> {
    if let Some(threads) = args.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有其他线程。
        let _ = nncoss_core::pool::set_threads(threads);
    }
    let interactive = args.prompts.is_empty() && io::stdin().is_terminal();
    INTERACTIVE.store(interactive, Ordering::SeqCst);
    ctrlc::set_handler(|| {
        if GENERATING.load(Ordering::SeqCst) {
            STOP.store(true, Ordering::SeqCst);
        } else if !INTERACTIVE.load(Ordering::SeqCst) {
            eprintln!("\x1b[0m");
            std::process::exit(130);
        }
    })
    .map_err(|error| format!("无法设置 Ctrl-C 的处理：{error}"))?;

    let style = Style::new(interactive && io::stdout().is_terminal());
    let note = Style::new(io::stderr().is_terminal());
    let device_options = args.engine.device_options();
    let mut workbench = Workbench::new(MODEL_ROOT, args.engine.clone());
    let model = workbench.resolve(&args.engine.model)?;
    eprintln!("{}正在加载 {} …{}", note.dim, model.display(), note.reset);
    let started = Instant::now();
    let engine = workbench.load(&model)?;
    eprintln!(
        "{}已加载 {}（{:.1} s）{}",
        note.dim,
        engine.description(),
        started.elapsed().as_secs_f64(),
        note.reset
    );
    let mut conversation = engine
        .conversation(args.system.as_deref())
        .map_err(|error| error.to_string())?;
    let knowledge = match &args.knowledge {
        Some(dir) => {
            let base = KnowledgeBase::open(dir)?;
            eprintln!(
                "{}已挂载知识库 {}（{} 条资料、{} 条笔记）{}",
                note.dim,
                dir.display(),
                base.passages().len(),
                base.notes().len(),
                note.reset
            );
            Some(Arc::new(base))
        }
        None => None,
    };
    let toolbox = Toolbox::with_knowledge(&workbench, knowledge.clone());
    let mut narration = Narration::on_device(device_options);
    if args.speak {
        let notice = narration.enable()?;
        eprintln!("{}{notice}{}", note.dim, note.reset);
    }
    if args.tools || knowledge.is_some() {
        conversation
            .set_tools(Some(&toolbox))
            .map_err(|error| error.to_string())?;
    }
    if let Some(resume_path) = &args.resume {
        let snapshot = ConversationSnapshot::load(resume_path)?;
        let turns = snapshot.turns.len();
        conversation
            .restore_snapshot(snapshot)
            .map_err(|error| error.to_string())?;
        eprintln!(
            "{}已从 {} 恢复对话（{turns} 轮）{}",
            note.dim,
            resume_path.display(),
            note.reset
        );
    }
    if interactive {
        return Interactive {
            workbench,
            conversation,
            options: args.generation,
            style,
            show_stats: true,
            search: args.search,
            searcher: Searcher::new(),
            knowledge,
            toolbox,
            narration,
            listener: Listener::on_device(device_options),
        }
        .run();
    }
    let prompts = if args.prompts.is_empty() {
        let mut text = String::new();
        io::stdin()
            .read_to_string(&mut text)
            .map_err(|error| format!("读取标准输入失败：{error}"))?;
        vec![Prompt::Text(text)]
    } else {
        args.prompts
    };
    let (mut stdout, mut stderr) = (io::stdout(), io::stderr());
    let searcher = Searcher::new();
    let mut listener = Listener::on_device(device_options);
    for prompt in prompts {
        let prompt = match prompt {
            Prompt::Text(text) => text,
            Prompt::Audio(path) => {
                let heard = listen(&mut listener, &path, &note)?;
                eprintln!("{}（语音）{}{}", note.dim, heard.text, note.reset);
                heard.text
            }
        };
        let prompt = prompt.trim();
        if prompt.is_empty() {
            continue;
        }
        let grounding = if args.search {
            ground(&searcher, prompt, &note)
        } else {
            Grounding::default()
        };
        let tools = Tools {
            toolbox: &toolbox,
            workbench: &mut workbench,
            searcher: &searcher,
        };
        let turn = reply(
            &mut conversation,
            Action::Send(prompt, grounding),
            &args.generation,
            tools,
            &mut stdout,
            &mut stderr,
            &note,
        )
        .map_err(|error| error.to_string())?;
        println!();
        if let Some(sources) = sources(&turn) {
            eprintln!("{}{sources}{}", note.dim, note.reset);
        }
        if args.stats {
            eprintln!("{}（{}）{}", note.dim, summary(&turn), note.reset);
        }
        if narration.is_enabled() {
            narration.reply(&turn.reply);
            narration.wait();
            if let Some(error) = narration.take_error() {
                eprintln!("{}朗读出错：{error}{}", note.error, note.reset);
            }
        }
        if turn.finish == Finish::Stopped {
            break;
        }
    }
    Ok(())
}

/// Tab 补全：命令名，以及 /model 后的模型名。
struct ChatHelper {
    models: Vec<String>,
    /// `/listen` 之后补全文件名。
    files: FilenameCompleter,
    /// 提示符的颜色（不是终端时为空）。
    prompt_color: &'static str,
}

const COMMAND_NAMES: &[&str] = &[
    "/models", "/model ", "/ask ", "/retry", "/reset", "/think", "/search", "/tools", "/system ",
    "/set ", "/save", "/load ", "/speak", "/listen ", "/info", "/stats", "/help", "/exit",
];

impl Completer for ChatHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        position: usize,
        context: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let before = &line[..position];
        if before.starts_with("/listen ") || before.starts_with("/load ") {
            return self.files.complete(line, position, context);
        }
        let pair = |text: &str| Pair {
            display: text.trim_end().to_string(),
            replacement: text.to_string(),
        };
        for command in ["/model ", "/ask "] {
            let Some(name) = before.strip_prefix(command) else {
                continue;
            };
            if name.contains(char::is_whitespace) {
                break;
            }
            let lower = name.to_lowercase();
            let suffix = if command == "/ask " { " " } else { "" };
            let found = self
                .models
                .iter()
                .filter(|model| model.to_lowercase().starts_with(&lower))
                .map(|model| pair(&format!("{model}{suffix}")))
                .collect();
            return Ok((command.len(), found));
        }
        if before.starts_with('/') && !before.contains(' ') {
            let found = COMMAND_NAMES
                .iter()
                .filter(|command| command.starts_with(before))
                .map(|command| pair(command))
                .collect();
            return Ok((0, found));
        }
        Ok((position, Vec::new()))
    }
}

impl Hinter for ChatHelper {
    type Hint = String;
}

impl Highlighter for ChatHelper {
    fn highlight<'l>(&self, line: &'l str, _position: usize) -> Cow<'l, str> {
        Cow::Borrowed(line)
    }

    fn highlight_prompt<'b, 's: 'b, 'p: 'b>(
        &'s self,
        prompt: &'p str,
        _default: bool,
    ) -> Cow<'b, str> {
        if self.prompt_color.is_empty() {
            Cow::Borrowed(prompt)
        } else {
            Cow::Owned(format!("{}{prompt}\x1b[0m", self.prompt_color))
        }
    }
}

impl Validator for ChatHelper {}

impl Helper for ChatHelper {}

struct Interactive {
    workbench: Workbench,
    conversation: Conversation,
    options: GenerationOptions,
    style: Style,
    show_stats: bool,
    search: bool,
    searcher: Searcher,
    knowledge: Option<Arc<KnowledgeBase>>,
    toolbox: Toolbox,
    narration: Narration,
    listener: Listener,
}

/// 识别音频文件（第一次时先加载识别模型）；识别时 Ctrl-C 停止。
fn listen(listener: &mut Listener, path: &Path, style: &Style) -> Result<Heard, String> {
    if !listener.is_loaded() {
        eprintln!("{}正在加载语音识别模型 …{}", style.dim, style.reset);
        listener.load()?;
    }
    STOP.store(false, Ordering::SeqCst);
    GENERATING.store(true, Ordering::SeqCst);
    let started = Instant::now();
    let result = listener.transcribe(path, &STOP);
    GENERATING.store(false, Ordering::SeqCst);
    if let Ok(heard) = &result {
        eprintln!(
            "{}已识别 {}（{:.1} s 音频{}，用时 {:.1} s）{}",
            style.dim,
            path.display(),
            heard.seconds,
            if heard.language.is_empty() {
                String::new()
            } else {
                format!("，{}", heard.language)
            },
            started.elapsed().as_secs_f64(),
            style.reset
        );
    }
    result
}

impl Interactive {
    fn run(mut self) -> Result<(), String> {
        let mut editor: Editor<ChatHelper, DefaultHistory> =
            Editor::new().map_err(|error| format!("无法初始化输入：{error}"))?;
        editor.set_helper(Some(ChatHelper {
            models: self
                .workbench
                .models()
                .iter()
                .map(|model| model.name.clone())
                .collect(),
            files: FilenameCompleter::new(),
            prompt_color: self.style.user,
        }));
        let _ = editor.load_history(HISTORY);
        println!(
            "{}输入消息后回车发送；/help 查看命令，Tab 补全，生成时 Ctrl-C 停止，Ctrl-D 退出。{}",
            self.style.dim, self.style.reset
        );
        let mut interrupted = false;
        loop {
            if let Some(error) = self.narration.take_error() {
                self.error(&format!("朗读出错：{error}"));
            }
            let message = match self.read_message(&mut editor) {
                Ok(message) => message,
                Err(ReadlineError::Interrupted) => {
                    if interrupted {
                        break;
                    }
                    interrupted = true;
                    println!(
                        "{}（再按一次 Ctrl-C 退出）{}",
                        self.style.dim, self.style.reset
                    );
                    continue;
                }
                Err(_) => break,
            };
            interrupted = false;
            let message = message.trim();
            if message.is_empty() {
                continue;
            }
            let _ = editor.add_history_entry(message);
            match commands::parse(message) {
                Some(Ok(Command::Exit)) => break,
                Some(Ok(command)) => {
                    let rescanned = matches!(command, Command::Models);
                    self.command(command);
                    if rescanned && let Some(helper) = editor.helper_mut() {
                        helper.models = self
                            .workbench
                            .models()
                            .iter()
                            .map(|model| model.name.clone())
                            .collect();
                    }
                }
                Some(Err(error)) => self.error(&error),
                None => {
                    let grounding = if self.search {
                        ground(&self.searcher, message, &self.style)
                    } else {
                        Grounding::default()
                    };
                    self.turn(Action::Send(message, grounding))
                }
            }
        }
        if Path::new("tmp").is_dir() {
            let _ = editor.save_history(HISTORY);
        }
        println!();
        Ok(())
    }

    /// 读一条消息：行末的反斜杠表示接着下一行。
    fn read_message(
        &self,
        editor: &mut Editor<ChatHelper, DefaultHistory>,
    ) -> Result<String, ReadlineError> {
        println!();
        let mut message = editor.readline("你> ")?;
        while let Some(continued) = message.strip_suffix('\\') {
            message = format!("{continued}\n{}", editor.readline("…  ")?);
        }
        Ok(message)
    }

    fn notice(&self, text: &str) {
        println!("{}{text}{}", self.style.dim, self.style.reset);
    }

    fn error(&self, text: &str) {
        println!("{}{text}{}", self.style.error, self.style.reset);
    }

    fn turn(&mut self, action: Action<'_>) {
        self.narration.interrupt();
        print!("{}助手>{} ", self.style.assistant, self.style.reset);
        let _ = io::stdout().flush();
        let (mut stdout, mut thinking) = (io::stdout(), io::stdout());
        let tools = Tools {
            toolbox: &self.toolbox,
            workbench: &mut self.workbench,
            searcher: &self.searcher,
        };
        match reply(
            &mut self.conversation,
            action,
            &self.options,
            tools,
            &mut stdout,
            &mut thinking,
            &self.style,
        ) {
            Ok(turn) => {
                println!();
                self.narration.reply(&turn.reply);
                if let Some(sources) = sources(&turn) {
                    self.notice(&sources);
                }
                if self.show_stats {
                    let (used, capacity) = self.conversation.context();
                    self.notice(&format!(
                        "（{} · 上下文 {used}/{capacity}）",
                        summary(&turn)
                    ));
                }
            }
            Err(error) => {
                println!();
                self.error(&error.to_string());
            }
        }
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::Exit => {}
            Command::Help => println!("{HELP}"),
            Command::Reset => match self.conversation.reset() {
                Ok(()) => self.notice("已清空对话。"),
                Err(error) => self.error(&error.to_string()),
            },
            Command::Retry => self.turn(Action::Retry),
            Command::Info => {
                let (used, capacity) = self.conversation.context();
                self.notice(&format!(
                    "模型：{}\n上下文：{used}/{capacity}，{} 轮\n设置：{} · 联网 {} · 工具 {} · {}{}",
                    self.conversation.engine().description(),
                    self.conversation.turns().len(),
                    commands::settings(&self.options),
                    if self.search { "开" } else { "关" },
                    if self.conversation.tools_enabled() {
                        "开"
                    } else {
                        "关"
                    },
                    self.narration.status(),
                    self.conversation
                        .system()
                        .map(|system| format!("\n系统提示：{system}"))
                        .unwrap_or_default()
                ));
            }
            Command::Think(state) => {
                self.options.thinking = state.unwrap_or(!self.options.thinking);
                self.notice(if self.options.thinking {
                    "思考模式：开"
                } else {
                    "思考模式：关"
                });
            }
            Command::Stats(state) => self.show_stats = state.unwrap_or(!self.show_stats),
            Command::Search(state) => {
                self.search = state.unwrap_or(!self.search);
                self.notice(if self.search {
                    "联网搜索：开（提问前先用搜索引擎找资料）"
                } else {
                    "联网搜索：关"
                });
            }
            Command::Tools(state) => self.tools(state),
            Command::Ask(model, question) => self.ask(&model, &question),
            Command::System(system) => match self.conversation.set_system(system.as_deref()) {
                Ok(()) => self.notice(if system.is_some() {
                    "已更换系统提示，对话已清空。"
                } else {
                    "已去掉系统提示，对话已清空。"
                }),
                Err(error) => self.error(&error.to_string()),
            },
            Command::Models => {
                self.workbench.rescan();
                let current = self.conversation.engine().model_path().to_path_buf();
                println!(
                    "{}",
                    model_table(self.workbench.models(), Some(current.as_path()))
                );
                self.notice("/model <名字> 换模型（可以只写名字的一部分），对话接着用。");
            }
            Command::Model(query) => self.switch(&query),
            Command::Save(file) => {
                match commands::save_conversation(&self.conversation, file.as_deref()) {
                    Ok(path) => self.notice(&format!("已保存到 {}", path.display())),
                    Err(error) => self.error(&error),
                }
            }
            Command::Load(file) => {
                let path = audio_path(&file);
                match ConversationSnapshot::load(&path).and_then(|snapshot| {
                    let count = snapshot.turns.len();
                    self.conversation
                        .restore_snapshot(snapshot)
                        .map(|()| count)
                        .map_err(|error| error.to_string())
                }) {
                    Ok(count) => {
                        self.notice(&format!("已从 {} 恢复对话（{count} 轮）。", path.display()))
                    }
                    Err(error) => self.error(&error),
                }
            }
            Command::Speak(setting) => match self.narration.command(setting) {
                Ok(notice) => self.notice(&notice),
                Err(error) => self.error(&error),
            },
            Command::Listen(argument) => self.listen(&argument),
            Command::Train(argument) => {
                let model = self
                    .conversation
                    .engine()
                    .model_path()
                    .display()
                    .to_string();
                self.notice(&commands::train_summary(Some(&model), argument.as_deref()));
            }
            Command::Set(None) => self.notice(&commands::settings(&self.options)),
            Command::Set(Some((key, value))) => {
                match commands::set(&mut self.options, &key, &value) {
                    Ok(settings) => self.notice(&settings),
                    Err(error) => self.error(&error),
                }
            }
        }
    }

    /// `/listen <文件>`：识别出的话作为这一轮的消息发出。
    fn listen(&mut self, argument: &str) {
        self.narration.interrupt();
        let heard = match listen(&mut self.listener, &audio_path(argument), &self.style) {
            Ok(heard) => heard,
            Err(error) => return self.error(&error),
        };
        println!("{}你>{} {}", self.style.user, self.style.reset, heard.text);
        let grounding = if self.search {
            ground(&self.searcher, &heard.text, &self.style)
        } else {
            Grounding::default()
        };
        self.turn(Action::Send(&heard.text, grounding));
    }

    fn tools(&mut self, state: Option<bool>) {
        let on = state.unwrap_or(!self.conversation.tools_enabled());
        let result = if on {
            // 模型列表可能变了：按当前的列表重建。
            self.toolbox = Toolbox::with_knowledge(&self.workbench, self.knowledge.clone());
            self.conversation.set_tools(Some(&self.toolbox))
        } else {
            self.conversation.set_tools(None)
        };
        match result {
            Ok(()) if on => self.notice(&format!(
                "工具：开（模型可以调用 {}），对话接着用。",
                self.toolbox.names().join("、")
            )),
            Ok(()) => self.notice("工具：关"),
            Err(error) => self.error(&format!("没有改变工具的设置：{error}")),
        }
    }

    /// 直接问另一个模型；回答流式显示，不进入当前对话。
    fn ask(&mut self, model: &str, question: &str) {
        let style = &self.style;
        STOP.store(false, Ordering::SeqCst);
        GENERATING.store(true, Ordering::SeqCst);
        let mut stdout = io::stdout();
        let on_event = |event: Event<'_>| {
            match event {
                Event::Call(_) => {
                    let _ = write!(stdout, "{}{model}>{} ", style.assistant, style.reset);
                }
                Event::Output(text) => {
                    let _ = write!(stdout, "{text}");
                }
                Event::Result(_, Err(error)) => {
                    let _ = write!(stdout, "\n{}{error}{}", style.error, style.reset);
                }
                _ => {}
            }
            let _ = stdout.flush();
            !STOP.load(Ordering::SeqCst)
        };
        let mut agent = Agent::new(
            &self.toolbox,
            &mut self.workbench,
            &self.searcher,
            self.options,
            on_event,
        );
        let started = Instant::now();
        let call = ToolCall::new("ask_model", json!({"model": model, "prompt": question}));
        let result = crate::Host::call(&mut agent, &call);
        GENERATING.store(false, Ordering::SeqCst);
        println!();
        if result.is_ok() && self.show_stats {
            self.notice(&format!(
                "（{:.1} s · 回答不进入当前对话）",
                started.elapsed().as_secs_f64()
            ));
        }
    }

    fn switch(&mut self, query: &str) {
        let path = match self.workbench.find(query) {
            Ok(path) => path,
            Err(error) => return self.error(&error),
        };
        self.notice(&format!("正在加载 {} …", path.display()));
        let started = Instant::now();
        let engine = match self.workbench.load(&path) {
            Ok(engine) => engine,
            Err(error) => return self.error(&error),
        };
        let description = engine.description();
        match self.conversation.switch_engine(engine) {
            Ok(()) => self.notice(&format!(
                "已换成 {description}（{:.1} s），对话接着用（{} 轮）。",
                started.elapsed().as_secs_f64(),
                self.conversation.turns().len()
            )),
            Err(error) => self.error(&format!("没有换成 {description}：{error}")),
        }
    }
}
