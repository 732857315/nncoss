//! 全屏的终端对话界面（`nncoss-tui`，也是 `nncoss tui`）。
//!
//! 上方是对话（流式显示，思考过程可展开），下方是多行输入框；F2 选模型，换模型后对话接着用。
//! 模型在后台线程中运行，生成时界面照常响应，Esc 停止。命令行与脚本中使用见 [`crate::cli`]。

mod app;
mod editor;
mod text;
mod worker;

use std::io::{self, IsTerminal};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use crate::commands::{HELP, Speak};
use crate::options::{COMMON_OPTIONS, parse};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, DisableBracketedPaste, EnableBracketedPaste, Event};
use ratatui::crossterm::execute;

use app::App;
use worker::Event as WorkerEvent;

const HISTORY: &str = "tmp/nncoss-chat-history.txt";

fn usage() -> String {
    format!(
        "用法: nncoss tui [选项]（或 nncoss-tui）\n\n全屏的终端对话界面；按 F1 查看按键，F2 选模型。\n\
         --model 可以是文件路径，也可以是 model/ 下的模型名（nncoss models 列出）。\n\n\
         选项:\n{COMMON_OPTIONS}\n\n命令（在输入框中输入）:\n{HELP}"
    )
}

fn run(
    terminal: &mut DefaultTerminal,
    app: &mut App,
    events: &Receiver<WorkerEvent>,
) -> io::Result<()> {
    let mut dirty = true;
    let mut last_draw = Instant::now();
    loop {
        while let Ok(event) = events.try_recv() {
            app.handle_event(event);
            dirty = true;
        }
        dirty |= app.poll_speech();
        // 生成与朗读时也定期重绘，更新速度与状态。
        let busy = app.generating() || app.narration.is_active();
        if dirty || (busy && last_draw.elapsed() > Duration::from_millis(250)) {
            terminal.draw(|frame| app.draw(frame))?;
            dirty = false;
            last_draw = Instant::now();
        }
        if app.quit {
            return Ok(());
        }
        if event::poll(Duration::from_millis(30))? {
            match event::read()? {
                Event::Key(key) => app.handle_key(key),
                Event::Paste(text) => app.handle_paste(&text),
                _ => {}
            }
            dirty = true;
        }
    }
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let args = match parse(arguments, false) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{}", usage());
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss tui：{error}");
            return ExitCode::from(2);
        }
    };
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        eprintln!("nncoss tui：需要在终端中运行；在脚本或管道中请用 nncoss chat");
        return ExitCode::from(2);
    }
    if let Some(threads) = args.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有其他线程。
        let _ = nncoss_core::pool::set_threads(threads);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let device_options = args.engine.device_options();
    let (commands, events, worker_handle) = worker::spawn(
        args.engine,
        args.system,
        args.tools,
        args.knowledge,
        args.resume,
        Arc::clone(&stop),
    );
    let mut app = App::with_device(args.generation, device_options, commands, Arc::clone(&stop));
    app.editor.load_history(Path::new(HISTORY));
    app.search = args.search;
    if args.speak {
        app.speak(Speak::Set(true));
    }
    let mut terminal = ratatui::init();
    let _ = execute!(io::stdout(), EnableBracketedPaste);
    let result = run(&mut terminal, &mut app, &events);
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    app.editor.save_history(Path::new(HISTORY));
    // 退出时先发停止信号并释放命令发送端，等待后台线程退出以触发 Browser::drop 关闭无头浏览器。
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(app);
    drop(events);
    let _ = worker_handle.join();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss tui：{error}");
            ExitCode::FAILURE
        }
    }
}
