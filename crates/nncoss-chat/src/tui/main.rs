//! nncoss-tui：全屏的终端对话界面。
//!
//! 上方是对话（流式显示，思考过程可展开），下方是多行输入框；模型在后台线程中运行，生成时
//! 界面照常响应，Esc 停止。命令行与脚本中使用见 nncoss-chat。

mod app;
mod editor;
mod text;
mod worker;

use std::io::{self, IsTerminal};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use nncoss_chat::options::{COMMON_OPTIONS, parse};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, DisableBracketedPaste, EnableBracketedPaste, Event};
use ratatui::crossterm::execute;

use crate::app::App;
use crate::worker::Event as WorkerEvent;

fn usage() -> String {
    format!(
        "用法: nncoss-tui [选项]\n\n全屏的终端对话界面；按 F1 查看按键。\n\n选项:\n{COMMON_OPTIONS}"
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
        // 生成时也定期重绘，更新速度。
        if dirty || (app.generating() && last_draw.elapsed() > Duration::from_millis(250)) {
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

fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1).collect(), false) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{}", usage());
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss-tui：{error}");
            return ExitCode::from(2);
        }
    };
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        eprintln!("nncoss-tui：需要在终端中运行；在脚本或管道中请用 nncoss-chat");
        return ExitCode::from(2);
    }
    if let Some(threads) = args.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有其他线程。
        unsafe { std::env::set_var("NNCOSS_THREADS", threads.to_string()) };
    }
    let stop = Arc::new(AtomicBool::new(false));
    let (commands, events) = worker::spawn(args.engine, args.system, Arc::clone(&stop));
    let mut app = App::new(args.generation, commands, Arc::clone(&stop));
    let mut terminal = ratatui::init();
    let _ = execute!(io::stdout(), EnableBracketedPaste);
    let result = run(&mut terminal, &mut app, &events);
    let _ = execute!(io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    // 退出时可能还在生成：先停下来，后台线程随进程结束。
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss-tui：{error}");
            ExitCode::FAILURE
        }
    }
}
