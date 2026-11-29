//! 界面的状态、按键与绘制。

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

use crate::commands::{self, Command as Slash};
use crate::workbench::ModelInfo;
use crate::{Finish, GenerationOptions, Turn};
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};

use super::editor::Editor;
use super::text::{Markdown, cells, wrap};
use super::worker::{Command, Event};

/// 输入框最多显示的行数（更多时随光标滚动）。
const INPUT_ROWS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    Notice,
    Error,
}

pub struct Message {
    pub role: Role,
    pub text: String,
    pub thinking: String,
    pub stats: Option<String>,
    /// 联网搜索的来源（每条一行）。
    pub sources: Vec<String>,
    pub streaming: bool,
}

impl Message {
    fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            thinking: String::new(),
            stats: None,
            sources: Vec::new(),
            streaming: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Loading,
    Ready,
    Generating {
        started: Instant,
        tokens: usize,
    },
    /// 模型没有加载成功，只能退出。
    Broken,
}

pub struct App {
    pub messages: Vec<Message>,
    pub editor: Editor,
    pub state: State,
    pub options: GenerationOptions,
    /// 每次提问前先联网搜索。
    pub search: bool,
    pub quit: bool,
    description: String,
    /// 当前模型的文件。
    model: String,
    models: Vec<ModelInfo>,
    /// 选模型的列表打开时，选中的那一项。
    picker: Option<usize>,
    show_stats: bool,
    used: usize,
    capacity: usize,
    /// None：跟着最新的内容；Some(行)：固定在这一行开始显示。
    scroll: Option<usize>,
    show_thinking: bool,
    help: bool,
    commands: Sender<Command>,
    stop: Arc<AtomicBool>,
    /// 上一次绘制时对话区的总行数与高度（滚动时用）。
    total: usize,
    height: usize,
}

const HELP: &[(&str, &str)] = &[
    ("Enter", "发送"),
    ("Alt+Enter / Ctrl+J", "换行"),
    ("↑ / ↓", "在输入中上下移动；首行／末行时翻输入历史"),
    ("PgUp / PgDn", "翻看对话（Shift+↑↓ 逐行）"),
    ("Esc / Ctrl+C", "停止生成"),
    ("F2", "选模型（换模型后对话接着用）"),
    ("Ctrl+R", "重新生成上一轮的回复"),
    ("Ctrl+L", "清空对话"),
    ("Ctrl+T", "切换思考模式"),
    ("Ctrl+S", "切换联网搜索"),
    ("Ctrl+O", "展开／收起思考过程"),
    ("Ctrl+U", "删除光标前的内容"),
    ("Ctrl+C / Ctrl+D", "空闲且输入为空时退出"),
    (
        "/model /retry /set /save",
        "也可以输入命令（/help 列出全部）；/exit 退出",
    ),
    ("F1", "显示／关闭本帮助"),
];

impl App {
    pub fn new(
        options: GenerationOptions,
        commands: Sender<Command>,
        stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            messages: Vec::new(),
            editor: Editor::default(),
            state: State::Loading,
            options,
            search: false,
            quit: false,
            description: "正在加载模型…".into(),
            model: String::new(),
            models: Vec::new(),
            picker: None,
            show_stats: true,
            used: 0,
            capacity: 0,
            scroll: None,
            show_thinking: true,
            help: false,
            commands,
            stop,
            total: 0,
            height: 0,
        }
    }

    pub fn generating(&self) -> bool {
        matches!(self.state, State::Generating { .. })
    }

    fn notice(&mut self, text: impl Into<String>) {
        self.push(Message::new(Role::Notice, text));
    }

    fn error(&mut self, text: impl Into<String>) {
        self.push(Message::new(Role::Error, text));
    }

    /// 加一条提示；还没开始输出的回复（例如正在联网搜索）保持在最后。
    fn push(&mut self, message: Message) {
        let waiting = self.messages.last().is_some_and(|last| {
            last.role == Role::Assistant
                && last.streaming
                && last.text.is_empty()
                && last.thinking.is_empty()
        });
        if waiting {
            let at = self.messages.len() - 1;
            self.messages.insert(at, message);
        } else {
            self.messages.push(message);
        }
        self.scroll = None;
    }

    fn streaming_reply(&mut self) -> Option<&mut Message> {
        self.messages
            .iter_mut()
            .rev()
            .find(|message| message.role == Role::Assistant && message.streaming)
    }

    pub fn handle_event(&mut self, event: Event) {
        match event {
            Event::Loaded {
                description,
                path,
                used,
                capacity,
                models,
            } => {
                self.description = description;
                self.model = path;
                self.models = models;
                (self.used, self.capacity) = (used, capacity);
                self.state = State::Ready;
                self.notice("模型已加载。输入消息后按 Enter 发送，F2 换模型，F1 查看按键。");
            }
            Event::Models(models) => {
                let current = self.models_position();
                self.models = models;
                if self.picker.is_some() {
                    self.picker = Some(current.min(self.models.len().saturating_sub(1)));
                }
            }
            Event::Switching(name) => {
                self.state = State::Loading;
                self.notice(format!("正在加载 {name} …"));
            }
            Event::Switched {
                description,
                path,
                used,
                capacity,
                message,
            } => {
                self.description = description;
                self.model = path;
                (self.used, self.capacity) = (used, capacity);
                self.state = State::Ready;
                self.notice(message);
            }
            Event::Notice(text) => self.notice(text),
            Event::Error(text) => {
                if self.state == State::Loading {
                    self.state = State::Ready;
                }
                self.error(text);
            }
            Event::LoadFailed(error) => {
                self.description = "加载失败".into();
                self.state = State::Broken;
                self.error(format!("{error}\n按 Ctrl+C 退出。"));
            }
            Event::Delta {
                thinking,
                text,
                tokens,
            } => {
                if let State::Generating { tokens: count, .. } = &mut self.state {
                    *count = tokens;
                }
                if let Some(message) = self.streaming_reply() {
                    if thinking {
                        message.thinking.push_str(&text);
                    } else {
                        message.text.push_str(&text);
                    }
                }
            }
            Event::Done {
                turn,
                used,
                capacity,
            } => {
                (self.used, self.capacity) = (used, capacity);
                self.state = State::Ready;
                if let Some(message) = self.streaming_reply() {
                    message.streaming = false;
                    message.text = turn.reply.clone();
                    message.thinking = turn.thinking.clone();
                    message.stats = Some(summary(&turn));
                    message.sources = turn
                        .grounding
                        .sources
                        .iter()
                        .enumerate()
                        .map(|(index, source)| {
                            format!("[{}] {}  {}", index + 1, source.title, source.url)
                        })
                        .collect();
                }
            }
            Event::Failed(error) => {
                self.state = State::Ready;
                if let Some(message) = self.streaming_reply() {
                    message.streaming = false;
                }
                self.error(error);
            }
            Event::Cleared {
                used,
                capacity,
                message,
            } => {
                (self.used, self.capacity) = (used, capacity);
                self.messages.clear();
                self.notice(message);
            }
        }
    }

    pub fn handle_paste(&mut self, text: &str) {
        self.editor.insert_str(text);
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        if self.help && matches!(key.code, KeyCode::Esc | KeyCode::F(1) | KeyCode::Char('q')) {
            self.help = false;
            return;
        }
        if let Some(selected) = self.picker {
            let last = self.models.len().saturating_sub(1);
            match key.code {
                KeyCode::Esc | KeyCode::F(2) => self.picker = None,
                KeyCode::Up => self.picker = Some(selected.saturating_sub(1)),
                KeyCode::Down => self.picker = Some((selected + 1).min(last)),
                KeyCode::PageUp => self.picker = Some(selected.saturating_sub(8)),
                KeyCode::PageDown => self.picker = Some((selected + 8).min(last)),
                KeyCode::Enter => {
                    self.picker = None;
                    if let Some(model) = self.models.get(selected) {
                        let name = model.path.display().to_string();
                        self.switch(name);
                    }
                }
                KeyCode::Char('c') if control => self.picker = None,
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Char('c') if control => {
                if self.generating() {
                    self.stop.store(true, Ordering::SeqCst);
                } else if !self.editor.is_empty() {
                    self.editor.clear();
                } else {
                    self.quit = true;
                }
            }
            KeyCode::Char('d') if control => {
                if self.editor.is_empty() {
                    self.quit = true;
                } else {
                    self.editor.delete();
                }
            }
            KeyCode::Esc => {
                if self.generating() {
                    self.stop.store(true, Ordering::SeqCst);
                }
            }
            KeyCode::F(1) => self.help = !self.help,
            KeyCode::F(2) => self.open_picker(),
            KeyCode::Char('r') if control => self.retry(),
            KeyCode::Char('l') if control => self.reset(),
            KeyCode::Char('t') if control => self.toggle_thinking(),
            KeyCode::Char('s') if control => self.toggle_search(),
            KeyCode::Char('o') if control => self.show_thinking = !self.show_thinking,
            KeyCode::Char('u') if control => self.editor.kill_to_start(),
            KeyCode::Char('a') if control => self.editor.home(),
            KeyCode::Char('e') if control => self.editor.end(),
            KeyCode::Char('j') if control => self.editor.insert('\n'),
            KeyCode::Enter if alt || shift || control => self.editor.insert('\n'),
            KeyCode::Enter => self.submit(),
            KeyCode::Char(character) if !control => self.editor.insert(character),
            KeyCode::Tab => self.editor.insert(' '),
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::Home => self.editor.home(),
            KeyCode::End => self.editor.end(),
            KeyCode::Up if shift || control => self.scroll_by(-1),
            KeyCode::Down if shift || control => self.scroll_by(1),
            KeyCode::Up => self.editor.up(),
            KeyCode::Down => self.editor.down(),
            KeyCode::PageUp => self.scroll_by(-(self.height.max(2) as isize - 1)),
            KeyCode::PageDown => self.scroll_by(self.height.max(2) as isize - 1),
            _ => {}
        }
    }

    fn scroll_by(&mut self, lines: isize) {
        let bottom = self.total.saturating_sub(self.height);
        let top = self.scroll.unwrap_or(bottom) as isize + lines;
        let top = top.clamp(0, bottom as isize) as usize;
        self.scroll = (top < bottom).then_some(top);
    }

    fn reset(&mut self) {
        if self.state == State::Ready {
            let _ = self.commands.send(Command::Reset);
        }
    }

    /// 当前模型在列表中的位置（不在列表中时为 0）。
    fn models_position(&self) -> usize {
        self.models
            .iter()
            .position(|model| model.path.display().to_string() == self.model)
            .unwrap_or(0)
    }

    fn open_picker(&mut self) {
        if self.state != State::Ready {
            return;
        }
        let _ = self.commands.send(Command::Models);
        self.picker = Some(self.models_position());
    }

    fn switch(&mut self, query: String) {
        if self.state == State::Ready {
            let _ = self.commands.send(Command::Switch(query));
        }
    }

    /// 去掉上一轮的回复，重新生成。
    fn retry(&mut self) {
        if self.state != State::Ready {
            return;
        }
        let Some(index) = self
            .messages
            .iter()
            .rposition(|message| message.role == Role::Assistant)
        else {
            self.error("还没有可以重新生成的回复");
            return;
        };
        self.messages.remove(index);
        self.start_reply();
        let _ = self.commands.send(Command::Retry {
            options: self.options,
        });
    }

    /// 加入一条正在生成的回复，进入生成状态。
    fn start_reply(&mut self) {
        let mut reply = Message::new(Role::Assistant, "");
        reply.streaming = true;
        self.messages.push(reply);
        self.scroll = None;
        self.state = State::Generating {
            started: Instant::now(),
            tokens: 0,
        };
    }

    fn info(&mut self) {
        let context = if self.capacity > 0 {
            format!("{}/{}", self.used, self.capacity)
        } else {
            "—".into()
        };
        self.notice(format!(
            "模型：{}\n上下文：{context}\n设置：{}",
            self.description,
            commands::settings(&self.options)
        ));
    }

    fn command(&mut self, command: Slash) {
        match command {
            Slash::Exit => self.quit = true,
            Slash::Help => self.help = true,
            Slash::Reset => self.reset(),
            Slash::Retry => self.retry(),
            Slash::Info => self.info(),
            Slash::Search(state) => {
                if state.is_none_or(|state| state != self.search) {
                    self.toggle_search();
                }
            }
            Slash::Think(state) => {
                if state.is_none_or(|state| state != self.options.thinking) {
                    self.toggle_thinking();
                }
            }
            Slash::Stats(state) => self.show_stats = state.unwrap_or(!self.show_stats),
            Slash::System(system) => {
                let _ = self.commands.send(Command::System(system));
            }
            Slash::Models => self.open_picker(),
            Slash::Model(query) => self.switch(query),
            Slash::Save(file) => {
                let _ = self.commands.send(Command::Save(file));
            }
            Slash::Set(None) => self.notice(commands::settings(&self.options)),
            Slash::Set(Some((key, value))) => {
                match commands::set(&mut self.options, &key, &value) {
                    Ok(settings) => self.notice(settings),
                    Err(error) => self.error(error),
                }
            }
        }
    }

    fn toggle_thinking(&mut self) {
        self.options.thinking = !self.options.thinking;
        let state = if self.options.thinking { "开" } else { "关" };
        self.notice(format!("思考模式：{state}（从下一轮起生效）"));
    }

    fn submit(&mut self) {
        if self.state != State::Ready || self.editor.text().trim().is_empty() {
            return;
        }
        let text = self.editor.take();
        let text = text.trim();
        match commands::parse(text) {
            Some(Ok(command)) => return self.command(command),
            Some(Err(error)) => return self.error(error),
            None => {}
        }
        self.messages.push(Message::new(Role::User, text));
        self.start_reply();
        let _ = self.commands.send(Command::Send {
            text: text.to_string(),
            options: self.options,
            search: self.search,
        });
    }

    fn toggle_search(&mut self) {
        self.search = !self.search;
        self.notice(if self.search {
            "联网搜索：开（提问前先用搜索引擎找资料，回答后列出来源）"
        } else {
            "联网搜索：关"
        });
    }

    /// 对话区的全部行（按宽度换好）。
    fn conversation_lines(&self, width: usize) -> Vec<Line<'static>> {
        let base = Style::default();
        let dim = base.add_modifier(Modifier::DIM);
        let indent = cells("  ", base);
        let mut lines = Vec::new();
        for message in &self.messages {
            match message.role {
                Role::User => {
                    lines.push(Line::from(Span::styled(
                        "你",
                        base.fg(Color::Cyan).add_modifier(Modifier::BOLD),
                    )));
                    for raw in message.text.split('\n') {
                        lines.extend(wrap(&cells(raw, base), width, &indent));
                    }
                }
                Role::Assistant => {
                    let mut label = vec![Span::styled(
                        "助手",
                        base.fg(Color::Green).add_modifier(Modifier::BOLD),
                    )];
                    if message.streaming && message.text.is_empty() {
                        label.push(Span::styled(
                            if message.thinking.is_empty() {
                                "  …"
                            } else {
                                "  思考中…"
                            },
                            dim,
                        ));
                    }
                    lines.push(Line::from(label));
                    if !message.thinking.is_empty() {
                        if self.show_thinking {
                            let bar = cells("  │ ", dim);
                            let style = dim.add_modifier(Modifier::ITALIC);
                            for raw in message.thinking.split('\n') {
                                lines.extend(wrap(&cells(raw, style), width, &bar));
                            }
                        } else {
                            let count = message.thinking.chars().count();
                            lines.push(Line::from(Span::styled(
                                format!("  ▸ 思考过程 {count} 字（Ctrl+O 展开）"),
                                dim,
                            )));
                        }
                    }
                    let mut markdown = Markdown::default();
                    let rows: Vec<&str> = message.text.split('\n').collect();
                    for (index, raw) in rows.iter().enumerate() {
                        if message.text.is_empty() {
                            break;
                        }
                        let last = index + 1 == rows.len();
                        let Some(mut row) = markdown.line(raw, base) else {
                            if message.streaming && last {
                                lines.push(Line::from(Span::styled("  ▍", dim)));
                            }
                            continue;
                        };
                        if message.streaming && last {
                            row.push(('▍', dim));
                        }
                        lines.extend(wrap(&row, width, &indent));
                    }
                    for source in &message.sources {
                        lines.extend(wrap(&cells(source, dim), width, &indent));
                    }
                    if let Some(stats) = message.stats.as_ref().filter(|_| self.show_stats) {
                        lines.extend(wrap(&cells(stats, dim), width, &indent));
                    }
                }
                Role::Notice => {
                    for raw in message.text.split('\n') {
                        lines.extend(wrap(&cells(raw, dim), width, &[]));
                    }
                }
                Role::Error => {
                    let style = base.fg(Color::Red);
                    for raw in message.text.split('\n') {
                        lines.extend(wrap(&cells(raw, style), width, &[]));
                    }
                }
            }
            lines.push(Line::default());
        }
        lines
    }

    fn status(&self) -> Line<'static> {
        let dim = Style::default().add_modifier(Modifier::DIM);
        let text = match self.state {
            State::Loading => "正在加载模型…".to_string(),
            State::Broken => "模型没有加载成功 · Ctrl+C 退出".to_string(),
            State::Generating { started, tokens } => {
                let seconds = started.elapsed().as_secs_f64();
                let rate = if seconds > 0.0 {
                    tokens as f64 / seconds
                } else {
                    0.0
                };
                format!("生成中 {tokens} 个 token · {rate:.1} tokens/s · Esc 停止")
            }
            State::Ready if self.scroll.is_some() => {
                "正在翻看之前的对话 · PgDn 回到最新".to_string()
            }
            State::Ready => {
                "Enter 发送 · F2 换模型 · Ctrl+R 重新生成 · Ctrl+L 清空 · Ctrl+T 思考 · F1 帮助 · Ctrl+C 退出"
                    .to_string()
            }
        };
        Line::from(Span::styled(format!(" {text}"), dim))
    }

    pub fn draw(&mut self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let input_width = area.width.saturating_sub(2) as usize;
        let (input_rows, cursor) = self.editor.layout(input_width);
        let visible_input = input_rows.len().clamp(1, INPUT_ROWS);
        let [title, body, input, status] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(visible_input as u16 + 2),
            Constraint::Length(1),
        ])
        .areas(area);

        let thinking = if self.options.thinking { "开" } else { "关" };
        let search = if self.search { "开" } else { "关" };
        let context = if self.capacity > 0 {
            format!(" · 上下文 {}/{}", self.used, self.capacity)
        } else {
            String::new()
        };
        frame.render_widget(
            Paragraph::new(format!(
                " nncoss · {}{context} · 思考：{thinking} · 联网：{search}",
                self.description
            ))
            .style(Style::default().add_modifier(Modifier::REVERSED)),
            title,
        );

        let width = body.width.saturating_sub(1) as usize;
        let lines = self.conversation_lines(width.max(1));
        let height = body.height as usize;
        (self.total, self.height) = (lines.len(), height);
        let bottom = lines.len().saturating_sub(height);
        let top = self.scroll.map_or(bottom, |top| top.min(bottom));
        let shown: Vec<Line<'static>> = lines.into_iter().skip(top).take(height).collect();
        frame.render_widget(
            Paragraph::new(shown),
            Rect {
                x: body.x + 1,
                width: body.width.saturating_sub(1),
                ..body
            },
        );

        let first_row = cursor.0.saturating_sub(visible_input - 1);
        let shown_input: Vec<Line<'static>> = input_rows
            .into_iter()
            .skip(first_row)
            .take(visible_input)
            .map(Line::from)
            .collect();
        let border = if self.state == State::Ready {
            Style::default().fg(Color::Cyan)
        } else {
            Style::default().add_modifier(Modifier::DIM)
        };
        let label = if self.generating() {
            " 生成中，Esc 停止 "
        } else {
            " 输入 "
        };
        frame.render_widget(
            Paragraph::new(shown_input).block(
                Block::bordered()
                    .title(Span::styled(label, border))
                    .border_style(border),
            ),
            input,
        );
        frame.set_cursor_position((
            input.x + 1 + cursor.1 as u16,
            input.y + 1 + (cursor.0 - first_row) as u16,
        ));
        frame.render_widget(Paragraph::new(self.status()), status);

        if self.help {
            self.draw_help(frame, area);
        }
        if let Some(selected) = self.picker {
            self.draw_picker(frame, area, selected);
        }
    }

    /// 选模型的列表：当前模型前有 ●，选中的一行反色；列表长时随选中的一项滚动。
    fn draw_picker(&self, frame: &mut Frame<'_>, area: Rect, selected: usize) {
        let width = area.width.min(96);
        let height = (self.models.len() as u16 + 2).clamp(3, area.height.saturating_sub(2).max(3));
        let popup = Rect {
            x: area.x + (area.width - width) / 2,
            y: area.y + (area.height - height) / 2,
            width,
            height,
        };
        let visible = height.saturating_sub(2) as usize;
        let first = selected.saturating_sub(visible.saturating_sub(1));
        let name_width = self
            .models
            .iter()
            .map(|model| model.name.chars().count())
            .max()
            .unwrap_or(0);
        let lines: Vec<Line<'static>> = if self.models.is_empty() {
            vec![Line::from(
                " model/ 下没有 .nncossllm 模型（见 docs/models.md）",
            )]
        } else {
            self.models
                .iter()
                .enumerate()
                .skip(first)
                .take(visible)
                .map(|(index, model)| {
                    let current = model.path.display().to_string() == self.model;
                    let padding = " ".repeat(name_width - model.name.chars().count());
                    let text = format!(
                        " {} {}{padding}  {}",
                        if current { "●" } else { " " },
                        model.name,
                        model.summary()
                    );
                    let style = if index == selected {
                        Style::default().add_modifier(Modifier::REVERSED)
                    } else {
                        Style::default()
                    };
                    Line::from(Span::styled(text, style))
                })
                .collect()
        };
        let left = popup.x.saturating_sub(1).max(area.x);
        let right = (popup.x + popup.width + 1).min(area.x + area.width);
        frame.render_widget(
            Clear,
            Rect {
                x: left,
                width: right - left,
                ..popup
            },
        );
        frame.render_widget(
            Paragraph::new(lines).block(
                Block::bordered().title(" 选模型（↑↓ 选择，Enter 换，Esc 关闭；对话接着用） "),
            ),
            popup,
        );
    }

    fn draw_help(&self, frame: &mut Frame<'_>, area: Rect) {
        let lines: Vec<Line<'static>> = HELP
            .iter()
            .map(|(keys, action)| {
                Line::from(vec![
                    Span::styled(
                        format!(" {keys:<22}"),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(action.to_string()),
                ])
            })
            .collect();
        let width = area.width.min(72);
        let height = (lines.len() as u16 + 2).min(area.height);
        let popup = Rect {
            x: area.x + (area.width - width) / 2,
            y: area.y + (area.height - height) / 2,
            width,
            height,
        };
        // 多清一列：左右两边相邻的宽字符会压到弹窗的边框上。
        let left = popup.x.saturating_sub(1).max(area.x);
        let right = (popup.x + popup.width + 1).min(area.x + area.width);
        frame.render_widget(
            Clear,
            Rect {
                x: left,
                width: right - left,
                ..popup
            },
        );
        frame.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().title(" 按键（Esc 关闭） ")),
            popup,
        );
    }
}

/// 例如“48 个 token · 52.3 tokens/s · 首个 token 0.11 s”。
pub fn summary(turn: &Turn) -> String {
    let stats = &turn.stats;
    let mut parts = vec![format!("{} 个 token", stats.generated_tokens)];
    if let Some(rate) = stats.decode_rate() {
        parts.push(format!("{rate:.1} tokens/s"));
    }
    parts.push(format!(
        "首个 token {:.2} s",
        stats.first_token.as_secs_f64()
    ));
    match turn.finish {
        Finish::Done => {}
        Finish::Length => parts.push("达到长度上限".into()),
        Finish::Stopped => parts.push("已停止".into()),
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Stats;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::crossterm::event::KeyEvent;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    fn app() -> (App, Receiver<Command>) {
        let (commands, inbox) = channel();
        let app = App::new(
            GenerationOptions::default(),
            commands,
            Arc::new(AtomicBool::new(false)),
        );
        (app, inbox)
    }

    fn screen(app: &mut App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        let buffer = terminal.backend().buffer().clone();
        // 宽字符占两格，第二格是续位，跳过。
        (0..height)
            .map(|y| {
                let mut row = String::new();
                let mut x = 0;
                while x < width {
                    let symbol = buffer[(x, y)].symbol();
                    row.push_str(symbol);
                    x += unicode_width::UnicodeWidthStr::width(symbol).max(1) as u16;
                }
                row
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn typed(app: &mut App, text: &str) {
        for character in text.chars() {
            app.handle_key(key(KeyCode::Char(character)));
        }
    }

    #[test]
    fn a_turn_streams_into_the_conversation_and_shows_stats() {
        let (mut app, inbox) = app();
        typed(&mut app, "还没加载");
        app.handle_key(key(KeyCode::Enter));
        assert!(inbox.try_recv().is_err(), "加载完成前不能发送");
        app.handle_event(Event::Loaded {
            description: "测试模型 · CPU".into(),
            path: "m.nncossllm".into(),
            used: 0,
            capacity: 100,
            models: Vec::new(),
        });
        app.editor.clear();
        typed(&mut app, "你好");
        app.handle_key(key(KeyCode::Enter));
        match inbox.try_recv().unwrap() {
            Command::Send { text, .. } => assert_eq!(text, "你好"),
            _ => panic!("应当发送消息"),
        }
        assert!(app.generating() && app.editor.is_empty());
        app.handle_event(Event::Delta {
            thinking: false,
            text: "**你好**！".into(),
            tokens: 2,
        });
        let streaming = screen(&mut app, 60, 16);
        assert!(streaming.contains("你好！▍"), "{streaming}");
        assert!(streaming.contains("生成中 2 个 token"), "{streaming}");
        let turn = Turn {
            user: "你好".into(),
            thinking: String::new(),
            reply: "**你好**！".into(),
            stats: Stats {
                prompt_tokens: 10,
                generated_tokens: 2,
                first_token: Duration::from_millis(100),
                total: Duration::from_millis(200),
            },
            finish: Finish::Done,
            grounding: Default::default(),
        };
        app.handle_event(Event::Done {
            turn: Box::new(turn),
            used: 12,
            capacity: 100,
        });
        let done = screen(&mut app, 60, 16);
        assert!(done.contains("测试模型 · CPU · 上下文 12/100"), "{done}");
        assert!(done.contains("2 个 token · 10.0 tokens/s"), "{done}");
        assert!(!done.contains('▍'), "{done}");
    }

    #[test]
    fn keys_stop_generation_toggle_modes_and_quit() {
        let (mut app, inbox) = app();
        app.handle_event(Event::Loaded {
            description: "m".into(),
            path: "m.nncossllm".into(),
            used: 0,
            capacity: 10,
            models: Vec::new(),
        });
        typed(&mut app, "问题");
        app.handle_key(key(KeyCode::Enter));
        let _ = inbox.try_recv();
        app.handle_key(key(KeyCode::Esc));
        assert!(app.stop.load(Ordering::SeqCst));
        app.handle_event(Event::Failed("出错了".into()));
        assert_eq!(app.state, State::Ready);
        app.handle_key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(app.options.thinking);
        typed(&mut app, "/system 你是助手");
        app.handle_key(key(KeyCode::Enter));
        assert!(matches!(inbox.try_recv(), Ok(Command::System(Some(text))) if text == "你是助手"));
        typed(&mut app, "x");
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.editor.is_empty() && !app.quit);
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.quit);
    }

    fn model(name: &str) -> ModelInfo {
        let model = nncoss_llm::synthetic::SyntheticSpec {
            vocab: 64,
            hidden: 32,
            intermediate: 64,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
            max_context: 32,
            tied: true,
            qkv_bias: false,
            qk_norm: false,
            rope_mode: nncoss_llm::RopeMode::HalfSplit,
            rope_theta: 10_000.0,
            seed: 1,
        }
        .model(nncoss_llm::synthetic::SyntheticWeights::F32);
        ModelInfo {
            name: name.into(),
            path: format!("model/{name}.nncossllm").into(),
            config: model.config().clone(),
            bytes: 1 << 20,
            tokenizer: "tokenizer.json".into(),
        }
    }

    #[test]
    fn the_picker_switches_models_and_commands_reach_the_worker() {
        let (mut app, inbox) = app();
        app.handle_event(Event::Loaded {
            description: "甲 · CPU".into(),
            path: "model/甲.nncossllm".into(),
            used: 0,
            capacity: 10,
            models: vec![model("甲"), model("乙")],
        });
        app.handle_key(key(KeyCode::F(2)));
        assert!(matches!(inbox.try_recv(), Ok(Command::Models)));
        let picker = screen(&mut app, 80, 16);
        assert!(picker.contains("● 甲") && picker.contains("乙"), "{picker}");
        app.handle_key(key(KeyCode::Down));
        app.handle_key(key(KeyCode::Enter));
        assert!(
            matches!(inbox.try_recv(), Ok(Command::Switch(path)) if path == "model/乙.nncossllm")
        );
        app.handle_event(Event::Switching("乙".into()));
        assert_eq!(app.state, State::Loading);
        app.handle_event(Event::Switched {
            description: "乙 · CPU".into(),
            path: "model/乙.nncossllm".into(),
            used: 0,
            capacity: 10,
            message: "已换成 乙".into(),
        });
        assert_eq!(app.state, State::Ready);
        assert!(screen(&mut app, 80, 16).contains("乙 · CPU"));
        // /set 在界面里改设置；/retry 没有回复时报错，有回复时重新生成。
        typed(&mut app, "/set temperature 0.2");
        app.handle_key(key(KeyCode::Enter));
        assert_eq!(app.options.sampling.temperature, 0.2);
        app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL));
        assert!(inbox.try_recv().is_err());
        assert!(screen(&mut app, 80, 16).contains("还没有可以重新生成的回复"));
        typed(&mut app, "问");
        app.handle_key(key(KeyCode::Enter));
        let _ = inbox.try_recv();
        app.handle_event(Event::Failed("x".into()));
        app.messages.push(Message::new(Role::Assistant, "旧回复"));
        typed(&mut app, "/retry");
        app.handle_key(key(KeyCode::Enter));
        assert!(matches!(inbox.try_recv(), Ok(Command::Retry { .. })));
        assert!(app.generating());
        assert!(!app.messages.iter().any(|message| message.text == "旧回复"));
    }

    #[test]
    fn long_conversations_scroll_and_follow_new_content() {
        let (mut app, _inbox) = app();
        app.handle_event(Event::Loaded {
            description: "m".into(),
            path: "m.nncossllm".into(),
            used: 0,
            capacity: 10,
            models: Vec::new(),
        });
        for index in 0..30 {
            app.notice(format!("第 {index} 行"));
        }
        let bottom = screen(&mut app, 40, 12);
        assert!(bottom.contains("第 29 行"), "{bottom}");
        app.handle_key(key(KeyCode::PageUp));
        let earlier = screen(&mut app, 40, 12);
        assert!(!earlier.contains("第 29 行"), "{earlier}");
        assert!(earlier.contains("翻看之前的对话"), "{earlier}");
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        assert!(screen(&mut app, 40, 12).contains("第 29 行"));
    }
}
