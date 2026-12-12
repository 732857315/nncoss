//! 本地浏览器对话界面：Rust HTTP 服务，没有 JavaScript，对话逻辑用 `nncoss-chat` 的引擎。
//!
//! - 每个浏览器会话（HttpOnly Cookie）一个对话，KV Cache 跨轮保留；模型在推理线程中运行，
//!   一次生成一个回复（见 [`worker`]）。
//! - `/chat` 边生成边把页面发给浏览器（响应没有长度，以关闭连接结束），浏览器逐段显示；
//!   浏览器断开（停止加载、离开页面）时停止生成。
//! - 页面带一个序号，刷新页面重新提交表单时不会再发一次（见 [`page`]），支持无 JS 的重试
//!   （`/retry`）与导出 Markdown（`/export`）。
//! - 勾选“工具”时模型可以调用其他模型、联网搜索、打开网页、计算、查询时间与本地知识库（`--knowledge`），
//!   调用显示在回答之前。
//! - model/ 下有 Qwen3-TTS 模型时，每个回答可以朗读（`/speech`，见 [`speech`]），与对话共用设备。
//! - model/ 下有 Qwen3-ASR 模型时，输入框旁可以选择或录一段语音，随表单上传，识别成文字后
//!   作为消息（见 [`listen`]），与对话共用设备。

mod form;
mod listen;
mod markdown;
mod page;
mod speech;
mod worker;

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nncoss_chat::options::{Args, COMMON_OPTIONS};
use nncoss_chat::{GenerationOptions, Turn};

use form::Form;
pub use listen::Hearing;
pub use markdown::escape_html;
use page::Streaming;
pub use speech::Speech;
pub use worker::{Backend, ModelChoice};
use worker::{Job, Piece};

const COOKIE_NAME: &str = "nncoss_sid";
const MAX_BODY: usize = 64 * 1024;
/// 带语音的表单（multipart/form-data 发到 /chat）的上限。
const MAX_UPLOAD: usize = 32 * 1024 * 1024;
const MAX_HEADERS: usize = 16 * 1024;
const MAX_REQUEST_LINE: usize = 8 * 1024;
const MAX_HEADER_LINE: usize = 8 * 1024;
const MAX_PROMPT_BYTES: usize = 4096;
const CONTENT_SECURITY_POLICY: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; media-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'";
/// 等上一轮停下来的最长时间（新消息、停止与清空都会等）。
const WAIT_IDLE: Duration = Duration::from_secs(30);
/// 内存中保留的浏览器会话数上限，超出时淘汰最久未活跃且空闲的会话。
const MAX_CLIENTS: usize = 256;

#[derive(Default)]
struct ClientState {
    turns: Vec<Turn>,
    /// 页面序号：每次发送与清空加一；提交的序号不同时表示是旧页面（刷新重发）。
    serial: u64,
    /// 正在生成这个会话的回复。
    busy: bool,
    stop: Arc<AtomicBool>,
    /// 上一轮结束时已用与可用的位置数。
    context: Option<(usize, usize)>,
    /// 上一次是否勾选了“思考”。
    thinking: Option<bool>,
    /// 上一次是否勾选了“联网”。
    search: Option<bool>,
    /// 上一次是否勾选了“工具”。
    tools: Option<bool>,
    /// 这个会话选的模型（None 为默认模型）与它的说明。
    model: Option<(String, String)>,
    /// 下一次显示页面时的一条提示（换模型的结果）。
    notice: Option<String>,
}

#[derive(Default)]
struct Client {
    state: Mutex<ClientState>,
    idle: Condvar,
    last_seen: AtomicU64,
}

impl Client {
    fn lock(&self) -> MutexGuard<'_, ClientState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// 停止这个会话正在进行的生成并等它结束；返回锁住的状态（之后不在生成）。
    fn stop_and_wait(&self) -> MutexGuard<'_, ClientState> {
        let mut state = self.lock();
        if state.busy {
            state.stop.store(true, Ordering::SeqCst);
            state = self
                .idle
                .wait_timeout_while(state, WAIT_IDLE, |state| state.busy)
                .map(|(state, _)| state)
                .unwrap_or_else(|poisoned| poisoned.into_inner().0);
        }
        state
    }

    fn finish(&self, turn: Option<(Turn, usize, usize)>) {
        let mut state = self.lock();
        if let Some((turn, used, capacity)) = turn {
            state.turns.push(turn);
            state.context = Some((used, capacity));
        }
        state.busy = false;
        self.idle.notify_all();
    }
}

pub struct App {
    jobs: Mutex<Sender<Job>>,
    description: String,
    /// 启动参数 --search：没有序号的表单（脚本）是否联网。
    search: bool,
    /// 启动参数 --tools：没有序号的表单是否打开工具，也是页面上的默认值。
    tools: bool,
    /// 默认模型的文件与可选的模型。
    default_model: String,
    models: Vec<ModelChoice>,
    options: GenerationOptions,
    clients: Mutex<HashMap<String, Arc<Client>>>,
    counter: AtomicU64,
    /// 朗读回答（有语音模型时）。
    pub speech: Option<Speech>,
    /// 语音输入（有识别模型时）。
    pub hearing: Option<Hearing>,
}

impl App {
    /// 启动推理线程（加载模型）。
    pub fn new(
        backend: Backend,
        system: Option<String>,
        options: GenerationOptions,
    ) -> Result<Self, String> {
        Self::new_with_knowledge(backend, system, None, options)
    }

    /// 同 [`Self::new`]，可选挂接本地知识库。
    pub fn new_with_knowledge(
        backend: Backend,
        system: Option<String>,
        knowledge: Option<PathBuf>,
        options: GenerationOptions,
    ) -> Result<Self, String> {
        let (jobs, info) = worker::spawn(backend, system, knowledge)?;
        Ok(Self {
            jobs: Mutex::new(jobs),
            description: info.description,
            search: false,
            tools: false,
            default_model: info.path,
            models: info.models,
            options,
            clients: Mutex::new(HashMap::new()),
            counter: AtomicU64::new(1),
            speech: None,
            hearing: None,
        })
    }

    fn send_job(&self, job: Job) -> bool {
        self.jobs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .send(job)
            .is_ok()
    }

    fn client(&self, cookie: Option<&str>) -> (String, bool, Arc<Client>) {
        let tick = self.counter.fetch_add(1, Ordering::Relaxed);
        let mut clients = self
            .clients
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(id) = cookie.and_then(valid_session_id) {
            let client = clients.entry(id.clone()).or_default().clone();
            client.last_seen.store(tick, Ordering::Relaxed);
            return (id, false, client);
        }
        if clients.len() >= MAX_CLIENTS {
            let victim = clients
                .iter()
                .filter(|(_, client)| client.state.try_lock().is_ok_and(|state| !state.busy))
                .min_by_key(|(_, client)| client.last_seen.load(Ordering::Relaxed))
                .map(|(key, _)| key.clone());
            if let Some(key) = victim {
                clients.remove(&key);
            }
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0);
        let id = format!("{nanos:016x}{tick:016x}");
        let client = Arc::new(Client::default());
        client.last_seen.store(tick, Ordering::Relaxed);
        clients.insert(id.clone(), Arc::clone(&client));
        (id, true, client)
    }

    /// 页面开头：标题栏（含选模型）与这个会话的模型说明。
    fn head(&self, state: &ClientState, streaming: bool) -> String {
        let (path, description) = state
            .model
            .as_ref()
            .map(|(path, description)| (path.as_str(), description.as_str()))
            .unwrap_or((self.default_model.as_str(), self.description.as_str()));
        page::head(description, state.context, &self.models, path, streaming)
    }

    /// 第 `index` 轮回答的语音播放器（没有语音模型或没有可读的文字时为空）。
    fn audio(&self, index: usize, turn: &Turn, autoplay: bool) -> String {
        self.speech
            .as_ref()
            .and_then(|speech| speech.source(index, &turn.reply))
            .map(|source| page::audio(&source, autoplay))
            .unwrap_or_default()
    }

    /// 完整的页面（不在生成）。显示一次换模型的提示。
    fn page(&self, state: &mut ClientState) -> String {
        let mut html = self.head(state, false);
        html.push_str(&page::composer(
            state.serial,
            state.thinking.unwrap_or(self.options.thinking),
            state.search.unwrap_or(self.search),
            state.tools.unwrap_or(self.tools),
            false,
            self.hearing.is_some(),
            !state.turns.is_empty(),
        ));
        html.push_str(page::CONVERSATION_START);
        if let Some(notice) = state.notice.take() {
            html.push_str(&page::notice(&notice));
        }
        if state.turns.is_empty() {
            html.push_str(page::EMPTY);
        }
        for (index, turn) in state.turns.iter().enumerate() {
            html.push_str(&page::turn(turn, &self.audio(index, turn, false)));
        }
        html.push_str(page::PAGE_END);
        html
    }

    /// 处理一个请求，把完整的响应写到 `out`。
    pub fn respond(&self, request: &Request, out: &mut dyn Write) -> io::Result<()> {
        let path = request.target.split('?').next().unwrap_or("/");
        let cookie = request_cookie(&request.headers);
        match (request.method.as_str(), path) {
            ("GET", "/healthz") => Response::text(200, "ok").write(out),
            ("GET", "/favicon.ico") => Response::text(204, "").write(out),
            ("GET", "/") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let html = self.page(&mut client.lock());
                Response::html(200, html, set_cookie.then(|| set_cookie_header(&id))).write(out)
            }
            ("POST", "/chat") => self.chat(request, cookie.as_deref(), out),
            ("POST", "/retry") => self.retry(cookie.as_deref(), out),
            ("GET", "/export") => self.export(cookie.as_deref(), out),
            ("GET", "/speech") => self.speech(request, cookie.as_deref(), out),
            ("POST", "/model") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let cookie = set_cookie.then(|| set_cookie_header(&id));
                let Ok(Some(model)) = form_value(&request.body, "model") else {
                    return Response::text(400, "invalid form").write(out);
                };
                // 标记 busy 后立即释放状态锁，避免阻塞加载模型期间饿死同一会话的其他请求。
                let history = {
                    let mut state = client.stop_and_wait();
                    state.busy = true;
                    state.turns.clone()
                };
                let (replies, reply) = channel();
                let sent = self.send_job(Job::Switch {
                    client: id,
                    model: model.clone(),
                    history,
                    replies,
                });
                let result = if sent { reply.recv().ok() } else { None };
                let mut state = client.lock();
                state.notice = Some(match result {
                    Some(Ok(switched)) => {
                        let notice = format!("已换成 {}，对话接着用。", switched.description);
                        state.model = Some((switched.path, switched.description));
                        state.context = switched.context;
                        notice
                    }
                    Some(Err(error)) => format!("没有换模型：{error}"),
                    None => "推理线程已退出".to_string(),
                });
                state.busy = false;
                drop(state);
                client.idle.notify_all();
                Response::redirect("/", cookie).write(out)
            }
            ("POST", "/stop") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                drop(client.stop_and_wait());
                Response::redirect("/", set_cookie.then(|| set_cookie_header(&id))).write(out)
            }
            ("POST", "/reset") => {
                let (id, set_cookie, client) = self.client(cookie.as_deref());
                let mut state = client.stop_and_wait();
                state.turns.clear();
                state.context = None;
                state.serial += 1;
                drop(state);
                self.send_job(Job::Reset { client: id.clone() });
                Response::redirect("/", set_cookie.then(|| set_cookie_header(&id))).write(out)
            }
            (_, "/chat" | "/retry" | "/stop" | "/reset" | "/model") => {
                Response::text(405, "method not allowed")
                    .with_allow("POST")
                    .write(out)
            }
            (_, "/" | "/healthz" | "/speech" | "/export") => {
                Response::text(405, "method not allowed")
                    .with_allow("GET")
                    .write(out)
            }
            _ => Response::text(404, "not found").write(out),
        }
    }

    /// `GET /export`：把当前会话导出为 Markdown 附件。
    fn export(&self, cookie: Option<&str>, out: &mut dyn Write) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let state = client.lock();
        let description = state
            .model
            .as_ref()
            .map(|(_, desc)| desc.as_str())
            .unwrap_or(&self.description);
        let mut md = format!("# nncoss 对话\n\n模型：{description}\n");
        for turn in &state.turns {
            md.push_str(&format!("\n## 你\n\n{}\n\n## 助手\n\n", turn.user));
            if !turn.thinking.is_empty() {
                for line in turn.thinking.lines() {
                    md.push_str(&format!("> {line}\n"));
                }
                md.push('\n');
            }
            md.push_str(&turn.reply);
            md.push('\n');
        }
        drop(state);
        let mut response = Response::new(200, "text/markdown; charset=utf-8", md.into_bytes());
        response.headers.push((
            "Content-Disposition".to_string(),
            "attachment; filename=\"nncoss-chat.md\"".to_string(),
        ));
        response
            .headers
            .push(("Cache-Control".to_string(), "no-store".to_string()));
        if set_cookie {
            response
                .headers
                .push(("Set-Cookie".to_string(), set_cookie_header(&id)));
        }
        response.write(out)
    }

    /// `POST /retry`：重新生成上一轮回复（流式输出，保持零 JS）。
    fn retry(&self, cookie: Option<&str>, out: &mut dyn Write) -> io::Result<()> {
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let mut state = client.stop_and_wait();
        let Some(last) = state.turns.last().cloned() else {
            drop(state);
            return Response::redirect("/", cookie_header).write(out);
        };
        let history = state.turns.clone();
        state.turns.pop();
        let thinking = state.thinking.unwrap_or(self.options.thinking);
        let search = state.search.unwrap_or(self.search);
        let tools = state.tools.unwrap_or(self.tools);
        state.busy = true;
        state.serial += 1;
        state.stop = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&state.stop);
        let model = state.model.clone();
        let mut html = self.head(&state, true);
        html.push_str(&page::composer(
            state.serial,
            thinking,
            search,
            tools,
            true,
            self.hearing.is_some(),
            !state.turns.is_empty(),
        ));
        html.push_str(page::CONVERSATION_START);
        for (index, turn) in state.turns.iter().enumerate() {
            html.push_str(&page::turn(turn, &self.audio(index, turn, false)));
        }
        let index = state.turns.len();
        drop(state);
        html.push_str(&page::user(&last.user));
        let (streaming, start) = Streaming::start();
        html.push_str(&start);

        let (replies, pieces) = channel();
        let options = GenerationOptions {
            thinking,
            ..self.options
        };
        if !self.send_job(Job::Retry {
            client: id,
            model: model.map(|(path, _)| path),
            options,
            tools,
            history,
            stop: Arc::clone(&stop),
            replies,
        }) {
            let mut state = client.lock();
            state.turns.push(last);
            state.busy = false;
            drop(state);
            client.idle.notify_all();
            return Response::text(500, "推理线程已退出").write(out);
        }
        let mut alive = Response::stream_head(cookie_header)
            .write_head(out)
            .and_then(|()| out.write_all(html.as_bytes()))
            .and_then(|()| out.flush())
            .is_ok();
        let mut write = |text: &str| {
            if alive
                && out
                    .write_all(text.as_bytes())
                    .and_then(|()| out.flush())
                    .is_err()
            {
                alive = false;
                stop.store(true, Ordering::SeqCst);
            }
        };
        let mut streaming = streaming;
        loop {
            match pieces.recv() {
                Ok(Piece::Searched(result)) => write(&page::searched(&result)),
                Ok(Piece::Delta { thinking, text }) => write(&streaming.delta(thinking, &text)),
                Ok(Piece::Call(call)) => write(&streaming.tool_call(&call)),
                Ok(Piece::Output(text)) => write(&streaming.tool_output(&text)),
                Ok(Piece::Result(result)) => write(&streaming.tool_result(&result)),
                Ok(Piece::Done {
                    turn,
                    used,
                    capacity,
                }) => {
                    let autoplay = self.speech.as_ref().is_some_and(Speech::autoplay);
                    let end = streaming.finish(
                        &turn,
                        &self.audio(index, &turn, autoplay),
                        Some((used, capacity)),
                    );
                    client.finish(Some((*turn, used, capacity)));
                    write(&end);
                    write(page::PAGE_END);
                    break;
                }
                Ok(Piece::Failed(error)) => {
                    write(&streaming.fail(&error));
                    write(page::PAGE_END);
                    let mut state = client.lock();
                    state.turns.push(last);
                    state.busy = false;
                    drop(state);
                    client.idle.notify_all();
                    break;
                }
                Err(_) => {
                    write(&streaming.fail("推理线程已退出"));
                    write(page::PAGE_END);
                    let mut state = client.lock();
                    state.turns.push(last);
                    state.busy = false;
                    drop(state);
                    client.idle.notify_all();
                    break;
                }
            }
        }
        Ok(())
    }

    /// `/speech?turn=序号&key=摘要`：这个会话第几轮回答的语音（WAV，支持 Range）。
    fn speech(
        &self,
        request: &Request,
        cookie: Option<&str>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let Some(speech) = &self.speech else {
            return Response::text(404, "没有语音模型").write(out);
        };
        let query = request
            .target
            .split_once('?')
            .map_or("", |(_, query)| query);
        let field = |name| form_value(query.as_bytes(), name);
        let (Ok(Some(turn)), Ok(Some(key))) = (field("turn"), field("key")) else {
            return Response::text(400, "需要 turn 与 key").write(out);
        };
        let Ok(index) = turn.parse::<usize>() else {
            return Response::text(400, "turn 无效").write(out);
        };
        // 只读已有的会话，不新建。
        let client = cookie.and_then(valid_session_id).and_then(|id| {
            self.clients
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&id)
                .cloned()
        });
        let reply = client
            .and_then(|client| {
                client
                    .lock()
                    .turns
                    .get(index)
                    .map(|turn| turn.reply.clone())
            })
            .filter(|reply| format!("{:016x}", speech.key(reply)) == key);
        let Some(reply) = reply else {
            return Response::text(404, "这段回答已经不在对话中").write(out);
        };
        let wav = match speech.wav(&reply) {
            Ok(wav) => wav,
            Err(error) => return Response::text(500, &format!("朗读失败：{error}")).write(out),
        };
        let range = request
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("range"))
            .map(|(_, value)| value.as_str());
        Response::audio(&wav, range).write(out)
    }

    fn chat(&self, request: &Request, cookie: Option<&str>, out: &mut dyn Write) -> io::Result<()> {
        let Ok(form) = Form::parse(header(&request.headers, "content-type"), &request.body) else {
            return Response::text(400, "invalid form").write(out);
        };
        let field = |name| form.text(name);
        let (Ok(prompt), Ok(serial), Ok(think), Ok(search), Ok(tools)) = (
            field("prompt"),
            field("serial"),
            field("think"),
            field("search"),
            field("tools"),
        ) else {
            return Response::text(400, "invalid form").write(out);
        };
        if prompt
            .as_ref()
            .is_some_and(|prompt| prompt.len() > MAX_PROMPT_BYTES)
        {
            return Response::text(413, "提示词超过 4096 字节").write(out);
        }
        let (id, set_cookie, client) = self.client(cookie);
        let cookie_header = set_cookie.then(|| set_cookie_header(&id));
        let serial = serial.and_then(|serial| serial.parse::<u64>().ok());
        let mut prompt = prompt.unwrap_or_default().trim().to_string();
        // 语音：识别出的话接在输入的文字之后（旧页面重新提交时不识别）。
        let mut heard_notice = None;
        if let Some(audio) = form.file("audio") {
            if serial.is_none_or(|serial| serial == client.lock().serial) {
                let name = audio.filename.as_deref().unwrap_or("");
                let heard = match &self.hearing {
                    Some(hearing) => hearing.transcribe(name, &audio.value),
                    None => Err("没有语音识别模型（下载方法见 docs/models.md）".into()),
                };
                match heard {
                    Ok(heard) => {
                        if !prompt.is_empty() {
                            prompt.push('\n');
                        }
                        prompt.push_str(&heard.text);
                        heard_notice = Some(heard.notice);
                    }
                    Err(error) => {
                        let mut state = client.lock();
                        state.notice = Some(format!("语音识别失败：{error}"));
                        let html = self.page(&mut state);
                        return Response::html(200, html, cookie_header).write(out);
                    }
                }
            }
        }
        let prompt = prompt.as_str();
        let mut state = client.lock();
        // 空消息，或旧页面（刷新时重新提交）：只显示当前的对话。
        if prompt.is_empty() || serial.is_some_and(|serial| serial != state.serial) {
            let html = self.page(&mut state);
            return Response::html(200, html, cookie_header).write(out);
        }
        // 上一轮还在生成（另一个标签页或刚离开的页面）：先停下来。
        if state.busy {
            drop(state);
            state = client.stop_and_wait();
        }
        // 带序号的表单才有“思考”选项；没有序号时用启动参数。
        let thinking = if serial.is_some() {
            think.is_some()
        } else {
            self.options.thinking
        };
        let search = if serial.is_some() {
            search.is_some()
        } else {
            self.search
        };
        let tools = if serial.is_some() {
            tools.is_some()
        } else {
            self.tools
        };
        state.thinking = Some(thinking);
        state.search = Some(search);
        state.tools = Some(tools);
        state.busy = true;
        state.serial += 1;
        state.stop = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&state.stop);
        let history = state.turns.clone();
        let model = state.model.clone();
        let mut html = self.head(&state, true);
        html.push_str(&page::composer(
            state.serial,
            thinking,
            search,
            tools,
            true,
            self.hearing.is_some(),
            !state.turns.is_empty(),
        ));
        html.push_str(page::CONVERSATION_START);
        for (index, turn) in state.turns.iter().enumerate() {
            html.push_str(&page::turn(turn, &self.audio(index, turn, false)));
        }
        let index = state.turns.len();
        drop(state);
        if let Some(notice) = &heard_notice {
            html.push_str(&page::notice(notice));
        }
        html.push_str(&page::user(prompt));
        let (streaming, start) = Streaming::start();
        html.push_str(&start);

        let (replies, pieces) = channel();
        let options = GenerationOptions {
            thinking,
            ..self.options
        };
        if !self.send_job(Job::Send {
            client: id,
            model: model.map(|(path, _)| path),
            prompt: prompt.to_string(),
            search,
            tools,
            options,
            history,
            stop: Arc::clone(&stop),
            replies,
        }) {
            client.finish(None);
            return Response::text(500, "推理线程已退出").write(out);
        }
        // 浏览器断开后不再写，但仍等这一轮结束，把它记进历史。
        let mut alive = Response::stream_head(cookie_header)
            .write_head(out)
            .and_then(|()| out.write_all(html.as_bytes()))
            .and_then(|()| out.flush())
            .is_ok();
        let mut write = |text: &str| {
            if alive
                && out
                    .write_all(text.as_bytes())
                    .and_then(|()| out.flush())
                    .is_err()
            {
                alive = false;
                stop.store(true, Ordering::SeqCst);
            }
        };
        let mut streaming = streaming;
        loop {
            match pieces.recv() {
                Ok(Piece::Searched(result)) => write(&page::searched(&result)),
                Ok(Piece::Delta { thinking, text }) => write(&streaming.delta(thinking, &text)),
                Ok(Piece::Call(call)) => write(&streaming.tool_call(&call)),
                Ok(Piece::Output(text)) => write(&streaming.tool_output(&text)),
                Ok(Piece::Result(result)) => write(&streaming.tool_result(&result)),
                Ok(Piece::Done {
                    turn,
                    used,
                    capacity,
                }) => {
                    let autoplay = self.speech.as_ref().is_some_and(Speech::autoplay);
                    let end = streaming.finish(
                        &turn,
                        &self.audio(index, &turn, autoplay),
                        Some((used, capacity)),
                    );
                    // 先记进历史：页面上的语音（可能自动播放）随后就会来取这一轮。
                    client.finish(Some((*turn, used, capacity)));
                    write(&end);
                    write(page::PAGE_END);
                    break;
                }
                Ok(Piece::Failed(error)) => {
                    write(&streaming.fail(&error));
                    write(page::PAGE_END);
                    client.finish(None);
                    break;
                }
                Err(_) => {
                    write(&streaming.fail("推理线程已退出"));
                    write(page::PAGE_END);
                    client.finish(None);
                    break;
                }
            }
        }
        Ok(())
    }
}

fn valid_session_id(value: &str) -> Option<String> {
    let valid = !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_');
    valid.then(|| value.to_string())
}

fn set_cookie_header(id: &str) -> String {
    format!("{COOKIE_NAME}={id}; Path=/; HttpOnly; SameSite=Lax")
}

/// 请求头的值（名字已是小写）。
fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

fn request_cookie(headers: &[(String, String)]) -> Option<String> {
    headers
        .iter()
        .filter(|(name, _)| name == "cookie")
        .flat_map(|(_, value)| value.split(';'))
        .filter_map(|part| part.trim().split_once('='))
        .find_map(|(name, value)| {
            if name.trim() == COOKIE_NAME {
                valid_session_id(value.trim())
            } else {
                None
            }
        })
}

fn form_value(body: &[u8], key: &str) -> Result<Option<String>, ()> {
    Form::parse(None, body)?.text(key)
}

pub struct Request {
    pub method: String,
    pub target: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

struct Response {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status,
            headers: vec![
                ("Content-Type".to_string(), content_type.to_string()),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
                ("Referrer-Policy".to_string(), "no-referrer".to_string()),
                (
                    "Content-Security-Policy".to_string(),
                    CONTENT_SECURITY_POLICY.to_string(),
                ),
                ("X-Frame-Options".to_string(), "DENY".to_string()),
            ],
            body,
        }
    }

    fn text(status: u16, body: &str) -> Self {
        Self::new(
            status,
            "text/plain; charset=utf-8",
            body.as_bytes().to_vec(),
        )
    }

    fn html(status: u16, body: String, cookie: Option<String>) -> Self {
        let mut response = Self::new(status, "text/html; charset=utf-8", body.into_bytes());
        response
            .headers
            .push(("Cache-Control".to_string(), "no-store".to_string()));
        if let Some(cookie) = cookie {
            response.headers.push(("Set-Cookie".to_string(), cookie));
        }
        response
    }

    /// WAV 语音；`range` 为请求的 Range 头（只返回其中第一段）。
    fn audio(wav: &[u8], range: Option<&str>) -> Self {
        let total = wav.len();
        let (status, body, content_range) =
            match range.map(|range| speech::byte_range(range, total)) {
                None => (200, wav.to_vec(), None),
                Some(Ok((start, end))) => (
                    206,
                    wav[start..=end].to_vec(),
                    Some(format!("bytes {start}-{end}/{total}")),
                ),
                Some(Err(())) => (416, Vec::new(), Some(format!("bytes */{total}"))),
            };
        let mut response = Self::new(status, "audio/wav", body);
        response
            .headers
            .push(("Accept-Ranges".to_string(), "bytes".to_string()));
        // 地址中带着内容的摘要，同一个地址的内容不变。
        response.headers.push((
            "Cache-Control".to_string(),
            "private, max-age=86400".to_string(),
        ));
        if let Some(content_range) = content_range {
            response
                .headers
                .push(("Content-Range".to_string(), content_range));
        }
        response
    }

    /// 边生成边发的页面：响应头之后的内容由调用方写，以关闭连接结束。
    fn stream_head(cookie: Option<String>) -> Self {
        Self::html(200, String::new(), cookie)
    }

    fn redirect(location: &str, cookie: Option<String>) -> Self {
        let mut response = Self::new(303, "text/plain; charset=utf-8", Vec::new());
        response
            .headers
            .push(("Location".to_string(), location.to_string()));
        if let Some(cookie) = cookie {
            response.headers.push(("Set-Cookie".to_string(), cookie));
        }
        response
    }

    fn with_allow(mut self, allow: &str) -> Self {
        self.headers.push(("Allow".to_string(), allow.to_string()));
        self
    }

    fn status_line(&self) -> String {
        format!("HTTP/1.1 {} {}\r\n", self.status, reason(self.status))
    }

    fn header_block(&self) -> String {
        let mut head = self.status_line();
        for (name, value) in &self.headers {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head
    }

    /// 只写响应头（没有 Content-Length，以关闭连接结束）。
    fn write_head(&self, out: &mut dyn Write) -> io::Result<()> {
        let mut head = self.header_block();
        head.push_str("Connection: close\r\n\r\n");
        out.write_all(head.as_bytes())
    }

    fn write(&self, out: &mut dyn Write) -> io::Result<()> {
        let mut head = self.header_block();
        head.push_str(&format!(
            "Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.body.len()
        ));
        out.write_all(head.as_bytes())?;
        out.write_all(&self.body)?;
        out.flush()
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        206 => "Partial Content",
        303 => "See Other",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}

fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    limit: usize,
) -> Result<Option<Vec<u8>>, (u16, &'static str)> {
    let mut buffer = Vec::new();
    let read = reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut buffer)
        .map_err(|_| (400, "请求读取失败"))?;
    if read == 0 {
        return Ok(None);
    }
    if buffer.len() > limit {
        return Err((431, "请求行或请求头过长"));
    }
    Ok(Some(buffer))
}

fn read_request(stream: impl Read) -> Result<Request, (u16, &'static str)> {
    let mut reader = BufReader::new(stream);
    let request_line =
        read_line_bounded(&mut reader, MAX_REQUEST_LINE)?.ok_or((400, "请求为空"))?;
    let request_line = std::str::from_utf8(&request_line).map_err(|_| (400, "请求行编码无效"))?;
    let mut header_bytes = request_line.len();
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or((400, "请求行无效"))?
        .to_ascii_uppercase();
    let target = parts.next().ok_or((400, "请求行无效"))?.to_string();
    let version = parts.next().ok_or((400, "请求行无效"))?.to_string();
    if !version.starts_with("HTTP/1.") {
        return Err((400, "HTTP 版本无效"));
    }

    let mut headers = Vec::new();
    let mut content_length = 0usize;
    loop {
        let header =
            read_line_bounded(&mut reader, MAX_HEADER_LINE)?.ok_or((400, "请求头不完整"))?;
        header_bytes += header.len();
        if header_bytes > MAX_HEADERS {
            return Err((431, "请求头超过 16 KiB"));
        }
        let header = std::str::from_utf8(&header).map_err(|_| (400, "请求头编码无效"))?;
        let header = header.trim_end_matches(['\r', '\n']);
        if header.is_empty() {
            break;
        }
        let (name, value) = header.split_once(':').ok_or((400, "请求头无效"))?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim().to_string();
        if name == "content-length" {
            content_length = value
                .parse::<usize>()
                .map_err(|_| (400, "Content-Length 无效"))?;
        }
        headers.push((name, value));
    }

    // 只有发到 /chat 的 multipart 表单（带语音）可以更大。
    let upload = method == "POST"
        && target.split('?').next() == Some("/chat")
        && header(&headers, "content-type").is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        });
    if upload && content_length > MAX_UPLOAD {
        return Err((413, "语音文件超过 32 MiB"));
    }
    if !upload && content_length > MAX_BODY {
        return Err((413, "请求体超过 64 KiB"));
    }
    let mut body = vec![0u8; content_length];
    reader
        .read_exact(&mut body)
        .map_err(|_| (400, "请求体读取失败"))?;
    Ok(Request {
        method,
        target,
        headers,
        body,
    })
}

fn handle_connection(mut stream: TcpStream, app: &App) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    // 流式输出时每段都立即发出。
    let _ = stream.set_nodelay(true);
    match read_request(&mut stream) {
        Ok(request) => {
            let _ = app.respond(&request, &mut stream);
        }
        Err((status, message)) => {
            let _ = Response::text(status, message).write(&mut stream);
        }
    }
}

/// 命令行参数：本程序自己的几项，其余与 `nncoss-chat` 相同。
pub struct Options {
    pub host: String,
    pub port: u16,
    pub mock: bool,
    pub chat: Args,
}

pub fn usage() -> String {
    format!(
        "用法: nncoss web [选项]（或 nncoss-web）\n\n\
         本地浏览器对话界面，打开 http://127.0.0.1:8765/ 使用。\n\n选项:\n\
         \x20 --host <地址>          监听地址，默认 127.0.0.1\n\
         \x20 --port <端口>          监听端口，默认 8765\n\
         \x20 --mock                 不加载模型，回复“MOCK_REPLY:”加上提问（验收用）\n\
         {COMMON_OPTIONS}"
    )
}

/// 解析参数；`-h`／`--help` 时返回 None。
pub fn parse_args<I>(args: I) -> Result<Option<Options>, String>
where
    I: IntoIterator<Item = String>,
{
    let (mut host, mut port, mut mock) = ("127.0.0.1".to_string(), 8765u16, false);
    let mut rest = Vec::new();
    let mut args = args.into_iter();
    while let Some(argument) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{argument} 缺少参数值"));
        match argument.as_str() {
            "--host" => host = value()?,
            "--port" => {
                port = value()?
                    .parse()
                    .map_err(|_| "--port 必须是有效端口".to_string())?
            }
            "--mock" => mock = true,
            _ => rest.push(argument),
        }
    }
    let Some(chat) = nncoss_chat::options::parse(rest, false)? else {
        return Ok(None);
    };
    Ok(Some(Options {
        host,
        port,
        mock,
        chat,
    }))
}

pub fn serve(options: Options) -> Result<(), String> {
    if let Some(threads) = options.chat.threads {
        // 线程池第一次使用时读取 NNCOSS_THREADS；这里还没有推理线程。
        unsafe { std::env::set_var("NNCOSS_THREADS", threads.to_string()) };
    }
    let backend = if options.mock {
        Backend::Mock
    } else {
        eprintln!(
            "nncoss-web 正在加载模型 {}",
            options.chat.engine.model.display()
        );
        Backend::Engine(options.chat.engine.clone())
    };
    let device_options = options.chat.engine.device_options();
    let has_knowledge = options.chat.knowledge.is_some();
    let mut app = App::new_with_knowledge(
        backend,
        options.chat.system.clone(),
        options.chat.knowledge.clone(),
        options.chat.generation,
    )?;
    app.search = options.chat.search;
    app.tools = options.chat.tools || has_knowledge;
    if !options.mock {
        match nncoss_tts::find_model(std::path::Path::new(nncoss_tts::cli::MODEL_ROOT)) {
            Some(path) => {
                eprintln!(
                    "nncoss-web 可以朗读回答（{}，第一次播放时加载）",
                    path.display()
                );
                app.speech = Some(Speech::new_on(&path, options.chat.speak, device_options));
            }
            None if options.chat.speak => {
                return Err("--speak 需要 model/ 下的 Qwen3-TTS 模型（见 docs/models.md）".into());
            }
            None => {}
        }
        if let Some(path) =
            nncoss_asr::find_model(std::path::Path::new(nncoss_asr::cli::MODEL_ROOT))
        {
            eprintln!(
                "nncoss-web 可以识别语音输入（{}，第一次上传时加载）",
                path.display()
            );
            app.hearing = Some(Hearing::new_on(&path, device_options));
        }
    }
    let app = Arc::new(app);
    let listener = TcpListener::bind((options.host.as_str(), options.port))
        .map_err(|error| format!("无法绑定 {}:{}：{error}", options.host, options.port))?;
    eprintln!(
        "nncoss-web 已加载 {}，正在监听 http://{}:{}",
        app.description, options.host, options.port
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        let app = Arc::clone(&app);
        std::thread::spawn(move || handle_connection(stream, &app));
    }
    Ok(())
}

pub fn run_from_args<I>(args: I) -> Result<(), String>
where
    I: IntoIterator<Item = String>,
{
    match parse_args(args)? {
        Some(options) => serve(options),
        None => {
            println!("{}", usage());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
