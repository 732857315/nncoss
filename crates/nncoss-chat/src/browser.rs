//! 浏览器工具：用 Chrome DevTools 协议（CDP）操作本机的 Chrome（或 Chromium、Edge）。
//!
//! - 用独立的配置目录（当前目录下的 `tmp/nncoss-browser`），不碰使用者自己的浏览器资料；
//!   默认显示窗口，能看到它在做什么；`NNCOSS_BROWSER_HEADLESS=1` 时不显示（实测搜索引擎对
//!   无窗口的浏览器常返回无关结果）。
//! - 只用 CDP 的 Target、Page、DOM 命令打开网页、读取 HTML，不在页面中执行脚本。
//! - 网站要求验证（验证码）时报错，由使用者在窗口中完成，不自动绕过。
//!
//! 浏览器的路径：环境变量 `NNCOSS_BROWSER`，否则在常见位置查找。

use std::collections::VecDeque;
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tungstenite::{Message, WebSocket};

/// 打开的一个网页：跳转后的网址与 HTML。
#[derive(Clone, Debug)]
pub struct Page {
    pub url: String,
    pub html: String,
}

/// 本机的 Chrome、Chromium 或 Edge。
pub fn find_browser() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("NNCOSS_BROWSER") {
        return Some(PathBuf::from(path));
    }
    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &[
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
    } else if cfg!(windows) {
        &[
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ]
    } else {
        &[
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/microsoft-edge",
        ]
    };
    candidates
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
}

/// 网页是否在要求验证（验证码、人机检查）。
pub fn needs_verification(page: &Page) -> bool {
    // 只看网址的路径：搜索词里出现 captcha 不算。
    let url = page
        .url
        .split('?')
        .next()
        .unwrap_or_default()
        .to_lowercase();
    let head: String = page
        .html
        .chars()
        .take(20_000)
        .collect::<String>()
        .to_lowercase();
    let full = page.url.to_lowercase();
    url.contains("captcha")
        || url.contains("antispider")
        || url.contains("ds_svcp")
        || full.contains("seccaptcha")
        || url.contains("wappass.baidu.com")
        || head.contains("g-recaptcha")
        || head.contains("cf-challenge")
        || head.contains("antispider")
        || (head.contains("captcha") && head.contains("<form"))
}

/// 一个由本工具启动的浏览器。
pub struct Browser {
    child: Child,
    socket: WebSocket<TcpStream>,
    next: u64,
    /// 读响应时顺带收到的事件。
    events: VecDeque<Value>,
    /// 可选 URL 安全守卫：启用 `Fetch.enable` 时自动拦截非公开地址，防止 SSRF。
    url_guard: Option<fn(&str) -> bool>,
}

impl Browser {
    /// 启动浏览器并连接它的调试端口。
    pub fn launch() -> Result<Self, String> {
        let program = find_browser()
            .ok_or("找不到 Chrome、Chromium 或 Edge；可以用环境变量 NNCOSS_BROWSER 指定浏览器")?;
        let directory = std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join("tmp/nncoss-browser");
        std::fs::create_dir_all(&directory)
            .map_err(|error| format!("无法创建 {}：{error}", directory.display()))?;
        let port_file = directory.join("DevToolsActivePort");
        let _ = std::fs::remove_file(&port_file);
        let mut command = Command::new(&program);
        command
            .arg("--remote-debugging-port=0")
            .arg(format!("--user-data-dir={}", directory.display()))
            .args([
                "--no-first-run",
                "--no-default-browser-check",
                "--window-size=1200,900",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if std::env::var_os("NNCOSS_BROWSER_HEADLESS").is_some_and(|value| value == "1") {
            command.arg("--headless=new");
        }
        command.arg("about:blank");
        let mut child = command
            .spawn()
            .map_err(|error| format!("无法启动 {}：{error}", program.display()))?;
        // 浏览器在配置目录里写下调试端口与路径。
        let started = Instant::now();
        let (port, path) = loop {
            if let Ok(text) = std::fs::read_to_string(&port_file) {
                let mut lines = text.lines();
                if let (Some(port), Some(path)) = (lines.next(), lines.next())
                    && let Ok(port) = port.trim().parse::<u16>()
                {
                    break (port, path.trim().to_string());
                }
            }
            if started.elapsed() > Duration::from_secs(20) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("浏览器没有在 20 秒内打开调试端口".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let stream = match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => stream,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("无法连接浏览器：{error}"));
            }
        };
        let (socket, _) = match tungstenite::client(format!("ws://127.0.0.1:{port}{path}"), stream)
        {
            Ok(pair) => pair,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("无法连接浏览器：{error}"));
            }
        };
        Ok(Self {
            child,
            socket,
            next: 0,
            events: VecDeque::new(),
            url_guard: None,
        })
    }

    fn send_nowait(&mut self, session: Option<&str>, method: &str, params: Value) {
        self.next += 1;
        let mut msg = json!({ "id": self.next, "method": method, "params": params });
        if let Some(s) = session {
            msg["sessionId"] = json!(s);
        }
        let _ = self.socket.send(Message::text(msg.to_string()));
    }

    fn maybe_handle_fetch_paused(&mut self, event: &Value) -> bool {
        if event["method"] != "Fetch.requestPaused" {
            return false;
        }
        let Some(request_id) = event["params"]["requestId"].as_str() else {
            return true;
        };
        let session = event["sessionId"].as_str();
        let url = event["params"]["request"]["url"].as_str().unwrap_or("");
        let allowed = match self.url_guard {
            Some(guard) => {
                url.starts_with("data:")
                    || url.starts_with("blob:")
                    || url == "about:blank"
                    || guard(url)
            }
            None => true,
        };
        if allowed {
            self.send_nowait(
                session,
                "Fetch.continueRequest",
                json!({ "requestId": request_id }),
            );
        } else {
            self.send_nowait(
                session,
                "Fetch.failRequest",
                json!({ "requestId": request_id, "errorReason": "AccessDenied" }),
            );
        }
        true
    }

    fn read(&mut self, deadline: Instant) -> Result<Value, String> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("等待浏览器超时".into());
        }
        let _ = self.socket.get_ref().set_read_timeout(Some(left));
        loop {
            match self.socket.read() {
                Ok(Message::Text(text)) => {
                    return serde_json::from_str(text.as_str()).map_err(|error| error.to_string());
                }
                Ok(Message::Close(_)) => return Err("浏览器关闭了连接".into()),
                Ok(_) => continue,
                Err(tungstenite::Error::Io(error))
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    return Err("等待浏览器超时".into());
                }
                Err(error) => return Err(format!("与浏览器的连接出错：{error}")),
            }
        }
    }

    /// 发一条 CDP 命令并等它的结果（期间收到的事件留着给 [`Browser::wait_event`]）。
    fn call(
        &mut self,
        session: Option<&str>,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        self.next += 1;
        let id = self.next;
        let mut message = json!({ "id": id, "method": method, "params": params });
        if let Some(session) = session {
            message["sessionId"] = json!(session);
        }
        self.socket
            .send(Message::text(message.to_string()))
            .map_err(|error| format!("与浏览器的连接出错：{error}"))?;
        let deadline = Instant::now() + timeout;
        loop {
            let value = self.read(deadline)?;
            if value.get("id").and_then(Value::as_u64) == Some(id) {
                if let Some(error) = value.get("error") {
                    return Err(format!("{method} 失败：{}", error["message"]));
                }
                return Ok(value["result"].clone());
            }
            if value.get("method").is_some() {
                if self.maybe_handle_fetch_paused(&value) {
                    continue;
                }
                if self.events.len() >= 256 {
                    self.events.pop_front();
                }
                self.events.push_back(value);
            }
        }
    }

    /// 等某个会话的某个事件。
    fn wait_event(&mut self, session: &str, method: &str, timeout: Duration) -> Result<(), String> {
        let matches = |value: &Value| {
            value["method"] == method && value["sessionId"].as_str() == Some(session)
        };
        if let Some(index) = self.events.iter().position(matches) {
            self.events.remove(index);
            return Ok(());
        }
        let deadline = Instant::now() + timeout;
        loop {
            let value = self.read(deadline)?;
            if matches(&value) {
                return Ok(());
            }
            if value.get("method").is_some() {
                if self.maybe_handle_fetch_paused(&value) {
                    continue;
                }
                if self.events.len() < 256 {
                    self.events.push_back(value);
                }
            }
        }
    }

    /// 在新标签页中打开网址，等页面加载完（最多 `timeout`），读回 HTML，关掉标签页。
    /// 连接被中断等临时的网络错误重试两次。
    pub fn fetch(&mut self, url: &str, timeout: Duration) -> Result<Page, String> {
        let mut result = self.fetch_once(url, timeout);
        for _ in 0..2 {
            match &result {
                Err(error)
                    if [
                        "ERR_CONNECTION_CLOSED",
                        "ERR_CONNECTION_RESET",
                        "ERR_TIMED_OUT",
                        "ERR_SSL",
                    ]
                    .iter()
                    .any(|code| error.contains(code)) =>
                {
                    std::thread::sleep(Duration::from_millis(500));
                    result = self.fetch_once(url, timeout);
                }
                _ => break,
            }
        }
        result
    }

    fn fetch_once(&mut self, url: &str, timeout: Duration) -> Result<Page, String> {
        let step = Duration::from_secs(10);
        let target = self.call(
            None,
            "Target.createTarget",
            json!({ "url": "about:blank" }),
            step,
        )?;
        let target = target["targetId"]
            .as_str()
            .ok_or("浏览器没有返回标签页")?
            .to_string();
        let result = self.load(&target, url, timeout);
        let _ = self.call(
            None,
            "Target.closeTarget",
            json!({ "targetId": target }),
            step,
        );
        self.events.clear();
        result
    }

    fn load(&mut self, target: &str, url: &str, timeout: Duration) -> Result<Page, String> {
        let step = Duration::from_secs(10);
        let attached = self.call(
            None,
            "Target.attachToTarget",
            json!({ "targetId": target, "flatten": true }),
            step,
        )?;
        let session = attached["sessionId"]
            .as_str()
            .ok_or("浏览器没有返回会话")?
            .to_string();
        self.call(Some(&session), "Page.enable", json!({}), step)?;
        let _ = self.call(
            Some(&session),
            "Emulation.setScriptExecutionDisabled",
            json!({ "value": true }),
            step,
        );
        let navigated = self.call(Some(&session), "Page.navigate", json!({ "url": url }), step)?;
        if let Some(error) = navigated["errorText"]
            .as_str()
            .filter(|error| !error.is_empty())
        {
            return Err(format!("打开 {url} 失败：{error}"));
        }
        // 加载超时也照样读：慢的网页往往正文已经出来了。
        let _ = self.wait_event(&session, "Page.loadEventFired", timeout);
        let document = self.call(
            Some(&session),
            "DOM.getDocument",
            json!({ "depth": 0 }),
            step,
        )?;
        let node = document["root"]["nodeId"].clone();
        let html = self.call(
            Some(&session),
            "DOM.getOuterHTML",
            json!({ "nodeId": node }),
            step,
        )?;
        if html["outerHTML"]
            .as_str()
            .is_some_and(|s| s.len() > (4 << 20))
        {
            return Err("网页 DOM 超过 4 MiB 上限".into());
        }
        let info = self.call(
            None,
            "Target.getTargetInfo",
            json!({ "targetId": target }),
            step,
        )?;
        Ok(Page {
            url: info["targetInfo"]["url"]
                .as_str()
                .unwrap_or(url)
                .to_string(),
            html: html["outerHTML"].as_str().unwrap_or_default().to_string(),
        })
    }
}

/// 可交互页面快照（标题、URL、正文摘要与带 CSS 选择器的可交互元素列表）。
#[derive(Clone, Debug)]
pub struct BrowserSnapshot {
    pub url: String,
    pub title: String,
    pub text: String,
    pub elements: Vec<InteractiveElement>,
}

/// 页面中提取出的可交互 HTML 元素（纯 Rust 扫描，无需向页面注入 JS）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteractiveElement {
    pub tag: String,
    pub selector: String,
    pub label: String,
    pub href: Option<String>,
}

/// 受控的持久化浏览器交互会话（支持打开、跳转、点击、输入、滚动、快照与截图）。
///
/// 安全边界：
/// - 全部导航与子请求经 CDP `Fetch.requestPaused` + [`crate::search::is_public_url`] 校验，
///   即使开启 `allow_js` 也无法访问内网/回环/元数据地址；
/// - 遇到验证码/人机校验页面直接返回错误，绝不自动绕过；
/// - 点击、输入与滚动全部通过 CDP `DOM` / `Input` 协议完成，不向网页注入脚本。
pub struct BrowserSession {
    browser: Browser,
    target_id: String,
    session_id: String,
}

impl BrowserSession {
    /// 启动受控浏览器并打开 `url`（`allow_js` 默认 `false`）。
    pub fn open(url: &str, allow_js: bool, timeout: Duration) -> Result<Self, String> {
        if !crate::search::is_public_url(url) {
            return Err(format!("拒绝访问非公开地址：{url}"));
        }
        let mut browser = Browser::launch()?;
        browser.url_guard = Some(crate::search::is_public_url);
        let step = Duration::from_secs(10);
        let target = browser.call(
            None,
            "Target.createTarget",
            json!({ "url": "about:blank" }),
            step,
        )?;
        let target_id = target["targetId"]
            .as_str()
            .ok_or("浏览器没有返回标签页")?
            .to_string();
        let attached = browser.call(
            None,
            "Target.attachToTarget",
            json!({ "targetId": target_id, "flatten": true }),
            step,
        )?;
        let session_id = attached["sessionId"]
            .as_str()
            .ok_or("浏览器没有返回会话")?
            .to_string();
        browser.call(Some(&session_id), "Page.enable", json!({}), step)?;
        browser.call(Some(&session_id), "DOM.enable", json!({}), step)?;
        browser.call(
            Some(&session_id),
            "Fetch.enable",
            json!({ "patterns": [{ "urlPattern": "*" }] }),
            step,
        )?;
        let _ = browser.call(
            Some(&session_id),
            "Emulation.setScriptExecutionDisabled",
            json!({ "value": !allow_js }),
            step,
        );
        let mut me = Self {
            browser,
            target_id,
            session_id,
        };
        me.navigate(url, timeout)?;
        Ok(me)
    }

    pub fn navigate(&mut self, url: &str, timeout: Duration) -> Result<String, String> {
        if !crate::search::is_public_url(url) {
            return Err(format!("拒绝访问非公开地址：{url}"));
        }
        let step = Duration::from_secs(10);
        let sid = self.session_id.clone();
        let nav = self
            .browser
            .call(Some(&sid), "Page.navigate", json!({ "url": url }), step)?;
        if let Some(err) = nav["errorText"].as_str().filter(|s| !s.is_empty()) {
            return Err(format!("导航到 {url} 失败：{err}"));
        }
        let _ = self
            .browser
            .wait_event(&sid, "Page.loadEventFired", timeout);
        self.current_url()
    }

    pub fn current_url(&mut self) -> Result<String, String> {
        let info = self.browser.call(
            None,
            "Target.getTargetInfo",
            json!({ "targetId": self.target_id }),
            Duration::from_secs(5),
        )?;
        Ok(info["targetInfo"]["url"].as_str().unwrap_or("").to_string())
    }

    fn locate_center(
        &mut self,
        selector: &str,
        timeout: Duration,
    ) -> Result<(u64, f64, f64), String> {
        let sid = self.session_id.clone();
        let doc = self.browser.call(
            Some(&sid),
            "DOM.getDocument",
            json!({ "depth": 0 }),
            timeout,
        )?;
        let root_id = doc["root"]["nodeId"]
            .as_u64()
            .ok_or("无法读取 DOM 根节点")?;
        let found = self.browser.call(
            Some(&sid),
            "DOM.querySelector",
            json!({ "nodeId": root_id, "selector": selector }),
            timeout,
        )?;
        let node_id = found["nodeId"].as_u64().unwrap_or(0);
        if node_id == 0 {
            return Err(format!("未找到匹配选择器“{selector}”的元素"));
        }
        let _ = self.browser.call(
            Some(&sid),
            "DOM.scrollIntoViewIfNeeded",
            json!({ "nodeId": node_id }),
            timeout,
        );
        let box_model = self.browser.call(
            Some(&sid),
            "DOM.getBoxModel",
            json!({ "nodeId": node_id }),
            timeout,
        )?;
        let quad = box_model["model"]["content"]
            .as_array()
            .filter(|a| a.len() >= 8)
            .ok_or_else(|| format!("元素“{selector}”不可见或无布局框"))?;
        let x = (quad[0].as_f64().unwrap_or(0.0)
            + quad[2].as_f64().unwrap_or(0.0)
            + quad[4].as_f64().unwrap_or(0.0)
            + quad[6].as_f64().unwrap_or(0.0))
            * 0.25;
        let y = (quad[1].as_f64().unwrap_or(0.0)
            + quad[3].as_f64().unwrap_or(0.0)
            + quad[5].as_f64().unwrap_or(0.0)
            + quad[7].as_f64().unwrap_or(0.0))
            * 0.25;
        Ok((node_id, x, y))
    }

    pub fn click_selector(
        &mut self,
        selector: &str,
        timeout: Duration,
    ) -> Result<(f64, f64), String> {
        let (_, x, y) = self.locate_center(selector, timeout)?;
        let sid = self.session_id.clone();
        self.browser.call(
            Some(&sid),
            "Input.dispatchMouseEvent",
            json!({ "type": "mouseMoved", "x": x, "y": y }),
            timeout,
        )?;
        self.browser.call(
            Some(&sid),
            "Input.dispatchMouseEvent",
            json!({ "type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1 }),
            timeout,
        )?;
        self.browser.call(
            Some(&sid),
            "Input.dispatchMouseEvent",
            json!({ "type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1 }),
            timeout,
        )?;
        Ok((x, y))
    }

    pub fn type_selector(
        &mut self,
        selector: &str,
        text: &str,
        submit: bool,
        timeout: Duration,
    ) -> Result<(), String> {
        let (node_id, _, _) = self.locate_center(selector, timeout)?;
        let sid = self.session_id.clone();
        self.browser.call(
            Some(&sid),
            "DOM.focus",
            json!({ "nodeId": node_id }),
            timeout,
        )?;
        self.browser.call(
            Some(&sid),
            "Input.insertText",
            json!({ "text": text }),
            timeout,
        )?;
        if submit {
            self.browser.call(
                Some(&sid),
                "Input.dispatchKeyEvent",
                json!({ "type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13 }),
                timeout,
            )?;
            self.browser.call(
                Some(&sid),
                "Input.dispatchKeyEvent",
                json!({ "type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13 }),
                timeout,
            )?;
        }
        Ok(())
    }

    pub fn scroll(&mut self, delta_x: f64, delta_y: f64, timeout: Duration) -> Result<(), String> {
        let sid = self.session_id.clone();
        self.browser.call(
            Some(&sid),
            "Input.dispatchMouseEvent",
            json!({
                "type": "mouseWheel",
                "x": 600.0,
                "y": 450.0,
                "deltaX": delta_x,
                "deltaY": delta_y,
            }),
            timeout,
        )?;
        Ok(())
    }

    pub fn snapshot(
        &mut self,
        max_chars: usize,
        timeout: Duration,
    ) -> Result<BrowserSnapshot, String> {
        let sid = self.session_id.clone();
        let doc = self.browser.call(
            Some(&sid),
            "DOM.getDocument",
            json!({ "depth": 0 }),
            timeout,
        )?;
        let root_id = doc["root"]["nodeId"].clone();
        let html_val = self.browser.call(
            Some(&sid),
            "DOM.getOuterHTML",
            json!({ "nodeId": root_id }),
            timeout,
        )?;
        let html = html_val["outerHTML"].as_str().unwrap_or_default();
        if html.len() > (4 << 20) {
            return Err("网页 DOM 超过 4 MiB 上限".into());
        }
        let url = self.current_url()?;
        let page = Page {
            url: url.clone(),
            html: html.to_string(),
        };
        if needs_verification(&page) {
            return Err(format!(
                "页面 {url} 需要人工完成验证码/人机验证，已停止自动操作"
            ));
        }
        let lower = html.to_ascii_lowercase();
        let title = lower
            .find("<title")
            .and_then(|s| lower[s..].find('>').map(|g| s + g + 1))
            .and_then(|body_start| {
                lower[body_start..]
                    .find("</title>")
                    .map(|e| crate::search::html_to_text(&html[body_start..body_start + e]))
            })
            .unwrap_or_default();
        let raw_text = crate::search::page_text(html);
        let text: String = raw_text.chars().take(max_chars).collect();
        let elements = extract_interactive_elements(html, 40);
        Ok(BrowserSnapshot {
            url,
            title,
            text,
            elements,
        })
    }

    pub fn screenshot(
        &mut self,
        filename: &str,
        timeout: Duration,
    ) -> Result<(PathBuf, usize), String> {
        let safe_name = sanitize_screenshot_name(filename);
        let dir = std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join("tmp/nncoss-browser");
        std::fs::create_dir_all(&dir).map_err(|e| format!("创建截图目录失败：{e}"))?;
        let path = dir.join(safe_name);
        let sid = self.session_id.clone();
        let res = self.browser.call(
            Some(&sid),
            "Page.captureScreenshot",
            json!({ "format": "png" }),
            timeout,
        )?;
        let b64 = res["data"].as_str().ok_or("浏览器未返回截图数据")?;
        let png = decode_base64(b64)?;
        if png.len() > (16 << 20) {
            return Err("截图超过 16 MiB 上限".into());
        }
        std::fs::write(&path, &png).map_err(|e| format!("保存截图失败：{e}"))?;
        Ok((path, png.len()))
    }
}

impl Drop for BrowserSession {
    fn drop(&mut self) {
        let _ = self.browser.call(
            None,
            "Target.closeTarget",
            json!({ "targetId": self.target_id }),
            Duration::from_secs(2),
        );
    }
}

pub fn sanitize_screenshot_name(raw: &str) -> String {
    let stem: String = raw
        .trim()
        .trim_end_matches(".png")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let stem = if stem.is_empty() {
        "capture".to_string()
    } else {
        stem
    };
    format!("{stem}.png")
}

/// 纯 Rust 轻量 HTML 扫描：提取可交互元素（`a`、`button`、`input`、`textarea`、`select`）。
pub fn extract_interactive_elements(html: &str, limit: usize) -> Vec<InteractiveElement> {
    fn attr(tag_body: &str, key: &str) -> Option<String> {
        let lower = tag_body.to_ascii_lowercase();
        let needle = format!("{key}=");
        let mut search = 0usize;
        while let Some(rel) = lower[search..].find(&needle) {
            let start = search + rel;
            let boundary = start == 0 || lower.as_bytes()[start - 1].is_ascii_whitespace();
            search = start + needle.len();
            if !boundary {
                continue;
            }
            let rest = tag_body[search..].trim_start();
            let val = if let Some(after) = rest.strip_prefix('"') {
                after.split('"').next()?
            } else if let Some(after) = rest.strip_prefix('\'') {
                after.split('\'').next()?
            } else {
                rest.split(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/')
                    .next()?
            };
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        None
    }
    let mut out = Vec::new();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    while i < bytes.len() && out.len() < limit {
        let Some(rel) = html[i..].find('<') else {
            break;
        };
        i += rel + 1;
        let Some(end_rel) = html[i..].find('>') else {
            break;
        };
        let body = &html[i..i + end_rel];
        i += end_rel + 1;
        let trimmed = body.trim_start();
        if trimmed.starts_with('/') || trimmed.starts_with('!') || trimmed.starts_with('?') {
            continue;
        }
        let tag_end = trimmed
            .find(|c: char| c.is_ascii_whitespace() || c == '/')
            .unwrap_or(trimmed.len());
        let tag = trimmed[..tag_end].to_ascii_lowercase();
        let tag_str: &str = match tag.as_str() {
            "a" => "a",
            "button" => "button",
            "input" => "input",
            "textarea" => "textarea",
            "select" => "select",
            _ => continue,
        };
        let attrs = &trimmed[tag_end..];
        let href = attr(attrs, "href");
        if tag_str == "a" && href.is_none() {
            continue;
        }
        if tag_str == "input"
            && attr(attrs, "type").is_some_and(|t| t.eq_ignore_ascii_case("hidden"))
        {
            continue;
        }
        let inner = if matches!(tag_str, "a" | "button") {
            let close = format!("</{tag_str}>");
            html[i..]
                .to_ascii_lowercase()
                .find(&close)
                .map(|p| crate::search::html_to_text(&html[i..i + p]))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let label = [
            inner.trim().to_string(),
            attr(attrs, "aria-label").unwrap_or_default(),
            attr(attrs, "placeholder").unwrap_or_default(),
            attr(attrs, "value").unwrap_or_default(),
            attr(attrs, "title").unwrap_or_default(),
            attr(attrs, "name").unwrap_or_default(),
        ]
        .into_iter()
        .find(|s| !s.is_empty())
        .unwrap_or_else(|| tag_str.to_string())
        .chars()
        .take(60)
        .collect();
        let selector = if let Some(id) = attr(attrs, "id").filter(|s| {
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        }) {
            format!("#{id}")
        } else if let Some(name) = attr(attrs, "name").filter(|s| {
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        }) {
            format!("{tag_str}[name=\"{name}\"]")
        } else {
            let n = counts.entry(tag_str).or_insert(0);
            *n += 1;
            if *n == 1 {
                tag_str.to_string()
            } else {
                format!("{tag_str}:nth-of-type({n})")
            }
        };
        out.push(InteractiveElement {
            tag: tag_str.to_string(),
            selector,
            label,
            href,
        });
    }
    out
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("Base64 长度无效".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks_exact(4) {
        let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
        let a = val(chunk[0]).ok_or("Base64 字符无效")?;
        let b = val(chunk[1]).ok_or("Base64 字符无效")?;
        let c = if chunk[2] == b'=' {
            0
        } else {
            val(chunk[2]).ok_or("Base64 字符无效")?
        };
        let d = if chunk[3] == b'=' {
            0
        } else {
            val(chunk[3]).ok_or("Base64 字符无效")?
        };
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((triple >> 16) & 0xff) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if pad == 0 {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

impl Drop for Browser {
    fn drop(&mut self) {
        let _ = self.call(None, "Browser.close", json!({}), Duration::from_secs(2));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_pages_are_recognised() {
        let page = |url: &str, html: &str| Page {
            url: url.into(),
            html: html.into(),
        };
        assert!(needs_verification(&page(
            "https://www.sogou.com/captcha/?m=1",
            ""
        )));
        assert!(needs_verification(&page(
            "https://example.com",
            "<form><div class=\"g-recaptcha\"></div></form>"
        )));
        assert!(needs_verification(&page(
            "https://bioc-static.cdn.bcebos.com/pages/ds_svcp.html?biocOrigin=https%3A%2F%2Fseccaptcha-gs.baidu.com",
            ""
        )));
        assert!(!needs_verification(&page(
            "https://www.bing.com/search?q=captcha",
            "<p>什么是 captcha</p>"
        )));
    }

    #[test]
    fn extracts_elements_sanitizes_and_decodes_base64() {
        let html = r#"<html><body>
            <a id="docs" href="https://example.com/docs">查看文档</a>
            <input type="hidden" name="csrf" value="abc">
            <input type="text" name="q" placeholder="搜索关键词">
            <button>提交</button>
        </body></html>"#;
        let elems = extract_interactive_elements(html, 10);
        assert_eq!(elems.len(), 3);
        assert_eq!(elems[0].selector, "#docs");
        assert_eq!(elems[0].label, "查看文档");
        assert_eq!(elems[1].selector, "input[name=\"q\"]");
        assert_eq!(elems[1].label, "搜索关键词");
        assert_eq!(elems[2].tag, "button");
        assert_eq!(
            sanitize_screenshot_name("../evil/shot 1.png"),
            "___evil_shot_1.png"
        );
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("YQ==").unwrap(), b"a");
    }
}
