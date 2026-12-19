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
        })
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
            if value.get("method").is_some() && self.events.len() < 256 {
                self.events.push_back(value);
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
}
