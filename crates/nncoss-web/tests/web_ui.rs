//! 纯 Rust `nncoss-web` 实时 HTTP 端到端验收测试（完全替代原 `tools/check_web_ui.py`）。
//!
//! 零外部依赖，直接拉起编译产物 `nncoss-web --mock`，通过 `std::net::TcpStream` 完整检验：
//! `/healthz`、对话表单、连续多轮持久化、UTF-8 Unicode、XSS 转义、空提交无副作用、
//! `POST /reset` 重定向清史与多客户端 Cookie 会话隔离。

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ServerGuard(Child);

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Response {
    status: u16,
    path: String,
    headers: BTreeMap<String, String>,
    body: String,
}

struct Client {
    port: u16,
    cookies: BTreeMap<String, String>,
}

impl Client {
    fn new(port: u16) -> Self {
        Self {
            port,
            cookies: BTreeMap::new(),
        }
    }

    fn send_once(&mut self, method: &str, path: &str, body: Option<&[u8]>) -> Response {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .unwrap_or_else(|e| panic!("连接 127.0.0.1:{} 失败：{e}", self.port));
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
            self.port
        );
        if !self.cookies.is_empty() {
            let cookie_val: Vec<String> = self
                .cookies
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            req.push_str(&format!("Cookie: {}\r\n", cookie_val.join("; ")));
        }
        if let Some(bytes) = body {
            req.push_str("Content-Type: application/x-www-form-urlencoded\r\n");
            req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).unwrap();
            stream.write_all(bytes).unwrap();
        } else {
            req.push_str("\r\n");
            stream.write_all(req.as_bytes()).unwrap();
        }

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP 响应缺少头部结束符");
        let head = std::str::from_utf8(&raw[..split]).expect("HTTP 响应头不是 UTF-8");
        let body_raw = &raw[split + 4..];

        let mut lines = head.lines();
        let status_line = lines.next().expect("缺少状态行");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("缺少状态码")
            .parse()
            .expect("状态码不是整数");
        let mut headers = BTreeMap::new();
        let mut chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if key == "set-cookie" {
                    if let Some(pair) = val.split(';').next()
                        && let Some((ck, cv)) = pair.split_once('=')
                    {
                        self.cookies
                            .insert(ck.trim().to_string(), cv.trim().to_string());
                    }
                } else {
                    if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                        chunked = true;
                    }
                    headers.insert(key, val.to_string());
                }
            }
        }
        let body_bytes = if chunked {
            decode_chunked(body_raw)
        } else {
            body_raw.to_vec()
        };
        let body = String::from_utf8(body_bytes).expect("响应体不是有效 UTF-8");
        Response {
            status,
            path: path.to_string(),
            headers,
            body,
        }
    }

    fn request(&mut self, method: &str, path: &str, body: Option<&[u8]>) -> Response {
        let mut resp = self.send_once(method, path, body);
        let mut redirects = 0;
        while matches!(resp.status, 301 | 302 | 303 | 307 | 308) && redirects < 5 {
            let loc = resp
                .headers
                .get("location")
                .expect("重定向缺少 Location")
                .clone();
            resp = self.send_once("GET", &loc, None);
            redirects += 1;
        }
        resp
    }

    fn get(&mut self, path: &str) -> Response {
        self.request("GET", path, None)
    }

    fn post_prompt(&mut self, prompt: &str) -> Response {
        let encoded = format!("prompt={}", percent_encode(prompt));
        self.request("POST", "/chat", Some(encoded.as_bytes()))
    }

    fn reset(&mut self) -> Response {
        self.request("POST", "/reset", Some(b""))
    }
}

fn decode_chunked(mut data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = data.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&data[..pos]).unwrap().trim();
        let size = usize::from_str_radix(size_str.split(';').next().unwrap(), 16).unwrap();
        data = &data[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    out
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn html_unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&amp;", "&")
}

fn free_localhost_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_for_health(guard: &mut ServerGuard, port: u16) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = guard.0.try_wait() {
            panic!("nncoss-web 启动即退出：{status}");
        }
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(1)));
            let _ = s.write_all(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            );
            let mut raw = Vec::new();
            if s.read_to_end(&mut raw).is_ok()
                && raw.starts_with(b"HTTP/1.1 200")
                && raw.ends_with(b"\r\n\r\nok")
            {
                return;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("等待 /healthz 超时");
}

#[test]
fn live_web_ui_acceptance() {
    let port = free_localhost_port();
    let child = Command::new(env!("CARGO_BIN_EXE_nncoss-web"))
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--mock",
            "--decode",
            "4",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("启动 nncoss-web 失败");
    let mut guard = ServerGuard(child);
    wait_for_health(&mut guard, port);

    let mut client = Client::new(port);
    let initial = client.get("/");
    assert_eq!(initial.status, 200);
    let lower = initial.body.to_ascii_lowercase();
    assert!(
        lower.contains("<form")
            && lower.contains("method=\"post\"")
            && lower.contains("action=\"/chat\""),
        "首页应包含 POST /chat 表单"
    );

    let first = client.post_prompt("hello");
    assert_eq!(first.status, 200);
    let t1 = html_unescape(&first.body);
    assert!(t1.contains("hello") && t1.contains("MOCK_REPLY:hello"));

    let second = client.post_prompt("second-turn");
    assert_eq!(second.status, 200);
    let t2 = html_unescape(&second.body);
    for needle in [
        "hello",
        "MOCK_REPLY:hello",
        "second-turn",
        "MOCK_REPLY:second-turn",
    ] {
        assert!(t2.contains(needle), "缺少 {needle}");
    }

    let unicode = "你好，世界 🌍";
    let u_resp = client.post_prompt(unicode);
    assert_eq!(u_resp.status, 200);
    let tu = html_unescape(&u_resp.body);
    assert!(tu.contains(unicode) && tu.contains(&format!("MOCK_REPLY:{unicode}")));

    let xss = "<script>alert(1)</script>";
    let x_resp = client.post_prompt(xss);
    assert_eq!(x_resp.status, 200);
    assert!(!x_resp.body.contains(xss), "XSS 原文不应出现在 HTML 中");
    let tx = html_unescape(&x_resp.body);
    assert!(tx.contains(xss) && tx.contains(&format!("MOCK_REPLY:{xss}")));

    let before_empty = client.get("/");
    let empty = client.post_prompt("");
    assert_eq!(empty.status, 200);
    let after_empty = client.get("/");
    assert_eq!(
        before_empty.body, after_empty.body,
        "空提交不应改变对话历史"
    );

    let reset = client.reset();
    assert_eq!(reset.status, 200);
    assert_eq!(reset.path, "/");
    let tr = html_unescape(&reset.body);
    for gone in [
        "hello",
        "MOCK_REPLY:hello",
        "second-turn",
        "MOCK_REPLY:second-turn",
        unicode,
        xss,
    ] {
        assert!(!tr.contains(gone), "reset 后仍残留 {gone}");
    }

    // 多客户端 Cookie 会话隔离
    let mut client_a = Client::new(port);
    let mut client_b = Client::new(port);
    let pa = "CLIENT_A_9f47";
    let pb = "CLIENT_B_c218";
    let ra = client_a.post_prompt(pa);
    assert!(html_unescape(&ra.body).contains(&format!("MOCK_REPLY:{pa}")));
    let ib = client_b.get("/");
    assert!(!html_unescape(&ib.body).contains(pa));
    let rb = client_b.post_prompt(pb);
    let trb = html_unescape(&rb.body);
    assert!(trb.contains(&format!("MOCK_REPLY:{pb}")) && !trb.contains(pa));
    let ia = client_a.get("/");
    let tia = html_unescape(&ia.body);
    assert!(tia.contains(pa) && !tia.contains(pb));

    // 统一工作台其余工作区（单端口直达，零 JavaScript）
    for route in ["/vision", "/vision/panel", "/audio", "/models"] {
        let resp = client.get(route);
        assert_eq!(resp.status, 200, "route {route} 应返回 200");
        assert!(!resp.body.contains("<script"), "{route} 不得包含脚本标签");
    }
    let vision_status = client.get("/vision/status.json");
    assert_eq!(vision_status.status, 200);
    assert!(vision_status.body.contains("\"streaming\": false"));
}
