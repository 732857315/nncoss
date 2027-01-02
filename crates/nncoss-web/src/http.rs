//! 底层 HTTP/1.1 请求解析、响应写出、Cookie 与安全路径校验辅助模块。

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nncoss_chat::Device;

use crate::form::Form;
use crate::shell::Theme;
use crate::speech;
use crate::vision_hub::VisionTab;
use crate::{
    CONTENT_SECURITY_POLICY, COOKIE_NAME, MAX_BODY, MAX_HEADER_LINE, MAX_HEADERS, MAX_REQUEST_LINE,
    MAX_UPLOAD, THEME_COOKIE,
};

pub(super) fn valid_session_id(value: &str) -> Option<String> {
    let valid = !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_');
    valid.then(|| value.to_string())
}

pub(super) fn set_cookie_header(id: &str) -> String {
    format!("{COOKIE_NAME}={id}; Path=/; HttpOnly; SameSite=Lax")
}

pub(super) fn set_theme_cookie(theme: Theme) -> String {
    format!(
        "{THEME_COOKIE}={}; Path=/; Max-Age=31536000; SameSite=Lax",
        theme.as_str()
    )
}

pub(super) fn request_theme(headers: &[(String, String)]) -> Theme {
    headers
        .iter()
        .filter(|(name, _)| name == "cookie")
        .flat_map(|(_, value)| value.split(';'))
        .filter_map(|part| part.trim().split_once('='))
        .find_map(|(name, value)| {
            if name.trim() == THEME_COOKIE {
                Some(Theme::parse(value))
            } else {
                None
            }
        })
        .unwrap_or_default()
}

/// 白名单校验站内跳转地址，彻底杜绝开放重定向。
pub(super) fn safe_next_path(raw: Option<&str>) -> &'static str {
    match raw.map(str::trim) {
        Some("/vision") => "/vision",
        Some("/vision?tab=stream") => "/vision?tab=stream",
        Some("/vision?tab=archive") => "/vision?tab=archive",
        Some("/audio") => "/audio",
        Some("/train") => "/train",
        Some("/models") => "/models",
        Some("/plugins") => "/plugins",
        _ => "/",
    }
}

pub(super) fn vision_tab_from_path(path: &str) -> VisionTab {
    match path {
        "/vision?tab=stream" => VisionTab::Stream,
        "/vision?tab=archive" => VisionTab::Archive,
        _ => VisionTab::Inspect,
    }
}

pub(super) fn parse_device_name(raw: &str) -> Option<Device> {
    match raw.trim() {
        "gpu" => Some(Device::Gpu),
        "hybrid" => Some(Device::Hybrid),
        "cpu" => Some(Device::Cpu),
        _ => None,
    }
}

pub(super) fn device_display_name(device: Device) -> &'static str {
    match device {
        Device::Gpu => "GPU",
        Device::Hybrid => "CPU+GPU 协同",
        Device::Cpu => "CPU",
    }
}

/// 请求头的值（名字已是小写）。
pub(super) fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

pub(super) fn request_cookie(headers: &[(String, String)]) -> Option<String> {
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

pub(super) fn form_value(body: &[u8], key: &str) -> Result<Option<String>, ()> {
    Form::parse(None, body)?.text(key)
}

pub struct Request {
    pub method: String,
    pub target: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

pub(super) struct Response {
    pub(super) status: u16,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
}

impl Response {
    pub(super) fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Self {
            status,
            headers: vec![
                ("Content-Type".to_string(), content_type.to_string()),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
                ("Referrer-Policy".to_string(), "same-origin".to_string()),
                (
                    "Content-Security-Policy".to_string(),
                    CONTENT_SECURITY_POLICY.to_string(),
                ),
                ("X-Frame-Options".to_string(), "DENY".to_string()),
            ],
            body,
        }
    }

    pub(super) fn text(status: u16, body: &str) -> Self {
        Self::new(
            status,
            "text/plain; charset=utf-8",
            body.as_bytes().to_vec(),
        )
    }

    pub(super) fn html(status: u16, body: String, cookie: Option<String>) -> Self {
        Self::html_with_policy(status, body, cookie, CONTENT_SECURITY_POLICY, "DENY")
    }

    pub(super) fn html_with_policy(
        status: u16,
        body: String,
        cookie: Option<String>,
        csp: &str,
        frame_options: &str,
    ) -> Self {
        let mut response = Self::new(status, "text/html; charset=utf-8", body.into_bytes());
        for (name, value) in &mut response.headers {
            if name == "Content-Security-Policy" {
                *value = csp.to_string();
            } else if name == "X-Frame-Options" {
                *value = frame_options.to_string();
            }
        }
        response
            .headers
            .push(("Cache-Control".to_string(), "no-store".to_string()));
        if let Some(cookie) = cookie {
            response.headers.push(("Set-Cookie".to_string(), cookie));
        }
        response
    }

    /// WAV 语音；`range` 为请求的 Range 头（只返回其中第一段）。
    pub(super) fn audio(wav: &[u8], range: Option<&str>) -> Self {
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
    pub(super) fn stream_head(cookie: Option<String>) -> Self {
        Self::html(200, String::new(), cookie)
    }

    pub(super) fn redirect(location: &str, cookie: Option<String>) -> Self {
        let mut response = Self::new(303, "text/plain; charset=utf-8", Vec::new());
        response
            .headers
            .push(("Location".to_string(), location.to_string()));
        if let Some(cookie) = cookie {
            response.headers.push(("Set-Cookie".to_string(), cookie));
        }
        response
    }

    pub(super) fn with_allow(mut self, allow: &str) -> Self {
        self.headers.push(("Allow".to_string(), allow.to_string()));
        self
    }

    pub(super) fn status_line(&self) -> String {
        format!("HTTP/1.1 {} {}\r\n", self.status, reason(self.status))
    }

    pub(super) fn header_block(&self) -> String {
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
    pub(super) fn write_head(&self, out: &mut dyn Write) -> io::Result<()> {
        let mut head = self.header_block();
        head.push_str("Connection: close\r\n\r\n");
        out.write_all(head.as_bytes())
    }

    pub(super) fn write(&self, out: &mut dyn Write) -> io::Result<()> {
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

pub(super) fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        206 => "Partial Content",
        303 => "See Other",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        416 => "Range Not Satisfiable",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

pub(super) fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    limit: usize,
) -> Result<Option<Vec<u8>>, (u16, &'static str)> {
    let mut buffer = Vec::new();
    let read = reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut buffer)
        .map_err(|err| {
            if err.kind() == io::ErrorKind::TimedOut {
                (408, "请求读取超时")
            } else {
                (400, "请求读取失败")
            }
        })?;
    if read == 0 {
        return Ok(None);
    }
    if buffer.len() > limit {
        return Err((431, "请求行或请求头过长"));
    }
    Ok(Some(buffer))
}

#[cfg(test)]
pub(super) fn read_request(stream: impl Read) -> Result<Request, (u16, &'static str)> {
    read_request_for(stream, None)
}

pub(super) fn read_request_for(
    stream: impl Read,
    app: Option<&super::App>,
) -> Result<Request, (u16, &'static str)> {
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
    let mut content_length: Option<usize> = None;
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
        if name == "transfer-encoding" {
            return Err((501, "暂不支持 Transfer-Encoding"));
        }
        if name == "content-length" {
            let parsed = value
                .parse::<usize>()
                .map_err(|_| (400, "Content-Length 无效"))?;
            if content_length.is_some() {
                return Err((400, "重复的 Content-Length 请求头"));
            }
            content_length = Some(parsed);
        }
        headers.push((name, value));
    }
    let content_length = content_length.unwrap_or(0);

    // Multipart uploads have their own size limit. A long text form needs a
    // reader session, established by server state rather than a form flag.
    let route = target.split('?').next();
    let upload = method == "POST"
        && matches!(
            route,
            Some("/chat" | "/vision/inspect" | "/vision/archive/import" | "/audio/asr")
        )
        && header(&headers, "content-type").is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        });
    if upload && content_length > MAX_UPLOAD {
        return Err((413, "上传文件超过 32 MiB"));
    }
    let mut request = Request {
        method,
        target,
        headers,
        body: Vec::new(),
    };
    if !upload && content_length > MAX_BODY {
        let Some(app) = app.filter(|_| {
            request.method == "POST"
                && request.target.split('?').next() == Some("/chat")
                && header(&request.headers, "content-type")
                    .unwrap_or("application/x-www-form-urlencoded")
                    .split(';')
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .eq_ignore_ascii_case("application/x-www-form-urlencoded")
        }) else {
            return Err((413, "请求体超过 64 KiB"));
        };
        app.check_request_origin(&request)?;
        if !app.reader_session(request_cookie(&request.headers).as_deref()) {
            return Err((413, "请求体超过 64 KiB"));
        }
        if content_length > super::MAX_READER_BODY {
            return Err((413, "阅读编码器表单过大"));
        }
    }
    // 按需增量读取请求体，避免仅凭头部 Content-Length 就预分配 32 MiB 内存。
    let mut body = Vec::with_capacity(content_length.min(MAX_BODY));
    reader
        .take(content_length as u64)
        .read_to_end(&mut body)
        .map_err(|err| {
            if err.kind() == io::ErrorKind::TimedOut {
                (408, "请求体读取超时")
            } else {
                (400, "请求体读取失败")
            }
        })?;
    if body.len() != content_length {
        return Err((400, "请求体读取不完整"));
    }
    request.body = body;
    Ok(request)
}

pub(super) struct DeadlineReader<'a> {
    pub(super) stream: &'a mut TcpStream,
    pub(super) deadline: Instant,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(remaining) = self.deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "请求总读取超时"));
        };
        let _ = self
            .stream
            .set_read_timeout(Some(remaining.max(Duration::from_millis(1))));
        self.stream.read(buf)
    }
}

pub(super) fn generate_session_secret() -> [u8; 32] {
    let mut hasher = nncoss_core::sha256::Sha256::new();
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let mut raw = [0u8; 32];
        if f.read_exact(&mut raw).is_ok() {
            hasher.update(&raw);
        }
    }
    for _ in 0..4 {
        let mut h = RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        hasher.update(&h.finish().to_le_bytes());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    hasher.update(&nanos.to_le_bytes());
    hasher.finalize()
}

pub(super) fn strip_host_port(authority: &str) -> &str {
    let trimmed = authority.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        trimmed.split(':').next().unwrap_or("")
    }
}
