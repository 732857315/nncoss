//! 联网搜索：用搜索引擎找资料（先搜狗，失败或没有结果时用 Bing），取前几个网页的正文，
//! 整理成一段“参考资料”放进这一轮的提问，并记下来源。
//!
//! 引擎的选择来自实测：不带 Cookie 的请求，Bing 有时返回与搜索词无关的结果，百度要求验证，
//! DuckDuckGo 返回反爬验证；搜狗的结果相关，且每条结果带有真实网址（`data-url`）。
//!
//! 有 Chrome（或 Chromium、Edge）时用浏览器工具（[`crate::browser`]）打开搜索页与网页：
//! 不带 Cookie 的程序请求常被当成机器人，返回无关结果或验证码；没有浏览器时直接发 HTTP 请求。
//! 网站要求验证时报错，由使用者在浏览器窗口中完成，不自动绕过。请求中只有搜索词与要读的网址。

#[cfg(feature = "browser")]
use std::sync::Mutex;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use ureq::unversioned::{
    resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
    transport::{DefaultConnector, NextTimeout},
};

#[cfg(feature = "browser")]
use crate::browser::{Browser, Page, find_browser, needs_verification};

#[cfg(not(feature = "browser"))]
#[allow(dead_code)]
struct Page {
    url: String,
    html: String,
}

#[cfg(not(feature = "browser"))]
fn needs_verification(_page: &Page) -> bool {
    false
}

/// 一条搜索结果。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// 一轮的参考资料：放进提问的文字与来源。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grounding {
    pub query: String,
    pub sources: Vec<Source>,
    /// 放在提问前面的文字（含来源编号）。
    pub context: String,
}

/// 资料的总字数上限（约 2000 个 token）。
pub const CONTEXT_CHARS: usize = 2400;
/// 取正文的网页数。
pub const PAGES: usize = 2;
const RESULTS: usize = 6;
const ATTEMPTS: usize = 3;

/// 解码 HTML 实体（常见的命名实体与数字实体）。
pub fn unescape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        output.push_str(&rest[..start]);
        let after = &rest[start..];
        let end = after.find(';').filter(|end| *end <= 10);
        let decoded = end.and_then(|end| {
            let entity = &after[1..end];
            let character = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" | "ensp" | "emsp" => Some(' '),
                "middot" => Some('·'),
                _ => entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| {
                        entity
                            .strip_prefix('#')
                            .and_then(|digits| digits.parse().ok())
                    })
                    .and_then(char::from_u32),
            };
            character.map(|character| (character, end))
        });
        match decoded {
            Some((character, end)) => {
                output.push(character);
                rest = &after[end + 1..];
            }
            None => {
                output.push('&');
                rest = &after[1..];
            }
        }
    }
    output.push_str(rest);
    output
}

/// 去掉标签、解码实体、合并空白。
pub fn html_to_text(fragment: &str) -> String {
    let mut text = String::with_capacity(fragment.len());
    let mut in_tag = false;
    for character in fragment.chars() {
        match character {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                text.push(' ');
            }
            _ if !in_tag => text.push(character),
            _ => {}
        }
    }
    let text = unescape(&text);
    let mut collapsed = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    collapsed
}

/// `<tag ...>` 到对应的 `</tag>` 之间的各段内容（不处理嵌套的同名标签）。`open` 之后必须是
/// `>`、空白或 `/`，`<p` 不会匹配 `<pre>`。
fn elements<'a>(html: &'a str, open: &str, close: &str) -> Vec<&'a str> {
    let mut found = Vec::new();
    let mut rest = html;
    while let Some(start) = rest.find(open) {
        let after = &rest[start + open.len()..];
        if !after.starts_with(['>', ' ', '\t', '\n', '\r', '/']) {
            rest = after;
            continue;
        }
        let Some(body_start) = after.find('>') else {
            break;
        };
        let body = &after[body_start + 1..];
        let Some(end) = body.find(close) else {
            break;
        };
        found.push(&body[..end]);
        rest = &body[end + close.len()..];
    }
    found
}

/// 属性的值（双引号）。
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!("{name}=\"");
    let start = tag.find(&key)? + key.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

/// Bing 的跳转链接里 `u=a1<base64url>` 是真正的网址。
pub fn decode_bing_url(href: &str) -> String {
    let href = unescape(href);
    let encoded = href
        .split(['?', '&'])
        .find_map(|part| part.strip_prefix("u=a1"))
        .map(|value| value.trim_end_matches('='));
    let Some(encoded) = encoded else {
        return href;
    };
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut bytes = Vec::new();
    let (mut buffer, mut bits) = (0u32, 0u32);
    for byte in encoded.bytes() {
        let Some(value) = alphabet.iter().position(|candidate| *candidate == byte) else {
            return href;
        };
        buffer = (buffer << 6) | value as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    match String::from_utf8(bytes) {
        Ok(url) if url.starts_with("http") => url,
        _ => href,
    }
}

/// 解析 Bing 结果页：每个 `<li class="b_algo">` 的标题、网址与摘要。
pub fn parse_bing(html: &str) -> Vec<Source> {
    let mut sources = Vec::new();
    for item in elements(html, "<li class=\"b_algo\"", "</li>") {
        let Some(heading) = elements(item, "<h2", "</h2>").into_iter().next() else {
            continue;
        };
        let Some(link_start) = heading.find("<a ") else {
            continue;
        };
        let link = &heading[link_start..];
        let Some(href) = attribute(link, "href") else {
            continue;
        };
        let title = html_to_text(heading);
        let snippet = elements(item, "<p", "</p>")
            .into_iter()
            .map(html_to_text)
            .find(|text| !text.is_empty())
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        sources.push(Source {
            title,
            url: decode_bing_url(href),
            snippet,
        });
    }
    sources
}

/// 去掉 `open` 到 `close` 之间的部分（脚本、样式）。
fn remove_blocks(html: &str, open: &str, close: &str) -> String {
    let mut cleaned = String::with_capacity(html.len());
    let mut rest = html;
    while let Some(start) = rest.find(open) {
        cleaned.push_str(&rest[..start]);
        match rest[start..].find(close) {
            Some(end) => rest = &rest[start + end + close.len()..],
            None => {
                rest = "";
                break;
            }
        }
    }
    cleaned.push_str(rest);
    cleaned
}

/// 解析搜狗结果页：每个 `<div class="vrwrap">` 的标题（`h3.vr-title` 中的链接）、网址
/// （`data-url`，没有时用搜狗的跳转链接）与摘要（`space-txt` 等）。
pub fn parse_sogou(html: &str) -> Vec<Source> {
    const BLOCK: &str = "<div class=\"vrwrap\"";
    let mut sources = Vec::new();
    let starts: Vec<usize> = html.match_indices(BLOCK).map(|(index, _)| index).collect();
    for (number, &start) in starts.iter().enumerate() {
        let end = starts.get(number + 1).copied().unwrap_or(html.len());
        let block = &html[start..end];
        let Some(heading) = block.find("<h3 class=\"vr-title") else {
            continue;
        };
        let Some(link) = block[heading..].find("<a ").map(|offset| heading + offset) else {
            continue;
        };
        let Some(text_start) = block[link..].find('>').map(|offset| link + offset + 1) else {
            continue;
        };
        let Some(text_end) = block[text_start..]
            .find("</a>")
            .map(|offset| text_start + offset)
        else {
            continue;
        };
        let title = html_to_text(&block[text_start..text_end]);
        if title.is_empty() {
            continue;
        }
        let href = attribute(&block[link..text_start], "href").unwrap_or_default();
        let url = attribute(block, "data-url")
            .map(unescape)
            .filter(|url| url.starts_with("http"))
            .unwrap_or_else(|| {
                if href.starts_with('/') {
                    format!("https://www.sogou.com{}", unescape(href))
                } else {
                    unescape(href)
                }
            });
        let snippet = ["space-txt", "star-wiki", "text-layout"]
            .iter()
            .find_map(|class| {
                let at = block[text_end..].find(class)? + text_end;
                let body = block[at..].find('>')? + at + 1;
                // 摘要中有 <em> 等标签：到 </div> 或 </p> 为止。
                let close = ["</div>", "</p>"]
                    .iter()
                    .filter_map(|tag| block[body..].find(tag))
                    .min()?
                    + body;
                let text = html_to_text(&block[body..close]);
                (!text.is_empty()).then_some(text)
            })
            .unwrap_or_default();
        sources.push(Source {
            title,
            url,
            snippet,
        });
    }
    sources
}

/// 网页的正文：去掉脚本与样式后，各个 `<p>` 中的文字（太短的段落多是导航，跳过）。
pub fn page_text(html: &str) -> String {
    let cleaned = remove_blocks(
        &remove_blocks(html, "<script", "</script>"),
        "<style",
        "</style>",
    );
    let paragraphs: Vec<String> = elements(&cleaned, "<p", "</p>")
        .into_iter()
        .map(html_to_text)
        .filter(|text| text.chars().count() >= 20)
        .collect();
    paragraphs.join("\n")
}

/// 前 `limit` 个字符（按字符截断，不切开多字节字符）。
fn prefix(text: &str, limit: usize) -> &str {
    text.char_indices()
        .nth(limit)
        .map_or(text, |(index, _)| &text[..index])
}

/// 各个来源的编号列表：每个来源一段（标题、网址、摘要或正文摘录），总长约 `budget` 个字符。
pub fn listing(sources: &[Source], pages: &[String], budget: usize) -> String {
    let mut text = String::new();
    let per_source = budget / sources.len().max(1);
    for (index, source) in sources.iter().enumerate() {
        let body = pages
            .get(index)
            .filter(|text| !text.is_empty())
            .map(String::as_str)
            .unwrap_or(&source.snippet);
        let limit = per_source.saturating_sub(source.title.chars().count());
        text.push_str(&format!(
            "\n[{}] {}（{}）\n{}\n",
            index + 1,
            source.title,
            source.url,
            prefix(body, limit.max(40))
        ));
    }
    text
}

/// 整理成放进提问的资料：来源列表在前，回答的要求在后，总长不超过 `budget` 个字符。
pub fn build_context(query: &str, sources: &[Source], pages: &[String], budget: usize) -> String {
    format!(
        "以下是联网搜索“{query}”得到的资料（来自搜索引擎，可能不完整或有误）：\n{}\n\
         请参考这些资料回答下面的问题，用到资料时标出来源编号，如 [1]；资料与问题无关时照常回答。\n\n问题：",
        listing(sources, pages, budget)
    )
}

/// 网址是否可以交给工具打开：只接受 http／https，不接受本机与局域网的地址
/// （网页内容可能诱导模型去访问路由器等本地服务）。
pub fn is_public_url(url: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
    else {
        return false;
    };
    if rest.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'\\') {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(bracketed) = host.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host.split(':').next().unwrap_or("")
    }
    .trim_end_matches('.')
    .to_ascii_lowercase();
    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || !host.contains(['.', ':'])
    {
        return false;
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return is_public_ip(ip);
    }
    // 拒绝非点分十进制的纯数字/十六进制/八进制 IPv4 绕过写法。
    !host.split('.').all(|part| {
        !part.is_empty()
            && (part.bytes().all(|b| b.is_ascii_digit())
                || part.strip_prefix("0x").is_some_and(|hex| {
                    !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())
                }))
    })
}

fn is_public_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || a == 0
                || a >= 240
                || (a == 100 && (64..128).contains(&b)))
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_public_ip(std::net::IpAddr::V4(mapped));
            }
            let segs = v6.segments();
            // 拒绝 IPv4-compatible IPv6 (::/96) 与保留/多播/链路本地/ULA/回环地址。
            let is_v4_compat = segs[..6] == [0; 6] && (segs[6] != 0 || segs[7] > 1);
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_v4_compat
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfe80)
        }
    }
}

/// 除语法校验外再解析 DNS，确保所有解析结果均为公网 IP（防私网/元数据 SSRF）。
fn verify_public_dns(url: &str) -> Result<(), String> {
    if !is_public_url(url) {
        return Err("只能打开公网上的 http／https 网址".into());
    }
    let (default_port, rest) = if let Some(r) = url.strip_prefix("https://") {
        (443u16, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (80u16, r)
    } else {
        return Err("只支持 http／https 协议".into());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let (host, port) = if let Some(after) = host_port.strip_prefix('[') {
        let end = after.find(']').ok_or("无效的 IPv6 地址")?;
        let port = after[end + 1..]
            .strip_prefix(':')
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(default_port);
        (&after[..end], port)
    } else if let Some((h, p)) = host_port.rsplit_once(':') {
        (h, p.parse::<u16>().unwrap_or(default_port))
    } else {
        (host_port, default_port)
    };
    let host = host.trim_end_matches('.');
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return is_public_ip(ip)
            .then_some(())
            .ok_or_else(|| "拒绝访问非公网 IP".into());
    }
    let addrs = std::net::ToSocketAddrs::to_socket_addrs(&(host, port))
        .map_err(|e| format!("无法解析主机 {host}（拒绝访问以防绕过公网校验）：{e}"))?;
    let mut any = false;
    for addr in addrs {
        any = true;
        if !is_public_ip(addr.ip()) {
            return Err(format!("主机 {host} 解析到非公网地址，已拒绝访问"));
        }
    }
    any.then_some(())
        .ok_or_else(|| format!("主机 {host} 未解析到任何地址"))
}

fn resolve_redirect(base: &str, location: &str) -> Result<String, String> {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Ok(loc.to_string());
    }
    let (scheme, rest) = base.split_once("://").ok_or("基础 URL 无效")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if let Some(proto_rel) = loc.strip_prefix("//") {
        return Ok(format!("{scheme}://{proto_rel}"));
    }
    if loc.starts_with('/') {
        return Ok(format!("{scheme}://{authority}{loc}"));
    }
    let path_only = base.split(['?', '#']).next().unwrap_or(base);
    let prefix = match path_only.rfind('/') {
        Some(idx) if idx >= scheme.len() + 3 + authority.len() => &path_only[..=idx],
        _ => return Ok(format!("{scheme}://{authority}/{loc}")),
    };
    Ok(format!("{prefix}{loc}"))
}

// 无人值守的读取由连接器检查实际要连接的全部地址，避免检查之后再次解析 DNS。
#[derive(Debug)]
struct ReadingResolver;

fn reading_ip(ip: std::net::IpAddr) -> bool {
    if !is_public_ip(ip) {
        return false;
    }
    match ip {
        std::net::IpAddr::V4(v4) => {
            !v4.is_documentation()
                && !matches!(
                    v4.octets(),
                    [198, 18 | 19, ..] | [192, 0, 0, _] | [192, 88, 99, _]
                )
        }
        std::net::IpAddr::V6(v6) => {
            let [a, b, ..] = v6.segments();
            // 全球单播，排除协议分配、文档及 6to4 地址。
            a & 0xe000 == 0x2000
                && a != 0x2002
                && !(a == 0x2001 && (b < 0x200 || b == 0xdb8))
                && !(a == 0x3fff && b < 0x1000)
        }
    }
}

impl Resolver for ReadingResolver {
    fn resolve(
        &self,
        uri: &ureq::http::Uri,
        config: &ureq::config::Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let addrs = DefaultResolver::default().resolve(uri, config, timeout)?;
        if addrs.is_empty() || addrs.iter().any(|a| !reading_ip(a.ip()) || a.port() != 443) {
            return Err(ureq::Error::HostNotFound);
        }
        Ok(addrs)
    }
}

fn reading_url(url: &str) -> bool {
    if url.len() > 2048 || !url.starts_with("https://") || !is_public_url(url) {
        return false;
    }
    let Ok(uri) = url.parse::<ureq::http::Uri>() else {
        return false;
    };
    let Some(auth) = uri.authority() else {
        return false;
    };
    let host = auth.host();
    if auth.as_str().contains(['@', '%'])
        || !auth.as_str().is_ascii()
        || (auth.as_str() != host && auth.as_str().strip_suffix(":443") != Some(host))
    {
        return false;
    }
    match host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
        Ok(ip) => reading_ip(ip),
        Err(_) => host.split('.').all(|label| {
            !label.is_empty()
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        }),
    }
}

const READING_AGENT: &str = "nncoss-reading/0.1 (https://github.com/732857315/nncoss)";

fn reading_get(
    agent: &ureq::Agent,
    url: &str,
    redirects: usize,
    json: bool,
) -> Result<(String, String), String> {
    let mut current = url.to_owned();
    for hop in 0..=redirects {
        if !reading_url(&current) {
            return Err("只接受不含凭据的公网 HTTPS 地址".into());
        }
        let request = || {
            agent
                .get(&current)
                .header("User-Agent", READING_AGENT)
                .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.6")
                .call()
        };
        // 只重试传输中断，不重试 HTTP 拒绝、验证码或超时。
        let mut response = match request() {
            Err(ureq::Error::Io(_)) => request(),
            result => result,
        }
        .map_err(|e| e.to_string())?;
        if response.status().is_redirection() && hop < redirects {
            let location = response
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .ok_or("跳转缺少位置")?;
            current = resolve_redirect(&current, location)?;
            continue;
        }
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status().as_u16()));
        }
        let mime = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(';').next())
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let accepted = if json {
            mime == "application/json"
        } else {
            matches!(
                mime.as_str(),
                "text/html" | "application/xhtml+xml" | "text/plain"
            )
        };
        if !accepted {
            return Err("不是可读的网页或文本".into());
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(if json { 512 * 1024 } else { 1024 * 1024 })
            .read_to_vec()
            .map_err(|e| e.to_string())?;
        let body = String::from_utf8(bytes).map_err(|_| "正文编码无效")?;
        if body.contains('\0') {
            return Err("不是文本".into());
        }
        return Ok((mime, body));
    }
    Err("跳转次数过多".into())
}

fn encode_query(query: &str) -> String {
    query
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect()
}

fn parse_crossref(body: &str) -> Vec<Source> {
    let Ok(data) = serde_json::from_str::<serde_json::Value>(body) else {
        return Vec::new();
    };
    let Some(items) = data["message"]["items"].as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let url = item["URL"].as_str()?.strip_prefix("https://doi.org/10.")?;
            let title = html_to_text(item["title"].as_array()?.first()?.as_str()?);
            let snippet = html_to_text(item["abstract"].as_str()?);
            if snippet.is_empty() {
                return None;
            }
            Some(Source {
                title,
                url: format!("https://doi.org/10.{url}"),
                snippet,
            })
        })
        .collect()
}

fn relevant_sources(query: &str, sources: Vec<Source>) -> Vec<Source> {
    let query = query.to_lowercase();
    let terms: Vec<_> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    let mut results = Vec::new();
    for mut source in sources {
        if source.title.trim().is_empty()
            || !reading_url(&source.url)
            || source.url.starts_with("https://www.sogou.com/link?")
            || source.url.starts_with("https://www.bing.com/ck/")
            || results.iter().any(|s: &Source| s.url == source.url)
        {
            continue;
        }
        source.title = prefix(source.title.trim(), 256).to_owned();
        source.snippet = prefix(source.snippet.trim(), 1800).to_owned();
        let text = format!("{} {}", source.title, source.snippet).to_lowercase();
        let words: Vec<_> = text.split(|c: char| !c.is_alphanumeric()).collect();
        let matches = terms
            .iter()
            .filter(|term| {
                if term.is_ascii() {
                    words.contains(term)
                } else {
                    text.contains(**term)
                }
            })
            .count();
        if matches == 0 || matches * 3 < terms.len() * 2 {
            continue;
        }
        results.push(source);
        if results.len() == RESULTS {
            break;
        }
    }
    results
}

fn search_for_reading(
    query: &str,
    mut get: impl FnMut(&str, bool) -> Result<String, String>,
) -> Result<Vec<Source>, String> {
    let query = query.trim();
    if query.is_empty()
        || query.chars().count() > 100
        || query.chars().any(char::is_control)
        || !query.chars().any(char::is_alphanumeric)
    {
        return Err("检索词应为 1..100 字的单行文字".into());
    }
    let encoded = encode_query(query);
    let english = query.is_ascii();
    let locale = if english { "en-US" } else { "zh-Hans" };
    let bing = (
        "Bing",
        format!("https://www.bing.com/search?q={encoded}&setlang={locale}"),
        false,
        parse_bing as fn(&str) -> Vec<Source>,
    );
    let sogou = (
        "搜狗",
        format!("https://www.sogou.com/web?query={encoded}"),
        false,
        parse_sogou as fn(&str) -> Vec<Source>,
    );
    let crossref = (
        "Crossref",
        format!(
            "https://api.crossref.org/works?query.title={encoded}&filter=has-abstract:true&rows=6&select=title,abstract,URL"
        ),
        true,
        parse_crossref as fn(&str) -> Vec<Source>,
    );
    let engines = if english {
        [bing, crossref, sogou]
    } else {
        [sogou, bing, crossref]
    };
    let mut failures = Vec::new();
    for (engine, url, json, parse) in engines {
        match get(&url, json) {
            Ok(body) => {
                let results = relevant_sources(query, parse(&body));
                if !results.is_empty() {
                    return Ok(results);
                }
                failures.push(format!("{engine} 无相关结果"));
            }
            Err(e) => failures.push(format!("{engine}：{e}")),
        }
    }
    Err(failures.join("；"))
}

fn article_text(mime: &str, body: &str) -> Result<(String, String), String> {
    let (title, text) = if mime == "text/plain" {
        (String::new(), body.trim().to_owned())
    } else {
        let title = elements(body, "<title", "</title>")
            .first()
            .map(|t| html_to_text(t))
            .unwrap_or_default();
        let lower = title.to_ascii_lowercase();
        if [
            "captcha",
            "验证码",
            "安全验证",
            "just a moment",
            "verify you are human",
        ]
        .iter()
        .any(|&s| lower.contains(s))
        {
            return Err("网站要求验证".into());
        }
        (title, page_text(body))
    };
    if text.chars().count() < 20 || text.chars().any(|c| c.is_control() && !c.is_whitespace()) {
        return Err("未获取到可读正文".into());
    }
    Ok((
        prefix(&title, 200).to_owned(),
        prefix(&text, 12000).to_owned(),
    ))
}

/// 怎样取网页。
enum Fetcher {
    /// 直接发 HTTP 请求（失败时重试几次：网络不稳时 TLS 握手常常中断）。
    Http(ureq::Agent),
    /// 本机浏览器，第一次用到时启动，之后一直开着。
    #[cfg(feature = "browser")]
    Browser(Mutex<Option<Box<Browser>>>),
}

/// 搜索与取网页。
pub struct Searcher {
    fetcher: Fetcher,
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Searcher {
    /// 有浏览器时用浏览器，否则直接发 HTTP 请求；`NNCOSS_SEARCH_HTTP=1` 时总是直接请求。
    pub fn new() -> Self {
        #[cfg(feature = "browser")]
        {
            let http = std::env::var_os("NNCOSS_SEARCH_HTTP").is_some_and(|value| value == "1");
            if !http && find_browser().is_some() {
                return Self::with_browser();
            }
        }
        Self::with_http()
    }

    pub fn with_http() -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(12)))
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .user_agent("Mozilla/5.0")
            .build()
            .into();
        Self {
            fetcher: Fetcher::Http(agent),
        }
    }

    /// 供无人值守的资料读取使用。只使用同一 HTTP 客户端，保留公网检查，
    /// 不跟随跳转，不启动浏览器。交给调用方按来源校验 JSON 字段。
    pub fn public_json(&self, url: &str) -> Result<String, String> {
        if !url.starts_with("https://") {
            return Err("公开数据接口需要 HTTPS".into());
        }
        verify_public_dns(url)?;
        let agent = match &self.fetcher {
            Fetcher::Http(agent) => agent,
            #[cfg(feature = "browser")]
            Fetcher::Browser(_) => return Err("资料接口需要使用 HTTP 客户端".into()),
        };
        // 和网页读取一样，重试建立连接时的暂时失败。已收到状态码时交给宿主退避。
        let mut attempts = 0;
        let mut response = loop {
            attempts += 1;
            match agent
                .get(url)
                .header(
                    "User-Agent",
                    "nncoss-reading/0.1 (https://github.com/732857315/nncoss)",
                )
                .header("Accept", "application/json")
                .call()
            {
                Ok(response) => break response,
                Err(e) if attempts >= ATTEMPTS => return Err(e.to_string()),
                Err(_) => std::thread::sleep(Duration::from_millis(400 * attempts as u64)),
            }
        };
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status().as_u16()));
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(512 * 1024)
            .read_to_vec()
            .map_err(|e| e.to_string())?;
        let body = String::from_utf8(bytes).map_err(|_| "资料编码无效".to_string())?;
        if !body.trim_start().starts_with(['{', '[']) {
            return Err("未收到 JSON 对象或数组".into());
        }
        Ok(body)
    }

    #[cfg(feature = "browser")]
    pub fn with_browser() -> Self {
        Self {
            fetcher: Fetcher::Browser(Mutex::new(None)),
        }
    }

    /// 例如“浏览器”或“HTTP”。
    pub fn method(&self) -> &'static str {
        match self.fetcher {
            Fetcher::Http(_) => "HTTP",
            #[cfg(feature = "browser")]
            Fetcher::Browser(_) => "浏览器",
        }
    }

    fn fetch(&self, url: &str) -> Result<Page, String> {
        verify_public_dns(url)?;
        match &self.fetcher {
            Fetcher::Http(agent) => {
                let mut current = url.to_string();
                let mut last = String::new();
                for _hop in 0..=5 {
                    let mut hop_ok = None;
                    for _ in 0..ATTEMPTS {
                        match agent
                            .get(&current)
                            .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.6")
                            .call()
                        {
                            Ok(response) => {
                                hop_ok = Some(response);
                                break;
                            }
                            Err(error) => last = error.to_string(),
                        }
                    }
                    let Some(mut response) = hop_ok else {
                        return Err(last);
                    };
                    if response.status().is_redirection() {
                        let loc = response
                            .headers()
                            .get("location")
                            .and_then(|v| v.to_str().ok())
                            .ok_or("重定向缺少 Location 头")?;
                        let next = resolve_redirect(&current, loc)?;
                        verify_public_dns(&next)?;
                        current = next;
                        continue;
                    }
                    if !response.status().is_success() {
                        return Err(format!("HTTP {}", response.status().as_u16()));
                    }
                    let bytes = response
                        .body_mut()
                        .with_config()
                        .limit(4 << 20)
                        .read_to_vec()
                        .map_err(|error| error.to_string())?;
                    let html =
                        String::from_utf8(bytes).map_err(|_| "网页不是 UTF-8 编码".to_string())?;
                    return Ok(Page { url: current, html });
                }
                Err("重定向次数过多（超过 5 次）".into())
            }
            #[cfg(feature = "browser")]
            Fetcher::Browser(browser) => {
                let mut browser = browser
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if browser.is_none() {
                    *browser = Some(Box::new(Browser::launch()?));
                }
                let result = browser
                    .as_mut()
                    .expect("刚启动")
                    .fetch(url, Duration::from_secs(15));
                if result.is_err() {
                    // 连接可能断了：下次重新启动。
                    *browser = None;
                }
                let page = result?;
                if !page.url.is_empty() && page.url != url && !is_public_url(&page.url) {
                    return Err("浏览器重定向到了非公网地址，已拒绝读取".into());
                }
                Ok(page)
            }
        }
    }

    fn get(&self, url: &str) -> Result<String, String> {
        let page = self.fetch(url)?;
        if needs_verification(&page) {
            return Err(match self.fetcher {
                #[cfg(feature = "browser")]
                Fetcher::Browser(_) => {
                    "网站要求验证，请在打开的浏览器窗口中完成验证后再试".to_string()
                }
                Fetcher::Http(_) => "网站要求验证".to_string(),
            });
        }
        Ok(page.html)
    }

    fn reading_agent(&self) -> Result<ureq::Agent, String> {
        #[cfg(feature = "browser")]
        if matches!(&self.fetcher, Fetcher::Browser(_)) {
            return Err("后台阅读需要使用 HTTP 客户端".into());
        }
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(9)))
            .timeout_connect(Some(Duration::from_secs(4)))
            .timeout_resolve(Some(Duration::from_secs(3)))
            .https_only(true)
            .proxy(None)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .user_agent(READING_AGENT)
            .build();
        Ok(ureq::Agent::with_parts(
            config,
            DefaultConnector::default(),
            ReadingResolver,
        ))
    }

    /// 后台检索只取网页标题和摘要。无匹配时换用下一家，返回的链接仍须单独检查。
    pub fn search_reading(&self, query: &str) -> Result<Vec<Source>, String> {
        // 只向固定引擎提交编码后的查询，不跟随搜索站返回的跳转或结果链接。
        let agent = match &self.fetcher {
            Fetcher::Http(agent) => agent,
            #[cfg(feature = "browser")]
            Fetcher::Browser(_) => return Err("后台检索需要使用 HTTP 客户端".into()),
        };
        search_for_reading(query, |url, json| {
            verify_public_dns(url)?;
            reading_get(agent, url, 0, json).map(|(_, body)| body)
        })
    }

    /// 只取公开 HTML 或纯文本，最多两次经检查的 HTTPS 跳转，不运行页面脚本。
    pub fn read_public_article(&self, url: &str) -> Result<(String, String), String> {
        let agent = self.reading_agent()?;
        let (mime, body) = reading_get(&agent, url, 2, false)?;
        article_text(&mime, &body)
    }

    /// 搜索，返回前几条结果：先搜狗，失败或没有结果时用 Bing。
    pub fn search(&self, query: &str) -> Result<Vec<Source>, String> {
        let encoded = encode_query(query);
        let bing = (
            "Bing",
            format!("https://www.bing.com/search?q={encoded}&setlang=zh-Hans"),
            parse_bing as fn(&str) -> Vec<Source>,
        );
        let sogou = (
            "搜狗",
            format!("https://www.sogou.com/web?query={encoded}"),
            parse_sogou as fn(&str) -> Vec<Source>,
        );
        // 浏览器中 Bing 的结果相关；直接请求时 Bing 常返回无关结果，先用搜狗。
        let engines = match self.fetcher {
            #[cfg(feature = "browser")]
            Fetcher::Browser(_) => [bing, sogou],
            Fetcher::Http(_) => [sogou, bing],
        };
        let mut failures = Vec::new();
        for (name, url, parse) in engines {
            match self.get(&url) {
                Ok(html) => {
                    let mut sources = parse(&html);
                    if sources.is_empty() {
                        failures.push(format!("{name}没有解析到结果"));
                        continue;
                    }
                    sources.truncate(RESULTS);
                    return Ok(sources);
                }
                Err(error) => failures.push(format!("{name}：{error}")),
            }
        }
        Err(format!("搜索失败（{}）", failures.join("；")))
    }

    /// 搜索并取前 [`PAGES`] 个网页的正文：(截短的搜索词, 来源, 正文)。
    pub fn gather(&self, query: &str) -> Result<(String, Vec<Source>, Vec<String>), String> {
        let query = prefix(query.trim(), 100).to_string();
        let sources = self.search(&query)?;
        let pages: Vec<String> = sources
            .iter()
            .take(PAGES)
            .map(|source| {
                // 编号与来源一一对应：不打开的网页留空，用摘要。
                if !is_public_url(&source.url) {
                    return String::new();
                }
                self.get(&source.url)
                    .map(|html| page_text(&html))
                    .unwrap_or_default()
            })
            .collect();
        Ok((query, sources, pages))
    }

    /// 搜索并取前 [`PAGES`] 个网页的正文，整理成资料。
    pub fn ground(&self, query: &str) -> Result<Grounding, String> {
        let (query, sources, pages) = self.gather(query)?;
        let context = build_context(&query, &sources, &pages, CONTEXT_CHARS);
        Ok(Grounding {
            query,
            sources,
            context,
        })
    }

    /// 打开一个网页，返回标题与正文（只接受公网的 http／https 网址）。
    pub fn read(&self, url: &str) -> Result<(String, String), String> {
        if !is_public_url(url) {
            return Err("只能打开公网上的 http／https 网址".into());
        }
        let html = self.get(url)?;
        let title = elements(&html, "<title", "</title>")
            .first()
            .map(|title| html_to_text(title))
            .unwrap_or_default();
        let mut text = page_text(&html);
        if text.is_empty() {
            // 没有像样的段落：取整页的文字。
            let body = remove_blocks(
                &remove_blocks(&html, "<script", "</script>"),
                "<style",
                "</style>",
            );
            text = html_to_text(&body);
        }
        Ok((title, text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reading_rejects_local_credentials_and_non_https_before_connecting() {
        for url in [
            "http://example.org/",
            "https://user:pw@example.org/",
            "https://@example.org/",
            "https://example.org:8443/",
            "https://[::1]/",
            "https://127.0.0.1/admin",
            "https://localhost/",
            "https://192.0.2.3/",
            "https://example.org\\@localhost/",
        ] {
            assert!(!reading_url(url), "{url}");
        }
        assert!(reading_url("https://example.org:443/a?q=x"));
        assert!(reading_ip("8.8.8.8".parse().unwrap()));
        assert!(!reading_ip("100.64.0.7".parse().unwrap()));
        assert!(!reading_ip("2001:db8::1".parse().unwrap()));
        let redirect = resolve_redirect("https://example.org/", "//10.0.0.2/data").unwrap();
        assert!(!reading_url(&redirect));
    }

    #[test]
    fn reading_rejects_irrelevant_engines_before_using_a_real_doi() {
        let mut calls = 0;
        let found=search_for_reading("语言", |url,json| {
            calls+=1;
            assert!(url.contains("%E8%AF%AD%E8%A8%80"));
            match calls {
                1 => Err("HTTP 302".into()),
                2 => Ok(BING.into()),
                3 => {
                    assert!(json && url.starts_with("https://api.crossref.org/works?query.title="));
                    Ok(serde_json::json!({"message":{"items":[
                        {"title":["语言研究"],"abstract":"<jats:p>材料</jats:p>","URL":"https://doi.org/10.1234/test"},
                        {"title":["语言"],"abstract":"本地","URL":"https://localhost/test"},
                        {"title":["无关词"],"abstract":"无关","URL":"https://doi.org/10.1234/other"}
                    ]}}).to_string())
                }
                _=>unreachable!(),
            }
        }).unwrap();
        assert_eq!(calls, 3);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].url, "https://doi.org/10.1234/test");
        assert_eq!(found[0].snippet, "材料");
    }

    #[test]
    fn reading_never_invents_a_result_or_follows_injected_parameters() {
        assert!(search_for_reading("\n", |_, _| unreachable!()).is_err());
        assert!(
            search_for_reading("one&extra=2", |url, _| {
                assert!(url.contains("one%26extra%3D2"));
                Ok(BING.into())
            })
            .is_err()
        );
        assert!(relevant_sources("ample", parse_bing(BING)).is_empty());
        let mut calls = 0;
        let result = search_for_reading("example", |_, _| {
            calls += 1;
            Ok(BING.into())
        })
        .unwrap();
        assert_eq!((calls, result.len()), (1, 1));
    }

    #[test]
    fn reading_article_ignores_scripts_and_bounds_text() {
        let page = "<title>Title</title><script><p>This paragraph must never appear.</p></script><p>This is readable material for the reader.</p>";
        let (title, text) = article_text("text/html", page).unwrap();
        assert_eq!(title, "Title");
        assert_eq!(text, "This is readable material for the reader.");
        assert!(
            article_text(
                "text/html",
                "<title>CAPTCHA</title><p>This paragraph is not an article.</p>"
            )
            .is_err()
        );
        assert_eq!(
            article_text("text/plain", &"汉".repeat(13000))
                .unwrap()
                .1
                .chars()
                .count(),
            12000
        );
    }

    #[test]
    fn public_json_rejects_insecure_or_local_requests_before_fetch() {
        let client = Searcher::with_http();
        for url in [
            "http://example.org/data",
            "file:///data",
            "https://localhost/data",
            "https://127.0.0.1/data",
            "https://[::1]/data",
        ] {
            assert!(client.public_json(url).is_err());
        }
    }

    const BING: &str = r#"<ol id="b_results"><li class="b_algo" data-x="1"><div><h2><a target="_blank" href="https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;u=a1aHR0cHM6Ly96aC53aWtpcGVkaWEub3JnL3dpa2kv6ZW_5Z-O&amp;ntb=1">长城 - <strong>维基百科</strong></a></h2></div><div class="b_caption"><p class="b_lineclamp2">长城，又称万里长城，是中国古代的军事防御工事&nbsp;&amp;…</p></div></li><li class="b_algo"><h2><a href="https://example.com/a?b=1&amp;c=2">Example</a></h2><p>摘要</p></li><li class="b_ad"><h2><a href="x">广告</a></h2></li></ol>"#;

    #[test]
    fn bing_results_are_parsed_with_real_urls() {
        let sources = parse_bing(BING);
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[0].title, "长城 - 维基百科");
        assert_eq!(sources[0].url, "https://zh.wikipedia.org/wiki/长城");
        assert_eq!(
            sources[0].snippet,
            "长城，又称万里长城，是中国古代的军事防御工事 &…"
        );
        assert_eq!(sources[1].url, "https://example.com/a?b=1&c=2");
    }

    const SOGOU: &str = r#"<div class="vrwrap"> <div class="struct201102"> <h3 class="vr-title ellipsis " vrcid="title.ba18e87"> <a class=" " target="_blank" href="/link?url=hedJjaC291" ><em><!--red_beg-->2025年诺贝尔物理学奖<!--red_end--></em>解读:他们在宏观尺度重现“薛定谔的猫” </a> </h3> <div class="text-layout " > <div class="fz-mid space-txt" vrsid="otherLayout.013e5ad"> 北京时间10月7日,<em><!--red_beg-->2025年诺贝尔物理学奖<!--red_end--></em>正式公布,获奖者为约翰·克拉克(JohnClarke)... </div> </div> <div class="r-sech" data-url="https://m.cyol.com/gb/articles/2025-10/08/content_Bb2xMEflYb.html" data-rank="8"></div> </div></div><div class="vrwrap"><h3 class="vr-title"><a href="/link?url=abc&amp;x=1">没有真实网址</a></h3></div><div class="vrwrap"><p>不是结果</p></div>"#;

    #[test]
    fn sogou_results_are_parsed_with_real_urls() {
        let sources = parse_sogou(SOGOU);
        assert_eq!(sources.len(), 2);
        assert_eq!(
            sources[0].title,
            "2025年诺贝尔物理学奖 解读:他们在宏观尺度重现“薛定谔的猫”"
        );
        assert_eq!(
            sources[0].url,
            "https://m.cyol.com/gb/articles/2025-10/08/content_Bb2xMEflYb.html"
        );
        assert_eq!(
            sources[0].snippet,
            "北京时间10月7日, 2025年诺贝尔物理学奖 正式公布,获奖者为约翰·克拉克(JohnClarke)..."
        );
        assert_eq!(sources[1].url, "https://www.sogou.com/link?url=abc&x=1");
        assert_eq!(sources[1].snippet, "");
    }

    #[test]
    fn html_is_reduced_to_text() {
        assert_eq!(
            unescape("a&amp;b&lt;&#20013;&#x6587;&bogus;&"),
            "a&b<中文&bogus;&"
        );
        assert_eq!(html_to_text("<b>粗</b>  体\n<br/>文字"), "粗 体 文字");
        let page = "<html><style>p{}</style><script>var p = '<p>不是正文</p>';</script>\
                    <p>导航</p><p>长城是中国古代的军事防御工程，修筑的历史可上溯到西周时期。</p>\
                    <pre>代码块中的内容不是段落，长度也超过二十个字符了。</pre>\
                    <div><p class=\"x\">明长城西起嘉峪关，东至虎山，全长约 8851.8 千米。</p></div></html>";
        assert_eq!(
            page_text(page),
            "长城是中国古代的军事防御工程，修筑的历史可上溯到西周时期。\n明长城西起嘉峪关，东至虎山，全长约 8851.8 千米。"
        );
    }

    #[test]
    fn only_public_web_addresses_can_be_opened() {
        for url in [
            "https://zh.wikipedia.org/wiki/长城",
            "http://example.com:8080/a?b",
            "https://8.8.8.8/",
            "https://[2001:4860::8888]/",
        ] {
            assert!(is_public_url(url), "{url}");
        }
        for url in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "http://localhost:8765/",
            "http://127.0.0.1/",
            "http://192.168.1.1/admin",
            "http://10.0.0.8/",
            "http://172.20.1.1/",
            "http://169.254.169.254/latest",
            "http://[::1]/",
            "http://[fd00::1]/",
            "http://router/",
            "http://nas.local/",
            "http://user@127.0.0.1/",
            "https://",
        ] {
            assert!(!is_public_url(url), "{url}");
        }
    }

    #[test]
    fn the_context_lists_numbered_sources_within_the_budget() {
        let sources = parse_bing(BING);
        let pages = vec!["正文".repeat(1000), String::new()];
        let context = build_context("长城多长", &sources, &pages, 400);
        assert!(context.starts_with("以下是联网搜索“长城多长”得到的资料"));
        assert!(context.contains("[1] 长城 - 维基百科（https://zh.wikipedia.org/wiki/长城）"));
        assert!(context.contains("[2] Example（https://example.com/a?b=1&c=2）\n摘要"));
        assert!(context.ends_with("问题："));
        assert!(context.chars().count() < 600, "{}", context.chars().count());
    }
}
