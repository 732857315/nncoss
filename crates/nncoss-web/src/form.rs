//! 表单：`application/x-www-form-urlencoded`（只有文字）与 `multipart/form-data`（可以带
//! 上传的文件，见 RFC 7578）。

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &[u8]) -> Result<Vec<u8>, ()> {
    let mut output = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        match input[index] {
            b'+' => {
                output.push(b' ');
                index += 1;
            }
            b'%' => {
                if index + 2 >= input.len() {
                    return Err(());
                }
                let high = hex_value(input[index + 1]).ok_or(())?;
                let low = hex_value(input[index + 2]).ok_or(())?;
                output.push((high << 4) | low);
                index += 3;
            }
            byte => {
                output.push(byte);
                index += 1;
            }
        }
    }
    Ok(output)
}

pub struct Field {
    pub name: String,
    /// 文件的名字（文字字段为 None）。
    pub filename: Option<String>,
    pub value: Vec<u8>,
}

#[derive(Default)]
pub struct Form {
    fields: Vec<Field>,
}

/// `haystack[from..]` 中第一次出现 `needle` 的位置。
fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > haystack.len() || haystack.len() - from < needle.len() {
        return None;
    }
    let first = needle[0];
    let last_idx = needle.len() - 1;
    let last = needle[last_idx];
    let limit = haystack.len() - needle.len();
    let mut pos = from;
    while pos <= limit {
        let rel = haystack[pos..=limit].iter().position(|&b| b == first)?;
        let i = pos + rel;
        if haystack[i + last_idx] == last && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        pos = i + 1;
    }
    None
}

/// 头部的参数，例如 `form-data; name="a"; filename="b.wav"` 中的 name。
fn parameter(header: &str, key: &str) -> Option<String> {
    let mut rest = header;
    while let Some(index) = rest.find(';') {
        rest = rest[index + 1..].trim_start();
        let (name, value) = rest.split_once('=')?;
        let value = value.trim_start();
        let (value, after) = if let Some(quoted) = value.strip_prefix('"') {
            let mut text = String::new();
            let mut chars = quoted.char_indices();
            let mut end = quoted.len();
            while let Some((index, char)) = chars.next() {
                match char {
                    '\\' => text.extend(chars.next().map(|(_, char)| char)),
                    '"' => {
                        end = index + 1;
                        break;
                    }
                    other => text.push(other),
                }
            }
            (text, &quoted[end..])
        } else {
            let end = value.find(';').unwrap_or(value.len());
            (value[..end].trim().to_string(), &value[end..])
        };
        if name.trim().eq_ignore_ascii_case(key) {
            return Some(value);
        }
        rest = after;
    }
    None
}

impl Form {
    /// 按 Content-Type 解析请求体；没有 Content-Type 时按 urlencoded。
    pub fn parse(content_type: Option<&str>, body: &[u8]) -> Result<Self, ()> {
        let content_type = content_type.unwrap_or("application/x-www-form-urlencoded");
        let kind = content_type.split(';').next().unwrap_or("").trim();
        if kind.eq_ignore_ascii_case("multipart/form-data") {
            let boundary = parameter(content_type, "boundary").ok_or(())?;
            Self::multipart(body, &boundary)
        } else {
            Self::urlencoded(body)
        }
    }

    fn urlencoded(body: &[u8]) -> Result<Self, ()> {
        let mut fields = Vec::new();
        for pair in body.split(|byte| *byte == b'&') {
            if pair.is_empty() {
                continue;
            }
            // Bound field allocations when a large reader form has many '&'s.
            if body.len() > super::MAX_BODY && fields.len() >= 64 {
                return Err(());
            }
            let mut parts = pair.splitn(2, |byte| *byte == b'=');
            let name = percent_decode(parts.next().unwrap_or(&[]))?;
            let value = percent_decode(parts.next().unwrap_or(&[]))?;
            fields.push(Field {
                name: String::from_utf8(name).map_err(|_| ())?,
                filename: None,
                value,
            });
        }
        Ok(Self { fields })
    }

    fn multipart(body: &[u8], boundary: &str) -> Result<Self, ()> {
        if boundary.is_empty() || boundary.len() > 200 {
            return Err(());
        }
        let delimiter = format!("--{boundary}").into_bytes();
        let separator = format!("\r\n--{boundary}").into_bytes();
        // 第一个分隔行之前是可以忽略的前言。
        let mut position = if body.starts_with(&delimiter) {
            delimiter.len()
        } else {
            find(body, &separator, 0).ok_or(())? + separator.len()
        };
        const MAX_MULTIPART_FIELDS: usize = 64;
        let mut fields = Vec::new();
        loop {
            let rest = &body[position..];
            if rest.starts_with(b"--") {
                return Ok(Self { fields });
            }
            if fields.len() >= MAX_MULTIPART_FIELDS {
                return Err(());
            }
            // 分隔行之后可以有空白，然后换行。
            let line_end = find(body, b"\r\n", position).ok_or(())?;
            if body[position..line_end]
                .iter()
                .any(|byte| !matches!(byte, b' ' | b'\t'))
            {
                return Err(());
            }
            let headers_start = line_end + 2;
            let headers_end = find(body, b"\r\n\r\n", headers_start).ok_or(())?;
            let headers = std::str::from_utf8(&body[headers_start..headers_end]).map_err(|_| ())?;
            let content_start = headers_end + 4;
            let content_end = find(body, &separator, content_start).ok_or(())?;
            let disposition = headers
                .split("\r\n")
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-disposition"))
                .map(|(_, value)| value.trim())
                .ok_or(())?;
            if let Some(name) = parameter(disposition, "name") {
                fields.push(Field {
                    name,
                    filename: parameter(disposition, "filename"),
                    value: body[content_start..content_end].to_vec(),
                });
            }
            position = content_end + separator.len();
        }
    }

    fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|field| field.name == name)
    }

    /// 文字字段（不是 UTF-8 时为错误）。
    pub fn text(&self, name: &str) -> Result<Option<String>, ()> {
        self.field(name)
            .map(|field| String::from_utf8(field.value.clone()).map_err(|_| ()))
            .transpose()
    }

    /// 上传的文件；没有选择文件（内容为空）时为 None。
    pub fn file(&self, name: &str) -> Option<&Field> {
        self.field(name)
            .filter(|field| field.filename.is_some() && !field.value.is_empty())
    }

    /// 同一字段名下上传的全部非空文件（支持 `<input type="file" multiple>` 批量上传）。
    pub fn files(&self, name: &str) -> Vec<&Field> {
        self.fields
            .iter()
            .filter(|field| {
                field.name == name && field.filename.is_some() && !field.value.is_empty()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_urlencoded_and_multipart_forms() {
        let form = Form::parse(None, b"prompt=a+b%21&think=on").unwrap();
        assert_eq!(form.text("prompt").unwrap().as_deref(), Some("a b!"));
        assert_eq!(form.text("think").unwrap().as_deref(), Some("on"));
        assert_eq!(form.text("missing").unwrap(), None);
        assert!(
            Form::parse(None, b"prompt=%FF")
                .unwrap()
                .text("prompt")
                .is_err()
        );

        let body = b"ignored preamble\r\n--XyZ\r\n\
Content-Disposition: form-data; name=\"prompt\"\r\n\r\n\
\xe4\xbd\xa0\xe5\xa5\xbd\r\n\
--XyZ\r\n\
Content-Disposition: form-data; name=\"audio\"; filename=\"\xe5\xbd\x95\xe9\x9f\xb3 1.wav\"\r\n\
Content-Type: audio/wav\r\n\r\n\
RIFF\r\n--Xy\x00\xff\r\n\
--XyZ\r\n\
Content-Disposition: form-data; name=\"empty\"; filename=\"\"\r\n\
Content-Type: application/octet-stream\r\n\r\n\
\r\n\
--XyZ--\r\n";
        let form = Form::parse(Some("multipart/form-data; boundary=XyZ"), body).unwrap();
        assert_eq!(form.text("prompt").unwrap().as_deref(), Some("你好"));
        let audio = form.file("audio").unwrap();
        assert_eq!(audio.filename.as_deref(), Some("录音 1.wav"));
        assert_eq!(audio.value, b"RIFF\r\n--Xy\x00\xff");
        assert!(form.file("empty").is_none(), "没有选择文件");
        assert!(form.file("prompt").is_none(), "文字字段不是文件");

        let quoted = Form::parse(
            Some("multipart/form-data; boundary=\"a b\""),
            b"--a b\r\nContent-Disposition: form-data; name=x\r\n\r\n1\r\n--a b--",
        )
        .unwrap();
        assert_eq!(quoted.text("x").unwrap().as_deref(), Some("1"));
        for bad in [
            &b"no boundary at all"[..],
            b"--XyZ\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nunterminated",
            b"--XyZ\r\nX-Other: 1\r\n\r\nv\r\n--XyZ--",
        ] {
            assert!(
                Form::parse(Some("multipart/form-data; boundary=XyZ"), bad).is_err(),
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        assert!(Form::parse(Some("multipart/form-data"), b"").is_err());
    }
}
