//! 朗读前的文本处理：把 Markdown 回答变成适合朗读的纯文本，并按句切分（逐句合成，
//! 一句合成完就能先播放，长文本也不会超出模型的生成长度）。

/// 单句的字符数上限：超过时在逗号等处再切。
const MAX_SENTENCE: usize = 120;
/// 短于这个字符数的句子与下一句合并，避免过多零碎的短句。
const MIN_SENTENCE: usize = 6;

/// Markdown → 朗读用的纯文本：去掉代码块、表格分隔线、标题与列表记号、强调符号、链接地址
/// 与图片；行内代码保留文字。代码块整段略去（朗读代码没有意义）。
pub fn speakable(markdown: &str) -> String {
    let mut lines = Vec::new();
    let mut in_fence = false;
    for line in markdown.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        // 表格的分隔行（|---|:---:|）与水平线。
        if !trimmed.is_empty()
            && trimmed
                .chars()
                .all(|c| matches!(c, '|' | '-' | ':' | ' ' | '*' | '_' | '='))
        {
            continue;
        }
        let mut text = trimmed.trim_start_matches('#').trim_start();
        text = text.strip_prefix("> ").unwrap_or(text);
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = text.strip_prefix(marker) {
                text = rest;
            }
        }
        let text = strip_inline(text);
        let text = text.replace('|', "，");
        let text = text.trim_matches(|c: char| c == '，' || c.is_whitespace());
        if !text.is_empty() {
            lines.push(text.to_string());
        }
    }
    // 没有句末标点的行（标题、列表项）之后补一个句号，朗读时有停顿。
    let mut out = String::new();
    for line in lines {
        out.push_str(&line);
        if !line.ends_with(is_terminal) {
            out.push(if line.is_ascii() { '.' } else { '。' });
        }
        out.push(' ');
    }
    out.trim().to_string()
}

/// 去掉行内的 Markdown：强调符号、行内代码的反引号、链接 `[文字](地址)` 只留文字、图片与裸网址。
fn strip_inline(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        let c = chars[index];
        match c {
            '*' | '`' | '~' => index += 1,
            '_' if index + 1 < chars.len() && chars[index + 1] == '_' => index += 2,
            '!' if chars.get(index + 1) == Some(&'[') => {
                // 图片：整个略去。
                match link_end(&chars, index + 1) {
                    Some((_, end)) => index = end,
                    None => {
                        out.push(c);
                        index += 1;
                    }
                }
            }
            '[' => match link_end(&chars, index) {
                Some((label, end)) => {
                    out.extend(&chars[index + 1..label]);
                    index = end;
                }
                None => {
                    out.push(c);
                    index += 1;
                }
            },
            'h' if starts_with(&chars[index..], "http://")
                || starts_with(&chars[index..], "https://") =>
            {
                while index < chars.len() && !chars[index].is_whitespace() && !is_cjk(chars[index])
                {
                    index += 1;
                }
            }
            _ => {
                out.push(c);
                index += 1;
            }
        }
    }
    out
}

/// `[文字](地址)`：返回 (']' 的位置, ')' 之后的位置)。
fn link_end(chars: &[char], open: usize) -> Option<(usize, usize)> {
    let close = open + chars[open..].iter().position(|c| *c == ']')?;
    if chars.get(close + 1) != Some(&'(') {
        return None;
    }
    let end = close + 1 + chars[close + 1..].iter().position(|c| *c == ')')?;
    Some((close, end + 1))
}

fn starts_with(chars: &[char], prefix: &str) -> bool {
    prefix
        .chars()
        .enumerate()
        .all(|(index, c)| chars.get(index) == Some(&c))
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3000..=0x9fff | 0xff00..=0xffef)
}

fn is_terminal(c: char) -> bool {
    matches!(
        c,
        '。' | '！' | '？' | '!' | '?' | '.' | '；' | ';' | '…' | '：' | ':'
    )
}

fn is_soft_break(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '；' | ';' | '：' | ':')
}

/// 按句切分：句末标点（。！？!? 以及后跟空白的 .）与换行处断开；过长的句子在逗号处再切，
/// 过短的与下一句合并。只剩标点或空白的片段丢弃。
pub fn sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut current = String::new();
    for (index, c) in chars.iter().enumerate() {
        if *c == '\n' || *c == '\r' {
            push_piece(&mut pieces, &mut current);
            continue;
        }
        current.push(*c);
        let next = chars.get(index + 1).copied();
        let ends = match c {
            '。' | '！' | '？' | '!' | '?' | '…' => !matches!(
                next,
                Some('。' | '！' | '？' | '!' | '?' | '…' | '”' | '"' | '」' | '）' | ')')
            ),
            '.' => next.is_none_or(char::is_whitespace),
            '”' | '"' | '」' | '）' | ')' => {
                index > 0 && matches!(chars[index - 1], '。' | '！' | '？' | '!' | '?' | '…')
            }
            _ => false,
        };
        if ends {
            push_piece(&mut pieces, &mut current);
        }
    }
    push_piece(&mut pieces, &mut current);
    // 过长的句子在逗号等处切开。
    let mut split = Vec::new();
    for piece in pieces {
        if piece.chars().count() <= MAX_SENTENCE {
            split.push(piece);
            continue;
        }
        let mut part = String::new();
        for c in piece.chars() {
            part.push(c);
            let length = part.chars().count();
            if (is_soft_break(c) && length >= MAX_SENTENCE / 2) || length >= MAX_SENTENCE {
                push_piece(&mut split, &mut part);
            }
        }
        push_piece(&mut split, &mut part);
    }
    // 过短的句子并入前一句（放得下时），否则与下一句合并。
    let mut merged: Vec<String> = Vec::new();
    let mut carry = String::new();
    for piece in split {
        if carry.is_empty() && piece.chars().count() < MIN_SENTENCE {
            if let Some(last) = merged
                .last_mut()
                .filter(|last| last.chars().count() + piece.chars().count() <= MAX_SENTENCE)
            {
                join(last, &piece);
                continue;
            }
        }
        join(&mut carry, &piece);
        if carry.chars().count() >= MIN_SENTENCE {
            merged.push(std::mem::take(&mut carry));
        }
    }
    if !carry.is_empty() {
        match merged.last_mut() {
            Some(last) if last.chars().count() + carry.chars().count() <= MAX_SENTENCE => {
                join(last, &carry)
            }
            _ => merged.push(carry),
        }
    }
    merged
}

/// 接上一段：两边都是 ASCII（英文）时中间补一个空格。
fn join(target: &mut String, piece: &str) {
    if !target.is_empty() && target.is_ascii() && piece.is_ascii() {
        target.push(' ');
    }
    target.push_str(piece);
}

fn push_piece(pieces: &mut Vec<String>, current: &mut String) {
    let piece = current.trim();
    if piece.chars().any(char::is_alphanumeric) {
        pieces.push(piece.to_string());
    }
    current.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_becomes_plain_sentences() {
        let markdown = "# 标题\n\n这是**重点**，见[文档](https://example.com)。\n\n```rust\nfn main() {}\n```\n\n- 第一项\n- 第二项：`cargo build`\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![图](x.png)网址 https://a.b/c 结束。";
        let text = speakable(markdown);
        assert!(!text.contains("fn main"));
        assert!(!text.contains("**"));
        assert!(!text.contains("https"));
        assert!(!text.contains("x.png"));
        assert!(text.contains("这是重点，见文档。"));
        assert!(text.contains("第二项：cargo build。"));
        assert!(text.starts_with("标题。"));
    }

    #[test]
    fn splits_on_sentence_ends_and_merges_short_pieces() {
        let parts = sentences("你好。今天天气很好！我们去公园吧？好。Hello world. This is a test.");
        assert_eq!(
            parts,
            [
                "你好。今天天气很好！",
                "我们去公园吧？好。",
                "Hello world.",
                "This is a test."
            ]
        );
        assert!(sentences("。。。\n  \n").is_empty());
        let long = "很长的句子，".repeat(40);
        let parts = sentences(&long);
        assert!(parts.len() > 1);
        assert!(
            parts
                .iter()
                .all(|part| part.chars().count() <= MAX_SENTENCE)
        );
        assert_eq!(parts.concat(), long.trim_end_matches(char::is_whitespace));
    }

    #[test]
    fn keeps_decimal_points_and_closing_quotes_together() {
        assert_eq!(
            sentences("圆周率约为3.14，对吧？“是的。”他说这句话的时候很认真。"),
            ["圆周率约为3.14，对吧？“是的。”", "他说这句话的时候很认真。"]
        );
    }
}
