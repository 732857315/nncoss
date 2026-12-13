//! 把模型的回复（Markdown）渲染成 HTML 的一个安全子集：段落与换行、标题、列表、引用、分隔线、
//! 表格、代码块、行内代码与粗体。所有文字都先转义，不输出链接、图片与原始 HTML。

pub fn escape_html(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for character in input.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            _ => escaped.push(character),
        }
    }
    escaped
}

/// 行内：`代码` 与 **粗体**（粗体里还可以有代码）；没有配对的标记照原样显示。
fn inline(text: &str) -> String {
    let mut html = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('`') {
            if let Some(end) = after.find('`').filter(|end| *end > 0) {
                html.push_str("<code>");
                html.push_str(&escape_html(&after[..end]));
                html.push_str("</code>");
                rest = &after[end + 1..];
                continue;
            }
        }
        if let Some(after) = rest.strip_prefix("**") {
            if let Some(end) = after.find("**").filter(|end| *end > 0) {
                html.push_str("<strong>");
                html.push_str(&inline(&after[..end]));
                html.push_str("</strong>");
                rest = &after[end + 2..];
                continue;
            }
        }
        let next = rest
            .char_indices()
            .skip(1)
            .find(|(_, character)| *character == '`' || *character == '*')
            .map(|(index, _)| index)
            .unwrap_or(rest.len());
        html.push_str(&escape_html(&rest[..next]));
        rest = &rest[next..];
    }
    html
}

#[derive(PartialEq)]
enum Block {
    None,
    Paragraph,
    Unordered,
    Ordered,
    Quote,
}

/// 结束当前的块；列表的最后一项总是开着的（之后可能还有续行）。
fn close(html: &mut String, block: &mut Block) {
    html.push_str(match block {
        Block::None => "",
        Block::Paragraph => "</p>",
        Block::Unordered => "</li></ul>",
        Block::Ordered => "</li></ol>",
        Block::Quote => "</blockquote>",
    });
    *block = Block::None;
}

/// “12. 内容”的编号与内容部分。
fn ordered_item(line: &str) -> Option<(u32, &str)> {
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || digits > 9 {
        return None;
    }
    let number = line[..digits].parse().ok()?;
    let content = line[digits..]
        .strip_prefix(". ")
        .or_else(|| line[digits..].strip_prefix(") "))?;
    Some((number, content))
}

fn table_cells(line: &str) -> Vec<&str> {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    let line = line.strip_suffix('|').unwrap_or(line);
    line.split('|').map(str::trim).collect()
}

fn is_separator(line: &str) -> bool {
    let cells = table_cells(line);
    !cells.is_empty()
        && cells.iter().all(|cell| {
            let cell = cell.trim_matches(':');
            !cell.is_empty() && cell.chars().all(|character| character == '-')
        })
}

pub fn render(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut html = String::new();
    let mut block = Block::None;
    // 在 markdown／md 围栏里：模型常把整个回答包在里面，照常渲染，不当作代码。
    let mut in_markdown = false;
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        let trimmed = line.trim();
        if let Some(language) = trimmed.strip_prefix("```") {
            close(&mut html, &mut block);
            let language = language.trim();
            if in_markdown && language.is_empty() {
                in_markdown = false;
                index += 1;
                continue;
            }
            if !in_markdown && matches!(language, "markdown" | "md") {
                in_markdown = true;
                index += 1;
                continue;
            }
            let mut code = Vec::new();
            index += 1;
            while index < lines.len() && !lines[index].trim_start().starts_with("```") {
                code.push(lines[index]);
                index += 1;
            }
            index += 1;
            let lang_tag: String = language
                .split_whitespace()
                .next()
                .unwrap_or("")
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '_' | '#' | '.'))
                .take(24)
                .collect();
            if lang_tag.is_empty() {
                html.push_str("<pre><code>");
            } else {
                html.push_str(&format!(
                    "<pre data-lang=\"{}\"><code>",
                    escape_html(&lang_tag)
                ));
            }
            html.push_str(&escape_html(&code.join("\n")));
            html.push_str("</code></pre>");
            continue;
        }
        if trimmed.is_empty() {
            close(&mut html, &mut block);
            index += 1;
            continue;
        }
        if trimmed.starts_with('|') && index + 1 < lines.len() && is_separator(lines[index + 1]) {
            close(&mut html, &mut block);
            html.push_str("<table><thead><tr>");
            for cell in table_cells(trimmed) {
                html.push_str(&format!("<th>{}</th>", inline(cell)));
            }
            html.push_str("</tr></thead><tbody>");
            index += 2;
            while index < lines.len() && lines[index].trim().starts_with('|') {
                html.push_str("<tr>");
                for cell in table_cells(lines[index]) {
                    html.push_str(&format!("<td>{}</td>", inline(cell)));
                }
                html.push_str("</tr>");
                index += 1;
            }
            html.push_str("</tbody></table>");
            continue;
        }
        let hashes = trimmed
            .chars()
            .take_while(|character| *character == '#')
            .count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            close(&mut html, &mut block);
            let tag = if hashes <= 2 { "h4" } else { "h5" };
            html.push_str(&format!(
                "<{tag}>{}</{tag}>",
                inline(trimmed[hashes..].trim())
            ));
            index += 1;
            continue;
        }
        if matches!(trimmed, "---" | "***" | "___") {
            close(&mut html, &mut block);
            html.push_str("<hr>");
            index += 1;
            continue;
        }
        let mut start = 1;
        let (kind, content) = if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            (Block::Unordered, item)
        } else if let Some((number, item)) = ordered_item(trimmed) {
            start = number;
            (Block::Ordered, item)
        } else if let Some(quote) = trimmed.strip_prefix('>') {
            (Block::Quote, quote.trim_start())
        } else {
            (Block::Paragraph, trimmed)
        };
        let in_list = matches!(block, Block::Unordered | Block::Ordered);
        let indented = line.starts_with("  ") || line.starts_with('\t');
        if in_list && kind == Block::Paragraph && indented {
            // 列表项缩进的续行：仍在这一项里。
            html.push_str("<br>");
            html.push_str(&inline(content));
            index += 1;
            continue;
        }
        match (&block, &kind) {
            (Block::Unordered, Block::Unordered) | (Block::Ordered, Block::Ordered) => {
                html.push_str("</li>");
            }
            (Block::Paragraph, Block::Paragraph) | (Block::Quote, Block::Quote) => {
                html.push_str("<br>");
            }
            _ => {
                close(&mut html, &mut block);
                match kind {
                    Block::Unordered => html.push_str("<ul>"),
                    // 被空行或其他内容隔开的编号列表接着原来的编号。
                    Block::Ordered if start != 1 => {
                        html.push_str(&format!("<ol start=\"{start}\">"));
                    }
                    Block::Ordered => html.push_str("<ol>"),
                    Block::Quote => html.push_str("<blockquote>"),
                    _ => html.push_str("<p>"),
                }
                block = kind;
            }
        }
        if matches!(block, Block::Unordered | Block::Ordered) {
            html.push_str(&format!("<li>{}", inline(content)));
        } else {
            html.push_str(&inline(content));
        }
        index += 1;
    }
    close(&mut html, &mut block);
    html
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_and_inline_styles_render() {
        let html = render(
            "## 标题\n第一行\n第二行 **粗** `c<d`\n\n- 甲\n- 乙\n1. 一\n2) 二\n> 引用\n---\n| 名 | 值 |\n|---|:-:|\n| a | **b** |",
        );
        assert_eq!(
            html,
            "<h4>标题</h4><p>第一行<br>第二行 <strong>粗</strong> <code>c&lt;d</code></p>\
             <ul><li>甲</li><li>乙</li></ul><ol><li>一</li><li>二</li></ol>\
             <blockquote>引用</blockquote><hr>\
             <table><thead><tr><th>名</th><th>值</th></tr></thead>\
             <tbody><tr><td>a</td><td><strong>b</strong></td></tr></tbody></table>"
        );
    }

    #[test]
    fn code_blocks_are_escaped_and_markdown_fences_are_transparent() {
        assert_eq!(
            render("```rust\nlet a = \"<b>\";\n**不是粗体**\n```"),
            "<pre data-lang=\"rust\"><code>let a = &quot;&lt;b&gt;&quot;;\n**不是粗体**</code></pre>"
        );
        assert_eq!(
            render("```markdown\n- **甲**\n```\n结尾"),
            "<ul><li><strong>甲</strong></li></ul><p>结尾</p>"
        );
        // 没有结束的代码块到结尾为止。
        assert_eq!(render("```\na"), "<pre><code>a</code></pre>");
    }

    #[test]
    fn numbered_items_keep_their_numbers_and_continuation_lines() {
        assert_eq!(
            render("12. **大暑**  \n    热量达到顶峰。\n\n13. **立秋**\n    气温下降"),
            "<ol start=\"12\"><li><strong>大暑</strong><br>热量达到顶峰。</li></ol>\
             <ol start=\"13\"><li><strong>立秋</strong><br>气温下降</li></ol>"
        );
        assert_eq!(
            render("- 甲\n  续\n不缩进"),
            "<ul><li>甲<br>续</li></ul><p>不缩进</p>"
        );
    }

    #[test]
    fn nothing_unescaped_gets_through() {
        for attack in [
            "<script>alert(1)</script>",
            "**<img src=x onerror=alert(1)>**",
            "`</code><script>`",
            "| <b> |\n|---|\n| <i> |",
            "[链接](javascript:alert(1)) <a href=x>",
        ] {
            let html = render(attack);
            assert!(!html.contains("<script"), "{html}");
            assert!(!html.contains("<img"), "{html}");
            assert!(!html.contains("<a "), "{html}");
            assert!(!html.contains("<b>") && !html.contains("<i>"), "{html}");
        }
        assert_eq!(render("*单* 2*3"), "<p>*单* 2*3</p>");
    }
}
