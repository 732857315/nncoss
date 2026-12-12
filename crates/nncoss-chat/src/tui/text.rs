//! 把消息排成终端上的行：简单的 Markdown（标题、列表、粗体、行内代码、代码块）与按显示宽度换行。

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthChar;

/// 带样式的字符。
pub type Cell = (char, Style);

pub fn cells(text: &str, style: Style) -> Vec<Cell> {
    text.chars().map(|character| (character, style)).collect()
}

/// 逐行解析 Markdown；代码块跨行，所以要记住是否在代码块里。
#[derive(Default)]
pub struct Markdown {
    in_code: bool,
    /// 在标为 markdown／md 的围栏里：模型常把整个回答包在里面，按 Markdown 显示，不当作代码。
    in_markdown: bool,
}

impl Markdown {
    /// 一行原文排成带样式的字符；None 表示这一行不显示（markdown 围栏本身）。
    pub fn line(&mut self, raw: &str, base: Style) -> Option<Vec<Cell>> {
        let trimmed = raw.trim_start();
        if let Some(language) = trimmed.strip_prefix("```") {
            let language = language.trim();
            if !self.in_code {
                if !self.in_markdown && matches!(language, "markdown" | "md") {
                    self.in_markdown = true;
                    return None;
                }
                if self.in_markdown && language.is_empty() {
                    self.in_markdown = false;
                    return None;
                }
            }
            self.in_code = !self.in_code;
            return Some(cells(raw, base.add_modifier(Modifier::DIM)));
        }
        Some(self.content(raw, trimmed, base))
    }

    fn content(&self, raw: &str, trimmed: &str, base: Style) -> Vec<Cell> {
        if self.in_code {
            return cells(raw, base.fg(Color::Yellow));
        }
        let hashes = trimmed
            .chars()
            .take_while(|character| *character == '#')
            .count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            return inline(trimmed[hashes..].trim(), base.add_modifier(Modifier::BOLD));
        }
        // 分隔线（---、***、___）。
        if is_horizontal_rule(trimmed) {
            return cells("────────────────────────", base.add_modifier(Modifier::DIM));
        }
        let indent = &raw[..raw.len() - trimmed.len()];
        // 引用块（> ...）。
        if let Some(rest) = trimmed
            .strip_prefix("> ")
            .or_else(|| (trimmed == ">").then_some(""))
        {
            let dim = base.add_modifier(Modifier::DIM);
            let mut out = cells(indent, base);
            out.extend(cells("│ ", dim));
            out.extend(inline(rest, dim.add_modifier(Modifier::ITALIC)));
            return out;
        }
        if let Some(rest) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let mut out = cells(indent, base);
            out.extend(cells("• ", base));
            out.extend(inline(rest, base));
            return out;
        }
        inline(raw, base)
    }
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let mut marker = None;
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch == ' ' {
            continue;
        }
        if matches!(ch, '-' | '*' | '_') {
            if marker.is_some_and(|prev| prev != ch) {
                return false;
            }
            marker = Some(ch);
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

/// 行内的 **粗体** 与 `代码`；没有配对的标记照原样显示。
fn inline(text: &str, base: Style) -> Vec<Cell> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("**") {
            if let Some(end) = after.find("**").filter(|end| *end > 0) {
                out.extend(cells(&after[..end], base.add_modifier(Modifier::BOLD)));
                rest = &after[end + 2..];
                continue;
            }
        }
        if let Some(after) = rest.strip_prefix('`') {
            if let Some(end) = after.find('`').filter(|end| *end > 0) {
                out.extend(cells(&after[..end], base.fg(Color::Yellow)));
                rest = &after[end + 1..];
                continue;
            }
        }
        let next = rest
            .char_indices()
            .skip(1)
            .find(|(_, character)| *character == '*' || *character == '`')
            .map(|(index, _)| index)
            .unwrap_or(rest.len());
        out.extend(cells(&rest[..next], base));
        rest = &rest[next..];
    }
    out
}

fn width_of(character: char) -> usize {
    character.width().unwrap_or(0)
}

/// 按显示宽度换行，每行前面加 `indent`。ASCII 的单词尽量不拆开，中文等宽字符可以在任意处断开；
/// 换行处的空格不显示。空的输入得到一个只有缩进的行。
pub fn wrap(cells: &[Cell], width: usize, indent: &[Cell]) -> Vec<Line<'static>> {
    let indent_width: usize = indent
        .iter()
        .map(|(character, _)| width_of(*character))
        .sum();
    let available = width.saturating_sub(indent_width).max(1);
    let mut rows: Vec<Vec<Cell>> = vec![Vec::new()];
    let mut used = 0;
    let mut index = 0;
    while index < cells.len() {
        // 一个“词”：连续的 ASCII 非空白字符，或单个其他字符。
        let start = index;
        if cells[index].0.is_ascii_graphic() {
            while index < cells.len() && cells[index].0.is_ascii_graphic() {
                index += 1;
            }
        } else {
            index += 1;
        }
        let word = &cells[start..index];
        let word_width: usize = word.iter().map(|(character, _)| width_of(*character)).sum();
        if used + word_width <= available {
            rows.last_mut().expect("至少一行").extend_from_slice(word);
            used += word_width;
            continue;
        }
        if word.len() == 1 && word[0].0 == ' ' {
            // 换行处的空格丢掉。
            rows.push(Vec::new());
            used = 0;
            continue;
        }
        if word_width <= available {
            rows.push(word.to_vec());
            used = word_width;
            continue;
        }
        // 比一行还长的词：逐个字符断开。
        for &cell in word {
            let cell_width = width_of(cell.0);
            if used + cell_width > available && used > 0 {
                rows.push(Vec::new());
                used = 0;
            }
            rows.last_mut().expect("至少一行").push(cell);
            used += cell_width;
        }
    }
    rows.into_iter()
        .map(|row| {
            let mut all = indent.to_vec();
            all.extend(row);
            line(&all)
        })
        .collect()
}

/// 相邻同样式的字符合成一个 Span。
fn line(cells: &[Cell]) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut text = String::new();
    let mut style = None;
    for &(character, cell_style) in cells {
        if style != Some(cell_style) {
            if let Some(previous) = style {
                spans.push(Span::styled(std::mem::take(&mut text), previous));
            }
            style = Some(cell_style);
        }
        text.push(character);
    }
    if let Some(previous) = style {
        spans.push(Span::styled(text, previous));
    }
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn wrapping_respects_display_width_and_keeps_words() {
        let none = Style::default();
        let text = cells("长城是中国古代的防御工程 hello world", none);
        let lines = wrap(&text, 12, &cells("  ", none));
        assert_eq!(
            plain(&lines),
            ["  长城是中国", "  古代的防御", "  工程 hello", "  world"]
        );
        for line in &lines {
            assert!(line.width() <= 12, "{line:?}");
        }
        let long = cells("abcdefghijklmnop", none);
        assert_eq!(plain(&wrap(&long, 6, &[])), ["abcdef", "ghijkl", "mnop"]);
        assert_eq!(plain(&wrap(&[], 10, &cells("> ", none))), ["> "]);
    }

    #[test]
    fn markdown_styles_headings_lists_bold_and_code() {
        let base = Style::default();
        let mut markdown = Markdown::default();
        let heading = markdown.line("## 标题", base).unwrap();
        assert_eq!(
            heading.iter().map(|cell| cell.0).collect::<String>(),
            "标题"
        );
        assert!(heading[0].1.add_modifier.contains(Modifier::BOLD));
        let item = markdown.line("- 一 **粗** `代码` *单*", base).unwrap();
        assert_eq!(
            item.iter().map(|cell| cell.0).collect::<String>(),
            "• 一 粗 代码 *单*"
        );
        let bold = item.iter().find(|cell| cell.0 == '粗').unwrap();
        assert!(bold.1.add_modifier.contains(Modifier::BOLD));
        let code = item.iter().find(|cell| cell.0 == '代').unwrap();
        assert_eq!(code.1.fg, Some(Color::Yellow));
        markdown.line("```rust", base);
        let inside = markdown.line("**不是粗体**", base).unwrap();
        assert_eq!(inside[0].0, '*');
        markdown.line("```", base);
        assert_eq!(markdown.line("**粗**", base).unwrap()[0].0, '粗');
        // markdown 围栏：围栏行不显示，里面照常按 Markdown 排。
        assert!(markdown.line("```markdown", base).is_none());
        assert_eq!(markdown.line("- **粗**", base).unwrap()[2].0, '粗');
        assert!(markdown.line("```", base).is_none());
        assert!(markdown.line("```", base).is_some());
    }
}
