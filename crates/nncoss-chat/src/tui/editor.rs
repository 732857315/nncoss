//! 输入框：多行文字、光标移动与输入历史。

use std::path::Path;

use unicode_width::UnicodeWidthChar;

#[derive(Default)]
pub struct Editor {
    text: String,
    /// 光标所在的字节位置（总在字符边界上）。
    cursor: usize,
    history: Vec<String>,
    /// 正在看的历史条目，以及开始翻历史前输入框里的内容。
    recall: Option<usize>,
    draft: String,
}

impl Editor {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn insert(&mut self, character: char) {
        self.text.insert(self.cursor, character);
        self.cursor += character.len_utf8();
    }

    /// 粘贴：回车换行统一成换行，去掉其他控制字符。
    pub fn insert_str(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        for character in text.chars() {
            if character == '\n' || character == '\t' || !character.is_control() {
                self.insert(if character == '\t' { ' ' } else { character });
            }
        }
    }

    fn previous_boundary(&self) -> Option<usize> {
        self.text[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(index, _)| index)
    }

    fn next_boundary(&self) -> Option<usize> {
        self.text[self.cursor..]
            .chars()
            .next()
            .map(|character| self.cursor + character.len_utf8())
    }

    pub fn backspace(&mut self) {
        if let Some(previous) = self.previous_boundary() {
            self.text.replace_range(previous..self.cursor, "");
            self.cursor = previous;
        }
    }

    pub fn delete(&mut self) {
        if let Some(next) = self.next_boundary() {
            self.text.replace_range(self.cursor..next, "");
        }
    }

    pub fn left(&mut self) {
        if let Some(previous) = self.previous_boundary() {
            self.cursor = previous;
        }
    }

    pub fn right(&mut self) {
        if let Some(next) = self.next_boundary() {
            self.cursor = next;
        }
    }

    fn line_start(&self, at: usize) -> usize {
        self.text[..at]
            .rfind('\n')
            .map(|index| index + 1)
            .unwrap_or(0)
    }

    fn line_end(&self, at: usize) -> usize {
        self.text[at..]
            .find('\n')
            .map(|index| at + index)
            .unwrap_or(self.text.len())
    }

    pub fn home(&mut self) {
        self.cursor = self.line_start(self.cursor);
    }

    pub fn end(&mut self) {
        self.cursor = self.line_end(self.cursor);
    }

    /// 删除光标前的整行内容（Ctrl-U）。
    pub fn kill_to_start(&mut self) {
        let start = self.line_start(self.cursor);
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    /// 移到上一行的同一列；已在第一行时翻到上一条历史。
    pub fn up(&mut self) {
        let start = self.line_start(self.cursor);
        if start == 0 {
            self.recall_previous();
            return;
        }
        let column = self.text[start..self.cursor].chars().count();
        let previous_start = self.line_start(start - 1);
        self.cursor = self.column_in(previous_start, start - 1, column);
    }

    /// 移到下一行的同一列；已在最后一行时翻到下一条历史。
    pub fn down(&mut self) {
        let end = self.line_end(self.cursor);
        if end == self.text.len() {
            self.recall_next();
            return;
        }
        let column = self.text[self.line_start(self.cursor)..self.cursor]
            .chars()
            .count();
        let next_end = self.line_end(end + 1);
        self.cursor = self.column_in(end + 1, next_end, column);
    }

    /// start..end 这一行中第 column 个字符的位置（行太短时为行尾）。
    fn column_in(&self, start: usize, end: usize, column: usize) -> usize {
        self.text[start..end]
            .char_indices()
            .nth(column)
            .map(|(index, _)| start + index)
            .unwrap_or(end)
    }

    fn recall_previous(&mut self) {
        let index = match self.recall {
            None if self.history.is_empty() => return,
            None => {
                self.draft = std::mem::take(&mut self.text);
                self.history.len() - 1
            }
            Some(0) => return,
            Some(index) => index - 1,
        };
        self.recall = Some(index);
        self.text = self.history[index].clone();
        self.cursor = self.text.len();
    }

    fn recall_next(&mut self) {
        let Some(index) = self.recall else { return };
        if index + 1 < self.history.len() {
            self.recall = Some(index + 1);
            self.text = self.history[index + 1].clone();
        } else {
            self.recall = None;
            self.text = std::mem::take(&mut self.draft);
        }
        self.cursor = self.text.len();
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.recall = None;
    }

    /// 替换当前输入并将光标移到末尾（Tab 补全用）。
    pub fn set_text(&mut self, text: String) {
        self.cursor = text.len();
        self.text = text;
        self.recall = None;
    }

    /// 读取持久化输入历史（与命令行 rustyline 共用 `tmp/nncoss-chat-history.txt`）。
    pub fn load_history(&mut self, path: &Path) {
        let Ok(content) = std::fs::read_to_string(path) else {
            return;
        };
        for line in content.lines() {
            if line.starts_with("#V2") || line.trim().is_empty() {
                continue;
            }
            let entry = line.replace("\\n", "\n");
            if self.history.last() != Some(&entry) {
                self.history.push(entry);
            }
        }
        if self.history.len() > 500 {
            let drain = self.history.len() - 500;
            self.history.drain(..drain);
        }
    }

    /// 保存最近 500 条输入历史（保留 `#V2` 头部以兼容 rustyline）。
    pub fn save_history(&self, path: &Path) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.is_dir()
        {
            return;
        }
        let start = self.history.len().saturating_sub(500);
        let mut out = String::from("#V2\n");
        for item in &self.history[start..] {
            out.push_str(&item.replace('\n', "\\n"));
            out.push('\n');
        }
        let _ = std::fs::write(path, out);
    }

    /// 取出内容（发送时），记入历史。
    pub fn take(&mut self) -> String {
        let text = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.recall = None;
        if !text.trim().is_empty() && self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        text
    }

    /// 按显示宽度换行后的各行，以及光标所在的 (行, 列)。
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let width = width.max(2);
        let mut rows = vec![String::new()];
        let mut used = 0;
        let mut cursor = (0, 0);
        for (index, character) in self.text.char_indices() {
            if index == self.cursor {
                cursor = (rows.len() - 1, used);
            }
            if character == '\n' {
                rows.push(String::new());
                used = 0;
                continue;
            }
            let character_width = character.width().unwrap_or(0);
            if used + character_width > width {
                rows.push(String::new());
                used = 0;
                if index == self.cursor {
                    cursor = (rows.len() - 1, 0);
                }
            }
            rows.last_mut().expect("至少一行").push(character);
            used += character_width;
        }
        if self.cursor == self.text.len() {
            if used >= width {
                rows.push(String::new());
                used = 0;
            }
            cursor = (rows.len() - 1, used);
        }
        (rows, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(text: &str) -> Editor {
        let mut editor = Editor::default();
        editor.insert_str(text);
        editor
    }

    #[test]
    fn editing_moves_by_characters_and_lines() {
        let mut editor = typed("你好\nab");
        editor.backspace();
        assert_eq!(editor.text(), "你好\na");
        editor.up();
        editor.end();
        editor.left();
        editor.insert('，');
        assert_eq!(editor.text(), "你，好\na");
        editor.down();
        editor.home();
        editor.delete();
        assert_eq!(editor.text(), "你，好\n");
        editor.insert_str("x\r\ny\tz");
        assert_eq!(editor.text(), "你，好\nx\ny z");
        editor.kill_to_start();
        assert_eq!(editor.text(), "你，好\nx\n");
    }

    #[test]
    fn history_is_recalled_with_up_and_down() {
        let mut editor = typed("第一条");
        assert_eq!(editor.take(), "第一条");
        editor.insert_str("第二条");
        editor.take();
        editor.insert_str("草稿");
        editor.up();
        assert_eq!(editor.text(), "第二条");
        editor.up();
        assert_eq!(editor.text(), "第一条");
        editor.up();
        assert_eq!(editor.text(), "第一条");
        editor.down();
        editor.down();
        assert_eq!(editor.text(), "草稿");
    }

    #[test]
    fn layout_wraps_by_width_and_places_the_cursor() {
        let mut editor = typed("中文字符abc\nd");
        let (rows, cursor) = editor.layout(6);
        assert_eq!(rows, ["中文字", "符abc", "d"]);
        assert_eq!(cursor, (2, 1));
        editor.home();
        editor.up();
        assert_eq!(editor.layout(6).1, (0, 0));
        let full = typed("abcdef");
        assert_eq!(
            full.layout(6),
            (vec!["abcdef".into(), String::new()], (1, 0))
        );
    }
}
