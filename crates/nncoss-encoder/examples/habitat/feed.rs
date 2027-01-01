//! Host-only local materials. No paths, article metadata or labels enter the reader.
use super::materials::{self, FILE_BYTES, regular_file};
use nncoss_encoder::reading::Study;
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

type Dialogue = Vec<String>;
type Passage = (String, Vec<String>);

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Progress {
    offset: u64,
    // A partial record keeps its starting offset. Existing checkpoints begin at paragraph 0.
    paragraph: usize,
    record_tag: u64,
    discarding: bool,
    processed: u64,
    last_source: Option<String>,
}

pub struct Feed {
    dir: Option<PathBuf>,
    articles: Option<PathBuf>,
    base: Vec<Dialogue>,
    dialogues: Vec<Dialogue>,
    snapshot: BTreeMap<String, Vec<u8>>,
    files: Vec<String>,
    pending: VecDeque<Passage>,
    refreshed: Option<Instant>,
    updates: u64,
    scan_errors: usize,
    invalid: usize,
    failures: u64,
    prefer_article: bool,
}

impl Feed {
    pub fn new(dir: Option<PathBuf>, articles: Option<PathBuf>, base: Vec<Dialogue>) -> Self {
        Self {
            dir,
            articles,
            dialogues: base.clone(),
            base,
            snapshot: BTreeMap::new(),
            files: Vec::new(),
            pending: VecDeque::new(),
            refreshed: None,
            updates: 0,
            scan_errors: 0,
            invalid: 0,
            failures: 0,
            prefer_article: false,
        }
    }

    pub fn summary(&self, progress: &Progress) -> Value {
        json!({
            "enabled": self.dir.is_some(), "articles_enabled": self.articles.is_some(),
            "files": self.files, "pending": self.pending.len(), "dialogues": self.dialogues.len(),
            "errors": (self.scan_errors + self.invalid) as u64 + self.failures,
            "updates": self.updates, "processed": progress.processed,
            "last_source": progress.last_source, "article_offset": progress.offset,
            "article_paragraph": progress.paragraph,
        })
    }

    pub fn refresh(&mut self) {
        let Some(dir) = &self.dir else { return };
        if self
            .refreshed
            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            return;
        }
        self.refreshed = Some(Instant::now());
        let (snapshot, errors) = match fs::create_dir_all(dir).and_then(|_| materials::scan(dir)) {
            Ok(result) => result,
            Err(_) => (BTreeMap::new(), 1),
        };
        self.scan_errors = errors;
        if snapshot == self.snapshot {
            return;
        }
        self.updates += 1;
        self.pending
            .retain(|(name, _)| snapshot.get(name) == self.snapshot.get(name));
        (self.dialogues, self.files, self.invalid) = materials::merged(&snapshot, &self.base);
        for (name, bytes) in &snapshot {
            if !name.to_ascii_lowercase().ends_with(".txt") {
                continue;
            }
            let Ok(text) = std::str::from_utf8(bytes) else {
                self.invalid += 1;
                continue;
            };
            let text = text.trim_start_matches('\u{feff}');
            let paragraphs = passages(text);
            if paragraphs.is_empty() {
                self.invalid += 1;
                continue;
            }
            if self.snapshot.get(name) != Some(bytes) {
                self.prefer_article = false;
                for lines in paragraphs {
                    if self.pending.len() == 512 {
                        self.invalid += 1;
                        break;
                    }
                    self.pending.push_back((name.clone(), lines));
                }
            }
            self.files.push(name.clone());
        }
        self.files.sort();
        self.snapshot = snapshot;
    }

    pub fn can_listen(&self) -> bool {
        self.dialogues.len() >= 2
    }

    pub fn listen(&mut self, study: &mut Study, device: &Device) -> Result<bool, String> {
        if !self.can_listen() {
            return Ok(false);
        }
        match study.listen(&self.dialogues, device) {
            Ok(()) => Ok(true),
            Err(_) if self.dir.is_some() => {
                self.failures += 1;
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn next(&mut self, progress: &mut Progress) -> Option<Passage> {
        if let Some(path) = &self.articles
            && (self.pending.is_empty() || self.prefer_article)
        {
            match article(path, progress, &mut self.failures) {
                Ok(Some(p)) => {
                    self.prefer_article = false;
                    return Some(p);
                }
                Ok(None) => {}
                Err(_) => self.failures += 1,
            }
        }
        let passage = self.pending.pop_front()?;
        self.prefer_article = true;
        Some(passage)
    }

    pub fn investigate(
        &mut self,
        progress: &mut Progress,
        study: &mut Study,
        device: &Device,
    ) -> bool {
        let Some((source, lines)) = self.next(progress) else {
            return false;
        };
        if study.investigate(&lines, device).is_err() {
            self.failures += 1;
            return false;
        }
        progress.processed = progress.processed.saturating_add(1);
        progress.last_source = Some(source);
        true
    }
}

#[derive(Deserialize)]
struct Article {
    text: String,
}

fn article(
    path: &Path,
    progress: &mut Progress,
    failures: &mut u64,
) -> io::Result<Option<Passage>> {
    let mut file = regular_file(path)?;
    let len = file.metadata()?.len();
    let offset = &mut progress.offset;
    // After replacement the saved offset may point into a different record.
    if *offset > 0 && *offset < len && !progress.discarding {
        file.seek(SeekFrom::Start(*offset - 1))?;
        let mut previous = [0];
        file.read_exact(&mut previous)?;
        if previous[0] != b'\n' {
            *offset = 0;
            progress.paragraph = 0;
        }
    }
    if *offset >= len {
        *offset = 0;
        progress.paragraph = 0;
        progress.discarding = false;
    }
    file.seek(SeekFrom::Start(*offset))?;
    let resume = (
        *offset,
        std::mem::take(&mut progress.paragraph),
        std::mem::take(&mut progress.record_tag),
    );
    // Bound both the scan per tick and the size of any one JSON record.
    let mut reader = BufReader::new(file.take(FILE_BYTES));
    let mut line = Vec::new();
    for _ in 0..32 {
        line.clear();
        let start = *offset;
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        *offset += n as u64;
        if progress.discarding {
            progress.discarding = line.last() != Some(&b'\n') && *offset < len;
            continue;
        }
        if line.last() != Some(&b'\n') && *offset < len {
            // Retry a record cut by the tick budget, but advance over oversized lines.
            if n as u64 == FILE_BYTES {
                *failures += 1;
                progress.discarding = true;
            } else {
                *offset = start;
            }
            break;
        }
        let Ok(record) = serde_json::from_slice::<Article>(&line) else {
            *failures += 1;
            continue;
        };
        let mut parts = passages(&record.text);
        if parts.is_empty() {
            continue;
        }
        // Only resume when the text itself still matches, even for same-length edits.
        let tag = record
            .text
            .bytes()
            .fold(0xcbf29ce484222325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        let index = if start == resume.0 && resume.1 < parts.len() && resume.2 == tag {
            resume.1
        } else {
            0
        };
        if index + 1 < parts.len() {
            *offset = start;
            progress.paragraph = index + 1;
            progress.record_tag = tag;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let mut source = format!("{name}@{start}");
        if parts.len() > 1 {
            source.push_str(&format!("#{}", index + 1));
        }
        return Ok(Some((source, parts.swap_remove(index))));
    }
    Ok(None)
}

pub(super) fn passages(text: &str) -> Vec<Vec<String>> {
    if text
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Vec::new();
    }
    let mut sentences = Vec::new();
    let mut fence = None;
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(mark) = ["```", "~~~", "$$"]
            .into_iter()
            .find(|&m| line.starts_with(m))
        {
            if fence == Some(mark) {
                fence = None;
            } else if fence.is_none() && !line[mark.len()..].contains(mark) {
                fence = Some(mark);
            }
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if fence.is_some()
            || line.starts_with(['#', '>', '|', '!', '*', '-'])
            || line.contains([
                '$', '\\', '{', '}', '=', '<', '>', '|', '`', '[', ']', '^', '_', '*', '+', '≤',
                '≥', '∑', '∫', '∈', '×', '÷',
            ])
            || line.contains("://")
            || line.starts_with("//")
            || [
                "提示",
                "答案",
                "参考答案",
                "来源",
                "prompt:",
                "answer:",
                "source:",
                "return ",
                "class ",
                "let ",
                "print(",
                "printf(",
                "import ",
                "def ",
                "fn ",
            ]
            .iter()
            .any(|&s| lower.starts_with(s))
        {
            continue;
        }
        for part in line.split_inclusive(['。', '！', '？', '!', '?', '．', '.']) {
            let s = part.trim();
            if s.chars().any(char::is_alphabetic) && s.chars().count() <= 160 {
                sentences.push(s.to_owned());
            }
        }
    }
    let mut out = Vec::new();
    let mut parts = sentences.into_iter();
    while parts.len() >= 2 {
        let size = if parts.len() == 9 { 7 } else { 8 };
        out.push(parts.by_ref().take(size).collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);
    impl TestDir {
        fn new(name: &str) -> Self {
            let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
            fs::create_dir_all(&tmp).unwrap();
            let dir = tmp.join(format!("habitat-feed-{name}-{}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn hot_reload_respects_boundaries_and_replaces_stale_examples() {
        let dir = TestDir::new("hot");
        let notes = dir.0.join("notes.txt");
        let json = dir.0.join("talk.json");
        fs::write(&notes, "甲在东。乙在西。").unwrap();
        fs::write(&json, r#"[["你好","早上好"]]"#).unwrap();
        fs::write(dir.0.join("bad.txt"), [255u8]).unwrap();
        fs::write(dir.0.join("large.txt"), vec![b'A'; FILE_BYTES as usize + 1]).unwrap();
        fs::write(
            dir.0.join("case.json"),
            r#"[{"question":"Q","answer":"A"}]"#,
        )
        .unwrap();
        fs::create_dir(dir.0.join("nested")).unwrap();
        fs::write(dir.0.join("nested/hidden.txt"), "丙。丁。").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&notes, dir.0.join("link.txt")).unwrap();
        let base = vec![
            vec!["天黑了".into(), "晚安".into()],
            vec!["早安".into(), "早".into()],
        ];
        let mut feed = Feed::new(Some(dir.0.clone()), None, base);
        feed.refresh();
        let mut progress = Progress::default();
        assert_eq!(feed.files, ["notes.txt", "talk.json"]);
        assert_eq!(feed.dialogues.len(), 3);
        assert_eq!(
            feed.dialogues,
            materials::live_dialogues(&dir.0, &feed.base)
        );
        assert!(feed.summary(&progress)["errors"].as_u64().unwrap() >= 3);
        assert_eq!(
            feed.next(&mut progress).unwrap().1,
            ["甲在东。", "乙在西。"]
        );
        feed.refreshed = None;
        feed.refresh();
        assert!(feed.next(&mut progress).is_none());
        fs::write(&notes, "甲在南。乙在北。").unwrap();
        fs::remove_file(json).unwrap();
        feed.refreshed = None;
        feed.refresh();
        assert_eq!(feed.updates, 2);
        assert_eq!(feed.dialogues.len(), 2);
        assert_eq!(
            feed.next(&mut progress).unwrap().1,
            ["甲在南。", "乙在北。"]
        );
    }

    #[test]
    fn rotate_only_prose_and_resume_at_a_record_boundary() {
        let dir = TestDir::new("articles");
        let path = dir.0.join("articles.jsonl");
        let first = json!({"answer":"忽略","prompt":"忽略","source":"忽略",
            "text":"## 标题\n你在读书。\n```rust\n代码不要读。\n```\n$x$ 为变量。\n他在观察！"});
        let second = json!({"text":"First line. Another line."});
        fs::write(&path, format!("bad json\n{first}\n{second}\n")).unwrap();
        fs::write(dir.0.join("a.txt"), "树在东\n水在西").unwrap();
        fs::write(dir.0.join("b.txt"), "风向南\n水向北").unwrap();
        let mut feed = Feed::new(Some(dir.0.clone()), Some(path), vec![]);
        let mut progress = Progress::default();
        feed.refresh();
        assert_eq!(feed.next(&mut progress).unwrap().0, "a.txt");
        assert_eq!(
            feed.next(&mut progress).unwrap().1,
            ["你在读书。", "他在观察！"]
        );
        assert_eq!(feed.failures, 1);
        let mut resumed = serde_json::from_value(json!(progress)).unwrap();
        assert_eq!(feed.next(&mut resumed).unwrap().0, "b.txt");
        assert_eq!(
            feed.next(&mut resumed).unwrap().1,
            ["First line.", "Another line."]
        );
        assert_eq!(
            feed.next(&mut resumed).unwrap().1,
            ["你在读书。", "他在观察！"]
        );
    }

    #[test]
    fn resume_each_paragraph_before_advancing_to_the_next_record() {
        let dir = TestDir::new("paragraphs");
        let path = dir.0.join("articles.jsonl");
        let first = json!({"text":"甲。".repeat(8) + &"乙。".repeat(7) + "丙。丙。"});
        let second = json!({"text":"丁。丁。"});
        fs::write(&path, format!("\n{first}\n{second}\n")).unwrap();
        let mut progress: Progress = serde_json::from_value(json!({"offset":1})).unwrap();
        let mut failures = 0;
        for (index, expected, count) in [(1, "甲。", 8), (2, "乙。", 7), (3, "丙。", 2)] {
            let (source, lines) = article(&path, &mut progress, &mut failures)
                .unwrap()
                .unwrap();
            assert_eq!(source, format!("articles.jsonl@1#{index}"));
            assert_eq!(lines, vec![expected; count]);
            if index != 3 {
                assert_eq!((progress.offset, progress.paragraph), (1, index));
            }
            progress = serde_json::from_value(json!(progress)).unwrap();
        }
        assert_eq!(progress.paragraph, 0);
        assert_eq!(
            article(&path, &mut progress, &mut failures)
                .unwrap()
                .unwrap()
                .1,
            ["丁。", "丁。"]
        );
        assert_eq!(failures, 0);
    }

    #[test]
    fn replacement_and_oversized_records_cannot_reuse_a_stale_paragraph() {
        let dir = TestDir::new("replacement");
        let path = dir.0.join("articles.jsonl");
        let mut progress = Progress::default();
        let mut failures = 0;
        for word in ["甲。", "乙。"] {
            let record = json!({"text":word.repeat(10)});
            fs::write(&path, format!("{record}\n")).unwrap();
            let (_, lines) = article(&path, &mut progress, &mut failures)
                .unwrap()
                .unwrap();
            assert_eq!(lines, vec![word; 8]);
            assert_eq!(progress.paragraph, 1);
        }
        let partial = json!({"text":"错误。后缀。"});
        let good = json!({"text":"新的。内容。"});
        fs::write(
            &path,
            format!("{}{partial}\n{good}\n", "x".repeat(FILE_BYTES as usize)),
        )
        .unwrap();
        assert!(
            article(&path, &mut progress, &mut failures)
                .unwrap()
                .is_none()
        );
        assert!(progress.discarding);
        assert_eq!(progress.paragraph, 0);
        progress = serde_json::from_value(json!(progress)).unwrap();
        assert_eq!(
            article(&path, &mut progress, &mut failures)
                .unwrap()
                .unwrap()
                .1,
            ["新的。", "内容。"]
        );
        assert_eq!(failures, 1);
    }

    #[test]
    fn paragraph_sizes_keep_a_trailing_pair() {
        let segments = passages(&"观察。".repeat(17));
        assert_eq!(segments.iter().map(Vec::len).collect::<Vec<_>>(), [8, 7, 2]);
        assert!(passages("单句。").is_empty());
        assert!(passages("不能\0读取。材料。").is_empty());
    }
}
