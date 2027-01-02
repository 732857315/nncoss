//! 从对话内的平行事实归纳变化片段。冻结抽取与会话表达分开。
use crate::{Brain, dialogue::phones::read, plastic::Row};
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

mod exchange;
#[cfg(not(target_arch = "wasm32"))]
pub mod host;
#[cfg(not(target_arch = "wasm32"))]
pub mod joint;
mod reasoning;
mod relay;
#[cfg(not(target_arch = "wasm32"))]
mod semantic;
mod slot;
mod study;
pub mod surface;
pub use exchange::{Exchange, Turn};
pub use study::Study;

#[derive(Clone, Serialize, Deserialize)]
pub struct Case {
    pub context: Vec<String>,
    pub question: String,
    pub answer: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reader {
    version: u8,
    policy: Brain,
    #[serde(default)]
    dialogue: Brain,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    voice: Option<Brain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus: Option<Brain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revision: Option<Brain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    association: Option<Brain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    storyteller: Option<Brain>,
    #[serde(skip)]
    surface: Option<std::sync::Arc<surface::Surface>>,
    #[serde(skip)]
    spoken: surface::Spoken,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip)]
    semantic: Option<std::sync::Arc<semantic::Semantic>>,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip)]
    joint: Option<std::sync::Arc<joint::Joint>>,
    #[serde(skip)]
    novels: std::sync::Arc<relay::narrative::Shelf>,
    #[serde(skip)]
    library: std::sync::Arc<relay::Library>,
}

impl Default for Reader {
    fn default() -> Self {
        Self {
            version: 1,
            policy: Brain::explorer(),
            dialogue: Brain::default(),
            voice: None,
            focus: None,
            revision: None,
            association: None,
            storyteller: None,
            surface: None,
            spoken: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            semantic: None,
            #[cfg(not(target_arch = "wasm32"))]
            joint: None,
            novels: Default::default(),
            library: Default::default(),
        }
    }
}

impl Reader {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err("未知阅读投影版本".into());
        }
        self.dialogue.validate()?;
        if let Some(brain) = &self.voice {
            brain.validate()?;
        }
        if let Some(brain) = &self.focus {
            brain.validate()?;
        }
        if let Some(brain) = &self.revision {
            brain.validate()?;
        }
        if let Some(brain) = &self.association {
            brain.validate()?;
        }
        if let Some(brain) = &self.storyteller {
            brain.validate()?;
        }
        self.policy.validate()
    }

    /// Project host evidence features with the frozen reader. No labels or updates.
    pub fn evidence_scores(&self, rows: &[[i16; 8]], device: &Device) -> Result<Vec<f32>, String> {
        self.validate()?;
        if rows.iter().flatten().any(|x| !(0..=32).contains(x)) {
            return Err("候选特征越界".into());
        }
        self.policy.run(device, rows)
    }

    pub fn answer(
        &self,
        context: &[String],
        question: &str,
        device: &Device,
    ) -> Result<Option<String>, String> {
        self.validate()?;
        let doc = Passage::new(context)?;
        let choices = doc.options(question)?;
        Ok(self
            .policy
            .choose(Some(device), &choices.rows)?
            .map(|i| choices.spans[i].clone()))
    }

    pub fn chat(
        &self,
        context: &[String],
        query: &str,
        book: &[Vec<String>],
        device: &Device,
    ) -> Result<Option<String>, String> {
        crate::conversation::respond(&self.dialogue, context, query, book, device)
    }
}

struct Line {
    raw: String,
    words: Vec<String>,
    phones: Vec<String>,
    offsets: Vec<Range<usize>>,
}

impl Line {
    fn new(s: &str) -> Result<Self, String> {
        if s.len() > 1024 || s.chars().any(char::is_control) {
            return Err("文字需要为不超过 1024 字节的单行".into());
        }
        let raw = s.replace('’', "'");
        let units = read(&raw);
        if units.is_empty() || units.len() > 160 {
            return Err("每行需有 1..160 个字或词".into());
        }
        let mut words = vec![];
        let mut phones = vec![];
        let mut offsets = vec![];
        let mut end = 0;
        for w in units {
            let start = end + raw[end..].find(&w.raw).ok_or("文字对齐失败")?;
            end = start + w.raw.len();
            offsets.push(start..end);
            words.push(w.raw.to_ascii_lowercase());
            phones.push(w.phone);
        }
        Ok(Self {
            raw,
            words,
            phones,
            offsets,
        })
    }

    fn fragment(&self, r: &Range<usize>) -> &str {
        &self.raw[self.offsets[r.start].start..self.offsets[r.end - 1].end]
    }
}

// 对齐两句中不变的部分，只取两侧都发生变化的片段，无需预先指定主语或谓语。
struct Contrast {
    left: Range<usize>,
    right: Range<usize>,
    strength: usize,
}
fn contrasts(a: &[String], b: &[String]) -> Vec<Contrast> {
    let (n, m) = (a.len(), b.len());
    let mut len = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            len[i][j] = if a[i] == b[j] {
                len[i + 1][j + 1] + 1
            } else {
                len[i + 1][j].max(len[i][j + 1])
            };
        }
    }
    if len[0][0] == 0 {
        return vec![];
    }
    let mut spans = vec![];
    let (mut i, mut j, mut u, mut v) = (0, 0, 0, 0);
    loop {
        if i == n || j == m {
            i = n;
            j = m;
        }
        if i == n || a[i] == b[j] {
            if u < i && v < j && i - u <= 10 && j - v <= 10 {
                spans.push(Contrast {
                    left: u..i,
                    right: v..j,
                    strength: 64 * len[0][0] / (n + m),
                });
            }
            if i == n {
                break;
            }
            i += 1;
            j += 1;
            u = i;
            v = j;
        } else if len[i + 1][j] >= len[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    spans
}

struct Options {
    rows: Vec<Row>,
    spans: Vec<String>,
}
struct Passage {
    lines: Vec<Line>,
    // 对齐的另一端用于设计干预，不能作为正确性标签。
    pairs: Vec<(usize, usize, Vec<Contrast>)>,
}

fn contains(a: &[String], b: &[String]) -> bool {
    !b.is_empty() && a.windows(b.len()).any(|v| v == b)
}

fn strength(words: &[String]) -> usize {
    words
        .iter()
        .map(|w| if w.is_ascii() { w.len().min(4) } else { 1 })
        .sum()
}

// 字形和读音连续重合。越少句子共享的片段越可能区分两个指代对象。
fn relevance(line: &Line, q: &Line, context: &[Line]) -> usize {
    let mut best = 0;
    for i in 0..line.words.len() {
        for j in 0..q.words.len() {
            if line.phones[i] != q.phones[j] && line.words[i] != q.words[j] {
                continue;
            }
            let count = line.phones[i..]
                .iter()
                .zip(&q.phones[j..])
                .take_while(|(a, b)| a == b)
                .count()
                .max(1);
            let seq = &line.words[i..i + count];
            let freq = context.iter().filter(|s| contains(&s.words, seq)).count();
            let score = (strength(seq) * 12).min(32) / freq.max(1);
            best = best.max(if contains(&q.words, seq) {
                score
            } else {
                score / 2
            });
        }
    }
    best
}

impl Passage {
    fn new(lines: &[String]) -> Result<Self, String> {
        if lines.len() > 16 {
            return Err("阅读上下文超过 16 行".into());
        }
        let lines = lines
            .iter()
            .map(|s| Line::new(s))
            .collect::<Result<Vec<_>, _>>()?;
        let mut pairs = vec![];
        for i in 0..lines.len() {
            for j in i + 1..lines.len() {
                let changes = contrasts(&lines[i].words, &lines[j].words);
                if !changes.is_empty() {
                    pairs.push((i, j, changes));
                }
            }
        }
        Ok(Self { lines, pairs })
    }

    fn options(&self, question: &str) -> Result<Options, String> {
        self.options_with_sources(question, |_| {})
    }

    fn options_with_sources(
        &self,
        question: &str,
        mut record: impl FnMut(usize),
    ) -> Result<Options, String> {
        let q = Line::new(question)?;
        let lines = &self.lines;
        let link: Vec<_> = lines.iter().map(|s| relevance(s, &q, lines)).collect();
        let mut opts = Options {
            rows: vec![],
            spans: vec![],
        };
        if link.iter().copied().max().unwrap_or(0) < 8 {
            return Ok(opts);
        }
        let mut slots = vec![BTreeMap::<(usize, usize), (usize, usize)>::new(); lines.len()];
        for (a, b, changes) in &self.pairs {
            for (i, left) in [(*a, true), (*b, false)] {
                let line = &lines[i];
                let side = |c: &Contrast| {
                    if left {
                        c.left.clone()
                    } else {
                        c.right.clone()
                    }
                };
                for c in changes {
                    let r = side(c);
                    let mut other = 0;
                    for d in changes {
                        let region = side(d);
                        if region != r && contains(&q.words, &line.words[region.clone()]) {
                            other = other.max((strength(&line.words[region]) * 16).min(32));
                        }
                    }
                    let v = slots[i].entry((r.start, r.end)).or_default();
                    v.0 = v.0.max(c.strength);
                    v.1 = v.1.max(other);
                }
            }
        }
        // 没有平行句时也保留原句里未出现在问题中的连续片段。
        for (i, line) in lines.iter().enumerate() {
            let mut start = 0;
            for at in 0..=line.words.len() {
                if at == line.words.len() || q.words.contains(&line.words[at]) {
                    if at > start && at - start <= 10 && at - start < line.words.len() {
                        slots[i].entry((start, at)).or_default();
                    }
                    start = at + 1;
                }
            }
        }
        let mut bridges = vec![vec![]; lines.len()];
        for (i, line) in lines.iter().enumerate() {
            for &(u, v) in slots[i].keys() {
                let span = &line.words[u..v];
                if contains(&q.words, span) {
                    continue;
                }
                for (j, source) in lines.iter().enumerate() {
                    if i == j || link[j] == 0 || !contains(&source.words, span) {
                        continue;
                    }
                    // 单个汉字在两句中重现不足以建立指代。要求至少再有一个相同的邻字。
                    if strength(span) >= 2
                        || (u > 0 && contains(&source.words, &line.words[u - 1..v]))
                        || (v < line.words.len() && contains(&source.words, &line.words[u..v + 1]))
                    {
                        bridges[i].push((u, v, link[j]));
                    }
                }
            }
        }
        for (i, line) in lines.iter().enumerate() {
            for (&(u, v), &(contrast, anchor)) in &slots[i] {
                let span = &line.words[u..v];
                if contains(&q.words, span) {
                    continue;
                }
                let text = line.fragment(&(u..v)).trim();
                if text.is_empty() {
                    continue;
                }
                let elsewhere = lines
                    .iter()
                    .enumerate()
                    .any(|(j, s)| j != i && contains(&s.words, span));
                let novelty =
                    32 * span.iter().filter(|w| !q.words.contains(w)).count() / span.len();
                let edge = usize::from(u == 0) + usize::from(v == line.words.len());
                let compact = 32 / (1 + span.len().saturating_sub(4));
                // 这八项只有结构与重合度。方向和权重由实际对话中的反例选择。
                let row = [
                    contrast,
                    link[i],
                    anchor,
                    bridges[i]
                        .iter()
                        .filter(|&&(a, b, _)| b <= u || a >= v)
                        .map(|x| x.2)
                        .max()
                        .unwrap_or(0),
                    novelty,
                    32 / (lines.len() - i),
                    32 * usize::from(!elsewhere),
                    (8 * edge + compact / 2).min(32),
                ]
                .map(|x| x as i16);
                opts.rows.push(row);
                opts.spans.push(text.to_string());
                record(i);
            }
        }
        Ok(opts)
    }
}
