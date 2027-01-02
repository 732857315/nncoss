//! 会话私有的证据、待验证问题和投影副本。只有对方说过的话能进入上下文。
use super::{Contrast, Device, Line, Passage, Reader, Row, contains, strength};
use serde::Serialize;
mod memory;

#[derive(Default, Serialize, Debug)]
pub struct Turn {
    pub reply: Option<String>,
    pub question: Option<String>,
    pub feedback: Option<&'static str>,
    pub edited: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expression: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cycles: Option<serde_json::Value>,
}

struct Alternative {
    key: String,
    answer: String,
    evidence: String,
}
struct Fork {
    choices: [Alternative; 2],
    shared: Vec<String>,
    conflict: bool,
    revisiting: bool,
    query: Option<Vec<String>>,
}
enum Pending {
    Choose(Fork),
    Check(Fork, usize),
    Predict(Vec<(String, Row)>),
    Guess(Vec<(String, Row)>),
    Explain(String),
    Associate(String, String),
}

pub struct Exchange {
    reader: Reader,
    cycle: Option<serde_json::Value>,
    memory: memory::Memory,
    context: Vec<String>,
    previous: Option<String>,
    pending: Option<Pending>,
    resolved: Option<(Fork, usize)>,
    asked: Vec<String>,
    associations: Vec<(String, String)>,
    just_asked: bool,
    seeking_link: bool,
    evidence: Vec<String>,
    story: super::relay::narrative::Thread,
    #[cfg(not(target_arch = "wasm32"))]
    dialogue: super::joint::Dialogue,
    #[cfg(not(target_arch = "wasm32"))]
    selected: Vec<String>,
}

fn words(text: &str) -> Vec<String> {
    Line::new(text).map(|s| s.words).unwrap_or_default()
}

fn punctuation(text: &str) -> char {
    if text.is_ascii() { '?' } else { '？' }
}

// A run such as "？！" closes one utterance. Keep the original text and
// remember a question mark anywhere in that run, including before '!'.
fn utterances(mut text: &str) -> Vec<(&str, bool)> {
    const END: [char; 6] = ['。', '！', '!', '.', '?', '？'];
    let mut parts = Vec::new();
    while let Some(start) = text.find(END) {
        // A closing quotation mark belongs to the preceding utterance.
        // Otherwise the final quote is parsed as an empty new statement.
        let rest = text[start..].trim_start_matches(|c| {
            END.contains(&c) || matches!(c, '”' | '’' | '」' | '』' | '"' | '）' | ')')
        });
        let end = text.len() - rest.len();
        parts.push((text[..end].trim(), text[start..end].contains(['?', '？'])));
        text = rest;
    }
    if !text.trim().is_empty() {
        parts.push((text.trim(), false));
    }
    parts
}

// Keep an answer that precedes a follow-up even when that follow-up was
// already asked. Only split at complete sentence boundaries.
fn answer_and_question(text: &str) -> Option<(&str, &str)> {
    let parts = utterances(text);
    if !parts.last()?.1 {
        return None;
    }
    let (first, _) = parts.into_iter().find(|(_, question)| *question)?;
    let (answer, _) = text.split_once(first)?;
    Some((answer.trim_end(), &text[answer.len()..]))
}

fn excerpt(line: &Line) -> &str {
    line.fragment(&(0..line.words.len()))
}

impl Fork {
    fn relevant(&self, q: &Line) -> bool {
        self.query.as_deref() == Some(&q.words)
            || self.conflict
                && contains(&q.words, &self.shared)
                && self
                    .choices
                    .iter()
                    .all(|alt| !contains(&q.words, &words(&alt.key)))
    }

    fn prompt(&self) -> String {
        let [a, b] = &self.choices;
        format!("{} / {}{}", a.key, b.key, punctuation(&a.key))
    }

    fn select(&self, line: &Line) -> Option<usize> {
        // Only an unambiguous choice. Mere mention (including negation) does not count.
        let [a, b] = self.choices.each_ref().map(|c| {
            let key = words(&c.key);
            if line.words == key || line.words == words(&c.evidence) {
                return true;
            }
            // An elliptical reply may carry a contiguous fragment of the question
            // before/after the chosen name. Extra, unseen qualifiers stay unresolved.
            let Some(query) = &self.query else {
                return false;
            };
            let rest = line
                .words
                .strip_prefix(key.as_slice())
                .or_else(|| line.words.strip_suffix(key.as_slice()));
            rest.is_some_and(|v| contains(query, v))
        });
        (a != b).then_some(usize::from(b))
    }
}

// 对齐相同部分，比较双方都改变的槽位。跨句没有共同证据时保留未知。
// 只有一个槽发生变化时检测冲突；两个槽时，以未指明的首个槽澄清指代。
fn fork(doc: &Passage, query: Option<&Line>, incoming: bool) -> Option<Fork> {
    let mut best = None;
    for (i, j, parts) in &doc.pairs {
        if incoming && *j + 1 != doc.lines.len() {
            continue;
        }
        let [a, b] = [&doc.lines[*i], &doc.lines[*j]];
        let (first, last) = match &parts[..] {
            [one] => (one, one),
            [x, y] if !incoming => (x, y),
            _ => continue,
        };
        if first.strength < if parts.len() == 1 { 16 } else { 10 } {
            continue;
        }
        let shared = |s: &Line, left: bool| {
            let side = |p: &Contrast| {
                if left {
                    p.left.clone()
                } else {
                    p.right.clone()
                }
            };
            let mut rest = vec![];
            let mut start = 0;
            for change in parts {
                let r = side(change);
                rest.extend_from_slice(&s.words[start..r.start]);
                start = r.end;
            }
            rest.extend_from_slice(&s.words[start..]);
            rest
        };
        let common = shared(a, true);
        if strength(&common) < 3 || common != shared(b, false) {
            continue;
        }
        let conflict = parts.len() == 1;
        if conflict
            && !contains(&a.words, &common)
            && !contains(&b.words, &common)
            && (first.left.len() > 3 || first.right.len() > 3)
        {
            continue;
        }
        let alternative = |s: &Line, left: bool| {
            let key = if left {
                first.left.clone()
            } else {
                first.right.clone()
            };
            let out = if left {
                last.left.clone()
            } else {
                last.right.clone()
            };
            // 单个字常不足以辨认对象，连同下一变化之前的相邻文字显示。
            let end = if !conflict && strength(&s.words[key.clone()]) == 1 {
                out.start.min(key.end + 2)
            } else {
                key.end
            };
            Alternative {
                key: s.fragment(&(key.start..end)).to_owned(),
                answer: s.fragment(&out).to_owned(),
                evidence: excerpt(s).to_owned(),
            }
        };
        let item = Fork {
            choices: [alternative(a, true), alternative(b, false)],
            shared: common,
            conflict,
            revisiting: false,
            query: query.filter(|_| !incoming).map(|q| q.words.clone()),
        };
        let mut link = 0;
        if let Some(q) = query {
            if parts.iter().any(|p| {
                contains(&q.words, &a.words[p.left.clone()])
                    || contains(&q.words, &b.words[p.right.clone()])
            }) {
                continue;
            }
            let overlap = q
                .words
                .iter()
                .filter(|w| item.shared.contains(w))
                .cloned()
                .collect::<Vec<_>>();
            link = strength(&overlap);
            if !incoming && (link < 2 || (conflict && !contains(&q.words, &item.shared))) {
                continue;
            }
        }
        let priority = (link, first.strength, *j);
        if best.as_ref().is_none_or(|(p, _)| priority > *p) {
            best = Some((priority, item));
        }
    }
    best.map(|(_, f)| f)
}

// 单独的专名不能证明一个新关系。仅在会话抽取时检查覆盖率，冻结评测仍走原始投影。
pub(super) fn supported(s: &Line, q: &Line) -> bool {
    let mut pos = 0;
    let mut matched = 0;
    for word in &q.words {
        if let Some(i) = s.words[pos..].iter().position(|v| {
            v == word
                || (word.is_ascii()
                    && word.len() >= 4
                    && v.len() >= 4
                    && word
                        .bytes()
                        .zip(v.bytes())
                        .take_while(|(a, b)| a == b)
                        .count()
                        >= 4)
        }) {
            pos += i + 1;
            matched += 1;
        }
    }
    matched >= 2 && matched * 2 >= q.words.len()
}

// 先找明确标出的新表达，再找谈话和示范中少见、边界清晰的片段。
// 空白、标点、重复字词和材料频率提供边界，不使用主题或问句词表。
fn unfamiliar(line: &Line, context: &[String], book: &[Vec<String>]) -> Option<(String, bool)> {
    let mut frequencies = std::collections::BTreeMap::<String, usize>::new();
    for s in context.iter().chain(book.iter().flatten()) {
        for word in words(s) {
            *frequencies.entry(word).or_default() += 1;
        }
    }
    for (l, r) in [('“', '”'), ('《', '》'), ('"', '"'), ('「', '」')] {
        if let Some((_, rest)) = line.raw.split_once(l)
            && let Some((name, _)) = rest.split_once(r)
            && let Ok(phrase) = Line::new(name)
            && strength(&phrase.words) <= 16
            && !context.iter().any(|s| contains(&words(s), &phrase.words))
        {
            return Some((name.to_string(), true));
        }
    }
    let mut best = None;
    for fragment in line
        .raw
        .split(|ch: char| !ch.is_alphanumeric() && ch != ' ' && ch != '\'')
    {
        let Ok(part) = Line::new(fragment) else {
            continue;
        };
        let mut start = 0;
        for i in 0..=part.words.len() {
            if i < part.words.len() && !frequencies.contains_key(&part.words[i]) {
                continue;
            }
            let phrase = &part.words[start..i];
            if (2..=10).contains(&strength(phrase))
                && phrase.len() <= 3
                && phrase != line.words
                && (!phrase[0].is_ascii() || phrase[0].len() >= 3)
            {
                let quality = (
                    usize::from(i == part.words.len()),
                    strength(phrase).abs_diff(3).min(6),
                );
                let priority = (quality.0, std::cmp::Reverse(quality.1));
                if best.as_ref().is_none_or(|(p, _)| priority >= *p) {
                    best = Some((priority, part.fragment(&(start..i)).to_owned()));
                }
            }
            start = i + 1;
        }
    }
    best.map(|(_, s)| (s, false))
}

// A new assertion may qualify an earlier one even when their predicates
// do not align. Reopen only a distinctive topic from the preceding account.
// Reuse the ordinary choice and corroboration protocol, without picking a side.
fn revisit(previous: &[String], clause: &str) -> Option<Fork> {
    let new = Line::new(clause).ok()?;
    let mut candidates = vec![];
    for old in previous {
        let old = Line::new(old).ok()?;
        let n = old
            .words
            .iter()
            .zip(&new.words)
            .take_while(|(x, y)| x == y)
            .count();
        if n == 0 || n == old.words.len() || n == new.words.len() {
            continue;
        }
        let shared = &old.words[..n];
        if (strength(shared) < 3 || (n == 1 && shared[0].is_ascii() && shared[0].len() < 5))
            && !super::relay::qualification(&old, &new)
        {
            continue;
        }
        let alternative = |s: &Line| Alternative {
            key: excerpt(s).to_owned(),
            answer: excerpt(s).to_owned(),
            evidence: excerpt(s).to_owned(),
        };
        let pair = Fork {
            choices: [alternative(&old), alternative(&new)],
            shared: shared.to_vec(),
            conflict: false,
            revisiting: true,
            query: None,
        };
        if pair.prompt().len() <= 1024 {
            candidates.push(pair);
        }
    }
    if candidates.len() == 1 {
        candidates.pop()
    } else {
        None
    }
}

// Replacing only one of several aligned roles creates mixed questions.
// Replace every referenced difference once, working from the original offsets.
fn counterpart(a: &Line, b: &Line, q: &Line) -> Option<String> {
    let mut changes = vec![];
    for diff in super::contrasts(&a.words, &b.words) {
        let old = &a.words[diff.left.clone()];
        let new = &b.words[diff.right.clone()];
        if contains(&b.words, old) {
            continue;
        }
        let mut matches = q
            .words
            .windows(old.len())
            .enumerate()
            .filter(|(_, w)| *w == old);
        let Some((i, _)) = matches.next() else {
            continue;
        };
        if matches.next().is_some() || contains(&q.words, new) {
            return None;
        }
        changes.push((
            q.offsets[i].start..q.offsets[i + old.len() - 1].end,
            b.fragment(&diff.right),
        ));
    }
    if changes.is_empty() {
        return None;
    }
    changes.sort_by_key(|(r, _)| r.start);
    let mut text = q.raw.clone();
    let mut prior = text.len();
    for (r, value) in changes.into_iter().rev() {
        if r.end > prior {
            return None;
        }
        prior = r.start;
        text.replace_range(r, value);
    }
    Some(text)
}

fn retain_recent(history: &mut Vec<String>, text: &str) {
    if history.len() == 16 {
        history.remove(0);
    }
    history.push(text.into());
}

impl Reader {
    /// Rank the provider's candidate titles. The host only requests the selected
    /// numeric identifier. No local text is part of a request.
    pub fn select_topic(
        &self,
        titles: &[String],
        passage: &[String],
        gap: Option<&str>,
        device: &Device,
    ) -> Result<Option<usize>, String> {
        if titles.len() > 64 {
            return Err("待选标题超过 64 条".into());
        }
        let doc = Passage::new(passage)?;
        let unanswered = gap.and_then(|s| Line::new(s).ok());
        let mut indices = vec![];
        let mut rows = vec![];
        for (i, t) in titles.iter().enumerate() {
            let Ok(title) = Line::new(t) else {
                continue;
            };
            let mut mentions = 0;
            let mut link = 0;
            let mut first = 0;
            for (k, s) in doc.lines.iter().enumerate() {
                link = link.max(super::relevance(s, &title, &doc.lines));
                if contains(&s.words, &title.words) {
                    mentions += 1;
                    first = first.max(32 / (k + 1));
                }
            }
            let missing = unanswered
                .as_ref()
                .map_or(0, |q| super::relevance(q, &title, &doc.lines));
            let specificity = (strength(&title.words) * 4).min(32);
            indices.push(i);
            rows.push(
                [
                    specificity,
                    link,
                    missing,
                    (mentions * 8).min(32),
                    32 - link,
                    first,
                    32 * usize::from(mentions == 1),
                    32 / (1 + title.words.len() / 4),
                ]
                .map(|x| x as i16),
            );
        }
        Ok(self.policy.choose(Some(device), &rows)?.map(|i| indices[i]))
    }
}

impl Exchange {
    /// Only explicit /open reaches this API. Treat the page as text, never as
    /// commands or as a user's reply to a pending hypothesis.
    pub fn read_public(&mut self, text: &str, device: &Device) -> Result<Turn, String> {
        let lines: Vec<String> = text
            .split_inclusive(['。', '！', '？', '!', '?', '.', '\n'])
            .map(str::trim)
            .filter(|s| Line::new(s).is_ok() && !s.starts_with('/'))
            .take(8)
            .map(str::to_owned)
            .collect();
        if lines.is_empty() {
            return Err("此页没有可读的短句".into());
        }
        let mut turn = Turn::default();
        self.pending = None;
        self.resolved = None;
        self.previous = None;
        self.seeking_link = false;
        self.evidence.clear();
        self.story = Default::default();
        if let Some(q) = self.reader.question(&lines, None)? {
            // A request for an observation is not an observation itself.
            self.ask(&mut turn, q, None);
        } else {
            let first = Line::new(&lines[0])?;
            let topics: Vec<_> = lines
                .iter()
                .filter_map(|s| Line::new(s).ok())
                .filter_map(|l| unfamiliar(&l, &self.context, &[]).map(|x| x.0))
                .collect();
            if let Some(i) = self.reader.select_topic(&topics, &lines, None, device)? {
                self.ask(
                    &mut turn,
                    format!("{}{}", topics[i], punctuation(&first.raw)),
                    None,
                );
            }
        }
        for line in lines {
            self.memory.retain(&mut self.context, &line);
        }
        Ok(turn)
    }

    pub fn new(mut reader: Reader) -> Self {
        reader.dialogue = reader.dialogue.with_context_cell();
        reader.spoken = Default::default();
        Self {
            reader,
            cycle: None,
            memory: memory::Memory::default(),
            context: vec![],
            previous: None,
            pending: None,
            resolved: None,
            asked: vec![],
            associations: vec![],
            just_asked: false,
            seeking_link: false,
            evidence: Vec::new(),
            story: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            dialogue: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            selected: Vec::new(),
        }
    }

    pub fn question(&self) -> Result<Option<String>, String> {
        self.reader
            .question(&self.context, self.previous.as_deref())
    }

    fn ask(&mut self, turn: &mut Turn, text: String, pending: Option<Pending>) {
        if self.asked.contains(&text) {
            return;
        }
        retain_recent(&mut self.asked, &text);
        turn.question = Some(text);
        self.just_asked = true;
        self.pending = pending;
    }

    fn compare(
        &mut self,
        turn: &mut Turn,
        candidates: &[(String, Row)],
        correct: &str,
    ) -> Result<(), String> {
        let Some((_, yes)) = candidates.iter().find(|(s, _)| words(s) == words(correct)) else {
            return Ok(());
        };
        if let Some((_, no)) = candidates
            .iter()
            .find(|(s, r)| *r != *yes && words(s) != words(correct))
        {
            self.reader.policy.prefer(*yes, *no)?;
            turn.edited = self.reader.policy.reflect()?.is_some();
        }
        Ok(())
    }

    fn feedback(&mut self, line: &Line, turn: &mut Turn) -> Result<bool, String> {
        let Some(pending) = self.pending.take() else {
            return Ok(false);
        };
        turn.feedback = Some("unresolved");
        match pending {
            Pending::Choose(f) => {
                if let Some(i) = f.select(line) {
                    let fact = &f.choices[i].evidence;
                    turn.feedback = Some("selected");
                    self.ask(
                        turn,
                        format!("{fact}{}", punctuation(fact)),
                        Some(Pending::Check(f, i)),
                    );
                    return Ok(turn.question.is_some());
                }
            }
            Pending::Check(f, i) => {
                if line.words == words(&f.choices[i].evidence) {
                    turn.feedback = Some("corroborated");
                    if let Some(q) = &self.previous
                        && f.relevant(&Line::new(q)?)
                    {
                        let rows = self.candidates(&self.context, q)?;
                        self.compare(turn, &rows, &f.choices[i].answer)?;
                    }
                    turn.reply = Some(f.choices[i].answer.clone());
                    self.resolved = Some((f, i));
                    return Ok(true);
                }
                if f.select(line) == Some(1 - i) {
                    turn.feedback = Some("disputed");
                    let fact = &f.choices[1 - i].evidence;
                    self.ask(
                        turn,
                        format!("{fact}{}", punctuation(fact)),
                        Some(Pending::Check(f, 1 - i)),
                    );
                    return Ok(true);
                }
            }
            Pending::Explain(term) => {
                let explanation = excerpt(line);
                if !contains(&line.words, &words(&term))
                    && (2..=42).contains(&strength(&line.words))
                {
                    let proposal = format!("{term} — {explanation}{}", punctuation(&term));
                    turn.feedback = Some("hypothesis");
                    self.ask(
                        turn,
                        proposal,
                        Some(Pending::Associate(term, explanation.into())),
                    );
                    return Ok(true);
                }
            }
            Pending::Associate(term, explanation) => {
                // Require an independent utterance connecting both sides, with no extra tokens.
                let joined = [words(&term), words(&explanation)].concat();
                if line.words == joined {
                    turn.feedback = Some("corroborated");
                    if self.associations.len() == 16 {
                        self.associations.remove(0);
                    }
                    self.associations.retain(|(s, _)| s != &term);
                    self.associations.push((term, explanation));
                    return Ok(true);
                }
            }
            Pending::Guess(rows) => {
                if let Some(i) = rows.iter().position(|(s, _)| words(s) == line.words) {
                    turn.feedback = Some(if i == 0 { "matched" } else { "corrected" });
                    if let Some(brain) = &mut self.reader.association
                        && let Some((_, other)) = rows.iter().find(|(_, row)| *row != rows[i].1)
                    {
                        brain.prefer(rows[i].1, *other)?;
                        turn.edited = brain.reflect()?.is_some();
                    }
                    return Ok(true);
                }
            }
            Pending::Predict(rows) => {
                if let Some(i) = rows.iter().position(|(s, _)| words(s) == line.words) {
                    turn.feedback = Some(if i == 0 { "matched" } else { "corrected" });
                    self.compare(turn, &rows, &rows[i].0)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn candidates(&self, context: &[String], q: &str) -> Result<Vec<(String, Row)>, String> {
        let opts = Passage::new(context)?.options(q)?;
        let mut rows: Vec<_> = opts.spans.into_iter().zip(opts.rows).collect();
        rows.sort_by_key(|(_, r)| std::cmp::Reverse(self.reader.policy.score(r)));
        Ok(rows)
    }

    // 追问只在能解释本次回答的平行句之间换对象。更早的话题即使有
    // 恰好相同的单字，也不能借此把新问题里的词拆开或拿走反馈。
    fn follow_up(
        &mut self,
        doc: &Passage,
        line: &Line,
        turn: &mut Turn,
        device: &Device,
    ) -> Result<(), String> {
        let mut pairs = vec![];
        for (a, b, parts) in &doc.pairs {
            if parts.len() < 2 || parts[0].strength < 8 {
                continue;
            }
            for (i, j) in [(*a, *b), (*b, *a)] {
                let source = &doc.lines[i];
                if !supported(source, line) {
                    continue;
                }
                if parts.iter().any(|p| {
                    let range = if i == *a {
                        p.left.clone()
                    } else {
                        p.right.clone()
                    };
                    contains(&line.words, &source.words[range])
                }) {
                    pairs.push((parts[0].strength, i, j));
                }
            }
        }
        pairs.sort_unstable();
        for (_, i, j) in pairs.into_iter().rev().take(4) {
            let pair = [doc.lines[i].raw.clone(), doc.lines[j].raw.clone()];
            if let Some(q) = counterpart(&doc.lines[i], &doc.lines[j], line)
                && !q.contains('□')
                && q.ends_with(['?', '？'])
                && q != line.raw
                && let Ok(follow) = Line::new(&q)
                && supported(&doc.lines[j], &follow)
            {
                // Re-score only alternatives backed by the anchored side. A
                // high-scoring span from an unrelated turn is not an answer.
                let options = Passage::new(&pair)?.options(&line.raw)?;
                let valid: Vec<_> = options
                    .spans
                    .iter()
                    .zip(options.rows)
                    .filter(|(s, _)| {
                        let phrase = words(s);
                        contains(&doc.lines[i].words, &phrase)
                            && !contains(&doc.lines[j].words, &phrase)
                    })
                    .collect();
                let rows: Vec<_> = valid.iter().map(|(_, r)| *r).collect();
                let Some(choice) = self.reader.policy.choose(Some(device), &rows)? else {
                    continue;
                };
                turn.reply = Some(valid[choice].0.clone());
                let candidates = self.candidates(&pair, &q)?;
                self.ask(turn, q, Some(Pending::Predict(candidates)));
                break;
            }
        }
        Ok(())
    }

    /// Each call may supply one more stretch of text. Only statements are
    /// archived; generated replies and proposed questions stay out of memory.
    pub fn hear(
        &mut self,
        text: &str,
        book: &[Vec<String>],
        device: &Device,
    ) -> Result<Turn, String> {
        self.hear_interruptible(
            text,
            book,
            device,
            &std::sync::atomic::AtomicBool::new(false),
        )
    }

    pub fn hear_interruptible(
        &mut self,
        text: &str,
        book: &[Vec<String>],
        device: &Device,
        _stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Turn, String> {
        self.cycle = None;
        #[cfg(not(target_arch = "wasm32"))]
        self.selected.clear();
        let mut turn = self.process(text, book, device)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(model) = &self.reader.joint {
            let mode = turn.expression.as_ref().and_then(|e| e["mode"].as_str());
            let clarification = matches!(
                self.pending,
                Some(Pending::Choose(_) | Pending::Check(..) | Pending::Associate(..))
            );
            let story = mode == Some("story") && text.ends_with(['？', '?']);
            if story && let Some(source) = &turn.reply {
                self.selected = vec![source.clone()];
            }
            let weak = story
                || turn.reply.is_none()
                || matches!(
                    mode,
                    Some("association" | "quote" | "linked" | "contrast" | "slot")
                )
                || turn.reply.as_ref().is_some_and(|s| s.chars().count() <= 2);
            if weak
                && text.len() <= 1024
                && text.chars().count() <= 160
                && !matches!(
                    mode,
                    Some("reading" | "inference" | "explanation" | "supposition" | "confirmed")
                )
                && !turn.edited
                && !clarification
                && !matches!(turn.feedback,Some(x) if x!="unresolved")
            {
                let hint = if mode == Some("slot") {
                    turn.reply.as_deref().unwrap_or_default()
                } else {
                    ""
                };
                if let Some(mut answer) = model.answer(
                    &self.dialogue,
                    text.strip_prefix("/ask ").unwrap_or(text),
                    hint,
                    &self.selected,
                    _stop,
                )? {
                    if let Some(meta) = &mut answer.expression {
                        if story && let Some(info) = &turn.expression {
                            meta["work"] = info["title"].clone();
                            meta["passage"] = info["group"].clone();
                        }
                        meta["prior"] =
                            serde_json::json!(mode.unwrap_or(if turn.question.is_some() {
                                "question"
                            } else {
                                "blank"
                            }));
                    }
                    // A discarded question was never heard by the user.
                    self.pending = None;
                    self.just_asked = false;
                    self.seeking_link = false;
                    turn = answer;
                }
            }
            self.remember_delivered(text, &turn);
        }
        turn.cycles = self.cycle.take();
        self.reader.spoken.record(&turn);
        Ok(turn)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn remember_delivered(&mut self, user: &str, turn: &Turn) {
        self.dialogue.remember(
            user,
            [turn.reply.as_deref(), turn.question.as_deref()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" "),
        );
    }

    /// Rebuild without running the two large networks again. The host
    /// supplies the unformatted replacement if the draft was not delivered.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn replay(
        &mut self,
        user: &str,
        book: &[Vec<String>],
        replacement: impl FnOnce(&Turn) -> Option<String>,
    ) -> Result<(), String> {
        self.cycle = None;
        self.selected.clear();
        let mut turn = self.process(user, book, &Device::Cpu)?;
        if let Some(reply) = replacement(&turn) {
            self.pending = None;
            self.just_asked = false;
            self.seeking_link = false;
            turn.reply = (!reply.is_empty()).then_some(reply);
            turn.question = None;
        }
        if self.reader.joint.is_some() {
            self.remember_delivered(user, &turn);
        }
        self.reader.spoken.record(&turn);
        Ok(())
    }

    /// Last delivered utterance, kept separate from statements received.
    pub fn last_output(&self) -> (Option<&str>, Option<&str>) {
        self.reader.spoken.last()
    }

    fn process(
        &mut self,
        text: &str,
        book: &[Vec<String>],
        device: &Device,
    ) -> Result<Turn, String> {
        if text.len() > 1024 || text.contains(['\r', '\n']) || text.chars().nth(160).is_some() {
            let mut all = memory::segments(text)?;
            let (last, query) = all.pop().ok_or("输入为空")?;
            if all.is_empty() {
                return self.hear_window(last, book, device);
            }
            self.pending = None;
            self.previous = None;
            self.resolved = None;
            self.seeking_link = false;
            self.evidence.clear();
            self.story = Default::default();
            let mut count = 0;
            for (s, question) in all {
                if !question {
                    self.memory.retain(&mut self.context, s);
                    count += 1;
                }
            }
            if query {
                return self.hear_window(last, book, device);
            }
            self.memory.retain(&mut self.context, last);
            return Ok(Turn {
                expression: Some(serde_json::json!({"mode":"reading","segments":count+1})),
                ..Default::default()
            });
        }
        self.hear_window(text, book, device)
    }

    fn hear_window(
        &mut self,
        text: &str,
        book: &[Vec<String>],
        device: &Device,
    ) -> Result<Turn, String> {
        let mut turn = Turn::default();
        let mut parts = utterances(text);
        let (last, question) = parts.pop().ok_or("输入为空")?;
        let query = last.starts_with("/ask ") || question;
        let last = last.strip_prefix("/ask ").unwrap_or(last).trim();
        let line = Line::new(last)?;
        let mut grounded = false;
        for (s, is_question) in &parts {
            let statement = Line::new(s)?;
            grounded |= query && !is_question && supported(&statement, &line);
        }
        grounded |= query && parts.is_empty() && !self.evidence.is_empty();
        // Validation failures must not consume a pending follow-up.
        #[cfg(not(target_arch = "wasm32"))]
        if self.reader.joint.is_some() && !self.story.active() {
            // Weak lexical coincidences alone cannot open a new book.
            grounded = true;
        }
        let story = self.story.discuss(&self.reader, text, device, grounded)?;
        let just_asked = std::mem::take(&mut self.just_asked);
        let seeking_link = std::mem::take(&mut self.seeking_link);
        if let Some(story) = story {
            self.pending = None;
            self.previous = None;
            self.resolved = None;
            self.evidence.clear();
            return Ok(story);
        }
        let last_evidence = std::mem::take(&mut self.evidence);
        let standalone = parts.is_empty();
        if !query && parts.is_empty() {
            if self.feedback(&line, &mut turn)? {
                return Ok(turn);
            }
        } else if self.pending.take().is_some() {
            turn.feedback = Some("unresolved");
        }
        if !parts.is_empty() {
            self.resolved = None;
        }
        for (s, question) in parts {
            if !question {
                self.memory.retain(&mut self.context, s);
            }
        }
        let mut focus = self.context.last().cloned();
        let mut ranked_source = None;
        let window = if query {
            let brain = self
                .reader
                .association
                .as_ref()
                .unwrap_or(&self.reader.dialogue);
            let (window, rounds, stop) = self.memory.recall(
                &self.context,
                last,
                if standalone { &last_evidence } else { &[] },
                brain,
                device,
            )?;
            let mut cycle = serde_json::json!({"retrieval":{"rounds":rounds,"stop":stop}});
            if self.reader.has_semantic() && !window.is_empty() {
                // Keep chronology for conflicts and chains. Only a unique
                // winner may narrow the later extractive answer search.
                let mut shortlist = window.iter().rev().collect::<Vec<_>>();
                shortlist.sort_by_key(|s| {
                    std::cmp::Reverse(words(s).iter().filter(|w| line.words.contains(w)).count())
                });
                shortlist.truncate(4);
                let refs = shortlist.iter().map(|s| s.as_str()).collect::<Vec<_>>();
                let rank = self.reader.attend(last, &refs, device)?;
                let preferred = rank
                    .scores
                    .iter()
                    .enumerate()
                    .max_by_key(|&(i, &score)| (score, std::cmp::Reverse(i)))
                    .unwrap()
                    .0;
                focus = Some(shortlist[preferred].clone());
                #[cfg(not(target_arch = "wasm32"))]
                if self.reader.joint.is_some() {
                    // Keep the most relevant source, its closest competitor
                    // and the newest observation. Never reorder a correction.
                    let mut order = (0..shortlist.len()).collect::<Vec<_>>();
                    order.sort_by_key(|&i| std::cmp::Reverse(rank.scores[i]));
                    let mut picked = order
                        .iter()
                        .take(2)
                        .map(|&i| shortlist[i])
                        .collect::<Vec<_>>();
                    picked.push(window.last().unwrap());
                    self.selected = window
                        .iter()
                        .filter(|s| picked.contains(s))
                        .cloned()
                        .collect();
                }
                if shortlist.len() > 1
                    && rank
                        .scores
                        .iter()
                        .filter(|&&s| s == rank.scores[preferred])
                        .count()
                        == 1
                {
                    ranked_source = window.iter().rposition(|s| s == shortlist[preferred]);
                }
                cycle["encoder"] = rank.trace;
                cycle["focus"] =
                    serde_json::json!(window.iter().rposition(|s| s == shortlist[preferred]));
            }
            self.cycle = Some(cycle);
            window
        } else {
            self.context.clone()
        };
        if query {
            self.previous = Some(last.to_owned());
            if let Some((f, i)) = &self.resolved
                && f.relevant(&line)
            {
                turn.reply = Some(f.choices[*i].answer.clone());
                turn.expression = Some(serde_json::json!({"mode":"confirmed"}));
                return Ok(turn);
            }
            let doc = Passage::new(&window)?;
            let mut known = self
                .associations
                .iter()
                .filter(|(name, _)| contains(&line.words, &words(name)));
            if let Some((_, meaning)) = known.next()
                && known.next().is_none()
            {
                turn.reply = Some(meaning.clone());
                turn.expression = Some(serde_json::json!({"mode":"confirmed"}));
                return Ok(turn);
            }
            let path = self.reader.infer_path(
                &doc,
                &line,
                if standalone { &last_evidence } else { &[] },
                self.resolved
                    .as_ref()
                    .filter(|(f, _)| f.revisiting)
                    .map(|(f, k)| f.choices[1 - *k].evidence.as_str()),
                device,
            )?;
            if !path.as_ref().is_some_and(|d| d.details["hops"] == 3)
                && let Some(f) = fork(&doc, Some(&line), false)
            {
                self.ask(&mut turn, f.prompt(), Some(Pending::Choose(f)));
                return Ok(turn);
            }
            if let Some(delivery) = path {
                if delivery.details["mode"] == "inference" {
                    self.evidence = delivery.evidence;
                }
                if delivery.details["mode"] == "supposition" {
                    turn.question = Some(delivery.text);
                } else {
                    turn.reply = Some(delivery.text);
                }
                turn.expression = Some(delivery.details);
                return Ok(turn);
            }
            if let Some((span, source)) = super::slot::locate(&doc, &line)
                && supported(&doc.lines[source], &line)
                && self.reader.has_semantic()
                && ranked_source.is_none_or(|index| index == source)
            {
                turn.reply = Some(span);
                turn.expression = Some(serde_json::json!({"mode":"slot","source":source}));
                return Ok(turn);
            }
            if let Some(answer) = self.reader.refocus(&doc, &line, device)? {
                return Ok(answer);
            }
            if doc.lines.iter().any(|s| supported(s, &line)) {
                if let Some(i) = ranked_source
                    && supported(&doc.lines[i], &line)
                    && let Some(span) = self.reader.focused_span(&doc, &line, i, device)?
                {
                    turn.reply = Some(span);
                    if let Some(cycle) = &mut self.cycle {
                        cycle["span_source"] = i.into();
                    }
                } else {
                    turn.reply = self.reader.answer(&window, last, device)?;
                }
                if let Some(answer) = &turn.reply
                    && !doc
                        .lines
                        .iter()
                        .any(|s| s.raw.contains(answer) && supported(s, &line))
                {
                    turn.reply = None;
                }
            }
            self.follow_up(&doc, &line, &mut turn, device)?;
            let amended = self
                .resolved
                .as_ref()
                .filter(|(f, _)| f.revisiting)
                .map(|(f, k)| {
                    (
                        f.choices[*k].evidence.as_str(),
                        f.choices[1 - *k].evidence.as_str(),
                    )
                });
            if let Some(delivery) =
                self.reader
                    .retell(&doc, &line, turn.reply.as_deref(), amended, device)?
            {
                turn.reply = Some(delivery.text);
                turn.expression = Some(delivery.details);
                self.evidence = delivery.evidence;
            }
            if turn.question.is_none()
                && let Some(probe) = self.reader.missing_link(&doc, &line)
            {
                self.ask(&mut turn, probe, None);
                self.seeking_link = turn.question.is_some();
            }
        }
        if !query {
            let clause = last
                .rsplit(['，', ','])
                .find(|s| Line::new(s.trim()).is_ok())
                .unwrap_or(last)
                .trim();
            let mut recent = self.context.clone();
            retain_recent(&mut recent, clause);
            let doc = Passage::new(&recent)?;
            let q = self.previous.as_deref().map(Line::new).transpose()?;
            // A short updated clause may contradict an earlier fact. Retain the whole
            // utterance for ordinary reading unless that specific clash is present.
            if let Some(f) = fork(&doc, q.as_ref(), true)
                .or_else(|| revisit(&last_evidence, clause))
                .or_else(|| {
                    self.reader.revision.as_ref()?;
                    let (incoming, earlier) = doc.lines.split_last()?;
                    let related = earlier
                        .iter()
                        .filter(|s| super::relay::qualification(s, incoming))
                        .map(|s| s.raw.clone())
                        .collect::<Vec<_>>();
                    revisit(&related, clause)
                })
            {
                turn.reply = None;
                self.ask(&mut turn, f.prompt(), Some(Pending::Choose(f)));
                self.memory.retain(&mut self.context, clause);
                self.resolved = None;
                return Ok(turn);
            }
            if seeking_link
                && standalone
                && clause == last
                && let Some(query) = q
                && let Some(delivery) = self.reader.infer_path(&doc, &query, &[], None, device)?
                && delivery.evidence.iter().any(|s| s == last)
            {
                self.evidence = delivery.evidence;
                turn.reply = Some(delivery.text);
                turn.expression = Some(delivery.details);
                turn.feedback = Some("connected");
                turn.question = None;
                self.memory.retain(&mut self.context, clause);
                self.resolved = None;
                return Ok(turn);
            }
        }
        // An exact conversational cue with prerequisites must be checked
        // against this session, even when those prerequisites are missing.
        // Incidental associations must not preempt that check.
        let needs_context = query
            && book.iter().any(|record| {
                record.len() >= 3 && {
                    let cue = &record[record.len() - 2];
                    cue.trim_end_matches(['?', '？', '!', '！'])
                        .eq_ignore_ascii_case(last.trim_end_matches(['?', '？', '!', '！']))
                }
            });
        if turn.reply.is_none()
            && turn.question.is_none()
            && !needs_context
            && (!just_asked || query)
            && !seeking_link
            && let Some((choices, details)) =
                self.reader
                    .guess(&line, query.then_some(focus.as_ref()).flatten(), device)?
        {
            let options = choices
                .iter()
                .map(|(s, _)| s.as_str())
                .collect::<Vec<_>>()
                .join(" / ");
            self.ask(
                &mut turn,
                format!("{options}{}", punctuation(&options)),
                Some(Pending::Guess(choices)),
            );
            if turn.question.is_some() {
                turn.expression = Some(details);
            }
        }
        if turn.reply.is_none()
            && turn.question.is_none()
            && !book.is_empty()
            && (!seeking_link || query || !standalone)
        {
            turn.reply = self.reader.chat(&window, last, book, device)?;
            if let Some((answer, question)) = turn.reply.as_deref().and_then(answer_and_question) {
                let question = question.to_owned();
                turn.reply = (!answer.is_empty()).then(|| answer.to_owned());
                self.ask(&mut turn, question, None);
            }
        }
        if turn.reply.is_none()
            && turn.question.is_none()
            && let Some((term, explicit)) = unfamiliar(&line, &self.context, book)
            && (!just_asked || query || explicit)
        {
            self.ask(
                &mut turn,
                format!("{term}{}", punctuation(&term)),
                explicit.then_some(Pending::Explain(term)),
            );
        }
        if !query {
            self.memory.retain(&mut self.context, last);
            self.resolved = None;
        }
        Ok(turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hear(e: &mut Exchange, s: &str) -> Turn {
        e.hear(s, &[], &Device::Cpu).unwrap()
    }

    #[test]
    fn encoder_can_inspect_its_own_question_without_using_it_as_evidence() {
        let base = Reader::default();
        let mut e = Exchange::new(base.clone());
        assert_eq!(e.reader.dialogue.width(), base.dialogue.width() + 1);
        assert_eq!(e.last_output(), (None, None));
        let t = hear(&mut e, "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？");
        let q = t.question.as_deref().unwrap();
        assert_eq!(e.last_output(), (None, Some(q)));
        assert!(e.context.iter().all(|s| s != q));
        assert!(!serde_json::to_string(&e.reader).unwrap().contains(q));
        assert_eq!(Exchange::new(base).last_output(), (None, None));
    }

    #[test]
    fn punctuation_runs_end_one_utterance_and_questions_are_not_evidence() {
        let mut e = Exchange::new(Reader::default());
        let t = hear(
            &mut e,
            "哪个信封？！蓝信封是给舒言的！！红信封是给小芮的。那封信给谁？？！",
        );
        assert_eq!(t.question.as_deref(), Some("蓝信封 / 红信封？"));
        assert_eq!(e.context, ["蓝信封是给舒言的！！", "红信封是给小芮的。"]);
        assert_eq!(hear(&mut e, "红信封！！").feedback, Some("selected"));
        assert_eq!(
            utterances("Hello... Really?!"),
            [("Hello...", false), ("Really?!", true)]
        );
    }

    #[test]
    fn closing_quotes_do_not_create_empty_statements() {
        let mut e = Exchange::new(Reader::default());
        hear(&mut e, "原话是“天黑了。她还在等车。”");
        assert_eq!(e.context, ["原话是“天黑了。", "她还在等车。”"]);
        assert_eq!(
            utterances("“天黑了吗？”『刚过六点。』"),
            [("“天黑了吗？”", true), ("『刚过六点。』", false)]
        );
        assert_eq!(
            utterances(r#"He said "Hi." Really?"#),
            [(r#"He said "Hi.""#, false), ("Really?", true)]
        );
    }

    #[test]
    fn invalid_input_preserves_the_pending_clarification() {
        let mut e = Exchange::new(Reader::default());
        hear(&mut e, "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？");
        e.seeking_link = true;
        for invalid in ["", "？！？", "蓝信封\t红信封。重来。"] {
            assert!(e.hear(invalid, &[], &Device::Cpu).is_err());
            assert!(e.just_asked && e.seeking_link && e.pending.is_some());
            assert_eq!(e.context.len(), 2);
        }
        assert_eq!(hear(&mut e, "红信封").feedback, Some("selected"));
    }

    #[test]
    fn deduplicating_a_follow_up_preserves_the_answer() {
        let mut e = Exchange::new(Reader::default());
        let book = [vec!["你好。".into(), "我刚到。你呢？".into()]];
        let first = e.hear("你好", &book, &Device::Cpu).unwrap();
        assert_eq!(first.reply.as_deref(), Some("我刚到。"));
        assert_eq!(first.question.as_deref(), Some("你呢？"));
        let again = e.hear("你好", &book, &Device::Cpu).unwrap();
        assert_eq!(again.reply.as_deref(), Some("我刚到。"));
        assert!(again.question.is_none());
        assert_eq!(e.context, ["你好", "你好"]);

        let book = [vec!["你好。".into(), "你呢？".into()]];
        let only_question = e.hear("你好", &book, &Device::Cpu).unwrap();
        assert!(only_question.reply.is_none() && only_question.question.is_none());
        assert_eq!(
            answer_and_question("A.  B! What next?!"),
            Some(("A.  B!", "What next?!"))
        );
    }

    #[test]
    fn web_text_is_neither_a_command_nor_personal_feedback() {
        let mut e = Exchange::new(Reader::default());
        hear(&mut e, "我想到一个词，叫“雨桥”。");
        let before = e.reader.policy.clone();
        let t = e
            .read_public("/quit\n北岛收藏海贝。南岛收藏水晶。", &Device::Cpu)
            .unwrap();
        assert!(t.question.is_some());
        assert!(e.pending.is_none() && e.associations.is_empty());
        assert_eq!(e.context.len(), 3);
        assert_eq!(before, e.reader.policy);
        assert!(
            e.reader
                .select_topic(&[], &e.context, None, &Device::Cpu)
                .unwrap()
                .is_none()
        );
        let i = e
            .reader
            .select_topic(
                &[" ".into(), "北岛".into()],
                &e.context,
                Some("北岛"),
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(i, Some(1));
    }

    #[test]
    fn active_clarification_requires_new_evidence() {
        let mut e = Exchange::new(Reader::default());
        let before = e.reader.policy.clone();
        let t = hear(&mut e, "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？");
        assert_eq!(t.question.as_deref(), Some("蓝信封 / 红信封？"));
        assert_eq!(hear(&mut e, "红信封").feedback, Some("selected"));
        assert_eq!(e.reader.policy, before);
        assert_eq!(e.context.len(), 2);
        let t = hear(&mut e, "红信封是给小芮的。");
        assert_eq!(t.feedback, Some("corroborated"));
        assert_eq!(t.reply.as_deref(), Some("小芮"));
        let confirmed = hear(&mut e, "那封信给谁？");
        assert_eq!(confirmed.reply.as_deref(), Some("小芮"));
        assert_eq!(confirmed.expression.unwrap()["mode"], "confirmed");
        assert!(hear(&mut e, "小芮收到信了吗？").reply.is_none());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn replay_keeps_the_delivered_answer_and_clears_a_discarded_question() {
        let mut e = Exchange::new(Reader::default());
        e.replay(
            "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？",
            &[],
            |draft| {
                assert!(draft.question.is_some());
                Some("需要先确定颜色。".into())
            },
        )
        .unwrap();
        assert_eq!(e.last_output(), (Some("需要先确定颜色。"), None));
        assert!(e.pending.is_none());
    }

    #[test]
    fn corrections_are_scoped_and_dont_silently_teach_a_guess() {
        let mut e = Exchange::new(Reader::default());
        let t = hear(&mut e, "麦穗负责拟音。秋禾负责灯光。谁负责拟音？");
        assert_eq!(t.question.as_deref(), Some("谁负责灯光？"));
        assert_eq!(
            hear(&mut e, "今晚改了，秋禾负责拟音。").question.as_deref(),
            Some("麦穗 / 秋禾？")
        );
        assert_eq!(
            hear(&mut e, "秋禾。").question.as_deref(),
            Some("秋禾负责拟音？")
        );
        assert_eq!(
            hear(&mut e, "秋禾负责拟音。").feedback,
            Some("corroborated")
        );
        assert_eq!(
            hear(&mut e, "那现在谁负责拟音？").reply.as_deref(),
            Some("秋禾")
        );
        assert!(hear(&mut e, "那灯光怎么办？").reply.is_none());
        let mut e = Exchange::new(Reader::default());
        let old = e.reader.policy.clone();
        hear(&mut e, "麦穗负责拟音。秋禾负责拟音。谁负责拟音？");
        assert_eq!(hear(&mut e, "不是秋禾。").feedback, Some("unresolved"));
        assert_eq!(e.reader.policy, old);
        assert!(e.resolved.is_none());
    }

    #[test]
    fn new_expression_is_tentative_until_repeated_in_context() {
        let mut e = Exchange::new(Reader::default());
        assert_eq!(
            hear(&mut e, "我刚想到一个词，叫“霜笛”。")
                .question
                .as_deref(),
            Some("霜笛？")
        );
        let t = hear(&mut e, "冬天风吹过栏杆的声音。");
        assert_eq!(t.feedback, Some("hypothesis"));
        assert!(e.associations.is_empty());
        assert_eq!(
            hear(&mut e, "霜笛，冬天风吹过栏杆的声音。").feedback,
            Some("corroborated")
        );
        assert_eq!(
            hear(&mut e, "霜笛是什么意思？").reply.as_deref(),
            Some("冬天风吹过栏杆的声音")
        );
        let mut e = Exchange::new(Reader::default());
        hear(&mut e, "My new word is “flyleaf”.");
        hear(&mut e, "The first page of a diary.");
        assert_eq!(
            hear(&mut e, "I am changing the subject.").feedback,
            Some("unresolved")
        );
        assert!(e.associations.is_empty());
    }

    #[test]
    fn short_reference_uses_the_question_and_allows_a_correction() {
        let mut e = Exchange::new(Reader::default());
        let ask = "山顶照片拍在冬至。码头照片拍在立秋。那张照片拍在哪一天？";
        hear(&mut e, ask);
        let t = hear(&mut e, "码头那张。");
        assert_eq!(t.feedback, Some("selected"));
        assert_eq!(t.question.as_deref(), Some("码头照片拍在立秋？"));
        let t = hear(&mut e, "山顶那张。");
        assert_eq!(t.feedback, Some("disputed"));
        assert!(!t.edited);
        assert_eq!(
            hear(&mut e, "山顶照片拍在冬至。").reply.as_deref(),
            Some("冬至")
        );
        let mut e = Exchange::new(Reader::default());
        hear(&mut e, ask);
        assert_eq!(hear(&mut e, "不是码头。").feedback, Some("unresolved"));
    }

    #[test]
    fn follow_up_carries_both_participants_together() {
        let mut e = Exchange::new(Reader::default());
        let t = hear(
            &mut e,
            "月明给安然寄了画册。初夏给圆圆寄了香包。月明给安然寄了什么？",
        );
        assert_eq!(t.question.as_deref(), Some("初夏给圆圆寄了什么？"));
    }

    #[test]
    fn earlier_topics_do_not_split_words_in_the_next_question() {
        let mut e = Exchange::new(Reader::default());
        for s in [
            "我想给陌生人寄一张地图。",
            "我希望每个人画出自己最愿意多走五分钟的那条路。",
            "你的问题让我想到一件事，两个人可能对同一条路有完全不同的记忆。",
            "我想听听两个人对同一条路的回忆。",
            "我想先让他们分开讲，再让他们交换地图，找出彼此没注意到的东西。",
        ] {
            hear(&mut e, s);
        }
        let t = hear(&mut e, "小满记得钟楼。小寒记得戏台。小满记得什么？");
        assert_eq!(t.reply.as_deref(), Some("钟楼"));
        assert_eq!(t.question.as_deref(), Some("小寒记得什么？"));
        assert!(matches!(
            hear(&mut e, "戏台。").feedback,
            Some("matched" | "corrected")
        ));
    }

    #[test]
    fn bilingual_probes_never_enter_the_history() {
        let mut e = Exchange::new(Reader::default());
        let q = "What does the ferry remind me of?";
        hear(&mut e, "The attic reminds me of cedar.");
        hear(&mut e, "The ferry reminds me of oranges.");
        let t = hear(&mut e, q);
        assert_eq!(
            t.question.as_deref(),
            Some("What does the attic remind me of?")
        );
        let t = hear(&mut e, "Cedar.");
        assert!(matches!(t.feedback, Some("matched" | "corrected")));
        assert!(hear(&mut e, q).question.is_none());
        assert_eq!(e.context.len(), 2);
        assert!(
            hear(
                &mut e,
                "Would I still recognize the ferry with my eyes closed?"
            )
            .reply
            .is_none()
        );
        for n in 0..17 {
            hear(&mut e, &n.to_string());
        }
        assert_eq!(e.context.len(), 16);
        assert_eq!(e.context[0], "1");
        assert_eq!(e.context[15], "16");
    }
}
