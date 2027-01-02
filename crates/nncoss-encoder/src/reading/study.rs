//! 练习与无标注阅读共用数值回放。实验结束后，回放记录不保留原句。
use super::{Brain, Case, Device, Line, Options, Passage, Reader, Row, contains, strength};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, VecDeque},
    ops::Range,
};

mod coverage;
mod reflection;
use coverage::Coverage;
use reflection::{Material, Reflection};

const HISTORY: usize = 64;
const CANDIDATES: usize = 48;

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Check {
    rows: Vec<Row>,
    correct: Vec<bool>,
}

impl Check {
    fn valid(&self) -> bool {
        self.rows.len() == self.correct.len()
            && self.rows.len() <= CANDIDATES
            && self.correct.contains(&true)
            && self.rows.iter().flatten().all(|v| (0..=32).contains(v))
    }

    fn passes(&self, brain: &Brain) -> bool {
        reflection::winner(&self.rows, brain).is_some_and(|i| self.correct[i])
    }
}

#[derive(Serialize, Deserialize)]
pub struct Study {
    reader: Reader,
    #[serde(skip)]
    ambient: Vec<Vec<Line>>,
    rng: u64,
    turns: u64,
    experiments: [u64; 3],
    successes: [u64; 3],
    edits: u64,
    structural: u64,
    evaluated: u64,
    missing: u64,
    memory: VecDeque<Check>,
    #[serde(default)]
    archive: VecDeque<Check>,
    #[serde(default)]
    dialogue: Dialogue,
    #[serde(default)]
    inquiry: Inquiry,
    #[serde(default)]
    reflection: Reflection,
    #[serde(default)]
    coverage: Coverage,
    #[serde(default)]
    relay: super::relay::Lab,
    last: Option<Value>,
}

#[derive(Default, Serialize, Deserialize)]
struct Dialogue {
    attempts: u64,
    recalled: u64,
    edits: u64,
    last: Option<Value>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Inquiry {
    attempts: u64,
    skipped: u64,
    experiments: u64,
    both_correct: u64,
    failed: u64,
    no_candidate: u64,
    #[serde(alias = "replayed")]
    recorded: u64,
    edits: u64,
    structural: u64,
    #[serde(default, deserialize_with = "inquiry_last")]
    last: Option<Value>,
}

// 旧存档里的最近一次实验也是动态 JSON，字段别名不会自动作用于其内部。
fn inquiry_last<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<Value>, D::Error> {
    let mut last = Option::<Value>::deserialize(de)?;
    if let Some(Value::Object(fields)) = &mut last
        && let Some(old) = fields.remove("replayed")
    {
        fields.entry("recorded").or_insert(old);
    }
    Ok(last)
}

impl Default for Study {
    fn default() -> Self {
        Self {
            reader: Reader::default(),
            ambient: Vec::new(),
            rng: 0x803b3579b71e9a01,
            turns: 0,
            experiments: [0; 3],
            successes: [0; 3],
            edits: 0,
            structural: 0,
            evaluated: 0,
            missing: 0,
            memory: VecDeque::new(),
            archive: VecDeque::new(),
            dialogue: Dialogue::default(),
            inquiry: Inquiry::default(),
            reflection: Reflection::default(),
            coverage: Coverage::default(),
            relay: super::relay::Lab::default(),
            last: None,
        }
    }
}

struct Probe {
    questions: [String; 2],
    context: Vec<String>,
    other: Vec<String>,
    source: usize,
    intervention: Change,
    tests: [Options; 2],
    priority: usize,
}

struct Cloze {
    sources: [usize; 2],
    holes: [Range<usize>; 2],
    questions: [String; 2],
    contexts: [Vec<usize>; 2],
    tests: [Options; 2],
    priority: usize,
}

// 寻找第三句里重现的对比项。没有平行句时，改找两句共享的连续片段。
// 只保存位置，候选评分不接收被遮住的原文。
fn openings(doc: &Passage) -> Vec<(usize, usize, usize)> {
    let mut slots = vec![];
    for (a, b, parts) in &doc.pairs {
        for part in parts {
            for (i, span) in [(*a, &part.left), (*b, &part.right)] {
                let phrase = &doc.lines[i].words[span.clone()];
                if part.strength < 6 || strength(phrase) < 2 {
                    continue;
                }
                for (j, line) in doc.lines.iter().enumerate() {
                    if j != *a
                        && j != *b
                        && let Some(u) = line.words.windows(phrase.len()).position(|w| w == phrase)
                    {
                        slots.push((j, u, u + phrase.len()));
                    }
                }
            }
        }
    }
    if slots.is_empty() {
        for (i, line) in doc.lines.iter().enumerate() {
            for u in 0..line.words.len() {
                let end = (u + 5).min(line.words.len());
                for v in (u + 1..=end).rev() {
                    let phrase = &line.words[u..v];
                    if strength(phrase) >= 2
                        && doc
                            .lines
                            .iter()
                            .any(|s| s.words != line.words && contains(&s.words, phrase))
                    {
                        // Do not cut the beginning off a longer shared phrase. A
                        // shorter suffix can otherwise split a word in mid-syllable.
                        if u == 0
                            || !doc.lines.iter().any(|s| {
                                s.words != line.words && contains(&s.words, &line.words[u - 1..v])
                            })
                        {
                            slots.push((i, u, v));
                        }
                        break;
                    }
                }
            }
        }
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

fn hidden(line: &Line, hole: &Range<usize>) -> Option<String> {
    let phrase = &line.words[hole.clone()];
    if hole.len() == line.words.len()
        || line.raw.contains('□')
        || line
            .words
            .windows(hole.len())
            .filter(|w| *w == phrase)
            .count()
            != 1
    {
        return None;
    }
    let before = &line.raw[..line.offsets[hole.start].start];
    let after = &line.raw[line.offsets[hole.end - 1].end..];
    let question = format!(
        "{}□{}?",
        before,
        after.trim_end_matches(['。', '.', '?', '？', '!', '！'])
    );
    (question.len() <= 1024).then_some(question)
}

enum Change {
    // 遮掉两个平行句中对应的片段，由未经遮挡的原文核验。
    Mask([String; 2]),
    // 将两个实体同时交换，按同样的置换核验所指对象。
    Exchange(String, String),
    // 加入另一段经历，检验是否被不相干的事实带偏。
    Distractor,
}

fn exchange(s: &str, x: &str, y: &str) -> String {
    s.replace(x, "\u{0}").replace(y, x).replace('\0', y)
}

// 仅改变完整词段，不允许把词内子串、交叠片段或同名的其他位置拆开。
fn swappable(s: &str, x: &str, y: &str) -> bool {
    fn boundary(s: &str, part: &str) -> bool {
        !part.is_ascii()
            || s.match_indices(part).all(|(i, _)| {
                !s[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
                    && !s[i + part.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
            })
    }
    if s.contains('\0') || !boundary(s, x) || !boundary(s, y) {
        return false;
    }
    if !s.contains(x) && !s.contains(y) {
        return true;
    }
    let changed = exchange(s, x, y);
    changed.len() <= 1024 && exchange(&changed, x, y) == s
}

fn mask(s: &str, x: &str) -> String {
    format!(
        "{}?",
        s.trim_end_matches(['。', '.', '?', '？', '!', '！'])
            .replacen(x, "□", 1)
    )
}

fn uncertain(brain: &Brain, options: &Options) -> usize {
    if options.rows.len() < 2 {
        return 0;
    }
    let (mut best, mut second) = (i32::MIN, i32::MIN);
    for row in &options.rows {
        let score = brain.score(row);
        second = second.max(best.min(score));
        best = best.max(score);
    }
    128usize.saturating_sub(best.abs_diff(second) as usize)
}

impl Study {
    pub fn check_conversations(records: &[Vec<String>]) -> Result<(), String> {
        if !(2..=512).contains(&records.len()) {
            return Err("对话材料需要 2..512 段".into());
        }
        for record in records {
            if !(2..=5).contains(&record.len()) {
                return Err("每段对话应有 2..5 句".into());
            }
            for sentence in record {
                crate::validate_turn(sentence)?;
            }
        }
        Ok(())
    }

    pub fn listen(&mut self, records: &[Vec<String>], device: &Device) -> Result<(), String> {
        if !(2..=512).contains(&records.len()) {
            return Err("对话材料数量越界".into());
        }
        let index = self.draw(records.len());
        let event =
            crate::conversation::rehearse(&mut self.reader.dialogue, records, device, index)?;
        if !event.is_null() {
            self.dialogue.attempts += 1;
            self.dialogue.recalled += u64::from(event["recalled"] == true);
            self.dialogue.edits += u64::from(!event["edit"].is_null());
            self.dialogue.last = Some(event);
        }
        Ok(())
    }

    /// An isolated listener tries to recover the selected events from each proposed utterance.
    pub fn relay(&mut self, lines: &[String], device: &Device) -> Result<(), String> {
        self.relay
            .run(&mut self.reader, lines, &self.ambient, device)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.reader.validate()?;
        if !self.relay.valid()
            || self.memory.len() > HISTORY
            || self.archive.len() > HISTORY
            || self.memory.iter().chain(&self.archive).any(|c| !c.valid())
            || !self.reflection.valid(&self.memory, &self.archive)
        {
            return Err("无效的文字实验记录".into());
        }
        Ok(())
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    pub fn set_scenes(&mut self, scenes: &[&[String]]) -> Result<(), String> {
        self.reader.set_scenes(scenes)
    }

    /// Background dialogue can disrupt a prediction. It is never a target,
    /// a live chat participant, or part of the saved projection.
    pub fn set_ambient(&mut self, scenes: &[&[String]]) -> Result<(), String> {
        let mut ambient = Vec::new();
        for lines in scenes {
            if !(2..=8).contains(&lines.len()) {
                return Err("环境对话需要两至八句话".into());
            }
            ambient.push(
                lines
                    .iter()
                    .map(|s| Line::new(s))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        self.ambient = ambient;
        Ok(())
    }

    pub fn check_book(cases: &[Case]) -> Result<(), String> {
        if !(2..=512).contains(&cases.len()) {
            return Err("阅读练习需要 2..512 段".into());
        }
        for c in cases {
            if !(2..=8).contains(&c.context.len())
                || c.answer.trim().is_empty()
                || !c.context.iter().any(|s| s.contains(&c.answer))
                || c.question.contains(&c.answer)
            {
                return Err("练习需要 2..8 句前文和未在问题中出现的原文答案".into());
            }
            Passage::new(&c.context)?;
            Line::new(&c.question)?;
        }
        Ok(())
    }

    pub fn summary(&self) -> Value {
        json!({"turns":self.turns,"dialogue":self.dialogue,"inquiry":self.inquiry,"edits":self.edits,"structural":self.structural,"width":self.reader.policy.width(),
            "reflection":self.reflection.summary(),"coverage":self.coverage,"relay":self.relay.summary(&self.reader),
            "tried":self.evaluated,"no_candidate":self.missing,
            "pairs":self.experiments,"both_correct_before_edit":self.successes,"last":self.last})
    }

    fn draw(&mut self, n: usize) -> usize {
        self.rng = self
            .rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((self.rng >> 32) * n as u64) >> 32) as usize
    }

    // 此接口只收前文和问题，无法根据答案挑题。用未解决程度和已做次数
    // 在不同的干预之间选择，保留随机探测机会。
    fn propose(
        &mut self,
        source: usize,
        context: &[String],
        question: &str,
        extra: &str,
    ) -> Result<Option<Probe>, String> {
        // 这里只保存设计所需的位置和片段，选中后才复制整段上下文。
        enum Design<'a> {
            Mask(usize, usize, &'a str, &'a str),
            Exchange(&'a str, &'a str),
            Distractor(usize),
        }
        let doc = Passage::new(context)?;
        Line::new(question)?;
        Line::new(extra)?;
        let mut designs = vec![];
        for (a, b, parts) in &doc.pairs {
            for part in parts {
                let x = doc.lines[*a].fragment(&part.left);
                let y = doc.lines[*b].fragment(&part.right);
                if part.strength < 6
                    || x.contains(y)
                    || y.contains(x)
                    || strength(&doc.lines[*a].words[part.left.clone()]) < 2
                    || strength(&doc.lines[*b].words[part.right.clone()]) < 2
                {
                    continue;
                }
                if context[*a].matches(x).count() == 1 && context[*b].matches(y).count() == 1 {
                    let first = mask(&context[*a], x);
                    let second = mask(&context[*b], y);
                    if first != second
                        && first.len() <= 1024
                        && second.len() <= 1024
                        && first.contains('□')
                        && second.contains('□')
                    {
                        designs.push(Design::Mask(*a, *b, x, y));
                    }
                }
                if context
                    .iter()
                    .map(String::as_str)
                    .chain([question])
                    .all(|s| swappable(s, x, y))
                    && context.iter().filter(|s| s.contains(x)).count() == 1
                    && context.iter().filter(|s| s.contains(y)).count() == 1
                {
                    designs.push(Design::Exchange(x, y));
                }
            }
        }
        if !context.iter().any(|s| s == extra) {
            designs.push(Design::Distractor(self.draw(context.len() + 1)));
        }
        // 原句合法不保证变换后的字节数和词数仍合法。只跳过无效设计，
        // 原始输入错误和后续设备前向的错误仍由调用方处理。
        let (kind, questions, other, intervention, tests) = loop {
            if designs.is_empty() {
                return Ok(None);
            }
            let i = self.draw(designs.len());
            let (kind, questions, other, intervention) = match designs.swap_remove(i) {
                Design::Mask(a, b, x, y) => (
                    0,
                    [mask(&context[a], x), mask(&context[b], y)],
                    context.to_vec(),
                    Change::Mask([x.to_owned(), y.to_owned()]),
                ),
                Design::Exchange(x, y) => (
                    1,
                    [question.to_owned(), exchange(question, x, y)],
                    context.iter().map(|s| exchange(s, x, y)).collect(),
                    Change::Exchange(x.to_owned(), y.to_owned()),
                ),
                Design::Distractor(pos) => {
                    let mut other = context.to_vec();
                    other.insert(pos, extra.to_owned());
                    (
                        2,
                        [question.to_owned(), question.to_owned()],
                        other,
                        Change::Distractor,
                    )
                }
            };
            if kind == 1 && questions[1] != question && Line::new(&questions[1]).is_err() {
                continue;
            }
            let Ok(b) = Passage::new(&other).and_then(|p| p.options(&questions[1])) else {
                continue;
            };
            let Ok(a) = doc.options(&questions[0]) else {
                continue;
            };
            break (kind, questions, other, intervention, [a, b]);
        };
        let seen = self.experiments[kind];
        let priority = uncertain(&self.reader.policy, &tests[0])
            + uncertain(&self.reader.policy, &tests[1])
            + 150 / (seen + 1).isqrt() as usize
            + self.draw(160);
        Ok(Some(Probe {
            questions,
            context: context.to_vec(),
            other,
            source,
            intervention,
            tests,
            priority,
        }))
    }

    fn predictions(
        &self,
        tests: &[Options; 2],
        device: &Device,
    ) -> Result<[Option<String>; 2], String> {
        let predict = |t: &Options| -> Result<Option<String>, String> {
            Ok(self
                .reader
                .policy
                .choose(Some(device), &t.rows)?
                .map(|i| t.spans[i].clone()))
        };
        Ok([predict(&tests[0])?, predict(&tests[1])?])
    }

    // 缺失次数、入池数、更新池失误。留出样本不参与决定何时发起修订。
    fn remember(
        &mut self,
        tests: &[Options; 2],
        expected: &[String; 2],
        source: Material,
    ) -> (u64, u64, bool) {
        self.reflection.start(&self.memory, &self.archive);
        let (mut missing, mut recorded) = (0, 0);
        let mut failed = false;
        for (test, answer) in tests.iter().zip(expected) {
            let correct: Vec<_> = test.spans.iter().map(|s| s == answer).collect();
            if !correct.contains(&true) {
                missing += 1;
            } else if test.rows.len() <= CANDIDATES && correct.contains(&false) {
                let check = Check {
                    rows: test.rows.clone(),
                    correct,
                };
                if self.reflection.reserve(source, &check) {
                    continue;
                }
                failed |= self.reflection.observe(
                    source,
                    &check.rows,
                    &check.correct,
                    &self.reader.policy,
                );
                if self.memory.len() == HISTORY {
                    self.memory.pop_front();
                }
                if self.archive.len() < HISTORY && !self.archive.contains(&check) {
                    self.archive.push_back(check.clone());
                }
                self.memory.push_back(check);
                recorded += 1;
                continue;
            }
            self.reflection
                .observe(source, &test.rows, &correct, &self.reader.policy);
        }
        (missing, recorded, failed)
    }

    fn cloze(
        &mut self,
        doc: &Passage,
        (i, u, v): (usize, usize, usize),
    ) -> Result<Option<Cloze>, String> {
        let source = &doc.lines[i];
        let Some(first) = hidden(source, &(u..v)) else {
            return Ok(None);
        };
        // 整句留出，同时排除大小写或标点不同的副本。
        let mut order: Vec<usize> = vec![];
        for (j, line) in doc.lines.iter().enumerate() {
            if line.words != source.words
                && !order.iter().any(|&k| doc.lines[k].words == line.words)
            {
                order.push(j);
            }
        }
        let mut other = order.clone();
        let (j, second, range) = match order.as_slice() {
            [] => return Ok(None),
            &[j] => {
                // 只有两句时交换留出方向，两次预测各自只看到另一句。
                let phrase = &source.words[u..v];
                let line = &doc.lines[j];
                let Some(start) = line.words.windows(phrase.len()).position(|w| w == phrase) else {
                    return Ok(None);
                };
                let range = start..start + phrase.len();
                let Some(q) = hidden(line, &range) else {
                    return Ok(None);
                };
                other[0] = i;
                (j, q, range)
            }
            _ => {
                other.reverse();
                (i, first.clone(), u..v)
            }
        };
        let options = |indices: &[usize], question: &str| {
            let lines: Vec<_> = indices.iter().map(|&k| doc.lines[k].raw.clone()).collect();
            Passage::new(&lines)?.options(question)
        };
        let tests = [options(&order, &first)?, options(&other, &second)?];
        let priority = tests
            .iter()
            .map(|test| {
                let multiple = test.spans.windows(2).any(|w| w[0] != w[1]);
                if multiple && test.rows.len() <= CANDIDATES {
                    128 + uncertain(&self.reader.policy, test)
                } else {
                    usize::from(!test.rows.is_empty()) * 32
                }
            })
            .sum::<usize>()
            + self.draw(16);
        Ok(Some(Cloze {
            sources: [i, j],
            holes: [u..v, range],
            questions: [first, second],
            contexts: [order, other],
            tests,
            priority,
        }))
    }

    /// 只接收本次资料中的原句。观察与练习的实验计数分开，读者和数值回放共享。
    pub fn investigate(&mut self, lines: &[String], device: &Device) -> Result<(), String> {
        if !(2..=8).contains(&lines.len()) {
            return Err("无标注阅读需要 2..8 句原文".into());
        }
        let doc = Passage::new(lines)?;
        let mut slots = openings(&doc);
        let mut best = None;
        for _ in 0..slots.len().min(4) {
            let index = self.draw(slots.len());
            if let Some(p) = self.cloze(&doc, slots.swap_remove(index))?
                && best
                    .as_ref()
                    .is_none_or(|old: &Cloze| p.priority > old.priority)
            {
                best = Some(p);
            }
        }
        let Some(p) = best else {
            self.inquiry.attempts += 1;
            self.inquiry.skipped += 1;
            return Ok(());
        };
        // 完成两次设备预测之后，再按留出位置读回原文核验。缺失证据不会产生标签。
        let answers = self.predictions(&p.tests, device)?;
        // 旁路只得到读者当时能看到的上下文和问题。绝不将新增选项回填到 p.tests。
        let extras = self.coverage.sample().then(|| {
            std::array::from_fn(|k| {
                let visible: Vec<_> = p.contexts[k].iter().map(|&i| &doc.lines[i]).collect();
                coverage::additions(&visible, &p.questions[k], &p.tests[k])
            })
        });
        let expected =
            std::array::from_fn(|k| doc.lines[p.sources[k]].fragment(&p.holes[k]).to_owned());
        self.coverage
            .record(&p.tests, &answers, &expected, &self.reader.policy, extras);
        let pass = answers
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.as_ref() == Some(b));
        let (missing, recorded, failed) = self.remember(&p.tests, &expected, Material::Unlabelled);
        let width = self.reader.policy.width();
        let edit = if recorded > 0 && (failed || (self.inquiry.experiments + 1).is_multiple_of(8)) {
            self.revise()?
        } else {
            Value::Null
        };
        let log = &mut self.inquiry;
        log.attempts += 1;
        log.experiments += 1;
        log.both_correct += u64::from(pass);
        log.failed += u64::from(!pass);
        log.no_candidate += missing;
        log.recorded += recorded;
        log.edits += u64::from(!edit.is_null());
        log.structural += u64::from(width != self.reader.policy.width());
        log.last = Some(json!({
            "attempt":log.attempts,
            "design":if p.sources[0] == p.sources[1] {"reverse"} else {"hold_out_each"},
            "sources":p.sources,"contexts":p.contexts,"questions":p.questions,
            "predictions":answers,"evidence":expected,"both_correct":pass,
            "no_candidate":missing,"recorded":recorded,"edit":edit
        }));
        Ok(())
    }

    pub fn step(&mut self, cases: &[Case], device: &Device) -> Result<(), String> {
        if !(2..=512).contains(&cases.len()) {
            return Err("阅读语料数量越界".into());
        }
        let mut best = None;
        for _ in 0..4 {
            let i = self.draw(cases.len());
            let j = (i + 1 + self.draw(cases.len() - 1)) % cases.len();
            let c = &cases[i];
            let noise = &cases[j].context;
            let Some(extra) = noise.get(self.draw(noise.len())) else {
                continue;
            };
            if let Some(probe) = self.propose(i, &c.context, &c.question, extra)?
                && best
                    .as_ref()
                    .is_none_or(|p: &Probe| p.priority < probe.priority)
            {
                best = Some(probe);
            }
        }
        let Some(p) = best else {
            return Ok(());
        };
        // 两次预测都已完成才准看练习标注。不能用自身输出构造正确答案。
        let answers = self.predictions(&p.tests, device)?;
        let label = &cases[p.source].answer;
        let (kind, expected, design) = match p.intervention {
            Change::Mask(spans) => (0, spans, json!({"mask":true})),
            Change::Exchange(x, y) => {
                let changed = exchange(label, &x, &y);
                if !p.other.iter().any(|s| s.contains(&changed))
                    || p.questions[1].contains(&changed)
                {
                    return Ok(());
                }
                (1, [label.clone(), changed], json!({"exchange":[x,y]}))
            }
            Change::Distractor => (
                2,
                [label.clone(), label.clone()],
                json!({"distractor":true}),
            ),
        };
        self.experiments[kind] += 1;
        self.turns += 1;
        let pass = answers
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.as_ref() == Some(b));
        let (missing, recorded, failed) = self.remember(&p.tests, &expected, Material::Practice);
        self.missing += missing;
        self.successes[kind] += u64::from(pass);
        let edit = if recorded > 0 && (failed || self.turns.is_multiple_of(8)) {
            self.revise()?
        } else {
            Value::Null
        };
        self.last = Some(
            json!({"design":design,"questions":p.questions,"context":p.context,"changed_context":p.other,
            "predictions":answers,"evidence":expected,"both_correct":pass,"edit":edit}),
        );
        Ok(())
    }
}

impl Reader {
    /// 从本轮对话另选一个指代对象继续追问；没有问法时只提出遮词实验。
    /// 只输出问题，不把假设的回答作为观察。
    pub fn question(
        &self,
        context: &[String],
        previous: Option<&str>,
    ) -> Result<Option<String>, String> {
        self.validate()?;
        let doc = Passage::new(context)?;
        if let Some(q) = previous {
            Line::new(q)?;
        }
        // 保留按原顺序排序后会被评估的 32 个不同问题，避免为每一处对齐长期持有长句。
        let mut questions = BTreeSet::new();
        let mut offer = |follow_up: bool, q: String| {
            if q.len() <= 1024 {
                questions.insert((follow_up, q));
                if questions.len() > 32 {
                    questions.pop_first();
                }
            }
        };
        for (a, b, parts) in &doc.pairs {
            for c in parts {
                if c.strength < 6 {
                    continue;
                }
                let x = doc.lines[*a].fragment(&c.left);
                let y = doc.lines[*b].fragment(&c.right);
                if x.contains(y) || y.contains(x) {
                    continue;
                }
                if let Some(q) = previous
                    && q.contains(x) != q.contains(y)
                    && swappable(q, x, y)
                {
                    offer(true, exchange(q, x, y));
                } else if parts.len() >= 2 {
                    offer(false, mask(&context[*a], x));
                    offer(false, mask(&context[*b], y));
                }
            }
        }
        let mut best = None;
        for (follow_up, q) in questions.into_iter().rev() {
            let Ok(options) = doc.options(&q) else {
                continue;
            };
            if options.spans.len() < 2 {
                continue;
            }
            let priority = (follow_up, uncertain(&self.policy, &options));
            if best.as_ref().is_none_or(|(v, _)| priority > *v) {
                best = Some((priority, q));
            }
        }
        Ok(best.map(|(_, q)| q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lessons() -> Vec<Case> {
        serde_json::from_str(include_str!(
            "../../../../modelbook/knowledge/reading-practice.json"
        ))
        .unwrap()
    }

    #[test]
    fn oversized_derived_text_does_not_abort_a_valid_book() {
        let padded = format!("Jo sings.{}", " ".repeat(1024 - "Jo sings.".len()));
        let long_query = format!("{} Jo?", "听".repeat(159));
        assert!(Line::new(&mask(&padded, "Jo")).is_err());
        assert!(Line::new(&exchange(&padded, "Jo", "Ricky Lee")).is_err());
        assert!(Line::new(&exchange(&long_query, "Jo", "Ricky Lee")).is_err());
        let cases = [
            Case {
                context: vec![padded, "Ricky Lee sings.".into()],
                question: "Who sings?".into(),
                answer: "Jo".into(),
            },
            Case {
                context: vec!["Jo sings.".into(), "Ricky Lee sings.".into()],
                question: long_query,
                answer: "Ricky Lee".into(),
            },
        ];
        Study::check_book(&cases).unwrap();
        let mut study = Study::default();
        for c in &cases {
            // 所有生成的变换都越界时跳过；有另一个有效干预时仍然继续。
            assert!(
                study
                    .propose(0, &c.context, &c.question, &c.context[0])
                    .unwrap()
                    .is_none()
            );
            let p = study
                .propose(0, &c.context, &c.question, "Zoe reads.")
                .unwrap()
                .unwrap();
            assert!(matches!(p.intervention, Change::Distractor));
        }
        study.step(&cases, &Device::Cpu).unwrap();
        assert!(
            study
                .propose(0, &cases[0].context, &"听".repeat(161), "Zoe reads.")
                .is_err()
        );
    }

    #[test]
    fn legacy_record_counts_are_preserved_and_renamed() {
        let mut old = json!(Study::default());
        old["inquiry"] = json!({"replayed":17,"last":{"attempt":12,"replayed":2}});
        let study: Study = serde_json::from_value(old).unwrap();
        let saved = json!(study);
        assert_eq!(saved["inquiry"]["recorded"], 17);
        assert_eq!(saved["inquiry"]["last"], json!({"attempt":12,"recorded":2}));
        assert!(saved["inquiry"].get("replayed").is_none());
        assert_eq!(study.summary()["inquiry"], saved["inquiry"]);
    }

    #[test]
    fn inquiry_checks_held_out_text_after_both_predictions() {
        let lines = [
            "Nora collects shells.",
            "Evan collects stamps.",
            "Nora sorted her shells.",
            "NORA sorted her shells!",
        ]
        .map(str::to_owned);
        let dev = Device::Cpu;
        let mut study = Study::default();
        let before = study.reader().clone();
        study.investigate(&lines, &dev).unwrap();
        let log = &study.summary()["inquiry"]["last"];
        assert_eq!(log["design"], "reverse");
        assert_ne!(log["contexts"][0], log["contexts"][1]);
        for k in 0..2 {
            let source = log["sources"][k].as_u64().unwrap() as usize;
            let q = log["questions"][k].as_str().unwrap();
            let evidence = log["evidence"][k].as_str().unwrap();
            assert!(q.contains('□') && !q.contains(evidence));
            assert!(lines[source].contains(evidence));
            let indices: Vec<usize> = serde_json::from_value(log["contexts"][k].clone()).unwrap();
            let context: Vec<_> = indices.iter().map(|&i| lines[i].clone()).collect();
            let hidden = Line::new(&lines[source]).unwrap().words;
            assert!(
                context
                    .iter()
                    .all(|s| Line::new(s).unwrap().words != hidden)
            );
            assert_eq!(
                json!(before.answer(&context, q, &dev).unwrap()),
                log["predictions"][k]
            );
        }
    }

    #[test]
    fn missing_evidence_never_teaches_a_guess() {
        let dev = Device::Cpu;
        let mut study = Study::default();
        let lines = ["Ruth sketches amber.", "Milo collects amber."].map(str::to_owned);
        assert!(study.investigate(&lines[..1], &dev).is_err());
        assert!(study.investigate(&vec![lines[0].clone(); 9], &dev).is_err());
        study.investigate(&lines, &dev).unwrap();
        study
            .investigate(&["春风".into(), "冬雪".into()], &dev)
            .unwrap();
        let log = &study.summary()["inquiry"];
        assert_eq!(log["attempts"], 2);
        assert_eq!(log["skipped"], 1);
        assert_eq!(log["failed"], 1);
        assert_eq!(log["last"]["attempt"], 1);
        assert_eq!(log["last"]["design"], "hold_out_each");
        assert_eq!(log["last"]["evidence"], json!(["amber", "amber"]));
        assert_eq!(log["no_candidate"], 2);
        assert!(study.memory.is_empty() && study.archive.is_empty());
        assert_eq!(study.reader.policy, Brain::explorer());
    }

    #[test]
    fn raw_text_replay_changes_the_reader_and_resumes() {
        let mut old = json!(Study::default());
        old.as_object_mut().unwrap().remove("inquiry");
        let mut study: Study = serde_json::from_value(old).unwrap();
        let lines = ["小陈养了黑猫。", "小周养了白兔。", "小周抱起白兔。"].map(str::to_owned);
        for _ in 0..40 {
            study.investigate(&lines, &Device::Cpu).unwrap();
        }
        assert_eq!(study.turns, 0);
        assert_eq!(study.experiments, [0; 3]);
        assert!(study.inquiry.recorded > 0 && study.inquiry.failed > 0);
        assert!(study.inquiry.edits > 0);
        assert_ne!(study.reader.policy, Brain::explorer());
        assert!(!json!(study.reader()).to_string().contains("小周"));
        let mut restored: Study = serde_json::from_value(json!(&study)).unwrap();
        restored.validate().unwrap();
        for s in [&mut study, &mut restored] {
            s.investigate(&lines, &Device::Cpu).unwrap();
        }
        assert_eq!(json!(study), json!(restored));
    }

    #[test]
    fn source_answers_are_unavailable_during_design_and_prediction() {
        let one = lessons();
        let mut two = one.clone();
        for case in &mut two {
            case.answer = case.context[0].clone();
        }
        let mut a = Study::default();
        let mut b = Study::default();
        let d = Device::Cpu;
        for seed in 0..15 {
            a.rng = seed;
            b.rng = seed;
            a.step(&one, &d).unwrap();
            b.step(&two, &d).unwrap();
            if a.turns > 0 && b.turns > 0 {
                for field in [
                    "design",
                    "context",
                    "changed_context",
                    "questions",
                    "predictions",
                ] {
                    assert_eq!(a.summary()["last"][field], b.summary()["last"][field]);
                }
            }
            a = Study::default();
            b = Study::default();
        }
    }

    #[test]
    fn bilingual_study_resumes_without_exporting_the_lesson_book() {
        let book = lessons();
        Study::check_book(&book).unwrap();
        let talks = vec![
            vec!["我喜欢绘画。".into(), "画什么？".into()],
            vec!["我喜欢读书。".into(), "最近读了什么？".into()],
        ];
        let dev = Device::Cpu;
        let mut a = Study::default();
        for _ in 0..35 {
            a.step(&book, &dev).unwrap();
        }
        let mut b: Study = serde_json::from_value(json!(&a)).unwrap();
        b.validate().unwrap();
        for x in [&mut a, &mut b] {
            for _ in 0..6 {
                x.listen(&talks, &dev).unwrap();
                x.step(&book, &dev).unwrap();
            }
        }
        assert_eq!(json!(a), json!(b));
        assert!(a.edits > 0 && a.experiments.iter().all(|&n| n > 0));
        assert!(a.memory.len() <= HISTORY && a.archive.len() <= HISTORY);
        let serialized = serde_json::to_string(a.reader()).unwrap();
        assert!(!serialized.contains("question") && !serialized.contains("context"));
        assert!(book.iter().all(|x| !serialized.contains(&x.question)));
    }

    #[test]
    fn do_not_mask_arbitrary_suffixes_of_a_shared_phrase() {
        let lines = ["循环语句包括以下几种。", "需要用到循环语句。"].map(str::to_owned);
        let doc = Passage::new(&lines).unwrap();
        let options = openings(&doc);
        assert!(!options.is_empty());
        assert!(
            options
                .iter()
                .all(|&(i, u, v)| doc.lines[i].fragment(&(u..v)) == "循环语句")
        );
    }

    #[test]
    fn questions_follow_the_users_words_and_reset_is_empty() {
        let reader = Reader::default();
        let facts = ["林歆收藏了星砂。", "孔辰收藏了蓝晶。"].map(str::to_owned);
        assert_eq!(
            reader
                .question(&facts, Some("孔辰收藏了什么？"))
                .unwrap()
                .as_deref(),
            Some("林歆收藏了什么？")
        );
        assert!(
            reader
                .question(&facts, None)
                .unwrap()
                .unwrap()
                .contains('□')
        );
        assert!(reader.question(&[], None).unwrap().is_none());
        assert!(
            reader
                .answer(&[], "孔辰收藏了什么？", &Device::Cpu)
                .unwrap()
                .is_none()
        );
        let book = vec![vec![
            "我打算养一只小狗。".into(),
            "附近有适合遛小狗的地方吗？".into(),
        ]];
        assert!(
            reader
                .chat(&[], "晓秋带了一只竹笛。", &book, &Device::Cpu)
                .unwrap()
                .is_none()
        );
    }
}
