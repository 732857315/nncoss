//! 只用练习材料。选实验时看不到标注；实验结束后的数值回放不保留原句。
use super::{Brain, Case, Device, Line, Options, Passage, Reader, Row, strength};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;

const HISTORY: usize = 64;
const CANDIDATES: usize = 48;

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Check {
    rows: Vec<Row>,
    correct: Vec<bool>,
}

impl Check {
    fn passes(&self, brain: &Brain) -> bool {
        let best = (0..self.rows.len())
            .max_by_key(|&i| (brain.score(&self.rows[i]), std::cmp::Reverse(i)));
        best.is_some_and(|i| self.correct[i])
    }
}

#[derive(Serialize, Deserialize)]
pub struct Study {
    reader: Reader,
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
    last: Option<Value>,
}

#[derive(Default, Serialize, Deserialize)]
struct Dialogue {
    attempts: u64,
    recalled: u64,
    edits: u64,
    last: Option<Value>,
}

impl Default for Study {
    fn default() -> Self {
        Self {
            reader: Reader::default(),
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
    !s.contains('\0') && boundary(s, x) && boundary(s, y) && exchange(&exchange(s, x, y), x, y) == s
}

fn mask(s: &str, x: &str) -> String {
    format!(
        "{}?",
        s.trim_end_matches(['。', '.', '?', '？', '!', '！'])
            .replacen(x, "□", 1)
    )
}

fn uncertain(brain: &Brain, options: &Options) -> usize {
    let mut scores = options
        .rows
        .iter()
        .map(|r| brain.score(r))
        .collect::<Vec<_>>();
    scores.sort_unstable_by(|a, b| b.cmp(a));
    if scores.len() < 2 {
        return 0;
    }
    128usize.saturating_sub((scores[0] - scores[1]) as usize)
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

    pub fn validate(&self) -> Result<(), String> {
        self.reader.validate()?;
        if self.memory.len() > HISTORY
            || self.archive.len() > HISTORY
            || self.memory.iter().chain(&self.archive).any(|c| {
                c.rows.len() != c.correct.len()
                    || c.rows.len() > CANDIDATES
                    || !c.correct.contains(&true)
                    || c.rows.iter().flatten().any(|v| !(0..=32).contains(v))
            })
        {
            return Err("无效的文字实验记录".into());
        }
        Ok(())
    }

    pub fn reader(&self) -> &Reader {
        &self.reader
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
        json!({"turns":self.turns,"dialogue":self.dialogue,"edits":self.edits,"structural":self.structural,"width":self.reader.policy.width(),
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
        let doc = Passage::new(context)?;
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
                    if first != second && first.contains('□') && second.contains('□') {
                        designs.push((
                            0,
                            [first, second],
                            context.to_vec(),
                            Change::Mask([x.to_owned(), y.to_owned()]),
                        ));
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
                    let other = context.iter().map(|s| exchange(s, x, y)).collect();
                    designs.push((
                        1,
                        [question.to_owned(), exchange(question, x, y)],
                        other,
                        Change::Exchange(x.to_owned(), y.to_owned()),
                    ));
                }
            }
        }
        if !context.iter().any(|s| s == extra) {
            let mut other = context.to_vec();
            let pos = self.draw(other.len() + 1);
            other.insert(pos, extra.to_string());
            designs.push((
                2,
                [question.to_owned(), question.to_owned()],
                other,
                Change::Distractor,
            ));
        }
        if designs.is_empty() {
            return Ok(None);
        }
        let i = self.draw(designs.len());
        let (kind, questions, other, intervention) = designs.swap_remove(i);
        let a = doc.options(&questions[0])?;
        let b = Passage::new(&other)?.options(&questions[1])?;
        let seen = self.experiments[kind];
        let priority = uncertain(&self.reader.policy, &a)
            + uncertain(&self.reader.policy, &b)
            + 150 / (seen + 1).isqrt() as usize
            + self.draw(160);
        Ok(Some(Probe {
            questions,
            context: context.to_vec(),
            other,
            source,
            intervention,
            tests: [a, b],
            priority,
        }))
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
        let predict = |t: &Options| -> Result<Option<String>, String> {
            Ok(self
                .reader
                .policy
                .choose(Some(device), &t.rows)?
                .map(|i| t.spans[i].clone()))
        };
        // 两次预测都已完成才准看练习标注。不能用自身输出构造正确答案。
        let answers = [predict(&p.tests[0])?, predict(&p.tests[1])?];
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
        let mut pass = true;
        for i in 0..2 {
            pass &= answers[i].as_ref() == Some(&expected[i]);
            let test = &p.tests[i];
            let correct: Vec<_> = test.spans.iter().map(|s| s == &expected[i]).collect();
            if !correct.contains(&true) {
                self.missing += 1;
                continue;
            }
            if test.rows.len() <= CANDIDATES && correct.contains(&false) {
                if self.memory.len() == HISTORY {
                    self.memory.pop_front();
                }
                let check = Check {
                    rows: test.rows.clone(),
                    correct,
                };
                if self.archive.len() < HISTORY && !self.archive.contains(&check) {
                    self.archive.push_back(check.clone());
                }
                self.memory.push_back(check);
            }
        }
        self.successes[kind] += u64::from(pass);
        let edit = if !pass || self.turns.is_multiple_of(8) {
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

    fn revise(&mut self) -> Result<Value, String> {
        if self.memory.is_empty() {
            return Ok(Value::Null);
        }
        let score = |brain: &Brain, checks: &VecDeque<Check>| {
            checks.iter().filter(|c| c.passes(brain)).count()
        };
        let before = score(&self.reader.policy, &self.memory);
        let old = score(&self.reader.policy, &self.archive);
        let width = self.reader.policy.width();
        let mut best = (before, std::cmp::Reverse(width));
        let mut change = None;
        let mut edits = self.reader.policy.edits()?;
        for _ in 0..edits.len().min(10) {
            let i = self.draw(edits.len());
            let edit = edits.swap_remove(i);
            let mut n = self.reader.policy.clone();
            if n.edit(edit).is_err() {
                continue;
            }
            self.evaluated += 1;
            let quality = (score(&n, &self.memory), std::cmp::Reverse(n.width()));
            if quality > best
                && score(&n, &self.archive) >= old
                && self
                    .memory
                    .iter()
                    .rev()
                    .take(2)
                    .all(|c| !c.passes(&self.reader.policy) || c.passes(&n))
            {
                best = quality;
                change = Some((edit, n));
            }
        }
        if let Some((e, next)) = change {
            self.structural += u64::from(width != next.width());
            self.reader.policy = next;
            self.edits += 1;
            return Ok(json!({"edit":e,"replay":[before,best.0]}));
        }
        Ok(Value::Null)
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
        let mut questions = vec![];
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
                    questions.push((true, exchange(q, x, y)));
                } else if parts.len() >= 2 {
                    questions.push((false, mask(&context[*a], x)));
                    questions.push((false, mask(&context[*b], y)));
                }
            }
        }
        questions.sort();
        questions.dedup();
        let mut best = None;
        for (follow_up, q) in questions.into_iter().rev().take(32) {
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
