//! 对话材料是按时间顺序排列的短记录。只在相似度投影之后做双向对齐，
//! 将新输入和前文中的连续片段映射到应答上。没有意图表和句法分支。
use super::{
    Brain, Encoder, Structure,
    dialogue::phones::{Span, Word, read, sound},
    plastic::Row,
};
use nncoss_nn::task::Output;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Context {
    heard: Vec<String>,
    lessons: Vec<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    chat: String,
    #[serde(default)]
    context: Context,
    #[serde(default)]
    brain: Brain,
    #[serde(default)]
    adapt: bool,
    evolve: Option<Structure>,
}

fn valid(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 1024 && !s.chars().any(char::is_control)
}

struct Text {
    raw: String,
    words: Vec<Word>,
    ranges: Vec<(usize, usize)>,
}
impl Text {
    fn new(s: &str) -> Result<Self, String> {
        if !valid(s) {
            return Err("需要 1..1024 字节的单行文字".into());
        }
        let raw = s.replace('’', "'");
        let words = read(&raw);
        if words.is_empty() || words.len() > 160 {
            return Err("每段需要 1..160 个字或词".into());
        }
        let mut end = 0;
        let mut ranges = vec![];
        for word in &words {
            let start = end + raw[end..].find(&word.raw).ok_or("无法对齐文字")?;
            end = start + word.raw.len();
            ranges.push((start, end));
        }
        Ok(Self { raw, words, ranges })
    }
    fn slice(&self, start: usize, end: usize) -> &str {
        &self.raw[self.ranges[start].0..self.ranges[end - 1].1]
    }
}

struct Memory {
    past: Vec<Text>,
    cue: Text,
    next: Text,
}
impl Memory {
    fn new(lines: &[String]) -> Result<Self, String> {
        if !(2..=5).contains(&lines.len()) {
            return Err("每段经历需要 2..5 行".into());
        }
        let mut turns = lines
            .iter()
            .map(|l| Text::new(l))
            .collect::<Result<Vec<_>, _>>()?;
        let next = turns.pop().unwrap();
        let cue = turns.pop().unwrap();
        Ok(Self {
            past: turns,
            cue,
            next,
        })
    }
}

fn ratio(n: usize, d: usize) -> i16 {
    (64 * n / d.max(1)) as i16
}

// 多重集交集，避免重复同一音节虚增分数。
fn overlap<T: Ord>(mut a: Vec<T>, mut b: Vec<T>) -> i16 {
    let len = a.len() + b.len();
    a.sort_unstable();
    b.sort_unstable();
    let mut n = 0;
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
                n += 1;
            }
        }
    }
    ratio(n, len)
}

fn phones(a: &[Word]) -> Vec<&str> {
    a.iter().map(|x| x.phone.as_str()).collect()
}
fn pairs(a: &[Word]) -> Vec<(&str, &str)> {
    a.windows(2)
        .map(|w| (w[0].phone.as_str(), w[1].phone.as_str()))
        .collect()
}
fn forms(a: &[Word]) -> Vec<String> {
    a.iter().map(|w| w.raw.to_ascii_lowercase()).collect()
}

pub(crate) fn features(a: &[Word], b: &[Word]) -> Row {
    let (p, q) = (phones(a), phones(b));
    let (x, y) = (forms(a), forms(b));
    let same = if p == q { 32 } else { 0 };
    let exact = if x == y { 32 } else { 0 };
    let mut longest = 0;
    let mut runs = vec![0; b.len() + 1];
    for word in &p {
        for j in (0..q.len()).rev() {
            runs[j + 1] = if *word == q[j] { runs[j] + 1 } else { 0 };
            longest = longest.max(runs[j + 1]);
        }
    }
    [
        overlap(p, q),
        overlap(pairs(a), pairs(b)),
        overlap(x, y),
        0,
        ratio(longest, a.len() + b.len()),
        0,
        same,
        exact,
    ]
}

fn recency(distance: usize) -> i16 {
    (32 / (distance + 1)) as i16
}

fn context_match(a: &[Word], b: &[Word]) -> i16 {
    let f = features(a, b);
    (f[0] + f[1] + f[2]) / 3
}

// 倒序选择互不重叠的前文，允许中间插入无关轮次。
fn align<'a>(
    m: &'a Memory,
    history: &'a [Text],
    row: &mut Row,
) -> Option<Vec<(&'a Text, &'a Text)>> {
    let mut links = vec![];
    let mut end = history.len();
    for past in m.past.iter().rev() {
        let (index, score) = history[..end]
            .iter()
            .enumerate()
            .map(|(i, t)| (i, context_match(&past.words, &t.words)))
            .max_by_key(|&(_, s)| s)?;
        if score < 8 {
            return None;
        }
        if links.is_empty() {
            row[5] = recency(history.len() - 1 - index);
        }
        row[3] += score;
        links.push((past, &history[index]));
        end = index;
    }
    if !links.is_empty() {
        row[3] /= links.len() as i16;
    }
    Some(links)
}

// 最长公共子序列的相邻锚点确定变动片段。只搬运在应答中也有字形证据的片段。
fn differences<'a>(a: &'a Text, b: &'a Text, edits: &mut Vec<(&'a [Word], &'a str)>) {
    let (n, m) = (a.words.len(), b.words.len());
    let equal = |i: usize, j: usize| a.words[i].raw.eq_ignore_ascii_case(&b.words[j].raw);
    let mut table = vec![vec![0u16; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            table[i][j] = if equal(i, j) {
                1 + table[i + 1][j + 1]
            } else {
                table[i + 1][j].max(table[i][j + 1])
            };
        }
    }
    let (mut i, mut j, mut x, mut y) = (0, 0, 0, 0);
    loop {
        if i == n || j == m {
            i = n;
            j = m;
        }
        if i == n || equal(i, j) {
            // 一字的汉语差异常是虚词或量词。缺少连续字形时保留原短语。
            let single_han = i - x == 1 && Span(&a.words[x..i]).chinese();
            if x < i
                && y < j
                && i - x < n
                && j - y < m
                && (!single_han || table[0][0] as usize + 1 == n)
            {
                edits.push((&a.words[x..i], b.slice(y, j)));
            }
            if i == n {
                break;
            }
            i += 1;
            j += 1;
            x = i;
            y = j;
        } else if table[i + 1][j] >= table[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
}

fn project(next: &Text, links: &[(&Text, &Text)], book: &[Memory]) -> Option<String> {
    let mut edits = vec![];
    for &(a, b) in links {
        differences(a, b, &mut edits);
    }
    edits.sort_by_key(|(old, _)| std::cmp::Reverse(old.len()));
    let mut out = String::new();
    let (mut i, mut end) = (0, 0);
    while i < next.words.len() {
        if let Some((old, new)) = edits.iter().find(|(old, _)| {
            i + old.len() <= next.words.len()
                && old
                    .iter()
                    .zip(&next.words[i..])
                    .all(|(a, b)| a.raw == b.raw)
        }) {
            out.push_str(&next.raw[end..next.ranges[i].0]);
            out.push_str(new);
            i += old.len();
            end = next.ranges[i - 1].1;
        } else {
            i += 1;
        }
    }
    out.push_str(&next.raw[end..]);
    // 对话中某一处两个以上连续字词来自旧情境，却在本轮及前文都没有
    // 对应项时，宁可弃答也不沿用旧专名。比较投影后的原形，避免同音串名。
    for &(old, new) in links {
        for w in old.words.iter().skip(1) {
            if w.raw.len() > 1
                && w.raw.starts_with(|c: char| c.is_ascii_uppercase())
                && out
                    .split(|c: char| !c.is_alphanumeric())
                    .any(|s| s == w.raw)
                && !new.words.iter().any(|v| v.raw == w.raw)
            {
                return None;
            }
        }
        for pair in old.words.windows(2) {
            let same = |w: &[Word]| w[0].raw == pair[0].raw && w[1].raw == pair[1].raw;
            if !next.words.windows(2).any(same) || new.words.windows(2).any(same) {
                continue;
            }
            let fragment = Span(pair).text();
            if out.contains(&fragment)
                && !links.iter().any(|(_, v)| v.raw.contains(&fragment))
                && !pair.iter().any(|w| {
                    book.iter()
                        .filter(|m| m.cue.raw.contains(&w.raw))
                        .take(5)
                        .count()
                        == 5
                })
            {
                return None;
            }
        }
    }
    Some(out)
}

#[derive(Serialize)]
struct Choice {
    text: String,
    row: Row,
    source: usize,
    score: i32,
}

fn choices(
    device: &nncoss_nn::Device,
    brain: &Brain,
    book: &[Memory],
    history: &[Text],
    query: &Text,
) -> Result<Vec<Choice>, String> {
    let mut matches = vec![];
    let mut rows = vec![];
    for (source, m) in book.iter().enumerate() {
        let mut row = features(&m.cue.words, &query.words);
        // 仅有零星同音、没有相邻音节支持时不输出。
        if row[6] == 0 && (row[0] < 10 || row[1] < 4) {
            continue;
        }
        if let Some(mut links) = align(m, history, &mut row) {
            links.insert(0, (&m.cue, query));
            rows.push(row);
            matches.push((source, links));
        }
    }
    let scores = brain.run(device, &rows)?;
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse((scores[i] as i32, matches[i].0)));
    let mut options: Vec<Choice> = vec![];
    for i in order {
        let (source, links) = &matches[i];
        let Some(text) = project(&book[*source].next, links, book) else {
            continue;
        };
        if valid(&text) && !options.iter().any(|v| v.text == text) {
            options.push(Choice {
                text,
                row: rows[i],
                source: *source,
                score: scores[i] as i32,
            });
            if options.len() == 5 {
                break;
            }
        }
    }
    Ok(options)
}

// 遮去经历的第一个音，再与另一条经历比较。只用已有材料核验，
// 不将自身生成的回复当作正确答案。由调用者单独提供的偏好优先。
fn replay(brain: &mut Brain, book: &[Memory], offset: usize) {
    for i in 0..book.len().min(8) {
        if i > 0 && !brain.needs_replay() {
            break;
        }
        let index = (i + offset) % book.len();
        let original = &book[index].cue.words;
        if original.len() < 3 {
            continue;
        }
        let probe = &original[1..];
        let mut yes = features(probe, original);
        if let Some(context) = book[index].past.last() {
            let past = &context.words;
            let kept = past.len() - past.len() / 3;
            let partial = context_match(past, &past[..kept]);
            // 只有同一段经历的应答重复了某一侧独有的片段，才提供先后次序证据。
            // 单独两段对话里的不同说法不构成纠正，面向第一种说法的追问也合法。
            if let [first, last] = book[index].past.as_slice()
                && features(&first.words, &last.words)[1] > 0
            {
                let echoes = |x: &Text, y: &Text| {
                    x.words.windows(2).any(|w| {
                        let phrase = Span(w).text();
                        book[index].next.raw.contains(&phrase) && !y.raw.contains(&phrase)
                    })
                };
                let mut recent = features(original, original);
                recent[3] = partial;
                recent[5] = recency(0);
                let mut previous = recent;
                previous[3] = 32;
                previous[5] = recency(1);
                match (echoes(first, last), echoes(last, first)) {
                    (false, true) => brain.observe(recent, previous),
                    (true, false) => brain.observe(previous, recent),
                    _ => {}
                }
            }
            yes[3] = partial;
            yes[5] = recency(0);
            let mut unrelated = yes;
            unrelated[3] = 0;
            unrelated[5] = 0;
            brain.observe(yes, unrelated);
        }
        let other = book
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != index)
            .map(|(_, m)| features(probe, &m.cue.words))
            .filter(|r| r[6] == 0 && r[0] > 0 && *r != yes)
            .max_by_key(|r| r[0] + r[1]);
        if let Some(no) = other {
            brain.observe(yes, no);
        }
    }
}

pub(super) fn run(model: &Encoder, req: &Value, input: &[u8]) -> Result<Output, String> {
    let Request {
        chat,
        mut context,
        mut brain,
        adapt,
        evolve,
    } = serde_json::from_value(req.clone()).map_err(|e| e.to_string())?;
    if let Some(s) = evolve {
        s.validate()?;
    }
    brain.validate()?;
    if !valid(&chat)
        || context.heard.len() > 16
        || context.lessons.len() > 32
        || input.len() > 512 * 1024
    {
        return Err("消息、会话或外部材料超限".into());
    }
    let mut records: Vec<Vec<String>> = if input.is_empty() {
        vec![]
    } else {
        serde_json::from_slice(input).map_err(|e| format!("对话材料无效：{e}"))?
    };
    if records.len() > 512 {
        return Err("每册最多 512 段经历".into());
    }
    records.extend(context.lessons.iter().cloned());
    let book = records
        .iter()
        .map(|r| Memory::new(r))
        .collect::<Result<Vec<_>, _>>()?;
    let mut history = context
        .heard
        .iter()
        .map(|t| Text::new(t))
        .collect::<Result<Vec<_>, _>>()?;
    let mut parts = vec![];
    let mut alternatives = vec![];
    let mut numbered = false;
    let mut sources = vec![];
    let mut offset = 0;
    for (i, part) in chat
        .split_inclusive(['。', '！', '？', '!', '?', '.', ';', '；'])
        .filter(|s| !s.trim().is_empty())
        .enumerate()
    {
        if i >= 8 {
            return Err("每次最多 8 个分句".into());
        }
        if !part.chars().any(char::is_alphanumeric) {
            continue;
        }
        let query = Text::new(part.trim())?;
        numbered |= Span(&query.words).numbered();
        let options = choices(model.device(), &brain, &book, &history, &query)?;
        if let Some(best) = options.first() {
            offset = best.source;
            sources.push(best.source);
            if !parts.contains(&best.text) {
                parts.push(best.text.clone());
            }
        }
        alternatives = options;
        context.heard.push(query.raw.clone());
        history.push(query);
        if context.heard.len() > 16 {
            context.heard.remove(0);
            history.remove(0);
        }
    }
    let change = if adapt {
        replay(&mut brain, &book, offset);
        brain.reflect()?
    } else {
        None
    };
    let reply = parts.join(" ");
    let output = sound(&reply);
    Ok(Output::json(json!({
        "status":if reply.is_empty() {"abstain"}else{"chat"},
        "reply":if numbered {&output}else{&reply},
        "pronunciation":{"input":sound(&chat),"output":output},
        "context":context,"brain":brain,"change":change,"sources":sources,"choices":alternatives,
    })))
}

// 取不同经历中读音相同的一段作为交叉点，交换两侧语境。
// 只把没有出现过的组合当作探问，不把合成的句子写回经验库。
pub fn explorations(records: &[Vec<String>]) -> Result<Vec<String>, String> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut known = BTreeSet::new();
    let mut cues = vec![];
    for record in records {
        let m = Memory::new(record)?;
        for t in m.past.into_iter().chain([m.cue]) {
            if known.insert(t.raw.clone()) {
                cues.push(t);
            }
        }
    }
    let mut anchors = BTreeMap::new();
    let mut out = vec![];
    let mut bytes = 0;
    for (i, q) in cues.iter().enumerate() {
        for (j, w) in q.words.windows(2).enumerate() {
            if let Some(&(a, b)) = anchors.get(&(w[0].phone.as_str(), w[1].phone.as_str())) {
                let old: &Text = &cues[a];
                for (x, u, y, v) in [(old, b, q, j), (q, j, old, b)] {
                    if x.raw == y.raw || u + 2 >= x.words.len() || v + 2 >= y.words.len() {
                        continue;
                    }
                    let candidate = format!(
                        "{}{}",
                        &x.raw[..x.ranges[u + 1].1],
                        &y.raw[y.ranges[v + 1].1..]
                    );
                    if valid(&candidate)
                        && u + y.words.len() - v <= 160
                        && known.insert(candidate.clone())
                    {
                        bytes += candidate.len();
                        if bytes > 512 * 1024 {
                            return Ok(out);
                        }
                        out.push(candidate);
                    }
                }
            } else {
                anchors.insert((w[0].phone.as_str(), w[1].phone.as_str()), (i, j));
            }
        }
    }
    Ok(out)
}

pub fn validate_turn(text: &str) -> Result<(), String> {
    Text::new(text).map(|_| ())
}

pub(crate) fn respond(
    brain: &Brain,
    context: &[String],
    query: &str,
    records: &[Vec<String>],
    device: &nncoss_nn::Device,
) -> Result<Option<String>, String> {
    if records.len() > 512 || context.len() > 16 {
        return Err("对话材料或上下文超限".into());
    }
    let book = records
        .iter()
        .map(|r| Memory::new(r))
        .collect::<Result<Vec<_>, _>>()?;
    let history = context
        .iter()
        .map(|line| Text::new(line))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(choices(device, brain, &book, &history, &Text::new(query)?)?
        .into_iter()
        // 当作阅读器的后备时，孤立的相似音节不足以把一段旧经历套在新物品上。
        .find(|c| c.row[6] == 32 || (c.row[0] >= 16 && c.row[4] >= 12))
        .map(|c| c.text))
}

// 只对已有对话示范做缺词复认，绝不把自己的回答追加到示范里。
pub(crate) fn rehearse(
    brain: &mut Brain,
    records: &[Vec<String>],
    device: &nncoss_nn::Device,
    index: usize,
) -> Result<Value, String> {
    let book = records
        .iter()
        .map(|s| Memory::new(s))
        .collect::<Result<Vec<_>, _>>()?;
    let m = &book[index];
    let mut probe = None;
    // 让当前网络选择删去哪个片段最容易与别的发言混淆。
    let mut margin = i64::MAX;
    let n = m.cue.words.len();
    for i in 0..n.min(8) {
        if n < 2 {
            break;
        }
        let mut raw = m.cue.raw.clone();
        let (a, b) = m.cue.ranges[i * n / n.min(8)];
        raw.replace_range(a..b, " ");
        let Ok(t) = Text::new(raw.trim()) else {
            continue;
        };
        let own = brain.score(&features(&m.cue.words, &t.words));
        let rival = book
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != index)
            .map(|(_, r)| brain.score(&features(&r.cue.words, &t.words)))
            .max()
            .unwrap_or_default();
        let gap = i64::from(own) - i64::from(rival);
        if gap < margin {
            margin = gap;
            probe = Some(t);
        }
    }
    let Some(query) = probe else {
        return Ok(Value::Null);
    };
    let options = choices(device, brain, &book, &m.past, &query)?;
    let chosen = options.first().map(|c| c.source);
    // 只在来源可区分时以原经历为依据。两句相同但原上下文不同，不能仅凭删词决定优劣。
    if let Some(best) = options.first()
        && best.source != index
        && let Some(actual) = options.iter().find(|c| c.source == index)
        && best.row != actual.row
        && best.text != actual.text
    {
        brain.observe(actual.row, best.row);
    }
    replay(brain, &book, index);
    let edit = brain.reflect()?;
    brain.clear_probes();
    Ok(
        json!({"probe":query.raw,"source":index,"selected":chosen,"edit":edit,
        "recalled":chosen==Some(index)}),
    )
}
