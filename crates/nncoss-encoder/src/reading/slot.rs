//! 只用问题与陈述的字词对齐提出候选。保留原文的边界、次序和来源。
use super::{Line, Passage, contrasts, strength};
use std::ops::Range;

fn clauses(line: &Line) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    (1..=line.words.len()).filter_map(move |i| {
        if i == line.words.len()
            || line.raw[line.offsets[i - 1].end..line.offsets[i].start]
                .contains(['，', ',', '；', ';', '。', '.', '！', '!', '？', '?'])
        {
            Some(std::mem::replace(&mut start, i)..i)
        } else {
            None
        }
    })
}

// 对照问题中缺失的连续字词。两侧已有的内容必须原样、连续地出现，
// 因此即使原文中的答案与已知部分重字，也不会被按词表差集删掉。
fn align(words: &[String], query: &[String]) -> Option<Range<usize>> {
    let start = query.iter().position(|w| !words.contains(w))?;
    let end = query.iter().rposition(|w| !words.contains(w))? + 1;
    let (left, right) = (&query[..start], &query[end..]);
    if end - start > 2
        || query[start..end].iter().any(|w| words.contains(w))
        || left.len() + right.len() < 2
        || strength(left) + strength(right) < 3
    {
        return None;
    }
    // 单侧对齐允许陈述在另一端带额外上下文。若问题中间缺一段，
    // 则前后两端都要对齐，避免同时猜测多个边界。
    let mut from = left.len();
    let mut to = words.len().checked_sub(right.len())?;
    if left.is_empty() {
        to = unique_start(words, right)?;
    } else if right.is_empty() {
        from += unique_start(words, left)?;
    } else if !words.starts_with(left) || !words.ends_with(right) {
        return None;
    }
    (from < to).then_some(from..to)
}

fn unique_start(words: &[String], anchor: &[String]) -> Option<usize> {
    let mut indices = words
        .windows(anchor.len())
        .enumerate()
        .filter_map(|(i, w)| (w == anchor).then_some(i));
    let at = indices.next()?;
    indices.next().is_none().then_some(at)
}

// 句首缺口有时连着另一段变化的上下文。用同一陈述内平行的分句
// 确认边界：共同的右侧片段前有两处独立变化时，保留第二处变化
// 连同它的共同前缀。对照给出的边界不一致就放弃。
fn initial_boundary(line: &Line, words: &[String], end: usize) -> Option<usize> {
    let mut boundary = None;
    let anchor = words.get(end..end + 2)?;
    for part in clauses(line) {
        let other = &line.words[part];
        let Some(at) = unique_start(other, anchor) else {
            continue;
        };
        let changes = contrasts(&words[..end], &other[..at]);
        if let [a, b] = changes.as_slice()
            && a.left.start == 0
            && a.right.start == 0
            && a.left.len() >= 2
            && a.right.len() >= 2
            && b.left.end == end
            && b.right.end == at
            && words[a.left.end..b.left.start] == other[a.right.end..b.right.start]
        {
            if boundary.is_some_and(|prev| prev != a.left.end) {
                return None;
            }
            boundary = Some(a.left.end);
        }
    }
    Some(boundary.unwrap_or(0))
}

pub(super) fn locate(doc: &Passage, q: &Line) -> Option<(String, usize)> {
    if clauses(q).count() != 1 {
        return None;
    }
    let mut selected = None;
    for (index, line) in doc.lines.iter().enumerate() {
        if line.raw.contains(['“', '”', '「', '」', '"', '?', '？']) {
            continue;
        }
        for clause in clauses(line) {
            let words = &line.words[clause.clone()];
            let Some(mut gap) = align(words, &q.words) else {
                continue;
            };
            if gap.len() > 10 {
                return None;
            }
            if gap.start == 0 && gap.len() >= 4 {
                gap.start = initial_boundary(line, words, gap.end)?;
            }
            let answer = line.fragment(&(clause.start + gap.start..clause.start + gap.end));
            match &selected {
                Some((text, _)) if text != answer => return None,
                Some(_) => (),
                None => selected = Some((answer.to_owned(), index)),
            }
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(lines: &[&str], q: &str) -> Option<(String, usize)> {
        let doc = Passage::new(&lines.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        locate(&doc, &Line::new(q).unwrap())
    }

    #[test]
    fn recovers_whole_values_from_the_selected_clause() {
        for value in ["一捆毛线", "一盒水彩笔", "阿宁"] {
            let line = format!("早上阿槐买了一盒蜡笔，下午阿宁买了{value}。");
            assert_eq!(
                ask(&["小林也出门了。", &line], "阿宁买了什么？"),
                Some((value.into(), 1))
            );
            assert_eq!(
                ask(&[&line], "阿槐买了什么？"),
                Some(("一盒蜡笔".into(), 0))
            );
        }
    }

    #[test]
    fn finds_initial_internal_and_final_slots() {
        let lines = ["阿榆收好了信封。", "阿雯寄出了信封。"];
        assert_eq!(ask(&lines, "谁寄出了信封？"), Some(("阿雯".into(), 1)));
        assert_eq!(ask(&lines, "阿榆收好了啥？"), Some(("信封".into(), 0)));
        let lines = ["早上阿槐捡到蓝伞；下午阿宁捡到红伞。"];
        assert_eq!(ask(&lines, "下午谁捡到红伞？"), Some(("阿宁".into(), 0)));
        assert_eq!(ask(&lines, "谁捡到红伞？"), Some(("阿宁".into(), 0)));
        assert_eq!(ask(&lines, "谁捡到蓝伞？"), Some(("阿槐".into(), 0)));
        assert_eq!(ask(&lines, "阿宁捡到什么？"), Some(("红伞".into(), 0)));
    }

    #[test]
    fn abstains_on_conflicts_reversals_and_unmatched_questions() {
        let lines = ["小竹送给小陶一把伞。"];
        for q in [
            "小陶送给小竹什么？",
            "小竹为什么送给小陶一把伞？",
            "小竹心情怎么样？",
            "小竹送给小陶一把伞吗？",
        ] {
            assert_eq!(ask(&lines, q), None, "{q}");
        }
        assert_eq!(ask(&["小竹拿了书，小竹拿了信。"], "小竹拿了什么？"), None);
        assert_eq!(
            ask(&["小竹拿了书。", "小竹拿了信。"], "小竹拿了什么？"),
            None
        );
        assert_eq!(ask(&["“小竹拿了书。”"], "小竹拿了什么？"), None);
    }
}
