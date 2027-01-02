//! Extractive alternatives in source order. No connective, attribution or
//! interpretation is supplied by the draft generator.

const LIMIT: usize = 140;
const MAX_DRAFTS: usize = 24;

// Check entire spans: a quotation interrupted by the host's sentence splitter
// may be usable together even though neither half is an independent statement.
fn complete(text: &str) -> bool {
    if text.is_empty()
        || text.starts_with(['，', ',', '。', '；', ';', '：', ':', '、'])
        || text.ends_with(['，', ',', '；', ';', '：', ':', '、', '—', '…'])
        || text.ends_with("...")
    {
        return false;
    }
    let mut closers = Vec::new();
    track(text, &mut closers)
        && closers.is_empty()
        && text.chars().any(char::is_alphanumeric)
        && text.chars().count() <= LIMIT
}

fn track(text: &str, closers: &mut Vec<char>) -> bool {
    for c in text.chars() {
        match c {
            '“' => closers.push('”'),
            '‘' => closers.push('’'),
            '「' => closers.push('」'),
            '『' => closers.push('』'),
            '《' => closers.push('》'),
            '（' => closers.push('）'),
            '(' => closers.push(')'),
            '【' => closers.push('】'),
            '[' => closers.push(']'),
            '"' if closers.last() != Some(&'"') => closers.push('"'),
            '”' | '’' | '」' | '』' | '》' | '）' | ')' | '】' | ']' | '"' => {
                if closers.pop() != Some(c) {
                    return false;
                }
            }
            _ if c.is_control() => return false,
            _ => {}
        }
    }
    true
}

fn add(out: &mut Vec<String>, text: String) {
    if out.len() < MAX_DRAFTS && !out.contains(&text) && complete(&text) {
        out.push(text);
    }
}

// Delete only an adjacent, identical complete clause. Keep the delimiter
// of the last copy. Nothing here can skip an intervening event, collapse a
// shared prefix, or paraphrase quoted speech.
fn collapse(span: &[&str]) -> Option<String> {
    let mut text = String::new();
    let mut last = None;
    let mut separator = None;
    let mut changed = false;
    for &line in span {
        if !line.ends_with('。') {
            return None;
        }
        for part in line.split_inclusive(['，', '。']) {
            let mark = part.chars().next_back()?;
            let clause = part.strip_suffix(mark)?;
            if clause.is_empty() || !clause.chars().all(char::is_alphanumeric) {
                return None;
            }
            if last == Some(clause) && clause.chars().nth(1).is_some() {
                changed = true;
            } else {
                if let Some(mark) = separator {
                    text.push(mark);
                }
                text.push_str(clause);
                last = Some(clause);
            }
            separator = Some(mark);
        }
    }
    text.push(separator?);
    changed.then_some(text)
}

/// Keep verbatim baselines first. A rejected line blocks the span rather than
/// silently connecting two observations separated by missing information.
pub(super) fn variants(lines: &[&str]) -> Vec<String> {
    // A complete-looking middle line inside a quotation is still reported
    // speech. Reassemble it before considering any single-line baseline.
    let mut units = vec![];
    let mut pending = String::new();
    let mut closers = vec![];
    for &line in lines.iter().take(4) {
        if line.len() > LIMIT * 4 || line.trim().is_empty() || !track(line, &mut closers) {
            units.push(String::new());
            pending.clear();
            closers.clear();
            continue;
        }
        pending.push_str(line.trim());
        if closers.is_empty() {
            let unit = std::mem::take(&mut pending);
            units.push(if complete(&unit) { unit } else { String::new() });
        }
    }
    let lines: Vec<_> = units.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    for &s in &lines {
        add(&mut out, s.to_owned());
    }
    for n in (1..=lines.len()).rev() {
        for span in lines.windows(n) {
            if span.contains(&"") {
                continue;
            }
            if n > 1
                && span[..n - 1]
                    .iter()
                    .all(|s| !s.ends_with(char::is_alphanumeric))
            {
                add(&mut out, span.concat());
            }
            if let Some(text) = collapse(span) {
                add(&mut out, text);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_clauses_only_yield_contiguous_originals() {
        let lines = [
            "叶舟回到渡口。",
            "岸边的芦苇随风摇动。",
            "妹妹还没有下船。",
            "叶舟只好等在原地。",
        ];
        let v = variants(&lines);
        assert_eq!(v[..4], lines);
        assert_eq!(v.len(), 10);
        for n in 1..=4 {
            for span in lines.windows(n) {
                assert!(v.contains(&span.concat()));
            }
        }
    }

    #[test]
    fn only_identical_adjacent_clauses_collapse() {
        assert_eq!(
            variants(&["屋檐下，屋檐下，有只燕子。"]),
            ["屋檐下，屋檐下，有只燕子。", "屋檐下，有只燕子。"]
        );
        let lines = ["风停了，水面平静下来。", "水面平静下来，远山又清晰了。"];
        assert_eq!(
            variants(&lines),
            [
                lines[0].to_owned(),
                lines[1].to_owned(),
                lines.concat(),
                "风停了，水面平静下来，远山又清晰了。".into()
            ]
        );
        let lines = ["清晨，灯熄了。", "清晨，雨停了。"];
        assert_eq!(
            variants(&lines),
            [lines[0].to_owned(), lines[1].to_owned(), lines.concat()]
        );
        let lines = ["小林回家了。", "小林没有回家。", "小林回家了。"];
        assert_eq!(collapse(&lines), None);
        let lines = ["小林回家了，小林回家了。", "小林没有回家。", "小李回家了。"];
        assert_eq!(
            collapse(&lines).as_deref(),
            Some("小林回家了。小林没有回家。小李回家了。")
        );
    }

    #[test]
    fn quoted_repetition_and_partial_matches_are_untouched() {
        for line in [
            "小林说：“雨停了，雨停了。”",
            "她来过，她没有来过。",
            "小林回家了，小李回家了。",
            "只有一辆车，只有一辆车还亮着灯。",
        ] {
            assert_eq!(variants(&[line]), [line]);
        }
        let lines = ["小林说：“风停了。", "风停了。", "风停了。”"];
        assert_eq!(variants(&lines), [lines.concat()]);
    }

    #[test]
    fn leaves_qualifications_and_speakers_intact() {
        for lines in [
            ["他没有打开窗。", "他拉上了窗帘。"],
            ["如果明天放晴。", "我们就出发。"],
            ["因为天色已晚。", "所以大家都回去了。"],
            ["“她来过吗？”", "对方摇了摇头。"],
        ] {
            let v = variants(&lines);
            assert_eq!(v[..2], lines);
            assert!(
                v.iter()
                    .skip(2)
                    .all(|x| lines.iter().all(|l| x.contains(l.trim_end_matches('。'))))
            );
        }
        for s in [
            "他递来了信。",
            "她的姐姐也赶到了。",
            "她们都来了。",
            "她和小陈到了。",
        ] {
            let v = variants(&["她站在门口。", s]);
            assert!(v.iter().skip(1).all(|x| x.contains(s)));
        }
        assert_eq!(
            variants(&["“听见了吗？", "雨停了。”"]),
            ["“听见了吗？雨停了。”"]
        );
        let quoted = ["小丁说：“下雨了。", "他们还在等。", "我送伞去。”"];
        assert_eq!(variants(&quoted), [quoted.concat()]);
    }

    #[test]
    fn limits_are_unicode_safe_and_never_bridge_a_gap() {
        let long = "风".repeat(141);
        for bad in ["", "……", "喊道：", "天色渐暗，", "“断了", &long] {
            assert!(variants(&[bad]).is_empty());
        }
        assert_eq!(
            variants(&["水涨了。", &long, "雨停了。"]),
            ["水涨了。", "雨停了。"]
        );
        let v = variants(&["她关上门。", "她走下楼。", "她打开伞。", "她跨过水洼。"]);
        assert!(v.len() <= 24);
        assert!(v.iter().all(|s| s.chars().count() <= LIMIT));
        assert!(v.iter().enumerate().all(|(i, s)| !v[..i].contains(s)));
    }
}
