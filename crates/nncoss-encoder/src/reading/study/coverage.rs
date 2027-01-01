//! 旁路诊断。按无标注实验的每一次真实预测计数，含进入选择及审计池之前的观察。
//! 只持久化累计数量。对照不改变读者、抽题、随机数、修订时机或任何样本池。
use super::{Brain, CANDIDATES, Line, Options, Row, contains, reflection::winner, strength};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Coverage {
    predictions: u64,
    correct: u64,
    over_budget: u64,
    missing: Missing,
    ranking: Ranking,
    paired: Paired,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Missing {
    total: u64,
    empty: u64,
    case_or_spacing: u64,
    in_longer_span: u64,
    other: u64,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Ranking {
    total: u64,
    identical_features: u64,
    tied_score: u64,
    lower_score: u64,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Paired {
    pairs: u64,
    expanded: u64,
    added: u64,
    original: Counts,
    extended: Counts,
    gains: u64,
    losses: u64,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Counts {
    covered: u64,
    correct: u64,
    both_correct: u64,
}

fn same_words(a: &str, b: &str) -> bool {
    let mut words = b.split_whitespace();
    a.split_whitespace()
        .all(|v| words.next().is_some_and(|w| w.eq_ignore_ascii_case(v)))
        && words.next().is_none()
}

impl Coverage {
    // 固定按实验序号抽取约 1/16，避开与每八轮一次的复核同周期。
    pub(super) fn sample(&self) -> bool {
        (self.predictions / 2).wrapping_mul(0x9e3779b97f4a7c15) >> 60 == 0
    }

    fn classify(
        &mut self,
        test: &Options,
        answer: Option<&str>,
        expected: &str,
        brain: &Brain,
    ) -> bool {
        self.predictions += 1;
        self.over_budget += u64::from(test.rows.len() > CANDIDATES);
        if answer == Some(expected) {
            self.correct += 1;
            return true;
        }
        if !test.spans.iter().any(|s| s == expected) {
            self.missing.total += 1;
            if test.spans.is_empty() {
                self.missing.empty += 1;
            } else if test.spans.iter().any(|s| same_words(s, expected)) {
                self.missing.case_or_spacing += 1;
            } else if test.spans.iter().any(|s| s.contains(expected)) {
                // 按字面包含计，不推断英语词界或汉语分词。
                self.missing.in_longer_span += 1;
            } else {
                self.missing.other += 1;
            }
            return false;
        }
        // 同一文字可能出现多次。按实际排序的首个最高分行和全部正确行比较。
        self.ranking.total += 1;
        if let Some(i) = winner(&test.rows, brain) {
            let picked = &test.rows[i];
            let score = brain.score(picked);
            let mut tied = false;
            for (text, row) in test.spans.iter().zip(&test.rows) {
                if text == expected {
                    if row == picked {
                        self.ranking.identical_features += 1;
                        return true;
                    }
                    tied |= brain.score(row) == score;
                }
            }
            if tied {
                self.ranking.tied_score += 1;
            } else {
                self.ranking.lower_score += 1;
            }
        }
        true
    }

    pub(super) fn record(
        &mut self,
        tests: &[Options; 2],
        answers: &[Option<String>; 2],
        expected: &[String; 2],
        brain: &Brain,
        extras: Option<[Options; 2]>,
    ) {
        let mut both = [true; 2];
        for i in 0..2 {
            let (test, answer, target) = (&tests[i], answers[i].as_deref(), expected[i].as_str());
            let covered = self.classify(test, answer, target, brain);
            let Some(extra) = extras.as_ref().map(|pair| &pair[i]) else {
                continue;
            };
            let stats = &mut self.paired;
            stats.expanded += u64::from(!extra.rows.is_empty());
            stats.added += extra.rows.len() as u64;
            // 数值回放与真实设备使用同一权重。原候选完整且顺序不变，同分仍选原候选。
            let extended = winner(&extra.rows, brain)
                .filter(|&j| {
                    winner(&test.rows, brain)
                        .is_none_or(|k| brain.score(&extra.rows[j]) > brain.score(&test.rows[k]))
                })
                .map(|j| extra.spans[j].as_str())
                .or(answer);
            let ok = answer == Some(target);
            let new_ok = extended == Some(target);
            stats.original.covered += u64::from(covered);
            stats.extended.covered += u64::from(covered || extra.spans.iter().any(|s| s == target));
            stats.original.correct += u64::from(ok);
            stats.extended.correct += u64::from(new_ok);
            stats.gains += u64::from(!ok && new_ok);
            stats.losses += u64::from(ok && !new_ok);
            both[0] &= ok;
            both[1] &= new_ok;
        }
        if extras.is_some() {
            self.paired.pairs += 1;
            self.paired.original.both_correct += u64::from(both[0]);
            self.paired.extended.both_correct += u64::from(both[1]);
        }
    }
}

// 只从可见语句提出假设。考察空位两侧至多三个相邻字词，优先两端都匹配的短片段。
// 不知道留出原句、真实片段及其长度。最多补八项，原列表达到回放上限时保持原样。
pub(super) fn additions(visible: &[&Line], question: &str, original: &Options) -> Options {
    let mut out = Options {
        rows: vec![],
        spans: vec![],
    };
    let budget = CANDIDATES.saturating_sub(original.rows.len()).min(8);
    if budget == 0 {
        return out;
    }
    let Ok(q) = Line::new(question) else {
        return out;
    };
    let Some(at) = q.raw.find('□') else {
        return out;
    };
    let cut = q.offsets.partition_point(|r| r.end <= at);
    let (left, right) = q.words.split_at(cut);
    let mut shortlist = Vec::new();
    for (i, line) in visible.iter().enumerate() {
        let words = &line.words;
        for u in 0..words.len() {
            let a = left
                .iter()
                .rev()
                .zip(words[..u].iter().rev())
                .take(3)
                .take_while(|(x, y)| x == y)
                .count();
            for v in u + 1..=(u + 5).min(words.len()) {
                let b = right
                    .iter()
                    .zip(&words[v..])
                    .take(3)
                    .take_while(|(x, y)| x == y)
                    .count();
                if a + b == 0 {
                    continue;
                }
                let span = &words[u..v];
                if strength(span) < 2 || contains(&q.words, span) {
                    continue;
                }
                let text = line.fragment(&(u..v));
                if original.spans.iter().any(|s| s == text) {
                    continue;
                }
                let support = strength(&words[u - a..u]) + strength(&words[v..v + b]);
                let key = (a > 0 && b > 0, support, Reverse(v - u));
                let pos = shortlist.partition_point(|(k, _, _, _, _)| *k >= key);
                if pos >= budget {
                    continue;
                }
                if let Some(old) = shortlist.iter().position(|(_, s, ..)| *s == text) {
                    if old < pos {
                        continue;
                    }
                    shortlist.remove(old);
                }
                shortlist.insert(pos, (key, text, i, u, v));
                shortlist.truncate(budget);
            }
        }
    }
    for ((both, support, _), text, i, u, v) in shortlist {
        let words = &visible[i].words;
        let span = &words[u..v];
        let elsewhere = visible
            .iter()
            .enumerate()
            .any(|(j, s)| i != j && contains(&s.words, span));
        let novelty = 32 * span.iter().filter(|w| !q.words.contains(w)).count() / span.len();
        let edge = usize::from(u == 0) + usize::from(v == words.len());
        let compact = 32 / (1 + span.len().saturating_sub(4));
        // 没有观测到平行对比或跨句桥接，相关特征保持零。只用相邻匹配度作局部依据。
        let row: Row = [
            0,
            (support * 12).min(32),
            32 * usize::from(both),
            0,
            novelty,
            32 / (visible.len() - i),
            32 * usize::from(!elsewhere),
            (8 * edge + compact / 2).min(32),
        ]
        .map(|x| x as i16);
        out.rows.push(row);
        out.spans.push(text.to_owned());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{Device, Study};
    use super::*;
    use serde_json::json;

    fn options(rows: &[(&str, i16, i16)]) -> Options {
        Options {
            rows: rows
                .iter()
                .map(|&(_, a, b)| [a, b, 0, 0, 0, 0, 0, 0])
                .collect(),
            spans: rows.iter().map(|&(s, _, _)| s.to_owned()).collect(),
        }
    }

    #[test]
    fn coverage_categories_are_disjoint() {
        let mut d = Coverage::default();
        let brain = Brain::explorer();
        for choices in [
            options(&[]),
            options(&[("Blue   Ink", 1, 0)]),
            options(&[("blue ink bottle", 1, 0)]),
            options(&[("pen", 1, 0)]),
        ] {
            assert!(!d.classify(
                &choices,
                choices.spans.first().map(String::as_str),
                "blue ink",
                &brain
            ));
        }
        for (a, b) in [(2, 0), (2, 1), (1, 0)] {
            let choices = options(&[("笔盒", 2, 0), ("铅笔", a, b)]);
            assert!(d.classify(&choices, Some("笔盒"), "铅笔", &brain));
        }
        assert_eq!(
            json!(d.missing),
            json!({"total":4,"empty":1,"case_or_spacing":1,
            "in_longer_span":1,"other":1})
        );
        assert_eq!(
            json!(d.ranking),
            json!({"total":3,"identical_features":1,"tied_score":1,"lower_score":1})
        );
        assert_eq!(d.predictions, d.missing.total + d.ranking.total + d.correct);
    }

    #[test]
    fn additions_depend_only_on_visible_anchors_and_never_displace_originals() {
        let line = Line::new("I packed warm blue mittens yesterday.").unwrap();
        let original = options(&[("warm blue mittens", 2, 0)]);
        let extra = additions(&[&line], "I packed □ mittens?", &original);
        assert_eq!(extra.spans[0], "warm blue");
        assert!(extra.rows.len() <= 8 && !extra.spans.contains(&original.spans[0]));
        assert!(extra.rows.iter().flatten().all(|v| (0..=32).contains(v)));
        assert!(
            additions(&[&line], "She eats □ today?", &original)
                .spans
                .is_empty()
        );
        let full = options(&[("kept", 1, 0); CANDIDATES + 1]);
        assert!(
            additions(&[&line], "I packed □ mittens?", &full)
                .rows
                .is_empty()
        );
        assert_eq!(full.rows.len(), CANDIDATES + 1);
        let chinese = Line::new("柜子里藏着彩色铅笔和旧纸。").unwrap();
        assert_eq!(
            additions(&[&chinese], "藏着□和旧纸?", &original).spans[0],
            "彩色铅笔"
        );
    }

    #[test]
    fn paired_replay_counts_gains_losses_and_preserves_ties() {
        let mut d = Coverage::default();
        let tests = [options(&[("red", 1, 0)]), options(&[("green", 1, 0)])];
        let answers = [Some("red".to_owned()), Some("green".to_owned())];
        let expected = ["blue".to_owned(), "green".to_owned()];
        let extras = [options(&[("blue", 2, 0)]), options(&[("blue", 2, 0)])];
        d.record(
            &tests,
            &answers,
            &expected,
            &Brain::explorer(),
            Some(extras),
        );
        assert_eq!(
            (d.paired.original.covered, d.paired.extended.covered),
            (1, 2)
        );
        assert_eq!((d.paired.gains, d.paired.losses), (1, 1));
        let extras = [options(&[("blue", 2, 0)]), options(&[("blue", 1, 0)])];
        d.record(
            &tests,
            &answers,
            &expected,
            &Brain::explorer(),
            Some(extras),
        );
        assert_eq!(
            (
                d.paired.original.both_correct,
                d.paired.extended.both_correct
            ),
            (0, 1)
        );
        assert_eq!((d.paired.gains, d.paired.losses), (2, 1));
    }

    #[test]
    fn sampling_and_legacy_restore_leave_all_learning_state_identical() {
        let mut legacy = json!(Study::default());
        legacy.as_object_mut().unwrap().remove("coverage");
        let mut a: Study = serde_json::from_value(legacy).unwrap();
        let mut b = Study::default();
        b.coverage.predictions = 2;
        assert!(a.coverage.sample() && !b.coverage.sample());
        let lines = ["小陈养了黑猫。", "小周养了白兔。", "小周抱起白兔。"].map(str::to_owned);
        for _ in 0..32 {
            a.investigate(&lines, &Device::Cpu).unwrap();
            b.investigate(&lines, &Device::Cpu).unwrap();
        }
        assert!((1..=3).contains(&a.coverage.paired.pairs));
        assert_eq!(a.coverage.predictions, 2 * a.inquiry.experiments);
        assert_eq!(a.coverage.missing.total, a.inquiry.no_candidate);
        let state = |s: &Study| {
            let mut value = json!(s);
            value.as_object_mut().unwrap().remove("coverage");
            value
        };
        assert_eq!(state(&a), state(&b));
        let restored: Study = serde_json::from_value(json!(&a)).unwrap();
        assert_eq!(restored.summary(), a.summary());
    }
}
