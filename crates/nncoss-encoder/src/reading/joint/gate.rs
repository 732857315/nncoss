//! 只学习候选之间的相对次序。样本不进入门控网络的持久状态。
use crate::{Brain, Edit};
use serde_json::{Value, json};
use std::cmp::Reverse;

pub(super) type Row = [i16; 8];
type Sample = (Vec<Row>, usize);
const MAX_WIDTH: usize = 6;

pub(super) fn initial() -> Brain {
    // 接近度每相差一个 logit 约差 4 格，二值通道一次跳 32 格。
    // 首选标志不重复奖励已有高分，只让与证据前缀一致的首选略占优。
    serde_json::from_value(json!({
        "version": 1, "generation": 0, "checks": [],
        "cells": [
            {"w": [14, 3, 0, 0, 1, 1, 2, 0], "b": 0, "out": 1},
            {"w": [0, 0, 1, 0, 1, 0, 0, 0], "b": -40, "out": 1}
        ]
    }))
    .expect("固定的门控网络结构")
}

// 限制多个隐元叠加后的总影响。非负入权配合 ReLU 时，全零、全满
// 上下文给出单通道增量的两端界，二值通道最多补偿约一个 logit。
fn balanced(net: &Brain) -> bool {
    for (j, (lo, hi)) in [
        (10, 16),
        (1, 5),
        (0, 2),
        (0, 2),
        (0, 2),
        (0, 2),
        (0, 4),
        (0, 2),
    ]
    .into_iter()
    .enumerate()
    {
        for base in [0, 32] {
            let mut x = [base; 8];
            x[j] = 0;
            let mut y = x;
            y[j] = 32;
            if !(lo * 32..=hi * 32).contains(&(net.score(&y) - net.score(&x))) {
                return false;
            }
        }
    }
    true
}

#[derive(Default)]
struct Replay {
    hits: usize,
    margin: i64,
    errors: [i64; 8],
}

fn replay(net: &Brain, samples: &[Sample]) -> Replay {
    let mut result = Replay::default();
    for (rows, truth) in samples {
        let target = net.score(&rows[*truth]);
        let Some((other, Reverse(index))) = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| i != truth)
            .map(|(i, row)| (net.score(row), Reverse(i)))
            .max()
        else {
            result.hits += 1;
            continue;
        };
        // 与 Brain::choose 的同分顺序一致。只从失误中提取改权方向。
        if target > other || (target == other && *truth < index) {
            result.hits += 1;
        } else {
            for (j, delta) in result.errors.iter_mut().enumerate() {
                *delta += i64::from(rows[*truth][j] - rows[index][j]);
            }
        }
        result.margin += i64::from((target - other).clamp(-128, 32));
    }
    result
}

pub(super) fn revise(
    start: &Brain,
    practice: &[Sample],
    validation: &[Sample],
) -> Result<(Brain, Value), String> {
    start.validate()?;
    if start.width() > MAX_WIDTH || !balanced(start) {
        return Err("联合门控网络超出宽度或通道影响范围".into());
    }
    if practice.is_empty()
        || validation.is_empty()
        || practice.iter().chain(validation).any(|(rows, i)| {
            *i >= rows.len() || rows.iter().flatten().any(|v| !(0..=32).contains(v))
        })
    {
        return Err("联合门控需要非空练习集和验证集，候选索引和特征须有效".into());
    }
    let mut net = start.clone();
    let mut train = replay(&net, practice);
    let before = train.hits;
    let mut edits = Vec::new();
    for _ in 0..8 {
        let mut best = (train.hits, Reverse(net.width()), train.margin);
        let mut chosen = None;
        // Brain::edits 给出各权重加减一后的新值。只沿错例指示的方向
        // 移动一步。新隐元使用单位权，允许随后撤掉不再有用的隐元。
        let mut moves = vec![];
        for (j, &error) in train.errors.iter().enumerate() {
            if error > 0 && net.width() < MAX_WIDTH {
                moves.push(Edit::Grow(j, 1));
            }
        }
        for edit in net.edits()? {
            match edit {
                Edit::Weight(_, j, w) if w >= 0 && train.errors[j] != 0 => moves.push(edit),
                Edit::Shrink(i) if i > 0 => moves.push(edit),
                _ => {}
            }
        }
        for edit in moves {
            let mut candidate = net.clone();
            if candidate.edit(edit).is_err() {
                continue;
            }
            // 单条权重增减的方向与满输入时的输出变化同号。
            if let Edit::Weight(_, j, _) = edit {
                let change = candidate.score(&[32; 8]) - net.score(&[32; 8]);
                if i64::from(change.signum()) != train.errors[j].signum() {
                    continue;
                }
            }
            if !balanced(&candidate) {
                continue;
            }
            let next = replay(&candidate, practice);
            let quality = (next.hits, Reverse(candidate.width()), next.margin);
            if quality > best {
                best = quality;
                chosen = Some((candidate, next, edit));
            }
        }
        let Some((candidate, next, edit)) = chosen else {
            break;
        };
        net = candidate;
        train = next;
        edits.push(edit);
    }
    // 练习结束后只检验一次。小样本中即使只损失一次命中也保留旧网络。
    let baseline = replay(start, validation).hits;
    let checked = replay(&net, validation).hits;
    let accepted = !edits.is_empty() && checked >= baseline;
    let result = if accepted { net } else { start.clone() };
    let counts = |total: usize, before: usize, candidate: usize| {
        json!({
            "total": total, "before": before, "candidate": candidate,
            "after": if accepted {candidate} else {before}
        })
    };
    let report = json!({
        "accepted": accepted, "edits": edits,
        "width_before": start.width(), "width_after": result.width(),
        "practice": counts(practice.len(), before, train.hits),
        "validation": counts(validation.len(), baseline, checked),
    });
    Ok((result, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(gap: i16, truth: usize) -> Sample {
        (
            vec![
                [32, 30, 32, 0, 0, 32, 30, 0],
                [32 - gap, 30, 0, 0, 0, 32, 30, 32],
            ],
            truth,
        )
    }

    #[test]
    fn learns_weights_and_prunes_or_grows() {
        let start = initial();
        let (simple, report) = revise(&start, &[pair(1, 1)], &[pair(2, 1)]).unwrap();
        assert!(simple.width() < start.width());
        assert_eq!(report["validation"]["after"], 1);
        assert!(
            report["edits"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e.get("weight").is_some())
        );
        let mut narrow = start;
        narrow.edit(Edit::Shrink(1)).unwrap();
        let (wider, report) = revise(&narrow, &[pair(1, 1), pair(2, 0)], &[pair(3, 0)]).unwrap();
        assert_eq!(report["practice"]["after"], 2);
        assert_eq!(wider.width(), 2);
    }

    #[test]
    fn replay_matches_first_choice_on_ties() {
        let net = initial();
        let rows = vec![[32; 8]; 2];
        assert_eq!(net.choose(None, &rows).unwrap(), Some(0));
        assert_eq!(replay(&net, &[(rows.clone(), 0)]).hits, 1);
        assert_eq!(replay(&net, &[(rows, 1)]).hits, 0);
    }

    #[test]
    fn validation_can_only_veto_the_final_candidate() {
        let start = initial();
        let practice = [pair(1, 1)];
        let (_, pass) = revise(&start, &practice, &[pair(2, 1)]).unwrap();
        let (kept, fail) = revise(&start, &practice, &[pair(2, 0)]).unwrap();
        assert_eq!(fail["edits"], pass["edits"]);
        assert_eq!(fail["accepted"], false);
        assert_eq!(kept, start);
        let mut many = vec![pair(2, 0)];
        many.extend(vec![(vec![[32; 8]], 0); 100]);
        let (kept, report) = revise(&start, &practice, &many).unwrap();
        assert_eq!(kept, start);
        assert_eq!(report["accepted"], false);
        assert!(revise(&start, &practice, &[pair(2, 2)]).is_err());
        assert!(revise(&start, &practice, &[]).is_err());
    }
}
