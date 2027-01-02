//! Replay the speaker's actual choices against the independent listener.
//! Keep whole competitions, including losing fragments, without their text.
use super::{Brain, Draft, Heard, Line, Row};
use crate::Edit;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

const WINDOW: usize = 12;
const BUDGET: usize = 48;
const MAX_WORDS: usize = 160;
type Positions = [u64; MAX_WORDS.div_ceil(64)];

// A missed word stops the strict prefix listener. For partial credit only,
// also locate a longest ordered subsequence of the source in the draft.
// One DP row, at most 160 x 160 comparisons per source, never during edit
// search. Keep the earlier alignment on ties. No word can match twice.
fn aligned(source: &[String], draft: &[String]) -> Positions {
    let mut row = vec![(0u8, Positions::default()); draft.len() + 1];
    for (i, word) in source.iter().enumerate() {
        let mut diagonal = row[0];
        for (j, other) in draft.iter().enumerate() {
            let above = row[j + 1];
            if word == other && diagonal.0 + 1 > above.0 {
                diagonal.0 += 1;
                diagonal.1[i / 64] |= 1 << (i % 64);
                row[j + 1] = diagonal;
            } else if row[j].0 > above.0 {
                row[j + 1] = row[j];
            }
            diagonal = above;
        }
    }
    row[draft.len()].1
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Coverage {
    recovered_mask: u8,
    distinct: bool,
    positions: [Positions; 2],
}

impl Coverage {
    fn valid(&self, events: usize, recovered: usize, words: usize) -> bool {
        self.recovered_mask < 1 << events
            && self.recovered_mask.count_ones() as usize == recovered
            && (recovered < events || self.distinct)
            && self.positions[events..]
                .iter()
                .all(|p| *p == Positions::default())
            && self.positions.iter().all(|p| {
                p[2] >> (MAX_WORDS % 64) == 0
                    && p.iter().map(|n| n.count_ones() as usize).sum::<usize>() <= words
            })
    }

    fn added(self, next: Self) -> Option<usize> {
        if self.recovered_mask & !next.recovered_mask != 0 || (self.distinct && !next.distinct) {
            return None;
        }
        let mut added = 0;
        for (old, new) in self
            .positions
            .into_iter()
            .flatten()
            .zip(next.positions.into_iter().flatten())
        {
            if old & !new != 0 {
                return None;
            }
            added += (new & !old).count_ones() as usize;
        }
        // A longer draft tied with a competing event (including a duplicate)
        // has not identified the source. Such a tie cannot earn partial credit.
        Some(if next.distinct { added } else { 0 })
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Quality {
    recovered: usize,
    weakest: usize,
    precision: usize,
    missing: [bool; 2],
    words: usize,
    // Older checkpoints retain their original comparisons until replaced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    coverage: Option<Coverage>,
}

impl Quality {
    fn measure(draft: &Draft, heard: &Heard, sources: &[&Line]) -> Self {
        let mut positions = [Positions::default(); 2];
        for (mask, source) in positions.iter_mut().zip(sources) {
            *mask = aligned(&source.words, &draft.words);
        }
        Self {
            recovered: heard.recovered,
            weakest: heard.weakest,
            precision: heard.precision,
            missing: [heard.missing_head, heard.missing_tail],
            words: draft.words.len(),
            coverage: Some(Coverage {
                recovered_mask: heard.recovered_mask,
                distinct: heard.distinct,
                positions,
            }),
        }
    }

    // Extra brevity never pays for losing evidence, even in a different case.
    fn change(self, next: Self, events: usize) -> Option<(usize, usize, usize)> {
        let recovered = next.recovered.checked_sub(self.recovered)?;
        if next.weakest < self.weakest
            || next.precision < self.precision
            || self
                .missing
                .into_iter()
                .zip(next.missing)
                .any(|(a, b)| !a && b)
        {
            return None;
        }
        let added = match (self.coverage, next.coverage) {
            (Some(a), Some(b)) => a.added(b)?,
            (None, None) => 0,
            _ => return None,
        };
        // Extra alignment can help an incomplete account, never replace
        // a successful recovery or reward a fragment with missing edges.
        let partial = if recovered == 0 && self.recovered < events && next.missing == [false; 2] {
            added
        } else {
            0
        };
        let saved = if self.recovered == events {
            self.words.checked_sub(next.words)?
        } else {
            0
        };
        Some((recovered, partial, saved))
    }
}

#[derive(Serialize, Deserialize)]
struct Case {
    id: u64,
    events: usize,
    options: Vec<(Row, Quality)>,
}

impl Case {
    fn valid(&self) -> bool {
        !self.id.is_multiple_of(5)
            && (1..=2).contains(&self.events)
            && (2..=48).contains(&self.options.len())
            && self.options.iter().all(|(row, q)| {
                row.iter().all(|v| (0..=32).contains(v))
                    && (1..=MAX_WORDS).contains(&q.words)
                    && q.weakest <= 32
                    && q.precision <= 32
                    && q.recovered <= self.events
                    && q.coverage
                        .is_none_or(|c| c.valid(self.events, q.recovered, q.words))
                    && (q.recovered < self.events || (q.missing == [false; 2] && q.weakest >= 24))
            })
    }

    fn choice(&self, net: &Brain) -> Quality {
        self.options
            .iter()
            .enumerate()
            .max_by_key(|(i, (row, _))| (net.score(row), Reverse(*i)))
            .expect("validated non-empty competition")
            .1
            .1
    }
}

#[derive(Serialize, Deserialize)]
struct Change {
    edit: Edit,
    width: [usize; 2],
    groups: usize,
    recovered: usize,
    #[serde(default)]
    added_coverage: usize,
    saved_words: usize,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Reflection {
    replay: Vec<Case>,
    observed: u64,
    fragments: u64,
    redundant: u64,
    no_opportunity: u64,
    no_gain: u64,
    partial_edits: u64,
    tested: u64,
    tested_structure: u64,
    blocked: u64,
    lost: u64,
    accepted: u64,
    structural: u64,
    last_edit: Option<Change>,
}

impl Reflection {
    pub(super) fn valid(&self) -> bool {
        self.replay.len() <= WINDOW
            && self
                .replay
                .iter()
                .enumerate()
                .all(|(i, c)| c.valid() && !self.replay[..i].iter().any(|old| old.id == c.id))
    }

    pub(super) fn summarize(&self, r: &mut Value) {
        r["replay"] = json!(self.replay.len());
    }

    pub(super) fn consider(
        &mut self,
        voice: &mut Option<Brain>,
        id: u64,
        drafts: &[Draft],
        heard: &[Heard],
        sources: &[&Line],
    ) -> Result<(), String> {
        if id.is_multiple_of(5) || !(2..=48).contains(&drafts.len()) {
            return Ok(());
        }
        let events = sources.len();
        if drafts.len() != heard.len()
            || !(1..=2).contains(&events)
            || sources.iter().any(|s| s.words.len() > MAX_WORDS)
            || drafts.iter().any(|d| d.words.len() > MAX_WORDS)
            || !self.valid()
        {
            return Err("表达反思记录无效".into());
        }
        let case = Case {
            id,
            events,
            options: drafts
                .iter()
                .zip(heard)
                .map(|(d, h)| (d.row, Quality::measure(d, h, sources)))
                .collect(),
        };
        if !case.valid() {
            return Err("表达反思候选无效".into());
        }
        let cold = Brain::explorer();
        let current = voice.as_ref().unwrap_or(&cold);
        current.validate()?;
        let choice = case.choice(current);
        self.observed = self.observed.saturating_add(1);
        if choice.recovered < events {
            self.fragments = self.fragments.saturating_add(1);
        } else if case
            .options
            .iter()
            .any(|(_, q)| choice.change(*q, events).is_some_and(|(_, _, s)| s > 0))
        {
            self.redundant = self.redundant.saturating_add(1);
        }
        self.replay.retain(|old| old.id != id);
        self.replay.insert(0, case);
        self.replay.truncate(WINDOW);
        if self.replay.len() < 3 || !self.observed.is_multiple_of(4) {
            return Ok(());
        }
        let baseline: Vec<_> = self.replay.iter().map(|c| c.choice(current)).collect();
        if !self.replay.iter().zip(&baseline).any(|(c, b)| {
            c.options
                .iter()
                .any(|(_, q)| b.change(*q, c.events).is_some_and(|v| v != (0, 0, 0)))
        }) {
            self.no_opportunity = self.no_opportunity.saturating_add(1);
            return Ok(());
        }
        let edits = current.edits()?;
        let mut best = None;
        let mut top = (0, 0, 0);
        // Rotate a bounded sample across weight and topology changes.
        for &edit in edits
            .iter()
            .cycle()
            .skip(self.tested as usize % edits.len())
            .take(BUDGET.min(edits.len()))
        {
            self.tested = self.tested.saturating_add(1);
            if !matches!(edit, Edit::Weight(..)) {
                self.tested_structure = self.tested_structure.saturating_add(1);
            }
            let mut next = current.clone();
            if next.edit(edit).is_err() {
                self.blocked = self.blocked.saturating_add(1);
                continue;
            }
            let gain = self.replay.iter().zip(&baseline).try_fold(
                (0, 0, 0),
                |(recovered, added, saved), (c, prior)| {
                    prior
                        .change(c.choice(&next), c.events)
                        .map(|(r, p, s)| (recovered + r, added + p, saved + s))
                },
            );
            match gain {
                None => self.lost = self.lost.saturating_add(1),
                Some(g) if g > top => {
                    top = g;
                    best = Some((edit, next));
                }
                _ => {}
            }
        }
        if let Some((edit, next)) = best {
            self.accepted = self.accepted.saturating_add(1);
            self.partial_edits = self.partial_edits.saturating_add(u64::from(top.1 > 0));
            self.structural = self
                .structural
                .saturating_add(u64::from(current.width() != next.width()));
            self.last_edit = Some(Change {
                edit,
                width: [current.width(), next.width()],
                groups: self.replay.len(),
                recovered: top.0,
                added_coverage: top.1,
                saved_words: top.2,
            });
            *voice = Some(next);
        } else {
            self.no_gain = self.no_gain.saturating_add(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_accepts_recovery_but_never_trades_away_another_group() {
        let source = Line::new("原文").unwrap();
        let drafts = [
            ([32, 0, 0, 0, 0, 0, 0, 0], 1),
            ([4, 32, 0, 0, 0, 0, 0, 0], 8),
        ]
        .map(|(row, n)| Draft {
            text: "private".into(),
            words: vec!["private".into(); n],
            row,
        });
        let labels = |first: bool| {
            [first, !first].map(|ok| Heard {
                recovered: usize::from(ok),
                recovered_mask: u8::from(ok),
                distinct: ok,
                weakest: if ok { 32 } else { 0 },
                precision: 32,
                missing_head: !ok,
                missing_tail: !ok,
            })
        };
        for clash in [false, true] {
            let mut r = Reflection::default();
            let mut voice = None;
            for id in [5, 1, 1, 2, 3] {
                r.consider(
                    &mut voice,
                    id,
                    &drafts,
                    &labels(clash && id == 2),
                    &[&source],
                )
                .unwrap();
            }
            assert_eq!((r.observed, r.replay.len()), (4, 3));
            assert!(r.tested > r.tested_structure && r.tested_structure > 0);
            assert_eq!(voice.is_some(), !clash);
            assert_eq!(r.no_gain, u64::from(clash));
            assert_eq!(r.no_opportunity, 0);
            if clash {
                assert!(r.lost > 0);
            } else {
                assert_eq!(r.last_edit.as_ref().unwrap().recovered, 3);
            }
            let saved = serde_json::to_string(&r).unwrap();
            assert!(!saved.contains("private"));
            let mut restored: Reflection = serde_json::from_str(&saved).unwrap();
            assert!(restored.valid());
            restored.replay[0].options.clear();
            assert!(
                restored
                    .consider(&mut voice, 1, &drafts, &labels(false), &[&source])
                    .is_err()
            );
        }
    }

    #[test]
    fn shorter_only_counts_with_complete_evidence() {
        let a = Quality {
            recovered: 1,
            weakest: 32,
            precision: 32,
            missing: [false; 2],
            words: 13,
            coverage: None,
        };
        let b = Quality { words: 10, ..a };
        assert_eq!(a.change(b, 1), Some((0, 0, 3)));
        assert_eq!(a.change(b, 2), Some((0, 0, 0)));
        assert_eq!(a.change(Quality { weakest: 24, ..b }, 1), None);
    }

    #[test]
    fn partial_progress_never_claims_recovery_and_survives_resume() {
        let scene = [
            Line::new("小林清早沿着小路看见山村，小林傍晚绕过石桥走进山村。").unwrap(),
            Line::new("那只袋子落在河里。").unwrap(),
        ];
        let message = super::super::Message {
            sources: vec![&scene[0]],
            known: super::super::Keys::from(["小林".into()]),
        };
        // Compare two genuine drafts whose strict prefix scores tie.
        let mut drafts = message.drafts(None);
        drafts.retain(|d| matches!(d.text.as_str(), "小林" | "小林傍晚绕过石桥走进山村"));
        assert_eq!(drafts.len(), 2);
        let heard = drafts
            .iter()
            .map(|d| Heard::listen(d, &scene, &[0]))
            .collect::<Vec<_>>();
        assert_eq!(heard[0].quality(), heard[1].quality());
        assert_eq!(heard[1].recovered, 0);
        let mut voice = None;
        let mut r = Reflection::default();
        for id in [1, 2, 3, 4] {
            r.consider(&mut voice, id, &drafts, &heard, &[&scene[0]])
                .unwrap();
        }
        assert_eq!((r.accepted, r.partial_edits), (1, 1));
        let edit = r.last_edit.as_ref().unwrap();
        assert_eq!(
            (edit.recovered, edit.added_coverage, edit.saved_words),
            (0, 40, 0)
        );
        assert_eq!(super::super::winner(voice.as_ref().unwrap(), &drafts), 1);
        let saved = serde_json::to_string(&r).unwrap();
        assert!(!saved.contains("小林"));
        let mut restored: Reflection = serde_json::from_str(&saved).unwrap();
        for id in [1, 2, 3, 4] {
            restored
                .consider(&mut voice, id, &drafts, &heard, &[&scene[0]])
                .unwrap();
        }
        assert_eq!(restored.no_opportunity, 1);
        assert_eq!(restored.no_gain, 0);
        assert_eq!(restored.tested, r.tested);

        let mut legacy = json!(r);
        for case in legacy["replay"].as_array_mut().unwrap() {
            for entry in case["options"].as_array_mut().unwrap() {
                entry[1].as_object_mut().unwrap().remove("coverage");
            }
        }
        legacy["last_edit"]
            .as_object_mut()
            .unwrap()
            .remove("added_coverage");
        for field in ["partial_edits", "no_gain", "no_opportunity"] {
            legacy.as_object_mut().unwrap().remove(field);
        }
        let old: Reflection = serde_json::from_value(legacy).unwrap();
        assert!(old.valid());
        assert_eq!(old.last_edit.unwrap().added_coverage, 0);
        assert_eq!(old.partial_edits, 0);
    }

    #[test]
    fn extra_words_do_not_buy_lost_clues_precision_or_an_event_swap() {
        let baseline = Quality {
            recovered: 1,
            weakest: 8,
            precision: 32,
            missing: [false; 2],
            words: 6,
            coverage: Some(Coverage {
                recovered_mask: 1,
                distinct: true,
                positions: [[15, 0, 0], [3, 0, 0]],
            }),
        };
        let more = Coverage {
            recovered_mask: 1,
            distinct: true,
            positions: [[15, 0, 0], [7, 0, 0]],
        };
        let next = Quality {
            words: 7,
            coverage: Some(more),
            ..baseline
        };
        assert_eq!(baseline.change(next, 2), Some((0, 1, 0)));
        let less_precise = Quality {
            precision: 31,
            ..next
        };
        let fragment = Quality {
            missing: [false, true],
            ..next
        };
        assert!(baseline.change(less_precise, 2).is_none());
        assert!(baseline.change(fragment, 2).is_none());
        for lost in [
            Coverage {
                recovered_mask: 2,
                ..more
            },
            Coverage {
                positions: [[15, 0, 0], [14, 0, 0]],
                ..more
            },
        ] {
            let altered = Quality {
                coverage: Some(lost),
                ..next
            };
            assert!(baseline.change(altered, 2).is_none());
        }
    }

    #[test]
    fn alignment_keeps_order_and_never_reuses_a_repeated_word() {
        let source = Line::new("小林小林").unwrap();
        let draft = Line::new("林小").unwrap();
        assert_eq!(aligned(&source.words, &draft.words), [0b0110, 0, 0]);
        let full = vec!["雪".to_owned(); MAX_WORDS];
        assert_eq!(aligned(&full, &full), [u64::MAX, u64::MAX, u32::MAX as u64]);
    }
}
