//! Replay the speaker's actual choices against the independent listener.
//! Keep whole competitions, including losing fragments, without their text.
use super::{Brain, Draft, Heard, Row};
use crate::Edit;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

const WINDOW: usize = 12;
const BUDGET: usize = 48;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Quality {
    recovered: usize,
    weakest: usize,
    precision: usize,
    missing: [bool; 2],
    words: usize,
}

impl Quality {
    // Extra brevity never pays for losing evidence, even in a different case.
    fn change(self, next: Self, events: usize) -> Option<(usize, usize)> {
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
        let saved = if self.recovered == events {
            self.words.checked_sub(next.words)?
        } else {
            0
        };
        Some((recovered, saved))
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
                    && (1..=160).contains(&q.words)
                    && q.weakest <= 32
                    && q.precision <= 32
                    && q.recovered <= self.events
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
    saved_words: usize,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Reflection {
    replay: Vec<Case>,
    observed: u64,
    fragments: u64,
    redundant: u64,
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
        events: usize,
    ) -> Result<(), String> {
        if id.is_multiple_of(5) || !(2..=48).contains(&drafts.len()) {
            return Ok(());
        }
        if drafts.len() != heard.len() || !self.valid() {
            return Err("表达反思记录无效".into());
        }
        let case = Case {
            id,
            events,
            options: drafts
                .iter()
                .zip(heard)
                .map(|(d, h)| {
                    (
                        d.row,
                        Quality {
                            recovered: h.recovered,
                            weakest: h.weakest,
                            precision: h.precision,
                            missing: [h.missing_head, h.missing_tail],
                            words: d.words.len(),
                        },
                    )
                })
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
            .any(|(_, q)| choice.change(*q, events).is_some_and(|(_, s)| s > 0))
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
                .any(|(_, q)| b.change(*q, c.events).is_some_and(|v| v != (0, 0)))
        }) {
            return Ok(());
        }
        let edits = current.edits()?;
        let mut best = None;
        let mut top = (0, 0);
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
            let gain = self
                .replay
                .iter()
                .zip(&baseline)
                .try_fold((0, 0), |(a, b), (c, prior)| {
                    prior
                        .change(c.choice(&next), c.events)
                        .map(|(r, s)| (a + r, b + s))
                });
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
            self.structural = self
                .structural
                .saturating_add(u64::from(current.width() != next.width()));
            self.last_edit = Some(Change {
                edit,
                width: [current.width(), next.width()],
                groups: self.replay.len(),
                recovered: top.0,
                saved_words: top.1,
            });
            *voice = Some(next);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_accepts_recovery_but_never_trades_away_another_group() {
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
                r.consider(&mut voice, id, &drafts, &labels(clash && id == 2), 1)
                    .unwrap();
            }
            assert_eq!((r.observed, r.replay.len()), (4, 3));
            assert!(r.tested > r.tested_structure && r.tested_structure > 0);
            assert_eq!(voice.is_some(), !clash);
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
                    .consider(&mut voice, 1, &drafts, &labels(false), 1)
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
        };
        let b = Quality { words: 10, ..a };
        assert_eq!(a.change(b, 1), Some((0, 3)));
        assert_eq!(a.change(b, 2), Some((0, 0)));
        assert_eq!(a.change(Quality { weakest: 24, ..b }, 1), None);
    }
}
