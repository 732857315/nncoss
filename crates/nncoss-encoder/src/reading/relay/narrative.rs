//! A teacher-initialized speaker competes with naming an isolated cue.
//! A held-back line can adjudicate a proposal but never supplies its wording.
mod shelf;
pub(super) use shelf::Perspectives;
pub(in crate::reading) use shelf::{Shelf, Thread};

use super::{Brain, Device, Keys, Line, Reader, Row, count, ratio, story_drafts};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

struct Draft {
    text: String,
    before: Option<String>,
    row: Row,
    seen: Keys,
    // Only for a reversible substitution. Keep its origin distinct from
    // actual word matches, including terms elsewhere in the same scene.
    origin: Option<Keys>,
    sources: usize,
    kind: &'static str,
}

impl Draft {
    fn grounded(&self) -> &Keys {
        self.origin.as_ref().unwrap_or(&self.seen)
    }
}

// Only manipulate complete narration outside the outermost quotation marks.
// Nothing between quotes (even across several source lines) is reinterpreted.
fn narration(text: &str) -> [&str; 2] {
    let quote = ['“', '”', '‘', '’', '「', '」', '『', '』', '"', '《', '》'];
    let Some((before, _)) = text.split_once(quote) else {
        return [text, ""];
    };
    let (left, after) = text.rsplit_once(quote).unwrap();
    let end = ['。', '！', '？', '!', '?', '.'];
    let prefix = before.trim_end_matches(|c| !end.contains(&c));
    let suffix = if !after.ends_with(end) {
        ""
    } else if left.ends_with(end) {
        after
    } else {
        after.split_once(end).map_or("", |(_, s)| s)
    };
    [prefix, suffix]
}

pub(super) fn tokens(text: &str) -> Keys {
    // Work on adjacent characters inside words, not across quotation marks.
    let mut k = Keys::new();
    for s in text.split(|c: char| !c.is_alphanumeric()) {
        if s.is_ascii() {
            if s.len() >= 4 {
                k.insert(s.to_ascii_lowercase());
            }
        } else {
            let mut iter = s.chars();
            if let Some(mut a) = iter.next() {
                for b in iter {
                    k.insert(format!("{a}{b}"));
                    a = b;
                }
            }
        }
    }
    k
}

fn draft_set(
    lines: &[&str],
    anchors: &Keys,
    language: Option<&super::phrasing::Phrasing>,
) -> Vec<Draft> {
    let input = lines.iter().map(|s| tokens(s)).collect::<Vec<_>>();
    let all = input.iter().flatten().cloned().collect::<Keys>();
    let cue = anchors.intersection(&all).cloned().collect::<Keys>();
    let body = lines.concat();
    let normalized = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
    };
    let normalized_body = normalized(&body);
    let originals = story_drafts::variants(lines);
    let mut candidates = originals
        .iter()
        .map(|t| (t.clone(), 0usize, None))
        .collect::<Vec<_>>();
    let unique = input
        .iter()
        .enumerate()
        .map(|(i, set)| {
            set.iter()
                .filter(|k| {
                    input
                        .iter()
                        .enumerate()
                        .all(|(j, other)| i == j || !other.contains(*k))
                })
                .cloned()
                .collect::<Keys>()
        })
        .collect::<Vec<_>>();
    if let Some(lang) = language {
        for text in &originals {
            let start = candidates.len();
            for (side, narration) in narration(text).into_iter().enumerate() {
                if narration.is_empty() {
                    continue;
                }
                let Ok(s) = Line::new(narration) else {
                    continue;
                };
                for (replacement, support) in lang.alternatives(&s) {
                    if candidates.len() == start + 3 {
                        break;
                    }
                    let offset = if side == 0 {
                        0
                    } else {
                        text.len() - narration.len()
                    };
                    let mut proposed = text.clone();
                    proposed.replace_range(offset..offset + narration.len(), &replacement);
                    if proposed.chars().count() <= 140
                        && !body.contains(&proposed)
                        && !candidates.iter().any(|(t, _, _)| t == &proposed)
                    {
                        candidates.push((proposed, support, Some(text)));
                    }
                }
            }
        }
    }
    let mut result = vec![];
    for (text, support, original) in candidates {
        let k = tokens(&text);
        let seen = k.intersection(&all).cloned().collect::<Keys>();
        if seen.is_empty() {
            continue;
        }
        let origin = if let Some(base) = original {
            let original = tokens(base).intersection(&all).cloned().collect::<Keys>();
            // A swap cannot supply an extra event or change a question cue.
            if count(&original, &seen) * 2 < original.len()
                || !cue.intersection(&original).eq(cue.intersection(&seen))
            {
                continue;
            }
            Some(original)
        } else {
            None
        };
        let grounded = origin.as_ref().unwrap_or(&seen);
        let len = text.chars().count();
        let sources = input
            .iter()
            .zip(&unique)
            .filter(|(set, own)| {
                !own.is_disjoint(&seen)
                    && !own.is_disjoint(grounded)
                    && ratio(count(set, grounded), set.len()) >= 16
            })
            .count();
        let anchors = count(&cue, &seen);
        let retained = grounded.len();
        let fresh = retained.saturating_sub(anchors);
        let verbatim = body.contains(&text);
        let kind = if verbatim {
            "excerpt"
        } else if support > 0 {
            "reworded"
        } else if normalized_body.contains(&normalized(&text)) {
            "punctuation"
        } else {
            "compressed"
        };
        let row = [
            32 / (1 + len / 12),
            ratio(anchors, cue.len()),
            ratio(sources, lines.len()),
            ratio(fresh, len),
            ratio(retained * 2, all.len()),
            ratio(fresh, fresh + 8),
            ratio(count(&k, &all), k.len()),
            ratio(support, support + 2),
        ]
        .map(|v| v as i16);
        result.push(Draft {
            text,
            before: original.cloned(),
            row,
            seen: k,
            origin,
            sources,
            kind,
        });
    }
    result
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Outcomes {
    trials: u64,
    fragment: u64,
    linked: u64,
    matched: u64,
    initial_matched: u64,
    possible: u64,
    no_overlap: u64,
    exact: u64,
    paraphrases: u64,
    seed_quality: u64,
    quality: u64,
    diagnosed: u64,
    can_rephrase: u64,
    chose_rephrase: u64,
    extractive_only: u64,
    literal_matched: u64,
    literal_hits: u64,
    recovered_hits: u64,
    available_hits: u64,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(in crate::reading) struct Practice {
    rubric: u8,
    practice: Outcomes,
    audit: Outcomes,
    edits: u64,
    structural: u64,
    repaired: u64,
    comparisons: u64,
    changed_choice: u64,
    last_edit: Option<Value>,
    rejected: u64,
    regressions: u64,
    counterexamples: u64,
    replay: std::collections::VecDeque<Trial>,
    search: Option<Brain>,
    pending_origin: Option<u64>,
    preview: Option<Preview>,
    evaluated: u64,
    promoted: u64,
    withdrawn: u64,
    last_preview: Option<Value>,
    stalled: u64,
    recovery_attempts: u64,
    recovery_tested: u64,
    recovery_previews: u64,
    recovery_evaluated: u64,
    recovery_promoted: u64,
    last_recovery: Option<Value>,
}

// The explorer can keep editing while a frozen copy faces later scenes.
// Neither the triggering case nor any audit result votes on publication.
const WINDOW: usize = 48;
const RETRY_AFTER: u64 = 8;
const NEIGHBOURS: usize = 32;
#[derive(Serialize, Deserialize)]
struct Preview {
    candidate: Brain,
    #[serde(default)]
    recovery: bool,
    origin: u64,
    cases: std::collections::BTreeSet<u64>,
    quality: i32,
    matched: i32,
    fragments: i32,
}

impl Preview {
    fn new(candidate: Brain, origin: u64) -> Self {
        Self {
            candidate,
            recovery: false,
            origin,
            cases: Default::default(),
            quality: 0,
            matched: 0,
            fragments: 0,
        }
    }
    fn observe(&mut self, id: u64, trial: &Trial, serving: &Brain) -> Option<bool> {
        if id == self.origin || id.is_multiple_of(5) || !self.cases.insert(id) {
            return None;
        }
        let old = trial.winner(serving);
        let new = trial.winner(&self.candidate);
        let (a, linked) = trial.grades[old];
        let (b, kept) = trial.grades[new];
        self.quality += i32::from(b) - i32::from(a);
        self.matched += i32::from(kept) - i32::from(linked);
        self.fragments +=
            i32::from(new + 1 == trial.rows.len()) - i32::from(old + 1 == trial.rows.len());
        (self.cases.len() == WINDOW)
            .then_some(self.quality > 0 && self.matched >= 0 && self.fragments <= 0)
    }
    fn valid(&self) -> bool {
        let n = self.cases.len();
        n < WINDOW
            && !self.cases.contains(&self.origin)
            && !self.origin.is_multiple_of(5)
            && !self.cases.iter().any(|id| id.is_multiple_of(5))
            && self.quality.unsigned_abs() as usize <= n * 104
            && self.matched.unsigned_abs() as usize <= n
            && self.fragments.unsigned_abs() as usize <= n
            && self.candidate.validate().is_ok()
    }
}

// Keep the alternatives, not just one preferred pair. An edit can preserve
// every old pair and nevertheless promote an untested third option.
#[derive(Default, Serialize, Deserialize)]
struct Trial {
    rows: Vec<Row>,
    grades: Vec<(u8, bool)>,
}
impl Trial {
    fn valid(&self) -> bool {
        (2..=97).contains(&self.rows.len())
            && self.grades.len() == self.rows.len()
            && self.grades.iter().all(|g| g.0 <= 104)
            && self.rows.iter().flatten().all(|n| (0..=32).contains(n))
    }
    fn winner(&self, brain: &Brain) -> usize {
        (0..self.rows.len())
            .max_by_key(|&i| (brain.score(&self.rows[i]), Reverse(i)))
            .unwrap()
    }
    fn regression(&self, old: &Brain, new: &Brain) -> Option<(Row, Row)> {
        let a = self.winner(old);
        let b = self.winner(new);
        if a == b {
            return None;
        }
        let (prior, linked) = self.grades[a];
        let (after, retained) = self.grades[b];
        (after < prior || (linked && !retained)).then_some((self.rows[a], self.rows[b]))
    }
}

impl Practice {
    // The hardest retained preference may repeatedly suggest the same
    // unsuccessful edit. Keep that search intact and challenge the serving
    // projection independently, against complete choices, not pair margins.
    fn rejected_edit(&mut self, serving: &Brain, id: u64) -> Result<(), String> {
        self.rejected += 1;
        self.stalled = self.stalled.saturating_add(1);
        if self.stalled < RETRY_AFTER
            || self.replay.len() < WINDOW
            || self.preview.is_some()
            || self.pending_origin.is_some()
        {
            return Ok(());
        }
        self.stalled = 0;
        let mut moves = serving.edits()?;
        // Leave compression to reflect(), which probes channel preservation.
        moves.retain(|e| !matches!(e, crate::Edit::Shrink(_) | crate::Edit::Merge(..)));
        let offset = (self.recovery_attempts as usize).wrapping_mul(NEIGHBOURS) % moves.len();
        moves.rotate_left(offset);
        self.recovery_attempts += 1;
        let prior = self
            .replay
            .iter()
            .map(|t| t.winner(serving))
            .collect::<Vec<_>>();
        let mut best = None;
        'proposal: for edit in moves.into_iter().take(NEIGHBOURS) {
            let mut candidate = serving.clone();
            if candidate.edit(edit).is_err() {
                continue;
            }
            self.recovery_tested += 1;
            let mut gain = 0u32;
            let mut matched = 0u32;
            let mut changed = 0u32;
            // Check the triggering scene first, then all older choices.
            for (trial, &old) in self.replay.iter().zip(&prior).rev() {
                let new = trial.winner(&candidate);
                if old == new {
                    continue;
                }
                let (a, linked) = trial.grades[old];
                let (b, kept) = trial.grades[new];
                if b < a || (linked && !kept) || new + 1 == trial.rows.len() {
                    continue 'proposal;
                }
                gain += u32::from(b - a);
                matched += u32::from(kept && !linked);
                changed += u32::from(b > a || kept != linked);
            }
            let rank = (matched, gain, changed, Reverse(candidate.width()));
            if gain > 0 && best.as_ref().is_none_or(|(r, _, _)| rank > *r) {
                best = Some((rank, edit, candidate));
            }
        }
        if let Some(((matched, gain, changed, _), edit, candidate)) = best {
            self.recovery_previews += 1;
            self.edits += 1;
            self.structural += u64::from(candidate.width() != serving.width());
            self.last_recovery = Some(json!({"edit":edit, "origin":id,
                "width":[serving.width(),candidate.width()], "quality_delta":gain,
                "matched_delta":matched, "improved_choices":changed}));
            self.preview = Some(Preview {
                recovery: true,
                ..Preview::new(candidate, id)
            });
        }
        Ok(())
    }

    // Old grades did not distinguish literal from reversible evidence.
    // Preserve both learned networks and the frozen challenger, but restart
    // its comparison window and retire the stale numerical cases.
    fn refresh_rubric(&mut self) {
        if self.rubric == 0 {
            self.replay.clear();
            if let Some(p) = self.preview.take() {
                self.preview = Some(Preview::new(p.candidate, p.origin));
            }
            self.rubric = 1;
        }
    }
    // The mix of speakers can shift after a successful preview. Re-score
    // both projections on the same recent practice cases, never the audit.
    fn maintains_baseline(&self, net: &Brain, seed: &Brain) -> bool {
        if self.replay.len() < WINDOW {
            return true;
        }
        let totals = |b: &Brain| {
            self.replay
                .iter()
                .fold((0usize, 0usize, 0usize), |(score, full, words), t| {
                    let i = t.winner(b);
                    let (grade, matched) = t.grades[i];
                    (
                        score + usize::from(grade),
                        full + usize::from(matched),
                        words + usize::from(i + 1 == t.rows.len()),
                    )
                })
        };
        let (a, b, c) = totals(net);
        let (x, y, z) = totals(seed);
        a >= x && b >= y && c <= z
    }

    fn monitor(&mut self, reader: &mut Reader, seed: &Brain) {
        if let Some(net) = &reader.storyteller
            && !self.maintains_baseline(net, seed)
        {
            reader.storyteller = None;
            self.withdrawn += 1;
        }
    }

    // A changed preference log is not a new set of weights. Consume one
    // pending edit once, even across a restart or a failed preview.
    fn begin_preview(&mut self) {
        if self.preview.is_none()
            && let Some(origin) = self.pending_origin.take()
            && let Some(candidate) = &self.search
        {
            self.preview = Some(Preview::new(candidate.clone(), origin));
        }
    }
    pub(super) fn valid(&self) -> bool {
        self.rubric <= 1
            && self.replay.len() <= WINDOW
            && self.replay.iter().all(Trial::valid)
            && self.search.as_ref().is_none_or(|b| b.validate().is_ok())
            && self
                .pending_origin
                .is_none_or(|id| self.search.is_some() && !id.is_multiple_of(5))
            && self.preview.as_ref().is_none_or(Preview::valid)
    }
    pub(super) fn summarize(&self, r: &mut Value) {
        r["replay"] = json!(self.replay.len());
        r["search"] = json!(self.search.as_ref().map(Brain::width));
        r["pending_origin"] = json!(self.pending_origin.is_some());
        r["preview"] = json!(self.preview.as_ref().map(|p| p.cases.len()));
    }
    pub(super) fn explore(
        &mut self,
        reader: &mut Reader,
        scene: &[Line],
        id: u64,
        t: u64,
        device: &Device,
    ) -> Result<(), String> {
        if scene.len() < 3 {
            return Ok(());
        }
        let (withheld, prior) = scene.split_last().unwrap();
        let lines = prior
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|s| s.raw.as_str())
            .collect::<Vec<_>>();
        let Some(first) = lines.first() else {
            return Ok(());
        };
        let cues = tokens(first);
        if cues.is_empty() {
            return Ok(());
        }
        let anchor = cues
            .iter()
            .nth(((u128::from(t) * cues.len() as u128) >> 64) as usize)
            .unwrap()
            .clone();
        let cue = Keys::from([anchor.clone()]);
        // Exclude every phrase observation originating in this entire episode.
        // Only independently witnessed, reversible alternatives can compete.
        let external = reader.library.words.without(scene);
        let mut drafts = draft_set(&lines, &cue, Some(&external));
        if drafts.len() < 2 {
            return Ok(());
        }
        drafts.push(Draft {
            text: anchor,
            before: None,
            row: [32, 32, 0, 0, 0, 0, 32, 0],
            seen: cue.clone(),
            origin: None,
            sources: 0,
            kind: "word",
        });
        let rows = drafts.iter().map(|d| d.row).collect::<Vec<_>>();
        let seed = Brain::storyteller();
        let serving = reader.storyteller.as_ref().unwrap_or(&seed);
        let winner = |b: &Brain| {
            (0..rows.len())
                .max_by_key(|&i| (b.score(&rows[i]), Reverse(i)))
                .unwrap()
        };
        let pick = serving.choose(Some(device), &rows)?.unwrap();
        let audit = id.is_multiple_of(5);
        let stats = if audit {
            &mut self.audit
        } else {
            &mut self.practice
        };
        stats.trials += 1;
        stats.diagnosed += 1;
        stats.can_rephrase += u64::from(drafts.iter().any(|d| d.kind == "reworded"));
        stats.chose_rephrase += u64::from(drafts[pick].kind == "reworded");
        stats.extractive_only +=
            u64::from(drafts.iter().all(|d| matches!(d.kind, "excerpt" | "word")));
        stats.fragment += u64::from(drafts[pick].kind == "word");
        stats.linked += u64::from(drafts[pick].sources >= 2);
        stats.exact += u64::from(drafts[pick].kind == "excerpt");

        // Look for detail in the unseen line that the cue alone cannot predict.
        // The listener rewards recoverable details per word, with a smaller
        // bonus for keeping distinct observations together.
        let hidden = tokens(&withheld.raw)
            .difference(&cue)
            .cloned()
            .collect::<Keys>();
        let possible = drafts
            .iter()
            .flat_map(|d| d.seen.intersection(&hidden).cloned())
            .collect::<Keys>();
        if possible.is_empty() {
            stats.no_overlap += 1;
            return Ok(());
        }
        stats.possible += 1;
        // Literal hits include a new phrase only if the unseen speaker used
        // it too. The inverse mapping can recover *lost* source terms, never
        // more than once. A spelling change itself contributes no points.
        let quality = |i: usize| {
            let d = &drafts[i];
            let n = possible
                .iter()
                .filter(|k| d.seen.contains(*k) || d.grounded().contains(*k))
                .count();
            let recall = ratio(n, possible.len());
            let brevity = ratio(4 * n, 8 + d.text.chars().count());
            (recall * 2 + brevity + 4 * d.sources.min(2), n)
        };
        stats.paraphrases += u64::from(drafts[pick].kind == "reworded");
        stats.quality += quality(pick).0 as u64;
        stats.seed_quality += quality(winner(&seed)).0 as u64;
        let best = (0..rows.len())
            .max_by_key(|&i| (quality(i), Reverse(drafts[i].text.len())))
            .unwrap();
        let good = |i| quality(i).1 == possible.len() && drafts[i].sources >= 2;
        let literal = count(&possible, &drafts[pick].seen);
        stats.literal_matched += u64::from(literal == possible.len() && drafts[pick].sources >= 2);
        stats.literal_hits += literal as u64;
        stats.recovered_hits += quality(pick).1 as u64;
        stats.available_hits += possible.len() as u64;
        stats.matched += u64::from(good(pick));
        stats.initial_matched += u64::from(good(winner(&seed)));
        if audit {
            return Ok(());
        }
        self.refresh_rubric();
        let trial = Trial {
            rows: rows.clone(),
            grades: (0..rows.len())
                .map(|i| (quality(i).0 as u8, good(i)))
                .collect(),
        };
        if self.replay.len() >= WINDOW {
            self.replay.pop_front();
        }
        self.replay.push_back(trial);
        self.begin_preview();
        let trial = self.replay.back().unwrap();
        if let Some(preview) = &mut self.preview
            && let Some(improves) = preview.observe(id, trial, serving)
        {
            let preview = self.preview.take().unwrap();
            let pass = improves && self.maintains_baseline(&preview.candidate, &seed);
            self.evaluated += 1;
            self.recovery_evaluated += u64::from(preview.recovery);
            self.recovery_promoted += u64::from(preview.recovery && pass);
            self.last_preview = Some(
                json!({"width":preview.candidate.width(),"cases":preview.cases.len(),
                "recovery":preview.recovery,
                "quality_delta":preview.quality,"matched_delta":preview.matched,
                "fragment_delta":preview.fragments,"published":pass}),
            );
            if pass {
                self.promoted += 1;
                reader.storyteller = Some(preview.candidate);
            }
        }
        self.monitor(reader, &seed);
        let serving = reader.storyteller.as_ref().unwrap_or(&seed);
        let current = self.search.as_ref().unwrap_or(serving);
        let pick = self.replay.back().unwrap().winner(current);
        if quality(best) <= quality(pick) || rows[best] == rows[pick] {
            return Ok(());
        }
        let margin = |b: &Brain| b.score(&rows[best]) - b.score(&rows[pick]);
        let mut next = current.clone();
        next.prefer(rows[best], rows[pick])?;
        self.comparisons += 1;
        // The independently scored feedback rules out the cue if the
        // selected account captured more of the withheld observation.
        let word = rows.len() - 1;
        if quality(best) > quality(word) && rows[best] != rows[word] {
            next.prefer(rows[best], rows[word])?;
        }
        if let Some(edit) = next.reflect()? {
            let alternative = winner(&next);
            if margin(&next) > margin(current)
                && quality(alternative) >= quality(pick)
                && (!good(pick) || good(alternative))
            {
                if let Some((yes, no)) = self
                    .replay
                    .iter()
                    .find_map(|test| test.regression(current, &next))
                {
                    self.regressions += 1;
                    // The old projection supplies the counterexample. The
                    // rejected weights never become visible to the reader.
                    if current.score(&yes) > current.score(&no) {
                        let mut saved = current.clone();
                        saved.prefer(yes, no)?;
                        self.search = Some(saved);
                        self.counterexamples += 1;
                    }
                    return self.rejected_edit(serving, id);
                }
                self.stalled = 0;
                self.edits += 1;
                self.changed_choice += u64::from(alternative != pick);
                self.structural += u64::from(next.width() != current.width());
                self.repaired += u64::from(!good(pick) && good(alternative));
                self.last_edit = Some(
                    json!({"edit":edit,"width":[current.width(),next.width()],"margin":[margin(current),margin(&next)],"details":[quality(pick).1,quality(alternative).1],"sources":[drafts[pick].sources,drafts[alternative].sources]}),
                );
                self.search = Some(next);
                self.pending_origin = Some(id);
                return Ok(());
            }
        }
        self.rejected_edit(serving, id)
    }
}

#[cfg(test)]
mod tests {
    use super::super::scene_id;
    use super::*;
    use crate::reading::Study;

    fn phrases() -> super::super::phrasing::Phrasing {
        let mut p = super::super::phrasing::Phrasing::default();
        for pair in [
            ["小兔准备上学。", "小兔打算上学。"],
            ["奶奶准备出门。", "奶奶打算出门。"],
        ] {
            p.learn(&pair.map(|s| Line::new(s).unwrap()));
        }
        p
    }

    fn stalled_search() -> Practice {
        let mut a = [0; 8];
        a[0] = 7;
        let mut b = [0; 8];
        b[1] = 24;
        let mut p = Practice {
            rubric: 1,
            search: Some(Brain::storyteller()),
            stalled: RETRY_AFTER - 1,
            ..Default::default()
        };
        for _ in 0..WINDOW {
            p.replay.push_back(Trial {
                rows: vec![a, b, [0; 8]],
                grades: vec![(45, false), (58, true), (0, false)],
            });
        }
        p
    }

    #[test]
    fn recovery_checks_real_choices_and_still_waits_for_a_fresh_preview() {
        let serving = Brain::explorer();
        let mut p = stalled_search();
        let saved = p.search.clone();
        p.stalled -= 1;
        p.rejected_edit(&serving, 1).unwrap();
        assert_eq!(p.recovery_attempts, 0);
        p.rejected_edit(&serving, 2).unwrap();
        assert_eq!(p.recovery_attempts, 1);
        assert_eq!(p.recovery_previews, 1);
        assert!((1..=NEIGHBOURS as u64).contains(&p.recovery_tested));
        assert_eq!(p.search, saved);
        assert_eq!(p.promoted, 0);
        let mut restored: Practice = serde_json::from_value(json!(p)).unwrap();
        assert!(restored.valid());
        let challenger = restored.preview.as_mut().unwrap();
        assert!(challenger.recovery);
        let t = restored.replay.front().unwrap();
        assert_eq!(t.winner(&serving), 0);
        assert_eq!(t.winner(&challenger.candidate), 1);
        for id in [2, 5, 7, 7] {
            assert_eq!(challenger.observe(id, t, &serving), None);
        }
        assert_eq!(challenger.cases.len(), 1);
        restored.stalled = RETRY_AFTER;
        restored.rejected_edit(&serving, 11).unwrap();
        assert_eq!(restored.recovery_attempts, 1);
        assert_eq!(restored.preview.unwrap().origin, 2);
    }

    #[test]
    fn one_lost_fact_or_an_extra_fragment_vetoes_recovery() {
        let serving = Brain::explorer();
        for failure in 0..3 {
            let mut p = stalled_search();
            let t = if failure == 0 {
                p.replay.back_mut()
            } else {
                p.replay.front_mut()
            }
            .unwrap();
            match failure {
                0 => t.grades[1].0 = 41,
                1 => t.grades = vec![(45, true), (58, false), (0, false)],
                _ => {
                    t.rows.swap(1, 2);
                    t.grades.swap(1, 2);
                }
            }
            p.rejected_edit(&serving, 11).unwrap();
            assert!(p.recovery_tested > 0);
            assert!(p.preview.is_none());
            assert_eq!(p.edits, 0);
        }
    }

    #[test]
    fn reversible_wording_needs_both_evidence_and_a_stable_subject() {
        let p = phrases();
        let lines = ["清晨小船靠了岸。", "同学们准备回家看望亲人。"];
        let variants = draft_set(&lines, &tokens("同学"), Some(&p));
        let rows = variants.iter().map(|d| d.row).collect::<Vec<_>>();
        let seed = Brain::storyteller();
        let i = seed.choose(Some(&Device::Cpu), &rows).unwrap().unwrap();
        let d = &variants[i];
        assert_eq!(d.kind, "reworded");
        assert_eq!(d.sources, 2);
        assert!(d.grounded().contains("准备") && !d.seen.contains("准备"));
        assert!(d.seen.contains("打算"));
        let mut weak = d.row;
        weak[7] = 0;
        assert!(seed.score(&weak) < seed.score(&d.row));
        weak[6] = 0;
        let mut supported = weak;
        supported[7] = d.row[7];
        assert_eq!(seed.score(&weak), seed.score(&supported));
        assert!(
            draft_set(&lines, &tokens("准备"), Some(&p))
                .iter()
                .all(|d| d.kind != "reworded")
        );
    }

    #[test]
    fn audit_distinguishes_recovered_details_from_literal_matches() {
        let mut reader = Reader::default();
        std::sync::Arc::get_mut(&mut reader.library).unwrap().words = phrases();
        let scene = [
            "清晨小船靠了岸。",
            "同学们准备回家看望亲人。",
            "大家准备回家。",
        ]
        .map(|s| Line::new(s).unwrap());
        let mut p = Practice::default();
        p.explore(&mut reader, &scene, 5, 0, &Device::Cpu).unwrap();
        assert_eq!(p.audit.can_rephrase, 1);
        assert_eq!(p.audit.chose_rephrase, 1);
        assert!(p.audit.literal_hits < p.audit.recovered_hits);
        assert_eq!(p.audit.recovered_hits, p.audit.available_hits);
        assert_eq!(p.audit.literal_matched, 0);
        assert_eq!(p.audit.matched, 1);
        assert!(p.replay.is_empty() && p.search.is_none());
        assert_eq!(p.practice.diagnosed, 0);
    }

    #[test]
    fn narration_changes_never_rewrite_even_split_dialogue() {
        let lines = ["「同学们准备回家。", "奶奶准备出门。」", "同学们准备上课。"];
        let drafts = draft_set(&lines, &Keys::new(), Some(&phrases()));
        assert!(
            drafts
                .iter()
                .any(|d| d.text == "「同学们准备回家。奶奶准备出门。」同学们打算上课。")
        );
        for d in drafts.iter().filter(|d| d.text.starts_with('「')) {
            assert!(d.text.starts_with("「同学们准备回家。奶奶准备出门。」"));
        }
    }

    #[test]
    fn old_replay_grades_retire_without_losing_learned_weights() {
        let mut p = Practice::default();
        let trained = Brain::explorer();
        p.search = Some(trained.clone());
        let mut frozen = Preview::new(trained.clone(), 1);
        frozen.cases.insert(2);
        p.preview = Some(frozen);
        p.replay.push_back(Trial {
            rows: vec![[0; 8]; 2],
            grades: vec![(1, false); 2],
        });
        let mut old = json!(p);
        old.as_object_mut().unwrap().remove("rubric");
        let mut p: Practice = serde_json::from_value(old).unwrap();
        assert!(p.valid());
        p.refresh_rubric();
        assert!(p.replay.is_empty());
        assert_eq!(p.search, Some(trained.clone()));
        let frozen = p.preview.unwrap();
        assert_eq!(frozen.candidate, trained);
        assert!(frozen.cases.is_empty());
    }

    #[test]
    fn a_late_regression_retires_the_speaker_but_not_the_explorer() {
        let seed = Brain::explorer();
        let mut changed = seed.clone();
        changed.edit(crate::Edit::Weight(0, 1, 1)).unwrap();
        let mut a = [0; 8];
        a[0] = 8;
        let mut b = [0; 8];
        b[1] = 32;
        let mut p = Practice {
            search: Some(changed.clone()),
            ..Default::default()
        };
        let mut r = Reader {
            storyteller: Some(changed.clone()),
            ..Default::default()
        };
        for _ in 0..WINDOW {
            p.replay.push_back(Trial {
                rows: vec![a, b, [0; 8]],
                grades: vec![(32, true), (40, true), (0, false)],
            });
        }
        p.monitor(&mut r, &seed);
        assert!(r.storyteller.is_some());
        p.replay.back_mut().unwrap().grades[1].1 = false;
        p.monitor(&mut r, &seed);
        assert!(r.storyteller.is_none());
        assert_eq!(p.search, Some(changed));
        assert_eq!(p.withdrawn, 1);
        p.monitor(&mut r, &seed);
        assert_eq!(p.withdrawn, 1);
    }
    #[test]
    fn one_quote_cannot_claim_a_second_event_through_overlap() {
        let lines = ["雨停以后小林回家了。", "雨停以后小林没有回家。"];
        let drafts = draft_set(&lines, &Keys::new(), None);
        assert!(drafts.iter().any(|d| d.sources == 2));
        for d in drafts {
            if lines.contains(&d.text.as_str()) {
                assert_eq!(d.sources, 1);
            }
        }
    }

    #[test]
    fn losing_to_a_third_option_supplies_a_counterexample() {
        let old = Brain::explorer();
        let mut next = old.clone();
        let mut a = [0; 8];
        a[0] = 8;
        let mut b = [0; 8];
        b[0] = 4;
        let mut word = [0; 8];
        word[1] = 32;
        next.prefer(a, b).unwrap();
        next.edit(crate::Edit::Weight(0, 1, 1)).unwrap();
        assert!(next.score(&a) > next.score(&b));
        let trial = Trial {
            rows: vec![a, b, word],
            grades: vec![(62, true), (8, false), (0, false)],
        };
        assert_eq!(trial.regression(&old, &next), Some((a, word)));
        assert!(trial.regression(&next, &old).is_none());
    }

    #[test]
    fn one_preview_per_edit_and_the_actual_origin_survives_queueing() {
        let mut p = Practice {
            search: Some(Brain::storyteller()),
            pending_origin: Some(11),
            ..Default::default()
        };
        p.begin_preview();
        p.pending_origin = Some(12);
        p.begin_preview();
        assert_eq!(p.preview.take().unwrap().origin, 11);
        let mut restored: Practice = serde_json::from_value(json!(p)).unwrap();
        restored.begin_preview();
        assert_eq!(restored.preview.take().unwrap().origin, 12);
        restored.begin_preview();
        assert!(restored.preview.is_none());
        assert!(restored.valid());
    }

    #[test]
    fn future_comparison_ignores_duplicates_origin_and_audit_and_survives_reload() {
        let old = Brain::explorer();
        let mut changed = old.clone();
        changed.edit(crate::Edit::Weight(0, 1, 1)).unwrap();
        let mut a = [0; 8];
        a[0] = 8;
        let mut b = [0; 8];
        b[1] = 32;
        let trial = Trial {
            rows: vec![a, b, [0; 8]],
            grades: vec![(8, false), (62, true), (0, false)],
        };
        assert_eq!(trial.winner(&old), 0);
        assert_eq!(trial.winner(&changed), 1);
        let mut p = Preview::new(changed.clone(), 1);
        let mut r = Preview::new(old.clone(), 1);
        for id in [1, 5, 10] {
            assert_eq!(p.observe(id, &trial, &old), None);
        }
        assert!(p.cases.is_empty());
        for i in 1..=WINDOW {
            let id = i as u64 * 5 + 1;
            let end = i == WINDOW;
            assert_eq!(p.observe(id, &trial, &old), end.then_some(true));
            assert_eq!(r.observe(id, &trial, &changed), end.then_some(false));
            if !end {
                assert_eq!(p.observe(id, &trial, &old), None);
                assert_eq!(p.cases.len(), i);
                assert!(p.valid());
                p = serde_json::from_value(json!(p)).unwrap();
            }
        }
        assert!(!p.valid());
    }

    #[test]
    fn held_out_endings_do_not_edit_or_enter_replay() {
        let groups = serde_json::from_str::<Vec<Vec<String>>>(include_str!(
            "../../../../../modelbook/knowledge/listening/retellings.json"
        ))
        .unwrap();
        let mut study = Study::default();
        study
            .set_scenes(&groups.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap();
        let old = json!(study.reader());
        for g in groups.iter().filter(|g| scene_id(g).is_multiple_of(5)) {
            study.relay(g, &Device::Cpu).unwrap()
        }
        assert_eq!(old, json!(study.reader()));
        assert_eq!(study.summary()["relay"]["stories"]["replay"], 0);
        for g in &groups {
            study.relay(g, &Device::Cpu).unwrap()
        }
        let state = serde_json::to_string(&study).unwrap();
        assert!(!state.contains("车篮") && !state.contains("青菜"));
        assert!(
            study.summary()["relay"]["stories"]["replay"]
                .as_u64()
                .unwrap()
                > 0
        );
        let restored: Study = serde_json::from_str(&state).unwrap();
        restored.validate().unwrap();
        assert_eq!(json!(study), json!(restored));
    }
}
