//! Recover an episode from partial cues. A pair competes with dropping either
//! source. Pair and single-source trials share the same numeric projection.
use super::{Brain, Device, Keys, Row, count, ratio};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Search {
    pub trials: u64,
    pub identified: u64,
    pub pairs: u64,
    pub held_out: u64,
    pub held_out_identified: u64,
    pub edits: u64,
    pub structural: u64,
    tried_weight: u64,
    tried_structure: u64,
    last_edit: Option<Value>,
}

fn rows(a: &Keys, b: &Keys, q: &Keys) -> [Row; 3] {
    let both = a.union(b).cloned().collect::<Keys>();
    let common = a.intersection(b).cloned().collect::<Keys>();
    let visible = count(q, &both);
    let matched = [count(a, q), count(b, q)];
    let row = |k: &Keys, is_pair: bool| {
        let hit = count(k, q);
        let gain = hit.saturating_sub(matched[0].max(matched[1]));
        let hints = count(k, &common);
        [
            if is_pair { 0 } else { 32 },
            ratio(hit, visible),
            ratio(hit, k.len()),
            ratio(gain, visible),
            ratio(hints, k.len()),
            (hit * 4).min(32),
            ratio(visible - hit, visible),
            ratio(hit.saturating_sub(count(q, &common)), visible),
        ]
        .map(|x| x as i16)
    };
    [row(a, false), row(b, false), row(&both, true)]
}

fn gap(brain: &Brain, rows: &[Row; 3], target: usize) -> i32 {
    let best_other = (0..3)
        .filter(|&i| i != target)
        .map(|i| brain.score(&rows[i]))
        .max()
        .unwrap();
    brain.score(&rows[target]) - best_other
}

impl Search {
    pub(super) fn explore(
        &mut self,
        focus: &mut Option<Brain>,
        sets: &[Keys],
        random: u64,
        audit: bool,
        device: &Device,
    ) -> Result<(), String> {
        let mut pairs = vec![];
        for (i, a) in sets.iter().enumerate() {
            for b in &sets[i + 1..] {
                if !a.is_subset(b) && !b.is_subset(a) && !a.is_disjoint(b) {
                    pairs.push((a, b));
                }
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        let (a, b) = pairs[(random as usize) % pairs.len()];
        let mode = (random.rotate_left(21) % 3) as usize;
        let mut cue = Keys::new();
        for (i, (left, right)) in [(a, b), (b, a)].into_iter().enumerate() {
            if mode != 2 && mode != i {
                continue;
            }
            // Expose a randomly chosen distinctive part, hide the bridge.
            let outside = left.difference(right).collect::<Vec<_>>();
            let start = (random.rotate_left(13 + i as u32) as usize) % outside.len();
            let n = 1 + (random.rotate_left(37 + 7 * i as u32) as usize) % outside.len().min(4);
            for offset in 0..n {
                cue.insert(outside[(start + offset) % outside.len()].clone());
            }
        }
        if random & 1 == 1 {
            cue.extend(a.intersection(b).take(2).cloned());
        }
        let rows = rows(a, b, &cue);
        let blank = Brain::explorer();
        let old = focus.as_ref().unwrap_or(&blank);
        let prediction = old.choose(Some(device), &rows)?.unwrap();
        if audit {
            self.held_out += 1;
            self.held_out_identified += u64::from(prediction == mode);
            return Ok(());
        }
        self.trials += 1;
        self.pairs += u64::from(mode == 2);
        self.identified += u64::from(prediction == mode);
        let baseline = gap(old, &rows, mode);
        if baseline >= 16 {
            return Ok(());
        }
        let mut base = old.clone();
        for i in 0..3 {
            if i != mode && rows[i] != rows[mode] {
                base.prefer(rows[mode], rows[i])?;
            }
        }
        // Try all local weight and topology moves. Keep the simplest winner
        // that improves separation without reversing any protected preference.
        let quality = |b: &Brain| (gap(b, &rows, mode).min(32), Reverse(b.width()));
        let mut best = quality(old);
        let mut choice = None;
        for edit in base.edits()? {
            if matches!(edit, crate::Edit::Weight(..)) {
                self.tried_weight += 1;
            } else {
                self.tried_structure += 1;
            }
            let mut next = base.clone();
            if next.edit(edit).is_err() {
                continue;
            }
            let candidate = quality(&next);
            if candidate > best {
                best = candidate;
                choice = Some((edit, next));
            }
        }
        if let Some((edit, next)) = choice {
            self.edits += 1;
            self.structural += u64::from(next.width() != old.width());
            self.last_edit = Some(json!({"edit":edit,"width":[old.width(),next.width()],
                "gap":[baseline,gap(&next,&rows,mode)],"target_events":if mode==2 {2} else {1}}));
            *focus = Some(next);
        } else {
            *focus = Some(base);
        }
        Ok(())
    }
}

pub(super) fn connects(
    brain: &Brain,
    a: &Keys,
    b: &Keys,
    q: &Keys,
    device: &Device,
) -> Result<bool, String> {
    let input = rows(a, b, q);
    Ok(brain.choose(Some(device), &input)? == Some(2) && gap(brain, &input, 2) > 0)
}
