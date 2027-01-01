//! A teacher-initialized speaker competes with naming an isolated cue.
//! A held-back line can adjudicate a proposal but never supplies its wording.
mod shelf;
pub(in crate::reading) use shelf::{Shelf, Thread};

use super::{Brain, Device, Keys, Line, Reader, Row, count, ratio, story_drafts};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

struct Draft {
    text: String,
    row: Row,
    seen: Keys,
    sources: usize,
    kind: &'static str,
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
    let mut candidates = story_drafts::variants(lines)
        .into_iter()
        .map(|t| (t, 0usize))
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
        for i in 0..candidates.len() {
            let text = &candidates[i].0;
            if text.contains(['“', '”', '「', '」', '『', '』', '"']) {
                continue;
            }
            if let Ok(s) = Line::new(text) {
                for (proposed, support) in lang.alternatives(&s).into_iter().take(3) {
                    if proposed.chars().count() <= 140
                        && !candidates.iter().any(|(t, _)| t == &proposed)
                    {
                        candidates.push((proposed, support));
                    }
                }
            }
        }
    }
    let mut result = vec![];
    for (text, support) in candidates {
        let k = tokens(&text);
        let seen = k.intersection(&all).cloned().collect::<Keys>();
        if seen.is_empty() {
            continue;
        }
        let len = text.chars().count();
        let sources = input
            .iter()
            .zip(&unique)
            .filter(|(set, own)| {
                !own.is_disjoint(&seen) && ratio(count(set, &seen), set.len()) >= 16
            })
            .count();
        let anchors = count(&cue, &seen);
        let retained = count(&all, &k);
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
            row,
            seen: k,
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
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(in crate::reading) struct Practice {
    practice: Outcomes,
    audit: Outcomes,
    edits: u64,
    structural: u64,
    repaired: u64,
    comparisons: u64,
    changed_choice: u64,
    last_edit: Option<Value>,
    rejected: u64,
}

impl Practice {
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
            row: [32, 32, 0, 0, 0, 0, 32, 0],
            seen: cue.clone(),
            sources: 0,
            kind: "word",
        });
        let rows = drafts.iter().map(|d| d.row).collect::<Vec<_>>();
        let seed = Brain::storyteller();
        let current = reader.storyteller.as_ref().unwrap_or(&seed);
        let winner = |b: &Brain| {
            (0..rows.len())
                .max_by_key(|&i| (b.score(&rows[i]), Reverse(i)))
                .unwrap()
        };
        let pick = current.choose(Some(device), &rows)?.unwrap();
        let audit = id.is_multiple_of(5);
        let stats = if audit {
            &mut self.audit
        } else {
            &mut self.practice
        };
        stats.trials += 1;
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
        let quality = |i: usize| {
            let d = &drafts[i];
            let n = count(&possible, &d.seen);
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
        stats.matched += u64::from(good(pick));
        stats.initial_matched += u64::from(good(winner(&seed)));
        if audit || quality(best) <= quality(pick) || rows[best] == rows[pick] {
            return Ok(());
        }
        let margin = |b: &Brain| b.score(&rows[best]) - b.score(&rows[pick]);
        let mut next = current.clone();
        next.prefer(rows[best], rows[pick])?;
        self.comparisons += 1;
        if let Some(edit) = next.reflect()? {
            let alternative = winner(&next);
            if margin(&next) > margin(current)
                && quality(alternative) >= quality(pick)
                && (!good(pick) || good(alternative))
            {
                self.edits += 1;
                self.changed_choice += u64::from(alternative != pick);
                self.structural += u64::from(next.width() != current.width());
                self.repaired += u64::from(!good(pick) && good(alternative));
                self.last_edit = Some(
                    json!({"edit":edit,"width":[current.width(),next.width()],"margin":[margin(current),margin(&next)],"details":[quality(pick).1,quality(alternative).1],"sources":[drafts[pick].sources,drafts[alternative].sources]}),
                );
                reader.storyteller = Some(next);
                return Ok(());
            }
        }
        self.rejected += 1;
        Ok(())
    }
}
