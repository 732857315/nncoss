//! Ask about an association that the page does not state. Neither a
//! reader's question nor a generated phrase can be evidence for it.
use super::{Device, Keys, Reader, Thread, normal, tokens};
use crate::reading::Line;
use serde_json::{Value, json};
use std::collections::BTreeMap;

impl Thread {
    pub(super) fn hypothesis(
        &self,
        reader: &Reader,
        input: &str,
        group: &[String],
        device: &Device,
    ) -> Result<Option<(String, Value)>, String> {
        let labels = &reader.library.ideas.marked;
        if reader.association.is_none() || labels.len() < 2 {
            return Ok(None);
        }
        let blocked = tokens(input);
        let total = reader
            .novels
            .0
            .iter()
            .map(|v| v.groups.len())
            .sum::<usize>();
        let mut best = None;
        // A shared character can create several overlapping matches by
        // itself. Identify common characters from the independent scenes
        // instead of keeping a list of pronouns or emotion words.
        let mut frequency = BTreeMap::new();
        let mut contexts = 0;
        for sample in labels.values().flat_map(|samples| samples.values()) {
            let chars = sample
                .iter()
                .flat_map(|k| k.chars())
                .filter(|c| !c.is_ascii())
                .collect::<std::collections::BTreeSet<_>>();
            for c in chars {
                *frequency.entry(c).or_insert(0usize) += 1;
            }
            contexts += 1;
        }
        // Checking the whole group also excludes the middle of a quotation
        // split across lines, even if the selected window missed both marks.
        let body = group.concat();
        let narration = super::super::narration(&body);
        // Only a full sentence in the source and the selected reading can
        // supply evidence. Never attach the words of a speaker to a narrator.
        for (i, raw) in group.iter().enumerate() {
            if !raw.ends_with(['。', '.', '！', '!'])
                || raw.contains(['：', ':'])
                || !narration.iter().any(|span| span.contains(raw))
            {
                continue;
            }
            let sentence = normal(raw);
            if !self.excerpt.contains(&sentence) {
                continue;
            }
            let mut cues = tokens(&sentence);
            cues.retain(|s| {
                !blocked.contains(s)
                    && !self.topic.contains(s)
                    && s.chars()
                        .all(|c| frequency.get(&c).copied().unwrap_or(0) * 4 <= contexts)
                    && !reader.library.discussion.contains(s)
                    && reader
                        .novels
                        .0
                        .iter()
                        .map(|v| v.frequency(s))
                        .sum::<usize>()
                        <= total.div_ceil(100)
            });
            if cues.len() < 2 {
                continue;
            }
            let Ok(line) = Line::new(&sentence) else {
                continue;
            };
            let Some((proposals, _)) = reader.guess(&line, None, device)? else {
                continue;
            };
            for (term, _) in proposals {
                if self.compared.contains(&term)
                    || input.contains(&term)
                    || self.excerpt.contains(&term)
                    || self.read.contains(&term)
                {
                    continue;
                }
                let sources = &labels[&term];
                let mut hits = Keys::new();
                // No votes from ambiguous cues or from copies of one context.
                let mut contrast = 0;
                let mut unique = cues.clone();
                for (other, samples) in labels {
                    if other != &term {
                        contrast += samples.len();
                        unique.retain(|k| !samples.values().any(|s| s.contains(k)));
                    }
                }
                let mut support = BTreeMap::new();
                for (id, evidence) in sources {
                    if evidence.is_disjoint(&unique) || evidence.is_subset(&cues) {
                        continue;
                    }
                    hits.extend(evidence.intersection(&unique).cloned());
                    support.insert(evidence, id);
                }
                if support.len() < 2 || hits.len() < 2 {
                    continue;
                }
                let strength = (support.len(), hits.len());
                if best.as_ref().is_none_or(|(s, _)| strength > *s) {
                    let details = json!({"term":term,"sentence":i+1,"cues":hits,
                        "sources":support.len(),"contrast":contrast,
                        "source_ids":support.values().map(|id|format!("{id:016x}")).collect::<Vec<_>>()});
                    best = Some((strength, Some((term, details))));
                } else if let Some((score, choice)) = &mut best
                    && *score == strength
                    && choice.as_ref().is_some_and(|(word, _)| *word != term)
                {
                    *choice = None;
                }
            }
        }
        Ok(best.and_then(|(_, choice)| choice))
    }
}
