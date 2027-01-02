//! Conversation-local recurrent memory. Evicted statements are indexed once.
//! The index can propose evidence, but only the ordinary encoder can answer.
use super::{Line, utterances};
use pinyin::ToPinyin;
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    sync::Arc,
};

const ACTIVE: usize = 16;

#[derive(Default)]
pub(super) struct Memory {
    sentences: Vec<Arc<str>>,
    ids: HashMap<Arc<str>, usize>,
    postings: HashMap<u64, Vec<usize>>,
    // Repeating a fact updates its place in the timeline, not its weight.
    last_seen: Vec<u64>,
    position: u64,
}

// Keep form and sound in separate namespaces. Fingerprint collisions only
// propose additional lines for the encoder to check against the actual text.
fn cues(text: &str, mut emit: impl FnMut(u64, u32)) {
    let mut prev = None;
    let mut latin = 0u32;
    for c in text.chars().chain([' ']) {
        if c.is_ascii_alphanumeric() {
            latin = latin
                .wrapping_mul(131)
                .wrapping_add(c.to_ascii_lowercase() as u32);
            prev = None;
            continue;
        }
        if latin != 0 {
            emit((3 << 60) | latin as u64, 5);
            latin = 0;
        }
        if !c.is_alphanumeric() {
            prev = None;
            continue;
        }
        let phone = c.to_pinyin().map(|p| {
            p.with_tone_num_end()
                .bytes()
                .fold(0u32, |n, b| n.wrapping_mul(31).wrapping_add(b as u32))
                & 0x3fff_ffff
        });
        emit(c as u64, 1);
        if let Some((left, sound)) = prev {
            emit((1 << 60) | ((left as u64) << 21) | c as u64, 12);
            if let (Some(a), Some(b)) = (sound, phone) {
                emit((2 << 60) | ((a as u64) << 30) | b as u64, 3);
            }
        }
        prev = Some((c, phone));
    }
}

impl Memory {
    pub(super) fn retain(&mut self, recent: &mut Vec<String>, text: &str) {
        if recent.len() == ACTIVE {
            let old = recent.remove(0);
            self.position = self.position.saturating_add(1);
            if let Some(&id) = self.ids.get(old.as_str()) {
                self.last_seen[id] = self.position;
            } else {
                let id = self.sentences.len();
                cues(&old, |key, _| {
                    let list = self.postings.entry(key).or_default();
                    if list.last() != Some(&id) {
                        list.push(id);
                    }
                });
                let value: Arc<str> = old.into();
                self.ids.insert(value.clone(), id);
                self.sentences.push(value);
                self.last_seen.push(self.position);
            }
        }
        recent.push(text.into());
    }

    #[cfg(test)]
    pub(super) fn select(&self, recent: &[String], question: &str) -> Vec<String> {
        self.recall(
            recent,
            question,
            &[],
            &crate::Brain::default(),
            &nncoss_nn::Device::Cpu,
        )
        .unwrap()
        .0
    }

    /// A round retrieves evidence, never a generated answer. Keep direct
    /// anchors pinned while the same projection expands new literal links.
    pub(super) fn recall(
        &self,
        recent: &[String],
        question: &str,
        previous: &[String],
        brain: &crate::Brain,
        device: &nncoss_nn::Device,
    ) -> Result<(Vec<String>, usize, &'static str), String> {
        if self.sentences.is_empty() {
            return Ok((recent.to_vec(), 0, "recent"));
        }
        const ROUNDS: usize = 4;
        let n = self.sentences.len();
        // Recent occurrences shadow any archived copies, including on
        // follow-up. Temporary ids in the suffix preserve their order.
        let mut live = HashMap::new();
        for (i, line) in recent.iter().enumerate() {
            live.insert(line.as_str(), n + i);
        }
        let text = |id: usize| -> &str {
            if id < n {
                &self.sentences[id]
            } else {
                &recent[id - n]
            }
        };
        let time = |id: usize| {
            if id < n {
                (false, self.last_seen[id], id)
            } else {
                (true, 0, id)
            }
        };
        let mut pinned = Vec::new();
        for s in previous.iter().take(3) {
            if let Some(&id) = live.get(s.as_str()).or_else(|| self.ids.get(s.as_str()))
                && !pinned.contains(&id)
            {
                pinned.push(id);
            }
        }
        let mut terms = HashMap::new();
        cues(question, |key, w| {
            terms.insert(key, w);
        });
        let mut visited = HashSet::new();
        let mut direct = vec![];
        let mut rounds = 0;
        let mut stop = "limit";
        for depth in 0..ROUNDS {
            rounds += 1;
            visited.extend(terms.keys().copied());
            let mut scores = HashMap::<usize, u32>::new();
            for (&term, &w) in &terms {
                let Some(ids) = self.postings.get(&term) else {
                    continue;
                };
                if depth > 0 && ids.len() > 64 {
                    continue;
                }
                let weight = w * (1 + (n / ids.len()).ilog2());
                for &id in ids.iter().rev().take(256) {
                    if !live.contains_key(text(id)) {
                        *scores.entry(id).or_default() += weight;
                    }
                }
            }
            for &id in live.values() {
                let mut seen = HashSet::new();
                cues(text(id), |key, w| {
                    if terms.contains_key(&key) && seen.insert(key) {
                        let freq = self.postings.get(&key).map_or(0, Vec::len);
                        if depth == 0 || freq <= 64 {
                            *scores.entry(id).or_default() +=
                                w * (1 + ((n + 1) / (freq + 1)).ilog2());
                        }
                    }
                });
            }
            let mut ranked = scores
                .into_iter()
                .filter(|&(id, s)| s >= 3 && !pinned.contains(&id))
                .collect::<Vec<_>>();
            ranked.sort_unstable_by_key(|&(id, s)| Reverse((s, time(id))));
            // Bound the neural pass independently of posting-list size.
            // Association channels: size, query and sample coverage,
            // rarity, hit count, character overlap and symmetric coverage.
            ranked.truncate(32);
            let mut rows = vec![];
            let mut literal = HashSet::new();
            for &(id, score) in &ranked {
                let mut sample = HashSet::new();
                let mut hits = 0;
                let mut shared = 0;
                let mut chars = 0;
                cues(text(id), |key, w| {
                    if !sample.insert(key) {
                        return;
                    }
                    let hit = terms.contains_key(&key);
                    if w == 1 {
                        chars += 1;
                        shared += usize::from(hit);
                    }
                    if hit && w >= 5 {
                        literal.insert(id);
                        hits += 1;
                    }
                });
                let ratio = |x: usize, y: usize| (32 * x / y.max(1)).min(32) as i16;
                let len = sample.len();
                rows.push([
                    ratio(len, len + 16),
                    ratio(hits, terms.len()),
                    ratio(hits, len),
                    score.min(32) as i16,
                    (hits * 6).min(32) as i16,
                    ratio(shared, terms.len()),
                    ratio(shared, chars),
                    ratio(hits * 2, len + terms.len()),
                ]);
            }
            let projected = brain.run(device, &rows)?;
            let mut order = (0..ranked.len()).collect::<Vec<_>>();
            order.sort_by_key(|&k| Reverse(projected[k] as i32));
            let mut frontier = vec![];
            if depth == 0 {
                // Never displace the strongest lexical hits with a chain.
                direct.extend(ranked.iter().map(|&(id, _)| id));
                frontier.extend_from_slice(&pinned);
                pinned.extend(direct.iter().take(5).copied());
                frontier.extend(
                    order
                        .iter()
                        .map(|&k| ranked[k].0)
                        .filter(|id| pinned.contains(id) && literal.contains(id))
                        .take(3),
                );
            } else {
                for &k in &order {
                    let id = ranked[k].0;
                    if !literal.contains(&id) {
                        continue;
                    }
                    pinned.push(id);
                    frontier.push(id);
                    if frontier.len() == 2 || pinned.len() == ACTIVE / 2 {
                        break;
                    }
                }
            }
            if pinned.len() >= ACTIVE / 2 {
                stop = "capacity";
                break;
            }
            terms.clear();
            for id in frontier {
                cues(text(id), |key, w| {
                    if w >= 5 && !visited.contains(&key) {
                        terms.insert(key, w);
                    }
                });
            }
            if terms.is_empty() {
                stop = if pinned.is_empty() {
                    "no_hit"
                } else {
                    "stable"
                };
                break;
            }
        }
        for id in direct {
            if pinned.len() >= ACTIVE / 2 {
                break;
            }
            if !pinned.contains(&id) {
                pinned.push(id);
            }
        }
        if pinned.iter().all(|&id| id >= n) {
            return Ok((recent.to_vec(), rounds, stop));
        }
        for i in (0..recent.len()).rev() {
            if pinned.len() == ACTIVE {
                break;
            }
            let id = n + i;
            if live[text(id)] == id && !pinned.contains(&id) {
                pinned.push(id);
            }
        }
        pinned.sort_unstable_by_key(|&id| time(id));
        Ok((
            pinned.into_iter().map(|id| text(id).to_owned()).collect(),
            rounds,
            stop,
        ))
    }
}

// Preserve complete questions as questions. A long question must never turn
// its leading fragments into user-supplied statements.
pub(super) fn segments(text: &str) -> Result<Vec<(&str, bool)>, String> {
    if text
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\r' | '\n'))
    {
        return Err("输入含控制字符".into());
    }
    let mut parts = vec![];
    for (s, question) in text.lines().flat_map(utterances) {
        if question || s.starts_with("/ask ") {
            parts.push((s, true));
            continue;
        }
        let mut rest = s;
        while !rest.is_empty() {
            let end = rest.char_indices().nth(128).map_or(rest.len(), |(i, _)| i);
            let mut part = &rest[..end];
            if end < rest.len()
                && let Some((i, c)) = part.char_indices().rev().find(|&(i, c)| {
                    i >= end / 2 && (c.is_whitespace() || matches!(c, '，' | ',' | '；' | ';'))
                })
            {
                part = &rest[..i + c.len_utf8()];
            }
            rest = &rest[part.len()..];
            let part = part.trim();
            if part
                .chars()
                .any(|c| c.is_alphanumeric() || matches!(c, '+' | '#' | '_' | '-'))
            {
                parts.push((part, false));
            }
        }
    }
    if let Some((q, true)) = parts.last() {
        Line::new(q.strip_prefix("/ask ").unwrap_or(q).trim())?;
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading::{Exchange, Reader};
    use nncoss_nn::Device;

    #[test]
    fn recursive_recall_crosses_three_links_in_a_long_transcript() {
        let mut index = Memory::default();
        let mut recent = vec![];
        let facts = ["Coral Delta.", "Birch Coral.", "Amos Birch."];
        for fact in facts {
            index.retain(&mut recent, fact);
            for i in 0..2048 {
                index.retain(&mut recent, &format!("Noise{i}."));
            }
        }
        let (window, rounds, stop) = index
            .recall(
                &recent,
                "Amos?",
                &[],
                &crate::Brain::default(),
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(window[..3], facts);
        assert_eq!(window.len(), ACTIVE);
        assert_eq!(window.last(), recent.last());
        assert_eq!((rounds, stop), (4, "stable"));
    }

    #[test]
    fn projection_changes_the_branches_but_keeps_the_anchor() {
        let mut index = Memory::default();
        let mut recent = vec![];
        let anchor = "Amos Birch.";
        let short = "Birch Coral.";
        let long = "Birch Delta Maple Willow Lake.";
        for s in [anchor, short, "Birch Fern Oak.", long] {
            index.retain(&mut recent, s);
        }
        for _ in 0..ACTIVE {
            index.retain(&mut recent, "Rain.");
        }
        let window = |brain: &crate::Brain| {
            index
                .recall(&recent, "Amos?", &[], brain, &Device::Cpu)
                .unwrap()
                .0
        };
        let mut brain = crate::Brain::explorer();
        let broad = window(&brain);
        brain.edit(crate::Edit::Weight(0, 2, 16)).unwrap();
        let focused = window(&brain);
        assert_eq!(broad, [anchor, "Birch Fern Oak.", long, "Rain."]);
        assert_eq!(focused, [anchor, short, "Birch Fern Oak.", "Rain."]);
    }

    #[test]
    fn a_follow_up_can_restore_only_observed_premises() {
        let mut index = Memory::default();
        let mut recent = vec![];
        index.retain(&mut recent, "Violet Tulip.");
        for _ in 0..ACTIVE {
            index.retain(&mut recent, "Rain.");
        }
        let brain = crate::Brain::default();
        let (window, _, stop) = index
            .recall(
                &recent,
                "Why?",
                &["Tulip fiction.".into()],
                &brain,
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(window, recent);
        assert_eq!(stop, "no_hit");
        let (window, _, _) = index
            .recall(
                &recent,
                "Why?",
                &["Violet Tulip.".into(), "Tulip fiction.".into()],
                &brain,
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(window, ["Violet Tulip.", "Rain."]);
    }

    #[test]
    fn cycle_closes_without_repeating_or_dropping_recent_anchor() {
        let mut index = Memory::default();
        let mut recent = vec![];
        for s in ["Birch Coral.", "Coral Amos."] {
            index.retain(&mut recent, s);
        }
        index.retain(&mut recent, "Amos Birch.");
        for i in 1..ACTIVE {
            index.retain(&mut recent, &format!("Rain{i}."));
        }
        let (window, rounds, stop) = index
            .recall(
                &recent,
                "Birch?",
                &[],
                &crate::Brain::default(),
                &Device::Cpu,
            )
            .unwrap();
        assert_eq!(window[..3], ["Birch Coral.", "Coral Amos.", "Amos Birch."]);
        assert_eq!((rounds, stop), (2, "stable"));
    }

    #[test]
    fn revisiting_an_observation_updates_time_but_not_its_vote() {
        let mut index = Memory::default();
        let mut recent = vec![];
        for s in ["青禾在江边。", "青禾在桥上。", "青禾在江边。"] {
            index.retain(&mut recent, s);
        }
        for _ in 0..ACTIVE {
            index.retain(&mut recent, "太阳落山了。");
        }
        let v = index.select(&recent, "青禾在哪里？");
        assert_eq!(v, ["青禾在桥上。", "青禾在江边。", "太阳落山了。"]);
    }

    #[test]
    fn earlier_facts_and_recent_dialogue_survive_a_million_characters() {
        let filler = "那天午后院子里正在下小雨。".repeat(39_000);
        let input = format!("蓝信封是给舒言的。\r\n{filler}红信封是给小芮的。{filler}那封信给谁？");
        assert!(input.chars().count() > 1_000_000);
        let mut e = Exchange::new(Reader::default());
        let t = e.hear(&input, &[], &Device::Cpu).unwrap();
        assert_eq!(t.question.as_deref(), Some("蓝信封 / 红信封？"));
        assert_eq!(e.context.len(), ACTIVE);
        assert_eq!(e.memory.sentences.len(), 3);
        let selected = e.hear("红信封", &[], &Device::Cpu).unwrap();
        assert_eq!(selected.feedback, Some("selected"));
        assert_eq!(selected.question.as_deref(), Some("红信封是给小芮的？"));
        assert!(
            Exchange::new(Reader::default())
                .hear("那封信给谁？", &[], &Device::Cpu)
                .unwrap()
                .reply
                .is_none()
        );
    }

    #[test]
    fn form_sound_and_recent_evidence_are_fused_without_answering_from_a_question() {
        let mut e = Exchange::new(Reader::default());
        let text = format!(
            "西湖的船到了。\nAva carries pears.{}还有桃子吗？\n江上起了雾。",
            "今天没有下雪。".repeat(50)
        );
        e.hear(&text, &[], &Device::Cpu).unwrap();
        let v = e.memory.select(&e.context, "稀糊？");
        assert!(v.iter().any(|s| s.contains("西湖")));
        assert_eq!(v.last().unwrap(), "江上起了雾。");
        let v = e.memory.select(&e.context, "What does AVA carry?");
        assert!(v.iter().any(|s| s.contains("pears")));
        assert!(e.context.iter().chain(&v).all(|s| !s.contains("桃子")));
        let long = "青".repeat(4096);
        let lines = segments(&long).unwrap();
        assert_eq!(lines.len(), 32);
        assert!(lines.iter().all(|(s, q)| !q && Line::new(s).is_ok()));
    }
}
