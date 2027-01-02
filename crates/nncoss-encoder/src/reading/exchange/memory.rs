//! Conversation-local recurrent memory. Evicted statements are indexed once.
//! The index can propose evidence, but only the ordinary encoder can answer.
use super::{Line, utterances};
use pinyin::ToPinyin;
use std::{collections::HashMap, sync::Arc};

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

    pub(super) fn select(&self, recent: &[String], question: &str) -> Vec<String> {
        if self.sentences.is_empty() {
            return recent.to_vec();
        }
        let mut weights = HashMap::new();
        cues(question, |term, w| {
            weights.insert(term, w);
        });
        let mut scores = HashMap::<usize, u32>::new();
        for (&term, &w) in &weights {
            let Some(ids) = self.postings.get(&term) else {
                continue;
            };
            let score = w * (1 + (self.sentences.len() / ids.len()).ilog2());
            for &id in ids.iter().rev().take(256) {
                *scores.entry(id).or_default() += score;
            }
        }
        let mut ranked = scores
            .into_iter()
            .filter(|&(_, s)| s >= 3)
            .collect::<Vec<_>>();
        ranked.sort_unstable_by_key(|&(id, s)| std::cmp::Reverse((s, self.last_seen[id], id)));
        // Retrieve a second premise through a shared entity/event, including
        // when the most relevant premise is still in short-term memory.
        // Do not propagate homophones or common single-character matches.
        let mut bridges = HashMap::new();
        let mut expand = |s: &str| {
            cues(s, |term, w| {
                if w >= 5 && !weights.contains_key(&term) {
                    bridges.insert(term, w);
                }
            })
        };
        for &(id, score) in ranked.iter().take(2) {
            if score >= 5 {
                expand(&self.sentences[id]);
            }
        }
        for s in recent {
            let mut matches = false;
            cues(s, |key, w| matches |= w >= 5 && weights.contains_key(&key));
            if matches {
                expand(s);
            }
        }
        let mut via = HashMap::<usize, u32>::new();
        for (key, weight) in bridges {
            if let Some(ids) = self.postings.get(&key).filter(|v| v.len() <= 64) {
                for &id in ids {
                    *via.entry(id).or_default() +=
                        weight * (1 + (self.sentences.len() / ids.len()).ilog2());
                }
            }
        }
        let mut linked = via.into_iter().collect::<Vec<_>>();
        linked.sort_unstable_by_key(|&(id, s)| std::cmp::Reverse((s, self.last_seen[id], id)));
        let mut lines = Vec::with_capacity(ACTIVE);
        for &(id, _) in ranked.iter().take(5).chain(&linked).chain(&ranked) {
            let s = self.sentences[id].as_ref();
            if !lines.contains(&id) && !recent.iter().any(|t| t == s) {
                lines.push(id);
                if lines.len() == ACTIVE / 2 {
                    break;
                }
            }
        }
        // Preserve chronology of the premises. With no useful hits keep
        // the exact old fast path, including repetitions in short exchanges.
        if lines.is_empty() {
            return recent.to_vec();
        }
        lines.sort_unstable_by_key(|&id| self.last_seen[id]);
        let mut window = lines
            .into_iter()
            .map(|i| self.sentences[i].to_string())
            .collect::<Vec<_>>();
        let n = window.len();
        for s in recent.iter().rev() {
            if window.len() == ACTIVE {
                break;
            }
            if !window.contains(s) {
                window.push(s.clone());
            }
        }
        window[n..].reverse();
        window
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
