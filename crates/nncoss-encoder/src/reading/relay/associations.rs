//! Match a withheld observation to its neighbours, with unrelated speech as
//! competition. Only the numeric comparisons survive a change of library.
use super::{Brain, Device, Keys, Line, Reader, Row, count, keys, ratio};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{cmp::Reverse, collections::BTreeMap};

#[derive(Default)]
pub(super) struct Index {
    scenes: Vec<(u64, Keys)>,
    frequency: BTreeMap<String, usize>,
    pub(super) marked: BTreeMap<String, BTreeMap<u64, Keys>>,
}

impl Index {
    pub(super) fn learn(&mut self, id: u64, scene: &[Line]) {
        if self.scenes.iter().any(|(other, _)| *other == id) {
            return;
        }
        let parts = scene.iter().map(|s| keys(&s.words)).collect::<Vec<_>>();
        let all = parts.iter().flatten().cloned().collect::<Keys>();
        for term in &all {
            *self.frequency.entry(term.clone()).or_default() += 1;
        }
        // Apply the same missing-line transformation to alternatives so
        // their length alone cannot distinguish the positive example.
        let omit = (id % parts.len() as u64) as usize;
        self.scenes.push((
            id,
            parts
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != omit)
                .flat_map(|(_, p)| p.iter().cloned())
                .collect(),
        ));
        // An author can mark a noteworthy expression. Only the other lines
        // serve as evidence, never the definition or the quoted phrase itself.
        for (i, s) in scene.iter().enumerate() {
            let Some((_, rest)) = s.raw.split_once('“') else {
                continue;
            };
            let Some((term, _)) = rest.split_once('”') else {
                continue;
            };
            if !(2..=14).contains(&term.chars().count())
                || !term.chars().all(|c| c.is_alphanumeric() || c == ' ')
            {
                continue;
            }
            let Ok(parsed) = Line::new(term) else {
                continue;
            };
            let hidden = keys(&parsed.words);
            if hidden.is_empty() {
                continue;
            }
            let cues = parts
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != i)
                .flat_map(|(_, p)| p.difference(&hidden).cloned())
                .collect::<Keys>();
            if !cues.is_empty() {
                self.marked.entry(term.into()).or_default().insert(id, cues);
            }
        }
    }
    pub(super) fn finish(&mut self) {
        self.marked.retain(|_, sources| sources.len() >= 2);
    }
    pub(super) fn len(&self) -> usize {
        self.marked.len()
    }

    fn row(&self, cue: &Keys, sample: &Keys) -> Row {
        let hits = count(cue, sample);
        let rare = cue
            .intersection(sample)
            .map(|s| 32 / (self.frequency.get(s).copied().unwrap_or(0) + 1))
            .sum::<usize>();
        let chars = |set: &Keys| {
            set.iter()
                .flat_map(|k| k.chars())
                .filter(|c| !c.is_ascii())
                .collect::<std::collections::BTreeSet<_>>()
        };
        let a = chars(cue);
        let b = chars(sample);
        let shared = a.intersection(&b).count();
        [
            ratio(sample.len(), sample.len() + 16),
            ratio(hits, cue.len()),
            ratio(hits, sample.len()),
            rare.min(32),
            (hits * 6).min(32),
            ratio(shared, a.len()),
            ratio(shared, b.len()),
            ratio(hits * 2, sample.len() + cue.len()),
        ]
        .map(|x| x as i16)
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Results {
    trials: u64,
    clean: u64,
    identified: u64,
    cold: u64,
    no_overlap: u64,
    distracted: u64,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Practice {
    practice: Results,
    audit: Results,
    ambient_draws: u64,
    ambient_skipped: u64,
    edits: u64,
    structural: u64,
    repaired: u64,
    last_edit: Option<Value>,
}

fn margin(brain: &Brain, rows: &[Row]) -> i32 {
    brain.score(&rows[0]) - rows[1..].iter().map(|r| brain.score(r)).max().unwrap()
}
impl Practice {
    pub(super) fn practice(
        &mut self,
        reader: &mut Reader,
        sets: &[Keys],
        ambient: &[Vec<Line>],
        id: u64,
        t: u64,
        device: &Device,
    ) -> Result<(), String> {
        let idx = &reader.library.ideas;
        if idx.scenes.len() < 4 {
            return Ok(());
        }
        let n = sets.len();
        let hide = ((u128::from(t) * n as u128) >> 64) as usize;
        let cue = &sets[hide];
        let target = sets
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != hide)
            .flat_map(|(_, s)| s.iter().cloned())
            .collect::<Keys>();
        if target.is_empty() || cue.is_empty() {
            return Ok(());
        }
        let mut rows = vec![idx.row(cue, &target)];
        let start = (t.rotate_left(19) % idx.scenes.len() as u64) as usize;
        for (other, set) in idx.scenes.iter().cycle().skip(start).take(idx.scenes.len()) {
            if *other != id && !set.is_empty() && *set != target {
                rows.push(idx.row(cue, set));
                if rows.len() == 4 {
                    break;
                }
            }
        }
        if rows.len() < 2 {
            return Ok(());
        }
        let clean = rows.len();
        if !ambient.is_empty() {
            let cursor = self.ambient_draws.wrapping_add(self.ambient_skipped);
            let group = &ambient[(cursor % ambient.len() as u64) as usize];
            let babble = group.iter().flat_map(|s| keys(&s.words)).collect::<Keys>();
            if babble.is_empty() || babble == target {
                self.ambient_skipped += 1;
            } else {
                rows.push(idx.row(cue, &babble));
                self.ambient_draws += 1;
            }
        }
        // The positive is always row zero for bookkeeping. A tie is never a win.
        let cold = Brain::explorer();
        let old = reader.association.as_ref().unwrap_or(&cold);
        let picked = old.choose(Some(device), &rows)?;
        let gap = margin(old, &rows);
        let clean_gap = margin(old, &rows[..clean]);
        let audit = id.is_multiple_of(5);
        let stats = if audit {
            &mut self.audit
        } else {
            &mut self.practice
        };
        stats.trials += 1;
        stats.cold += u64::from(margin(&cold, &rows) > 0);
        stats.clean += u64::from(clean_gap > 0);
        stats.identified += u64::from(picked == Some(0) && gap > 0);
        stats.no_overlap += u64::from(rows[0][4] == 0);
        stats.distracted += u64::from(clean_gap > 0 && gap <= 0);
        if audit || gap >= 16 || rows[0][4] == 0 {
            return Ok(());
        }
        let rival = rows[1..].iter().max_by_key(|r| old.score(r)).unwrap();
        if *rival == rows[0] {
            return Ok(());
        }
        let mut next = old.clone();
        next.prefer(rows[0], *rival)?;
        if let Some(edit) = next.reflect()? {
            let after = margin(&next, &rows);
            if after <= gap || (clean_gap > 0 && margin(&next, &rows[..clean]) <= 0) {
                return Ok(());
            }
            self.edits += 1;
            self.structural += u64::from(next.width() != old.width());
            self.repaired += u64::from(gap <= 0 && after > 0);
            self.last_edit = Some(
                json!({"edit":edit,"width":[old.width(),next.width()],"gap":[gap,after],"ambient":clean<rows.len()}),
            );
            reader.association = Some(next);
        }
        Ok(())
    }
}

type Guess = (Vec<(String, Row)>, Value);
impl Reader {
    pub(in crate::reading) fn guess(
        &self,
        line: &Line,
        previous: Option<&String>,
        device: &Device,
    ) -> Result<Option<Guess>, String> {
        let Some(brain) = &self.association else {
            return Ok(None);
        };
        let idx = &self.library.ideas;
        let mut cue = keys(&line.words);
        if let Some(prev) = previous {
            cue.extend(keys(&Line::new(prev)?.words));
        }
        if cue.len() < 2 {
            return Ok(None);
        }
        // Count distinct cues, not repetitions of a single common fragment.
        // Grow the document-frequency ceiling slowly as whole books arrive.
        let ceiling = idx.scenes.len().max(4).ilog2() as usize;
        let mut candidates = vec![];
        for (term, sources) in &idx.marked {
            if line.raw.contains(term) || previous.is_some_and(|s| s.contains(term)) {
                continue;
            }
            let mut hits = Keys::new();
            let mut support = 0;
            let mut coherent = false;
            let mut best = None;
            for sample in sources.values() {
                let distinctive = cue
                    .intersection(sample)
                    .filter(|k| idx.frequency[*k] <= ceiling)
                    .cloned()
                    .collect::<Keys>();
                if distinctive.is_empty() {
                    continue;
                }
                coherent |= distinctive.len() >= 2;
                hits.extend(distinctive);
                support += 1;
                let row = idx.row(&cue, sample);
                if best.is_none_or(|r| brain.score(&row) > brain.score(&r)) {
                    best = Some(row)
                }
            }
            if let Some(row) = best
                && hits.len() >= 2
                && (coherent || support >= 3)
            {
                candidates.push((term.clone(), row, support, hits.len()));
            }
        }
        if candidates.is_empty() {
            return Ok(None);
        }
        candidates.sort_by_key(|(_, r, s, h)| Reverse((brain.score(r), *s, *h)));
        candidates.truncate(2);
        let rows = candidates.iter().map(|c| c.1).collect::<Vec<_>>();
        let Some(i) = brain.choose(Some(device), &rows)? else {
            return Ok(None);
        };
        candidates.swap(0, i);
        let details = json!({"mode":"association","sources":candidates.iter().map(|c|c.2).collect::<Vec<_>>(),"distinct":candidates.iter().map(|c|c.3).collect::<Vec<_>>()});
        Ok(Some((
            candidates.into_iter().map(|(s, r, _, _)| (s, r)).collect(),
            details,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::scene_id;
    use super::*;
    use crate::reading::{Exchange, Study};

    #[test]
    fn shared_fragments_cannot_preempt_a_contextual_question() {
        let scenes = serde_json::from_str::<Vec<Vec<String>>>(include_str!(
            "../../../../../modelbook/knowledge/listening/inner_life.json"
        ))
        .unwrap();
        let mut reader = Reader {
            association: Some(Brain::explorer()),
            ..Reader::default()
        };
        reader
            .set_scenes(&scenes.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap();
        let book = vec![vec![
            "我叫唐宁。".into(),
            "我叫什么名字？".into(),
            "你叫唐宁。".into(),
        ]];
        let mut empty = Exchange::new(reader.clone());
        let question = "我叫什么名字？";
        let missing = empty.hear(question, &book, &Device::Cpu).unwrap();
        assert!(
            missing.reply.is_none() && missing.question.is_none(),
            "{missing:?}"
        );
        let mut chat = Exchange::new(reader);
        chat.hear("我叫青禾。", &book, &Device::Cpu).unwrap();
        let t = chat.hear(question, &book, &Device::Cpu).unwrap();
        assert_eq!(t.reply.as_deref(), Some("你叫青禾。"), "{t:?}");
    }

    #[test]
    fn repeating_one_shared_phrase_does_not_supply_a_second_cue() {
        let mut reader = Reader {
            association: Some(Brain::explorer()),
            ..Default::default()
        };
        let examples = (0..16)
            .map(|i| {
                vec![
                    format!("风筝绕着第{i}座小楼。"),
                    format!("画册里的第{i}幅叫“飞鱼”。"),
                ]
            })
            .collect::<Vec<_>>();
        reader
            .set_scenes(&examples.iter().map(Vec::as_slice).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(reader.library.ideas.len(), 1);
        for prompt in ["我在广场上捡到一只风筝。", "那座小楼的风筝绕着什么？"]
        {
            let q = Line::new(prompt).unwrap();
            assert!(reader.guess(&q, None, &Device::Cpu).unwrap().is_none());
        }
    }

    #[test]
    fn motion_in_background_does_not_become_evidence() {
        let data = [
            include_str!("../../../../../modelbook/knowledge/listening/noticing.json"),
            include_str!("../../../../../modelbook/knowledge/listening/scenes.json"),
        ]
        .into_iter()
        .flat_map(|s| serde_json::from_str::<Vec<Vec<String>>>(s).unwrap())
        .collect::<Vec<_>>();
        let scenes = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut s = Study::default();
        s.set_scenes(&scenes).unwrap();
        let noise = ["柜台的抹茶拿铁好了吗？".into(), "在做了。".into()];
        s.set_ambient(&[&noise]).unwrap();
        let before = json!(s.reader());
        for group in scenes.iter().filter(|g| scene_id(g).is_multiple_of(5)) {
            s.relay(group, &Device::Cpu).unwrap()
        }
        assert_eq!(before, json!(s.reader()));
        for group in &scenes {
            s.relay(group, &Device::Cpu).unwrap()
        }
        let summary = &s.summary()["relay"]["association"];
        assert!(
            summary["ambient_draws"].as_u64().unwrap() >= data.len() as u64,
            "{summary}"
        );
        assert!(summary["edits"].as_u64().unwrap() > 0, "{summary}");
        let saved = serde_json::to_string(&s).unwrap();
        assert!(!saved.contains("抹茶") && !saved.contains("紧张"));
        let restored: Study = serde_json::from_str(&saved).unwrap();
        assert_eq!(restored.summary()["relay"]["association"]["ideas"], 0);
        let mut chat = Exchange::new(s.reader().clone());
        let prompt = "我盯着纸角，马上该我发言了。";
        let turn = chat.hear(prompt, &[], &Device::Cpu).unwrap();
        assert!(
            turn.reply.is_none() && turn.question.as_deref().is_some_and(|q| q.contains("紧张")),
            "{turn:?}"
        );
        assert_eq!(turn.expression.unwrap()["mode"], "association");
        assert_eq!(
            chat.hear("紧张。", &[], &Device::Cpu).unwrap().feedback,
            Some("matched")
        );
        let mut chat = Exchange::new(s.reader().clone());
        assert!(
            chat.hear("柜台的抹茶拿铁好了吗？", &[], &Device::Cpu)
                .unwrap()
                .expression
                .is_none()
        );
        let mut chat = Exchange::new(restored.reader().clone());
        assert!(
            chat.hear(prompt, &[], &Device::Cpu)
                .unwrap()
                .expression
                .is_none()
        );
    }
}
