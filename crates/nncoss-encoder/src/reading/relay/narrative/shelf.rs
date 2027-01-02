//! A conversation-local cursor over externally held reading. Neither the
//! cursor nor the index nor any text is part of a saved numerical network.
use super::super::scene_id;
use super::{Brain, Device, Draft, Keys, Reader, draft_set, tokens};
use crate::reading::Turn;
use serde_json::json;
use std::{cmp::Reverse, collections::BTreeMap, sync::Arc};

mod hypothesis;

#[derive(Default, Clone)]
pub(in crate::reading) struct Shelf(Vec<Volume>);
#[derive(Default, Clone)]
struct Volume {
    title: String,
    author: String,
    groups: Vec<Vec<String>>,
    terms: BTreeMap<String, Vec<usize>>,
    positions: Vec<usize>,
    total: usize,
}

#[derive(Default)]
pub(in crate::reading) struct Thread {
    book: Option<usize>,
    scene: usize,
    topic: Keys,
    visited: Vec<usize>,
    previous: Keys,
    excerpt: String,
    read: Keys,
    compared: Keys,
}

// Only public listening material can offer a second point of view. The two
// contexts remain distinct. A question about them is not a new plot fact.
#[derive(Default)]
pub(in crate::reading::relay) struct Perspectives(BTreeMap<String, BTreeMap<u64, String>>);

impl Perspectives {
    pub(in crate::reading::relay) fn observe(&mut self, id: u64, lines: &[String]) {
        for line in lines {
            let Some((_, s)) = line.split_once('“') else {
                continue;
            };
            let Some((term, _)) = s.split_once('”') else {
                continue;
            };
            if !(2..=14).contains(&term.chars().count())
                || !term.chars().all(char::is_alphanumeric)
                || line.chars().count() > 44
                || !line.ends_with('。')
            {
                continue;
            }
            let variants = self.0.entry(term.to_owned()).or_default();
            if variants.len() < 16 {
                variants
                    .entry(id)
                    .or_insert_with(|| line.replace(['“', '”'], ""));
            }
        }
    }

    fn compare(
        &self,
        reader: &Reader,
        sentences: &[&str],
        used: &Keys,
    ) -> Option<(String, String)> {
        let mut best = None;
        for (term, contexts) in &self.0 {
            if used.contains(term) || !reader.library.ideas.marked.contains_key(term) {
                continue;
            }
            for &sentence in sentences {
                if !sentence.contains(term)
                    || !sentence.ends_with('。')
                    || sentence.contains(['“', '”', '「', '」', '『', '』', '"', '：'])
                    || !(8..=44).contains(&sentence.chars().count())
                {
                    continue;
                }
                let a = tokens(&normal(&sentence.replace(term, " ")));
                for other in contexts.values() {
                    let b = tokens(&normal(&other.replace(term, " ")));
                    let shared = a.intersection(&b).count();
                    // The marked phrase by itself cannot justify the analogy.
                    // Require another point of contact and distinct details on both sides.
                    if shared == 0 || shared + 2 >= a.len().min(b.len()) {
                        continue;
                    }
                    let score = shared * 1024 / (a.len() + b.len());
                    if best.as_ref().is_none_or(|(s, _, _)| score > *s) {
                        let question = format!(
                            "“{}” ↔ “{}”？",
                            sentence.trim_end_matches('。'),
                            other.trim_end_matches('。')
                        );
                        best = Some((score, term.clone(), question));
                    }
                }
            }
        }
        best.map(|(_, term, q)| (term, q))
    }
}

fn normal(s: &str) -> String {
    s.replace('著', "着").to_ascii_lowercase()
}

impl Reader {
    /// Add the next contiguous part of a local work. Holdouts are never searchable.
    pub fn index_novel(
        &mut self,
        title: &str,
        author: &str,
        groups: &[&[String]],
    ) -> Result<(), String> {
        let title = normal(title.trim());
        if title.is_empty()
            || title.len() > 256
            || author.len() > 256
            || title.chars().chain(author.chars()).any(char::is_control)
            || groups.iter().any(|lines| {
                !(2..=8).contains(&lines.len())
                    || lines.iter().any(|s| {
                        s.trim().is_empty()
                            || s.trim_start().starts_with('/')
                            || s.len() > 1024
                            || s.chars().any(char::is_control)
                    })
            })
        {
            return Err("无效的小说书目或片段".into());
        }
        let shelf = &mut Arc::make_mut(&mut self.novels).0;
        if shelf.last().is_none_or(|v| v.title != title) {
            if shelf.iter().any(|v| v.title == title) {
                return Err("同书各批需要连续".into());
            }
            shelf.push(Volume {
                title,
                author: author.into(),
                ..Default::default()
            });
        }
        let volume = shelf.last_mut().unwrap();
        if volume.author != author {
            return Err("作者不一致".into());
        }
        for lines in groups {
            volume.total += 1;
            if scene_id(lines).is_multiple_of(5) {
                continue;
            }
            let terms = lines
                .iter()
                .flat_map(|s| tokens(&normal(s)))
                .collect::<Keys>();
            let n = volume.groups.len();
            for term in terms {
                volume.terms.entry(term).or_default().push(n);
            }
            volume.groups.push(lines.to_vec());
            volume.positions.push(volume.total);
        }
        Ok(())
    }
}

impl Shelf {
    // A lone bigram that occurs throughout the collection is a poor reason
    // to discard every other reading. It can still help rank the shortlist.
    fn widespread(&self, term: &str) -> bool {
        let mut count = 0;
        for v in self.0.iter().filter(|v| !v.groups.is_empty()) {
            if v.frequency(term) == 0 {
                return false;
            }
            count += 1;
        }
        count > 1
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::reading) fn titles(&self) -> Vec<String> {
        self.0
            .iter()
            .filter(|v| !v.groups.is_empty())
            .map(|v| v.title.clone())
            .collect()
    }

    fn identify(&self, input: &str, old: Option<usize>) -> Option<(usize, bool, Keys)> {
        let cited = input
            .split_once('《')
            .and_then(|(_, s)| s.split_once('》'))
            .map(|(title, _)| title);
        let explicit = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, v)| {
                cited.map_or_else(
                    || {
                        (v.title.chars().count() >= 3 && input.contains(&v.title))
                            || (!v.author.is_empty() && input.contains(&v.author))
                    },
                    |s| s == v.title,
                )
            })
            .collect::<Vec<_>>();
        if cited.is_some() && explicit.len() != 1 || explicit.len() > 1 {
            return None;
        }
        let terms = tokens(input);
        let mut ranking = vec![];
        for (b, v) in self.0.iter().enumerate() {
            if !explicit.is_empty() && explicit[0].0 != b {
                continue;
            }
            let mut cues = Keys::new();
            let mut support = 0;
            for key in &terms {
                let Some(rows) = v.terms.get(key) else {
                    continue;
                };
                let n = rows.len();
                let elsewhere = self
                    .0
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != b)
                    .filter_map(|(_, other)| other.terms.get(key))
                    .map(Vec::len)
                    .sum::<usize>();
                // Recurrence across *other* books is negative evidence for a name.
                if n >= 2 && (elsewhere <= 1 || n >= elsewhere * 2) {
                    cues.insert(key.clone());
                    support += n.min(128) * 8 / (elsewhere + 1);
                }
            }
            ranking.push((support, b, cues));
        }
        ranking.sort_by_key(|(s, _, _)| Reverse(*s));
        let unique = ranking.first().is_some_and(|(s, _, _)| {
            *s >= 48 && ranking.get(1).is_none_or(|other| *s > other.0 * 2)
        });
        let distinctive = unique
            && ranking[0].2.iter().any(|k| {
                self.0[ranking[0].1].terms[k].len() >= 6
                    && self.0.iter().filter(|v| v.terms.contains_key(k)).count() == 1
            });
        let b = if !explicit.is_empty() || (old.is_none() && distinctive) {
            ranking.first()?.1
        } else {
            old?
        };
        let (_, _, cues) = ranking.into_iter().find(|(_, i, _)| *i == b)?;
        Some((b, !explicit.is_empty(), cues))
    }
}

impl Volume {
    fn frequency(&self, t: &str) -> usize {
        self.terms.get(t).map_or(0, Vec::len)
    }

    // A new cue deserves a search far from the previous paragraph when
    // it repeatedly accompanies the previous subject above its base rate.
    fn associated(&self, cue: &str, topic: &Keys) -> bool {
        let Some(rows) = self.terms.get(cue) else {
            return false;
        };
        topic.iter().filter_map(|t| self.terms.get(t)).any(|ids| {
            let shared = rows.iter().filter(|i| ids.binary_search(i).is_ok()).count();
            shared >= 2
                && (shared as u64) * self.groups.len() as u64
                    > 2 * rows.len() as u64 * ids.len() as u64
        })
    }
}

// A reversible substring swap may still split a word. Require every new
// boundary to be attested in another context in this external collection.
fn witnessed(shelf: &Shelf, rendered: &str, original: &Keys) -> bool {
    tokens(&normal(rendered))
        .difference(original)
        .all(|term| shelf.0.iter().map(|v| v.frequency(term)).sum::<usize>() >= 2)
}

// Independent bigrams can be present in completely different words. Where
// a three-character boundary recurs in the source language, check for at
// least one intact occurrence of the new boundary in a visible passage.
fn fits_context(shelf: &Shelf, original: &str, rendered: &str) -> bool {
    let a = normal(original).chars().collect::<Vec<_>>();
    let b = rendered.chars().collect::<Vec<_>>();
    let left = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let right = a[left..]
        .iter()
        .rev()
        .zip(b[left..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let occurs = |s: &[char], need: usize| {
        let fragment = s.iter().collect::<String>();
        let pairs = tokens(&fragment);
        let mut hits = 0;
        for v in &shelf.0 {
            let Some(key) = pairs.iter().min_by_key(|key| v.frequency(key)) else {
                continue;
            };
            let Some(ids) = v.terms.get(key) else {
                continue;
            };
            for &id in ids {
                if v.groups[id]
                    .iter()
                    .any(|line| normal(line).contains(&fragment))
                {
                    hits += 1;
                    if hits >= need {
                        return true;
                    }
                }
            }
        }
        false
    };
    let compatible = |old: &[char], new: &[char]| {
        new.iter().any(|c| c.is_ascii() || !c.is_alphanumeric())
            || occurs(new, 1)
            || !occurs(old, 2)
    };
    if a.len().min(b.len()) < left + right + 2 {
        return true;
    }
    let (i, j) = (a.len() - right, b.len() - right);
    (left == 0 || compatible(&a[left - 1..left + 2], &b[left - 1..left + 2]))
        && (right == 0 || compatible(&a[i - 2..=i], &b[j - 2..=j]))
}

// A network that prefers a shorter telling can otherwise drop the only
// piece of evidence for the question. Preserve incomparable readings:
// discard only a strict subset of another candidate's query evidence.
fn preserve_evidence<T>(choices: &mut Vec<(T, Keys)>) {
    let mut frontier: Vec<&Keys> = Vec::new();
    for (_, evidence) in choices.iter() {
        if frontier.iter().any(|other| evidence.is_subset(other)) {
            continue;
        }
        frontier.retain(|other| !other.is_subset(evidence));
        frontier.push(evidence);
    }
    let keep = choices
        .iter()
        .map(|(_, e)| frontier.contains(&e))
        .collect::<Vec<_>>();
    let mut mask = keep.into_iter();
    choices.retain(|_| mask.next().unwrap());
}

type Passage = ((usize, Draft, bool), Keys);

// Different scenes, facts and levels of specificity are never competing
// continuations. The first path is also the fallback for unseen symbols.
fn same_passage(choices: &[Passage], selected: usize) -> Vec<usize> {
    let ((group, draft, reread), evidence) = &choices[selected];
    let source = draft.before.as_ref().unwrap_or(&draft.text);
    let mut indices = vec![selected];
    for (i, ((g, other, r), e)) in choices.iter().enumerate() {
        if g == group
            && r == reread
            && e == evidence
            && other.sources == draft.sources
            && other.before.as_ref().unwrap_or(&other.text) == source
            && indices.iter().all(|&j| choices[j].0.1.text != other.text)
        {
            indices.push(i);
        }
    }
    indices
}

// A character shared with the end of a name is not independent evidence.
// Mask all mentions together so overlapping bigrams in a name do not leave
// an accidental match at either edge.
fn without_topic(input: &str, topic: &Keys) -> String {
    let mut masked = input.as_bytes().to_vec();
    for word in topic {
        for (i, s) in input.match_indices(word) {
            masked[i..i + s.len()].fill(b' ');
        }
    }
    String::from_utf8(masked).unwrap()
}

fn residual(masked: &str, discussion: &Keys) -> Keys {
    tokens(masked).difference(discussion).cloned().collect()
}

// Match a phrase, not two scattered characters. A follow-up may ask about
// a smaller part of an earlier excerpt. At least one of the overlapping
// bigrams must be independent of the discussion prompts.
fn echoed_phrases(masked: &str, extra: &Keys, excerpt: &str) -> Keys {
    let mut phrases = Keys::new();
    for word in masked.split(|c: char| !c.is_alphanumeric()) {
        if word.is_ascii() {
            if extra.contains(word)
                && excerpt
                    .split(|c: char| !c.is_alphanumeric())
                    .any(|s| s == word)
            {
                phrases.insert(word.to_owned());
            }
            continue;
        }
        for window in word.chars().collect::<Vec<_>>().windows(3) {
            let phrase = window.iter().collect::<String>();
            if excerpt.contains(&phrase) && !tokens(&phrase).is_disjoint(extra) {
                phrases.insert(phrase);
            }
        }
    }
    phrases
}

impl Thread {
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::reading) fn active(&self) -> bool {
        self.book.is_some()
    }

    pub(in crate::reading) fn discuss(
        &mut self,
        reader: &Reader,
        text: &str,
        device: &Device,
        grounded: bool,
    ) -> Result<Option<Turn>, String> {
        if reader.novels.0.is_empty() || text.len() > 2048 {
            return Ok(None);
        }
        let input = normal(text);
        let shelf = &reader.novels;
        let Some((b, explicit, cues)) = shelf.identify(&input, self.book) else {
            *self = Self::default();
            return Ok(None);
        };
        // A distinctive word can occur in an unrelated statement. Never
        // discard a supplied premise or an active explanation on its own.
        if grounded && !explicit {
            *self = Self::default();
            return Ok(None);
        }
        let same = self.book == Some(b);
        let v = &shelf.0[b];
        if !same {
            *self = Self::default()
        }
        let content = input.replace(&v.title, " ");
        let terms = tokens(&content);
        let echo = terms.intersection(&reader.library.discussion).count();
        let total = shelf.0.iter().map(|v| v.groups.len()).sum::<usize>();
        let mut focus = Keys::new();
        let mut detail = Keys::new();
        for t in &terms {
            let n = v.frequency(t);
            if n == 0 || reader.library.discussion.contains(t) {
                continue;
            }
            let global = shelf.0.iter().map(|x| x.frequency(t)).sum::<usize>();
            let localised = n * total > global * v.groups.len() * 2;
            if cues.contains(t) && (n >= 4 || global == n) {
                focus.insert(t.clone());
            } else if localised || reader.library.ideas.marked.contains_key(t) {
                detail.insert(t.clone());
            }
        }
        let named = focus.iter().any(|k| v.frequency(k) >= 6);
        let overlap = terms.intersection(&self.previous).count();
        let referred = if same {
            echo >= 2 || named || !detail.is_empty() || overlap >= 2 || (echo > 0 && overlap > 0)
        } else {
            named && (echo > 0 || focus.len() >= 2)
        };
        if !(explicit || referred) {
            *self = Self::default();
            return Ok(None);
        }
        let mut topic = focus.union(&detail).cloned().collect::<Keys>();
        let resume = same && !explicit;
        let new_cue = |k: &String| !self.topic.contains(k) && !self.read.contains(k);
        let linked = detail
            .iter()
            .filter(|k| new_cue(k) && v.associated(k, &self.topic))
            .count();
        let revisit = resume
            && !focus.iter().any(new_cue)
            && linked < 2
            && !detail
                .iter()
                .any(|k| new_cue(k) && reader.library.ideas.marked.contains_key(k));
        if resume {
            topic.extend(self.topic.iter().cloned());
        }
        // Shortlist by actual query overlap. Keep authorial language,
        // sentiment and paraphrase status out of the retrieval score.
        let mut shortlist = BTreeMap::<usize, usize>::new();
        for key in &topic {
            if let Some(documents) = v.terms.get(key) {
                for id in documents {
                    let strength = if focus.contains(key) || detail.contains(key) {
                        2
                    } else {
                        1
                    };
                    *shortlist.entry(*id).or_default() += strength;
                }
            }
        }
        if topic.is_empty() {
            shortlist.extend((0..v.groups.len()).map(|i| (i, 0)));
        }
        if revisit {
            for i in self.scene.saturating_sub(3)..=(self.scene + 3).min(v.groups.len() - 1) {
                shortlist.entry(i).or_default();
            }
        }
        let masked = without_topic(&content, &topic);
        let discussion = &reader.library.discussion;
        let extra = residual(&masked, discussion);
        let phrases = if resume {
            // A detail in the new question can itself be the phrase to revisit.
            // Only mask the original subject here.
            let prompt = without_topic(&content, &self.topic);
            echoed_phrases(&prompt, &residual(&prompt, discussion), &self.excerpt)
        } else {
            Keys::new()
        };
        let distinct = extra
            .iter()
            .filter(|t| !shelf.widespread(t))
            .cloned()
            .collect::<Keys>();
        let mut ranked = shortlist
            .into_iter()
            .filter(|(i, _)| !self.visited.contains(i) || (resume && *i == self.scene))
            .filter(|(i, _)| !revisit || v.positions[*i].abs_diff(v.positions[self.scene]) <= 3)
            .map(|(i, score)| {
                let distance = if resume {
                    v.positions[i]
                        .checked_sub(v.positions[self.scene])
                        .unwrap_or(usize::MAX)
                } else {
                    0
                };
                let contexts = &v.groups[i];
                let continuity = if resume {
                    contexts
                        .iter()
                        .flat_map(|s| tokens(s))
                        .filter(|s| self.previous.contains(s) && !discussion.contains(s))
                        .collect::<Keys>()
                        .len()
                } else {
                    0
                };
                let relevant = extra
                    .iter()
                    .filter(|t| {
                        v.terms
                            .get(*t)
                            .is_some_and(|ids| ids.binary_search(&i).is_ok())
                    })
                    .count();
                (
                    Reverse(score),
                    Reverse(resume && distance <= 3),
                    Reverse(continuity),
                    Reverse(relevant),
                    i,
                )
            })
            .collect::<Vec<_>>();
        ranked.sort_unstable();
        let seed = Brain::storyteller();
        let net = reader.storyteller.as_ref().unwrap_or(&seed);
        let mut choices = vec![];
        let mut coverage = None;
        let (mut generated, mut attested) = (0usize, 0usize);
        for (_, _, _, _, i) in ranked.into_iter().take(12) {
            let group = &v.groups[i];
            let n = group.len().min(4);
            for span in group.windows(n) {
                let input = span.iter().map(String::as_str).collect::<Vec<_>>();
                let original = input.iter().flat_map(|s| tokens(&normal(s))).collect();
                for draft in draft_set(&input, &topic, Some(&reader.library.words)) {
                    generated += usize::from(draft.kind == "reworded");
                    let len = draft.text.chars().count();
                    if !(10..=100).contains(&len)
                        || draft.sources == 0
                        || !draft
                            .text
                            .ends_with(['。', '！', '？', '”', '」', '』', '!', '?', '.'])
                        || draft.text.starts_with(['，', '：', '；', '…', '/'])
                        || draft.text.contains('�')
                        || draft.text.contains("**")
                        || text.contains(&draft.text)
                    {
                        continue;
                    }
                    let rendered = normal(&draft.text);
                    let carried = topic.iter().filter(|t| rendered.contains(*t)).count();
                    let local = resume && self.scene == i;
                    let connected = if resume {
                        self.previous
                            .intersection(&draft.seen)
                            .filter(|k| !discussion.contains(*k))
                            .take(3)
                            .count()
                    } else {
                        0
                    };
                    let continuation = local || (revisit && connected >= 2);
                    if !topic.is_empty() && carried == 0 && !continuation {
                        continue;
                    }
                    let matches = if local
                        && draft.kind == "excerpt"
                        && rendered.len() < self.excerpt.len()
                        && self.excerpt.contains(&rendered)
                    {
                        phrases.iter().filter(|s| rendered.contains(*s)).count()
                    } else {
                        0
                    };
                    // With equal evidence prefer the smallest complete passage
                    // that explains where the detail occurred.
                    let refocus = (matches > 0).then_some((matches, Reverse(len)));
                    if local
                        && refocus.is_none()
                        && draft.seen.intersection(&self.read).count() * 2 >= draft.seen.len()
                    {
                        continue;
                    }
                    if draft.kind == "reworded" {
                        if !witnessed(shelf, &rendered, &original)
                            || !draft
                                .before
                                .as_deref()
                                .is_some_and(|raw| fits_context(shelf, raw, &rendered))
                        {
                            continue;
                        }
                        attested += 1;
                    }
                    let direct = focus.iter().filter(|t| rendered.contains(*t)).count();
                    let added = detail.iter().filter(|t| rendered.contains(*t)).count();
                    let relevance = (
                        direct + added,
                        refocus,
                        revisit && local,
                        carried,
                        connected,
                    );
                    if coverage.is_some_and(|best| relevance < best) {
                        continue;
                    }
                    if coverage.is_none_or(|best| relevance > best) {
                        choices.clear();
                        coverage = Some(relevance)
                    }
                    let evidence = distinct
                        .union(&topic)
                        .chain(phrases.iter())
                        .filter(|t| rendered.contains(*t))
                        .cloned()
                        .collect();
                    choices.push(((i, draft, refocus.is_some()), evidence));
                }
            }
        }
        if choices.is_empty() {
            return Ok(None);
        }
        let before = choices.len();
        let ranked = choices
            .iter()
            .filter(|((_, d, _), _)| d.kind == "reworded")
            .count();
        preserve_evidence(&mut choices);
        let retained = choices
            .iter()
            .filter(|((_, d, _), _)| d.kind == "reworded")
            .count();
        let rows = choices
            .iter()
            .map(|((_, d, _), _)| d.row)
            .collect::<Vec<_>>();
        let selected = net.choose(Some(device), &rows)?.unwrap();
        // The semantic pass may break close ties only between readings
        // that retain all the same query evidence. Wording comes later.
        let mut review = None;
        let mut finalists = vec![selected];
        let top = net.score(&rows[selected]);
        let mut order = (0..rows.len())
            .filter(|&k| {
                k != selected
                    && choices[k].1 == choices[selected].1
                    && net.score(&rows[k]) >= top - 8
            })
            .collect::<Vec<_>>();
        order.sort_by_key(|&i| Reverse(net.score(&rows[i])));
        let base = |i: usize| {
            let d = &choices[i].0.1;
            d.before.as_deref().unwrap_or(&d.text)
        };
        for i in order {
            if finalists.iter().all(|&k| base(k) != base(i)) {
                finalists.push(i);
            }
            if finalists.len() >= 3 {
                break;
            }
        }
        let selected = if finalists.len() > 1 && reader.has_semantic() {
            let passages = finalists.iter().map(|&k| base(k)).collect::<Vec<_>>();
            let focus = reader.attend(text, &passages, device)?;
            let best = finalists
                .iter()
                .enumerate()
                .max_by_key(|&(j, &i)| (8 * net.score(&rows[i]) + focus.scores[j], Reverse(j)))
                .unwrap()
                .0;
            review = Some(focus.trace);
            finalists[best]
        } else {
            selected
        };
        let mut decoder = None;
        let mut output = selected;
        if let Some(surface) = &reader.surface {
            let paths = same_passage(&choices, selected);
            if paths.len() > 1 {
                let base = &choices[selected].0.1;
                let source = base.before.as_deref().unwrap_or(&base.text);
                let texts = paths
                    .iter()
                    .map(|&k| choices[k].0.1.text.as_str())
                    .collect::<Vec<_>>();
                let (k, stats) = surface.realize(reader, device, source, &texts)?;
                output = paths[k];
                decoder = Some(stats);
            }
        }
        // Source and interpretation stay with the encoder. Track the
        // actual wording so a follow-up can quote what the speaker said.
        let delivered = &choices[output].0.1;
        self.previous = delivered.seen.clone();
        self.excerpt = normal(&delivered.text);
        let reply = choices[output].0.1.text.clone();
        let kind = choices[output].0.1.kind;
        let ((i, draft, reread), evidence) = choices.swap_remove(selected);
        self.book = Some(b);
        if !resume || i != self.scene {
            self.read.clear();
            self.visited.push(i);
        }
        self.scene = i;
        if self.visited.len() > 16 {
            self.visited.remove(0);
        }
        if !focus.is_empty() || !resume {
            self.topic = focus
        }
        self.read.extend(draft.seen.iter().cloned());
        self.read.extend(self.previous.iter().cloned());
        let sentences = v.groups[i]
            .iter()
            .map(String::as_str)
            .filter(|s| draft.text.contains(s))
            .collect::<Vec<_>>();
        let comparison = reader
            .library
            .perspectives
            .compare(reader, &sentences, &self.compared);
        let mut question = comparison.map(|(term, q)| {
            self.compared.insert(term);
            q
        });
        let mut meta = json!({"mode":"story","title":v.title,"group":v.positions[i],"kind":kind,
            "sources":draft.sources,"alternatives":rows.len(),"width":net.width(),
            "covered":evidence.len(),"subsets":before-rows.len(),"reread":reread,
            "rewrites":{"generated":generated,"attested":attested,"ranked":ranked,"retained":retained},
            "comparison":question.as_ref().map(|_|"listening")});
        if let Some(stats) = decoder {
            meta["decoder"] = stats;
        }
        if let Some(stats) = review {
            meta["encoder"] = stats;
        }
        if question.is_none()
            && let Some((term, details)) = self.hypothesis(reader, &input, &v.groups[i], device)?
        {
            question = Some(format!(
                "{term}{}",
                if term.is_ascii() { "?" } else { "？" }
            ));
            self.compared.insert(term);
            meta["comparison"] = json!("hypothesis");
            meta["hypothesis"] = details;
        }
        Ok(Some(Turn {
            reply: Some(reply),
            question,
            expression: Some(meta),
            ..Default::default()
        }))
    }
}

#[cfg(test)]
mod tests;
