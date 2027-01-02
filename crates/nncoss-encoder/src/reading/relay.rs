//! Self-directed retelling. A second view of the same scene tests what can be
//! recovered without the prompt. The speaker never saves a sentence or a rule.
mod associations;
mod focus;
pub(super) mod narrative;
mod path;
mod phrasing;
mod reflection;
mod revision;
mod story_drafts;
use super::{Brain, Device, Line, Passage, Reader, Row, contains, strength};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{cmp::Reverse, collections::BTreeSet};

type Keys = BTreeSet<String>;

#[derive(Default)]
pub(super) struct Library {
    words: phrasing::Phrasing,
    paths: path::Paths,
    ideas: associations::Index,
    discussion: Keys,
    perspectives: narrative::Perspectives,
}

impl Reader {
    /// Rebuild the ephemeral index from reviewed material. Never index audit scenes.
    pub fn set_scenes(&mut self, scenes: &[&[String]]) -> Result<(), String> {
        let mut lib = Library::default();
        for lines in scenes {
            if !(2..=8).contains(&lines.len()) {
                return Err("倾听场景需要两至八句话".into());
            }
            let id = scene_id(lines);
            if !id.is_multiple_of(5) {
                let scene = lines
                    .iter()
                    .map(|s| Line::new(s))
                    .collect::<Result<Vec<_>, _>>()?;
                if lines.iter().any(|s| s.contains('《') && s.contains('》')) {
                    for q in lines
                        .iter()
                        .filter(|s| s.ends_with(['?', '？']) && !s.contains('《'))
                    {
                        lib.discussion.extend(narrative::tokens(q));
                    }
                }
                lib.words.learn(&scene);
                lib.paths.learn(id, &scene);
                lib.ideas.learn(id, &scene);
                lib.perspectives.observe(id, lines);
            }
        }
        lib.ideas.finish();
        self.library = lib.into();
        Ok(())
    }
}

// Whole alphabetic words and adjacent Han glyphs. Include single glyphs only
// in the listener's order-sensitive check, not as links between events.
fn keys(words: &[String]) -> Keys {
    let mut result = Keys::new();
    for (i, w) in words.iter().enumerate() {
        if w.is_ascii() {
            if w.len() >= 4 {
                result.insert(w.clone());
            }
        } else if let Some(next) = words.get(i + 1).filter(|n| !n.is_ascii()) {
            result.insert(format!("{w}{next}"));
        }
    }
    result
}

fn count(a: &Keys, b: &Keys) -> usize {
    a.intersection(b).count()
}
fn ratio(a: usize, b: usize) -> usize {
    (32 * a / b.max(1)).min(32)
}

fn bridge(a: &Keys, b: &Keys) -> bool {
    a.intersection(b)
        .any(|term| !term.is_ascii() || term.len() >= 5)
}

fn linked(a: &Keys, b: &Keys, q: &Keys) -> bool {
    bridge(a, b)
        && a.intersection(q).any(|t| !b.contains(t))
        && b.intersection(q).any(|t| !a.contains(t))
}

struct Draft {
    text: String,
    words: Vec<String>,
    row: Row,
}

struct Message<'a> {
    sources: Vec<&'a Line>,
    known: Keys,
}

fn sequence(needle: &[String], haystack: &[String]) -> usize {
    let mut n = 0;
    for word in haystack {
        if needle.get(n) == Some(word) {
            n += 1;
        }
    }
    n
}

fn join(a: &str, b: &str) -> String {
    let end = a.trim_end_matches(['。', '！', '!', '.', '，', ',']);
    if a.is_ascii() && b.is_ascii() {
        format!("{end}. {b}")
    } else {
        format!("{end}。{b}")
    }
}

// The visible cue, old reader's fragment, clauses, single events and linked
// accounts compete in the same feature space. No answer form gets a bonus.
impl Message<'_> {
    fn drafts(&self, seed: Option<&str>) -> Vec<Draft> {
        let mut texts = Vec::new();
        let mut add = |s: &str| {
            let value = s.trim();
            if !value.is_empty() && value.len() <= 1024 && !texts.iter().any(|t| t == value) {
                texts.push(value.to_owned());
            }
        };
        if let Some(s) = seed {
            add(s);
        }
        for s in &self.sources {
            let end = s.words.len();
            for n in [1, 2, end / 2] {
                if n > 0 && n < end {
                    add(s.fragment(&(end - n..end)));
                    add(s.fragment(&(0..n)));
                }
            }
            for part in s.raw.split(['，', ',', '；', ';', '。', '！', '!']) {
                add(part);
            }
            add(&s.raw);
        }
        if let [a, b] = self.sources.as_slice() {
            add(&join(&a.raw, &b.raw));
            // A repeated topic at a comma-delimited boundary can be elided.
            let clause = |s: &Line| {
                s.raw
                    .split_once(['，', ','])
                    .map(|(head, tail)| (head.to_owned(), tail.trim().to_owned()))
            };
            if let (Some((x, _)), Some((y, rest))) = (clause(a), clause(b))
                && x == y
                && !rest.is_empty()
                && Line::new(&x).is_ok()
            {
                let comma = if x.is_ascii() { ", " } else { "，" };
                add(&format!(
                    "{}{comma}{rest}",
                    a.raw.trim_end_matches(['。', '.'])
                ));
            }
        }
        let source_keys = self
            .sources
            .iter()
            .map(|s| keys(&s.words))
            .collect::<Vec<_>>();
        let all = source_keys.iter().flatten().cloned().collect::<Keys>();
        let new = all.difference(&self.known).cloned().collect::<Keys>();
        let mut drafts = Vec::new();
        for text in texts {
            let Ok(line) = Line::new(&text) else { continue };
            let k = keys(&line.words);
            let old = count(&k, &self.known);
            let transfer = count(&k, &new);
            let source_min = source_keys
                .iter()
                .map(|a| ratio(count(&k, a), a.len()))
                .min()
                .unwrap_or(0);
            let head = self
                .sources
                .iter()
                .filter(|s| contains(&line.words, &s.words[..1]))
                .count();
            let tail = self
                .sources
                .iter()
                .filter(|s| contains(&line.words, &s.words[s.words.len() - 1..]))
                .count();
            let edges = ratio(head + tail, 2 * self.sources.len());
            let n = strength(&line.words);
            let row = [
                32 / n.max(1),
                ratio(old, self.known.len()),
                ratio(transfer, new.len()),
                source_min,
                edges,
                ratio(transfer, k.len()),
                ratio(old, k.len()),
                32 / (1 + n / 12),
            ]
            .map(|v| v as i16);
            if !drafts.iter().any(|d: &Draft| d.words == line.words) {
                drafts.push(Draft {
                    text,
                    words: line.words,
                    row,
                });
            }
        }
        drafts
    }
}

// A separate listener checks the order of words against competing events with
// the question hidden. It cannot see speaker scores or the selected edit.
struct Heard {
    recovered: usize,
    // Replay must distinguish retaining the same event from swapping it
    // for the other one. This does not affect the listener's decision.
    recovered_mask: u8,
    distinct: bool,
    missing_head: bool,
    missing_tail: bool,
    weakest: usize,
    precision: usize,
}

impl Heard {
    fn listen(draft: &Draft, scene: &[Line], ids: &[usize]) -> Self {
        let mut matches = scene
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let fraction = ratio(sequence(&s.words, &draft.words), s.words.len());
                (fraction, i)
            })
            .collect::<Vec<_>>();
        matches.sort_unstable_by_key(|&(score, _)| Reverse(score));
        let cutoff = matches.get(ids.len()).map_or(0, |x| x.0);
        let mut recovered = 0;
        let mut recovered_mask = 0;
        let mut weakest = 32;
        let mut missing_head = false;
        let mut missing_tail = false;
        for (slot, &i) in ids.iter().enumerate() {
            let s = &scene[i].words;
            let n = s.len().min(2);
            let head = contains(&draft.words, &s[..n]);
            let tail = contains(&draft.words, &s[s.len() - n..]);
            let recall = ratio(sequence(s, &draft.words), s.len());
            weakest = weakest.min(recall);
            missing_head |= !head;
            missing_tail |= !tail;
            if recall > cutoff && recall >= 24 && head && tail {
                recovered += 1;
                recovered_mask |= 1 << slot;
            }
        }
        let precision = ratio(
            draft
                .words
                .iter()
                .filter(|w| ids.iter().any(|&i| scene[i].words.contains(w)))
                .count(),
            draft.words.len(),
        );
        Self {
            recovered,
            recovered_mask,
            distinct: weakest > cutoff,
            missing_head,
            missing_tail,
            weakest,
            precision,
        }
    }
    fn quality(&self) -> (usize, usize, usize) {
        (self.recovered, self.weakest, self.precision)
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Observations {
    trials: u64,
    unreachable: u64,
    no_gain: u64,
    before_pass: u64,
    cold_pass: u64,
    lost_start: u64,
    lost_end: u64,
    lost_event: u64,
    linked: u64,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Lab {
    reflection: reflection::Reflection,
    association: associations::Practice,
    stories: narrative::Practice,
    focus: focus::Search,
    revision: revision::Experiments,
    turns: u64,
    skipped: u64,
    practice: Observations,
    audit: Observations,
    comparisons: u64,
    edits: u64,
    structural: u64,
    repaired: u64,
    last_edit: Option<Value>,
    last: Option<Value>,
}

fn winner(brain: &Brain, drafts: &[Draft]) -> usize {
    (0..drafts.len())
        .max_by_key(|&i| (brain.score(&drafts[i].row), Reverse(i)))
        .unwrap_or(0)
}

pub(super) fn scene_id(lines: &[String]) -> u64 {
    let mut parts = lines
        .iter()
        .map(|s| {
            s.to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
        })
        .collect::<Vec<_>>();
    parts.sort_unstable();
    parts.join("\n").bytes().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

impl Lab {
    pub(super) fn valid(&self) -> bool {
        self.stories.valid() && self.reflection.valid()
    }
    pub(super) fn summary(&self, reader: &Reader) -> Value {
        let mut r = json!(self);
        self.reflection.summarize(&mut r["reflection"]);
        self.stories.summarize(&mut r["stories"]);
        r["stories"]["width"] = json!(
            reader
                .storyteller
                .as_ref()
                .map_or_else(|| Brain::storyteller().width(), Brain::width)
        );
        r["association"]["width"] = json!(reader.association.as_ref().map(Brain::width));
        r["association"]["ideas"] = json!(reader.library.ideas.len());
        r["width"] = json!(reader.voice.as_ref().map(Brain::width));
        r["focus"]["width"] = json!(reader.focus.as_ref().map(Brain::width));
        r["revision"]["width"] = json!(reader.revision.as_ref().map(Brain::width));
        r["revision"]["phrases"] = json!(reader.library.words.len());
        r["revision"]["relations"] = json!(reader.library.paths.len());
        r
    }

    pub(super) fn run(
        &mut self,
        reader: &mut Reader,
        lines: &[String],
        ambient: &[Vec<Line>],
        device: &Device,
    ) -> Result<(), String> {
        if !(2..=8).contains(&lines.len()) {
            return Err("复述需要两至八句话".into());
        }
        let scene = Passage::new(lines)?.lines;
        let keysets = scene.iter().map(|s| keys(&s.words)).collect::<Vec<_>>();
        let possible = (0..scene.len())
            .filter(|&i| {
                !scene[i].raw.ends_with(['?', '？'])
                    && scene[i].words.len() >= 3
                    && !keysets[i].is_empty()
            })
            .collect::<Vec<_>>();
        let mut tasks = vec![];
        for (p, &i) in possible.iter().enumerate() {
            tasks.push(vec![i]);
            for &j in &possible[p + 1..] {
                if count(&keysets[i], &keysets[j]) > 0
                    && !keysets[i].is_subset(&keysets[j])
                    && !keysets[j].is_subset(&keysets[i])
                {
                    tasks.push(vec![i, j]);
                }
            }
        }
        self.turns += 1;
        if tasks.is_empty() {
            self.skipped += 1;
            return Ok(());
        }
        let id = scene_id(lines);
        let holdout = id.is_multiple_of(5);
        // Stable offset per scene, independent of Study's random stream and any audit outcome.
        let t = self.turns.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(id);
        self.association
            .practice(reader, &keysets, ambient, id, t, device)?;
        self.stories.explore(reader, &scene, id, t, device)?;
        self.revision.explore(reader, &scene, id, t, device)?;
        let voice = &mut reader.voice;
        self.focus
            .explore(&mut reader.focus, &keysets, t, holdout, device)?;
        let ids = &tasks[((u128::from(t) * tasks.len() as u128) >> 64) as usize];
        let mut known = Keys::new();
        for &i in ids {
            let set = &keysets[i];
            known.extend(set.iter().skip((t as usize) % set.len()).take(2).cloned());
        }
        let message = Message {
            sources: ids.iter().map(|&i| &scene[i]).collect(),
            known,
        };
        let drafts = message.drafts(None);
        if drafts.len() < 2 {
            self.skipped += 1;
            return Ok(());
        }
        let cold = Brain::explorer();
        let current = voice.as_ref().unwrap_or(&cold);
        let rows = drafts.iter().map(|d| d.row).collect::<Vec<_>>();
        let index = current.choose(Some(device), &rows)?.ok_or("缺少复述候选")?;
        let heard = drafts
            .iter()
            .map(|d| Heard::listen(d, &scene, ids))
            .collect::<Vec<_>>();
        let success = |k: usize| heard[k].recovered == ids.len();
        let stats = if holdout {
            &mut self.audit
        } else {
            &mut self.practice
        };
        stats.trials += 1;
        stats.before_pass += u64::from(success(index));
        stats.cold_pass += u64::from(success(winner(&cold, &drafts)));
        stats.lost_start += u64::from(heard[index].missing_head);
        stats.lost_end += u64::from(heard[index].missing_tail);
        stats.lost_event += u64::from(ids.len() > 1 && !success(index));
        stats.linked += u64::from(ids.len() > 1);
        let mut after = index;
        // The same event may now be narrated twice. If even the best
        // available message cannot distinguish the sources, changing which
        // message wins cannot solve this trial.
        let reachable = (0..drafts.len()).any(success);
        stats.unreachable += u64::from(!reachable);
        if !holdout && reachable && !success(index) {
            let best = (0..heard.len())
                .max_by_key(|&k| (heard[k].quality(), Reverse(drafts[k].words.len())))
                .unwrap();
            let rival = (0..heard.len())
                .filter(|&k| !success(k) && rows[k] != rows[best])
                .max_by_key(|&k| current.score(&rows[k]));
            if let Some(rival) = rival
                && current.score(&rows[rival]) + 8 >= current.score(&rows[best])
            {
                let mut next = current.clone();
                next.prefer(rows[best], rows[rival])?;
                self.comparisons += 1;
                if let Some(edit) = next.reflect()? {
                    let choice = winner(&next, &drafts);
                    let gap = |b: &Brain| b.score(&rows[best]) - b.score(&rows[rival]);
                    // A successful edit elsewhere in replay is insufficient:
                    // the triggering failure itself must get closer to recovery.
                    if success(choice)
                        || (heard[choice].quality() >= heard[index].quality()
                            && gap(&next) > gap(current))
                    {
                        after = choice;
                        self.edits += 1;
                        self.structural += u64::from(next.width() != current.width());
                        self.repaired += u64::from(!success(index) && success(after));
                        self.last_edit = Some(
                            json!({"turn":self.turns,"edit":edit,"width":[current.width(),next.width()],
                            "recovered":[heard[index].recovered,heard[after].recovered],"gap":[gap(current),gap(&next)],
                            "missing_edges":[heard[index].missing_head,heard[index].missing_tail]}),
                        );
                        *voice = Some(next);
                    } else {
                        stats.no_gain += 1;
                    }
                }
            }
        }
        if !holdout {
            self.reflection
                .consider(voice, id, &drafts, &heard, &message.sources)?;
            if let Some(updated) = voice.as_ref() {
                after = winner(updated, &drafts);
            }
        }
        self.last = Some(
            json!({"turn":self.turns,"audit":holdout,"reachable":reachable,"events":ids.len(),"alternatives":rows.len(),
            "recovered":[heard[index].recovered,heard[after].recovered],"missing_start":heard[index].missing_head,"missing_end":heard[index].missing_tail}),
        );
        Ok(())
    }
}

fn eligible(s: &Line) -> bool {
    !s.raw.ends_with(['?', '？']) && !s.raw.starts_with('/')
}

// Look for two distinct observations with independent anchors in the question,
// plus a shared bridge. Removing either observation
// then loses at least one anchor. Never fill a missing link from a reply.
fn trace(keys: &[Keys], query: &Keys) -> Option<[usize; 2]> {
    let mut plans = vec![];
    for (i, a) in keys.iter().enumerate() {
        for (j, b) in keys.iter().enumerate().skip(i + 1) {
            if !linked(a, b, query) {
                continue;
            }
            let hits = query
                .iter()
                .filter(|w| a.contains(*w) || b.contains(*w))
                .count();
            let via = a.intersection(b).count();
            let alternatives = keys.iter().map(|set| count(set, query)).max().unwrap_or(0);
            if hits > alternatives && hits >= 2 {
                plans.push(((hits, via), [i, j]));
            }
        }
    }
    plans.sort_by_key(|v| Reverse(v.0));
    let best = plans.first()?;
    if plans.get(1).is_some_and(|p| p.0 == best.0) {
        return None;
    }
    Some(best.1)
}

pub(super) struct Delivery {
    pub text: String,
    pub details: Value,
    pub evidence: Vec<String>,
}

// The surface model may only arbitrate among reversible wordings that
// independently beat the original in the reader's revision network.
fn rephrase_pool(
    brain: &Brain,
    source: &Line,
    seed: Option<&str>,
    options: &[(String, usize)],
    first: usize,
    device: &Device,
) -> Result<Vec<(usize, i32)>, String> {
    let mut pool = Vec::new();
    if options.len() < 2
        || source
            .raw
            .contains(['“', '”', '‘', '’', '「', '」', '『', '』', '"', '：', ':'])
    {
        return Ok(pool);
    }
    let mut seen = BTreeSet::new();
    for i in std::iter::once(first).chain((0..options.len()).filter(|&i| i != first)) {
        let item = &options[i];
        if seed.is_none_or(|s| item.0.contains(s))
            && seen.insert(&item.0)
            && let Some((_, margin)) =
                revision::select(brain, &[source], std::slice::from_ref(item), device)?
        {
            pool.push((i, margin));
        } else if i == first {
            // Never discard the encoder's preferred reading to create a fork.
            break;
        }
    }
    Ok(pool)
}

// A short insertion between stable anchors can change the truth of an edge.
// Do not assign polarity from a fixed list of words. Ask the speaker instead.
pub(super) fn qualification(a: &Line, b: &Line) -> bool {
    let (a, b) = if a.words.len() < b.words.len() {
        (&a.words, &b.words)
    } else {
        (&b.words, &a.words)
    };
    if a.len() == b.len() || b.len() - a.len() > 6 {
        return false;
    }
    let n = a.iter().zip(b).take_while(|(u, v)| u == v).count();
    strength(&a[..n]) >= 2 && strength(&a[n..]) >= 2 && b.ends_with(&a[n..])
}

impl Reader {
    pub(super) fn missing_link(&self, doc: &Passage, q: &Line) -> Option<String> {
        self.revision.as_ref()?;
        self.library.paths.missing_link(&doc.lines, q)
    }

    pub(super) fn infer_path(
        &self,
        doc: &Passage,
        q: &Line,
        previous: &[String],
        superseded: Option<&str>,
        device: &Device,
    ) -> Result<Option<Delivery>, String> {
        let Some(brain) = &self.revision else {
            return Ok(None);
        };
        let mut proposed = None;
        let active = |s: &Line| Some(s.fragment(&(0..s.words.len()))) != superseded;
        if let Some((text, [i, j], support)) = self.library.paths.suppose(&doc.lines, q) {
            let evidence = [&doc.lines[i], &doc.lines[j]];
            if !evidence.iter().all(|s| active(s)) {
                return Ok(None);
            }
            let Some((_, gap)) =
                revision::select(brain, &evidence, &[(text.clone(), support)], device)?
            else {
                return Ok(None);
            };
            let proposal = text.trim_end_matches(['。', '！', '!', '.']);
            return Ok(Some(Delivery {
                text: format!("{proposal}？"),
                evidence: vec![],
                details: json!({"mode":"supposition","sources":[i,j],"witnesses":support,"margin":gap}),
            }));
        }
        match revision::three(self, doc, q, previous, superseded, device)? {
            revision::Reasoning::NoChain => (),
            revision::Reasoning::Stop => return Ok(None),
            revision::Reasoning::Answer(answer) => return Ok(Some(answer)),
        }
        for (i, a) in doc.lines.iter().enumerate() {
            for (j, b) in doc.lines.iter().enumerate() {
                if i == j || !active(a) || !active(b) {
                    continue;
                }
                let Some(path) = self.library.paths.infer(a, b, None, Some(q)) else {
                    continue;
                };
                let follow = path.follows && matches!(previous,[x,y] if x==&a.raw && y==&b.raw);
                if !follow && !path.asks {
                    continue;
                }
                if doc
                    .lines
                    .iter()
                    .any(|s| active(s) && (qualification(a, s) || qualification(b, s)))
                {
                    return Ok(None);
                }
                // Prefer uncertainty over switching between competing paths.
                if proposed.is_some() {
                    return Ok(None);
                }
                let (mode, text, support) = if follow {
                    let Some(detail) = path.detail else { continue };
                    ("explanation", detail, path.detailed)
                } else {
                    ("inference", path.short, path.support)
                };
                let claim = Line::new(&text)?;
                if claim.words == q.words || doc.lines.iter().any(|l| l.words == claim.words) {
                    return Ok(None);
                }
                proposed = Some(([i, j], mode, text, support));
            }
        }
        let Some(([i, j], mode, text, support)) = proposed else {
            return Ok(None);
        };
        let evidence = [&doc.lines[i], &doc.lines[j]];
        let Some((_, gap)) =
            revision::select(brain, &evidence, &[(text.clone(), support)], device)?
        else {
            return Ok(None);
        };
        Ok(Some(Delivery {
            text,
            evidence: evidence.map(|s| s.raw.clone()).to_vec(),
            details: json!({"mode":mode,"sources":[i,j],"witnesses":support,"margin":gap}),
        }))
    }

    pub(super) fn retell(
        &self,
        doc: &Passage,
        q: &Line,
        fragment: Option<&str>,
        amended: Option<(&str, &str)>,
        device: &Device,
    ) -> Result<Option<Delivery>, String> {
        let Some(brain) = &self.voice else {
            return Ok(None);
        };
        let query = keys(&q.words);
        if query.is_empty() {
            return Ok(None);
        }
        let mut all = doc
            .lines
            .iter()
            .map(|s| {
                if eligible(s) {
                    keys(&s.words)
                } else {
                    Keys::new()
                }
            })
            .collect::<Vec<_>>();
        // Keep both utterances in memory. Only resolve competing paths through
        // the same third observation after the speaker corroborates a choice.
        if let Some((current, superseded)) = amended {
            let lookup = |text: &str| {
                doc.lines
                    .iter()
                    .position(|s| s.fragment(&(0..s.words.len())) == text)
            };
            if let (Some(i), Some(j)) = (lookup(current), lookup(superseded))
                && all
                    .iter()
                    .any(|k| linked(k, &all[i], &query) && linked(k, &all[j], &query))
            {
                all[j].clear();
            }
        }
        let ids = if let Some(pair) = trace(&all, &query) {
            if let Some(focus) = &self.focus
                && !focus::connects(focus, &all[pair[0]], &all[pair[1]], &query, device)?
            {
                return Ok(None);
            }
            pair.to_vec()
        } else {
            let mut ranking = all
                .iter()
                .enumerate()
                .filter_map(|(i, k)| {
                    let common = count(k, &query);
                    if common == 0 || k.is_subset(&query) {
                        return None;
                    }
                    let short = fragment.is_some_and(|f| doc.lines[i].raw.contains(f));
                    if !short || !super::exchange::supported(&doc.lines[i], q) {
                        return None;
                    }
                    Some(((common, short), i))
                })
                .collect::<Vec<_>>();
            ranking.sort_by_key(|v| Reverse(v.0));
            let Some(&(rank, index)) = ranking.first() else {
                return Ok(None);
            };
            if ranking.get(1).is_some_and(|x| x.0 == rank) {
                return Ok(None);
            }
            vec![index]
        };
        let sources = ids.iter().map(|&i| &doc.lines[i]).collect::<Vec<_>>();
        let seed = fragment.filter(|f| sources.iter().any(|s| s.raw.contains(f)));
        let message = Message {
            sources,
            known: query,
        };
        let drafts = message.drafts(seed);
        let rows = drafts.iter().map(|d| d.row).collect::<Vec<_>>();
        let Some(choice) = brain.choose(Some(device), &rows)? else {
            return Ok(None);
        };
        // A later local edit can rank a fragment above a recoverable account.
        // Reconsider the remaining drafts with the same network, retaining the
        // listener veto rather than silently reverting to the fragment.
        let mut choice = choice;
        if self.revision.is_some()
            && Heard::listen(&drafts[choice], &doc.lines, &ids).recovered != ids.len()
        {
            let valid = (0..drafts.len())
                .filter(|&i| Heard::listen(&drafts[i], &doc.lines, &ids).recovered == ids.len())
                .collect::<Vec<_>>();
            let subset = valid.iter().map(|&i| rows[i]).collect::<Vec<_>>();
            if let Some(k) = brain.choose(Some(device), &subset)? {
                choice = valid[k]
            }
        }
        let best = &drafts[choice];
        let cold = winner(&Brain::explorer(), &drafts);
        let status = Heard::listen(best, &doc.lines, &ids);
        let evidence = Heard::listen(&drafts[cold], &doc.lines, &ids);
        // Separate the visible response from the internal account. A low-confidence
        // reconstruction cannot replace an abstention or a better supported fragment.
        if status.recovered != ids.len() || best.words == q.words {
            return Ok(None);
        }
        if let ([single], Some(brain)) = (message.sources.as_slice(), &self.revision) {
            let mut choices = self.library.words.alternatives(single);
            choices.retain(|(s, _)| {
                Line::new(s).is_ok_and(|v| {
                    v.words != q.words && !doc.lines.iter().any(|l| l.words == v.words)
                })
            });
            if let Some((i, gap)) = revision::select(brain, &message.sources, &choices, device)? {
                let mut chosen = i;
                let mut details =
                    json!({"mode":"rephrase","sources":ids,"margin":gap,"fragment":seed});
                if let Some(surface) = &self.surface {
                    let pool = rephrase_pool(brain, single, seed, &choices, i, device)?;
                    if pool.len() >= 2 {
                        let refs = pool
                            .iter()
                            .map(|&(k, _)| choices[k].0.as_str())
                            .collect::<Vec<_>>();
                        let (selected, trace) =
                            surface.realize(self, device, &single.raw, &refs)?;
                        let (k, margin) = pool[selected];
                        chosen = k;
                        details["decoder"] = trace;
                        details["encoder_margin"] = json!(gap);
                        details["margin"] = json!(margin);
                    }
                }
                let (text, support) = choices.swap_remove(chosen);
                details["witnesses"] = json!(support);
                return Ok(Some(Delivery {
                    text,
                    evidence: vec![single.raw.clone()],
                    details,
                }));
            }
        }
        let exact = message.sources.iter().any(|s| s.words == best.words);
        let used = if exact {
            "quote"
        } else if ids.len() > 1 {
            "linked"
        } else {
            "excerpt"
        };
        let meta = json!({"mode":used,"sources":ids,"fragment":seed,"drafts":drafts.len(),
            "recovered":[evidence.recovered,status.recovered],"width":brain.width()});
        let text = if exact {
            message
                .sources
                .iter()
                .find(|s| s.words == best.words)
                .unwrap()
                .raw
                .clone()
        } else {
            best.text.clone()
        };
        let evidence = message.sources.iter().map(|s| s.raw.clone()).collect();
        Ok(Some(Delivery {
            text,
            details: meta,
            evidence,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Exchange, Study};
    use super::*;

    #[test]
    fn surface_keeps_the_winning_form_first_and_preserves_the_answer() {
        let brain = Brain::explorer()
            .variants()
            .unwrap()
            .into_iter()
            .find_map(|(edit, b)| matches!(edit, crate::plastic::Edit::Grow(2, _)).then_some(b))
            .unwrap();
        let options = vec![
            ("青禾立即放下蓝伞。".into(), 6),
            ("青禾马上放下蓝伞。".into(), 8),
            ("青禾立刻放下红伞。".into(), 8),
            ("青禾赶紧放下蓝伞。".into(), 0),
        ];
        let check = |s: &str, first| {
            let line = Line::new(s).unwrap();
            rephrase_pool(&brain, &line, Some("蓝伞"), &options, first, &Device::Cpu)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
        };
        assert_eq!(check("青禾立刻放下蓝伞。", 1), [1, 0]);
        assert!(check("青禾立刻放下蓝伞。", 2).is_empty());
        assert!(check("“青禾立刻放下蓝伞。”", 1).is_empty());
    }

    fn scenes() -> Vec<Vec<String>> {
        serde_json::from_str(include_str!(
            "../../../../modelbook/knowledge/listening/scenes.json"
        ))
        .unwrap()
    }
    fn teach() -> Study {
        let mut student = Study::default();
        let data = scenes();
        for scene in data.iter().cycle().take(data.len() * 4) {
            student.relay(scene, &Device::Cpu).unwrap();
        }
        student
    }

    #[test]
    fn indistinguishable_copies_cannot_trigger_futile_edits() {
        let mut study = Study::default();
        // Use distinct scenes so replay reaches its search threshold too.
        let pairs = (1..100)
            .map(|i| vec![format!("第{i}位观众坐在窗边。"); 2])
            .filter(|s| !scene_id(s).is_multiple_of(5))
            .take(10);
        let old = json!(study.reader());
        for pairs in pairs {
            study.relay(&pairs, &Device::Cpu).unwrap();
        }
        let trace = study.summary();
        assert_eq!(trace["relay"]["practice"]["unreachable"], 10);
        assert_eq!(trace["relay"]["comparisons"], 0);
        assert_eq!(trace["relay"]["reflection"]["tested"], 0);
        assert_eq!(trace["relay"]["reflection"]["no_opportunity"], 2);
        assert_eq!(json!(study.reader()), old);
    }
    #[test]
    fn audit_is_observational_and_reader_does_not_store_dialogue() {
        let mut study = Study::default();
        let old = json!(study.reader());
        assert!(old.get("voice").is_none());
        let data = scenes();
        for s in data.iter().filter(|s| scene_id(s).is_multiple_of(5)) {
            study.relay(s, &Device::Cpu).unwrap();
        }
        assert!(
            study.summary()["relay"]["audit"]["trials"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(old, json!(study.reader()));
        let mut student = teach();
        let saved = serde_json::to_vec(&student).unwrap();
        let mut clone: Study = serde_json::from_slice(&saved).unwrap();
        let trace = student.summary();

        assert!(trace["relay"]["edits"].as_u64().unwrap() > 0);
        assert_eq!(json!(student.reader())["policy"], old["policy"]);
        assert!(trace["relay"]["focus"]["tried_structure"].as_u64().unwrap() > 0);
        assert!(trace["relay"]["focus"]["structural"].as_u64().unwrap() > 0);
        assert!(!json!(student.reader()).to_string().contains("蓝"));
        for s in &data {
            student.relay(s, &Device::Cpu).unwrap();
            clone.relay(s, &Device::Cpu).unwrap();
        }
        assert_eq!(json!(student), json!(clone));
    }

    #[test]
    fn ungrounded_attributes_and_a_new_turn_do_not_leak_old_context() {
        let reader = teach().reader().clone();
        let mut chat = Exchange::new(reader.clone());
        let t = chat
            .hear(
                "我的信箱密码是木棉花。我的信箱外面涂着哪一种颜色？",
                &[],
                &Device::Cpu,
            )
            .unwrap();
        assert!(t.expression.is_none() && t.reply.is_none());
        let mut chat = Exchange::new(reader);
        let first = chat
            .hear(
                "黎明号停在银沙港。银沙港下午停电。黎明号下午会遇到什么？",
                &[],
                &Device::Cpu,
            )
            .unwrap();
        assert!(first.expression.is_some(), "{first:?}");
        let next = chat
            .hear("银沙港今天改在午夜停电。", &[], &Device::Cpu)
            .unwrap();
        assert!(next.reply.is_none());
        let question = next.question.unwrap();
        assert!(
            question.contains("下午") && question.contains("午夜"),
            "{question}"
        );
        assert_eq!(
            chat.hear("银沙港今天改在午夜停电。", &[], &Device::Cpu)
                .unwrap()
                .feedback,
            Some("selected")
        );
    }
    #[test]
    fn a_checked_update_resolves_the_competing_path_only_in_context() {
        let mut chat = Exchange::new(teach().reader().clone());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        say("河岸剧团的道具寄存到木箱馆。木箱馆周日歇业。剧团周日取道具方便吗？");
        let update = "木箱馆这个周日照常开门。";
        assert!(say(update).question.is_some());
        assert_eq!(say(update).feedback, Some("selected"));
        assert_eq!(say(update).feedback, Some("corroborated"));
        let result = say("剧团周日去取道具，知道哪些情况？");
        assert!(
            result
                .reply
                .as_deref()
                .is_some_and(|s| s.contains("道具") && s.contains("开门") && !s.contains("歇业")),
            "{result:?}"
        );
    }

    #[test]
    fn linked_accounts_require_both_anchors_and_a_unique_bridge() {
        let reader = teach().reader().clone();
        let mut chat = Exchange::new(reader);
        let result = chat
            .hear(
                "星野把邮票寄到桃村。姐姐去做客了。桃村赶上山洪。星野的邮票和山洪有什么联系？",
                &[],
                &Device::Cpu,
            )
            .unwrap();

        let meta = result.expression.unwrap();
        assert_eq!(meta["sources"], json!([0, 2]));
        let text = result.reply.unwrap();
        assert!(text.contains("邮票") && text.contains("山洪") && !text.contains("姐姐"));
        let parts = |s: &str| keys(&Line::new(s).unwrap().words);
        let q = parts("山洪和邮票");
        let a = parts("桃村发生了山洪");
        let b = parts("邮票来自桃村");
        let c = parts("杯子是妹妹的");
        assert!(trace(&[a.clone(), c], &q).is_none());
        assert!(trace(&[a.clone(), b.clone(), b], &q).is_none());
        let unrelated = [
            parts("I packed apples with honey."),
            parts("Lena painted clouds with ink."),
        ];
        assert!(trace(&unrelated, &parts("apples and clouds")).is_none());
    }
}
