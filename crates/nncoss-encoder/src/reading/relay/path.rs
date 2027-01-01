//! Look for the same relation twice, with a shared middle span. Whether it
//! composes, in which direction people ask about it, and how they describe
//! the intermediate event all require independent observations.
use super::{Line, contains, eligible, strength};
use std::collections::{BTreeMap, BTreeSet};

type Terms = Vec<String>;
#[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
struct Relation(Terms, Terms);
struct Chain<'a> {
    relation: Relation,
    roles: [&'a [String]; 3],
    short: String,
    values: [&'a str; 3],
}
struct Witness {
    scene: u64,
    roles: [Terms; 3],
    detail: Option<String>,
    questions: Vec<Terms>,
}
#[derive(Default)]
pub(super) struct Paths(BTreeMap<Relation, Vec<Witness>>);

fn statement(s: &Line) -> bool {
    eligible(s)
        && s.words.len() <= 48
        && s.fragment(&(0..s.words.len()))
            .chars()
            .all(|c| c.is_alphanumeric() || c == ' ')
}

// Discover X r Y s, Y r Z s by token alignment. No nouns, predicates,
// transitive relations, directions or language-specific answers are supplied.
fn connect<'a>(a: &'a Line, b: &'a Line) -> Option<Chain<'a>> {
    if !statement(a) || !statement(b) {
        return None;
    }
    let (l, r) = (&a.words, &b.words);
    for tail in 0..=2.min(l.len()).min(r.len()) {
        let end = l.len() - tail;
        let last = r.len() - tail;
        if l[end..] != r[last..] {
            continue;
        }
        for n in (1..end.min(last)).rev() {
            if l[end - n..end] != r[..n] || strength(&r[..n]) < 2 {
                continue;
            }
            for size in (1..=3.min(end - n).min(last - n)).rev() {
                let x = end - n - size;
                let z = n + size;
                let link = &l[x..end - n];
                if link != &r[n..z] || strength(&l[..x]) < 2 || strength(&r[z..last]) < 2 {
                    continue;
                }
                let roles = [&l[..x], &r[..n], &r[z..last]];
                if roles.iter().any(|p| contains(p, link))
                    || roles.iter().enumerate().any(|(i, t)| {
                        roles
                            .iter()
                            .enumerate()
                            .any(|(j, u)| i != j && contains(t, u))
                    })
                {
                    continue;
                }
                let values = [
                    a.fragment(&(0..x)),
                    a.fragment(&(end - n..end)),
                    b.fragment(&(z..last)),
                ];
                let mut short = a.raw.clone();
                short.replace_range(a.offsets[end - n].start..a.offsets[end - 1].end, values[2]);
                Line::new(&short).ok()?;
                return Some(Chain {
                    relation: Relation(link.to_vec(), l[end..].to_vec()),
                    roles,
                    short,
                    values,
                });
            }
        }
    }
    None
}

// Replace each participant once at its own original token boundary. Checking
// the inverse prevents accidental replacements inside another participant.
fn align(source: &Line, roles: [&[String]; 3], values: [&str; 3]) -> Option<String> {
    let mut spans = vec![];
    for (role, value) in roles.into_iter().zip(values) {
        let mut places = source
            .words
            .windows(role.len())
            .enumerate()
            .filter(|(_, s)| *s == role);
        let (i, _) = places.next()?;
        if places.next().is_some() {
            return None;
        }
        spans.push((
            source.offsets[i].start..source.offsets[i + role.len() - 1].end,
            value,
        ));
    }
    spans.sort_by_key(|p| p.0.start);
    let mut text = source.raw.clone();
    let mut stop = text.len();
    for (range, value) in spans.into_iter().rev() {
        if range.end > stop {
            return None;
        }
        stop = range.start;
        text.replace_range(range, value);
    }
    Some(text)
}
fn unique(words: &[String], part: &[String]) -> Option<usize> {
    let mut start = words
        .windows(part.len())
        .enumerate()
        .filter(|(_, p)| *p == part);
    let (i, _) = start.next()?;
    start.next().is_none().then_some(i)
}

impl Witness {
    // Check that the question differs from a previously heard question only
    // in the bound participant. A new request with an unrelated topic cannot
    // borrow the last proof merely by being short.
    fn matches(&self, q: &Line, c: &Chain, follow: bool) -> bool {
        self.questions.iter().any(|old| {
            let mut bound = false;
            for i in [0, 2] {
                if let Some(start) = unique(old, &self.roles[i]) {
                    bound = true;
                    let Some(offset) = unique(&q.words, c.roles[i]) else {
                        continue;
                    };
                    if !follow
                        && old[..start] == q.words[..offset]
                        && old[start + self.roles[i].len()..]
                            == q.words[offset + c.roles[i].len()..]
                    {
                        return true;
                    }
                }
            }
            follow && !bound && old == &q.words
        })
    }
    fn transfer(&self, c: &Chain) -> Option<String> {
        let old = Line::new(self.detail.as_ref()?).ok()?;
        let roles = self.roles.each_ref().map(Vec::as_slice);
        let new = align(&old, roles, c.values)?;
        let check = Line::new(&new).ok()?;
        let mut vals = [""; 3];
        for (v, r) in vals.iter_mut().zip(roles) {
            let i = unique(&old.words, r)?;
            *v = old.fragment(&(i..i + r.len()));
        }
        (align(&check, c.roles, vals)? == old.raw).then_some(new)
    }
}

pub(super) struct Idea {
    pub short: String,
    pub detail: Option<String>,
    pub support: usize,
    pub detailed: usize,
    pub asks: bool,
    pub follows: bool,
}

impl Paths {
    // When the proposed path ends early, turn the speaker's own question
    // around the one known link. Never use the requested fact as evidence.
    pub(super) fn missing_link(&self, lines: &[Line], q: &Line) -> Option<String> {
        let mut questions = BTreeSet::new();
        for (Relation(link, tail), witnesses) in &self.0 {
            if witnesses.len() < 2 {
                continue;
            }
            for line in lines
                .iter()
                .filter(|s| statement(s) && s.words.ends_with(tail))
            {
                let end = line.words.len() - tail.len();
                let Some(at) = unique(&line.words[..end], link) else {
                    continue;
                };
                let ranges = [0..at, at + link.len()..end];
                if ranges.iter().any(|r| strength(&line.words[r.clone()]) < 2) {
                    continue;
                }
                for (side, role) in [(0, 0), (1, 2)] {
                    let part = &line.words[ranges[side].clone()];
                    let other = &line.words[ranges[1 - side].clone()];
                    let Some(start) = unique(&q.words, part) else {
                        continue;
                    };
                    if contains(&q.words, other)
                        || lines.iter().any(|s| {
                            s.words != line.words
                                && (contains(&s.words, part) || contains(&s.words, other))
                        })
                    {
                        continue;
                    }
                    let matches = witnesses.iter().any(|w| {
                        w.questions.iter().any(|old| {
                            unique(old, &w.roles[role]).is_some_and(|i| {
                                old[..i] == q.words[..start]
                                    && old[i + w.roles[role].len()..]
                                        == q.words[start + part.len()..]
                            })
                        })
                    });
                    if !matches {
                        continue;
                    }
                    let mut next = q.raw.clone();
                    next.replace_range(
                        q.offsets[start].start..q.offsets[start + part.len() - 1].end,
                        line.fragment(&ranges[1 - side]),
                    );
                    if next != q.raw && Line::new(&next).is_ok() {
                        questions.insert(next);
                    }
                }
            }
        }
        (questions.len() == 1).then(|| questions.pop_first().unwrap())
    }

    pub(super) fn learn(&mut self, scene: u64, lines: &[Line]) {
        for a in lines {
            for b in lines {
                let Some(c) = connect(a, b) else { continue };
                let Ok(answer) = Line::new(&c.short) else {
                    continue;
                };
                if !lines.iter().any(|l| eligible(l) && l.words == answer.words) {
                    continue;
                }
                let detail = lines
                    .iter()
                    .find(|d| eligible(d) && align(d, c.roles, c.values).is_some());
                if self.0.len() >= 128 && !self.0.contains_key(&c.relation) {
                    continue;
                }
                let items = self.0.entry(c.relation).or_default();
                if items.len() >= 32
                    || items.iter().any(|v| {
                        v.scene == scene || v.roles.iter().zip(c.roles).any(|(t, u)| t == u)
                    })
                {
                    continue;
                }
                items.push(Witness {
                    scene,
                    roles: c.roles.map(<[String]>::to_vec),
                    detail: detail.map(|d| d.raw.clone()),
                    questions: lines
                        .iter()
                        .filter(|l| l.raw.ends_with(['?', '？']))
                        .map(|l| l.words.clone())
                        .collect(),
                });
            }
        }
    }
    pub(super) fn len(&self) -> usize {
        self.0.values().filter(|v| v.len() >= 2).count()
    }

    pub(super) fn infer(
        &self,
        a: &Line,
        b: &Line,
        exclude: Option<u64>,
        query: Option<&Line>,
    ) -> Option<Idea> {
        if self.0.is_empty() {
            return None;
        }
        let chain = connect(a, b)?;
        let evidence = self
            .0
            .get(&chain.relation)?
            .iter()
            .filter(|w| {
                Some(w.scene) != exclude && w.roles.iter().zip(chain.roles).any(|(p, t)| p != t)
            })
            .collect::<Vec<_>>();
        if evidence.len() < 2 {
            return None;
        }
        let mut descriptions = BTreeMap::new();
        let mut requests = BTreeSet::new();
        for w in &evidence {
            if let Some(text) = w.transfer(&chain) {
                *descriptions.entry(text).or_insert(0usize) += 1;
            }
            if let Some(q) = query {
                for follow in [true, false] {
                    if w.matches(q, &chain, follow) {
                        requests.insert(follow);
                    }
                }
            }
        }
        let mut candidates = descriptions.into_iter().filter(|(_, n)| *n >= 2);
        let (detail, detailed) = match (candidates.next(), candidates.next()) {
            (Some((s, n)), None) => (Some(s), n),
            _ => (None, 0),
        };
        Some(Idea {
            short: chain.short,
            detail,
            support: evidence.len(),
            detailed,
            asks: requests.contains(&false),
            follows: requests.contains(&true),
        })
    }
}
