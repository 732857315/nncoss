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
    alternatives: Vec<Boundary>,
    insertions: Vec<Terms>,
}

// Surroundings of a proposed replacement. No participant or destination
// text is kept here. Each witness votes at most once for a boundary.
#[derive(PartialEq, Eq)]
struct Boundary {
    opening: String,
    topic: bool,
    ending: Terms,
}

fn proposed<'a>(q: &'a Line, c: &Chain) -> Option<(Boundary, &'a [String], &'a str)> {
    let Relation(link, tail) = &c.relation;
    let [x, y, z] = c.roles;
    if tail.is_empty() || !q.raw.ends_with(['?', '？']) {
        return None;
    }
    let at = unique(&q.words, y)?;
    let opening = q.raw[..q.offsets[at].start]
        .rsplit(['，', ',', '；', ';', '：', ':'])
        .next()?
        .trim();
    if !(2..=12).contains(&opening.chars().count()) || !opening.chars().all(char::is_alphabetic) {
        return None;
    }
    let start = at + y.len();
    let rest = q.words[start..].strip_prefix(link.as_slice())?;
    let n = rest.windows(tail.len()).position(|v| v == tail)?;
    let value = &rest[..n];
    let end = start + link.len() + n;
    if !(2..=12).contains(&strength(value))
        || contains(value, link)
        || [x, y, z]
            .iter()
            .any(|r| contains(r, value) || contains(value, r))
        || !q
            .fragment(&(at..end + tail.len()))
            .chars()
            .all(|ch| ch.is_alphabetic() || ch == ' ')
    {
        return None;
    }
    let after = &rest[n + tail.len()..];
    // The object may be named again by a shorter, still distinctive suffix.
    let topic = (0..x.len()).find(|&i| strength(&x[i..]) >= 2 && after.starts_with(&x[i..]));
    let ending = &after[topic.map_or(0, |i| x.len() - i)..];
    if ending.is_empty() || ending.len() > 12 {
        return None;
    }
    Some((
        Boundary {
            opening: opening.to_owned(),
            topic: topic.is_some(),
            ending: ending.to_vec(),
        },
        value,
        q.fragment(&(start + link.len()..end)),
    ))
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

pub(super) struct Triple {
    pub ids: [usize; 3],
    pub joints: [Idea; 2],
    pub folds: [Idea; 2],
    pub follow: bool,
}

impl Paths {
    // Ok(None) leaves the two-edge reader in charge. A conflict in a
    // relevant longer path must not silently yield a shorter answer.
    pub(super) fn triple(
        &self,
        lines: &[Line],
        q: &Line,
        previous: &[String],
        superseded: Option<&str>,
    ) -> Result<Option<Triple>, ()> {
        if self.0.is_empty() || lines.len() < 3 {
            return Ok(None);
        }
        let mut seen = BTreeSet::new();
        let active = lines
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                statement(s)
                    && Some(s.fragment(&(0..s.words.len()))) != superseded
                    && seen.insert(&s.words)
            })
            .collect::<Vec<_>>();
        let mut result = None;
        for &(i, a) in &active {
            for &(j, b) in &active {
                if i == j {
                    continue;
                }
                let Some(left) = connect(a, b) else { continue };
                if !self.0.contains_key(&left.relation) {
                    continue;
                }
                for &(k, c) in &active {
                    if k == i || k == j {
                        continue;
                    }
                    let Some(right) = connect(b, c) else { continue };
                    if left.relation != right.relation || left.roles[1..] != right.roles[..2] {
                        continue;
                    }
                    let Some(ab) = self.infer(a, b, None, Some(q)) else {
                        continue;
                    };
                    let Some(bc) = self.infer(b, c, None, Some(q)) else {
                        continue;
                    };
                    let follow = ab.follows
                        && bc.follows
                        && matches!(previous, [x,y,z] if x==&a.raw && y==&b.raw && z==&c.raw);
                    if !follow && !ab.asks && !bc.asks {
                        continue;
                    }
                    // Both parenthesizations must independently bind the
                    // same endpoints. Hypothetical edges stay in this scope.
                    let ac = Line::new(&ab.short).map_err(|_| ())?;
                    let bd = Line::new(&bc.short).map_err(|_| ())?;
                    if connect(&ac, c).is_none_or(|f| f.relation != left.relation)
                        || connect(a, &bd).is_none_or(|f| f.relation != left.relation)
                    {
                        return Err(());
                    }
                    let end_left = self.infer(&ac, c, None, Some(q)).ok_or(())?;
                    let end_right = self.infer(a, &bd, None, Some(q)).ok_or(())?;
                    if !(follow || end_left.asks && end_right.asks) {
                        continue;
                    }
                    let roles = [left.roles[0], left.roles[1], left.roles[2], right.roles[2]];
                    let ids = [i, j, k];
                    if result.is_some()
                        || end_left.short != end_right.short
                        || self
                            .0
                            .values()
                            .flatten()
                            .flat_map(|w| &w.insertions)
                            .any(|p| roles[..3].iter().any(|r| r.ends_with(p)))
                        || active.iter().any(|&(n, line)| {
                            !ids.contains(&n)
                                && ([a, b, c].iter().any(|s| super::qualification(s, line))
                                    || (contains(&line.words, &left.relation.0)
                                        && roles.iter().any(|r| contains(&line.words, r))))
                        })
                    {
                        return Err(());
                    }
                    result = Some(Triple {
                        ids,
                        joints: [ab, bc],
                        folds: [end_left, end_right],
                        follow,
                    });
                }
            }
        }
        Ok(result)
    }

    // Rebind only the final endpoint. A second, independent statement in
    // each learning scene must mention the proposed value. During dialogue
    // the value may be new, but both the link and its boundaries must recur.
    pub(super) fn suppose(&self, lines: &[Line], q: &Line) -> Option<(String, [usize; 2], usize)> {
        let mut answer = None;
        for (j, b) in lines.iter().enumerate() {
            if !b.words.first().is_some_and(|w| q.words.contains(w)) {
                continue;
            }
            for (i, a) in lines.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some(c) = connect(a, b) else { continue };
                let Some(learned) = self.0.get(&c.relation) else {
                    continue;
                };
                let Some((boundary, value, text)) = proposed(q, &c) else {
                    continue;
                };
                let support = learned
                    .iter()
                    .filter(|w| w.alternatives.contains(&boundary))
                    .count();
                if support < 2 {
                    continue;
                }
                let [x, y, _] = c.roles;
                // Competing observations, inserted qualifiers and previously
                // observed question fragments are not fresh destinations.
                if answer.is_some()
                    || lines.iter().enumerate().any(|(k, s)| {
                        k != i && k != j && (contains(&s.words, x) || contains(&s.words, y))
                    })
                    || learned.iter().any(|w| {
                        w.insertions
                            .iter()
                            .any(|p| x.ends_with(p) || contains(value, p))
                            || w.questions.iter().any(|old| {
                                w.roles.iter().any(|r| contains(old, r))
                                    && old.iter().any(|t| {
                                        value.contains(t) && !w.roles.iter().any(|r| r.contains(t))
                                    })
                            })
                    })
                {
                    return None;
                }
                let mut result = a.raw.clone();
                let pos = x.len() + c.relation.0.len();
                result.replace_range(a.offsets[pos].start..a.offsets[pos + y.len() - 1].end, text);
                Line::new(&result).ok()?;
                answer = Some((result, [i, j], support));
            }
        }
        answer
    }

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
                let mut alternatives = vec![];
                let mut insertions = vec![];
                let mut questions = vec![];
                for line in lines {
                    if line.raw.ends_with(['?', '？']) {
                        if let Some((boundary, value, _)) = proposed(line, &c) {
                            if lines
                                .iter()
                                .any(|s| eligible(s) && contains(&s.words, value))
                            {
                                alternatives.push(boundary);
                            }
                        } else {
                            questions.push(line.words.clone());
                        }
                    } else if let Some(rest) = line.words.strip_prefix(c.roles[0])
                        && let Some(at) = unique(rest, &c.relation.0)
                        && (1..=3).contains(&at)
                    {
                        insertions.push(rest[..at].to_vec());
                    }
                }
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
                    questions,
                    alternatives,
                    insertions,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Line {
        Line::new(s).unwrap()
    }
    fn paths() -> Paths {
        let mut paths = Paths::default();
        for data in [
            include_str!("../../../../../modelbook/knowledge/listening/paths.json"),
            include_str!("../../../../../modelbook/knowledge/listening/alternatives.json"),
        ] {
            let sets: Vec<Vec<String>> = serde_json::from_str(data).unwrap();
            for s in sets {
                let id = super::super::scene_id(&s);
                if !id.is_multiple_of(5) {
                    paths.learn(id, &s.iter().map(|s| parse(s)).collect::<Vec<_>>());
                }
            }
        }
        paths
    }

    #[test]
    fn changing_a_destination_only_changes_the_supposition() {
        let paths = paths();
        let scene = [
            parse("我的手表在袋子里。"),
            parse("他在收拾衣服。"),
            parse("袋子在卧室里。"),
        ];
        for (query, expected) in [
            ("假如袋子在车厢里呢？", "我的手表在车厢里。"),
            ("你想过没有，要是袋子在候船室里呢？", "我的手表在候船室里。"),
            ("假如袋子在阁楼里，手表会在哪儿？", "我的手表在阁楼里。"),
            ("如果袋子在客厅里，我的手表会在哪儿？", "我的手表在客厅里。"),
        ] {
            let q = parse(query);
            assert!(Paths::default().suppose(&scene, &q).is_none());
            let (text, ids, support) = paths
                .suppose(&scene, &q)
                .unwrap_or_else(|| panic!("{query}"));
            assert_eq!(ids, [0, 2]);
            assert_eq!(text, expected);
            assert!(support >= 2);
            assert!(paths.suppose(&scene[..2], &q).is_none());
            assert!(paths.suppose(&scene[1..], &q).is_none());
            let actual = paths
                .infer(&scene[0], &scene[2], None, Some(&parse("我的手表在哪儿？")))
                .unwrap();
            assert!(actual.asks);
            assert_eq!(actual.short, "我的手表在卧室里。");
        }
    }

    #[test]
    fn no_unbound_disputed_or_interrogative_destination() {
        let paths = paths();
        let mut scene = vec![parse("小刀在笔袋里。"), parse("笔袋在抽屉里。")];
        for q in [
            "笔袋在楼道里吗？",
            "怎么知道笔袋在楼道里呢？",
            "假如笔袋不在楼道里呢？",
            "假如笔袋在哪里呢？",
            "如果笔袋在哪个房间里呢？",
            "要是笔袋在什么地方里呢？",
            "假如书包在楼道里呢？",
            "假如笔袋在抽屉里呢？",
            "假如笔袋在楼道里，毛笔会在哪儿？",
            "假如笔袋在楼道里，小刀不在的话呢？",
            "假如笔袋在楼道里，笔袋还在别处吗？",
        ] {
            assert!(paths.suppose(&scene, &parse(q)).is_none(), "{q}");
        }
        let q = parse("假如笔袋在楼道里呢？");
        assert!(paths.suppose(&scene, &q).is_some());
        for conflict in ["小刀不在笔袋里。", "铅笔在笔袋里。", "笔袋在卧室里。"]
        {
            scene.push(parse(conflict));
            assert!(paths.suppose(&scene, &q).is_none());
            scene.pop();
        }
        scene[0] = parse("小刀不在笔袋里。");
        assert!(paths.suppose(&scene, &q).is_none());
    }
}
