//! Pairs of expressions observed between identical surroundings. This is a
//! hypothesis about usage, not proof that the expressions mean the same thing.
use super::Line;
use std::{
    collections::BTreeMap,
    hash::{DefaultHasher, Hash, Hasher},
};

type Pair = [String; 2];
type Context = [u64; 2];

#[derive(Default, Clone)]
pub(super) struct Phrasing {
    // Retain phrase pairs and fingerprints of their surroundings, not stories.
    observations: BTreeMap<Pair, Vec<Context>>,
}

fn fingerprint(words: &[String]) -> u64 {
    let mut h = DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

// A single token-aligned occurrence, including in the reverse direction.
fn replace(line: &Line, from: &str, to: &str) -> Option<String> {
    let at = line.raw.find(from)?;
    if line.raw.rfind(from)? != at
        || line.raw.contains(to)
        || !line.offsets.iter().any(|r| r.start == at)
        || !line.offsets.iter().any(|r| r.end == at + from.len())
    {
        return None;
    }
    let mut text = line.raw.clone();
    text.replace_range(at..at + from.len(), to);
    Some(text)
}

fn observe(a: &Line, b: &Line) -> Option<(Pair, Context)> {
    let (x, y) = (&a.words, &b.words);
    let l = x.iter().zip(y).take_while(|(a, b)| a == b).count();
    let r = x
        .iter()
        .rev()
        .zip(y.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    // An insertion or deletion leaves an empty middle. Shared tokens in
    // the middle could hide multiple independent changes, so abstain.
    if l + r >= x.len().min(y.len())
        || x.len().max(y.len()) - l - r > 8
        || super::strength(&x[..l]) < 2
        || super::strength(&x[x.len() - r..]) < 2
        || x[l..x.len() - r]
            .iter()
            .any(|w| y[l..y.len() - r].contains(w))
    {
        return None;
    }
    let p = a.fragment(&(l..x.len() - r));
    let q = b.fragment(&(l..y.len() - r));
    if [p, q].iter().any(|v| {
        !(2..=24).contains(&v.chars().count()) || !v.chars().all(|c| c.is_alphabetic() || c == ' ')
    }) || replace(a, p, q)? != b.raw
        || replace(b, q, p)? != a.raw
    {
        return None;
    }
    let mut pair = [p.to_owned(), q.to_owned()];
    pair.sort();
    Some((pair, [fingerprint(&x[..l]), fingerprint(&x[x.len() - r..])]))
}

fn observations(lines: &[Line]) -> Vec<(Pair, Context)> {
    let mut result = Vec::new();
    if !(2..=8).contains(&lines.len()) {
        return result;
    }
    for (i, a) in lines.iter().enumerate() {
        for b in &lines[i + 1..] {
            if super::eligible(a)
                && super::eligible(b)
                && let Some(observation) = observe(a, b)
            {
                result.push(observation);
            }
        }
    }
    result.sort();
    result
}

impl Phrasing {
    pub(super) fn learn(&mut self, lines: &[Line]) {
        // At most one observation per pair and scene, independent of line order.
        let mut scene = observations(lines);
        scene.dedup_by(|a, b| a.0 == b.0);
        for (pair, context) in scene {
            if self.observations.len() >= 256 && !self.observations.contains_key(&pair) {
                continue;
            }
            let seen = self.observations.entry(pair).or_default();
            if seen.len() < 16
                && seen
                    .iter()
                    .all(|c| c[0] != context[0] && c[1] != context[1])
            {
                seen.push(context);
            }
        }
    }

    // Exclude even matching contexts learned from copies of this material.
    // Leave the live index intact for other scenes and ordinary conversation.
    pub(super) fn without(&self, lines: &[Line]) -> Self {
        let mut other = self.clone();
        for (pair, context) in observations(lines) {
            if let Some(seen) = other.observations.get_mut(&pair) {
                seen.retain(|c| *c != context);
            }
        }
        other
    }

    // Do not choose between several attested readings of the same phrase.
    fn supported(&self) -> impl Iterator<Item = (&Pair, usize)> {
        let pairs = self.observations.iter().filter(|(_, v)| v.len() >= 2);
        let mut degree = BTreeMap::new();
        for (pair, _) in pairs.clone() {
            for part in pair {
                *degree.entry(part).or_insert(0) += 1;
            }
        }
        pairs.filter_map(move |(pair, v)| {
            pair.iter()
                .all(|p| degree[p] == 1)
                .then_some((pair, v.len()))
        })
    }

    pub(super) fn len(&self) -> usize {
        self.supported().count()
    }

    pub(super) fn alternatives(&self, source: &Line) -> Vec<(String, usize)> {
        if !super::eligible(source) {
            return vec![];
        }
        let mut candidates = Vec::new();
        for ([a, b], count) in self.supported() {
            for (from, to) in [(a, b), (b, a)] {
                if let Some(text) = replace(source, from, to)
                    && let Ok(line) = Line::new(&text)
                    && replace(&line, to, from).as_deref() == Some(source.raw.as_str())
                {
                    candidates.push((text, count));
                }
            }
        }
        candidates.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        candidates.truncate(8);
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(s: &str) -> Line {
        Line::new(s).unwrap()
    }

    #[test]
    fn requires_distinct_surroundings_and_reverses_on_a_fresh_story() {
        let mut p = Phrasing::default();
        let mut scene = [line("青禾只好改乘汽车。"), line("青禾不得不改乘汽车。")];
        p.learn(&scene);
        scene.reverse();
        p.learn(&scene);
        p.learn(&[line("米娅只好改乘汽车。"), line("米娅不得不改乘汽车。")]);
        assert_eq!(p.len(), 0);
        p.learn(&[line("凌山不得不走楼梯。"), line("凌山只好走楼梯。")]);
        assert_eq!(p.len(), 1);
        let a = "雨越下越大，小何只好留下看店。";
        let b = "雨越下越大，小何不得不留下看店。";
        assert!(p.without(&scene).alternatives(&line(a)).is_empty());
        assert_eq!(p.alternatives(&line(a)), [(b.to_owned(), 2)]);
        assert_eq!(p.alternatives(&line(b)), [(a.to_owned(), 2)]);
        assert!(p.alternatives(&line("只好说只好。")).is_empty());
        assert!(p.alternatives(&line("只好还是不得不？")).is_empty());
        p.learn(&[line("白云只好回家。"), line("白云准备回家。")]);
        p.learn(&[line("黄河只好下车。"), line("黄河准备下车。")]);
        assert_eq!(p.len(), 0);
        assert!(p.alternatives(&line(a)).is_empty());
    }

    #[test]
    fn skips_insertions_and_separate_changes() {
        for (a, b) in [
            ("小雨愿意坐车。", "小雨不愿意坐车。"),
            ("黄河只好等车回家。", "黄河不得不等车不回家。"),
            ("小河正好有两张船票。", "小河正好有3张船票。"),
            ("周末只好坐船。", "周末不得不坐船！"),
        ] {
            assert!(observe(&line(a), &line(b)).is_none());
        }
    }

    #[test]
    fn english_does_not_replace_inside_a_word() {
        let mut p = Phrasing::default();
        p.learn(&[line("We found big boats."), line("We found large boats.")]);
        p.learn(&[line("She wants large mugs."), line("She wants big mugs.")]);
        assert_eq!(
            p.alternatives(&line("He likes big hats.")),
            [("He likes large hats.".into(), 2)]
        );
        assert!(p.alternatives(&line("He likes bigger hats.")).is_empty());
    }
}
