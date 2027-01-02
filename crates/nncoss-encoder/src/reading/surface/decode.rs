//! Advance only the active prefix of the encoder's alternatives. Branches
//! are characters, not token IDs: two unknown glyphs cannot share a suffix.
use super::{Alphabet, CONTEXT, EOS, SEP, UNK};
use nncoss_llm::{Decoder, DecoderSession};
use nncoss_nn::Device;
use nncoss_nn::math::{exp64, ln64};

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Decision {
    pub index: usize,
    /// Actual emitted symbols, including the original spelling of UNK.
    pub text: String,
    /// Generated characters, excluding the prefix, replayed history and EOS.
    pub steps: usize,
    pub forks: usize,
    pub decisions: usize,
    /// Forks compared at phrase level, including ties.
    pub lookahead: usize,
    pub rollovers: usize,
}

const TAIL: usize = 48;
const MAX_BRANCHES: usize = 4;
const EXTRA: usize = 4;

// Keep the entire evidence prefix adjacent to the generation boundary.
// An outer-loop correction is a separate, optional field after BOS.
fn conditioned_prefix(
    alphabet: &Alphabet,
    source: &str,
    feedback: Option<&str>,
    capacity: usize,
) -> Vec<u32> {
    let mut prefix = alphabet.prefix(source);
    let Some(feedback) = feedback else {
        return prefix;
    };
    // Reserve one delimiter and at least one live token in the KV window.
    let limit = capacity.saturating_sub(prefix.len() + 2).min(8);
    let mut signal = feedback
        .chars()
        .filter(|c| c.is_alphanumeric())
        .filter_map(|c| alphabet.ids.get(&c).copied())
        .take(limit)
        .collect::<Vec<_>>();
    if !signal.is_empty() {
        signal.push(SEP);
        prefix.splice(1..1, signal);
    }
    prefix
}

// Mirror the live KV window. Replaying a bounded suffix resets positional
// indices, but always preserves the encoder's original conditioning.
struct Window {
    tokens: Vec<u32>,
    prefix: usize,
    capacity: usize,
    rollovers: usize,
}

impl Window {
    fn new(tokens: Vec<u32>, capacity: usize) -> Result<Self, String> {
        if tokens.is_empty() || tokens.len() >= capacity {
            return Err("表达窗口无法同时容纳前缀和新字符".into());
        }
        Ok(Self {
            prefix: tokens.len(),
            tokens,
            capacity,
            rollovers: 0,
        })
    }

    // The replay excludes the new token. It is always consumed by decode.
    fn push(&mut self, id: u32) -> Option<&[u32]> {
        let full = self.tokens.len() == self.capacity;
        if full {
            let keep = TAIL.min(self.capacity - self.prefix - 1);
            self.tokens.copy_within(self.capacity - keep.., self.prefix);
            self.tokens.truncate(self.prefix + keep);
            self.rollovers += 1;
        }
        let before = self.tokens.len();
        self.tokens.push(id);
        full.then_some(&self.tokens[..before])
    }
}

struct Edge {
    symbol: Option<char>,
    token: u32,
    first: usize,
    after: [u32; EXTRA],
}

#[derive(Default)]
struct Branches {
    edges: Vec<Edge>,
    depth: usize,
}

// Logits from different histories have different normalizers. Use the same
// stable, deterministic arithmetic on all devices, even for a very weak token.
fn log_probability(logits: &[f32], token: u32) -> Result<f64, String> {
    let target = *logits
        .get(token as usize)
        .ok_or("表达词表超出模型输出范围")?;
    let mut high = f32::NEG_INFINITY;
    for &x in logits {
        if !x.is_finite() {
            return Err("表达网络分数非有限".into());
        }
        high = high.max(x);
    }
    let high = f64::from(high);
    let mass = logits
        .iter()
        .map(|&x| exp64(f64::from(x) - high))
        .sum::<f64>();
    Ok((f64::from(target) - high) - ln64(mass))
}

impl Branches {
    fn can_score(&self) -> bool {
        self.edges.len() > 1 && self.edges.iter().all(|e| e.token != UNK)
    }

    fn select(&self, logits: &[f32]) -> Result<Option<usize>, String> {
        self.compare(logits, |_| Ok(0.0))
    }

    // Extend each edge only while every path through that edge agrees. Stop
    // all probes at the shortest known suffix so length cannot bias the vote.
    fn prepare(&mut self, active: &[(usize, &str)], encode: impl Fn(char) -> u32) {
        self.depth = 0;
        if self.edges.len() > MAX_BRANCHES
            || !self.can_score()
            || self.edges.iter().any(|e| e.token == EOS)
        {
            return;
        }
        let mut depth = EXTRA;
        for &(index, text) in active {
            let mut chars = text.chars();
            let symbol = chars.next();
            let edge = self.edges.iter_mut().find(|e| e.symbol == symbol).unwrap();
            for (i, slot) in edge.after.iter_mut().take(depth).enumerate() {
                let token = chars.next().map_or(UNK, &encode);
                if token == UNK || (index != edge.first && token != *slot) {
                    depth = i;
                    break;
                }
                *slot = token;
            }
            if depth == 0 {
                return;
            }
        }
        self.depth = depth;
    }

    fn compare(
        &self,
        logits: &[f32],
        mut continuation: impl FnMut(&Edge) -> Result<f64, String>,
    ) -> Result<Option<usize>, String> {
        if !self.can_score() {
            return Ok(None);
        }
        let mut high = f64::NEG_INFINITY;
        let mut best = None;
        for (i, edge) in self.edges.iter().enumerate() {
            let score = *logits
                .get(edge.token as usize)
                .ok_or("表达词表超出模型输出范围")?;
            if !score.is_finite() {
                return Err("表达网络分数非有限".into());
            }
            // The first-step log normalizer is identical on every edge.
            let score = f64::from(score) + continuation(edge)?;
            if score > high {
                high = score;
                best = Some(i);
            } else if score == high && best == Some(0) {
                // None keeps the encoder's first path without counting a
                // decision. Otherwise keep the earliest winning edge.
                best = None;
            }
        }
        Ok(best)
    }
}

// A lazy trie of borrowed suffixes. Apart from the emitted text, working
// memory is bounded by candidate count even for long singleton paths.
fn walk(
    choices: &[&str],
    encode: impl Fn(char) -> u32,
    mut advance: impl FnMut(Option<u32>, &Branches) -> Result<Option<usize>, String>,
) -> Result<Decision, String> {
    let mut active = choices.iter().copied().enumerate().collect::<Vec<_>>();
    let mut node = Branches::default();
    let mut previous = None;
    let mut result = Decision::default();
    loop {
        node.edges.clear();
        for &(first, text) in &active {
            let symbol = text.chars().next();
            if !node.edges.iter().any(|e| e.symbol == symbol) {
                node.edges.push(Edge {
                    symbol,
                    token: symbol.map_or(EOS, &encode),
                    first,
                    after: [UNK; EXTRA],
                });
            }
        }
        node.prepare(&active, &encode);
        // Advance even at forced edges, including the transition to EOS.
        let choice = advance(previous, &node)?;
        let edge = node.edges.get(choice.unwrap_or(0)).ok_or("没有可用表达")?;
        result.forks += usize::from(node.edges.len() > 1);
        result.decisions += usize::from(choice.is_some());
        let Some(c) = edge.symbol else {
            result.index = edge.first;
            return Ok(result);
        };
        // Stable filtering preserves the encoder's tie-break at every fork.
        active.retain_mut(|(_, text)| {
            if let Some(rest) = text.strip_prefix(c) {
                *text = rest;
                true
            } else {
                false
            }
        });
        previous = Some(edge.token);
        result.text.push(c);
        result.steps += 1;
    }
}

pub(super) fn realize(
    decoder: &Decoder,
    alphabet: &Alphabet,
    device: &Device,
    source: &str,
    choices: &[&str],
    feedback: Option<&str>,
) -> Result<Decision, String> {
    if choices.is_empty() || decoder.config().vocab_size != alphabet.size() {
        return Err("表达候选为空或模型词表不匹配".into());
    }
    let capacity = CONTEXT.min(decoder.config().max_context);
    let mut session = decoder.session(device, capacity)?;
    let capacity = session.capacity().min(capacity);
    let prefix = conditioned_prefix(alphabet, source, feedback, capacity);
    let mut window = Window::new(prefix, capacity)?;
    let mut probe: Option<DecoderSession> = None;
    let mut lookahead = 0;
    let encode = |c| alphabet.ids.get(&c).copied().unwrap_or(UNK);
    let mut result = walk(choices, encode, |previous, node| {
        // Skip the vocabulary projection at forced steps, never the KV update.
        let score = node.can_score();
        if let Some(id) = previous {
            if let Some(replay) = window.push(id) {
                session.reset();
                session.set_compute_logits(false);
                session.prefill(replay)?;
            }
            session.set_compute_logits(score);
            session.decode(id)?;
        } else {
            session.set_compute_logits(score);
            session.prefill(&window.tokens)?;
        }
        if !score {
            return Ok(None);
        }
        let logits = session.last_logits()?;
        let depth = node.depth.min(capacity - window.tokens.len());
        if depth == 0 {
            return node.select(logits);
        }
        // DecoderSession has no portable rewind. Reuse a single scratch KV
        // window, replay only the live prefix once per branch, and never let
        // tentative characters alter feedback, history or rollover counters.
        let scratch = match &mut probe {
            Some(s) => s,
            None => probe.insert(decoder.session(device, capacity)?),
        };
        lookahead += 1;
        node.compare(logits, |edge| {
            scratch.reset();
            scratch.set_compute_logits(false);
            scratch.prefill(&window.tokens)?;
            scratch.set_compute_logits(true);
            let mut prior = edge.token;
            let mut sum = 0.0;
            for &target in &edge.after[..depth] {
                scratch.decode(prior)?;
                sum += log_probability(scratch.last_logits()?, target)?;
                prior = target;
            }
            Ok(sum)
        })
    })?;
    result.rollovers = window.rollovers;
    result.lookahead = lookahead;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = 4;
    const B: u32 = 5;
    const C: u32 = 6;
    const VOCAB: usize = C as usize + 1;

    fn encode(c: char) -> u32 {
        match c {
            '甲' => A,
            '乙' => B,
            '丙' => C,
            _ => UNK,
        }
    }

    #[test]
    fn a_later_word_can_outweigh_the_first_logit() {
        let mut first = [0.; VOCAB];
        first[A as usize] = 0.5;
        let d = walk(&["甲丙乙", "乙丙甲"], encode, |_, node| {
            if !node.can_score() {
                return Ok(None);
            }
            assert_eq!(node.depth, 2);
            assert_eq!(node.select(&first)?, Some(0));
            node.compare(&first, |edge| {
                let [middle, final_id, ..] = edge.after;
                assert_eq!(middle, C);
                let mut last = [0.; VOCAB];
                last[A as usize] = 5.;
                Ok(log_probability(&[0.; VOCAB], middle)? + log_probability(&last, final_id)?)
            })
        })
        .unwrap();
        assert_eq!(d.text, "乙丙甲");
        assert_eq!((d.index, d.steps, d.decisions), (1, 3, 1));
    }

    #[test]
    fn normalization_removes_logit_offsets_and_ties_keep_encoder_order() {
        let d = walk(&["乙丙甲", "甲丙乙"], encode, |_, node| {
            node.compare(&[0.; VOCAB], |edge| {
                let bias = if edge.token == A { 500. } else { -500. };
                log_probability(&[bias; VOCAB], edge.after[0])
            })
        })
        .unwrap();
        assert_eq!((d.index, d.decisions), (0, 0));
        assert!(log_probability(&[f32::NAN, 0.], 1).is_err());
        assert!(log_probability(&[0.], 1).is_err());
    }

    #[test]
    fn ties_keep_the_earliest_winner_even_when_the_first_path_loses() {
        let mut scores = [0.; VOCAB];
        scores[B as usize] = 5.;
        scores[C as usize] = 5.;
        for (paths, expected, decisions) in [
            (["甲", "乙", "丙"], 1, 1),
            (["甲", "丙", "乙"], 1, 1),
            (["乙", "甲", "丙"], 0, 0),
        ] {
            let d = walk(&paths, encode, |_, node| node.select(&scores)).unwrap();
            assert_eq!((d.index, d.decisions), (expected, decisions));
            assert_eq!(d.text, paths[expected]);
        }
    }

    #[test]
    fn sparse_and_nested_paths_only_compare_shared_known_depth() {
        let check = |paths: &[&str], expected: usize| {
            let mut first = true;
            walk(paths, encode, |_, node| {
                if first {
                    assert_eq!(node.depth, expected);
                    first = false;
                }
                node.select(&[0.; VOCAB])
            })
            .unwrap();
        };
        check(&["甲乙丙甲乙丙", "乙甲丙甲乙丙"], EXTRA);
        check(&["甲乙", "乙丙甲乙丙"], 1);
        check(&["甲乙𠮷", "乙甲丙"], 1);
        check(&["甲𠮷乙", "乙甲丙"], 0);
        check(&["甲乙丙", "乙甲乙", "甲乙甲"], 1);
        check(&["甲乙", "甲乙", "乙甲"], 1);
        check(&["", "乙甲"], 0);
        let _ = walk(
            &["1甲", "2甲", "3甲", "4甲", "5甲"],
            u32::from,
            |_, node| {
                assert_eq!(node.depth, 0);
                Ok(None)
            },
        )
        .unwrap();
    }

    #[test]
    fn forced_prefix_and_suffix_advance_the_same_history() {
        let mut history = Vec::new();
        let d = walk(
            &["甲乙", "甲丙", "甲丙甲乙"],
            encode,
            |prev, node| {
                history.extend(prev);
                let mut scores = [0.; VOCAB];
                match history.as_slice() {
                    [A] => scores[C as usize] = 3.,
                    [A, C] => scores[A as usize] = 2.,
                    _ => (),
                }
                node.select(&scores)
            },
        )
        .unwrap();
        assert_eq!(history, [A, C, A, B]);
        assert_eq!(
            d,
            Decision {
                index: 2,
                text: "甲丙甲乙".into(),
                steps: 4,
                forks: 2,
                decisions: 2,
                lookahead: 0,
                rollovers: 0
            }
        );
    }

    #[test]
    fn unknown_edges_do_not_merge_or_outvote_characters() {
        let mut scores = [0.; VOCAB];
        scores[B as usize] = 5.;
        let d = walk(&["𠮷甲", "乙", "龘乙"], encode, |_, n| {
            n.select(&scores)
        })
        .unwrap();
        assert_eq!(
            d,
            Decision {
                text: "𠮷甲".into(),
                steps: 2,
                forks: 1,
                ..Decision::default()
            }
        );
    }

    #[test]
    fn ending_is_a_real_branch_and_duplicates_do_not_vote() {
        let choices = ["甲乙", "甲", "甲"];
        let mut scores = [0.; VOCAB];
        let tie = walk(&choices, encode, |_, n| n.select(&scores)).unwrap();
        assert_eq!(
            tie,
            Decision {
                text: "甲乙".into(),
                steps: 2,
                forks: 1,
                ..Decision::default()
            }
        );
        scores[EOS as usize] = 4.;
        let shorter = walk(&choices, encode, |_, n| n.select(&scores)).unwrap();
        assert_eq!(
            shorter,
            Decision {
                index: 1,
                text: "甲".into(),
                steps: 1,
                forks: 1,
                decisions: 1,
                lookahead: 0,
                rollovers: 0
            }
        );
        scores[EOS as usize] = f32::NAN;
        assert!(walk(&choices, encode, |_, n| n.select(&scores)).is_err());
    }

    #[test]
    fn feedback_precedes_intact_evidence_and_survives_rollover() {
        let alphabet = Alphabet::learn(["甲乙丙丁。"].into_iter(), 16);
        let source = "甲乙".repeat(18);
        let original = alphabet.prefix(&source);
        let prefix = |signal, capacity| conditioned_prefix(&alphabet, &source, signal, capacity);
        assert_eq!(prefix(None, CONTEXT), original);
        assert_eq!(prefix(Some("𠮷。"), CONTEXT), original);
        assert_eq!(prefix(Some("丙丁"), original.len() + 2), original);
        let amended = prefix(Some("丙𠮷丁。丙丁丙丁丙丁甲乙"), CONTEXT);
        assert_eq!(amended[0], original[0]);
        assert_eq!(amended[1..9], alphabet.encode("丙丁丙丁丙丁丙丁"));
        assert_eq!(amended[9], SEP);
        assert_eq!(amended[10..], original[1..]);
        let mut window = Window::new(amended.clone(), CONTEXT).unwrap();
        for _ in amended.len()..CONTEXT {
            assert!(window.push(A).is_none());
        }
        let replay = window.push(B).unwrap();
        assert_eq!(replay[..amended.len()], amended);
    }

    #[test]
    fn replay_preserves_the_prefix_and_exact_tail_before_the_next_character() {
        let prefix = vec![0, C, 3];
        let mut window = Window::new(prefix.clone(), CONTEXT).unwrap();
        let mut consumed = Vec::new();
        for id in 100..1100 {
            if let Some(replay) = window.push(id) {
                assert_eq!(&replay[..prefix.len()], &prefix);
                assert_eq!(&replay[prefix.len()..], &consumed[consumed.len() - TAIL..]);
            }
            consumed.push(id);
            assert_eq!(window.tokens.last(), Some(&id));
            assert!(window.tokens.len() <= CONTEXT);
        }
        assert_eq!(
            window.rollovers,
            (consumed.len() - (CONTEXT - prefix.len())).div_ceil(CONTEXT - prefix.len() - TAIL)
        );
        assert!(Window::new(vec![0, 3], 2).is_err());
    }

    #[test]
    fn deep_common_prefix_reaches_a_real_fork_after_many_windows() {
        let long = "甲".repeat(100_000);
        let mut window = Window::new(vec![0, 3], CONTEXT).unwrap();
        let mut scores = [0.; VOCAB];
        scores[C as usize] = 1.;
        let d = walk(
            &[&format!("{long}乙"), &format!("{long}丙")],
            encode,
            |prev, node| {
                if let Some(id) = prev {
                    let _ = window.push(id);
                }
                node.select(&scores)
            },
        )
        .unwrap();
        assert!(window.rollovers > 1000);
        assert_eq!(window.tokens.last(), Some(&C));
        assert_eq!(d.text, format!("{long}丙"));
        assert_eq!((d.index, d.steps, d.forks, d.decisions), (1, 100_001, 1, 1));
    }
}
