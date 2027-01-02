//! Advance only the active prefix of the encoder's alternatives. Branches
//! are characters, not token IDs: two unknown glyphs cannot share a suffix.
use super::{Alphabet, CONTEXT, EOS, SEP, UNK};
use nncoss_llm::Decoder;
use nncoss_nn::Device;

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Decision {
    pub index: usize,
    /// Actual emitted symbols, including the original spelling of UNK.
    pub text: String,
    /// Generated characters, excluding the prefix, replayed history and EOS.
    pub steps: usize,
    pub forks: usize,
    pub decisions: usize,
    pub rollovers: usize,
}

const TAIL: usize = 48;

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
}

#[derive(Default)]
struct Branches(Vec<Edge>);

impl Branches {
    fn can_score(&self) -> bool {
        self.0.len() > 1 && self.0.iter().all(|e| e.token != UNK)
    }

    fn select(&self, logits: &[f32]) -> Result<Option<usize>, String> {
        if !self.can_score() {
            return Ok(None);
        }
        let mut high = f32::NEG_INFINITY;
        let mut best = None;
        for (i, edge) in self.0.iter().enumerate() {
            let score = *logits
                .get(edge.token as usize)
                .ok_or("表达词表超出模型输出范围")?;
            if !score.is_finite() {
                return Err("表达网络分数非有限".into());
            }
            if score > high {
                high = score;
                best = Some(i);
            } else if score == high {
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
        node.0.clear();
        for &(first, text) in &active {
            let symbol = text.chars().next();
            if !node.0.iter().any(|e| e.symbol == symbol) {
                node.0.push(Edge {
                    symbol,
                    token: symbol.map_or(EOS, &encode),
                    first,
                });
            }
        }
        // Advance even at forced edges, including the transition to EOS.
        let choice = advance(previous, &node)?;
        let edge = node.0.get(choice.unwrap_or(0)).ok_or("没有可用表达")?;
        result.forks += usize::from(node.0.len() > 1);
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
        if score {
            node.select(session.last_logits()?)
        } else {
            Ok(None)
        }
    })?;
    result.rollovers = window.rollovers;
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
