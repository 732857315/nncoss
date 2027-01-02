//! Read a path through the encoder's alternatives. Branches are characters,
//! not token IDs: two out-of-vocabulary characters must never share a suffix.
use super::{Alphabet, CONTEXT, EOS, UNK};
use nncoss_llm::Decoder;
use nncoss_nn::Device;

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Decision {
    pub index: usize,
    /// Characters consumed after the prefix, excluding EOS.
    pub steps: usize,
    pub forks: usize,
    pub decisions: usize,
}

#[derive(Default)]
struct Trie(Vec<Edge>);

struct Edge {
    symbol: Option<char>,
    token: u32,
    first: usize,
    tail: Trie,
}

impl Trie {
    fn insert(&mut self, index: usize, text: &str, ids: &[u32]) -> Result<(), String> {
        if text.chars().count() != ids.len() || ids.contains(&EOS) {
            return Err("表达字符与词表编码不一致".into());
        }
        let mut node = self;
        for (symbol, token) in text
            .chars()
            .map(Some)
            .zip(ids.iter().copied())
            .chain([(None, EOS)])
        {
            let i = match node.0.iter().position(|e| e.symbol == symbol) {
                Some(i) => i,
                None => {
                    node.0.push(Edge {
                        symbol,
                        token,
                        first: index,
                        tail: Trie::default(),
                    });
                    node.0.len() - 1
                }
            };
            node = &mut node.0[i].tail;
        }
        Ok(())
    }

    fn can_score(&self) -> bool {
        self.0.len() > 1 && self.0.iter().all(|e| e.token != UNK)
    }

    // Insertion order retains the encoder's preference at every prefix.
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

    fn walk(
        &self,
        mut advance: impl FnMut(Option<u32>, &Trie) -> Result<Option<usize>, String>,
    ) -> Result<Decision, String> {
        let mut node = self;
        let mut previous = None;
        let mut result = Decision::default();
        loop {
            // Advance even at forced edges, including the transition to EOS.
            let choice = advance(previous, node)?;
            let edge = node.0.get(choice.unwrap_or(0)).ok_or("没有可用表达")?;
            result.forks += usize::from(node.0.len() > 1);
            result.decisions += usize::from(choice.is_some());
            if edge.symbol.is_none() {
                result.index = edge.first;
                return Ok(result);
            }
            previous = Some(edge.token);
            result.steps += 1;
            node = &edge.tail;
        }
    }
}

pub(super) fn realize(
    decoder: &Decoder,
    alphabet: &Alphabet,
    device: &Device,
    source: &str,
    choices: &[&str],
) -> Result<Decision, String> {
    if choices.is_empty() || decoder.config().vocab_size != alphabet.size() {
        return Err("表达候选为空或模型词表不匹配".into());
    }
    let prefix = alphabet.prefix(source);
    let capacity = CONTEXT.min(decoder.config().max_context);
    let mut trie = Trie::default();
    for (index, text) in choices.iter().enumerate() {
        if prefix.len() + text.chars().count() >= capacity {
            // Truncation could remove a branch and fabricate a preference.
            return Ok(Decision::default());
        }
        trie.insert(index, text, &alphabet.encode(text))?;
    }
    let mut session = decoder.session(device, capacity)?;
    trie.walk(|previous, node| {
        // Skip the vocabulary projection at forced steps, never the KV update.
        let score = node.can_score();
        session.set_compute_logits(score);
        if let Some(id) = previous {
            session.decode(id)?;
        } else {
            session.prefill(&prefix)?;
        }
        if score {
            node.select(session.last_logits()?)
        } else {
            Ok(None)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = if EOS > UNK { EOS + 1 } else { UNK + 1 };
    const B: u32 = A + 1;
    const C: u32 = B + 1;
    const VOCAB: usize = C as usize + 1;

    #[test]
    fn forced_prefix_and_suffix_advance_the_same_history() {
        let mut tree = Trie::default();
        tree.insert(0, "甲乙", &[A, B]).unwrap();
        tree.insert(1, "甲丙", &[A, C]).unwrap();
        tree.insert(2, "甲丙甲乙", &[A, C, A, B]).unwrap();
        let mut history = Vec::new();
        let d = tree
            .walk(|prev, node| {
                history.extend(prev);
                let mut scores = [0.; VOCAB];
                match history.as_slice() {
                    [A] => scores[C as usize] = 3.,
                    [A, C] => scores[A as usize] = 2.,
                    _ => (),
                }
                node.select(&scores)
            })
            .unwrap();
        assert_eq!(history, [A, C, A, B]);
        assert_eq!(
            d,
            Decision {
                index: 2,
                steps: 4,
                forks: 2,
                decisions: 2
            }
        );
    }

    #[test]
    fn unknown_edges_do_not_merge_or_outvote_characters() {
        let mut tree = Trie::default();
        tree.insert(0, "𠮷甲", &[UNK, A]).unwrap();
        tree.insert(1, "乙", &[B]).unwrap();
        tree.insert(2, "龘乙", &[UNK, B]).unwrap();
        let mut scores = [0.; VOCAB];
        scores[B as usize] = 5.;
        let d = tree.walk(|_, n| n.select(&scores)).unwrap();
        assert_eq!(
            d,
            Decision {
                index: 0,
                steps: 2,
                forks: 1,
                decisions: 0
            }
        );
    }

    #[test]
    fn ending_is_a_real_branch_and_duplicates_do_not_vote() {
        let mut tree = Trie::default();
        tree.insert(0, "甲乙", &[A, B]).unwrap();
        tree.insert(1, "甲", &[A]).unwrap();
        tree.insert(2, "甲", &[A]).unwrap();
        let mut scores = [0.; VOCAB];
        let tie = tree.walk(|_, n| n.select(&scores)).unwrap();
        assert_eq!(
            tie,
            Decision {
                index: 0,
                steps: 2,
                forks: 1,
                decisions: 0
            }
        );
        scores[EOS as usize] = 4.;
        let shorter = tree.walk(|_, n| n.select(&scores)).unwrap();
        assert_eq!(
            shorter,
            Decision {
                index: 1,
                steps: 1,
                forks: 1,
                decisions: 1
            }
        );
        scores[EOS as usize] = f32::NAN;
        assert!(tree.walk(|_, n| n.select(&scores)).is_err());
    }
}
