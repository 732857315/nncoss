//! The encoder owns the evidence and allowed wordings. The causal decoder
//! receives a short semantic prefix and emits characters along those paths.
mod decode;

use super::relay;
use nncoss_llm::{Decoder, Model};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

/// The last public utterance is a signal for the next review, never a
/// premise in the reader's passage or an item in its rehearsal set.
#[derive(Clone, Default)]
pub(super) struct Spoken {
    reply: Option<String>,
    question: Option<String>,
}

impl Spoken {
    pub(super) fn record(&mut self, turn: &super::Turn) {
        if turn.reply.is_some() || turn.question.is_some() {
            self.reply.clone_from(&turn.reply);
            self.question.clone_from(&turn.question);
        }
    }
    pub(super) fn last(&self) -> (Option<&str>, Option<&str>) {
        (self.reply.as_deref(), self.question.as_deref())
    }
    fn repeated(&self, text: &str) -> bool {
        [self.reply.as_deref(), self.question.as_deref()].contains(&Some(text))
    }
}

pub const CONTEXT: usize = 128;
const BOS: u32 = 0;
pub const EOS: u32 = 1;
pub const UNK: u32 = 2;
const SEP: u32 = 3;
const RESERVED: usize = 4;
const MAX_VOCAB: usize = 4096;

pub fn is_audit(lines: &[String]) -> bool {
    relay::scene_id(lines).is_multiple_of(5)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Alphabet {
    version: u8,
    ids: BTreeMap<char, u32>,
}

impl Alphabet {
    pub fn learn<'a>(sentences: impl Iterator<Item = &'a str>, limit: usize) -> Self {
        let mut counts = BTreeMap::new();
        for c in sentences.flat_map(str::chars) {
            *counts.entry(c).or_insert(0usize) += 1;
        }
        let mut ranked = counts.into_iter().collect::<Vec<_>>();
        ranked.sort_unstable_by_key(|&(c, n)| (std::cmp::Reverse(n), c));
        let ids = ranked
            .into_iter()
            .take(limit.min(MAX_VOCAB).saturating_sub(RESERVED))
            .enumerate()
            .map(|(i, (c, _))| (c, (i + RESERVED) as u32))
            .collect();
        Self { version: 1, ids }
    }

    pub fn size(&self) -> usize {
        self.ids.len() + RESERVED
    }
    pub fn encode(&self, s: &str) -> Vec<u32> {
        s.chars()
            .map(|c| self.ids.get(&c).copied().unwrap_or(UNK))
            .collect()
    }

    // Preserve the order and endpoints of up to sixteen known symbols from
    // the encoder's selected evidence. Never feed a reference answer here.
    pub fn prefix(&self, source: &str) -> Vec<u32> {
        let content = source
            .chars()
            .filter(|c| c.is_alphanumeric())
            .filter_map(|c| self.ids.get(&c).copied())
            .collect::<Vec<_>>();
        let mut prefix = vec![BOS];
        if content.len() <= 16 {
            prefix.extend(content);
        } else {
            prefix.extend((0..16).map(|i| content[i * (content.len() - 1) / 15]));
        }
        prefix.push(SEP);
        prefix
    }

    fn valid(&self) -> bool {
        let mut ids = self.ids.values().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        self.version == 1
            && self.size() <= MAX_VOCAB
            && !ids.is_empty()
            && ids.into_iter().eq(RESERVED as u32..self.size() as u32)
    }
}

pub(super) struct Surface {
    alphabet: Alphabet,
    decoder: Decoder,
}

impl Surface {
    pub(super) fn from_bytes(alphabet: &[u8], weights: &[u8]) -> Result<Self, String> {
        if alphabet.len() > 131072 || weights.len() > 1048576 {
            return Err("表达模型超过容量限制".into());
        }
        let alphabet: Alphabet = serde_json::from_slice(alphabet).map_err(|e| e.to_string())?;
        let config = nncoss_llm::read_header(weights).map_err(|e| e.to_string())?;
        if !alphabet.valid()
            || config.vocab_size != alphabet.size()
            || config.max_context != CONTEXT
            || config.layer_count != 1
            || config.hidden_size != 32
            || config.intermediate_size != 64
            || config.head_count != 2
            || config.kv_head_count != 2
            || config.head_dim != 16
            || !config.tied_embeddings
            || !config.qk_norm
            || config.quantized
            || config.int8
        {
            return Err("表达模型与字符表或网络结构不匹配".into());
        }
        let model = Model::from_bytes(weights).map_err(|e| e.to_string())?;
        Ok(Self {
            alphabet,
            decoder: Decoder::new(Arc::new(model)),
        })
    }

    pub(super) fn realize(
        &self,
        encoder: &super::Reader,
        device: &nncoss_nn::Device,
        source: &str,
        choices: &[&str],
    ) -> Result<(usize, serde_json::Value), String> {
        use crate::{conversation::features, dialogue::phones::read};
        let decode = |paths: &[&str], feedback: Option<&str>| {
            decode::realize(
                &self.decoder,
                &self.alphabet,
                device,
                source,
                paths,
                feedback,
            )
        };
        let d = decode(choices, None)?;
        if choices.get(d.index).copied() != Some(&d.text) {
            return Err("解码输出偏离证据路径".into());
        }
        // The outer loop reads the emitted symbols, not the planned answer.
        // Compare the same encoder on the emission and on its own preference.
        // Suppress exact-match bonuses: otherwise any literal copy wins.
        let evidence = read(source);
        let row = |s: &str| {
            let mut r = features(&evidence, &read(s));
            r[3] = r[0].min(r[2]);
            r[6] = 0;
            r[7] = 0;
            r
        };
        let first = row(&d.text);
        // Even when both networks start with the same choice, compare it
        // against the best *other* attested wording, never against itself.
        let reference = choices.iter().position(|&s| s != d.text);
        let comparison =
            reference.map_or_else(|| vec![d.text.as_str()], |i| vec![&d.text, choices[i]]);
        let focus = encoder.attend(source, &comparison, device)?;
        let values = &focus.scores;
        let repeated = encoder.spoken.repeated(&d.text);
        let dropped =
            reference.is_some_and(|i| first[2] < row(choices[i])[2] && values[0] < values[1]);
        let mut selected = d.index;
        let mut emitted = d.text.clone();
        let mut retry_steps = 0;
        let mut passes = 1;
        let mut lookahead = d.lookahead;
        let mut stop = "stable";
        let mut reviews = vec![focus.trace];
        // A rejected path is consumed, so the two networks can never ping
        // pong between wordings. Cap extra work even on very large pools.
        if d.decisions > 0 && (repeated || dropped) {
            let mut pool = choices
                .iter()
                .enumerate()
                .filter(|(i, s)| *i != d.index && !encoder.spoken.repeated(s))
                .collect::<Vec<_>>();
            stop = "exhausted";
            while !pool.is_empty() {
                if passes >= 4 {
                    stop = "budget";
                    break;
                }
                let alternatives = pool.iter().map(|(_, s)| **s).collect::<Vec<_>>();
                let retry = decode(&alternatives, Some(&emitted))?;
                let (index, path) = pool.remove(retry.index);
                if *path != retry.text {
                    return Err("复核输出偏离证据路径".into());
                }
                passes += 1;
                retry_steps += retry.steps;
                lookahead += retry.lookahead;
                emitted = retry.text;
                let check = row(&emitted);
                let review = encoder.attend(source, &[&d.text, &emitted], device)?;
                let scores = review.scores;
                reviews.push(review.trace);
                if check[2] >= first[2]
                    && scores[1] >= scores[0]
                    && (repeated || scores[1] > scores[0])
                {
                    selected = index;
                    stop = "accepted";
                    break;
                }
            }
        }
        Ok((
            selected,
            serde_json::json!({"steps":d.steps,"forks":d.forks,"decisions":d.decisions,
            "lookahead":lookahead,"stop":"end_of_path","choices":choices.len(),"selected":selected,"rollovers":d.rollovers,
            "review":{"initial":d.index,"width":encoder.dialogue.width(),
                "reference":reference,"alignment":values,"repeated":repeated,"dropped":dropped,
                "encoder":reviews,"passes":passes,"stop":stop,"revised":selected!=d.index,
                "retry_steps":retry_steps}}),
        ))
    }
}

impl super::Reader {
    /// Attach external expression weights. No material or decoder weights
    /// are included in the numerical reading checkpoint.
    pub fn attach_surface(&mut self, alphabet: &[u8], weights: &[u8]) -> Result<(), String> {
        self.surface = Some(Arc::new(Surface::from_bytes(alphabet, weights)?));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(feature = "surface-training", not(target_arch = "wasm32")))]
    #[test]
    fn decoder_rolls_real_kv_without_mutating_the_snapshot() {
        use nncoss_train::{Params, Shape};
        let abc = Alphabet::learn(["青石小路"].into_iter(), 16);
        let shape = Shape {
            hidden: 32,
            layers: 1,
            heads: 2,
            kv_heads: 2,
            head_dim: 16,
            intermediate: 64,
        };
        let mut weights = vec![];
        Params::init(shape.config(abc.size(), CONTEXT), 42)
            .write(nncoss_llm::WritePrecision::F32, &mut weights)
            .unwrap();
        let mut reader = super::super::Reader::default();
        let before = serde_json::to_vec(&reader).unwrap();
        reader
            .attach_surface(&serde_json::to_vec(&abc).unwrap(), &weights)
            .unwrap();
        let model = reader.surface.as_ref().unwrap();
        let common = "青石".repeat(154);
        let a = format!("{common}小");
        let b = format!("{common}路");
        let run = || {
            model
                .realize(&reader, &nncoss_nn::Device::Cpu, "青石", &[&a, &b])
                .unwrap()
        };
        let result = run();
        assert_eq!(result, run());
        assert_eq!(result.1["steps"], 309);
        assert_eq!(result.1["decisions"], 1);
        assert!(result.1["rollovers"].as_u64().unwrap() > 1);
        assert_eq!(result.1["review"]["passes"], 1);
        assert_ne!(
            result.1["review"]["initial"],
            result.1["review"]["reference"]
        );
        let paths = ["青石小", "青石路"];
        let initial = model
            .realize(&reader, &nncoss_nn::Device::Cpu, "青石", &paths)
            .unwrap();
        let mut other = reader.clone();
        other.spoken.reply = Some(paths[initial.0].to_owned());
        let revised = model
            .realize(&other, &nncoss_nn::Device::Cpu, "青石", &paths)
            .unwrap();
        assert_eq!(revised.1["review"]["passes"], 2);
        assert_eq!(revised.1["review"]["revised"], true);
        assert_ne!(initial.0, revised.0);
        assert_eq!(serde_json::to_vec(&other).unwrap(), before);
        assert_eq!(serde_json::to_vec(&reader).unwrap(), before);
    }
    #[test]
    fn prefix_is_bounded_and_vocab_is_repeatable() {
        let a = Alphabet::learn(["甲乙丙", "乙女"].into_iter(), 7);
        let b = Alphabet::learn(["乙女", "甲乙丙"].into_iter(), 7);
        assert!(a.valid());
        assert_eq!(a.encode("甲乙丙女"), b.encode("甲乙丙女"));
        assert_eq!(a.encode("🦊"), [UNK]);
        let p = a.prefix(&"乙".repeat(240));
        assert_eq!((p.len(), p[0], p[17]), (18, BOS, SEP));
        assert_eq!(a.prefix("🦊"), [BOS, SEP]);
        assert!(Surface::from_bytes(b"{}", b"").is_err());
    }
}
