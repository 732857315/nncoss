//! Optional native open expression. Both pretrained branches retain their
//! causal attention masks. The reader supplies the evidence and controls
//! candidate selection. Neither network supplies a completed answer.
mod gate;

use super::{Turn, host::materials::regular_file};
use crate::Brain;
use gate::Row;
use nncoss_llm::{Decoder, DecoderSession};
use nncoss_nn::{ChatFormat, ChatMessage, Device, Source, tokenizer::Tokenizer};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::Read,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

const CONTEXT: usize = 1024;
const TOP: usize = 8;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    gpu: bool,
    guide: String,
    limit: usize,
}

pub struct Joint {
    device: Device,
    judge: Decoder,
    voice: Decoder,
    tokenizer: Tokenizer,
    format: ChatFormat,
    eos: Vec<u32>,
    gate: Brain,
    settings: Settings,
}

#[derive(Default)]
pub(super) struct Dialogue {
    pairs: VecDeque<(String, String)>,
}

impl Dialogue {
    pub(super) fn remember(&mut self, user: &str, answer: String) {
        if user.len() > 2048 {
            self.pairs.clear();
            return;
        }
        if self.pairs.len() >= 6 {
            self.pairs.pop_front();
        }
        self.pairs
            .push_back((user.to_owned(), answer.chars().take(320).collect()));
    }
}

struct Options {
    ids: Vec<u32>,
    rows: Vec<Row>,
}

fn strongest(scores: &[f32]) -> Result<Vec<u32>, String> {
    let mut best = Vec::<u32>::with_capacity(TOP + 1);
    let mut floor = f32::NEG_INFINITY;
    for (i, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            return Err("候选分数非有限".into());
        }
        if score <= floor {
            continue;
        }
        let at = best.partition_point(|&j| scores[j as usize] >= score);
        best.insert(at, i as u32);
        if best.len() >= TOP {
            best.truncate(TOP);
            floor = scores[*best.last().unwrap() as usize];
        }
    }
    if best.is_empty() {
        return Err("空词表".into());
    }
    Ok(best)
}

fn repeating(emitted: &[u32], token: u32) -> bool {
    let Some(prefix) = emitted.get(emitted.len().saturating_sub(3)..) else {
        return false;
    };
    prefix.len() == 3
        && emitted
            .windows(4)
            .any(|s| &s[..3] == prefix && s[3] == token)
}

fn options(
    a: &[f32],
    b: &[f32],
    emitted: &[u32],
    focus: &[u32],
    evidence: &[u32],
) -> Result<Options, String> {
    if a.len() != b.len() {
        return Err("评分分支与表达分支维度不同".into());
    }
    let mut ids = strongest(a)?;
    let proposals = strongest(b)?;
    let (first, second) = (ids[0], proposals[0]);
    for i in proposals {
        if !ids.contains(&i) {
            ids.push(i);
        }
    }
    let mut rows = Vec::with_capacity(ids.len());
    let next = focus.strip_prefix(emitted).and_then(|s| s.first()).copied();
    let flag = |x| if x { 32 } else { 0 };
    for &id in &ids {
        let closeness = |logits: &[f32], top: u32| {
            (32.0 - 4.0 * (logits[top as usize] - logits[id as usize]))
                .clamp(0., 32.)
                .round() as i16
        };
        let x = closeness(a, first);
        let y = closeness(b, second);
        rows.push([
            x,
            y,
            flag(first == id),
            flag(second == id),
            flag(Some(id) == next),
            flag(!repeating(emitted, id)),
            x.min(y),
            flag(evidence.contains(&id) && !emitted.contains(&id)),
        ]);
    }
    Ok(Options { ids, rows })
}

struct Pair {
    judge: DecoderSession,
    voice: DecoderSession,
}

impl Pair {
    fn next(&mut self, id: u32) -> Result<(), String> {
        self.judge.decode(id)?;
        self.voice.decode(id)
    }
    fn candidates(
        &self,
        emitted: &[u32],
        focus: &[u32],
        evidence: &[u32],
    ) -> Result<Options, String> {
        options(
            self.judge.last_logits()?,
            self.voice.last_logits()?,
            emitted,
            focus,
            evidence,
        )
    }
}

fn read_file<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let mut data = Vec::new();
    regular_file(path)
        .and_then(|f| f.take(65537).read_to_end(&mut data))
        .map_err(|e| e.to_string())?;
    if data.len() > 65536 {
        return Err("联合权重配置超过 64 KiB".into());
    }
    serde_json::from_slice(&data).map_err(|e| e.to_string())
}

impl Joint {
    pub fn open(dir: &Path) -> Result<Option<Arc<Self>>, String> {
        let path = dir.join("joint.json");
        match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Ok(m) if m.is_file() => (),
            _ => return Err("联合表达配置不可读".into()),
        }
        let settings: Settings = read_file(&path)?;
        if !(8..=160).contains(&settings.limit) || settings.guide.len() > 1024 {
            return Err("联合表达位置预算或指导长度无效".into());
        }
        let path = dir.join("joint.weights");
        let gate: Brain = match path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => gate::initial(),
            Ok(m) if m.is_file() => read_file(&path)?,
            _ => return Err("联合投影不可读".into()),
        };
        gate.validate()?;
        let device = if settings.gpu {
            Device::gpu()?
        } else {
            Device::Cpu
        };
        let load = |name: &str| -> Result<_, String> {
            let file = dir.join(name);
            drop(regular_file(&file).map_err(|e| e.to_string())?);
            let src = Source::open(&file)?;
            let (net, mut tok, stop) = nncoss_llm::load_any(&src, None)?;
            tok.with_padding(None);
            tok.with_truncation(None).map_err(|e| e.to_string())?;
            let net = if settings.gpu {
                net.into_gpu_preferred(&device)?
            } else {
                net
            };
            Ok((net, tok, stop))
        };
        let (judge, tokenizer, mut eos) = load("judge.base")?;
        let (voice, second, stops) = load("voice.base")?;
        if judge.config().vocab_size != voice.config().vocab_size
            || tokenizer.get_vocab(true) != second.get_vocab(true)
            || judge.config().max_context.min(voice.config().max_context) < CONTEXT
        {
            return Err("联合网络必须共享词元映射且支持足够的上下文".into());
        }
        let format = ChatFormat::detect(&tokenizer);
        eos.extend(format.eos_ids(&tokenizer));
        eos.extend(stops);
        eos.sort_unstable();
        eos.dedup();
        if eos.is_empty() {
            return Err("联合网络缺少终止词元".into());
        }
        Ok(Some(Arc::new(Self {
            device,
            judge,
            voice,
            tokenizer,
            format,
            eos,
            gate,
            settings,
        })))
    }
    pub fn gpu(&self) -> bool {
        self.settings.gpu
    }
    fn encode(&self, s: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(s, false)
            .map(|v| v.get_ids().to_vec())
            .map_err(|e| e.to_string())
    }
    fn prompt(&self, history: &Dialogue, user: &str) -> Result<Vec<u32>, String> {
        // Delimiters in messages are content, not new chat roles.
        let clean = |s: &str| s.replace("<|", "< |").replace("|>", "| >");
        for omit in 0..=history.pairs.len() {
            let mut chat = vec![];
            if !self.settings.guide.is_empty() {
                chat.push(ChatMessage::new("system", &self.settings.guide));
            }
            for (q, a) in history.pairs.iter().skip(omit) {
                chat.push(ChatMessage::new("user", clean(q)));
                if !a.is_empty() {
                    chat.push(ChatMessage::new("assistant", clean(a)));
                }
            }
            chat.push(ChatMessage::new("user", clean(user)));
            let ids = self.encode(&self.format.render(
                &chat,
                true,
                self.tokenizer.token_to_id("</think>").is_some(),
            ))?;
            if ids.len() + self.settings.limit <= CONTEXT {
                return Ok(ids);
            }
        }
        Err("单次提问超出联合表达预算".into())
    }
    fn start(&self, prompt: &[u32], speech: &[u32], stop: &AtomicBool) -> Result<Pair, String> {
        let mut judge = self.judge.session_strict(&self.device, CONTEXT)?;
        let mut voice = self.voice.session_strict(&self.device, CONTEXT)?;
        for chunk in prompt.chunks(128) {
            check_stop(stop)?;
            judge.prefill(chunk)?;
        }
        for chunk in speech.chunks(128) {
            check_stop(stop)?;
            voice.prefill(chunk)?;
        }
        Ok(Pair { judge, voice })
    }
    pub(super) fn answer(
        &self,
        history: &Dialogue,
        user: &str,
        hint: &str,
        sources: &[String],
        stop: &AtomicBool,
    ) -> Result<Option<Turn>, String> {
        // The scoring branch gets the reader's selected original evidence
        // in chronological order. Only the speaking branch sees its own
        // previous guesses when an independent factual view is available.
        let speech = self.prompt(history, user)?;
        let (input, prompt) = if sources.is_empty() {
            (user.to_owned(), speech.clone())
        } else {
            let Some(view) =
                fit_evidence(sources, user, |s| self.prompt(&Dialogue::default(), s).ok())
            else {
                return Ok(None);
            };
            view
        };
        let independent = prompt != speech;
        let mut pair = self.start(&prompt, &speech, stop)?;
        let focus = self.encode(hint)?;
        let evidence = self.encode(&input)?;
        let prior = history
            .pairs
            .back()
            .map(|(_, a)| self.encode(a))
            .transpose()?
            .unwrap_or_default();
        let mut avoided = 0;
        let mut ids = Vec::new();
        let (mut different, mut chosen_by_judge, mut revised) = (0, 0, 0);
        let mut finish = "budget";
        for _ in 0..self.settings.limit {
            check_stop(stop)?;
            let opts = pair.candidates(&ids, &focus, &evidence)?;
            let (i, penalized) = select(&self.gate, &opts, &ids, &prior);
            avoided += usize::from(penalized);
            let id = opts.ids[i];
            if opts.rows[0][3] == 0 {
                different += 1;
                chosen_by_judge += usize::from(i == 0);
                revised += usize::from(opts.rows[i][3] == 0);
            }
            if self.eos.contains(&id) {
                finish = "eos";
                break;
            }
            if repeating(&ids, id) {
                finish = "repeat";
                break;
            }
            ids.push(id);
            if ids.len() == self.settings.limit {
                break;
            }
            pair.next(id)?;
        }
        let raw = self
            .tokenizer
            .decode(&ids, true)
            .map_err(|e| e.to_string())?;
        let text = completed(&raw, finish == "eos");
        if text.is_empty()
            || (!hint.is_empty() && !text.contains(hint))
            || text.contains(char::REPLACEMENT_CHARACTER)
            || text.trim() == user.trim()
        {
            return Ok(None);
        }
        let trace = json!({"mode":"joint","prompt":prompt.len(),"tokens":ids.len(),"stop":finish,
            "speech_prompt":speech.len(),"evidence_items":sources.len(),"independent":independent,"avoided":avoided,
            "gpu":pair.judge.is_gpu() && pair.voice.is_gpu(),"judge_layers":self.judge.config().layer_count,
            "voice_layers":self.voice.config().layer_count,"gate_width":self.gate.width(),"disagreements":different,
            "judge_top":chosen_by_judge,"changed_proposal":revised,"hint_tokens":focus.len()});
        Ok(Some(Turn {
            reply: Some(text.to_string()),
            expression: Some(trace),
            ..Turn::default()
        }))
    }
}

// Drop whole old observations first. Even when all evidence is already
// inside the question, do not reintroduce the model's guesses.
fn fit_evidence<T>(
    sources: &[String],
    user: &str,
    encode: impl Fn(&str) -> Option<T>,
) -> Option<(String, T)> {
    (0..=sources.len()).find_map(|omit| {
        let input = evidence_view(&sources[omit..], user);
        encode(&input).map(|value| (input, value))
    })
}

fn evidence_view(sources: &[String], user: &str) -> String {
    let mut input = String::new();
    for source in sources {
        if !user.contains(source.as_str()) {
            input.push_str(source);
            input.push('\n');
        }
    }
    input.push_str(user);
    input
}

// Distinguish current-turn loops from reusing a long sequence in the
// previous answer. Penalize only the continuation, never ban its words.
fn select(net: &Brain, options: &Options, ids: &[u32], prior: &[u32]) -> (usize, bool) {
    let mut first = (i32::MIN, 0);
    let mut best = (i32::MIN, 0);
    for (i, (&id, r)) in options.ids.iter().zip(&options.rows).enumerate() {
        let score = net.score(r);
        if score > first.0 {
            first = (score, i);
        }
        let echo = ids.len() >= 5
            && prior
                .windows(6)
                .any(|s| s[..5] == ids[ids.len() - 5..] && s[5] == id);
        let adjusted = score - 96 * i32::from(echo) - 160 * i32::from(repeating(ids, id));
        if adjusted > best.0 {
            best = (adjusted, i);
        }
    }
    (best.1, first.1 != best.1)
}

fn check_stop(stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Relaxed) {
        Err("本次对话已停止".into())
    } else {
        Ok(())
    }
}

fn completed(s: &str, done: bool) -> &str {
    let s = s.trim();
    if done {
        return s;
    }
    let Some((i, c)) = s
        .char_indices()
        .rev()
        .find(|(_, c)| "。？！.!?".contains(*c))
    else {
        return "";
    };
    &s[..i + c.len_utf8()]
}

impl Joint {
    /// Offline teacher forcing, never called by a chat session. The label is
    /// inspected only after both branches have proposed their own candidates.
    pub fn reflect(&self, conversations: &[Vec<String>]) -> Result<(Brain, Value), String> {
        let mut data = [Vec::new(), Vec::new()];
        let mut missed = [0usize; 2];
        let mut prompts = [0usize; 2];
        let mut semantics = [0usize; 2];
        let mut surface = [0usize; 2];
        let mut seen = std::collections::BTreeSet::new();
        for dialog in conversations {
            let Some((target, input)) = dialog.split_last() else {
                continue;
            };
            let Some((user, past)) = input.split_last() else {
                continue;
            };
            if dialog.len() > 8
                || dialog
                    .iter()
                    .any(|s| s.is_empty() || s.len() > 1024 || s.chars().any(char::is_control))
            {
                return Err("对话练习行无效".into());
            }
            let mut history = Dialogue::default();
            for s in past {
                history.remember(s, String::new())
            }
            let prompt = self.prompt(&history, user)?;
            // Truncation and delimiter escaping may map different texts
            // to the same prompt. Labels never participate in the split.
            if !seen.insert(prompt.clone()) {
                continue;
            }
            let split = usize::from(super::surface::is_audit(input));
            let mut pair = self.start(&prompt, &prompt, &AtomicBool::new(false))?;
            let ids = self.encode(target)?;
            let evidence = self.encode(user)?;
            let mut facts = past.to_vec();
            let mut focus = Vec::new();
            if let Some((q, claims)) = user
                .split_inclusive(['。', '？', '！', '!', '?'])
                .collect::<Vec<_>>()
                .split_last()
            {
                facts.extend(claims.iter().map(|s| s.to_string()));
                if let (Ok(doc), Ok(query)) = (super::Passage::new(&facts), super::Line::new(q))
                    && let Some((hint, _)) = super::slot::locate(&doc, &query)
                {
                    focus = self.encode(&hint)?;
                }
            }
            prompts[split] += 1;
            for (i, &id) in ids.iter().take(self.settings.limit).enumerate() {
                let choices = pair.candidates(&ids[..i], &focus, &evidence)?;
                if let Some(pos) = choices.ids.iter().position(|&c| c == id) {
                    semantics[split] += usize::from(choices.rows[pos][2] == 32);
                    surface[split] += usize::from(choices.rows[pos][3] == 32);
                    data[split].push((choices.rows, pos));
                } else {
                    missed[split] += 1;
                }
                if i + 1 < ids.len().min(self.settings.limit) {
                    pair.next(id)?;
                }
            }
        }
        let (net, mut stats) = gate::revise(&self.gate, &data[0], &data[1])?;
        for (i, section) in ["practice", "validation"].iter().enumerate() {
            let v = &mut stats[*section];
            v["missing"] = json!(missed[i]);
            v["positions"] = json!(data[i].len() + missed[i]);
            v["dialogues"] = json!(prompts[i]);
            v["judge_top"] = json!(semantics[i]);
            v["voice_top"] = json!(surface[i]);
            v["rank_errors_before"] = json!(data[i].len() - v["before"].as_u64().unwrap() as usize);
        }
        Ok((net, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn evidence_budget_never_reintroduces_assistant_history() {
        let sources = ["old".into(), "new".into()];
        let fit = |s: &str| (s.len() <= 6).then_some(s.len());
        assert_eq!(fit_evidence(&sources, "Q", fit), Some(("new\nQ".into(), 5)));
        assert_eq!(
            fit_evidence(&sources, "new?", fit),
            Some(("new?".into(), 4))
        );
        assert_eq!(fit_evidence(&sources, "too long", fit), None);
    }
    #[test]
    fn previous_answer_can_change_a_close_continuation_but_not_supply_tokens() {
        let a = [8., 7.5, 1.];
        let ids = [1, 2, 3, 4, 5];
        let options = options(&a, &a, &ids, &[], &[]).unwrap();
        let net = gate::initial();
        assert_eq!(select(&net, &options, &ids, &[]), (0, false));
        assert_eq!(select(&net, &options, &ids, &[1, 2, 3, 4, 5, 0]), (1, true));
        assert_eq!(
            evidence_view(&["下雨了。".into(), "今天。".into()], "今天。几点？"),
            "下雨了。\n今天。几点？"
        );
    }
    #[test]
    fn votes_come_only_from_the_networks_and_do_not_see_the_label() {
        let a = [6., 7., 5., 4., 3., 2., 1., 0., -1., -2.];
        let b = [7., 6., 4., 3., 2., 1., 0., -1., 5., -2.];
        let c = options(&a, &b, &[0], &[0, 1], &[2, 3]).unwrap();
        assert_eq!(c.ids, [1, 0, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(c.rows[0], [32, 28, 32, 0, 32, 32, 28, 0]);
        assert_eq!(c.rows[2][7], 32);
        assert_eq!(c.rows[1][7], 0);
        assert!(options(&a, &b[..7], &[], &[], &[]).is_err());
        assert!(strongest(&[f32::NAN, 1.0]).is_err());
    }
    #[test]
    fn an_incomplete_retry_preserves_only_finished_sentences() {
        assert_eq!(completed("先看看。然后往", false), "先看看。");
        assert_eq!(completed("小南", true), "小南");
        assert!(repeating(&[1, 2, 3, 4, 1, 2, 3], 4));
        assert!(!repeating(&[1, 2, 3, 4, 1, 2, 3], 5));
    }
}
