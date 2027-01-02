//! A second objective: can a competing formulation recover an observation
//! missing from the input? The speaker sees the premises only. The hidden
//! utterance is used for comparison, never as a feature or reply candidate.
use super::{Brain, Device, Line, Reader, Row, count, eligible, join, keys, ratio};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Experiments {
    practice: Results,
    audit: Results,
    tried_weight: u64,
    tried_structure: u64,
    edits: u64,
    structural: u64,
    last_edit: Option<Value>,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Results {
    trials: u64,
    copies: u64,
    predicted: u64,
    recovered_after_edit: u64,
    missing: u64,
    paths: u64,
    explanations: u64,
}

struct Attempts {
    rows: Vec<Row>,
    words: Vec<Vec<String>>,
    copies: usize,
}
impl Attempts {
    fn new(sources: &[&Line], alternatives: &[(String, usize)]) -> Result<Self, String> {
        let mut utterances = sources
            .iter()
            .map(|s| (s.raw.clone(), 0))
            .collect::<Vec<_>>();
        if let [a, b] = sources {
            utterances.push((join(&a.raw, &b.raw), 0));
        }
        let copies = utterances.len();
        utterances.extend_from_slice(alternatives);
        let mut rows = vec![];
        let mut words = vec![];
        let all = sources
            .iter()
            .flat_map(|s| keys(&s.words))
            .collect::<super::Keys>();
        for (text, witnesses) in utterances {
            let line = Line::new(&text)?;
            let terms = keys(&line.words);
            let hit = count(&terms, &all);
            let least = sources
                .iter()
                .map(|s| {
                    let evidence = keys(&s.words);
                    ratio(count(&evidence, &terms), evidence.len())
                })
                .min()
                .unwrap_or(0);
            let kept = line
                .words
                .iter()
                .filter(|w| sources.iter().any(|s| s.words.contains(w)))
                .count();
            rows.push(
                [
                    ratio(hit, terms.len()),
                    ratio(terms.len() - hit, terms.len()),
                    (witnesses * 4).min(32),
                    least,
                    ratio(kept, line.words.len()),
                    ratio(hit, all.len()),
                    32 / (1 + line.words.len() / 5),
                    ratio(
                        line.words.len(),
                        sources.iter().map(|s| s.words.len()).sum(),
                    ),
                ]
                .map(|n| n as i16),
            );
            words.push(line.words);
        }
        Ok(Self {
            rows,
            words,
            copies,
        })
    }
    fn margin(&self, b: &Brain, k: usize) -> i32 {
        b.score(&self.rows[k])
            - self
                .rows
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, r)| b.score(r))
                .max()
                .unwrap_or(0)
    }
}

// The original wording (including concatenation) still competes. Ties and
// conflicting evidence must not silently promote a more inventive draft.
pub(super) fn select(
    brain: &Brain,
    sources: &[&Line],
    options: &[(String, usize)],
    device: &Device,
) -> Result<Option<(usize, i32)>, String> {
    if options.is_empty() {
        return Ok(None);
    }
    let Ok(drafts) = Attempts::new(sources, options) else {
        return Ok(None);
    };
    let k = brain.choose(Some(device), &drafts.rows)?.unwrap();
    let gap = drafts.margin(brain, k);
    Ok(k.checked_sub(drafts.copies)
        .filter(|_| gap > 0)
        .map(|i| (i, gap)))
}

pub(super) enum Reasoning {
    NoChain,
    Stop,
    Answer(super::Delivery),
}

pub(super) fn three(
    reader: &Reader,
    doc: &super::Passage,
    q: &Line,
    previous: &[String],
    superseded: Option<&str>,
    device: &Device,
) -> Result<Reasoning, String> {
    let Some(brain) = &reader.revision else {
        return Ok(Reasoning::NoChain);
    };
    let chain = match reader
        .library
        .paths
        .triple(&doc.lines, q, previous, superseded)
    {
        Ok(None) => return Ok(Reasoning::NoChain),
        Err(()) => return Ok(Reasoning::Stop),
        Ok(Some(c)) => c,
    };
    let sources = chain.ids.map(|i| &doc.lines[i]);
    let mut gaps = Vec::new();
    let mut support = chain.folds.iter().map(|p| p.support).min().unwrap();
    for (pair, idea) in sources.windows(2).zip(&chain.joints) {
        let option = (idea.short.clone(), idea.support);
        let Some((_, gap)) = select(brain, pair, &[option], device)? else {
            return Ok(Reasoning::Stop);
        };
        support = support.min(idea.support);
        gaps.push(gap);
    }
    // Keep the two intermediate events in the explanation. Its wording
    // comes from a witnessed expansion and the remaining original edge.
    let (mode, text) = if chain.follow {
        let Some(detail) = &chain.joints[0].detail else {
            return Ok(Reasoning::Stop);
        };
        support = support.min(chain.joints[0].detailed);
        ("explanation", join(detail, &sources[2].raw))
    } else {
        ("inference", chain.folds[0].short.clone())
    };
    let Ok(claim) = Line::new(&text) else {
        return Ok(Reasoning::Stop);
    };
    if claim.words == q.words || doc.lines.iter().any(|s| s.words == claim.words) {
        return Ok(Reasoning::Stop);
    }
    // No synthesized statement enters the listener's observation set.
    let Some((_, margin)) = select(brain, &sources, &[(text.clone(), support)], device)? else {
        return Ok(Reasoning::Stop);
    };
    Ok(Reasoning::Answer(super::Delivery {
        text,
        evidence: sources.map(|s| s.raw.clone()).to_vec(),
        details: json!({"mode":mode,"sources":chain.ids,"witnesses":support,
            "margin":margin,"joint_margins":gaps,"hops":3}),
    }))
}

impl Experiments {
    fn trial(
        &mut self,
        projection: &mut Option<Brain>,
        sources: &[&Line],
        options: &[(String, usize)],
        scene: &[Line],
        audit: bool,
        device: &Device,
    ) -> Result<(), String> {
        let Ok(drafts) = Attempts::new(sources, options) else {
            return Ok(());
        };
        let stats = if audit {
            &mut self.audit
        } else {
            &mut self.practice
        };
        stats.trials += 1;
        let cold = Brain::explorer();
        let current = projection.as_ref().unwrap_or(&cold);
        let chosen = current.choose(Some(device), &drafts.rows)?.unwrap();
        stats.copies += u64::from(chosen < drafts.copies);
        // Only independent, actually observed alternatives can drive an edit.
        let targets = (drafts.copies..drafts.rows.len())
            .filter(|&i| {
                !drafts.words[..drafts.copies].contains(&drafts.words[i])
                    && scene
                        .iter()
                        .any(|s| eligible(s) && s.words == drafts.words[i])
            })
            .collect::<Vec<_>>();
        let [best] = targets.as_slice() else {
            stats.missing += 1;
            return Ok(());
        };
        let best = *best;
        stats.predicted += u64::from(chosen == best);
        let old = drafts.margin(current, best);
        if audit || old >= 24 {
            return Ok(());
        }
        let mut base = current.clone();
        for (i, row) in drafts.rows.iter().enumerate() {
            if *row != drafts.rows[best] && (i < drafts.copies || i == chosen) {
                base.prefer(drafts.rows[best], *row)?;
            }
        }
        let score = |b: &Brain| (drafts.margin(b, best).min(40), Reverse(b.width()));
        let mut top = score(current);
        let mut keep = None;
        for edit in base.edits()? {
            if matches!(edit, crate::Edit::Weight(..)) {
                self.tried_weight += 1
            } else {
                self.tried_structure += 1
            }
            let mut proposal = base.clone();
            if proposal.edit(edit).is_err() {
                continue;
            }
            let rank = score(&proposal);
            if rank > top {
                top = rank;
                keep = Some((edit, proposal));
            }
        }
        if let Some((edit, next)) = keep {
            let after = drafts.margin(&next, best);
            self.structural += u64::from(next.width() != current.width());
            self.edits += 1;
            stats.recovered_after_edit += u64::from(chosen != best && after > 0);
            self.last_edit = Some(json!({"edit":edit,"width":[current.width(),next.width()],
                "gap":[old,after],"was_copy":chosen<drafts.copies,"sources":sources.len()}));
            *projection = Some(next);
        }
        Ok(())
    }

    pub(super) fn explore(
        &mut self,
        reader: &mut Reader,
        scene: &[Line],
        id: u64,
        t: u64,
        device: &Device,
    ) -> Result<(), String> {
        let audit = id.is_multiple_of(5);
        let lib = &reader.library;
        if lib.paths.len() == 0 && lib.words.len() == 0 {
            return Ok(());
        }
        // Remove this entire episode from both discovery routes. Re-reading
        // the same story can never turn one observation into two witnesses.
        for a in scene {
            for b in scene {
                if let Some(p) = lib.paths.infer(a, b, Some(id), None) {
                    let stats = if audit {
                        &mut self.audit
                    } else {
                        &mut self.practice
                    };
                    stats.paths += 1;
                    let option = match p.detail {
                        Some(detail) if t.rotate_left(19) & 1 == 1 => {
                            stats.explanations += 1;
                            (detail, p.detailed)
                        }
                        _ => (p.short, p.support),
                    };
                    return self.trial(
                        &mut reader.revision,
                        &[a, b],
                        &[option],
                        scene,
                        audit,
                        device,
                    );
                }
            }
        }
        let index = lib.words.without(scene);
        let mut settings = vec![];
        for s in scene {
            let choices = index.alternatives(s);
            if !choices.is_empty() {
                settings.push((s, choices))
            }
        }
        if !settings.is_empty() {
            let (s, choices) = &settings[(t as usize) % settings.len()];
            self.trial(&mut reader.revision, &[s], choices, scene, audit, device)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::scene_id;
    use super::*;
    use crate::reading::{Exchange, Study};

    fn stories() -> Vec<Vec<String>> {
        [
            include_str!("../../../../../modelbook/knowledge/listening/paths.json"),
            include_str!("../../../../../modelbook/knowledge/listening/voices.json"),
            include_str!("../../../../../modelbook/knowledge/listening/alternatives.json"),
        ]
        .into_iter()
        .flat_map(|s| serde_json::from_str::<Vec<Vec<String>>>(s).unwrap())
        .collect()
    }

    fn learner() -> Reader {
        let mut study = Study::default();
        let data = stories();
        let scenes = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        study.set_scenes(&scenes).unwrap();
        for s in data.iter().cycle().take(data.len() * 2) {
            study.relay(s, &Device::Cpu).unwrap();
        }
        let status = study.summary()["relay"]["revision"].clone();
        assert!(status["relations"].as_u64().unwrap() >= 3, "{status}");
        assert!(status["edits"].as_u64().unwrap() > 0, "{status}");
        assert!(status["practice"]["copies"].as_u64().unwrap() > 0);
        assert!(status["practice"]["predicted"].as_u64().unwrap() > 0);
        assert!(status["tried_structure"].as_u64().unwrap() > 0);
        study.reader().clone()
    }

    #[test]
    fn three_hops_keep_both_intermediate_events_for_a_single_followup() {
        let reader = learner();
        let mut chat = Exchange::new(reader.clone());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let first = say(
            "河道断流导致船运暂停。小鱼藏到了石缝里。水闸故障导致河道断流。船运暂停导致新茶积压。为什么新茶积压？",
        );
        assert_eq!(
            first.reply.as_deref(),
            Some("水闸故障导致新茶积压。"),
            "{first:?}"
        );
        assert_eq!(first.expression.unwrap()["sources"], json!([2, 0, 3]));
        let detail = say("为什么？");
        assert_eq!(detail.expression.as_ref().unwrap()["mode"], "explanation");
        for term in ["水闸故障", "河道断流", "船运暂停", "新茶积压"] {
            assert!(detail.reply.as_ref().unwrap().contains(term));
        }
        assert!(say("为什么？").expression.is_none());
        let t = say("车票在蓝包里。蓝包在铁盒里。铁盒在书柜里。车票在哪儿？");
        assert_eq!(t.reply.as_deref(), Some("车票在书柜里。"), "{t:?}");
        let doc = super::super::Passage::new(
            &[
                "The badge is in the purse.",
                "The purse is in the satchel.",
                "The satchel is in the car.",
            ]
            .map(str::to_owned),
        )
        .unwrap();
        let query = |s, previous: &[String]| {
            reader
                .infer_path(&doc, &Line::new(s).unwrap(), previous, None, &Device::Cpu)
                .unwrap()
                .unwrap()
        };
        let t = query("Where is the badge?", &[]);
        assert_eq!(t.text, "The badge is in the car.");
        let detail = query("How do you know?", &t.evidence);
        assert_eq!(detail.details["hops"], 3);
        let mut isolated = Exchange::new(reader.clone());
        let english=isolated.hear("The badge is in the purse. The purse is in the satchel. The satchel is in the car. Where is the badge?", &[],&Device::Cpu).unwrap();
        assert_eq!(
            english.reply.as_deref(),
            Some("The badge is in the car."),
            "{english:?}"
        );
    }

    #[test]
    fn a_conflict_or_question_never_supplies_a_third_premise() {
        let reader = learner();
        for extra in [
            "铁盒在书柜里？",
            "书柜在铁盒里。",
            "铁盒不在书柜里。",
            "铁盒在书柜里。蓝包不在铁盒里。",
            "铁盒在书柜里。铁盒在壁橱里。",
            "铁盒在车票里。",
            "铁盒在书柜里。书柜在车票里。",
        ] {
            let s = format!("车票在蓝包里。蓝包在铁盒里。{extra}车票在哪儿？");
            let t = Exchange::new(reader.clone())
                .hear(&s, &[], &Device::Cpu)
                .unwrap();
            assert_ne!(t.reply.as_deref(), Some("车票在书柜里。"), "{s}: {t:?}");
            assert!(
                t.expression.as_ref().is_none_or(|m| m["hops"] != 3),
                "{s}: {t:?}"
            );
        }
    }

    #[test]
    fn a_guess_is_not_a_move() {
        let mut chat = Exchange::new(learner());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        say("小悠的怀表在紫绒袋里。紫绒袋在书桌里。");
        let t = say("要是紫绒袋在衣橱里呢？");
        assert_eq!(t.question.as_deref(), Some("小悠的怀表在衣橱里？"), "{t:?}");
        assert!(t.reply.is_none());
        let t = say("小悠的怀表在哪儿？");
        assert_eq!(t.reply.as_deref(), Some("小悠的怀表在书桌里。"), "{t:?}");
    }
    #[test]
    fn missing_fact_prompts_a_new_question_and_only_a_direct_answer_closes_the_path() {
        let reader = learner();
        let mut chat = Exchange::new(reader.clone());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let t = say("车票在蓝包里。车票在哪儿？");
        assert_eq!(t.question.as_deref(), Some("蓝包在哪儿？"), "{t:?}");
        let t = say("蓝包在寄存柜里。");
        assert_eq!(t.reply.as_deref(), Some("车票在寄存柜里。"), "{t:?}");
        assert_eq!(t.feedback, Some("connected"));
        let t = say("你是怎么推出来的？");
        assert_eq!(
            t.reply.as_deref(),
            Some("车票在寄存柜里的蓝包里。"),
            "{t:?}"
        );
        let mut chat = Exchange::new(reader);
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let t = say("雨水倒灌导致礼堂停用。为什么礼堂停用？");
        assert_eq!(t.question.as_deref(), Some("为什么雨水倒灌？"), "{t:?}");
        assert!(say("小鱼游去石缝里了。").feedback.is_none());
        assert!(say("沟渠堵塞导致雨水倒灌。").feedback.is_none());
    }

    #[test]
    fn an_inserted_qualifier_interrupts_the_old_inference() {
        let mut chat = Exchange::new(learner());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let t = say("水杯在蓝袋子里。蓝袋子在会客室里。水杯在哪里？");
        assert_eq!(t.reply.as_deref(), Some("水杯在会客室里。"), "{t:?}");
        say("我看错了。");
        let t = say("蓝袋子不在会客室里。");
        assert!(
            t.question
                .as_deref()
                .is_some_and(|s| s.contains("不在") && s.contains("子在")),
            "{t:?}"
        );
        assert_eq!(say("蓝袋子不在会客室里。").feedback, Some("selected"));
        assert_eq!(say("蓝袋子不在会客室里。").feedback, Some("corroborated"));
        assert_ne!(
            say("水杯在哪里？").reply.as_deref(),
            Some("水杯在会客室里。")
        );
        let mut chat = Exchange::new(learner());
        let t = chat
            .hear(
                "水杯在蓝袋子里。蓝袋子在会客室里。蓝袋子不在会客室里。水杯在哪里？",
                &[],
                &Device::Cpu,
            )
            .unwrap();
        assert_ne!(t.reply.as_deref(), Some("水杯在会客室里。"), "{t:?}");
    }

    #[test]
    fn reconstructs_only_from_two_current_premises_and_can_expand_once() {
        let reader = learner();
        let mut chat = Exchange::new(reader.clone());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let t = say("门卡在帆布袋里。影厅播放短片。帆布袋在鞋柜里。门卡在哪儿？");
        assert_eq!(t.reply.as_deref(), Some("门卡在鞋柜里。"), "{t:?}");
        let detail = say("你是怎么推出来的？");
        assert_eq!(
            detail.reply.as_deref(),
            Some("门卡在鞋柜里的帆布袋里。"),
            "{detail:?}"
        );
        assert!(say("你是怎么推出来的？").expression.is_none());
        for s in [
            "门卡在帆布袋里。门卡在哪儿？",
            "帆布袋在鞋柜里。门卡在哪儿？",
            "门卡在帆布袋里。帆布袋不在鞋柜里。门卡在哪儿？",
            "门卡不在帆布袋里。帆布袋在鞋柜里。门卡在哪儿？",
            "门卡在帆布袋里。帆布袋在鞋柜里。门卡是多少钱？",
            "门卡在帆布袋里。帆布袋在鞋柜里。帆布袋在行李箱里。门卡在哪儿？",
        ] {
            let t = Exchange::new(reader.clone())
                .hear(s, &[], &Device::Cpu)
                .unwrap();
            assert!(
                t.expression
                    .as_ref()
                    .is_none_or(|e| e["mode"] != "inference"),
                "{s}: {t:?}"
            );
        }
    }

    #[test]
    fn joins_distant_premises_without_putting_the_cause_in_the_query() {
        let mut chat = Exchange::new(learner());
        let gap = "窗外又飘起小雪。".repeat(300);
        let text =
            format!("水箱漏水导致供水中断。{gap}供水中断导致洗衣店停业。{gap}为什么洗衣店停业？");
        let t = chat.hear(&text, &[], &Device::Cpu).unwrap();
        assert_eq!(
            t.reply.as_deref(),
            Some("水箱漏水导致洗衣店停业。"),
            "{t:?}"
        );
    }

    #[test]
    fn carries_a_new_middle_event_but_cannot_explain_an_unrelated_topic() {
        let mut chat = Exchange::new(learner());
        let mut say = |s| chat.hear(s, &[], &Device::Cpu).unwrap();
        let t = say("水箱漏水导致供水中断。供水中断导致洗衣店停业。为什么洗衣店停业？");
        assert_eq!(
            t.reply.as_deref(),
            Some("水箱漏水导致洗衣店停业。"),
            "{t:?}"
        );
        let t = say("为什么？");
        assert_eq!(
            t.reply.as_deref(),
            Some("水箱漏水引起供水中断，进而导致洗衣店停业。"),
            "{t:?}"
        );
        assert!(say("为什么燕子要飞走？").expression.is_none());
        assert!(say("为什么？").expression.is_none());
        let t = say("The badge is in the purse. The purse is in the car. Where is the badge?");
        assert_eq!(
            t.reply.as_deref(),
            Some("The badge is in the car."),
            "{t:?}"
        );
        let t = say("How do you know?");
        assert_eq!(
            t.reply.as_deref(),
            Some("The badge is inside the purse in the car."),
            "{t:?}"
        );
    }

    #[test]
    fn holdouts_are_invisible_and_external_knowledge_is_not_in_the_snapshot() {
        let stories = stories();
        let audit = stories
            .iter()
            .map(Vec::as_slice)
            .filter(|v| scene_id(v).is_multiple_of(5))
            .collect::<Vec<_>>();
        assert!(!audit.is_empty());
        let mut study = Study::default();
        study.set_scenes(&audit).unwrap();
        for lines in &audit {
            study.relay(lines, &Device::Cpu).unwrap();
        }
        assert_eq!(study.reader().library.paths.len(), 0);
        assert_eq!(study.reader().library.words.len(), 0);
        assert!(study.reader().revision.is_none());
        let mut r = learner();
        let input = "小茵在车站只好换乘巴士。小茵在车站只好换乘什么？";
        let t = Exchange::new(r.clone())
            .hear(input, &[], &Device::Cpu)
            .unwrap();
        assert_eq!(
            t.reply.as_deref(),
            Some("小茵在车站不得不换乘巴士。"),
            "{t:?}"
        );
        let snapshot = serde_json::to_string(&r).unwrap();
        assert!(!snapshot.contains("不得不") && !snapshot.contains("导致"));
        let s: Reader = serde_json::from_str(&snapshot).unwrap();
        r.set_scenes(&[]).unwrap();
        for reader in [r, s] {
            assert_eq!(reader.library.words.len(), 0);
            assert_eq!(reader.library.paths.len(), 0);
            let t = Exchange::new(reader)
                .hear(input, &[], &Device::Cpu)
                .unwrap();
            assert_ne!(t.reply.as_deref(), Some("小茵在车站不得不换乘巴士。"));
        }
    }
}
