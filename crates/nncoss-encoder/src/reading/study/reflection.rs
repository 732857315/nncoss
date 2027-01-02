//! 自检只接收排序的数值行。按固定分组隔离更新、择优和事后审计。
use super::{Brain, Check, HISTORY, Row, Study};
use crate::Edit;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{cmp::Reverse, collections::VecDeque};

const PER_SOURCE: usize = 12;
const _: () = assert!(HISTORY <= 64 && 2 * PER_SOURCE <= 64);

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Material {
    Practice,
    Unlabelled,
}

#[derive(Default, Serialize, Deserialize)]
struct Observations {
    seen: u64,
    missing: u64,
    ranking_errors: u64,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    source: Material,
    check: Check,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Reflection {
    // 旧存档中已参与更新的样本不能改称留出样本。
    legacy: Option<Vec<u64>>,
    validation: Vec<Sample>,
    audit: Vec<Sample>,
    observed: [Observations; 2],
    recent: VecDeque<u8>,
    rounds: u64,
    kept: u64,
    rejected: u64,
    audit_gains: u64,
    audit_losses: u64,
    missing: Option<Value>,
    ranking: Option<Value>,
    risk: Option<Value>,
    regression: Option<Value>,
    audit_loss: Option<Value>,
    last: Option<Value>,
}

// 不按答案、预测或难度切分。同组候选换顺序、调整句子远近也留在同一侧。
fn key(check: &Check) -> u64 {
    let mut rows = check.rows.clone();
    for r in &mut rows {
        r[5] = 0;
    }
    rows.sort_unstable();
    rows.into_iter().flatten().fold(0xcbf29ce484222325, |h, v| {
        (h ^ v as u64).wrapping_mul(0x100000001b3)
    })
}

pub(super) fn winner(rows: &[Row], brain: &Brain) -> Option<usize> {
    (0..rows.len()).max_by_key(|&i| (brain.score(&rows[i]), Reverse(i)))
}

impl Reflection {
    pub(super) fn start(&mut self, memory: &VecDeque<Check>, archive: &VecDeque<Check>) {
        self.legacy.get_or_insert_with(|| {
            memory
                .iter()
                .chain(archive)
                .map(key)
                .filter(|k| k >> 61 < 2)
                .collect()
        });
    }

    pub(super) fn valid(&self, memory: &VecDeque<Check>, archive: &VecDeque<Check>) -> bool {
        if self.recent.len() > HISTORY
            || self.recent.iter().any(|&x| x > 3)
            || self.legacy.as_ref().is_some_and(|v| v.len() > 2 * HISTORY)
            || self.validation.len() > 2 * PER_SOURCE
            || self.audit.len() > 2 * PER_SOURCE
        {
            return false;
        }
        let updates: Vec<_> = memory.iter().chain(archive).map(key).collect();
        for (bucket, pool) in [(0, &self.validation), (1, &self.audit)] {
            for sample in pool {
                if !sample.check.valid() {
                    return false;
                }
                let id = key(&sample.check);
                if id >> 61 != bucket
                    || updates.contains(&id)
                    || self.legacy.as_ref().is_none_or(|old| old.contains(&id))
                {
                    return false;
                }
            }
        }
        true
    }

    // 两个留出池各分配约八分之一。满额后的同组观察仍不进入更新池。
    pub(super) fn reserve(&mut self, source: Material, check: &Check) -> bool {
        let id = key(check);
        if self.legacy.as_ref().is_some_and(|v| v.contains(&id)) {
            return false;
        }
        let pool = match id >> 61 {
            0 => &mut self.validation,
            1 => &mut self.audit,
            _ => return false,
        };
        if pool.iter().filter(|s| s.source == source).count() < PER_SOURCE
            && !pool.iter().any(|s| s.check == *check)
        {
            pool.push(Sample {
                source,
                check: check.clone(),
            });
        }
        true
    }

    fn push(&mut self, problem: u8) {
        if self.recent.len() == HISTORY {
            self.recent.pop_front();
        }
        self.recent.push_back(problem);
    }

    pub(super) fn observe(
        &mut self,
        source: Material,
        rows: &[Row],
        correct: &[bool],
        brain: &Brain,
    ) -> bool {
        let stats = &mut self.observed[source as usize];
        stats.seen += 1;
        let chosen = winner(rows, brain);
        if let Some(target) = correct.iter().position(|&ok| ok) {
            if chosen.is_some_and(|i| correct[i]) {
                self.push(0);
                false
            } else {
                stats.ranking_errors += 1;
                self.ranking = Some(json!({"source":source,"options":rows.len(),
                    "picked":chosen.map(|i| rows[i]),"expected":rows[target]}));
                self.push(1);
                true
            }
        } else {
            stats.missing += 1;
            self.missing = Some(json!({"source":source,"options":rows.len(),
                "picked":chosen.map(|i| rows[i])}));
            self.push(3);
            false
        }
    }

    fn priority(&self) -> u8 {
        if self.recent.contains(&2) {
            return 2;
        }
        let count = |n| self.recent.iter().filter(|&&x| x == n).count();
        let (ranking, missing) = (count(1), count(3));
        if missing > ranking {
            3
        } else {
            u8::from(ranking > 0)
        }
    }

    pub(super) fn summary(&self) -> Value {
        json!({"practice":self.observed[0],"unlabelled":self.observed[1],
            "validation":self.validation.len(),"audit":self.audit.len(),
            "rounds":self.rounds,"kept":self.kept,"rejected":self.rejected,
            "audit_gains":self.audit_gains,"audit_losses":self.audit_losses,
            "curiosity":self.priority(),"last":self.last,
            "examples":{"missing":self.missing,"ranking":self.ranking,
                        "rejected_loss":self.risk,"observed_loss":self.regression,
                        "audit_loss":self.audit_loss}})
    }
}

// 同一批样本固定索引。每位表示一个实验是否通过，能区分净分相同而得失相抵的两次更新。
fn score<'a>(checks: impl Iterator<Item = &'a Check>, brain: &Brain) -> u64 {
    checks
        .enumerate()
        .fold(0, |bits, (i, c)| bits | (u64::from(c.passes(brain)) << i))
}

#[derive(Clone, Copy, Serialize)]
struct Change {
    total: usize,
    before: u32,
    after: u32,
    gained: u32,
    lost: u32,
}

impl Change {
    fn paired(total: usize, old: u64, new: u64) -> Self {
        Self {
            total,
            before: old.count_ones(),
            after: new.count_ones(),
            gained: (new & !old).count_ones(),
            lost: (old & !new).count_ones(),
        }
    }
    fn net(self) -> i32 {
        self.after as i32 - self.before as i32
    }
}

fn by_source(pool: &[Sample], before: u64, after: u64) -> [Change; 2] {
    [Material::Practice, Material::Unlabelled].map(|source| {
        let mask = pool
            .iter()
            .enumerate()
            .fold(0, |m, (i, c)| m | (u64::from(c.source == source) << i));
        Change::paired(mask.count_ones() as usize, before & mask, after & mask)
    })
}

fn counterexample(pool: &str, check: &Check, old: &Brain, new: &Brain) -> Value {
    let pick = |b| winner(&check.rows, b).map(|i| check.rows[i]);
    json!({"pool":pool, "previous_correct":pick(old), "changed_wrong":pick(new)})
}

struct Candidate {
    edit: Edit,
    brain: Brain,
    recent: Change,
    history: Change,
    history_bits: u64,
}

impl Study {
    /// 仅导出近期问题类别。0 无、1 排序、2 遗忘、3 候选缺失。
    pub fn curiosity(&self) -> u8 {
        self.reflection.priority()
    }

    pub(super) fn revise(&mut self) -> Result<Value, String> {
        if self.memory.is_empty() {
            return Ok(Value::Null);
        }
        let mut edits = self.reader.policy.edits()?;
        let mut proposals = Vec::new();
        for _ in 0..edits.len().min(10) {
            let i = self.draw(edits.len());
            let edit = edits.swap_remove(i);
            let mut n = self.reader.policy.clone();
            if n.edit(edit).is_ok() {
                self.evaluated += 1;
                proposals.push((edit, n));
            }
        }
        Ok(self.compare(proposals))
    }

    fn compare(&mut self, proposals: Vec<(Edit, Brain)>) -> Value {
        let old = &self.reader.policy;
        let width = old.width();
        let baseline = score(self.memory.iter(), old);
        let past = score(self.archive.iter(), old);
        let protected = u64::MAX << self.memory.len().saturating_sub(2);
        let r = &mut self.reflection;
        r.rounds += 1;
        // 只用更新池提出方案。近期完全没有区别的等宽或扩张方案，定期才额外复查历史。
        let mut choices = vec![];
        for (edit, brain) in proposals {
            let now = score(self.memory.iter(), &brain);
            let recent = Change::paired(self.memory.len(), baseline, now);
            if recent.net() < 0
                || baseline & !now & protected != 0
                || (now == baseline && brain.width() >= width && !r.rounds.is_multiple_of(4))
            {
                continue;
            }
            let history_bits = score(self.archive.iter(), &brain);
            let history = Change::paired(self.archive.len(), past, history_bits);
            if recent.net() > 0 || history.net() > 0 || brain.width() < width {
                choices.push(Candidate {
                    edit,
                    brain,
                    recent,
                    history,
                    history_bits,
                });
            }
        }
        let local = choices
            .iter()
            .max_by_key(|c| (c.recent.net(), Reverse(c.brain.width())));
        let replay = choices
            .iter()
            .max_by_key(|c| (c.history.net() + c.recent.net(), Reverse(c.history.lost)));
        let gentle = choices
            .iter()
            .filter(|c| c.history.lost + c.recent.lost == 0)
            .max_by_key(|c| (c.history.net() + c.recent.net(), Reverse(c.brain.width())));

        // 入围后才在相同的选择池上比较。以维持原状为基线，任一资料类型净下降即拒绝。
        let validation = |b: &Brain| score(r.validation.iter().map(|s| &s.check), b);
        let original = validation(old);
        let mut best = (0, Reverse(0), 0, Reverse(0), Reverse(width));
        let mut selected = None;
        let mut options = vec![json!({"method":"keep","width":width,
            "recent":baseline.count_ones(),"history":past.count_ones(),"validation":original.count_ones()})];
        let mut evaluated = vec![];
        for (method, option) in [("recent", local), ("replay", replay), ("preserve", gentle)] {
            let Some(c) = option else { continue };
            if evaluated.contains(&&c.brain) {
                continue;
            }
            evaluated.push(&c.brain);
            let updated = validation(&c.brain);
            let paired = Change::paired(r.validation.len(), original, updated);
            let [practice, unlabelled] = by_source(&r.validation, original, updated);
            let veto = practice.net() < 0 || unlabelled.net() < 0 || c.history.net() < 0;
            options.push(
                json!({"method":method,"edit":c.edit,"width":c.brain.width(),
                "recent":c.recent,"history":c.history,"validation":paired,
                "practice":practice,"unlabelled":unlabelled,"veto":veto}),
            );
            if veto {
                r.rejected += 1;
                let lost = original & !updated;
                r.risk = Some(if lost != 0 {
                    let s = &r.validation[lost.trailing_zeros() as usize];
                    let mut item = counterexample("validation", &s.check, old, &c.brain);
                    item["source"] = json!(s.source);
                    item
                } else {
                    let i = (past & !c.history_bits).trailing_zeros() as usize;
                    counterexample("history", &self.archive[i], old, &c.brain)
                });
                continue;
            }
            let quality = (
                paired.net(),
                Reverse(paired.lost),
                c.recent.net() + c.history.net(),
                Reverse(c.recent.lost + c.history.lost),
                Reverse(c.brain.width()),
            );
            if quality > best {
                best = quality;
                selected = Some((method, c, updated));
            }
        }
        let (method, next) = selected.map_or(("keep", old), |(m, c, _)| (m, &c.brain));
        // 审计池不参与提案、选择、回放和兴趣排序。只在决定后比较相同的样本。
        let audit = |b: &Brain| score(r.audit.iter().map(|s| &s.check), b);
        let before = audit(old);
        let after = if selected.is_some() {
            audit(next)
        } else {
            before
        };
        let [practice, unlabelled] = by_source(&r.audit, before, after);
        r.audit_gains += u64::from(practice.gained + unlabelled.gained);
        r.audit_losses += u64::from(practice.lost + unlabelled.lost);
        if before & !after != 0 {
            let s = &r.audit[(before & !after).trailing_zeros() as usize];
            let mut item = counterexample("audit", &s.check, old, next);
            item["source"] = json!(s.source);
            r.audit_loss = Some(item);
        }
        r.last = Some(json!({"options":options,"selected":method,
            "audit":{"practice":practice,"unlabelled":unlabelled}}));
        let Some((_, c, updated)) = selected else {
            r.kept += 1;
            return Value::Null;
        };
        let lost = original & !updated;
        let forgotten = past & !c.history_bits;
        if lost != 0 || forgotten != 0 {
            r.push(2);
            r.regression = Some(if lost != 0 {
                counterexample(
                    "validation",
                    &r.validation[lost.trailing_zeros() as usize].check,
                    old,
                    next,
                )
            } else {
                counterexample(
                    "history",
                    &self.archive[forgotten.trailing_zeros() as usize],
                    old,
                    next,
                )
            });
        }
        self.structural += u64::from(width != next.width());
        self.reader.policy = next.clone();
        self.edits += 1;
        json!({"edit":c.edit,"replay":[c.recent.before,c.recent.after],"method":method})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast(bucket: u64, first: bool) -> Check {
        // 两个选项的首列和次列支持相反选择。其余列用于产生不同的数值样本。
        for n in 0..1024 {
            let check = Check {
                rows: vec![[1, 0, 0, 0, 0, 0, 0, 0], [0, 2, 0, n % 32, n / 32, 0, 0, 0]],
                correct: vec![first, !first],
            };
            if key(&check) >> 61 == bucket {
                return check;
            }
        }
        panic!("no sample for bucket {bucket}");
    }

    fn proposal(j: usize) -> (Edit, Brain) {
        let edit = Edit::Weight(0, j, 1);
        let mut b = Brain::explorer();
        b.edit(edit).unwrap();
        (edit, b)
    }

    #[test]
    fn validation_veto_and_audit_have_different_roles() {
        for bucket in [0, 1] {
            let mut s = Study::default();
            s.memory.push_back(contrast(3, false));
            s.reflection.start(&s.memory, &s.archive);
            assert!(
                s.reflection
                    .reserve(Material::Practice, &contrast(bucket, true))
            );
            let applied = !s.compare(vec![proposal(1)]).is_null();
            assert_eq!(applied, bucket == 1);
            assert_eq!(s.reflection.rejected, u64::from(bucket == 0));
            assert_eq!(s.reflection.audit_losses, u64::from(bucket == 1));
            assert_eq!(s.curiosity(), 0);
            s.validate().unwrap();
        }
    }

    #[test]
    fn history_can_choose_a_smaller_gain_without_erasing_a_prior_skill() {
        let mut s = Study::default();
        let mut both = contrast(3, false);
        both.rows[1][2] = 2;
        s.memory.extend([both, contrast(4, false)]);
        s.archive.push_back(contrast(5, true));
        let change = s.compare(vec![proposal(2), proposal(1)]);
        assert_eq!(change["replay"], json!([0, 1]));
        assert_eq!(s.reader.policy, proposal(2).1);
        assert!(s.reflection.risk.is_some());
        assert!(s.reflection.regression.is_none());
    }

    #[test]
    fn group_assignment_survives_reordering_and_checkpoint_migration() {
        let mut check = contrast(1, false);
        let mut s = Study::default();
        s.reflection.start(&s.memory, &s.archive);
        assert!(s.reflection.reserve(Material::Practice, &check));
        check.rows.reverse();
        check.rows[0][5] = 16;
        assert!(s.reflection.reserve(Material::Unlabelled, &check));
        let mut resumed: Study = serde_json::from_value(json!(s)).unwrap();
        resumed.validate().unwrap();
        resumed.memory.push_back(check.clone());
        assert!(resumed.validate().is_err());
        let mut old = json!(Study::default());
        old.as_object_mut().unwrap().remove("reflection");
        old["archive"] = json!([&check]);
        let mut migrated: Study = serde_json::from_value(old).unwrap();
        migrated
            .reflection
            .start(&migrated.memory, &migrated.archive);
        assert!(!migrated.reflection.reserve(Material::Practice, &check));
    }

    #[test]
    fn signals_distinguish_coverage_ranking_and_actual_forgetting() {
        let mut s = Study::default();
        let c = contrast(3, false);
        s.reflection
            .observe(Material::Practice, &[], &[], &s.reader.policy);
        assert_eq!(s.curiosity(), 3);
        s.reflection
            .observe(Material::Unlabelled, &c.rows, &c.correct, &s.reader.policy);
        assert_eq!(s.curiosity(), 1);
        s.memory.push_back(c);
        s.archive.extend([contrast(4, true), contrast(5, false)]);
        assert!(!s.compare(vec![proposal(1)]).is_null());
        assert_eq!(s.curiosity(), 2);
        assert!(s.reflection.regression.is_some());
        for _ in 0..HISTORY {
            s.reflection.push(0);
        }
        assert_eq!(s.curiosity(), 0);
    }
}
