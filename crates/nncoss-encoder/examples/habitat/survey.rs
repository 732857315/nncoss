//! 从自身观察中发现异常并寻找后续实验。无环境、生成种子或正确规则的引用。
use super::{hypothesis::Rule, terrain::shape};
use nncoss_encoder::Brain;
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;

const UNKNOWN: usize = usize::MAX;
const SHORTLIST: usize = 48;
const REPLAY: usize = 192;

#[derive(Default, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Evidence {
    pub experiments: usize,
    pub hits: usize,
    pub surprises: usize,
    pub retested: usize,
    pub confirmed: usize,
    pub example: Option<Value>,
}

#[derive(Serialize, Deserialize, Debug, PartialEq, Clone)]
struct Detour {
    failed: [usize; 3],
    goal: usize,
    route: Vec<usize>,
}

#[derive(Default, Serialize, Deserialize)]
pub struct Recoveries {
    pub arrived: usize,
    pub multi_step: usize,
    pub example: Option<Value>,
    active: Option<(Detour, usize)>,
}

impl Recoveries {
    fn step(&mut self, action: usize, to: usize) -> Result<(), String> {
        if let Some((plan, index)) = &mut self.active {
            if plan.route.get(*index) != Some(&action) {
                return Err("绕行路线与动作不符".into());
            }
            *index += 1;
            if *index == plan.route.len() {
                if to != plan.goal {
                    return Err("绕行没有到达预期状态".into());
                }
                self.arrived += 1;
                self.multi_step += usize::from(*index > 1);
                if *index > 1 || self.example.is_none() {
                    self.example = Some(json!(plan));
                }
                self.active = None;
            }
        }
        Ok(())
    }
}

pub struct Lab {
    actions: usize,
    bits: usize,
    mask: usize,
    rules: Vec<Rule>,
    observed: Vec<usize>,
    doubts: Vec<Option<Value>>,
    missed: Option<([usize; 3], usize)>,
    pub evidence: Evidence,
}

impl Lab {
    pub fn new(rank: usize) -> Self {
        let (nodes, actions, bits) = shape(rank);
        Self {
            actions,
            bits,
            mask: (1 << bits) - 1,
            rules: vec![Rule::new(bits); nodes * actions],
            observed: vec![UNKNOWN; (nodes * actions) << bits],
            doubts: vec![None; nodes * actions],
            missed: None,
            evidence: Evidence::default(),
        }
    }

    fn key(&self, s: usize, a: usize) -> usize {
        (s >> self.bits) * self.actions + a
    }

    pub fn predict(&self, s: usize, a: usize) -> Option<usize> {
        let signal = s & self.mask;
        self.rules[self.key(s, a)]
            .forecast(signal)
            .map(|e| e ^ signal)
    }

    // 只对第一次遇到的 (地点, 灯态, 动作) 核分。经过熟路不会奖给自己一次命中。
    fn record(&mut self, [s, a, t]: [usize; 3], forecast: Option<usize>) -> Result<bool, String> {
        let edge = s * self.actions + a;
        if self.observed[edge] != UNKNOWN {
            if self.observed[edge] != t {
                return Err("相同行动的结果发生冲突".into());
            }
            return Ok(false);
        }
        let key = self.key(s, a);
        let signal = s & self.mask;
        let rule = &mut self.rules[key];
        let mistake = forecast.is_some_and(|p| p != t);
        self.missed = forecast.filter(|&p| p != t).map(|p| ([s, a, t], p));
        let old = mistake.then(|| rule.masks().to_vec());
        rule.observe(signal, t ^ signal)?;
        self.observed[edge] = t;
        let e = &mut self.evidence;
        e.experiments += 1;
        if self.doubts[key].is_some() {
            e.retested += 1;
        }
        if let Some(before) = old {
            e.surprises += 1;
            let problem = json!({"node":s>>self.bits,"action":a,"signals":signal,
                "predicted":forecast,"actual":t,"before":before,"after":rule.masks()});
            if e.confirmed == 0 {
                e.example = Some(problem.clone());
            }
            self.doubts[key] = Some(problem);
        } else if forecast == Some(t) {
            e.hits += 1;
            if let Some(mut problem) = self.doubts[key].take() {
                e.confirmed += 1;
                problem["test"] =
                    json!({"signals":signal,"predicted":forecast,"actual":t,"masks":rule.masks()});
                e.example = Some(problem);
            }
        }
        Ok(true)
    }

    // 只沿亲自走过的边寻路。尚未证实的外推只能成为实验对象，不能充当捷径。
    #[cfg(test)]
    fn plan(
        &self,
        at: usize,
        brain: &Brain,
        device: Option<&Device>,
    ) -> Result<VecDeque<usize>, String> {
        Ok(self.itinerary(at, brain, device, self.missed)?.0)
    }

    fn itinerary(
        &self,
        at: usize,
        brain: &Brain,
        device: Option<&Device>,
        mut missed: Option<([usize; 3], usize)>,
    ) -> Result<(VecDeque<usize>, Option<Detour>), String> {
        if self.evidence.experiments == self.observed.len() {
            return Ok((VecDeque::new(), None));
        }
        let mut pred = vec![UNKNOWN; self.observed.len() / self.actions];
        pred[at] = at * self.actions;
        let mut queue = VecDeque::from([(at, 0usize)]);
        let mut rows = vec![];
        let mut goals = vec![];
        while let Some((s, d)) = queue.pop_front() {
            // 落空的预测可以成为新目标。只有自己已找到另一条路才把它列入候选，
            // 再与直接探索比较。候选排序仍由同一张自编辑策略网络决定。
            if let Some((failed, goal)) = missed
                && goal == s
                && d > 0
            {
                let unknown = self.observed[s * self.actions..(s + 1) * self.actions]
                    .iter()
                    .filter(|&&t| t == UNKNOWN)
                    .count();
                rows.push(
                    [
                        32,
                        32,
                        32 * unknown / self.actions,
                        32,
                        0,
                        32 / (1 + d),
                        32,
                        0,
                    ]
                    .map(|x| x as i16),
                );
                goals.push((s, None, Some(failed)));
                missed = None;
            }
            if rows.len() >= SHORTLIST && missed.is_none() {
                break;
            }
            for a in 0..self.actions {
                let edge = s * self.actions + a;
                let t = self.observed[edge];
                if t != UNKNOWN {
                    if pred[t] == UNKNOWN {
                        pred[t] = edge;
                        queue.push_back((t, d + 1));
                    }
                    continue;
                }
                if rows.len() >= SHORTLIST {
                    continue;
                }
                let k = self.key(s, a);
                let r = &self.rules[k];
                let signal = s & self.mask;
                let doubt = self.doubts[k].is_some();
                let forecast = r.forecast(signal);
                // 不确定性、假设分歧、样本稀缺、反例、新地点动作、
                // 路程、可检验的猜想、可区分已有解释的条件。
                let possible = r.masks().len();
                let ambiguity = possible > 1 && forecast.is_none();
                rows.push(
                    [
                        32 * usize::from(forecast.is_none()),
                        (possible.saturating_sub(1) * 8).min(32),
                        32 / (1 + r.samples()),
                        32 * usize::from(doubt),
                        32 * usize::from(r.samples() == 0),
                        32 / (1 + d),
                        32 * usize::from(forecast.is_some()),
                        32 * usize::from(ambiguity),
                    ]
                    .map(|x| x as i16),
                );
                goals.push((s, Some(a), None));
            }
        }
        let i = brain
            .choose(device, &rows)?
            .ok_or("仍有未知动作但找不到可达实验")?;
        let (goal, action, failed) = goals[i];
        let mut s = goal;
        let mut path = VecDeque::new();
        while s != at {
            let edge = pred[s];
            path.push_front(edge % self.actions);
            s = edge / self.actions;
        }
        let detour = if let Some(failed) = failed {
            let plan = Detour {
                failed,
                goal,
                route: path.iter().copied().collect(),
            };
            path.extend(self.itinerary(goal, brain, device, None)?.0);
            Some(plan)
        } else {
            path.push_back(action.ok_or("缺少实验动作")?);
            None
        };
        Ok((path, detour))
    }

    pub fn info(&self) -> Value {
        json!({"evidence":self.evidence,"total":self.observed.len(),
            "pending_questions":self.doubts.iter().zip(&self.rules).filter(|(p,r)|p.is_some() && r.samples()<=self.mask).count()})
    }
}

#[derive(Serialize, Deserialize)]
pub struct Survey {
    pub rank: usize,
    start: usize,
    pub at: usize,
    pub steps: usize,
    samples: Vec<[usize; 3]>,
    pending: VecDeque<usize>,
    pub last: Option<[usize; 3]>,
    prefix_steps: usize,
    pub recoveries: Recoveries,
}

impl Survey {
    pub fn new(rank: usize, start: usize) -> Self {
        Self {
            rank,
            start,
            at: start,
            steps: 0,
            samples: vec![],
            pending: VecDeque::new(),
            last: None,
            prefix_steps: 0,
            recoveries: Default::default(),
        }
    }

    pub fn restore(&self, check: impl Fn(usize, usize) -> usize) -> Result<Lab, String> {
        let (nodes, actions, bits) = shape(self.rank);
        let n = nodes << bits;
        if self.rank == 0
            || self.start >= n
            || self.at >= n
            || self.samples.len() > n * actions
            || self.pending.len() > 2 * n
            || self.steps < self.samples.len()
            || self.steps > 2 * n * n * actions
            || self.prefix_steps > self.steps
        {
            return Err("探索记录越界".into());
        }
        let mut lab = Lab::new(self.rank);
        for &[s, a, t] in &self.samples {
            if s >= n
                || a >= actions
                || t >= n
                || check(s, a) != t
                || !lab.record([s, a, t], lab.predict(s, a))?
            {
                return Err("探索记录与环境不一致".into());
            }
        }
        if let Some((plan, index)) = &self.recoveries.active {
            if lab.missed != Some((plan.failed, plan.goal))
                || *index >= plan.route.len()
                || plan.route.len() >= n
                || !self
                    .pending
                    .iter()
                    .copied()
                    .take(plan.route.len() - index)
                    .eq(plan.route[*index..].iter().copied())
            {
                return Err("绕行目标或进度与待执行计划不符".into());
            }
            let mut pos = plan.failed[2];
            for (i, &a) in plan.route.iter().enumerate() {
                if a >= actions || (i == *index && pos != self.at) {
                    return Err("绕行位置与存档不符".into());
                }
                pos = lab.observed[pos * actions + a];
                if pos == UNKNOWN {
                    return Err("绕行使用了未走过的转移".into());
                }
            }
            if pos != plan.goal {
                return Err("绕行计划无法到达原目标".into());
            }
        }
        let mut at = self.at;
        for (i, &a) in self.pending.iter().enumerate() {
            if a >= actions {
                return Err("探索路线动作越界".into());
            }
            at = lab.observed[at * actions + a];
            if (at == UNKNOWN) != (i + 1 == self.pending.len()) {
                return Err("待执行实验路线无效".into());
            }
        }
        Ok(lab)
    }

    pub fn choose(
        &mut self,
        lab: &Lab,
        brain: &Brain,
        device: &Device,
    ) -> Result<Option<usize>, String> {
        if self.pending.is_empty() {
            let (path, detour) = lab.itinerary(self.at, brain, Some(device), lab.missed)?;
            self.pending = path;
            self.recoveries.active = detour.map(|p| (p, 0));
        }
        Ok(self.pending.pop_front())
    }

    pub fn observe(
        &mut self,
        lab: &mut Lab,
        action: usize,
        t: usize,
        prediction: Option<usize>,
    ) -> Result<(), String> {
        self.recoveries.step(action, t)?;
        let row = [self.at, action, t];
        if lab.record(row, prediction)? {
            self.samples.push(row);
            if self.samples.len() <= REPLAY {
                self.prefix_steps = self.steps + 1;
            }
        }
        self.steps += 1;
        self.at = t;
        self.last = Some(row);
        Ok(())
    }

    pub fn finish(&self, lab: &Lab, policy: &Brain) -> Result<Atlas, String> {
        if lab.observed.contains(&UNKNOWN) {
            return Err("不能用未观察的答案复盘".into());
        }
        let atlas = Atlas {
            rank: self.rank,
            start: self.start,
            map: lab.observed.clone(),
        };
        let original = atlas.replay(policy)?;
        if original.moves != self.prefix_steps {
            return Err("策略回放无法复现探索路径".into());
        }
        Ok(atlas)
    }
}

#[derive(Serialize, Deserialize)]
pub struct Atlas {
    pub rank: usize,
    start: usize,
    map: Vec<usize>,
}

#[derive(Serialize)]
pub struct Performance {
    pub moves: usize,
    pub hits: usize,
    pub experiments: usize,
    pub arrived: usize,
}
impl Performance {
    pub fn cost(&self) -> usize {
        self.moves + self.experiments - self.hits - self.arrived
    }
}

impl Atlas {
    pub fn validate(&self) -> Result<(), String> {
        let (nodes, actions, bits) = shape(self.rank);
        let n = nodes << bits;
        if self.rank == 0
            || self.start >= n
            || self.map.len() != n * actions
            || self.map.iter().any(|&x| x >= n)
        {
            return Err("旧区域存档无效".into());
        }
        Ok(())
    }

    // 所有候选从空知识、同一起点重新探索，预算按不同实验数计，行走成本另计。
    pub fn replay(&self, brain: &Brain) -> Result<Performance, String> {
        let mut lab = Lab::new(self.rank);
        let mut at = self.start;
        let mut moves = 0;
        let experiments = REPLAY.min(self.map.len());
        let mut repairs = Recoveries::default();
        for _ in 0..experiments {
            let (path, detour) = lab.itinerary(at, brain, None, lab.missed)?;
            repairs.active = detour.map(|p| (p, 0));
            moves += path.len();
            for a in path {
                let prediction = lab.predict(at, a);
                let t = self.map[at * lab.actions + a];
                repairs.step(a, t)?;
                lab.record([at, a, t], prediction)?;
                at = t;
            }
        }
        Ok(Performance {
            moves,
            hits: lab.evidence.hits,
            arrived: repairs.arrived,
            experiments,
        })
    }
}

#[cfg(test)]
#[path = "survey_tests.rs"]
mod tests;
