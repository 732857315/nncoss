//! 学习者只接收环境规格、当前位置和实际走过的转移。复盘接口没有环境句柄。
use super::{
    survey::{Atlas, Lab, Survey},
    terrain::shape,
    world::LEVELS,
};
use nncoss_encoder::{Brain, discovery::Inquiry};
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::VecDeque;

const K: usize = LEVELS.len();

#[derive(Serialize, Deserialize)]
pub struct Journey {
    pub level: usize,
    pub start: usize,
    pub trace: Vec<[usize; 3]>,
    pending: VecDeque<usize>,
}

impl Journey {
    #[cfg(test)]
    pub fn new(level: usize, start: usize) -> Self {
        Self {
            level,
            start,
            trace: vec![],
            pending: VecDeque::new(),
        }
    }

    pub fn at(&self) -> usize {
        self.trace.last().map_or(self.start, |r| r[2])
    }

    pub fn restore(&self) -> Result<Inquiry, String> {
        let shape = *LEVELS.get(self.level).ok_or("未知环境规格")?;
        let states = 1 << shape.state_bits;
        let actions = 1 << shape.action_bits;
        if self.start >= states
            || self.pending.len() > states
            || self.pending.iter().any(|&a| a >= actions)
            || self.trace.len() > states * actions * states
        {
            return Err("行程越界".into());
        }
        let mut at = self.start;
        let mut q = Inquiry::new(shape)?;
        for &row in &self.trace {
            if row[0] != at {
                return Err("行程中断".into());
            }
            q.observe(row)?;
            at = row[2];
        }
        Ok(q)
    }

    pub fn choose(
        &mut self,
        q: &Inquiry,
        policy: &Brain,
        device: &Device,
    ) -> Result<Option<usize>, String> {
        if self.pending.is_empty() {
            self.pending = q.expedition(policy, Some(device), self.at())?.into();
        }
        Ok(self.pending.pop_front())
    }

    pub fn observe(&mut self, q: &mut Inquiry, action: usize, to: usize) -> Result<(), String> {
        let row = [self.at(), action, to];
        q.observe(row)?;
        self.trace.push(row);
        Ok(())
    }
}

// 每种复杂度仅保留最近一次归纳得到的地图，可随时换策略重走。
// 地图来自自主观察和假设消除，绝不读取出题端的真实转移表。
#[derive(Serialize, Deserialize)]
struct Memory {
    level: usize,
    start: usize,
    map: Vec<usize>,
}

impl Memory {
    fn validate(&self) -> Result<(), String> {
        let shape = *LEVELS.get(self.level).ok_or("记忆规格无效")?;
        let n = 1 << shape.state_bits;
        if self.map.len() != n << shape.action_bits
            || self.start >= n
            || self.map.iter().any(|&x| x >= n)
        {
            return Err("记忆越界".into());
        }
        Ok(())
    }

    fn replay(&self, policy: &Brain) -> Result<usize, String> {
        let shape = LEVELS[self.level];
        let mut q = Inquiry::new(shape)?;
        let mut at = self.start;
        let mut steps = 0;
        for _ in 0..=self.map.len() {
            let path = q.expedition(policy, None, at)?;
            if path.is_empty() {
                if q.predictions()
                    .into_iter()
                    .ne(self.map.iter().copied().map(Some))
                {
                    return Err("回想与已归纳地图冲突".into());
                }
                return Ok(steps);
            }
            steps += path.len();
            for a in path {
                let t = self.map[(at << shape.action_bits) | a];
                q.observe([at, a, t])?;
                at = t;
            }
        }
        Err("回想未收敛".into())
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Stats {
    visits: u64,
    live_steps: u64,
    frozen_steps: u64,
    better: u64,
    worse: u64,
    inferred: u64,
    transitions: u64,
    last_gain: usize,
}

#[derive(Default, Serialize, Deserialize)]
struct Progress {
    regions: u64,
    experiments: u64,
    hits: u64,
    surprises: u64,
    retested: u64,
    confirmed: u64,
    arrived: u64,
    multi_step: u64,
    detour: Option<Value>,
    max_rank: usize,
    example: Option<Value>,
}

#[derive(Serialize, Deserialize)]
pub struct Mind {
    pub policy: Brain,
    frozen: Brain,
    rng: u64,
    pub steps: u64,
    pub reviews: u64,
    edits: u64,
    structural_edits: u64,
    proposals: u64,
    stats: [Stats; K],
    memory: [Option<Memory>; K],
    #[serde(default)]
    progress: Progress,
    #[serde(default)]
    archive: VecDeque<Atlas>,
    pub last: Option<Value>,
}

impl Mind {
    pub fn new(policy: Brain, rng: u64) -> Self {
        Self {
            frozen: policy.clone(),
            policy,
            rng,
            steps: 0,
            reviews: 0,
            edits: 0,
            structural_edits: 0,
            proposals: 0,
            stats: Default::default(),
            memory: Default::default(),
            archive: Default::default(),
            progress: Default::default(),
            last: None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.policy.validate()?;
        self.frozen.validate()?;
        if self.archive.len() > 3 {
            return Err("近期区域存档超出容量".into());
        }
        for atlas in &self.archive {
            atlas.validate()?;
        }
        for memory in self.memory.iter().flatten() {
            memory.validate()?;
        }
        Ok(())
    }

    pub fn summary(&self) -> Value {
        json!({"steps":self.steps,"reviews":self.reviews,"edits":self.edits,
            "structural_edits":self.structural_edits,"proposals":self.proposals,
            "width":self.policy.width(),"initial_width":self.frozen.width(),
            "stats":self.stats,"progress":self.progress,"last_review":self.last})
    }

    fn draw(&mut self, n: usize) -> usize {
        self.rng = self
            .rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((self.rng >> 32) * n as u64) >> 32) as usize
    }

    pub fn reflect(&mut self, trip: &Journey, q: &Inquiry, device: &Device) -> Result<(), String> {
        let level = trip.level;
        let net = q.compile()?;
        let map = net.run(device)?;
        if q.predictions()
            .into_iter()
            .ne(map.iter().copied().map(Some))
        {
            return Err("归纳网络前向与推断不符".into());
        }
        let home = Memory {
            level,
            start: trip.start,
            map,
        };
        let live = trip.trace.len();
        if home.replay(&self.policy)? != live {
            return Err("原策略回放无法复现实际经历".into());
        }
        // 此时本轮行动已全部结束。冻结策略仅作事后对照，不参与选取动作或候选。
        let frozen = home.replay(&self.frozen)?;
        let mut seen = vec![false; home.map.len()];
        for &[s, a, _] in &trip.trace {
            seen[(s << LEVELS[level].action_bits) | a] = true;
        }
        let inferred = seen.iter().filter(|&&v| !v).count();
        let s = &mut self.stats[level];
        s.inferred += inferred as u64;
        s.transitions += seen.len() as u64;
        s.visits += 1;
        s.live_steps += live as u64;
        s.frozen_steps += frozen as u64;
        s.better += u64::from(live < frozen);
        s.worse += u64::from(live > frozen);

        let (cost, decision) = self.revise(live, |b| home.replay(b))?;
        self.stats[level].last_gain = (live - cost) * 256 / live.max(1);
        self.memory[level] = Some(home);
        self.last = Some(
            json!({"review":self.reviews,"steps":self.steps,"mode":"classic","level":level+1,
            "next_mode":"signals","live":live,"frozen":frozen,"revision":decision,
            "inferred_units":net.width(),"inferred":inferred,"transitions":seen.len()}),
        );
        Ok(())
    }

    pub fn reflect_survey(&mut self, survey: &Survey, lab: &Lab) -> Result<usize, String> {
        let home = survey.finish(lab, &self.policy)?;
        let live = home.replay(&self.policy)?;
        let frozen = home.replay(&self.frozen)?;
        let (_, revision) = self.revise(live.cost(), |b| Ok(home.replay(b)?.cost()))?;
        let rank = survey.rank;
        let e = &lab.evidence;
        let p = &mut self.progress;
        p.regions += 1;
        p.max_rank = p.max_rank.max(rank);
        p.experiments += e.experiments as u64;
        p.hits += e.hits as u64;
        p.surprises += e.surprises as u64;
        p.retested += e.retested as u64;
        p.confirmed += e.confirmed as u64;
        p.arrived += survey.recoveries.arrived as u64;
        p.multi_step += survey.recoveries.multi_step as u64;
        if survey.recoveries.multi_step > 0 {
            p.detour = survey.recoveries.example.clone();
        }
        if e.confirmed > 0 {
            p.example = e.example.clone();
        }
        // 按刚刚亲身取得的可验证预测和绕路代价调整难度。参照策略只记录，不干预。
        let next = if e.hits > e.surprises && survey.steps <= 4 * e.experiments {
            rank.saturating_add(1).min(super::terrain::MAX_RANK)
        } else if e.hits < e.surprises || survey.steps > 6 * e.experiments {
            rank.saturating_sub(1).max(1)
        } else {
            rank
        };
        self.last = Some(
            json!({"review":self.reviews,"steps":self.steps,"mode":"signals","rank":rank,
            "shape":shape(rank),"next_rank":next,"walk":survey.steps,"evidence":e,
            "recoveries":survey.recoveries,"prefix":live,"frozen_prefix":frozen,"revision":revision}),
        );
        if self.archive.len() == 3 {
            self.archive.pop_front();
        }
        self.archive.push_back(home);
        Ok(next)
    }

    fn revise(
        &mut self,
        live: usize,
        evaluate: impl Fn(&Brain) -> Result<usize, String>,
    ) -> Result<(usize, Value), String> {
        let mut choices = self.policy.edits()?;
        let mut best = (live, self.policy.width());
        let mut selected = None;
        let mut tried = 0;
        let mut rejected = 0;
        let mut old_cost = vec![None; K + self.archive.len()];
        // 限制每轮回放算量，不按编辑类别安排顺序。每个候选还要经自己的旧经历检验。
        for _ in 0..choices.len().min(12) {
            let i = self.draw(choices.len());
            let edit = choices.swap_remove(i);
            let mut candidate = self.policy.clone();
            if candidate.edit(edit).is_err() {
                continue;
            }
            tried += 1;
            let score = (evaluate(&candidate)?, candidate.width());
            if score >= best {
                continue;
            }
            let mut retained = true;
            // 最近地图用固定实验预算复盘，早期地图仍用原来完整的行走代价。
            for (i, old) in old_cost.iter_mut().enumerate() {
                let cost = |brain: &Brain| -> Result<usize, String> {
                    if i < K {
                        self.memory[i].as_ref().map_or(Ok(0), |m| m.replay(brain))
                    } else {
                        Ok(self.archive[i - K].replay(brain)?.cost())
                    }
                };
                let previous = match *old {
                    Some(c) => c,
                    None => *old.insert(cost(&self.policy)?),
                };
                if cost(&candidate)? > previous {
                    retained = false;
                    break;
                }
            }
            if retained {
                best = score;
                selected = Some((edit, candidate));
            } else {
                rejected += 1;
            }
        }
        let before = self.policy.width();
        let edit = selected.map(|(edit, next)| {
            self.edits += 1;
            self.structural_edits += u64::from(next.width() != before);
            self.policy = next;
            edit
        });
        self.reviews += 1;
        self.proposals += tried;
        Ok((
            best.0,
            json!({"cost":[live,best.0],"width":[before,self.policy.width()],
            "edit":edit,"tried":tried,"rejected":rejected}),
        ))
    }
}
