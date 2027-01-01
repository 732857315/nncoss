//! 学习者只接收环境规格、当前位置和实际走过的转移。复盘接口没有环境句柄。
use super::world::LEVELS;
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
            last: None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.policy.validate()?;
        self.frozen.validate()?;
        for memory in self.memory.iter().flatten() {
            memory.validate()?;
        }
        Ok(())
    }

    pub fn summary(&self) -> Value {
        json!({"steps":self.steps,"reviews":self.reviews,"edits":self.edits,
            "structural_edits":self.structural_edits,"proposals":self.proposals,
            "width":self.policy.width(),"initial_width":self.frozen.width(),
            "stats":self.stats,"last_review":self.last})
    }

    fn draw(&mut self, n: usize) -> usize {
        self.rng = self
            .rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((self.rng >> 32) * n as u64) >> 32) as usize
    }

    // 由新鲜度和最近一次可改进程度在相邻区域间选择。随经历增多逐渐降低访问奖励。
    fn destination(&mut self, level: usize) -> usize {
        let mut best = (0, level);
        for i in level.saturating_sub(1)..=(level + 1).min(K - 1) {
            let noise = self.draw(64);
            let s = &self.stats[i];
            let curiosity = 512 / (s.visits + 1).isqrt() as usize;
            best = best.max((curiosity + s.last_gain + noise, i));
        }
        best.1
    }

    pub fn reflect(
        &mut self,
        trip: &Journey,
        q: &Inquiry,
        device: &Device,
    ) -> Result<usize, String> {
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

        let mut choices = self.policy.edits()?;
        let mut best = (live, self.policy.width());
        let mut selected = None;
        let mut tried = 0;
        let mut rejected = 0;
        let mut old_cost = [None; K];
        // 限制每轮回放算量，不按编辑类别安排顺序。每个候选还要经自己的旧经历检验。
        for _ in 0..choices.len().min(12) {
            let i = self.draw(choices.len());
            let edit = choices.swap_remove(i);
            let mut candidate = self.policy.clone();
            if candidate.edit(edit).is_err() {
                continue;
            }
            tried += 1;
            let score = (home.replay(&candidate)?, candidate.width());
            if score >= best {
                continue;
            }
            let mut retained = true;
            for (m, old) in self.memory.iter().zip(&mut old_cost) {
                let Some(m) = m else { continue };
                let cost = match *old {
                    Some(c) => c,
                    None => *old.insert(m.replay(&self.policy)?),
                };
                if m.replay(&candidate)? > cost {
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
        self.stats[level].last_gain = (live - best.0) * 256 / live.max(1);
        self.memory[level] = Some(home);
        self.reviews += 1;
        self.proposals += tried;
        let next = self.destination(level);
        self.last = Some(
            json!({"review":self.reviews,"steps":self.steps,"level":level+1,
            "next_level":next+1,"live":live,"frozen":frozen,"replay_after":best.0,
            "width":[before,self.policy.width()],"edit":edit,"tried":tried,"rejected":rejected,
            "inferred_units":net.width(),"inferred":inferred,"transitions":seen.len()}),
        );
        Ok(next)
    }
}
