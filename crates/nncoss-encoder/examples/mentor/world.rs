//! 出题端。隐藏状态表只用于返回单次实验结果和事后核分。
use nncoss_encoder::{
    Brain,
    discovery::{Inquiry, Shape},
};
use nncoss_nn::Device;
use serde::Serialize;

pub const LEVELS: [Shape; 5] = [
    level(4, 1, 2),
    level(5, 2, 2),
    level(5, 2, 3),
    level(6, 2, 3),
    level(6, 2, 4),
];

const fn level(state_bits: usize, action_bits: usize, max_inputs: usize) -> Shape {
    Shape {
        state_bits,
        action_bits,
        max_inputs,
    }
}

pub struct World {
    shape: Shape,
    hidden: Vec<usize>,
    target: Option<(usize, usize, usize)>,
}

struct Dice(u64);
impl Dice {
    fn draw(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((self.0 >> 32) * n as u64) >> 32) as usize
    }
}

// 每道题至少有一条接线用足本关的依赖位数。选择集、复核集、盲测集各有独立的种子。
pub fn exams(shape: Shape, seed: u64, count: usize) -> Vec<World> {
    let Shape {
        state_bits: n,
        action_bits: k,
        max_inputs: r,
    } = shape;
    let mut rng = Dice(seed);
    (0..count)
        .map(|_| {
            let mut hidden = vec![0; 1 << (n + k)];
            for bit in 0..n {
                let mut inputs: Vec<_> = (0..n + k).collect();
                for i in 0..r {
                    inputs.swap(i, i + rng.draw(n + k - i));
                }
                let table = loop {
                    let f = rng.draw(1 << (1 << r));
                    if bit != 0
                        || (0..r).all(|b| {
                            (0..1 << r).any(|j| ((f >> j) ^ (f >> (j ^ (1 << b)))) & 1 != 0)
                        })
                    {
                        break f;
                    }
                };
                for (i, v) in hidden.iter_mut().enumerate() {
                    let row = inputs[..r]
                        .iter()
                        .fold(0, |acc, &j| 2 * acc + ((i >> j) & 1));
                    *v |= ((table >> row) & 1) << bit;
                }
            }
            World {
                shape,
                hidden,
                target: None,
            }
        })
        .collect()
}

// 迁移试题。六个内部格，两个动作位分别控制左右边界，规则编号不传给学生。
pub fn automata() -> Vec<World> {
    (0..256usize)
        .map(|rule| {
            let hidden = (0..256usize)
                .map(|i| {
                    let padded = ((i & 1) << 7) | ((i >> 2) << 1) | ((i >> 1) & 1);
                    (0..6).fold(0, |out, j| out | (((rule >> ((padded >> j) & 7)) & 1) << j))
                })
                .collect();
            World {
                shape: level(6, 2, 3),
                hidden,
                target: None,
            }
        })
        .collect()
}

// 教师选一个需要多步的目标。学生只收到起点和目标，不知道路径和距离。
// 没有其他可达状态时，要求证明某个不同的目标不可达。
pub fn assign(mut worlds: Vec<World>, route_only: bool) -> Vec<World> {
    if route_only {
        for (i, w) in worlds.iter_mut().enumerate() {
            let states = 1 << w.shape.state_bits;
            let actions = 1 << w.shape.action_bits;
            let start = (7 * i + 1) % states;
            let mut dist = vec![usize::MAX; states];
            dist[start] = 0;
            for d in 0..states {
                if !dist.contains(&d) {
                    break;
                }
                for (j, &to) in w.hidden.iter().enumerate() {
                    if dist[j / actions] == d {
                        dist[to] = dist[to].min(d + 1);
                    }
                }
            }
            let goal = (0..states)
                .filter(|&t| t != start && dist[t] != usize::MAX)
                .max_by_key(|&t| dist[t])
                .unwrap_or((start + 1) % states);
            w.target = Some((start, goal, dist[goal]));
        }
    }
    worlds
}

pub struct Trial {
    pub observed: Vec<[usize; 3]>,
    pub agent: Inquiry,
    pub goal_at: usize,
    pub length: Option<usize>,
}

impl World {
    pub fn trial(
        &self,
        brain: &Brain,
        device: Option<&Device>,
        complete: bool,
    ) -> Result<Trial, String> {
        let mut agent = Inquiry::new(self.shape)?;
        let mut observed = vec![];
        let mut length = None;
        let mut goal_at = None;
        let record = |agent: &mut Inquiry,
                      observed: &mut Vec<[usize; 3]>,
                      [s, a]: [usize; 2]|
         -> Result<(), String> {
            let t = self.hidden[(s << self.shape.action_bits) | a];
            agent.observe([s, a, t])?;
            observed.push([s, a, t]);
            if observed.len() > self.hidden.len() {
                return Err("重复探索无法结束".into());
            }
            Ok(())
        };
        if let Some((start, goal, d)) = self.target {
            while let Some(step) = agent.ask_for_goal(brain, device, start, goal)? {
                record(&mut agent, &mut observed, step)?;
            }
            goal_at = Some(observed.len());
            if let Some(path) = agent.route(start, goal)? {
                let mut at = start;
                for &[s, a, t] in &path {
                    if s != at || self.hidden[(s << self.shape.action_bits) | a] != t {
                        return Err("独立执行计划失败".into());
                    }
                    at = t;
                }
                if at != goal || path.len() < d {
                    return Err("目标或路径长度有误".into());
                }
                length = Some(path.len());
            } else if d != usize::MAX {
                return Err("误报不可达".into());
            }
        }
        if self.target.is_none() || complete {
            // 目标完成后的补测单独计数，用默认探索策略核验全表。
            let base = Brain::explorer();
            let policy = if self.target.is_some() { &base } else { brain };
            while let Some(step) = agent.ask(policy, device)? {
                record(&mut agent, &mut observed, step)?;
            }
        }
        if agent
            .predictions()
            .iter()
            .zip(&self.hidden)
            .any(|(p, &v)| p.is_some_and(|a| a != v))
        {
            return Err("部分预测失实".into());
        }
        let goal_at = goal_at.unwrap_or(observed.len());
        Ok(Trial {
            observed,
            agent,
            goal_at,
            length,
        })
    }
}

// 复盘时比较相同环境上的实际探索代价。正确性是前提，不用错误预测换取更早停止。
pub fn cost(brain: &Brain, set: &[World]) -> Result<usize, String> {
    let mut total = 0;
    for world in set {
        let trial = world.trial(brain, None, false)?;
        total += trial.goal_at;
    }
    Ok(total)
}

#[derive(Default, Serialize)]
pub struct Report {
    pub worlds: usize,
    pub transitions: usize,
    pub initial: usize,
    pub evolved: usize,
    pub held_out: usize,
    pub better: usize,
    pub worse: usize,
    pub min_width: usize,
    pub max_width: usize,
    pub map_queries: usize,
    pub early: usize,
    pub longest: usize,
    pub multi_step: usize,
    pub unreachable: usize,
}

// 封存策略后才运行盲测。同时核对每个生成的神经网络在完整状态表上的前向。
pub fn grade(brain: &Brain, set: &[World], device: &Device) -> Result<Report, String> {
    let base = Brain::explorer();
    let mut report = Report {
        worlds: set.len(),
        min_width: usize::MAX,
        ..Report::default()
    };
    for world in set {
        let frozen = world.trial(&base, None, false)?;
        let student = world.trial(brain, Some(device), true)?;
        let net = student.agent.compile()?;
        if net.run(device)? != world.hidden {
            return Err("生成的转移网络有误".into());
        }
        let (a, b) = (frozen.goal_at, student.goal_at);
        report.map_queries += student.observed.len();
        report.early += usize::from(b < student.observed.len());
        if let Some(len) = student.length {
            report.longest = report.longest.max(len);
            report.multi_step += usize::from(len > 1);
        } else if world.target.is_some() {
            report.unreachable += 1;
        }
        report.initial += a;
        report.evolved += b;
        report.transitions += world.hidden.len();
        report.held_out += world.hidden.len() - student.observed.len();
        report.better += usize::from(b < a);
        report.worse += usize::from(b > a);
        report.min_width = report.min_width.min(net.width());
        report.max_width = report.max_width.max(net.width());
    }
    Ok(report)
}
