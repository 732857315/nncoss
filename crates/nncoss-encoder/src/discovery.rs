//! 可复位或连续环境的主动探索。每个输出位依赖至多 k 个输入位。
//! 只保留输入集合和已观测的局部真值，避免枚举所有真值表。
use super::{
    Brain, Encoder,
    plastic::Row,
    think::{Search, plan, search},
};
use nncoss_nn::{
    Device,
    layers::{Activation, Linear, Mlp},
    task::Output,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub state_bits: usize,
    pub action_bits: usize,
    pub max_inputs: usize,
}

#[derive(Clone)]
struct Point {
    // 在每一个仍可能的输入集合下，当前实验的输出是否已知。
    yes: [u128; 8],
    no: [u128; 8],
    distance: u32,
}

pub struct Inquiry {
    shape: Shape,
    active: Vec<u128>,
    agree: Vec<u128>,
    points: Vec<Point>,
}

enum Focus<'a> {
    Anywhere,
    Goal(&'a [bool], usize),
    Travel(&'a [usize]),
}

impl Inquiry {
    pub fn new(shape: Shape) -> Result<Self, String> {
        let Shape {
            state_bits: n,
            action_bits: k,
            max_inputs: r,
        } = shape;
        let d = n.saturating_add(k);
        if n == 0 || k == 0 || d > 8 || !(1..=4).contains(&r) || r > d {
            return Err(
                "状态和动作位均需为正，总位数最多 8，依赖数为 1..=4 且不能超过总位数".into(),
            );
        }
        // 每个掩码位对应一种接线，最多 C(8,4)=70 种。
        let len = 1usize << d;
        let mut agree = vec![0u128; len];
        for (bit, m) in (0..len).filter(|m| m.count_ones() == r as u32).enumerate() {
            for (difference, v) in agree.iter_mut().enumerate() {
                if m & difference == 0 {
                    *v |= 1u128 << bit;
                }
            }
        }
        Ok(Self {
            shape,
            active: vec![agree[0]; n],
            agree,
            points: vec![
                Point {
                    yes: [0; 8],
                    no: [0; 8],
                    distance: d as u32
                };
                len
            ],
        })
    }

    /// 观察失败不改变已有判断，便于调用方重测有冲突的样本。
    pub fn observe(&mut self, [s, a, t]: [usize; 3]) -> Result<(), String> {
        let Shape {
            state_bits: n,
            action_bits: k,
            ..
        } = self.shape;
        if s >= 1 << n || a >= 1 << k || t >= 1 << n {
            return Err("观察超出环境范围".into());
        }
        let input = s | (a << n);
        let old = &self.points[input];
        let mut pending = self.active.clone();
        for (i, v) in pending.iter_mut().enumerate() {
            *v &= !(if t & (1 << i) == 0 {
                old.yes[i]
            } else {
                old.no[i]
            });
            if *v == 0 {
                return Err(format!("第 {i} 位已有反例，当前依赖范围不能解释观察"));
            }
        }
        self.active = pending;
        for (j, p) in self.points.iter_mut().enumerate() {
            let same = self.agree[input ^ j];
            p.distance = p.distance.min((input ^ j).count_ones());
            for i in 0..n {
                if t & (1 << i) == 0 {
                    p.no[i] |= same;
                } else {
                    p.yes[i] |= same;
                }
            }
        }
        Ok(())
    }

    fn features(&self, p: &Point) -> Option<Row> {
        let mut uncertain = 0;
        let mut disagreement = 0;
        let mut missing = 0;
        let mut balanced = 0;
        let mut fewest = 32;
        let mut most = 0;
        for (i, &mask) in self.active.iter().enumerate() {
            let a = (p.yes[i] & mask).count_ones();
            let b = (p.no[i] & mask).count_ones();
            let total = mask.count_ones();
            if a == total || b == total {
                continue;
            }
            let gap = a.abs_diff(b);
            let rest = total - a - b;
            let spread = 32 - 32 * gap * gap / (total * total);
            uncertain += 1;
            disagreement += spread;
            missing += 32 * rest / total;
            balanced += 64 * a.min(b) / total;
            fewest = fewest.min(spread);
            most = most.max(spread);
        }
        if uncertain == 0 {
            return None;
        }
        let n = self.shape.state_bits as u32;
        let d = n + self.shape.action_bits as u32;
        Some(
            [
                disagreement / n,
                32 * uncertain / n,
                missing / n,
                balanced / n,
                32 * p.distance / d,
                fewest,
                most,
                missing / uncertain,
            ]
            .map(|v| v as i16),
        )
    }

    /// 设备前向用于实际探索。大量候选回放可使用同序整数内积。
    pub fn ask(
        &self,
        policy: &Brain,
        device: Option<&Device>,
    ) -> Result<Option<[usize; 2]>, String> {
        self.rank(policy, device, Focus::Anywhere)
    }

    /// 从已证实的可达区域和目标位的相容性中提取两个额外特征。
    /// 能证明到达或不可达时立即停止，未探索区域继续保持未知。
    pub fn ask_for_goal(
        &self,
        policy: &Brain,
        device: Option<&Device>,
        start: usize,
        goal: usize,
    ) -> Result<Option<[usize; 2]>, String> {
        let states = 1 << self.shape.state_bits;
        if start >= states || goal >= states {
            return Err("起点或目标越界".into());
        }
        match search(
            &self.predictions(),
            states,
            1 << self.shape.action_bits,
            start,
            goal,
        ) {
            Search::Open(reachable) => self.rank(policy, device, Focus::Goal(&reachable, goal)),
            _ => Ok(None),
        }
    }

    /// 自选一个能沿已知路径抵达的未知转移。返回的最后一个动作才是实验，
    /// 其余动作需要在环境中实际执行。空序列表示从当前位置已无可达的未知转移。
    pub fn expedition(
        &self,
        policy: &Brain,
        device: Option<&Device>,
        at: usize,
    ) -> Result<Vec<usize>, String> {
        let states = 1 << self.shape.state_bits;
        let actions = 1 << self.shape.action_bits;
        if at >= states {
            return Err("当前位置越界".into());
        }
        let table = self.predictions();
        let mut distance = vec![usize::MAX; states];
        let mut pred = vec![(0, 0); states];
        let mut queue = VecDeque::from([at]);
        distance[at] = 0;
        while let Some(s) = queue.pop_front() {
            for a in 0..actions {
                if let Some(t) = table[s * actions + a]
                    && distance[t] == usize::MAX
                {
                    pred[t] = (s, a);
                    distance[t] = distance[s] + 1;
                    queue.push_back(t);
                }
            }
        }
        let Some([mut s, a]) = self.rank(policy, device, Focus::Travel(&distance))? else {
            return Ok(vec![]);
        };
        let mut path = vec![a];
        while s != at {
            let (p, a) = pred[s];
            path.push(a);
            s = p;
        }
        path.reverse();
        Ok(path)
    }

    pub fn route(&self, start: usize, goal: usize) -> Result<Option<Vec<[usize; 3]>>, String> {
        let states = 1 << self.shape.state_bits;
        if start >= states || goal >= states {
            return Err("起点或目标越界".into());
        }
        match search(
            &self.predictions(),
            states,
            1 << self.shape.action_bits,
            start,
            goal,
        ) {
            Search::Path(path) => Ok(Some(path)),
            Search::Unreachable => Ok(None),
            Search::Open(_) => Err("目标尚未确定".into()),
        }
    }

    fn rank(
        &self,
        policy: &Brain,
        device: Option<&Device>,
        focus: Focus<'_>,
    ) -> Result<Option<[usize; 2]>, String> {
        policy.validate()?;
        let mut indices = vec![];
        let mut rows = vec![];
        for (i, p) in self.points.iter().enumerate() {
            if let Some(mut row) = self.features(p) {
                if let Focus::Travel(distances) = focus {
                    let d = distances[i & (distances.len() - 1)];
                    if d == usize::MAX {
                        continue;
                    }
                    // 用接近度替代目标模式下的可达标志，步行代价由策略自行权衡。
                    row[5] = (32 / (d + 1)) as i16;
                }
                if let Focus::Goal(reachable, goal) = focus {
                    row[5] = if reachable[i & (reachable.len() - 1)] {
                        32
                    } else {
                        0
                    };
                    let mut support = 0;
                    for (j, &mask) in self.active.iter().enumerate() {
                        let incompatible = if goal & (1 << j) == 0 {
                            p.yes[j]
                        } else {
                            p.no[j]
                        };
                        support += 32 * (mask & !incompatible).count_ones() / mask.count_ones();
                    }
                    row[7] = (support / self.shape.state_bits as u32) as i16;
                }
                indices.push(i);
                rows.push(row);
            }
        }
        let scores = if let Some(d) = device {
            policy.run(d, &rows)?
        } else {
            rows.iter().map(|row| policy.score(row) as f32).collect()
        };
        let n = self.shape.state_bits;
        Ok(scores
            .iter()
            .enumerate()
            .max_by_key(|(i, s)| (**s as i32, std::cmp::Reverse(*i)))
            .map(|(i, _)| [indices[i] & ((1 << n) - 1), indices[i] >> n]))
    }

    /// 仅返回全部可行接线一致支持的转移，状态为外层索引。
    pub fn predictions(&self) -> Vec<Option<usize>> {
        let Shape {
            state_bits: n,
            action_bits: k,
            ..
        } = self.shape;
        (0..self.points.len())
            .map(|i| {
                let p = &self.points[(i >> k) | ((i & ((1 << k) - 1)) << n)];
                let mut t = 0;
                for (j, &m) in self.active.iter().enumerate() {
                    if p.yes[j] & m == m {
                        t |= 1 << j;
                    } else if p.no[j] & m != m {
                        return None;
                    }
                }
                Some(t)
            })
            .collect()
    }

    /// 所有解释一致时，提取必要输入位，生成共享的合取隐元。
    pub fn compile(&self) -> Result<Circuit, String> {
        let table = self
            .predictions()
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("存在未确认的转移")?;
        let Shape {
            state_bits: n,
            action_bits: k,
            ..
        } = self.shape;
        let mut neurons = BTreeMap::new();
        for bit in 0..n {
            let mut relevant = 0;
            for j in 0..n + k {
                if table
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| (v ^ table[i ^ (1 << j)]) & (1 << bit) != 0)
                {
                    relevant |= 1 << j;
                }
            }
            // 每个有效的局部赋值只产生一个隐元，能够被多个输出位复用。
            for (i, &v) in table.iter().enumerate() {
                if i & !relevant == 0 && v & (1 << bit) != 0 {
                    *neurons.entry((relevant, i)).or_insert(0usize) |= 1 << bit;
                }
            }
        }
        if neurons.is_empty() {
            neurons.insert((0, 0), 0);
        }
        let mut first = vec![];
        let mut bias = vec![];
        let mut second = vec![0; neurons.len() * n];
        for (id, (&(relevant, i), &targets)) in neurons.iter().enumerate() {
            for j in 0..n + k {
                first.push(if relevant & (1 << j) == 0 {
                    0
                } else if i & (1 << j) != 0 {
                    1
                } else {
                    -1
                });
            }
            bias.push(1 - i.count_ones() as i16);
            for bit in 0..n {
                second[bit * neurons.len() + id] = ((targets >> bit) & 1) as i16;
            }
        }
        Ok(Circuit {
            shape: self.shape,
            first,
            bias,
            second,
        })
    }
}

#[derive(Debug, Serialize)]
pub struct Circuit {
    shape: Shape,
    first: Vec<i16>,
    bias: Vec<i16>,
    second: Vec<i16>,
}

impl Circuit {
    pub fn width(&self) -> usize {
        self.bias.len()
    }
    pub fn run(&self, device: &Device) -> Result<Vec<usize>, String> {
        let Shape {
            state_bits: n,
            action_bits: k,
            ..
        } = self.shape;
        let d = n + k;
        let h = self.width();
        let floats = |v: &[i16]| v.iter().copied().map(f32::from).collect();
        let net = Mlp::Plain {
            first: Linear::new(floats(&self.first), Some(floats(&self.bias)), h, d)?,
            second: Linear::new(floats(&self.second), None, n, h)?,
            activation: Activation::Relu,
        };
        let inputs = (0..1usize << d)
            .flat_map(|i| (0..d).map(move |j| ((i >> j) & 1) as f32))
            .collect();
        let outputs = net.run(&device.array(inputs)?)?.into_vec()?;
        if outputs.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err("预测值不在布尔域".into());
        }
        Ok(outputs
            .chunks_exact(n)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold(0, |s, (j, &v)| s | ((v as usize) << j))
            })
            .collect())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    discover: Query,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    shape: Shape,
    start: usize,
    goal: usize,
    #[serde(default = "Brain::explorer")]
    policy: Brain,
    #[serde(default)]
    route_only: bool,
    #[serde(default)]
    observe: Vec<[usize; 3]>,
}

pub(super) fn run(model: &Encoder, req: &Value, input: &[u8]) -> Result<Output, String> {
    let Request {
        discover:
            Query {
                shape,
                start,
                goal,
                policy,
                route_only,
                observe,
            },
    } = serde_json::from_value(req.clone()).map_err(|e| e.to_string())?;
    let mut agent = Inquiry::new(shape)?;
    let states = 1 << shape.state_bits;
    if start >= states || goal >= states || input.len() > 1024 * 1024 {
        return Err("起点、目标或观察文件越界".into());
    }
    let mut samples: Vec<[usize; 3]> = if input.is_empty() {
        vec![]
    } else {
        serde_json::from_slice(input).map_err(|e| e.to_string())?
    };
    samples.extend(observe);
    if samples.len() > 4096 {
        return Err("最多 4096 条观察".into());
    }
    for sample in samples {
        agent.observe(sample)?;
    }
    policy.validate()?;
    let ask = if route_only {
        agent.ask_for_goal(&policy, Some(model.device()), start, goal)?
    } else {
        agent.ask(&policy, Some(model.device()))?
    };
    let predictions = agent.predictions();
    let network = if predictions.iter().all(Option::is_some) {
        let net = agent.compile()?;
        let fitted = net.run(model.device())?;
        if fitted
            .iter()
            .copied()
            .map(Some)
            .ne(predictions.iter().copied())
        {
            return Err("合成网络未通过全表核验".into());
        }
        Some(net)
    } else {
        None
    };
    let path = plan(&predictions, states, 1 << shape.action_bits, start, goal);
    Ok(Output::json(
        json!({"status":if ask.is_some(){"exploring"}else if network.is_some(){"identified"}else{"decided"},
        "ask":ask,"predictions":predictions,"network":network,"plan":path}),
    ))
}
