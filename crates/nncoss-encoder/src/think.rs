//! 在可复位的有限环境中，从状态转移归纳未知的接线与函数。
//! 不假定动作的含义。只有所有存活解释都同意的转移才进入计划。
use super::{Encoder, Graph};
use nncoss_nn::task::Output;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    think: Problem,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Problem {
    state_bits: usize,
    action_bits: usize,
    start: usize,
    goal: usize,
    #[serde(default)]
    observe: Vec<[usize; 3]>,
}

// 同一个常量或一元函数可以挂在许多对输入线上。按有效输入去重，
// 避免它因有多种写法而获得额外投票权。位序与关系投影一致。
fn canonical(x: usize, y: usize) -> u16 {
    let mut mask = 0;
    for f in 0..16 {
        let uses_x = (f & 3) != (f >> 2);
        let uses_y = ((f ^ (f >> 1)) & 5) != 0;
        let keep = match (uses_x, uses_y) {
            (_, false) => x == 0 && y == 1,
            (false, true) => x == 0,
            _ => true,
        };
        if keep {
            mask |= 1 << f;
        }
    }
    mask
}

// 一次设备投影同时读出所有完整观察 (x,y,z) 对候选函数的支持。
fn support(model: &Encoder) -> Result<[u16; 8], String> {
    if let Some(&masks) = model.full_support.get() {
        return Ok(masks);
    }
    let mut g = Graph::default();
    g.node(1);
    g.node(2);
    for t in 0..8 {
        let node = g.node(u16::MAX);
        g.edge([(t >> 1) & 1, t & 1, t >> 2, node])?;
    }
    let report = model.encode(&mut g, false)?;
    if !report.converged || report.conflict.is_some() {
        return Err("观察投影未收敛".into());
    }
    let masks = std::array::from_fn(|i| g.domains[i + 2]);
    Ok(*model.full_support.get_or_init(|| masks))
}

struct Wiring {
    x: usize,
    y: usize,
    rules: u16,
}
impl Wiring {
    fn index(&self, input: usize) -> usize {
        (((input >> self.x) & 1) << 1) | ((input >> self.y) & 1)
    }
}

pub(super) fn plan(
    next: &[Option<usize>],
    states: usize,
    actions: usize,
    start: usize,
    goal: usize,
) -> Value {
    match search(next, states, actions, start, goal) {
        Search::Path(path) => json!({"status":"proven","steps":path}),
        Search::Open(_) => json!({"status":"unknown"}),
        Search::Unreachable => json!({"status":"unreachable"}),
    }
}

pub(super) enum Search {
    Path(Vec<[usize; 3]>),
    Open(Vec<bool>),
    Unreachable,
}

pub(super) fn search(
    next: &[Option<usize>],
    states: usize,
    actions: usize,
    start: usize,
    goal: usize,
) -> Search {
    let mut pred = vec![None; states];
    let mut pending = VecDeque::from([start]);
    let mut uncertain = false;
    pred[start] = Some((start, 0));
    while let Some(s) = pending.pop_front() {
        if s == goal {
            let mut at = s;
            let mut path = vec![];
            while at != start {
                let (p, a) = pred[at].unwrap();
                path.push([p, a, at]);
                at = p;
            }
            path.reverse();
            return Search::Path(path);
        }
        for a in 0..actions {
            if let Some(t) = next[s * actions + a] {
                if pred[t].is_none() {
                    pred[t] = Some((s, a));
                    pending.push_back(t);
                }
            } else {
                uncertain = true;
            }
        }
    }
    if uncertain {
        Search::Open(pred.iter().map(Option::is_some).collect())
    } else {
        Search::Unreachable
    }
}

pub(super) fn run(model: &Encoder, request: &Value, input: &[u8]) -> Result<Output, String> {
    let req: Request = serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
    let Problem {
        state_bits: n,
        action_bits: k,
        start,
        goal,
        observe,
    } = req.think;
    if n == 0 || k == 0 || n.saturating_add(k) > 10 {
        return Err("状态位和动作位均须为正，总计最多 10 位".into());
    }
    let (states, actions) = (1usize << n, 1usize << k);
    if start >= states || goal >= states || input.len() > 1024 * 1024 {
        return Err("起点、目标或观察文件越界".into());
    }
    let mut samples: Vec<[usize; 3]> = if input.is_empty() {
        vec![]
    } else {
        serde_json::from_slice(input).map_err(|e| e.to_string())?
    };
    samples.extend(observe);
    if samples.len() > 4096
        || samples
            .iter()
            .any(|&[s, a, t]| s >= states || a >= actions || t >= states)
    {
        return Err("观察须为范围内的 [原状态,动作,新状态]，最多 4096 项".into());
    }
    let supports = support(model)?;
    let mut outputs = vec![];
    let mut counts = vec![];
    for bit in 0..n {
        let mut wires = vec![];
        for x in 0..n + k {
            for y in x + 1..n + k {
                wires.push(Wiring {
                    x,
                    y,
                    rules: canonical(x, y),
                });
            }
        }
        for (i, &[s, a, t]) in samples.iter().enumerate() {
            let z = ((t >> bit) & 1) << 2;
            wires.retain_mut(|w| {
                w.rules &= supports[z | w.index(s | (a << n))];
                w.rules != 0
            });
            if wires.is_empty() {
                return Ok(Output::json(
                    json!({"status":"conflict","bit":bit,"observation":i}),
                ));
            }
        }
        counts.push(wires.iter().map(|w| w.rules.count_ones()).sum::<u32>());
        outputs.push(wires);
    }
    let mut best = 0u64;
    let mut ask = None;
    let mut predictions = vec![];
    let mut masks = vec![];
    for s in 0..states {
        for a in 0..actions {
            let input = s | (a << n);
            let (mut value, mut unknown, mut gain) = (0usize, 0usize, 0u64);
            for (bit, wires) in outputs.iter().enumerate() {
                let ones: u32 = wires
                    .iter()
                    .map(|w| (w.rules & supports[4 | w.index(input)]).count_ones())
                    .sum();
                let total = counts[bit];
                if ones == total {
                    value |= 1 << bit;
                } else if ones != 0 {
                    unknown |= 1 << bit;
                    // 两个随机候选在这次实验上意见不同的概率，统一用整数比较。
                    let (p, m) = (u64::from(ones), u64::from(total));
                    gain += ((p * (m - p)) << 24) / (m * m);
                }
            }
            if gain > best {
                best = gain;
                ask = Some([s, a]);
            }
            predictions.push((unknown == 0).then_some(value));
            masks.push([value, unknown]);
        }
    }
    let circuit: Vec<_> = outputs
        .iter()
        .map(|wires| {
            wires
                .iter()
                .map(|w| [w.x, w.y, usize::from(w.rules)])
                .collect::<Vec<_>>()
        })
        .collect();
    let path = plan(&predictions, states, actions, start, goal);
    Ok(Output::json(
        json!({"status":if ask.is_none(){"identified"}else{"exploring"},
        "candidates":counts,"wiring":circuit,"ask":ask,"predictions":predictions,"masks":masks,"plan":path}),
    ))
}
