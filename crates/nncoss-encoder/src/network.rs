//! 每条边表示 z = f(x, y)，四个角色都可以未知。共享同一个无方向的消息函数。
//! 所有投影系数由连接关系直接给出，无需随机初始化或梯度更新。
use std::{collections::BTreeMap, sync::OnceLock};

use nncoss_nn::{
    Device,
    layers::{Activation, Linear, Mlp},
};

const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
const RULES: usize = PAIRS.len() * 4;
const WIDTH: usize = RULES + 16;
const HIDDEN: usize = 8;
pub const MAX_EDGES: usize = 4096;

pub struct Encoder {
    device: Device,
    messages: Mlp,
    // 仅依赖当前设备和固定投影的八个常量行。不缓存环境或任何用户观察。
    pub(super) full_support: OnceLock<[u16; 8]>,
    limit: usize,
}

pub type Edge = [usize; 4]; // x, y, z, f 的节点号

#[derive(Clone, Default)]
pub struct Graph {
    pub domains: Vec<u16>,
    pub edges: Vec<Edge>,
}

impl Graph {
    pub fn node(&mut self, domain: u16) -> usize {
        self.domains.push(domain);
        self.domains.len() - 1
    }

    pub fn edge(&mut self, edge: Edge) -> Result<(), String> {
        if self.edges.len() == MAX_EDGES {
            return Err(format!("每次最多编码 {MAX_EDGES} 条关系"));
        }
        self.edges.push(edge);
        Ok(())
    }
}

pub struct Report {
    pub removed: Vec<u32>,
    pub conflict: Option<usize>,
    pub converged: bool,
    pub pairs: Vec<(usize, usize, u8)>,
}

// 仅在两条边共享一对未定变量时保留联合状态。槽 0 表示不共享。
// 同一对可以在不同的边上出现在 XY、XZ 或 YZ，存储方向统一按节点号排列。
struct Joint {
    slots: Vec<[usize; 3]>,
    masks: Vec<u16>,
}

impl Joint {
    fn new(g: &Graph) -> Self {
        let mut slots = vec![[0; 3]; g.edges.len()];
        let mut masks = vec![0b1111];
        let mut seen = BTreeMap::new();
        for (i, edge) in g.edges.iter().enumerate() {
            for (j, (l, r)) in PAIRS.into_iter().enumerate() {
                let (a, b) = (edge[l], edge[r]);
                if a == b || g.domains[a] != 3 || g.domains[b] != 3 {
                    continue;
                }
                let (prev, role) = *seen.entry((a.min(b), a.max(b))).or_insert((i, j));
                if prev == i {
                    continue;
                }
                if slots[prev][role] == 0 {
                    slots[prev][role] = masks.len();
                    masks.push(0b1111);
                }
                slots[i][j] = slots[prev][role];
            }
        }
        Self { slots, masks }
    }
}

// 两位值对按 00、01、10、11 排列。交换角色时仅需对调中间两位。
fn orient(mask: u16, a: usize, b: usize) -> u16 {
    if a <= b {
        mask
    } else {
        (mask & 9) | ((mask & 2) << 1) | ((mask & 4) >> 1)
    }
}

fn candidates(g: &Graph, a: usize, b: usize) -> u16 {
    // 将左、右各自的可行取值展开为 2×2 笛卡尔积。同一变量只能位于对角线。
    let left = [0, 3, 12, 15][g.domains[a] as usize];
    let right = [0, 5, 10, 15][g.domains[b] as usize];
    left & right & if a == b { 9 } else { 15 }
}

fn restrict(domain: &mut u16, mask: u16, removed: &mut u32) -> bool {
    *removed += (*domain & !mask).count_ones();
    *domain &= mask;
    *domain != 0
}

// 固定权重使投影只依赖 28 个输入位。保留本次编码已算过的行，
// 仍按原边顺序取交集。缓存不跨请求或假设分支。
#[derive(Default)]
struct Projections {
    index: BTreeMap<u32, usize>,
    support: Vec<u32>,
    rows: Vec<usize>,
}

impl Encoder {
    pub fn new(device: Device, limit: usize) -> Result<Self, String> {
        // 每个隐元表示一个 (x,y,z)。恰好 8 个二元函数能让该三元组成立。
        // 三对取值都可行时 ReLU 输出匹配的函数数目。缺少任意一对就扣 8，
        // 即使所有匹配的函数都还在候选集中，该隐元也必为零。
        const GAIN: f32 = 8.;
        let mut detect = vec![0.; HIDDEN * WIDTH];
        let mut send = vec![0.; WIDTH * HIDDEN];
        for h in 0..HIDDEN {
            let values = [h >> 2, (h >> 1) & 1, h & 1];
            for (i, (l, r)) in PAIRS.into_iter().enumerate() {
                let col = i * 4 + 2 * values[l] + values[r];
                detect[h * WIDTH + col] = GAIN;
                send[col * HIDDEN + h] = 1.;
            }
            for f in 0..16 {
                if (f >> (h >> 1)) & 1 == values[2] {
                    detect[h * WIDTH + RULES + f] = 1.;
                    send[(RULES + f) * HIDDEN + h] = 1.;
                }
            }
        }
        let messages = Mlp::Plain {
            first: Linear::new(detect, Some(vec![-3. * GAIN; HIDDEN]), HIDDEN, WIDTH)?,
            second: Linear::new(send, None, WIDTH, HIDDEN)?,
            activation: Activation::Relu,
        };
        Ok(Self {
            device,
            messages,
            full_support: OnceLock::new(),
            limit,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn project(&self, g: &Graph, joint: &Joint, cache: &mut Projections) -> Result<(), String> {
        // 每轮最多新增 MAX_EDGES 项，在轮间清理，峰值至多两倍。
        if cache.support.len() > MAX_EDGES {
            cache.index.clear();
            cache.support.clear();
        }
        cache.rows.clear();
        let mut input = if cache.index.is_empty() {
            Vec::with_capacity(WIDTH * g.edges.len().min(16))
        } else {
            Vec::new()
        };
        for (edge, slots) in g.edges.iter().zip(&joint.slots) {
            let mut bits = u32::from(g.domains[edge[3]]) << RULES;
            for (i, (l, r)) in PAIRS.into_iter().enumerate() {
                let (a, b) = (edge[l], edge[r]);
                let mask = candidates(g, a, b) & orient(joint.masks[slots[i]], a, b);
                bits |= u32::from(mask) << (4 * i);
            }
            let row = cache.index.entry(bits).or_insert_with(|| {
                let index = cache.support.len() + input.len() / WIDTH;
                input.extend((0..WIDTH).map(|i| ((bits >> i) & 1) as f32));
                index
            });
            cache.rows.push(*row);
        }
        if input.is_empty() {
            return Ok(());
        }
        let output = self.messages.run(&self.device.array(input)?)?.into_vec()?;
        cache.support.extend(output.chunks_exact(WIDTH).map(|row| {
            row.iter()
                .enumerate()
                .fold(0, |mask, (i, &v)| mask | (u32::from(v > 0.) << i))
        }));
        Ok(())
    }

    // 轮内所有边并行读取旧状态。只使用支持是否为正，再和旧候选取交集，
    // 因此共享隐元不会让已经被淘汰的函数重新进入候选集。
    pub fn encode(&self, g: &mut Graph, keep_pairs: bool) -> Result<Report, String> {
        let mut report = Report {
            removed: Vec::new(),
            conflict: None,
            converged: g.edges.is_empty(),
            pairs: Vec::new(),
        };
        if report.converged {
            return Ok(report);
        }
        let observed = g
            .edges
            .iter()
            .all(|e| e[..3].iter().all(|&id| g.domains[id] != 3));
        let mut joint = Joint::new(g);
        let mut cache = Projections {
            rows: Vec::with_capacity(g.edges.len()),
            ..Default::default()
        };
        for _ in 0..self.limit {
            self.project(g, &joint, &mut cache)?;
            let mut removed = 0;
            for (index, edge) in g.edges.iter().enumerate() {
                let row = cache.support[cache.rows[index]];
                let pairs = [0, 4, 8].map(|shift| ((row >> shift) & 15) as u16);
                // 三个值对来自相同的隐元，XY 的行列和 XZ 的列就覆盖了三个变量。
                let left = |m: u16| u16::from(m & 3 != 0) | (u16::from(m & 12 != 0) << 1);
                let right = |m: u16| u16::from(m & 5 != 0) | (u16::from(m & 10 != 0) << 1);
                let masks = [
                    left(pairs[0]),
                    right(pairs[0]),
                    right(pairs[1]),
                    (row >> RULES) as u16,
                ];
                let nodes_ok = edge
                    .iter()
                    .zip(masks)
                    .all(|(&node, m)| restrict(&mut g.domains[node], m, &mut removed));
                let pairs_ok = PAIRS.into_iter().enumerate().all(|(j, (l, r))| {
                    let slot = joint.slots[index][j];
                    slot == 0
                        || restrict(
                            &mut joint.masks[slot],
                            orient(pairs[j], edge[l], edge[r]),
                            &mut removed,
                        )
                });
                if !nodes_ok || !pairs_ok {
                    report.conflict = Some(index);
                    report.removed.push(removed);
                    return Ok(report);
                }
            }
            report.removed.push(removed);
            // 完整观察只收紧函数候选。各边施加固定集合的交集，再取一次必然不变。
            // 保留原来的收敛轮计数和轮数上限，省去第二轮设备调用。
            if observed && removed != 0 && self.limit > 1 {
                report.removed.push(0);
                report.converged = true;
                break;
            }
            if removed == 0 {
                report.converged = true;
                if keep_pairs {
                    // 仅在收敛之后读出实际投影，三种角色组合都可供结构扩展。
                    for (edge, &index) in g.edges.iter().zip(&cache.rows) {
                        let row = cache.support[index];
                        for (j, (l, r)) in PAIRS.into_iter().enumerate() {
                            let (a, b) = (edge[l], edge[r]);
                            let mask = ((row >> (4 * j)) & 15) as u8;
                            if a != b && mask != 15 && g.domains[a] == 3 && g.domains[b] == 3 {
                                report.pairs.push((a, b, mask));
                            }
                        }
                    }
                }
                break;
            }
        }
        Ok(report)
    }
}
