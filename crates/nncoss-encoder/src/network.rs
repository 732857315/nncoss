//! 每条边表示 z = f(x, y)，四个角色都可以未知。共享同一个无方向的消息函数。
//! 所有投影系数由连接关系直接给出，无需随机初始化或梯度更新。
use nncoss_nn::{
    Device,
    layers::{Activation, Linear, Mlp},
};

const ROLES: usize = 2 * 3 + 16;
const INPUT: usize = ROLES + 3;
const HIDDEN: usize = 16 * 4;
pub const MAX_EDGES: usize = 4096;

pub struct Encoder {
    device: Device,
    messages: Mlp,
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
}

impl Encoder {
    pub fn new(device: Device, limit: usize) -> Result<Self, String> {
        let mut detect = vec![0.; HIDDEN * INPUT];
        let mut send = vec![0.; ROLES * HIDDEN];
        // 第 f 个假设的第 2x+y 位就是它在 (x,y) 上的输出。
        // 每个隐元只在四个候选都可行时亮起，转置连接把支持送回全部角色。
        for h in 0..HIDDEN {
            let (f, pair) = (h / 4, h % 4);
            let (x, y, z) = (pair / 2, pair % 2, (f >> pair) & 1);
            for col in [x, 2 + y, 4 + z, 6 + f] {
                detect[h * INPUT + col] = 1.;
                send[col * HIDDEN + h] = 1.;
            }
            // 同一条边重复引用同一变量时，两个角色必须采用同一取值。
            for (i, differs) in [x != y, x != z, y != z].into_iter().enumerate() {
                if differs {
                    detect[h * INPUT + ROLES + i] = -1.;
                }
            }
        }
        let messages = Mlp::Plain {
            first: Linear::new(detect, Some(vec![-3.; HIDDEN]), HIDDEN, INPUT)?,
            second: Linear::new(send, None, ROLES, HIDDEN)?,
            activation: Activation::Relu,
        };
        Ok(Self {
            device,
            messages,
            limit,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    // 轮内并行，轮间同步收紧候选。每个正整数支持数由 0/1 相加得到，f32 可精确表示。
    pub fn encode(&self, g: &mut Graph) -> Result<Report, String> {
        let mut report = Report {
            removed: Vec::new(),
            conflict: None,
            converged: g.edges.is_empty(),
        };
        if report.converged {
            return Ok(report);
        }
        for _ in 0..self.limit {
            let mut input = Vec::with_capacity(g.edges.len() * INPUT);
            for &[x, y, z, f] in &g.edges {
                for (node, n) in [(x, 2), (y, 2), (z, 2), (f, 16)] {
                    let domain = g.domains[node];
                    input.extend((0..n).map(|i| ((domain >> i) & 1) as f32));
                }
                input.extend([x == y, x == z, y == z].map(|v| u8::from(v) as f32));
            }
            let support = self.messages.run(&self.device.array(input)?)?.into_vec()?;
            let mut removed = 0;
            for (index, (edge, row)) in g.edges.iter().zip(support.chunks_exact(ROLES)).enumerate()
            {
                for (&node, range) in edge.iter().zip([0..2, 2..4, 4..6, 6..ROLES]) {
                    let mut mask = 0;
                    for (i, &v) in row[range].iter().enumerate() {
                        if v > 0. {
                            mask |= 1 << i;
                        }
                    }
                    let domain = &mut g.domains[node];
                    removed += (*domain & !mask).count_ones();
                    *domain &= mask;
                    if *domain == 0 {
                        report.conflict = Some(index);
                        report.removed.push(removed);
                        return Ok(report);
                    }
                }
            }
            report.removed.push(removed);
            if removed == 0 {
                report.converged = true;
                break;
            }
        }
        Ok(report)
    }
}
