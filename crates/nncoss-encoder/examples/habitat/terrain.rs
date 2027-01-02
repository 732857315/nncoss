//! 连续探索的地点、开关与条件通道。学习者只能看到动作造成的下一状态。

const MAX_STATES: usize = 2048;
const LOCAL_BITS: usize = 3;
pub const MAX_RANK: usize = 54;

/// 最多 2048 个状态、7 个动作、5 位信号。先扩张到 256 个地点和 8 种灯态。
/// 满额后将环拆成 2 × 128、4 × 64 个地点，新增信号位表示区号。
/// 每个区仍有 8 种灯态，总状态数保持不变。先限制增长量以免极大 rank 溢出。
pub fn shape(rank: usize) -> (usize, usize, usize) {
    let growth = rank.saturating_sub(1).min(MAX_RANK);
    let bits = 1 + [2, 5, 42, 54].partition_point(|&r| r <= rank);
    let actions = 4 + [3, 9, 19].partition_point(|&r| r <= rank);
    let nodes = (5 + 2 * growth + growth * growth / 8).min(MAX_STATES >> bits);
    (nodes, actions, bits)
}

#[derive(Clone)]
struct Passage {
    mask: usize,
    required: usize,
    // 高位是目的地点，低位是信号的异或增量。
    open: usize,
    closed: usize,
}

pub struct Terrain {
    bits: usize,
    exits: Vec<Vec<Passage>>,
}

impl Terrain {
    pub fn step(&self, state: usize, action: usize) -> usize {
        let signal = state & ((1 << self.bits) - 1);
        let exit = &self.exits[state >> self.bits][action];
        let effect = if signal & exit.mask == exit.required {
            exit.open
        } else {
            exit.closed
        };
        effect ^ signal
    }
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

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.draw(i + 1));
        }
    }
}

pub fn new(rank: usize, seed: u64) -> Terrain {
    let (nodes, actions, bits) = shape(rank);
    let mut rng = Dice(seed ^ (rank as u64).wrapping_mul(0x9e3779b97f4a7c15));
    let mut ring: Vec<_> = (0..nodes).collect();
    rng.shuffle(&mut ring);
    let mut exits = vec![Vec::new(); nodes];
    for (i, &node) in ring.iter().enumerate() {
        let row = &mut exits[node];
        let prev = ring[(i + nodes - 1) % nodes];
        let next = ring[(i + 1) % nodes];
        // 双向环不改变本地灯态。跨区时区号循环加一或减一。
        // 四区时进位/借位只看区号最低位，异或增量为 01 或 11。
        for (to, boundary, backward) in [(prev, i == 0, true), (next, i + 1 == nodes, false)] {
            let crossing = boundary && bits > LOCAL_BITS;
            let delta = usize::from(crossing) << LOCAL_BITS;
            let mask = if bits == LOCAL_BITS + 2 { delta } else { 0 };
            let open = (to << bits) | delta;
            row.push(Passage {
                mask,
                required: if backward { mask } else { 0 },
                open,
                closed: open | (mask << 1),
            });
        }
        // 各位有独立的原地开关。沿环即可依次设置本地灯，再走到任意区和地点。
        if i < bits {
            let toggle = (node << bits) | (1 << i);
            row.push(Passage {
                mask: 0,
                required: 0,
                open: toggle,
                closed: toggle,
            });
        }
        // 每个地点至少有一条条件捷径，关闭时阻塞或改道，开启时可联动多位。
        let mut taps: Vec<_> = (0..bits).collect();
        while row.len() < actions {
            rng.shuffle(&mut taps);
            let depth = if row.len() + 1 == actions {
                bits.min(3)
            } else {
                1 + rng.draw(bits.min(3))
            };
            let mask = taps[..depth].iter().fold(0, |v, &b| v | (1 << b));
            let to = ring[(i + 2 + rng.draw(nodes - 3)) % nodes];
            let delta = if rng.draw(3) == 0 {
                1 + rng.draw((1 << bits) - 1)
            } else {
                0
            };
            row.push(Passage {
                mask,
                required: rng.draw(1 << bits) & mask,
                open: (to << bits) | delta,
                closed: (if rng.draw(3) == 0 { prev } else { node }) << bits,
            });
        }
        rng.shuffle(row);
    }
    Terrain { bits, exits }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RANKS: [usize; 10] = [1, 2, 4, 5, 9, 19, 40, 42, 54, usize::MAX];

    #[test]
    fn growth_respects_budget_and_seeds_change_layout() {
        let mut previous = 0;
        for rank in 1..=100 {
            let (n, a, b) = shape(rank);
            assert!((previous..=MAX_STATES).contains(&(n << b)));
            assert!((4..=7).contains(&a) && (1..=5).contains(&b));
            previous = n << b;
        }
        assert_eq!(shape(1), (5, 4, 1));
        assert_eq!(shape(40), (256, 7, 3));
        assert_eq!(shape(42), (128, 7, 4));
        assert_eq!(shape(usize::MAX), (64, 7, 5));
        for rank in RANKS {
            let (n, a, b) = shape(rank);
            let sample = |seed| {
                let world = new(rank, seed);
                (0..(n << b) * a)
                    .map(|i| world.step(i / a, i % a))
                    .collect::<Vec<_>>()
            };
            assert_eq!(sample(0), sample(0));
            assert_ne!(sample(0), sample(1));
        }
    }

    #[test]
    fn all_combinations_are_strongly_connected() {
        for rank in RANKS {
            let (nodes, actions, bits) = shape(rank);
            let states = nodes << bits;
            for seed in [0, 1, 99, u64::MAX] {
                let world = new(rank, seed);
                let mut forward = vec![vec![]; states];
                let mut reverse = vec![vec![]; states];
                for (s, exits) in forward.iter_mut().enumerate() {
                    for a in 0..actions {
                        let t = world.step(s, a);
                        exits.push(t);
                        reverse[t].push(s);
                    }
                }
                for edges in [forward, reverse] {
                    let mut stack = vec![0];
                    let mut visited = vec![false; states];
                    while let Some(s) = stack.pop() {
                        if !visited[s] {
                            visited[s] = true;
                            stack.extend_from_slice(&edges[s]);
                        }
                    }
                    assert!(visited.into_iter().all(|v| v));
                }
            }
        }
    }

    #[test]
    fn every_node_has_signal_dependent_exits_with_bounded_fan_in() {
        for rank in RANKS {
            let (nodes, actions, bits) = shape(rank);
            let world = new(rank, 17);
            for node in 0..nodes {
                let degree = (0..actions).map(|a| {
                    let effect = |s| world.step((node << bits) | s, a) ^ s;
                    (0..bits)
                        .filter(|&j| (0..1 << bits).any(|s| effect(s) != effect(s ^ (1 << j))))
                        .count()
                });
                assert_eq!(degree.max(), Some(bits.min(3)));
            }
        }
    }
}
