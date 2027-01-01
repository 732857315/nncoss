//! 可连续行走的确定性环境。隐藏转移表只通过单步动作产生观察。
use nncoss_encoder::discovery::Shape;

pub const LEVELS: [Shape; 5] = [
    shape(3, 1, 2),
    shape(4, 1, 2),
    shape(5, 1, 3),
    shape(5, 2, 3),
    shape(6, 2, 4),
];

const fn shape(state_bits: usize, action_bits: usize, max_inputs: usize) -> Shape {
    Shape {
        state_bits,
        action_bits,
        max_inputs,
    }
}

pub struct World {
    actions: usize,
    rules: Vec<usize>,
}

impl World {
    pub fn step(&self, state: usize, action: usize) -> usize {
        assert!(action < self.actions);
        self.rules[state * self.actions + action]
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

    fn shuffle(&mut self, bits: &mut [usize]) {
        for i in (1..bits.len()).rev() {
            bits.swap(i, self.draw(i + 1));
        }
    }
}

pub fn new(level: usize, seed: u64) -> World {
    let Shape {
        state_bits: n,
        action_bits: k,
        max_inputs: r,
    } = LEVELS[level];
    let mut rng = Dice(seed);
    let mut wires: Vec<_> = (0..n).collect();
    rng.shuffle(&mut wires);
    let mut rules = vec![0; 1 << (n + k)];

    // 按打乱后的线序，前 k 位由动作独立控制。其后每位是旧位与更低位函数的异或，
    // 可从低到高逐位反解。故每步可任意指定的前缀增加 k 位，至多 ceil(n/k) 步覆盖全图。
    for (i, &out) in wires.iter().enumerate() {
        let (source, mut taps) = if i < k {
            (i, wires.clone())
        } else {
            (k + wires[i - k], wires[..i - k].to_vec())
        };
        rng.shuffle(&mut taps);
        taps.truncate(r - 1);
        let rows = 1 << taps.len();
        let mut feedback = rng.draw(1 << rows);
        // 用一个局部赋值及其单比特邻居保证每根反馈线都实际影响输出。
        let pivot = rng.draw(rows);
        for j in 0..taps.len() {
            let neighbor = pivot ^ (1 << j);
            if (feedback >> pivot) & 1 == (feedback >> neighbor) & 1 {
                feedback ^= 1 << neighbor;
            }
        }
        for (x, next) in rules.iter_mut().enumerate() {
            let row = taps
                .iter()
                .fold(0, |v, &bit| 2 * v + ((x >> (k + bit)) & 1));
            let value = ((x >> source) ^ (feedback >> row)) & 1;
            *next |= value << out;
        }
    }
    World {
        actions: 1 << k,
        rules,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_start_reaches_every_state_and_actions_are_distinct() {
        for (level, shape) in LEVELS.iter().enumerate() {
            let states = 1 << shape.state_bits;
            let actions = 1 << shape.action_bits;
            for seed in [0, 1, 17, 42, u64::MAX] {
                let world = new(level, seed);
                for start in 0..states {
                    let mut seen = vec![false; states];
                    seen[start] = true;
                    for t in 0..shape.state_bits.div_ceil(shape.action_bits) {
                        let mut next = vec![false; states];
                        for (s, reachable) in seen.into_iter().enumerate() {
                            if reachable {
                                for a in 0..actions {
                                    next[world.step(s, a)] = true;
                                }
                            }
                        }
                        if t == 0 {
                            assert_eq!(next.iter().filter(|&&v| v).count(), actions);
                        }
                        seen = next;
                    }
                    assert!(seen.into_iter().all(|v| v));
                }
            }
        }
    }

    #[test]
    fn wiring_is_seeded_and_respects_the_input_budget() {
        for (level, shape) in LEVELS.iter().enumerate() {
            let rules = new(level, 0).rules;
            assert_eq!(rules, new(level, 0).rules);
            assert_ne!(rules, new(level, 1).rules);
            for seed in [0, 1, 17, 42, u64::MAX] {
                let table = new(level, seed).rules;
                let degrees = (0..shape.state_bits).map(|bit| {
                    (0..shape.state_bits + shape.action_bits)
                        .filter(|&j| {
                            (0..table.len())
                                .any(|x| (table[x] ^ table[x ^ (1 << j)]) & (1 << bit) != 0)
                        })
                        .count()
                });
                assert_eq!(degrees.max(), Some(shape.max_inputs));
            }
        }
    }
}
