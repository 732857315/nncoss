//! 从两段约束推导可复用的连接。结构只含真值表的合成规律，不含变量名、题目或答案。
use super::{Encoder, MAX_EDGES, Session};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_VARS: usize = 48;
const ANY: u8 = 15;

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub version: u8,
    pub links: Vec<[u8; 3]>,
}

impl Default for Structure {
    fn default() -> Self {
        Self {
            version: 1,
            links: Vec::new(),
        }
    }
}

// 左表的每一行选择右表的若干行，按位或就是可达的终点。
fn compose(a: u8, b: u8) -> u8 {
    let rows = [0, b & 3, b >> 2, (b & 3) | (b >> 2)];
    rows[(a & 3) as usize] | (rows[(a >> 2) as usize] << 2)
}

fn transpose(m: u8) -> u8 {
    (m & 9) | ((m & 2) << 1) | ((m & 4) >> 1)
}

impl Structure {
    /// 空闲时只组合已出现的关系，逐项核验，一次至多扩展一种。
    /// 达到闭包时返回 false，宿主便可停止唤醒。
    pub fn reflect(&mut self) -> Result<bool, String> {
        self.validate()?;
        let mut relations = [false; 16];
        let mut known = [false; 256];
        for &[a, b, m] in &self.links {
            for mask in [a, b, m] {
                relations[mask as usize] = true;
            }
            known[(16 * a + b) as usize] = true;
        }
        for a in 1..ANY {
            for b in 1..ANY {
                if !relations[a as usize] || !relations[b as usize] || known[(16 * a + b) as usize]
                {
                    continue;
                }
                let m = compose(a, b);
                if m != ANY {
                    let mut candidate = self.clone();
                    candidate.links.push([a, b, m]);
                    candidate.validate()?;
                    *self = candidate;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    // 通过独立的逐值枚举核验新连接和外部载入的连接。
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 || self.links.len() > 256 {
            return Err("结构版本须为 1，合成连接最多 256 项".into());
        }
        let mut seen = [false; 256];
        for &[a, b, m] in &self.links {
            if a > ANY || b > ANY || m > ANY {
                return Err("连接必须是四位真值表".into());
            }
            let key = (16 * a + b) as usize;
            if seen[key] {
                return Err("重复的结构连接".into());
            }
            seen[key] = true;
            for x in 0..2 {
                for z in 0..2 {
                    let exists =
                        (0..2).any(|y| a & (1 << (2 * x + y)) != 0 && b & (1 << (2 * y + z)) != 0);
                    if (m & (1 << (2 * x + z)) != 0) != exists {
                        return Err("结构连接无法通过逐值核验".into());
                    }
                }
            }
        }
        Ok(())
    }
}

impl Session {
    pub(super) fn grow(
        &mut self,
        model: &Encoder,
        mut state: Structure,
        pairs: &[(usize, usize, u8)],
    ) -> Result<(Value, bool), String> {
        // 以首次出现顺序排列节点，变量改名不影响选择。只考虑有约束的节点。
        let mut vars: Vec<_> = pairs.iter().flat_map(|&(x, y, _)| [x, y]).collect();
        vars.sort_unstable();
        vars.dedup();
        let n = vars.len();
        if !(3..=MAX_VARS).contains(&n) || self.graph.edges.len() == MAX_EDGES {
            return Ok((json!({"state":state,"edges":0,"skipped":true}), false));
        }
        let mut idx = vec![0; self.graph.domains.len()];
        for (i, &id) in vars.iter().enumerate() {
            idx[id] = i;
        }
        let mut masks = vec![ANY; n * n];
        for &(x, y, m) in pairs {
            let (i, j) = (idx[x], idx[y]);
            masks[i * n + j] &= m;
            masks[j * n + i] &= transpose(m);
        }
        let mut table = [None; 256];
        for &[a, b, m] in &state.links {
            table[(16 * a + b) as usize] = Some(m);
        }
        // 每次最多引入一种新结构。先前验证的结构不占此预算。
        let mut new = None;
        let mut reused = 0;
        let mut graph = self.graph.clone();
        let mut added = 0;
        'paths: for k in 0..n {
            for i in 0..n {
                if i == k || masks[i * n + k] == ANY {
                    continue;
                }
                for j in i + 1..n {
                    let (a, b) = (masks[i * n + k], masks[k * n + j]);
                    if j == k || b == ANY {
                        continue;
                    }
                    let key = (16 * a + b) as usize;
                    let m = match table[key] {
                        Some(m) => m,
                        None if new.is_none() => compose(a, b),
                        None => continue,
                    };
                    let old = masks[i * n + j];
                    let next = old & m;
                    if next == old {
                        continue;
                    }
                    if table[key].is_none() {
                        state.links.push([a, b, m]);
                        state.validate()?;
                        table[key] = Some(m);
                        new = Some(key);
                    } else if Some(key) != new {
                        reused += 1;
                    }
                    masks[i * n + j] = next;
                    masks[j * n + i] = transpose(next);
                    // 生成内部虚拟门 m(x,z)=true，沿用固定权重编码器检验整张图。
                    let rule = graph.node(1u16 << m);
                    graph.edge([vars[i], vars[j], 1, rule])?;
                    added += 1;
                    if next == 0 || graph.edges.len() == MAX_EDGES {
                        break 'paths;
                    }
                }
            }
        }
        let mut conflict = false;
        let mut rollback = false;
        if added > 0 {
            let report = model.encode(&mut graph, false)?;
            conflict = report.conflict.is_some();
            if report.converged {
                let count = self.graph.domains.len();
                self.graph.domains.copy_from_slice(&graph.domains[..count]);
            } else if !conflict {
                rollback = true;
                if new.is_some() {
                    state.links.pop();
                }
            }
        }
        Ok((
            json!({"state":state,"edges":added,"reused":reused,"rollback":rollback}),
            conflict,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_composition_matches_independent_enumeration() {
        let mut state = Structure::default();
        for a in 0..=ANY {
            for b in 0..=ANY {
                state.links.push([a, b, compose(a, b)]);
            }
        }
        state.validate().unwrap();
        assert!(!state.reflect().unwrap());
        for i in 0..state.links.len() {
            state.links[i][2] ^= 1;
            assert!(state.validate().is_err());
            state.links[i][2] ^= 1;
        }
    }
}
