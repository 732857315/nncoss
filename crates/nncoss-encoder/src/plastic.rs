//! 对话和探索策略分别持有的数值投影。权重用有界整数表示，运行时使用框架的两层 f32 网络。
//! 一次反思只接纳一个改动。检查只含特征对，不含文字或读音串。
use nncoss_nn::{
    Device,
    layers::{Activation, Linear, Mlp},
};
use serde::{Deserialize, Serialize};

const D: usize = 8;
// 资源上界来自 f32 精确整数范围，不预设目标宽度。
const MAX: usize = (1 << 24) / (16 * (D * 16 * 32 + 512));
pub(crate) type Row = [i16; D];
type Check = [Row; 2];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Cell {
    w: Row,
    b: i16,
    out: i16,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Brain {
    version: u8,
    generation: u32,
    cells: Vec<Cell>,
    checks: Vec<Check>,
    // 持久区满后，仍用本轮新出现的难例检验编辑。临时探针随请求释放。
    #[serde(skip)]
    probes: Vec<Check>,
}

impl Default for Brain {
    fn default() -> Self {
        // 单音、相邻音、字形、前文、连续音、前文距离、整句同音、整句同形。
        let cell = |w, b, out| Cell { w, b, out };
        Self {
            version: 1,
            generation: 0,
            checks: vec![],
            probes: vec![],
            cells: vec![
                cell([3, 2, 1, 0, 1, 0, 0, 0], 0, 2),
                cell([0, 1, 0, 3, 0, 1, 0, 0], -36, 2),
                cell([0, 0, 0, 0, 0, 0, 4, 2], 0, 2),
                cell([0, 1, 1, 0, 2, 0, 0, 0], -48, 1),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Edit {
    Weight(usize, usize, i16),
    Grow(usize, i16),
    Shrink(usize),
    Split(usize, usize),
    Merge(usize, usize),
}

impl Brain {
    /// 探索从单个分歧特征起步。策略不携带对话偏好或环境答案。
    pub fn explorer() -> Self {
        Self {
            cells: vec![Cell {
                w: [1, 0, 0, 0, 0, 0, 0, 0],
                b: 0,
                out: 2,
            }],
            ..Self::default()
        }
    }

    // Teacher initialization for expressive coverage, economy and connections.
    // No text, speaker, book or role is represented by a particular cell.
    pub(crate) fn storyteller() -> Self {
        let mut net = Self::explorer();
        let cell = |w, b, out| Cell { w, b, out };
        net.cells = vec![
            cell([-1, 2, 2, 0, 1, 0, 1, 0], -16, 1),
            cell([1, 0, 1, 1, 0, 1, 0, 0], -40, 1),
            cell([0, 1, 0, 0, 0, 1, 1, 0], -48, 1),
            // Source coverage and literal fidelity alone cannot activate
            // this cell. A reversible expression also needs independent uses.
            cell([0, 0, 1, 0, 0, 0, 2, 2], -96, 1),
        ];
        net
    }

    /// 生成独立副本供外部环境对比，调用者决定是否接纳。
    pub fn variants(&self) -> Result<Vec<(Edit, Self)>, String> {
        Ok(self
            .edits()?
            .into_iter()
            .filter_map(|e| self.proposed(e).map(|n| (e, n)))
            .collect())
    }

    /// 列举邻近编辑，不为每个动作复制整张网络。采样后用 edit 检验数值及偏好约束。
    pub fn edits(&self) -> Result<Vec<Edit>, String> {
        self.validate()?;
        let mut out = vec![];
        let mut offer = |e| out.push(e);
        for j in 0..D {
            offer(Edit::Grow(j, 3));
            for (i, c) in self.cells.iter().enumerate() {
                offer(Edit::Split(i, j));
                for delta in [-1, 1] {
                    offer(Edit::Weight(i, j, c.w[j] + delta));
                }
            }
        }
        for i in 0..self.width() {
            offer(Edit::Shrink(i));
            for j in 0..i {
                offer(Edit::Merge(j, i));
            }
        }
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1
            || !(1..=MAX).contains(&self.cells.len())
            || self.cells.iter().any(|c| {
                c.w.iter().any(|w| !(-16..=16).contains(w))
                    || !(-512..=512).contains(&c.b)
                    || !(1..=16).contains(&c.out)
            })
            || self.checks.len() > 64
            || self
                .checks
                .iter()
                .flatten()
                .flatten()
                .any(|x| !(0..=32).contains(x))
        {
            return Err("无效的对话投影或检查记录".into());
        }
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.cells.len()
    }

    // Session fork of an existing dialogue projection. Increase the
    // contribution of aligned history above the minimum context match.
    pub(crate) fn with_context_cell(&self) -> Self {
        let mut edited = self.clone();
        if edited.edit(Edit::Grow(3, 1)).is_ok() && self.preserves_channels(&edited) {
            edited
        } else {
            self.clone()
        }
    }

    /// 用同一个策略选择实验，分数相同时按候选的原顺序选择。
    /// 实际行动走设备网络，反事实回放可以使用数值等价的整数路径。
    pub fn choose(
        &self,
        device: Option<&Device>,
        rows: &[[i16; 8]],
    ) -> Result<Option<usize>, String> {
        self.validate()?;
        if rows.iter().flatten().any(|v| !(0..=32).contains(v)) {
            return Err("探索特征越界".into());
        }
        let scores = match device {
            Some(d) => self.run(d, rows)?,
            None => rows.iter().map(|row| self.score(row) as f32).collect(),
        };
        Ok((0..scores.len()).max_by_key(|&i| (scores[i] as i32, std::cmp::Reverse(i))))
    }

    pub(crate) fn run(&self, device: &Device, rows: &[Row]) -> Result<Vec<f32>, String> {
        self.validate()?;
        if rows.is_empty() {
            return Ok(vec![]);
        }
        let h = self.width();
        let net = Mlp::Plain {
            first: Linear::new(
                self.cells.iter().flat_map(|c| c.w.map(f32::from)).collect(),
                Some(self.cells.iter().map(|c| f32::from(c.b)).collect()),
                h,
                D,
            )?,
            second: Linear::new(
                self.cells.iter().map(|c| f32::from(c.out)).collect(),
                None,
                1,
                h,
            )?,
            activation: Activation::Relu,
        };
        net.run(&device.array(rows.iter().flatten().copied().map(f32::from).collect())?)?
            .into_vec()
    }

    // 反思在 CPU 上逐项计算同一组内积。最大绝对部分和 MAX*16*(8*16*32+512) <= 2^24。
    pub(crate) fn score(&self, row: &Row) -> i32 {
        self.cells
            .iter()
            .map(|c| {
                let z = c.w.iter().zip(row).fold(i32::from(c.b), |s, (&w, &x)| {
                    s + i32::from(w) * i32::from(x)
                });
                z.max(0) * i32::from(c.out)
            })
            .sum()
    }

    pub(crate) fn needs_replay(&self) -> bool {
        self.checks.len() < 48
    }

    pub(crate) fn clear_probes(&mut self) {
        self.probes.clear();
    }

    pub(crate) fn observe(&mut self, yes: Row, no: Row) {
        if yes == no
            || self
                .checks
                .iter()
                .chain(&self.probes)
                .any(|p| *p == [yes, no] || *p == [no, yes])
        {
            return;
        }
        if self.needs_replay() {
            self.checks.insert(0, [yes, no]);
        } else {
            self.probes.push([yes, no]);
        }
    }

    pub fn prefer(&mut self, yes: Row, no: Row) -> Result<(), String> {
        if yes == no || yes.iter().chain(&no).any(|n| !(0..=32).contains(n)) {
            return Err("两项特征相同或超出范围，无法区分".into());
        }
        self.checks.retain(|p| *p != [yes, no] && *p != [no, yes]);
        if self.checks.len() >= 64 {
            self.checks.remove(0);
        }
        self.checks.push([yes, no]);
        Ok(())
    }

    fn proposed(&self, edit: Edit) -> Option<Self> {
        let mut n = self.clone();
        let h = n.width();
        let c = &mut n.cells;
        match edit {
            Edit::Weight(i, j, w) => *c.get_mut(i)?.w.get_mut(j)? = w,
            Edit::Grow(j, w) if h < MAX => {
                let mut row = [0; D];
                *row.get_mut(j)? = w;
                c.push(Cell {
                    w: row,
                    b: -8,
                    out: 1,
                });
            }
            Edit::Shrink(i) if h > 1 && i < h => {
                c.remove(i);
            }
            Edit::Split(i, j) if h < MAX && j < D => {
                // 分别放大、减弱同一特征，在不同阈值处形成两个折点。
                let left = c.get_mut(i)?;
                let mut right = left.clone();
                left.out = (left.out + 1) / 2;
                right.out = (right.out / 2).max(1);
                left.w[j] += 2;
                left.b -= 16;
                right.w[j] -= 2;
                right.b += 16;
                c.push(right);
            }
            Edit::Merge(i, j) if i != j && i < h && j < h => {
                let (a, b) = (&c[i], &c[j]);
                let out = a.out + b.out;
                let mean = |x: i16, y: i16| (x * a.out + y * b.out) / out;
                c[i] = Cell {
                    w: std::array::from_fn(|k| mean(a.w[k], b.w[k])),
                    b: mean(a.b, b.b),
                    out,
                };
                c.remove(j);
            }
            _ => return None,
        }
        n.generation = n.generation.checked_add(1)?;
        n.validate().ok()?;
        Some(n)
    }

    fn margins(&self) -> Vec<i32> {
        self.checks
            .iter()
            .chain(&self.probes)
            .map(|[a, b]| self.score(a) - self.score(b))
            .collect()
    }

    fn retains(&self, old: &[i32]) -> bool {
        self.checks
            .iter()
            .chain(&self.probes)
            .zip(old)
            .all(|([a, b], m)| *m <= 0 || self.score(a) > self.score(b))
    }

    pub fn edit(&mut self, edit: Edit) -> Result<(), String> {
        self.validate()?;
        let new = self.proposed(edit).ok_or("编辑超出结构或数值范围")?;
        if !new.retains(&self.margins()) {
            return Err("编辑破坏了已通过的偏好检查，保留原网络".into());
        }
        *self = new;
        Ok(())
    }

    fn preserves_channels(&self, other: &Self) -> bool {
        for k in 0..D {
            for base in [0, 16, 32] {
                let mut x = [base; D];
                x[k] = 0;
                let mut y = x;
                y[k] = 32;
                let before = self.score(&y) - self.score(&x);
                let after = other.score(&y) - other.score(&x);
                if before.signum() != after.signum() || after.abs() * 4 < before.abs() * 3 {
                    return false;
                }
            }
        }
        true
    }

    pub fn reflect(&mut self) -> Result<Option<Edit>, String> {
        self.validate()?;
        let old = self.margins();
        let Some((weak, _)) = old.iter().enumerate().min_by_key(|(_, m)| **m) else {
            return Ok(None);
        };
        let &[a, b] = self
            .checks
            .iter()
            .chain(&self.probes)
            .nth(weak)
            .ok_or("检查索引无效")?;
        let mut moves = Vec::new();
        for i in 0..self.width() {
            moves.push(Edit::Shrink(i));
            for j in 0..i {
                moves.push(Edit::Merge(j, i));
            }
        }
        // 所有间隔已饱和时，增宽或同宽的候选不可能提高目标值。
        if old[weak] < 32 {
            for j in 0..D {
                let sign = (a[j] - b[j]).signum();
                if sign == 0 {
                    continue;
                }
                if sign > 0 {
                    moves.push(Edit::Grow(j, 6));
                }
                for (i, c) in self.cells.iter().enumerate() {
                    moves.push(Edit::Weight(i, j, c.w[j] + sign * 2));
                    moves.push(Edit::Split(i, j));
                }
            }
        }
        // 不追求无限放大间隔。分数相同时只接受更小的网络。
        let quality = |m: &[i32], h: usize| {
            (
                m.iter().filter(|x| **x > 0).count(),
                m.iter().map(|x| (*x).clamp(-128, 32)).sum::<i32>(),
                MAX - h,
            )
        };
        let mut best = quality(&old, self.width());
        let mut chosen = None;
        for e in moves {
            if let Some(n) = self.proposed(e) {
                let score = quality(&n.margins(), n.width());
                // 压缩还需探测每条输入通道。仅回放短句可能把前文和同音辨别一起剪掉。
                if score > best
                    && n.retains(&old)
                    && (n.width() >= self.width() || self.preserves_channels(&n))
                {
                    best = score;
                    chosen = Some(e);
                }
            }
        }
        if let Some(e) = chosen {
            self.edit(e)?;
        }
        Ok(chosen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nncoss_nn::task::Options;
    #[test]
    fn edits_are_live_and_exact() {
        let device = Device::open_with(&Options::default().device_options()).unwrap();
        let mut b = Brain::default();
        let mut rows: Vec<Row> = (0..91)
            .map(|i| std::array::from_fn(|k| ((i * 3 + i * k + k * 5) % 33) as i16))
            .collect();
        rows.push([0; D]);
        for j in 0..D {
            let mut x = [0; D];
            x[j] = 32;
            rows.push(x);
        }
        for (e, h) in [
            (Edit::Weight(0, 2, 3), 4),
            (Edit::Grow(3, 5), 5),
            (Edit::Split(0, 3), 6),
            (Edit::Merge(0, 5), 5),
            (Edit::Shrink(4), 4),
        ] {
            let old = b.run(&device, &rows).unwrap();
            b.edit(e).unwrap();
            let new = b.run(&device, &rows).unwrap();
            assert_eq!(b.width(), h);
            assert_ne!(old, new, "{e:?}");
            for (x, y) in rows.iter().zip(new) {
                assert_eq!(b.score(x) as f32, y);
            }
        }
    }
    #[test]
    fn autonomous_compaction_and_regression_veto() {
        let mut b = Brain::default();
        let mut yes = [0; D];
        yes[3] = 32;
        b.prefer(yes, [0; D]).unwrap();
        let before = b.clone();
        for e in [
            Edit::Shrink(1),
            Edit::Split(0, usize::MAX),
            Edit::Merge(0, 0),
            Edit::Weight(0, 2, i16::MAX),
        ] {
            assert!(b.edit(e).is_err());
            assert_eq!(b, before);
        }
        b.edit(Edit::Grow(0, 0)).unwrap();
        assert!(matches!(
            b.reflect().unwrap(),
            Some(Edit::Shrink(_) | Edit::Merge(_, _))
        ));
        assert_eq!(b.width(), before.width());
        assert!(b.margins()[0] > 0);
    }
}
