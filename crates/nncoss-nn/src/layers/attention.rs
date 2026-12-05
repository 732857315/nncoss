//! 整段序列的多头注意力（编码器、声码器等不需要 KV 缓存的地方；逐 token 生成用 nncoss-llm）：
//! Q/K/V/O 投影（偏置可选）、分组查询（K/V 头数可以少于 Q）、可选的 QK-norm 与 RoPE，以及
//! 全量、因果、滑动窗口与分块对角四种掩码。

use rayon::prelude::*;

use super::linear::Linear;
use super::norm::RmsNorm;
use crate::weights::Scope;

/// 每个位置能看到的范围。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mask {
    /// 看到整段序列。
    Full,
    /// 看到自己与之前的位置。
    Causal,
    /// 因果的滑动窗口：看到自己与之前的 window − 1 个位置（HF 的 `kv > q − window`）。
    SlidingWindow(usize),
    /// 分块对角：序列依次切成这些长度的块，块内互相可见，块间不可见（多出的位置归最后一块）。
    Blocks(Vec<usize>),
}

impl Mask {
    /// 长度为 `length` 的序列中每个位置可见的 [first, end)。
    fn ranges(&self, length: usize) -> Vec<(usize, usize)> {
        match self {
            Self::Full => vec![(0, length); length],
            Self::Causal => (0..length).map(|position| (0, position + 1)).collect(),
            Self::SlidingWindow(window) => (0..length)
                .map(|position| ((position + 1).saturating_sub(*window), position + 1))
                .collect(),
            Self::Blocks(sizes) => {
                let mut ranges = Vec::with_capacity(length);
                let mut start = 0;
                for size in sizes {
                    let end = (start + size).min(length);
                    ranges.extend((start..end).map(|_| (start, end)));
                    start = end;
                }
                ranges.extend((start..length).map(|_| (start, length)));
                ranges
            }
        }
    }
}

/// RoPE 的配对方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rope {
    /// 前一半与后一半配对（HF 的 rotate_half）。
    HalfSplit,
    /// 相邻的两个配对（GPT-J、Meta 原版 Llama）。
    Interleaved,
}

/// 位置 0..positions 的 RoPE 表：每个位置每个频率一对 (cos, sin)，与 HF 的默认 RoPE 相同
/// （f32 计算）。
#[derive(Debug, Clone)]
pub struct RopeTable {
    table: Vec<(f32, f32)>,
    head_dim: usize,
    mode: Rope,
}

impl RopeTable {
    pub fn new(positions: usize, head_dim: usize, theta: f32, mode: Rope) -> Self {
        let half = head_dim / 2;
        let frequencies: Vec<f32> = (0..half)
            .map(|index| 1.0 / theta.powf((2 * index) as f32 / head_dim as f32))
            .collect();
        let mut table = Vec::with_capacity(positions * half);
        for position in 0..positions {
            for frequency in &frequencies {
                let angle = position as f32 * frequency;
                table.push((angle.cos(), angle.sin()));
            }
        }
        Self {
            table,
            head_dim,
            mode,
        }
    }

    pub fn positions(&self) -> usize {
        self.table.len() / (self.head_dim / 2).max(1)
    }

    /// 旋转一行中的每个头（行长为 head_dim 的整数倍）。
    pub fn apply(&self, row: &mut [f32], position: usize) {
        let half = self.head_dim / 2;
        let table = &self.table[position * half..(position + 1) * half];
        for head in row.chunks_exact_mut(self.head_dim) {
            match self.mode {
                Rope::HalfSplit => {
                    let (first, second) = head.split_at_mut(half);
                    for ((a, b), (cos, sin)) in first.iter_mut().zip(second.iter_mut()).zip(table) {
                        let (x, y) = (*a, *b);
                        *a = x * cos - y * sin;
                        *b = y * cos + x * sin;
                    }
                }
                Rope::Interleaved => {
                    for (pair, (cos, sin)) in head.chunks_exact_mut(2).zip(table) {
                        let (x, y) = (pair[0], pair[1]);
                        pair[0] = x * cos - y * sin;
                        pair[1] = y * cos + x * sin;
                    }
                }
            }
        }
    }
}

/// 注意力各投影的张量名（相对注意力的前缀）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionNames {
    pub query: String,
    pub key: String,
    pub value: String,
    pub output: String,
    /// 有这些张量时启用 QK-norm（每个头单独做 RMSNorm）。
    pub query_norm: String,
    pub key_norm: String,
}

impl AttentionNames {
    /// Llama／Qwen：q_proj、k_proj、v_proj、o_proj、q_norm、k_norm。
    pub fn llama() -> Self {
        Self {
            query: "q_proj".into(),
            key: "k_proj".into(),
            value: "v_proj".into(),
            output: "o_proj".into(),
            query_norm: "q_norm".into(),
            key_norm: "k_norm".into(),
        }
    }

    /// Whisper 等：输出投影叫 out_proj。
    pub fn whisper() -> Self {
        Self {
            output: "out_proj".into(),
            ..Self::llama()
        }
    }
}

#[derive(Debug, Clone)]
pub struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: Option<RmsNorm>,
    key_norm: Option<RmsNorm>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    /// `heads` 为 Q 的头数，`kv_heads` 为 K/V 的头数；头的维数由 Q 投影的输出个数算出。
    /// `norm_eps` 用于 QK-norm（有 q_norm、k_norm 张量时）。
    pub fn load(
        scope: &Scope,
        names: &AttentionNames,
        heads: usize,
        kv_heads: usize,
        norm_eps: f32,
    ) -> Result<Self, String> {
        let query = Linear::load(scope, &names.query)?;
        let key = Linear::load(scope, &names.key)?;
        let value = Linear::load(scope, &names.value)?;
        let output = Linear::load(scope, &names.output)?;
        if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || query.outputs() % heads != 0 {
            return Err(format!("{}：注意力的头数无效", scope.prefix()));
        }
        let head_dim = query.outputs() / heads;
        if key.outputs() != kv_heads * head_dim
            || value.outputs() != kv_heads * head_dim
            || output.inputs() != heads * head_dim
            || key.inputs() != query.inputs()
            || value.inputs() != query.inputs()
        {
            return Err(format!("{}：注意力投影的形状不一致", scope.prefix()));
        }
        let norm = |name: &str| -> Result<Option<RmsNorm>, String> {
            scope
                .optional(&format!("{name}.weight"), &[head_dim])?
                .map(|weight| RmsNorm::new(weight, norm_eps))
                .transpose()
        };
        Ok(Self {
            query_norm: norm(&names.query_norm)?,
            key_norm: norm(&names.key_norm)?,
            query,
            key,
            value,
            output,
            heads,
            kv_heads,
            head_dim,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    /// 输入 T×hidden，返回 T×hidden（输出投影之后）。`rope` 为位置 0..T 的旋转表（不用 RoPE
    /// 时为 None）。
    pub fn forward(&self, x: &[f32], mask: &Mask, rope: Option<&RopeTable>) -> Vec<f32> {
        let (heads, head_dim) = (self.heads, self.head_dim);
        let width = heads * head_dim;
        let kv_width = self.kv_heads * head_dim;
        let group = heads / self.kv_heads;
        let mut query = self.query.forward(x);
        let mut key = self.key.forward(x);
        let value = self.value.forward(x);
        let frames = query.len() / width;
        if let Some(norm) = &self.query_norm {
            norm.forward_in_place(&mut query);
        }
        if let Some(norm) = &self.key_norm {
            norm.forward_in_place(&mut key);
        }
        if let Some(rope) = rope {
            assert!(rope.positions() >= frames, "RoPE 表比序列短");
            for (frame, (query, key)) in query
                .chunks_exact_mut(width)
                .zip(key.chunks_exact_mut(kv_width))
                .enumerate()
            {
                rope.apply(query, frame);
                rope.apply(key, frame);
            }
        }
        let ranges = mask.ranges(frames);
        let scale = 1.0 / (head_dim as f32).sqrt();
        // 每个 (位置, 头) 独立。
        let mut attended = vec![0.0; frames * width];
        attended
            .par_chunks_mut(head_dim)
            .enumerate()
            .for_each(|(index, out)| {
                let (frame, head) = (index / heads, index % heads);
                let kv_head = head / group;
                let (first, end) = ranges[frame];
                let query = &query[frame * width + head * head_dim..][..head_dim];
                let scores: Vec<f32> = (first..end)
                    .map(|source| {
                        let key = &key[source * kv_width + kv_head * head_dim..][..head_dim];
                        query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() * scale
                    })
                    .collect();
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> =
                    scores.iter().map(|score| (score - maximum).exp()).collect();
                let total: f32 = weights.iter().sum();
                out.fill(0.0);
                for (source, weight) in (first..end).zip(&weights) {
                    let value = &value[source * kv_width + kv_head * head_dim..][..head_dim];
                    let weight = weight / total;
                    for (out, value) in out.iter_mut().zip(value) {
                        *out += weight * value;
                    }
                }
            });
        self.output.forward(&attended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_ranges() {
        assert_eq!(Mask::Full.ranges(2), [(0, 2), (0, 2)]);
        assert_eq!(Mask::Causal.ranges(3), [(0, 1), (0, 2), (0, 3)]);
        assert_eq!(
            Mask::SlidingWindow(2).ranges(4),
            [(0, 1), (0, 2), (1, 3), (2, 4)]
        );
        assert_eq!(
            Mask::Blocks(vec![2, 1]).ranges(5),
            [(0, 2), (0, 2), (2, 3), (3, 5), (3, 5)]
        );
    }

    #[test]
    fn rope_modes_rotate_pairs() {
        let table = RopeTable::new(3, 4, 10_000.0, Rope::HalfSplit);
        let mut row = vec![1.0, 0.0, 0.0, 1.0];
        table.apply(&mut row, 0);
        assert_eq!(row, [1.0, 0.0, 0.0, 1.0]);
        table.apply(&mut row, 2);
        // 第一对 (1, 0) 转 2 弧度。
        assert!((row[0] - 2f32.cos()).abs() < 1e-6 && (row[2] - 2f32.sin()).abs() < 1e-6);
        let table = RopeTable::new(2, 4, 10_000.0, Rope::Interleaved);
        let mut row = vec![1.0, 0.0, 1.0, 0.0];
        table.apply(&mut row, 1);
        assert!((row[0] - 1f32.cos()).abs() < 1e-6 && (row[1] - 1f32.sin()).abs() < 1e-6);
    }
}
