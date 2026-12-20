//! 整段序列的多头注意力（编码器、声码器等不需要 KV 缓存的地方；逐 token 生成用 nncoss-llm）：
//! Q/K/V/O 投影（偏置可选）、分组查询（K/V 头数可以少于 Q）、可选的 QK-norm 与 RoPE，以及
//! 全量、因果、滑动窗口与分块对角四种掩码。

use std::cell::RefCell;

use nncoss_core::pool::parallel_chunks_mut;

use super::linear::Linear;
use super::norm::RmsNorm;
use crate::device::{Array, GpuCache};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error};
use crate::math;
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
    pub fn ranges(&self, length: usize) -> Vec<(usize, usize)> {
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
/// （角度为 f32），幂与正余弦用与平台无关的函数（与 nncoss-llm 的 RoPE 相同）。
#[derive(Debug, Clone)]
pub struct RopeTable {
    table: Vec<(f32, f32)>,
    head_dim: usize,
    mode: Rope,
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    gpu: GpuCache,
}

impl RopeTable {
    pub fn new(positions: usize, head_dim: usize, theta: f32, mode: Rope) -> Self {
        let half = head_dim / 2;
        let frequencies: Vec<f32> = (0..half)
            .map(|index| {
                let power = (2 * index) as f32 / head_dim as f32;
                1.0 / math::pow64(f64::from(theta), f64::from(power)) as f32
            })
            .collect();
        let mut table = Vec::with_capacity(positions * half);
        for position in 0..positions {
            for frequency in &frequencies {
                let angle = position as f32 * frequency;
                let (sine, cosine) = math::sin_cos64(f64::from(angle));
                table.push((cosine as f32, sine as f32));
            }
        }
        Self {
            table,
            head_dim,
            mode,
            gpu: GpuCache::default(),
        }
    }

    pub fn positions(&self) -> usize {
        self.table.len() / (self.head_dim / 2).max(1)
    }

    /// 在 GPU 上旋转：x 为 [位置][width]，第 r 行用位置 r。
    #[cfg(nncoss_gpu)]
    fn gpu(&self, x: &DeviceArray, width: usize) -> Result<DeviceArray, String> {
        let context = x.context();
        if self.positions() < x.len() / width {
            return Err("RoPE 表比序列短".into());
        }
        let table = self.gpu.get(context, || {
            std::borrow::Cow::Owned(self.table.iter().flat_map(|(c, s)| [*c, *s]).collect())
        })?;
        let pairs = match self.mode {
            Rope::HalfSplit => nncoss_gpu::nn::RopePairs::HalfSplit,
            Rope::Interleaved => nncoss_gpu::nn::RopePairs::Interleaved,
        };
        context
            .rope(x, &table, width, self.head_dim, pairs)
            .map_err(gpu_error)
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

    /// Hugging Face DINOv2 / DINOv2-with-Registers：
    /// `attention.{query,key,value}` 与 `output.dense`。
    pub fn dinov2() -> Self {
        Self {
            query: "attention.query".into(),
            key: "attention.key".into(),
            value: "attention.value".into(),
            output: "output.dense".into(),
            query_norm: "q_norm".into(),
            key_norm: "k_norm".into(),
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
    /// 由已构造好的 Q/K/V/O 投影与可选 QK-norm 直接组装注意力层（供扩散 DiT 与合成测试复用）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        query: Linear,
        key: Linear,
        value: Linear,
        output: Linear,
        query_norm: Option<RmsNorm>,
        key_norm: Option<RmsNorm>,
        heads: usize,
        kv_heads: usize,
    ) -> Result<Self, String> {
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !query.outputs().is_multiple_of(heads)
        {
            return Err("Attention：头数无效".into());
        }
        let head_dim = query.outputs() / heads;
        if key.outputs() != kv_heads * head_dim
            || value.outputs() != kv_heads * head_dim
            || output.inputs() != heads * head_dim
            || key.inputs() != query.inputs()
            || value.inputs() != query.inputs()
        {
            return Err("Attention：投影形状不一致".into());
        }
        Ok(Self {
            query,
            key,
            value,
            output,
            query_norm,
            key_norm,
            heads,
            kv_heads,
            head_dim,
        })
    }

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
        if heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || query.outputs() % heads != 0
        {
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
        let (mut query, mut key, value) =
            Linear::forward_triple(&self.query, &self.key, &self.value, x);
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
        let attended = attend(
            &query,
            &key,
            &value,
            &ranges,
            (heads, self.kv_heads, head_dim),
        );
        self.output.forward(&attended)
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在的设备上计算。
    pub fn run(&self, x: &Array, mask: &Mask, rope: Option<&RopeTable>) -> Result<Array, String> {
        match x {
            Array::Host(x) => Ok(Array::Host(self.forward(x, mask, rope))),
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(x, mask, rope).map(Array::Gpu),
        }
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu(
        &self,
        x: &DeviceArray,
        mask: &Mask,
        rope: Option<&RopeTable>,
    ) -> Result<DeviceArray, String> {
        let context = x.context();
        let (heads, kv_heads, head_dim) = (self.heads, self.kv_heads, self.head_dim);
        let (width, kv_width) = (heads * head_dim, kv_heads * head_dim);
        let mut query = self.query.gpu(x)?;
        let mut key = self.key.gpu(x)?;
        let value = self.value.gpu(x)?;
        let frames = query.len() / width;
        // QK-norm：每个头（head_dim 个一行）单独归一化。
        if let Some(norm) = &self.query_norm {
            query = norm.gpu(&query)?;
        }
        if let Some(norm) = &self.key_norm {
            key = norm.gpu(&key)?;
        }
        if let Some(rope) = rope {
            query = rope.gpu(&query, width)?;
            key = rope.gpu(&key, kv_width)?;
        }
        let ranges = mask.ranges(frames);
        let limit = nncoss_gpu::nn::MAX_ROW;
        let attended = if ranges.iter().all(|(first, end)| end - first <= limit) {
            let scale = 1.0 / (head_dim as f32).sqrt();
            context
                .attention(
                    &query, &key, &value, &ranges, heads, kv_heads, head_dim, scale,
                )
                .map_err(gpu_error)?
        } else {
            // 看到的范围超出内核的共享内存：在 CPU 上算这一步。
            let download = |array: &DeviceArray| array.download().map_err(gpu_error);
            let result = attend(
                &download(&query)?,
                &download(&key)?,
                &download(&value)?,
                &ranges,
                (heads, kv_heads, head_dim),
            );
            context.upload(&result).map_err(gpu_error)?
        };
        self.output.gpu(&attended)
    }
}

thread_local! {
    /// 每个工作线程复用的注意力分数/权重缓冲，消除每帧数万次堆分配。
    static ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// 投影（与 QK-norm、RoPE）之后的注意力：query 为 [位置][heads × head_dim]，key、value 为
/// [位置][kv_heads × head_dim]，返回 [位置][heads × head_dim]。每个 (位置, 头) 独立。
fn attend(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    ranges: &[(usize, usize)],
    (heads, kv_heads, head_dim): (usize, usize, usize),
) -> Vec<f32> {
    let width = heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let group = heads / kv_heads;
    let frames = ranges.len();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attended = vec![0.0; frames * width];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    parallel_chunks_mut(&mut attended, head_dim, head_dim * 16, &|index, out| {
        let (frame, head) = (index / heads, index % heads);
        let kv_head = head / group;
        let (first, end) = ranges[frame];
        let len = end.saturating_sub(first);
        if len == 0 {
            out.fill(0.0);
            return;
        }
        let q = &query[frame * width + head * head_dim..][..head_dim];
        let k_head_off = kv_head * head_dim;
        ATTN_SCORES.with(|cell| {
            let mut scores = cell.borrow_mut();
            if scores.len() < len {
                scores.resize(len, 0.0);
            }
            let scores = &mut scores[..len];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    attend_head_avx2(
                        q, key, value, first, len, kv_width, k_head_off, head_dim, scale, scores,
                        out,
                    );
                }
                return;
            }
            for (i, slot) in scores.iter_mut().enumerate() {
                let source = first + i;
                let k = &key[source * kv_width + k_head_off..][..head_dim];
                *slot = q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() * scale;
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in scores.iter_mut() {
                *s = math::exp(*s - maximum);
            }
            let total: f32 = scores.iter().sum();
            out.fill(0.0);
            for (i, &w) in scores.iter().enumerate() {
                let source = first + i;
                let v = &value[source * kv_width + k_head_off..][..head_dim];
                let weight = w / total;
                for (o, &val) in out.iter_mut().zip(v) {
                    *o += weight * val;
                }
            }
        });
    });
    attended
}

/// 单头 0-ULP 逐位精确 AVX2 注意力：
/// 1. 8 个 key 同算（8×8 寄存器转置），每条 lane 仍严格按 `d = 0..head_dim` 左到右顺序累加；
/// 2. 8 路 `exp_avx2` 计算 softmax 分子；
/// 3. 8 个 YMM 寄存器常驻 `out[0..64]`，严格按 `source = first..end` 顺序累加 `w / total * V`。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_head_avx2(
    q: &[f32],
    key: &[f32],
    value: &[f32],
    first: usize,
    len: usize,
    kv_width: usize,
    k_head_off: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let q_ptr = q.as_ptr();
    let k_base = unsafe { key.as_ptr().add(first * kv_width + k_head_off) };
    let v_base = unsafe { value.as_ptr().add(first * kv_width + k_head_off) };
    let s_ptr = scores.as_mut_ptr();
    let scale_vec = _mm256_set1_ps(scale);

    // 1) Q·K^T * scale：每次同时处理 8 个 key，保持每条通道严格的 d = 0..head_dim 顺序累加（0-ULP）。
    let mut s = 0usize;
    while s + 8 <= len {
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let k_ptrs: [*const f32; 8] = std::array::from_fn(|j| k_base.add((s + j) * kv_width));
            let mut d = 0usize;
            while d + 8 <= head_dim {
                let r0 = _mm256_loadu_ps(k_ptrs[0].add(d));
                let r1 = _mm256_loadu_ps(k_ptrs[1].add(d));
                let r2 = _mm256_loadu_ps(k_ptrs[2].add(d));
                let r3 = _mm256_loadu_ps(k_ptrs[3].add(d));
                let r4 = _mm256_loadu_ps(k_ptrs[4].add(d));
                let r5 = _mm256_loadu_ps(k_ptrs[5].add(d));
                let r6 = _mm256_loadu_ps(k_ptrs[6].add(d));
                let r7 = _mm256_loadu_ps(k_ptrs[7].add(d));

                let t0 = _mm256_unpacklo_ps(r0, r1);
                let t1 = _mm256_unpackhi_ps(r0, r1);
                let t2 = _mm256_unpacklo_ps(r2, r3);
                let t3 = _mm256_unpackhi_ps(r2, r3);
                let t4 = _mm256_unpacklo_ps(r4, r5);
                let t5 = _mm256_unpackhi_ps(r4, r5);
                let t6 = _mm256_unpacklo_ps(r6, r7);
                let t7 = _mm256_unpackhi_ps(r6, r7);

                let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                let c0 = _mm256_permute2f128_ps::<0x20>(u0, u4);
                let c1 = _mm256_permute2f128_ps::<0x20>(u1, u5);
                let c2 = _mm256_permute2f128_ps::<0x20>(u2, u6);
                let c3 = _mm256_permute2f128_ps::<0x20>(u3, u7);
                let c4 = _mm256_permute2f128_ps::<0x31>(u0, u4);
                let c5 = _mm256_permute2f128_ps::<0x31>(u1, u5);
                let c6 = _mm256_permute2f128_ps::<0x31>(u2, u6);
                let c7 = _mm256_permute2f128_ps::<0x31>(u3, u7);

                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d)), c0));
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 1)), c1),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 2)), c2),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 3)), c3),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 4)), c4),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 5)), c5),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 6)), c6),
                );
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d + 7)), c7),
                );
                d += 8;
            }
            while d < head_dim {
                let kv = _mm256_setr_ps(
                    *k_ptrs[0].add(d),
                    *k_ptrs[1].add(d),
                    *k_ptrs[2].add(d),
                    *k_ptrs[3].add(d),
                    *k_ptrs[4].add(d),
                    *k_ptrs[5].add(d),
                    *k_ptrs[6].add(d),
                    *k_ptrs[7].add(d),
                );
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_broadcast_ss(&*q_ptr.add(d)), kv));
                d += 1;
            }
            _mm256_storeu_ps(s_ptr.add(s), _mm256_mul_ps(acc, scale_vec));
        }
        s += 8;
    }
    while s < len {
        let mut acc = 0.0f32;
        let kp = unsafe { k_base.add(s * kv_width) };
        for d in 0..head_dim {
            acc += unsafe { *q_ptr.add(d) * *kp.add(d) };
        }
        scores[s] = acc * scale;
        s += 1;
    }

    // 2) Softmax：严格一致的最大值、8 路 exp_avx2、顺序求分母。
    let mut maximum = f32::NEG_INFINITY;
    for &v in scores.iter() {
        maximum = maximum.max(v);
    }
    let max_vec = _mm256_set1_ps(maximum);
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let sv = _mm256_loadu_ps(s_ptr.add(i));
            let ev = math::exp_avx2(_mm256_sub_ps(sv, max_vec));
            _mm256_storeu_ps(s_ptr.add(i), ev);
        }
        i += 8;
    }
    while i < len {
        scores[i] = math::exp(scores[i] - maximum);
        i += 1;
    }
    let mut total = 0.0f32;
    for &w in scores.iter() {
        total += w;
    }

    // 3) 加权求和 V：以 64 维（8 个 YMM 寄存器）为块常驻寄存器，消除内层对 out 的反复读写。
    let out_ptr = out.as_mut_ptr();
    let mut d = 0usize;
    while d + 64 <= head_dim {
        unsafe {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            for (idx, &raw_w) in scores.iter().enumerate() {
                let w = _mm256_set1_ps(raw_w / total);
                let vp = v_base.add(idx * kv_width + d);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(w, _mm256_loadu_ps(vp)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(8))));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(16))));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(24))));
                a4 = _mm256_add_ps(a4, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(32))));
                a5 = _mm256_add_ps(a5, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(40))));
                a6 = _mm256_add_ps(a6, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(48))));
                a7 = _mm256_add_ps(a7, _mm256_mul_ps(w, _mm256_loadu_ps(vp.add(56))));
            }
            _mm256_storeu_ps(out_ptr.add(d), a0);
            _mm256_storeu_ps(out_ptr.add(d + 8), a1);
            _mm256_storeu_ps(out_ptr.add(d + 16), a2);
            _mm256_storeu_ps(out_ptr.add(d + 24), a3);
            _mm256_storeu_ps(out_ptr.add(d + 32), a4);
            _mm256_storeu_ps(out_ptr.add(d + 40), a5);
            _mm256_storeu_ps(out_ptr.add(d + 48), a6);
            _mm256_storeu_ps(out_ptr.add(d + 56), a7);
        }
        d += 64;
    }
    while d + 8 <= head_dim {
        unsafe {
            let mut a0 = _mm256_setzero_ps();
            for (idx, &raw_w) in scores.iter().enumerate() {
                let w = _mm256_set1_ps(raw_w / total);
                let vp = v_base.add(idx * kv_width + d);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(w, _mm256_loadu_ps(vp)));
            }
            _mm256_storeu_ps(out_ptr.add(d), a0);
        }
        d += 8;
    }
    if d < head_dim {
        out[d..head_dim].fill(0.0);
        for (idx, &raw_w) in scores.iter().enumerate() {
            let weight = raw_w / total;
            let vp = unsafe { v_base.add(idx * kv_width) };
            for (dim, slot) in out.iter_mut().enumerate().take(head_dim).skip(d) {
                *slot += weight * unsafe { *vp.add(dim) };
            }
        }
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
