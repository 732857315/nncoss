//! Qwen 稀疏注意力（QSA：`Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer` + 局部 RoPE）。
//!
//! 关键特性：
//! - 双倍宽度的 `q_proj`：每个头前一半为 query、后一半为输出门控 `sigmoid(gate)`；
//! - 零中心 `q_norm` / `k_norm`（`1 + weight`）；
//! - 局部 RoPE（`rotary_dim = head_dim * partial_rotary_factor`，仅旋转前 `rotary_dim` 维）；
//! - 压缩块稀疏索引器：每 `compress_ratio` 个连续 token 的 key 求均值、归一化并按块首位置旋转，
//!   为每个查询选出得分最高的 `budget / compress_ratio` 个完整块，并始终附带未满块的尾段。

use nncoss_core::pool::{parallel_chunks_mut, parallel_map};

use super::{Linear, LinearPrecision, RmsNorm};
use crate::device::{Array, Device};
use crate::math::{exp, pow64, sigmoid, sin_cos64};
use crate::weights::Scope;

#[cfg(nncoss_gpu)]
#[path = "qsa_gpu.rs"]
mod gpu;

/// 局部 RoPE 频率表（支持任意长度，按位置按需计算以适配 1M 上下文而无须预分配巨型表）。
#[derive(Debug, Clone)]
pub struct PartialRope {
    rotary_dim: usize,
    inv_freq: Vec<f64>,
    // 只缓存不随位置变化的频率位串，各层和各个 token 复用同一设备副本。
    #[cfg(nncoss_gpu)]
    inv_freq_gpu: crate::device::GpuCache,
}

impl PartialRope {
    pub fn new(head_dim: usize, partial_rotary_factor: f64, theta: f64) -> Result<Self, String> {
        let rotary_dim = ((head_dim as f64) * partial_rotary_factor).floor() as usize;
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(format!(
                "PartialRope 维度无效：head_dim={head_dim}, factor={partial_rotary_factor} -> rotary_dim={rotary_dim}"
            ));
        }
        let half = rotary_dim / 2;
        let inv_freq = (0..half)
            .map(|i| 1.0 / pow64(theta, (2 * i) as f64 / rotary_dim as f64))
            .collect();
        Ok(Self {
            rotary_dim,
            #[cfg(nncoss_gpu)]
            inv_freq_gpu: crate::device::GpuCache::default(),
            inv_freq,
        })
    }

    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    /// 计算位置 `pos` 的 `(cos, sin)`（各长 `rotary_dim / 2`）。
    pub fn cos_sin(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        let p = pos as f64;
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(half);
        let mut sin = Vec::with_capacity(half);
        for &freq in &self.inv_freq {
            let (s, c) = sin_cos64(p * freq);
            cos.push(c as f32);
            sin.push(s as f32);
        }
        (cos, sin)
    }

    /// 对单个头向量（长 ≥ `rotary_dim`）原地做 HalfSplit 局部旋转，后段原样保留。
    #[inline]
    pub fn apply_in_place(&self, head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = self.rotary_dim / 2;
        for i in 0..half {
            let x1 = head[i];
            let x2 = head[i + half];
            let c = cos[i];
            let s = sin[i];
            head[i] = x1 * c - x2 * s;
            head[i + half] = x2 * c + x1 * s;
        }
    }

    /// 对单个头向量（长 ≥ `rotary_dim`）原地做 Interleaved（相邻偶奇对）局部旋转，后段原样保留。
    #[inline]
    pub fn apply_interleaved_in_place(&self, head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = self.rotary_dim / 2;
        for i in 0..half {
            let x0 = head[2 * i];
            let x1 = head[2 * i + 1];
            let c = cos[i];
            let s = sin[i];
            head[2 * i] = x0 * c - x1 * s;
            head[2 * i + 1] = x0 * s + x1 * c;
        }
    }

    /// 按指定 [`nncoss_core::RopeMode`] 对单个头向量原地做局部旋转。
    #[inline]
    pub fn apply_mode_in_place(
        &self,
        head: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        mode: nncoss_core::RopeMode,
    ) {
        match mode {
            nncoss_core::RopeMode::HalfSplit => self.apply_in_place(head, cos, sin),
            nncoss_core::RopeMode::Interleaved => self.apply_interleaved_in_place(head, cos, sin),
        }
    }
}

/// QSA 层的配置。
#[derive(Debug, Clone, Copy)]
pub struct QsaConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
}

/// 单层 QSA 的增量推理缓存（完整 KV Cache + 索引器压缩块与未满尾段）。
#[derive(Debug, Clone)]
pub struct QsaCache {
    num_kv_heads: usize,
    head_dim: usize,
    index_head_dim: usize,
    compress_ratio: usize,
    /// `[seq][num_kv_heads * head_dim]`
    k: Vec<f32>,
    /// `[seq][num_kv_heads * head_dim]`
    v: Vec<f32>,
    /// 索引器完整压缩块 `[num_groups][index_head_dim]`（已做均值 → norm → 块首 RoPE）。
    compressed_k: Vec<f32>,
    /// 索引器当前未满块的原始 key（`[tail_len][index_head_dim]`，`tail_len < compress_ratio`）。
    raw_tail_k: Vec<f32>,
    /// 当前未满块的首 token 绝对位置（用于块满时做块首 RoPE）。
    tail_start_pos: usize,
    len: usize,
    #[cfg(nncoss_gpu)]
    gpu: Option<std::sync::Arc<gpu::Cache>>,
}

impl QsaCache {
    pub fn new(config: &QsaConfig) -> Self {
        Self {
            num_kv_heads: config.num_kv_heads,
            head_dim: config.head_dim,
            index_head_dim: config.indexer_head_dim,
            compress_ratio: config.indexer_compress_ratio,
            k: Vec::new(),
            v: Vec::new(),
            compressed_k: Vec::new(),
            raw_tail_k: Vec::new(),
            tail_start_pos: 0,
            len: 0,
            #[cfg(nncoss_gpu)]
            gpu: None,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.compressed_k.clear();
        self.raw_tail_k.clear();
        #[cfg(nncoss_gpu)]
        {
            self.gpu = None;
        }
        self.tail_start_pos = 0;
        self.len = 0;
    }
}

/// QSA 压缩块稀疏索引器（`Qwen4MoeTextQSAIndexer`）。
#[derive(Debug, Clone)]
pub struct QsaIndexer {
    n_heads: usize,
    head_dim: usize,
    token_budget: usize,
    compress_ratio: usize,
    index_qk_proj: Linear,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
}

impl QsaIndexer {
    pub fn new(
        cfg: &QsaConfig,
        index_qk_proj: Linear,
        q_layernorm: RmsNorm,
        k_layernorm: RmsNorm,
    ) -> Result<Self, String> {
        let n_heads = cfg.indexer_n_heads;
        let kv_heads = cfg.indexer_kv_heads;
        let head_dim = cfg.indexer_head_dim;
        let token_budget = cfg.indexer_budget;
        let compress_ratio = cfg.indexer_compress_ratio;
        if kv_heads != 1 {
            return Err(format!(
                "QsaIndexer 要求 indexer_kv_heads = 1，收到 {kv_heads}"
            ));
        }
        if n_heads == 0
            || head_dim == 0
            || compress_ratio == 0
            || token_budget == 0
            || !token_budget.is_multiple_of(compress_ratio)
        {
            return Err("QsaIndexer 配置参数无效".into());
        }
        if index_qk_proj.outputs() != (n_heads + kv_heads) * head_dim {
            return Err("QsaIndexer index_qk_proj 输出维度不符".into());
        }
        if q_layernorm.width() != head_dim || k_layernorm.width() != head_dim {
            return Err("QsaIndexer q/k layernorm 维度不符".into());
        }
        Ok(Self {
            n_heads,
            head_dim,
            token_budget,
            compress_ratio,
            index_qk_proj,
            q_layernorm,
            k_layernorm,
        })
    }

    pub fn load(scope: &Scope, name: &str, cfg: &QsaConfig) -> Result<Self, String> {
        Self::load_as(scope, name, cfg, LinearPrecision::F32)
    }

    pub fn load_as(
        scope: &Scope,
        name: &str,
        cfg: &QsaConfig,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let out_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let qk =
            Linear::load_as_checked(&sub, "index_qk_proj", out_dim, cfg.hidden_size, precision)?;
        let q_norm = RmsNorm::load_zero_centered(&sub, "q_layernorm", cfg.rms_norm_eps)?;
        let k_norm = RmsNorm::load_zero_centered(&sub, "k_layernorm", cfg.rms_norm_eps)?;
        Self::new(cfg, qk, q_norm, k_norm)
    }

    /// 推进压缩块缓存，并为当前批次每个位置返回选中的物理 KV 位置列表（接受已投影的 `qk` 避免重复量化输入）。
    fn select_positions_from_qk(
        &self,
        qk: &[f32],
        start_pos: usize,
        rope: &PartialRope,
        cache: &mut QsaCache,
    ) -> Vec<Vec<usize>> {
        let d = self.head_dim;
        let q_dim = self.n_heads * d;
        let total_dim = q_dim + d;
        let seq_len = qk.len() / total_dim;
        let ratio = self.compress_ratio;
        let group_budget = self.token_budget / ratio;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // 预先将本次新增的所有 key 写入压缩块缓存，同时保留每步旋转后的 query。
        let mut queries = vec![0.0f32; seq_len * q_dim];
        for t in 0..seq_len {
            let pos = start_pos + t;
            let (cos, sin) = rope.cos_sin(pos);
            let row = &qk[t * total_dim..(t + 1) * total_dim];

            // query: norm -> partial RoPE
            let q_dst = &mut queries[t * q_dim..(t + 1) * q_dim];
            q_dst.copy_from_slice(&row[..q_dim]);
            for h in 0..self.n_heads {
                let head = &mut q_dst[h * d..(h + 1) * d];
                self.q_layernorm.row(head);
                rope.apply_in_place(head, &cos, &sin);
            }

            // key: 攒满 compress_ratio 个后求均值 -> k_layernorm -> 按块首位置做 RoPE
            if cache.raw_tail_k.is_empty() {
                cache.tail_start_pos = pos;
            }
            cache.raw_tail_k.extend_from_slice(&row[q_dim..total_dim]);
            if cache.raw_tail_k.len() == ratio * d {
                let mut mean = vec![0.0f32; d];
                for slot in 0..ratio {
                    let src = &cache.raw_tail_k[slot * d..(slot + 1) * d];
                    for i in 0..d {
                        mean[i] += src[i];
                    }
                }
                let inv_r = 1.0 / ratio as f32;
                for v in &mut mean {
                    *v *= inv_r;
                }
                self.k_layernorm.row(&mut mean);
                let (g_cos, g_sin) = rope.cos_sin(cache.tail_start_pos);
                rope.apply_in_place(&mut mean, &g_cos, &g_sin);
                cache.compressed_k.extend_from_slice(&mean);
                cache.raw_tail_k.clear();
            }
        }

        // 为批次中每个查询位置选择 top-k 完整因果块 + 当前未满尾段。
        let compressed_k = &cache.compressed_k;
        let selections: Vec<Vec<usize>> = parallel_map(seq_len, q_dim * 4, &|t| {
            let query_count = start_pos + t + 1;
            let complete_groups = query_count / ratio;
            let mut selected = Vec::with_capacity(self.token_budget + ratio);

            if complete_groups <= group_budget {
                // 未超出预算：选中全部历史位置 0..query_count（与稀疏选择完全等价）。
                selected.extend(0..query_count);
                return selected;
            }

            // 逐完整块打分：sum_h relu(q_h · k_g) / sqrt(d)
            let q_row = &queries[t * q_dim..(t + 1) * q_dim];
            let mut scored: Vec<(f32, usize)> = (0..complete_groups)
                .map(|g| {
                    let k_g = &compressed_k[g * d..(g + 1) * d];
                    let mut score = 0.0f32;
                    for h in 0..self.n_heads {
                        let q_h = &q_row[h * d..(h + 1) * d];
                        let dot: f32 = q_h.iter().zip(k_g).map(|(a, b)| a * b).sum();
                        if dot > 0.0 {
                            score += dot;
                        }
                    }
                    (score * inv_sqrt_d, g)
                })
                .collect();

            // 按得分降序、同分按块号升序稳定排序（与 PyTorch deterministic sort 一致）。
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, g) in scored.iter().take(group_budget) {
                let base = g * ratio;
                selected.extend(base..base + ratio);
            }
            // 追加当前未满块的尾部位置。
            selected.extend(complete_groups * ratio..query_count);
            selected
        });

        selections
    }
}

/// Qwen 稀疏注意力层（`Qwen4MoeTextAttention`）。
#[derive(Debug, Clone)]
pub struct QsaAttention {
    config: QsaConfig,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    indexer: QsaIndexer,
}

impl QsaAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: QsaConfig,
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm: RmsNorm,
        k_norm: RmsNorm,
        indexer: QsaIndexer,
    ) -> Result<Self, String> {
        if config.num_heads == 0
            || config.num_kv_heads == 0
            || !config.num_heads.is_multiple_of(config.num_kv_heads)
            || config.head_dim == 0
        {
            return Err("QsaAttention 头数或 head_dim 无效".into());
        }
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        if q_proj.inputs() != config.hidden_size || q_proj.outputs() != q_dim * 2 {
            return Err("QsaAttention q_proj 尺寸不符（应为 2 × num_heads × head_dim）".into());
        }
        if k_proj.inputs() != config.hidden_size || k_proj.outputs() != kv_dim {
            return Err("QsaAttention k_proj 尺寸不符".into());
        }
        if v_proj.inputs() != config.hidden_size || v_proj.outputs() != kv_dim {
            return Err("QsaAttention v_proj 尺寸不符".into());
        }
        if o_proj.inputs() != q_dim || o_proj.outputs() != config.hidden_size {
            return Err("QsaAttention o_proj 尺寸不符".into());
        }
        if q_norm.width() != config.head_dim || k_norm.width() != config.head_dim {
            return Err("QsaAttention q_norm / k_norm 维度不符".into());
        }
        Ok(Self {
            config,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    pub fn load(scope: &Scope, name: &str, config: QsaConfig) -> Result<Self, String> {
        Self::load_as(scope, name, config, LinearPrecision::F32)
    }

    pub fn load_as(
        scope: &Scope,
        name: &str,
        config: QsaConfig,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let q_proj =
            Linear::load_as_checked(&sub, "q_proj", q_dim * 2, config.hidden_size, precision)?;
        let k_proj =
            Linear::load_as_checked(&sub, "k_proj", kv_dim, config.hidden_size, precision)?;
        let v_proj =
            Linear::load_as_checked(&sub, "v_proj", kv_dim, config.hidden_size, precision)?;
        let o_proj = Linear::load_as_checked(&sub, "o_proj", config.hidden_size, q_dim, precision)?;
        let q_norm = RmsNorm::load_zero_centered(&sub, "q_norm", config.rms_norm_eps)?;
        let k_norm = RmsNorm::load_zero_centered(&sub, "k_norm", config.rms_norm_eps)?;
        let indexer = QsaIndexer::load_as(&sub, "indexer", &config, precision)?;
        Self::new(
            config, q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer,
        )
    }

    pub fn config(&self) -> &QsaConfig {
        &self.config
    }

    pub fn new_cache(&self) -> QsaCache {
        QsaCache::new(&self.config)
    }

    /// 前向计算：`hidden` 为 `[T][hidden_size]`，原地追加写入 `cache`。
    pub fn run(
        &self,
        hidden: &Array,
        rope: &PartialRope,
        cache: &mut QsaCache,
    ) -> Result<Array, String> {
        self.run_on(hidden, rope, cache, &hidden.device())
    }

    /// 在指定设备上运行 QSA 注意力：CPU 端将 `q/k/v/indexer` 四路合并为一次量化派发；
    /// GPU 残差流的 KV、索引选择和注意力都留在设备上。主机残差流在 CPU 上维护缓存，
    /// 仅在目标设备为 GPU 时把 Q/K/V、索引投影和输出投影派发到显卡。
    pub fn run_on(
        &self,
        hidden: &Array,
        rope: &PartialRope,
        cache: &mut QsaCache,
        target_device: &Device,
    ) -> Result<Array, String> {
        let cfg = self.config;
        if !hidden.len().is_multiple_of(cfg.hidden_size) {
            return Err("QsaAttention 输入长度不能整除 hidden_size".into());
        }
        if cache.num_kv_heads != cfg.num_kv_heads
            || cache.head_dim != cfg.head_dim
            || cache.index_head_dim != cfg.indexer_head_dim
            || cache.compress_ratio != cfg.indexer_compress_ratio
        {
            return Err("QsaAttention 缓存与层配置不符".into());
        }
        let seq_len = hidden.len() / cfg.hidden_size;
        if seq_len == 0 {
            return target_device.array(Vec::new());
        }
        let device = hidden.device();
        let start_pos = cache.len;

        #[cfg(nncoss_gpu)]
        if let (Device::Gpu(ctx), Array::Gpu(input)) = (target_device, hidden) {
            return gpu::run(self, ctx, input, rope, cache);
        }
        #[cfg(nncoss_gpu)]
        cache.restore_host()?;

        // 主机残差流仍由 GPU 完成四路投影，一次提交取回四个结果。
        // 所有投影共用 Linear::run 的原生量化路径，避免把 GGUF 权重重编码为 Q8。
        #[cfg(nncoss_gpu)]
        let uploaded;
        #[cfg(nncoss_gpu)]
        let input = if target_device.is_gpu() {
            uploaded = hidden.on(target_device)?;
            &uploaded
        } else {
            hidden
        };
        #[cfg(not(nncoss_gpu))]
        let input = hidden;
        let projected = Linear::run_quad(
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.indexer.index_qk_proj,
            input,
        )?;
        let (q_and_gate, mut k_new, v_new, idx_qk) = match projected {
            (Array::Host(q), Array::Host(k), Array::Host(v), Array::Host(i)) => (q, k, v, i),
            #[cfg(nncoss_gpu)]
            (q, k, v, i) => {
                let [q, k, v, i] = Array::to_vecs(&[&q, &k, &v, &i])?
                    .try_into()
                    .map_err(|_| "QSA 投影输出数量不符")?;
                (q, k, v, i)
            }
        };

        let d = cfg.head_dim;
        let q_dim = cfg.num_heads * d;
        let kv_dim = cfg.num_kv_heads * d;
        let mut q_rot = vec![0.0f32; seq_len * q_dim];
        let mut gate = vec![0.0f32; seq_len * q_dim];

        // 2. 拆出每头的 query 与 gate，对 Q/K 做零中心 RMSNorm 与局部 RoPE
        for t in 0..seq_len {
            let pos = start_pos + t;
            let (cos, sin) = rope.cos_sin(pos);
            let src_qg = &q_and_gate[t * q_dim * 2..(t + 1) * q_dim * 2];
            for h in 0..cfg.num_heads {
                let q_dst = &mut q_rot[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                let g_dst = &mut gate[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                q_dst.copy_from_slice(&src_qg[h * 2 * d..h * 2 * d + d]);
                g_dst.copy_from_slice(&src_qg[h * 2 * d + d..(h + 1) * 2 * d]);
                self.q_norm.row(q_dst);
                rope.apply_in_place(q_dst, &cos, &sin);
            }
            let k_row = &mut k_new[t * kv_dim..(t + 1) * kv_dim];
            for h in 0..cfg.num_kv_heads {
                let k_head = &mut k_row[h * d..(h + 1) * d];
                self.k_norm.row(k_head);
                rope.apply_in_place(k_head, &cos, &sin);
            }
        }

        // 3. 追加到 KV Cache，并由 QSA Indexer 选出每个查询位置的稀疏 KV 集合
        cache.k.extend_from_slice(&k_new);
        cache.v.extend_from_slice(&v_new);
        cache.len += seq_len;
        let selected = self
            .indexer
            .select_positions_from_qk(&idx_qk, start_pos, rope, cache);

        // 4. 在选中集合上做标准缩放点积 GQA 注意力，再乘以 sigmoid(gate)
        let scaling = 1.0 / (d as f32).sqrt();
        let group = cfg.num_heads / cfg.num_kv_heads;
        let k_cache = &cache.k;
        let v_cache = &cache.v;
        let mut attn_out = vec![0.0f32; seq_len * q_dim];

        parallel_chunks_mut(&mut attn_out, q_dim, q_dim * 16, &|t, out_row| {
            let positions = &selected[t];
            let mut scores = Vec::with_capacity(positions.len());
            for h in 0..cfg.num_heads {
                let kv_h = h / group;
                let q_h = &q_rot[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                let g_h = &gate[t * q_dim + h * d..t * q_dim + (h + 1) * d];
                let o_h = &mut out_row[h * d..(h + 1) * d];

                scores.clear();
                let mut max_score = f32::NEG_INFINITY;
                for &pos in positions {
                    let k_h = &k_cache[pos * kv_dim + kv_h * d..pos * kv_dim + (kv_h + 1) * d];
                    let s = q_h.iter().zip(k_h).map(|(a, b)| a * b).sum::<f32>() * scaling;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    let w = exp(*s - max_score);
                    *s = w;
                    denom += w;
                }
                let inv_denom = 1.0 / denom;
                o_h.fill(0.0);
                for (&pos, &w) in positions.iter().zip(&scores) {
                    let weight = w * inv_denom;
                    let v_h = &v_cache[pos * kv_dim + kv_h * d..pos * kv_dim + (kv_h + 1) * d];
                    for i in 0..d {
                        o_h[i] += weight * v_h[i];
                    }
                }
                for i in 0..d {
                    o_h[i] *= sigmoid(g_h[i]);
                }
            }
        });

        #[cfg(nncoss_gpu)]
        if let Device::Gpu(ctx) = target_device {
            let input = ctx.upload(&attn_out).map_err(crate::device::gpu_error)?;
            return self.o_proj.run(&Array::Gpu(input))?.on(&device);
        }

        let attn_arr = device.array(attn_out)?;
        self.o_proj.run(&attn_arr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;

    fn fixture() -> (QsaAttention, PartialRope) {
        // 故意设小预算 budget=8, compress_ratio=4，测试序列长度 15 跨过稀疏截断边界时 prefill 与逐 token 一致。
        let cfg = QsaConfig {
            hidden_size: 8,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            indexer_head_dim: 8,
            indexer_budget: 8,
            indexer_compress_ratio: 4,
        };
        let rope = PartialRope::new(cfg.head_dim, 0.5, 10_000.0).unwrap();
        (build_layer(cfg), rope)
    }

    fn build_layer(cfg: QsaConfig) -> QsaAttention {
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let indexer = QsaIndexer::new(
            &cfg,
            Linear::new(
                test_values(idx_out * cfg.hidden_size, 11),
                None,
                idx_out,
                cfg.hidden_size,
            )
            .unwrap(),
            RmsNorm::new_zero_centered(test_values(cfg.indexer_head_dim, 12), 1e-6).unwrap(),
            RmsNorm::new_zero_centered(test_values(cfg.indexer_head_dim, 13), 1e-6).unwrap(),
        )
        .unwrap();
        QsaAttention::new(
            cfg,
            Linear::new(
                test_values(q_dim * 2 * cfg.hidden_size, 1),
                None,
                q_dim * 2,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(kv_dim * cfg.hidden_size, 2),
                None,
                kv_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(kv_dim * cfg.hidden_size, 3),
                None,
                kv_dim,
                cfg.hidden_size,
            )
            .unwrap(),
            Linear::new(
                test_values(cfg.hidden_size * q_dim, 4),
                None,
                cfg.hidden_size,
                q_dim,
            )
            .unwrap(),
            RmsNorm::new_zero_centered(test_values(cfg.head_dim, 5), 1e-6).unwrap(),
            RmsNorm::new_zero_centered(test_values(cfg.head_dim, 6), 1e-6).unwrap(),
            indexer,
        )
        .unwrap()
    }

    #[test]
    fn prefill_matches_incremental_decode_across_qsa_budget_boundary() {
        let (attn, rope) = fixture();
        let cfg = attn.config();
        let seq = 15;
        let input = test_values(seq * cfg.hidden_size, 77);
        let mut full_cache = attn.new_cache();
        let full = attn
            .run(&Array::Host(input.clone()), &rope, &mut full_cache)
            .unwrap()
            .into_vec()
            .unwrap();

        let mut step_cache = attn.new_cache();
        let mut stepped = Vec::with_capacity(input.len());
        for t in 0..seq {
            let tok = input[t * cfg.hidden_size..(t + 1) * cfg.hidden_size].to_vec();
            stepped.extend(
                attn.run(&Array::Host(tok), &rope, &mut step_cache)
                    .unwrap()
                    .into_vec()
                    .unwrap(),
            );
        }

        assert_eq!(full.len(), stepped.len());
        for (i, (a, b)) in full.iter().zip(&stepped).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
                "第 {i} 个元素不一致：{a} vs {b}"
            );
        }
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn qsa_gpu_matches_cpu_across_tail_selection_and_cache_growth() {
        let device = match Device::gpu() {
            Ok(device) => device,
            Err(err) => {
                assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{err}");
                return;
            }
        };
        let ctx = device.gpu_context().unwrap();
        let (layer, rope) = fixture();
        let h = layer.config().hidden_size;
        let input = test_values(73 * h, 128);
        let mut cpu = layer.new_cache();
        let mut resident = layer.new_cache();
        let mut assisted = layer.new_cache();
        let mut pos = 0;
        // The second chunk finishes a block opened in the first. The first
        // single-token step enters sparse selection, and the last grows KV.
        for n in [3, 8, 1, 1, 45, 15] {
            let values = input[pos * h..(pos + n) * h].to_vec();
            let host = Array::Host(values.clone());
            let gpu = device.array(values).unwrap();
            let reference = layer
                .run(&host, &rope, &mut cpu)
                .unwrap()
                .into_vec()
                .unwrap();
            let on_device = layer.run(&gpu, &rope, &mut resident).unwrap();
            assert!(matches!(on_device, Array::Gpu(_)));
            assert!(resident.k.is_empty() && resident.v.is_empty() && resident.gpu.is_some());
            let mixed = layer.run_on(&host, &rope, &mut assisted, &device).unwrap();
            assert!(matches!(mixed, Array::Host(_)));
            for output in [on_device, mixed] {
                let actual = output.into_vec().unwrap();
                assert_eq!(reference.len(), actual.len());
                for (i, (&a, &b)) in reference.iter().zip(&actual).enumerate() {
                    if device.bit_exact() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "position {pos}, element {i}: {a} vs {b}"
                        );
                    } else {
                        assert!((a - b).abs() < 1e-4 * (1.0 + a.abs()));
                    }
                }
            }
            pos += n;
            assert_eq!(resident.len(), pos);
            // 未初始化容量不能随快照被读回，未满块、恰好满块和下个块都要覆盖。
            if matches!(pos, 3 | 12 | 13) {
                let mut snapshot = resident.clone();
                snapshot.restore_host().unwrap();
                assert_eq!(snapshot.k.len(), cpu.k.len());
                assert_eq!(snapshot.v.len(), cpu.v.len());
                assert_eq!(snapshot.compressed_k.len(), cpu.compressed_k.len());
                assert_eq!(snapshot.raw_tail_k.len(), cpu.raw_tail_k.len());
                if device.bit_exact() {
                    assert_eq!(snapshot.compressed_k, cpu.compressed_k);
                    assert_eq!(snapshot.raw_tail_k, cpu.raw_tail_k);
                }
            }
        }
        let counts = ctx.completed_kernels();
        for name in [
            "qsa_extract",
            "qsa_mean",
            "qsa_rope",
            "qsa_rank",
            "qsa_select",
            "qsa_scores",
            "qsa_softmax",
            "qsa_value",
        ] {
            assert!(counts.contains_key(name), "kernel {name} did not run");
        }
        // Divergent prefixes must not alias the next KV row.
        let mut fork = resident.clone();
        let left = device.array(vec![0.0; h]).unwrap();
        let right = device.array(vec![1.0; h]).unwrap();
        layer.run(&left, &rope, &mut fork).unwrap();
        layer.run(&right, &rope, &mut resident).unwrap();
        fork.restore_host().unwrap();
        resident.restore_host().unwrap();
        let valid = pos * layer.config().head_dim * layer.config().num_kv_heads;
        assert_eq!(fork.k[..valid], resident.k[..valid]);
        assert_ne!(fork.k[valid..], resident.k[valid..]);
        let width = layer.config().indexer_head_dim;
        assert_eq!(fork.raw_tail_k[..width], resident.raw_tail_k[..width]);
        assert_ne!(fork.raw_tail_k[width..], resident.raw_tail_k[width..]);
        resident.reset();
        assert!(resident.is_empty());
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn qsa_gpu_8192_nonzero_prefix_matches_cpu() {
        let device = match Device::gpu() {
            Ok(device) => device,
            Err(err) => {
                assert!(std::env::var_os("NNCOSS_GPU_REQUIRED").is_none(), "{err}");
                return;
            }
        };
        // Preserve the model's attention and index dimensions. Narrow only
        // the fixture's input/output projections and seed an existing prefix.
        let cfg = QsaConfig {
            hidden_size: 8,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            rms_norm_eps: 1e-6,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
        };
        let rope = PartialRope::new(cfg.head_dim, 0.25, 10_000_000.0).unwrap();
        let layer = build_layer(cfg);
        let mut cpu = layer.new_cache();
        cpu.len = 8187;
        let kv = cpu.len * cfg.num_kv_heads * cfg.head_dim;
        cpu.k = test_values(kv, 101);
        cpu.v = test_values(kv, 203);
        cpu.tail_start_pos = cpu.len - cpu.len % cfg.indexer_compress_ratio;
        let groups = cpu.tail_start_pos / cfg.indexer_compress_ratio;
        cpu.compressed_k = test_values(groups * cfg.indexer_head_dim, 307);
        cpu.raw_tail_k = test_values((cpu.len - cpu.tail_start_pos) * cfg.indexer_head_dim, 409);
        let mut resident = cpu.clone();
        for n in [3, 1, 1] {
            let input = test_values(n * cfg.hidden_size, cpu.len as u32);
            let gpu = device.array(input.clone()).unwrap();
            let reference = layer
                .run(&Array::Host(input), &rope, &mut cpu)
                .unwrap()
                .into_vec()
                .unwrap();
            let result = layer
                .run(&gpu, &rope, &mut resident)
                .unwrap()
                .into_vec()
                .unwrap();
            assert_eq!(reference.len(), result.len());
            for (i, (&a, &b)) in reference.iter().zip(&result).enumerate() {
                if device.bit_exact() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "prefix {}, element {i}: {a} vs {b}",
                        cpu.len
                    );
                } else {
                    assert!((a - b).abs() < 1e-4 * (1.0 + a.abs()));
                }
            }
        }
        assert_eq!(resident.len(), 8192);
        resident.restore_host().unwrap();
        assert!(resident.raw_tail_k.is_empty());
        if device.bit_exact() {
            assert_eq!(cpu.compressed_k, resident.compressed_k);
            assert_eq!(cpu.k[kv..], resident.k[kv..]);
            assert_eq!(cpu.v[kv..], resident.v[kv..]);
        }
    }
}
