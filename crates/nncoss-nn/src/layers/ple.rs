//! 逐层 N-gram 哈希嵌入层（PLE：`Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`）。
//!
//! 将每个 token 及其前 `ngram_size - 1` 个上下文 token（遇 EOS 自动切段）用 SplitMix64 确定的
//! 乘法异或哈希映射到多头素数词表，按需只读取当前 token 命中的若干行（20.5B 参数表在运行时可
//! 零常驻内存直接经 [`NgramTable`] 从磁盘／分片 safetensors／GGUF 查表），再经流门控与膨胀深度
//! 因果卷积注回每条 Hyper-Connection 残差流。

use std::sync::{Arc, Mutex};

use nncoss_core::Gguf;
use nncoss_core::pool::parallel_map;

use super::{
    Activation, CausalConvState, CausalDepthwiseConv1d, GroupedRmsNorm, Linear, LinearPrecision,
};
use crate::device::{Array, Device};
#[cfg(nncoss_gpu)]
use crate::device::{Context, DeviceArray, gpu_error};
use crate::math::sigmoid;
use crate::package::Package;
use crate::weights::{Scope, Weights};

#[cfg(nncoss_gpu)]
#[path = "ple_gpu.rs"]
mod gpu;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

#[inline]
pub fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// 与 `modeling_qwen4_moe._build_layer_multipliers` 逐位一致的哈希乘数表。
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3usize;
    while divisor <= value / divisor {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// 找到大于 `start` 的第 `count` 个素数（与 `_find_nth_prime_after` 完全一致）。
pub fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// N-gram 嵌入表按行读取接口：支持常驻内存、分片 safetensors 按行磁盘查表或 GGUF 按需读取。
pub trait NgramTable: Send + Sync {
    fn row_dim(&self) -> usize;
    fn read_row(&self, row: usize) -> Result<Vec<f32>, String>;

    /// 默认按行读取主机数据；原生压缩表重载此方法，直接交给 GPU 反量化。
    #[cfg(nncoss_gpu)]
    fn read_rows_gpu(&self, rows: &[usize], context: &Arc<Context>) -> Result<DeviceArray, String> {
        crate::device::allow_host_fallback("PLE lookup")?;
        let count = rows
            .len()
            .checked_mul(self.row_dim())
            .ok_or("N-gram 表长度溢出")?;
        let mut values = vec![0.0; count];
        self.read_rows_into(rows, &mut values)?;
        context.upload(&values).map_err(gpu_error)
    }

    /// 批量读取多行并连续写入 `dst`（长度 `rows.len() * row_dim()`）；磁盘后端可并发与缓存加速。
    fn read_rows_into(&self, rows: &[usize], dst: &mut [f32]) -> Result<(), String> {
        let dim = self.row_dim();
        if dst.len() != rows.len() * dim {
            return Err("NgramTable::read_rows_into 目标缓冲长度不符".into());
        }
        for (idx, &row) in rows.iter().enumerate() {
            let vals = self.read_row(row)?;
            dst[idx * dim..(idx + 1) * dim].copy_from_slice(&vals);
        }
        Ok(())
    }
}

/// 常驻内存 N-gram 表（小模型与单元测试用）。
#[derive(Debug, Clone)]
pub struct InMemoryNgramTable {
    rows: usize,
    dim: usize,
    data: Vec<f32>,
}

impl InMemoryNgramTable {
    pub fn new(rows: usize, dim: usize, data: Vec<f32>) -> Result<Self, String> {
        if rows == 0 || dim == 0 || data.len() != rows * dim {
            return Err("InMemoryNgramTable 尺寸不符".into());
        }
        Ok(Self { rows, dim, data })
    }
}

impl NgramTable for InMemoryNgramTable {
    fn row_dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= self.rows {
            return Err(format!("N-gram 查表行号 {row} 越界（共 {} 行）", self.rows));
        }
        Ok(self.data[row * self.dim..(row + 1) * self.dim].to_vec())
    }
}

/// 零常驻内存的分片 safetensors / 模型包 N-gram 查表：仅在每步读取当前命中的 16 行（~4 KB）。
pub struct WeightsNgramTable {
    weights: Arc<Weights>,
    /// `(完整张量名, 起始行号, 本分片行数)`，按起始行号递增。
    shards: Vec<(String, usize, usize)>,
    total_rows: usize,
    dim: usize,
}

impl WeightsNgramTable {
    /// 自动识别单张 `ngram_embedding.weight` 或多片 `ngram_embedding.shard_{0..N}.weight`。
    pub fn from_scope(weights: Arc<Weights>, scope_prefix: &str) -> Result<Self, String> {
        let prefix = scope_prefix.trim_matches('.');
        let full = |local: &str| {
            if prefix.is_empty() {
                local.to_string()
            } else {
                format!("{prefix}.{local}")
            }
        };

        let single_name = full("ngram_embedding.weight");
        let mut shards = Vec::new();
        let mut total_rows = 0usize;
        let mut dim = 0usize;

        if weights.contains(&single_name) {
            let shape = weights.shape(&single_name)?;
            if shape.len() != 2 {
                return Err(format!("{single_name} 的形状 {shape:?} 不是二维表"));
            }
            shards.push((single_name, 0, shape[0]));
            total_rows = shape[0];
            dim = shape[1];
        } else {
            let mut idx = 0usize;
            loop {
                let name = full(&format!("ngram_embedding.shard_{idx}.weight"));
                if !weights.contains(&name) {
                    break;
                }
                let shape = weights.shape(&name)?;
                if shape.len() != 2 {
                    return Err(format!("{name} 的形状 {shape:?} 不是二维表"));
                }
                if dim == 0 {
                    dim = shape[1];
                } else if shape[1] != dim {
                    return Err(format!("{name} 的列宽 {} 与前片 {dim} 不符", shape[1]));
                }
                shards.push((name, total_rows, shape[0]));
                total_rows += shape[0];
                idx += 1;
            }
        }
        if shards.is_empty() || dim == 0 {
            return Err(format!("在 {prefix} 下未找到 ngram_embedding 权重"));
        }
        Ok(Self {
            weights,
            shards,
            total_rows,
            dim,
        })
    }
}

impl NgramTable for WeightsNgramTable {
    fn row_dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize) -> Result<Vec<f32>, String> {
        if row >= self.total_rows {
            return Err(format!(
                "N-gram 分片查表行号 {row} 越界（共 {} 行）",
                self.total_rows
            ));
        }
        // 二分查找所属分片
        let pos = self
            .shards
            .partition_point(|&(_, start, count)| start + count <= row);
        let (ref name, start, _) = self.shards[pos];
        self.weights.row(name, row - start)
    }
}

/// 零常驻内存的 GGUF N-gram 查表：每步只从磁盘／分片 GGUF 读取当前命中的若干行（~1–4 KB），
/// 支持 `IQ4_NL` / `Q4_0` / `Q8_0` / `F16` / `BF16` / `F32` 等全部 GGUF 编码及可选整体缩放因子。
pub struct GgufNgramTable {
    gguf: Arc<Gguf>,
    tensor_name: String,
    total_rows: usize,
    dim: usize,
    scale: f32,
}

impl GgufNgramTable {
    pub fn open(gguf: Arc<Gguf>, tensor_name: &str, scale: f32) -> Result<Self, String> {
        let info = gguf.tensor_info(tensor_name)?;
        let [dim, total_rows] = info.dims[..] else {
            return Err(format!(
                "GGUF N-gram 表 {tensor_name} 的形状 {:?} 不是二维表",
                info.dims
            ));
        };
        if dim == 0 || total_rows == 0 {
            return Err(format!("GGUF N-gram 表 {tensor_name} 维度不能为 0"));
        }
        Ok(Self {
            gguf,
            tensor_name: tensor_name.to_string(),
            total_rows,
            dim,
            scale,
        })
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }
}

impl NgramTable for GgufNgramTable {
    fn row_dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0_f32; self.dim];
        self.gguf.read_row_f32(&self.tensor_name, row, &mut out)?;
        if self.scale != 1.0 {
            for v in &mut out {
                *v *= self.scale;
            }
        }
        Ok(out)
    }
}

/// `PackageNgramTable` 内置的热行缓存槽位数（直接映射，16,384 × 512 B ≈ 8 MiB 上限）。
const PLE_ROW_CACHE_SLOTS: usize = 16_384;

/// 零大表常驻内存的 `.nncoss` 模型包 N-gram 查表：冷行经并发 `pread` 读取并带轻量 8 MiB 热行缓存。
pub struct PackageNgramTable {
    package: Arc<Package>,
    group: String,
    tensor_name: String,
    total_rows: usize,
    dim: usize,
    scale: f32,
    cache: Mutex<Vec<(usize, Vec<f32>)>>,
}

impl PackageNgramTable {
    pub fn open(
        package: Arc<Package>,
        group: &str,
        tensor_name: &str,
        scale: f32,
    ) -> Result<Self, String> {
        let (total_rows, dim) = {
            let entry = package.quant_tensor(group, tensor_name).ok_or_else(|| {
                format!(
                    "{} 中缺少量化 PLE 表 {group}:{tensor_name}",
                    package.path().display()
                )
            })?;
            (entry.rows, entry.cols)
        };
        if total_rows == 0 || dim == 0 {
            return Err(format!("模型包 PLE 表 {tensor_name} 维度不能为 0"));
        }
        Ok(Self {
            package,
            group: group.to_string(),
            tensor_name: tensor_name.to_string(),
            total_rows,
            dim,
            scale,
            cache: Mutex::new(vec![(usize::MAX, Vec::new()); PLE_ROW_CACHE_SLOTS]),
        })
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    fn read_row_uncached(&self, row: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0_f32; self.dim];
        self.package
            .read_quant_row_f32(&self.group, &self.tensor_name, row, &mut out)?;
        if self.scale != 1.0 {
            for v in &mut out {
                *v *= self.scale;
            }
        }
        Ok(out)
    }

    fn slot_of(row: usize) -> usize {
        // 简单混合避免连续偏移映射到同一槽位
        ((row.wrapping_mul(0x9E37_79B9)) >> 8) & (PLE_ROW_CACHE_SLOTS - 1)
    }
}

impl NgramTable for PackageNgramTable {
    fn row_dim(&self) -> usize {
        self.dim
    }

    #[cfg(nncoss_gpu)]
    fn read_rows_gpu(&self, rows: &[usize], context: &Arc<Context>) -> Result<DeviceArray, String> {
        self.package
            .read_quant_rows_gpu(&self.group, &self.tensor_name, rows, self.scale, context)
    }

    fn read_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let slot = Self::slot_of(row);
        {
            let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if guard[slot].0 == row {
                return Ok(guard[slot].1.clone());
            }
        }
        let fetched = self.read_row_uncached(row)?;
        {
            let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard[slot] = (row, fetched.clone());
        }
        Ok(fetched)
    }

    fn read_rows_into(&self, rows: &[usize], dst: &mut [f32]) -> Result<(), String> {
        let dim = self.dim;
        if dst.len() != rows.len() * dim {
            return Err("PackageNgramTable::read_rows_into 目标缓冲长度不符".into());
        }
        let mut misses: Vec<(usize, usize)> = Vec::new();
        {
            let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, &row) in rows.iter().enumerate() {
                let slot = Self::slot_of(row);
                if guard[slot].0 == row {
                    dst[idx * dim..(idx + 1) * dim].copy_from_slice(&guard[slot].1);
                } else {
                    misses.push((idx, row));
                }
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        let fetched: Vec<Result<Vec<f32>, String>> = if misses.len() >= 4 {
            parallel_map(misses.len(), 32_768, &|i| {
                self.read_row_uncached(misses[i].1)
            })
        } else {
            misses
                .iter()
                .map(|&(_, row)| self.read_row_uncached(row))
                .collect()
        };
        let mut fetched_ok = Vec::with_capacity(misses.len());
        for ((idx, row), item) in misses.into_iter().zip(fetched) {
            let vals = item?;
            dst[idx * dim..(idx + 1) * dim].copy_from_slice(&vals);
            fetched_ok.push((row, vals));
        }
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        for (row, vals) in fetched_ok {
            let slot = Self::slot_of(row);
            guard[slot] = (row, vals);
        }
        Ok(())
    }
}

/// PLE 配置参数。
#[derive(Debug, Clone, Copy)]
pub struct PleConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub vocab_size: usize,
    pub ple_layer_index: usize,
    pub seed: u64,
    pub eos_token_id: u32,
    pub rms_norm_eps: f32,
}

/// 单层 PLE 的增量推理状态（最近 `ngram_size - 1` 个 token 历史 + 膨胀卷积状态）。
#[derive(Debug, Clone)]
pub struct PleState {
    prev_tokens: Vec<u32>,
    eos_token_id: u32,
    conv: CausalConvState,
}

impl PleState {
    pub fn new(config: &PleConfig) -> Self {
        let context_len = config.ngram_size.saturating_sub(1);
        Self {
            prev_tokens: vec![config.eos_token_id; context_len],
            eos_token_id: config.eos_token_id,
            conv: CausalConvState::new(
                config.hc_count * config.hidden_size,
                config.ple_conv_kernel_size,
                config.ngram_size,
            ),
        }
    }

    pub fn reset(&mut self) {
        self.prev_tokens.fill(self.eos_token_id);
        self.conv.reset();
    }
}

/// 逐层 N-gram 哈希嵌入注入层（`Qwen4MoeTextPLELayer`）。
#[derive(Clone)]
pub struct NgramPle {
    config: PleConfig,
    layer_multipliers: Vec<i64>,
    head_vocab_sizes: Vec<usize>,
    head_offsets: Vec<usize>,
    #[cfg(nncoss_gpu)]
    gpu_hash_params: std::sync::OnceLock<Result<Vec<u32>, String>>,
    table: Arc<dyn NgramTable>,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: GroupedRmsNorm,
    norm_query: GroupedRmsNorm,
    norm_conv: GroupedRmsNorm,
    conv1d: CausalDepthwiseConv1d,
}

impl NgramPle {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: PleConfig,
        table: Arc<dyn NgramTable>,
        key_proj: Linear,
        value_proj: Linear,
        norm_key: GroupedRmsNorm,
        norm_query: GroupedRmsNorm,
        norm_conv: GroupedRmsNorm,
        conv1d: CausalDepthwiseConv1d,
    ) -> Result<Self, String> {
        let ngram_heads = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total_vocab = 0usize;
        for head_idx in 0..ngram_heads {
            let global_head = config.ple_layer_index * ngram_heads + head_idx;
            let size = find_nth_prime_after(config.ngram_vocab_size_base - 1, global_head + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total_vocab);
            total_vocab += size;
        }
        let layer_multipliers = build_layer_multipliers(
            config.vocab_size,
            config.ngram_size,
            config.ple_layer_index,
            config.seed,
        );
        Self::with_hash_tables(
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            table,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        )
    }

    /// 使用显式哈希乘数与各头词表大小／偏移构造 PLE 层（直接承接 GGUF 元数据表）。
    #[allow(clippy::too_many_arguments)]
    pub fn with_hash_tables(
        config: PleConfig,
        layer_multipliers: Vec<i64>,
        head_vocab_sizes: Vec<usize>,
        head_offsets: Vec<usize>,
        table: Arc<dyn NgramTable>,
        key_proj: Linear,
        value_proj: Linear,
        norm_key: GroupedRmsNorm,
        norm_query: GroupedRmsNorm,
        norm_conv: GroupedRmsNorm,
        conv1d: CausalDepthwiseConv1d,
    ) -> Result<Self, String> {
        let ngram_heads = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
        if ngram_heads == 0 || !config.ple_embed_dim.is_multiple_of(ngram_heads) {
            return Err("NgramPle 的 ple_embed_dim 与 ngram 头数不匹配".into());
        }
        if layer_multipliers.len() != config.ngram_size
            || head_vocab_sizes.len() != ngram_heads
            || head_offsets.len() != ngram_heads
            || head_vocab_sizes
                .iter()
                .zip(&head_offsets)
                .any(|(&vocab, &offset)| {
                    vocab == 0
                        || i64::try_from(vocab).is_err()
                        || offset.checked_add(vocab - 1).is_none()
                })
        {
            return Err("NgramPle 哈希表长度与配置不匹配".into());
        }
        let head_dim = config.ple_embed_dim / ngram_heads;
        if table.row_dim() != head_dim {
            return Err(format!(
                "NgramTable 行宽 {} 与 ple_embed_dim / ngram_heads = {head_dim} 不符",
                table.row_dim()
            ));
        }
        let hc_hidden = config.hc_count * config.hidden_size;
        if key_proj.inputs() != config.ple_embed_dim || key_proj.outputs() != hc_hidden {
            return Err("NgramPle key_proj 尺寸不符".into());
        }
        if value_proj.inputs() != config.ple_embed_dim || value_proj.outputs() != config.hidden_size
        {
            return Err("NgramPle value_proj 尺寸不符".into());
        }
        if norm_key.width() != hc_hidden
            || norm_query.width() != hc_hidden
            || norm_conv.width() != hc_hidden
        {
            return Err("NgramPle 分组 RMSNorm 尺寸不符".into());
        }
        if conv1d.channels() != hc_hidden
            || conv1d.kernel_size() != config.ple_conv_kernel_size
            || conv1d.dilation() != config.ngram_size
        {
            return Err("NgramPle conv1d 尺寸或膨胀率不符".into());
        }

        Ok(Self {
            config,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            #[cfg(nncoss_gpu)]
            gpu_hash_params: std::sync::OnceLock::new(),
            table,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
        })
    }

    /// 从 safetensors / 模型包加载 PLE 层（大 N-gram 表按需从磁盘按行读，不常驻内存）。
    pub fn load(
        weights: Arc<Weights>,
        scope: &Scope,
        name: &str,
        config: PleConfig,
    ) -> Result<Self, String> {
        Self::load_as(weights, scope, name, config, LinearPrecision::F32)
    }

    /// 按指定线性层精度加载 PLE 层。
    pub fn load_as(
        weights: Arc<Weights>,
        scope: &Scope,
        name: &str,
        config: PleConfig,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let emb_prefix = sub.name("ple_embedding");
        let table = Arc::new(WeightsNgramTable::from_scope(weights, &emb_prefix)?);
        let hc_hidden = config.hc_count * config.hidden_size;
        let key_proj =
            Linear::load_as_checked(&sub, "key_proj", hc_hidden, config.ple_embed_dim, precision)?;
        let value_proj = Linear::load_as_checked(
            &sub,
            "value_proj",
            config.hidden_size,
            config.ple_embed_dim,
            precision,
        )?;
        let norm_key = GroupedRmsNorm::load_zero_centered(
            &sub,
            "norm_key",
            config.hidden_size,
            config.rms_norm_eps,
        )?;
        let norm_query = GroupedRmsNorm::load_zero_centered(
            &sub,
            "norm_query",
            config.hidden_size,
            config.rms_norm_eps,
        )?;
        let norm_conv = GroupedRmsNorm::load_zero_centered(
            &sub,
            "norm_conv",
            config.hidden_size,
            config.rms_norm_eps,
        )?;
        let conv1d =
            CausalDepthwiseConv1d::load(&sub, "conv1d", config.ngram_size, Activation::Silu)?;
        Self::new(
            config, table, key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d,
        )
    }

    pub fn new_state(&self) -> PleState {
        PleState::new(&self.config)
    }

    /// 计算 PLE 残差增量（`[T][hc_count * hidden_size]`），由调用方加回 `hidden_states`。
    pub fn run(
        &self,
        hidden_states: &Array,
        input_ids: &[u32],
        state: &mut PleState,
    ) -> Result<Array, String> {
        self.run_on(hidden_states, input_ids, state, &hidden_states.device())
    }

    /// 在指定计算设备执行 PLE。宿主残差流仅在层边界传输，结果与输入驻留位置一致。
    pub fn run_on(
        &self,
        hidden_states: &Array,
        input_ids: &[u32],
        state: &mut PleState,
        #[cfg_attr(not(nncoss_gpu), allow(unused_variables))] target_device: &Device,
    ) -> Result<Array, String> {
        let cfg = self.config;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let seq_len = input_ids.len();
        if seq_len.checked_mul(hc_hidden) != Some(hidden_states.len()) {
            return Err("NgramPle 输入 hidden_states 与 input_ids 长度不匹配".into());
        }
        if seq_len == 0 {
            return hidden_states.device().array(Vec::new());
        }
        let device = hidden_states.device();

        // 1. 拼接最近 `ngram_size - 1` 个历史 token 并更新状态
        let ctx_len = cfg.ngram_size - 1;
        if state.prev_tokens.len() != ctx_len || state.eos_token_id != cfg.eos_token_id {
            return Err("NgramPle 增量状态与层配置不匹配".into());
        }
        #[cfg(nncoss_gpu)]
        if let Device::Gpu(context) = target_device {
            let result = self.run_gpu(hidden_states, input_ids, state, context)?;
            // 哈希核已直接读取两个分段，主机仅保留下一次调用所需的尾部。
            let retained = ctx_len.saturating_sub(seq_len);
            if retained != 0 {
                state.prev_tokens.copy_within(seq_len.., 0);
            }
            state.prev_tokens[retained..]
                .copy_from_slice(&input_ids[seq_len.saturating_sub(ctx_len)..]);
            return Ok(result);
        }
        let mut history = Vec::with_capacity(ctx_len + seq_len);
        history.extend_from_slice(&state.prev_tokens);
        history.extend_from_slice(input_ids);
        if ctx_len > 0 {
            let tail = &history[history.len() - ctx_len..];
            state.prev_tokens.copy_from_slice(tail);
        }

        // 2. 右移（遇 EOS 断开段边界），计算每个位置的全部 n-gram 哈希行号并按需查表
        let shifted: Vec<Vec<u32>> = (0..cfg.ngram_size)
            .map(|shift| shift_right_ignore_eos(&history, shift, cfg.eos_token_id))
            .collect();

        let ngram_heads = ctx_len * cfg.heads_per_ngram;
        let mut row_indices = Vec::with_capacity(seq_len * ngram_heads);

        for t in 0..seq_len {
            let h_pos = ctx_len + t;
            for ngram in 2..=cfg.ngram_size {
                let start_head = (ngram - 2) * cfg.heads_per_ngram;
                let mut mixed =
                    i64::from(shifted[0][h_pos]).wrapping_mul(self.layer_multipliers[0]);
                for (shifted_p, &mult_p) in shifted[1..ngram]
                    .iter()
                    .zip(&self.layer_multipliers[1..ngram])
                {
                    mixed ^= i64::from(shifted_p[h_pos]).wrapping_mul(mult_p);
                }
                for local_h in 0..cfg.heads_per_ngram {
                    let head = start_head + local_h;
                    let vocab = self.head_vocab_sizes[head] as i64;
                    let row_idx = mixed.rem_euclid(vocab) as usize + self.head_offsets[head];
                    row_indices.push(row_idx);
                }
            }
        }
        let mut embeddings = vec![0.0f32; seq_len * cfg.ple_embed_dim];
        self.table.read_rows_into(&row_indices, &mut embeddings)?;

        // 3. 共享输入融合投影（key_proj + value_proj 一次量化与一次线程池分发）、归一化与逐流门控注入
        let emb_arr = device.array(embeddings)?;
        let (key_proj_out, value_arr) =
            Linear::run_pair(&self.key_proj, &self.value_proj, &emb_arr)?;
        let key_normed = self.norm_key.run(key_proj_out)?.into_vec()?;
        let value = value_arr.into_vec()?;
        let query_normed = self.norm_query.run(hidden_states.clone())?.into_vec()?;

        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let mut gated_value = vec![0.0f32; seq_len * hc_hidden];

        for t in 0..seq_len {
            let v_row = &value[t * h..(t + 1) * h];
            for s in 0..hc {
                let base = t * hc_hidden + s * h;
                let k_slice = &key_normed[base..base + h];
                let q_slice = &query_normed[base..base + h];
                let dot: f32 = k_slice.iter().zip(q_slice).map(|(a, b)| a * b).sum();
                let g = dot * inv_sqrt_h;
                let signed_sqrt = g.abs().max(1e-6).sqrt() * sign_zero(g);
                let gate = sigmoid(signed_sqrt);
                let dst = &mut gated_value[base..base + h];
                for c in 0..h {
                    dst[c] = gate * v_row[c];
                }
            }
        }

        let gated_arr = device.array(gated_value.clone())?;
        let gated_normed = self.norm_conv.run(gated_arr)?;
        let conv_out = self
            .conv1d
            .run(&gated_normed, Some(&mut state.conv))?
            .into_vec()?;

        let mut output = gated_value;
        for (dst, src) in output.iter_mut().zip(conv_out) {
            *dst += src;
        }
        device.array(output)
    }
}

/// 与 PyTorch `torch.sign` 一致的符号函数（0 返回 0.0）。
#[inline]
fn sign_zero(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// 与 `modeling_qwen4_moe._shift_right_ignore_eos` 逐元素一致：在 EOS 后重置段起点，越过段首填 EOS。
fn shift_right_ignore_eos(tokens: &[u32], shift: usize, eos: u32) -> Vec<u32> {
    if shift == 0 {
        return tokens.to_vec();
    }
    let mut out = vec![eos; tokens.len()];
    let mut prev_eos: isize = -1;
    for (pos, &tok) in tokens.iter().enumerate() {
        let segment_start = (prev_eos + 1) as usize;
        let pos_in_seg = pos - segment_start;
        if pos_in_seg >= shift && pos >= shift {
            out[pos] = tokens[pos - shift];
        }
        if tok == eos {
            prev_eos = pos as isize;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;

    #[test]
    fn hash_multipliers_and_primes_are_deterministic() {
        assert_eq!(find_nth_prime_after(9, 1), 11);
        assert_eq!(find_nth_prime_after(9, 2), 13);
        let mults = build_layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(mults.len(), 3);
        for &m in &mults {
            assert!(m > 0 && m % 2 == 1);
        }
    }

    #[test]
    fn shift_right_resets_after_eos() {
        let eos = 99;
        let seq = [10, 20, eos, 30, 40, 50];
        assert_eq!(
            shift_right_ignore_eos(&seq, 1, eos),
            vec![eos, 10, 20, eos, 30, 40]
        );
        assert_eq!(
            shift_right_ignore_eos(&seq, 2, eos),
            vec![eos, eos, 10, eos, eos, 30]
        );
    }

    #[test]
    fn prefill_matches_incremental_decode_with_eos_boundary() {
        let cfg = PleConfig {
            hidden_size: 4,
            hc_count: 2,
            ple_embed_dim: 8,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 10,
            vocab_size: 64,
            ple_layer_index: 0,
            seed: 1234,
            eos_token_id: 2,
            rms_norm_eps: 1e-6,
        };
        // 4 个头：质数 11, 13, 17, 19，共 60 行，每行 2 维
        let total_rows = 11 + 13 + 17 + 19;
        let table = Arc::new(
            InMemoryNgramTable::new(total_rows, 2, test_values(total_rows * 2, 1)).unwrap(),
        );
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple = NgramPle::new(
            cfg,
            table,
            Linear::new(
                test_values(hc_hidden * cfg.ple_embed_dim, 2),
                None,
                hc_hidden,
                cfg.ple_embed_dim,
            )
            .unwrap(),
            Linear::new(
                test_values(cfg.hidden_size * cfg.ple_embed_dim, 3),
                None,
                cfg.hidden_size,
                cfg.ple_embed_dim,
            )
            .unwrap(),
            GroupedRmsNorm::new_zero_centered(test_values(hc_hidden, 4), cfg.hidden_size, 1e-6)
                .unwrap(),
            GroupedRmsNorm::new_zero_centered(test_values(hc_hidden, 5), cfg.hidden_size, 1e-6)
                .unwrap(),
            GroupedRmsNorm::new_zero_centered(test_values(hc_hidden, 6), cfg.hidden_size, 1e-6)
                .unwrap(),
            CausalDepthwiseConv1d::new(
                test_values(hc_hidden * cfg.ple_conv_kernel_size, 7),
                None,
                hc_hidden,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
                Activation::Silu,
            )
            .unwrap(),
        )
        .unwrap();

        let tokens = [5u32, 8, 12, 2, 7, 19, 3, 11];
        let hidden = test_values(tokens.len() * hc_hidden, 88);

        let mut full_state = ple.new_state();
        let full = ple
            .run(&Array::Host(hidden.clone()), &tokens, &mut full_state)
            .unwrap()
            .into_vec()
            .unwrap();

        let mut step_state = ple.new_state();
        let mut stepped = Vec::with_capacity(hidden.len());
        for (t, &tok) in tokens.iter().enumerate() {
            let h_t = hidden[t * hc_hidden..(t + 1) * hc_hidden].to_vec();
            stepped.extend(
                ple.run(&Array::Host(h_t), &[tok], &mut step_state)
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

        #[cfg(nncoss_gpu)]
        if let Ok(device) = Device::gpu()
            && device.bit_exact()
        {
            // 跨 EOS 的分块、逐步解码与整段一致，卷积窗口可随时移交 CPU。
            let mut state = ple.new_state();
            let mut actual = Vec::new();
            for range in [0..4, 4..5, 5..8] {
                let data = hidden[range.start * hc_hidden..range.end * hc_hidden].to_vec();
                let values = ple
                    .run(&device.array(data).unwrap(), &tokens[range], &mut state)
                    .unwrap();
                assert!(matches!(values, Array::Gpu(_)));
                actual.extend(values.into_vec().unwrap());
            }
            state.conv.sync_host().unwrap();
            assert_eq!(state.conv.as_slice(), full_state.conv.as_slice());
            assert_eq!(actual, full);

            // 强制包含带符号溢出的 64 位乘法及负余数。
            let mut signed = ple.clone();
            signed.layer_multipliers = vec![i64::MAX - 7, i64::MIN + 3, -327681];
            signed.gpu_hash_params = std::sync::OnceLock::new();
            let ids = [u32::MAX, 0x8000_0001, 2, 19, 4, 100000, 2, 90];
            let x = Array::Host(hidden);
            let expected = signed.run(&x, &ids, &mut signed.new_state()).unwrap();
            let gpu = signed
                .run_on(&x, &ids, &mut signed.new_state(), &device)
                .unwrap();
            assert_eq!(gpu.into_vec().unwrap(), expected.into_vec().unwrap());
        }
    }
}
