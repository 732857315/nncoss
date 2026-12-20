pub mod cli;
pub mod evolve;
pub mod package;
pub use package::{
    PackageTensorEdit, format_package_summary, resolve_tensor_group, scale_package_tensors,
};

use std::collections::{BTreeSet, HashSet};

use nncoss_llm::export::{F32Layer, WritePrecision, write_model};
use nncoss_llm::{Config, LAYER_COUNT_OFFSET, Model, TensorLayout, tensor_layout};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Mlp,
    Gate,
    KvHead,
    QHead,
    QNorm,
    KNorm,
    AttnNorm,
    FfnNorm,
    FinalNorm,
    QBias,
    KBias,
    VBias,
    Token,
    LmHead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sublayer {
    Attention,
    Mlp,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Edit {
    Scale {
        target: Target,
        #[serde(default)]
        layer: Option<usize>,
        #[serde(default)]
        index: Vec<usize>,
        factor: f32,
    },
    /// 删除整层（注意力与 MLP 一起删除），其余张量逐字节保留。
    /// 删除后层号重新从 0 连续编号，之后的改动使用新的层号。
    DropLayers { layers: Vec<usize> },
    /// 删去指定层的注意力或 MLP 子层：把输出投影（o_proj 或 down_proj）置零，残差直通。
    /// nncoss-llm 加载时发现输出投影全为零，会整块跳过该子层，因此能真正省下计算与读取。
    DropSublayer { part: Sublayer, layers: Vec<usize> },
    /// 复制指定层并插入到 `insert_at`（支持 f32 / INT8 / Q4 逐字节克隆），可选对新层的
    /// `o_proj` 与 `down_proj` 乘以 `output_scale`（如 `0.0` 或 `0.01` 实现近恒等平滑扩容）。
    DuplicateLayer {
        source: usize,
        insert_at: usize,
        #[serde(default = "default_one")]
        output_scale: f32,
    },
    /// 逐字节交换两层的位置（结构重排）。
    SwapLayers { first: usize, second: usize },
    /// 确定性微小扰动（`splitmix64` 三均匀叠加，均值 0、标准差约 `std`、严格可复现）：
    /// f32/bf16 直接加噪；Q4/INT8 乘性微调行/块缩放系数 `(1 + delta)`，不破坏打包码字。
    Perturb {
        target: Target,
        #[serde(default)]
        layer: Option<usize>,
        #[serde(default)]
        index: Vec<usize>,
        std: f32,
        #[serde(default = "default_seed")]
        seed: u64,
    },
}

fn default_one() -> f32 {
    1.0
}

fn default_seed() -> u64 {
    1
}

/// 跨平台确定性 `splitmix64` 伪随机数步进。
pub(crate) fn splitmix_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// 均值 0、标准差 1、有界在 `[-3, 3]` 内的确定性近似正态采样（Irwin-Hall n=3）。
pub(crate) fn unit_noise(state: &mut u64) -> f32 {
    let u = |s: &mut u64| ((splitmix_next(s) >> 40) as f32) / ((1u32 << 24) as f32);
    (u(state) + u(state) + u(state) - 1.5) * 2.0
}

pub struct ModelFile {
    bytes: Vec<u8>,
    config: Config,
    tensors: Vec<TensorLayout>,
}

pub(crate) fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
}

pub(crate) fn write_f32(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn read_bf16(bytes: &[u8], offset: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
    f32::from_bits(u32::from(bits) << 16)
}

/// IEEE 754 就近舍入到偶数（f32 → bf16）。
pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

pub(crate) fn write_bf16(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 2].copy_from_slice(&f32_to_bf16(value).to_le_bytes());
}

fn check_unique(indices: &[usize], label: &str) -> Result<(), String> {
    let mut seen = HashSet::with_capacity(indices.len());
    for &idx in indices {
        if !seen.insert(idx) {
            return Err(format!("{label} 中存在重复序号 {idx}"));
        }
    }
    Ok(())
}

impl ModelFile {
    pub fn parse(bytes: Vec<u8>) -> Result<Self, String> {
        let (config, tensors) = tensor_layout(&bytes).map_err(|error| error.to_string())?;
        let end = tensors
            .last()
            .map(|tensor| tensor.offset + tensor.byte_count)
            .unwrap_or(0);
        if end != bytes.len() {
            return Err(format!("模型长度 {} 与布局 {} 不一致", bytes.len(), end));
        }
        Ok(Self {
            bytes,
            config,
            tensors,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn tensors(&self) -> &[TensorLayout] {
        &self.tensors
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn find(&self, kind: &str, layer: Option<usize>) -> Result<TensorLayout, String> {
        self.tensors
            .iter()
            .find(|tensor| tensor.kind == kind && tensor.layer == layer)
            .cloned()
            .ok_or_else(|| match layer {
                Some(layer) => format!(
                    "第 {layer} 层没有 {kind}（模型共 {} 层）",
                    self.config.layer_count
                ),
                None => format!("模型没有 {kind}"),
            })
    }

    fn multiply(&mut self, offset: usize, factor: f32) {
        let value = read_f32(&self.bytes, offset) * factor;
        write_f32(&mut self.bytes, offset, value);
    }

    pub fn row_scale(&self, kind: &str, layer: Option<usize>, row: usize) -> Result<f32, String> {
        let tensor = self.find(kind, layer)?;
        if !tensor.quantized || row >= tensor.rows {
            return Err(format!("{kind} 不是 Q4 矩阵或行号越界"));
        }
        Ok(read_f32(&self.bytes, tensor.offset + row * 4))
    }

    fn scale_rows(
        &mut self,
        tensor: &TensorLayout,
        rows: &[usize],
        factor: f32,
    ) -> Result<usize, String> {
        check_unique(rows, tensor.kind)?;
        if let Some(row) = rows.iter().find(|&&row| row >= tensor.rows) {
            return Err(format!(
                "{} 只有 {} 行，第 {row} 行越界",
                tensor.kind, tensor.rows
            ));
        }
        if tensor.quantized && factor < 0.0 {
            return Err("Q4 矩阵的行缩放必须是非负数".to_string());
        }
        // 原子预检：先校验全部缩放结果有限，防止中途溢出留下半修改字节。
        if tensor.quantized {
            for &row in rows {
                let value = read_f32(&self.bytes, tensor.offset + row * 4) * factor;
                if !value.is_finite() {
                    return Err(format!("{} 第 {row} 行缩放后溢出（非有限值）", tensor.kind));
                }
            }
            for &row in rows {
                self.multiply(tensor.offset + row * 4, factor);
            }
            return Ok(rows.len());
        }
        if tensor.int8 {
            let block = self.config.int8_block;
            let blocks = tensor.columns.div_ceil(block);
            let scale_factor = factor.abs();
            for &row in rows {
                for b in 0..blocks {
                    let offset = tensor.offset + (row * blocks + b) * 4;
                    if !(read_f32(&self.bytes, offset) * scale_factor).is_finite() {
                        return Err(format!("{} 第 {row} 行第 {b} 块缩放后溢出", tensor.kind));
                    }
                }
            }
            let codes_base = tensor.offset + tensor.rows * blocks * 4;
            let row_stride = blocks * block;
            let mut changed = 0;
            for &row in rows {
                for b in 0..blocks {
                    let offset = tensor.offset + (row * blocks + b) * 4;
                    self.multiply(offset, scale_factor);
                    changed += 1;
                }
                let code_start = codes_base + row * row_stride;
                let code_slice = &mut self.bytes[code_start..code_start + row_stride];
                if factor == 0.0 {
                    code_slice.fill(0);
                } else if factor < 0.0 {
                    // 正常 INT8 码落在 [-127, 127]，对畸形 0x80 (-128) 使用 saturating_neg 防溢出。
                    for byte in code_slice.iter_mut() {
                        *byte = (*byte as i8).saturating_neg() as u8;
                    }
                }
            }
            return Ok(changed);
        }
        if tensor.bf16 {
            for &row in rows {
                for column in 0..tensor.columns {
                    let offset = tensor.offset + (row * tensor.columns + column) * 2;
                    let scaled = read_bf16(&self.bytes, offset) * factor;
                    if !scaled.is_finite()
                        || !f32::from_bits(u32::from(f32_to_bf16(scaled)) << 16).is_finite()
                    {
                        return Err(format!("{} 第 {row} 行 bf16 缩放后溢出", tensor.kind));
                    }
                }
            }
            let mut changed = 0;
            for &row in rows {
                for column in 0..tensor.columns {
                    let offset = tensor.offset + (row * tensor.columns + column) * 2;
                    let scaled = read_bf16(&self.bytes, offset) * factor;
                    write_bf16(&mut self.bytes, offset, scaled);
                }
                changed += tensor.columns;
            }
            return Ok(changed);
        }
        // f32 行主序。
        for &row in rows {
            for column in 0..tensor.columns {
                let offset = tensor.offset + (row * tensor.columns + column) * 4;
                if !(read_f32(&self.bytes, offset) * factor).is_finite() {
                    return Err(format!("{} 第 {row} 行缩放后溢出（非有限值）", tensor.kind));
                }
            }
        }
        let mut changed = 0;
        for &row in rows {
            for column in 0..tensor.columns {
                let offset = tensor.offset + (row * tensor.columns + column) * 4;
                self.multiply(offset, factor);
            }
            changed += tensor.columns;
        }
        Ok(changed)
    }

    /// 按列区间缩放矩阵（供 `Target::QHead` 改写 `o_proj` 的指定 Q 头输入列）。
    /// 支持 f32 以及块边界对齐的 INT8 矩阵（`head_dim` 为 32/64 整数倍时精确无损）。
    fn scale_column_ranges(
        &mut self,
        tensor: &TensorLayout,
        ranges: &[(usize, usize)],
        factor: f32,
    ) -> Result<usize, String> {
        if tensor.quantized {
            return Err(format!(
                "{} 是按行量化的 Q4 矩阵，不支持按列区间缩放（仅支持 f32 与块对齐的 INT8）",
                tensor.kind
            ));
        }
        for &(start, end) in ranges {
            if end > tensor.columns || start >= end {
                return Err(format!(
                    "{} 列区间 [{start}, {end}) 越界（共 {} 列）",
                    tensor.kind, tensor.columns
                ));
            }
        }
        if tensor.int8 {
            let block = self.config.int8_block;
            let blocks = tensor.columns.div_ceil(block);
            for &(start, end) in ranges {
                if start % block != 0 || end % block != 0 {
                    return Err(format!(
                        "{} 列区间 [{start}, {end}) 未按 INT8 块长 {block} 对齐",
                        tensor.kind
                    ));
                }
            }
            let scale_factor = factor.abs();
            for row in 0..tensor.rows {
                for &(start, end) in ranges {
                    for b in (start / block)..(end / block) {
                        let offset = tensor.offset + (row * blocks + b) * 4;
                        if !(read_f32(&self.bytes, offset) * scale_factor).is_finite() {
                            return Err(format!("{} 第 {row} 行第 {b} 块缩放后溢出", tensor.kind));
                        }
                    }
                }
            }
            let codes_base = tensor.offset + tensor.rows * blocks * 4;
            let row_stride = blocks * block;
            let mut changed = 0;
            for row in 0..tensor.rows {
                for &(start, end) in ranges {
                    for b in (start / block)..(end / block) {
                        let offset = tensor.offset + (row * blocks + b) * 4;
                        self.multiply(offset, scale_factor);
                        changed += 1;
                    }
                    let code_start = codes_base + row * row_stride + start;
                    let code_slice = &mut self.bytes[code_start..code_start + (end - start)];
                    if factor == 0.0 {
                        code_slice.fill(0);
                    } else if factor < 0.0 {
                        for byte in code_slice.iter_mut() {
                            *byte = (*byte as i8).saturating_neg() as u8;
                        }
                    }
                }
            }
            return Ok(changed);
        }
        // f32。
        for row in 0..tensor.rows {
            for &(start, end) in ranges {
                for col in start..end {
                    let offset = tensor.offset + (row * tensor.columns + col) * 4;
                    if !(read_f32(&self.bytes, offset) * factor).is_finite() {
                        return Err(format!("{} 第 {row} 行第 {col} 列缩放后溢出", tensor.kind));
                    }
                }
            }
        }
        let mut changed = 0;
        for row in 0..tensor.rows {
            for &(start, end) in ranges {
                for col in start..end {
                    let offset = tensor.offset + (row * tensor.columns + col) * 4;
                    self.multiply(offset, factor);
                    changed += 1;
                }
            }
        }
        Ok(changed)
    }

    fn scale_elements(
        &mut self,
        tensor: &TensorLayout,
        indices: &[usize],
        factor: f32,
    ) -> Result<usize, String> {
        check_unique(indices, tensor.kind)?;
        let length = tensor.rows * tensor.columns;
        if let Some(index) = indices.iter().find(|&&index| index >= length) {
            return Err(format!(
                "{} 只有 {length} 个元素，第 {index} 个越界",
                tensor.kind
            ));
        }
        for &index in indices {
            let offset = tensor.offset + index * 4;
            if !(read_f32(&self.bytes, offset) * factor).is_finite() {
                return Err(format!("{} 第 {index} 个元素缩放后溢出", tensor.kind));
            }
        }
        for &index in indices {
            let offset = tensor.offset + index * 4;
            self.multiply(offset, factor);
        }
        Ok(indices.len())
    }

    fn perturb_rows(
        &mut self,
        tensor: &TensorLayout,
        rows: &[usize],
        std: f32,
        seed: u64,
    ) -> Result<usize, String> {
        check_unique(rows, tensor.kind)?;
        if let Some(row) = rows.iter().find(|&&row| row >= tensor.rows) {
            return Err(format!(
                "{} 只有 {} 行，第 {row} 行越界",
                tensor.kind, tensor.rows
            ));
        }
        let mut rng = seed.max(1);
        // 原子两阶段：先校验全部扰动结果有限（含 bf16 舍入后）再批量落盘，避免中途溢出造成半修改。
        if tensor.quantized {
            let mut updates = Vec::with_capacity(rows.len());
            for &row in rows {
                let off = tensor.offset + row * 4;
                let factor = (1.0 + unit_noise(&mut rng) * std).max(1e-6);
                let val = read_f32(&self.bytes, off) * factor;
                if !val.is_finite() {
                    return Err(format!("{} 第 {row} 行扰动后溢出", tensor.kind));
                }
                updates.push((off, val));
            }
            for (off, val) in updates {
                write_f32(&mut self.bytes, off, val);
            }
            return Ok(rows.len());
        }
        if tensor.int8 {
            let blocks = tensor.columns.div_ceil(self.config.int8_block);
            let mut updates = Vec::with_capacity(rows.len() * blocks);
            for &row in rows {
                for b in 0..blocks {
                    let off = tensor.offset + (row * blocks + b) * 4;
                    let factor = (1.0 + unit_noise(&mut rng) * std).max(1e-6);
                    let val = read_f32(&self.bytes, off) * factor;
                    if !val.is_finite() {
                        return Err(format!("{} 第 {row} 行第 {b} 块扰动后溢出", tensor.kind));
                    }
                    updates.push((off, val));
                }
            }
            let changed = updates.len();
            for (off, val) in updates {
                write_f32(&mut self.bytes, off, val);
            }
            return Ok(changed);
        }
        if tensor.bf16 {
            let mut updates = Vec::with_capacity(rows.len() * tensor.columns);
            for &row in rows {
                for col in 0..tensor.columns {
                    let off = tensor.offset + (row * tensor.columns + col) * 2;
                    let val = read_bf16(&self.bytes, off) + unit_noise(&mut rng) * std;
                    if !val.is_finite()
                        || !f32::from_bits(u32::from(f32_to_bf16(val)) << 16).is_finite()
                    {
                        return Err(format!("{} 第 {row} 行 bf16 扰动后溢出", tensor.kind));
                    }
                    updates.push((off, val));
                }
            }
            let changed = updates.len();
            for (off, val) in updates {
                write_bf16(&mut self.bytes, off, val);
            }
            return Ok(changed);
        }
        let mut updates = Vec::with_capacity(rows.len() * tensor.columns);
        for &row in rows {
            for col in 0..tensor.columns {
                let off = tensor.offset + (row * tensor.columns + col) * 4;
                let val = read_f32(&self.bytes, off) + unit_noise(&mut rng) * std;
                if !val.is_finite() {
                    return Err(format!("{} 第 {row} 行扰动后溢出", tensor.kind));
                }
                updates.push((off, val));
            }
        }
        let changed = updates.len();
        for (off, val) in updates {
            write_f32(&mut self.bytes, off, val);
        }
        Ok(changed)
    }

    /// 按列区间扰动矩阵（与 `scale_column_ranges` 语义严格一致，供 `Target::QHead` 改写 `o_proj`）。
    fn perturb_column_ranges(
        &mut self,
        tensor: &TensorLayout,
        ranges: &[(usize, usize)],
        std: f32,
        seed: u64,
    ) -> Result<usize, String> {
        if tensor.quantized {
            return Err(format!(
                "{} 是按行量化的 Q4 矩阵，不支持按列区间扰动（仅支持 f32 与块对齐的 INT8）",
                tensor.kind
            ));
        }
        for &(start, end) in ranges {
            if end > tensor.columns || start >= end {
                return Err(format!(
                    "{} 列区间 [{start}, {end}) 越界（共 {} 列）",
                    tensor.kind, tensor.columns
                ));
            }
        }
        let mut rng = seed.max(1);
        if tensor.int8 {
            let block = self.config.int8_block;
            let blocks = tensor.columns.div_ceil(block);
            for &(start, end) in ranges {
                if start % block != 0 || end % block != 0 {
                    return Err(format!(
                        "{} 列区间 [{start}, {end}) 未按 INT8 块长 {block} 对齐",
                        tensor.kind
                    ));
                }
            }
            let mut updates = Vec::new();
            for row in 0..tensor.rows {
                for &(start, end) in ranges {
                    for b in (start / block)..(end / block) {
                        let off = tensor.offset + (row * blocks + b) * 4;
                        let factor = (1.0 + unit_noise(&mut rng) * std).max(1e-6);
                        let val = read_f32(&self.bytes, off) * factor;
                        if !val.is_finite() {
                            return Err(format!("{} 第 {row} 行第 {b} 块扰动后溢出", tensor.kind));
                        }
                        updates.push((off, val));
                    }
                }
            }
            let changed = updates.len();
            for (off, val) in updates {
                write_f32(&mut self.bytes, off, val);
            }
            return Ok(changed);
        }
        let mut updates = Vec::new();
        for row in 0..tensor.rows {
            for &(start, end) in ranges {
                for col in start..end {
                    let off = tensor.offset + (row * tensor.columns + col) * 4;
                    let val = read_f32(&self.bytes, off) + unit_noise(&mut rng) * std;
                    if !val.is_finite() {
                        return Err(format!("{} 第 {row} 行第 {col} 列扰动后溢出", tensor.kind));
                    }
                    updates.push((off, val));
                }
            }
        }
        let changed = updates.len();
        for (off, val) in updates {
            write_f32(&mut self.bytes, off, val);
        }
        Ok(changed)
    }

    fn perturb_elements(
        &mut self,
        tensor: &TensorLayout,
        indices: &[usize],
        std: f32,
        seed: u64,
    ) -> Result<usize, String> {
        check_unique(indices, tensor.kind)?;
        let length = tensor.rows * tensor.columns;
        if let Some(index) = indices.iter().find(|&&index| index >= length) {
            return Err(format!(
                "{} 只有 {length} 个元素，第 {index} 个越界",
                tensor.kind
            ));
        }
        let mut rng = seed.max(1);
        let mut updates = Vec::with_capacity(indices.len());
        for &index in indices {
            let off = tensor.offset + index * 4;
            let val = read_f32(&self.bytes, off) + unit_noise(&mut rng) * std;
            if !val.is_finite() {
                return Err(format!("{} 第 {index} 个元素扰动后溢出", tensor.kind));
            }
            updates.push((off, val));
        }
        for (off, val) in updates {
            write_f32(&mut self.bytes, off, val);
        }
        Ok(indices.len())
    }

    /// 删除指定的层，返回被删除的数值个数。
    fn drop_layers(&mut self, layers: &[usize]) -> Result<usize, String> {
        let count = self.config.layer_count;
        if layers.is_empty() {
            return Err("没有指定要删除的层".to_string());
        }
        check_unique(layers, "layers")?;
        if let Some(layer) = layers.iter().find(|&&layer| layer >= count) {
            return Err(format!("模型只有 {count} 层，第 {layer} 层越界"));
        }
        let removed: BTreeSet<usize> = layers.iter().copied().collect();
        if removed.len() >= count {
            return Err("至少要保留一层".to_string());
        }
        let header = self
            .tensors
            .first()
            .map_or(self.bytes.len(), |tensor| tensor.offset);
        let mut bytes = self.bytes[..header].to_vec();
        let kept = u32::try_from(count - removed.len()).map_err(|error| error.to_string())?;
        bytes[LAYER_COUNT_OFFSET..LAYER_COUNT_OFFSET + 4].copy_from_slice(&kept.to_le_bytes());
        let mut values = 0;
        for tensor in &self.tensors {
            if tensor.layer.is_some_and(|layer| removed.contains(&layer)) {
                values += tensor.rows * tensor.columns;
            } else {
                bytes.extend_from_slice(
                    &self.bytes[tensor.offset..tensor.offset + tensor.byte_count],
                );
            }
        }
        *self = Self::parse(bytes)?;
        Ok(values)
    }

    /// 收集每一层对应的原始张量字节切片列表（按文件中出现顺序）。
    fn rebuild_layers(&mut self, order: &[usize]) -> Result<usize, String> {
        let count = self.config.layer_count;
        if order.is_empty() {
            return Err("至少要保留一层".to_string());
        }
        if let Some(&layer) = order.iter().find(|&&l| l >= count) {
            return Err(format!("模型只有 {count} 层，第 {layer} 层越界"));
        }
        let header = self
            .tensors
            .first()
            .map_or(self.bytes.len(), |tensor| tensor.offset);
        let mut bytes = self.bytes[..header].to_vec();
        let new_count = u32::try_from(order.len()).map_err(|error| error.to_string())?;
        bytes[LAYER_COUNT_OFFSET..LAYER_COUNT_OFFSET + 4].copy_from_slice(&new_count.to_le_bytes());

        let first_layer_pos = self
            .tensors
            .iter()
            .position(|t| t.layer.is_some())
            .unwrap_or(self.tensors.len());
        let last_layer_pos = self
            .tensors
            .iter()
            .rposition(|t| t.layer.is_some())
            .map_or(first_layer_pos, |p| p + 1);

        for tensor in &self.tensors[..first_layer_pos] {
            bytes.extend_from_slice(&self.bytes[tensor.offset..tensor.offset + tensor.byte_count]);
        }
        let mut per_layer: Vec<Vec<&TensorLayout>> = vec![Vec::new(); count];
        for tensor in &self.tensors[first_layer_pos..last_layer_pos] {
            if let Some(l) = tensor.layer {
                per_layer[l].push(tensor);
            }
        }
        let mut copied_values = 0usize;
        for &src in order {
            for tensor in &per_layer[src] {
                bytes.extend_from_slice(
                    &self.bytes[tensor.offset..tensor.offset + tensor.byte_count],
                );
                copied_values += tensor.rows * tensor.columns;
            }
        }
        for tensor in &self.tensors[last_layer_pos..] {
            bytes.extend_from_slice(&self.bytes[tensor.offset..tensor.offset + tensor.byte_count]);
        }
        *self = Self::parse(bytes)?;
        Ok(copied_values)
    }

    fn duplicate_layer(
        &mut self,
        source: usize,
        insert_at: usize,
        output_scale: f32,
    ) -> Result<usize, String> {
        let count = self.config.layer_count;
        if source >= count {
            return Err(format!("模型只有 {count} 层，source={source} 越界"));
        }
        if insert_at > count {
            return Err(format!("insert_at={insert_at} 超过当前层数 {count}"));
        }
        if !output_scale.is_finite() {
            return Err("output_scale 必须是有限数".to_string());
        }
        if self.config.quantized && output_scale < 0.0 {
            return Err("Q4 模型的 output_scale 必须是非负数".to_string());
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.insert(insert_at, source);
        // 在副本上原子执行重排与输出缩放，避免 output_scale 溢出后留下半修改的额外层。
        let mut staged = Self::parse(self.bytes.clone())?;
        let values = staged.rebuild_layers(&order)?;
        if (output_scale - 1.0).abs() > 0.0 {
            for kind in ["o_proj", "down_proj"] {
                let tensor = staged.find(kind, Some(insert_at))?;
                let rows: Vec<usize> = (0..tensor.rows).collect();
                staged.scale_rows(&tensor, &rows, output_scale)?;
            }
        }
        *self = staged;
        Ok(values)
    }

    fn swap_layers(&mut self, first: usize, second: usize) -> Result<usize, String> {
        let count = self.config.layer_count;
        if first >= count || second >= count {
            return Err(format!(
                "模型只有 {count} 层，交换下标 ({first}, {second}) 越界"
            ));
        }
        if first == second {
            return Ok(0);
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.swap(first, second);
        self.rebuild_layers(&order)
    }

    /// 把指定层子层的输出投影整体置零，返回被置零的行／块／数值个数。
    fn drop_sublayers(&mut self, part: Sublayer, layers: &[usize]) -> Result<usize, String> {
        if layers.is_empty() {
            return Err("没有指定层".to_string());
        }
        check_unique(layers, "layers")?;
        let kind = match part {
            Sublayer::Attention => "o_proj",
            Sublayer::Mlp => "down_proj",
        };
        let tensors = layers
            .iter()
            .map(|&layer| self.find(kind, Some(layer)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut changed = 0;
        for tensor in &tensors {
            let rows: Vec<usize> = (0..tensor.rows).collect();
            changed += self.scale_rows(tensor, &rows, 0.0)?;
        }
        Ok(changed)
    }

    pub fn apply(&mut self, edit: &Edit) -> Result<usize, String> {
        let (target, layer, index, factor) = match edit {
            Edit::DropLayers { layers } => return self.drop_layers(layers),
            Edit::DropSublayer { part, layers } => return self.drop_sublayers(*part, layers),
            Edit::DuplicateLayer {
                source,
                insert_at,
                output_scale,
            } => return self.duplicate_layer(*source, *insert_at, *output_scale),
            Edit::SwapLayers { first, second } => return self.swap_layers(*first, *second),
            Edit::Perturb {
                target,
                layer,
                index,
                std,
                seed,
            } => return self.apply_perturb(*target, *layer, index, *std, *seed),
            Edit::Scale {
                target,
                layer,
                index,
                factor,
            } => (target, layer, index, *factor),
        };
        if !factor.is_finite() {
            return Err("缩放因子必须是有限数".to_string());
        }
        let layered =
            |layer: &Option<usize>| layer.ok_or_else(|| format!("{target:?} 需要指定 layer"));
        let all = |count: usize| -> Vec<usize> {
            if index.is_empty() {
                (0..count).collect()
            } else {
                index.clone()
            }
        };
        match target {
            Target::Mlp => {
                let tensor = self.find("up_proj", Some(layered(layer)?))?;
                self.scale_rows(&tensor, &all(tensor.rows), factor)
            }
            Target::Gate => {
                let tensor = self.find("gate_proj", Some(layered(layer)?))?;
                self.scale_rows(&tensor, &all(tensor.rows), factor)
            }
            Target::KvHead => {
                let tensor = self.find("v_proj", Some(layered(layer)?))?;
                let width = self.config.head_dim;
                let heads = all(self.config.kv_head_count);
                check_unique(&heads, "kv_head")?;
                if let Some(head) = heads
                    .iter()
                    .find(|&&head| head >= self.config.kv_head_count)
                {
                    return Err(format!(
                        "模型只有 {} 个 KV 头，第 {head} 个越界",
                        self.config.kv_head_count
                    ));
                }
                let rows: Vec<usize> = heads
                    .iter()
                    .flat_map(|head| head * width..(head + 1) * width)
                    .collect();
                self.scale_rows(&tensor, &rows, factor)
            }
            Target::QHead => {
                let tensor = self.find("o_proj", Some(layered(layer)?))?;
                let width = self.config.head_dim;
                let heads = all(self.config.head_count);
                check_unique(&heads, "q_head")?;
                if let Some(head) = heads.iter().find(|&&head| head >= self.config.head_count) {
                    return Err(format!(
                        "模型只有 {} 个 Q 头，第 {head} 个越界",
                        self.config.head_count
                    ));
                }
                let ranges: Vec<(usize, usize)> = heads
                    .iter()
                    .map(|head| (head * width, (head + 1) * width))
                    .collect();
                self.scale_column_ranges(&tensor, &ranges, factor)
            }
            Target::Token => {
                let tensor = self.find("embed_tokens", None)?;
                self.scale_rows(&tensor, &all(tensor.rows), factor)
            }
            Target::LmHead => {
                if self.config.tied_embeddings {
                    return Err(
                        "该模型共享 embed_tokens 与 lm_head；请改用 target=\"token\"".to_string(),
                    );
                }
                let tensor = self.find("lm_head", None)?;
                self.scale_rows(&tensor, &all(tensor.rows), factor)
            }
            Target::QNorm
            | Target::KNorm
            | Target::AttnNorm
            | Target::FfnNorm
            | Target::QBias
            | Target::KBias
            | Target::VBias => {
                let kind = match target {
                    Target::QNorm => "q_norm",
                    Target::KNorm => "k_norm",
                    Target::AttnNorm => "input_layernorm",
                    Target::FfnNorm => "post_attention_layernorm",
                    Target::QBias => "q_bias",
                    Target::KBias => "k_bias",
                    _ => "v_bias",
                };
                let tensor = self.find(kind, Some(layered(layer)?))?;
                self.scale_elements(&tensor, &all(tensor.rows * tensor.columns), factor)
            }
            Target::FinalNorm => {
                let tensor = self.find("norm", None)?;
                self.scale_elements(&tensor, &all(tensor.rows * tensor.columns), factor)
            }
        }
    }

    fn apply_perturb(
        &mut self,
        target: Target,
        layer: Option<usize>,
        index: &[usize],
        std: f32,
        seed: u64,
    ) -> Result<usize, String> {
        if !std.is_finite() || std < 0.0 {
            return Err("扰动标准差 std 必须是非负有限数".to_string());
        }
        if std == 0.0 {
            return Ok(0);
        }
        let layered = || layer.ok_or_else(|| format!("{target:?} 需要指定 layer"));
        let all = |count: usize| -> Vec<usize> {
            if index.is_empty() {
                (0..count).collect()
            } else {
                index.to_vec()
            }
        };
        match target {
            Target::Mlp => {
                let t = self.find("up_proj", Some(layered()?))?;
                self.perturb_rows(&t, &all(t.rows), std, seed)
            }
            Target::Gate => {
                let t = self.find("gate_proj", Some(layered()?))?;
                self.perturb_rows(&t, &all(t.rows), std, seed)
            }
            Target::KvHead => {
                let t = self.find("v_proj", Some(layered()?))?;
                let width = self.config.head_dim;
                let heads = all(self.config.kv_head_count);
                check_unique(&heads, "kv_head")?;
                if let Some(h) = heads.iter().find(|&&h| h >= self.config.kv_head_count) {
                    return Err(format!("KV 头 {h} 越界"));
                }
                let rows: Vec<usize> = heads
                    .iter()
                    .flat_map(|h| h * width..(h + 1) * width)
                    .collect();
                self.perturb_rows(&t, &rows, std, seed)
            }
            Target::QHead => {
                let t = self.find("o_proj", Some(layered()?))?;
                let width = self.config.head_dim;
                let heads = all(self.config.head_count);
                check_unique(&heads, "q_head")?;
                if let Some(h) = heads.iter().find(|&&h| h >= self.config.head_count) {
                    return Err(format!("Q 头 {h} 越界"));
                }
                let ranges: Vec<(usize, usize)> =
                    heads.iter().map(|h| (h * width, (h + 1) * width)).collect();
                self.perturb_column_ranges(&t, &ranges, std, seed)
            }
            Target::Token => {
                let t = self.find("embed_tokens", None)?;
                self.perturb_rows(&t, &all(t.rows), std, seed)
            }
            Target::LmHead => {
                if self.config.tied_embeddings {
                    return Err("共享嵌入模型请改用 target=\"token\"".into());
                }
                let t = self.find("lm_head", None)?;
                self.perturb_rows(&t, &all(t.rows), std, seed)
            }
            Target::QNorm
            | Target::KNorm
            | Target::AttnNorm
            | Target::FfnNorm
            | Target::QBias
            | Target::KBias
            | Target::VBias => {
                let kind = match target {
                    Target::QNorm => "q_norm",
                    Target::KNorm => "k_norm",
                    Target::AttnNorm => "input_layernorm",
                    Target::FfnNorm => "post_attention_layernorm",
                    Target::QBias => "q_bias",
                    Target::KBias => "k_bias",
                    _ => "v_bias",
                };
                let t = self.find(kind, Some(layered()?))?;
                self.perturb_elements(&t, &all(t.rows * t.columns), std, seed)
            }
            Target::FinalNorm => {
                let t = self.find("norm", None)?;
                self.perturb_elements(&t, &all(t.rows * t.columns), std, seed)
            }
        }
    }
}

/// 单个张量的差异统计（`nncoss-edit diff`）。
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TensorDiff {
    pub layer: Option<usize>,
    pub kind: String,
    pub total: usize,
    pub changed: usize,
    pub max_abs: f32,
    pub l2: f64,
}

fn check_compatible_architecture(a: &Config, b: &Config) -> Result<(), String> {
    if a.vocab_size != b.vocab_size
        || a.hidden_size != b.hidden_size
        || a.intermediate_size != b.intermediate_size
        || a.layer_count != b.layer_count
        || a.head_count != b.head_count
        || a.kv_head_count != b.kv_head_count
        || a.head_dim != b.head_dim
        || a.tied_embeddings != b.tied_embeddings
        || a.qkv_bias != b.qkv_bias
        || a.qk_norm != b.qk_norm
    {
        return Err("两个模型的结构尺寸或可选层配置不一致，无法对比或合并".to_string());
    }
    Ok(())
}

fn diff_slice(layer: Option<usize>, kind: &str, a: &[f32], b: &[f32]) -> TensorDiff {
    let mut changed = 0usize;
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f64;
    for (&va, &vb) in a.iter().zip(b) {
        let d = (va - vb).abs();
        if d > 0.0 {
            changed += 1;
            max_abs = max_abs.max(d);
            sum_sq += f64::from(d) * f64::from(d);
        }
    }
    TensorDiff {
        layer,
        kind: kind.to_string(),
        total: a.len(),
        changed,
        max_abs,
        l2: sum_sq.sqrt(),
    }
}

/// 逐张量对比两个同结构模型（自动统一还原 f32／Q4／INT8／bf16 权重）。
pub fn diff_models(a: &ModelFile, b: &ModelFile) -> Result<Vec<TensorDiff>, String> {
    check_compatible_architecture(a.config(), b.config())?;
    let ma = Model::from_bytes(a.bytes()).map_err(|error| error.to_string())?;
    let mb = Model::from_bytes(b.bytes()).map_err(|error| error.to_string())?;
    let mut diffs = Vec::new();
    diffs.push(diff_slice(
        None,
        "embed_tokens",
        &ma.embedding().to_f32(),
        &mb.embedding().to_f32(),
    ));
    for idx in 0..a.config().layer_count {
        let (la, lb) = (ma.layer(idx), mb.layer(idx));
        diffs.push(diff_slice(
            Some(idx),
            "input_layernorm",
            la.attn_norm,
            lb.attn_norm,
        ));
        diffs.push(diff_slice(
            Some(idx),
            "q_proj",
            &la.q.to_f32(),
            &lb.q.to_f32(),
        ));
        diffs.push(diff_slice(
            Some(idx),
            "k_proj",
            &la.k.to_f32(),
            &lb.k.to_f32(),
        ));
        diffs.push(diff_slice(
            Some(idx),
            "v_proj",
            &la.v.to_f32(),
            &lb.v.to_f32(),
        ));
        if let (Some(qa), Some(qb)) = (la.q_bias, lb.q_bias) {
            diffs.push(diff_slice(Some(idx), "q_bias", qa, qb));
        }
        if let (Some(ka), Some(kb)) = (la.k_bias, lb.k_bias) {
            diffs.push(diff_slice(Some(idx), "k_bias", ka, kb));
        }
        if let (Some(va), Some(vb)) = (la.v_bias, lb.v_bias) {
            diffs.push(diff_slice(Some(idx), "v_bias", va, vb));
        }
        if let (Some(qa), Some(qb)) = (la.q_norm, lb.q_norm) {
            diffs.push(diff_slice(Some(idx), "q_norm", qa, qb));
        }
        if let (Some(ka), Some(kb)) = (la.k_norm, lb.k_norm) {
            diffs.push(diff_slice(Some(idx), "k_norm", ka, kb));
        }
        diffs.push(diff_slice(
            Some(idx),
            "o_proj",
            &la.o.to_f32(),
            &lb.o.to_f32(),
        ));
        diffs.push(diff_slice(
            Some(idx),
            "post_attention_layernorm",
            la.ffn_norm,
            lb.ffn_norm,
        ));
        diffs.push(diff_slice(
            Some(idx),
            "gate_proj",
            &la.gate.to_f32(),
            &lb.gate.to_f32(),
        ));
        diffs.push(diff_slice(
            Some(idx),
            "up_proj",
            &la.up.to_f32(),
            &lb.up.to_f32(),
        ));
        diffs.push(diff_slice(
            Some(idx),
            "down_proj",
            &la.down.to_f32(),
            &lb.down.to_f32(),
        ));
    }
    diffs.push(diff_slice(None, "norm", ma.final_norm(), mb.final_norm()));
    if !a.config().tied_embeddings {
        diffs.push(diff_slice(
            None,
            "lm_head",
            &ma.lm_head().to_f32(),
            &mb.lm_head().to_f32(),
        ));
    }
    Ok(diffs)
}

fn blend(a: &[f32], b: &[f32], alpha: f32) -> Vec<f32> {
    let keep = 1.0 - alpha;
    a.iter()
        .zip(b)
        .map(|(&va, &vb)| keep * va + alpha * vb)
        .collect()
}

struct OwnedLayer {
    attn_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    o: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

/// 线性合并两个同结构模型：`(1 - alpha) · A + alpha · B`，写出指定精度（f32 或 INT8）的解码器字节。
pub fn merge_models(
    a: &ModelFile,
    b: &ModelFile,
    alpha: f32,
    precision: WritePrecision,
) -> Result<Vec<u8>, String> {
    if !alpha.is_finite() {
        return Err("alpha 必须是有限数".to_string());
    }
    check_compatible_architecture(a.config(), b.config())?;
    let ma = Model::from_bytes(a.bytes()).map_err(|error| error.to_string())?;
    let mb = Model::from_bytes(b.bytes()).map_err(|error| error.to_string())?;
    let embedding = blend(&ma.embedding().to_f32(), &mb.embedding().to_f32(), alpha);
    let owned_layers: Vec<OwnedLayer> = (0..a.config().layer_count)
        .map(|idx| {
            let (la, lb) = (ma.layer(idx), mb.layer(idx));
            OwnedLayer {
                attn_norm: blend(la.attn_norm, lb.attn_norm, alpha),
                q: blend(&la.q.to_f32(), &lb.q.to_f32(), alpha),
                k: blend(&la.k.to_f32(), &lb.k.to_f32(), alpha),
                v: blend(&la.v.to_f32(), &lb.v.to_f32(), alpha),
                q_bias: la.q_bias.zip(lb.q_bias).map(|(x, y)| blend(x, y, alpha)),
                k_bias: la.k_bias.zip(lb.k_bias).map(|(x, y)| blend(x, y, alpha)),
                v_bias: la.v_bias.zip(lb.v_bias).map(|(x, y)| blend(x, y, alpha)),
                q_norm: la.q_norm.zip(lb.q_norm).map(|(x, y)| blend(x, y, alpha)),
                k_norm: la.k_norm.zip(lb.k_norm).map(|(x, y)| blend(x, y, alpha)),
                o: blend(&la.o.to_f32(), &lb.o.to_f32(), alpha),
                ffn_norm: blend(la.ffn_norm, lb.ffn_norm, alpha),
                gate: blend(&la.gate.to_f32(), &lb.gate.to_f32(), alpha),
                up: blend(&la.up.to_f32(), &lb.up.to_f32(), alpha),
                down: blend(&la.down.to_f32(), &lb.down.to_f32(), alpha),
            }
        })
        .collect();
    let final_norm = blend(ma.final_norm(), mb.final_norm(), alpha);
    let lm_head = (!a.config().tied_embeddings)
        .then(|| blend(&ma.lm_head().to_f32(), &mb.lm_head().to_f32(), alpha));
    let mut config = a.config().clone();
    config.quantized = false;
    config.int8 = false;
    config.int8_block = 0;
    config.int8_embeddings = false;
    config.bf16_embeddings = false;
    let layers: Vec<F32Layer<'_>> = owned_layers
        .iter()
        .map(|layer| F32Layer {
            attn_norm: &layer.attn_norm,
            q: &layer.q,
            k: &layer.k,
            v: &layer.v,
            q_bias: layer.q_bias.as_deref(),
            k_bias: layer.k_bias.as_deref(),
            v_bias: layer.v_bias.as_deref(),
            q_norm: layer.q_norm.as_deref(),
            k_norm: layer.k_norm.as_deref(),
            o: &layer.o,
            ffn_norm: &layer.ffn_norm,
            gate: &layer.gate,
            up: &layer.up,
            down: &layer.down,
        })
        .collect();
    let mut bytes = Vec::new();
    write_model(
        &config,
        &embedding,
        &layers,
        &final_norm,
        lm_head.as_deref(),
        precision,
        &mut bytes,
    )
    .map_err(|error| error.to_string())?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nncoss_llm::Model;

    const FIXTURE: &[u8] = include_bytes!("../../nncoss-llm/tests/fixtures/tiny_v1.nncossllm");
    const FLAGS_OFFSET: usize = 48;

    fn values(file: &ModelFile, kind: &str, layer: Option<usize>) -> Vec<f32> {
        let tensor = file.find(kind, layer).unwrap();
        (0..tensor.rows * tensor.columns)
            .map(|index| read_f32(&file.bytes, tensor.offset + index * 4))
            .collect()
    }

    fn quantized() -> ModelFile {
        let mut header = FIXTURE[..64].to_vec();
        let flags =
            u32::from_le_bytes(header[FLAGS_OFFSET..FLAGS_OFFSET + 4].try_into().unwrap()) | 8;
        header[FLAGS_OFFSET..FLAGS_OFFSET + 4].copy_from_slice(&flags.to_le_bytes());
        let (_, tensors) = tensor_layout(&header).unwrap();
        let last = tensors.last().unwrap();
        let mut bytes = header;
        bytes.resize(last.offset + last.byte_count, 0);
        for tensor in &tensors {
            let count = if tensor.quantized {
                tensor.rows
            } else {
                tensor.rows * tensor.columns
            };
            for index in 0..count {
                write_f32(&mut bytes, tensor.offset + index * 4, 1.0);
            }
        }
        ModelFile::parse(bytes).unwrap()
    }

    #[test]
    fn f32_mlp_and_kv_edits_change_only_the_selected_rows() {
        let mut file = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        let before = values(&file, "up_proj", Some(0));
        let columns = file.config().hidden_size;
        let edit = Edit::Scale {
            target: Target::Mlp,
            layer: Some(0),
            index: vec![3],
            factor: 0.0,
        };
        assert_eq!(file.apply(&edit).unwrap(), columns);
        let after = values(&file, "up_proj", Some(0));
        for (index, (old, new)) in before.iter().zip(&after).enumerate() {
            let expected = if index / columns == 3 { 0.0 } else { *old };
            assert_eq!(*new, expected);
        }
        let v_before = values(&file, "v_proj", Some(0));
        let edit = Edit::Scale {
            target: Target::KvHead,
            layer: Some(0),
            index: vec![0],
            factor: 2.0,
        };
        assert_eq!(file.apply(&edit).unwrap(), file.config().head_dim * columns);
        let v_after = values(&file, "v_proj", Some(0));
        for (old, new) in v_before
            .iter()
            .zip(&v_after)
            .take(file.config().head_dim * columns)
        {
            assert_eq!(*new, old * 2.0);
        }
        Model::from_bytes(file.bytes()).unwrap();
    }

    #[test]
    fn norm_edits_scale_single_elements() {
        let mut file = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        let before = values(&file, "k_norm", Some(0));
        let edit: Edit = serde_json::from_str(
            r#"{"op": "scale", "target": "k_norm", "layer": 0, "index": [1], "factor": 0.5}"#,
        )
        .unwrap();
        assert_eq!(file.apply(&edit).unwrap(), 1);
        let after = values(&file, "k_norm", Some(0));
        assert_eq!(after[0], before[0]);
        assert_eq!(after[1], before[1] * 0.5);
        let edit: Edit =
            serde_json::from_str(r#"{"op": "scale", "target": "final_norm", "factor": 2.0}"#)
                .unwrap();
        assert_eq!(file.apply(&edit).unwrap(), file.config().hidden_size);
    }

    #[test]
    fn invalid_edits_are_rejected_without_changes() {
        let mut file = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        let original = file.bytes().to_vec();
        let cases = [
            Edit::Scale {
                target: Target::Mlp,
                layer: None,
                index: vec![0],
                factor: 1.0,
            },
            Edit::Scale {
                target: Target::Mlp,
                layer: Some(7),
                index: vec![0],
                factor: 1.0,
            },
            Edit::Scale {
                target: Target::Mlp,
                layer: Some(0),
                index: vec![99],
                factor: 1.0,
            },
            Edit::Scale {
                target: Target::KvHead,
                layer: Some(0),
                index: vec![5],
                factor: 1.0,
            },
            Edit::Scale {
                target: Target::Mlp,
                layer: Some(0),
                index: vec![0],
                factor: f32::NAN,
            },
        ];
        for edit in &cases {
            assert!(file.apply(edit).is_err(), "{edit:?}");
        }
        assert_eq!(file.bytes(), original.as_slice());
        assert!(ModelFile::parse(FIXTURE[..FIXTURE.len() - 4].to_vec()).is_err());
    }

    /// 把单层的测试模型复制成多层，并给每层的 Norm 乘上不同系数，使各层内容互不相同。
    fn layered(file: &ModelFile, count: usize) -> ModelFile {
        let tensors = file.tensors();
        let first = tensors
            .iter()
            .position(|tensor| tensor.layer.is_some())
            .unwrap();
        let last = tensors
            .iter()
            .rposition(|tensor| tensor.layer.is_some())
            .unwrap();
        let copy = |bytes: &mut Vec<u8>, tensor: &TensorLayout| {
            bytes.extend_from_slice(&file.bytes()[tensor.offset..tensor.offset + tensor.byte_count])
        };
        let mut bytes = file.bytes()[..tensors[0].offset].to_vec();
        bytes[LAYER_COUNT_OFFSET..LAYER_COUNT_OFFSET + 4]
            .copy_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
        tensors[..first]
            .iter()
            .for_each(|tensor| copy(&mut bytes, tensor));
        for _ in 0..count {
            tensors[first..=last]
                .iter()
                .for_each(|tensor| copy(&mut bytes, tensor));
        }
        tensors[last + 1..]
            .iter()
            .for_each(|tensor| copy(&mut bytes, tensor));
        let mut result = ModelFile::parse(bytes).unwrap();
        for layer in 0..count {
            for target in [Target::AttnNorm, Target::FfnNorm] {
                let edit = Edit::Scale {
                    target,
                    layer: Some(layer),
                    index: Vec::new(),
                    factor: (layer + 2) as f32,
                };
                result.apply(&edit).unwrap();
            }
        }
        result
    }

    #[test]
    fn dropping_layers_keeps_the_other_tensors_byte_for_byte() {
        let base = [ModelFile::parse(FIXTURE.to_vec()).unwrap(), quantized()];
        for mut file in base.iter().map(|file| layered(file, 4)) {
            let original = ModelFile::parse(file.bytes().to_vec()).unwrap();
            let edit: Edit =
                serde_json::from_str(r#"{"op": "drop_layers", "layers": [2, 0]}"#).unwrap();
            let removed = file.apply(&edit).unwrap();
            assert_eq!(file.config().layer_count, 2);
            Model::from_bytes(file.bytes()).unwrap();
            let slice = |model: &ModelFile, tensor: &TensorLayout| {
                model.bytes()[tensor.offset..tensor.offset + tensor.byte_count].to_vec()
            };
            let mut expected_removed = 0;
            for tensor in original.tensors() {
                let moved = match tensor.layer {
                    Some(0 | 2) => {
                        expected_removed += tensor.rows * tensor.columns;
                        continue;
                    }
                    Some(1) => Some(0),
                    Some(3) => Some(1),
                    other => other,
                };
                let target = file.find(tensor.kind, moved).unwrap();
                assert_eq!(
                    slice(&original, tensor),
                    slice(&file, &target),
                    "{}",
                    tensor.kind
                );
            }
            assert_eq!(removed, expected_removed);
            assert_ne!(
                slice(&file, &file.find("input_layernorm", Some(0)).unwrap()),
                slice(&file, &file.find("input_layernorm", Some(1)).unwrap())
            );
            for layers in [vec![], vec![1, 2], vec![0, 1]] {
                let before = file.bytes().to_vec();
                assert!(file.apply(&Edit::DropLayers { layers }).is_err());
                assert_eq!(file.bytes(), before.as_slice());
            }
        }
    }

    #[test]
    fn dropping_sublayers_zeroes_their_output_projection() {
        for mut file in [ModelFile::parse(FIXTURE.to_vec()).unwrap(), quantized()] {
            let original = ModelFile::parse(file.bytes().to_vec()).unwrap();
            let edit: Edit =
                serde_json::from_str(r#"{"op": "drop_sublayer", "part": "mlp", "layers": [0]}"#)
                    .unwrap();
            file.apply(&edit).unwrap();
            let down = file.find("down_proj", Some(0)).unwrap();
            let zeroed = if down.quantized {
                down.rows
            } else {
                down.rows * down.columns
            };
            for index in 0..zeroed {
                assert_eq!(read_f32(file.bytes(), down.offset + index * 4), 0.0);
            }
            let attention = Edit::DropSublayer {
                part: Sublayer::Attention,
                layers: vec![0],
            };
            file.apply(&attention).unwrap();
            let o_proj = file.find("o_proj", Some(0)).unwrap();
            assert_eq!(read_f32(file.bytes(), o_proj.offset), 0.0);
            for tensor in original.tensors() {
                if tensor.kind != "down_proj" && tensor.kind != "o_proj" {
                    let range = tensor.offset..tensor.offset + tensor.byte_count;
                    assert_eq!(&file.bytes()[range.clone()], &original.bytes()[range]);
                }
            }
            Model::from_bytes(file.bytes()).unwrap();
            let before = file.bytes().to_vec();
            for layers in [vec![], vec![5]] {
                assert!(
                    file.apply(&Edit::DropSublayer {
                        part: Sublayer::Mlp,
                        layers
                    })
                    .is_err()
                );
            }
            assert_eq!(file.bytes(), before.as_slice());
        }
    }

    #[test]
    fn q4_edits_rewrite_row_scales_and_keep_the_model_loadable() {
        let mut file = quantized();
        Model::from_bytes(file.bytes()).unwrap();
        let edit = Edit::Scale {
            target: Target::Mlp,
            layer: Some(0),
            index: vec![2, 5],
            factor: 0.25,
        };
        assert_eq!(file.apply(&edit).unwrap(), 2);
        assert_eq!(file.row_scale("up_proj", Some(0), 2).unwrap(), 0.25);
        assert_eq!(file.row_scale("up_proj", Some(0), 1).unwrap(), 1.0);
        let negative = Edit::Scale {
            target: Target::KvHead,
            layer: Some(0),
            index: vec![0],
            factor: -1.0,
        };
        assert!(file.apply(&negative).is_err());
        Model::from_bytes(file.bytes()).unwrap();
    }

    #[test]
    fn int8_and_bf16_models_support_row_column_and_sublayer_edits() {
        use nncoss_llm::RopeMode;
        use nncoss_llm::synthetic::SyntheticSpec;

        let spec = SyntheticSpec {
            vocab: 32,
            hidden: 128,
            intermediate: 256,
            layers: 2,
            heads: 2,
            kv_heads: 2,
            head_dim: 64,
            max_context: 64,
            tied: false,
            qkv_bias: false,
            qk_norm: true,
            rope_mode: RopeMode::HalfSplit,
            rope_theta: 10_000.0,
            seed: 0x3d17,
        };
        let f32_bytes = spec.bytes();
        for block in [32usize, 64] {
            // 构造含 INT8（块 32 或 64）投影与 bf16 嵌入／LM Head 的模型字节。
            let mut header = f32_bytes[..64].to_vec();
            let mut flags =
                u32::from_le_bytes(header[FLAGS_OFFSET..FLAGS_OFFSET + 4].try_into().unwrap())
                    | 32
                    | 256;
            if block == 32 {
                flags |= 64;
            }
            header[FLAGS_OFFSET..FLAGS_OFFSET + 4].copy_from_slice(&flags.to_le_bytes());
            let (_, tensors) = tensor_layout(&header).unwrap();
            let last = tensors.last().unwrap();
            let mut raw = header;
            raw.resize(last.offset + last.byte_count, 0);
            for tensor in &tensors {
                if tensor.int8 {
                    let blocks = tensor.columns.div_ceil(block);
                    let codes_base = tensor.offset + tensor.rows * blocks * 4;
                    let row_stride = blocks * block;
                    for row in 0..tensor.rows {
                        for b in 0..blocks {
                            let scale = 0.01 * ((row + b + 1) as f32);
                            write_f32(&mut raw, tensor.offset + (row * blocks + b) * 4, scale);
                        }
                        for col in 0..tensor.columns {
                            let code = (((row * 7 + col * 3) % 200) as i32 - 100) as i8;
                            raw[codes_base + row * row_stride + col] = code as u8;
                        }
                    }
                } else if tensor.bf16 {
                    for idx in 0..tensor.rows * tensor.columns {
                        let value = 0.05 * ((idx % 17) as f32 - 8.0);
                        write_bf16(&mut raw, tensor.offset + idx * 2, value);
                    }
                } else {
                    for idx in 0..tensor.rows * tensor.columns {
                        write_f32(&mut raw, tensor.offset + idx * 4, 1.0);
                    }
                }
            }
            let mut file = ModelFile::parse(raw.clone()).unwrap();
            let before = Model::from_bytes(&raw).unwrap();
            let up_before = before.layer(0).up.to_f32();
            let o_before = before.layer(0).o.to_f32();
            let emb_before = before.embedding().to_f32();

            // INT8 负因子缩放 up_proj 第 2 行（精确取反码，保持还原系数非负）。
            file.apply(&Edit::Scale {
                target: Target::Mlp,
                layer: Some(0),
                index: vec![2],
                factor: -0.5,
            })
            .unwrap();
            // INT8 块对齐按列缩放 o_proj 的第 1 个 Q 头。
            file.apply(&Edit::Scale {
                target: Target::QHead,
                layer: Some(0),
                index: vec![1],
                factor: -2.0,
            })
            .unwrap();
            // BF16 嵌入表按行缩放。
            file.apply(&Edit::Scale {
                target: Target::Token,
                layer: None,
                index: vec![3],
                factor: 0.5,
            })
            .unwrap();

            let after = Model::from_bytes(file.bytes()).unwrap();
            let up_after = after.layer(0).up.to_f32();
            for col in 0..spec.hidden {
                let old = up_before[2 * spec.hidden + col];
                let new = up_after[2 * spec.hidden + col];
                assert!(
                    (new - old * -0.5).abs() <= 1e-5,
                    "block={block}: {old} -> {new}"
                );
                assert_eq!(up_after[col], up_before[col]);
            }
            let o_after = after.layer(0).o.to_f32();
            for row in 0..spec.hidden {
                for col in 0..spec.head_dim {
                    assert_eq!(
                        o_after[row * spec.hidden + col],
                        o_before[row * spec.hidden + col]
                    );
                }
                for col in spec.head_dim..spec.hidden {
                    let old = o_before[row * spec.hidden + col];
                    let new = o_after[row * spec.hidden + col];
                    assert!(
                        (new - old * -2.0).abs() <= 1e-4,
                        "block={block}: {old} -> {new}"
                    );
                }
            }
            let emb_after = after.embedding().to_f32();
            for col in 0..spec.hidden {
                let old = emb_before[3 * spec.hidden + col];
                let new = emb_after[3 * spec.hidden + col];
                assert!((new - old * 0.5).abs() <= old.abs() * 0.01 + 1e-5);
            }

            // INT8 删子层与删整层均能保持有效模型。
            file.apply(&Edit::DropSublayer {
                part: Sublayer::Mlp,
                layers: vec![1],
            })
            .unwrap();
            let dropped_sub = Model::from_bytes(file.bytes()).unwrap();
            assert!(dropped_sub.layer(1).down.to_f32().iter().all(|&v| v == 0.0));
            file.apply(&Edit::DropLayers { layers: vec![1] }).unwrap();
            assert_eq!(file.config().layer_count, 1);
            Model::from_bytes(file.bytes()).unwrap();
        }
    }

    #[test]
    fn duplicate_indices_and_overflow_are_rejected_atomically() {
        let mut file = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        // 先把 norm 放大，再乘 f32::MAX 必定触发溢出回滚。
        file.apply(&Edit::Scale {
            target: Target::FinalNorm,
            layer: None,
            index: vec![],
            factor: 1e20,
        })
        .unwrap();
        let original = file.bytes().to_vec();
        assert!(
            file.apply(&Edit::Scale {
                target: Target::Mlp,
                layer: Some(0),
                index: vec![1, 1],
                factor: 0.5,
            })
            .is_err()
        );
        assert!(
            file.apply(&Edit::Scale {
                target: Target::FinalNorm,
                layer: None,
                index: vec![],
                factor: f32::MAX,
            })
            .is_err()
        );
        assert_eq!(file.bytes(), original.as_slice());
    }

    #[test]
    fn diff_and_merge_work_across_models() {
        let a = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        let mut b = ModelFile::parse(FIXTURE.to_vec()).unwrap();
        b.apply(&Edit::Scale {
            target: Target::FinalNorm,
            layer: None,
            index: vec![],
            factor: 3.0,
        })
        .unwrap();
        let diffs = diff_models(&a, &b).unwrap();
        let norm_diff = diffs.iter().find(|d| d.kind == "norm").unwrap();
        assert_eq!(norm_diff.changed, norm_diff.total);
        assert!(norm_diff.max_abs > 0.0);
        let unchanged = diffs.iter().find(|d| d.kind == "q_proj").unwrap();
        assert_eq!(unchanged.changed, 0);

        let merged_bytes = merge_models(&a, &b, 0.5, WritePrecision::F32).unwrap();
        let merged = Model::from_bytes(&merged_bytes).unwrap();
        let orig = Model::from_bytes(a.bytes()).unwrap();
        for (&m, &o) in merged.final_norm().iter().zip(orig.final_norm()) {
            assert!((m - o * 2.0).abs() < 1e-6);
        }
    }
}
