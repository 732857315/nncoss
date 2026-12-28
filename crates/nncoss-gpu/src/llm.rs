//! 在 GPU 上运行 nncoss-llm 的 INT8、Q4 与 f32 模型。
//!
//! [`GpuModel`] 把权重改排成分块布局上传到显存：Q/K/V 拼成一个矩阵；gate/up 按组交错（每组前一半
//! 是 gate 行、后一半是对应的 up 行），在同一组里算出 SwiGLU；q_norm 与 k_norm 放在一起。
//! [`GpuSession`] 为一个上下文分配 KV Cache 与中间缓冲区，把一个 token 的整个前向录制成一个命令缓冲；
//! 每个 token 只写入 [位置, token]、提交并读回 logits。
//!
//! INT8 与 Q4 模型每层 6 次调度：Q/K/V（含 RMSNorm 与量化）、Q/K 归一化与 RoPE、注意力、o_proj（含
//! 各段合并与量化、残差）、gate/up（含 RMSNorm 与量化、SwiGLU）、down_proj（含量化、残差）。f32 模型
//! 每层 9 次：RMSNorm 与注意力各段的合并单独调度，矩阵乘向量直接读 f32 的输入。各内核逐位复现
//! CPU 的运算（见 `nncoss-gpu-kernels` 的 llm 与 dense 模块），所以 logits 与 `nncoss_llm::Session`
//! 相同。prefill 每批最多 [`PREFILL_BATCH`] 个 token，结果与逐个 decode 相同。
//!
//! 支持范围：
//! - INT8 模型：投影矩阵为 INT8（块长 32 或 64），f16 KV Cache；hidden 与补齐后的 q_dim ≤ 2048，
//!   intermediate ≤ 6144，Q 头不超过 32 个。
//! - Q4 模型：全部矩阵（投影、嵌入与 LM Head）为 Q4，f16 KV Cache；hidden 与 q_dim ≤ 2048，
//!   intermediate ≤ 6144，Q 头不超过 32 个。decode 与 prefill 读同一份权重。
//! - f32 模型：投影矩阵为 f32，f32 KV Cache；hidden、q_dim、intermediate 是 16 的倍数，hidden ≤ 8192。
//! - 嵌入为 bf16、f32、INT8 或 Q4（INT8、Q4 只用于同类模型）；LM Head 为 bf16、f32、INT8 或 Q4；f32 表的列数
//!   是 16 的倍数。
//! - head_dim 为 16 的倍数、2 的幂且不超过 256；上下文不超过 32 × 256 个位置。

use nncoss_core::dense::{
    ATTENTION_CHUNK, Config, DenseModelView, Q4Tensor, Tensor, TensorView, default_kv_precision,
    rope_table,
};
use nncoss_core::{KvPrecision, RopeMode};

use std::collections::HashMap;
use std::sync::Arc;

use crate::{
    ATTENTION, ATTENTION_F32, ATTENTION_PREFILL, ATTENTION_PREFILL_F32, BF16_MATVEC, Buffer,
    DENSE_GEMM, DENSE_GEMM_ADD, DENSE_GEMM_SWIGLU, DENSE_MATVEC, DENSE_MATVEC_ADD,
    DENSE_MATVEC_SWIGLU, EMBED_BF16, EMBED_F32, EMBED_Q8, Error, FINISH_ROWS, GEMM32, GEMM32_ADD,
    GEMM32_ADD_DOT, GEMM32_ADD_DOT32, GEMM32_DOT, GEMM32_DOT32, GEMM64, GEMM64_ADD, GEMM64_ADD_DOT,
    GEMM64_ADD_DOT32, GEMM64_DOT, GEMM64_DOT32, Gpu, Kernel, MATVEC_LOADED, MATVEC_LOADED_DOT,
    MATVEC_LOADED32, MATVEC_LOADED32_DOT, MATVEC_MERGE_ADD, MATVEC_MERGE_ADD_DOT,
    MATVEC_MERGE_ADD32, MATVEC_MERGE_ADD32_DOT, MATVEC_NORM, MATVEC_NORM_DOT, MATVEC_NORM_SWIGLU,
    MATVEC_NORM_SWIGLU_DOT, MATVEC_NORM_SWIGLU32, MATVEC_NORM_SWIGLU32_DOT, MATVEC_NORM32,
    MATVEC_NORM32_DOT, MATVEC_QUANTIZE_ADD, MATVEC_QUANTIZE_ADD_DOT, MATVEC_QUANTIZE_ADD32,
    MATVEC_QUANTIZE_ADD32_DOT, MERGE_ROWS, NORM_ROWS, Pipeline, QK_ROPE_CACHE, QK_ROPE_CACHE_F32,
    RMS_NORM, Recording, Result, SWIGLU_ROWS, bytes_of,
};
use crate::{
    EMBED_Q4, GEMM_Q4, GEMM_Q4_ADD, GEMM_Q4_ADD_DOT, GEMM_Q4_DOT, GEMM_Q4_SWIGLU,
    GEMM_Q4_SWIGLU_DOT, MATVEC_Q4_LOADED, MATVEC_Q4_LOADED_DOT, MATVEC_Q4_MERGE_ADD,
    MATVEC_Q4_MERGE_ADD_DOT, MATVEC_Q4_NORM, MATVEC_Q4_NORM_DOT, MATVEC_Q4_NORM_SWIGLU,
    MATVEC_Q4_NORM_SWIGLU_DOT, MATVEC_Q4_QUANTIZE_ADD, MATVEC_Q4_QUANTIZE_ADD_DOT,
    QUANTIZE_ROWS_Q4,
};

/// 矩阵乘向量内核的线程数，也是分块布局中一段的项数。
const MATVEC: usize = 256;
/// 内核共享内存决定的上限：RMSNorm 的输入、补齐后的激活长度、每组的项数。
const MAX_HIDDEN: usize = 2048;
const MAX_ACTIVATION: usize = 6144;
const MAX_ITEMS: usize = 2048;
/// 内核 `rms_norm` 一次处理的最大长度。
const MAX_NORM: usize = 8192;

fn unsupported(what: impl Into<String>) -> Error {
    Error(format!("GPU 暂不支持：{}", what.into()))
}

/// 投影矩阵共用 64 行布局。词表和输出头仍用单步解码的分块布局。
struct Matrix {
    codes: Buffer,
    descales: Buffer,
    /// 输出的个数（SwiGLU 的 gate/up 矩阵为 intermediate）。
    outputs: usize,
    /// 不含填充的行数。gate 和 up 的行数相加。
    rows: usize,
    shared_rows: bool,
    row_shift: u32,
    blocks: usize,
}

impl Matrix {
    fn groups(&self) -> u32 {
        self.rows.div_ceil(1 << self.row_shift) as u32
    }
}

/// 行主序的 INT8 矩阵：码（每行 width 字节）与还原系数（每行 blocks 个）。
struct RowMajor {
    codes: Vec<i8>,
    descales: Vec<f32>,
    rows: usize,
    width: usize,
}

impl RowMajor {
    fn new(views: &[TensorView<'_>], block: usize, name: &str) -> Result<Self> {
        let mut matrix = RowMajor {
            codes: Vec::new(),
            descales: Vec::new(),
            rows: 0,
            width: 0,
        };
        for view in views {
            let Tensor::Int8(tensor) = view.data else {
                return Err(unsupported(format!("{name} 不是 INT8")));
            };
            if tensor.block() != block {
                return Err(unsupported(format!("{name} 的块长与模型不同")));
            }
            let width = tensor.blocks() * block;
            if matrix.width != 0 && width != matrix.width {
                return Err(unsupported(format!("{name} 的各部分列数不同")));
            }
            let (codes, descales) = tensor.row_major();
            if matrix.rows == 0 {
                // 单一矩阵直接接管已解包的存储；拼接时一次保留其余各部分的空间。
                matrix.codes = codes;
                matrix.descales = descales;
                let remaining: usize = views.iter().skip(1).map(|v| v.rows).sum();
                matrix.codes.reserve_exact(remaining * width);
                matrix.descales.reserve_exact(remaining * tensor.blocks());
            } else {
                matrix.codes.extend_from_slice(&codes);
                matrix.descales.extend_from_slice(&descales);
            }
            matrix.width = width;
            matrix.rows += view.rows;
        }
        Ok(matrix)
    }

    fn blocks(&self, block: usize) -> usize {
        self.width / block
    }
}

/// 每组的行数：2 的幂，不超过 128，使每组的项数（行数 × 块数）尽量不少于 1024。
pub(crate) fn rows_per_group(blocks: usize) -> usize {
    let mut rows = 1;
    while rows * blocks < 1024 && rows < 128 {
        rows *= 2;
    }
    rows
}

/// 改排成分块布局（与内核 `tiled_int8_word` 相同），行数补齐到每组行数的倍数，补齐的行为零。
pub(crate) fn tile_int8_raw(
    codes: &[i8],
    descales: &[f32],
    rows: usize,
    width: usize,
    block: usize,
    group_rows: usize,
) -> (Vec<u8>, Vec<f32>) {
    let blocks = width / block;
    let vectors = block / 16;
    let items = group_rows * blocks;
    let chunks = items.div_ceil(MATVEC);
    let groups = rows.div_ceil(group_rows);
    let mut tiled = vec![0u8; groups * chunks * MATVEC * block];
    let mut tiled_descales = vec![0.0f32; groups * items];
    let tiled_ptr = nncoss_core::pool::SharedPtr(tiled.as_mut_ptr());
    let desc_ptr = nncoss_core::pool::SharedPtr(tiled_descales.as_mut_ptr());
    let group_bytes = chunks * MATVEC * block;
    let run_group = |group: usize| {
        // SAFETY: 每个 group 独占 tiled[group * group_bytes ..] 与 tiled_descales[group * items ..]。
        let dst_codes = unsafe {
            std::slice::from_raw_parts_mut(tiled_ptr.get().add(group * group_bytes), group_bytes)
        };
        let dst_desc =
            unsafe { std::slice::from_raw_parts_mut(desc_ptr.get().add(group * items), items) };
        for (item, desc_slot) in dst_desc.iter_mut().enumerate() {
            let (block_index, slot) = (item / group_rows, item % group_rows);
            let row = group * group_rows + slot;
            if row >= rows {
                continue;
            }
            *desc_slot = descales[row * blocks + block_index];
            let (chunk, lane) = (item / MATVEC, item % MATVEC);
            for part in 0..vectors {
                let unit = (chunk * vectors + part) * MATVEC + lane;
                let source = row * width + block_index * block + part * 16;
                for (target, code) in dst_codes[unit * 16..unit * 16 + 16]
                    .iter_mut()
                    .zip(&codes[source..source + 16])
                {
                    *target = *code as u8;
                }
            }
        }
    };
    if groups >= 4 && rows * width >= 65_536 {
        nncoss_core::pool::parallel_for(groups, &run_group);
    } else {
        for group in 0..groups {
            run_group(group);
        }
    }
    (tiled, tiled_descales)
}

#[derive(Clone, Copy)]
enum MatrixLayout {
    Tiled,
    Shared,
    SharedGateUp,
}

fn upload_matrix(
    gpu: &Gpu,
    matrix: &RowMajor,
    block: usize,
    name: &str,
    layout: MatrixLayout,
) -> Result<Matrix> {
    let shared_rows = !matches!(layout, MatrixLayout::Tiled);
    let gate_up = matches!(layout, MatrixLayout::SharedGateUp);
    let blocks = matrix.blocks(block);
    let group_rows = rows_per_group(blocks).max(if gate_up { 2 } else { 1 });
    if group_rows * blocks > MAX_ITEMS || matrix.width > MAX_ACTIVATION {
        return Err(unsupported(format!("{name} 的列数 {}", matrix.width)));
    }
    let (tiled, descales) = if shared_rows {
        crate::nn::pack_q8_rows(
            &matrix.codes,
            &matrix.descales,
            matrix.rows,
            matrix.width,
            block,
        )
    } else {
        tile_int8_raw(
            &matrix.codes,
            &matrix.descales,
            matrix.rows,
            matrix.width,
            block,
            group_rows,
        )
    };
    let (codes, descales) = gpu.upload_pair(&tiled, bytes_of(&descales))?;
    Ok(Matrix {
        codes,
        descales,
        outputs: if gate_up {
            matrix.rows / 2
        } else {
            matrix.rows
        },
        rows: matrix.rows,
        shared_rows,
        row_shift: group_rows.trailing_zeros(),
        blocks,
    })
}

/// 把若干个列数相同的 INT8 矩阵按行拼起来上传。
fn upload_int8(gpu: &Gpu, views: &[TensorView<'_>], block: usize, name: &str) -> Result<Matrix> {
    let matrix = RowMajor::new(views, block, name)?;
    upload_matrix(gpu, &matrix, block, name, MatrixLayout::Tiled)
}

use crate::nn::{Q4_BLOCK_ROWS, tile_bf16};
/// Q4 prefill 的 GEMM 每组的行数。
const Q4_GEMM_ROWS: usize = 16;
/// Q4 每组的列数。
const Q4_GROUP: usize = Q4Tensor::GROUP;
/// Q4 decode 的激活在共享内存中最多的组数（6144 个元素）。
const Q4_MAX_GROUPS: usize = MAX_ACTIVATION / Q4_GROUP;

/// 显存中的 Q4 矩阵（布局见内核 `q4` 模块）：每 64 行一个行块，decode 与 prefill 共用。
struct Q4Weights {
    /// 每项（行块 × 组 × 行）16 字节的半字节。
    nibbles: Buffer,
    /// 每项一个字节的组码，之后从第 scale_offset 个 u32 起每行一个 f32 系数。
    meta: Buffer,
    scale_offset: usize,
    /// 输出的个数（SwiGLU 的 gate/up 矩阵为 intermediate）。
    outputs: usize,
    /// 补齐后的行数（64 的倍数）。
    rows: usize,
    groups: usize,
}

impl Q4Weights {
    /// decode：每组一个行块。
    fn blocks(&self) -> u32 {
        (self.rows / Q4_BLOCK_ROWS) as u32
    }

    /// prefill 的 GEMM：每组 16 行。
    fn gemm_groups(&self) -> u32 {
        (self.rows / Q4_GEMM_ROWS) as u32
    }
}

fn q4_tensor<'a>(view: &TensorView<'a>, name: &str) -> Result<Q4Tensor<'a>> {
    match view.data {
        Tensor::Q4(tensor) => Ok(tensor),
        _ => Err(unsupported(format!("Q4 模型中不是 Q4 的 {name}"))),
    }
}

/// 按行的来源改排上传：第 p 行来自 `rows[p]`（张量与其中的行），None 为零行。
/// 行数补齐到 64 的倍数；补齐的行半字节为 8、组码与系数为零，结果为零。
fn upload_q4(
    gpu: &Gpu,
    rows: &[Option<(Q4Tensor<'_>, usize)>],
    groups: usize,
    outputs: usize,
) -> Result<Q4Weights> {
    let padded = rows.len().div_ceil(Q4_BLOCK_ROWS) * Q4_BLOCK_ROWS;
    let items = padded / Q4_BLOCK_ROWS * groups;
    let mut nibbles = vec![0x88u8; items * Q4_BLOCK_ROWS * 16];
    let mut codes = vec![0u8; (items * Q4_BLOCK_ROWS).next_multiple_of(4)];
    let mut scales = vec![0.0f32; padded];
    let n_blocks = padded / Q4_BLOCK_ROWS;
    let nib_ptr = nncoss_core::pool::SharedPtr(nibbles.as_mut_ptr());
    let code_ptr = nncoss_core::pool::SharedPtr(codes.as_mut_ptr());
    let scale_ptr = nncoss_core::pool::SharedPtr(scales.as_mut_ptr());
    let run_block = |block: usize| {
        let base_row = block * Q4_BLOCK_ROWS;
        let end_row = (base_row + Q4_BLOCK_ROWS).min(rows.len());
        for (slot, entry) in rows[base_row..end_row].iter().enumerate() {
            let Some((tensor, index)) = *entry else {
                continue;
            };
            let row = base_row + slot;
            let (row_codes, row_nibbles) = (tensor.row_codes(index), tensor.row_nibbles(index));
            for group in 0..groups {
                let item = block * groups + group;
                let target = (item * Q4_BLOCK_ROWS + slot) * 16;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row_nibbles[group * 16..].as_ptr(),
                        nib_ptr.get().add(target),
                        16,
                    );
                    *code_ptr.get().add(item * Q4_BLOCK_ROWS + slot) = row_codes[group];
                }
            }
            unsafe {
                *scale_ptr.get().add(row) = tensor.row_scale(index);
            }
        }
    };
    if n_blocks >= 4 && rows.len() * groups >= 2048 {
        nncoss_core::pool::parallel_for(n_blocks, &run_block);
    } else {
        for block in 0..n_blocks {
            run_block(block);
        }
    }
    let scale_offset = codes.len() / 4;
    codes.extend_from_slice(bytes_of(&scales));
    let (nibbles, meta) = gpu.upload_pair(&nibbles, &codes)?;
    Ok(Q4Weights {
        nibbles,
        meta,
        scale_offset,
        outputs,
        rows: padded,
        groups,
    })
}

/// 把若干个列数相同的 Q4 矩阵按行拼起来上传。
fn upload_q4_rows(gpu: &Gpu, views: &[TensorView<'_>], name: &str) -> Result<Q4Weights> {
    let mut rows = Vec::new();
    let mut groups = None;
    for view in views {
        let tensor = q4_tensor(view, name)?;
        if groups.is_some_and(|groups| groups != tensor.groups()) {
            return Err(unsupported(format!("{name} 的各部分列数不同")));
        }
        groups = Some(tensor.groups());
        rows.extend((0..view.rows).map(|row| Some((tensor, row))));
    }
    let groups = groups.unwrap_or(0);
    if groups > Q4_MAX_GROUPS {
        return Err(unsupported(format!("{name} 的列数超过 {MAX_ACTIVATION}")));
    }
    let outputs = rows.len();
    upload_q4(gpu, &rows, groups, outputs)
}

/// gate 与 up 每 16 行交错：前 8 行是 gate 的 8 行，后 8 行是 up 的同样 8 行。
fn upload_q4_gate_up(gpu: &Gpu, gate: TensorView<'_>, up: TensorView<'_>) -> Result<Q4Weights> {
    let (gate_tensor, up_tensor) = (q4_tensor(&gate, "gate_proj")?, q4_tensor(&up, "up_proj")?);
    let outputs = gate.rows;
    if (up.rows, up.columns) != (outputs, gate.columns) {
        return Err(unsupported("gate_proj 与 up_proj 的形状不同"));
    }
    let groups = gate_tensor.groups();
    if groups > Q4_MAX_GROUPS {
        return Err(unsupported(format!("gate/up 的列数超过 {MAX_ACTIVATION}")));
    }
    let rows: Vec<_> = (0..outputs.div_ceil(8) * 16)
        .map(|row| {
            let (pair, slot) = (row / 16, row % 16);
            let (tensor, index) = if slot < 8 {
                (gate_tensor, pair * 8 + slot)
            } else {
                (up_tensor, pair * 8 + slot - 8)
            };
            (index < outputs).then_some((tensor, index))
        })
        .collect();
    upload_q4(gpu, &rows, groups, outputs)
}

/// f32 矩阵每组的行数（见内核 `dense` 模块）。
const DENSE_ROWS: usize = 16;

/// 显存中的 f32 矩阵，分块布局（见内核 `dense` 模块）：每 16 行一组，每步 16 行 × 16 列连续。
struct Dense {
    weights: Buffer,
    /// 输出的个数（SwiGLU 的 gate/up 矩阵为 intermediate）。
    outputs: usize,
    /// 补齐后的行数（组数 × 16）。
    rows: usize,
    columns: usize,
}

impl Dense {
    fn groups(&self) -> u32 {
        (self.rows / DENSE_ROWS) as u32
    }
}

fn f32_values<'a>(view: &TensorView<'a>, name: &str) -> Result<&'a [f32]> {
    match view.data {
        Tensor::F32(values) => Ok(values),
        _ => Err(unsupported(format!("f32 模型中不是 f32 的 {name}"))),
    }
}

fn check_columns(columns: usize, name: &str) -> Result<()> {
    if columns == 0 || !columns.is_multiple_of(16) {
        return Err(unsupported(format!(
            "{name} 的列数 {columns} 不是 16 的倍数"
        )));
    }
    Ok(())
}

/// 改排成分块布局：rows 行（补齐到 16 的倍数，`row` 返回 None 的行为零），每行 columns 个。
fn tile_dense<'a>(
    rows: usize,
    columns: usize,
    row: impl Fn(usize) -> Option<&'a [f32]>,
) -> Vec<f32> {
    let steps = columns / 16;
    let mut tiled = vec![0.0f32; rows.div_ceil(DENSE_ROWS) * DENSE_ROWS * columns];
    for index in 0..rows {
        let Some(values) = row(index) else { continue };
        let (group, slot) = (index / DENSE_ROWS, index % DENSE_ROWS);
        for step in 0..steps {
            let target = ((group * steps + step) * DENSE_ROWS + slot) * 16;
            tiled[target..target + 16].copy_from_slice(&values[step * 16..step * 16 + 16]);
        }
    }
    tiled
}

/// 把若干个列数相同的 f32 矩阵按行拼起来上传。
fn upload_dense(gpu: &Gpu, views: &[TensorView<'_>], name: &str) -> Result<Dense> {
    let columns = views[0].columns;
    check_columns(columns, name)?;
    let mut parts = Vec::with_capacity(views.len());
    for view in views {
        if view.columns != columns {
            return Err(unsupported(format!("{name} 的各部分列数不同")));
        }
        parts.push((f32_values(view, name)?, view.rows));
    }
    let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
    let tiled = tile_dense(rows, columns, |mut index| {
        for &(values, count) in &parts {
            if index < count {
                return Some(&values[index * columns..(index + 1) * columns]);
            }
            index -= count;
        }
        None
    });
    Ok(Dense {
        weights: gpu.upload(bytes_of(&tiled))?,
        outputs: rows,
        rows: rows.next_multiple_of(DENSE_ROWS),
        columns,
    })
}

/// gate 与 up 按组交错：第 g 组前 8 行是 gate 的第 8g..8g + 8 行，后 8 行是 up 的同样几行。
fn upload_dense_gate_up(gpu: &Gpu, gate: TensorView<'_>, up: TensorView<'_>) -> Result<Dense> {
    let (gate_values, up_values) = (f32_values(&gate, "gate_proj")?, f32_values(&up, "up_proj")?);
    let (outputs, columns) = (gate.rows, gate.columns);
    check_columns(columns, "gate/up")?;
    if (up.rows, up.columns) != (outputs, columns) {
        return Err(unsupported("gate_proj 与 up_proj 的形状不同"));
    }
    let rows = outputs.div_ceil(DENSE_ROWS / 2) * DENSE_ROWS;
    let tiled = tile_dense(rows, columns, |index| {
        let (group, slot) = (index / DENSE_ROWS, index % DENSE_ROWS);
        let half = DENSE_ROWS / 2;
        let (source, row) = if slot < half {
            (gate_values, group * half + slot)
        } else {
            (up_values, group * half + slot - half)
        };
        (row < outputs).then(|| &source[row * columns..(row + 1) * columns])
    });
    Ok(Dense {
        weights: gpu.upload(bytes_of(&tiled))?,
        outputs,
        rows,
        columns,
    })
}

/// 词嵌入表或 LM Head。f32 表为分块布局：LM Head 按矩阵乘向量读，嵌入按行读同一份。
enum Table {
    Bf16(Buffer),
    F32(Dense),
    Int8(Matrix),
    Q4(Q4Weights),
}

fn upload_table(gpu: &Gpu, view: TensorView<'_>, block: usize, name: &str) -> Result<Table> {
    Ok(match view.data {
        Tensor::Bf16(bits) => {
            if !view.columns.is_multiple_of(16) {
                return Err(unsupported("hidden 不是 16 的倍数的 bf16 嵌入"));
            }
            Table::Bf16(gpu.upload(bytes_of(&tile_bf16(bits, view.rows, view.columns)))?)
        }
        Tensor::F32(_) => Table::F32(upload_dense(gpu, &[view], name)?),
        Tensor::Int8(_) => Table::Int8(upload_int8(gpu, &[view], block, name)?),
        Tensor::Q4(_) => Table::Q4(upload_q4_rows(gpu, &[view], name)?),
        Tensor::Gguf(_) => return Err(unsupported("GPU 稠密快路径暂不支持原生 GGUF 分块表")),
    })
}

/// 投影矩阵的类型，决定 KV Cache 的精度（INT8 与 Q4 模型 f16，f32 模型 f32）与所用的内核。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Int8,
    Q4,
    Dense,
}

/// 一层的投影矩阵。
enum Projections {
    /// 解码和预填充共用投影权重，gate 和 up 按行依次存放。
    Int8 {
        qkv: Matrix,
        o: Matrix,
        gate_up: Matrix,
        down: Matrix,
    },
    /// decode 与 prefill 读同一份。
    Q4 {
        qkv: Q4Weights,
        o: Q4Weights,
        gate_up: Q4Weights,
        down: Q4Weights,
    },
    /// decode 与 prefill 读同一份。
    Dense {
        qkv: Dense,
        o: Dense,
        gate_up: Dense,
        down: Dense,
    },
}

struct Layer {
    attn_norm: Buffer,
    bias: Option<Buffer>,
    norms: Option<Buffer>,
    ffn_norm: Buffer,
    projections: Projections,
    attention_skipped: bool,
    mlp_skipped: bool,
}

struct Pipelines {
    embed: Arc<Pipeline>,
    rms_norm: Arc<Pipeline>,
    /// 只有 LM Head 为 bf16 时才建立。
    bf16: Option<Arc<Pipeline>>,
    rope: Arc<Pipeline>,
    attention: Arc<Pipeline>,
    attention_prefill: Arc<Pipeline>,
    /// INT8 投影矩阵或 INT8 的 LM Head 用到时建立。
    int8: Option<Int8Pipelines>,
    /// Q4 模型建立。
    q4: Option<Q4Pipelines>,
    /// f32 投影矩阵或 f32 的 LM Head 用到时建立。
    dense: Option<DensePipelines>,
}

struct Int8Pipelines {
    norm: Arc<Pipeline>,
    norm_swiglu: Arc<Pipeline>,
    quantize_add: Arc<Pipeline>,
    merge_add: Arc<Pipeline>,
    loaded: Arc<Pipeline>,
    norm_rows: Arc<Pipeline>,
    swiglu_rows: Arc<Pipeline>,
    finish_rows: Arc<Pipeline>,
    gemm: Arc<Pipeline>,
    gemm_add: Arc<Pipeline>,
    /// 支持整数点积指令时启用 2×8 寄存器分块 32-token prefill GEMM。
    gemm32_tile: Option<Arc<Pipeline>>,
    gemm32_tile_add: Option<Arc<Pipeline>>,
}

struct Q4Pipelines {
    norm: Arc<Pipeline>,
    norm_swiglu: Arc<Pipeline>,
    quantize_add: Arc<Pipeline>,
    merge_add: Arc<Pipeline>,
    loaded: Arc<Pipeline>,
    quantize_rows: Arc<Pipeline>,
    merge: Arc<Pipeline>,
    gemm: Arc<Pipeline>,
    gemm_add: Arc<Pipeline>,
    gemm_swiglu: Arc<Pipeline>,
}

struct DensePipelines {
    matvec: Arc<Pipeline>,
    matvec_add: Arc<Pipeline>,
    matvec_swiglu: Arc<Pipeline>,
    gemm: Arc<Pipeline>,
    gemm_add: Arc<Pipeline>,
    gemm_swiglu: Arc<Pipeline>,
    merge: Arc<Pipeline>,
}

impl Pipelines {
    fn int8(&self) -> &Int8Pipelines {
        self.int8.as_ref().expect("用到 INT8 矩阵时已建立")
    }

    fn q4(&self) -> &Q4Pipelines {
        self.q4.as_ref().expect("Q4 模型已建立")
    }

    fn dense(&self) -> &DensePipelines {
        self.dense.as_ref().expect("用到 f32 矩阵时已建立")
    }
}

/// 上传到显存的模型。
pub struct GpuModel {
    gpu: Gpu,
    config: Config,
    kind: Kind,
    /// INT8 的块长，Q4 模型为每组的列数 32（f32 模型为 0）。
    block: usize,
    pipelines: Pipelines,
    embedding: Table,
    /// None：与嵌入共享。
    head: Option<Table>,
    final_norm: Buffer,
    layers: Vec<Layer>,
    /// 不使用的绑定。
    dummy: Buffer,
}

impl GpuModel {
    /// 检查模型是否在支持范围内，并把权重上传到显存。
    pub fn new(gpu: &Gpu, model: &impl DenseModelView) -> Result<Self> {
        let config = model.config().clone();
        let kind = check(&config)?;
        let block = match kind {
            Kind::Q4 => Q4_GROUP,
            _ => config.int8_block,
        };
        let embedding = upload_table(gpu, model.embedding(), block, "词嵌入")?;
        let head = if config.tied_embeddings {
            None
        } else {
            Some(upload_table(gpu, model.lm_head(), block, "LM Head")?)
        };
        let mut layers = Vec::with_capacity(config.layer_count);
        for index in 0..config.layer_count {
            let view = model.layer(index);
            let bias = match (view.q_bias, view.k_bias, view.v_bias) {
                (Some(q), Some(k), Some(v)) => Some([q, k, v].concat()),
                (None, None, None) => None,
                _ => return Err(unsupported("只有部分 Q/K/V 有偏置")),
            };
            let norms = match (view.q_norm, view.k_norm) {
                (Some(q), Some(k)) => Some([q, k].concat()),
                _ => None,
            };
            // 每层的归一化权重和可选偏置合并上传，只等待一次传输。
            let mut constants = vec![bytes_of(view.attn_norm), bytes_of(view.ffn_norm)];
            if let Some(values) = &bias {
                constants.push(bytes_of(values));
            }
            if let Some(values) = &norms {
                constants.push(bytes_of(values));
            }
            let mut buffers = gpu.upload_many(&constants)?.into_iter();
            let attn_norm = buffers.next().expect("attn_norm");
            let ffn_norm = buffers.next().expect("ffn_norm");
            let bias = bias.map(|_| buffers.next().expect("bias"));
            let norms = norms.map(|_| buffers.next().expect("norms"));
            let projections = match kind {
                Kind::Int8 => {
                    if view.gate.rows != view.up.rows {
                        return Err(unsupported("gate/up 的行数不同"));
                    }
                    let qkv = RowMajor::new(&[view.q, view.k, view.v], block, "Q/K/V")?;
                    let o = RowMajor::new(&[view.o], block, "o_proj")?;
                    let gate_up = RowMajor::new(&[view.gate, view.up], block, "gate/up")?;
                    let down = RowMajor::new(&[view.down], block, "down_proj")?;
                    Projections::Int8 {
                        qkv: upload_matrix(gpu, &qkv, block, "Q/K/V", MatrixLayout::Shared)?,
                        o: upload_matrix(gpu, &o, block, "o_proj", MatrixLayout::Shared)?,
                        gate_up: upload_matrix(
                            gpu,
                            &gate_up,
                            block,
                            "gate/up",
                            MatrixLayout::SharedGateUp,
                        )?,
                        down: upload_matrix(gpu, &down, block, "down_proj", MatrixLayout::Shared)?,
                    }
                }
                Kind::Q4 => Projections::Q4 {
                    qkv: upload_q4_rows(gpu, &[view.q, view.k, view.v], "Q/K/V")?,
                    o: upload_q4_rows(gpu, &[view.o], "o_proj")?,
                    gate_up: upload_q4_gate_up(gpu, view.gate, view.up)?,
                    down: upload_q4_rows(gpu, &[view.down], "down_proj")?,
                },
                Kind::Dense => Projections::Dense {
                    qkv: upload_dense(gpu, &[view.q, view.k, view.v], "Q/K/V")?,
                    o: upload_dense(gpu, &[view.o], "o_proj")?,
                    gate_up: upload_dense_gate_up(gpu, view.gate, view.up)?,
                    down: upload_dense(gpu, &[view.down], "down_proj")?,
                },
            };
            layers.push(Layer {
                attn_norm,
                bias,
                norms,
                ffn_norm,
                projections,
                attention_skipped: view.attention_skipped,
                mlp_skipped: view.mlp_skipped,
            });
        }
        let head_table = head.as_ref().unwrap_or(&embedding);
        let int8 = if kind == Kind::Int8 || matches!(head_table, Table::Int8(_)) {
            // 每个内核：块长 64、块长 32，各有不用与用整数点积指令的两个版本。
            let pick = |plain: [Kernel; 2], dot: [Kernel; 2]| {
                let kernels = if gpu.integer_dot() { dot } else { plain };
                gpu.cached_pipeline(kernels[usize::from(block != 64)])
            };
            Some(Int8Pipelines {
                norm: pick(
                    [MATVEC_NORM, MATVEC_NORM32],
                    [MATVEC_NORM_DOT, MATVEC_NORM32_DOT],
                )?,
                norm_swiglu: pick(
                    [MATVEC_NORM_SWIGLU, MATVEC_NORM_SWIGLU32],
                    [MATVEC_NORM_SWIGLU_DOT, MATVEC_NORM_SWIGLU32_DOT],
                )?,
                quantize_add: pick(
                    [MATVEC_QUANTIZE_ADD, MATVEC_QUANTIZE_ADD32],
                    [MATVEC_QUANTIZE_ADD_DOT, MATVEC_QUANTIZE_ADD32_DOT],
                )?,
                merge_add: pick(
                    [MATVEC_MERGE_ADD, MATVEC_MERGE_ADD32],
                    [MATVEC_MERGE_ADD_DOT, MATVEC_MERGE_ADD32_DOT],
                )?,
                loaded: pick(
                    [MATVEC_LOADED, MATVEC_LOADED32],
                    [MATVEC_LOADED_DOT, MATVEC_LOADED32_DOT],
                )?,
                norm_rows: gpu.cached_pipeline(NORM_ROWS)?,
                swiglu_rows: gpu.cached_pipeline(SWIGLU_ROWS)?,
                finish_rows: gpu.cached_pipeline(FINISH_ROWS)?,
                gemm: pick([GEMM64, GEMM32], [GEMM64_DOT, GEMM32_DOT])?,
                gemm_add: pick([GEMM64_ADD, GEMM32_ADD], [GEMM64_ADD_DOT, GEMM32_ADD_DOT])?,
                gemm32_tile: if gpu.integer_dot() {
                    Some(gpu.cached_pipeline(if block == 64 {
                        GEMM64_DOT32
                    } else {
                        GEMM32_DOT32
                    })?)
                } else {
                    None
                },
                gemm32_tile_add: if gpu.integer_dot() {
                    Some(gpu.cached_pipeline(if block == 64 {
                        GEMM64_ADD_DOT32
                    } else {
                        GEMM32_ADD_DOT32
                    })?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let q4 = if kind == Kind::Q4 {
            // 每个内核有不用与用整数点积指令的两个版本。
            let pick = |plain: Kernel, dot: Kernel| {
                gpu.cached_pipeline(if gpu.integer_dot() { dot } else { plain })
            };
            Some(Q4Pipelines {
                norm: pick(MATVEC_Q4_NORM, MATVEC_Q4_NORM_DOT)?,
                norm_swiglu: pick(MATVEC_Q4_NORM_SWIGLU, MATVEC_Q4_NORM_SWIGLU_DOT)?,
                quantize_add: pick(MATVEC_Q4_QUANTIZE_ADD, MATVEC_Q4_QUANTIZE_ADD_DOT)?,
                merge_add: pick(MATVEC_Q4_MERGE_ADD, MATVEC_Q4_MERGE_ADD_DOT)?,
                loaded: pick(MATVEC_Q4_LOADED, MATVEC_Q4_LOADED_DOT)?,
                quantize_rows: gpu.cached_pipeline(QUANTIZE_ROWS_Q4)?,
                merge: gpu.cached_pipeline(MERGE_ROWS)?,
                gemm: pick(GEMM_Q4, GEMM_Q4_DOT)?,
                gemm_add: pick(GEMM_Q4_ADD, GEMM_Q4_ADD_DOT)?,
                gemm_swiglu: pick(GEMM_Q4_SWIGLU, GEMM_Q4_SWIGLU_DOT)?,
            })
        } else {
            None
        };
        let dense = if kind == Kind::Dense || matches!(head_table, Table::F32(_)) {
            Some(DensePipelines {
                matvec: gpu.cached_pipeline(DENSE_MATVEC)?,
                matvec_add: gpu.cached_pipeline(DENSE_MATVEC_ADD)?,
                matvec_swiglu: gpu.cached_pipeline(DENSE_MATVEC_SWIGLU)?,
                gemm: gpu.cached_pipeline(DENSE_GEMM)?,
                gemm_add: gpu.cached_pipeline(DENSE_GEMM_ADD)?,
                gemm_swiglu: gpu.cached_pipeline(DENSE_GEMM_SWIGLU)?,
                merge: gpu.cached_pipeline(MERGE_ROWS)?,
            })
        } else {
            None
        };
        let f32_cache = kind == Kind::Dense;
        let bf16 = if matches!(head_table, Table::Bf16(_)) {
            Some(gpu.cached_pipeline(BF16_MATVEC)?)
        } else {
            None
        };
        let pipelines = Pipelines {
            embed: gpu.cached_pipeline(match embedding {
                Table::Bf16(_) => EMBED_BF16,
                Table::F32(_) => EMBED_F32,
                Table::Int8(_) => EMBED_Q8,
                Table::Q4(_) => EMBED_Q4,
            })?,
            rms_norm: gpu.cached_pipeline(RMS_NORM)?,
            bf16,
            rope: gpu.cached_pipeline(if f32_cache {
                QK_ROPE_CACHE_F32
            } else {
                QK_ROPE_CACHE
            })?,
            attention: gpu.cached_pipeline(if f32_cache { ATTENTION_F32 } else { ATTENTION })?,
            attention_prefill: gpu.cached_pipeline(if f32_cache {
                ATTENTION_PREFILL_F32
            } else {
                ATTENTION_PREFILL
            })?,
            int8,
            q4,
            dense,
        };
        Ok(Self {
            gpu: gpu.clone(),
            kind,
            block,
            pipelines,
            embedding,
            head,
            final_norm: gpu.upload(bytes_of(model.final_norm()))?,
            layers,
            dummy: gpu.zeroed(16)?,
            config,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn shift(&self) -> u32 {
        self.block.trailing_zeros()
    }
}

/// 只看配置，模型是否在 GPU 的支持范围内（见模块说明）。嵌入与 LM Head 的格式在
/// [`GpuModel::new`] 上传时再检查。
pub fn supports(config: &Config) -> Result<()> {
    check(config).map(|_| ())
}

/// 模型是否在支持范围内（见模块说明），返回投影矩阵的类型。
fn check(config: &Config) -> Result<Kind> {
    let kind = if config.quantized {
        Kind::Q4
    } else if config.int8 {
        Kind::Int8
    } else {
        Kind::Dense
    };
    // KV Cache 用 Session::new 的默认精度：INT8 与 Q4 模型 f16，f32 模型 f32。
    let cache = match kind {
        Kind::Int8 | Kind::Q4 => KvPrecision::F16,
        Kind::Dense => KvPrecision::F32,
    };
    if default_kv_precision(config) != cache {
        return Err(unsupported("KV Cache 的精度"));
    }
    let head_dim = config.head_dim;
    if !head_dim.is_multiple_of(16) || !head_dim.is_power_of_two() || head_dim > 256 {
        return Err(unsupported(format!("head_dim = {head_dim}")));
    }
    // 注意力内核用 ⌈2^16 / group⌉ 相乘再右移代替除法，head × (group − 1) < 2^16 时精确。
    let group = config.head_count / config.kv_head_count;
    if config.head_count * (group - 1) >= 1 << 16 {
        return Err(unsupported(format!("每个 KV 头对应 {group} 个 Q 头")));
    }
    match kind {
        Kind::Int8 => {
            let block = config.int8_block;
            if block != 32 && block != 64 {
                return Err(unsupported("INT8 块长"));
            }
            if !head_dim.is_multiple_of(block) {
                return Err(unsupported("head_dim 不是块长的倍数"));
            }
            if config.hidden_size > MAX_HIDDEN {
                return Err(unsupported(format!("hidden = {}", config.hidden_size)));
            }
            // o_proj 的输入在共享内存中合并（2048 个 f32），intermediate 量化时直接读显存。
            if config.q_dim() > MAX_HIDDEN
                || config.intermediate_size.next_multiple_of(block) > MAX_ACTIVATION
            {
                return Err(unsupported("q_dim 超过 2048 或 intermediate 超过 6144"));
            }
            if config.head_count > 32 {
                return Err(unsupported("Q 头超过 32 个"));
            }
        }
        Kind::Q4 => {
            // RMSNorm 的输入与合并后的注意力输出暂存在共享内存中（2048 个 f32），
            // 量化后的激活最多 6144 个元素。
            if config.hidden_size > MAX_HIDDEN || config.q_dim() > MAX_HIDDEN {
                return Err(unsupported("hidden 或 q_dim 超过 2048"));
            }
            if config.intermediate_size.next_multiple_of(Q4_GROUP) > MAX_ACTIVATION {
                return Err(unsupported("intermediate 超过 6144"));
            }
            if config.head_count > 32 {
                return Err(unsupported("Q 头超过 32 个"));
            }
        }
        Kind::Dense => {
            if config.int8_embeddings {
                return Err(unsupported("f32 模型的 INT8 嵌入"));
            }
            check_columns(config.hidden_size, "hidden")?;
            check_columns(config.q_dim(), "q_dim")?;
            check_columns(config.intermediate_size, "intermediate")?;
            // RMSNorm 把一行暂存在共享内存里。
            if config.hidden_size > MAX_NORM {
                return Err(unsupported(format!("hidden = {}", config.hidden_size)));
            }
        }
    }
    Ok(kind)
}

/// 一个 token 的前向中的一类调度，用于分别计时（[`GpuSession::profile`]）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Embed,
    Qkv,
    Rope,
    Attention,
    Output,
    GateUp,
    Down,
    Head,
}

impl Stage {
    pub const ALL: [Stage; 8] = [
        Stage::Embed,
        Stage::Qkv,
        Stage::Rope,
        Stage::Attention,
        Stage::Output,
        Stage::GateUp,
        Stage::Down,
        Stage::Head,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Stage::Embed => "嵌入",
            Stage::Qkv => "RMSNorm + Q/K/V",
            Stage::Rope => "Q/K 归一化与 RoPE",
            Stage::Attention => "注意力",
            Stage::Output => "合并 + o_proj",
            Stage::GateUp => "RMSNorm + gate/up + SwiGLU",
            Stage::Down => "down_proj",
            Stage::Head => "RMSNorm + LM Head",
        }
    }
}

/// 各层形状相同的投影通常使用相同的只读参数。按完整位模式复用缓冲区，避免每层
/// 都为几个 u32 新建 Vulkan 分配；不同的偏置标志、矩阵布局和补齐长度仍会分开。
#[derive(Default)]
struct Constants {
    words: Vec<Vec<u32>>,
}

impl Constants {
    fn intern(&mut self, values: &[u32]) -> usize {
        if let Some(index) = self.words.iter().position(|v| v == values) {
            return index;
        }
        self.words.push(values.to_vec());
        self.words.len() - 1
    }

    fn upload(self, gpu: &Gpu) -> Result<Vec<Buffer>> {
        let slices: Vec<_> = self.words.iter().map(|v| bytes_of(v)).collect();
        gpu.upload_many(&slices)
    }
}

/// 参数缓冲区在 `Scratch::params` 中的位置。
struct Indices {
    embed: usize,
    norm: usize,
    head_norm: usize,
    /// Q4 的 LM Head 前量化（`quantize_rows_q4`）。
    head_quantize: usize,
    rope: usize,
    attention: usize,
    /// f32 模型合并注意力各段（`merge_rows`）。
    merge: usize,
    /// 每层的 Q/K/V、o_proj、gate/up、down_proj。
    layers: Vec<[usize; 4]>,
    head: usize,
}

/// 一个上下文的显存：中间结果、KV Cache、RoPE 表与各调度的参数。
struct Scratch {
    state: Buffer,
    normalized: Buffer,
    /// INT8 LM Head 的激活（`norm_rows` 的输出）：码（f32）、每块码之和、每块还原系数。
    /// Q4 的 LM Head：码（u32，写在 head_values 里）与每组还原系数（head_scales）。
    head_values: Buffer,
    head_sums: Buffer,
    head_scales: Buffer,
    qkv: Buffer,
    hidden: Buffer,
    partials: Buffer,
    /// f32 模型：合并后的注意力输出（o_proj 的输入）。
    merged: Buffer,
    logits: Buffer,
    rope: Buffer,
    caches: Vec<Buffer>,
    params: Vec<Buffer>,
    indices: Indices,
    step: Buffer,
    logits_host: Buffer,
    /// 以嵌入为输入时这一步的输入（hidden 个 f32）。
    input_host: Buffer,
    /// 最后的 RMSNorm 的输出（LM Head 之前的隐藏状态）。
    hidden_host: Buffer,
    capacity: usize,
    v_offset: usize,
    chunks: usize,
}

/// 一次前向的输入与输出：输入是 token 还是嵌入，是否算 logits，是否读回隐藏状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Io {
    embedded: bool,
    logits: bool,
    hidden: bool,
}

/// [`GpuSession`] 最多的位置数：o_proj 合并各段注意力时，每个头的系数放在共享内存里，最多
/// 32 段。
pub const MAX_CONTEXT: usize = 32 * ATTENTION_CHUNK;

/// 位置少于这个数时 prefill 逐个按 decode 处理：批量 prefill 的 GEMM 每组 16 个 token，位置很少
/// 时组数太少，GPU 大部分空闲。555X 上 Q4 与 INT8 的 Qwen3-0.6B 批量 prefill 至少约 0.18 s，
/// 逐个 decode 每个 23–27 ms，分界在 7–9 个位置。两种做法的结果逐位相同。
pub const SMALL_PREFILL: usize = 8;

/// 一个上下文：KV Cache、中间缓冲区与录制好的一个 token 的前向。
pub struct GpuSession {
    // 字段按声明顺序析构。等待失败后，所有命令仍须先于其参数、KV 和模型权重释放。
    recording: Recording,
    /// 其他输入与输出组合的一个 token 的前向（第一次用到时录制）。
    variants: HashMap<Io, Recording>,
    /// prefill 之后只算 LM Head 与／或隐藏状态的命令。
    finishers: HashMap<Io, Recording>,
    /// 默认第一次批量 prefill 时建立。已使用批量预填充的会话扩容时可提前分配。
    prefill: Option<Prefill>,
    scratch: Scratch,
    model: Arc<GpuModel>,
    capacity: usize,
    position: usize,
    logits: Vec<f32>,
    has_logits: bool,
    seconds: f64,
    compute_logits: bool,
    capture_hidden: bool,
    hidden: Vec<f32>,
    has_hidden: bool,
}

impl GpuSession {
    /// 最多 `max_context` 个位置（不超过模型的 max_context）。
    pub fn new(model: Arc<GpuModel>, max_context: usize) -> Result<Self> {
        Self::allocate(model, max_context, false)
    }

    /// 释放旧会话，再用相同权重建立空会话。不保留 KV、输出或读回设置。
    /// 从小批量会话切到大工作区时，先分配预填充缓冲，避免逐层 KV 分配后
    /// 大块注意力缓冲访问变慢。显存不足时仍可按需分配，允许只做解码。
    pub fn recreate(self, max_context: usize) -> Result<Self> {
        let model = Arc::clone(&self.model);
        let reserve = self.prefill.is_some()
            && max_context > self.capacity
            && max_context <= MAX_CONTEXT
            && max_context <= model.config.max_context
            && max_context >= PREFILL_BATCH
            && prefill_batch(max_context, model.config.q_dim()) < PREFILL_BATCH;
        drop(self);
        if reserve && let Ok(session) = Self::allocate(Arc::clone(&model), max_context, true) {
            return Ok(session);
        }
        Self::new(model, max_context)
    }

    fn allocate(model: Arc<GpuModel>, max_context: usize, reserve: bool) -> Result<Self> {
        let config = &model.config;
        if max_context == 0 || max_context > config.max_context || max_context > MAX_CONTEXT {
            return Err(Error(format!(
                "上下文长度 {max_context} 超出模型的 {}",
                config.max_context
            )));
        }
        let vocab = config.vocab_size;
        let hidden_size = config.hidden_size;
        let prefill = if reserve {
            let rows = prefill_batch(max_context, config.q_dim());
            Some(Prefill::new(&model, max_context, rows)?)
        } else {
            None
        };
        let scratch = Scratch::new(&model, max_context)?;
        let recording = scratch.record(&model, &|_| true, DEFAULT_IO)?;
        Ok(Self {
            model,
            capacity: max_context,
            position: 0,
            logits: vec![0.0; vocab],
            has_logits: false,
            seconds: 0.0,
            recording,
            scratch,
            prefill,
            variants: HashMap::new(),
            finishers: HashMap::new(),
            compute_logits: true,
            capture_hidden: false,
            hidden: vec![0.0; hidden_size],
            has_hidden: false,
        })
    }

    /// 是否计算 logits（默认计算）。只需要隐藏状态时关掉，省去 LM Head。
    pub fn set_compute_logits(&mut self, enabled: bool) {
        self.compute_logits = enabled;
    }

    /// 是否在每一步同时读回隐藏状态（默认不读，[`GpuSession::hidden_state`] 需要时另行计算）。
    /// 每一步都要用隐藏状态时打开，省去额外的一次提交。
    pub fn set_capture_hidden(&mut self, enabled: bool) {
        self.capture_hidden = enabled;
    }

    fn io(&self, embedded: bool) -> Io {
        Io {
            embedded,
            logits: self.compute_logits,
            hidden: self.capture_hidden,
        }
    }

    /// 一个 token 的前向（按输入与输出的组合）。
    fn step_recording(&mut self, io: Io) -> Result<&Recording> {
        if io == DEFAULT_IO {
            return Ok(&self.recording);
        }
        if !self.variants.contains_key(&io) {
            let recording = self.scratch.record(&self.model, &|_| true, io)?;
            self.variants.insert(io, recording);
        }
        Ok(&self.variants[&io])
    }

    /// 读回这一步的结果（logits 与隐藏状态），直接写入预分配缓冲区，无中间分配与二次复制。
    fn collect(&mut self, io: Io) {
        self.has_logits = io.logits;
        if io.logits {
            self.scratch.logits_host.read_f32(0, &mut self.logits);
        }
        self.has_hidden = io.hidden;
        if io.hidden {
            self.scratch.hidden_host.read_f32(0, &mut self.hidden);
        }
    }

    /// 处理一个嵌入向量（hidden 个值）代替 token，之后同 [`GpuSession::decode`]。
    pub fn decode_embedding(&mut self, embedding: &[f32]) -> Result<()> {
        let config = &self.model.config;
        if embedding.len() != config.hidden_size {
            return Err(Error(format!(
                "嵌入的长度 {} 不是 hidden {}",
                embedding.len(),
                config.hidden_size
            )));
        }
        if self.position >= self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        self.steps(1, true, |scratch, position, _| {
            scratch.step.write(0, bytes_of(&[position as u32, 0]));
            scratch.input_host.write(0, bytes_of(embedding));
        })
    }

    /// 依次处理若干个嵌入向量（每个 hidden 个值）代替 token，之后同 [`GpuSession::prefill`]。
    pub fn prefill_embeddings(&mut self, embeddings: &[f32]) -> Result<()> {
        let hidden = self.model.config.hidden_size;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(hidden) {
            return Err(Error(format!(
                "嵌入的长度 {} 不是 hidden {} 的正整数倍",
                embeddings.len(),
                hidden
            )));
        }
        let count = embeddings.len() / hidden;
        if self.position + count > self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        if count < SMALL_PREFILL {
            return self.steps(count, true, |scratch, position, index| {
                scratch.step.write(0, bytes_of(&[position as u32, 0]));
                let embedding = &embeddings[index * hidden..(index + 1) * hidden];
                scratch.input_host.write(0, bytes_of(embedding));
            });
        }
        self.run_prefill(count, true, |prefill, first, batch| {
            prefill.input.write(
                0,
                bytes_of(&embeddings[first * hidden..(first + batch) * hidden]),
            );
        })
    }

    /// 最后的 RMSNorm 的输出（LM Head 之前的隐藏状态），与 CPU 的 `Session::hidden_state` 相同。
    /// 没有打开 [`GpuSession::set_capture_hidden`] 时另行提交一次计算。
    pub fn hidden_state(&mut self) -> Result<&[f32]> {
        if self.position == 0 {
            return Err(Error("还没有隐藏状态".into()));
        }
        if !self.has_hidden {
            let io = Io {
                embedded: false,
                logits: false,
                hidden: true,
            };
            if !self.finishers.contains_key(&io) {
                let recording = self.scratch.record(&self.model, &|_| false, io)?;
                self.finishers.insert(io, recording);
            }
            self.model.gpu.run(&self.finishers[&io])?;
            self.scratch.hidden_host.read_f32(0, &mut self.hidden);
            self.has_hidden = true;
        }
        Ok(&self.hidden)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// 最多的位置数。
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 回到空上下文（KV Cache 中旧的内容不会再被读到）。
    pub fn reset(&mut self) {
        self.position = 0;
        self.has_logits = false;
        self.has_hidden = false;
    }

    /// 处理一个 token，之后 [`GpuSession::last_logits`] 是下一个 token 的 logits。
    pub fn decode(&mut self, token: u32) -> Result<()> {
        let config = &self.model.config;
        if token as usize >= config.vocab_size {
            return Err(Error(format!("token {token} 超出词表")));
        }
        if self.position >= self.capacity {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        self.steps(1, false, |scratch, position, _| {
            scratch.step.write(0, bytes_of(&[position as u32, token]));
        })
    }

    /// 逐个位置按 decode 处理 `count` 个位置，`write(scratch, 位置, 序号)` 写入这一步的输入。
    /// 只有最后一步算 logits 与隐藏状态。调用方已核对上下文的容量与输入。
    fn steps(
        &mut self,
        count: usize,
        embedded: bool,
        mut write: impl FnMut(&mut Scratch, usize, usize),
    ) -> Result<()> {
        self.has_logits = false;
        self.has_hidden = false;
        let mut seconds = 0.0;
        for index in 0..count {
            let last = index + 1 == count;
            let io = if last {
                self.io(embedded)
            } else {
                Io {
                    embedded,
                    logits: false,
                    hidden: false,
                }
            };
            write(&mut self.scratch, self.position, index);
            let model = self.model.clone();
            let recording = self.step_recording(io)?;
            seconds += model.gpu.run(recording)?;
            self.position += 1;
            if last {
                self.collect(io);
            }
        }
        self.seconds = seconds;
        Ok(())
    }

    /// 依次处理 `tokens`，之后 [`GpuSession::last_logits`] 是下一个 token 的 logits。
    ///
    /// 每次最多 [`PREFILL_BATCH`] 个 token：权重读一次用于多个 token（见内核 `prefill`）；少于
    /// [`SMALL_PREFILL`] 个时逐个 decode。每个 token 的运算与 [`GpuSession::decode`] 相同，结果
    /// 逐位相同，也与 CPU 的 prefill 相同。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<()> {
        self.validate_prompt(tokens)?;
        if tokens.len() < SMALL_PREFILL {
            return self.steps(tokens.len(), false, |scratch, position, index| {
                scratch
                    .step
                    .write(0, bytes_of(&[position as u32, tokens[index]]));
            });
        }
        self.run_prefill(tokens.len(), false, |prefill, first, batch| {
            prefill
                .step
                .write(4, bytes_of(&tokens[first..first + batch]));
        })
    }

    // 性能分析可以显式请求完整的 256 行。即使为此扩容，普通推理仍使用原来的分块。
    fn prepare_prefill(&mut self, minimum: usize) -> Result<usize> {
        let limit = prefill_batch(self.capacity, self.model.config.q_dim());
        let needed = limit.max(minimum);
        if self.prefill.as_ref().is_none_or(|p| p.rows < needed) {
            // 探测不同批大小最多扩容一次。先回收旧命令和工作区，避免同时占用两份显存。
            let rows = if minimum > limit {
                PREFILL_BATCH.min(self.capacity)
            } else {
                limit
            };
            self.prefill = None;
            self.prefill = Some(Prefill::new(&self.model, self.capacity, rows)?);
        }
        Ok(limit)
    }

    /// 按批 prefill `count` 个位置：`fill(prefill, 第一个, 个数)` 把 token 或嵌入直接写到
    /// 常驻映射缓冲区。最后一批与 LM Head 一并提交，只等一次栅栏。
    fn run_prefill(
        &mut self,
        count: usize,
        embedded: bool,
        mut fill: impl FnMut(&mut Prefill, usize, usize),
    ) -> Result<()> {
        let limit = self.prepare_prefill(0)?;
        let started = std::time::Instant::now();
        let io = self.io(false);
        if (io.logits || io.hidden) && !self.finishers.contains_key(&io) {
            let recording = self
                .scratch
                .record(&self.model, &|stage| stage == Stage::Head, io)?;
            self.finishers.insert(io, recording);
        }
        self.has_logits = false;
        self.has_hidden = false;
        let prefill = self.prefill.as_mut().expect("刚建立");
        for first in (0..count).step_by(limit) {
            let batch = limit.min(count - first);
            prefill.step.write(0, bytes_of(&[self.position as u32]));
            fill(prefill, first, batch);
            let recording = prefill.recording(&self.model, &self.scratch, batch, embedded)?;
            if first + batch == count && (io.logits || io.hidden) {
                self.model.gpu.run_pair(recording, &self.finishers[&io])?;
            } else {
                self.model.gpu.run(recording)?;
            }
            self.position += batch;
        }
        self.collect(io);
        self.seconds = started.elapsed().as_secs_f64();
        Ok(())
    }

    pub fn last_logits(&self) -> Result<&[f32]> {
        if !self.has_logits {
            return Err(Error("还没有 logits".into()));
        }
        Ok(&self.logits)
    }

    /// 上一个 token 在 GPU 上用的秒数（从提交到完成）。
    pub fn last_seconds(&self) -> f64 {
        self.seconds
    }

    /// 录制的调度次数（每个 token）。
    pub fn dispatches(&self) -> usize {
        self.recording.dispatches()
    }

    fn validate_prompt(&self, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error("prefill 的 token 不能为空".into()));
        }
        if tokens.len() > self.capacity - self.position {
            return Err(Error(format!("上下文已满（{} 个位置）", self.capacity)));
        }
        let vocab = self.model.config.vocab_size;
        if let Some(token) = tokens.iter().find(|token| **token as usize >= vocab) {
            return Err(Error(format!("token {token} 超出词表")));
        }
        Ok(())
    }

    /// 从当前位置起，对一批 `tokens` 个 token 的 prefill 分别计时每一类调度（毫秒，一批的总时间）。
    /// 会覆盖 KV Cache，之后需 [`GpuSession::reset`] 或丢弃这个上下文。
    pub fn profile_prefill(&mut self, tokens: &[u32], repeat: usize) -> Result<Vec<(Stage, f64)>> {
        if tokens.len() > PREFILL_BATCH {
            return Err(Error("profile_prefill：token 太多".into()));
        }
        self.validate_prompt(tokens)?;
        self.prepare_prefill(tokens.len())?;
        let prefill = self.prefill.as_mut().expect("刚建立");
        let mut step = vec![self.position as u32];
        step.extend_from_slice(tokens);
        prefill.step.write(0, bytes_of(&step));
        let mut result = Vec::new();
        for stage in Stage::ALL {
            // 保留元组，提前返回时先析构命令，再释放其引用的参数缓冲。
            let batch = prefill.record(
                &self.model,
                &self.scratch,
                tokens.len(),
                &|other| other == stage,
                false,
            )?;
            self.model.gpu.run(&batch.0)?;
            let mut total = 0.0;
            for _ in 0..repeat.max(1) {
                total += self.model.gpu.run(&batch.0)?;
            }
            result.push((stage, total / repeat.max(1) as f64 * 1e3));
        }
        self.has_logits = false;
        Ok(result)
    }

    /// 在当前位置分别计时每一类调度（各自单独录制、提交 `repeat` 次取平均），返回毫秒。
    /// 会覆盖中间结果与当前位置的 KV Cache，之后需 [`GpuSession::reset`] 或丢弃这个上下文。
    pub fn profile(&mut self, repeat: usize) -> Result<Vec<(Stage, f64)>> {
        let position = self.position.min(self.capacity - 1);
        self.scratch.step.write(0, bytes_of(&[position as u32, 0]));
        let mut result = Vec::new();
        for stage in Stage::ALL {
            let recording =
                self.scratch
                    .record(&self.model, &|other| other == stage, DEFAULT_IO)?;
            self.model.gpu.run(&recording)?;
            let mut total = 0.0;
            for _ in 0..repeat.max(1) {
                total += self.model.gpu.run(&recording)?;
            }
            result.push((stage, total / repeat.max(1) as f64 * 1e3));
        }
        self.has_logits = false;
        Ok(result)
    }
}

/// 矩阵乘向量读的两个权重缓冲区（INT8：码与还原系数；Q4：半字节与组码、行系数）与组数。
trait MatvecWeights {
    fn buffers(&self) -> [&Buffer; 2];
    fn groups(&self) -> u32;
}

impl MatvecWeights for Matrix {
    fn buffers(&self) -> [&Buffer; 2] {
        [&self.codes, &self.descales]
    }

    fn groups(&self) -> u32 {
        Matrix::groups(self)
    }
}

impl MatvecWeights for Q4Weights {
    fn buffers(&self) -> [&Buffer; 2] {
        [&self.nibbles, &self.meta]
    }

    fn groups(&self) -> u32 {
        self.blocks()
    }
}

/// 矩阵乘向量的一次调度：0、1 权重，2 输入，3 范数权重，4 输出，5 偏置，6 参数，7 step。
struct MatvecCall<'a> {
    pipeline: &'a Pipeline,
    matrix: &'a dyn MatvecWeights,
    input: &'a Buffer,
    norm: &'a Buffer,
    output: &'a Buffer,
    bias: &'a Buffer,
    params: &'a Buffer,
    step: &'a Buffer,
}

impl<'a> MatvecCall<'a> {
    fn buffers(&self) -> [&'a Buffer; 8] {
        let [first, second] = self.matrix.buffers();
        [
            first,
            second,
            self.input,
            self.norm,
            self.output,
            self.bias,
            self.params,
            self.step,
        ]
    }

    fn groups(&self) -> [u32; 3] {
        [self.matrix.groups(), 1, 1]
    }
}

/// f16 的 K 按 8 个维度一组、组内位置连续存放。容量上限 8192，高位可标记布局。
/// RoPE 写缓存、单步解码与批量注意力必须使用同一个标记。
fn cache_capacity(kind: Kind, capacity: usize) -> u32 {
    capacity as u32 | (u32::from(kind != Kind::Dense) << 31)
}

// 以录制时的缓存容量确定网格。合并两个 Q 后至少保留 128 个工作组。
fn pair_queries(kind: Kind, chunks: usize, heads: usize, kv_heads: usize, dim: usize) -> bool {
    kind != Kind::Dense
        && matches!(dim, 64 | 128)
        && chunks > 16
        && chunks * heads >= 256
        && heads.is_multiple_of(2 * kv_heads)
}

#[test]
fn query_pairing_requires_striped_f16_and_enough_workgroups() {
    assert!(pair_queries(Kind::Int8, 32, 8, 4, 128));
    assert!(pair_queries(Kind::Q4, 17, 16, 4, 64));
    assert!(!pair_queries(Kind::Dense, 32, 16, 4, 128));
    assert!(!pair_queries(Kind::Int8, 16, 16, 4, 128));
    assert!(!pair_queries(Kind::Int8, 31, 8, 4, 128));
    assert!(!pair_queries(Kind::Int8, 32, 12, 4, 128));
    assert!(!pair_queries(Kind::Q4, 32, 16, 4, 32));
    assert!(!pair_queries(Kind::Q4, 32, 16, 4, 256));
}

// 注意力缓冲区整块绑定。校验后才能分配，且其中的 u32 字偏移都能放进内核参数。
fn attention_bytes(name: &str, dimensions: &[usize], limit: usize) -> Result<usize> {
    dimensions
        .iter()
        .try_fold(size_of::<u32>(), |size, &dim| size.checked_mul(dim))
        .filter(|&bytes| bytes <= limit)
        .ok_or_else(|| unsupported(format!("{name} 超过设备存储缓冲区上限 {limit} 字节")))
}

#[test]
fn attention_buffers_respect_storage_range_and_checked_products() {
    let limit = 128 * 1024 * 1024;
    assert_eq!(
        attention_bytes("KV", &[2, 16, 8192, 128], limit).unwrap(),
        limit
    );
    assert!(attention_bytes("KV", &[2, 17, 8192, 128], limit).is_err());
    assert!(attention_bytes("partials", &[128, 32, 64, 130], limit).is_err());
    assert!(attention_bytes("partials", &[usize::MAX, 2], usize::MAX).is_err());
}

impl Scratch {
    fn new(model: &GpuModel, capacity: usize) -> Result<Self> {
        let config = &model.config;
        let gpu = &model.gpu;
        let (hidden, inner) = (config.hidden_size, config.intermediate_size);
        let (heads, kv_heads, head_dim) =
            (config.head_count, config.kv_head_count, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        let chunks = capacity.div_ceil(ATTENTION_CHUNK);
        let half = head_dim / 2;
        let shift = model.shift();
        let epsilon = config.norm_eps.to_bits();
        let mut table = Vec::with_capacity(capacity * half * 2);
        for position in 0..capacity {
            for (sine, cosine) in rope_table(config, position) {
                table.push(sine);
                table.push(cosine);
            }
        }
        // 每个位置一行：f16 缓存 head_dim / 2 个 u32，f32 缓存 head_dim 个。
        let row_words = match model.kind {
            Kind::Int8 | Kind::Q4 => half,
            Kind::Dense => head_dim,
        };
        let limit = gpu.max_storage_buffer_range();
        let kv_bytes = attention_bytes("KV", &[2, kv_heads, capacity, row_words], limit)?;
        let v_offset = kv_bytes / (2 * size_of::<u32>());
        let partial_bytes = attention_bytes("partials", &[chunks, heads, head_dim + 2], limit)?;
        let head_width = hidden.next_multiple_of(model.block.max(1));
        let mut zero_sizes = Vec::with_capacity(config.layer_count + 10);
        for _ in 0..config.layer_count {
            zero_sizes.push(kv_bytes);
        }
        zero_sizes.extend_from_slice(&[
            hidden * 4,
            hidden * 4,
            (q_dim + 2 * kv_dim) * 4,
            inner * 4,
            partial_bytes,
            q_dim * 4,
            config.vocab_size * 4,
            head_width * 4,
            (head_width / 32) * 4,
            (head_width / 32) * 4,
        ]);
        let mut zeroed = gpu.zeroed_many(&zero_sizes)?;
        let mut z_tail = zeroed.split_off(config.layer_count).into_iter();
        let caches = zeroed;
        let state = z_tail.next().expect("state");
        let normalized = z_tail.next().expect("normalized");
        let qkv = z_tail.next().expect("qkv");
        let hidden_buf = z_tail.next().expect("hidden");
        let partials = z_tail.next().expect("partials");
        let merged = z_tail.next().expect("merged");
        let logits = z_tail.next().expect("logits");
        let head_values = z_tail.next().expect("head_values");
        let head_sums = z_tail.next().expect("head_sums");
        let head_scales = z_tail.next().expect("head_scales");

        let mut constants = Constants::default();
        let embed = match &model.embedding {
            Table::Int8(matrix) => {
                constants.intern(&[hidden as u32, matrix.row_shift, matrix.blocks as u32, shift])
            }
            Table::Q4(matrix) => constants.intern(&[
                hidden as u32,
                matrix.groups as u32,
                matrix.scale_offset as u32,
            ]),
            _ => constants.intern(&[hidden as u32]),
        };
        let norm = constants.intern(&[hidden as u32, epsilon]);
        let head_norm = constants.intern(&[hidden as u32, epsilon, shift, head_width as u32]);
        let rope = constants.intern(&[
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            cache_capacity(model.kind, capacity),
            u32::from(config.qk_norm),
            match config.rope_mode {
                RopeMode::HalfSplit => 0,
                RopeMode::Interleaved => 1,
            },
            epsilon,
            v_offset as u32,
        ]);
        let scale = (head_dim as f32).sqrt().recip();
        let attention = constants.intern(&[
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            cache_capacity(model.kind, capacity),
            (65536usize).div_ceil(heads / kv_heads) as u32,
            0,
            scale.to_bits(),
            v_offset as u32,
        ]);
        // [输出个数, row_shift, blocks, block_shift, 偏置, n, eps 的位, heads, log2(head_dim)]
        let matvec = |matrix: &Matrix, bias: bool, n: usize| {
            [
                matrix.outputs as u32,
                matrix.row_shift | (u32::from(matrix.shared_rows) << 31),
                matrix.blocks as u32,
                shift,
                u32::from(bias),
                n as u32,
                epsilon,
                heads as u32,
                head_dim.trailing_zeros(),
            ]
        };
        // Q4：[输出个数, scale_offset, 组数, 5, 偏置, n, eps 的位, heads, log2(head_dim)]
        let q4 = |matrix: &Q4Weights, bias: bool, n: usize| {
            [
                matrix.outputs as u32,
                matrix.scale_offset as u32,
                matrix.groups as u32,
                Q4_GROUP.trailing_zeros(),
                u32::from(bias),
                n as u32,
                epsilon,
                heads as u32,
                head_dim.trailing_zeros(),
            ]
        };
        // Q4 的 LM Head 先量化一次：[n, 组数, 每行的长度]。
        let head_quantize = constants.intern(&[
            hidden as u32,
            hidden.div_ceil(Q4_GROUP) as u32,
            hidden as u32,
        ]);
        // f32 矩阵：[输出个数, 列数, 偏置]。
        let dense = |matrix: &Dense, bias: bool| {
            [
                matrix.outputs as u32,
                matrix.columns as u32,
                u32::from(bias),
            ]
        };
        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let bias = layer.bias.is_some();
            layers.push(match &layer.projections {
                Projections::Int8 {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&matvec(qkv, bias, hidden)),
                    constants.intern(&matvec(o, false, q_dim)),
                    constants.intern(&matvec(gate_up, false, hidden)),
                    constants.intern(&matvec(down, false, inner)),
                ],
                Projections::Q4 {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&q4(qkv, bias, hidden)),
                    constants.intern(&q4(o, false, q_dim)),
                    constants.intern(&q4(gate_up, false, hidden)),
                    constants.intern(&q4(down, false, inner)),
                ],
                Projections::Dense {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&dense(qkv, bias)),
                    constants.intern(&dense(o, false)),
                    constants.intern(&dense(gate_up, false)),
                    constants.intern(&dense(down, false)),
                ],
            });
        }
        let head = match model.head.as_ref().unwrap_or(&model.embedding) {
            Table::Int8(matrix) => constants.intern(&matvec(matrix, false, hidden)),
            Table::Q4(matrix) => constants.intern(&q4(matrix, false, hidden)),
            Table::F32(matrix) => constants.intern(&dense(matrix, false)),
            Table::Bf16(_) => constants.intern(&[config.vocab_size as u32, hidden as u32]),
        };
        let merge = constants.intern(&[heads as u32, head_dim as u32, q_dim as u32, chunks as u32]);
        let params = constants.upload(gpu)?;
        Ok(Self {
            state,
            normalized,
            qkv,
            hidden: hidden_buf,
            partials,
            merged,
            logits,
            rope: gpu.upload(bytes_of(&table))?,
            caches,
            params,
            head_values,
            head_sums,
            head_scales,
            indices: Indices {
                embed,
                norm,
                head_norm,
                head_quantize,
                rope,
                attention,
                merge,
                layers,
                head,
            },
            step: gpu.host_buffer(8)?,
            logits_host: gpu.readback_buffer(config.vocab_size * 4)?,
            input_host: gpu.host_buffer(hidden * 4)?,
            hidden_host: gpu.readback_buffer(hidden * 4)?,
            capacity,
            v_offset,
            chunks,
        })
    }

    /// 录制一个 token 的前向中 `keep` 选中的调度。`io.embedded` 时输入是 `input_host` 中的嵌入
    /// （代替嵌入一步），`io.logits` 为 false 时不算 LM Head，`io.hidden` 时最后另算 RMSNorm 并读回
    /// 隐藏状态（不受 `keep` 影响）。
    fn record(&self, model: &GpuModel, keep: &dyn Fn(Stage) -> bool, io: Io) -> Result<Recording> {
        let keep = |stage: Stage| keep(stage) && (stage != Stage::Head || io.logits);
        let config = &model.config;
        let pipelines = &model.pipelines;
        let hidden = config.hidden_size;
        let (heads, kv_heads) = (config.head_count, config.kv_head_count);
        let dummy = &model.dummy;
        // 每个 KV 头的 Q 头数为偶数时，相邻两个 Q 一定共用 K、V。
        // 仅为长分条 f16 缓存按需创建，短上下文、f32 和预填充仍用原管线。
        let (attention, query_groups) =
            if pair_queries(model.kind, self.chunks, heads, kv_heads, config.head_dim) {
                (model.gpu.cached_pipeline(crate::ATTENTION_GQA2)?, heads / 2)
            } else {
                (Arc::clone(&pipelines.attention), heads)
            };
        let indices = &self.indices;
        let p = |index: usize| &self.params[index];
        let groups = |count: usize, per: usize| [count.div_ceil(per) as u32, 1, 1];
        let (state, step) = (&self.state, &self.step);
        let call = |pipeline, matrix, input, norm, output, bias, params| MatvecCall {
            pipeline,
            matrix,
            input,
            norm,
            output,
            bias,
            params: p(params),
            step,
        };
        // 嵌入、LM Head（另有一次 RMSNorm 或量化）、隐藏状态，每层最多 9 次（f32 模型；INT8 模型 6 次）。
        let capacity = 4 + model.layers.len() * 9;
        model.gpu.record(capacity, |r| {
            if io.embedded && keep(Stage::Embed) {
                r.copy(&self.input_host, state, hidden * 4);
            }
            let mut dispatch =
                |stage: Stage, pipeline: &Pipeline, buffers: &[&Buffer], groups: [u32; 3]| {
                    if keep(stage) && !(io.embedded && stage == Stage::Embed) {
                        r.dispatch(pipeline, buffers, groups)
                    } else {
                        Ok(())
                    }
                };
            match &model.embedding {
                Table::Bf16(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[table, state, step, p(indices.embed)],
                    groups(hidden / 2, 256),
                )?,
                Table::F32(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[&table.weights, state, step, p(indices.embed)],
                    groups(hidden, 256),
                )?,
                Table::Int8(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        &matrix.codes,
                        &matrix.descales,
                        state,
                        step,
                        p(indices.embed),
                    ],
                    groups(hidden, 256),
                )?,
                Table::Q4(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[&matrix.nibbles, &matrix.meta, state, step, p(indices.embed)],
                    groups(hidden, 256),
                )?,
            }
            // RMSNorm（f32 模型）：state → normalized。
            let norm = |dispatch: &mut Dispatch<'_>, stage: Stage, weight: &Buffer| {
                dispatch(
                    stage,
                    &pipelines.rms_norm,
                    &[state, weight, &self.normalized, p(indices.norm)],
                    [1, 1, 1],
                )
            };
            // f32 矩阵乘向量：0 权重，1 输入，2 输出，3 偏置，4 参数。
            let dense = |dispatch: &mut Dispatch<'_>,
                         stage: Stage,
                         pipeline: &Pipeline,
                         matrix: &Dense,
                         input: &Buffer,
                         output: &Buffer,
                         bias: &Buffer,
                         params: usize| {
                dispatch(
                    stage,
                    pipeline,
                    &[&matrix.weights, input, output, bias, p(params)],
                    [matrix.groups(), 1, 1],
                )
            };
            for ((layer, cache), index) in
                model.layers.iter().zip(&self.caches).zip(&indices.layers)
            {
                if !layer.attention_skipped {
                    let bias = layer.bias.as_ref().unwrap_or(dummy);
                    match &layer.projections {
                        Projections::Int8 { qkv, .. } => {
                            let qkv = call(
                                &pipelines.int8().norm,
                                qkv,
                                state,
                                &layer.attn_norm,
                                &self.qkv,
                                bias,
                                index[0],
                            );
                            dispatch(Stage::Qkv, qkv.pipeline, &qkv.buffers(), qkv.groups())?;
                        }
                        Projections::Q4 { qkv, .. } => {
                            let qkv = call(
                                &pipelines.q4().norm,
                                qkv,
                                state,
                                &layer.attn_norm,
                                &self.qkv,
                                bias,
                                index[0],
                            );
                            dispatch(Stage::Qkv, qkv.pipeline, &qkv.buffers(), qkv.groups())?;
                        }
                        Projections::Dense { qkv, .. } => {
                            norm(&mut dispatch, Stage::Qkv, &layer.attn_norm)?;
                            dense(
                                &mut dispatch,
                                Stage::Qkv,
                                &pipelines.dense().matvec,
                                qkv,
                                &self.normalized,
                                &self.qkv,
                                bias,
                                index[0],
                            )?;
                        }
                    }
                    dispatch(
                        Stage::Rope,
                        &pipelines.rope,
                        &[
                            &self.qkv,
                            layer.norms.as_ref().unwrap_or(dummy),
                            &self.rope,
                            cache,
                            step,
                            p(indices.rope),
                        ],
                        [(heads + 2 * kv_heads) as u32, 1, 1],
                    )?;
                    dispatch(
                        Stage::Attention,
                        &attention,
                        &[
                            &self.qkv,
                            cache,
                            cache,
                            &self.partials,
                            step,
                            p(indices.attention),
                        ],
                        [self.chunks as u32, query_groups as u32, 1],
                    )?;
                    match &layer.projections {
                        Projections::Int8 { o, .. } => {
                            let output = call(
                                &pipelines.int8().merge_add,
                                o,
                                &self.partials,
                                dummy,
                                state,
                                dummy,
                                index[1],
                            );
                            dispatch(
                                Stage::Output,
                                output.pipeline,
                                &output.buffers(),
                                output.groups(),
                            )?;
                        }
                        Projections::Q4 { o, .. } => {
                            let output = call(
                                &pipelines.q4().merge_add,
                                o,
                                &self.partials,
                                dummy,
                                state,
                                dummy,
                                index[1],
                            );
                            dispatch(
                                Stage::Output,
                                output.pipeline,
                                &output.buffers(),
                                output.groups(),
                            )?;
                        }
                        Projections::Dense { o, .. } => {
                            dispatch(
                                Stage::Output,
                                &pipelines.dense().merge,
                                &[&self.partials, step, &self.merged, p(indices.merge)],
                                [heads as u32, 1, 1],
                            )?;
                            dense(
                                &mut dispatch,
                                Stage::Output,
                                &pipelines.dense().matvec_add,
                                o,
                                &self.merged,
                                state,
                                dummy,
                                index[1],
                            )?;
                        }
                    }
                }
                if !layer.mlp_skipped {
                    match &layer.projections {
                        Projections::Int8 { gate_up, down, .. } => {
                            let gate_up = call(
                                &pipelines.int8().norm_swiglu,
                                gate_up,
                                state,
                                &layer.ffn_norm,
                                &self.hidden,
                                dummy,
                                index[2],
                            );
                            dispatch(
                                Stage::GateUp,
                                gate_up.pipeline,
                                &gate_up.buffers(),
                                gate_up.groups(),
                            )?;
                            let down = call(
                                &pipelines.int8().quantize_add,
                                down,
                                &self.hidden,
                                dummy,
                                state,
                                dummy,
                                index[3],
                            );
                            dispatch(Stage::Down, down.pipeline, &down.buffers(), down.groups())?;
                        }
                        Projections::Q4 { gate_up, down, .. } => {
                            let gate_up = call(
                                &pipelines.q4().norm_swiglu,
                                gate_up,
                                state,
                                &layer.ffn_norm,
                                &self.hidden,
                                dummy,
                                index[2],
                            );
                            dispatch(
                                Stage::GateUp,
                                gate_up.pipeline,
                                &gate_up.buffers(),
                                gate_up.groups(),
                            )?;
                            let down = call(
                                &pipelines.q4().quantize_add,
                                down,
                                &self.hidden,
                                dummy,
                                state,
                                dummy,
                                index[3],
                            );
                            dispatch(Stage::Down, down.pipeline, &down.buffers(), down.groups())?;
                        }
                        Projections::Dense { gate_up, down, .. } => {
                            norm(&mut dispatch, Stage::GateUp, &layer.ffn_norm)?;
                            dense(
                                &mut dispatch,
                                Stage::GateUp,
                                &pipelines.dense().matvec_swiglu,
                                gate_up,
                                &self.normalized,
                                &self.hidden,
                                dummy,
                                index[2],
                            )?;
                            dense(
                                &mut dispatch,
                                Stage::Down,
                                &pipelines.dense().matvec_add,
                                down,
                                &self.hidden,
                                state,
                                dummy,
                                index[3],
                            )?;
                        }
                    }
                }
            }
            match model.head.as_ref().unwrap_or(&model.embedding) {
                Table::Int8(matrix) => {
                    // 先量化一次，各组只读量化好的激活。
                    dispatch(
                        Stage::Head,
                        &pipelines.int8().norm_rows,
                        &[
                            state,
                            &model.final_norm,
                            &self.head_values,
                            &self.head_sums,
                            &self.head_scales,
                            p(indices.head_norm),
                        ],
                        [1, 1, 1],
                    )?;
                    let head = call(
                        &pipelines.int8().loaded,
                        matrix,
                        &self.head_values,
                        &self.head_scales,
                        &self.logits,
                        dummy,
                        indices.head,
                    );
                    dispatch(Stage::Head, head.pipeline, &head.buffers(), head.groups())?;
                }
                Table::Q4(matrix) => {
                    // RMSNorm 后量化一次，各组只读量化好的激活。
                    norm(&mut dispatch, Stage::Head, &model.final_norm)?;
                    dispatch(
                        Stage::Head,
                        &pipelines.q4().quantize_rows,
                        &[
                            &self.normalized,
                            &self.head_values,
                            &self.head_scales,
                            p(indices.head_quantize),
                        ],
                        groups(hidden.div_ceil(Q4_GROUP), 64),
                    )?;
                    let head = call(
                        &pipelines.q4().loaded,
                        matrix,
                        &self.head_values,
                        &self.head_scales,
                        &self.logits,
                        dummy,
                        indices.head,
                    );
                    dispatch(Stage::Head, head.pipeline, &head.buffers(), head.groups())?;
                }
                Table::Bf16(table) => {
                    norm(&mut dispatch, Stage::Head, &model.final_norm)?;
                    dispatch(
                        Stage::Head,
                        pipelines.bf16.as_ref().expect("bf16 LM Head 已建立管线"),
                        &[table, &self.normalized, &self.logits, p(indices.head)],
                        groups(config.vocab_size, 32),
                    )?;
                }
                Table::F32(table) => {
                    norm(&mut dispatch, Stage::Head, &model.final_norm)?;
                    dense(
                        &mut dispatch,
                        Stage::Head,
                        &pipelines.dense().matvec,
                        table,
                        &self.normalized,
                        &self.logits,
                        dummy,
                        indices.head,
                    )?;
                }
            }
            if keep(Stage::Head) {
                r.copy(&self.logits, &self.logits_host, config.vocab_size * 4);
            }
            if io.hidden {
                r.dispatch(
                    &pipelines.rms_norm,
                    &[state, &model.final_norm, &self.normalized, p(indices.norm)],
                    [1, 1, 1],
                )?;
                r.copy(&self.normalized, &self.hidden_host, hidden * 4);
            }
            Ok(())
        })
    }
}

/// 默认的一步：输入 token，算 logits，不读回隐藏状态。
const DEFAULT_IO: Io = Io {
    embedded: false,
    logits: true,
    hidden: false,
};

/// 录制时的一次调度（按阶段筛选）。
type Dispatch<'a> = dyn FnMut(Stage, &Pipeline, &[&Buffer], [u32; 3]) -> Result<()> + 'a;

/// 批量 prefill 一次处理的最大 token 数。
pub const PREFILL_BATCH: usize = 256;

// 每个查询位置为每个 256 位置段保留一个 q_dim 长的 f32 向量，另有每头的两个统计量。
// 向量部分超过 16 MiB 时将批量减半。超过 16 段时可进一步降至 64 行。
fn prefill_batch(capacity: usize, q_dim: usize) -> usize {
    let chunks = capacity.div_ceil(ATTENTION_CHUNK);
    let budget = 16 * 1024 * 1024 / size_of::<f32>();
    let values = chunks.saturating_mul(q_dim);
    let limit = if chunks > 16 && values > 2 * budget / PREFILL_BATCH {
        PREFILL_BATCH / 4
    } else if values > budget / PREFILL_BATCH {
        PREFILL_BATCH / 2
    } else {
        PREFILL_BATCH
    };
    limit.min(capacity)
}

#[test]
fn prefill_batch_tracks_attention_workspace() {
    assert_eq!(prefill_batch(17, 2048), 17);
    assert_eq!(prefill_batch(2048, 2048), 256);
    assert_eq!(prefill_batch(2049, 2048), 128);
    assert_eq!(prefill_batch(4096, 2048), 128);
    assert_eq!(prefill_batch(4096, 1024), 256);
    assert_eq!(prefill_batch(4097, 2048), 64);
    assert_eq!(prefill_batch(8192, 2048), 64);
    assert_eq!(prefill_batch(8192, 1024), 128);
}

/// 批量 prefill 的显存与按批大小录制的命令。
struct Prefill {
    /// 按（批大小, 是否以嵌入为输入）录制的命令。声明在工作区之前，先等待命令结束再释放缓冲区。
    /// 最后一批把最后一个位置的 state 复制到 decode 的 state，再由会话算 LM Head 与隐藏状态。
    batches: HashMap<(usize, bool), (Recording, Vec<Buffer>)>,
    rows: usize,
    state: Buffer,
    qkv: Buffer,
    gate_up: Buffer,
    partials: Buffer,
    values: Buffer,
    sums: Buffer,
    scales: Buffer,
    /// Q4 模型：激活的码（每个 token 一行，每组 8 个 u32）。
    words: Buffer,
    step: Buffer,
    /// 以嵌入为输入时这一批的输入（每个位置 hidden 个 f32）。
    input: Buffer,
}

impl Prefill {
    fn new(model: &GpuModel, capacity: usize, batch: usize) -> Result<Self> {
        debug_assert!((1..=PREFILL_BATCH.min(capacity)).contains(&batch));
        let config = &model.config;
        let gpu = &model.gpu;
        let (hidden, inner, heads) = (
            config.hidden_size,
            config.intermediate_size,
            config.head_count,
        );
        let (q_dim, kv_dim, head_dim) = (config.q_dim(), config.kv_dim(), config.head_dim);
        let block = model.block.max(1);
        // INT8 模型：激活的码（每个 token 一行，补齐到整块）；f32 与 Q4 模型：RMSNorm 的输出与合并后的
        // 注意力输出（每个 token 一行 hidden 或 q_dim 个）。补齐到 32 的倍数（Q4 的整组）。
        let width = hidden
            .next_multiple_of(block)
            .max(q_dim)
            .max(inner.next_multiple_of(64))
            .next_multiple_of(32);
        let chunks = capacity.div_ceil(ATTENTION_CHUNK);
        // 每个输出缓冲区末尾留一个空位，GEMM 把超出范围的结果写到那里。f32 模型的 SwiGLU 输出
        // （每个 token 一行 intermediate 个）也写在 gate_up 里。单次批量清零消除 8 次 WDDM 栅栏等待。
        let words_bytes = if model.kind == Kind::Q4 {
            batch * (width / 32) * 8 * 4
        } else {
            16
        };
        let partial_bytes = attention_bytes(
            "prefill partials",
            &[batch, chunks, heads, head_dim + 2],
            gpu.max_storage_buffer_range(),
        )?;
        let mut z = gpu
            .zeroed_many(&[
                (batch * hidden + 1) * 4,
                (batch * (q_dim + 2 * kv_dim) + 1) * 4,
                (batch * 2 * inner + 1) * 4,
                partial_bytes,
                batch * width * 4,
                batch * (width / 32) * 4,
                batch * (width / 32) * 4,
                words_bytes,
            ])?
            .into_iter();
        Ok(Self {
            rows: batch,
            state: z.next().expect("state"),
            qkv: z.next().expect("qkv"),
            gate_up: z.next().expect("gate_up"),
            partials: z.next().expect("partials"),
            values: z.next().expect("values"),
            sums: z.next().expect("sums"),
            scales: z.next().expect("scales"),
            words: z.next().expect("words"),
            step: gpu.host_buffer((1 + batch) * 4)?,
            input: gpu.host_buffer(batch * hidden * 4)?,
            batches: HashMap::new(),
        })
    }

    /// `tokens` 个位置一批的命令（第一次用到时录制；非常规尾批缓存上限 8 个，避免显存无限增长）。
    fn recording(
        &mut self,
        model: &GpuModel,
        scratch: &Scratch,
        tokens: usize,
        embedded: bool,
    ) -> Result<&Recording> {
        let key = (tokens, embedded);
        if !self.batches.contains_key(&key) {
            if self.batches.len() >= 8 {
                let full = prefill_batch(scratch.capacity, model.config.q_dim());
                self.batches.retain(|&(size, _), _| size == full);
            }
            let batch = self.record(model, scratch, tokens, &|_| true, embedded)?;
            self.batches.insert(key, batch);
        }
        Ok(&self.batches[&key].0)
    }

    /// `embedded` 时输入是 `input` 中的嵌入，代替嵌入一步。
    fn record(
        &self,
        model: &GpuModel,
        scratch: &Scratch,
        tokens: usize,
        keep: &dyn Fn(Stage) -> bool,
        embedded: bool,
    ) -> Result<(Recording, Vec<Buffer>)> {
        let config = &model.config;
        let gpu = &model.gpu;
        let pipelines = &model.pipelines;
        let (hidden, inner) = (config.hidden_size, config.intermediate_size);
        let (heads, kv_heads, head_dim) =
            (config.head_count, config.kv_head_count, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        let qkv_dim = q_dim + 2 * kv_dim;
        let block = model.block.max(1);
        let use_int8_gemm32 = model.kind == Kind::Int8
            && tokens > 16
            && pipelines
                .int8
                .as_ref()
                .is_some_and(|p| p.gemm32_tile.is_some());
        // 同一批次的三种量化调度与四次矩阵乘必须同时切换布局。高位标记见
        // prefill::PACKED_CODES；16-token GEMM、LM Head 和不支持整数点积的设备保留 f32 码。
        let packed = u32::from(use_int8_gemm32) << 31;
        let shift = model.shift() | packed;
        let epsilon = config.norm_eps.to_bits();
        let chunks = scratch.chunks;
        let dummy = &model.dummy;
        let step = &self.step;
        let mut constants = Constants::default();
        let hidden_width = hidden.next_multiple_of(block);
        let inner_width = inner.next_multiple_of(block);
        let norm = constants.intern(&[hidden as u32, epsilon, shift, hidden_width as u32]);
        let swiglu = constants.intern(&[inner as u32, 0, shift, inner_width as u32]);
        let finish = constants.intern(&[
            heads as u32,
            head_dim as u32,
            shift,
            q_dim as u32,
            chunks as u32,
        ]);
        let scale = (head_dim as f32).sqrt().recip();
        let prefill_attn = constants.intern(&[
            heads as u32,
            kv_heads as u32,
            head_dim as u32,
            cache_capacity(model.kind, scratch.capacity),
            (65536usize).div_ceil(heads / kv_heads) as u32,
            tokens as u32,
            scale.to_bits(),
            scratch.v_offset as u32,
        ]);
        // INT8：[rows, blocks, 偏置, tokens, width, 输出每行的长度, 打包码标记]
        let gemm = |matrix: &Matrix, bias: bool, width: usize, stride: usize| {
            [
                matrix.rows as u32,
                matrix.blocks as u32,
                u32::from(bias),
                tokens as u32,
                width as u32,
                stride as u32,
                packed,
            ]
        };
        // Q4 激活的量化：[n, 组数, 输入每行的长度]。
        let quantize = |n: usize| [n as u32, n.div_ceil(Q4_GROUP) as u32, n as u32];
        let quantize_hidden = constants.intern(&quantize(hidden));
        let quantize_q = constants.intern(&quantize(q_dim));
        let quantize_inner = constants.intern(&quantize(inner));
        // Q4：[输出个数, scale_offset, 组数, 偏置, tokens, 输出每行的长度, 空位]
        let q4 = |matrix: &Q4Weights, bias: bool, stride: usize, spare: usize| {
            [
                matrix.outputs as u32,
                matrix.scale_offset as u32,
                matrix.groups as u32,
                u32::from(bias),
                tokens as u32,
                stride as u32,
                spare as u32,
            ]
        };
        // f32：[输出个数, 列数, 偏置, tokens, 输入每行的长度, 输出每行的长度, 空位]
        let dense = |matrix: &Dense, bias: bool, input: usize, output: usize, spare: usize| {
            [
                matrix.outputs as u32,
                matrix.columns as u32,
                u32::from(bias),
                tokens as u32,
                input as u32,
                output as u32,
                spare as u32,
            ]
        };
        let mut layers = Vec::new();
        for layer in &model.layers {
            let bias = layer.bias.is_some();
            layers.push(match &layer.projections {
                Projections::Int8 {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&gemm(qkv, bias, hidden_width, qkv_dim)),
                    constants.intern(&gemm(o, false, q_dim, hidden)),
                    constants.intern(&gemm(gate_up, false, hidden_width, 2 * inner)),
                    constants.intern(&gemm(down, false, inner_width, hidden)),
                ],
                Projections::Q4 {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&q4(qkv, bias, qkv_dim, tokens * qkv_dim)),
                    constants.intern(&q4(o, false, hidden, tokens * hidden)),
                    // SwiGLU 的输出写在 gate_up 缓冲区里，每个 token 一行 intermediate 个。
                    constants.intern(&q4(gate_up, false, inner, tokens * 2 * inner)),
                    constants.intern(&q4(down, false, hidden, tokens * hidden)),
                ],
                Projections::Dense {
                    qkv,
                    o,
                    gate_up,
                    down,
                } => [
                    constants.intern(&dense(qkv, bias, hidden, qkv_dim, tokens * qkv_dim)),
                    constants.intern(&dense(o, false, q_dim, hidden, tokens * hidden)),
                    // SwiGLU 的输出写在 gate_up 缓冲区里，每个 token 一行 intermediate 个。
                    constants.intern(&dense(gate_up, false, hidden, inner, tokens * inner)),
                    constants.intern(&dense(down, false, inner, hidden, tokens * hidden)),
                ],
            });
        }
        let params = constants.upload(gpu)?;
        let token_groups = tokens.div_ceil(16) as u32;
        let rows = tokens as u32;
        // Q4 模型每层最多 13 次调度。
        let capacity = 2 + model.layers.len() * 13;
        let recording = gpu.record(capacity, |r| {
            if embedded && keep(Stage::Embed) {
                r.copy(&self.input, &self.state, tokens * hidden * 4);
            }
            let p = |index: usize| &params[index];
            let mut dispatch =
                |stage: Stage, pipeline: &Pipeline, buffers: &[&Buffer], groups: [u32; 3]| {
                    if keep(stage) && !(embedded && stage == Stage::Embed) {
                        r.dispatch(pipeline, buffers, groups)
                    } else {
                        Ok(())
                    }
                };
            let embed_groups = match &model.embedding {
                Table::Bf16(_) => (hidden / 2).div_ceil(256),
                _ => hidden.div_ceil(256),
            } as u32;
            let embed_params = &scratch.params[scratch.indices.embed];
            match &model.embedding {
                Table::Bf16(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[table, &self.state, step, embed_params],
                    [embed_groups, rows, 1],
                )?,
                Table::F32(table) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[&table.weights, &self.state, step, embed_params],
                    [embed_groups, rows, 1],
                )?,
                Table::Int8(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        &matrix.codes,
                        &matrix.descales,
                        &self.state,
                        step,
                        embed_params,
                    ],
                    [embed_groups, rows, 1],
                )?,
                Table::Q4(matrix) => dispatch(
                    Stage::Embed,
                    &pipelines.embed,
                    &[
                        &matrix.nibbles,
                        &matrix.meta,
                        &self.state,
                        step,
                        embed_params,
                    ],
                    [embed_groups, rows, 1],
                )?,
            }
            let activation = [&self.values, &self.sums, &self.scales];
            let int8_token_groups = if use_int8_gemm32 {
                tokens.div_ceil(32) as u32
            } else {
                token_groups
            };
            // INT8：每个 token 一行的激活（码、每块码之和、还原系数）× 每个线程一行的权重。
            let gemm = |dispatch: &mut Dispatch<'_>,
                        stage: Stage,
                        add: bool,
                        matrix: &Matrix,
                        output: &Buffer,
                        bias: &Buffer,
                        params: usize| {
                let int8 = pipelines.int8();
                let pipeline = match (use_int8_gemm32, add) {
                    (true, false) => int8
                        .gemm32_tile
                        .as_deref()
                        .expect("已检查 gemm32_tile 存在"),
                    (true, true) => int8
                        .gemm32_tile_add
                        .as_deref()
                        .expect("已检查 gemm32_tile_add 存在"),
                    (false, false) => &int8.gemm,
                    (false, true) => &int8.gemm_add,
                };
                dispatch(
                    stage,
                    pipeline,
                    &[
                        &matrix.codes,
                        &matrix.descales,
                        activation[0],
                        activation[1],
                        activation[2],
                        output,
                        bias,
                        p(params),
                    ],
                    [matrix.rows.div_ceil(64) as u32, int8_token_groups, 1],
                )
            };
            // INT8：RMSNorm 后量化。
            let norm_rows = |dispatch: &mut Dispatch<'_>, stage: Stage, weight: &Buffer| {
                dispatch(
                    stage,
                    &pipelines.int8().norm_rows,
                    &[
                        &self.state,
                        weight,
                        activation[0],
                        activation[1],
                        activation[2],
                        p(norm),
                    ],
                    [1, rows, 1],
                )
            };
            // Q4：每个 token 一行的激活（码、每组还原系数）× decode 用的同一份权重，组 (16 行, 16 个 token)。
            let gemm_q4 = |dispatch: &mut Dispatch<'_>,
                           stage: Stage,
                           pipeline: &Pipeline,
                           matrix: &Q4Weights,
                           output: &Buffer,
                           bias: &Buffer,
                           params: usize| {
                dispatch(
                    stage,
                    pipeline,
                    &[
                        &matrix.nibbles,
                        &matrix.meta,
                        &self.words,
                        &self.scales,
                        output,
                        bias,
                        p(params),
                    ],
                    [matrix.gemm_groups(), token_groups, 1],
                )
            };
            // Q4：每个 token 一行 f32 量化成激活（每个线程一组）。
            let quantize_q4 = |dispatch: &mut Dispatch<'_>,
                               stage: Stage,
                               input: &Buffer,
                               params: usize,
                               n: usize| {
                dispatch(
                    stage,
                    &pipelines.q4().quantize_rows,
                    &[input, &self.words, &self.scales, p(params)],
                    [n.div_ceil(Q4_GROUP).div_ceil(64) as u32, rows, 1],
                )
            };
            // f32：组 (16 个 token, 16 行)，读 decode 用的同一份权重。
            let dense = |dispatch: &mut Dispatch<'_>,
                         stage: Stage,
                         pipeline: &Pipeline,
                         matrix: &Dense,
                         input: &Buffer,
                         output: &Buffer,
                         bias: &Buffer,
                         params: usize| {
                dispatch(
                    stage,
                    pipeline,
                    &[&matrix.weights, input, output, bias, p(params)],
                    [token_groups, matrix.groups(), 1],
                )
            };
            // f32：每个 token 的 RMSNorm，state → values（每行 hidden 个）。
            let norm_dense = |dispatch: &mut Dispatch<'_>, stage: Stage, weight: &Buffer| {
                dispatch(
                    stage,
                    &pipelines.rms_norm,
                    &[
                        &self.state,
                        weight,
                        &self.values,
                        &scratch.params[scratch.indices.norm],
                    ],
                    [1, rows, 1],
                )
            };
            for ((layer, cache), index) in model.layers.iter().zip(&scratch.caches).zip(&layers) {
                if !layer.attention_skipped {
                    let bias = layer.bias.as_ref().unwrap_or(dummy);
                    match &layer.projections {
                        Projections::Int8 { qkv, .. } => {
                            norm_rows(&mut dispatch, Stage::Qkv, &layer.attn_norm)?;
                            gemm(
                                &mut dispatch,
                                Stage::Qkv,
                                false,
                                qkv,
                                &self.qkv,
                                bias,
                                index[0],
                            )?;
                        }
                        Projections::Q4 { qkv, .. } => {
                            norm_dense(&mut dispatch, Stage::Qkv, &layer.attn_norm)?;
                            quantize_q4(
                                &mut dispatch,
                                Stage::Qkv,
                                &self.values,
                                quantize_hidden,
                                hidden,
                            )?;
                            gemm_q4(
                                &mut dispatch,
                                Stage::Qkv,
                                &pipelines.q4().gemm,
                                qkv,
                                &self.qkv,
                                bias,
                                index[0],
                            )?;
                        }
                        Projections::Dense { qkv, .. } => {
                            norm_dense(&mut dispatch, Stage::Qkv, &layer.attn_norm)?;
                            dense(
                                &mut dispatch,
                                Stage::Qkv,
                                &pipelines.dense().gemm,
                                qkv,
                                &self.values,
                                &self.qkv,
                                bias,
                                index[0],
                            )?;
                        }
                    }
                    dispatch(
                        Stage::Rope,
                        &pipelines.rope,
                        &[
                            &self.qkv,
                            layer.norms.as_ref().unwrap_or(dummy),
                            &scratch.rope,
                            cache,
                            step,
                            &scratch.params[scratch.indices.rope],
                        ],
                        [(heads + 2 * kv_heads) as u32, rows, 1],
                    )?;
                    if head_dim <= 128 && tokens >= 8 {
                        let tiles = tokens.div_ceil(8) as u32;
                        // 与 attention_prefill 中按 KV 布局选择的 x、z 轴对应。
                        let grid = if model.kind == Kind::Dense || chunks <= 16 {
                            [chunks as u32, heads as u32, tiles]
                        } else {
                            [tiles, heads as u32, chunks as u32]
                        };
                        dispatch(
                            Stage::Attention,
                            &pipelines.attention_prefill,
                            &[
                                &self.qkv,
                                cache,
                                cache,
                                &self.partials,
                                step,
                                p(prefill_attn),
                            ],
                            grid,
                        )?;
                    } else {
                        dispatch(
                            Stage::Attention,
                            &pipelines.attention,
                            &[
                                &self.qkv,
                                cache,
                                cache,
                                &self.partials,
                                step,
                                &scratch.params[scratch.indices.attention],
                            ],
                            [chunks as u32, heads as u32, rows],
                        )?;
                    }
                    match &layer.projections {
                        Projections::Int8 { o, .. } => {
                            dispatch(
                                Stage::Output,
                                &pipelines.int8().finish_rows,
                                &[
                                    &self.partials,
                                    step,
                                    activation[0],
                                    activation[1],
                                    activation[2],
                                    p(finish),
                                ],
                                [heads as u32, rows, 1],
                            )?;
                            gemm(
                                &mut dispatch,
                                Stage::Output,
                                true,
                                o,
                                &self.state,
                                dummy,
                                index[1],
                            )?;
                        }
                        Projections::Q4 { o, .. } => {
                            // 合并后的注意力输出写到 values（每行 q_dim 个），再量化。
                            dispatch(
                                Stage::Output,
                                &pipelines.q4().merge,
                                &[
                                    &self.partials,
                                    step,
                                    &self.values,
                                    &scratch.params[scratch.indices.merge],
                                ],
                                [heads as u32, rows, 1],
                            )?;
                            quantize_q4(
                                &mut dispatch,
                                Stage::Output,
                                &self.values,
                                quantize_q,
                                q_dim,
                            )?;
                            gemm_q4(
                                &mut dispatch,
                                Stage::Output,
                                &pipelines.q4().gemm_add,
                                o,
                                &self.state,
                                dummy,
                                index[1],
                            )?;
                        }
                        Projections::Dense { o, .. } => {
                            // 合并后的注意力输出写到 values（每行 q_dim 个）。
                            dispatch(
                                Stage::Output,
                                &pipelines.dense().merge,
                                &[
                                    &self.partials,
                                    step,
                                    &self.values,
                                    &scratch.params[scratch.indices.merge],
                                ],
                                [heads as u32, rows, 1],
                            )?;
                            dense(
                                &mut dispatch,
                                Stage::Output,
                                &pipelines.dense().gemm_add,
                                o,
                                &self.values,
                                &self.state,
                                dummy,
                                index[1],
                            )?;
                        }
                    }
                }
                if !layer.mlp_skipped {
                    match &layer.projections {
                        Projections::Int8 { gate_up, down, .. } => {
                            norm_rows(&mut dispatch, Stage::GateUp, &layer.ffn_norm)?;
                            gemm(
                                &mut dispatch,
                                Stage::GateUp,
                                false,
                                gate_up,
                                &self.gate_up,
                                dummy,
                                index[2],
                            )?;
                            dispatch(
                                Stage::Down,
                                &pipelines.int8().swiglu_rows,
                                &[
                                    &self.gate_up,
                                    dummy,
                                    activation[0],
                                    activation[1],
                                    activation[2],
                                    p(swiglu),
                                ],
                                [inner.div_ceil(64) as u32, rows, 1],
                            )?;
                            gemm(
                                &mut dispatch,
                                Stage::Down,
                                true,
                                down,
                                &self.state,
                                dummy,
                                index[3],
                            )?;
                        }
                        Projections::Q4 { gate_up, down, .. } => {
                            norm_dense(&mut dispatch, Stage::GateUp, &layer.ffn_norm)?;
                            quantize_q4(
                                &mut dispatch,
                                Stage::GateUp,
                                &self.values,
                                quantize_hidden,
                                hidden,
                            )?;
                            gemm_q4(
                                &mut dispatch,
                                Stage::GateUp,
                                &pipelines.q4().gemm_swiglu,
                                gate_up,
                                &self.gate_up,
                                dummy,
                                index[2],
                            )?;
                            quantize_q4(
                                &mut dispatch,
                                Stage::Down,
                                &self.gate_up,
                                quantize_inner,
                                inner,
                            )?;
                            gemm_q4(
                                &mut dispatch,
                                Stage::Down,
                                &pipelines.q4().gemm_add,
                                down,
                                &self.state,
                                dummy,
                                index[3],
                            )?;
                        }
                        Projections::Dense { gate_up, down, .. } => {
                            norm_dense(&mut dispatch, Stage::GateUp, &layer.ffn_norm)?;
                            dense(
                                &mut dispatch,
                                Stage::GateUp,
                                &pipelines.dense().gemm_swiglu,
                                gate_up,
                                &self.values,
                                &self.gate_up,
                                dummy,
                                index[2],
                            )?;
                            dense(
                                &mut dispatch,
                                Stage::Down,
                                &pipelines.dense().gemm_add,
                                down,
                                &self.gate_up,
                                &self.state,
                                dummy,
                                index[3],
                            )?;
                        }
                    }
                }
            }
            // 最后一个 token 的 state 交给 LM Head（decode 的 state）。
            r.copy_region(
                &self.state,
                (tokens - 1) * hidden * 4,
                &scratch.state,
                0,
                hidden * 4,
            );
            Ok(())
        })?;
        Ok((recording, params))
    }
}

#[cfg(test)]
mod context_limit {
    use super::*;
    use crate::{Preference, floats};
    use nncoss_core::{Weight, math::exp, q4::linear};
    use nncoss_llm::synthetic::{SyntheticEmbeddings, SyntheticSpec, SyntheticWeights};

    const HEADS: usize = 32;
    const DIM: usize = 64;
    const HIDDEN: usize = 64;
    const WIDTH: usize = HEADS * DIM;

    // 填满 8192 个位置，逐段比较两个管线输出的最大值、权重和及全部 V 分量。
    // 使用非零、异号的有限 f16 数据，防止全零 KV 掩盖读错头或读错位置。
    fn check_paired_attention(gpu: &Gpu) -> Result<()> {
        let single = gpu.pipeline(crate::ATTENTION)?;
        let paired = gpu.pipeline(crate::ATTENTION_GQA2)?;
        let mut state = 0x42a1_ff29_u32;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for (heads, groups, dim) in [(8, 4, 128), (16, 4, 64)] {
            let cap = 8192;
            let chunks = cap / ATTENTION_CHUNK;
            assert!(pair_queries(Kind::Int8, chunks, heads, groups, dim));
            let offset = cap * groups * dim / 2;
            let params = gpu.upload(bytes_of(&[
                heads as u32,
                groups as u32,
                dim as u32,
                cache_capacity(Kind::Int8, cap),
                65536_u32.div_ceil((heads / groups) as u32),
                0,
                (dim as f32).sqrt().recip().to_bits(),
                offset as u32,
            ]))?;
            let q: Vec<_> = (0..heads * dim)
                .map(|_| sample() as i32 as f32 / 1_073_741_824.0)
                .collect();
            let kv: Vec<_> = (0..offset * 4)
                .map(|_| (sample() as u16 & 0x8fff) | 0x3000)
                .collect();
            let query = gpu.upload(bytes_of(&q))?;
            let cache = gpu.upload(bytes_of(&kv))?;
            let words = chunks * heads * (dim + 2);
            for count in [255_u32, 256, 257, 4097, 8191, 8192] {
                let step = gpu.upload(bytes_of(&[count - 1, 0]))?;
                let run = |pipeline: &Pipeline, rows: usize| -> Result<Vec<u32>> {
                    let output = gpu.upload(bytes_of(&vec![f32::NAN; words]))?;
                    gpu.dispatch(
                        pipeline,
                        &[&query, &cache, &cache, &output, &step, &params],
                        [chunks as u32, rows as u32, 1],
                        1,
                    )?;
                    Ok(crate::words(&gpu.download(&output)?))
                };
                let expected = run(&single, heads)?;
                let actual = run(&paired, heads / 2)?;
                let used = (count as usize).div_ceil(ATTENTION_CHUNK) * heads * (dim + 2);
                assert_eq!(actual.len(), words);
                for (i, &bits) in actual.iter().enumerate() {
                    let value = f32::from_bits(bits);
                    assert_eq!(value.is_finite(), i < used, "n={count} d={dim} i={i}");
                    assert_eq!(bits, expected[i], "n={count} d={dim} i={i}");
                }
            }
        }
        Ok(())
    }

    // 每个头的峰值变化顺序不同，末段也贡献非零项。未使用的段填 NaN 以暴露多读。
    // 差值始终在 [-4, 0]，不经过 attention_weight 的 -41 截断分支。
    fn reference(count: usize) -> (Vec<f32>, Vec<f32>) {
        let mut partials = vec![f32::NAN; 32 * HEADS * (DIM + 2)];
        let mut merged = vec![0.0; WIDTH];
        for (head, out) in merged.chunks_exact_mut(DIM).enumerate() {
            let (mut maximum, mut total) = (f32::NEG_INFINITY, 0.0);
            for chunk in 0..count.div_ceil(ATTENTION_CHUNK) {
                let n = (count - chunk * ATTENTION_CHUNK).min(ATTENTION_CHUNK);
                let base = (chunk * HEADS + head) * (DIM + 2);
                let p = &mut partials[base..base + DIM + 2];
                p[0] = ((chunk * (head + 3) + head * 7) % 33) as f32 / 8.0;
                p[1] = 1.0 + (n - 1) as f32 * (1 + head % 7) as f32 / 8.0;
                let peak = maximum.max(p[0]);
                let old = if chunk == 0 { 0.0 } else { exp(maximum - peak) };
                let new = exp(p[0] - peak);
                maximum = peak;
                total = total * old + p[1] * new;
                for (d, x) in out.iter_mut().enumerate() {
                    let code = (head * 13 + d * 17 + chunk * (d + 5)) % 127;
                    p[2 + d] = (code as f32 - 63.0) * p[1] / 64.0;
                    *x = *x * old + p[2 + d] * new;
                }
            }
            for x in out {
                *x /= total;
            }
        }
        (partials, merged)
    }

    #[test]
    fn context_8192_output_matches_cpu() -> Result<()> {
        assert_eq!((MAX_CONTEXT, ATTENTION_CHUNK), (8192, 256));
        let required = std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|v| v == "1");
        let mut gpu = match Gpu::new(Preference::Discrete) {
            Ok(gpu) if gpu.bit_exact() => gpu,
            Ok(_) if required => panic!("需要支持逐位一致的 Vulkan 设备"),
            Err(e) if required => return Err(e),
            _ => {
                eprintln!("跳过长上下文对拍，缺少支持逐位一致的 Vulkan 设备");
                return Ok(());
            }
        };
        check_paired_attention(&gpu)?;
        gpu.set_integer_dot(false);
        check_projection(&gpu, true)?;
        if gpu.set_integer_dot(true) {
            check_projection(&gpu, false)?;
        } else if required {
            panic!("8K 对拍需要支持整数点积的 Vulkan 设备");
        }
        Ok(())
    }

    fn check_projection(gpu: &Gpu, include_dense: bool) -> Result<()> {
        let spec = SyntheticSpec {
            vocab: 64,
            hidden: HIDDEN,
            intermediate: 128,
            layers: 1,
            heads: HEADS,
            kv_heads: 2,
            head_dim: DIM,
            max_context: 8193,
            tied: true,
            qkv_bias: false,
            qk_norm: true,
            rope_mode: RopeMode::HalfSplit,
            rope_theta: 10000.0,
            seed: 0x8192,
        };
        // 与 SyntheticSpec::model 使用同一初始矩阵及编码器，避免从量化值二次量化。
        let raw = spec.model(SyntheticWeights::F32).layer(0).o.to_f32();
        let int8 = |block| SyntheticWeights::Int8 {
            block,
            embeddings: SyntheticEmbeddings::Int8,
        };
        for kind in [
            int8(32),
            int8(64),
            SyntheticWeights::Q4,
            SyntheticWeights::F32,
        ] {
            if !include_dense && kind == SyntheticWeights::F32 {
                continue;
            }
            let weight = match kind {
                SyntheticWeights::Int8 { block, .. } => {
                    Weight::quantize_q8(&raw, HIDDEN, WIDTH, block).unwrap()
                }
                SyntheticWeights::Q4 => Weight::quantize_q4(&raw, HIDDEN, WIDTH).unwrap(),
                SyntheticWeights::F32 => Weight::F32(raw.clone()),
            };
            let model = Arc::new(GpuModel::new(gpu, &spec.model(kind))?);
            assert!(GpuSession::new(model.clone(), 8193).is_err());
            let mut session = GpuSession::new(model.clone(), 8192)?;
            let s = &mut session.scratch;
            assert_eq!(s.chunks, 32);
            // 每次恢复相同的残差。跳过 QKV、注意力、MLP 和 LM Head，只测合并与 o_proj。
            let residual = [0.125_f32; HIDDEN];
            s.input_host.write(0, bytes_of(&residual));
            let output = s.record(
                &model,
                &|stage| matches!(stage, Stage::Embed | Stage::Output),
                Io {
                    embedded: true,
                    logits: false,
                    hidden: false,
                },
            )?;
            let mut source = gpu.host_buffer(s.partials.bytes())?;
            let copy = gpu.record(1, |rec| {
                rec.copy(&source, &s.partials, source.bytes());
                Ok(())
            })?;
            for count in [4096, 4097, 7936, 7937, 8192] {
                let (partials, merged) = reference(count);
                assert_eq!(source.bytes(), bytes_of(&partials).len());
                source.write(0, bytes_of(&partials));
                gpu.run(&copy)?;
                s.step.write(0, bytes_of(&[(count - 1) as u32, 0]));
                gpu.run(&output)?;
                if kind == SyntheticWeights::F32 {
                    let dense = floats(&gpu.download(&s.merged)?);
                    assert_eq!(dense.len(), WIDTH);
                    for (i, x) in dense.iter().enumerate() {
                        assert_eq!(x.to_bits(), merged[i].to_bits(), "merge n={count} i={i}");
                    }
                }
                let actual = floats(&gpu.download(&s.state)?);
                let projected = linear(&weight, HIDDEN, WIDTH, &merged, None);
                assert_eq!(actual.len(), HIDDEN);
                for row in 0..HIDDEN {
                    let expected = residual[row] + projected[row];
                    assert!(expected.is_finite());
                    assert_eq!(
                        actual[row].to_bits(),
                        expected.to_bits(),
                        "{kind:?} n={count} row={row}"
                    );
                }
            }
            // KV 初始为零。单独走一次真实末位置前向，下一步必须在提交前被拒绝。
            session.position = 8191;
            session.decode(3)?;
            assert!(session.last_logits()?.iter().all(|v| v.is_finite()));
            assert!(session.decode(3).is_err());
            assert_eq!(session.position(), 8192);
        }
        Ok(())
    }
}
