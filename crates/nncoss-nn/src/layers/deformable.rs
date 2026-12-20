//! 多尺度可变形注意力（Multi-Scale Deformable Attention）、二维/四维正弦位置编码与
//! 纯 Rust 零依赖匈牙利二分匹配（Kuhn-Munkres / Jonker-Volgenant）。
//!
//! 供 RF-DETR / Deformable-DETR 类检测与分割网络复用：
//! - 前向与推理线性投影共用 `nncoss-nn::layers::Linear`（CPU / Vulkan GPU / WASM 0-ULP）；
//! - 双线性采样核心同时提供前向与精确解析反向（`ms_deform_attn_backward`），支持 `nncoss`
//!   全原生反向传播训练；
//! - 匈牙利匹配算法零 `unsafe`、零外部依赖、确定性，支持任意矩形代价矩阵。

use nncoss_core::pool::parallel_chunks_mut;

use super::linear::Linear;
use crate::device::{Array, Device};
use crate::math::{exp, pow64, sin_cos64};
use crate::weights::Scope;

/// 二维正弦位置编码 `[h * w, dim]`（`dim` 须为 4 的倍数；前一半编码 y，后一半编码 x）。
pub fn sine_pos_embed_2d(h: usize, w: usize, dim: usize, temperature: f32) -> Vec<f32> {
    assert!(
        dim > 0 && dim.is_multiple_of(4),
        "2D 位置编码维度必须为 4 的倍数"
    );
    let half = dim / 2;
    let freqs: Vec<f64> = (0..half)
        .map(|i| {
            let exp_idx = (2 * (i / 2)) as f64 / half as f64;
            1.0 / pow64(f64::from(temperature), exp_idx)
        })
        .collect();
    let scale = std::f64::consts::TAU;
    let mut out = vec![0.0f32; h * w * dim];
    for y in 0..h {
        let ny = (y as f64 + 0.5) / h.max(1) as f64 * scale;
        for x in 0..w {
            let nx = (x as f64 + 0.5) / w.max(1) as f64 * scale;
            let dst = &mut out[(y * w + x) * dim..(y * w + x + 1) * dim];
            for k in (0..half).step_by(2) {
                let (sy, cy) = sin_cos64(ny * freqs[k]);
                dst[k] = sy as f32;
                dst[k + 1] = cy as f32;
                let (sx, cx) = sin_cos64(nx * freqs[k]);
                dst[half + k] = sx as f32;
                dst[half + k + 1] = cx as f32;
            }
        }
    }
    out
}

/// 四维参考框正弦位置编码 `[n_queries, dim]`（`boxes` 为归一化 `[cx, cy, w, h]`，`dim` 须为 8 的倍数）。
pub fn box_sine_embed(boxes_cxcywh: &[[f32; 4]], dim: usize, temperature: f32) -> Vec<f32> {
    assert!(
        dim > 0 && dim.is_multiple_of(8),
        "4D 框位置编码维度必须为 8 的倍数"
    );
    let quarter = dim / 4;
    let freqs: Vec<f64> = (0..quarter)
        .map(|i| {
            let exp_idx = (2 * (i / 2)) as f64 / quarter as f64;
            1.0 / pow64(f64::from(temperature), exp_idx)
        })
        .collect();
    let scale = std::f64::consts::TAU;
    let mut out = vec![0.0f32; boxes_cxcywh.len() * dim];
    for (q, b) in boxes_cxcywh.iter().enumerate() {
        let dst = &mut out[q * dim..(q + 1) * dim];
        for (coord_idx, &val) in b.iter().enumerate() {
            let v = f64::from(val) * scale;
            let base = coord_idx * quarter;
            for k in (0..quarter).step_by(2) {
                let (s, c) = sin_cos64(v * freqs[k]);
                dst[base + k] = s as f32;
                dst[base + k + 1] = c as f32;
            }
        }
    }
    out
}

/// 多尺度可变形注意力双线性采样核心前向（与 PyTorch `grid_sample(align_corners=False, zeros)` 精确一致）。
///
/// - `value`: `[total_spatial, n_heads * head_dim]`
/// - `spatial_shapes`: `[(h_0, w_0), ..., (h_{L-1}, w_{L-1})]`
/// - `sampling_locations`: `[n_queries, n_heads, n_levels, n_points, 2]`（归一化 `(x, y) ∈ [0, 1]`）
/// - `attention_weights`: `[n_queries, n_heads, n_levels, n_points]`（归一化权重）
/// - 返回 `[n_queries, n_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn ms_deform_attn_forward(
    value: &[f32],
    spatial_shapes: &[(usize, usize)],
    sampling_locations: &[f32],
    attention_weights: &[f32],
    n_queries: usize,
    n_heads: usize,
    head_dim: usize,
    n_points: usize,
) -> Vec<f32> {
    let n_levels = spatial_shapes.len();
    let d_model = n_heads * head_dim;
    let mut level_starts = Vec::with_capacity(n_levels);
    let mut cursor = 0usize;
    for &(h, w) in spatial_shapes {
        level_starts.push(cursor);
        cursor += h * w;
    }
    debug_assert_eq!(value.len(), cursor * d_model);
    debug_assert_eq!(
        sampling_locations.len(),
        n_queries * n_heads * n_levels * n_points * 2
    );
    debug_assert_eq!(
        attention_weights.len(),
        n_queries * n_heads * n_levels * n_points
    );

    let mut out = vec![0.0f32; n_queries * d_model];
    parallel_chunks_mut(&mut out, d_model, d_model * 4, &|q, q_out| {
        for h_idx in 0..n_heads {
            let dst = &mut q_out[h_idx * head_dim..(h_idx + 1) * head_dim];
            for l in 0..n_levels {
                let (lh, lw) = spatial_shapes[l];
                let l_start = level_starts[l];
                for p in 0..n_points {
                    let w_idx = ((q * n_heads + h_idx) * n_levels + l) * n_points + p;
                    let attn_w = attention_weights[w_idx];
                    if attn_w == 0.0 {
                        continue;
                    }
                    let loc_x = sampling_locations[w_idx * 2];
                    let loc_y = sampling_locations[w_idx * 2 + 1];
                    let ix = loc_x * lw as f32 - 0.5;
                    let iy = loc_y * lh as f32 - 0.5;
                    let x0 = ix.floor() as isize;
                    let y0 = iy.floor() as isize;
                    let dx = ix - x0 as f32;
                    let dy = iy - y0 as f32;
                    let wx0 = 1.0 - dx;
                    let wy0 = 1.0 - dy;
                    let corners = [
                        (y0, x0, wy0 * wx0),
                        (y0, x0 + 1, wy0 * dx),
                        (y0 + 1, x0, dy * wx0),
                        (y0 + 1, x0 + 1, dy * dx),
                    ];
                    for (cy, cx, cw) in corners {
                        if cy >= 0 && cy < lh as isize && cx >= 0 && cx < lw as isize {
                            let spatial = l_start + cy as usize * lw + cx as usize;
                            let v_off = spatial * d_model + h_idx * head_dim;
                            let scale = attn_w * cw;
                            for c in 0..head_dim {
                                dst[c] += value[v_off + c] * scale;
                            }
                        }
                    }
                }
            }
        }
    });
    out
}

/// [`ms_deform_attn_forward`] 的精确解析反向传播。
///
/// 返回 `(d_value, d_sampling_locations, d_attention_weights)`，用于 `nncoss` 原生训练。
#[allow(clippy::too_many_arguments)]
pub fn ms_deform_attn_backward(
    d_out: &[f32],
    value: &[f32],
    spatial_shapes: &[(usize, usize)],
    sampling_locations: &[f32],
    attention_weights: &[f32],
    n_queries: usize,
    n_heads: usize,
    head_dim: usize,
    n_points: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_levels = spatial_shapes.len();
    let d_model = n_heads * head_dim;
    let mut level_starts = Vec::with_capacity(n_levels);
    let mut cursor = 0usize;
    for &(h, w) in spatial_shapes {
        level_starts.push(cursor);
        cursor += h * w;
    }
    let total_spatial = cursor;
    let lp = n_levels * n_points;

    let mut d_value = vec![0.0f32; value.len()];
    let mut d_locs = vec![0.0f32; sampling_locations.len()];
    let mut d_weights = vec![0.0f32; attention_weights.len()];

    // 各注意力头在 d_value 通道维度与 d_locs/d_weights 槽位上严格正交，零锁零 unsafe 按头并行
    let mut per_head: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_heads)
        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
        .collect();
    parallel_chunks_mut(&mut per_head, 1, 1, &|h_idx, slot| {
        let mut dv_h = vec![0.0f32; total_spatial * head_dim];
        let mut dl_h = vec![0.0f32; n_queries * lp * 2];
        let mut dw_h = vec![0.0f32; n_queries * lp];
        for q in 0..n_queries {
            let g_base = q * d_model + h_idx * head_dim;
            let g_out = &d_out[g_base..g_base + head_dim];
            for l in 0..n_levels {
                let (lh, lw) = spatial_shapes[l];
                let l_start = level_starts[l];
                let fw = lw as f32;
                let fh = lh as f32;
                for p in 0..n_points {
                    let local_i = q * lp + l * n_points + p;
                    let w_idx = ((q * n_heads + h_idx) * n_levels + l) * n_points + p;
                    let attn_w = attention_weights[w_idx];
                    let loc_x = sampling_locations[w_idx * 2];
                    let loc_y = sampling_locations[w_idx * 2 + 1];
                    let ix = loc_x * fw - 0.5;
                    let iy = loc_y * fh - 0.5;
                    let x0 = ix.floor() as isize;
                    let y0 = iy.floor() as isize;
                    let dx = ix - x0 as f32;
                    let dy = iy - y0 as f32;
                    let wx0 = 1.0 - dx;
                    let wy0 = 1.0 - dy;

                    // 4 角点坐标及 (权重, ∂w/∂dx, ∂w/∂dy)
                    let corners = [
                        (y0, x0, wy0 * wx0, -wy0, -wx0),
                        (y0, x0 + 1, wy0 * dx, wy0, -dx),
                        (y0 + 1, x0, dy * wx0, -dy, wx0),
                        (y0 + 1, x0 + 1, dy * dx, dy, dx),
                    ];
                    let mut grad_w = 0.0f32;
                    let mut grad_ix = 0.0f32;
                    let mut grad_iy = 0.0f32;

                    for (cy, cx, cw, dwdx, dwdy) in corners {
                        if cy >= 0 && cy < lh as isize && cx >= 0 && cx < lw as isize {
                            let spatial = l_start + cy as usize * lw + cx as usize;
                            let v_off = spatial * d_model + h_idx * head_dim;
                            let dv_off = spatial * head_dim;
                            let mut dot = 0.0f32;
                            let scale = attn_w * cw;
                            for c in 0..head_dim {
                                let g = g_out[c];
                                dot += g * value[v_off + c];
                                dv_h[dv_off + c] += g * scale;
                            }
                            grad_w += dot * cw;
                            grad_ix += dot * attn_w * dwdx;
                            grad_iy += dot * attn_w * dwdy;
                        }
                    }
                    dw_h[local_i] = grad_w;
                    dl_h[local_i * 2] = grad_ix * fw;
                    dl_h[local_i * 2 + 1] = grad_iy * fh;
                }
            }
        }
        slot[0] = (dv_h, dl_h, dw_h);
    });

    for (h_idx, (dv_h, dl_h, dw_h)) in per_head.into_iter().enumerate() {
        for spatial in 0..total_spatial {
            let dst = &mut d_value
                [spatial * d_model + h_idx * head_dim..spatial * d_model + (h_idx + 1) * head_dim];
            dst.copy_from_slice(&dv_h[spatial * head_dim..(spatial + 1) * head_dim]);
        }
        for q in 0..n_queries {
            let w_dst = (q * n_heads + h_idx) * lp;
            d_weights[w_dst..w_dst + lp].copy_from_slice(&dw_h[q * lp..(q + 1) * lp]);
            d_locs[w_dst * 2..(w_dst + lp) * 2]
                .copy_from_slice(&dl_h[q * lp * 2..(q + 1) * lp * 2]);
        }
    }
    (d_value, d_locs, d_weights)
}

/// 推理态多尺度可变形交叉注意力层（线性投影在 GPU/CPU/WASM 上统一运行）。
#[derive(Debug, Clone)]
pub struct MultiScaleDeformAttn {
    value_proj: Linear,
    sampling_offsets: Linear,
    attention_weights: Linear,
    output_proj: Linear,
    n_heads: usize,
    n_levels: usize,
    n_points: usize,
    d_model: usize,
}

impl MultiScaleDeformAttn {
    pub fn load(
        scope: &Scope,
        n_heads: usize,
        n_levels: usize,
        n_points: usize,
    ) -> Result<Self, String> {
        let value_proj = Linear::load(scope, "value_proj")?;
        let sampling_offsets = Linear::load(scope, "sampling_offsets")?;
        let attention_weights = Linear::load(scope, "attention_weights")?;
        let output_proj = Linear::load(scope, "output_proj")?;
        let d_model = value_proj.outputs();
        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err("MultiScaleDeformAttn：d_model 须能被 n_heads 整除".into());
        }
        if sampling_offsets.outputs() != n_heads * n_levels * n_points * 2 {
            return Err("MultiScaleDeformAttn：sampling_offsets 输出维度不符".into());
        }
        if attention_weights.outputs() != n_heads * n_levels * n_points {
            return Err("MultiScaleDeformAttn：attention_weights 输出维度不符".into());
        }
        Ok(Self {
            value_proj,
            sampling_offsets,
            attention_weights,
            output_proj,
            n_heads,
            n_levels,
            n_points,
            d_model,
        })
    }

    /// 预投影多尺度 encoder memory（同一帧多解码层可按层调用）。
    ///
    /// - `query`: `[n_queries, d_model]`（已含位置编码）
    /// - `ref_boxes`: `[n_queries]` 的归一化参考框 `[cx, cy, w, h]`
    /// - `memory`: `[total_spatial, d_model]`
    pub fn run(
        &self,
        device: &Device,
        query: &Array,
        ref_boxes: &[[f32; 4]],
        memory: &Array,
        spatial_shapes: &[(usize, usize)],
    ) -> Result<Array, String> {
        let n_queries = ref_boxes.len();
        let head_dim = self.d_model / self.n_heads;
        let value_arr = self.value_proj.run(memory)?;
        let offsets_arr = self.sampling_offsets.run(query)?;
        let raw_w_arr = self.attention_weights.run(query)?;
        let mut fetched = Array::to_vecs(&[&value_arr, &offsets_arr, &raw_w_arr])?;
        let raw_w = fetched.pop().unwrap_or_default();
        let offsets = fetched.pop().unwrap_or_default();
        let value = fetched.pop().unwrap_or_default();

        let lp = self.n_levels * self.n_points;
        let mut weights = vec![0.0f32; raw_w.len()];
        let mut locs = vec![0.0f32; offsets.len()];
        let scale = 0.5 / self.n_points as f32;

        for (q, &[rcx, rcy, rw, rh]) in ref_boxes.iter().enumerate() {
            for h in 0..self.n_heads {
                let w_off = (q * self.n_heads + h) * lp;
                let w_slice = &raw_w[w_off..w_off + lp];
                let w_max = w_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for i in 0..lp {
                    let e = exp((w_slice[i] - w_max).clamp(-30.0, 0.0));
                    weights[w_off + i] = e;
                    sum += e;
                }
                let inv = 1.0 / sum.max(1e-12);
                for i in 0..lp {
                    weights[w_off + i] *= inv;
                    let o_idx = (w_off + i) * 2;
                    locs[o_idx] = rcx + offsets[o_idx] * rw * scale;
                    locs[o_idx + 1] = rcy + offsets[o_idx + 1] * rh * scale;
                }
            }
        }

        let sampled = ms_deform_attn_forward(
            &value,
            spatial_shapes,
            &locs,
            &weights,
            n_queries,
            self.n_heads,
            head_dim,
            self.n_points,
        );
        let sampled_arr = device.array(sampled)?;
        self.output_proj.run(&sampled_arr)
    }
}

/// 确定性纯 Rust 匈牙利二分最小权匹配（Kuhn-Munkres / Jonker-Volgenant 最短增广路）。
///
/// - `cost`: 行主序代价矩阵 `[n_rows * n_cols]`（允许负值，非有限值自动钳制为极大代价）
/// - 返回 `min(n_rows, n_cols)` 个最优 `(row_idx, col_idx)` 配对，按 `row_idx` 升序排列。
pub fn hungarian_assign(cost: &[f32], n_rows: usize, n_cols: usize) -> Vec<(usize, usize)> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    debug_assert_eq!(cost.len(), n_rows * n_cols);
    if n_rows > n_cols {
        // 转置为 rows <= cols 求解后再交换索引
        let mut transposed = vec![0.0f32; n_rows * n_cols];
        for r in 0..n_rows {
            for c in 0..n_cols {
                transposed[c * n_rows + r] = cost[r * n_cols + c];
            }
        }
        let mut pairs: Vec<(usize, usize)> = hungarian_assign(&transposed, n_cols, n_rows)
            .into_iter()
            .map(|(c, r)| (r, c))
            .collect();
        pairs.sort_unstable_by_key(|&(r, _)| r);
        return pairs;
    }

    // 1-indexed 经典 O(n_rows^2 * n_cols) 匈牙利势函数实现
    let mut u = vec![0.0f64; n_rows + 1];
    let mut v = vec![0.0f64; n_cols + 1];
    let mut p = vec![0usize; n_cols + 1];
    let mut way = vec![0usize; n_cols + 1];

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n_cols + 1];
        let mut used = vec![false; n_cols + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n_cols {
                if !used[j] {
                    let raw = cost[(i0 - 1) * n_cols + (j - 1)];
                    let c_ij = if raw.is_finite() {
                        f64::from(raw)
                    } else {
                        1e12
                    };
                    let cur = c_ij - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n_cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs = Vec::with_capacity(n_rows);
    for (j, &row) in p.iter().enumerate().skip(1) {
        if row > 0 {
            pairs.push((row - 1, j - 1));
        }
    }
    pairs.sort_unstable_by_key(|&(r, _)| r);
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;

    #[test]
    fn ms_deform_attn_backward_matches_finite_difference() {
        let shapes = [(4usize, 5usize), (2usize, 3usize)];
        let n_queries = 3;
        let n_heads = 2;
        let head_dim = 4;
        let n_levels = shapes.len();
        let n_points = 2;
        let total_sp: usize = shapes.iter().map(|&(h, w)| h * w).sum();
        let d_model = n_heads * head_dim;

        let value = test_values(total_sp * d_model, 11);
        // 避开双线性像素中心整数格点（ix = loc*W - 0.5 不跨越整数拐点），确保有限差分可微
        let locs: Vec<f32> = (0..n_queries * n_heads * n_levels * n_points * 2)
            .map(|i| {
                let t = ((i * 37 + 13) % 100) as f32 / 100.0;
                // 落在 [0.22, 0.28] 或 [0.62, 0.68]，对于 W,H ∈ {2,3,4,5} 均远离半整数边界
                if i % 2 == 0 {
                    0.22 + 0.05 * t
                } else {
                    0.62 + 0.05 * t
                }
            })
            .collect();
        let weights = test_values(n_queries * n_heads * n_levels * n_points, 33);
        let d_out = test_values(n_queries * d_model, 44);

        let (dv, dl, dw) = ms_deform_attn_backward(
            &d_out, &value, &shapes, &locs, &weights, n_queries, n_heads, head_dim, n_points,
        );

        let loss = |v: &[f32], l: &[f32], w: &[f32]| -> f32 {
            let y =
                ms_deform_attn_forward(v, &shapes, l, w, n_queries, n_heads, head_dim, n_points);
            y.iter().zip(&d_out).map(|(a, b)| a * b).sum()
        };

        let eps = 1e-3f32;
        for i in 0..value.len() {
            let mut vp = value.clone();
            vp[i] += eps;
            let mut vm = value.clone();
            vm[i] -= eps;
            let num = (loss(&vp, &locs, &weights) - loss(&vm, &locs, &weights)) / (2.0 * eps);
            assert!(
                (num - dv[i]).abs() < 2e-3,
                "dv[{i}] num={num} ana={}",
                dv[i]
            );
        }
        for i in 0..locs.len() {
            let mut lp = locs.clone();
            lp[i] += eps;
            let mut lm = locs.clone();
            lm[i] -= eps;
            let num = (loss(&value, &lp, &weights) - loss(&value, &lm, &weights)) / (2.0 * eps);
            assert!(
                (num - dl[i]).abs() < 3e-3,
                "dl[{i}] num={num} ana={}",
                dl[i]
            );
        }
        for i in 0..weights.len() {
            let mut wp = weights.clone();
            wp[i] += eps;
            let mut wm = weights.clone();
            wm[i] -= eps;
            let num = (loss(&value, &locs, &wp) - loss(&value, &locs, &wm)) / (2.0 * eps);
            assert!(
                (num - dw[i]).abs() < 2e-3,
                "dw[{i}] num={num} ana={}",
                dw[i]
            );
        }
    }

    #[test]
    fn hungarian_assign_finds_exact_global_optimum_on_rectangular_matrices() {
        // 3×4 矩形矩阵（含负权）与穷举最优对比
        let cost = [
            4.0f32, 1.0, 3.0, 2.0, //
            2.0, 0.0, 5.0, -1.0, //
            3.0, 2.0, 2.0, 4.0,
        ];
        let assign = hungarian_assign(&cost, 3, 4);
        assert_eq!(assign.len(), 3);
        let got: f32 = assign.iter().map(|&(r, c)| cost[r * 4 + c]).sum();
        let mut best = f32::INFINITY;
        for c0 in 0..4 {
            for c1 in 0..4 {
                for c2 in 0..4 {
                    if c0 != c1 && c0 != c2 && c1 != c2 {
                        best = best.min(cost[c0] + cost[4 + c1] + cost[8 + c2]);
                    }
                }
            }
        }
        assert!((got - best).abs() < 1e-6, "got={got} best={best}");

        // 5×3 瘦高矩形（模拟 queries > gt 的 DETR 匹配）
        let tall = [
            9.0f32, 8.0, 7.0, //
            1.0, 9.0, 9.0, //
            9.0, 2.0, 9.0, //
            5.0, 5.0, 5.0, //
            9.0, 9.0, 0.5,
        ];
        let pairs = hungarian_assign(&tall, 5, 3);
        assert_eq!(pairs, vec![(1, 0), (2, 1), (4, 2)]);
    }

    #[test]
    fn sine_and_box_embeddings_are_finite_and_distinct() {
        let pe = sine_pos_embed_2d(4, 6, 32, 10000.0);
        assert_eq!(pe.len(), 4 * 6 * 32);
        assert!(pe.iter().all(|v| v.is_finite()));
        assert_ne!(&pe[0..32], &pe[32..64]);

        let be = box_sine_embed(&[[0.2, 0.3, 0.1, 0.15], [0.8, 0.7, 0.4, 0.3]], 32, 10000.0);
        assert_eq!(be.len(), 64);
        assert!(be.iter().all(|v| v.is_finite()));
        assert_ne!(&be[0..32], &be[32..64]);
    }
}
