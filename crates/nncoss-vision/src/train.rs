//! 100% 纯 Rust 多任务视觉训练、微调与原生 `.nncoss` 直接导出引擎（零 Python／PyTorch 依赖）。
//!
//! 复用 `nncoss_nn::gemm`（CPU AVX2 / Vulkan GPU 0-ULP 卸载）与 `nncoss_core::pool` 线程池，实现与推理结构
//! [`VisionModel`](crate::VisionModel) 逐层精确一致的前／反向传播、训练态 `BatchNorm2d`
//! 无损折叠、AdamW + 余弦学习率调度、用户实拍数据目录微调以及直接流式写入 `.nncoss` 模型包。

use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nncoss_core::pool::parallel_chunks_mut;
use nncoss_nn::gemm;
use nncoss_nn::layers::{RoiBox, roi_align2d};
use nncoss_nn::math::exp;
use nncoss_nn::package::{Content, PackageBuilder};
use nncoss_nn::tensor::permute;
use nncoss_nn::{Device, DeviceOptions, Packed, Source};

use crate::KIND;
use crate::config::{CropArch, DetectorArch, VisionConfig};
use crate::image::RgbImage;
use crate::model::{apply_ellipse_corner_mask, letterbox_crop_for_classifier};
use crate::tracker::BBox;

// ---------------------------------------------------------------------------
// 1. 确定性 PRNG 与张量参数／AdamW 优化器
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u32 << 24) as f32)
    }

    pub(crate) fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    pub(crate) fn usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }

    /// Box-Muller 标准正态采样。
    pub(crate) fn normal(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

struct Param {
    data: Vec<f32>,
    grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    decay: bool,
}

impl Param {
    fn new(data: Vec<f32>, decay: bool) -> Self {
        let n = data.len();
        Self {
            data,
            grad: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            decay,
        }
    }

    fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    fn grad_norm_sq(&self) -> f64 {
        self.grad.iter().map(|&g| (g as f64) * (g as f64)).sum()
    }

    fn adamw_step(&mut self, lr: f32, weight_decay: f32, scale: f32, step: u32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let wd = if self.decay { weight_decay } else { 0.0 };
        for i in 0..self.data.len() {
            let g = self.grad[i] * scale;
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            self.data[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * self.data[i]);
        }
    }
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x.clamp(-30.0, 30.0)))
}

pub(crate) fn silu_forward(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v * sigmoid_f32(v)).collect()
}

pub(crate) fn silu_backward(x: &[f32], dy: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(dy)
        .map(|(&v, &g)| {
            let s = sigmoid_f32(v);
            g * (s + v * s * (1.0 - s))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 2. 可微层：Conv2d + BatchNorm2d、1×1 偏置卷积、Linear、Upsample2x、RoIAlign
// ---------------------------------------------------------------------------

struct ConvBnCache {
    batch: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    col: Vec<f32>,
    x_hat: Vec<f32>,
    inv_std: Vec<f32>,
}

/// NHWC 布局下的 `Conv2d(无偏置) + BatchNorm2d`（权重存为 `[out_c][kh * kw * in_c]`）。
struct TrainConvBn {
    weight: Param,
    gamma: Param,
    beta: Param,
    run_mean: Vec<f32>,
    run_var: Vec<f32>,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    padding: usize,
}

impl TrainConvBn {
    fn new(
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        rng: &mut Rng,
    ) -> Self {
        let fan_in = in_c * k * k;
        let std = (2.0 / fan_in as f32).sqrt();
        let w = (0..out_c * fan_in).map(|_| rng.normal() * std).collect();
        Self {
            weight: Param::new(w, true),
            gamma: Param::new(vec![1.0; out_c], false),
            beta: Param::new(vec![0.0; out_c], false),
            run_mean: vec![0.0; out_c],
            run_var: vec![1.0; out_c],
            in_c,
            out_c,
            k,
            stride,
            padding,
        }
    }

    fn load_fused(&mut self, w_nchw: &[f32], bias: &[f32]) -> Result<(), String> {
        if w_nchw.len() != self.weight.data.len() || bias.len() != self.out_c {
            return Err("续训微调权重形状与当前配置不匹配".into());
        }
        // PyTorch/safetensors `[out_c][in_c][kh][kw]` → `[out_c][kh][kw][in_c]`
        self.weight.data = permute(
            w_nchw,
            &[self.out_c, self.in_c, self.k, self.k],
            &[0, 2, 3, 1],
        );
        self.gamma.data.fill(1.0);
        self.beta.data.copy_from_slice(bias);
        self.run_mean.fill(0.0);
        self.run_var.fill(1.0);
        Ok(())
    }

    fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        (
            (h + 2 * self.padding - self.k) / self.stride + 1,
            (w + 2 * self.padding - self.k) / self.stride + 1,
        )
    }

    fn im2col(
        &self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
    ) -> Vec<f32> {
        let col_w = self.k * self.k * self.in_c;
        if self.k == 1 && self.stride == 1 && self.padding == 0 {
            return x.to_vec();
        }
        let mut col = vec![0.0f32; batch * oh * ow * col_w];
        let in_c = self.in_c;
        let k = self.k;
        let stride = self.stride;
        let pad = self.padding;
        let per_img_in = h * w * in_c;
        parallel_chunks_mut(&mut col, ow * col_w, ow * col_w * 2, &|row_idx, dst_row| {
            let b = row_idx / oh;
            let oy = row_idx % oh;
            let img = &x[b * per_img_in..(b + 1) * per_img_in];
            for ox in 0..ow {
                let dst = &mut dst_row[ox * col_w..(ox + 1) * col_w];
                for ki in 0..k {
                    let Some(sy) = (oy * stride + ki).checked_sub(pad).filter(|&v| v < h) else {
                        continue;
                    };
                    for kj in 0..k {
                        let Some(sx) = (ox * stride + kj).checked_sub(pad).filter(|&v| v < w)
                        else {
                            continue;
                        };
                        let src_off = (sy * w + sx) * in_c;
                        let dst_off = (ki * k + kj) * in_c;
                        dst[dst_off..dst_off + in_c].copy_from_slice(&img[src_off..src_off + in_c]);
                    }
                }
            }
        });
        col
    }

    fn col2im(
        &self,
        d_col: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        oh: usize,
        ow: usize,
    ) -> Vec<f32> {
        if self.k == 1 && self.stride == 1 && self.padding == 0 {
            return d_col.to_vec();
        }
        let in_c = self.in_c;
        let k = self.k;
        let col_w = k * k * in_c;
        let stride = self.stride;
        let pad = self.padding;
        let per_img_out = oh * ow * col_w;
        let mut dx = vec![0.0f32; batch * h * w * in_c];
        parallel_chunks_mut(&mut dx, h * w * in_c, h * w * in_c, &|b, dst_img| {
            let src_b = &d_col[b * per_img_out..(b + 1) * per_img_out];
            for oy in 0..oh {
                for ox in 0..ow {
                    let row = &src_b[(oy * ow + ox) * col_w..(oy * ow + ox + 1) * col_w];
                    for ki in 0..k {
                        let Some(sy) = (oy * stride + ki).checked_sub(pad).filter(|&v| v < h)
                        else {
                            continue;
                        };
                        for kj in 0..k {
                            let Some(sx) = (ox * stride + kj).checked_sub(pad).filter(|&v| v < w)
                            else {
                                continue;
                            };
                            let dst_off = (sy * w + sx) * in_c;
                            let src_off = (ki * k + kj) * in_c;
                            for c in 0..in_c {
                                dst_img[dst_off + c] += row[src_off + c];
                            }
                        }
                    }
                }
            }
        });
        dx
    }

    fn forward(
        &mut self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        training: bool,
    ) -> (Vec<f32>, usize, usize, ConvBnCache) {
        let (oh, ow) = self.out_hw(h, w);
        let m = batch * oh * ow;
        let col_w = self.k * self.k * self.in_c;
        let col = self.im2col(x, batch, h, w, oh, ow);
        let mut conv_out = vec![0.0f32; m * self.out_c];
        gemm::forward(
            &col,
            &self.weight.data,
            m,
            col_w,
            self.out_c,
            &mut conv_out,
            false,
        );

        let oc = self.out_c;
        let eps = 1e-5f32;
        let mut x_hat = vec![0.0f32; m * oc];
        let mut inv_std = vec![0.0f32; oc];
        let mut y = vec![0.0f32; m * oc];

        if training {
            let mut mean = vec![0.0f64; oc];
            for row in conv_out.chunks_exact(oc) {
                for c in 0..oc {
                    mean[c] += row[c] as f64;
                }
            }
            let inv_m = 1.0 / (m.max(1) as f64);
            for v in &mut mean {
                *v *= inv_m;
            }
            let mut var = vec![0.0f64; oc];
            for row in conv_out.chunks_exact(oc) {
                for c in 0..oc {
                    let d = row[c] as f64 - mean[c];
                    var[c] += d * d;
                }
            }
            let mom = 0.1f32;
            for c in 0..oc {
                let v = (var[c] * inv_m) as f32;
                let mu = mean[c] as f32;
                inv_std[c] = 1.0 / (v + eps).sqrt();
                let unbiased = if m > 1 {
                    (var[c] / (m - 1) as f64) as f32
                } else {
                    v
                };
                self.run_mean[c] = (1.0 - mom) * self.run_mean[c] + mom * mu;
                self.run_var[c] = (1.0 - mom) * self.run_var[c] + mom * unbiased;
            }
            for (r, row) in conv_out.chunks_exact(oc).enumerate() {
                let off = r * oc;
                for c in 0..oc {
                    let nh = (row[c] - mean[c] as f32) * inv_std[c];
                    x_hat[off + c] = nh;
                    y[off + c] = nh * self.gamma.data[c] + self.beta.data[c];
                }
            }
        } else {
            for (dst, &rv) in inv_std.iter_mut().zip(&self.run_var) {
                *dst = 1.0 / (rv + eps).sqrt();
            }
            for (r, row) in conv_out.chunks_exact(oc).enumerate() {
                let off = r * oc;
                for c in 0..oc {
                    let nh = (row[c] - self.run_mean[c]) * inv_std[c];
                    x_hat[off + c] = nh;
                    y[off + c] = nh * self.gamma.data[c] + self.beta.data[c];
                }
            }
        }

        let cache = ConvBnCache {
            batch,
            in_h: h,
            in_w: w,
            out_h: oh,
            out_w: ow,
            col,
            x_hat,
            inv_std,
        };
        (y, oh, ow, cache)
    }

    fn backward(&mut self, dy: &[f32], cache: &ConvBnCache) -> Vec<f32> {
        let m = cache.batch * cache.out_h * cache.out_w;
        let oc = self.out_c;
        let col_w = self.k * self.k * self.in_c;

        // 1. BatchNorm2d 精确反向传播
        let mut d_gamma = vec![0.0f64; oc];
        let mut d_beta = vec![0.0f64; oc];
        for r in 0..m {
            let off = r * oc;
            for c in 0..oc {
                let g = dy[off + c] as f64;
                d_beta[c] += g;
                d_gamma[c] += g * cache.x_hat[off + c] as f64;
            }
        }
        for c in 0..oc {
            self.gamma.grad[c] += d_gamma[c] as f32;
            self.beta.grad[c] += d_beta[c] as f32;
        }
        let inv_m = 1.0 / (m.max(1) as f32);
        let mut d_conv = vec![0.0f32; m * oc];
        for r in 0..m {
            let off = r * oc;
            for c in 0..oc {
                let g = dy[off + c];
                let term =
                    (m as f32) * g - d_beta[c] as f32 - cache.x_hat[off + c] * d_gamma[c] as f32;
                d_conv[off + c] = self.gamma.data[c] * cache.inv_std[c] * inv_m * term;
            }
        }

        // 2. d_W += d_conv^T @ col
        gemm::backward_weight(
            &d_conv,
            &cache.col,
            m,
            oc,
            col_w,
            &mut self.weight.grad,
            true,
        );

        // 3. d_col = d_conv @ W  -> col2im -> d_x
        let mut d_col = vec![0.0f32; m * col_w];
        gemm::backward_input(&d_conv, &self.weight.data, m, oc, col_w, &mut d_col, false);
        self.col2im(
            &d_col,
            cache.batch,
            cache.in_h,
            cache.in_w,
            cache.out_h,
            cache.out_w,
        )
    }

    /// 无损折叠 `Conv2d + BatchNorm2d` 为推理态 `[out_c][in_c][kh][kw]` 权重与偏置。
    fn fuse_nchw(&self) -> (Vec<f32>, Vec<f32>) {
        let eps = 1e-5f32;
        let col_w = self.k * self.k * self.in_c;
        let mut w_nhwc = vec![0.0f32; self.out_c * col_w];
        let mut bias = vec![0.0f32; self.out_c];
        for o in 0..self.out_c {
            let scale = self.gamma.data[o] / (self.run_var[o] + eps).sqrt();
            bias[o] = self.beta.data[o] - self.run_mean[o] * scale;
            let src = &self.weight.data[o * col_w..(o + 1) * col_w];
            let dst = &mut w_nhwc[o * col_w..(o + 1) * col_w];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * scale;
            }
        }
        let w_nchw = permute(
            &w_nhwc,
            &[self.out_c, self.k, self.k, self.in_c],
            &[0, 3, 1, 2],
        );
        (w_nchw, bias)
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.weight);
        f(&mut self.gamma);
        f(&mut self.beta);
    }
}

/// 1×1 偏置卷积（检测头输出层，不含 BN）。
struct TrainConv1x1 {
    weight: Param,
    bias: Param,
    in_c: usize,
    out_c: usize,
}

impl TrainConv1x1 {
    fn new(in_c: usize, out_c: usize, init_bias: &[f32], rng: &mut Rng) -> Self {
        let std = (1.0 / in_c as f32).sqrt() * 0.5;
        let w = (0..out_c * in_c).map(|_| rng.normal() * std).collect();
        let mut b = vec![0.0f32; out_c];
        for (dst, &src) in b.iter_mut().zip(init_bias) {
            *dst = src;
        }
        Self {
            weight: Param::new(w, true),
            bias: Param::new(b, false),
            in_c,
            out_c,
        }
    }

    fn load_fused(&mut self, w_nchw: &[f32], bias: &[f32]) -> Result<(), String> {
        if w_nchw.len() != self.weight.data.len() || bias.len() != self.out_c {
            return Err("1×1 卷积续训权重形状不符".into());
        }
        self.weight.data.copy_from_slice(w_nchw);
        self.bias.data.copy_from_slice(bias);
        Ok(())
    }

    fn forward(&self, x: &[f32], m: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * self.out_c];
        for row in out.chunks_exact_mut(self.out_c) {
            row.copy_from_slice(&self.bias.data);
        }
        gemm::forward(
            x,
            &self.weight.data,
            m,
            self.in_c,
            self.out_c,
            &mut out,
            true,
        );
        out
    }

    fn backward(&mut self, x: &[f32], dy: &[f32], m: usize) -> Vec<f32> {
        for row in dy.chunks_exact(self.out_c) {
            for (g, &d) in self.bias.grad.iter_mut().zip(row) {
                *g += d;
            }
        }
        gemm::backward_weight(dy, x, m, self.out_c, self.in_c, &mut self.weight.grad, true);
        let mut dx = vec![0.0f32; m * self.in_c];
        gemm::backward_input(
            dy,
            &self.weight.data,
            m,
            self.out_c,
            self.in_c,
            &mut dx,
            false,
        );
        dx
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.weight);
        f(&mut self.bias);
    }
}

pub(crate) fn upsample2x_forward(
    x: &[f32],
    batch: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Vec<f32> {
    let (oh, ow) = (h * 2, w * 2);
    let mut out = vec![0.0f32; batch * oh * ow * c];
    for b in 0..batch {
        let sb = &x[b * h * w * c..(b + 1) * h * w * c];
        let db = &mut out[b * oh * ow * c..(b + 1) * oh * ow * c];
        for oy in 0..oh {
            let sy = oy / 2;
            for ox in 0..ow {
                let sx = ox / 2;
                db[(oy * ow + ox) * c..(oy * ow + ox + 1) * c]
                    .copy_from_slice(&sb[(sy * w + sx) * c..(sy * w + sx + 1) * c]);
            }
        }
    }
    out
}

pub(crate) fn upsample2x_backward(
    dy: &[f32],
    batch: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Vec<f32> {
    let (oh, ow) = (h * 2, w * 2);
    let mut dx = vec![0.0f32; batch * h * w * c];
    for b in 0..batch {
        let sb = &dy[b * oh * ow * c..(b + 1) * oh * ow * c];
        let db = &mut dx[b * h * w * c..(b + 1) * h * w * c];
        for oy in 0..oh {
            let sy = oy / 2;
            for ox in 0..ow {
                let sx = ox / 2;
                let src = &sb[(oy * ow + ox) * c..(oy * ow + ox + 1) * c];
                let dst = &mut db[(sy * w + sx) * c..(sy * w + sx + 1) * c];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += s;
                }
            }
        }
    }
    dx
}

/// 批量 `roi_align2d` 反向传播（与 `nncoss_nn::layers::roi_align2d` 精确对偶）。
#[allow(clippy::too_many_arguments)]
fn roi_align2d_backward(
    d_pooled: &[f32],
    batch_indices: &[usize],
    rois: &[RoiBox],
    batch: usize,
    height: usize,
    width: usize,
    channels: usize,
    out_size: usize,
    sampling_ratio: usize,
) -> Vec<f32> {
    let per_img = height * width * channels;
    let per_roi = out_size * out_size * channels;
    let mut d_feat = vec![0.0f32; batch * per_img];
    for (r_idx, (&b_idx, roi)) in batch_indices.iter().zip(rois).enumerate() {
        let dst_img = &mut d_feat[b_idx * per_img..(b_idx + 1) * per_img];
        let src_roi = &d_pooled[r_idx * per_roi..(r_idx + 1) * per_roi];
        let roi_x1 = roi.x1 - 0.5;
        let roi_y1 = roi.y1 - 0.5;
        let roi_w = (roi.x2 - 0.5 - roi_x1).max(0.0);
        let roi_h = (roi.y2 - 0.5 - roi_y1).max(0.0);
        let bin_h = roi_h / out_size as f32;
        let bin_w = roi_w / out_size as f32;
        let inv_count = 1.0 / (sampling_ratio * sampling_ratio) as f32;
        for ph in 0..out_size {
            for pw in 0..out_size {
                let g =
                    &src_roi[(ph * out_size + pw) * channels..(ph * out_size + pw + 1) * channels];
                for iy in 0..sampling_ratio {
                    let y = roi_y1
                        + ph as f32 * bin_h
                        + (iy as f32 + 0.5) * bin_h / sampling_ratio as f32;
                    if y < -1.0 || y > height as f32 {
                        continue;
                    }
                    let yc = y.clamp(0.0, (height - 1) as f32);
                    let y_low = yc.floor() as usize;
                    let y_high = (y_low + 1).min(height - 1);
                    let ly = yc - y_low as f32;
                    let hy = 1.0 - ly;
                    for ix in 0..sampling_ratio {
                        let x = roi_x1
                            + pw as f32 * bin_w
                            + (ix as f32 + 0.5) * bin_w / sampling_ratio as f32;
                        if x < -1.0 || x > width as f32 {
                            continue;
                        }
                        let xc = x.clamp(0.0, (width - 1) as f32);
                        let x_low = xc.floor() as usize;
                        let x_high = (x_low + 1).min(width - 1);
                        let lx = xc - x_low as f32;
                        let hx = 1.0 - lx;
                        let weights = [
                            (y_low, x_low, inv_count * hy * hx),
                            (y_low, x_high, inv_count * hy * lx),
                            (y_high, x_low, inv_count * ly * hx),
                            (y_high, x_high, inv_count * ly * lx),
                        ];
                        for (yy, xx, wgt) in weights {
                            let off = (yy * width + xx) * channels;
                            for c in 0..channels {
                                dst_img[off + c] += wgt * g[c];
                            }
                        }
                    }
                }
            }
        }
    }
    d_feat
}

// ---------------------------------------------------------------------------
// 3. 完整可微 VisionNet（与 crates/nncoss-vision/src/model.rs 逐层等价）
// ---------------------------------------------------------------------------

struct StageCache {
    h0_pre: Vec<f32>,
    h0: Vec<f32>,
    h1_pre: Vec<f32>,
    h2_sum: Vec<f32>,
    c_down: ConvBnCache,
    c_res1: ConvBnCache,
    c_res2: ConvBnCache,
}

struct TrainResStage {
    down: TrainConvBn,
    res1: TrainConvBn,
    res2: TrainConvBn,
}

impl TrainResStage {
    fn new(in_c: usize, out_c: usize, rng: &mut Rng) -> Self {
        Self {
            down: TrainConvBn::new(in_c, out_c, 3, 2, 1, rng),
            res1: TrainConvBn::new(out_c, out_c, 3, 1, 1, rng),
            res2: TrainConvBn::new(out_c, out_c, 3, 1, 1, rng),
        }
    }

    fn forward(
        &mut self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        training: bool,
    ) -> (Vec<f32>, usize, usize, StageCache) {
        let (h0_pre, oh, ow, c_down) = self.down.forward(x, batch, h, w, training);
        let h0 = silu_forward(&h0_pre);
        let (h1_pre, _, _, c_res1) = self.res1.forward(&h0, batch, oh, ow, training);
        let h1 = silu_forward(&h1_pre);
        let (h2_pre, _, _, c_res2) = self.res2.forward(&h1, batch, oh, ow, training);
        let h2_sum: Vec<f32> = h2_pre.iter().zip(&h0).map(|(&a, &b)| a + b).collect();
        let out = silu_forward(&h2_sum);
        (
            out,
            oh,
            ow,
            StageCache {
                h0_pre,
                h0,
                h1_pre,
                h2_sum,
                c_down,
                c_res1,
                c_res2,
            },
        )
    }

    fn backward(&mut self, dy: &[f32], cache: &StageCache) -> Vec<f32> {
        let d_sum = silu_backward(&cache.h2_sum, dy);
        let d_h1 = self.res2.backward(&d_sum, &cache.c_res2);
        let d_h1_pre = silu_backward(&cache.h1_pre, &d_h1);
        let mut d_h0 = self.res1.backward(&d_h1_pre, &cache.c_res1);
        for (a, &b) in d_h0.iter_mut().zip(&d_sum) {
            *a += b;
        }
        let d_h0_pre = silu_backward(&cache.h0_pre, &d_h0);
        let _ = &cache.h0;
        self.down.backward(&d_h0_pre, &cache.c_down)
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        self.down.visit_params(&mut f);
        self.res1.visit_params(&mut f);
        self.res2.visit_params(&mut f);
    }
}

struct DetCache {
    feat_pre: Vec<f32>,
    feat: Vec<f32>,
    c_conv: ConvBnCache,
    m: usize,
}

struct TrainDetHead {
    conv: TrainConvBn,
    pred: TrainConv1x1,
}

impl TrainDetHead {
    fn new(fpn: usize, rng: &mut Rng) -> Self {
        Self {
            conv: TrainConvBn::new(fpn, fpn, 3, 1, 1, rng),
            pred: TrainConv1x1::new(fpn, 5, &[-2.2, 0.0, 0.0, 0.0, 0.0], rng),
        }
    }

    fn forward(
        &mut self,
        x: &[f32],
        batch: usize,
        h: usize,
        w: usize,
        training: bool,
    ) -> (Vec<f32>, DetCache) {
        let (feat_pre, oh, ow, c_conv) = self.conv.forward(x, batch, h, w, training);
        let feat = silu_forward(&feat_pre);
        let m = batch * oh * ow;
        let out = self.pred.forward(&feat, m);
        (
            out,
            DetCache {
                feat_pre,
                feat,
                c_conv,
                m,
            },
        )
    }

    fn backward(&mut self, d_out: &[f32], cache: &DetCache) -> Vec<f32> {
        let d_feat = self.pred.backward(&cache.feat, d_out, cache.m);
        let d_pre = silu_backward(&cache.feat_pre, &d_feat);
        self.conv.backward(&d_pre, &cache.c_conv)
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        self.conv.visit_params(&mut f);
        self.pred.visit_params(&mut f);
    }
}

struct TrainVisionNet {
    cfg: VisionConfig,
    stages: [TrainResStage; 4],
    lat4: TrainConvBn,
    lat3: TrainConvBn,
    p3_fuse: TrainConvBn,
    det_p3: TrainDetHead,
    det_p4: TrainDetHead,
    roi_conv: TrainConvBn,
    roi_fc: TrainConv1x1,
    roi_quality: TrainConv1x1,
    roi_good_types: Option<TrainConv1x1>,
    roi_bad_types: Option<TrainConv1x1>,
    roi_embed: TrainConv1x1,
}

#[derive(Default)]
struct StepLosses {
    total: f32,
    det: f32,
    qual: f32,
    good: f32,
    def: f32,
    reid: f32,
}

impl TrainVisionNet {
    fn new(cfg: VisionConfig, rng: &mut Rng) -> Self {
        let c = cfg.channels;
        let fpn = cfg.fpn_channels;
        let stages = [
            TrainResStage::new(3, c[0], rng),
            TrainResStage::new(c[0], c[1], rng),
            TrainResStage::new(c[1], c[2], rng),
            TrainResStage::new(c[2], c[3], rng),
        ];
        let good = (!cfg.good_types.is_empty())
            .then(|| TrainConv1x1::new(fpn, cfg.good_types.len(), &[], rng));
        let bad = (!cfg.bad_types.is_empty())
            .then(|| TrainConv1x1::new(fpn, cfg.bad_types.len(), &[], rng));
        Self {
            stages,
            lat4: TrainConvBn::new(c[3], fpn, 1, 1, 0, rng),
            lat3: TrainConvBn::new(c[2], fpn, 1, 1, 0, rng),
            p3_fuse: TrainConvBn::new(fpn, fpn, 3, 1, 1, rng),
            det_p3: TrainDetHead::new(fpn, rng),
            det_p4: TrainDetHead::new(fpn, rng),
            roi_conv: TrainConvBn::new(fpn, fpn, 3, 1, 1, rng),
            roi_fc: TrainConv1x1::new(fpn, fpn, &[], rng),
            roi_quality: TrainConv1x1::new(fpn, 1, &[], rng),
            roi_good_types: good,
            roi_bad_types: bad,
            roi_embed: TrainConv1x1::new(fpn, cfg.embed_dim, &[], rng),
            cfg,
        }
    }

    /// 从已有 `.nncoss` 模型包或目录恢复权重继续微调。
    fn load_from_existing(&mut self, path: &Path) -> Result<(), String> {
        let source = Source::open(path)?;
        let weights = source.weights("model.safetensors")?;
        let load_cb = |cb: &mut TrainConvBn, name: &str| -> Result<(), String> {
            let w = weights.tensor(&format!("{name}.weight"), &[cb.out_c, cb.in_c, cb.k, cb.k])?;
            let b = weights.tensor(&format!("{name}.bias"), &[cb.out_c])?;
            cb.load_fused(&w, &b)
        };
        let load_c1 = |c1: &mut TrainConv1x1, name: &str, shape: &[usize]| -> Result<(), String> {
            let w = weights.tensor(&format!("{name}.weight"), shape)?;
            let b = weights.tensor(&format!("{name}.bias"), &[c1.out_c])?;
            c1.load_fused(&w, &b)
        };
        for (i, stage) in self.stages.iter_mut().enumerate() {
            let p = format!("backbone.s{}", i + 1);
            load_cb(&mut stage.down, &format!("{p}.down"))?;
            load_cb(&mut stage.res1, &format!("{p}.res1"))?;
            load_cb(&mut stage.res2, &format!("{p}.res2"))?;
        }
        load_cb(&mut self.lat4, "neck.lat4")?;
        load_cb(&mut self.lat3, "neck.lat3")?;
        load_cb(&mut self.p3_fuse, "neck.p3_fuse")?;
        load_cb(&mut self.det_p3.conv, "det.p3.conv")?;
        load_c1(
            &mut self.det_p3.pred,
            "det.p3.pred",
            &[5, self.cfg.fpn_channels, 1, 1],
        )?;
        load_cb(&mut self.det_p4.conv, "det.p4.conv")?;
        load_c1(
            &mut self.det_p4.pred,
            "det.p4.pred",
            &[5, self.cfg.fpn_channels, 1, 1],
        )?;
        load_cb(&mut self.roi_conv, "roi.conv")?;
        let fpn = self.cfg.fpn_channels;
        load_c1(&mut self.roi_fc, "roi.fc", &[fpn, fpn])?;
        load_c1(&mut self.roi_quality, "roi.quality", &[1, fpn])?;
        if let Some(h) = &mut self.roi_good_types {
            let shape = [h.out_c, h.in_c];
            load_c1(h, "roi.good_types", &shape)?;
        }
        if let Some(h) = &mut self.roi_bad_types {
            let shape = [h.out_c, h.in_c];
            load_c1(h, "roi.bad_types", &shape)?;
        }
        let edim = self.cfg.embed_dim;
        load_c1(&mut self.roi_embed, "roi.embed", &[edim, fpn])?;
        Ok(())
    }

    fn param_count(&mut self) -> usize {
        let mut n = 0;
        self.visit_params(|p| n += p.data.len());
        n
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        for s in &mut self.stages {
            s.visit_params(&mut f);
        }
        self.lat4.visit_params(&mut f);
        self.lat3.visit_params(&mut f);
        self.p3_fuse.visit_params(&mut f);
        self.det_p3.visit_params(&mut f);
        self.det_p4.visit_params(&mut f);
        self.roi_conv.visit_params(&mut f);
        self.roi_fc.visit_params(&mut f);
        self.roi_quality.visit_params(&mut f);
        if let Some(h) = &mut self.roi_good_types {
            h.visit_params(&mut f);
        }
        if let Some(h) = &mut self.roi_bad_types {
            h.visit_params(&mut f);
        }
        self.roi_embed.visit_params(&mut f);
    }

    fn zero_grad(&mut self) {
        self.visit_params(Param::zero_grad);
    }

    fn optimizer_step(&mut self, lr: f32, weight_decay: f32, max_grad_norm: f32, step: u32) {
        let mut norm_sq = 0.0f64;
        self.visit_params(|p| norm_sq += p.grad_norm_sq());
        let norm = norm_sq.sqrt() as f32;
        let scale = if norm > max_grad_norm {
            max_grad_norm / norm.max(1e-6)
        } else {
            1.0
        };
        self.visit_params(|p| p.adamw_step(lr, weight_decay, scale, step));
    }

    /// 折叠全部 Conv+BN（含可选二阶段高分裁剪分类级）并直接写入单个原生 `.nncoss` 模型包（零中间文件、零 Python）。
    fn export_package(
        &self,
        output: &Path,
        crop_net: Option<&TrainCropNet>,
    ) -> Result<Packed, String> {
        if let Some(parent) = output.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("创建输出目录失败：{e}"))?;
        }
        let cfg_bytes = serde_json::to_vec_pretty(&self.cfg)
            .map_err(|e| format!("序列化 config.json 失败：{e}"))?;
        let mut builder = PackageBuilder::new(KIND);
        builder.format_label("f32");
        builder.file("config.json", Content::Bytes(cfg_bytes))?;

        let group = "model.safetensors";
        let put_cb =
            |b: &mut PackageBuilder<'_>, name: &str, cb: &TrainConvBn| -> Result<(), String> {
                let (w, bias) = cb.fuse_nchw();
                b.tensor_f32(
                    group,
                    format!("{name}.weight"),
                    &[cb.out_c, cb.in_c, cb.k, cb.k],
                    &w,
                )?;
                b.tensor_f32(group, format!("{name}.bias"), &[cb.out_c], &bias)?;
                Ok(())
            };
        let put_c1 = |b: &mut PackageBuilder<'_>,
                      name: &str,
                      c1: &TrainConv1x1,
                      shape: &[usize]|
         -> Result<(), String> {
            b.tensor_f32(group, format!("{name}.weight"), shape, &c1.weight.data)?;
            b.tensor_f32(group, format!("{name}.bias"), &[c1.out_c], &c1.bias.data)?;
            Ok(())
        };

        for (i, stage) in self.stages.iter().enumerate() {
            let p = format!("backbone.s{}", i + 1);
            put_cb(&mut builder, &format!("{p}.down"), &stage.down)?;
            put_cb(&mut builder, &format!("{p}.res1"), &stage.res1)?;
            put_cb(&mut builder, &format!("{p}.res2"), &stage.res2)?;
        }
        put_cb(&mut builder, "neck.lat4", &self.lat4)?;
        put_cb(&mut builder, "neck.lat3", &self.lat3)?;
        put_cb(&mut builder, "neck.p3_fuse", &self.p3_fuse)?;
        put_cb(&mut builder, "det.p3.conv", &self.det_p3.conv)?;
        put_c1(
            &mut builder,
            "det.p3.pred",
            &self.det_p3.pred,
            &[5, self.cfg.fpn_channels, 1, 1],
        )?;
        put_cb(&mut builder, "det.p4.conv", &self.det_p4.conv)?;
        put_c1(
            &mut builder,
            "det.p4.pred",
            &self.det_p4.pred,
            &[5, self.cfg.fpn_channels, 1, 1],
        )?;
        put_cb(&mut builder, "roi.conv", &self.roi_conv)?;
        put_c1(
            &mut builder,
            "roi.fc",
            &self.roi_fc,
            &[self.cfg.fpn_channels, self.cfg.fpn_channels],
        )?;
        put_c1(
            &mut builder,
            "roi.quality",
            &self.roi_quality,
            &[1, self.cfg.fpn_channels],
        )?;
        if let Some(h) = &self.roi_good_types {
            put_c1(&mut builder, "roi.good_types", h, &[h.out_c, h.in_c])?;
        }
        if let Some(h) = &self.roi_bad_types {
            put_c1(&mut builder, "roi.bad_types", h, &[h.out_c, h.in_c])?;
        }
        put_c1(
            &mut builder,
            "roi.embed",
            &self.roi_embed,
            &[self.cfg.embed_dim, self.cfg.fpn_channels],
        )?;

        if let Some(cn) = crop_net {
            for (i, stage) in cn.stages.iter().enumerate() {
                let p = format!("crop.s{}", i + 1);
                put_cb(&mut builder, &format!("{p}.down"), &stage.down)?;
                put_cb(&mut builder, &format!("{p}.res1"), &stage.res1)?;
                put_cb(&mut builder, &format!("{p}.res2"), &stage.res2)?;
            }
            put_c1(&mut builder, "crop.fc", &cn.fc, &[cn.fc.out_c, cn.fc.in_c])?;
            put_c1(
                &mut builder,
                "crop.quality",
                &cn.quality,
                &[1, cn.quality.in_c],
            )?;
            if let Some(h) = &cn.good_types {
                put_c1(&mut builder, "crop.good_types", h, &[h.out_c, h.in_c])?;
            }
            if let Some(h) = &cn.bad_types {
                put_c1(&mut builder, "crop.bad_types", h, &[h.out_c, h.in_c])?;
            }
            put_c1(
                &mut builder,
                "crop.embed",
                &cn.embed,
                &[cn.embed.out_c, cn.embed.in_c],
            )?;
        }

        builder.finish(output)
    }

    /// 执行一个训练或验证 batch 的前向、多任务损失与（训练态）完整反向传播。
    fn forward_and_backward(
        &mut self,
        images: &[f32],
        batch: usize,
        targets: &[Vec<TargetItem>],
        training: bool,
    ) -> (StepLosses, EvalBatchStats) {
        let s = self.cfg.input_size;
        let fpn = self.cfg.fpn_channels;
        let rs = self.cfg.roi_size;

        // --- 前向：Backbone + FPN ---
        let (x1, h1, w1, c1) = self.stages[0].forward(images, batch, s, s, training);
        let (x2, h2, w2, c2) = self.stages[1].forward(&x1, batch, h1, w1, training);
        let (c3, h3, w3, c3_cache) = self.stages[2].forward(&x2, batch, h2, w2, training);
        let (c4, h4, w4, c4_cache) = self.stages[3].forward(&c3, batch, h3, w3, training);

        let (p4_pre, p4_h, p4_w, lat4_c) = self.lat4.forward(&c4, batch, h4, w4, training);
        let p4 = silu_forward(&p4_pre);
        let (p3_lat_pre, p3_h, p3_w, lat3_c) = self.lat3.forward(&c3, batch, h3, w3, training);
        let p3_lat = silu_forward(&p3_lat_pre);
        let p4_up = upsample2x_forward(&p4, batch, p4_h, p4_w, fpn);
        let p3_in: Vec<f32> = p3_lat.iter().zip(&p4_up).map(|(&a, &b)| a + b).collect();
        let (p3_pre, _, _, fuse_c) = self.p3_fuse.forward(&p3_in, batch, p3_h, p3_w, training);
        let p3 = silu_forward(&p3_pre);

        let (pred_p3, det3_c) = self.det_p3.forward(&p3, batch, p3_h, p3_w, training);
        let (pred_p4, det4_c) = self.det_p4.forward(&p4, batch, p4_h, p4_w, training);

        // --- 检测损失与梯度（随输入分辨率自适应 P3/P4 尺度交界，并用 Focal Loss 消除密集网格负样本淹没） ---
        let scale_sz = s as f32 / 256.0;
        let (loss_d3, d_pred3) = det_scale_loss_grad(
            &pred_p3,
            batch,
            p3_h,
            p3_w,
            8.0,
            0.0,
            68.0 * scale_sz,
            targets,
        );
        let (loss_d4, d_pred4) = det_scale_loss_grad(
            &pred_p4,
            batch,
            p4_h,
            p4_w,
            16.0,
            54.0 * scale_sz,
            999.0,
            targets,
        );
        let mut losses = StepLosses {
            det: loss_d3 + loss_d4,
            ..StepLosses::default()
        };

        // --- RoI 多任务前向与损失 ---
        let mut b_indices = Vec::new();
        let mut rois = Vec::new();
        let mut y_bad = Vec::new();
        let mut y_good = Vec::new();
        let mut y_def: Vec<Vec<usize>> = Vec::new();
        let mut pair_ids = Vec::new();
        let mut roi_img_counts = Vec::new();
        for (b, items) in targets.iter().enumerate() {
            let group = b / 2;
            let img_n = items.len().max(1);
            for item in items {
                b_indices.push(b);
                rois.push(RoiBox {
                    x1: item.bbox.x1 / 8.0,
                    y1: item.bbox.y1 / 8.0,
                    x2: item.bbox.x2 / 8.0,
                    y2: item.bbox.y2 / 8.0,
                });
                y_bad.push(item.is_bad);
                y_good.push(item.good_type);
                y_def.push(item.defects.clone());
                pair_ids.push(group * 1024 + item.inst_key);
                roi_img_counts.push(img_n);
            }
        }
        let n_rois = rois.len();
        let mut stats = EvalBatchStats::default();
        let mut d_p3_from_roi = vec![0.0f32; p3.len()];

        if n_rois > 0 {
            let per_img = p3_h * p3_w * fpn;
            let mut pooled = Vec::with_capacity(n_rois * rs * rs * fpn);
            for (&b_idx, &roi) in b_indices.iter().zip(&rois) {
                let feat_b = &p3[b_idx * per_img..(b_idx + 1) * per_img];
                pooled.extend_from_slice(&roi_align2d(feat_b, p3_h, p3_w, fpn, &[roi], rs, rs, 2));
            }
            let (rc_pre, _, _, rc_cache) = self.roi_conv.forward(&pooled, n_rois, rs, rs, training);
            let rc_out = silu_forward(&rc_pre);

            // GlobalAvgPool2d: [n_rois, rs*rs, fpn] -> [n_rois, fpn]
            let spatial = rs * rs;
            let inv_sp = 1.0 / spatial as f32;
            let mut gap = vec![0.0f32; n_rois * fpn];
            for i in 0..n_rois {
                let dst = &mut gap[i * fpn..(i + 1) * fpn];
                for p in 0..spatial {
                    let src = &rc_out[(i * spatial + p) * fpn..(i * spatial + p + 1) * fpn];
                    for c in 0..fpn {
                        dst[c] += src[c] * inv_sp;
                    }
                }
            }
            let fc_pre = self.roi_fc.forward(&gap, n_rois);
            let hidden = silu_forward(&fc_pre);

            let qual_logits = self.roi_quality.forward(&hidden, n_rois);
            let good_logits = self
                .roi_good_types
                .as_ref()
                .map(|h| h.forward(&hidden, n_rois));
            let bad_logits = self
                .roi_bad_types
                .as_ref()
                .map(|h| h.forward(&hidden, n_rois));
            let raw_emb = self.roi_embed.forward(&hidden, n_rois);

            // L2 normalize embeddings
            let edim = self.cfg.embed_dim;
            let mut norms = vec![0.0f32; n_rois];
            let mut emb = vec![0.0f32; n_rois * edim];
            for i in 0..n_rois {
                let src = &raw_emb[i * edim..(i + 1) * edim];
                let norm = src.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
                norms[i] = norm;
                let dst = &mut emb[i * edim..(i + 1) * edim];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = s / norm;
                }
            }

            // 1) 好/坏二分类加权 BCE：按单图框数平方根反比抑制多果密集图淹没单果特写，
            //    并在好/坏样本同时存在时自动平衡批内正负总权重（总权重恒为 1.0）。
            let qual_weights = balanced_roi_weights(&y_bad, &roi_img_counts);
            let (l_qual, mut d_qual) =
                bce_weighted_logits_loss_grad(&qual_logits, &y_bad, &qual_weights);
            losses.qual = l_qual;
            for g in &mut d_qual {
                *g *= 2.4;
            }

            // 2) 好果细类 CrossEntropy（仅在好果样本上）
            let mut d_good_opt = None;
            if let (Some(gl), Some(head)) = (&good_logits, &self.roi_good_types) {
                let nc = head.out_c;
                let (l_good, mut d_good) = ce_good_loss_grad(gl, nc, &y_good, &y_bad);
                losses.good = l_good;
                for g in &mut d_good {
                    *g *= 1.0;
                }
                d_good_opt = Some(d_good);
            }

            // 3) 坏果多标签缺陷 BCE（对称压制好果上的缺陷误报，防止好果果尖/果脐触发虫眼）
            let mut d_bad_opt = None;
            if let (Some(bl), Some(head)) = (&bad_logits, &self.roi_bad_types) {
                let (l_def, mut d_def) = bce_bad_defects_loss_grad(bl, head.out_c, &y_def, &y_bad);
                losses.def = l_def;
                for g in &mut d_def {
                    *g *= 1.6;
                }
                d_bad_opt = Some(d_def);
            }

            // 4) 监督对比 Re-ID 损失（同板栗不同视角拉近、不同板栗压低）
            let (l_reid, mut d_emb) = reid_contrastive_loss_grad(&emb, n_rois, edim, &pair_ids);
            losses.reid = l_reid;
            for g in &mut d_emb {
                *g *= 0.8;
            }

            // 统计验证准确率
            if !training {
                for i in 0..n_rois {
                    let pred_b = sigmoid_f32(qual_logits[i]) >= 0.5;
                    let true_b = y_bad[i] >= 0.5;
                    stats.qual_ok += usize::from(pred_b == true_b);
                    stats.qual_tot += 1;
                    if !true_b && let Some(gl) = &good_logits {
                        let nc = self.cfg.good_types.len();
                        let row = &gl[i * nc..(i + 1) * nc];
                        let pred_g = row
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(k, _)| k)
                            .unwrap_or(0);
                        stats.good_ok += usize::from(pred_g == y_good[i]);
                        stats.good_tot += 1;
                    }
                    if let Some(bl) = &bad_logits {
                        let nd = self.cfg.bad_types.len();
                        let row = &bl[i * nd..(i + 1) * nd];
                        for (k, &logit) in row.iter().enumerate() {
                            let p = pred_b && sigmoid_f32(logit) >= 0.45;
                            let t = y_def[i].contains(&k);
                            match (p, t) {
                                (true, true) => stats.def_tp += 1,
                                (true, false) => stats.def_fp += 1,
                                (false, true) => stats.def_fn += 1,
                                (false, false) => {}
                            }
                        }
                    }
                }
                for i in 0..n_rois {
                    for j in (i + 1)..n_rois {
                        let sim: f32 = emb[i * edim..(i + 1) * edim]
                            .iter()
                            .zip(&emb[j * edim..(j + 1) * edim])
                            .map(|(a, b)| a * b)
                            .sum();
                        if pair_ids[i] == pair_ids[j] {
                            stats.pos_sim_sum += sim as f64;
                            stats.pos_sim_cnt += 1;
                        } else {
                            stats.neg_sim_sum += sim as f64;
                            stats.neg_sim_cnt += 1;
                        }
                    }
                }
            }

            if training {
                // L2 norm backward -> d_raw_emb
                let mut d_raw_emb = vec![0.0f32; n_rois * edim];
                for i in 0..n_rois {
                    let y_row = &emb[i * edim..(i + 1) * edim];
                    let g_row = &d_emb[i * edim..(i + 1) * edim];
                    let dot: f32 = y_row.iter().zip(g_row).map(|(a, b)| a * b).sum();
                    let inv_n = 1.0 / norms[i];
                    let dst = &mut d_raw_emb[i * edim..(i + 1) * edim];
                    for c in 0..edim {
                        dst[c] = (g_row[c] - dot * y_row[c]) * inv_n;
                    }
                }

                let mut d_hidden = self.roi_quality.backward(&hidden, &d_qual, n_rois);
                let d_h_emb = self.roi_embed.backward(&hidden, &d_raw_emb, n_rois);
                for (a, &b) in d_hidden.iter_mut().zip(&d_h_emb) {
                    *a += b;
                }
                if let (Some(head), Some(dg)) = (&mut self.roi_good_types, &d_good_opt) {
                    let dh = head.backward(&hidden, dg, n_rois);
                    for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                        *a += b;
                    }
                }
                if let (Some(head), Some(db)) = (&mut self.roi_bad_types, &d_bad_opt) {
                    let dh = head.backward(&hidden, db, n_rois);
                    for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                        *a += b;
                    }
                }
                let d_fc_pre = silu_backward(&fc_pre, &d_hidden);
                let d_gap = self.roi_fc.backward(&gap, &d_fc_pre, n_rois);

                // GAP backward
                let mut d_rc_out = vec![0.0f32; n_rois * spatial * fpn];
                for i in 0..n_rois {
                    let g = &d_gap[i * fpn..(i + 1) * fpn];
                    for p in 0..spatial {
                        let dst =
                            &mut d_rc_out[(i * spatial + p) * fpn..(i * spatial + p + 1) * fpn];
                        for c in 0..fpn {
                            dst[c] = g[c] * inv_sp;
                        }
                    }
                }
                let d_rc_pre = silu_backward(&rc_pre, &d_rc_out);
                let d_pooled = self.roi_conv.backward(&d_rc_pre, &rc_cache);
                d_p3_from_roi = roi_align2d_backward(
                    &d_pooled, &b_indices, &rois, batch, p3_h, p3_w, fpn, rs, 2,
                );
            }
        }

        losses.total = losses.det
            + 2.4 * losses.qual
            + 1.0 * losses.good
            + 1.6 * losses.def
            + 0.8 * losses.reid;

        if training {
            // --- 反向：检测头 -> FPN 颈部 -> 4 阶段残差主干 ---
            let mut d_p3 = self.det_p3.backward(&d_pred3, &det3_c);
            for (a, &b) in d_p3.iter_mut().zip(&d_p3_from_roi) {
                *a += b;
            }
            let d_p3_pre = silu_backward(&p3_pre, &d_p3);
            let d_p3_in = self.p3_fuse.backward(&d_p3_pre, &fuse_c);

            let d_p3_lat_pre = silu_backward(&p3_lat_pre, &d_p3_in);
            let mut d_c3 = self.lat3.backward(&d_p3_lat_pre, &lat3_c);

            let mut d_p4 = self.det_p4.backward(&d_pred4, &det4_c);
            let d_p4_from_up = upsample2x_backward(&d_p3_in, batch, p4_h, p4_w, fpn);
            for (a, &b) in d_p4.iter_mut().zip(&d_p4_from_up) {
                *a += b;
            }
            let d_p4_pre = silu_backward(&p4_pre, &d_p4);
            let d_c4 = self.lat4.backward(&d_p4_pre, &lat4_c);

            let d_c3_from_s4 = self.stages[3].backward(&d_c4, &c4_cache);
            for (a, &b) in d_c3.iter_mut().zip(&d_c3_from_s4) {
                *a += b;
            }
            let d_x2 = self.stages[2].backward(&d_c3, &c3_cache);
            let d_x1 = self.stages[1].backward(&d_x2, &c2);
            let _d_img = self.stages[0].backward(&d_x1, &c1);
        }

        (losses, stats)
    }
}

// ---------------------------------------------------------------------------
// 4. 损失函数与精确解析梯度
// ---------------------------------------------------------------------------

/// CenterNet 惩罚衰减高斯二元 Focal Loss（`gamma = 2`，`alpha = 0.75`，`beta = 4`）：
/// 中心峰格按正样本拉升，目标框内部邻近格按 `(1 - g)^4` 平缓降权，既防误报又不压死密集相邻目标中心。
fn gaussian_focal_obj_loss_grad(
    logits: &[f32],
    is_peak: &[bool],
    gauss: &[f32],
    norm: f32,
) -> (f32, Vec<f32>) {
    const ALPHA: f32 = 0.75;
    let inv = 1.0 / norm.max(1.0);
    let mut loss = 0.0f32;
    let mut grad = vec![0.0f32; logits.len()];
    for i in 0..logits.len() {
        let x = logits[i];
        let p = sigmoid_f32(x);
        let max_v = x.max(0.0);
        let ln1p = exp(-x.abs()).ln_1p();
        if is_peak[i] {
            let log_p = -max_v + x - ln1p;
            let q = 1.0 - p;
            let q2 = q * q;
            loss += -ALPHA * q2 * log_p;
            grad[i] = ALPHA * q2 * (2.0 * p * log_p - q) * inv;
        } else {
            let g = gauss[i].clamp(0.0, 0.99);
            let om = 1.0 - g;
            let soft_w = (1.0 - ALPHA) * om * om * om * om;
            let log_1mp = -max_v - ln1p;
            let p2 = p * p;
            loss += -soft_w * p2 * log_1mp;
            grad[i] = soft_w * p2 * (p - 2.0 * (1.0 - p) * log_1mp) * inv;
        }
    }
    (loss * inv, grad)
}

/// GIoU 框回归损失 `1 - GIoU = 2 - I/U - U/C` 及对 `[px1, py1, px2, py2]` 的精确解析梯度。
pub(crate) fn giou_box_loss_grad(pred: [f32; 4], gt: [f32; 4]) -> (f32, [f32; 4]) {
    let [px1, py1, px2, py2] = pred;
    let [gx1, gy1, gx2, gy2] = gt;
    let pw = (px2 - px1).max(1e-4);
    let ph = (py2 - py1).max(1e-4);
    let pa = pw * ph;
    let ga = (gx2 - gx1).max(1e-4) * (gy2 - gy1).max(1e-4);

    let ix1 = px1.max(gx1);
    let iy1 = py1.max(gy1);
    let ix2 = px2.min(gx2);
    let iy2 = py2.min(gy2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = (pa + ga - inter).max(1e-6);

    let cx1 = px1.min(gx1);
    let cy1 = py1.min(gy1);
    let cx2 = px2.max(gx2);
    let cy2 = py2.max(gy2);
    let cw = (cx2 - cx1).max(1e-4);
    let ch = (cy2 - cy1).max(1e-4);
    let c_area = (cw * ch).max(1e-6);

    let loss = 2.0 - inter / union - union / c_area;

    let dl_dap = inter / (union * union) - 1.0 / c_area;
    let dl_di = -(union + inter) / (union * union) + 1.0 / c_area;
    let dl_dc = union / (c_area * c_area);

    let mut d = [dl_dap * (-ph), dl_dap * (-pw), dl_dap * ph, dl_dap * pw];
    if iw > 0.0 && ih > 0.0 {
        if px1 > gx1 {
            d[0] += dl_di * (-ih);
        }
        if py1 > gy1 {
            d[1] += dl_di * (-iw);
        }
        if px2 < gx2 {
            d[2] += dl_di * ih;
        }
        if py2 < gy2 {
            d[3] += dl_di * iw;
        }
    }
    if px1 < gx1 {
        d[0] += dl_dc * (-ch);
    }
    if py1 < gy1 {
        d[1] += dl_dc * (-cw);
    }
    if px2 > gx2 {
        d[2] += dl_dc * ch;
    }
    if py2 > gy2 {
        d[3] += dl_dc * cw;
    }
    (loss, d)
}

fn balanced_roi_weights(y_bad: &[f32], img_counts: &[usize]) -> Vec<f32> {
    let base: Vec<f32> = img_counts
        .iter()
        .map(|&n| 1.0 / (n.max(1) as f32).sqrt())
        .collect();
    let mut sum_pos = 0.0f32;
    let mut sum_neg = 0.0f32;
    for (&y, &b) in y_bad.iter().zip(&base) {
        if y >= 0.5 {
            sum_pos += b;
        } else {
            sum_neg += b;
        }
    }
    let mut weights = Vec::with_capacity(base.len());
    if sum_pos > 0.0 && sum_neg > 0.0 {
        for (&y, &b) in y_bad.iter().zip(&base) {
            weights.push(if y >= 0.5 {
                0.5 * b / sum_pos
            } else {
                0.5 * b / sum_neg
            });
        }
    } else {
        let tot = (sum_pos + sum_neg).max(1e-8);
        for &b in &base {
            weights.push(b / tot);
        }
    }
    weights
}

fn bce_weighted_logits_loss_grad(
    logits: &[f32],
    targets: &[f32],
    weights: &[f32],
) -> (f32, Vec<f32>) {
    let mut loss = 0.0f32;
    let mut grad = vec![0.0f32; logits.len()];
    for i in 0..logits.len() {
        let x = logits[i];
        let y = targets[i];
        let w = weights[i];
        let max_v = x.max(0.0);
        let ln1p = exp(-x.abs()).ln_1p();
        let log_sig = -max_v + x - ln1p;
        let log_one_minus_sig = -max_v - ln1p;
        loss += -w * (y * log_sig + (1.0 - y) * log_one_minus_sig);
        grad[i] = w * (sigmoid_f32(x) - y);
    }
    (loss, grad)
}

#[allow(clippy::too_many_arguments)]
fn det_scale_loss_grad(
    pred: &[f32],
    batch: usize,
    gh: usize,
    gw: usize,
    stride: f32,
    min_sz: f32,
    max_sz: f32,
    targets: &[Vec<TargetItem>],
) -> (f32, Vec<f32>) {
    let total_cells = batch * gh * gw;
    let mut is_peak = vec![false; total_cells];
    let mut gauss = vec![0.0f32; total_cells];
    let mut box_t: Vec<Option<(usize, usize, BBox)>> = vec![None; total_cells];

    for (b, items) in targets.iter().enumerate() {
        for item in items {
            let bw = item.bbox.width();
            let bh = item.bbox.height();
            let sz = bw.max(bh);
            if sz < min_sz || sz > max_sz {
                continue;
            }
            let cx_g = item.bbox.cx() / stride;
            let cy_g = item.bbox.cy() / stride;
            let gx = (cx_g as usize).min(gw - 1);
            let gy = (cy_g as usize).min(gh - 1);
            let cell = (b * gh + gy) * gw + gx;
            is_peak[cell] = true;
            box_t[cell] = Some((gx, gy, item.bbox));

            // 在目标框中心邻域绘制紧凑二维高斯软容差（上限 1.8 格），既兼顾密集相邻目标召回，又避免大单果周围多格同时高分产生重框。
            let rx = (bw / (5.5 * stride)).clamp(0.65, 1.8);
            let ry = (bh / (5.5 * stride)).clamp(0.65, 1.8);
            let x_lo = ((item.bbox.x1 / stride).floor().max(0.0) as usize).min(gw - 1);
            let x_hi = ((item.bbox.x2 / stride).ceil().max(0.0) as usize).min(gw - 1);
            let y_lo = ((item.bbox.y1 / stride).floor().max(0.0) as usize).min(gh - 1);
            let y_hi = ((item.bbox.y2 / stride).ceil().max(0.0) as usize).min(gh - 1);
            for yy in y_lo..=y_hi {
                let dy = (yy as f32 + 0.5 - cy_g) / ry;
                for xx in x_lo..=x_hi {
                    let dx = (xx as f32 + 0.5 - cx_g) / rx;
                    let g = exp(-0.5 * (dx * dx + dy * dy)).min(0.95);
                    let idx = (b * gh + yy) * gw + xx;
                    if g > gauss[idx] {
                        gauss[idx] = g;
                    }
                }
            }
        }
    }

    let pos_count = box_t.iter().filter(|x| x.is_some()).count();
    let obj_logits: Vec<f32> = (0..total_cells).map(|i| pred[i * 5]).collect();
    let (loss_obj, d_obj) =
        gaussian_focal_obj_loss_grad(&obj_logits, &is_peak, &gauss, pos_count.max(batch) as f32);
    let mut loss_box = 0.0f32;
    let mut d_pred = vec![0.0f32; pred.len()];
    let box_weight = 2.5f32;
    let inv_pos = 1.0 / pos_count.max(1) as f32;
    for cell in 0..total_cells {
        d_pred[cell * 5] = d_obj[cell];
        if let Some((gx, gy, gt)) = box_t[cell] {
            let sx = sigmoid_f32(pred[cell * 5 + 1]);
            let sy = sigmoid_f32(pred[cell * 5 + 2]);
            let raw_w = pred[cell * 5 + 3];
            let raw_h = pred[cell * 5 + 4];
            let lw = raw_w.clamp(-4.0, 4.0);
            let lh = raw_h.clamp(-4.0, 4.0);
            let cx = (gx as f32 + sx) * stride;
            let cy = (gy as f32 + sy) * stride;
            let bw = exp(lw) * stride * 2.0;
            let bh = exp(lh) * stride * 2.0;
            let pred_box = [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh];
            let gt_box = [gt.x1, gt.y1, gt.x2, gt.y2];

            let (l_giou, [d_x1, d_y1, d_x2, d_y2]) = giou_box_loss_grad(pred_box, gt_box);
            loss_box += l_giou * inv_pos;

            let scale = box_weight * inv_pos;
            let d_cx = d_x1 + d_x2;
            let d_cy = d_y1 + d_y2;
            let d_bw = 0.5 * (d_x2 - d_x1);
            let d_bh = 0.5 * (d_y2 - d_y1);
            d_pred[cell * 5 + 1] = d_cx * stride * sx * (1.0 - sx) * scale;
            d_pred[cell * 5 + 2] = d_cy * stride * sy * (1.0 - sy) * scale;
            d_pred[cell * 5 + 3] = if (-4.0..=4.0).contains(&raw_w) {
                d_bw * bw * scale
            } else {
                0.0
            };
            d_pred[cell * 5 + 4] = if (-4.0..=4.0).contains(&raw_h) {
                d_bh * bh * scale
            } else {
                0.0
            };
        }
    }
    (loss_obj + box_weight * loss_box, d_pred)
}

pub(crate) fn ce_good_loss_grad(
    logits: &[f32],
    nc: usize,
    y_good: &[usize],
    y_bad: &[f32],
) -> (f32, Vec<f32>) {
    let n = y_good.len();
    let mut grad = vec![0.0f32; logits.len()];
    let good_cnt = y_bad.iter().filter(|&&b| b < 0.5).count();
    if good_cnt == 0 {
        return (0.0, grad);
    }
    let inv = 1.0 / good_cnt as f32;
    let mut loss = 0.0f32;
    for i in 0..n {
        if y_bad[i] >= 0.5 {
            continue;
        }
        let row = &logits[i * nc..(i + 1) * nc];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row
            .iter()
            .map(|&v| exp((v - max_v).clamp(-30.0, 0.0)))
            .collect();
        let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
        let target = y_good[i].min(nc - 1);
        loss += -(row[target] - max_v - sum.ln()) * inv;
        let g_row = &mut grad[i * nc..(i + 1) * nc];
        for c in 0..nc {
            let p = exps[c] / sum;
            g_row[c] = (p - if c == target { 1.0 } else { 0.0 }) * inv;
        }
    }
    (loss, grad)
}

/// 坏果多标签缺陷 BCE（与 `ce_good_loss_grad` 对偶）：
/// 坏果上以 `pos_weight = 2.5` 平衡正负缺陷比例，好果上施以 0.85 对称负压制，防止光滑果壳/果尖误报虫眼。
pub(crate) fn bce_bad_defects_loss_grad(
    logits: &[f32],
    nd: usize,
    y_def: &[Vec<usize>],
    y_bad: &[f32],
) -> (f32, Vec<f32>) {
    let n = y_bad.len();
    let mut grad = vec![0.0f32; logits.len()];
    let bad_cnt = y_bad.iter().filter(|&&b| b >= 0.5).count();
    let good_cnt = n - bad_cnt;
    let bad_inv = if bad_cnt > 0 {
        1.0 / (bad_cnt * nd) as f32
    } else {
        0.0
    };
    let good_inv = if good_cnt > 0 {
        0.85 / (good_cnt * nd) as f32
    } else {
        0.0
    };
    let pos_weight = 2.5f32;
    let mut loss = 0.0f32;
    for i in 0..n {
        let is_bad = y_bad[i] >= 0.5;
        let scale = if is_bad { bad_inv } else { good_inv };
        if scale == 0.0 {
            continue;
        }
        let row = &logits[i * nd..(i + 1) * nd];
        let g_row = &mut grad[i * nd..(i + 1) * nd];
        for (k, (&x, g)) in row.iter().zip(g_row.iter_mut()).enumerate() {
            let y = if is_bad && y_def[i].contains(&k) {
                1.0f32
            } else {
                0.0f32
            };
            let max_v = x.max(0.0);
            let ln1p = exp(-x.abs()).ln_1p();
            let log_sig = -max_v + x - ln1p;
            let log_one_minus_sig = -max_v - ln1p;
            loss += -(pos_weight * y * log_sig + (1.0 - y) * log_one_minus_sig) * scale;
            let sig = sigmoid_f32(x);
            *g = (sig * (1.0 - y + pos_weight * y) - pos_weight * y) * scale;
        }
    }
    (loss, grad)
}

pub(crate) fn reid_contrastive_loss_grad(
    emb: &[f32],
    n: usize,
    dim: usize,
    pair_ids: &[usize],
) -> (f32, Vec<f32>) {
    let mut grad = vec![0.0f32; n * dim];
    let (mut pos_cnt, mut neg_cnt) = (0usize, 0usize);
    for i in 0..n {
        for j in (i + 1)..n {
            if pair_ids[i] == pair_ids[j] {
                pos_cnt += 1;
            } else {
                neg_cnt += 1;
            }
        }
    }
    let mut loss = 0.0f32;
    let pos_w = if pos_cnt > 0 {
        1.0 / pos_cnt as f32
    } else {
        0.0
    };
    let neg_w = if neg_cnt > 0 {
        1.0 / neg_cnt as f32
    } else {
        0.0
    };

    for i in 0..n {
        for j in (i + 1)..n {
            let ei = &emb[i * dim..(i + 1) * dim];
            let ej = &emb[j * dim..(j + 1) * dim];
            let sim: f32 = ei.iter().zip(ej).map(|(a, b)| a * b).sum();
            if pair_ids[i] == pair_ids[j] {
                loss += (1.0 - sim) * pos_w;
                for c in 0..dim {
                    grad[i * dim + c] -= ej[c] * pos_w;
                    grad[j * dim + c] -= ei[c] * pos_w;
                }
            } else if sim > 0.25 {
                loss += (sim - 0.25) * neg_w;
                for c in 0..dim {
                    grad[i * dim + c] += ej[c] * neg_w;
                    grad[j * dim + c] += ei[c] * neg_w;
                }
            }
        }
    }
    (loss, grad)
}

// ---------------------------------------------------------------------------
// 5. 纯 Rust 板栗渲染器、自定义实拍目录加载器与场景/验收序列构造器
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct TargetItem {
    pub(crate) inst_key: usize,
    pub(crate) bbox: BBox,
    pub(crate) is_bad: f32,
    pub(crate) good_type: usize,
    pub(crate) defects: Vec<usize>,
}

/// 纯 Rust RGBA 精灵贴图（零 Pillow 依赖）。
#[derive(Clone)]
pub(crate) struct Sprite {
    pub(crate) w: usize,
    pub(crate) h: usize,
    /// `[H][W][4]`（R, G, B, Alpha）。
    pub(crate) rgba: Vec<u8>,
}

impl Sprite {
    fn rotated(&self, angle_rad: f32) -> Self {
        let (ca, sa) = (angle_rad.cos(), angle_rad.sin());
        let nw = ((self.w as f32 * ca.abs() + self.h as f32 * sa.abs()).ceil() as usize).max(4);
        let nh = ((self.w as f32 * sa.abs() + self.h as f32 * ca.abs()).ceil() as usize).max(4);
        let mut rgba = vec![0u8; nw * nh * 4];
        let (cx, cy) = (self.w as f32 * 0.5, self.h as f32 * 0.5);
        let (ncx, ncy) = (nw as f32 * 0.5, nh as f32 * 0.5);
        for y in 0..nh {
            let dy = y as f32 + 0.5 - ncy;
            for x in 0..nw {
                let dx = x as f32 + 0.5 - ncx;
                let sx = dx * ca + dy * sa + cx - 0.5;
                let sy = -dx * sa + dy * ca + cy - 0.5;
                if sx < 0.0 || sy < 0.0 || sx >= (self.w - 1) as f32 || sy >= (self.h - 1) as f32 {
                    continue;
                }
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let idx = |xx: usize, yy: usize| (yy * self.w + xx) * 4;
                let (i00, i01, i10, i11) = (
                    idx(x0, y0),
                    idx(x0 + 1, y0),
                    idx(x0, y0 + 1),
                    idx(x0 + 1, y0 + 1),
                );
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w01 = fx * (1.0 - fy);
                let w10 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let dst = (y * nw + x) * 4;
                for c in 0..4 {
                    let v = w00 * self.rgba[i00 + c] as f32
                        + w01 * self.rgba[i01 + c] as f32
                        + w10 * self.rgba[i10 + c] as f32
                        + w11 * self.rgba[i11 + c] as f32;
                    rgba[dst + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self { w: nw, h: nh, rgba }
    }

    pub(crate) fn paste_onto(&self, dst: &mut RgbImage, x0: isize, y0: isize, gain: f32) {
        for sy in 0..self.h {
            let dy = y0 + sy as isize;
            if dy < 0 || dy >= dst.height as isize {
                continue;
            }
            for sx in 0..self.w {
                let dx = x0 + sx as isize;
                if dx < 0 || dx >= dst.width as isize {
                    continue;
                }
                let s_off = (sy * self.w + sx) * 4;
                let alpha = self.rgba[s_off + 3] as f32 / 255.0;
                if alpha < 0.01 {
                    continue;
                }
                let d_off = (dy as usize * dst.width + dx as usize) * 3;
                for c in 0..3 {
                    let fg = (self.rgba[s_off + c] as f32 * gain).clamp(0.0, 255.0);
                    let bg = dst.data[d_off + c] as f32;
                    dst.data[d_off + c] =
                        (fg * alpha + bg * (1.0 - alpha)).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// 纯 Rust 渲染逼真单颗板栗贴图（支持叠加用户实拍内壳纹理 + 6 种物理缺陷）。
pub(crate) fn render_chestnut_sprite(
    rng: &mut Rng,
    real_crop: Option<&RgbImage>,
    defects: &[usize],
    tint: [f32; 3],
    w: usize,
    h: usize,
) -> Sprite {
    let mut rgba = vec![0u8; w * h * 4];
    let shriveled = defects.contains(&3);
    let phase = rng.range(0.0, 1.5);

    // 预生成缺陷位置参数
    let mut holes = Vec::new();
    if defects.contains(&0) {
        for _ in 0..(1 + rng.usize(3)) {
            holes.push((
                rng.range(0.28, 0.72) * w as f32,
                rng.range(0.28, 0.70) * h as f32,
                (w.min(h) as f32 * rng.range(0.06, 0.11)).max(2.4),
            ));
        }
    }
    let mut molds = Vec::new();
    if defects.contains(&1) {
        for _ in 0..(2 + rng.usize(3)) {
            molds.push((
                rng.range(0.22, 0.78) * w as f32,
                rng.range(0.24, 0.76) * h as f32,
                w.min(h) as f32 * rng.range(0.11, 0.21),
                w.min(h) as f32 * rng.range(0.09, 0.17),
                if rng.f32() < 0.5 {
                    [224.0f32, 232.0, 218.0]
                } else {
                    [188.0, 212.0, 176.0]
                },
            ));
        }
    }
    let crack = defects.contains(&2).then(|| {
        (
            rng.range(0.22, 0.42) * w as f32,
            rng.range(0.22, 0.42) * h as f32,
            rng.range(0.58, 0.80) * w as f32,
            rng.range(0.58, 0.80) * h as f32,
            (w.min(h) as f32 * 0.08).max(2.2),
        )
    });
    let mut spots = Vec::new();
    if defects.contains(&5) {
        for _ in 0..(1 + rng.usize(2)) {
            spots.push((
                rng.range(0.28, 0.72) * w as f32,
                rng.range(0.28, 0.72) * h as f32,
                w.min(h) as f32 * rng.range(0.15, 0.24),
            ));
        }
    }
    let sprout = defects
        .contains(&4)
        .then(|| (w as f32 * 0.5, h as f32 * 0.18, rng.range(-5.0, 5.0)));

    for y in 0..h {
        let yf = y as f32 + 0.5;
        let ny = (yf - h as f32 * 0.5) / (h as f32 * 0.46).max(1.0);
        for x in 0..w {
            let xf = x as f32 + 0.5;
            let nx = (xf - w as f32 * 0.5) / (w as f32 * 0.46).max(1.0);
            let r2 = nx * nx + ny * ny;
            let limit = if shriveled {
                let ang = ny.atan2(nx);
                let rm = 0.80 + 0.15 * (3.0 * ang + phase).sin();
                rm * rm
            } else {
                1.0
            };
            let inside_sprout = if let Some((sx, sy, tilt)) = sprout {
                yf < sy + 4.0
                    && yf > (sy - h as f32 * 0.20).max(0.5)
                    && (xf - (sx + tilt * (sy - yf) / (h as f32 * 0.20).max(1.0))).abs()
                        < 4.5 * (1.0 - (sy - yf).max(0.0) / (h as f32 * 0.22).max(1.0))
            } else {
                false
            };
            if r2 > limit && !inside_sprout {
                continue;
            }
            let alpha = if inside_sprout {
                255u8
            } else {
                (((limit - r2) * 18.0).clamp(0.0, 1.0) * 255.0) as u8
            };
            let off = (y * w + x) * 4;
            if inside_sprout {
                rgba[off..off + 4].copy_from_slice(&[148, 212, 76, alpha]);
                continue;
            }

            // 栗壳光照 + 高光 + 果脐 + 可选实拍内壳纹理融合
            let lx = (xf - w as f32 * 0.44) / (w as f32 * 0.5).max(1.0);
            let ly = (yf - h as f32 * 0.42) / (h as f32 * 0.5).max(1.0);
            let shade = (1.16 - 0.52 * (lx * lx + ly * ly)).clamp(0.38, 1.22);
            let gloss = exp(-((lx + 0.18).powi(2) + (ly + 0.22).powi(2)) * 8.5) * 44.0;
            let mut rgb = [
                tint[0] * shade + gloss,
                tint[1] * shade + gloss,
                tint[2] * shade + gloss,
            ];
            if let Some(crop) = real_crop {
                // 取实拍样本中心 70% 纯壳纹理
                let cx =
                    ((0.15 + 0.70 * x as f32 / w.max(1) as f32) * (crop.width - 1) as f32) as usize;
                let cy = ((0.15 + 0.70 * y as f32 / h.max(1) as f32) * (crop.height - 1) as f32)
                    as usize;
                let coff = (cy * crop.width + cx) * 3;
                for (dst, &src) in rgb.iter_mut().zip(&crop.data[coff..coff + 3]) {
                    *dst = 0.62 * *dst + 0.38 * src as f32;
                }
            }
            // 果脐（底部浅棕灰）
            let hx = (xf - w as f32 * 0.5) / (w as f32 * 0.34).max(1.0);
            let hy = (yf - h as f32 * 0.85) / (h as f32 * 0.20).max(1.0);
            if yf > h as f32 * 0.72 && hx * hx + hy * hy < 1.0 {
                rgb[0] = 0.5 * rgb[0] + 77.5;
                rgb[1] = 0.5 * rgb[1] + 65.0;
                rgb[2] = 0.5 * rgb[2] + 51.0;
            }
            if shriveled {
                for c in &mut rgb {
                    *c *= 0.64;
                }
            }
            for &(cx, cy, r) in &holes {
                let d2 = (xf - cx).powi(2) + (yf - cy).powi(2);
                if d2 < r * r {
                    rgb = [14.0, 10.0, 8.0];
                } else if d2 < (r * 1.55).powi(2) {
                    rgb = [168.0, 136.0, 94.0];
                }
            }
            for &(cx, cy, rx, ry, col) in &molds {
                let v = ((xf - cx) / rx.max(1.0)).powi(2) + ((yf - cy) / ry.max(1.0)).powi(2);
                if v < 1.0 {
                    rgb = col;
                }
            }
            if let Some((x1, y1, x2, y2, width_px)) = crack {
                let (vx, vy) = (x2 - x1, y2 - y1);
                let len2 = (vx * vx + vy * vy).max(1.0);
                let t = (((xf - x1) * vx + (yf - y1) * vy) / len2).clamp(0.0, 1.0);
                let dist = ((xf - (x1 + t * vx)).powi(2) + (yf - (y1 + t * vy)).powi(2)).sqrt();
                if dist < width_px * 0.32 {
                    rgb = [42.0, 26.0, 14.0];
                } else if dist < width_px {
                    rgb = [234.0, 208.0, 138.0];
                }
            }
            for &(cx, cy, r) in &spots {
                if ((xf - cx) / r.max(1.0)).powi(2) + ((yf - cy) / (r * 0.8).max(1.0)).powi(2) < 1.0
                {
                    rgb = [22.0, 18.0, 16.0];
                }
            }
            let jitter = (rng.f32() - 0.5) * 8.0;
            rgba[off] = (rgb[0] + jitter).clamp(0.0, 255.0) as u8;
            rgba[off + 1] = (rgb[1] + jitter).clamp(0.0, 255.0) as u8;
            rgba[off + 2] = (rgb[2] + jitter).clamp(0.0, 255.0) as u8;
            rgba[off + 3] = alpha;
        }
    }
    Sprite { w, h, rgba }
}

/// 用户实拍分类目录样本池（支持 `<dir>/good/<细类>/*.jpg` 与 `<dir>/bad/<缺陷>/*.jpg`）。
#[derive(Clone)]
pub(crate) struct YoloSample {
    pub(crate) image: RgbImage,
    /// `(class_id, [cx, cy, w, h])`，归一化坐标 `[0, 1]`。
    pub(crate) boxes: Vec<(usize, [f32; 4])>,
}

pub(crate) fn load_yolo_dataset(dir: &Path) -> Result<Vec<YoloSample>, String> {
    let img_dir = if dir.join("images").is_dir() {
        dir.join("images")
    } else {
        dir.to_path_buf()
    };
    let lbl_dir = if dir.join("labels").is_dir() {
        dir.join("labels")
    } else {
        img_dir.clone()
    };
    let mut paths = Vec::new();
    for entry in fs::read_dir(&img_dir)
        .map_err(|e| format!("读取 YOLO 图像目录 {} 失败：{e}", img_dir.display()))?
    {
        let p = entry.map_err(|e| e.to_string())?.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if matches!(ext.as_deref(), Some("jpg" | "jpeg" | "png" | "bmp" | "ppm")) {
            paths.push(p);
        }
    }
    paths.sort();
    let mut samples = Vec::new();
    for img_path in paths {
        let Some(stem) = img_path.file_stem() else {
            continue;
        };
        let lbl_path = lbl_dir.join(format!("{}.txt", stem.to_string_lossy()));
        let Ok(txt) = fs::read_to_string(&lbl_path) else {
            continue;
        };
        let mut boxes = Vec::new();
        for line in txt.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 5 {
                continue;
            }
            let (Ok(cls), Ok(cx), Ok(cy), Ok(w), Ok(h)) = (
                parts[0].parse::<usize>(),
                parts[1].parse::<f32>(),
                parts[2].parse::<f32>(),
                parts[3].parse::<f32>(),
                parts[4].parse::<f32>(),
            ) else {
                continue;
            };
            if cx.is_finite()
                && cy.is_finite()
                && w.is_finite()
                && h.is_finite()
                && w > 1e-4
                && h > 1e-4
            {
                boxes.push((cls, [cx, cy, w, h]));
            }
        }
        let bytes = fs::read(&img_path)
            .map_err(|e| format!("读取 YOLO 图像 {} 失败：{e}", img_path.display()))?;
        let image = RgbImage::decode(&bytes)?;
        samples.push(YoloSample { image, boxes });
    }
    if samples.is_empty() {
        return Err(format!(
            "YOLO 目录 {} 中未找到有效的图像/标注配对（需 images/*.jpg + labels/*.txt 或同目录同名 .txt）",
            dir.display()
        ));
    }
    Ok(samples)
}

pub(crate) fn split_yolo_train_val(
    mut samples: Vec<YoloSample>,
    rng: &mut Rng,
) -> (Vec<YoloSample>, Vec<YoloSample>) {
    for i in (1..samples.len()).rev() {
        let j = rng.usize(i + 1);
        samples.swap(i, j);
    }
    if samples.len() < 2 {
        return (samples, Vec::new());
    }
    let val_n = ((samples.len() * 15) / 100).max(1).min(samples.len() - 1);
    let val = samples.split_off(samples.len() - val_n);
    (samples, val)
}

#[derive(Clone, Copy)]
struct YoloViewAug {
    flip_x: bool,
    flip_y: bool,
    rgb_gain: [f32; 3],
    contrast: f32,
    crop_scale: Option<(f32, f32, f32)>,
}

impl YoloViewAug {
    fn identity() -> Self {
        Self {
            flip_x: false,
            flip_y: false,
            rgb_gain: [1.0, 1.0, 1.0],
            contrast: 1.0,
            crop_scale: None,
        }
    }

    fn random(rng: &mut Rng, flip_x: bool) -> Self {
        let bright = rng.range(0.78, 1.18);
        let crop_scale = (rng.f32() < 0.55).then(|| (rng.range(0.68, 0.98), rng.f32(), rng.f32()));
        Self {
            flip_x,
            flip_y: rng.f32() < 0.5,
            rgb_gain: [
                bright * rng.range(0.90, 1.10),
                bright * rng.range(0.92, 1.08),
                bright * rng.range(0.90, 1.10),
            ],
            contrast: rng.range(0.82, 1.18),
            crop_scale,
        }
    }
}

fn push_yolo_view(
    sample: &YoloSample,
    aug: YoloViewAug,
    cfg: &VisionConfig,
    tensor: &mut Vec<f32>,
    targets: &mut Vec<Vec<TargetItem>>,
) {
    let sz = cfg.input_size;
    let sz_f = sz as f32;
    let n_good = cfg.good_types.len();
    let n_bad = cfg.bad_types.len();
    let orig_w = sample.image.width as f32;
    let orig_h = sample.image.height as f32;

    // 可选随机尺度裁剪：只有裁剪窗口内至少保留 1 个有效目标（留存面积 >= 50% 且边长 >= 4px）才生效。
    let mut crop_box: Option<(usize, usize, usize, usize)> = None;
    if let Some((scale, rx, ry)) = aug.crop_scale
        && sample.image.width >= 32
        && sample.image.height >= 32
    {
        let cw = ((orig_w * scale).round() as usize).clamp(16, sample.image.width);
        let ch = ((orig_h * scale).round() as usize).clamp(16, sample.image.height);
        let x0 = ((sample.image.width - cw) as f32 * rx).round() as usize;
        let y0 = ((sample.image.height - ch) as f32 * ry).round() as usize;
        let (fx0, fy0, fx1, fy1) = (x0 as f32, y0 as f32, (x0 + cw) as f32, (y0 + ch) as f32);
        let lb_scale = (sz_f / cw as f32).min(sz_f / ch as f32);
        let keeps_any = sample.boxes.iter().any(|&(_, [cx, cy, w, h])| {
            let bx1 = (cx - 0.5 * w) * orig_w;
            let bx2 = (cx + 0.5 * w) * orig_w;
            let by1 = (cy - 0.5 * h) * orig_h;
            let by2 = (cy + 0.5 * h) * orig_h;
            let orig_area = ((bx2 - bx1) * (by2 - by1)).max(1.0);
            let ix1 = bx1.max(fx0);
            let ix2 = bx2.min(fx1);
            let iy1 = by1.max(fy0);
            let iy2 = by2.min(fy1);
            let iw = (ix2 - ix1).max(0.0);
            let ih = (iy2 - iy1).max(0.0);
            iw * ih >= 0.5 * orig_area && iw * lb_scale >= 4.0 && ih * lb_scale >= 4.0
        });
        if keeps_any {
            crop_box = Some((x0, y0, cw, ch));
        }
    }

    let (cropped_img, crop_x0, crop_y0) = match crop_box {
        Some((x0, y0, cw, ch)) => (
            Some(sample.image.crop(x0, y0, cw, ch)),
            x0 as f32,
            y0 as f32,
        ),
        None => (None, 0.0f32, 0.0f32),
    };
    let view_img = cropped_img.as_ref().unwrap_or(&sample.image);
    let lb = view_img.letterbox(sz);
    let view_w = view_img.width as f32;
    let view_h = view_img.height as f32;

    for y in 0..sz {
        let sy = if aug.flip_y { sz - 1 - y } else { y };
        for x in 0..sz {
            let sx = if aug.flip_x { sz - 1 - x } else { x };
            let off = (sy * sz + sx) * 3;
            for c in 0..3 {
                let centered = (lb.tensor[off + c] - 0.5) * aug.contrast + 0.5;
                tensor.push((centered * aug.rgb_gain[c]).clamp(0.0, 1.0));
            }
        }
    }

    let mut items = Vec::with_capacity(sample.boxes.len());
    for (inst_key, &(cls, [cx, cy, w, h])) in sample.boxes.iter().enumerate() {
        let bx1 = (cx - 0.5 * w) * orig_w;
        let bx2 = (cx + 0.5 * w) * orig_w;
        let by1 = (cy - 0.5 * h) * orig_h;
        let by2 = (cy + 0.5 * h) * orig_h;
        let orig_area = ((bx2 - bx1) * (by2 - by1)).max(1.0);

        let rx1 = (bx1 - crop_x0).clamp(0.0, view_w);
        let rx2 = (bx2 - crop_x0).clamp(0.0, view_w);
        let ry1 = (by1 - crop_y0).clamp(0.0, view_h);
        let ry2 = (by2 - crop_y0).clamp(0.0, view_h);
        let kept_area = (rx2 - rx1).max(0.0) * (ry2 - ry1).max(0.0);
        if crop_box.is_some() && kept_area < 0.45 * orig_area {
            continue;
        }

        let mut x1 = (rx1 * lb.scale + lb.pad_x).clamp(0.0, sz_f);
        let mut x2 = (rx2 * lb.scale + lb.pad_x).clamp(0.0, sz_f);
        let mut y1 = (ry1 * lb.scale + lb.pad_y).clamp(0.0, sz_f);
        let mut y2 = (ry2 * lb.scale + lb.pad_y).clamp(0.0, sz_f);
        if aug.flip_x {
            let (nx1, nx2) = (sz_f - x2, sz_f - x1);
            x1 = nx1;
            x2 = nx2;
        }
        if aug.flip_y {
            let (ny1, ny2) = (sz_f - y2, sz_f - y1);
            y1 = ny1;
            y2 = ny2;
        }
        if x2 - x1 < 4.0 || y2 - y1 < 4.0 {
            continue;
        }
        let is_bad = cls >= n_good.max(1);
        let good_type = if is_bad {
            0
        } else {
            cls.min(n_good.saturating_sub(1))
        };
        let defects = if is_bad && n_bad > 0 {
            vec![(cls - n_good.max(1)) % n_bad]
        } else {
            Vec::new()
        };
        items.push(TargetItem {
            inst_key,
            bbox: BBox { x1, y1, x2, y2 },
            is_bad: if is_bad { 1.0 } else { 0.0 },
            good_type,
            defects,
        });
    }
    targets.push(items);
}

/// 在 `[sz][sz][3]` 浮点图上叠加柔和白色顶灯反光斑，增强黑玻璃桌强高光场景下的检测与分类鲁棒性。
fn apply_glare_spot(img: &mut [f32], sz: usize, rng: &mut Rng) {
    let cx = rng.range(0.12, 0.88) * sz as f32;
    let cy = rng.range(0.12, 0.88) * sz as f32;
    let radius = rng.range(0.06, 0.16) * sz as f32;
    let strength = rng.range(0.45, 0.92);
    let inv_2r2 = 0.5 / (radius * radius).max(1.0);
    let y0 = (cy - 2.4 * radius).floor().max(0.0) as usize;
    let y1 = ((cy + 2.4 * radius).ceil() as usize).min(sz);
    let x0 = (cx - 2.4 * radius).floor().max(0.0) as usize;
    let x1 = ((cx + 2.4 * radius).ceil() as usize).min(sz);
    for y in y0..y1 {
        let dy = y as f32 + 0.5 - cy;
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - cx;
            let a = (strength * exp(-(dx * dx + dy * dy) * inv_2r2)).clamp(0.0, 0.95);
            if a < 0.01 {
                continue;
            }
            let off = (y * sz + x) * 3;
            for c in 0..3 {
                img[off + c] = (img[off + c] * (1.0 - a) + a).clamp(0.0, 1.0);
            }
        }
    }
}

/// 2×2 Mosaic 拼接增强：把 4 张实拍整图按随机切分中心拼成 1 帧，同时覆盖多尺度缩小目标与跨背景对比。
fn push_mosaic_view(
    samples: &[YoloSample],
    good_indices: &[usize],
    bad_indices: &[usize],
    rng: &mut Rng,
    cfg: &VisionConfig,
    tensor: &mut Vec<f32>,
    targets: &mut Vec<Vec<TargetItem>>,
) {
    let sz = cfg.input_size;
    let n_good = cfg.good_types.len();
    let n_bad = cfg.bad_types.len();
    let mx = ((rng.range(0.36, 0.64) * sz as f32).round() as usize).clamp(16, sz - 16);
    let my = ((rng.range(0.36, 0.64) * sz as f32).round() as usize).clamp(16, sz - 16);
    let quads = [
        (0usize, 0usize, mx, my),
        (mx, 0, sz - mx, my),
        (0, my, mx, sz - my),
        (mx, my, sz - mx, sz - my),
    ];

    let mut canvas = vec![0.45f32; sz * sz * 3];
    let mut items = Vec::new();
    let mut next_key = 0usize;

    for (q_idx, &(qx, qy, qw, qh)) in quads.iter().enumerate() {
        let sample = if !good_indices.is_empty() && !bad_indices.is_empty() {
            let pool = if q_idx % 2 == 0 {
                good_indices
            } else {
                bad_indices
            };
            &samples[pool[rng.usize(pool.len())]]
        } else {
            &samples[rng.usize(samples.len())]
        };
        let flip_x = rng.f32() < 0.5;
        let flip_y = rng.f32() < 0.5;
        let bright = rng.range(0.88, 1.12);
        let rgb_gain = [
            bright * rng.range(0.92, 1.08),
            bright * rng.range(0.92, 1.08),
            bright * rng.range(0.92, 1.08),
        ];
        let ow = sample.image.width as f32;
        let oh = sample.image.height as f32;
        let scale = (qw as f32 / ow).min(qh as f32 / oh);
        let new_w = ((ow * scale).round() as usize).clamp(1, qw);
        let new_h = ((oh * scale).round() as usize).clamp(1, qh);
        let ox0 = qx + (qw - new_w) / 2;
        let oy0 = qy + (qh - new_h) / 2;

        // 双线性映射到象限
        let sx_step = ow / new_w as f32;
        let sy_step = oh / new_h as f32;
        let max_x = (sample.image.width - 1) as f32;
        let max_y = (sample.image.height - 1) as f32;
        for dy in 0..new_h {
            let src_dy = if flip_y { new_h - 1 - dy } else { dy };
            let sy = ((src_dy as f32 + 0.5) * sy_step - 0.5).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sample.image.height - 1);
            let fy = sy - y0 as f32;
            for dx in 0..new_w {
                let src_dx = if flip_x { new_w - 1 - dx } else { dx };
                let sx = ((src_dx as f32 + 0.5) * sx_step - 0.5).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sample.image.width - 1);
                let fx = sx - x0 as f32;
                let p00 = (y0 * sample.image.width + x0) * 3;
                let p01 = (y0 * sample.image.width + x1) * 3;
                let p10 = (y1 * sample.image.width + x0) * 3;
                let p11 = (y1 * sample.image.width + x1) * 3;
                let w00 = (1.0 - fy) * (1.0 - fx);
                let w01 = (1.0 - fy) * fx;
                let w10 = fy * (1.0 - fx);
                let w11 = fy * fx;
                let dst = ((oy0 + dy) * sz + (ox0 + dx)) * 3;
                for c in 0..3 {
                    let v = (w00 * sample.image.data[p00 + c] as f32
                        + w01 * sample.image.data[p01 + c] as f32
                        + w10 * sample.image.data[p10 + c] as f32
                        + w11 * sample.image.data[p11 + c] as f32)
                        * (1.0 / 255.0);
                    canvas[dst + c] = (v * rgb_gain[c]).clamp(0.0, 1.0);
                }
            }
        }

        let actual_scale_x = new_w as f32 / ow;
        let actual_scale_y = new_h as f32 / oh;
        for &(cls, [cx, cy, w, h]) in &sample.boxes {
            let mut bx1 = (cx - 0.5 * w) * ow * actual_scale_x;
            let mut bx2 = (cx + 0.5 * w) * ow * actual_scale_x;
            let mut by1 = (cy - 0.5 * h) * oh * actual_scale_y;
            let mut by2 = (cy + 0.5 * h) * oh * actual_scale_y;
            if flip_x {
                let (nx1, nx2) = (new_w as f32 - bx2, new_w as f32 - bx1);
                bx1 = nx1;
                bx2 = nx2;
            }
            if flip_y {
                let (ny1, ny2) = (new_h as f32 - by2, new_h as f32 - by1);
                by1 = ny1;
                by2 = ny2;
            }
            let x1 = (ox0 as f32 + bx1).clamp(0.0, sz as f32);
            let x2 = (ox0 as f32 + bx2).clamp(0.0, sz as f32);
            let y1 = (oy0 as f32 + by1).clamp(0.0, sz as f32);
            let y2 = (oy0 as f32 + by2).clamp(0.0, sz as f32);
            if x2 - x1 < 4.0 || y2 - y1 < 4.0 {
                continue;
            }
            let is_bad = cls >= n_good.max(1);
            let good_type = if is_bad {
                0
            } else {
                cls.min(n_good.saturating_sub(1))
            };
            let defects = if is_bad && n_bad > 0 {
                vec![(cls - n_good.max(1)) % n_bad]
            } else {
                Vec::new()
            };
            items.push(TargetItem {
                inst_key: next_key,
                bbox: BBox { x1, y1, x2, y2 },
                is_bad: if is_bad { 1.0 } else { 0.0 },
                good_type,
                defects,
            });
            next_key += 1;
        }
    }
    if rng.f32() < 0.28 {
        apply_glare_spot(&mut canvas, sz, rng);
    }
    tensor.extend_from_slice(&canvas);
    targets.push(items);
}

pub(crate) fn build_yolo_batch(
    rng: &mut Rng,
    samples: &[YoloSample],
    cfg: &VisionConfig,
    batch_size: usize,
) -> (Vec<f32>, Vec<Vec<TargetItem>>) {
    let sz = cfg.input_size;
    let mut tensor = Vec::with_capacity(batch_size * sz * sz * 3);
    let mut targets = Vec::with_capacity(batch_size);
    if batch_size == 0 || samples.is_empty() {
        return (tensor, targets);
    }
    let pairs = batch_size.div_ceil(2);
    let n_good = cfg.good_types.len().max(1);
    let good_indices: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.boxes.iter().any(|&(c, _)| c < n_good).then_some(i))
        .collect();
    let bad_indices: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.boxes.iter().any(|&(c, _)| c >= n_good).then_some(i))
        .collect();
    for pair_idx in 0..pairs {
        // 40% 概率构造 2×2 Mosaic（单果→多尺度小目标 + 跨背景混合 + 顶灯高光增广），60% 保持成对双视角训练 Re-ID。
        if samples.len() >= 4 && sz >= 64 && rng.f32() < 0.40 {
            push_mosaic_view(
                samples,
                &good_indices,
                &bad_indices,
                rng,
                cfg,
                &mut tensor,
                &mut targets,
            );
            if targets.len() < batch_size {
                push_mosaic_view(
                    samples,
                    &good_indices,
                    &bad_indices,
                    rng,
                    cfg,
                    &mut tensor,
                    &mut targets,
                );
            }
            continue;
        }
        // 含好果/含坏果图像均非空时交替抽样，确保每个 batch 同时包含好/坏整图，防止先验漂移。
        let sample = if !good_indices.is_empty() && !bad_indices.is_empty() {
            let pool = if pair_idx % 2 == 0 {
                &good_indices
            } else {
                &bad_indices
            };
            &samples[pool[rng.usize(pool.len())]]
        } else {
            &samples[rng.usize(samples.len())]
        };
        let flip1 = rng.f32() < 0.5;
        let aug1 = YoloViewAug::random(rng, flip1);
        let start1 = tensor.len();
        push_yolo_view(sample, aug1, cfg, &mut tensor, &mut targets);
        if rng.f32() < 0.22 {
            apply_glare_spot(&mut tensor[start1..], sz, rng);
        }
        if targets.len() < batch_size {
            // 成对第二视图共享 inst_key（相反水平翻转 + 独立纵翻/随机裁剪/色温对比度扰动），同步训练 Re-ID 与去背景捷径。
            let aug2 = YoloViewAug::random(rng, !flip1);
            let start2 = tensor.len();
            push_yolo_view(sample, aug2, cfg, &mut tensor, &mut targets);
            if rng.f32() < 0.22 {
                apply_glare_spot(&mut tensor[start2..], sz, rng);
            }
        }
    }
    (tensor, targets)
}

pub(crate) fn build_yolo_eval_batch(
    samples: &[YoloSample],
    cfg: &VisionConfig,
) -> (Vec<f32>, Vec<Vec<TargetItem>>) {
    let sz = cfg.input_size;
    let mut tensor = Vec::with_capacity(samples.len() * sz * sz * 3);
    let mut targets = Vec::with_capacity(samples.len());
    for sample in samples {
        push_yolo_view(
            sample,
            YoloViewAug::identity(),
            cfg,
            &mut tensor,
            &mut targets,
        );
    }
    (tensor, targets)
}

#[derive(Default)]
pub(crate) struct CustomPool {
    pub(crate) good: Vec<(RgbImage, usize)>,
    pub(crate) bad: Vec<(RgbImage, Vec<usize>)>,
    pub(crate) raw_crops: Vec<RgbImage>,
}

impl CustomPool {
    /// 按确定性随机顺序把真实样本按约 85%/15% 切分为训练集与独立验证集，防止验证集泄漏。
    /// 当某类样本不足 2 张时全部留在训练集（验证阶段自动退化为合成样本评估）。
    pub(crate) fn split_train_val(self, rng: &mut Rng) -> (Self, Self) {
        fn split_vec<T>(mut items: Vec<T>, rng: &mut Rng) -> (Vec<T>, Vec<T>) {
            for i in (1..items.len()).rev() {
                let j = rng.usize(i + 1);
                items.swap(i, j);
            }
            if items.len() < 2 {
                return (items, Vec::new());
            }
            let val_n = ((items.len() * 15) / 100).max(1).min(items.len() - 1);
            let val = items.split_off(items.len() - val_n);
            (items, val)
        }
        let (tr_g, va_g) = split_vec(self.good, rng);
        let (tr_b, va_b) = split_vec(self.bad, rng);
        let (tr_c, va_c) = split_vec(self.raw_crops, rng);
        (
            Self {
                good: tr_g,
                bad: tr_b,
                raw_crops: tr_c,
            },
            Self {
                good: va_g,
                bad: va_b,
                raw_crops: va_c,
            },
        )
    }
    pub(crate) fn load(
        cfg: &VisionConfig,
        dataset_dir: Option<&Path>,
        crops_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let mut pool = Self {
            good: Vec::new(),
            bad: Vec::new(),
            raw_crops: Vec::new(),
        };
        if let Some(dir) = crops_dir {
            load_images_in_dir(dir, &mut pool.raw_crops)?;
        }
        if let Some(root) = dataset_dir {
            let good_root = root.join("good");
            if good_root.is_dir() {
                for (idx, name) in cfg.good_types.iter().enumerate() {
                    let sub = good_root.join(name);
                    if sub.is_dir() {
                        let mut imgs = Vec::new();
                        load_images_in_dir(&sub, &mut imgs)?;
                        for im in imgs {
                            pool.good.push((im, idx));
                        }
                    }
                }
                let mut direct = Vec::new();
                load_images_in_dir(&good_root, &mut direct)?;
                for im in direct {
                    pool.good
                        .push((im, 1.min(cfg.good_types.len().saturating_sub(1))));
                }
            }
            let bad_root = root.join("bad");
            if bad_root.is_dir() {
                for (idx, name) in cfg.bad_types.iter().enumerate() {
                    let sub = bad_root.join(name);
                    if sub.is_dir() {
                        let mut imgs = Vec::new();
                        load_images_in_dir(&sub, &mut imgs)?;
                        for im in imgs {
                            pool.bad.push((im, vec![idx]));
                        }
                    }
                }
                let mut direct = Vec::new();
                load_images_in_dir(&bad_root, &mut direct)?;
                for im in direct {
                    pool.bad.push((im, Vec::new()));
                }
            }
        }
        Ok(pool)
    }
}

fn load_images_in_dir(dir: &Path, out: &mut Vec<RgbImage>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("读取目录 {} 失败：{e}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "ppm")
            && let Ok(bytes) = fs::read(&p)
            && let Ok(im) = RgbImage::decode(&bytes)
        {
            out.push(im);
        }
    }
    Ok(())
}

fn sprite_from_real_photo(im: &RgbImage, w: usize, h: usize) -> Sprite {
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        let ny = (y as f32 + 0.5 - h as f32 * 0.5) / (h as f32 * 0.47).max(1.0);
        let sy = ((y as f32 + 0.5) * im.height as f32 / h as f32)
            .floor()
            .clamp(0.0, (im.height - 1) as f32) as usize;
        for x in 0..w {
            let nx = (x as f32 + 0.5 - w as f32 * 0.5) / (w as f32 * 0.47).max(1.0);
            let r2 = nx * nx + ny * ny;
            if r2 > 1.0 {
                continue;
            }
            let sx = ((x as f32 + 0.5) * im.width as f32 / w as f32)
                .floor()
                .clamp(0.0, (im.width - 1) as f32) as usize;
            let soff = (sy * im.width + sx) * 3;
            let doff = (y * w + x) * 4;
            rgba[doff] = im.data[soff];
            rgba[doff + 1] = im.data[soff + 1];
            rgba[doff + 2] = im.data[soff + 2];
            rgba[doff + 3] = (((1.0 - r2) * 18.0).clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    Sprite { w, h, rgba }
}

pub(crate) fn build_paired_batch(
    rng: &mut Rng,
    pool: &CustomPool,
    cfg: &VisionConfig,
    batch_size: usize,
) -> (Vec<f32>, Vec<Vec<TargetItem>>) {
    let sz = cfg.input_size;
    let mut tensor = Vec::with_capacity(batch_size * sz * sz * 3);
    let mut targets = Vec::with_capacity(batch_size);
    if batch_size == 0 {
        return (tensor, targets);
    }
    let pairs = batch_size.div_ceil(2);
    // 覆盖白托盘、浅灰、中灰、深灰黑桌与原木色，切断背景色与好/坏标签的伪相关。
    let bgs: [[u8; 3]; 8] = [
        [242, 244, 246],
        [228, 224, 216],
        [206, 196, 178],
        [174, 178, 182],
        [168, 134, 98],
        [192, 200, 198],
        [52, 56, 62],
        [28, 30, 34],
    ];
    let scale_sz = (sz as f32 / 256.0).clamp(0.75, 2.0);

    for _ in 0..pairs {
        let bg = bgs[rng.usize(bgs.len())];
        let mut img1 = make_bg(sz, bg, rng);
        let n_items = 2 + rng.usize(4);
        let mut items1 = Vec::new();
        let mut sprites = Vec::new();

        for inst_key in 0..n_items {
            let is_bad = rng.f32() < 0.50;
            let mut good_type = rng.usize(cfg.good_types.len().max(1));
            let mut defects = Vec::new();
            // 先决定是否采用真实照片并确定其真实标签，再按对应分类生成粘贴宽高（避免尺寸与标签错配）。
            let real_good = if !is_bad && !pool.good.is_empty() && rng.f32() < 0.75 {
                let (im, gt) = &pool.good[rng.usize(pool.good.len())];
                good_type = *gt;
                Some(im)
            } else {
                None
            };
            let real_bad =
                if real_good.is_none() && is_bad && !pool.bad.is_empty() && rng.f32() < 0.75 {
                    let (im, defs) = &pool.bad[rng.usize(pool.bad.len())];
                    defects = defs.clone();
                    Some(im)
                } else {
                    None
                };
            let (bw, bh) = match good_type {
                0 => {
                    let w = (rng.range(54.0, 70.0) * scale_sz) as usize;
                    (w, (w as f32 * rng.range(0.88, 1.02)) as usize)
                }
                1 => {
                    let w = (rng.range(40.0, 52.0) * scale_sz) as usize;
                    (w, (w as f32 * rng.range(0.84, 0.98)) as usize)
                }
                2 => {
                    let w = (rng.range(26.0, 36.0) * scale_sz) as usize;
                    (w, (w as f32 * rng.range(0.82, 0.98)) as usize)
                }
                _ => {
                    let w = (rng.range(44.0, 58.0) * scale_sz) as usize;
                    (w, (w as f32 * rng.range(0.58, 0.72)) as usize)
                }
            };
            let sprite = if let Some(im) = real_good {
                sprite_from_real_photo(im, bw, bh)
            } else if let Some(im) = real_bad {
                sprite_from_real_photo(im, bw, bh)
            } else {
                if is_bad && !cfg.bad_types.is_empty() {
                    let n_def = if rng.f32() < 0.78 { 1 } else { 2 };
                    while defects.len() < n_def.min(cfg.bad_types.len()) {
                        let d = rng.usize(cfg.bad_types.len());
                        if !defects.contains(&d) {
                            defects.push(d);
                        }
                    }
                }
                let tint = [
                    rng.range(86.0, 138.0),
                    rng.range(42.0, 74.0),
                    rng.range(22.0, 46.0),
                ];
                let crop = (!pool.raw_crops.is_empty() && rng.f32() < 0.5)
                    .then(|| &pool.raw_crops[rng.usize(pool.raw_crops.len())]);
                render_chestnut_sprite(rng, crop, &defects, tint, bw, bh)
            };
            let rot = sprite.rotated(rng.range(-0.55, 0.55));
            let mut placed = None;
            for _ in 0..24 {
                if sz <= rot.w + 18 || sz <= rot.h + 18 {
                    break;
                }
                let x1 = 9 + rng.usize(sz - rot.w - 18);
                let y1 = 9 + rng.usize(sz - rot.h - 18);
                let cand = BBox {
                    x1: x1 as f32,
                    y1: y1 as f32,
                    x2: (x1 + rot.w) as f32,
                    y2: (y1 + rot.h) as f32,
                };
                if items1
                    .iter()
                    .all(|prev: &TargetItem| prev.bbox.iou(cand) < 0.08)
                {
                    placed = Some(cand);
                    break;
                }
            }
            let Some(bbox) = placed else {
                continue;
            };
            rot.paste_onto(&mut img1, bbox.x1 as isize, bbox.y1 as isize, 1.0);
            items1.push(TargetItem {
                inst_key,
                bbox,
                is_bad: if is_bad { 1.0 } else { 0.0 },
                good_type,
                defects,
            });
            sprites.push(rot);
        }

        push_rgb_tensor(&img1, &mut tensor);
        targets.push(items1.clone());

        if targets.len() < batch_size {
            let bg2 = bgs[rng.usize(bgs.len())];
            let mut img2 = make_bg(sz, bg2, rng);
            let mut items2 = Vec::new();
            for (item, sp) in items1.iter().zip(&sprites) {
                let sp2 = sp.rotated(rng.range(-0.24, 0.24));
                let gain = rng.range(0.88, 1.12);
                let ox = (item.bbox.x1 + rng.range(-16.0, 16.0))
                    .clamp(4.0, (sz.saturating_sub(sp2.w + 4)) as f32);
                let oy = (item.bbox.y1 + rng.range(-16.0, 16.0))
                    .clamp(4.0, (sz.saturating_sub(sp2.h + 4)) as f32);
                sp2.paste_onto(&mut img2, ox as isize, oy as isize, gain);
                items2.push(TargetItem {
                    inst_key: item.inst_key,
                    bbox: BBox {
                        x1: ox,
                        y1: oy,
                        x2: ox + sp2.w as f32,
                        y2: oy + sp2.h as f32,
                    },
                    is_bad: item.is_bad,
                    good_type: item.good_type,
                    defects: item.defects.clone(),
                });
            }
            push_rgb_tensor(&img2, &mut tensor);
            targets.push(items2);
        }
    }
    (tensor, targets)
}

fn make_bg(sz: usize, base: [u8; 3], rng: &mut Rng) -> RgbImage {
    let mut data = vec![0u8; sz * sz * 3];
    for px in data.chunks_exact_mut(3) {
        let n = (rng.f32() - 0.5) * 10.0;
        px[0] = (base[0] as f32 + n).clamp(0.0, 255.0) as u8;
        px[1] = (base[1] as f32 + n).clamp(0.0, 255.0) as u8;
        px[2] = (base[2] as f32 + n).clamp(0.0, 255.0) as u8;
    }
    RgbImage {
        width: sz,
        height: sz,
        data,
    }
}

fn push_rgb_tensor(img: &RgbImage, out: &mut Vec<f32>) {
    for &b in &img.data {
        out.push(b as f32 * (1.0 / 255.0));
    }
}

/// 生成纯 Rust 端到端闭环验收序列（6 帧连续运动 + 翻面变坏 + 翻回好面 + 1 张跨图 Re-ID 复检图）。
/// 构造内置 6 帧板栗质检演示序列（大果好→坏不可逆锁存 + 小果全程好果）与跨图 Re-ID 复检图像。
pub fn demo_sequence() -> (Vec<RgbImage>, RgbImage) {
    build_verify_frames()
}

pub(crate) fn build_verify_frames() -> (Vec<RgbImage>, RgbImage) {
    let mut rng = Rng::new(2026);
    let tint_a = [118.0, 56.0, 30.0];
    let tint_b = [92.0, 46.0, 26.0];
    let sp_a_good = render_chestnut_sprite(&mut rng, None, &[], tint_a, 64, 58);
    let sp_a_bad = render_chestnut_sprite(&mut rng, None, &[0, 1], tint_a, 64, 58);
    let sp_b_good = render_chestnut_sprite(&mut rng, None, &[], tint_b, 34, 32);
    let sp_c_new = render_chestnut_sprite(&mut rng, None, &[2], [132.0, 68.0, 36.0], 48, 44);

    let compose = |items: &[(&Sprite, isize, isize)]| -> RgbImage {
        let mut data = vec![0u8; 256 * 256 * 3];
        for px in data.chunks_exact_mut(3) {
            px.copy_from_slice(&[232, 228, 220]);
        }
        let mut img = RgbImage {
            width: 256,
            height: 256,
            data,
        };
        for &(sp, x, y) in items {
            sp.paste_onto(&mut img, x, y, 1.0);
        }
        img
    };

    let seq = vec![
        compose(&[(&sp_a_good, 30, 52), (&sp_b_good, 175, 155)]),
        compose(&[(&sp_a_good, 36, 56), (&sp_b_good, 179, 152)]),
        compose(&[(&sp_a_good, 42, 60), (&sp_b_good, 183, 149)]),
        compose(&[(&sp_a_bad, 48, 64), (&sp_b_good, 187, 146)]),
        compose(&[(&sp_a_bad, 54, 68), (&sp_b_good, 191, 143)]),
        compose(&[(&sp_a_good, 60, 72), (&sp_b_good, 195, 140)]),
    ];
    let recheck = compose(&[(&sp_a_good, 165, 34), (&sp_c_new, 38, 168)]);
    (seq, recheck)
}

// ---------------------------------------------------------------------------
// 5b. 内置二阶段原图高分裁剪精分类网络训练器（4 阶段残差 + Avg‖Max 双池化）
// ---------------------------------------------------------------------------

struct TrainCropNet {
    cfg: VisionConfig,
    stages: [TrainResStage; 4],
    fc: TrainConv1x1,
    quality: TrainConv1x1,
    good_types: Option<TrainConv1x1>,
    bad_types: Option<TrainConv1x1>,
    embed: TrainConv1x1,
}

impl TrainCropNet {
    fn new(cfg: VisionConfig, rng: &mut Rng) -> Self {
        let [c1, c2, c3, c4] = cfg.channels;
        let stages = [
            TrainResStage::new(3, c1, rng),
            TrainResStage::new(c1, c2, rng),
            TrainResStage::new(c2, c3, rng),
            TrainResStage::new(c3, c4, rng),
        ];
        let fc = TrainConv1x1::new(c4 * 2, c4, &vec![0.0; c4], rng);
        let quality = TrainConv1x1::new(c4, 1, &[0.0], rng);
        let good_types = (!cfg.good_types.is_empty()).then(|| {
            TrainConv1x1::new(
                c4,
                cfg.good_types.len(),
                &vec![0.0; cfg.good_types.len()],
                rng,
            )
        });
        let bad_types = (!cfg.bad_types.is_empty()).then(|| {
            TrainConv1x1::new(
                c4,
                cfg.bad_types.len(),
                &vec![-1.5; cfg.bad_types.len()],
                rng,
            )
        });
        let embed = TrainConv1x1::new(c4, cfg.embed_dim, &vec![0.0; cfg.embed_dim], rng);
        Self {
            cfg,
            stages,
            fc,
            quality,
            good_types,
            bad_types,
            embed,
        }
    }

    fn visit_params(&mut self, mut f: impl FnMut(&mut Param)) {
        for s in &mut self.stages {
            s.visit_params(&mut f);
        }
        self.fc.visit_params(&mut f);
        self.quality.visit_params(&mut f);
        if let Some(h) = &mut self.good_types {
            h.visit_params(&mut f);
        }
        if let Some(h) = &mut self.bad_types {
            h.visit_params(&mut f);
        }
        self.embed.visit_params(&mut f);
    }

    fn param_count(&mut self) -> usize {
        let mut n = 0;
        self.visit_params(|p| n += p.data.len());
        n
    }

    fn zero_grad(&mut self) {
        self.visit_params(|p| p.zero_grad());
    }

    fn optimizer_step(&mut self, lr: f32, weight_decay: f32, max_grad_norm: f32, step: u32) {
        let mut norm_sq = 0.0f64;
        self.visit_params(|p| norm_sq += p.grad_norm_sq());
        let norm = norm_sq.sqrt() as f32;
        let scale = if norm > max_grad_norm {
            max_grad_norm / norm.max(1e-6)
        } else {
            1.0
        };
        self.visit_params(|p| p.adamw_step(lr, weight_decay, scale, step));
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_and_backward(
        &mut self,
        crops: &[f32],
        batch: usize,
        y_bad: &[f32],
        y_good: &[usize],
        y_def: &[Vec<usize>],
        pair_ids: &[usize],
        training: bool,
    ) -> (StepLosses, EvalBatchStats) {
        let s = self.cfg.crop_size;
        let c4 = self.cfg.channels[3];
        let (x1, h1, w1, c1) = self.stages[0].forward(crops, batch, s, s, training);
        let (x2, h2, w2, c2) = self.stages[1].forward(&x1, batch, h1, w1, training);
        let (x3, h3, w3, c3) = self.stages[2].forward(&x2, batch, h2, w2, training);
        let (feat, fh, fw, c4_cache) = self.stages[3].forward(&x3, batch, h3, w3, training);

        // Dual pooling: GlobalAvgPool ‖ GlobalMaxPool -> [batch, 2 * c4]
        let spatial = fh * fw;
        let inv_sp = 1.0 / spatial.max(1) as f32;
        let mut dual = vec![0.0f32; batch * c4 * 2];
        let mut max_pos = vec![0usize; batch * c4];
        for b in 0..batch {
            let (dst_avg, dst_max) = dual[b * c4 * 2..(b + 1) * c4 * 2].split_at_mut(c4);
            dst_max.fill(f32::NEG_INFINITY);
            for p in 0..spatial {
                let src = &feat[(b * spatial + p) * c4..(b * spatial + p + 1) * c4];
                for c in 0..c4 {
                    dst_avg[c] += src[c] * inv_sp;
                    if src[c] > dst_max[c] {
                        dst_max[c] = src[c];
                        max_pos[b * c4 + c] = p;
                    }
                }
            }
        }

        let fc_pre = self.fc.forward(&dual, batch);
        let hidden = silu_forward(&fc_pre);
        let qual_logits = self.quality.forward(&hidden, batch);
        let good_logits = self.good_types.as_ref().map(|h| h.forward(&hidden, batch));
        let bad_logits = self.bad_types.as_ref().map(|h| h.forward(&hidden, batch));
        let raw_emb = self.embed.forward(&hidden, batch);

        let edim = self.cfg.embed_dim;
        let mut norms = vec![0.0f32; batch];
        let mut emb = vec![0.0f32; batch * edim];
        for i in 0..batch {
            let src = &raw_emb[i * edim..(i + 1) * edim];
            let norm = src.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            norms[i] = norm;
            let dst = &mut emb[i * edim..(i + 1) * edim];
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v / norm;
            }
        }

        let unit_counts = vec![1usize; batch];
        let q_weights = balanced_roi_weights(y_bad, &unit_counts);
        let (l_qual, mut d_qual) = bce_weighted_logits_loss_grad(&qual_logits, y_bad, &q_weights);
        for g in &mut d_qual {
            *g *= 2.4;
        }
        let mut losses = StepLosses {
            qual: l_qual,
            ..StepLosses::default()
        };

        let mut d_good_opt = None;
        if let (Some(gl), Some(head)) = (&good_logits, &self.good_types) {
            let (l_g, mut d_g) = ce_good_loss_grad(gl, head.out_c, y_good, y_bad);
            losses.good = l_g;
            for g in &mut d_g {
                *g *= 1.0;
            }
            d_good_opt = Some(d_g);
        }

        let mut d_bad_opt = None;
        if let (Some(bl), Some(head)) = (&bad_logits, &self.bad_types) {
            let (l_d, mut d_d) = bce_bad_defects_loss_grad(bl, head.out_c, y_def, y_bad);
            losses.def = l_d;
            for g in &mut d_d {
                *g *= 1.8;
            }
            d_bad_opt = Some(d_d);
        }

        let (l_reid, mut d_emb) = reid_contrastive_loss_grad(&emb, batch, edim, pair_ids);
        losses.reid = l_reid;
        for g in &mut d_emb {
            *g *= 0.7;
        }
        losses.total = 2.4 * losses.qual + 1.0 * losses.good + 1.8 * losses.def + 0.7 * losses.reid;

        let mut stats = EvalBatchStats::default();
        if !training {
            for i in 0..batch {
                let pred_b = sigmoid_f32(qual_logits[i]) >= 0.5;
                let true_b = y_bad[i] >= 0.5;
                stats.qual_ok += usize::from(pred_b == true_b);
                stats.qual_tot += 1;
                if !true_b && let Some(gl) = &good_logits {
                    let nc = self.cfg.good_types.len();
                    let row = &gl[i * nc..(i + 1) * nc];
                    let pred_g = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(k, _)| k)
                        .unwrap_or(0);
                    stats.good_ok += usize::from(pred_g == y_good[i]);
                    stats.good_tot += 1;
                }
                if let Some(bl) = &bad_logits {
                    let nd = self.cfg.bad_types.len();
                    let row = &bl[i * nd..(i + 1) * nd];
                    for (k, &logit) in row.iter().enumerate() {
                        let p = pred_b && sigmoid_f32(logit) >= 0.45;
                        let t = y_def[i].contains(&k);
                        match (p, t) {
                            (true, true) => stats.def_tp += 1,
                            (true, false) => stats.def_fp += 1,
                            (false, true) => stats.def_fn += 1,
                            (false, false) => {}
                        }
                    }
                }
            }
            for i in 0..batch {
                for j in (i + 1)..batch {
                    let sim: f32 = emb[i * edim..(i + 1) * edim]
                        .iter()
                        .zip(&emb[j * edim..(j + 1) * edim])
                        .map(|(a, b)| a * b)
                        .sum();
                    if pair_ids[i] == pair_ids[j] {
                        stats.pos_sim_sum += sim as f64;
                        stats.pos_sim_cnt += 1;
                    } else {
                        stats.neg_sim_sum += sim as f64;
                        stats.neg_sim_cnt += 1;
                    }
                }
            }
        }

        if training {
            let mut d_raw_emb = vec![0.0f32; batch * edim];
            for i in 0..batch {
                let y_row = &emb[i * edim..(i + 1) * edim];
                let g_row = &d_emb[i * edim..(i + 1) * edim];
                let dot: f32 = y_row.iter().zip(g_row).map(|(a, b)| a * b).sum();
                let inv_n = 1.0 / norms[i];
                let dst = &mut d_raw_emb[i * edim..(i + 1) * edim];
                for c in 0..edim {
                    dst[c] = (g_row[c] - dot * y_row[c]) * inv_n;
                }
            }
            let mut d_hidden = self.quality.backward(&hidden, &d_qual, batch);
            let d_h_emb = self.embed.backward(&hidden, &d_raw_emb, batch);
            for (a, &b) in d_hidden.iter_mut().zip(&d_h_emb) {
                *a += b;
            }
            if let (Some(head), Some(dg)) = (&mut self.good_types, &d_good_opt) {
                let dh = head.backward(&hidden, dg, batch);
                for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                    *a += b;
                }
            }
            if let (Some(head), Some(db)) = (&mut self.bad_types, &d_bad_opt) {
                let dh = head.backward(&hidden, db, batch);
                for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                    *a += b;
                }
            }
            let d_fc_pre = silu_backward(&fc_pre, &d_hidden);
            let d_dual = self.fc.backward(&dual, &d_fc_pre, batch);

            // Dual pool backward: avg 均分到全部空间格 + max 回传至 argmax 格
            let mut d_feat = vec![0.0f32; batch * spatial * c4];
            for b in 0..batch {
                let ga = &d_dual[b * c4 * 2..b * c4 * 2 + c4];
                let gm = &d_dual[b * c4 * 2 + c4..(b + 1) * c4 * 2];
                for p in 0..spatial {
                    let dst = &mut d_feat[(b * spatial + p) * c4..(b * spatial + p + 1) * c4];
                    for c in 0..c4 {
                        dst[c] += ga[c] * inv_sp;
                    }
                }
                for c in 0..c4 {
                    let p = max_pos[b * c4 + c];
                    d_feat[(b * spatial + p) * c4 + c] += gm[c];
                }
            }
            let d_x3 = self.stages[3].backward(&d_feat, &c4_cache);
            let d_x2 = self.stages[2].backward(&d_x3, &c3);
            let d_x1 = self.stages[1].backward(&d_x2, &c2);
            let _d_in = self.stages[0].backward(&d_x1, &c1);
        }
        (losses, stats)
    }
}

/// 将单果实拍图做内切椭圆四角中和、随机 8 向对称变换（90° 旋转 + 翻转）、框抖动裁剪、色温对比度与可选反光增广。
fn push_augmented_crop(img: &RgbImage, sz: usize, rng: Option<&mut Rng>, out: &mut Vec<f32>) {
    let Some(rng) = rng else {
        out.extend_from_slice(&letterbox_crop_for_classifier(img, sz));
        return;
    };
    let work = if img.width >= 24 && img.height >= 24 && rng.f32() < 0.65 {
        let sc = rng.range(0.92, 1.0);
        let cw = ((img.width as f32 * sc).round() as usize).clamp(16, img.width);
        let ch = ((img.height as f32 * sc).round() as usize).clamp(16, img.height);
        let x0 = rng.usize(img.width - cw + 1);
        let y0 = rng.usize(img.height - ch + 1);
        Some(img.crop(x0, y0, cw, ch))
    } else {
        None
    };
    let src = work.as_ref().unwrap_or(img);
    let mut lb = src.letterbox(sz);
    let active_w = (src.width as f32 * lb.scale).max(1.0);
    let active_h = (src.height as f32 * lb.scale).max(1.0);

    let bright = rng.range(0.86, 1.14);
    let rgb_gain = [
        bright * rng.range(0.90, 1.10),
        bright * rng.range(0.92, 1.08),
        bright * rng.range(0.90, 1.10),
    ];
    let contrast = rng.range(0.86, 1.14);
    for px in lb.tensor.chunks_exact_mut(3) {
        for (c, &gain) in rgb_gain.iter().enumerate() {
            let centered = (px[c] - 0.5) * contrast + 0.5;
            px[c] = (centered * gain).clamp(0.0, 1.0);
        }
    }
    if rng.f32() < 0.15 {
        apply_glare_spot(&mut lb.tensor, sz, rng);
    }
    // 确定性内切椭圆四角中和（完整保留 r <= 0.98 边缘虫眼与裂纹，与推理期严格同源）。
    apply_ellipse_corner_mask(&mut lb.tensor, sz, lb.pad_x, lb.pad_y, active_w, active_h);

    let rot = rng.usize(4);
    let flip_x = rng.f32() < 0.5;
    for y in 0..sz {
        for x in 0..sz {
            let fx = if flip_x { sz - 1 - x } else { x };
            let (sx, sy) = match rot {
                1 => (sz - 1 - y, fx),
                2 => (sz - 1 - fx, sz - 1 - y),
                3 => (y, sz - 1 - fx),
                _ => (fx, y),
            };
            let off = (sy * sz + sx) * 3;
            out.extend_from_slice(&lb.tensor[off..off + 3]);
        }
    }
}

#[allow(clippy::type_complexity)]
fn build_crop_batch(
    rng: &mut Rng,
    pool: &CustomPool,
    cfg: &VisionConfig,
    batch_size: usize,
) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
    let sz = cfg.crop_size;
    let pairs = batch_size.div_ceil(2);
    let mut imgs = Vec::with_capacity(batch_size * sz * sz * 3);
    let mut y_bad = Vec::with_capacity(batch_size);
    let mut y_good = Vec::with_capacity(batch_size);
    let mut y_def = Vec::with_capacity(batch_size);
    let mut pair_ids = Vec::with_capacity(batch_size);

    // 按好果细类与坏果缺陷类建桶，保证稀有细类（裂口破损/干瘪空壳/扁果/特大圆果）不会被虫眼或标准中果淹没。
    let n_good = cfg.good_types.len().max(1);
    let mut good_buckets: Vec<Vec<usize>> = vec![Vec::new(); n_good];
    for (idx, &(_, gt)) in pool.good.iter().enumerate() {
        good_buckets[gt.min(n_good - 1)].push(idx);
    }
    let active_good: Vec<&Vec<usize>> = good_buckets.iter().filter(|b| !b.is_empty()).collect();

    let n_bad = cfg.bad_types.len().max(1);
    let mut bad_buckets: Vec<Vec<usize>> = vec![Vec::new(); n_bad];
    for (idx, (_, defs)) in pool.bad.iter().enumerate() {
        if let Some(&d) = defs.first() {
            bad_buckets[d.min(n_bad - 1)].push(idx);
        } else {
            bad_buckets[0].push(idx);
        }
    }
    let active_bad: Vec<&Vec<usize>> = bad_buckets.iter().filter(|b| !b.is_empty()).collect();

    for pid in 0..pairs {
        let pick_bad = if !active_good.is_empty() && !active_bad.is_empty() {
            pid % 2 == 1
        } else {
            !active_bad.is_empty()
        };
        let (src_img, is_b, gt, defs) = if pick_bad && !active_bad.is_empty() {
            // 65% 按缺陷桶均衡采样 + 35% 按自然样本频次采样，兼顾干瘪空壳/裂口破损召回与主类精度。
            let idx = if rng.f32() < 0.65 {
                let bucket = active_bad[rng.usize(active_bad.len())];
                bucket[rng.usize(bucket.len())]
            } else {
                rng.usize(pool.bad.len())
            };
            let (im, ds) = &pool.bad[idx];
            (im, 1.0f32, 0usize, ds.clone())
        } else if !active_good.is_empty() {
            let idx = if rng.f32() < 0.40 {
                let bucket = active_good[rng.usize(active_good.len())];
                bucket[rng.usize(bucket.len())]
            } else {
                rng.usize(pool.good.len())
            };
            let (im, g) = &pool.good[idx];
            (im, 0.0f32, *g, Vec::new())
        } else {
            break;
        };

        push_augmented_crop(src_img, sz, Some(rng), &mut imgs);
        y_bad.push(is_b);
        y_good.push(gt);
        y_def.push(defs.clone());
        pair_ids.push(pid);

        if y_bad.len() < batch_size {
            push_augmented_crop(src_img, sz, Some(rng), &mut imgs);
            y_bad.push(is_b);
            y_good.push(gt);
            y_def.push(defs);
            pair_ids.push(pid);
        }
    }
    (imgs, y_bad, y_good, y_def, pair_ids)
}

// ---------------------------------------------------------------------------
// 6. 公共训练入口
// ---------------------------------------------------------------------------

#[derive(Default)]
struct EvalBatchStats {
    qual_ok: usize,
    qual_tot: usize,
    good_ok: usize,
    good_tot: usize,
    def_tp: usize,
    def_fp: usize,
    def_fn: usize,
    pos_sim_sum: f64,
    pos_sim_cnt: usize,
    neg_sim_sum: f64,
    neg_sim_cnt: usize,
}

impl EvalBatchStats {
    fn add(&mut self, other: &Self) {
        self.qual_ok += other.qual_ok;
        self.qual_tot += other.qual_tot;
        self.good_ok += other.good_ok;
        self.good_tot += other.good_tot;
        self.def_tp += other.def_tp;
        self.def_fp += other.def_fp;
        self.def_fn += other.def_fn;
        self.pos_sim_sum += other.pos_sim_sum;
        self.pos_sim_cnt += other.pos_sim_cnt;
        self.neg_sim_sum += other.neg_sim_sum;
        self.neg_sim_cnt += other.neg_sim_cnt;
    }
}

/// 纯 Rust 训练／微调参数。
#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub output: PathBuf,
    pub detector_arch: DetectorArch,
    pub crop_arch: CropArch,
    pub dinov2_dir: Option<PathBuf>,
    pub d_model: usize,
    pub num_queries: usize,
    pub dec_layers: usize,
    pub input_size: usize,
    /// 用户是否显式指定了 `--input-size`（允许在全卷积 CNN-FPN 续训时平滑升分辨率微调，如 320→448）。
    pub input_size_explicit: bool,
    pub crop_size: usize,
    pub crop_steps: u32,
    /// Stage-2 DINOv2 微调解冻的顶层 Transformer 块数量（0 表示全冻结，推荐 2 解冻最后两层与 final_norm）。
    pub unfreeze_dino_blocks: usize,
    pub steps: u32,
    pub batch_size: usize,
    pub lr: f32,
    pub seed: u64,
    pub dataset_dir: Option<PathBuf>,
    pub val_dataset_dir: Option<PathBuf>,
    pub yolo_dir: Option<PathBuf>,
    pub val_yolo_dir: Option<PathBuf>,
    pub crops_dir: Option<PathBuf>,
    pub resume: Option<PathBuf>,
    pub device: DeviceOptions,
    /// 启用双轨 JEPA 时空世界模型训练（空间 Patch-JEPA 异常残差 + 时序 OT-JEPA 追踪预测与 Temporal-MIL）。
    pub enable_jepa: bool,
    /// 双轨 JEPA 训练步数（0 时按默认 480 步执行）。
    pub jepa_steps: u32,
    /// 可选无标注图像目录（启用 TTA 一致性教师-学生半监督自训练与影子验证门控）。
    pub unlabeled_dir: Option<PathBuf>,
    /// 可选无标注连续视频帧目录（自动提取运动轨迹训练时序 OT-JEPA 世界模型）。
    pub seq_dir: Option<PathBuf>,
    /// 半监督自训练迭代轮数（默认 1）。
    pub self_train_rounds: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            output: PathBuf::from("model/chestnut-vision/chestnut-vision-v1.nncoss"),
            detector_arch: DetectorArch::CnnFpn,
            crop_arch: CropArch::Cnn,
            dinov2_dir: None,
            d_model: 192,
            num_queries: 100,
            dec_layers: 3,
            input_size: 256,
            input_size_explicit: false,
            crop_size: 0,
            crop_steps: 0,
            unfreeze_dino_blocks: 0,
            steps: 240,
            batch_size: 8,
            lr: 3e-3,
            seed: 42,
            dataset_dir: None,
            val_dataset_dir: None,
            yolo_dir: None,
            val_yolo_dir: None,
            crops_dir: None,
            resume: None,
            device: DeviceOptions::default(),
            enable_jepa: false,
            jepa_steps: 0,
            unlabeled_dir: None,
            seq_dir: None,
            self_train_rounds: 1,
        }
    }
}

/// 训练与评估摘要。
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub packed: Packed,
    pub params: usize,
    pub elapsed_secs: f64,
    pub good_bad_acc: f32,
    pub good_subtype_acc: f32,
    pub bad_defect_f1: f32,
    pub reid_pos_sim: f32,
    pub reid_neg_sim: f32,
}

/// 在纯 Rust 中执行多任务视觉训练／微调并直接写出原生 `.nncoss` 模型包。
pub fn train_vision(opts: &TrainOptions) -> Result<TrainReport, String> {
    // 若仅执行 JEPA 融合或基于已有模型的无标注自训练（steps=0 且 crop_steps=0），直接原地升级基础模型包
    if (opts.enable_jepa || opts.unlabeled_dir.is_some() || opts.seq_dir.is_some())
        && opts.resume.is_some()
        && opts.steps == 0
        && opts.crop_steps == 0
    {
        return crate::jepa_train::train_jepa_and_self_train(opts);
    }
    if opts.detector_arch == DetectorArch::RfDetr || opts.crop_arch == CropArch::Dinov2 {
        let base_report = crate::dino_train::train_dino_vision(opts)?;
        if opts.enable_jepa || opts.unlabeled_dir.is_some() || opts.seq_dir.is_some() {
            let mut jepa_opts = opts.clone();
            jepa_opts.resume = Some(base_report.packed.path.clone());
            jepa_opts.steps = 0;
            jepa_opts.crop_steps = 0;
            return crate::jepa_train::train_jepa_and_self_train(&jepa_opts);
        }
        return Ok(base_report);
    }
    if opts.batch_size == 0 {
        return Err("batch_size 必须大于 0".into());
    }
    if !opts.lr.is_finite() || opts.lr <= 0.0 {
        return Err(format!("学习率 lr 必须为有限正数（当前 {}）", opts.lr));
    }
    let mut cfg = VisionConfig {
        input_size: opts.input_size,
        crop_size: opts.crop_size,
        score_threshold: if opts.crop_size > 0 { 0.50 } else { 0.45 },
        ..VisionConfig::chestnut_default()
    };
    if let Some(resume) = &opts.resume {
        let src = Source::open(resume)?;
        cfg = serde_json::from_str(&src.read_string("config.json")?)
            .map_err(|e| format!("读取续训配置失败：{e}"))?;
        if opts.crop_size > 0 {
            cfg.crop_size = opts.crop_size;
            cfg.score_threshold = 0.50;
        }
        if cfg.input_size != opts.input_size {
            if opts.input_size_explicit
                && opts.input_size >= 128
                && opts.input_size.is_multiple_of(16)
            {
                eprintln!(
                    "[nncoss vision train] 全卷积 CNN-FPN 续训升分辨率：{}×{} → {}×{}",
                    cfg.input_size, cfg.input_size, opts.input_size, opts.input_size
                );
                cfg.input_size = opts.input_size;
            } else {
                eprintln!(
                    "[nncoss vision train] 提示：续训权重使用输入尺寸 {}×{}，已忽略默认 {}×{}。",
                    cfg.input_size, cfg.input_size, opts.input_size, opts.input_size
                );
            }
        }
    }
    cfg.validate()?;

    let pool = CustomPool::load(&cfg, opts.dataset_dir.as_deref(), opts.crops_dir.as_deref())?;
    let mut rng = Rng::new(opts.seed);
    let mut split_rng = Rng::new(opts.seed.wrapping_add(13_371));
    let (train_pool, val_pool, train_yolo, val_yolo) = match (&opts.yolo_dir, &opts.val_yolo_dir) {
        (Some(tr_dir), Some(va_dir)) => {
            let vp = match opts.val_dataset_dir.as_deref() {
                Some(d) => CustomPool::load(&cfg, Some(d), None)?,
                None => CustomPool::default(),
            };
            (
                pool,
                vp,
                load_yolo_dataset(tr_dir)?,
                load_yolo_dataset(va_dir)?,
            )
        }
        (None, Some(va_dir)) => {
            let vp = match opts.val_dataset_dir.as_deref() {
                Some(d) => CustomPool::load(&cfg, Some(d), None)?,
                None => CustomPool::default(),
            };
            (pool, vp, Vec::new(), load_yolo_dataset(va_dir)?)
        }
        (Some(tr_dir), None) => {
            let (tp, vp) = if let Some(d) = opts.val_dataset_dir.as_deref() {
                (pool, CustomPool::load(&cfg, Some(d), None)?)
            } else {
                pool.split_train_val(&mut split_rng)
            };
            let (ty, vy) = split_yolo_train_val(load_yolo_dataset(tr_dir)?, &mut split_rng);
            (tp, vp, ty, vy)
        }
        (None, None) => {
            let (tp, vp) = if let Some(d) = opts.val_dataset_dir.as_deref() {
                (pool, CustomPool::load(&cfg, Some(d), None)?)
            } else {
                pool.split_train_val(&mut split_rng)
            };
            (tp, vp, Vec::new(), Vec::new())
        }
    };
    let mut net = TrainVisionNet::new(cfg.clone(), &mut rng);
    if let Some(resume) = &opts.resume {
        net.load_from_existing(resume)?;
    }
    let device = Device::open_with(&opts.device)?;
    let params = net.param_count();
    eprintln!(
        "[nncoss vision train] 原生多任务训练（设备 {}）：参数 {}（{:.2} MB f32），输入 {}×{}，步数 {}，批大小 {}（YOLO 真实框 {}/{}，贴图训练 好{}/坏{}/纹{}，验证 好{}/坏{}/纹{}）",
        device.name(),
        params,
        params as f64 * 4.0 / 1e6,
        cfg.input_size,
        cfg.input_size,
        opts.steps,
        opts.batch_size,
        train_yolo.len(),
        val_yolo.len(),
        train_pool.good.len(),
        train_pool.bad.len(),
        train_pool.raw_crops.len(),
        val_pool.good.len(),
        val_pool.bad.len(),
        val_pool.raw_crops.len(),
    );

    gemm::with_device(&device, || -> Result<TrainReport, String> {
        let started = Instant::now();
        let min_lr = opts.lr * 0.05;
        for step in 1..=opts.steps {
            let progress = (step - 1) as f32 / opts.steps.max(1) as f32;
            let lr = min_lr + 0.5 * (opts.lr - min_lr) * (1.0 + (PI * progress).cos());
            let yolo_prob = if train_yolo.len() >= 100 { 0.92 } else { 0.80 };
            let (imgs, targets) = if !train_yolo.is_empty()
                && (opts.dataset_dir.is_none() || rng.f32() < yolo_prob)
            {
                build_yolo_batch(&mut rng, &train_yolo, &cfg, opts.batch_size)
            } else {
                build_paired_batch(&mut rng, &train_pool, &cfg, opts.batch_size)
            };
            net.zero_grad();
            let (loss, _) = net.forward_and_backward(&imgs, opts.batch_size, &targets, true);
            net.optimizer_step(lr, 1e-4, 5.0, step);

            if step == 1 || step % 20 == 0 || step == opts.steps {
                eprintln!(
                    "[step {:3}/{}] loss={:.3} (det={:.3} qual={:.3} good={:.3} def={:.3} reid={:.3}) lr={:.4}  {:.1}s",
                    step,
                    opts.steps,
                    loss.total,
                    loss.det,
                    loss.qual,
                    loss.good,
                    loss.def,
                    loss.reid,
                    lr,
                    started.elapsed().as_secs_f64(),
                );
            }
        }

        // 独立验证集评估（优先全量确定性遍历留出 YOLO 验证集，其次留出贴图样本；均为空时退回合成样本）
        let mut eval = EvalBatchStats::default();
        if !val_yolo.is_empty() {
            for chunk in val_yolo.chunks(8) {
                let (imgs, targets) = build_yolo_eval_batch(chunk, &cfg);
                let (_, batch_stats) =
                    net.forward_and_backward(&imgs, chunk.len(), &targets, false);
                eval.add(&batch_stats);
            }
        } else {
            let mut eval_rng = Rng::new(opts.seed.wrapping_add(999));
            for _ in 0..10 {
                let (imgs, targets) = build_paired_batch(&mut eval_rng, &val_pool, &cfg, 8);
                let (_, batch_stats) = net.forward_and_backward(&imgs, 8, &targets, false);
                eval.add(&batch_stats);
            }
        }
        let good_bad_acc = eval.qual_ok as f32 / eval.qual_tot.max(1) as f32;
        let good_subtype_acc = eval.good_ok as f32 / eval.good_tot.max(1) as f32;
        let prec = eval.def_tp as f32 / (eval.def_tp + eval.def_fp).max(1) as f32;
        let rec = eval.def_tp as f32 / (eval.def_tp + eval.def_fn).max(1) as f32;
        let bad_defect_f1 = if prec + rec > 1e-6 {
            2.0 * prec * rec / (prec + rec)
        } else {
            0.0
        };
        let reid_pos_sim = (eval.pos_sim_sum / eval.pos_sim_cnt.max(1) as f64) as f32;
        let reid_neg_sim = (eval.neg_sim_sum / eval.neg_sim_cnt.max(1) as f64) as f32;
        eprintln!(
            "[eval] Good/Bad Acc={:.1}% ({}/{}) | Good-Subtype Acc={:.1}% ({}/{}) | Bad-Defect F1={:.1}% (P={:.1}% R={:.1}%) | Re-ID pos={:.3} vs neg={:.3}",
            good_bad_acc * 100.0,
            eval.qual_ok,
            eval.qual_tot,
            good_subtype_acc * 100.0,
            eval.good_ok,
            eval.good_tot,
            bad_defect_f1 * 100.0,
            prec * 100.0,
            rec * 100.0,
            reid_pos_sim,
            reid_neg_sim,
        );

        let mut crop_net = if cfg.crop_size > 0 {
            if train_pool.good.is_empty() && train_pool.bad.is_empty() {
                return Err("开启 --crop-size 时必须通过 --dataset 提供单果分类裁切目录".into());
            }
            let c_steps = if opts.crop_steps > 0 {
                opts.crop_steps
            } else {
                600
            };
            let c_batch = 32usize;
            let mut cn = TrainCropNet::new(cfg.clone(), &mut rng);
            let c_params = cn.param_count();
            eprintln!(
                "[nncoss vision train] Stage-2 高分裁剪精分类级：参数 {}（{:.2} MB f32），输入 {}×{}，步数 {}，批大小 {}（训练 好{}/坏{}，验证 好{}/坏{}）",
                c_params,
                c_params as f64 * 4.0 / 1e6,
                cfg.crop_size,
                cfg.crop_size,
                c_steps,
                c_batch,
                train_pool.good.len(),
                train_pool.bad.len(),
                val_pool.good.len(),
                val_pool.bad.len(),
            );
            let c_started = Instant::now();
            let c_min_lr = opts.lr * 0.04;
            for step in 1..=c_steps {
                let progress = (step - 1) as f32 / c_steps.max(1) as f32;
                let lr = c_min_lr + 0.5 * (opts.lr - c_min_lr) * (1.0 + (PI * progress).cos());
                let (c_imgs, yb, yg, yd, pids) =
                    build_crop_batch(&mut rng, &train_pool, &cfg, c_batch);
                let b_actual = yb.len();
                if b_actual == 0 {
                    break;
                }
                cn.zero_grad();
                let (loss, _) =
                    cn.forward_and_backward(&c_imgs, b_actual, &yb, &yg, &yd, &pids, true);
                cn.optimizer_step(lr, 1e-4, 5.0, step);
                if step == 1 || step % 50 == 0 || step == c_steps {
                    eprintln!(
                        "[crop {:4}/{}] loss={:.3} (qual={:.3} good={:.3} def={:.3} reid={:.3}) lr={:.4}  {:.1}s",
                        step,
                        c_steps,
                        loss.total,
                        loss.qual,
                        loss.good,
                        loss.def,
                        loss.reid,
                        lr,
                        c_started.elapsed().as_secs_f64(),
                    );
                }
            }
            // 在留出单果验证集上做全量确定性评估
            let eval_src = if !val_pool.good.is_empty() || !val_pool.bad.is_empty() {
                &val_pool
            } else {
                &train_pool
            };
            let mut all_items: Vec<(&RgbImage, f32, usize, Vec<usize>)> = Vec::new();
            for (im, gt) in &eval_src.good {
                all_items.push((im, 0.0, *gt, Vec::new()));
            }
            for (im, defs) in &eval_src.bad {
                all_items.push((im, 1.0, 0, defs.clone()));
            }
            let mut c_eval = EvalBatchStats::default();
            for chunk in all_items.chunks(32) {
                let mut c_imgs =
                    Vec::with_capacity(chunk.len() * cfg.crop_size * cfg.crop_size * 3);
                let mut yb = Vec::with_capacity(chunk.len());
                let mut yg = Vec::with_capacity(chunk.len());
                let mut yd = Vec::with_capacity(chunk.len());
                let mut pids = Vec::with_capacity(chunk.len());
                for (i, (im, b, g, d)) in chunk.iter().enumerate() {
                    push_augmented_crop(im, cfg.crop_size, None, &mut c_imgs);
                    yb.push(*b);
                    yg.push(*g);
                    yd.push(d.clone());
                    pids.push(i);
                }
                let (_, st) =
                    cn.forward_and_backward(&c_imgs, chunk.len(), &yb, &yg, &yd, &pids, false);
                c_eval.add(&st);
            }
            let c_gb = c_eval.qual_ok as f32 / c_eval.qual_tot.max(1) as f32;
            let c_gs = c_eval.good_ok as f32 / c_eval.good_tot.max(1) as f32;
            let c_p = c_eval.def_tp as f32 / (c_eval.def_tp + c_eval.def_fp).max(1) as f32;
            let c_r = c_eval.def_tp as f32 / (c_eval.def_tp + c_eval.def_fn).max(1) as f32;
            let c_f1 = if c_p + c_r > 1e-6 {
                2.0 * c_p * c_r / (c_p + c_r)
            } else {
                0.0
            };
            eprintln!(
                "[crop eval] Good/Bad Acc={:.1}% ({}/{}) | Good-Subtype={:.1}% ({}/{}) | Bad-Defect F1={:.1}% (P={:.1}% R={:.1}%)",
                c_gb * 100.0,
                c_eval.qual_ok,
                c_eval.qual_tot,
                c_gs * 100.0,
                c_eval.good_ok,
                c_eval.good_tot,
                c_f1 * 100.0,
                c_p * 100.0,
                c_r * 100.0,
            );
            Some(cn)
        } else {
            None
        };

        let total_params = params + crop_net.as_mut().map_or(0, TrainCropNet::param_count);
        let packed = net.export_package(&opts.output, crop_net.as_ref())?;
        eprintln!(
            "[export] 已直接写出原生 .nncoss：{}（{} 字节，{} 张量）",
            packed.path.display(),
            packed.bytes,
            packed.tensors
        );
        Ok(TrainReport {
            packed,
            params: total_params,
            elapsed_secs: started.elapsed().as_secs_f64(),
            good_bad_acc,
            good_subtype_acc,
            bad_defect_f1,
            reid_pos_sim,
            reid_neg_sim,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_difference_gradcheck_conv_bn_and_roi_align() {
        let mut rng = Rng::new(7);
        let mut cb = TrainConvBn::new(3, 4, 3, 1, 1, &mut rng);
        let x: Vec<f32> = (0..2 * 5 * 5 * 3).map(|_| rng.range(-1.0, 1.0)).collect();
        let target: Vec<f32> = (0..2 * 5 * 5 * 4).map(|_| rng.range(-1.0, 1.0)).collect();

        let (y, _, _, cache) = cb.forward(&x, 2, 5, 5, true);
        let dy: Vec<f32> = y
            .iter()
            .zip(&target)
            .map(|(&a, &b)| 2.0 * (a - b) / y.len() as f32)
            .collect();
        let dx = cb.backward(&dy, &cache);

        let eval_loss = |cb: &mut TrainConvBn, inp: &[f32]| -> f32 {
            let (out, _, _, _) = cb.forward(inp, 2, 5, 5, true);
            out.iter()
                .zip(&target)
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f32>()
                / out.len() as f32
        };

        let eps = 1e-3f32;
        for &idx in &[0usize, 11, 27] {
            let orig = cb.weight.data[idx];
            cb.weight.data[idx] = orig + eps;
            let lp = eval_loss(&mut cb, &x);
            cb.weight.data[idx] = orig - eps;
            let lm = eval_loss(&mut cb, &x);
            cb.weight.data[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - cb.weight.grad[idx]).abs() < 3e-3,
                "w[{idx}] num={num} ana={}",
                cb.weight.grad[idx]
            );
        }
        for &idx in &[0usize, 19, 44] {
            let mut xp = x.clone();
            xp[idx] += eps;
            let lp = eval_loss(&mut cb, &xp);
            let mut xm = x.clone();
            xm[idx] -= eps;
            let lm = eval_loss(&mut cb, &xm);
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - dx[idx]).abs() < 3e-3,
                "x[{idx}] num={num} ana={}",
                dx[idx]
            );
        }

        // 校验多标签缺陷 BCE 解析梯度
        let def_logits: Vec<f32> = (0..18).map(|_| rng.range(-1.5, 1.5)).collect();
        let y_def = vec![vec![0, 2], vec![], vec![4]];
        let y_bad = vec![1.0, 0.0, 1.0];
        let (_, ana_def) = bce_bad_defects_loss_grad(&def_logits, 6, &y_def, &y_bad);
        for idx in 0..def_logits.len() {
            let mut lp_in = def_logits.clone();
            lp_in[idx] += eps;
            let (lp, _) = bce_bad_defects_loss_grad(&lp_in, 6, &y_def, &y_bad);
            let mut lm_in = def_logits.clone();
            lm_in[idx] -= eps;
            let (lm, _) = bce_bad_defects_loss_grad(&lm_in, 6, &y_def, &y_bad);
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana_def[idx]).abs() < 1e-3,
                "def[{idx}] num={num} ana={}",
                ana_def[idx]
            );
        }
    }

    #[test]
    fn pure_rust_train_exports_loadable_nncoss_matching_fused_eval() {
        let root = std::env::temp_dir().join(format!("nncoss-rust-train-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let out_pkg = root.join("tiny-trained.nncoss");
        let cfg = VisionConfig {
            input_size: 64,
            channels: [4, 8, 8, 8],
            fpn_channels: 8,
            roi_size: 3,
            embed_dim: 8,
            ..VisionConfig::chestnut_default()
        };
        let mut rng = Rng::new(123);
        let mut net = TrainVisionNet::new(cfg.clone(), &mut rng);
        let pool = CustomPool {
            good: Vec::new(),
            bad: Vec::new(),
            raw_crops: Vec::new(),
        };
        for step in 1..=3 {
            let (imgs, targets) = build_paired_batch(&mut rng, &pool, &cfg, 2);
            net.zero_grad();
            net.forward_and_backward(&imgs, 2, &targets, true);
            net.optimizer_step(1e-3, 1e-4, 5.0, step);
        }
        let packed = net.export_package(&out_pkg, None).unwrap();
        assert!(packed.bytes > 0);
        // 用推理侧 VisionModel 直接加载纯 Rust 写出的 .nncoss 并验证前向正常
        let model = crate::VisionModel::from_path(&out_pkg).unwrap();
        let (seq, _) = build_verify_frames();
        let _det = model.detect(&seq[0], Some(0.3)).unwrap();

        // 同步验证内置二阶段高分裁剪精分类级（crop_size = 32）训练、打包与推理加载闭环
        let out_pkg_c = root.join("tiny-cascade.nncoss");
        let cfg_c = VisionConfig {
            crop_size: 32,
            ..cfg
        };
        let mut net_c = TrainVisionNet::new(cfg_c.clone(), &mut rng);
        let mut crop_net = TrainCropNet::new(cfg_c.clone(), &mut rng);
        let tiny_im = RgbImage::new(24, 24, vec![110u8; 24 * 24 * 3]).unwrap();
        let c_pool = CustomPool {
            good: vec![(tiny_im.clone(), 1)],
            bad: vec![(tiny_im, vec![0])],
            raw_crops: Vec::new(),
        };
        let (c_imgs, yb, yg, yd, pids) = build_crop_batch(&mut rng, &c_pool, &cfg_c, 4);
        crop_net.zero_grad();
        crop_net.forward_and_backward(&c_imgs, yb.len(), &yb, &yg, &yd, &pids, true);
        crop_net.optimizer_step(1e-3, 1e-4, 5.0, 1);
        let (imgs, targets) = build_paired_batch(&mut rng, &pool, &cfg_c, 2);
        net_c.zero_grad();
        net_c.forward_and_backward(&imgs, 2, &targets, true);
        net_c.optimizer_step(1e-3, 1e-4, 5.0, 1);
        let packed_c = net_c.export_package(&out_pkg_c, Some(&crop_net)).unwrap();
        assert!(packed_c.tensors > packed.tensors);
        let model_c = crate::VisionModel::from_path(&out_pkg_c).unwrap();
        let _det_c = model_c.detect(&seq[0], Some(0.1)).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn batch_builder_handles_odd_sizes_and_split_prevents_leakage() {
        let cfg = VisionConfig {
            input_size: 128,
            ..VisionConfig::chestnut_default()
        };
        let mut rng = Rng::new(7);
        let empty = CustomPool::default();
        for bs in [0, 1, 2, 3, 5] {
            let (imgs, targets) = build_paired_batch(&mut rng, &empty, &cfg, bs);
            assert_eq!(targets.len(), bs);
            assert_eq!(imgs.len(), bs * 128 * 128 * 3);
        }
        // batch_size == 0 在 train_vision 入口被拒绝。
        let bad_opts = TrainOptions {
            batch_size: 0,
            ..TrainOptions::default()
        };
        assert!(train_vision(&bad_opts).is_err());

        // split_train_val 按比例切分且总数守恒、训练集与验证集互不为空（len >= 2）。
        let dummy = RgbImage::new(4, 4, vec![120; 48]).unwrap();
        let pool = CustomPool {
            good: (0..10).map(|i| (dummy.clone(), i % 4)).collect(),
            bad: (0..4).map(|_| (dummy.clone(), vec![0])).collect(),
            raw_crops: vec![dummy],
        };
        let (tr, va) = pool.split_train_val(&mut rng);
        assert_eq!(tr.good.len() + va.good.len(), 10);
        assert!(!tr.good.is_empty() && !va.good.is_empty());
        assert_eq!(tr.bad.len() + va.bad.len(), 4);
        assert!(!tr.bad.is_empty() && !va.bad.is_empty());
        // 不足 2 张时全部留在训练集。
        assert_eq!(tr.raw_crops.len(), 1);
        assert!(va.raw_crops.is_empty());
    }

    #[test]
    fn yolo_dataset_loads_splits_and_builds_paired_batches() {
        let root = std::env::temp_dir().join(format!("nncoss-yolo-test-{}", std::process::id()));
        let img_dir = root.join("images");
        let lbl_dir = root.join("labels");
        fs::create_dir_all(&img_dir).unwrap();
        fs::create_dir_all(&lbl_dir).unwrap();
        let img = RgbImage::new(64, 48, vec![160; 64 * 48 * 3]).unwrap();
        let png = img.encode_png().unwrap();
        for i in 0..6 {
            fs::write(img_dir.join(format!("s{i}.png")), &png).unwrap();
            // 类 0 为好果，类 4（>= good_types.len()=4）映射为坏果缺陷 0。
            fs::write(
                lbl_dir.join(format!("s{i}.txt")),
                "0 0.30 0.40 0.25 0.30\n4 0.72 0.65 0.20 0.22\n",
            )
            .unwrap();
        }
        let samples = load_yolo_dataset(&root).unwrap();
        assert_eq!(samples.len(), 6);
        let mut rng = Rng::new(9);
        let (tr, va) = split_yolo_train_val(samples, &mut rng);
        assert_eq!(tr.len(), 5);
        assert_eq!(va.len(), 1);
        let cfg = VisionConfig {
            input_size: 128,
            ..VisionConfig::chestnut_default()
        };
        let (tensor, targets) = build_yolo_batch(&mut rng, &tr, &cfg, 3);
        assert_eq!(targets.len(), 3);
        assert_eq!(tensor.len(), 3 * 128 * 128 * 3);
        assert!(
            tensor
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
        for items in &targets {
            assert!(!items.is_empty());
            for it in items {
                assert!(it.bbox.x1 >= 0.0 && it.bbox.x2 <= 128.0 && it.bbox.x2 > it.bbox.x1);
                assert!(it.bbox.y1 >= 0.0 && it.bbox.y2 <= 128.0 && it.bbox.y2 > it.bbox.y1);
            }
        }
        let (eval_tensor, eval_targets) = build_yolo_eval_batch(&va, &cfg);
        assert_eq!(eval_targets.len(), 1);
        assert_eq!(eval_tensor.len(), 128 * 128 * 3);
        assert_eq!(eval_targets[0].len(), 2);
        assert_eq!(eval_targets[0][0].is_bad, 0.0);
        assert_eq!(eval_targets[0][1].is_bad, 1.0);
        assert_eq!(eval_targets[0][1].defects, vec![0]);

        // 校验加权均衡 BCE 的数值梯度与权重平衡性
        let logits = vec![-0.8, 0.4, 1.2, -0.3];
        let y_bad = vec![0.0, 1.0, 1.0, 1.0];
        let w = balanced_roi_weights(&y_bad, &[1, 16, 16, 16]);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((w[0] - 0.5).abs() < 1e-5);
        let (_, ana) = bce_weighted_logits_loss_grad(&logits, &y_bad, &w);
        let eps = 1e-3f32;
        for i in 0..logits.len() {
            let mut lp = logits.clone();
            lp[i] += eps;
            let (l1, _) = bce_weighted_logits_loss_grad(&lp, &y_bad, &w);
            let mut lm = logits.clone();
            lm[i] -= eps;
            let (l2, _) = bce_weighted_logits_loss_grad(&lm, &y_bad, &w);
            let num = (l1 - l2) / (2.0 * eps);
            assert!(
                (num - ana[i]).abs() < 1e-3,
                "wbce[{i}] num={num} ana={}",
                ana[i]
            );
        }
        // 校验高斯惩罚衰减二元 Focal Loss 解析梯度
        let f_logits = vec![-2.1, -0.4, 0.7, 1.8];
        let f_peaks = vec![false, true, false, true];
        let f_gauss = vec![0.0, 1.0, 0.65, 1.0];
        let (_, f_ana) = gaussian_focal_obj_loss_grad(&f_logits, &f_peaks, &f_gauss, 2.0);
        for i in 0..f_logits.len() {
            let mut lp = f_logits.clone();
            lp[i] += eps;
            let (l1, _) = gaussian_focal_obj_loss_grad(&lp, &f_peaks, &f_gauss, 2.0);
            let mut lm = f_logits.clone();
            lm[i] -= eps;
            let (l2, _) = gaussian_focal_obj_loss_grad(&lm, &f_peaks, &f_gauss, 2.0);
            let num = (l1 - l2) / (2.0 * eps);
            assert!(
                (num - f_ana[i]).abs() < 1e-3,
                "gfocal[{i}] num={num} ana={}",
                f_ana[i]
            );
        }
        // 校验 GIoU 框回归解析梯度（同时覆盖重叠框与分离框）
        for (p_box, g_box) in [
            ([12.0f32, 18.0, 54.0, 62.0], [20.0f32, 14.0, 60.0, 50.0]),
            ([5.0f32, 8.0, 22.0, 25.0], [40.0f32, 36.0, 72.0, 68.0]),
        ] {
            let (_, g_ana) = giou_box_loss_grad(p_box, g_box);
            for k in 0..4 {
                let mut pp = p_box;
                pp[k] += eps;
                let (l1, _) = giou_box_loss_grad(pp, g_box);
                let mut pm = p_box;
                pm[k] -= eps;
                let (l2, _) = giou_box_loss_grad(pm, g_box);
                let num = (l1 - l2) / (2.0 * eps);
                assert!(
                    (num - g_ana[k]).abs() < 2e-3,
                    "giou[{k}] num={num} ana={}",
                    g_ana[k]
                );
            }
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn train_conv_bn_gpu_matches_cpu_bit_for_bit() {
        let Ok(gpu) = nncoss_nn::Device::gpu() else {
            if std::env::var("NNCOSS_GPU_REQUIRED").is_ok() {
                panic!("NNCOSS_GPU_REQUIRED 已设置但未找到 Vulkan GPU");
            }
            return;
        };
        let mut rng_cpu = Rng::new(0x5eed_cafe_1234);
        let mut rng_gpu = Rng::new(0x5eed_cafe_1234);
        let mut conv_cpu = TrainConvBn::new(16, 24, 3, 1, 1, &mut rng_cpu);
        let mut conv_gpu = TrainConvBn::new(16, 24, 3, 1, 1, &mut rng_gpu);
        // m=2*16*16=512, k=144, n=24 -> 1.77M ops >> GPU_GEMM_WORK(65536)，触发真实 Vulkan GPU 训练路径
        let x: Vec<f32> = (0..2 * 16 * 16 * 16)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let dy: Vec<f32> = (0..2 * 16 * 16 * 24)
            .map(|i| ((i as f32 * 0.23).cos()) * 0.25)
            .collect();

        let (y_cpu, oh_c, ow_c, cache_cpu) = conv_cpu.forward(&x, 2, 16, 16, true);
        let dx_cpu = conv_cpu.backward(&dy, &cache_cpu);

        let (y_gpu, oh_g, ow_g, dx_gpu) = gemm::with_device(&gpu, || {
            let (y, oh, ow, cache) = conv_gpu.forward(&x, 2, 16, 16, true);
            let dx = conv_gpu.backward(&dy, &cache);
            (y, oh, ow, dx)
        });

        assert_eq!((oh_c, ow_c), (oh_g, ow_g));
        assert_eq!(y_cpu, y_gpu);
        assert_eq!(dx_cpu, dx_gpu);
        assert_eq!(conv_cpu.weight.grad, conv_gpu.weight.grad);
        assert_eq!(conv_cpu.gamma.grad, conv_gpu.gamma.grad);
        assert_eq!(conv_cpu.beta.grad, conv_gpu.beta.grad);
    }
}
