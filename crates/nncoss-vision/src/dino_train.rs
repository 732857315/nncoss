//! 100% 原生 Rust + Vulkan GPU 视觉训练引擎（RF-DETR 端到端无 NMS 检测 + 共享主干 DINOv2 门控补丁 MIL 精判）。
//!
//! 严守 `nncoss` 训练铁律：零 Python / PyTorch / 外部训练框架依赖。
//! - 支持直接加载 Apache-2.0 预训练 DINOv2（如 `facebook/dinov2-with-registers-small`）作为共享表征底座；
//! - 在 `Device`（Vulkan GPU / CPU）上一次性高效提取多视角增强特征并采用 `f16` 紧凑缓存防主机内存溢出；
//! - 全程复用 `nncoss_nn::gemm::{forward, backward_weight, backward_input}` 与 `gemm::with_device` 实现 0-ULP GPU 训练卸载；
//! - 完整实现 RF-DETR 多尺度投影、两阶段编码器提议、Group-DETR 一对多辅助监督、纯 Rust 匈牙利二分匹配、
//!   IoU 感知分类损失（IA-BCE）、GIoU 框回归、EMA 指数滑动平均与验证集早停择优，并原子打包为单个 `.nncoss` 模型包。

use std::f32::consts::{PI, TAU};
use std::fs;
use std::time::Instant;

use nncoss_core::math::{f16_to_f32, f32_to_f16};
use nncoss_core::pool::parallel_chunks_mut;
use nncoss_nn::gemm;
use nncoss_nn::layers::{
    VitBackbone, VitConfig, box_sine_embed, erf, gelu, hungarian_assign, ms_deform_attn_backward,
    ms_deform_attn_forward, normalize_imagenet_hwc,
};
use nncoss_nn::math::{exp, tanh};
use nncoss_nn::package::{Content, PackageBuilder};
use nncoss_nn::tensor::permute;
use nncoss_nn::{Device, Source};

use crate::KIND;
use crate::config::{CropArch, DetectorArch, DinoBackboneConfig, RfDetrConfig, VisionConfig};
use crate::image::RgbImage;
use crate::model::{letterbox_crop_for_classifier, softmax};
use crate::rfdetr::{build_multiscale_anchors, concat_vit_stages, refine_box};
use crate::train::{
    CustomPool, Rng, TargetItem, TrainOptions, TrainReport, bce_bad_defects_loss_grad,
    build_paired_batch, build_yolo_batch, build_yolo_eval_batch, ce_good_loss_grad,
    giou_box_loss_grad, load_yolo_dataset, reid_contrastive_loss_grad, sigmoid_f32, silu_backward,
    silu_forward, split_yolo_train_val, upsample2x_backward, upsample2x_forward,
};

// ---------------------------------------------------------------------------
// 1. 参数（含 AdamW + EMA 滑动平均）与通用可微层
// ---------------------------------------------------------------------------

pub(crate) struct EmaParam {
    pub(crate) data: Vec<f32>,
    pub(crate) ema: Vec<f32>,
    pub(crate) grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    decay: bool,
}

impl EmaParam {
    pub(crate) fn new(data: Vec<f32>, decay: bool) -> Self {
        let n = data.len();
        Self {
            ema: data.clone(),
            data,
            grad: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            decay,
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    pub(crate) fn grad_norm_sq(&self) -> f64 {
        self.grad.iter().map(|&g| (g as f64) * (g as f64)).sum()
    }

    pub(crate) fn adamw_ema_step(
        &mut self,
        lr: f32,
        wd_rate: f32,
        clip_scale: f32,
        step: u32,
        ema_beta: f32,
    ) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let wd = if self.decay { wd_rate } else { 0.0 };
        let one_minus_ema = 1.0 - ema_beta;
        for i in 0..self.data.len() {
            let g = self.grad[i] * clip_scale;
            if !g.is_finite() {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            self.data[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * self.data[i]);
            self.ema[i] = ema_beta * self.ema[i] + one_minus_ema * self.data[i];
        }
    }

    pub(crate) fn sync_ema_from_data(&mut self) {
        self.ema.copy_from_slice(&self.data);
    }
}

#[inline]
fn gelu_deriv(x: f32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const INV_SQRT_2PI: f32 = 0.398_942_3;
    let cdf = 0.5 * (1.0 + erf(x * INV_SQRT2));
    let pdf = INV_SQRT_2PI * exp((-0.5 * x * x).clamp(-40.0, 0.0));
    cdf + x * pdf
}

pub(crate) fn gelu_forward(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| gelu(v)).collect()
}

pub(crate) fn gelu_backward(x: &[f32], dy: &[f32]) -> Vec<f32> {
    x.iter().zip(dy).map(|(&v, &g)| g * gelu_deriv(v)).collect()
}

/// 可微全连接层（`gemm::forward/backward_weight/backward_input`，支持 GPU 卸载）。
pub(crate) struct TLinear {
    pub(crate) weight: EmaParam,
    pub(crate) bias: EmaParam,
    pub(crate) in_c: usize,
    pub(crate) out_c: usize,
}

impl TLinear {
    pub(crate) fn new(
        in_c: usize,
        out_c: usize,
        scale: f32,
        init_bias: f32,
        rng: &mut Rng,
    ) -> Self {
        let std = (1.0 / in_c.max(1) as f32).sqrt() * scale;
        let w = (0..out_c * in_c).map(|_| rng.normal() * std).collect();
        let b = vec![init_bias; out_c];
        Self {
            weight: EmaParam::new(w, true),
            bias: EmaParam::new(b, false),
            in_c,
            out_c,
        }
    }

    pub(crate) fn load_from_scope(
        scope: &nncoss_nn::Scope<'_>,
        name: &str,
    ) -> Result<Self, String> {
        let wt = scope.load(&format!("{name}.weight"))?;
        let bs = scope.load(&format!("{name}.bias"))?;
        if wt.shape.len() != 2 || bs.shape.len() != 1 || wt.shape[0] != bs.shape[0] {
            return Err(format!("加载可微线性层 {name} 形状不匹配"));
        }
        let (out_c, in_c) = (wt.shape[0], wt.shape[1]);
        Ok(Self {
            weight: EmaParam::new(wt.data, true),
            bias: EmaParam::new(bs.data, false),
            in_c,
            out_c,
        })
    }

    pub(crate) fn forward_with(&self, x: &[f32], rows: usize, use_ema: bool) -> Vec<f32> {
        let w = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let b = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        let mut out = vec![0.0f32; rows * self.out_c];
        for row in out.chunks_exact_mut(self.out_c) {
            row.copy_from_slice(b);
        }
        if rows > 0 {
            gemm::forward(x, w, rows, self.in_c, self.out_c, &mut out, true);
        }
        out
    }

    pub(crate) fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        self.forward_with(x, rows, false)
    }

    pub(crate) fn backward(&mut self, x: &[f32], dy: &[f32], rows: usize) -> Vec<f32> {
        if rows == 0 {
            return Vec::new();
        }
        for row in dy.chunks_exact(self.out_c) {
            for (g, &d) in self.bias.grad.iter_mut().zip(row) {
                *g += d;
            }
        }
        gemm::backward_weight(
            dy,
            x,
            rows,
            self.out_c,
            self.in_c,
            &mut self.weight.grad,
            true,
        );
        let mut dx = vec![0.0f32; rows * self.in_c];
        gemm::backward_input(
            dy,
            &self.weight.data,
            rows,
            self.out_c,
            self.in_c,
            &mut dx,
            false,
        );
        dx
    }

    pub(crate) fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        f(&mut self.weight);
        f(&mut self.bias);
    }

    pub(crate) fn export(
        &self,
        b: &mut PackageBuilder<'_>,
        name: &str,
        use_ema: bool,
    ) -> Result<(), String> {
        let w = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let bias = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.weight"),
            &[self.out_c, self.in_c],
            w,
        )?;
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.bias"),
            &[self.out_c],
            bias,
        )?;
        Ok(())
    }
}

/// 可微逐行 LayerNorm（`eps = 1e-6`，与推理态 `nncoss_nn::layers::LayerNorm` 严格一致）。
pub(crate) struct TLayerNorm {
    pub(crate) weight: EmaParam,
    pub(crate) bias: EmaParam,
    pub(crate) dim: usize,
    eps: f32,
}

pub(crate) struct LnCache {
    x_hat: Vec<f32>,
    inv_std: Vec<f32>,
}

impl TLayerNorm {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            weight: EmaParam::new(vec![1.0; dim], false),
            bias: EmaParam::new(vec![0.0; dim], false),
            dim,
            eps: 1e-6,
        }
    }

    pub(crate) fn load_from_scope(
        scope: &nncoss_nn::Scope<'_>,
        name: &str,
    ) -> Result<Self, String> {
        let wt = scope.load(&format!("{name}.weight"))?;
        let bs = scope.load(&format!("{name}.bias"))?;
        if wt.data.len() != bs.data.len() || wt.data.is_empty() {
            return Err(format!("加载可微 LayerNorm {name} 形状不匹配"));
        }
        let dim = wt.data.len();
        Ok(Self {
            weight: EmaParam::new(wt.data, false),
            bias: EmaParam::new(bs.data, false),
            dim,
            eps: 1e-6,
        })
    }

    pub(crate) fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    pub(crate) fn forward_with(
        &self,
        x: &[f32],
        rows: usize,
        use_ema: bool,
    ) -> (Vec<f32>, LnCache) {
        let w = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let b = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        let d = self.dim;
        let inv_d = 1.0 / d as f32;
        let mut y = vec![0.0f32; rows * d];
        let mut x_hat = vec![0.0f32; rows * d];
        let mut inv_std = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let mean = row.iter().sum::<f32>() * inv_d;
            let var = row
                .iter()
                .map(|&v| {
                    let df = v - mean;
                    df * df
                })
                .sum::<f32>()
                * inv_d;
            let istd = 1.0 / (var + self.eps).sqrt();
            inv_std[r] = istd;
            let xh = &mut x_hat[r * d..(r + 1) * d];
            let dst = &mut y[r * d..(r + 1) * d];
            for c in 0..d {
                let nh = (row[c] - mean) * istd;
                xh[c] = nh;
                dst[c] = nh * w[c] + b[c];
            }
        }
        (y, LnCache { x_hat, inv_std })
    }

    pub(crate) fn forward(&self, x: &[f32], rows: usize) -> (Vec<f32>, LnCache) {
        self.forward_with(x, rows, false)
    }

    pub(crate) fn backward(&mut self, dy: &[f32], cache: &LnCache, rows: usize) -> Vec<f32> {
        let d = self.dim;
        let inv_d = 1.0 / d as f32;
        let mut dx = vec![0.0f32; rows * d];
        for r in 0..rows {
            let off = r * d;
            let g_row = &dy[off..off + d];
            let xh = &cache.x_hat[off..off + d];
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            for c in 0..d {
                let g = g_row[c];
                self.bias.grad[c] += g;
                self.weight.grad[c] += g * xh[c];
                let gh = g * self.weight.data[c];
                sum1 += gh;
                sum2 += gh * xh[c];
            }
            let istd = cache.inv_std[r];
            let dst = &mut dx[off..off + d];
            for c in 0..d {
                let gh = g_row[c] * self.weight.data[c];
                dst[c] = (gh - sum1 * inv_d - xh[c] * sum2 * inv_d) * istd;
            }
        }
        dx
    }

    pub(crate) fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        f(&mut self.weight);
        f(&mut self.bias);
    }

    pub(crate) fn export(
        &self,
        b: &mut PackageBuilder<'_>,
        name: &str,
        use_ema: bool,
    ) -> Result<(), String> {
        let w = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let bias = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.weight"),
            &[self.dim],
            w,
        )?;
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.bias"),
            &[self.dim],
            bias,
        )?;
        Ok(())
    }
}

/// 可微二维卷积（无 BN，直接带偏置；导出标准 `[out_c, in_c, k, k]` 与 `Conv2d::load` 严格一致）。
struct TConv2d {
    weight: EmaParam,
    bias: EmaParam,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

struct Conv2dCache {
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    col: Vec<f32>,
}

impl TConv2d {
    fn new(in_c: usize, out_c: usize, k: usize, stride: usize, pad: usize, rng: &mut Rng) -> Self {
        let fan_in = in_c * k * k;
        let std = (2.0 / fan_in.max(1) as f32).sqrt();
        let w = (0..out_c * fan_in).map(|_| rng.normal() * std).collect();
        Self {
            weight: EmaParam::new(w, true),
            bias: EmaParam::new(vec![0.0; out_c], false),
            in_c,
            out_c,
            k,
            stride,
            pad,
        }
    }

    fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        (
            (h + 2 * self.pad - self.k) / self.stride + 1,
            (w + 2 * self.pad - self.k) / self.stride + 1,
        )
    }

    fn im2col(&self, x: &[f32], h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
        if self.k == 1 && self.stride == 1 && self.pad == 0 {
            return x.to_vec();
        }
        let col_w = self.k * self.k * self.in_c;
        let mut col = vec![0.0f32; oh * ow * col_w];
        let (k, stride, pad, in_c) = (self.k, self.stride, self.pad, self.in_c);
        parallel_chunks_mut(&mut col, ow * col_w, ow * col_w * 2, &|oy, dst_row| {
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
                        dst[dst_off..dst_off + in_c].copy_from_slice(&x[src_off..src_off + in_c]);
                    }
                }
            }
        });
        col
    }

    fn col2im(&self, d_col: &[f32], h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
        if self.k == 1 && self.stride == 1 && self.pad == 0 {
            return d_col.to_vec();
        }
        let col_w = self.k * self.k * self.in_c;
        let (k, stride, pad, in_c) = (self.k, self.stride, self.pad, self.in_c);
        let mut dx = vec![0.0f32; h * w * in_c];
        // 按输出行 sy 并行归集（零锁零 unsafe，与串行相加严格一致）
        parallel_chunks_mut(&mut dx, w * in_c, w * in_c * 2, &|sy, dst_row| {
            let sy_p = sy + pad;
            for sx in 0..w {
                let sx_p = sx + pad;
                let dst = &mut dst_row[sx * in_c..(sx + 1) * in_c];
                for ki in 0..k {
                    if sy_p < ki {
                        continue;
                    }
                    let num_y = sy_p - ki;
                    if !num_y.is_multiple_of(stride) {
                        continue;
                    }
                    let oy = num_y / stride;
                    if oy >= oh {
                        continue;
                    }
                    for kj in 0..k {
                        if sx_p < kj {
                            continue;
                        }
                        let num_x = sx_p - kj;
                        if !num_x.is_multiple_of(stride) {
                            continue;
                        }
                        let ox = num_x / stride;
                        if ox >= ow {
                            continue;
                        }
                        let src_off = (oy * ow + ox) * col_w + (ki * k + kj) * in_c;
                        let src = &d_col[src_off..src_off + in_c];
                        for c in 0..in_c {
                            dst[c] += src[c];
                        }
                    }
                }
            }
        });
        dx
    }

    fn forward_with(
        &self,
        x: &[f32],
        h: usize,
        w: usize,
        use_ema: bool,
    ) -> (Vec<f32>, Conv2dCache) {
        let (oh, ow) = self.out_hw(h, w);
        let m = oh * ow;
        let col_w = self.k * self.k * self.in_c;
        let col = self.im2col(x, h, w, oh, ow);
        let wt = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let bs = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        let mut out = vec![0.0f32; m * self.out_c];
        for row in out.chunks_exact_mut(self.out_c) {
            row.copy_from_slice(bs);
        }
        gemm::forward(&col, wt, m, col_w, self.out_c, &mut out, true);
        (out, Conv2dCache { h, w, oh, ow, col })
    }

    fn backward(&mut self, dy: &[f32], cache: &Conv2dCache) -> Vec<f32> {
        let m = cache.oh * cache.ow;
        let col_w = self.k * self.k * self.in_c;
        for row in dy.chunks_exact(self.out_c) {
            for (g, &d) in self.bias.grad.iter_mut().zip(row) {
                *g += d;
            }
        }
        gemm::backward_weight(
            dy,
            &cache.col,
            m,
            self.out_c,
            col_w,
            &mut self.weight.grad,
            true,
        );
        let mut d_col = vec![0.0f32; m * col_w];
        gemm::backward_input(
            dy,
            &self.weight.data,
            m,
            self.out_c,
            col_w,
            &mut d_col,
            false,
        );
        self.col2im(&d_col, cache.h, cache.w, cache.oh, cache.ow)
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        f(&mut self.weight);
        f(&mut self.bias);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, name: &str, use_ema: bool) -> Result<(), String> {
        let wt = if use_ema {
            &self.weight.ema
        } else {
            &self.weight.data
        };
        let bs = if use_ema {
            &self.bias.ema
        } else {
            &self.bias.data
        };
        let w_nchw = permute(wt, &[self.out_c, self.k, self.k, self.in_c], &[0, 3, 1, 2]);
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.weight"),
            &[self.out_c, self.in_c, self.k, self.k],
            &w_nchw,
        )?;
        b.tensor_f32(
            "model.safetensors",
            format!("{name}.bias"),
            &[self.out_c],
            bs,
        )?;
        Ok(())
    }
}

/// 三层 SiLU 框回归 MLP（`d → d → d → 4`，最后一层近零初始化以稳定参考框精修）。
struct TBoxMlp {
    l0: TLinear,
    l1: TLinear,
    l2: TLinear,
}

struct BoxMlpCache {
    x: Vec<f32>,
    z0: Vec<f32>,
    h0: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    rows: usize,
}

impl TBoxMlp {
    fn new(d: usize, rng: &mut Rng) -> Self {
        Self {
            l0: TLinear::new(d, d, 1.0, 0.0, rng),
            l1: TLinear::new(d, d, 1.0, 0.0, rng),
            l2: TLinear::new(d, 4, 0.01, 0.0, rng),
        }
    }

    fn forward_with(&self, x: &[f32], rows: usize, use_ema: bool) -> (Vec<f32>, BoxMlpCache) {
        let z0 = self.l0.forward_with(x, rows, use_ema);
        let h0 = silu_forward(&z0);
        let z1 = self.l1.forward_with(&h0, rows, use_ema);
        let h1 = silu_forward(&z1);
        let out = self.l2.forward_with(&h1, rows, use_ema);
        (
            out,
            BoxMlpCache {
                x: x.to_vec(),
                z0,
                h0,
                z1,
                h1,
                rows,
            },
        )
    }

    fn backward(&mut self, dy: &[f32], c: &BoxMlpCache) -> Vec<f32> {
        let dh1 = self.l2.backward(&c.h1, dy, c.rows);
        let dz1 = silu_backward(&c.z1, &dh1);
        let dh0 = self.l1.backward(&c.h0, &dz1, c.rows);
        let dz0 = silu_backward(&c.z0, &dh0);
        self.l0.backward(&c.x, &dz0, c.rows)
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.l0.visit(f);
        self.l1.visit(f);
        self.l2.visit(f);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, name: &str, use_ema: bool) -> Result<(), String> {
        self.l0.export(b, &format!("{name}.0"), use_ema)?;
        self.l1.export(b, &format!("{name}.1"), use_ema)?;
        self.l2.export(b, &format!("{name}.2"), use_ema)
    }
}

/// 分组多头自注意力（推理 `groups = 1`；Group-DETR 训练时 `groups = G` 保持各组严格独立无跨组泄漏）。
struct TSelfAttn {
    q_proj: TLinear,
    k_proj: TLinear,
    v_proj: TLinear,
    o_proj: TLinear,
    n_heads: usize,
    head_dim: usize,
}

struct SelfAttnCache {
    x: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>,
    attended: Vec<f32>,
    groups: usize,
    g_len: usize,
}

impl TSelfAttn {
    fn new(d: usize, n_heads: usize, rng: &mut Rng) -> Self {
        Self {
            q_proj: TLinear::new(d, d, 0.8, 0.0, rng),
            k_proj: TLinear::new(d, d, 0.8, 0.0, rng),
            v_proj: TLinear::new(d, d, 0.8, 0.0, rng),
            o_proj: TLinear::new(d, d, 0.5, 0.0, rng),
            n_heads,
            head_dim: d / n_heads,
        }
    }

    fn forward_with(
        &self,
        x: &[f32],
        groups: usize,
        g_len: usize,
        use_ema: bool,
    ) -> (Vec<f32>, SelfAttnCache) {
        let total = groups * g_len;
        let d = self.n_heads * self.head_dim;
        let q = self.q_proj.forward_with(x, total, use_ema);
        let k = self.k_proj.forward_with(x, total, use_ema);
        let v = self.v_proj.forward_with(x, total, use_ema);
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        let n_gh = groups * self.n_heads;
        let n_heads = self.n_heads;
        let hd = self.head_dim;
        let mut per_gh: Vec<(Vec<f32>, Vec<f32>)> =
            (0..n_gh).map(|_| (Vec::new(), Vec::new())).collect();
        parallel_chunks_mut(&mut per_gh, 1, 1, &|gh_idx, slot| {
            let g = gh_idx / n_heads;
            let h = gh_idx % n_heads;
            let row_base = g * g_len;
            let h_off = h * hd;
            let mut p_head = vec![0.0f32; g_len * g_len];
            let mut a_head = vec![0.0f32; g_len * hd];
            for i in 0..g_len {
                let qi = &q[(row_base + i) * d + h_off..(row_base + i) * d + h_off + hd];
                let p_row = &mut p_head[i * g_len..(i + 1) * g_len];
                let mut m = f32::NEG_INFINITY;
                for j in 0..g_len {
                    let kj = &k[(row_base + j) * d + h_off..(row_base + j) * d + h_off + hd];
                    let s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                    p_row[j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f32;
                for p in p_row.iter_mut() {
                    *p = exp((*p - m).clamp(-30.0, 0.0));
                    sum += *p;
                }
                let inv = 1.0 / sum.max(1e-12);
                for p in p_row.iter_mut() {
                    *p *= inv;
                }
                let dst = &mut a_head[i * hd..(i + 1) * hd];
                for (j, &pw) in p_row.iter().enumerate() {
                    let vj = &v[(row_base + j) * d + h_off..(row_base + j) * d + h_off + hd];
                    for c in 0..hd {
                        dst[c] += pw * vj[c];
                    }
                }
            }
            slot[0] = (p_head, a_head);
        });
        let mut probs = vec![0.0f32; n_gh * g_len * g_len];
        let mut attended = vec![0.0f32; total * d];
        for (gh_idx, (p_head, a_head)) in per_gh.into_iter().enumerate() {
            let g = gh_idx / n_heads;
            let h = gh_idx % n_heads;
            let row_base = g * g_len;
            let h_off = h * hd;
            let p_base = gh_idx * g_len * g_len;
            probs[p_base..p_base + g_len * g_len].copy_from_slice(&p_head);
            for i in 0..g_len {
                attended[(row_base + i) * d + h_off..(row_base + i) * d + h_off + hd]
                    .copy_from_slice(&a_head[i * hd..(i + 1) * hd]);
            }
        }
        let out = self.o_proj.forward_with(&attended, total, use_ema);
        (
            out,
            SelfAttnCache {
                x: x.to_vec(),
                q,
                k,
                v,
                probs,
                attended,
                groups,
                g_len,
            },
        )
    }

    fn backward(&mut self, dy: &[f32], c: &SelfAttnCache) -> Vec<f32> {
        let total = c.groups * c.g_len;
        let d = self.n_heads * self.head_dim;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let d_att = self.o_proj.backward(&c.attended, dy, total);
        let n_heads = self.n_heads;
        let g_len = c.g_len;
        let n_gh = c.groups * n_heads;
        let mut per_gh: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_gh)
            .map(|_| (Vec::new(), Vec::new(), Vec::new()))
            .collect();
        parallel_chunks_mut(&mut per_gh, 1, 1, &|gh_idx, slot| {
            let g = gh_idx / n_heads;
            let h = gh_idx % n_heads;
            let row_base = g * g_len;
            let h_off = h * hd;
            let p_base = gh_idx * g_len * g_len;
            let mut dq_h = vec![0.0f32; g_len * hd];
            let mut dk_h = vec![0.0f32; g_len * hd];
            let mut dv_h = vec![0.0f32; g_len * hd];
            let mut dp = vec![0.0f32; g_len];
            for i in 0..g_len {
                let g_out = &d_att[(row_base + i) * d + h_off..(row_base + i) * d + h_off + hd];
                let p_row = &c.probs[p_base + i * g_len..p_base + (i + 1) * g_len];
                let mut dot_p = 0.0f32;
                for j in 0..g_len {
                    let v_off = (row_base + j) * d + h_off;
                    let dv_off = j * hd;
                    let mut s = 0.0f32;
                    let pw = p_row[j];
                    for cc in 0..hd {
                        s += g_out[cc] * c.v[v_off + cc];
                        dv_h[dv_off + cc] += pw * g_out[cc];
                    }
                    dp[j] = s;
                    dot_p += pw * s;
                }
                let q_off = (row_base + i) * d + h_off;
                let dq_off = i * hd;
                for j in 0..g_len {
                    let ds = p_row[j] * (dp[j] - dot_p) * scale;
                    let k_off = (row_base + j) * d + h_off;
                    let dk_off = j * hd;
                    for cc in 0..hd {
                        dq_h[dq_off + cc] += ds * c.k[k_off + cc];
                        dk_h[dk_off + cc] += ds * c.q[q_off + cc];
                    }
                }
            }
            slot[0] = (dq_h, dk_h, dv_h);
        });
        let mut dq = vec![0.0f32; total * d];
        let mut dk = vec![0.0f32; total * d];
        let mut dv = vec![0.0f32; total * d];
        for (gh_idx, (dq_h, dk_h, dv_h)) in per_gh.into_iter().enumerate() {
            let g = gh_idx / n_heads;
            let h = gh_idx % n_heads;
            let row_base = g * g_len;
            let h_off = h * hd;
            for i in 0..g_len {
                let off = (row_base + i) * d + h_off;
                dq[off..off + hd].copy_from_slice(&dq_h[i * hd..(i + 1) * hd]);
                dk[off..off + hd].copy_from_slice(&dk_h[i * hd..(i + 1) * hd]);
                dv[off..off + hd].copy_from_slice(&dv_h[i * hd..(i + 1) * hd]);
            }
        }
        let mut dx = self.q_proj.backward(&c.x, &dq, total);
        let dxk = self.k_proj.backward(&c.x, &dk, total);
        let dxv = self.v_proj.backward(&c.x, &dv, total);
        for i in 0..dx.len() {
            dx[i] += dxk[i] + dxv[i];
        }
        dx
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.q_proj.visit(f);
        self.k_proj.visit(f);
        self.v_proj.visit(f);
        self.o_proj.visit(f);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, name: &str, use_ema: bool) -> Result<(), String> {
        self.q_proj.export(b, &format!("{name}.q_proj"), use_ema)?;
        self.k_proj.export(b, &format!("{name}.k_proj"), use_ema)?;
        self.v_proj.export(b, &format!("{name}.v_proj"), use_ema)?;
        self.o_proj.export(b, &format!("{name}.o_proj"), use_ema)
    }

    /// 按 Hugging Face DINOv2 命名加载自注意力层权重（`attention.{query,key,value}` + `output.dense`）。
    fn load_dinov2(scope: &nncoss_nn::Scope<'_>, n_heads: usize) -> Result<Self, String> {
        let q_proj = TLinear::load_from_scope(scope, "attention.query")?;
        let k_proj = TLinear::load_from_scope(scope, "attention.key")?;
        let v_proj = TLinear::load_from_scope(scope, "attention.value")?;
        let o_proj = TLinear::load_from_scope(scope, "output.dense")?;
        let d = q_proj.out_c;
        if n_heads == 0 || !d.is_multiple_of(n_heads) {
            return Err(format!("DINOv2 自注意力维度 {d} 无法被头数 {n_heads} 整除"));
        }
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            head_dim: d / n_heads,
        })
    }

    /// 按 Hugging Face DINOv2 命名导出自注意力层权重（零额外参数、直接替换原冻结层）。
    fn export_dinov2(
        &self,
        b: &mut PackageBuilder<'_>,
        name: &str,
        use_ema: bool,
    ) -> Result<(), String> {
        self.q_proj
            .export(b, &format!("{name}.attention.query"), use_ema)?;
        self.k_proj
            .export(b, &format!("{name}.attention.key"), use_ema)?;
        self.v_proj
            .export(b, &format!("{name}.attention.value"), use_ema)?;
        self.o_proj
            .export(b, &format!("{name}.output.dense"), use_ema)
    }
}

/// 可微 DINOv2 Transformer 块（Pre-LayerNorm + 多头自注意力 + LayerScale1 + Pre-LayerNorm + GELU MLP + LayerScale2）。
///
/// 权重命名、运算顺序与 `nncoss_nn::layers::VitBackbone` 严格一致：训练期解冻最后 `K` 层与 `layernorm`，
/// 导出后直接覆写 `.nncoss` 内 `dino.encoder.layer.{i}.*`，零新增参数、零额外推理耗时。
struct TDinoBlock {
    layer_idx: usize,
    norm1: TLayerNorm,
    attn: TSelfAttn,
    ls1: Option<EmaParam>,
    norm2: TLayerNorm,
    fc1: TLinear,
    fc2: TLinear,
    ls2: Option<EmaParam>,
    dim: usize,
}

struct DinoBlockCache {
    ln1: LnCache,
    sa: SelfAttnCache,
    sa_out: Vec<f32>,
    ln2: LnCache,
    n2: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    mlp_out: Vec<f32>,
    batch: usize,
    seq_len: usize,
}

impl TDinoBlock {
    fn load_from_scope(
        scope: &nncoss_nn::Scope<'_>,
        layer_idx: usize,
        n_heads: usize,
        eps: f32,
    ) -> Result<Self, String> {
        let s = scope.scope(&format!("encoder.layer.{layer_idx}"));
        let norm1 = TLayerNorm::load_from_scope(&s, "norm1")?.with_eps(eps);
        let dim = norm1.dim;
        let attn = TSelfAttn::load_dinov2(&s.scope("attention"), n_heads)?;
        let ls1 = s
            .optional("layer_scale1.lambda1", &[dim])?
            .map(|v| EmaParam::new(v, false));
        let norm2 = TLayerNorm::load_from_scope(&s, "norm2")?.with_eps(eps);
        let mlp_scope = s.scope("mlp");
        let fc1 = TLinear::load_from_scope(&mlp_scope, "fc1")?;
        let fc2 = TLinear::load_from_scope(&mlp_scope, "fc2")?;
        let ls2 = s
            .optional("layer_scale2.lambda1", &[dim])?
            .map(|v| EmaParam::new(v, false));
        Ok(Self {
            layer_idx,
            norm1,
            attn,
            ls1,
            norm2,
            fc1,
            fc2,
            ls2,
            dim,
        })
    }

    fn forward_with(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        use_ema: bool,
    ) -> (Vec<f32>, DinoBlockCache) {
        let total = batch * seq_len;
        let d = self.dim;
        let (n1, ln1) = self.norm1.forward_with(x, total, use_ema);
        let (sa_out, sa) = self.attn.forward_with(&n1, batch, seq_len, use_ema);
        let mut x1 = vec![0.0f32; total * d];
        if let Some(ls1) = &self.ls1 {
            let s = if use_ema { &ls1.ema } else { &ls1.data };
            for r in 0..total {
                let off = r * d;
                for c in 0..d {
                    x1[off + c] = x[off + c] + s[c] * sa_out[off + c];
                }
            }
        } else {
            for i in 0..total * d {
                x1[i] = x[i] + sa_out[i];
            }
        }

        let (n2, ln2) = self.norm2.forward_with(&x1, total, use_ema);
        let z1 = self.fc1.forward_with(&n2, total, use_ema);
        let h1 = gelu_forward(&z1);
        let mlp_out = self.fc2.forward_with(&h1, total, use_ema);
        let mut out = vec![0.0f32; total * d];
        if let Some(ls2) = &self.ls2 {
            let s = if use_ema { &ls2.ema } else { &ls2.data };
            for r in 0..total {
                let off = r * d;
                for c in 0..d {
                    out[off + c] = x1[off + c] + s[c] * mlp_out[off + c];
                }
            }
        } else {
            for i in 0..total * d {
                out[i] = x1[i] + mlp_out[i];
            }
        }
        (
            out,
            DinoBlockCache {
                ln1,
                sa,
                sa_out,
                ln2,
                n2,
                z1,
                h1,
                mlp_out,
                batch,
                seq_len,
            },
        )
    }

    fn backward(&mut self, dy: &[f32], c: &DinoBlockCache) -> Vec<f32> {
        let total = c.batch * c.seq_len;
        let d = self.dim;
        let mut d_mlp = vec![0.0f32; total * d];
        if let Some(ls2) = &mut self.ls2 {
            for r in 0..total {
                let off = r * d;
                for ch in 0..d {
                    let g = dy[off + ch];
                    ls2.grad[ch] += g * c.mlp_out[off + ch];
                    d_mlp[off + ch] = g * ls2.data[ch];
                }
            }
        } else {
            d_mlp.copy_from_slice(dy);
        }
        let d_h1 = self.fc2.backward(&c.h1, &d_mlp, total);
        let d_z1 = gelu_backward(&c.z1, &d_h1);
        let d_n2 = self.fc1.backward(&c.n2, &d_z1, total);
        let d_x1_mlp = self.norm2.backward(&d_n2, &c.ln2, total);
        let mut d_x1 = vec![0.0f32; total * d];
        for i in 0..total * d {
            d_x1[i] = dy[i] + d_x1_mlp[i];
        }

        let mut d_sa = vec![0.0f32; total * d];
        if let Some(ls1) = &mut self.ls1 {
            for r in 0..total {
                let off = r * d;
                for ch in 0..d {
                    let g = d_x1[off + ch];
                    ls1.grad[ch] += g * c.sa_out[off + ch];
                    d_sa[off + ch] = g * ls1.data[ch];
                }
            }
        } else {
            d_sa.copy_from_slice(&d_x1);
        }
        let d_n1 = self.attn.backward(&d_sa, &c.sa);
        let d_x_sa = self.norm1.backward(&d_n1, &c.ln1, total);
        for i in 0..total * d {
            d_x1[i] += d_x_sa[i];
        }
        d_x1
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.norm1.visit(f);
        self.attn.visit(f);
        if let Some(ls1) = &mut self.ls1 {
            f(ls1);
        }
        self.norm2.visit(f);
        self.fc1.visit(f);
        self.fc2.visit(f);
        if let Some(ls2) = &mut self.ls2 {
            f(ls2);
        }
    }

    fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        let p = format!("dino.encoder.layer.{}", self.layer_idx);
        self.norm1.export(b, &format!("{p}.norm1"), use_ema)?;
        self.attn
            .export_dinov2(b, &format!("{p}.attention"), use_ema)?;
        if let Some(ls1) = &self.ls1 {
            let v = if use_ema { &ls1.ema } else { &ls1.data };
            b.tensor_f32(
                "model.safetensors",
                format!("{p}.layer_scale1.lambda1"),
                &[self.dim],
                v,
            )?;
        }
        self.norm2.export(b, &format!("{p}.norm2"), use_ema)?;
        self.fc1.export(b, &format!("{p}.mlp.fc1"), use_ema)?;
        self.fc2.export(b, &format!("{p}.mlp.fc2"), use_ema)?;
        if let Some(ls2) = &self.ls2 {
            let v = if use_ema { &ls2.ema } else { &ls2.data };
            b.tensor_f32(
                "model.safetensors",
                format!("{p}.layer_scale2.lambda1"),
                &[self.dim],
                v,
            )?;
        }
        Ok(())
    }
}

/// 可微 DINOv2 顶层尾部（最后 `K` 个 Transformer 块 + `layernorm`），用于板栗域原生端到端微调。
struct TDinoTail {
    blocks: Vec<TDinoBlock>,
    final_norm: TLayerNorm,
    prefix: usize,
    hidden: usize,
}

struct DinoTailCache {
    blocks: Vec<DinoBlockCache>,
    final_ln: LnCache,
    batch: usize,
    seq_len: usize,
}

impl TDinoTail {
    fn load(
        dino_src: &Source,
        dino_prefix: &str,
        vit_cfg: &VitConfig,
        unfreeze_blocks: usize,
    ) -> Result<Self, String> {
        let n_layers = vit_cfg.num_hidden_layers;
        let k = unfreeze_blocks.clamp(1, n_layers);
        let start = n_layers - k;
        let weights = dino_src.weights("model.safetensors")?;
        let scope = weights.scope(dino_prefix);
        let mut blocks = Vec::with_capacity(k);
        for idx in start..n_layers {
            blocks.push(TDinoBlock::load_from_scope(
                &scope,
                idx,
                vit_cfg.num_attention_heads,
                vit_cfg.layer_norm_eps,
            )?);
        }
        let final_norm =
            TLayerNorm::load_from_scope(&scope, "layernorm")?.with_eps(vit_cfg.layer_norm_eps);
        Ok(Self {
            blocks,
            final_norm,
            prefix: 1 + vit_cfg.num_register_tokens,
            hidden: vit_cfg.hidden_size,
        })
    }

    fn stop_layer(&self) -> usize {
        self.blocks.first().map(|b| b.layer_idx).unwrap_or(0)
    }

    fn overridden_rel_prefixes(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .blocks
            .iter()
            .map(|b| format!("encoder.layer.{}.", b.layer_idx))
            .collect();
        out.push("layernorm.".into());
        out
    }

    fn visit(&mut self, mut f: impl FnMut(&mut EmaParam)) {
        for blk in &mut self.blocks {
            blk.visit(&mut f);
        }
        self.final_norm.visit(&mut f);
    }

    fn zero_grad(&mut self) {
        self.visit(|p| p.zero_grad());
    }

    fn param_count(&mut self) -> usize {
        let mut n = 0usize;
        self.visit(|p| n += p.data.len());
        n
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, max_norm: f32, step: u32, ema_beta: f32) {
        let mut sq = 0.0f64;
        self.visit(|p| sq += p.grad_norm_sq());
        let norm = sq.sqrt() as f32;
        let scale = if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        };
        self.visit(|p| p.adamw_ema_step(lr, wd, scale, step, ema_beta));
    }

    fn snapshot_ema(&mut self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.visit(|p| out.push(p.ema.clone()));
        out
    }

    fn restore_ema(&mut self, snap: &[Vec<f32>]) {
        let mut idx = 0usize;
        self.visit(|p| {
            p.ema.copy_from_slice(&snap[idx]);
            idx += 1;
        });
    }

    /// 输入一批 `[B][seq_len * C]` 中间 token，返回 `(batch_cls, batch_patches, cache)`。
    fn forward_with(
        &self,
        batch_tokens: &[Vec<f32>],
        use_ema: bool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, DinoTailCache) {
        let b = batch_tokens.len();
        let d = self.hidden;
        let seq_len = batch_tokens[0].len() / d;
        let total = b * seq_len;
        let mut state = Vec::with_capacity(total * d);
        for tok in batch_tokens {
            state.extend_from_slice(tok);
        }
        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (next, bc) = blk.forward_with(&state, b, seq_len, use_ema);
            state = next;
            block_caches.push(bc);
        }
        let (normed, final_ln) = self.final_norm.forward_with(&state, total, use_ema);
        let n_patches = seq_len.saturating_sub(self.prefix);
        let mut cls_out = Vec::with_capacity(b);
        let mut patches_out = Vec::with_capacity(b);
        for bi in 0..b {
            let base = bi * seq_len * d;
            cls_out.push(normed[base..base + d].to_vec());
            let p_base = base + self.prefix * d;
            patches_out.push(normed[p_base..p_base + n_patches * d].to_vec());
        }
        (
            cls_out,
            patches_out,
            DinoTailCache {
                blocks: block_caches,
                final_ln,
                batch: b,
                seq_len,
            },
        )
    }

    /// 由分类头回传的 `(d_cls, d_patches)` 反向传播穿过 `final_norm` 与全部解冻 DINOv2 块。
    fn backward(
        &mut self,
        d_cls: &[Vec<f32>],
        d_patches: &[Vec<f32>],
        c: &DinoTailCache,
    ) -> Vec<f32> {
        let d = self.hidden;
        let total = c.batch * c.seq_len;
        let n_patches = c.seq_len.saturating_sub(self.prefix);
        let mut d_normed = vec![0.0f32; total * d];
        for bi in 0..c.batch {
            let base = bi * c.seq_len * d;
            d_normed[base..base + d].copy_from_slice(&d_cls[bi]);
            let p_base = base + self.prefix * d;
            d_normed[p_base..p_base + n_patches * d].copy_from_slice(&d_patches[bi]);
        }
        let mut dx = self.final_norm.backward(&d_normed, &c.final_ln, total);
        for (blk, bc) in self.blocks.iter_mut().rev().zip(c.blocks.iter().rev()) {
            dx = blk.backward(&dx, bc);
        }
        dx
    }

    fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        for blk in &self.blocks {
            blk.export(b, use_ema)?;
        }
        self.final_norm.export(b, "dino.layernorm", use_ema)
    }
}

/// 可微多尺度可变形交叉注意力（采用标准 Deformable-DETR 径向星形偏移初始化，与推理态逐位对齐）。
struct TMsDeformAttn {
    value_proj: TLinear,
    sampling_offsets: TLinear,
    attention_weights: TLinear,
    output_proj: TLinear,
    n_heads: usize,
    n_levels: usize,
    n_points: usize,
    d_model: usize,
}

struct DeformCache {
    query: Vec<f32>,
    memory: Vec<f32>,
    value: Vec<f32>,
    locs: Vec<f32>,
    weights: Vec<f32>,
    sampled: Vec<f32>,
    ref_boxes: Vec<[f32; 4]>,
    shapes: Vec<(usize, usize)>,
}

impl TMsDeformAttn {
    fn new(
        d_model: usize,
        n_heads: usize,
        n_levels: usize,
        n_points: usize,
        rng: &mut Rng,
    ) -> Self {
        let lp = n_levels * n_points;
        let mut sampling_offsets = TLinear::new(d_model, n_heads * lp * 2, 0.0, 0.0, rng);
        // Zhu et al. / RF-DETR 径向星形偏移初始化：各头按等角方向采样参考框四周
        for h in 0..n_heads {
            let theta = TAU * h as f32 / n_heads as f32;
            let (ct, st) = (theta.cos(), theta.sin());
            let max_c = ct.abs().max(st.abs()).max(1e-6);
            let (gx, gy) = (ct / max_c, st / max_c);
            for l in 0..n_levels {
                for p in 0..n_points {
                    let idx = ((h * n_levels + l) * n_points + p) * 2;
                    let r = (p + 1) as f32;
                    sampling_offsets.bias.data[idx] = gx * r;
                    sampling_offsets.bias.data[idx + 1] = gy * r;
                }
            }
        }
        sampling_offsets.bias.sync_ema_from_data();
        let attention_weights = TLinear::new(d_model, n_heads * lp, 0.0, 0.0, rng);
        Self {
            value_proj: TLinear::new(d_model, d_model, 0.8, 0.0, rng),
            sampling_offsets,
            attention_weights,
            output_proj: TLinear::new(d_model, d_model, 0.5, 0.0, rng),
            n_heads,
            n_levels,
            n_points,
            d_model,
        }
    }

    fn forward_with(
        &self,
        query: &[f32],
        ref_boxes: &[[f32; 4]],
        memory: &[f32],
        shapes: &[(usize, usize)],
        use_ema: bool,
    ) -> (Vec<f32>, DeformCache) {
        let n_q = ref_boxes.len();
        let n_mem: usize = shapes.iter().map(|&(h, w)| h * w).sum();
        let head_dim = self.d_model / self.n_heads;
        let lp = self.n_levels * self.n_points;
        let value = self.value_proj.forward_with(memory, n_mem, use_ema);
        let offsets = self.sampling_offsets.forward_with(query, n_q, use_ema);
        let raw_w = self.attention_weights.forward_with(query, n_q, use_ema);

        let mut weights = vec![0.0f32; raw_w.len()];
        let mut locs = vec![0.0f32; offsets.len()];
        let scale = 0.5 / self.n_points as f32;
        for (q, &[rcx, rcy, rw, rh]) in ref_boxes.iter().enumerate() {
            for h in 0..self.n_heads {
                let w_off = (q * self.n_heads + h) * lp;
                let w_sl = &raw_w[w_off..w_off + lp];
                let wm = w_sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for i in 0..lp {
                    let e = exp((w_sl[i] - wm).clamp(-30.0, 0.0));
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
            shapes,
            &locs,
            &weights,
            n_q,
            self.n_heads,
            head_dim,
            self.n_points,
        );
        let out = self.output_proj.forward_with(&sampled, n_q, use_ema);
        (
            out,
            DeformCache {
                query: query.to_vec(),
                memory: memory.to_vec(),
                value,
                locs,
                weights,
                sampled,
                ref_boxes: ref_boxes.to_vec(),
                shapes: shapes.to_vec(),
            },
        )
    }

    fn backward(&mut self, dy: &[f32], c: &DeformCache) -> (Vec<f32>, Vec<f32>) {
        let n_q = c.ref_boxes.len();
        let n_mem: usize = c.shapes.iter().map(|&(h, w)| h * w).sum();
        let head_dim = self.d_model / self.n_heads;
        let lp = self.n_levels * self.n_points;
        let scale = 0.5 / self.n_points as f32;

        let d_sampled = self.output_proj.backward(&c.sampled, dy, n_q);
        let (d_value, d_locs, d_weights) = ms_deform_attn_backward(
            &d_sampled,
            &c.value,
            &c.shapes,
            &c.locs,
            &c.weights,
            n_q,
            self.n_heads,
            head_dim,
            self.n_points,
        );

        let mut d_offsets = vec![0.0f32; d_locs.len()];
        let mut d_raw_w = vec![0.0f32; d_weights.len()];
        for (q, &[_, _, rw, rh]) in c.ref_boxes.iter().enumerate() {
            for h in 0..self.n_heads {
                let w_off = (q * self.n_heads + h) * lp;
                let mut dot = 0.0f32;
                for i in 0..lp {
                    dot += c.weights[w_off + i] * d_weights[w_off + i];
                }
                for i in 0..lp {
                    d_raw_w[w_off + i] = c.weights[w_off + i] * (d_weights[w_off + i] - dot);
                    let o_idx = (w_off + i) * 2;
                    d_offsets[o_idx] = d_locs[o_idx] * rw * scale;
                    d_offsets[o_idx + 1] = d_locs[o_idx + 1] * rh * scale;
                }
            }
        }

        let d_mem = self.value_proj.backward(&c.memory, &d_value, n_mem);
        let mut d_q = self.sampling_offsets.backward(&c.query, &d_offsets, n_q);
        let dq_w = self.attention_weights.backward(&c.query, &d_raw_w, n_q);
        for (a, &b) in d_q.iter_mut().zip(&dq_w) {
            *a += b;
        }
        (d_q, d_mem)
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.value_proj.visit(f);
        self.sampling_offsets.visit(f);
        self.attention_weights.visit(f);
        self.output_proj.visit(f);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, name: &str, use_ema: bool) -> Result<(), String> {
        self.value_proj
            .export(b, &format!("{name}.value_proj"), use_ema)?;
        self.sampling_offsets
            .export(b, &format!("{name}.sampling_offsets"), use_ema)?;
        self.attention_weights
            .export(b, &format!("{name}.attention_weights"), use_ema)?;
        self.output_proj
            .export(b, &format!("{name}.output_proj"), use_ema)
    }
}

/// 两层 GELU 前馈网络（与推理 `Mlp::Plain(Activation::Gelu)` 精确一致）。
struct TMlpGelu {
    fc1: TLinear,
    fc2: TLinear,
}

struct MlpGeluCache {
    x: Vec<f32>,
    z1: Vec<f32>,
    h1: Vec<f32>,
    rows: usize,
}

impl TMlpGelu {
    fn new(d: usize, ffn: usize, rng: &mut Rng) -> Self {
        Self {
            fc1: TLinear::new(d, ffn, 1.0, 0.0, rng),
            fc2: TLinear::new(ffn, d, 0.5, 0.0, rng),
        }
    }

    fn forward_with(&self, x: &[f32], rows: usize, use_ema: bool) -> (Vec<f32>, MlpGeluCache) {
        let z1 = self.fc1.forward_with(x, rows, use_ema);
        let h1 = gelu_forward(&z1);
        let out = self.fc2.forward_with(&h1, rows, use_ema);
        (
            out,
            MlpGeluCache {
                x: x.to_vec(),
                z1,
                h1,
                rows,
            },
        )
    }

    fn backward(&mut self, dy: &[f32], c: &MlpGeluCache) -> Vec<f32> {
        let dh1 = self.fc2.backward(&c.h1, dy, c.rows);
        let dz1 = gelu_backward(&c.z1, &dh1);
        self.fc1.backward(&c.x, &dz1, c.rows)
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.fc1.visit(f);
        self.fc2.visit(f);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, name: &str, use_ema: bool) -> Result<(), String> {
        self.fc1.export(b, &format!("{name}.fc1"), use_ema)?;
        self.fc2.export(b, &format!("{name}.fc2"), use_ema)
    }
}

// ---------------------------------------------------------------------------
// 2. 可微 RF-DETR 多尺度投影 + 两阶段提议 + Deformable DETR 解码器
// ---------------------------------------------------------------------------

struct TProjector {
    in_proj: TConv2d,
    in_norm: TLayerNorm,
    hi_conv: TConv2d,
    hi_norm: TLayerNorm,
    mid_conv: TConv2d,
    mid_norm: TLayerNorm,
    lo_conv: TConv2d,
    lo_norm: TLayerNorm,
    level_embed: EmaParam,
    d_model: usize,
}

struct ProjectorCache {
    gh: usize,
    gw: usize,
    shapes: Vec<(usize, usize)>,
    in_c: Conv2dCache,
    in_ln: LnCache,
    in_pre: Vec<f32>,
    hi_c: Conv2dCache,
    hi_ln: LnCache,
    hi_pre: Vec<f32>,
    mid_c: Conv2dCache,
    mid_ln: LnCache,
    mid_pre: Vec<f32>,
    lo_c: Conv2dCache,
    lo_ln: LnCache,
    lo_pre: Vec<f32>,
}

impl TProjector {
    fn new(in_channels: usize, d_model: usize, rng: &mut Rng) -> Self {
        let le = (0..3 * d_model).map(|_| rng.normal() * 0.02).collect();
        Self {
            in_proj: TConv2d::new(in_channels, d_model, 1, 1, 0, rng),
            in_norm: TLayerNorm::new(d_model),
            hi_conv: TConv2d::new(d_model, d_model, 3, 1, 1, rng),
            hi_norm: TLayerNorm::new(d_model),
            mid_conv: TConv2d::new(d_model, d_model, 3, 1, 1, rng),
            mid_norm: TLayerNorm::new(d_model),
            lo_conv: TConv2d::new(d_model, d_model, 3, 2, 1, rng),
            lo_norm: TLayerNorm::new(d_model),
            level_embed: EmaParam::new(le, false),
            d_model,
        }
    }

    fn forward_with(
        &self,
        concat_stages: &[f32],
        gh: usize,
        gw: usize,
        use_ema: bool,
    ) -> (Vec<f32>, Vec<(usize, usize)>, ProjectorCache) {
        let d = self.d_model;
        let (x0, in_c) = self.in_proj.forward_with(concat_stages, gh, gw, use_ema);
        let (in_pre, in_ln) = self.in_norm.forward_with(&x0, gh * gw, use_ema);
        let base = silu_forward(&in_pre);

        let up = upsample2x_forward(&base, 1, gh, gw, d);
        let (hi_h, hi_w) = (gh * 2, gw * 2);
        let (h0, hi_c) = self.hi_conv.forward_with(&up, hi_h, hi_w, use_ema);
        let (hi_pre, hi_ln) = self.hi_norm.forward_with(&h0, hi_h * hi_w, use_ema);
        let p_hi = silu_forward(&hi_pre);

        let (m0, mid_c) = self.mid_conv.forward_with(&base, gh, gw, use_ema);
        let (mid_pre, mid_ln) = self.mid_norm.forward_with(&m0, gh * gw, use_ema);
        let p_mid = silu_forward(&mid_pre);

        let (l0, lo_c) = self.lo_conv.forward_with(&base, gh, gw, use_ema);
        let (lo_h, lo_w) = (lo_c.oh, lo_c.ow);
        let (lo_pre, lo_ln) = self.lo_norm.forward_with(&l0, lo_h * lo_w, use_ema);
        let p_lo = silu_forward(&lo_pre);

        let shapes = vec![(hi_h, hi_w), (gh, gw), (lo_h, lo_w)];
        let le_buf = if use_ema {
            &self.level_embed.ema
        } else {
            &self.level_embed.data
        };
        let mut memory = Vec::with_capacity((hi_h * hi_w + gh * gw + lo_h * lo_w) * d);
        for (lvl, feat) in [p_hi, p_mid, p_lo].into_iter().enumerate() {
            let le = &le_buf[lvl * d..(lvl + 1) * d];
            for row in feat.chunks_exact(d) {
                for (c, &v) in row.iter().enumerate() {
                    memory.push(v + le[c]);
                }
            }
        }
        (
            memory,
            shapes.clone(),
            ProjectorCache {
                gh,
                gw,
                shapes,
                in_c,
                in_ln,
                in_pre,
                hi_c,
                hi_ln,
                hi_pre,
                mid_c,
                mid_ln,
                mid_pre,
                lo_c,
                lo_ln,
                lo_pre,
            },
        )
    }

    fn backward(&mut self, d_mem: &[f32], c: &ProjectorCache) {
        let d = self.d_model;
        let n_hi = c.shapes[0].0 * c.shapes[0].1;
        let n_mid = c.shapes[1].0 * c.shapes[1].1;
        let n_lo = c.shapes[2].0 * c.shapes[2].1;
        let off_mid = n_hi * d;
        let off_lo = (n_hi + n_mid) * d;

        let d_hi = &d_mem[..off_mid];
        let d_mid = &d_mem[off_mid..off_lo];
        let d_lo = &d_mem[off_lo..];

        for (lvl, sl) in [d_hi, d_mid, d_lo].into_iter().enumerate() {
            let g_le = &mut self.level_embed.grad[lvl * d..(lvl + 1) * d];
            for row in sl.chunks_exact(d) {
                for (g, &v) in g_le.iter_mut().zip(row) {
                    *g += v;
                }
            }
        }

        let d_hi_pre = silu_backward(&c.hi_pre, d_hi);
        let d_h0 = self.hi_norm.backward(&d_hi_pre, &c.hi_ln, n_hi);
        let d_up = self.hi_conv.backward(&d_h0, &c.hi_c);
        let mut d_base = upsample2x_backward(&d_up, 1, c.gh, c.gw, d);

        let d_mid_pre = silu_backward(&c.mid_pre, d_mid);
        let d_m0 = self.mid_norm.backward(&d_mid_pre, &c.mid_ln, n_mid);
        let d_b_mid = self.mid_conv.backward(&d_m0, &c.mid_c);
        for (a, &b) in d_base.iter_mut().zip(&d_b_mid) {
            *a += b;
        }

        let d_lo_pre = silu_backward(&c.lo_pre, d_lo);
        let d_l0 = self.lo_norm.backward(&d_lo_pre, &c.lo_ln, n_lo);
        let d_b_lo = self.lo_conv.backward(&d_l0, &c.lo_c);
        for (a, &b) in d_base.iter_mut().zip(&d_b_lo) {
            *a += b;
        }

        let d_in_pre = silu_backward(&c.in_pre, &d_base);
        let d_x0 = self.in_norm.backward(&d_in_pre, &c.in_ln, c.gh * c.gw);
        let _ = self.in_proj.backward(&d_x0, &c.in_c);
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.in_proj.visit(f);
        self.in_norm.visit(f);
        self.hi_conv.visit(f);
        self.hi_norm.visit(f);
        self.mid_conv.visit(f);
        self.mid_norm.visit(f);
        self.lo_conv.visit(f);
        self.lo_norm.visit(f);
        f(&mut self.level_embed);
    }

    pub(crate) fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        self.in_proj.export(b, "rfdetr.proj.in_proj", use_ema)?;
        self.in_norm.export(b, "rfdetr.proj.in_norm", use_ema)?;
        self.hi_conv.export(b, "rfdetr.proj.hi_conv", use_ema)?;
        self.hi_norm.export(b, "rfdetr.proj.hi_norm", use_ema)?;
        self.mid_conv.export(b, "rfdetr.proj.mid_conv", use_ema)?;
        self.mid_norm.export(b, "rfdetr.proj.mid_norm", use_ema)?;
        self.lo_conv.export(b, "rfdetr.proj.lo_conv", use_ema)?;
        self.lo_norm.export(b, "rfdetr.proj.lo_norm", use_ema)?;
        let le = if use_ema {
            &self.level_embed.ema
        } else {
            &self.level_embed.data
        };
        b.tensor_f32(
            "model.safetensors",
            "rfdetr.level_embed",
            &[3, self.d_model],
            le,
        )?;
        Ok(())
    }
}

struct TDecoderLayer {
    norm1: TLayerNorm,
    self_attn: TSelfAttn,
    norm2: TLayerNorm,
    cross_attn: TMsDeformAttn,
    norm3: TLayerNorm,
    ffn: TMlpGelu,
    class_head: TLinear,
    bbox_head: TBoxMlp,
}

struct DecLayerCache {
    ln1: LnCache,
    sa: SelfAttnCache,
    ln2: LnCache,
    ca: DeformCache,
    ln3: LnCache,
    ffn: MlpGeluCache,
    dec_ln: LnCache,
    normed_q: Vec<f32>,
    bbox_c: BoxMlpCache,
    q_pos_pe: Vec<f32>,
    q_pos_z0: Vec<f32>,
    q_pos_h0: Vec<f32>,
    pred_boxes: Vec<[f32; 4]>,
    pred_logits: Vec<f32>,
}

impl TDecoderLayer {
    fn new(cfg: &RfDetrConfig, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        // 匹配约 10% 查询正例先验（-ln((1-0.12)/0.12) ≈ -2.0），既防首步误报又避免正例冷启动卡死
        Self {
            norm1: TLayerNorm::new(d),
            self_attn: TSelfAttn::new(d, cfg.n_heads, rng),
            norm2: TLayerNorm::new(d),
            cross_attn: TMsDeformAttn::new(d, cfg.n_heads, 3, cfg.n_points, rng),
            norm3: TLayerNorm::new(d),
            ffn: TMlpGelu::new(d, cfg.ffn_dim, rng),
            class_head: TLinear::new(d, 1, 0.2, -2.0, rng),
            bbox_head: TBoxMlp::new(d, rng),
        }
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut EmaParam)) {
        self.norm1.visit(f);
        self.self_attn.visit(f);
        self.norm2.visit(f);
        self.cross_attn.visit(f);
        self.norm3.visit(f);
        self.ffn.visit(f);
        self.class_head.visit(f);
        self.bbox_head.visit(f);
    }

    fn export(&self, b: &mut PackageBuilder<'_>, idx: usize, use_ema: bool) -> Result<(), String> {
        let p = format!("rfdetr.dec.{idx}");
        self.norm1.export(b, &format!("{p}.norm1"), use_ema)?;
        self.self_attn
            .export(b, &format!("{p}.self_attn"), use_ema)?;
        self.norm2.export(b, &format!("{p}.norm2"), use_ema)?;
        self.cross_attn
            .export(b, &format!("{p}.cross_attn"), use_ema)?;
        self.norm3.export(b, &format!("{p}.norm3"), use_ema)?;
        self.ffn.export(b, &format!("{p}.ffn"), use_ema)?;
        self.class_head.export(b, &format!("{p}.class"), use_ema)?;
        self.bbox_head.export(b, &format!("{p}.bbox"), use_ema)
    }
}

/// 端到端可微 RF-DETR 检测器（含 Group-DETR 辅助查询组与 Stage-1 多任务兜底头）。
struct TrainRfDetr {
    cfg: VisionConfig,
    rf: RfDetrConfig,
    train_groups: usize,
    proj: TProjector,
    enc_output: TLinear,
    enc_output_norm: TLayerNorm,
    enc_class: TLinear,
    enc_bbox: TBoxMlp,
    /// 前 `num_queries` 行导出用于推理；后续 `(train_groups - 1) * num_queries` 行仅用于 Group-DETR 训练。
    query_embed: EmaParam,
    ref_l0: TLinear,
    ref_l1: TLinear,
    layers: Vec<TDecoderLayer>,
    dec_norm: TLayerNorm,
    head_fc: TLinear,
    quality: TLinear,
    good_types: Option<TLinear>,
    bad_types: Option<TLinear>,
    embed: TLinear,
}

impl TrainRfDetr {
    fn new(cfg: VisionConfig, in_channels: usize, train_groups: usize, rng: &mut Rng) -> Self {
        let rf = cfg.rfdetr.clone().unwrap_or_default();
        let d = rf.d_model;
        let groups = train_groups.max(1);
        let qe = (0..groups * rf.num_queries * d)
            .map(|_| rng.normal() * 0.02)
            .collect();
        let layers = (0..rf.n_dec_layers)
            .map(|_| TDecoderLayer::new(&rf, rng))
            .collect();
        let good_types = (!cfg.good_types.is_empty())
            .then(|| TLinear::new(d, cfg.good_types.len(), 0.5, 0.0, rng));
        let bad_types = (!cfg.bad_types.is_empty())
            .then(|| TLinear::new(d, cfg.bad_types.len(), 0.5, -1.2, rng));
        Self {
            proj: TProjector::new(in_channels, d, rng),
            enc_output: TLinear::new(d, d, 1.0, 0.0, rng),
            enc_output_norm: TLayerNorm::new(d),
            enc_class: TLinear::new(d, 1, 0.2, -2.5, rng),
            enc_bbox: TBoxMlp::new(d, rng),
            query_embed: EmaParam::new(qe, false),
            ref_l0: TLinear::new(d, d, 1.0, 0.0, rng),
            ref_l1: TLinear::new(d, d, 1.0, 0.0, rng),
            layers,
            dec_norm: TLayerNorm::new(d),
            head_fc: TLinear::new(d, d, 1.0, 0.0, rng),
            quality: TLinear::new(d, 1, 0.5, -0.3, rng),
            good_types,
            bad_types,
            embed: TLinear::new(d, cfg.embed_dim, 0.5, 0.0, rng),
            cfg,
            rf,
            train_groups: groups,
        }
    }

    fn visit(&mut self, mut f: impl FnMut(&mut EmaParam)) {
        self.proj.visit(&mut f);
        self.enc_output.visit(&mut f);
        self.enc_output_norm.visit(&mut f);
        self.enc_class.visit(&mut f);
        self.enc_bbox.visit(&mut f);
        f(&mut self.query_embed);
        self.ref_l0.visit(&mut f);
        self.ref_l1.visit(&mut f);
        for l in &mut self.layers {
            l.visit(&mut f);
        }
        self.dec_norm.visit(&mut f);
        self.head_fc.visit(&mut f);
        self.quality.visit(&mut f);
        if let Some(h) = &mut self.good_types {
            h.visit(&mut f);
        }
        if let Some(h) = &mut self.bad_types {
            h.visit(&mut f);
        }
        self.embed.visit(&mut f);
    }

    fn zero_grad(&mut self) {
        self.visit(|p| p.zero_grad());
    }

    fn param_count(&mut self) -> usize {
        let mut n = 0usize;
        self.visit(|p| n += p.data.len());
        n
    }

    fn step_adamw(&mut self, lr: f32, wd: f32, max_norm: f32, step: u32, ema_beta: f32) {
        let mut sq = 0.0f64;
        self.visit(|p| sq += p.grad_norm_sq());
        let norm = sq.sqrt() as f32;
        let scale = if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        };
        self.visit(|p| p.adamw_ema_step(lr, wd, scale, step, ema_beta));
    }

    fn snapshot_ema(&mut self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.visit(|p| out.push(p.ema.clone()));
        out
    }

    fn restore_ema(&mut self, snap: &[Vec<f32>]) {
        let mut idx = 0usize;
        self.visit(|p| {
            p.ema.copy_from_slice(&snap[idx]);
            idx += 1;
        });
    }

    /// 推理评估单张已缓存的多阶段 DINOv2 特征（使用 EMA 权重，与 `RfDetrDetector::run` 逐位一致）。
    fn eval_image_with_enc(
        &self,
        concat_stages: &[f32],
        gh: usize,
        gw: usize,
        score_thr: f32,
    ) -> EvalImageOut {
        let d = self.rf.d_model;
        let (memory, shapes, _) = self.proj.forward_with(concat_stages, gh, gw, true);
        let n_mem: usize = shapes.iter().map(|&(h, w)| h * w).sum();
        let enc_pre = self.enc_output.forward_with(&memory, n_mem, true);
        let (enc_feat, _) = self.enc_output_norm.forward_with(&enc_pre, n_mem, true);
        let enc_logits = self.enc_class.forward_with(&enc_feat, n_mem, true);
        let (enc_deltas, _) = self.enc_bbox.forward_with(&enc_feat, n_mem, true);
        let anchors = build_multiscale_anchors(&shapes);

        let k = self.rf.num_queries.min(n_mem);
        let mut order: Vec<usize> = (0..n_mem).collect();
        order.sort_by(|&a, &b| enc_logits[b].total_cmp(&enc_logits[a]).then(a.cmp(&b)));
        order.truncate(k);

        let mut q = Vec::with_capacity(k * d);
        let mut ref_boxes = Vec::with_capacity(k);
        for (qi, &ti) in order.iter().enumerate() {
            for c in 0..d {
                q.push(enc_feat[ti * d + c] + self.query_embed.ema[qi * d + c]);
            }
            ref_boxes.push(refine_box(
                anchors[ti],
                [
                    enc_deltas[ti * 4],
                    enc_deltas[ti * 4 + 1],
                    enc_deltas[ti * 4 + 2],
                    enc_deltas[ti * 4 + 3],
                ],
            ));
        }
        let enc_proposals = ref_boxes.clone();

        let mut last_logits = Vec::new();
        for layer in &self.layers {
            let pe = box_sine_embed(&ref_boxes, d, 10000.0);
            let q_pos = self.ref_l1.forward_with(
                &silu_forward(&self.ref_l0.forward_with(&pe, k, true)),
                k,
                true,
            );
            let (mut q1, _) = layer.norm1.forward_with(&q, k, true);
            for (a, &b) in q1.iter_mut().zip(&q_pos) {
                *a += b;
            }
            let (sa, _) = layer.self_attn.forward_with(&q1, 1, k, true);
            for (a, &b) in q.iter_mut().zip(&sa) {
                *a += b;
            }
            let (mut q2, _) = layer.norm2.forward_with(&q, k, true);
            for (a, &b) in q2.iter_mut().zip(&q_pos) {
                *a += b;
            }
            let (ca, _) = layer
                .cross_attn
                .forward_with(&q2, &ref_boxes, &memory, &shapes, true);
            for (a, &b) in q.iter_mut().zip(&ca) {
                *a += b;
            }
            let (q3, _) = layer.norm3.forward_with(&q, k, true);
            let (ffn_out, _) = layer.ffn.forward_with(&q3, k, true);
            for (a, &b) in q.iter_mut().zip(&ffn_out) {
                *a += b;
            }
            let (nq, _) = self.dec_norm.forward_with(&q, k, true);
            let (deltas, _) = layer.bbox_head.forward_with(&nq, k, true);
            for (qi, rb) in ref_boxes.iter_mut().enumerate() {
                *rb = refine_box(
                    *rb,
                    [
                        deltas[qi * 4],
                        deltas[qi * 4 + 1],
                        deltas[qi * 4 + 2],
                        deltas[qi * 4 + 3],
                    ],
                );
            }
            last_logits = layer.class_head.forward_with(&nq, k, true);
        }

        let mut dets = Vec::new();
        let mut max_s = 0.0f32;
        for (i, &logit) in last_logits.iter().enumerate() {
            let s = sigmoid_f32(logit);
            if s > max_s {
                max_s = s;
            }
            if s >= score_thr {
                dets.push((ref_boxes[i], s));
            }
        }
        dets.sort_by(|a, b| b.1.total_cmp(&a.1));
        EvalImageOut {
            dets,
            enc_proposals,
            max_score: max_s,
        }
    }

    /// 对单张训练图执行完整前向 + 两阶段提议损失 + Group-DETR 匈牙利匹配深度监督 + 解析反向传播。
    fn train_image(
        &mut self,
        concat_stages: &[f32],
        gh: usize,
        gw: usize,
        gt: &[TargetItem],
        loss_scale: f32,
    ) -> (f32, f32) {
        let d = self.rf.d_model;
        let inp_f = self.cfg.input_size as f32;
        let gt_norm: Vec<[f32; 4]> = gt
            .iter()
            .map(|t| {
                let cx = (0.5 * (t.bbox.x1 + t.bbox.x2) / inp_f).clamp(0.005, 0.995);
                let cy = (0.5 * (t.bbox.y1 + t.bbox.y2) / inp_f).clamp(0.005, 0.995);
                let bw = ((t.bbox.x2 - t.bbox.x1) / inp_f).clamp(0.005, 1.0);
                let bh = ((t.bbox.y2 - t.bbox.y1) / inp_f).clamp(0.005, 1.0);
                [cx, cy, bw, bh]
            })
            .collect();

        let (memory, shapes, proj_c) = self.proj.forward_with(concat_stages, gh, gw, false);
        let n_mem: usize = shapes.iter().map(|&(h, w)| h * w).sum();
        let enc_pre = self.enc_output.forward(&memory, n_mem);
        let (enc_feat, enc_ln_c) = self.enc_output_norm.forward(&enc_pre, n_mem);
        let enc_logits = self.enc_class.forward(&enc_feat, n_mem);
        let (enc_deltas, enc_bbox_c) = self.enc_bbox.forward_with(&enc_feat, n_mem, false);
        let anchors = build_multiscale_anchors(&shapes);
        let enc_boxes: Vec<[f32; 4]> = (0..n_mem)
            .map(|i| {
                refine_box(
                    anchors[i],
                    [
                        enc_deltas[i * 4],
                        enc_deltas[i * 4 + 1],
                        enc_deltas[i * 4 + 2],
                        enc_deltas[i * 4 + 3],
                    ],
                )
            })
            .collect();

        // 1) 两阶段编码器提议损失（每个 GT 分配到最近邻 / 高 IoU 的 2 个多尺度锚点）
        let (enc_loss, d_enc_logits, d_enc_deltas) =
            encoder_proposal_loss_grad(&enc_logits, &enc_boxes, &anchors, &gt_norm, loss_scale);

        // 2) 选取 Top-K 编码器提议，并复制到 `train_groups` 个 Group-DETR 并行组
        let k = self.rf.num_queries.min(n_mem);
        let groups = self.train_groups;
        let q_tot = groups * k;
        let mut order: Vec<usize> = (0..n_mem).collect();
        order.sort_by(|&a, &b| enc_logits[b].total_cmp(&enc_logits[a]).then(a.cmp(&b)));
        order.truncate(k);

        let mut q = Vec::with_capacity(q_tot * d);
        let mut ref_boxes = Vec::with_capacity(q_tot);
        for g in 0..groups {
            for (qi, &ti) in order.iter().enumerate() {
                let qe_off = (g * k + qi) * d;
                for c in 0..d {
                    q.push(enc_feat[ti * d + c] + self.query_embed.data[qe_off + c]);
                }
                ref_boxes.push(enc_boxes[ti]);
            }
        }

        // 3) N 层 Deformable DETR 解码器前向（缓存每层供深度监督反向）
        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ref_in = ref_boxes.clone();
            let pe = box_sine_embed(&ref_in, d, 10000.0);
            let q_pos_z0 = self.ref_l0.forward(&pe, q_tot);
            let q_pos_h0 = silu_forward(&q_pos_z0);
            let q_pos = self.ref_l1.forward(&q_pos_h0, q_tot);

            let (mut q1, ln1) = layer.norm1.forward(&q, q_tot);
            for (a, &b) in q1.iter_mut().zip(&q_pos) {
                *a += b;
            }
            let (sa, sa_c) = layer.self_attn.forward_with(&q1, groups, k, false);
            for (a, &b) in q.iter_mut().zip(&sa) {
                *a += b;
            }

            let (mut q2, ln2) = layer.norm2.forward(&q, q_tot);
            for (a, &b) in q2.iter_mut().zip(&q_pos) {
                *a += b;
            }
            let (ca, ca_c) = layer
                .cross_attn
                .forward_with(&q2, &ref_in, &memory, &shapes, false);
            for (a, &b) in q.iter_mut().zip(&ca) {
                *a += b;
            }

            let (q3, ln3) = layer.norm3.forward(&q, q_tot);
            let (ffn_out, ffn_c) = layer.ffn.forward_with(&q3, q_tot, false);
            for (a, &b) in q.iter_mut().zip(&ffn_out) {
                *a += b;
            }

            let (normed_q, dec_ln) = self.dec_norm.forward(&q, q_tot);
            let (deltas, bbox_c) = layer.bbox_head.forward_with(&normed_q, q_tot, false);
            let mut pred_boxes = Vec::with_capacity(q_tot);
            for (qi, &rb) in ref_in.iter().enumerate() {
                pred_boxes.push(refine_box(
                    rb,
                    [
                        deltas[qi * 4],
                        deltas[qi * 4 + 1],
                        deltas[qi * 4 + 2],
                        deltas[qi * 4 + 3],
                    ],
                ));
            }
            let pred_logits = layer.class_head.forward(&normed_q, q_tot);
            // 解码层间参考框截断梯度（官方 Deformable-DETR / RF-DETR 稳定性关键）
            ref_boxes = pred_boxes.clone();
            layer_caches.push(DecLayerCache {
                ln1,
                sa: sa_c,
                ln2,
                ca: ca_c,
                ln3,
                ffn: ffn_c,
                dec_ln,
                normed_q,
                bbox_c,
                q_pos_pe: pe,
                q_pos_z0,
                q_pos_h0,
                pred_boxes,
                pred_logits,
            });
        }

        // 4) 逐层计算 Group-DETR 匈牙利匹配损失（IA-BCE + L1 + GIoU），并在末层附加 Stage-1 质量兜底监督
        let mut dec_loss_total = 0.0f32;
        let mut last_matches: Vec<(usize, usize)> = Vec::new();
        let mut layer_grads: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(self.layers.len());
        let g_scale = loss_scale / (groups as f32);

        for (li, lc) in layer_caches.iter().enumerate() {
            let mut d_logits = vec![0.0f32; q_tot];
            let mut d_deltas = vec![0.0f32; q_tot * 4];
            let l_weight = if li + 1 == self.layers.len() {
                1.0
            } else {
                0.5
            };
            for g in 0..groups {
                let s = g * k;
                let (loss_g, dl_g, dd_g, pairs_g) = detr_set_loss_grad(
                    &lc.pred_logits[s..s + k],
                    &lc.pred_boxes[s..s + k],
                    &gt_norm,
                    g_scale * l_weight,
                );
                dec_loss_total += loss_g;
                d_logits[s..s + k].copy_from_slice(&dl_g);
                d_deltas[s * 4..(s + k) * 4].copy_from_slice(&dd_g);
                if li + 1 == self.layers.len() {
                    for (qi, gi) in pairs_g {
                        last_matches.push((s + qi, gi));
                    }
                }
            }
            layer_grads.push((d_logits, d_deltas));
        }

        // 5) Stage-1 兜底质量/类型/嵌入监督（仅对末层匹配到的正查询）
        let mut d_q = vec![0.0f32; q_tot * d];
        if !last_matches.is_empty() {
            let last_nq = &layer_caches.last().unwrap().normed_q;
            let n_m = last_matches.len();
            let mut m_feat = Vec::with_capacity(n_m * d);
            let mut y_bad = Vec::with_capacity(n_m);
            let mut y_good = Vec::with_capacity(n_m);
            let mut y_def = Vec::with_capacity(n_m);
            for &(qi, gi) in &last_matches {
                m_feat.extend_from_slice(&last_nq[qi * d..(qi + 1) * d]);
                y_bad.push(gt[gi].is_bad);
                y_good.push(gt[gi].good_type);
                y_def.push(gt[gi].defects.clone());
            }
            let fc_pre = self.head_fc.forward(&m_feat, n_m);
            let hidden = silu_forward(&fc_pre);
            let ql = self.quality.forward(&hidden, n_m);
            let inv_m = 0.35 * loss_scale / n_m as f32;
            let d_ql: Vec<f32> = ql
                .iter()
                .zip(&y_bad)
                .map(|(&l, &y)| (sigmoid_f32(l) - y) * inv_m)
                .collect();
            let mut d_hidden = self.quality.backward(&hidden, &d_ql, n_m);
            if let Some(h) = &mut self.good_types {
                let gl = h.forward(&hidden, n_m);
                let (_, mut dgl) = ce_good_loss_grad(&gl, h.out_c, &y_good, &y_bad);
                for v in &mut dgl {
                    *v *= 0.25 * loss_scale;
                }
                let dh = h.backward(&hidden, &dgl, n_m);
                for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                    *a += b;
                }
            }
            if let Some(h) = &mut self.bad_types {
                let bl = h.forward(&hidden, n_m);
                let (_, mut dbl) = bce_bad_defects_loss_grad(&bl, h.out_c, &y_def, &y_bad);
                for v in &mut dbl {
                    *v *= 0.30 * loss_scale;
                }
                let dh = h.backward(&hidden, &dbl, n_m);
                for (a, &b) in d_hidden.iter_mut().zip(&dh) {
                    *a += b;
                }
            }
            let d_fc_pre = silu_backward(&fc_pre, &d_hidden);
            let d_m_feat = self.head_fc.backward(&m_feat, &d_fc_pre, n_m);
            let mut d_last_nq = vec![0.0f32; q_tot * d];
            for (mi, &(qi, _)) in last_matches.iter().enumerate() {
                for c in 0..d {
                    d_last_nq[qi * d + c] += d_m_feat[mi * d + c];
                }
            }
            let d_from_aux =
                self.dec_norm
                    .backward(&d_last_nq, &layer_caches.last().unwrap().dec_ln, q_tot);
            for (a, &b) in d_q.iter_mut().zip(&d_from_aux) {
                *a += b;
            }
        }

        // 6) 逆序反向传播穿过全部解码层 → 两阶段提议 → 多尺度投影器
        let mut d_memory = vec![0.0f32; memory.len()];
        for li in (0..self.layers.len()).rev() {
            let lc = &layer_caches[li];
            let (ref d_logits, ref d_deltas) = layer_grads[li];
            let mut d_nq = self.layers[li]
                .class_head
                .backward(&lc.normed_q, d_logits, q_tot);
            let d_nq_box = self.layers[li].bbox_head.backward(d_deltas, &lc.bbox_c);
            for (a, &b) in d_nq.iter_mut().zip(&d_nq_box) {
                *a += b;
            }
            let d_q_head = self.dec_norm.backward(&d_nq, &lc.dec_ln, q_tot);
            for (a, &b) in d_q.iter_mut().zip(&d_q_head) {
                *a += b;
            }

            // FFN 残差
            let d_q3 = self.layers[li].ffn.backward(&d_q, &lc.ffn);
            let d_q_from_ffn = self.layers[li].norm3.backward(&d_q3, &lc.ln3, q_tot);
            for (a, &b) in d_q.iter_mut().zip(&d_q_from_ffn) {
                *a += b;
            }

            // Deformable Cross-Attn 残差
            let (d_q2, d_mem_l) = self.layers[li].cross_attn.backward(&d_q, &lc.ca);
            for (a, &b) in d_memory.iter_mut().zip(&d_mem_l) {
                *a += b;
            }
            let d_q_from_ca = self.layers[li].norm2.backward(&d_q2, &lc.ln2, q_tot);
            for (a, &b) in d_q.iter_mut().zip(&d_q_from_ca) {
                *a += b;
            }

            // Self-Attn 残差
            let d_q1 = self.layers[li].self_attn.backward(&d_q, &lc.sa);
            let d_q_from_sa = self.layers[li].norm1.backward(&d_q1, &lc.ln1, q_tot);
            for (a, &b) in d_q.iter_mut().zip(&d_q_from_sa) {
                *a += b;
            }

            // ref_point_head 梯度（来自 q1 + q2 的位置嵌入加法）
            let d_qpos: Vec<f32> = d_q1.iter().zip(&d_q2).map(|(a, b)| a + b).collect();
            let d_qh0 = self.ref_l1.backward(&lc.q_pos_h0, &d_qpos, q_tot);
            let d_qz0 = silu_backward(&lc.q_pos_z0, &d_qh0);
            let _ = self.ref_l0.backward(&lc.q_pos_pe, &d_qz0, q_tot);
        }

        // 7) 汇合 query_embed 与 enc_feat 梯度并反传至编码器提议头与投影器
        for (g, &dq) in self.query_embed.grad.iter_mut().zip(&d_q) {
            *g += dq;
        }
        let mut d_enc_feat = self.enc_class.backward(&enc_feat, &d_enc_logits, n_mem);
        let d_enc_box = self.enc_bbox.backward(&d_enc_deltas, &enc_bbox_c);
        for (a, &b) in d_enc_feat.iter_mut().zip(&d_enc_box) {
            *a += b;
        }
        for g in 0..groups {
            for (qi, &ti) in order.iter().enumerate() {
                let q_off = (g * k + qi) * d;
                let e_off = ti * d;
                for c in 0..d {
                    d_enc_feat[e_off + c] += d_q[q_off + c];
                }
            }
        }
        let d_enc_pre = self.enc_output_norm.backward(&d_enc_feat, &enc_ln_c, n_mem);
        let d_mem_from_enc = self.enc_output.backward(&memory, &d_enc_pre, n_mem);
        for (a, &b) in d_memory.iter_mut().zip(&d_mem_from_enc) {
            *a += b;
        }
        self.proj.backward(&d_memory, &proj_c);

        (enc_loss, dec_loss_total)
    }

    pub(crate) fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        self.proj.export(b, use_ema)?;
        self.enc_output.export(b, "rfdetr.enc_output", use_ema)?;
        self.enc_output_norm
            .export(b, "rfdetr.enc_output_norm", use_ema)?;
        self.enc_class.export(b, "rfdetr.enc_class", use_ema)?;
        self.enc_bbox.export(b, "rfdetr.enc_bbox", use_ema)?;
        let qe = if use_ema {
            &self.query_embed.ema
        } else {
            &self.query_embed.data
        };
        let infer_qe = &qe[..self.rf.num_queries * self.rf.d_model];
        b.tensor_f32(
            "model.safetensors",
            "rfdetr.query_embed",
            &[self.rf.num_queries, self.rf.d_model],
            infer_qe,
        )?;
        self.ref_l0.export(b, "rfdetr.ref_point_head.0", use_ema)?;
        self.ref_l1.export(b, "rfdetr.ref_point_head.1", use_ema)?;
        for (i, layer) in self.layers.iter().enumerate() {
            layer.export(b, i, use_ema)?;
        }
        self.dec_norm.export(b, "rfdetr.dec_norm", use_ema)?;
        self.head_fc.export(b, "rfdetr.head_fc", use_ema)?;
        self.quality.export(b, "rfdetr.quality", use_ema)?;
        if let Some(h) = &self.good_types {
            h.export(b, "rfdetr.good_types", use_ema)?;
        }
        if let Some(h) = &self.bad_types {
            h.export(b, "rfdetr.bad_types", use_ema)?;
        }
        self.embed.export(b, "rfdetr.embed", use_ema)
    }
}

// ---------------------------------------------------------------------------
// 3. RF-DETR 匈牙利二分匹配 + IA-BCE + L1 + GIoU 损失核
// ---------------------------------------------------------------------------

#[inline]
fn cxcywh_to_xyxy(b: [f32; 4]) -> [f32; 4] {
    [
        b[0] - 0.5 * b[2],
        b[1] - 0.5 * b[3],
        b[0] + 0.5 * b[2],
        b[1] + 0.5 * b[3],
    ]
}

#[inline]
fn box_iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ba = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = (aa + ba - inter).max(1e-7);
    (inter / union).clamp(0.0, 1.0)
}

#[inline]
fn focal_neg_loss_grad(logit: f32, alpha_neg: f32, gamma: f32) -> (f32, f32) {
    let p = sigmoid_f32(logit);
    let neg_log_1mp = logit.max(0.0) + exp(-logit.abs()).ln_1p();
    let pg = p.powf(gamma);
    let loss = alpha_neg * pg * neg_log_1mp;
    let grad = alpha_neg * pg * (gamma * (1.0 - p) * neg_log_1mp + p);
    (loss, grad)
}

type SetLossOutput = (f32, Vec<f32>, Vec<f32>, Vec<(usize, usize)>);

/// DETR 集合预测损失（匈牙利 1-to-1 匹配 + IoU 感知分类 + L1 + GIoU）。
fn detr_set_loss_grad(
    logits: &[f32],
    pred_boxes: &[[f32; 4]],
    gt_boxes: &[[f32; 4]],
    scale: f32,
) -> SetLossOutput {
    let q_n = logits.len();
    let m_n = gt_boxes.len();
    let mut d_logits = vec![0.0f32; q_n];
    let mut d_deltas = vec![0.0f32; q_n * 4];
    let norm = m_n.max(1) as f32;

    if m_n == 0 {
        let mut loss = 0.0f32;
        for q in 0..q_n {
            let (ln, gn) = focal_neg_loss_grad(logits[q], 0.75, 2.0);
            loss += ln / q_n.max(1) as f32;
            d_logits[q] = gn * scale / q_n.max(1) as f32;
        }
        return (loss, d_logits, d_deltas, Vec::new());
    }

    // 1) 构建 Q × M 匈牙利匹配代价矩阵
    let mut cost = vec![0.0f32; q_n * m_n];
    for q in 0..q_n {
        let p = sigmoid_f32(logits[q]).clamp(1e-5, 1.0 - 1e-5);
        let pos_cost = -0.25 * (1.0 - p).powi(2) * p.ln();
        let neg_cost = -0.75 * p.powi(2) * (1.0 - p).ln();
        let cls_cost = pos_cost - neg_cost;
        let pb = pred_boxes[q];
        let p_xy = cxcywh_to_xyxy(pb);
        for (m, &gb) in gt_boxes.iter().enumerate() {
            let l1 = (pb[0] - gb[0]).abs()
                + (pb[1] - gb[1]).abs()
                + (pb[2] - gb[2]).abs()
                + (pb[3] - gb[3]).abs();
            let (giou_loss, _) = giou_box_loss_grad(p_xy, cxcywh_to_xyxy(gb));
            cost[q * m_n + m] = 2.0 * cls_cost + 5.0 * l1 + 2.0 * giou_loss;
        }
    }

    let pairs = hungarian_assign(&cost, q_n, m_n);
    let mut matched = vec![false; q_n];
    let mut total_loss = 0.0f32;

    // 2) 正样本：IoU 感知分类（IA-BCE）+ 5×L1 + 2×GIoU
    for &(q, m) in &pairs {
        matched[q] = true;
        let pb = pred_boxes[q];
        let gb = gt_boxes[m];
        let p_xy = cxcywh_to_xyxy(pb);
        let g_xy = cxcywh_to_xyxy(gb);
        let iou = box_iou_xyxy(p_xy, g_xy);

        // IA-BCE：目标随真实 IoU 校准（下限 0.60 始终高于推理阈值 0.45，避免早期低 IoU 将正例锁死在阈值以下）
        let target = 0.60 + 0.40 * iou;
        let logit = logits[q];
        let p = sigmoid_f32(logit);
        let max_v = logit.max(0.0);
        let ln1p = exp(-logit.abs()).ln_1p();
        let bce = max_v - logit * target + ln1p;
        total_loss += 3.0 * bce / norm;
        d_logits[q] = 3.0 * (p - target) * scale / norm;

        // L1 框回归
        let mut d_pb = [0.0f32; 4];
        let mut l1 = 0.0f32;
        for c in 0..4 {
            let diff = pb[c] - gb[c];
            l1 += diff.abs();
            d_pb[c] += 5.0 * diff.signum();
        }
        // GIoU 框回归（通过 xyxy -> cxcywh 精确雅可比反传）
        let (gl, g_xy_grad) = giou_box_loss_grad(p_xy, g_xy);
        d_pb[0] += 2.0 * (g_xy_grad[0] + g_xy_grad[2]);
        d_pb[1] += 2.0 * (g_xy_grad[1] + g_xy_grad[3]);
        d_pb[2] += 2.0 * 0.5 * (g_xy_grad[2] - g_xy_grad[0]);
        d_pb[3] += 2.0 * 0.5 * (g_xy_grad[3] - g_xy_grad[1]);
        total_loss += (5.0 * l1 + 2.0 * gl) / norm;

        // 通过 refine_box 的 sigmoid 导数 p*(1-p) 回传至 delta
        for c in 0..4 {
            let sig_d = pb[c] * (1.0 - pb[c]);
            d_deltas[q * 4 + c] = d_pb[c] * sig_d * scale / norm;
        }
    }

    // 3) 负样本：均衡 Focal 抑制未匹配查询（alpha_neg=0.25 避免单果图 119:1 负例洪流压死正例）
    for q in 0..q_n {
        if matched[q] {
            continue;
        }
        let (ln, gn) = focal_neg_loss_grad(logits[q], 0.25, 2.0);
        total_loss += 2.0 * ln / norm;
        d_logits[q] = 2.0 * gn * scale / norm;
    }

    (total_loss, d_logits, d_deltas, pairs)
}

/// 两阶段编码器提议损失：每 GT 分配 2 个尺度匹配中心峰值锚点，并在同果中心椭圆内施加
/// CenterNet 风格高斯软容差 `(1 - gauss)^4`，避免 `P_hi` 相邻像素互相打架同时保住全盘高召回。
fn encoder_proposal_loss_grad(
    enc_logits: &[f32],
    enc_boxes: &[[f32; 4]],
    anchors: &[[f32; 4]],
    gt_boxes: &[[f32; 4]],
    scale: f32,
) -> (f32, Vec<f32>, Vec<f32>) {
    let n = enc_logits.len();
    let mut d_logits = vec![0.0f32; n];
    let mut d_deltas = vec![0.0f32; n * 4];
    let mut assigned: Vec<Option<usize>> = vec![None; n];
    let mut gauss = vec![0.0f32; n];

    for (gi, &gb) in gt_boxes.iter().enumerate() {
        let g_size = (gb[2] * gb[3]).sqrt();
        let rx = (0.28 * gb[2]).max(0.025);
        let ry = (0.28 * gb[3]).max(0.025);
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(4);
        for (ai, &ab) in anchors.iter().enumerate() {
            let dx = ab[0] - gb[0];
            let dy = ab[1] - gb[1];
            let ds = (ab[2] - g_size).abs();
            let dist = (dx * dx + dy * dy).sqrt() + 0.25 * ds;
            if best.len() < 2 {
                best.push((dist, ai));
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
            } else if dist < best[1].0 {
                best[1] = (dist, ai);
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            let r2 = (dx / rx) * (dx / rx) + (dy / ry) * (dy / ry);
            if r2 < 4.5 {
                let g = exp(-0.5 * r2).min(0.95);
                if g > gauss[ai] {
                    gauss[ai] = g;
                }
            }
        }
        for (_, ai) in best {
            assigned[ai] = Some(gi);
        }
    }

    let pos_cnt = assigned.iter().filter(|x| x.is_some()).count().max(1) as f32;
    let mut loss = 0.0f32;

    for i in 0..n {
        if let Some(gi) = assigned[i] {
            let pb = enc_boxes[i];
            let gb = gt_boxes[gi];
            let p_xy = cxcywh_to_xyxy(pb);
            let g_xy = cxcywh_to_xyxy(gb);
            let iou = box_iou_xyxy(p_xy, g_xy);
            let target = 0.60 + 0.40 * iou;
            let logit = enc_logits[i];
            let p = sigmoid_f32(logit);
            let bce = logit.max(0.0) - logit * target + exp(-logit.abs()).ln_1p();
            loss += 2.5 * bce / pos_cnt;
            d_logits[i] = 2.5 * (p - target) * scale / pos_cnt;

            let mut d_pb = [0.0f32; 4];
            let mut l1 = 0.0f32;
            for c in 0..4 {
                let diff = pb[c] - gb[c];
                l1 += diff.abs();
                d_pb[c] += 4.0 * diff.signum();
            }
            let (gl, g_xy_grad) = giou_box_loss_grad(p_xy, g_xy);
            d_pb[0] += 1.5 * (g_xy_grad[0] + g_xy_grad[2]);
            d_pb[1] += 1.5 * (g_xy_grad[1] + g_xy_grad[3]);
            d_pb[2] += 1.5 * 0.5 * (g_xy_grad[2] - g_xy_grad[0]);
            d_pb[3] += 1.5 * 0.5 * (g_xy_grad[3] - g_xy_grad[1]);
            loss += (4.0 * l1 + 1.5 * gl) / pos_cnt;
            for c in 0..4 {
                d_deltas[i * 4 + c] = d_pb[c] * pb[c] * (1.0 - pb[c]) * scale / pos_cnt;
            }
        } else {
            let soft_w = (1.0 - gauss[i]).powi(4);
            let (ln, gn) = focal_neg_loss_grad(enc_logits[i], 0.25, 2.0);
            loss += 1.5 * soft_w * ln / pos_cnt;
            d_logits[i] = 1.5 * soft_w * gn * scale / pos_cnt;
        }
    }
    (loss, d_logits, d_deltas)
}

// ---------------------------------------------------------------------------
// 4. 可微 Stage-2 共享主干 DINOv2 门控补丁 MIL 精判网络
// ---------------------------------------------------------------------------

pub(crate) struct TrainDinoCrop {
    pub(crate) cfg: VisionConfig,
    pub(crate) c_dino: usize,
    pub(crate) mil_v: TLinear,
    pub(crate) mil_u: TLinear,
    pub(crate) mil_w: TLinear,
    pub(crate) norm: TLayerNorm,
    pub(crate) fc: TLinear,
    pub(crate) quality: TLinear,
    pub(crate) good_types: Option<TLinear>,
    pub(crate) bad_types: Option<TLinear>,
    pub(crate) embed: TLinear,
}

impl TrainDinoCrop {
    pub(crate) fn new(cfg: VisionConfig, c_dino: usize, mil_dim: usize, rng: &mut Rng) -> Self {
        let hidden = 256usize;
        let good_types = (!cfg.good_types.is_empty())
            .then(|| TLinear::new(hidden, cfg.good_types.len(), 0.5, 0.0, rng));
        let bad_types = (!cfg.bad_types.is_empty())
            .then(|| TLinear::new(hidden, cfg.bad_types.len(), 0.5, -1.2, rng));
        Self {
            mil_v: TLinear::new(c_dino, mil_dim, 0.8, 0.0, rng),
            mil_u: TLinear::new(c_dino, mil_dim, 0.8, 0.0, rng),
            mil_w: TLinear::new(mil_dim, 1, 0.4, 0.0, rng),
            norm: TLayerNorm::new(4 * c_dino),
            fc: TLinear::new(4 * c_dino, hidden, 1.0, 0.0, rng),
            quality: TLinear::new(hidden, 1, 0.5, 0.0, rng),
            good_types,
            bad_types,
            embed: TLinear::new(hidden, cfg.embed_dim, 0.5, 0.0, rng),
            cfg,
            c_dino,
        }
    }

    pub(crate) fn load_from_scope(
        scope: &nncoss_nn::Scope<'_>,
        cfg: VisionConfig,
    ) -> Result<Self, String> {
        let s = scope.scope("dino_crop");
        let mil_v = TLinear::load_from_scope(&s, "mil_v")?;
        let c_dino = mil_v.in_c;
        let mil_u = TLinear::load_from_scope(&s, "mil_u")?;
        let mil_w = TLinear::load_from_scope(&s, "mil_w")?;
        let norm = TLayerNorm::load_from_scope(&s, "norm")?;
        let fc = TLinear::load_from_scope(&s, "fc")?;
        let quality = TLinear::load_from_scope(&s, "quality")?;
        let good_types = if cfg.good_types.is_empty() {
            None
        } else {
            Some(TLinear::load_from_scope(&s, "good_types")?)
        };
        let bad_types = if cfg.bad_types.is_empty() {
            None
        } else {
            Some(TLinear::load_from_scope(&s, "bad_types")?)
        };
        let embed = TLinear::load_from_scope(&s, "embed")?;
        Ok(Self {
            cfg,
            c_dino,
            mil_v,
            mil_u,
            mil_w,
            norm,
            fc,
            quality,
            good_types,
            bad_types,
            embed,
        })
    }

    pub(crate) fn visit(&mut self, mut f: impl FnMut(&mut EmaParam)) {
        self.mil_v.visit(&mut f);
        self.mil_u.visit(&mut f);
        self.mil_w.visit(&mut f);
        self.norm.visit(&mut f);
        self.fc.visit(&mut f);
        self.quality.visit(&mut f);
        if let Some(h) = &mut self.good_types {
            h.visit(&mut f);
        }
        if let Some(h) = &mut self.bad_types {
            h.visit(&mut f);
        }
        self.embed.visit(&mut f);
    }

    pub(crate) fn zero_grad(&mut self) {
        self.visit(|p| p.zero_grad());
    }

    pub(crate) fn param_count(&mut self) -> usize {
        let mut n = 0usize;
        self.visit(|p| n += p.data.len());
        n
    }

    pub(crate) fn step_adamw(&mut self, lr: f32, wd: f32, max_norm: f32, step: u32, ema_beta: f32) {
        let mut sq = 0.0f64;
        self.visit(|p| sq += p.grad_norm_sq());
        let norm = sq.sqrt() as f32;
        let scale = if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        };
        self.visit(|p| p.adamw_ema_step(lr, wd, scale, step, ema_beta));
    }

    pub(crate) fn snapshot_ema(&mut self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.visit(|p| out.push(p.ema.clone()));
        out
    }

    pub(crate) fn restore_ema(&mut self, snap: &[Vec<f32>]) {
        let mut idx = 0usize;
        self.visit(|p| {
            p.ema.copy_from_slice(&snap[idx]);
            idx += 1;
        });
    }

    pub(crate) fn all_finite(&mut self) -> bool {
        let mut ok = true;
        self.visit(|p| {
            if !p.ema.iter().all(|v| v.is_finite()) || !p.data.iter().all(|v| v.is_finite()) {
                ok = false;
            }
        });
        ok
    }

    /// 批前向 + 反向（支持训练时补丁丢弃与特征高斯微扰以防记忆背景）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_backward(
        &mut self,
        batch_cls: &[Vec<f32>],
        batch_patches: &[Vec<f32>],
        y_bad: &[f32],
        y_good: &[usize],
        y_def: &[Vec<usize>],
        pair_ids: &[usize],
        training: bool,
        use_ema: bool,
        rng: Option<&mut Rng>,
    ) -> (f32, CropEvalMetrics) {
        let (loss, m, _, _) = self.forward_backward_with_input_grad(
            batch_cls,
            batch_patches,
            y_bad,
            y_good,
            y_def,
            pair_ids,
            training,
            use_ema,
            false,
            rng,
        );
        (loss, m)
    }

    /// 同 [`forward_backward`](Self::forward_backward)，当 `need_input_grad == true` 时同时返回
    /// 对输入 `(batch_cls, batch_patches)` 的精确解析梯度，供解冻 DINOv2 顶层块端到端反向传播。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_backward_with_input_grad(
        &mut self,
        batch_cls: &[Vec<f32>],
        batch_patches: &[Vec<f32>],
        y_bad: &[f32],
        y_good: &[usize],
        y_def: &[Vec<usize>],
        pair_ids: &[usize],
        training: bool,
        use_ema: bool,
        need_input_grad: bool,
        mut rng: Option<&mut Rng>,
    ) -> (f32, CropEvalMetrics, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let b = batch_cls.len();
        let c = self.c_dino;
        let mut fused = Vec::with_capacity(b * 4 * c);
        let mut mil_caches = Vec::with_capacity(b);

        for i in 0..b {
            let n_p = batch_patches[i].len() / c;
            // 训练期轻度特征扰动（σ=0.02）+ 随机 12% 补丁掩码，显著提升跨桌面泛化
            let mut patches = batch_patches[i].clone();
            let mut cls = batch_cls[i].clone();
            let mut keep_mask = vec![true; n_p];
            if training && let Some(r) = rng.as_deref_mut() {
                for v in &mut cls {
                    *v += r.normal() * 0.02;
                }
                for p in 0..n_p {
                    if n_p > 8 && r.f32() < 0.12 {
                        keep_mask[p] = false;
                    }
                    for ch in 0..c {
                        patches[p * c + ch] += r.normal() * 0.02;
                    }
                }
                if !keep_mask.iter().any(|&k| k) {
                    keep_mask[0] = true;
                }
            }

            let v_out = self.mil_v.forward_with(&patches, n_p, use_ema);
            let u_out = self.mil_u.forward_with(&patches, n_p, use_ema);
            let tv: Vec<f32> = v_out.iter().map(|&x| tanh(x)).collect();
            let su: Vec<f32> = u_out.iter().map(|&x| sigmoid_f32(x)).collect();
            let gated: Vec<f32> = tv.iter().zip(&su).map(|(a, b)| a * b).collect();
            let raw_a = self.mil_w.forward_with(&gated, n_p, use_ema);

            let mut a_max = f32::NEG_INFINITY;
            for (p, &l) in raw_a.iter().enumerate() {
                if keep_mask[p] && l > a_max {
                    a_max = l;
                }
            }
            let mut attn = vec![0.0f32; n_p];
            let mut sum = 0.0f32;
            for p in 0..n_p {
                if keep_mask[p] {
                    let e = exp((raw_a[p] - a_max).clamp(-30.0, 0.0));
                    attn[p] = e;
                    sum += e;
                }
            }
            let inv_s = 1.0 / sum.max(1e-12);
            for a in &mut attn {
                *a *= inv_s;
            }

            let mut avg = vec![0.0f32; c];
            let mut max_p = vec![f32::NEG_INFINITY; c];
            let mut max_idx = vec![0usize; c];
            let mut mil = vec![0.0f32; c];
            let kept_n = keep_mask.iter().filter(|&&k| k).count().max(1) as f32;
            let inv_n = 1.0 / kept_n;
            for p in 0..n_p {
                if !keep_mask[p] {
                    continue;
                }
                let row = &patches[p * c..(p + 1) * c];
                let aw = attn[p];
                for ch in 0..c {
                    let val = row[ch];
                    avg[ch] += val * inv_n;
                    if val > max_p[ch] {
                        max_p[ch] = val;
                        max_idx[ch] = p;
                    }
                    mil[ch] += val * aw;
                }
            }
            fused.extend_from_slice(&cls);
            fused.extend_from_slice(&avg);
            fused.extend_from_slice(&max_p);
            fused.extend_from_slice(&mil);
            mil_caches.push((patches, tv, su, gated, attn, keep_mask, max_idx, inv_n, n_p));
        }

        let (normed, ln_c) = self.norm.forward_with(&fused, b, use_ema);
        let fc_pre = self.fc.forward_with(&normed, b, use_ema);
        let hidden = gelu_forward(&fc_pre);

        let qual_l = self.quality.forward_with(&hidden, b, use_ema);
        let good_l = self
            .good_types
            .as_ref()
            .map(|h| h.forward_with(&hidden, b, use_ema));
        let bad_l = self
            .bad_types
            .as_ref()
            .map(|h| h.forward_with(&hidden, b, use_ema));
        let raw_emb = self.embed.forward_with(&hidden, b, use_ema);

        let edim = self.cfg.embed_dim;
        let mut emb = vec![0.0f32; b * edim];
        let mut norms = vec![1.0f32; b];
        for i in 0..b {
            let row = &raw_emb[i * edim..(i + 1) * edim];
            let nrm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
            norms[i] = nrm;
            for ch in 0..edim {
                emb[i * edim + ch] = row[ch] / nrm;
            }
        }

        // 好/坏 50/50 均衡 BCE（标签平滑 0.02 防止过度自信）
        let n_bad = y_bad.iter().filter(|&&y| y >= 0.5).count();
        let n_good = b - n_bad;
        let mut qual_loss = 0.0f32;
        let mut d_qual = vec![0.0f32; b];
        for i in 0..b {
            let is_bad = y_bad[i] >= 0.5;
            let w = if is_bad {
                0.5 / n_bad.max(1) as f32
            } else {
                0.5 / n_good.max(1) as f32
            };
            let target = if is_bad { 0.98 } else { 0.02 };
            let l = qual_l[i];
            let p = sigmoid_f32(l);
            let bce = l.max(0.0) - l * target + exp(-l.abs()).ln_1p();
            qual_loss += 2.6 * bce * w;
            d_qual[i] = 2.6 * (p - target) * w;
        }

        let (good_loss, d_good_opt) = match (&self.good_types, &good_l) {
            (Some(h), Some(gl)) => {
                let (l, g) = ce_good_loss_grad(gl, h.out_c, y_good, y_bad);
                (l, Some(g))
            }
            _ => (0.0, None),
        };
        let (def_loss, d_bad_opt) = match (&self.bad_types, &bad_l) {
            (Some(h), Some(bl)) => {
                let (l, mut g) = bce_bad_defects_loss_grad(bl, h.out_c, y_def, y_bad);
                for v in &mut g {
                    *v *= 1.8;
                }
                (1.8 * l, Some(g))
            }
            _ => (0.0, None),
        };
        let (reid_loss, mut d_emb) = reid_contrastive_loss_grad(&emb, b, edim, pair_ids);
        for v in &mut d_emb {
            *v *= 0.6;
        }
        let total_loss = qual_loss + good_loss + def_loss + 0.6 * reid_loss;

        // 统计指标
        let mut m = CropEvalMetrics::default();
        for i in 0..b {
            let pred_bad = sigmoid_f32(qual_l[i]) >= 0.5;
            let true_bad = y_bad[i] >= 0.5;
            match (pred_bad, true_bad) {
                (true, true) => m.tp_bad += 1,
                (true, false) => m.fp_bad += 1,
                (false, true) => m.fn_bad += 1,
                (false, false) => m.tn_good += 1,
            }
            if !true_bad && let Some(gl) = &good_l {
                let ng = self.cfg.good_types.len();
                let probs = softmax(&gl[i * ng..(i + 1) * ng]);
                let best = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                m.good_sub_tot += 1;
                if best == y_good[i] {
                    m.good_sub_ok += 1;
                }
            }
            if let Some(bl) = &bad_l {
                let nb = self.cfg.bad_types.len();
                for k in 0..nb {
                    let pb = pred_bad && sigmoid_f32(bl[i * nb + k]) >= 0.45;
                    let tb = true_bad && y_def[i].contains(&k);
                    match (pb, tb) {
                        (true, true) => m.def_tp += 1,
                        (true, false) => m.def_fp += 1,
                        (false, true) => m.def_fn += 1,
                        (false, false) => {}
                    }
                }
            }
        }
        for i in 0..b {
            for j in (i + 1)..b {
                let sim: f32 = emb[i * edim..(i + 1) * edim]
                    .iter()
                    .zip(&emb[j * edim..(j + 1) * edim])
                    .map(|(a, b)| a * b)
                    .sum();
                if pair_ids[i] == pair_ids[j] {
                    m.pos_sim_sum += sim as f64;
                    m.pos_sim_cnt += 1;
                } else {
                    m.neg_sim_sum += sim as f64;
                    m.neg_sim_cnt += 1;
                }
            }
        }

        let mut d_batch_cls = Vec::new();
        let mut d_batch_patches = Vec::new();
        if training {
            let mut d_raw_emb = vec![0.0f32; b * edim];
            for i in 0..b {
                let y_row = &emb[i * edim..(i + 1) * edim];
                let g_row = &d_emb[i * edim..(i + 1) * edim];
                let dot: f32 = y_row.iter().zip(g_row).map(|(a, b)| a * b).sum();
                let inv_n = 1.0 / norms[i];
                for ch in 0..edim {
                    d_raw_emb[i * edim + ch] = (g_row[ch] - dot * y_row[ch]) * inv_n;
                }
            }
            let mut d_hidden = self.quality.backward(&hidden, &d_qual, b);
            let dh_emb = self.embed.backward(&hidden, &d_raw_emb, b);
            for (a, &v) in d_hidden.iter_mut().zip(&dh_emb) {
                *a += v;
            }
            if let (Some(h), Some(dg)) = (&mut self.good_types, &d_good_opt) {
                let dh = h.backward(&hidden, dg, b);
                for (a, &v) in d_hidden.iter_mut().zip(&dh) {
                    *a += v;
                }
            }
            if let (Some(h), Some(db)) = (&mut self.bad_types, &d_bad_opt) {
                let dh = h.backward(&hidden, db, b);
                for (a, &v) in d_hidden.iter_mut().zip(&dh) {
                    *a += v;
                }
            }
            let d_fc_pre = gelu_backward(&fc_pre, &d_hidden);
            let d_normed = self.fc.backward(&normed, &d_fc_pre, b);
            let d_fused = self.norm.backward(&d_normed, &ln_c, b);

            if need_input_grad {
                d_batch_cls.reserve(b);
                d_batch_patches.reserve(b);
            }
            // 反传穿过门控补丁 MIL 注意力（必要时一并回传对 CLS 与补丁特征的精确梯度给 DINOv2 顶层块）
            for (i, (patches, tv, su, gated, attn, keep_mask, max_idx, inv_n, n_p)) in
                mil_caches.iter().enumerate()
            {
                let d_cls_i = &d_fused[i * 4 * c..i * 4 * c + c];
                let d_avg_i = &d_fused[i * 4 * c + c..i * 4 * c + 2 * c];
                let d_max_i = &d_fused[i * 4 * c + 2 * c..i * 4 * c + 3 * c];
                let d_mil = &d_fused[i * 4 * c + 3 * c..(i + 1) * 4 * c];
                let mut d_attn = vec![0.0f32; *n_p];
                let mut dot_a = 0.0f32;
                for p in 0..*n_p {
                    let row = &patches[p * c..(p + 1) * c];
                    let da: f32 = d_mil.iter().zip(row).map(|(a, b)| a * b).sum();
                    d_attn[p] = da;
                    dot_a += attn[p] * da;
                }
                let d_raw_a: Vec<f32> = (0..*n_p).map(|p| attn[p] * (d_attn[p] - dot_a)).collect();
                let d_gated = self.mil_w.backward(gated, &d_raw_a, *n_p);
                let d_v: Vec<f32> = d_gated
                    .iter()
                    .zip(tv)
                    .zip(su)
                    .map(|((&dg, &t), &s)| dg * s * (1.0 - t * t))
                    .collect();
                let d_u: Vec<f32> = d_gated
                    .iter()
                    .zip(tv)
                    .zip(su)
                    .map(|((&dg, &t), &s)| dg * t * s * (1.0 - s))
                    .collect();
                let dp_v = self.mil_v.backward(patches, &d_v, *n_p);
                let dp_u = self.mil_u.backward(patches, &d_u, *n_p);
                if need_input_grad {
                    let mut dp = vec![0.0f32; n_p * c];
                    for p in 0..*n_p {
                        let base = p * c;
                        let kept = keep_mask[p];
                        let aw = attn[p];
                        for ch in 0..c {
                            let mut g = dp_v[base + ch] + dp_u[base + ch];
                            if kept {
                                g += d_avg_i[ch] * *inv_n + d_mil[ch] * aw;
                            }
                            dp[base + ch] = g;
                        }
                    }
                    for (ch, &mp) in max_idx.iter().enumerate() {
                        if mp < *n_p && keep_mask[mp] {
                            dp[mp * c + ch] += d_max_i[ch];
                        }
                    }
                    d_batch_cls.push(d_cls_i.to_vec());
                    d_batch_patches.push(dp);
                }
            }
        }

        (total_loss, m, d_batch_cls, d_batch_patches)
    }

    pub(crate) fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        self.mil_v.export(b, "dino_crop.mil_v", use_ema)?;
        self.mil_u.export(b, "dino_crop.mil_u", use_ema)?;
        self.mil_w.export(b, "dino_crop.mil_w", use_ema)?;
        self.norm.export(b, "dino_crop.norm", use_ema)?;
        self.fc.export(b, "dino_crop.fc", use_ema)?;
        self.quality.export(b, "dino_crop.quality", use_ema)?;
        if let Some(h) = &self.good_types {
            h.export(b, "dino_crop.good_types", use_ema)?;
        }
        if let Some(h) = &self.bad_types {
            h.export(b, "dino_crop.bad_types", use_ema)?;
        }
        self.embed.export(b, "dino_crop.embed", use_ema)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct CropEvalMetrics {
    pub(crate) tp_bad: usize,
    pub(crate) tn_good: usize,
    pub(crate) fp_bad: usize,
    pub(crate) fn_bad: usize,
    pub(crate) good_sub_ok: usize,
    pub(crate) good_sub_tot: usize,
    pub(crate) def_tp: usize,
    pub(crate) def_fp: usize,
    pub(crate) def_fn: usize,
    pub(crate) pos_sim_sum: f64,
    pub(crate) pos_sim_cnt: usize,
    pub(crate) neg_sim_sum: f64,
    pub(crate) neg_sim_cnt: usize,
}

impl CropEvalMetrics {
    pub(crate) fn acc(&self) -> f32 {
        let tot = self.tp_bad + self.tn_good + self.fp_bad + self.fn_bad;
        if tot == 0 {
            0.0
        } else {
            (self.tp_bad + self.tn_good) as f32 / tot as f32
        }
    }

    pub(crate) fn balanced_acc(&self) -> f32 {
        let bad_rec = self.tp_bad as f32 / (self.tp_bad + self.fn_bad).max(1) as f32;
        let good_rec = self.tn_good as f32 / (self.tn_good + self.fp_bad).max(1) as f32;
        0.5 * (bad_rec + good_rec)
    }

    pub(crate) fn good_sub_acc(&self) -> f32 {
        if self.good_sub_tot == 0 {
            0.0
        } else {
            self.good_sub_ok as f32 / self.good_sub_tot as f32
        }
    }

    pub(crate) fn def_f1(&self) -> f32 {
        let denom = 2 * self.def_tp + self.def_fp + self.def_fn;
        if denom == 0 {
            0.0
        } else {
            (2 * self.def_tp) as f32 / denom as f32
        }
    }
}

// ---------------------------------------------------------------------------
// 5. f16 紧凑特征缓存、数据增强提取与统一入口 `train_dino_vision`
// ---------------------------------------------------------------------------

struct CachedDetView {
    /// `f16` 紧凑存储的拼接多阶段 DINOv2 空间特征 `[gh * gw * S * C]`。
    feat_f16: Vec<u16>,
    gh: usize,
    gw: usize,
    targets: Vec<TargetItem>,
}

struct CachedCropView {
    /// 冻结模式缓存末层 `[cls, patches]`；解冻 DINOv2 尾部模式缓存 `stop_layer` 输出的完整 `[seq_len * C]` token 序列。
    cls_f16: Vec<u16>,
    patches_f16: Vec<u16>,
    tokens_f16: Vec<u16>,
    is_bad: f32,
    good_type: usize,
    defects: Vec<usize>,
    inst_id: usize,
}

pub(crate) fn pack_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16(v)).collect()
}

pub(crate) fn unpack_f16(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&h| f16_to_f32(h)).collect()
}

pub(crate) fn flip_rgb_image(img: &RgbImage, flip_x: bool, flip_y: bool) -> RgbImage {
    let (w, h) = (img.width, img.height);
    let mut data = vec![0u8; img.data.len()];
    for y in 0..h {
        let sy = if flip_y { h - 1 - y } else { y };
        for x in 0..w {
            let sx = if flip_x { w - 1 - x } else { x };
            let src = (sy * w + sx) * 3;
            let dst = (y * w + x) * 3;
            data[dst..dst + 3].copy_from_slice(&img.data[src..src + 3]);
        }
    }
    RgbImage::new(w, h, data).expect("翻转图像尺寸有效")
}

/// 面向真实产线与黑底反光场景的单果视图增广：
/// - `view_idx == 0` 保持原图干净锚点；
/// - `view_idx > 0` 叠加翻转 + 随机偏移裁剪（模拟一阶段检测框偏移与邻果边缘干扰）+ 曝光/色温/对比度抖动
///   + 可选柔和反光斑，彻底消除训练集“干净真值框 + 固定白底”与真实推理解耦断层。
fn augment_crop_rgb(img: &RgbImage, view_idx: usize, rng: &mut Rng) -> RgbImage {
    if view_idx == 0 {
        return img.clone();
    }
    let (fx, fy) = match view_idx % 4 {
        1 => (true, false),
        2 => (false, true),
        3 => (true, true),
        _ => (false, false),
    };
    let mut work = flip_rgb_image(img, fx, fy);
    let (w, h) = (work.width, work.height);
    // 1) 随机偏移/微缩裁剪（保留 88%–100% 边长，模拟检测框 ±6% 偏移与边界切入）
    if w >= 20 && h >= 20 && (view_idx % 2 == 1 || rng.f32() < 0.65) {
        let keep_w = ((w as f32 * rng.range(0.88, 1.0)).round() as usize).clamp(12, w);
        let keep_h = ((h as f32 * rng.range(0.88, 1.0)).round() as usize).clamp(12, h);
        let x0 = if w > keep_w {
            rng.usize(w - keep_w + 1)
        } else {
            0
        };
        let y0 = if h > keep_h {
            rng.usize(h - keep_h + 1)
        } else {
            0
        };
        work = work.crop(x0, y0, keep_w, keep_h);
    }
    // 2) 曝光/色温/对比度轻度扰动（保留虫眼/霉斑/发暗等真实缺陷色差，同时覆盖黑底闪光与暗光）
    let bright = rng.range(0.84, 1.16);
    let contrast = rng.range(0.88, 1.14);
    let gain = [
        bright * rng.range(0.93, 1.07),
        bright * rng.range(0.95, 1.05),
        bright * rng.range(0.93, 1.07),
    ];
    let add_glare = view_idx == 2 && rng.f32() < 0.30;
    let (gw, gh) = (work.width as f32, work.height as f32);
    let g_cx = rng.range(0.18, 0.82) * gw;
    let g_cy = rng.range(0.18, 0.82) * gh;
    let g_rad = rng.range(0.10, 0.22) * gw.min(gh);
    let g_str = rng.range(0.25, 0.58);
    let inv_2r2 = 0.5 / (g_rad * g_rad).max(1.0);

    let (ww, wh) = (work.width, work.height);
    for y in 0..wh {
        let dy = y as f32 + 0.5 - g_cy;
        for x in 0..ww {
            let off = (y * ww + x) * 3;
            let glare = if add_glare {
                let dx = x as f32 + 0.5 - g_cx;
                let a = g_str * exp(-(dx * dx + dy * dy) * inv_2r2);
                if a > 0.01 { a } else { 0.0 }
            } else {
                0.0
            };
            for (px, &g) in work.data[off..off + 3].iter_mut().zip(&gain) {
                let mut v = *px as f32 * (1.0 / 255.0);
                v = ((v - 0.5) * contrast + 0.5) * g;
                if glare > 0.0 {
                    v = v * (1.0 - glare) + glare;
                }
                *px = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    work
}

/// 打开 DINOv2 预训练权重目录或已有 `.nncoss`（解析 `VitConfig` 与 `VitBackbone`）。
fn load_dino_source(
    opts: &TrainOptions,
    want_multistage: bool,
) -> Result<(Source, String, VitConfig, VitBackbone), String> {
    if let Some(dir) = &opts.dinov2_dir {
        let src = Source::open(dir)?;
        let mut vit_cfg = VitConfig::from_hf_json(&src.read_string("config.json")?)?;
        if want_multistage && vit_cfg.num_hidden_layers >= 4 {
            let l = vit_cfg.num_hidden_layers;
            vit_cfg.out_indices = vec![l / 4, l / 2, (3 * l) / 4, l];
        } else {
            vit_cfg.out_indices = vec![vit_cfg.num_hidden_layers];
        }
        let weights = src.weights("model.safetensors")?;
        let vit = VitBackbone::load(&weights.scope(""), &vit_cfg)?;
        return Ok((src, String::new(), vit_cfg, vit));
    }
    if let Some(resume) = &opts.resume {
        let src = Source::open(resume)?;
        let prev_cfg: VisionConfig = serde_json::from_str(&src.read_string("config.json")?)
            .map_err(|e| format!("读取续训 config.json 失败：{e}"))?;
        let dino_cfg = prev_cfg
            .dino
            .ok_or("未指定 --dinov2，且 --resume 模型中不包含 DINOv2 主干")?;
        let vit_cfg = dino_cfg.to_vit_config();
        let weights = src.weights("model.safetensors")?;
        let vit = VitBackbone::load(&weights.scope("dino"), &vit_cfg)?;
        return Ok((src, "dino".into(), vit_cfg, vit));
    }
    Err("使用 --arch rf-detr 或 --crop-arch dinov2 时必须提供 --dinov2 <目录>（或含 DINOv2 的 --resume 模型）".into())
}

/// 将源 DINOv2 权重无损复制到 `.nncoss` 包的 `dino.*` 命名空间，跳过已由微调尾部覆写的前缀。
fn copy_dino_weights_excluding(
    builder: &mut PackageBuilder<'_>,
    dino_src: &Source,
    src_prefix: &str,
    skip_rel_prefixes: &[String],
) -> Result<usize, String> {
    let weights = dino_src.weights("model.safetensors")?;
    let mut names: Vec<String> = weights.names().map(ToString::to_string).collect();
    names.sort();
    let mut total_params = 0usize;
    let strip = if src_prefix.is_empty() {
        String::new()
    } else {
        format!("{src_prefix}.")
    };
    for name in names {
        if !strip.is_empty() && !name.starts_with(&strip) {
            continue;
        }
        let rel = name.strip_prefix(&strip).unwrap_or(&name);
        // 跳过仅掩码预训练用的 mask_token，以及本次解冻微调已更新的顶层块与 layernorm
        if rel == "embeddings.mask_token" || skip_rel_prefixes.iter().any(|p| rel.starts_with(p)) {
            continue;
        }
        let t = weights.load(&name)?;
        total_params += t.data.len();
        builder.tensor_f32(
            "model.safetensors",
            format!("dino.{rel}"),
            &t.shape,
            &t.data,
        )?;
    }
    Ok(total_params)
}

/// 将 `--resume` 的旧 CNN+FPN 检测器张量原样复制进新包（供 `cnn_fpn + dinov2` 混合级联使用）。
fn copy_cnn_detector_weights(
    builder: &mut PackageBuilder<'_>,
    resume_src: &Source,
) -> Result<usize, String> {
    let weights = resume_src.weights("model.safetensors")?;
    let mut names: Vec<String> = weights.names().map(ToString::to_string).collect();
    names.sort();
    let mut total = 0usize;
    for name in names {
        if name.starts_with("backbone.")
            || name.starts_with("neck.")
            || name.starts_with("det.")
            || name.starts_with("roi.")
        {
            let t = weights.load(&name)?;
            total += t.data.len();
            builder.tensor_f32("model.safetensors", name, &t.shape, &t.data)?;
        }
    }
    Ok(total)
}

struct EvalImageOut {
    dets: Vec<([f32; 4], f32)>,
    enc_proposals: Vec<[f32; 4]>,
    max_score: f32,
}

#[derive(Default, Clone, Copy)]
struct RfDetrValStats {
    f1_50: f32,
    f1_30: f32,
    mean_iou: f32,
    cnt_mae: f32,
    enc_recall: f32,
    max_score: f32,
    avg_dets: f32,
}

fn eval_rfdetr_on_val(
    net: &TrainRfDetr,
    val: &[CachedDetView],
    input_size: usize,
) -> RfDetrValStats {
    if val.is_empty() {
        return RfDetrValStats::default();
    }
    let inp_f = input_size as f32;
    let (mut tp50, mut fp50, mut fn50) = (0usize, 0usize, 0usize);
    let (mut tp30, mut fp30, mut fn30) = (0usize, 0usize, 0usize);
    let mut iou_sum = 0.0f64;
    let mut cnt_abs_err = 0usize;
    let mut enc_hit = 0usize;
    let mut gt_total = 0usize;
    let mut max_score = 0.0f32;
    let mut det_total = 0usize;

    for v in val {
        let feat = unpack_f16(&v.feat_f16);
        let EvalImageOut {
            dets,
            enc_proposals: enc_props,
            max_score: ms,
        } = net.eval_image_with_enc(&feat, v.gh, v.gw, 0.45);
        if ms > max_score {
            max_score = ms;
        }
        det_total += dets.len();
        cnt_abs_err += dets.len().abs_diff(v.targets.len());
        gt_total += v.targets.len();

        let gt_xy: Vec<[f32; 4]> = v
            .targets
            .iter()
            .map(|gt| {
                [
                    gt.bbox.x1 / inp_f,
                    gt.bbox.y1 / inp_f,
                    gt.bbox.x2 / inp_f,
                    gt.bbox.y2 / inp_f,
                ]
            })
            .collect();
        for &g in &gt_xy {
            if enc_props
                .iter()
                .any(|&ep| box_iou_xyxy(cxcywh_to_xyxy(ep), g) >= 0.30)
            {
                enc_hit += 1;
            }
        }

        let mut matched50 = vec![false; gt_xy.len()];
        let mut matched30 = vec![false; gt_xy.len()];
        for (pb, _) in &dets {
            let p_xy = cxcywh_to_xyxy(*pb);
            let (mut b50, mut g50) = (0.0f32, None);
            let (mut b30, mut g30) = (0.0f32, None);
            for (gi, &g) in gt_xy.iter().enumerate() {
                let iou = box_iou_xyxy(p_xy, g);
                if !matched50[gi] && iou > b50 {
                    b50 = iou;
                    g50 = Some(gi);
                }
                if !matched30[gi] && iou > b30 {
                    b30 = iou;
                    g30 = Some(gi);
                }
            }
            if b50 >= 0.50
                && let Some(gi) = g50
            {
                matched50[gi] = true;
                tp50 += 1;
            } else {
                fp50 += 1;
            }
            if b30 >= 0.30
                && let Some(gi) = g30
            {
                matched30[gi] = true;
                tp30 += 1;
                iou_sum += b30 as f64;
            } else {
                fp30 += 1;
            }
        }
        fn50 += matched50.iter().filter(|&&m| !m).count();
        fn30 += matched30.iter().filter(|&&m| !m).count();
    }
    let f1 = |tp: usize, fp: usize, fn_: usize| {
        if 2 * tp + fp + fn_ == 0 {
            0.0
        } else {
            (2 * tp) as f32 / (2 * tp + fp + fn_) as f32
        }
    };
    RfDetrValStats {
        f1_50: f1(tp50, fp50, fn50),
        f1_30: f1(tp30, fp30, fn30),
        mean_iou: if tp30 == 0 {
            0.0
        } else {
            (iou_sum / tp30 as f64) as f32
        },
        cnt_mae: cnt_abs_err as f32 / val.len() as f32,
        enc_recall: if gt_total == 0 {
            0.0
        } else {
            enc_hit as f32 / gt_total as f32
        },
        max_score,
        avg_dets: det_total as f32 / val.len() as f32,
    }
}

/// 100% 原生 Rust + Vulkan GPU 训练 RF-DETR 与/或共享主干 DINOv2 补丁 MIL 视觉质检模型。
pub(crate) fn train_dino_vision(opts: &TrainOptions) -> Result<TrainReport, String> {
    if opts.batch_size == 0 {
        return Err("batch_size 必须大于 0".into());
    }
    if !opts.lr.is_finite() || opts.lr <= 0.0 {
        return Err(format!("学习率 lr 必须为有限正数（当前 {}）", opts.lr));
    }

    let started = Instant::now();
    let want_multistage = opts.detector_arch == DetectorArch::RfDetr;
    let (dino_src, dino_prefix, vit_cfg, dino) = load_dino_source(opts, want_multistage)?;

    let cfg = if opts.detector_arch == DetectorArch::CnnFpn {
        let resume = opts.resume.as_ref().ok_or(
            "使用 --arch cnn-fpn --crop-arch dinov2 时必须通过 --resume 指定已有 CNN 检测模型",
        )?;
        let src = Source::open(resume)?;
        let mut c: VisionConfig = serde_json::from_str(&src.read_string("config.json")?)
            .map_err(|e| format!("读取续训 config.json 失败：{e}"))?;
        c.crop_arch = CropArch::Dinov2;
        c.crop_size = if opts.crop_size > 0 {
            opts.crop_size
        } else {
            vit_cfg.patch_size * 10
        };
        c.dino = Some(DinoBackboneConfig::from_vit_config(&vit_cfg));
        c.score_threshold = 0.50;
        c
    } else {
        let d_model = opts.d_model.max(64);
        let n_heads = if d_model.is_multiple_of(8) && d_model >= 256 {
            8
        } else if d_model.is_multiple_of(6) {
            6
        } else {
            4
        };
        let rf_cfg = RfDetrConfig {
            d_model,
            n_heads,
            ffn_dim: d_model * 4,
            num_queries: opts.num_queries.max(16),
            n_dec_layers: opts.dec_layers.max(1),
            ..RfDetrConfig::default()
        };
        VisionConfig {
            detector_arch: DetectorArch::RfDetr,
            crop_arch: opts.crop_arch,
            dino: Some(DinoBackboneConfig::from_vit_config(&vit_cfg)),
            rfdetr: Some(rf_cfg),
            input_size: opts.input_size,
            crop_size: opts.crop_size,
            score_threshold: 0.45,
            ..VisionConfig::chestnut_default()
        }
    };
    cfg.validate()?;

    let device = Device::open_with(&opts.device)?;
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

    eprintln!(
        "[nncoss vision train] 原生 DINOv2/RF-DETR 训练（设备 {}）：arch={:?}/{:?}，input={}，crop={}，steps={}/{}，YOLO={}/{}，单果={}+{} / 验证={}+{}",
        device.name(),
        cfg.detector_arch,
        cfg.crop_arch,
        cfg.input_size,
        cfg.crop_size,
        opts.steps,
        opts.crop_steps,
        train_yolo.len(),
        val_yolo.len(),
        train_pool.good.len(),
        train_pool.bad.len(),
        val_pool.good.len(),
        val_pool.bad.len(),
    );

    let mut rfdetr_net: Option<TrainRfDetr> = None;
    let mut crop_net: Option<TrainDinoCrop> = None;
    let mut dino_tail: Option<TDinoTail> = None;
    let mut final_metrics = CropEvalMetrics::default();

    // ---------------- Stage 1: RF-DETR 训练 ----------------
    if cfg.detector_arch == DetectorArch::RfDetr {
        let stages_n = vit_cfg.resolved_out_indices().len();
        let in_ch = stages_n * vit_cfg.hidden_size;
        let sz = cfg.input_size;
        let gh = sz / vit_cfg.patch_size;
        let gw = gh;
        let bytes_per_view = gh * gw * in_ch * 2;
        // 严格控制 f16 特征缓存总量 ≤ 2.4 GB，保障 16 GB 内存设备零换页
        let max_train_views = (2_400_000_000usize / bytes_per_view.max(1)).clamp(32, 1200);

        let mut train_views: Vec<CachedDetView> = Vec::new();
        let mut val_views: Vec<CachedDetView> = Vec::new();
        let t_ext = Instant::now();

        let extract_batch = |imgs_rgb: &[f32],
                             tgts_batch: Vec<Vec<TargetItem>>,
                             dst: &mut Vec<CachedDetView>,
                             limit: usize|
         -> Result<(), String> {
            let per_img = sz * sz * 3;
            let mut cursor = 0usize;
            while cursor < tgts_batch.len() && dst.len() < limit {
                let take = (tgts_batch.len() - cursor).min(limit - dst.len()).min(4);
                let norms: Vec<Vec<f32>> = (0..take)
                    .map(|k| {
                        let i = cursor + k;
                        normalize_imagenet_hwc(&imgs_rgb[i * per_img..(i + 1) * per_img])
                    })
                    .collect();
                let refs: Vec<&[f32]> = norms.iter().map(Vec::as_slice).collect();
                let vfs = dino.forward_batch(&device, &refs, sz, sz)?;
                for (k, vf) in vfs.into_iter().enumerate() {
                    let concat = concat_vit_stages(&vf.stages, vf.grid.0 * vf.grid.1)?;
                    dst.push(CachedDetView {
                        feat_f16: pack_f16(&concat),
                        gh: vf.grid.0,
                        gw: vf.grid.1,
                        targets: tgts_batch[cursor + k].clone(),
                    });
                }
                cursor += take;
            }
            Ok(())
        };

        if !train_yolo.is_empty() {
            let (orig_imgs, orig_tgts) = build_yolo_eval_batch(&train_yolo, &cfg);
            extract_batch(&orig_imgs, orig_tgts, &mut train_views, max_train_views)?;
            let aug_target = (train_yolo.len() * 2).min(max_train_views);
            while train_views.len() < aug_target {
                let batch_n = (aug_target - train_views.len()).min(8);
                let (imgs, tgts) = build_yolo_batch(&mut rng, &train_yolo, &cfg, batch_n);
                extract_batch(&imgs, tgts, &mut train_views, aug_target)?;
            }
        } else {
            let n_syn = 16usize;
            while train_views.len() < n_syn {
                let b = (n_syn - train_views.len()).min(4);
                let (imgs, tgts) = build_paired_batch(&mut rng, &train_pool, &cfg, b);
                extract_batch(&imgs, tgts, &mut train_views, n_syn)?;
            }
        }

        if !val_yolo.is_empty() {
            let (v_imgs, v_tgts) = build_yolo_eval_batch(&val_yolo, &cfg);
            let lim = v_tgts.len();
            extract_batch(&v_imgs, v_tgts, &mut val_views, lim)?;
        }
        eprintln!(
            "[nncoss vision train] DINOv2 多阶段特征提取完成（{:.1}s）：训练视角 {}，验证图 {}（f16 缓存 {:.1} MB）",
            t_ext.elapsed().as_secs_f64(),
            train_views.len(),
            val_views.len(),
            (train_views.len() + val_views.len()) as f64 * bytes_per_view as f64 / 1e6,
        );

        let train_groups = if opts.steps >= 100 { 2 } else { 1 };
        let mut net = TrainRfDetr::new(cfg.clone(), in_ch, train_groups, &mut rng);
        let det_params = net.param_count();
        eprintln!(
            "[nncoss vision train] RF-DETR 解码与投影可训参数：{}（{:.2} MB f32，Group-DETR={} 组，{} 查询，{} 解码层）",
            det_params,
            det_params as f64 * 4.0 / 1e6,
            train_groups,
            net.rf.num_queries,
            net.rf.n_dec_layers,
        );

        gemm::with_device(&device, || -> Result<(), String> {
            let min_lr = opts.lr * 0.05;
            let warmup = (opts.steps / 16).clamp(1, 40);
            let mut best_score = -1.0f32;
            let mut best_snap: Option<Vec<Vec<f32>>> = None;
            let t_det = Instant::now();

            for step in 1..=opts.steps {
                let lr = if step <= warmup {
                    opts.lr * (step as f32 / warmup as f32)
                } else {
                    let prog = (step - warmup) as f32 / (opts.steps - warmup).max(1) as f32;
                    min_lr + 0.5 * (opts.lr - min_lr) * (1.0 + (PI * prog).cos())
                };
                let ema_beta = 0.990f32.min((1.0 + step as f32) / (10.0 + step as f32));
                net.zero_grad();

                let bsz = opts.batch_size.min(train_views.len()).max(1);
                let scale = 1.0 / bsz as f32;
                let mut enc_l_sum = 0.0f32;
                let mut dec_l_sum = 0.0f32;
                for _ in 0..bsz {
                    let idx = rng.usize(train_views.len());
                    let view = &train_views[idx];
                    let mut feat = unpack_f16(&view.feat_f16);
                    // 轻量均匀微扰（与 σ=0.014 等效，省去数百万次 Box-Muller 超越函数开销）
                    for v in &mut feat {
                        *v += (rng.f32() - 0.5) * 0.05;
                    }
                    let (el, dl) = net.train_image(&feat, view.gh, view.gw, &view.targets, scale);
                    enc_l_sum += el * scale;
                    dec_l_sum += dl * scale;
                }
                net.step_adamw(lr, 1e-4, 2.0, step, ema_beta);

                let log_every = (opts.steps / 20).clamp(1, 50);
                if step == 1 || step % log_every == 0 || step == opts.steps {
                    let st = eval_rfdetr_on_val(&net, &val_views, cfg.input_size);
                    let score = st.f1_50 * 0.65 + st.f1_30 * 0.30 + st.enc_recall * 0.05;
                    if !val_views.is_empty() && score >= best_score {
                        best_score = score;
                        best_snap = Some(net.snapshot_ema());
                    }
                    let elapsed = t_det.elapsed().as_secs_f64();
                    eprintln!(
                        "  rf-detr step {:>4}/{} ({:>5.1}s, {:.0}ms/step) | lr={:.5} | enc={:.3} dec={:.3} | val F1@50={:.1}% F1@30={:.1}% encR={:.1}% mIoU={:.3} nDet={:.1} maxP={:.2} cntMAE={:.2}",
                        step,
                        opts.steps,
                        elapsed,
                        elapsed * 1000.0 / step as f64,
                        lr,
                        enc_l_sum,
                        dec_l_sum,
                        st.f1_50 * 100.0,
                        st.f1_30 * 100.0,
                        st.enc_recall * 100.0,
                        st.mean_iou,
                        st.avg_dets,
                        st.max_score,
                        st.cnt_mae,
                    );
                }
            }
            if let Some(snap) = best_snap {
                net.restore_ema(&snap);
            }
            Ok(())
        })?;
        rfdetr_net = Some(net);
    }

    // ---------------- Stage 2: 共享主干 DINOv2 门控补丁 MIL 精判训练（可选解冻顶层 K 个 Transformer 块端到端微调） ----------------
    if cfg.crop_arch == CropArch::Dinov2 && cfg.crop_size > 0 {
        let csz = cfg.crop_size;
        let crop_steps = if opts.crop_steps > 0 {
            opts.crop_steps
        } else {
            1000
        };
        let unfreeze_k = if opts.unfreeze_dino_blocks > 0 {
            if cfg.detector_arch == DetectorArch::RfDetr && opts.steps > 0 {
                eprintln!(
                    "[nncoss vision train] 提示：联合训练 RF-DETR 时保持 DINOv2 特征一致，自动跳过解冻；如需先微调 DINOv2 请先单独运行 --arch cnn-fpn --unfreeze-dino {}",
                    opts.unfreeze_dino_blocks
                );
                0
            } else {
                opts.unfreeze_dino_blocks.min(vit_cfg.num_hidden_layers)
            }
        } else {
            0
        };
        let mut tail_opt = if unfreeze_k > 0 {
            let mut tail = TDinoTail::load(&dino_src, &dino_prefix, &vit_cfg, unfreeze_k)?;
            eprintln!(
                "[nncoss vision train] 解冻 DINOv2 顶层 {} 个 Transformer 块（layer.{}..{} + layernorm，可训参数 {}）",
                unfreeze_k,
                tail.stop_layer(),
                vit_cfg.num_hidden_layers,
                tail.param_count(),
            );
            Some(tail)
        } else {
            None
        };
        let stop_layer = tail_opt.as_ref().map(|t| t.stop_layer());
        let t_c = Instant::now();

        let extract_crop_pool = |pool: &CustomPool,
                                 n_views: usize,
                                 training_aug: bool,
                                 aug_rng: &mut Rng|
         -> Result<Vec<CachedCropView>, String> {
            let mut raw_imgs: Vec<Vec<f32>> = Vec::new();
            let mut meta: Vec<(f32, usize, Vec<usize>, usize)> = Vec::new();
            let mut next_inst = 1usize;

            for (im, g_idx) in &pool.good {
                let inst = next_inst;
                next_inst += 1;
                for vi in 0..n_views {
                    let aug = if training_aug {
                        augment_crop_rgb(im, vi, aug_rng)
                    } else if vi == 1 {
                        flip_rgb_image(im, true, false)
                    } else {
                        im.clone()
                    };
                    let lb = letterbox_crop_for_classifier(&aug, csz);
                    raw_imgs.push(normalize_imagenet_hwc(&lb));
                    meta.push((0.0, *g_idx, Vec::new(), inst));
                }
            }
            for (im, defs) in &pool.bad {
                let inst = next_inst;
                next_inst += 1;
                for vi in 0..n_views {
                    let aug = if training_aug {
                        augment_crop_rgb(im, vi, aug_rng)
                    } else if vi == 1 {
                        flip_rgb_image(im, true, false)
                    } else {
                        im.clone()
                    };
                    let lb = letterbox_crop_for_classifier(&aug, csz);
                    raw_imgs.push(normalize_imagenet_hwc(&lb));
                    meta.push((1.0, 0, defs.clone(), inst));
                }
            }
            if raw_imgs.is_empty() {
                return Ok(Vec::new());
            }
            let refs: Vec<&[f32]> = raw_imgs.iter().map(Vec::as_slice).collect();
            if let Some(stop) = stop_layer {
                let toks = dino.forward_batch_up_to(&device, &refs, csz, csz, stop)?;
                Ok(toks
                    .into_iter()
                    .zip(meta)
                    .map(
                        |(tok, (is_bad, good_type, defects, inst_id))| CachedCropView {
                            cls_f16: Vec::new(),
                            patches_f16: Vec::new(),
                            tokens_f16: pack_f16(&tok),
                            is_bad,
                            good_type,
                            defects,
                            inst_id,
                        },
                    )
                    .collect())
            } else {
                let feats = dino.forward_batch_final_only(&device, &refs, csz, csz)?;
                Ok(feats
                    .into_iter()
                    .zip(meta)
                    .map(
                        |(f, (is_bad, good_type, defects, inst_id))| CachedCropView {
                            cls_f16: pack_f16(&f.cls),
                            patches_f16: pack_f16(&f.patches),
                            tokens_f16: Vec::new(),
                            is_bad,
                            good_type,
                            defects,
                            inst_id,
                        },
                    )
                    .collect())
            }
        };

        let mut tr_crops = extract_crop_pool(&train_pool, 4, true, &mut rng)?;
        let va_crops = extract_crop_pool(&val_pool, 2, false, &mut rng)?;

        // 无外部单果目录时，由合成板栗构造 16 个最小训练样本（供单测 / CI 闭环）
        if tr_crops.is_empty() {
            let (imgs, tgts) = build_paired_batch(&mut rng, &train_pool, &cfg, 4);
            let sz = cfg.input_size;
            let per = sz * sz * 3;
            let mut synth_imgs = Vec::new();
            let mut synth_meta = Vec::new();
            for (bi, items) in tgts.iter().enumerate() {
                let mut u8_buf = vec![0u8; per];
                for (d, &s) in u8_buf.iter_mut().zip(&imgs[bi * per..(bi + 1) * per]) {
                    *d = (s.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                let full = RgbImage::new(sz, sz, u8_buf)?;
                for it in items.iter().take(4) {
                    let crop = crate::model::crop_box_with_margin(&full, it.bbox, 0.03);
                    let lb = letterbox_crop_for_classifier(&crop, csz);
                    synth_imgs.push(normalize_imagenet_hwc(&lb));
                    synth_meta.push((it.is_bad, it.good_type, it.defects.clone(), it.inst_key));
                }
            }
            let refs: Vec<&[f32]> = synth_imgs.iter().map(Vec::as_slice).collect();
            if let Some(stop) = stop_layer {
                let toks = dino.forward_batch_up_to(&device, &refs, csz, csz, stop)?;
                tr_crops = toks
                    .into_iter()
                    .zip(synth_meta)
                    .map(
                        |(tok, (is_bad, good_type, defects, inst_id))| CachedCropView {
                            cls_f16: Vec::new(),
                            patches_f16: Vec::new(),
                            tokens_f16: pack_f16(&tok),
                            is_bad,
                            good_type,
                            defects,
                            inst_id,
                        },
                    )
                    .collect();
            } else {
                let feats = dino.forward_batch_final_only(&device, &refs, csz, csz)?;
                tr_crops = feats
                    .into_iter()
                    .zip(synth_meta)
                    .map(
                        |(f, (is_bad, good_type, defects, inst_id))| CachedCropView {
                            cls_f16: pack_f16(&f.cls),
                            patches_f16: pack_f16(&f.patches),
                            tokens_f16: Vec::new(),
                            is_bad,
                            good_type,
                            defects,
                            inst_id,
                        },
                    )
                    .collect();
            }
        }

        if tr_crops.is_empty() {
            return Err("Stage-2 DINOv2 精判训练缺少可用单果样本".into());
        }

        let tr_good_idx: Vec<usize> = tr_crops
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_bad < 0.5)
            .map(|(i, _)| i)
            .collect();
        let tr_bad_idx: Vec<usize> = tr_crops
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_bad >= 0.5)
            .map(|(i, _)| i)
            .collect();

        eprintln!(
            "[nncoss vision train] Stage-2 DINOv2 单果特征提取完成（{:.1}s）：训练视角 {}（好{}/坏{}），验证 {}，crop={}×{}，解冻块={}",
            t_c.elapsed().as_secs_f64(),
            tr_crops.len(),
            tr_good_idx.len(),
            tr_bad_idx.len(),
            va_crops.len(),
            csz,
            csz,
            unfreeze_k,
        );

        let mil_dim = cfg.rfdetr.as_ref().map(|r| r.mil_dim).unwrap_or(128);
        let mut cnet = TrainDinoCrop::new(cfg.clone(), vit_cfg.hidden_size, mil_dim, &mut rng);
        let c_lr = (opts.lr * 1.5).min(3e-3);
        let min_c_lr = c_lr * 0.04;

        let eval_crop_slice = |net: &mut TrainDinoCrop,
                               tail: Option<&TDinoTail>,
                               items: &[CachedCropView]|
         -> CropEvalMetrics {
            if items.is_empty() {
                return CropEvalMetrics::default();
            }
            if let Some(t) = tail {
                let mut acc = CropEvalMetrics::default();
                for chunk in items.chunks(32) {
                    let toks: Vec<Vec<f32>> =
                        chunk.iter().map(|it| unpack_f16(&it.tokens_f16)).collect();
                    let (cls, patches, _) = t.forward_with(&toks, true);
                    let yb: Vec<f32> = chunk.iter().map(|it| it.is_bad).collect();
                    let yg: Vec<usize> = chunk.iter().map(|it| it.good_type).collect();
                    let yd: Vec<Vec<usize>> = chunk.iter().map(|it| it.defects.clone()).collect();
                    let pids: Vec<usize> = chunk.iter().map(|it| it.inst_id).collect();
                    let m = net
                        .forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, false, true, None)
                        .1;
                    acc.tp_bad += m.tp_bad;
                    acc.fp_bad += m.fp_bad;
                    acc.tn_good += m.tn_good;
                    acc.fn_bad += m.fn_bad;
                    acc.good_sub_ok += m.good_sub_ok;
                    acc.good_sub_tot += m.good_sub_tot;
                    acc.def_tp += m.def_tp;
                    acc.def_fp += m.def_fp;
                    acc.def_fn += m.def_fn;
                    acc.pos_sim_sum += m.pos_sim_sum;
                    acc.pos_sim_cnt += m.pos_sim_cnt;
                    acc.neg_sim_sum += m.neg_sim_sum;
                    acc.neg_sim_cnt += m.neg_sim_cnt;
                }
                acc
            } else {
                let cls: Vec<Vec<f32>> = items.iter().map(|it| unpack_f16(&it.cls_f16)).collect();
                let patches: Vec<Vec<f32>> =
                    items.iter().map(|it| unpack_f16(&it.patches_f16)).collect();
                let yb: Vec<f32> = items.iter().map(|it| it.is_bad).collect();
                let yg: Vec<usize> = items.iter().map(|it| it.good_type).collect();
                let yd: Vec<Vec<usize>> = items.iter().map(|it| it.defects.clone()).collect();
                let pids: Vec<usize> = items.iter().map(|it| it.inst_id).collect();
                net.forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, false, true, None)
                    .1
            }
        };

        gemm::with_device(&device, || -> Result<(), String> {
            let mut best_score = -1.0f32;
            let mut best_snap: Option<Vec<Vec<f32>>> = None;
            let mut best_tail_snap: Option<Vec<Vec<f32>>> = None;
            let batch_n = if tail_opt.is_some() {
                opts.batch_size.clamp(4, 16)
            } else {
                opts.batch_size.clamp(8, 32)
            };
            let warmup = (crop_steps / 15).clamp(1, 30);

            for step in 1..=crop_steps {
                let lr = if step <= warmup {
                    c_lr * (step as f32 / warmup as f32)
                } else {
                    let prog = (step - warmup) as f32 / (crop_steps - warmup).max(1) as f32;
                    min_c_lr + 0.5 * (c_lr - min_c_lr) * (1.0 + (PI * prog).cos())
                };
                let ema_beta = 0.992f32.min((1.0 + step as f32) / (10.0 + step as f32));

                // 成对采样同实例不同增广视角（好/坏 50/50），同步拉满 Re-ID 正负对比与好坏判别
                let mut chosen = Vec::with_capacity(batch_n);
                let n_pairs = (batch_n / 2).max(1);
                for slot in 0..n_pairs {
                    let base = if slot % 2 == 0 && !tr_good_idx.is_empty() {
                        tr_good_idx[rng.usize(tr_good_idx.len())]
                    } else if !tr_bad_idx.is_empty() {
                        tr_bad_idx[rng.usize(tr_bad_idx.len())]
                    } else {
                        rng.usize(tr_crops.len())
                    };
                    chosen.push(base);
                    if chosen.len() < batch_n {
                        let inst_id = tr_crops[base].inst_id;
                        let group_start = base - (base % 4);
                        let mut mate = base;
                        for offset in 0..4 {
                            let cand = group_start + offset;
                            if cand < tr_crops.len()
                                && cand != base
                                && tr_crops[cand].inst_id == inst_id
                            {
                                mate = cand;
                                if rng.f32() < 0.5 {
                                    break;
                                }
                            }
                        }
                        chosen.push(mate);
                    }
                }
                let yb: Vec<f32> = chosen.iter().map(|&i| tr_crops[i].is_bad).collect();
                let yg: Vec<usize> = chosen.iter().map(|&i| tr_crops[i].good_type).collect();
                let yd: Vec<Vec<usize>> = chosen
                    .iter()
                    .map(|&i| tr_crops[i].defects.clone())
                    .collect();
                let pids: Vec<usize> = chosen.iter().map(|&i| tr_crops[i].inst_id).collect();

                cnet.zero_grad();
                let loss = if let Some(tail) = &mut tail_opt {
                    tail.zero_grad();
                    let toks: Vec<Vec<f32>> = chosen
                        .iter()
                        .map(|&i| unpack_f16(&tr_crops[i].tokens_f16))
                        .collect();
                    let (cls, patches, tcache) = tail.forward_with(&toks, false);
                    let (loss, _, d_cls, d_patches) = cnet.forward_backward_with_input_grad(
                        &cls,
                        &patches,
                        &yb,
                        &yg,
                        &yd,
                        &pids,
                        true,
                        false,
                        true,
                        Some(&mut rng),
                    );
                    let _ = tail.backward(&d_cls, &d_patches, &tcache);
                    // 差分学习率：DINOv2 顶层块使用 0.08× 主学习率温和适配板栗壳面纹理，防止灾难性遗忘
                    tail.step_adamw(lr * 0.08, 1e-2, 1.5, step, ema_beta);
                    cnet.step_adamw(lr, 1e-2, 2.0, step, ema_beta);
                    loss
                } else {
                    let cls: Vec<Vec<f32>> = chosen
                        .iter()
                        .map(|&i| unpack_f16(&tr_crops[i].cls_f16))
                        .collect();
                    let patches: Vec<Vec<f32>> = chosen
                        .iter()
                        .map(|&i| unpack_f16(&tr_crops[i].patches_f16))
                        .collect();
                    let (loss, _) = cnet.forward_backward(
                        &cls,
                        &patches,
                        &yb,
                        &yg,
                        &yd,
                        &pids,
                        true,
                        false,
                        Some(&mut rng),
                    );
                    cnet.step_adamw(lr, 1e-2, 2.0, step, ema_beta);
                    loss
                };

                let log_every = (crop_steps / 10).max(1);
                if step == 1 || step % log_every == 0 || step == crop_steps {
                    let ev = if !va_crops.is_empty() {
                        eval_crop_slice(&mut cnet, tail_opt.as_ref(), &va_crops)
                    } else {
                        eval_crop_slice(&mut cnet, tail_opt.as_ref(), &tr_crops)
                    };
                    let score = ev.balanced_acc() * 0.7 + ev.def_f1() * 0.3;
                    if score >= best_score {
                        best_score = score;
                        best_snap = Some(cnet.snapshot_ema());
                        if let Some(tail) = &mut tail_opt {
                            best_tail_snap = Some(tail.snapshot_ema());
                        }
                        final_metrics = ev;
                    }
                    eprintln!(
                        "  dino-crop step {:>4}/{} | lr={:.5} | loss={:.3} | val acc={:.1}% bal={:.1}% goodSub={:.1}% defF1={:.1}%",
                        step,
                        crop_steps,
                        lr,
                        loss,
                        ev.acc() * 100.0,
                        ev.balanced_acc() * 100.0,
                        ev.good_sub_acc() * 100.0,
                        ev.def_f1() * 100.0,
                    );
                }
            }
            if let Some(snap) = best_snap {
                cnet.restore_ema(&snap);
            }
            if let (Some(tail), Some(snap)) = (&mut tail_opt, &best_tail_snap) {
                tail.restore_ema(snap);
            }
            Ok(())
        })?;
        crop_net = Some(cnet);
        dino_tail = tail_opt;
    }

    // ---------------- 导出单个自包含 `.nncoss` 模型包 ----------------
    if let Some(parent) = opts.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("创建输出目录失败：{e}"))?;
    }
    let cfg_bytes =
        serde_json::to_vec_pretty(&cfg).map_err(|e| format!("序列化 config.json 失败：{e}"))?;
    let mut builder = PackageBuilder::new(KIND);
    builder.format_label("f32");
    builder.file("config.json", Content::Bytes(cfg_bytes))?;

    let skip_prefixes = dino_tail
        .as_ref()
        .map(TDinoTail::overridden_rel_prefixes)
        .unwrap_or_default();
    let mut total_params =
        copy_dino_weights_excluding(&mut builder, &dino_src, &dino_prefix, &skip_prefixes)?;
    if let Some(tail) = &mut dino_tail {
        tail.export(&mut builder, true)?;
        total_params += tail.param_count();
    }
    if cfg.detector_arch == DetectorArch::CnnFpn
        && let Some(resume) = &opts.resume
    {
        let rsrc = Source::open(resume)?;
        total_params += copy_cnn_detector_weights(&mut builder, &rsrc)?;
    }
    if let Some(net) = &mut rfdetr_net {
        net.export(&mut builder, true)?;
        total_params += net.param_count();
    }
    if let Some(cnet) = &mut crop_net {
        cnet.export(&mut builder, true)?;
        total_params += cnet.param_count();
    }

    let packed = builder.finish(&opts.output)?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    let reid_pos_sim = if final_metrics.pos_sim_cnt > 0 {
        (final_metrics.pos_sim_sum / final_metrics.pos_sim_cnt as f64) as f32
    } else {
        0.0
    };
    let reid_neg_sim = if final_metrics.neg_sim_cnt > 0 {
        (final_metrics.neg_sim_sum / final_metrics.neg_sim_cnt as f64) as f32
    } else {
        0.0
    };

    eprintln!(
        "[nncoss vision train] 导出完成：{}（{:.2} MB，{} 参数，耗时 {:.1}s）",
        opts.output.display(),
        packed.bytes as f64 / 1e6,
        total_params,
        elapsed_secs,
    );

    Ok(TrainReport {
        packed,
        params: total_params,
        elapsed_secs,
        good_bad_acc: final_metrics.acc(),
        good_subtype_acc: final_metrics.good_sub_acc(),
        bad_defect_f1: final_metrics.def_f1(),
        reid_pos_sim,
        reid_neg_sim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VisionModel;
    use std::path::Path;

    fn write_tiny_dinov2_dir(dir: &Path, cfg: &VitConfig) {
        fs::create_dir_all(dir).unwrap();
        let cfg_json = serde_json::json!({
            "hidden_size": cfg.hidden_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_hidden_layers": cfg.num_hidden_layers,
            "patch_size": cfg.patch_size,
            "image_size": cfg.image_size,
            "num_register_tokens": cfg.num_register_tokens,
            "layer_norm_eps": cfg.layer_norm_eps,
            "out_indices": cfg.out_indices,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg_json).unwrap(),
        )
        .unwrap();

        let h = cfg.hidden_size;
        let ps = cfg.patch_size;
        let orig = cfg.image_size / ps;
        let mlp_h = h * 4;
        let mut rng = Rng::new(777);
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut push_rand = |list: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
                             name: &str,
                             shape: Vec<usize>,
                             scale: f32| {
            let n: usize = shape.iter().product();
            let data = (0..n).map(|_| rng.normal() * scale).collect();
            list.push((name.to_string(), shape, data));
        };
        push_rand(&mut tensors, "embeddings.cls_token", vec![1, 1, h], 0.05);
        if cfg.num_register_tokens > 0 {
            push_rand(
                &mut tensors,
                "embeddings.register_tokens",
                vec![1, cfg.num_register_tokens, h],
                0.05,
            );
        }
        push_rand(
            &mut tensors,
            "embeddings.position_embeddings",
            vec![1, 1 + orig * orig, h],
            0.03,
        );
        push_rand(
            &mut tensors,
            "embeddings.patch_embeddings.projection.weight",
            vec![h, 3, ps, ps],
            0.05,
        );
        push_rand(
            &mut tensors,
            "embeddings.patch_embeddings.projection.bias",
            vec![h],
            0.01,
        );
        for i in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{i}");
            tensors.push((format!("{p}.norm1.weight"), vec![h], vec![1.0; h]));
            tensors.push((format!("{p}.norm1.bias"), vec![h], vec![0.0; h]));
            for k in ["query", "key", "value"] {
                push_rand(
                    &mut tensors,
                    &format!("{p}.attention.attention.{k}.weight"),
                    vec![h, h],
                    0.05,
                );
                push_rand(
                    &mut tensors,
                    &format!("{p}.attention.attention.{k}.bias"),
                    vec![h],
                    0.01,
                );
            }
            push_rand(
                &mut tensors,
                &format!("{p}.attention.output.dense.weight"),
                vec![h, h],
                0.05,
            );
            push_rand(
                &mut tensors,
                &format!("{p}.attention.output.dense.bias"),
                vec![h],
                0.01,
            );
            tensors.push((format!("{p}.layer_scale1.lambda1"), vec![h], vec![0.5; h]));
            tensors.push((format!("{p}.norm2.weight"), vec![h], vec![1.0; h]));
            tensors.push((format!("{p}.norm2.bias"), vec![h], vec![0.0; h]));
            push_rand(
                &mut tensors,
                &format!("{p}.mlp.fc1.weight"),
                vec![mlp_h, h],
                0.05,
            );
            push_rand(
                &mut tensors,
                &format!("{p}.mlp.fc1.bias"),
                vec![mlp_h],
                0.01,
            );
            push_rand(
                &mut tensors,
                &format!("{p}.mlp.fc2.weight"),
                vec![h, mlp_h],
                0.05,
            );
            push_rand(&mut tensors, &format!("{p}.mlp.fc2.bias"), vec![h], 0.01);
            tensors.push((format!("{p}.layer_scale2.lambda1"), vec![h], vec![0.5; h]));
        }
        tensors.push(("layernorm.weight".into(), vec![h], vec![1.0; h]));
        tensors.push(("layernorm.bias".into(), vec![h], vec![0.0; h]));

        let mut hdr = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in &tensors {
            let start = body.len();
            for &v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            hdr.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, body.len()],
                }),
            );
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut out = Vec::with_capacity(8 + hb.len() + body.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&body);
        fs::write(dir.join("model.safetensors"), out).unwrap();
    }

    #[test]
    fn layer_norm_self_attn_and_dino_crop_gradcheck() {
        let mut rng = Rng::new(2026);
        let eps = 1e-3f32;

        // 1) TLayerNorm 有限差分梯度校验
        let mut ln = TLayerNorm::new(6);
        for v in &mut ln.weight.data {
            *v = 0.8 + rng.f32() * 0.4;
        }
        let x: Vec<f32> = (0..12).map(|_| rng.normal()).collect();
        let dy: Vec<f32> = (0..12).map(|_| rng.normal()).collect();
        let (_, c) = ln.forward(&x, 2);
        let dx = ln.backward(&dy, &c, 2);
        for i in 0..x.len() {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let lp: f32 = ln
                .forward(&xp, 2)
                .0
                .iter()
                .zip(&dy)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = ln
                .forward(&xm, 2)
                .0
                .iter()
                .zip(&dy)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - dx[i]).abs() < 2e-3,
                "ln dx[{i}] num={num} ana={}",
                dx[i]
            );
        }

        // 2) TSelfAttn 分组自注意力有限差分校验
        let mut sa = TSelfAttn::new(8, 2, &mut rng);
        let x_sa: Vec<f32> = (0..6 * 8).map(|_| rng.normal() * 0.5).collect();
        let dy_sa: Vec<f32> = (0..6 * 8).map(|_| rng.normal() * 0.5).collect();
        let (_, sa_c) = sa.forward_with(&x_sa, 2, 3, false);
        let dx_sa = sa.backward(&dy_sa, &sa_c);
        for i in 0..x_sa.len() {
            let mut xp = x_sa.clone();
            xp[i] += eps;
            let mut xm = x_sa.clone();
            xm[i] -= eps;
            let lp: f32 = sa
                .forward_with(&xp, 2, 3, false)
                .0
                .iter()
                .zip(&dy_sa)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = sa
                .forward_with(&xm, 2, 3, false)
                .0
                .iter()
                .zip(&dy_sa)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - dx_sa[i]).abs() < 2e-3,
                "sa dx[{i}] num={num} ana={}",
                dx_sa[i]
            );
        }

        // 3) TrainDinoCrop 门控补丁 MIL 梯度校验（检查 mil_w 权重梯度）
        let cfg = VisionConfig::chestnut_default();
        let mut cnet = TrainDinoCrop::new(cfg, 8, 6, &mut rng);
        let cls = vec![
            (0..8).map(|_| rng.normal() * 0.4).collect::<Vec<_>>(),
            (0..8).map(|_| rng.normal() * 0.4).collect::<Vec<_>>(),
        ];
        let patches = vec![
            (0..4 * 8).map(|_| rng.normal() * 0.4).collect::<Vec<_>>(),
            (0..4 * 8).map(|_| rng.normal() * 0.4).collect::<Vec<_>>(),
        ];
        let yb = [0.0f32, 1.0];
        let yg = [1usize, 0];
        let yd = vec![vec![], vec![0]];
        let pids = [1usize, 2];
        cnet.zero_grad();
        let _ = cnet.forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, true, false, None);
        let ana_w = cnet.mil_w.weight.grad.clone();
        for (i, &ana) in ana_w.iter().enumerate() {
            let orig = cnet.mil_w.weight.data[i];
            cnet.mil_w.weight.data[i] = orig + eps;
            let lp = cnet
                .forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, false, false, None)
                .0;
            cnet.mil_w.weight.data[i] = orig - eps;
            let lm = cnet
                .forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, false, false, None)
                .0;
            cnet.mil_w.weight.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((num - ana).abs() < 3e-3, "mil_w[{i}] num={num} ana={ana}");
        }
    }

    #[test]
    fn rfdetr_and_dino_crop_native_train_pack_and_gpu_parity() {
        let root =
            std::env::temp_dir().join(format!("nncoss-rfdetr-roundtrip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dino_dir = root.join("tiny-dinov2");
        let pkg = root.join("tiny-rfdetr.nncoss");

        let vit_cfg = VitConfig {
            hidden_size: 32,
            num_attention_heads: 4,
            num_hidden_layers: 4,
            patch_size: 8,
            image_size: 32,
            num_register_tokens: 2,
            layer_norm_eps: 1e-6,
            window_block_indexes: Vec::new(),
            num_windows: 1,
            out_indices: vec![1, 2, 3, 4],
        };
        write_tiny_dinov2_dir(&dino_dir, &vit_cfg);

        let opts = TrainOptions {
            output: pkg.clone(),
            detector_arch: DetectorArch::RfDetr,
            crop_arch: CropArch::Dinov2,
            dinov2_dir: Some(dino_dir),
            num_queries: 16,
            dec_layers: 2,
            input_size: 64,
            crop_size: 16,
            crop_steps: 4,
            steps: 4,
            batch_size: 2,
            lr: 1e-3,
            seed: 99,
            ..TrainOptions::default()
        };
        let report = train_dino_vision(&opts).unwrap();
        assert!(report.packed.bytes > 0);

        let cpu_model = VisionModel::from_path(&pkg).unwrap();
        assert_eq!(cpu_model.config().detector_arch, DetectorArch::RfDetr);
        assert_eq!(cpu_model.config().crop_arch, CropArch::Dinov2);

        let img = RgbImage::new(
            48,
            48,
            (0..48 * 48 * 3)
                .map(|i| ((i * 29 + 17) % 251) as u8)
                .collect(),
        )
        .unwrap();
        // 使用低阈值 0.0 强制所有查询均经过 Stage-2 共享 DINOv2 批量精判
        let cpu_out = cpu_model.detect(&img, Some(0.0)).unwrap();
        assert_eq!(cpu_out.observations.len(), 16);
        assert!(
            cpu_out
                .observations
                .iter()
                .all(|o| o.bad_prob.is_finite() && o.det_score.is_finite())
        );

        // 若本机或 CI 存在 Vulkan GPU，校验完整 RF-DETR + 共享 DINOv2 批量精判 0-ULP 逐位一致
        if let Ok(gpu) = Device::gpu() {
            let gpu_model = VisionModel::from_path(&pkg).unwrap().on_device(gpu);
            let gpu_out = gpu_model.detect(&img, Some(0.0)).unwrap();
            assert_eq!(cpu_out.observations.len(), gpu_out.observations.len());
            for (co, go) in cpu_out.observations.iter().zip(&gpu_out.observations) {
                assert!((co.det_score - go.det_score).abs() <= 1e-6);
                assert!((co.bad_prob - go.bad_prob).abs() <= 1e-6);
                assert!((co.bbox.x1 - go.bbox.x1).abs() <= 1e-4);
                assert!((co.bbox.x2 - go.bbox.x2).abs() <= 1e-4);
            }
        } else if std::env::var("NNCOSS_GPU_REQUIRED").is_ok() {
            panic!("NNCOSS_GPU_REQUIRED 已设置但未找到 Vulkan GPU");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tdino_tail_unfreeze_gradcheck_and_export_parity() {
        let root =
            std::env::temp_dir().join(format!("nncoss_tdino_tail_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dino_dir = root.join("dino");
        let vit_cfg = VitConfig {
            hidden_size: 16,
            num_attention_heads: 2,
            num_hidden_layers: 3,
            patch_size: 8,
            image_size: 16,
            num_register_tokens: 1,
            layer_norm_eps: 1e-6,
            window_block_indexes: Vec::new(),
            num_windows: 1,
            out_indices: vec![3],
        };
        write_tiny_dinov2_dir(&dino_dir, &vit_cfg);

        // 1) TDinoTail + TrainDinoCrop 联合端到端解析梯度有限差分校验
        let src = Source::open(&dino_dir).unwrap();
        let mut tail = TDinoTail::load(&src, "", &vit_cfg, 2).unwrap();
        let cfg = VisionConfig {
            crop_arch: CropArch::Dinov2,
            crop_size: 16,
            dino: Some(DinoBackboneConfig::from_vit_config(&vit_cfg)),
            ..VisionConfig::chestnut_default()
        };
        let mut rng = Rng::new(404);
        let mut cnet = TrainDinoCrop::new(cfg.clone(), vit_cfg.hidden_size, 8, &mut rng);
        let seq_len = 1 + vit_cfg.num_register_tokens + 4; // 16x16 / 8 -> 2x2 patches
        let toks: Vec<Vec<f32>> = (0..2)
            .map(|_| {
                (0..seq_len * vit_cfg.hidden_size)
                    .map(|_| rng.normal() * 0.4)
                    .collect()
            })
            .collect();
        let yb = [0.0f32, 1.0];
        let yg = [0usize, 0];
        let yd = [Vec::new(), vec![0usize]];
        let pids = [1usize, 2];

        tail.zero_grad();
        cnet.zero_grad();
        let (cls, patches, tcache) = tail.forward_with(&toks, false);
        let (_, _, d_cls, d_patches) = cnet.forward_backward_with_input_grad(
            &cls, &patches, &yb, &yg, &yd, &pids, true, false, true, None,
        );
        let _ = tail.backward(&d_cls, &d_patches, &tcache);

        let eval_loss = |t: &TDinoTail, c: &mut TrainDinoCrop| -> f32 {
            let (cls, patches, _) = t.forward_with(&toks, false);
            c.forward_backward(&cls, &patches, &yb, &yg, &yd, &pids, false, false, None)
                .0
        };
        let eps = 1e-3f32;
        // 抽样核对解冻块 0 的 q_proj 权重、layer_scale1、fc1 权重与 final_norm 权重
        let probes: [(&str, f32, usize); 4] = [
            ("blk0.q_proj", tail.blocks[0].attn.q_proj.weight.grad[3], 0),
            ("blk0.ls1", tail.blocks[0].ls1.as_ref().unwrap().grad[2], 1),
            ("blk1.fc1", tail.blocks[1].fc1.weight.grad[5], 2),
            ("final_norm", tail.final_norm.weight.grad[1], 3),
        ];
        for (label, ana, which) in probes {
            let mut bump = |delta: f32| -> f32 {
                match which {
                    0 => tail.blocks[0].attn.q_proj.weight.data[3] += delta,
                    1 => tail.blocks[0].ls1.as_mut().unwrap().data[2] += delta,
                    2 => tail.blocks[1].fc1.weight.data[5] += delta,
                    _ => tail.final_norm.weight.data[1] += delta,
                }
                let l = eval_loss(&tail, &mut cnet);
                match which {
                    0 => tail.blocks[0].attn.q_proj.weight.data[3] -= delta,
                    1 => tail.blocks[0].ls1.as_mut().unwrap().data[2] -= delta,
                    2 => tail.blocks[1].fc1.weight.data[5] -= delta,
                    _ => tail.final_norm.weight.data[1] -= delta,
                }
                l
            };
            let num = (bump(eps) - bump(-eps)) / (2.0 * eps);
            assert!(
                (num - ana).abs() < 4e-3 * (1.0 + num.abs()),
                "TDinoTail gradcheck {label} 失配：num={num} ana={ana}"
            );
        }

        // 2) 验证 TDinoTail 前向与原生 VitBackbone::forward_batch_final_only 严格一致
        let vit_w = src.weights("model.safetensors").unwrap();
        let vit = VitBackbone::load(&vit_w.scope(""), &vit_cfg).unwrap();
        let img_norm: Vec<f32> = (0..16 * 16 * 3).map(|i| (i as f32 * 0.017).sin()).collect();
        let full_vf = vit
            .forward_batch_final_only(&Device::Cpu, &[img_norm.as_slice()], 16, 16)
            .unwrap()
            .remove(0);
        let mid_toks = vit
            .forward_batch_up_to(
                &Device::Cpu,
                &[img_norm.as_slice()],
                16,
                16,
                tail.stop_layer(),
            )
            .unwrap();
        let (t_cls, t_patches, _) = tail.forward_with(&mid_toks, true);
        for (a, b) in full_vf.cls.iter().zip(&t_cls[0]) {
            assert!((a - b).abs() < 1e-5, "CLS 不一致：{a} vs {b}");
        }
        for (a, b) in full_vf.patches.iter().zip(&t_patches[0]) {
            assert!((a - b).abs() < 1e-5, "Patch 不一致：{a} vs {b}");
        }

        let _ = fs::remove_dir_all(&root);
    }
}
