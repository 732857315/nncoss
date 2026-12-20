//! 100% 原生 Rust + Vulkan GPU 双轨 JEPA 训练与离线自训练引擎。
//!
//! 严守 `nncoss` 训练铁律：零 Python / PyTorch / 外部训练框架依赖。
//! - **轨道 A（[`TrainPatchJepa`]）**：在单果 `P×P` DINOv2 补丁网格上执行 45% 空间块掩码 + 8 邻域上下文
//!   隐空间预测自监督训练（余弦 + Smooth-L1 + VICReg 方差防塌缩），自动在留出健康果上标定 `(mean, std)`
//!   并输出健康/坏果零样本异常 AUROC；
//! - **轨道 B（[`TrainTemporalJepa`]）**：采用在线编码器 + EMA Target Encoder（`stop-grad`）+ VICReg
//!   方差/协方差防塌缩正则，基于无标注视频/连拍轨迹（`--seq-dir` / `--video`）与物理逼真滚转/遮挡短序列，
//!   联合训练运动条件潜状态预测 `(ŝ_{t+1}, b̂_{t+1})`、Temporal Gated-MIL 多视角分类聚合与 RF-DETR
//!   Track-Query 投影桥；
//! - **半监督教师-学生自训练**：对 `--unlabeled-dir` 未标注产线图做水平翻转 TTA 一致性筛选，仅高置信一致样本
//!   参与混合锚定回放更新，并经留出验证门控决定晋升或回滚。

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use nncoss_nn::gemm;
use nncoss_nn::layers::{VitBackbone, normalize_imagenet_hwc};
use nncoss_nn::math::{exp, tanh};
use nncoss_nn::package::{Content, PackageBuilder};
use nncoss_nn::{Device, Scope, Source};

use crate::KIND;
use crate::config::{CropArch, DetectorArch, JepaConfig, VisionConfig};
use crate::dino_train::{
    EmaParam, TLayerNorm, TLinear, TrainDinoCrop, flip_rgb_image, gelu_backward, gelu_forward,
    pack_f16, unpack_f16,
};
use crate::image::RgbImage;
use crate::jepa::{
    OBS_META_DIM, PRED_ACTION_DIM, SHELL_DESC_DIM, apply_jepa_box_delta, bbox_to_norm_cxcywh,
    build_jepa_obs_input, build_jepa_pred_input, build_patch_neighbor_context,
    summarize_patch_residuals,
};
use crate::model::{VisionModel, crop_box_with_margin, letterbox_crop_for_classifier};
use crate::tracker::{BBox, InspectionTracker, QualityVerdict, cosine_similarity, l2_normalize};
use crate::train::{CustomPool, Rng, TrainOptions, TrainReport, sigmoid_f32};

// ---------------------------------------------------------------------------
// 1. 通用解析梯度工具（余弦损失、L2 归一化反传、VICReg 方差/协方差防塌缩）
// ---------------------------------------------------------------------------

/// `1 - cos(pred, target)` + `l2_w * 0.5 * ||pred - target||^2 / d` 的精确损失与对 `pred` 的梯度。
fn cosine_l2_loss_grad(pred: &[f32], target: &[f32], l2_w: f32) -> (f32, Vec<f32>) {
    let d = pred.len().max(1);
    let mut np2 = 0.0f32;
    let mut nt2 = 0.0f32;
    let mut dot = 0.0f32;
    for (&a, &b) in pred.iter().zip(target) {
        np2 += a * a;
        nt2 += b * b;
        dot += a * b;
    }
    let np = (np2 + 1e-8).sqrt();
    let nt = (nt2 + 1e-8).sqrt();
    let cos = (dot / (np * nt)).clamp(-1.0, 1.0);
    let inv_d = 1.0 / d as f32;
    let mut l2 = 0.0f32;
    let mut grad = vec![0.0f32; pred.len()];
    let inv_np_nt = 1.0 / (np * nt);
    let inv_np2 = 1.0 / (np * np);
    for i in 0..pred.len() {
        let diff = pred[i] - target[i];
        l2 += 0.5 * diff * diff * inv_d;
        // d(-cos)/d(pred_i) = -(target_i/(np*nt) - cos * pred_i / np^2)
        let d_cos = -(target[i] * inv_np_nt - cos * pred[i] * inv_np2);
        grad[i] = d_cos + l2_w * diff * inv_d;
    }
    ((1.0 - cos) + l2_w * l2, grad)
}

/// 逐行 L2 归一化前向与精确雅可比反传。
fn l2_norm_rows_forward(raw: &[f32], rows: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * dim];
    let mut norms = vec![1.0f32; rows];
    for r in 0..rows {
        let src = &raw[r * dim..(r + 1) * dim];
        let nrm = src.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        norms[r] = nrm;
        let dst = &mut out[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = src[c] / nrm;
        }
    }
    (out, norms)
}

fn l2_norm_rows_backward(
    normed: &[f32],
    norms: &[f32],
    d_normed: &[f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut d_raw = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let y = &normed[r * dim..(r + 1) * dim];
        let g = &d_normed[r * dim..(r + 1) * dim];
        let dot: f32 = y.iter().zip(g).map(|(a, b)| a * b).sum();
        let inv_n = 1.0 / norms[r].max(1e-6);
        let dst = &mut d_raw[r * dim..(r + 1) * dim];
        for c in 0..dim {
            dst[c] = (g[c] - dot * y[c]) * inv_n;
        }
    }
    d_raw
}

/// VICReg 方差防塌缩正则：对批量隐向量 `[rows, dim]` 惩罚每一维标准差低于 `target_std` 的塌缩分量。
fn vicreg_variance_loss_grad(
    x: &[f32],
    rows: usize,
    dim: usize,
    target_std: f32,
    weight: f32,
) -> (f32, Vec<f32>) {
    let mut grad = vec![0.0f32; x.len()];
    if rows < 2 || dim == 0 || weight <= 0.0 {
        return (0.0, grad);
    }
    let inv_r = 1.0 / rows as f32;
    let inv_d = 1.0 / dim as f32;
    let mut loss = 0.0f32;
    for c in 0..dim {
        let mut mean = 0.0f32;
        for r in 0..rows {
            mean += x[r * dim + c];
        }
        mean *= inv_r;
        let mut var = 0.0f32;
        for r in 0..rows {
            let df = x[r * dim + c] - mean;
            var += df * df;
        }
        var *= inv_r;
        let std = (var + 1e-4).sqrt();
        if std < target_std {
            let gap = target_std - std;
            loss += weight * gap * inv_d;
            // d(target_std - std)/d(x_{r,c}) = -(x_{r,c} - mean) / (rows * std)
            let coeff = -weight * inv_d * inv_r / std;
            for r in 0..rows {
                grad[r * dim + c] += coeff * (x[r * dim + c] - mean);
            }
        }
    }
    (loss, grad)
}

// ---------------------------------------------------------------------------
// 2. 轨道 A：可微空间 Patch-JEPA 邻域掩码预测器（零样本缺陷异常残差）
// ---------------------------------------------------------------------------

pub(crate) struct TrainPatchJepa {
    pub(crate) norm: TLayerNorm,
    pub(crate) fc1: TLinear,
    pub(crate) fc2: TLinear,
    pub(crate) c_dim: usize,
}

impl TrainPatchJepa {
    pub(crate) fn new(c_dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            norm: TLayerNorm::new(c_dim + 2),
            fc1: TLinear::new(c_dim + 2, hidden, 1.0, 0.0, rng),
            fc2: TLinear::new(hidden, c_dim, 0.5, 0.0, rng),
            c_dim,
        }
    }

    pub(crate) fn load_from_scope(scope: &Scope<'_>) -> Result<Self, String> {
        let s = scope.scope("jepa").scope("patch");
        let norm = TLayerNorm::load_from_scope(&s, "norm")?;
        let fc1 = TLinear::load_from_scope(&s, "fc1")?;
        let fc2 = TLinear::load_from_scope(&s, "fc2")?;
        let c_dim = fc2.out_c;
        Ok(Self {
            norm,
            fc1,
            fc2,
            c_dim,
        })
    }

    pub(crate) fn visit(&mut self, mut f: impl FnMut(&mut EmaParam)) {
        self.norm.visit(&mut f);
        self.fc1.visit(&mut f);
        self.fc2.visit(&mut f);
    }

    pub(crate) fn zero_grad(&mut self) {
        self.visit(|p| p.zero_grad());
    }

    pub(crate) fn param_count(&mut self) -> usize {
        let mut n = 0usize;
        self.visit(|p| n += p.data.len());
        n
    }

    pub(crate) fn all_finite(&mut self) -> bool {
        let mut ok = true;
        self.visit(|p| {
            if !p.data.iter().all(|v| v.is_finite()) || !p.ema.iter().all(|v| v.is_finite()) {
                ok = false;
            }
        });
        ok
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

    /// 对一批单果补丁网格执行空间掩码 Patch-JEPA 前向与解析反向。
    ///
    /// `mask_indices` 为空时对全部补丁计算损失（用于有限差分验证）；否则仅对掩码补丁回传梯度。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_backward_batch(
        &mut self,
        batch_patches: &[Vec<f32>],
        gh: usize,
        gw: usize,
        mask_ratio: f32,
        training: bool,
        use_ema: bool,
        mut rng: Option<&mut Rng>,
    ) -> f32 {
        let c = self.c_dim;
        let in_dim = c + 2;
        let n_p = gh * gw;
        if batch_patches.is_empty() || n_p == 0 {
            return 0.0;
        }
        let mut sel_ctx = Vec::new();
        let mut sel_tgt = Vec::new();
        for patches in batch_patches {
            if patches.len() != n_p * c {
                continue;
            }
            let ctx = build_patch_neighbor_context(patches, gh, gw, c);
            // 选择一块连续空间掩码区域（约 40%–50% 补丁），模拟真实局部遮挡/虫眼
            let mut chosen = Vec::with_capacity(n_p);
            if let Some(r) = rng.as_deref_mut()
                && mask_ratio > 0.0
                && mask_ratio < 0.99
                && gh >= 3
                && gw >= 3
            {
                let bh = ((gh as f32 * mask_ratio.sqrt()).round() as usize).clamp(1, gh - 1);
                let bw = ((gw as f32 * mask_ratio.sqrt()).round() as usize).clamp(1, gw - 1);
                let y0 = r.usize(gh - bh + 1);
                let x0 = r.usize(gw - bw + 1);
                for y in y0..y0 + bh {
                    for x in x0..x0 + bw {
                        chosen.push(y * gw + x);
                    }
                }
            } else {
                chosen.extend(0..n_p);
            }
            for p in chosen {
                sel_ctx.extend_from_slice(&ctx[p * in_dim..(p + 1) * in_dim]);
                sel_tgt.extend_from_slice(&patches[p * c..(p + 1) * c]);
            }
        }
        let rows = sel_tgt.len() / c;
        if rows == 0 {
            return 0.0;
        }

        let (normed, ln_c) = self.norm.forward_with(&sel_ctx, rows, use_ema);
        let z1 = self.fc1.forward_with(&normed, rows, use_ema);
        let h1 = gelu_forward(&z1);
        let pred = self.fc2.forward_with(&h1, rows, use_ema);

        let inv_rows = 1.0 / rows as f32;
        let mut loss = 0.0f32;
        let mut d_pred = vec![0.0f32; pred.len()];
        for r in 0..rows {
            let (l, g) = cosine_l2_loss_grad(
                &pred[r * c..(r + 1) * c],
                &sel_tgt[r * c..(r + 1) * c],
                0.15,
            );
            loss += l * inv_rows;
            for ch in 0..c {
                d_pred[r * c + ch] = g[ch] * inv_rows;
            }
        }
        let (v_loss, d_vic) = vicreg_variance_loss_grad(&pred, rows, c, 0.25, 0.05);
        loss += v_loss;
        for (a, &b) in d_pred.iter_mut().zip(&d_vic) {
            *a += b;
        }

        if training {
            let dh1 = self.fc2.backward(&h1, &d_pred, rows);
            let dz1 = gelu_backward(&z1, &dh1);
            let d_norm = self.fc1.backward(&normed, &dz1, rows);
            let _ = self.norm.backward(&d_norm, &ln_c, rows);
        }
        loss
    }

    /// 评估单颗板栗的 Patch-JEPA 复合残差（供健康基准标定与 AUROC 统计）。
    pub(crate) fn eval_crop_composite(&self, patches: &[f32], gh: usize, gw: usize) -> f32 {
        let c = self.c_dim;
        let n_p = gh * gw;
        if n_p == 0 || patches.len() != n_p * c {
            return 0.0;
        }
        let ctx = build_patch_neighbor_context(patches, gh, gw, c);
        let (normed, _) = self.norm.forward_with(&ctx, n_p, true);
        let h1 = gelu_forward(&self.fc1.forward_with(&normed, n_p, true));
        let pred = self.fc2.forward_with(&h1, n_p, true);
        let dummy = JepaConfig::default();
        let rep = summarize_patch_residuals(&pred, patches, n_p, c, &dummy);
        0.45 * rep.mean_residual + 0.55 * rep.top4_residual
    }

    pub(crate) fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        self.norm.export(b, "jepa.patch.norm", use_ema)?;
        self.fc1.export(b, "jepa.patch.fc1", use_ema)?;
        self.fc2.export(b, "jepa.patch.fc2", use_ema)
    }
}

// ---------------------------------------------------------------------------
// 3. 轨道 B：可微时序 Object-Centric Temporal JEPA 世界模型 + Temporal-MIL
// ---------------------------------------------------------------------------

/// 单条时序转移训练样本：`(t 帧观测, 运动动作) → (t+1 帧观测)`。
#[derive(Debug, Clone)]
pub(crate) struct TemporalTransition {
    pub(crate) obs_t: Vec<f32>,
    pub(crate) box_t: [f32; 4],
    pub(crate) motion: [f32; 5],
    pub(crate) obs_next: Vec<f32>,
    pub(crate) box_next: [f32; 4],
    /// 可选 RF-DETR 目标框查询对齐特征（无 RF-DETR 时为空）。
    pub(crate) track_query_target: Vec<f32>,
}

/// 多视角滚转轨迹训练样本（供 Temporal Gated-MIL 聚合分类监督）。
#[derive(Debug, Clone)]
pub(crate) struct TemporalTracklet {
    pub(crate) views_obs: Vec<Vec<f32>>,
    pub(crate) peak_anomaly: f32,
    pub(crate) mean_anomaly: f32,
    /// 轨迹级真实好/坏标签（任意滚转帧为坏果则整条轨迹标为 `1.0`）。
    pub(crate) track_is_bad: f32,
    pub(crate) weight: f32,
}

pub(crate) struct TrainTemporalJepa {
    pub(crate) obs_dim: usize,
    pub(crate) latent_dim: usize,
    pub(crate) enc_norm: TLayerNorm,
    pub(crate) enc_proj: TLinear,
    pub(crate) pred_norm: TLayerNorm,
    pub(crate) pred_fc1: TLinear,
    pub(crate) pred_fc2: TLinear,
    pub(crate) pred_box: TLinear,
    pub(crate) mil_v: TLinear,
    pub(crate) mil_u: TLinear,
    pub(crate) mil_w: TLinear,
    pub(crate) mil_quality: TLinear,
    pub(crate) track_query_proj: Option<TLinear>,
}

impl TrainTemporalJepa {
    pub(crate) fn new(vcfg: &VisionConfig, jcfg: &JepaConfig, rng: &mut Rng) -> Self {
        let obs_dim = vcfg.embed_dim + SHELL_DESC_DIM + OBS_META_DIM;
        let d = jcfg.latent_dim;
        let ph = jcfg.predictor_hidden;
        let mil_h = (d / 2).clamp(32, 96);
        let track_query_proj =
            if vcfg.detector_arch == DetectorArch::RfDetr && jcfg.enable_track_queries {
                let d_model = vcfg.rfdetr.as_ref().map(|r| r.d_model).unwrap_or(192);
                Some(TLinear::new(d + 4, d_model, 0.5, 0.0, rng))
            } else {
                None
            };
        Self {
            obs_dim,
            latent_dim: d,
            enc_norm: TLayerNorm::new(obs_dim),
            enc_proj: TLinear::new(obs_dim, d, 0.8, 0.0, rng),
            pred_norm: TLayerNorm::new(d + PRED_ACTION_DIM),
            pred_fc1: TLinear::new(d + PRED_ACTION_DIM, ph, 1.0, 0.0, rng),
            // 残差预测末层近零初始化，确保冷启动平稳继承上一帧隐状态
            pred_fc2: TLinear::new(ph, d, 0.05, 0.0, rng),
            pred_box: TLinear::new(ph, 4, 0.02, 0.0, rng),
            mil_v: TLinear::new(d, mil_h, 0.8, 0.0, rng),
            mil_u: TLinear::new(d, mil_h, 0.8, 0.0, rng),
            mil_w: TLinear::new(mil_h, 1, 0.4, 0.0, rng),
            mil_quality: TLinear::new(2 * d + 2, 1, 0.5, 0.0, rng),
            track_query_proj,
        }
    }

    pub(crate) fn load_from_scope(scope: &Scope<'_>, vcfg: &VisionConfig) -> Result<Self, String> {
        let s = scope.scope("jepa").scope("temporal");
        let enc_norm = TLayerNorm::load_from_scope(&s, "enc_norm")?;
        let enc_proj = TLinear::load_from_scope(&s, "enc_proj")?;
        let pred_norm = TLayerNorm::load_from_scope(&s, "pred_norm")?;
        let pred_fc1 = TLinear::load_from_scope(&s, "pred_fc1")?;
        let pred_fc2 = TLinear::load_from_scope(&s, "pred_fc2")?;
        let pred_box = TLinear::load_from_scope(&s, "pred_box")?;
        let mil_v = TLinear::load_from_scope(&s, "mil_v")?;
        let mil_u = TLinear::load_from_scope(&s, "mil_u")?;
        let mil_w = TLinear::load_from_scope(&s, "mil_w")?;
        let mil_quality = TLinear::load_from_scope(&s, "mil_quality")?;
        let track_query_proj = if vcfg.detector_arch == DetectorArch::RfDetr
            && vcfg.jepa.as_ref().is_none_or(|j| j.enable_track_queries)
        {
            TLinear::load_from_scope(&s, "track_query_proj").ok()
        } else {
            None
        };
        Ok(Self {
            obs_dim: enc_norm.dim,
            latent_dim: enc_proj.out_c,
            enc_norm,
            enc_proj,
            pred_norm,
            pred_fc1,
            pred_fc2,
            pred_box,
            mil_v,
            mil_u,
            mil_w,
            mil_quality,
            track_query_proj,
        })
    }

    pub(crate) fn visit(&mut self, mut f: impl FnMut(&mut EmaParam)) {
        self.enc_norm.visit(&mut f);
        self.enc_proj.visit(&mut f);
        self.pred_norm.visit(&mut f);
        self.pred_fc1.visit(&mut f);
        self.pred_fc2.visit(&mut f);
        self.pred_box.visit(&mut f);
        self.mil_v.visit(&mut f);
        self.mil_u.visit(&mut f);
        self.mil_w.visit(&mut f);
        self.mil_quality.visit(&mut f);
        if let Some(tq) = &mut self.track_query_proj {
            tq.visit(&mut f);
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.visit(|p| p.zero_grad());
    }

    pub(crate) fn param_count(&mut self) -> usize {
        let mut n = 0usize;
        self.visit(|p| n += p.data.len());
        n
    }

    pub(crate) fn all_finite(&mut self) -> bool {
        let mut ok = true;
        self.visit(|p| {
            if !p.data.iter().all(|v| v.is_finite()) || !p.ema.iter().all(|v| v.is_finite()) {
                ok = false;
            }
        });
        ok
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

    /// 时序 JEPA 隐空间预测损失（在线编码器 + EMA Target Encoder stop-grad + 框位移 Smooth-L1 + VICReg）。
    ///
    /// 返回 `(total_loss, mean_pred_cos, mean_box_l1)`。
    pub(crate) fn transition_forward_backward(
        &mut self,
        batch: &[TemporalTransition],
        training: bool,
        use_ema_online: bool,
    ) -> (f32, f32, f32) {
        let b = batch.len();
        if b == 0 {
            return (0.0, 0.0, 0.0);
        }
        let od = self.obs_dim;
        let d = self.latent_dim;
        let mut x_t = Vec::with_capacity(b * od);
        let mut x_next = Vec::with_capacity(b * od);
        for tr in batch {
            x_t.extend_from_slice(&tr.obs_t);
            x_next.extend_from_slice(&tr.obs_next);
        }

        // 在线编码器编码 t 帧
        let (en_t, en_t_c) = self.enc_norm.forward_with(&x_t, b, use_ema_online);
        let raw_st = self.enc_proj.forward_with(&en_t, b, use_ema_online);
        let (s_t, st_norms) = l2_norm_rows_forward(&raw_st, b, d);

        // EMA Target Encoder（严格 stop-grad）编码 t+1 目标帧
        let (en_n, _) = self.enc_norm.forward_with(&x_next, b, true);
        let raw_sn = self.enc_proj.forward_with(&en_n, b, true);
        let (target_s_next, _) = l2_norm_rows_forward(&raw_sn, b, d);

        // 拼接运动条件动作输入 `[s_t || box_t || motion]`
        let p_in_dim = d + PRED_ACTION_DIM;
        let mut pred_in = Vec::with_capacity(b * p_in_dim);
        for (i, tr) in batch.iter().enumerate() {
            pred_in.extend_from_slice(&build_jepa_pred_input(
                &s_t[i * d..(i + 1) * d],
                d,
                tr.box_t,
                tr.motion,
            ));
        }

        let (pn, pn_c) = self.pred_norm.forward_with(&pred_in, b, use_ema_online);
        let z1 = self.pred_fc1.forward_with(&pn, b, use_ema_online);
        let h1 = gelu_forward(&z1);
        let delta_s = self.pred_fc2.forward_with(&h1, b, use_ema_online);
        let raw_db = self.pred_box.forward_with(&h1, b, use_ema_online);

        let mut pre_pred_s = vec![0.0f32; b * d];
        for i in 0..b * d {
            pre_pred_s[i] = s_t[i] + delta_s[i];
        }
        let (pred_s, ps_norms) = l2_norm_rows_forward(&pre_pred_s, b, d);

        let inv_b = 1.0 / b as f32;
        let mut cos_loss = 0.0f32;
        let mut cos_sum = 0.0f32;
        let mut box_loss = 0.0f32;
        let mut box_l1_sum = 0.0f32;
        let mut d_pred_s = vec![0.0f32; b * d];
        let mut d_raw_db = vec![0.0f32; b * 4];

        for (i, tr) in batch.iter().enumerate() {
            let ps = &pred_s[i * d..(i + 1) * d];
            let ts = &target_s_next[i * d..(i + 1) * d];
            let cos = cosine_similarity(ps, ts);
            cos_sum += cos;
            // 对单位向量 `1 - dot(ps, ts)` 的梯度为 `-ts`
            cos_loss += (1.0 - cos) * inv_b;
            for c in 0..d {
                d_pred_s[i * d + c] = -ts[c] * inv_b;
            }

            // 框位移回归（带 tanh 有界微调的精确链式求导）
            let db = [
                raw_db[i * 4],
                raw_db[i * 4 + 1],
                raw_db[i * 4 + 2],
                raw_db[i * 4 + 3],
            ];
            let pred_b = apply_jepa_box_delta(tr.box_t, tr.motion, db);
            let scales = [0.15f32, 0.15, 0.10, 0.10];
            for c in 0..4 {
                let diff = pred_b[c] - tr.box_next[c];
                box_l1_sum += diff.abs() * 0.25;
                // Smooth-L1 (beta=0.05)
                let beta = 0.05f32;
                let (sl, d_pb) = if diff.abs() < beta {
                    (0.5 * diff * diff / beta, diff / beta)
                } else {
                    (diff.abs() - 0.5 * beta, diff.signum())
                };
                box_loss += 3.0 * sl * inv_b;
                let tv = tanh(db[c]);
                d_raw_db[i * 4 + c] = 3.0 * d_pb * scales[c] * (1.0 - tv * tv) * inv_b;
            }
        }

        // VICReg 方差防塌缩正则施加在 `raw_st`（保证在线编码器隐空间饱满展开不塌缩成常量）
        let (vic_loss, d_vic_raw_st) = vicreg_variance_loss_grad(&raw_st, b, d, 0.35, 0.25);

        // 可选 RF-DETR Track-Query 投影监督
        let mut tq_loss = 0.0f32;
        let mut d_tq_ps = vec![0.0f32; b * d];
        if let Some(tq_proj) = &mut self.track_query_proj {
            let mut valid_idx = Vec::new();
            for (i, tr) in batch.iter().enumerate() {
                if tr.track_query_target.len() == tq_proj.out_c {
                    valid_idx.push(i);
                }
            }
            if !valid_idx.is_empty() {
                let nv = valid_idx.len();
                let mut tq_in = Vec::with_capacity(nv * (d + 4));
                for &i in &valid_idx {
                    tq_in.extend_from_slice(&pred_s[i * d..(i + 1) * d]);
                    tq_in.extend_from_slice(&batch[i].box_next);
                }
                let tq_out = tq_proj.forward_with(&tq_in, nv, use_ema_online);
                let out_c = tq_proj.out_c;
                let inv_v = 0.35 / nv as f32;
                let mut d_tq_out = vec![0.0f32; nv * out_c];
                for (vi, &i) in valid_idx.iter().enumerate() {
                    let (l, g) = cosine_l2_loss_grad(
                        &tq_out[vi * out_c..(vi + 1) * out_c],
                        &batch[i].track_query_target,
                        0.10,
                    );
                    tq_loss += l * inv_v;
                    for c in 0..out_c {
                        d_tq_out[vi * out_c + c] = g[c] * inv_v;
                    }
                }
                if training {
                    let d_tq_in = tq_proj.backward(&tq_in, &d_tq_out, nv);
                    for (vi, &i) in valid_idx.iter().enumerate() {
                        for c in 0..d {
                            d_tq_ps[i * d + c] += d_tq_in[vi * (d + 4) + c];
                        }
                    }
                }
            }
        }

        let total_loss = cos_loss + box_loss + vic_loss + tq_loss;
        if training {
            for i in 0..b * d {
                d_pred_s[i] += d_tq_ps[i];
            }
            let d_pre_pred_s = l2_norm_rows_backward(&pred_s, &ps_norms, &d_pred_s, b, d);
            let dh1_s = self.pred_fc2.backward(&h1, &d_pre_pred_s, b);
            let dh1_b = self.pred_box.backward(&h1, &d_raw_db, b);
            let mut dh1 = dh1_s;
            for (a, &v) in dh1.iter_mut().zip(&dh1_b) {
                *a += v;
            }
            let dz1 = gelu_backward(&z1, &dh1);
            let d_pn = self.pred_fc1.backward(&pn, &dz1, b);
            let d_pred_in = self.pred_norm.backward(&d_pn, &pn_c, b);

            // 汇合来自残差直通 `s_t + delta_s` 与预测器输入 `pred_in[..d]` 的梯度
            let mut d_st = d_pre_pred_s;
            for i in 0..b {
                for c in 0..d {
                    d_st[i * d + c] += d_pred_in[i * p_in_dim + c];
                }
            }
            let mut d_raw_st = l2_norm_rows_backward(&s_t, &st_norms, &d_st, b, d);
            for (a, &v) in d_raw_st.iter_mut().zip(&d_vic_raw_st) {
                *a += v;
            }
            let d_en_t = self.enc_proj.backward(&en_t, &d_raw_st, b);
            let _ = self.enc_norm.backward(&d_en_t, &en_t_c, b);
        }

        (total_loss, cos_sum * inv_b, box_l1_sum * inv_b)
    }

    /// Temporal Gated-MIL 多视角轨迹分类前向与反向（同时反传至 `enc_proj` 强化好/坏可分性）。
    ///
    /// 返回 `(loss, accuracy)`。
    pub(crate) fn tracklet_mil_forward_backward(
        &mut self,
        batch: &[TemporalTracklet],
        training: bool,
        use_ema: bool,
    ) -> (f32, f32) {
        let b = batch.len();
        if b == 0 {
            return (0.0, 0.0);
        }
        let d = self.latent_dim;
        let mut fused = Vec::with_capacity(b * (2 * d + 2));
        let mut caches = Vec::with_capacity(b);

        for tr in batch {
            let m = tr.views_obs.len();
            let mut flat_x = Vec::with_capacity(m * self.obs_dim);
            for obs in &tr.views_obs {
                flat_x.extend_from_slice(obs);
            }
            let (en, ln_c) = self.enc_norm.forward_with(&flat_x, m, use_ema);
            let raw_s = self.enc_proj.forward_with(&en, m, use_ema);
            let (s_rows, s_norms) = l2_norm_rows_forward(&raw_s, m, d);

            let v_out = self.mil_v.forward_with(&s_rows, m, use_ema);
            let u_out = self.mil_u.forward_with(&s_rows, m, use_ema);
            let tv: Vec<f32> = v_out.iter().map(|&x| tanh(x)).collect();
            let su: Vec<f32> = u_out.iter().map(|&x| sigmoid_f32(x)).collect();
            let gated: Vec<f32> = tv.iter().zip(&su).map(|(a, b)| a * b).collect();
            let raw_a = self.mil_w.forward_with(&gated, m, use_ema);

            let a_max = raw_a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut attn = vec![0.0f32; m];
            let mut sum = 0.0f32;
            for k in 0..m {
                let e = exp((raw_a[k] - a_max).clamp(-30.0, 0.0));
                attn[k] = e;
                sum += e;
            }
            let inv_s = 1.0 / sum.max(1e-12);
            for a in &mut attn {
                *a *= inv_s;
            }

            let mut mean_s = vec![0.0f32; d];
            let mut mil_s = vec![0.0f32; d];
            let inv_m = 1.0 / m.max(1) as f32;
            for k in 0..m {
                let row = &s_rows[k * d..(k + 1) * d];
                let aw = attn[k];
                for c in 0..d {
                    mean_s[c] += row[c] * inv_m;
                    mil_s[c] += row[c] * aw;
                }
            }
            fused.extend_from_slice(&mean_s);
            fused.extend_from_slice(&mil_s);
            fused.push((tr.peak_anomaly / 4.0).clamp(-1.5, 2.5));
            fused.push((tr.mean_anomaly / 4.0).clamp(-1.5, 2.5));
            caches.push((en, ln_c, s_rows, s_norms, tv, su, gated, attn, m));
        }

        let logits = self.mil_quality.forward_with(&fused, b, use_ema);
        let mut loss = 0.0f32;
        let mut ok = 0usize;
        let mut d_logits = vec![0.0f32; b];
        let w_sum: f32 = batch
            .iter()
            .map(|t| t.weight.max(0.1))
            .sum::<f32>()
            .max(1e-6);

        for (i, tr) in batch.iter().enumerate() {
            let l = logits[i];
            let p = sigmoid_f32(l);
            let pred_bad = p >= 0.5;
            let true_bad = tr.track_is_bad >= 0.5;
            if pred_bad == true_bad {
                ok += 1;
            }
            let target = if true_bad { 0.97 } else { 0.03 };
            let w = tr.weight.max(0.1) / w_sum;
            let bce = l.max(0.0) - l * target + exp(-l.abs()).ln_1p();
            loss += 1.5 * bce * w;
            d_logits[i] = 1.5 * (p - target) * w;
        }

        if training {
            let d_fused = self.mil_quality.backward(&fused, &d_logits, b);
            let fd = 2 * d + 2;
            for (i, (en, ln_c, s_rows, s_norms, tv, su, gated, attn, m)) in
                caches.into_iter().enumerate()
            {
                let d_mean = &d_fused[i * fd..i * fd + d];
                let d_mil = &d_fused[i * fd + d..i * fd + 2 * d];
                let inv_m = 1.0 / m.max(1) as f32;

                let mut d_attn = vec![0.0f32; m];
                let mut dot_a = 0.0f32;
                let mut d_s = vec![0.0f32; m * d];
                for k in 0..m {
                    let row = &s_rows[k * d..(k + 1) * d];
                    let mut da = 0.0f32;
                    let aw = attn[k];
                    for c in 0..d {
                        da += d_mil[c] * row[c];
                        d_s[k * d + c] = d_mean[c] * inv_m + d_mil[c] * aw;
                    }
                    d_attn[k] = da;
                    dot_a += aw * da;
                }
                let d_raw_a: Vec<f32> = (0..m).map(|k| attn[k] * (d_attn[k] - dot_a)).collect();
                let d_gated = self.mil_w.backward(&gated, &d_raw_a, m);
                let d_v: Vec<f32> = d_gated
                    .iter()
                    .zip(&tv)
                    .zip(&su)
                    .map(|((&dg, &t), &s)| dg * s * (1.0 - t * t))
                    .collect();
                let d_u: Vec<f32> = d_gated
                    .iter()
                    .zip(&tv)
                    .zip(&su)
                    .map(|((&dg, &t), &s)| dg * t * s * (1.0 - s))
                    .collect();
                let ds_v = self.mil_v.backward(&s_rows, &d_v, m);
                let ds_u = self.mil_u.backward(&s_rows, &d_u, m);
                for idx in 0..m * d {
                    d_s[idx] += ds_v[idx] + ds_u[idx];
                }
                let d_raw_s = l2_norm_rows_backward(&s_rows, &s_norms, &d_s, m, d);
                let d_en = self.enc_proj.backward(&en, &d_raw_s, m);
                let _ = self.enc_norm.backward(&d_en, &ln_c, m);
            }
        }

        (loss, ok as f32 / b as f32)
    }

    pub(crate) fn export(&self, b: &mut PackageBuilder<'_>, use_ema: bool) -> Result<(), String> {
        self.enc_norm.export(b, "jepa.temporal.enc_norm", use_ema)?;
        self.enc_proj.export(b, "jepa.temporal.enc_proj", use_ema)?;
        self.pred_norm
            .export(b, "jepa.temporal.pred_norm", use_ema)?;
        self.pred_fc1.export(b, "jepa.temporal.pred_fc1", use_ema)?;
        self.pred_fc2.export(b, "jepa.temporal.pred_fc2", use_ema)?;
        self.pred_box.export(b, "jepa.temporal.pred_box", use_ema)?;
        self.mil_v.export(b, "jepa.temporal.mil_v", use_ema)?;
        self.mil_u.export(b, "jepa.temporal.mil_u", use_ema)?;
        self.mil_w.export(b, "jepa.temporal.mil_w", use_ema)?;
        self.mil_quality
            .export(b, "jepa.temporal.mil_quality", use_ema)?;
        if let Some(tq) = &self.track_query_proj {
            tq.export(b, "jepa.temporal.track_query_proj", use_ema)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 4. 离线/CLI 一键 JEPA 融合与半监督自训练入口（兼容升级任意 v7/v8 `.nncoss`）
// ---------------------------------------------------------------------------

/// 收集目录内全部受支持图像文件（按文件名排序，供无标注目录与连拍帧目录使用）。
pub(crate) fn collect_sorted_images(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths = Vec::new();
    let rd = fs::read_dir(dir).map_err(|e| format!("读取图像目录 {} 失败：{e}", dir.display()))?;
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "bmp" | "ppm") {
            paths.push(p);
        }
    }
    paths.sort();
    Ok(paths)
}

/// 复制源 `.nncoss` 包内的全部非 `jepa.*`（以及可选非 `dino_crop.*`）张量至新包。
pub(crate) fn copy_base_weights_filtered(
    builder: &mut PackageBuilder<'_>,
    src: &Source,
    skip_jepa: bool,
    skip_dino_crop: bool,
) -> Result<usize, String> {
    let weights = src.weights("model.safetensors")?;
    let mut names: Vec<String> = weights.names().map(ToString::to_string).collect();
    names.sort();
    let mut total = 0usize;
    for name in names {
        if skip_jepa && name.starts_with("jepa.") {
            continue;
        }
        if skip_dino_crop && name.starts_with("dino_crop.") {
            continue;
        }
        let t = weights.load(&name)?;
        total += t.data.len();
        builder.tensor_f32("model.safetensors", name, &t.shape, &t.data)?;
    }
    Ok(total)
}

/// 采样无标注连拍帧目录（`--seq-dir`）中的真实运动轨迹，产出零人工标注的时序 JEPA 转移对与滚转轨迹。
fn harvest_sequence_tracklets(
    model: &VisionModel,
    seq_dir: &Path,
    obs_emb_dim: usize,
) -> Result<(Vec<TemporalTransition>, Vec<TemporalTracklet>), String> {
    let files = collect_sorted_images(seq_dir)?;
    if files.len() < 2 {
        return Ok((Vec::new(), Vec::new()));
    }
    let cfg = model.config();
    let mut tracker = InspectionTracker::new(
        cfg.latch.clone(),
        cfg.physical.clone(),
        crate::geometry::ScaleCalibration::PixelsOnly,
    );
    type LastTrackRec = (Vec<f32>, [f32; 4], [f32; 4]);
    type TrackViewRec = (Vec<Vec<f32>>, Vec<f32>, bool, bool);
    let mut last_by_id: std::collections::BTreeMap<u64, LastTrackRec> =
        std::collections::BTreeMap::new();
    let mut track_views: std::collections::BTreeMap<u64, TrackViewRec> =
        std::collections::BTreeMap::new();
    let mut transitions = Vec::new();

    for path in files.iter().take(240) {
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let Ok(img) = RgbImage::decode(&bytes) else {
            continue;
        };
        let (iw, ih) = (img.width as f32, img.height as f32);
        let Ok(det) = model.detect(&img, None) else {
            continue;
        };
        let frame = tracker.step_with_model(
            &det.observations,
            det.inference_ms,
            (img.width, img.height),
            Some(model),
        );
        for obj in &frame.objects {
            let Some(obs) = det.observations.iter().min_by(|a, b| {
                let da = (a.bbox.cx() - obj.bbox.cx()).abs() + (a.bbox.cy() - obj.bbox.cy()).abs();
                let db = (b.bbox.cx() - obj.bbox.cx()).abs() + (b.bbox.cy() - obj.bbox.cy()).abs();
                da.total_cmp(&db)
            }) else {
                continue;
            };
            let nb = bbox_to_norm_cxcywh(obj.bbox, iw, ih);
            let obs_vec = build_jepa_obs_input(&obs.embedding, obs_emb_dim, nb, obs.patch_anomaly);
            if let Some((prev_obs, prev_nb, prev_vel)) = last_by_id.get(&obj.id) {
                let motion = [prev_vel[0], prev_vel[1], prev_vel[2], prev_vel[3], 1.0];
                transitions.push(TemporalTransition {
                    obs_t: prev_obs.clone(),
                    box_t: *prev_nb,
                    motion,
                    obs_next: obs_vec.clone(),
                    box_next: nb,
                    track_query_target: Vec::new(),
                });
                let new_vel = [
                    (nb[0] - prev_nb[0]).clamp(-0.35, 0.35),
                    (nb[1] - prev_nb[1]).clamp(-0.35, 0.35),
                    (nb[2] - prev_nb[2]).clamp(-0.2, 0.2),
                    (nb[3] - prev_nb[3]).clamp(-0.2, 0.2),
                ];
                last_by_id.insert(obj.id, (obs_vec.clone(), nb, new_vel));
            } else {
                last_by_id.insert(obj.id, (obs_vec.clone(), nb, [0.0; 4]));
            }
            let entry = track_views
                .entry(obj.id)
                .or_insert_with(|| (Vec::new(), Vec::new(), false, false));
            if entry.0.len() < 12 {
                entry.0.push(obs_vec);
                entry.1.push(obs.patch_anomaly);
            }
            if obj.quality.is_bad_locked() {
                entry.2 = true;
            } else if matches!(obj.quality, QualityVerdict::Good { confirm_frames, .. } if confirm_frames >= 3)
            {
                entry.3 = true;
            }
        }
    }

    let mut tracklets = Vec::new();
    for (_, (views, anoms, is_bad, is_good)) in track_views {
        if views.len() >= 2 && (is_bad || is_good) {
            let peak = anoms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean = anoms.iter().sum::<f32>() / anoms.len().max(1) as f32;
            tracklets.push(TemporalTracklet {
                views_obs: views,
                peak_anomaly: if peak.is_finite() { peak } else { 0.0 },
                mean_anomaly: mean,
                track_is_bad: if is_bad { 1.0 } else { 0.0 },
                weight: 1.25,
            });
        }
    }
    Ok((transitions, tracklets))
}

/// 基于真实板栗单果池构造物理逼真“移动 + 滚转翻面 + 遮挡抖动”合成轨迹与转移对，
/// 确保即使没有外部实拍视频，时序 OT-JEPA 与 Temporal-MIL 也能学到真实板栗表征的跨角度运动规律。
struct NutViewCache {
    embedding: Vec<f32>,
    patch_anomaly: f32,
    is_bad: bool,
    inst_id: usize,
    /// `f16` 紧凑存储的补丁特征与 CLS，供 Patch-JEPA 与半监督自训练复用。
    cls_f16: Vec<u16>,
    patches_f16: Vec<u16>,
    good_type: usize,
    defects: Vec<usize>,
}

fn build_synthetic_rolling_temporal_data(
    views: &[NutViewCache],
    obs_emb_dim: usize,
    n_transitions: usize,
    n_tracklets: usize,
    rng: &mut Rng,
) -> (Vec<TemporalTransition>, Vec<TemporalTracklet>) {
    if views.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // 按物理实例分组（每颗真实板栗有 4 个滚转翻转视角）
    let mut by_inst: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut good_ids = Vec::new();
    let mut bad_ids = Vec::new();
    for (idx, v) in views.iter().enumerate() {
        by_inst.entry(v.inst_id).or_default().push(idx);
    }
    for (&inst, idxs) in &by_inst {
        if views[idxs[0]].is_bad {
            bad_ids.push(inst);
        } else {
            good_ids.push(inst);
        }
    }
    let all_insts: Vec<usize> = by_inst.keys().copied().collect();
    if all_insts.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut transitions = Vec::with_capacity(n_transitions);
    for _ in 0..n_transitions {
        let inst = all_insts[rng.usize(all_insts.len())];
        let idxs = &by_inst[&inst];
        let i0 = idxs[rng.usize(idxs.len())];
        let i1 = idxs[rng.usize(idxs.len())];
        let v0 = &views[i0];
        let v1 = &views[i1];

        let bw = 0.06 + rng.f32() * 0.28;
        let bh = (bw * (0.82 + rng.f32() * 0.36)).clamp(0.05, 0.45);
        let cx = 0.12 + rng.f32() * 0.76;
        let cy = 0.12 + rng.f32() * 0.76;
        let vx = (rng.f32() - 0.5) * 0.12;
        let vy = (rng.f32() - 0.5) * 0.10;
        let vw = (rng.f32() - 0.5) * 0.015;
        let vh = (rng.f32() - 0.5) * 0.015;
        let dt = 1.0 + (rng.usize(3) as f32) * 0.5;
        // 真实传送带加速/微碰扰动（供 pred_box 学习平滑残差修正）
        let accel_x = (rng.f32() - 0.5) * 0.014;
        let accel_y = (rng.f32() - 0.5) * 0.014;

        let b0 = [cx, cy, bw, bh];
        let b1 = [
            (cx + vx * dt + accel_x).clamp(0.02, 0.98),
            (cy + vy * dt + accel_y).clamp(0.02, 0.98),
            (bw + vw * dt).clamp(0.04, 0.55),
            (bh + vh * dt).clamp(0.04, 0.55),
        ];
        // 模拟轻度运动模糊/光照微扰
        let mut e0 = v0.embedding.clone();
        let mut e1 = v1.embedding.clone();
        for v in &mut e0 {
            *v += (rng.f32() - 0.5) * 0.03;
        }
        for v in &mut e1 {
            *v += (rng.f32() - 0.5) * 0.03;
        }
        let e0 = l2_normalize(&e0);
        let e1 = l2_normalize(&e1);

        let obs_t = build_jepa_obs_input(&e0, obs_emb_dim, b0, v0.patch_anomaly);
        let obs_next = build_jepa_obs_input(&e1, obs_emb_dim, b1, v1.patch_anomaly);
        transitions.push(TemporalTransition {
            obs_t,
            box_t: b0,
            motion: [vx, vy, vw, vh, dt],
            obs_next,
            box_next: b1,
            track_query_target: Vec::new(),
        });
    }

    let mut tracklets = Vec::with_capacity(n_tracklets);
    for slot in 0..n_tracklets {
        let want_bad = slot % 2 == 1 && !bad_ids.is_empty();
        let m = 3 + rng.usize(4); // 3..6 帧滚转轨迹
        let mut views_obs = Vec::with_capacity(m);
        let mut anoms = Vec::with_capacity(m);
        let bw = 0.08 + rng.f32() * 0.22;
        let bh = (bw * (0.85 + rng.f32() * 0.30)).clamp(0.06, 0.40);
        let mut cx = 0.15 + rng.f32() * 0.65;
        let mut cy = 0.15 + rng.f32() * 0.65;
        let vx = (rng.f32() - 0.5) * 0.06;
        let vy = (rng.f32() - 0.5) * 0.05;

        if want_bad {
            let b_inst = bad_ids[rng.usize(bad_ids.len())];
            let b_idxs = &by_inst[&b_inst];
            // 40% 概率构造典型“好面→翻出坏面→好面”滚转轨迹，专训 Temporal-MIL 抓住瞬时虫眼帧！
            let rollover = rng.f32() < 0.40 && !good_ids.is_empty();
            let g_idxs = if rollover {
                Some(&by_inst[&good_ids[rng.usize(good_ids.len())]])
            } else {
                None
            };
            let bad_frame = rng.usize(m);
            for f in 0..m {
                let vi = if let Some(gi) = g_idxs
                    && f != bad_frame
                    && rng.f32() < 0.65
                {
                    gi[rng.usize(gi.len())]
                } else {
                    b_idxs[rng.usize(b_idxs.len())]
                };
                let v = &views[vi];
                views_obs.push(build_jepa_obs_input(
                    &v.embedding,
                    obs_emb_dim,
                    [cx, cy, bw, bh],
                    v.patch_anomaly,
                ));
                anoms.push(v.patch_anomaly);
                cx = (cx + vx).clamp(0.05, 0.95);
                cy = (cy + vy).clamp(0.05, 0.95);
            }
        } else {
            let pool_ids = if !good_ids.is_empty() {
                &good_ids
            } else {
                &all_insts
            };
            let g_inst = pool_ids[rng.usize(pool_ids.len())];
            let g_idxs = &by_inst[&g_inst];
            for _ in 0..m {
                let v = &views[g_idxs[rng.usize(g_idxs.len())]];
                views_obs.push(build_jepa_obs_input(
                    &v.embedding,
                    obs_emb_dim,
                    [cx, cy, bw, bh],
                    v.patch_anomaly,
                ));
                anoms.push(v.patch_anomaly);
                cx = (cx + vx).clamp(0.05, 0.95);
                cy = (cy + vy).clamp(0.05, 0.95);
            }
        }
        let peak = anoms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mean = anoms.iter().sum::<f32>() / anoms.len().max(1) as f32;
        tracklets.push(TemporalTracklet {
            views_obs,
            peak_anomaly: if peak.is_finite() { peak } else { 0.0 },
            mean_anomaly: mean,
            track_is_bad: if want_bad { 1.0 } else { 0.0 },
            weight: 1.0,
        });
    }
    (transitions, tracklets)
}

/// 计算二分类 AUROC（用于实时汇报空间 Patch-JEPA 零样本异常判别力）。
pub(crate) fn compute_auroc(neg_scores: &[f32], pos_scores: &[f32]) -> f32 {
    if neg_scores.is_empty() || pos_scores.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in pos_scores {
        for &n in neg_scores {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    (wins / (neg_scores.len() as f64 * pos_scores.len() as f64)) as f32
}

/// 为任意已有视觉模型（`--resume` 的 `v7`/`v8-dinocrop`/`v8-rfdetr`）原生训练并融合双轨 JEPA 世界模型，
/// 同时支持在 `--unlabeled-dir` / `--seq-dir` 上执行 TTA 半监督自训练与防退化影子验证门控。
pub(crate) fn train_jepa_and_self_train(opts: &TrainOptions) -> Result<TrainReport, String> {
    let resume_path = opts.resume.as_ref().ok_or(
        "开启 --jepa / 离线自训练时请通过 --resume <模型.nncoss> 指定基础视觉模型（如 v8-dinocrop 或 v8-rfdetr）",
    )?;
    let started = Instant::now();
    let device = Device::open_with(&opts.device)?;
    let base_src = Source::open(resume_path)?;
    let mut cfg: VisionConfig = serde_json::from_str(&base_src.read_string("config.json")?)
        .map_err(|e| format!("读取基础模型 config.json 失败：{e}"))?;
    let mut jcfg = cfg.jepa.clone().unwrap_or_default();
    if cfg.dino.is_none() {
        jcfg.patch_hidden = 0;
    }
    cfg.jepa = Some(jcfg.clone());
    cfg.validate()?;

    let base_model = VisionModel::from_source(&base_src)?.on_device(device.clone());
    let mut rng = Rng::new(opts.seed.wrapping_add(9091));
    let mut split_rng = Rng::new(opts.seed.wrapping_add(13_371));

    let pool = CustomPool::load(&cfg, opts.dataset_dir.as_deref(), opts.crops_dir.as_deref())?;
    let (train_pool, val_pool) = if let Some(vd) = opts.val_dataset_dir.as_deref() {
        (pool, CustomPool::load(&cfg, Some(vd), None)?)
    } else {
        pool.split_train_val(&mut split_rng)
    };

    let jepa_steps = if opts.jepa_steps > 0 {
        opts.jepa_steps
    } else {
        480
    };
    let obs_emb_dim = cfg.embed_dim + SHELL_DESC_DIM;
    let csz = if cfg.crop_size > 0 {
        cfg.crop_size
    } else {
        cfg.dino.as_ref().map(|d| d.patch_size * 10).unwrap_or(96)
    };

    eprintln!(
        "[nncoss vision jepa] 启动 100% 原生 Rust+GPU 双轨 JEPA 融合与自训练（设备 {}）：基础={:?}/{:?}，jepa_steps={}，单果={}+{} / 验证={}+{}",
        device.name(),
        cfg.detector_arch,
        cfg.crop_arch,
        jepa_steps,
        train_pool.good.len(),
        train_pool.bad.len(),
        val_pool.good.len(),
        val_pool.bad.len(),
    );

    // ---------------- 1. 提取单果补丁特征与基础外观嵌入（支持 DINOv2 或 CNN 回退） ----------------
    let dino_opt: Option<&VitBackbone> = base_model.dino();
    let patch_grid = cfg
        .dino
        .as_ref()
        .map(|d| (csz / d.patch_size, csz / d.patch_size))
        .unwrap_or((0, 0));

    let extract_views = |p: &CustomPool,
                         orients: &[(bool, bool)],
                         start_id: usize|
     -> Result<Vec<NutViewCache>, String> {
        let mut raw_imgs = Vec::new();
        let mut shells = Vec::new();
        let mut meta = Vec::new();
        let mut next_id = start_id;

        for (im, g_idx) in &p.good {
            let id = next_id;
            next_id += 1;
            for &(fx, fy) in orients {
                let aug = if fx || fy {
                    flip_rgb_image(im, fx, fy)
                } else {
                    im.clone()
                };
                let full_b = BBox {
                    x1: 0.0,
                    y1: 0.0,
                    x2: aug.width as f32,
                    y2: aug.height as f32,
                };
                shells.push(aug.shell_descriptor(full_b));
                let lb = letterbox_crop_for_classifier(&aug, csz);
                raw_imgs.push(if dino_opt.is_some() {
                    normalize_imagenet_hwc(&lb)
                } else {
                    lb
                });
                meta.push((false, *g_idx, Vec::<usize>::new(), id));
            }
        }
        for (im, defs) in &p.bad {
            let id = next_id;
            next_id += 1;
            for &(fx, fy) in orients {
                let aug = if fx || fy {
                    flip_rgb_image(im, fx, fy)
                } else {
                    im.clone()
                };
                let full_b = BBox {
                    x1: 0.0,
                    y1: 0.0,
                    x2: aug.width as f32,
                    y2: aug.height as f32,
                };
                shells.push(aug.shell_descriptor(full_b));
                let lb = letterbox_crop_for_classifier(&aug, csz);
                raw_imgs.push(if dino_opt.is_some() {
                    normalize_imagenet_hwc(&lb)
                } else {
                    lb
                });
                meta.push((true, 0usize, defs.clone(), id));
            }
        }
        if raw_imgs.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::with_capacity(raw_imgs.len());
        if let Some(dino) = dino_opt {
            let refs: Vec<&[f32]> = raw_imgs.iter().map(Vec::as_slice).collect();
            let feats = dino.forward_batch(&device, &refs, csz, csz)?;
            // 优先使用基础模型已训练好的 dino_crop 提取高质量 Re-ID 嵌入，否则取 DINO CLS 前 embed_dim 维
            let base_weights = base_src.weights("model.safetensors")?;
            let crop_scope = base_weights.scope("");
            let base_crop_opt = if cfg.crop_arch == CropArch::Dinov2 {
                crate::rfdetr::DinoCropClassifier::load(&crop_scope, &cfg).ok()
            } else {
                None
            };
            let preds_opt = match &base_crop_opt {
                Some(cn) => Some(cn.predict_from_features(&device, &feats, &cfg)?),
                None => None,
            };
            for (idx, (vf, (is_bad, g_idx, defs, id))) in feats.into_iter().zip(meta).enumerate() {
                let neural = if let Some(preds) = &preds_opt {
                    preds[idx].embedding.clone()
                } else {
                    l2_normalize(&vf.cls[..cfg.embed_dim.min(vf.cls.len())])
                };
                let mut combined = Vec::with_capacity(neural.len() + shells[idx].len());
                for v in neural {
                    combined.push(v * 0.72);
                }
                for &v in &shells[idx] {
                    combined.push(v * 0.28);
                }
                out.push(NutViewCache {
                    embedding: l2_normalize(&combined),
                    patch_anomaly: 0.0,
                    is_bad,
                    inst_id: id,
                    cls_f16: pack_f16(&vf.cls),
                    patches_f16: pack_f16(&vf.patches),
                    good_type: g_idx,
                    defects: defs,
                });
            }
        } else {
            // 轻量 CNN 模型路径：使用合成表皮描述子 + 确定性填充构造目标向量
            for (idx, (is_bad, g_idx, defs, id)) in meta.into_iter().enumerate() {
                let mut combined = vec![0.0f32; cfg.embed_dim];
                for (c, &s) in shells[idx].iter().enumerate() {
                    combined[c % cfg.embed_dim] += s;
                }
                combined.extend_from_slice(&shells[idx]);
                out.push(NutViewCache {
                    embedding: l2_normalize(&combined),
                    patch_anomaly: 0.0,
                    is_bad,
                    inst_id: id,
                    cls_f16: Vec::new(),
                    patches_f16: Vec::new(),
                    good_type: g_idx,
                    defects: defs,
                });
            }
        }
        Ok(out)
    };

    let mut tr_views = extract_views(
        &train_pool,
        &[(false, false), (true, false), (false, true), (true, true)],
        1,
    )?;
    let mut va_views = extract_views(&val_pool, &[(false, false), (true, false)], 100_000)?;

    // 若未传入单果库，用合成演示序列补齐最小样本集（供单测与零数据 CI 闭环）
    if tr_views.is_empty() {
        let (frames, _) = crate::train::demo_sequence();
        let mut synth_pool = CustomPool::default();
        for (fi, frame) in frames.iter().enumerate() {
            let crop = crop_box_with_margin(
                frame,
                BBox {
                    x1: 24.0,
                    y1: 24.0,
                    x2: (frame.width.saturating_sub(24)) as f32,
                    y2: (frame.height.saturating_sub(24)) as f32,
                },
                0.0,
            );
            if fi < 2 {
                synth_pool.good.push((crop, 0));
            } else {
                synth_pool.bad.push((crop, vec![0]));
            }
        }
        tr_views = extract_views(&synth_pool, &[(false, false), (true, false)], 1)?;
    }

    // ---------------- 2. 轨道 A：空间 Patch-JEPA 邻域掩码自监督训练 ----------------
    let mut patch_net: Option<TrainPatchJepa> = None;
    let mut patch_auroc = 0.5f32;
    if let Some(dino_cfg) = &cfg.dino
        && jcfg.patch_hidden > 0
        && !tr_views.is_empty()
        && !tr_views[0].patches_f16.is_empty()
    {
        let c_dim = dino_cfg.hidden_size;
        let (gh, gw) = patch_grid;
        let base_weights = base_src.weights("model.safetensors")?;
        let mut pnet = TrainPatchJepa::load_from_scope(&base_weights.scope(""))
            .unwrap_or_else(|_| TrainPatchJepa::new(c_dim, jcfg.patch_hidden, &mut rng));

        let good_tr_idx: Vec<usize> = tr_views
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_bad)
            .map(|(i, _)| i)
            .collect();
        let patch_pool_idx: Vec<usize> = if good_tr_idx.len() >= 4 {
            good_tr_idx
        } else {
            (0..tr_views.len()).collect()
        };
        let p_steps = (jepa_steps / 2).max(20);
        let p_lr = (opts.lr * 1.2).clamp(3e-4, 2.5e-3);
        let t_p = Instant::now();

        gemm::with_device(&device, || -> Result<(), String> {
            for step in 1..=p_steps {
                let prog = (step - 1) as f32 / p_steps.max(1) as f32;
                let lr = p_lr * (0.05 + 0.95 * 0.5 * (1.0 + (PI * prog).cos()));
                let ema_beta = 0.990f32.min((1.0 + step as f32) / (10.0 + step as f32));
                let bsz = opts.batch_size.clamp(4, 16);
                let batch_p: Vec<Vec<f32>> = (0..bsz)
                    .map(|_| {
                        let vi = patch_pool_idx[rng.usize(patch_pool_idx.len())];
                        unpack_f16(&tr_views[vi].patches_f16)
                    })
                    .collect();
                pnet.zero_grad();
                let loss = pnet.forward_backward_batch(
                    &batch_p,
                    gh,
                    gw,
                    0.45,
                    true,
                    false,
                    Some(&mut rng),
                );
                pnet.step_adamw(lr, 1e-3, 2.0, step, ema_beta);
                let log_every = (p_steps / 5).max(1);
                if step == 1 || step % log_every == 0 || step == p_steps {
                    eprintln!(
                        "  patch-jepa step {:>4}/{} ({:>4.1}s) | lr={:.5} | masked_loss={:.4}",
                        step,
                        p_steps,
                        t_p.elapsed().as_secs_f64(),
                        lr,
                        loss,
                    );
                }
            }
            Ok(())
        })?;

        // 在留出健康果上标定 (anomaly_mean, anomaly_std) 并计算健康 vs 坏果零样本 AUROC
        let cal_src = if !va_views.is_empty() {
            &va_views
        } else {
            &tr_views
        };
        let mut good_res = Vec::new();
        let mut bad_res = Vec::new();
        for v in cal_src {
            let r = pnet.eval_crop_composite(&unpack_f16(&v.patches_f16), gh, gw);
            if v.is_bad {
                bad_res.push(r);
            } else {
                good_res.push(r);
            }
        }
        if !good_res.is_empty() {
            let mean = good_res.iter().sum::<f32>() / good_res.len() as f32;
            let var = good_res
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f32>()
                / good_res.len() as f32;
            jcfg.anomaly_mean = mean;
            jcfg.anomaly_std = var.sqrt().max(0.01);
        }
        patch_auroc = compute_auroc(&good_res, &bad_res);
        // 仅当留出验证集零样本 AUROC ≥ 0.72（强区分度）时才开启异常概率增益，彻底杜绝跨域反相残差干扰好坏主分类器。
        jcfg.anomaly_weight = if patch_auroc >= 0.80 {
            0.12
        } else if patch_auroc >= 0.72 {
            0.06
        } else {
            0.0
        };
        eprintln!(
            "[nncoss vision jepa] 空间 Patch-JEPA 标定完成：健康残差 mean={:.4} std={:.4} | 零样本好/坏 AUROC={:.3} | anomaly_weight={:.2}",
            jcfg.anomaly_mean, jcfg.anomaly_std, patch_auroc, jcfg.anomaly_weight
        );

        // 回填每张单果的真实 patch_anomaly z-score 供时序 JEPA 使用
        for v in tr_views.iter_mut().chain(va_views.iter_mut()) {
            let comp = pnet.eval_crop_composite(&unpack_f16(&v.patches_f16), gh, gw);
            v.patch_anomaly =
                ((comp - jcfg.anomaly_mean) / jcfg.anomaly_std.max(1e-4)).clamp(-4.0, 8.0);
        }
        patch_net = Some(pnet);
    }

    // ---------------- 3. 轨道 B：时序 OT-JEPA 世界模型 + Temporal-MIL 训练 ----------------
    let mut tr_transitions = Vec::new();
    let mut tr_tracklets = Vec::new();
    if let Some(seq_dir) = &opts.seq_dir {
        let (st, sk) = harvest_sequence_tracklets(&base_model, seq_dir, obs_emb_dim)?;
        eprintln!(
            "[nncoss vision jepa] 从无标注视频/连拍目录 {} 提取真实轨迹转移 {} 条、滚转轨迹 {} 条",
            seq_dir.display(),
            st.len(),
            sk.len()
        );
        tr_transitions.extend(st);
        tr_tracklets.extend(sk);
    }
    let syn_trans_n = (tr_views.len() * 2).clamp(256, 8000);
    let syn_track_n = (tr_views.len()).clamp(128, 3200);
    let (syn_t, syn_k) = build_synthetic_rolling_temporal_data(
        &tr_views,
        obs_emb_dim,
        syn_trans_n,
        syn_track_n,
        &mut rng,
    );
    tr_transitions.extend(syn_t);
    tr_tracklets.extend(syn_k);

    let (va_transitions, va_tracklets) = if !va_views.is_empty() {
        build_synthetic_rolling_temporal_data(&va_views, obs_emb_dim, 400, 300, &mut rng)
    } else {
        build_synthetic_rolling_temporal_data(&tr_views, obs_emb_dim, 64, 64, &mut rng)
    };

    // 仅当存在真实 RF-DETR 解码查询监督时才启用并导出 track_query_proj，
    // 防止未受监督的随机投影向量注入解码器干扰既有高精度提议。
    let has_tq_supervision = tr_transitions
        .iter()
        .any(|t| !t.track_query_target.is_empty());
    if !has_tq_supervision {
        jcfg.enable_track_queries = false;
        cfg.jepa = Some(jcfg.clone());
    }

    let base_weights = base_src.weights("model.safetensors")?;
    let mut tnet = TrainTemporalJepa::load_from_scope(&base_weights.scope(""), &cfg)
        .unwrap_or_else(|_| TrainTemporalJepa::new(&cfg, &jcfg, &mut rng));
    let t_lr = (opts.lr * 1.2).clamp(3e-4, 2.5e-3);
    let t_start = Instant::now();
    let mut best_val_cos = -1.0f32;
    let mut best_val_acc = 0.0f32;

    gemm::with_device(&device, || -> Result<(), String> {
        for step in 1..=jepa_steps {
            let prog = (step - 1) as f32 / jepa_steps.max(1) as f32;
            let lr = t_lr * (0.04 + 0.96 * 0.5 * (1.0 + (PI * prog).cos()));
            let ema_beta = 0.992f32.min((1.0 + step as f32) / (10.0 + step as f32));
            let tb = opts.batch_size.clamp(8, 32);

            let trans_batch: Vec<TemporalTransition> = (0..tb)
                .map(|_| tr_transitions[rng.usize(tr_transitions.len())].clone())
                .collect();
            let track_batch: Vec<TemporalTracklet> = (0..(tb / 2).max(4))
                .map(|_| tr_tracklets[rng.usize(tr_tracklets.len())].clone())
                .collect();

            tnet.zero_grad();
            let (tl, tcos, tbox) = tnet.transition_forward_backward(&trans_batch, true, false);
            let (ml, macc) = tnet.tracklet_mil_forward_backward(&track_batch, true, false);
            tnet.step_adamw(lr, 1e-3, 2.0, step, ema_beta);

            let log_every = (jepa_steps / 8).max(1);
            if step == 1 || step % log_every == 0 || step == jepa_steps {
                let (_, vcos, vbox) =
                    tnet.transition_forward_backward(&va_transitions, false, true);
                let (_, vacc) = tnet.tracklet_mil_forward_backward(&va_tracklets, false, true);
                best_val_cos = best_val_cos.max(vcos);
                best_val_acc = best_val_acc.max(vacc);
                eprintln!(
                    "  temporal-jepa step {:>4}/{} ({:>4.1}s) | lr={:.5} | loss={:.3}+{:.3} trCos={:.3} trBox={:.4} trAcc={:.1}% | valCos={:.3} valBox={:.4} valTrackAcc={:.1}%",
                    step,
                    jepa_steps,
                    t_start.elapsed().as_secs_f64(),
                    lr,
                    tl,
                    ml,
                    tcos,
                    tbox,
                    macc * 100.0,
                    vcos,
                    vbox,
                    vacc * 100.0,
                );
            }
        }
        Ok(())
    })?;

    // ---------------- 4. 可选：无标注图像 TTA 教师-学生半监督自训练 + 影子门控 ----------------
    let mut updated_crop_net: Option<TrainDinoCrop> = None;
    if let Some(unlab_dir) = &opts.unlabeled_dir
        && cfg.crop_arch == CropArch::Dinov2
        && let Some(dino) = dino_opt
    {
        let unlab_imgs = collect_sorted_images(unlab_dir)?;
        let mut pseudo_views: Vec<NutViewCache> = Vec::new();
        let mut p_inst = 500_000usize;
        for path in unlab_imgs.iter().take(200) {
            let Ok(bytes) = fs::read(path) else {
                continue;
            };
            let Ok(img) = RgbImage::decode(&bytes) else {
                continue;
            };
            let Ok(det_orig) = base_model.detect(&img, None) else {
                continue;
            };
            let flipped = flip_rgb_image(&img, true, false);
            let Ok(det_flip) = base_model.detect(&flipped, None) else {
                continue;
            };
            let w_f = img.width as f32;
            for obs in &det_orig.observations {
                if obs.det_score < 0.65 {
                    continue;
                }
                let mirrored = BBox {
                    x1: (w_f - obs.bbox.x2).max(0.0),
                    y1: obs.bbox.y1,
                    x2: (w_f - obs.bbox.x1).min(w_f),
                    y2: obs.bbox.y2,
                };
                let Some(mate) = det_flip
                    .observations
                    .iter()
                    .find(|m| m.bbox.iou(mirrored) >= 0.68)
                else {
                    continue;
                };
                // 严格双向 TTA 一致性筛选伪标签
                let avg_bp = 0.5 * (obs.bad_prob + mate.bad_prob);
                let is_pseudo_good = avg_bp <= 0.12 && (obs.bad_prob - mate.bad_prob).abs() <= 0.10;
                let is_pseudo_bad = avg_bp >= 0.88 && (obs.bad_prob - mate.bad_prob).abs() <= 0.12;
                if !is_pseudo_good && !is_pseudo_bad {
                    continue;
                }
                let crop = crop_box_with_margin(&img, obs.bbox, 0.03);
                let lb = letterbox_crop_for_classifier(&crop, csz);
                let norm = normalize_imagenet_hwc(&lb);
                let Ok(vf) = dino.forward(&device, &norm, csz, csz) else {
                    continue;
                };
                let best_g = obs
                    .good_type_probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.1.total_cmp(&b.1.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let defs: Vec<usize> = obs
                    .bad_type_probs
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, p))| *p >= 0.60)
                    .map(|(i, _)| i)
                    .collect();
                p_inst += 1;
                pseudo_views.push(NutViewCache {
                    embedding: obs.embedding.clone(),
                    patch_anomaly: 0.0,
                    is_bad: is_pseudo_bad,
                    inst_id: p_inst,
                    cls_f16: pack_f16(&vf.cls),
                    patches_f16: pack_f16(&vf.patches),
                    good_type: best_g,
                    defects: defs,
                });
            }
        }
        eprintln!(
            "[nncoss vision self-train] 无标注目录 {} TTA 筛选出高置信伪标签 {} 颗（好 {} / 坏 {}）",
            unlab_dir.display(),
            pseudo_views.len(),
            pseudo_views.iter().filter(|v| !v.is_bad).count(),
            pseudo_views.iter().filter(|v| v.is_bad).count(),
        );
        if pseudo_views.len() >= 8 {
            let bw = base_src.weights("model.safetensors")?;
            if let Ok(mut cnet) = TrainDinoCrop::load_from_scope(&bw.scope(""), cfg.clone()) {
                let eval_set = if !va_views.is_empty() {
                    &va_views
                } else {
                    &tr_views
                };
                let eval_fn = |net: &mut TrainDinoCrop, set: &[NutViewCache]| {
                    let cls: Vec<Vec<f32>> = set.iter().map(|v| unpack_f16(&v.cls_f16)).collect();
                    let pat: Vec<Vec<f32>> =
                        set.iter().map(|v| unpack_f16(&v.patches_f16)).collect();
                    let yb: Vec<f32> = set
                        .iter()
                        .map(|v| if v.is_bad { 1.0 } else { 0.0 })
                        .collect();
                    let yg: Vec<usize> = set.iter().map(|v| v.good_type).collect();
                    let yd: Vec<Vec<usize>> = set.iter().map(|v| v.defects.clone()).collect();
                    let pids: Vec<usize> = set.iter().map(|v| v.inst_id).collect();
                    net.forward_backward(&cls, &pat, &yb, &yg, &yd, &pids, false, true, None)
                        .1
                };
                let base_ev = eval_fn(&mut cnet, eval_set);
                let base_score = base_ev.balanced_acc() * 0.7 + base_ev.def_f1() * 0.3;
                let base_snap = cnet.snapshot_ema();

                let rounds = opts.self_train_rounds.max(1);
                let adapt_steps = 80 * rounds;
                let pseudo_good: Vec<&NutViewCache> =
                    pseudo_views.iter().filter(|v| !v.is_bad).collect();
                let pseudo_bad: Vec<&NutViewCache> =
                    pseudo_views.iter().filter(|v| v.is_bad).collect();
                gemm::with_device(&device, || -> Result<(), String> {
                    for step in 1..=adapt_steps {
                        // 50/50 混合锚定训练集 + 好/坏均衡无标注高置信伪标签防漂移
                        let mut cls = Vec::with_capacity(16);
                        let mut pat = Vec::with_capacity(16);
                        let mut yb = Vec::with_capacity(16);
                        let mut yg = Vec::with_capacity(16);
                        let mut yd = Vec::with_capacity(16);
                        let mut pids = Vec::with_capacity(16);
                        for slot in 0..16 {
                            let v = if slot % 2 == 0 && !tr_views.is_empty() {
                                &tr_views[rng.usize(tr_views.len())]
                            } else if slot % 4 == 1 && !pseudo_good.is_empty() {
                                pseudo_good[rng.usize(pseudo_good.len())]
                            } else if slot % 4 == 3 && !pseudo_bad.is_empty() {
                                pseudo_bad[rng.usize(pseudo_bad.len())]
                            } else {
                                &pseudo_views[rng.usize(pseudo_views.len())]
                            };
                            cls.push(unpack_f16(&v.cls_f16));
                            pat.push(unpack_f16(&v.patches_f16));
                            yb.push(if v.is_bad { 1.0 } else { 0.0 });
                            yg.push(v.good_type);
                            yd.push(v.defects.clone());
                            pids.push(v.inst_id);
                        }
                        cnet.zero_grad();
                        let _ = cnet.forward_backward(
                            &cls,
                            &pat,
                            &yb,
                            &yg,
                            &yd,
                            &pids,
                            true,
                            false,
                            Some(&mut rng),
                        );
                        cnet.step_adamw(2.5e-4, 1e-2, 1.5, step as u32, 0.992);
                    }
                    Ok(())
                })?;

                let after_ev = eval_fn(&mut cnet, eval_set);
                let after_score = after_ev.balanced_acc() * 0.7 + after_ev.def_f1() * 0.3;
                if cnet.all_finite()
                    && after_score >= base_score
                    && after_ev.balanced_acc() + 0.002 >= base_ev.balanced_acc()
                {
                    eprintln!(
                        "[nncoss vision self-train] 影子门控通过：锚定 bal={:.1}%→{:.1}% defF1={:.1}%→{:.1}%，晋升自训练精判权重",
                        base_ev.balanced_acc() * 100.0,
                        after_ev.balanced_acc() * 100.0,
                        base_ev.def_f1() * 100.0,
                        after_ev.def_f1() * 100.0,
                    );
                    updated_crop_net = Some(cnet);
                } else {
                    eprintln!(
                        "[nncoss vision self-train] 影子门控拦截：锚定 bal={:.1}%→{:.1}% defF1={:.1}%→{:.1}%（综合 {:.3} < 基线 {:.3}），安全回滚保留原冠军权重",
                        base_ev.balanced_acc() * 100.0,
                        after_ev.balanced_acc() * 100.0,
                        base_ev.def_f1() * 100.0,
                        after_ev.def_f1() * 100.0,
                        after_score,
                        base_score
                    );
                    cnet.restore_ema(&base_snap);
                }
            }
        }
    }

    // ---------------- 5. 原子打包为单个自包含 `.nncoss` 模型包 ----------------
    cfg.jepa = Some(jcfg);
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

    let mut total_params =
        copy_base_weights_filtered(&mut builder, &base_src, true, updated_crop_net.is_some())?;
    if let Some(cnet) = &mut updated_crop_net {
        cnet.export(&mut builder, true)?;
        total_params += cnet.param_count();
    }
    if let Some(pnet) = &mut patch_net {
        pnet.export(&mut builder, true)?;
        total_params += pnet.param_count();
    }
    tnet.export(&mut builder, true)?;
    total_params += tnet.param_count();

    let packed = builder.finish(&opts.output)?;
    let elapsed_secs = started.elapsed().as_secs_f64();
    eprintln!(
        "[nncoss vision jepa] 融合导出完成：{}（{:.2} MB，{} 参数，耗时 {:.1}s | Patch-JEPA AUROC={:.3} | Temporal valCos={:.3} valTrackAcc={:.1}%）",
        opts.output.display(),
        packed.bytes as f64 / 1e6,
        total_params,
        elapsed_secs,
        patch_auroc,
        best_val_cos,
        best_val_acc * 100.0,
    );

    Ok(TrainReport {
        packed,
        params: total_params,
        elapsed_secs,
        good_bad_acc: best_val_acc,
        good_subtype_acc: patch_auroc,
        bad_defect_f1: best_val_cos.max(0.0),
        reid_pos_sim: best_val_cos.max(0.0),
        reid_neg_sim: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jepa_patch_and_temporal_gradcheck() {
        let mut rng = Rng::new(202612);
        let eps = 1e-3f32;

        // 1) 空间 Patch-JEPA 有限差分梯度校验
        let mut pnet = TrainPatchJepa::new(6, 8, &mut rng);
        let patches = vec![(0..4 * 6).map(|_| rng.normal() * 0.4).collect::<Vec<_>>()];
        pnet.zero_grad();
        let _ = pnet.forward_backward_batch(&patches, 2, 2, 0.0, true, false, None);
        let ana_fc2 = pnet.fc2.weight.grad.clone();
        for (i, &ana) in ana_fc2.iter().take(12).enumerate() {
            let orig = pnet.fc2.weight.data[i];
            pnet.fc2.weight.data[i] = orig + eps;
            let lp = pnet.forward_backward_batch(&patches, 2, 2, 0.0, false, false, None);
            pnet.fc2.weight.data[i] = orig - eps;
            let lm = pnet.forward_backward_batch(&patches, 2, 2, 0.0, false, false, None);
            pnet.fc2.weight.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana).abs() < 3e-3,
                "patch fc2[{i}] num={num} ana={ana}"
            );
        }

        // 2) 时序 OT-JEPA 转移预测有限差分梯度校验
        let mut vcfg = VisionConfig::chestnut_default();
        vcfg.embed_dim = 4;
        let jcfg = JepaConfig {
            patch_hidden: 0,
            latent_dim: 6,
            predictor_hidden: 8,
            ..JepaConfig::default()
        };
        let mut tnet = TrainTemporalJepa::new(&vcfg, &jcfg, &mut rng);
        let od = tnet.obs_dim;
        let batch = vec![
            TemporalTransition {
                obs_t: (0..od).map(|_| rng.normal() * 0.3).collect(),
                box_t: [0.3, 0.4, 0.2, 0.2],
                motion: [0.05, -0.02, 0.0, 0.0, 1.0],
                obs_next: (0..od).map(|_| rng.normal() * 0.3).collect(),
                box_next: [0.36, 0.37, 0.21, 0.19],
                track_query_target: Vec::new(),
            },
            TemporalTransition {
                obs_t: (0..od).map(|_| rng.normal() * 0.3).collect(),
                box_t: [0.7, 0.5, 0.15, 0.16],
                motion: [-0.04, 0.03, 0.0, 0.0, 1.0],
                obs_next: (0..od).map(|_| rng.normal() * 0.3).collect(),
                box_next: [0.65, 0.54, 0.15, 0.17],
                track_query_target: Vec::new(),
            },
        ];
        tnet.zero_grad();
        let _ = tnet.transition_forward_backward(&batch, true, false);
        let ana_pred = tnet.pred_fc2.weight.grad.clone();
        for (i, &ana) in ana_pred.iter().take(12).enumerate() {
            let orig = tnet.pred_fc2.weight.data[i];
            tnet.pred_fc2.weight.data[i] = orig + eps;
            let lp = tnet.transition_forward_backward(&batch, false, false).0;
            tnet.pred_fc2.weight.data[i] = orig - eps;
            let lm = tnet.transition_forward_backward(&batch, false, false).0;
            tnet.pred_fc2.weight.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana).abs() < 3e-3,
                "temporal pred_fc2[{i}] num={num} ana={ana}"
            );
        }

        // 3) Temporal Gated-MIL 多视角轨迹分类梯度校验
        let tracks = vec![
            TemporalTracklet {
                views_obs: vec![
                    (0..od).map(|_| rng.normal() * 0.3).collect(),
                    (0..od).map(|_| rng.normal() * 0.3).collect(),
                ],
                peak_anomaly: 0.2,
                mean_anomaly: 0.1,
                track_is_bad: 0.0,
                weight: 1.0,
            },
            TemporalTracklet {
                views_obs: vec![
                    (0..od).map(|_| rng.normal() * 0.3).collect(),
                    (0..od).map(|_| rng.normal() * 0.3).collect(),
                ],
                peak_anomaly: 2.5,
                mean_anomaly: 1.2,
                track_is_bad: 1.0,
                weight: 1.0,
            },
        ];
        tnet.zero_grad();
        let _ = tnet.tracklet_mil_forward_backward(&tracks, true, false);
        let ana_mil = tnet.mil_w.weight.grad.clone();
        for (i, &ana) in ana_mil.iter().enumerate() {
            let orig = tnet.mil_w.weight.data[i];
            tnet.mil_w.weight.data[i] = orig + eps;
            let lp = tnet.tracklet_mil_forward_backward(&tracks, false, false).0;
            tnet.mil_w.weight.data[i] = orig - eps;
            let lm = tnet.tracklet_mil_forward_backward(&tracks, false, false).0;
            tnet.mil_w.weight.data[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (num - ana).abs() < 3e-3,
                "temporal mil_w[{i}] num={num} ana={ana}"
            );
        }
    }

    #[test]
    fn jepa_end_to_end_train_pack_and_gpu_parity() {
        use crate::config::DinoBackboneConfig;
        use crate::jepa::JepaWorldModel;
        use nncoss_nn::{Content, Device, DeviceKind, DeviceOptions, PackageBuilder, Source};

        let mut rng = Rng::new(202613);
        let mut vcfg = VisionConfig::chestnut_default();
        vcfg.embed_dim = 8;
        vcfg.dino = Some(DinoBackboneConfig {
            hidden_size: 8,
            num_attention_heads: 2,
            num_hidden_layers: 1,
            patch_size: 14,
            image_size: 28,
            num_register_tokens: 0,
            layer_norm_eps: 1e-6,
            window_block_indexes: Vec::new(),
            num_windows: 1,
            out_indices: vec![0],
        });
        let jcfg = JepaConfig {
            patch_hidden: 12,
            latent_dim: 16,
            predictor_hidden: 20,
            enable_track_queries: false,
            enable_temporal_mil: true,
            anomaly_mean: 0.2,
            anomaly_std: 0.1,
            anomaly_weight: 0.15,
        };
        vcfg.jepa = Some(jcfg.clone());

        let mut pnet = TrainPatchJepa::new(8, jcfg.patch_hidden, &mut rng);
        let mut tnet = TrainTemporalJepa::new(&vcfg, &jcfg, &mut rng);

        // 训练几步并打包成真实 .nncoss 权重段
        let patches: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..4 * 8).map(|_| rng.normal() * 0.35).collect())
            .collect();
        for step in 1..=4 {
            pnet.zero_grad();
            let _ = pnet.forward_backward_batch(&patches, 2, 2, 0.4, true, false, Some(&mut rng));
            pnet.step_adamw(1e-2, 1e-2, 1.0, step, 0.9);
        }
        let od = tnet.obs_dim;
        let trans = vec![TemporalTransition {
            obs_t: (0..od).map(|_| rng.normal() * 0.3).collect(),
            box_t: [0.35, 0.45, 0.18, 0.18],
            motion: [0.04, -0.02, 0.0, 0.0, 1.0],
            obs_next: (0..od).map(|_| rng.normal() * 0.3).collect(),
            box_next: [0.39, 0.43, 0.18, 0.18],
            track_query_target: Vec::new(),
        }];
        let tks = vec![TemporalTracklet {
            views_obs: vec![trans[0].obs_t.clone(), trans[0].obs_next.clone()],
            peak_anomaly: 1.8,
            mean_anomaly: 0.9,
            track_is_bad: 1.0,
            weight: 1.0,
        }];
        for step in 1..=4 {
            tnet.zero_grad();
            let _ = tnet.transition_forward_backward(&trans, true, false);
            let _ = tnet.tracklet_mil_forward_backward(&tks, true, false);
            tnet.step_adamw(1e-2, 1e-2, 1.0, step, 0.9);
        }

        let dir = std::env::temp_dir().join("nncoss_jepa_gpu_parity_test");
        let _ = std::fs::create_dir_all(&dir);
        let pkg_path = dir.join("jepa_unit.nncoss");
        {
            let mut b = PackageBuilder::new(KIND);
            b.format_label("f32");
            let cfg_bytes = serde_json::to_vec(&vcfg).expect("cfg json");
            b.file("config.json", Content::Bytes(cfg_bytes))
                .expect("cfg");
            pnet.export(&mut b, true).expect("export patch");
            tnet.export(&mut b, true).expect("export temporal");
            b.finish(&pkg_path).expect("finish");
        }

        let src = Source::open(&pkg_path).expect("open");
        let weights = src.weights("model.safetensors").expect("weights");
        let scope = weights.scope("");
        let jepa = JepaWorldModel::load(&scope, &vcfg).expect("load jepa");

        let emb = vec![0.15f32; vcfg.embed_dim + SHELL_DESC_DIM];
        let p_cpu = jepa
            .patch
            .as_ref()
            .expect("patch")
            .score_patches(&Device::Cpu, &patches[0], 2, 2, &jcfg)
            .expect("cpu patch");
        assert!(
            p_cpu.mean_residual > 1e-4 && p_cpu.top4_residual >= p_cpu.mean_residual,
            "patch residual must normalize raw DINO vectors: {:?}",
            p_cpu
        );
        let z_cpu = jepa
            .temporal
            .encode_observation(&Device::Cpu, &emb, [0.35, 0.45, 0.18, 0.18], p_cpu.z_score)
            .expect("cpu enc");
        let (nz_cpu, nb_cpu) = jepa
            .temporal
            .predict_next(
                &Device::Cpu,
                &z_cpu,
                [0.35, 0.45, 0.18, 0.18],
                [0.04, -0.02, 0.0, 0.0, 1.0],
            )
            .expect("cpu next");
        let mil_cpu = jepa
            .temporal
            .aggregate_track_quality(&Device::Cpu, &[z_cpu.clone(), nz_cpu.clone()], 1.8, 0.9)
            .expect("cpu mil")
            .expect("some");

        let gpu_required = std::env::var("NNCOSS_GPU_REQUIRED").is_ok();
        let gpu_dev = Device::open_with(&DeviceOptions {
            kind: DeviceKind::Gpu,
            ..DeviceOptions::default()
        });
        match gpu_dev {
            Ok(gpu) => {
                let p_gpu = jepa
                    .patch
                    .as_ref()
                    .expect("patch")
                    .score_patches(&gpu, &patches[0], 2, 2, &jcfg)
                    .expect("gpu patch");
                let z_gpu = jepa
                    .temporal
                    .encode_observation(&gpu, &emb, [0.35, 0.45, 0.18, 0.18], p_gpu.z_score)
                    .expect("gpu enc");
                let (nz_gpu, nb_gpu) = jepa
                    .temporal
                    .predict_next(
                        &gpu,
                        &z_gpu,
                        [0.35, 0.45, 0.18, 0.18],
                        [0.04, -0.02, 0.0, 0.0, 1.0],
                    )
                    .expect("gpu next");
                let mil_gpu = jepa
                    .temporal
                    .aggregate_track_quality(&gpu, &[z_gpu.clone(), nz_gpu.clone()], 1.8, 0.9)
                    .expect("gpu mil")
                    .expect("some");

                assert_eq!(
                    p_cpu.z_score.to_bits(),
                    p_gpu.z_score.to_bits(),
                    "patch anomaly must be 0-ULP bit-exact: cpu={} gpu={}",
                    p_cpu.z_score,
                    p_gpu.z_score
                );
                for (a, b) in z_cpu.iter().zip(&z_gpu) {
                    assert_eq!(a.to_bits(), b.to_bits(), "z 0-ULP mismatch: {a} vs {b}");
                }
                for (a, b) in nz_cpu.iter().zip(&nz_gpu) {
                    assert_eq!(a.to_bits(), b.to_bits(), "nz 0-ULP mismatch: {a} vs {b}");
                }
                for (a, b) in nb_cpu.iter().zip(&nb_gpu) {
                    assert_eq!(a.to_bits(), b.to_bits(), "nb 0-ULP mismatch: {a} vs {b}");
                }
                assert_eq!(
                    mil_cpu.to_bits(),
                    mil_gpu.to_bits(),
                    "mil 0-ULP mismatch: cpu={mil_cpu} gpu={mil_gpu}"
                );
            }
            Err(err) => {
                assert!(
                    !gpu_required,
                    "NNCOSS_GPU_REQUIRED=1 但打开 GPU 失败：{err}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
