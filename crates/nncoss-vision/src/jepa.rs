//! 双轨目标级 JEPA（Joint Embedding Predictive Architecture）时空世界模型推理引擎。
//!
//! 全部重算子均复用 `nncoss-nn` 通用层（`Linear`、`LayerNorm`、`Activation`），零新增 SPIR-V 内核，
//! 在 CPU AVX2、Vulkan GPU 与 `wasm32-unknown-unknown` 上严格 0-ULP 逐位一致：
//!
//! 1. **轨道 A — 空间 Patch-JEPA 异常残差预测器（[`PatchJepaPredictor`]）**：
//!    在 Stage-2 单果 `P×P` DINOv2 补丁网格上，仅依据 8 邻域上下文补丁预测中心补丁特征；
//!    光滑健康果壳残差极低，虫眼/霉斑/裂口乃至训练集未见过的新型缺陷会立即产生高残差尖峰。
//! 2. **轨道 B — 时序目标级世界模型（[`TemporalJepaWorldModel`]）**：
//!    - 将单帧外观嵌入 + 归一化几何 + 异常度映射为轨迹潜状态 `s_t ∈ R^D`；
//!    - 依据运动/滚转速度动作 `v_t = [Δcx, Δcy, Δw, Δh, Δt]` 在隐空间推演下一帧
//!      `(ŝ_{t+1}, b̂_{t+1})`，支持短时遮挡多步 rollout 与抗翻面追踪关联；
//!    - 通过 Temporal Gated-MIL 聚合跨帧多视角隐状态，输出抗运动模糊的时序好坏概率；
//!    - 当检测器为 `RfDetr` 时，将活跃预测轨迹投影为 **Track Query** 直接注入 Deformable DETR 解码器。

use nncoss_nn::layers::{Activation, LayerNorm, Linear, VitFeatures};
use nncoss_nn::math::{exp, tanh};
use nncoss_nn::{Device, Scope};

use crate::config::{DetectorArch, JepaConfig, VisionConfig};
use crate::model::sigmoid;
use crate::tracker::{BBox, l2_normalize};

/// 单果壳面颜色/纹理描述子固定维度（与 `RgbImage::shell_descriptor` 保持一致）。
pub(crate) const SHELL_DESC_DIM: usize = 12;
/// 观察向量附加几何与异常维数：`[cx, cy, w, h, anomaly_z]`。
pub(crate) const OBS_META_DIM: usize = 5;
/// 时序预测器输入附加几何与运动动作维数：`[cx, cy, w, h, vx, vy, vw, vh, dt_norm]`。
pub(crate) const PRED_ACTION_DIM: usize = 9;

/// 单颗板栗的 8 邻域 Patch-JEPA 隐空间预测残差分析结果。
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchAnomalyReport {
    /// 全补丁平均余弦预测残差 `1 - cos(ẑ, z) ∈ [0, 2]`。
    pub mean_residual: f32,
    /// 最大局部残差峰值（对 2 mm 虫眼/局部霉斑高度敏感）。
    pub max_residual: f32,
    /// 前 4 高残差补丁均值（抑制单像素噪声）。
    pub top4_residual: f32,
    /// 经健康果壳基准标定后的异常 z-score（正常果壳 ≤ 0，异常果壳显著 > 0）。
    pub z_score: f32,
}

/// 由时序 OT-JEPA 预测并投射给下一帧 RF-DETR 解码器的活跃轨迹先验（Track Query）。
#[derive(Debug, Clone)]
pub struct TrackQueryPrior {
    pub track_id: u64,
    /// 投影到 RF-DETR `d_model` 维的查询特征。
    pub query_feat: Vec<f32>,
    /// 预测的下一帧 Letterbox 归一化参考框 `[cx, cy, w, h] ∈ [0, 1]`。
    pub ref_box: [f32; 4],
}

/// 构造 `P×P` 补丁的严格留一法 8 邻域上下文 `[N_p, C + 2]`（不含中心补丁本身，防止恒等作弊）。
pub(crate) fn build_patch_neighbor_context(
    patches: &[f32],
    gh: usize,
    gw: usize,
    c_dim: usize,
) -> Vec<f32> {
    let n_p = gh * gw;
    let in_dim = c_dim + 2;
    let mut ctx = vec![0.0f32; n_p * in_dim];
    if n_p == 0 || c_dim == 0 {
        return ctx;
    }
    let gh_f = gh.max(1) as f32;
    let gw_f = gw.max(1) as f32;

    for y in 0..gh {
        let ny = 2.0 * (y as f32 + 0.5) / gh_f - 1.0;
        for x in 0..gw {
            let nx = 2.0 * (x as f32 + 0.5) / gw_f - 1.0;
            let dst = &mut ctx[(y * gw + x) * in_dim..(y * gw + x + 1) * in_dim];
            let mut cnt = 0usize;
            for dy in -1isize..=1 {
                let sy = y as isize + dy;
                if sy < 0 || sy >= gh as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let sx = x as isize + dx;
                    if sx < 0 || sx >= gw as isize {
                        continue;
                    }
                    let src = &patches[(sy as usize * gw + sx as usize) * c_dim
                        ..(sy as usize * gw + sx as usize + 1) * c_dim];
                    for c in 0..c_dim {
                        dst[c] += src[c];
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0 / cnt as f32;
                for v in &mut dst[..c_dim] {
                    *v *= inv;
                }
            } else {
                // 极端 1×1 退化场景
                let src = &patches[(y * gw + x) * c_dim..(y * gw + x + 1) * c_dim];
                dst[..c_dim].copy_from_slice(src);
            }
            dst[c_dim] = ny;
            dst[c_dim + 1] = nx;
        }
    }
    ctx
}

/// 统计单果全部补丁余弦预测残差并计算健康基准 z-score。
pub(crate) fn summarize_patch_residuals(
    pred: &[f32],
    target: &[f32],
    n_p: usize,
    c_dim: usize,
    cfg: &JepaConfig,
) -> PatchAnomalyReport {
    if n_p == 0 || c_dim == 0 {
        return PatchAnomalyReport::default();
    }
    let mut res = Vec::with_capacity(n_p);
    let mut sum = 0.0f32;
    let mut max_r = 0.0f32;
    for p in 0..n_p {
        let a = &pred[p * c_dim..(p + 1) * c_dim];
        let b = &target[p * c_dim..(p + 1) * c_dim];
        let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
        for (&x, &y) in a.iter().zip(b) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let denom = (na * nb).sqrt();
        let cos = if denom > 1e-8 {
            (dot / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let r = (1.0 - cos).clamp(0.0, 2.0);
        sum += r;
        if r > max_r {
            max_r = r;
        }
        res.push(r);
    }
    res.sort_by(|a, b| b.total_cmp(a));
    let k = res.len().min(4);
    let top4 = res[..k].iter().sum::<f32>() / k as f32;
    let mean = sum / n_p as f32;
    // 用 0.45*mean + 0.55*top4 兼顾局部虫眼尖峰与整体风干/霉变残差
    let composite = 0.45 * mean + 0.55 * top4;
    let z = ((composite - cfg.anomaly_mean) / cfg.anomaly_std.max(1e-4)).clamp(-4.0, 8.0);
    PatchAnomalyReport {
        mean_residual: mean,
        max_residual: max_r,
        top4_residual: top4,
        z_score: z,
    }
}

/// 依据标定异常度微调单帧坏果概率（仅对显著高于健康果壳分布的高残差样本提供正向异常提醒）。
#[inline]
pub(crate) fn fuse_anomaly_bad_prob(base_bad_prob: f32, anomaly_z: f32, cfg: &JepaConfig) -> f32 {
    if cfg.anomaly_weight <= 0.0 || !anomaly_z.is_finite() {
        return base_bad_prob;
    }
    // 仅在异常度超过 +1.25σ 时对 logit 施加温和正向增益，防止拉高健康板栗误杀率
    let excess = (anomaly_z - 1.25).clamp(0.0, 5.0);
    if excess <= 0.0 {
        return base_bad_prob;
    }
    let p = base_bad_prob.clamp(1e-5, 1.0 - 1e-5);
    let logit = (p / (1.0 - p)).ln() + cfg.anomaly_weight * excess;
    sigmoid(logit)
}

/// 构造时序 JEPA 目标编码输入：`[embedding_padded(obs_emb_dim) || cx_n, cy_n, w_n, h_n, anomaly_z_scaled]`。
pub(crate) fn build_jepa_obs_input(
    embedding: &[f32],
    obs_emb_dim: usize,
    norm_box: [f32; 4],
    anomaly_z: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; obs_emb_dim + OBS_META_DIM];
    let copy_n = embedding.len().min(obs_emb_dim);
    out[..copy_n].copy_from_slice(&embedding[..copy_n]);
    out[obs_emb_dim] = norm_box[0].clamp(0.0, 1.0);
    out[obs_emb_dim + 1] = norm_box[1].clamp(0.0, 1.0);
    out[obs_emb_dim + 2] = norm_box[2].clamp(0.0, 1.0);
    out[obs_emb_dim + 3] = norm_box[3].clamp(0.0, 1.0);
    out[obs_emb_dim + 4] = (anomaly_z / 4.0).clamp(-1.5, 2.0);
    out
}

/// 构造时序 JEPA 运动条件预测器输入：`[s_t(D) || cx, cy, w, h, vx, vy, vw, vh, dt_norm]`。
pub(crate) fn build_jepa_pred_input(
    latent: &[f32],
    latent_dim: usize,
    norm_box: [f32; 4],
    motion: [f32; 5],
) -> Vec<f32> {
    let mut out = vec![0.0f32; latent_dim + PRED_ACTION_DIM];
    let n = latent.len().min(latent_dim);
    out[..n].copy_from_slice(&latent[..n]);
    out[latent_dim..latent_dim + 4].copy_from_slice(&norm_box);
    out[latent_dim + 4..latent_dim + 9].copy_from_slice(&motion);
    out
}

/// 将预测器输出的非线性微调量叠加到常速物理外推框，确保平滑有界且不飞出画面。
#[inline]
pub(crate) fn apply_jepa_box_delta(
    norm_box: [f32; 4],
    motion: [f32; 5],
    raw_delta: [f32; 4],
) -> [f32; 4] {
    let dt = motion[4].clamp(0.1, 4.0);
    let cx = (norm_box[0] + motion[0] * dt + 0.15 * tanh(raw_delta[0])).clamp(0.005, 0.995);
    let cy = (norm_box[1] + motion[1] * dt + 0.15 * tanh(raw_delta[1])).clamp(0.005, 0.995);
    let w = (norm_box[2] + motion[2] * dt + 0.10 * tanh(raw_delta[2])).clamp(0.005, 1.0);
    let h = (norm_box[3] + motion[3] * dt + 0.10 * tanh(raw_delta[3])).clamp(0.005, 1.0);
    [cx, cy, w, h]
}

/// 像素框 ↔ 归一化 `[cx, cy, w, h]` 转换工具。
#[inline]
pub(crate) fn bbox_to_norm_cxcywh(b: BBox, img_w: f32, img_h: f32) -> [f32; 4] {
    let iw = img_w.max(1.0);
    let ih = img_h.max(1.0);
    [
        (b.cx() / iw).clamp(0.0, 1.0),
        (b.cy() / ih).clamp(0.0, 1.0),
        (b.width() / iw).clamp(0.002, 1.0),
        (b.height() / ih).clamp(0.002, 1.0),
    ]
}

#[inline]
pub(crate) fn norm_cxcywh_to_bbox(nb: [f32; 4], img_w: f32, img_h: f32) -> BBox {
    let cx = nb[0] * img_w;
    let cy = nb[1] * img_h;
    let bw = (nb[2] * img_w).max(2.0);
    let bh = (nb[3] * img_h).max(2.0);
    BBox {
        x1: (cx - 0.5 * bw).clamp(0.0, img_w),
        y1: (cy - 0.5 * bh).clamp(0.0, img_h),
        x2: (cx + 0.5 * bw).clamp(0.0, img_w),
        y2: (cy + 0.5 * bh).clamp(0.0, img_h),
    }
}

/// 轨道 A：空间 Patch-JEPA 邻域掩码隐空间预测器（零样本异常残差头）。
pub(crate) struct PatchJepaPredictor {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    c_dim: usize,
}

impl PatchJepaPredictor {
    pub(crate) fn load(scope: &Scope, c_dim: usize) -> Result<Self, String> {
        let s = scope.scope("patch");
        let norm = LayerNorm::load(&s, "norm", 1e-6)?;
        let fc1 = Linear::load(&s, "fc1")?;
        let fc2 = Linear::load(&s, "fc2")?;
        if fc2.outputs() != c_dim {
            return Err(format!(
                "jepa.patch.fc2 输出维度 {} != DINOv2 hidden_size={c_dim}",
                fc2.outputs()
            ));
        }
        Ok(Self {
            norm,
            fc1,
            fc2,
            c_dim,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn score_patches(
        &self,
        device: &Device,
        patches: &[f32],
        gh: usize,
        gw: usize,
        cfg: &JepaConfig,
    ) -> Result<PatchAnomalyReport, String> {
        let n_p = gh * gw;
        if n_p == 0 || patches.len() != n_p * self.c_dim {
            return Ok(PatchAnomalyReport::default());
        }
        let ctx = build_patch_neighbor_context(patches, gh, gw, self.c_dim);
        let ctx_arr = device.array(ctx)?;
        let normed = self.norm.run(ctx_arr)?;
        let hidden = Activation::Gelu.run(self.fc1.run(&normed)?)?;
        let pred = self.fc2.run(&hidden)?.into_vec()?;
        Ok(summarize_patch_residuals(
            &pred, patches, n_p, self.c_dim, cfg,
        ))
    }

    /// 整批执行多颗板栗的 8 邻域 Patch-JEPA 异常残差预测：将全部 `N` 颗果的补丁上下文打包为单次 GPU 分发与单次读回，
    /// 与逐果调用严格 0-ULP 逐位一致。
    pub(crate) fn score_patches_batch(
        &self,
        device: &Device,
        feats: &[VitFeatures],
        cfg: &JepaConfig,
    ) -> Result<Vec<PatchAnomalyReport>, String> {
        if feats.is_empty() {
            return Ok(Vec::new());
        }
        let in_dim = self.c_dim + 2;
        let total_patches: usize = feats
            .iter()
            .map(|f| {
                let n = f.grid.0 * f.grid.1;
                if n > 0 && f.patches.len() == n * self.c_dim {
                    n
                } else {
                    0
                }
            })
            .sum();
        if total_patches == 0 {
            return Ok(vec![PatchAnomalyReport::default(); feats.len()]);
        }
        let mut packed_ctx = Vec::with_capacity(total_patches * in_dim);
        let mut counts = Vec::with_capacity(feats.len());
        for feat in feats {
            let n_p = feat.grid.0 * feat.grid.1;
            if n_p == 0 || feat.patches.len() != n_p * self.c_dim {
                counts.push(0);
                continue;
            }
            let ctx =
                build_patch_neighbor_context(&feat.patches, feat.grid.0, feat.grid.1, self.c_dim);
            packed_ctx.extend_from_slice(&ctx);
            counts.push(n_p);
        }
        let ctx_arr = device.array(packed_ctx)?;
        let normed = self.norm.run(ctx_arr)?;
        let hidden = Activation::Gelu.run(self.fc1.run(&normed)?)?;
        let all_pred = self.fc2.run(&hidden)?.into_vec()?;

        let mut reports = Vec::with_capacity(feats.len());
        let mut offset = 0usize;
        for (feat, n_p) in feats.iter().zip(counts) {
            if n_p == 0 {
                reports.push(PatchAnomalyReport::default());
                continue;
            }
            let len = n_p * self.c_dim;
            reports.push(summarize_patch_residuals(
                &all_pred[offset..offset + len],
                &feat.patches,
                n_p,
                self.c_dim,
                cfg,
            ));
            offset += len;
        }
        Ok(reports)
    }
}

/// 轨道 B：时序 Object-Centric Temporal JEPA 世界模型（追踪预测 + 多帧 MIL + RF-DETR Track-Query 桥）。
pub(crate) struct TemporalJepaWorldModel {
    cfg: JepaConfig,
    obs_emb_dim: usize,
    latent_dim: usize,
    enc_norm: LayerNorm,
    enc_proj: Linear,
    pred_norm: LayerNorm,
    pred_fc1: Linear,
    pred_fc2: Linear,
    pred_box: Linear,
    mil_v: Linear,
    mil_u: Linear,
    mil_w: Linear,
    mil_quality: Linear,
    track_query_proj: Option<Linear>,
}

impl TemporalJepaWorldModel {
    pub(crate) fn load(scope: &Scope, vcfg: &VisionConfig) -> Result<Self, String> {
        let jcfg = vcfg
            .jepa
            .as_ref()
            .ok_or("加载 TemporalJepaWorldModel 失败：config.jepa 缺失")?
            .clone();
        let s = scope.scope("temporal");
        let obs_emb_dim = vcfg.embed_dim + SHELL_DESC_DIM;
        let enc_norm = LayerNorm::load(&s, "enc_norm", 1e-6)?;
        let enc_proj = Linear::load(&s, "enc_proj")?;
        if enc_proj.outputs() != jcfg.latent_dim {
            return Err(format!(
                "jepa.temporal.enc_proj 输出维度 {} != latent_dim={}",
                enc_proj.outputs(),
                jcfg.latent_dim
            ));
        }
        let pred_norm = LayerNorm::load(&s, "pred_norm", 1e-6)?;
        let pred_fc1 = Linear::load(&s, "pred_fc1")?;
        let pred_fc2 = Linear::load(&s, "pred_fc2")?;
        let pred_box = Linear::load(&s, "pred_box")?;
        let mil_v = Linear::load(&s, "mil_v")?;
        let mil_u = Linear::load(&s, "mil_u")?;
        let mil_w = Linear::load(&s, "mil_w")?;
        let mil_quality = Linear::load(&s, "mil_quality")?;
        let track_query_proj =
            if vcfg.detector_arch == DetectorArch::RfDetr && jcfg.enable_track_queries {
                Some(Linear::load(&s, "track_query_proj")?)
            } else {
                None
            };
        Ok(Self {
            latent_dim: jcfg.latent_dim,
            cfg: jcfg,
            obs_emb_dim,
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

    pub(crate) fn config(&self) -> &JepaConfig {
        &self.cfg
    }

    /// 将当前帧检测目标编码为 L2 归一化的 JEPA 轨迹隐状态 `s_t ∈ R^D`。
    ///
    /// 该头仅为极轻量 18K 参数单行投影，直接在主机 CPU 执行（耗时 < 5 µs，与 Vulkan 精确模式逐位一致），
    /// 避免为 1 行小矩阵触发昂贵的 GPU 命令提交与 PCIe 同步往返。
    pub(crate) fn encode_observation(
        &self,
        _device: &Device,
        embedding: &[f32],
        norm_box: [f32; 4],
        anomaly_z: f32,
    ) -> Result<Vec<f32>, String> {
        let inp = build_jepa_obs_input(embedding, self.obs_emb_dim, norm_box, anomaly_z);
        let arr = Device::Cpu.array(inp)?;
        let normed = self.enc_norm.run(arr)?;
        let raw = self.enc_proj.run(&normed)?.into_vec()?;
        Ok(l2_normalize(&raw))
    }

    /// 批量将当前帧全部检测目标编码为 L2 归一化 JEPA 轨迹隐状态（整批一次前向，零 GPU 同步往返）。
    pub(crate) fn encode_observations_batch(
        &self,
        _device: &Device,
        items: &[(&[f32], [f32; 4], f32)],
    ) -> Result<Vec<Vec<f32>>, String> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let in_dim = self.obs_emb_dim + OBS_META_DIM;
        let mut packed = Vec::with_capacity(items.len() * in_dim);
        for &(emb, nb, anom) in items {
            packed.extend_from_slice(&build_jepa_obs_input(emb, self.obs_emb_dim, nb, anom));
        }
        let arr = Device::Cpu.array(packed)?;
        let normed = self.enc_norm.run(arr)?;
        let raw = self.enc_proj.run(&normed)?.into_vec()?;
        let d = self.latent_dim;
        Ok(raw.chunks_exact(d).map(l2_normalize).collect())
    }

    /// 给定当前隐状态 `s_t`、归一化框与运动动作 `[vx, vy, vw, vh, dt]`，预测下一帧隐状态与框 `(ŝ_{t+1}, b̂_{t+1})`。
    pub(crate) fn predict_next(
        &self,
        _device: &Device,
        latent: &[f32],
        norm_box: [f32; 4],
        motion: [f32; 5],
    ) -> Result<(Vec<f32>, [f32; 4]), String> {
        let inp = build_jepa_pred_input(latent, self.latent_dim, norm_box, motion);
        let arr = Device::Cpu.array(inp)?;
        let normed = self.pred_norm.run(arr)?;
        let hidden = Activation::Gelu.run(self.pred_fc1.run(&normed)?)?;
        let delta_s = self.pred_fc2.run(&hidden)?.into_vec()?;
        let delta_b = self.pred_box.run(&hidden)?.into_vec()?;

        let mut next_s = vec![0.0f32; self.latent_dim];
        let n = latent.len().min(self.latent_dim);
        for i in 0..self.latent_dim {
            let base = if i < n { latent[i] } else { 0.0 };
            next_s[i] = base + delta_s[i];
        }
        let next_s = l2_normalize(&next_s);
        let next_box = apply_jepa_box_delta(
            norm_box,
            motion,
            [delta_b[0], delta_b[1], delta_b[2], delta_b[3]],
        );
        Ok((next_s, next_box))
    }

    /// 多帧 Temporal Gated-MIL 聚合：联合同一板栗滚转过程中的多角度隐状态与异常峰值，
    /// 输出更稳健的跨帧综合坏果概率（抑制单帧运动模糊误杀、放大翻面虫眼信号）。
    pub(crate) fn aggregate_track_quality(
        &self,
        _device: &Device,
        history: &[Vec<f32>],
        peak_anomaly_z: f32,
        mean_anomaly_z: f32,
    ) -> Result<Option<f32>, String> {
        if !self.cfg.enable_temporal_mil || history.is_empty() {
            return Ok(None);
        }
        let d = self.latent_dim;
        let m = history.len();
        let mut flat = Vec::with_capacity(m * d);
        for s in history {
            if s.len() == d {
                flat.extend_from_slice(s);
            } else {
                let mut padded = vec![0.0f32; d];
                let n = s.len().min(d);
                padded[..n].copy_from_slice(&s[..n]);
                flat.extend_from_slice(&padded);
            }
        }
        let h_arr = Device::Cpu.array(flat.clone())?;
        let v_out = self.mil_v.run(&h_arr)?.into_vec()?;
        let u_out = self.mil_u.run(&h_arr)?.into_vec()?;
        let gated: Vec<f32> = v_out
            .iter()
            .zip(&u_out)
            .map(|(&vv, &uu)| tanh(vv) * sigmoid(uu))
            .collect();
        let g_arr = Device::Cpu.array(gated)?;
        let raw_a = self.mil_w.run(&g_arr)?.into_vec()?;
        let a_max = raw_a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut attn = Vec::with_capacity(m);
        let mut sum = 0.0f32;
        for &l in &raw_a {
            let e = exp((l - a_max).clamp(-30.0, 0.0));
            attn.push(e);
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-12);
        for w in &mut attn {
            *w *= inv;
        }
        let mut mean_s = vec![0.0f32; d];
        let mut mil_s = vec![0.0f32; d];
        let inv_m = 1.0 / m as f32;
        for (i, row) in flat.chunks_exact(d).enumerate() {
            let aw = attn[i];
            for c in 0..d {
                mean_s[c] += row[c] * inv_m;
                mil_s[c] += row[c] * aw;
            }
        }
        let mut fused = Vec::with_capacity(2 * d + 2);
        fused.extend_from_slice(&mean_s);
        fused.extend_from_slice(&mil_s);
        fused.push((peak_anomaly_z / 4.0).clamp(-1.5, 2.5));
        fused.push((mean_anomaly_z / 4.0).clamp(-1.5, 2.5));
        let f_arr = Device::Cpu.array(fused)?;
        let logit = self.mil_quality.run(&f_arr)?.into_vec()?[0];
        Ok(Some(sigmoid(logit)))
    }

    /// 将活跃轨迹的 JEPA 预测态 `(ŝ_{t+1}, b̂_{t+1})` 投影为 RF-DETR 解码器 Track Query。
    pub(crate) fn project_track_query(
        &self,
        _device: &Device,
        track_id: u64,
        pred_latent: &[f32],
        pred_lb_box: [f32; 4],
    ) -> Result<Option<TrackQueryPrior>, String> {
        let Some(proj) = &self.track_query_proj else {
            return Ok(None);
        };
        let mut inp = vec![0.0f32; self.latent_dim + 4];
        let n = pred_latent.len().min(self.latent_dim);
        inp[..n].copy_from_slice(&pred_latent[..n]);
        inp[self.latent_dim..self.latent_dim + 4].copy_from_slice(&pred_lb_box);
        let arr = Device::Cpu.array(inp)?;
        let feat = proj.run(&arr)?.into_vec()?;
        Ok(Some(TrackQueryPrior {
            track_id,
            query_feat: feat,
            ref_box: pred_lb_box,
        }))
    }
}

/// 打包后的完整双轨 JEPA 世界模型（挂接在 `VisionModel` 上，供单帧检测与跨帧追踪共用）。
pub struct JepaWorldModel {
    pub(crate) patch: Option<PatchJepaPredictor>,
    pub(crate) temporal: TemporalJepaWorldModel,
}

impl JepaWorldModel {
    pub(crate) fn load(scope: &Scope, config: &VisionConfig) -> Result<Self, String> {
        let jcfg = config
            .jepa
            .as_ref()
            .ok_or("加载 JepaWorldModel 失败：config.jepa 缺失")?;
        let jscope = scope.scope("jepa");
        let patch = if jcfg.patch_hidden > 0
            && let Some(dino) = config.dino.as_ref()
        {
            Some(PatchJepaPredictor::load(&jscope, dino.hidden_size)?)
        } else {
            None
        };
        let temporal = TemporalJepaWorldModel::load(&jscope, config)?;
        Ok(Self { patch, temporal })
    }

    pub fn config(&self) -> &JepaConfig {
        self.temporal.config()
    }

    pub fn has_patch_predictor(&self) -> bool {
        self.patch.is_some()
    }

    pub fn has_track_query_bridge(&self) -> bool {
        self.temporal.track_query_proj.is_some()
    }
}
