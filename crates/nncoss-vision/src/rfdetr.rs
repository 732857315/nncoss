//! 统一 RF-DETR（DINOv2 主干 + 多尺度投影 + 两阶段提议 + Deformable DETR 无 NMS 解码器）
//! 与共享主干 Stage-2 DINOv2 门控补丁 MIL 精判推理引擎。
//!
//! 全部重算子均复用 `nncoss-nn` 通用层（`VitBackbone`、`Conv2d`、`Upsample2d`、`LayerNorm`、
//! `Attention`、`MultiScaleDeformAttn`、`Mlp`、`Linear`），一份前向代码在 CPU AVX2、Vulkan GPU
//! 与 WebAssembly（`wasm32-unknown-unknown`）上严格 0-ULP 逐位一致。

use nncoss_nn::layers::{
    Activation, Attention, AttentionNames, Conv2d, LayerNorm, Linear, Mask, Mlp,
    MultiScaleDeformAttn, Upsample2d, VitBackbone, VitFeatures, box_sine_embed,
    normalize_imagenet_hwc,
};
use nncoss_nn::math::{exp, tanh};
use nncoss_nn::{Array, Device, Scope};

use crate::config::{RfDetrConfig, VisionConfig};
use crate::image::RgbView;
use crate::jepa::{JepaWorldModel, TrackQueryPrior, fuse_anomaly_bad_prob};
use crate::model::{
    CropPrediction, crop_box_with_margin_view, letterbox_crop_for_classifier, sigmoid, softmax,
};
use crate::tracker::{BBox, l2_normalize};

/// 三层前馈框回归头（`d_model → d_model → d_model → 4`，SiLU 激活）。
pub(crate) struct BoxMlp {
    l0: Linear,
    l1: Linear,
    l2: Linear,
}

impl BoxMlp {
    pub(crate) fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let s = scope.scope(name);
        let l0 = Linear::load(&s, "0")?;
        let l1 = Linear::load(&s, "1")?;
        let l2 = Linear::load(&s, "2")?;
        if l2.outputs() != 4 {
            return Err(format!(
                "{name}.2 输出维度必须为 4（当前 {}）",
                l2.outputs()
            ));
        }
        Ok(Self { l0, l1, l2 })
    }

    pub(crate) fn run_array(&self, x: &Array) -> Result<Array, String> {
        let h0 = Activation::Silu.run(self.l0.run(x)?)?;
        let h1 = Activation::Silu.run(self.l1.run(&h0)?)?;
        self.l2.run(&h1)
    }

    #[allow(dead_code)]
    pub(crate) fn run(&self, x: &Array) -> Result<Vec<f32>, String> {
        self.run_array(x)?.into_vec()
    }
}

/// 4D 参考框位置嵌入投影（`box_sine_embed(d_model) → Linear → SiLU → Linear`）。
struct RefPointHead {
    l0: Linear,
    l1: Linear,
}

impl RefPointHead {
    fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let s = scope.scope(name);
        Ok(Self {
            l0: Linear::load(&s, "0")?,
            l1: Linear::load(&s, "1")?,
        })
    }

    fn run(
        &self,
        device: &Device,
        ref_boxes: &[[f32; 4]],
        d_model: usize,
    ) -> Result<Array, String> {
        let pe = box_sine_embed(ref_boxes, d_model, 10000.0);
        let arr = device.array(pe)?;
        let h = Activation::Silu.run(self.l0.run(&arr)?)?;
        self.l1.run(&h)
    }
}

/// RF-DETR 多尺度空间投影器：将 DINOv2 多层特征拼接后生成 `[P_hi(2×), P_mid(1×), P_lo(0.5×)]`。
struct MultiScaleProjector {
    in_proj: Conv2d,
    in_norm: LayerNorm,
    hi_conv: Conv2d,
    hi_norm: LayerNorm,
    mid_conv: Conv2d,
    mid_norm: LayerNorm,
    lo_conv: Conv2d,
    lo_norm: LayerNorm,
    level_embed: Vec<f32>,
    d_model: usize,
}

impl MultiScaleProjector {
    fn load(scope: &Scope, d_model: usize) -> Result<Self, String> {
        let ps = scope.scope("proj");
        let in_proj = Conv2d::load(&ps, "in_proj")?;
        let in_norm = LayerNorm::load(&ps, "in_norm", 1e-6)?;
        let hi_conv = Conv2d::load(&ps, "hi_conv")?.padding((1, 1));
        let hi_norm = LayerNorm::load(&ps, "hi_norm", 1e-6)?;
        let mid_conv = Conv2d::load(&ps, "mid_conv")?.padding((1, 1));
        let mid_norm = LayerNorm::load(&ps, "mid_norm", 1e-6)?;
        let lo_conv = Conv2d::load(&ps, "lo_conv")?.stride((2, 2)).padding((1, 1));
        let lo_norm = LayerNorm::load(&ps, "lo_norm", 1e-6)?;
        let level_t = scope.load("level_embed")?;
        if level_t.data.len() != 3 * d_model {
            return Err(format!(
                "rfdetr.level_embed 长度 {} != {}",
                level_t.data.len(),
                3 * d_model
            ));
        }
        Ok(Self {
            in_proj,
            in_norm,
            hi_conv,
            hi_norm,
            mid_conv,
            mid_norm,
            lo_conv,
            lo_norm,
            level_embed: level_t.data,
            d_model,
        })
    }

    /// 输入拼接后的 DINOv2 多阶段特征 `[gh * gw, S * C_dino]`，返回展平后的多尺度记忆张量与各层尺寸。
    fn run(
        &self,
        device: &Device,
        concat_stages: Vec<f32>,
        gh: usize,
        gw: usize,
    ) -> Result<(Array, Vec<(usize, usize)>), String> {
        let x = device.array(concat_stages)?;
        let (base, _, _) = self.in_proj.run(&x, gh, gw)?;
        let base = Activation::Silu.run(self.in_norm.run(base)?)?;

        // P_hi (2× 上采样，步长 = patch_size / 2，专攻密集小板栗)
        let (up, hi_h, hi_w) = Upsample2d::new((2, 2)).run(&base, gh, gw, self.d_model)?;
        let (p_hi, _, _) = self.hi_conv.run(&up, hi_h, hi_w)?;
        let p_hi_arr = Activation::Silu.run(self.hi_norm.run(p_hi)?)?;

        // P_mid (1× 原网格)
        let (p_mid, _, _) = self.mid_conv.run(&base, gh, gw)?;
        let p_mid_arr = Activation::Silu.run(self.mid_norm.run(p_mid)?)?;

        // P_lo (0.5× 步长 2 下采样，专攻大单果与全局语境)
        let (p_lo, lo_h, lo_w) = self.lo_conv.run(&base, gh, gw)?;
        let p_lo_arr = Activation::Silu.run(self.lo_norm.run(p_lo)?)?;

        let mut levels = Array::to_vecs(&[&p_hi_arr, &p_mid_arr, &p_lo_arr])?;
        let p_lo = levels.pop().unwrap_or_default();
        let p_mid = levels.pop().unwrap_or_default();
        let p_hi = levels.pop().unwrap_or_default();

        let shapes = vec![(hi_h, hi_w), (gh, gw), (lo_h, lo_w)];
        let d = self.d_model;
        let total = (hi_h * hi_w + gh * gw + lo_h * lo_w) * d;
        let mut memory = Vec::with_capacity(total);
        for (lvl, feat) in [p_hi, p_mid, p_lo].into_iter().enumerate() {
            let le = &self.level_embed[lvl * d..(lvl + 1) * d];
            for row in feat.chunks_exact(d) {
                for (c, &v) in row.iter().enumerate() {
                    memory.push(v + le[c]);
                }
            }
        }
        Ok((device.array(memory)?, shapes))
    }
}

/// 单层 Deformable DETR 解码器（Pre-Norm 自注意力 + 多尺度可变形交叉注意力 + FFN + 迭代框精修）。
struct DecoderLayer {
    norm1: LayerNorm,
    self_attn: Attention,
    norm2: LayerNorm,
    cross_attn: MultiScaleDeformAttn,
    norm3: LayerNorm,
    ffn: Mlp,
    class_head: Linear,
    bbox_head: BoxMlp,
}

impl DecoderLayer {
    fn load(scope: &Scope, cfg: &RfDetrConfig) -> Result<Self, String> {
        let norm1 = LayerNorm::load(scope, "norm1", 1e-6)?;
        let self_attn = Attention::load(
            &scope.scope("self_attn"),
            &AttentionNames::llama(),
            cfg.n_heads,
            cfg.n_heads,
            1e-6,
        )?;
        let norm2 = LayerNorm::load(scope, "norm2", 1e-6)?;
        let cross_attn =
            MultiScaleDeformAttn::load(&scope.scope("cross_attn"), cfg.n_heads, 3, cfg.n_points)?;
        let norm3 = LayerNorm::load(scope, "norm3", 1e-6)?;
        let ffn = Mlp::load(&scope.scope("ffn"), Activation::Gelu)?;
        let class_head = Linear::load(scope, "class")?;
        if class_head.outputs() != 1 {
            return Err("rfdetr.dec.class 输出维度必须为 1".into());
        }
        let bbox_head = BoxMlp::load(scope, "bbox")?;
        Ok(Self {
            norm1,
            self_attn,
            norm2,
            cross_attn,
            norm3,
            ffn,
            class_head,
            bbox_head,
        })
    }
}

/// RF-DETR 一阶段单帧检测结果（已脱离 NMS，天然一对一去重）。
pub(crate) struct RfDetrDetection {
    pub lb_box: BBox,
    pub score: f32,
    pub bad_prob: f32,
    pub good_type_probs: Vec<(String, f32)>,
    pub bad_type_probs: Vec<(String, f32)>,
    pub embedding: Vec<f32>,
}

/// RF-DETR 端到端无 NMS 检测头（与 [`VitBackbone`] 解耦，便于与 Stage-2 共享主干）。
pub(crate) struct RfDetrDetector {
    cfg: RfDetrConfig,
    proj: MultiScaleProjector,
    enc_output: Linear,
    enc_output_norm: LayerNorm,
    enc_class: Linear,
    enc_bbox: BoxMlp,
    query_embed: Vec<f32>,
    ref_point_head: RefPointHead,
    layers: Vec<DecoderLayer>,
    dec_norm: LayerNorm,
    head_fc: Linear,
    quality: Linear,
    good_types: Option<Linear>,
    bad_types: Option<Linear>,
    embed: Linear,
}

impl RfDetrDetector {
    pub(crate) fn load(scope: &Scope, config: &VisionConfig) -> Result<Self, String> {
        let rf_cfg = config
            .rfdetr
            .as_ref()
            .ok_or("加载 RF-DETR 失败：config.rfdetr 缺失")?
            .clone();
        let s = scope.scope("rfdetr");
        let proj = MultiScaleProjector::load(&s, rf_cfg.d_model)?;
        let enc_output = Linear::load(&s, "enc_output")?;
        let enc_output_norm = LayerNorm::load(&s, "enc_output_norm", 1e-6)?;
        let enc_class = Linear::load(&s, "enc_class")?;
        let enc_bbox = BoxMlp::load(&s, "enc_bbox")?;
        let qe = s.load("query_embed")?;
        let expected_qe = rf_cfg.num_queries * rf_cfg.d_model;
        if qe.data.len() != expected_qe {
            return Err(format!(
                "rfdetr.query_embed 长度 {} != {}",
                qe.data.len(),
                expected_qe
            ));
        }
        let ref_point_head = RefPointHead::load(&s, "ref_point_head")?;
        let mut layers = Vec::with_capacity(rf_cfg.n_dec_layers);
        for l in 0..rf_cfg.n_dec_layers {
            layers.push(DecoderLayer::load(&s.scope(&format!("dec.{l}")), &rf_cfg)?);
        }
        let dec_norm = LayerNorm::load(&s, "dec_norm", 1e-6)?;
        let head_fc = Linear::load(&s, "head_fc")?;
        let quality = Linear::load(&s, "quality")?;
        let good_types = if config.good_types.is_empty() {
            None
        } else {
            Some(Linear::load(&s, "good_types")?)
        };
        let bad_types = if config.bad_types.is_empty() {
            None
        } else {
            Some(Linear::load(&s, "bad_types")?)
        };
        let embed = Linear::load(&s, "embed")?;
        Ok(Self {
            cfg: rf_cfg,
            proj,
            enc_output,
            enc_output_norm,
            enc_class,
            enc_bbox,
            query_embed: qe.data,
            ref_point_head,
            layers,
            dec_norm,
            head_fc,
            quality,
            good_types,
            bad_types,
            embed,
        })
    }

    /// 带时序 OT-JEPA 活跃轨迹先验（Track Queries）的端到端检测解码：
    /// 将上一帧预测的运动板栗 `(ŝ_{t+1}, b̂_{t+1})` 与新入场编码器提议并行送入 Deformable DETR 解码器，
    /// 在运动模糊或短时半遮挡下依然稳稳拉出追踪目标。
    pub(crate) fn run_with_tracks(
        &self,
        device: &Device,
        vit_feat: &VitFeatures,
        config: &VisionConfig,
        score_thr: f32,
        track_priors: &[TrackQueryPrior],
    ) -> Result<Vec<RfDetrDetection>, String> {
        let (gh, gw) = vit_feat.grid;
        let concat_stages = concat_vit_stages(&vit_feat.stages, gh * gw)?;
        let (memory, spatial_shapes) = self.proj.run(device, concat_stages, gh, gw)?;

        // 两阶段编码器提议（Two-Stage Proposal）：为多尺度每个格点预测候选目标分与归一化框
        let enc_feat = self.enc_output_norm.run(self.enc_output.run(&memory)?)?;
        let enc_logits_arr = self.enc_class.run(&enc_feat)?;
        let enc_deltas_arr = self.enc_bbox.run_array(&enc_feat)?;
        let mut enc_vecs = Array::to_vecs(&[&enc_logits_arr, &enc_deltas_arr, &enc_feat])?;
        let enc_host = enc_vecs.pop().unwrap_or_default();
        let enc_deltas = enc_vecs.pop().unwrap_or_default();
        let enc_logits = enc_vecs.pop().unwrap_or_default();
        let anchors = build_multiscale_anchors(&spatial_shapes);
        let n_mem = anchors.len();
        debug_assert_eq!(enc_logits.len(), n_mem);

        let k = self.cfg.num_queries.min(n_mem);
        let d = self.cfg.d_model;
        let valid_tracks: Vec<&TrackQueryPrior> = track_priors
            .iter()
            .filter(|t| t.query_feat.len() == d)
            .take(k / 3)
            .collect();
        let enc_k = k.saturating_sub(valid_tracks.len());
        let mut order: Vec<usize> = (0..n_mem).collect();
        order.sort_by(|&a, &b| enc_logits[b].total_cmp(&enc_logits[a]).then(a.cmp(&b)));
        order.truncate(enc_k);

        let mut q_init = Vec::with_capacity(k * d);
        let mut ref_boxes: Vec<[f32; 4]> = Vec::with_capacity(k);
        // 1) 前 `enc_k` 槽保留给编码器高分新入场提议
        for (qi, &tok_idx) in order.iter().enumerate() {
            let e_row = &enc_host[tok_idx * d..(tok_idx + 1) * d];
            let l_row = &self.query_embed[qi * d..(qi + 1) * d];
            for c in 0..d {
                q_init.push(e_row[c] + l_row[c]);
            }
            let delta = [
                enc_deltas[tok_idx * 4],
                enc_deltas[tok_idx * 4 + 1],
                enc_deltas[tok_idx * 4 + 2],
                enc_deltas[tok_idx * 4 + 3],
            ];
            ref_boxes.push(refine_box(anchors[tok_idx], delta));
        }
        // 2) 末尾槽注入时序 JEPA 预测的活跃轨迹 Track Queries（与新提议并行自注意力去重）
        for (ti, prior) in valid_tracks.iter().enumerate() {
            let qi = enc_k + ti;
            let l_row = &self.query_embed[qi * d..(qi + 1) * d];
            for (&pf, &lr) in prior.query_feat.iter().zip(l_row).take(d) {
                q_init.push(pf + lr);
            }
            ref_boxes.push(prior.ref_box);
        }

        // N 层 Deformable DETR 解码器 + 逐层迭代框精修
        let mut q_arr = device.array(q_init)?;
        let mut last_logits = Vec::new();
        let n_dec = self.layers.len();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let q_pos = self.ref_point_head.run(device, &ref_boxes, d)?;
            let q1 = layer.norm1.run(q_arr.clone())?.add(&q_pos)?;
            let sa = layer.self_attn.run(&q1, &Mask::Full, None)?;
            q_arr = q_arr.add(&sa)?;

            let q2 = layer.norm2.run(q_arr.clone())?.add(&q_pos)?;
            let ca = layer
                .cross_attn
                .run(device, &q2, &ref_boxes, &memory, &spatial_shapes)?;
            q_arr = q_arr.add(&ca)?;

            let q3 = layer.norm3.run(q_arr.clone())?;
            let ffn_out = layer.ffn.run(&q3)?;
            q_arr = q_arr.add(&ffn_out)?;

            let normed_q = self.dec_norm.run(q_arr.clone())?;
            let deltas_arr = layer.bbox_head.run_array(&normed_q)?;
            let deltas = if layer_idx + 1 == n_dec {
                let logits_arr = layer.class_head.run(&normed_q)?;
                let mut pair = Array::to_vecs(&[&deltas_arr, &logits_arr])?;
                last_logits = pair.pop().unwrap_or_default();
                pair.pop().unwrap_or_default()
            } else {
                deltas_arr.into_vec()?
            };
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
        }

        let final_q = self.dec_norm.run(q_arr)?;
        let hidden = Activation::Silu.run(self.head_fc.run(&final_q)?)?;
        let qual_arr = self.quality.run(&hidden)?;
        let good_arr = match &self.good_types {
            Some(h) => Some(h.run(&hidden)?),
            None => None,
        };
        let bad_arr = match &self.bad_types {
            Some(h) => Some(h.run(&hidden)?),
            None => None,
        };
        let embed_arr = self.embed.run(&hidden)?;
        let mut head_refs: Vec<&Array> = Vec::with_capacity(4);
        head_refs.push(&qual_arr);
        if let Some(a) = &good_arr {
            head_refs.push(a);
        }
        if let Some(a) = &bad_arr {
            head_refs.push(a);
        }
        head_refs.push(&embed_arr);
        let mut head_vecs = Array::to_vecs(&head_refs)?;
        let embeds = head_vecs.pop().unwrap_or_default();
        let bad_logits = if bad_arr.is_some() {
            head_vecs.pop()
        } else {
            None
        };
        let good_logits = if good_arr.is_some() {
            head_vecs.pop()
        } else {
            None
        };
        let qual_logits = head_vecs.pop().unwrap_or_default();

        let input_f = config.input_size as f32;
        let edim = config.embed_dim;
        let mut dets = Vec::new();
        for (i, &logit) in last_logits.iter().enumerate() {
            let score = sigmoid(logit);
            if score < score_thr {
                continue;
            }
            let [cx, cy, bw, bh] = ref_boxes[i];
            let x1 = ((cx - 0.5 * bw) * input_f).clamp(0.0, input_f);
            let y1 = ((cy - 0.5 * bh) * input_f).clamp(0.0, input_f);
            let x2 = ((cx + 0.5 * bw) * input_f).clamp(x1 + 1.0, input_f);
            let y2 = ((cy + 0.5 * bh) * input_f).clamp(y1 + 1.0, input_f);
            let good_type_probs = if let Some(gl) = &good_logits {
                let ng = config.good_types.len();
                let probs = softmax(&gl[i * ng..(i + 1) * ng]);
                config.good_types.iter().cloned().zip(probs).collect()
            } else {
                Vec::new()
            };
            let bad_type_probs = if let Some(bl) = &bad_logits {
                let nb = config.bad_types.len();
                config
                    .bad_types
                    .iter()
                    .cloned()
                    .zip(bl[i * nb..(i + 1) * nb].iter().map(|&v| sigmoid(v)))
                    .collect()
            } else {
                Vec::new()
            };
            dets.push(RfDetrDetection {
                lb_box: BBox { x1, y1, x2, y2 },
                score,
                bad_prob: sigmoid(qual_logits[i]),
                good_type_probs,
                bad_type_probs,
                embedding: l2_normalize(&embeds[i * edim..(i + 1) * edim]),
            });
        }
        // 按置信度降序排列（DETR 天然无 NMS，不再执行贪婪重叠删框）
        dets.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(dets)
    }
}

/// 共享 DINOv2 主干的 Stage-2 门控补丁 MIL 精判分类器（`CLS ‖ AvgPatch ‖ MaxPatch ‖ MilPatch`）。
///
/// 通过门控注意力对单果全部 `P×P` 补丁显式打分聚焦 2 mm 级虫眼、裂纹与霉斑，
/// 并借助 [`VitBackbone::forward_batch`] 一次性并发完成整盘多果推理。
pub(crate) struct DinoCropClassifier {
    mil_v: Linear,
    mil_u: Linear,
    mil_w: Linear,
    norm: LayerNorm,
    fc: Linear,
    quality: Linear,
    good_types: Option<Linear>,
    bad_types: Option<Linear>,
    embed: Linear,
}

impl DinoCropClassifier {
    pub(crate) fn load(scope: &Scope, config: &VisionConfig) -> Result<Self, String> {
        let s = scope.scope("dino_crop");
        let mil_v = Linear::load(&s, "mil_v")?;
        let mil_u = Linear::load(&s, "mil_u")?;
        let mil_w = Linear::load(&s, "mil_w")?;
        let norm = LayerNorm::load(&s, "norm", 1e-6)?;
        let fc = Linear::load(&s, "fc")?;
        let quality = Linear::load(&s, "quality")?;
        if quality.outputs() != 1 {
            return Err("dino_crop.quality 输出维度必须为 1".into());
        }
        let good_types = if config.good_types.is_empty() {
            None
        } else {
            let h = Linear::load(&s, "good_types")?;
            if h.outputs() != config.good_types.len() {
                return Err("dino_crop.good_types 输出维度不符".into());
            }
            Some(h)
        };
        let bad_types = if config.bad_types.is_empty() {
            None
        } else {
            let h = Linear::load(&s, "bad_types")?;
            if h.outputs() != config.bad_types.len() {
                return Err("dino_crop.bad_types 输出维度不符".into());
            }
            Some(h)
        };
        let embed = Linear::load(&s, "embed")?;
        if embed.outputs() != config.embed_dim {
            return Err("dino_crop.embed 输出维度不符".into());
        }
        Ok(Self {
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

    /// 批量对一组原图检出框执行高分裁剪 + 共享 DINOv2 批量前向 + 门控补丁 MIL 精判（可选叠加空间 Patch-JEPA 异常残差）。
    pub(crate) fn run_batch_with_jepa(
        &self,
        device: &Device,
        dino: &VitBackbone,
        image: RgbView<'_>,
        boxes: &[BBox],
        config: &VisionConfig,
        jepa: Option<&JepaWorldModel>,
    ) -> Result<Vec<CropPrediction>, String> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let csz = config.crop_size;
        let crops_norm: Vec<Vec<f32>> = if boxes.len() >= 2 {
            nncoss_core::pool::parallel_map(boxes.len(), csz * csz * 12, &|idx| {
                let crop_img = crop_box_with_margin_view(image, boxes[idx], 0.03);
                let lb_rgb = letterbox_crop_for_classifier(&crop_img, csz);
                normalize_imagenet_hwc(&lb_rgb)
            })
        } else {
            boxes
                .iter()
                .map(|&b| {
                    let crop_img = crop_box_with_margin_view(image, b, 0.03);
                    let lb_rgb = letterbox_crop_for_classifier(&crop_img, csz);
                    normalize_imagenet_hwc(&lb_rgb)
                })
                .collect()
        };
        let crop_refs: Vec<&[f32]> = crops_norm.iter().map(Vec::as_slice).collect();
        let feats = dino.forward_batch_final_only(device, &crop_refs, csz, csz)?;
        let mut preds = self.predict_from_features(device, &feats, config)?;
        if let Some(jepa_world) = jepa
            && let Some(patch_pred) = &jepa_world.patch
        {
            let jcfg = jepa_world.config();
            let reports = patch_pred.score_patches_batch(device, &feats, jcfg)?;
            for (pred, rep) in preds.iter_mut().zip(reports) {
                pred.patch_anomaly = rep.z_score;
                pred.bad_prob = fuse_anomaly_bad_prob(pred.bad_prob, rep.z_score, jcfg);
            }
        }
        Ok(preds)
    }

    /// 给定已提取的 DINOv2 特征批执行门控补丁 MIL 池化与多任务分类头（整批 GPU 一次分发，推理与训练验证共用）。
    pub(crate) fn predict_from_features(
        &self,
        device: &Device,
        feats: &[VitFeatures],
        config: &VisionConfig,
    ) -> Result<Vec<CropPrediction>, String> {
        if feats.is_empty() {
            return Ok(Vec::new());
        }
        let c_dim = feats[0].cls.len();
        let total_patches: usize = feats.iter().map(|f| f.grid.0 * f.grid.1).sum();
        let mut all_patches = Vec::with_capacity(total_patches * c_dim);
        for feat in feats {
            all_patches.extend_from_slice(&feat.patches);
        }

        // 将全部 N 颗板栗的补丁拼成单一批次跑 mil_v/mil_u/mil_w，CPU 端共享输入打包融合、GPU 端仅 2 次读回。
        let p_arr = device.array(all_patches)?;
        let (v_arr, u_arr) = Linear::run_pair(&self.mil_v, &self.mil_u, &p_arr)?;
        let mut vu = Array::to_vecs(&[&v_arr, &u_arr])?;
        let u_out = vu.pop().unwrap_or_default();
        let v_out = vu.pop().unwrap_or_default();
        let gated: Vec<f32> = v_out
            .iter()
            .zip(&u_out)
            .map(|(&vv, &uu)| tanh(vv) * sigmoid(uu))
            .collect();
        let g_arr = device.array(gated)?;
        let all_attn_logits = self.mil_w.run(&g_arr)?.into_vec()?;

        let mut fused_batch = Vec::with_capacity(feats.len() * c_dim * 4);
        let mut patch_cursor = 0usize;
        for feat in feats {
            let n_patches = feat.grid.0 * feat.grid.1;
            let attn_logits = &all_attn_logits[patch_cursor..patch_cursor + n_patches];
            patch_cursor += n_patches;

            let a_max = attn_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut attn_w = Vec::with_capacity(n_patches);
            let mut sum = 0.0f32;
            for &l in attn_logits {
                let e = exp((l - a_max).clamp(-30.0, 0.0));
                attn_w.push(e);
                sum += e;
            }
            let inv_sum = 1.0 / sum.max(1e-12);
            for w in &mut attn_w {
                *w *= inv_sum;
            }

            let mut avg = vec![0.0f32; c_dim];
            let mut max_p = vec![f32::NEG_INFINITY; c_dim];
            let mut mil = vec![0.0f32; c_dim];
            let inv_n = 1.0 / (n_patches.max(1) as f32);
            for (pi, row) in feat.patches.chunks_exact(c_dim).enumerate() {
                let aw = attn_w[pi];
                for c in 0..c_dim {
                    let v = row[c];
                    avg[c] += v * inv_n;
                    if v > max_p[c] {
                        max_p[c] = v;
                    }
                    mil[c] += v * aw;
                }
            }

            fused_batch.extend_from_slice(&feat.cls);
            fused_batch.extend_from_slice(&avg);
            fused_batch.extend_from_slice(&max_p);
            fused_batch.extend_from_slice(&mil);
        }

        let fused_arr = device.array(fused_batch)?;
        let normed = self.norm.run(fused_arr)?;
        let hidden = Activation::Gelu.run(self.fc.run(&normed)?)?;
        let qual_arr = self.quality.run(&hidden)?;
        let good_arr = match &self.good_types {
            Some(h) => Some(h.run(&hidden)?),
            None => None,
        };
        let bad_arr = match &self.bad_types {
            Some(h) => Some(h.run(&hidden)?),
            None => None,
        };
        let embed_arr = self.embed.run(&hidden)?;
        let mut head_refs: Vec<&Array> = Vec::with_capacity(4);
        head_refs.push(&qual_arr);
        if let Some(a) = &good_arr {
            head_refs.push(a);
        }
        if let Some(a) = &bad_arr {
            head_refs.push(a);
        }
        head_refs.push(&embed_arr);
        let mut head_vecs = Array::to_vecs(&head_refs)?;
        let embeds = head_vecs.pop().unwrap_or_default();
        let bad_logits = if bad_arr.is_some() {
            head_vecs.pop()
        } else {
            None
        };
        let good_logits = if good_arr.is_some() {
            head_vecs.pop()
        } else {
            None
        };
        let qual_logits = head_vecs.pop().unwrap_or_default();
        let edim = config.embed_dim;

        let mut out = Vec::with_capacity(feats.len());
        for i in 0..feats.len() {
            let good_type_probs = if let Some(gl) = &good_logits {
                let ng = config.good_types.len();
                let probs = softmax(&gl[i * ng..(i + 1) * ng]);
                config.good_types.iter().cloned().zip(probs).collect()
            } else {
                Vec::new()
            };
            let bad_type_probs = if let Some(bl) = &bad_logits {
                let nb = config.bad_types.len();
                config
                    .bad_types
                    .iter()
                    .cloned()
                    .zip(bl[i * nb..(i + 1) * nb].iter().map(|&v| sigmoid(v)))
                    .collect()
            } else {
                Vec::new()
            };
            out.push(CropPrediction {
                bad_prob: sigmoid(qual_logits[i]),
                good_type_probs,
                bad_type_probs,
                embedding: l2_normalize(&embeds[i * edim..(i + 1) * edim]),
                patch_anomaly: 0.0,
            });
        }
        Ok(out)
    }
}

/// 将多阶段空间特征按通道维度拼接为 `[n_patches, S * C]`。
pub(crate) fn concat_vit_stages(stages: &[Vec<f32>], n_patches: usize) -> Result<Vec<f32>, String> {
    if stages.is_empty() {
        return Err("DINOv2 未导出任何阶段特征".into());
    }
    let c = stages[0].len() / n_patches.max(1);
    let mut out = Vec::with_capacity(n_patches * stages.len() * c);
    for p in 0..n_patches {
        let off = p * c;
        for st in stages {
            out.extend_from_slice(&st[off..off + c]);
        }
    }
    Ok(out)
}

/// 构建多尺度标准归一化网格锚框 `[cx, cy, s, s]`（与 RF-DETR / Deformable-DETR 两阶段提议一致）。
pub(crate) fn build_multiscale_anchors(spatial_shapes: &[(usize, usize)]) -> Vec<[f32; 4]> {
    let total: usize = spatial_shapes.iter().map(|&(h, w)| h * w).sum();
    let mut anchors = Vec::with_capacity(total);
    for (lvl, &(h, w)) in spatial_shapes.iter().enumerate() {
        let base_s = match lvl {
            0 => 0.06f32,
            1 => 0.16f32,
            _ => 0.36f32,
        };
        for y in 0..h {
            let cy = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let cx = (x as f32 + 0.5) / w as f32;
                anchors.push([cx, cy, base_s, base_s]);
            }
        }
    }
    anchors
}

#[inline]
pub(crate) fn inv_sigmoid(p: f32) -> f32 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

/// 在逆 sigmoid 空间对归一化参考框 `[cx, cy, w, h]` 执行迭代精修。
#[inline]
pub(crate) fn refine_box(anchor: [f32; 4], delta: [f32; 4]) -> [f32; 4] {
    [
        sigmoid(inv_sigmoid(anchor[0]) + delta[0]),
        sigmoid(inv_sigmoid(anchor[1]) + delta[1]),
        sigmoid(inv_sigmoid(anchor[2]) + delta[2]).clamp(0.005, 1.0),
        sigmoid(inv_sigmoid(anchor[3]) + delta[3]).clamp(0.005, 1.0),
    ]
}
