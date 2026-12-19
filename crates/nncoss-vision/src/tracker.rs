//! 持久多目标追踪锁定、跨视角／跨图重识别（Re-ID）与不可逆单调坏果锁存状态机。
//!
//! 核心不变量（面向板栗质检业务硬约束）：
//! 1. **持续锁定**：视频连续帧通过 alpha-beta 预测 + IoU + 外观嵌入 + 尺寸一致性做贪心关联；
//! 2. **是不是之前的板栗**：短暂遮挡或跨图片／重新放入镜头时，通过多视角外观档案库（每颗板栗
//!    最多保存 8 个不同朝向的代表性嵌入）+ 尺寸容差做 Re-ID 复检匹配，并明确标出
//!    `is_previous_instance` 与匹配相似度；
//! 3. **不可逆单调坏果锁存**：每颗板栗一旦由 `Pending` 或 `Good` 确认为 `Bad`，将**永久锁存
//!    为 `Bad`**（记录首次锁存帧、是否由好变坏 `degraded_from_good` 与累积缺陷集合），即使
//!    之后翻面露出完好一侧也绝不回退为 `Good`。

use std::collections::BTreeMap;

use nncoss_core::verified::{
    LatchKernelState, LatchPolicyBp, PHASE_BAD_LOCKED, PHASE_GOOD, PHASE_PENDING, prob_to_bp,
    step_latch,
};
use nncoss_nn::layers::hungarian_assign;
use serde::{Deserialize, Serialize};

use crate::config::{LatchPolicy, PhysicalPrior};
use crate::geometry::{
    ContourEllipse, MultiViewGeometry, PhysicalEstimate, ScaleCalibration,
    annotate_batch_comparison,
};
use crate::jepa::{TrackQueryPrior, bbox_to_norm_cxcywh, norm_cxcywh_to_bbox};
use crate::model::VisionModel;

/// 图像坐标系中的检测框 `[x1, y1, x2, y2]`（像素）。
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn width(self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn cx(self) -> f32 {
        0.5 * (self.x1 + self.x2)
    }

    pub fn cy(self) -> f32 {
        0.5 * (self.y1 + self.y2)
    }

    pub fn area(self) -> f32 {
        self.width() * self.height()
    }

    pub fn iou(self, other: BBox) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let union = self.area() + other.area() - inter;
        if union > 1e-6 { inter / union } else { 0.0 }
    }
}

/// 单帧检测 + 多任务分类与外观特征（由 `VisionModel` 产生，送入 `InspectionTracker`）。
#[derive(Debug, Clone)]
pub struct DetectionObservation {
    pub bbox: BBox,
    pub det_score: f32,
    pub ellipse: ContourEllipse,
    /// 坏果概率（`[0, 1]`）；好果概率为 `1 - bad_prob`。
    pub bad_prob: f32,
    /// 好果细分类型概率表（与 `config.good_types` 对齐）。
    pub good_type_probs: Vec<(String, f32)>,
    /// 坏果多标签缺陷概率表（与 `config.bad_types` 对齐）。
    pub bad_type_probs: Vec<(String, f32)>,
    /// L2 归一化组合外观嵌入（神经 Re-ID 向量 + 表皮色泽纹理描述子）。
    pub embedding: Vec<f32>,
    /// 可选空间 Patch-JEPA 异常残差 z-score（未启用 JEPA 时为 0.0）。
    pub patch_anomaly: f32,
    /// 可选时序 Object-Centric JEPA 轨迹隐状态 `s_t`（未启用 JEPA 时为空）。
    pub jepa_latent: Vec<f32>,
}

/// 单种缺陷的累积证据。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DefectEvidence {
    pub peak_confidence: f32,
    pub hit_frames: u32,
    pub first_seen_frame: u64,
    pub last_seen_frame: u64,
}

/// 不可逆单调好坏质量状态机。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum QualityVerdict {
    /// 刚出现，尚未凑齐连续确认帧。
    Pending {
        good_streak: u32,
        bad_streak: u32,
        last_bad_prob: f32,
    },
    /// 已确认为好果（仍持续监控：一旦露出坏面或变质即永久转为 `Bad`）。
    Good {
        /// 最可能的好果细类（若未配置好果细类则为 None）。
        subtype: Option<String>,
        subtype_confidence: f32,
        subtype_scores: BTreeMap<String, f32>,
        confirm_frames: u32,
        bad_streak: u32,
    },
    /// 终态坏果锁存：一旦进入本状态**永不回退为 Good**，仅持续累积新发现的缺陷类型与最高置信度。
    Bad {
        defects: BTreeMap<String, DefectEvidence>,
        peak_bad_prob: f32,
        latched_at_frame: u64,
        /// 是否由先前已确认的 `Good` 变坏／滚转露出缺陷而来。
        degraded_from_good: bool,
    },
}

impl QualityVerdict {
    pub fn new() -> Self {
        Self::Pending {
            good_streak: 0,
            bad_streak: 0,
            last_bad_prob: 0.0,
        }
    }

    pub fn is_bad_locked(&self) -> bool {
        matches!(self, Self::Bad { .. })
    }

    pub fn is_good(&self) -> bool {
        matches!(self, Self::Good { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending { .. } => "pending",
            Self::Good { .. } => "good",
            Self::Bad { .. } => "bad",
        }
    }

    /// 将当前高层裁决映射到形式化可信微核（`verified/nncoss-spec-latch`）定点内核态。
    fn to_kernel_state(&self) -> LatchKernelState {
        match self {
            Self::Pending {
                good_streak,
                bad_streak,
                last_bad_prob,
            } => LatchKernelState {
                phase: PHASE_PENDING,
                good_streak: *good_streak,
                bad_streak: *bad_streak,
                confirm_frames: 0,
                peak_bad_bp: prob_to_bp(*last_bad_prob),
                latched_at_frame: 0,
                degraded_from_good: false,
            },
            Self::Good {
                confirm_frames,
                bad_streak,
                ..
            } => LatchKernelState {
                phase: PHASE_GOOD,
                good_streak: *confirm_frames,
                bad_streak: *bad_streak,
                confirm_frames: *confirm_frames,
                peak_bad_bp: 0,
                latched_at_frame: 0,
                degraded_from_good: false,
            },
            Self::Bad {
                peak_bad_prob,
                latched_at_frame,
                degraded_from_good,
                ..
            } => LatchKernelState {
                phase: PHASE_BAD_LOCKED,
                good_streak: 0,
                bad_streak: 0,
                confirm_frames: 0,
                peak_bad_bp: prob_to_bp(*peak_bad_prob),
                latched_at_frame: *latched_at_frame,
                degraded_from_good: *degraded_from_good,
            },
        }
    }

    /// 吸收新一帧的质量观测；状态转移决策直接委托形式化可信微核 `nncoss_core::verified::step_latch`，
    /// 严格遵守 `Pending/Good → Bad` 单调不可逆不变量。
    pub fn update(
        &mut self,
        frame_index: u64,
        bad_prob: f32,
        good_type_probs: &[(String, f32)],
        bad_type_probs: &[(String, f32)],
        policy: &LatchPolicy,
    ) {
        let mut active_defects = Vec::new();
        let mut max_defect_bp = 0u16;
        for (name, prob) in bad_type_probs {
            let p_bp = prob_to_bp(*prob);
            if p_bp > max_defect_bp {
                max_defect_bp = p_bp;
            }
            if (bad_prob >= policy.bad_threshold && *prob >= policy.defect_label_threshold)
                || *prob >= policy.bad_instant_threshold
            {
                active_defects.push((name.clone(), *prob));
            }
        }
        let policy_bp = LatchPolicyBp {
            bad_threshold_bp: prob_to_bp(policy.bad_threshold),
            bad_instant_bp: prob_to_bp(policy.bad_instant_threshold),
            bad_confirm_frames: policy.bad_confirm_frames,
            good_confirm_frames: policy.good_confirm_frames,
        };
        let next = step_latch(
            self.to_kernel_state(),
            frame_index,
            prob_to_bp(bad_prob),
            max_defect_bp,
            policy_bp,
        );

        match self {
            // 终态锁存：可信微核保证 `next.phase == PHASE_BAD_LOCKED`，绝不回退！
            Self::Bad {
                defects,
                peak_bad_prob,
                ..
            } => {
                debug_assert_eq!(next.phase, PHASE_BAD_LOCKED);
                if bad_prob > *peak_bad_prob {
                    *peak_bad_prob = bad_prob;
                }
                for (name, prob) in active_defects {
                    let entry = defects.entry(name).or_insert(DefectEvidence {
                        peak_confidence: prob,
                        hit_frames: 0,
                        first_seen_frame: frame_index,
                        last_seen_frame: frame_index,
                    });
                    entry.peak_confidence = entry.peak_confidence.max(prob);
                    entry.hit_frames = entry.hit_frames.saturating_add(1);
                    entry.last_seen_frame = frame_index;
                }
            }
            Self::Good {
                subtype,
                subtype_confidence,
                subtype_scores,
                confirm_frames,
                bad_streak,
            } => {
                if next.phase == PHASE_BAD_LOCKED {
                    let defects = seed_defects(frame_index, bad_prob, active_defects);
                    *self = Self::Bad {
                        defects,
                        peak_bad_prob: bad_prob,
                        latched_at_frame: next.latched_at_frame,
                        degraded_from_good: next.degraded_from_good,
                    };
                } else {
                    *bad_streak = next.bad_streak;
                    if next.bad_streak == 0 {
                        *confirm_frames = next.confirm_frames;
                        merge_good_subtypes(
                            subtype,
                            subtype_confidence,
                            subtype_scores,
                            good_type_probs,
                        );
                    }
                }
            }
            Self::Pending {
                good_streak,
                bad_streak,
                last_bad_prob,
            } => {
                *last_bad_prob = bad_prob;
                match next.phase {
                    PHASE_BAD_LOCKED => {
                        let defects = seed_defects(frame_index, bad_prob, active_defects);
                        *self = Self::Bad {
                            defects,
                            peak_bad_prob: bad_prob,
                            latched_at_frame: next.latched_at_frame,
                            degraded_from_good: next.degraded_from_good,
                        };
                    }
                    PHASE_GOOD => {
                        let mut subtype = None;
                        let mut subtype_confidence = 0.0;
                        let mut subtype_scores = BTreeMap::new();
                        merge_good_subtypes(
                            &mut subtype,
                            &mut subtype_confidence,
                            &mut subtype_scores,
                            good_type_probs,
                        );
                        *self = Self::Good {
                            subtype,
                            subtype_confidence,
                            subtype_scores,
                            confirm_frames: next.confirm_frames,
                            bad_streak: 0,
                        };
                    }
                    _ => {
                        *good_streak = next.good_streak;
                        *bad_streak = next.bad_streak;
                    }
                }
            }
        }
    }
}

impl Default for QualityVerdict {
    fn default() -> Self {
        Self::new()
    }
}

fn seed_defects(
    frame_index: u64,
    bad_prob: f32,
    active_defects: Vec<(String, f32)>,
) -> BTreeMap<String, DefectEvidence> {
    let mut defects = BTreeMap::new();
    for (name, prob) in active_defects {
        defects.insert(
            name,
            DefectEvidence {
                peak_confidence: prob,
                hit_frames: 1,
                first_seen_frame: frame_index,
                last_seen_frame: frame_index,
            },
        );
    }
    if defects.is_empty() {
        defects.insert(
            "综合坏果".into(),
            DefectEvidence {
                peak_confidence: bad_prob,
                hit_frames: 1,
                first_seen_frame: frame_index,
                last_seen_frame: frame_index,
            },
        );
    }
    defects
}

fn merge_good_subtypes(
    best_name: &mut Option<String>,
    best_conf: &mut f32,
    ema_scores: &mut BTreeMap<String, f32>,
    probs: &[(String, f32)],
) {
    if probs.is_empty() {
        return;
    }
    const ALPHA: f32 = 0.35;
    for (name, prob) in probs {
        ema_scores
            .entry(name.clone())
            .and_modify(|v| *v = (1.0 - ALPHA) * *v + ALPHA * *prob)
            .or_insert(*prob);
    }
    if let Some((name, score)) = ema_scores.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
        *best_name = Some(name.clone());
        *best_conf = *score;
    }
}

/// 轻量常速 2D 框平滑滤波器（预测下一帧位置以稳定追踪滚动板栗）。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoxFilter {
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    vx: f32,
    vy: f32,
    #[serde(default)]
    vw: f32,
    #[serde(default)]
    vh: f32,
}

impl BoxFilter {
    fn new(b: BBox) -> Self {
        Self {
            cx: b.cx(),
            cy: b.cy(),
            w: b.width(),
            h: b.height(),
            vx: 0.0,
            vy: 0.0,
            vw: 0.0,
            vh: 0.0,
        }
    }

    fn predict(&mut self) -> BBox {
        self.cx += self.vx;
        self.cy += self.vy;
        self.vx *= 0.85;
        self.vy *= 0.85;
        self.vw *= 0.70;
        self.vh *= 0.70;
        self.bbox()
    }

    fn update(&mut self, b: BBox) {
        let (ncx, ncy) = (b.cx(), b.cy());
        let (nw, nh) = (b.width(), b.height());
        self.vx = 0.55 * self.vx + 0.45 * (ncx - self.cx);
        self.vy = 0.55 * self.vy + 0.45 * (ncy - self.cy);
        self.vw = 0.55 * self.vw + 0.45 * (nw - self.w);
        self.vh = 0.55 * self.vh + 0.45 * (nh - self.h);
        self.cx = 0.25 * self.cx + 0.75 * ncx;
        self.cy = 0.25 * self.cy + 0.75 * ncy;
        self.w = 0.30 * self.w + 0.70 * nw;
        self.h = 0.30 * self.h + 0.70 * nh;
    }

    fn motion_norm(&self, img_w: f32, img_h: f32, dt: f32) -> [f32; 5] {
        let iw = img_w.max(1.0);
        let ih = img_h.max(1.0);
        [
            (self.vx / iw).clamp(-0.5, 0.5),
            (self.vy / ih).clamp(-0.5, 0.5),
            (self.vw / iw).clamp(-0.3, 0.3),
            (self.vh / ih).clamp(-0.3, 0.3),
            dt.clamp(0.1, 4.0),
        ]
    }

    fn bbox(&self) -> BBox {
        BBox {
            x1: self.cx - 0.5 * self.w,
            y1: self.cy - 0.5 * self.h,
            x2: self.cx + 0.5 * self.w,
            y2: self.cy + 0.5 * self.h,
        }
    }
}

/// 单颗板栗的多视角外观特征库（最多保存 8 个角度多样化的 L2 归一化嵌入）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MultiViewGallery {
    pub templates: Vec<Vec<f32>>,
}

const MAX_GALLERY_VIEWS: usize = 8;
const MAX_JEPA_HISTORY: usize = 16;
const MAX_EMBEDDING_DIM: usize = 256;
const MAX_ARCHIVE_RECORDS: usize = 10_000;

impl MultiViewGallery {
    pub fn max_similarity(&self, emb: &[f32]) -> f32 {
        self.templates
            .iter()
            .map(|t| cosine_similarity(t, emb))
            .fold(0.0f32, f32::max)
    }

    /// 角度多样化插入：若与已有视角差异明显则新增视角模板，否则平滑更新最相似视角。
    pub fn absorb(&mut self, emb: &[f32]) {
        if emb.is_empty() {
            return;
        }
        if self.templates.is_empty() {
            self.templates.push(l2_normalize(emb));
            return;
        }
        let (best_idx, best_sim) = self
            .templates
            .iter()
            .enumerate()
            .map(|(i, t)| (i, cosine_similarity(t, emb)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if best_sim < 0.92 && self.templates.len() < MAX_GALLERY_VIEWS {
            self.templates.push(l2_normalize(emb));
        } else {
            let target = &mut self.templates[best_idx];
            if target.len() == emb.len() {
                for (t, &e) in target.iter_mut().zip(emb) {
                    *t = 0.80 * *t + 0.20 * e;
                }
                *target = l2_normalize(target);
            }
        }
    }
}

/// 目标匹配来源：清晰回答“是不是之前见过的板栗”。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MatchSource {
    /// 连续视频帧内直接锁定（同一运动轨迹）。
    ContinuousTrack { iou: f32, similarity: f32 },
    /// 跨遮挡或跨图片通过外观 + 尺寸重识别确认为之前的同一颗板栗。
    ReIdentified {
        similarity: f32,
        previous_last_seen_frame: u64,
    },
    /// 首次出现的新板栗。
    NewInstance,
}

/// 档案中持久保存的单颗板栗实体记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChestnutRecord {
    pub id: u64,
    pub first_seen_frame: u64,
    pub last_seen_frame: u64,
    pub seen_count: u64,
    pub missed_frames: u32,
    pub active: bool,
    filter: BoxFilter,
    pub gallery: MultiViewGallery,
    pub quality: QualityVerdict,
    pub geometry: MultiViewGeometry,
    /// 时序 OT-JEPA 当前轨迹隐状态 `s_t`。
    #[serde(default)]
    pub jepa_state: Vec<f32>,
    /// 时序 OT-JEPA 预判的下一帧隐状态 `ŝ_{t+1}`（跨翻面/遮挡匹配核心特征）。
    #[serde(default)]
    pub jepa_predicted_state: Vec<f32>,
    /// 滚转多视角隐状态历史（最多保留 16 帧多样化视角，供 Temporal Gated-MIL 聚合）。
    #[serde(default)]
    pub jepa_history: Vec<Vec<f32>>,
    /// 历史峰值空间 Patch-JEPA 异常度 z-score。
    #[serde(default)]
    pub peak_anomaly: f32,
    /// 历史空间 Patch-JEPA 异常度累计和（计算多帧均值）。
    #[serde(default)]
    pub anomaly_sum: f32,
}

/// 单帧输出的单颗板栗实时检测与锁定结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedObject {
    pub id: u64,
    pub bbox: BBox,
    pub ellipse: ContourEllipse,
    pub det_score: f32,
    pub bad_prob: f32,
    /// 空间 Patch-JEPA 局部异常残差 z-score（未启用 JEPA 时为 0.0）。
    #[serde(default)]
    pub patch_anomaly: f32,
    /// 时序 Temporal-MIL 多视角聚合坏果概率（启用 JEPA 且累计 ≥2 帧时有值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_bad_prob: Option<f32>,
    /// 是否确认为先前出现过的板栗（连续追踪或跨图 Re-ID 命中）。
    pub is_previous_instance: bool,
    pub match_source: MatchSource,
    pub first_seen_frame: u64,
    pub seen_count: u64,
    pub quality: QualityVerdict,
    pub physical: PhysicalEstimate,
}

/// 单帧汇总统计。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameSummary {
    pub visible_total: usize,
    pub visible_good: usize,
    pub visible_bad: usize,
    pub visible_pending: usize,
    pub reidentified_count: usize,
    pub archive_total: usize,
    pub archive_good: usize,
    pub archive_bad_locked: usize,
}

/// 单帧完整质检结果。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameInspection {
    pub frame_index: u64,
    pub inference_ms: f64,
    pub objects: Vec<TrackedObject>,
    pub summary: FrameSummary,
}

/// 可持久化到磁盘（JSON）的板栗身份档案库，实现跨会话／跨图片重识别与坏果永久记忆。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectionArchive {
    pub version: u32,
    pub frame_index: u64,
    pub next_id: u64,
    pub records: Vec<ChestnutRecord>,
}

/// 持久多目标追踪与板栗质量锁存引擎。
pub struct InspectionTracker {
    frame_index: u64,
    next_id: u64,
    policy: LatchPolicy,
    prior: PhysicalPrior,
    calibration: ScaleCalibration,
    records: Vec<ChestnutRecord>,
}

impl InspectionTracker {
    pub fn new(policy: LatchPolicy, prior: PhysicalPrior, calibration: ScaleCalibration) -> Self {
        Self {
            frame_index: 0,
            next_id: 1,
            policy,
            prior,
            calibration,
            records: Vec::new(),
        }
    }

    pub fn set_calibration(&mut self, calibration: ScaleCalibration) {
        self.calibration = calibration;
        // 切换标定比例或切回像素模式后清空历史毫米样本，避免不同比例尺混合。
        for rec in &mut self.records {
            rec.geometry.clear_mm_samples();
        }
    }

    pub fn calibration(&self) -> &ScaleCalibration {
        &self.calibration
    }

    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.next_id = 1;
        self.records.clear();
    }

    pub fn export_archive(&self) -> InspectionArchive {
        InspectionArchive {
            version: 1,
            frame_index: self.frame_index,
            next_id: self.next_id,
            records: self.records.clone(),
        }
    }

    pub fn import_archive(&mut self, mut archive: InspectionArchive) -> Result<(), String> {
        if archive.version != 1 {
            return Err(format!(
                "不支持的质检档案版本：{}（当前仅支持版本 1）",
                archive.version
            ));
        }
        if archive.records.len() > MAX_ARCHIVE_RECORDS {
            return Err(format!(
                "质检档案记录数 {} 超过上限 {MAX_ARCHIVE_RECORDS}",
                archive.records.len()
            ));
        }
        // 裁剪外部归档中的模板与几何样本长度，并清除重复 ID。
        let mut seen_ids = std::collections::HashSet::with_capacity(archive.records.len());
        archive.records.retain_mut(|rec| {
            if !seen_ids.insert(rec.id) {
                return false;
            }
            rec.gallery.templates.truncate(MAX_GALLERY_VIEWS);
            for tmpl in &mut rec.gallery.templates {
                if tmpl.len() > MAX_EMBEDDING_DIM {
                    tmpl.truncate(MAX_EMBEDDING_DIM);
                }
            }
            rec.jepa_state.truncate(MAX_EMBEDDING_DIM * 4);
            rec.jepa_predicted_state.truncate(MAX_EMBEDDING_DIM * 4);
            rec.jepa_history.truncate(MAX_JEPA_HISTORY);
            for h in &mut rec.jepa_history {
                h.truncate(MAX_EMBEDDING_DIM * 4);
            }
            rec.geometry.sanitize_limits();
            true
        });
        self.frame_index = archive.frame_index;
        self.next_id = archive
            .next_id
            .max(
                archive
                    .records
                    .iter()
                    .map(|r| r.id.saturating_add(1))
                    .max()
                    .unwrap_or(1),
            )
            .max(1);
        self.records = archive.records;
        // 跨会话加载时全部标记为归档态，下一帧通过 Re-ID 复检匹配。
        for rec in &mut self.records {
            rec.active = false;
        }
        Ok(())
    }

    /// 跨独立静态图片对比时调用：把活跃轨迹转入归档，强制下一张图走外观+尺寸 Re-ID 复检。
    pub fn archive_active_tracks(&mut self) {
        for rec in &mut self.records {
            rec.active = false;
        }
    }

    pub fn records(&self) -> &[ChestnutRecord] {
        &self.records
    }

    /// 生成下一帧 RF-DETR 活跃轨迹 Track Query 先验（利用 OT-JEPA 隐空间预测把运动/半遮挡板栗注入解码器）。
    pub fn active_track_priors(
        &self,
        model: &VisionModel,
        img_w: usize,
        img_h: usize,
    ) -> Vec<TrackQueryPrior> {
        let Some(jepa) = model.jepa() else {
            return Vec::new();
        };
        if !jepa.has_track_query_bridge() || img_w == 0 || img_h == 0 {
            return Vec::new();
        }
        let (iw, ih) = (img_w as f32, img_h as f32);
        let sz = model.config().input_size as f32;
        let scale = (sz / iw).min(sz / ih);
        let pad_x = 0.5 * (sz - iw * scale);
        let pad_y = 0.5 * (sz - ih * scale);

        let mut priors = Vec::new();
        for rec in &self.records {
            if !rec.active || rec.jepa_state.is_empty() || rec.missed_frames > 6 {
                continue;
            }
            let norm_box = bbox_to_norm_cxcywh(rec.filter.bbox(), iw, ih);
            let dt = (rec.missed_frames + 1) as f32;
            let motion = rec.filter.motion_norm(iw, ih, dt);
            let Ok((pred_s, pred_nb)) =
                jepa.temporal
                    .predict_next(model.device(), &rec.jepa_state, norm_box, motion)
            else {
                continue;
            };
            let pred_px = norm_cxcywh_to_bbox(pred_nb, iw, ih);
            let lx1 = ((pred_px.x1 * scale + pad_x) / sz).clamp(0.0, 1.0);
            let ly1 = ((pred_px.y1 * scale + pad_y) / sz).clamp(0.0, 1.0);
            let lx2 = ((pred_px.x2 * scale + pad_x) / sz).clamp(lx1 + 0.004, 1.0);
            let ly2 = ((pred_px.y2 * scale + pad_y) / sz).clamp(ly1 + 0.004, 1.0);
            let lb_cxcywh = [
                0.5 * (lx1 + lx2),
                0.5 * (ly1 + ly2),
                (lx2 - lx1).clamp(0.005, 1.0),
                (ly2 - ly1).clamp(0.005, 1.0),
            ];
            if let Ok(Some(prior)) =
                jepa.temporal
                    .project_track_query(model.device(), rec.id, &pred_s, lb_cxcywh)
            {
                priors.push(prior);
            }
        }
        priors
    }

    /// 推进一帧：关联追踪 / Re-ID 复检 / 单调坏果锁存 / 多视角体积重量估算 / 同批尺寸对比。
    pub fn step(
        &mut self,
        observations: &[DetectionObservation],
        inference_ms: f64,
    ) -> FrameInspection {
        self.step_with_model(observations, inference_ms, (0, 0), None)
    }

    /// 融合时序 OT-JEPA 隐空间预测 + 精确匈牙利匹配 + Temporal-MIL 多视角分类聚合的帧推进入口。
    pub fn step_with_model(
        &mut self,
        observations: &[DetectionObservation],
        inference_ms: f64,
        img_dims: (usize, usize),
        model: Option<&VisionModel>,
    ) -> FrameInspection {
        self.frame_index = self.frame_index.saturating_add(1);
        let frame = self.frame_index;
        let jepa_ctx = model.and_then(|m| m.jepa().map(|j| (m.device(), j)));
        let (img_w, img_h) = ((img_dims.0.max(1)) as f32, (img_dims.1.max(1)) as f32);
        let has_dims = img_dims.0 > 0 && img_dims.1 > 0;

        // 优先用标定后的物理毫米直径做尺寸一致性检验（跨拍摄距离不变），未标定时回退像素直径。
        let obs_diams_mm: Vec<Option<f32>> = observations
            .iter()
            .map(|obs| {
                self.calibration
                    .ellipse_to_mm(&obs.ellipse)
                    .map(|(maj, min)| (maj * min).max(0.0).sqrt())
            })
            .collect();

        // 1. 预测活跃轨迹下一帧位置与 JEPA 滚转隐表征 `ŝ_{t+1}`（遮挡期间持续自回归推演）
        let mut predicted: Vec<(usize, BBox)> = Vec::new();
        for (idx, rec) in self.records.iter_mut().enumerate() {
            if !rec.active {
                continue;
            }
            let base_box = rec.filter.bbox();
            let mut pred_box = rec.filter.predict();
            if let Some((dev, jepa)) = jepa_ctx
                && has_dims
                && !rec.jepa_state.is_empty()
            {
                let nb = bbox_to_norm_cxcywh(base_box, img_w, img_h);
                let motion = rec.filter.motion_norm(img_w, img_h, 1.0);
                if let Ok((pred_s, pred_nb)) =
                    jepa.temporal.predict_next(dev, &rec.jepa_state, nb, motion)
                {
                    rec.jepa_predicted_state = pred_s;
                    let j_box = norm_cxcywh_to_bbox(pred_nb, img_w, img_h);
                    // 融合物理常速预测与 JEPA 非线性运动微调（50/50 稳健平滑）
                    pred_box = BBox {
                        x1: 0.5 * pred_box.x1 + 0.5 * j_box.x1,
                        y1: 0.5 * pred_box.y1 + 0.5 * j_box.y1,
                        x2: 0.5 * pred_box.x2 + 0.5 * j_box.x2,
                        y2: 0.5 * pred_box.y2 + 0.5 * j_box.y2,
                    };
                }
            }
            predicted.push((idx, pred_box));
        }

        let mut matched_obs = vec![false; observations.len()];
        let mut matched_rec = vec![false; self.records.len()];
        let mut assignments: Vec<(usize, usize, MatchSource)> = Vec::new();

        // 2. 第一阶段：连续活跃轨迹关联（精确匈牙利全局最优匹配，融合 IoU + 静态多视角 + JEPA 滚转隐预测）
        if !predicted.is_empty() && !observations.is_empty() {
            let nr = predicted.len();
            let no = observations.len();
            const FORBID_COST: f32 = 1e4;
            let mut cost = vec![FORBID_COST; nr * no];
            let mut meta = vec![(0.0f32, 0.0f32, false); nr * no];

            for (ri, &(rec_idx, pred_box)) in predicted.iter().enumerate() {
                let rec = &self.records[rec_idx];
                let rec_diam = rec.geometry.robust_diameter_px();
                let rec_diam_mm = rec.geometry.robust_diameter_mm();
                for (oi, obs) in observations.iter().enumerate() {
                    let iou = pred_box.iou(obs.bbox);
                    let gallery_sim = rec.gallery.max_similarity(&obs.embedding);
                    let jepa_sim = if !rec.jepa_predicted_state.is_empty()
                        && rec.jepa_predicted_state.len() == obs.jepa_latent.len()
                    {
                        cosine_similarity(&rec.jepa_predicted_state, &obs.jepa_latent)
                    } else {
                        -1.0
                    };
                    let sim = gallery_sim.max(jepa_sim);
                    let size_ok = match (rec_diam_mm, obs_diams_mm[oi]) {
                        (Some(rm), Some(om)) => size_compatible(rm, om, self.policy.size_tolerance),
                        _ => {
                            let obs_diam = (obs.ellipse.major_px * obs.ellipse.minor_px)
                                .max(0.0)
                                .sqrt();
                            size_compatible(rec_diam, obs_diam, self.policy.size_tolerance)
                        }
                    };
                    // 启用 JEPA 时在高速滚转/短时遮挡恢复帧放宽 IoU 门限至 0.02（仅当 JEPA 隐预测相似度极高且尺寸相容）
                    let jepa_relink = jepa_sim >= (self.policy.reid_threshold - 0.04).max(0.68)
                        && iou >= 0.02
                        && size_ok;
                    if iou >= 0.20
                        || (iou >= 0.05 && sim >= self.policy.reid_threshold && size_ok)
                        || jepa_relink
                    {
                        let score = 0.60 * iou + 0.40 * sim.max(0.0);
                        cost[ri * no + oi] = 1.0 - score;
                        meta[ri * no + oi] = (iou, sim, true);
                    }
                }
            }
            for (ri, oi) in hungarian_assign(&cost, nr, no) {
                let (iou, sim, valid) = meta[ri * no + oi];
                if !valid {
                    continue;
                }
                let rec_idx = predicted[ri].0;
                matched_rec[rec_idx] = true;
                matched_obs[oi] = true;
                assignments.push((
                    rec_idx,
                    oi,
                    MatchSource::ContinuousTrack {
                        iou: (iou * 1000.0).round() / 1000.0,
                        similarity: (sim * 1000.0).round() / 1000.0,
                    },
                ));
            }
        }

        // 3. 第二阶段：未命中观测与历史／遮挡档案库做外观 + 尺寸 Re-ID 复检（“是不是之前的板栗”）
        let mut stage2_pairs: Vec<(f32, usize, usize, f32)> = Vec::new();
        for (rec_idx, rec) in self.records.iter().enumerate() {
            if matched_rec[rec_idx] {
                continue;
            }
            let rec_diam = rec.geometry.robust_diameter_px();
            let rec_diam_mm = rec.geometry.robust_diameter_mm();
            for (obs_idx, obs) in observations.iter().enumerate() {
                if matched_obs[obs_idx] {
                    continue;
                }
                let size_ok = match (rec_diam_mm, obs_diams_mm[obs_idx]) {
                    (Some(rm), Some(om)) => size_compatible(rm, om, self.policy.size_tolerance),
                    _ => {
                        let obs_diam = (obs.ellipse.major_px * obs.ellipse.minor_px)
                            .max(0.0)
                            .sqrt();
                        size_compatible(rec_diam, obs_diam, self.policy.size_tolerance)
                    }
                };
                if !size_ok {
                    continue;
                }
                let gallery_sim = rec.gallery.max_similarity(&obs.embedding);
                let jepa_sim = if !rec.jepa_predicted_state.is_empty()
                    && rec.jepa_predicted_state.len() == obs.jepa_latent.len()
                {
                    cosine_similarity(&rec.jepa_predicted_state, &obs.jepa_latent)
                } else if !rec.jepa_state.is_empty()
                    && rec.jepa_state.len() == obs.jepa_latent.len()
                {
                    cosine_similarity(&rec.jepa_state, &obs.jepa_latent)
                } else {
                    -1.0
                };
                let sim = gallery_sim.max(jepa_sim);
                if sim >= self.policy.reid_threshold {
                    stage2_pairs.push((sim, rec_idx, obs_idx, sim));
                }
            }
        }
        stage2_pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, rec_idx, obs_idx, sim) in stage2_pairs {
            if !matched_rec[rec_idx] && !matched_obs[obs_idx] {
                matched_rec[rec_idx] = true;
                matched_obs[obs_idx] = true;
                let prev_frame = self.records[rec_idx].last_seen_frame;
                assignments.push((
                    rec_idx,
                    obs_idx,
                    MatchSource::ReIdentified {
                        similarity: (sim * 1000.0).round() / 1000.0,
                        previous_last_seen_frame: prev_frame,
                    },
                ));
            }
        }

        // 4. 更新未命中的活跃轨迹丢失计数（遮挡期间由 JEPA 预测态继续滚动），超限时转入持久档案
        for (rec_idx, rec) in self.records.iter_mut().enumerate() {
            if rec.active && !matched_rec[rec_idx] {
                rec.missed_frames = rec.missed_frames.saturating_add(1);
                if !rec.jepa_predicted_state.is_empty() {
                    rec.jepa_state = rec.jepa_predicted_state.clone();
                }
                if rec.missed_frames > self.policy.max_missed_frames {
                    rec.active = false;
                }
            }
        }

        // 5. 为剩余全新观测创建新的锁定实体
        for (obs_idx, obs) in observations.iter().enumerate() {
            if matched_obs[obs_idx] {
                continue;
            }
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let rec_idx = self.records.len();
            self.records.push(ChestnutRecord {
                id,
                first_seen_frame: frame,
                last_seen_frame: frame,
                seen_count: 0,
                missed_frames: 0,
                active: true,
                filter: BoxFilter::new(obs.bbox),
                gallery: MultiViewGallery::default(),
                quality: QualityVerdict::new(),
                geometry: MultiViewGeometry::default(),
                jepa_state: obs.jepa_latent.clone(),
                jepa_predicted_state: Vec::new(),
                jepa_history: Vec::new(),
                peak_anomaly: obs.patch_anomaly,
                anomaly_sum: 0.0,
            });
            assignments.push((rec_idx, obs_idx, MatchSource::NewInstance));
        }

        // 6. 吸收观测、推进 JEPA 轨迹状态与 Temporal-MIL 聚合、推进单调坏果锁存器、更新物理测量
        let mut objects = Vec::with_capacity(assignments.len());
        let mut estimates = Vec::with_capacity(assignments.len());
        for (rec_idx, obs_idx, match_source) in assignments {
            let obs = &observations[obs_idx];
            let rec = &mut self.records[rec_idx];
            let is_previous = !matches!(match_source, MatchSource::NewInstance);
            if matches!(match_source, MatchSource::ReIdentified { .. }) {
                rec.filter = BoxFilter::new(obs.bbox);
            } else {
                rec.filter.update(obs.bbox);
            }
            rec.active = true;
            rec.missed_frames = 0;
            rec.last_seen_frame = frame;
            rec.seen_count = rec.seen_count.saturating_add(1);
            rec.gallery.absorb(&obs.embedding);
            rec.geometry.observe(&obs.ellipse, &self.calibration);
            rec.peak_anomaly = rec.peak_anomaly.max(obs.patch_anomaly);
            rec.anomaly_sum += obs.patch_anomaly;

            if !obs.jepa_latent.is_empty() {
                // 平滑融合隐状态并按视角多样性追加到 Temporal-MIL 历史环（上限 16 帧）
                if rec.jepa_state.len() == obs.jepa_latent.len() {
                    let mut blended = Vec::with_capacity(obs.jepa_latent.len());
                    for (&prev, &cur) in rec.jepa_state.iter().zip(&obs.jepa_latent) {
                        blended.push(0.35 * prev + 0.65 * cur);
                    }
                    rec.jepa_state = l2_normalize(&blended);
                } else {
                    rec.jepa_state = obs.jepa_latent.clone();
                }
                let diverse = rec
                    .jepa_history
                    .last()
                    .map(|last| cosine_similarity(last, &obs.jepa_latent) < 0.985)
                    .unwrap_or(true);
                if diverse || rec.jepa_history.is_empty() {
                    if rec.jepa_history.len() >= MAX_JEPA_HISTORY {
                        rec.jepa_history.remove(0);
                    }
                    rec.jepa_history.push(obs.jepa_latent.clone());
                }
            }

            let mean_anom = rec.anomaly_sum / rec.seen_count.max(1) as f32;
            let temporal_bad_prob = if let Some((dev, jepa)) = jepa_ctx
                && rec.jepa_history.len() >= 2
            {
                jepa.temporal
                    .aggregate_track_quality(dev, &rec.jepa_history, rec.peak_anomaly, mean_anom)
                    .ok()
                    .flatten()
            } else {
                None
            };
            let effective_bad_prob = match temporal_bad_prob {
                Some(tp) => 0.60 * obs.bad_prob + 0.40 * tp,
                None => obs.bad_prob,
            };

            rec.quality.update(
                frame,
                effective_bad_prob,
                &obs.good_type_probs,
                &obs.bad_type_probs,
                &self.policy,
            );

            let good_sub = match &rec.quality {
                QualityVerdict::Good { subtype, .. } => subtype.as_deref(),
                _ => None,
            };
            let est = rec.geometry.estimate(&self.prior, good_sub);
            estimates.push(est);
            objects.push(TrackedObject {
                id: rec.id,
                bbox: obs.bbox,
                ellipse: obs.ellipse,
                det_score: obs.det_score,
                bad_prob: effective_bad_prob,
                patch_anomaly: obs.patch_anomaly,
                temporal_bad_prob,
                is_previous_instance: is_previous,
                match_source,
                first_seen_frame: rec.first_seen_frame,
                seen_count: rec.seen_count,
                quality: rec.quality.clone(),
                physical: estimates.last().unwrap().clone(),
            });
        }

        // 7. 批次内尺寸排名与相对对比
        annotate_batch_comparison(&mut estimates);
        for (obj, est) in objects.iter_mut().zip(estimates) {
            obj.physical = est;
        }
        objects.sort_by_key(|o| o.id);

        // 长时间连续流运行时限制档案总量：优先淘汰最早的非坏果归档，其次最早的坏果归档。
        while self.records.len() > MAX_ARCHIVE_RECORDS {
            let victim = self
                .records
                .iter()
                .enumerate()
                .filter(|(_, r)| !r.active && !r.quality.is_bad_locked())
                .min_by_key(|(_, r)| r.last_seen_frame)
                .map(|(i, _)| i)
                .or_else(|| {
                    self.records
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| !r.active)
                        .min_by_key(|(_, r)| r.last_seen_frame)
                        .map(|(i, _)| i)
                });
            let Some(idx) = victim else {
                break;
            };
            self.records.swap_remove(idx);
        }

        let summary = FrameSummary {
            visible_total: objects.len(),
            visible_good: objects.iter().filter(|o| o.quality.is_good()).count(),
            visible_bad: objects.iter().filter(|o| o.quality.is_bad_locked()).count(),
            visible_pending: objects
                .iter()
                .filter(|o| matches!(o.quality, QualityVerdict::Pending { .. }))
                .count(),
            reidentified_count: objects
                .iter()
                .filter(|o| matches!(o.match_source, MatchSource::ReIdentified { .. }))
                .count(),
            archive_total: self.records.len(),
            archive_good: self.records.iter().filter(|r| r.quality.is_good()).count(),
            archive_bad_locked: self
                .records
                .iter()
                .filter(|r| r.quality.is_bad_locked())
                .count(),
        };

        FrameInspection {
            frame_index: frame,
            inference_ms,
            objects,
            summary,
        }
    }
}

fn size_compatible(a: f32, b: f32, tol: f32) -> bool {
    if a <= 1e-3 || b <= 1e-3 {
        return true;
    }
    ((a - b).abs() / a.max(b)) <= tol
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        v.iter().map(|x| x / norm).collect()
    } else {
        v.to_vec()
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(
        x: f32,
        y: f32,
        bad_prob: f32,
        bad_types: Vec<(&str, f32)>,
        emb: Vec<f32>,
    ) -> DetectionObservation {
        DetectionObservation {
            bbox: BBox {
                x1: x,
                y1: y,
                x2: x + 60.0,
                y2: y + 54.0,
            },
            det_score: 0.95,
            ellipse: ContourEllipse {
                cx: x + 30.0,
                cy: y + 27.0,
                major_px: 58.0,
                minor_px: 52.0,
                angle_rad: 0.0,
                area_px2: 2300.0,
                solidity: 0.96,
            },
            bad_prob,
            good_type_probs: vec![("标准中果".into(), 0.85), ("小果".into(), 0.15)],
            bad_type_probs: bad_types
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            embedding: l2_normalize(&emb),
            patch_anomaly: 0.0,
            jepa_latent: Vec::new(),
        }
    }

    #[test]
    fn good_chestnut_turning_bad_is_permanently_latched_and_reidentified() {
        let mut tracker = InspectionTracker::new(
            LatchPolicy::default(),
            PhysicalPrior::default(),
            ScaleCalibration::MmPerPixel { mm_per_px: 0.5 },
        );
        let chestnut_a = vec![1.0, 0.2, -0.3, 0.5];
        let chestnut_b = vec![-0.4, 0.9, 0.3, -0.2];

        // 连续 3 帧完好 -> 确认为 Good("标准中果")
        for step in 0..3 {
            let res = tracker.step(
                &[obs(
                    20.0 + step as f32 * 4.0,
                    30.0,
                    0.05,
                    vec![],
                    chestnut_a.clone(),
                )],
                1.0,
            );
            assert_eq!(res.objects.len(), 1);
            assert_eq!(res.objects[0].id, 1);
            if step == 2 {
                assert!(matches!(
                    res.objects[0].quality,
                    QualityVerdict::Good { ref subtype, .. } if subtype.as_deref() == Some("标准中果")
                ));
            }
        }

        // 第 4–5 帧滚转露出虫眼 -> 永久锁存为 Bad 且标记 degraded_from_good = true
        tracker.step(
            &[obs(
                32.0,
                30.0,
                0.72,
                vec![("虫眼", 0.78)],
                chestnut_a.clone(),
            )],
            1.0,
        );
        let latched = tracker.step(
            &[obs(
                36.0,
                30.0,
                0.76,
                vec![("虫眼", 0.82)],
                chestnut_a.clone(),
            )],
            1.0,
        );
        match &latched.objects[0].quality {
            QualityVerdict::Bad {
                defects,
                degraded_from_good,
                ..
            } => {
                assert!(*degraded_from_good);
                assert!(defects.contains_key("虫眼"));
            }
            other => panic!("expected Bad locked, got {other:?}"),
        }

        // 即使后续 10 帧完全翻回完好一面（bad_prob = 0.01），也必须永远保持 Bad！
        for k in 0..10 {
            let res = tracker.step(
                &[obs(40.0 + k as f32, 30.0, 0.01, vec![], chestnut_a.clone())],
                1.0,
            );
            assert!(res.objects[0].quality.is_bad_locked());
        }

        // 跨图／跨会话存档并重新检测：把板栗 A 放到完全不同位置 + 引入新板栗 B
        let archive = tracker.export_archive();
        let json = serde_json::to_string(&archive).unwrap();
        let restored: InspectionArchive = serde_json::from_str(&json).unwrap();
        let mut tracker2 = InspectionTracker::new(
            LatchPolicy::default(),
            PhysicalPrior::default(),
            ScaleCalibration::MmPerPixel { mm_per_px: 0.5 },
        );
        tracker2.import_archive(restored).unwrap();

        let recheck = tracker2.step(
            &[
                obs(240.0, 180.0, 0.02, vec![], chestnut_a),
                obs(50.0, 200.0, 0.05, vec![], chestnut_b),
            ],
            1.0,
        );
        assert_eq!(recheck.objects.len(), 2);
        let obj1 = recheck.objects.iter().find(|o| o.id == 1).unwrap();
        let obj2 = recheck.objects.iter().find(|o| o.id == 2).unwrap();
        // #1 确认为之前的板栗，并直接继承 Bad 终态锁存！
        assert!(obj1.is_previous_instance);
        assert!(matches!(
            obj1.match_source,
            MatchSource::ReIdentified { .. }
        ));
        assert!(obj1.quality.is_bad_locked());
        // #2 确认为新板栗
        assert!(!obj2.is_previous_instance);
        assert!(matches!(obj2.match_source, MatchSource::NewInstance));
    }

    #[test]
    fn import_sanitizes_limits_and_calibration_resets_mm_samples() {
        let mut tracker = InspectionTracker::new(
            LatchPolicy::default(),
            PhysicalPrior::default(),
            ScaleCalibration::MmPerPixel { mm_per_px: 0.5 },
        );
        let obs = |diam_px: f32| DetectionObservation {
            bbox: BBox {
                x1: 0.0,
                y1: 0.0,
                x2: diam_px,
                y2: diam_px,
            },
            ellipse: ContourEllipse {
                cx: diam_px * 0.5,
                cy: diam_px * 0.5,
                major_px: diam_px,
                minor_px: diam_px,
                angle_rad: 0.0,
                area_px2: diam_px * diam_px * 0.785,
                solidity: 1.0,
            },
            det_score: 0.9,
            bad_prob: 0.05,
            good_type_probs: vec![("大果".into(), 0.9)],
            bad_type_probs: Vec::new(),
            embedding: vec![1.0, 0.0, 0.0, 0.0],
            patch_anomaly: 0.0,
            jepa_latent: Vec::new(),
        };
        let _ = tracker.step(&[obs(60.0)], 1.0); // 30 mm
        assert!((tracker.records()[0].geometry.robust_diameter_mm().unwrap() - 30.0).abs() < 1e-3);

        // 切换为像素模式后历史毫米样本被清空。
        tracker.set_calibration(ScaleCalibration::PixelsOnly);
        assert!(tracker.records()[0].geometry.robust_diameter_mm().is_none());

        // 导出归档后构造超限模板、超限几何样本与重复 ID，导入应自动裁剪并去重。
        let mut archive = tracker.export_archive();
        let mut rec = archive.records[0].clone();
        rec.gallery.templates = vec![vec![0.1; 500]; 20];
        rec.geometry.major_px_samples = vec![50.0; 200];
        rec.geometry.major_px_samples.push(f32::NAN);
        archive.records = vec![rec.clone(), rec];
        archive.next_id = u64::MAX;
        tracker.import_archive(archive).unwrap();
        assert_eq!(tracker.records().len(), 1);
        assert_eq!(
            tracker.records()[0].gallery.templates.len(),
            MAX_GALLERY_VIEWS
        );
        assert_eq!(
            tracker.records()[0].gallery.templates[0].len(),
            MAX_EMBEDDING_DIM
        );
        assert!(tracker.records()[0].geometry.major_px_samples.len() <= 64);
        // u64::MAX 步进不溢出 panic。
        let _ = tracker.step(&[obs(60.0)], 1.0);
    }
}
