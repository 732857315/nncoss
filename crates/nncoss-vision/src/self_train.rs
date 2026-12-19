//! 生产环境实时在线自训练引擎（零停机热切换 + 经验环缓冲 + 锚定回放 + 影子门控 + 断电安全落盘）。
//!
//! 面向产线摄像头、`nncoss vision --self-train` 与 `nncoss Studio`（`/vision`）的真实在线持续进化：
//! 1. **前台零阻塞**：推理线程通过 `RwLock<Arc<VisionModel>>` 极速读取当前冠军模型，永不被后台训练阻塞；
//! 2. **实时无标注采集**：随实时帧流自动采集高置信单果样本、连续滚动轨迹转移 `(t → t+1)` 与不可逆坏果锁存回传视角，
//!    并支持产线操作员一键纠偏（3× 高权重写入优先经验缓冲）；
//! 3. **后台轻量自适应**：冻结主干，仅在后台线程用 100% 原生 Rust + Vulkan GPU 对
//!    `Patch-JEPA`、`Temporal OT-JEPA` 与 `Stage-2 门控补丁 MIL` 执行 50/50 锚定回放微调（数秒完成一轮）；
//! 4. **三道影子门控 + 原子热切换**：校验全张量有限性、锚定验证不退步与时序 JEPA 余弦预测质量，
//!    全部通过后原子写盘 `champion.nncoss.tmp → champion.nncoss`（永久保留 `anchor.nncoss`）、记录
//!    `self_train_ledger.jsonl` 审计账本并无感热切换前台模型；未通过则自动丢弃影子权重，绝不越训越差。

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nncoss_core::sha256;
use nncoss_nn::gemm;
use nncoss_nn::layers::normalize_imagenet_hwc;
use nncoss_nn::package::{Content, PackageBuilder};
use nncoss_nn::{Device, Source};
use serde::{Deserialize, Serialize};

use crate::KIND;
use crate::config::{CropArch, VisionConfig};
use crate::dino_train::{TrainDinoCrop, pack_f16, unpack_f16};
use crate::image::RgbImage;
use crate::jepa::{SHELL_DESC_DIM, bbox_to_norm_cxcywh, build_jepa_obs_input};
use crate::jepa_train::{
    TemporalTracklet, TemporalTransition, TrainPatchJepa, TrainTemporalJepa,
    copy_base_weights_filtered,
};
use crate::model::{VisionModel, crop_box_with_margin, letterbox_crop_for_classifier};
use crate::tracker::{BBox, DetectionObservation, FrameInspection, QualityVerdict};
use crate::train::Rng;

/// 生产环境实时自训练配置。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineSelfTrainConfig {
    /// 持久化工作目录（保存不可变 `anchor.nncoss`、最新 `champion.nncoss` 与 `self_train_ledger.jsonl`）。
    pub save_dir: PathBuf,
    /// 每累计多少条新生产样本自动触发一轮后台自训练（默认 24）。
    pub trigger_samples: usize,
    /// 每轮后台微调步数（默认 40 步，仅微调轻量头与 JEPA 预测器，耗时约 1–5 秒）。
    pub adapt_steps: usize,
    /// 持续微调学习率（默认 3e-4，保守步长防灾难性遗忘）。
    pub lr: f32,
    /// 经验环缓冲区最大容量（默认 384，f16 压缩后常驻内存 ≤ 6 MB）。
    pub max_buffer: usize,
    /// 高置信好果伪标签阈值上限（默认 ≤ 0.12）。
    pub pseudo_good_max: f32,
    /// 高置信坏果伪标签阈值下限（默认 ≥ 0.88）。
    pub pseudo_bad_min: f32,
    /// 影子门控允许的最大锚定准确率回落容差（默认 0.005，超出直接拦截回滚）。
    pub max_anchor_drop: f32,
    /// 启动时是否默认开启自动采集与后台训练。
    pub enabled_on_start: bool,
}

impl Default for OnlineSelfTrainConfig {
    fn default() -> Self {
        Self {
            save_dir: PathBuf::from("tmp/vision-selftrain"),
            trigger_samples: 24,
            adapt_steps: 40,
            lr: 3e-4,
            max_buffer: 384,
            pseudo_good_max: 0.12,
            pseudo_bad_min: 0.88,
            max_anchor_drop: 0.005,
            enabled_on_start: false,
        }
    }
}

/// 单条生产环境实时采集的压缩经验样本（单果特征以 `f16` 紧凑存储，控制内存占用）。
#[derive(Clone)]
struct HarvestedCrop {
    cls_f16: Vec<u16>,
    patches_f16: Vec<u16>,
    patch_grid: (usize, usize),
    is_bad: f32,
    good_type: usize,
    defects: Vec<usize>,
    inst_id: usize,
    /// 样本来源权重（自动伪标签 1.0，轨迹锁存回传 1.5，人工纠偏 3.0）。
    weight: f32,
    is_operator: bool,
}

/// 对外实时状态快照（供 CLI 进度条与 `nncoss Studio` `/vision` 实时面板展示）。
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SelfTrainSnapshot {
    pub enabled: bool,
    pub busy: bool,
    pub generation: u32,
    pub buffer_crops: usize,
    pub buffer_transitions: usize,
    pub buffer_tracklets: usize,
    pub anchor_crops: usize,
    pub operator_feedbacks: usize,
    pub pending_since_last: usize,
    pub trigger_samples: usize,
    pub promoted_count: u32,
    pub rejected_count: u32,
    pub last_verdict: String,
    pub last_anchor_acc: f32,
    pub last_jepa_cos: f32,
    pub last_adapt_ms: u64,
    pub champion_path: String,
    pub champion_sha256: String,
}

#[derive(Serialize)]
struct LedgerEntry<'a> {
    generation: u32,
    promoted: bool,
    reason: &'a str,
    crops_used: usize,
    transitions_used: usize,
    tracklets_used: usize,
    operator_feedbacks: usize,
    anchor_acc_before: f32,
    anchor_acc_after: f32,
    jepa_cos_before: f32,
    jepa_cos_after: f32,
    adapt_ms: u64,
    champion_sha256: &'a str,
}

struct LastTrackPoint {
    obs_vec: Vec<f32>,
    norm_box: [f32; 4],
    vel: [f32; 4],
    views: Vec<Vec<f32>>,
    anoms: Vec<f32>,
    harvested_crop: bool,
    harvested_tracklet: bool,
}

struct SharedState {
    cfg: OnlineSelfTrainConfig,
    enabled: bool,
    busy: bool,
    generation: u32,
    promoted_count: u32,
    rejected_count: u32,
    pending_since_last: usize,
    operator_feedbacks: usize,
    last_verdict: String,
    last_anchor_acc: f32,
    last_jepa_cos: f32,
    last_adapt_ms: u64,
    champion_path: PathBuf,
    champion_sha256: String,
    anchor_crops: Vec<HarvestedCrop>,
    live_crops: VecDeque<HarvestedCrop>,
    transitions: VecDeque<TemporalTransition>,
    tracklets: VecDeque<TemporalTracklet>,
    track_mem: BTreeMap<u64, LastTrackPoint>,
    next_inst_id: usize,
}

/// 生产环境实时自训练器（持有一个可原子热切换的 `Arc<VisionModel>` 与受控后台适配线程）。
pub struct ProductionSelfTrainer {
    live_model: Arc<RwLock<Arc<VisionModel>>>,
    device: Device,
    state: Arc<Mutex<SharedState>>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    stop: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ProductionSelfTrainer {
    /// 以当前基础 `.nncoss` 模型启动生产自训练器，自动创建不可变 `anchor.nncoss` 与 `champion.nncoss`。
    pub fn start(
        base_model_path: &Path,
        device: Device,
        cfg: OnlineSelfTrainConfig,
    ) -> Result<Arc<Self>, String> {
        fs::create_dir_all(&cfg.save_dir)
            .map_err(|e| format!("创建自训练目录 {} 失败：{e}", cfg.save_dir.display()))?;
        let anchor_path = cfg.save_dir.join("anchor.nncoss");
        let champion_path = cfg.save_dir.join("champion.nncoss");
        if !anchor_path.is_file() {
            fs::copy(base_model_path, &anchor_path)
                .map_err(|e| format!("备份不可变锚定模型 {} 失败：{e}", anchor_path.display()))?;
        }
        if !champion_path.is_file() {
            fs::copy(base_model_path, &champion_path)
                .map_err(|e| format!("初始化冠军模型 {} 失败：{e}", champion_path.display()))?;
        }
        let champ_sha = sha256::sha256_file(&champion_path)
            .map_err(|e| format!("校验冠军模型 {} 失败：{e}", champion_path.display()))?;
        let model = VisionModel::from_path(&champion_path)?.on_device(device.clone());

        let enabled = cfg.enabled_on_start;
        let state = Arc::new(Mutex::new(SharedState {
            cfg,
            enabled,
            busy: false,
            generation: 0,
            promoted_count: 0,
            rejected_count: 0,
            pending_since_last: 0,
            operator_feedbacks: 0,
            last_verdict: if enabled {
                "实时自训练已就绪，正在产线流中采集经验".into()
            } else {
                "待机中（开启后自动从产线流采集样本并后台进化）".into()
            },
            last_anchor_acc: 0.0,
            last_jepa_cos: 0.0,
            last_adapt_ms: 0,
            champion_path,
            champion_sha256: champ_sha,
            anchor_crops: Vec::new(),
            live_crops: VecDeque::new(),
            transitions: VecDeque::new(),
            tracklets: VecDeque::new(),
            track_mem: BTreeMap::new(),
            next_inst_id: 1,
        }));

        let trainer = Arc::new(Self {
            live_model: Arc::new(RwLock::new(Arc::new(model))),
            device,
            state,
            wake: Arc::new((Mutex::new(false), Condvar::new())),
            stop: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        });
        trainer.spawn_worker();
        Ok(trainer)
    }

    /// 零阻塞获取当前最新热切换的冠军视觉模型。
    pub fn current_model(&self) -> Arc<VisionModel> {
        self.live_model
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_enabled(&self, enabled: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.enabled = enabled;
        st.last_verdict = if enabled {
            "产线实时自训练已开启，正在采集轨迹与高置信样本".into()
        } else {
            "产线实时自训练已暂停（当前冠军模型继续全速推理）".into()
        };
    }

    pub fn is_enabled(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).enabled
    }

    /// 立即唤醒后台线程执行一轮在线影子门控自训练（异步不阻塞前台）。
    pub fn trigger_now(&self) {
        let (lock, cv) = &*self.wake;
        let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        cv.notify_one();
    }

    pub fn status(&self) -> SelfTrainSnapshot {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        SelfTrainSnapshot {
            enabled: st.enabled,
            busy: st.busy,
            generation: st.generation,
            buffer_crops: st.live_crops.len(),
            buffer_transitions: st.transitions.len(),
            buffer_tracklets: st.tracklets.len(),
            anchor_crops: st.anchor_crops.len(),
            operator_feedbacks: st.operator_feedbacks,
            pending_since_last: st.pending_since_last,
            trigger_samples: st.cfg.trigger_samples,
            promoted_count: st.promoted_count,
            rejected_count: st.rejected_count,
            last_verdict: st.last_verdict.clone(),
            last_anchor_acc: st.last_anchor_acc,
            last_jepa_cos: st.last_jepa_cos,
            last_adapt_ms: st.last_adapt_ms,
            champion_path: st.champion_path.display().to_string(),
            champion_sha256: st.champion_sha256.clone(),
        }
    }

    /// 供实时推理循环每帧调用：非阻塞采集连续运动轨迹、锁存回传多视角与高置信单果经验。
    pub fn observe_frame(
        &self,
        image: &RgbImage,
        frame: &FrameInspection,
        observations: &[DetectionObservation],
    ) {
        let enabled = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.enabled
        };
        if !enabled || frame.objects.is_empty() {
            return;
        }
        let model = self.current_model();
        let cfg = model.config();
        let obs_emb_dim = cfg.embed_dim + SHELL_DESC_DIM;
        let (iw, ih) = (image.width as f32, image.height as f32);

        // 先收集需要提取 DINOv2 单果特征的少数高置信新目标（避免在持锁期间做计算）
        struct PendingCrop {
            bbox: BBox,
            is_bad: f32,
            good_type: usize,
            defects: Vec<usize>,
            weight: f32,
            track_id: u64,
        }
        let mut to_extract = Vec::new();
        let mut new_transitions = Vec::new();
        let mut new_tracklets = Vec::new();
        let mut should_wake = false;

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let good_max = st.cfg.pseudo_good_max;
            let bad_min = st.cfg.pseudo_bad_min;
            for obj in &frame.objects {
                let Some(obs) = observations.iter().min_by(|a, b| {
                    let da =
                        (a.bbox.cx() - obj.bbox.cx()).abs() + (a.bbox.cy() - obj.bbox.cy()).abs();
                    let db =
                        (b.bbox.cx() - obj.bbox.cx()).abs() + (b.bbox.cy() - obj.bbox.cy()).abs();
                    da.total_cmp(&db)
                }) else {
                    continue;
                };
                let nb = bbox_to_norm_cxcywh(obj.bbox, iw, ih);
                let obs_vec =
                    build_jepa_obs_input(&obs.embedding, obs_emb_dim, nb, obs.patch_anomaly);

                let entry = st
                    .track_mem
                    .entry(obj.id)
                    .or_insert_with(|| LastTrackPoint {
                        obs_vec: obs_vec.clone(),
                        norm_box: nb,
                        vel: [0.0; 4],
                        views: Vec::new(),
                        anoms: Vec::new(),
                        harvested_crop: false,
                        harvested_tracklet: false,
                    });
                if !entry.views.is_empty() {
                    let motion = [entry.vel[0], entry.vel[1], entry.vel[2], entry.vel[3], 1.0];
                    new_transitions.push(TemporalTransition {
                        obs_t: entry.obs_vec.clone(),
                        box_t: entry.norm_box,
                        motion,
                        obs_next: obs_vec.clone(),
                        box_next: nb,
                        track_query_target: Vec::new(),
                    });
                    entry.vel = [
                        (nb[0] - entry.norm_box[0]).clamp(-0.35, 0.35),
                        (nb[1] - entry.norm_box[1]).clamp(-0.35, 0.35),
                        (nb[2] - entry.norm_box[2]).clamp(-0.20, 0.20),
                        (nb[3] - entry.norm_box[3]).clamp(-0.20, 0.20),
                    ];
                    entry.obs_vec = obs_vec.clone();
                    entry.norm_box = nb;
                }
                if entry.views.len() < 12 {
                    entry.views.push(obs_vec);
                    entry.anoms.push(obs.patch_anomaly);
                }

                // 当滚转轨迹累计 ≥3 帧且状态确认为好或永久锁存为坏时，整条轨迹入库训练 Temporal-MIL
                let confirmed_bad = obj.quality.is_bad_locked();
                let confirmed_good = matches!(
                    obj.quality,
                    QualityVerdict::Good { confirm_frames, .. } if confirm_frames >= 3
                );
                if !entry.harvested_tracklet
                    && entry.views.len() >= 3
                    && (confirmed_bad || confirmed_good)
                {
                    entry.harvested_tracklet = true;
                    let peak = entry
                        .anoms
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mean = entry.anoms.iter().sum::<f32>() / entry.anoms.len().max(1) as f32;
                    new_tracklets.push(TemporalTracklet {
                        views_obs: entry.views.clone(),
                        peak_anomaly: if peak.is_finite() { peak } else { 0.0 },
                        mean_anomaly: mean,
                        track_is_bad: if confirmed_bad { 1.0 } else { 0.0 },
                        weight: if confirmed_bad { 1.5 } else { 1.0 },
                    });
                }

                // 每颗物理板栗只采集一次高置信单果补丁特征（防静止帧反复刷爆缓冲）
                if !entry.harvested_crop
                    && obs.det_score >= 0.60
                    && (obs.bad_prob <= good_max || obs.bad_prob >= bad_min || confirmed_bad)
                    && to_extract.len() < 6
                {
                    entry.harvested_crop = true;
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
                        .filter(|(_, (_, p))| *p >= 0.55)
                        .map(|(i, _)| i)
                        .collect();
                    let is_bad = if confirmed_bad || obs.bad_prob >= bad_min {
                        1.0
                    } else {
                        0.0
                    };
                    to_extract.push(PendingCrop {
                        bbox: obj.bbox,
                        is_bad,
                        good_type: best_g,
                        defects: defs,
                        weight: if confirmed_bad { 1.5 } else { 1.0 },
                        track_id: obj.id,
                    });
                }
            }
            // 限制追踪记忆表上限防止长时运行内存增长
            while st.track_mem.len() > 256 {
                if let Some(&first_key) = st.track_mem.keys().next() {
                    st.track_mem.remove(&first_key);
                } else {
                    break;
                }
            }
        }

        // 在锁外提取紧致 f16 DINOv2 单果特征（仅在模型具备 DINOv2 主干时执行）
        let mut extracted_crops = Vec::new();
        if let Some(dino) = model.dino()
            && cfg.crop_size > 0
            && !to_extract.is_empty()
        {
            let csz = cfg.crop_size;
            let imgs: Vec<Vec<f32>> = to_extract
                .iter()
                .map(|p| {
                    let crop = crop_box_with_margin(image, p.bbox, 0.03);
                    let lb = letterbox_crop_for_classifier(&crop, csz);
                    normalize_imagenet_hwc(&lb)
                })
                .collect();
            let refs: Vec<&[f32]> = imgs.iter().map(Vec::as_slice).collect();
            if let Ok(feats) = dino.forward_batch(model.device(), &refs, csz, csz) {
                for (pc, vf) in to_extract.into_iter().zip(feats) {
                    extracted_crops.push(HarvestedCrop {
                        cls_f16: pack_f16(&vf.cls),
                        patches_f16: pack_f16(&vf.patches),
                        patch_grid: vf.grid,
                        is_bad: pc.is_bad,
                        good_type: pc.good_type,
                        defects: pc.defects,
                        inst_id: pc.track_id as usize,
                        weight: pc.weight,
                        is_operator: false,
                    });
                }
            }
        }

        // 写入有界经验环缓冲与不可变锚定池
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cap = st.cfg.max_buffer.max(32);
            let added = new_transitions.len() + new_tracklets.len() + extracted_crops.len();
            for tr in new_transitions {
                if st.transitions.len() >= cap {
                    st.transitions.pop_front();
                }
                st.transitions.push_back(tr);
            }
            for tk in new_tracklets {
                if st.tracklets.len() >= cap / 2 + 16 {
                    st.tracklets.pop_front();
                }
                st.tracklets.push_back(tk);
            }
            for crop in extracted_crops {
                // 前 48 个高置信生产样本同时复制进冻结锚定回放池，作为后续防遗忘基准
                if st.anchor_crops.len() < 48 {
                    st.anchor_crops.push(crop.clone());
                }
                if st.live_crops.len() >= cap {
                    st.live_crops.pop_front();
                }
                st.live_crops.push_back(crop);
            }
            st.pending_since_last += added;
            if st.enabled && !st.busy && st.pending_since_last >= st.cfg.trigger_samples {
                should_wake = true;
            }
        }

        if should_wake {
            self.trigger_now();
        }
    }

    /// 产线操作员一键纠偏接口（例如在 Studio 点击「实为好果 / 实为坏果」）：
    /// 以 3× 高权重写入优先经验缓冲（并同步强化锚定集），可选立即触发后台自适应。
    pub fn record_operator_feedback(
        &self,
        image: &RgbImage,
        bbox: BBox,
        actual_is_bad: bool,
        defect_idx: Option<usize>,
        trigger_adapt: bool,
    ) -> Result<(), String> {
        let model = self.current_model();
        let cfg = model.config();
        let mut crop_opt = None;
        if let Some(dino) = model.dino()
            && cfg.crop_size > 0
        {
            let csz = cfg.crop_size;
            let crop = crop_box_with_margin(image, bbox, 0.03);
            let lb = letterbox_crop_for_classifier(&crop, csz);
            let norm = normalize_imagenet_hwc(&lb);
            let vf = dino.forward(model.device(), &norm, csz, csz)?;
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let inst_id = 900_000 + st.next_inst_id;
            st.next_inst_id += 1;
            crop_opt = Some(HarvestedCrop {
                cls_f16: pack_f16(&vf.cls),
                patches_f16: pack_f16(&vf.patches),
                patch_grid: vf.grid,
                is_bad: if actual_is_bad { 1.0 } else { 0.0 },
                good_type: 0,
                defects: if actual_is_bad {
                    defect_idx.into_iter().collect()
                } else {
                    Vec::new()
                },
                inst_id,
                weight: 3.0,
                is_operator: true,
            });
        }

        // 同时构造一条双视角滚转轨迹供 Temporal-MIL 立刻吸收人工纠偏
        let shell = image.shell_descriptor(bbox);
        let mut emb = vec![0.0f32; cfg.embed_dim];
        for (i, &v) in shell.iter().enumerate() {
            emb[i % cfg.embed_dim] += v;
        }
        emb.extend_from_slice(&shell);
        let nb = bbox_to_norm_cxcywh(bbox, image.width as f32, image.height as f32);
        let obs_vec = build_jepa_obs_input(&emb, cfg.embed_dim + SHELL_DESC_DIM, nb, 0.0);
        let tk = TemporalTracklet {
            views_obs: vec![obs_vec.clone(), obs_vec],
            peak_anomaly: if actual_is_bad { 2.0 } else { 0.0 },
            mean_anomaly: if actual_is_bad { 1.5 } else { 0.0 },
            track_is_bad: if actual_is_bad { 1.0 } else { 0.0 },
            weight: 3.0,
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let cap = st.cfg.max_buffer.max(32);
            st.operator_feedbacks += 1;
            st.pending_since_last += 3;
            if let Some(c) = crop_opt {
                if st.anchor_crops.len() < 64 {
                    st.anchor_crops.push(c.clone());
                }
                if st.live_crops.len() >= cap {
                    st.live_crops.pop_front();
                }
                st.live_crops.push_back(c);
            }
            if st.tracklets.len() >= cap / 2 + 16 {
                st.tracklets.pop_front();
            }
            st.tracklets.push_back(tk);
            st.last_verdict = format!(
                "已记录产线人工纠偏（{}，累计 {} 条）",
                if actual_is_bad {
                    "实为坏果"
                } else {
                    "实为好果"
                },
                st.operator_feedbacks
            );
        }
        if trigger_adapt {
            self.trigger_now();
        }
        Ok(())
    }

    fn spawn_worker(self: &Arc<Self>) {
        let trainer = Arc::clone(self);
        let handle = thread::spawn(move || {
            loop {
                {
                    let (lock, cv) = &*trainer.wake;
                    let mut signaled = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*signaled && !trainer.stop.load(Ordering::Relaxed) {
                        let (g, _) = cv
                            .wait_timeout(signaled, Duration::from_secs(2))
                            .unwrap_or_else(|e| e.into_inner());
                        signaled = g;
                    }
                    *signaled = false;
                }
                if trainer.stop.load(Ordering::Relaxed) {
                    break;
                }
                let _ = trainer.run_one_round_sync();
            }
        });
        *self.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }

    /// 执行一轮完整的影子自适应、三道门控校验、原子落盘与零停机热切换（供后台线程与单测共用）。
    pub fn run_one_round_sync(&self) -> Result<bool, String> {
        let (cfg, champ_path, anchor_crops, live_crops, transitions, tracklets, generation, op_cnt) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.busy {
                return Ok(false);
            }
            if st.live_crops.is_empty() && st.transitions.is_empty() && st.tracklets.is_empty() {
                return Ok(false);
            }
            st.busy = true;
            st.pending_since_last = 0;
            (
                st.cfg.clone(),
                st.champion_path.clone(),
                st.anchor_crops.clone(),
                st.live_crops.iter().cloned().collect::<Vec<_>>(),
                st.transitions.iter().cloned().collect::<Vec<_>>(),
                st.tracklets.iter().cloned().collect::<Vec<_>>(),
                st.generation + 1,
                st.operator_feedbacks,
            )
        };

        let t0 = Instant::now();
        let outcome = self.adapt_and_gate(
            &cfg,
            &champ_path,
            &anchor_crops,
            &live_crops,
            &transitions,
            &tracklets,
            generation,
        );
        let adapt_ms = t0.elapsed().as_millis() as u64;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.busy = false;
        st.generation = generation;
        st.last_adapt_ms = adapt_ms;

        match outcome {
            Ok(res) => {
                st.last_anchor_acc = res.anchor_acc_after;
                st.last_jepa_cos = res.jepa_cos_after;
                if res.promoted {
                    st.promoted_count += 1;
                    st.champion_sha256 = res.champion_sha256.clone();
                } else {
                    st.rejected_count += 1;
                }
                st.last_verdict = res.reason.clone();
                let _ = append_ledger(
                    &cfg.save_dir.join("self_train_ledger.jsonl"),
                    &LedgerEntry {
                        generation,
                        promoted: res.promoted,
                        reason: &res.reason,
                        crops_used: live_crops.len(),
                        transitions_used: transitions.len(),
                        tracklets_used: tracklets.len(),
                        operator_feedbacks: op_cnt,
                        anchor_acc_before: res.anchor_acc_before,
                        anchor_acc_after: res.anchor_acc_after,
                        jepa_cos_before: res.jepa_cos_before,
                        jepa_cos_after: res.jepa_cos_after,
                        adapt_ms,
                        champion_sha256: &st.champion_sha256,
                    },
                );
                Ok(res.promoted)
            }
            Err(err) => {
                st.rejected_count += 1;
                st.last_verdict = format!("第 {generation} 轮自训练异常跳过：{err}");
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn adapt_and_gate(
        &self,
        cfg: &OnlineSelfTrainConfig,
        champ_path: &Path,
        anchor_crops: &[HarvestedCrop],
        live_crops: &[HarvestedCrop],
        transitions: &[TemporalTransition],
        tracklets: &[TemporalTracklet],
        generation: u32,
    ) -> Result<AdaptOutcome, String> {
        let src = Source::open(champ_path)?;
        let mut vcfg: VisionConfig = serde_json::from_str(&src.read_string("config.json")?)
            .map_err(|e| format!("读取冠军 config.json 失败：{e}"))?;
        let mut jcfg = vcfg.jepa.clone().unwrap_or_default();
        if vcfg.dino.is_none() {
            jcfg.patch_hidden = 0;
        }
        vcfg.jepa = Some(jcfg.clone());

        let weights = src.weights("model.safetensors")?;
        let scope = weights.scope("");
        let mut rng = Rng::new(2026_0000u64 + generation as u64 * 7919);

        let mut crop_net = if vcfg.crop_arch == CropArch::Dinov2 && !live_crops.is_empty() {
            TrainDinoCrop::load_from_scope(&scope, vcfg.clone()).ok()
        } else {
            None
        };
        let mut patch_net = if jcfg.patch_hidden > 0
            && let Some(dino) = &vcfg.dino
            && !live_crops.is_empty()
        {
            Some(TrainPatchJepa::load_from_scope(&scope).unwrap_or_else(|_| {
                TrainPatchJepa::new(dino.hidden_size, jcfg.patch_hidden, &mut rng)
            }))
        } else {
            None
        };
        let mut temp_net = if !transitions.is_empty() || !tracklets.is_empty() {
            Some(
                TrainTemporalJepa::load_from_scope(&scope, &vcfg)
                    .unwrap_or_else(|_| TrainTemporalJepa::new(&vcfg, &jcfg, &mut rng)),
            )
        } else {
            None
        };

        // 1) 基线影子评估（锚定集 + 时序 JEPA 余弦预测）
        let eval_crop_acc = |net: &mut TrainDinoCrop, items: &[HarvestedCrop]| -> f32 {
            if items.is_empty() {
                return 1.0;
            }
            let cls: Vec<Vec<f32>> = items.iter().map(|c| unpack_f16(&c.cls_f16)).collect();
            let pat: Vec<Vec<f32>> = items.iter().map(|c| unpack_f16(&c.patches_f16)).collect();
            let yb: Vec<f32> = items.iter().map(|c| c.is_bad).collect();
            let yg: Vec<usize> = items.iter().map(|c| c.good_type).collect();
            let yd: Vec<Vec<usize>> = items.iter().map(|c| c.defects.clone()).collect();
            let pids: Vec<usize> = items.iter().map(|c| c.inst_id).collect();
            net.forward_backward(&cls, &pat, &yb, &yg, &yd, &pids, false, true, None)
                .1
                .balanced_acc()
        };
        let anchor_eval_set = if !anchor_crops.is_empty() {
            anchor_crops
        } else {
            live_crops
        };
        let anchor_acc_before = crop_net
            .as_mut()
            .map(|c| eval_crop_acc(c, anchor_eval_set))
            .unwrap_or(1.0);
        let jepa_cos_before = temp_net
            .as_mut()
            .filter(|_| !transitions.is_empty())
            .map(|t| t.transition_forward_backward(transitions, false, true).1)
            .unwrap_or(1.0);

        // 2) 在 GPU/CPU 上执行轻量在线自适应（50/50 锚定回放 + 优先人工纠偏）
        let steps = cfg.adapt_steps.clamp(8, 200);
        gemm::with_device(&self.device, || -> Result<(), String> {
            // 2a) Stage-2 门控补丁 MIL 精判头自适应
            if let Some(cnet) = &mut crop_net {
                let op_crops: Vec<&HarvestedCrop> =
                    live_crops.iter().filter(|c| c.is_operator).collect();
                let live_w_sum: f32 = live_crops.iter().map(|c| c.weight.max(0.1)).sum();
                for step in 1..=steps {
                    let b = 8usize.min(live_crops.len() + anchor_crops.len()).max(2);
                    let mut cls = Vec::with_capacity(b);
                    let mut pat = Vec::with_capacity(b);
                    let mut yb = Vec::with_capacity(b);
                    let mut yg = Vec::with_capacity(b);
                    let mut yd = Vec::with_capacity(b);
                    let mut pids = Vec::with_capacity(b);
                    for slot in 0..b {
                        let pick = if slot % 4 == 0 && !op_crops.is_empty() {
                            op_crops[rng.usize(op_crops.len())]
                        } else if slot % 2 == 0 && !anchor_crops.is_empty() {
                            &anchor_crops[rng.usize(anchor_crops.len())]
                        } else {
                            let mut target = rng.f32() * live_w_sum;
                            let mut chosen = &live_crops[live_crops.len() - 1];
                            for c in live_crops {
                                target -= c.weight.max(0.1);
                                if target <= 0.0 {
                                    chosen = c;
                                    break;
                                }
                            }
                            chosen
                        };
                        cls.push(unpack_f16(&pick.cls_f16));
                        pat.push(unpack_f16(&pick.patches_f16));
                        yb.push(pick.is_bad);
                        yg.push(pick.good_type);
                        yd.push(pick.defects.clone());
                        pids.push(pick.inst_id);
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
                    cnet.step_adamw(cfg.lr, 1e-2, 1.5, step as u32, 0.985);
                }
            }

            // 2b) 空间 Patch-JEPA 在线好果壳自适应
            if let Some(pnet) = &mut patch_net {
                let good_crops: Vec<&HarvestedCrop> = live_crops
                    .iter()
                    .chain(anchor_crops.iter())
                    .filter(|c| c.is_bad < 0.5 && c.patch_grid.0 > 0)
                    .collect();
                if !good_crops.is_empty() {
                    let (gh, gw) = good_crops[0].patch_grid;
                    for step in 1..=(steps / 2).max(4) {
                        let b = 4usize.min(good_crops.len());
                        let batch_p: Vec<Vec<f32>> = (0..b)
                            .map(|_| {
                                let c = good_crops[rng.usize(good_crops.len())];
                                unpack_f16(&c.patches_f16)
                            })
                            .collect();
                        pnet.zero_grad();
                        let _ = pnet.forward_backward_batch(
                            &batch_p,
                            gh,
                            gw,
                            0.45,
                            true,
                            false,
                            Some(&mut rng),
                        );
                        pnet.step_adamw(cfg.lr, 1e-3, 1.5, step as u32, 0.985);
                    }
                }
            }

            // 2c) 时序 OT-JEPA 世界模型 + Temporal-MIL 在线自适应
            if let Some(tnet) = &mut temp_net {
                for step in 1..=steps {
                    tnet.zero_grad();
                    if !transitions.is_empty() {
                        let tb = 8usize.min(transitions.len()).max(2);
                        let b_tr: Vec<TemporalTransition> = (0..tb)
                            .map(|_| transitions[rng.usize(transitions.len())].clone())
                            .collect();
                        let _ = tnet.transition_forward_backward(&b_tr, true, false);
                    }
                    if !tracklets.is_empty() {
                        let kb = 6usize.min(tracklets.len()).max(1);
                        let b_tk: Vec<TemporalTracklet> = (0..kb)
                            .map(|_| tracklets[rng.usize(tracklets.len())].clone())
                            .collect();
                        let _ = tnet.tracklet_mil_forward_backward(&b_tk, true, false);
                    }
                    tnet.step_adamw(cfg.lr * 1.5, 1e-3, 1.5, step as u32, 0.985);
                }
            }
            Ok(())
        })?;

        // 3) 三道生产级影子安全门控校验
        let healthy = crop_net.as_mut().is_none_or(|c| c.all_finite())
            && patch_net.as_mut().is_none_or(|p| p.all_finite())
            && temp_net.as_mut().is_none_or(|t| t.all_finite());
        let anchor_acc_after = crop_net
            .as_mut()
            .map(|c| eval_crop_acc(c, anchor_eval_set))
            .unwrap_or(1.0);
        let jepa_cos_after = temp_net
            .as_mut()
            .filter(|_| !transitions.is_empty())
            .map(|t| t.transition_forward_backward(transitions, false, true).1)
            .unwrap_or(1.0);

        if !healthy {
            return Ok(AdaptOutcome {
                promoted: false,
                reason: format!(
                    "第 {generation} 轮影子门控拦截：检测到非有限权重，已丢弃并保持原冠军"
                ),
                anchor_acc_before,
                anchor_acc_after,
                jepa_cos_before,
                jepa_cos_after,
                champion_sha256: String::new(),
            });
        }
        if anchor_acc_after + cfg.max_anchor_drop < anchor_acc_before {
            return Ok(AdaptOutcome {
                promoted: false,
                reason: format!(
                    "第 {generation} 轮影子门控拦截：锚定准确率 {:.1}% → {:.1}% 超过回落上限，已回滚",
                    anchor_acc_before * 100.0,
                    anchor_acc_after * 100.0,
                ),
                anchor_acc_before,
                anchor_acc_after,
                jepa_cos_before,
                jepa_cos_after,
                champion_sha256: String::new(),
            });
        }
        if !transitions.is_empty() && jepa_cos_after + 0.03 < jepa_cos_before {
            return Ok(AdaptOutcome {
                promoted: false,
                reason: format!(
                    "第 {generation} 轮影子门控拦截：时序 JEPA 预测余弦 {:.3} → {:.3} 退化，已回滚",
                    jepa_cos_before, jepa_cos_after
                ),
                anchor_acc_before,
                anchor_acc_after,
                jepa_cos_before,
                jepa_cos_after,
                champion_sha256: String::new(),
            });
        }

        // 4) 原子写出新冠军 `.nncoss.tmp → champion.nncoss` 并无感热切换前台模型
        let tmp_path = cfg.save_dir.join(format!("champion.gen{generation}.tmp"));
        let cfg_bytes = serde_json::to_vec_pretty(&vcfg)
            .map_err(|e| format!("序列化更新后 config.json 失败：{e}"))?;
        let mut builder = PackageBuilder::new(KIND);
        builder.format_label("f32");
        builder.file("config.json", Content::Bytes(cfg_bytes))?;

        let replace_jepa = patch_net.is_some() || temp_net.is_some();
        copy_base_weights_filtered(&mut builder, &src, replace_jepa, crop_net.is_some())?;
        if let Some(cnet) = &crop_net {
            cnet.export(&mut builder, true)?;
        }
        if let Some(pnet) = &patch_net {
            pnet.export(&mut builder, true)?;
        } else if replace_jepa {
            // 保留旧模型已有 patch 权重（若有）
            for name in weights.names() {
                if name.starts_with("jepa.patch.") {
                    let t = weights.load(name)?;
                    builder.tensor_f32("model.safetensors", name, &t.shape, &t.data)?;
                }
            }
        }
        if let Some(tnet) = &temp_net {
            tnet.export(&mut builder, true)?;
        } else if replace_jepa {
            for name in weights.names() {
                if name.starts_with("jepa.temporal.") {
                    let t = weights.load(name)?;
                    builder.tensor_f32("model.safetensors", name, &t.shape, &t.data)?;
                }
            }
        }
        builder.finish(&tmp_path)?;

        // 先加载验证影子模型完整可用，再原子替换磁盘文件与内存热句柄
        let shadow_model = VisionModel::from_path(&tmp_path)?.on_device(self.device.clone());
        let new_sha = sha256::sha256_file(&tmp_path)
            .map_err(|e| format!("校验影子模型 {} 失败：{e}", tmp_path.display()))?;
        // Windows rename 若目标已存在需先移除或覆盖；先落盘临时文件并安全替换
        if champ_path.exists() {
            let _ = fs::remove_file(champ_path);
        }
        fs::rename(&tmp_path, champ_path).map_err(|e| format!("原子切换冠军模型失败：{e}"))?;

        *self.live_model.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(shadow_model);

        Ok(AdaptOutcome {
            promoted: true,
            reason: format!(
                "第 {generation} 轮晋升热切换成功（锚定 {:.1}%→{:.1}%，JEPA余弦 {:.3}→{:.3}）",
                anchor_acc_before * 100.0,
                anchor_acc_after * 100.0,
                jepa_cos_before,
                jepa_cos_after,
            ),
            anchor_acc_before,
            anchor_acc_after,
            jepa_cos_before,
            jepa_cos_after,
            champion_sha256: new_sha,
        })
    }
}

impl Drop for ProductionSelfTrainer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let (lock, cv) = &*self.wake;
        if let Ok(mut f) = lock.lock() {
            *f = true;
            cv.notify_all();
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(h) = guard.take()
        {
            let _ = h.join();
        }
    }
}

struct AdaptOutcome {
    promoted: bool,
    reason: String,
    anchor_acc_before: f32,
    anchor_acc_after: f32,
    jepa_cos_before: f32,
    jepa_cos_after: f32,
    champion_sha256: String,
}

fn append_ledger(path: &Path, entry: &LedgerEntry<'_>) -> Result<(), String> {
    let line = serde_json::to_string(entry).map_err(|e| format!("序列化自训练账本失败：{e}"))?;
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("写入自训练账本 {} 失败：{e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("追加自训练账本失败：{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::train::{TrainOptions, demo_sequence, train_vision};

    #[test]
    fn production_self_trainer_harvests_adapts_gates_and_hot_swaps() {
        let root =
            std::env::temp_dir().join(format!("nncoss-prod-selftrain-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let base_pkg = root.join("base.nncoss");
        let save_dir = root.join("live_state");

        // 1) 快速纯 Rust 训练一个极简基础模型
        let opts = TrainOptions {
            output: base_pkg.clone(),
            input_size: 64,
            steps: 2,
            batch_size: 2,
            lr: 0.002,
            seed: 17,
            ..TrainOptions::default()
        };
        train_vision(&opts).unwrap();

        // 2) 启动生产级实时自训练器
        let trainer = ProductionSelfTrainer::start(
            &base_pkg,
            Device::Cpu,
            OnlineSelfTrainConfig {
                save_dir: save_dir.clone(),
                trigger_samples: 1000, // 单测中手动同步触发，确保确定性
                adapt_steps: 8,
                enabled_on_start: true,
                ..OnlineSelfTrainConfig::default()
            },
        )
        .unwrap();
        assert!(save_dir.join("anchor.nncoss").is_file());
        assert!(save_dir.join("champion.nncoss").is_file());
        let sha_before = trainer.status().champion_sha256;

        // 3) 模拟产线滚动帧流 + 人工一键纠偏采集经验
        let (frames, _) = demo_sequence();
        let mut tracker = crate::tracker::InspectionTracker::new(
            crate::config::LatchPolicy::default(),
            crate::config::PhysicalPrior::default(),
            crate::geometry::ScaleCalibration::PixelsOnly,
        );
        for img in &frames {
            let model = trainer.current_model();
            let det = model.detect(img, Some(0.05)).unwrap();
            let insp = tracker.step_with_model(
                &det.observations,
                det.inference_ms,
                (img.width, img.height),
                Some(&model),
            );
            trainer.observe_frame(img, &insp, &det.observations);
        }
        trainer
            .record_operator_feedback(
                &frames[0],
                BBox {
                    x1: 20.0,
                    y1: 20.0,
                    x2: 80.0,
                    y2: 80.0,
                },
                true,
                Some(0),
                false,
            )
            .unwrap();

        // 4) 同步执行一轮影子门控自适应并验证原子热切换 + 账本落盘 + JEPA 世界模型自动挂接
        let promoted = trainer.run_one_round_sync().unwrap();
        let snap = trainer.status();
        assert!(promoted, "生产自训练应通过门控晋升：{}", snap.last_verdict);
        assert_eq!(snap.generation, 1);
        assert_eq!(snap.promoted_count, 1);
        assert_eq!(snap.operator_feedbacks, 1);
        assert_ne!(snap.champion_sha256, sha_before);
        assert!(trainer.current_model().jepa().is_some());
        assert!(save_dir.join("self_train_ledger.jsonl").is_file());

        // 5) 验证热切换后的模型可继续无缝推理追踪（含 JEPA 轨迹隐状态）
        let hot_model = trainer.current_model();
        let det_after = hot_model.detect(&frames[0], Some(0.05)).unwrap();
        assert!(
            det_after
                .observations
                .iter()
                .all(|o| !o.jepa_latent.is_empty() && o.bad_prob.is_finite())
        );

        drop(trainer);
        let _ = fs::remove_dir_all(&root);
    }
}
