//! 视觉质检工作台后端与视图（纯 Rust + HTML5 + CSS3，零 JavaScript）：
//!
//! - 7 步可直达可视化演示时间轴（F1 入镜 → F3 好果 → F5 由好变坏永久锁存 → F6 翻面不回退 → F7 跨图 Re-ID）；
//! - 支持单图／多图批量上传质检（可选每张自动归档测跨图 Re-ID）、一键下载标注 PNG、
//!   持久身份档案 JSON 导出与导入（跨重启保留坏果锁存记忆）；
//! - 实时流启动前同步校验目录／HTTP MJPEG 连通性／系统 `ffmpeg`，无观看连接 8 秒后自动停流释放 GPU。

use std::fs;
use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use nncoss_nn::{Device, DeviceOptions};
use nncoss_vision::{
    ChestnutRecord, FrameInspection, InspectionArchive, InspectionTracker, MatchSource,
    OnlineSelfTrainConfig, ProductionSelfTrainer, QualityVerdict, RgbImage, ScaleCalibration,
    SelfTrainSnapshot, VisionModel, demo_sequence,
};

use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};
use crate::style::STYLE;

/// 无任何前端拉取 MJPEG 流超过此时长后，自动停止后台推理线程以释放 GPU/CPU。
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(8);

const STEP_LABELS: [(&str, &str); 7] = [
    ("F1", "入镜"),
    ("F2", "锁定"),
    ("F3", "好果"),
    ("F4", "露缺陷"),
    ("F5", "坏果锁存"),
    ("F6", "翻面不退"),
    ("F7", "跨图Re-ID"),
];

const STEP_NOTES: [&str; 7] = [
    "第 1/7 帧：两颗板栗首次入镜，进入初始观测（待确认）",
    "第 2/7 帧：连续运动轨迹锁定（IoU 关联），累计确认帧",
    "第 3/7 帧：大果 #2 与小果 #1 均确认为好果，估算三轴体积与理论重量",
    "第 4/7 帧：大果 #2 滚动露出虫眼与霉斑，触发坏果预警",
    "第 5/7 帧：大果 #2 触发「由好变坏·永久锁存」，小果 #1 仍保持好果",
    "第 6/7 帧：大果 #2 翻回完好面——严格遵守单调不变量，依然锁存为坏果绝不回退",
    "第 7/7 帧（跨图 Re-ID 复检）：归档轨迹后送入旋转复检图，命中历史大果 #2 并永久继承坏果锁存",
];

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn detect_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

struct VisionState {
    tracker: Option<InspectionTracker>,
    mm_per_px: f32,
    score_threshold: f32,
    score_threshold_customized: bool,
    /// 当前步进演示位置（0 表示未开始，1..=7 表示已完成第 N 步）。
    demo_step: usize,
    last_frame: Option<FrameInspection>,
    last_image: Option<RgbImage>,
    last_source: String,
    last_png: Vec<u8>,
    last_jpeg: Vec<u8>,
    frame_seq: u64,
    streaming: bool,
    stream_desc: String,
    stream_gen: u64,
    stream_stop: Arc<AtomicBool>,
    last_viewer_touch: Instant,
    notice: Option<(bool, String)>,
}

impl Default for VisionState {
    fn default() -> Self {
        Self {
            tracker: None,
            // 未经参照物标定时默认 0.0（纯像素模式，展示像素尺寸与同批相对大小分级，不虚构物理重量）。
            mm_per_px: 0.0,
            score_threshold: 0.45,
            score_threshold_customized: false,
            demo_step: 0,
            last_frame: None,
            last_image: None,
            last_source: String::new(),
            last_png: Vec::new(),
            last_jpeg: Vec::new(),
            frame_seq: 0,
            streaming: false,
            stream_desc: String::new(),
            stream_gen: 0,
            stream_stop: Arc::new(AtomicBool::new(false)),
            last_viewer_touch: Instant::now(),
            notice: None,
        }
    }
}

/// 实时流输入源类型。
#[derive(Clone, Debug)]
pub enum StreamSource {
    Demo { fps: f32 },
    Dir { path: PathBuf, fps: f32 },
    MjpegUrl { url: String },
    Camera { device: String, fps: f32 },
}

/// 视觉工作台视图标签（单页直达切换，告别折叠抽屉与死下拉框）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionTab {
    #[default]
    Inspect,
    Stream,
    Archive,
}

impl VisionTab {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("inspect") {
            "stream" => Self::Stream,
            "archive" => Self::Archive,
            _ => Self::Inspect,
        }
    }
}

/// 统一视觉质检工作台控制器。
pub struct VisionStudio {
    model_path: Mutex<Option<PathBuf>>,
    device: Mutex<DeviceOptions>,
    has_ffmpeg: bool,
    model: Mutex<Option<Arc<VisionModel>>>,
    self_trainer: Mutex<Option<Arc<ProductionSelfTrainer>>>,
    self_train_dir: PathBuf,
    state: Mutex<VisionState>,
    frame_cond: Condvar,
}

impl VisionStudio {
    pub fn new(model_path: Option<PathBuf>, mut device: DeviceOptions) -> Arc<Self> {
        // 视觉模型暂无 Hybrid 拆分路径；若全局以 --hybrid 启动，有 GPU 时映射到 GPU，否则回退 CPU。
        if device.kind == nncoss_nn::DeviceKind::Hybrid {
            device.kind = if Device::gpu_with(device.preference, device.precision).is_ok() {
                nncoss_nn::DeviceKind::Gpu
            } else {
                nncoss_nn::DeviceKind::Cpu
            };
        }
        let has_ffmpeg = detect_ffmpeg();
        Arc::new(Self {
            model_path: Mutex::new(model_path),
            device: Mutex::new(device),
            has_ffmpeg,
            model: Mutex::new(None),
            self_trainer: Mutex::new(None),
            self_train_dir: PathBuf::from("tmp/vision-selftrain-studio"),
            state: Mutex::new(VisionState::default()),
            frame_cond: Condvar::new(),
        })
    }

    pub fn device_kind(&self) -> nncoss_nn::DeviceKind {
        lock(&self.device).kind
    }

    /// 网页内实时切换视觉模型的运行设备（GPU / CPU），无需重启服务。
    pub fn set_device_kind(&self, kind: nncoss_nn::DeviceKind) -> Result<(), String> {
        self.stop_stream();
        let mut opts = *lock(&self.device);
        opts.kind = kind;
        // 先试探目标设备可用性，避免切换后首次推理报错。
        let _ = Device::open_with(&opts)?;
        let was_self_train = lock(&self.self_trainer)
            .as_ref()
            .is_some_and(|t| t.is_enabled());
        *lock(&self.device) = opts;
        *lock(&self.model) = None;
        *lock(&self.self_trainer) = None;
        if was_self_train && self.is_ready() {
            let _ = self.ensure_self_trainer(true);
        }
        let label = match kind {
            nncoss_nn::DeviceKind::Gpu => "Vulkan GPU",
            nncoss_nn::DeviceKind::Hybrid => "CPU+GPU 协同",
            nncoss_nn::DeviceKind::Cpu => "CPU",
        };
        self.set_notice(false, format!("视觉质检引擎已实时切换至 {label}。"));
        Ok(())
    }

    /// 运行期间热发现视觉模型：若尚未挂载模型，挂接新发现的 `.nncoss` 路径（无需重启服务）。
    pub fn attach_model_if_missing(&self, path: PathBuf) {
        let mut guard = lock(&self.model_path);
        if guard.is_none() {
            *guard = Some(path);
        }
    }

    pub fn is_ready(&self) -> bool {
        lock(&self.model_path).is_some()
    }

    pub fn is_streaming(&self) -> bool {
        lock(&self.state).streaming
    }

    pub fn self_train_snapshot(&self) -> Option<SelfTrainSnapshot> {
        lock(&self.self_trainer).as_ref().map(|t| t.status())
    }

    pub fn has_jepa(&self) -> bool {
        if let Some(t) = lock(&self.self_trainer).as_ref() {
            return t.current_model().jepa().is_some();
        }
        lock(&self.model)
            .as_ref()
            .is_some_and(|m| m.jepa().is_some())
    }

    fn set_notice(&self, is_error: bool, message: impl Into<String>) {
        lock(&self.state).notice = Some((is_error, message.into()));
    }

    fn sync_default_threshold(&self, model: &VisionModel) {
        let model_thr = model.config().score_threshold;
        let mut st = lock(&self.state);
        if !st.score_threshold_customized && model_thr.is_finite() {
            st.score_threshold = model_thr.clamp(0.05, 0.95);
        }
    }

    /// 零阻塞获取当前推理模型：启用产线实时自训练时直接读取原子热切换的冠军模型。
    fn active_model(&self) -> Result<Arc<VisionModel>, String> {
        if let Some(trainer) = lock(&self.self_trainer).clone() {
            return Ok(trainer.current_model());
        }
        let Some(path) = lock(&self.model_path).clone() else {
            return Err(
                "未在 model/ 下找到视觉模型包（kind=vision），可运行 `nncoss vision train` 生成。"
                    .into(),
            );
        };
        let mut guard = lock(&self.model);
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let opts = *lock(&self.device);
        let device = Device::open_with(&opts)?;
        let loaded = Arc::new(VisionModel::from_path(&path)?.on_device(device));
        self.sync_default_threshold(&loaded);
        *guard = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    fn ensure_self_trainer(&self, enable: bool) -> Result<Arc<ProductionSelfTrainer>, String> {
        {
            let guard = lock(&self.self_trainer);
            if let Some(existing) = guard.as_ref() {
                existing.set_enabled(enable);
                return Ok(Arc::clone(existing));
            }
        }
        let Some(path) = lock(&self.model_path).clone() else {
            return Err("未检测到视觉模型包，无法启动产线实时自训练。".into());
        };
        let opts = *lock(&self.device);
        let device = Device::open_with(&opts)?;
        let cfg = OnlineSelfTrainConfig {
            save_dir: self.self_train_dir.clone(),
            enabled_on_start: enable,
            ..OnlineSelfTrainConfig::default()
        };
        let trainer = ProductionSelfTrainer::start(&path, device, cfg)?;
        self.sync_default_threshold(&trainer.current_model());
        // 交由 ProductionSelfTrainer 统一持有原子热切换冠军模型，避免双份显存占用。
        *lock(&self.model) = None;
        *lock(&self.self_trainer) = Some(Arc::clone(&trainer));
        Ok(trainer)
    }

    /// 网页内零停机开启或暂停产线实时自训练。
    pub fn toggle_self_train(&self, enable: bool) -> Result<(), String> {
        let trainer = self.ensure_self_trainer(enable)?;
        let snap = trainer.status();
        self.set_notice(
            false,
            if enable {
                format!(
                    "产线实时自训练已开启（第 {} 代，当前累计样本：单果 {} / 轨迹 {} / 纠偏 {}，不阻塞实时推理）。",
                    snap.generation,
                    snap.buffer_crops,
                    snap.buffer_transitions,
                    snap.operator_feedbacks
                )
            } else {
                format!(
                    "产线实时自训练已暂停（保留第 {} 代冠军模型继续全速推理）。",
                    snap.generation
                )
            },
        );
        Ok(())
    }

    /// 立即唤醒后台线程执行一轮三道影子门控自适应（异步不阻塞前台）。
    pub fn trigger_self_train_now(&self) -> Result<(), String> {
        let trainer = self.ensure_self_trainer(true)?;
        let snap = trainer.status();
        if snap.buffer_crops == 0 && snap.buffer_transitions == 0 && snap.buffer_tracklets == 0 {
            return Err(
                "当前实时经验池为空：请先上传几张板栗图、运行演示/实时流，或点击检测卡片的「纠偏」按钮后再触发自训练。"
                    .into(),
            );
        }
        trainer.trigger_now();
        self.set_notice(
            false,
            format!(
                "已唤醒后台影子自训练（待训经验：单果 {} / 轨迹 {} / 滚转 {} / 人工纠偏 {}），通过三道门控后自动原子热切换冠军模型。",
                snap.buffer_crops,
                snap.buffer_transitions,
                snap.buffer_tracklets,
                snap.operator_feedbacks
            ),
        );
        Ok(())
    }

    /// 产线操作员一键纠偏：将指定板栗 ID 的当前帧切片以 3× 权重写入实时自训练经验池并唤醒后台自适应。
    pub fn submit_operator_feedback(&self, obj_id: u64, actual_is_bad: bool) -> Result<(), String> {
        let (img, bbox) = {
            let st = lock(&self.state);
            let Some(img) = st.last_image.clone() else {
                return Err("当前画面尚未缓存原图，请先检测一张板栗图像或运行实时流。".into());
            };
            let Some(frame) = st.last_frame.as_ref() else {
                return Err("当前尚无检测结果可供纠偏。".into());
            };
            let Some(obj) = frame.objects.iter().find(|o| o.id == obj_id) else {
                return Err(format!("当前画面中未找到板栗 #{obj_id}。"));
            };
            (img, obj.bbox)
        };
        let trainer = self.ensure_self_trainer(true)?;
        trainer.record_operator_feedback(&img, bbox, actual_is_bad, None, true)?;
        let label = if actual_is_bad {
            "实为坏果"
        } else {
            "实为好果"
        };
        self.set_notice(
            false,
            format!(
                "已记录人工纠偏：板栗 #{obj_id} → 「{label}」（3× 优先权重入库并已触发后台影子自训练）。"
            ),
        );
        Ok(())
    }

    fn ensure_tracker<'a>(
        state: &'a mut VisionState,
        model: &VisionModel,
    ) -> &'a mut InspectionTracker {
        let mm_per_px = state.mm_per_px;
        state.tracker.get_or_insert_with(|| {
            let cfg = model.config();
            let cal = if mm_per_px > 0.0 {
                ScaleCalibration::MmPerPixel { mm_per_px }
            } else {
                ScaleCalibration::PixelsOnly
            };
            InspectionTracker::new(cfg.latch.clone(), cfg.physical.clone(), cal)
        })
    }

    fn process_image(
        &self,
        label: &str,
        img: &RgbImage,
        archive_before: bool,
        encode_png: bool,
    ) -> Result<FrameInspection, String> {
        self.process_image_mode(label, img, archive_before, false, encode_png)
    }

    fn process_image_mode(
        &self,
        label: &str,
        img: &RgbImage,
        archive_before: bool,
        independent_photo: bool,
        encode_png: bool,
    ) -> Result<FrameInspection, String> {
        let model = self.active_model()?;
        let (score_threshold, priors) = {
            let mut st = lock(&self.state);
            let thr = st.score_threshold;
            let priors = if independent_photo || archive_before {
                Vec::new()
            } else {
                let tracker = Self::ensure_tracker(&mut st, &model);
                tracker.active_track_priors(&model, img.width, img.height)
            };
            (thr, priors)
        };
        let det = model.detect_with_tracks(img, Some(score_threshold), &priors)?;

        let frame = {
            let mut st = lock(&self.state);
            let tracker = Self::ensure_tracker(&mut st, &model);
            if independent_photo {
                // 独立单图上传：重置旧追踪状态，防止无关照片之间错误继承坏果锁存；
                // 并复用本次检测观测直接完成状态确认（零额外推理开销），立即输出明确好/坏与细类。
                tracker.reset();
                let confirm_n = model
                    .config()
                    .latch
                    .good_confirm_frames
                    .max(model.config().latch.bad_confirm_frames)
                    .max(1);
                let mut res = tracker.step_with_model(
                    &det.observations,
                    det.inference_ms,
                    (img.width, img.height),
                    Some(&model),
                );
                for _ in 1..confirm_n {
                    res = tracker.step_with_model(
                        &det.observations,
                        det.inference_ms,
                        (img.width, img.height),
                        Some(&model),
                    );
                }
                res
            } else {
                if archive_before {
                    tracker.archive_active_tracks();
                }
                tracker.step_with_model(
                    &det.observations,
                    det.inference_ms,
                    (img.width, img.height),
                    Some(&model),
                )
            }
        };
        if let Some(trainer) = lock(&self.self_trainer).clone() {
            trainer.observe_frame(img, &frame, &det.observations);
        }

        let annotated = img.render_overlay(&frame);
        let jpeg = annotated.encode_jpeg(86)?;
        let png = if encode_png {
            annotated.encode_png()?
        } else {
            Vec::new()
        };

        {
            let mut st = lock(&self.state);
            st.last_frame = Some(frame.clone());
            st.last_image = Some(img.clone());
            st.last_source = label.to_string();
            st.last_jpeg = jpeg;
            if encode_png {
                st.last_png = png;
            } else {
                // 清空旧 PNG，防止实时流自动停止或批量中途出错时 /vision/result.png 返回过期旧帧。
                st.last_png.clear();
            }
            st.frame_seq += 1;
            self.frame_cond.notify_all();
        }
        Ok(frame)
    }

    /// 批量或单张上传图片质检（支持 `<input type="file" multiple>` 一次连检多图）。
    pub fn inspect_batch(
        &self,
        files: &[(&str, &[u8])],
        archive_before: bool,
    ) -> Result<(), String> {
        const MAX_BATCH_IMAGES: usize = 32;
        if files.is_empty() {
            return Err("请先选择至少一张图片文件。".into());
        }
        if files.len() > MAX_BATCH_IMAGES {
            return Err(format!(
                "单次最多批量上传 {MAX_BATCH_IMAGES} 张图片（当前 {} 张）。",
                files.len()
            ));
        }
        self.stop_stream();
        let total = files.len();
        let mut last_frame = None;
        let mut total_reid = 0usize;
        let mut total_ms = 0.0f64;
        for &(raw_name, bytes) in files {
            let img = RgbImage::decode(bytes)?;
            let name = if raw_name.is_empty() {
                "上传图像"
            } else {
                raw_name
            };
            let frame =
                self.process_image_mode(name, &img, archive_before, !archive_before, false)?;
            total_reid += frame.summary.reidentified_count;
            total_ms += frame.inference_ms;
            last_frame = Some((name.to_string(), frame));
        }
        lock(&self.state).demo_step = 0;
        if let Some((last_name, frame)) = last_frame {
            let mode = if archive_before {
                "（已归档旧轨迹执行跨图 Re-ID）"
            } else {
                ""
            };
            let msg = if total == 1 {
                format!(
                    "已完成「{last_name}」质检{mode}：检出 {} 颗（好 {} / 坏锁存 {} / 待确认 {}），耗时 {:.1} ms。",
                    frame.summary.visible_total,
                    frame.summary.visible_good,
                    frame.summary.visible_bad,
                    frame.summary.visible_pending,
                    frame.inference_ms
                )
            } else {
                format!(
                    "已完成批量 {total} 张图片质检{mode}（总推理 {:.1} ms，跨图 Re-ID 累计命中 {total_reid} 次；当前展示最后一张「{last_name}」）。",
                    total_ms
                )
            };
            self.set_notice(false, msg);
        }
        Ok(())
    }

    /// 步进或直达演示时间轴的任意步骤（`target = None` 表示推进到下一步，`Some(1..=7)` 表示精准定位到该步）。
    pub fn step_demo_to(&self, target: Option<usize>) -> Result<(), String> {
        self.stop_stream();
        let (seq, recheck_img) = demo_sequence();
        let current = lock(&self.state).demo_step;
        let goal = match target {
            Some(s) => s.clamp(1, 7),
            None => {
                if current >= 7 {
                    1
                } else {
                    current + 1
                }
            }
        };

        // 如果目标是回退或跨步，从头干净重放到 goal，保证追踪器状态与目标帧完全严格一致。
        let start_from = if goal == current + 1 && current > 0 {
            goal
        } else {
            let mut st = lock(&self.state);
            if let Some(tracker) = &mut st.tracker {
                tracker.reset();
            }
            1
        };

        for step in start_from..=goal {
            let is_final = step == goal;
            if step <= 6 {
                let img = &seq[step - 1];
                self.process_image(&format!("演示 F{step}/7"), img, false, is_final)?;
            } else {
                self.process_image("演示 F7/7 · 跨图 Re-ID 复检", &recheck_img, true, is_final)?;
            }
        }
        {
            let mut st = lock(&self.state);
            st.demo_step = goal;
            st.notice = Some((false, STEP_NOTES[goal - 1].to_string()));
        }
        Ok(())
    }

    /// 一键执行完整 7 步闭环演示（前 6 帧锁存 + 第 7 帧跨图旋转 Re-ID 复检）。
    pub fn run_recheck_demo(&self) -> Result<(), String> {
        self.step_demo_to(Some(7))
    }

    /// 导出当前持久身份档案 JSON（供跨重启保存与复检）。
    pub fn export_archive_json(&self) -> Result<String, String> {
        let st = lock(&self.state);
        let Some(tracker) = &st.tracker else {
            return Err("当前还没有可导出的追踪档案".into());
        };
        serde_json::to_string_pretty(&tracker.export_archive())
            .map_err(|e| format!("序列化档案失败：{e}"))
    }

    /// 导入历史身份档案 JSON（自动全部置为归档态，下一张图片直接走跨图 Re-ID 复检）。
    pub fn import_archive_json(&self, bytes: &[u8]) -> Result<(), String> {
        self.stop_stream();
        let archive: InspectionArchive =
            serde_json::from_slice(bytes).map_err(|e| format!("解析档案 JSON 失败：{e}"))?;
        let count = archive.records.len();
        let bad = archive
            .records
            .iter()
            .filter(|r| r.quality.is_bad_locked())
            .count();
        let model = self.active_model()?;
        let mut st = lock(&self.state);
        let tracker = Self::ensure_tracker(&mut st, &model);
        tracker.import_archive(archive)?;
        st.demo_step = 0;
        st.notice = Some((
            false,
            format!(
                "已导入历史身份档案：共 {count} 颗板栗（其中 {bad} 颗处于不可逆坏果锁存），下次上传图像将自动执行跨图 Re-ID 匹配。"
            ),
        ));
        Ok(())
    }

    /// 启动后台实时流（先做同步前置校验，绝不假成功后再静默报错）。
    pub fn start_stream(self: &Arc<Self>, source: StreamSource) -> Result<(), String> {
        let _ = self.active_model()?;
        self.preflight_source(&source)?;

        let (desc, stop, gen_id) = {
            let mut st = lock(&self.state);
            st.stream_stop.store(true, Ordering::SeqCst);
            st.stream_gen += 1;
            let gen_id = st.stream_gen;
            let stop = Arc::new(AtomicBool::new(false));
            st.stream_stop = Arc::clone(&stop);
            st.streaming = true;
            st.demo_step = 0;
            st.last_viewer_touch = Instant::now();
            let desc = match &source {
                StreamSource::Demo { fps } => format!("内置 6 帧演示流（{fps:.1} FPS）"),
                StreamSource::Dir { path, fps } => {
                    format!("图片目录 {}（{fps:.1} FPS）", path.display())
                }
                StreamSource::MjpegUrl { url } => format!("HTTP MJPEG 摄像头 {url}"),
                StreamSource::Camera { device, fps } => {
                    format!("本机摄像头 #{device}（{fps:.1} FPS）")
                }
            };
            st.stream_desc = desc.clone();
            st.notice = Some((
                false,
                format!("实时流已启动：{desc}（离开页面或无观看连接 8 秒后将自动停止释放算力）。"),
            ));
            (desc, stop, gen_id)
        };

        let studio = Arc::clone(self);
        thread::Builder::new()
            .name("nncoss-vision-stream".into())
            .spawn(move || {
                struct StreamCleanup {
                    studio: Arc<VisionStudio>,
                    gen_id: u64,
                    finished: bool,
                }
                impl Drop for StreamCleanup {
                    fn drop(&mut self) {
                        if !self.finished {
                            let mut st = lock(&self.studio.state);
                            if st.stream_gen == self.gen_id {
                                st.streaming = false;
                                st.notice =
                                    Some((true, "实时流线程异常中断，已自动恢复空闲状态。".into()));
                                self.studio.frame_cond.notify_all();
                            }
                        }
                    }
                }
                let mut guard = StreamCleanup {
                    studio: Arc::clone(&studio),
                    gen_id,
                    finished: false,
                };
                let result = studio.stream_loop(source, &stop);
                let mut st = lock(&studio.state);
                if st.stream_gen == gen_id {
                    st.streaming = false;
                    if let Err(err) = result {
                        st.notice = Some((true, format!("实时流已停止：{err}")));
                    } else if !stop.load(Ordering::SeqCst) {
                        st.notice = Some((false, format!("实时流已自动停止：{desc}")));
                    }
                    studio.frame_cond.notify_all();
                }
                guard.finished = true;
            })
            .map_err(|e| {
                let mut st = lock(&self.state);
                if st.stream_gen == gen_id {
                    st.streaming = false;
                    self.frame_cond.notify_all();
                }
                format!("启动实时流线程失败：{e}")
            })?;
        Ok(())
    }

    fn preflight_source(&self, source: &StreamSource) -> Result<(), String> {
        match source {
            StreamSource::Demo { .. } => Ok(()),
            StreamSource::Dir { path, .. } => {
                const DENIED: &str = "仅允许读取 tmp/、model/ 或 modelbook/ 目录内已存在的图片目录";
                let canon_dir = fs::canonicalize(path).map_err(|_| DENIED.to_string())?;
                if !canon_dir.is_dir() {
                    return Err(DENIED.into());
                }
                let allowed = ["tmp", "model", "modelbook"].iter().any(|root| {
                    fs::canonicalize(root).is_ok_and(|canon_root| canon_dir.starts_with(canon_root))
                });
                if !allowed {
                    return Err(DENIED.into());
                }
                let files = collect_dir_images(&canon_dir)?;
                if files.is_empty() {
                    Err("该目录中没有支持的 PNG / JPG / BMP / PPM 图像文件".into())
                } else {
                    Ok(())
                }
            }
            StreamSource::MjpegUrl { url } => {
                let (_, addr_str, _) = nncoss_vision::cli::parse_http_mjpeg_url(url)?;
                let mut addrs = addr_str
                    .to_socket_addrs()
                    .map_err(|e| format!("无法解析地址 {addr_str}：{e}"))?;
                let addr = addrs.next().ok_or("未解析到可用的目标地址")?;
                TcpStream::connect_timeout(&addr, Duration::from_secs(2))
                    .map_err(|e| format!("连接 MJPEG 摄像头 {addr_str} 失败：{e}"))?;
                Ok(())
            }
            StreamSource::Camera { device, .. } => {
                let is_digits = |s: &str| {
                    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
                };
                let valid_device = is_digits(device)
                    || device.strip_prefix("/dev/video").is_some_and(is_digits)
                    || device
                        .split_once(':')
                        .is_some_and(|(v, a)| is_digits(v) && (a == "none" || is_digits(a)));
                if !valid_device {
                    return Err(
                        "摄像头设备标识无效（仅支持设备编号如 0、0:none 或 /dev/video0）".into(),
                    );
                }
                if !self.has_ffmpeg {
                    Err(
                        "本机未安装 ffmpeg，无法直接采集系统摄像头。macOS 可执行 `brew install ffmpeg`，或改用零依赖的「局域网 HTTP MJPEG 摄像头 / 图片上传」。"
                            .into(),
                    )
                } else {
                    Ok(())
                }
            }
        }
    }

    fn viewer_expired(&self) -> bool {
        lock(&self.state).last_viewer_touch.elapsed() > STREAM_IDLE_TIMEOUT
    }

    fn stream_loop(&self, source: StreamSource, stop: &AtomicBool) -> Result<(), String> {
        match source {
            StreamSource::Demo { fps } => {
                let (seq, _) = demo_sequence();
                let safe_fps = if fps.is_finite() { fps } else { 1.5 }.clamp(0.5, 15.0);
                let interval = Duration::from_secs_f32(1.0 / safe_fps);
                while !stop.load(Ordering::Relaxed) && !self.viewer_expired() {
                    {
                        let mut st = lock(&self.state);
                        if let Some(tracker) = &mut st.tracker {
                            tracker.reset();
                        }
                    }
                    for (idx, img) in seq.iter().enumerate() {
                        if stop.load(Ordering::Relaxed) || self.viewer_expired() {
                            return Ok(());
                        }
                        let t0 = Instant::now();
                        self.process_image(&format!("演示流 F{}/6", idx + 1), img, false, false)?;
                        sleep_interruptible(interval.saturating_sub(t0.elapsed()), stop);
                    }
                }
                Ok(())
            }
            StreamSource::Dir { path, fps } => {
                let files = collect_dir_images(&path)?;
                let safe_fps = if fps.is_finite() { fps } else { 2.0 }.clamp(0.5, 30.0);
                let interval = Duration::from_secs_f32(1.0 / safe_fps);
                while !stop.load(Ordering::Relaxed) && !self.viewer_expired() {
                    for p in &files {
                        if stop.load(Ordering::Relaxed) || self.viewer_expired() {
                            return Ok(());
                        }
                        let t0 = Instant::now();
                        let bytes =
                            fs::read(p).map_err(|e| format!("读取 {} 失败：{e}", p.display()))?;
                        let img = RgbImage::decode(&bytes)?;
                        let name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("dir-frame");
                        self.process_image(name, &img, false, false)?;
                        sleep_interruptible(interval.saturating_sub(t0.elapsed()), stop);
                    }
                }
                Ok(())
            }
            StreamSource::MjpegUrl { url } => {
                nncoss_vision::cli::read_mjpeg_http_stream(&url, stop, |img| {
                    if self.viewer_expired() {
                        stop.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    self.process_image("HTTP MJPEG 摄像头", &img, false, false)?;
                    Ok(())
                })
            }
            StreamSource::Camera { device, fps } => {
                let size = (640, 480);
                let args = nncoss_vision::cli::camera_ffmpeg_args(&device, size, fps);
                nncoss_vision::cli::read_ffmpeg_rgb_stream(&args, size.0, size.1, stop, |img| {
                    if self.viewer_expired() {
                        stop.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    self.process_image(&format!("摄像头 #{device}"), &img, false, false)?;
                    Ok(())
                })
            }
        }
    }

    pub fn stop_stream(&self) {
        let mut st = lock(&self.state);
        if st.streaming {
            st.stream_stop.store(true, Ordering::SeqCst);
            st.streaming = false;
            st.stream_gen += 1;
            if !st.last_jpeg.is_empty()
                && let Ok(img) = RgbImage::decode(&st.last_jpeg)
                && let Ok(png) = img.encode_png()
            {
                st.last_png = png;
            }
            st.notice = Some((false, "已停止实时流并定格最后一帧结果。".into()));
            self.frame_cond.notify_all();
        }
    }

    pub fn archive_active(&self) {
        let mut st = lock(&self.state);
        if let Some(tracker) = &mut st.tracker {
            tracker.archive_active_tracks();
            let count = tracker.records().len();
            st.notice = Some((
                false,
                format!("已将当前 {count} 条记录归档，下次检测将强制走跨图 Re-ID 复检。"),
            ));
        } else {
            st.notice = Some((false, "当前还没有活跃追踪记录。".into()));
        }
    }

    pub fn reset_tracker(&self) {
        self.stop_stream();
        let mut st = lock(&self.state);
        if let Some(tracker) = &mut st.tracker {
            tracker.reset();
        }
        st.demo_step = 0;
        st.last_frame = None;
        st.last_image = None;
        st.last_source.clear();
        st.last_png.clear();
        st.last_jpeg.clear();
        st.frame_seq += 1;
        st.notice = Some((false, "已重置追踪轨迹与历史档案库。".into()));
    }

    pub fn update_config(&self, mm_per_px: f32, score_threshold: f32) {
        let mut st = lock(&self.state);
        if mm_per_px.is_finite() {
            st.mm_per_px = mm_per_px.clamp(0.0, 20.0);
        }
        if score_threshold.is_finite() {
            st.score_threshold = score_threshold.clamp(0.05, 0.95);
            st.score_threshold_customized = true;
        }
        let cal = if st.mm_per_px > 0.0 {
            ScaleCalibration::MmPerPixel {
                mm_per_px: st.mm_per_px,
            }
        } else {
            ScaleCalibration::PixelsOnly
        };
        if let Some(tracker) = &mut st.tracker {
            tracker.set_calibration(cal);
        }
        st.notice = Some((
            false,
            format!(
                "已应用参数：标定 {:.2} mm/px · 检出阈值 {:.2}。",
                st.mm_per_px, st.score_threshold
            ),
        ));
    }

    pub fn latest_png(&self) -> Option<Vec<u8>> {
        let mut st = lock(&self.state);
        if !st.last_png.is_empty() {
            return Some(st.last_png.clone());
        }
        // 懒编码无损 PNG 并缓存：上传推理响应不再阻塞在全分辨率纯 Rust PNG 压缩上。
        if let (Some(img), Some(frame)) = (&st.last_image, &st.last_frame)
            && let Ok(png) = img.render_overlay(frame).encode_png()
        {
            st.last_png = png.clone();
            return Some(png);
        }
        if !st.last_jpeg.is_empty() {
            return RgbImage::decode(&st.last_jpeg)
                .ok()
                .and_then(|img| img.encode_png().ok());
        }
        None
    }

    pub fn status_json(&self) -> String {
        let st = lock(&self.state);
        let records = st
            .tracker
            .as_ref()
            .map(|t| t.records().to_vec())
            .unwrap_or_default();
        let model_path = lock(&self.model_path).clone();
        let self_train = self.self_train_snapshot();
        serde_json::to_string_pretty(&serde_json::json!({
            "model_ready": model_path.is_some(),
            "model_path": model_path.as_ref().map(|p| p.display().to_string()),
            "jepa_enabled": self.has_jepa(),
            "self_train": self_train,
            "ffmpeg_available": self.has_ffmpeg,
            "streaming": st.streaming,
            "demo_step": st.demo_step,
            "stream_source": st.stream_desc,
            "last_source": st.last_source,
            "mm_per_px": st.mm_per_px,
            "score_threshold": st.score_threshold,
            "frame_seq": st.frame_seq,
            "frame": st.last_frame,
            "archive_records": records,
        }))
        .unwrap_or_else(|_| "{}".into())
    }

    pub fn write_mjpeg_stream(&self, out: &mut dyn Write) -> io::Result<()> {
        let header = "HTTP/1.1 200 OK\r\n\
            Content-Type: multipart/x-mixed-replace; boundary=nncossframe\r\n\
            Cache-Control: no-store\r\n\
            X-Content-Type-Options: nosniff\r\n\
            Connection: close\r\n\r\n";
        out.write_all(header.as_bytes())?;
        out.flush()?;

        let mut last_seq = 0u64;
        loop {
            let jpeg = {
                let mut guard = lock(&self.state);
                if last_seq == 0 {
                    guard.last_viewer_touch = Instant::now();
                }
                while guard.frame_seq == last_seq && guard.streaming {
                    let (next, wait_res) = self
                        .frame_cond
                        .wait_timeout(guard, Duration::from_secs(2))
                        .unwrap_or_else(|p| p.into_inner());
                    guard = next;
                    // 无新帧超时时不再刷新 last_viewer_touch，确保断开/卡死连接 8 秒后触发空闲停止。
                    if wait_res.timed_out()
                        && guard.last_viewer_touch.elapsed() > STREAM_IDLE_TIMEOUT
                    {
                        break;
                    }
                }
                if guard.frame_seq == last_seq {
                    break;
                }
                last_seq = guard.frame_seq;
                guard.last_jpeg.clone()
            };
            if jpeg.is_empty() {
                if !self.is_streaming() {
                    break;
                }
                continue;
            }
            let part = format!(
                "--nncossframe\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                jpeg.len()
            );
            out.write_all(part.as_bytes())?;
            out.write_all(&jpeg)?;
            out.write_all(b"\r\n")?;
            out.flush()?;
            lock(&self.state).last_viewer_touch = Instant::now();
            if !self.is_streaming() {
                break;
            }
        }
        Ok(())
    }

    /// 渲染 `/vision` 主页面：商业级顶部模式切换栏（质检与演示 / 实时视频流 / 标定与档案）+ 一键 GPU/CPU 切换。
    pub fn render_page(
        &self,
        tab: VisionTab,
        stream_src: &str,
        shell_status: &ShellStatus,
    ) -> String {
        let (
            streaming,
            stream_desc,
            last_source,
            frame_seq,
            has_image,
            has_raw_image,
            demo_step,
            mm_per_px,
            score_threshold,
            notice,
            frame,
            records,
        ) = {
            let mut st = lock(&self.state);
            let recs = st
                .tracker
                .as_ref()
                .map(|t| t.records().to_vec())
                .unwrap_or_default();
            (
                st.streaming,
                st.stream_desc.clone(),
                st.last_source.clone(),
                st.frame_seq,
                !st.last_png.is_empty() || !st.last_jpeg.is_empty(),
                st.last_image.is_some(),
                st.demo_step,
                st.mm_per_px,
                st.score_threshold,
                st.notice.take(),
                st.last_frame.clone(),
                recs,
            )
        };
        let self_train_snap = self.self_train_snapshot();
        let jepa_pill = if self.has_jepa() {
            "<span class=\"pill pill-info\">JEPA 世界模型</span>"
        } else {
            ""
        };
        let st_pill = match self_train_snap.as_ref() {
            Some(s) if s.busy => {
                "<span class=\"pill pill-warn\"><span class=\"dot pulse\"></span>影子自训练中</span>"
            }
            Some(s) if s.enabled => {
                "<span class=\"pill pill-good\"><span class=\"dot good\"></span>产线自训练开</span>"
            }
            _ => "",
        };

        let model_label = lock(&self.model_path)
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "未检测到视觉模型".into());

        let state_pill = if streaming {
            "<span class=\"pill pill-good\"><span class=\"dot pulse\"></span>实时流运行中</span>"
        } else if self.is_ready() {
            "<span class=\"pill pill-accent\"><span class=\"dot good\"></span>原型模型就绪</span>"
        } else {
            "<span class=\"pill pill-warn\"><span class=\"dot warn\"></span>等待模型</span>"
        };

        let disabled = if self.is_ready() { "" } else { " disabled" };
        let next_step_label = match demo_step {
            0 => "▶ 开始逐帧演示（1/7）".to_string(),
            1..=6 => format!("▶ 下一帧（{}/7）", demo_step + 1),
            _ => "↻ 重播（1/7）".to_string(),
        };

        let mut html = shell::start(
            "视觉质检 · nncoss Studio",
            false,
            Section::Vision,
            "stage-scroll",
            shell_status,
        );

        let current_vision_path = match tab {
            VisionTab::Inspect => "/vision",
            VisionTab::Stream => "/vision?tab=stream",
            VisionTab::Archive => "/vision?tab=archive",
        };
        let cur_dev = self.device_kind();
        let dev_toggle = if shell_status.gpu_available {
            let gpu_cls = if cur_dev == nncoss_nn::DeviceKind::Gpu {
                "seg-btn is-active"
            } else {
                "seg-btn"
            };
            let cpu_cls = if cur_dev == nncoss_nn::DeviceKind::Cpu {
                "seg-btn is-active"
            } else {
                "seg-btn"
            };
            format!(
                "<div class=\"seg-group\" role=\"group\" aria-label=\"视觉运行设备\">\
                   <form method=\"post\" action=\"/vision/device\"><input type=\"hidden\" name=\"device\" value=\"gpu\"><input type=\"hidden\" name=\"next\" value=\"{current_vision_path}\"><button class=\"{gpu_cls}\" type=\"submit\">GPU</button></form>\
                   <form method=\"post\" action=\"/vision/device\"><input type=\"hidden\" name=\"device\" value=\"cpu\"><input type=\"hidden\" name=\"next\" value=\"{current_vision_path}\"><button class=\"{cpu_cls}\" type=\"submit\">CPU</button></form>\
                 </div>"
            )
        } else {
            String::new()
        };

        let export_archive_link = if !records.is_empty() {
            "<a class=\"action-link btn-sm btn-ghost\" href=\"/vision/archive.json\" download=\"chestnut-archive.json\">导出档案</a>"
        } else {
            ""
        };

        html.push_str(&format!(
            "<header class=\"bar\">\
             <div class=\"bar-heading\">\
               <h1>视觉质检</h1>\
               {state_pill}\
               {jepa_pill}\
               {st_pill}\
               <span class=\"bar-sub\">{}</span>\
             </div>\
             <div class=\"bar-actions\">\
               {dev_toggle}\
               <form method=\"post\" action=\"/vision/archive\"><input type=\"hidden\" name=\"next\" value=\"{current_vision_path}\"><button class=\"btn-sm\" type=\"submit\"{disabled}>归档测 Re-ID</button></form>\
               {export_archive_link}\
               <form method=\"post\" action=\"/vision/reset\"><input type=\"hidden\" name=\"next\" value=\"{current_vision_path}\"><button class=\"btn-sm btn-ghost\" type=\"submit\">重置</button></form>\
               <a class=\"action-link btn-sm btn-ghost\" href=\"/vision/status.json\" target=\"_blank\">JSON</a>\
             </div>\
             </header>\n\
             <main class=\"workspace\">\n",
            escape_html(&model_label),
        ));

        let tab_link = |target: VisionTab, href: &str, label: &str| {
            let cls = if tab == target {
                "tab-link is-active"
            } else {
                "tab-link"
            };
            format!("<a class=\"{cls}\" href=\"{href}\">{label}</a>")
        };
        html.push_str(&format!(
            "<nav class=\"tab-bar\" aria-label=\"视觉质检模式切换\">\
               {}{}{}\
             </nav>\n",
            tab_link(VisionTab::Inspect, "/vision", "质检与演示"),
            tab_link(VisionTab::Stream, "/vision?tab=stream", "实时视频流"),
            tab_link(VisionTab::Archive, "/vision?tab=archive", "标定与档案"),
        ));

        if let Some((is_err, text)) = notice {
            let cls = if is_err {
                "banner banner-error"
            } else {
                "banner banner-info"
            };
            html.push_str(&format!(
                "<div class=\"{cls}\">{}</div>\n",
                escape_html(&text)
            ));
        }

        if !self.is_ready() {
            html.push_str(
                "<div class=\"banner banner-error\">未在 <code>model/</code> 下找到视觉模型包（<code>kind=vision</code>）。\
                 可运行 <code>nncoss vision train --out model/chestnut-vision/chestnut-vision-v1.nncoss</code> 后重启服务。</div>\n",
            );
        }

        let viewport_title = if streaming {
            format!("● LIVE · {}", escape_html(&stream_desc))
        } else if has_image {
            escape_html(&last_source)
        } else {
            "板栗质检视口".into()
        };

        let download_png = if has_image && !streaming {
            format!(
                "<a class=\"action-link btn-sm\" href=\"/vision/result.png?v={frame_seq}\" download=\"nncoss-vision-f{frame_seq}.png\">下载 PNG</a>"
            )
        } else {
            String::new()
        };

        let viewport_controls = if streaming {
            "<form method=\"post\" action=\"/vision/stream/stop\"><button class=\"btn-sm btn-danger\" type=\"submit\">■ 停止实时流</button></form>".to_string()
        } else {
            format!(
                "<div class=\"field-row\">\
                   <form method=\"post\" action=\"/vision/demo-step\"><button class=\"btn-sm btn-primary\" type=\"submit\"{disabled}>{next_step_label}</button></form>\
                   <form method=\"post\" action=\"/vision/demo-recheck\"><button class=\"btn-sm\" type=\"submit\"{disabled}>⚡ 一键闭环</button></form>\
                   {download_png}\
                 </div>"
            )
        };

        let viewport_body = if streaming {
            "<img class=\"viewport-img\" src=\"/vision/stream.mjpg\" alt=\"实时板栗质检标注流\">"
                .to_string()
        } else if has_image {
            format!(
                "<img class=\"viewport-img\" src=\"/vision/result.png?v={frame_seq}\" alt=\"板栗质检标注结果\">"
            )
        } else {
            format!(
                "<div class=\"viewport-empty\">\
                   <h3>板栗好坏质检 · 持久追踪 · 不可逆坏果锁存</h3>\
                   <p>点击下方时间轴任意步骤（F1–F7）或「开始逐帧演示」，即可观察好果确认 → 坏果永久锁存 → 翻面不回退 → 跨图 Re-ID 复检全过程。</p>\
                   <div class=\"viewport-actions\">\
                     <form method=\"post\" action=\"/vision/demo-step\"><button class=\"btn-primary\" type=\"submit\"{disabled}>{next_step_label}</button></form>\
                     <form method=\"post\" action=\"/vision/demo-recheck\"><button type=\"submit\"{disabled}>⚡ 一键完整闭环</button></form>\
                   </div>\
                 </div>"
            )
        };

        let stepper_items: String = STEP_LABELS
            .iter()
            .enumerate()
            .map(|(idx, (code, label))| {
                let step_no = idx + 1;
                let cls = if step_no == demo_step {
                    "step-btn is-active"
                } else if demo_step > 0 && step_no < demo_step {
                    if step_no >= 5 {
                        "step-btn is-latch"
                    } else {
                        "step-btn is-done"
                    }
                } else {
                    "step-btn"
                };
                format!(
                    "<form method=\"post\" action=\"/vision/demo-step\">\
                       <input type=\"hidden\" name=\"step\" value=\"{step_no}\">\
                       <button class=\"{cls}\" type=\"submit\" title=\"{}\"{disabled}>\
                         <span class=\"step-num\">{code}</span><span>{label}</span>\
                       </button>\
                     </form>",
                    STEP_NOTES[idx],
                )
            })
            .collect();

        let telemetry_action = if streaming {
            "<a class=\"action-link btn-sm\" href=\"/vision?tab=stream\">刷新遥测</a>"
        } else {
            "<span class=\"muted\">实时同步</span>"
        };
        let can_feedback = self.is_ready() && has_raw_image;
        let telemetry_html = render_telemetry_body(
            frame.as_ref(),
            &records,
            can_feedback.then_some(current_vision_path),
        );
        let self_train_card =
            render_self_train_card(self_train_snap.as_ref(), current_vision_path, disabled);

        match tab {
            VisionTab::Inspect => {
                html.push_str(&format!(
                    "<div class=\"vision-layout\">\n\
                       <div class=\"vision-left\">\n\
                         <section class=\"viewport-card\">\n\
                           <div class=\"viewport-bar\"><span>{viewport_title}</span>{viewport_controls}</div>\n\
                           <div class=\"viewport-stage\">{viewport_body}</div>\
                         </section>\n\
                         <nav class=\"stepper\" aria-label=\"7 步质检验证时间轴\">{stepper_items}</nav>\n\
                         <section class=\"card\">\n\
                           <div class=\"card-head\"><h2 class=\"card-title\">单图 / 批量多图质检</h2><span class=\"pill\">支持多选 PNG · JPG · BMP</span></div>\n\
                           <form class=\"field-grid\" method=\"post\" action=\"/vision/inspect\" enctype=\"multipart/form-data\">\n\
                             <div class=\"file-drop\">\n\
                               <input type=\"file\" name=\"image\" accept=\"image/*\" multiple required{disabled}>\n\
                               <button class=\"btn-primary\" type=\"submit\"{disabled}>上传并检测</button>\n\
                             </div>\n\
                             <label class=\"check-line\"><input type=\"checkbox\" name=\"archive_before\">保留跨图身份档案并检验 Re-ID（不勾选则每张上传独立质检，避免跨图误锁存）</label>\n\
                           </form>\n\
                         </section>\n\
                         {self_train_card}\n\
                       </div>\n\
                       <aside class=\"card telemetry-card\">\n\
                         <div class=\"card-head\"><h2 class=\"card-title\">检测详情与持久档案</h2>{telemetry_action}</div>\n\
                         {telemetry_html}\n\
                       </aside>\n\
                     </div>\n"
                ));
            }
            VisionTab::Stream => {
                let src = match stream_src {
                    "dir" | "mjpeg" | "camera" => stream_src,
                    _ => "demo",
                };
                let src_pill = |id: &str, label: &str| {
                    let cls = if src == id {
                        "tab-link is-active"
                    } else {
                        "tab-link"
                    };
                    format!(
                        "<a class=\"{cls}\" href=\"/vision?tab=stream&amp;src={id}\">{label}</a>"
                    )
                };
                let src_fields = match src {
                    "dir" => "<div class=\"field-row\">\
                                <label class=\"field-label\">本地图片目录路径\
                                  <input type=\"text\" name=\"target\" value=\"tmp/vision_check\" placeholder=\"例如 tmp/vision_check\" required>\
                                </label>\
                                <label class=\"field-label field-narrow\">FPS\
                                  <input type=\"number\" name=\"fps\" step=\"0.5\" min=\"0.5\" max=\"30\" value=\"2.0\">\
                                </label>\
                              </div>".to_string(),
                    "mjpeg" => "<label class=\"field-label\">局域网 HTTP MJPEG 摄像头流地址（手机 IP 摄像头 / ESP32-CAM）\
                                  <input type=\"url\" name=\"target\" placeholder=\"http://192.168.1.8:8080/video\" required>\
                                </label>".to_string(),
                    "camera" => {
                        let tip = if self.has_ffmpeg {
                            "<span class=\"pill pill-good\">已检测到 ffmpeg</span>"
                        } else {
                            "<span class=\"pill pill-warn\">本机未安装 ffmpeg（macOS 可执行 brew install ffmpeg）</span>"
                        };
                        format!(
                            "<div>{tip}</div>\
                             <div class=\"field-row\">\
                               <label class=\"field-label\">摄像头设备编号\
                                 <input type=\"text\" name=\"target\" value=\"0\" placeholder=\"0\">\
                               </label>\
                               <label class=\"field-label field-narrow\">FPS\
                                 <input type=\"number\" name=\"fps\" step=\"1\" min=\"1\" max=\"30\" value=\"15\">\
                               </label>\
                             </div>"
                        )
                    }
                    _ => "<p class=\"card-sub\">零外部依赖，循环播放内置 6 帧板栗由好变坏锁存测试流（离开页面 8 秒自动停流释放 GPU）。</p>\
                          <div class=\"field-row\">\
                            <label class=\"field-label field-narrow\">播放帧率（FPS）\
                              <input type=\"number\" name=\"fps\" step=\"0.5\" min=\"0.5\" max=\"15\" value=\"1.5\">\
                            </label>\
                          </div>".to_string(),
                };
                html.push_str(&format!(
                    "<div class=\"vision-layout\">\n\
                       <div class=\"vision-left\">\n\
                         <section class=\"viewport-card\">\n\
                           <div class=\"viewport-bar\"><span>{viewport_title}</span>{viewport_controls}</div>\n\
                           <div class=\"viewport-stage\">{viewport_body}</div>\
                         </section>\n\
                         <section class=\"card\">\n\
                           <div class=\"card-head\"><h2 class=\"card-title\">选择实时视频源（一点即切）</h2><span class=\"pill\">纯 Rust MJPEG</span></div>\n\
                           <nav class=\"tab-bar\" aria-label=\"输入源类型\">\
                             {}{}{}{}\
                           </nav>\n\
                           <form class=\"field-grid\" method=\"post\" action=\"/vision/stream/start\">\n\
                             <input type=\"hidden\" name=\"source\" value=\"{src}\">\n\
                             {src_fields}\n\
                             <div class=\"field-row\"><button class=\"btn-primary\" type=\"submit\"{disabled}>启动实时监控</button></div>\n\
                           </form>\n\
                         </section>\n\
                         {self_train_card}\n\
                       </div>\n\
                       <aside class=\"card telemetry-card\">\n\
                         <div class=\"card-head\"><h2 class=\"card-title\">实时锁定与档案</h2>{telemetry_action}</div>\n\
                         {telemetry_html}\n\
                       </aside>\n\
                     </div>\n",
                    src_pill("demo", "内置演示流"),
                    src_pill("dir", "本地目录"),
                    src_pill("mjpeg", "HTTP MJPEG"),
                    src_pill("camera", "本机摄像头"),
                ));
            }
            VisionTab::Archive => {
                let archive_table = if records.is_empty() {
                    "<p class=\"card-sub\">当前档案库为空。运行一次逐帧演示或上传板栗图像，或导入历史 JSON 档案即可在此查看与管理。</p>".to_string()
                } else {
                    render_archive_table(&records)
                };
                html.push_str(&format!(
                    "<div class=\"grid-2\">\n\
                       <section class=\"card\">\n\
                         <div class=\"card-head\"><h2 class=\"card-title\">物理标定与检出灵敏度</h2><span class=\"pill\">{mm_per_px:.2} mm/px</span></div>\n\
                         <p class=\"card-sub\">用于从前景拟合椭圆计算三轴物理尺寸、椭球空间体积与满果理论重量。</p>\n\
                         <form class=\"field-grid\" method=\"post\" action=\"/vision/config\">\n\
                           <input type=\"hidden\" name=\"next\" value=\"/vision?tab=archive\">\n\
                           <div class=\"field-row\">\n\
                             <label class=\"field-label\">物理比例（mm/px，0 表示仅像素）\n\
                               <input type=\"number\" name=\"mm_per_px\" step=\"0.01\" min=\"0\" max=\"20\" value=\"{mm_per_px:.2}\">\n\
                             </label>\n\
                             <label class=\"field-label\">置信度阈值（0.05 – 0.95）\n\
                               <input type=\"number\" name=\"score\" step=\"0.05\" min=\"0.05\" max=\"0.95\" value=\"{score_threshold:.2}\">\n\
                             </label>\n\
                           </div>\n\
                           <div class=\"field-row\"><button class=\"btn-primary\" type=\"submit\">保存标定参数</button></div>\n\
                         </form>\n\
                       </section>\n\
                       <section class=\"card\">\n\
                         <div class=\"card-head\"><h2 class=\"card-title\">持久身份档案导入 / 导出</h2><span class=\"pill\">跨重启记忆</span></div>\n\
                         <p class=\"card-sub\">导入保存的 JSON 档案后，所有历史板栗与坏果永久锁存状态立即生效，下一张图片直接走跨图 Re-ID 复检。</p>\n\
                         <form class=\"field-grid\" method=\"post\" action=\"/vision/archive/import\" enctype=\"multipart/form-data\">\n\
                           <div class=\"file-drop\">\n\
                             <input type=\"file\" name=\"archive\" accept=\"application/json,.json\" required{disabled}>\n\
                             <button class=\"btn-primary\" type=\"submit\"{disabled}>导入 JSON 档案</button>\n\
                           </div>\n\
                         </form>\n\
                         <div class=\"field-row\">{export_archive_link}</div>\n\
                       </section>\n\
                     </div>\n\
                     <section class=\"card\">{archive_table}</section>\n"
                ));
            }
        }

        html.push_str("</main>\n");
        html.push_str(shell::END);
        html
    }

    /// 独立遥测片段（供外部同源嵌入使用，不包含自动闪烁刷新）。
    pub fn render_panel(&self) -> String {
        let (frame, records) = {
            let st = lock(&self.state);
            let recs = st
                .tracker
                .as_ref()
                .map(|t| t.records().to_vec())
                .unwrap_or_default();
            (st.last_frame.clone(), recs)
        };
        let body = render_telemetry_body(frame.as_ref(), &records, None);
        format!(
            "<!doctype html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n\
             <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
             <title>质检遥测</title>\n{STYLE}\n</head>\n<body class=\"panel-body\">\n{body}</body>\n</html>\n"
        )
    }
}

fn render_self_train_card(
    snap: Option<&SelfTrainSnapshot>,
    current_path: &str,
    disabled: &str,
) -> String {
    let enabled = snap.is_some_and(|s| s.enabled);
    let busy = snap.is_some_and(|s| s.busy);
    let badge = if busy {
        "<span class=\"pill pill-warn\">后台影子适配中…</span>"
    } else if enabled {
        "<span class=\"pill pill-good\">已开启 · 零停机热切换</span>"
    } else {
        "<span class=\"pill\">待机中</span>"
    };
    let toggle_val = if enabled { "off" } else { "on" };
    let toggle_label = if enabled {
        "暂停实时自训练"
    } else {
        "开启产线实时自训练"
    };
    let toggle_cls = if enabled {
        "btn-sm"
    } else {
        "btn-sm btn-primary"
    };
    let stats_html = if let Some(s) = snap {
        format!(
            "<div class=\"panel-kpis\">\
               <div class=\"mini-kpi\"><div class=\"mini-kpi-label\">模型代次</div><div class=\"mini-kpi-val\">Gen {}</div><div class=\"muted\">晋升 {} / 拦截 {}</div></div>\
               <div class=\"mini-kpi\"><div class=\"mini-kpi-label\">实时经验池</div><div class=\"mini-kpi-val\">{} / {}</div><div class=\"muted\">单果 · 轨迹 · 滚转 {}</div></div>\
               <div class=\"mini-kpi kpi-accent\"><div class=\"mini-kpi-label\">人工纠偏</div><div class=\"mini-kpi-val\">{}</div><div class=\"muted\">3× 优先权重</div></div>\
               <div class=\"mini-kpi kpi-good\"><div class=\"mini-kpi-label\">门控指标</div><div class=\"mini-kpi-val\">{:.1}%</div><div class=\"muted\">JEPA Cos {:.3}</div></div>\
             </div>\
             <p class=\"muted\">最近状态：{}（累计待触发 {}/{}，冠军存档：<code>{}</code>）</p>",
            s.generation,
            s.promoted_count,
            s.rejected_count,
            s.buffer_crops,
            s.buffer_transitions,
            s.buffer_tracklets,
            s.operator_feedbacks,
            s.last_anchor_acc * 100.0,
            s.last_jepa_cos,
            escape_html(&s.last_verdict),
            s.pending_since_last,
            s.trigger_samples,
            escape_html(&s.champion_path),
        )
    } else {
        "<p class=\"card-sub\">开启后，系统在产线全速推理的同时于后台无阻塞采集高置信单果、连续运动轨迹、坏果锁存回传与操作员纠偏，采用 50/50 锚定回放 + 三道影子门控校验，通过后原子热切换冠军模型且保留不可变 <code>anchor.nncoss</code> 锚点。</p>".to_string()
    };
    format!(
        "<section class=\"card\">\
           <div class=\"card-head\"><h2 class=\"card-title\">产线实时自训练（JEPA + 在线影子门控）</h2>{badge}</div>\
           {stats_html}\
           <div class=\"field-row\">\
             <form method=\"post\" action=\"/vision/self-train/toggle\">\
               <input type=\"hidden\" name=\"enable\" value=\"{toggle_val}\">\
               <input type=\"hidden\" name=\"next\" value=\"{current_path}\">\
               <button class=\"{toggle_cls}\" type=\"submit\"{disabled}>{toggle_label}</button>\
             </form>\
             <form method=\"post\" action=\"/vision/self-train/now\">\
               <input type=\"hidden\" name=\"next\" value=\"{current_path}\">\
               <button class=\"btn-sm\" type=\"submit\"{disabled}>⚡ 立即执行一轮影子适配</button>\
             </form>\
           </div>\
         </section>"
    )
}

fn render_telemetry_body(
    frame: Option<&FrameInspection>,
    records: &[ChestnutRecord],
    feedback_next: Option<&str>,
) -> String {
    let mut html = String::new();
    match frame {
        None => {
            html.push_str(
                "<div class=\"empty-panel\">\
                   <div class=\"card-title\">尚无检测结果</div>\
                   <p class=\"card-sub\">点击左侧时间轴的 F1–F7 任意步骤，或上传单张／多张板栗图片立即检测。</p>\
                 </div>\n",
            );
        }
        Some(fr) => {
            let fps = if fr.inference_ms > 0.01 {
                1000.0 / fr.inference_ms
            } else {
                0.0
            };
            html.push_str(&format!(
                "<div class=\"panel-kpis\">\
                   <div class=\"mini-kpi\"><div class=\"mini-kpi-label\">帧 #{idx} · 推理</div><div class=\"mini-kpi-val\">{fps:.1} <span class=\"muted\">FPS</span></div><div class=\"muted\">{ms:.1} ms</div></div>\
                   <div class=\"mini-kpi kpi-good\"><div class=\"mini-kpi-label\">可见好果</div><div class=\"mini-kpi-val\">{good}</div><div class=\"muted\">本帧共 {vis} 颗</div></div>\
                   <div class=\"mini-kpi kpi-bad\"><div class=\"mini-kpi-label\">坏果锁存</div><div class=\"mini-kpi-val\">{bad}</div><div class=\"muted\">单调不可逆</div></div>\
                   <div class=\"mini-kpi kpi-accent\"><div class=\"mini-kpi-label\">档案累计</div><div class=\"mini-kpi-val\">{arch}</div><div class=\"muted\">历史坏果 {arch_bad}</div></div>\
                 </div>\n",
                idx = fr.frame_index,
                ms = fr.inference_ms,
                good = fr.summary.visible_good,
                vis = fr.summary.visible_total,
                bad = fr.summary.visible_bad,
                arch = fr.summary.archive_total,
                arch_bad = fr.summary.archive_bad_locked,
            ));

            if fr.objects.is_empty() {
                html.push_str("<p class=\"muted\">本帧未检出超过阈值的目标。</p>\n");
            } else {
                let max_diam = fr
                    .objects
                    .iter()
                    .map(|o| o.physical.equivalent_diameter_px)
                    .fold(1.0f32, f32::max);
                html.push_str("<div class=\"obj-list\">\n");
                for obj in &fr.objects {
                    let (card_cls, verdict_pill, defects_html) = match &obj.quality {
                        QualityVerdict::Pending {
                            good_streak,
                            bad_streak,
                            ..
                        } => (
                            "obj-card is-pending",
                            format!(
                                "<span class=\"pill pill-warn\">待确认（好{good_streak}/坏{bad_streak}）</span>"
                            ),
                            String::new(),
                        ),
                        QualityVerdict::Good {
                            subtype,
                            subtype_confidence,
                            ..
                        } => {
                            let label = match subtype {
                                Some(s) => format!(
                                    "好果 · {} {:.0}%",
                                    escape_html(s),
                                    subtype_confidence * 100.0
                                ),
                                None => "好果".into(),
                            };
                            (
                                "obj-card is-good",
                                format!("<span class=\"pill pill-good\">{label}</span>"),
                                String::new(),
                            )
                        }
                        QualityVerdict::Bad {
                            defects,
                            degraded_from_good,
                            latched_at_frame,
                            ..
                        } => {
                            let badge = if *degraded_from_good {
                                format!("由好变坏·永久锁存（F{latched_at_frame}）")
                            } else {
                                format!("坏果·永久锁存（F{latched_at_frame}）")
                            };
                            let rows: String = defects
                                .iter()
                                .map(|(k, v)| {
                                    let pct = (v.peak_confidence * 100.0).clamp(0.0, 100.0);
                                    format!(
                                        "<div class=\"defect-meter-row\">\
                                           <span>{}</span>\
                                           <meter min=\"0\" max=\"100\" value=\"{pct:.0}\"></meter>\
                                           <span class=\"mono\">{pct:.0}%</span>\
                                         </div>",
                                        escape_html(k),
                                    )
                                })
                                .collect();
                            (
                                "obj-card is-bad",
                                format!("<span class=\"pill pill-bad\">{badge}</span>"),
                                if rows.is_empty() {
                                    String::new()
                                } else {
                                    format!("<div class=\"defect-meter-list\">{rows}</div>")
                                },
                            )
                        }
                    };

                    let origin_pill = match &obj.match_source {
                        MatchSource::NewInstance => {
                            "<span class=\"pill\">新板栗</span>".to_string()
                        }
                        MatchSource::ContinuousTrack { iou, .. } => {
                            format!("<span class=\"pill pill-info\">连续锁定 IoU={iou:.2}</span>")
                        }
                        MatchSource::ReIdentified {
                            similarity,
                            previous_last_seen_frame,
                        } => format!(
                            "<span class=\"pill pill-accent\">确认为之前板栗 · Re-ID {:.0}%（上次 F{previous_last_seen_frame}）</span>",
                            similarity * 100.0
                        ),
                    };

                    let metrics_html = match (
                        obj.physical.length_mm,
                        obj.physical.width_mm,
                        obj.physical.thickness_mm,
                        obj.physical.volume_cm3,
                        obj.physical.theoretical_weight_g,
                    ) {
                        (Some(l), Some(w), Some(t), Some(v), Some(wt)) => format!(
                            "<div class=\"obj-metrics\">\
                               <div class=\"metric-cell\"><span class=\"metric-k\">三轴尺寸</span><span class=\"metric-v\">{l:.1}×{w:.1}×{t:.1}mm</span></div>\
                               <div class=\"metric-cell\"><span class=\"metric-k\">空间体积</span><span class=\"metric-v\">{v:.2} cm³</span></div>\
                               <div class=\"metric-cell\"><span class=\"metric-k\">满果理论重</span><span class=\"metric-v\">{wt:.2} g</span></div>\
                             </div>"
                        ),
                        _ => format!(
                            "<div class=\"obj-metrics\">\
                               <div class=\"metric-cell\"><span class=\"metric-k\">等效直径</span><span class=\"metric-v\">{:.1} px</span></div>\
                             </div>",
                            obj.physical.equivalent_diameter_px
                        ),
                    };

                    let size_pct = ((obj.physical.equivalent_diameter_px / max_diam) * 100.0)
                        .clamp(5.0, 100.0);
                    let grade = obj.physical.size_grade.as_deref().unwrap_or("未分级");
                    let rank_html = format!(
                        "<div class=\"rank-bar\">\
                           <span>{} · #{}/{}</span>\
                           <meter class=\"size-meter\" min=\"0\" max=\"100\" value=\"{size_pct:.0}\"></meter>\
                           <span class=\"mono\">{:+.1}%</span>\
                         </div>",
                        escape_html(grade),
                        obj.physical.size_rank,
                        obj.physical.batch_count,
                        obj.physical.relative_size_pct,
                    );

                    let jepa_pills = {
                        let mut jp = String::new();
                        if obj.patch_anomaly.abs() > 1e-4 {
                            let cls = if obj.patch_anomaly >= 2.0 {
                                "pill pill-bad"
                            } else {
                                "pill"
                            };
                            jp.push_str(&format!(
                                "<span class=\"{cls}\">Patch异常 z={:+.2}</span>",
                                obj.patch_anomaly
                            ));
                        }
                        if let Some(tp) = obj.temporal_bad_prob {
                            jp.push_str(&format!(
                                "<span class=\"pill pill-info\">时序MIL坏果 {:.0}%</span>",
                                tp * 100.0
                            ));
                        }
                        jp
                    };
                    let feedback_html = if let Some(next_path) = feedback_next {
                        format!(
                            "<div class=\"field-row\" style=\"margin-top:6px\">\
                               <form method=\"post\" action=\"/vision/feedback\">\
                                 <input type=\"hidden\" name=\"obj_id\" value=\"{id}\">\
                                 <input type=\"hidden\" name=\"actual\" value=\"good\">\
                                 <input type=\"hidden\" name=\"next\" value=\"{next_path}\">\
                                 <button class=\"btn-sm btn-ghost\" type=\"submit\">纠偏：实为好果</button>\
                               </form>\
                               <form method=\"post\" action=\"/vision/feedback\">\
                                 <input type=\"hidden\" name=\"obj_id\" value=\"{id}\">\
                                 <input type=\"hidden\" name=\"actual\" value=\"bad\">\
                                 <input type=\"hidden\" name=\"next\" value=\"{next_path}\">\
                                 <button class=\"btn-sm btn-ghost\" type=\"submit\">纠偏：实为坏果</button>\
                               </form>\
                             </div>",
                            id = obj.id,
                        )
                    } else {
                        String::new()
                    };

                    html.push_str(&format!(
                        "<article class=\"{card_cls}\">\
                           <div class=\"obj-top\">\
                             <span class=\"obj-id\">板栗 #{}</span>\
                             {verdict_pill}\
                           </div>\
                           <div class=\"defect-row\">{origin_pill}{jepa_pills}</div>\
                           {defects_html}\
                           {metrics_html}\
                           {rank_html}\
                           {feedback_html}\
                         </article>\n",
                        obj.id
                    ));
                }
                html.push_str("</div>\n");
            }
        }
    }

    if !records.is_empty() {
        html.push_str(&render_archive_table(records));
    }
    html
}

fn render_archive_table(records: &[ChestnutRecord]) -> String {
    let mut rows = String::new();
    for rec in records {
        let status = match &rec.quality {
            QualityVerdict::Good { subtype, .. } => format!(
                "<span class=\"pill pill-good\">好果{}</span>",
                subtype
                    .as_deref()
                    .map(|s| format!("·{}", escape_html(s)))
                    .unwrap_or_default()
            ),
            QualityVerdict::Bad {
                degraded_from_good, ..
            } => {
                let tag = if *degraded_from_good {
                    "由好变坏·锁存"
                } else {
                    "坏果·锁存"
                };
                format!("<span class=\"pill pill-bad\">{tag}</span>")
            }
            QualityVerdict::Pending { .. } => "<span class=\"pill pill-warn\">待确认</span>".into(),
        };
        let state = if rec.active { "活跃" } else { "已归档" };
        rows.push_str(&format!(
            "<tr><td class=\"mono\">#{}</td><td>{status}</td><td>{state}</td><td class=\"mono\">{} 帧</td></tr>",
            rec.id, rec.seen_count
        ));
    }
    format!(
        "<div class=\"archive-block\">\
           <div class=\"card-head\"><span class=\"card-title\">持久身份档案库</span><span class=\"muted\">跨帧 / 跨图记忆</span></div>\
           <table><thead><tr><th>ID</th><th>终态判定</th><th>状态</th><th>观测</th></tr></thead><tbody>{rows}</tbody></table>\
         </div>\n"
    )
}

fn collect_dir_images(path: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(path)
        .map_err(|e| format!("无法读取目录 {}：{e}", path.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .as_str(),
                    "png" | "jpg" | "jpeg" | "bmp" | "ppm"
                )
        })
        .collect();
    files.sort();
    Ok(files)
}

fn sleep_interruptible(duration: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
        let left = deadline.saturating_duration_since(Instant::now());
        thread::sleep(left.min(Duration::from_millis(80)));
    }
}
