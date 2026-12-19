//! 视觉质检作为通用的 [`Task`]（见 `nncoss_nn::task`）：输入图像字节（PNG／JPEG／BMP／PNM
//! 或原始 RGB24），输出检测框、锁定 ID、是否先前出现过的板栗、不可逆好坏判定、细分类与
//! 三维空间体积／理论重量估算；可选在输出字节中返回标注后的 PNG 图像。

use std::sync::Mutex;

use serde_json::{Value, json};

use nncoss_nn::task::{
    Options as LoadOptions, Output, Request, StreamChunk, Task, describe_fields,
};
use nncoss_nn::{Device, Source};

use crate::KIND;
use crate::geometry::ScaleCalibration;
use crate::image::RgbImage;
use crate::model::VisionModel;
use crate::tracker::{InspectionArchive, InspectionTracker};

const FIELDS: [(&str, &str); 10] = [
    ("score_threshold", "检测置信度阈值覆盖（默认取模型配置）"),
    ("raw_width", "当输入字节为原始 RGB24 时的图像宽度"),
    ("raw_height", "当输入字节为原始 RGB24 时的图像高度"),
    ("mm_per_px", "尺度标定：每像素对应的毫米数"),
    ("ref_mm", "尺度标定：参照物物理尺寸（mm），需配合 ref_px"),
    ("ref_px", "尺度标定：参照物像素尺寸（px），需配合 ref_mm"),
    ("reset", "布尔值：是否清空当前追踪状态与档案重新开始"),
    (
        "archive_tracks",
        "布尔值：把当前活跃轨迹归档，使本帧强制走跨图 Re-ID 复检",
    ),
    (
        "annotate",
        "布尔值：是否在输出字节中返回带检测框与锁存状态的标注 PNG",
    ),
    (
        "export_archive",
        "布尔值：是否在结果 JSON 中附带完整可持久化档案",
    ),
];

/// 带持久追踪与单调坏果锁存状态的统一 `Task` 封装。
pub struct VisionTask {
    model: VisionModel,
    tracker: Mutex<InspectionTracker>,
}

/// 加载视觉质检模型，作为 [`Task`]。
pub fn load_task(source: &Source, options: &LoadOptions) -> Result<Box<dyn Task>, String> {
    let mut dev_opts = options.device_options();
    // 视觉模型暂无 CPU+GPU 拆分路径，请求 Hybrid 时直接映射到 GPU，避免静默回退到 CPU。
    if dev_opts.kind == nncoss_nn::DeviceKind::Hybrid {
        dev_opts.kind = nncoss_nn::DeviceKind::Gpu;
    }
    let device = Device::open_with(&dev_opts)?;
    let model = VisionModel::from_source(source)?.on_device(device);
    let cfg = model.config().clone();
    let tracker = InspectionTracker::new(cfg.latch, cfg.physical, ScaleCalibration::PixelsOnly);
    Ok(Box::new(VisionTask {
        model,
        tracker: Mutex::new(tracker),
    }))
}

impl VisionTask {
    pub fn import_archive(&self, archive: InspectionArchive) -> Result<(), String> {
        let mut tracker = self
            .tracker
            .lock()
            .map_err(|_| "视觉追踪器状态锁异常".to_string())?;
        tracker.import_archive(archive)
    }

    fn execute(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        // 允许可选的 import_archive 对象用于跨会话恢复档案，其余字段用 Request 严格校验。
        let mut req_obj = request.clone();
        let imported_archive: Option<InspectionArchive> = match &mut req_obj {
            Value::Object(map) => match map.remove("import_archive") {
                Some(Value::Null) | None => None,
                Some(val) => Some(
                    serde_json::from_value(val)
                        .map_err(|e| format!("import_archive 格式无效：{e}"))?,
                ),
            },
            _ => None,
        };
        let names = FIELDS.map(|(name, _)| name);
        let req = Request::new(&req_obj, &names)?;

        let score_override = req.f32("score_threshold")?;
        if let Some(score) = score_override
            && (!score.is_finite() || !(0.0..=1.0).contains(&score))
        {
            return Err(format!("score_threshold 必须在 [0, 1] 内（当前 {score}）"));
        }
        let raw_w = req.usize("raw_width")?;
        let raw_h = req.usize("raw_height")?;
        let mm_per_px = req.f32("mm_per_px")?;
        let ref_mm = req.f32("ref_mm")?;
        let ref_px = req.f32("ref_px")?;
        let reset = req.bool("reset")?.unwrap_or(false);
        let archive_tracks = req.bool("archive_tracks")?.unwrap_or(false);
        let annotate = req.bool("annotate")?.unwrap_or(false);
        let export_archive = req.bool("export_archive")?.unwrap_or(false);

        let image = match (raw_w, raw_h) {
            (Some(w), Some(h)) => RgbImage::new(w, h, input.to_vec())?,
            (None, None) => {
                if input.is_empty() {
                    return Err("缺少输入图像字节（支持 PNG/JPEG/BMP/PNM 或原始 RGB24）".into());
                }
                RgbImage::decode(input)?
            }
            _ => return Err("raw_width 与 raw_height 必须同时给出".into()),
        };

        let (frame, archive_opt) = {
            let mut tracker = self
                .tracker
                .lock()
                .map_err(|_| "视觉追踪器状态锁异常".to_string())?;
            if reset {
                tracker.reset();
            }
            if let Some(archive) = imported_archive {
                tracker.import_archive(archive)?;
            }
            if let Some(s) = mm_per_px {
                if !s.is_finite() || s <= 0.0 {
                    return Err("mm_per_px 必须是大于 0 的有限浮点数".into());
                }
                tracker.set_calibration(ScaleCalibration::MmPerPixel { mm_per_px: s });
            } else if ref_mm.is_some() || ref_px.is_some() {
                match (ref_mm, ref_px) {
                    (Some(rm), Some(rp))
                        if rm.is_finite() && rp.is_finite() && rm > 0.0 && rp > 0.0 =>
                    {
                        tracker.set_calibration(ScaleCalibration::ReferenceObject {
                            ref_mm: rm,
                            ref_px: rp,
                        });
                    }
                    (Some(_), Some(_)) => {
                        return Err("ref_mm 与 ref_px 必须是大于 0 的有限浮点数".into());
                    }
                    _ => return Err("ref_mm 与 ref_px 必须同时给出".into()),
                }
            }
            if archive_tracks {
                tracker.archive_active_tracks();
            }
            let track_priors = tracker.active_track_priors(&self.model, image.width, image.height);
            let detected = self
                .model
                .detect_with_tracks(&image, score_override, &track_priors)?;
            let frame = tracker.step_with_model(
                &detected.observations,
                detected.inference_ms,
                (image.width, image.height),
                Some(&self.model),
            );
            let archive_opt = export_archive.then(|| tracker.export_archive());
            (frame, archive_opt)
        };

        let mut payload =
            serde_json::to_value(&frame).map_err(|e| format!("序列化质检结果失败：{e}"))?;
        if let (Some(archive), Value::Object(map)) = (archive_opt, &mut payload) {
            map.insert(
                "archive".into(),
                serde_json::to_value(&archive).map_err(|e| format!("序列化档案失败：{e}"))?,
            );
        }

        if annotate {
            let png = image.render_overlay(&frame).encode_png()?;
            Ok(Output {
                json: payload,
                bytes: png,
            })
        } else {
            Ok(Output::json(payload))
        }
    }
}

impl Task for VisionTask {
    fn kind(&self) -> &str {
        KIND
    }

    fn info(&self) -> Value {
        let cfg = self.model.config();
        json!({
            "kind": KIND,
            "task_name": cfg.task_name,
            "detector_arch": cfg.detector_arch,
            "crop_arch": cfg.crop_arch,
            "crop_size": cfg.crop_size,
            "jepa_enabled": cfg.jepa.is_some(),
            "jepa": cfg.jepa,
            "device": self.model.device().name(),
            "bit_exact": self.model.device().bit_exact(),
            "input_size": cfg.input_size,
            "good_types": cfg.good_types,
            "bad_types": cfg.bad_types,
            "variety_types": cfg.variety_types,
            "physical": cfg.physical,
            "latch": cfg.latch,
            "request": describe_fields(&FIELDS),
            "input": "图像文件字节（PNG/JPEG/BMP/PNM）或原始 RGB24（需给 raw_width/raw_height）",
            "output": {
                "frame_index": "当前帧号",
                "inference_ms": "单帧推理毫秒数",
                "objects": "锁定的目标列表（含 id、is_previous_instance、不可逆 quality 锁存状态、physical 尺寸/体积/理论重量）",
                "summary": "当前帧与持久档案汇总统计"
            },
        })
    }

    fn run(&self, request: &Value, input: &[u8]) -> Result<Output, String> {
        self.execute(request, input)
    }

    fn run_stream(
        &self,
        request: &Value,
        input: &[u8],
        on_chunk: &mut dyn FnMut(&StreamChunk) -> bool,
    ) -> Result<Output, String> {
        let out = self.execute(request, input)?;
        let _ = on_chunk(&StreamChunk::json(out.json.clone()));
        Ok(out)
    }
}
