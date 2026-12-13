//! 视觉质检工作台后端与视图（纯 Rust + HTML5 + CSS3，零 JavaScript）：
//!
//! 将 `nncoss-vision` 直接融入统一 `nncoss web` 服务（单端口，不再拆成两个孤立服务器）：
//! - 懒加载 `.nncoss` 视觉模型（与对话／语音共享 `DeviceOptions`）；
//! - 支持单图上传质检、一键跨图 Re-ID 复检演示、实时流监控（内置 6 帧好→坏锁存演示流、
//!   本地图片目录流、纯 Rust HTTP MJPEG 局域网摄像头、系统 ffmpeg 本机摄像头）；
//! - 通过 MJPEG（`/vision/stream.mjpg`）+ 独立无闪烁遥测面板（`/vision/panel`，流式时自动刷新）
//!   实现零 JS 实时画面与实时数据同步。

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use nncoss_nn::{Device, DeviceOptions};
use nncoss_vision::{
    ChestnutRecord, FrameInspection, InspectionTracker, MatchSource, QualityVerdict, RgbImage,
    ScaleCalibration, VisionModel, demo_sequence,
};

use crate::markdown::escape_html;
use crate::shell::{self, Section, ShellStatus};
use crate::style::STYLE;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 视觉工作台实时状态（画面缓冲、追踪器、流控制与提示消息）。
struct VisionState {
    tracker: Option<InspectionTracker>,
    mm_per_px: f32,
    score_threshold: f32,
    last_frame: Option<FrameInspection>,
    last_source: String,
    last_png: Vec<u8>,
    last_jpeg: Vec<u8>,
    frame_seq: u64,
    streaming: bool,
    stream_desc: String,
    stream_gen: u64,
    stream_stop: Arc<AtomicBool>,
    notice: Option<(bool, String)>,
}

impl Default for VisionState {
    fn default() -> Self {
        Self {
            tracker: None,
            mm_per_px: 0.5,
            score_threshold: 0.45,
            last_frame: None,
            last_source: String::new(),
            last_png: Vec::new(),
            last_jpeg: Vec::new(),
            frame_seq: 0,
            streaming: false,
            stream_desc: String::new(),
            stream_gen: 0,
            stream_stop: Arc::new(AtomicBool::new(false)),
            notice: None,
        }
    }
}

/// 实时流输入源类型。
#[derive(Clone, Debug)]
pub enum StreamSource {
    /// 内置 6 帧板栗质检循环演示（大果好→坏永久锁存 + 小果全程好果），零外部依赖。
    Demo { fps: f32 },
    /// 本地图片目录循环流。
    Dir { path: PathBuf, fps: f32 },
    /// 局域网 HTTP MJPEG 摄像头（纯 Rust 解析）。
    MjpegUrl { url: String },
    /// 本机摄像头（需系统 ffmpeg）。
    Camera { device: String, fps: f32 },
}

/// 统一视觉质检工作台控制器。
pub struct VisionStudio {
    model_path: Option<PathBuf>,
    device: DeviceOptions,
    model: Mutex<Option<VisionModel>>,
    state: Mutex<VisionState>,
    frame_cond: Condvar,
}

impl VisionStudio {
    pub fn new(model_path: Option<PathBuf>, device: DeviceOptions) -> Arc<Self> {
        Arc::new(Self {
            model_path,
            device,
            model: Mutex::new(None),
            state: Mutex::new(VisionState::default()),
            frame_cond: Condvar::new(),
        })
    }

    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref()
    }

    pub fn is_ready(&self) -> bool {
        self.model_path.is_some()
    }

    pub fn is_streaming(&self) -> bool {
        lock(&self.state).streaming
    }

    fn set_notice(&self, is_error: bool, message: impl Into<String>) {
        lock(&self.state).notice = Some((is_error, message.into()));
    }

    /// 懒加载视觉模型，并返回已初始化模型的互斥锁。
    fn ensure_model(&self) -> Result<MutexGuard<'_, Option<VisionModel>>, String> {
        let Some(path) = &self.model_path else {
            return Err(
                "未在 model/ 下找到视觉质检模型包（kind=vision）。可运行 `nncoss vision train` 训练或参考 docs/models.md 放置模型。".into(),
            );
        };
        let mut guard = lock(&self.model);
        if guard.is_none() {
            let device = Device::open_with(&self.device)?;
            *guard = Some(VisionModel::from_path(path)?.on_device(device));
        }
        Ok(guard)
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

    /// 执行单帧推理、追踪更新与标注渲染，并广播最新画面。
    fn process_image(
        &self,
        label: &str,
        img: &RgbImage,
        archive_before: bool,
        encode_png: bool,
    ) -> Result<FrameInspection, String> {
        let model_guard = self.ensure_model()?;
        let model = model_guard.as_ref().expect("已加载视觉模型");
        let score_threshold = lock(&self.state).score_threshold;
        let det = model.detect(img, Some(score_threshold))?;

        let frame = {
            let mut st = lock(&self.state);
            let tracker = Self::ensure_tracker(&mut st, model);
            if archive_before {
                tracker.archive_active_tracks();
            }
            tracker.step(&det.observations, det.inference_ms)
        };
        drop(model_guard);

        let annotated = img.render_overlay(&frame);
        let jpeg = annotated.encode_jpeg(84)?;
        let png = if encode_png {
            annotated.encode_png()?
        } else {
            Vec::new()
        };

        {
            let mut st = lock(&self.state);
            st.last_frame = Some(frame.clone());
            st.last_source = label.to_string();
            st.last_jpeg = jpeg;
            if encode_png {
                st.last_png = png;
            }
            st.frame_seq += 1;
            self.frame_cond.notify_all();
        }
        Ok(frame)
    }

    /// 处理单张上传图片的质检请求。
    pub fn inspect_upload(
        &self,
        filename: &str,
        bytes: &[u8],
        archive_before: bool,
    ) -> Result<(), String> {
        self.stop_stream();
        let img = RgbImage::decode(bytes)?;
        let name = if filename.is_empty() {
            "上传图像"
        } else {
            filename
        };
        let frame = self.process_image(name, &img, archive_before, true)?;
        let mode = if archive_before {
            "（已归档旧轨迹，执行跨图 Re-ID 复检）"
        } else {
            ""
        };
        self.set_notice(
            false,
            format!(
                "已完成「{name}」质检{mode}：检出 {} 颗（好 {} / 坏锁存 {} / 待确认 {}），耗时 {:.1} ms。",
                frame.summary.visible_total,
                frame.summary.visible_good,
                frame.summary.visible_bad,
                frame.summary.visible_pending,
                frame.inference_ms
            ),
        );
        Ok(())
    }

    /// 一键执行 6 帧好→坏永久锁存 + 跨图旋转 Re-ID 复检全流程演示。
    pub fn run_recheck_demo(&self) -> Result<(), String> {
        self.stop_stream();
        let (seq, recheck_img) = demo_sequence();
        {
            let mut st = lock(&self.state);
            if let Some(tracker) = &mut st.tracker {
                tracker.reset();
            }
        }
        for (idx, img) in seq.iter().enumerate() {
            self.process_image(&format!("内置序列第 {} 帧", idx + 1), img, false, false)?;
        }
        let recheck = self.process_image("跨图旋转复检图（Re-ID）", &recheck_img, true, true)?;
        let reid_hits = recheck.summary.reidentified_count;
        self.set_notice(
            false,
            format!(
                "一键闭环演示完成：前 6 帧已触发大果由好变坏永久锁存；归档后对旋转复检图成功命中 {reid_hits} 颗历史板栗并永久继承坏果状态！"
            ),
        );
        Ok(())
    }

    /// 启动后台实时流（自动停止旧流）。
    pub fn start_stream(self: &Arc<Self>, source: StreamSource) -> Result<(), String> {
        // 先验证模型可用，避免后台线程静默失败。
        drop(self.ensure_model()?);

        let (desc, stop, gen_id) = {
            let mut st = lock(&self.state);
            st.stream_stop.store(true, Ordering::SeqCst);
            st.stream_gen += 1;
            let gen_id = st.stream_gen;
            let stop = Arc::new(AtomicBool::new(false));
            st.stream_stop = Arc::clone(&stop);
            st.streaming = true;
            let desc = match &source {
                StreamSource::Demo { fps } => format!("内置 6 帧好→坏锁存演示流（{fps:.1} FPS）"),
                StreamSource::Dir { path, fps } => {
                    format!("图片目录 {}（{fps:.1} FPS）", path.display())
                }
                StreamSource::MjpegUrl { url } => format!("HTTP MJPEG 摄像头 {url}"),
                StreamSource::Camera { device, fps } => {
                    format!("本机摄像头 #{device}（{fps:.1} FPS）")
                }
            };
            st.stream_desc = desc.clone();
            st.notice = Some((false, format!("已启动实时流：{desc}")));
            (desc, stop, gen_id)
        };

        let studio = Arc::clone(self);
        thread::Builder::new()
            .name("nncoss-vision-stream".into())
            .spawn(move || {
                let result = studio.stream_loop(source, &stop);
                let mut st = lock(&studio.state);
                if st.stream_gen == gen_id {
                    st.streaming = false;
                    if let Err(err) = result {
                        st.notice = Some((true, format!("实时流已停止：{err}")));
                    } else if !stop.load(Ordering::SeqCst) {
                        st.notice = Some((false, format!("实时流已自然结束：{desc}")));
                    }
                    studio.frame_cond.notify_all();
                }
            })
            .map_err(|e| format!("启动实时流线程失败：{e}"))?;
        Ok(())
    }

    fn stream_loop(&self, source: StreamSource, stop: &AtomicBool) -> Result<(), String> {
        match source {
            StreamSource::Demo { fps } => {
                let (seq, _) = demo_sequence();
                let interval = Duration::from_secs_f32(1.0 / fps.clamp(0.2, 20.0));
                while !stop.load(Ordering::Relaxed) {
                    // 每轮循环前重置轨迹，持续清晰演示“好果 → 露出缺陷永久锁存 → 翻回好面不回退”。
                    {
                        let mut st = lock(&self.state);
                        if let Some(tracker) = &mut st.tracker {
                            tracker.reset();
                        }
                    }
                    for (idx, img) in seq.iter().enumerate() {
                        if stop.load(Ordering::Relaxed) {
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
                let mut files: Vec<PathBuf> = fs::read_dir(&path)
                    .map_err(|e| format!("读取目录 {} 失败：{e}", path.display()))?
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
                if files.is_empty() {
                    return Err(format!(
                        "目录 {} 中没有 PNG/JPG/BMP/PPM 图片",
                        path.display()
                    ));
                }
                let interval = Duration::from_secs_f32(1.0 / fps.clamp(0.2, 30.0));
                while !stop.load(Ordering::Relaxed) {
                    for p in &files {
                        if stop.load(Ordering::Relaxed) {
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
                    self.process_image("HTTP MJPEG 摄像头", &img, false, false)?;
                    Ok(())
                })
            }
            StreamSource::Camera { device, fps } => {
                let size = (640, 480);
                let args = nncoss_vision::cli::camera_ffmpeg_args(&device, size, fps);
                nncoss_vision::cli::read_ffmpeg_rgb_stream(&args, size.0, size.1, stop, |img| {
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
            // 将最后一帧 JPEG 转为 PNG 保留在视口中，停流后画面依然定格清晰。
            if !st.last_jpeg.is_empty()
                && let Ok(img) = RgbImage::decode(&st.last_jpeg)
                && let Ok(png) = img.encode_png()
            {
                st.last_png = png;
            }
            st.notice = Some((false, "已停止实时流，当前定格最后一帧结果。".into()));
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
                format!(
                    "已将当前 {count} 条板栗记录转入历史档案，下一张图片将强制执行跨图 Re-ID 复检。"
                ),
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
        st.last_frame = None;
        st.last_source.clear();
        st.last_png.clear();
        st.last_jpeg.clear();
        st.frame_seq += 1;
        st.notice = Some((false, "已清空全部追踪轨迹、历史档案与坏果锁存记忆。".into()));
    }

    pub fn update_config(&self, mm_per_px: f32, score_threshold: f32) {
        let mut st = lock(&self.state);
        st.mm_per_px = mm_per_px.clamp(0.0, 20.0);
        st.score_threshold = score_threshold.clamp(0.05, 0.95);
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
                "已更新参数：标定 {:.3} mm/px · 检出阈值 {:.2}。",
                st.mm_per_px, st.score_threshold
            ),
        ));
    }

    /// 返回最近一张标注 PNG 字节（静态图／定格图使用）。
    pub fn latest_png(&self) -> Option<Vec<u8>> {
        let st = lock(&self.state);
        if !st.last_png.is_empty() {
            Some(st.last_png.clone())
        } else if !st.last_jpeg.is_empty() {
            RgbImage::decode(&st.last_jpeg)
                .ok()
                .and_then(|img| img.encode_png().ok())
        } else {
            None
        }
    }

    /// 将当前状态序列化为 JSON（供 `/vision/status.json` 与外部集成使用）。
    pub fn status_json(&self) -> String {
        let st = lock(&self.state);
        let records = st
            .tracker
            .as_ref()
            .map(|t| t.records().to_vec())
            .unwrap_or_default();
        serde_json::to_string_pretty(&serde_json::json!({
            "model_ready": self.model_path.is_some(),
            "model_path": self.model_path.as_ref().map(|p| p.display().to_string()),
            "streaming": st.streaming,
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

    /// 将实时 MJPEG 流写出到 HTTP 响应流。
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
                while guard.frame_seq == last_seq && guard.streaming {
                    let (next, _) = self
                        .frame_cond
                        .wait_timeout(guard, Duration::from_secs(2))
                        .unwrap_or_else(|p| p.into_inner());
                    guard = next;
                }
                if guard.frame_seq == last_seq && !guard.streaming {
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
            if !self.is_streaming() {
                break;
            }
        }
        Ok(())
    }

    /// 渲染 `/vision` 主页面（统一工作台外壳 + 左视口与控制坞 + 右无闪烁遥测面板）。
    pub fn render_page(&self, shell_status: &ShellStatus) -> String {
        let (
            streaming,
            stream_desc,
            last_source,
            frame_seq,
            has_image,
            mm_per_px,
            score_threshold,
            notice,
        ) = {
            let mut st = lock(&self.state);
            (
                st.streaming,
                st.stream_desc.clone(),
                st.last_source.clone(),
                st.frame_seq,
                !st.last_png.is_empty() || !st.last_jpeg.is_empty(),
                st.mm_per_px,
                st.score_threshold,
                st.notice.take(),
            )
        };

        let model_label = self
            .model_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "未检测到视觉模型".into());

        let state_pill = if streaming {
            "<span class=\"pill pill-good\"><span class=\"dot pulse\"></span>实时流运行中</span>"
        } else if self.is_ready() {
            "<span class=\"pill pill-accent\"><span class=\"dot good\"></span>模型就绪</span>"
        } else {
            "<span class=\"pill pill-warn\"><span class=\"dot warn\"></span>等待模型</span>"
        };

        let mut html = shell::start(
            "视觉质检 · nncoss Studio",
            false,
            Section::Vision,
            "stage-scroll",
            shell_status,
        );

        html.push_str(&format!(
            "<header class=\"bar\">\
             <div class=\"bar-heading\">\
               <h1>视觉质检工作台</h1>\
               {state_pill}\
               <span class=\"bar-sub\">{} · 标定 {mm_per_px:.2} mm/px</span>\
             </div>\
             <div class=\"bar-actions\">\
               <form method=\"post\" action=\"/vision/archive\"><button class=\"btn-sm\" type=\"submit\" title=\"将活跃轨迹转入历史档案，用于检验跨图片 Re-ID\">归档测 Re-ID</button></form>\
               <form method=\"post\" action=\"/vision/reset\"><button class=\"btn-sm btn-ghost\" type=\"submit\">重置追踪</button></form>\
               <a class=\"action-link btn-sm btn-ghost\" href=\"/vision/status.json\" target=\"_blank\">JSON 遥测</a>\
             </div>\
             </header>\n\
             <main class=\"workspace\">\n",
            escape_html(&model_label),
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
                 可运行 <code>nncoss vision train --out model/chestnut-vision/chestnut-vision-v1.nncoss</code> 生成模型后刷新本页。</div>\n",
            );
        }

        // 左视口 + 右遥测分栏
        let viewport_bar_title = if streaming {
            format!("● LIVE · {}", escape_html(&stream_desc))
        } else if has_image {
            format!("定格帧 · {}", escape_html(&last_source))
        } else {
            "实时监控与标注视口".into()
        };

        let viewport_body = if streaming {
            "<img class=\"viewport-img\" src=\"/vision/stream.mjpg\" alt=\"实时板栗质检标注视频流\">".to_string()
        } else if has_image {
            format!(
                "<img class=\"viewport-img\" src=\"/vision/result.png?v={frame_seq}\" alt=\"板栗质检标注结果\">"
            )
        } else {
            let disabled = if self.is_ready() { "" } else { " disabled" };
            format!(
                "<div class=\"viewport-empty\">\
                   <h3>板栗好坏实时质检 · 持久追踪 · 不可逆坏果锁存</h3>\
                   <p>支持摄像头 / HTTP MJPEG 流 / 图片上传，自动识别好果细类与坏果多标签缺陷，估算三维空间体积与理论重量，并在翻面或跨图复检时持久锁定同一颗板栗。</p>\
                   <div class=\"viewport-actions\">\
                     <form method=\"post\" action=\"/vision/stream/start\">\
                       <input type=\"hidden\" name=\"source\" value=\"demo\">\
                       <input type=\"hidden\" name=\"fps\" value=\"1.5\">\
                       <button class=\"btn-primary\" type=\"submit\"{disabled}>▶ 启动 6 帧好→坏锁存演示流</button>\
                     </form>\
                     <form method=\"post\" action=\"/vision/demo-recheck\">\
                       <button type=\"submit\"{disabled}>⚡ 一键跨图 Re-ID 复检演示</button>\
                     </form>\
                   </div>\
                 </div>"
            )
        };

        let stop_or_quick = if streaming {
            "<form method=\"post\" action=\"/vision/stream/stop\"><button class=\"btn-sm btn-danger\" type=\"submit\">■ 停止实时流</button></form>".to_string()
        } else {
            let disabled = if self.is_ready() { "" } else { " disabled" };
            format!(
                "<div class=\"field-row\">\
                 <form method=\"post\" action=\"/vision/stream/start\">\
                   <input type=\"hidden\" name=\"source\" value=\"demo\">\
                   <input type=\"hidden\" name=\"fps\" value=\"1.5\">\
                   <button class=\"btn-sm btn-primary\" type=\"submit\"{disabled}>▶ 演示流</button>\
                 </form>\
                 <form method=\"post\" action=\"/vision/demo-recheck\">\
                   <button class=\"btn-sm\" type=\"submit\"{disabled}>⚡ 跨图 Re-ID 演示</button>\
                 </form></div>"
            )
        };

        let disabled = if self.is_ready() { "" } else { " disabled" };
        let panel_badge = if streaming {
            "<span class=\"pill pill-good\">1s 自动同步</span>"
        } else {
            "<span class=\"pill\">实时状态</span>"
        };

        html.push_str(&format!(
            "<div class=\"vision-layout\">\n\
               <div class=\"vision-left\">\n\
                 <section class=\"viewport-card\">\n\
                   <div class=\"viewport-bar\"><span>{viewport_bar_title}</span>{stop_or_quick}</div>\n\
                   <div class=\"viewport-stage\">{viewport_body}</div>\n\
                 </section>\n\
                 <div class=\"grid-2\">\n\
                   <section class=\"card\">\n\
                     <div class=\"card-head\"><h2 class=\"card-title\">单图质检与跨图复检</h2><span class=\"pill\">PNG / JPG / BMP</span></div>\n\
                     <p class=\"card-sub\">上传任意板栗图片，立即检测好坏、细类、三维体积与理论重量，并与历史档案库做 Re-ID 比对。</p>\
                     <form class=\"field-grid\" method=\"post\" action=\"/vision/inspect\" enctype=\"multipart/form-data\">\n\
                       <div class=\"file-drop\"><input type=\"file\" name=\"image\" accept=\"image/*\" required{disabled}></div>\n\
                       <label class=\"think\"><input type=\"checkbox\" name=\"archive_before\">先归档活跃轨迹（强制检验跨图 Re-ID）</label>\n\
                       <div class=\"field-row\"><button class=\"btn-primary\" type=\"submit\"{disabled}>上传并质检</button></div>\n\
                     </form>\n\
                   </section>\n\
                   <section class=\"card\">\n\
                     <div class=\"card-head\"><h2 class=\"card-title\">实时视频与摄像头源</h2><span class=\"pill\">纯 Rust MJPEG</span></div>\n\
                     <form class=\"field-grid\" method=\"post\" action=\"/vision/stream/start\">\n\
                       <label class=\"field-label\">输入源类型\n\
                         <select name=\"source\">\n\
                           <option value=\"demo\">内置 6 帧好→坏锁存演示流（零依赖）</option>\n\
                           <option value=\"dir\">本地图片目录循环流</option>\n\
                           <option value=\"mjpeg\">局域网 HTTP MJPEG 摄像头（手机 / ESP32-CAM）</option>\n\
                           <option value=\"camera\">本机摄像头（需系统安装 ffmpeg）</option>\n\
                         </select>\n\
                       </label>\n\
                       <div class=\"field-row\">\n\
                         <label class=\"field-label\">目录路径 / URL / 摄像头序号\n\
                           <input type=\"text\" name=\"target\" placeholder=\"如 tmp/vision_check 或 http://192.168.1.8:8080/video 或 0\">\n\
                         </label>\n\
                         <label class=\"field-label field-narrow\">帧率 FPS\n\
                           <input type=\"number\" name=\"fps\" step=\"0.5\" min=\"0.5\" max=\"30\" value=\"2.0\">\n\
                         </label>\n\
                       </div>\n\
                       <div class=\"field-row\">\n\
                         <button class=\"btn-primary\" type=\"submit\"{disabled}>启动实时监控</button>\n\
                       </div>\n\
                     </form>\n\
                   </section>\n\
                 </div>\n\
                 <section class=\"card\">\n\
                   <div class=\"card-head\"><h2 class=\"card-title\">物理标定与检出灵敏度</h2><span class=\"muted\">用于椭球三轴体积与满果理论重量估算</span></div>\n\
                   <form class=\"field-row\" method=\"post\" action=\"/vision/config\">\n\
                     <label class=\"field-label\">物理比例（mm / px，0 表示仅像素对比）\n\
                       <input type=\"number\" name=\"mm_per_px\" step=\"0.01\" min=\"0\" max=\"20\" value=\"{mm_per_px:.2}\">\n\
                     </label>\n\
                     <label class=\"field-label\">检测置信度阈值（0.05 – 0.95）\n\
                       <input type=\"number\" name=\"score\" step=\"0.05\" min=\"0.05\" max=\"0.95\" value=\"{score_threshold:.2}\">\n\
                     </label>\n\
                     <button type=\"submit\">应用标定</button>\n\
                   </form>\n\
                 </section>\n\
               </div>\n\
               <aside class=\"telemetry-shell\">\n\
                 <div class=\"telemetry-head\"><h2 class=\"card-title\">实时锁定与档案遥测</h2>{panel_badge}</div>\n\
                 <iframe class=\"telemetry-frame\" src=\"/vision/panel\" title=\"视觉质检实时遥测面板\"></iframe>\n\
               </aside>\n\
             </div>\n\
             </main>\n"
        ));
        html.push_str(shell::END);
        html
    }

    /// 渲染 `/vision/panel`（独立内嵌遥测 HTML，流式运行时自动每秒刷新且不干扰左侧 MJPEG 画面）。
    pub fn render_panel(&self) -> String {
        let (streaming, frame, records) = {
            let st = lock(&self.state);
            let recs = st
                .tracker
                .as_ref()
                .map(|t| t.records().to_vec())
                .unwrap_or_default();
            (st.streaming, st.last_frame.clone(), recs)
        };
        let refresh = if streaming {
            "<meta http-equiv=\"refresh\" content=\"1\">\n"
        } else {
            ""
        };
        let mut html = format!(
            "<!doctype html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n\
             <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
             {refresh}<title>质检遥测</title>\n{STYLE}\n</head>\n<body class=\"panel-body\">\n"
        );

        match frame {
            None => {
                html.push_str(
                    "<div class=\"card\">\
                       <div class=\"card-title\">等待第一帧质检数据</div>\
                       <p class=\"card-sub\">点击左侧「启动 6 帧好→坏锁存演示流」、「一键跨图 Re-ID 复检演示」或上传一张板栗图像，此处将实时展示每颗板栗的身份锁存、缺陷置信度与物理尺寸重量。</p>\
                     </div>",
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
                       <div class=\"mini-kpi\"><div class=\"mini-kpi-label\">帧 #{idx} · 速度</div><div class=\"mini-kpi-val\">{fps:.1} <span class=\"muted\">FPS</span></div><div class=\"muted\">{ms:.1} ms</div></div>\
                       <div class=\"mini-kpi kpi-good\"><div class=\"mini-kpi-label\">可见好果</div><div class=\"mini-kpi-val\">{good}</div><div class=\"muted\">共 {vis} 颗</div></div>\
                       <div class=\"mini-kpi kpi-bad\"><div class=\"mini-kpi-label\">坏果锁存</div><div class=\"mini-kpi-val\">{bad}</div><div class=\"muted\">不可逆终态</div></div>\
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

                html.push_str("<div class=\"card-head\"><span class=\"card-title\">当前画面目标</span><span class=\"muted\">按 ID 持续追踪</span></div>\n");
                if fr.objects.is_empty() {
                    html.push_str("<p class=\"muted\">本帧未检出超过阈值的板栗目标。</p>\n");
                } else {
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
                                let tags: String = defects
                                    .iter()
                                    .map(|(k, v)| {
                                        format!(
                                            "<span class=\"pill pill-bad\">{} {:.0}%</span>",
                                            escape_html(k),
                                            v.peak_confidence * 100.0
                                        )
                                    })
                                    .collect();
                                (
                                    "obj-card is-bad",
                                    format!("<span class=\"pill pill-bad\">{badge}</span>"),
                                    if tags.is_empty() {
                                        String::new()
                                    } else {
                                        format!("<div class=\"defect-row\">{tags}</div>")
                                    },
                                )
                            }
                        };

                        let origin_pill = match &obj.match_source {
                            MatchSource::NewInstance => {
                                "<span class=\"pill\">新板栗</span>".to_string()
                            }
                            MatchSource::ContinuousTrack { iou, .. } => format!(
                                "<span class=\"pill pill-info\">连续锁定 IoU={iou:.2}</span>"
                            ),
                            MatchSource::ReIdentified {
                                similarity,
                                previous_last_seen_frame,
                            } => format!(
                                "<span class=\"pill pill-accent\">确认为之前板栗 · Re-ID {:.0}%（上次 F{previous_last_seen_frame}）</span>",
                                similarity * 100.0
                            ),
                        };

                        let geom = match (
                            obj.physical.length_mm,
                            obj.physical.width_mm,
                            obj.physical.thickness_mm,
                            obj.physical.volume_cm3,
                            obj.physical.theoretical_weight_g,
                        ) {
                            (Some(l), Some(w), Some(t), Some(v), Some(wt)) => {
                                let grade = obj.physical.size_grade.as_deref().unwrap_or("-");
                                format!(
                                    "<span>{l:.1}×{w:.1}×{t:.1} mm</span>\
                                     <span>体积 {v:.2} cm³</span>\
                                     <span>理论重 {wt:.2} g</span>\
                                     <span>{} (#{}/{}, {:+.1}%)</span>",
                                    escape_html(grade),
                                    obj.physical.size_rank,
                                    obj.physical.batch_count,
                                    obj.physical.relative_size_pct
                                )
                            }
                            _ => format!(
                                "<span>等效直径 {:.1} px</span><span>排名 #{}/{} ({:+.1}%)</span>",
                                obj.physical.equivalent_diameter_px,
                                obj.physical.size_rank,
                                obj.physical.batch_count,
                                obj.physical.relative_size_pct
                            ),
                        };

                        html.push_str(&format!(
                            "<article class=\"{card_cls}\">\
                               <div class=\"obj-top\">\
                                 <span class=\"obj-id\">板栗 #{}</span>\
                                 {verdict_pill}\
                               </div>\
                               <div class=\"defect-row\">{origin_pill}</div>\
                               {defects_html}\
                               <div class=\"obj-metrics\">{geom}</div>\
                             </article>\n",
                            obj.id
                        ));
                    }
                    html.push_str("</div>\n");
                }
            }
        }

        if !records.is_empty() {
            html.push_str(&render_archive_table(&records));
        }

        html.push_str("</body>\n</html>\n");
        html
    }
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
        "<section class=\"card\">\
           <div class=\"card-head\"><span class=\"card-title\">持久身份档案库</span><span class=\"muted\">跨帧 / 跨图 Re-ID 记忆</span></div>\
           <table><thead><tr><th>ID</th><th>终态判定</th><th>状态</th><th>观测</th></tr></thead><tbody>{rows}</tbody></table>\
         </section>\n"
    )
}

fn sleep_interruptible(duration: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
        let left = deadline.saturating_duration_since(Instant::now());
        thread::sleep(left.min(Duration::from_millis(80)));
    }
}
