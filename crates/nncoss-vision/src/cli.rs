//! `nncoss vision`：板栗／通用实时视觉质检与持久锁定命令行工具。
//!
//! 支持两种运行模式：
//! 1. **图像／序列模式**（`--image a.jpg b.jpg ...`）：逐张检测、锁定并跨图 Re-ID 复检，
//!    可选保存／加载持久档案（`--archive state.json`）与输出标注图片（`--save-vis out/`）；
//! 2. **实时视频／摄像头流模式**（`--stream-rgb WxH` 或 `--stream-mjpeg`）：从标准输入实时读取
//!    连续帧（可配合 `tools/vision_camera.py` 读取本机摄像头或视频文件），每帧输出 JSONL，
//!    并可选启动零 JS 纯 Rust HTTP MJPEG 实时监控服务（`--serve 127.0.0.1:8766`，浏览器或 VLC
//!    直接打开 `http://127.0.0.1:8766/stream.mjpg` 即可实时观看带框／锁存／体积重量的画面）。

use std::fs;
use std::io::{self, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference};

use crate::geometry::ScaleCalibration;
use crate::image::RgbImage;
use crate::model::VisionModel;
use crate::tracker::{
    FrameInspection, InspectionArchive, InspectionTracker, MatchSource, QualityVerdict,
};

const USAGE: &str = "\
用法: nncoss vision --model <模型包或目录> [选项]

实时视觉质检、多目标持久锁定、跨图 Re-ID 复检与不可逆坏果锁存。

输入模式（二选一）:
  --image <路径>...             检测一张或多张图像（支持 PNG/JPEG/BMP/PNM）
  --stream-rgb <W>x<H>          从 stdin 连续读取原始 RGB24 帧（实时摄像头／视频流）
  --stream-mjpeg                从 stdin 连续读取长度前缀 JPEG 帧（u32 小端字节数 + JPEG）

选项:
  --model <路径>                视觉模型包（.nncoss）或目录（默认查找 model/ 下 vision 包）
  --device <cpu|gpu>            运行设备（默认 cpu）
  --gpu                         等价于 --device gpu
  --score <阈值>                覆盖检测置信度阈值（如 0.45）
  --mm-per-px <值>              标定每像素对应的毫米数（启用真实尺寸、空间体积与理论重量）
  --ref-mm <毫米> --ref-px <像素> 通过画面已知参照物标定真实尺度
  --archive <文件>              读取并更新持久板栗档案 JSON（跨图片／跨会话记住 ID 与坏果锁存）
  --reid-each-image             每张图片之间归档活跃轨迹，强制测试跨图 Re-ID（是不是之前的板栗）
  --save-vis <目录>             把带标注框、拟合椭圆、ID 与好坏锁存状态的 PNG 保存到目录
  --serve <host:port>           流模式下启动纯 Rust 实时 MJPEG 监控（/stream.mjpg 与 /status.json）
  --json                        以 JSON / JSONL 输出每帧完整结构化结果
  -h, --help                    显示帮助";

#[derive(Debug)]
struct Args {
    model: Option<PathBuf>,
    images: Vec<PathBuf>,
    stream_rgb: Option<(usize, usize)>,
    stream_mjpeg: bool,
    device: DeviceOptions,
    score: Option<f32>,
    calibration: ScaleCalibration,
    archive: Option<PathBuf>,
    reid_each_image: bool,
    save_vis: Option<PathBuf>,
    serve: Option<String>,
    json: bool,
}

fn parse_dims(s: &str) -> Result<(usize, usize), String> {
    let (w, h) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .ok_or_else(|| format!("无效分辨率 {s}，应为 <宽>x<高>（如 640x480）"))?;
    let w: usize = w.parse().map_err(|_| format!("无效宽度：{w}"))?;
    let h: usize = h.parse().map_err(|_| format!("无效高度：{h}"))?;
    if w == 0 || h == 0 {
        return Err("宽高必须大于 0".into());
    }
    Ok((w, h))
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut model = None;
    let mut images = Vec::new();
    let mut stream_rgb = None;
    let mut stream_mjpeg = false;
    let mut device = DeviceOptions::default();
    let mut score = None;
    let mut mm_per_px = None;
    let mut ref_mm = None;
    let mut ref_px = None;
    let mut archive = None;
    let mut reid_each_image = false;
    let mut save_vis = None;
    let mut serve = None;
    let mut json = false;

    let mut iter = arguments.into_iter().peekable();
    while let Some(arg) = iter.next() {
        let mut next_val = |flag: &str| iter.next().ok_or_else(|| format!("{flag} 缺少参数值"));
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => model = Some(PathBuf::from(next_val("--model")?)),
            "--image" => {
                images.push(PathBuf::from(next_val("--image")?));
                while iter.peek().is_some_and(|s| !s.starts_with('-')) {
                    images.push(PathBuf::from(iter.next().unwrap()));
                }
            }
            "--stream-rgb" => stream_rgb = Some(parse_dims(&next_val("--stream-rgb")?)?),
            "--stream-mjpeg" => stream_mjpeg = true,
            "--gpu" => device.kind = DeviceKind::Gpu,
            "--device" => {
                let d = next_val("--device")?;
                device.kind = match d.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "gpu" => DeviceKind::Gpu,
                    other => return Err(format!("不支持的设备 {other}（可用：cpu、gpu）")),
                };
            }
            "--gpu-preference" => {
                device.preference = GpuPreference::parse(&next_val("--gpu-preference")?)?;
            }
            "--approximate" => device.precision = GpuPrecision::Approximate,
            "--score" => {
                score = Some(
                    next_val("--score")?
                        .parse()
                        .map_err(|_| "--score 必须是浮点数")?,
                );
            }
            "--mm-per-px" => {
                mm_per_px = Some(
                    next_val("--mm-per-px")?
                        .parse()
                        .map_err(|_| "--mm-per-px 必须是正浮点数")?,
                );
            }
            "--ref-mm" => {
                ref_mm = Some(
                    next_val("--ref-mm")?
                        .parse()
                        .map_err(|_| "--ref-mm 必须是正浮点数")?,
                );
            }
            "--ref-px" => {
                ref_px = Some(
                    next_val("--ref-px")?
                        .parse()
                        .map_err(|_| "--ref-px 必须是正浮点数")?,
                );
            }
            "--archive" => archive = Some(PathBuf::from(next_val("--archive")?)),
            "--reid-each-image" => reid_each_image = true,
            "--save-vis" => save_vis = Some(PathBuf::from(next_val("--save-vis")?)),
            "--serve" => serve = Some(next_val("--serve")?),
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("未知选项：{other}（--help 查看用法）"));
            }
            path => images.push(PathBuf::from(path)),
        }
    }

    let calibration = if let Some(s) = mm_per_px {
        if s <= 0.0 {
            return Err("--mm-per-px 必须大于 0".into());
        }
        ScaleCalibration::MmPerPixel { mm_per_px: s }
    } else if let (Some(rm), Some(rp)) = (ref_mm, ref_px) {
        if rm <= 0.0 || rp <= 0.0 {
            return Err("--ref-mm 与 --ref-px 必须大于 0".into());
        }
        ScaleCalibration::ReferenceObject {
            ref_mm: rm,
            ref_px: rp,
        }
    } else {
        ScaleCalibration::PixelsOnly
    };

    if images.is_empty() && stream_rgb.is_none() && !stream_mjpeg {
        return Err("请给出 --image <图片>、--stream-rgb <宽>x<高> 或 --stream-mjpeg".into());
    }

    Ok(Some(Args {
        model,
        images,
        stream_rgb,
        stream_mjpeg,
        device,
        score,
        calibration,
        archive,
        reid_each_image,
        save_vis,
        serve,
        json,
    }))
}

/// 纯 Rust 零 JS 实时 MJPEG + `/status.json` 共享帧广播器。
#[derive(Default)]
struct LiveState {
    seq: u64,
    jpeg: Vec<u8>,
    status_json: String,
}

struct LiveBroadcaster {
    state: Mutex<LiveState>,
    cond: Condvar,
}

impl LiveBroadcaster {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(LiveState::default()),
            cond: Condvar::new(),
        })
    }

    fn publish(&self, jpeg: Vec<u8>, status_json: String) {
        if let Ok(mut guard) = self.state.lock() {
            guard.seq += 1;
            guard.jpeg = jpeg;
            guard.status_json = status_json;
            self.cond.notify_all();
        }
    }

    fn spawn_http(self: &Arc<Self>, addr: &str) -> Result<(), String> {
        let listener =
            TcpListener::bind(addr).map_err(|e| format!("无法监听监控地址 {addr}：{e}"))?;
        let hub = Arc::clone(self);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let hub = Arc::clone(&hub);
                thread::spawn(move || handle_http_client(stream, &hub));
            }
        });
        Ok(())
    }
}

fn handle_http_client(mut stream: TcpStream, hub: &LiveBroadcaster) {
    let mut buf = [0u8; 1024];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req_line = String::from_utf8_lossy(&buf[..n]);
    let path = req_line
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/");

    if path.starts_with("/status.json") {
        let body = hub
            .state
            .lock()
            .map(|s| s.status_json.clone())
            .unwrap_or_else(|_| "{}".into());
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(body.as_bytes());
        return;
    }

    // 默认路径 `/` 与 `/stream.mjpg` 均直接输出标准 MJPEG 视频流（浏览器与 VLC 原生播放，零 JS）
    let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=nncossframe\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
    if stream.write_all(header.as_bytes()).is_err() {
        return;
    }
    let mut last_seq = 0u64;
    loop {
        let frame_bytes = {
            let Ok(mut guard) = hub.state.lock() else {
                return;
            };
            while guard.seq == last_seq {
                let Ok(next) = hub.cond.wait(guard) else {
                    return;
                };
                guard = next;
            }
            last_seq = guard.seq;
            guard.jpeg.clone()
        };
        if frame_bytes.is_empty() {
            continue;
        }
        let part_hdr = format!(
            "--nncossframe\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
            frame_bytes.len()
        );
        if stream.write_all(part_hdr.as_bytes()).is_err()
            || stream.write_all(&frame_bytes).is_err()
            || stream.write_all(b"\r\n").is_err()
            || stream.flush().is_err()
        {
            return;
        }
    }
}

fn print_human(label: &str, frame: &FrameInspection) {
    let fps = if frame.inference_ms > 0.01 {
        1000.0 / frame.inference_ms
    } else {
        0.0
    };
    println!(
        "[帧 #{} | {label}] 推理 {:.1} ms ({:.1} FPS) | 可见 {} 颗（好 {} / 坏锁存 {} / 待确认 {}）| 档案累计 {} 颗（坏锁存 {}）",
        frame.frame_index,
        frame.inference_ms,
        fps,
        frame.summary.visible_total,
        frame.summary.visible_good,
        frame.summary.visible_bad,
        frame.summary.visible_pending,
        frame.summary.archive_total,
        frame.summary.archive_bad_locked,
    );
    for obj in &frame.objects {
        let origin = match &obj.match_source {
            MatchSource::NewInstance => "新板栗".into(),
            MatchSource::ContinuousTrack { iou, .. } => format!("连续锁定(IoU={iou:.2})"),
            MatchSource::ReIdentified {
                similarity,
                previous_last_seen_frame,
            } => format!(
                "确认为之前板栗(Re-ID={:.0}%, 上次帧#{previous_last_seen_frame})",
                similarity * 100.0
            ),
        };
        let quality = match &obj.quality {
            QualityVerdict::Pending {
                good_streak,
                bad_streak,
                ..
            } => format!("待确认(好连{good_streak}/坏连{bad_streak})"),
            QualityVerdict::Good {
                subtype,
                subtype_confidence,
                ..
            } => match subtype {
                Some(s) => format!("好果[{s} {:.0}%]", subtype_confidence * 100.0),
                None => "好果".into(),
            },
            QualityVerdict::Bad {
                defects,
                degraded_from_good,
                ..
            } => {
                let names: Vec<String> = defects
                    .iter()
                    .map(|(k, v)| format!("{k}:{:.0}%", v.peak_confidence * 100.0))
                    .collect();
                let flag = if *degraded_from_good {
                    "由好变坏·永久锁存"
                } else {
                    "坏果·永久锁存"
                };
                format!("{flag}[{}]", names.join(", "))
            }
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
                    "{l:.1}×{w:.1}×{t:.1}mm | 体积 {v:.2}cm³ | 理论重 {wt:.2}g ({grade}, 排名#{}/{}, {:+.1}%)",
                    obj.physical.size_rank,
                    obj.physical.batch_count,
                    obj.physical.relative_size_pct
                )
            }
            _ => format!(
                "等效直径 {:.1}px | 排名#{}/{} ({:+.1}%)",
                obj.physical.equivalent_diameter_px,
                obj.physical.size_rank,
                obj.physical.batch_count,
                obj.physical.relative_size_pct
            ),
        };
        println!("  #{} | {} | {} | {}", obj.id, origin, quality, geom);
    }
}

fn load_archive(path: &Path) -> Result<Option<InspectionArchive>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| format!("读取档案失败：{e}"))?;
    let archive = serde_json::from_str(&text).map_err(|e| format!("解析档案失败：{e}"))?;
    Ok(Some(archive))
}

fn save_archive(path: &Path, archive: &InspectionArchive) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("创建档案目录失败：{e}"))?;
    }
    let text = serde_json::to_string_pretty(archive).map_err(|e| format!("序列化档案失败：{e}"))?;
    fs::write(path, text).map_err(|e| format!("写入档案失败：{e}"))
}

fn run(args: Args) -> Result<(), String> {
    let model_path = match args.model {
        Some(p) => p,
        None => crate::find_model(Path::new("model"))
            .ok_or("未指定 --model，且 model/ 下未找到视觉模型包（kind=vision）")?,
    };
    let device = Device::open_with(&args.device)?;
    let model = VisionModel::from_path(&model_path)?.on_device(device);
    let cfg = model.config().clone();
    let mut tracker = InspectionTracker::new(cfg.latch, cfg.physical, args.calibration);

    if let Some(archive_path) = &args.archive
        && let Some(archive) = load_archive(archive_path)?
    {
        tracker.import_archive(archive);
    }
    if let Some(dir) = &args.save_vis {
        fs::create_dir_all(dir).map_err(|e| format!("创建标注输出目录失败：{e}"))?;
    }

    let broadcaster = if let Some(addr) = &args.serve {
        let hub = LiveBroadcaster::new();
        hub.spawn_http(addr)?;
        eprintln!(
            "nncoss vision 实时监控已启动：http://{addr}/stream.mjpg  (状态: http://{addr}/status.json)"
        );
        Some(hub)
    } else {
        None
    };

    let process_frame = |tracker: &mut InspectionTracker,
                         label: &str,
                         img: RgbImage,
                         save_stem: Option<&str>|
     -> Result<(), String> {
        let det = model.detect(&img, args.score)?;
        let frame = tracker.step(&det.observations, det.inference_ms);
        let json_line =
            serde_json::to_string(&frame).map_err(|e| format!("序列化帧结果失败：{e}"))?;
        if args.json {
            println!("{json_line}");
        } else {
            print_human(label, &frame);
        }
        if args.save_vis.is_some() || broadcaster.is_some() {
            let annotated = img.render_overlay(&frame);
            if let Some(dir) = &args.save_vis {
                let stem = save_stem.unwrap_or("frame");
                let out_path = dir.join(format!("{stem}_f{:05}.png", frame.frame_index));
                fs::write(&out_path, annotated.encode_png()?)
                    .map_err(|e| format!("写出标注图失败：{e}"))?;
            }
            if let Some(hub) = &broadcaster {
                let jpeg = annotated.encode_jpeg(82)?;
                hub.publish(jpeg, json_line);
            }
        }
        Ok(())
    };

    if !args.images.is_empty() {
        for (idx, path) in args.images.iter().enumerate() {
            if args.reid_each_image && idx > 0 {
                tracker.archive_active_tracks();
            }
            let bytes =
                fs::read(path).map_err(|e| format!("读取图像 {} 失败：{e}", path.display()))?;
            let img = RgbImage::decode(&bytes)?;
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
            process_frame(&mut tracker, &path.display().to_string(), img, Some(stem))?;
        }
    } else if let Some((w, h)) = args.stream_rgb {
        let frame_bytes = w * h * 3;
        let mut reader = BufReader::new(io::stdin().lock());
        let mut buf = vec![0u8; frame_bytes];
        loop {
            match reader.read_exact(&mut buf) {
                Ok(()) => {
                    let img = RgbImage::new(w, h, buf.clone())?;
                    process_frame(&mut tracker, "stream-rgb", img, None)?;
                }
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("读取 RGB 流失败：{e}")),
            }
        }
    } else if args.stream_mjpeg {
        let mut reader = BufReader::new(io::stdin().lock());
        let mut len_buf = [0u8; 4];
        loop {
            match reader.read_exact(&mut len_buf) {
                Ok(()) => {
                    let len = u32::from_le_bytes(len_buf) as usize;
                    if len == 0 || len > 32 * 1024 * 1024 {
                        return Err(format!("无效 MJPEG 帧长度：{len}"));
                    }
                    let mut jpg = vec![0u8; len];
                    reader
                        .read_exact(&mut jpg)
                        .map_err(|e| format!("读取 MJPEG 帧体失败：{e}"))?;
                    let img = RgbImage::decode(&jpg)?;
                    process_frame(&mut tracker, "stream-mjpeg", img, None)?;
                }
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("读取 MJPEG 流头失败：{e}")),
            }
        }
    }

    if let Some(archive_path) = &args.archive {
        save_archive(archive_path, &tracker.export_archive())?;
    }
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    match parse(arguments) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("nncoss vision：{err}");
                ExitCode::from(2)
            }
        },
        Err(err) => {
            eprintln!("nncoss vision：{err}");
            ExitCode::from(2)
        }
    }
}
