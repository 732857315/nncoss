//! `nncoss vision`：纯 Rust 实时视觉质检、持久锁定、本地训练与端到端验收命令行工具（零 Python）。
//!
//! 子命令与模式：
//! 1. **实时质检与追踪**（默认）：支持 `--image`、`--dir`（按帧率播放图片目录）、
//!    `--mjpeg-url`（纯 Rust 读取任意 IP 摄像头／手机 MJPEG 流）、`--camera` / `--video`
//!    （直接调用系统 ffmpeg 抓取本机摄像头或视频文件）、`--stream-rgb` / `--stream-mjpeg`，
//!    可选启动纯 Rust 零 JS 实时 HTTP MJPEG 监控（`--serve 127.0.0.1:8766`）；
//! 2. **`nncoss vision train`**：100% 纯 Rust 训练或微调多任务视觉模型并直接写出原生 `.nncoss`；
//! 3. **`nncoss vision verify`**：100% 纯 Rust 闭环验收（6 帧追踪、由好变坏永久锁存、翻回好面
//!    不回退、跨图 Re-ID、空间体积／理论重量与可选 Vulkan GPU 0-ULP 逐位对拍）。

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference};

use crate::config::{CropArch, DetectorArch};
use crate::geometry::ScaleCalibration;
use crate::image::RgbImage;
use crate::model::{VisionModel, verify_f32_slice_bit_exact, verify_observations_bit_exact};
use crate::self_train::{OnlineSelfTrainConfig, ProductionSelfTrainer};
use crate::tracker::{
    FrameInspection, InspectionArchive, InspectionTracker, MatchSource, QualityVerdict,
};
use crate::train::{TrainOptions, build_verify_frames, train_vision};

const USAGE: &str = "\
用法:
  nncoss vision [选项]                         实时质检、持久锁定、跨图 Re-ID、JEPA 追踪与产线实时自训练
  nncoss vision train [训练选项]               纯 Rust 训练／微调（支持 RF-DETR/DINOv2/JEPA/无标注自训练）
  nncoss vision self-train [自训练选项]        纯 Rust 基于已有模型执行双轨 JEPA 融合与无标注半监督自训练
  nncoss vision verify --model <路径> [--gpu]  纯 Rust 端到端闭环验收（追踪/不可逆锁存/Re-ID/GPU）
  nncoss vision bench [选项]                   可复现视觉基准（首帧/预热/P50/P95/FPS/峰值 RSS）

质检输入模式（任选其一）:
  --image <路径>...             检测一张或多张图像（支持 PNG/JPEG/BMP/PNM）
  --dir <目录>                  按文件名顺序流式播放图片目录（可配 --fps 与 --loop）
  --mjpeg-url <http://...>      纯 Rust 直连 HTTP MJPEG 摄像头流（如手机 IP 摄像头 / ESP32-CAM）
  --camera <设备>               通过系统 ffmpeg 抓取本机摄像头（macOS 如 0，Linux 如 /dev/video0）
  --video <文件>                通过系统 ffmpeg 解码本地视频文件（mp4/mov/mkv 等）
  --stream-rgb <W>x<H>          从 stdin 连续读取原始 RGB24 帧
  --stream-mjpeg                从 stdin 连续读取长度前缀 JPEG 帧（u32 小端长度 + JPEG）

质检选项:
  --model <路径>                视觉模型包（.nncoss）或目录（默认查找 model/ 下 vision 包）
  --device <cpu|gpu>            运行设备（默认 cpu）；--gpu 为快捷方式
  --approximate                 允许近似浮点舍入与 FMA 融合（CPU/GPU 进一步提速，不强制 0-ULP）
  --gpu-preference <d|i>        GPU 偏好：discrete（独立显卡，默认）或 integrated（集成显卡）
  --score <阈值>                覆盖检测置信度阈值（如 0.45）
  --size <W>x<H>                --camera / --video 抓取分辨率（默认 640x480）
  --fps <帧率>                  --dir / --camera 的目标帧率（默认 20）
  --loop                        --dir 模式下循环播放
  --mm-per-px <值>              标定每像素对应的毫米数（启用真实尺寸、空间体积与理论重量）
  --ref-mm <毫米> --ref-px <像素> 通过画面已知参照物标定真实尺度
  --archive <文件>              读取并更新持久板栗档案 JSON（跨图片／跨会话记住 ID 与坏果锁存）
  --reid-each-image             每张图片之间归档活跃轨迹，强制测试跨图 Re-ID（是不是之前的板栗）
  --save-vis <目录>             保存带标注框、拟合椭圆、ID 与好坏锁存状态的 PNG
  --serve <host:port>           启动独立实时监控页（/ 暗色监控页、/stream.mjpg 与 /status.json；
                                日常多模态使用推荐直接启动统一工作台 `nncoss web`，访问 /vision）
  --self-train                  开启产线实时后台自训练（无感采集高置信/滚转轨迹 → 影子门控 → 原子热切换）
  --self-train-dir <目录>       实时自训练快照与账本目录（默认 tmp/vision-selftrain）
  --self-train-every <样本数>   每累计多少条产线样本自动触发后台进化一轮（默认 24）
  --json                        以 JSON / JSONL 输出每帧完整结构化结果
  -h, --help                    显示帮助";

const TRAIN_USAGE: &str = "\
用法: nncoss vision train [选项]

100% 纯 Rust 训练或微调多任务视觉质检模型，训练结束自动折叠 Conv+BN 并直接写出原生 .nncoss。

选项:
  --out <文件>                  输出 .nncoss 路径（默认 model/chestnut-vision/chestnut-vision-v1.nncoss）
  --arch <cnn-fpn|rf-detr>      一阶段检测架构（默认 cnn-fpn；可选 rf-detr 无 NMS DINOv2+Deformable DETR）
  --crop-arch <cnn|dinov2>      二阶段高分精分类架构（默认 cnn；可选 dinov2 共享主干补丁 MIL）
  --dinov2 <目录>               预训练 Apache-2.0 DINOv2 权重目录（如 facebook/dinov2-with-registers-small）
  --unfreeze-dino <层数>        二阶段微调时解冻 DINOv2 末 N 层 Transformer 块（默认 0 冻结）
  --d-model <维度>              RF-DETR 投影与解码器隐藏维（默认 192，支持 192/256 等 8 的倍数）
  --queries <数量>              RF-DETR 解码器目标查询数（默认 100）
  --dec-layers <层数>           RF-DETR Deformable DETR 解码层数（默认 3）
  --input-size <像素>           一阶段检测输入正方形边长（CNN 需为 16 倍数，RF-DETR 需为 2×patch_size 倍数）
  --crop-size <像素>            可选内置二阶段原图高分裁剪精分类输入边长（0 关闭，如 96 开启双池化精分类级）
  --crop-steps <步数>           二阶段高分精分类训练步数（默认 0，开启 --crop-size 时自动 600 步）
  --steps <步数>                一阶段检测训练步数（默认 240）
  --batch <大小>                每步批大小（偶数，成对视角对比，默认 8）
  --lr <学习率>                 初始学习率（默认 0.003，余弦退火）
  --seed <种子>                 随机种子（默认 42）
  --dataset <目录>              用户实拍单果分类目录（支持 good/<细类>/*.jpg 与 bad/<缺陷>/*.jpg）
  --val-dataset <目录>          可选外部单果分类验证集目录（用于二阶段精分类留出评估）
  --yolo-dir <目录>             YOLO 格式真实整图框标注目录（images/*.jpg + labels/*.txt，0..好果类，其余为坏果类）
  --val-yolo-dir <目录>         可选外部 YOLO 验证集目录（传入时 --yolo-dir 100% 用于训练，不再随机切分）
  --crops <目录>                实拍板栗壳面裁剪目录（用于融合真实壳面纹理）
  --resume <模型.nncoss>        从已有 .nncoss 模型包加载权重继续微调
  --jepa                        启用双轨 JEPA 世界模型融合（空间 Patch-JEPA 异常残差 + 时序 OT-JEPA 追踪预测）
  --jepa-steps <步数>           JEPA 世界模型训练步数（默认 480）
  --unlabeled-dir <目录>        无标注产线图像目录（自动执行双向翻转 TTA 伪标签筛选 + 锚定回放 + 影子门控）
  --seq-dir <目录>              无标注连续视频帧目录（自动提取运动轨迹训练时序 OT-JEPA 世界模型）
  --self-train-rounds <轮数>    半监督自训练轮数（默认 1）
  --gpu                         启用 Vulkan GPU 矩阵乘卸载（0-ULP 逐位一致）
  --device <cpu|gpu|hybrid>     指定训练计算设备（默认 cpu）
  --gpu-preference <策略>       GPU 选卡策略（discrete|integrated|any）
  -h, --help                    显示帮助";

const VERIFY_USAGE: &str = "\
用法: nncoss vision verify [--model <路径>] [--gpu] [--save-vis <目录>]
      nncoss vision verify --model <路径> --gpu --parity-dir <目录> [--expect-min <目标数>] [--score <阈值>]
      nncoss vision verify --model <路径> --gpu --parity-image <图>... [--expect-min <目标数>] [--score <阈值>]

纯 Rust 执行板栗质检全链路验收：
1. 默认模式：在合成 6 帧序列上验证 CPU 追踪/锁存/Re-ID/物理测量，并标清模型、设备与首帧/稳态耗时；
   传 --gpu 时同时对拍金字塔与完整 detect() 原始 IEEE-754 位级一致性并单列 GPU 耗时；
2. --parity-dir / --parity-image 模式：在真实多图上逐图核对 CPU Exact 与 GPU Exact 完整观测的原始 f32 位级一致。";

#[derive(Debug)]
enum InputMode {
    Images(Vec<PathBuf>),
    Dir {
        path: PathBuf,
        fps: f32,
        loop_forever: bool,
    },
    MjpegUrl(String),
    Camera {
        device: String,
        size: (usize, usize),
        fps: f32,
    },
    Video {
        path: PathBuf,
        size: (usize, usize),
    },
    StreamRgb(usize, usize),
    StreamMjpeg,
}

#[derive(Debug)]
struct InspectArgs {
    model: Option<PathBuf>,
    input: InputMode,
    device: DeviceOptions,
    score: Option<f32>,
    calibration: ScaleCalibration,
    archive: Option<PathBuf>,
    reid_each_image: bool,
    save_vis: Option<PathBuf>,
    serve: Option<String>,
    self_train: bool,
    self_train_dir: PathBuf,
    self_train_every: usize,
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

fn parse_inspect(arguments: Vec<String>) -> Result<Option<InspectArgs>, String> {
    let mut model = None;
    let mut images = Vec::new();
    let mut dir_path = None;
    let mut mjpeg_url = None;
    let mut camera = None;
    let mut video = None;
    let mut stream_rgb = None;
    let mut stream_mjpeg = false;
    let mut size = (640usize, 480usize);
    let mut fps = 20.0f32;
    let mut loop_forever = false;
    let mut device = DeviceOptions::default();
    let mut score = None;
    let mut mm_per_px = None;
    let mut ref_mm = None;
    let mut ref_px = None;
    let mut archive = None;
    let mut reid_each_image = false;
    let mut save_vis = None;
    let mut serve = None;
    let mut self_train = false;
    let mut self_train_dir = PathBuf::from("tmp/vision-selftrain");
    let mut self_train_every = 24usize;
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
            "--dir" => dir_path = Some(PathBuf::from(next_val("--dir")?)),
            "--mjpeg-url" => mjpeg_url = Some(next_val("--mjpeg-url")?),
            "--camera" => camera = Some(next_val("--camera")?),
            "--video" => video = Some(PathBuf::from(next_val("--video")?)),
            "--stream-rgb" => stream_rgb = Some(parse_dims(&next_val("--stream-rgb")?)?),
            "--stream-mjpeg" => stream_mjpeg = true,
            "--size" => size = parse_dims(&next_val("--size")?)?,
            "--fps" => {
                fps = next_val("--fps")?
                    .parse()
                    .map_err(|_| "--fps 必须是正浮点数")?;
            }
            "--loop" => loop_forever = true,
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
                let v: f32 = next_val("--score")?
                    .parse()
                    .map_err(|_| "--score 必须是浮点数")?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err("--score 必须在 0.0 到 1.0 之间".into());
                }
                score = Some(v);
            }
            "--mm-per-px" => {
                let v: f32 = next_val("--mm-per-px")?
                    .parse()
                    .map_err(|_| "--mm-per-px 必须是正浮点数")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--mm-per-px 必须是大于 0 的有限浮点数".into());
                }
                mm_per_px = Some(v);
            }
            "--ref-mm" => {
                let v: f32 = next_val("--ref-mm")?
                    .parse()
                    .map_err(|_| "--ref-mm 必须是正浮点数")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--ref-mm 必须是大于 0 的有限浮点数".into());
                }
                ref_mm = Some(v);
            }
            "--ref-px" => {
                let v: f32 = next_val("--ref-px")?
                    .parse()
                    .map_err(|_| "--ref-px 必须是正浮点数")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--ref-px 必须是大于 0 的有限浮点数".into());
                }
                ref_px = Some(v);
            }
            "--archive" => archive = Some(PathBuf::from(next_val("--archive")?)),
            "--reid-each-image" => reid_each_image = true,
            "--save-vis" => save_vis = Some(PathBuf::from(next_val("--save-vis")?)),
            "--serve" => serve = Some(next_val("--serve")?),
            "--self-train" => self_train = true,
            "--self-train-dir" => {
                self_train_dir = PathBuf::from(next_val("--self-train-dir")?);
                self_train = true;
            }
            "--self-train-every" => {
                self_train_every = next_val("--self-train-every")?
                    .parse::<usize>()
                    .map_err(|_| "--self-train-every 必须是正整数")?
                    .max(4);
                self_train = true;
            }
            "--json" => json = true,
            other if other.starts_with('-') => {
                return Err(format!("未知选项：{other}（--help 查看用法）"));
            }
            path => images.push(PathBuf::from(path)),
        }
    }

    let calibration = if let Some(s) = mm_per_px {
        ScaleCalibration::MmPerPixel { mm_per_px: s }
    } else if ref_mm.is_some() || ref_px.is_some() {
        match (ref_mm, ref_px) {
            (Some(rm), Some(rp)) => ScaleCalibration::ReferenceObject {
                ref_mm: rm,
                ref_px: rp,
            },
            _ => return Err("--ref-mm 与 --ref-px 必须同时给出".into()),
        }
    } else {
        ScaleCalibration::PixelsOnly
    };
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        return Err("--fps 必须是大于 0 的有限浮点数".into());
    };

    let input = if !images.is_empty() {
        InputMode::Images(images)
    } else if let Some(path) = dir_path {
        InputMode::Dir {
            path,
            fps: fps.max(0.2),
            loop_forever,
        }
    } else if let Some(url) = mjpeg_url {
        InputMode::MjpegUrl(url)
    } else if let Some(dev) = camera {
        InputMode::Camera {
            device: dev,
            size,
            fps: fps.max(1.0),
        }
    } else if let Some(path) = video {
        InputMode::Video { path, size }
    } else if let Some((w, h)) = stream_rgb {
        InputMode::StreamRgb(w, h)
    } else if stream_mjpeg {
        InputMode::StreamMjpeg
    } else {
        return Err(
            "请给出输入源：--image、--dir、--mjpeg-url、--camera、--video、--stream-rgb 或 --stream-mjpeg"
                .into(),
        );
    };

    Ok(Some(InspectArgs {
        model,
        input,
        device,
        score,
        calibration,
        archive,
        reid_each_image,
        save_vis,
        serve,
        self_train,
        self_train_dir,
        self_train_every,
        json,
    }))
}

fn run_train_cli(arguments: Vec<String>) -> Result<(), String> {
    let mut opts = TrainOptions::default();
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        let mut val = |flag: &str| iter.next().ok_or_else(|| format!("{flag} 缺少参数值"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{TRAIN_USAGE}");
                return Ok(());
            }
            "--out" => opts.output = PathBuf::from(val("--out")?),
            "--arch" => {
                let a = val("--arch")?;
                opts.detector_arch = match a.as_str() {
                    "cnn-fpn" | "cnn_fpn" | "cnn" => DetectorArch::CnnFpn,
                    "rf-detr" | "rf_detr" | "rfdetr" => DetectorArch::RfDetr,
                    other => {
                        return Err(format!(
                            "不支持的检测架构 {other}（可用：cnn-fpn、rf-detr）"
                        ));
                    }
                };
            }
            "--crop-arch" => {
                let a = val("--crop-arch")?;
                opts.crop_arch = match a.as_str() {
                    "cnn" => CropArch::Cnn,
                    "dinov2" | "dino" => CropArch::Dinov2,
                    other => {
                        return Err(format!("不支持的精分类架构 {other}（可用：cnn、dinov2）"));
                    }
                };
            }
            "--dinov2" => opts.dinov2_dir = Some(PathBuf::from(val("--dinov2")?)),
            "--d-model" => {
                opts.d_model = val("--d-model")?
                    .parse()
                    .map_err(|_| "--d-model 必须是正整数")?;
            }
            "--queries" => {
                opts.num_queries = val("--queries")?
                    .parse()
                    .map_err(|_| "--queries 必须是正整数")?;
            }
            "--dec-layers" => {
                opts.dec_layers = val("--dec-layers")?
                    .parse()
                    .map_err(|_| "--dec-layers 必须是正整数")?;
            }
            "--input-size" => {
                opts.input_size = val("--input-size")?
                    .parse()
                    .map_err(|_| "--input-size 必须是整数")?;
                opts.input_size_explicit = true;
            }
            "--crop-size" => {
                opts.crop_size = val("--crop-size")?
                    .parse()
                    .map_err(|_| "--crop-size 必须是整数")?;
            }
            "--crop-steps" => {
                opts.crop_steps = val("--crop-steps")?
                    .parse()
                    .map_err(|_| "--crop-steps 必须是整数")?;
            }
            "--unfreeze-dino" => {
                opts.unfreeze_dino_blocks = val("--unfreeze-dino")?
                    .parse()
                    .map_err(|_| "--unfreeze-dino 必须是整数")?;
            }
            "--steps" => {
                opts.steps = val("--steps")?
                    .parse()
                    .map_err(|_| "--steps 必须是正整数")?;
            }
            "--batch" => {
                opts.batch_size = val("--batch")?
                    .parse()
                    .map_err(|_| "--batch 必须是正整数")?;
            }
            "--lr" => {
                opts.lr = val("--lr")?.parse().map_err(|_| "--lr 必须是浮点数")?;
            }
            "--seed" => {
                opts.seed = val("--seed")?.parse().map_err(|_| "--seed 必须是整数")?;
            }
            "--dataset" => opts.dataset_dir = Some(PathBuf::from(val("--dataset")?)),
            "--val-dataset" => opts.val_dataset_dir = Some(PathBuf::from(val("--val-dataset")?)),
            "--yolo-dir" => opts.yolo_dir = Some(PathBuf::from(val("--yolo-dir")?)),
            "--val-yolo-dir" => opts.val_yolo_dir = Some(PathBuf::from(val("--val-yolo-dir")?)),
            "--crops" => opts.crops_dir = Some(PathBuf::from(val("--crops")?)),
            "--resume" => opts.resume = Some(PathBuf::from(val("--resume")?)),
            "--jepa" => opts.enable_jepa = true,
            "--jepa-steps" => {
                opts.jepa_steps = val("--jepa-steps")?
                    .parse()
                    .map_err(|_| "--jepa-steps 必须是整数")?;
                opts.enable_jepa = true;
            }
            "--unlabeled-dir" => opts.unlabeled_dir = Some(PathBuf::from(val("--unlabeled-dir")?)),
            "--seq-dir" => opts.seq_dir = Some(PathBuf::from(val("--seq-dir")?)),
            "--self-train-rounds" => {
                opts.self_train_rounds = val("--self-train-rounds")?
                    .parse()
                    .map_err(|_| "--self-train-rounds 必须是正整数")?;
            }
            "--gpu" => opts.device.kind = DeviceKind::Gpu,
            "--device" => {
                let d = val("--device")?;
                opts.device.kind = match d.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "gpu" => DeviceKind::Gpu,
                    "hybrid" => DeviceKind::Hybrid,
                    other => {
                        return Err(format!(
                            "不支持的训练设备 {other}（可用：cpu、gpu、hybrid）"
                        ));
                    }
                };
            }
            "--gpu-preference" => {
                opts.device.preference = GpuPreference::parse(&val("--gpu-preference")?)?;
            }
            "--approximate" => {
                opts.device.precision = GpuPrecision::Approximate;
            }
            other => return Err(format!("vision train 未知选项：{other}")),
        }
    }
    let report = train_vision(&opts)?;
    println!(
        "纯 Rust 训练完成（{:.1} s）：{}（{} 字节）| 好/坏 {:.1}% | 好果细类 {:.1}% | 坏果细类 F1 {:.1}% | Re-ID {:.3} vs {:.3}",
        report.elapsed_secs,
        report.packed.path.display(),
        report.packed.bytes,
        report.good_bad_acc * 100.0,
        report.good_subtype_acc * 100.0,
        report.bad_defect_f1 * 100.0,
        report.reid_pos_sim,
        report.reid_neg_sim,
    );
    Ok(())
}

fn run_bench_cli(arguments: Vec<String>) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut device_opts = DeviceOptions::default();
    let mut warmup = 3usize;
    let mut iters = 30usize;
    let mut score_override: Option<f32> = None;
    let mut json_out = false;
    let mut out_path: Option<PathBuf> = None;
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "用法: nncoss vision bench --model <路径> --image <路径> [--device cpu|gpu] [--approximate] [--warmup 3] [--iters 30] [--score 阈值] [--out 文件] [--json]"
                );
                return Ok(());
            }
            "--model" => model_path = Some(PathBuf::from(iter.next().ok_or("--model 缺少路径")?)),
            "--image" => image_path = Some(PathBuf::from(iter.next().ok_or("--image 缺少路径")?)),
            "--gpu" => device_opts.kind = DeviceKind::Gpu,
            "--device" => {
                let d = iter.next().ok_or("--device 缺少值")?;
                device_opts.kind = match d.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "gpu" => DeviceKind::Gpu,
                    other => return Err(format!("不支持的设备 {other}")),
                };
            }
            "--gpu-preference" => {
                device_opts.preference =
                    GpuPreference::parse(&iter.next().ok_or("--gpu-preference 缺少值")?)?;
            }
            "--approximate" => device_opts.precision = GpuPrecision::Approximate,
            "--warmup" => {
                warmup = iter
                    .next()
                    .ok_or("--warmup 缺少值")?
                    .parse()
                    .map_err(|_| "--warmup 需为非负整数")?;
            }
            "--iters" => {
                iters = iter
                    .next()
                    .ok_or("--iters 缺少值")?
                    .parse()
                    .map_err(|_| "--iters 需为正整数")?;
            }
            "--score" => {
                score_override = Some(
                    iter.next()
                        .ok_or("--score 缺少值")?
                        .parse()
                        .map_err(|_| "--score 需为浮点数")?,
                );
            }
            "--out" => out_path = Some(PathBuf::from(iter.next().ok_or("--out 缺少路径")?)),
            "--json" => json_out = true,
            other => return Err(format!("vision bench 未知选项：{other}")),
        }
    }
    let model_path = model_path.ok_or("缺少 --model")?;
    let image_path = image_path.ok_or("缺少 --image")?;
    if iters == 0 {
        return Err("--iters 必须大于 0".into());
    }
    let img_bytes = fs::read(&image_path).map_err(|e| format!("读取图像失败：{e}"))?;
    let img = RgbImage::decode(&img_bytes)?;
    let device_kind = match device_opts.kind {
        DeviceKind::Cpu => "cpu",
        DeviceKind::Gpu => "gpu",
        DeviceKind::Hybrid => "hybrid",
    };
    let precision = match device_opts.precision {
        GpuPrecision::Exact => "exact",
        GpuPrecision::Approximate => "approximate",
    };
    let model = VisionModel::from_path(&model_path)?.on_device_options(&device_opts)?;
    let device_name = model.device().name().to_string();
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let image_name = image_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let threads = nncoss_core::pool::threads();

    let total = 1 + warmup + iters;
    let mut cold_ms = 0.0;
    let mut steady = Vec::with_capacity(iters);
    let mut objects = 0usize;
    for i in 0..total {
        let det = model.detect(&img, score_override)?;
        if i == 0 {
            cold_ms = det.inference_ms;
            objects = det.observations.len();
        } else if i > warmup {
            steady.push(det.inference_ms);
        }
    }
    let mut sorted = steady.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let idx = (sorted.len() - 1) as f64 * (p / 100.0);
        let lo = idx.floor() as usize;
        let hi = idx.ceil() as usize;
        let f = idx - lo as f64;
        sorted[lo] * (1.0 - f) + sorted[hi] * f
    };
    let p50 = pct(50.0);
    let p95 = pct(95.0);
    let mean = steady.iter().sum::<f64>() / steady.len() as f64;
    let var = if steady.len() > 1 {
        steady.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (steady.len() - 1) as f64
    } else {
        0.0
    };
    let std = var.sqrt();
    let cv = if mean > 0.0 { std / mean } else { 0.0 };
    let rss_mb = nncoss_core::mem::peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0));
    let payload = serde_json::json!({
        "kind": "vision",
        "key": format!("vision|{model_name}|{image_name}|{device_kind}|{precision}|t{threads}"),
        "model": model_name,
        "image": image_name,
        "device": device_kind,
        "device_name": device_name,
        "precision": precision,
        "threads": threads,
        "warmup": warmup,
        "iters": iters,
        "objects": objects,
        "cold_ms": cold_ms,
        "p50_ms": p50,
        "p95_ms": p95,
        "mean_ms": mean,
        "std_ms": std,
        "cv": cv,
        "fps_p50": if p50 > 0.0 { 1000.0 / p50 } else { 0.0 },
        "fps_mean": if mean > 0.0 { 1000.0 / mean } else { 0.0 },
        "peak_rss_mb": rss_mb,
        "samples_ms": steady,
    });
    let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
        }
        fs::write(&p, format!("{text}\n")).map_err(|e| format!("写入结果失败：{e}"))?;
    }
    if json_out {
        println!("{text}");
    } else {
        println!(
            "[vision bench] 模型={model_name} | 图={image_name} ({objects} 颗) | 设备={device_name} ({precision}, {threads}T) | 首帧={cold_ms:.2}ms | P50={p50:.2}ms ({:.2} FPS) | P95={p95:.2}ms | 均值={mean:.2}ms (CV={:.1}%) | 峰值RSS={}",
            if p50 > 0.0 { 1000.0 / p50 } else { 0.0 },
            cv * 100.0,
            rss_mb.map_or("-".into(), |m| format!("{m:.1} MiB")),
        );
    }
    Ok(())
}

fn run_verify_cli(arguments: Vec<String>) -> Result<(), String> {
    let mut model_path = None;
    let mut check_gpu = false;
    let mut save_vis: Option<PathBuf> = None;
    let mut parity_images: Vec<PathBuf> = Vec::new();
    let mut parity_dir: Option<PathBuf> = None;
    let mut expect_min: usize = 1;
    let mut score_override: Option<f32> = None;
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{VERIFY_USAGE}");
                return Ok(());
            }
            "--model" => {
                model_path = Some(PathBuf::from(iter.next().ok_or("--model 缺少路径")?));
            }
            "--gpu" => check_gpu = true,
            "--save-vis" => {
                save_vis = Some(PathBuf::from(iter.next().ok_or("--save-vis 缺少目录")?));
            }
            "--parity-dir" => {
                parity_dir = Some(PathBuf::from(iter.next().ok_or("--parity-dir 缺少目录")?));
            }
            "--parity-image" => {
                parity_images.push(PathBuf::from(iter.next().ok_or("--parity-image 缺少路径")?));
            }
            "--expect-min" => {
                expect_min = iter
                    .next()
                    .ok_or("--expect-min 缺少数量")?
                    .parse::<usize>()
                    .map_err(|_| "--expect-min 需为非负整数")?;
            }
            "--score" => {
                score_override = Some(
                    iter.next()
                        .ok_or("--score 缺少阈值")?
                        .parse::<f32>()
                        .map_err(|_| "--score 需为浮点阈值")?,
                );
            }
            other => return Err(format!("vision verify 未知选项：{other}")),
        }
    }
    let model_path = match model_path {
        Some(p) => p,
        None => crate::find_model(Path::new("model"))
            .ok_or("未指定 --model，且 model/ 下未找到视觉模型包（kind=vision）")?,
    };
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");

    if let Some(dir) = parity_dir {
        let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
            .map_err(|e| format!("读取对拍目录 {} 失败：{e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "jpg" | "jpeg" | "png" | "bmp" | "ppm"
                    )
                })
            })
            .collect();
        entries.sort();
        parity_images.extend(entries);
    }

    if !parity_images.is_empty() {
        let cpu_model = VisionModel::from_path(&model_path)?;
        let gpu = Device::gpu()?;
        let gpu_name = gpu.name().to_string();
        let gpu_model = VisionModel::from_path(&model_path)?.on_device(gpu);
        let mut total_objs = 0usize;
        let mut non_empty_imgs = 0usize;
        let mut total_fields = 0usize;
        let mut total_ftz = 0usize;
        let mut cpu_ms = Vec::with_capacity(parity_images.len());
        let mut gpu_ms = Vec::with_capacity(parity_images.len());
        for (idx, path) in parity_images.iter().enumerate() {
            let bytes = fs::read(path)
                .map_err(|e| format!("读取第 {} 张图 {} 失败：{e}", idx + 1, path.display()))?;
            let img = RgbImage::decode(&bytes)
                .map_err(|e| format!("解码第 {} 张图 {} 失败：{e}", idx + 1, path.display()))?;
            let c = cpu_model.detect(&img, score_override)?;
            let g = gpu_model.detect(&img, score_override)?;
            let (fields, ftz) = verify_observations_bit_exact(0, &c.observations, &g.observations)
                .map_err(|e| format!("图像 {} 对拍失败：{e}", path.display()))?;
            if !c.observations.is_empty() {
                non_empty_imgs += 1;
            }
            total_objs += c.observations.len();
            total_fields += fields;
            total_ftz += ftz;
            cpu_ms.push(c.inference_ms);
            gpu_ms.push(g.inference_ms);
        }
        if total_objs < expect_min {
            return Err(format!(
                "多图对拍总目标数不足：实际 {total_objs} 个，预期至少 {expect_min} 个"
            ));
        }
        let summarize = |xs: &[f64]| -> (f64, f64, f64) {
            let first = xs[0];
            let mut rest = if xs.len() > 1 {
                xs[1..].to_vec()
            } else {
                xs.to_vec()
            };
            rest.sort_by(|a, b| a.total_cmp(b));
            let p50 = rest[rest.len() / 2];
            let p95 = rest[((rest.len() - 1) * 95) / 100];
            (first, p50, p95)
        };
        let (c_first, c_p50, c_p95) = summarize(&cpu_ms);
        let (g_first, g_p50, g_p95) = summarize(&gpu_ms);
        println!(
            "[parity] 模型={model_name} | 图像={} 张（非空 {} 张）| 目标={} 颗 | 原始 f32 位核对={} 字段 | FTZ 次正规={} | CPU(Exact, {}T) 首帧={:.2}ms P50={:.2}ms P95={:.2}ms | GPU({}, Exact) 首帧={:.2}ms P50={:.2}ms P95={:.2}ms",
            parity_images.len(),
            non_empty_imgs,
            total_objs,
            total_fields,
            total_ftz,
            nncoss_core::pool::threads(),
            c_first,
            c_p50,
            c_p95,
            gpu_name,
            g_first,
            g_p50,
            g_p95,
        );
        println!("ALL MULTI-IMAGE RAW-BIT PARITY CHECKS PASSED!");
        return Ok(());
    }

    let cpu_model = VisionModel::from_path(&model_path)?;
    let cfg = cpu_model.config().clone();
    let (seq, recheck_img) = build_verify_frames();
    let cal = ScaleCalibration::MmPerPixel { mm_per_px: 0.5 };
    let mut tracker = InspectionTracker::new(cfg.latch.clone(), cfg.physical.clone(), cal.clone());

    if let Some(dir) = &save_vis {
        fs::create_dir_all(dir).map_err(|e| format!("创建目录失败：{e}"))?;
    }

    let mut frames = Vec::with_capacity(seq.len());
    for (i, img) in seq.iter().enumerate() {
        let det = cpu_model.detect(img, None)?;
        let fr = tracker.step(&det.observations, det.inference_ms);
        if let Some(dir) = &save_vis {
            let png = img.render_overlay(&fr).encode_png()?;
            fs::write(dir.join(format!("verify_f{}.png", i + 1)), png)
                .map_err(|e| format!("写出标注图失败：{e}"))?;
        }
        frames.push(fr);
    }

    let avg_ms = frames.iter().map(|f| f.inference_ms).sum::<f64>() / frames.len() as f64;
    let f3 = &frames[2];
    let f5 = &frames[4];
    let f6 = &frames[5];
    if f3.objects.len() < 2 {
        return Err(format!("第 3 帧检测数量不足：实际 {} 颗", f3.objects.len()));
    }
    let a_f3 = f3
        .objects
        .iter()
        .max_by(|x, y| {
            x.physical
                .equivalent_diameter_px
                .total_cmp(&y.physical.equivalent_diameter_px)
        })
        .unwrap();
    let b_f3 = f3
        .objects
        .iter()
        .min_by(|x, y| {
            x.physical
                .equivalent_diameter_px
                .total_cmp(&y.physical.equivalent_diameter_px)
        })
        .unwrap();
    let a_f5 = f5
        .objects
        .iter()
        .find(|o| o.id == a_f3.id)
        .ok_or("第 5 帧丢失大果 A 追踪 ID")?;
    let a_f6 = f6
        .objects
        .iter()
        .find(|o| o.id == a_f3.id)
        .ok_or("第 6 帧丢失大果 A 追踪 ID")?;
    let b_f6 = f6
        .objects
        .iter()
        .find(|o| o.id == b_f3.id)
        .ok_or("第 6 帧丢失小果 B 追踪 ID")?;

    if !a_f3.quality.is_good() {
        return Err(format!("大果 A 第 3 帧应为好果，实际：{:?}", a_f3.quality));
    }
    if !b_f3.quality.is_good() || !b_f6.quality.is_good() {
        return Err(format!("健康小果 B 不应误报为坏果：{:?}", b_f6.quality));
    }
    let detected_defects: Vec<String> = match &a_f5.quality {
        QualityVerdict::Bad {
            degraded_from_good: true,
            defects,
            ..
        } => defects.keys().cloned().collect(),
        other => {
            return Err(format!(
                "大果 A 露出虫眼/霉变后应触发由好变坏永久锁存，实际：{other:?}"
            ));
        }
    };
    if detected_defects.is_empty() {
        return Err("大果 A 触发坏果锁存后应至少识别出一种具体缺陷类型".into());
    }
    if !a_f6.quality.is_bad_locked() {
        return Err(format!(
            "大果 A 翻回完好面后不应回退为好果：{:?}",
            a_f6.quality
        ));
    }
    let vol = a_f6.physical.volume_cm3.unwrap_or(0.0);
    let wt = a_f6.physical.theoretical_weight_g.unwrap_or(0.0);
    if vol <= 0.0 || wt <= 0.0 {
        return Err("物理体积或理论重量计算无效".into());
    }

    // 跨会话档案持久化 + 跨独立图片 Re-ID 复检
    let archive_json = serde_json::to_string(&tracker.export_archive())
        .map_err(|e| format!("序列化档案失败：{e}"))?;
    let restored: InspectionArchive =
        serde_json::from_str(&archive_json).map_err(|e| format!("反序列化档案失败：{e}"))?;
    let mut tracker2 = InspectionTracker::new(cfg.latch, cfg.physical, cal);
    tracker2.import_archive(restored)?;
    let det_re = cpu_model.detect(&recheck_img, None)?;
    let fr_re = tracker2.step(&det_re.observations, det_re.inference_ms);
    if let Some(dir) = &save_vis {
        let png = recheck_img.render_overlay(&fr_re).encode_png()?;
        fs::write(dir.join("verify_recheck.png"), png)
            .map_err(|e| format!("写出复检标注图失败：{e}"))?;
    }
    let matched_a = fr_re
        .objects
        .iter()
        .find(|o| o.id == a_f3.id)
        .ok_or("跨图复检未能识别出先前的大果 A")?;
    if !matched_a.is_previous_instance
        || !matches!(matched_a.match_source, MatchSource::ReIdentified { .. })
        || !matched_a.quality.is_bad_locked()
    {
        return Err(format!(
            "跨图复检未正确继承历史身份或坏果锁存：{matched_a:?}"
        ));
    }

    let first_ms = frames[0].inference_ms;
    let steady_avg_ms = if frames.len() > 1 {
        frames[1..].iter().map(|f| f.inference_ms).sum::<f64>() / (frames.len() - 1) as f64
    } else {
        first_ms
    };
    println!(
        "[verify] 模型={model_name} | 合成 6 帧 CPU（Exact, {}T）首帧 {:.2} ms，后 5 帧均值 {:.2} ms ({:.1} FPS)，全 6 帧均值 {:.2} ms | 大果 #{} F3=好 -> F5=由好变坏锁存(缺陷={:?}) -> F6=仍锁存 | 小果 #{} 全程好果",
        nncoss_core::pool::threads(),
        first_ms,
        steady_avg_ms,
        1000.0 / steady_avg_ms.max(0.01),
        avg_ms,
        a_f3.id,
        detected_defects,
        b_f3.id
    );
    println!(
        "[verify] 物理测量 #{}：{:.1}×{:.1}×{:.1} mm | 体积 {:.2} cm³ | 理论重 {:.2} g ({})",
        a_f6.id,
        a_f6.physical.length_mm.unwrap_or(0.0),
        a_f6.physical.width_mm.unwrap_or(0.0),
        a_f6.physical.thickness_mm.unwrap_or(0.0),
        vol,
        wt,
        a_f6.physical.size_grade.as_deref().unwrap_or("-")
    );
    println!(
        "[verify] 跨图 Re-ID 通过：命中历史 #{}（{:?}），永久保留坏果锁存",
        matched_a.id, matched_a.match_source
    );

    if check_gpu {
        let gpu = Device::gpu()?;
        let gpu_name = gpu.name().to_string();
        let gpu_model = VisionModel::from_path(&model_path)?.on_device(gpu);
        let lb = seq[0].letterbox(cpu_model.config().input_size);
        let c_out = cpu_model.forward_pyramid(&lb.tensor)?;
        let g_out = gpu_model.forward_pyramid(&lb.tensor)?;
        let c_p3 = c_out.p3.into_vec()?;
        let g_p3 = g_out.p3.into_vec()?;
        let mut ftz = 0usize;
        ftz += verify_f32_slice_bit_exact("pyramid.p3", &c_p3, &g_p3, true)?;
        ftz += verify_f32_slice_bit_exact("pyramid.pred_p3", &c_out.pred_p3, &g_out.pred_p3, true)?;
        ftz += verify_f32_slice_bit_exact("pyramid.pred_p4", &c_out.pred_p4, &g_out.pred_p4, true)?;

        let c_det = cpu_model.detect(&seq[0], None)?;
        let g_det_cold = gpu_model.detect(&seq[0], None)?;
        let g_det_warm = gpu_model.detect(&seq[0], None)?;
        let (obs_fields, obs_ftz) =
            verify_observations_bit_exact(2, &c_det.observations, &g_det_cold.observations)?;
        let (_, warm_ftz) =
            verify_observations_bit_exact(2, &c_det.observations, &g_det_warm.observations)?;
        ftz += obs_ftz + warm_ftz;
        println!(
            "[verify] Vulkan GPU（{gpu_name}, Exact）vs CPU（Exact）逐位一致：金字塔 {} 浮点 + 端到端 {} 目标/{} 原始浮点字段（FTZ 次正规={}）| GPU 合成单帧冷态 {:.2} ms / 热态 {:.2} ms",
            c_p3.len() + c_out.pred_p3.len() + c_out.pred_p4.len(),
            c_det.observations.len(),
            obs_fields,
            ftz,
            g_det_cold.inference_ms,
            g_det_warm.inference_ms
        );
    }

    println!("ALL PURE-RUST VISION CHECKS PASSED!");
    Ok(())
}

// ---------------------------------------------------------------------------
// 纯 Rust 实时 HTTP MJPEG 客户端与服务端（零第三方 HTTP 依赖，零 JS）
// ---------------------------------------------------------------------------

/// 校验并解析 `http://` MJPEG 地址，防 CRLF 请求走私并正确支持 IPv6 字面量。
/// 返回 `(host_header, connect_addr, path)`。
pub fn parse_http_mjpeg_url(url: &str) -> Result<(String, String, String), String> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("MJPEG 地址不能包含空白或控制字符".into());
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or("目前 --mjpeg-url 仅支持 http:// 明文局域网流")?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if host_port.is_empty() {
        return Err("MJPEG 地址缺少主机名".into());
    }
    let connect_addr = if let Some(after_bracket) = host_port.strip_prefix('[') {
        let Some(end) = after_bracket.find(']') else {
            return Err("MJPEG 地址中的 IPv6 方括号未闭合".into());
        };
        let suffix = &after_bracket[end + 1..];
        if suffix.is_empty() {
            format!("{host_port}:80")
        } else if suffix.starts_with(':') && suffix.len() > 1 {
            host_port.to_string()
        } else {
            return Err("MJPEG 地址中的 IPv6 端口格式无效".into());
        }
    } else if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((host_port.to_string(), connect_addr, path.to_string()))
}

/// 极简纯 Rust HTTP MJPEG 流客户端（直接解析 `multipart/x-mixed-replace` 中的 SOI `FFD8`..EOI `FFD9` 帧）。
pub fn read_mjpeg_http_stream(
    url: &str,
    stop: &AtomicBool,
    mut on_frame: impl FnMut(RgbImage) -> Result<(), String>,
) -> Result<(), String> {
    let (host_port, connect_addr, path) = parse_http_mjpeg_url(url)?;
    let addr = connect_addr
        .to_socket_addrs()
        .map_err(|e| format!("解析 {connect_addr} 失败：{e}"))?
        .next()
        .ok_or_else(|| format!("无法解析地址 {connect_addr}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .map_err(|e| format!("连接 {connect_addr} 失败：{e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nUser-Agent: nncoss-vision\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("发送 MJPEG 请求失败：{e}"))?;

    let mut reader = BufReader::new(stream);
    let status_line = read_http_line_bounded(&mut reader, 8 * 1024)
        .map_err(|e| format!("读取 MJPEG 响应状态行失败：{e}"))?;
    if status_line.is_empty() {
        return Err("MJPEG 服务端在返回响应头前断开连接".into());
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if status_code != 200 {
        return Err(format!(
            "MJPEG 服务端返回非 200 状态：{}",
            status_line.trim()
        ));
    }
    // 跳过响应头直到空行
    let mut header_count = 0usize;
    loop {
        let header_line = read_http_line_bounded(&mut reader, 8 * 1024)
            .map_err(|e| format!("读取 MJPEG 响应头失败：{e}"))?;
        if header_line.is_empty() || header_line == "\r\n" || header_line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > 128 {
            return Err("MJPEG 响应头过多".into());
        }
    }

    let mut chunk = [0u8; 8192];
    let mut buf: Vec<u8> = Vec::with_capacity(65536);
    let mut idle_timeouts = 0u32;
    const MAX_IDLE_TIMEOUTS: u32 = 38; // 约 30 秒无任何字节到达即退出，避免永久挂起。
    while !stop.load(Ordering::Relaxed) {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                idle_timeouts = 0;
                n
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                idle_timeouts += 1;
                if idle_timeouts >= MAX_IDLE_TIMEOUTS {
                    return Err("MJPEG 流长时间无数据（超过 30 秒），已断开".into());
                }
                continue;
            }
            Err(e) => return Err(format!("读取 MJPEG 流失败：{e}")),
        };
        buf.extend_from_slice(&chunk[..n]);
        // 在缓冲中定位完整 JPEG 帧（0xFF 0xD8 ... 0xFF 0xD9）
        while let Some(soi) = find_marker(&buf, [0xFF, 0xD8]) {
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            if let Some(rel_eoi) = find_marker(&buf[soi + 2..], [0xFF, 0xD9]) {
                let end = soi + 2 + rel_eoi + 2;
                let jpg = buf[soi..end].to_vec();
                buf.drain(..end);
                if let Ok(img) = RgbImage::decode(&jpg) {
                    on_frame(img)?;
                }
            } else {
                if soi > 0 {
                    buf.drain(..soi);
                }
                break;
            }
        }
        if buf.len() > 8 * 1024 * 1024 {
            buf.clear();
        }
    }
    Ok(())
}

fn read_http_line_bounded<R: BufRead>(reader: &mut R, limit: usize) -> Result<String, String> {
    let mut raw = Vec::new();
    let n = reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut raw)
        .map_err(|e| e.to_string())?;
    if n == 0 {
        return Ok(String::new());
    }
    if raw.len() > limit {
        return Err(format!("响应行超过 {limit} 字节上限"));
    }
    Ok(String::from_utf8_lossy(&raw).into_owned())
}

fn find_marker(data: &[u8], marker: [u8; 2]) -> Option<usize> {
    data.windows(2).position(|w| w == marker)
}

/// 纯 Rust 通过系统 `ffmpeg` 抓取本机摄像头或视频文件的 RGB24 帧流（无 Python 依赖）。
pub fn read_ffmpeg_rgb_stream(
    ffmpeg_args: &[String],
    width: usize,
    height: usize,
    stop: &AtomicBool,
    mut on_frame: impl FnMut(RgbImage) -> Result<(), String>,
) -> Result<(), String> {
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .filter(|&b| b > 0 && b <= 64 * 1024 * 1024)
        .ok_or_else(|| format!("ffmpeg 帧尺寸无效、溢出或超过 64 MiB：{width}×{height}"))?;
    let mut child = Command::new("ffmpeg")
        .args(ffmpeg_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            format!(
                "启动系统 ffmpeg 失败：{e}（使用 --camera / --video 需安装 ffmpeg；或改用零外部依赖的 --mjpeg-url / --dir / --image）"
            )
        })?;
    let stdout = child.stdout.take().ok_or("无法接管 ffmpeg 输出流")?;
    let child_handle = Arc::new(Mutex::new(Some(child)));
    let done = Arc::new(AtomicBool::new(false));
    let mut res = Ok(());
    // 用 scoped 线程监听 stop 标志：一旦外部要求停止，立即 kill 卡在 read_exact 中的 ffmpeg。
    thread::scope(|scope| {
        let watcher_child = Arc::clone(&child_handle);
        let watcher_done = Arc::clone(&done);
        scope.spawn(move || {
            while !watcher_done.load(Ordering::Relaxed) {
                if stop.load(Ordering::Relaxed) {
                    if let Ok(mut guard) = watcher_child.lock()
                        && let Some(ref mut c) = *guard
                    {
                        let _ = c.kill();
                    }
                    break;
                }
                thread::sleep(Duration::from_millis(80));
            }
        });
        let mut reader = BufReader::new(stdout);
        let mut buf = vec![0u8; frame_bytes];
        while !stop.load(Ordering::Relaxed) {
            match reader.read_exact(&mut buf) {
                Ok(()) => {
                    let img = match RgbImage::new(width, height, buf.clone()) {
                        Ok(img) => img,
                        Err(err) => {
                            res = Err(err);
                            break;
                        }
                    };
                    if let Err(err) = on_frame(img) {
                        res = Err(err);
                        break;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(_) if stop.load(Ordering::Relaxed) => break,
                Err(e) => {
                    res = Err(format!("读取 ffmpeg RGB24 帧失败：{e}"));
                    break;
                }
            }
        }
        done.store(true, Ordering::Relaxed);
        if let Ok(mut guard) = child_handle.lock()
            && let Some(mut c) = guard.take()
        {
            let _ = c.kill();
            let _ = c.wait();
        }
    });
    res
}

pub fn camera_ffmpeg_args(device: &str, (w, h): (usize, usize), fps: f32) -> Vec<String> {
    let size = format!("{w}x{h}");
    let fps_str = format!("{fps:.1}");
    #[cfg(target_os = "macos")]
    {
        vec![
            "-loglevel".into(),
            "error".into(),
            "-f".into(),
            "avfoundation".into(),
            "-framerate".into(),
            fps_str,
            "-video_size".into(),
            size.clone(),
            "-i".into(),
            device.into(),
            "-vf".into(),
            format!("scale={w}:{h}"),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "rgb24".into(),
            "-".into(),
        ]
    }
    #[cfg(target_os = "linux")]
    {
        vec![
            "-loglevel".into(),
            "error".into(),
            "-f".into(),
            "v4l2".into(),
            "-framerate".into(),
            fps_str,
            "-video_size".into(),
            size.clone(),
            "-i".into(),
            device.into(),
            "-vf".into(),
            format!("scale={w}:{h}"),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "rgb24".into(),
            "-".into(),
        ]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        vec![
            "-loglevel".into(),
            "error".into(),
            "-f".into(),
            "dshow".into(),
            "-framerate".into(),
            fps_str,
            "-video_size".into(),
            size,
            "-i".into(),
            format!("video={device}"),
            "-vf".into(),
            format!("scale={w}:{h}"),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "rgb24".into(),
            "-".into(),
        ]
    }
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
        const MAX_CLIENTS: usize = 32;
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let listener =
            TcpListener::bind(addr).map_err(|e| format!("无法监听监控地址 {addr}：{e}"))?;
        let hub = Arc::clone(self);
        let active = Arc::new(AtomicUsize::new(0));
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut cur = active.load(Ordering::Acquire);
                let acquired = loop {
                    if cur >= MAX_CLIENTS {
                        break false;
                    }
                    match active.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break true,
                        Err(next) => cur = next,
                    }
                };
                if !acquired {
                    let _ = stream.write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    continue;
                }
                let guard = Guard(Arc::clone(&active));
                let hub = Arc::clone(&hub);
                let _ = thread::Builder::new()
                    .name("nncoss-vision-http".into())
                    .spawn(move || {
                        let _guard = guard;
                        handle_http_client(stream, &hub);
                    });
            }
        });
        Ok(())
    }
}

const STANDALONE_VIEWER_HTML: &str = r#"<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nncoss Vision 实时流监视器</title>
<style>
:root { color-scheme: dark; font-family: "Noto Sans SC", "PingFang SC", system-ui, sans-serif; }
* { box-sizing: border-box; }
body { margin: 0; min-height: 100vh; background: #0b0f17; color: #f1f5f9;
  display: flex; flex-direction: column; align-items: center; padding: 1.5rem; gap: 1rem; }
header { width: min(64rem, 100%); display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 0.75rem; padding: 0.85rem 1.25rem; background: #141c2c;
  border: 1px solid rgba(148,163,184,0.16); border-radius: 14px; }
.brand { display: flex; align-items: center; gap: 0.65rem; font-weight: 650; }
.dot { width: 9px; height: 9px; border-radius: 999px; background: #10b981;
  box-shadow: 0 0 0 4px rgba(16,185,129,0.18); }
.links { display: flex; gap: 0.6rem; flex-wrap: wrap; }
a { color: #cbd5e1; text-decoration: none; font-size: 0.85rem; padding: 0.4rem 0.75rem;
  border-radius: 8px; border: 1px solid rgba(148,163,184,0.2); background: #1c2638; }
a:hover { color: #fff; border-color: #14b8a6; }
.stage { width: min(64rem, 100%); background: #070a10; border: 1px solid rgba(148,163,184,0.16);
  border-radius: 16px; overflow: hidden; display: grid; place-items: center; padding: 0.75rem; }
.stage img { max-width: 100%; max-height: 76vh; border-radius: 10px; display: block; }
footer { font-size: 0.82rem; color: #94a3b8; text-align: center; }
code { background: #1c2638; padding: 0.15rem 0.4rem; border-radius: 6px; color: #5eead4; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span><span>nncoss Vision · 命令行实时流监视器</span></div>
  <nav class="links">
    <a href="/stream.mjpg">原始 MJPEG 流</a>
    <a href="/status.json">JSON 遥测</a>
  </nav>
</header>
<main class="stage"><img src="/stream.mjpg" alt="nncoss Vision 实时标注视频流"></main>
<footer>需要完整交互工作台（对话 + 视觉质检 + 语音 + 模型中心），请运行 <code>nncoss web</code> 访问统一界面。</footer>
</body>
</html>
"#;

fn handle_http_client(mut stream: TcpStream, hub: &LiveBroadcaster) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut buf = [0u8; 1024];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req_line = String::from_utf8_lossy(&buf[..n]);
    let mut parts = req_line.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("");
    if method != "GET" {
        let _ = stream.write_all(
            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return;
    }
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/");

    if path == "/" {
        let body = STANDALONE_VIEWER_HTML.as_bytes();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'none'; img-src 'self'; style-src 'unsafe-inline'\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(body);
        return;
    }

    if path == "/status.json" {
        let body = hub
            .state
            .lock()
            .map(|s| {
                if s.status_json.is_empty() {
                    "{}".into()
                } else {
                    s.status_json.clone()
                }
            })
            .unwrap_or_else(|_| "{}".into());
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.write_all(body.as_bytes());
        return;
    }

    if path != "/stream.mjpg" {
        let _ = stream.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found",
        );
        return;
    }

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

fn run_inspect(args: InspectArgs) -> Result<(), String> {
    let model_path = match args.model {
        Some(p) => p,
        None => crate::find_model(Path::new("model"))
            .ok_or("未指定 --model，且 model/ 下未找到视觉模型包（kind=vision）")?,
    };
    let self_trainer = if args.self_train {
        let device = Device::open_with(&args.device)?;
        let st_cfg = OnlineSelfTrainConfig {
            save_dir: args.self_train_dir.clone(),
            trigger_samples: args.self_train_every,
            enabled_on_start: true,
            ..OnlineSelfTrainConfig::default()
        };
        let t = ProductionSelfTrainer::start(&model_path, device.clone(), st_cfg)?;
        eprintln!(
            "nncoss vision 产线实时自训练已启用：目录={}，每 {} 条新经验自动后台影子门控进化",
            args.self_train_dir.display(),
            args.self_train_every,
        );
        Some(t)
    } else {
        None
    };
    let static_model = if self_trainer.is_none() {
        Some(Arc::new(
            VisionModel::from_path(&model_path)?.on_device_options(&args.device)?,
        ))
    } else {
        None
    };
    let get_model = || -> Arc<VisionModel> {
        if let Some(t) = &self_trainer {
            t.current_model()
        } else {
            Arc::clone(static_model.as_ref().unwrap())
        }
    };
    let cfg = get_model().config().clone();
    let mut tracker = InspectionTracker::new(cfg.latch, cfg.physical, args.calibration);

    if let Some(archive_path) = &args.archive
        && let Some(archive) = load_archive(archive_path)?
    {
        tracker.import_archive(archive)?;
    }
    if let Some(dir) = &args.save_vis {
        fs::create_dir_all(dir).map_err(|e| format!("创建标注输出目录失败：{e}"))?;
    }

    let broadcaster = if let Some(addr) = &args.serve {
        let hub = LiveBroadcaster::new();
        hub.spawn_http(addr)?;
        eprintln!(
            "nncoss vision 实时监控已启动：http://{addr}/  (MJPEG: /stream.mjpg · 状态: /status.json)"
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
        let model = get_model();
        let priors = tracker.active_track_priors(&model, img.width, img.height);
        let det = model.detect_with_tracks(&img, args.score, &priors)?;
        let frame = tracker.step_with_model(
            &det.observations,
            det.inference_ms,
            (img.width, img.height),
            Some(&model),
        );
        if let Some(t) = &self_trainer {
            t.observe_frame(&img, &frame, &det.observations);
        }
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

    match args.input {
        InputMode::Images(paths) => {
            for (idx, path) in paths.iter().enumerate() {
                if args.reid_each_image && idx > 0 {
                    tracker.archive_active_tracks();
                }
                let bytes =
                    fs::read(path).map_err(|e| format!("读取图像 {} 失败：{e}", path.display()))?;
                let img = RgbImage::decode(&bytes)?;
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
                process_frame(&mut tracker, &path.display().to_string(), img, Some(stem))?;
            }
        }
        InputMode::Dir {
            path,
            fps,
            loop_forever,
        } => {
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
                return Err(format!("目录 {} 中未找到支持的图片文件", path.display()));
            }
            let interval = Duration::from_secs_f32(1.0 / fps);
            loop {
                for p in &files {
                    let t0 = Instant::now();
                    let bytes =
                        fs::read(p).map_err(|e| format!("读取 {} 失败：{e}", p.display()))?;
                    let img = RgbImage::decode(&bytes)?;
                    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
                    process_frame(&mut tracker, &p.display().to_string(), img, Some(stem))?;
                    if let Some(left) = interval.checked_sub(t0.elapsed()) {
                        thread::sleep(left);
                    }
                }
                if !loop_forever {
                    break;
                }
            }
        }
        InputMode::MjpegUrl(url) => {
            let never = AtomicBool::new(false);
            read_mjpeg_http_stream(&url, &never, |img| {
                process_frame(&mut tracker, "mjpeg-url", img, None)
            })?;
        }
        InputMode::Camera { device, size, fps } => {
            let ff_args = camera_ffmpeg_args(&device, size, fps);
            let never = AtomicBool::new(false);
            read_ffmpeg_rgb_stream(&ff_args, size.0, size.1, &never, |img| {
                process_frame(&mut tracker, "camera", img, None)
            })?;
        }
        InputMode::Video { path, size } => {
            let ff_args = vec![
                "-loglevel".into(),
                "error".into(),
                "-i".into(),
                path.display().to_string(),
                "-vf".into(),
                format!("scale={}:{}", size.0, size.1),
                "-f".into(),
                "rawvideo".into(),
                "-pix_fmt".into(),
                "rgb24".into(),
                "-".into(),
            ];
            let never = AtomicBool::new(false);
            read_ffmpeg_rgb_stream(&ff_args, size.0, size.1, &never, |img| {
                process_frame(&mut tracker, "video", img, None)
            })?;
        }
        InputMode::StreamRgb(w, h) => {
            let frame_bytes = w
                .checked_mul(h)
                .and_then(|px| px.checked_mul(3))
                .filter(|&b| b > 0)
                .ok_or_else(|| format!("--stream-rgb 帧尺寸无效或溢出：{w}×{h}"))?;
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
        }
        InputMode::StreamMjpeg => {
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
    }

    if let Some(archive_path) = &args.archive {
        save_archive(archive_path, &tracker.export_archive())?;
    }
    if let Some(t) = &self_trainer {
        let snap = t.status();
        eprintln!(
            "[self-train] 会话结束汇总：代次={}，采集样本={}，轨迹转移={}，晋升={}，拦截={} | {}",
            snap.generation,
            snap.buffer_crops,
            snap.buffer_transitions,
            snap.promoted_count,
            snap.rejected_count,
            snap.last_verdict
        );
    }
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    if let Some(first) = arguments.first().map(String::as_str) {
        if first == "train" {
            return match run_train_cli(arguments.into_iter().skip(1).collect()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("nncoss vision train：{err}");
                    ExitCode::from(2)
                }
            };
        }
        if first == "self-train" {
            let mut forwarded = vec![
                "--jepa".to_string(),
                "--steps".to_string(),
                "0".to_string(),
                "--crop-steps".to_string(),
                "0".to_string(),
            ];
            forwarded.extend(arguments.into_iter().skip(1));
            return match run_train_cli(forwarded) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("nncoss vision self-train：{err}");
                    ExitCode::from(2)
                }
            };
        }
        if first == "verify" {
            return match run_verify_cli(arguments.into_iter().skip(1).collect()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("nncoss vision verify：{err}");
                    ExitCode::from(2)
                }
            };
        }
        if first == "bench" {
            return match run_bench_cli(arguments.into_iter().skip(1).collect()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("nncoss vision bench：{err}");
                    ExitCode::from(2)
                }
            };
        }
    }
    match parse_inspect(arguments) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run_inspect(args) {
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
