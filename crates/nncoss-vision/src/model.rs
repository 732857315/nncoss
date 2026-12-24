//! 多尺度无锚框 FPN 检测 + RoIAlign 多任务质检网络（完全由 `nncoss-nn` 通用层组成）。
//!
//! 前向只写一次：全部重卷积均为普通二维卷积（`groups = 1`），在 CPU AVX2、Vulkan GPU
//! （`nn_gemm_conv2d`）与 WASM（`+simd128`）上严格逐位一致。

use std::path::Path;
use std::sync::OnceLock;

fn cpu_profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NNCOSS_PROFILE_CPU").is_ok_and(|v| v == "1"))
}

use nncoss_core::pool::parallel_map;
use nncoss_nn::clock::Stopwatch;
use nncoss_nn::gemm::with_cpu_approximate;
use nncoss_nn::layers::{
    Activation, Conv2d, GlobalAvgPool2d, Linear, MaxPool2d, RoiBox, Upsample2d, VitBackbone,
    concat_channels, normalize_imagenet_hwc, roi_align2d_array,
};
use nncoss_nn::math::exp;
use nncoss_nn::{Array, Device, DeviceKind, DeviceOptions, GpuPrecision, Packed, Scope, Source};

use crate::KIND;
use crate::config::{CropArch, DetectorArch, VisionConfig};
use crate::image::{RgbImage, RgbView};
use crate::jepa::{JepaWorldModel, TrackQueryPrior, bbox_to_norm_cxcywh};
use crate::rfdetr::{DinoCropClassifier, RfDetrDetector};
use crate::tracker::{BBox, DetectionObservation, l2_normalize};

/// 4 阶段残差下采样块：`down(3×3 s=2) → SiLU → res1(3×3) → SiLU → res2(3×3) + skip → SiLU`。
struct ResStage {
    down: Conv2d,
    res1: Conv2d,
    res2: Conv2d,
}

impl ResStage {
    fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let s = scope.scope(name);
        Ok(Self {
            down: Conv2d::load(&s, "down")?.stride((2, 2)).padding((1, 1)),
            res1: Conv2d::load(&s, "res1")?.padding((1, 1)),
            res2: Conv2d::load(&s, "res2")?.padding((1, 1)),
        })
    }

    fn run(&self, x: &Array, h: usize, w: usize) -> Result<(Array, usize, usize), String> {
        let (h0, oh, ow) = self.down.run(x, h, w)?;
        let h0 = Activation::Silu.run(h0)?;
        let (h1, _, _) = self.res1.run(&h0, oh, ow)?;
        let h1 = Activation::Silu.run(h1)?;
        let (h2, _, _) = self.res2.run(&h1, oh, ow)?;
        let out = Activation::Silu.run(h2.add(&h0)?)?;
        Ok((out, oh, ow))
    }

    fn run_batch(
        &self,
        x: &Array,
        batch: usize,
        h: usize,
        w: usize,
    ) -> Result<(Array, usize, usize), String> {
        let (h0, oh, ow) = self.down.run_batch_flat(x, batch, h, w)?;
        let h0 = Activation::Silu.run(h0)?;
        let (h1, _, _) = self.res1.run_batch_flat(&h0, batch, oh, ow)?;
        let h1 = Activation::Silu.run(h1)?;
        let (h2, _, _) = self.res2.run_batch_flat(&h1, batch, oh, ow)?;
        let out = Activation::Silu.run(h2.add(&h0)?)?;
        Ok((out, oh, ow))
    }
}

/// 单个尺度的无锚框检测头：`conv(3×3) → SiLU → pred(1×1 → 5)`。
struct DetHead {
    conv: Conv2d,
    pred: Conv2d,
}

impl DetHead {
    fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let s = scope.scope(name);
        let pred = Conv2d::load(&s, "pred")?;
        if pred.outputs() != 5 {
            return Err(format!(
                "{name}.pred 输出通道数必须为 5（当前 {}）",
                pred.outputs()
            ));
        }
        Ok(Self {
            conv: Conv2d::load(&s, "conv")?.padding((1, 1)),
            pred,
        })
    }

    fn run_array(&self, x: &Array, h: usize, w: usize) -> Result<Array, String> {
        let (feat, oh, ow) = self.conv.run(x, h, w)?;
        let feat = Activation::Silu.run(feat)?;
        let (out, _, _) = self.pred.run(&feat, oh, ow)?;
        Ok(out)
    }
}

/// 内置二阶段原图高分辨率裁剪精分类网络（4 阶段残差下采样 + GlobalAvgPool ‖ GlobalMaxPool 双池化）。
///
/// 全部算子复用 `nncoss-nn` 通用层，在 CPU AVX2、Vulkan GPU 与 WASM 上逐位一致；
/// `MaxPool` 直接保留 2mm 级局域虫眼/裂纹峰值响应，`AvgPool` 保留全局表皮色泽与风干褶皱特征。
pub(crate) struct CropPrediction {
    pub(crate) bad_prob: f32,
    pub(crate) good_type_probs: Vec<(String, f32)>,
    pub(crate) bad_type_probs: Vec<(String, f32)>,
    pub(crate) embedding: Vec<f32>,
    pub(crate) patch_anomaly: f32,
}

struct CropClassifier {
    stages: [ResStage; 4],
    out_channels: usize,
    fc: Linear,
    quality: Linear,
    good_types: Option<Linear>,
    bad_types: Option<Linear>,
    embed: Linear,
}

impl CropClassifier {
    fn load(scope: &Scope, config: &VisionConfig) -> Result<Self, String> {
        let stages = [
            ResStage::load(scope, "crop.s1")?,
            ResStage::load(scope, "crop.s2")?,
            ResStage::load(scope, "crop.s3")?,
            ResStage::load(scope, "crop.s4")?,
        ];
        let fc = Linear::load(scope, "crop.fc")?;
        let quality = Linear::load(scope, "crop.quality")?;
        if quality.outputs() != 1 {
            return Err("crop.quality 输出维度必须为 1".into());
        }
        let good_types = if config.good_types.is_empty() {
            None
        } else {
            let head = Linear::load(scope, "crop.good_types")?;
            if head.outputs() != config.good_types.len() {
                return Err("crop.good_types 输出维度与 config.good_types 数量不符".into());
            }
            Some(head)
        };
        let bad_types = if config.bad_types.is_empty() {
            None
        } else {
            let head = Linear::load(scope, "crop.bad_types")?;
            if head.outputs() != config.bad_types.len() {
                return Err("crop.bad_types 输出维度与 config.bad_types 数量不符".into());
            }
            Some(head)
        };
        let embed = Linear::load(scope, "crop.embed")?;
        if embed.outputs() != config.embed_dim {
            return Err("crop.embed 输出维度与 config.embed_dim 不符".into());
        }
        Ok(Self {
            stages,
            out_channels: config.channels[3],
            fc,
            quality,
            good_types,
            bad_types,
            embed,
        })
    }

    /// 批量执行多张板栗高分辨率裁剪图的前向：排队全部卷积与池化后合批做单次 GPU 读回，
    /// 将 `4×N` 次管线停顿压至仅 `2` 次，且与逐张调用 0-ULP 逐位一致。
    fn run_batch(
        &self,
        device: &Device,
        crops_rgb: &[Vec<f32>],
        crop_size: usize,
        config: &VisionConfig,
    ) -> Result<Vec<CropPrediction>, String> {
        if crops_rgb.is_empty() {
            return Ok(Vec::new());
        }
        let c = self.out_channels;
        let batch_dual = if !device.is_gpu() && crops_rgb.len() >= 2 {
            // CPU 多果并发：每线程独立完成单果 4 阶段残差卷积与双池化，消除跨层屏障并最大化 L1/L2 复用（0-ULP 逐位一致）。
            let results: Vec<Result<Vec<f32>, String>> =
                parallel_map(crops_rgb.len(), crop_size * crop_size * 64, &|idx| {
                    let x = Array::Host(crops_rgb[idx].clone());
                    let (x1, h1, w1) = self.stages[0].run(&x, crop_size, crop_size)?;
                    let (x2, h2, w2) = self.stages[1].run(&x1, h1, w1)?;
                    let (x3, h3, w3) = self.stages[2].run(&x2, h2, w2)?;
                    let (feat, fh, fw) = self.stages[3].run(&x3, h3, w3)?;
                    let avg = GlobalAvgPool2d::run(&feat, fh, fw, c)?;
                    let (max, _, _) = MaxPool2d::new((fh, fw)).run(&feat, fh, fw, c)?;
                    concat_channels(&[(&avg, c), (&max, c)], 1)?.into_vec()
                });
            let dual_vecs = results.into_iter().collect::<Result<Vec<_>, _>>()?;
            let mut packed_dual = Vec::with_capacity(crops_rgb.len() * c * 2);
            for v in dual_vecs {
                packed_dual.extend_from_slice(&v);
            }
            device.array(packed_dual)?
        } else {
            // GPU / 单图路径：整批拼装为单个连续显存张量，12 次批量 Conv2d 调度替代 168 次串行小调用，
            // 并直接显存拼接双池化特征，彻底消除中间回读与二次上传（0-ULP 逐位一致）。
            let batch = crops_rgb.len();
            let mut packed_in = Vec::with_capacity(batch * crop_size * crop_size * 3);
            for crop_rgb in crops_rgb {
                packed_in.extend_from_slice(crop_rgb);
            }
            let x = device.array(packed_in)?;
            let (x1, h1, w1) = self.stages[0].run_batch(&x, batch, crop_size, crop_size)?;
            let (x2, h2, w2) = self.stages[1].run_batch(&x1, batch, h1, w1)?;
            let (x3, h3, w3) = self.stages[2].run_batch(&x2, batch, h2, w2)?;
            let (feat, fh, fw) = self.stages[3].run_batch(&x3, batch, h3, w3)?;
            let per_img = fh * fw * c;
            let mut dual_arrs = Vec::with_capacity(batch);
            for i in 0..batch {
                let fi = feat.slice(i * per_img, per_img)?;
                let avg = GlobalAvgPool2d::run(&fi, fh, fw, c)?;
                let (max, _, _) = MaxPool2d::new((fh, fw)).run(&fi, fh, fw, c)?;
                dual_arrs.push(concat_channels(&[(&avg, c), (&max, c)], 1)?);
            }
            Array::concat(&dual_arrs)?
        };
        let hidden = Activation::Silu.run(self.fc.run(&batch_dual)?)?;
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

        let mut out = Vec::with_capacity(crops_rgb.len());
        for i in 0..crops_rgb.len() {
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

/// 轻量 CNN+FPN 检测后端（约 6 MB，端侧 CPU/WASM 极轻）。
struct CnnFpnBackend {
    stages: [ResStage; 4],
    lat4: Conv2d,
    lat3: Conv2d,
    p3_fuse: Conv2d,
    det_p3: DetHead,
    det_p4: DetHead,
    roi_conv: Conv2d,
    head_fc: Linear,
    quality_head: Linear,
    good_type_head: Option<Linear>,
    bad_type_head: Option<Linear>,
    embed_head: Linear,
}

enum DetectorBackend {
    CnnFpn(Box<CnnFpnBackend>),
    RfDetr(Box<RfDetrDetector>),
}

enum CropBackend {
    Cnn(Box<CropClassifier>),
    Dinov2(Box<DinoCropClassifier>),
}

/// 统一视觉质检模型（支持 `.nncoss` 模型包或含 `config.json` + `model.safetensors` 的目录；
/// 同时原生支持轻量 `cnn_fpn` 与共享 DINOv2 主干的 `rf_detr` + 补丁 MIL 精判级联）。
pub struct VisionModel {
    config: VisionConfig,
    device: Device,
    cpu_approximate: bool,
    dino: Option<VitBackbone>,
    detector: DetectorBackend,
    crop_net: Option<CropBackend>,
    jepa: Option<JepaWorldModel>,
}

/// 金字塔特征与双尺度原始检测图（供 `detect` 与跨目标数值对拍共用）。
pub struct PyramidOutput {
    pub p3: Array,
    pub p3_h: usize,
    pub p3_w: usize,
    pub pred_p3: Vec<f32>,
    pub pred_p4: Vec<f32>,
}

/// 单帧推理原始结果（供无状态检测、数值对拍或送入 `InspectionTracker`）。
#[derive(Debug, Clone)]
pub struct DetectOutput {
    pub observations: Vec<DetectionObservation>,
    pub inference_ms: f64,
}

impl VisionModel {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        Self::from_source(&Source::open(path)?)
    }

    pub fn from_source(source: &Source) -> Result<Self, String> {
        let config_text = source.read_string("config.json")?;
        let config: VisionConfig = serde_json::from_str(&config_text)
            .map_err(|e| format!("解析 config.json 失败：{e}"))?;
        config.validate()?;
        let weights = source.weights("model.safetensors")?;
        let scope = weights.scope("");

        let dino = if config.detector_arch == DetectorArch::RfDetr
            || config.crop_arch == CropArch::Dinov2
        {
            let vit_cfg = config
                .dino
                .as_ref()
                .ok_or("config.dino 缺失")?
                .to_vit_config();
            Some(VitBackbone::load(&scope.scope("dino"), &vit_cfg)?)
        } else {
            None
        };

        let detector = match config.detector_arch {
            DetectorArch::CnnFpn => {
                let stages = [
                    ResStage::load(&scope, "backbone.s1")?,
                    ResStage::load(&scope, "backbone.s2")?,
                    ResStage::load(&scope, "backbone.s3")?,
                    ResStage::load(&scope, "backbone.s4")?,
                ];
                let lat4 = Conv2d::load(&scope, "neck.lat4")?;
                let lat3 = Conv2d::load(&scope, "neck.lat3")?;
                let p3_fuse = Conv2d::load(&scope, "neck.p3_fuse")?.padding((1, 1));
                let det_p3 = DetHead::load(&scope, "det.p3")?;
                let det_p4 = DetHead::load(&scope, "det.p4")?;
                let roi_conv = Conv2d::load(&scope, "roi.conv")?.padding((1, 1));
                let head_fc = Linear::load(&scope, "roi.fc")?;
                let quality_head = Linear::load(&scope, "roi.quality")?;
                if quality_head.outputs() != 1 {
                    return Err(format!(
                        "roi.quality 输出维度必须为 1（当前 {}）",
                        quality_head.outputs()
                    ));
                }
                let good_type_head = if config.good_types.is_empty() {
                    None
                } else {
                    let head = Linear::load(&scope, "roi.good_types")?;
                    if head.outputs() != config.good_types.len() {
                        return Err("roi.good_types 输出维度与 config.good_types 数量不符".into());
                    }
                    Some(head)
                };
                let bad_type_head = if config.bad_types.is_empty() {
                    None
                } else {
                    let head = Linear::load(&scope, "roi.bad_types")?;
                    if head.outputs() != config.bad_types.len() {
                        return Err("roi.bad_types 输出维度与 config.bad_types 数量不符".into());
                    }
                    Some(head)
                };
                let embed_head = Linear::load(&scope, "roi.embed")?;
                if embed_head.outputs() != config.embed_dim {
                    return Err("roi.embed 输出维度与 config.embed_dim 不符".into());
                }
                DetectorBackend::CnnFpn(Box::new(CnnFpnBackend {
                    stages,
                    lat4,
                    lat3,
                    p3_fuse,
                    det_p3,
                    det_p4,
                    roi_conv,
                    head_fc,
                    quality_head,
                    good_type_head,
                    bad_type_head,
                    embed_head,
                }))
            }
            DetectorArch::RfDetr => {
                DetectorBackend::RfDetr(Box::new(RfDetrDetector::load(&scope, &config)?))
            }
        };

        let crop_net = if config.crop_size > 0 {
            match config.crop_arch {
                CropArch::Cnn => Some(CropBackend::Cnn(Box::new(CropClassifier::load(
                    &scope, &config,
                )?))),
                CropArch::Dinov2 => Some(CropBackend::Dinov2(Box::new(DinoCropClassifier::load(
                    &scope, &config,
                )?))),
            }
        } else {
            None
        };

        let jepa = if config.jepa.is_some() {
            Some(JepaWorldModel::load(&scope, &config)?)
        } else {
            None
        };

        Ok(Self {
            config,
            device: Device::Cpu,
            cpu_approximate: false,
            dino,
            detector,
            crop_net,
            jepa,
        })
    }

    pub fn on_device(mut self, device: Device) -> Self {
        self.device = device;
        self.cpu_approximate = false;
        self
    }

    /// 按完整 [`DeviceOptions`] 切换运行设备（CPU 下 `--approximate` 开启 AVX2+FMA 加速，默认 0-ULP 精确）。
    pub fn on_device_options(mut self, options: &DeviceOptions) -> Result<Self, String> {
        self.device = Device::open_with(options)?;
        self.cpu_approximate =
            options.kind == DeviceKind::Cpu && options.precision == GpuPrecision::Approximate;
        Ok(self)
    }

    pub fn cpu_approximate(&self) -> bool {
        self.cpu_approximate
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    pub fn jepa(&self) -> Option<&JepaWorldModel> {
        self.jepa.as_ref()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn dino(&self) -> Option<&VitBackbone> {
        self.dino.as_ref()
    }

    /// 供数值对拍（PyTorch ↔ CPU ↔ GPU ↔ WASM）直接暴露 `cnn_fpn` P3/P4 原始检测图与首特征张量。
    pub fn forward_pyramid(&self, letterbox_rgb: &[f32]) -> Result<PyramidOutput, String> {
        let DetectorBackend::CnnFpn(cnn) = &self.detector else {
            return Err("forward_pyramid 仅适用于 cnn_fpn 检测架构；rf_detr 请调用 detect".into());
        };
        let s = self.config.input_size;
        let x = self.device.array(letterbox_rgb.to_vec())?;
        let (x1, h1, w1) = cnn.stages[0].run(&x, s, s)?;
        let (x2, h2, w2) = cnn.stages[1].run(&x1, h1, w1)?;
        let (c3, h3, w3) = cnn.stages[2].run(&x2, h2, w2)?;
        let (c4, h4, w4) = cnn.stages[3].run(&c3, h3, w3)?;

        let (p4, p4_h, p4_w) = cnn.lat4.run(&c4, h4, w4)?;
        let p4 = Activation::Silu.run(p4)?;
        let (p3_lat, p3_h, p3_w) = cnn.lat3.run(&c3, h3, w3)?;
        let p3_lat = Activation::Silu.run(p3_lat)?;
        let (p4_up, up_h, up_w) =
            Upsample2d::new((2, 2)).run(&p4, p4_h, p4_w, self.config.fpn_channels)?;
        if (up_h, up_w) != (p3_h, p3_w) {
            return Err(format!(
                "FPN 尺寸不匹配：up=({up_h},{up_w}) != p3=({p3_h},{p3_w})"
            ));
        }
        let p3_sum = p3_lat.add(&p4_up)?;
        let (p3, _, _) = cnn.p3_fuse.run(&p3_sum, p3_h, p3_w)?;
        let p3 = Activation::Silu.run(p3)?;

        let pred_p3_arr = cnn.det_p3.run_array(&p3, p3_h, p3_w)?;
        let pred_p4_arr = cnn.det_p4.run_array(&p4, p4_h, p4_w)?;
        let mut preds = Array::to_vecs(&[&pred_p3_arr, &pred_p4_arr])?;
        let pred_p4 = preds.pop().unwrap_or_default();
        let pred_p3 = preds.pop().unwrap_or_default();
        Ok(PyramidOutput {
            p3,
            p3_h,
            p3_w,
            pred_p3,
            pred_p4,
        })
    }

    fn refine_with_crop_backend(
        &self,
        image: RgbView<'_>,
        boxes: &[BBox],
        scores: &[f32],
    ) -> Result<Vec<DetectionObservation>, String> {
        let Some(crop_net) = &self.crop_net else {
            return Err("未配置二阶段精分类子网".into());
        };
        let prof = cpu_profile_enabled();
        let t_s2 = prof.then(Stopwatch::start);
        let preds: Vec<CropPrediction> = match crop_net {
            CropBackend::Cnn(net) => {
                let csz = self.config.crop_size;
                let crops_rgb: Vec<Vec<f32>> = if boxes.len() >= 2 {
                    parallel_map(boxes.len(), csz * csz * 8, &|idx| {
                        let crop_img = crop_box_with_margin_view(image, boxes[idx], 0.02);
                        letterbox_crop_for_classifier(&crop_img, csz)
                    })
                } else {
                    boxes
                        .iter()
                        .map(|&orig_box| {
                            let crop_img = crop_box_with_margin_view(image, orig_box, 0.02);
                            letterbox_crop_for_classifier(&crop_img, csz)
                        })
                        .collect()
                };
                net.run_batch(&self.device, &crops_rgb, csz, &self.config)?
            }
            CropBackend::Dinov2(net) => {
                let dino = self.dino.as_ref().ok_or("DINOv2 主干缺失")?;
                net.run_batch_with_jepa(
                    &self.device,
                    dino,
                    image,
                    boxes,
                    &self.config,
                    self.jepa.as_ref(),
                )?
            }
        };
        let s2_ms = t_s2.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

        let t_geom = prof.then(Stopwatch::start);
        let geom_and_shell: Vec<_> = if boxes.len() >= 2 {
            parallel_map(boxes.len(), 4096, &|idx| {
                let b = boxes[idx];
                (
                    image.extract_foreground_ellipse(b),
                    image.shell_descriptor(b),
                )
            })
        } else {
            boxes
                .iter()
                .map(|&b| {
                    (
                        image.extract_foreground_ellipse(b),
                        image.shell_descriptor(b),
                    )
                })
                .collect()
        };
        let geom_ms = t_geom.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

        let mut observations = Vec::with_capacity(boxes.len());
        for (((&orig_box, &score), pred), (ellipse, shell)) in
            boxes.iter().zip(scores).zip(preds).zip(geom_and_shell)
        {
            let mut combined = Vec::with_capacity(pred.embedding.len() + shell.len());
            for v in pred.embedding {
                combined.push(v * 0.72);
            }
            for v in shell {
                combined.push(v * 0.28);
            }
            let combined_norm = l2_normalize(&combined);
            observations.push(DetectionObservation {
                bbox: orig_box,
                det_score: score,
                ellipse,
                bad_prob: pred.bad_prob,
                good_type_probs: pred.good_type_probs,
                bad_type_probs: pred.bad_type_probs,
                embedding: combined_norm,
                patch_anomaly: pred.patch_anomaly,
                jepa_latent: Vec::new(),
            });
        }
        let t_jepa = prof.then(Stopwatch::start);
        if let Some(jepa) = &self.jepa {
            let iw = image.width as f32;
            let ih = image.height as f32;
            let items: Vec<(&[f32], [f32; 4], f32)> = observations
                .iter()
                .map(|o| {
                    (
                        o.embedding.as_slice(),
                        bbox_to_norm_cxcywh(o.bbox, iw, ih),
                        o.patch_anomaly,
                    )
                })
                .collect();
            let latents = jepa
                .temporal
                .encode_observations_batch(&self.device, &items)?;
            for (obs, lat) in observations.iter_mut().zip(latents) {
                obs.jepa_latent = lat;
            }
        }
        if prof {
            let jepa_ms = t_jepa.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            eprintln!(
                "[vis-profile] refine obj={} s2={s2_ms:.2}ms geom={geom_ms:.2}ms jepa={jepa_ms:.2}ms",
                observations.len()
            );
        }
        Ok(observations)
    }

    /// 执行整张 RGB 图像的检测 + 多任务质检 + 轮廓椭圆拟合 + 组合外观嵌入（统一支持 `cnn_fpn` 与 `rf_detr`）。
    pub fn detect(
        &self,
        image: &RgbImage,
        score_override: Option<f32>,
    ) -> Result<DetectOutput, String> {
        self.detect_with_tracks(image, score_override, &[])
    }

    /// 带时序 OT-JEPA 活跃轨迹先验（Track Queries）的整帧推理（连续视频流中由 `InspectionTracker::active_track_priors` 提供）。
    pub fn detect_with_tracks(
        &self,
        image: &RgbImage,
        score_override: Option<f32>,
        track_priors: &[TrackQueryPrior],
    ) -> Result<DetectOutput, String> {
        self.detect_with_tracks_view(image.as_view(), score_override, track_priors)
    }

    /// 零拷贝只读 RGB24 视图整帧推理（供 `Task::run` 与流式热路径复用，免去整帧像素复制）。
    pub fn detect_with_tracks_view(
        &self,
        image: RgbView<'_>,
        score_override: Option<f32>,
        track_priors: &[TrackQueryPrior],
    ) -> Result<DetectOutput, String> {
        with_cpu_approximate(self.cpu_approximate, || {
            self.detect_with_tracks_inner(image, score_override, track_priors)
        })
    }

    fn detect_with_tracks_inner(
        &self,
        image: RgbView<'_>,
        score_override: Option<f32>,
        track_priors: &[TrackQueryPrior],
    ) -> Result<DetectOutput, String> {
        let timer = Stopwatch::start();
        let prof = cpu_profile_enabled();
        let t_lb = prof.then(Stopwatch::start);
        let lb = image.letterbox(self.config.input_size);
        let lb_ms = t_lb.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let score_thr = score_override.unwrap_or(self.config.score_threshold);

        let t_s1 = prof.then(Stopwatch::start);
        let observations = match &self.detector {
            DetectorBackend::RfDetr(det) => {
                let dino = self.dino.as_ref().ok_or("RF-DETR 缺少共享 DINOv2 主干")?;
                let normed = normalize_imagenet_hwc(&lb.tensor);
                let vit_feat = dino.forward(
                    &self.device,
                    &normed,
                    self.config.input_size,
                    self.config.input_size,
                )?;
                let raw = det.run_with_tracks(
                    &self.device,
                    &vit_feat,
                    &self.config,
                    score_thr,
                    track_priors,
                )?;
                if raw.is_empty() {
                    Vec::new()
                } else if self.crop_net.is_some() {
                    let boxes: Vec<BBox> = raw
                        .iter()
                        .map(|d| lb.unmap_box(d.lb_box.x1, d.lb_box.y1, d.lb_box.x2, d.lb_box.y2))
                        .collect();
                    let scores: Vec<f32> = raw.iter().map(|d| d.score).collect();
                    self.refine_with_crop_backend(image, &boxes, &scores)?
                } else {
                    let mut obs_out = Vec::with_capacity(raw.len());
                    for d in raw {
                        let orig_box =
                            lb.unmap_box(d.lb_box.x1, d.lb_box.y1, d.lb_box.x2, d.lb_box.y2);
                        let ellipse = image.extract_foreground_ellipse(orig_box);
                        let shell = image.shell_descriptor(orig_box);
                        let mut combined = Vec::with_capacity(d.embedding.len() + shell.len());
                        for v in d.embedding {
                            combined.push(v * 0.72);
                        }
                        for v in shell {
                            combined.push(v * 0.28);
                        }
                        let embedding = l2_normalize(&combined);
                        let jepa_latent = if let Some(jepa) = &self.jepa {
                            jepa.temporal.encode_observation(
                                &self.device,
                                &embedding,
                                bbox_to_norm_cxcywh(
                                    orig_box,
                                    image.width as f32,
                                    image.height as f32,
                                ),
                                0.0,
                            )?
                        } else {
                            Vec::new()
                        };
                        obs_out.push(DetectionObservation {
                            bbox: orig_box,
                            det_score: d.score,
                            ellipse,
                            bad_prob: d.bad_prob,
                            good_type_probs: d.good_type_probs,
                            bad_type_probs: d.bad_type_probs,
                            embedding,
                            patch_anomaly: 0.0,
                            jepa_latent,
                        });
                    }
                    obs_out
                }
            }
            DetectorBackend::CnnFpn(cnn) => {
                let PyramidOutput {
                    p3,
                    p3_h,
                    p3_w,
                    pred_p3,
                    pred_p4,
                } = self.forward_pyramid(&lb.tensor)?;

                let mut candidates = Vec::new();
                decode_scale(&pred_p3, p3_h, p3_w, 8.0, score_thr, &mut candidates);
                decode_scale(
                    &pred_p4,
                    p3_h / 2,
                    p3_w / 2,
                    16.0,
                    score_thr,
                    &mut candidates,
                );
                let kept = nms(&mut candidates, self.config.nms_iou_threshold, 160);

                if kept.is_empty() {
                    Vec::new()
                } else if self.crop_net.is_some() {
                    let boxes: Vec<BBox> = kept
                        .iter()
                        .map(|c| lb.unmap_box(c.lb_box.x1, c.lb_box.y1, c.lb_box.x2, c.lb_box.y2))
                        .collect();
                    let scores: Vec<f32> = kept.iter().map(|c| c.score).collect();
                    self.refine_with_crop_backend(image, &boxes, &scores)?
                } else {
                    let rois: Vec<RoiBox> = kept
                        .iter()
                        .map(|c| RoiBox {
                            x1: c.lb_box.x1 / 8.0,
                            y1: c.lb_box.y1 / 8.0,
                            x2: c.lb_box.x2 / 8.0,
                            y2: c.lb_box.y2 / 8.0,
                        })
                        .collect();

                    let rs = self.config.roi_size;
                    let fpn_c = self.config.fpn_channels;
                    let pooled = roi_align2d_array(&p3, p3_h, p3_w, fpn_c, &rois, rs, rs, 2)?;
                    let per_roi = rs * rs * fpn_c;

                    let batch_feat = if !self.device.is_gpu() && kept.len() >= 2 {
                        let pooled_host = pooled.to_vec()?;
                        let results: Vec<Result<Vec<f32>, String>> =
                            parallel_map(kept.len(), rs * rs * fpn_c * 32, &|i| {
                                let slice = Array::Host(
                                    pooled_host[i * per_roi..(i + 1) * per_roi].to_vec(),
                                );
                                let (conv_out, ch, cw) = cnn.roi_conv.run(&slice, rs, rs)?;
                                let conv_out = Activation::Silu.run(conv_out)?;
                                GlobalAvgPool2d::run(&conv_out, ch, cw, fpn_c)?.into_vec()
                            });
                        let gap_vecs = results.into_iter().collect::<Result<Vec<_>, _>>()?;
                        let mut roi_vecs = Vec::with_capacity(kept.len() * fpn_c);
                        for g in gap_vecs {
                            roi_vecs.extend_from_slice(&g);
                        }
                        self.device.array(roi_vecs)?
                    } else {
                        let (conv_out, ch, cw) =
                            cnn.roi_conv.run_batch_flat(&pooled, kept.len(), rs, rs)?;
                        let conv_out = Activation::Silu.run(conv_out)?;
                        let per_out = ch * cw * fpn_c;
                        let mut roi_gaps = Vec::with_capacity(kept.len());
                        for i in 0..kept.len() {
                            let slice = conv_out.slice(i * per_out, per_out)?;
                            roi_gaps.push(GlobalAvgPool2d::run(&slice, ch, cw, fpn_c)?);
                        }
                        Array::concat(&roi_gaps)?
                    };
                    let hidden = Activation::Silu.run(cnn.head_fc.run(&batch_feat)?)?;

                    let qual_arr = cnn.quality_head.run(&hidden)?;
                    let good_arr = match &cnn.good_type_head {
                        Some(h) => Some(h.run(&hidden)?),
                        None => None,
                    };
                    let bad_arr = match &cnn.bad_type_head {
                        Some(h) => Some(h.run(&hidden)?),
                        None => None,
                    };
                    let embed_arr = cnn.embed_head.run(&hidden)?;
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
                    let edim = self.config.embed_dim;

                    let mut observations = Vec::with_capacity(kept.len());
                    for (i, cand) in kept.iter().enumerate() {
                        let orig_box = lb.unmap_box(
                            cand.lb_box.x1,
                            cand.lb_box.y1,
                            cand.lb_box.x2,
                            cand.lb_box.y2,
                        );
                        let ellipse = image.extract_foreground_ellipse(orig_box);
                        let bad_prob = sigmoid(qual_logits[i]);

                        let good_type_probs = if let Some(gl) = &good_logits {
                            let k = self.config.good_types.len();
                            let probs = softmax(&gl[i * k..(i + 1) * k]);
                            self.config.good_types.iter().cloned().zip(probs).collect()
                        } else {
                            Vec::new()
                        };

                        let bad_type_probs = if let Some(bl) = &bad_logits {
                            let k = self.config.bad_types.len();
                            self.config
                                .bad_types
                                .iter()
                                .cloned()
                                .zip(bl[i * k..(i + 1) * k].iter().map(|&v| sigmoid(v)))
                                .collect()
                        } else {
                            Vec::new()
                        };

                        let neural = l2_normalize(&embeds[i * edim..(i + 1) * edim]);
                        let shell = image.shell_descriptor(orig_box);
                        let mut combined = Vec::with_capacity(edim + shell.len());
                        for v in neural {
                            combined.push(v * 0.72);
                        }
                        for v in shell {
                            combined.push(v * 0.28);
                        }
                        let embedding = l2_normalize(&combined);
                        let jepa_latent = if let Some(jepa) = &self.jepa {
                            jepa.temporal.encode_observation(
                                &self.device,
                                &embedding,
                                bbox_to_norm_cxcywh(
                                    orig_box,
                                    image.width as f32,
                                    image.height as f32,
                                ),
                                0.0,
                            )?
                        } else {
                            Vec::new()
                        };

                        observations.push(DetectionObservation {
                            bbox: orig_box,
                            det_score: cand.score,
                            ellipse,
                            bad_prob,
                            good_type_probs,
                            bad_type_probs,
                            embedding,
                            patch_anomaly: 0.0,
                            jepa_latent,
                        });
                    }
                    observations
                }
            }
        };

        let total_ms = timer.elapsed().as_secs_f64() * 1000.0;
        if prof {
            let body_ms = t_s1.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            eprintln!(
                "[vis-profile] frame obj={} lb={lb_ms:.2}ms body={body_ms:.2}ms total={total_ms:.2}ms",
                observations.len()
            );
        }

        Ok(DetectOutput {
            observations,
            inference_ms: total_ms,
        })
    }
}

/// 由目录（`config.json` + `model.safetensors`）打包为单个原生 `.nncoss` 模型包（`kind = "vision"`）。
pub fn pack(
    directory: &Path,
    output: &Path,
    _precision: nncoss_nn::WritePrecision,
) -> Result<Packed, String> {
    nncoss_nn::pack(directory, output, KIND, VisionModel::from_source)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn crop_box_with_margin(image: &RgbImage, bbox: BBox, margin: f32) -> RgbImage {
    crop_box_with_margin_view(image.as_view(), bbox, margin)
}

pub(crate) fn crop_box_with_margin_view(image: RgbView<'_>, bbox: BBox, margin: f32) -> RgbImage {
    let bw = bbox.width().max(2.0);
    let bh = bbox.height().max(2.0);
    let pad_x = bw * margin;
    let pad_y = bh * margin;
    let x1 = (bbox.x1 - pad_x).floor().max(0.0) as usize;
    let y1 = (bbox.y1 - pad_y).floor().max(0.0) as usize;
    let x2 = (bbox.x2 + pad_x)
        .ceil()
        .min(image.width as f32)
        .max(x1 as f32 + 1.0) as usize;
    let y2 = (bbox.y2 + pad_y)
        .ceil()
        .min(image.height as f32)
        .max(y1 as f32 + 1.0) as usize;
    image.crop(x1, y1, x2.saturating_sub(x1), y2.saturating_sub(y1))
}

/// 对单果裁切做确定性 Letterbox + 内切椭圆四角中和掩码：
/// 完整保留 `r <= 0.98` 内全部果壳、边缘虫眼、裂纹与风干褶皱原像素，仅将 `r >= 1.14` 以外纯桌面四角
/// 平滑中和为与 Letterbox 填充一致的中性灰 `0.5`，在训练与推理两端消除桌面背景色捷径而不损伤边缘缺陷。
pub(crate) fn letterbox_crop_for_classifier(image: &RgbImage, crop_size: usize) -> Vec<f32> {
    let mut lb = image.letterbox(crop_size);
    apply_ellipse_corner_mask(
        &mut lb.tensor,
        crop_size,
        lb.pad_x,
        lb.pad_y,
        (image.width as f32 * lb.scale).max(1.0),
        (image.height as f32 * lb.scale).max(1.0),
    );
    lb.tensor
}

pub(crate) fn apply_ellipse_corner_mask(
    tensor: &mut [f32],
    sz: usize,
    pad_x: f32,
    pad_y: f32,
    active_w: f32,
    active_h: f32,
) {
    let cx = pad_x + 0.5 * active_w;
    let cy = pad_y + 0.5 * active_h;
    let rx = (0.5 * active_w).max(1.0);
    let ry = (0.5 * active_h).max(1.0);
    for y in 0..sz {
        let dy = (y as f32 + 0.5 - cy) / ry;
        let dy2 = dy * dy;
        for x in 0..sz {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let r2 = dx * dx + dy2;
            if r2 <= 0.98 * 0.98 {
                continue;
            }
            let off = (y * sz + x) * 3;
            if r2 >= 1.14 * 1.14 {
                tensor[off] = 0.5;
                tensor[off + 1] = 0.5;
                tensor[off + 2] = 0.5;
            } else {
                let t = ((r2.sqrt() - 0.98) / 0.16).clamp(0.0, 1.0);
                let keep = 1.0 - t;
                tensor[off] = tensor[off] * keep + 0.5 * t;
                tensor[off + 1] = tensor[off + 1] * keep + 0.5 * t;
                tensor[off + 2] = tensor[off + 2] * keep + 0.5 * t;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    lb_box: BBox,
    score: f32,
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + exp(-clamped))
}

pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits
        .iter()
        .map(|&v| exp((v - max).clamp(-30.0, 0.0)))
        .collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|v| v / sum).collect()
}

fn decode_scale(
    pred: &[f32],
    h: usize,
    w: usize,
    stride: f32,
    score_thr: f32,
    out: &mut Vec<Candidate>,
) {
    debug_assert_eq!(pred.len(), h * w * 5);
    for gy in 0..h {
        for gx in 0..w {
            let off = (gy * w + gx) * 5;
            let score = sigmoid(pred[off]);
            if score < score_thr {
                continue;
            }
            let cx = (gx as f32 + sigmoid(pred[off + 1])) * stride;
            let cy = (gy as f32 + sigmoid(pred[off + 2])) * stride;
            let bw = exp(pred[off + 3].clamp(-4.0, 4.0)) * stride * 2.0;
            let bh = exp(pred[off + 4].clamp(-4.0, 4.0)) * stride * 2.0;
            out.push(Candidate {
                lb_box: BBox {
                    x1: cx - 0.5 * bw,
                    y1: cy - 0.5 * bh,
                    x2: cx + 0.5 * bw,
                    y2: cy + 0.5 * bh,
                },
                score,
            });
        }
    }
}

fn bbox_iomin(a: BBox, b: BBox) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let min_area = a.area().min(b.area()).max(1e-6);
    inter / min_area
}

fn is_duplicate_box(a: BBox, b: BBox, iou_thr: f32) -> bool {
    let iou = a.iou(b);
    if iou > iou_thr || bbox_iomin(a, b) > 0.62 {
        return true;
    }
    // 抑制 P3(stride=8) 与 P4(stride=16) 跨尺度对同一板栗产生的轻微偏移双框：
    // 紧挨的两颗板栗中心距约为直径（≥ 0.70 × 对角线）且 IoU < 0.12，绝不会误伤真实邻果。
    if iou >= 0.22 {
        let dx = a.cx() - b.cx();
        let dy = a.cy() - b.cy();
        let dist = (dx * dx + dy * dy).sqrt();
        let diag_a = a.width().hypot(a.height());
        let diag_b = b.width().hypot(b.height());
        let min_diag = diag_a.min(diag_b).max(1.0);
        if dist < 0.36 * min_diag {
            return true;
        }
    }
    false
}

fn nms(candidates: &mut [Candidate], iou_thr: f32, max_det: usize) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for cand in candidates.iter().copied() {
        if kept
            .iter()
            .all(|other| !is_duplicate_box(cand.lb_box, other.lb_box, iou_thr))
        {
            kept.push(cand);
            if kept.len() >= max_det {
                break;
            }
        }
    }
    kept
}

/// 原始 IEEE-754 位级逐项核对两个 `f32` 切片（拒绝非有限值、空张量与长度不一致）。
/// 返回允许的次正规数 FTZ 归零计数（硬件未触发 FTZ 时恒为 0）。
pub fn verify_f32_slice_bit_exact(
    label: &str,
    a: &[f32],
    b: &[f32],
    require_non_empty: bool,
) -> Result<usize, String> {
    if require_non_empty && a.is_empty() {
        return Err(format!("{label}：结果为空（预期非空）"));
    }
    if a.len() != b.len() {
        return Err(format!(
            "{label}：长度不匹配（左 {} vs 右 {}）",
            a.len(),
            b.len()
        ));
    }
    let mut ftz = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "{label}[{i}] 含非有限浮点值（左 {x:?} [0x{:08x}] vs 右 {y:?} [0x{:08x}]）",
                x.to_bits(),
                y.to_bits()
            ));
        }
        if x.to_bits() != y.to_bits() {
            if (x.is_subnormal() && y == 0.0) || (y.is_subnormal() && x == 0.0) {
                ftz += 1;
            } else {
                return Err(format!(
                    "{label}[{i}] 原始浮点位不一致：左 {x:e} (0x{:08x}) vs 右 {y:e} (0x{:08x})",
                    x.to_bits(),
                    y.to_bits()
                ));
            }
        }
    }
    Ok(ftz)
}

fn verify_f32_scalar_bit_exact(label: &str, x: f32, y: f32) -> Result<usize, String> {
    verify_f32_slice_bit_exact(label, &[x], &[y], true)
}

/// 对两份 `DetectionObservation` 列表执行严格非空、全字段、原始 `f32::to_bits()` 逐位一致性核对。
/// 返回 `(核对的原始 f32 字段总数, 次正规数 FTZ 计数)`。
pub fn verify_observations_bit_exact(
    min_expected: usize,
    cpu: &[DetectionObservation],
    gpu: &[DetectionObservation],
) -> Result<(usize, usize), String> {
    if cpu.len() != gpu.len() {
        return Err(format!(
            "目标数不一致：CPU {} 个 vs GPU {} 个（拒绝截断比较）",
            cpu.len(),
            gpu.len()
        ));
    }
    if cpu.len() < min_expected {
        return Err(format!(
            "目标数不足：实际 {} 个，预期至少 {} 个",
            cpu.len(),
            min_expected
        ));
    }
    let mut fields = 0usize;
    let mut ftz = 0usize;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let scalars: [(&str, f32, f32); 14] = [
            ("bbox.x1", c.bbox.x1, g.bbox.x1),
            ("bbox.y1", c.bbox.y1, g.bbox.y1),
            ("bbox.x2", c.bbox.x2, g.bbox.x2),
            ("bbox.y2", c.bbox.y2, g.bbox.y2),
            ("det_score", c.det_score, g.det_score),
            ("ellipse.cx", c.ellipse.cx, g.ellipse.cx),
            ("ellipse.cy", c.ellipse.cy, g.ellipse.cy),
            ("ellipse.major_px", c.ellipse.major_px, g.ellipse.major_px),
            ("ellipse.minor_px", c.ellipse.minor_px, g.ellipse.minor_px),
            (
                "ellipse.angle_rad",
                c.ellipse.angle_rad,
                g.ellipse.angle_rad,
            ),
            ("ellipse.area_px2", c.ellipse.area_px2, g.ellipse.area_px2),
            ("ellipse.solidity", c.ellipse.solidity, g.ellipse.solidity),
            ("bad_prob", c.bad_prob, g.bad_prob),
            ("patch_anomaly", c.patch_anomaly, g.patch_anomaly),
        ];
        for (name, x, y) in scalars {
            ftz += verify_f32_scalar_bit_exact(&format!("obj[{i}].{name}"), x, y)?;
            fields += 1;
        }
        if c.good_type_probs.len() != g.good_type_probs.len() {
            return Err(format!(
                "obj[{i}].good_type_probs 项数不一致：{} vs {}",
                c.good_type_probs.len(),
                g.good_type_probs.len()
            ));
        }
        for (k, ((cl, cv), (gl, gv))) in
            c.good_type_probs.iter().zip(&g.good_type_probs).enumerate()
        {
            if cl != gl {
                return Err(format!(
                    "obj[{i}].good_type_probs[{k}] 标签不一致：{cl} vs {gl}"
                ));
            }
            ftz += verify_f32_scalar_bit_exact(&format!("obj[{i}].good[{cl}]"), *cv, *gv)?;
            fields += 1;
        }
        if c.bad_type_probs.len() != g.bad_type_probs.len() {
            return Err(format!(
                "obj[{i}].bad_type_probs 项数不一致：{} vs {}",
                c.bad_type_probs.len(),
                g.bad_type_probs.len()
            ));
        }
        for (k, ((cl, cv), (gl, gv))) in c.bad_type_probs.iter().zip(&g.bad_type_probs).enumerate()
        {
            if cl != gl {
                return Err(format!(
                    "obj[{i}].bad_type_probs[{k}] 标签不一致：{cl} vs {gl}"
                ));
            }
            ftz += verify_f32_scalar_bit_exact(&format!("obj[{i}].bad[{cl}]"), *cv, *gv)?;
            fields += 1;
        }
        ftz += verify_f32_slice_bit_exact(
            &format!("obj[{i}].embedding"),
            &c.embedding,
            &g.embedding,
            false,
        )?;
        fields += c.embedding.len();
        ftz += verify_f32_slice_bit_exact(
            &format!("obj[{i}].jepa_latent"),
            &c.jepa_latent,
            &g.jepa_latent,
            false,
        )?;
        fields += c.jepa_latent.len();
    }
    Ok((fields, ftz))
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use crate::geometry::ContourEllipse;

    fn sample_obs() -> DetectionObservation {
        DetectionObservation {
            bbox: BBox {
                x1: 10.25,
                y1: 20.5,
                x2: 64.75,
                y2: 80.0,
            },
            det_score: 0.9125,
            ellipse: ContourEllipse {
                cx: 37.5,
                cy: 50.25,
                major_px: 54.0,
                minor_px: 48.0,
                angle_rad: 0.25,
                area_px2: 2035.0,
                solidity: 0.94,
            },
            bad_prob: 0.125,
            good_type_probs: vec![("普通圆果".into(), 0.75), ("优质大果".into(), 0.25)],
            bad_type_probs: vec![("虫眼".into(), 0.05), ("霉变".into(), 0.02)],
            embedding: vec![0.5, -0.5, 0.5, 0.5],
            patch_anomaly: 0.375,
            jepa_latent: vec![0.125, -0.25],
        }
    }

    #[test]
    fn parity_checker_rejects_empty_missing_extra_nonfinite_and_1ulp() {
        let obs = sample_obs();
        let (fields, ftz) = verify_observations_bit_exact(
            1,
            std::slice::from_ref(&obs),
            std::slice::from_ref(&obs),
        )
        .expect("完全一致的非空观测应通过");
        assert_eq!(fields, 24);
        assert_eq!(ftz, 0);

        // 1) 空结果在预期非空时必须失败
        assert!(verify_observations_bit_exact(1, &[], &[]).is_err());
        assert!(verify_f32_slice_bit_exact("empty", &[], &[], true).is_err());

        // 2) 缺项 / 多项必须失败（禁止 zip 截短）
        assert!(
            verify_observations_bit_exact(
                1,
                &[obs.clone(), obs.clone()],
                std::slice::from_ref(&obs)
            )
            .is_err()
        );
        assert!(
            verify_observations_bit_exact(
                1,
                std::slice::from_ref(&obs),
                &[obs.clone(), obs.clone()]
            )
            .is_err()
        );

        // 3) 非有限值（NaN / +Inf / -Inf）即使双边相同也必须失败
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut o_bad = obs.clone();
            o_bad.bad_prob = bad_val;
            assert!(verify_observations_bit_exact(1, &[o_bad.clone()], &[o_bad]).is_err());
            let mut o_emb = obs.clone();
            o_emb.embedding[2] = bad_val;
            assert!(verify_observations_bit_exact(1, &[o_emb.clone()], &[o_emb]).is_err());
        }

        // 4) 1-ULP 原始浮点位差异必须失败（包含 bad_prob、bbox、embedding、jepa_latent）
        let mut o_ulp = obs.clone();
        o_ulp.bad_prob = f32::from_bits(o_ulp.bad_prob.to_bits() + 1);
        assert!(verify_observations_bit_exact(1, std::slice::from_ref(&obs), &[o_ulp]).is_err());

        let mut o_emb_ulp = obs.clone();
        o_emb_ulp.embedding[0] = f32::from_bits(o_emb_ulp.embedding[0].to_bits() + 1);
        assert!(
            verify_observations_bit_exact(1, std::slice::from_ref(&obs), &[o_emb_ulp]).is_err()
        );

        let mut o_jepa_ulp = obs.clone();
        o_jepa_ulp.jepa_latent[1] = f32::from_bits(o_jepa_ulp.jepa_latent[1].to_bits() + 1);
        assert!(
            verify_observations_bit_exact(1, std::slice::from_ref(&obs), &[o_jepa_ulp]).is_err()
        );

        // 5) 细类标签顺序/名称不一致必须失败
        let mut o_lbl = obs.clone();
        o_lbl.bad_type_probs[0].0 = "裂口".into();
        assert!(verify_observations_bit_exact(1, &[obs], &[o_lbl]).is_err());
    }
}
