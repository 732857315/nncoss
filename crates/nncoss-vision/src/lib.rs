//! `nncoss-vision`：统一实时视觉质检与多目标持久锁定引擎。
//!
//! 全部神经网络前向仅依赖 `nncoss-nn` 通用层（`Conv2d`、`Upsample2d`、`GlobalAvgPool2d`、
//! `roi_align2d_array`、`Linear`、`Activation::Silu`），同一份代码在 CPU、Vulkan GPU 与
//! WebAssembly（`wasm32-unknown-unknown`）上运行并保持数值一致。
//!
//! 核心能力：
//! - 多尺度无锚框检测 + RoIAlign 多任务分类（必选好／坏 + 可选好果细类 + 可选坏果多标签缺陷）；
//! - 持续视频追踪 + 跨图／跨中断多视角 Re-ID（判断是不是之前的板栗）；
//! - 不可逆单调坏果锁存状态机（好果一旦露出缺陷或变坏即永久锁存为坏果，绝不回退）；
//! - 物理尺度标定、前景椭圆轮廓拟合、多视角三轴空间体积与满果理论重量估算及同批尺寸对比。

#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
pub mod config;
#[cfg(not(target_arch = "wasm32"))]
mod dino_train;
pub mod geometry;
pub mod image;
pub mod jepa;
#[cfg(not(target_arch = "wasm32"))]
mod jepa_train;
pub mod model;
pub mod rfdetr;
#[cfg(not(target_arch = "wasm32"))]
pub mod self_train;
mod task;
pub mod tracker;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;

use std::path::{Path, PathBuf};

pub use config::{
    CropArch, DetectorArch, DinoBackboneConfig, JepaConfig, LatchPolicy, MODEL_TYPE, PhysicalPrior,
    RfDetrConfig, SizeGradeRule, VisionConfig,
};
pub use geometry::{
    ContourEllipse, MultiViewGeometry, PhysicalEstimate, ScaleCalibration,
    annotate_batch_comparison,
};
pub use image::{Letterbox, RgbImage};
pub use jepa::{JepaWorldModel, PatchAnomalyReport, TrackQueryPrior};
pub use model::{DetectOutput, PyramidOutput, VisionModel, pack};
#[cfg(not(target_arch = "wasm32"))]
pub use self_train::{OnlineSelfTrainConfig, ProductionSelfTrainer, SelfTrainSnapshot};
pub use task::{VisionTask, load_task};
pub use tracker::{
    BBox, ChestnutRecord, DefectEvidence, DetectionObservation, FrameInspection, FrameSummary,
    InspectionArchive, InspectionTracker, MatchSource, MultiViewGallery, QualityVerdict,
    TrackedObject,
};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{TrainOptions, TrainReport, demo_sequence, train_vision};

/// 模型包清单中记录的种类。
pub const KIND: &str = "vision";

/// 在 `root` 下查找视觉质检模型包（`kind = "vision"`）或目录（`config.json` 含 `nncoss_vision`）。
pub fn find_model(root: &Path) -> Option<PathBuf> {
    nncoss_nn::find_models(root, KIND, |path| {
        let cfg = path.join("config.json");
        cfg.is_file()
            && std::fs::read_to_string(&cfg)
                .ok()
                .is_some_and(|text| text.contains(MODEL_TYPE))
    })
    .into_iter()
    .next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nncoss_nn::Source;
    use std::collections::BTreeMap;

    fn write_safetensors_f32(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, shape, data) in tensors {
            let bytes = data.len() * 4;
            header.insert(
                name.into(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for &(_, _, data) in tensors {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, out).unwrap();
    }

    /// 构造微型确定性 VisionModel 权重目录，验证打包 `.nncoss`、CPU/GPU 前向一致与完整 Task 闭环。
    fn build_tiny_model_dir(dir: &Path, crop_size: usize) -> VisionConfig {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = VisionConfig {
            input_size: 64,
            crop_size,
            channels: [4, 8, 8, 8],
            fpn_channels: 8,
            roi_size: 3,
            embed_dim: 8,
            score_threshold: 0.40,
            ..VisionConfig::chestnut_default()
        };
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();

        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        fn add(
            tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
            name: &str,
            shape: &[usize],
            seed: u32,
            bias_val: Option<f32>,
        ) {
            let n: usize = shape.iter().product();
            let data = if let Some(v) = bias_val {
                vec![v; n]
            } else {
                (0..n)
                    .map(|i| {
                        let m = (i as u32)
                            .wrapping_mul(2_654_435_761)
                            .wrapping_add(seed.wrapping_mul(131));
                        (((m >> 10) % 201) as f32 / 100.0 - 1.0) * 0.08
                    })
                    .collect()
            };
            tensors.insert(name.into(), (shape.to_vec(), data));
        }
        fn add_conv(
            tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
            prefix: &str,
            out_c: usize,
            in_c: usize,
            k: usize,
            seed: u32,
            b: f32,
        ) {
            add(
                tensors,
                &format!("{prefix}.weight"),
                &[out_c, in_c, k, k],
                seed,
                None,
            );
            add(
                tensors,
                &format!("{prefix}.bias"),
                &[out_c],
                seed + 1,
                Some(b),
            );
        }
        fn add_linear(
            tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
            prefix: &str,
            out_c: usize,
            in_c: usize,
            seed: u32,
            b: f32,
        ) {
            add(
                tensors,
                &format!("{prefix}.weight"),
                &[out_c, in_c],
                seed,
                None,
            );
            add(
                tensors,
                &format!("{prefix}.bias"),
                &[out_c],
                seed + 1,
                Some(b),
            );
        }

        let c = cfg.channels;
        let in_cs = [3, c[0], c[1], c[2]];
        for s in 0..4 {
            let p = format!("backbone.s{}", s + 1);
            add_conv(
                &mut tensors,
                &format!("{p}.down"),
                c[s],
                in_cs[s],
                3,
                10 + s as u32 * 10,
                0.0,
            );
            add_conv(
                &mut tensors,
                &format!("{p}.res1"),
                c[s],
                c[s],
                3,
                12 + s as u32 * 10,
                0.0,
            );
            add_conv(
                &mut tensors,
                &format!("{p}.res2"),
                c[s],
                c[s],
                3,
                14 + s as u32 * 10,
                0.0,
            );
        }
        let f = cfg.fpn_channels;
        add_conv(&mut tensors, "neck.lat4", f, c[3], 1, 60, 0.0);
        add_conv(&mut tensors, "neck.lat3", f, c[2], 1, 62, 0.0);
        add_conv(&mut tensors, "neck.p3_fuse", f, f, 3, 64, 0.0);
        add_conv(&mut tensors, "det.p3.conv", f, f, 3, 70, 0.0);
        add_conv(&mut tensors, "det.p3.pred", 5, f, 1, 72, 0.0);
        // 让 P4 中心网格偏置略正，确保微型合成模型能产生稳定候选框用于全链路验证
        add_conv(&mut tensors, "det.p4.conv", f, f, 3, 74, 0.0);
        add(&mut tensors, "det.p4.pred.weight", &[5, f, 1, 1], 76, None);
        tensors.insert(
            "det.p4.pred.bias".into(),
            (vec![5], vec![0.3, 0.0, 0.0, 0.1, 0.1]),
        );

        add_conv(&mut tensors, "roi.conv", f, f, 3, 80, 0.0);
        add_linear(&mut tensors, "roi.fc", f, f, 82, 0.0);
        add_linear(&mut tensors, "roi.quality", 1, f, 84, -0.5);
        add_linear(
            &mut tensors,
            "roi.good_types",
            cfg.good_types.len(),
            f,
            86,
            0.0,
        );
        add_linear(
            &mut tensors,
            "roi.bad_types",
            cfg.bad_types.len(),
            f,
            88,
            -1.0,
        );
        add_linear(&mut tensors, "roi.embed", cfg.embed_dim, f, 90, 0.0);

        if cfg.crop_size > 0 {
            for s in 0..4 {
                let p = format!("crop.s{}", s + 1);
                add_conv(
                    &mut tensors,
                    &format!("{p}.down"),
                    c[s],
                    in_cs[s],
                    3,
                    110 + s as u32 * 10,
                    0.0,
                );
                add_conv(
                    &mut tensors,
                    &format!("{p}.res1"),
                    c[s],
                    c[s],
                    3,
                    112 + s as u32 * 10,
                    0.0,
                );
                add_conv(
                    &mut tensors,
                    &format!("{p}.res2"),
                    c[s],
                    c[s],
                    3,
                    114 + s as u32 * 10,
                    0.0,
                );
            }
            add_linear(&mut tensors, "crop.fc", f, c[3] * 2, 160, 0.0);
            add_linear(&mut tensors, "crop.quality", 1, f, 162, -0.3);
            add_linear(
                &mut tensors,
                "crop.good_types",
                cfg.good_types.len(),
                f,
                164,
                0.0,
            );
            add_linear(
                &mut tensors,
                "crop.bad_types",
                cfg.bad_types.len(),
                f,
                166,
                -0.8,
            );
            add_linear(&mut tensors, "crop.embed", cfg.embed_dim, f, 168, 0.0);
        }

        let refs: Vec<(&str, &[usize], &[f32])> = tensors
            .iter()
            .map(|(k, (s, d))| (k.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_safetensors_f32(&dir.join("model.safetensors"), &refs);
        cfg
    }

    #[test]
    fn pack_load_and_task_roundtrip() {
        let root = std::env::temp_dir().join(format!("nncoss-vision-test-{}", std::process::id()));
        let dir = root.join("src");
        let pkg = root.join("tiny-vision.nncoss");
        let _ = std::fs::remove_dir_all(&root);
        build_tiny_model_dir(&dir, 0);

        let packed = pack(&dir, &pkg, nncoss_nn::WritePrecision::F32).unwrap();
        assert!(packed.bytes > 0);

        let source = Source::open(&pkg).unwrap();
        assert_eq!(source.kind(), Some(KIND));
        let task = load_task(&source, &nncoss_nn::task::Options::default()).unwrap();

        let img = RgbImage::new(64, 64, vec![120u8; 64 * 64 * 3]).unwrap();
        let png = img.encode_png().unwrap();
        let out = task
            .run(
                &serde_json::json!({
                    "mm_per_px": 0.5,
                    "annotate": true,
                    "export_archive": true
                }),
                &png,
            )
            .unwrap();
        assert_eq!(out.json["frame_index"], 1);
        assert!(
            out.json["objects"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        assert!(!out.bytes.is_empty());
        assert!(RgbImage::decode(&out.bytes).is_ok());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vision_model_gpu_matches_cpu_bit_for_bit() {
        let Ok(gpu) = nncoss_nn::Device::gpu() else {
            if std::env::var("NNCOSS_GPU_REQUIRED").is_ok() {
                panic!("NNCOSS_GPU_REQUIRED 已设置但未找到 Vulkan GPU");
            }
            return;
        };
        let root =
            std::env::temp_dir().join(format!("nncoss-vision-gpu-test-{}", std::process::id()));
        let dir = root.join("src");
        let _ = std::fs::remove_dir_all(&root);
        build_tiny_model_dir(&dir, 32);

        let cpu_model = VisionModel::from_path(&dir).unwrap();
        let gpu_model = VisionModel::from_path(&dir).unwrap().on_device(gpu);
        let img = RgbImage::new(
            64,
            64,
            (0..64 * 64 * 3).map(|i| ((i * 37) % 251) as u8).collect(),
        )
        .unwrap();
        let lb = img.letterbox(64);
        let cpu = cpu_model.forward_pyramid(&lb.tensor).unwrap();
        let gpu = gpu_model.forward_pyramid(&lb.tensor).unwrap();
        assert_eq!((cpu.p3_h, cpu.p3_w), (gpu.p3_h, gpu.p3_w));
        assert_eq!(cpu.p3.into_vec().unwrap(), gpu.p3.into_vec().unwrap());
        assert_eq!(cpu.pred_p3, gpu.pred_p3);
        assert_eq!(cpu.pred_p4, gpu.pred_p4);

        let cpu_det = cpu_model.detect(&img, None).unwrap();
        let gpu_det = gpu_model.detect(&img, None).unwrap();
        assert!(!cpu_det.observations.is_empty());
        assert_eq!(cpu_det.observations.len(), gpu_det.observations.len());
        for (co, go) in cpu_det.observations.iter().zip(&gpu_det.observations) {
            assert!((co.bad_prob - go.bad_prob).abs() <= 1e-6);
            for ((_, cp), (_, gp)) in co.good_type_probs.iter().zip(&go.good_type_probs) {
                assert!((cp - gp).abs() <= 1e-6);
            }
            for ((_, cp), (_, gp)) in co.bad_type_probs.iter().zip(&go.bad_type_probs) {
                assert!((cp - gp).abs() <= 1e-6);
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
