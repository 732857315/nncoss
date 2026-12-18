//! 尺寸标定、前景椭圆轮廓测量、多视角三维空间体积与理论重量估算。
//!
//! 物理模型：
//! - 像素坐标经比例标定（`MmPerPixel` / 已知参照物 / 4 点桌面单应性矩阵）映射至真实毫米；
//! - 随目标在视频中滚转，累积多视角观测的长轴 $L$、中轴 $W$ 与厚度 $T$（未观测到侧面时用
//!   $T = \kappa W$ 扁率先验估计，观测到更窄轮廓时自动收紧）；
//! - 修正三轴椭球体积 $V = K_v \cdot \frac{\pi}{6} \cdot \frac{L W T}{1000}\ (\text{cm}^3)$；
//! - 理论满果重量 $W_{\text{th}} = \rho \cdot V\ (\text{g})$（注：RGB 视觉给出满果理论重量，
//!   用于尺寸/重量对比及配合称重识别暗虫/空壳）。

use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::config::PhysicalPrior;

/// 检测框内前景分割拟合出的二维椭圆轮廓（像素坐标系）。
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ContourEllipse {
    pub cx: f32,
    pub cy: f32,
    /// 长轴全长（像素）。
    pub major_px: f32,
    /// 短轴全长（像素）。
    pub minor_px: f32,
    /// 长轴倾角（弧度）。
    pub angle_rad: f32,
    /// 前景像素面积。
    pub area_px2: f32,
    /// 前景填充度（前景面积 / 拟合椭圆面积，典型 0.70–1.05）。
    pub solidity: f32,
}

/// 相机尺度标定方式。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ScaleCalibration {
    /// 未标定真实尺度：仅输出像素尺寸与同批相对尺寸／相对体积对比。
    #[default]
    PixelsOnly,
    /// 已知正射尺度（毫米／像素）。
    MmPerPixel { mm_per_px: f32 },
    /// 通过画面中已知物理尺寸的参照物（例如 25.0 mm 硬币或标尺）自动换算。
    ReferenceObject { ref_mm: f32, ref_px: f32 },
    /// 平面桌面 3×3 单应性矩阵 $H$：把图像像素 $(u, v, 1)^T$ 映射到物理毫米平面 $(X, Y, W)^T$。
    Homography { matrix: [[f32; 3]; 3] },
}

impl ScaleCalibration {
    /// 由桌面 4 个像素角点与对应物理毫米坐标求解 3×3 单应性矩阵（8 自由度高斯消元）。
    pub fn from_four_points(
        src_px: [(f32, f32); 4],
        dst_mm: [(f32, f32); 4],
    ) -> Result<Self, String> {
        let mut a = [[0.0f64; 9]; 8];
        for i in 0..4 {
            let (u, v) = (src_px[i].0 as f64, src_px[i].1 as f64);
            let (x, y) = (dst_mm[i].0 as f64, dst_mm[i].1 as f64);
            a[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v, x];
            a[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v, y];
        }
        // 列主元高斯消元
        for col in 0..8 {
            let mut pivot = col;
            let mut max_abs = a[col][col].abs();
            for (r, row) in a.iter().enumerate().skip(col + 1) {
                if row[col].abs() > max_abs {
                    max_abs = row[col].abs();
                    pivot = r;
                }
            }
            if max_abs < 1e-12 {
                return Err("4 个标定点共线或退化，无法求解单应性矩阵".into());
            }
            a.swap(col, pivot);
            let diag = a[col][col];
            for val in &mut a[col][col..=8] {
                *val /= diag;
            }
            for r in 0..8 {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor.abs() < 1e-15 {
                    continue;
                }
                let pivot_row = a[col];
                for c in col..=8 {
                    a[r][c] -= factor * pivot_row[c];
                }
            }
        }
        let h = [
            [a[0][8] as f32, a[1][8] as f32, a[2][8] as f32],
            [a[3][8] as f32, a[4][8] as f32, a[5][8] as f32],
            [a[6][8] as f32, a[7][8] as f32, 1.0],
        ];
        Ok(Self::Homography { matrix: h })
    }

    pub fn is_calibrated(&self) -> bool {
        !matches!(self, Self::PixelsOnly)
    }

    /// 把像素点 `(u, v)` 映射到物理平面 `(X_mm, Y_mm)`。
    pub fn pixel_to_mm(&self, u: f32, v: f32) -> Option<(f32, f32)> {
        match *self {
            Self::PixelsOnly => None,
            Self::MmPerPixel { mm_per_px } if mm_per_px > 0.0 => {
                Some((u * mm_per_px, v * mm_per_px))
            }
            Self::ReferenceObject { ref_mm, ref_px } if ref_mm > 0.0 && ref_px > 0.0 => {
                let s = ref_mm / ref_px;
                Some((u * s, v * s))
            }
            Self::Homography { matrix: h } => {
                let w = h[2][0] * u + h[2][1] * v + h[2][2];
                if w.abs() < 1e-6 {
                    return None;
                }
                let x = (h[0][0] * u + h[0][1] * v + h[0][2]) / w;
                let y = (h[1][0] * u + h[1][1] * v + h[1][2]) / w;
                Some((x, y))
            }
            _ => None,
        }
    }

    /// 计算像素椭圆在当前位置对应的物理长短轴 `(major_mm, minor_mm)`。
    pub fn ellipse_to_mm(&self, e: &ContourEllipse) -> Option<(f32, f32)> {
        match *self {
            Self::PixelsOnly => None,
            Self::MmPerPixel { mm_per_px } if mm_per_px > 0.0 => {
                Some((e.major_px * mm_per_px, e.minor_px * mm_per_px))
            }
            Self::ReferenceObject { ref_mm, ref_px } if ref_mm > 0.0 && ref_px > 0.0 => {
                let s = ref_mm / ref_px;
                Some((e.major_px * s, e.minor_px * s))
            }
            Self::Homography { .. } => {
                let (cos, sin) = (e.angle_rad.cos(), e.angle_rad.sin());
                let (ha, hb) = (0.5 * e.major_px, 0.5 * e.minor_px);
                let p1 = self.pixel_to_mm(e.cx - cos * ha, e.cy - sin * ha)?;
                let p2 = self.pixel_to_mm(e.cx + cos * ha, e.cy + sin * ha)?;
                let q1 = self.pixel_to_mm(e.cx + sin * hb, e.cy - cos * hb)?;
                let q2 = self.pixel_to_mm(e.cx - sin * hb, e.cy + cos * hb)?;
                let major = ((p2.0 - p1.0).powi(2) + (p2.1 - p1.1).powi(2)).sqrt();
                let minor = ((q2.0 - q1.0).powi(2) + (q2.1 - q1.1).powi(2)).sqrt();
                Some((major.max(minor), major.min(minor)))
            }
            _ => None,
        }
    }
}

/// 单颗锁定板栗的多视角几何累积器（随滚转持续收敛长、宽、厚三轴）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MultiViewGeometry {
    pub observations: u32,
    pub last_major_px: f32,
    pub last_minor_px: f32,
    pub last_area_px2: f32,
    /// 历史观测长轴样本（像素，最多保留最近 64 帧以稳健取分位数）。
    pub major_px_samples: Vec<f32>,
    /// 历史观测短轴样本（像素）。
    pub minor_px_samples: Vec<f32>,
    /// 已标定时保留的物理毫米样本。
    pub major_mm_samples: Vec<f32>,
    pub minor_mm_samples: Vec<f32>,
}

const MAX_GEOM_SAMPLES: usize = 64;

fn push_capped(buf: &mut Vec<f32>, value: f32) {
    if !value.is_finite() || value <= 0.0 {
        return;
    }
    if buf.len() >= MAX_GEOM_SAMPLES {
        buf.remove(0);
    }
    buf.push(value);
}

fn percentile(samples: &[f32], q: f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f32::total_cmp);
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx]
}

/// 输出给调用方的物理尺寸、三维空间体积、理论重量与批次对比结果。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PhysicalEstimate {
    /// 等效像素直径（$\sqrt{d_{\max} d_{\min}}$）。
    pub equivalent_diameter_px: f32,
    /// 相对尺寸（相比当前画面／批次均值的百分比偏差，如 `+12.5` 表示偏大 12.5%）。
    pub relative_size_pct: f32,
    /// 当前可见批次内的大小排名（1 = 最大）。
    pub size_rank: usize,
    /// 当前参与对比的颗数。
    pub batch_count: usize,
    /// 是否已完成物理毫米标定。
    pub calibrated: bool,
    /// 多视角收敛长轴 $L$（mm）。
    pub length_mm: Option<f32>,
    /// 多视角收敛中轴 $W$（mm）。
    pub width_mm: Option<f32>,
    /// 多视角收敛厚度 $T$（mm，滚转露出侧面后自动收紧）。
    pub thickness_mm: Option<f32>,
    /// 修正三轴椭球空间体积 $V$（cm³）。
    pub volume_cm3: Option<f32>,
    /// 满果理论重量 $W_{\text{th}} = \rho V$（g）。
    pub theoretical_weight_g: Option<f32>,
    /// 尺寸／重量商品分级名称（如 特大果 / 大果 / 中果 / 小果）。
    pub size_grade: Option<String>,
    /// 估算所用的密度与视角观测次数。
    pub density_g_cm3: f32,
    pub view_observations: u32,
}

impl MultiViewGeometry {
    pub fn observe(&mut self, ellipse: &ContourEllipse, calibration: &ScaleCalibration) {
        self.observations = self.observations.saturating_add(1);
        self.last_major_px = ellipse.major_px;
        self.last_minor_px = ellipse.minor_px;
        self.last_area_px2 = ellipse.area_px2;
        push_capped(&mut self.major_px_samples, ellipse.major_px);
        push_capped(&mut self.minor_px_samples, ellipse.minor_px);
        if let Some((maj_mm, min_mm)) = calibration.ellipse_to_mm(ellipse) {
            push_capped(&mut self.major_mm_samples, maj_mm);
            push_capped(&mut self.minor_mm_samples, min_mm);
        }
    }

    /// 切换标定比例或切回像素模式时清空旧毫米样本，避免不同比例尺混合。
    pub fn clear_mm_samples(&mut self) {
        self.major_mm_samples.clear();
        self.minor_mm_samples.clear();
    }

    /// 导入外部归档后过滤非有限／非正值并截断到 `MAX_GEOM_SAMPLES`，防止排序 CPU/内存放大。
    pub fn sanitize_limits(&mut self) {
        for buf in [
            &mut self.major_px_samples,
            &mut self.minor_px_samples,
            &mut self.major_mm_samples,
            &mut self.minor_mm_samples,
        ] {
            buf.retain(|v| v.is_finite() && *v > 0.0);
            if buf.len() > MAX_GEOM_SAMPLES {
                let drop_n = buf.len() - MAX_GEOM_SAMPLES;
                buf.drain(..drop_n);
            }
        }
    }

    /// 稳健等效像素直径（供未标定对比与 Re-ID 尺寸一致性检验）。
    pub fn robust_diameter_px(&self) -> f32 {
        let maj = if self.major_px_samples.is_empty() {
            self.last_major_px
        } else {
            percentile(&self.major_px_samples, 0.75)
        };
        let min = if self.minor_px_samples.is_empty() {
            self.last_minor_px
        } else {
            percentile(&self.minor_px_samples, 0.50)
        };
        (maj * min).max(0.0).sqrt()
    }

    /// 稳健等效物理直径（mm），供已标定时的跨距离 Re-ID 尺寸一致性检验。
    pub fn robust_diameter_mm(&self) -> Option<f32> {
        if self.major_mm_samples.is_empty() || self.minor_mm_samples.is_empty() {
            return None;
        }
        let maj = percentile(&self.major_mm_samples, 0.75);
        let min = percentile(&self.minor_mm_samples, 0.50);
        let diam = (maj * min).max(0.0).sqrt();
        (diam.is_finite() && diam > 0.0).then_some(diam)
    }

    /// 计算当前累积的物理尺寸、空间体积与理论重量。
    pub fn estimate(&self, prior: &PhysicalPrior, good_subtype: Option<&str>) -> PhysicalEstimate {
        let density = good_subtype
            .and_then(|sub| prior.subtype_density.get(sub).copied())
            .unwrap_or(prior.density_g_cm3);
        let eq_px = self.robust_diameter_px();

        if self.major_mm_samples.is_empty() {
            return PhysicalEstimate {
                equivalent_diameter_px: eq_px,
                relative_size_pct: 0.0,
                size_rank: 1,
                batch_count: 1,
                calibrated: false,
                length_mm: None,
                width_mm: None,
                thickness_mm: None,
                volume_cm3: None,
                theoretical_weight_g: None,
                size_grade: None,
                density_g_cm3: density,
                view_observations: self.observations,
            };
        }

        // 多视角滚转时：L 取高分位观测最大长轴，W 取中位宽，T 取低分位短轴并与先验扁率取紧界。
        let length_mm = percentile(&self.major_mm_samples, 0.85);
        let width_mm = percentile(&self.minor_mm_samples, 0.70).min(length_mm);
        let prior_thickness = width_mm * prior.default_flatness;
        let thickness_mm = if self.minor_mm_samples.len() >= 4 {
            let observed_thin = percentile(&self.minor_mm_samples, 0.10);
            observed_thin.clamp(width_mm * 0.45, prior_thickness)
        } else {
            prior_thickness
        };

        // V = K_v * (pi / 6) * L * W * T / 1000 (mm³ -> cm³)
        let volume_cm3 =
            prior.form_factor * (PI / 6.0) * (length_mm * width_mm * thickness_mm) / 1000.0;
        let weight_g = density * volume_cm3;
        let eq_mm = (length_mm * width_mm).sqrt();

        let size_grade = prior
            .size_grades
            .iter()
            .find(|rule| eq_mm >= rule.min_diameter_mm && weight_g >= rule.min_weight_g)
            .map(|rule| rule.name.clone());

        PhysicalEstimate {
            equivalent_diameter_px: eq_px,
            relative_size_pct: 0.0,
            size_rank: 1,
            batch_count: 1,
            calibrated: true,
            length_mm: Some(round2(length_mm)),
            width_mm: Some(round2(width_mm)),
            thickness_mm: Some(round2(thickness_mm)),
            volume_cm3: Some(round2(volume_cm3)),
            theoretical_weight_g: Some(round2(weight_g)),
            size_grade,
            density_g_cm3: density,
            view_observations: self.observations,
        }
    }
}

/// 在同一帧／同一批次内填充每颗板栗的相对大小百分比与大小排名（1 = 最大）。
pub fn annotate_batch_comparison(estimates: &mut [PhysicalEstimate]) {
    let n = estimates.len();
    if n == 0 {
        return;
    }
    let metric = |e: &PhysicalEstimate| {
        e.volume_cm3
            .unwrap_or_else(|| e.equivalent_diameter_px.powi(3))
    };
    let mean_diameter: f32 = estimates
        .iter()
        .map(|e| {
            e.length_mm
                .zip(e.width_mm)
                .map(|(l, w)| (l * w).sqrt())
                .unwrap_or(e.equivalent_diameter_px)
        })
        .sum::<f32>()
        / n as f32;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| metric(&estimates[b]).total_cmp(&metric(&estimates[a])));

    for (rank, &idx) in order.iter().enumerate() {
        let e = &mut estimates[idx];
        let d = e
            .length_mm
            .zip(e.width_mm)
            .map(|(l, w)| (l * w).sqrt())
            .unwrap_or(e.equivalent_diameter_px);
        e.relative_size_pct = if mean_diameter > 1e-6 {
            round1((d / mean_diameter - 1.0) * 100.0)
        } else {
            0.0
        };
        e.size_rank = rank + 1;
        e.batch_count = n;
    }
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homography_and_chestnut_volume_weight_are_physically_accurate() {
        // 10 px = 1 mm 的标准透视平面标定
        let cal = ScaleCalibration::from_four_points(
            [(0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)],
            [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)],
        )
        .unwrap();
        let (x, y) = cal.pixel_to_mm(350.0, 220.0).unwrap();
        assert!((x - 35.0).abs() < 1e-3 && (y - 22.0).abs() < 1e-3);

        // 典型大板栗：30 mm × 26 mm，单视角厚度约 0.72 * 26 = 18.72 mm
        let ellipse = ContourEllipse {
            cx: 350.0,
            cy: 220.0,
            major_px: 300.0,
            minor_px: 260.0,
            angle_rad: 0.3,
            area_px2: 61_000.0,
            solidity: 0.96,
        };
        let mut geom = MultiViewGeometry::default();
        geom.observe(&ellipse, &cal);
        let est = geom.estimate(&PhysicalPrior::default(), None);
        // 体积约 0.93 * pi/6 * 30 * 26 * 18.72 / 1000 ≈ 7.11 cm³，理论重量约 8.39 g
        let vol = est.volume_cm3.unwrap();
        let wt = est.theoretical_weight_g.unwrap();
        assert!((vol - 7.11).abs() < 0.15, "vol={vol}");
        assert!((wt - 8.39).abs() < 0.20, "wt={wt}");
        assert_eq!(est.size_grade.as_deref(), Some("中果"));
    }

    #[test]
    fn batch_comparison_ranks_largest_first() {
        let cal = ScaleCalibration::MmPerPixel { mm_per_px: 0.1 };
        let prior = PhysicalPrior::default();
        let mut ests = [220.0f32, 340.0, 280.0]
            .into_iter()
            .map(|d| {
                let mut g = MultiViewGeometry::default();
                g.observe(
                    &ContourEllipse {
                        cx: 100.0,
                        cy: 100.0,
                        major_px: d,
                        minor_px: d * 0.9,
                        angle_rad: 0.0,
                        area_px2: d * d * 0.7,
                        solidity: 0.95,
                    },
                    &cal,
                );
                g.estimate(&prior, None)
            })
            .collect::<Vec<_>>();
        annotate_batch_comparison(&mut ests);
        assert_eq!(ests[1].size_rank, 1);
        assert_eq!(ests[2].size_rank, 2);
        assert_eq!(ests[0].size_rank, 3);
        assert!(ests[1].relative_size_pct > 0.0);
        assert!(ests[0].relative_size_pct < 0.0);
    }
}
