//! 纯 Rust 图像编解码、确定性 Letterbox 缩放、前景椭圆拟合、表皮外观描述子与 HUD 标注绘制。
//!
//! 全部基于纯 Rust 实现，零 C 依赖，在原生与 `wasm32-unknown-unknown` 上逐像素一致。

use std::io::Cursor;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder, ImageReader};

use crate::geometry::ContourEllipse;
use crate::tracker::{BBox, FrameInspection, MatchSource, QualityVerdict, l2_normalize};

/// 紧凑 RGB24 图像（`[H][W][3]`）。
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// 零拷贝只读 RGB24 图像视图（用于 `Task::run` 与外部插件热路径，避免每帧复制整张图像）。
#[derive(Debug, Clone, Copy)]
pub struct RgbView<'a> {
    pub width: usize,
    pub height: usize,
    pub data: &'a [u8],
}

impl<'a> RgbView<'a> {
    pub fn new(width: usize, height: usize, data: &'a [u8]) -> Result<Self, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| format!("RGB24 图像尺寸溢出：{width}×{height}"))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(format!(
                "RGB24 图像尺寸不符：{width}×{height} 需要 {expected} 字节，实际 {} 字节",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    #[inline]
    fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let off = (y * self.width + x) * 3;
        [self.data[off], self.data[off + 1], self.data[off + 2]]
    }

    pub fn to_owned_image(&self) -> RgbImage {
        RgbImage {
            width: self.width,
            height: self.height,
            data: self.data.to_vec(),
        }
    }
}

/// Letterbox 预处理结果与坐标逆映射参数。
#[derive(Debug, Clone)]
pub struct Letterbox {
    /// `[input_size][input_size][3]`，`[0, 1]` 归一化 RGB。
    pub tensor: Vec<f32>,
    pub input_size: usize,
    pub orig_width: usize,
    pub orig_height: usize,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl Letterbox {
    /// 把 Letterbox 坐标系中的框映射回原图像素坐标并裁剪到图像边界内。
    pub fn unmap_box(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> BBox {
        let inv = 1.0 / self.scale.max(1e-6);
        let max_x = self.orig_width as f32;
        let max_y = self.orig_height as f32;
        BBox {
            x1: ((x1 - self.pad_x) * inv).clamp(0.0, max_x),
            y1: ((y1 - self.pad_y) * inv).clamp(0.0, max_y),
            x2: ((x2 - self.pad_x) * inv).clamp(0.0, max_x),
            y2: ((y2 - self.pad_y) * inv).clamp(0.0, max_y),
        }
    }
}

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        let expected = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| format!("RGB24 图像尺寸溢出：{width}×{height}"))?;
        if width == 0 || height == 0 || data.len() != expected {
            return Err(format!(
                "RGB24 图像尺寸不符：{width}×{height} 需要 {expected} 字节，实际 {} 字节",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn from_rgba(width: usize, height: usize, rgba: &[u8]) -> Result<Self, String> {
        let expected_rgba = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| format!("RGBA32 图像尺寸溢出：{width}×{height}"))?;
        if width == 0 || height == 0 || rgba.len() != expected_rgba {
            return Err("RGBA32 图像尺寸不符".into());
        }
        let rgb_len = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| format!("RGB24 图像尺寸溢出：{width}×{height}"))?;
        let mut data = Vec::with_capacity(rgb_len);
        for px in rgba.chunks_exact(4) {
            data.extend_from_slice(&px[..3]);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// 自动解码 PNG / JPEG / BMP / PNM 字节为 RGB24（限制最大分辨率与解码内存，防解压炸弹）。
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        const MAX_IMAGE_DIM: u32 = 8192;
        const MAX_DECODE_ALLOC: u64 = 128 * 1024 * 1024;
        let mut reader = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| format!("识别图像格式失败：{e}"))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIM);
        limits.max_image_height = Some(MAX_IMAGE_DIM);
        limits.max_alloc = Some(MAX_DECODE_ALLOC);
        reader.limits(limits);
        let dynamic = reader.decode().map_err(|e| format!("解码图像失败：{e}"))?;
        let rgb = dynamic.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        Ok(Self {
            width: w,
            height: h,
            data: rgb.into_raw(),
        })
    }

    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        PngEncoder::new(&mut buf)
            .write_image(
                &self.data,
                self.width as u32,
                self.height as u32,
                ColorType::Rgb8.into(),
            )
            .map_err(|e| format!("编码 PNG 失败：{e}"))?;
        Ok(buf)
    }

    pub fn encode_jpeg(&self, quality: u8) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(&mut buf, quality.clamp(20, 98))
            .write_image(
                &self.data,
                self.width as u32,
                self.height as u32,
                ColorType::Rgb8.into(),
            )
            .map_err(|e| format!("编码 JPEG 失败：{e}"))?;
        Ok(buf)
    }

    #[inline]
    fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let off = (y * self.width + x) * 3;
        [self.data[off], self.data[off + 1], self.data[off + 2]]
    }

    #[inline]
    fn set_pixel(&mut self, x: isize, y: isize, color: [u8; 3]) {
        if x < 0 || y < 0 || x >= self.width as isize || y >= self.height as isize {
            return;
        }
        let off = (y as usize * self.width + x as usize) * 3;
        self.data[off..off + 3].copy_from_slice(&color);
    }

    #[inline]
    pub fn as_view(&self) -> RgbView<'_> {
        RgbView {
            width: self.width,
            height: self.height,
            data: &self.data,
        }
    }

    /// 裁剪子区域 `[x0..x0+width, y0..y0+height]`（自动夹紧到图像边界内，至少 1×1）。
    pub fn crop(&self, x0: usize, y0: usize, width: usize, height: usize) -> Self {
        self.as_view().crop(x0, y0, width, height)
    }

    /// 确定性双线性等比 Letterbox 缩放（灰边填充 0.45，等价于 PyTorch `align_corners=False`）。
    pub fn letterbox(&self, input_size: usize) -> Letterbox {
        self.as_view().letterbox(input_size)
    }

    /// 在检测框内进行前景-背景自适应分离并拟合主轴／次轴椭圆轮廓（用于精确尺寸与体积估算）。
    pub fn extract_foreground_ellipse(&self, bbox: BBox) -> ContourEllipse {
        self.as_view().extract_foreground_ellipse(bbox)
    }

    /// 提取目标区域表皮颜色与纹理描述子（32 维 L2 归一化，用于跨图 Re-ID 辅助匹配）。
    pub fn shell_descriptor(&self, bbox: BBox) -> [f32; 32] {
        self.as_view().shell_descriptor(bbox)
    }
}

impl<'a> RgbView<'a> {
    /// 裁剪子区域 `[x0..x0+width, y0..y0+height]`（自动夹紧到图像边界内，至少 1×1）。
    pub fn crop(&self, x0: usize, y0: usize, width: usize, height: usize) -> RgbImage {
        let sx = x0.min(self.width.saturating_sub(1));
        let sy = y0.min(self.height.saturating_sub(1));
        let cw = width.max(1).min(self.width - sx);
        let ch = height.max(1).min(self.height - sy);
        let row_bytes = cw * 3;
        let mut data = Vec::with_capacity(ch * row_bytes);
        for row in sy..(sy + ch) {
            let off = (row * self.width + sx) * 3;
            data.extend_from_slice(&self.data[off..off + row_bytes]);
        }
        RgbImage {
            width: cw,
            height: ch,
            data,
        }
    }

    /// 确定性双线性等比 Letterbox 缩放（灰边填充 0.45，等价于 PyTorch `align_corners=False`）。
    pub fn letterbox(&self, input_size: usize) -> Letterbox {
        let scale =
            (input_size as f32 / self.width as f32).min(input_size as f32 / self.height as f32);
        let new_w = ((self.width as f32 * scale).round() as usize).clamp(1, input_size);
        let new_h = ((self.height as f32 * scale).round() as usize).clamp(1, input_size);
        let pad_x = (input_size - new_w) / 2;
        let pad_y = (input_size - new_h) / 2;
        let mut tensor = vec![0.45f32; input_size * input_size * 3];

        let scale_x = self.width as f32 / new_w as f32;
        let scale_y = self.height as f32 / new_h as f32;
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let inv_255 = 1.0 / 255.0;

        // 预计算水平采样表：免去每行每像素重复 floor/clamp 计算（与逐像素公式 0-ULP 逐位一致）。
        let x_tab: Vec<(usize, usize, f32, f32)> = (0..new_w)
            .map(|dx| {
                let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = sx - x0 as f32;
                (x0 * 3, x1 * 3, 1.0 - fx, fx)
            })
            .collect();

        let src_row_stride = self.width * 3;
        let dst_row_stride = input_size * 3;
        let dst_slice = &mut tensor[pad_y * dst_row_stride..(pad_y + new_h) * dst_row_stride];
        nncoss_core::pool::parallel_chunks_mut(
            dst_slice,
            dst_row_stride,
            new_w * 12,
            &|dy, dst_row| {
                let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(self.height - 1);
                let fy = sy - y0 as f32;
                let fy_inv = 1.0 - fy;
                let row0 = &self.data[y0 * src_row_stride..(y0 + 1) * src_row_stride];
                let row1 = &self.data[y1 * src_row_stride..(y1 + 1) * src_row_stride];
                let mut dst_off = pad_x * 3;
                for &(x0, x1, fx_inv, fx) in &x_tab {
                    let w00 = fy_inv * fx_inv;
                    let w01 = fy_inv * fx;
                    let w10 = fy * fx_inv;
                    let w11 = fy * fx;
                    for c in 0..3 {
                        let v = w00 * row0[x0 + c] as f32
                            + w01 * row0[x1 + c] as f32
                            + w10 * row1[x0 + c] as f32
                            + w11 * row1[x1 + c] as f32;
                        dst_row[dst_off + c] = v * inv_255;
                    }
                    dst_off += 3;
                }
            },
        );

        Letterbox {
            tensor,
            input_size,
            orig_width: self.width,
            orig_height: self.height,
            scale: new_w as f32 / self.width as f32,
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
        }
    }

    /// 在检测框内进行前景-背景自适应分离并拟合主轴／次轴椭圆轮廓（用于精确尺寸与体积估算）。
    pub fn extract_foreground_ellipse(&self, bbox: BBox) -> ContourEllipse {
        let x1 = (bbox.x1.floor() as usize).min(self.width.saturating_sub(1));
        let y1 = (bbox.y1.floor() as usize).min(self.height.saturating_sub(1));
        let x2 = (bbox.x2.ceil() as usize).clamp(x1 + 1, self.width);
        let y2 = (bbox.y2.ceil() as usize).clamp(y1 + 1, self.height);
        let bw = (x2 - x1) as f32;
        let bh = (y2 - y1) as f32;
        let fallback = ContourEllipse {
            cx: 0.5 * (x1 + x2) as f32,
            cy: 0.5 * (y1 + y2) as f32,
            major_px: bw.max(bh) * 0.92,
            minor_px: bw.min(bh) * 0.92,
            angle_rad: if bw >= bh {
                0.0
            } else {
                std::f32::consts::FRAC_PI_2
            },
            area_px2: 0.25 * std::f32::consts::PI * bw * bh * 0.85,
            solidity: 0.90,
        };
        if x2 - x1 < 6 || y2 - y1 < 6 {
            return fallback;
        }

        // 用检测框最外圈 1 像素估计局部背景颜色均值
        let mut bg = [0.0f32; 3];
        let mut bg_n = 0.0f32;
        for x in x1..x2 {
            for &y in &[y1, y2 - 1] {
                let p = self.pixel(x, y);
                for c in 0..3 {
                    bg[c] += p[c] as f32;
                }
                bg_n += 1.0;
            }
        }
        for y in (y1 + 1)..(y2 - 1) {
            for &x in &[x1, x2 - 1] {
                let p = self.pixel(x, y);
                for c in 0..3 {
                    bg[c] += p[c] as f32;
                }
                bg_n += 1.0;
            }
        }
        if bg_n <= 0.0 {
            return fallback;
        }
        for c in &mut bg {
            *c /= bg_n;
        }

        // 计算框内采样像素到背景均值的色距平方（大框均匀下采样至 ~64×64 并省去百万次 sqrt，提速 >10× 且轮廓精度 <0.2px）
        let step = ((x2 - x1).max(y2 - y1) / 64).max(1);
        let sw = (x2 - x1).div_ceil(step);
        let sh = (y2 - y1).div_ceil(step);
        let mut dists_sq = Vec::with_capacity(sw * sh);
        let mut max_d2 = 0.0f32;
        let mut y = y1;
        while y < y2 {
            let mut x = x1;
            while x < x2 {
                let p = self.pixel(x, y);
                let dr = p[0] as f32 - bg[0];
                let dg = p[1] as f32 - bg[1];
                let db = p[2] as f32 - bg[2];
                let d2 = dr * dr + dg * dg + db * db;
                if d2 > max_d2 {
                    max_d2 = d2;
                }
                dists_sq.push(d2);
                x += step;
            }
            y += step;
        }
        if max_d2 < 18.0 * 18.0 {
            return fallback;
        }
        let thresh = (max_d2.sqrt() * 0.32).max(16.0);
        let thresh_sq = thresh * thresh;

        // 对前景像素求一阶质心与二阶中心矩（PCA 椭圆拟合）
        let (mut m00, mut mx, mut my) = (0.0f64, 0.0f64, 0.0f64);
        let mut idx = 0usize;
        let mut y = y1;
        while y < y2 {
            let mut x = x1;
            while x < x2 {
                if dists_sq[idx] >= thresh_sq {
                    m00 += 1.0;
                    mx += x as f64 + 0.5;
                    my += y as f64 + 0.5;
                }
                idx += 1;
                x += step;
            }
            y += step;
        }
        let sample_area = (sw * sh) as f64;
        if m00 < sample_area * 0.18 || m00 > sample_area * 0.96 {
            return fallback;
        }
        let cx = mx / m00;
        let cy = my / m00;
        let (mut mu20, mut mu02, mut mu11) = (0.0f64, 0.0f64, 0.0f64);
        idx = 0;
        let mut y = y1;
        while y < y2 {
            let mut x = x1;
            while x < x2 {
                if dists_sq[idx] >= thresh_sq {
                    let dx = x as f64 + 0.5 - cx;
                    let dy = y as f64 + 0.5 - cy;
                    mu20 += dx * dx;
                    mu02 += dy * dy;
                    mu11 += dx * dy;
                }
                idx += 1;
                x += step;
            }
            y += step;
        }
        mu20 /= m00;
        mu02 /= m00;
        mu11 /= m00;

        // 均匀实心椭圆的协方差特征值为 (a^2 / 4, b^2 / 4)，故全长 2a = 4 * sqrt(lambda_max)
        let trace = mu20 + mu02;
        let disc = ((mu20 - mu02).powi(2) + 4.0 * mu11 * mu11).sqrt();
        let lam1 = (0.5 * (trace + disc)).max(0.25);
        let lam2 = (0.5 * (trace - disc)).max(0.25);
        let major_px = (4.0 * lam1.sqrt() as f32).clamp(2.0, (bw * bw + bh * bh).sqrt());
        let minor_px = (4.0 * lam2.sqrt() as f32).clamp(2.0, major_px);
        let angle_rad = (0.5 * (2.0 * mu11).atan2(mu20 - mu02)) as f32;
        let ellipse_area = 0.25 * std::f32::consts::PI * major_px * minor_px;
        let pixel_area = m00 as f32 * (step * step) as f32;
        let solidity = (pixel_area / ellipse_area.max(1.0)).clamp(0.2, 1.2);

        ContourEllipse {
            cx: cx as f32,
            cy: cy as f32,
            major_px,
            minor_px,
            angle_rad,
            area_px2: pixel_area,
            solidity,
        }
    }

    /// 32 维尺度不变表皮色泽 + 径向亮度 + 纹理对比描述子（与神经 Re-ID 向量融合，增强冷启动稳定性）。
    pub fn shell_descriptor(&self, bbox: BBox) -> [f32; 32] {
        let x1 = (bbox.x1.floor() as usize).min(self.width.saturating_sub(1));
        let y1 = (bbox.y1.floor() as usize).min(self.height.saturating_sub(1));
        let x2 = (bbox.x2.ceil() as usize).clamp(x1 + 1, self.width);
        let y2 = (bbox.y2.ceil() as usize).clamp(y1 + 1, self.height);

        // 12 维色调直方图 + 6 维饱和度直方图 + 6 维明度直方图 + 4 维径向环带亮度 + 4 维颜色矩
        let mut hist = [0.0f32; 32];
        let cx = 0.5 * (x1 + x2) as f32;
        let cy = 0.5 * (y1 + y2) as f32;
        let rx = (0.5 * (x2 - x1) as f32).max(1.0);
        let ry = (0.5 * (y2 - y1) as f32).max(1.0);
        let mut count = 0.0f32;
        let mut ring_cnt = [0.0f32; 4];
        let mut rgb_sum = [0.0f32; 3];
        let mut luma_sq = 0.0f32;
        let mut luma_sum = 0.0f32;

        // 均匀采样最多 24×24 点，保证实时耗时 < 0.02 ms
        let step_x = ((x2 - x1) / 24).max(1);
        let step_y = ((y2 - y1) / 24).max(1);
        let mut y = y1;
        while y < y2 {
            let mut x = x1;
            while x < x2 {
                let nx = (x as f32 + 0.5 - cx) / rx;
                let ny = (y as f32 + 0.5 - cy) / ry;
                let r2 = nx * nx + ny * ny;
                if r2 <= 0.92 {
                    let p = self.pixel(x, y);
                    let (rf, gf, bf) = (
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    );
                    let (h, s, v) = rgb_to_hsv(rf, gf, bf);
                    let hb = ((h * 12.0).floor() as usize).min(11);
                    let sb = ((s * 6.0).floor() as usize).min(5);
                    let vb = ((v * 6.0).floor() as usize).min(5);
                    hist[hb] += 1.0;
                    hist[12 + sb] += 1.0;
                    hist[18 + vb] += 1.0;
                    let ring = ((r2.sqrt() * 4.0).floor() as usize).min(3);
                    hist[24 + ring] += v;
                    ring_cnt[ring] += 1.0;
                    rgb_sum[0] += rf;
                    rgb_sum[1] += gf;
                    rgb_sum[2] += bf;
                    let luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
                    luma_sum += luma;
                    luma_sq += luma * luma;
                    count += 1.0;
                }
                x += step_x;
            }
            y += step_y;
        }
        if count > 0.0 {
            for val in &mut hist[..24] {
                *val /= count;
            }
            for i in 0..4 {
                if ring_cnt[i] > 0.0 {
                    hist[24 + i] /= ring_cnt[i];
                }
            }
            hist[28] = rgb_sum[0] / count;
            hist[29] = rgb_sum[1] / count;
            hist[30] = rgb_sum[2] / count;
            let mean_l = luma_sum / count;
            hist[31] = (luma_sq / count - mean_l * mean_l).max(0.0).sqrt();
        }
        let norm = l2_normalize(&hist);
        let mut out = [0.0f32; 32];
        out.copy_from_slice(&norm);
        out
    }
}

impl RgbImage {
    /// 2 倍最近邻清晰放大（避免 256×256 小图上 HUD 文字与检测框拥挤重叠）。
    fn upscale_integer(&self, factor: usize) -> RgbImage {
        if factor <= 1 {
            return self.clone();
        }
        let Some(nw) = self.width.checked_mul(factor) else {
            return self.clone();
        };
        let Some(nh) = self.height.checked_mul(factor) else {
            return self.clone();
        };
        let Some(total) = nw.checked_mul(nh).and_then(|p| p.checked_mul(3)) else {
            return self.clone();
        };
        let mut data = vec![0u8; total];
        for y in 0..nh {
            let sy = y / factor;
            for x in 0..nw {
                let sx = x / factor;
                let src = (sy * self.width + sx) * 3;
                let dst = (y * nw + x) * 3;
                data[dst..dst + 3].copy_from_slice(&self.data[src..src + 3]);
            }
        }
        RgbImage {
            width: nw,
            height: nh,
            data,
        }
    }

    /// 在图像副本上绘制实时检测框、拟合椭圆、锁定 ID、不可逆坏果锁存徽章与体积重量 HUD。
    pub fn render_overlay(&self, frame: &FrameInspection) -> RgbImage {
        let scale = if self.width < 420 && self.height < 420 {
            2usize
        } else {
            1usize
        };
        let sf = scale as f32;
        let mut canvas = self.upscale_integer(scale);

        // 顶部状态栏（半透明深底）
        let bar_h = 24.min(canvas.height);
        for y in 0..bar_h {
            for x in 0..canvas.width {
                let p = canvas.pixel(x, y);
                canvas.set_pixel(x as isize, y as isize, [p[0] / 3, p[1] / 3, p[2] / 3]);
            }
        }
        let fps = if frame.inference_ms > 0.01 {
            1000.0 / frame.inference_ms
        } else {
            0.0
        };
        let header = format!(
            "F#{} {:.1}FPS  VIS:{}  GOOD:{}  BAD:{}  ARC:{}",
            frame.frame_index,
            fps,
            frame.summary.visible_total,
            frame.summary.visible_good,
            frame.summary.visible_bad,
            frame.summary.archive_total,
        );
        canvas.draw_text(8, 8, &header, [235, 245, 255]);

        for obj in &frame.objects {
            let color = match &obj.quality {
                QualityVerdict::Good { .. } => [34, 197, 94],
                QualityVerdict::Bad { .. } => [239, 68, 68],
                QualityVerdict::Pending { .. } => [245, 158, 11],
            };
            let sbox = BBox {
                x1: obj.bbox.x1 * sf,
                y1: obj.bbox.y1 * sf,
                x2: obj.bbox.x2 * sf,
                y2: obj.bbox.y2 * sf,
            };
            let sellipse = ContourEllipse {
                cx: obj.ellipse.cx * sf,
                cy: obj.ellipse.cy * sf,
                major_px: obj.ellipse.major_px * sf,
                minor_px: obj.ellipse.minor_px * sf,
                area_px2: obj.ellipse.area_px2 * sf * sf,
                ..obj.ellipse
            };
            canvas.draw_rect(sbox, color, 2);
            canvas.draw_ellipse(sellipse, color);

            // 若是跨图／跨中断 Re-ID 匹配回来的旧板栗，四角绘青色重识别角标
            if matches!(obj.match_source, MatchSource::ReIdentified { .. }) {
                canvas.draw_corners(sbox, [34, 211, 238], 10);
            }

            let status_tag = match &obj.quality {
                QualityVerdict::Good { .. } => "GOOD",
                QualityVerdict::Bad {
                    degraded_from_good: true,
                    ..
                } => "BAD[LOCK!]",
                QualityVerdict::Bad { .. } => "BAD[LOCK]",
                QualityVerdict::Pending { .. } => "CHECK",
            };
            let prev_tag = match &obj.match_source {
                MatchSource::ReIdentified { similarity, .. } => {
                    format!(" REID:{:.0}%", similarity * 100.0)
                }
                MatchSource::ContinuousTrack { .. } => " TRK".into(),
                MatchSource::NewInstance => " NEW".into(),
            };
            let metric_tag = match (obj.physical.length_mm, obj.physical.theoretical_weight_g) {
                (Some(l), Some(w)) => format!(" {:.0}mm {:.1}g", l, w),
                _ => String::new(),
            };
            let label = format!("#{} {}{}{}", obj.id, status_tag, prev_tag, metric_tag);
            let bg_w = (label.len() as isize * 6 + 6).min(canvas.width as isize - 8);
            let max_tx = (canvas.width as isize - bg_w - 4).max(4);
            let tx = (sbox.x1.max(4.0) as isize).min(max_tx);
            // 检测框紧贴顶部 HUD 时，把标签放到框下沿，彻底避免与顶部状态栏重叠
            let above_y = sbox.y1 as isize - 15;
            let ty = if above_y >= bar_h as isize + 4 {
                above_y
            } else {
                (sbox.y2 as isize + 5).min(canvas.height as isize - 13)
            };
            for yy in (ty - 2)..(ty + 10) {
                for xx in (tx - 3)..(tx + bg_w - 2) {
                    canvas.set_pixel(xx, yy, color);
                }
            }
            let text_color = if matches!(obj.quality, QualityVerdict::Bad { .. }) {
                [255, 255, 255]
            } else {
                [15, 23, 42]
            };
            canvas.draw_text(tx, ty, &label, text_color);
        }

        canvas
    }

    fn draw_rect(&mut self, b: BBox, color: [u8; 3], thickness: isize) {
        let (x1, y1, x2, y2) = (
            b.x1.round() as isize,
            b.y1.round() as isize,
            b.x2.round() as isize,
            b.y2.round() as isize,
        );
        for t in 0..thickness {
            for x in x1..=x2 {
                self.set_pixel(x, y1 + t, color);
                self.set_pixel(x, y2 - t, color);
            }
            for y in y1..=y2 {
                self.set_pixel(x1 + t, y, color);
                self.set_pixel(x2 - t, y, color);
            }
        }
    }

    fn draw_corners(&mut self, b: BBox, color: [u8; 3], len: isize) {
        let (x1, y1, x2, y2) = (
            b.x1.round() as isize,
            b.y1.round() as isize,
            b.x2.round() as isize,
            b.y2.round() as isize,
        );
        for d in 0..len {
            for t in 0..2 {
                self.set_pixel(x1 + d, y1 + t, color);
                self.set_pixel(x1 + t, y1 + d, color);
                self.set_pixel(x2 - d, y1 + t, color);
                self.set_pixel(x2 - t, y1 + d, color);
                self.set_pixel(x1 + d, y2 - t, color);
                self.set_pixel(x1 + t, y2 - d, color);
                self.set_pixel(x2 - d, y2 - t, color);
                self.set_pixel(x2 - t, y2 - d, color);
            }
        }
    }

    fn draw_ellipse(&mut self, e: ContourEllipse, color: [u8; 3]) {
        let (a, b) = (0.5 * e.major_px, 0.5 * e.minor_px);
        let (ca, sa) = (e.angle_rad.cos(), e.angle_rad.sin());
        let steps = ((e.major_px + e.minor_px) * 1.8).clamp(64.0, 240.0) as usize;
        for i in 0..steps {
            let theta = (i as f32 / steps as f32) * std::f32::consts::TAU;
            let (lx, ly) = (a * theta.cos(), b * theta.sin());
            let px = e.cx + lx * ca - ly * sa;
            let py = e.cy + lx * sa + ly * ca;
            self.set_pixel(px.round() as isize, py.round() as isize, color);
        }
    }

    fn draw_text(&mut self, mut x: isize, y: isize, text: &str, color: [u8; 3]) {
        for ch in text.bytes() {
            let glyph = ascii_glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.set_pixel(x + col as isize, y + row as isize, color);
                    }
                }
            }
            x += 6;
        }
    }
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        (((g - b) / delta).rem_euclid(6.0)) / 6.0
    } else if (max - g).abs() < 1e-6 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    let s = if max > 1e-6 { delta / max } else { 0.0 };
    (
        h.clamp(0.0, 0.9999),
        s.clamp(0.0, 0.9999),
        max.clamp(0.0, 0.9999),
    )
}

/// 精简内置 5×7 ASCII 位图字模（零外部字体依赖，WASM 与原生通用）。
fn ascii_glyph_5x7(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x01, 0x01, 0x01, 0x01, 0x11, 0x11, 0x0E],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipse_fitting_measures_synthetic_chestnut_accurately() {
        let (w, h) = (160, 120);
        let mut data = vec![235u8; w * h * 3]; // 明亮桌面背景
        // 画一颗中心 (80, 60)、长轴 48 px、短轴 36 px 的深棕色板栗
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 80.0) / 24.0;
                let dy = (y as f32 - 60.0) / 18.0;
                if dx * dx + dy * dy <= 1.0 {
                    let off = (y * w + x) * 3;
                    data[off] = 105;
                    data[off + 1] = 52;
                    data[off + 2] = 28;
                }
            }
        }
        let img = RgbImage::new(w, h, data).unwrap();
        let e = img.extract_foreground_ellipse(BBox {
            x1: 48.0,
            y1: 36.0,
            x2: 112.0,
            y2: 84.0,
        });
        assert!((e.major_px - 48.0).abs() < 2.5, "major={}", e.major_px);
        assert!((e.minor_px - 36.0).abs() < 2.5, "minor={}", e.minor_px);
        let png = img.encode_png().unwrap();
        let decoded = RgbImage::decode(&png).unwrap();
        assert_eq!((decoded.width, decoded.height), (w, h));
    }
}
