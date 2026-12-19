//! 二维空间池化、上采样、通道拼接与 RoIAlign：所有视觉模型（检测、分类、分割、重识别）
//! 共用的二维空间基础原语，激活按 `[H][W][C]` 存放，CPU、GPU 与 WASM 运算顺序一致。

use nncoss_core::pool::parallel_chunks_mut;

use crate::device::Array;
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error};

fn pooled_dim(length: usize, kernel: usize, stride: usize, padding: usize) -> usize {
    let padded = length + 2 * padding;
    if padded < kernel {
        0
    } else {
        (padded - kernel) / stride + 1
    }
}

/// 二维最大池化（`[H][W][C]` → `[H'][W'][C]`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2d {
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
}

impl MaxPool2d {
    pub fn new(kernel: (usize, usize)) -> Self {
        let kernel = (kernel.0.max(1), kernel.1.max(1));
        Self {
            kernel,
            stride: kernel,
            padding: (0, 0),
        }
    }

    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = (stride.0.max(1), stride.1.max(1));
        self
    }

    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn output_size(&self, height: usize, width: usize) -> (usize, usize) {
        (
            pooled_dim(height, self.kernel.0, self.stride.0, self.padding.0),
            pooled_dim(width, self.kernel.1, self.stride.1, self.padding.1),
        )
    }

    pub fn forward(
        &self,
        x: &[f32],
        height: usize,
        width: usize,
        channels: usize,
    ) -> (Vec<f32>, usize, usize) {
        assert_eq!(x.len(), height * width * channels, "MaxPool2d 输入尺寸不符");
        let (oh, ow) = self.output_size(height, width);
        let mut out = vec![f32::NEG_INFINITY; oh * ow * channels];
        if out.is_empty() {
            return (out, oh, ow);
        }
        let (kh, kw) = self.kernel;
        parallel_chunks_mut(&mut out, channels, kh * kw * channels, &|pos, dst| {
            let (oy, ox) = (pos / ow, pos % ow);
            dst.fill(f32::NEG_INFINITY);
            for i in 0..kh {
                let Some(sy) = (oy * self.stride.0 + i)
                    .checked_sub(self.padding.0)
                    .filter(|&v| v < height)
                else {
                    continue;
                };
                for j in 0..kw {
                    let Some(sx) = (ox * self.stride.1 + j)
                        .checked_sub(self.padding.1)
                        .filter(|&v| v < width)
                    else {
                        continue;
                    };
                    let src = &x[(sy * width + sx) * channels..(sy * width + sx + 1) * channels];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        if s > *d {
                            *d = s;
                        }
                    }
                }
            }
        });
        (out, oh, ow)
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在设备上计算（GPU 走 `nn_max_pool2d` 逐位一致内核）。
    pub fn run(
        &self,
        x: &Array,
        height: usize,
        width: usize,
        channels: usize,
    ) -> Result<(Array, usize, usize), String> {
        if x.len() != height * width * channels {
            return Err("MaxPool2d 输入尺寸不符".into());
        }
        let (oh, ow) = self.output_size(height, width);
        match x {
            Array::Host(host) => Ok((
                Array::Host(self.forward(host, height, width, channels).0),
                oh,
                ow,
            )),
            #[cfg(nncoss_gpu)]
            Array::Gpu(gpu) => {
                let out = gpu
                    .context()
                    .max_pool2d(
                        gpu,
                        (height, width, channels),
                        self.kernel,
                        (oh, ow),
                        self.stride,
                        self.padding,
                    )
                    .map_err(gpu_error)?;
                Ok((Array::Gpu(out), oh, ow))
            }
        }
    }
}

/// 二维平均池化（`[H][W][C]` → `[H'][W'][C]`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvgPool2d {
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    count_include_pad: bool,
}

impl AvgPool2d {
    pub fn new(kernel: (usize, usize)) -> Self {
        let kernel = (kernel.0.max(1), kernel.1.max(1));
        Self {
            kernel,
            stride: kernel,
            padding: (0, 0),
            count_include_pad: false,
        }
    }

    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = (stride.0.max(1), stride.1.max(1));
        self
    }

    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn count_include_pad(mut self, include: bool) -> Self {
        self.count_include_pad = include;
        self
    }

    pub fn output_size(&self, height: usize, width: usize) -> (usize, usize) {
        (
            pooled_dim(height, self.kernel.0, self.stride.0, self.padding.0),
            pooled_dim(width, self.kernel.1, self.stride.1, self.padding.1),
        )
    }

    pub fn forward(
        &self,
        x: &[f32],
        height: usize,
        width: usize,
        channels: usize,
    ) -> (Vec<f32>, usize, usize) {
        assert_eq!(x.len(), height * width * channels, "AvgPool2d 输入尺寸不符");
        let (oh, ow) = self.output_size(height, width);
        let mut out = vec![0.0; oh * ow * channels];
        if out.is_empty() {
            return (out, oh, ow);
        }
        let (kh, kw) = self.kernel;
        parallel_chunks_mut(&mut out, channels, kh * kw * channels, &|pos, dst| {
            let (oy, ox) = (pos / ow, pos % ow);
            dst.fill(0.0);
            let mut valid = 0usize;
            for i in 0..kh {
                let Some(sy) = (oy * self.stride.0 + i)
                    .checked_sub(self.padding.0)
                    .filter(|&v| v < height)
                else {
                    continue;
                };
                for j in 0..kw {
                    let Some(sx) = (ox * self.stride.1 + j)
                        .checked_sub(self.padding.1)
                        .filter(|&v| v < width)
                    else {
                        continue;
                    };
                    valid += 1;
                    let src = &x[(sy * width + sx) * channels..(sy * width + sx + 1) * channels];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
            let denom = if self.count_include_pad {
                (kh * kw) as f32
            } else {
                valid.max(1) as f32
            };
            let inv = 1.0 / denom;
            for d in dst.iter_mut() {
                *d *= inv;
            }
        });
        (out, oh, ow)
    }

    pub fn run(
        &self,
        x: &Array,
        height: usize,
        width: usize,
        channels: usize,
    ) -> Result<(Array, usize, usize), String> {
        if x.len() != height * width * channels {
            return Err("AvgPool2d 输入尺寸不符".into());
        }
        let (oh, ow) = self.output_size(height, width);
        match x {
            Array::Host(host) => Ok((
                Array::Host(self.forward(host, height, width, channels).0),
                oh,
                ow,
            )),
            #[cfg(nncoss_gpu)]
            Array::Gpu(gpu) => {
                let out = gpu
                    .context()
                    .avg_pool2d(
                        gpu,
                        (height, width, channels),
                        self.kernel,
                        (oh, ow),
                        self.stride,
                        self.padding,
                        self.count_include_pad,
                    )
                    .map_err(gpu_error)?;
                Ok((Array::Gpu(out), oh, ow))
            }
        }
    }
}

/// 二维全局平均池化（`[H][W][C]` → `[C]`）。
pub struct GlobalAvgPool2d;

impl GlobalAvgPool2d {
    pub fn forward(x: &[f32], height: usize, width: usize, channels: usize) -> Vec<f32> {
        assert_eq!(
            x.len(),
            height * width * channels,
            "GlobalAvgPool2d 输入尺寸不符"
        );
        let spatial = height * width;
        let mut out = vec![0.0f32; channels];
        if spatial == 0 || channels == 0 {
            return out;
        }
        for row in x.chunks_exact(channels) {
            for (d, &s) in out.iter_mut().zip(row) {
                *d += s;
            }
        }
        let inv = 1.0 / spatial as f32;
        for d in &mut out {
            *d *= inv;
        }
        out
    }

    pub fn run(x: &Array, height: usize, width: usize, channels: usize) -> Result<Array, String> {
        if x.len() != height * width * channels {
            return Err("GlobalAvgPool2d 输入尺寸不符".into());
        }
        match x {
            Array::Host(host) => Ok(Array::Host(Self::forward(host, height, width, channels))),
            #[cfg(nncoss_gpu)]
            Array::Gpu(gpu) => gpu
                .context()
                .global_avg_pool2d(gpu, height * width, channels)
                .map(Array::Gpu)
                .map_err(gpu_error),
        }
    }
}

/// 二维最近邻整数倍上采样（默认 2×，用于 FPN/PAN/UNet 特征金字塔融合）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Upsample2d {
    scale: (usize, usize),
}

impl Upsample2d {
    pub fn new(scale: (usize, usize)) -> Self {
        Self {
            scale: (scale.0.max(1), scale.1.max(1)),
        }
    }

    pub fn forward(
        &self,
        x: &[f32],
        height: usize,
        width: usize,
        channels: usize,
    ) -> (Vec<f32>, usize, usize) {
        assert_eq!(
            x.len(),
            height * width * channels,
            "Upsample2d 输入尺寸不符"
        );
        let (sh, sw) = self.scale;
        let (oh, ow) = (height * sh, width * sw);
        let mut out = vec![0.0; oh * ow * channels];
        for oy in 0..oh {
            let sy = oy / sh;
            for ox in 0..ow {
                let sx = ox / sw;
                let src = &x[(sy * width + sx) * channels..(sy * width + sx + 1) * channels];
                let dst = &mut out[(oy * ow + ox) * channels..(oy * ow + ox + 1) * channels];
                dst.copy_from_slice(src);
            }
        }
        (out, oh, ow)
    }

    pub fn run(
        &self,
        x: &Array,
        height: usize,
        width: usize,
        channels: usize,
    ) -> Result<(Array, usize, usize), String> {
        if x.len() != height * width * channels {
            return Err("Upsample2d 输入尺寸不符".into());
        }
        let (oh, ow) = (height * self.scale.0, width * self.scale.1);
        match x {
            Array::Host(host) => Ok((
                Array::Host(self.forward(host, height, width, channels).0),
                oh,
                ow,
            )),
            #[cfg(nncoss_gpu)]
            Array::Gpu(gpu) => {
                let out = gpu
                    .context()
                    .upsample2d(gpu, (height, width, channels), self.scale)
                    .map_err(gpu_error)?;
                Ok((Array::Gpu(out), oh, ow))
            }
        }
    }
}

/// 沿最后一个维度（通道维）拼接多个同空间尺寸 `[H][W][C_i]` 的张量，返回 `[H][W][Σ C_i]`。
pub fn concat_channels(inputs: &[(&Array, usize)], spatial: usize) -> Result<Array, String> {
    if inputs.is_empty() {
        return Ok(Array::Host(Vec::new()));
    }
    let total_c: usize = inputs.iter().map(|(_, c)| *c).sum();
    for (array, channels) in inputs {
        if array.len() != spatial * channels {
            return Err("通道拼接的输入尺寸不符".into());
        }
    }
    #[cfg(nncoss_gpu)]
    if let Array::Gpu(first) = inputs[0].0 {
        let context = first.context();
        if inputs
            .iter()
            .all(|(a, _)| matches!(a, Array::Gpu(g) if g.context().id() == context.id()))
        {
            let gpu_parts: Vec<(&DeviceArray, usize)> = inputs
                .iter()
                .map(|(a, c)| match a {
                    Array::Gpu(g) => (g, *c),
                    Array::Host(_) => unreachable!(),
                })
                .collect();
            return context
                .concat_channels(&gpu_parts, spatial)
                .map(Array::Gpu)
                .map_err(gpu_error);
        }
    }
    let mut host_parts = Vec::with_capacity(inputs.len());
    for (array, channels) in inputs {
        host_parts.push((array.to_vec()?, *channels));
    }
    let mut out = vec![0.0f32; spatial * total_c];
    for pos in 0..spatial {
        let mut col = 0usize;
        let dst_row = &mut out[pos * total_c..(pos + 1) * total_c];
        for (part, channels) in &host_parts {
            let src_row = &part[pos * channels..(pos + 1) * channels];
            dst_row[col..col + channels].copy_from_slice(src_row);
            col += channels;
        }
    }
    inputs[0].0.device().array(out)
}

/// RoIAlign 的候选框（特征图像素坐标）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoiBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// `[H][W][C]` 特征图只读视图。
struct SpatialView<'a> {
    data: &'a [f32],
    height: usize,
    width: usize,
    channels: usize,
}

impl SpatialView<'_> {
    #[inline]
    fn row(&self, y: usize, x: usize) -> &[f32] {
        let off = (y * self.width + x) * self.channels;
        &self.data[off..off + self.channels]
    }
}

/// 双线性采样特征图 `(y, x)` 坐标并累加到 `dst`。
fn bilinear_accumulate(
    view: &SpatialView<'_>,
    mut y: f32,
    mut x: f32,
    weight: f32,
    dst: &mut [f32],
) {
    if y < -1.0 || y > view.height as f32 || x < -1.0 || x > view.width as f32 {
        return;
    }
    y = y.clamp(0.0, (view.height - 1) as f32);
    x = x.clamp(0.0, (view.width - 1) as f32);
    let y_low = y.floor() as usize;
    let x_low = x.floor() as usize;
    let y_high = (y_low + 1).min(view.height - 1);
    let x_high = (x_low + 1).min(view.width - 1);
    let ly = y - y_low as f32;
    let lx = x - x_low as f32;
    let hy = 1.0 - ly;
    let hx = 1.0 - lx;
    let w1 = weight * hy * hx;
    let w2 = weight * hy * lx;
    let w3 = weight * ly * hx;
    let w4 = weight * ly * lx;
    let (r1, r2, r3, r4) = (
        view.row(y_low, x_low),
        view.row(y_low, x_high),
        view.row(y_high, x_low),
        view.row(y_high, x_high),
    );
    for c in 0..view.channels {
        dst[c] += w1 * r1[c] + w2 * r2[c] + w3 * r3[c] + w4 * r4[c];
    }
}

/// 标准对齐版 RoIAlign（等价于 `torchvision.ops.roi_align(..., aligned=True)`）。
///
/// 输入特征图为 `[height][width][channels]`，`rois` 为特征图坐标系中的候选框，
/// 输出为 `[rois.len()][out_h][out_w][channels]`。
#[allow(clippy::too_many_arguments)]
pub fn roi_align2d(
    feature: &[f32],
    height: usize,
    width: usize,
    channels: usize,
    rois: &[RoiBox],
    out_h: usize,
    out_w: usize,
    sampling_ratio: usize,
) -> Vec<f32> {
    assert_eq!(
        feature.len(),
        height * width * channels,
        "RoIAlign 输入尺寸不符"
    );
    let mut out = vec![0.0f32; rois.len() * out_h * out_w * channels];
    if out.is_empty() || height == 0 || width == 0 {
        return out;
    }
    let view = SpatialView {
        data: feature,
        height,
        width,
        channels,
    };
    let per_roi = out_h * out_w * channels;
    for (r_idx, roi) in rois.iter().enumerate() {
        let roi_x1 = roi.x1 - 0.5;
        let roi_y1 = roi.y1 - 0.5;
        let roi_x2 = roi.x2 - 0.5;
        let roi_y2 = roi.y2 - 0.5;
        let roi_w = (roi_x2 - roi_x1).max(0.0);
        let roi_h = (roi_y2 - roi_y1).max(0.0);
        let bin_h = roi_h / out_h as f32;
        let bin_w = roi_w / out_w as f32;
        let grid_h = if sampling_ratio > 0 {
            sampling_ratio
        } else {
            bin_h.ceil().max(1.0) as usize
        };
        let grid_w = if sampling_ratio > 0 {
            sampling_ratio
        } else {
            bin_w.ceil().max(1.0) as usize
        };
        let inv_count = 1.0 / (grid_h * grid_w) as f32;
        let dst_roi = &mut out[r_idx * per_roi..(r_idx + 1) * per_roi];
        for ph in 0..out_h {
            for pw in 0..out_w {
                let dst =
                    &mut dst_roi[(ph * out_w + pw) * channels..(ph * out_w + pw + 1) * channels];
                for iy in 0..grid_h {
                    let y = roi_y1 + ph as f32 * bin_h + (iy as f32 + 0.5) * bin_h / grid_h as f32;
                    for ix in 0..grid_w {
                        let x =
                            roi_x1 + pw as f32 * bin_w + (ix as f32 + 0.5) * bin_w / grid_w as f32;
                        bilinear_accumulate(&view, y, x, inv_count, dst);
                    }
                }
            }
        }
    }
    out
}

/// 在 `feature` 所在设备上执行 RoIAlign，返回 `[rois.len()][out_h][out_w][channels]`。
#[allow(clippy::too_many_arguments)]
pub fn roi_align2d_array(
    feature: &Array,
    height: usize,
    width: usize,
    channels: usize,
    rois: &[RoiBox],
    out_h: usize,
    out_w: usize,
    sampling_ratio: usize,
) -> Result<Array, String> {
    if feature.len() != height * width * channels {
        return Err("RoIAlign 输入尺寸不符".into());
    }
    match feature {
        Array::Host(host) => Ok(Array::Host(roi_align2d(
            host,
            height,
            width,
            channels,
            rois,
            out_h,
            out_w,
            sampling_ratio,
        ))),
        #[cfg(nncoss_gpu)]
        Array::Gpu(gpu) => {
            let mut packed = Vec::with_capacity(rois.len() * 4);
            for r in rois {
                packed.extend_from_slice(&[r.x1, r.y1, r.x2, r.y2]);
            }
            gpu.context()
                .roi_align2d(
                    gpu,
                    (height, width, channels),
                    &packed,
                    (out_h, out_w),
                    sampling_ratio,
                )
                .map(Array::Gpu)
                .map_err(gpu_error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    #[test]
    fn max_and_avg_pool_match_definition() {
        let (h, w, c) = (4, 5, 3);
        let x = test_values(h * w * c, 31);
        let max_pool = MaxPool2d::new((2, 2)).stride((2, 2)).padding((0, 1));
        let (max_out, oh, ow) = max_pool.forward(&x, h, w, c);
        assert_eq!((oh, ow), (2, 3));
        for oy in 0..oh {
            for ox in 0..ow {
                for ch in 0..c {
                    let mut best = f32::NEG_INFINITY;
                    for i in 0..2 {
                        for j in 0..2 {
                            let sy = (oy * 2 + i) as isize;
                            let sx = (ox * 2 + j) as isize - 1;
                            if sy >= 0 && sy < h as isize && sx >= 0 && sx < w as isize {
                                best = best.max(x[((sy as usize) * w + sx as usize) * c + ch]);
                            }
                        }
                    }
                    assert_eq!(max_out[(oy * ow + ox) * c + ch], best);
                }
            }
        }

        let avg_pool = AvgPool2d::new((2, 2)).stride((2, 2));
        let (avg_out, ah, aw) = avg_pool.forward(&x, h, w, c);
        assert_eq!((ah, aw), (2, 2));
        let gap = GlobalAvgPool2d::forward(&x, h, w, c);
        assert_eq!(gap.len(), c);
        for ch in 0..c {
            let mean: f32 = (0..h * w).map(|p| x[p * c + ch]).sum::<f32>() / (h * w) as f32;
            assert!((gap[ch] - mean).abs() < 1e-6);
            let top_left = (x[ch] + x[c + ch] + x[w * c + ch] + x[(w + 1) * c + ch]) / 4.0;
            assert!((avg_out[ch] - top_left).abs() < 1e-6);
        }
    }

    #[test]
    fn upsample_concat_and_roi_align_work() {
        let a = Array::Host(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let (up, uh, uw) = Upsample2d::new((2, 2)).run(&a, 2, 2, 2).unwrap();
        assert_eq!((uh, uw), (4, 4));
        let up_v = up.to_vec().unwrap();
        assert_eq!(&up_v[0..4], &[1.0, 2.0, 1.0, 2.0]);
        assert_eq!(&up_v[8..12], &[1.0, 2.0, 1.0, 2.0]);

        let b = Array::Host(vec![10.0, 20.0, 30.0, 40.0]);
        let cat = concat_channels(&[(&a, 2), (&b, 1)], 4).unwrap();
        assert_eq!(
            cat.to_vec().unwrap(),
            vec![
                1.0, 2.0, 10.0, 3.0, 4.0, 20.0, 5.0, 6.0, 30.0, 7.0, 8.0, 40.0
            ]
        );

        // 线性坡面特征图上的 aligned RoIAlign 精确还原每个 bin 的中心坐标。
        let (h, w, c) = (4, 4, 2);
        let mut feat = vec![0.0f32; h * w * c];
        for y in 0..h {
            for x in 0..w {
                feat[(y * w + x) * c] = x as f32;
                feat[(y * w + x) * c + 1] = y as f32;
            }
        }
        let rois = [RoiBox {
            x1: 0.0,
            y1: 0.0,
            x2: 4.0,
            y2: 4.0,
        }];
        let pooled = roi_align2d(&feat, h, w, c, &rois, 2, 2, 2);
        // 4x4 框切 2x2 bin，中心分别为 (0.5, 0.5), (2.5, 0.5), (0.5, 2.5), (2.5, 2.5)
        let expected = [0.5, 0.5, 2.5, 0.5, 0.5, 2.5, 2.5, 2.5];
        assert_close(&pooled, &expected, 1e-5);
    }
}
