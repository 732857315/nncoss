//! 卷积：一维（步长、膨胀、填充、分组）、一维转置与二维。激活按时间主序存放（一维为
//! `[T][C]`，二维为 `[H][W][C]`）；卷积按输出切块做 im2col 后交给 [`gemm`](crate::gemm) 的
//! f32 矩阵乘，各块互不重叠，分给 rayon 的线程。

use std::cell::RefCell;

use rayon::prelude::*;

thread_local! {
    /// 每个工作线程复用的 im2col 缓冲，避免卷积每个分块都重新向系统申请与清零。
    static IM2COL: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

use super::{MAX_TILE_ROWS, tile_rows};
use crate::device::{Array, GpuCache, Param};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error, optional_on};
use crate::gemm::{Matrix, gemm, gemm_serial};
use crate::tensor::permute;
use crate::weights::Scope;

/// 转置卷积每块的中间结果大小（f32 个数，约 16 MB）。
const TRANSPOSED_TILE_VALUES: usize = 1 << 22;

/// 填充：两侧补零的个数，或因果（只补左侧 (kernel − 1)·dilation 个，输出与输入等长）。
/// 对转置卷积则是从完整输出两侧去掉的个数，因果为去掉右侧 kernel − stride 个。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    Fixed(usize, usize),
    Causal,
}

impl Padding {
    pub fn symmetric(amount: usize) -> Self {
        Self::Fixed(amount, amount)
    }

    fn amounts(self, kernel: usize, dilation: usize) -> (usize, usize) {
        match self {
            Self::Fixed(left, right) => (left, right),
            Self::Causal => ((kernel - 1) * dilation, 0),
        }
    }
}

fn read_bias(scope: &Scope, name: &str, outputs: usize) -> Result<Option<Vec<f32>>, String> {
    scope.optional(&format!("{name}.bias"), &[outputs])
}

#[derive(Debug, Clone)]
enum Kind {
    /// 权重 [outputs][kernel][inputs]：im2col 一行依次是 kernel 个时间步的输入。
    Dense(Param),
    /// 每个通道单独卷积（groups = inputs = outputs），权重 [kernel][channels]。
    Depthwise(Param),
    /// 其他分组：每组一个普通卷积。
    Grouped(Vec<Conv1d>),
}

/// 一维卷积。
#[derive(Debug, Clone)]
pub struct Conv1d {
    kind: Kind,
    bias: Option<Param>,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: Padding,
}

impl Conv1d {
    /// 由 PyTorch 布局的权重（`[outputs][inputs / groups][kernel]`）建立；步长与膨胀为 1、不填充，
    /// 用 [`stride`](Self::stride) 等修改。
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        kernel: usize,
        groups: usize,
    ) -> Result<Self, String> {
        if groups == 0 || inputs % groups != 0 || outputs % groups != 0 || kernel == 0 {
            return Err(format!(
                "卷积的分组 {groups} 不能整除通道数 {inputs}→{outputs}"
            ));
        }
        let per_group = inputs / groups;
        if weight.len() != outputs * per_group * kernel {
            return Err("卷积权重的长度与形状不符".into());
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("卷积偏置的长度与输出通道数不符".into());
        }
        let kind = if groups == 1 {
            Kind::Dense(permute(weight, &[outputs, inputs, kernel], &[0, 2, 1]).into())
        } else if per_group == 1 && outputs == inputs {
            Kind::Depthwise(permute(weight, &[outputs, kernel], &[1, 0]).into())
        } else {
            let outputs_per_group = outputs / groups;
            let size = outputs_per_group * per_group * kernel;
            let convs = (0..groups)
                .map(|group| {
                    let bias = bias.as_ref().map(|bias| {
                        bias[group * outputs_per_group..(group + 1) * outputs_per_group].to_vec()
                    });
                    Self::new(
                        &weight[group * size..(group + 1) * size],
                        bias,
                        per_group,
                        outputs_per_group,
                        kernel,
                        1,
                    )
                })
                .collect::<Result<_, _>>()?;
            Kind::Grouped(convs)
        };
        Ok(Self {
            kind,
            bias: bias.map(Param::from),
            inputs,
            outputs,
            kernel,
            stride: 1,
            dilation: 1,
            padding: Padding::Fixed(0, 0),
        })
    }

    /// 读 `{name}.weight`（`[outputs][inputs / groups][kernel]`）与可选的 `{name}.bias`。
    pub fn load(scope: &Scope, name: &str, groups: usize) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let [outputs, per_group, kernel] = weight.shape[..] else {
            return Err(format!(
                "{} 的形状 {:?} 不是一维卷积",
                scope.name(name),
                weight.shape
            ));
        };
        let bias = read_bias(scope, name, outputs)?;
        Self::new(
            &weight.data,
            bias,
            per_group * groups,
            outputs,
            kernel,
            groups,
        )
    }

    pub fn stride(mut self, stride: usize) -> Self {
        self.stride = stride.max(1);
        self.set_groups(|conv| conv.stride = stride.max(1));
        self
    }

    pub fn dilation(mut self, dilation: usize) -> Self {
        self.dilation = dilation.max(1);
        self.set_groups(|conv| conv.dilation = dilation.max(1));
        self
    }

    pub fn padding(mut self, padding: Padding) -> Self {
        self.padding = padding;
        self.set_groups(|conv| conv.padding = padding);
        self
    }

    fn set_groups(&mut self, set: impl Fn(&mut Conv1d)) {
        if let Kind::Grouped(convs) = &mut self.kind {
            convs.iter_mut().for_each(set);
        }
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    pub fn kernel(&self) -> usize {
        self.kernel
    }

    /// `frames` 帧输入对应的输出帧数。
    pub fn output_frames(&self, frames: usize) -> usize {
        let (left, right) = self.padding.amounts(self.kernel, self.dilation);
        let span = (self.kernel - 1) * self.dilation + 1;
        let padded = frames + left + right;
        if padded < span {
            0
        } else {
            (padded - span) / self.stride + 1
        }
    }

    /// 输出时刻 `time` 的第 `tap` 个抽头对应的输入帧（落在填充里时为 None）。
    #[inline(always)]
    fn source(&self, time: usize, tap: usize, left: usize, frames: usize) -> Option<usize> {
        (time * self.stride + tap * self.dilation)
            .checked_sub(left)
            .filter(|source| *source < frames)
    }

    /// 输入 frames×inputs，返回 output_frames×outputs。
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (inputs, outputs, kernel) = (self.inputs, self.outputs, self.kernel);
        let frames = x.len() / inputs;
        let (left, _) = self.padding.amounts(kernel, self.dilation);
        let count = self.output_frames(frames);
        let mut out = vec![0.0; count * outputs];
        match &self.kind {
            Kind::Dense(weight) if outputs == 1 => {
                // 输出只有一个通道时矩阵乘不划算，直接逐点计算。
                let start = self.bias.as_ref().map_or(0.0, |bias| bias[0]);
                out.par_iter_mut().enumerate().for_each(|(time, value)| {
                    let mut sum = start;
                    for tap in 0..kernel {
                        let Some(source) = self.source(time, tap, left, frames) else {
                            continue;
                        };
                        let weights = &weight[tap * inputs..(tap + 1) * inputs];
                        let row = &x[source * inputs..(source + 1) * inputs];
                        sum += weights.iter().zip(row).map(|(w, v)| w * v).sum::<f32>();
                    }
                    *value = sum;
                });
            }
            Kind::Dense(weight) => self.dense(weight, x, frames, left, &mut out),
            Kind::Depthwise(weight) => {
                out.par_chunks_mut(outputs)
                    .enumerate()
                    .for_each(|(time, row)| {
                        match &self.bias {
                            Some(bias) => row.copy_from_slice(bias),
                            None => row.fill(0.0),
                        }
                        for tap in 0..kernel {
                            let Some(source) = self.source(time, tap, left, frames) else {
                                continue;
                            };
                            let weights = &weight[tap * outputs..(tap + 1) * outputs];
                            let input = &x[source * outputs..(source + 1) * outputs];
                            for ((value, weight), input) in row.iter_mut().zip(weights).zip(input) {
                                *value += weight * input;
                            }
                        }
                    });
            }
            Kind::Grouped(convs) => {
                let per_group = inputs / convs.len();
                for (group, conv) in convs.iter().enumerate() {
                    let part: Vec<f32> = x
                        .chunks_exact(inputs)
                        .flat_map(|row| &row[group * per_group..(group + 1) * per_group])
                        .copied()
                        .collect();
                    let result = conv.forward(&part);
                    let width = conv.outputs;
                    for (target, source) in out
                        .chunks_exact_mut(outputs)
                        .zip(result.chunks_exact(width))
                    {
                        target[group * width..(group + 1) * width].copy_from_slice(source);
                    }
                }
            }
        }
        out
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在的设备上计算。
    pub fn run(&self, x: &Array) -> Result<Array, String> {
        match x {
            Array::Host(x) => Ok(Array::Host(self.forward(x))),
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(x).map(Array::Gpu),
        }
    }

    #[cfg(nncoss_gpu)]
    fn gpu(&self, x: &DeviceArray) -> Result<DeviceArray, String> {
        let context = x.context();
        let (inputs, outputs, kernel) = (self.inputs, self.outputs, self.kernel);
        let frames = x.len() / inputs;
        let (left, _) = self.padding.amounts(kernel, self.dilation);
        let count = self.output_frames(frames);
        let bias = optional_on(self.bias.as_ref(), context)?;
        let geometry = (self.stride, self.dilation, left);
        match &self.kind {
            Kind::Dense(weight) if outputs == 1 => context.conv1d_single(
                x,
                &weight.on(context)?,
                bias.as_ref(),
                (frames, inputs, kernel),
                geometry,
                count,
            ),
            Kind::Dense(weight) => context.gemm(
                x,
                nncoss_gpu::nn::Input::Conv1d {
                    offset: 0,
                    frames,
                    inputs,
                    stride: self.stride,
                    dilation: self.dilation,
                    left,
                },
                &weight.on(context)?,
                bias.as_ref(),
                (count, outputs, kernel * inputs),
            ),
            Kind::Depthwise(weight) => context.depthwise1d(
                x,
                &weight.on(context)?,
                bias.as_ref(),
                (frames, outputs, kernel),
                geometry,
                count,
            ),
            // 其他分组没有内核：在 CPU 上算。
            Kind::Grouped(_) => {
                let result = self.forward(&x.download().map_err(gpu_error)?);
                context.upload(&result)
            }
        }
        .map_err(gpu_error)
    }

    fn dense(&self, weight: &[f32], x: &[f32], frames: usize, left: usize, out: &mut [f32]) {
        let (inputs, outputs, kernel) = (self.inputs, self.outputs, self.kernel);
        let width = kernel * inputs;
        let direct = kernel == 1 && self.stride == 1 && left == 0;
        let rows = tile_rows(width);
        let accumulate = self.bias.is_some();
        out.par_chunks_mut(rows * outputs)
            .enumerate()
            .for_each(|(tile, out)| {
                let first = tile * rows;
                let count = out.len() / outputs;
                if let Some(bias) = &self.bias {
                    for row in out.chunks_exact_mut(outputs) {
                        row.copy_from_slice(bias);
                    }
                }
                if direct {
                    gemm_serial(
                        count,
                        outputs,
                        inputs,
                        Matrix::rows(&x[first * inputs..], inputs),
                        Matrix::transposed(weight, inputs),
                        out,
                        outputs,
                        accumulate,
                    );
                    return;
                }
                IM2COL.with(|cell| {
                    let mut columns = cell.borrow_mut();
                    columns.clear();
                    columns.resize(count * width, 0.0);
                    for (row, target) in columns.chunks_exact_mut(width).enumerate() {
                        for tap in 0..kernel {
                            if let Some(source) = self.source(first + row, tap, left, frames) {
                                target[tap * inputs..(tap + 1) * inputs]
                                    .copy_from_slice(&x[source * inputs..(source + 1) * inputs]);
                            }
                        }
                    }
                    gemm_serial(
                        count,
                        outputs,
                        width,
                        Matrix::rows(&columns, width),
                        Matrix::transposed(weight, width),
                        out,
                        outputs,
                        accumulate,
                    );
                });
            });
    }
}

/// 一维转置卷积（不分组）：输入第 t 帧散布到完整输出的 t·stride + tap 处，再按
/// [`Padding`] 从两侧去掉若干个（因果为去掉右侧 kernel − stride 个，输出为输入的 stride 倍长）。
#[derive(Debug, Clone)]
pub struct ConvTranspose1d {
    /// [inputs][kernel][outputs]（PyTorch 的 [inputs][outputs][kernel] 重排）。
    weight: Vec<f32>,
    /// GPU 上的权重：[kernel][outputs][inputs]（矩阵乘的 B 按 [列][k] 存放）。
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    gpu_weight: GpuCache,
    bias: Option<Param>,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: usize,
    padding: Padding,
}

impl ConvTranspose1d {
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        if weight.len() != inputs * outputs * kernel || kernel == 0 {
            return Err("转置卷积权重的长度与形状不符".into());
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("转置卷积偏置的长度与输出通道数不符".into());
        }
        Ok(Self {
            weight: permute(weight, &[inputs, outputs, kernel], &[0, 2, 1]),
            gpu_weight: GpuCache::default(),
            bias: bias.map(Param::from),
            inputs,
            outputs,
            kernel,
            stride: 1,
            padding: Padding::Fixed(0, 0),
        })
    }

    /// 读 `{name}.weight`（`[inputs][outputs][kernel]`）与可选的 `{name}.bias`。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let [inputs, outputs, kernel] = weight.shape[..] else {
            return Err(format!(
                "{} 的形状 {:?} 不是一维转置卷积",
                scope.name(name),
                weight.shape
            ));
        };
        let bias = read_bias(scope, name, outputs)?;
        Self::new(&weight.data, bias, inputs, outputs, kernel)
    }

    pub fn stride(mut self, stride: usize) -> Self {
        self.stride = stride.max(1);
        self
    }

    pub fn padding(mut self, padding: Padding) -> Self {
        self.padding = padding;
        self
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    fn trims(&self) -> (usize, usize) {
        match self.padding {
            Padding::Fixed(left, right) => (left, right),
            Padding::Causal => (0, self.kernel.saturating_sub(self.stride)),
        }
    }

    /// `frames` 帧输入对应的输出帧数。
    pub fn output_frames(&self, frames: usize) -> usize {
        if frames == 0 {
            return 0;
        }
        let (left, right) = self.trims();
        ((frames - 1) * self.stride + self.kernel).saturating_sub(left + right)
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在的设备上计算。
    pub fn run(&self, x: &Array) -> Result<Array, String> {
        match x {
            Array::Host(x) => Ok(Array::Host(self.forward(x))),
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let context = x.context();
                let frames = x.len() / self.inputs;
                let (trim, _) = self.trims();
                let width = self.kernel * self.outputs;
                let weight = self.gpu_weight.get(context, || {
                    std::borrow::Cow::Owned(crate::tensor::transpose(
                        &self.weight,
                        self.inputs,
                        width,
                    ))
                })?;
                context
                    .conv_transpose1d(
                        x,
                        &weight,
                        optional_on(self.bias.as_ref(), context)?.as_ref(),
                        (frames, self.inputs, self.outputs, self.kernel, self.stride),
                        trim,
                        self.output_frames(frames),
                    )
                    .map(Array::Gpu)
                    .map_err(gpu_error)
            }
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        // 权重矩阵（inputs × kernel·outputs）可能很大：按帧切成较大的块依次计算，每块用并行的
        // 矩阵乘，避免许多小块各自重新打包整个权重。
        let rows = TRANSPOSED_TILE_VALUES / (self.kernel * self.outputs);
        self.forward_in_tiles(x, rows.max(MAX_TILE_ROWS))
    }

    fn forward_in_tiles(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (inputs, outputs, kernel, stride) =
            (self.inputs, self.outputs, self.kernel, self.stride);
        let frames = x.len() / inputs;
        let length = self.output_frames(frames);
        if length == 0 {
            return Vec::new();
        }
        let (trim, _) = self.trims();
        // 按输出所在的“时刻”（完整输出位置 / stride）计算：时刻 t 的 stride 个输出来自输入帧
        // t, t − 1, …（核长超过步长时）。
        let (first_time, end_time) = (trim / stride, (trim + length).div_ceil(stride));
        let reach = kernel.div_ceil(stride) - 1;
        let width = kernel * outputs;
        let mut out = vec![0.0; (end_time - first_time) * stride * outputs];
        let mut products = Vec::new();
        for first in (first_time..end_time).step_by(rows) {
            let count = rows.min(end_time - first);
            let start = first.saturating_sub(reach).min(frames);
            let stop = (first + count).min(frames);
            let span = stop.saturating_sub(start);
            products.clear();
            products.resize(span * width, 0.0);
            gemm(
                span,
                width,
                inputs,
                Matrix::rows(&x[start * inputs..], inputs),
                Matrix::rows(&self.weight, width),
                &mut products,
                width,
                false,
            );
            let products = &products;
            let offset = (first - first_time) * stride * outputs;
            out[offset..offset + count * stride * outputs]
                .par_chunks_mut(stride * outputs)
                .enumerate()
                .for_each(|(frame, out)| {
                    let time = first + frame;
                    for phase in 0..stride {
                        let target = &mut out[phase * outputs..(phase + 1) * outputs];
                        match &self.bias {
                            Some(bias) => target.copy_from_slice(bias),
                            None => target.fill(0.0),
                        }
                        let mut back = 0;
                        while phase + back * stride < kernel && time >= start + back {
                            let source = time - back;
                            if source < stop {
                                let tap = phase + back * stride;
                                let row = &products[(source - start) * width + tap * outputs..];
                                for (target, value) in target.iter_mut().zip(&row[..outputs]) {
                                    *target += value;
                                }
                            }
                            back += 1;
                        }
                    }
                });
        }
        let skip = (trim - first_time * stride) * outputs;
        out.drain(..skip);
        out.truncate(length * outputs);
        out
    }
}

/// 二维卷积（不分组）：激活为 `[H][W][C]`，权重取自 PyTorch 的 `[outputs][inputs][kh][kw]`，
/// 其中 PyTorch 的第一个空间维对应这里的 H。
#[derive(Debug, Clone)]
pub struct Conv2d {
    /// [outputs][kh][kw][inputs]。
    weight: Param,
    bias: Option<Param>,
    inputs: usize,
    outputs: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
}

impl Conv2d {
    pub fn new(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        kernel: (usize, usize),
    ) -> Result<Self, String> {
        if weight.len() != outputs * inputs * kernel.0 * kernel.1 || kernel.0 * kernel.1 == 0 {
            return Err("二维卷积权重的长度与形状不符".into());
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("二维卷积偏置的长度与输出通道数不符".into());
        }
        Ok(Self {
            weight: permute(
                weight,
                &[outputs, inputs, kernel.0, kernel.1],
                &[0, 2, 3, 1],
            )
            .into(),
            bias: bias.map(Param::from),
            inputs,
            outputs,
            kernel,
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
        })
    }

    /// 读 `{name}.weight`（`[outputs][inputs][kh][kw]`）与可选的 `{name}.bias`。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let [outputs, inputs, kh, kw] = weight.shape[..] else {
            return Err(format!(
                "{} 的形状 {:?} 不是二维卷积",
                scope.name(name),
                weight.shape
            ));
        };
        let bias = read_bias(scope, name, outputs)?;
        Self::new(&weight.data, bias, inputs, outputs, (kh, kw))
    }

    /// 步长、两侧补零的个数与膨胀，各为 (H 方向, W 方向)。
    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = (stride.0.max(1), stride.1.max(1));
        self
    }

    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn dilation(mut self, dilation: (usize, usize)) -> Self {
        self.dilation = (dilation.0.max(1), dilation.1.max(1));
        self
    }

    /// 交换两个空间维：用于激活的维度顺序与 PyTorch 相反时（例如 PyTorch 为 [C][频率][时间]，
    /// 这里按时间主序存成 [时间][频率][C]）。
    pub fn swap_axes(mut self) -> Self {
        let (kh, kw) = self.kernel;
        self.weight = permute(
            &self.weight,
            &[self.outputs, kh, kw, self.inputs],
            &[0, 2, 1, 3],
        )
        .into();
        let swap = |(a, b): (usize, usize)| (b, a);
        self.kernel = swap(self.kernel);
        self.stride = swap(self.stride);
        self.padding = swap(self.padding);
        self.dilation = swap(self.dilation);
        self
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// 输入为 height×width 时的输出尺寸。
    pub fn output_size(&self, height: usize, width: usize) -> (usize, usize) {
        let size = |length: usize, kernel: usize, stride: usize, padding: usize, dilation| {
            let span = (kernel - 1) * dilation + 1;
            let padded = length + 2 * padding;
            if padded < span {
                0
            } else {
                (padded - span) / stride + 1
            }
        };
        (
            size(
                height,
                self.kernel.0,
                self.stride.0,
                self.padding.0,
                self.dilation.0,
            ),
            size(
                width,
                self.kernel.1,
                self.stride.1,
                self.padding.1,
                self.dilation.1,
            ),
        )
    }

    /// 同 [`forward`](Self::forward)，在 `x` 所在的设备上计算。
    pub fn run(
        &self,
        x: &Array,
        height: usize,
        width: usize,
    ) -> Result<(Array, usize, usize), String> {
        match x {
            Array::Host(x) => {
                let (out, h, w) = self.forward(x, height, width);
                Ok((Array::Host(out), h, w))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                if x.len() != height * width * self.inputs {
                    return Err("二维卷积的输入尺寸不符".into());
                }
                let context = x.context();
                let (out_height, out_width) = self.output_size(height, width);
                let (kh, kw) = self.kernel;
                let out = context
                    .gemm(
                        x,
                        nncoss_gpu::nn::Input::Conv2d {
                            height,
                            width,
                            out_width,
                            inputs: self.inputs,
                            kw,
                            stride: self.stride,
                            padding: self.padding,
                            dilation: self.dilation,
                        },
                        &self.weight.on(context)?,
                        optional_on(self.bias.as_ref(), context)?.as_ref(),
                        (out_height * out_width, self.outputs, kh * kw * self.inputs),
                    )
                    .map_err(gpu_error)?;
                Ok((Array::Gpu(out), out_height, out_width))
            }
        }
    }

    /// 输入 `[height][width][inputs]`，返回 (`[H'][W'][outputs]`, H', W')。
    pub fn forward(&self, x: &[f32], height: usize, width: usize) -> (Vec<f32>, usize, usize) {
        let (inputs, outputs) = (self.inputs, self.outputs);
        assert_eq!(x.len(), height * width * inputs, "二维卷积的输入尺寸不符");
        let (out_height, out_width) = self.output_size(height, width);
        let (kh, kw) = self.kernel;
        let columns_width = kh * kw * inputs;
        let mut out = vec![0.0; out_height * out_width * outputs];
        let rows = tile_rows(columns_width);
        let accumulate = self.bias.is_some();
        out.par_chunks_mut(rows * outputs)
            .enumerate()
            .for_each(|(tile, out)| {
                let first = tile * rows;
                let count = out.len() / outputs;
                if let Some(bias) = &self.bias {
                    for row in out.chunks_exact_mut(outputs) {
                        row.copy_from_slice(bias);
                    }
                }
                IM2COL.with(|cell| {
                    let mut columns = cell.borrow_mut();
                    columns.clear();
                    columns.resize(count * columns_width, 0.0);
                    for (row, target) in columns.chunks_exact_mut(columns_width).enumerate() {
                        let (y, x_out) = ((first + row) / out_width, (first + row) % out_width);
                        for i in 0..kh {
                            let Some(source_y) = (y * self.stride.0 + i * self.dilation.0)
                                .checked_sub(self.padding.0)
                                .filter(|value| *value < height)
                            else {
                                continue;
                            };
                            for j in 0..kw {
                                let Some(source_x) = (x_out * self.stride.1 + j * self.dilation.1)
                                    .checked_sub(self.padding.1)
                                    .filter(|value| *value < width)
                                else {
                                    continue;
                                };
                                let source = (source_y * width + source_x) * inputs;
                                target[(i * kw + j) * inputs..(i * kw + j + 1) * inputs]
                                    .copy_from_slice(&x[source..source + inputs]);
                            }
                        }
                    }
                    gemm_serial(
                        count,
                        outputs,
                        columns_width,
                        Matrix::rows(&columns, columns_width),
                        Matrix::transposed(&self.weight, columns_width),
                        out,
                        outputs,
                        accumulate,
                    );
                });
            });
        (out, out_height, out_width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    /// PyTorch 定义的一维卷积（权重为 PyTorch 布局）。
    #[allow(clippy::too_many_arguments)]
    fn reference_conv(
        x: &[f32],
        weight: &[f32],
        bias: &[f32],
        inputs: usize,
        outputs: usize,
        kernel: usize,
        groups: usize,
        stride: usize,
        dilation: usize,
        (left, right): (usize, usize),
    ) -> Vec<f32> {
        let frames = x.len() / inputs;
        let padded = frames + left + right;
        let span = (kernel - 1) * dilation + 1;
        let count = if padded < span {
            0
        } else {
            (padded - span) / stride + 1
        };
        let (per_group, outputs_per_group) = (inputs / groups, outputs / groups);
        let mut out = vec![0.0; count * outputs];
        for time in 0..count {
            for output in 0..outputs {
                let group = output / outputs_per_group;
                let mut sum = bias[output];
                for tap in 0..kernel {
                    let position = (time * stride + tap * dilation) as isize - left as isize;
                    if position < 0 || position >= frames as isize {
                        continue;
                    }
                    for input in 0..per_group {
                        sum += weight[(output * per_group + input) * kernel + tap]
                            * x[position as usize * inputs + group * per_group + input];
                    }
                }
                out[time * outputs + output] = sum;
            }
        }
        out
    }

    #[test]
    fn conv1d_matches_definition() {
        // (inputs, outputs, kernel, groups, stride, dilation, padding, frames)
        let cases = [
            (5, 7, 7, 1, 1, 3, Padding::Causal, 700),
            (3, 4, 1, 1, 1, 1, Padding::Causal, 50),
            (6, 1, 7, 1, 1, 1, Padding::Causal, 40),
            (2, 9, 3, 1, 1, 1, Padding::Causal, 1),
            (4, 6, 3, 1, 2, 1, Padding::symmetric(1), 33),
            (4, 4, 7, 4, 1, 1, Padding::Causal, 60),
            (6, 4, 3, 2, 2, 2, Padding::Fixed(2, 1), 25),
            (3, 5, 4, 1, 3, 1, Padding::Fixed(0, 0), 2),
        ];
        for (inputs, outputs, kernel, groups, stride, dilation, padding, frames) in cases {
            let weight = test_values(outputs * inputs / groups * kernel, 1);
            let bias = test_values(outputs, 2);
            let conv = Conv1d::new(&weight, Some(bias.clone()), inputs, outputs, kernel, groups)
                .unwrap()
                .stride(stride)
                .dilation(dilation)
                .padding(padding);
            let x = test_values(frames * inputs, 3);
            let expected = reference_conv(
                &x,
                &weight,
                &bias,
                inputs,
                outputs,
                kernel,
                groups,
                stride,
                dilation,
                padding.amounts(kernel, dilation),
            );
            assert_eq!(conv.output_frames(frames) * outputs, expected.len());
            assert_close(&conv.forward(&x), &expected, 1e-5);
        }
    }

    #[test]
    fn transposed_conv_matches_scatter_definition() {
        // (inputs, outputs, kernel, stride, padding, frames)
        let cases = [
            (4, 3, 6, 3, Padding::Causal, 600),
            (3, 5, 2, 2, Padding::Causal, 37),
            (2, 2, 3, 3, Padding::Causal, 9),
            (3, 2, 5, 2, Padding::Fixed(2, 1), 11),
            (2, 3, 7, 2, Padding::Fixed(3, 3), 13),
            (2, 2, 2, 3, Padding::Fixed(0, 0), 5),
        ];
        for (inputs, outputs, kernel, stride, padding, frames) in cases {
            let weight = test_values(inputs * outputs * kernel, 4);
            let bias = test_values(outputs, 5);
            let conv = ConvTranspose1d::new(&weight, Some(bias.clone()), inputs, outputs, kernel)
                .unwrap()
                .stride(stride)
                .padding(padding);
            let x = test_values(frames * inputs, 6);
            let full = (frames - 1) * stride + kernel;
            let mut expected = vec![0.0; full * outputs];
            for time in 0..frames {
                for tap in 0..kernel {
                    for output in 0..outputs {
                        let mut sum = 0.0;
                        for input in 0..inputs {
                            sum += x[time * inputs + input]
                                * weight[(input * outputs + output) * kernel + tap];
                        }
                        expected[(time * stride + tap) * outputs + output] += sum;
                    }
                }
            }
            for (index, value) in expected.iter_mut().enumerate() {
                *value += bias[index % outputs];
            }
            let (left, right) = conv.trims();
            let expected = &expected[left * outputs..(full - right) * outputs];
            for actual in [conv.forward(&x), conv.forward_in_tiles(&x, 7)] {
                assert_close(&actual, expected, 1e-5);
            }
        }
    }

    #[test]
    fn conv2d_matches_definition_and_axis_swap() {
        let (inputs, outputs, kh, kw) = (3, 4, 3, 2);
        let (height, width) = (9, 7);
        let weight = test_values(outputs * inputs * kh * kw, 7);
        let bias = test_values(outputs, 8);
        let conv = Conv2d::new(&weight, Some(bias.clone()), inputs, outputs, (kh, kw))
            .unwrap()
            .stride((2, 1))
            .padding((1, 1))
            .dilation((1, 2));
        let x = test_values(height * width * inputs, 9);
        let (out, out_height, out_width) = conv.forward(&x, height, width);
        let mut expected = vec![0.0; out_height * out_width * outputs];
        for y in 0..out_height {
            for z in 0..out_width {
                for output in 0..outputs {
                    let mut sum = bias[output];
                    for i in 0..kh {
                        for j in 0..kw {
                            let sy = (y * 2 + i) as isize - 1;
                            let sz = (z + j * 2) as isize - 1;
                            if sy < 0 || sz < 0 || sy >= height as isize || sz >= width as isize {
                                continue;
                            }
                            for input in 0..inputs {
                                sum += weight[((output * inputs + input) * kh + i) * kw + j]
                                    * x[((sy as usize) * width + sz as usize) * inputs + input];
                            }
                        }
                    }
                    expected[(y * out_width + z) * outputs + output] = sum;
                }
            }
        }
        assert_eq!((out_height, out_width), (5, 7));
        assert_close(&out, &expected, 1e-5);
        // 交换输入的两个空间维后，交换过轴的卷积给出交换过的结果。
        let swapped_x = permute(&x, &[height, width, inputs], &[1, 0, 2]);
        let (swapped, h, w) = conv.clone().swap_axes().forward(&swapped_x, width, height);
        assert_eq!((h, w), (out_width, out_height));
        let back = permute(&swapped, &[h, w, outputs], &[1, 0, 2]);
        assert_close(&back, &expected, 1e-5);
    }
}
