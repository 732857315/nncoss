//! 卷积：一维（步长、膨胀、填充、分组）、一维转置与二维。激活按时间主序存放（一维为
//! `[T][C]`，二维为 `[H][W][C]`）；卷积按输出切块做 im2col 后交给 [`gemm`](crate::gemm) 的
//! f32 矩阵乘，各块互不重叠，分给统一线程池。

use std::cell::RefCell;

use nncoss_core::pool::parallel_chunks_mut;

thread_local! {
    /// 每个工作线程复用的 im2col 缓冲，避免卷积每个分块都重新向系统申请与清零。
    static IM2COL: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

use super::{MAX_TILE_ROWS, tile_rows};
use crate::device::{Array, GpuCache, Param};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error, optional_on};
use crate::gemm::{Matrix, PackedBCache, gemm_packed_b, gemm_packed_b_serial};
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
    Dense(Param, PackedBCache),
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
        if groups == 0
            || !inputs.is_multiple_of(groups)
            || !outputs.is_multiple_of(groups)
            || kernel == 0
        {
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
            Kind::Dense(
                permute(weight, &[outputs, inputs, kernel], &[0, 2, 1]).into(),
                PackedBCache::default(),
            )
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
            Kind::Dense(weight, _) if outputs == 1 => {
                // 输出只有一个通道时矩阵乘不划算，直接逐点计算。
                let start = self.bias.as_ref().map_or(0.0, |bias| bias[0]);
                parallel_chunks_mut(&mut out, 1, kernel * inputs, &|time, slot| {
                    let mut sum = start;
                    for tap in 0..kernel {
                        let Some(source) = self.source(time, tap, left, frames) else {
                            continue;
                        };
                        let weights = &weight[tap * inputs..(tap + 1) * inputs];
                        let row = &x[source * inputs..(source + 1) * inputs];
                        sum += weights.iter().zip(row).map(|(w, v)| w * v).sum::<f32>();
                    }
                    slot[0] = sum;
                });
            }
            Kind::Dense(weight, packed_b) => {
                self.dense(weight, packed_b, x, frames, left, &mut out)
            }
            Kind::Depthwise(weight) => {
                parallel_chunks_mut(&mut out, outputs, kernel * outputs, &|time, row| {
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
                        depthwise_fma_add(row, weights, input);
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
            Kind::Dense(weight, _) if outputs == 1 => context.conv1d_single(
                x,
                &weight.on(context)?,
                bias.as_ref(),
                (frames, inputs, kernel),
                geometry,
                count,
            ),
            Kind::Dense(weight, _) => context.gemm(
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
            Kind::Grouped(convs) => {
                let per_group = inputs / convs.len();
                let mut parts = Vec::with_capacity(convs.len());
                for (group, conv) in convs.iter().enumerate() {
                    let sliced = context
                        .slice_channels(x, frames, inputs, per_group, group * per_group)
                        .map_err(gpu_error)?;
                    parts.push((conv.gpu(&sliced)?, conv.outputs));
                }
                let refs: Vec<(&DeviceArray, usize)> = parts.iter().map(|(a, c)| (a, *c)).collect();
                context.concat_channels(&refs, count)
            }
        }
        .map_err(gpu_error)
    }

    fn dense(
        &self,
        weight: &[f32],
        packed_b: &PackedBCache,
        x: &[f32],
        frames: usize,
        left: usize,
        out: &mut [f32],
    ) {
        let (inputs, outputs, kernel) = (self.inputs, self.outputs, self.kernel);
        let width = kernel * inputs;
        let packed = packed_b.get_or_pack(weight, width, outputs, true);
        let direct = kernel == 1 && self.stride == 1 && left == 0;
        if direct {
            let count = out.len() / outputs;
            gemm_packed_b(
                count,
                Matrix::rows(x, inputs),
                packed,
                self.bias.as_deref(),
                out,
                outputs,
                false,
            );
            return;
        }
        let total_rows = out.len() / outputs;
        let target_rows = total_rows.div_ceil(nncoss_core::pool::threads() * 4);
        let rows =
            (tile_rows(width).min(target_rows.max(12)).div_ceil(6) * 6).min(total_rows.max(1));
        parallel_chunks_mut(out, rows * outputs, rows * outputs * width, &|tile, out| {
            let first = tile * rows;
            let count = out.len() / outputs;
            IM2COL.with(|cell| {
                let mut columns = cell.borrow_mut();
                let need = count * width;
                if columns.len() < need {
                    columns.resize(need, 0.0);
                }
                let cols = &mut columns[..need];
                cols.fill(0.0);
                for (row, target) in cols.chunks_exact_mut(width).enumerate() {
                    for tap in 0..kernel {
                        if let Some(source) = self.source(first + row, tap, left, frames) {
                            target[tap * inputs..(tap + 1) * inputs]
                                .copy_from_slice(&x[source * inputs..(source + 1) * inputs]);
                        }
                    }
                }
                gemm_packed_b_serial(
                    count,
                    Matrix::rows(cols, width),
                    packed,
                    self.bias.as_deref(),
                    out,
                    outputs,
                    false,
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
    packed_b: PackedBCache,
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
            packed_b: PackedBCache::default(),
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
        let packed = self
            .packed_b
            .get_or_pack(&self.weight, inputs, width, false);
        for first in (first_time..end_time).step_by(rows) {
            let count = rows.min(end_time - first);
            let start = first.saturating_sub(reach).min(frames);
            let stop = (first + count).min(frames);
            let span = stop.saturating_sub(start);
            products.clear();
            products.resize(span * width, 0.0);
            gemm_packed_b(
                span,
                Matrix::rows(&x[start * inputs..], inputs),
                packed,
                None,
                &mut products,
                width,
                false,
            );
            let products = &products;
            let offset = (first - first_time) * stride * outputs;
            parallel_chunks_mut(
                &mut out[offset..offset + count * stride * outputs],
                stride * outputs,
                stride * outputs * 4,
                &|frame, out| {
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
                },
            );
        }
        let skip = (trim - first_time * stride) * outputs;
        out.drain(..skip);
        out.truncate(length * outputs);
        out
    }
}

#[derive(Debug, Clone)]
enum Kind2d {
    /// 权重 [outputs][kh][kw][inputs]：im2col 一行依次是 kh×kw 个邻域点的输入。
    Dense(Param, PackedBCache),
    /// 每个通道单独卷积（groups = inputs = outputs），权重 [kh][kw][channels]。
    Depthwise(Param),
    /// 其他分组：每组一个普通二维卷积。
    Grouped(Vec<Conv2d>),
}

/// 二维卷积（支持普通、深度可分离与任意分组）：激活为 `[H][W][C]`，权重取自 PyTorch 的
/// `[outputs][inputs / groups][kh][kw]`，其中 PyTorch 的第一个空间维对应这里的 H。
#[derive(Debug, Clone)]
pub struct Conv2d {
    kind: Kind2d,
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
        Self::new_grouped(weight, bias, inputs, outputs, kernel, 1)
    }

    /// 带分组的二维卷积：权重按 PyTorch 布局 `[outputs][inputs / groups][kh][kw]`。
    pub fn new_grouped(
        weight: &[f32],
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        kernel: (usize, usize),
        groups: usize,
    ) -> Result<Self, String> {
        if groups == 0
            || !inputs.is_multiple_of(groups)
            || !outputs.is_multiple_of(groups)
            || kernel.0 * kernel.1 == 0
        {
            return Err(format!(
                "二维卷积的分组 {groups} 不能整除通道数 {inputs}→{outputs}"
            ));
        }
        let per_group = inputs / groups;
        if weight.len() != outputs * per_group * kernel.0 * kernel.1 {
            return Err("二维卷积权重的长度与形状不符".into());
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("二维卷积偏置的长度与输出通道数不符".into());
        }
        let kind = if groups == 1 {
            Kind2d::Dense(
                permute(
                    weight,
                    &[outputs, inputs, kernel.0, kernel.1],
                    &[0, 2, 3, 1],
                )
                .into(),
                PackedBCache::default(),
            )
        } else if per_group == 1 && outputs == inputs {
            Kind2d::Depthwise(permute(weight, &[outputs, kernel.0, kernel.1], &[1, 2, 0]).into())
        } else {
            let outputs_per_group = outputs / groups;
            let size = outputs_per_group * per_group * kernel.0 * kernel.1;
            let convs = (0..groups)
                .map(|group| {
                    let group_bias = bias.as_ref().map(|bias| {
                        bias[group * outputs_per_group..(group + 1) * outputs_per_group].to_vec()
                    });
                    Self::new_grouped(
                        &weight[group * size..(group + 1) * size],
                        group_bias,
                        per_group,
                        outputs_per_group,
                        kernel,
                        1,
                    )
                })
                .collect::<Result<_, _>>()?;
            Kind2d::Grouped(convs)
        };
        Ok(Self {
            kind,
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
        Self::load_grouped(scope, name, 1)
    }

    /// 读带分组的 `{name}.weight`（`[outputs][inputs / groups][kh][kw]`）与可选的 `{name}.bias`。
    pub fn load_grouped(scope: &Scope, name: &str, groups: usize) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let [outputs, per_group, kh, kw] = weight.shape[..] else {
            return Err(format!(
                "{} 的形状 {:?} 不是二维卷积",
                scope.name(name),
                weight.shape
            ));
        };
        let bias = read_bias(scope, name, outputs)?;
        Self::new_grouped(
            &weight.data,
            bias,
            per_group * groups,
            outputs,
            (kh, kw),
            groups,
        )
    }

    fn set_groups(&mut self, set: impl Fn(&mut Conv2d)) {
        if let Kind2d::Grouped(convs) = &mut self.kind {
            convs.iter_mut().for_each(set);
        }
    }

    /// 步长、两侧补零的个数与膨胀，各为 (H 方向, W 方向)。
    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        let stride = (stride.0.max(1), stride.1.max(1));
        self.stride = stride;
        self.set_groups(|conv| conv.stride = stride);
        self
    }

    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self.set_groups(|conv| conv.padding = padding);
        self
    }

    pub fn dilation(mut self, dilation: (usize, usize)) -> Self {
        let dilation = (dilation.0.max(1), dilation.1.max(1));
        self.dilation = dilation;
        self.set_groups(|conv| conv.dilation = dilation);
        self
    }

    /// 交换两个空间维：用于激活的维度顺序与 PyTorch 相反时（例如 PyTorch 为 [C][频率][时间]，
    /// 这里按时间主序存成 [时间][频率][C]）。
    pub fn swap_axes(mut self) -> Self {
        let (kh, kw) = self.kernel;
        let swap = |(a, b): (usize, usize)| (b, a);
        match &mut self.kind {
            Kind2d::Dense(weight, packed_b) => {
                *weight =
                    permute(weight, &[self.outputs, kh, kw, self.inputs], &[0, 2, 1, 3]).into();
                *packed_b = PackedBCache::default();
            }
            Kind2d::Depthwise(weight) => {
                *weight = permute(weight, &[kh, kw, self.outputs], &[1, 0, 2]).into();
            }
            Kind2d::Grouped(convs) => {
                let swapped = std::mem::take(convs)
                    .into_iter()
                    .map(Conv2d::swap_axes)
                    .collect();
                *convs = swapped;
            }
        }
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

    /// 批量二维卷积：`x` 按 `[batch][height][width][inputs]` 连续排列，
    /// 输出 `[batch][out_height][out_width][outputs]`；GPU 单次 `nn_gemm_conv2d_batch` 调度，
    /// CPU 并行逐图调用 [`forward`](Self::forward)，严格 0-ULP 与逐图调用完全一致。
    pub fn run_batch_flat(
        &self,
        x: &Array,
        batch: usize,
        height: usize,
        width: usize,
    ) -> Result<(Array, usize, usize), String> {
        let (out_height, out_width) = self.output_size(height, width);
        if batch == 0 {
            return Ok((x.device().array(Vec::new())?, out_height, out_width));
        }
        if batch == 1 {
            return self.run(x, height, width);
        }
        let img_in = height * width * self.inputs;
        let img_out = out_height * out_width * self.outputs;
        match x {
            Array::Host(host_x) => {
                if host_x.len() != batch * img_in {
                    return Err("批量二维卷积的输入尺寸不符".into());
                }
                let outputs: Vec<Vec<f32>> =
                    nncoss_core::pool::parallel_map(batch, img_out * self.inputs, &|b| {
                        self.forward(&host_x[b * img_in..(b + 1) * img_in], height, width)
                            .0
                    });
                let mut flat = Vec::with_capacity(batch * img_out);
                for o in outputs {
                    flat.extend_from_slice(&o);
                }
                Ok((Array::Host(flat), out_height, out_width))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(gpu_x) => {
                if gpu_x.len() != batch * img_in {
                    return Err("批量二维卷积的输入尺寸不符".into());
                }
                match &self.kind {
                    Kind2d::Dense(weight, _) => {
                        let context = gpu_x.context();
                        let (kh, kw) = self.kernel;
                        let out = context
                            .gemm(
                                gpu_x,
                                nncoss_gpu::nn::Input::Conv2dBatch {
                                    height,
                                    width,
                                    out_height,
                                    out_width,
                                    inputs: self.inputs,
                                    kw,
                                    stride: self.stride,
                                    padding: self.padding,
                                    dilation: self.dilation,
                                },
                                &weight.on(context)?,
                                optional_on(self.bias.as_ref(), context)?.as_ref(),
                                (
                                    batch * out_height * out_width,
                                    self.outputs,
                                    kh * kw * self.inputs,
                                ),
                            )
                            .map_err(gpu_error)?;
                        Ok((Array::Gpu(out), out_height, out_width))
                    }
                    _ => {
                        let context = gpu_x.context();
                        let mut parts = Vec::with_capacity(batch);
                        for b in 0..batch {
                            let sliced = context
                                .slice(gpu_x, b * img_in, img_in)
                                .map_err(gpu_error)?;
                            let (o, _, _) = self.run(&Array::Gpu(sliced), height, width)?;
                            parts.push(o);
                        }
                        Ok((Array::concat(&parts)?, out_height, out_width))
                    }
                }
            }
        }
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
            Array::Gpu(gpu_x) => {
                if gpu_x.len() != height * width * self.inputs {
                    return Err("二维卷积的输入尺寸不符".into());
                }
                let (out_height, out_width) = self.output_size(height, width);
                match &self.kind {
                    Kind2d::Dense(weight, _) => {
                        let context = gpu_x.context();
                        let (kh, kw) = self.kernel;
                        let out = context
                            .gemm(
                                gpu_x,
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
                                &weight.on(context)?,
                                optional_on(self.bias.as_ref(), context)?.as_ref(),
                                (out_height * out_width, self.outputs, kh * kw * self.inputs),
                            )
                            .map_err(gpu_error)?;
                        Ok((Array::Gpu(out), out_height, out_width))
                    }
                    Kind2d::Depthwise(weight) => {
                        let context = gpu_x.context();
                        let out = context
                            .depthwise2d(
                                gpu_x,
                                &weight.on(context)?,
                                optional_on(self.bias.as_ref(), context)?.as_ref(),
                                (height, width, self.outputs),
                                self.kernel,
                                (out_height, out_width),
                                self.stride,
                                self.padding,
                                self.dilation,
                            )
                            .map_err(gpu_error)?;
                        Ok((Array::Gpu(out), out_height, out_width))
                    }
                    Kind2d::Grouped(convs) => {
                        let context = gpu_x.context();
                        let per_group = self.inputs / convs.len();
                        let mut parts = Vec::with_capacity(convs.len());
                        for (group, conv) in convs.iter().enumerate() {
                            let sliced = context
                                .slice_channels(
                                    gpu_x,
                                    height * width,
                                    self.inputs,
                                    per_group,
                                    group * per_group,
                                )
                                .map_err(gpu_error)?;
                            let (part, _, _) = conv.run(&Array::Gpu(sliced), height, width)?;
                            let Array::Gpu(part_gpu) = part else {
                                unreachable!()
                            };
                            parts.push((part_gpu, conv.outputs));
                        }
                        let refs: Vec<(&DeviceArray, usize)> =
                            parts.iter().map(|(a, c)| (a, *c)).collect();
                        let out = context
                            .concat_channels(&refs, out_height * out_width)
                            .map_err(gpu_error)?;
                        Ok((Array::Gpu(out), out_height, out_width))
                    }
                }
            }
        }
    }

    /// 输入 `[height][width][inputs]`，返回 (`[H'][W'][outputs]`, H', W')。
    pub fn forward(&self, x: &[f32], height: usize, width: usize) -> (Vec<f32>, usize, usize) {
        let (inputs, outputs) = (self.inputs, self.outputs);
        assert_eq!(x.len(), height * width * inputs, "二维卷积的输入尺寸不符");
        let (out_height, out_width) = self.output_size(height, width);
        let (kh, kw) = self.kernel;
        let mut out = vec![0.0; out_height * out_width * outputs];
        if out.is_empty() {
            return (out, out_height, out_width);
        }
        match &self.kind {
            Kind2d::Dense(weight, packed_b) => {
                let columns_width = kh * kw * inputs;
                let packed = packed_b.get_or_pack(weight, columns_width, outputs, true);
                let direct_1x1 =
                    kh == 1 && kw == 1 && self.stride == (1, 1) && self.padding == (0, 0);
                if direct_1x1 {
                    gemm_packed_b(
                        out_height * out_width,
                        Matrix::rows(x, inputs),
                        packed,
                        self.bias.as_deref(),
                        &mut out,
                        outputs,
                        false,
                    );
                    return (out, out_height, out_width);
                }
                let total_rows = out_height * out_width;
                // 按异构核心工作窃取粒度切分（对齐 MR=6 行，避免中小特征图仅切出少数块导致多核空转）。
                let target_rows = total_rows.div_ceil(nncoss_core::pool::threads() * 4);
                let rows = (tile_rows(columns_width)
                    .min(target_rows.max(12))
                    .div_ceil(6)
                    * 6)
                .min(total_rows.max(1));
                let y_in_start = self.padding.0.div_ceil(self.stride.0);
                let span_h = (kh - 1) * self.dilation.0;
                let y_in_end = if height + self.padding.0 > span_h {
                    ((height + self.padding.0 - span_h - 1) / self.stride.0 + 1).min(out_height)
                } else {
                    0
                };
                let x_in_start = self.padding.1.div_ceil(self.stride.1);
                let span_w = (kw - 1) * self.dilation.1;
                let x_in_end = if width + self.padding.1 > span_w {
                    ((width + self.padding.1 - span_w - 1) / self.stride.1 + 1).min(out_width)
                } else {
                    0
                };
                let contig_x = self.dilation.1 == 1;
                let row_copy_len = kw * inputs;
                parallel_chunks_mut(
                    &mut out,
                    rows * outputs,
                    rows * outputs * columns_width,
                    &|tile, out| {
                        let first = tile * rows;
                        let count = out.len() / outputs;
                        IM2COL.with(|cell| {
                            let mut columns = cell.borrow_mut();
                            let need = count * columns_width;
                            if columns.len() < need {
                                columns.resize(need, 0.0);
                            }
                            let cols = &mut columns[..need];
                            let mut y = first / out_width;
                            let mut x_out = first % out_width;
                            for target in cols.chunks_exact_mut(columns_width) {
                                let interior = y >= y_in_start
                                    && y < y_in_end
                                    && x_out >= x_in_start
                                    && x_out < x_in_end;
                                if interior {
                                    let base_y = y * self.stride.0 - self.padding.0;
                                    let base_x = x_out * self.stride.1 - self.padding.1;
                                    if contig_x {
                                        for i in 0..kh {
                                            let sy = base_y + i * self.dilation.0;
                                            let src = (sy * width + base_x) * inputs;
                                            let dst = i * row_copy_len;
                                            target[dst..dst + row_copy_len]
                                                .copy_from_slice(&x[src..src + row_copy_len]);
                                        }
                                    } else {
                                        for i in 0..kh {
                                            let sy = base_y + i * self.dilation.0;
                                            let row_src = sy * width;
                                            for j in 0..kw {
                                                let sx = base_x + j * self.dilation.1;
                                                let src = (row_src + sx) * inputs;
                                                let dst = (i * kw + j) * inputs;
                                                target[dst..dst + inputs]
                                                    .copy_from_slice(&x[src..src + inputs]);
                                            }
                                        }
                                    }
                                } else {
                                    target.fill(0.0);
                                    for i in 0..kh {
                                        let Some(source_y) = (y * self.stride.0
                                            + i * self.dilation.0)
                                            .checked_sub(self.padding.0)
                                            .filter(|value| *value < height)
                                        else {
                                            continue;
                                        };
                                        for j in 0..kw {
                                            let Some(source_x) = (x_out * self.stride.1
                                                + j * self.dilation.1)
                                                .checked_sub(self.padding.1)
                                                .filter(|value| *value < width)
                                            else {
                                                continue;
                                            };
                                            let source = (source_y * width + source_x) * inputs;
                                            let dst = (i * kw + j) * inputs;
                                            target[dst..dst + inputs]
                                                .copy_from_slice(&x[source..source + inputs]);
                                        }
                                    }
                                }
                                x_out += 1;
                                if x_out == out_width {
                                    x_out = 0;
                                    y += 1;
                                }
                            }
                            gemm_packed_b_serial(
                                count,
                                Matrix::rows(cols, columns_width),
                                packed,
                                self.bias.as_deref(),
                                out,
                                outputs,
                                false,
                            );
                        });
                    },
                );
            }
            Kind2d::Depthwise(weight) => {
                parallel_chunks_mut(&mut out, outputs, kh * kw * outputs, &|pos, row| {
                    let (y, x_out) = (pos / out_width, pos % out_width);
                    match &self.bias {
                        Some(bias) => row.copy_from_slice(bias),
                        None => row.fill(0.0),
                    }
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
                            let w = &weight[(i * kw + j) * outputs..(i * kw + j + 1) * outputs];
                            let src = &x[(source_y * width + source_x) * outputs
                                ..(source_y * width + source_x + 1) * outputs];
                            depthwise_fma_add(row, w, src);
                        }
                    }
                });
            }
            Kind2d::Grouped(convs) => {
                let per_group = inputs / convs.len();
                for (group, conv) in convs.iter().enumerate() {
                    let part: Vec<f32> = x
                        .chunks_exact(inputs)
                        .flat_map(|row| &row[group * per_group..(group + 1) * per_group])
                        .copied()
                        .collect();
                    let (result, _, _) = conv.forward(&part, height, width);
                    let width_out = conv.outputs;
                    for (target, source) in out
                        .chunks_exact_mut(outputs)
                        .zip(result.chunks_exact(width_out))
                    {
                        target[group * width_out..(group + 1) * width_out].copy_from_slice(source);
                    }
                }
            }
        }
        (out, out_height, out_width)
    }
}

/// 逐通道乘加 `dst[c] += w[c] * src[c]`（严格先乘后加，AVX2 与标量 0-ULP 逐位一致）。
#[inline]
fn depthwise_fma_add(dst: &mut [f32], weight: &[f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static AVX2: OnceLock<bool> = OnceLock::new();
        if *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2")) {
            unsafe { depthwise_add_avx2(dst, weight, src) };
            return;
        }
    }
    for ((d, &w), &s) in dst.iter_mut().zip(weight).zip(src) {
        *d += w * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn depthwise_add_avx2(dst: &mut [f32], weight: &[f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let len = dst.len().min(weight.len()).min(src.len());
    let (dp, wp, sp) = (dst.as_mut_ptr(), weight.as_ptr(), src.as_ptr());
    let mut i = 0;
    while i + 8 <= len {
        unsafe {
            let d = _mm256_loadu_ps(dp.add(i));
            let w = _mm256_loadu_ps(wp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d, _mm256_mul_ps(w, s)));
        }
        i += 8;
    }
    while i < len {
        dst[i] += weight[i] * src[i];
        i += 1;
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

    #[test]
    fn conv2d_depthwise_and_grouped_match_definition() {
        for (inputs, outputs, groups) in [(6, 6, 6), (6, 4, 2), (4, 8, 1)] {
            let (kh, kw) = if groups == 1 { (1, 1) } else { (3, 3) };
            let (height, width) = (7, 8);
            let per_group = inputs / groups;
            let outputs_per_group = outputs / groups;
            let weight = test_values(outputs * per_group * kh * kw, 11 + groups as u32);
            let bias = test_values(outputs, 17);
            let padding = if kh == 1 { (0, 0) } else { (1, 1) };
            let stride = if kh == 1 { (1, 1) } else { (2, 1) };
            let conv = Conv2d::new_grouped(
                &weight,
                Some(bias.clone()),
                inputs,
                outputs,
                (kh, kw),
                groups,
            )
            .unwrap()
            .stride(stride)
            .padding(padding);
            let x = test_values(height * width * inputs, 23);
            let (out, oh, ow) = conv.forward(&x, height, width);
            let mut expected = vec![0.0; oh * ow * outputs];
            for y in 0..oh {
                for z in 0..ow {
                    for o in 0..outputs {
                        let g = o / outputs_per_group;
                        let mut sum = bias[o];
                        for i in 0..kh {
                            let sy = (y * stride.0 + i) as isize - padding.0 as isize;
                            if sy < 0 || sy >= height as isize {
                                continue;
                            }
                            for j in 0..kw {
                                let sx = (z * stride.1 + j) as isize - padding.1 as isize;
                                if sx < 0 || sx >= width as isize {
                                    continue;
                                }
                                for c in 0..per_group {
                                    sum += weight[((o * per_group + c) * kh + i) * kw + j]
                                        * x[((sy as usize) * width + sx as usize) * inputs
                                            + g * per_group
                                            + c];
                                }
                            }
                        }
                        expected[(y * ow + z) * outputs + o] = sum;
                    }
                }
            }
            assert_close(&out, &expected, 1e-5);
        }
    }

    #[test]
    fn conv_approximate_propagates_across_worker_threads_without_drift() {
        // 构造严格区分 FMA 与先乘后加的输入：
        // a = 1 + 2^-13, b = 1 - 2^-13 => 精确积 a*b = 1 - 2^-26。
        // Exact (先乘后加)：round_f32(a*b) = 1.0 => -1.0 + 1.0 = 0.0 (0x0000_0000)。
        // FMA   (融合乘加)：fma(a, b, -1.0) = -2^-26 (0xb280_0000)。
        let eps = f32::from_bits(0x3900_0000); // 2^-13
        let a = 1.0_f32 + eps;
        let b = 1.0_f32 - eps;
        let expected_exact = 0.0_f32;
        let expected_fma = -(eps * eps); // -2^-26
        assert_eq!((a * b) + (-1.0_f32), expected_exact);
        assert_eq!(a.mul_add(b, -1.0_f32), expected_fma);
        assert_ne!(expected_exact.to_bits(), expected_fma.to_bits());

        let has_avx2_fma = {
            #[cfg(target_arch = "x86_64")]
            {
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };

        // 1) Conv2d（非 1x1，覆盖并行切块 + 非 MR/NR 整数倍尾部，确保大量分片由工作线程认领）
        let (inputs, outputs, h, w) = (16usize, 21usize, 47usize, 47usize);
        let mut w2 = vec![0.0_f32; outputs * inputs * 3 * 3];
        for o in 0..outputs {
            // center tap (i=1, j=1)
            w2[((o * inputs) * 3 + 1) * 3 + 1] = 1.0;
            w2[((o * inputs + 1) * 3 + 1) * 3 + 1] = b;
        }
        let mut x2 = vec![0.0_f32; h * w * inputs];
        for pos in 0..(h * w) {
            x2[pos * inputs] = -1.0;
            x2[pos * inputs + 1] = a;
        }
        let conv2 = Conv2d::new(&w2, None, inputs, outputs, (3, 3))
            .unwrap()
            .padding((1, 1));

        // 2) Conv1d（非 1x1，覆盖 parallel_chunks_mut 切块）
        let frames = 513usize;
        let mut w1 = vec![0.0_f32; outputs * inputs * 3];
        for o in 0..outputs {
            w1[(o * inputs) * 3 + 1] = 1.0;
            w1[(o * inputs + 1) * 3 + 1] = b;
        }
        let mut x1 = vec![0.0_f32; frames * inputs];
        for t in 0..frames {
            x1[t * inputs] = -1.0;
            x1[t * inputs + 1] = a;
        }
        let conv1 = Conv1d::new(&w1, None, inputs, outputs, 3, 1)
            .unwrap()
            .padding(Padding::symmetric(1));

        // Exact 模式：多线程与强制串行逐位一致，且每个分片输出均严格为 expected_exact。
        nncoss_core::pool::set_force_serial(true);
        let (c2_exact_ser, _, _) = conv2.forward(&x2, h, w);
        let c1_exact_ser = conv1.forward(&x1);
        nncoss_core::pool::set_force_serial(false);

        let (c2_exact_par, _, _) = conv2.forward(&x2, h, w);
        let c1_exact_par = conv1.forward(&x1);
        assert!(
            c2_exact_ser
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        assert!(
            c1_exact_ser
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        assert_eq!(
            c2_exact_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            c2_exact_ser.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Conv2d Exact 多线程与串行应逐位一致"
        );
        assert_eq!(
            c1_exact_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            c1_exact_ser.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Conv1d Exact 多线程与串行应逐位一致"
        );

        // Approximate 模式：串行参考 + 连续多次多线程执行，严禁任何分片回落 Exact 或因调度漂移。
        let (c2_approx_ser, c1_approx_ser) = crate::gemm::with_cpu_approximate(true, || {
            nncoss_core::pool::set_force_serial(true);
            let (o2, _, _) = conv2.forward(&x2, h, w);
            let o1 = conv1.forward(&x1);
            nncoss_core::pool::set_force_serial(false);
            (o2, o1)
        });
        let expected_approx = if has_avx2_fma {
            expected_fma
        } else {
            expected_exact
        };
        assert!(
            c2_approx_ser
                .iter()
                .all(|v| v.to_bits() == expected_approx.to_bits()),
            "Conv2d 串行近似参考应全员命中预期舍入 ({expected_approx:e})"
        );
        assert!(
            c1_approx_ser
                .iter()
                .all(|v| v.to_bits() == expected_approx.to_bits()),
            "Conv1d 串行近似参考应全员命中预期舍入 ({expected_approx:e})"
        );

        for round in 0..8 {
            let (c2_approx_par, c1_approx_par) = crate::gemm::with_cpu_approximate(true, || {
                let (o2, _, _) = conv2.forward(&x2, h, w);
                let o1 = conv1.forward(&x1);
                (o2, o1)
            });
            let c2_mismatches = c2_approx_par
                .iter()
                .zip(&c2_approx_ser)
                .filter(|(p, s)| p.to_bits() != s.to_bits())
                .count();
            assert_eq!(
                c2_mismatches,
                0,
                "Conv2d Approximate 第 {round} 轮有 {c2_mismatches}/{} 个元素与串行 FMA 不一致（工作线程回落 Exact 或调度漂移）",
                c2_approx_par.len()
            );
            let c1_mismatches = c1_approx_par
                .iter()
                .zip(&c1_approx_ser)
                .filter(|(p, s)| p.to_bits() != s.to_bits())
                .count();
            assert_eq!(
                c1_mismatches,
                0,
                "Conv1d Approximate 第 {round} 轮有 {c1_mismatches}/{} 个元素与串行 FMA 不一致（工作线程回落 Exact 或调度漂移）",
                c1_approx_par.len()
            );
        }

        // 退出 with_cpu_approximate 后，主线程与工作线程均须干净恢复 Exact（0-ULP）。
        let (c2_after, _, _) = conv2.forward(&x2, h, w);
        let c1_after = conv1.forward(&x1);
        assert!(
            c2_after
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        assert!(
            c1_after
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );

        // 3) 补充覆盖 Conv2d 1x1、ConvTranspose1d、Linear::forward_pair 及并行闭包内 gemm_serial（同 MoE 路径）
        let mut w1x1 = vec![0.0_f32; outputs * inputs];
        for o in 0..outputs {
            w1x1[o * inputs] = 1.0;
            w1x1[o * inputs + 1] = b;
        }
        let conv1x1 = Conv2d::new(&w1x1, None, inputs, outputs, (1, 1)).unwrap();
        let (c1x1_ex, _, _) = conv1x1.forward(&x2, h, w);
        assert!(
            c1x1_ex
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        let (c1x1_ap, _, _) =
            crate::gemm::with_cpu_approximate(true, || conv1x1.forward(&x2, h, w));
        assert!(
            c1x1_ap
                .iter()
                .all(|v| v.to_bits() == expected_approx.to_bits())
        );

        let lin_a = crate::layers::Linear::new(w1x1.clone(), None, outputs, inputs).unwrap();
        let lin_b = crate::layers::Linear::new(w1x1.clone(), None, outputs, inputs).unwrap();
        let (pa_ex, pb_ex) = crate::layers::Linear::forward_pair(&lin_a, &lin_b, &x2);
        assert!(
            pa_ex
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        assert!(
            pb_ex
                .iter()
                .all(|v| v.to_bits() == expected_exact.to_bits())
        );
        let (pa_ap, pb_ap) = crate::gemm::with_cpu_approximate(true, || {
            crate::layers::Linear::forward_pair(&lin_a, &lin_b, &x2)
        });
        assert!(
            pa_ap
                .iter()
                .all(|v| v.to_bits() == expected_approx.to_bits())
        );
        assert!(
            pb_ap
                .iter()
                .all(|v| v.to_bits() == expected_approx.to_bits())
        );

        // 模拟 MoE：外层 parallel_for 工作线程内部调用 gemm_serial
        let expert_rows = 32usize;
        let expert_out = crate::gemm::with_cpu_approximate(true, || {
            nncoss_core::pool::parallel_map(16, 1024, &|_| {
                let mut out = vec![0.0_f32; expert_rows * outputs];
                crate::gemm::gemm_serial(
                    expert_rows,
                    outputs,
                    inputs,
                    crate::gemm::Matrix::rows(&x2[..expert_rows * inputs], inputs),
                    crate::gemm::Matrix::transposed(&w1x1, inputs),
                    &mut out,
                    outputs,
                    false,
                );
                out
            })
        });
        for (slot, out) in expert_out.iter().enumerate() {
            assert!(
                out.iter().all(|v| v.to_bits() == expected_approx.to_bits()),
                "并行 gemm_serial 第 {slot} 槽未继承近似 FMA 标志"
            );
        }
    }
}
