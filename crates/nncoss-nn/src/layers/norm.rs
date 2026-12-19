//! 逐行归一化：LayerNorm（权重与偏置可选）、RMSNorm、分组 RMSNorm 与门控 RMSNorm。

use nncoss_core::pool::parallel_chunks_mut;

use super::Activation;
use crate::device::{Array, Param};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error, optional_on};
use crate::weights::Scope;

/// 归一化在 GPU 上一行最多的宽度（更宽时在 CPU 上计算）。
#[cfg(nncoss_gpu)]
const GPU_ROW: usize = nncoss_gpu::nn::MAX_ROW;

#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Option<Param>,
    bias: Option<Param>,
    width: usize,
    eps: f32,
}

impl LayerNorm {
    pub fn new(
        weight: Option<Vec<f32>>,
        bias: Option<Vec<f32>>,
        width: usize,
        eps: f32,
    ) -> Result<Self, String> {
        if [&weight, &bias]
            .iter()
            .any(|value| value.as_ref().is_some_and(|value| value.len() != width))
            || width == 0
        {
            return Err("LayerNorm 的权重长度不符".into());
        }
        Ok(Self {
            weight: weight.map(Param::from),
            bias: bias.map(Param::from),
            width,
            eps,
        })
    }

    /// 读 `{name}.weight` 与可选的 `{name}.bias`。
    pub fn load(scope: &Scope, name: &str, eps: f32) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let width = weight.data.len();
        let bias = scope.optional(&format!("{name}.bias"), &[width])?;
        Self::new(Some(weight.data), bias, width, eps)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        let width = self.width;
        parallel_chunks_mut(x, width, width * 2, &|_, row| {
            let mean = row.iter().sum::<f32>() / width as f32;
            let variance = row
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f32>()
                / width as f32;
            let scale = 1.0 / (variance + self.eps).sqrt();
            match (&self.weight, &self.bias) {
                (Some(weight), Some(bias)) => {
                    for ((value, weight), bias) in
                        row.iter_mut().zip(weight.iter()).zip(bias.iter())
                    {
                        *value = (*value - mean) * scale * weight + bias;
                    }
                }
                (Some(weight), None) => {
                    for (value, weight) in row.iter_mut().zip(weight.iter()) {
                        *value = (*value - mean) * scale * weight;
                    }
                }
                (None, bias) => {
                    for (index, value) in row.iter_mut().enumerate() {
                        *value = (*value - mean) * scale + bias.as_ref().map_or(0.0, |b| b[index]);
                    }
                }
            }
        });
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        self.forward_in_place(&mut out);
        out
    }

    /// 在 `x` 所在的设备上计算（在主机上时原地）。
    pub fn run(&self, x: Array) -> Result<Array, String> {
        match x {
            Array::Host(mut data) => {
                self.forward_in_place(&mut data);
                Ok(Array::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(&x).map(Array::Gpu),
        }
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu(&self, x: &DeviceArray) -> Result<DeviceArray, String> {
        let context = x.context();
        if self.width > GPU_ROW {
            let data = self.forward(&x.download().map_err(gpu_error)?);
            return context.upload(&data).map_err(gpu_error);
        }
        context
            .norm(
                x,
                self.width,
                optional_on(self.weight.as_ref(), context)?.as_ref(),
                optional_on(self.bias.as_ref(), context)?.as_ref(),
                self.eps,
                false,
            )
            .map_err(gpu_error)
    }
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Param,
    eps: f32,
}

impl RmsNorm {
    pub fn new(weight: Vec<f32>, eps: f32) -> Result<Self, String> {
        if weight.is_empty() {
            return Err("RMSNorm 的权重为空".into());
        }
        Ok(Self {
            weight: weight.into(),
            eps,
        })
    }

    /// 零中心 RMSNorm（`norm(x) * (1 + weight)`，如 Gemma / Qwen4）：在构造时把 `+ 1` 并入权重，
    /// 直接复用同一套 CPU / WASM / GPU 内核。
    pub fn new_zero_centered(mut weight: Vec<f32>, eps: f32) -> Result<Self, String> {
        for value in &mut weight {
            *value += 1.0;
        }
        Self::new(weight, eps)
    }

    /// 读 `{name}.weight`。
    pub fn load(scope: &Scope, name: &str, eps: f32) -> Result<Self, String> {
        Self::new(scope.load(&format!("{name}.weight"))?.data, eps)
    }

    /// 读零中心权重 `{name}.weight`（按 `1 + weight` 生效）。
    pub fn load_zero_centered(scope: &Scope, name: &str, eps: f32) -> Result<Self, String> {
        Self::new_zero_centered(scope.load(&format!("{name}.weight"))?.data, eps)
    }

    pub fn width(&self) -> usize {
        self.weight.len()
    }

    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        let width = self.weight.len();
        parallel_chunks_mut(x, width, width * 2, &|_, row| self.row(row));
    }

    /// 只归一化一行（`width` 个值）。
    pub fn row(&self, row: &mut [f32]) {
        let width = self.weight.len();
        let mean = row.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean + self.eps).sqrt();
        for (value, weight) in row.iter_mut().zip(self.weight.iter()) {
            *value = weight * (*value * scale);
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        self.forward_in_place(&mut out);
        out
    }

    /// 在 `x` 所在的设备上计算（在主机上时原地）。
    pub fn run(&self, x: Array) -> Result<Array, String> {
        match x {
            Array::Host(mut data) => {
                self.forward_in_place(&mut data);
                Ok(Array::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(&x).map(Array::Gpu),
        }
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu(&self, x: &DeviceArray) -> Result<DeviceArray, String> {
        let context = x.context();
        if self.weight.len() > GPU_ROW {
            let data = self.forward(&x.download().map_err(gpu_error)?);
            return context.upload(&data).map_err(gpu_error);
        }
        context
            .norm(
                x,
                self.weight.len(),
                Some(&self.weight.on(context)?),
                None,
                self.eps,
                true,
            )
            .map_err(gpu_error)
    }
}

/// 分组 RMSNorm：把长度为 `total_width` 的每行切成 `groups` 段（每段 `group_size` 个元素），
/// 每段独立求均方根并乘以各自的缩放权重（支持常规权重或零中心 `1 + weight`）。
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    weight: Param,
    group_size: usize,
    eps: f32,
}

impl GroupedRmsNorm {
    pub fn new(weight: Vec<f32>, group_size: usize, eps: f32) -> Result<Self, String> {
        if weight.is_empty() || group_size == 0 || !weight.len().is_multiple_of(group_size) {
            return Err(format!(
                "GroupedRmsNorm 的权重长度 {} 与分组大小 {group_size} 不符",
                weight.len()
            ));
        }
        Ok(Self {
            weight: weight.into(),
            group_size,
            eps,
        })
    }

    /// 零中心分组 RMSNorm（`norm(x_g) * (1 + w_g)`，用于 Hyper-Connections 与 PLE）。
    pub fn new_zero_centered(
        mut weight: Vec<f32>,
        group_size: usize,
        eps: f32,
    ) -> Result<Self, String> {
        for value in &mut weight {
            *value += 1.0;
        }
        Self::new(weight, group_size, eps)
    }

    pub fn load_zero_centered(
        scope: &Scope,
        name: &str,
        group_size: usize,
        eps: f32,
    ) -> Result<Self, String> {
        Self::new_zero_centered(scope.load(&format!("{name}.weight"))?.data, group_size, eps)
    }

    pub fn width(&self) -> usize {
        self.weight.len()
    }

    pub fn group_size(&self) -> usize {
        self.group_size
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        let total = self.weight.len();
        let group_size = self.group_size;
        parallel_chunks_mut(x, total, total * 2, &|_, row| {
            for (chunk, weights) in row
                .chunks_exact_mut(group_size)
                .zip(self.weight.chunks_exact(group_size))
            {
                let mean = chunk.iter().map(|v| v * v).sum::<f32>() / group_size as f32;
                let scale = 1.0 / (mean + self.eps).sqrt();
                for (value, weight) in chunk.iter_mut().zip(weights.iter()) {
                    *value = (*value * scale) * weight;
                }
            }
        });
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        self.forward_in_place(&mut out);
        out
    }

    /// 在 `x` 所在的设备上计算（组宽 ≤ `GPU_ROW` 时直走 `NN_GROUPED_RMS_NORM` GPU 内核）。
    pub fn run(&self, x: Array) -> Result<Array, String> {
        match x {
            Array::Host(mut data) => {
                self.forward_in_place(&mut data);
                Ok(Array::Host(data))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let context = x.context();
                if self.group_size <= GPU_ROW {
                    let weight = self.weight.on(context)?;
                    return if self.group_size == self.weight.len() {
                        context.norm(&x, self.group_size, Some(&weight), None, self.eps, true)
                    } else {
                        context.grouped_rms_norm(&x, self.group_size, &weight, self.eps)
                    }
                    .map(Array::Gpu)
                    .map_err(gpu_error);
                }
                let data = self.forward(&x.download().map_err(gpu_error)?);
                context.upload(&data).map(Array::Gpu).map_err(gpu_error)
            }
        }
    }
}

/// 门控 RMSNorm：`weight * rms_norm(x) * act(gate)`（逐行独立归一化后再乘以激活后的门控）。
/// 对应 `Qwen4MoeTextRMSNormGated`（注意权重本身以 1 为中心，不加 1）。
#[derive(Debug, Clone)]
pub struct RmsNormGated {
    weight: Param,
    eps: f32,
    activation: Activation,
}

impl RmsNormGated {
    pub fn new(weight: Vec<f32>, eps: f32, activation: Activation) -> Result<Self, String> {
        if weight.is_empty() {
            return Err("RmsNormGated 的权重为空".into());
        }
        Ok(Self {
            weight: weight.into(),
            eps,
            activation,
        })
    }

    pub fn load(
        scope: &Scope,
        name: &str,
        eps: f32,
        activation: Activation,
    ) -> Result<Self, String> {
        Self::new(scope.load(&format!("{name}.weight"))?.data, eps, activation)
    }

    pub fn width(&self) -> usize {
        self.weight.len()
    }

    pub fn forward(&self, x: &[f32], gate: &[f32]) -> Result<Vec<f32>, String> {
        let width = self.weight.len();
        if x.len() != gate.len() || !x.len().is_multiple_of(width) {
            return Err(format!(
                "RmsNormGated 输入长度 {} 与门控长度 {} 不匹配（行宽 {width}）",
                x.len(),
                gate.len()
            ));
        }
        let mut out = vec![0.0; x.len()];
        parallel_chunks_mut(&mut out, width, width * 2, &|row, dst| {
            let src = &x[row * width..(row + 1) * width];
            let g = &gate[row * width..(row + 1) * width];
            let mean = src.iter().map(|v| v * v).sum::<f32>() / width as f32;
            let scale = 1.0 / (mean + self.eps).sqrt();
            for (((d, s), w), gv) in dst
                .iter_mut()
                .zip(src.iter())
                .zip(self.weight.iter())
                .zip(g.iter())
            {
                *d = (*s * scale) * *w * self.activation.apply_one(*gv);
            }
        });
        Ok(out)
    }

    pub fn run(&self, x: &Array, gate: &Array) -> Result<Array, String> {
        let width = self.weight.len();
        if x.len() != gate.len() || !x.len().is_multiple_of(width) {
            return Err(format!(
                "RmsNormGated 输入长度 {} 与门控长度 {} 不匹配（行宽 {width}）",
                x.len(),
                gate.len()
            ));
        }
        match (x, gate) {
            (Array::Host(x), Array::Host(g)) => self.forward(x, g).map(Array::Host),
            #[cfg(nncoss_gpu)]
            (Array::Gpu(x), Array::Gpu(g))
                if width <= GPU_ROW && x.context().id() == g.context().id() =>
            {
                let context = x.context();
                let weight = self.weight.on(context)?;
                let normed = context
                    .norm(x, width, Some(&weight), None, self.eps, true)
                    .map_err(gpu_error)?;
                context
                    .gated(g, &normed, self.activation.kernel())
                    .map(Array::Gpu)
                    .map_err(gpu_error)
            }
            #[cfg(nncoss_gpu)]
            (Array::Gpu(x), gate) => {
                let context = x.context();
                let x_host = x.download().map_err(gpu_error)?;
                let g_host = gate.to_vec()?;
                let out = self.forward(&x_host, &g_host)?;
                context.upload(&out).map(Array::Gpu).map_err(gpu_error)
            }
            #[cfg(nncoss_gpu)]
            (Array::Host(x), Array::Gpu(g)) => {
                let g_host = g.download().map_err(gpu_error)?;
                self.forward(x, &g_host).map(Array::Host)
            }
        }
    }
}

/// 归一化的种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    Layer,
    Rms,
}

/// 两种归一化之一（Transformer 块按配置选择）。
#[derive(Debug, Clone)]
pub enum Norm {
    Layer(LayerNorm),
    Rms(RmsNorm),
}

impl Norm {
    pub fn load(scope: &Scope, name: &str, kind: NormKind, eps: f32) -> Result<Self, String> {
        Ok(match kind {
            NormKind::Layer => Self::Layer(LayerNorm::load(scope, name, eps)?),
            NormKind::Rms => Self::Rms(RmsNorm::load(scope, name, eps)?),
        })
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        match self {
            Self::Layer(norm) => norm.forward_in_place(x),
            Self::Rms(norm) => norm.forward_in_place(x),
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        self.forward_in_place(&mut out);
        out
    }

    pub fn width(&self) -> usize {
        match self {
            Self::Layer(norm) => norm.width(),
            Self::Rms(norm) => norm.width(),
        }
    }

    /// 在 `x` 所在的设备上计算（在主机上时原地）。
    pub fn run(&self, x: Array) -> Result<Array, String> {
        match self {
            Self::Layer(norm) => norm.run(x),
            Self::Rms(norm) => norm.run(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::assert_close;

    #[test]
    fn normalizes_rows() {
        let x = [1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 2.0];
        let layer = LayerNorm::new(Some(vec![1.0, 2.0, 1.0, 1.0]), Some(vec![0.5; 4]), 4, 0.0)
            .unwrap()
            .forward(&x);
        let scale = 1.0 / 1.25f32.sqrt();
        assert_close(
            &layer[..4],
            &[
                -1.5 * scale + 0.5,
                -scale + 0.5,
                0.5 * scale + 0.5,
                1.5 * scale + 0.5,
            ],
            1e-6,
        );
        let rms = RmsNorm::new(vec![1.0; 4], 0.0).unwrap().forward(&x);
        let scale = 1.0 / 7.5f32.sqrt();
        assert_close(
            &rms[..4],
            &[scale, 2.0 * scale, 3.0 * scale, 4.0 * scale],
            1e-6,
        );
        // 零中心 RMSNorm（1 + w）与分组 RMSNorm
        let zc = RmsNorm::new_zero_centered(vec![0.0; 4], 0.0)
            .unwrap()
            .forward(&x);
        assert_close(&zc, &rms, 1e-6);
        let grouped = GroupedRmsNorm::new_zero_centered(vec![0.0; 8], 4, 0.0)
            .unwrap()
            .forward(&x);
        assert_close(&grouped, &rms, 1e-6);
        // 门控 RMSNorm
        let gate = vec![0.0f32; 8];
        let gated = RmsNormGated::new(vec![1.0; 4], 0.0, Activation::Sigmoid)
            .unwrap()
            .forward(&x, &gate)
            .unwrap();
        let half_rms: Vec<f32> = rms.iter().map(|v| v * 0.5).collect();
        assert_close(&gated, &half_rms, 1e-6);
    }
}
