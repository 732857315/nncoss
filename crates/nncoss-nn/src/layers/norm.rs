//! 逐行归一化：LayerNorm（权重与偏置可选）与 RMSNorm。

use rayon::prelude::*;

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
        x.par_chunks_mut(width).for_each(|row| {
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

    /// 读 `{name}.weight`。
    pub fn load(scope: &Scope, name: &str, eps: f32) -> Result<Self, String> {
        Self::new(scope.load(&format!("{name}.weight"))?.data, eps)
    }

    pub fn width(&self) -> usize {
        self.weight.len()
    }

    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    pub fn forward_in_place(&self, x: &mut [f32]) {
        let width = self.weight.len();
        x.par_chunks_mut(width).for_each(|row| self.row(row));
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
    }
}
