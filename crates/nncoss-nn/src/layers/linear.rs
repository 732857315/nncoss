//! 线性层：out (rows×outputs) = x (rows×inputs) · Wᵀ + b，W 为 PyTorch 的 `[outputs][inputs]`。
//!
//! 权重通过 [`WeightParam`] 统一承载 `F32`、`BF16`、`Q8`（块长 32/64）与 `Q4`（每 32 列一组）：
//! - `F32` 在 CPU 上走 BLIS 分块 `gemm`，在 GPU 上走 `NN_GEMM`；
//! - `BF16`／`Q8`／`Q4` 在 CPU／WASM 上走 `nncoss-core` 的 AVX2／WASM-SIMD128 量化核，
//!   在 GPU 上复用预编译 `BF16_MATVEC`／`GEMM64`/`GEMM32`／`GEMM_Q4`（与 CPU 逐位一致）。

use nncoss_core::q4::{Activation as QuantActivation, Linear as QuantJob, linear_many};
use nncoss_core::{Bf16, Weight};

use crate::device::{Array, Param, WeightParam};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, GpuWeight, gpu_error, optional_on};
use crate::gemm::{Matrix, gemm, gemm_serial};
use crate::weights::Scope;

/// 线性层加载精度：按需在读取时直读 BF16 或逐矩阵流式量化为 Q8 / Q4，避免全模型膨胀为 f32。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearPrecision {
    #[default]
    F32,
    Bf16,
    Q8(usize),
    Q4,
}

#[derive(Debug, Clone)]
pub struct Linear {
    weight: WeightParam,
    bias: Option<Param>,
    inputs: usize,
    outputs: usize,
}

impl Linear {
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        Self::from_weight(Weight::F32(weight), bias, outputs, inputs)
    }

    /// 用任意精度的 `nncoss_core::Weight`（`F32` / `BF16` / `Q8` / `Q4`）构造线性层。
    pub fn from_weight(
        weight: Weight,
        bias: Option<Vec<f32>>,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        let weight = WeightParam::new(weight, outputs, inputs)?;
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("线性层的偏置长度与输出个数不符".into());
        }
        Ok(Self {
            weight,
            bias: bias.map(Param::from),
            inputs,
            outputs,
        })
    }

    /// 读 `{name}.weight`（`[outputs][inputs]`，或 1×1 卷积的 `[outputs][inputs][1]`）与可选的
    /// `{name}.bias`。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let (outputs, inputs) = parse_linear_shape(scope, name, &weight.shape)?;
        let bias = scope.optional(&format!("{name}.bias"), &[outputs])?;
        Self::new(weight.data, bias, outputs, inputs)
    }

    /// 同 [`load`](Self::load)，并检查形状。
    pub fn load_checked(
        scope: &Scope,
        name: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        let layer = Self::load(scope, name)?;
        check_linear_shape(scope, name, layer.outputs, layer.inputs, outputs, inputs)?;
        Ok(layer)
    }

    /// 以紧凑 BF16 权重直接加载 `{name}.weight`（BF16 文件零放大直读，节省 50% 内存）。
    pub fn load_bf16(scope: &Scope, name: &str) -> Result<Self, String> {
        let weight = scope.load_bf16(&format!("{name}.weight"))?;
        let (outputs, inputs) = parse_linear_shape(scope, name, &weight.shape)?;
        let bias = scope.optional(&format!("{name}.bias"), &[outputs])?;
        Self::from_weight(Weight::BF16(weight.data), bias, outputs, inputs)
    }

    /// 同 [`load_bf16`](Self::load_bf16)，并检查形状。
    pub fn load_bf16_checked(
        scope: &Scope,
        name: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, String> {
        let layer = Self::load_bf16(scope, name)?;
        check_linear_shape(scope, name, layer.outputs, layer.inputs, outputs, inputs)?;
        Ok(layer)
    }

    /// 按指定精度加载线性层（`Bf16` 零放大直读；`Q8`／`Q4` 逐矩阵即时量化后释放临时 f32）。
    pub fn load_as(scope: &Scope, name: &str, precision: LinearPrecision) -> Result<Self, String> {
        match precision {
            LinearPrecision::F32 => Self::load(scope, name),
            LinearPrecision::Bf16 => Self::load_bf16(scope, name),
            LinearPrecision::Q8(block) => Self::load(scope, name)?.quantize_q8(block),
            LinearPrecision::Q4 => Self::load(scope, name)?.quantize_q4(),
        }
    }

    /// 同 [`load_as`](Self::load_as)，并检查形状。
    pub fn load_as_checked(
        scope: &Scope,
        name: &str,
        outputs: usize,
        inputs: usize,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let layer = Self::load_as(scope, name, precision)?;
        check_linear_shape(scope, name, layer.outputs, layer.inputs, outputs, inputs)?;
        Ok(layer)
    }

    /// 还原权重的第 `row` 行写入 `output`（长度须为 `inputs`，用于共享词嵌入与 LM Head）。
    pub fn row_into(&self, row: usize, output: &mut [f32]) -> Result<(), String> {
        if row >= self.outputs {
            return Err(format!("行号 {row} 超出线性层输出维 {}", self.outputs));
        }
        if output.len() != self.inputs {
            return Err(format!(
                "输出缓冲区长度 {} 与线性层输入维 {} 不符",
                output.len(),
                self.inputs
            ));
        }
        self.weight.weight().row_into(row, output);
        Ok(())
    }

    /// 转为 BF16 存储（带宽减半，保留偏置）。
    pub fn to_bf16(&self) -> Self {
        let weight = match self.weight.weight() {
            Weight::BF16(values) => Weight::BF16(values.clone()),
            other => Weight::from_f32_as_bf16(&other.clone().into_f32()),
        };
        Self {
            weight: WeightParam::new(weight, self.outputs, self.inputs).expect("线性层形状已校验"),
            bias: self.bias.clone(),
            inputs: self.inputs,
            outputs: self.outputs,
        }
    }

    /// 量化为 Q8（块长 32 或 64，保留偏置）。
    pub fn quantize_q8(&self, block: usize) -> Result<Self, String> {
        let values = self.weight.weight().clone().into_f32();
        let weight = Weight::quantize_q8(&values, self.outputs, self.inputs, block)
            .map_err(|error| error.to_string())?;
        Self::from_weight(
            weight,
            self.bias.as_deref().map(<[f32]>::to_vec),
            self.outputs,
            self.inputs,
        )
    }

    /// 量化为 Q4（每 32 列一组，保留偏置）。
    pub fn quantize_q4(&self) -> Result<Self, String> {
        let values = self.weight.weight().clone().into_f32();
        let weight = Weight::quantize_q4(&values, self.outputs, self.inputs)
            .map_err(|error| error.to_string())?;
        Self::from_weight(
            weight,
            self.bias.as_deref().map(<[f32]>::to_vec),
            self.outputs,
            self.inputs,
        )
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    pub fn weight(&self) -> &Weight {
        self.weight.weight()
    }

    pub fn weight_f32(&self) -> Option<&[f32]> {
        self.weight.as_f32()
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// 重排输入：新的第 j 个输入是原来的第 `order[j]` 个（输入向量的排列方式改变时，
    /// 在加载时调整权重的列，计算时就不必重排激活）。
    pub fn permute_inputs(&mut self, order: &[usize]) -> Result<(), String> {
        if order.len() != self.inputs {
            return Err("输入重排的长度与输入个数不符".into());
        }
        let weight = match self.weight.weight() {
            Weight::F32(src) => {
                let mut permuted = vec![0.0; src.len()];
                for (target, source) in permuted
                    .chunks_exact_mut(self.inputs)
                    .zip(src.chunks_exact(self.inputs))
                {
                    for (target, index) in target.iter_mut().zip(order) {
                        *target = source[*index];
                    }
                }
                Weight::F32(permuted)
            }
            Weight::BF16(src) => {
                let mut permuted = vec![Bf16::from_bits(0); src.len()];
                for (target, source) in permuted
                    .chunks_exact_mut(self.inputs)
                    .zip(src.chunks_exact(self.inputs))
                {
                    for (target, index) in target.iter_mut().zip(order) {
                        *target = source[*index];
                    }
                }
                Weight::BF16(permuted)
            }
            Weight::Q8(_) | Weight::Q4(_) | Weight::Gguf(_) => {
                return Err("已量化的 Q8/Q4/GGUF 线性层不支持重排输入列".into());
            }
        };
        self.weight = WeightParam::new(weight, self.outputs, self.inputs)?;
        Ok(())
    }

    /// 输入为 rows×inputs（行主序），返回 rows×outputs。
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut out = vec![0.0; rows * self.outputs];
        self.forward_into(x, &mut out, false);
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
    pub(crate) fn gpu(&self, x: &DeviceArray) -> Result<DeviceArray, String> {
        let context = x.context();
        let rows = x.len() / self.inputs;
        let bias = optional_on(self.bias.as_ref(), context)?;
        match self.weight.on(context)? {
            GpuWeight::F32(weight) => context
                .gemm(
                    x,
                    nncoss_gpu::nn::Input::Rows { offset: 0 },
                    &weight,
                    bias.as_ref(),
                    (rows, self.outputs, self.inputs),
                )
                .map_err(gpu_error),
            GpuWeight::Quant(weight) => {
                if let Some(output) = context
                    .quant_linear(x, &weight, bias.as_ref())
                    .map_err(gpu_error)?
                {
                    return Ok(output);
                }
                // 超出预编译量化核范围时回退 CPU 逐位核，并放回同一显存上下文。
                let host = x.download().map_err(gpu_error)?;
                let output = self.forward(&host);
                context.upload(&output).map_err(gpu_error)
            }
            GpuWeight::HostFallback => {
                // 原生 GGUF K-Quant/IQ4 尚无预编译 GPU 内核：在 CPU 直接按块计算并放回显存上下文。
                let host = x.download().map_err(gpu_error)?;
                let output = self.forward(&host);
                context.upload(&output).map_err(gpu_error)
            }
        }
    }

    /// 同 [`forward`](Self::forward)，写入 `out`（rows×outputs）。
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], serial: bool) {
        let rows = x.len() / self.inputs;
        if rows == 0 {
            return;
        }
        let out = &mut out[..rows * self.outputs];
        match self.weight.weight() {
            Weight::F32(values) => {
                if let Some(bias) = &self.bias {
                    for row in out.chunks_exact_mut(self.outputs) {
                        row.copy_from_slice(bias);
                    }
                }
                let multiply = if serial { gemm_serial } else { gemm };
                multiply(
                    rows,
                    self.outputs,
                    self.inputs,
                    Matrix::rows(x, self.inputs),
                    Matrix::transposed(values, self.inputs),
                    out,
                    self.outputs,
                    self.bias.is_some(),
                );
            }
            weight => {
                let mut activations: Vec<QuantActivation> =
                    (0..rows).map(|_| QuantActivation::default()).collect();
                linear_many(
                    x,
                    &mut activations,
                    &mut [QuantJob {
                        weight,
                        bias: self.bias.as_deref(),
                        output: out,
                    }],
                );
            }
        }
    }
}

fn parse_linear_shape(
    scope: &Scope,
    name: &str,
    shape: &[usize],
) -> Result<(usize, usize), String> {
    match shape {
        [outputs, inputs] | [outputs, inputs, 1] | [outputs, inputs, 1, 1] => {
            Ok((*outputs, *inputs))
        }
        _ => Err(format!(
            "{} 的形状 {shape:?} 不是线性层",
            scope.name(&format!("{name}.weight"))
        )),
    }
}

fn check_linear_shape(
    scope: &Scope,
    name: &str,
    actual_out: usize,
    actual_in: usize,
    expected_out: usize,
    expected_in: usize,
) -> Result<(), String> {
    if (actual_out, actual_in) != (expected_out, expected_in) {
        return Err(format!(
            "{} 的形状为 {actual_out}×{actual_in}，应为 {expected_out}×{expected_in}",
            scope.name(name),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    #[test]
    fn forward_and_input_permutation() {
        let (outputs, inputs, rows) = (5, 7, 9);
        let weight = test_values(outputs * inputs, 1);
        let bias = test_values(outputs, 2);
        let x = test_values(rows * inputs, 3);
        let mut layer = Linear::new(weight.clone(), Some(bias.clone()), outputs, inputs).unwrap();
        let mut expected = vec![0.0; rows * outputs];
        for row in 0..rows {
            for output in 0..outputs {
                expected[row * outputs + output] = bias[output]
                    + (0..inputs)
                        .map(|input| weight[output * inputs + input] * x[row * inputs + input])
                        .sum::<f32>();
            }
        }
        assert_close(&layer.forward(&x), &expected, 1e-5);
        // 输入倒序后，倒序的输入得到同样的结果。
        let order: Vec<usize> = (0..inputs).rev().collect();
        layer.permute_inputs(&order).unwrap();
        let reversed: Vec<f32> = x
            .chunks_exact(inputs)
            .flat_map(|row| row.iter().rev().copied())
            .collect();
        assert_close(&layer.forward(&reversed), &expected, 1e-5);
        assert!(Linear::new(vec![0.0; 3], None, 2, 2).is_err());
    }

    #[test]
    fn quantized_linear_bf16_q8_q4_tracks_f32_reference() {
        let (outputs, inputs, rows) = (37, 64, 5);
        let weight = test_values(outputs * inputs, 11);
        let bias = test_values(outputs, 12);
        let x = test_values(rows * inputs, 13);
        let f32_layer = Linear::new(weight, Some(bias), outputs, inputs).unwrap();
        let reference = f32_layer.forward(&x);

        let bf16 = f32_layer.to_bf16();
        assert_close(&bf16.forward(&x), &reference, 0.05);

        let q8_32 = f32_layer.quantize_q8(32).unwrap();
        assert_close(&q8_32.forward(&x), &reference, 0.08);

        let q8_64 = f32_layer.quantize_q8(64).unwrap();
        assert_close(&q8_64.forward(&x), &reference, 0.08);

        let q4 = f32_layer.quantize_q4().unwrap();
        assert_close(&q4.forward(&x), &reference, 0.45);
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn quantized_linear_matches_cpu_on_gpu() {
        let Ok(device) = crate::device::Device::gpu() else {
            return;
        };
        let (outputs, inputs) = (37, 64);
        let weight = test_values(outputs * inputs, 21);
        let bias = test_values(outputs, 22);
        let base = Linear::new(weight, Some(bias), outputs, inputs).unwrap();
        let variants = [
            ("bf16_1tok", base.to_bf16(), 1usize),
            ("bf16_3tok", base.to_bf16(), 3usize),
            ("q8_32", base.quantize_q8(32).unwrap(), 3usize),
            ("q8_64", base.quantize_q8(64).unwrap(), 3usize),
            ("q4_1tok", base.quantize_q4().unwrap(), 1usize),
            ("q4_5tok", base.quantize_q4().unwrap(), 5usize),
        ];
        let tolerance = if device.bit_exact() { 0.0 } else { 1e-4 };
        for (name, layer, rows) in variants {
            let x = test_values(rows * inputs, 30 + rows as u32);
            let cpu = layer.forward(&x);
            let gpu_x = device.array(x).unwrap();
            let gpu = layer.run(&gpu_x).unwrap().into_vec().unwrap();
            assert_eq!(cpu.len(), gpu.len(), "{name}");
            for (i, (&c, &g)) in cpu.iter().zip(&gpu).enumerate() {
                if tolerance == 0.0 {
                    assert_eq!(c.to_bits(), g.to_bits(), "{name}[{i}]: cpu={c} gpu={g}");
                } else {
                    assert!((c - g).abs() <= tolerance, "{name}[{i}]: cpu={c} gpu={g}");
                }
            }
        }
    }
}
