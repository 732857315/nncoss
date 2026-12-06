//! 线性层：out (rows×outputs) = x (rows×inputs) · Wᵀ + b，W 为 PyTorch 的 `[outputs][inputs]`。

use crate::device::{Array, Param};
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error, optional_on};
use crate::gemm::{Matrix, gemm, gemm_serial};
use crate::weights::Scope;

#[derive(Debug, Clone)]
pub struct Linear {
    weight: Param,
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
        if weight.len() != outputs * inputs || inputs == 0 || outputs == 0 {
            return Err(format!(
                "线性层的权重有 {} 个值，与 {outputs}×{inputs} 不符",
                weight.len()
            ));
        }
        if bias.as_ref().is_some_and(|bias| bias.len() != outputs) {
            return Err("线性层的偏置长度与输出个数不符".into());
        }
        Ok(Self {
            weight: weight.into(),
            bias: bias.map(Param::from),
            inputs,
            outputs,
        })
    }

    /// 读 `{name}.weight`（`[outputs][inputs]`，或 1×1 卷积的 `[outputs][inputs][1]`）与可选的
    /// `{name}.bias`。
    pub fn load(scope: &Scope, name: &str) -> Result<Self, String> {
        let weight = scope.load(&format!("{name}.weight"))?;
        let shape: Vec<usize> = weight.shape.clone();
        let (outputs, inputs) = match shape.as_slice() {
            [outputs, inputs] | [outputs, inputs, 1] | [outputs, inputs, 1, 1] => {
                (*outputs, *inputs)
            }
            _ => {
                return Err(format!(
                    "{} 的形状 {shape:?} 不是线性层",
                    scope.name(&format!("{name}.weight"))
                ));
            }
        };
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
        if (layer.outputs, layer.inputs) != (outputs, inputs) {
            return Err(format!(
                "{} 的形状为 {}×{}，应为 {outputs}×{inputs}",
                scope.name(name),
                layer.outputs,
                layer.inputs
            ));
        }
        Ok(layer)
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    pub fn weight(&self) -> &[f32] {
        &self.weight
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
        let mut weight = vec![0.0; self.weight.len()];
        for (target, source) in weight
            .chunks_exact_mut(self.inputs)
            .zip(self.weight.chunks_exact(self.inputs))
        {
            for (target, index) in target.iter_mut().zip(order) {
                *target = source[*index];
            }
        }
        self.weight = weight.into();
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
        context
            .gemm(
                x,
                nncoss_gpu::nn::Input::Rows { offset: 0 },
                &self.weight.on(context)?,
                optional_on(self.bias.as_ref(), context)?.as_ref(),
                (rows, self.outputs, self.inputs),
            )
            .map_err(gpu_error)
    }

    /// 同 [`forward`](Self::forward)，写入 `out`（rows×outputs）。
    pub fn forward_into(&self, x: &[f32], out: &mut [f32], serial: bool) {
        let rows = x.len() / self.inputs;
        let out = &mut out[..rows * self.outputs];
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
            Matrix::transposed(&self.weight, self.inputs),
            out,
            self.outputs,
            self.bias.is_some(),
        );
    }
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
}
