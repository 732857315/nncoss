//! 前馈网络：门控（act(gate(x)) ⊙ up(x) → down，Llama 的 SwiGLU 等）或两层（fc1 → act → fc2）。

use rayon::prelude::*;

use super::activation::Activation;
use super::linear::Linear;
use crate::device::Array;
#[cfg(nncoss_gpu)]
use crate::device::{DeviceArray, gpu_error};
use crate::weights::Scope;

#[derive(Debug, Clone)]
pub enum Mlp {
    Gated {
        gate: Linear,
        up: Linear,
        down: Linear,
        activation: Activation,
    },
    Plain {
        first: Linear,
        second: Linear,
        activation: Activation,
    },
}

impl Mlp {
    /// 有 `gate_proj` 时为门控（gate_proj、up_proj、down_proj），否则为两层（fc1、fc2）。
    pub fn load(scope: &Scope, activation: Activation) -> Result<Self, String> {
        if scope.contains("gate_proj.weight") {
            Self::load_gated(scope, "gate_proj", "up_proj", "down_proj", activation)
        } else {
            Self::load_plain(scope, "fc1", "fc2", activation)
        }
    }

    pub fn load_gated(
        scope: &Scope,
        gate: &str,
        up: &str,
        down: &str,
        activation: Activation,
    ) -> Result<Self, String> {
        let gate = Linear::load(scope, gate)?;
        let up = Linear::load(scope, up)?;
        let down = Linear::load(scope, down)?;
        if gate.outputs() != up.outputs()
            || gate.inputs() != up.inputs()
            || down.inputs() != up.outputs()
        {
            return Err(format!("{}：门控 MLP 的形状不一致", scope.prefix()));
        }
        Ok(Self::Gated {
            gate,
            up,
            down,
            activation,
        })
    }

    pub fn load_plain(
        scope: &Scope,
        first: &str,
        second: &str,
        activation: Activation,
    ) -> Result<Self, String> {
        let first = Linear::load(scope, first)?;
        let second = Linear::load(scope, second)?;
        if second.inputs() != first.outputs() {
            return Err(format!("{}：MLP 的形状不一致", scope.prefix()));
        }
        Ok(Self::Plain {
            first,
            second,
            activation,
        })
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let mut gated = gate.forward(x);
                let up = up.forward(x);
                gated
                    .par_iter_mut()
                    .zip(up.par_iter())
                    .for_each(|(gate, up)| *gate = activation.apply_one(*gate) * up);
                down.forward(&gated)
            }
            Self::Plain {
                first,
                second,
                activation,
            } => {
                let mut hidden = first.forward(x);
                activation.apply(&mut hidden);
                second.forward(&hidden)
            }
        }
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
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let (gate, up) = (gate.gpu(x)?, up.gpu(x)?);
                let gated = match activation.kernel() {
                    Some(kernel) => context.gated(&gate, &up, kernel).map_err(gpu_error)?,
                    // 恒等的门控（只剩乘法）没有内核：在 CPU 上算。
                    None => {
                        let gate = gate.download().map_err(gpu_error)?;
                        let up = up.download().map_err(gpu_error)?;
                        let product: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * u).collect();
                        context.upload(&product).map_err(gpu_error)?
                    }
                };
                down.gpu(&gated)
            }
            Self::Plain {
                first,
                second,
                activation,
            } => second.gpu(&activation.gpu(&first.gpu(x)?)?),
        }
    }
}
