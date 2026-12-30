//! 前馈网络：门控（act(gate(x)) ⊙ up(x) → down，Llama 的 SwiGLU 等）或两层（fc1 → act → fc2）。

use nncoss_core::pool::parallel_chunks_mut;

use super::activation::Activation;
use super::linear::{Linear, LinearPrecision};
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
        Self::new_gated(scope, gate, up, down, activation)
    }

    /// 以紧凑 BF16 权重直读门控 MLP（`gate_proj` / `up_proj` / `down_proj`）。
    pub fn load_bf16(scope: &Scope, activation: Activation) -> Result<Self, String> {
        Self::load_as(scope, activation, LinearPrecision::Bf16)
    }

    /// 按指定精度加载 MLP（`F32` / `Bf16` / `Q8` / `Q4`）。
    pub fn load_as(
        scope: &Scope,
        activation: Activation,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        if scope.contains("gate_proj.weight") {
            let gate = Linear::load_as(scope, "gate_proj", precision)?;
            let up = Linear::load_as(scope, "up_proj", precision)?;
            let down = Linear::load_as(scope, "down_proj", precision)?;
            Self::new_gated(scope, gate, up, down, activation)
        } else {
            let first = Linear::load_as(scope, "fc1", precision)?;
            let second = Linear::load_as(scope, "fc2", precision)?;
            if second.inputs() != first.outputs() {
                return Err(format!("{}：MLP 的形状不一致", scope.prefix()));
            }
            Ok(Self::Plain {
                first,
                second,
                activation,
            })
        }
    }

    fn new_gated(
        scope: &Scope,
        gate: Linear,
        up: Linear,
        down: Linear,
        activation: Activation,
    ) -> Result<Self, String> {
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
                let (mut gated, up) = Linear::forward_pair(gate, up, x);
                const BLOCK: usize = 4096;
                parallel_chunks_mut(&mut gated, BLOCK, BLOCK, &|idx, dst| {
                    let start = idx * BLOCK;
                    let len = dst.len();
                    let up_slice = &up[start..start + len];
                    if *activation == Activation::Silu {
                        crate::math::swiglu_in_place(dst, up_slice);
                    } else {
                        activation.apply(dst);
                        for (g, &u) in dst.iter_mut().zip(up_slice) {
                            *g *= u;
                        }
                    }
                });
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

    /// 预先上传前馈投影，保留主机权重供 CPU 与混合会话复用。
    #[cfg(nncoss_gpu)]
    pub fn preload_gpu(&self, ctx: &std::sync::Arc<nncoss_gpu::nn::Context>) -> Result<(), String> {
        match self {
            Self::Gated { gate, up, down, .. } => {
                gate.preload_gpu(ctx)?;
                up.preload_gpu(ctx)?;
                down.preload_gpu(ctx)
            }
            Self::Plain { first, second, .. } => {
                first.preload_gpu(ctx)?;
                second.preload_gpu(ctx)
            }
        }
    }

    /// 将前馈层内全部线性权重上传至指定 GPU 并释放主机内存副本。
    #[cfg(nncoss_gpu)]
    pub fn offload_to_gpu(
        &mut self,
        context: &std::sync::Arc<crate::device::Context>,
    ) -> Result<bool, String> {
        match self {
            Self::Gated { gate, up, down, .. } => {
                let a = gate.offload_to_gpu(context)?;
                let b = up.offload_to_gpu(context)?;
                let c = down.offload_to_gpu(context)?;
                Ok(a && b && c)
            }
            Self::Plain { first, second, .. } => {
                let a = first.offload_to_gpu(context)?;
                let b = second.offload_to_gpu(context)?;
                Ok(a && b)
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
        self.gpu_projection(&nncoss_gpu::nn::ProjectionInput::new(x))
    }

    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu_projection(
        &self,
        input: &nncoss_gpu::nn::ProjectionInput<'_>,
    ) -> Result<DeviceArray, String> {
        let x = input.values();
        let context = x.context();
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => {
                let (gate, up) = (gate.gpu_projection(input)?, up.gpu_projection(input)?);
                let gated = context
                    .gated(&gate, &up, activation.kernel())
                    .map_err(gpu_error)?;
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
