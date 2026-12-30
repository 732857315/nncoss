//! 线性层：out (rows×outputs) = x (rows×inputs) · Wᵀ + b，W 为 PyTorch 的 `[outputs][inputs]`。
//!
//! 权重通过 [`WeightParam`] 统一承载 `F32`、`BF16`、`Q8`（块长 32/64）与 `Q4`（每 32 列一组）：
//! - `F32` 在 CPU 上走 BLIS 分块 `gemm`，在 GPU 上走 `NN_GEMM`；
//! - `BF16`／`Q8`／`Q4` 在 CPU／WASM 上走 `nncoss-core` 的 AVX2／WASM-SIMD128 量化核，
//!   在 GPU 上复用预编译 `BF16_MATVEC`／`GEMM64`/`GEMM32`／`GEMM_Q4`（与 CPU 逐位一致）。

use std::ops::Range;
#[cfg(nncoss_gpu)]
use std::sync::{Arc, OnceLock};

use nncoss_core::q4::{
    Activation as QuantActivation, Linear as QuantJob, linear_many, linear_rows_1tok,
};
use nncoss_core::{Bf16, Weight};

use crate::device::{Array, Param, WeightParam};
#[cfg(nncoss_gpu)]
use crate::device::{
    Context, DeviceArray, GpuMatvecRunner, GpuWeight, PendingGpu, build_matvec_runner, gpu_error,
    optional_on,
};
use crate::gemm::{
    Matrix, PackedBCache, PackedBJob, gemm_packed_b, gemm_packed_b_many, gemm_packed_b_serial,
};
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

#[cfg(nncoss_gpu)]
type ChunkedRunners = Vec<(usize, usize, Arc<GpuMatvecRunner>)>;

#[cfg(nncoss_gpu)]
#[derive(Default)]
struct HybridLinearState {
    full: OnceLock<(u64, Option<Arc<GpuMatvecRunner>>)>,
    full_chunks: OnceLock<(u64, ChunkedRunners)>,
    split: OnceLock<(u64, usize, Option<Arc<GpuMatvecRunner>>)>,
}

#[derive(Default)]
struct HybridLinearCache {
    #[cfg(nncoss_gpu)]
    state: OnceLock<Box<HybridLinearState>>,
}

#[cfg(nncoss_gpu)]
impl HybridLinearCache {
    fn state(&self) -> &HybridLinearState {
        self.state.get_or_init(Box::default)
    }
}

impl Clone for HybridLinearCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for HybridLinearCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HybridLinearCache")
    }
}

#[derive(Debug, Clone)]
pub struct Linear {
    weight: WeightParam,
    bias: Option<Param>,
    inputs: usize,
    outputs: usize,
    packed_b: PackedBCache,
    #[cfg_attr(not(nncoss_gpu), allow(dead_code))]
    hybrid: HybridLinearCache,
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
            packed_b: PackedBCache::default(),
            hybrid: HybridLinearCache::default(),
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
            packed_b: PackedBCache::default(),
            hybrid: HybridLinearCache::default(),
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

    pub fn is_host_released(&self) -> bool {
        self.weight.is_host_released()
    }

    /// 在第一批输入之前上传核心投影，保留主机副本供 CPU 会话复用。
    #[cfg(nncoss_gpu)]
    pub fn preload_gpu(&self, context: &Arc<Context>) -> Result<(), String> {
        if let Some(bias) = &self.bias {
            bias.on(context)?;
        }
        self.weight.on(context)?;
        Ok(())
    }

    /// 将权重（及可选偏置）上传至指定 GPU 并在支持全精度/量化路径时释放主机内存副本。
    #[cfg(nncoss_gpu)]
    pub fn offload_to_gpu(&mut self, context: &Arc<Context>) -> Result<bool, String> {
        if let Some(bias) = self.bias.as_ref() {
            let _ = bias.on(context)?;
        }
        self.weight.offload_to_gpu(context)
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
        self.packed_b = PackedBCache::default();
        self.hybrid = HybridLinearCache::default();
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
            Array::Host(x) => {
                if self.is_host_released() {
                    return Err("线性层权重已卸载至显存并释放主机副本，无法在主机上执行".into());
                }
                Ok(Array::Host(self.forward(x)))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => self.gpu(x).map(Array::Gpu),
        }
    }

    /// 融合两个共享同一输入 `x` 的线性层：量化权重走单次激活量化融合，F32 多行走共享 `A` 预打包 BLIS 融合。
    pub fn forward_pair(a: &Self, b: &Self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        debug_assert_eq!(a.inputs, b.inputs);
        let rows = x.len() / a.inputs;
        if rows == 0 {
            return (Vec::new(), Vec::new());
        }
        if let (Weight::F32(wa), Weight::F32(wb)) = (a.weight.weight(), b.weight.weight()) {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let pa = a.packed_b.get_or_pack(wa, a.inputs, a.outputs, true);
            let pb = b.packed_b.get_or_pack(wb, b.inputs, b.outputs, true);
            gemm_packed_b_many(
                rows,
                a.inputs,
                Matrix::rows(x, a.inputs),
                &mut [
                    PackedBJob {
                        packed_b: pa,
                        bias: a.bias.as_deref(),
                        c: &mut out_a,
                        ldc: a.outputs,
                    },
                    PackedBJob {
                        packed_b: pb,
                        bias: b.bias.as_deref(),
                        c: &mut out_b,
                        ldc: b.outputs,
                    },
                ],
            );
            return (out_a, out_b);
        }
        if can_fuse_host(&[a, b], rows) {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let mut activations: Vec<QuantActivation> =
                (0..rows).map(|_| QuantActivation::default()).collect();
            linear_many(
                x,
                &mut activations,
                &mut [
                    QuantJob {
                        weight: a.weight.weight(),
                        bias: a.bias.as_deref(),
                        output: &mut out_a,
                    },
                    QuantJob {
                        weight: b.weight.weight(),
                        bias: b.bias.as_deref(),
                        output: &mut out_b,
                    },
                ],
            );
            (out_a, out_b)
        } else {
            (a.forward(x), b.forward(x))
        }
    }

    /// 融合三个共享同一输入 `x` 的线性层：量化权重走单次激活量化融合，F32 多行走共享 `A` 预打包 BLIS 融合。
    pub fn forward_triple(
        a: &Self,
        b: &Self,
        c: &Self,
        x: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        debug_assert_eq!(a.inputs, b.inputs);
        debug_assert_eq!(a.inputs, c.inputs);
        let rows = x.len() / a.inputs;
        if rows == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        if let (Weight::F32(wa), Weight::F32(wb), Weight::F32(wc)) =
            (a.weight.weight(), b.weight.weight(), c.weight.weight())
        {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let mut out_c = vec![0.0_f32; rows * c.outputs];
            let pa = a.packed_b.get_or_pack(wa, a.inputs, a.outputs, true);
            let pb = b.packed_b.get_or_pack(wb, b.inputs, b.outputs, true);
            let pc = c.packed_b.get_or_pack(wc, c.inputs, c.outputs, true);
            gemm_packed_b_many(
                rows,
                a.inputs,
                Matrix::rows(x, a.inputs),
                &mut [
                    PackedBJob {
                        packed_b: pa,
                        bias: a.bias.as_deref(),
                        c: &mut out_a,
                        ldc: a.outputs,
                    },
                    PackedBJob {
                        packed_b: pb,
                        bias: b.bias.as_deref(),
                        c: &mut out_b,
                        ldc: b.outputs,
                    },
                    PackedBJob {
                        packed_b: pc,
                        bias: c.bias.as_deref(),
                        c: &mut out_c,
                        ldc: c.outputs,
                    },
                ],
            );
            return (out_a, out_b, out_c);
        }
        if can_fuse_host(&[a, b, c], rows) {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let mut out_c = vec![0.0_f32; rows * c.outputs];
            let mut activations: Vec<QuantActivation> =
                (0..rows).map(|_| QuantActivation::default()).collect();
            linear_many(
                x,
                &mut activations,
                &mut [
                    QuantJob {
                        weight: a.weight.weight(),
                        bias: a.bias.as_deref(),
                        output: &mut out_a,
                    },
                    QuantJob {
                        weight: b.weight.weight(),
                        bias: b.bias.as_deref(),
                        output: &mut out_b,
                    },
                    QuantJob {
                        weight: c.weight.weight(),
                        bias: c.bias.as_deref(),
                        output: &mut out_c,
                    },
                ],
            );
            (out_a, out_b, out_c)
        } else {
            (a.forward(x), b.forward(x), c.forward(x))
        }
    }

    /// 融合四个共享同一输入 `x` 的线性层：量化权重走单次激活量化融合，F32 多行走共享 `A` 预打包 BLIS 融合。
    pub fn forward_quad(
        a: &Self,
        b: &Self,
        c: &Self,
        d: &Self,
        x: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        debug_assert_eq!(a.inputs, b.inputs);
        debug_assert_eq!(a.inputs, c.inputs);
        debug_assert_eq!(a.inputs, d.inputs);
        let rows = x.len() / a.inputs;
        if rows == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        if let (Weight::F32(wa), Weight::F32(wb), Weight::F32(wc), Weight::F32(wd)) = (
            a.weight.weight(),
            b.weight.weight(),
            c.weight.weight(),
            d.weight.weight(),
        ) {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let mut out_c = vec![0.0_f32; rows * c.outputs];
            let mut out_d = vec![0.0_f32; rows * d.outputs];
            let pa = a.packed_b.get_or_pack(wa, a.inputs, a.outputs, true);
            let pb = b.packed_b.get_or_pack(wb, b.inputs, b.outputs, true);
            let pc = c.packed_b.get_or_pack(wc, c.inputs, c.outputs, true);
            let pd = d.packed_b.get_or_pack(wd, d.inputs, d.outputs, true);
            gemm_packed_b_many(
                rows,
                a.inputs,
                Matrix::rows(x, a.inputs),
                &mut [
                    PackedBJob {
                        packed_b: pa,
                        bias: a.bias.as_deref(),
                        c: &mut out_a,
                        ldc: a.outputs,
                    },
                    PackedBJob {
                        packed_b: pb,
                        bias: b.bias.as_deref(),
                        c: &mut out_b,
                        ldc: b.outputs,
                    },
                    PackedBJob {
                        packed_b: pc,
                        bias: c.bias.as_deref(),
                        c: &mut out_c,
                        ldc: c.outputs,
                    },
                    PackedBJob {
                        packed_b: pd,
                        bias: d.bias.as_deref(),
                        c: &mut out_d,
                        ldc: d.outputs,
                    },
                ],
            );
            return (out_a, out_b, out_c, out_d);
        }
        if can_fuse_host(&[a, b, c, d], rows) {
            let mut out_a = vec![0.0_f32; rows * a.outputs];
            let mut out_b = vec![0.0_f32; rows * b.outputs];
            let mut out_c = vec![0.0_f32; rows * c.outputs];
            let mut out_d = vec![0.0_f32; rows * d.outputs];
            let mut activations: Vec<QuantActivation> =
                (0..rows).map(|_| QuantActivation::default()).collect();
            linear_many(
                x,
                &mut activations,
                &mut [
                    QuantJob {
                        weight: a.weight.weight(),
                        bias: a.bias.as_deref(),
                        output: &mut out_a,
                    },
                    QuantJob {
                        weight: b.weight.weight(),
                        bias: b.bias.as_deref(),
                        output: &mut out_b,
                    },
                    QuantJob {
                        weight: c.weight.weight(),
                        bias: c.bias.as_deref(),
                        output: &mut out_c,
                    },
                    QuantJob {
                        weight: d.weight.weight(),
                        bias: d.bias.as_deref(),
                        output: &mut out_d,
                    },
                ],
            );
            (out_a, out_b, out_c, out_d)
        } else {
            (a.forward(x), b.forward(x), c.forward(x), d.forward(x))
        }
    }

    /// 设备无关的两路融合投影（主机端走 [`forward_pair`](Self::forward_pair)，GPU 端按设备执行）。
    pub fn run_pair(a: &Self, b: &Self, x: &Array) -> Result<(Array, Array), String> {
        match x {
            Array::Host(x) => {
                let (ya, yb) = Self::forward_pair(a, b, x);
                Ok((Array::Host(ya), Array::Host(yb)))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let input = nncoss_gpu::nn::ProjectionInput::new(x);
                let group = &[a, b];
                Ok((
                    Array::Gpu(a.gpu_mixed(&input, group)?),
                    Array::Gpu(b.gpu_mixed(&input, group)?),
                ))
            }
        }
    }

    /// 设备无关的三路融合投影（主机端走 [`forward_triple`](Self::forward_triple)，GPU 端按设备执行）。
    pub fn run_triple(
        a: &Self,
        b: &Self,
        c: &Self,
        x: &Array,
    ) -> Result<(Array, Array, Array), String> {
        match x {
            Array::Host(x) => {
                let (ya, yb, yc) = Self::forward_triple(a, b, c, x);
                Ok((Array::Host(ya), Array::Host(yb), Array::Host(yc)))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let input = nncoss_gpu::nn::ProjectionInput::new(x);
                let group = &[a, b, c];
                Ok((
                    Array::Gpu(a.gpu_mixed(&input, group)?),
                    Array::Gpu(b.gpu_mixed(&input, group)?),
                    Array::Gpu(c.gpu_mixed(&input, group)?),
                ))
            }
        }
    }

    /// 设备无关的四路融合投影（主机端走 [`forward_quad`](Self::forward_quad)，GPU 端按设备执行）。
    pub fn run_quad(
        a: &Self,
        b: &Self,
        c: &Self,
        d: &Self,
        x: &Array,
    ) -> Result<(Array, Array, Array, Array), String> {
        match x {
            Array::Host(x) => {
                let (ya, yb, yc, yd) = Self::forward_quad(a, b, c, d, x);
                Ok((
                    Array::Host(ya),
                    Array::Host(yb),
                    Array::Host(yc),
                    Array::Host(yd),
                ))
            }
            #[cfg(nncoss_gpu)]
            Array::Gpu(x) => {
                let input = nncoss_gpu::nn::ProjectionInput::new(x);
                let group = &[a, b, c, d];
                Ok((
                    Array::Gpu(a.gpu_mixed(&input, group)?),
                    Array::Gpu(b.gpu_mixed(&input, group)?),
                    Array::Gpu(c.gpu_mixed(&input, group)?),
                    Array::Gpu(d.gpu_mixed(&input, group)?),
                ))
            }
        }
    }

    /// 单 token CPU 行区间并行投影：计算 `rows` 对应输出写入 `out[..rows.len()]`，与 [`forward`](Self::forward) 逐位一致。
    pub fn forward_rows_cpu(&self, x: &[f32], rows: Range<usize>, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.inputs);
        linear_rows_1tok(self.weight.weight(), x, rows, self.bias.as_deref(), out);
    }

    /// 懒构造并缓存整矩阵预录制异步 GPU 运行器（零逐 token 分配），用于 CPU+GPU 协同异步重叠。
    #[cfg(nncoss_gpu)]
    pub fn full_gpu_runner(
        &self,
        gpu: &Arc<Context>,
    ) -> Result<Option<&Arc<GpuMatvecRunner>>, String> {
        let state = self.hybrid.state();
        let key = gpu.id();
        if let Some((cached, runner)) = state.full.get() {
            if *cached == key {
                return Ok(runner.as_ref());
            }
            return Ok(None);
        }
        let runner = build_matvec_runner(
            self.weight.weight(),
            0..self.outputs,
            self.inputs,
            self.bias.as_deref(),
            gpu,
        )?;
        let _ = state.full.set((key, runner));
        Ok(state
            .full
            .get()
            .and_then(|(k, r)| (*k == key).then_some(r.as_ref()))
            .flatten())
    }

    /// 非阻塞提交单 token 整矩阵 GPU 投影，返回 RAII [`PendingGpu`] 句柄（维度不支持时返回 `Ok(None)`）。
    #[cfg(nncoss_gpu)]
    pub fn launch_gpu_async(
        &self,
        x: &[f32],
        gpu: &Arc<Context>,
    ) -> Result<Option<PendingGpu<'_>>, String> {
        let Some(runner) = self.full_gpu_runner(gpu)? else {
            return Ok(None);
        };
        runner.launch_async(x).map(Some).map_err(gpu_error)
    }

    /// 懒构造并缓存按行切分的 GPU 运行器，返回 `(gpu_rows, runner)`（`gpu_rows` 对齐 64 行）。
    #[cfg(nncoss_gpu)]
    pub fn split_gpu_runner(
        &self,
        gpu: &Arc<Context>,
        default_gpu_fraction: f32,
    ) -> Result<Option<(usize, &Arc<GpuMatvecRunner>)>, String> {
        let state = self.hybrid.state();
        let key = gpu.id();
        if let Some((cached, split, runner)) = state.split.get() {
            if *cached == key {
                return Ok(runner.as_ref().map(|r| (*split, r)));
            }
            return Ok(None);
        }
        let frac = hybrid_split_fraction(default_gpu_fraction);
        let split = if frac <= 0.0 || self.outputs < 128 {
            0
        } else {
            let raw = ((self.outputs as f32 * frac).round() as usize) & !63usize;
            raw.clamp(64, self.outputs.saturating_sub(64) & !63usize)
        };
        let runner = if split >= 64 && split < self.outputs {
            build_matvec_runner(
                self.weight.weight(),
                0..split,
                self.inputs,
                self.bias.as_deref(),
                gpu,
            )?
        } else {
            None
        };
        let _ = state.split.set((key, split, runner));
        Ok(state
            .split
            .get()
            .and_then(|(k, s, r)| (*k == key).then_some(r.as_ref().map(|r| (*s, r))))
            .flatten())
    }

    /// 单 token CPU + GPU 按行切分并行投影：`[0..split]` 在 GPU 异步计算的同时，`[split..outputs]` 在多核 CPU 并行计算。
    #[cfg(nncoss_gpu)]
    pub fn forward_hybrid_split(
        &self,
        x: &[f32],
        gpu: &Arc<Context>,
        default_gpu_fraction: f32,
    ) -> Result<Vec<f32>, String> {
        if x.len() != self.inputs {
            return Ok(self.forward(x));
        }
        let Some((split, runner)) = self.split_gpu_runner(gpu, default_gpu_fraction)? else {
            return Ok(self.forward(x));
        };
        let pending = runner.launch_async(x).map_err(gpu_error)?;
        let mut out = vec![0.0_f32; self.outputs];
        self.forward_rows_cpu(x, split..self.outputs, &mut out[split..]);
        pending.collect(&mut out[..split]).map_err(gpu_error)?;
        Ok(out)
    }

    /// 供 `--gpu` 模式单 token 主机向量直接执行：若权重可放入预录制 GPU 运行器（超大词表自动两段切分
    /// 以避开 Metal 单缓冲上限），则 100% 在 GPU 执行并返回主机结果，免去中间 GPU 往返。
    #[cfg(nncoss_gpu)]
    pub fn forward_on_gpu_from_host(
        &self,
        x_host: &[f32],
        context: &Arc<Context>,
    ) -> Result<Vec<f32>, String> {
        debug_assert_eq!(x_host.len(), self.inputs);
        if let Some(runner) = self.full_gpu_runner(context)? {
            let mut out = vec![0.0_f32; self.outputs];
            runner
                .launch_async(x_host)
                .map_err(gpu_error)?
                .collect(&mut out)
                .map_err(gpu_error)?;
            return Ok(out);
        }
        // 超大词表（如 248,320×2048，单块 > 512 MiB 超过部分驱动单缓冲上限）：按行切成两段全部在 GPU 执行。
        let key = context.id();
        let chunks = self.hybrid.state().full_chunks.get_or_init(|| {
            if self.outputs >= 131_072 && self.inputs <= 6144 {
                let mid = (self.outputs / 2) & !63usize;
                let first = build_matvec_runner(
                    self.weight.weight(),
                    0..mid,
                    self.inputs,
                    self.bias.as_deref(),
                    context,
                )
                .ok()
                .flatten();
                let second = build_matvec_runner(
                    self.weight.weight(),
                    mid..self.outputs,
                    self.inputs,
                    self.bias.as_deref(),
                    context,
                )
                .ok()
                .flatten();
                if let (Some(a), Some(b)) = (first, second) {
                    return (key, vec![(0, mid, a), (mid, self.outputs, b)]);
                }
            }
            (key, Vec::new())
        });
        if chunks.0 == key && !chunks.1.is_empty() {
            let mut out = vec![0.0_f32; self.outputs];
            for (start, end, runner) in &chunks.1 {
                runner
                    .launch_async(x_host)
                    .map_err(gpu_error)?
                    .collect(&mut out[*start..*end])
                    .map_err(gpu_error)?;
            }
            return Ok(out);
        }
        match self.weight.on(context)? {
            GpuWeight::Q8Matvec(runner) => {
                let mut out = vec![0.0_f32; self.outputs];
                runner
                    .launch_async(x_host)
                    .map_err(gpu_error)?
                    .collect(&mut out)
                    .map_err(gpu_error)?;
                if let Some(bias) = self.bias.as_deref() {
                    for (v, &b) in out.iter_mut().zip(bias) {
                        *v += b;
                    }
                }
                Ok(out)
            }
            GpuWeight::HostFallback => Ok(self.forward(x_host)),
            _ => {
                let x_gpu = context.upload(x_host).map_err(gpu_error)?;
                self.gpu(&x_gpu)?.download().map_err(gpu_error)
            }
        }
    }

    /// A mixed-weight one-token CPU job uses the sixteen-accumulator dot
    /// product even for its f32 projections. Homogeneous f32 and batched
    /// projections use the original segmented GEMM on both devices.
    #[cfg(nncoss_gpu)]
    pub(crate) fn gpu_mixed(
        &self,
        input: &nncoss_gpu::nn::ProjectionInput<'_>,
        group: &[&Linear],
    ) -> Result<DeviceArray, String> {
        let x = input.values();
        if x.len() != self.inputs
            || !matches!(self.weight(), Weight::F32(_))
            || !group.iter().any(|l| !matches!(l.weight(), Weight::F32(_)))
            || !can_fuse_host(group, 1)
        {
            return self.gpu_projection(input);
        }
        let context = x.context();
        let GpuWeight::F32(w) = self.weight.on(context)? else {
            return Err("F32 组合投影权重格式错误".into());
        };
        let bias = optional_on(self.bias.as_ref(), context)?;
        context
            .compute(
                nncoss_gpu::LINEAR_F32_FOLD,
                &[x, &w, bias.as_ref().unwrap_or(x)],
                self.outputs,
                &[
                    self.inputs as u32,
                    self.outputs as u32,
                    u32::from(bias.is_some()),
                ],
                [self.outputs.div_ceil(4) as u32, 1, 1],
            )
            .map_err(gpu_error)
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
                    .quant_projection(input, &weight, bias.as_ref())
                    .map_err(gpu_error)?
                {
                    return Ok(output);
                }
                if self.is_host_released() {
                    return Err("GPU 不支持该投影形状且主机副本已释放".into());
                }
                // 超出预编译量化核范围时回退 CPU 逐位核，并放回同一显存上下文。
                crate::device::allow_host_fallback("Linear")?;
                let host = x.download().map_err(gpu_error)?;
                let output = self.forward(&host);
                context.upload(&output).map_err(gpu_error)
            }
            GpuWeight::Q8Matvec(runner) => {
                crate::device::allow_host_fallback("Linear")?;
                let host = x.download().map_err(gpu_error)?;
                let output = if rows == 1 {
                    let mut out = vec![0.0_f32; self.outputs];
                    runner
                        .launch_async(&host)
                        .map_err(gpu_error)?
                        .collect(&mut out)
                        .map_err(gpu_error)?;
                    if let Some(b) = self.bias.as_deref() {
                        for (v, &bv) in out.iter_mut().zip(b) {
                            *v += bv;
                        }
                    }
                    out
                } else {
                    self.forward(&host)
                };
                context.upload(&output).map_err(gpu_error)
            }
            GpuWeight::HostFallback => {
                // 小权重或超宽原生 GGUF 投影直接走 CPU 块量化核并放回显存上下文。
                crate::device::allow_host_fallback("Linear")?;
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
                let packed = self
                    .packed_b
                    .get_or_pack(values, self.inputs, self.outputs, true);
                let multiply = if serial {
                    gemm_packed_b_serial
                } else {
                    gemm_packed_b
                };
                multiply(
                    rows,
                    Matrix::rows(x, self.inputs),
                    packed,
                    self.bias.as_deref(),
                    out,
                    self.outputs,
                    false,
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

#[cfg(nncoss_gpu)]
fn hybrid_split_fraction(default_fraction: f32) -> f32 {
    static OVERRIDE: OnceLock<Option<f32>> = OnceLock::new();
    let parsed = *OVERRIDE.get_or_init(|| {
        std::env::var("NNCOSS_HYBRID_SPLIT")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.95))
    });
    parsed.unwrap_or(default_fraction)
}

fn can_fuse_host(layers: &[&Linear], rows: usize) -> bool {
    let Some(first) = layers.first() else {
        return false;
    };
    let inputs = first.inputs;
    let mut q8_block: Option<usize> = None;
    for layer in layers {
        if layer.inputs != inputs {
            return false;
        }
        match layer.weight.weight() {
            // 多 token prefill 时 F32 仍走 BLIS GEMM 更快；单 token decode 可直接融合。
            Weight::F32(_) if rows > 1 => return false,
            Weight::Q8(m) => {
                if let Some(prev) = q8_block
                    && prev != m.block()
                {
                    return false;
                }
                q8_block = Some(m.block());
            }
            _ => {}
        }
    }
    true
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

        // 融合两路 / 三路投影应与独立调用逐位一致
        let (pa, pb) = Linear::forward_pair(&q4, &bf16, &x);
        assert_eq!(pa, q4.forward(&x));
        assert_eq!(pb, bf16.forward(&x));
        let (ta, tb, tc) = Linear::forward_triple(&q4, &q8_32, &bf16, &x);
        assert_eq!(ta, q4.forward(&x));
        assert_eq!(tb, q8_32.forward(&x));
        assert_eq!(tc, bf16.forward(&x));
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn mixed_f32_single_step_matches_cpu_fold() {
        let Ok(device) = crate::device::Device::gpu() else {
            return;
        };
        let ctx = device.gpu_context().unwrap();
        let inputs = 2048;
        let rows = 33;
        let gate = Linear::new(
            test_values(inputs * rows, 9),
            Some(test_values(rows, 4)),
            rows,
            inputs,
        )
        .unwrap();
        let quant = Linear::new(test_values(inputs * 16, 3), None, 16, inputs)
            .unwrap()
            .quantize_q4()
            .unwrap();
        for tokens in [1, 3] {
            let x = test_values(tokens * inputs, 77);
            let expected = Linear::forward_pair(&gate, &quant, &x).0;
            let actual = Linear::run_pair(&gate, &quant, &device.array(x).unwrap())
                .unwrap()
                .0
                .into_vec()
                .unwrap();
            if ctx.gpu().bit_exact() {
                assert_eq!(actual, expected);
            }
        }
        assert_eq!(ctx.completed_kernels().get("linear_f32_fold"), Some(&1));
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn quantized_linear_matches_cpu_on_gpu() {
        use crate::device::Device;
        use crate::layers::gpu_tests::open_gpu;

        let Some((device, exact)) = open_gpu(Device::gpu()) else {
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
        assert!(exact || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
        let tolerance = if exact { 0.0 } else { 1e-4 };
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

        // CPU + GPU 协同按行切分（Q4 / Q8(32) / Q8(64)）应与 CPU 逐位一致。
        let Some((hybrid, hybrid_exact)) = open_gpu(Device::hybrid()) else {
            return;
        };
        assert!(hybrid_exact || std::env::var_os("NNCOSS_GPU_REQUIRED").is_none());
        let gpu_ctx = hybrid.hybrid_gpu().unwrap();
        let (h_out, h_in) = (195, 128);
        let hw = test_values(h_out * h_in, 41);
        let hb = test_values(h_out, 42);
        let hx = test_values(h_in, 43);
        let h_base = Linear::new(hw, Some(hb), h_out, h_in).unwrap();
        for (name, layer) in [
            ("hybrid_q4", h_base.quantize_q4().unwrap()),
            ("hybrid_q8_32", h_base.quantize_q8(32).unwrap()),
            ("hybrid_q8_64", h_base.quantize_q8(64).unwrap()),
        ] {
            let cpu = layer.forward(&hx);
            if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some() {
                let (rows, _) = layer.split_gpu_runner(gpu_ctx, 0.50).unwrap().unwrap();
                assert!(rows > 0 && rows < h_out, "{name}");
            }
            let hyb = layer.forward_hybrid_split(&hx, gpu_ctx, 0.50).unwrap();
            assert_eq!(cpu.len(), hyb.len(), "{name}");
            for (i, (&c, &g)) in cpu.iter().zip(&hyb).enumerate() {
                if tolerance == 0.0 {
                    assert_eq!(c.to_bits(), g.to_bits(), "{name}[{i}]: cpu={c} hyb={g}");
                } else {
                    assert!((c - g).abs() <= tolerance, "{name}[{i}]: cpu={c} hyb={g}");
                }
            }
        }
    }
}
