//! Hyper-Connections（多流门控残差连接，对应 Qwen4 `Qwen4MoeTextGatedResidual`）。
//!
//! 将隐藏状态扩展为 `hc_count` 条并行残差流 `[T][hc_count * hidden_size]`：
//! 1. 每条流独立做零中心分组 RMSNorm；
//! 2. 经低秩瓶颈 `down(silu(· / hc_count)) -> up(sigmoid)` 生成逐流混合权重并按流平均得到子层输入 `[T][hidden_size]`；
//! 3. 子层完成后按 `2 * sigmoid(block_inject(normed) / hc_count)` 将子层输出注回每条流。

use nncoss_core::pool::parallel_chunks_mut;

use super::{GroupedRmsNorm, Linear, LinearPrecision};
use crate::device::Array;
use crate::math::{sigmoid, silu};
use crate::weights::Scope;

/// 多流门控残差混合器。`block_inject_weight` 为 `None` 时只做最终多流汇聚（`use_combine = false`）。
#[derive(Debug, Clone)]
pub struct HyperConnection {
    hc_count: usize,
    hidden_size: usize,
    hc_norm: GroupedRmsNorm,
    input_mix_weight_down: Linear,
    input_mix_weight_up: Linear,
    block_inject_weight: Option<Linear>,
}

impl HyperConnection {
    /// 预先上传低秩混合投影与可选的残差注回投影。
    #[cfg(nncoss_gpu)]
    pub fn preload_gpu(&self, ctx: &std::sync::Arc<nncoss_gpu::nn::Context>) -> Result<(), String> {
        self.input_mix_weight_down.preload_gpu(ctx)?;
        self.input_mix_weight_up.preload_gpu(ctx)?;
        if let Some(inject) = &self.block_inject_weight {
            inject.preload_gpu(ctx)?;
        }
        Ok(())
    }

    pub fn new(
        hc_count: usize,
        hidden_size: usize,
        hc_norm: GroupedRmsNorm,
        input_mix_weight_down: Linear,
        input_mix_weight_up: Linear,
        block_inject_weight: Option<Linear>,
    ) -> Result<Self, String> {
        let hc_hidden = hc_count * hidden_size;
        if hc_count == 0 || hidden_size == 0 {
            return Err("HyperConnection 的流数与隐藏维必须大于 0".into());
        }
        if hc_norm.width() != hc_hidden || hc_norm.group_size() != hidden_size {
            return Err("HyperConnection 的 hc_norm 尺寸与 hc_count × hidden_size 不符".into());
        }
        if input_mix_weight_down.inputs() != hc_hidden
            || input_mix_weight_up.inputs() != input_mix_weight_down.outputs()
            || input_mix_weight_up.outputs() != hc_hidden
        {
            return Err("HyperConnection 的低秩混合投影尺寸不符".into());
        }
        if let Some(ref inject) = block_inject_weight
            && (inject.inputs() != hc_hidden || inject.outputs() != hc_count)
        {
            return Err("HyperConnection 的 block_inject_weight 尺寸不符".into());
        }
        Ok(Self {
            hc_count,
            hidden_size,
            hc_norm,
            input_mix_weight_down,
            input_mix_weight_up,
            block_inject_weight,
        })
    }

    /// 从 `{name}.{hc_norm,input_mix_weight_down,input_mix_weight_up[,block_inject_weight]}` 加载。
    pub fn load(
        scope: &Scope,
        name: &str,
        hc_count: usize,
        hidden_size: usize,
        eps: f32,
        use_combine: bool,
    ) -> Result<Self, String> {
        Self::load_as(
            scope,
            name,
            hc_count,
            hidden_size,
            eps,
            use_combine,
            LinearPrecision::F32,
        )
    }

    /// 按指定线性层精度加载 HyperConnection。
    pub fn load_as(
        scope: &Scope,
        name: &str,
        hc_count: usize,
        hidden_size: usize,
        eps: f32,
        use_combine: bool,
        precision: LinearPrecision,
    ) -> Result<Self, String> {
        let sub = scope.scope(name);
        let hc_hidden = hc_count * hidden_size;
        let hc_norm = GroupedRmsNorm::load_zero_centered(&sub, "hc_norm", hidden_size, eps)?;
        let down = Linear::load_as(&sub, "input_mix_weight_down", precision)?;
        let up = Linear::load_as_checked(
            &sub,
            "input_mix_weight_up",
            hc_hidden,
            down.outputs(),
            precision,
        )?;
        let inject = if use_combine {
            Some(Linear::load_checked(
                &sub,
                "block_inject_weight",
                hc_count,
                hc_hidden,
            )?)
        } else {
            None
        };
        Self::new(hc_count, hidden_size, hc_norm, down, up, inject)
    }

    #[cfg(nncoss_gpu)]
    fn dispatch(
        kernel: nncoss_gpu::Kernel,
        inputs: &[&Array],
        len: usize,
        h: usize,
        hc: usize,
    ) -> Result<Array, String> {
        let arrays = inputs
            .iter()
            .map(|a| match a {
                Array::Gpu(x) => Ok(x),
                _ => Err("HyperConnection 需要同一设备上的输入".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let groups = len.div_ceil(128);
        let params = [len as u32, h as u32, hc as u32, (1.0 / hc as f32).to_bits()];
        arrays[0]
            .context()
            .compute(
                kernel,
                &arrays,
                len,
                &params,
                [groups.min(65535) as u32, groups.div_ceil(65535) as u32, 1],
            )
            .map(Array::Gpu)
            .map_err(crate::device::gpu_error)
    }

    #[cfg(nncoss_gpu)]
    pub fn expand_device(input: &Array, hc: usize, h: usize) -> Result<Array, String> {
        if h == 0 || hc == 0 || !input.len().is_multiple_of(h) {
            return Err("无效的残差流形状".into());
        }
        let n = input.len().checked_mul(hc).ok_or("残差流长度溢出")?;
        Self::dispatch(nncoss_gpu::HC_EXPAND, &[input], n, h, hc)
    }

    /// Keep the projection and its raw injection logits on the device.
    #[cfg(nncoss_gpu)]
    pub fn mix_device(&self, input: &Array) -> Result<(Array, Option<Array>), String> {
        let (h, hc) = (self.hidden_size, self.hc_count);
        if !input.len().is_multiple_of(h * hc) {
            return Err("HyperConnection 输入形状不匹配".into());
        }
        let normed = self.hc_norm.run(input.clone())?;
        let down = self.input_mix_weight_down.run(&normed)?;
        let inject = self
            .block_inject_weight
            .as_ref()
            .map(|proj| proj.run(&normed))
            .transpose()?;
        let act = Self::dispatch(nncoss_gpu::HC_ACT, &[&down], down.len(), h, hc)?;
        let up = self.input_mix_weight_up.run(&act)?;
        let mixed = Self::dispatch(nncoss_gpu::HC_MIX, &[&normed, &up], input.len() / hc, h, hc)?;
        Ok((mixed, inject))
    }

    #[cfg(nncoss_gpu)]
    pub fn combine_device(
        &self,
        input: &Array,
        sub: &Array,
        injection: &Array,
    ) -> Result<Array, String> {
        let (h, hc) = (self.hidden_size, self.hc_count);
        if !input.len().is_multiple_of(h * hc)
            || sub.len() != input.len() / hc
            || injection.len() != input.len() / h
        {
            return Err("HyperConnection 注回形状不匹配".into());
        }
        Self::dispatch(
            nncoss_gpu::HC_COMBINE,
            &[input, sub, injection],
            input.len(),
            h,
            hc,
        )
    }

    pub fn hc_count(&self) -> usize {
        self.hc_count
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// 将 `[T][hidden_size]` 沿流维度复制 `hc_count` 份得到初始多流隐藏状态 `[T][hc_count * hidden_size]`。
    pub fn expand_streams(x: &[f32], hc_count: usize, hidden_size: usize) -> Vec<f32> {
        let seq_len = x.len() / hidden_size;
        let hc_hidden = hc_count * hidden_size;
        let mut out = vec![0.0f32; seq_len * hc_hidden];
        for t in 0..seq_len {
            let src = &x[t * hidden_size..(t + 1) * hidden_size];
            for s in 0..hc_count {
                let dst = &mut out
                    [t * hc_hidden + s * hidden_size..t * hc_hidden + (s + 1) * hidden_size];
                dst.copy_from_slice(src);
            }
        }
        out
    }

    /// 计算子层输入 `[T][hidden_size]` 以及（若启用组合）注回权重 `[T][hc_count]`。
    pub fn mix(&self, hyper_input: &Array) -> Result<(Array, Option<Vec<f32>>), String> {
        let hc_hidden = self.hc_count * self.hidden_size;
        if !hyper_input.len().is_multiple_of(hc_hidden) {
            return Err(format!(
                "HyperConnection 输入长度 {} 不能整除 {hc_hidden}",
                hyper_input.len()
            ));
        }
        let seq_len = hyper_input.len() / hc_hidden;
        let inv_hc = 1.0 / self.hc_count as f32;
        let device = hyper_input.device();

        // 1. 分组零中心 RMSNorm
        let normed = self.hc_norm.run(hyper_input.clone())?;

        // 2. 低秩混合投影与注回权重共享 normed：融合为一次线程池分发与激活量化
        let (down, injection) = match &self.block_inject_weight {
            None => (self.input_mix_weight_down.run(&normed)?, None),
            Some(proj) => {
                let (down, inj_arr) = Linear::run_pair(&self.input_mix_weight_down, proj, &normed)?;
                let mut logits = inj_arr.into_vec()?;
                for value in &mut logits {
                    *value = 2.0 * sigmoid(*value * inv_hc);
                }
                (down, Some(logits))
            }
        };

        let mut down_host = down.into_vec()?;
        if down_host.len() >= 4096 {
            parallel_chunks_mut(&mut down_host, 4096, 4096, &|_, chunk| {
                for v in chunk {
                    *v = silu(*v * inv_hc);
                }
            });
        } else {
            for v in &mut down_host {
                *v = silu(*v * inv_hc);
            }
        }
        let down_act = device.array(down_host)?;
        let up = self.input_mix_weight_up.run(&down_act)?;

        let up_host = up.into_vec()?;
        let normed_host = normed.into_vec()?;
        let h = self.hidden_size;
        let hc = self.hc_count;
        let mut mixed = vec![0.0f32; seq_len * h];
        if seq_len == 1 {
            for s in 0..hc {
                let offset = s * h;
                for c in 0..h {
                    mixed[c] += sigmoid(up_host[offset + c]) * normed_host[offset + c];
                }
            }
            for value in &mut mixed {
                *value *= inv_hc;
            }
        } else {
            parallel_chunks_mut(&mut mixed, h, hc_hidden, &|t, dst| {
                let base = t * hc_hidden;
                for s in 0..hc {
                    let offset = base + s * h;
                    for c in 0..h {
                        dst[c] += sigmoid(up_host[offset + c]) * normed_host[offset + c];
                    }
                }
                for value in dst.iter_mut() {
                    *value *= inv_hc;
                }
            });
        }

        Ok((device.array(mixed)?, injection))
    }

    /// 将子层输出 `sublayer_out`（`[T][hidden_size]`）按 `injection_weights`（`[T][hc_count]`）
    /// 注入原始多流状态 `hyper_input`（`[T][hc_count * hidden_size]`）。
    pub fn combine(
        &self,
        hyper_input: &Array,
        sublayer_out: &Array,
        injection_weights: &[f32],
    ) -> Result<Array, String> {
        let hc = self.hc_count;
        let h = self.hidden_size;
        let hc_hidden = hc * h;
        let seq_len = hyper_input.len() / hc_hidden;
        if sublayer_out.len() != seq_len * h || injection_weights.len() != seq_len * hc {
            return Err("HyperConnection::combine 张量尺寸不匹配".into());
        }
        let device = hyper_input.device();
        let mut out = hyper_input.to_vec()?;
        let sub = sublayer_out.to_vec()?;
        if seq_len == 1 {
            for s in 0..hc {
                let scale = injection_weights[s];
                let dst = &mut out[s * h..(s + 1) * h];
                for c in 0..h {
                    dst[c] += sub[c] * scale;
                }
            }
        } else {
            parallel_chunks_mut(&mut out, hc_hidden, hc_hidden, &|t, streams| {
                let sub_row = &sub[t * h..(t + 1) * h];
                let inj_row = &injection_weights[t * hc..(t + 1) * hc];
                for s in 0..hc {
                    let scale = inj_row[s];
                    let dst = &mut streams[s * h..(s + 1) * h];
                    for c in 0..h {
                        dst[c] += sub_row[c] * scale;
                    }
                }
            });
        }
        device.array(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{assert_close, test_values};

    #[test]
    fn zero_weights_mix_and_inject_as_expected() {
        let hc = 4;
        let h = 6;
        let lowrank = 4;
        let hc_hidden = hc * h;
        let norm = GroupedRmsNorm::new_zero_centered(vec![0.0; hc_hidden], h, 1e-6).unwrap();
        let down = Linear::new(vec![0.0; lowrank * hc_hidden], None, lowrank, hc_hidden).unwrap();
        let up = Linear::new(vec![0.0; hc_hidden * lowrank], None, hc_hidden, lowrank).unwrap();
        let inject = Linear::new(vec![0.0; hc * hc_hidden], None, hc, hc_hidden).unwrap();
        let layer = HyperConnection::new(hc, h, norm.clone(), down, up, Some(inject)).unwrap();

        let x = test_values(2 * h, 7);
        let streams = HyperConnection::expand_streams(&x, hc, h);
        let (mixed, inj) = layer.mix(&Array::Host(streams.clone())).unwrap();
        // 全零 down/up 时 sigmoid(0) = 0.5，各流相等，故 mixed = 0.5 * rms_norm(x)
        let normed = norm.forward(&streams);
        let mut expected = vec![0.0; 2 * h];
        for t in 0..2 {
            for c in 0..h {
                expected[t * h + c] = 0.5 * normed[t * hc_hidden + c];
            }
        }
        assert_close(&mixed.to_vec().unwrap(), &expected, 1e-6);
        // 全零 inject 时 2 * sigmoid(0) = 1.0，等价于普通残差相加
        let inj = inj.unwrap();
        assert_close(&inj, &vec![1.0; 2 * hc], 1e-6);
        let sub = vec![0.25; 2 * h];
        let combined = layer
            .combine(&Array::Host(streams.clone()), &Array::Host(sub), &inj)
            .unwrap()
            .into_vec()
            .unwrap();
        let expected_combined: Vec<f32> = streams.iter().map(|v| v + 0.25).collect();
        assert_close(&combined, &expected_combined, 1e-6);
    }
}
