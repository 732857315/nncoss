//! AdamW、按全局范数裁剪梯度与学习率计划（先线性升温，再余弦下降到最大值的 10%）。

use nncoss_core::pool::{SharedPtr, parallel_chunks_mut, parallel_map, parallel_units};

use crate::params::Kind;

#[derive(Clone, Copy, Debug)]
pub struct AdamConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    /// 只用于矩阵（[`Kind::Matrix`]），归一化与偏置不衰减。
    pub weight_decay: f32,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// AdamW 的状态：每个张量的一阶与二阶矩。
pub struct AdamW {
    pub config: AdamConfig,
    first: Vec<Vec<f32>>,
    second: Vec<Vec<f32>>,
    steps: u32,
}

impl AdamW {
    /// `sizes` 是各个张量的长度（与之后 [`Self::step`] 传入的顺序相同）。
    pub fn new(config: AdamConfig, sizes: &[usize]) -> Self {
        Self {
            config,
            first: sizes.iter().map(|size| vec![0.0; *size]).collect(),
            second: sizes.iter().map(|size| vec![0.0; *size]).collect(),
            steps: 0,
        }
    }

    pub fn steps(&self) -> u32 {
        self.steps
    }

    pub fn first(&self) -> &[Vec<f32>] {
        &self.first
    }

    pub fn second(&self) -> &[Vec<f32>] {
        &self.second
    }

    /// 从断点恢复一阶／二阶矩与步数（先校验形状完全一致）。
    pub fn restore(
        &mut self,
        first: Vec<Vec<f32>>,
        second: Vec<Vec<f32>>,
        steps: u32,
    ) -> Result<(), String> {
        if first.len() != self.first.len() || second.len() != self.second.len() {
            return Err("优化器状态张量数与当前模型不符".into());
        }
        for (index, ((f, s), (ef, es))) in first
            .iter()
            .zip(&second)
            .zip(self.first.iter().zip(&self.second))
            .enumerate()
        {
            if f.len() != ef.len() || s.len() != es.len() {
                return Err(format!("优化器第 {index} 个张量长度与当前模型不符"));
            }
        }
        self.first = first;
        self.second = second;
        self.steps = steps;
        Ok(())
    }

    /// 更新一步（跨张量与大张量分块两级并行，使 LoRA 众多小矩阵与全参数大矩阵都能吃满核心）。
    pub fn step(
        &mut self,
        mut params: Vec<&mut [f32]>,
        grads: Vec<&[f32]>,
        kinds: &[Kind],
        learning_rate: f32,
    ) {
        assert_eq!(params.len(), grads.len());
        assert_eq!(params.len(), self.first.len());
        self.steps += 1;
        let config = self.config;
        let step = self.steps as i32;
        let correction1 = 1.0 - config.beta1.powi(step);
        let correction2 = 1.0 - config.beta2.powi(step);
        // 扁平化分块并行：对大张量按 4096 元素切片分发到统一线程池，避免嵌套并行退化。
        let mut jobs: Vec<(usize, usize, usize, f32)> = Vec::new();
        for (ti, (param, kind)) in params.iter().zip(kinds.iter()).enumerate() {
            let decay = if *kind == Kind::Matrix {
                config.weight_decay
            } else {
                0.0
            };
            let chunk = 4096;
            let mut start = 0;
            while start < param.len() {
                let len = (param.len() - start).min(chunk);
                jobs.push((ti, start, len, decay));
                start += len;
            }
        }
        let p_ptrs: Vec<SharedPtr<f32>> = params
            .iter_mut()
            .map(|s| SharedPtr(s.as_mut_ptr()))
            .collect();
        let g_ptrs: Vec<SharedPtr<f32>> = grads
            .iter()
            .map(|s| SharedPtr(s.as_ptr().cast_mut()))
            .collect();
        let f_ptrs: Vec<SharedPtr<f32>> = self
            .first
            .iter_mut()
            .map(|s| SharedPtr(s.as_mut_ptr()))
            .collect();
        let s_ptrs: Vec<SharedPtr<f32>> = self
            .second
            .iter_mut()
            .map(|s| SharedPtr(s.as_mut_ptr()))
            .collect();
        parallel_units(jobs.len(), 4096, &|range| {
            for idx in range {
                let (ti, start, len, decay) = jobs[idx];
                // SAFETY: 每个 (ti, start..start+len) 区间严格互不重叠。
                let p = unsafe { std::slice::from_raw_parts_mut(p_ptrs[ti].get().add(start), len) };
                let g = unsafe { std::slice::from_raw_parts(g_ptrs[ti].get().add(start), len) };
                let f = unsafe { std::slice::from_raw_parts_mut(f_ptrs[ti].get().add(start), len) };
                let s = unsafe { std::slice::from_raw_parts_mut(s_ptrs[ti].get().add(start), len) };
                for (((value, grad), m), v) in p.iter_mut().zip(g).zip(f).zip(s) {
                    *m = config.beta1 * *m + (1.0 - config.beta1) * grad;
                    *v = config.beta2 * *v + (1.0 - config.beta2) * grad * grad;
                    let update = (*m / correction1) / ((*v / correction2).sqrt() + config.epsilon);
                    *value -= learning_rate * (update + decay * *value);
                }
            }
        });
    }
}

/// 梯度的全局 L2 范数（按张量顺序归约，保证跨线程结果确定）。
pub fn norm(grads: &[&[f32]]) -> f64 {
    let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (ti, grad) in grads.iter().enumerate() {
        let mut start = 0;
        while start < grad.len() {
            let len = (grad.len() - start).min(4096);
            chunks.push((ti, start, len));
            start += len;
        }
    }
    let partials = parallel_map(chunks.len(), 4096, &|idx| {
        let (ti, start, len) = chunks[idx];
        grads[ti][start..start + len]
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
    });
    partials.into_iter().sum::<f64>().sqrt()
}

/// 范数超过 `limit` 时按比例缩小；返回裁剪前的范数。
pub fn clip(mut grads: Vec<&mut [f32]>, limit: f64) -> f64 {
    let total = norm(&grads.iter().map(|grad| &**grad).collect::<Vec<_>>());
    if limit > 0.0 && total > limit {
        let factor = (limit / total) as f32;
        for grad in &mut grads {
            parallel_chunks_mut(grad, 4096, 4096, &|_, chunk| {
                for value in chunk {
                    *value *= factor;
                }
            });
        }
    }
    total
}

/// 第 `step` 步（从 0 起）的学习率：`warmup` 步内从 0 线性升到 `peak`，之后余弦下降，
/// 到第 `total` 步时为 `peak` 的 10%。
pub fn learning_rate(step: usize, total: usize, warmup: usize, peak: f32) -> f32 {
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let span = total.saturating_sub(warmup).max(1);
    let progress = ((step - warmup) as f32 / span as f32).min(1.0);
    let floor = 0.1 * peak;
    floor + (peak - floor) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_schedule_warms_up_and_decays_to_a_tenth() {
        assert_eq!(learning_rate(0, 100, 10, 1.0), 0.1);
        assert_eq!(learning_rate(9, 100, 10, 1.0), 1.0);
        assert!((learning_rate(10, 100, 10, 1.0) - 1.0).abs() < 1e-6);
        assert!((learning_rate(55, 100, 10, 1.0) - 0.55).abs() < 1e-3);
        assert!((learning_rate(100, 100, 10, 1.0) - 0.1).abs() < 1e-6);
        assert!((learning_rate(500, 100, 0, 1.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn adam_moves_against_the_gradient_and_decays_only_matrices() {
        let mut matrix = vec![1.0f32, -1.0];
        let mut vector = vec![1.0f32];
        let mut adam = AdamW::new(
            AdamConfig {
                weight_decay: 0.5,
                ..AdamConfig::default()
            },
            &[2, 1],
        );
        adam.step(
            vec![&mut matrix, &mut vector],
            vec![&[1.0, -1.0], &[0.0]],
            &[Kind::Matrix, Kind::Vector],
            0.1,
        );
        // 第一步的更新约为学习率乘以梯度的符号，再加上权重衰减。
        assert!(
            (matrix[0] - (1.0 - 0.1 * (1.0 + 0.5))).abs() < 1e-4,
            "{matrix:?}"
        );
        assert!((matrix[1] - (-1.0 + 0.1 * (1.0 + 0.5))).abs() < 1e-4);
        assert_eq!(vector[0], 1.0);
        assert_eq!(adam.steps(), 1);
    }

    #[test]
    fn clipping_scales_to_the_limit() {
        let mut a = vec![3.0f32];
        let mut b = vec![4.0f32];
        assert_eq!(clip(vec![&mut a, &mut b], 1.0), 5.0);
        assert!((a[0] - 0.6).abs() < 1e-6 && (b[0] - 0.8).abs() < 1e-6);
        assert!((clip(vec![&mut a, &mut b], 10.0) - 1.0).abs() < 1e-6);
    }
}
