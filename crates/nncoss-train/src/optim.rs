//! AdamW、按全局范数裁剪梯度与学习率计划（先线性升温，再余弦下降到最大值的 10%）。

use rayon::prelude::*;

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
        params: Vec<&mut [f32]>,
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
        params
            .into_par_iter()
            .zip(grads.into_par_iter())
            .zip(self.first.par_iter_mut().zip(self.second.par_iter_mut()))
            .zip(kinds.par_iter())
            .for_each(|(((param, grad), (first, second)), kind)| {
                let decay = if *kind == Kind::Matrix {
                    config.weight_decay
                } else {
                    0.0
                };
                let update_slice = |p: &mut [f32], g: &[f32], f: &mut [f32], s: &mut [f32]| {
                    for (((value, grad), m), v) in p.iter_mut().zip(g).zip(f).zip(s) {
                        *m = config.beta1 * *m + (1.0 - config.beta1) * grad;
                        *v = config.beta2 * *v + (1.0 - config.beta2) * grad * grad;
                        let update =
                            (*m / correction1) / ((*v / correction2).sqrt() + config.epsilon);
                        *value -= learning_rate * (update + decay * *value);
                    }
                };
                if param.len() >= 16384 {
                    param
                        .par_chunks_mut(4096)
                        .zip(grad.par_chunks(4096))
                        .zip(first.par_chunks_mut(4096).zip(second.par_chunks_mut(4096)))
                        .for_each(|((p, g), (f, s))| update_slice(p, g, f, s));
                } else {
                    update_slice(param, grad, first, second);
                }
            });
    }
}

/// 梯度的全局 L2 范数（按张量顺序归约，保证跨线程结果确定）。
pub fn norm(grads: &[&[f32]]) -> f64 {
    let partials: Vec<f64> = grads
        .par_iter()
        .map(|grad| {
            if grad.len() >= 16384 {
                grad.par_chunks(4096)
                    .map(|chunk| {
                        chunk
                            .iter()
                            .map(|value| f64::from(*value) * f64::from(*value))
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .sum()
            } else {
                grad.iter()
                    .map(|value| f64::from(*value) * f64::from(*value))
                    .sum()
            }
        })
        .collect();
    partials.into_iter().sum::<f64>().sqrt()
}

/// 范数超过 `limit` 时按比例缩小；返回裁剪前的范数。
pub fn clip(grads: Vec<&mut [f32]>, limit: f64) -> f64 {
    let total = norm(&grads.iter().map(|grad| &**grad).collect::<Vec<_>>());
    if limit > 0.0 && total > limit {
        let factor = (limit / total) as f32;
        grads.into_par_iter().for_each(|grad| {
            if grad.len() >= 16384 {
                grad.par_chunks_mut(4096).for_each(|chunk| {
                    for value in chunk {
                        *value *= factor;
                    }
                });
            } else {
                for value in grad {
                    *value *= factor;
                }
            }
        });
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
