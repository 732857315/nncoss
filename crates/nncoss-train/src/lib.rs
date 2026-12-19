//! nncoss-train：在 CPU 上训练 nncoss-llm 能运行的模型（Qwen3 结构，Rust 实现）。
//!
//! - **从头训练**（预训练）：按给定的大小随机初始化，训练全部参数；
//! - **全参数微调**（继续训练、后训练）：在已有模型（f32、bf16、INT8 或 Q4，统一还原成 f32）上
//!   训练全部参数；
//! - **LoRA 微调**：冻结原模型，只训练加在各个投影上的低秩适配器，保存时并入权重。
//!
//! 数据可以是纯文本（每个 token 都学）或对话（按模板只学助手的回答，支持确定性验证集切分，见
//! [`data`]）。支持原子断点保存与精确恢复（[`checkpoint`]）；训练后写出对话模型的模型包
//! （`.nncoss`），工作台（`nncoss models`、对话中的 `/model`）可以直接加载。
//!
//! 前向与 nncoss-llm 的推理是同一套计算（[`network`]），反向逐个算子手写；矩阵乘见 [`gemm`]。

pub mod checkpoint;
pub mod cli;
pub mod data;
pub mod distill;
pub mod dpo;
pub use nncoss_nn::gemm;
pub mod network;
pub mod optim;
pub mod params;

use std::path::Path;
use std::time::Instant;

use serde_json::Value;

pub use data::{Example, Format};
pub use network::{Batch, Gradients, Loss, Rope};
pub use optim::{AdamConfig, AdamW};
pub use params::{Lora, Params, Shape, TARGETS};

use params::{Kind, Random};

/// 训练哪些参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// 全部参数。
    Full,
    /// LoRA：秩、alpha 与加在哪些投影上（按 [`TARGETS`] 的顺序）。
    Lora {
        rank: usize,
        alpha: f32,
        targets: [bool; 7],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct TrainOptions {
    pub method: Method,
    /// 每步的样本数（梯度在这些样本上平均）。
    pub batch: usize,
    /// 一次前向最多的行数（样本按它分成几次前向，梯度累加），控制内存。
    pub rows: usize,
    pub learning_rate: f32,
    pub warmup: usize,
    /// 总步数（学习率计划用）。
    pub steps: usize,
    pub adam: AdamConfig,
    /// 梯度全局范数的上限（0 为不裁剪）。
    pub clip: f64,
    pub seed: u64,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            method: Method::Lora {
                rank: 8,
                alpha: 16.0,
                targets: [true; 7],
            },
            batch: 8,
            rows: 1024,
            learning_rate: 2e-4,
            warmup: 10,
            steps: 100,
            adam: AdamConfig::default(),
            clip: 1.0,
            seed: 42,
        }
    }
}

/// 一步训练的结果。
#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    pub step: usize,
    pub loss: Loss,
    /// 这一步输入的 token 数（行数）。
    pub tokens: usize,
    /// 裁剪前的梯度范数。
    pub gradient_norm: f64,
    pub learning_rate: f32,
    pub seconds: f64,
}

pub struct Trainer {
    params: Params,
    lora: Option<Lora>,
    /// 全参数训练时的梯度（每步清零重用）。
    grads: Option<Params>,
    lora_grads: Option<Lora>,
    optimizer: AdamW,
    rope: Rope,
    device: nncoss_nn::Device,
    options: TrainOptions,
    step: usize,
}

impl Trainer {
    /// `max_length` 是样本最多的 token 数（决定 RoPE 表的长度）。
    pub fn new(params: Params, options: TrainOptions, max_length: usize) -> Self {
        let rope = Rope::new(&params.config, max_length.max(2));
        let (lora, grads, lora_grads, sizes) = match options.method {
            Method::Full => {
                let grads = params.zeros_like();
                let sizes = params
                    .tensors()
                    .iter()
                    .map(|tensor| tensor.len())
                    .collect::<Vec<_>>();
                (None, Some(grads), None, sizes)
            }
            Method::Lora {
                rank,
                alpha,
                targets,
            } => {
                let lora = Lora::new(&params.config, rank, alpha, &targets, options.seed);
                let grads = lora.zeros_like();
                let sizes = lora.tensors().iter().map(|tensor| tensor.len()).collect();
                (Some(lora), None, Some(grads), sizes)
            }
        };
        Self {
            optimizer: AdamW::new(options.adam, &sizes),
            params,
            lora,
            grads,
            lora_grads,
            rope,
            device: nncoss_nn::Device::Cpu,
            options,
            step: 0,
        }
    }

    /// 绑定训练设备（GPU / Hybrid 会将大矩阵乘自动卸载到与 CPU 逐位一致的 Vulkan `nn_gemm`）。
    pub fn with_device(mut self, device: nncoss_nn::Device) -> Self {
        self.device = device;
        self
    }

    pub fn device(&self) -> &nncoss_nn::Device {
        &self.device
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    pub fn lora(&self) -> Option<&Lora> {
        self.lora.as_ref()
    }

    /// 训练的参数个数。
    pub fn trainable(&self) -> usize {
        match &self.lora {
            Some(lora) => lora.count(),
            None => self.params.count(),
        }
    }

    pub fn steps_done(&self) -> usize {
        self.step
    }

    pub fn options(&self) -> TrainOptions {
        self.options
    }

    pub fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    /// 当前可训练的张量视图（全参数为模型全部权重，LoRA 为适配器张量）。
    pub fn trainable_tensors(&self) -> Vec<&[f32]> {
        match &self.lora {
            Some(lora) => lora.tensors(),
            None => self.params.tensors(),
        }
    }

    /// 原子地从断点恢复参数、优化器状态与步数。
    pub(crate) fn restore_state(
        &mut self,
        weights: Vec<Vec<f32>>,
        first: Vec<Vec<f32>>,
        second: Vec<Vec<f32>>,
        step: usize,
        adam_steps: u32,
    ) -> Result<(), String> {
        self.optimizer.restore(first, second, adam_steps)?;
        match &mut self.lora {
            Some(lora) => {
                let slots = lora.tensors_mut();
                if slots.len() != weights.len() {
                    return Err("断点中的 LoRA 参数数量不符".into());
                }
                for (slot, values) in slots.into_iter().zip(weights) {
                    slot.copy_from_slice(&values);
                }
            }
            None => {
                let slots = self.params.tensors_mut();
                if slots.len() != weights.len() {
                    return Err("断点中的模型参数数量不符".into());
                }
                for (slot, values) in slots.into_iter().zip(weights) {
                    slot.copy_from_slice(&values);
                }
            }
        }
        self.step = step;
        Ok(())
    }

    /// 保存可恢复断点（权重或 LoRA、AdamW 一阶／二阶矩、步数、采样器与附加记录）。
    pub fn save_checkpoint(
        &self,
        dir: &Path,
        sampler: &Sampler,
        extra: &Value,
    ) -> Result<(), String> {
        checkpoint::save(dir, self, sampler, extra)
    }

    /// 从断点目录恢复训练状态，返回还原后的采样器与附加记录。
    pub fn load_checkpoint(&mut self, dir: &Path) -> Result<(Sampler, Value), String> {
        checkpoint::load(dir, self)
    }

    /// 用这些样本训练一步。
    pub fn train_step(&mut self, examples: &[&Example]) -> StepReport {
        let started = Instant::now();
        if let Some(grads) = &mut self.grads {
            for tensor in grads.tensors_mut() {
                tensor.fill(0.0);
            }
        }
        if let Some(grads) = &mut self.lora_grads {
            for tensor in grads.tensors_mut() {
                tensor.fill(0.0);
            }
        }
        let normalizer: f64 = examples
            .iter()
            .map(|example| example.trained() as f64)
            .sum::<f64>()
            .max(1.0);
        let mut loss = Loss::default();
        let mut tokens = 0;
        nncoss_nn::gemm::with_device(&self.device, || {
            for batch in micro_batches(examples, self.options.rows, self.rope.positions()) {
                tokens += batch.rows();
                let gradients = Gradients {
                    params: self.grads.as_mut(),
                    lora: self.lora_grads.as_mut(),
                };
                loss.add(network::run(
                    &self.params,
                    self.lora.as_ref(),
                    &batch,
                    &self.rope,
                    normalizer as f32,
                    gradients,
                ));
            }
        });
        let learning_rate = optim::learning_rate(
            self.step,
            self.options.steps,
            self.options.warmup,
            self.options.learning_rate,
        );
        let gradient_norm = match (&mut self.grads, &mut self.lora_grads) {
            (Some(grads), _) => {
                let norm = optim::clip(grads.tensors_mut(), self.options.clip);
                let kinds = self.params.kinds();
                self.optimizer.step(
                    self.params.tensors_mut(),
                    grads.tensors(),
                    &kinds,
                    learning_rate,
                );
                norm
            }
            (None, Some(grads)) => {
                let lora = self.lora.as_mut().expect("LoRA");
                let norm = optim::clip(grads.tensors_mut(), self.options.clip);
                let kinds = vec![Kind::Matrix; grads.tensors().len()];
                self.optimizer
                    .step(lora.tensors_mut(), grads.tensors(), &kinds, learning_rate);
                norm
            }
            (None, None) => 0.0,
        };
        self.step += 1;
        StepReport {
            step: self.step,
            loss,
            tokens,
            gradient_norm,
            learning_rate,
            seconds: started.elapsed().as_secs_f64(),
        }
    }

    /// 在这些样本上的损失（不训练）。
    pub fn evaluate(&self, examples: &[Example]) -> Loss {
        let references: Vec<&Example> = examples.iter().collect();
        let mut loss = Loss::default();
        nncoss_nn::gemm::with_device(&self.device, || {
            for batch in micro_batches(&references, self.options.rows, self.rope.positions()) {
                loss.add(network::run(
                    &self.params,
                    self.lora.as_ref(),
                    &batch,
                    &self.rope,
                    1.0,
                    Gradients::default(),
                ));
            }
        });
        loss
    }

    /// 训练好的模型（LoRA 并入权重）。
    pub fn merged(&self) -> Params {
        let mut params = self.params.clone();
        if let Some(lora) = &self.lora {
            lora.merge_into(&mut params);
        }
        params
    }

    /// 同 [`Self::merged`]，不再复制原模型。
    pub fn into_merged(self) -> Params {
        let mut params = self.params;
        if let Some(lora) = &self.lora {
            lora.merge_into(&mut params);
        }
        params
    }
}

/// 把样本分成若干次前向：每次不超过 `rows` 行（单个样本更长时单独一次），样本截到
/// `positions` 个 token 以内。
pub fn micro_batches(examples: &[&Example], rows: usize, positions: usize) -> Vec<Batch> {
    let mut batches = Vec::new();
    let mut batch = Batch::default();
    for example in examples {
        let length = example.tokens.len().min(positions + 1);
        if length < 2 {
            continue;
        }
        if batch.rows() > 0 && batch.rows() + length - 1 > rows {
            batches.push(std::mem::take(&mut batch));
        }
        batch.push(&example.tokens[..length], &example.weights[..length]);
    }
    if batch.rows() > 0 {
        batches.push(batch);
    }
    batches
}

/// 采样器快照（断点保存与恢复用）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerSnapshot {
    pub order: Vec<usize>,
    pub next: usize,
    pub rng_state: u64,
    pub epoch: usize,
}

/// 按轮次打乱的样本顺序：每轮把全部样本打乱一次，依次取 `batch` 个。
pub struct Sampler {
    order: Vec<usize>,
    next: usize,
    random: Random,
    pub epoch: usize,
}

impl Sampler {
    pub fn new(count: usize, seed: u64) -> Self {
        let mut random = Random::new(seed ^ 0x5eed);
        let mut order: Vec<usize> = (0..count).collect();
        random.shuffle(&mut order);
        Self {
            order,
            next: 0,
            random,
            epoch: 0,
        }
    }

    pub fn snapshot(&self) -> SamplerSnapshot {
        SamplerSnapshot {
            order: self.order.clone(),
            next: self.next,
            rng_state: self.random.state(),
            epoch: self.epoch,
        }
    }

    pub fn from_snapshot(snapshot: SamplerSnapshot) -> Result<Self, String> {
        if snapshot.order.is_empty() {
            return Err("断点中的采样器样本列表为空".into());
        }
        if snapshot.next > snapshot.order.len() {
            return Err("断点中的采样器位置越界".into());
        }
        Ok(Self {
            order: snapshot.order,
            next: snapshot.next,
            random: Random::from_state(snapshot.rng_state),
            epoch: snapshot.epoch,
        })
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// 下一批的样本序号。
    pub fn take(&mut self, batch: usize) -> Vec<usize> {
        let mut taken = Vec::with_capacity(batch);
        while taken.len() < batch.min(self.order.len()) {
            if self.next == self.order.len() {
                self.random.shuffle(&mut self.order);
                self.next = 0;
                self.epoch += 1;
            }
            taken.push(self.order[self.next]);
            self.next += 1;
        }
        taken
    }
}

#[cfg(test)]
mod tests;
