//! 直接偏好优化（DPO，Direct Preference Optimization）后训练。
//!
//! 给定偏好对 `(prompt, chosen, rejected)` 与冻结参考模型 `ref`，最小化：
//! `L_dpo = -log σ(β · ((log π(y_w|x) - log ref(y_w|x)) - (log π(y_l|x) - log ref(y_l|x))))`。
//!
//! 完全复用 [`crate::network::run`]（`weights` 支持正负缩放），无需重复手写反向传播；
//! 配合 [`nncoss_nn::gemm::with_device`] 自动支持 CPU / GPU / Hybrid 设备，并支持全参数或 LoRA。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nncoss_llm::{self as llm, WritePrecision};
use nncoss_nn::package;
use nncoss_nn::{ChatFormat, Device, DeviceKind, Source};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::data::Example;
use crate::network::{self, Batch, Gradients, Rope};
use crate::optim::{self, AdamW};
use crate::params::{Kind, Lora, Params, TARGETS};
use crate::{Method, Sampler, TrainOptions};

pub const USAGE: &str = "\
用法: nncoss train dpo --model <模型> --data <偏好.jsonl> [选项]

偏好 JSONL 每行包含: {\"prompt\": \"...\", \"chosen\": \"...\", \"rejected\": \"...\"}

选项:
  --model <路径或名字>       基础模型（同时作为冻结参考模型 ref）
  --data <文件.jsonl>        偏好数据集
  --beta <值>                DPO 温度系数 β（默认 0.1）
  --method <lora|full>       默认 lora
  --rank <数量>              LoRA 秩（默认 8）
  --steps <数量>             训练步数（默认 100）
  --batch <数量>             每步偏好对数量（默认 4）
  --length <数量>            每条序列最大 token 数（默认 512）
  --lr <值>                  学习率峰值（默认 5e-5）
  --device <cpu|gpu|hybrid>  计算设备（默认 cpu）
  --save <f32|int8>          输出精度（默认 f32）
  --out <路径.nncoss>        输出模型包路径（默认 model/dpo.nncoss）
  -h, --help                 显示帮助";

/// 一条偏好对（`chosen` 与 `rejected` 仅回答部分权重为 1，提示部分权重为 0）。
#[derive(Clone, Debug)]
pub struct PreferencePair {
    pub chosen: Example,
    pub rejected: Example,
}

#[derive(Clone, Copy, Debug)]
pub struct DpoOptions {
    pub beta: f64,
    pub train: TrainOptions,
}

impl Default for DpoOptions {
    fn default() -> Self {
        Self {
            beta: 0.1,
            train: TrainOptions {
                learning_rate: 5e-5,
                batch: 4,
                ..TrainOptions::default()
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DpoReport {
    pub step: usize,
    pub loss: f64,
    pub reward_margin: f64,
    pub accuracy: f64,
    pub gradient_norm: f64,
    pub learning_rate: f32,
    pub seconds: f64,
}

pub struct DpoTrainer {
    params: Params,
    ref_params: Params,
    lora: Option<Lora>,
    grads: Option<Params>,
    lora_grads: Option<Lora>,
    optimizer: AdamW,
    rope: Rope,
    device: Device,
    options: DpoOptions,
    step: usize,
}

fn single_batch(example: &Example, max_positions: usize, scale: f32) -> Batch {
    let len = example.tokens.len().min(max_positions + 1);
    let mut batch = Batch::default();
    if len >= 2 {
        let weights: Vec<f32> = example.weights[..len].iter().map(|w| w * scale).collect();
        batch.push(&example.tokens[..len], &weights);
    }
    batch
}

fn log_prob_sum(params: &Params, lora: Option<&Lora>, example: &Example, rope: &Rope) -> f64 {
    let batch = single_batch(example, rope.positions(), 1.0);
    if batch.rows() == 0 {
        return 0.0;
    }
    let loss = network::run(params, lora, &batch, rope, 1.0, Gradients::default());
    -loss.sum
}

impl DpoTrainer {
    pub fn new(params: Params, options: DpoOptions, max_length: usize, device: Device) -> Self {
        let ref_params = params.clone();
        let rope = Rope::new(&params.config, max_length.max(2));
        let (lora, grads, lora_grads, sizes) = match options.train.method {
            Method::Full => {
                let g = params.zeros_like();
                let sizes: Vec<usize> = params.tensors().iter().map(|t| t.len()).collect();
                (None, Some(g), None, sizes)
            }
            Method::Lora {
                rank,
                alpha,
                targets,
            } => {
                let l = Lora::new(&params.config, rank, alpha, &targets, options.train.seed);
                let g = l.zeros_like();
                let sizes: Vec<usize> = l.tensors().iter().map(|t| t.len()).collect();
                (Some(l), None, Some(g), sizes)
            }
        };
        Self {
            optimizer: AdamW::new(options.train.adam, &sizes),
            params,
            ref_params,
            lora,
            grads,
            lora_grads,
            rope,
            device,
            options,
            step: 0,
        }
    }

    pub fn dpo_step(&mut self, pairs: &[&PreferencePair]) -> DpoReport {
        let started = Instant::now();
        if let Some(g) = &mut self.grads {
            for t in g.tensors_mut() {
                t.fill(0.0);
            }
        }
        if let Some(g) = &mut self.lora_grads {
            for t in g.tensors_mut() {
                t.fill(0.0);
            }
        }
        let n = pairs.len().max(1) as f64;
        let beta = self.options.beta;
        let mut total_loss = 0.0f64;
        let mut total_margin = 0.0f64;
        let mut correct = 0usize;

        nncoss_nn::gemm::with_device(&self.device, || {
            for pair in pairs {
                // 使用 LoRA 时 ref 直接复用冻结的 `self.params`（不叠加 LoRA）；全参数时用 `self.ref_params`。
                let ref_p = if self.lora.is_some() {
                    &self.params
                } else {
                    &self.ref_params
                };
                let ref_w = log_prob_sum(ref_p, None, &pair.chosen, &self.rope);
                let ref_l = log_prob_sum(ref_p, None, &pair.rejected, &self.rope);
                let pi_w = log_prob_sum(&self.params, self.lora.as_ref(), &pair.chosen, &self.rope);
                let pi_l =
                    log_prob_sum(&self.params, self.lora.as_ref(), &pair.rejected, &self.rope);

                let margin = (pi_w - ref_w) - (pi_l - ref_l);
                let z = beta * margin;
                // 数值稳定 softplus(-z) = log(1 + exp(-z))
                let loss = if z >= 0.0 {
                    (-z).exp().ln_1p()
                } else {
                    -z + z.exp().ln_1p()
                };
                let sig_neg = 1.0 / (1.0 + z.exp());
                let coeff = (beta * sig_neg / n) as f32;
                total_loss += loss / n;
                total_margin += (beta * margin) / n;
                if margin > 0.0 {
                    correct += 1;
                }
                if coeff != 0.0 {
                    let chosen_batch = single_batch(&pair.chosen, self.rope.positions(), coeff);
                    if chosen_batch.rows() > 0 {
                        let _ = network::run(
                            &self.params,
                            self.lora.as_ref(),
                            &chosen_batch,
                            &self.rope,
                            1.0,
                            Gradients {
                                params: self.grads.as_mut(),
                                lora: self.lora_grads.as_mut(),
                            },
                        );
                    }
                    let rejected_batch =
                        single_batch(&pair.rejected, self.rope.positions(), -coeff);
                    if rejected_batch.rows() > 0 {
                        let _ = network::run(
                            &self.params,
                            self.lora.as_ref(),
                            &rejected_batch,
                            &self.rope,
                            1.0,
                            Gradients {
                                params: self.grads.as_mut(),
                                lora: self.lora_grads.as_mut(),
                            },
                        );
                    }
                }
            }
        });

        let lr = optim::learning_rate(
            self.step,
            self.options.train.steps,
            self.options.train.warmup,
            self.options.train.learning_rate,
        );
        let grad_norm = match (&mut self.grads, &mut self.lora_grads) {
            (Some(g), _) => {
                let norm = optim::clip(g.tensors_mut(), self.options.train.clip);
                let kinds = self.params.kinds();
                self.optimizer
                    .step(self.params.tensors_mut(), g.tensors(), &kinds, lr);
                norm
            }
            (None, Some(g)) => {
                let lora = self.lora.as_mut().expect("LoRA");
                let norm = optim::clip(g.tensors_mut(), self.options.train.clip);
                let kinds = vec![Kind::Matrix; g.tensors().len()];
                self.optimizer
                    .step(lora.tensors_mut(), g.tensors(), &kinds, lr);
                norm
            }
            _ => 0.0,
        };
        self.step += 1;
        DpoReport {
            step: self.step,
            loss: total_loss,
            reward_margin: total_margin,
            accuracy: correct as f64 / n,
            gradient_norm: grad_norm,
            learning_rate: lr,
            seconds: started.elapsed().as_secs_f64(),
        }
    }

    pub fn into_merged(self) -> Params {
        let mut params = self.params;
        if let Some(lora) = &self.lora {
            lora.merge_into(&mut params);
        }
        params
    }
}

fn encode_pair_side(
    tokenizer: &Tokenizer,
    prompt_prefix: &str,
    response: &str,
    max_len: usize,
) -> Result<Example, String> {
    let p_ids = tokenizer
        .encode(prompt_prefix, false)
        .map_err(|e| format!("分词失败：{e}"))?;
    let r_ids = tokenizer
        .encode(response, false)
        .map_err(|e| format!("分词失败：{e}"))?;
    let mut tokens = Vec::new();
    let mut weights = Vec::new();
    for &id in p_ids.get_ids() {
        if tokens.len() > max_len {
            break;
        }
        tokens.push(id);
        weights.push(0.0);
    }
    for &id in r_ids.get_ids() {
        if tokens.len() > max_len {
            break;
        }
        tokens.push(id);
        weights.push(1.0);
    }
    Ok(Example { tokens, weights })
}

pub fn load_pairs(
    path: &Path,
    tokenizer: &Tokenizer,
    max_len: usize,
) -> Result<Vec<PreferencePair>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("读取偏好数据 {} 失败：{e}", path.display()))?;
    let format = ChatFormat::detect(tokenizer);
    let mut pairs = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("{} 第 {} 行 JSON 无效：{e}", path.display(), idx + 1))?;
        let prompt = val["prompt"]
            .as_str()
            .ok_or_else(|| format!("第 {} 行缺少 prompt", idx + 1))?;
        let chosen = val["chosen"]
            .as_str()
            .ok_or_else(|| format!("第 {} 行缺少 chosen", idx + 1))?;
        let rejected = val["rejected"]
            .as_str()
            .ok_or_else(|| format!("第 {} 行缺少 rejected", idx + 1))?;
        let prefix = format.render(&[nncoss_nn::ChatMessage::new("user", prompt)], true, false);
        let suffix = format.turn_end();
        let chosen_ex =
            encode_pair_side(tokenizer, &prefix, &format!("{chosen}{suffix}"), max_len)?;
        let rejected_ex =
            encode_pair_side(tokenizer, &prefix, &format!("{rejected}{suffix}"), max_len)?;
        if chosen_ex.trained() > 0 && rejected_ex.trained() > 0 {
            pairs.push(PreferencePair {
                chosen: chosen_ex,
                rejected: rejected_ex,
            });
        }
    }
    if pairs.is_empty() {
        return Err(format!("{} 中没有有效的偏好对", path.display()));
    }
    Ok(pairs)
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    if let Err(err) = run_cli(arguments) {
        eprintln!("nncoss train dpo：{err}");
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn run_cli(arguments: Vec<String>) -> Result<(), String> {
    let mut model: Option<String> = None;
    let mut data: Option<PathBuf> = None;
    let mut beta = 0.1f64;
    let mut method_name = "lora".to_string();
    let mut rank = 8usize;
    let mut steps = 100usize;
    let mut batch = 4usize;
    let mut length = 512usize;
    let mut lr = 5e-5f32;
    let mut device_kind = DeviceKind::Cpu;
    let mut precision = WritePrecision::F32;
    let mut out = PathBuf::from("model/dpo.nncoss");

    let mut it = arguments.into_iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{arg} 缺少参数值"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--model" => model = Some(val()?),
            "--data" => data = Some(PathBuf::from(val()?)),
            "--beta" => beta = val()?.parse().map_err(|_| "--beta 无效")?,
            "--method" => method_name = val()?,
            "--rank" => rank = val()?.parse().map_err(|_| "--rank 无效")?,
            "--steps" => steps = val()?.parse().map_err(|_| "--steps 无效")?,
            "--batch" => batch = val()?.parse().map_err(|_| "--batch 无效")?,
            "--length" => length = val()?.parse().map_err(|_| "--length 无效")?,
            "--lr" => lr = val()?.parse().map_err(|_| "--lr 无效")?,
            "--device" => device_kind = DeviceKind::parse(&val()?)?,
            "--save" => precision = package::parse_precision(&val()?)?,
            "--out" => out = PathBuf::from(val()?),
            other => return Err(format!("未知参数：{other}")),
        }
    }
    let model_query = model.ok_or("需要 --model <模型>")?;
    let data_path = data.ok_or("需要 --data <偏好.jsonl>")?;
    let model_path = crate::cli::find_model(&model_query)?;
    let source = Source::open(&model_path)?;
    let decoded = llm::load_decoder(&source, None)?;
    let tok_bytes = crate::cli::read_source_tokenizer(&source)?;
    let tokenizer =
        Tokenizer::from_bytes(&tok_bytes).map_err(|e| format!("加载分词器失败：{e}"))?;
    let params = Params::from_model(&decoded);
    drop(decoded);

    let pairs = load_pairs(&data_path, &tokenizer, length)?;
    let device = Device::open(device_kind)?;
    let method = match method_name.as_str() {
        "full" => Method::Full,
        "lora" => Method::Lora {
            rank,
            alpha: 2.0 * rank as f32,
            targets: [true; TARGETS.len()],
        },
        other => return Err(format!("--method 只接受 lora 或 full，不是“{other}”")),
    };
    let opts = DpoOptions {
        beta,
        train: TrainOptions {
            method,
            batch,
            learning_rate: lr,
            steps,
            warmup: (steps / 20).max(1),
            ..TrainOptions::default()
        },
    };
    let mut trainer = DpoTrainer::new(params, opts, length + 1, device);
    let mut sampler = Sampler::new(pairs.len(), 42);
    let mut last_loss = 0.0;
    for _ in 0..steps {
        let batch_pairs: Vec<&PreferencePair> = sampler
            .take(batch.min(pairs.len()))
            .into_iter()
            .map(|i| &pairs[i])
            .collect();
        let rep = trainer.dpo_step(&batch_pairs);
        last_loss = rep.loss;
        eprintln!(
            "dpo step {}/{steps}  loss={:.4}  margin={:.4}  acc={:.1}%  lr={:.2e}  ({:.2}s)",
            rep.step,
            rep.loss,
            rep.reward_margin,
            rep.accuracy * 100.0,
            rep.learning_rate,
            rep.seconds
        );
    }
    let merged = trainer.into_merged();
    let report = json!({
        "mode": "dpo",
        "beta": beta,
        "steps": steps,
        "pairs": pairs.len(),
        "final_loss": last_loss,
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    crate::cli::save(&out, &merged, precision, &tok_bytes, Some(&report))?;
    eprintln!("已保存 DPO 模型包：{}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Shape;

    #[test]
    fn dpo_increases_preference_margin_on_tiny_model() {
        let shape = Shape {
            hidden: 16,
            layers: 1,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            intermediate: 32,
        };
        let params = Params::init(shape.config(32, 32), 7);
        let pair = PreferencePair {
            chosen: Example {
                tokens: vec![1, 2, 3, 4],
                weights: vec![0.0, 0.0, 1.0, 1.0],
            },
            rejected: Example {
                tokens: vec![1, 2, 5, 6],
                weights: vec![0.0, 0.0, 1.0, 1.0],
            },
        };
        let opts = DpoOptions {
            beta: 0.5,
            train: TrainOptions {
                method: Method::Full,
                learning_rate: 1e-2,
                warmup: 1,
                steps: 15,
                clip: 1.0,
                seed: 7,
                ..TrainOptions::default()
            },
        };
        let mut trainer = DpoTrainer::new(params, opts, 16, Device::Cpu);
        let first = trainer.dpo_step(&[&pair]);
        let mut last = first;
        for _ in 0..14 {
            last = trainer.dpo_step(&[&pair]);
        }
        assert!(
            last.loss < first.loss && last.reward_margin > first.reward_margin,
            "DPO 未收敛：first={first:?}, last={last:?}"
        );
    }

    #[test]
    fn lora_dpo_increases_preference_margin_and_merges() {
        let shape = Shape {
            hidden: 16,
            layers: 1,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            intermediate: 32,
        };
        let params = Params::init(shape.config(32, 32), 11);
        let pair = PreferencePair {
            chosen: Example {
                tokens: vec![2, 3, 4, 5],
                weights: vec![0.0, 0.0, 1.0, 1.0],
            },
            rejected: Example {
                tokens: vec![2, 3, 6, 7],
                weights: vec![0.0, 0.0, 1.0, 1.0],
            },
        };
        let opts = DpoOptions {
            beta: 0.5,
            train: TrainOptions {
                method: Method::Lora {
                    rank: 4,
                    alpha: 8.0,
                    targets: [true; 7],
                },
                learning_rate: 2e-2,
                warmup: 1,
                steps: 12,
                clip: 1.0,
                seed: 11,
                ..TrainOptions::default()
            },
        };
        let mut trainer = DpoTrainer::new(params, opts, 16, Device::Cpu);
        let first = trainer.dpo_step(&[&pair]);
        let mut last = first;
        for _ in 0..11 {
            last = trainer.dpo_step(&[&pair]);
        }
        assert!(
            last.loss < first.loss && last.reward_margin > first.reward_margin,
            "LoRA DPO 未收敛：first={first:?}, last={last:?}"
        );
        let merged = trainer.into_merged();
        assert_eq!(merged.layers.len(), 1);
    }
}
