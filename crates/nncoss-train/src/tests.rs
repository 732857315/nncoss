//! 用合成模型检查训练：前向与推理一致、梯度与数值差分一致、LoRA 并入后不变、能学会小数据。

use std::sync::Arc;

use nncoss_llm::synthetic::{SyntheticSpec, SyntheticWeights};
use nncoss_llm::{Model, RopeMode, Session};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

use super::*;
use crate::network::{logits, run};
use crate::params::Random;

const SPEC: SyntheticSpec = SyntheticSpec {
    vocab: 61,
    hidden: 32,
    intermediate: 48,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    max_context: 64,
    tied: true,
    qkv_bias: false,
    qk_norm: true,
    rope_mode: RopeMode::HalfSplit,
    rope_theta: 10_000.0,
    seed: 0x7a11,
};

fn variants() -> Vec<SyntheticSpec> {
    vec![
        SPEC,
        SyntheticSpec {
            tied: false,
            qkv_bias: true,
            qk_norm: false,
            rope_mode: RopeMode::Interleaved,
            kv_heads: 4,
            seed: 0xbeef,
            ..SPEC
        },
    ]
}

fn tokens(count: usize, seed: u64) -> Vec<u32> {
    let mut random = Random::new(seed);
    (0..count)
        .map(|_| random.below(SPEC.vocab) as u32)
        .collect()
}

fn batch(lengths: &[usize]) -> Batch {
    let mut batch = Batch::default();
    for (index, length) in lengths.iter().enumerate() {
        let tokens = tokens(*length, 11 + index as u64);
        let mut weights = vec![1.0; *length];
        // 有的位置不计入损失。
        weights[length / 2] = 0.0;
        batch.push(&tokens, &weights);
    }
    batch
}

#[test]
fn training_logits_match_inference() {
    for spec in variants() {
        let model = Arc::new(spec.model(SyntheticWeights::F32));
        let params = Params::from_model(&model);
        let sequence = tokens(12, 5);
        let mut batch = Batch::default();
        batch.push(&sequence, &vec![1.0; sequence.len()]);
        // 最后一个 token 也要有 logits：补一个占位的目标。
        batch.tokens.push(*sequence.last().unwrap());
        batch.targets.push(0);
        batch.weights.push(0.0);
        batch.segments[0].1 += 1;
        let rope = Rope::new(&params.config, 32);
        let trained = logits(&params, None, &batch, &rope);
        let vocab = spec.vocab;
        let mut session = Session::new(Arc::clone(&model), 0).unwrap();
        for (position, token) in sequence.iter().enumerate() {
            if position == 0 {
                session.prefill(&[*token]).unwrap();
            } else {
                session.decode(*token).unwrap();
            }
            let expected = session.last_logits().unwrap();
            let row = &trained[position * vocab..(position + 1) * vocab];
            let error = row
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(error < 2e-4, "{spec:?} 位置 {position}：误差 {error}");
        }
    }
}

/// 平均损失。
fn mean_loss(params: &Params, lora: Option<&Lora>, batch: &Batch, rope: &Rope) -> f64 {
    run(params, lora, batch, rope, 1.0, Gradients::default()).mean()
}

/// 沿随机方向比较解析梯度与中心差分：返回最大的相对误差。
fn check_direction(
    analytic: &[f32],
    mut perturb: impl FnMut(&[f32]) -> f64,
    length: usize,
    seed: u64,
) -> f64 {
    let mut random = Random::new(seed);
    let direction: Vec<f32> = (0..length).map(|_| random.uniform() * 2.0 - 1.0).collect();
    let epsilon = 1e-2f32;
    let scaled: Vec<f32> = direction.iter().map(|value| value * epsilon).collect();
    let negative: Vec<f32> = scaled.iter().map(|value| -value).collect();
    let numeric = (perturb(&scaled) - perturb(&negative)) / (2.0 * f64::from(epsilon));
    let exact: f64 = analytic
        .iter()
        .zip(&direction)
        .map(|(g, d)| f64::from(*g) * f64::from(*d))
        .sum();
    (numeric - exact).abs() / exact.abs().max(numeric.abs()).max(1e-3)
}

#[test]
fn full_gradients_match_finite_differences() {
    for spec in variants() {
        let model = spec.model(SyntheticWeights::F32);
        let params = Params::from_model(&model);
        let batch = batch(&[9, 6]);
        let rope = Rope::new(&params.config, 16);
        let mut grads = params.zeros_like();
        let loss = run(
            &params,
            None,
            &batch,
            &rope,
            batch.weight() as f32,
            Gradients {
                params: Some(&mut grads),
                lora: None,
            },
        );
        assert!(loss.mean() > 0.0);
        let analytic: Vec<Vec<f32>> = grads
            .tensors()
            .iter()
            .map(|tensor| tensor.to_vec())
            .collect();
        for (index, gradient) in analytic.iter().enumerate() {
            let error = check_direction(
                gradient,
                |delta| {
                    let mut moved = params.clone();
                    for (value, change) in moved.tensors_mut()[index].iter_mut().zip(delta) {
                        *value += change;
                    }
                    mean_loss(&moved, None, &batch, &rope)
                },
                gradient.len(),
                index as u64 + 1,
            );
            assert!(error < 2e-2, "{spec:?} 张量 {index}：相对误差 {error}");
        }
    }
}

#[test]
fn lora_gradients_match_finite_differences_and_merge_exactly() {
    for spec in variants() {
        let model = spec.model(SyntheticWeights::F32);
        let params = Params::from_model(&model);
        let mut lora = Lora::new(&params.config, 3, 6.0, &[true; 7], 9);
        // B 不为零，适配器才有作用（新建时 B 为零）。
        let mut random = Random::new(3);
        for adapter in lora.layers.iter_mut().flatten().flatten() {
            for value in &mut adapter.b {
                *value = (random.uniform() - 0.5) * 0.2;
            }
        }
        let batch = batch(&[8, 5]);
        let rope = Rope::new(&params.config, 16);
        let mut grads = lora.zeros_like();
        run(
            &params,
            Some(&lora),
            &batch,
            &rope,
            batch.weight() as f32,
            Gradients {
                params: None,
                lora: Some(&mut grads),
            },
        );
        let analytic: Vec<Vec<f32>> = grads
            .tensors()
            .iter()
            .map(|tensor| tensor.to_vec())
            .collect();
        assert_eq!(analytic.len(), 2 * 7 * spec.layers);
        for (index, gradient) in analytic.iter().enumerate() {
            let error = check_direction(
                gradient,
                |delta| {
                    let mut moved = lora.clone();
                    for (value, change) in moved.tensors_mut()[index].iter_mut().zip(delta) {
                        *value += change;
                    }
                    mean_loss(&params, Some(&moved), &batch, &rope)
                },
                gradient.len(),
                index as u64 + 100,
            );
            assert!(error < 2e-2, "{spec:?} LoRA 张量 {index}：相对误差 {error}");
        }
        // 并入权重后，模型的输出与带适配器时相同。
        let mut merged = params.clone();
        lora.merge_into(&mut merged);
        let with = logits(&params, Some(&lora), &batch, &rope);
        let without = logits(&merged, None, &batch, &rope);
        let error = with
            .iter()
            .zip(&without)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error < 1e-4, "并入后误差 {error}");
    }
}

#[test]
fn a_new_model_learns_a_repeated_sequence() {
    let shape = Shape {
        hidden: 32,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        intermediate: 64,
    };
    let params = Params::init(shape.config(SPEC.vocab, 64), 1);
    let pattern: Vec<u32> = (0..24).map(|index| (index * 7 % 13) as u32 + 3).collect();
    let examples = vec![Example {
        weights: vec![1.0; pattern.len()],
        tokens: pattern,
    }];
    let options = TrainOptions {
        method: Method::Full,
        batch: 1,
        learning_rate: 1e-2,
        warmup: 5,
        steps: 80,
        ..TrainOptions::default()
    };
    let mut trainer = Trainer::new(params, options, 32);
    let first = trainer.evaluate(&examples).mean();
    let references: Vec<&Example> = examples.iter().collect();
    for _ in 0..80 {
        trainer.train_step(&references);
    }
    let last = trainer.evaluate(&examples);
    assert!(first > 3.0, "{first}");
    assert!(last.mean() < 0.3, "{first} → {}", last.mean());
    assert!(last.accuracy() > 0.95);
}

#[test]
fn lora_training_lowers_the_loss_and_saves_a_loadable_model() {
    let model = SPEC.model(SyntheticWeights::F32);
    let params = Params::from_model(&model);
    let examples: Vec<Example> = (0..4)
        .map(|index| {
            let tokens: Vec<u32> = (0..16)
                .map(|position| ((position + index) % 5) as u32 + 1)
                .collect();
            Example {
                weights: vec![1.0; tokens.len()],
                tokens,
            }
        })
        .collect();
    let options = TrainOptions {
        batch: 4,
        rows: 20,
        learning_rate: 1e-2,
        warmup: 2,
        steps: 40,
        ..TrainOptions::default()
    };
    let mut trainer = Trainer::new(params.clone(), options, 32);
    let before = trainer.evaluate(&examples).mean();
    let references: Vec<&Example> = examples.iter().collect();
    for _ in 0..40 {
        let report = trainer.train_step(&references);
        // rows 为 20：每条样本单独一次前向，梯度累加。
        assert_eq!(report.tokens, 60);
    }
    let after = trainer.evaluate(&examples).mean();
    assert!(after < before * 0.5, "{before} → {after}");
    // 原模型没有变。
    assert_eq!(trainer.params(), &params);
    // 写出、读回：与并入 LoRA 的权重相同，推理也能加载。
    let merged = trainer.merged();
    let mut bytes = Vec::new();
    merged
        .write(nncoss_llm::export::WritePrecision::F32, &mut bytes)
        .unwrap();
    let loaded = Model::from_bytes(&bytes).unwrap();
    assert_eq!(Params::from_model(&loaded), merged);
}

#[test]
fn params_from_quantized_models_are_dequantized() {
    let int8 = SPEC.model(SyntheticWeights::Int8 {
        block: 32,
        embeddings: nncoss_llm::synthetic::SyntheticEmbeddings::Bf16,
    });
    let params = Params::from_model(&int8);
    assert!(!params.config.int8 && !params.config.bf16_embeddings);
    let original = Params::from_model(&SPEC.model(SyntheticWeights::F32));
    // INT8 还原后与原来的 f32 相差在量化误差以内。
    for (a, b) in params.tensors().iter().zip(original.tensors()) {
        let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let error = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error <= scale / 64.0 + 1e-6, "{error} {scale}");
    }
}

const SPECIALS: [&str; 5] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
];

/// 每个字节一个 token，另有 Qwen 的特殊 token。
fn byte_tokenizer() -> Tokenizer {
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocab: Vocab = alphabet
        .iter()
        .enumerate()
        .map(|(index, character)| (character.to_string(), index as u32))
        .collect();
    let model = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let specials: Vec<AddedToken> = SPECIALS
        .iter()
        .map(|token| AddedToken::from(*token, true))
        .collect();
    tokenizer.add_special_tokens(&specials);
    tokenizer
}

#[test]
fn chat_data_trains_only_the_assistant_replies() {
    let tokenizer = byte_tokenizer();
    let lines = concat!(
        r#"{"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}]}"#,
        "\n\n",
        r#"{"instruction": "翻译", "input": "hi", "output": "你好"}"#,
        "\n",
        r#"{"text": "abc"}"#,
        "\n"
    );
    let examples = data::chat_examples(lines, &tokenizer, 512).unwrap();
    assert_eq!(examples.len(), 3);
    let decode = |example: &Example, trained: bool| -> String {
        let ids: Vec<u32> = example
            .tokens
            .iter()
            .zip(&example.weights)
            .filter(|(_, weight)| (**weight != 0.0) == trained)
            .map(|(token, _)| *token)
            .collect();
        tokenizer.decode(&ids, false).unwrap()
    };
    assert_eq!(decode(&examples[0], true), "答<|im_end|>");
    assert_eq!(
        decode(&examples[0], false),
        format!(
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n问<|im_end|>\n<|im_start|>assistant\n{}\n",
            data::NO_THINKING
        )
    );
    assert!(decode(&examples[1], false).contains("翻译\n\nhi"));
    assert_eq!(decode(&examples[1], true), "你好<|im_end|>");
    assert_eq!(examples[2].trained(), 2);
    // 截断到 length + 1 个 token；只剩提示时丢掉。
    let short = data::chat_examples(lines, &tokenizer, 10).unwrap();
    assert!(short.iter().all(|example| example.tokens.len() <= 11));
    for bad in [
        "不是 JSON",
        r#"{"messages": []}"#,
        r#"{"messages": [{"role": "tool", "content": "x"}]}"#,
        r#"{"a": 1}"#,
    ] {
        assert!(data::chat_examples(bad, &tokenizer, 64).is_err(), "{bad}");
    }
    // 纯文本切成相邻错开 length 个的片段。
    let text = data::text_examples("abcdefghij", &tokenizer, 4).unwrap();
    assert_eq!(
        text.iter()
            .map(|example| example.tokens.len())
            .collect::<Vec<_>>(),
        [5, 5, 2]
    );
}

#[test]
fn micro_batches_respect_the_row_budget_and_sampling_covers_every_example() {
    let examples: Vec<Example> = [5, 9, 3, 30]
        .iter()
        .map(|length| Example {
            tokens: vec![1; *length],
            weights: vec![1.0; *length],
        })
        .collect();
    let references: Vec<&Example> = examples.iter().collect();
    let batches = micro_batches(&references, 12, 20);
    // 4+8 行一批，2 行一批，最长的截到 20 行单独一批。
    assert_eq!(
        batches.iter().map(Batch::rows).collect::<Vec<_>>(),
        [12, 2, 20]
    );
    assert_eq!(batches[0].segments, [(0, 4), (4, 8)]);
    let mut sampler = Sampler::new(5, 1);
    let mut seen: Vec<usize> = (0..5).flat_map(|_| sampler.take(1)).collect();
    seen.sort_unstable();
    assert_eq!(seen, [0, 1, 2, 3, 4]);
    assert_eq!(sampler.take(3).len(), 3);
    assert_eq!(sampler.epoch, 1);
}

#[test]
fn checkpoint_save_and_resume_matches_uninterrupted_training() {
    let model = SPEC.model(SyntheticWeights::F32);
    let base_params = Params::from_model(&model);
    let examples: Vec<Example> = (0..6)
        .map(|index| {
            let tokens: Vec<u32> = (0..12)
                .map(|position| ((position * 3 + index) % 11) as u32 + 1)
                .collect();
            Example {
                weights: vec![1.0; tokens.len()],
                tokens,
            }
        })
        .collect();
    let root = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tmp/test-train-ckpt"
    ));

    for (tag, method) in [
        ("full", Method::Full),
        (
            "lora",
            Method::Lora {
                rank: 3,
                alpha: 6.0,
                targets: [true, false, true, false, true, false, false],
            },
        ),
    ] {
        let options = TrainOptions {
            method,
            batch: 2,
            rows: 32,
            learning_rate: 5e-3,
            warmup: 2,
            steps: 6,
            ..TrainOptions::default()
        };
        // 连续训练 6 步。
        let mut continuous = Trainer::new(base_params.clone(), options, 32);
        let mut continuous_sampler = Sampler::new(examples.len(), options.seed);
        for _ in 0..6 {
            let chosen: Vec<&Example> = continuous_sampler
                .take(options.batch)
                .into_iter()
                .map(|i| &examples[i])
                .collect();
            continuous.train_step(&chosen);
        }

        // 先训 3 步 → 保存断点 → 新建 Trainer 恢复 → 再训 3 步。
        let dir = root.join(tag);
        let _ = std::fs::remove_dir_all(&dir);
        let mut first_half = Trainer::new(base_params.clone(), options, 32);
        let mut first_sampler = Sampler::new(examples.len(), options.seed);
        for _ in 0..3 {
            let chosen: Vec<&Example> = first_sampler
                .take(options.batch)
                .into_iter()
                .map(|i| &examples[i])
                .collect();
            first_half.train_step(&chosen);
        }
        let extra = serde_json::json!({"note": tag});
        first_half
            .save_checkpoint(&dir, &first_sampler, &extra)
            .unwrap();

        let mut resumed = Trainer::new(base_params.clone(), options, 32);
        let (mut resumed_sampler, restored_extra) = resumed.load_checkpoint(&dir).unwrap();
        assert_eq!(restored_extra["note"], tag);
        assert_eq!(resumed.steps_done(), 3);
        for _ in 3..6 {
            let chosen: Vec<&Example> = resumed_sampler
                .take(options.batch)
                .into_iter()
                .map(|i| &examples[i])
                .collect();
            resumed.train_step(&chosen);
        }

        assert_eq!(resumed.merged(), continuous.merged());
        assert_eq!(resumed.evaluate(&examples), continuous.evaluate(&examples));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn val_split_is_deterministic_and_disjoint() {
    let examples: Vec<Example> = (0..10)
        .map(|i| Example {
            tokens: vec![i as u32, (i + 1) as u32],
            weights: vec![1.0, 1.0],
        })
        .collect();
    let (t1, v1) = data::split(examples.clone(), 0.2, 42).unwrap();
    let (t2, v2) = data::split(examples, 0.2, 42).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(v1, v2);
    assert_eq!(t1.len(), 8);
    assert_eq!(v1.len(), 2);
    for item in &v1 {
        assert!(!t1.contains(item));
    }
    assert!(data::split(t1, 0.0, 42).is_err());
}

#[test]
fn llama3_chat_template_trains_only_assistant_replies() {
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocab: Vocab = alphabet
        .iter()
        .enumerate()
        .map(|(index, character)| (character.to_string(), index as u32))
        .collect();
    let model = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let specials: Vec<AddedToken> = [
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]
    .iter()
    .map(|token| AddedToken::from(*token, true))
    .collect();
    tokenizer.add_special_tokens(&specials);

    let line = r#"{"prompt": "hi", "response": "hello"}"#;
    let examples = data::chat_examples(line, &tokenizer, 256).unwrap();
    assert_eq!(examples.len(), 1);
    let trained_ids: Vec<u32> = examples[0]
        .tokens
        .iter()
        .zip(&examples[0].weights)
        .filter(|(_, w)| **w != 0.0)
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(
        tokenizer.decode(&trained_ids, false).unwrap(),
        "hello<|eot_id|>"
    );
}
