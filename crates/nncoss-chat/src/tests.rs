//! 用合成模型与内存中构造的字节级分词器测试，不需要下载模型。

use super::*;

use nncoss_llm::RopeMode;
use nncoss_llm::synthetic::{SyntheticSpec, SyntheticWeights};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

const SPECIALS: [&str; 5] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
];

/// 每个字节一个 token（256 个，没有合并规则），另有 Qwen 的特殊 token：共 261 个。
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

const SPEC: SyntheticSpec = SyntheticSpec {
    vocab: 261,
    hidden: 128,
    intermediate: 256,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    max_context: 320,
    tied: true,
    qkv_bias: false,
    qk_norm: true,
    rope_mode: RopeMode::HalfSplit,
    rope_theta: 10_000.0,
    seed: 0x5eed,
};

fn engine(device: Device) -> Result<Engine, String> {
    let options = EngineOptions {
        model: PathBuf::from("synthetic.nncossllm"),
        device,
        ..EngineOptions::default()
    };
    Engine::from_parts(
        SPEC.model(SyntheticWeights::F32),
        byte_tokenizer(),
        &options,
    )
}

fn greedy(max_new_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens,
        sampling: SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        },
        ..GenerationOptions::default()
    }
}

#[test]
fn detokenizer_waits_for_whole_characters_and_trims_the_start() {
    let tokenizer = byte_tokenizer();
    let text = "  你好，world";
    let ids = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    // 每个字节一个 token：中文字符要 3 个 token 才完整。
    assert_eq!(ids.len(), text.len());
    let mut detokenizer = Detokenizer::default();
    let mut deltas = Vec::new();
    for id in ids {
        let delta = detokenizer.push(&tokenizer, id).unwrap();
        assert!(!delta.contains('\u{FFFD}'), "{delta:?}");
        if !delta.is_empty() {
            deltas.push(delta);
        }
    }
    assert!(detokenizer.finish(&tokenizer).unwrap().is_empty());
    assert_eq!(deltas.concat(), "你好，world");
    assert_eq!(&deltas[..3], ["你", "好", "，"]);
    assert_eq!(detokenizer.text, "你好，world");
}

#[test]
fn thinking_and_answer_are_streamed_separately() {
    let engine = engine(Device::Cpu).unwrap();
    let tokenizer = engine.tokenizer();
    let id = |token: &str| tokenizer.token_to_id(token).unwrap();
    let bytes = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let mut received = Vec::new();
    let mut stream = Stream::new(&engine, |delta: Delta<'_>| {
        if !delta.text.is_empty() {
            received.push((delta.thinking, delta.text.to_string()));
        }
        true
    });
    let started = Instant::now();
    let mut tokens = vec![id("<think>")];
    tokens.extend(bytes("\n想一想"));
    tokens.push(id("</think>"));
    tokens.extend(bytes("\n\n答案"));
    for token in tokens {
        assert!(stream.push(token, started));
    }
    let (thinking, answer, first, stopped) = stream.finish().unwrap();
    assert_eq!((thinking.as_str(), answer.as_str()), ("想一想", "答案"));
    assert!(first.is_some() && !stopped);
    let thought: String = received
        .iter()
        .filter(|(thinking, _)| *thinking)
        .map(|(_, text)| text.as_str())
        .collect();
    let said: String = received
        .iter()
        .filter(|(thinking, _)| !*thinking)
        .map(|(_, text)| text.as_str())
        .collect();
    assert_eq!((thought.as_str(), said.as_str()), ("想一想", "答案"));
}

#[test]
fn conversation_keeps_its_cache_across_turns_and_stops_on_request() {
    let engine = engine(Device::Cpu).unwrap();
    let mut conversation = engine.conversation(Some("系统")).unwrap();
    let first = conversation
        .send("你好", &greedy(6), |_| true)
        .unwrap()
        .clone();
    let expected = engine
        .encode(&format!(
            "<|im_start|>system\n系统<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n{NO_THINKING}"
        ))
        .unwrap()
        .len();
    assert_eq!(first.stats.prompt_tokens, expected);
    assert!(first.stats.generated_tokens <= 6);
    assert_eq!(
        conversation.context().0,
        expected + first.stats.generated_tokens
    );
    // 第二轮只 prefill 上一轮的结尾与新的提问；第 3 个 token 之后停止。
    let mut calls = 0;
    let second = conversation
        .send("再说一遍", &greedy(20), |_| {
            calls += 1;
            calls < 3
        })
        .unwrap()
        .clone();
    let continuation = engine
        .encode(&format!(
            "<|im_end|>\n<|im_start|>user\n再说一遍<|im_end|>\n<|im_start|>assistant\n{NO_THINKING}"
        ))
        .unwrap()
        .len();
    assert_eq!(second.stats.prompt_tokens, continuation);
    if second.finish == Finish::Stopped {
        assert_eq!(second.stats.generated_tokens, 3);
    }
    assert_eq!(
        conversation.context().0,
        expected + first.stats.generated_tokens + continuation + second.stats.generated_tokens
    );
    assert_eq!(conversation.turns().len(), 2);
    conversation.reset().unwrap();
    assert_eq!(conversation.context().0, 0);
    assert!(conversation.turns().is_empty());
    assert_eq!(conversation.system(), Some("系统"));
}

#[test]
fn restored_conversations_continue_like_the_original() {
    let engine = engine(Device::Cpu).unwrap();
    let mut original = engine.conversation(None).unwrap();
    original.send("你好", &greedy(6), |_| true).unwrap();
    let saved = original.turns().to_vec();
    let mut restored = engine.conversation(None).unwrap();
    restored.restore(saved.clone()).unwrap();
    assert_eq!(restored.turns().len(), 1);
    assert_eq!(restored.turns()[0].user, "你好");
    // 重放的是文字：会话里是整段历史（含这一轮结尾的 <|im_end|>），之后照常接着说。
    let replayed = engine.encode(&history_text(None, &saved)).unwrap().len();
    assert_eq!(restored.context().0, replayed);
    restored.send("然后呢", &greedy(6), |_| true).unwrap();
    assert_eq!(restored.turns().len(), 2);
    let too_long = vec![Turn {
        user: "x".repeat(400),
        thinking: String::new(),
        reply: String::new(),
        stats: Stats::default(),
        finish: Finish::Done,
    }];
    assert!(restored.restore(too_long).is_err());
    assert!(restored.turns().is_empty());
    assert_eq!(restored.context().0, 0);
}

#[test]
fn full_context_is_reported_and_replies_are_capped() {
    let engine = engine(Device::Cpu).unwrap();
    let mut conversation = engine.conversation(None).unwrap();
    let long = "x".repeat(400);
    assert!(matches!(
        conversation.send(&long, &greedy(8), |_| true),
        Err(ChatError::ContextFull { .. })
    ));
    assert_eq!(conversation.context().0, 0);
    assert!(conversation.turns().is_empty());
    // 剩下的位置不够 max_new_tokens 时，回复在上下文的上限前结束。
    let near = "y".repeat(280);
    let turn = conversation
        .send(&near, &greedy(1000), |_| true)
        .unwrap()
        .clone();
    let (used, capacity) = conversation.context();
    assert!(used + 2 <= capacity, "{used} {capacity}");
    assert!(turn.finish != Finish::Stopped);
}

/// CPU 与 GPU 的 logits 逐位相同，贪心生成的回复也相同。没有 Vulkan 时跳过；
/// NNCOSS_GPU_REQUIRED=1 时改为失败。
#[test]
fn gpu_conversation_matches_the_cpu() {
    let gpu = match engine(Device::Gpu) {
        Ok(engine) => engine,
        Err(error) if std::env::var_os("NNCOSS_GPU_REQUIRED").is_some_and(|value| value == "1") => {
            panic!("NNCOSS_GPU_REQUIRED=1 但 GPU 不可用：{error}")
        }
        Err(error) => {
            eprintln!("跳过：{error}");
            return;
        }
    };
    let cpu = engine(Device::Cpu).unwrap();
    let mut on_gpu = gpu.conversation(Some("系统")).unwrap();
    let mut on_cpu = cpu.conversation(Some("系统")).unwrap();
    for prompt in ["你好", "再说一遍"] {
        let expected = on_cpu.send(prompt, &greedy(12), |_| true).unwrap().clone();
        let actual = on_gpu.send(prompt, &greedy(12), |_| true).unwrap().clone();
        assert_eq!(actual.reply, expected.reply);
        assert_eq!(
            actual.stats.generated_tokens,
            expected.stats.generated_tokens
        );
        assert_eq!(on_gpu.context().0, on_cpu.context().0);
    }
}
