//! 用合成模型与内存中构造的字节级分词器测试，不需要下载模型。

use super::*;
use crate::workbench::Workbench;
use nncoss_nn::Content;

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

fn engine(device: Device) -> Result<Arc<Engine>, String> {
    let options = EngineOptions {
        model: PathBuf::from("synthetic.nncoss"),
        device,
        ..EngineOptions::default()
    };
    Engine::from_parts(
        SPEC.model(SyntheticWeights::F32),
        byte_tokenizer(),
        &options,
    )
    .map(Arc::new)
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
    let mut stream = Stream::new(
        &engine,
        |delta: Delta<'_>| {
            if !delta.text.is_empty() {
                received.push((delta.thinking, delta.text.to_string()));
            }
            true
        },
        false,
    );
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
        grounding: Default::default(),
        steps: Vec::new(),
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
        .send(&near, &greedy(0), |_| true)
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

#[test]
fn switching_models_keeps_the_conversation_and_retry_regenerates() {
    let first = engine(Device::Cpu).unwrap();
    let options = EngineOptions {
        model: PathBuf::from("other.nncoss"),
        ..EngineOptions::default()
    };
    let other_spec = SyntheticSpec {
        seed: 0xbeef,
        ..SPEC
    };
    let second = Arc::new(
        Engine::from_parts(
            other_spec.model(SyntheticWeights::F32),
            byte_tokenizer(),
            &options,
        )
        .unwrap(),
    );
    let mut conversation = first.conversation(Some("系统")).unwrap();
    assert!(matches!(
        conversation.retry(&greedy(4), |_| true),
        Err(ChatError::NoTurns)
    ));
    conversation.send("你好", &greedy(4), |_| true).unwrap();
    conversation.switch_engine(Arc::clone(&second)).unwrap();
    assert!(Arc::ptr_eq(conversation.engine(), &second));
    assert_eq!(conversation.turns().len(), 1);
    let replayed = engine_tokens(&second, &history_text(Some("系统"), conversation.turns()));
    assert_eq!(conversation.context().0, replayed);
    conversation.send("再说一遍", &greedy(4), |_| true).unwrap();
    // 重新生成：轮数不变，最后一轮的提问相同；贪心生成与第一次相同。
    let before = conversation.turns().last().unwrap().clone();
    let again = conversation.retry(&greedy(4), |_| true).unwrap().clone();
    assert_eq!(conversation.turns().len(), 2);
    assert_eq!(again.user, "再说一遍");
    assert_eq!(again.reply, before.reply);
    let transcript = conversation.transcript();
    assert!(transcript.contains("系统提示：系统"));
    assert!(transcript.contains("## 你\n\n你好") && transcript.contains("## 你\n\n再说一遍"));
    // 历史放不进新模型的上下文时留在原来的模型上。
    let mut long = first.conversation(None).unwrap();
    long.send(&"x".repeat(250), &greedy(2), |_| true).unwrap();
    let small = SyntheticSpec {
        max_context: 64,
        ..SPEC
    };
    let tiny = Arc::new(
        Engine::from_parts(
            small.model(SyntheticWeights::F32),
            byte_tokenizer(),
            &options,
        )
        .unwrap(),
    );
    assert!(long.switch_engine(tiny).is_err());
    assert!(Arc::ptr_eq(long.engine(), &first));
    long.send("还在", &greedy(2), |_| true).unwrap();
}

fn engine_tokens(engine: &Engine, text: &str) -> usize {
    engine.encode(text).unwrap().len()
}

#[test]
fn the_workbench_lists_finds_and_caches_models() {
    let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
        .join(format!("test-workbench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let tokenizer = byte_tokenizer().to_string(false).unwrap().into_bytes();
    for (directory, name) in [
        ("Alpha-0.1B", "alpha-f32"),
        ("Alpha-0.1B-int8", "alpha-int8"),
    ] {
        nncoss_nn::llm::assemble(
            Content::Bytes(SPEC.bytes()),
            Content::Bytes(tokenizer.clone()),
            Vec::new(),
            &root.join(directory).join(format!("{name}.nncoss")),
        )
        .unwrap();
    }
    std::fs::write(root.join("not-a-model.nncoss"), b"nope").unwrap();
    // 不是对话模型的模型包不列出。
    nncoss_nn::package::assemble(
        &root.join("speech.nncoss"),
        "asr",
        vec![("config.json".into(), Content::Bytes(b"{}".to_vec()))],
        Vec::new(),
    )
    .unwrap();
    let mut workbench = Workbench::new(&root, EngineOptions::default());
    let names: Vec<&str> = workbench
        .models()
        .iter()
        .map(|model| model.name.as_str())
        .collect();
    assert_eq!(names, ["alpha-f32", "alpha-int8"]);
    let model = &workbench.models()[0];
    assert_eq!(model.format(), "f32");
    assert!(model.runs_on_gpu() && model.summary().contains("f32"));
    assert!(
        workbench
            .find("ALPHA-F")
            .unwrap()
            .ends_with("alpha-f32.nncoss")
    );
    assert!(workbench.find("alpha").unwrap_err().contains("多个"));
    assert!(workbench.find("beta").is_err());
    let path = workbench.find("alpha-int8").unwrap();
    let loaded = workbench.load(&path).unwrap();
    let again = workbench.load(&path).unwrap();
    assert!(Arc::ptr_eq(&loaded, &again));
    assert_eq!(loaded.model_path(), path.as_path());
    let _ = std::fs::remove_dir_all(&root);
}

/// 上下文大一些的合成模型（字节级分词器下，工具一节就有几百个 token）。
fn roomy_engine() -> Arc<Engine> {
    let options = EngineOptions {
        model: PathBuf::from("synthetic.nncoss"),
        ..EngineOptions::default()
    };
    let spec = SyntheticSpec {
        max_context: 4096,
        ..SPEC
    };
    Arc::new(
        Engine::from_parts(
            spec.model(SyntheticWeights::F32),
            byte_tokenizer(),
            &options,
        )
        .unwrap(),
    )
}

struct Echo;

impl tools::Tool for Echo {
    fn spec(&self) -> tools::Spec {
        tools::Spec {
            name: "echo".into(),
            description: "Repeat the text.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, _context: &mut tools::Context<'_>) -> Result<String, String> {
        call.required("text").map(str::to_string)
    }
}

fn echo_toolbox() -> Toolbox {
    let mut toolbox = Toolbox::new();
    toolbox.add(Echo);
    toolbox
}

const ECHO_CALL: &str =
    "<tool_call>\n{\"name\": \"echo\", \"arguments\": {\"text\": \"嗨\"}}\n</tool_call>";

#[test]
fn tool_calls_run_inside_a_turn_and_replay_like_the_template() {
    let engine = roomy_engine();
    let toolbox = echo_toolbox();
    let mut workbench = Workbench::new("tmp/no-such-model-directory", EngineOptions::default());
    let searcher = Searcher::with_http();
    let mut conversation = engine.conversation(Some("系统")).unwrap();
    conversation
        .send("先不用工具", &greedy(3), |_| true)
        .unwrap();
    // 打开工具：按文字重放，系统提示后面是工具一节。
    conversation.set_tools(Some(&toolbox)).unwrap();
    assert!(conversation.tools_enabled());
    let system = format!("系统\n\n{}", toolbox.prompt());
    assert_eq!(
        conversation.context().0,
        engine_tokens(&engine, &history_text(Some(&system), conversation.turns()))
    );

    conversation
        .script
        .extend([ECHO_CALL.to_string(), "答案：嗨".to_string()]);
    let mut events = Vec::new();
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        greedy(0),
        |event: tools::Event<'_>| {
            events.push(match event {
                tools::Event::Delta(delta) => format!("delta {} {}", delta.call, delta.text),
                tools::Event::Call(call) => format!("call {}", call.summary()),
                tools::Event::Output(text) => format!("output {text}"),
                tools::Event::Result(_, result) => format!("result {result:?}"),
            });
            true
        },
    );
    let turn = conversation
        .send_with("说嗨", Grounding::default(), &greedy(0), &mut agent)
        .unwrap()
        .clone();
    assert_eq!(
        events,
        [
            format!("delta true {ECHO_CALL}"),
            "call echo(text=\"嗨\")".into(),
            "result Ok(\"嗨\")".into(),
            "delta false 答案：嗨".into(),
        ]
    );
    assert_eq!(turn.steps.len(), 1);
    assert_eq!(turn.steps[0].uses[0].result, Ok("嗨".into()));
    assert_eq!(turn.steps[0].visible_text(), "");
    assert_eq!(
        (turn.reply.as_str(), turn.finish),
        ("答案：嗨", Finish::Done)
    );
    assert_eq!(turn.tool_calls(), 1);

    // KV Cache 里的与按模板重放的文字相同（这一轮结尾的 <|im_end|> 留到下一轮开头）。
    let history = history_text(Some(&system), conversation.turns());
    assert!(history.ends_with(&format!(
        "<|im_start|>user\n说嗨<|im_end|>\n<|im_start|>assistant\n{NO_THINKING}{ECHO_CALL}<|im_end|>\n\
         <|im_start|>user\n<tool_response>\n嗨\n</tool_response><|im_end|>\n\
         <|im_start|>assistant\n{NO_THINKING}答案：嗨<|im_end|>\n"
    )));
    assert_eq!(
        conversation.context().0 + engine_tokens(&engine, "<|im_end|>\n"),
        engine_tokens(&engine, &history)
    );
    let mut restored = engine.conversation(Some("系统")).unwrap();
    restored.set_tools(Some(&toolbox)).unwrap();
    restored.restore(conversation.turns().to_vec()).unwrap();
    assert_eq!(restored.context().0, engine_tokens(&engine, &history));
    assert!(
        conversation
            .transcript()
            .contains("调用工具 `echo(text=\"嗨\")`：\n\n> 嗨\n")
    );

    // 关掉工具：系统提示里不再有工具一节，各轮照样保留。
    conversation.set_tools(None).unwrap();
    assert!(!conversation.tools_enabled());
    assert_eq!(conversation.turns().len(), 2);
    assert_eq!(
        conversation.context().0,
        engine_tokens(&engine, &history_text(Some("系统"), conversation.turns()))
    );
}

#[test]
fn stopping_during_a_tool_keeps_the_cache_consistent() {
    let engine = roomy_engine();
    let toolbox = echo_toolbox();
    let mut workbench = Workbench::new("tmp/no-such-model-directory", EngineOptions::default());
    let searcher = Searcher::with_http();
    let mut conversation = engine.conversation(None).unwrap();
    conversation.set_tools(Some(&toolbox)).unwrap();
    conversation.script.push_back(ECHO_CALL.to_string());
    // 工具返回结果时要求停止。
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        greedy(0),
        |event: tools::Event<'_>| !matches!(event, tools::Event::Result(..)),
    );
    let turn = conversation
        .send_with("说嗨", Grounding::default(), &greedy(0), &mut agent)
        .unwrap()
        .clone();
    assert_eq!(turn.finish, Finish::Stopped);
    assert_eq!(turn.steps.len(), 1);
    assert!(turn.reply.is_empty());
    let system = toolbox.prompt();
    let history = history_text(Some(&system), conversation.turns());
    assert_eq!(
        conversation.context().0 + engine_tokens(&engine, &conversation.pending),
        engine_tokens(&engine, &history)
    );
    // 下一轮先补上工具的结果与空的回答，之后与重放的一致。
    conversation.script.push_back("好".into());
    conversation.send("继续", &greedy(0), |_| true).unwrap();
    let history = history_text(Some(&system), conversation.turns());
    assert_eq!(
        conversation.context().0 + engine_tokens(&engine, "<|im_end|>\n"),
        engine_tokens(&engine, &history)
    );
}

#[test]
fn tool_use_stops_after_the_step_limit() {
    let engine = roomy_engine();
    let toolbox = echo_toolbox();
    let mut workbench = Workbench::new("tmp/no-such-model-directory", EngineOptions::default());
    let searcher = Searcher::with_http();
    let mut conversation = engine.conversation(None).unwrap();
    conversation.set_tools(Some(&toolbox)).unwrap();
    conversation.script.extend(std::iter::repeat_n(
        ECHO_CALL.to_string(),
        tools::MAX_STEPS + 2,
    ));
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        greedy(0),
        |_: tools::Event<'_>| true,
    );
    let turn = conversation
        .send_with("一直说嗨", Grounding::default(), &greedy(0), &mut agent)
        .unwrap()
        .clone();
    // 只执行第一次；重复的调用与超过次数的调用都交回说明，最后一次不再执行。
    assert_eq!(turn.steps.len(), tools::MAX_STEPS + 1);
    assert_eq!(turn.steps[0].uses[0].result, Ok("嗨".into()));
    assert_eq!(
        turn.steps[1].uses[0].result,
        Err(tools::REPEATED.to_string())
    );
    assert_eq!(
        turn.steps[tools::MAX_STEPS].uses[0].result,
        Err(tools::LIMIT.to_string())
    );
    assert_eq!(turn.reply, ECHO_CALL);
    assert!(conversation.script.is_empty());
    // 漏写了 <tool_call> 的调用照样执行；不认识的工具名不算调用。
    conversation.script.extend([
        "{\"name\": \"echo\", \"arguments\": {\"text\": \"嗨\"}}".to_string(),
        "{\"name\": \"other\", \"arguments\": {}}".to_string(),
    ]);
    let bare = conversation
        .send_with("嗨", Grounding::default(), &greedy(0), &mut agent)
        .unwrap()
        .clone();
    assert_eq!(bare.tool_calls(), 1);
    assert_eq!(bare.steps[0].visible_text(), "");
    assert!(bare.reply.contains("other"));
    // 没打开工具时，调用的原文就是回答。
    conversation.set_tools(None).unwrap();
    conversation.script.push_back(ECHO_CALL.to_string());
    let plain = conversation
        .send("再说", &greedy(0), |_| true)
        .unwrap()
        .clone();
    assert!(plain.steps.is_empty());
    assert_eq!(plain.reply, ECHO_CALL);
}
