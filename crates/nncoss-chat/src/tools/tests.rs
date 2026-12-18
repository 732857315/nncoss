use super::*;
use crate::EngineOptions;

#[test]
fn tool_calls_are_parsed_leniently() {
    let text = "我来算一下。\n<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"6*7\"}}\n</tool_call>\
                <tool_call>{\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\": \\\"长城\\\"}\"}</tool_call>\
                <tool_call>好的 {\"name\": \"open_page\", \"parameters\": {\"url\": \"https://a.b\"}} 。</tool_call>\
                <tool_call>{\"arguments\": {}}</tool_call><tool_call>{\"name\": \"list_models\"";
    let calls = parse_calls(text);
    assert_eq!(calls.len(), 5);
    assert_eq!(calls[0].name, "calculate");
    assert_eq!(calls[0].text("expression"), Some("6*7"));
    // 参数写成 JSON 字符串时解开。
    assert_eq!(calls[1].name, "web_search");
    assert_eq!(calls[1].required("query"), Ok("长城"));
    // JSON 前后多出的字与 parameters 的写法。
    assert_eq!(calls[2].name, "open_page");
    assert_eq!(calls[2].text("url"), Some("https://a.b"));
    // 没有名字、没有闭合（JSON 也不完整）的都是无效的调用。
    assert!(calls[3].name.is_empty());
    assert!(calls[4].name.is_empty());
    assert!(calls[4].summary().starts_with("无效的工具调用"));
    assert!(calls[0].required("missing").is_err());
    assert_eq!(strip_calls(text), "我来算一下。");
    // 漏写 <tool_call> 时，整个回答是一个调用（可以在代码块里）才算。
    let bare = bare_call(
        "```json\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"1+1\"}}\n```",
    );
    assert_eq!(bare.map(|call| call.name), Some("calculate".into()));
    assert!(bare_call("{\"name\": \"calculate\", \"arguments\": {}}").is_some());
    assert!(bare_call("结果是 {\"name\": \"x\", \"arguments\": {}}").is_none());
    assert!(bare_call("{\"name\": \"x\", \"arguments\": \"不是对象\"}").is_none());
    assert!(bare_call("{\"a\": 1}").is_none());
    assert!(parse_calls("没有调用").is_empty());
}

#[test]
fn summaries_and_responses_follow_the_template() {
    let call = ToolCall::new(
        "ask_model",
        json!({"model": "qwen3-1.7b", "prompt": "写一首诗", "n": 2}),
    );
    assert_eq!(
        call.raw,
        "{\"name\": \"ask_model\", \"arguments\": {\"model\": \"qwen3-1.7b\", \"prompt\": \"写一首诗\", \"n\": 2}}"
    );
    assert_eq!(
        call.summary(),
        "ask_model(model=\"qwen3-1.7b\", prompt=\"写一首诗\", n=2)"
    );
    let uses = [
        ToolUse {
            call: call.clone(),
            result: Ok("诗".into()),
        },
        ToolUse {
            call,
            result: Err("没有这个模型".into()),
        },
    ];
    assert_eq!(
        responses_text(&uses),
        "<|im_start|>user\n<tool_response>\n诗\n</tool_response>\n<tool_response>\nError: 没有这个模型\n</tool_response><|im_end|>\n"
    );
    let llama = responses_text_for(ChatFormat::Llama3, &uses);
    assert!(
        llama.starts_with("<|start_header_id|>user<|end_header_id|>\n\n")
            && llama.ends_with("<|eot_id|>")
    );
    let mistral = responses_text_for(ChatFormat::Mistral, &uses);
    assert!(mistral.starts_with("[INST] ") && mistral.ends_with(" [/INST]"));
    let raw = responses_text_for(ChatFormat::Raw, &uses);
    assert!(raw.starts_with("User:\n") && !raw.contains("<|im_start|>"));
    assert_eq!(truncate("一二三四", 2), "一二…");
    assert_eq!(truncate("一二", 2), "一二");
}

struct Echo;

impl Tool for Echo {
    fn spec(&self) -> Spec {
        Spec {
            name: "echo".into(),
            description: "Repeat the text.".into(),
            parameters: json!({
                "type": "object",
                "properties": {"text": {"type": "string", "description": "文字"}},
                "required": ["text"],
            }),
        }
    }

    fn call(&self, call: &ToolCall, context: &mut Context<'_>) -> Result<String, String> {
        let text = call.required("text")?;
        (context.progress)(text);
        Ok(text.repeat(4000))
    }
}

#[test]
fn the_prompt_matches_the_qwen3_template() {
    let mut toolbox = Toolbox::new();
    toolbox.add(Echo);
    // Qwen3 tokenizer_config.json 的模板对 tools=[{"type": "function", "function": {...}}] 的输出。
    assert_eq!(
        toolbox.prompt(),
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\
         {\"type\": \"function\", \"function\": {\"name\": \"echo\", \"description\": \"Repeat the text.\", \
         \"parameters\": {\"type\": \"object\", \"properties\": {\"text\": {\"type\": \"string\", \"description\": \"文字\"}}, \
         \"required\": [\"text\"]}}}\n</tools>\n\n\
         For each function call, return a json object with function name and arguments within \
         <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
    );
    assert_eq!(toolbox.names(), ["echo"]);
}

fn workbench() -> Workbench {
    Workbench::new("tmp/no-such-model-directory", EngineOptions::default())
}

#[test]
fn the_agent_runs_tools_reports_events_and_truncates_results() {
    let mut toolbox = Toolbox::new();
    toolbox.add(Echo);
    toolbox.add(Calculate);
    let mut workbench = workbench();
    let searcher = Searcher::with_http();
    let mut events = Vec::new();
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        GenerationOptions::default(),
        |event: Event<'_>| {
            events.push(match event {
                Event::Delta(delta) => format!("delta {}", delta.text),
                Event::Call(call) => format!("call {}", call.name),
                Event::Output(text) => format!("output {text}"),
                Event::Result(_, result) => format!("result {}", result.is_ok()),
            });
            true
        },
    );
    let echoed = agent
        .call(&ToolCall::new("echo", json!({"text": "嗨"})))
        .unwrap();
    assert!(echoed.starts_with("嗨嗨"));
    assert!(echoed.ends_with(&format!("只保留前 {RESULT_CHARS} 个字符）")));
    assert_eq!(
        agent.call(&ToolCall::new("calculate", json!({"expression": "2^64"}))),
        Ok("2^64 = 18446744073709551616".into())
    );
    let unknown = agent.call(&ToolCall::new("nothing", json!({})));
    assert!(
        unknown
            .unwrap_err()
            .contains("available tools: echo, calculate")
    );
    let invalid = parse_calls("<tool_call>不是 JSON</tool_call>").remove(0);
    assert!(agent.call(&invalid).is_err());
    assert!(!agent.stopped());
    assert_eq!(
        events[..3],
        ["call echo", "output 嗨", "result true"].map(String::from)
    );
    assert_eq!(events.len(), 3 + 2 + 2 + 2);
}

#[test]
fn a_stop_request_ends_tool_use() {
    let mut toolbox = Toolbox::new();
    toolbox.add(Echo);
    let mut workbench = workbench();
    let searcher = Searcher::with_http();
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        GenerationOptions::default(),
        |event: Event<'_>| !matches!(event, Event::Output(_)),
    );
    assert!(
        agent
            .call(&ToolCall::new("echo", json!({"text": "a"})))
            .is_ok()
    );
    assert!(agent.stopped());
    assert!(
        agent
            .call(&ToolCall::new("echo", json!({"text": "b"})))
            .is_err()
    );
}

#[test]
fn the_standard_tools_need_their_arguments() {
    let mut workbench = workbench();
    let toolbox = Toolbox::standard(&workbench);
    assert_eq!(
        toolbox.names(),
        [
            "list_models",
            "ask_model",
            "web_search",
            "open_page",
            "calculate",
            "current_time"
        ]
    );
    let searcher = Searcher::with_http();
    let mut agent = Agent::new(
        &toolbox,
        &mut workbench,
        &searcher,
        GenerationOptions::default(),
        |_: Event<'_>| true,
    );
    let now = agent
        .call(&ToolCall::new("current_time", json!({})))
        .unwrap();
    assert!(now.contains('T') && now.contains("Z ("), "{now}");
    for (name, missing) in [
        ("ask_model", "model"),
        ("web_search", "query"),
        ("open_page", "url"),
        ("calculate", "expression"),
    ] {
        let error = agent.call(&ToolCall::new(name, json!({}))).unwrap_err();
        assert!(error.contains(missing), "{name}: {error}");
    }
    // 不访问本机与局域网（不发请求就拒绝）。
    let local = agent.call(&ToolCall::new(
        "open_page",
        json!({"url": "http://192.168.1.1/"}),
    ));
    assert!(local.unwrap_err().contains("公网"));
    assert!(
        agent
            .call(&ToolCall::new(
                "ask_model",
                json!({"model": "无", "prompt": "你好"})
            ))
            .unwrap_err()
            .contains("没有名为")
    );
    assert!(
        agent
            .call(&ToolCall::new("list_models", json!({})))
            .is_err()
    );
}

#[test]
fn the_calculator_is_exact_for_integers() {
    for (expression, expected) in [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("2^10", "1024"),
        ("2**3**2", "512"),
        ("-2^2", "-4"),
        ("2^-1", "0.5"),
        ("123456789 * 987654321", "121932631112635269"),
        ("2^100", "1267650600228229401496703205376"),
        ("20!", "2432902008176640000"),
        ("10 / 4", "2.5"),
        ("12 / 4", "3"),
        ("17 % 5", "2"),
        ("1_000_000 × 3", "3000000"),
        ("（1＋2）÷ 3", "1"),
        ("sqrt(2)", "1.41421356237"),
        ("sin(pi / 6)", "0.5"),
        ("0.1 + 0.2", "0.3"),
        ("1e3 + 1", "1001"),
        ("max(3, 7.5, -1)", "7.5"),
        ("abs(-5)", "5"),
        ("round(2.6)", "3"),
        ("log10(1000)", "3"),
        ("2^0.5 * 2^0.5", "2"),
        ("1e20 * 3", "3e20"),
        ("1 / 3e7", "3.33333333333e-8"),
        ("3^200", "2.65613988876e95"),
    ] {
        assert_eq!(
            calc::evaluate(expression),
            Ok(expected.to_string()),
            "{expression}"
        );
    }
    for bad in [
        "", "1 +", "(1", "1 / 0", "5 % 0", "foo", "bar(1)", "2.5!", "1 $ 2", "171!", "sqrt(-1)",
    ] {
        assert!(calc::evaluate(bad).is_err(), "{bad}");
    }
}
