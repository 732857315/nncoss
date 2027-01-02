use super::*;

fn app() -> App {
    App::new(Backend::Mock, None, GenerationOptions::default()).unwrap()
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// Set-Cookie 中的会话编号。
    fn session(&self) -> Option<String> {
        self.header("Set-Cookie")?
            .split(';')
            .next()?
            .strip_prefix("nncoss_sid=")
            .map(str::to_string)
    }
}

fn call(app: &App, method: &str, target: &str, session: Option<&str>, body: &str) -> Reply {
    let mut headers = Vec::new();
    if let Some(session) = session {
        headers.push(("cookie".to_string(), format!("nncoss_sid={session}")));
    }
    let request = Request {
        method: method.to_string(),
        target: target.to_string(),
        headers,
        body: body.as_bytes().to_vec(),
    };
    let mut out = Vec::new();
    app.respond(&request, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let mut lines = head.lines();
    let status = lines
        .next()
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect();
    Reply {
        status,
        headers,
        body: body.to_string(),
    }
}

fn encode(text: &str) -> String {
    text.bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect()
}

fn chat(app: &App, session: Option<&str>, prompt: &str) -> Reply {
    call(
        app,
        "POST",
        "/chat",
        session,
        &format!("prompt={}", encode(prompt)),
    )
}

#[test]
fn form_decodes_percent_and_plus_sequences() {
    let body = b"prompt=%E4%BD%A0%E5%A5%BD%2Bworld&extra=1";
    assert_eq!(
        form_value(body, "prompt").unwrap().as_deref(),
        Some("你好+world")
    );
    assert_eq!(
        form_value(b"prompt=hello+world", "prompt")
            .unwrap()
            .as_deref(),
        Some("hello world")
    );
    assert_eq!(form_value(b"other=1", "prompt").unwrap(), None);
    assert!(form_value(b"prompt=%zz", "prompt").is_err());
    assert!(form_value(b"prompt=%FF", "prompt").is_err());
}

#[test]
fn user_and_model_text_is_escaped() {
    assert_eq!(
        escape_html("<script>&\"'</script>"),
        "&lt;script&gt;&amp;&quot;&#39;&lt;/script&gt;"
    );
    let app = app();
    let reply = chat(&app, None, "<script>alert(1)</script>");
    assert_eq!(reply.status, 200);
    assert!(!reply.body.contains("<script>alert(1)</script>"));
    assert!(reply.body.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
    assert!(reply.body.contains("MOCK_REPLY:&lt;script&gt;"));
    let page = call(&app, "GET", "/", reply.session().as_deref(), "");
    assert!(!page.body.contains("<script>"));
}

#[test]
fn cookies_are_web_safe_and_parse_from_headers() {
    assert_eq!(
        set_cookie_header("abc123"),
        "nncoss_sid=abc123; Path=/; HttpOnly; SameSite=Lax"
    );
    assert_eq!(valid_session_id("abc123").as_deref(), Some("abc123"));
    assert!(valid_session_id("bad;id").is_none());
    assert!(valid_session_id("").is_none());
    let headers = vec![(
        "cookie".to_string(),
        "theme=dark; nncoss_sid=deadbeef; other=1".to_string(),
    )];
    assert_eq!(request_cookie(&headers).as_deref(), Some("deadbeef"));
    let invalid = vec![("cookie".to_string(), "nncoss_sid=bad%id".to_string())];
    assert_eq!(request_cookie(&invalid), None);
}

#[test]
fn clients_keep_isolated_histories() {
    let app = app();
    let first = chat(&app, None, "hello");
    let id = first.session().unwrap();
    assert!(first.body.contains("MOCK_REPLY:hello"));
    let same = chat(&app, Some(&id), "second-turn");
    assert!(same.session().is_none());
    for text in [
        "hello",
        "MOCK_REPLY:hello",
        "second-turn",
        "MOCK_REPLY:second-turn",
    ] {
        assert!(same.body.contains(text), "{text}");
    }
    let other = call(&app, "GET", "/", None, "");
    let other_id = other.session().unwrap();
    assert_ne!(other_id, id);
    assert!(!other.body.contains("hello"));
    let other_chat = chat(&app, Some(&other_id), "CLIENT_B");
    assert!(other_chat.body.contains("CLIENT_B"));
    assert!(!other_chat.body.contains("hello"));
}

#[test]
fn empty_prompts_do_not_change_history_and_reset_clears_it() {
    let app = app();
    let initial = call(&app, "GET", "/", None, "");
    let id = initial.session().unwrap();
    let initial = call(&app, "GET", "/", Some(&id), "");
    assert_eq!(chat(&app, Some(&id), "").body, initial.body);
    assert_eq!(chat(&app, Some(&id), "   \n ").body, initial.body);
    chat(&app, Some(&id), "kept");
    let reset = call(&app, "POST", "/reset", Some(&id), "");
    assert_eq!(reset.status, 303);
    assert_eq!(reset.header("Location"), Some("/"));
    let cleared = call(&app, "GET", "/", Some(&id), "");
    assert!(!cleared.body.contains("kept"));
    assert!(cleared.body.contains("还没有消息。"));
}

#[test]
fn oversized_prompts_are_rejected_without_changing_history() {
    let app = app();
    let id = call(&app, "GET", "/", None, "").session().unwrap();
    let initial = call(&app, "GET", "/", Some(&id), "");
    let too_long = "x".repeat(MAX_PROMPT_BYTES + 1);
    assert_eq!(chat(&app, Some(&id), &too_long).status, 413);
    assert_eq!(call(&app, "GET", "/", Some(&id), "").body, initial.body);
    let at_limit = "x".repeat(MAX_PROMPT_BYTES);
    assert_eq!(chat(&app, Some(&id), &at_limit).status, 200);
}

#[test]
fn responses_include_security_headers_and_favicon() {
    let app = app();
    let page = call(&app, "GET", "/", None, "");
    assert!(page.body.contains("rel=\"icon\""));
    assert!(page.body.contains("data:image/svg+xml"));
    assert_eq!(page.header("X-Content-Type-Options"), Some("nosniff"));
    assert_eq!(page.header("Referrer-Policy"), Some("same-origin"));
    assert_eq!(page.header("X-Frame-Options"), Some("DENY"));
    assert_eq!(page.header("Cache-Control"), Some("no-store"));
    let policy = page.header("Content-Security-Policy").unwrap();
    assert!(policy.contains("frame-ancestors 'none'") && policy.contains("default-src 'none'"));
    assert!(!page.body.contains("<script"));
    assert_eq!(call(&app, "GET", "/favicon.ico", None, "").status, 204);
    assert_eq!(call(&app, "GET", "/chat", None, "").status, 405);
    assert_eq!(call(&app, "POST", "/", None, "").status, 405);
    assert_eq!(call(&app, "GET", "/nope", None, "").status, 404);
    // 流式的响应也带同样的头，只是没有 Content-Length。
    let streamed = chat(&app, None, "hi");
    assert_eq!(streamed.header("X-Frame-Options"), Some("DENY"));
    assert!(streamed.header("Content-Length").is_none());
    assert!(streamed.header("Content-Security-Policy").is_some());
}

#[test]
fn request_lines_are_bounded_before_allocation() {
    let mut short = std::io::Cursor::new(b"GET / HTTP/1.1\r\n".to_vec());
    assert_eq!(
        read_line_bounded(&mut short, MAX_REQUEST_LINE)
            .unwrap()
            .unwrap(),
        b"GET / HTTP/1.1\r\n".to_vec()
    );
    let mut long = std::io::Cursor::new(vec![b'a'; MAX_REQUEST_LINE + 1]);
    assert!(read_line_bounded(&mut long, MAX_REQUEST_LINE).is_err());
}

#[test]
fn resubmitted_forms_from_old_pages_are_not_sent_again() {
    let app = app();
    let id = call(&app, "GET", "/", None, "").session().unwrap();
    let page = call(&app, "GET", "/", Some(&id), "");
    assert!(page.body.contains("name=\"serial\" value=\"0\""));
    let first = call(&app, "POST", "/chat", Some(&id), "serial=0&prompt=a");
    assert!(first.body.contains("MOCK_REPLY:a"));
    // 生成中的页面上的表单已经带着下一个序号。
    assert!(first.body.contains("name=\"serial\" value=\"1\""));
    // 刷新页面：浏览器用旧的序号重新提交。
    let again = call(&app, "POST", "/chat", Some(&id), "serial=0&prompt=a");
    assert!(!again.body.contains("class=\"streaming\""));
    assert_eq!(again.body.matches("MOCK_REPLY:a").count(), 1);
    let next = call(&app, "POST", "/chat", Some(&id), "serial=1&prompt=b");
    assert!(next.body.contains("MOCK_REPLY:b"));
}

#[test]
fn streamed_pages_show_input_first_and_finish_with_rendered_markdown() {
    let app = app();
    let reply = call(
        &app,
        "POST",
        "/chat",
        None,
        "serial=0&prompt=**%E7%B2%97**&think=on",
    );
    let body = &reply.body;
    let composer = body.find("class=\"composer\"").unwrap();
    let conversation = body.find("class=\"scroller\"").unwrap();
    assert!(composer < conversation, "输入框应当在对话之前");
    assert!(body.contains("<body class=\"streaming\">"));
    assert!(body.contains("action=\"/stop\""));
    assert!(body.contains("<div class=\"live\">MOCK_REPLY:**粗**</div>"));
    assert!(body.contains("<div class=\"rendered\"><p>MOCK_REPLY:<strong>粗</strong></p></div>"));
    assert!(body.contains("<div id=\"done\"></div>"));
    assert!(body.contains("name=\"think\" checked"));
    assert!(body.contains("name=\"search\">联网"));
    assert!(body.ends_with("</html>\n"));
    // 之后的普通页面：排好版的历史，没有停止按钮，思考选项保持勾选。
    let page = call(&app, "GET", "/", reply.session().as_deref(), "");
    assert!(page.body.contains("<strong>粗</strong>"));
    assert!(!page.body.contains("action=\"/stop\""));
    assert!(page.body.contains("name=\"think\" checked"));
    assert!(page.body.contains("1 个 token"));
}

#[test]
fn page_loads_and_stop_do_not_hang_on_a_busy_conversation() {
    let app = Arc::new(app());
    let id = call(&app, "GET", "/", None, "").session().unwrap();
    let (_, _, client) = app.client(Some(&id));
    client.lock().busy = true;
    let (sender, receiver) = channel();
    let worker = Arc::clone(&app);
    let session = id.clone();
    std::thread::spawn(move || {
        let page = call(&worker, "GET", "/", Some(&session), "");
        let _ = sender.send(page.status);
    });
    assert_eq!(receiver.recv_timeout(Duration::from_secs(2)), Ok(200));
    // 停止会等这一轮结束：另一个线程结束它之后 /stop 返回。
    let finisher = Arc::clone(&client);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        finisher.finish(None);
    });
    let stop = call(&app, "POST", "/stop", Some(&id), "");
    assert_eq!(stop.status, 303);
    assert!(!client.lock().busy);
    assert!(client.lock().stop.load(Ordering::SeqCst));
}

#[test]
fn arguments_combine_web_and_chat_options() {
    let args = |list: &[&str]| {
        list.iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
    };
    let options = parse_args(args(&[
        "--port", "9000", "--mock", "--decode", "4", "--think",
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(options.port, 9000);
    assert!(options.mock);
    assert_eq!(options.chat.generation.max_new_tokens, 4);
    assert!(options.chat.generation.thinking);
    assert!(parse_args(args(&["--help"])).unwrap().is_none());
    assert!(parse_args(args(&["--port", "x"])).is_err());
    assert!(parse_args(args(&["--prompt", "x"])).is_err());
    assert!(parse_args(args(&["--chunk-bytes", "4096"])).is_err());
}

#[test]
fn switching_models_reports_the_result_once() {
    let app = app();
    let id = call(&app, "GET", "/", None, "").session().unwrap();
    // 模拟模式只有一个“模型”：标题栏里没有选模型的表单，换模型返回说明。
    assert!(
        !call(&app, "GET", "/", Some(&id), "")
            .body
            .contains("action=\"/model\"")
    );
    let switched = call(&app, "POST", "/model", Some(&id), "model=other");
    assert_eq!(switched.status, 303);
    let page = call(&app, "GET", "/", Some(&id), "");
    assert!(page.body.contains("没有换模型：模拟模式"), "{}", page.body);
    let again = call(&app, "GET", "/", Some(&id), "");
    assert!(!again.body.contains("没有换模型"));
    assert!(
        chat(&app, Some(&id), "still")
            .body
            .contains("MOCK_REPLY:still")
    );
    assert_eq!(call(&app, "POST", "/model", Some(&id), "").status, 400);
    assert_eq!(call(&app, "GET", "/model", Some(&id), "").status, 405);
}

#[test]
fn the_model_picker_lists_choices_and_marks_the_current_one() {
    let models = vec![
        ModelChoice {
            name: "甲".into(),
            path: "model/a.nncoss".into(),
            summary: "Q4".into(),
            gpu_supported: true,
        },
        ModelChoice {
            name: "<乙>".into(),
            path: "model/b.nncoss".into(),
            summary: "f32".into(),
            gpu_supported: false,
        },
    ];
    let head = page::head("甲 · CPU", None, &models, "model/b.nncoss", false);
    assert!(head.contains("action=\"/model\""));
    assert!(head.contains("value=\"model/b.nncoss\""));
    assert!(head.contains("class=\"menu-item is-active\""));
    assert!(head.contains("title=\"f32\""));
    assert!(head.contains("&lt;乙&gt;"));
    assert!(head.contains("value=\"model/a.nncoss\""));
    assert!(head.contains("title=\"Q4\""));
    assert!(head.contains("甲"));
}

#[test]
fn search_sources_are_listed_as_safe_links() {
    use nncoss_chat::{Finish, Grounding, Source, Stats};
    let turn = nncoss_chat::Turn {
        user: "问".into(),
        thinking: String::new(),
        reply: "答 [1]".into(),
        stats: Stats::default(),
        finish: Finish::Done,
        grounding: Grounding {
            query: "问".into(),
            sources: vec![
                Source {
                    title: "<标题>".into(),
                    url: "https://example.com/a?b=1&c=\"2\"".into(),
                    snippet: String::new(),
                },
                Source {
                    title: "不是网址".into(),
                    url: "javascript:alert(1)".into(),
                    snippet: String::new(),
                },
            ],
            context: "资料：".into(),
        },
        steps: Vec::new(),
    };
    let html = page::turn(&turn, "");
    assert!(html.contains(
        "<li><a href=\"https://example.com/a?b=1&amp;c=&quot;2&quot;\" target=\"_blank\" rel=\"noopener noreferrer\">&lt;标题&gt;</a></li>"
    ));
    assert!(html.contains("<li>不是网址</li>"));
    assert!(!html.contains("javascript:"));
    // 资料只交给模型，页面上显示的是原来的提问。
    assert!(!html.contains("资料："));
    assert!(page::searched(&Ok(3)).contains("找到 3 条资料"));
    assert!(page::searched(&Err("<失败>".into())).contains("&lt;失败&gt;"));
}

#[test]
fn tool_calls_stream_as_blocks_and_stay_in_the_history() {
    let app = app();
    let reply = call(
        &app,
        "POST",
        "/chat",
        None,
        "serial=0&prompt=6%E4%B9%987&tools=on",
    );
    let body = &reply.body;
    // 模拟后端调用一次计算：生成中展开，结果在块里，之后是回答。
    let block = "<details class=\"tool\" open><summary>⚙ calculate(expression=&quot;6*7&quot;)</summary>\
                 <div class=\"tool-output\">6*7 = 42</div></details>";
    assert!(body.contains(block), "{body}");
    assert!(body.find(block).unwrap() < body.find("MOCK_REPLY:6乘7").unwrap());
    assert!(body.contains("name=\"tools\" checked"));
    assert!(body.contains("调用工具 1 次"));
    // 历史中收起，选项保持勾选。
    let page = call(&app, "GET", "/", reply.session().as_deref(), "");
    assert!(page.body.contains(
        "<details class=\"tool\"><summary>⚙ calculate(expression=&quot;6*7&quot;)</summary>"
    ));
    assert!(page.body.contains("name=\"tools\" checked"));
    // 不勾选时没有工具调用。
    let plain = call(&app, "POST", "/chat", None, "serial=0&prompt=hi");
    assert!(!plain.body.contains("class=\"tool\""));
    assert!(plain.body.contains("name=\"tools\">工具"));
}

#[test]
fn streaming_closes_steps_and_tool_blocks_in_order() {
    let (mut streaming, start) = Streaming::start();
    let mut html = start;
    html.push_str(&streaming.delta(true, "想"));
    html.push_str(&streaming.delta(false, "我来**算**一下"));
    html.push_str(&streaming.tool_call("ask_model(model=\"<m>\")"));
    html.push_str(&streaming.tool_output("回答"));
    html.push_str(&streaming.tool_result(&Ok("回答".into())));
    html.push_str(&streaming.tool_call("open_page(url=\"x\")"));
    html.push_str(&streaming.tool_result(&Err("<坏>".into())));
    html.push_str(&streaming.delta(false, "最后"));
    assert_eq!(
        html,
        "<section class=\"message assistant\"><div class=\"who\">助手</div>\
         <details class=\"thinking\" open><summary>思考过程</summary><div class=\"thought\">想</div></details>\
         <div class=\"body\"><div class=\"live\">我来**算**一下</div><div class=\"rendered\"><p>我来<strong>算</strong>一下</p></div></div>\
         <details class=\"tool\" open><summary>⚙ ask_model(model=&quot;&lt;m&gt;&quot;)</summary><div class=\"tool-output\">回答</div></details>\
         <details class=\"tool\" open><summary>⚙ open_page(url=&quot;x&quot;)</summary><div class=\"tool-output\">\
         <span class=\"error\">出错：&lt;坏&gt;</span></div></details>\
         <div class=\"body\"><div class=\"live\">最后"
    );
    // 停在工具运行中时也关好各个元素。
    let (mut streaming, _) = Streaming::start();
    let partial = streaming.tool_call("echo()") + &streaming.fail("已停止");
    assert!(partial.ends_with(
        "</div></details><p class=\"error\">已停止</p></section>\n<div id=\"done\"></div>\n"
    ));
}

#[test]
fn replies_get_audio_players_that_fetch_their_own_speech() {
    let app = app();
    // 没有语音模型：没有播放器，/speech 为 404。
    let plain = chat(&app, None, "你好");
    assert!(!plain.body.contains("<audio"));
    assert_eq!(
        call(&app, "GET", "/speech?turn=0&key=0", None, "").status,
        404
    );

    // 模型目录不存在：页面照样有播放器（第一次播放时才加载），合成时报错。
    *app.speech.lock().unwrap() = Some(Arc::new(Speech::new(
        std::path::Path::new("model/没有这个模型"),
        true,
    )));
    let streamed = chat(&app, None, "你好");
    let session = streamed.session().unwrap();
    let policy = streamed.header("Content-Security-Policy").unwrap();
    assert!(policy.contains("media-src 'self'"));
    let start = streamed.body.find("<audio").expect("回答下面有播放器");
    let tag = &streamed.body[start..start + streamed.body[start..].find('>').unwrap()];
    assert!(tag.contains("autoplay") && tag.contains("preload=\"none\""));
    let source = tag
        .split("src=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap()
        .replace("&amp;", "&");
    assert!(source.starts_with("/speech?turn=0&key="));
    // 历史中的播放器不自动播放。
    let page = call(&app, "GET", "/", Some(&session), "");
    assert!(page.body.contains("<audio") && !page.body.contains("autoplay"));

    let failed = call(&app, "GET", &source, Some(&session), "");
    assert_eq!(failed.status, 500);
    assert!(failed.body.contains("朗读失败"));
    // 别的会话、过期的摘要、不存在的轮次与错误的参数。
    assert_eq!(call(&app, "GET", &source, None, "").status, 404);
    assert_eq!(
        call(&app, "GET", "/speech?turn=0&key=1", Some(&session), "").status,
        404
    );
    assert_eq!(
        call(&app, "GET", "/speech?turn=9&key=1", Some(&session), "").status,
        404
    );
    assert_eq!(
        call(&app, "GET", "/speech?turn=x&key=1", Some(&session), "").status,
        400
    );
    assert_eq!(call(&app, "GET", "/speech", Some(&session), "").status, 400);
    assert_eq!(call(&app, "POST", &source, Some(&session), "").status, 405);
}

#[test]
fn audio_responses_honor_byte_ranges() {
    let wav: Vec<u8> = (0..100).collect();
    let head = |range: Option<&str>| {
        let mut out = Vec::new();
        Response::audio(&wav, range).write(&mut out).unwrap();
        let split = out
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap();
        (
            String::from_utf8(out[..split].to_vec()).unwrap(),
            out[split + 4..].to_vec(),
        )
    };
    let (full, body) = head(None);
    assert!(full.starts_with("HTTP/1.1 200") && full.contains("Accept-Ranges: bytes"));
    assert!(full.contains("Content-Type: audio/wav"));
    assert_eq!(body, wav);
    let (part, body) = head(Some("bytes=0-1"));
    assert!(part.starts_with("HTTP/1.1 206") && part.contains("Content-Range: bytes 0-1/100"));
    assert_eq!(body, [0, 1]);
    let (bad, body) = head(Some("bytes=200-"));
    assert!(bad.starts_with("HTTP/1.1 416") && bad.contains("Content-Range: bytes */100"));
    assert!(body.is_empty());
}

/// 带语音的表单（multipart/form-data）。
fn voice_chat(app: &App, session: Option<&str>, prompt: &str, audio: &[u8]) -> Reply {
    let boundary = "----nncossBoundary7MA4YWxk";
    let mut body = Vec::new();
    let mut text = |name: &str, value: &str| {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    };
    text("prompt", prompt);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"录音.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(audio);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut headers = vec![(
        "content-type".to_string(),
        format!("multipart/form-data; boundary={boundary}"),
    )];
    if let Some(session) = session {
        headers.push(("cookie".to_string(), format!("nncoss_sid={session}")));
    }
    let request = Request {
        method: "POST".into(),
        target: "/chat".into(),
        headers,
        body,
    };
    let mut out = Vec::new();
    app.respond(&request, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    Reply {
        status: head.split(' ').nth(1).unwrap().parse().unwrap(),
        headers: Vec::new(),
        body: body.to_string(),
    }
}

#[test]
fn voice_input_uploads_with_the_form_and_reports_failures() {
    let app = app();
    // 没有识别模型：普通的表单，文字必填，没有文件输入。
    let page = call(&app, "GET", "/", None, "");
    assert!(page.body.contains(" required ") && !page.body.contains("type=\"file\""));
    // 上传了语音也不会悄悄丢掉：提示没有模型，对话不变。
    let wav = nncoss_audio::wav_bytes(&[0.0; 1600], 16_000);
    let refused = voice_chat(&app, None, "", &wav);
    assert!(refused.body.contains("语音识别失败"), "{}", refused.body);
    assert!(refused.body.contains("还没有消息。"));
    // multipart 表单里只有文字时照常回答。
    let typed = voice_chat(&app, None, "你好", b"");
    assert!(typed.body.contains("MOCK_REPLY:你好"), "{}", typed.body);

    // 有识别模型（目录不存在，上传时才加载）：表单改为 multipart，带文件输入，文字可以不填。
    *app.hearing.lock().unwrap() = Some(Arc::new(Hearing::new(std::path::Path::new(
        "model/没有这个模型",
    ))));
    let page = call(&app, "GET", "/", None, "");
    assert!(page.body.contains("enctype=\"multipart/form-data\""));
    assert!(
        page.body
            .contains("type=\"file\" name=\"audio\" accept=\"audio/*\"")
    );
    assert!(!page.body.contains(" required "));
    let failed = voice_chat(&app, None, "", &wav);
    assert_eq!(failed.status, 200);
    assert!(failed.body.contains("语音识别失败"), "{}", failed.body);
    // 不是音频的文件。
    let garbage = voice_chat(&app, None, "", b"RIFF\x04\x00\x00\x00WAVE");
    assert!(garbage.body.contains("语音识别失败"));
}

#[test]
fn only_multipart_chat_forms_may_exceed_the_standard_body_limit() {
    let request = |target: &str, content_type: &str, length: usize| {
        format!(
            "POST {target} HTTP/1.1\r\nContent-Type: {content_type}\r\nContent-Length: {length}\r\n\r\n"
        )
        .into_bytes()
    };
    let big = MAX_BODY + 1;
    let mut upload = request("/chat", "multipart/form-data; boundary=x", big);
    upload.extend(std::iter::repeat_n(b'a', big));
    assert_eq!(read_request(upload.as_slice()).unwrap().body.len(), big);
    for (target, content_type) in [
        ("/chat", "application/x-www-form-urlencoded"),
        ("/model", "multipart/form-data; boundary=x"),
    ] {
        let head = request(target, content_type, big);
        assert_eq!(read_request(head.as_slice()).err().unwrap().0, 413);
    }
    let head = request("/chat", "multipart/form-data; boundary=x", MAX_UPLOAD + 1);
    assert_eq!(read_request(head.as_slice()).err().unwrap().0, 413);
}

#[test]
fn retry_and_export_work_without_javascript() {
    let app = app();
    let first = chat(&app, None, "测试问题");
    let sid = first.session().unwrap();
    assert!(first.body.contains("MOCK_REPLY:测试问题"));

    let exported = call(&app, "GET", "/export", Some(&sid), "");
    assert_eq!(exported.status, 200);
    assert!(
        exported
            .header("Content-Type")
            .unwrap()
            .contains("text/markdown")
    );
    assert!(exported.body.contains("测试问题"));
    assert!(exported.body.contains("MOCK_REPLY:测试问题"));

    let retried = call(&app, "POST", "/retry", Some(&sid), "");
    assert_eq!(retried.status, 200);
    assert!(retried.body.contains("MOCK_REPLY:测试问题"));
    assert!(!retried.body.contains("<script"));
    let page = call(&app, "GET", "/", Some(&sid), "");
    assert_eq!(page.body.matches("MOCK_REPLY:测试问题").count(), 1);
}

#[test]
fn unified_studio_routes_share_shell_security_and_zero_js() {
    let app = app();
    for route in ["/", "/vision", "/audio", "/train", "/models", "/plugins"] {
        let resp = call(&app, "GET", route, None, "");
        assert_eq!(resp.status, 200, "route {route}");
        assert!(!resp.body.contains("<script"), "zero JS on {route}");
        assert_eq!(resp.header("X-Content-Type-Options"), Some("nosniff"));
        assert_eq!(resp.header("X-Frame-Options"), Some("DENY"));
        assert!(resp.body.contains("href=\"/\""));
        assert!(resp.body.contains("href=\"/vision\""));
        assert!(resp.body.contains("href=\"/audio\""));
        assert!(resp.body.contains("href=\"/train\""));
        assert!(resp.body.contains("href=\"/models\""));
        assert!(resp.body.contains("href=\"/plugins\""));
    }

    // /vision 主页原生渲染遥测，彻底消除闪烁 iframe 与 meta refresh，含 7 步时间轴与批量多图上传。
    let vision = call(&app, "GET", "/vision", None, "");
    assert!(!vision.body.contains("<iframe"));
    assert!(!vision.body.contains("http-equiv=\"refresh\""));
    assert!(vision.body.contains("action=\"/vision/demo-step\""));
    assert!(vision.body.contains("name=\"step\" value=\"7\""));
    assert!(vision.body.contains("multiple"));
    assert!(vision.body.contains("href=\"/vision?tab=stream\""));
    assert!(vision.body.contains("href=\"/vision?tab=archive\""));
    let vision_archive = call(&app, "GET", "/vision?tab=archive", None, "");
    assert_eq!(vision_archive.status, 200);
    assert!(
        vision_archive
            .body
            .contains("action=\"/vision/archive/import\"")
    );
    assert!(!vision_archive.body.contains("<script"));
    let vision_stream = call(&app, "GET", "/vision?tab=stream&src=mjpeg", None, "");
    assert_eq!(vision_stream.status, 200);
    assert!(
        vision_stream
            .body
            .contains("name=\"source\" value=\"mjpeg\"")
    );
    assert!(vision_stream.body.contains("http://192.168.1.8:8080/video"));
    assert!(!vision_stream.body.contains("<script"));
    assert_eq!(
        call(&app, "GET", "/vision/archive.json", None, "").status,
        404
    );

    // /vision/panel 允许同源 iframe 嵌入（兼容外部嵌入，不含自动闪烁刷新）。
    let panel = call(&app, "GET", "/vision/panel", None, "");
    assert_eq!(panel.status, 200);
    assert_eq!(panel.header("X-Frame-Options"), Some("SAMEORIGIN"));
    assert!(
        panel
            .header("Content-Security-Policy")
            .unwrap()
            .contains("frame-ancestors 'self'")
    );
    assert!(!panel.body.contains("<script"));
    assert!(!panel.body.contains("http-equiv=\"refresh\""));

    // /audio 未安装模型时主工作区展示干净的安装引导，而非全灰禁用死表单。
    let audio = call(&app, "GET", "/audio", None, "");
    assert!(audio.body.contains("nncoss pack"));
    let audio_workspace = audio
        .body
        .split_once("<main class=\"workspace\">")
        .map(|(_, rest)| rest)
        .unwrap_or("");
    assert!(!audio_workspace.contains("<button"));

    // 空对话页使用垂直居中容器；流式回复页包含完成后自动显露的重试与导出。
    let home = call(&app, "GET", "/", None, "");
    assert!(home.body.contains("scroller-empty"));
    let streamed = call(&app, "POST", "/chat", None, "serial=0&prompt=hello");
    assert!(streamed.body.contains("class=\"after-done\""));
    assert!(streamed.body.contains("action=\"/retry\""));
    assert!(streamed.body.contains("href=\"/export\""));

    // /vision/config 与 /vision/status.json 协同工作。
    let cfg = call(
        &app,
        "POST",
        "/vision/config",
        None,
        "mm_per_px=0.35&score=0.55",
    );
    assert_eq!(cfg.status, 303);
    assert_eq!(cfg.header("Location"), Some("/vision"));
    let status = call(&app, "GET", "/vision/status.json", None, "");
    assert_eq!(status.status, 200);
    let parsed: serde_json::Value = serde_json::from_str(&status.body).unwrap();
    assert!((parsed["mm_per_px"].as_f64().unwrap() - 0.35).abs() < 1e-4);
    assert!((parsed["score_threshold"].as_f64().unwrap() - 0.55).abs() < 1e-4);
    assert_eq!(parsed["streaming"], false);

    // /models/verify 禁止访问 model/ 以外的任意路径（防路径遍历）。
    let traversal = call(&app, "POST", "/models/verify", None, "path=Cargo.toml");
    assert_eq!(traversal.status, 200);
    assert!(traversal.body.contains("校验失败"));
    assert!(!traversal.body.contains("<script"));

    // 方法约束检查。
    assert_eq!(call(&app, "GET", "/vision/demo-step", None, "").status, 405);
    assert_eq!(call(&app, "GET", "/vision/config", None, "").status, 405);
    assert_eq!(call(&app, "POST", "/models", None, "").status, 405);
    assert_eq!(call(&app, "GET", "/audio/tts", None, "").status, 405);
    assert_eq!(call(&app, "GET", "/train/start", None, "").status, 405);

    // /train 拒绝路径穿越；/audio 按会话 Cookie 隔离且不同会话看不到彼此的错误状态。
    let _ = call(
        &app,
        "POST",
        "/train/start",
        None,
        "mode=evolve&model=../etc/passwd&data=tmp/p.jsonl&out=tmp/o.nncoss",
    );
    let train_page = call(&app, "GET", "/train", None, "");
    assert!(train_page.body.contains("相对路径"));

    let s1 = call(&app, "GET", "/audio", None, "");
    let c1 = s1
        .header("Set-Cookie")
        .and_then(|v| v.split(';').next())
        .and_then(|v| v.strip_prefix("nncoss_sid="))
        .unwrap();
    let s2 = call(&app, "GET", "/audio", None, "");
    let c2 = s2
        .header("Set-Cookie")
        .and_then(|v| v.split(';').next())
        .and_then(|v| v.strip_prefix("nncoss_sid="))
        .unwrap();
    let _ = call(&app, "POST", "/audio/tts", Some(c1), "text=hello");
    assert!(
        call(&app, "GET", "/audio", Some(c1), "")
            .body
            .contains("未检测到 Qwen3-TTS")
    );
    assert!(
        !call(&app, "GET", "/audio", Some(c2), "")
            .body
            .contains("未检测到 Qwen3-TTS")
    );
}

#[test]
fn multipart_upload_limit_allows_vision_and_asr_routes() {
    let big = MAX_BODY + 1;
    for target in ["/vision/inspect", "/vision/archive/import", "/audio/asr"] {
        let mut raw = format!(
            "POST {target} HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=x\r\nContent-Length: {big}\r\n\r\n"
        )
        .into_bytes();
        raw.extend(std::iter::repeat_n(b'a', big));
        assert_eq!(read_request(raw.as_slice()).unwrap().body.len(), big);
    }
}

#[test]
fn commercial_switchers_support_theme_threads_device_and_settings() {
    let app = app();

    // 1. 一键主题切换 + 站内跳转白名单（防开放重定向）。
    let dark = call(&app, "POST", "/theme", None, "theme=dark&next=/models");
    assert_eq!(dark.status, 303);
    assert_eq!(dark.header("Location"), Some("/models"));
    assert!(
        dark.header("Set-Cookie")
            .unwrap_or("")
            .contains("nncoss_theme=dark")
    );
    let evil = call(
        &app,
        "POST",
        "/theme",
        None,
        "theme=light&next=https://evil.example",
    );
    assert_eq!(evil.status, 303);
    assert_eq!(evil.header("Location"), Some("/"));

    let req_dark = Request {
        method: "GET".into(),
        target: "/models".into(),
        headers: vec![("cookie".into(), "nncoss_theme=dark".into())],
        body: Vec::new(),
    };
    let mut out = Vec::new();
    app.respond(&req_dark, &mut out).unwrap();
    let dark_page = String::from_utf8(out).unwrap();
    assert!(dark_page.contains("data-theme=\"dark\""));

    // 2. 多对话新建、历史切换与删除（保持零 JS 且独立保留历史）。
    let first = chat(&app, None, "话题甲");
    let sid = first.session().unwrap();
    assert!(first.body.contains("MOCK_REPLY:话题甲"));

    let new_thread = call(&app, "POST", "/chat/new", Some(&sid), "");
    assert_eq!(new_thread.status, 303);
    assert_eq!(new_thread.header("Location"), Some("/"));
    let empty_new = call(&app, "GET", "/", Some(&sid), "");
    assert!(empty_new.body.contains("还没有消息。"));
    assert!(empty_new.body.contains("话题甲"));

    let second = chat(&app, Some(&sid), "话题乙");
    assert!(second.body.contains("MOCK_REPLY:话题乙"));
    assert!(!second.body.contains("MOCK_REPLY:话题甲"));

    let select_first = call(&app, "POST", "/chat/select", Some(&sid), "id=1");
    assert_eq!(select_first.status, 303);
    let back_to_first = call(&app, "GET", "/", Some(&sid), "");
    assert!(back_to_first.body.contains("MOCK_REPLY:话题甲"));
    assert!(back_to_first.body.contains("话题乙"));

    let del_second = call(&app, "POST", "/chat/delete", Some(&sid), "id=2");
    assert_eq!(del_second.status, 303);
    let after_del = call(&app, "GET", "/", Some(&sid), "");
    assert!(!after_del.body.contains("话题乙"));

    // 3. 在线设备模式切换与对话参数保存（不引入额外 required 干扰语音输入测试）。
    let dev = call(
        &app,
        "POST",
        "/device",
        Some(&sid),
        "device=hybrid&next=/models",
    );
    assert_eq!(dev.status, 303);
    assert_eq!(dev.header("Location"), Some("/models"));
    let models_after = call(&app, "GET", "/models", Some(&sid), "");
    assert!(models_after.body.contains("CPU+GPU 协同"));

    let cfg = call(
        &app,
        "POST",
        "/chat/settings",
        Some(&sid),
        "temperature=0.35&max_tokens=512&system=Rust",
    );
    assert_eq!(cfg.status, 303);
    let chat_after = call(&app, "GET", "/", Some(&sid), "");
    assert!(chat_after.body.contains("value=\"0.35\""));
    assert!(chat_after.body.contains("value=\"512\""));
    assert!(chat_after.body.contains(">Rust</textarea>"));

    // 4. 新路由的方法约束检查。
    for route in [
        "/theme",
        "/device",
        "/chat/new",
        "/chat/select",
        "/chat/delete",
        "/chat/settings",
        "/vision/device",
        "/vision/self-train/toggle",
        "/vision/self-train/now",
        "/vision/feedback",
    ] {
        assert_eq!(
            call(&app, "GET", route, Some(&sid), "").status,
            405,
            "{route}"
        );
    }

    // 5. NaN 配置与 MJPEG CRLF 注入防护 + 待机模式空状态 + 帮助文案不误报 --resume。
    let nan_cfg = call(
        &app,
        "POST",
        "/vision/config",
        None,
        "mm_per_px=NaN&score=NaN",
    );
    assert_eq!(nan_cfg.status, 303);
    let st_json: serde_json::Value =
        serde_json::from_str(&call(&app, "GET", "/vision/status.json", None, "").body).unwrap();
    assert!(st_json["mm_per_px"].as_f64().unwrap().is_finite());
    assert!(st_json["score_threshold"].as_f64().unwrap().is_finite());

    let crlf = call(
        &app,
        "POST",
        "/vision/stream/start",
        None,
        "source=mjpeg&target=http%3A%2F%2F127.0.0.1%2Fv%0D%0AInjected%3A1",
    );
    assert_eq!(crlf.status, 200);
    assert!(crlf.body.contains("banner-error"));

    let standby_html = page::empty(0, false, false, false, false);
    assert!(standby_html.contains("待机模式"));
    assert!(standby_html.contains("href=\"/models\""));

    let starter_html = page::empty(7, true, false, true, true);
    assert!(starter_html.contains("name=\"serial\" value=\"7\""));
    assert!(starter_html.contains("name=\"think\" value=\"on\""));
    assert!(starter_html.contains("name=\"tools\" value=\"on\""));

    assert!(!usage().contains("--resume"));
    assert!(nncoss_vision::cli::parse_http_mjpeg_url("http://[::1]/video").is_ok());
    assert!(nncoss_vision::cli::parse_http_mjpeg_url("http://[::1]:8080/video").is_ok());
    assert!(nncoss_vision::cli::parse_http_mjpeg_url("http://127.0.0.1/a\r\nb").is_err());
}

#[test]
fn security_hardening_blocks_csrf_rebinding_smuggling_and_session_flood() {
    let app = app();
    let respond_with = |method: &str, target: &str, extra: &[(&str, &str)], body: &str| -> u16 {
        let req = Request {
            method: method.to_string(),
            target: target.to_string(),
            headers: extra
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            body: body.as_bytes().to_vec(),
        };
        let mut out = Vec::new();
        app.respond(&req, &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        text.lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap()
    };

    // Host 校验防 DNS 重绑定。
    assert_eq!(
        respond_with("GET", "/", &[("host", "evil.example:8765")], ""),
        403
    );
    assert_eq!(
        respond_with("GET", "/", &[("host", "127.0.0.1:8765")], ""),
        200
    );
    assert_eq!(respond_with("GET", "/", &[("host", "[::1]:8765")], ""), 200);

    // 跨站 POST 校验。
    assert_eq!(
        respond_with(
            "POST",
            "/theme",
            &[
                ("host", "127.0.0.1:8765"),
                ("origin", "https://evil.example")
            ],
            "theme=dark"
        ),
        403
    );
    assert_eq!(
        respond_with(
            "POST",
            "/theme",
            &[("host", "127.0.0.1:8765"), ("origin", "null")],
            "theme=dark"
        ),
        403
    );
    assert_eq!(
        respond_with(
            "POST",
            "/theme",
            &[("host", "127.0.0.1:8765"), ("sec-fetch-site", "cross-site")],
            "theme=dark"
        ),
        403
    );
    assert_eq!(
        respond_with(
            "POST",
            "/theme",
            &[
                ("host", "127.0.0.1:8765"),
                ("origin", "null"),
                ("sec-fetch-site", "same-origin"),
            ],
            "theme=dark"
        ),
        303
    );
    assert_eq!(
        respond_with(
            "POST",
            "/theme",
            &[
                ("host", "127.0.0.1:8765"),
                ("origin", "http://127.0.0.1:8765"),
                ("sec-fetch-site", "same-origin"),
            ],
            "theme=dark"
        ),
        303
    );

    // 重复 Content-Length 与 Transfer-Encoding 均拒绝。
    let dup_cl = b"POST /theme HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\nabcde";
    assert_eq!(read_request(dup_cl.as_slice()).err().unwrap().0, 400);
    let te = b"POST /theme HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
    assert_eq!(read_request(te.as_slice()).err().unwrap().0, 501);

    // 宣称 32 MiB 但实际截断的请求体不会预分配 32 MiB 且直接报错 400。
    let trunc = format!(
        "POST /chat HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=x\r\nContent-Length: {MAX_UPLOAD}\r\n\r\nhi"
    );
    assert_eq!(read_request(trunc.as_bytes()).err().unwrap().0, 400);

    // 未知 Cookie 不会被接受（防会话固定），且大量伪造 Cookie 受 MAX_CLIENTS 上限约束。
    let first = call(&app, "GET", "/", Some("attacker_fixed_sid"), "");
    let issued = first.session().expect("应签发新的服务端会话 ID");
    assert_ne!(issued, "attacker_fixed_sid");
    for i in 0..(MAX_CLIENTS + 16) {
        let _ = call(&app, "GET", "/", Some(&format!("forged_{i}")), "");
    }
    assert!(app.clients.lock().unwrap().len() <= MAX_CLIENTS);

    // source=dir 禁止读取工作区数据目录外；source=camera 拒绝非法设备字符串。
    let bad_dir = call(
        &app,
        "POST",
        "/vision/stream/start",
        None,
        "source=dir&target=crates",
    );
    assert!(bad_dir.body.contains("banner-error"));
    let bad_cam = call(
        &app,
        "POST",
        "/vision/stream/start",
        None,
        "source=camera&target=http%3A%2F%2F127.0.0.1",
    );
    assert!(bad_cam.body.contains("banner-error"));

    // 产线实时自训练与人工纠偏路由校验（无模型时返回带错误提示的 200 页面，坏参数返回 400）。
    let vision_page = call(&app, "GET", "/vision", None, "");
    assert_eq!(vision_page.status, 200);
    assert!(vision_page.body.contains("产线实时自训练"));
    assert!(vision_page.body.contains("/vision/self-train/toggle"));
    let toggle = call(&app, "POST", "/vision/self-train/toggle", None, "enable=on");
    assert_eq!(toggle.status, 200);
    assert!(toggle.body.contains("banner-error"));
    let bad_fb = call(
        &app,
        "POST",
        "/vision/feedback",
        None,
        "obj_id=1&actual=unknown",
    );
    assert_eq!(bad_fb.status, 400);
    let train_page = call(&app, "GET", "/train", None, "");
    assert!(train_page.body.contains("vision-jepa"));
}

#[test]
fn reader_cli_is_explicit_and_rejects_conflicting_backends() {
    let read = |args: &[&str]| parse_args(args.iter().map(|s| s.to_string()));
    let opts = read(&[
        "--reader",
        "model/demo",
        "--feed",
        "feed",
        "--listening",
        "heard",
        "--novels",
        "books",
        "--book",
        "sample.json",
    ])
    .unwrap()
    .unwrap();
    let paths = opts.reader.unwrap();
    assert_eq!(paths.state, Path::new("model/demo"));
    assert_eq!(paths.novels.as_deref(), Some(Path::new("books")));
    assert_eq!(paths.book.as_deref(), Some(Path::new("sample.json")));
    let both = read(&["--reader", "demo", "--model", "model/base", "--search"])
        .unwrap()
        .unwrap();
    assert!(both.reader.is_some() && both.chat.model_explicit && both.chat.search);
    for bad in [
        vec!["--novels", "books"],
        vec!["--reader", "demo", "--mock"],
        vec!["--reader", "demo", "--reader", "again"],
        vec!["--reader", "--feed"],
    ] {
        assert!(read(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn reader_web_preserves_followups_retry_and_session_isolation() {
    use nncoss_encoder::reading::{Reader, host::Sources};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!("studio-reader-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let snapshot = dir.join("reader.json");
    std::fs::write(&snapshot, serde_json::to_vec(&Reader::default()).unwrap()).unwrap();
    let backend = Backend::Reader(Sources {
        state: dir.clone(),
        book: None,
        feed: None,
        listening: None,
        novels: None,
    });
    let mut app = App::new(backend, None, GenerationOptions::default()).unwrap();
    app.gpu_name = Some("Test GPU".into());
    let page = call(&app, "GET", "/", None, "");
    assert!(page.body.contains("阅读编码器 · 本地阅读"));
    assert!(page.body.contains("阅读编码器对话 · CPU"));
    for wrong in [
        "LLM · 工具 · 联网 · 知识库",
        "可切 GPU",
        "待机模式",
        "MOCK_REPLY",
        "name=\"tools\"",
        "name=\"search\"",
        "name=\"think\"",
        "action=\"/chat/settings\"",
    ] {
        assert!(!page.body.contains(wrong), "{wrong}");
    }
    let sid = page.session().unwrap();
    let id = Some(sid.as_str());
    let first = chat(
        &app,
        id,
        "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？！",
    );
    assert!(first.body.contains("蓝信封 / 红信封？"));
    assert!(first.body.contains("id=\"done\""));
    assert!(!first.body.contains("个 token"));
    let failed = chat(&app, id, "/open https://example.org/");
    assert!(failed.body.contains("网页对话支持"));
    let answer = chat(&app, id, "红信封");
    assert!(answer.body.contains("红信封是给小芮的？"));
    let retried = call(&app, "POST", "/retry", id, "");
    assert_eq!(retried.body.matches("红信封是给小芮的？").count(), 1);
    assert!(app.scan_cache.lock().unwrap().is_none());
    assert!(!chat(&app, None, "那封信给谁？").body.contains("小芮"));
    call(&app, "POST", "/chat/new", id, "");
    assert!(!call(&app, "GET", "/export", id, "").body.contains("小芮"));
    call(&app, "POST", "/chat/select", id, "id=1");
    assert!(
        call(&app, "GET", "/export", id, "")
            .body
            .contains("红信封是给小芮的？")
    );
    call(&app, "POST", "/reset", id, "");
    assert!(!chat(&app, id, "那封信给谁？").body.contains("小芮"));
    std::fs::write(snapshot, b"{}").unwrap();
    call(&app, "POST", "/chat/new", id, "");
    let wrong = chat(&app, id, "你好");
    assert!(wrong.body.contains("reader.json"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn one_picker_keeps_the_reader_and_language_model_threads_separate() {
    use nncoss_encoder::reading::{Reader, host::Sources};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!("studio-picker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("reader.json"),
        serde_json::to_vec(&Reader::default()).unwrap(),
    )
    .unwrap();
    let mut app = app();
    app.models.push(ModelChoice {
        path: "model/test".into(),
        name: "Test LLM".into(),
        summary: "Test".into(),
        gpu_supported: true,
    });
    app.default_model = "model/test".into();
    app.attach_reader(
        Sources {
            state: dir.clone(),
            book: None,
            feed: None,
            listening: None,
            novels: None,
        },
        false,
    )
    .unwrap();
    let home = call(&app, "GET", "/", None, "");
    let sid = home.session().unwrap();
    let id = Some(sid.as_str());
    let switch = format!("model={}", encode(READER_ID));
    assert_eq!(home.body.matches("aria-label=\"切换模型\"").count(), 1);
    assert!(home.body.contains(READER_ID) && home.body.contains("name=\"tools\""));
    assert!(chat(&app, id, "regular words").body.contains("MOCK_REPLY"));
    assert_eq!(call(&app, "POST", "/model", id, &switch).status, 303);
    let reader = call(&app, "GET", "/", id, "");
    assert_eq!(reader.body.matches("aria-label=\"切换模型\"").count(), 1);
    assert!(reader.body.contains("Test LLM") && !reader.body.contains("name=\"tools\""));
    assert!(reader.body.contains("<textarea id=\"prompt\""));
    assert!(reader.body.contains("maxlength=\"2000000\""));
    let body = format!("prompt={}", "x".repeat(MAX_BODY));
    let post = |target: &str, cookie: &str, length: usize, extra: &str| {
        format!(
            "POST {target} HTTP/1.1\r\nCookie: {COOKIE_NAME}={cookie}\r\nContent-Type: application/x-www-form-urlencoded; charset=utf-8\r\nContent-Length: {length}\r\n{extra}\r\n{body}"
        )
    };
    let parse = |text: &str| read_request_for(text.as_bytes(), Some(&app));
    let raw = post("/chat", &sid, body.len(), "");
    assert_eq!(parse(&raw).unwrap().body, body.as_bytes());
    for request in [
        post("/chat", "unissued", body.len(), ""),
        post("/model", &sid, body.len(), ""),
        post("/chat", &sid, MAX_READER_BODY + 1, ""),
    ] {
        assert_eq!(parse(&request).err().unwrap().0, 413);
    }
    let cross = post("/chat", &sid, body.len(), "Sec-Fetch-Site: cross-site\r\n");
    assert_eq!(parse(&cross).err().unwrap().0, 403);
    assert!(!reader.body.contains("MOCK_REPLY"));
    assert_eq!(
        call(&app, "POST", "/chat/settings", id, "temperature=1").status,
        400
    );
    assert_eq!(
        call(&app, "POST", "/chat", id, "prompt=x&tools=1").status,
        400
    );
    chat(&app, id, "小猫睡在窗台上。小猫睡在哪里？");
    assert_eq!(
        call(&app, "POST", "/model", id, "model=missing").status,
        303
    );
    assert!(call(&app, "GET", "/export", id, "").body.contains("窗台"));
    call(&app, "POST", "/chat/select", id, "id=1");
    let regular = call(&app, "GET", "/", id, "");
    assert_eq!(parse(&raw).err().unwrap().0, 413);
    assert_eq!(call(&app, "POST", "/chat", id, &body).status, 413);
    assert!(
        regular.body.contains("MOCK_REPLY:regular words")
            && regular.body.contains("name=\"tools\"")
    );
    assert!(!call(&app, "GET", "/export", id, "").body.contains("窗台"));
    call(&app, "POST", "/chat/select", id, "id=2");
    let again = call(&app, "POST", "/retry", id, "");
    assert!(again.body.contains("窗台") && !again.body.contains("MOCK_REPLY"));
    assert!(
        call(&app, "GET", "/", None, "")
            .body
            .contains("name=\"tools\"")
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn standard_chat_still_advertises_tools_and_available_gpu() {
    let mut app = app();
    app.gpu_name = Some("Test GPU".into());
    let page = call(&app, "GET", "/", None, "");
    assert!(page.body.contains("LLM · 工具 · 联网 · 知识库"));
    assert!(page.body.contains("可切 GPU：Test GPU"));
}

#[test]
fn shelf_and_prompt_escape_external_titles() {
    let title = r#"A"<tag>"#;
    let shelf = page::reader_empty(&[title.into()]);
    assert!(shelf.contains("/?book=0"));
    assert!(!shelf.contains("<tag>"));
    let input = page::composer(2, None, Some(title), false, false, false);
    assert!(!input.contains("<tag>"));
    assert!(input.contains("《A&quot;&lt;tag&gt;》"));
}

#[test]
fn reader_counts_unicode_scalars_and_keeps_the_rendered_history_small() {
    let text = "𠀀".repeat(MAX_READER_CHARS);
    assert_eq!(text.len(), MAX_READER_BYTES);
    assert_eq!(prompt_error(&text, true), None);
    assert!(prompt_error(&text, false).is_some());
    assert!(prompt_error(&"a".repeat(MAX_READER_CHARS + 1), true).is_some());
    let rendered = page::user(&format!("<head>{text}<end>"));
    assert!(rendered.len() < MAX_PROMPT_BYTES);
    assert!(rendered.contains("首尾预览"));
    assert!(rendered.contains("&lt;head&gt;") && rendered.contains("&lt;end&gt;"));
    assert!(Form::parse(None, &b"a=&".repeat(MAX_BODY / 3 + 1)).is_err());
}
