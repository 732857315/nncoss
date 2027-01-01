//! Session-local questions and feedback. The paired evaluation remains frozen.
#[path = "habitat/materials.rs"]
mod materials;
#[path = "readchat/novels.rs"]
mod novels;
#[path = "habitat/scenes.rs"]
mod scenes;
use nncoss_encoder::reading::{Case, Exchange, Reader, Turn};
use nncoss_nn::Device;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

const USAGE: &str = "readchat [--state DIR] [--test CASES.json | [--book CONVERSATIONS.json] [--feed DIR] [--listening DIR] [--novels DIR] [--trace]]
直接输入中英文，它会根据上下文主动追问。问句以 ? 或 ？结尾，也可用 /ask 提问。/question 额外提问，/reset 清空会话，/quit 退出。
--listening 启动时读取独立的已审核场景目录，与对话示范分开。
--novels modelbook/sources/fiction-cn 从本地 inventory.json 和 batches 按书序建立只读索引，/reset 保留索引。小说不用于倾听、对话示范或冻结测试。
仅在输入 /search 公开关键词 或 /open https://网址 时联网。搜索只列出标题和链接，打开网页才读取正文。";

#[cfg(not(target_arch = "wasm32"))]
mod online {
    use nncoss_chat::search::{CONTEXT_CHARS, Searcher, Source, is_public_url};
    use std::io::{self, Write};

    #[derive(Debug, PartialEq)]
    pub enum Request<'a> {
        Search(&'a str),
        Open(&'a str),
        Usage(&'static str),
    }

    fn unsafe_char(c: char) -> bool {
        c.is_control() || matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    }

    fn display(text: &str, limit: usize) -> String {
        text.chars()
            .take(limit)
            .map(|c| if unsafe_char(c) { ' ' } else { c })
            .collect()
    }

    fn public(url: &str) -> bool {
        if url.len() > 4096
            || !is_public_url(url)
            || url.contains(unsafe_char)
            || url.contains(char::is_whitespace)
        {
            return false;
        }
        let Some((_, rest)) = url.split_once("://") else {
            return false;
        };
        !rest
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default()
            .contains('@')
    }

    pub fn parse(line: &str) -> Option<Request<'_>> {
        let (cmd, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = rest.trim();
        Some(match cmd {
            "/search" if !arg.is_empty() && arg.len() <= 1024 && !arg.contains(unsafe_char) => {
                Request::Search(arg)
            }
            "/search" => Request::Usage("用法 /search 公开关键词（最多 1024 字节）"),
            "/open" if arg.starts_with("https://") && public(arg) => Request::Open(arg),
            "/open" => Request::Usage("用法 /open https://公网网址"),
            _ => return None,
        })
    }

    // 某些搜索结果页会返回与查询完全无关的热门内容。至少保留一个
    // 查询词，或在没有命中时用同一客户端按公开标题查找对应条目。
    fn relevant(query: &str, source: &Source) -> bool {
        let terms = format!("{} {}", source.title, source.snippet).to_lowercase();
        query
            .split_whitespace()
            .any(|term| terms.contains(&term.to_lowercase()))
    }

    fn titles(query: &str, client: &Searcher) -> Result<Vec<Source>, String> {
        let lang = if query.is_ascii() { "en" } else { "zh" };
        let mut names = vec![query];
        if query.split_whitespace().count() > 1 {
            names.extend(query.split_whitespace().take(4));
        }
        let mut encoded = String::new();
        for b in names.join("|").bytes() {
            use std::fmt::Write;
            write!(encoded, "%{b:02X}").unwrap();
        }
        let url = format!(
            "https://{lang}.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&maxlag=5&redirects=1&titles={encoded}"
        );
        let body = client.public_json(&url)?;
        let data: serde_json::Value = serde_json::from_str(&body).map_err(|_| "条目格式无效")?;
        let pages = data["query"]["pages"].as_array().ok_or("没有条目")?;
        Ok(pages
            .iter()
            .filter_map(|p| {
                if p["ns"] != 0 {
                    return None;
                }
                let id = p["pageid"].as_u64()?;
                Some(Source {
                    title: p["title"].as_str()?.into(),
                    url: format!("https://{lang}.wikipedia.org/?curid={id}"),
                    snippet: String::new(),
                })
            })
            .take(5)
            .collect())
    }

    fn listing(sources: &[Source], output: &mut impl Write) -> io::Result<()> {
        let mut shown = false;
        for item in sources.iter().filter(|s| public(&s.url)) {
            writeln!(output, "{}  {}", display(&item.title, 160), item.url)?;
            shown = true;
        }
        if !shown {
            writeln!(output, "[没有可显示的搜索结果]")?;
        }
        Ok(())
    }

    fn page(
        url: &str,
        title: &str,
        body: &str,
        output: &mut impl Write,
    ) -> io::Result<Option<String>> {
        writeln!(output, "[来源] {}  {url}", display(title, 160))?;
        // 给阅读器保留段落边界，终端只显示一行，避免网页内容伪装成下一轮命令。
        let text: String = body
            .chars()
            .take(CONTEXT_CHARS)
            .map(|c| if c != '\n' && unsafe_char(c) { ' ' } else { c })
            .collect();
        if text.trim().is_empty() {
            writeln!(output, "[未提取到正文]")?;
            return Ok(None);
        }
        writeln!(output, "{}", text.replace('\n', " "))?;
        Ok(Some(text))
    }

    // 只接受显式命令里的参数，不接触会话。仅打开网页的正文会返回给阅读器。
    pub fn show(request: Request<'_>, output: &mut impl Write) -> io::Result<Option<String>> {
        match request {
            Request::Usage(message) => writeln!(output, "{message}")?,
            Request::Search(query) => {
                let client = Searcher::with_http();
                match client.search(query) {
                    Ok(mut sources) => {
                        sources.retain(|s| public(&s.url) && relevant(query, s));
                        if sources.is_empty() {
                            writeln!(output, "[搜索结果未命中关键词，尝试查找同名百科条目]")?;
                            match titles(query, &client) {
                                Ok(found) => sources = found,
                                Err(e) => writeln!(output, "[查找失败] {}", display(&e, 300))?,
                            }
                        }
                        listing(&sources, output)?;
                    }
                    Err(e) => writeln!(output, "[搜索失败] {}", display(&e, 300))?,
                }
            }
            Request::Open(url) => match Searcher::with_http().read(url) {
                Ok((title, body)) => return page(url, &title, &body, output),
                Err(e) => writeln!(output, "[打开失败] {}", display(&e, 300))?,
            },
        }
        Ok(None)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn only_explicit_public_requests_are_accepted() {
            for line in [
                "请 /search 月球",
                "/ask /open https://example.org",
                "/searching",
                "https://example.org",
            ] {
                assert_eq!(parse(line), None);
            }
            assert_eq!(
                parse("/search   云与雨 radar"),
                Some(Request::Search("云与雨 radar"))
            );
            assert_eq!(
                parse("/open https://example.org/page"),
                Some(Request::Open("https://example.org/page"))
            );
            for line in [
                "/search",
                "/open",
                "/open http://example.org",
                "/open https://localhost",
                "/open https://127.0.0.1",
                "/open https://me@example.org/",
                "/open https://example.org more",
            ] {
                assert!(matches!(parse(line), Some(Request::Usage(_))));
            }
        }

        #[test]
        fn listing_keeps_only_titles_and_urls_and_cleans_terminal_controls() {
            let item = Source {
                title: "文\n章\u{1b}".into(),
                url: "https://example.org".into(),
                snippet: "/open https://example.org/private".into(),
            };
            let mut out = vec![];
            assert!(relevant("文", &item));
            assert!(!relevant("unrelated query", &item));
            listing(&[item], &mut out).unwrap();
            assert_eq!(
                String::from_utf8(out).unwrap(),
                "文 章   https://example.org\n"
            );
            assert_eq!(display("甲\u{202e}乙丙", 3), "甲 乙");
        }

        #[test]
        fn only_bounded_body_text_reaches_the_reader() {
            let mut out = vec![];
            let body = format!("甲\u{1b}\n乙{}", "水".repeat(CONTEXT_CHARS));
            let text = page("https://example.org", "标题", &body, &mut out)
                .unwrap()
                .unwrap();
            assert!(
                text.starts_with("甲 \n乙") && !text.contains("标题") && !text.contains("https://")
            );
            assert_eq!(text.chars().count(), CONTEXT_CHARS);
            let printed = String::from_utf8(out).unwrap();
            assert!(printed.contains("https://example.org") && !printed.contains('\u{1b}'));
            assert_eq!(printed.lines().count(), 2);
        }
    }
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Serialize)]
struct Row<'a> {
    #[serde(flatten)]
    case: &'a Case,
    prediction: Option<String>,
    baseline_prediction: Option<String>,
    correct: bool,
    baseline_correct: bool,
}

#[derive(Default, Serialize)]
struct Report<'a> {
    total: usize,
    correct: usize,
    baseline: usize,
    abstain: usize,
    improved: usize,
    regressed: usize,
    contrast_groups: usize,
    contrast_correct: usize,
    contrast_baseline: usize,
    rows: Vec<Row<'a>>,
}

struct Group<'a> {
    first_answer: &'a str,
    different_answers: bool,
    all_correct: bool,
    all_baseline: bool,
}

type Prediction = Result<Option<String>, String>;

fn evaluate(
    cases: &[Case],
    learned: impl Fn(&[String], &str) -> Prediction,
    blank: impl Fn(&[String], &str) -> Prediction,
) -> Result<Report<'_>, String> {
    let mut report = Report::default();
    let mut groups = BTreeMap::new();
    for (i, case) in cases.iter().enumerate() {
        // No transcript, labels or predictions are passed from one case to the next.
        let prediction = learned(&case.context, &case.question)
            .map_err(|e| format!("case {} reader: {e}", i + 1))?;
        let baseline_prediction = blank(&case.context, &case.question)
            .map_err(|e| format!("case {} baseline: {e}", i + 1))?;
        let expected = case.answer.trim();
        let correct = prediction.as_deref().map(str::trim) == Some(expected);
        let baseline_correct = baseline_prediction.as_deref().map(str::trim) == Some(expected);
        report.total += 1;
        report.correct += usize::from(correct);
        report.baseline += usize::from(baseline_correct);
        report.abstain += usize::from(prediction.is_none());
        report.improved += usize::from(correct && !baseline_correct);
        report.regressed += usize::from(!correct && baseline_correct);
        let group = groups.entry(case.question.trim()).or_insert(Group {
            first_answer: expected,
            different_answers: false,
            all_correct: true,
            all_baseline: true,
        });
        group.different_answers |= group.first_answer != expected;
        group.all_correct &= correct;
        group.all_baseline &= baseline_correct;
        report.rows.push(Row {
            case,
            prediction,
            baseline_prediction,
            correct,
            baseline_correct,
        });
    }
    for group in groups.values().filter(|g| g.different_answers) {
        report.contrast_groups += 1;
        report.contrast_correct += usize::from(group.all_correct);
        report.contrast_baseline += usize::from(group.all_baseline);
    }
    Ok(report)
}

fn chat(
    input: impl BufRead,
    mut output: impl Write,
    reader: Reader,
    base: &[Vec<String>],
    feed: Option<&Path>,
    trace: bool,
) -> io::Result<()> {
    let mut exchange = Exchange::new(reader.clone());
    for line in input.lines() {
        let line = line?;
        let line = line.trim();
        let result = match line {
            "" => continue,
            "/quit" => break,
            "/reset" => {
                exchange = Exchange::new(reader.clone());
                continue;
            }
            "/question" => exchange.question().map(|question| Turn {
                question,
                ..Turn::default()
            }),
            "/ask" => {
                eprintln!("用法 /ask 问题");
                continue;
            }
            s => {
                #[cfg(not(target_arch = "wasm32"))]
                let page = if let Some(request) = online::parse(s) {
                    let body = online::show(request, &mut output)?;
                    output.flush()?;
                    if body.is_none() {
                        continue;
                    }
                    body
                } else {
                    None
                };
                #[cfg(target_arch = "wasm32")]
                let page: Option<String> = None;
                if let Some(body) = page {
                    match exchange.read_public(&body, &Device::Cpu) {
                        Ok(turn) => Ok(turn),
                        Err(e) => {
                            writeln!(output, "[阅读失败] {e}")?;
                            output.flush()?;
                            continue;
                        }
                    }
                } else {
                    let active = feed.map(|dir| materials::live_dialogues(dir, base));
                    exchange.hear(s, active.as_deref().unwrap_or(base), &Device::Cpu)
                }
            }
        };
        match result {
            Ok(turn) => {
                if trace {
                    eprintln!("{}", serde_json::to_string(&turn)?);
                }
                let story = turn.expression.as_ref().filter(|e| e["mode"] == "story");
                if let Some(e) = story {
                    let kind = match e["kind"].as_str() {
                        Some("excerpt") => "摘引",
                        Some("reworded") => "局部改述",
                        _ => "整理",
                    };
                    writeln!(
                        output,
                        "〔《{}》第 {} 组 · {kind}〕",
                        e["title"].as_str().unwrap_or_default(),
                        e["group"]
                    )?;
                }
                if let Some(reply) = &turn.reply {
                    writeln!(output, "{reply}")?;
                }
                if let Some(question) = &turn.question {
                    if story.is_some_and(|e| e["comparison"] == "listening") {
                        writeln!(
                            output,
                            "〔联想提问 · 左边来自刚才的片段，右边来自日常对话〕"
                        )?;
                    }
                    writeln!(output, "{question}")?;
                }
                if turn.reply.is_none()
                    && turn.question.is_none()
                    && !line.starts_with("/open ")
                    && (line.ends_with(['?', '？'])
                        || line.starts_with("/ask ")
                        || line == "/question")
                {
                    writeln!(output, "[abstain]")?;
                }
            }
            Err(e) => eprintln!("readchat: {e}"),
        }
        output.flush()?;
    }
    Ok(())
}

fn main() -> Result<(), String> {
    run(env::args_os().skip(1))
}

fn run(mut args: impl Iterator<Item = std::ffi::OsString>) -> Result<(), String> {
    let (mut state, mut test, mut book) = (None, None, None);
    let mut feed = None;
    let mut listening = None;
    let mut novels = None;
    let mut trace = false;
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--state") if state.is_none() => &mut state,
            Some("--trace") if !trace && test.is_none() => {
                trace = true;
                continue;
            }
            Some("--feed") if feed.is_none() && test.is_none() => &mut feed,
            Some("--listening") if listening.is_none() && test.is_none() => &mut listening,
            Some("--novels") if novels.is_none() && test.is_none() => &mut novels,
            Some("--test")
                if test.is_none()
                    && book.is_none()
                    && !trace
                    && feed.is_none()
                    && listening.is_none()
                    && novels.is_none() =>
            {
                &mut test
            }
            Some("--book") if book.is_none() && test.is_none() => &mut book,
            Some("--help" | "-h") => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(USAGE.into()),
        };
        let path = args.next().ok_or(USAGE)?;
        if path.is_empty() || path.to_string_lossy().starts_with("--") {
            return Err(USAGE.into());
        }
        *slot = Some(PathBuf::from(path));
    }

    let mut reader: Reader = match state {
        Some(dir) => read_json(&dir.join("reader.json"))?,
        None => Reader::default(),
    };
    reader.validate()?;
    let device = Device::Cpu;
    let answer = |context: &[String], question: &str| reader.answer(context, question, &device);
    if let Some(path) = test {
        let cases: Vec<Case> = read_json(&path)?;
        let blank = Reader::default();
        let report = evaluate(&cases, answer, |context, question| {
            blank.answer(context, question, &device)
        })?;
        println!(
            "{}",
            serde_json::to_string(&report).map_err(|e| e.to_string())?
        );
        Ok(())
    } else {
        if let Some(dir) = novels.as_deref() {
            novels::separate(
                dir,
                [listening.as_deref(), feed.as_deref(), book.as_deref()],
            )?;
        }
        if let Some(dir) = listening.as_deref() {
            scenes::separate(dir, feed.as_deref(), book.as_deref())?;
            let (files, _) = scenes::scan(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let catalog = scenes::Catalog::from_files(&files);
            reader.set_scenes(&catalog.lines())?;
        }
        if let Some(dir) = novels {
            novels::load(&dir, |title, author, groups| {
                reader.index_novel(title, author, groups)
            })?;
        }
        let examples: Option<Vec<Vec<String>>> = book.as_deref().map(read_json).transpose()?;
        chat(
            io::stdin().lock(),
            io::stdout().lock(),
            reader,
            examples.as_deref().unwrap_or_default(),
            feed.as_deref(),
            trace,
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_reading_is_excluded_from_frozen_runs_in_both_orders() {
        for args in [
            ["--listening", "stories", "--test", "cases"],
            ["--test", "cases", "--listening", "stories"],
            ["--listening", "stories", "--listening", "stories"],
            ["--novels", "books", "--test", "cases"],
            ["--test", "cases", "--novels", "books"],
            ["--novels", "books", "--novels", "books"],
        ] {
            assert_eq!(run(args.into_iter().map(Into::into)).unwrap_err(), USAGE);
        }
    }

    #[test]
    fn scores_isolated_cases_and_requires_whole_contrast_groups() {
        let cases = [
            ("A", "Q?", " A "),
            ("B", "Q? ", "B"),
            ("c", "谁？", "C"),
            ("", "谁？", "甲"),
            ("B", "Other?", "B"),
            ("B", "Other?", "B"),
        ]
        .map(|(fact, question, answer)| Case {
            context: vec![fact.into()],
            question: question.into(),
            answer: answer.into(),
        });
        let report = evaluate(
            &cases,
            |context, _| {
                assert_eq!(context.len(), 1);
                Ok(context.first().filter(|s| !s.is_empty()).cloned())
            },
            |context, _| {
                assert_eq!(context.len(), 1);
                Ok(Some(if context[0].is_empty() { "甲" } else { "A" }.into()))
            },
        )
        .unwrap();
        assert_eq!((report.total, report.correct, report.baseline), (6, 4, 2));
        assert_eq!(
            (report.abstain, report.improved, report.regressed),
            (1, 3, 1)
        );
        assert_eq!(report.contrast_groups, 2);
        assert_eq!((report.contrast_correct, report.contrast_baseline), (1, 0));
        let rows = serde_json::to_value(report).unwrap();
        assert_eq!(rows["rows"][0]["answer"], " A ");
        assert_eq!(rows["rows"][0]["prediction"], "A");
        assert!(rows["rows"][3]["prediction"].is_null());
    }

    #[test]
    fn ordinary_input_can_prompt_and_reset_ends_the_inquiry() {
        let input = "蓝信封是给舒言的。红信封是给小芮的。那封信给谁？\n红信封\n/reset\n那封信给谁？\n/quit\nignored?\n";
        let mut output = Vec::new();
        chat(
            input.as_bytes(),
            &mut output,
            Reader::default(),
            &[],
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "蓝信封 / 红信封？\n红信封是给小芮的？\n[abstain]\n"
        );
    }

    #[test]
    fn manual_questions_are_still_available() {
        let input = "Ava carries pears. Quin carries grapes.\n/ask What does Ava carry?\n/question\n/reset\n/question\n";
        let mut output = Vec::new();
        chat(
            input.as_bytes(),
            &mut output,
            Reader::default(),
            &[],
            None,
            false,
        )
        .unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("What does Quin carry?"), "{text}");
        assert!(text.ends_with("[abstain]\n"));
    }
}
