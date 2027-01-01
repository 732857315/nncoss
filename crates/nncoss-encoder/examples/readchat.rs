//! Read-only contextual Q&A and paired evaluation against an unmodified reader.
use nncoss_encoder::reading::{Case, Reader};
use nncoss_nn::Device;
use serde::{Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

const USAGE: &str = "readchat [--state DIR] [--test CASES.json | --book CONVERSATIONS.json]\n每行输入一句事实，保留最近 16 句。以 ? 或 ？结尾提问，或使用 /ask 问题。/question 让阅读器提出对比问题，/reset 清空，/quit 退出。";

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
    answer: impl Fn(&[String], &str) -> Prediction,
    fallback: impl Fn(&[String], &str) -> Prediction,
    propose: impl Fn(&[String], Option<&str>) -> Prediction,
) -> io::Result<()> {
    let mut context = Vec::new();
    let mut previous = None;
    for line in input.lines() {
        let line = line?;
        let mut line = line.trim();
        // 同行的多句事实与逐行输入共享同一段历史。指令整行处理。
        if !line.starts_with('/') {
            let mut clauses = line
                .split_inclusive(['。', '！', '!', '.'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .peekable();
            while let Some(part) = clauses.next() {
                if clauses.peek().is_none() {
                    line = part;
                    break;
                }
                remember(&mut context, part);
            }
        }
        let (reply, show_abstain) = match line {
            "" => continue,
            "/quit" => break,
            "/reset" => {
                context.clear();
                previous = None;
                continue;
            }
            "/question" => (propose(&context, previous.as_deref()), true),
            "/ask" => {
                eprintln!("用法 /ask 问题");
                continue;
            }
            s if s.starts_with("/ask ") || s.ends_with(['?', '？']) => {
                let query = s.strip_prefix("/ask ").unwrap_or(s).trim();
                previous = Some(query.to_owned());
                let reply = match answer(&context, query) {
                    Ok(None) => fallback(&context, query),
                    other => other,
                };
                (reply, true)
            }
            fact => {
                let reply = fallback(&context, fact);
                remember(&mut context, fact);
                (reply, false)
            }
        };
        match reply {
            Ok(Some(text)) => writeln!(output, "{text}")?,
            Ok(None) if show_abstain => writeln!(output, "[abstain]")?,
            Ok(None) => continue,
            Err(e) => eprintln!("readchat: {e}"),
        }
        output.flush()?;
    }
    Ok(())
}

fn remember(context: &mut Vec<String>, line: &str) {
    if nncoss_encoder::validate_turn(line).is_err() {
        return;
    }
    if context.len() == 16 {
        context.remove(0);
    }
    context.push(line.to_owned());
}

fn main() -> Result<(), String> {
    let (mut state, mut test, mut book) = (None, None, None);
    let mut args = env::args_os().skip(1);
    while let Some(flag) = args.next() {
        let slot = match flag.to_str() {
            Some("--state") if state.is_none() => &mut state,
            Some("--test") if test.is_none() && book.is_none() => &mut test,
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

    let reader: Reader = match state {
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
        let examples: Option<Vec<Vec<String>>> = book.as_deref().map(read_json).transpose()?;
        chat(
            io::stdin().lock(),
            io::stdout().lock(),
            answer,
            |context, query| match &examples {
                Some(book) => reader.chat(context, query, book, &device),
                None => Ok(None),
            },
            |context, previous| reader.question(context, previous),
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn chat_only_remembers_recent_facts() {
        let mut input = String::new();
        for n in 0..17 {
            input.push_str(&format!("{n}\n"));
        }
        input.push_str("问？\nQ?\n/ask last\n/reset\nQ?\n/quit\nignored?\n");
        let mut output = Vec::new();
        chat(
            input.as_bytes(),
            &mut output,
            |context, question| {
                if context.is_empty() {
                    return Ok(None);
                }
                assert_eq!(context.len(), 16);
                assert_eq!(context[0], "1");
                assert_eq!(context[15], "16");
                Ok(Some(question.to_owned()))
            },
            |_, _| Ok(None),
            |_, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "问？\nQ?\nlast\n[abstain]\n"
        );
    }

    #[test]
    fn fallback_sees_only_prior_facts_and_never_overrides_answers() {
        let mut output = Vec::new();
        chat(
            b"fact\nknown?\nother?\n".as_slice(),
            &mut output,
            |context, query| {
                assert_eq!(context, ["fact"]);
                Ok((query == "known?").then(|| "learned".into()))
            },
            |context, query| {
                assert_ne!(query, "known?");
                assert_eq!(context.len(), usize::from(query != "fact"));
                Ok(Some("book".into()))
            },
            |_, _| unreachable!(),
        )
        .unwrap();
        assert_eq!(output, b"book\nlearned\nbook\n");
    }

    #[test]
    fn only_user_questions_update_the_previous_question() {
        let input = "A\n谁？\nB\n/question\n/question\n/ask next\n/question\nQ?\n/question\n/reset\n/question\n";
        let mut output = Vec::new();
        chat(
            input.as_bytes(),
            &mut output,
            |_, _| Ok(Some("ok".into())),
            |_, _| Ok(None),
            |context, previous| {
                if previous.is_none() {
                    assert!(context.is_empty());
                }
                Ok(previous.map(|q| format!("{}|{q}", context.join(","))))
            },
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            "ok\nA,B|谁？\nA,B|谁？\nok\nA,B|next\nok\nA,B|Q?\n[abstain]\n"
        );
    }
}
