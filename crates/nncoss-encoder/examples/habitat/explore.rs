//! Search only from explicitly publishable notes and phrases observed on public
//! pages. Neither a transcript nor a local exercise can supply an outgoing string.
use super::{feed, materials};
use nncoss_chat::search::{Searcher, Source};
use nncoss_encoder::{
    reading::{Reader, Study},
    validate_turn,
};
use nncoss_nn::Device;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::Read,
    path::Path,
    thread::{self, JoinHandle},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Note {
    issue: u8,
    lines: Vec<String>,
}

pub fn notes(path: &Path) -> Result<Vec<Note>, String> {
    let mut data = vec![];
    materials::regular_file(path)
        .and_then(|f| f.take(65537).read_to_end(&mut data))
        .map_err(|e| e.to_string())?;
    if data.len() > 65536 {
        return Err("公开笔记过长".into());
    }
    let notes: Vec<Note> = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    if notes.is_empty()
        || notes.len() > 64
        || notes.iter().any(|n| {
            n.issue > 3
                || !(1..=8).contains(&n.lines.len())
                || n.lines
                    .iter()
                    .any(|s| blocked(s) || validate_turn(s).is_err())
        })
    {
        return Err("公开笔记格式不正确".into());
    }
    Ok(notes)
}

pub fn blocked(s: &str) -> bool {
    let compact: String = s
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    [
        "高考",
        "高等学校招生",
        "中考",
        "模拟卷",
        "试卷",
        "参考答案",
        "题库",
        "真题",
        "gaokao",
        "collegeentranceexam",
        "examquestions",
        "answersheet",
    ]
    .iter()
    .any(|w| compact.contains(w))
}

fn term(s: &str) -> bool {
    let len = s.chars().count();
    (2..=36).contains(&len)
        && !blocked(s)
        && s.chars()
            .all(|c| c.is_ascii_alphabetic() || c == ' ' || ('\u{4e00}'..='\u{9fff}').contains(&c))
        && s.split_whitespace().count() <= 4
        && (!s.is_ascii() || s.split_whitespace().any(|w| w.len() >= 5))
}

// Quotes and maximal phrases that recur across distinct sentences are candidates.
// Terms are not taken from search snippets that have not passed the read filter.
fn phrases(lines: &[String]) -> Vec<String> {
    let mut terms = Vec::new();
    let mut add = |s: &str| {
        let s = s.trim();
        if term(s) && !terms.iter().any(|v: &String| v.eq_ignore_ascii_case(s)) && terms.len() < 48
        {
            terms.push(s.to_owned());
        }
    };
    for line in lines {
        for part in line.split('“').skip(1) {
            if let Some((word, _)) = part.split_once('”') {
                add(word);
            }
        }
    }
    for (j, s) in lines.iter().enumerate() {
        let rest = &lines[j + 1..];
        for part in s.split(|c: char| !c.is_alphabetic() && c != ' ') {
            if part.is_ascii() {
                let words = part.split_whitespace().collect::<Vec<_>>();
                for n in [3, 2, 1] {
                    for chunk in words.windows(n) {
                        let p = chunk.join(" ");
                        if (n > 1 || p.len() > 6)
                            && term(&p)
                            && rest.iter().any(|t| {
                                t.match_indices(&p).any(|(at, _)| {
                                    !t[..at].ends_with(char::is_alphabetic)
                                        && !t[at + p.len()..].starts_with(char::is_alphabetic)
                                })
                            })
                        {
                            add(&p);
                        }
                    }
                }
            } else {
                let chars = part.chars().collect::<Vec<_>>();
                let mut pos = 0;
                while pos + 2 <= chars.len() {
                    let mut advance = 1;
                    for n in (2..=6.min(chars.len() - pos)).rev() {
                        let p = chars[pos..pos + n].iter().collect::<String>();
                        if rest.iter().any(|t| t.contains(&p)) {
                            add(&p);
                            advance = n;
                            break;
                        }
                    }
                    pos += advance;
                }
            }
        }
    }
    terms
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Journal {
    attempts: u64,
    pages: u64,
    experiments: u64,
    errors: u64,
    retry_at: u64,
    streak: u32,
    queries: Vec<String>,
    urls: Vec<String>,
    public: Vec<String>,
    missed: Option<String>,
    last: Value,
    recent: Vec<Value>,
    error: Option<String>,
    plan: Value,
}
#[derive(Default)]
pub struct Worker {
    pending: Option<JoinHandle<Result<Found, String>>>,
}
struct Found {
    source: Source,
    lines: Vec<String>,
    kind: &'static str,
    hits: usize,
}

fn push<T>(v: &mut Vec<T>, item: T, limit: usize) {
    if v.len() >= limit {
        v.remove(0);
    }
    v.push(item);
}

fn search(query: &str, reader: &Reader, seen: &[String]) -> Result<Found, String> {
    let client = Searcher::with_http();
    let mut sources = client.search_reading(query)?;
    sources.retain(|s| {
        !blocked(&s.title)
            && !blocked(&s.snippet)
            && !blocked(&s.url)
            && !s.url.contains("wikipedia.org/")
            && !seen.contains(&s.url)
    });
    let hits = sources.len();
    for _ in 0..hits.min(4) {
        let names = sources.iter().map(|s| s.title.clone()).collect::<Vec<_>>();
        let i = reader
            .select_topic(&names, &[query.to_owned()], Some(query), &Device::Cpu)?
            .unwrap_or(0);
        let source = sources.remove(i);
        let mut materials = vec![];
        if !source.url.starts_with("https://doi.org/")
            && let Ok((title, text)) = client.read_public_article(&source.url)
            && !blocked(&title)
            && !blocked(&text)
        {
            materials.push(("page", text));
        }
        materials.push((
            if source.url.starts_with("https://doi.org/") {
                "abstract"
            } else {
                "snippet"
            },
            source.snippet.clone(),
        ));
        for (kind, text) in materials {
            let mut groups = feed::passages(&text);
            if groups.is_empty() {
                groups = feed::passages(&text.replace(['，', ',', '；', ';'], "\n"));
            }
            if let Some(lines) = groups
                .into_iter()
                .find(|lines| lines.iter().all(|s| validate_turn(s).is_ok()))
            {
                return Ok(Found {
                    source,
                    lines,
                    kind,
                    hits,
                });
            }
        }
    }
    Err("未找到未读且有足够句子的相关材料".into())
}

impl Journal {
    fn choose(&mut self, study: &Study, notes: &[Note], device: &Device) -> Result<String, String> {
        let issue = study.curiosity();
        let mut sources: Vec<_> = notes.iter().map(|n| (&n.lines, n.issue, "notes")).collect();
        let total = sources.len();
        if total > 0 {
            sources.rotate_left((self.attempts as usize) % total);
        }
        sources.sort_by_key(|(_, topic, _)| *topic != issue);
        if !self.public.is_empty() {
            sources.insert(
                if self.attempts % 3 == 1 {
                    0
                } else {
                    1.min(sources.len())
                },
                (&self.public, issue, "public"),
            );
        }
        for allow_old in [false, true] {
            for &(lines, tag, origin) in &sources {
                let mut candidates = phrases(lines);
                candidates.retain(|s| {
                    allow_old || !self.queries.iter().any(|prev| prev.eq_ignore_ascii_case(s))
                });
                if candidates.is_empty() {
                    continue;
                }
                let gap = if origin == "public" {
                    self.missed.as_deref()
                } else {
                    None
                };
                if let Some(i) = study
                    .reader()
                    .select_topic(&candidates, lines, gap, device)?
                {
                    let query = candidates[i].clone();
                    self.plan = json!({"issue":issue,"topic":tag,"origin":origin,"query":query,"choices":candidates.len()});
                    push(&mut self.queries, query.clone(), 24);
                    return Ok(query);
                }
            }
        }
        Err("没有合适的公开检索词".into())
    }

    fn accept(&mut self, item: Found, study: &mut Study, device: &Device) -> Result<(), String> {
        let Found {
            source,
            lines,
            kind,
            hits,
        } = item;
        study.investigate(&lines, device)?;
        let log = &study.summary()["inquiry"];
        let experiment = if log["last"]["attempt"] == log["attempts"] {
            self.experiments += 1;
            log["last"].clone()
        } else {
            Value::Null
        };
        // Do not select the next topic using the outcome of a reserved check.
        self.missed = (0..2)
            .find(|&i| {
                experiment["recorded"] == 2
                    && experiment["predictions"][i] != experiment["evidence"][i]
            })
            .and_then(|i| experiment["evidence"][i].as_str())
            .filter(|s| term(s))
            .map(str::to_owned);
        self.pages += 1;
        self.streak = 0;
        self.error = None;
        push(&mut self.urls, source.url.clone(), 64);
        self.public = lines;
        let entry = json!({"plan":self.plan,"title":source.title,"url":source.url,"kind":kind,
            "hits":hits,"experiment":experiment["attempt"],"both_correct":experiment["both_correct"]});
        push(&mut self.recent, entry.clone(), 8);
        self.last = entry;
        self.last["lines"] = json!(self.public);
        self.last["verification"] = experiment;
        Ok(())
    }

    fn fail(&mut self, now: u64, e: String) {
        self.errors += 1;
        self.streak = (self.streak + 1).min(5);
        self.retry_at = now.saturating_add(30 << self.streak);
        self.error = Some(e.chars().filter(|c| !c.is_control()).take(240).collect());
    }

    pub fn summary(&self, enabled: bool, worker: &Worker) -> Value {
        json!({"enabled":enabled,"in_flight":worker.pending.is_some(),"attempts":self.attempts,
            "pages":self.pages,"experiments":self.experiments,"errors":self.errors,
            "error":self.error,"retry_at":self.retry_at,"plan":self.plan,"last":self.last,"recent":self.recent})
    }
}

impl Worker {
    pub fn tick(
        &mut self,
        now: u64,
        j: &mut Journal,
        notes: &[Note],
        study: &mut Study,
        device: &Device,
    ) -> bool {
        if let Some(job) = &self.pending {
            if !job.is_finished() {
                return false;
            }
            let result = self
                .pending
                .take()
                .unwrap()
                .join()
                .map_err(|_| "搜索线程异常".to_string())
                .and_then(|x| x)
                .and_then(|item| j.accept(item, study, device));
            if let Err(e) = result {
                j.fail(now, e);
                return false;
            }
            return true;
        }
        if now < j.retry_at {
            return false;
        }
        let query = match j.choose(study, notes, device) {
            Ok(q) => q,
            Err(e) => {
                j.fail(now, e);
                return false;
            }
        };
        let seen = j.urls.clone();
        let reader = study.reader().clone();
        j.attempts += 1;
        j.retry_at = now.saturating_add(45);
        match thread::Builder::new()
            .name("nncoss-search".into())
            .spawn(move || search(&query, &reader, &seen))
        {
            Ok(job) => self.pending = Some(job),
            Err(e) => j.fail(now, e.to_string()),
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn choose_only_public_text_and_learn_from_new_material() {
        let notes = [Note {
            issue: 0,
            lines: vec!["看见了“潮汐”和“月亮”。".into()],
        }];
        let mut study = Study::default();
        let mut j = Journal::default();
        let query = j.choose(&study, &notes, &Device::Cpu).unwrap();
        assert!(["潮汐", "月亮"].contains(&query.as_str()));
        let item = Found {
            source: Source {
                title: "记录".into(),
                url: "https://example.org".into(),
                snippet: String::new(),
            },
            lines: vec!["清晨测量水位。".into(), "傍晚测量水位。".into()],
            kind: "abstract",
            hits: 3,
        };
        j.accept(item, &mut study, &Device::Cpu).unwrap();
        assert_eq!(j.pages, 1);
        assert!(j.experiments > 0);
        j.attempts = 1;
        assert_eq!(j.choose(&study, &notes, &Device::Cpu).unwrap(), "测量水位");
        assert_ne!(j.plan["origin"], "notes");
        assert!(blocked("高 考 试题"));
        assert!(!term("secret@localhost"));
        assert!(!term("and a"));
        assert!(phrases(&["reading".into(), "spreading".into()]).is_empty());
        assert!(
            phrases(&["start reading".into(), "reading matters".into()])
                .contains(&"reading".to_string())
        );
        assert!(phrases(&["outside".into()]).is_empty());
    }
}
