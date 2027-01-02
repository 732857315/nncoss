//! Read-only inference for an already completed school run. No rubric, feedback,
//! network, per-subject logic or generative model. Each item starts with empty context.
use nncoss_encoder::{reading::Reader, validate_turn};
use nncoss_nn::Device;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap},
    env,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Terms = BTreeSet<String>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    id: usize,
    context: String,
    ask: String,
    choices: Vec<String>,
    multi: bool,
}

fn terms(s: &str) -> Terms {
    let mut set = Terms::new();
    let mut word = String::new();
    let mut prev = None;
    for c in s.chars().chain([' ']) {
        if c.is_ascii_alphanumeric() {
            word.push(c.to_ascii_lowercase());
            prev = None;
            continue;
        }
        if !word.is_empty() {
            set.insert(std::mem::take(&mut word));
        }
        if c.is_alphabetic() {
            set.insert(c.to_string());
            if let Some(p) = prev {
                set.insert(format!("{p}{c}"));
            }
            prev = Some(c);
        } else {
            prev = None;
        }
    }
    set
}

#[derive(Default)]
struct Library {
    pages: Vec<Vec<String>>,
    index: HashMap<String, Vec<usize>>,
}
impl Library {
    fn open(root: &Path, count: usize) -> Result<Self> {
        let mut lib = Self::default();
        if count == 0 {
            return Ok(lib);
        }
        for line in BufReader::new(File::open(root.join("read.jsonl"))?)
            .lines()
            .take(count)
        {
            let page: Vec<String> = serde_json::from_str(&line?)?;
            for t in terms(&page.join(" ")) {
                lib.index.entry(t).or_default().push(lib.pages.len());
            }
            lib.pages.push(page);
        }
        if lib.pages.len() != count {
            return Err("阅读记录不完整".into());
        }
        Ok(lib)
    }
    fn retrieve(&self, query: &Terms) -> Vec<&str> {
        let mut weights = vec![0u64; self.pages.len()];
        for term in query {
            if let Some(docs) = self.index.get(term) {
                if docs.len() * 5 > self.pages.len().max(5) {
                    continue;
                }
                let weight = (self.pages.len() as u64 / docs.len() as u64).ilog2() as u64 + 1;
                for &i in docs {
                    weights[i] += weight * weight;
                }
            }
        }
        let mut pages = weights
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 0)
            .collect::<Vec<_>>();
        pages.sort_unstable_by_key(|&(i, s)| (std::cmp::Reverse(s), i));
        let mut sentences = pages
            .iter()
            .take(6)
            .flat_map(|&(i, _)| self.pages[i].iter())
            .map(|s| (terms(s).intersection(query).count(), s.as_str()))
            .filter(|&(n, _)| n > 0)
            .collect::<Vec<_>>();
        sentences.sort_by_key(|v| std::cmp::Reverse(v.0));
        sentences.into_iter().take(6).map(|(_, s)| s).collect()
    }
}

fn overlap(a: &Terms, b: &Terms) -> usize {
    (32 * a.intersection(b).count()).div_ceil(a.len().max(1))
}
fn labels(scores: &[f32], multi: bool) -> String {
    let best = scores.iter().copied().fold(0.0, f32::max);
    if best <= 0.0 {
        return String::new();
    }
    let picks = scores
        .iter()
        .enumerate()
        .filter(|&(_, s)| {
            if multi {
                *s * 5.0 >= best * 4.0
            } else {
                *s == best
            }
        })
        .map(|(i, _)| char::from(b'A' + i as u8))
        .collect::<String>();
    if (!multi && picks.len() != 1) || picks.len() == scores.len() {
        return String::new();
    }
    picks
}
fn infer(reader: &Reader, lib: &Library, q: &Item) -> Result<String> {
    let ask = q.ask.split_whitespace().collect::<Vec<_>>().join(" ");
    let question = terms(&ask);
    let context = terms(&q.context);
    let mut query = question.clone();
    query.extend(context.iter().cloned());
    let evidence = lib.retrieve(&query);
    if q.choices.is_empty() {
        // Use the reader's own span extractor. A fragment is never expanded into an essay.
        if validate_turn(&ask).is_err() {
            return Ok(String::new());
        }
        let mut inputs = q
            .context
            .split_inclusive(['。', '！', '？', '!', '?', '.', '\n'])
            .map(str::trim)
            .filter(|s| validate_turn(s).is_ok())
            .collect::<Vec<_>>();
        inputs.sort_by_key(|s| std::cmp::Reverse(terms(s).intersection(&question).count()));
        let lines = inputs
            .into_iter()
            .take(10)
            .chain(evidence)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        return Ok(reader
            .answer(&lines, &ask, &Device::Cpu)?
            .unwrap_or_default());
    }
    let notes = terms(&evidence.join(" "));
    let all = query.union(&notes).cloned().collect::<Terms>();
    let mut rows = Vec::new();
    for choice in &q.choices {
        let words = terms(choice);
        let support = overlap(&words, &all);
        let written = overlap(&words, &context);
        let learned = overlap(&words, &notes);
        let anchor = overlap(&words, &question);
        let link = evidence
            .iter()
            .map(|s| overlap(&words, &terms(s)))
            .max()
            .unwrap_or(0);
        // All attributes depend only on raw text, never on the displayed letter or slot.
        rows.push(if support == 0 {
            [0; 8]
        } else {
            [
                support,
                written.max(learned),
                anchor,
                link,
                32 - anchor,
                written,
                learned,
                32 / (1 + words.len() / 4),
            ]
            .map(|v| v as i16)
        });
    }
    let mut scores = reader.evidence_scores(&rows, &Device::Cpu)?;
    for (s, r) in scores.iter_mut().zip(rows) {
        if r[0] == 0 {
            *s = 0.0;
        }
    }
    Ok(labels(&scores, q.multi))
}

// Local second line of defence against replaying an already exported file under
// a different name. The authoring tool separately checks individual items.
fn paper_id(questions: &[Item]) -> u64 {
    let mut content = questions
        .iter()
        .map(|q| {
            let mut options = q.choices.iter().collect::<Vec<_>>();
            options.sort_unstable();
            json!([q.context, q.ask, options]).to_string()
        })
        .collect::<Vec<_>>();
    content.sort_unstable();
    content.join("\n").bytes().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
fn run(dir: &Path, paper: &Path, out: &Path) -> Result<()> {
    let root = dir.parent().ok_or("缺少课程目录")?;
    let status: Value = serde_json::from_reader(File::open(root.join("status.json"))?)?;
    if status["stage"] != "completed" {
        return Err("学习尚未结束".into());
    }
    let coverage: Value = serde_json::from_reader(File::open(dir.join("coverage.json"))?)?;
    let count = usize::try_from(coverage["units"].as_u64().ok_or("没有阅读记录")?)?;
    let reader: Reader = serde_json::from_reader(File::open(dir.join("reader.json"))?)?;
    reader.validate()?;
    let lib = Library::open(root, count)?;
    let mut questions = Vec::new();
    for line in BufReader::new(File::open(paper)?).lines() {
        let q: Item = serde_json::from_str(&line?)?;
        if q.id != questions.len() + 1
            || q.ask.trim().is_empty()
            || q.choices.len() > 26
            || q.choices.len() == 1
            || (q.multi && q.choices.is_empty())
        {
            return Err("无效的盲卷".into());
        }
        questions.push(q);
    }
    if questions.is_empty() {
        return Err("空卷".into());
    }
    if out.exists() {
        return Err("答卷已存在".into());
    }
    let used = Path::new("tmp/code-encoder/used-papers");
    std::fs::create_dir_all(used)?;
    File::create_new(used.join(format!("{:016x}", paper_id(&questions))))
        .map_err(|e| format!("已用试卷或登记失败，停止作答 {e}"))?;
    let mut dest = BufWriter::new(File::create_new(out)?);
    for q in questions {
        let answer = infer(&reader, &lib, &q)?;
        serde_json::to_writer(&mut dest, &json!({"id":q.id,"answer":answer}))?;
        writeln!(dest)?;
    }
    dest.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("assess 结课课程中的快照目录 盲卷.jsonl 新答卷.jsonl".into());
    }
    run(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuse_keys_and_indeterminate_choices() {
        let prompt = json!({"id":1,"ask":"看一看","context":"","choices":[],"multi":false,"key":"forbidden"});
        assert!(serde_json::from_value::<Item>(prompt).is_err());
        assert_eq!(labels(&[1.0, 1.0, 0.0], false), "");
        assert_eq!(labels(&[0.0, 0.0], true), "");
        assert_eq!(labels(&[5.0, 4.0, 1.0], true), "AB");
        assert!(
            Reader::default()
                .evidence_scores(&[[33; 8]], &Device::Cpu)
                .is_err()
        );
    }
    #[test]
    fn choice_order_does_not_leak_into_evidence() {
        let mut item = Item {
            id: 1,
            ask: "晚安。".into(),
            context: "云朵飘过。".into(),
            choices: vec!["云朵".into(), "石头".into()],
            multi: false,
        };
        let reader = Reader::default();
        let lib = Library::default();
        assert_eq!(infer(&reader, &lib, &item).unwrap(), "A");
        let fingerprint = paper_id(std::slice::from_ref(&item));
        item.choices.reverse();
        assert_eq!(fingerprint, paper_id(std::slice::from_ref(&item)));
        assert_eq!(infer(&reader, &lib, &item).unwrap(), "B");
        item.choices.clear();
        item.context.clear();
        assert!(infer(&reader, &lib, &item).unwrap().is_empty());
    }
}
