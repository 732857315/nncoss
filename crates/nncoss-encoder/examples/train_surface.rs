//! Train the experimental text realizer with nncoss only. The fixed, reviewed
//! reading set is independent of the live knowledge index and user sessions.
use nncoss_encoder::reading::surface::{Alphabet, CONTEXT, EOS, UNK, is_audit};
use nncoss_llm::{Model, WritePrecision};
use nncoss_train::{Example, Method, Params, Sampler, Shape, TrainOptions, Trainer};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const BOOK: &str = "modelbook/knowledge/listening";
const SOURCES: [&str; 7] = [
    "wording",
    "voices",
    "retellings",
    "inner_life",
    "noticing",
    "perspective_pairs",
    "perspectives",
];

fn arguments() -> Result<(PathBuf, usize, usize)> {
    let mut args = env::args().skip(1);
    let (mut out, mut steps, mut batch) = (None, None, None);
    while let Some(key) = args.next() {
        let value = args.next().ok_or("选项缺少参数")?;
        match key.as_str() {
            "--out" if out.is_none() => out = Some(PathBuf::from(value)),
            "--steps" if steps.is_none() => steps = Some(value.parse::<usize>()?),
            "--batch" if batch.is_none() => batch = Some(value.parse::<usize>()?),
            _ => return Err(format!("未知或重复选项 {key}").into()),
        }
    }
    let out = out.ok_or("需要 --out model/新目录")?;
    let (steps, batch) = (steps.unwrap_or(500), batch.unwrap_or(4));
    if steps == 0 || !(1..=64).contains(&batch) {
        return Err("步数须为正，批量须在 1 至 64 之间".into());
    }
    check_output(&out)?;
    Ok((out, steps, batch))
}

fn check_output(path: &Path) -> Result<()> {
    let root = Path::new("model");
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.is_empty()
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        || path != root.join(name)
        || env::current_dir()?.canonicalize()?.join(root) != root.canonicalize()?
        || path.try_exists()?
        || path.is_symlink()
    {
        return Err("输出必须是仓库 model 下不存在的独立目录".into());
    }
    Ok(())
}

fn key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .collect::<String>()
        .to_lowercase()
}

struct Pair {
    source: String,
    target: String,
    kind: &'static str,
}

// Only the two parallel-expression collections use alignment. A matching
// beginning and ending must enclose two distinct, nonempty pieces of text.
fn parallel(lines: &[String]) -> Option<Pair> {
    let words: Vec<_> = lines
        .iter()
        .map(|s| key(s).chars().collect::<Vec<_>>())
        .collect();
    let mut best = None;
    for (i, a) in words.iter().enumerate() {
        for (j, b) in words.iter().enumerate().skip(i + 1) {
            let left = a.iter().zip(b).take_while(|(u, v)| u == v).count();
            let right = a
                .iter()
                .rev()
                .zip(b.iter().rev())
                .take_while(|(u, v)| u == v)
                .count();
            let n = left + right;
            if left >= 2 && right >= 2 && n < a.len().min(b.len()) && 2 * n >= a.len().max(b.len())
            {
                best = best.max(Some((n, i, j)));
            }
        }
    }
    best.map(|(_, i, j)| Pair {
        source: lines[i].clone(),
        target: lines[j].clone(),
        kind: "parallel",
    })
}

fn example_pair(file: &str, lines: &[String]) -> Option<Pair> {
    if !lines
        .iter()
        .all(|s| s.chars().any(|c| ('一'..='鿿').contains(&c)))
    {
        return None;
    }
    if matches!(file, "wording" | "voices") {
        return parallel(lines);
    }
    let lines = if file == "perspectives" {
        &lines[..2]
    } else {
        lines
    };
    let (last, prior) = lines.split_last()?;
    let source = prior.concat();
    if key(&source).contains(&key(last)) {
        return None;
    }
    Some(Pair {
        source,
        target: last.clone(),
        kind: if file == "retellings" {
            "retelling"
        } else {
            "perspective"
        },
    })
}

fn materials() -> Result<(Vec<Pair>, Vec<Pair>, Value)> {
    let root = Path::new(BOOK);
    let mut groups = vec![];
    let mut withheld = BTreeSet::new();
    let base = env::current_dir()?.canonicalize()?.join(root);
    for file in SOURCES {
        let path = root.join(format!("{file}.json"));
        if path.canonicalize()? != base.join(path.file_name().unwrap()) || !path.is_file() {
            return Err("倾听文件越界".into());
        }
        let scenes: Vec<Vec<String>> = serde_json::from_slice(&fs::read(path)?)?;
        for g in scenes {
            if !(2..=8).contains(&g.len())
                || g.iter()
                    .any(|s| s.len() > 1024 || s.chars().any(char::is_control) || key(s).is_empty())
            {
                return Err(format!("{file} 含无效场景").into());
            }
            let audit = is_audit(&g);
            if audit {
                withheld.extend(g.iter().map(|s| key(s)));
            }
            groups.push((file, g, audit));
        }
    }
    let total = groups.len();
    let (mut train, mut audit) = (vec![], vec![]);
    let mut used = BTreeSet::new();
    let mut duplicates = 0usize;
    for (file, g, held) in groups {
        if !held && g.iter().any(|s| withheld.contains(&key(s))) {
            duplicates += 1;
            continue;
        }
        let Some(pair) = example_pair(file, &g) else {
            continue;
        };
        if !used.insert((key(&pair.source), key(&pair.target))) {
            duplicates += 1;
            continue;
        }
        if held {
            audit.push(pair)
        } else {
            train.push(pair)
        }
    }
    Ok((
        train,
        audit,
        json!({"groups":total,"duplicates_excluded":duplicates,"files":SOURCES}),
    ))
}

fn encode(abc: &Alphabet, source: &str, target: &str) -> Option<Example> {
    let mut tokens = abc.prefix(source);
    let start = tokens.len();
    tokens.extend(abc.encode(target));
    if start == 0 || tokens.len() == start || tokens.len() >= CONTEXT {
        return None;
    }
    tokens.push(EOS);
    let mut weights = vec![1.0; tokens.len()];
    weights[..start].fill(0.);
    Some(Example { tokens, weights })
}

// Keep the very same targets and permute sources within each exercise type.
// Pair similar prefix lengths to reduce the position shift in the control.
fn controls(abc: &Alphabet, audit: &[Pair]) -> (Vec<Example>, Vec<Example>) {
    let (mut real, mut wrong) = (vec![], vec![]);
    for kind in ["parallel", "retelling", "perspective"] {
        let mut bucket: Vec<_> = audit.iter().filter(|p| p.kind == kind).collect();
        bucket.sort_by_key(|p| abc.prefix(&p.source).len());
        for pair in bucket.chunks_exact(2) {
            let (a, b) = (pair[0], pair[1]);
            if abc.prefix(&a.source) == abc.prefix(&b.source)
                || abc.encode(&a.target) == abc.encode(&b.target)
            {
                continue;
            }
            if let (Some(x), Some(y), Some(u), Some(v)) = (
                encode(abc, &a.source, &a.target),
                encode(abc, &b.source, &b.target),
                encode(abc, &b.source, &a.target),
                encode(abc, &a.source, &b.target),
            ) {
                real.extend([x, y]);
                wrong.extend([u, v]);
            }
        }
    }
    (real, wrong)
}

fn evaluate(trainer: &Trainer, valid: &[Example], wrong: &[Example]) -> Result<Value> {
    let a = trainer.evaluate(valid);
    let b = trainer.evaluate(wrong);
    if a.weight == 0. || a.weight != b.weight || !a.mean().is_finite() || !b.mean().is_finite() {
        return Err("验证损失无效".into());
    }
    Ok(
        json!({"loss":a.mean(),"accuracy":a.accuracy(),"mismatched_loss":b.mean(),
        "mismatched_accuracy":b.accuracy(),"prefix_gain_nats":b.mean()-a.mean(),"targets":a.weight}),
    )
}

fn main() -> Result<()> {
    let (out, steps, batch) = arguments()?;
    let (data, audit, split) = materials()?;
    let abc = Alphabet::learn(
        data.iter()
            .flat_map(|p| [p.source.as_str(), p.target.as_str()]),
        2048,
    );
    let train: Vec<_> = data
        .iter()
        .filter_map(|p| encode(&abc, &p.source, &p.target))
        .collect();
    let (valid, wrong) = controls(&abc, &audit);
    if train.len() < batch || valid.is_empty() {
        return Err("训练或独立验证样本不足".into());
    }
    let unknown = valid
        .iter()
        .flat_map(|e| e.tokens.iter().zip(&e.weights))
        .filter(|(t, w)| **w > 0. && **t == UNK)
        .count();
    let shape = Shape {
        hidden: 32,
        layers: 1,
        heads: 2,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 64,
    };
    let options = TrainOptions {
        method: Method::Full,
        batch,
        rows: CONTEXT * batch,
        steps,
        learning_rate: 0.006,
        warmup: (steps / 10).min(20),
        seed: 42,
        ..TrainOptions::default()
    };
    let mut trainer = Trainer::new(
        Params::init(shape.config(abc.size(), CONTEXT), options.seed),
        options,
        CONTEXT,
    );
    let mut sampler = Sampler::new(train.len(), options.seed);
    let before = evaluate(&trainer, &valid, &wrong)?;
    let started = Instant::now();
    for step in 1..=steps {
        let rows: Vec<_> = sampler.take(batch).into_iter().map(|i| &train[i]).collect();
        let rep = trainer.train_step(&rows);
        if rep.step != step
            || rep.loss.weight <= 0.
            || !rep.loss.mean().is_finite()
            || !rep.gradient_norm.is_finite()
        {
            return Err(format!("第 {step} 步训练失败").into());
        }
        if step == 1 || step.is_multiple_of(100) || step == steps {
            eprintln!(
                "step {step}/{steps} loss {:.4} elapsed {:.1}s",
                rep.loss.mean(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let after = evaluate(&trainer, &valid, &wrong)?;
    let params = trainer.into_merged();
    let mut weights = vec![];
    params.write(WritePrecision::F32, &mut weights)?;
    if Params::from_model(&Model::from_bytes(&weights).map_err(|e| e.to_string())?) != params {
        return Err("导出的 f32 权重回读不一致".into());
    }
    let metrics = json!({"before":before,"after":after,"split":split,"steps":steps,"batch":batch,
        "seed":options.seed,"learning_rate":options.learning_rate,"warmup":options.warmup,"train_seconds":elapsed,
        "parameters":params.count(),"vocab":abc.size(),"train_pairs":train.len(),"train_too_long":data.len()-train.len(),
        "audit_pairs":audit.len(),"paired_audit":valid.len(),"audit_unknown_targets":unknown});
    check_output(&out)?;
    fs::create_dir(&out)?;
    fs::write(out.join("alphabet.json"), serde_json::to_vec(&abc)?)?;
    fs::write(out.join("weights.nncossllm"), weights)?;
    fs::write(
        out.join("metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    println!("{metrics}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_is_not_supervised_and_the_target_ends_with_eos() {
        let abc = Alphabet::learn(["清晨风起", "船回来了。"].into_iter(), 64);
        let sample = encode(&abc, "清晨风起", "船回来了。").unwrap();
        let n = abc.prefix("清晨风起").len();
        assert_eq!(&sample.tokens[..n], abc.prefix("清晨风起"));
        assert_eq!(sample.trained(), 6);
        assert!(sample.weights[..n].iter().all(|&w| w == 0.));
        assert_eq!(sample.tokens.last(), Some(&EOS));
        assert_eq!(sample.tokens.len(), sample.weights.len());
        assert!(encode(&abc, "清晨风起", &"船".repeat(CONTEXT - n)).is_none());
    }

    #[test]
    fn a_control_changes_only_the_prefix() {
        let pairs = [
            Pair {
                source: "甲乙".into(),
                target: "丙丁".into(),
                kind: "retelling",
            },
            Pair {
                source: "戊己".into(),
                target: "庚辛".into(),
                kind: "retelling",
            },
        ];
        let abc = Alphabet::learn(["甲乙丙丁戊己庚辛"].into_iter(), 64);
        let (real, wrong) = controls(&abc, &pairs);
        assert_eq!(real.len(), 2);
        for (a, b) in real.iter().zip(&wrong) {
            let n = a.tokens.len() - a.trained();
            assert_ne!(a.tokens[..n], b.tokens[..n]);
            assert_eq!(a.tokens[n..], b.tokens[n..]);
            assert_eq!(a.weights, b.weights);
        }
    }

    #[test]
    fn an_unrelated_line_between_two_wordings_is_not_the_target() {
        let lines = [
            "小舟马上收好了书包。",
            "院子的灯亮了。",
            "小舟立刻收好了书包。",
        ]
        .map(String::from);
        let pair = example_pair("wording", &lines).unwrap();
        assert_eq!(pair.source, lines[0]);
        assert_eq!(pair.target, lines[2]);
        let scene = example_pair("retellings", &lines).unwrap();
        assert_eq!(scene.source, lines[..2].concat());
        assert!(!scene.source.contains(&scene.target));
    }
}
