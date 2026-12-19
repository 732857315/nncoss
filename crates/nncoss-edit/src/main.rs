use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use nncoss_edit::evolve::{
    EvolutionConfig, EvolutionEngine, ProbeEvaluator, StochasticMutator, Verdict, load_probes,
};
use nncoss_edit::{
    Edit, ModelFile, PackageTensorEdit, Target, diff_models, format_package_summary, merge_models,
    resolve_tensor_group, scale_package_tensors,
};
use nncoss_llm::{self as llm, Model};
use nncoss_nn::Content;
use nncoss_nn::package::{Package, parse_precision};

const USAGE: &str = "用法：
  nncoss-edit inspect <模型.nncoss>
  nncoss-edit apply --input <模型.nncoss> --output <新模型.nncoss> (--plan <改动.json> | --edit <JSON>)... [--dry-run] [--no-verify]
  nncoss-edit scale-tensor --input <模型.nncoss> [--output <新模型.nncoss>] [--group <权重组>] --tensor <张量名> --factor <系数> [--dry-run]
  nncoss-edit diff <模型A.nncoss> <模型B.nncoss>
  nncoss-edit merge --a <模型A.nncoss> --b <模型B.nncoss> --alpha <权重> --output <新模型.nncoss> [--precision f32|int8|q4]
  nncoss-edit evolve --model <模型.nncoss> --probes <探针.jsonl> [--workdir tmp/evolve] [--generations 50] [--goal <目标>] [--seed 42] [--out <最优.nncoss>]

改写对话模型包中的解码器（支持 f32、Q4、INT8 块 32／64 与 bf16 嵌入），分词器等其余内容原样保留；
inspect 与 scale-tensor 同时支持任意通用 .nncoss 模型包（含 MoE、quant_tensors、视觉、ASR 与 TTS），
并在写出模型包时附带 edits.json 或 merge.json 记录。

改动计划是 JSON 数组，每项形如：
  {\"op\": \"scale\", \"target\": \"mlp\", \"layer\": 1, \"index\": [2997], \"factor\": 0.0}
target 可选 mlp、gate、kv_head、q_head、q_norm、k_norm、attn_norm、ffn_norm、final_norm、
q_bias、k_bias、v_bias、token、lm_head；index 为空表示该张量的全部行或元素。
删除整层：
  {\"op\": \"drop_layers\", \"layers\": [20, 21]}
删除后层号从 0 重新连续编号，计划中排在它后面的改动使用新层号。
删除子层（输出投影置零，nncoss-llm 会整块跳过）：
  {\"op\": \"drop_sublayer\", \"part\": \"mlp\", \"layers\": [12, 13]}
part 可选 mlp、attention。";

fn inspect(path: &Path) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    let decoder = match llm::decoder_bytes(path) {
        Ok(bytes) => bytes,
        Err(dense_err) => {
            if let Ok(package) = Package::open(path) {
                return format_package_summary(&package, &mut out);
            }
            return Err(dense_err);
        }
    };
    let file = ModelFile::parse(decoder)?;
    let config = file.config();
    let format = if config.quantized {
        "q4".to_string()
    } else if config.int8 {
        format!("int8(block={})", config.int8_block)
    } else {
        "f32".to_string()
    };
    let _ = writeln!(
        out,
        "vocab={} hidden={} intermediate={} layers={} heads={}/{} head_dim={} format={} bf16_embed={} tied={}",
        config.vocab_size,
        config.hidden_size,
        config.intermediate_size,
        config.layer_count,
        config.head_count,
        config.kv_head_count,
        config.head_dim,
        format,
        config.bf16_embeddings,
        config.tied_embeddings
    );
    for tensor in file.tensors() {
        let layer = tensor
            .layer
            .map(|layer| layer.to_string())
            .unwrap_or_else(|| "-".to_string());
        let dtype = if tensor.quantized {
            " q4"
        } else if tensor.int8 {
            " int8"
        } else if tensor.bf16 {
            " bf16"
        } else {
            " f32"
        };
        let line = writeln!(
            out,
            "{layer:>3} {:<26} offset={:<12} {}x{}{dtype}",
            tensor.kind, tensor.offset, tensor.rows, tensor.columns
        );
        if line.is_err() {
            break;
        }
    }
    Ok(())
}

fn apply(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut input, mut output, mut edits, mut verify, mut dry_run) =
        (None, None, Vec::new(), true, false);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} 需要参数"));
        match arg.as_str() {
            "--input" => input = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--plan" => {
                let path = value()?;
                let text = fs::read_to_string(&path)
                    .map_err(|error| format!("无法读取 {path}: {error}"))?;
                let plan: Vec<Edit> = serde_json::from_str(&text)
                    .map_err(|error| format!("{path} 格式错误: {error}"))?;
                edits.extend(plan);
            }
            "--edit" => edits.push(
                serde_json::from_str(&value()?)
                    .map_err(|error| format!("--edit 格式错误: {error}"))?,
            ),
            "--dry-run" => dry_run = true,
            "--no-verify" => verify = false,
            other => return Err(format!("未知参数 {other}\n\n{USAGE}")),
        }
    }
    let input = input.ok_or(USAGE)?;
    if !dry_run && output.is_none() {
        return Err(format!(
            "需要 --output <新模型.nncoss>（或使用 --dry-run）\n\n{USAGE}"
        ));
    }
    if edits.is_empty() {
        return Err(format!("没有指定任何改动\n\n{USAGE}"));
    }
    let mut file = ModelFile::parse(llm::decoder_bytes(&input)?)?;
    if file.config().tied_embeddings
        && edits.iter().any(|edit| {
            matches!(
                edit,
                Edit::Scale {
                    target: Target::Token,
                    ..
                }
            )
        })
    {
        eprintln!(
            "提示：该模型共享 embed_tokens 与 lm_head，缩放 token 会同时影响输入嵌入与输出层。"
        );
    }
    let mut total = 0;
    for (number, edit) in edits.iter().enumerate() {
        let changed = file
            .apply(edit)
            .map_err(|error| format!("第 {} 项改动失败：{error}", number + 1))?;
        total += changed;
    }
    if verify {
        Model::from_bytes(file.bytes())
            .map_err(|error| format!("改动后的模型无法加载：{error}"))?;
    }
    if dry_run {
        println!(
            "[dry-run] 预演 {} 项改动成功，预计修改 {total} 个数值（未写出文件）",
            edits.len()
        );
        return Ok(());
    }
    let output = output.expect("已检查");
    let provenance = serde_json::json!({
        "source": input.display().to_string(),
        "changed_values": total,
        "edits": edits,
    });
    let extra = vec![(
        "edits.json".to_string(),
        Content::Bytes(serde_json::to_vec_pretty(&provenance).unwrap_or_default()),
    )];
    llm::replace_decoder_with_extra(&input, file.into_bytes(), extra, &output)?;
    println!(
        "已应用 {} 项改动，修改 {total} 个数值，写入 {}",
        edits.len(),
        output.display()
    );
    Ok(())
}

fn diff(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let a_path = PathBuf::from(args.next().ok_or(USAGE)?);
    let b_path = PathBuf::from(args.next().ok_or(USAGE)?);
    let a = ModelFile::parse(llm::decoder_bytes(&a_path)?)?;
    let b = ModelFile::parse(llm::decoder_bytes(&b_path)?)?;
    let diffs = diff_models(&a, &b)?;
    let mut out = std::io::stdout().lock();
    let mut changed_tensors = 0usize;
    let mut peak = 0.0f32;
    for item in &diffs {
        if item.changed == 0 {
            continue;
        }
        changed_tensors += 1;
        peak = peak.max(item.max_abs);
        let layer = item
            .layer
            .map(|l| l.to_string())
            .unwrap_or_else(|| "-".to_string());
        let _ = writeln!(
            out,
            "{layer:>3} {:<26} changed={}/{} max_abs={:.6} l2={:.6}",
            item.kind, item.changed, item.total, item.max_abs, item.l2
        );
    }
    let _ = writeln!(
        out,
        "共对比 {} 个张量，{} 个存在差异，最大绝对差 {:.6}",
        diffs.len(),
        changed_tensors,
        peak
    );
    Ok(())
}

fn merge(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut a_path, mut b_path, mut output, mut alpha, mut precision) =
        (None, None, None, None, None);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} 需要参数"));
        match arg.as_str() {
            "--a" => a_path = Some(PathBuf::from(value()?)),
            "--b" => b_path = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--alpha" => {
                let text = value()?;
                alpha = Some(
                    text.parse::<f32>()
                        .map_err(|_| format!("--alpha 不是有效数字：{text}"))?,
                );
            }
            "--precision" => precision = Some(parse_precision(&value()?)?),
            other => return Err(format!("未知参数 {other}\n\n{USAGE}")),
        }
    }
    let a_path = a_path.ok_or(USAGE)?;
    let b_path = b_path.ok_or(USAGE)?;
    let output = output.ok_or(USAGE)?;
    let alpha = alpha.ok_or("缺少 --alpha <权重>")?;
    let a = ModelFile::parse(llm::decoder_bytes(&a_path)?)?;
    let b = ModelFile::parse(llm::decoder_bytes(&b_path)?)?;
    let precision = precision.unwrap_or_else(|| {
        if a.config().quantized && b.config().quantized {
            nncoss_llm::WritePrecision::Q4
        } else if a.config().int8 || a.config().quantized {
            nncoss_llm::WritePrecision::Int8
        } else {
            nncoss_llm::WritePrecision::F32
        }
    });
    let merged = merge_models(&a, &b, alpha, precision)?;
    Model::from_bytes(&merged).map_err(|error| format!("合并后的模型无法加载：{error}"))?;
    let provenance = serde_json::json!({
        "a": a_path.display().to_string(),
        "b": b_path.display().to_string(),
        "alpha": alpha,
    });
    let extra = vec![(
        "merge.json".to_string(),
        Content::Bytes(serde_json::to_vec_pretty(&provenance).unwrap_or_default()),
    )];
    llm::replace_decoder_with_extra(&a_path, merged, extra, &output)?;
    println!(
        "已按 (1 - {alpha})·A + {alpha}·B 合并写入 {}",
        output.display()
    );
    Ok(())
}

fn scale_tensor(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut input, mut output, mut group, mut tensor, mut factor, mut dry_run) =
        (None, None, None, None, None, false);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} 需要参数"));
        match arg.as_str() {
            "--input" => input = Some(PathBuf::from(value()?)),
            "--output" => output = Some(PathBuf::from(value()?)),
            "--group" => group = Some(value()?),
            "--tensor" => tensor = Some(value()?),
            "--factor" => {
                let text = value()?;
                factor = Some(
                    text.parse::<f32>()
                        .map_err(|_| format!("--factor 不是有效数字：{text}"))?,
                );
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("未知参数 {other}\n\n{USAGE}")),
        }
    }
    let input = input.ok_or(USAGE)?;
    let name = tensor.ok_or("缺少 --tensor <张量名>")?;
    let factor = factor.ok_or("缺少 --factor <系数>")?;
    if !dry_run && output.is_none() {
        return Err(format!(
            "需要 --output <新模型.nncoss>（或使用 --dry-run）\n\n{USAGE}"
        ));
    }
    let group = match group {
        Some(g) => g,
        None => resolve_tensor_group(&Package::open(&input)?, &name)?,
    };
    let edits = [PackageTensorEdit {
        group,
        name: name.clone(),
        factor,
    }];
    let changed = scale_package_tensors(&input, output.as_deref(), &edits, dry_run)?;
    if dry_run {
        println!("[dry-run] 预演成功，张量 {name} 预计修改 {changed} 个数值（未写出文件）");
    } else {
        println!(
            "已缩放张量 {name}（修改 {changed} 个数值），写入 {}",
            output.expect("checked").display()
        );
    }
    Ok(())
}

fn evolve(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut probes_path: Option<PathBuf> = None;
    let mut workdir = PathBuf::from("tmp/evolve");
    let mut out_path: Option<PathBuf> = None;
    let mut generations = 50usize;
    let mut seed = 42u64;
    let mut goal: Option<String> = None;
    let mut scale_step = 0.05f32;
    let mut no_structural = false;

    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} 缺少参数"));
        match flag.as_str() {
            "--model" | "--input" => model_path = Some(PathBuf::from(value()?)),
            "--probes" => probes_path = Some(PathBuf::from(value()?)),
            "--workdir" => workdir = PathBuf::from(value()?),
            "--out" | "--output" => out_path = Some(PathBuf::from(value()?)),
            "--generations" => {
                generations = value()?.parse().map_err(|_| "--generations 须为非负整数")?;
            }
            "--seed" => seed = value()?.parse().map_err(|_| "--seed 须为整数")?,
            "--goal" => goal = Some(value()?),
            "--step" => scale_step = value()?.parse().map_err(|_| "--step 须为浮点数")?,
            "--no-structural" => no_structural = true,
            other => return Err(format!("未知参数 {other}\n\n{USAGE}")),
        }
    }
    let model_path = model_path.ok_or("缺少 --model <模型.nncoss>")?;
    let probes_path = probes_path.ok_or("缺少 --probes <探针.jsonl>")?;
    let decoder = llm::decoder_bytes(&model_path)?;
    let probes = load_probes(&probes_path)?;

    let mut cfg = EvolutionConfig {
        workdir: workdir.clone(),
        ..EvolutionConfig::default()
    };
    if let Some(g) = goal {
        cfg.goal = g;
    }
    let mut evaluator = ProbeEvaluator::new(probes.clone());
    let mut engine = EvolutionEngine::start(cfg, &decoder, probes, &mut evaluator)?;
    let mut proposer = StochasticMutator::new(seed);
    proposer.scale_step = scale_step.clamp(0.001, 0.5);
    proposer.allow_structural = !no_structural;

    println!(
        "自治进化启动：初始世代={}，当前 champion_score={:.5}，工作目录={}",
        engine.generation(),
        engine.champion_score(),
        workdir.display()
    );
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut promoted = 0usize;
    let mut rolled_back = 0usize;
    for _ in 0..generations {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let rec = engine.step(&mut proposer, &mut evaluator)?;
        match rec.verdict {
            Verdict::Promoted => promoted += 1,
            Verdict::RolledBack => rolled_back += 1,
            Verdict::Rejected => {}
        }
        println!(
            "gen {:04} [{:?}] score={:?} champ={:.5} layers={} ({} ms) | {} | {}",
            rec.generation,
            rec.verdict,
            rec.score,
            rec.champion_score,
            rec.layers,
            rec.elapsed_ms,
            rec.hypothesis,
            rec.note
        );
    }
    if let Some(out) = out_path {
        if model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e == "nncoss")
        {
            let summary = serde_json::json!({
                "mode": "self_evolve",
                "source": model_path.display().to_string(),
                "generations": engine.generation(),
                "champion_score": engine.champion_score(),
                "champion_sha256": engine.champion_sha(),
                "promoted": promoted,
                "rolled_back": rolled_back,
            });
            let extra = vec![(
                "evolve.json".to_string(),
                Content::Bytes(serde_json::to_vec_pretty(&summary).unwrap_or_default()),
            )];
            llm::replace_decoder_with_extra(
                &model_path,
                engine.champion_bytes().to_vec(),
                extra,
                &out,
            )?;
        } else {
            fs::write(&out, engine.champion_bytes())
                .map_err(|e| format!("写出 {} 失败：{e}", out.display()))?;
        }
        println!("已写出最优进化模型：{}", out.display());
    }
    println!(
        "自治进化结束：总世代={}，晋升={}，宕机回滚={}，最终 champion_score={:.5}",
        engine.generation(),
        promoted,
        rolled_back,
        engine.champion_score()
    );
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let result = match args.next().as_deref() {
        Some("inspect") => args
            .next()
            .map(PathBuf::from)
            .ok_or_else(|| USAGE.to_string())
            .and_then(|path| inspect(&path)),
        Some("apply") => apply(args),
        Some("scale-tensor") => scale_tensor(args),
        Some("diff") => diff(args),
        Some("merge") => merge(args),
        Some("evolve") => evolve(args),
        _ => Err(USAGE.to_string()),
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
