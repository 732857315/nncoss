//! `nncoss verify`：纯 Rust 模型包核验与量化质量对拍（替代原 `check_q4_llm.py`、`check_real_llm.py` 原生侧与 `nncoss_package.py`）。
//!
//! 子命令：
//! - `nncoss verify q4 --model <Q4.nncoss> --reference <f32.nncoss>`：在 7 段内置真实文本上按 teacher forcing
//!   计算 top-1 一致率、平均／最大 KL(f32‖Q4) 与困惑度比值；
//! - `nncoss verify chunked <模型.nncoss> [--chunk-bytes 1048576]`：校验分块流式 `ModelLoader` 加载与整块加载逐位一致；
//! - `nncoss verify inspect <模型.nncoss>`：核验模型包清单、格式、文件大小、整包 SHA-256 与解码器 SHA-256。

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use nncoss_core::sha256::{Sha256, sha256_file};
use nncoss_llm::{self as llm, Model, ModelLoader, Session};
use nncoss_nn::Source;
use nncoss_nn::package::Package;
use nncoss_nn::tokenizer::load_tokenizer;

const USAGE: &str = "\
用法: nncoss verify <子命令> [选项]

纯 Rust 模型包检验、分块加载对拍与 Q4 量化质量验收（零 Python / numpy / ctypes）：

子命令:
  q4        在 7 段内置真实文本上对比 Q4 与 f32 参考模型的 top-1 一致率、KL 散度与困惑度
            选项：--model（或 --q4）<Q4.nncoss> --reference（或 --f32）<f32.nncoss>
                  [--min-top1 0.83] [--max-mean-kl 0.14] [--max-ppl-ratio 1.06]
  chunked   校验流式分块加载与整块加载的 logits 逐位一致
            选项：[--model] <模型.nncoss> [--chunk-bytes 1048576]
  inspect   打印模型包种类、格式、文件／解码器长度、整包与解码器 SHA-256
            选项：<模型.nncoss>
  onnx      纯 Rust 解析并检查 ONNX 模型（IR 版本、算子统计、初始权重形状与参数量，零 Python）
            选项：<模型.onnx>
  docs      纯 Rust 校验仓库 Markdown 文档（必需文件、冲突标记、未闭合代码块与本地链接）
            选项：[仓库根目录]
  -h, --help  显示帮助";

const Q4_SAMPLES: [&str; 7] = [
    "<|im_start|>user\n请简单介绍一下长城的历史。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n长城是中国古代修建的大型军事防御工程。最早的长城出现在春秋战国时期，各诸侯国为了防御邻国和北方游牧民族而修筑城墙。秦始皇统一六国后，把各国的长城连接起来，形成了“万里长城”。此后汉、北魏、北齐、隋等朝代都曾修缮或扩建长城。今天我们看到的大部分长城建于明朝，西起嘉峪关，东至山海关，全长约八千八百多公里。1987 年，长城被列入世界文化遗产名录。<|im_end|>\n",
    "<|im_start|>user\nWhat is the difference between a process and a thread?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA process is an independent program in execution with its own address space, file descriptors and system resources. A thread is a unit of execution inside a process; all threads of a process share its memory and resources but each has its own stack and registers. Creating and switching between threads is usually cheaper than doing the same for processes, but shared memory means threads must synchronize access to common data, for example with mutexes or atomic operations.<|im_end|>\n",
    "<|im_start|>user\n给我讲一个关于老渔夫和海鸥的小故事。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n清晨的海面还笼着一层薄雾，老渔夫王伯像往常一样推着小船下了海。一只受伤的海鸥落在船头，翅膀上缠着一截渔线。王伯放下桨，小心地解开渔线，又从饭盒里掰了半个馒头喂它。海鸥在船上待了三天，伤好后绕着小船飞了两圈才离开。从那以后，每当王伯出海，总有一只海鸥远远跟着，帮他找到鱼群最多的地方。<|im_end|>\n",
    "<|im_start|>user\nWrite a short email asking my manager for a day off next Friday.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSubject: Request for a Day Off on Friday\n\nHi Sarah,\n\nI hope you are doing well. I would like to request a day off next Friday, March 14, to take care of a family matter. I will make sure my current tasks are completed before then, and Tom has agreed to cover any urgent requests while I am away. Please let me know if this works for you.\n\nThank you,\nAlex<|im_end|>\n",
    "<|im_start|>user\n请推导一元二次方程的求根公式。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n对于方程 ax^2 + bx + c = 0（a ≠ 0），先两边同时除以 a，得到 x^2 + (b/a)x + c/a = 0。配方：x^2 + (b/a)x + (b/2a)^2 = (b/2a)^2 - c/a，即 (x + b/2a)^2 = (b^2 - 4ac) / 4a^2。两边开平方得 x + b/2a = ±√(b^2 - 4ac) / 2a，所以 x = (-b ± √(b^2 - 4ac)) / 2a。其中 b^2 - 4ac 称为判别式，它决定了方程实数根的个数。<|im_end|>\n",
    "{\n  \"name\": \"nncoss\",\n  \"version\": \"0.1.0\",\n  \"targets\": [\"wasm32-unknown-unknown\", \"x86_64-apple-darwin\"],\n  \"features\": {\n    \"quantization\": \"q4\",\n    \"threads\": 6,\n    \"speculative\": true\n  },\n  \"models\": [\n    {\"id\": \"qwen3-0.6b\", \"context\": 40960, \"format\": \"nncossllm\"}\n  ]\n}\n",
    "fn fibonacci(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n\nfn main() {\n    for i in 0..10 {\n        println!(\"fib({}) = {}\", i, fibonacci(i));\n    }\n}\n",
];

fn log_softmax_f64(logits: &[f32]) -> (Vec<f64>, usize) {
    let mut best_i = 0;
    let mut max_v = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let vf = f64::from(v);
        if vf > max_v {
            max_v = vf;
            best_i = i;
        }
    }
    let sum: f64 = logits.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
    let log_z = max_v + sum.ln();
    let out = logits.iter().map(|&v| f64::from(v) - log_z).collect();
    (out, best_i)
}

fn run_q4(arguments: Vec<String>) -> Result<(), String> {
    let mut reference = PathBuf::from("model/Qwen3-0.6B-f32.nncoss");
    let mut model_path = PathBuf::from("model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss");
    let mut min_top1 = 0.83_f64;
    let mut max_mean_kl = 0.14_f64;
    let mut max_ppl_ratio = 1.06_f64;
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        let mut next = || iter.next().ok_or_else(|| format!("{arg} 缺少参数值"));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--reference" | "--f32" => reference = PathBuf::from(next()?),
            "--model" | "--q4" => model_path = PathBuf::from(next()?),
            "--min-top1" => min_top1 = next()?.parse().map_err(|_| "--min-top1 无效")?,
            "--max-mean-kl" => max_mean_kl = next()?.parse().map_err(|_| "--max-mean-kl 无效")?,
            "--max-ppl-ratio" => {
                max_ppl_ratio = next()?.parse().map_err(|_| "--max-ppl-ratio 无效")?
            }
            other => return Err(format!("未知参数：{other}")),
        }
    }

    let started = Instant::now();
    let ref_src = Source::open(&reference)?;
    let ref_model = Arc::new(llm::load_decoder(&ref_src, None)?);
    println!(
        "已加载参考模型 {}，耗时 {:.1}s",
        reference.display(),
        started.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    let q4_src = Source::open(&model_path)?;
    let tokenizer = load_tokenizer(&q4_src, None)?;
    let q4_model = Arc::new(llm::load_decoder(&q4_src, None)?);
    println!(
        "已加载待测模型 {}，耗时 {:.1}s",
        model_path.display(),
        t1.elapsed().as_secs_f64()
    );

    let mut agree = 0usize;
    let mut total = 0usize;
    let mut kl_sum = 0.0_f64;
    let mut kl_max = 0.0_f64;
    let mut nll_ref = 0.0_f64;
    let mut nll_q4 = 0.0_f64;

    for (idx, text) in Q4_SAMPLES.iter().enumerate() {
        let enc = tokenizer
            .encode(*text, false)
            .map_err(|e| format!("分词失败：{e}"))?;
        let tokens = enc.get_ids();
        if tokens.len() < 2 {
            continue;
        }
        let mut s_ref = Session::new(Arc::clone(&ref_model), tokens.len())
            .map_err(|e| format!("参考会话创建失败：{e}"))?;
        let mut s_q4 = Session::new(Arc::clone(&q4_model), tokens.len())
            .map_err(|e| format!("待测会话创建失败：{e}"))?;
        let mut sample_agree = 0usize;
        let mut sample_kl_sum = 0.0_f64;
        let mut sample_kl_max = 0.0_f64;
        let positions = tokens.len() - 1;
        for pair in tokens.windows(2) {
            let tok = pair[0];
            let target = pair[1] as usize;
            s_ref.decode(tok).map_err(|e| e.to_string())?;
            s_q4.decode(tok).map_err(|e| e.to_string())?;
            let (exp_lp, exp_top1) =
                log_softmax_f64(s_ref.last_logits().map_err(|e| e.to_string())?);
            let (act_lp, act_top1) =
                log_softmax_f64(s_q4.last_logits().map_err(|e| e.to_string())?);
            if exp_lp.len() != act_lp.len() {
                return Err(format!(
                    "参考模型词表大小 {} 与待测模型 {} 不一致",
                    exp_lp.len(),
                    act_lp.len()
                ));
            }
            if target >= exp_lp.len() {
                return Err(format!(
                    "目标 token {target} 超出模型词表大小 {}",
                    exp_lp.len()
                ));
            }
            if exp_top1 == act_top1 {
                sample_agree += 1;
            }
            let kl: f64 = exp_lp
                .iter()
                .zip(&act_lp)
                .map(|(&p_log, &q_log)| p_log.exp() * (p_log - q_log))
                .sum();
            sample_kl_sum += kl;
            sample_kl_max = sample_kl_max.max(kl);
            nll_ref -= exp_lp[target];
            nll_q4 -= act_lp[target];
        }
        agree += sample_agree;
        total += positions;
        kl_sum += sample_kl_sum;
        kl_max = kl_max.max(sample_kl_max);
        println!(
            "样本 {idx}：{positions} 个位置，top-1 一致 {sample_agree}/{positions}，平均 KL={:.4}，最大 KL={:.4}",
            sample_kl_sum / positions as f64,
            sample_kl_max
        );
    }

    let top1 = agree as f64 / total.max(1) as f64;
    let mean_kl = kl_sum / total.max(1) as f64;
    let ppl_ref = (nll_ref / total.max(1) as f64).exp();
    let ppl_q4 = (nll_q4 / total.max(1) as f64).exp();
    let ppl_ratio = ppl_q4 / ppl_ref;
    println!(
        "合计 {total} 个位置：top-1 一致率={top1:.3}，平均 KL={mean_kl:.4}，最大 KL={kl_max:.4}，困惑度 ref={ppl_ref:.3} Q4={ppl_q4:.3}（比值 {ppl_ratio:.3}）"
    );
    let mut failures = Vec::new();
    if top1 < min_top1 {
        failures.push(format!("top-1 一致率 {top1:.3} 低于 {min_top1}"));
    }
    if mean_kl > max_mean_kl {
        failures.push(format!("平均 KL {mean_kl:.4} 高于 {max_mean_kl}"));
    }
    if ppl_ratio > max_ppl_ratio {
        failures.push(format!("困惑度比值 {ppl_ratio:.3} 高于 {max_ppl_ratio}"));
    }
    if !failures.is_empty() {
        return Err(format!("Q4 质量验收失败：{}", failures.join("；")));
    }
    println!("Q4 质量验收通过");
    Ok(())
}

fn run_chunked(arguments: Vec<String>) -> Result<(), String> {
    let mut path = None;
    let mut chunk_bytes = 1usize << 20;
    let mut iter = arguments.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--model" => {
                let raw = iter.next().ok_or("--model 缺少路径")?;
                path = Some(PathBuf::from(raw));
            }
            "--chunk-bytes" => {
                let raw = iter.next().ok_or("--chunk-bytes 缺少值")?;
                chunk_bytes = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("--chunk-bytes 需要正整数")?;
            }
            other if other.starts_with('-') => return Err(format!("未知参数：{other}")),
            other => path = Some(PathBuf::from(other)),
        }
    }
    let path = path.ok_or("请提供要校验的 .nncoss 或 .nncossllm 路径")?;
    let bytes = match llm::decoder_bytes(&path) {
        Ok(b) => b,
        Err(pkg_err) => {
            let raw =
                std::fs::read(&path).map_err(|e| format!("读取 {} 失败：{e}", path.display()))?;
            if raw.starts_with(b"NNCSLLM\0") {
                raw
            } else {
                return Err(pkg_err);
            }
        }
    };
    let full = Arc::new(Model::from_bytes(&bytes).map_err(|e| format!("整块加载失败：{e}"))?);
    let mut loader = ModelLoader::new(bytes.len());
    for chunk in bytes.chunks(chunk_bytes.max(1)) {
        loader
            .write_all(chunk)
            .map_err(|e| format!("分块写入失败：{e}"))?;
    }
    let streamed = Arc::new(loader.finish().map_err(|e| format!("分块加载失败：{e}"))?);

    let prompt: Vec<u32> = (0..5)
        .map(|i| (i as u32 + 1) % full.config().vocab_size.max(1) as u32)
        .collect();
    let mut s1 = Session::new(full, 16).map_err(|e| e.to_string())?;
    let mut s2 = Session::new(streamed, 16).map_err(|e| e.to_string())?;
    s1.prefill(&prompt).map_err(|e| e.to_string())?;
    s2.prefill(&prompt).map_err(|e| e.to_string())?;
    let l1 = s1.last_logits().map_err(|e| e.to_string())?;
    let l2 = s2.last_logits().map_err(|e| e.to_string())?;
    if l1.len() != l2.len() || l1.iter().zip(l2).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err("分块加载与整块加载的 logits 不一致".into());
    }
    println!(
        "分块加载校验通过：{}（解码器 {} 字节，块大小 {} 字节，logits 逐位完全一致）",
        path.display(),
        bytes.len(),
        chunk_bytes
    );
    Ok(())
}

fn run_inspect(arguments: Vec<String>) -> Result<(), String> {
    let Some(path_str) = arguments.first() else {
        return Err("请提供要检查的 .nncoss 模型包路径".into());
    };
    if path_str == "-h" || path_str == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let path = Path::new(path_str);
    let meta = std::fs::metadata(path).map_err(|e| format!("读取 {} 失败：{e}", path.display()))?;
    let pkg = Package::open(path)?;
    let pkg_sha = sha256_file(path).map_err(|e| format!("计算 SHA-256 失败：{e}"))?;
    println!("路径：{}", path.display());
    println!("种类：{}", pkg.kind());
    println!("格式：{}", pkg.format().unwrap_or("-"));
    println!("大小：{} 字节", meta.len());
    println!("SHA-256：{pkg_sha}");
    if let Some(entry) = pkg.decoder(llm::WEIGHTS, llm::DECODER) {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(entry.offset()))
            .map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        let mut rem = entry.length();
        let mut buf = vec![0u8; 1 << 20];
        while rem > 0 {
            let take = buf.len().min(rem as usize);
            file.read_exact(&mut buf[..take])
                .map_err(|e| e.to_string())?;
            hasher.update(&buf[..take]);
            rem -= take as u64;
        }
        println!(
            "解码器：{} 字节（精度 {}，SHA-256：{}）",
            entry.length(),
            entry.format,
            hasher.finalize_hex()
        );
    }
    Ok(())
}

fn run_onnx(arguments: Vec<String>) -> Result<(), String> {
    let path = arguments
        .first()
        .map(PathBuf::from)
        .ok_or("缺少 ONNX 模型路径")?;
    let model = nncoss_nn::onnx::OnnxModel::open(&path)?;
    let mut ops = std::collections::BTreeMap::<&str, usize>::new();
    for node in &model.nodes {
        *ops.entry(node.op_type.as_str()).or_insert(0) += 1;
    }
    let total_params: usize = model.initializers.iter().map(|t| t.element_count()).sum();
    println!(
        "ONNX：{}  ir_version={}  producer={}  graph={}",
        path.display(),
        model.ir_version,
        model.producer_name,
        model.graph_name
    );
    println!(
        "输入：{}  输出：{}  节点：{}  权重张量：{}（总参数 {}）",
        model.inputs.len(),
        model.outputs.len(),
        model.nodes.len(),
        model.initializers.len(),
        total_params
    );
    for (op, count) in ops {
        println!("  op {op}: {count}");
    }
    Ok(())
}

fn run_docs(arguments: Vec<String>) -> Result<(), String> {
    const REQUIRED: &[&str] = &[
        "README.md",
        "AGENTS.md",
        "docs/naming.md",
        "docs/ci.md",
        "docs/modelbook.md",
        "docs/models.md",
        "docs/format.md",
        "docs/runtime.md",
        "docs/benchmarks.md",
        "docs/performance-goals.md",
        "docs/brain-experiments.md",
        "docs/decisions.md",
        "docs/gpu.md",
        "docs/polyglot.md",
        "docs/vision.md",
        "docs/plugins.md",
    ];
    let root = arguments
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let root = root.canonicalize().unwrap_or(root);
    let mut files = Vec::new();
    for &req in REQUIRED {
        let p = root.join(req);
        if !p.is_file() {
            return Err(format!("缺少必需文档：{req}"));
        }
        files.push((req.to_string(), p));
    }
    let mut errors = Vec::new();
    let mut checked_links = 0usize;
    for (label, path) in &files {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{label}: 读取失败 {e}"));
                continue;
            }
        };
        if text.trim().is_empty() {
            errors.push(format!("{label}: 文档为空"));
        }
        let mut fence: Option<(char, usize, usize)> = None;
        for (idx, line) in text.lines().enumerate() {
            let line_no = idx + 1;
            if line.starts_with("<<<<<<<")
                || line.starts_with("=======")
                || line.starts_with(">>>>>>>")
            {
                errors.push(format!("{label}:{line_no}: 存在未解决合并冲突标记"));
            }
            let trimmed = line.trim_start();
            let marker = trimmed.chars().next();
            if let Some(ch) = marker.filter(|&c| c == '`' || c == '~') {
                let count = trimmed.chars().take_while(|&c| c == ch).count();
                if count >= 3 {
                    let rest = trimmed[count..].trim();
                    match fence {
                        Some((och, ocnt, _)) if och == ch && count >= ocnt && rest.is_empty() => {
                            fence = None;
                        }
                        None => fence = Some((ch, count, line_no)),
                        _ => {}
                    }
                    continue;
                }
            }
            if fence.is_some() {
                continue;
            }
            // 跳过行内代码后检查本地 Markdown 链接目标是否存在。
            let mut in_code = false;
            let mut clean = String::with_capacity(line.len());
            for c in line.chars() {
                if c == '`' {
                    in_code = !in_code;
                } else if !in_code {
                    clean.push(c);
                }
            }
            let mut rest = clean.as_str();
            while let Some(open) = rest.find("](") {
                rest = &rest[open + 2..];
                let Some(close) = rest.find(')') else { break };
                let raw_dest = rest[..close].split_whitespace().next().unwrap_or("");
                let dest = raw_dest.trim_start_matches('<').trim_end_matches('>');
                rest = &rest[close + 1..];
                if dest.is_empty()
                    || dest.starts_with('#')
                    || dest.contains("://")
                    || dest.starts_with("mailto:")
                {
                    continue;
                }
                checked_links += 1;
                let file_part = dest.split('#').next().unwrap_or("");
                let file_part = file_part.split('?').next().unwrap_or("");
                if file_part.is_empty() {
                    continue;
                }
                let candidate = if let Some(rel) = file_part.strip_prefix('/') {
                    root.join(rel)
                } else {
                    path.parent().unwrap_or(&root).join(file_part)
                };
                if !candidate.exists() {
                    errors.push(format!("{label}:{line_no}: 本地链接目标不存在 {dest}"));
                }
            }
        }
        if let Some((_, _, start)) = fence {
            errors.push(format!("{label}:{start}: 代码块未闭合"));
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    println!(
        "文档校验通过（纯 Rust）：{} 份必需文档，{checked_links} 条本地链接。",
        files.len()
    );
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let mut iter = arguments.into_iter();
    let Some(sub) = iter.next() else {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    };
    let rest: Vec<String> = iter.collect();
    let res = match sub.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "q4" => run_q4(rest),
        "chunked" => run_chunked(rest),
        "inspect" => run_inspect(rest),
        "onnx" => run_onnx(rest),
        "docs" => run_docs(rest),
        other => Err(format!("未知子命令：{other}\n\n{USAGE}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("nncoss verify：{err}");
            ExitCode::FAILURE
        }
    }
}
