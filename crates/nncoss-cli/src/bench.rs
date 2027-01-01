//! 统一的基准测试子命令：`nncoss bench llm`、`nncoss bench ops` 与 `nncoss bench task`。
//!
//! 跨平台测量与外部框架对照的复现方法见仓库中的 `docs/benchmarks.md`。

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use nncoss_core::mem::peak_rss_bytes;
use nncoss_core::sampler::argmax_total;
use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Source};
use serde_json::json;

const USAGE: &str = "\
用法:
  nncoss bench llm --model <路径> [选项]    分测 TTFT、prefill、decode（支持多上下文与 Exact/近似）
  nncoss bench ops [选项]                  通用算子微基准（GEMV/GEMM/Conv2d/LayerNorm/RMSNorm/拷贝）
  nncoss bench task --model <路径> --image <图> --path <direct|registry|static|plugin> [选项]
                                           对比直接调用、内置注册表、静态注册与外部插件的任务耗时
  --score-threshold <0..1>  统一覆盖视觉检测阈值，空检测不提供 Exact 哈希

LLM 选项:
  --model <路径>              模型包（.nncoss）或 GGUF 文件
  --device <cpu|gpu|hybrid>   运行设备（默认 cpu，分页 MoE 的 gpu 由 CPU 处理输入与采样）
  --gpu-resident              分页 MoE 全 GPU 计算和贪心选词，需 --device gpu
  --prefill-chunk <数量>      单次预填充的 token 上限（分页专家默认 1024，其他模块化模型 256）
  --approximate               启用近似模式（CPU AVX2+FMA / GPU _fast 快速核）
  --gpu-preference <d|i>      GPU 偏好（discrete|integrated，默认 discrete）
  --prompt-tokens <列表>      逗号分隔的提示长度（默认 24,256,1024）
  --prompt-ids <文件>         读取逗号分隔的 token ID，与 --prompt-tokens 互斥
  --gen <数量>                每次生成的 token 数（默认 64，1 仅测首 token 和预填充）
  --rounds <轮数>             正式重复轮数（默认 5）
  --warmup <轮数>             预热轮数（默认 1）
  --batch <数量>              批量（目前仅支持 1）
  --out <文件>                另存结果 JSON
  --json                      以 JSON 输出

算子选项:
  --device <cpu|gpu>          运行设备（默认 cpu）
  --approximate               启用近似模式
  --gpu-preference <d|i>      GPU 偏好
  --warmup <轮数>             预热轮数（默认 3）
  --iters <轮数>              正式轮数（默认 15）
  --out <文件>                另存结果 JSON
  --json                      以 JSON 输出";

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = (sorted.len() - 1) as f64 * (p / 100.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let f = idx - lo as f64;
        sorted[lo] * (1.0 - f) + sorted[hi] * f
    }
}

fn stats(samples: &[f64]) -> (f64, f64, f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    let var = if s.len() > 1 {
        s.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (s.len() - 1) as f64
    } else {
        0.0
    };
    let std = var.sqrt();
    let cv = if mean > 0.0 { std / mean } else { 0.0 };
    (percentile(&s, 50.0), percentile(&s, 95.0), mean, std, cv)
}

fn fnv1a_tokens(tokens: &[u32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

fn parse_device_opts(args: &[String]) -> Result<(DeviceOptions, Vec<String>), String> {
    let mut opts = DeviceOptions::default();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("--device 缺少值")?;
                opts.kind = DeviceKind::parse(v)?;
            }
            "--gpu" => opts.kind = DeviceKind::Gpu,
            "--hybrid" => opts.kind = DeviceKind::Hybrid,
            "--approximate" => opts.precision = GpuPrecision::Approximate,
            "--gpu-preference" => {
                i += 1;
                let v = args.get(i).ok_or("--gpu-preference 缺少值")?;
                opts.preference = GpuPreference::parse(v)?;
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    Ok((opts, rest))
}

fn run_llm(raw: Vec<String>) -> Result<(), String> {
    let (dev_opts, rest) = parse_device_opts(&raw)?;
    let mut model: Option<PathBuf> = None;
    let mut prompts = None;
    let mut prompt_ids: Option<Vec<u32>> = None;
    let mut gen_len = 64usize;
    let mut gpu_resident = false;
    let mut prefill_chunk = None;
    let mut rounds = 5usize;
    let mut warmup = 1usize;
    let mut batch = 1usize;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--model" => {
                i += 1;
                model = Some(PathBuf::from(rest.get(i).ok_or("--model 缺少路径")?));
            }
            "--gpu-resident" => gpu_resident = true,
            "--prefill-chunk" => {
                i += 1;
                prefill_chunk = Some(
                    rest.get(i)
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|n| *n > 0)
                        .ok_or("--prefill-chunk 需为正整数")?,
                );
            }
            "--prompt-tokens" => {
                i += 1;
                let s = rest.get(i).ok_or("--prompt-tokens 缺少值")?;
                prompts = Some(
                    s.split(',')
                        .filter(|t| !t.trim().is_empty())
                        .map(|t| {
                            t.trim()
                                .parse::<usize>()
                                .map_err(|_| format!("无效提示长度：{t}"))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--prompt-ids" => {
                i += 1;
                let path = rest.get(i).ok_or("--prompt-ids 缺少文件路径")?;
                let text = std::fs::read_to_string(path)
                    .map_err(|e| format!("--prompt-ids 无法读取 {path}，{e}"))?;
                prompt_ids = Some(
                    text.split(',')
                        .enumerate()
                        .map(|(i, id)| {
                            id.trim()
                                .parse::<u32>()
                                .map_err(|_| format!("--prompt-ids 第 {} 个 ID 无效", i + 1))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            "--gen" => {
                i += 1;
                gen_len = rest
                    .get(i)
                    .ok_or("--gen 缺少值")?
                    .parse()
                    .map_err(|_| "--gen 需为正整数")?;
            }
            "--rounds" => {
                i += 1;
                rounds = rest
                    .get(i)
                    .ok_or("--rounds 缺少值")?
                    .parse()
                    .map_err(|_| "--rounds 需为正整数")?;
            }
            "--warmup" => {
                i += 1;
                warmup = rest
                    .get(i)
                    .ok_or("--warmup 缺少值")?
                    .parse()
                    .map_err(|_| "--warmup 需为非负整数")?;
            }
            "--batch" => {
                i += 1;
                batch = rest
                    .get(i)
                    .ok_or("--batch 缺少值")?
                    .parse()
                    .map_err(|_| "--batch 需为正整数")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(rest.get(i).ok_or("--out 缺少路径")?));
            }
            "--json" => json_out = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("未知选项：{other}")),
        }
        i += 1;
    }
    let prompts = match (&prompt_ids, prompts) {
        (Some(_), Some(_)) => return Err("--prompt-ids 与 --prompt-tokens 不能同时指定".into()),
        (Some(ids), None) => vec![ids.len()],
        (None, lengths) => lengths.unwrap_or_else(|| vec![24, 256, 1024]),
    };
    if prompts.is_empty() || prompts.contains(&0) {
        return Err("--prompt-tokens 需要至少一个正整数，且长度不能为零".into());
    }
    if gen_len == 0 || rounds == 0 {
        return Err("--gen 和 --rounds 必须为正整数".into());
    }
    let iterations = warmup.checked_add(rounds).ok_or("预热和正式轮次合计溢出")?;
    if batch != 1 {
        return Err(format!(
            "当前 nncoss bench llm 仅支持 --batch 1（收到 {batch}）"
        ));
    }
    if gpu_resident && dev_opts.kind != DeviceKind::Gpu {
        return Err("--gpu-resident 需要 --device gpu".into());
    }
    let model_path = model.ok_or("缺少 --model <路径>")?;
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let device = Device::open_with(&dev_opts)?;
    if dev_opts.precision == GpuPrecision::Exact && !device.bit_exact() {
        return Err("GPU 未通过逐位一致性检查，不能执行精确基准".into());
    }
    let device_name = device.name().to_string();
    let device_kind = match dev_opts.kind {
        DeviceKind::Cpu => "cpu",
        DeviceKind::Gpu => "gpu",
        DeviceKind::Hybrid => "hybrid",
    };
    let precision = match dev_opts.precision {
        GpuPrecision::Exact => "exact",
        GpuPrecision::Approximate => "approximate",
    };
    let t_load = Instant::now();
    let source = Source::open(&model_path)?;
    let mut decoder = nncoss_llm::load_any_decoder(&source, None)?;
    let device_kind = if gpu_resident {
        "gpu-resident"
    } else {
        device_kind
    };
    if gpu_resident && decoder.modular().is_none() {
        return Err("--gpu-resident 目前仅适用于分包嵌入的模块化模型".into());
    }
    if matches!(dev_opts.kind, DeviceKind::Gpu) {
        decoder = decoder.into_gpu_preferred(&device)?;
    } else if dev_opts.kind == DeviceKind::Hybrid {
        decoder.prepare(&device);
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let vocab = decoder.config().vocab_size.max(1);
    if let Some(id) = prompt_ids
        .iter()
        .flatten()
        .find(|&&id| id as usize >= vocab)
    {
        return Err(format!("--prompt-ids 的 ID {id} 超出词表范围 0..{vocab}"));
    }
    // 稠密 Vulkan 会话会把容量截到内核上限。模块化模型及混合会话没有这个限制。
    let model_limit = decoder.config().max_context;
    let max_ctx = if dev_opts.kind == DeviceKind::Gpu && decoder.modular().is_none() {
        model_limit.min(nncoss_llm::gpu_context_limit())
    } else {
        model_limit
    };
    let threads = nncoss_core::pool::threads();
    let approx =
        dev_opts.precision == GpuPrecision::Approximate && dev_opts.kind == DeviceKind::Cpu;

    let mut results = Vec::new();
    for &pt in &prompts {
        // prefill 已给出首个 token 的 logits，仅后续解码占用额外位置。
        let Some(positions) = pt.checked_add(gen_len - 1).filter(|&n| n <= max_ctx) else {
            let reason = if max_ctx < model_limit {
                format!("超过稠密 GPU 会话上限 {max_ctx}（模型上限 {model_limit}）")
            } else {
                format!("超过模型 max_context={model_limit}")
            };
            results.push(json!({
                "kind": "llm",
                "model": model_name,
                "device": device_kind,
                "device_name": device_name,
                "precision": precision,
                "threads": threads,
                "prompt_tokens": pt,
                "gen_tokens": gen_len,
                "skipped": reason,
            }));
            continue;
        };
        let custom_prompt = prompt_ids.is_some();
        let prompt = prompt_ids.take().unwrap_or_else(|| {
            (0..pt)
                .map(|idx| {
                    ((idx.wrapping_mul(37) + 17) % vocab.saturating_sub(16).max(1)) as u32
                        + 16.min(vocab.saturating_sub(1) as u32)
                })
                .collect()
        });
        let prompt_hash = fnv1a_tokens(&prompt);
        let chunk = prefill_chunk
            .unwrap_or_else(|| match decoder.modular() {
                // Larger batches amortize reads of the same compressed expert pages.
                Some(m) if m.expert_cache_stats().is_some() => 1024,
                Some(_) => 256,
                None => pt,
            })
            .min(pt);
        let mut prompt_suffix = if custom_prompt {
            format!("|ids={prompt_hash}")
        } else {
            String::new()
        };
        if chunk < pt {
            prompt_suffix.push_str(&format!("|chunk={chunk}"));
        }
        let mut ttft_ms = Vec::with_capacity(rounds);
        let mut prefill_ms = Vec::with_capacity(rounds);
        let mut decode_ms = Vec::with_capacity(rounds);
        let mut prefill_tps = Vec::with_capacity(rounds);
        let mut decode_tps = Vec::with_capacity(rounds);
        #[cfg(not(target_arch = "wasm32"))]
        let initial_kernels = device
            .gpu_context()
            .filter(|_| decoder.modular().is_some())
            .map(|ctx| ctx.completed_kernels());
        let mut cold_ttft = 0.0;
        let mut ref_tokens: Vec<u32> = Vec::new();

        for r in 0..iterations {
            let generated =
                nncoss_core::pool::with_cpu_approximate(approx, || -> Result<_, String> {
                    let mut session = decoder.session_strict(&device, positions)?;
                    if gpu_resident {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let state = session.as_modular_mut().ok_or("需要模块化会话")?;
                            state.set_gpu_resident(true)?;
                            state.set_device_argmax_total()?;
                        }
                        #[cfg(target_arch = "wasm32")]
                        return Err("当前平台没有 Vulkan 设备".into());
                    }
                    let select = |s: &mut nncoss_llm::DecoderSession| -> Result<u32, String> {
                        if gpu_resident {
                            s.as_modular_mut()
                                .and_then(|m| m.selected_token())
                                .ok_or_else(|| "缺少 GPU 选词结果".into())
                        } else {
                            Ok(argmax_total(s.last_logits()?).ok_or("空 logits")? as u32)
                        }
                    };
                    let t0 = Instant::now();
                    for part in prompt.chunks(chunk) {
                        session.set_compute_logits(session.position() + part.len() == pt);
                        session.prefill(part)?;
                    }
                    let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let mut token = select(&mut session)?;
                    let first_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let mut out_ids = Vec::with_capacity(gen_len);
                    out_ids.push(token);
                    let t_dec = Instant::now();
                    for _ in 1..gen_len {
                        session.decode(token)?;
                        token = select(&mut session)?;
                        out_ids.push(token);
                    }
                    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                    Ok((pf_ms, first_ms, dec_ms, out_ids))
                })?;
            let (pf_ms, first_ms, dec_ms, out_ids) = generated;
            if r == 0 {
                cold_ttft = first_ms;
                ref_tokens = out_ids.clone();
            } else if out_ids != ref_tokens {
                return Err(format!("同条件第 {r} 轮贪心输出不一致（prompt={pt}）"));
            }
            if r >= warmup {
                if pf_ms == 0.0 || (gen_len > 1 && dec_ms == 0.0) {
                    return Err("计时分辨率不足，请增加提示或生成长度".into());
                }
                ttft_ms.push(first_ms);
                prefill_ms.push(pf_ms);
                prefill_tps.push(pt as f64 * 1000.0 / pf_ms);
                if gen_len > 1 {
                    decode_ms.push(dec_ms);
                    decode_tps.push((gen_len - 1) as f64 * 1000.0 / dec_ms);
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let kernels = if let (Some(before), Some(ctx)) = (initial_kernels, device.gpu_context()) {
            let mut done = ctx.completed_kernels();
            for (key, count) in &mut done {
                *count = count.saturating_sub(before.get(key).copied().unwrap_or(0));
            }
            done.retain(|_, count| *count > 0);
            if done.is_empty() {
                return Err("请求了 GPU 参与计算，但没有模块化 GPU 内核完成".into());
            }
            Some(done)
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let kernels: Option<()> = None;
        let (ttft_p50, ttft_p95, ttft_mean, _, ttft_cv) = stats(&ttft_ms);
        let (pf_ms_p50, pf_ms_p95, ..) = stats(&prefill_ms);
        let (dc_ms_p50, dc_ms_p95, ..) = stats(&decode_ms);
        let (pf_p50, pf_p95, pf_mean, _, pf_cv) = stats(&prefill_tps);
        let (dc_p50, dc_p95, dc_mean, _, dc_cv) = stats(&decode_tps);
        let rss_mb = peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0));
        let mut result = json!({
            "kind": "llm",
            "key": format!("llm|{model_name}|{device_kind}|{precision}|t{threads}|p{pt}|g{gen_len}{prompt_suffix}"),
            "prompt_hash": prompt_hash,
            "model": model_name,
            "device": device_kind,
            "device_name": device_name,
            "precision": precision,
            "threads": threads,
            "batch": batch,
            "prefill_chunk": chunk,
            "prompt_tokens": pt,
            "gen_tokens": gen_len,
            "warmup": warmup,
            "rounds": rounds,
            "load_ms": load_ms,
            "cold_ttft_ms": cold_ttft,
            "prefill_samples_ms": prefill_ms,
            "ttft_samples_ms": ttft_ms,
            "decode_samples_ms": decode_ms,
            "decode_tokens": gen_len - 1,
            "decode_p50_ms": (gen_len > 1).then_some(dc_ms_p50),
            "decode_p95_ms": (gen_len > 1).then_some(dc_ms_p95),
            "prefill_p50_ms": pf_ms_p50,
            "prefill_p95_ms": pf_ms_p95,
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "ttft_mean_ms": ttft_mean,
            "ttft_cv": ttft_cv,
            "prefill_tps": pf_p50,
            "prefill_p95_tps": pf_p95,
            "prefill_mean_tps": pf_mean,
            "prefill_cv": pf_cv,
            "decode_tps": (gen_len > 1).then_some(dc_p50),
            "decode_p95_tps": (gen_len > 1).then_some(dc_p95),
            "decode_mean_tps": (gen_len > 1).then_some(dc_mean),
            "cv": (gen_len > 1).then_some(dc_cv),
            "peak_rss_mb": rss_mb,
            "tokens_hash": fnv1a_tokens(&ref_tokens),
            "first_tokens": ref_tokens.iter().take(16).copied().collect::<Vec<_>>(),
        });
        result["selection"] = json!("total-order-last");
        result["device_bit_exact"] = json!(device.bit_exact());
        result["modular_gpu_kernels_including_warmup"] = json!(kernels);
        results.push(result);
    }

    let payload = json!({ "results": results });
    let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
        }
        std::fs::write(&p, format!("{text}\n")).map_err(|e| format!("写入结果失败：{e}"))?;
    }
    if json_out {
        println!("{text}");
    } else {
        for r in payload["results"].as_array().into_iter().flatten() {
            if let Some(sk) = r.get("skipped").and_then(|v| v.as_str()) {
                println!(
                    "[bench llm] {} {} {} t={} p={}: 跳过（{sk}）",
                    r["model"], r["device"], r["precision"], r["threads"], r["prompt_tokens"]
                );
                continue;
            }
            let decode = match r["decode_tps"].as_f64() {
                Some(p50) => format!(
                    "decode p50={p50:.1} tok/s (p95={:.1}, cv={:.1}%)",
                    r["decode_p95_tps"].as_f64().unwrap_or_default(),
                    r["cv"].as_f64().unwrap_or_default() * 100.0,
                ),
                None => "decode 未测（仅生成首 token）".to_string(),
            };
            println!(
                "[bench llm] {} | {} ({}) | t={} | p={} g={} | TTFT p50={:.2}ms | prefill p50={:.1} tok/s (p95={:.1}) | {decode} | hash={}",
                r["model"].as_str().unwrap_or(""),
                r["device"].as_str().unwrap_or(""),
                r["precision"].as_str().unwrap_or(""),
                r["threads"],
                r["prompt_tokens"],
                r["gen_tokens"],
                r["ttft_p50_ms"].as_f64().unwrap_or(0.0),
                r["prefill_tps"].as_f64().unwrap_or(0.0),
                r["prefill_p95_tps"].as_f64().unwrap_or(0.0),
                r["tokens_hash"].as_str().unwrap_or(""),
            );
        }
    }
    Ok(())
}

fn synthetic(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5
        })
        .collect()
}

fn run_ops(raw: Vec<String>) -> Result<(), String> {
    let (dev_opts, rest) = parse_device_opts(&raw)?;
    let mut warmup = 3usize;
    let mut iters = 15usize;
    let mut out_path: Option<PathBuf> = None;
    let mut json_out = false;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--warmup" => {
                i += 1;
                warmup = rest
                    .get(i)
                    .ok_or("--warmup 缺少值")?
                    .parse()
                    .map_err(|_| "--warmup 无效")?;
            }
            "--iters" => {
                i += 1;
                iters = rest
                    .get(i)
                    .ok_or("--iters 缺少值")?
                    .parse()
                    .map_err(|_| "--iters 无效")?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(rest.get(i).ok_or("--out 缺少路径")?));
            }
            "--json" => json_out = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("未知选项：{other}")),
        }
        i += 1;
    }
    let device = Device::open_with(&dev_opts)?;
    let device_kind = match dev_opts.kind {
        DeviceKind::Cpu => "cpu",
        DeviceKind::Gpu => "gpu",
        DeviceKind::Hybrid => "hybrid",
    };
    let precision = match dev_opts.precision {
        GpuPrecision::Exact => "exact",
        GpuPrecision::Approximate => "approximate",
    };
    let threads = nncoss_core::pool::threads();
    let approx =
        dev_opts.precision == GpuPrecision::Approximate && dev_opts.kind == DeviceKind::Cpu;
    let mut results = Vec::new();

    let mut record = |shape: &str,
                      op: &str,
                      flops: f64,
                      bytes: f64,
                      f: &mut dyn FnMut() -> Result<(), String>|
     -> Result<(), String> {
        let mut times = Vec::with_capacity(iters);
        let mut cold_ms = 0.0;
        nncoss_core::pool::with_cpu_approximate(approx, || -> Result<(), String> {
            for r in 0..(1 + warmup + iters) {
                let t0 = Instant::now();
                f()?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if r == 0 {
                    cold_ms = ms;
                } else if r > warmup {
                    times.push(ms);
                }
            }
            Ok(())
        })?;
        let (p50, p95, mean, _, cv) = stats(&times);
        let gflops = if flops > 0.0 && p50 > 0.0 {
            flops / (p50 * 1e6)
        } else {
            0.0
        };
        let gbps = if bytes > 0.0 && p50 > 0.0 {
            bytes / (p50 * 1e6)
        } else {
            0.0
        };
        results.push(json!({
            "kind": "op",
            "key": format!("op|{op}|{shape}|{device_kind}|{precision}|t{threads}"),
            "op": op,
            "shape": shape,
            "device": device_kind,
            "device_name": device.name(),
            "precision": precision,
            "threads": threads,
            "cold_ms": cold_ms,
            "p50_ms": p50,
            "p95_ms": p95,
            "mean_ms": mean,
            "cv": cv,
            "gflops": gflops,
            "gbps": gbps,
        }));
        Ok(())
    };

    // 1) GEMV / GEMM（通用形状，不绑定单一模型）
    for (m, n, k) in [
        (1, 1024, 1024),
        (1, 4096, 1024),
        (105, 384, 384),
        (256, 1024, 1024),
        (512, 1024, 1024),
    ] {
        let lin = nncoss_nn::layers::Linear::new(synthetic(n * k, 1), Some(synthetic(n, 2)), n, k)?;
        let x = device.array(synthetic(m * k, 3))?;
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let bytes = ((m * k + n * k + m * n) * 4) as f64;
        record(
            &format!("{m}x{k}x{n}"),
            "linear_f32",
            flops,
            bytes,
            &mut || {
                let y = lin.run(&x)?;
                let _ = y.to_vec()?;
                Ok(())
            },
        )?;
    }

    // 2) Conv2d（3×3、1×1、深度可分离）
    for (label, h, w, cin, cout, k, groups, stride, pad) in [
        ("3x3_s2", 224, 224, 32, 64, (3, 3), 1, (2, 2), (1, 1)),
        ("3x3_s1", 56, 56, 64, 64, (3, 3), 1, (1, 1), (1, 1)),
        ("1x1_s1", 56, 56, 128, 128, (1, 1), 1, (1, 1), (0, 0)),
        ("dw3x3", 56, 56, 64, 64, (3, 3), 64, (1, 1), (1, 1)),
    ] {
        let conv = nncoss_nn::layers::Conv2d::new_grouped(
            &synthetic(cout * (cin / groups) * k.0 * k.1, 4),
            Some(synthetic(cout, 5)),
            cin,
            cout,
            k,
            groups,
        )?
        .stride(stride)
        .padding(pad);
        let x = device.array(synthetic(h * w * cin, 6))?;
        let oh = (h + 2 * pad.0 - k.0) / stride.0 + 1;
        let ow = (w + 2 * pad.1 - k.1) / stride.1 + 1;
        let flops =
            2.0 * (oh * ow) as f64 * cout as f64 * (cin / groups) as f64 * (k.0 * k.1) as f64;
        record(
            &format!("{label}_{h}x{w}_{cin}to{cout}"),
            "conv2d",
            flops,
            0.0,
            &mut || {
                let (y, _, _) = conv.run(&x, h, w)?;
                let _ = y.to_vec()?;
                Ok(())
            },
        )?;
    }

    // 3) LayerNorm & RMSNorm
    for (rows, width) in [(105, 384), (256, 1024), (1024, 1024)] {
        let ln = nncoss_nn::layers::LayerNorm::new(
            Some(synthetic(width, 7)),
            Some(synthetic(width, 8)),
            width,
            1e-6,
        )?;
        let rn = nncoss_nn::layers::RmsNorm::new(synthetic(width, 9), 1e-6)?;
        let x = device.array(synthetic(rows * width, 10))?;
        let bytes = (rows * width * 8) as f64;
        record(
            &format!("{rows}x{width}"),
            "layer_norm",
            0.0,
            bytes,
            &mut || {
                let y = ln.run(x.clone())?;
                let _ = y.to_vec()?;
                Ok(())
            },
        )?;
        record(
            &format!("{rows}x{width}"),
            "rms_norm",
            0.0,
            bytes,
            &mut || {
                let y = rn.run(x.clone())?;
                let _ = y.to_vec()?;
                Ok(())
            },
        )?;
    }

    let payload = json!({
        "peak_rss_mb": peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0)),
        "results": results,
    });
    let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
        }
        std::fs::write(&p, format!("{text}\n")).map_err(|e| format!("写入结果失败：{e}"))?;
    }
    if json_out {
        println!("{text}");
    } else {
        for r in payload["results"].as_array().into_iter().flatten() {
            println!(
                "[bench ops] {:<12} {:<26} | {} ({}) t={} | p50={:7.3}ms p95={:7.3}ms cv={:4.1}% | {:6.1} GFLOP/s | {:5.1} GB/s",
                r["op"].as_str().unwrap_or(""),
                r["shape"].as_str().unwrap_or(""),
                r["device"].as_str().unwrap_or(""),
                r["precision"].as_str().unwrap_or(""),
                r["threads"],
                r["p50_ms"].as_f64().unwrap_or(0.0),
                r["p95_ms"].as_f64().unwrap_or(0.0),
                r["cv"].as_f64().unwrap_or(0.0) * 100.0,
                r["gflops"].as_f64().unwrap_or(0.0),
                r["gbps"].as_f64().unwrap_or(0.0),
            );
        }
    }
    Ok(())
}

fn fnv1a_bytes(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

// 在计时区间外逐轮核验完整目标，包括时序、质量与物理量。空结果不能证明 Exact。
#[derive(Default)]
struct VisionEvidence {
    first: Option<Vec<u8>>,
    objects: usize,
}

impl VisionEvidence {
    fn observe(
        &mut self,
        objs: &[nncoss_vision::TrackedObject],
        round: usize,
    ) -> Result<(), String> {
        let bytes = serde_json::to_vec(objs).map_err(|e| e.to_string())?;
        match &self.first {
            None => {
                self.objects = objs.len();
                self.first = Some(bytes);
            }
            Some(reference) if reference != &bytes => {
                return Err(format!(
                    "视觉目标在第 {} 轮变化，不能作同条件对照",
                    round + 1
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn digest(&self) -> Option<String> {
        self.first
            .as_deref()
            .filter(|_| self.objects > 0)
            .map(fnv1a_bytes)
    }
}

fn resolve_task_kind(path: &str, requested: Option<&str>) -> Result<String, String> {
    match path {
        "direct" | "registry" if requested.is_none_or(|k| k == "vision") => Ok("vision".into()),
        "static" if requested.is_none() => Ok("bench-static-vision".into()),
        "plugin" => {
            let kind = requested.ok_or("--path plugin 需要 --kind 指定外部插件")?;
            if kind.trim().is_empty() || nncoss_runtime::kinds().contains(&kind) {
                return Err("外部插件对照不能使用空名称或内置任务种类".into());
            }
            Ok(kind.into())
        }
        _ => Err("请指定 direct、registry、static 或 plugin，只有外部插件需要自定义 --kind".into()),
    }
}

fn run_task_bench(raw: Vec<String>) -> Result<(), String> {
    let (dev_opts, rest) = parse_device_opts(&raw)?;
    let mut model: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut path_mode = "direct".to_string();
    let mut kind_override: Option<String> = None;
    let mut plugin_dir: Option<PathBuf> = None;
    let mut score_threshold: Option<f32> = None;
    let mut warmup = 3usize;
    let mut rounds = 15usize;
    let mut json_out = false;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--model" => {
                i += 1;
                model = Some(PathBuf::from(rest.get(i).ok_or("--model 缺少路径")?));
            }
            "--image" => {
                i += 1;
                image_path = Some(PathBuf::from(rest.get(i).ok_or("--image 缺少路径")?));
            }
            "--path" => {
                i += 1;
                path_mode = rest.get(i).ok_or("--path 缺少值")?.clone();
            }
            "--kind" => {
                i += 1;
                kind_override = Some(rest.get(i).ok_or("--kind 缺少值")?.clone());
            }
            "--score-threshold" => {
                i += 1;
                let value = rest
                    .get(i)
                    .ok_or("--score-threshold 缺少值")?
                    .parse::<f32>()
                    .map_err(|_| "无效阈值")?;
                if !(0.0..=1.0).contains(&value) {
                    return Err("--score-threshold 需在 [0, 1]".into());
                }
                score_threshold = Some(value);
            }
            "--plugin-dir" => {
                i += 1;
                plugin_dir = Some(PathBuf::from(rest.get(i).ok_or("--plugin-dir 缺少目录")?));
            }
            "--warmup" => {
                i += 1;
                warmup = rest
                    .get(i)
                    .ok_or("--warmup 缺少值")?
                    .parse()
                    .map_err(|_| "--warmup 需为非负整数")?;
            }
            "--rounds" => {
                i += 1;
                rounds = rest
                    .get(i)
                    .ok_or("--rounds 缺少值")?
                    .parse()
                    .map_err(|_| "--rounds 需为正整数")?;
            }
            "--json" => json_out = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("bench task 未知选项：{other}")),
        }
        i += 1;
    }

    let task_kind = resolve_task_kind(&path_mode, kind_override.as_deref())?;
    if rounds == 0 {
        return Err("--rounds 必须大于零".into());
    }
    let iterations = warmup.checked_add(rounds).ok_or("轮次溢出")?;
    let model_path = model.ok_or("bench task 缺少 --model <路径>")?;
    let model_bytes = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    let image_path = image_path.ok_or("bench task 缺少 --image <图像路径>")?;
    let image_name = image_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let img_bytes = std::fs::read(&image_path)
        .map_err(|e| format!("读取图像 {} 失败：{e}", image_path.display()))?;
    let decoded_img = nncoss_vision::RgbImage::decode(&img_bytes)?;
    let image_width = decoded_img.width;
    let image_height = decoded_img.height;
    let mut req_raw = json!({
        "raw_width": image_width,
        "raw_height": image_height,
        "reset": true,
    });

    if let Some(value) = score_threshold {
        req_raw["score_threshold"] = json!(value);
    }
    let req_raw_bytes = serde_json::to_vec(&req_raw).map_err(|e| e.to_string())?;
    let load_opts = nncoss_runtime::Options {
        precision: None,
        device: dev_opts.kind,
        gpu_precision: dev_opts.precision,
        gpu_preference: dev_opts.preference,
        mmproj: None,
    };

    let t_load = Instant::now();
    let mut evidence = VisionEvidence::default();
    let (load_ms, load_timing, first_ms, warm_samples) = match path_mode.as_str() {
        "direct" => {
            let m = {
                let source = Source::open(&model_path)?;
                nncoss_vision::VisionModel::from_source(&source)?.on_device_options(&dev_opts)?
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let load_timing = nncoss_runtime::LoadTiming {
                discover_ms: 0.0,
                integrity_ms: 0.0,
                dlopen_ms: 0.0,
                model_open_ms: load_ms,
            };
            let cfg = m.config().clone();
            let mut tracker = nncoss_vision::InspectionTracker::new(
                cfg.latch,
                cfg.physical,
                nncoss_vision::ScaleCalibration::PixelsOnly,
            );
            let mut first_ms = 0.0;
            let mut samples = Vec::with_capacity(rounds);
            for r in 0..iterations {
                let t0 = Instant::now();
                tracker.reset();
                let det = m.detect(&decoded_img, score_threshold)?;
                let frame = tracker.step_with_model(
                    &det.observations,
                    det.inference_ms,
                    (decoded_img.width, decoded_img.height),
                    Some(&m),
                );
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if r == 0 {
                    first_ms = ms;
                }
                evidence.observe(&frame.objects, r)?;
                if r >= warmup {
                    samples.push(ms);
                }
            }
            (load_ms, load_timing, first_ms, samples)
        }
        "registry" | "static" | "plugin" => {
            let t_reg = Instant::now();
            let reg = match plugin_dir {
                Some(dir) => {
                    nncoss_plugin::PluginRegistry::with_store(nncoss_plugin::PluginStore::open(dir))
                }
                None => nncoss_plugin::PluginRegistry::new(),
            };
            // 使用独立注册表，保证外部测试不会落入已注册的同名静态闭包。
            if path_mode == "static" {
                reg.register_static_task(
                    &task_kind,
                    &nncoss_runtime::kinds(),
                    nncoss_vision::load_task,
                )?;
            }
            let reg_setup_ms = t_reg.elapsed().as_secs_f64() * 1e3;
            let (task, mut load_timing) = nncoss_runtime::open_path_with_registry_timed(
                &reg,
                &model_path,
                Some(&task_kind),
                &load_opts,
            )?;
            load_timing.discover_ms += reg_setup_ms;
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            // 加载期一次性绑定：同进程内置／静态注册任务绑定零序列化直达入口；
            // 外部动态库插件（as_any() == None）严格经 C ABI 的零 DOM run_bytes 执行。
            let typed_vision = task
                .as_any()
                .and_then(|a| a.downcast_ref::<nncoss_vision::VisionTask>());
            let mut first_ms = 0.0;
            let mut samples = Vec::with_capacity(rounds);
            if let Some(vt) = typed_vision {
                for r in 0..iterations {
                    let t0 = Instant::now();
                    let frame = vt.run_view(decoded_img.as_view(), score_threshold, true)?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    if r == 0 {
                        first_ms = ms;
                    }
                    evidence.observe(&frame.objects, r)?;
                    if r >= warmup {
                        samples.push(ms);
                    }
                }
            } else {
                for r in 0..iterations {
                    let t0 = Instant::now();
                    let (out_json_bytes, _) = task.run_bytes(&req_raw_bytes, &decoded_img.data)?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    if r == 0 {
                        first_ms = ms;
                    }
                    let frame: nncoss_vision::FrameInspection =
                        serde_json::from_slice(&out_json_bytes)
                            .map_err(|e| format!("缺少有效的视觉目标列表：{e}"))?;
                    drop(out_json_bytes);
                    evidence.observe(&frame.objects, r)?;
                    if r >= warmup {
                        samples.push(ms);
                    }
                }
            }
            (load_ms, load_timing, first_ms, samples)
        }
        other => {
            return Err(format!(
                "无效 --path '{other}'（可选：direct、registry、static、plugin）"
            ));
        }
    };

    let (p50, p95, mean, std, cv) = stats(&warm_samples);
    let obj_count = evidence.objects;
    let output_hash = evidence.digest();
    let fps = if p50 > 0.0 { 1000.0 / p50 } else { 0.0 };
    let payload = json!({
        "kind": "task_bench",
        "path": path_mode,
        "task_kind": task_kind,
        "score_threshold": score_threshold,
        "hash_schema": "tracked-objects-json-v2",
        "verified_rounds": iterations,
        "model": model_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "model_bytes": model_bytes,
        "image": image_name,
        "image_width": image_width,
        "image_height": image_height,
        "device": format!("{:?}", dev_opts.kind).to_lowercase(),
        "precision": format!("{:?}", dev_opts.precision).to_lowercase(),
        "threads": nncoss_core::pool::threads(),
        "warmup": warmup,
        "rounds": rounds,
        "load_ms": load_ms,
        "load_breakdown_ms": {
            "discover_ms": load_timing.discover_ms,
            "integrity_ms": load_timing.integrity_ms,
            "dlopen_ms": load_timing.dlopen_ms,
            "model_open_ms": load_timing.model_open_ms,
        },
        "first_frame_ms": first_ms,
        "p50_ms": p50,
        "p95_ms": p95,
        "mean_ms": mean,
        "std_ms": std,
        "cv": cv,
        "fps": fps,
        "objects": obj_count,
        "output_hash": output_hash,
        "peak_rss_mb": peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0)),
        "samples_ms": warm_samples,
    });
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "[bench task] path={:<8} load={:6.1}ms (discover={:.2} sha256={:.2} dlopen={:.2} open={:.2}) first={:6.2}ms p50={:6.2}ms p95={:6.2}ms fps={:5.1} obj={} hash={}",
            path_mode,
            load_ms,
            load_timing.discover_ms,
            load_timing.integrity_ms,
            load_timing.dlopen_ms,
            load_timing.model_open_ms,
            first_ms,
            p50,
            p95,
            fps,
            obj_count,
            output_hash.as_deref().unwrap_or("未验证（无目标）")
        );
    }
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let Some((first, rest)) = arguments.split_first() else {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    };
    let result = match first.as_str() {
        "llm" => run_llm(rest.to_vec()),
        "ops" => run_ops(rest.to_vec()),
        "task" => run_task_bench(rest.to_vec()),
        "-h" | "--help" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        other => Err(format!("未知 bench 子命令：{other}\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("nncoss bench：{err}");
            ExitCode::from(2)
        }
    }
}
