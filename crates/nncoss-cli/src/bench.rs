//! 统一的基准测试子命令：`nncoss bench llm` 与 `nncoss bench ops`。
//!
//! 用于 [长期性能目标](docs/performance-goals.md) 的跨平台可复现测量与外部框架横评。

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use nncoss_core::mem::peak_rss_bytes;
use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Source};
use serde_json::json;

const USAGE: &str = "\
用法:
  nncoss bench llm --model <路径> [选项]    分测 TTFT、prefill、decode（支持多上下文与 Exact/近似）
  nncoss bench ops [选项]                  通用算子微基准（GEMV/GEMM/Conv2d/LayerNorm/RMSNorm/拷贝）
  nncoss bench task --model <路径> --image <图> --path <direct|registry|plugin> [选项]
                                           同提交同内核隔离对比直接调用、内置注册表与外部插件路径开销

LLM 选项:
  --model <路径>              模型包（.nncoss）或 GGUF 文件
  --device <cpu|gpu|hybrid>   运行设备（默认 cpu）
  --approximate               启用近似模式（CPU AVX2+FMA / GPU _fast 快速核）
  --gpu-preference <d|i>      GPU 偏好（discrete|integrated，默认 discrete）
  --prompt-tokens <列表>      逗号分隔的提示长度（默认 24,256,1024）
  --gen <数量>                每次生成的 token 数（默认 64）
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
    let mut prompts: Vec<usize> = vec![24, 256, 1024];
    let mut gen_len = 64usize;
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
            "--prompt-tokens" => {
                i += 1;
                let s = rest.get(i).ok_or("--prompt-tokens 缺少值")?;
                prompts = s
                    .split(',')
                    .filter(|t| !t.trim().is_empty())
                    .map(|t| {
                        t.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("无效提示长度：{t}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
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
    if batch != 1 {
        return Err(format!(
            "当前 nncoss bench llm 仅支持 --batch 1（收到 {batch}）"
        ));
    }
    let model_path = model.ok_or("缺少 --model <路径>")?;
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let device = Device::open_with(&dev_opts)?;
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
    if matches!(dev_opts.kind, DeviceKind::Gpu) {
        decoder = decoder.into_gpu_preferred(&device)?;
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let vocab = decoder.config().vocab_size.max(1);
    let max_ctx = decoder.config().max_context;
    let threads = nncoss_core::pool::threads();
    let approx =
        dev_opts.precision == GpuPrecision::Approximate && dev_opts.kind == DeviceKind::Cpu;

    let mut results = Vec::new();
    for &pt in &prompts {
        if pt + gen_len > max_ctx {
            results.push(json!({
                "kind": "llm",
                "model": model_name,
                "device": device_kind,
                "device_name": device_name,
                "precision": precision,
                "threads": threads,
                "prompt_tokens": pt,
                "gen_tokens": gen_len,
                "skipped": format!("超过模型 max_context={max_ctx}"),
            }));
            continue;
        }
        let prompt: Vec<u32> = (0..pt)
            .map(|idx| {
                ((idx.wrapping_mul(37) + 17) % vocab.saturating_sub(16).max(1)) as u32
                    + 16.min(vocab.saturating_sub(1) as u32)
            })
            .collect();
        let mut ttft_ms = Vec::with_capacity(rounds);
        let mut prefill_tps = Vec::with_capacity(rounds);
        let mut decode_tps = Vec::with_capacity(rounds);
        let mut cold_ttft = 0.0;
        let mut ref_tokens: Vec<u32> = Vec::new();

        for r in 0..(warmup + rounds) {
            let generated =
                nncoss_core::pool::with_cpu_approximate(approx, || -> Result<_, String> {
                    let mut session = decoder.session(&device, pt + gen_len)?;
                    let t0 = Instant::now();
                    session.prefill(&prompt)?;
                    let first = session.last_logits()?;
                    let mut token = first
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(idx, _)| idx as u32)
                        .unwrap_or(0);
                    let pf_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let mut out_ids = Vec::with_capacity(gen_len);
                    out_ids.push(token);
                    let t_dec = Instant::now();
                    for _ in 1..gen_len {
                        session.decode(token)?;
                        let logits = session.last_logits()?;
                        token = logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(idx, _)| idx as u32)
                            .unwrap_or(0);
                        out_ids.push(token);
                    }
                    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
                    Ok((pf_ms, dec_ms, out_ids))
                })?;
            let (pf_ms, dec_ms, out_ids) = generated;
            if r == 0 {
                cold_ttft = pf_ms;
                ref_tokens = out_ids.clone();
            } else if out_ids != ref_tokens {
                return Err(format!("同条件第 {r} 轮贪心输出不一致（prompt={pt}）"));
            }
            if r >= warmup {
                ttft_ms.push(pf_ms);
                prefill_tps.push(pt as f64 * 1000.0 / pf_ms.max(1e-6));
                decode_tps.push((gen_len.saturating_sub(1)) as f64 * 1000.0 / dec_ms.max(1e-6));
            }
        }
        let (ttft_p50, ttft_p95, ttft_mean, _, ttft_cv) = stats(&ttft_ms);
        let (pf_p50, pf_p95, pf_mean, _, pf_cv) = stats(&prefill_tps);
        let (dc_p50, dc_p95, dc_mean, _, dc_cv) = stats(&decode_tps);
        let rss_mb = peak_rss_bytes().map(|b| b as f64 / (1024.0 * 1024.0));
        results.push(json!({
            "kind": "llm",
            "key": format!("llm|{model_name}|{device_kind}|{precision}|t{threads}|p{pt}|g{gen_len}"),
            "model": model_name,
            "device": device_kind,
            "device_name": device_name,
            "precision": precision,
            "threads": threads,
            "batch": batch,
            "prompt_tokens": pt,
            "gen_tokens": gen_len,
            "warmup": warmup,
            "rounds": rounds,
            "load_ms": load_ms,
            "cold_ttft_ms": cold_ttft,
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "ttft_mean_ms": ttft_mean,
            "ttft_cv": ttft_cv,
            "prefill_tps": pf_p50,
            "prefill_p95_tps": pf_p95,
            "prefill_mean_tps": pf_mean,
            "prefill_cv": pf_cv,
            "decode_tps": dc_p50,
            "decode_p95_tps": dc_p95,
            "decode_mean_tps": dc_mean,
            "cv": dc_cv,
            "peak_rss_mb": rss_mb,
            "tokens_hash": fnv1a_tokens(&ref_tokens),
            "first_tokens": ref_tokens.iter().take(16).copied().collect::<Vec<_>>(),
        }));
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
            println!(
                "[bench llm] {} | {} ({}) | t={} | p={} g={} | TTFT p50={:.2}ms | prefill p50={:.1} tok/s (p95={:.1}) | decode p50={:.1} tok/s (p95={:.1}, cv={:.1}%) | hash={}",
                r["model"].as_str().unwrap_or(""),
                r["device"].as_str().unwrap_or(""),
                r["precision"].as_str().unwrap_or(""),
                r["threads"],
                r["prompt_tokens"],
                r["gen_tokens"],
                r["ttft_p50_ms"].as_f64().unwrap_or(0.0),
                r["prefill_tps"].as_f64().unwrap_or(0.0),
                r["prefill_p95_tps"].as_f64().unwrap_or(0.0),
                r["decode_tps"].as_f64().unwrap_or(0.0),
                r["decode_p95_tps"].as_f64().unwrap_or(0.0),
                r["cv"].as_f64().unwrap_or(0.0) * 100.0,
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

fn hash_tracked_objects(objs: &[nncoss_vision::TrackedObject]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: &[u8]| {
        for &x in b {
            h ^= u64::from(x);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&(objs.len() as u64).to_le_bytes());
    for o in objs {
        for f in [
            o.bbox.x1,
            o.bbox.y1,
            o.bbox.x2,
            o.bbox.y2,
            o.det_score,
            o.bad_prob,
            o.patch_anomaly,
        ] {
            mix(&f.to_bits().to_le_bytes());
        }
    }
    format!("{h:016x}")
}

fn hash_task_vision_json(val: &serde_json::Value) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: &[u8]| {
        for &x in b {
            h ^= u64::from(x);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let objs = val["objects"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    mix(&(objs.len() as u64).to_le_bytes());
    for o in objs {
        for f in [
            o["bbox"]["x1"].as_f64().unwrap_or(0.0) as f32,
            o["bbox"]["y1"].as_f64().unwrap_or(0.0) as f32,
            o["bbox"]["x2"].as_f64().unwrap_or(0.0) as f32,
            o["bbox"]["y2"].as_f64().unwrap_or(0.0) as f32,
            o["det_score"].as_f64().unwrap_or(0.0) as f32,
            o["bad_prob"].as_f64().unwrap_or(0.0) as f32,
            o["patch_anomaly"].as_f64().unwrap_or(0.0) as f32,
        ] {
            mix(&f.to_bits().to_le_bytes());
        }
    }
    format!("{h:016x}")
}

fn run_task_bench(raw: Vec<String>) -> Result<(), String> {
    let (dev_opts, rest) = parse_device_opts(&raw)?;
    let mut model: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut path_mode = "direct".to_string();
    let mut kind_override: Option<String> = None;
    let mut plugin_dir: Option<PathBuf> = None;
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

    let model_path = model.ok_or("bench task 缺少 --model <路径>")?;
    let image_path = image_path.ok_or("bench task 缺少 --image <图像路径>")?;
    let img_bytes = std::fs::read(&image_path)
        .map_err(|e| format!("读取图像 {} 失败：{e}", image_path.display()))?;
    let decoded_img = nncoss_vision::RgbImage::decode(&img_bytes)?;
    let raw_rgb = decoded_img.data.clone();
    let req_raw = json!({
        "raw_width": decoded_img.width,
        "raw_height": decoded_img.height,
        "reset": true,
    });

    let load_opts = nncoss_runtime::Options {
        precision: None,
        device: dev_opts.kind,
        gpu_precision: dev_opts.precision,
        gpu_preference: dev_opts.preference,
        mmproj: None,
    };

    let t_load = Instant::now();
    let (load_ms, first_ms, warm_samples, output_hash, obj_count) = match path_mode.as_str() {
        "direct" => {
            let source = Source::open(&model_path)?;
            let mut m = nncoss_vision::VisionModel::from_source(&source)?;
            m = m.on_device_options(&dev_opts)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let cfg = m.config().clone();
            let mut tracker = nncoss_vision::InspectionTracker::new(
                cfg.latch,
                cfg.physical,
                nncoss_vision::ScaleCalibration::PixelsOnly,
            );
            let mut first_ms = 0.0;
            let mut samples = Vec::with_capacity(rounds);
            let mut hash = String::new();
            let mut n_obj = 0usize;
            for r in 0..(warmup + rounds) {
                let t0 = Instant::now();
                tracker.reset();
                let det = m.detect(&decoded_img, None)?;
                let frame = tracker.step_with_model(
                    &det.observations,
                    det.inference_ms,
                    (decoded_img.width, decoded_img.height),
                    Some(&m),
                );
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if r == 0 {
                    first_ms = ms;
                    hash = hash_tracked_objects(&frame.objects);
                    n_obj = frame.objects.len();
                }
                if r >= warmup {
                    samples.push(ms);
                }
            }
            (load_ms, first_ms, samples, hash, n_obj)
        }
        "registry" | "plugin" => {
            let source = Source::open(&model_path)?;
            let reg = plugin_dir.map(|dir| {
                nncoss_plugin::PluginRegistry::with_store(nncoss_plugin::PluginStore::open(dir))
            });
            let kind = if path_mode == "plugin" {
                kind_override
                    .as_deref()
                    .ok_or("--path plugin 需要通过 --kind <插件任务种类> 指定外部插件")?
            } else {
                kind_override.as_deref().unwrap_or("vision")
            };
            let task = match &reg {
                Some(r) => nncoss_runtime::open_with_registry(r, &source, Some(kind), &load_opts)?,
                None => nncoss_runtime::open(&source, Some(kind), &load_opts)?,
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            let mut first_ms = 0.0;
            let mut samples = Vec::with_capacity(rounds);
            let mut hash = String::new();
            let mut n_obj = 0usize;
            for r in 0..(warmup + rounds) {
                let t0 = Instant::now();
                let out = task.run(&req_raw, &raw_rgb)?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if r == 0 {
                    first_ms = ms;
                    hash = if out.json["objects"].is_array() {
                        hash_task_vision_json(&out.json)
                    } else {
                        fnv1a_bytes(&serde_json::to_vec(&out.json).unwrap_or_default())
                    };
                    n_obj = out.json["objects"].as_array().map(Vec::len).unwrap_or(0);
                }
                if r >= warmup {
                    samples.push(ms);
                }
            }
            (load_ms, first_ms, samples, hash, n_obj)
        }
        other => {
            return Err(format!(
                "无效 --path '{other}'（可选：direct、registry、plugin）"
            ));
        }
    };

    let (p50, p95, mean, std, cv) = stats(&warm_samples);
    let fps = if p50 > 0.0 { 1000.0 / p50 } else { 0.0 };
    let payload = json!({
        "kind": "task_bench",
        "path": path_mode,
        "task_kind": kind_override.unwrap_or_else(|| "vision".into()),
        "model": model_path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "device": format!("{:?}", dev_opts.kind).to_lowercase(),
        "precision": format!("{:?}", dev_opts.precision).to_lowercase(),
        "threads": nncoss_core::pool::threads(),
        "warmup": warmup,
        "rounds": rounds,
        "load_ms": (load_ms * 100.0).round() / 100.0,
        "first_frame_ms": (first_ms * 100.0).round() / 100.0,
        "p50_ms": (p50 * 1000.0).round() / 1000.0,
        "p95_ms": (p95 * 1000.0).round() / 1000.0,
        "mean_ms": (mean * 1000.0).round() / 1000.0,
        "std_ms": (std * 1000.0).round() / 1000.0,
        "cv": (cv * 10000.0).round() / 10000.0,
        "fps": (fps * 100.0).round() / 100.0,
        "objects": obj_count,
        "output_hash": output_hash,
        "peak_rss_mb": peak_rss_bytes().map(|b| (b as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0),
        "samples_ms": warm_samples.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
    });
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "[bench task] path={:<8} load={:6.1}ms first={:6.2}ms p50={:6.2}ms p95={:6.2}ms fps={:5.1} obj={} hash={}",
            path_mode, load_ms, first_ms, p50, p95, fps, obj_count, output_hash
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
