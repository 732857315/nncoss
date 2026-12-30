//! Compare CPU, CPU with a GPU suffix, GPU with host embedding/sampling, and resident GPU.
#![cfg_attr(not(nncoss_gpu), allow(dead_code, unused_imports))]
use nncoss_llm::{Sampler, SamplingConfig};
use nncoss_nn::{
    Device, DeviceKind, Source,
    chat_template::{ChatFormat, ChatMessage},
};
use serde_json::json;
use std::{path::Path, time::Instant};

fn hash(ids: &[u32]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for id in ids {
        for b in id.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}
fn checkpoint() -> Result<(), String> {
    if std::env::var_os("NNCOSS_BENCH_STOP").is_some_and(|p| Path::new(&p).exists()) {
        return Err("stopped by benchmark monitor".into());
    }
    Ok(())
}
#[cfg(not(nncoss_gpu))]
fn main() {
    eprintln!("Native Vulkan build required");
}
#[cfg(nncoss_gpu)]
fn main() -> Result<(), String> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 8 {
        return Err("model device case fixed_prompt_length output_count chunk rounds".into());
    }
    let which = &a[2];
    let case = &a[3];
    let fixed: usize = a[4].parse().unwrap();
    let gen_len: usize = a[5].parse().unwrap();
    let batch: usize = a[6].parse().unwrap();
    let rounds: usize = a[7].parse().unwrap();
    assert!(gen_len >= 2 && batch >= 1 && rounds >= 1);
    let execution_mode = match which.as_str() {
        "gpu" => "gpu-resident",
        "gpu-main" => "gpu",
        name => name,
    };
    let kind = match which.as_str() {
        "cpu" => DeviceKind::Cpu,
        "gpu" | "gpu-main" => DeviceKind::Gpu,
        "hybrid" => DeviceKind::Hybrid,
        _ => return Err("device".into()),
    };
    let open = Instant::now();
    let mut precision_probe = None;
    let device = Device::open(kind)?;
    let expected_gpu = std::env::var("NNCOSS_BENCH_GPU").unwrap_or_default();
    if device.kind() != kind || (which != "cpu" && !device.name().contains(&expected_gpu)) {
        return Err(format!("unexpected device {}", device.name()));
    }
    if let Some(ctx) = device.gpu_context() {
        precision_probe = Some(ctx.gpu().bit_exact());
        if !ctx.gpu().bit_exact() {
            return Err("GPU precision probe failed".into());
        }
    }
    let path = Path::new(&a[1]);
    let (model, tok, mut eos) = if path.extension().is_some_and(|e| e == "nncossllm") {
        if fixed == 0 {
            return Err("raw weights require token IDs".into());
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        (
            nncoss_llm::Decoder::from(
                nncoss_llm::Model::from_bytes(&bytes).map_err(|e| e.to_string())?,
            ),
            None,
            vec![],
        )
    } else {
        let source = Source::open(path)?;
        let (model, tok, extra) = nncoss_llm::load_any(&source, None)?;
        (model, Some(tok), extra)
    };
    if model.modular().is_none() {
        return Err("Expected paged MoE".into());
    }
    model.prepare(&device);
    if let Some(why) = model.gpu_unsupported(&device) {
        return Err(why);
    }
    let load_s = open.elapsed().as_secs_f64();
    if let Some(t) = tok.as_ref() {
        eos.extend(ChatFormat::detect(t).eos_ids(t));
    }
    let document;
    let content = match case.as_str() {
        "document" => {
            document = std::fs::read_to_string(
                std::env::var_os("NNCOSS_BENCH_TEXT").ok_or("missing document")?,
            )
            .map_err(|e| e.to_string())?;
            document.as_str()
        }
        "en" => "What is the capital of France? Answer in one sentence.",
        "zh" => {
            "请用中文解释什么是混合专家模型（MoE），包括路由器如何选择专家，以及这种结构为什么能节省计算量。"
        }
        "rust" => {
            "请用 Rust 写一个泛型二分查找函数，在已排序的切片中查找指定值并返回其下标，同时解释时间复杂度。"
        }
        "fixed" => "",
        _ => return Err("case".into()),
    };
    let ids = if fixed == 0 {
        let tok = tok.as_ref().unwrap();
        let chat = ChatFormat::detect(tok);
        let no_think = chat == ChatFormat::Harmony || tok.token_to_id("</think>").is_some();
        let prompt = chat.render(&[ChatMessage::new("user", content)], true, no_think);
        tok.encode(prompt.as_str(), false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec()
    } else {
        // Same reproducible input rule as nncoss bench llm, no injected KV or prefixes.
        (0..fixed)
            .map(|i| ((i * 37 + 17) % (model.config().vocab_size - 16) + 16) as u32)
            .collect()
    };
    assert!(!ids.is_empty());
    // Teacher-forced comparisons exercise the same decode inputs even when
    // independent greedy generations diverge. Still sample and record our IDs.
    let replay = std::env::var_os("NNCOSS_BENCH_REPLAY_IDS")
        .map(|path| -> Result<Vec<u32>, String> {
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            let tokens: Vec<u32> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            if tokens.len() != gen_len - 1
                || tokens
                    .iter()
                    .any(|&t| t as usize >= model.config().vocab_size)
            {
                return Err("回放需要 N−1 个有效的 token ID，N 为请求输出数".into());
            }
            Ok(tokens)
        })
        .transpose()?;
    let replay_hash = replay.as_ref().map(|ids| hash(ids));
    if case == "document" && (fixed != 0 || ids.len() <= 4096) {
        return Err(format!(
            "Document needs more than 4096 input tokens, got {}",
            ids.len()
        ));
    }
    let capacity = ids
        .len()
        .checked_add(gen_len - 1)
        .ok_or("position overflow")?;
    if capacity > model.config().max_context {
        return Err("length exceeds configured context".into());
    }
    println!(
        "{}",
        json!({"event":"model","bit_exact":precision_probe,"case":case,"format":model.format_name(),"device":device.name(),"mode":which,
        "execution_mode":execution_mode,"selection":"greedy-first",
        "gpu_expert_mb":std::env::var("NNCOSS_GPU_EXPERT_CACHE_MB").ok(),
        "gpu_shared_mb":std::env::var("NNCOSS_GPU_SHARED_CACHE_MB").ok(),
        "gpu_heaps":device.gpu_context().map(|ctx|ctx.memory_heaps()),
        "threads":nncoss_core::pool::threads(),"load_s":load_s,"max_context":model.config().max_context,
        "expert_mb":std::env::var("NNCOSS_EXPERT_CACHE_MB").ok(),"prompt_hash":hash(&ids),
        "prompt_tokens":ids.len(),"generate":gen_len,"batch":batch,"capacity":capacity,"greedy":true,
        "input_ids":if ids.len()<=512 || std::env::var_os("NNCOSS_BENCH_TRACE").is_some() {Some(&ids)}else{None}})
    );
    for round in 1..=rounds {
        checkpoint()?;
        let creating = Instant::now();
        let mut session = model.session_strict(&device, capacity)?;
        if session.is_gpu() != (kind == DeviceKind::Gpu) {
            return Err("unexpected GPU session type".into());
        }
        if session.capacity() < capacity {
            return Err("session capacity".into());
        }
        if let Some(s) = session.as_modular_mut() {
            if which == "gpu" {
                s.set_gpu_resident(true)?;
                s.set_device_greedy(true)?;
            }
            if s.is_gpu() != (kind == DeviceKind::Gpu) || s.is_hybrid() != (which == "hybrid") {
                return Err("modular backend mismatch".into());
            }
        }
        let mut sampler = Sampler::new(
            SamplingConfig {
                temperature: 0.,
                top_k: 0,
                top_p: 1.,
            },
            0,
        )
        .map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(gen_len);
        let meter = || {
            device
                .gpu_context()
                .map(|c| c.completed_kernels())
                .unwrap_or_default()
        };
        let delta = |mut after: std::collections::HashMap<&'static str, u64>,
                     before: &std::collections::HashMap<&'static str, u64>| {
            for (k, v) in &mut after {
                *v -= before.get(k).copied().unwrap_or(0);
            }
            after.retain(|_, v| *v > 0);
            after
        };
        let traffic = || {
            let m = model.modular().ok_or("expected modular model")?;
            let host = m.expert_cache_stats().ok_or("expected host page cache")?;
            let gpu = m.grouped_gpu_stats().ok_or("expected device page cache")?;
            Ok::<_, String>(
                json!({"host_hits":host.hits,"host_misses":host.misses,"host_evictions":host.evictions,
                "host_bytes":host.used_bytes,"gpu_hits":gpu.hits,"gpu_misses":gpu.misses,
                "prefill_hits":gpu.prefill_hits,"shared_hits":gpu.shared_hits,"shared_bytes":gpu.shared_bytes,"shared_written_bytes":gpu.shared_written_bytes,
                "device_allocated":device.gpu_context().map(|ctx|ctx.device_allocated_bytes()),
                "workspace_spill_bytes":device.gpu_context().map(|ctx|ctx.spill_bytes()),
                "uploads":gpu.uploads,"uploaded_bytes":gpu.uploaded_bytes,"gpu_bytes":gpu.resident_bytes}),
            )
        };
        let traffic_start = traffic()?;
        let initial = meter();
        let create_elapsed = creating.elapsed().as_secs_f64();
        let pre = Instant::now();
        let mut mark = pre;
        for chunk in ids.chunks(batch) {
            let p = session.position() + chunk.len();
            session.set_compute_logits(p == ids.len());
            session.prefill(chunk)?;
            assert_eq!(session.position(), p);
            if (fixed >= 8192 || case == "document")
                && (mark.elapsed().as_secs() > 25 || p == ids.len() || p == batch)
            {
                println!(
                    "{}",
                    json!({"event":"prefill","round":round,"position":p,"seconds":pre.elapsed().as_secs_f64(),
                "tps":p as f64/pre.elapsed().as_secs_f64(),"rss":nncoss_core::mem::peak_rss_bytes()})
                );
                mark = Instant::now();
            }
            checkpoint()?;
        }
        let pf = pre.elapsed().as_secs_f64();
        let mut token = if which == "gpu" {
            session
                .as_modular_mut()
                .and_then(|s| s.selected_token())
                .ok_or("missing GPU choice")?
        } else {
            sampler
                .sample(session.last_logits()?)
                .map_err(|e| e.to_string())?
        };
        if std::env::var_os("NNCOSS_BENCH_TRACE").is_some() {
            let state = session
                .as_modular_mut()
                .ok_or("no modular session")?
                .hidden_state()?;
            eprintln!(
                "hidden={} last_hidden={:?} first_id={}",
                hash(&state.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                &state[..5],
                token
            );
        }
        let mut first_eos = if eos.contains(&token) {
            Some(1usize)
        } else {
            None
        };
        out.push(token);
        let ttft = pre.elapsed().as_secs_f64();
        let mut window = Vec::with_capacity(gen_len - 1);
        let traffic_prefill = traffic()?;
        let boundary = meter();
        let prefill_meter = delta(boundary.clone(), &initial);
        let dec = Instant::now();
        let mut last = 0.;
        for i in 1..gen_len {
            session.decode(replay.as_ref().map_or(token, |ids| ids[i - 1]))?;
            if i <= 22 && std::env::var_os("NNCOSS_BENCH_STEP_HASH").is_some() {
                let hidden = session
                    .as_modular_mut()
                    .ok_or("missing state")?
                    .hidden_state()?;
                eprintln!(
                    "step={i} hidden={}",
                    hash(&hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                );
            }
            token = if which == "gpu" {
                session
                    .as_modular_mut()
                    .and_then(|s| s.selected_token())
                    .ok_or("missing GPU choice")?
            } else {
                sampler
                    .sample(session.last_logits()?)
                    .map_err(|e| e.to_string())?
            };
            if first_eos.is_none() && eos.contains(&token) {
                first_eos = Some(i + 1);
            }
            out.push(token);
            let seconds = dec.elapsed().as_secs_f64();
            window.push(seconds - last);
            last = seconds;
            if i == 1 || i == 16 || i % 128 == 0 || i + 1 == gen_len {
                let tail = i.min(128);
                println!(
                    "{}",
                    json!({"event":"decode","position":session.position(),"tokens":i+1,"seconds":seconds,
                    "tps":i as f64/seconds,"recent_tps":tail as f64/window[i-tail..].iter().sum::<f64>(),
                    "rss":nncoss_core::mem::peak_rss_bytes()})
                );
                checkpoint()?;
            }
        }
        assert_eq!(session.position(), capacity);
        let n = gen_len - 1;
        let decode_meter = delta(meter(), &boundary);
        for (calls, steps) in [
            (&prefill_meter, ids.len().div_ceil(batch)),
            (&decode_meter, n),
        ] {
            if which == "cpu" && !calls.is_empty() {
                return Err("unexpected GPU work".into());
            }
            if which == "hybrid"
                && (!calls.contains_key("qsa_value")
                    || !calls.contains_key("nn_deltanet_step")
                    || !calls
                        .keys()
                        .any(|k| k.starts_with("q6k_head") || *k == "nn_matvec_q6k")
                    || calls.get("moe_route").copied().unwrap_or(0)
                        != (model.modular().unwrap().hybrid_gpu_layers() * steps) as u64)
            {
                return Err(format!("unexpected hybrid GPU workload: {calls:?}"));
            }
            if kind == DeviceKind::Gpu {
                for key in [
                    "moe_route",
                    "moe_reduce",
                    "hc_mix",
                    "qsa_value",
                    "nn_deltanet_step",
                ] {
                    if !calls.contains_key(key) {
                        return Err(format!("missing {key}: {calls:?}"));
                    }
                }
                if !calls.keys().any(|k| k.starts_with("moe_grouped_k")) {
                    return Err("no expert projection".into());
                }
                if which == "gpu" && !calls.contains_key("nncoss_greedy") {
                    return Err("missing device sampler".into());
                }
            }
        }
        let content_steps = first_eos.unwrap_or(gen_len + 1).saturating_sub(2).min(n);
        let content_tps = (content_steps > 0)
            .then(|| content_steps as f64 / window[..content_steps].iter().sum::<f64>());
        let half = n / 2;
        let tail_s = window[half..].iter().sum::<f64>();
        let text = tok
            .as_ref()
            .map(|t| t.decode(&out[..out.len().min(128)], false))
            .transpose()
            .map_err(|e| e.to_string())?;
        println!(
            "{}",
            json!({"event":"result","case":case,"round":round,"mode":which,"device":device.name(),"prompt_tokens":ids.len(),
            "execution_mode":execution_mode,"selection":"greedy-first",
            "replay_input_hash":replay_hash,"prompt_hash":hash(&ids),"generated":out.len(),"decode_steps":n,"end_position":session.position(),
            "session_init_s":create_elapsed,"prefill_s":pf,"prefill_tps":ids.len() as f64/pf,"ttft_s":ttft,"decode_s":last,"decode_tps":n as f64/last,
            "last_half_tps":(n-half) as f64/tail_s,"first_eos_1based":first_eos,"before_eos_tps":content_tps,"tokens_hash":hash(&out),
            "traffic_start":traffic_start,"traffic_prefill":traffic_prefill,"traffic_end":traffic()?,
            "moe_prefill_meter":prefill_meter,"moe_decode_meter":decode_meter,"eos_ids":eos,"ids":if n<256{Some(&out)}else{None},"sample":text,"peak_rss_bytes":nncoss_core::mem::peak_rss_bytes()})
        );
    }
    Ok(())
}
