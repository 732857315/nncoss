//! 在 GPU 上运行稠密对话模型（.nncoss 或 GGUF），测 prefill 与贪心 decode，可选与 CPU 逐位对拍。
//!
//! 用法：cargo run --release -p nncoss-gpu --example llm -- --model PATH
//!       [--tokens FILE | --prompt N] [--decode N] [--iterations N] [--compare] [--profile] [--integrated]
//!       [--approximate] [--no-dot | --dot]
//!
//! --tokens 读逗号分隔的 token（与 nncoss-llm 的 bench 相同），--prompt N 用 N 个固定的 token。
//! --compare 同时在 CPU 上逐个 token 计算，比较每一步的全部 logits。
//! --profile 在 prompt 之后的位置分别计时每一类调度。
//! --no-dot 不用整数点积指令，--dot 在没有硬件加速的设备上也用（默认按设备决定，结果相同）。
//! --approximate 直接用设备的除法、开方与乘加，不作修正：结果只保证与 CPU 接近。
//! 输出的 greedy_checksum 与 nncoss-llm 的 bench 算法相同，可以直接比较生成的 token。
//! macOS 上的环境变量见 docs/gpu.md。

use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use nncoss_gpu::{Gpu, GpuModel, GpuSession, Precision, Preference};
use nncoss_llm::Session;

struct Options {
    model: String,
    prompt: Vec<u32>,
    decode: usize,
    iterations: usize,
    compare: bool,
    profile: bool,
    preference: Preference,
    precision: Precision,
    dot: Option<bool>,
}

fn parse() -> Result<Options, String> {
    let mut arguments = std::env::args().skip(1);
    let (mut model, mut tokens, mut prompt) = (None, None, None);
    let (mut decode, mut iterations, mut compare, mut profile) = (64, 3, false, false);
    let mut preference = Preference::Discrete;
    let mut precision = Precision::Exact;
    let mut dot = None;
    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().ok_or(format!("{argument} 需要一个值"));
        match argument.as_str() {
            "--model" => model = Some(value()?),
            "--tokens" => tokens = Some(value()?),
            "--prompt" => prompt = Some(value()?.parse::<usize>().map_err(|e| e.to_string())?),
            "--decode" => {
                decode = value()?
                    .parse()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?
            }
            "--iterations" => {
                iterations = value()?
                    .parse()
                    .map_err(|e: std::num::ParseIntError| e.to_string())?
            }
            "--compare" => compare = true,
            "--profile" => profile = true,
            "--integrated" => preference = Preference::Integrated,
            "--approximate" => precision = Precision::Approximate,
            "--dot" => dot = Some(true),
            "--no-dot" => dot = Some(false),
            _ => return Err(format!("未知参数 {argument}")),
        }
    }
    let model = model.ok_or("需要 --model")?;
    let prompt = match (tokens, prompt) {
        (Some(path), _) => std::fs::read_to_string(&path)
            .map_err(|e| format!("读取 {path}：{e}"))?
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .map(|part| part.trim().parse::<u32>().map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?,
        (None, length) => (0..length.unwrap_or(16) as u32)
            .map(|i| 100 + i * 7)
            .collect(),
    };
    if prompt.is_empty() {
        return Err("prompt 不能为空".into());
    }
    Ok(Options {
        model,
        prompt,
        decode,
        iterations: iterations.max(1),
        compare,
        profile,
        preference,
        precision,
        dot,
    })
}

fn argmax(logits: &[f32]) -> u32 {
    // 与 CPU 的贪心采样相同：取第一个最大值。
    let mut best = 0;
    for index in 1..logits.len() {
        if logits[index] > logits[best] {
            best = index;
        }
    }
    best as u32
}

/// 与 CPU 的 logits 的比较结果。
#[derive(Default)]
struct Comparison {
    /// 有 logits 与 CPU 逐位不同的次数。
    mismatches: usize,
    /// 贪心选出的 token 与 CPU 不同的次数。
    tokens: usize,
    /// 最大误差与 CPU 的最大 |logit| 之比。
    error: f32,
}

impl Comparison {
    fn add(&mut self, cpu: &[f32], gpu: &[f32]) {
        assert_eq!(cpu.len(), gpu.len());
        let same = cpu.iter().zip(gpu).all(|(a, b)| a.to_bits() == b.to_bits());
        if same {
            return;
        }
        self.mismatches += 1;
        self.tokens += usize::from(argmax(cpu) != argmax(gpu));
        let peak = cpu.iter().fold(0.0f32, |peak, value| peak.max(value.abs()));
        let error = cpu
            .iter()
            .zip(gpu)
            .fold(0.0f32, |error, (a, b)| error.max((a - b).abs()));
        self.error = self.error.max(error / peak);
    }
}

fn run(options: Options) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let source = nncoss_nn::Source::open(std::path::Path::new(&options.model))?;
    let model = nncoss_llm::load_any_decoder(&source, None)?
        .model()
        .cloned()
        .ok_or("此基准仅支持稠密 GPU 解码器，模块化模型请使用 nncoss bench llm")?;
    let load = started.elapsed().as_secs_f64();
    let mut gpu = Gpu::with_precision(options.preference, options.precision)?;
    if let Some(dot) = options.dot
        && gpu.set_integer_dot(dot) != dot
    {
        return Err("设备不支持整数点积".into());
    }
    let started = Instant::now();
    let gpu_model = Arc::new(GpuModel::new(&gpu, &model)?);
    let upload = started.elapsed().as_secs_f64();
    println!(
        "GPU：{}，与 CPU 逐位相同：{}（NoContraction：{}，修正除法与开方：{}，整数点积：{}）",
        gpu.name(),
        gpu.bit_exact(),
        gpu.exact(),
        gpu.corrects_rounding(),
        gpu.integer_dot()
    );
    println!(
        "model: {} prompt={} decode={} 读取 {load:.2} s，上传 {upload:.2} s",
        options.model,
        options.prompt.len(),
        options.decode
    );
    let context = options.prompt.len() + options.decode + 1;
    if options.profile {
        let mut session = GpuSession::new(gpu_model.clone(), context)?;
        session.prefill(&options.prompt)?;
        let stages = session.profile(20)?;
        let total: f64 = stages.iter().map(|(_, ms)| ms).sum();
        println!(
            "profile（位置 {}，各类调度单独计时）：",
            options.prompt.len()
        );
        for (stage, ms) in &stages {
            println!(
                "  {:<18} {ms:7.3} ms  {:5.1}%",
                stage.name(),
                ms / total * 100.0
            );
        }
        println!("  {:<18} {total:7.3} ms", "合计");
        let mut session = GpuSession::new(gpu_model.clone(), context)?;
        let batch: Vec<u32> = options
            .prompt
            .iter()
            .copied()
            .take(nncoss_gpu::PREFILL_BATCH)
            .collect();
        let stages = session.profile_prefill(&batch, 3)?;
        let total: f64 = stages.iter().map(|(_, ms)| ms).sum();
        println!("prefill profile（一批 {} 个 token）：", batch.len());
        for (stage, ms) in &stages {
            println!(
                "  {:<18} {ms:8.3} ms  {:5.1}%",
                stage.name(),
                ms / total * 100.0
            );
        }
        println!("  {:<18} {total:8.3} ms", "合计");
    }
    let mut prefill_rates = Vec::new();
    let mut decode_rates = Vec::new();
    let mut gpu_ms = Vec::new();
    let mut generated: Vec<u32> = Vec::new();
    // 第 0 轮预热（macOS 会给闲置的独立显卡降频），不计入结果。
    for iteration in 0..=options.iterations {
        let mut session = GpuSession::new(gpu_model.clone(), context)?;
        let mut cpu = if options.compare && iteration == 0 {
            Some(Session::new(model.clone(), context)?)
        } else {
            None
        };
        let mut comparison = Comparison::default();
        let started = Instant::now();
        session.prefill(&options.prompt)?;
        if let Some(cpu) = &mut cpu {
            cpu.prefill(&options.prompt)?;
            comparison.add(cpu.last_logits()?, session.last_logits()?);
        }
        let prefill = started.elapsed().as_secs_f64();
        let mut tokens = Vec::with_capacity(options.decode);
        let mut busy = 0.0;
        let started = Instant::now();
        for _ in 0..options.decode {
            let token = argmax(session.last_logits()?);
            session.decode(token)?;
            busy += session.last_seconds();
            tokens.push(token);
            if let Some(cpu) = &mut cpu {
                cpu.decode(token)?;
                comparison.add(cpu.last_logits()?, session.last_logits()?);
            }
        }
        let decode = started.elapsed().as_secs_f64();
        if cpu.is_some() {
            println!(
                "compare: prefill 与之后 {} 步 decode，logits 与 CPU 逐位不同的有 {} 次，\
                 其中贪心 token 不同 {} 次，最大相对误差 {:.2e}",
                options.decode, comparison.mismatches, comparison.tokens, comparison.error
            );
            if options.precision == Precision::Exact && comparison.mismatches > 0 {
                return Err("Exact 模式下 GPU 与 CPU 的 logits 不一致".into());
            }
        }
        if iteration > 0 {
            prefill_rates.push(options.prompt.len() as f64 / prefill);
            decode_rates.push(options.decode as f64 / decode);
            gpu_ms.push(busy / options.decode.max(1) as f64 * 1e3);
            if !generated.is_empty() && generated != tokens {
                return Err("同一输入的解码在迭代之间不一致".into());
            }
        }
        generated = tokens;
        if iteration == 0 {
            println!("dispatches_per_token: {}", session.dispatches());
        }
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let checksum = generated.iter().fold(0_u64, |acc, token| {
        acc.wrapping_mul(31).wrapping_add(u64::from(*token))
    });
    println!("prefill_tokens_per_s: {:.1}", median(&mut prefill_rates));
    println!(
        "decode_tokens_per_s: {:.1}，GPU 每个 token {:.2} ms",
        median(&mut decode_rates),
        median(&mut gpu_ms)
    );
    println!("greedy_checksum: {checksum}");
    Ok(())
}

fn main() -> ExitCode {
    match parse().map_err(|e| e.into()).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("llm：{error}");
            ExitCode::FAILURE
        }
    }
}
