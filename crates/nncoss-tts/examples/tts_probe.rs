//! 调试与对拍用的小工具（tools/check_tts.py 调用它）：
//!
//! ```text
//! tts_probe synth   --model DIR --text 文本 [--speaker S] [--language L] [--precision int8|f32]
//!                   [--greedy] [--frames N] [--seed N] --out out.wav [--codes codes.txt]
//! tts_probe decode  --model DIR --codes codes.txt --out out.f32
//! tts_probe teacher --model DIR --text 文本 [--speaker S] [--language L] --codes codes.txt --out logits.f32
//! tts_probe tokens  --model DIR --text 文本     （每行一段文本，输出每段的 token id）
//! ```
//!
//! codes.txt 每行一帧，空格分隔 16 个码。decode 输出原始 f32 波形；teacher 按帧输出
//! talker 的 logits（码本 0 的全部词表）与预测器 15 个码本的 logits（以真实的前序码为输入）。

use std::path::{Path, PathBuf};
use std::time::Instant;

use nncoss_tts::{Sampling, TtsModel, Voice, WritePrecision, write_wav};

fn main() {
    if let Err(error) = run() {
        eprintln!("错误：{error}");
        std::process::exit(1);
    }
}

struct Args {
    command: String,
    model: PathBuf,
    text: String,
    voice: Voice,
    precision: WritePrecision,
    greedy: bool,
    frames: Option<usize>,
    seed: u64,
    out: Option<PathBuf>,
    codes: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut items = std::env::args().skip(1);
    let command = items.next().ok_or("缺少子命令：synth、decode 或 teacher")?;
    let mut args = Args {
        command,
        model: PathBuf::from("model/Qwen3-TTS-12Hz-0.6B-CustomVoice"),
        text: String::new(),
        voice: Voice::default(),
        precision: WritePrecision::Int8,
        greedy: false,
        frames: None,
        seed: 0,
        out: None,
        codes: None,
    };
    while let Some(flag) = items.next() {
        let mut value = || items.next().ok_or(format!("{flag} 缺少参数"));
        match flag.as_str() {
            "--model" => args.model = value()?.into(),
            "--text" => args.text = value()?,
            "--speaker" => args.voice.speaker = value()?,
            "--language" => args.voice.language = value()?,
            "--precision" => {
                args.precision = match value()?.as_str() {
                    "int8" => WritePrecision::Int8,
                    "f32" => WritePrecision::F32,
                    other => return Err(format!("未知的精度 {other}")),
                }
            }
            "--greedy" => args.greedy = true,
            "--frames" => args.frames = Some(value()?.parse().map_err(|_| "--frames 需要整数")?),
            "--seed" => args.seed = value()?.parse().map_err(|_| "--seed 需要整数")?,
            "--out" => args.out = Some(value()?.into()),
            "--codes" => args.codes = Some(value()?.into()),
            other => return Err(format!("未知参数 {other}")),
        }
    }
    Ok(args)
}

fn read_codes(path: &Path) -> Result<Vec<u32>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("读取 {}：{error}", path.display()))?;
    text.split_whitespace()
        .map(|value| value.parse().map_err(|_| format!("码 {value} 无效")))
        .collect()
}

fn write_codes(path: &Path, codes: &[u32], groups: usize) -> Result<(), String> {
    let lines: Vec<String> = codes
        .chunks(groups)
        .map(|frame| {
            frame
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    std::fs::write(path, lines.join("\n") + "\n").map_err(|error| error.to_string())
}

fn write_f32(path: &Path, values: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(path, bytes).map_err(|error| error.to_string())
}

fn run() -> Result<(), String> {
    let args = parse()?;
    if args.command == "tokens" {
        let tokenizer = nncoss_tts::load_tokenizer(&args.model)?;
        for line in args.text.split('\n') {
            let ids = tokenizer
                .encode(line, false)
                .map_err(|error| error.to_string())?;
            let ids: Vec<String> = ids.get_ids().iter().map(u32::to_string).collect();
            println!("{}", ids.join(" "));
        }
        return Ok(());
    }
    let started = Instant::now();
    let model = TtsModel::load(&args.model, args.precision)?;
    eprintln!("加载 {:.1} s", started.elapsed().as_secs_f64());
    let out = args.out.clone().ok_or("缺少 --out")?;
    let groups = model.decoder().quantizers();
    match args.command.as_str() {
        "synth" => {
            let mut sampling = if args.greedy {
                Sampling::greedy(2048)
            } else {
                model.default_sampling()
            };
            sampling.seed = args.seed;
            if let Some(frames) = args.frames {
                sampling.max_frames = frames;
            }
            let started = Instant::now();
            let generated = model.generate_codes(&args.text, &args.voice, &sampling)?;
            let generate = started.elapsed().as_secs_f64();
            let frames = generated.codes.len() / groups;
            let started = Instant::now();
            let samples = model.decoder().decode(&generated.codes)?;
            let decode = started.elapsed().as_secs_f64();
            let audio = samples.len() as f64 / model.sample_rate() as f64;
            eprintln!(
                "{frames} 帧，音频 {audio:.2} s；生成 {generate:.2} s（{:.1} 帧/s），解码 {decode:.2} s；实时率 {:.2}{}",
                frames as f64 / generate.max(1e-9),
                (generate + decode) / audio.max(1e-9),
                if generated.truncated {
                    "（达到帧数上限）"
                } else {
                    ""
                }
            );
            write_wav(&out, &samples, model.sample_rate())?;
            if let Some(path) = &args.codes {
                write_codes(path, &generated.codes, groups)?;
            }
        }
        "decode" => {
            let codes = read_codes(args.codes.as_ref().ok_or("缺少 --codes")?)?;
            let started = Instant::now();
            let samples = model.decoder().decode(&codes)?;
            eprintln!(
                "解码 {} 帧用时 {:.2} s",
                codes.len() / groups,
                started.elapsed().as_secs_f64()
            );
            write_f32(&out, &samples)?;
        }
        "teacher" => {
            let codes = read_codes(args.codes.as_ref().ok_or("缺少 --codes")?)?;
            let talker = model.talker();
            let tokens = model.tokenize(&args.text)?;
            let prompt = talker.prompt(&tokens, Some(&args.voice.speaker), &args.voice.language)?;
            let mut session = talker.new_session()?;
            let mut predictor = talker.new_predictor()?;
            let error = |error: nncoss_llm::Error| error.to_string();
            session.prefill_embeddings(&prompt).map_err(error)?;
            let mut values = Vec::new();
            for frame in codes.chunks(groups) {
                values.extend_from_slice(session.last_logits().map_err(error)?);
                let hidden = session.hidden_state().map_err(error)?.to_vec();
                let mut next = 1;
                talker.predict_frame(&mut predictor, &hidden, frame[0], |_, logits| {
                    values.extend_from_slice(logits);
                    next += 1;
                    Ok(frame[next - 1])
                })?;
                session
                    .decode_embedding(&talker.frame_embedding(frame)?)
                    .map_err(error)?;
            }
            eprintln!(
                "提示 {} 个位置，{} 帧",
                prompt.len() / 1024,
                codes.len() / groups
            );
            write_f32(&out, &values)?;
        }
        other => return Err(format!("未知子命令 {other}")),
    }
    Ok(())
}
