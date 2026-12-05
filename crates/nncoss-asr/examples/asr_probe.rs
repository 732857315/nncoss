//! 对拍用的小工具（tools/check_asr.py 调用它）：
//!
//! ```text
//! asr_probe --model DIR --audio FILE --out DIR [--precision int8|f32] [--seconds S]
//!           [--language L] [--context C] [--max-tokens N]
//! ```
//!
//! 在 `--out` 下写出：
//!
//! - `samples.f32`：16 kHz、音量处理后的采样（模型的实际输入，参考实现由它开始）；
//! - `mel.f32`：[帧][mels] 的对数梅尔特征；
//! - `encoder.f32`：[位置][hidden] 的音频编码器输出；
//! - `prompt.txt`、`tokens.txt`：提示与贪心生成的 token id（空格分隔）；
//! - `logits.f32`：prefill 之后与每生成一个 token 之后的 logits（[步][vocab]）；
//! - `result.json`：原始输出、解析出的语言与文本，以及各数组的形状。

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use nncoss_asr::{AsrModel, SAMPLE_RATE, WritePrecision, argmax, cli, text};

fn main() {
    if let Err(error) = run() {
        eprintln!("错误：{error}");
        std::process::exit(1);
    }
}

struct Args {
    model: Option<PathBuf>,
    audio: PathBuf,
    out: PathBuf,
    precision: WritePrecision,
    seconds: Option<f64>,
    language: Option<String>,
    context: String,
    max_tokens: usize,
}

fn parse() -> Result<Args, String> {
    let mut items = std::env::args().skip(1);
    let mut args = Args {
        model: None,
        audio: PathBuf::new(),
        out: PathBuf::new(),
        precision: WritePrecision::Int8,
        seconds: None,
        language: None,
        context: String::new(),
        max_tokens: 256,
    };
    while let Some(flag) = items.next() {
        let mut value = || items.next().ok_or(format!("{flag} 缺少参数"));
        match flag.as_str() {
            "--model" => args.model = Some(value()?.into()),
            "--audio" => args.audio = value()?.into(),
            "--out" => args.out = value()?.into(),
            "--precision" => {
                args.precision = match value()?.as_str() {
                    "int8" => WritePrecision::Int8,
                    "f32" => WritePrecision::F32,
                    other => return Err(format!("未知的精度 {other}")),
                }
            }
            "--seconds" => args.seconds = Some(value()?.parse().map_err(|_| "--seconds 需要数字")?),
            "--language" => args.language = Some(value()?),
            "--context" => args.context = value()?,
            "--max-tokens" => {
                args.max_tokens = value()?.parse().map_err(|_| "--max-tokens 需要整数")?
            }
            other => return Err(format!("未知参数 {other}")),
        }
    }
    if args.audio.as_os_str().is_empty() || args.out.as_os_str().is_empty() {
        return Err("需要 --audio 与 --out".into());
    }
    Ok(args)
}

fn write_f32(path: PathBuf, values: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).map_err(|error| format!("写入 {} 失败：{error}", path.display()))
}

fn write_ids(path: PathBuf, ids: &[u32]) -> Result<(), String> {
    let line: Vec<String> = ids.iter().map(u32::to_string).collect();
    std::fs::write(&path, line.join(" ") + "\n")
        .map_err(|error| format!("写入 {} 失败：{error}", path.display()))
}

fn run() -> Result<(), String> {
    let args = parse()?;
    let directory = cli::resolve_model(args.model.as_deref())?;
    std::fs::create_dir_all(&args.out).map_err(|error| error.to_string())?;
    let mut samples = cli::load_audio(&args.audio)?;
    if let Some(seconds) = args.seconds {
        samples.truncate((seconds * SAMPLE_RATE as f64) as usize);
    }
    let samples = AsrModel::normalize(&samples);
    let model = AsrModel::load(&directory, args.precision)?;
    let language = args
        .language
        .as_deref()
        .map(|name| model.config().language(name))
        .transpose()?;

    let mel = model.features(&samples);
    let audio = model.encode(&samples)?;
    let hidden = model.config().text.hidden;
    let positions = audio.len() / hidden;
    let prompt = model.prompt_tokens(&args.context, positions, language.as_deref())?;
    let embeddings = model.prompt_embeddings(&prompt, &audio)?;

    let mut session = model.new_session()?;
    session
        .prefill_embeddings(&embeddings)
        .map_err(|error| error.to_string())?;
    let mut logits = Vec::new();
    let mut tokens = Vec::new();
    let vocab = loop {
        let last = session.last_logits().map_err(|error| error.to_string())?;
        logits.extend_from_slice(last);
        let token = argmax(last);
        if model.is_end(token) || tokens.len() == args.max_tokens {
            break last.len();
        }
        tokens.push(token);
        session.decode(token).map_err(|error| error.to_string())?;
    };
    // 与 transcribe 走同一条路径，确认两边一致。
    let stop = AtomicBool::new(false);
    let (generated, _) = model.generate(&embeddings, args.max_tokens, &stop, |_| {})?;
    if generated != tokens {
        return Err("generate 与逐步解码的结果不同".into());
    }
    let raw = model.decode_tokens(&tokens)?;
    let (parsed_language, parsed_text) = text::parse_output(&raw, language.as_deref());

    write_f32(args.out.join("samples.f32"), &samples)?;
    write_f32(args.out.join("mel.f32"), &mel)?;
    write_f32(args.out.join("encoder.f32"), &audio)?;
    write_f32(args.out.join("logits.f32"), &logits)?;
    write_ids(args.out.join("prompt.txt"), &prompt)?;
    write_ids(args.out.join("tokens.txt"), &tokens)?;
    let result = serde_json::json!({
        "raw": raw,
        "language": parsed_language,
        "text": parsed_text,
        "samples": samples.len(),
        "mels": model.config().encoder.mels,
        "frames": mel.len() / model.config().encoder.mels,
        "positions": positions,
        "hidden": hidden,
        "vocab": vocab,
        "steps": logits.len() / vocab,
    });
    std::fs::write(args.out.join("result.json"), result.to_string() + "\n")
        .map_err(|error| error.to_string())?;
    println!("{}", result);
    Ok(())
}
