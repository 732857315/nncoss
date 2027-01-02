//! `nncoss run`：用统一的接口（nncoss-runtime）运行任意模型。

mod encoder;

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::Value;

const USAGE: &str = "\
用法: nncoss run --model <路径> [选项] [请求]

用统一的接口运行任意种类的模型（对话 llm、语音识别 asr、语音合成 tts、视觉质检 vision……）：模型包清单中的
种类决定怎样加载；请求是 JSON，字段由模型决定（用 --info 查看）；结果的 JSON 写到标准输出，
结果的字节（例如 WAV）写进 --out。与 nncoss-runtime 的 C ABI 及 WASM 模块是同一份代码。

选项:
  --model <路径>          nncoss 模型包（.nncoss）、GGUF 文件或 Hugging Face 目录（目录需给 --kind）
  --mmproj <路径>         可选多模态视觉投影器（mmproj*.gguf）；配合 --input 图片使用（同目录唯一时自动发现）
  --kind <种类>           模型的种类：llm、asr、tts、vision、diffusion、encoder
  --precision <int8|f32>  由 Hugging Face 目录加载时解码器的精度
  --device <cpu|gpu|hybrid> 在哪里计算，默认 cpu；--gpu / --hybrid 为快捷方式
  --approximate           GPU 允许近似浮点舍入（硬件不支持逐位精确时使用）
  --gpu-preference <d|i>  GPU 偏好：discrete（独立显卡，默认）或 integrated（集成显卡）
  --info                  显示模型的说明（请求的字段、输入与输出）后退出
  --request <JSON>        请求（也可以作为最后一个参数），默认 {}
  --evolve <目录>         编码器自动累积已验证的连接。省略请求时从标准输入逐行读取 JSON，空闲时整理
  --timeout-ms <毫秒>     --evolve 的单次工作进程超时，默认 30000。超时或崩溃后用 CPU 重试一次
  --input <路径>          输入的字节，例如语音识别的 WAV
  --out <路径>            把结果的字节写进文件，例如语音合成的 WAV
  --stream                流式输出：每段增量以一行 JSON 写到标准输出，最后输出汇总 JSON
  --timing                在标准错误上显示加载与运行的用时
  --repeat <n>            同一个请求运行 n 次（测速用，配合 --timing），输出最后一次的结果
  -h, --help              显示帮助

例子:
  nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --input 录音.wav
  nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --gpu --input 录音.wav
  nncoss run --model model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss --out 你好.wav '{\"text\": \"你好\"}'
  nncoss run --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --stream '{\"prompt\": \"天空是\", \"max_tokens\": 16}'
  nncoss run --model model/chestnut-vision/chestnut-vision-v1.nncoss --input 样本.png --out 标注.png '{\"annotate\": true}'";

#[derive(Default)]
struct Args {
    model: Option<PathBuf>,
    options: serde_json::Map<String, Value>,
    info: bool,
    request: Option<String>,
    input: Option<PathBuf>,
    out: Option<PathBuf>,
    stream: bool,
    timing: bool,
    repeat: Option<usize>,
    evolve: Option<PathBuf>,
    timeout_ms: Option<u64>,
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut args = Args::default();
    let mut iterator = arguments.into_iter();
    while let Some(argument) = iterator.next() {
        let mut value = |name: &str| iterator.next().ok_or(format!("{name} 需要一个值"));
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => args.model = Some(PathBuf::from(value("--model")?)),
            "--mmproj" => {
                args.options
                    .insert("mmproj".into(), Value::String(value("--mmproj")?));
            }
            "--kind" => {
                args.options
                    .insert("kind".into(), Value::String(value("--kind")?));
            }
            "--precision" => {
                args.options
                    .insert("precision".into(), Value::String(value("--precision")?));
            }
            "--device" => {
                args.options
                    .insert("device".into(), Value::String(value("--device")?));
            }
            "--gpu" => {
                args.options
                    .insert("device".into(), Value::String("gpu".into()));
            }
            "--hybrid" => {
                args.options
                    .insert("device".into(), Value::String("hybrid".into()));
            }
            "--approximate" => {
                args.options.insert("approximate".into(), Value::Bool(true));
            }
            "--gpu-preference" => {
                args.options.insert(
                    "gpu_preference".into(),
                    Value::String(value("--gpu-preference")?),
                );
            }
            "--info" => args.info = true,
            "--request" => args.request = Some(value("--request")?),
            "--evolve" => args.evolve = Some(PathBuf::from(value("--evolve")?)),
            "--timeout-ms" => {
                args.timeout_ms = Some(
                    value("--timeout-ms")?
                        .parse()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("--timeout-ms 需要正整数")?,
                );
            }
            "--input" => args.input = Some(PathBuf::from(value("--input")?)),
            "--out" => args.out = Some(PathBuf::from(value("--out")?)),
            "--stream" => args.stream = true,
            "--timing" => args.timing = true,
            "--repeat" => {
                let count = value("--repeat")?;
                args.repeat = Some(
                    count
                        .parse()
                        .ok()
                        .filter(|count| *count > 0)
                        .ok_or(format!("--repeat 需要正整数，而不是 {count}"))?,
                );
            }
            other if other.starts_with('-') => return Err(format!("未知选项 {other}")),
            other => {
                if args.request.is_some() {
                    return Err(format!("多余的参数 {other}"));
                }
                args.request = Some(other.to_string());
            }
        }
    }
    Ok(Some(args))
}

fn run(args: Args) -> Result<(), String> {
    if let Some(dir) = &args.evolve {
        return encoder::run(&args, dir);
    }
    if args.timeout_ms.is_some() {
        return Err("--timeout-ms 需要 --evolve".into());
    }
    let model = args.model.ok_or("需要 --model <路径>")?;
    let (kind, options) = nncoss_runtime::parse_options(&Value::Object(args.options))?;
    let started = Instant::now();
    let task = nncoss_runtime::open_path(&model, kind.as_deref(), &options)?;
    if args.timing {
        let seconds = started.elapsed().as_secs_f64();
        let info = task.info();
        let device = info["device"].as_str().unwrap_or("?");
        eprintln!(
            "加载 {}（{}，{device}）：{seconds:.2} s",
            model.display(),
            task.kind()
        );
        if let Some(reason) = info["gpu_unsupported"].as_str() {
            eprintln!("解码器在 CPU 上运行：{reason}");
        }
    }
    if args.info {
        let info = serde_json::to_string_pretty(&task.info()).map_err(|error| error.to_string())?;
        println!("{info}");
        return Ok(());
    }
    let request: Value = match args.request.as_deref() {
        Some("-") => serde_json::from_reader(std::io::stdin().lock())
            .map_err(|error| format!("标准输入不是 JSON：{error}"))?,
        Some(text) => {
            serde_json::from_str(text).map_err(|error| format!("请求不是 JSON：{error}"))?
        }
        None => Value::Object(Default::default()),
    };
    let input = match &args.input {
        Some(path) => {
            std::fs::read(path).map_err(|error| format!("读取 {} 失败：{error}", path.display()))?
        }
        None => Vec::new(),
    };
    let repeat = args.repeat.unwrap_or(1);
    let mut output = None;
    for round in 1..=repeat {
        let started = Instant::now();
        let stream_this = args.stream && round == repeat;
        output = Some(if stream_this {
            let mut stdout = std::io::stdout().lock();
            task.run_stream(&request, &input, &mut |chunk| {
                if !chunk.json.is_null() {
                    let _ = writeln!(stdout, "{}", chunk.json);
                    let _ = stdout.flush();
                }
                true
            })?
        } else {
            task.run(&request, &input)?
        });
        if args.timing {
            let seconds = started.elapsed().as_secs_f64();
            if repeat == 1 {
                eprintln!("运行：{seconds:.2} s");
            } else {
                eprintln!("运行（第 {round} 次）：{seconds:.2} s");
            }
        }
    }
    let output = output.expect("至少运行一次");
    println!("{}", output.json);
    match (&args.out, output.bytes.is_empty()) {
        (Some(path), _) => {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("无法创建 {}：{error}", parent.display()))?;
            }
            std::fs::write(path, &output.bytes)
                .map_err(|error| format!("写入 {} 失败：{error}", path.display()))?;
        }
        (None, false) => eprintln!(
            "结果另有 {} 字节，用 --out <路径> 写进文件",
            output.bytes.len()
        ),
        (None, true) => {}
    }
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    match parse(arguments) {
        Ok(None) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("nncoss run：{error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("nncoss run：{error}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

pub(super) fn chat(arguments: Vec<String>) -> ExitCode {
    const HELP: &str =
        "nncoss chat --encoder [--model 路径] [--gpu] [--phones] [--evolve 目录] [--prompt 消息]
    [--book 对话材料] [--idle-ms 空闲毫秒] [--structured]
直接输入中文或英文，每行一轮。/reset 清空会话，/quit 退出。
默认使用外部对话经历，--structured 切换到旧版规则问答，--phones 显示读音。
/teach 示范、/choices 查看候选、/prefer 序号、/brain、/edit JSON、/reflect、/undo、/self。
--evolve 只持久化数字状态，--idle-ms 0 暂停主动探索。";
    let mut args = Args::default();
    let mut phones = false;
    let mut structured = false;
    let mut idle_ms = 2000u64;
    let mut it = arguments.into_iter().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            "--notices" => {
                println!("{}", nncoss_encoder::PRONUNCIATION_NOTICES);
                return ExitCode::SUCCESS;
            }
            "--phones" => phones = true,
            "--structured" => structured = true,
            "--gpu" => {
                args.options
                    .insert("device".into(), Value::String("gpu".into()));
            }
            "--model" | "--evolve" | "--prompt" | "--book" | "--idle-ms" => {
                let Some(v) = it.next() else {
                    eprintln!("{k} 需要参数");
                    return ExitCode::from(2);
                };
                match k.as_str() {
                    "--book" => args.input = Some(PathBuf::from(v)),
                    "--idle-ms" => match v.parse() {
                        Ok(ms) => idle_ms = ms,
                        Err(_) => {
                            eprintln!("--idle-ms 需要非负整数");
                            return ExitCode::from(2);
                        }
                    },
                    "--model" => args.model = Some(PathBuf::from(v)),
                    "--evolve" => args.evolve = Some(PathBuf::from(v)),
                    _ => args.request = Some(v),
                }
            }
            _ => {
                eprintln!("未知选项 {k}\n{HELP}");
                return ExitCode::from(2);
            }
        }
    }
    args.model.get_or_insert_with(|| {
        let package = PathBuf::from("model/encoder-v1.nncoss");
        if package.exists() {
            package
        } else {
            PathBuf::from("crates/nncoss-encoder/preset")
        }
    });
    if !structured {
        args.input
            .get_or_insert_with(|| PathBuf::from("modelbook/knowledge/conversations.json"));
    } else if args.input.is_some() {
        eprintln!("--structured 不接收 --book");
        return ExitCode::from(2);
    }
    match encoder::chat(&args, phones, structured, idle_ms) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nncoss chat --encoder：{e}");
            ExitCode::FAILURE
        }
    }
}
