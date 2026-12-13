//! `nncoss asr`：命令行语音识别。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nncoss_nn::package::parse_precision;
use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Source};

use crate::{AsrConfig, AsrModel, Options, SAMPLE_RATE, WritePrecision, find_model};

pub use nncoss_nn::MODEL_ROOT;
/// 转换音频格式时的临时目录（相对当前目录）。
pub const SCRATCH_DIR: &str = "tmp/asr-input";

pub const USAGE: &str = "\
用法: nncoss asr [选项] <音频文件>...

在 CPU 或 GPU 上把语音识别成文字（Qwen3-ASR：30 种语言与 22 种中文方言）。WAV 直接读取，其他格式
（MP3、M4A、FLAC、OGG 等）需要 ffmpeg，macOS 上也可以用系统自带的 afconvert。

模型:
  --model <路径>          nncoss 模型包（.nncoss）或 Hugging Face 格式的模型目录，默认
                          model/ 下的 ASR 模型包，其次是名字含 ASR 的目录
  --precision <int8|f32>  文本解码器的存储方式，默认 int8，模型包按包中的（f32 只用于对拍）
  --device <cpu|gpu|hybrid> 在哪里计算，默认 cpu；--gpu / --hybrid 为快捷方式
  --approximate           GPU 允许近似浮点舍入（硬件不支持逐位精确时使用）
  --gpu-preference <d|i>  GPU 偏好：discrete（独立显卡，默认）或 integrated（集成显卡）
  --list                  列出可以指定的语言后退出

识别:
  --language <语言>       指定语言，如 Chinese、English（默认由模型判断）
  --context <文本>        上下文，例如专有名词、人名，帮助识别
  --chunk-seconds <秒>    长音频在安静处切块的长度，默认 300
  --max-tokens <数量>     每块最多生成的 token 数，默认按音频长度估计

输出:
  --json                  每个文件输出一行 JSON：file、language、text、seconds
  --verbose               在标准错误显示语言、用时与实时率
  -h, --help              显示帮助";

#[derive(Debug)]
struct Args {
    model: Option<PathBuf>,
    precision: Option<WritePrecision>,
    device: DeviceOptions,
    options: Options,
    list: bool,
    json: bool,
    verbose: bool,
    files: Vec<PathBuf>,
}

fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut args = Args {
        model: None,
        precision: None,
        device: DeviceOptions::default(),
        options: Options::default(),
        list: false,
        json: false,
        verbose: false,
        files: Vec::new(),
    };
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} 缺少参数值"))
        };
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => args.model = Some(PathBuf::from(value()?)),
            "--precision" => args.precision = Some(parse_precision(&value()?)?),
            "--device" => args.device.kind = DeviceKind::parse(&value()?)?,
            "--gpu" => args.device.kind = DeviceKind::Gpu,
            "--hybrid" => args.device.kind = DeviceKind::Hybrid,
            "--approximate" => args.device.precision = GpuPrecision::Approximate,
            "--gpu-preference" => args.device.preference = GpuPreference::parse(&value()?)?,
            "--list" => args.list = true,
            "--language" => args.options.language = Some(value()?),
            "--context" => args.options.context = value()?,
            "--chunk-seconds" => {
                args.options.chunk_seconds = number(value()?, "--chunk-seconds")?;
                if args.options.chunk_seconds.is_nan() || args.options.chunk_seconds < 1.0 {
                    return Err("--chunk-seconds 至少为 1".into());
                }
            }
            "--max-tokens" => args.options.max_new_tokens = Some(number(value()?, "--max-tokens")?),
            "--json" => args.json = true,
            "--verbose" => args.verbose = true,
            "--" => args.files.extend(arguments.by_ref().map(PathBuf::from)),
            other if other.starts_with("--") => {
                return Err(format!("未知参数：{other}（--help 查看用法）"));
            }
            _ => args.files.push(PathBuf::from(argument)),
        }
    }
    if args.files.is_empty() && !args.list {
        return Err("请给出要识别的音频文件（--help 查看用法）".into());
    }
    Ok(Some(args))
}

/// 模型：给出的路径（模型包或目录）、`model/<名字>`，或者 model/ 下找到的 ASR 模型。
pub fn resolve_model(query: Option<&Path>) -> Result<PathBuf, String> {
    nncoss_nn::resolve_model(
        query,
        Path::new(MODEL_ROOT),
        find_model,
        &format!(
            "{MODEL_ROOT}/ 下没有 ASR 模型；下载方法见 docs/models.md\
             （w732857315/nncoss-Qwen3-ASR-0.6B），或用 --model 指定模型包或目录"
        ),
    )
}

/// 读入音频文件，转成 16 kHz 单声道。
pub fn load_audio(path: &Path) -> Result<Vec<f32>, String> {
    nncoss_audio::load_mono(path, SAMPLE_RATE, Path::new(SCRATCH_DIR))
}

fn run(args: Args) -> Result<(), String> {
    let path = resolve_model(args.model.as_deref())?;
    let source = Source::open(&path)?;
    source.expect_kind(crate::KIND)?;
    if args.list {
        let config = AsrConfig::load(&source)?;
        println!("可以指定的语言：{}", config.languages.join("、"));
        return Ok(());
    }
    if let Some(language) = &args.options.language {
        AsrConfig::load(&source)?.language(language)?;
    }
    let started = Instant::now();
    let device = Device::open_with(&args.device)?;
    let model = AsrModel::from_source(&source, args.precision)?.on_device(device);
    drop(source);
    if args.verbose {
        eprintln!(
            "已加载 {}（{}，{:.1} s）",
            path.display(),
            model.device().name(),
            started.elapsed().as_secs_f64()
        );
    }
    if let Some(reason) = model.gpu_unsupported() {
        eprintln!("文本解码器在 CPU 上运行：{reason}");
    }
    let mut failed = false;
    for (index, path) in args.files.iter().enumerate() {
        let result = load_audio(path).and_then(|samples| model.transcribe(&samples, &args.options));
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                eprintln!("nncoss asr：{}：{error}", path.display());
                failed = true;
                continue;
            }
        };
        if args.json {
            let line = serde_json::json!({
                "file": path.to_string_lossy(),
                "language": result.language,
                "text": result.text,
                "seconds": (result.audio_seconds * 1000.0).round() / 1000.0,
            });
            println!("{line}");
        } else if args.files.len() > 1 {
            if index > 0 {
                println!();
            }
            println!("{}：", path.display());
            println!("{}", result.text);
        } else {
            println!("{}", result.text);
        }
        if args.verbose {
            eprintln!(
                "{}：语言 {}，音频 {:.1} s，{} 个 token；特征与编码 {:.2} s，解码 {:.2} s，实时率 {:.2}{}",
                path.display(),
                if result.language.is_empty() {
                    "（无）"
                } else {
                    &result.language
                },
                result.audio_seconds,
                result.tokens,
                result.encode_time.as_secs_f64(),
                result.decode_time.as_secs_f64(),
                result.real_time_factor(),
                if result.truncated {
                    "（达到 token 上限，已截断）"
                } else {
                    ""
                }
            );
        }
    }
    if failed {
        Err("部分文件没有识别".into())
    } else {
        Ok(())
    }
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let args = match parse(arguments) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss asr：{error}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss asr：{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_CHUNK_SECONDS;

    fn arguments(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn parses_options_and_files() {
        let args = parse(arguments(&[
            "--language",
            "chinese",
            "--context",
            "吻灵枢",
            "--chunk-seconds",
            "60",
            "--json",
            "a.wav",
            "--",
            "--b.mp3",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(args.options.language.as_deref(), Some("chinese"));
        assert_eq!(args.options.context, "吻灵枢");
        assert_eq!(args.options.chunk_seconds, 60.0);
        assert!(args.json);
        assert_eq!(
            args.files,
            [PathBuf::from("a.wav"), PathBuf::from("--b.mp3")]
        );
        assert!(parse(arguments(&["--help"])).unwrap().is_none());
        assert!(parse(arguments(&[])).is_err());
        assert!(parse(arguments(&["--chunk-seconds", "0", "a.wav"])).is_err());
        assert!(parse(arguments(&["--precision", "q2", "a.wav"])).is_err());
        assert_eq!(
            parse(arguments(&["--precision", "q4", "a.wav"]))
                .unwrap()
                .unwrap()
                .precision,
            Some(WritePrecision::Q4)
        );
        assert!(parse(arguments(&["--list"])).unwrap().unwrap().list);
        assert_eq!(DEFAULT_CHUNK_SECONDS, Options::default().chunk_seconds);
        let gpu_args = parse(arguments(&[
            "--gpu",
            "--approximate",
            "--gpu-preference",
            "integrated",
            "a.wav",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(gpu_args.device.kind, DeviceKind::Gpu);
        assert_eq!(gpu_args.device.precision, GpuPrecision::Approximate);
        assert_eq!(gpu_args.device.preference, GpuPreference::Integrated);
    }
}
