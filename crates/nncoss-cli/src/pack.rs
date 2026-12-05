//! `nncoss pack`：把 Hugging Face 模型目录转换成 nncoss 模型包（`.nncoss`）。
//!
//! 包的格式与生成都在 nncoss-nn（见 docs/format.md）；这里只按 config.json 的 `model_type`
//! 选出模型 crate 的 `pack`，它用模型自己的加载代码加载一次并记录读过的内容。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nncoss_nn::package::{EXTENSION, find_all, precision_from, precision_name};
use nncoss_nn::{Package, Packed, Source, WritePrecision};

const USAGE: &str = "\
用法: nncoss pack [选项] <模型目录>

把 Hugging Face 格式的模型目录转换成 nncoss 模型包（.nncoss）：一个文件，装着模型加载时实际
读过的配置、分词器与张量，解码器预先转换好（INT8 或 f32），加载时直接读入，不再转换与量化。
各个命令的 --model 都可以给模型包；model/ 下的模型包优先于同一模型的目录。

支持的模型（按 config.json 的 model_type）：
  qwen3_asr   Qwen3-ASR（nncoss asr、对话与网页的语音输入）
  qwen3_tts   Qwen3-TTS-12Hz CustomVoice（nncoss tts、对话与网页的朗读）

选项:
  --out <文件>            输出路径，默认与目录同级的 <目录名>-<精度>.nncoss
  --precision <int8|f32>  解码器的存储方式，默认 int8（f32 只用于对拍）
  --force                 输出文件已存在时覆盖
  -h, --help              显示帮助";

type Packer = fn(&Path, &Path, WritePrecision) -> Result<Packed, String>;

/// 可以打包的模型：config.json 的 model_type、名字与模型 crate 的生成函数。
const PACKERS: &[(&str, &str, Packer)] = &[
    ("qwen3_asr", "Qwen3-ASR", nncoss_asr::pack),
    ("qwen3_tts", "Qwen3-TTS", nncoss_tts::pack),
];

#[derive(Debug, PartialEq)]
struct Args {
    directory: PathBuf,
    out: Option<PathBuf>,
    precision: WritePrecision,
    force: bool,
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut directory = None;
    let mut out = None;
    let mut precision = WritePrecision::Int8;
    let mut force = false;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} 缺少参数值"))
        };
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--precision" => {
                let name = value()?;
                precision = precision_from(&name)
                    .ok_or_else(|| format!("--precision 只接受 int8 或 f32，不是“{name}”"))?;
            }
            "--force" => force = true,
            other if other.starts_with("--") => {
                return Err(format!("未知参数：{other}（--help 查看用法）"));
            }
            _ if directory.is_some() => return Err("只能给出一个模型目录".into()),
            _ => directory = Some(PathBuf::from(argument)),
        }
    }
    let directory = directory.ok_or("请给出 Hugging Face 格式的模型目录（--help 查看用法）")?;
    Ok(Some(Args {
        directory,
        out,
        precision,
        force,
    }))
}

/// 默认的输出路径：与目录同级的 `<目录名>-<精度>.nncoss`。
fn default_output(directory: &Path, precision: WritePrecision) -> Result<PathBuf, String> {
    let name = directory
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("{} 没有目录名，请用 --out 指定输出", directory.display()))?;
    let parent = directory.parent().unwrap_or(Path::new("."));
    Ok(parent.join(format!("{name}-{}.{EXTENSION}", precision_name(precision))))
}

fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

/// `root` 下的模型包（`nncoss models` 用）：路径、种类、解码器精度与大小；没有时为空。
pub fn table(root: &Path) -> String {
    let rows: Vec<(String, String)> = find_all(root)
        .iter()
        .map(|path| {
            let size = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
            let shown = path
                .strip_prefix(root)
                .unwrap_or(path)
                .display()
                .to_string();
            let note = match Package::open(path) {
                Ok(package) => format!(
                    "{} · {} · {:.2} GB",
                    package.kind(),
                    package.precision().map_or("-", precision_name),
                    size as f64 / 1e9
                ),
                Err(_) => "无法读取".to_string(),
            };
            (shown, note)
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    let width = rows
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0);
    let mut lines = vec!["模型包（.nncoss，nncoss asr／tts 与对话中的语音使用）：".to_string()];
    for (name, note) in rows {
        let padding = " ".repeat(width - name.chars().count());
        lines.push(format!("  {name}{padding}  {note}"));
    }
    lines.join("\n")
}

fn run(args: Args) -> Result<(), String> {
    let directory = args.directory.as_path();
    if !directory.is_dir() {
        return Err(format!("{} 不是模型目录", directory.display()));
    }
    let model_type = Source::open(directory)?.json("config.json")?["model_type"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let (_, name, pack) = PACKERS
        .iter()
        .find(|(kind, _, _)| *kind == model_type)
        .ok_or_else(|| {
            let known: Vec<&str> = PACKERS.iter().map(|(kind, _, _)| *kind).collect();
            format!(
                "不支持 model_type 为“{model_type}”的模型；支持 {}",
                known.join("、")
            )
        })?;
    let output = match args.out {
        Some(path) => path,
        None => default_output(directory, args.precision)?,
    };
    if output.exists() && !args.force {
        return Err(format!(
            "{} 已存在；用 --force 覆盖，或用 --out 指定别的路径",
            output.display()
        ));
    }
    eprintln!(
        "正在把 {}（{name}）转换成 {}（{}）……",
        directory.display(),
        output.display(),
        precision_name(args.precision)
    );
    let started = Instant::now();
    let packed = pack(directory, &output, args.precision)?;
    println!(
        "已写出 {}：{}，用时 {:.1} s",
        packed.path.display(),
        megabytes(packed.bytes),
        started.elapsed().as_secs_f64()
    );
    println!(
        "  文件 {} 个；张量 {} 个，{}；解码器 {} 个，{}；只在解码器中用到、不另存的张量 {} 个",
        packed.files,
        packed.tensors,
        megabytes(packed.tensor_bytes),
        packed.decoders,
        megabytes(packed.decoder_bytes),
        packed.absorbed
    );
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
                eprintln!("nncoss pack：{error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("nncoss pack：{error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn parses_arguments_and_names_the_output() {
        let args = parse(arguments(&["model/Qwen3-ASR-0.6B"]))
            .unwrap()
            .unwrap();
        assert_eq!(args.precision, WritePrecision::Int8);
        assert_eq!(
            default_output(&args.directory, args.precision).unwrap(),
            Path::new("model/Qwen3-ASR-0.6B-int8.nncoss")
        );
        let args = parse(arguments(&[
            "--precision",
            "f32",
            "--force",
            "--out",
            "a.nncoss",
            "m",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!((args.precision, args.force), (WritePrecision::F32, true));
        assert_eq!(args.out.as_deref(), Some(Path::new("a.nncoss")));
        assert!(parse(arguments(&["--help"])).unwrap().is_none());
        assert!(parse(arguments(&[])).is_err());
        assert!(parse(arguments(&["a", "b"])).is_err());
        assert!(parse(arguments(&["--precision", "q4", "m"])).is_err());
    }

    #[test]
    fn refuses_unknown_models() {
        let directory = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tmp/pack-unknown"
        ))
        .to_path_buf();
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
        let error = run(Args {
            directory,
            out: None,
            precision: WritePrecision::Int8,
            force: false,
        })
        .unwrap_err();
        assert!(error.contains("llama"), "{error}");
    }
}
