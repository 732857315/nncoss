//! `nncoss pack`：生成 nncoss 模型包（`.nncoss`）。
//!
//! 包的格式与生成都在 nncoss-nn（见 docs/format.md）。由 Hugging Face 目录生成时，这里只按
//! config.json 的 `model_type` 选出模型的 `pack`，它用模型自己的加载代码加载一次并记录读过的
//! 内容；单独的解码器文件（旧格式 `.nncossllm`）与分词器一起装成对话模型的包。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nncoss_llm as llm;
use nncoss_nn::package::{EXTENSION, find_all, parse_precision, precision_name};
use nncoss_nn::{Content, Package, Packed, Source, WritePrecision};

const USAGE: &str = "\
用法: nncoss pack [选项] <模型目录或解码器文件>

生成 nncoss 模型包（.nncoss）：一个文件装下模型运行所需的全部内容，nncoss 的所有模型都用它。

由 Hugging Face 模型目录生成：装进模型加载时实际读过的配置、分词器与张量，解码器预先转换好
（INT8 或 f32），加载时直接读入，不再转换与量化。按 config.json 的 model_type 支持：
  qwen3       Qwen3 对话模型（nncoss chat、tui、web、train）
  qwen2       Qwen2 对话模型
  llama       Llama 对话模型
  mistral     Mistral 对话模型
  qwen3_asr   Qwen3-ASR（nncoss asr、对话与网页的语音输入）
  qwen3_tts   Qwen3-TTS-12Hz CustomVoice（nncoss tts、对话与网页的朗读）

由单独的解码器文件（旧格式 .nncossllm，f32、INT8 或 Q4）生成：解码器原样复制，与分词器一起
装成对话模型的包。

选项:
  --out <文件>            输出路径；目录默认与它同级的 <目录名>-<精度>.nncoss，解码器文件默认
                          同名的 .nncoss
  --precision <int8|f32>  由目录生成时解码器的存储方式，默认 int8（f32 只用于对拍）
  --tokenizer <路径>      解码器文件的分词器（tokenizer.json），默认同目录的 tokenizer.json
  --force                 输出文件已存在时覆盖
  -h, --help              显示帮助";

type Packer = fn(&Path, &Path, WritePrecision) -> Result<Packed, String>;

/// 可以由目录生成的模型：config.json 的 model_type、名字与生成函数。
const PACKERS: &[(&str, &str, Packer)] = &[
    ("qwen3", "Qwen3", llm::pack),
    ("qwen2", "Qwen2", llm::pack),
    ("qwen4_moe", "Qwen4-MoE", llm::pack),
    ("qwen4_moe_text", "Qwen4-MoE", llm::pack),
    ("llama", "Llama", llm::pack),
    ("mistral", "Mistral", llm::pack),
    ("qwen3_asr", "Qwen3-ASR", nncoss_asr::pack),
    ("qwen3_tts", "Qwen3-TTS", nncoss_tts::pack),
];

#[derive(Debug, PartialEq)]
struct Args {
    input: PathBuf,
    out: Option<PathBuf>,
    precision: WritePrecision,
    tokenizer: Option<PathBuf>,
    force: bool,
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut input = None;
    let mut out = None;
    let mut precision = WritePrecision::Int8;
    let mut tokenizer = None;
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
            "--precision" => precision = parse_precision(&value()?)?,
            "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
            "--force" => force = true,
            other if other.starts_with("--") => {
                return Err(format!("未知参数：{other}（--help 查看用法）"));
            }
            _ if input.is_some() => return Err("只能给出一个模型目录或解码器文件".into()),
            _ => input = Some(PathBuf::from(argument)),
        }
    }
    let input = input.ok_or("请给出模型目录或解码器文件（--help 查看用法）")?;
    Ok(Some(Args {
        input,
        out,
        precision,
        tokenizer,
        force,
    }))
}

/// 默认的输出路径：目录为与它同级的 `<目录名>-<精度>.nncoss`，文件为同名的 `.nncoss`。
fn default_output(
    input: &Path,
    is_directory: bool,
    precision: WritePrecision,
) -> Result<PathBuf, String> {
    if !is_directory {
        return Ok(input.with_extension(EXTENSION));
    }
    let name = input
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("{} 没有目录名，请用 --out 指定输出", input.display()))?;
    let parent = input.parent().unwrap_or(Path::new("."));
    Ok(parent.join(format!("{name}-{}.{EXTENSION}", precision_name(precision))))
}

fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.1} MB", bytes as f64 / 1e6)
    }
}

/// `root` 下对话模型以外的模型包摘要（供 `nncoss models` 与 `--json` 共用）。
pub struct PackageSummary {
    pub path: String,
    pub kind: String,
    pub format: Option<String>,
    pub bytes: u64,
    pub readable: bool,
}

pub fn other_packages(root: &Path) -> Vec<PackageSummary> {
    find_all(root)
        .iter()
        .filter(|path| llm::inspect(path).is_err())
        .map(|path| {
            let bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
            let shown = path
                .strip_prefix(root)
                .unwrap_or(path)
                .display()
                .to_string();
            match Package::open(path) {
                Ok(package) => PackageSummary {
                    path: shown,
                    kind: package.kind().to_string(),
                    format: package.format().map(str::to_string),
                    bytes,
                    readable: true,
                },
                Err(_) => PackageSummary {
                    path: shown,
                    kind: String::new(),
                    format: None,
                    bytes,
                    readable: false,
                },
            }
        })
        .collect()
}

/// `root` 下对话模型以外的模型包（`nncoss models` 用）：路径、种类、解码器格式与大小；没有时
/// 为空。对话模型在上面的模型表中。
pub fn table(root: &Path) -> String {
    let rows: Vec<(String, String)> = other_packages(root)
        .into_iter()
        .map(|item| {
            let note = if item.readable {
                format!(
                    "{} · {} · {}",
                    item.kind,
                    item.format.as_deref().unwrap_or("-"),
                    format_bytes(item.bytes)
                )
            } else {
                "无法读取".to_string()
            };
            (item.path, note)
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
    let mut lines = vec!["其他模型（nncoss asr／tts 与对话中的语音使用）：".to_string()];
    for (name, note) in rows {
        let padding = " ".repeat(width - name.chars().count());
        lines.push(format!("  {name}{padding}  {note}"));
    }
    lines.join("\n")
}

fn run(args: Args) -> Result<(), String> {
    let input = args.input.as_path();
    let is_directory = input.is_dir();
    let output = match &args.out {
        Some(path) => path.clone(),
        None => default_output(input, is_directory, args.precision)?,
    };
    if output.exists() && !args.force {
        return Err(format!(
            "{} 已存在；用 --force 覆盖，或用 --out 指定别的路径",
            output.display()
        ));
    }
    let started = Instant::now();
    let packed = if is_directory {
        let model_type = Source::open(input)?.json("config.json")?["model_type"]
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
        eprintln!(
            "正在把 {}（{name}）转换成 {}（{}）……",
            input.display(),
            output.display(),
            precision_name(args.precision)
        );
        pack(input, &output, args.precision)?
    } else if input.is_file() {
        let tokenizer = args
            .tokenizer
            .clone()
            .unwrap_or_else(|| input.with_file_name(llm::TOKENIZER));
        if !tokenizer.is_file() {
            return Err(format!(
                "找不到分词器 {}；用 --tokenizer 指定 tokenizer.json",
                tokenizer.display()
            ));
        }
        eprintln!(
            "正在把 {} 与分词器 {} 装成 {}……",
            input.display(),
            tokenizer.display(),
            output.display()
        );
        llm::assemble(
            Content::File(input.to_path_buf()),
            Content::File(tokenizer),
            Vec::new(),
            &output,
        )?
    } else {
        return Err(format!("找不到 {}", input.display()));
    };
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
            default_output(&args.input, true, args.precision).unwrap(),
            Path::new("model/Qwen3-ASR-0.6B-int8.nncoss")
        );
        assert_eq!(
            default_output(Path::new("model/a/b.nncossllm"), false, args.precision).unwrap(),
            Path::new("model/a/b.nncoss")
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
        std::fs::write(
            directory.join("config.json"),
            r#"{"model_type": "whisper"}"#,
        )
        .unwrap();
        let error = run(Args {
            input: directory,
            out: None,
            precision: WritePrecision::Int8,
            tokenizer: None,
            force: false,
        })
        .unwrap_err();
        assert!(error.contains("whisper"), "{error}");
    }
}
