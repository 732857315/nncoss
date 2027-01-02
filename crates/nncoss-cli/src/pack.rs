//! `nncoss pack`：生成 nncoss 模型包（`.nncoss`）。
//!
//! 包的格式与生成都在 nncoss-nn（见 docs/format.md）。由 Hugging Face 目录生成时，这里只按
//! config.json 的 `model_type` 选出模型的 `pack`，它用模型自己的加载代码加载一次并记录读过的
//! 内容；单独的解码器文件（旧格式 `.nncossllm`）与分词器一起装成对话模型的包。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use nncoss_llm::{self as llm, PackPrecision};
use nncoss_nn::package::{EXTENSION, find_all, precision_name};
use nncoss_nn::{Content, Package, Packed, Source, WritePrecision};

const USAGE: &str = "\
用法: nncoss pack [选项] <模型目录、GGUF、ncnn 目录或解码器文件>

生成 nncoss 模型包（.nncoss）：一个文件装下模型运行所需的全部内容，nncoss 的所有模型都用它。

由 GGUF（单文件、多分片 *-00001-of-0000N.gguf 或仅含 GGUF 的目录）生成：
  低内存流式打包为原生 .nncoss，预构建 tokenizer.json，将 MoE 专家重排为 4 KiB 对齐连续整页
  （单次 pread 读取冷专家）并跳过末尾草稿层；稠密 Q8_0 GGUF 指定 --precision int8 时逐码无损转换。
  默认 --precision native 无损保留压缩块，也支持 --precision q4 / int8 / f32。

由 Hugging Face 模型目录生成：装进模型加载时实际读过的配置、分词器与张量，解码器预先转换好
（q4、int8 或 f32）；--precision q4 时支持 --calibration 执行纯 Rust GPTQ 校准量化。按 config.json 的 model_type 支持：
  qwen3       Qwen3 对话模型（nncoss chat、tui、web、train）
  qwen2       Qwen2 对话模型
  qwen4_moe   Qwen4-MoE 混合架构对话模型
  llama       Llama 对话模型
  mistral     Mistral 对话模型
  qwen3_asr     Qwen3-ASR（nncoss asr、对话与网页的语音输入）
  qwen3_tts     Qwen3-TTS-12Hz CustomVoice（nncoss tts、对话与网页的朗读）
  nncoss_relation_encoder 双向关系编码器（f32，知识单独加载）
  nncoss_vision 统一视觉质检模型（nncoss vision、nncoss run、C ABI 与 WASM）

由 ncnn_llm INT8 目录（含 model.json 与 *.ncnn.param/.bin）生成：
  逐字节保留块长 64 的 int8 量化码并自动转换 1/scale，需通过 --tokenizer 提供 tokenizer.json。

由单独的解码器文件（旧格式 .nncossllm，f32、INT8 或 Q4）生成：解码器原样复制，与分词器一起
装成对话模型的包。

选项:
  --out <文件>                        输出路径；GGUF 默认同名 .nncoss，目录默认同级 <目录名>-<精度>.nncoss
  --precision <native|q4|int8|f32>    存储精度：GGUF 默认 native，目录默认 int8
  --calibration <文本文件>            Q4 GPTQ 校准文本（可重复多次指定；纯 Rust 收集 Hessian 并量化）
  --calibration-tokens <数量>         GPTQ 校准最多使用的 token 数（默认 65536）
  --tokenizer <路径>                  覆盖或提供 tokenizer.json（旧 .nncossllm、ncnn 与 GGUF 可用）
  --max-context <数量>                覆盖上下文长度（GGUF／ncnn 导入时可用）
  --rope-theta <值>                   覆盖 RoPE theta（ncnn 导入时可用）
  --embeddings <bf16|f32>             ncnn 导入时的嵌入精度（默认 bf16）
  --force                             输出文件已存在时覆盖
  -h, --help                          显示帮助";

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
    (
        nncoss_encoder::MODEL_TYPE,
        "Relation Encoder",
        nncoss_encoder::pack,
    ),
    ("nncoss_vision", "Vision", nncoss_vision::pack),
];

#[derive(Debug, PartialEq)]
struct Args {
    input: PathBuf,
    out: Option<PathBuf>,
    precision: Option<PackPrecision>,
    tokenizer: Option<PathBuf>,
    calibration: Vec<PathBuf>,
    calibration_tokens: usize,
    max_context: Option<usize>,
    rope_theta: Option<f32>,
    bf16_embeddings: bool,
    force: bool,
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut input = None;
    let mut out = None;
    let mut precision = None;
    let mut tokenizer = None;
    let mut calibration = Vec::new();
    let mut calibration_tokens = 65_536usize;
    let mut max_context = None;
    let mut rope_theta = None;
    let mut bf16_embeddings = true;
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
            "--precision" => precision = Some(PackPrecision::parse(&value()?)?),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
            "--calibration" => calibration.push(PathBuf::from(value()?)),
            "--calibration-tokens" => {
                let raw = value()?;
                calibration_tokens = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("--calibration-tokens 需要正整数：{raw}"))?;
            }
            "--max-context" => {
                let raw = value()?;
                max_context = Some(
                    raw.parse::<usize>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("--max-context 需要正整数：{raw}"))?,
                );
            }
            "--rope-theta" => {
                let raw = value()?;
                rope_theta = Some(
                    raw.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .ok_or_else(|| format!("--rope-theta 需要大于 0 的有限浮点数：{raw}"))?,
                );
            }
            "--embeddings" => {
                let raw = value()?;
                bf16_embeddings = match raw.as_str() {
                    "bf16" => true,
                    "f32" => false,
                    _ => return Err(format!("--embeddings 只能是 bf16 或 f32：{raw}")),
                };
            }
            "--force" => force = true,
            other if other.starts_with('-') => {
                return Err(format!("未知参数：{other}（--help 查看用法）"));
            }
            _ if input.is_some() => return Err("只能给出一个模型目录、GGUF 或解码器文件".into()),
            _ => input = Some(PathBuf::from(argument)),
        }
    }
    let input = input.ok_or("请给出模型目录、GGUF 或解码器文件（--help 查看用法）")?;
    Ok(Some(Args {
        input,
        out,
        precision,
        tokenizer,
        calibration,
        calibration_tokens,
        max_context,
        rope_theta,
        bf16_embeddings,
        force,
    }))
}

fn is_gguf_input(path: &Path) -> bool {
    if path.is_file() {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return true;
        }
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut head = [0u8; 4];
        return std::io::Read::read_exact(&mut f, &mut head).is_ok() && &head == b"GGUF";
    }
    if path.is_dir() && !path.join("config.json").is_file() {
        return llm::gguf::discover_gguf_shards(path).is_ok();
    }
    false
}

/// 默认的输出路径：GGUF 为同名 `.nncoss`（非 native 时加 `-<精度>`）；目录为 `<目录名>-<精度>.nncoss`。
fn default_output(
    input: &Path,
    is_directory: bool,
    is_gguf: bool,
    precision: PackPrecision,
) -> Result<PathBuf, String> {
    if is_gguf {
        let target =
            if is_directory {
                let name = input.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
                    format!("{} 没有目录名，请用 --out 指定输出", input.display())
                })?;
                let parent = input.parent().unwrap_or(Path::new("."));
                if matches!(precision, PackPrecision::Native) {
                    parent.join(format!("{name}.{EXTENSION}"))
                } else {
                    parent.join(format!("{name}-{}.{EXTENSION}", precision.name()))
                }
            } else if matches!(precision, PackPrecision::Native) {
                input.with_extension(EXTENSION)
            } else {
                let stem = input.file_stem().and_then(|s| s.to_str()).ok_or_else(|| {
                    format!("{} 没有文件名，请用 --out 指定输出", input.display())
                })?;
                input.with_file_name(format!("{stem}-{}.{EXTENSION}", precision.name()))
            };
        return Ok(target);
    }
    if !is_directory {
        return Ok(input.with_extension(EXTENSION));
    }
    let name = input
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("{} 没有目录名，请用 --out 指定输出", input.display()))?;
    let parent = input.parent().unwrap_or(Path::new("."));
    Ok(parent.join(format!("{name}-{}.{EXTENSION}", precision.name())))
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
    let mut lines = vec!["其他模型（nncoss asr／tts／vision 与统一接口使用）：".to_string()];
    for (name, note) in rows {
        let padding = " ".repeat(width - name.chars().count());
        lines.push(format!("  {name}{padding}  {note}"));
    }
    lines.join("\n")
}

fn run(args: Args) -> Result<(), String> {
    let input = args.input.as_path();
    if !input.exists() {
        return Err(format!("找不到 {}", input.display()));
    }
    let is_gguf = is_gguf_input(input);
    let is_directory = input.is_dir();
    let is_ncnn = llm::ncnn::is_ncnn_dir(input);
    let model_type = if is_directory && !is_gguf && !is_ncnn {
        Source::open(input)?.json("config.json")?["model_type"]
            .as_str()
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let is_encoder = model_type == nncoss_encoder::MODEL_TYPE;
    if is_encoder && !args.calibration.is_empty() {
        return Err("关系编码器不支持量化校准".into());
    }
    let effective_precision = args.precision.unwrap_or(if is_encoder {
        PackPrecision::F32
    } else if is_gguf {
        PackPrecision::Native
    } else {
        PackPrecision::Int8
    });
    let output = match &args.out {
        Some(path) => path.clone(),
        None => default_output(input, is_directory, is_gguf, effective_precision)?,
    };
    if output.exists() && !args.force {
        return Err(format!(
            "{} 已存在；用 --force 覆盖，或用 --out 指定别的路径",
            output.display()
        ));
    }
    let started = Instant::now();
    let packed = if is_ncnn {
        let tokenizer = args
            .tokenizer
            .clone()
            .ok_or("导入 ncnn_llm 目录需要用 --tokenizer 指定对应的 tokenizer.json")?;
        eprintln!(
            "正在把 ncnn INT8 目录 {} 转换为原生 {}……",
            input.display(),
            output.display()
        );
        llm::ncnn::pack_ncnn_int8(
            input,
            &output,
            &llm::ncnn::NcnnPackOptions {
                tokenizer,
                rope_theta: args.rope_theta,
                max_context: args.max_context.unwrap_or(40_960),
                bf16_embeddings: args.bf16_embeddings,
            },
        )?
    } else if is_gguf {
        eprintln!(
            "正在流式把 GGUF {} 打包为原生 {}（{}）……",
            input.display(),
            output.display(),
            effective_precision.name()
        );
        llm::pack_gguf_with_options(
            input,
            &output,
            effective_precision,
            args.tokenizer.as_deref(),
            args.max_context,
        )?
    } else if !args.calibration.is_empty() {
        if !matches!(effective_precision, PackPrecision::Q4) {
            return Err("--calibration 仅用于 --precision q4（纯 Rust GPTQ 校准量化）".into());
        }
        eprintln!(
            "正在执行纯 Rust GPTQ 校准量化：{} → {}（{} 份校准文本，最多 {} token）……",
            input.display(),
            output.display(),
            args.calibration.len(),
            args.calibration_tokens
        );
        llm::gptq::pack_q4_gptq(
            input,
            &output,
            &args.calibration,
            args.calibration_tokens,
            args.tokenizer.as_deref(),
        )?
    } else if is_directory {
        let write_precision = match effective_precision {
            PackPrecision::Q4 => WritePrecision::Q4,
            PackPrecision::Int8 => WritePrecision::Int8,
            PackPrecision::F32 => WritePrecision::F32,
            other => {
                return Err(format!(
                    "由 Hugging Face 目录生成时不支持 --precision {}（支持 q4、int8 或 f32）",
                    other.name()
                ));
            }
        };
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
        let write_precision = if model_type == nncoss_vision::MODEL_TYPE {
            WritePrecision::F32
        } else {
            write_precision
        };
        eprintln!(
            "正在把 {}（{name}）转换成 {}（{}）……",
            input.display(),
            output.display(),
            precision_name(write_precision)
        );
        pack(input, &output, write_precision)?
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
    let digest = nncoss_core::sha256::sha256_file(&packed.path).unwrap_or_default();
    println!(
        "已写出 {}：{}，用时 {:.1} s（SHA-256: {}）",
        packed.path.display(),
        format_bytes(packed.bytes),
        started.elapsed().as_secs_f64(),
        digest
    );
    println!(
        "  文件 {} 个；张量／专家页 {} 项，{}；解码器 {} 个，{}；只在解码器中用到、不另存的张量 {} 个",
        packed.files,
        packed.tensors,
        format_bytes(packed.tensor_bytes),
        packed.decoders,
        format_bytes(packed.decoder_bytes),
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
        assert_eq!(args.precision, None);
        assert_eq!(
            default_output(&args.input, true, false, PackPrecision::Int8).unwrap(),
            Path::new("model/Qwen3-ASR-0.6B-int8.nncoss")
        );
        assert_eq!(
            default_output(
                Path::new("model/a/b.nncossllm"),
                false,
                false,
                PackPrecision::Int8
            )
            .unwrap(),
            Path::new("model/a/b.nncoss")
        );
        assert_eq!(
            default_output(
                Path::new("model/q4.gguf"),
                false,
                true,
                PackPrecision::Native
            )
            .unwrap(),
            Path::new("model/q4.nncoss")
        );
        assert_eq!(
            default_output(Path::new("model/q4.gguf"), false, true, PackPrecision::Q4).unwrap(),
            Path::new("model/q4-q4.nncoss")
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
        assert_eq!(
            (args.precision, args.force),
            (Some(PackPrecision::F32), true)
        );
        assert_eq!(args.out.as_deref(), Some(Path::new("a.nncoss")));
        assert!(parse(arguments(&["--help"])).unwrap().is_none());
        assert!(parse(arguments(&[])).is_err());
        assert!(parse(arguments(&["a", "b"])).is_err());
        assert!(parse(arguments(&["--precision", "bogus", "m"])).is_err());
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
            precision: Some(PackPrecision::Int8),
            tokenizer: None,
            calibration: Vec::new(),
            calibration_tokens: 65_536,
            max_context: None,
            rope_theta: None,
            bf16_embeddings: true,
            force: false,
        })
        .unwrap_err();
        assert!(error.contains("whisper"), "{error}");
    }
}
