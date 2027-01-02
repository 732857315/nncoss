//! nncoss：统一的命令入口。对话的三种界面共用 `nncoss-chat` 的引擎与模型工作台。

mod bench;
mod pack;
mod plugin;
mod run;
mod verify;

use std::path::PathBuf;
use std::process::ExitCode;

use nncoss_chat::cli::model_table;
use nncoss_chat::workbench::{MODEL_ROOT, scan};

const USAGE: &str = "\
nncoss：基于 WASM 与 LLVM 的跨平台神经网络框架（早期原型）

用法: nncoss <命令> [选项]

命令:
  chat      命令行对话：交互，或用 --prompt／管道回答一次
  chat --encoder  用纯编码器进行中英文多轮文字对话，--phones 显示读音
  tui       全屏的终端对话界面
  web       统一多模态浏览器工作台（对话 / 视觉质检 / 语音 / 训练与进化 / 模型中心，默认 http://127.0.0.1:8765/）
  train     训练模型：从头训练、全参数微调、LoRA、DPO 偏好对齐（train dpo）或 Q4 KL 蒸馏（train distill），支持 CPU/GPU
  evolve    非传统训练自治进化：猜测式权重/结构编辑 + 宕机自动复原 + 适者生存（支持 mutate / self / external）
  edit      权重与结构编辑：inspect、apply、scale-tensor、diff、merge、evolve
  tts       文本转语音：写成 WAV 文件或直接播放（Qwen3-TTS，CPU／GPU）
  asr       语音识别：把音频文件识别成文字（Qwen3-ASR，CPU／GPU）
  vision    实时视觉质检与追踪锁定：检测、好坏与细分类、Re-ID 复检、不可逆坏果锁存与体积重量估算
  pack      把模型目录、GGUF 或 ncnn 目录转换成 nncoss 模型包（.nncoss），支持 q4/GPTQ/int8/f32
  verify    纯 Rust 核验：Q4 质量对拍、分块加载校验、模型包 SHA-256、ONNX 检查与 Markdown 文档校验
  bench     可复现基准测试：bench llm（TTFT/prefill/decode）/ bench ops（通用算子）/ bench task（direct/registry/plugin 隔离对比）
  plugin    受信任插件管理：install / list / info / enable / disable / rollback / remove / run-op（原生 DLL/.dylib/.so 与 WASM 沙箱）
  run       用统一的接口运行任意模型与外部插件任务（对话、语音识别、语音合成、视觉质检、扩散生成及外部插件）
  models    列出本地的模型（默认 model/ 目录；支持 --json）
  help      显示本帮助；nncoss <命令> --help 查看各命令的选项

三种对话界面都可以用 --model <名字或路径> 选模型、--gpu 或 --hybrid 在显卡／协同模式下运行，运行中随时切换模型与设备
（命令行与终端界面用 /model，终端界面也可以按 F2，网页在顶栏模型浮层、设备分段控件或 /models 模型中心一键切换）。";

fn models(arguments: &[String]) -> ExitCode {
    let mut json_output = false;
    let mut root: Option<PathBuf> = None;
    for argument in arguments {
        match argument.as_str() {
            "-h" | "--help" => {
                println!(
                    "用法: nncoss models [--json] [目录]\n\n列出目录（默认 {MODEL_ROOT}/）与其下一层子目录中的对话模型（.nncoss 与 .gguf）：\n\
                     名字、格式、参数量、大小与可以运行的设备。对话中用 /model <名字> 换模型。\n\
                     之后列出其他模型（视觉质检、语音识别、语音合成）的模型包：种类、格式与大小。\n\
                     加上 --json 时以结构化 JSON 输出全部模型信息。"
                );
                return ExitCode::SUCCESS;
            }
            "--json" => json_output = true,
            other if other.starts_with('-') => {
                eprintln!("nncoss models：未知选项 {other}");
                return ExitCode::from(2);
            }
            other => {
                if root.is_some() {
                    eprintln!("nncoss models：只能指定一个目录");
                    return ExitCode::from(2);
                }
                root = Some(PathBuf::from(other));
            }
        }
    }
    let root = root.unwrap_or_else(|| PathBuf::from(MODEL_ROOT));
    let models = scan(&root);
    if json_output {
        let chat: Vec<serde_json::Value> = models
            .iter()
            .map(|entry| {
                serde_json::json!({
                    "name": entry.name,
                    "path": entry.path.display().to_string(),
                    "format": entry.format(),
                    "layers": entry.config.layer_count,
                    "hidden": entry.config.hidden_size,
                    "max_context": entry.config.max_context,
                    "bytes": entry.bytes,
                    "parameters": entry.parameters(),
                    "gpu": entry.runs_on_gpu(),
                })
            })
            .collect();
        let others: Vec<serde_json::Value> = pack::other_packages(&root)
            .into_iter()
            .map(|item| {
                serde_json::json!({
                    "path": item.path,
                    "kind": item.kind,
                    "format": item.format,
                    "bytes": item.bytes,
                    "readable": item.readable,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "root": root.display().to_string(),
            "chat": chat,
            "packages": others,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_default()
        );
        return ExitCode::SUCCESS;
    }
    println!("{}", model_table(&models, None));
    let packages = pack::table(&root);
    if !packages.is_empty() {
        println!("\n{packages}");
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    let Some(command) = arguments.next() else {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    };
    let rest: Vec<String> = arguments.collect();
    match command.as_str() {
        "chat" if rest.first().is_some_and(|s| s == "--encoder") => run::chat(rest),
        "chat" => nncoss_chat::cli::main(rest),
        "tui" => nncoss_chat::tui::main(rest),
        "web" => match nncoss_web::run_from_args(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("nncoss web：{error}");
                ExitCode::from(2)
            }
        },
        "train" => nncoss_train::cli::main(rest),
        "evolve" => {
            let mut forwarded = Vec::with_capacity(rest.len() + 1);
            forwarded.push("evolve".into());
            forwarded.extend(rest);
            nncoss_edit::cli::main(forwarded)
        }
        "edit" => nncoss_edit::cli::main(rest),
        "tts" => nncoss_tts::cli::main(rest),
        "asr" => nncoss_asr::cli::main(rest),
        "vision" => nncoss_vision::cli::main(rest),
        "pack" => pack::main(rest),
        "verify" => verify::main(rest),
        "bench" => bench::main(rest),
        "plugin" => plugin::main(rest),
        "run" => run::main(rest),
        "models" => models(&rest),
        "help" | "-h" | "--help" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("nncoss {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("nncoss：未知命令 {other}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
