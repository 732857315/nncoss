//! 命令行与终端界面共用的参数。

use std::path::PathBuf;

use nncoss_llm::KvPrecision;
use nncoss_nn::GpuPreference;

use crate::{Device, EngineOptions, GenerationOptions, default_model};

/// 模型、设备与采样的参数说明（两个程序的帮助都包含这一段）。
pub const COMMON_OPTIONS: &str = "  --model <路径>         模型包（.nncoss）或模型名；默认 CPU 用 model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss，
                         GPU 用 model/Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss，
                         不存在时都用 model/Qwen3-0.6B-f32.nncoss（下载与生成见 docs/models.md）
  --gpu                  在独立显卡上运行（INT8、Q4 与 f32 模型；macOS 上的环境变量见 docs/gpu.md）
  --hybrid               CPU + GPU 协同运行（多核 CPU 与独立显卡双总线并行）
  --approximate          GPU 允许近似浮点舍入（硬件不支持逐位精确时使用）
  --gpu-preference <d|i> GPU 偏好：discrete（独立显卡，默认）或 integrated（集成显卡）
  --kv-precision <p>     CPU 上 KV Cache 精度：f32、f16 或 i8（不指定时按模型默认）
  --threads <数量>       CPU 线程数（默认全部核心，同 NNCOSS_THREADS）
  --system <文本>        系统提示
  --think                允许模型先思考（显示思考过程）
  --search               联网搜索：每次提问先用搜索引擎找资料，连同来源一起交给模型
  --tools                打开工具：模型可以调用其他模型、联网搜索、打开网页、计算与查询时间
  --knowledge <目录>     挂接本地知识库（自动为工具箱加入 search_knowledge 工具）
  --speak                朗读每次的回答（model/ 下的 Qwen3-TTS 模型，见 docs/models.md）
  --resume <文件.json>   从之前 `/save` 保存的 JSON 快照继续对话
  --decode <数量>        每次回复最多生成的 token 数；默认不限（直到模型结束或上下文用满）
  --temperature <值>     采样温度，默认 0.6；0 为贪心
  --top-k <数量>         默认 20
  --top-p <值>           默认 0.95
  --seed <值>            默认 42
  --context <数量>       GPU 上一个对话最多的位置数，默认 4096
  -h, --help             显示帮助";

#[derive(Debug)]
pub struct Args {
    pub engine: EngineOptions,
    pub generation: GenerationOptions,
    pub system: Option<String>,
    pub threads: Option<usize>,
    /// `--prompt` 与 `--listen`，按给出的顺序（只有命令行接受）。
    pub prompts: Vec<Prompt>,
    /// `--stats`（只有命令行接受）。
    pub stats: bool,
    /// `--search`：每次提问先联网搜索。
    pub search: bool,
    /// `--tools`：模型可以调用工具。
    pub tools: bool,
    /// `--knowledge <目录>`：挂接本地知识库，启用 `search_knowledge` 工具。
    pub knowledge: Option<PathBuf>,
    /// `--speak`：朗读回答。
    pub speak: bool,
    /// `--resume <文件.json>`：启动时恢复的对话快照。
    pub resume: Option<PathBuf>,
}

/// 非交互模式下的一条消息。
#[derive(Debug, Clone, PartialEq)]
pub enum Prompt {
    Text(String),
    /// 音频文件，识别成文字后发出。
    Audio(PathBuf),
}

fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
}

/// 解析参数；`-h`／`--help` 时返回 None。`batch` 为 false 时不接受 `--prompt` 与 `--stats`。
pub fn parse(arguments: Vec<String>, batch: bool) -> Result<Option<Args>, String> {
    let mut model = None;
    let mut engine = EngineOptions::default();
    let mut generation = GenerationOptions::default();
    let (mut prompts, mut system, mut threads, mut stats) = (Vec::new(), None, None, false);
    let (mut search, mut tools, mut speak) = (false, false, false);
    let (mut knowledge, mut resume) = (None, None);
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} 缺少参数值"))
        };
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--gpu" => engine.device = Device::Gpu,
            "--hybrid" => engine.device = Device::Hybrid,
            "--approximate" => engine.approximate = true,
            "--gpu-preference" => engine.gpu_preference = GpuPreference::parse(&value()?)?,
            "--kv-precision" => {
                engine.kv_precision = Some(match value()?.to_ascii_lowercase().as_str() {
                    "f32" => KvPrecision::F32,
                    "f16" => KvPrecision::F16,
                    "i8" | "int8" => KvPrecision::I8,
                    other => {
                        return Err(format!(
                            "--kv-precision 只支持 f32、f16 或 i8，不是 {other}"
                        ));
                    }
                });
            }
            "--threads" => threads = Some(number(value()?, "--threads")?),
            "--system" => system = Some(value()?),
            "--think" => generation.thinking = true,
            "--search" => search = true,
            "--tools" => tools = true,
            "--knowledge" => knowledge = Some(PathBuf::from(value()?)),
            "--speak" => speak = true,
            "--resume" => resume = Some(PathBuf::from(value()?)),
            "--decode" => generation.max_new_tokens = number(value()?, "--decode")?,
            "--temperature" => generation.sampling.temperature = number(value()?, "--temperature")?,
            "--top-k" => generation.sampling.top_k = number(value()?, "--top-k")?,
            "--top-p" => generation.sampling.top_p = number(value()?, "--top-p")?,
            "--seed" => generation.seed = number(value()?, "--seed")?,
            "--context" => engine.gpu_context = number(value()?, "--context")?,
            "--prompt" if batch => prompts.push(Prompt::Text(value()?)),
            "--listen" if batch => prompts.push(Prompt::Audio(PathBuf::from(value()?))),
            "--stats" if batch => stats = true,
            other => return Err(format!("未知参数：{other}（--help 查看用法）")),
        }
    }
    engine.model = model.unwrap_or_else(|| default_model(engine.device));
    if threads == Some(0) {
        return Err("--threads 必须大于 0".into());
    }
    let sampling = &generation.sampling;
    if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
        return Err("--temperature 必须是非负的有限值".into());
    }
    if !sampling.top_p.is_finite() || sampling.top_p <= 0.0 || sampling.top_p > 1.0 {
        return Err("--top-p 必须在 (0, 1] 内".into());
    }
    Ok(Some(Args {
        engine,
        generation,
        system,
        threads,
        prompts,
        stats,
        search,
        tools,
        knowledge,
        speak,
        resume,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn options_parse_and_reject_bad_values() {
        let parsed = parse(
            args(&[
                "--model",
                "m.nncoss",
                "--gpu",
                "--prompt",
                "一",
                "--listen",
                "二.wav",
                "--think",
                "--decode",
                "16",
                "--temperature",
                "0",
                "--tools",
                "--speak",
            ]),
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.engine.model, PathBuf::from("m.nncoss"));
        assert_eq!(parsed.engine.device, Device::Gpu);
        assert_eq!(
            parsed.prompts,
            [
                Prompt::Text("一".into()),
                Prompt::Audio(PathBuf::from("二.wav"))
            ]
        );
        assert!(parsed.generation.thinking);
        assert!(parsed.tools && parsed.speak && !parsed.search);
        assert_eq!(parsed.generation.max_new_tokens, 16);
        assert_eq!(parsed.generation.sampling.temperature, 0.0);
        assert!(parse(args(&["--help"]), true).unwrap().is_none());
        for bad in [
            &["--decode", "x"][..],
            &["--decode"],
            &["--threads", "0"],
            &["--top-p", "0"],
            &["--temperature", "-1"],
            &["--bogus"],
        ] {
            assert!(parse(args(bad), true).is_err(), "{bad:?}");
        }
        // 终端界面不接受只对命令行有意义的参数。
        assert!(parse(args(&["--prompt", "一"]), false).is_err());
        assert!(parse(args(&["--listen", "a.wav"]), false).is_err());
        assert!(parse(args(&["--stats"]), false).is_err());
    }
}
