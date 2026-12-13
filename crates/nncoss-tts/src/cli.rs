//! `nncoss tts`：命令行文本转语音。

use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use nncoss_nn::package::{parse_precision, precision_name};
use nncoss_nn::{Device, DeviceKind, DeviceOptions, GpuPrecision, GpuPreference, Source};

use crate::{
    KIND, Player, Sampling, TalkerConfig, TtsModel, Voice, WritePrecision, find_model, text,
    write_wav,
};

pub use nncoss_nn::MODEL_ROOT;

pub const USAGE: &str = "\
用法: nncoss tts [选项] [文本]

在 CPU 或 GPU 上把文本合成为语音（Qwen3-TTS-12Hz CustomVoice，24 kHz 单声道）。文本取自 --text、
--file、命令行其余的参数，或者标准输入（管道）。较长的文本按句合成，合成完一句就可以先播放。

模型:
  --model <路径>          nncoss 模型包（.nncoss）或 Hugging Face 格式的模型目录，默认 model/
                          下的 TTS 模型包，其次是名字含 TTS 的目录（优先 CustomVoice）
  --precision <int8|f32>  talker 与多码本预测器的存储方式，默认 int8，模型包按包中的
                          （f32 只用于对拍）
  --device <cpu|gpu|hybrid> 在哪里计算，默认 cpu；--gpu / --hybrid 为快捷方式
  --approximate           GPU 允许近似浮点舍入（硬件不支持逐位精确时使用）
  --gpu-preference <d|i>  GPU 偏好：discrete（独立显卡，默认）或 integrated（集成显卡）
  --speaker <名字>        预置说话人，默认 vivian（不区分大小写）
  --language <语言>       auto（默认）、chinese、english、japanese、korean……
  --list                  列出说话人与语言后退出

文本:
  --text <文本>           要朗读的文本
  --file <路径>           从文件读取文本
  --markdown              文本是 Markdown：略去代码块、链接地址、表格线与强调符号

输出（至少选一个）:
  --out <路径>            写成 WAV 文件（16 位 PCM）
  --play                  边合成边播放（macOS afplay；Linux paplay、pw-play 或 aplay）

采样:
  --seed <值>             默认 0；同样的种子与文本得到同样的语音
  --temperature <值>      默认取模型的 generation_config.json（0.9）
  --top-k <数量>          默认 50                --top-p <值>   默认 1
  --greedy                全部取概率最大的码（与参考实现对拍用，语音往往不自然）
  --max-frames <数量>     每句最多的帧数（每帧 80 ms），默认 8192
  -h, --help              显示帮助";

/// 预置说话人的说明（取自模型说明）。
const SPEAKERS: &[(&str, &str)] = &[
    ("vivian", "明亮的年轻女声，中文"),
    ("serena", "温柔的年轻女声，中文"),
    ("uncle_fu", "成熟、醇厚的男声，中文"),
    ("dylan", "年轻的北京男声，北京话"),
    ("eric", "活泼的成都男声，四川话"),
    ("ryan", "富有节奏感的男声，英文"),
    ("aiden", "阳光的美式男声，英文"),
    ("ono_anna", "俏皮的日语女声，日文"),
    ("sohee", "温暖的韩语女声，韩文"),
];

struct Args {
    model: Option<PathBuf>,
    precision: Option<WritePrecision>,
    device: DeviceOptions,
    voice: Voice,
    list: bool,
    text: Option<String>,
    file: Option<PathBuf>,
    words: Vec<String>,
    markdown: bool,
    out: Option<PathBuf>,
    play: bool,
    seed: Option<u64>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    greedy: bool,
    max_frames: Option<usize>,
}

fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut args = Args {
        model: None,
        precision: None,
        device: DeviceOptions::default(),
        voice: Voice::default(),
        list: false,
        text: None,
        file: None,
        words: Vec::new(),
        markdown: false,
        out: None,
        play: false,
        seed: None,
        temperature: None,
        top_k: None,
        top_p: None,
        greedy: false,
        max_frames: None,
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
            "--speaker" => args.voice.speaker = value()?,
            "--language" => args.voice.language = value()?,
            "--list" => args.list = true,
            "--text" => args.text = Some(value()?),
            "--file" => args.file = Some(PathBuf::from(value()?)),
            "--markdown" => args.markdown = true,
            "--out" => args.out = Some(PathBuf::from(value()?)),
            "--play" => args.play = true,
            "--seed" => args.seed = Some(number(value()?, "--seed")?),
            "--temperature" => args.temperature = Some(number(value()?, "--temperature")?),
            "--top-k" => args.top_k = Some(number(value()?, "--top-k")?),
            "--top-p" => args.top_p = Some(number(value()?, "--top-p")?),
            "--greedy" => args.greedy = true,
            "--max-frames" => args.max_frames = Some(number(value()?, "--max-frames")?),
            "--" => args.words.extend(arguments.by_ref()),
            other if other.starts_with("--") => {
                return Err(format!("未知参数：{other}（--help 查看用法）"));
            }
            _ => args.words.push(argument),
        }
    }
    if args
        .temperature
        .is_some_and(|value| !(value >= 0.0 && value.is_finite()))
    {
        return Err("--temperature 不能是负数".into());
    }
    if args
        .top_p
        .is_some_and(|value| !(value > 0.0 && value <= 1.0))
    {
        return Err("--top-p 必须在 (0, 1] 内".into());
    }
    if args.max_frames == Some(0) {
        return Err("--max-frames 至少为 1".into());
    }
    Ok(Some(args))
}

/// 模型：给出的路径（模型包或目录）、`model/<名字>`，或者 model/ 下找到的 TTS 模型。
pub fn resolve_model(query: Option<&Path>) -> Result<PathBuf, String> {
    nncoss_nn::resolve_model(
        query,
        Path::new(MODEL_ROOT),
        find_model,
        &format!(
            "{MODEL_ROOT}/ 下没有 TTS 模型；下载方法见 docs/models.md\
             （w732857315/nncoss-Qwen3-TTS-12Hz-0.6B-CustomVoice），或用 --model 指定模型包或目录"
        ),
    )
}

/// 说话人与语言的列表。
pub fn voice_list(config: &TalkerConfig) -> String {
    let mut lines = vec!["说话人:".to_string()];
    for name in config.speakers.keys() {
        let note = SPEAKERS
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, note)| *note)
            .unwrap_or("");
        lines.push(format!("  {name:<10} {note}"));
    }
    lines.push(format!("语言: {}", config.language_names().join("、")));
    lines.join("\n")
}

fn read_text(args: &Args) -> Result<String, String> {
    let mut text = match (&args.text, &args.file) {
        (Some(_), Some(_)) => return Err("--text 与 --file 只能选一个".into()),
        (Some(text), None) => text.clone(),
        (None, Some(path)) => std::fs::read_to_string(path)
            .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?,
        (None, None) if !args.words.is_empty() => args.words.join(" "),
        (None, None) if !std::io::stdin().is_terminal() => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|error| format!("读取标准输入失败：{error}"))?;
            text
        }
        (None, None) => {
            return Err("需要要朗读的文本：--text、--file、参数或管道（--help 查看用法）".into());
        }
    };
    if (args.text.is_some() || args.file.is_some()) && !args.words.is_empty() {
        return Err(format!("多余的参数：{}", args.words.join(" ")));
    }
    if args.markdown {
        text = text::speakable(&text);
    }
    if text::sentences(&text).is_empty() {
        return Err("文本中没有可以朗读的内容".into());
    }
    Ok(text)
}

fn sampling(args: &Args, model: &TtsModel) -> Sampling {
    let mut sampling = model.default_sampling();
    if args.greedy {
        sampling = Sampling::greedy(sampling.max_frames);
    }
    if let Some(temperature) = args.temperature {
        sampling.temperature = temperature;
    }
    if let Some(top_k) = args.top_k {
        sampling.top_k = top_k;
    }
    if let Some(top_p) = args.top_p {
        sampling.top_p = top_p;
    }
    if let Some(max_frames) = args.max_frames {
        sampling.max_frames = max_frames;
    }
    sampling.seed = args.seed.unwrap_or(0);
    sampling
}

/// 显示用的句子开头。
fn preview(sentence: &str) -> String {
    const LIMIT: usize = 24;
    let mut text: String = sentence.chars().take(LIMIT).collect();
    if sentence.chars().count() > LIMIT {
        text.push('…');
    }
    text
}

fn run(args: Args) -> Result<(), String> {
    let path = resolve_model(args.model.as_deref())?;
    let source = Source::open(&path)?;
    source.expect_kind(KIND)?;
    let config = TalkerConfig::load(&source)?;
    if args.list {
        println!("{}", voice_list(&config));
        return Ok(());
    }
    config.voice_codes(Some(&args.voice.speaker), &args.voice.language)?;
    if args.out.is_none() && !args.play {
        return Err("需要 --out <文件> 或 --play".into());
    }
    let text = read_text(&args)?;
    let player = if args.play {
        Some(Player::new()?)
    } else {
        None
    };

    let started = Instant::now();
    let device = Device::open_with(&args.device)?;
    let model = TtsModel::from_source(&source, args.precision)?.on_device(device);
    drop(source);
    eprintln!(
        "已加载 {}（{}，{}），用时 {:.1} s",
        path.display(),
        precision_name(model.precision()),
        model.device().name(),
        started.elapsed().as_secs_f64()
    );
    if let Some(reason) = model.gpu_unsupported() {
        eprintln!("解码器在 CPU 上运行：{reason}");
    }
    let sampling = sampling(&args, &model);
    let mut failure = None;
    let speech = model.synthesize_sentences(
        &text,
        &args.voice,
        &sampling,
        &AtomicBool::new(false),
        |spoken| {
            let speech = spoken.speech;
            eprintln!(
                "[{}/{}] 音频 {:.1} s，用时 {:.1} s{}：{}",
                spoken.index + 1,
                spoken.count,
                speech.duration().as_secs_f64(),
                (speech.generate_time + speech.decode_time).as_secs_f64(),
                if speech.truncated {
                    "（达到帧数上限）"
                } else {
                    ""
                },
                preview(spoken.text)
            );
            if let Some(player) = &player {
                if let Err(error) = player.play(&speech.samples, speech.sample_rate) {
                    failure = Some(error);
                    return false;
                }
            }
            true
        },
    )?;
    if let Some(error) = failure {
        return Err(error);
    }
    eprintln!(
        "共 {} 帧、音频 {:.1} s；生成 {:.1} s、解码 {:.1} s，实时率 {:.2}",
        speech.frames,
        speech.duration().as_secs_f64(),
        speech.generate_time.as_secs_f64(),
        speech.decode_time.as_secs_f64(),
        speech.real_time_factor()
    );
    if let Some(path) = &args.out {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("无法创建 {}：{error}", parent.display()))?;
        }
        write_wav(path, &speech.samples, speech.sample_rate)?;
        eprintln!("已写入 {}", path.display());
    }
    if let Some(player) = player {
        player.finish();
    }
    Ok(())
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let args = match parse(arguments) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss tts：{error}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss tts：{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn parses_options_and_free_text() {
        let args = parse(arguments(&[
            "--speaker",
            "Ryan",
            "--play",
            "Hello",
            "world.",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(args.voice.speaker, "Ryan");
        assert!(args.play);
        assert_eq!(read_text(&args).unwrap(), "Hello world.");
        assert!(parse(arguments(&["--help"])).unwrap().is_none());
        assert!(parse(arguments(&["--top-p", "0"])).is_err());
        assert!(parse(arguments(&["--unknown"])).is_err());
        let args = parse(arguments(&["--markdown", "--", "**粗体**", "--不是参数"]))
            .unwrap()
            .unwrap();
        assert_eq!(read_text(&args).unwrap(), "粗体 --不是参数。");
        let gpu_args = parse(arguments(&[
            "--gpu",
            "--approximate",
            "--gpu-preference",
            "integrated",
            "--play",
            "你好",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(gpu_args.device.kind, DeviceKind::Gpu);
        assert_eq!(gpu_args.device.precision, GpuPrecision::Approximate);
        assert_eq!(gpu_args.device.preference, GpuPreference::Integrated);
    }
}
