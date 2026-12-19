//! 命令行、终端界面共用的斜杠命令。

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{Conversation, GenerationOptions};

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Help,
    Exit,
    /// 清空对话。
    Reset,
    /// 重新生成最后一轮的回复。
    Retry,
    /// 当前的模型、上下文与设置。
    Info,
    /// None 为切换。
    Think(Option<bool>),
    /// 联网搜索；None 为切换。
    Search(Option<bool>),
    /// 工具（模型可以调用其他模型、搜索、打开网页、计算）；None 为切换。
    Tools(Option<bool>),
    /// 直接问另一个模型（不进入当前对话）：(模型, 问题)。
    Ask(String, String),
    Stats(Option<bool>),
    /// None 为去掉系统提示。
    System(Option<String>),
    /// 列出本地的模型。
    Models,
    /// 换模型（名字、路径或部分名字），对话接着用。
    Model(String),
    /// 保存对话为 Markdown 或 `.json` 快照（不给文件名时自动取名）。
    Save(Option<String>),
    /// 从 `.json` 快照恢复对话。
    Load(String),
    /// None 为显示当前设置。
    Set(Option<(String, String)>),
    /// 朗读回答。
    Speak(Speak),
    /// 语音输入：识别音频文件，作为消息发出（参数为文件，未去引号与转义）。
    Listen(String),
    /// 训练与自治进化快捷引导或查看进化账本状态（`/train [status [目录]]`）。
    Train(Option<String>),
}

/// `/speak` 的参数。
#[derive(Clone, Debug, PartialEq)]
pub enum Speak {
    Toggle,
    Set(bool),
    /// 列出可用说话人。
    List,
    /// 换说话人（同时打开朗读）。
    Speaker(String),
}

/// 命令说明（每行一个）。
pub const HELP: &str = "\
  /models               列出本地的模型          /model <名字>      换模型，对话接着用
  /retry                重新生成上一轮的回复    /reset             清空对话
  /think [on|off]       切换思考模式            /system [文本]     换系统提示并清空对话
  /search [on|off]      联网搜索：提问前先用搜索引擎找资料，回答后列出来源
  /tools [on|off]       工具：模型可以调用其他模型、联网搜索、打开网页、计算与查询时间
  /ask <模型> <问题>    直接问另一个模型（回答不进入当前对话）
  /set [项 值]          查看或修改采样设置（temperature、top-k、top-p、decode、seed）
  /speak [on|off|list|说话人] 朗读回答（Qwen3-TTS，list 列出说话人）
  /listen <音频文件>    语音输入：识别文件里的话（Qwen3-ASR），作为消息发出
  /train [status [目录]] 查看训练／自治进化命令模板，或读取 ledger.jsonl 进度
  /save [文件(.md|.json)] 保存对话或 JSON 快照  /load <文件.json>  从快照继续对话
  /info                 当前的模型、上下文与设置 /stats [on|off]    每轮后的统计
  /help                 显示命令                /exit              退出";

/// 解析一行输入；不以 `/` 开头时返回 None。
pub fn parse(line: &str) -> Option<Result<Command, String>> {
    let command = line.trim().strip_prefix('/')?;
    let (name, argument) = command
        .split_once(char::is_whitespace)
        .map(|(name, rest)| (name, rest.trim()))
        .unwrap_or((command, ""));
    let switch = |argument: &str| match argument {
        "" => Ok(None),
        "on" | "开" => Ok(Some(true)),
        "off" | "关" => Ok(Some(false)),
        other => Err(format!("/{name} 只接受 on 或 off，不是“{other}”")),
    };
    let optional = |argument: &str| (!argument.is_empty()).then(|| argument.to_string());
    Some(match name {
        "help" | "?" => Ok(Command::Help),
        "exit" | "quit" => Ok(Command::Exit),
        "reset" | "clear" => Ok(Command::Reset),
        "retry" | "regenerate" => Ok(Command::Retry),
        "info" => Ok(Command::Info),
        "think" => switch(argument).map(Command::Think),
        "search" | "web" => switch(argument).map(Command::Search),
        "tools" | "tool" => switch(argument).map(Command::Tools),
        "ask" => match argument.split_once(char::is_whitespace) {
            Some((model, question)) if !question.trim().is_empty() => {
                Ok(Command::Ask(model.to_string(), question.trim().to_string()))
            }
            _ => Err("用法：/ask <模型> <问题>，例如 /ask qwen3-1.7b 写一首关于秋天的诗".into()),
        },
        "stats" => switch(argument).map(Command::Stats),
        "system" => Ok(Command::System(optional(argument))),
        "models" => Ok(Command::Models),
        "model" if argument.is_empty() => Ok(Command::Models),
        "model" => Ok(Command::Model(argument.to_string())),
        "save" => Ok(Command::Save(optional(argument))),
        "load" | "resume" if argument.is_empty() => {
            Err("用法：/load <快照.json>，例如 /load tmp/conversations/chat.json".into())
        }
        "load" | "resume" => Ok(Command::Load(argument.to_string())),
        "speak" | "voice" => Ok(Command::Speak(match argument {
            "" => Speak::Toggle,
            "on" | "开" => Speak::Set(true),
            "off" | "关" => Speak::Set(false),
            "list" | "ls" | "列表" => Speak::List,
            speaker => Speak::Speaker(speaker.to_string()),
        })),
        "listen" | "hear" if argument.is_empty() => {
            Err("用法：/listen <音频文件>，例如 /listen ~/录音.m4a".into())
        }
        "listen" | "hear" => Ok(Command::Listen(argument.to_string())),
        "train" | "evolve" => Ok(Command::Train(optional(argument))),
        "set" if argument.is_empty() => Ok(Command::Set(None)),
        "set" => match argument.split_once(char::is_whitespace) {
            Some((key, value)) => Ok(Command::Set(Some((
                key.to_string(),
                value.trim().to_string(),
            )))),
            None => Err(format!("/set {argument} 缺少值，例如 /set temperature 0.7")),
        },
        _ => Err(format!("未知命令 /{name}；/help 查看命令")),
    })
}

/// 当前的采样设置，例如“温度 0.6 · top-k 20 · top-p 0.95 · 长度 不限 · 种子 42 · 思考 关”。
pub fn settings(options: &GenerationOptions) -> String {
    let length = match options.max_new_tokens {
        0 => "不限".to_string(),
        cap => format!("{cap} 个 token"),
    };
    format!(
        "温度 {} · top-k {} · top-p {} · 长度 {length} · 种子 {} · 思考 {}",
        options.sampling.temperature,
        options.sampling.top_k,
        options.sampling.top_p,
        options.seed,
        if options.thinking { "开" } else { "关" }
    )
}

/// `/set 项 值`：修改采样设置，返回说明。
pub fn set(options: &mut GenerationOptions, key: &str, value: &str) -> Result<String, String> {
    let number = |value: &str| -> Result<f32, String> {
        value
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("“{value}”不是数字"))
    };
    let count = |value: &str| -> Result<u64, String> {
        value
            .parse::<u64>()
            .map_err(|_| format!("“{value}”不是非负整数"))
    };
    match key {
        "temperature" | "temp" | "温度" => {
            let temperature = number(value)?;
            if temperature < 0.0 {
                return Err("温度不能是负数".into());
            }
            options.sampling.temperature = temperature;
        }
        "top-k" | "top_k" | "topk" => options.sampling.top_k = count(value)? as usize,
        "top-p" | "top_p" | "topp" => {
            let top_p = number(value)?;
            if top_p <= 0.0 || top_p > 1.0 {
                return Err("top-p 必须在 (0, 1] 内".into());
            }
            options.sampling.top_p = top_p;
        }
        "decode" | "length" | "长度" => options.max_new_tokens = count(value)? as usize,
        "seed" | "种子" => options.seed = count(value)?,
        other => {
            return Err(format!(
                "未知设置“{other}”；可以设 temperature、top-k、top-p、decode、seed"
            ));
        }
    }
    Ok(settings(options))
}

/// `/save` 不给文件名时的默认位置：`tmp/conversations/nncoss-<秒>.md`。
pub fn default_save_path() -> PathBuf {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    PathBuf::from(format!("tmp/conversations/nncoss-{seconds}.md"))
}

/// 写入对话，返回写到的位置。
pub fn save(text: &str, file: Option<&str>) -> Result<PathBuf, String> {
    let path = file.map(PathBuf::from).unwrap_or_else(default_save_path);
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("无法创建 {}：{error}", parent.display()))?;
    }
    std::fs::write(&path, text).map_err(|error| format!("无法写入 {}：{error}", path.display()))?;
    Ok(path)
}

/// 按扩展名保存对话：`.json` 写出可 `/load` 恢复的快照，其余写出 Markdown 记录。
pub fn save_conversation(
    conversation: &Conversation,
    file: Option<&str>,
) -> Result<PathBuf, String> {
    let is_json = file.is_some_and(|name| {
        std::path::Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    });
    if is_json {
        let json = serde_json::to_string_pretty(&conversation.snapshot())
            .map_err(|error| format!("序列化对话快照失败：{error}"))?;
        save(&json, file)
    } else {
        save(&conversation.transcript(), file)
    }
}

/// 生成 `/train` 与 `/evolve` 命令的快捷引导，或读取 `ledger.jsonl` 汇报自治进化进度。
pub fn train_summary(current_model: Option<&str>, argument: Option<&str>) -> String {
    let model = current_model.unwrap_or("model/<模型>.nncoss");
    if let Some(arg) = argument
        && let Some(rest) = arg.strip_prefix("status")
    {
        let dir = rest.trim();
        let dir = if dir.is_empty() { "tmp/evolve" } else { dir };
        let ledger = std::path::Path::new(dir).join("ledger.jsonl");
        let Ok(text) = std::fs::read_to_string(&ledger) else {
            return format!(
                "未找到进化账本 {}。\n可先运行：nncoss evolve --model {model} --probes tmp/probes.jsonl --workdir {dir} --proposer self",
                ledger.display()
            );
        };
        let (mut total, mut promoted, mut rejected, mut rolled_back) = (0usize, 0, 0, 0);
        let mut last_gen = 0usize;
        let mut last_score: Option<f64> = None;
        let mut last_layers: Option<u64> = None;
        for line in text.lines() {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
                continue;
            };
            total += 1;
            if let Some(g) = v["generation"].as_u64() {
                last_gen = g as usize;
            }
            last_score = v["champion_score"].as_f64();
            last_layers = v["layers"].as_u64();
            match v["verdict"].as_str() {
                Some("promoted") => promoted += 1,
                Some("rejected") => rejected += 1,
                Some("rolled_back") => rolled_back += 1,
                _ => {}
            }
        }
        return format!(
            "进化账本：{}（共 {total} 条记录，最新世代 {last_gen}）\n  晋升：{promoted} | 淘汰：{rejected} | 宕机回滚：{rolled_back} | 当前最优分：{} | 层数：{}",
            ledger.display(),
            last_score.map_or_else(|| "-".into(), |s| format!("{s:.5}")),
            last_layers.map_or_else(|| "-".into(), |l| l.to_string()),
        );
    }
    format!(
        "训练与自治进化命令（当前模型：{model}）：\n\
         • 自治自我进化（无反向传播）：nncoss evolve --model {model} --probes tmp/probes.jsonl --proposer self --generations 50 --out tmp/evolved.nncoss\n\
         • LLM LoRA/SFT 微调：       nncoss train --model {model} --data tmp/sft.jsonl --method lora --device gpu --steps 100 --out tmp/sft.nncoss\n\
         • LLM DPO 偏好对齐：        nncoss train dpo --model {model} --data tmp/dpo.jsonl --method lora --device gpu --steps 50 --out tmp/dpo.nncoss\n\
         • 视觉质检模型训练：        nncoss vision train --dataset tmp/chestnut --steps 200 --out tmp/vision.nncoss\n\
         • 查看进化进度：            /train status [workdir]（默认 tmp/evolve）\n\
         • 浏览器可视化工作台：      运行 `nncoss web` 后打开 /train"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_parse_with_and_without_arguments() {
        assert_eq!(parse("你好"), None);
        assert_eq!(parse("/model"), Some(Ok(Command::Models)));
        assert_eq!(
            parse("/model qwen3-0.6b-q4"),
            Some(Ok(Command::Model("qwen3-0.6b-q4".into())))
        );
        assert_eq!(parse("/think"), Some(Ok(Command::Think(None))));
        assert_eq!(parse("/think off"), Some(Ok(Command::Think(Some(false)))));
        assert_eq!(parse("/search on"), Some(Ok(Command::Search(Some(true)))));
        assert_eq!(parse("/web"), Some(Ok(Command::Search(None))));
        assert_eq!(parse("/tools off"), Some(Ok(Command::Tools(Some(false)))));
        assert_eq!(
            parse("/ask qwen3-1.7b 写一首 诗"),
            Some(Ok(Command::Ask("qwen3-1.7b".into(), "写一首 诗".into())))
        );
        assert!(matches!(parse("/ask qwen3-1.7b"), Some(Err(_))));
        assert!(matches!(parse("/think maybe"), Some(Err(_))));
        assert_eq!(parse("/system"), Some(Ok(Command::System(None))));
        assert_eq!(
            parse("/system 你是助手"),
            Some(Ok(Command::System(Some("你是助手".into()))))
        );
        assert_eq!(
            parse("/set temperature 0.3"),
            Some(Ok(Command::Set(Some(("temperature".into(), "0.3".into())))))
        );
        assert!(matches!(parse("/set temperature"), Some(Err(_))));
        assert_eq!(parse("/speak"), Some(Ok(Command::Speak(Speak::Toggle))));
        assert_eq!(
            parse("/speak off"),
            Some(Ok(Command::Speak(Speak::Set(false))))
        );
        assert_eq!(
            parse("/speak Ryan"),
            Some(Ok(Command::Speak(Speak::Speaker("Ryan".into()))))
        );
        assert_eq!(parse("/speak list"), Some(Ok(Command::Speak(Speak::List))));
        assert_eq!(
            parse("/load chat.json"),
            Some(Ok(Command::Load("chat.json".into())))
        );
        assert!(matches!(parse("/load"), Some(Err(_))));
        assert_eq!(
            parse("/listen 'My Voice.m4a'"),
            Some(Ok(Command::Listen("'My Voice.m4a'".into())))
        );
        assert!(matches!(parse("/listen"), Some(Err(_))));
        assert_eq!(parse("/train"), Some(Ok(Command::Train(None))));
        assert_eq!(
            parse("/evolve status tmp/ev"),
            Some(Ok(Command::Train(Some("status tmp/ev".into()))))
        );
        assert!(matches!(parse("/bogus"), Some(Err(_))));
    }

    #[test]
    fn settings_change_and_reject_bad_values() {
        let mut options = GenerationOptions::default();
        assert!(set(&mut options, "temperature", "0.3").is_ok());
        assert_eq!(options.sampling.temperature, 0.3);
        assert!(
            set(&mut options, "decode", "512")
                .unwrap()
                .contains("512 个 token")
        );
        assert!(set(&mut options, "top-p", "1.5").is_err());
        assert!(set(&mut options, "temperature", "-1").is_err());
        assert!(set(&mut options, "top-k", "x").is_err());
        assert!(set(&mut options, "color", "red").is_err());
        assert!(settings(&GenerationOptions::default()).contains("长度 不限"));
    }
}
