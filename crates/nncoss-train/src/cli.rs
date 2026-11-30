//! `nncoss train`：命令行训练。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nncoss_llm::export::WritePrecision;
use nncoss_llm::{Model, ModelLoader};
use serde_json::json;
use tokenizers::Tokenizer;

use crate::data::{self, Example, Format};
use crate::params::{Params, Shape, TARGETS};
use crate::{Method, Sampler, TrainOptions, Trainer};

const MODEL_ROOT: &str = "model";
const DEFAULT_TOKENIZER: &str = "model/Qwen3-0.6B/tokenizer.json";

static STOP: AtomicBool = AtomicBool::new(false);

pub const USAGE: &str = "\
用法: nncoss train --data <文件> (--model <模型> | --init <大小>) [选项]

在 CPU 上训练模型，写出 f32 的 .nncossllm（放在 model/ 下时 nncoss models 与对话中的 /model 可以直接用）。

模型:
  --model <路径或名字>   在已有模型上训练（f32、bf16、INT8、Q4 都可以，统一还原成 f32），默认 LoRA
  --init <大小>          从头训练新模型（全部参数）：tiny、small、base，Qwen3 结构，词表取自分词器
  --tokenizer <路径>     默认模型同目录的 tokenizer.json，否则 model/Qwen3-0.6B/tokenizer.json
  --context <数量>       --init 时模型的最大位置数，默认 2048

数据:
  --data <文件>          .txt 纯文本（每个 token 都学）；.jsonl 对话（只学助手的回答），每行
                         {\"messages\": [...]}、{\"prompt\": …, \"response\": …} 或 {\"text\": …}
  --eval <文件>          训练前后在这份数据上算损失（格式同 --data）
  --length <数量>        每条样本最多的 token 数，默认 512

训练:
  --method <lora|full>   LoRA（冻结原模型，只训练低秩适配器）或全部参数；--model 默认 lora
  --rank <数量>          LoRA 的秩，默认 8         --alpha <值>   默认 2 × rank
  --targets <列表>       LoRA 加在哪些投影上，默认 q,k,v,o,gate,up,down
  --steps <数量>         训练步数；默认按 --epochs 计算    --epochs <数量>  默认 1
  --batch <数量>         每步的样本数，默认 8
  --rows <数量>          一次前向最多的行（token）数，默认 1024；内存不够时调小
  --lr <值>              学习率峰值：LoRA 默认 2e-4，全参数微调 2e-5，从头训练 1e-3
  --warmup <数量>        升温的步数，默认总步数的 5%
  --weight-decay <值>    默认 LoRA 0，其余 0.1          --clip <值>    梯度范数上限，默认 1
  --seed <值>            默认 42                       --threads <数量>  默认全部核心

输出:
  --out <路径>           默认 model/<名字>/<名字>.nncossllm（名字如 qwen3-0.6b-q4-lora），旁边放分词器与 train.json
  --save <f32|int8>      存储方式：int8 为全部矩阵 Q8_0（约 f32 的 28%，CPU 与 GPU 都能运行）；
                         原模型是量化的（Q4、INT8）时默认 int8，否则 f32
  --save-every <数量>    每隔这些步保存一次
  -h, --help             显示帮助

训练中按 Ctrl-C：做完这一步后保存并退出。";

/// 解析后的参数。
struct Args {
    model: Option<String>,
    init: Option<String>,
    tokenizer: Option<PathBuf>,
    context: usize,
    data: PathBuf,
    eval: Option<PathBuf>,
    length: usize,
    method: Option<String>,
    rank: usize,
    alpha: Option<f32>,
    targets: [bool; 7],
    steps: Option<usize>,
    epochs: f64,
    batch: usize,
    rows: usize,
    learning_rate: Option<f32>,
    warmup: Option<usize>,
    weight_decay: Option<f32>,
    clip: f64,
    seed: u64,
    threads: Option<usize>,
    out: Option<PathBuf>,
    save: Option<WritePrecision>,
    save_every: usize,
}

fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut args = Args {
        model: None,
        init: None,
        tokenizer: None,
        context: 2048,
        data: PathBuf::new(),
        eval: None,
        length: 512,
        method: None,
        rank: 8,
        alpha: None,
        targets: [true; 7],
        steps: None,
        epochs: 1.0,
        batch: 8,
        rows: 1024,
        learning_rate: None,
        warmup: None,
        weight_decay: None,
        clip: 1.0,
        seed: 42,
        threads: None,
        out: None,
        save: None,
        save_every: 0,
    };
    let mut data = None;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let mut value = || {
            arguments
                .next()
                .ok_or_else(|| format!("{argument} 缺少参数值"))
        };
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => args.model = Some(value()?),
            "--init" => args.init = Some(value()?),
            "--tokenizer" => args.tokenizer = Some(PathBuf::from(value()?)),
            "--context" => args.context = number(value()?, "--context")?,
            "--data" => data = Some(PathBuf::from(value()?)),
            "--eval" => args.eval = Some(PathBuf::from(value()?)),
            "--length" => args.length = number(value()?, "--length")?,
            "--method" => args.method = Some(value()?),
            "--rank" => args.rank = number(value()?, "--rank")?,
            "--alpha" => args.alpha = Some(number(value()?, "--alpha")?),
            "--targets" => {
                let list = value()?;
                let mut targets = [false; 7];
                for name in list
                    .split(',')
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                {
                    let index = TARGETS
                        .iter()
                        .position(|target| *target == name)
                        .ok_or_else(|| {
                            format!("--targets 中的“{name}”不是投影；可选 {}", TARGETS.join(","))
                        })?;
                    targets[index] = true;
                }
                args.targets = targets;
            }
            "--steps" => args.steps = Some(number(value()?, "--steps")?),
            "--epochs" => args.epochs = number(value()?, "--epochs")?,
            "--batch" => args.batch = number(value()?, "--batch")?,
            "--rows" => args.rows = number(value()?, "--rows")?,
            "--lr" => args.learning_rate = Some(number(value()?, "--lr")?),
            "--warmup" => args.warmup = Some(number(value()?, "--warmup")?),
            "--weight-decay" => args.weight_decay = Some(number(value()?, "--weight-decay")?),
            "--clip" => args.clip = number(value()?, "--clip")?,
            "--seed" => args.seed = number(value()?, "--seed")?,
            "--threads" => args.threads = Some(number(value()?, "--threads")?),
            "--out" => args.out = Some(PathBuf::from(value()?)),
            "--save" => {
                args.save = Some(match value()?.as_str() {
                    "f32" => WritePrecision::F32,
                    "int8" => WritePrecision::Int8,
                    other => return Err(format!("--save 只接受 f32 或 int8，不是“{other}”")),
                })
            }
            "--save-every" => args.save_every = number(value()?, "--save-every")?,
            other => return Err(format!("未知参数：{other}（--help 查看用法）")),
        }
    }
    args.data = data.ok_or("需要 --data <文件>")?;
    match (&args.model, &args.init) {
        (None, None) => return Err("需要 --model <模型> 或 --init <大小>".into()),
        (Some(_), Some(_)) => return Err("--model 与 --init 只能选一个".into()),
        _ => {}
    }
    if let Some(init) = &args.init {
        if Shape::preset(init).is_none() {
            return Err(format!("--init 只接受 tiny、small、base，不是“{init}”"));
        }
    }
    if args.length < 2 || args.batch == 0 || args.rows < 2 || args.rank == 0 {
        return Err("--length、--rows 至少为 2，--batch、--rank 至少为 1".into());
    }
    if !args.targets.contains(&true) {
        return Err("--targets 至少要有一个投影".into());
    }
    if args.threads == Some(0) || args.epochs.is_nan() || args.epochs <= 0.0 {
        return Err("--threads 与 --epochs 必须大于 0".into());
    }
    Ok(Some(args))
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    let args = match parse(arguments) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("nncoss train：{error}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nncoss train：{error}");
            ExitCode::FAILURE
        }
    }
}

/// 模型文件：存在的路径，或 model/ 与其下一层子目录中名字相同（或唯一包含它）的 .nncossllm。
pub fn find_model(query: &str) -> Result<PathBuf, String> {
    if Path::new(query).is_file() {
        return Ok(PathBuf::from(query));
    }
    let mut files = Vec::new();
    let mut directories = vec![PathBuf::from(MODEL_ROOT)];
    if let Ok(entries) = std::fs::read_dir(MODEL_ROOT) {
        directories.extend(
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir()),
        );
    }
    for directory in directories {
        for entry in std::fs::read_dir(&directory)
            .into_iter()
            .flatten()
            .flatten()
        {
            let path = entry.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "nncossllm")
            {
                files.push(path);
            }
        }
    }
    let stem = |path: &PathBuf| {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    };
    let lower = query.to_lowercase();
    if let Some(exact) = files.iter().find(|path| stem(path) == lower) {
        return Ok(exact.clone());
    }
    let matches: Vec<&PathBuf> = files
        .iter()
        .filter(|path| stem(path).contains(&lower))
        .collect();
    match matches.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(format!(
            "没有名为“{query}”的模型（nncoss models 列出本地的模型）"
        )),
        many => Err(format!(
            "“{query}”对应多个模型：{}",
            many.iter()
                .map(|path| stem(path))
                .collect::<Vec<_>>()
                .join("、")
        )),
    }
}

/// 分词器：模型同目录的 tokenizer.json；同级目录中名字是本目录名开头的那个（取最长的）；
/// 都没有时用 model/Qwen3-0.6B/tokenizer.json（与 nncoss-chat 的规则相同）。
pub fn default_tokenizer(model: &Path) -> PathBuf {
    let beside = model.with_file_name("tokenizer.json");
    if beside.is_file() {
        return beside;
    }
    let directory = model.parent();
    let name = directory
        .and_then(Path::file_name)
        .map(|name| name.to_string_lossy().into_owned());
    let siblings = directory
        .and_then(Path::parent)
        .and_then(|root| std::fs::read_dir(root).ok());
    if let (Some(name), Some(siblings)) = (name, siblings) {
        let best = siblings
            .flatten()
            .filter_map(|entry| {
                let sibling = entry.file_name().to_string_lossy().into_owned();
                let tokenizer = entry.path().join("tokenizer.json");
                (sibling != name && name.starts_with(&sibling) && tokenizer.is_file())
                    .then_some((sibling.len(), tokenizer))
            })
            .max_by_key(|(length, _)| *length);
        if let Some((_, tokenizer)) = best {
            return tokenizer;
        }
    }
    PathBuf::from(DEFAULT_TOKENIZER)
}

/// 分块读入模型（不另占一份整个文件大小的内存）。
fn load_model(path: &Path) -> Result<Model, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("无法打开 {}：{error}", path.display()))?;
    let total = file
        .metadata()
        .map_err(|error| format!("无法读取 {}：{error}", path.display()))?
        .len() as usize;
    let mut loader = ModelLoader::new(total);
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
        if read == 0 {
            break;
        }
        loader
            .write(&buffer[..read])
            .map_err(|error| error.to_string())?;
    }
    loader.finish().map_err(|error| error.to_string())
}

/// 输出位置：model/<名字>/<名字>.nncossllm，已存在时名字后面加 -2、-3……
fn default_output(name: &str) -> PathBuf {
    let mut candidate = name.to_string();
    let mut counter = 1;
    loop {
        let directory = Path::new(MODEL_ROOT).join(&candidate);
        if !directory.exists() {
            return directory.join(format!("{candidate}.nncossllm"));
        }
        counter += 1;
        candidate = format!("{name}-{counter}");
    }
}

fn duration(seconds: f64) -> String {
    let seconds = seconds.max(0.0).round() as u64;
    if seconds >= 3600 {
        format!("{} 小时 {} 分", seconds / 3600, seconds % 3600 / 60)
    } else if seconds >= 60 {
        format!("{} 分 {} 秒", seconds / 60, seconds % 60)
    } else {
        format!("{seconds} 秒")
    }
}

fn megabytes(bytes: f64) -> String {
    if bytes >= (1u64 << 30) as f64 {
        format!("{:.1} GB", bytes / (1u64 << 30) as f64)
    } else {
        format!("{:.0} MB", bytes / (1u64 << 20) as f64)
    }
}

fn run(args: Args) -> Result<(), String> {
    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|error| format!("无法设置线程数：{error}"))?;
    }
    let started = Instant::now();
    let mut quantized = false;
    // 模型与分词器。
    let (params, tokenizer_path, name, base) = match (&args.model, &args.init) {
        (Some(query), _) => {
            let path = find_model(query)?;
            let tokenizer = args
                .tokenizer
                .clone()
                .unwrap_or_else(|| default_tokenizer(&path));
            eprintln!("正在加载 {} …", path.display());
            let model = load_model(&path)?;
            quantized = model.config().quantized || model.config().int8;
            let params = Params::from_model(&model);
            drop(model);
            let stem = path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into());
            (params, tokenizer, stem, Some(path))
        }
        (None, Some(preset)) => {
            let tokenizer = args
                .tokenizer
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_TOKENIZER));
            let loaded = Tokenizer::from_file(&tokenizer)
                .map_err(|error| format!("无法加载分词器 {}：{error}", tokenizer.display()))?;
            let vocab = loaded.get_vocab_size(true);
            let shape = Shape::preset(preset).expect("已检查");
            let config = shape.config(vocab, args.context.max(args.length + 1));
            (
                Params::init(config, args.seed),
                tokenizer,
                format!("nncoss-{preset}"),
                None,
            )
        }
        _ => unreachable!("已检查"),
    };
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| format!("无法加载分词器 {}：{error}", tokenizer_path.display()))?;
    let vocabulary = tokenizer.get_vocab_size(true);
    if vocabulary > params.config.vocab_size {
        return Err(format!(
            "分词器 {} 有 {vocabulary} 个词，模型只有 {} 个；请用 --tokenizer 指定配套的分词器",
            tokenizer_path.display(),
            params.config.vocab_size
        ));
    }
    let method = match args.method.as_deref() {
        Some("full") => Method::Full,
        Some("lora") => Method::Lora {
            rank: args.rank,
            alpha: args.alpha.unwrap_or(2.0 * args.rank as f32),
            targets: args.targets,
        },
        None if base.is_none() => Method::Full,
        None => Method::Lora {
            rank: args.rank,
            alpha: args.alpha.unwrap_or(2.0 * args.rank as f32),
            targets: args.targets,
        },
        Some(other) => return Err(format!("--method 只接受 lora 或 full，不是“{other}”")),
    };
    let suffix = match (method, base.is_some()) {
        (Method::Lora { .. }, _) => "lora",
        (Method::Full, true) => "full",
        (Method::Full, false) => "",
    };
    let name = if suffix.is_empty() {
        name
    } else {
        format!("{name}-{suffix}")
    };
    let out = args.out.clone().unwrap_or_else(|| default_output(&name));
    let precision = args.save.unwrap_or(if quantized {
        WritePrecision::Int8
    } else {
        WritePrecision::F32
    });

    // 数据。
    let length = args
        .length
        .min(params.config.max_context.saturating_sub(1))
        .max(1);
    let format = Format::of(&args.data);
    let examples = data::load(&args.data, &tokenizer, length, format)?;
    let evaluation = match &args.eval {
        Some(path) => Some(data::load(path, &tokenizer, length, Format::of(path))?),
        None => None,
    };
    let trained_tokens: usize = examples.iter().map(Example::trained).sum();
    let steps = args.steps.unwrap_or_else(|| {
        ((examples.len() as f64 * args.epochs) / args.batch as f64)
            .ceil()
            .max(1.0) as usize
    });
    let (learning_rate, weight_decay) = match (method, base.is_some()) {
        (Method::Lora { .. }, _) => (2e-4, 0.0),
        (Method::Full, true) => (2e-5, 0.1),
        (Method::Full, false) => (1e-3, 0.1),
    };
    let options = TrainOptions {
        method,
        batch: args.batch,
        rows: args.rows,
        learning_rate: args.learning_rate.unwrap_or(learning_rate),
        warmup: args.warmup.unwrap_or((steps / 20).max(1)),
        steps,
        adam: crate::AdamConfig {
            weight_decay: args.weight_decay.unwrap_or(weight_decay),
            ..crate::AdamConfig::default()
        },
        clip: args.clip,
        seed: args.seed,
    };
    let total = params.count();
    let mut trainer = Trainer::new(params, options, length + 1);
    let trainable = trainer.trainable();
    // 粗略的内存：f32 权重，加上训练参数的梯度与两份 Adam 状态。
    let memory = (total as f64 + 3.0 * trainable as f64) * 4.0;
    eprintln!(
        "模型 {name}：{:.1}M 个参数，训练 {:.2}M 个（{}）；权重、梯度与优化器约 {}",
        total as f64 / 1e6,
        trainable as f64 / 1e6,
        match method {
            Method::Full => "全部参数".to_string(),
            Method::Lora {
                rank,
                alpha,
                targets,
            } => format!(
                "LoRA 秩 {rank}、alpha {alpha}，加在 {}",
                TARGETS
                    .iter()
                    .zip(targets)
                    .filter(|(_, on)| *on)
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        },
        megabytes(memory)
    );
    eprintln!(
        "数据 {}：{} 条样本，学 {} 个 token（{}）；{steps} 步，每步 {} 条，学习率 {:e}，{} 个线程",
        args.data.display(),
        examples.len(),
        trained_tokens,
        match format {
            Format::Text => "纯文本",
            Format::Chat => "对话，只学助手的回答",
        },
        args.batch,
        options.learning_rate,
        rayon::current_num_threads()
    );
    let before = evaluation.as_ref().map(|evaluation| {
        let loss = trainer.evaluate(evaluation);
        eprintln!(
            "训练前：验证损失 {:.4}（困惑度 {:.2}，准确率 {:.1}%）",
            loss.mean(),
            loss.mean().exp(),
            loss.accuracy() * 100.0
        );
        loss
    });

    let _ = ctrlc::set_handler(|| {
        if STOP.swap(true, Ordering::SeqCst) {
            eprintln!("\n再次 Ctrl-C：不保存，直接退出。");
            std::process::exit(130);
        }
        eprintln!("\n收到 Ctrl-C：做完这一步后保存并退出（再按一次直接退出）。");
    });
    let mut sampler = Sampler::new(examples.len(), args.seed);
    let mut history = Vec::new();
    let training = Instant::now();
    let mut stopped = false;
    for step in 0..steps {
        let chosen: Vec<&Example> = sampler
            .take(args.batch)
            .into_iter()
            .map(|index| &examples[index])
            .collect();
        let report = trainer.train_step(&chosen);
        let elapsed = training.elapsed().as_secs_f64();
        let remaining = elapsed / (step + 1) as f64 * (steps - step - 1) as f64;
        eprintln!(
            "步 {}/{steps} · 损失 {:.4} · 准确率 {:.1}% · 梯度 {:.3} · 学习率 {:.2e} · {:.0} token/s · 剩余约 {}",
            report.step,
            report.loss.mean(),
            report.loss.accuracy() * 100.0,
            report.gradient_norm,
            report.learning_rate,
            report.tokens as f64 / report.seconds.max(1e-9),
            duration(remaining)
        );
        history.push(json!({
            "step": report.step,
            "loss": report.loss.mean(),
            "accuracy": report.loss.accuracy(),
            "gradient_norm": report.gradient_norm,
            "learning_rate": report.learning_rate,
            "tokens": report.tokens,
            "seconds": report.seconds,
        }));
        if args.save_every > 0 && report.step % args.save_every == 0 && report.step < steps {
            trainer.merged().save(&out, precision)?;
            eprintln!("已保存到 {}（第 {} 步）", out.display(), report.step);
        }
        if STOP.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
    }
    let after = evaluation.as_ref().map(|evaluation| {
        let loss = trainer.evaluate(evaluation);
        eprintln!(
            "训练后：验证损失 {:.4}（困惑度 {:.2}，准确率 {:.1}%）",
            loss.mean(),
            loss.mean().exp(),
            loss.accuracy() * 100.0
        );
        loss
    });
    let steps_done = trainer.steps_done();
    let merged = trainer.into_merged();
    merged.save(&out, precision)?;
    if let Some(directory) = out.parent() {
        let tokenizer_copy = directory.join("tokenizer.json");
        if !tokenizer_copy.exists() {
            std::fs::copy(&tokenizer_path, &tokenizer_copy).map_err(|error| {
                format!("无法复制分词器到 {}：{error}", tokenizer_copy.display())
            })?;
        }
        let report = json!({
            "base": base.as_ref().map(|path| path.display().to_string()),
            "init": args.init,
            "tokenizer": tokenizer_path.display().to_string(),
            "data": args.data.display().to_string(),
            "eval": args.eval.as_ref().map(|path| path.display().to_string()),
            "method": match method {
                Method::Full => json!({"kind": "full"}),
                Method::Lora { rank, alpha, targets } => json!({
                    "kind": "lora",
                    "rank": rank,
                    "alpha": alpha,
                    "targets": TARGETS.iter().zip(targets).filter(|(_, on)| *on).map(|(name, _)| *name).collect::<Vec<_>>(),
                }),
            },
            "save": match precision {
                WritePrecision::F32 => "f32",
                WritePrecision::Int8 => "int8",
            },
            "steps": steps_done,
            "stopped_early": stopped,
            "batch": args.batch,
            "length": length,
            "learning_rate": options.learning_rate,
            "warmup": options.warmup,
            "weight_decay": options.adam.weight_decay,
            "seed": args.seed,
            "eval_before": before.map(|loss| loss.mean()),
            "eval_after": after.map(|loss| loss.mean()),
            "history": history,
        });
        let report_path = directory.join("train.json");
        std::fs::write(
            &report_path,
            serde_json::to_string_pretty(&report).unwrap_or_default(),
        )
        .map_err(|error| format!("无法写入 {}：{error}", report_path.display()))?;
    }
    eprintln!(
        "完成：{steps_done} 步，用时 {}；模型已保存到 {}（{}）",
        duration(started.elapsed().as_secs_f64()),
        out.display(),
        match precision {
            WritePrecision::F32 => "f32",
            WritePrecision::Int8 => "INT8",
        }
    );
    println!("{}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn arguments_are_checked() {
        let parsed = parse(args(&[
            "--model",
            "m",
            "--data",
            "d.jsonl",
            "--targets",
            "q,v",
            "--rank",
            "4",
            "--steps",
            "3",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.targets,
            [true, false, true, false, false, false, false]
        );
        assert_eq!((parsed.rank, parsed.steps), (4, Some(3)));
        assert!(parse(args(&["--help"])).unwrap().is_none());
        for bad in [
            &["--data", "d"][..],
            &["--model", "m"],
            &["--model", "m", "--init", "tiny", "--data", "d"],
            &["--init", "huge", "--data", "d"],
            &["--model", "m", "--data", "d", "--targets", "x"],
            &["--model", "m", "--data", "d", "--batch", "0"],
            &["--model", "m", "--data", "d", "--bogus"],
        ] {
            assert!(parse(args(bad)).is_err(), "{bad:?}");
        }
    }
}
