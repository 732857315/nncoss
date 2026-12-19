//! `nncoss train`：命令行训练。

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nncoss_llm::{self as llm, ModelWriter, WritePrecision};
use nncoss_nn::package::{self, Package, precision_name};
use nncoss_nn::{Content, Device, DeviceKind, MODEL_ROOT, Source, match_name};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::data::{self, Example, Format};
use crate::params::{Params, Shape, TARGETS};
use crate::{Method, Sampler, TrainOptions, Trainer};

/// `--init` 默认用这个对话模型包中的分词器。
const DEFAULT_TOKENIZER: &str = "model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss";

static STOP: AtomicBool = AtomicBool::new(false);

pub const USAGE: &str = "\
用法: nncoss train --data <文件> (--model <模型> | --init <大小>) [选项]
      nncoss train dpo --model <模型> --data <偏好.jsonl> [--beta 0.1] [--device cpu|gpu] [选项]
      nncoss train distill --teacher <f32模型> --student <Q4模型> --data <文本...> --out <输出.nncoss> [选项]

在 CPU 或 GPU 上训练模型，写出对话模型的模型包 .nncoss（解码器、分词器与训练记录 train.json 在同一个
文件里；放在 model/ 下时 nncoss models 与对话中的 /model 可以直接用）。

模型:
  --model <路径或名字>   在已有的模型包或 Hugging Face 目录上训练（f32、bf16、INT8、Q4 都可以，
                         统一还原成 f32），默认 LoRA；分词器取自模型
  --init <大小>          从头训练新模型（全部参数）：tiny、small、base，Qwen3 结构，词表取自分词器
  --hidden/--layers/--heads/--kv-heads/--intermediate <数量>
                         覆盖 --init 预设对应的结构尺寸
  --tokenizer <路径>     --init 的分词器：tokenizer.json，或者用某个模型包中的分词器；
                         默认 model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss 中的
  --context <数量>       --init 时模型的最大位置数，默认 2048

数据:
  --data <文件>          .txt 纯文本（每个 token 都学）；.jsonl 对话（只学助手的回答），每行
                         {\"messages\": [...]}、{\"prompt\": …, \"response\": …} 或 {\"text\": …}
  --eval <文件>          训练前后在这份数据上算损失（格式同 --data）
  --val-split <比例>     从 --data 按比例（如 0.1）确定性切分验证集（与 --eval 二选一）
  --eval-every <数量>    每隔这些步跑一次验证，验证损失创新低时另存 <输出>-best.nncoss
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
  --device <cpu|gpu|hybrid> 计算设备（默认 cpu；gpu/hybrid 将大矩阵乘卸载到 Vulkan `nn_gemm`）

输出与断点:
  --out <路径>           默认 model/<名字>.nncoss（名字如 qwen3-0.6b-q4-lora）
  --save <f32|int8>      存储方式：int8 为全部矩阵 Q8_0（约 f32 的 28%，CPU 与 GPU 都能运行）；
                         原模型是量化的（Q4、INT8）时默认 int8，否则 f32
  --save-every <数量>    每隔这些步保存编号快照 <输出>-step<步>.nncoss（并更新断点）
  --checkpoint <目录>    保存可续训断点（权重或 LoRA、AdamW 状态、步数与采样器）
  --resume <目录>        从已有断点目录恢复训练（可配合更大的 --steps 继续）
  -h, --help             显示帮助

训练中按 Ctrl-C：做完这一步后保存（含断点）并退出。";

/// 解析后的参数。
struct Args {
    model: Option<String>,
    init: Option<String>,
    hidden: Option<usize>,
    layers: Option<usize>,
    heads: Option<usize>,
    kv_heads: Option<usize>,
    intermediate: Option<usize>,
    tokenizer: Option<PathBuf>,
    context: usize,
    data: PathBuf,
    eval: Option<PathBuf>,
    val_split: Option<f64>,
    eval_every: usize,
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
    device: DeviceKind,
    out: Option<PathBuf>,
    save: Option<WritePrecision>,
    save_every: usize,
    checkpoint: Option<PathBuf>,
    resume: Option<PathBuf>,
}

fn number<T: std::str::FromStr>(text: String, name: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("{name} 的值无效：{text}"))
}

fn parse(arguments: Vec<String>) -> Result<Option<Args>, String> {
    let mut args = Args {
        model: None,
        init: None,
        hidden: None,
        layers: None,
        heads: None,
        kv_heads: None,
        intermediate: None,
        tokenizer: None,
        context: 2048,
        data: PathBuf::new(),
        eval: None,
        val_split: None,
        eval_every: 0,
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
        device: DeviceKind::Cpu,
        out: None,
        save: None,
        save_every: 0,
        checkpoint: None,
        resume: None,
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
            "--hidden" => args.hidden = Some(number(value()?, "--hidden")?),
            "--layers" => args.layers = Some(number(value()?, "--layers")?),
            "--heads" => args.heads = Some(number(value()?, "--heads")?),
            "--kv-heads" => args.kv_heads = Some(number(value()?, "--kv-heads")?),
            "--intermediate" => args.intermediate = Some(number(value()?, "--intermediate")?),
            "--tokenizer" => args.tokenizer = Some(PathBuf::from(value()?)),
            "--context" => args.context = number(value()?, "--context")?,
            "--data" => data = Some(PathBuf::from(value()?)),
            "--eval" => args.eval = Some(PathBuf::from(value()?)),
            "--val-split" => args.val_split = Some(number(value()?, "--val-split")?),
            "--eval-every" => args.eval_every = number(value()?, "--eval-every")?,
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
            "--device" => args.device = DeviceKind::parse(&value()?)?,
            "--out" => args.out = Some(PathBuf::from(value()?)),
            "--save" => args.save = Some(package::parse_precision(&value()?)?),
            "--save-every" => args.save_every = number(value()?, "--save-every")?,
            "--checkpoint" => args.checkpoint = Some(PathBuf::from(value()?)),
            "--resume" => args.resume = Some(PathBuf::from(value()?)),
            other => return Err(format!("未知参数：{other}（--help 查看用法）")),
        }
    }
    args.data = data.ok_or("需要 --data <文件>")?;
    match (&args.model, &args.init) {
        (None, None) => return Err("需要 --model <模型> 或 --init <大小>".into()),
        (Some(_), Some(_)) => return Err("--model 与 --init 只能选一个".into()),
        _ => {}
    }
    if args.eval.is_some() && args.val_split.is_some() {
        return Err("--eval 与 --val-split 只能选一个".into());
    }
    if let Some(ratio) = args.val_split
        && !(ratio > 0.0 && ratio < 1.0)
    {
        return Err("--val-split 必须在 (0, 1) 内".into());
    }
    if let Some(init) = &args.init {
        if Shape::preset(init).is_none() {
            return Err(format!("--init 只接受 tiny、small、base，不是“{init}”"));
        }
        resolve_init_shape(&args, init)?;
    } else if args.hidden.is_some()
        || args.layers.is_some()
        || args.heads.is_some()
        || args.kv_heads.is_some()
        || args.intermediate.is_some()
    {
        return Err(
            "--hidden/--layers/--heads/--kv-heads/--intermediate 只能配合 --init 使用".into(),
        );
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

fn resolve_init_shape(args: &Args, preset: &str) -> Result<Shape, String> {
    let mut shape = Shape::preset(preset).expect("已检查");
    if let Some(hidden) = args.hidden {
        shape.hidden = hidden;
    }
    if let Some(layers) = args.layers {
        shape.layers = layers;
    }
    if let Some(heads) = args.heads {
        shape.heads = heads;
    }
    if let Some(kv_heads) = args.kv_heads {
        shape.kv_heads = kv_heads;
    } else if shape.kv_heads > shape.heads || !shape.heads.is_multiple_of(shape.kv_heads) {
        shape.kv_heads = shape.heads;
    }
    if let Some(intermediate) = args.intermediate {
        shape.intermediate = intermediate;
    } else if args.hidden.is_some() {
        shape.intermediate = shape.hidden * 3;
    }
    if shape.hidden == 0
        || shape.layers == 0
        || shape.heads == 0
        || shape.kv_heads == 0
        || shape.intermediate == 0
    {
        return Err("模型结构尺寸都必须大于 0".into());
    }
    if !shape.hidden.is_multiple_of(shape.heads) {
        return Err(format!(
            "--hidden（{}）必须是 --heads（{}）的整数倍",
            shape.hidden, shape.heads
        ));
    }
    if !shape.heads.is_multiple_of(shape.kv_heads) {
        return Err(format!(
            "--heads（{}）必须是 --kv-heads（{}）的整数倍",
            shape.heads, shape.kv_heads
        ));
    }
    shape.head_dim = shape.hidden / shape.heads;
    if !shape.head_dim.is_multiple_of(2) {
        return Err(format!(
            "单头维度 head_dim（{}）必须是偶数（RoPE 要求）",
            shape.head_dim
        ));
    }
    Ok(shape)
}

pub fn main(arguments: Vec<String>) -> ExitCode {
    match arguments.first().map(String::as_str) {
        Some("distill") => return crate::distill::main(arguments.into_iter().skip(1).collect()),
        Some("dpo") => return crate::dpo::main(arguments.into_iter().skip(1).collect()),
        _ => {}
    }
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

/// 模型包或 Hugging Face 目录：存在的路径，或 model/ 与其下一层子目录中名字相同（或唯一包含它）的对话模型包。
pub fn find_model(query: &str) -> Result<PathBuf, String> {
    if Path::new(query).exists() {
        return Ok(PathBuf::from(query));
    }
    let files = package::find(Path::new(MODEL_ROOT), llm::KIND);
    let stem = |path: &PathBuf| {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    match match_name(&files, stem, query) {
        Ok(path) => Ok(path.clone()),
        Err(many) if many.is_empty() => Err(format!(
            "没有名为“{query}”的模型（nncoss models 列出本地的模型）"
        )),
        Err(many) => Err(format!(
            "“{query}”对应多个模型：{}",
            many.into_iter().map(stem).collect::<Vec<_>>().join("、")
        )),
    }
}

/// 分词器的内容：tokenizer.json，或者模型包中的 tokenizer.json。
fn tokenizer_bytes(path: &Path) -> Result<Vec<u8>, String> {
    if path
        .extension()
        .is_some_and(|extension| extension == package::EXTENSION)
    {
        Package::open(path)?.read(llm::TOKENIZER)
    } else {
        std::fs::read(path).map_err(|error| format!("无法读取分词器 {}：{error}", path.display()))
    }
}

/// 写出对话模型包：解码器直接写进包里（不另存一份），加上分词器与训练记录。
pub(crate) fn save(
    out: &Path,
    params: &Params,
    precision: WritePrecision,
    tokenizer: &[u8],
    report: Option<&Value>,
) -> Result<(), String> {
    let decoder = Content::Stream {
        length: ModelWriter::encoded_length(&params.config, precision) as u64,
        format: precision_name(precision),
        write: Box::new(move |writer: &mut dyn std::io::Write| {
            params
                .write(precision, writer)
                .map_err(|error| error.to_string())
        }),
    };
    let extra = report
        .map(|report| {
            let text = serde_json::to_vec_pretty(report).unwrap_or_default();
            ("train.json".to_string(), Content::Bytes(text))
        })
        .into_iter()
        .collect();
    llm::assemble(decoder, Content::Bytes(tokenizer.to_vec()), extra, out).map(drop)
}

/// 与 `out` 同目录的派生快照路径（如 `foo.nncoss` → `foo-step100.nncoss` 或 `foo-best.nncoss`）。
fn sibling_output(out: &Path, tag: &str) -> PathBuf {
    let stem = out
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    let ext = out
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or(package::EXTENSION);
    out.with_file_name(format!("{stem}-{tag}.{ext}"))
}

pub(crate) fn read_source_tokenizer(source: &Source) -> Result<Vec<u8>, String> {
    match source.read(llm::TOKENIZER) {
        Ok(bytes) => Ok(bytes),
        Err(_) => {
            let loaded = nncoss_nn::tokenizer::load_tokenizer(source, None)?;
            loaded
                .to_string(false)
                .map_err(|error| format!("序列化分词器失败：{error}"))
                .map(String::into_bytes)
        }
    }
}

/// 输出位置：model/<名字>.nncoss，已存在时名字后面加 -2、-3……
fn default_output(name: &str) -> PathBuf {
    let mut candidate = name.to_string();
    let mut counter = 1;
    loop {
        let path = Path::new(MODEL_ROOT).join(format!("{candidate}.{}", package::EXTENSION));
        if !path.exists() {
            return path;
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
        nncoss_core::pool::set_threads(threads)
            .map_err(|error| format!("无法设置线程数：{error}"))?;
    }
    let started = Instant::now();
    let mut quantized = false;
    // 模型与分词器。
    let (params, tokenizer_path, tokenizer_bytes, name, base) = match (&args.model, &args.init) {
        (Some(query), _) => {
            let path = find_model(query)?;
            eprintln!("正在加载 {} …", path.display());
            let source = Source::open(&path)?;
            let model = llm::load_decoder(&source, None)?;
            let tokenizer = read_source_tokenizer(&source)?;
            quantized = model.config().quantized || model.config().int8;
            let params = Params::from_model(&model);
            drop(model);
            let stem = path
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into());
            (params, path.clone(), tokenizer, stem, Some(path))
        }
        (None, Some(preset)) => {
            let path = args
                .tokenizer
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_TOKENIZER));
            let bytes = tokenizer_bytes(&path)?;
            let loaded = Tokenizer::from_bytes(&bytes)
                .map_err(|error| format!("无法加载分词器 {}：{error}", path.display()))?;
            let vocab = loaded.get_vocab_size(true);
            let shape = resolve_init_shape(&args, preset)?;
            let config = shape.config(vocab, args.context.max(args.length + 1));
            (
                Params::init(config, args.seed),
                path,
                bytes,
                format!("nncoss-{preset}"),
                None,
            )
        }
        _ => unreachable!("已检查"),
    };
    let tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)
        .map_err(|error| format!("无法加载分词器 {}：{error}", tokenizer_path.display()))?;
    let vocabulary = tokenizer.get_vocab_size(true);
    if vocabulary > params.config.vocab_size {
        return Err(format!(
            "分词器 {} 有 {vocabulary} 个词，模型只有 {} 个，两者不配套",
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
    let loaded = data::load(&args.data, &tokenizer, length, format)?;
    let (examples, evaluation) = match (&args.eval, args.val_split) {
        (Some(path), None) => (
            loaded,
            Some(data::load(path, &tokenizer, length, Format::of(path))?),
        ),
        (None, Some(ratio)) => {
            let (train, val) = data::split(loaded, ratio, args.seed)?;
            (train, Some(val))
        }
        (None, None) => (loaded, None),
        (Some(_), Some(_)) => unreachable!("已检查"),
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
    let device = Device::open(args.device)?;
    let total = params.count();
    let mut trainer = Trainer::new(params, options, length + 1).with_device(device);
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
        nncoss_core::pool::threads()
    );
    let mut sampler = Sampler::new(examples.len(), args.seed);
    let mut history: Vec<Value> = Vec::new();
    let mut eval_history: Vec<Value> = Vec::new();
    let mut best_eval: Option<f64> = None;
    let checkpoint_dir = args.checkpoint.clone().or_else(|| args.resume.clone());
    if let Some(resume_dir) = &args.resume {
        let (restored_sampler, extra) = trainer.load_checkpoint(resume_dir)?;
        if restored_sampler.len() != examples.len() {
            return Err(format!(
                "断点的样本数（{}）与当前训练数据（{}）不一致",
                restored_sampler.len(),
                examples.len()
            ));
        }
        sampler = restored_sampler;
        if let Some(items) = extra["history"].as_array() {
            history = items.clone();
        }
        if let Some(items) = extra["eval_history"].as_array() {
            eval_history = items.clone();
        }
        best_eval = extra["best_eval"].as_f64();
        eprintln!(
            "已从断点 {} 恢复：已完成 {} / {steps} 步（第 {} 轮）",
            resume_dir.display(),
            trainer.steps_done(),
            sampler.epoch
        );
    }
    let before = if trainer.steps_done() == 0 {
        evaluation.as_ref().map(|evaluation| {
            let loss = trainer.evaluate(evaluation);
            eprintln!(
                "训练前：验证损失 {:.4}（困惑度 {:.2}，准确率 {:.1}%）",
                loss.mean(),
                loss.mean().exp(),
                loss.accuracy() * 100.0
            );
            best_eval = Some(loss.mean());
            loss
        })
    } else {
        None
    };

    let _ = ctrlc::set_handler(|| {
        if STOP.swap(true, Ordering::SeqCst) {
            eprintln!("\n再次 Ctrl-C：不保存，直接退出。");
            std::process::exit(130);
        }
        eprintln!("\n收到 Ctrl-C：做完这一步后保存并退出（再按一次直接退出）。");
    });
    let training = Instant::now();
    let mut stopped = false;
    let start_step = trainer.steps_done();
    let mut done_this_run = 0usize;
    for _ in start_step..steps {
        let chosen: Vec<&Example> = sampler
            .take(args.batch)
            .into_iter()
            .map(|index| &examples[index])
            .collect();
        let report = trainer.train_step(&chosen);
        done_this_run += 1;
        let elapsed = training.elapsed().as_secs_f64();
        let remaining = elapsed / done_this_run as f64 * steps.saturating_sub(report.step) as f64;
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
        if args.eval_every > 0
            && report.step.is_multiple_of(args.eval_every)
            && report.step < steps
            && let Some(eval_data) = &evaluation
        {
            let loss = trainer.evaluate(eval_data);
            let mean = loss.mean();
            let ppl = mean.exp();
            let improved = best_eval.is_none_or(|best| mean < best);
            eprintln!(
                "验证（第 {} 步）：损失 {:.4} · 困惑度 {:.2} · 准确率 {:.1}%{}",
                report.step,
                mean,
                ppl,
                loss.accuracy() * 100.0,
                if improved { "（新低）" } else { "" }
            );
            eval_history.push(json!({
                "step": report.step,
                "loss": mean,
                "perplexity": ppl,
                "accuracy": loss.accuracy(),
            }));
            if improved {
                best_eval = Some(mean);
                let best_path = sibling_output(&out, "best");
                save(
                    &best_path,
                    &trainer.merged(),
                    precision,
                    &tokenizer_bytes,
                    None,
                )?;
                eprintln!("已更新最佳模型 {}", best_path.display());
            }
        }
        if args.save_every > 0 && report.step.is_multiple_of(args.save_every) && report.step < steps
        {
            let snapshot_path = sibling_output(&out, &format!("step{}", report.step));
            save(
                &snapshot_path,
                &trainer.merged(),
                precision,
                &tokenizer_bytes,
                None,
            )?;
            eprintln!(
                "已保存快照 {}（第 {} 步）",
                snapshot_path.display(),
                report.step
            );
            if let Some(dir) = &checkpoint_dir {
                let extra = json!({
                    "history": history,
                    "eval_history": eval_history,
                    "best_eval": best_eval,
                });
                trainer.save_checkpoint(dir, &sampler, &extra)?;
                eprintln!("已保存断点 {}", dir.display());
            }
        }
        if STOP.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
    }
    let after = evaluation.as_ref().map(|evaluation| {
        let loss = trainer.evaluate(evaluation);
        let mean = loss.mean();
        let ppl = mean.exp();
        eprintln!(
            "训练后：验证损失 {:.4}（困惑度 {:.2}，准确率 {:.1}%）",
            mean,
            ppl,
            loss.accuracy() * 100.0
        );
        eval_history.push(json!({
            "step": trainer.steps_done(),
            "loss": mean,
            "perplexity": ppl,
            "accuracy": loss.accuracy(),
        }));
        if best_eval.is_none_or(|best| mean < best) {
            best_eval = Some(mean);
        }
        loss
    });
    if let Some(dir) = &checkpoint_dir {
        let extra = json!({
            "history": history,
            "eval_history": eval_history,
            "best_eval": best_eval,
        });
        trainer.save_checkpoint(dir, &sampler, &extra)?;
        eprintln!("已保存断点 {}", dir.display());
    }
    let steps_done = trainer.steps_done();
    let merged = trainer.into_merged();
    let report = json!({
        "base": base.as_ref().map(|path| path.display().to_string()),
        "init": args.init,
        "tokenizer": tokenizer_path.display().to_string(),
        "data": args.data.display().to_string(),
        "eval": args.eval.as_ref().map(|path| path.display().to_string()),
        "val_split": args.val_split,
        "method": match method {
            Method::Full => json!({"kind": "full"}),
            Method::Lora { rank, alpha, targets } => json!({
                "kind": "lora",
                "rank": rank,
                "alpha": alpha,
                "targets": TARGETS.iter().zip(targets).filter(|(_, on)| *on).map(|(name, _)| *name).collect::<Vec<_>>(),
            }),
        },
        "save": precision_name(precision),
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
        "best_eval": best_eval,
        "eval_history": eval_history,
        "history": history,
    });
    save(&out, &merged, precision, &tokenizer_bytes, Some(&report))?;
    eprintln!(
        "完成：{steps_done} 步，用时 {}；模型已保存到 {}（{}）",
        duration(started.elapsed().as_secs_f64()),
        out.display(),
        match precision {
            WritePrecision::F32 => "f32",
            WritePrecision::Int8 => "INT8",
            WritePrecision::Q4 => "Q4",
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
            &[
                "--model",
                "m",
                "--data",
                "d",
                "--eval",
                "e",
                "--val-split",
                "0.1",
            ],
            &["--model", "m", "--data", "d", "--val-split", "1.0"],
            &["--model", "m", "--data", "d", "--hidden", "128"],
            &[
                "--init", "tiny", "--data", "d", "--hidden", "130", "--heads", "4",
            ],
            &["--model", "m", "--data", "d", "--bogus"],
        ] {
            assert!(parse(args(bad)).is_err(), "{bad:?}");
        }
        let custom = parse(args(&[
            "--init",
            "tiny",
            "--data",
            "d.txt",
            "--hidden",
            "128",
            "--layers",
            "2",
            "--heads",
            "4",
            "--kv-heads",
            "2",
            "--val-split",
            "0.2",
            "--eval-every",
            "5",
            "--checkpoint",
            "tmp/ckpt",
        ]))
        .unwrap()
        .unwrap();
        let shape = resolve_init_shape(&custom, "tiny").unwrap();
        assert_eq!(
            (
                shape.hidden,
                shape.layers,
                shape.heads,
                shape.kv_heads,
                shape.head_dim
            ),
            (128, 2, 4, 2, 32)
        );
        assert_eq!(custom.val_split, Some(0.2));
        assert_eq!(custom.eval_every, 5);
    }
}
