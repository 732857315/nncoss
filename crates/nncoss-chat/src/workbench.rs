//! 工作台：列出本地的模型（只读文件头，不加载权重），按需加载并缓存引擎，供各个界面切换模型。

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nncoss_llm::{Config, HEADER_BYTES, read_header};

use crate::{Device, Engine, EngineOptions, default_tokenizer};

/// 默认的模型目录（相对于当前目录）。
pub const MODEL_ROOT: &str = "model";
/// CPU 上同时缓存的引擎个数（正被对话使用的不计）。GPU 上的模型加载后一直留在显存中。
const CACHED: usize = 2;

/// 一个本地的模型文件。
#[derive(Clone, Debug)]
pub struct ModelInfo {
    /// 文件名去掉扩展名；重名时前面加上所在目录。
    pub name: String,
    pub path: PathBuf,
    pub config: Config,
    pub bytes: u64,
    pub tokenizer: PathBuf,
}

impl ModelInfo {
    /// 权重格式，例如“Q4”“INT8（块 64）”“f32”。
    pub fn format(&self) -> &'static str {
        let config = &self.config;
        if config.quantized {
            "Q4"
        } else if config.int8 && config.int8_block == 32 {
            "INT8（块 32）"
        } else if config.int8 {
            "INT8（块 64）"
        } else {
            "f32"
        }
    }

    /// 参数量（个）：各层的投影矩阵与嵌入（共享时只算一份）。
    pub fn parameters(&self) -> u64 {
        let config = &self.config;
        let (hidden, inner) = (config.hidden_size as u64, config.intermediate_size as u64);
        let (q_dim, kv_dim) = (config.q_dim() as u64, config.kv_dim() as u64);
        let layer = hidden * (q_dim + 2 * kv_dim) + q_dim * hidden + 3 * hidden * inner;
        let embedding = config.vocab_size as u64 * hidden;
        let tables = if config.tied_embeddings { 1 } else { 2 };
        layer * config.layer_count as u64 + embedding * tables
    }

    /// 配置在 GPU 的支持范围内（INT8、Q4 与 f32 模型，尺寸上限见 docs/gpu.md）。
    pub fn runs_on_gpu(&self) -> bool {
        nncoss_gpu::supports(&self.config).is_ok()
    }

    /// 一行说明，例如“Q4 · 0.6B 参数 · 304 MB · CPU”。
    pub fn summary(&self) -> String {
        let parameters = self.parameters() as f64 / 1e9;
        let size = if self.bytes >= 1 << 30 {
            format!("{:.1} GB", self.bytes as f64 / (1u64 << 30) as f64)
        } else {
            format!("{} MB", self.bytes >> 20)
        };
        let devices = if self.runs_on_gpu() {
            "CPU／GPU"
        } else {
            "CPU"
        };
        format!(
            "{} · {parameters:.1}B 参数 · {size} · {devices}",
            self.format()
        )
    }
}

/// 读一个模型文件的头部；不是模型文件时返回 None。
pub fn inspect(path: &Path) -> Option<ModelInfo> {
    let mut header = vec![0u8; HEADER_BYTES];
    let mut file = File::open(path).ok()?;
    file.read_exact(&mut header).ok()?;
    let config = read_header(&header).ok()?;
    let bytes = file.metadata().ok()?.len();
    let name = path.file_stem()?.to_string_lossy().into_owned();
    Some(ModelInfo {
        name,
        path: path.to_path_buf(),
        config,
        bytes,
        tokenizer: default_tokenizer(path),
    })
}

/// 列出 `root` 与其下一层子目录中的 `.nncossllm` 文件，按名字排序。
pub fn scan(root: &Path) -> Vec<ModelInfo> {
    let mut files = Vec::new();
    let mut directories = vec![root.to_path_buf()];
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                directories.push(entry.path());
            }
        }
    }
    for directory in directories {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "nncossllm")
            {
                files.push(path);
            }
        }
    }
    let mut models: Vec<ModelInfo> = files.iter().filter_map(|path| inspect(path)).collect();
    // 重名的加上目录名区分。
    let names: Vec<String> = models.iter().map(|model| model.name.clone()).collect();
    for model in &mut models {
        if names.iter().filter(|name| **name == model.name).count() > 1 {
            if let Some(parent) = model.path.parent().and_then(Path::file_name) {
                model.name = format!("{}/{}", parent.to_string_lossy(), model.name);
            }
        }
    }
    models.sort_by(|left, right| left.name.cmp(&right.name));
    models
}

/// 模型列表与已加载的引擎。
pub struct Workbench {
    root: PathBuf,
    models: Vec<ModelInfo>,
    template: EngineOptions,
    /// (文件, 设备, 引擎)，最近用的在后面。
    engines: Vec<(PathBuf, Device, Arc<Engine>)>,
}

impl Workbench {
    /// `template` 提供设备、GPU 上下文与读取块大小；其中的分词器只用于它指定的模型。
    pub fn new(root: impl Into<PathBuf>, template: EngineOptions) -> Self {
        let root = root.into();
        let models = scan(&root);
        Self {
            root,
            models,
            template,
            engines: Vec::new(),
        }
    }

    pub fn models(&self) -> &[ModelInfo] {
        &self.models
    }

    pub fn device(&self) -> Device {
        self.template.device
    }

    pub fn rescan(&mut self) {
        self.models = scan(&self.root);
    }

    /// 按名字、路径或唯一的部分名字（不分大小写）找模型文件。
    pub fn find(&self, query: &str) -> Result<PathBuf, String> {
        let query = query.trim();
        if Path::new(query).is_file() {
            return Ok(PathBuf::from(query));
        }
        if let Some(model) = self.models.iter().find(|model| model.name == query) {
            return Ok(model.path.clone());
        }
        let lower = query.to_lowercase();
        let matches: Vec<&ModelInfo> = self
            .models
            .iter()
            .filter(|model| model.name.to_lowercase().contains(&lower))
            .collect();
        match matches.as_slice() {
            [model] => Ok(model.path.clone()),
            [] => Err(format!("没有名为“{query}”的模型；/models 查看本地的模型")),
            many => Err(format!(
                "“{query}”对应多个模型：{}",
                many.iter()
                    .map(|model| model.name.as_str())
                    .collect::<Vec<_>>()
                    .join("、")
            )),
        }
    }

    /// 模型文件对应的列表项（不在列表中时读它的头部）。
    pub fn info(&self, path: &Path) -> Option<ModelInfo> {
        self.models
            .iter()
            .find(|model| model.path == path)
            .cloned()
            .or_else(|| inspect(path))
    }

    /// 加载模型（已加载的直接返回）。
    pub fn load(&mut self, path: &Path) -> Result<Arc<Engine>, String> {
        let device = self.template.device;
        if let Some(index) = self
            .engines
            .iter()
            .position(|(file, used, _)| file == path && *used == device)
        {
            let entry = self.engines.remove(index);
            let engine = Arc::clone(&entry.2);
            self.engines.push(entry);
            return Ok(engine);
        }
        let mut options = self.template.clone();
        if options.model != path {
            options.tokenizer = None;
        }
        options.model = path.to_path_buf();
        let engine = Arc::new(Engine::load(&options)?);
        self.engines
            .push((path.to_path_buf(), device, Arc::clone(&engine)));
        // CPU 上只留最近用的几个没人用的引擎。
        while device == Device::Cpu && self.idle_engines() > CACHED {
            if let Some(index) = self
                .engines
                .iter()
                .position(|(_, _, engine)| Arc::strong_count(engine) == 1)
            {
                self.engines.remove(index);
            } else {
                break;
            }
        }
        Ok(engine)
    }

    fn idle_engines(&self) -> usize {
        self.engines
            .iter()
            .filter(|(_, _, engine)| Arc::strong_count(engine) == 1)
            .count()
    }
}
