//! 工作台：列出本地的对话模型（`.nncoss` 模型包，只读清单与解码器头部，不加载权重），按需
//! 加载并缓存引擎，供各个界面切换模型。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nncoss_llm::{self as llm, Config};
use nncoss_nn::{match_name, package};

use crate::{Device, Engine, EngineOptions};

pub use nncoss_nn::MODEL_ROOT;
/// CPU 上同时缓存的空闲引擎个数（正被对话使用的不计）。
const CACHED_CPU: usize = 2;
/// GPU 上同时缓存的空闲引擎个数，避免切换多个模型时显存耗尽。
const CACHED_GPU: usize = 1;

/// 一个本地的模型文件。
#[derive(Clone, Debug)]
pub struct ModelInfo {
    /// 文件名去掉扩展名；重名时前面加上所在目录。
    pub name: String,
    pub path: PathBuf,
    pub config: Config,
    pub bytes: u64,
    /// 可选格式标签（如 `.nncoss` 量化包清单中的 `nncoss-q4_k`）。
    pub format_override: Option<String>,
    /// 精确总参数量（MoE／量化包直接取自清单或 GGUF 头；稠密解码器为 None 时按配置推算）。
    pub total_parameters: Option<u64>,
}

impl ModelInfo {
    /// 权重格式，例如“q4”“int8”“f32”“nncoss-q4_k”或“gguf”。
    pub fn format(&self) -> &str {
        if let Some(ref label) = self.format_override {
            return label.as_str();
        }
        if is_gguf_path(&self.path) {
            return "gguf";
        }
        package::decoder_format(&self.config)
    }

    /// 参数量（个）：优先采用头部记录的精确总参数量，否则按稠密配置推算。
    pub fn parameters(&self) -> u64 {
        if let Some(exact) = self.total_parameters {
            return exact;
        }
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
        nncoss_nn::supports_gpu(&self.config).is_ok()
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
            "CPU／协同"
        };
        format!(
            "{} · {parameters:.1}B 参数 · {size} · {devices}",
            self.format()
        )
    }
}

/// 读一个对话模型包或 GGUF 文件的头部；不是对话模型时返回 None。
pub fn inspect(path: &Path) -> Option<ModelInfo> {
    let summary = llm::inspect_summary(path).ok()?;
    let bytes = if is_gguf_path(path) {
        llm::gguf::discover_gguf_shards(path)
            .ok()?
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
            .sum()
    } else {
        std::fs::metadata(path).ok()?.len()
    };
    let name = path.file_stem()?.to_string_lossy().into_owned();
    Some(ModelInfo {
        name,
        path: path.to_path_buf(),
        config: summary.config,
        bytes,
        format_override: summary.format_override,
        total_parameters: summary.total_parameters,
    })
}

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// 列出 `root` 与其下一层子目录中的对话模型（`.nncoss` 与 `.gguf`），按名字排序。
pub fn scan(root: &Path) -> Vec<ModelInfo> {
    let mut candidates = package::find_all(root);
    candidates.extend(find_gguf_entries(root));
    let mut models: Vec<ModelInfo> = candidates.iter().filter_map(|path| inspect(path)).collect();
    // 同目录同名 `.nncoss` 与 `.gguf` 并存时，原生 `.nncoss` 保留主名，`.gguf` 追加后缀消歧。
    let nncoss_keys: std::collections::HashSet<(Option<PathBuf>, String)> = models
        .iter()
        .filter(|m| !is_gguf_path(&m.path))
        .map(|m| (m.path.parent().map(Path::to_path_buf), m.name.clone()))
        .collect();
    for model in &mut models {
        if is_gguf_path(&model.path)
            && nncoss_keys.contains(&(
                model.path.parent().map(Path::to_path_buf),
                model.name.clone(),
            ))
        {
            model.name.push_str(".gguf");
        }
    }
    // 跨目录仍重名的加上父目录名区分。
    let names: Vec<String> = models.iter().map(|model| model.name.clone()).collect();
    for model in &mut models {
        if names.iter().filter(|name| **name == model.name).count() > 1
            && let Some(parent) = model.path.parent().and_then(Path::file_name)
        {
            model.name = format!("{}/{}", parent.to_string_lossy(), model.name);
        }
    }
    models.sort_by(|left, right| left.name.cmp(&right.name));
    models
}

/// 在 `root` 及下一层子目录中查找 `.gguf` 入口（多分片只保留第一片，避免重复列出）。
fn find_gguf_entries(root: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![root.to_path_buf()];
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
            }
        }
    }
    let mut found = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut ggufs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
            .collect();
        ggufs.sort();
        for path in ggufs {
            // 多分片序列只登记第一片
            if let Ok(shards) = llm::gguf::discover_gguf_shards(&path)
                && shards.first().is_some_and(|first| first != &path)
            {
                continue;
            }
            found.push(path);
        }
    }
    found
}

/// 规范化模型路径（用于缓存键与当前模型高亮比对，消除 `./model/...` 与绝对路径差异）。
pub fn canonical_or_raw(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// 比较两条模型路径是否指向同一个文件。
pub fn same_model_path(a: &Path, b: &Path) -> bool {
    a == b
        || (!a.as_os_str().is_empty()
            && !b.as_os_str().is_empty()
            && canonical_or_raw(a) == canonical_or_raw(b))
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
    /// `template` 提供设备与 GPU 上下文。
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
        if Path::new(query).exists() {
            return Ok(PathBuf::from(query));
        }
        match match_name(&self.models, |model| model.name.clone(), query) {
            Ok(model) => Ok(model.path.clone()),
            Err(many) if many.is_empty() => {
                Err(format!("没有名为“{query}”的模型；/models 查看本地的模型"))
            }
            Err(many) => Err(format!(
                "“{query}”对应多个模型：{}",
                many.iter()
                    .map(|model| model.name.as_str())
                    .collect::<Vec<_>>()
                    .join("、")
            )),
        }
    }

    /// 命令行或配置给的 `--model`：存在的路径直接用，否则按名字在工作台中查找。
    pub fn resolve(&self, model: &Path) -> Result<PathBuf, String> {
        if model.exists() {
            return Ok(model.to_path_buf());
        }
        self.find(&model.to_string_lossy())
    }

    /// 模型文件对应的列表项（不在列表中时读它的头部）。
    pub fn info(&self, path: &Path) -> Option<ModelInfo> {
        self.models
            .iter()
            .find(|model| same_model_path(&model.path, path))
            .cloned()
            .or_else(|| inspect(path))
    }

    /// 按模型能力解析实际运行设备：请求纯 GPU 但模型超出 GPU 限制时，自动回退到 Hybrid 或 CPU。
    pub fn effective_device(&self, path: &Path, requested: Device) -> Device {
        if requested == Device::Gpu && self.info(path).is_some_and(|info| !info.runs_on_gpu()) {
            let opts = self.template.device_options();
            if nncoss_nn::Device::gpu_with(opts.preference, opts.precision).is_ok() {
                Device::Hybrid
            } else {
                Device::Cpu
            }
        } else {
            requested
        }
    }

    /// 加载模型（使用默认模板设备，已加载的直接返回）。
    pub fn load(&mut self, path: &Path) -> Result<Arc<Engine>, String> {
        self.load_on(path, self.template.device)
            .map(|(engine, _)| engine)
    }

    /// 按指定设备加载模型（支持纯 GPU 不可行时自动回退 Hybrid/CPU），返回 `(引擎, 实际设备)`。
    pub fn load_on(
        &mut self,
        path: &Path,
        requested: Device,
    ) -> Result<(Arc<Engine>, Device), String> {
        let device = self.effective_device(path, requested);
        let key = canonical_or_raw(path);
        if let Some(index) = self
            .engines
            .iter()
            .position(|(file, used, _)| *file == key && *used == device)
        {
            let entry = self.engines.remove(index);
            let engine = Arc::clone(&entry.2);
            self.engines.push(entry);
            return Ok((engine, device));
        }
        // 加载前先按设备缓存预算预淘汰空闲引擎（大文件直接清空空闲引擎），避免切换时双倍显存/内存峰值。
        let large_file = self
            .info(path)
            .is_some_and(|info| info.bytes > (4u64 << 30));
        if large_file {
            self.engines
                .retain(|(_, _, engine)| Arc::strong_count(engine) > 1);
        } else {
            let budget = match device {
                Device::Cpu => CACHED_CPU,
                Device::Gpu | Device::Hybrid => CACHED_GPU,
            };
            while self.idle_engines(device) >= budget {
                if let Some(index) = self
                    .engines
                    .iter()
                    .position(|(_, used, engine)| *used == device && Arc::strong_count(engine) == 1)
                {
                    self.engines.remove(index);
                } else {
                    break;
                }
            }
        }
        let mut options = self.template.clone();
        options.model = path.to_path_buf();
        options.device = device;
        let engine = Arc::new(Engine::load(&options)?);
        self.engines.push((key, device, Arc::clone(&engine)));
        Ok((engine, device))
    }

    fn idle_engines(&self, device: Device) -> usize {
        self.engines
            .iter()
            .filter(|(_, used, engine)| *used == device && Arc::strong_count(engine) == 1)
            .count()
    }
}
