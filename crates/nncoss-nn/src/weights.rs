//! 模型的权重：一个或多个 safetensors 文件（Hugging Face 的分片由 `*.index.json` 列出），
//! 或 nncoss 模型包中的一组张量，按名字读张量；[`Scope`] 给名字加上前缀，层的加载代码只写
//! 相对的名字（`q_proj.weight`），同一个层可以从任何模型的任何位置加载。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::package::{DecoderEntry, Package, PhaseGuard, Recorder};
use crate::safetensors::{SafeTensors, TensorInfo};
use nncoss_core::math::Bf16;

/// 读出的张量：f32 数据与形状（PyTorch 的维度顺序）。
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

/// 紧凑 BF16 张量（原生 2 字节存储，避免加载阶段膨胀到 f32）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bf16Tensor {
    pub data: Vec<Bf16>,
    pub shape: Vec<usize>,
}

pub struct Weights {
    files: Vec<SafeTensors>,
    /// 张量名 → 所在文件。
    index: HashMap<String, usize>,
    description: String,
    /// 在模型中的名字（例如 `model.safetensors`），模型包按它分组。
    key: String,
    link: Link,
}

/// 与模型包的关系。
#[derive(Clone)]
pub(crate) enum Link {
    None,
    /// 为生成模型包而加载：记录读过的张量，解码器写出后交给记录。
    Recording(Arc<Recorder>),
    /// 从模型包读：其中有预先转换好的解码器。
    Package(Arc<Package>),
}

impl Weights {
    /// 打开权重：safetensors 文件、分片的 `*.index.json`，或者含有它们的目录（依次找
    /// `model.safetensors.index.json` 与 `model.safetensors`）。
    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            if index.is_file() {
                return Self::open_index(&index);
            }
            let single = path.join("model.safetensors");
            if single.is_file() {
                return Self::open_files(&[single]);
            }
            return Err(format!("{} 中没有 model.safetensors", path.display()));
        }
        if path.to_string_lossy().ends_with(".index.json") {
            return Self::open_index(path);
        }
        Self::open_files(&[path.to_path_buf()])
    }

    fn open_index(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|error| format!("{} 不是 JSON：{error}", path.display()))?;
        let map = value["weight_map"]
            .as_object()
            .ok_or_else(|| format!("{} 缺少 weight_map", path.display()))?;
        let directory = path.parent().unwrap_or(Path::new("."));
        let mut files: Vec<PathBuf> = Vec::new();
        for file in map.values() {
            let name = file
                .as_str()
                .ok_or_else(|| format!("{} 的 weight_map 无效", path.display()))?;
            // 只接受同一目录中的文件名，防止索引指向别处。
            if name.contains('/') || name.contains('\\') || name.starts_with('.') {
                return Err(format!("{} 中的文件名 {name} 无效", path.display()));
            }
            let file = directory.join(name);
            if !files.contains(&file) {
                files.push(file);
            }
        }
        Self::open_files(&files)
    }

    fn open_files(paths: &[PathBuf]) -> Result<Self, String> {
        let mut files = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for path in paths {
            let file = SafeTensors::open(path)?;
            for name in file.names() {
                index.insert(name.to_string(), files.len());
            }
            files.push(file);
        }
        let description = match paths {
            [single] => single.display().to_string(),
            _ => format!("{} 个分片", paths.len()),
        };
        let key = paths
            .first()
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Self {
            files,
            index,
            description,
            key,
            link: Link::None,
        })
    }

    /// 模型包中的一组张量。
    pub(crate) fn from_package(
        package: &Arc<Package>,
        key: &str,
        tensors: HashMap<String, TensorInfo>,
    ) -> Result<Self, String> {
        let index = tensors.keys().map(|name| (name.clone(), 0)).collect();
        Ok(Self {
            files: vec![SafeTensors::from_table(package.storage(), tensors)],
            index,
            description: format!("{} 的 {key}", package.path().display()),
            key: key.to_string(),
            link: Link::Package(Arc::clone(package)),
        })
    }

    pub(crate) fn with_link(mut self, key: &str, link: Link) -> Self {
        self.key = key.to_string();
        self.link = link;
        self
    }

    /// 在模型中的名字（例如 `model.safetensors`）。
    pub fn key(&self) -> &str {
        &self.key
    }

    /// 生成模型包时的记录（供 `nncoss-llm` 等上层解码器加载器写入预编译解码器）。
    pub fn recorder(&self) -> Option<&Recorder> {
        match &self.link {
            Link::Recording(recorder) => Some(recorder),
            _ => None,
        }
    }

    /// 模型包中以 `prefix` 为前缀的预先转换好的解码器位置。
    pub fn prebuilt(&self, prefix: &str) -> Option<(&Arc<Package>, &DecoderEntry)> {
        match &self.link {
            Link::Package(package) => package
                .decoder(&self.key, prefix)
                .map(|entry| (package, entry)),
            _ => None,
        }
    }

    /// 建立解码器期间：这时读的张量只给解码器用（生成模型包时不另存）。
    pub fn decoder_phase(&self) -> Option<PhaseGuard<'_>> {
        self.recorder().map(Recorder::enter)
    }

    fn record(&self, name: &str) {
        if let Some(recorder) = self.recorder() {
            recorder.tensor(&self.key, name);
        }
    }

    fn file(&self, name: &str) -> Result<&SafeTensors, String> {
        self.index
            .get(name)
            .map(|index| &self.files[*index])
            .ok_or_else(|| format!("{} 中没有张量 {name}", self.description))
    }

    pub fn contains(&self, name: &str) -> bool {
        let found = self.index.contains_key(name);
        if found {
            self.record(name);
        }
        found
    }

    /// 全部张量的名字（顺序不定）。
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        let shape = &self.file(name)?.info(name)?.shape;
        self.record(name);
        Ok(shape)
    }

    /// 张量的类型、形状与位置。
    pub(crate) fn info(&self, name: &str) -> Result<TensorInfo, String> {
        Ok(self.file(name)?.info(name)?.clone())
    }

    /// 张量的类型、形状与原始字节（生成模型包时原样复制）。
    pub(crate) fn raw(&self, name: &str) -> Result<(TensorInfo, Vec<u8>), String> {
        let file = self.file(name)?;
        Ok((file.info(name)?.clone(), file.raw(name)?))
    }

    /// 读出张量并检查形状。
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let values = self.file(name)?.tensor(name, shape)?;
        self.record(name);
        Ok(values)
    }

    /// 读出张量，形状取自文件。
    pub fn load(&self, name: &str) -> Result<Tensor, String> {
        let (data, shape) = self.file(name)?.read_tensor(name)?;
        self.record(name);
        Ok(Tensor { data, shape })
    }

    /// 读出紧凑 BF16 张量（BF16 文件零放大直读，节省 50% 内存）。
    pub fn load_bf16(&self, name: &str) -> Result<Bf16Tensor, String> {
        let (data, shape) = self.file(name)?.read_bf16(name)?;
        self.record(name);
        Ok(Bf16Tensor { data, shape })
    }

    /// 只读二维张量的第 `row` 行（例如大词表嵌入中的一个 token）。
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>, String> {
        let values = self.file(name)?.row(name, row)?;
        self.record(name);
        Ok(values)
    }

    /// 以 `prefix` 为前缀的视图（空前缀即全部）。
    pub fn scope(&self, prefix: &str) -> Scope<'_> {
        Scope {
            weights: self,
            prefix: prefix.trim_matches('.').to_string(),
        }
    }
}

/// 带前缀的权重视图：`scope.tensor("q_proj.weight", …)` 读 `{前缀}.q_proj.weight`。
#[derive(Clone)]
pub struct Scope<'a> {
    weights: &'a Weights,
    prefix: String,
}

impl<'a> Scope<'a> {
    pub fn weights(&self) -> &'a Weights {
        self.weights
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// 完整的张量名。
    pub fn name(&self, local: &str) -> String {
        match (self.prefix.is_empty(), local.is_empty()) {
            (true, _) => local.to_string(),
            (false, true) => self.prefix.clone(),
            (false, false) => format!("{}.{local}", self.prefix),
        }
    }

    /// 再加一级前缀，例如 `layers.3`。
    pub fn scope(&self, local: &str) -> Scope<'a> {
        Scope {
            weights: self.weights,
            prefix: self.name(local.trim_matches('.')),
        }
    }

    pub fn contains(&self, local: &str) -> bool {
        self.weights.contains(&self.name(local))
    }

    pub fn shape(&self, local: &str) -> Result<&'a [usize], String> {
        self.weights.shape(&self.name(local))
    }

    pub fn tensor(&self, local: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        self.weights.tensor(&self.name(local), shape)
    }

    pub fn load(&self, local: &str) -> Result<Tensor, String> {
        self.weights.load(&self.name(local))
    }

    pub fn load_bf16(&self, local: &str) -> Result<Bf16Tensor, String> {
        self.weights.load_bf16(&self.name(local))
    }

    /// 有这个张量时读出（检查形状），没有时为 None。
    pub fn optional(&self, local: &str, shape: &[usize]) -> Result<Option<Vec<f32>>, String> {
        if self.contains(local) {
            self.tensor(local, shape).map(Some)
        } else {
            Ok(None)
        }
    }

    pub fn row(&self, local: &str, row: usize) -> Result<Vec<f32>, String> {
        self.weights.row(&self.name(local), row)
    }

    /// 这个前缀下 `{前缀}.{名字}.{序号}` 形式的子层个数（从 0 起连续），例如 `layers` 的层数。
    pub fn count(&self, local: &str) -> usize {
        let base = self.name(local);
        let mut count = 0;
        while self
            .weights
            .names()
            .any(|name| name.starts_with(&format!("{base}.{count}.")))
        {
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::tests::write;

    #[test]
    fn scopes_and_shards_resolve_names() {
        let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut data = Vec::new();
        for value in [1.0f32, 2.0, 3.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        write(
            &dir.join("a.safetensors"),
            r#"{"model.layers.0.w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"model.layers.1.w":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &data,
        );
        write(
            &dir.join("b.safetensors"),
            r#"{"model.norm.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &data[..4],
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.w":"a.safetensors","model.layers.1.w":"a.safetensors","model.norm.weight":"b.safetensors"}}"#,
        )
        .unwrap();
        let weights = Weights::open(&dir).unwrap();
        let model = weights.scope("model");
        assert_eq!(model.count("layers"), 2);
        let layer = model.scope("layers.1");
        assert_eq!(layer.name("w"), "model.layers.1.w");
        assert_eq!(layer.tensor("w", &[2]).unwrap(), [2.0, 3.0]);
        assert_eq!(layer.load("w").unwrap().shape, [2]);
        assert_eq!(model.tensor("norm.weight", &[1]).unwrap(), [1.0]);
        assert_eq!(model.optional("missing", &[1]).unwrap(), None);
        assert!(model.tensor("missing", &[1]).is_err());
        std::fs::write(
            dir.join("bad.index.json"),
            r#"{"weight_map":{"x":"../a.safetensors"}}"#,
        )
        .unwrap();
        assert!(Weights::open(&dir.join("bad.index.json")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
