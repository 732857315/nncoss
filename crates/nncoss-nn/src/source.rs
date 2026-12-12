//! 模型的来源：Hugging Face 的模型目录，或 nncoss 模型包（`.nncoss`，见 [`crate::package`]）。
//! 模型的加载代码只经过它读文件（配置、分词器）与权重，两种来源用同一份代码加载。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nncoss_core::{Gguf, WritePrecision};

use crate::config::Value;
use crate::package::{self, Package, Recorder};
use crate::storage::Storage;
use crate::weights::{Link, Weights};

#[derive(Clone)]
pub struct Source {
    inner: Arc<Inner>,
}

enum Inner {
    Directory {
        root: PathBuf,
        /// 生成模型包时记录读过的文件与张量。
        recorder: Option<Arc<Recorder>>,
    },
    Package(Arc<Package>),
    Gguf(Arc<Gguf>),
}

/// 模型中的文件名：相对路径，用 `/` 分隔，不含 `.`、`..` 与空的部分。
pub fn check_name(name: &str) -> Result<(), String> {
    let valid = !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && name
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..");
    if valid {
        Ok(())
    } else {
        Err(format!("模型中的文件名 {name} 无效"))
    }
}

impl Source {
    /// 目录按 Hugging Face 模型目录（或仅含 `.gguf` 的分片目录）读，文件自动识别 `.gguf` 与 `.nncoss` 模型包。
    pub fn open(path: &Path) -> Result<Self, String> {
        let inner = if path.is_dir() {
            if !path.join("config.json").is_file() && dir_has_gguf(path) {
                Inner::Gguf(Arc::new(Gguf::open(path)?))
            } else {
                Inner::Directory {
                    root: path.to_path_buf(),
                    recorder: None,
                }
            }
        } else if path.is_file() {
            if is_gguf_file(path) {
                Inner::Gguf(Arc::new(Gguf::open(path)?))
            } else {
                Inner::Package(Arc::new(Package::open(path)?))
            }
        } else {
            return Err(format!("找不到模型 {}", path.display()));
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// 存放在 `storage` 中的模型包或 GGUF：自动按魔数识别，WASM 与原生内存共用。
    pub fn from_storage(storage: Arc<dyn Storage>) -> Result<Self, String> {
        let mut magic = [0u8; 4];
        let inner = if storage.len() >= 4
            && storage.read_at(0, &mut magic).is_ok()
            && Gguf::is_magic(&magic)
        {
            Inner::Gguf(Arc::new(Gguf::from_storage(storage)?))
        } else {
            Inner::Package(Arc::new(Package::from_storage(storage)?))
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// 直接以已打开的 [`Gguf`]（单文件或多分片）构造模型来源。
    pub fn from_gguf(gguf: Arc<Gguf>) -> Self {
        Self {
            inner: Arc::new(Inner::Gguf(gguf)),
        }
    }

    /// 模型的种类：模型包清单中的 kind；GGUF 恒为 `"llm"`；Hugging Face 目录为 None。
    pub fn kind(&self) -> Option<&str> {
        match &*self.inner {
            Inner::Package(package) => Some(package.kind()),
            Inner::Gguf(_) => Some("llm"),
            Inner::Directory { .. } => None,
        }
    }

    pub(crate) fn recording(root: &Path, recorder: Arc<Recorder>) -> Self {
        Self {
            inner: Arc::new(Inner::Directory {
                root: root.to_path_buf(),
                recorder: Some(recorder),
            }),
        }
    }

    pub fn path(&self) -> &Path {
        match &*self.inner {
            Inner::Directory { root, .. } => root,
            Inner::Package(package) => package.path(),
            Inner::Gguf(gguf) => gguf.path(),
        }
    }

    /// 是模型包时为它。
    pub fn package(&self) -> Option<&Package> {
        match &*self.inner {
            Inner::Package(package) => Some(package),
            Inner::Directory { .. } | Inner::Gguf(_) => None,
        }
    }

    /// 是模型包时返回共享句柄（供分页专家与磁盘 PLE 查表持有）。
    pub fn package_arc(&self) -> Option<Arc<Package>> {
        match &*self.inner {
            Inner::Package(package) => Some(Arc::clone(package)),
            Inner::Directory { .. } | Inner::Gguf(_) => None,
        }
    }

    /// 是 GGUF 来源时返回它。
    pub fn gguf(&self) -> Option<&Arc<Gguf>> {
        match &*self.inner {
            Inner::Gguf(gguf) => Some(gguf),
            Inner::Directory { .. } | Inner::Package(_) => None,
        }
    }

    /// 模型包的种类不是 `kind` 时报错（目录不检查）。
    pub fn expect_kind(&self, kind: &str) -> Result<(), String> {
        match &*self.inner {
            Inner::Package(package) if package.kind() != kind => Err(format!(
                "{} 是 {} 的模型包，不是 {kind}",
                package.path().display(),
                package.kind()
            )),
            Inner::Gguf(gguf) if kind != "llm" => Err(format!(
                "{} 是 GGUF 语言模型，不是 {kind}",
                gguf.path().display(),
            )),
            _ => Ok(()),
        }
    }

    /// 解码器的精度：给出的，或者模型包中的；都没有时为 INT8。
    pub fn precision(&self, requested: Option<WritePrecision>) -> WritePrecision {
        requested
            .or_else(|| self.package().and_then(Package::precision))
            .unwrap_or(WritePrecision::Int8)
    }

    pub fn contains(&self, name: &str) -> bool {
        check_name(name).is_ok()
            && match &*self.inner {
                Inner::Directory { root, .. } => root.join(name).is_file(),
                Inner::Package(package) => package.contains(name),
                Inner::Gguf(_) => false,
            }
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        check_name(name)?;
        match &*self.inner {
            Inner::Directory { root, recorder } => {
                let path = root.join(name);
                let bytes = std::fs::read(&path)
                    .map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
                if let Some(recorder) = recorder {
                    recorder.file(name, &path);
                }
                Ok(bytes)
            }
            Inner::Package(package) => package.read(name),
            Inner::Gguf(gguf) => Err(format!(
                "GGUF {} 中没有伴随文件 {name}",
                gguf.path().display()
            )),
        }
    }

    pub fn read_string(&self, name: &str) -> Result<String, String> {
        String::from_utf8(self.read(name)?)
            .map_err(|_| format!("{} 的 {name} 不是 UTF-8 文本", self.path().display()))
    }

    pub fn json(&self, name: &str) -> Result<Value, String> {
        serde_json::from_slice(&self.read(name)?).map_err(|error| {
            format!(
                "{} 的 {name} 不是有效的 JSON：{error}",
                self.path().display()
            )
        })
    }

    /// 权重：`name` 为模型目录中的 safetensors 文件（例如 `model.safetensors`；有
    /// `{name}.index.json` 时按分片读），模型包中按同样的名字分组。
    pub fn weights(&self, name: &str) -> Result<Weights, String> {
        check_name(name)?;
        match &*self.inner {
            Inner::Directory { root, recorder } => {
                let path = root.join(name);
                let index = PathBuf::from(format!("{}.index.json", path.display()));
                let weights = if index.is_file() {
                    Weights::open(&index)?
                } else if path.is_file() {
                    Weights::open(&path)?
                } else {
                    return Err(format!("{} 中没有 {name}", root.display()));
                };
                let link = match recorder {
                    Some(recorder) => Link::Recording(Arc::clone(recorder)),
                    None => Link::None,
                };
                Ok(weights.with_link(name, link))
            }
            Inner::Package(package) => package.weights(name),
            Inner::Gguf(gguf) => Err(format!(
                "GGUF {} 请使用 Source::gguf() 读取张量，而非 safetensors {name}",
                gguf.path().display()
            )),
        }
    }
}

fn is_gguf_file(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return true;
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    std::io::Read::read_exact(&mut file, &mut magic).is_ok() && Gguf::is_magic(&magic)
}

fn dir_has_gguf(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries.flatten().any(|entry| {
                let path = entry.path();
                path.is_file()
                    && path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            })
        })
        .unwrap_or(false)
}

/// 本地模型的默认目录（相对当前目录）。
pub const MODEL_ROOT: &str = "model";

/// 命令行给出的模型：存在的路径，或者 `root` 下的这个路径；没有给出时用 `find` 在 `root` 下
/// 找，找不到时报 `missing`。
pub fn resolve_model(
    query: Option<&Path>,
    root: &Path,
    find: impl FnOnce(&Path) -> Option<PathBuf>,
    missing: &str,
) -> Result<PathBuf, String> {
    match query {
        Some(path) if path.exists() => Ok(path.to_path_buf()),
        Some(path) => {
            let under = root.join(path);
            if under.exists() {
                Ok(under)
            } else {
                Err(format!("找不到模型 {}", path.display()))
            }
        }
        None => find(root).ok_or_else(|| missing.to_string()),
    }
}

/// 按名字选：名字与 `query` 相同（不分大小写）的，否则唯一包含它的。选不出时 Err 中是包含它
/// 的全部候选，没有时为空。
pub fn match_name<'a, T>(
    items: &'a [T],
    name: impl Fn(&T) -> String,
    query: &str,
) -> Result<&'a T, Vec<&'a T>> {
    let query = query.trim().to_lowercase();
    if let Some(exact) = items.iter().find(|item| name(item).to_lowercase() == query) {
        return Ok(exact);
    }
    let matches: Vec<&T> = items
        .iter()
        .filter(|item| name(item).to_lowercase().contains(&query))
        .collect();
    match matches.as_slice() {
        [one] => Ok(one),
        _ => Err(matches),
    }
}

/// `root` 下的模型：种类为 `kind` 的模型包（INT8 的在前），然后是 `is_directory` 认可的
/// Hugging Face 模型目录（`root` 的子目录），各自按路径排序。
pub fn find_models(root: &Path, kind: &str, is_directory: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    let mut packages = package::find(root, kind);
    packages.sort_by_key(|path| {
        let precision = Package::open(path)
            .ok()
            .and_then(|package| package.precision());
        precision != Some(WritePrecision::Int8)
    });
    let mut directories: Vec<PathBuf> = std::fs::read_dir(root)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir() && is_directory(path))
                .collect()
        })
        .unwrap_or_default();
    directories.sort();
    packages.extend(directories);
    packages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_exactly_or_by_a_unique_part() {
        let names = ["qwen3-0.6b-q4", "Qwen3-0.6B-f32", "qwen3-1.7b-q4"];
        let pick = |query| match_name(&names, |name| name.to_string(), query);
        assert_eq!(pick("QWEN3-0.6B-Q4"), Ok(&"qwen3-0.6b-q4"));
        assert_eq!(pick(" 1.7b "), Ok(&"qwen3-1.7b-q4"));
        assert_eq!(pick("q4").unwrap_err().len(), 2);
        assert!(pick("llama").unwrap_err().is_empty());
        // 测试在 crate 目录中运行：nncoss-nn/src 只在上一级目录下存在。
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        assert_eq!(
            resolve_model(Some(Path::new("nncoss-nn/src")), root, |_| None, "").unwrap(),
            root.join("nncoss-nn/src")
        );
        assert!(resolve_model(Some(Path::new("missing")), root, |_| None, "").is_err());
        assert_eq!(
            resolve_model(None, root, |_| None, "没有模型").unwrap_err(),
            "没有模型"
        );
    }

    #[test]
    fn names_stay_inside_the_model() {
        for good in ["config.json", "speech_tokenizer/model.safetensors"] {
            assert!(check_name(good).is_ok(), "{good}");
        }
        for bad in ["", "/etc/passwd", "../a", "a/../b", "a//b", "./a", "a\\b"] {
            assert!(check_name(bad).is_err(), "{bad}");
        }
    }
}
