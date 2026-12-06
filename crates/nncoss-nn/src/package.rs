//! nncoss 模型包（`.nncoss`）：nncoss 所有模型的文件格式。一个文件装下一个模型的全部内容：
//! 配置与分词器等文件，原样（bf16／f16／f32）保存的张量，以及预先转换好的解码器（每个是一段
//! `.nncossllm` 编码，f32、INT8 或 Q4，加载时直接读入，不再转换与量化）。格式见 docs/format.md。
//!
//! 包由 [`pack`] 生成：按模型自己的加载代码从 Hugging Face 目录加载一次，记录读过的文件与
//! 张量；解码器写出的 `.nncossllm` 存进包里，只有解码器读过的张量不再另存。哪些内容进包由
//! 加载代码决定，不需要为每个模型另写转换程序。加载时经 [`Source`] 读，与目录用同一份代码。
//! 已有的单独 `.nncossllm` 文件由 [`assemble`] 原样装进包里。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use nncoss_llm::{Config, HEADER_BYTES, Model, ModelLoader, WritePrecision, read_header};
use serde_json::{Value, json};

use crate::safetensors::{Dtype, TensorInfo};
use crate::source::{Source, check_name};
use crate::storage::{FileStorage, Storage};
use crate::weights::Weights;

pub const MAGIC: &[u8; 8] = b"NNCSPKG\0";
pub const VERSION: u32 = 1;
/// 文件扩展名。
pub const EXTENSION: &str = "nncoss";
const FORMAT: &str = "nncoss-package";
/// 数据区与其中每一项的对齐。
const ALIGN: u64 = 64;
/// 清单长度的上限，防止损坏的文件申请过大内存。
const MAX_MANIFEST: u64 = 64 << 20;
/// 读预先转换的解码器时每次读的字节数。
const CHUNK: usize = 8 << 20;

fn align(offset: u64) -> u64 {
    offset.div_ceil(ALIGN) * ALIGN
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

pub fn precision_name(precision: WritePrecision) -> &'static str {
    match precision {
        WritePrecision::F32 => "f32",
        WritePrecision::Int8 => "int8",
    }
}

/// 由名字（int8、f32）得到精度。
pub fn precision_from(name: &str) -> Option<WritePrecision> {
    match name {
        "f32" => Some(WritePrecision::F32),
        "int8" => Some(WritePrecision::Int8),
        _ => None,
    }
}

/// 命令行参数中的精度（int8、f32），名字不对时报错。
pub fn parse_precision(name: &str) -> Result<WritePrecision, String> {
    precision_from(name).ok_or_else(|| format!("精度只能是 int8 或 f32，不是“{name}”"))
}

/// 解码器的格式名（清单中的 `precision`）：q4、int8 或 f32，取自 `.nncossllm` 的头部。
pub fn decoder_format(config: &Config) -> &'static str {
    if config.quantized {
        "q4"
    } else if config.int8 {
        "int8"
    } else {
        "f32"
    }
}

const DECODER_FORMATS: [&str; 3] = ["f32", "int8", "q4"];

/// 文件中的一段（绝对位置）。
#[derive(Clone, Copy, Debug)]
struct Span {
    offset: u64,
    length: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct DecoderEntry {
    /// 见 [`decoder_format`]。
    pub(crate) format: String,
    span: Span,
}

#[derive(Default)]
struct Group {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Span)>,
    decoders: BTreeMap<String, DecoderEntry>,
}

pub struct Package {
    storage: Arc<dyn Storage>,
    kind: String,
    files: BTreeMap<String, Span>,
    groups: BTreeMap<String, Group>,
}

impl Package {
    /// 读文件头与清单（数据按需读取）。
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::from_storage(Arc::new(FileStorage::open(path)?))
    }

    /// 读 `storage` 中的模型包（例如 WASM 中由宿主按位置提供字节的文件）。
    pub fn from_storage(storage: Arc<dyn Storage>) -> Result<Self, String> {
        let path = storage.name().to_path_buf();
        let fail = |message: String| format!("{}：{message}", path.display());
        let total = storage.len();
        let mut head = [0u8; 16];
        if storage.read_at(0, &mut head).is_err() || &head[..8] != MAGIC {
            return Err(fail("不是 nncoss 模型包（.nncoss）".into()));
        }
        let version = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        if version != VERSION {
            return Err(fail(format!("模型包版本为 {version}，只支持 {VERSION}")));
        }
        let length = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as u64;
        if length > MAX_MANIFEST || 16 + length > total {
            return Err(fail("清单长度无效".into()));
        }
        let manifest = storage
            .read_vec(16, length as usize)
            .map_err(|error| fail(format!("读取清单失败：{error}")))?;
        let manifest: Value = serde_json::from_slice(&manifest)
            .map_err(|error| fail(format!("清单不是 JSON：{error}")))?;
        if manifest["format"].as_str() != Some(FORMAT)
            || manifest["version"].as_u64() != Some(VERSION as u64)
        {
            return Err(fail("清单的格式或版本不符".into()));
        }
        let kind = manifest["kind"]
            .as_str()
            .filter(|kind| !kind.is_empty())
            .ok_or_else(|| fail("清单缺少 kind".into()))?
            .to_string();
        let data = align(16 + length);
        let span = |name: &str, entry: &Value| -> Result<Span, String> {
            let offset = entry["offset"].as_u64();
            let length = entry["length"].as_u64();
            let (Some(offset), Some(length)) = (offset, length) else {
                return Err(fail(format!("{name} 缺少 offset 或 length")));
            };
            let start = data.checked_add(offset);
            match start.and_then(|start| start.checked_add(length)) {
                Some(end) if end <= total => Ok(Span {
                    offset: data + offset,
                    length,
                }),
                _ => Err(fail(format!("{name} 的数据范围超出文件"))),
            }
        };
        let object =
            |value: &Value, name: &str| -> Result<serde_json::Map<String, Value>, String> {
                match value {
                    Value::Null => Ok(serde_json::Map::new()),
                    Value::Object(map) => Ok(map.clone()),
                    _ => Err(fail(format!("清单的 {name} 不是对象"))),
                }
            };
        let mut files = BTreeMap::new();
        for (name, entry) in object(&manifest["files"], "files")? {
            check_name(&name).map_err(fail)?;
            files.insert(name.clone(), span(&name, &entry)?);
        }
        let mut groups = BTreeMap::new();
        for (key, entry) in object(&manifest["weights"], "weights")? {
            check_name(&key).map_err(fail)?;
            let mut group = Group::default();
            for (name, tensor) in object(&entry["tensors"], "tensors")? {
                let dtype = tensor["dtype"]
                    .as_str()
                    .and_then(Dtype::from_name)
                    .ok_or_else(|| fail(format!("{name} 的 dtype 无效")))?;
                let shape: Vec<usize> = tensor["shape"]
                    .as_array()
                    .and_then(|values| {
                        values
                            .iter()
                            .map(|value| value.as_u64().map(|value| value as usize))
                            .collect()
                    })
                    .ok_or_else(|| fail(format!("{name} 的 shape 无效")))?;
                let span = span(&name, &tensor)?;
                let elements = shape
                    .iter()
                    .try_fold(1usize, |product, value| product.checked_mul(*value));
                if elements.and_then(|count| count.checked_mul(dtype.size()))
                    != Some(span.length as usize)
                {
                    return Err(fail(format!("{name} 的长度与形状不符")));
                }
                group.tensors.insert(name, (dtype, shape, span));
            }
            for (prefix, decoder) in object(&entry["decoders"], "decoders")? {
                let format = decoder["precision"]
                    .as_str()
                    .filter(|name| DECODER_FORMATS.contains(name))
                    .ok_or_else(|| fail(format!("{prefix} 的 precision 无效")))?
                    .to_string();
                let span = span(&prefix, &decoder)?;
                group.decoders.insert(prefix, DecoderEntry { format, span });
            }
            groups.insert(key, group);
        }
        Ok(Self {
            storage,
            kind,
            files,
            groups,
        })
    }

    /// 文件路径（WASM 中为宿主给的名字）。
    pub fn path(&self) -> &Path {
        self.storage.name()
    }

    /// 包的字节所在。
    pub(crate) fn storage(&self) -> Arc<dyn Storage> {
        Arc::clone(&self.storage)
    }

    /// 模型的种类，例如 asr、tts（由生成它的模型 crate 给出）。
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// 包中的文件名。
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.files.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.files.contains_key(name)
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let span = self
            .files
            .get(name)
            .ok_or_else(|| format!("{} 中没有 {name}", self.path().display()))?;
        self.read_span(*span)
            .map_err(|error| format!("读取 {} 的 {name} 失败：{error}", self.path().display()))
    }

    fn read_span(&self, span: Span) -> Result<Vec<u8>, String> {
        self.storage.read_vec(span.offset, span.length as usize)
    }

    /// 包中解码器共同的格式（q4、int8 或 f32，见 [`decoder_format`]）；没有解码器或格式
    /// 不一时为 None。
    pub fn format(&self) -> Option<&str> {
        let mut found = self
            .groups
            .values()
            .flat_map(|group| group.decoders.values())
            .map(|entry| entry.format.as_str());
        let first = found.next()?;
        found.all(|format| format == first).then_some(first)
    }

    /// 包中解码器共同的精度（f32 或 INT8）；没有解码器、格式不一或是 Q4 时为 None。
    pub fn precision(&self) -> Option<WritePrecision> {
        self.format().and_then(precision_from)
    }

    pub(crate) fn decoder(&self, key: &str, prefix: &str) -> Option<&DecoderEntry> {
        self.groups.get(key)?.decoders.get(prefix)
    }

    /// `key` 组中 `prefix` 处解码器的全部字节（`.nncossllm` 编码），例如改写后另存。
    pub fn decoder_bytes(&self, key: &str, prefix: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .decoder(key, prefix)
            .ok_or_else(|| format!("{} 中没有 {key} 的解码器 {prefix}", self.path().display()))?;
        self.read_span(entry.span)
            .map_err(|error| format!("读取 {} 失败：{error}", self.path().display()))
    }

    /// `key` 组中 `prefix` 处解码器的配置（只读它的头部）。
    pub fn decoder_config(&self, key: &str, prefix: &str) -> Result<Config, String> {
        let entry = self
            .decoder(key, prefix)
            .ok_or_else(|| format!("{} 中没有 {key} 的解码器 {prefix}", self.path().display()))?;
        let length = (HEADER_BYTES as u64).min(entry.span.length);
        let header = self
            .read_span(Span {
                offset: entry.span.offset,
                length,
            })
            .map_err(|error| format!("读取 {} 失败：{error}", self.path().display()))?;
        read_header(&header).map_err(|error| format!("{} 的解码器：{error}", self.path().display()))
    }

    /// 一组张量（`key` 为原来的权重文件名，例如 `model.safetensors`）。
    pub(crate) fn weights(self: &Arc<Self>, key: &str) -> Result<Weights, String> {
        let group = self
            .groups
            .get(key)
            .ok_or_else(|| format!("{} 中没有 {key} 的权重", self.path().display()))?;
        let tensors: HashMap<String, TensorInfo> = group
            .tensors
            .iter()
            .map(|(name, (dtype, shape, span))| {
                (
                    name.clone(),
                    TensorInfo {
                        dtype: *dtype,
                        shape: shape.clone(),
                        offset: span.offset,
                        bytes: span.length as usize,
                    },
                )
            })
            .collect();
        Weights::from_package(self, key, tensors)
    }

    /// 读入预先转换好的解码器（分块交给加载器，不在内存中另存整个文件）。
    pub(crate) fn load_decoder(&self, entry: &DecoderEntry) -> Result<Model, String> {
        let fail = |error: String| format!("读取 {} 的解码器失败：{error}", self.path().display());
        let length = usize::try_from(entry.span.length).map_err(|error| fail(error.to_string()))?;
        let mut loader = ModelLoader::new(length);
        let mut chunk = vec![0; CHUNK.min(length)];
        let mut done = 0;
        while done < length {
            let part = &mut chunk[..CHUNK.min(length - done)];
            self.storage
                .read_at(entry.span.offset + done as u64, part)
                .map_err(fail)?;
            loader
                .write_all(part)
                .map_err(|error| fail(error.to_string()))?;
            done += part.len();
        }
        loader.finish().map_err(|error| fail(error.to_string()))
    }
}

/// 模型包的种类（只读清单）；不是模型包时为 None。
pub fn kind_of(path: &Path) -> Option<String> {
    Package::open(path).ok().map(|package| package.kind)
}

/// `root` 与其下一层子目录中种类为 `kind` 的模型包，按路径排序。
pub fn find(root: &Path, kind: &str) -> Vec<PathBuf> {
    let mut found = find_all(root);
    found.retain(|path| kind_of(path).as_deref() == Some(kind));
    found
}

/// `root` 与其下一层子目录中扩展名为 `.nncoss` 的文件（不检查内容），按路径排序。
pub fn find_all(root: &Path) -> Vec<PathBuf> {
    let is_package = |path: &Path| {
        path.is_file()
            && path
                .extension()
                .is_some_and(|extension| extension == EXTENSION)
    };
    let mut found = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        if path.is_dir() {
            if let Ok(inner) = std::fs::read_dir(&path) {
                found.extend(
                    inner
                        .flatten()
                        .map(|entry| entry.path())
                        .filter(|path| is_package(path)),
                );
            }
        } else if is_package(&path) {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// 生成模型包时的记录：读过的文件与张量，以及写出的解码器。
#[derive(Default)]
pub(crate) struct Recorder {
    /// 包中的文件名 → 实际的文件。
    files: Mutex<BTreeMap<String, PathBuf>>,
    /// (权重文件, 张量名) → 是否在建立解码器之外用到。
    tensors: Mutex<BTreeMap<(String, String), bool>>,
    /// 正在建立解码器（可以嵌套）。
    depth: AtomicUsize,
    /// (权重文件, 前缀) → 写出的解码器（`.nncossllm` 编码）。
    decoders: Mutex<BTreeMap<(String, String), Vec<u8>>>,
}

/// 建立解码器期间；离开时恢复。
pub(crate) struct PhaseGuard<'a>(&'a Recorder);

impl Drop for PhaseGuard<'_> {
    fn drop(&mut self) {
        self.0.depth.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Recorder {
    pub(crate) fn enter(&self) -> PhaseGuard<'_> {
        self.depth.fetch_add(1, Ordering::SeqCst);
        PhaseGuard(self)
    }

    pub(crate) fn file(&self, name: &str, path: &Path) {
        lock(&self.files).insert(name.to_string(), path.to_path_buf());
    }

    pub(crate) fn tensor(&self, key: &str, name: &str) {
        let outside = self.depth.load(Ordering::SeqCst) == 0;
        *lock(&self.tensors)
            .entry((key.to_string(), name.to_string()))
            .or_insert(false) |= outside;
    }

    pub(crate) fn decoder(&self, key: &str, prefix: &str, bytes: Vec<u8>) {
        lock(&self.decoders).insert((key.to_string(), prefix.to_string()), bytes);
    }

    /// 记录的内容变成写包的计划：解码器之外用到的张量另存，只在解码器中用到的不存。
    fn into_plan(self) -> Plan<'static> {
        let files = self
            .files
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let tensors = self
            .tensors
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let decoders = self
            .decoders
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        let absorbed = tensors.values().filter(|outside| !**outside).count();
        Plan {
            files: files
                .into_iter()
                .map(|(name, path)| (name, Content::File(path)))
                .collect(),
            tensors: tensors
                .into_iter()
                .filter_map(|(key, outside)| outside.then_some(key))
                .collect(),
            absorbed,
            decoders: decoders
                .into_iter()
                .map(|(key, bytes)| (key, Content::Bytes(bytes)))
                .collect(),
        }
    }
}

/// 写进包的一项内容。
pub enum Content<'a> {
    /// 内存中的字节。
    Bytes(Vec<u8>),
    /// 文件（写包时复制）。
    File(PathBuf),
    /// 写包时才由 `write` 写出的解码器，共 `length` 个字节，格式为 `format`（见
    /// [`decoder_format`]）。例如训练后保存：直接写进包，不在内存或磁盘上另存一份。
    Stream {
        length: u64,
        format: &'static str,
        write: StreamWriter<'a>,
    },
}

/// [`Content::Stream`] 的写出函数。
pub type StreamWriter<'a> = Box<dyn FnOnce(&mut dyn Write) -> Result<(), String> + 'a>;

impl Content<'_> {
    fn length(&self) -> Result<u64, String> {
        match self {
            Content::Bytes(bytes) => Ok(bytes.len() as u64),
            Content::File(path) => std::fs::metadata(path)
                .map(|meta| meta.len())
                .map_err(|error| format!("{}：{error}", path.display())),
            Content::Stream { length, .. } => Ok(*length),
        }
    }

    /// 作为解码器时的格式：取自 `.nncossllm` 编码的头部。
    fn decoder_format(&self) -> Result<&'static str, String> {
        let head = match self {
            Content::Bytes(bytes) => bytes[..HEADER_BYTES.min(bytes.len())].to_vec(),
            Content::File(path) => {
                let fail = |error: std::io::Error| format!("{}：{error}", path.display());
                let mut head = Vec::with_capacity(HEADER_BYTES);
                File::open(path)
                    .map_err(fail)?
                    .take(HEADER_BYTES as u64)
                    .read_to_end(&mut head)
                    .map_err(fail)?;
                head
            }
            Content::Stream { format, .. } => return Ok(format),
        };
        let config = read_header(&head).map_err(|error| format!("不是有效的解码器：{error}"))?;
        Ok(decoder_format(&config))
    }

    fn write_to(self, out: &mut dyn Write) -> Result<(), String> {
        let fail = |error: std::io::Error| error.to_string();
        match self {
            Content::Bytes(bytes) => out.write_all(&bytes).map_err(fail),
            Content::File(path) => File::open(&path)
                .and_then(|mut file| std::io::copy(&mut file, out))
                .map(drop)
                .map_err(|error| format!("{}：{error}", path.display())),
            Content::Stream { write, .. } => write(out),
        }
    }
}

/// 要写的包。
struct Plan<'a> {
    /// 包中的文件名 → 内容。
    files: BTreeMap<String, Content<'a>>,
    /// (组, 张量名)：从模型目录的权重中原样复制的张量。
    tensors: BTreeSet<(String, String)>,
    /// 只在解码器中用到、不另存的张量个数。
    absorbed: usize,
    /// (组, 前缀) → 解码器。
    decoders: BTreeMap<(String, String), Content<'a>>,
}

/// 生成的模型包。
#[derive(Debug, Clone)]
pub struct Packed {
    pub path: PathBuf,
    /// 文件大小（字节）。
    pub bytes: u64,
    pub files: usize,
    pub tensors: usize,
    pub tensor_bytes: u64,
    pub decoders: usize,
    pub decoder_bytes: u64,
    /// 只给解码器用、已在解码器中的张量个数（不另存）。
    pub absorbed: usize,
}

/// 由 Hugging Face 模型目录生成模型包：`load` 是模型 crate 的普通加载函数（经 [`Source`]
/// 读一切），按它实际读过的内容写进 `output`。`kind` 记在清单里，加载时用来核对。
pub fn pack<T>(
    directory: &Path,
    output: &Path,
    kind: &str,
    load: impl FnOnce(&Source) -> Result<T, String>,
) -> Result<Packed, String> {
    if !directory.is_dir() {
        return Err(format!("{} 不是模型目录", directory.display()));
    }
    let recorder = Arc::new(Recorder::default());
    let source = Source::recording(directory, Arc::clone(&recorder));
    drop(load(&source)?);
    drop(source);
    let recorder = Arc::try_unwrap(recorder)
        .map_err(|_| "加载的模型仍在使用权重，无法生成模型包".to_string())?;
    write(Some(directory), output, kind, recorder.into_plan())
}

/// 由已有的内容组装模型包：`files` 为（包中的文件名，内容），`decoders` 为（组名，前缀，
/// `.nncossllm` 编码的解码器），格式取自解码器的头部。例如把训练出的解码器与分词器装成对话
/// 模型的包，或者改写包中的解码器后另存。
pub fn assemble<'a>(
    output: &Path,
    kind: &str,
    files: Vec<(String, Content<'a>)>,
    decoders: Vec<(String, String, Content<'a>)>,
) -> Result<Packed, String> {
    let mut plan = Plan {
        files: BTreeMap::new(),
        tensors: BTreeSet::new(),
        absorbed: 0,
        decoders: BTreeMap::new(),
    };
    for (name, content) in files {
        check_name(&name)?;
        plan.files.insert(name, content);
    }
    for (key, prefix, content) in decoders {
        check_name(&key)?;
        plan.decoders.insert((key, prefix), content);
    }
    write(None, output, kind, plan)
}

/// 写出时清单中一组权重的内容。
#[derive(Default)]
struct GroupManifest {
    tensors: BTreeMap<String, Value>,
    decoders: BTreeMap<String, Value>,
}

enum Item<'a> {
    Content(Content<'a>),
    Tensor(String, String),
}

/// 数着写出字节数的写入器。
struct Counted<W> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = self.inner.write(bytes)?;
        self.written += count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// 排布并写出模型包：文件、各组的张量、各组的解码器，每项按 64 字节对齐。先写到
/// `<输出>.partial`，成功后改名并重新打开检查；失败时删除未写完的文件。
fn write(
    directory: Option<&Path>,
    output: &Path,
    kind: &str,
    plan: Plan,
) -> Result<Packed, String> {
    if kind.is_empty() {
        return Err("模型包的种类不能为空".into());
    }
    let plain = directory.map(Source::open).transpose()?;
    let mut weights: BTreeMap<String, Weights> = BTreeMap::new();
    for (key, _) in &plan.tensors {
        if !weights.contains_key(key) {
            let plain = plain.as_ref().ok_or("只有从模型目录生成时才能保存张量")?;
            weights.insert(key.clone(), plain.weights(key)?);
        }
    }

    let mut offset = 0u64;
    let mut place = |length: u64| {
        let at = align(offset);
        offset = at + length;
        at
    };
    let mut summary = Packed {
        path: output.to_path_buf(),
        bytes: 0,
        files: plan.files.len(),
        tensors: plan.tensors.len(),
        tensor_bytes: 0,
        decoders: plan.decoders.len(),
        decoder_bytes: 0,
        absorbed: plan.absorbed,
    };
    let mut items: Vec<(u64, Item)> = Vec::new();
    let mut files = BTreeMap::new();
    // 键按字母顺序写，清单与 serde_json 是否保持插入顺序无关。
    let mut groups: BTreeMap<String, GroupManifest> = BTreeMap::new();
    for (name, content) in plan.files {
        let length = content.length()?;
        let at = place(length);
        files.insert(name, json!({"length": length, "offset": at}));
        items.push((at, Item::Content(content)));
    }
    for (key, name) in plan.tensors {
        let info = weights[&key].info(&name)?;
        let at = place(info.bytes as u64);
        groups.entry(key.clone()).or_default().tensors.insert(
            name.clone(),
            json!({"dtype": info.dtype.name(), "length": info.bytes, "offset": at, "shape": info.shape}),
        );
        summary.tensor_bytes += info.bytes as u64;
        items.push((at, Item::Tensor(key, name)));
    }
    for ((key, prefix), content) in plan.decoders {
        let format = content
            .decoder_format()
            .map_err(|error| format!("{key} 中的解码器 {prefix}：{error}"))?;
        let length = content.length()?;
        let at = place(length);
        groups.entry(key).or_default().decoders.insert(
            prefix,
            json!({"length": length, "offset": at, "precision": format}),
        );
        summary.decoder_bytes += length;
        items.push((at, Item::Content(content)));
    }
    let groups: serde_json::Map<String, Value> = groups
        .into_iter()
        .map(|(key, group)| {
            let GroupManifest { tensors, decoders } = group;
            (key, json!({"decoders": decoders, "tensors": tensors}))
        })
        .collect();
    let manifest = json!({
        "files": files,
        "format": FORMAT,
        "kind": kind,
        "version": VERSION,
        "weights": groups,
    })
    .to_string();

    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("创建 {} 失败：{error}", parent.display()))?;
    }
    let partial = PathBuf::from(format!("{}.partial", output.display()));
    let result = write_items(&partial, &manifest, items, &weights).and_then(|bytes| {
        std::fs::rename(&partial, output)
            .map_err(|error| format!("写入 {} 失败：{error}", output.display()))?;
        Ok(bytes)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    summary.bytes = result?;
    Package::open(output)?;
    Ok(summary)
}

fn write_items(
    partial: &Path,
    manifest: &str,
    items: Vec<(u64, Item)>,
    weights: &BTreeMap<String, Weights>,
) -> Result<u64, String> {
    let fail = |error: std::io::Error| format!("写入 {} 失败：{error}", partial.display());
    let manifest_length = u32::try_from(manifest.len()).map_err(|_| "模型包的清单过长")?;
    let file = File::create(partial).map_err(fail)?;
    let mut out = Counted {
        inner: BufWriter::with_capacity(CHUNK, file),
        written: 0,
    };
    let zeros = [0u8; ALIGN as usize];
    let pad = |out: &mut Counted<BufWriter<File>>, to: u64| {
        out.write_all(&zeros[..(to - out.written) as usize])
            .map_err(fail)
    };
    out.write_all(MAGIC).map_err(fail)?;
    out.write_all(&VERSION.to_le_bytes()).map_err(fail)?;
    out.write_all(&manifest_length.to_le_bytes())
        .map_err(fail)?;
    out.write_all(manifest.as_bytes()).map_err(fail)?;
    let data = align(out.written);
    pad(&mut out, data)?;
    for (at, item) in items {
        pad(&mut out, data + at)?;
        match item {
            Item::Tensor(key, name) => {
                let (_, bytes) = weights[&key].raw(&name)?;
                out.write_all(&bytes).map_err(fail)?;
            }
            Item::Content(content) => {
                let length = content.length()?;
                content.write_to(&mut out)?;
                if out.written != data + at + length {
                    return Err(format!(
                        "写入 {} 时内容的长度与预先给出的 {length} 字节不符",
                        partial.display()
                    ));
                }
            }
        }
    }
    out.flush().map_err(fail)?;
    Ok(out.written)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::decoder::{DecoderShape, build_causal_lm};
    use nncoss_llm::Session;

    const CONFIG: &str = r#"{"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "rms_norm_eps": 1e-6, "rope_theta": 10000, "vocab_size": 16}"#;

    /// 一个很小的 Qwen3 结构的 Hugging Face 目录：解码器（f32）、共享的 lm_head 与一个另外用的
    /// 张量（bf16）。
    pub(crate) fn model_directory(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        std::fs::write(dir.join("unused.txt"), "不会进包").unwrap();
        let mut tensors: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![16, 8]),
            ("model.norm.weight".into(), vec![8]),
            ("lm_head.weight".into(), vec![16, 8]),
        ];
        for layer in 0..2 {
            for (name, shape) in [
                ("input_layernorm.weight", vec![8]),
                ("post_attention_layernorm.weight", vec![8]),
                ("self_attn.q_proj.weight", vec![8, 8]),
                ("self_attn.k_proj.weight", vec![4, 8]),
                ("self_attn.v_proj.weight", vec![4, 8]),
                ("self_attn.o_proj.weight", vec![8, 8]),
                ("self_attn.q_norm.weight", vec![4]),
                ("self_attn.k_norm.weight", vec![4]),
                ("mlp.gate_proj.weight", vec![16, 8]),
                ("mlp.up_proj.weight", vec![16, 8]),
                ("mlp.down_proj.weight", vec![8, 16]),
            ] {
                tensors.push((format!("model.layers.{layer}.{name}"), shape));
            }
        }
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut seed = 1u32;
        for (name, shape) in &tensors {
            let count: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..count {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                data.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                name.clone(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let start = data.len();
        for value in [1.0f32, -2.0, 0.5, 3.0, -0.25, 8.0] {
            data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        header.insert(
            "extra.weight".into(),
            json!({"dtype": "BF16", "shape": [2, 3], "data_offsets": [start, data.len()]}),
        );
        crate::safetensors::tests::write(
            &dir.join("model.safetensors"),
            &Value::Object(header).to_string(),
            &data,
        );
    }

    /// 模型 crate 的加载函数：配置、解码器与另外用的张量都经 Source 读。
    fn load(source: &Source, precision: WritePrecision) -> Result<(Model, Vec<f32>), String> {
        source.expect_kind("test")?;
        let shape = DecoderShape::from_hf(&source.json("config.json")?)?;
        let weights = source.weights("model.safetensors")?;
        let model = build_causal_lm(
            &weights.scope("model"),
            &weights.scope(""),
            "lm_head.weight",
            &shape,
            true,
            32,
            precision,
        )?;
        Ok((model, weights.tensor("extra.weight", &[2, 3])?))
    }

    fn logits(model: Model) -> Vec<f32> {
        let mut session = Session::new(Arc::new(model), 0).unwrap();
        session.prefill(&[1, 5, 9, 2]).unwrap();
        session.last_logits().unwrap().to_vec()
    }

    #[test]
    fn packages_hold_what_the_loader_reads_and_load_identically() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tmp"))
            .join(format!("nncoss-nn-package-{}", std::process::id()));
        let dir = root.join("Tiny-Model");
        model_directory(&dir);
        for precision in [WritePrecision::F32, WritePrecision::Int8] {
            let output = dir.join(format!("tiny-{}.nncoss", precision_name(precision)));
            let packed = pack(&dir, &output, "test", |source| load(source, precision)).unwrap();
            // 只有读过的文件与张量：解码器的 2×11 个张量、norm 与嵌入都在解码器里，共享时不读的
            // lm_head 与没有读过的文件不进包。
            assert_eq!((packed.files, packed.tensors, packed.decoders), (1, 1, 1));
            assert_eq!(packed.absorbed, 2 * 11 + 2);
            assert_eq!(packed.bytes, std::fs::metadata(&output).unwrap().len());

            let package = Package::open(&output).unwrap();
            assert_eq!(package.kind(), "test");
            assert_eq!(package.files().collect::<Vec<_>>(), ["config.json"]);
            let (from_dir, extra) = load(&Source::open(&dir).unwrap(), precision).unwrap();
            let (from_package, packed_extra) =
                load(&Source::open(&output).unwrap(), precision).unwrap();
            assert_eq!(packed_extra, extra);
            assert_eq!(extra, [1.0, -2.0, 0.5, 3.0, -0.25, 8.0]);
            assert_eq!(logits(from_package), logits(from_dir), "{precision:?}");
        }
        // 精度不同、种类不同时拒绝。
        let int8 = Source::open(&dir.join("tiny-int8.nncoss")).unwrap();
        let error = load(&int8, WritePrecision::F32).err().unwrap();
        assert!(error.contains("不能按 f32 加载"), "{error}");
        assert!(int8.expect_kind("asr").is_err());
        assert!(int8.read("unused.txt").is_err());
        assert_eq!(find(&root, "test").len(), 2);
        assert!(find(&root, "asr").is_empty());
        // 同样的输入生成同样的文件。
        let again = root.join("again.nncoss");
        pack(&dir, &again, "test", |source| {
            load(source, WritePrecision::Int8)
        })
        .unwrap();
        assert_eq!(
            std::fs::read(&again).unwrap(),
            std::fs::read(dir.join("tiny-int8.nncoss")).unwrap()
        );
        // 损坏的文件。
        let bytes = std::fs::read(&again).unwrap();
        let broken = root.join("broken.nncoss");
        for (index, damaged) in [
            b"NOTAPKG\0".to_vec(),
            [&bytes[..8], &2u32.to_le_bytes()[..], &bytes[12..]].concat(),
            bytes[..bytes.len() - 1].to_vec(),
        ]
        .into_iter()
        .enumerate()
        {
            std::fs::write(
                &broken,
                if index == 0 {
                    [&damaged[..], &bytes[8..]].concat()
                } else {
                    damaged
                },
            )
            .unwrap();
            assert!(
                Source::open(&broken)
                    .and_then(|source| load(&source, WritePrecision::Int8).map(|_| ()))
                    .is_err(),
                "{index}"
            );
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
