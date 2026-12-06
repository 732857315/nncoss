//! 模型包与权重文件的存放处：按位置读字节。原生平台上是文件；WASM 中没有文件系统，由宿主
//! 按位置提供字节（见 nncoss-runtime 的宿主读取接口）；也可以整个放在内存里。模型包、
//! safetensors 与预先转换的解码器都经它读，加载代码不关心字节来自哪里。

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// 可以按位置读的字节序列。
pub trait Storage: Send + Sync {
    /// 总字节数。
    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 从 `offset` 起读满 `buffer`；超出末尾时报错。
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), String>;

    /// 用于消息的名字（例如文件路径）。
    fn name(&self) -> &Path;

    /// 读出 [offset, offset + length)。
    fn read_vec(&self, offset: u64, length: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| format!("{}：内存不足（{length} 字节）", self.name().display()))?;
        bytes.resize(length, 0);
        self.read_at(offset, &mut bytes)?;
        Ok(bytes)
    }
}

/// 检查 [offset, offset + length) 在 `total` 之内。
pub fn check_range(name: &Path, total: u64, offset: u64, length: usize) -> Result<(), String> {
    match offset.checked_add(length as u64) {
        Some(end) if end <= total => Ok(()),
        _ => Err(format!(
            "{}：读取范围 {offset}+{length} 超出 {total} 字节",
            name.display()
        )),
    }
}

/// 文件。
pub struct FileStorage {
    path: PathBuf,
    file: Mutex<File>,
    length: u64,
}

impl FileStorage {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|error| format!("{}：{error}", path.display()))?;
        let length = file
            .metadata()
            .map_err(|error| format!("{}：{error}", path.display()))?
            .len();
        Ok(Self {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            length,
        })
    }
}

impl Storage for FileStorage {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), String> {
        check_range(&self.path, self.length, offset, buffer.len())?;
        let mut file = self.file.lock().unwrap_or_else(|error| error.into_inner());
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(buffer))
            .map_err(|error| format!("读取 {} 失败：{error}", self.path.display()))
    }

    fn name(&self) -> &Path {
        &self.path
    }
}

/// 内存中的字节。
pub struct MemoryStorage {
    name: PathBuf,
    bytes: Vec<u8>,
}

impl MemoryStorage {
    pub fn new(name: &str, bytes: Vec<u8>) -> Self {
        Self {
            name: PathBuf::from(name),
            bytes,
        }
    }
}

impl Storage for MemoryStorage {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<(), String> {
        check_range(&self.name, self.len(), offset, buffer.len())?;
        let start = offset as usize;
        buffer.copy_from_slice(&self.bytes[start..start + buffer.len()]);
        Ok(())
    }

    fn name(&self) -> &Path {
        &self.name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_storage_reads_inside_its_bytes() {
        let storage = MemoryStorage::new("内存", (0u8..10).collect());
        assert_eq!(storage.len(), 10);
        assert_eq!(storage.read_vec(3, 4).unwrap(), [3, 4, 5, 6]);
        assert!(storage.read_vec(8, 3).is_err());
        assert!(storage.read_vec(u64::MAX, 1).is_err());
        assert_eq!(storage.read_vec(10, 0).unwrap(), Vec::<u8>::new());
    }
}
