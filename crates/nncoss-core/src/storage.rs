//! 模型包与权重文件的统一随机读抽象（原生文件、内存切片、WASM 宿主回调共用）。

use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
#[cfg(not(unix))]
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

    /// 用于错误消息的来源名（例如文件路径）。
    fn name(&self) -> &Path;

    /// 读出 `[offset, offset + length)`。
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

/// 检查 `[offset, offset + length)` 在 `total` 之内。
pub fn check_range(name: &Path, total: u64, offset: u64, length: usize) -> Result<(), String> {
    match offset.checked_add(length as u64) {
        Some(end) if end <= total => Ok(()),
        _ => Err(format!(
            "{}：读取范围 {offset}+{length} 超出 {total} 字节",
            name.display()
        )),
    }
}

/// 本地文件随机读存储（Unix/macOS 上使用无锁 `pread` 支持多线程零争用并发分页读取）。
pub struct FileStorage {
    path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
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
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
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
        #[cfg(unix)]
        {
            self.file
                .read_exact_at(buffer, offset)
                .map_err(|error| format!("读取 {} 失败：{error}", self.path.display()))
        }
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock().unwrap_or_else(|error| error.into_inner());
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.read_exact(buffer))
                .map_err(|error| format!("读取 {} 失败：{error}", self.path.display()))
        }
    }

    fn name(&self) -> &Path {
        &self.path
    }
}

/// 内存字节随机读存储。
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
