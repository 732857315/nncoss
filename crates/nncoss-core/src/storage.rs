//! 模型包与权重文件的统一随机读抽象（原生文件、内存切片、WASM 宿主回调共用）。

use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(all(unix, target_pointer_width = "64"))]
use std::os::unix::io::AsRawFd;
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

/// 检查 `[offset, offset + length)` 在 `total` 之内（委托形式化可信微核 `verified::validate_span`，零 64 位溢出）。
pub fn check_range(name: &Path, total: u64, offset: u64, length: usize) -> Result<(), String> {
    if crate::verified::validate_span(offset, length as u64, total, u64::MAX) {
        Ok(())
    } else {
        Err(format!(
            "{}：读取范围 {offset}+{length} 超出 {total} 字节",
            name.display()
        ))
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

    #[cfg(all(unix, target_pointer_width = "64"))]
    fn read_vec(&self, offset: u64, length: usize) -> Result<Vec<u8>, String> {
        unsafe extern "C" {
            fn pread(
                fd: std::ffi::c_int,
                buf: *mut std::ffi::c_void,
                count: usize,
                offset: i64,
            ) -> isize;
        }
        check_range(&self.path, self.length, offset, length)?;
        let mut bytes: Vec<u8> = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| format!("{}：内存不足（{length} 字节）", self.path.display()))?;
        if length == 0 {
            return Ok(bytes);
        }
        // 直接向未初始化容量执行 POSIX pread，省去大页（如 1.9 MB MoE 专家）的冗余 bzero；
        // 仅在验证读满全部 length 字节后才 set_len，保证任何错误路径都不暴露未初始化内存。
        let fd = self.file.as_raw_fd();
        let mut done = 0usize;
        let base = bytes.as_mut_ptr();
        while done < length {
            let cur_off = i64::try_from(offset + done as u64)
                .map_err(|_| format!("读取 {} 失败：偏移溢出", self.path.display()))?;
            let chunk = (length - done).min(0x4000_0000);
            let n = unsafe {
                pread(
                    fd,
                    base.add(done).cast::<std::ffi::c_void>(),
                    chunk,
                    cur_off,
                )
            };
            if n > 0 {
                done += n as usize;
            } else if n == 0 {
                return Err(format!(
                    "读取 {} 失败：提前遇到文件末尾（已读 {done}/{length}）",
                    self.path.display()
                ));
            } else {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("读取 {} 失败：{err}", self.path.display()));
            }
        }
        unsafe { bytes.set_len(length) };
        Ok(bytes)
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

    #[test]
    fn file_storage_read_vec_matches_exact_bytes() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("nncoss-storage-test-{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..4096usize)
            .map(|i| ((i * 37 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &payload).unwrap();
        let storage = FileStorage::open(&path).unwrap();
        assert_eq!(storage.len(), payload.len() as u64);
        assert_eq!(storage.read_vec(0, 0).unwrap(), Vec::<u8>::new());
        assert_eq!(
            storage.read_vec(123, 2048).unwrap(),
            payload[123..123 + 2048]
        );
        assert_eq!(storage.read_vec(0, payload.len()).unwrap(), payload);
        assert!(storage.read_vec(4000, 100).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
