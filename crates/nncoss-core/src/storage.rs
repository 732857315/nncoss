//! 模型包与权重文件的统一随机读抽象（原生文件、内存切片、WASM 宿主回调共用）。

use std::fs::File;
#[cfg(not(any(unix, windows)))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(all(unix, target_pointer_width = "64"))]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(not(any(unix, windows)))]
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

/// Synchronous Windows file handles serialize requests even for different
/// offsets. Reopen the *same file object* (not its path) for large model
/// pages, so concurrent workers never race on a shared seek position.
#[cfg(windows)]
struct PageReaders {
    handles: Vec<File>,
    next: std::sync::atomic::AtomicUsize,
}

#[cfg(windows)]
impl PageReaders {
    fn new(file: File, length: u64) -> Self {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn ReOpenFile(original: RawHandle, access: u32, sharing: u32, flags: u32) -> RawHandle;
        }
        let mut handles = vec![file];
        if length >= (64 << 20) {
            // Independent handles for queued reads. Sharing flags match File::open.
            const GENERIC_READ: u32 = 0x8000_0000;
            const SHARE_READ_WRITE_DELETE: u32 = 7;
            const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
            let count = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(8);
            for _ in 1..count {
                // SAFETY: the source handle remains live while reopening.
                let handle = unsafe {
                    ReOpenFile(
                        handles[0].as_raw_handle(),
                        GENERIC_READ,
                        SHARE_READ_WRITE_DELETE,
                        FILE_FLAG_RANDOM_ACCESS,
                    )
                };
                if handle as isize == -1 || handle.is_null() {
                    break;
                }
                // SAFETY: every successful ReOpenFile returns a new owned handle.
                handles.push(unsafe { File::from_raw_handle(handle) });
            }
        }
        Self {
            handles,
            next: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn read_at(&self, mut offset: u64, mut out: &mut [u8]) -> std::io::Result<()> {
        use std::os::windows::fs::FileExt;
        use std::sync::atomic::Ordering;
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.handles.len();
        let file = &self.handles[i];
        while !out.is_empty() {
            match file.seek_read(out, offset) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    offset += n as u64;
                    out = &mut out[n..];
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// 本地文件随机读存储（Unix/macOS 上使用无锁 `pread` 支持多线程零争用并发分页读取）。
pub struct FileStorage {
    path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: Mutex<File>,
    #[cfg(windows)]
    file: PageReaders,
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
            #[cfg(not(any(unix, windows)))]
            file: Mutex::new(file),
            #[cfg(windows)]
            file: PageReaders::new(file, length),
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
        #[cfg(windows)]
        {
            self.file
                .read_at(offset, buffer)
                .map_err(|error| format!("读取 {} 失败：{error}", self.path.display()))
        }
        #[cfg(not(any(unix, windows)))]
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

    #[cfg(windows)]
    #[test]
    fn windows_reads_preserve_file_identity_and_offsets() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("readers-{}.bin", std::process::id()));
        let data: Vec<_> = (0..262144usize).map(|i| (i * 71 + i / 211) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(64 << 20).unwrap();
        drop(file);
        let storage = FileStorage::open(&path).unwrap();
        std::thread::scope(|scope| {
            for lane in 0..12 {
                let storage = &storage;
                let data = &data;
                scope.spawn(move || {
                    for step in 0..32 {
                        let start = (lane * 42791 + step * 7121) % (data.len() - 8192);
                        assert_eq!(
                            storage.read_vec(start as u64, 8192).unwrap(),
                            data[start..start + 8192]
                        );
                    }
                });
            }
        });
        assert!(storage.read_vec(storage.len() - 1, 2).is_err());
        drop(storage);
        std::fs::remove_file(path).unwrap();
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
