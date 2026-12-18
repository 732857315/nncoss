//! 读入任意格式的音频：WAV 直接解析；其他格式（MP3、M4A、FLAC、OGG、AIFF 等）交给系统的
//! 转换程序——ffmpeg（各平台），或 macOS 自带的 afconvert——转成 WAV 后再解析。

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::wav::{Audio, decode_wav};

/// 外部转换程序的最大输出 WAV 大小（128 MiB）与最长执行时间（60 秒）。
const MAX_CONVERTED_WAV_BYTES: usize = 128 * 1024 * 1024;
const CONVERT_TIMEOUT: Duration = Duration::from_secs(60);
/// 限制单次 ffmpeg 解码的最长音频时长（30 分钟），防小压缩文件展开为数 GB PCM。
const MAX_AUDIO_DURATION_SECS: &str = "1800";

/// 在 PATH 中查找可执行文件（Windows 上补充 `.exe`）。
pub(crate) fn find_program(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths).find_map(|directory| {
        let direct = directory.join(name);
        if direct.is_file() {
            return Some(direct);
        }
        #[cfg(windows)]
        {
            let exe = directory.join(format!("{name}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
        None
    })
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// 读入音频文件。`scratch` 是转换时放临时文件的目录（afconvert 需要输出文件）。
pub fn read_audio(path: &Path, scratch: &Path) -> Result<Audio, String> {
    let bytes =
        std::fs::read(path).map_err(|error| format!("读取 {} 失败：{error}", path.display()))?;
    if is_wav(&bytes) {
        return decode_wav(&bytes).map_err(|error| format!("{}：{error}", path.display()));
    }
    convert(path, scratch).map_err(|error| format!("{}：{error}", path.display()))
}

/// 解码内存中的音频（例如网页上传的文件）。非 WAV 时先以 `create_new` 写到 `scratch` 下再转换。
pub fn decode_audio(bytes: &[u8], scratch: &Path) -> Result<Audio, String> {
    if is_wav(bytes) {
        return decode_wav(bytes);
    }
    let path = write_temp_exclusive(scratch, "input", bytes)?;
    let result = convert(&path, scratch);
    let _ = std::fs::remove_file(&path);
    result
}

fn temporary(scratch: &Path, kind: &str) -> Result<PathBuf, String> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(scratch)
        .map_err(|error| format!("创建 {} 失败：{error}", scratch.display()))?;
    let index = COUNTER.fetch_add(1, Ordering::Relaxed);
    Ok(scratch.join(format!(
        "nncoss-audio-{}-{index}-{kind}",
        std::process::id()
    )))
}

fn write_temp_exclusive(scratch: &Path, kind: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    for _ in 0..16 {
        let path = temporary(scratch, kind)?;
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                file.write_all(bytes)
                    .map_err(|error| format!("写入 {} 失败：{error}", path.display()))?;
                return Ok(path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("创建 {} 失败：{error}", path.display())),
        }
    }
    Err("无法创建唯一临时音频文件".into())
}

fn wait_with_timeout(
    child: &mut Child,
    timeout: Duration,
) -> Result<std::process::ExitStatus, String> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("音频转换超时（超过 {} 秒）", timeout.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("等待音频转换进程失败：{error}"));
            }
        }
    }
}

fn convert(path: &Path, scratch: &Path) -> Result<Audio, String> {
    if let Some(ffmpeg) = find_program("ffmpeg") {
        let mut child = Command::new(ffmpeg)
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
            ])
            .arg(path)
            .args([
                "-t",
                MAX_AUDIO_DURATION_SECS,
                "-f",
                "wav",
                "-acodec",
                "pcm_s16le",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| format!("运行 ffmpeg 失败：{error}"))?;
        let mut stdout = child.stdout.take().ok_or("无法读取 ffmpeg 输出")?;
        let mut stderr = child.stderr.take().ok_or("无法读取 ffmpeg 错误输出")?;
        let err_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = (&mut stderr).take(16 * 1024).read_to_end(&mut buf);
            buf
        });
        let out_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let mut limited = (&mut stdout).take((MAX_CONVERTED_WAV_BYTES + 1) as u64);
            limited.read_to_end(&mut buf).map(|_| buf)
        });
        let status = wait_with_timeout(&mut child, CONVERT_TIMEOUT)?;
        let out_bytes = out_reader
            .join()
            .map_err(|_| "读取 ffmpeg 输出线程异常".to_string())?
            .map_err(|error| format!("读取 ffmpeg 输出失败：{error}"))?;
        let err_bytes = err_reader.join().unwrap_or_default();
        if out_bytes.len() > MAX_CONVERTED_WAV_BYTES {
            return Err("ffmpeg 解码后的音频超过 128 MiB 上限".into());
        }
        if !status.success() {
            return Err(format!(
                "ffmpeg 无法解码：{}",
                String::from_utf8_lossy(&err_bytes).trim()
            ));
        }
        return decode_wav(&out_bytes);
    }
    if let Some(afconvert) = find_program("afconvert") {
        let out = temporary(scratch, "converted.wav")?;
        let mut child = Command::new(afconvert)
            .args(["-f", "WAVE", "-d", "LEI16"])
            .arg(path)
            .arg(&out)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("运行 afconvert 失败：{error}"))?;
        let result = match wait_with_timeout(&mut child, CONVERT_TIMEOUT) {
            Ok(status) if status.success() => match std::fs::metadata(&out) {
                Ok(meta) if meta.len() > MAX_CONVERTED_WAV_BYTES as u64 => {
                    Err("afconvert 解码后的音频超过 128 MiB 上限".into())
                }
                Ok(_) => std::fs::read(&out)
                    .map_err(|error| format!("读取转换结果失败：{error}"))
                    .and_then(|bytes| decode_wav(&bytes)),
                Err(error) => Err(format!("读取转换结果信息失败：{error}")),
            },
            Ok(_) => Err("afconvert 无法解码这个文件".into()),
            Err(error) => Err(error),
        };
        let _ = std::fs::remove_file(&out);
        return result;
    }
    Err("不是 WAV 文件；其他格式需要安装 ffmpeg（macOS 自带的 afconvert 也可以）".into())
}
