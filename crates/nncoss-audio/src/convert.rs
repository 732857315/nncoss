//! 读入任意格式的音频：WAV 直接解析；其他格式（MP3、M4A、FLAC、OGG、AIFF 等）交给系统的
//! 转换程序——ffmpeg（各平台），或 macOS 自带的 afconvert——转成 WAV 后再解析。

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::wav::{Audio, decode_wav};

/// 在 PATH 中查找可执行文件。
pub(crate) fn find_program(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|directory| directory.join(name))
        .find(|path| path.is_file())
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

/// 解码内存中的音频（例如网页上传的文件）。非 WAV 时先写到 `scratch` 下再转换。
pub fn decode_audio(bytes: &[u8], scratch: &Path) -> Result<Audio, String> {
    if is_wav(bytes) {
        return decode_wav(bytes);
    }
    let path = temporary(scratch, "input")?;
    std::fs::write(&path, bytes)
        .map_err(|error| format!("写入 {} 失败：{error}", path.display()))?;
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

fn convert(path: &Path, scratch: &Path) -> Result<Audio, String> {
    if let Some(ffmpeg) = find_program("ffmpeg") {
        let output = Command::new(ffmpeg)
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(path)
            .args(["-f", "wav", "-acodec", "pcm_s16le", "-"])
            .stdin(Stdio::null())
            .output()
            .map_err(|error| format!("运行 ffmpeg 失败：{error}"))?;
        if !output.status.success() {
            return Err(format!(
                "ffmpeg 无法解码：{}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        return decode_wav(&output.stdout);
    }
    if let Some(afconvert) = find_program("afconvert") {
        let out = temporary(scratch, "converted.wav")?;
        let status = Command::new(afconvert)
            .args(["-f", "WAVE", "-d", "LEI16"])
            .arg(path)
            .arg(&out)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|error| format!("运行 afconvert 失败：{error}"))?;
        let result = if status.success() {
            std::fs::read(&out)
                .map_err(|error| format!("读取转换结果失败：{error}"))
                .and_then(|bytes| decode_wav(&bytes))
        } else {
            Err("afconvert 无法解码这个文件".into())
        };
        let _ = std::fs::remove_file(&out);
        return result;
    }
    Err("不是 WAV 文件；其他格式需要安装 ffmpeg（macOS 自带的 afconvert 也可以）".into())
}
