//! 用系统自带的命令行播放器播放合成的语音：macOS 的 afplay，Linux 的 paplay、pw-play 或
//! aplay。播放在后台线程中按顺序进行，合成下一句的同时播放上一句。
//!
//! 每段语音先写成 `tmp/speech/` 下的 WAV 文件（相对当前目录，与对话的 `/save` 相同），
//! 播放完即删除。

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::wav::write_wav;

/// 播放用的临时文件目录（相对当前目录）。
pub const SPEECH_DIR: &str = "tmp/speech";

/// 依次尝试的播放器：(程序, 文件名之前的参数)。
const PLAYERS: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
    &[("afplay", &[])]
} else {
    &[("paplay", &[]), ("pw-play", &[]), ("aplay", &["-q"])]
};

/// 在 PATH 中查找可执行文件。
fn find_program(name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|directory| directory.join(name))
        .find(|path| path.is_file())
}

/// 找到可用的播放器：(程序路径, 参数)。
fn find_player() -> Result<(PathBuf, Vec<String>), String> {
    if cfg!(windows) {
        return Err("播放目前支持 macOS（afplay）与 Linux（paplay、pw-play、aplay）；请写成 WAV 文件后自行播放".into());
    }
    PLAYERS
        .iter()
        .find_map(|(name, arguments)| {
            find_program(name).map(|path| {
                (
                    path,
                    arguments.iter().map(|value| value.to_string()).collect(),
                )
            })
        })
        .ok_or_else(|| {
            let names: Vec<&str> = PLAYERS.iter().map(|(name, _)| *name).collect();
            format!(
                "找不到播放器（{}）；请写成 WAV 文件后自行播放",
                names.join("、")
            )
        })
}

struct Clip {
    path: PathBuf,
    generation: u64,
}

struct Shared {
    program: PathBuf,
    arguments: Vec<String>,
    /// stop() 每次加一；排在队列中、属于旧一代的片段直接丢弃。
    generation: AtomicU64,
    /// 已排队但还没有播放完的片段数。
    pending: AtomicUsize,
    current: Mutex<Option<Child>>,
}

/// 后台按顺序播放语音的队列。
pub struct Player {
    shared: Arc<Shared>,
    sender: Option<Sender<Clip>>,
    thread: Option<JoinHandle<()>>,
    directory: PathBuf,
    counter: AtomicU64,
}

impl Player {
    /// 找到系统的播放器并启动后台线程。
    pub fn new() -> Result<Self, String> {
        let (program, arguments) = find_player()?;
        let shared = Arc::new(Shared {
            program,
            arguments,
            generation: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            current: Mutex::new(None),
        });
        let (sender, receiver) = channel();
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("nncoss-speech-player".into())
            .spawn(move || play_queue(&worker, receiver))
            .map_err(|error| format!("无法启动播放线程：{error}"))?;
        Ok(Self {
            shared,
            sender: Some(sender),
            thread: Some(thread),
            directory: PathBuf::from(SPEECH_DIR),
            counter: AtomicU64::new(0),
        })
    }

    /// 播放器程序的名字（例如 afplay）。
    pub fn program(&self) -> String {
        self.shared
            .program
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// 把一段语音排进队列（前面的播放完才开始）。
    pub fn play(&self, samples: &[f32], sample_rate: u32) -> Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.directory)
            .map_err(|error| format!("无法创建 {}：{error}", self.directory.display()))?;
        let index = self.counter.fetch_add(1, Ordering::Relaxed);
        let path = self
            .directory
            .join(format!("nncoss-speech-{}-{index}.wav", std::process::id()));
        write_wav(&path, samples, sample_rate)?;
        let clip = Clip {
            path,
            generation: self.shared.generation.load(Ordering::SeqCst),
        };
        let sender = self.sender.as_ref().ok_or("播放线程已经退出")?;
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        if let Err(error) = sender.send(clip) {
            self.shared.pending.fetch_sub(1, Ordering::SeqCst);
            remove(&error.0.path);
            return Err("播放线程已经退出".into());
        }
        Ok(())
    }

    /// 是否还有没播放完的语音。
    pub fn is_playing(&self) -> bool {
        self.shared.pending.load(Ordering::SeqCst) > 0
    }

    /// 停止正在播放的语音并清空队列。
    pub fn stop(&self) {
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        if let Some(child) = self
            .shared
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            let _ = child.kill();
        }
    }

    /// 等队列中的语音全部播放完。
    pub fn finish(mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop();
            self.sender.take();
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

fn remove(path: &Path) {
    let _ = std::fs::remove_file(path);
}

fn play_queue(shared: &Shared, receiver: Receiver<Clip>) {
    for clip in receiver {
        if clip.generation == shared.generation.load(Ordering::SeqCst) {
            play_clip(shared, &clip);
        }
        remove(&clip.path);
        shared.pending.fetch_sub(1, Ordering::SeqCst);
    }
}

fn play_clip(shared: &Shared, clip: &Clip) {
    let spawned = Command::new(&shared.program)
        .args(&shared.arguments)
        .arg(&clip.path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    let Ok(child) = spawned else {
        return;
    };
    *shared.current.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
    // stop() 可能在启动之前已经发生：此时立即结束。
    if clip.generation != shared.generation.load(Ordering::SeqCst) {
        if let Some(child) = shared
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            let _ = child.kill();
        }
    }
    loop {
        let mut current = shared.current.lock().unwrap_or_else(|e| e.into_inner());
        let finished = match current.as_mut() {
            Some(child) => !matches!(child.try_wait(), Ok(None)),
            None => true,
        };
        if finished {
            current.take();
            return;
        }
        drop(current);
        std::thread::sleep(Duration::from_millis(20));
    }
}
