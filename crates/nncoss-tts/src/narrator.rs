//! 对话界面的朗读：后台线程按句合成回答并播放，新的回答或 [`Narrator::stop`] 打断上一段。
//!
//! 模型在第一次朗读时才加载（约数秒），不阻塞界面；出错时记下，由界面用
//! [`Narrator::take_error`] 取走显示。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nncoss_nn::{Device, DeviceOptions, Source};

use crate::{KIND, Player, TalkerConfig, TtsModel, Voice, text};

struct Job {
    text: String,
    voice: Voice,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct Shared {
    /// 当前朗读的取消标记；与“检查取消后排进播放队列”互斥，避免打断后仍播放旧的一句。
    current: Mutex<Option<Arc<AtomicBool>>>,
    error: Mutex<Option<String>>,
    /// 排队中与正在处理（加载模型或合成）的朗读个数。
    queued: AtomicUsize,
    loaded: AtomicBool,
}

pub struct Narrator {
    path: PathBuf,
    config: TalkerConfig,
    voice: Voice,
    player: Arc<Player>,
    shared: Arc<Shared>,
    jobs: Option<Sender<Job>>,
}

impl Narrator {
    /// 检查模型（目录或模型包）与播放器并启动后台线程（模型此时还不加载，默认在 CPU 上运行）。
    pub fn new(path: &Path) -> Result<Self, String> {
        Self::new_on(path, DeviceOptions::default())
    }

    /// 同 [`Self::new`]，按 `device` 选择运行设备（GPU 与对话模型共用同一 Vulkan 设备）。
    pub fn new_on(path: &Path, device: DeviceOptions) -> Result<Self, String> {
        let source = Source::open(path)?;
        source.expect_kind(KIND)?;
        let config = TalkerConfig::load(&source)?;
        let player = Arc::new(Player::new()?);
        let shared = Arc::new(Shared::default());
        let (jobs, receiver) = channel();
        let worker = Worker {
            source,
            device,
            player: Arc::clone(&player),
            shared: Arc::clone(&shared),
            model: None,
        };
        std::thread::Builder::new()
            .name("nncoss-narrator".into())
            .spawn(move || worker.run(receiver))
            .map_err(|error| format!("无法启动朗读线程：{error}"))?;
        Ok(Self {
            path: path.to_path_buf(),
            config,
            voice: Voice::default(),
            player,
            shared,
            jobs: Some(jobs),
        })
    }

    /// 模型目录或模型包的路径。
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn voice(&self) -> &Voice {
        &self.voice
    }

    /// 可选的说话人。
    pub fn speakers(&self) -> Vec<String> {
        self.config.speakers.keys().cloned().collect()
    }

    /// 换说话人（不区分大小写），返回规范的名字。
    pub fn set_speaker(&mut self, speaker: &str) -> Result<String, String> {
        let name = speaker.trim().to_lowercase();
        self.config.voice_codes(Some(&name), &self.voice.language)?;
        self.voice.speaker = name.clone();
        Ok(name)
    }

    /// 朗读一段 Markdown 回答（略去代码块等，见 [`text::speakable`]），先打断正在朗读的。
    pub fn speak(&self, markdown: &str) {
        let text = text::speakable(markdown);
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut current = lock(&self.shared.current);
            if let Some(previous) = current.replace(Arc::clone(&cancel)) {
                previous.store(true, Ordering::SeqCst);
            }
            self.player.stop();
        }
        if text::sentences(&text).is_empty() {
            return;
        }
        if let Some(jobs) = &self.jobs {
            self.shared.queued.fetch_add(1, Ordering::SeqCst);
            let job = Job {
                text,
                voice: self.voice.clone(),
                cancel,
            };
            if jobs.send(job).is_err() {
                self.shared.queued.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }

    /// 停止合成与播放。
    pub fn stop(&self) {
        let mut current = lock(&self.shared.current);
        if let Some(previous) = current.take() {
            previous.store(true, Ordering::SeqCst);
        }
        self.player.stop();
    }

    /// 正在加载、合成或播放（或者还有排队的朗读）。
    pub fn is_active(&self) -> bool {
        self.shared.queued.load(Ordering::SeqCst) > 0 || self.player.is_playing()
    }

    /// 等当前的朗读合成并播放完。
    pub fn wait(&self) {
        while self.is_active() {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// 模型是否已经加载。
    pub fn is_loaded(&self) -> bool {
        self.shared.loaded.load(Ordering::SeqCst)
    }

    /// 后台出现的错误（取走后清空）。
    pub fn take_error(&self) -> Option<String> {
        lock(&self.shared.error).take()
    }
}

impl Drop for Narrator {
    /// 停止合成与播放。后台线程做完手头的一步（一帧、加载或解码）后自行退出，这里不等它，
    /// 以免退出界面时卡住几秒。
    fn drop(&mut self) {
        self.stop();
        self.jobs.take();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

struct Worker {
    source: Source,
    device: DeviceOptions,
    player: Arc<Player>,
    shared: Arc<Shared>,
    model: Option<TtsModel>,
}

impl Worker {
    fn run(mut self, jobs: Receiver<Job>) {
        for job in jobs {
            if !job.cancel.load(Ordering::SeqCst) {
                if let Err(error) = self.speak(&job) {
                    *lock(&self.shared.error) = Some(error);
                }
            }
            self.shared.queued.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn speak(&mut self, job: &Job) -> Result<(), String> {
        if self.model.is_none() {
            let device = Device::open_with(&self.device)?;
            self.model = Some(TtsModel::from_source(&self.source, None)?.on_device(device));
            self.shared.loaded.store(true, Ordering::SeqCst);
        }
        let model = self.model.as_ref().expect("刚刚加载");
        let mut failure = None;
        model.synthesize_sentences(
            &job.text,
            &job.voice,
            &model.default_sampling(),
            &job.cancel,
            |spoken| {
                let _current = lock(&self.shared.current);
                if job.cancel.load(Ordering::SeqCst) {
                    return false;
                }
                if let Err(error) = self
                    .player
                    .play(&spoken.speech.samples, spoken.speech.sample_rate)
                {
                    failure = Some(error);
                    return false;
                }
                true
            },
        )?;
        failure.map_or(Ok(()), Err)
    }
}
