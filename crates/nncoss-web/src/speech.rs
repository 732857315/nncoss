//! 朗读回答（没有 JavaScript）：每个回答下面有一个 `<audio>`，按下播放时浏览器请求
//! `/speech?turn=序号&key=摘要`，服务端用 nncoss-tts 合成整段回答，返回 WAV（支持 Range，
//! Safari 播放音频需要）。语音模型在第一次请求时加载；合成过的语音按摘要缓存最近几段。
//! 摘要由说话人与回答的文字算出：对话清空或换了内容后，旧页面上的链接不会读错。

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

use nncoss_nn::{Device, DeviceOptions};
use nncoss_tts::{TtsModel, Voice, text, wav_bytes};

/// 缓存的语音段数。
const CACHE: usize = 16;

pub struct Speech {
    path: PathBuf,
    voice: Voice,
    /// 刚生成完的回答自动播放（`--speak`）。
    autoplay: bool,
    device: DeviceOptions,
    model: Mutex<Option<TtsModel>>,
    cache: Mutex<VecDeque<(u64, Arc<Vec<u8>>)>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// FNV-1a 64 位摘要。
fn digest(parts: &[&str]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for byte in part.bytes().chain([0]) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

impl Speech {
    /// `path` 为 Qwen3-TTS 的模型包或模型目录（此时不加载，默认在 CPU 上运行）。
    pub fn new(path: &Path, autoplay: bool) -> Self {
        Self::new_on(path, autoplay, DeviceOptions::default())
    }

    /// 同 [`Self::new`]，按 `device` 选择运行设备（与对话模型共享同一 Vulkan GPU）。
    pub fn new_on(path: &Path, autoplay: bool, device: DeviceOptions) -> Self {
        Self {
            path: path.to_path_buf(),
            voice: Voice::default(),
            autoplay,
            device,
            model: Mutex::new(None),
            cache: Mutex::new(VecDeque::new()),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn autoplay(&self) -> bool {
        self.autoplay
    }

    /// 一段回答的摘要（链接中的 key）。
    pub fn key(&self, reply: &str) -> u64 {
        digest(&[&self.voice.speaker, &self.voice.language, reply])
    }

    /// 第 `index` 轮回答的语音地址；回答中没有可以朗读的文字时为 None。
    pub fn source(&self, index: usize, reply: &str) -> Option<String> {
        if text::sentences(&text::speakable(reply)).is_empty() {
            return None;
        }
        Some(format!("/speech?turn={index}&key={:016x}", self.key(reply)))
    }

    /// 回答的 WAV（16 位 PCM）：缓存中有就直接用，否则合成（同一时间只合成一段）。
    pub fn wav(&self, reply: &str) -> Result<Arc<Vec<u8>>, String> {
        self.synthesize_with(reply, &self.voice)
            .map(|(wav, _, _)| wav)
    }

    /// 按指定说话人与语言合成语音，返回 `(WAV 字节, 音频时长秒, 实时率 RTF)`。
    pub fn synthesize_with(
        &self,
        input: &str,
        voice: &Voice,
    ) -> Result<(Arc<Vec<u8>>, f64, f64), String> {
        let speakable = text::speakable(input);
        if text::sentences(&speakable).is_empty() {
            return Err("输入中没有可供朗读的有效文字".into());
        }
        let key = digest(&[&voice.speaker, &voice.language, input]);
        if let Some(wav) = self.cached(key) {
            return Ok((wav, 0.0, 0.0));
        }
        let mut model = lock(&self.model);
        // 等锁的时候别的请求可能已经合成了同一段。
        if let Some(wav) = self.cached(key) {
            return Ok((wav, 0.0, 0.0));
        }
        if model.is_none() {
            let device = Device::open_with(&self.device)?;
            *model = Some(TtsModel::load(&self.path, None)?.on_device(device));
        }
        let model = model.as_ref().expect("刚刚加载");
        let speech = model.synthesize_sentences(
            &speakable,
            voice,
            &model.default_sampling(),
            &AtomicBool::new(false),
            |_| true,
        )?;
        let duration = speech.duration().as_secs_f64();
        let rtf = speech.real_time_factor();
        let wav = Arc::new(wav_bytes(&speech.samples, speech.sample_rate));
        let mut cache = lock(&self.cache);
        if cache.len() == CACHE {
            cache.pop_front();
        }
        cache.push_back((key, Arc::clone(&wav)));
        Ok((wav, duration, rtf))
    }

    fn cached(&self, key: u64) -> Option<Arc<Vec<u8>>> {
        lock(&self.cache)
            .iter()
            .find(|(cached, _)| *cached == key)
            .map(|(_, wav)| Arc::clone(wav))
    }
}

/// `Range: bytes=…` 中的第一段，返回闭区间 `[开始, 结束]`；无法满足时 Err。
/// 支持 `a-b`、`a-` 与 `-n`（最后 n 个字节）。
pub fn byte_range(header: &str, total: usize) -> Result<(usize, usize), ()> {
    let spec = header.trim().strip_prefix("bytes=").ok_or(())?;
    let first = spec.split(',').next().ok_or(())?.trim();
    let (start, end) = first.split_once('-').ok_or(())?;
    let number = |text: &str| text.trim().parse::<usize>().map_err(|_| ());
    if total == 0 {
        return Err(());
    }
    let (start, end) = match (start.trim().is_empty(), end.trim().is_empty()) {
        (true, true) => return Err(()),
        (true, false) => {
            let suffix = number(end)?;
            if suffix == 0 {
                return Err(());
            }
            (total.saturating_sub(suffix), total - 1)
        }
        (false, true) => (number(start)?, total - 1),
        (false, false) => (number(start)?, number(end)?.min(total - 1)),
    };
    if start > end || start >= total {
        return Err(());
    }
    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_ranges_follow_rfc_9110() {
        assert_eq!(byte_range("bytes=0-1", 10), Ok((0, 1)));
        assert_eq!(byte_range("bytes=4-", 10), Ok((4, 9)));
        assert_eq!(byte_range("bytes=-3", 10), Ok((7, 9)));
        assert_eq!(byte_range("bytes=-30", 10), Ok((0, 9)));
        assert_eq!(byte_range("bytes=2-100", 10), Ok((2, 9)));
        assert_eq!(byte_range("bytes=0-0, 5-6", 10), Ok((0, 0)));
        for bad in [
            "bytes=10-",
            "bytes=5-2",
            "bytes=-0",
            "bytes=-",
            "items=0-1",
            "bytes=a-b",
        ] {
            assert_eq!(byte_range(bad, 10), Err(()), "{bad}");
        }
        assert_eq!(byte_range("bytes=0-", 0), Err(()));
    }

    #[test]
    fn sources_change_with_the_reply_and_skip_unspeakable_ones() {
        let speech = Speech::new(Path::new("model/none"), false);
        let first = speech.source(0, "你好。").unwrap();
        assert!(first.starts_with("/speech?turn=0&key="));
        assert_ne!(first, speech.source(0, "再见。").unwrap());
        assert_eq!(speech.source(1, "```\ncode\n```"), None);
    }
}
