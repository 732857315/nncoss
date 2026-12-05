//! nncoss-audio：语音模型共用的音频部件。
//!
//! - [`wav`]：读 WAV（8／16／24／32 位整数与 32／64 位浮点 PCM，多声道混成单声道），写 16 位
//!   单声道 WAV；
//! - [`resample`]：带限（Kaiser 窗 sinc）重采样到任意采样率；
//! - [`mel`]：短时傅里叶变换与梅尔滤波器组（Slaney／HTK），以及 Whisper 的对数梅尔特征；
//! - [`player`]：用系统自带的命令行播放器在后台按顺序播放；
//! - [`convert`]：其他格式（MP3、M4A 等）用系统的 ffmpeg 或 afconvert 转成 WAV 再读。
//!
//! 采样值统一为 [−1, 1] 的 f32。

pub mod convert;
pub mod mel;
pub mod player;
pub mod resample;
pub mod wav;

pub use convert::{decode_audio, read_audio};
pub use mel::{MelConfig, MelNorm, MelScale, MelSpectrogram};
pub use player::Player;
pub use resample::resample;
pub use wav::{Audio, decode_wav, read_wav, wav_bytes, write_wav};

/// 读入音频文件（任意格式，见 [`convert`]）并转成单声道、指定采样率。`scratch` 为转换时的
/// 临时目录。
pub fn load_mono(
    path: &std::path::Path,
    sample_rate: u32,
    scratch: &std::path::Path,
) -> Result<Vec<f32>, String> {
    let audio = read_audio(path, scratch)?;
    Ok(resample(&audio.mono(), audio.sample_rate, sample_rate))
}

/// 同 [`load_mono`]，音频在内存中（例如网页上传的文件）。
pub fn decode_mono(
    bytes: &[u8],
    sample_rate: u32,
    scratch: &std::path::Path,
) -> Result<Vec<f32>, String> {
    let audio = decode_audio(bytes, scratch)?;
    Ok(resample(&audio.mono(), audio.sample_rate, sample_rate))
}
