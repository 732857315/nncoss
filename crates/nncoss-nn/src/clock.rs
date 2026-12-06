//! 计时。原生平台用 `std::time::Instant`；wasm32-unknown-unknown 没有时钟（`Instant::now`
//! 会 panic），计时都为 0，耗时由宿主自己测量。模型代码统一用这里的 [`Stopwatch`]，
//! 同一份代码在两种目标上运行。

use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub struct Stopwatch {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    started: std::time::Instant,
}

impl Stopwatch {
    pub fn start() -> Self {
        Self {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            started: std::time::Instant::now(),
        }
    }

    /// 开始以来的时间（WASM 中为 0）。
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            self.started.elapsed()
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            Duration::ZERO
        }
    }
}
