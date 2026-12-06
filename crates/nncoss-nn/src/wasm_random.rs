//! wasm32-unknown-unknown 没有随机数来源。分词器（tokenizers 经 ahash）只用随机数给散列表选
//! 种子，这里按 getrandom 自定义后端的约定提供确定的伪随机字节（SplitMix64）：散列表的种子
//! 因此固定，不影响分词结果，也不用于任何需要保密的场合。`.cargo/config.toml` 为这个目标
//! 设置了 `getrandom_backend="custom"`。

use std::sync::atomic::{AtomicU64, Ordering};

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

static STATE: AtomicU64 = AtomicU64::new(GOLDEN);

/// getrandom 0.3 的自定义后端。
///
/// # Safety
///
/// `dest` 指向 `len` 个可写的字节（getrandom 保证）。
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(
    dest: *mut u8,
    len: usize,
) -> Result<(), getrandom::Error> {
    let bytes = unsafe { std::slice::from_raw_parts_mut(dest, len) };
    for chunk in bytes.chunks_mut(8) {
        let mut value = STATE
            .fetch_add(GOLDEN, Ordering::Relaxed)
            .wrapping_add(GOLDEN);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        chunk.copy_from_slice(&value.to_le_bytes()[..chunk.len()]);
    }
    Ok(())
}
