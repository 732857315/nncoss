//! 零外部依赖的纯 Rust SHA-256（FIPS 180-4 / RFC 6234），供模型包校验、插件完整性校验、
//! GPU 内核清单与命令行共用。在支持 SHA-NI 的 x86-64 处理器上自动运行期分派硬件加速，
//! 其余平台（含 macOS Coffee Lake、ARM64 与 WASM）使用展开滑动调度标量核，全平台逐位一致。

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// 流式 SHA-256 哈希器。
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffered: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: INIT,
            buffer: [0; 64],
            buffered: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered == 64 {
                let block = self.buffer;
                compress_blocks(&mut self.state, &block);
                self.buffered = 0;
            }
        }
        let full_len = data.len() & !63;
        if full_len > 0 {
            compress_blocks(&mut self.state, &data[..full_len]);
            data = &data[full_len..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffered = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buffered] = 0x80;
        self.buffered += 1;
        if self.buffered > 56 {
            self.buffer[self.buffered..].fill(0);
            let block = self.buffer;
            compress_blocks(&mut self.state, &block);
            self.buffer.fill(0);
        } else {
            self.buffer[self.buffered..56].fill(0);
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        compress_blocks(&mut self.state, &block);
        let mut out = [0u8; 32];
        for (dst, word) in out.chunks_exact_mut(4).zip(self.state) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        to_hex(&self.finalize())
    }
}

#[inline]
fn compress_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // Safety: 上方已通过运行期 CPUID 校验 sha + sse4.1 + ssse3 支持。
            unsafe { compress_blocks_sha_ni(state, blocks) };
            return;
        }
    }
    compress_blocks_scalar(state, blocks);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn compress_blocks_sha_ni(state: &mut [u32; 8], blocks: &[u8]) {
    use std::arch::x86_64::*;

    // 将大端 32-bit 字字节序翻转到 x86 小端 lane：[w0, w1, w2, w3]
    let shuf_mask = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    // 状态排布：abef = [a, b, e, f]（高位到低位），cdgh = [c, d, g, h]
    let mut abef = _mm_set_epi32(
        state[0] as i32,
        state[1] as i32,
        state[4] as i32,
        state[5] as i32,
    );
    let mut cdgh = _mm_set_epi32(
        state[2] as i32,
        state[3] as i32,
        state[6] as i32,
        state[7] as i32,
    );

    macro_rules! rounds4 {
        ($msg:expr, $k0:expr, $k1:expr, $k2:expr, $k3:expr) => {{
            let kv = _mm_set_epi32($k3 as i32, $k2 as i32, $k1 as i32, $k0 as i32);
            let wk = _mm_add_epi32($msg, kv);
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            let wk_hi = _mm_shuffle_epi32(wk, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, wk_hi);
        }};
    }

    macro_rules! schedule_next {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident) => {{
            let t0 = _mm_sha256msg1_epu32($m0, $m1);
            let t1 = _mm_alignr_epi8($m3, $m2, 4);
            $m0 = _mm_sha256msg2_epu32(_mm_add_epi32(t0, t1), $m3);
        }};
    }

    for chunk in blocks.chunks_exact(64) {
        let abef_save = abef;
        let cdgh_save = cdgh;

        let ptr = chunk.as_ptr().cast::<__m128i>();
        let mut m0 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr) }, shuf_mask);
        let mut m1 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(1)) }, shuf_mask);
        let mut m2 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(2)) }, shuf_mask);
        let mut m3 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(ptr.add(3)) }, shuf_mask);

        // 0..15
        rounds4!(m0, K[0], K[1], K[2], K[3]);
        rounds4!(m1, K[4], K[5], K[6], K[7]);
        rounds4!(m2, K[8], K[9], K[10], K[11]);
        rounds4!(m3, K[12], K[13], K[14], K[15]);
        // 16..31
        schedule_next!(m0, m1, m2, m3);
        rounds4!(m0, K[16], K[17], K[18], K[19]);
        schedule_next!(m1, m2, m3, m0);
        rounds4!(m1, K[20], K[21], K[22], K[23]);
        schedule_next!(m2, m3, m0, m1);
        rounds4!(m2, K[24], K[25], K[26], K[27]);
        schedule_next!(m3, m0, m1, m2);
        rounds4!(m3, K[28], K[29], K[30], K[31]);
        // 32..47
        schedule_next!(m0, m1, m2, m3);
        rounds4!(m0, K[32], K[33], K[34], K[35]);
        schedule_next!(m1, m2, m3, m0);
        rounds4!(m1, K[36], K[37], K[38], K[39]);
        schedule_next!(m2, m3, m0, m1);
        rounds4!(m2, K[40], K[41], K[42], K[43]);
        schedule_next!(m3, m0, m1, m2);
        rounds4!(m3, K[44], K[45], K[46], K[47]);
        // 48..63
        schedule_next!(m0, m1, m2, m3);
        rounds4!(m0, K[48], K[49], K[50], K[51]);
        schedule_next!(m1, m2, m3, m0);
        rounds4!(m1, K[52], K[53], K[54], K[55]);
        schedule_next!(m2, m3, m0, m1);
        rounds4!(m2, K[56], K[57], K[58], K[59]);
        schedule_next!(m3, m0, m1, m2);
        rounds4!(m3, K[60], K[61], K[62], K[63]);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
    }

    let mut s_abef = [0u32; 4];
    let mut s_cdgh = [0u32; 4];
    unsafe {
        _mm_storeu_si128(s_abef.as_mut_ptr().cast::<__m128i>(), abef);
        _mm_storeu_si128(s_cdgh.as_mut_ptr().cast::<__m128i>(), cdgh);
    }
    // lane3=a, lane2=b, lane1=e, lane0=f; lane3=c, lane2=d, lane1=g, lane0=h
    state[0] = s_abef[3];
    state[1] = s_abef[2];
    state[2] = s_cdgh[3];
    state[3] = s_cdgh[2];
    state[4] = s_abef[1];
    state[5] = s_abef[0];
    state[6] = s_cdgh[1];
    state[7] = s_cdgh[0];
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sha256_round(a: u32, b: u32, c: u32, d: &mut u32, e: u32, f: u32, g: u32, h: &mut u32, kw: u32) {
    let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let ch = g ^ (e & (f ^ g));
    let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(kw);
    let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let maj = (a & b) | (c & (a | b));
    *d = d.wrapping_add(t1);
    *h = t1.wrapping_add(s0.wrapping_add(maj));
}

#[inline(always)]
fn sched(w: &mut [u32; 16], i: usize) -> u32 {
    let w15 = w[(i + 1) & 15];
    let w2 = w[(i + 14) & 15];
    let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
    let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
    let next = w[i & 15]
        .wrapping_add(s0)
        .wrapping_add(w[(i + 9) & 15])
        .wrapping_add(s1);
    w[i & 15] = next;
    next
}

fn compress_blocks_scalar(state: &mut [u32; 8], blocks: &[u8]) {
    let mut w = [0u32; 16];
    for block in blocks.chunks_exact(64) {
        for (dst, chunk) in w.iter_mut().zip(block.chunks_exact(4)) {
            *dst = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        // 0..15（直接消费初始 16 字，8 轮展开消除寄存器轮换拷贝）
        macro_rules! rounds8_init {
            ($base:expr) => {{
                sha256_round(
                    a,
                    b,
                    c,
                    &mut d,
                    e,
                    f,
                    g,
                    &mut h,
                    K[$base].wrapping_add(w[$base]),
                );
                sha256_round(
                    h,
                    a,
                    b,
                    &mut c,
                    d,
                    e,
                    f,
                    &mut g,
                    K[$base + 1].wrapping_add(w[$base + 1]),
                );
                sha256_round(
                    g,
                    h,
                    a,
                    &mut b,
                    c,
                    d,
                    e,
                    &mut f,
                    K[$base + 2].wrapping_add(w[$base + 2]),
                );
                sha256_round(
                    f,
                    g,
                    h,
                    &mut a,
                    b,
                    c,
                    d,
                    &mut e,
                    K[$base + 3].wrapping_add(w[$base + 3]),
                );
                sha256_round(
                    e,
                    f,
                    g,
                    &mut h,
                    a,
                    b,
                    c,
                    &mut d,
                    K[$base + 4].wrapping_add(w[$base + 4]),
                );
                sha256_round(
                    d,
                    e,
                    f,
                    &mut g,
                    h,
                    a,
                    b,
                    &mut c,
                    K[$base + 5].wrapping_add(w[$base + 5]),
                );
                sha256_round(
                    c,
                    d,
                    e,
                    &mut f,
                    g,
                    h,
                    a,
                    &mut b,
                    K[$base + 6].wrapping_add(w[$base + 6]),
                );
                sha256_round(
                    b,
                    c,
                    d,
                    &mut e,
                    f,
                    g,
                    h,
                    &mut a,
                    K[$base + 7].wrapping_add(w[$base + 7]),
                );
            }};
        }

        macro_rules! rounds8_sched {
            ($base:expr) => {{
                let w0 = sched(&mut w, $base);
                sha256_round(a, b, c, &mut d, e, f, g, &mut h, K[$base].wrapping_add(w0));
                let w1 = sched(&mut w, $base + 1);
                sha256_round(
                    h,
                    a,
                    b,
                    &mut c,
                    d,
                    e,
                    f,
                    &mut g,
                    K[$base + 1].wrapping_add(w1),
                );
                let w2 = sched(&mut w, $base + 2);
                sha256_round(
                    g,
                    h,
                    a,
                    &mut b,
                    c,
                    d,
                    e,
                    &mut f,
                    K[$base + 2].wrapping_add(w2),
                );
                let w3 = sched(&mut w, $base + 3);
                sha256_round(
                    f,
                    g,
                    h,
                    &mut a,
                    b,
                    c,
                    d,
                    &mut e,
                    K[$base + 3].wrapping_add(w3),
                );
                let w4 = sched(&mut w, $base + 4);
                sha256_round(
                    e,
                    f,
                    g,
                    &mut h,
                    a,
                    b,
                    c,
                    &mut d,
                    K[$base + 4].wrapping_add(w4),
                );
                let w5 = sched(&mut w, $base + 5);
                sha256_round(
                    d,
                    e,
                    f,
                    &mut g,
                    h,
                    a,
                    b,
                    &mut c,
                    K[$base + 5].wrapping_add(w5),
                );
                let w6 = sched(&mut w, $base + 6);
                sha256_round(
                    c,
                    d,
                    e,
                    &mut f,
                    g,
                    h,
                    a,
                    &mut b,
                    K[$base + 6].wrapping_add(w6),
                );
                let w7 = sched(&mut w, $base + 7);
                sha256_round(
                    b,
                    c,
                    d,
                    &mut e,
                    f,
                    g,
                    h,
                    &mut a,
                    K[$base + 7].wrapping_add(w7),
                );
            }};
        }

        rounds8_init!(0);
        rounds8_init!(8);
        rounds8_sched!(16);
        rounds8_sched!(24);
        rounds8_sched!(32);
        rounds8_sched!(40);
        rounds8_sched!(48);
        rounds8_sched!(56);

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

pub fn to_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    to_hex(&sha256_bytes(data))
}

/// 流式计算文件 SHA-256（固定 64 KiB 栈缓冲，零堆分配，适配小动态库与 32 GiB 模型包）。
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nist_vectors_match() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 流式小块喂入与整块等价
        let msg =
            b"nncoss pure-rust sha256 streaming test across multiple 64-byte blocks! ".repeat(5);
        let mut h = Sha256::new();
        for chunk in msg.chunks(13) {
            h.update(chunk);
        }
        assert_eq!(h.finalize_hex(), sha256_hex(&msg));
    }

    #[test]
    fn scalar_and_hardware_compress_blocks_are_bit_identical() {
        // 覆盖多块边界与 256 KiB 长流，确保标量展开核与 SHA-NI 硬件核逐位一致。
        let mut payload = vec![0u8; 256 * 1024];
        let mut x: u32 = 0x1234_5678;
        for b in &mut payload {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (x >> 24) as u8;
        }
        for blocks in [1usize, 2, 3, 17, 1024, 4096] {
            let slice = &payload[..blocks * 64];
            let mut s_scalar = INIT;
            compress_blocks_scalar(&mut s_scalar, slice);
            let mut s_dispatch = INIT;
            compress_blocks(&mut s_dispatch, slice);
            assert_eq!(s_scalar, s_dispatch, "mismatch at {blocks} blocks");
        }
        // 标准 NIST 长向量：1_000_000 个 'a'
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&million_a),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }
}
