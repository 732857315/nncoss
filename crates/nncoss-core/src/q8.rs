//! INT8 分块权重：每行按 32 或 64 个元素分块，每块一个 f32 还原系数，元素为 [-127, 127] 的 int8，
//! 还原值 = 码 × 还原系数。64 元素一块与 ncnn 的 weight block quant（8 bit、block_size 64）相同，
//! 32 元素一块与 GGUF 的 Q8_0 相同（Q8_0 的 f16 系数可在加载或计算时无损展开成 f32）。
//! 激活按同样的块长量化为 int8（absmax / 127，四舍五入远离零），与 ncnn 和 llama.cpp 的做法一致。

use std::ops::Range;

use crate::q4::Activation;
use crate::{Error, Result};

/// 一个 AVX2 寄存器的字节数；每块由 1 个（32 元素）或 2 个（64 元素）这样的分段组成。
const CHUNK: usize = 32;
const SCALE_BYTES: usize = 4;
const MIN_PEAK: f32 = 1.0e-30;
#[cfg(target_arch = "x86_64")]
const PREFETCH_BYTES: usize = 4096;

// Rust 1.88 尚无稳定的 avxvnni 检测宏或 _mm256_dpbusd_avx_epi32。
// 先检测 AVX2（含 OS 对 YMM 的支持），再检查 CPUID.7.1:EAX[4]。
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx_vnni() -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        use std::arch::x86_64::__cpuid_count;
        #[allow(unused_unsafe)] // Rust 1.88 中 __cpuid_count 是 unsafe。
        unsafe {
            std::arch::is_x86_feature_detected!("avx2")
                && __cpuid_count(7, 0).eax >= 1
                && __cpuid_count(7, 1).eax & (1 << 4) != 0
        }
    })
}

pub const fn supported_block(block: usize) -> bool {
    block == 32 || block == 64
}

pub const fn blocks(columns: usize, block: usize) -> usize {
    columns.div_ceil(block)
}

/// 字节布局：先是 rows × blocks 个 f32 还原系数（小端），再是 rows × blocks × block 个 int8 码；
/// 每行补齐到整块，补齐部分为零。
pub fn matrix_bytes(rows: usize, columns: usize, block: usize) -> Option<usize> {
    blocks(columns, block)
        .checked_mul(SCALE_BYTES + block)?
        .checked_mul(rows)
}

/// 每 8 行交错成一个面板，按 k 每 4 个一步：一步 32 字节 = 8 行 × 4 个码。AVX2 内核一次读一步，
/// 8 个 lane 分别累加 8 行，块末的缩放与累加也一次处理 8 行。
const PANEL_ROWS: usize = 8;
const STEP: usize = 4;

/// 仅保留 GGUF 原始的 f16 位模式。原生 INT8 模型的 f32 系数始终按 f32 存储。
#[derive(Debug, Clone)]
enum PanelScales {
    F32(Vec<f32>),
    #[cfg(target_arch = "x86_64")]
    F16(Vec<u16>),
}

#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub rows: usize,
    pub columns: usize,
    block: usize,
    blocks: usize,
    /// 每行按块补齐后的列数（blocks × block）。
    width: usize,
    /// groups × (width / 4) 步，每步 32 字节；补齐的行与列为零。
    panels: Vec<i8>,
    /// groups × blocks × 8 个还原系数；补齐的行为零。
    descales: PanelScales,
}

// 从同一个点积循环生成两个内核。把系数读取直接展开到对应的 target_feature
// 函数中，避免每块分支或从 AVX2 内核跨指令集调用 F16C 转换函数。
#[cfg(target_arch = "x86_64")]
macro_rules! vnni_kernel {
    ($name:ident, $features:literal, $kind:ident, $ptr:ident => $load:expr) => {
        /// AVX-VNNI 的 VPDPBUSD 计算无符号权重与有符号激活的整数点积。
        /// 每步只对 8 行共享的权重翻转一次符号位，把 w 映射到 w + 128。
        /// 从每块 -128 × sum(a) 起累加，得到原始整数点积，再按标量次序缩放。
        /// 最长 64 元素块的中间值绝对值 ≤ 64 × 127 × (255 + 128) < 2^31。
        ///
        /// # Safety
        /// 调用前须检测 AVX-VNNI、核对激活校正表；紧凑面板还须检测 F16C。
        #[target_feature(enable = $features)]
        #[inline(never)]
        unsafe fn $name<const TOKENS: usize, const CHAINS: usize>(
            &self,
            activations: &[Activation],
            group: usize,
            lanes: &mut [[f32; PANEL_ROWS]; 8],
        ) {
            use std::arch::x86_64::*;

            const { assert!(matches!(CHAINS, 1 | 2 | 4)) }
            let per_block = self.block / STEP;
            let panel = unsafe { self.panels.as_ptr().add(group * self.width * PANEL_ROWS) };
            let PanelScales::$kind(values) = &self.descales else {
                unreachable!("incorrect VNNI scale layout")
            };
            let descales = unsafe { values.as_ptr().add(group * self.blocks * PANEL_ROWS) };
            let codes: [*const i8; TOKENS] =
                std::array::from_fn(|token| activations[token].int8.chunks.as_ptr().cast());
            let corrections: [*const i32; TOKENS] =
                std::array::from_fn(|token| activations[token].int8.corrections.as_ptr());
            let scales: [*const f32; TOKENS] =
                std::array::from_fn(|token| activations[token].int8.descales.as_ptr());
            for index in 0..self.blocks {
                // 单 token 用四条独立整数链，双 token 各用两条，避免连续点积串行。
                // 每块有 8 或 16 步，恰好能整分。
                let mut sums = [[_mm256_setzero_si256(); TOKENS]; CHAINS];
                sums[0] = std::array::from_fn(|token| unsafe {
                    _mm256_set1_epi32(*corrections[token].add(index))
                });
                for start in (index * per_block..(index + 1) * per_block).step_by(CHAINS) {
                    for (offset, chain) in sums.iter_mut().enumerate() {
                        let step = start + offset;
                        unsafe {
                            let source = panel.add(step * PANEL_ROWS * STEP);
                            if TOKENS == 1 && offset % 2 == 0 {
                                _mm_prefetch::<_MM_HINT_T0>(source.wrapping_add(PREFETCH_BYTES).cast());
                            }
                            let weights = _mm256_xor_si256(
                                _mm256_loadu_si256(source.cast()),
                                _mm256_set1_epi8(i8::MIN),
                            );
                            for token in 0..TOKENS {
                                let input = _mm256_set1_epi32(
                                    codes[token].add(step * STEP).cast::<i32>().read_unaligned(),
                                );
                                // 强制 VEX 编码，不依赖 AVX-512VL。保留指令的副作用，
                                // 避免在仅支持 AVX2 的设备上越过运行时能力检查。
                                std::arch::asm!(
                                    "{{vex}} vpdpbusd {sum}, {w}, {a}",
                                    sum = inout(ymm_reg) chain[token],
                                    w = in(ymm_reg) weights,
                                    a = in(ymm_reg) input,
                                    options(nomem, nostack, preserves_flags),
                                );
                            }
                        }
                    }
                }
                let $ptr = unsafe { descales.add(index * PANEL_ROWS) };
                let row_scales = $load;
                for token in 0..TOKENS {
                    unsafe {
                        let mut dot = sums[0][token];
                        for chain in &sums[1..] {
                            dot = _mm256_add_epi32(dot, chain[token]);
                        }
                        let scale =
                            _mm256_mul_ps(row_scales, _mm256_set1_ps(*scales[token].add(index)));
                        let current = _mm256_loadu_ps(lanes[token].as_ptr());
                        let updated =
                            _mm256_add_ps(current, _mm256_mul_ps(_mm256_cvtepi32_ps(dot), scale));
                        _mm256_storeu_ps(lanes[token].as_mut_ptr(), updated);
                    }
                }
            }
        }
    };
}

impl Q8Matrix {
    /// `bytes` 为文件中的行主序布局（见 matrix_bytes），载入时改排成面板。
    pub fn new(rows: usize, columns: usize, block: usize, bytes: Vec<u8>) -> Result<Self> {
        if !supported_block(block) {
            return Err(Error::Unsupported("INT8 块长"));
        }
        let expected =
            matrix_bytes(rows, columns, block).ok_or(Error::InvalidModel("INT8 张量尺寸溢出"))?;
        if bytes.len() != expected {
            return Err(Error::InvalidModel("INT8 张量尺寸不匹配"));
        }
        let blocks = blocks(columns, block);
        let width = blocks * block;
        let scales = &bytes[..rows * blocks * SCALE_BYTES];
        let codes = &bytes[rows * blocks * SCALE_BYTES..];
        // -128 会让符号技巧的点积溢出；ncnn 与 llama.cpp 的量化也只产生 [-127, 127]。
        if codes.contains(&0x80) {
            return Err(Error::InvalidModel("INT8 权重码超出 [-127, 127]"));
        }
        for row in 0..rows {
            if codes[row * width + columns..(row + 1) * width]
                .iter()
                .any(|code| *code != 0)
            {
                return Err(Error::InvalidModel("INT8 行末补齐必须为零"));
            }
        }
        let groups = rows.div_ceil(PANEL_ROWS);
        let steps = width / STEP;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(groups * steps * PANEL_ROWS * STEP)
            .map_err(|_| Error::Allocation)?;
        panels.resize(groups * steps * PANEL_ROWS * STEP, 0_i8);
        let mut descales = vec![0.0_f32; groups * blocks * PANEL_ROWS];
        for row in 0..rows {
            let (group, lane) = (row / PANEL_ROWS, row % PANEL_ROWS);
            for index in 0..blocks {
                let offset = (row * blocks + index) * SCALE_BYTES;
                let descale = f32::from_le_bytes(
                    scales[offset..offset + SCALE_BYTES]
                        .try_into()
                        .expect("validated INT8 descale"),
                );
                if !descale.is_finite() {
                    return Err(Error::InvalidModel("INT8 还原系数无效"));
                }
                descales[(group * blocks + index) * PANEL_ROWS + lane] = descale;
            }
            let source = &codes[row * width..(row + 1) * width];
            for step in 0..steps {
                let target = ((group * steps + step) * PANEL_ROWS + lane) * STEP;
                for slot in 0..STEP {
                    panels[target + slot] = source[step * STEP + slot] as i8;
                }
            }
        }
        Ok(Self {
            rows,
            columns,
            block,
            blocks,
            width,
            panels,
            descales: PanelScales::F32(descales),
        })
    }

    /// GGUF Q8_0 的 34 字节块直接重排至 8 行面板，省去中间行主序副本。
    /// 仅原样复制有限系数，-128 码仍交回 GGUF 回退路径，补齐行保持全零。
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn from_gguf_q8_0(rows: usize, columns: usize, bytes: &[u8]) -> Option<Self> {
        if !has_avx_vnni()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !columns.is_multiple_of(CHUNK)
            || columns == 0
        {
            return None;
        }
        let blocks = columns / CHUNK;
        let row_bytes = blocks.checked_mul(CHUNK + 2)?;
        if bytes.len() != rows.checked_mul(row_bytes)? {
            return None;
        }
        let padded_rows = rows.checked_next_multiple_of(PANEL_ROWS)?;
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(padded_rows.checked_mul(columns)?)
            .ok()?;
        panels.resize(padded_rows * columns, 0_i8);
        let mut descales = Vec::new();
        descales
            .try_reserve_exact(padded_rows.checked_mul(blocks)?)
            .ok()?;
        descales.resize(padded_rows * blocks, 0_u16);
        for (row, src) in bytes.chunks_exact(row_bytes).enumerate() {
            let (group, lane) = (row / PANEL_ROWS, row % PANEL_ROWS);
            for (index, block) in src.chunks_exact(CHUNK + 2).enumerate() {
                let bits = u16::from_le_bytes([block[0], block[1]]);
                if bits & 0x7c00 == 0x7c00 || block[2..].contains(&0x80) {
                    return None;
                }
                let panel_block = (group * blocks + index) * PANEL_ROWS;
                descales[panel_block + lane] = bits;
                for (step, codes) in block[2..].chunks_exact(STEP).enumerate() {
                    let dst = panel_block * CHUNK + (step * PANEL_ROWS + lane) * STEP;
                    for slot in 0..STEP {
                        panels[dst + slot] = codes[slot] as i8;
                    }
                }
            }
        }
        Some(Self {
            rows,
            columns,
            block: CHUNK,
            blocks,
            width: columns,
            panels,
            descales: PanelScales::F16(descales),
        })
    }

    pub fn block(&self) -> usize {
        self.block
    }

    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// 还原成文件中的行主序布局：rows × width 个码与 rows × blocks 个还原系数。
    pub fn row_major(&self) -> (Vec<i8>, Vec<f32>) {
        let mut codes = vec![0_i8; self.rows * self.width];
        let mut descales = vec![0.0_f32; self.rows * self.blocks];
        for row in 0..self.rows {
            for step in 0..self.width / STEP {
                let start = row * self.width + step * STEP;
                codes[start..start + STEP].copy_from_slice(self.step_codes(row, step));
            }
            for index in 0..self.blocks {
                descales[row * self.blocks + index] = self.descale(row, index);
            }
        }
        (codes, descales)
    }

    pub fn descale(&self, row: usize, block: usize) -> f32 {
        let index = ((row / PANEL_ROWS) * self.blocks + block) * PANEL_ROWS + row % PANEL_ROWS;
        match &self.descales {
            PanelScales::F32(scales) => scales[index],
            #[cfg(target_arch = "x86_64")]
            PanelScales::F16(scales) => crate::math::f16_to_f32(scales[index]),
        }
    }

    /// 第 `row` 行第 `step` 步的 4 个码。
    fn step_codes(&self, row: usize, step: usize) -> &[i8] {
        let steps = self.width / STEP;
        let start = (((row / PANEL_ROWS) * steps + step) * PANEL_ROWS + row % PANEL_ROWS) * STEP;
        &self.panels[start..start + STEP]
    }

    /// 每一块都是还原系数为零或码全为零时，整个矩阵的还原值都是零。
    pub fn is_zero(&self) -> bool {
        let per_block = self.block / STEP;
        (0..self.rows).all(|row| {
            (0..self.blocks).all(|index| {
                self.descale(row, index) == 0.0
                    || (index * per_block..(index + 1) * per_block)
                        .all(|step| self.step_codes(row, step).iter().all(|code| *code == 0))
            })
        })
    }

    pub fn dequantize_row(&self, row: usize, output: &mut [f32]) {
        debug_assert_eq!(output.len(), self.columns);
        for (index, value) in output.iter_mut().enumerate() {
            let code = self.step_codes(row, index / STEP)[index % STEP];
            *value = f32::from(code) * self.descale(row, index / self.block);
        }
    }

    /// # Safety
    /// 调用者须保证 `output` 可安全写入 `activations.len() * stride` 中对应 `rows` 的不重叠位置。
    pub unsafe fn compute_rows(
        &self,
        activations: &[Activation],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        assert!(rows.end <= self.rows);
        for activation in activations {
            assert_eq!(activation.int8.block, self.block);
            assert!(activation.int8.descales.len() >= self.blocks);
            assert!(activation.int8.chunks.len() * CHUNK >= self.width);
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let vnni = has_avx_vnni()
                && activations
                    .iter()
                    .all(|a| a.int8.corrections.len() >= self.blocks);
            // 紧凑面板只能进入 F16C + VNNI 内核。缺少校正表时仍可走标量参考。
            let ready = match self.descales {
                PanelScales::F16(_) => vnni && std::arch::is_x86_feature_detected!("f16c"),
                PanelScales::F32(_) => {
                    vnni || activations
                        .iter()
                        .all(|a| a.int8.magnitudes.len() * CHUNK >= self.width)
                }
            };
            if ready {
                unsafe { self.compute_rows_avx2(activations, rows, bias, output, stride, vnni) };
                return;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            unsafe { self.compute_rows_wasm(activations, rows, bias, output, stride) };
            return;
        }
        #[allow(unreachable_code)]
        for (offset, row) in rows.enumerate() {
            for (token, activation) in activations.iter().enumerate() {
                let value = self.row_scalar(&activation.int8, row, bias);
                unsafe { output.add(token * stride + offset).write(value) };
            }
        }
    }

    /// 标量参考：每块的整数点积是精确的（|点积| ≤ 64 × 127 × 127 < 2^24，转成 f32 也精确），
    /// 再按块的顺序累加 `点积 × (权重系数 × 激活系数)`。AVX2 内核对每一行做同样的运算，
    /// 与分组和 token 分块无关，所以两条路径逐位相同。
    pub fn row_scalar(&self, activation: &Activation8, row: usize, bias: Option<&[f32]>) -> f32 {
        let per_block = self.block / STEP;
        let mut total = 0.0_f32;
        for index in 0..self.blocks {
            let mut dot = 0_i32;
            for step in index * per_block..(index + 1) * per_block {
                let weights = self.step_codes(row, step);
                for (slot, weight) in weights.iter().enumerate() {
                    let k = step * STEP + slot;
                    let input = activation.chunks[k / CHUNK].0[k % CHUNK];
                    dot += i32::from(*weight) * i32::from(input);
                }
            }
            total += dot as f32 * (self.descale(row, index) * activation.descales[index]);
        }
        finish_row(total, bias, row)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn compute_rows_avx2(
        &self,
        activations: &[Activation],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
        vnni: bool,
    ) {
        // 按 L2 面板条带外分块、每组最多 8 个 token 复用同一条带权重：
        // totals 留在栈上，内层 step 循环只需 8 个 sums 寄存器，无溢出且权重复用翻倍。
        let first_group = rows.start / PANEL_ROWS;
        let last_group = rows.end.div_ceil(PANEL_ROWS);
        let panel_bytes = self.width * PANEL_ROWS;
        let strip_groups = (131_072 / panel_bytes.max(1)).clamp(8, 64);
        let compact = matches!(self.descales, PanelScales::F16(_));
        let mut group_begin = first_group;
        while group_begin < last_group {
            let group_end = (group_begin + strip_groups).min(last_group);
            let mut first = 0;
            while first < activations.len() {
                // VNNI 只保留修正项。尾批拆为 4、2、1，不能进入需要绝对值的 AVX2 核。
                let remaining = activations.len() - first;
                let width = if vnni {
                    match remaining {
                        1 => 1,
                        2..=3 => 2,
                        4..=7 => 4,
                        _ => 8,
                    }
                } else {
                    remaining.min(8)
                };
                let tile = &activations[first..first + width];
                for group in group_begin..group_end {
                    let mut lanes = [[0.0_f32; PANEL_ROWS]; 8];
                    unsafe {
                        match width {
                            8 if compact => self.group_vnni_f16::<8, 1>(tile, group, &mut lanes),
                            4 if compact => self.group_vnni_f16::<4, 1>(tile, group, &mut lanes),
                            2 if compact => self.group_vnni_f16::<2, 2>(tile, group, &mut lanes),
                            1 if compact => self.group_vnni_f16::<1, 4>(tile, group, &mut lanes),
                            8 if vnni => self.group_vnni::<8, 1>(tile, group, &mut lanes),
                            4 if vnni => self.group_vnni::<4, 1>(tile, group, &mut lanes),
                            2 if vnni => self.group_vnni::<2, 2>(tile, group, &mut lanes),
                            1 if vnni => self.group_vnni::<1, 4>(tile, group, &mut lanes),
                            _ if vnni => unreachable!("invalid VNNI tile"),
                            1 => self.group_avx2::<1>(tile, group, &mut lanes),
                            2 => self.group_avx2::<2>(tile, group, &mut lanes),
                            3 => self.group_avx2::<3>(tile, group, &mut lanes),
                            4 => self.group_avx2::<4>(tile, group, &mut lanes),
                            5 => self.group_avx2::<5>(tile, group, &mut lanes),
                            6 => self.group_avx2::<6>(tile, group, &mut lanes),
                            7 => self.group_avx2::<7>(tile, group, &mut lanes),
                            _ => self.group_avx2::<8>(tile, group, &mut lanes),
                        }
                    }
                    for (lane, row) in (group * PANEL_ROWS..(group + 1) * PANEL_ROWS).enumerate() {
                        if row < rows.start || row >= rows.end {
                            continue;
                        }
                        for (token, values) in lanes.iter().enumerate().take(width) {
                            let value = finish_row(values[lane], bias, row);
                            unsafe {
                                output
                                    .add((first + token) * stride + row - rows.start)
                                    .write(value)
                            };
                        }
                    }
                }
                first += width;
            }
            group_begin = group_end;
        }
    }

    #[cfg(target_arch = "x86_64")]
    vnni_kernel!(group_vnni, "avx2", F32, p => unsafe { std::arch::x86_64::_mm256_loadu_ps(p) });
    #[cfg(target_arch = "x86_64")]
    vnni_kernel!(group_vnni_f16, "avx2,f16c", F16, p => unsafe {
        use std::arch::x86_64::{_mm256_cvtph_ps, _mm_loadu_si128};
        _mm256_cvtph_ps(_mm_loadu_si128(p.cast()))
    });

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn group_avx2<const TOKENS: usize>(
        &self,
        activations: &[Activation],
        group: usize,
        lanes: &mut [[f32; PANEL_ROWS]; 8],
    ) {
        use std::arch::x86_64::*;

        let steps = self.width / STEP;
        let per_block = self.block / STEP;
        let panel = unsafe { self.panels.as_ptr().add(group * steps * PANEL_ROWS * STEP) };
        let PanelScales::F32(values) = &self.descales else {
            unreachable!("AVX2 kernel requires f32 scales")
        };
        let descales = unsafe { values.as_ptr().add(group * self.blocks * PANEL_ROWS) };
        let codes: [*const i8; TOKENS] =
            std::array::from_fn(|token| activations[token].int8.chunks.as_ptr().cast());
        let magnitudes: [*const i8; TOKENS] =
            std::array::from_fn(|token| activations[token].int8.magnitudes.as_ptr().cast());
        let scales: [*const f32; TOKENS] =
            std::array::from_fn(|token| activations[token].int8.descales.as_ptr());
        let ones = _mm256_set1_epi16(1);
        for index in 0..self.blocks {
            let mut sums = [_mm256_setzero_si256(); TOKENS];
            for step in index * per_block..(index + 1) * per_block {
                unsafe {
                    let source = panel.add(step * PANEL_ROWS * STEP);
                    if step % 2 == 0 {
                        _mm_prefetch::<_MM_HINT_T0>(source.wrapping_add(PREFETCH_BYTES).cast());
                    }
                    let weights = _mm256_loadu_si256(source.cast());
                    for token in 0..TOKENS {
                        // 4 个激活码广播到每一行；同一位置的码与各行同一位置的权重相乘。
                        let input = _mm256_set1_epi32(
                            codes[token].add(step * STEP).cast::<i32>().read_unaligned(),
                        );
                        let magnitude = _mm256_set1_epi32(
                            magnitudes[token]
                                .add(step * STEP)
                                .cast::<i32>()
                                .read_unaligned(),
                        );
                        // |a| × (w 带上 a 的符号) = a × w；|a|、|w| ≤ 127，相邻两项之和不会使 i16 饱和。
                        let products =
                            _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(weights, input));
                        sums[token] =
                            _mm256_add_epi32(sums[token], _mm256_madd_epi16(products, ones));
                    }
                }
            }
            let row_scales = unsafe { _mm256_loadu_ps(descales.add(index * PANEL_ROWS)) };
            for (token, slot) in lanes.iter_mut().enumerate().take(TOKENS) {
                unsafe {
                    let scale =
                        _mm256_mul_ps(row_scales, _mm256_set1_ps(*scales[token].add(index)));
                    let current = _mm256_loadu_ps(slot.as_ptr());
                    let updated = _mm256_add_ps(
                        current,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(sums[token]), scale),
                    );
                    _mm256_storeu_ps(slot.as_mut_ptr(), updated);
                }
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe fn compute_rows_wasm(
        &self,
        activations: &[Activation],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        let mut first = 0;
        while first < activations.len() {
            let width = (activations.len() - first).min(2);
            let tile = &activations[first..first + width];
            for group in rows.start / PANEL_ROWS..rows.end.div_ceil(PANEL_ROWS) {
                let mut lanes = [[0.0_f32; PANEL_ROWS]; 2];
                unsafe {
                    match width {
                        1 => self.group_wasm::<1>(tile, group, &mut lanes),
                        _ => self.group_wasm::<2>(tile, group, &mut lanes),
                    }
                }
                for (lane, row) in (group * PANEL_ROWS..(group + 1) * PANEL_ROWS).enumerate() {
                    if row < rows.start || row >= rows.end {
                        continue;
                    }
                    for (token, values) in lanes.iter().enumerate().take(width) {
                        let value = finish_row(values[lane], bias, row);
                        unsafe {
                            output
                                .add((first + token) * stride + row - rows.start)
                                .write(value)
                        };
                    }
                }
            }
            first += width;
        }
    }

    /// WASM SIMD128 INT8 面板内核：直接读取现有的 8 行 × 4 列面板，内层零洗牌累加，
    /// 块末再把每行两对 i32 点积折叠成行总和，与标量／AVX2 逐位一致。
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    unsafe fn group_wasm<const TOKENS: usize>(
        &self,
        activations: &[Activation],
        group: usize,
        lanes: &mut [[f32; PANEL_ROWS]; 2],
    ) {
        use std::arch::wasm32::*;

        let steps = self.width / STEP;
        let per_block = self.block / STEP;
        let panel = unsafe { self.panels.as_ptr().add(group * steps * PANEL_ROWS * STEP) };
        let PanelScales::F32(scales) = &self.descales;
        let descales = unsafe { scales.as_ptr().add(group * self.blocks * PANEL_ROWS) };
        let codes: [*const i8; TOKENS] =
            std::array::from_fn(|token| activations[token].int8.chunks.as_ptr().cast());
        let scales: [*const f32; TOKENS] =
            std::array::from_fn(|token| activations[token].int8.descales.as_ptr());
        let ones = i16x8_splat(1);
        let mut totals_lo = [f32x4_splat(0.0); TOKENS];
        let mut totals_hi = [f32x4_splat(0.0); TOKENS];
        for index in 0..self.blocks {
            let mut sum01 = [i32x4_splat(0); TOKENS];
            let mut sum23 = [i32x4_splat(0); TOKENS];
            let mut sum45 = [i32x4_splat(0); TOKENS];
            let mut sum67 = [i32x4_splat(0); TOKENS];
            for step in index * per_block..(index + 1) * per_block {
                unsafe {
                    let source = panel.add(step * PANEL_ROWS * STEP);
                    let w_lo = v128_load(source.cast());
                    let w_hi = v128_load(source.add(16).cast());
                    for token in 0..TOKENS {
                        let input = i32x4_splat(
                            codes[token].add(step * STEP).cast::<i32>().read_unaligned(),
                        );
                        sum01[token] = i32x4_add(
                            sum01[token],
                            i32x4_dot_i16x8(i16x8_extmul_low_i8x16(w_lo, input), ones),
                        );
                        sum23[token] = i32x4_add(
                            sum23[token],
                            i32x4_dot_i16x8(i16x8_extmul_high_i8x16(w_lo, input), ones),
                        );
                        sum45[token] = i32x4_add(
                            sum45[token],
                            i32x4_dot_i16x8(i16x8_extmul_low_i8x16(w_hi, input), ones),
                        );
                        sum67[token] = i32x4_add(
                            sum67[token],
                            i32x4_dot_i16x8(i16x8_extmul_high_i8x16(w_hi, input), ones),
                        );
                    }
                }
            }
            let row_scales_lo = unsafe { v128_load(descales.add(index * PANEL_ROWS).cast()) };
            let row_scales_hi = unsafe { v128_load(descales.add(index * PANEL_ROWS + 4).cast()) };
            for token in 0..TOKENS {
                let act_scale = f32x4_splat(unsafe { *scales[token].add(index) });
                let dots_lo = i32x4_add(
                    i32x4_shuffle::<0, 2, 4, 6>(sum01[token], sum23[token]),
                    i32x4_shuffle::<1, 3, 5, 7>(sum01[token], sum23[token]),
                );
                let dots_hi = i32x4_add(
                    i32x4_shuffle::<0, 2, 4, 6>(sum45[token], sum67[token]),
                    i32x4_shuffle::<1, 3, 5, 7>(sum45[token], sum67[token]),
                );
                totals_lo[token] = f32x4_add(
                    totals_lo[token],
                    f32x4_mul(
                        f32x4_convert_i32x4(dots_lo),
                        f32x4_mul(row_scales_lo, act_scale),
                    ),
                );
                totals_hi[token] = f32x4_add(
                    totals_hi[token],
                    f32x4_mul(
                        f32x4_convert_i32x4(dots_hi),
                        f32x4_mul(row_scales_hi, act_scale),
                    ),
                );
            }
        }
        for (token, slot) in lanes.iter_mut().enumerate().take(TOKENS) {
            unsafe {
                v128_store(slot.as_mut_ptr().cast(), totals_lo[token]);
                v128_store(slot.as_mut_ptr().add(4).cast(), totals_hi[token]);
            }
        }
    }
}

fn finish_row(sum: f32, bias: Option<&[f32]>, row: usize) -> f32 {
    match bias {
        Some(bias) => sum + bias[row],
        None => sum,
    }
}

/// 一个 token 的 INT8 激活：按块长分块，码按原顺序存放在 32 字节对齐的分段中，补齐部分为零。
#[derive(Debug, Default)]
pub struct Activation8 {
    block: usize,
    chunks: Vec<Chunk>,
    /// 每个码的绝对值（码在 ±127 内，不会溢出）。AVX2 内核直接拿它做 vpmaddubsw 的无符号操作数，
    /// 不必对每一行权重重新算一遍。
    magnitudes: Vec<Chunk>,
    /// 每块 -128 × sum(a)，由所有行面板共享。
    #[cfg(target_arch = "x86_64")]
    corrections: Vec<i32>,
    descales: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(32))]
struct Chunk([i8; CHUNK]);

impl Activation8 {
    pub fn descales(&self) -> &[f32] {
        &self.descales
    }

    /// 把量化后的码（`blocks * block` 个整数）与每块码之和追加写入 `values`、`sums`
    /// （供 GPU `GEMM64`/`GEMM32` 内核逐位复用）。
    pub fn write_codes_f32(&self, values: &mut Vec<f32>, sums: &mut Vec<f32>) {
        let chunks_per_block = self.block / CHUNK;
        for block_idx in 0..self.descales.len() {
            let mut sum = 0_i32;
            for c in 0..chunks_per_block {
                for &code in &self.chunks[block_idx * chunks_per_block + c].0 {
                    values.push(f32::from(code));
                    sum += i32::from(code);
                }
            }
            sums.push(sum as f32);
        }
    }

    pub fn quantize(&mut self, input: &[f32], block: usize) {
        assert!(supported_block(block));
        let blocks = blocks(input.len(), block);
        let chunks = blocks * block / CHUNK;
        self.block = block;
        // 完整块会覆盖全部码。只显式清零尾块、零块与非有限块。
        self.chunks.resize(chunks, Chunk([0; CHUNK]));
        #[cfg(target_arch = "x86_64")]
        let vnni = has_avx_vnni();
        #[cfg(not(target_arch = "x86_64"))]
        let vnni = false;
        if vnni {
            #[cfg(target_arch = "x86_64")]
            self.corrections.resize(blocks, 0);
            self.magnitudes.clear();
        } else {
            self.magnitudes.resize(chunks, Chunk([0; CHUNK]));
        }
        self.descales.resize(blocks, 0.0);
        let full = input.len() / block;
        #[cfg(target_arch = "x86_64")]
        let vectorized = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let vectorized = true;
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        let vectorized = false;
        if vectorized {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if vnni {
                    self.quantize_blocks_avx2::<true>(&input[..full * block]);
                } else {
                    self.quantize_blocks_avx2::<false>(&input[..full * block]);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                self.quantize_blocks_wasm(&input[..full * block]);
            }
        } else {
            for index in 0..full {
                self.quantize_block(index, &input[index * block..(index + 1) * block]);
            }
        }
        if full < blocks {
            self.quantize_block(full, &input[full * block..]);
        }
    }

    fn zero_block(&mut self, index: usize, descale: f32) {
        let width = self.block / CHUNK;
        let range = index * width..(index + 1) * width;
        self.chunks[range.clone()].fill(Chunk([0; CHUNK]));
        if !self.magnitudes.is_empty() {
            self.magnitudes[range].fill(Chunk([0; CHUNK]));
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(correction) = self.corrections.get_mut(index) {
            *correction = 0;
        }
        self.descales[index] = descale;
    }

    fn quantize_block(&mut self, index: usize, values: &[f32]) {
        let mut peak = 0.0_f32;
        let mut invalid = false;
        for value in values {
            peak = peak.max(value.abs());
            invalid |= !value.is_finite();
        }
        if invalid {
            // 输出随之成为 NaN，与 f32 路径遇到非有限输入时一致。
            self.zero_block(index, f32::NAN);
            return;
        }
        if peak < MIN_PEAK {
            self.zero_block(index, 0.0);
            return;
        }
        if values.len() < self.block {
            self.zero_block(index, 0.0);
        }
        let scale = 127.0 / peak;
        let first = index * self.block / CHUNK;
        for (offset, value) in values.iter().enumerate() {
            let code = (value * scale).round().clamp(-127.0, 127.0) as i8;
            self.chunks[first + offset / CHUNK].0[offset % CHUNK] = code;
            if !self.magnitudes.is_empty() {
                self.magnitudes[first + offset / CHUNK].0[offset % CHUNK] = code.abs();
            }
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(correction) = self.corrections.get_mut(index) {
            let codes = &self.chunks[first..first + self.block / CHUNK];
            *correction = -128 * codes.iter().flat_map(|c| c.0).map(i32::from).sum::<i32>();
        }
        self.descales[index] = peak / 127.0;
    }

    /// 与 quantize_block 逐位相同：乘法同为 f32，取整用截断加符号修正实现“四舍五入远离零”。
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn quantize_blocks_avx2<const VNNI: bool>(&mut self, input: &[f32]) {
        use std::arch::x86_64::*;

        let block = self.block;
        let absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let upper = _mm256_set1_ps(127.0);
        let lower = _mm256_set1_ps(-127.0);
        // packs 按 128 位分半交错，按 32 位重排回原顺序。
        let natural = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for index in 0..input.len() / block {
            unsafe {
                let source = input.as_ptr().add(index * block);
                let mut peaks = _mm256_setzero_ps();
                let mut invalid = _mm256_setzero_ps();
                for vector in 0..block / 8 {
                    let value = _mm256_loadu_ps(source.add(vector * 8));
                    peaks = _mm256_max_ps(peaks, _mm256_and_ps(value, absolute));
                    // 有限值相减得 +0，无穷大与 NaN 得 NaN。
                    invalid = _mm256_or_ps(invalid, _mm256_sub_ps(value, value));
                }
                let invalid = _mm256_castps_si256(invalid);
                if _mm256_testz_si256(invalid, invalid) == 0 {
                    self.zero_block(index, f32::NAN);
                    continue;
                }
                let mut stored = [0.0_f32; 8];
                _mm256_storeu_ps(stored.as_mut_ptr(), peaks);
                let peak = stored.into_iter().fold(0.0_f32, f32::max);
                if peak < MIN_PEAK {
                    self.zero_block(index, 0.0);
                    continue;
                }
                let scale = _mm256_set1_ps(127.0 / peak);
                let mut sums = _mm256_setzero_si256();
                let first = index * block / CHUNK;
                for chunk in 0..block / CHUNK {
                    let integers: [__m256i; 4] = std::array::from_fn(|part| {
                        let value = _mm256_mul_ps(
                            _mm256_loadu_ps(source.add(chunk * CHUNK + part * 8)),
                            scale,
                        );
                        let truncated =
                            _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(value);
                        let fraction = _mm256_and_ps(_mm256_sub_ps(value, truncated), absolute);
                        let away = _mm256_and_ps(
                            _mm256_cmp_ps::<_CMP_GE_OQ>(fraction, half),
                            _mm256_or_ps(one, _mm256_and_ps(value, sign)),
                        );
                        let rounded = _mm256_add_ps(truncated, away);
                        _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(rounded, upper), lower))
                    });
                    let low = _mm256_packs_epi32(integers[0], integers[1]);
                    let high = _mm256_packs_epi32(integers[2], integers[3]);
                    let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), natural);
                    _mm256_store_si256(self.chunks.as_mut_ptr().add(first + chunk).cast(), bytes);
                    if VNNI {
                        // 每个 i16 最多累加 4 个 ±127 的量化码，不会饱和。
                        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
                        sums = _mm256_add_epi16(sums, pairs);
                    } else {
                        _mm256_store_si256(
                            self.magnitudes.as_mut_ptr().add(first + chunk).cast(),
                            _mm256_abs_epi8(bytes),
                        );
                    }
                }
                if VNNI {
                    let products = _mm256_madd_epi16(sums, _mm256_set1_epi16(-128));
                    let halves = _mm_add_epi32(
                        _mm256_castsi256_si128(products),
                        _mm256_extracti128_si256::<1>(products),
                    );
                    let pairs = _mm_hadd_epi32(halves, halves);
                    self.corrections[index] = _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
                }
                *self.descales.get_unchecked_mut(index) = peak / 127.0;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe fn quantize_blocks_wasm(&mut self, input: &[f32]) {
        use std::arch::wasm32::*;

        let block = self.block;
        let sign_mask = u32x4_splat(0x8000_0000);
        let half = f32x4_splat(0.5);
        let one = f32x4_splat(1.0);
        let upper = f32x4_splat(127.0);
        let lower = f32x4_splat(-127.0);
        let zero = i32x4_splat(0);
        for index in 0..input.len() / block {
            unsafe {
                let source = input.as_ptr().add(index * block);
                let mut peaks = f32x4_splat(0.0);
                let mut invalid = zero;
                for vector in 0..block / 4 {
                    let value = v128_load(source.add(vector * 4).cast());
                    peaks = f32x4_pmax(peaks, f32x4_abs(value));
                    invalid = v128_or(invalid, f32x4_sub(value, value));
                }
                if v128_any_true(invalid) {
                    self.zero_block(index, f32::NAN);
                    continue;
                }
                let p2 = f32x4_pmax(peaks, i32x4_shuffle::<2, 3, 2, 3>(peaks, peaks));
                let peak = f32x4_extract_lane::<0>(p2).max(f32x4_extract_lane::<1>(p2));
                if peak < MIN_PEAK {
                    self.zero_block(index, 0.0);
                    continue;
                }
                let scale = f32x4_splat(127.0 / peak);
                let first = index * block / CHUNK;
                for chunk in 0..block / CHUNK {
                    let chunk_ptr = self.chunks.as_mut_ptr().add(first + chunk).cast::<v128>();
                    let mag_ptr = self
                        .magnitudes
                        .as_mut_ptr()
                        .add(first + chunk)
                        .cast::<v128>();
                    for half_chunk in 0..2 {
                        let integers: [v128; 4] = std::array::from_fn(|part| {
                            let value = f32x4_mul(
                                v128_load(
                                    source
                                        .add(chunk * CHUNK + half_chunk * 16 + part * 4)
                                        .cast(),
                                ),
                                scale,
                            );
                            let truncated = f32x4_trunc(value);
                            let fraction = f32x4_abs(f32x4_sub(value, truncated));
                            let away = v128_and(
                                f32x4_ge(fraction, half),
                                v128_or(one, v128_and(value, sign_mask)),
                            );
                            let rounded = f32x4_add(truncated, away);
                            let clamped = f32x4_pmax(f32x4_pmin(rounded, upper), lower);
                            i32x4_trunc_sat_f32x4(clamped)
                        });
                        let bytes = i8x16_narrow_i16x8(
                            i16x8_narrow_i32x4(integers[0], integers[1]),
                            i16x8_narrow_i32x4(integers[2], integers[3]),
                        );
                        v128_store(chunk_ptr.add(half_chunk), bytes);
                        v128_store(mag_ptr.add(half_chunk), i8x16_abs(bytes));
                    }
                }
                *self.descales.get_unchecked_mut(index) = peak / 127.0;
            }
        }
    }
}

/// 量化成文件中的字节布局（见 [`matrix_bytes`]）。与 ncnn 的 minmax 分块量化和 llama.cpp 的
/// Q8_0 相同：每块 absmax / 127 为还原系数，码四舍五入并限制在 ±127。
pub fn encode(values: &[f32], rows: usize, columns: usize, block: usize) -> Vec<u8> {
    let blocks = blocks(columns, block);
    let mut descales = Vec::with_capacity(rows * blocks * SCALE_BYTES);
    let mut codes = vec![0_u8; rows * blocks * block];
    for row in 0..rows {
        let row_values = &values[row * columns..(row + 1) * columns];
        for index in 0..blocks {
            let end = ((index + 1) * block).min(columns);
            let part = &row_values[index * block..end];
            let peak = part
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            let descale = peak / 127.0;
            descales.extend_from_slice(&descale.to_le_bytes());
            if peak > 0.0 {
                for (offset, value) in part.iter().enumerate() {
                    let code = (value / descale).round().clamp(-127.0, 127.0) as i8;
                    codes[(row * blocks + index) * block + offset] = code as u8;
                }
            }
        }
    }
    descales.extend_from_slice(&codes);
    descales
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4::test_support::pseudo_random;
    use crate::q4::{Linear, Weight, linear, linear_many};

    const BLOCKS: [usize; 2] = [32, 64];

    fn matrix(rows: usize, columns: usize, block: usize, seed: u64) -> (Vec<f32>, Q8Matrix) {
        let values = pseudo_random(rows * columns, seed);
        let bytes = encode(&values, rows, columns, block);
        (values, Q8Matrix::new(rows, columns, block, bytes).unwrap())
    }

    fn activation(input: &[f32], block: usize) -> Activation {
        let mut activation = Activation::default();
        activation.int8.quantize(input, block);
        activation
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn compact_q8_0_matches_f32_panels_and_keeps_fallbacks() {
        if !has_avx_vnni() || !std::arch::is_x86_feature_detected!("f16c") {
            return;
        }
        let (rows, columns) = (19, CHUNK * 3);
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let mut codes = Vec::new();
        for block in 0..rows * (columns / CHUNK) {
            // 正负零、最小次正规数、最大有限值、负系数与普通非整数系数。
            let bits: u16 = [0, 0x8000, 1, 0x8001, 0x7bff, 0xb803, 0x21cd][block % 7];
            packed.extend_from_slice(&bits.to_le_bytes());
            scales.extend_from_slice(&crate::math::f16_to_f32(bits).to_le_bytes());
            for k in 0..CHUNK {
                let code = ((block * 17 + k * 91) % 255) as i16 - 127;
                packed.push(code as u8);
                codes.push(code as u8);
            }
        }
        scales.extend_from_slice(&codes);
        let full = Q8Matrix::new(rows, columns, CHUNK, scales).unwrap();
        let convert = |data| {
            crate::GgufMatrix::new(crate::GgmlType::Q8_0, rows, columns, data)
                .unwrap()
                .into_optimal_weight()
                .unwrap()
        };
        let Weight::Q8(compact) = convert(packed.clone()) else {
            panic!("valid Q8_0 must hit the Q8 kernel");
        };
        assert!(matches!(compact.descales, PanelScales::F16(_)));
        let (raw_codes, expanded) = compact.row_major();
        assert_eq!(raw_codes, full.row_major().0);
        for (i, value) in expanded.into_iter().enumerate() {
            assert_eq!(value.to_bits(), full.descale(i / 3, i % 3).to_bits());
        }
        let activations: Vec<_> = (0..13)
            .map(|seed| activation(&pseudo_random(columns, 123 + seed), CHUNK))
            .collect();
        let bias = pseudo_random(rows, 9);
        for count in 1..=activations.len() {
            let mut output = vec![f32::INFINITY; rows * count];
            unsafe {
                compact.compute_rows(
                    &activations[..count],
                    1..rows,
                    Some(&bias),
                    output.as_mut_ptr().add(1),
                    rows,
                );
            }
            for token in 0..count {
                assert_eq!(output[token * rows], f32::INFINITY);
                for row in 1..rows {
                    assert_eq!(
                        output[token * rows + row].to_bits(),
                        full.row_scalar(&activations[token].int8, row, Some(&bias))
                            .to_bits()
                    );
                }
            }
        }
        for value in [0.0, 1.0, -1.0, f32::NAN, f32::INFINITY] {
            let act = activation(&vec![value; columns], CHUNK);
            let mut output = vec![0.0; rows];
            unsafe {
                compact.compute_rows(
                    std::slice::from_ref(&act),
                    0..rows,
                    None,
                    output.as_mut_ptr(),
                    rows,
                );
            }
            for (row, actual) in output.iter().enumerate() {
                let expected = full.row_scalar(&act.int8, row, None);
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        // 没有校正表时，紧凑面板不能误入要求 f32 系数的普通 AVX2 内核。
        let mut fallback = activation(&pseudo_random(columns, 41), CHUNK);
        fallback.int8.corrections.clear();
        let mut output = vec![0.0; rows];
        unsafe {
            compact.compute_rows(
                std::slice::from_ref(&fallback),
                0..rows,
                None,
                output.as_mut_ptr(),
                rows,
            );
        }
        for (row, value) in output.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                full.row_scalar(&fallback.int8, row, None).to_bits()
            );
        }
        for bad in [0x7c00u16, 0xfc00, 0x7e00] {
            packed[..2].copy_from_slice(&bad.to_le_bytes());
            assert!(matches!(convert(packed.clone()), Weight::Gguf(_)));
        }
        packed[..2].fill(0);
        packed[2] = 0x80;
        assert!(matches!(convert(packed), Weight::Gguf(_)));
    }

    #[test]
    fn layout_places_descales_before_codes() {
        for block in BLOCKS {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&0.5_f32.to_le_bytes());
            let mut codes = vec![0_u8; block];
            codes[0] = 2;
            codes[1] = (-3_i8) as u8;
            bytes.extend_from_slice(&codes);
            let matrix = Q8Matrix::new(1, 3, block, bytes).unwrap();
            let mut row = vec![0.0; 3];
            matrix.dequantize_row(0, &mut row);
            assert_eq!(row, vec![1.0, -1.5, 0.0]);
            let output = linear(&Weight::Q8(matrix), 1, 3, &[2.0, 4.0, 1.0], None);
            assert!((output[0] - (2.0 - 6.0)).abs() < 0.05, "{}", output[0]);
        }
    }

    #[test]
    fn dequantized_rows_stay_within_half_a_step() {
        for block in BLOCKS {
            let (values, matrix) = matrix(3, 150, block, 7);
            let restored = Weight::Q8(matrix.clone()).into_f32();
            for row in 0..3 {
                for column in 0..150 {
                    let step = matrix.descale(row, column / block);
                    let index = row * 150 + column;
                    assert!(
                        (restored[index] - values[index]).abs() <= step * 0.5001,
                        "block={block} row={row} column={column}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantized_linear_tracks_dequantized_reference() {
        for block in BLOCKS {
            for (rows, columns) in [(5, 64), (4, 70), (9, 257), (3, 1024)] {
                let (_, matrix) = matrix(rows, columns, block, 11 + columns as u64);
                let input = pseudo_random(columns, 99);
                let bias = pseudo_random(rows, 5);
                let restored = Weight::Q8(matrix.clone()).into_f32();
                let expected = crate::linear::linear(&restored, rows, columns, &input, Some(&bias));
                let actual = linear(&Weight::Q8(matrix), rows, columns, &input, Some(&bias));
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert!(
                        (actual - expected).abs() < 0.01 * (columns as f32).sqrt(),
                        "block={block} {rows}x{columns}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn reused_activation_zeros_partial_invalid_and_tiny_blocks() {
        let mut reused = Activation8::default();
        for (block, previous) in [(32, 64), (64, 32)] {
            for len in [128, 127, 65, 64, 63, 33, 32, 31, 1, 0] {
                for x in [0.0, -0.25, f32::NAN, f32::INFINITY] {
                    reused.quantize(&[1.0; 128], previous);
                    let values = vec![x; len];
                    let mut fresh = Activation8::default();
                    fresh.quantize(&values, block);
                    reused.quantize(&values, block);
                    assert_eq!(reused.chunks, fresh.chunks);
                    assert_eq!(reused.magnitudes, fresh.magnitudes);
                    #[cfg(target_arch = "x86_64")]
                    assert_eq!(reused.corrections, fresh.corrections);
                    assert_eq!(reused.descales.len(), fresh.descales.len());
                    for (a, b) in reused.descales.iter().zip(&fresh.descales) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn activation_matches_ncnn_rounding() {
        for block in BLOCKS {
            let mut input = vec![0.0_f32; block];
            input[0] = 2.54;
            input[1] = -1.0;
            input[2] = 0.01;
            let mut activation = Activation8::default();
            activation.quantize(&input, block);
            let scale = 127.0_f32 / 2.54;
            assert_eq!(activation.chunks[0].0[0], 127);
            assert_eq!(activation.chunks[0].0[1], (-scale).round() as i8);
            assert_eq!(activation.chunks[0].0[2], (0.01 * scale).round() as i8);
            assert_eq!(activation.descales[0], 2.54 / 127.0);
        }
    }

    #[test]
    fn vectorized_activation_matches_scalar_quantization() {
        for block in BLOCKS {
            for columns in [block, 70, 513, 1024, 3072] {
                let mut input = pseudo_random(columns, 7 + columns as u64);
                input[columns / 3] = 250.0;
                input[0] = -0.0;
                for (index, value) in input.iter_mut().enumerate().skip(5).step_by(97) {
                    // 恰好落在 .5 上的值检验“远离零”的取整方向。
                    *value = (index % 7) as f32 + 0.5;
                }
                let mut vectorized = Activation8::default();
                vectorized.quantize(&input, block);
                let count = blocks(columns, block);
                let mut reference = Activation8 {
                    block,
                    chunks: vec![Chunk([0; CHUNK]); count * block / CHUNK],
                    magnitudes: vec![Chunk([0; CHUNK]); count * block / CHUNK],
                    descales: vec![0.0; count],
                    #[cfg(target_arch = "x86_64")]
                    corrections: Vec::new(),
                };
                for index in 0..count {
                    let end = ((index + 1) * block).min(columns);
                    reference.quantize_block(index, &input[index * block..end]);
                }
                assert_eq!(
                    vectorized.chunks, reference.chunks,
                    "block={block} columns={columns}"
                );
                #[cfg(target_arch = "x86_64")]
                if has_avx_vnni() {
                    assert!(vectorized.magnitudes.is_empty());
                    let corrections: Vec<_> = reference
                        .chunks
                        .chunks_exact(block / CHUNK)
                        .map(|part| {
                            let sum: i32 = part.iter().flat_map(|c| c.0).map(i32::from).sum();
                            -128 * sum
                        })
                        .collect();
                    assert_eq!(vectorized.corrections, corrections);
                } else {
                    assert_eq!(vectorized.magnitudes, reference.magnitudes);
                }
                #[cfg(not(target_arch = "x86_64"))]
                assert_eq!(vectorized.magnitudes, reference.magnitudes);
                assert_eq!(
                    vectorized
                        .descales
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    reference
                        .descales
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
            let mut invalid = vec![1.0_f32; block * 2];
            invalid[3] = f32::INFINITY;
            invalid[block + 1] = f32::NAN;
            let mut activation = Activation8::default();
            activation.quantize(&invalid, block);
            assert!(activation.descales.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn vectorized_paths_match_scalar_bit_for_bit() {
        for block in BLOCKS {
            for (rows, columns) in [(6, 64), (5, 70), (7, 513), (4, 1024)] {
                let (_, matrix) = matrix(rows, columns, block, 3 + rows as u64);
                let mut input = pseudo_random(columns, 17);
                input[columns / 2] = 250.0;
                input[0] = -0.0;
                let activation = activation(&input, block);
                let bias = pseudo_random(rows, 23);
                let scalar: Vec<f32> = (0..rows)
                    .map(|row| matrix.row_scalar(&activation.int8, row, Some(&bias)))
                    .collect();
                let mut dispatched = vec![0.0; rows];
                unsafe {
                    matrix.compute_rows(
                        std::slice::from_ref(&activation),
                        0..rows,
                        Some(&bias),
                        dispatched.as_mut_ptr(),
                        0,
                    )
                };
                assert_eq!(
                    scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    dispatched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "block={block} {rows}x{columns}"
                );
            }
        }
    }

    #[test]
    fn signed_int8_panels_match_scalar_with_partial_blocks_and_strided_rows() {
        // 分别检查 1、2、4、8 个 token 的分派和尾批。非对齐行和步长留空处不得写入。
        for block in BLOCKS {
            let (rows, columns, stride) = (21, 3 * block + 5, 25);
            let mut weights = pseudo_random(rows * columns, 335);
            weights[..columns].fill(1.0);
            weights[columns..2 * columns].fill(-1.0);
            weights[2 * columns..3 * columns].fill(0.0);
            let matrix =
                Q8Matrix::new(rows, columns, block, encode(&weights, rows, columns, block))
                    .unwrap();
            let bias = pseudo_random(rows, 333);
            let activations: Vec<_> = (0..12)
                .map(|token| {
                    let mut input = pseudo_random(columns, 83 + token);
                    match token % 4 {
                        0 => input.fill(-1.0),
                        1 => input.fill(1.0),
                        2 => input.fill(0.0),
                        _ => {}
                    }
                    activation(&input, block)
                })
                .collect();
            let check = |acts: &[Activation], output: &[f32]| {
                for (token, act) in acts.iter().enumerate() {
                    for row in 0..stride {
                        let expected = if row < 19 {
                            matrix.row_scalar(&act.int8, row, Some(&bias))
                        } else {
                            f32::INFINITY
                        };
                        assert_eq!(
                            output[token * stride + row].to_bits(),
                            expected.to_bits(),
                            "block={block} token={token} row={row}"
                        );
                    }
                }
            };
            for count in 1..=activations.len() {
                let acts = &activations[..count];
                let mut output = vec![f32::INFINITY; count * stride];
                for range in [0..2, 2..19] {
                    unsafe {
                        matrix.compute_rows(
                            acts,
                            range.clone(),
                            Some(&bias),
                            output.as_mut_ptr().add(range.start),
                            stride,
                        );
                    }
                }
                check(acts, &output);
            }
            // 即使当前机器有 VNNI，也从有符号码重建绝对值，强制测试纯 AVX2 点积。
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut plain = activations;
                for act in &mut plain {
                    let a = &mut act.int8;
                    a.corrections.clear();
                    a.magnitudes = a.chunks.iter().map(|c| Chunk(c.0.map(i8::abs))).collect();
                }
                for count in 1..=plain.len() {
                    let mut output = vec![f32::INFINITY; count * stride];
                    unsafe {
                        matrix.compute_rows_avx2(
                            &plain[..count],
                            0..19,
                            Some(&bias),
                            output.as_mut_ptr(),
                            stride,
                            false,
                        );
                    }
                    check(&plain[..count], &output);
                }
            }
        }
    }

    #[test]
    fn batched_tokens_match_single_token_bit_for_bit() {
        for block in BLOCKS {
            for (rows, columns, tokens) in
                [(300, 1024, 7), (9, 70, 5), (40, 128, 4), (300, 1024, 1)]
            {
                let (_, matrix) = matrix(rows, columns, block, 50 + tokens as u64);
                let weight = Weight::Q8(matrix);
                let bias = pseudo_random(rows, 3);
                let inputs = pseudo_random(columns * tokens, 61);
                let mut batched = vec![0.0; rows * tokens];
                let mut activations: Vec<Activation> =
                    (0..tokens).map(|_| Activation::default()).collect();
                linear_many(
                    &inputs,
                    &mut activations,
                    &mut [Linear {
                        weight: &weight,
                        bias: Some(&bias),
                        output: &mut batched,
                    }],
                );
                for (token, input) in inputs.chunks_exact(columns).enumerate() {
                    let single = linear(&weight, rows, columns, input, Some(&bias));
                    assert_eq!(
                        single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        batched[token * rows..(token + 1) * rows]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "block={block} {rows}x{columns} token {token}"
                    );
                }
            }
        }
    }

    #[test]
    fn zero_and_non_finite_inputs_are_handled() {
        for block in BLOCKS {
            let (_, matrix) = matrix(2, 128, block, 5);
            let weight = Weight::Q8(matrix);
            assert_eq!(linear(&weight, 2, 128, &[0.0; 128], None), vec![0.0, 0.0]);
            let mut input = vec![1.0; 128];
            input[40] = f32::NAN;
            assert!(
                linear(&weight, 2, 128, &input, None)
                    .iter()
                    .all(|v| v.is_nan())
            );
            input[40] = f32::INFINITY;
            assert!(
                linear(&weight, 2, 128, &input, None)
                    .iter()
                    .all(|v| v.is_nan())
            );
        }
    }

    #[test]
    fn zero_detection_covers_zero_descales_and_zero_codes() {
        for block in BLOCKS {
            let zero = Q8Matrix::new(2, 70, block, encode(&[0.0; 140], 2, 70, block)).unwrap();
            assert!(Weight::Q8(zero).is_zero());
            let (_, nonzero) = matrix(2, 70, block, 9);
            assert!(!Weight::Q8(nonzero).is_zero());
        }
    }

    #[test]
    fn rejects_invalid_descale_code_padding_size_and_block() {
        for block in BLOCKS {
            let valid = encode(&pseudo_random(70, 3), 1, 70, block);
            assert!(Q8Matrix::new(1, 70, block, valid.clone()).is_ok());
            for descale in [f32::NAN, f32::INFINITY] {
                let mut bytes = valid.clone();
                bytes[..4].copy_from_slice(&descale.to_le_bytes());
                assert!(Q8Matrix::new(1, 70, block, bytes).is_err());
            }
            let codes = blocks(70, block) * SCALE_BYTES;
            let mut bytes = valid.clone();
            bytes[codes] = 0x80;
            assert!(Q8Matrix::new(1, 70, block, bytes).is_err());
            let mut bytes = valid.clone();
            bytes[codes + 80] = 1;
            assert!(Q8Matrix::new(1, 70, block, bytes).is_err());
            let mut bytes = valid;
            bytes.push(0);
            assert!(Q8Matrix::new(1, 70, block, bytes).is_err());
        }
        assert_eq!(
            Q8Matrix::new(1, 16, 16, vec![0; 20]).unwrap_err(),
            Error::Unsupported("INT8 块长")
        );
        assert_eq!(matrix_bytes(2, 65, 64), Some(2 * 2 * (4 + 64)));
        assert_eq!(matrix_bytes(2, 65, 32), Some(2 * 3 * (4 + 32)));
        assert_eq!(matrix_bytes(usize::MAX, 64, 64), None);
    }
}
