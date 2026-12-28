use std::ops::Range;

use crate::gguf::{GgufMatrix, Q8KActivation, Q8KBlock};
use crate::math::Bf16;
use crate::pool::{SharedPtr, parallel_for};
use crate::q8::{Activation8, Q8Matrix};
use crate::{Error, Result};

pub const GROUP_SIZE: usize = 32;
const NIBBLE_BYTES: usize = GROUP_SIZE / 2;
const SCALE_BYTES: usize = 4;
const LANES: usize = 8;
const MIN_PEAK: f32 = 1.0e-30;
const CHUNKS_PER_THREAD: usize = 4;
#[cfg(target_arch = "x86_64")]
const PREFETCH_BYTES: usize = 4096;
const PARALLEL_WEIGHTS: usize = 65_536;
const MAX_JOBS: usize = 6;

#[derive(Debug, Clone)]
pub enum Weight {
    F32(Vec<f32>),
    Q4(Q4Matrix),
    Q8(Q8Matrix),
    /// 嵌入与 LM Head 的 bf16 存储（模型标志 FLAG_BF16_EMBEDDINGS），计算时精确扩展成 f32。
    BF16(Vec<Bf16>),
    /// 原生 GGUF 分块量化矩阵（Q4_K / Q6_K / Q5_K / Q3_K / Q2_K / IQ4_NL / IQ4_XS 等，零解压膨胀）。
    Gguf(GgufMatrix),
}

impl Default for Weight {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl Weight {
    /// 全部权重为零。Q4 只需检查每行的 scale：scale 为零时整行还原值都是零。
    pub fn is_zero(&self) -> bool {
        match self {
            Self::F32(values) => values.iter().all(|value| *value == 0.0),
            Self::Q4(matrix) => (0..matrix.rows).all(|row| matrix.row_scale(row) == 0.0),
            Self::Q8(matrix) => matrix.is_zero(),
            Self::BF16(values) => values.iter().all(|value| value.to_f32() == 0.0),
            Self::Gguf(matrix) => matrix.is_zero(),
        }
    }

    pub fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(values) => values,
            Self::Q4(matrix) => {
                let mut output = vec![0.0; matrix.rows * matrix.columns];
                if matrix.columns > 0 {
                    for (row, values) in output.chunks_exact_mut(matrix.columns).enumerate() {
                        matrix.dequantize_row(row, values);
                    }
                }
                output
            }
            Self::Q8(matrix) => {
                let mut output = vec![0.0; matrix.rows * matrix.columns];
                if matrix.columns > 0 {
                    for (row, values) in output.chunks_exact_mut(matrix.columns).enumerate() {
                        matrix.dequantize_row(row, values);
                    }
                }
                output
            }
            Self::BF16(values) => values.into_iter().map(Bf16::to_f32).collect(),
            Self::Gguf(matrix) => matrix.into_f32(),
        }
    }

    pub fn row_into(&self, row: usize, output: &mut [f32]) {
        match self {
            Self::F32(values) => {
                let columns = output.len();
                output.copy_from_slice(&values[row * columns..(row + 1) * columns]);
            }
            Self::Q4(matrix) => matrix.dequantize_row(row, output),
            Self::Q8(matrix) => matrix.dequantize_row(row, output),
            Self::BF16(values) => {
                let columns = output.len();
                for (output, value) in output
                    .iter_mut()
                    .zip(&values[row * columns..(row + 1) * columns])
                {
                    *output = value.to_f32();
                }
            }
            Self::Gguf(matrix) => matrix.dequantize_row(row, output),
        }
    }

    pub fn row(&self, row: usize, columns: usize) -> Vec<f32> {
        let mut output = vec![0.0; columns];
        self.row_into(row, &mut output);
        output
    }

    /// 便捷量化：把行主序 f32 矩阵量化为 Q8（块长 32 或 64）。
    pub fn quantize_q8(values: &[f32], rows: usize, columns: usize, block: usize) -> Result<Self> {
        let bytes = crate::q8::encode(values, rows, columns, block);
        Ok(Self::Q8(Q8Matrix::new(rows, columns, block, bytes)?))
    }

    /// 便捷量化：把行主序 f32 矩阵量化为 Q4（每 32 列一组）。
    pub fn quantize_q4(values: &[f32], rows: usize, columns: usize) -> Result<Self> {
        let bytes = encode(values, rows, columns);
        Ok(Self::Q4(Q4Matrix::new(rows, columns, bytes)?))
    }

    /// 便捷转换：把行主序 f32 矩阵无损缩减为 BF16（带宽减半）。
    pub fn from_f32_as_bf16(values: &[f32]) -> Self {
        Self::BF16(values.iter().copied().map(Bf16::from_f32).collect())
    }

    /// 用预先量化的单 token 激活计算行区间 `rows` 的点积并写入 `output`（零内部线程池分发与堆分配）。
    pub fn compute_rows_1tok(
        &self,
        input: &[f32],
        activation: &Activation,
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: &mut [f32],
    ) {
        let len = rows.len();
        assert_eq!(output.len(), len);
        if len == 0 {
            return;
        }
        let columns = input.len();
        match self {
            Self::F32(values) => unsafe {
                crate::linear::linear_rows(
                    values,
                    columns,
                    input,
                    rows,
                    bias,
                    output.as_mut_ptr(),
                    len,
                );
            },
            Self::BF16(values) => unsafe {
                crate::linear::linear_rows_bf16(
                    values,
                    columns,
                    input,
                    rows,
                    bias,
                    output.as_mut_ptr(),
                    len,
                );
            },
            Self::Q4(matrix) => unsafe {
                matrix.compute_rows(
                    std::slice::from_ref(activation),
                    rows,
                    bias,
                    output.as_mut_ptr(),
                    len,
                );
            },
            Self::Q8(matrix) => unsafe {
                matrix.compute_rows(
                    std::slice::from_ref(activation),
                    rows,
                    bias,
                    output.as_mut_ptr(),
                    len,
                );
            },
            Self::Gguf(matrix) if matrix.uses_q8k() => unsafe {
                matrix.compute_rows_q8k_single(
                    &activation.gguf.blocks[..columns / 256],
                    rows,
                    bias,
                    output.as_mut_ptr(),
                );
            },
            Self::Gguf(matrix) => unsafe {
                matrix.compute_rows(input, rows, bias, output.as_mut_ptr(), len);
            },
        }
    }
}

pub const fn groups(columns: usize) -> usize {
    columns.div_ceil(GROUP_SIZE)
}

pub fn matrix_bytes(rows: usize, columns: usize) -> Option<usize> {
    groups(columns)
        .checked_mul(1 + NIBBLE_BYTES)?
        .checked_add(SCALE_BYTES)?
        .checked_mul(rows)?
        .checked_next_multiple_of(4)
}

#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub rows: usize,
    pub columns: usize,
    groups: usize,
    bytes: Vec<u8>,
}

impl Q4Matrix {
    pub fn new(rows: usize, columns: usize, bytes: Vec<u8>) -> Result<Self> {
        let expected = matrix_bytes(rows, columns).ok_or(Error::InvalidModel("Q4 张量尺寸溢出"))?;
        if bytes.len() != expected {
            return Err(Error::InvalidModel("Q4 张量尺寸不匹配"));
        }
        let matrix = Self {
            rows,
            columns,
            groups: groups(columns),
            bytes,
        };
        for row in 0..rows {
            let scale = matrix.row_scale(row);
            if !scale.is_finite() || scale < 0.0 {
                return Err(Error::InvalidModel("Q4 缩放因子无效"));
            }
        }
        Ok(matrix)
    }

    pub fn groups(&self) -> usize {
        self.groups
    }

    pub fn row_scale(&self, row: usize) -> f32 {
        let offset = row * SCALE_BYTES;
        f32::from_le_bytes(
            self.bytes[offset..offset + SCALE_BYTES]
                .try_into()
                .expect("validated Q4 scale"),
        )
    }

    fn codes(&self) -> &[u8] {
        let start = self.rows * SCALE_BYTES;
        &self.bytes[start..start + self.rows * self.groups]
    }

    fn nibbles(&self) -> &[u8] {
        let start = self.rows * (SCALE_BYTES + self.groups);
        &self.bytes[start..start + self.rows * self.groups * NIBBLE_BYTES]
    }

    pub fn row_codes(&self, row: usize) -> &[u8] {
        &self.codes()[row * self.groups..(row + 1) * self.groups]
    }

    pub fn row_nibbles(&self, row: usize) -> &[u8] {
        let width = self.groups * NIBBLE_BYTES;
        &self.nibbles()[row * width..(row + 1) * width]
    }

    pub fn dequantize_row(&self, row: usize, output: &mut [f32]) {
        debug_assert_eq!(output.len(), self.columns);
        let scale = self.row_scale(row);
        let codes = self.row_codes(row);
        let nibbles = self.row_nibbles(row);
        for (index, value) in output.iter_mut().enumerate() {
            let step = scale * group_code(codes[index / GROUP_SIZE]);
            let byte = nibbles[index / 2];
            let nibble = if index % 2 == 0 {
                byte & 0x0f
            } else {
                byte >> 4
            };
            *value = step * f32::from(i16::from(nibble) - 8);
        }
    }

    unsafe fn compute_rows(
        &self,
        activations: &[Activation],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        assert!(rows.end <= self.rows);
        for activation in activations {
            assert!(activation.blocks.len() >= self.groups);
            assert!(activation.scales.len() >= self.groups);
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                if crate::q8::has_avx_vnni() {
                    self.compute_rows_avx2::<true>(activations, rows, bias, output, stride);
                } else {
                    self.compute_rows_avx2::<false>(activations, rows, bias, output, stride);
                }
            }
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            unsafe { self.compute_rows_wasm(activations, rows, bias, output, stride) };
            return;
        }
        #[allow(unreachable_code)]
        for (offset, row) in rows.enumerate() {
            for (token, activation) in activations.iter().enumerate() {
                let value = self.row_scalar(activation, row, bias);
                unsafe { output.add(token * stride + offset).write(value) };
            }
        }
    }

    #[cfg(test)]
    fn compute_rows_into(
        &self,
        activation: &Activation,
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: &mut [f32],
    ) {
        assert_eq!(output.len(), rows.len());
        unsafe {
            self.compute_rows(
                std::slice::from_ref(activation),
                rows,
                bias,
                output.as_mut_ptr(),
                0,
            )
        };
    }

    fn row_scalar(&self, activation: &Activation, row: usize, bias: Option<&[f32]>) -> f32 {
        let codes = self.row_codes(row);
        let nibbles = self.row_nibbles(row);
        let mut lanes = [0.0_f32; LANES];
        for group in 0..self.groups {
            let packed = &nibbles[group * NIBBLE_BYTES..(group + 1) * NIBBLE_BYTES];
            let inputs = &activation.blocks[group].codes;
            let weight = group_code(codes[group]) * activation.scales[group];
            for (lane, total) in lanes.iter_mut().enumerate() {
                let mut sum = 0_i32;
                for slot in lane * 4..lane * 4 + 4 {
                    let nibble = if slot < NIBBLE_BYTES {
                        packed[slot] & 0x0f
                    } else {
                        packed[slot - NIBBLE_BYTES] >> 4
                    };
                    sum += (i32::from(nibble) - 8) * i32::from(inputs[slot]);
                }
                *total += sum as f32 * weight;
            }
        }
        finish_row(self.row_scale(row), sum_lanes(lanes), bias, row)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline(never)] // 隔离包含 VPDPBUSD 的实例，调用前须检测 AVX-VNNI。
    unsafe fn compute_rows_avx2<const VNNI: bool>(
        &self,
        activations: &[Activation],
        rows: Range<usize>,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        use std::arch::x86_64::*;

        // 单 token decode 一次算 4 行，复用激活载荷并隐藏加法链延迟；
        // 多 token prefill 按 L2 行条带外分块、每组最多 8 个 token 复用权重条带。
        let row_bytes = self.groups * NIBBLE_BYTES;
        if activations.len() == 1 {
            let activation = &activations[0];
            let mut offset = 0;
            let count = rows.len();
            while offset + 4 <= count {
                let base = rows.start + offset;
                let nibbles = self.row_nibbles(base).as_ptr();
                for line in 0..(4 * row_bytes).div_ceil(64) {
                    _mm_prefetch::<_MM_HINT_T0>(
                        nibbles.wrapping_add(PREFETCH_BYTES + line * 64).cast(),
                    );
                }
                unsafe { self.row_quad_avx2::<VNNI>(activation, base, bias, output.add(offset)) };
                offset += 4;
            }
            while offset < count {
                let row = rows.start + offset;
                let target = unsafe { output.add(offset) };
                unsafe { self.row_tile_avx2::<1, VNNI>(activations, row, bias, target, stride) };
                offset += 1;
            }
            return;
        }
        // 每条带约 128 KB 权重，使多组 token 在 L2 中命中同一段权重行；
        // 每组最多 8 个 token 共享一次半字节解包与组缩放转换，将 prefill 解包与权重带宽减半（0-ULP 逐位一致）。
        let strip = (131_072 / row_bytes.max(1)).clamp(32, 256);
        let mut strip_offset = 0;
        while strip_offset < rows.len() {
            let strip_end = (strip_offset + strip).min(rows.len());
            let mut first = 0;
            while first < activations.len() {
                let tile = &activations[first..];
                let width = tile.len().min(8);
                let do_prefetch = first == 0;
                for offset in strip_offset..strip_end {
                    let row = rows.start + offset;
                    if do_prefetch {
                        let nibbles = self.row_nibbles(row).as_ptr();
                        for line in 0..row_bytes.div_ceil(64) {
                            _mm_prefetch::<_MM_HINT_T0>(
                                nibbles.wrapping_add(PREFETCH_BYTES + line * 64).cast(),
                            );
                        }
                    }
                    let target = unsafe { output.add(first * stride + offset) };
                    unsafe {
                        match width {
                            1 => self.row_tile_avx2::<1, VNNI>(tile, row, bias, target, stride),
                            2 => self.row_tile_avx2::<2, VNNI>(tile, row, bias, target, stride),
                            3 => self.row_tile_avx2::<3, VNNI>(tile, row, bias, target, stride),
                            4 => self.row_tile_avx2::<4, VNNI>(tile, row, bias, target, stride),
                            5 => self.row_tile_avx2::<5, VNNI>(tile, row, bias, target, stride),
                            6 => self.row_tile_avx2::<6, VNNI>(tile, row, bias, target, stride),
                            7 => self.row_tile_avx2::<7, VNNI>(tile, row, bias, target, stride),
                            _ => self.row_tile_avx2::<8, VNNI>(tile, row, bias, target, stride),
                        }
                    };
                }
                first += width;
            }
            strip_offset = strip_end;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn row_quad_avx2<const VNNI: bool>(
        &self,
        activation: &Activation,
        first_row: usize,
        bias: Option<&[f32]>,
        output: *mut f32,
    ) {
        use std::arch::x86_64::*;

        const ROWS: usize = 4;
        let groups = self.groups;
        // 按组为连续四行各检查一次范围。每个组码对应 16 个半字节对。
        let first = first_row.checked_mul(groups).expect("validated Q4 rows");
        let codes = &self.codes()[first..][..ROWS * groups];
        let packed_groups = self.nibbles().as_chunks::<NIBBLE_BYTES>().0;
        let nibbles = &packed_groups[first..][..ROWS * groups];
        let blocks = activation.blocks.as_ptr();
        let scales = activation.scales.as_ptr();
        let mask = _mm256_set1_epi8(0x0f);
        let shifts = _mm256_setr_epi64x(0, 0, 4, 4);
        let mut lanes = [_mm256_setzero_ps(); ROWS];
        for group in 0..groups {
            unsafe {
                let block = &*blocks.add(group);
                let input = _mm256_load_si256(block.codes.as_ptr().cast());
                let correction = _mm256_load_si256(block.correction.as_ptr().cast());
                let act_scale = *scales.add(group);
                for (r, lane) in lanes.iter_mut().enumerate() {
                    // r < ROWS 且 group < groups，上面已核对两个切片的全部 ROWS * groups 项。
                    let index = r * groups + group;
                    let packed = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        nibbles.as_ptr().add(index).cast::<__m128i>(),
                    ));
                    let quartets = _mm256_and_si256(_mm256_srlv_epi64(packed, shifts), mask);
                    let products = dot_quartets::<VNNI>(quartets, input, correction);
                    let weight = _mm256_set1_ps(group_code(*codes.as_ptr().add(index)) * act_scale);
                    *lane = _mm256_add_ps(*lane, _mm256_mul_ps(products, weight));
                }
            }
        }
        // 与 sum_lanes 同序，先合并每行的低高四路，再合并 0+2 和 1+3，最后相加。
        let mut halves = [_mm_setzero_ps(); ROWS];
        for (half, lane) in halves.iter_mut().zip(lanes) {
            *half = _mm_add_ps(
                _mm256_castps256_ps128(lane),
                _mm256_extractf128_ps::<1>(lane),
            );
        }
        let pair = |a, b| _mm_add_ps(_mm_movelh_ps(a, b), _mm_movehl_ps(b, a));
        let sums = _mm_hadd_ps(pair(halves[0], halves[1]), pair(halves[2], halves[3]));
        // x86-64 为小端，首行不要求 16 字节对齐。无偏置时保留乘积的负零。
        let row_scales = &self.bytes.as_chunks::<SCALE_BYTES>().0[first_row..][..ROWS];
        unsafe {
            let scales = _mm_loadu_ps(row_scales.as_ptr().cast());
            let mut values = _mm_mul_ps(scales, sums);
            if let Some(bias) = bias {
                let addends = &bias[first_row..][..ROWS];
                values = _mm_add_ps(values, _mm_loadu_ps(addends.as_ptr()));
            }
            _mm_storeu_ps(output, values);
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
            let tile = &activations[first..];
            let width = tile.len().min(3);
            for (offset, row) in rows.clone().enumerate() {
                let target = unsafe { output.add(first * stride + offset) };
                unsafe {
                    match width {
                        1 => self.row_tile_wasm::<1>(tile, row, bias, target, stride),
                        2 => self.row_tile_wasm::<2>(tile, row, bias, target, stride),
                        _ => self.row_tile_wasm::<3>(tile, row, bias, target, stride),
                    }
                }
            }
            first += width;
        }
    }

    /// WASM SIMD128 Q4 内核：直接将半字节解成有符号 i8（[-8, 7]），不需要补偿，
    /// 8 路浮点累加与 sum_lanes 归约顺序与标量／AVX2 逐位一致。
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    unsafe fn row_tile_wasm<const TOKENS: usize>(
        &self,
        activations: &[Activation],
        row: usize,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) {
        use std::arch::wasm32::*;

        #[inline(always)]
        fn dot_4lanes(nibbles: v128, inputs: v128, ones: v128) -> v128 {
            let p0 = i16x8_extmul_low_i8x16(nibbles, inputs);
            let p1 = i16x8_extmul_high_i8x16(nibbles, inputs);
            let s0 = i32x4_dot_i16x8(p0, ones);
            let s1 = i32x4_dot_i16x8(p1, ones);
            let evens = i32x4_shuffle::<0, 2, 4, 6>(s0, s1);
            let odds = i32x4_shuffle::<1, 3, 5, 7>(s0, s1);
            f32x4_convert_i32x4(i32x4_add(evens, odds))
        }

        let groups = self.groups;
        let codes = self.row_codes(row).as_ptr();
        let nibbles = self.row_nibbles(row).as_ptr();
        let inputs: [*const v128; TOKENS] =
            std::array::from_fn(|token| activations[token].blocks.as_ptr().cast());
        let scales: [*const f32; TOKENS] =
            std::array::from_fn(|token| activations[token].scales.as_ptr());
        let mask = u8x16_splat(0x0f);
        let eight = i8x16_splat(8);
        let ones = i16x8_splat(1);
        let mut lo = [f32x4_splat(0.0); TOKENS];
        let mut hi = [f32x4_splat(0.0); TOKENS];
        for group in 0..groups {
            unsafe {
                let packed = v128_load(nibbles.add(group * NIBBLE_BYTES).cast());
                let lo_nib = i8x16_sub(v128_and(packed, mask), eight);
                let hi_nib = i8x16_sub(u8x16_shr(packed, 4), eight);
                let gcode = group_code(*codes.add(group));
                for token in 0..TOKENS {
                    let weight = f32x4_splat(gcode * *scales[token].add(group));
                    let in_ptr = inputs[token].add(group * 2);
                    let in_lo = v128_load(in_ptr);
                    let in_hi = v128_load(in_ptr.add(1));
                    lo[token] = f32x4_add(
                        lo[token],
                        f32x4_mul(dot_4lanes(lo_nib, in_lo, ones), weight),
                    );
                    hi[token] = f32x4_add(
                        hi[token],
                        f32x4_mul(dot_4lanes(hi_nib, in_hi, ones), weight),
                    );
                }
            }
        }
        let scale = self.row_scale(row);
        for token in 0..TOKENS {
            let s4 = f32x4_add(lo[token], hi[token]);
            let s2 = f32x4_add(s4, i32x4_shuffle::<2, 3, 2, 3>(s4, s4));
            let total = f32x4_extract_lane::<0>(s2) + f32x4_extract_lane::<1>(s2);
            unsafe {
                output
                    .add(token * stride)
                    .write(finish_row(scale, total, bias, row));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn row_tile_avx2<const TOKENS: usize, const VNNI: bool>(
        &self,
        activations: &[Activation],
        row: usize,
        bias: Option<&[f32]>,
        output: *mut f32,
        stride: usize,
    ) -> usize {
        use std::arch::x86_64::*;

        let groups = self.groups;
        let codes = self.row_codes(row).as_ptr();
        let nibbles = self.row_nibbles(row).as_ptr();
        let inputs: [*const ActivationBlock; TOKENS] =
            std::array::from_fn(|token| activations[token].blocks.as_ptr());
        let scales: [*const f32; TOKENS] =
            std::array::from_fn(|token| activations[token].scales.as_ptr());
        let mask = _mm256_set1_epi8(0x0f);
        let shifts = _mm256_setr_epi64x(0, 0, 4, 4);
        let blocks = groups / LANES;
        let mut lanes = [_mm256_setzero_ps(); TOKENS];
        let mut weights = [[0.0_f32; LANES]; TOKENS];
        let mut group = 0;
        for block in 0..=blocks {
            let count = if block < blocks {
                unsafe {
                    let codes = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        codes.add(group).cast(),
                    )));
                    for token in 0..TOKENS {
                        let scale = _mm256_loadu_ps(scales[token].add(group));
                        _mm256_storeu_ps(weights[token].as_mut_ptr(), _mm256_mul_ps(codes, scale));
                    }
                }
                LANES
            } else {
                let count = groups - group;
                for token in 0..TOKENS {
                    for (index, weight) in weights[token][..count].iter_mut().enumerate() {
                        *weight = unsafe {
                            group_code(*codes.add(group + index))
                                * *scales[token].add(group + index)
                        };
                    }
                }
                count
            };
            for index in 0..count {
                unsafe {
                    let packed = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                        nibbles.add(group * NIBBLE_BYTES).cast::<__m128i>(),
                    ));
                    let quartets = _mm256_and_si256(_mm256_srlv_epi64(packed, shifts), mask);
                    for token in 0..TOKENS {
                        let block = &*inputs[token].add(group);
                        let input = _mm256_load_si256(block.codes.as_ptr().cast());
                        let correction = _mm256_load_si256(block.correction.as_ptr().cast());
                        let products = dot_quartets::<VNNI>(quartets, input, correction);
                        lanes[token] = _mm256_add_ps(
                            lanes[token],
                            _mm256_mul_ps(products, _mm256_broadcast_ss(&weights[token][index])),
                        );
                    }
                }
                group += 1;
            }
        }
        let scale = self.row_scale(row);
        for (token, lanes) in lanes.iter().enumerate() {
            let mut stored = [0.0_f32; LANES];
            unsafe {
                _mm256_storeu_ps(stored.as_mut_ptr(), *lanes);
                output
                    .add(token * stride)
                    .write(finish_row(scale, sum_lanes(stored), bias, row));
            }
        }
        TOKENS
    }
}

/// 每 4 个码形成一个 i32 点积。无符号半字节乘有符号激活，再加预先计算的
/// -8 × sum(a)，恰好等于 sum((w - 8) × a)。每对乘积之和至多 2 × 15 × 127，
/// AVX2 的 maddubs 不会饱和，两条路径在进入原有浮点累加前就完全相同。
///
/// # Safety
/// VNNI 为 true 时调用方必须已经检测到 AVX-VNNI。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_quartets<const VNNI: bool>(
    weights: std::arch::x86_64::__m256i,
    inputs: std::arch::x86_64::__m256i,
    correction: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let dot = if VNNI {
        let mut sum = correction;
        // 与 Q8 同样兼容 Rust 1.88，强制 VEX 编码，不依赖 AVX-512VL。
        unsafe {
            std::arch::asm!(
                "{{vex}} vpdpbusd {sum}, {w}, {a}",
                sum = inout(ymm_reg) sum,
                w = in(ymm_reg) weights,
                a = in(ymm_reg) inputs,
                options(nomem, nostack, preserves_flags),
            );
        }
        sum
    } else {
        let pairs = _mm256_maddubs_epi16(weights, inputs);
        _mm256_add_epi32(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)), correction)
    };
    _mm256_cvtepi32_ps(dot)
}

fn group_code(byte: u8) -> f32 {
    f32::from(byte as i8)
}

fn sum_lanes(lanes: [f32; LANES]) -> f32 {
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

fn finish_row(scale: f32, sum: f32, bias: Option<&[f32]>, row: usize) -> f32 {
    let value = scale * sum;
    match bias {
        Some(bias) => value + bias[row],
        None => value,
    }
}

#[derive(Debug, Default)]
pub struct Activation {
    blocks: Vec<ActivationBlock>,
    scales: Vec<f32>,
    /// INT8 权重使用的 64 元素分块激活，只在有 INT8 矩阵时量化。
    pub int8: Activation8,
    /// GGUF `Q4_K` / `Q5_K` / `Q6_K` 权重使用的 256 元素 `Q8_K` 整型激活，仅在需要时量化。
    pub gguf: Q8KActivation,
}

impl AsRef<[Q8KBlock]> for Activation {
    fn as_ref(&self) -> &[Q8KBlock] {
        &self.gguf.blocks
    }
}

/// x86-64 将同组的 32 个码和 8 个点积补偿相邻放置，内层每个 token 只需
/// 一个基址。标量和 WASM 直接使用码，仍然每组连续存放 32 字节。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(32))]
struct ActivationBlock {
    codes: [i8; GROUP_SIZE],
    #[cfg(target_arch = "x86_64")]
    correction: [i32; LANES],
}

impl Activation {
    pub fn quantize(&mut self, input: &[f32]) {
        let groups = groups(input.len());
        self.reset(groups);
        let full = input.len() / GROUP_SIZE;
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
                self.quantize_groups_avx2(&input[..full * GROUP_SIZE]);
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                self.quantize_groups_wasm(&input[..full * GROUP_SIZE]);
            }
        } else {
            for group in 0..full {
                self.quantize_group(group, &input[group * GROUP_SIZE..(group + 1) * GROUP_SIZE]);
            }
        }
        if full < groups {
            self.quantize_group(full, &input[full * GROUP_SIZE..]);
        }
    }

    fn reset(&mut self, groups: usize) {
        // 完整组会写满码和修正项，重复解码时保留已分配的存储。
        self.blocks.resize(groups, ActivationBlock::default());
        self.scales.resize(groups, 0.0);
    }

    fn quantize_group(&mut self, group: usize, values: &[f32]) {
        let block = &mut self.blocks[group];
        let mut peak = 0.0_f32;
        let mut invalid = 0_u32;
        for value in values {
            peak = peak.max(value.abs());
            invalid |= u32::from(!value.is_finite());
        }
        let Some(inverse) = group_inverse(peak, invalid) else {
            *block = ActivationBlock::default();
            self.scales[group] = if invalid != 0 { f32::NAN } else { 0.0 };
            return;
        };
        let codes = &mut block.codes;
        if values.len() < GROUP_SIZE {
            codes.fill(0);
        }
        for (index, value) in values.iter().enumerate() {
            let slot = index / 2 + (index % 2) * NIBBLE_BYTES;
            codes[slot] = (value * inverse).round_ties_even() as i8;
        }
        #[cfg(target_arch = "x86_64")]
        for (correction, quartet) in block.correction.iter_mut().zip(codes.chunks_exact(4)) {
            *correction = -8 * quartet.iter().copied().map(i32::from).sum::<i32>();
        }
        self.scales[group] = peak / 127.0;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn quantize_groups_avx2(&mut self, input: &[f32]) {
        use std::arch::x86_64::*;

        let groups = input.len() / GROUP_SIZE;
        assert!(self.blocks.len() >= groups);
        assert!(self.scales.len() >= groups);
        let absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let natural = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let split = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3,
            5, 7, 9, 11, 13, 15,
        );
        let ones = _mm256_set1_epi8(1);
        let minus_eight = _mm256_set1_epi16(-8);
        for group in 0..groups {
            unsafe {
                let source = input.as_ptr().add(group * GROUP_SIZE);
                let values = [
                    _mm256_loadu_ps(source),
                    _mm256_loadu_ps(source.add(8)),
                    _mm256_loadu_ps(source.add(16)),
                    _mm256_loadu_ps(source.add(24)),
                ];
                let mut peaks = _mm256_setzero_ps();
                let mut invalid = _mm256_setzero_ps();
                for value in values {
                    peaks = _mm256_max_ps(peaks, _mm256_and_ps(value, absolute));
                    invalid = _mm256_or_ps(invalid, _mm256_sub_ps(value, value));
                }
                let mut stored = [0.0_f32; LANES];
                _mm256_storeu_ps(stored.as_mut_ptr(), peaks);
                let peak = stored.into_iter().fold(0.0_f32, f32::max);
                let invalid = _mm256_castps_si256(invalid);
                let invalid = u32::from(_mm256_testz_si256(invalid, invalid) == 0);
                let block = self.blocks.get_unchecked_mut(group);
                let Some(inverse) = group_inverse(peak, invalid) else {
                    *block = ActivationBlock::default();
                    *self.scales.get_unchecked_mut(group) =
                        if invalid != 0 { f32::NAN } else { 0.0 };
                    continue;
                };
                let inverse = _mm256_set1_ps(inverse);
                let rounded = values.map(|value| _mm256_cvtps_epi32(_mm256_mul_ps(value, inverse)));
                let low = _mm256_packs_epi32(rounded[0], rounded[1]);
                let high = _mm256_packs_epi32(rounded[2], rounded[3]);
                let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), natural);
                let arranged = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(bytes, split), 0xd8);
                _mm256_store_si256(block.codes.as_mut_ptr().cast(), arranged);
                _mm256_store_si256(
                    block.correction.as_mut_ptr().cast(),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ones, arranged), minus_eight),
                );
                *self.scales.get_unchecked_mut(group) = peak / 127.0;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe fn quantize_groups_wasm(&mut self, input: &[f32]) {
        use std::arch::wasm32::*;

        let groups = input.len() / GROUP_SIZE;
        assert!(self.blocks.len() >= groups);
        assert!(self.scales.len() >= groups);
        let zero = i32x4_splat(0);
        for group in 0..groups {
            unsafe {
                let source = input.as_ptr().add(group * GROUP_SIZE);
                let values: [v128; 8] =
                    std::array::from_fn(|part| v128_load(source.add(part * 4).cast()));
                let mut peaks = f32x4_splat(0.0);
                let mut invalid = zero;
                for value in values {
                    peaks = f32x4_pmax(peaks, f32x4_abs(value));
                    invalid = v128_or(invalid, f32x4_sub(value, value));
                }
                let p2 = f32x4_pmax(peaks, i32x4_shuffle::<2, 3, 2, 3>(peaks, peaks));
                let peak = f32x4_extract_lane::<0>(p2).max(f32x4_extract_lane::<1>(p2));
                let invalid = u32::from(v128_any_true(invalid));
                let codes = self.blocks.as_mut_ptr().add(group).cast::<v128>();
                let Some(inverse) = group_inverse(peak, invalid) else {
                    v128_store(codes, zero);
                    v128_store(codes.add(1), zero);
                    *self.scales.get_unchecked_mut(group) =
                        if invalid != 0 { f32::NAN } else { 0.0 };
                    continue;
                };
                let inverse = f32x4_splat(inverse);
                let rounded = values
                    .map(|value| i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(value, inverse))));
                let first16 = i8x16_narrow_i16x8(
                    i16x8_narrow_i32x4(rounded[0], rounded[1]),
                    i16x8_narrow_i32x4(rounded[2], rounded[3]),
                );
                let second16 = i8x16_narrow_i16x8(
                    i16x8_narrow_i32x4(rounded[4], rounded[5]),
                    i16x8_narrow_i32x4(rounded[6], rounded[7]),
                );
                let evens =
                    i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                        first16, second16,
                    );
                let odds = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                    first16, second16,
                );
                v128_store(codes, evens);
                v128_store(codes.add(1), odds);
                *self.scales.get_unchecked_mut(group) = peak / 127.0;
            }
        }
    }
}

fn group_inverse(peak: f32, invalid: u32) -> Option<f32> {
    if invalid != 0 || peak < MIN_PEAK {
        None
    } else {
        Some(127.0 / peak)
    }
}

pub struct Linear<'a> {
    pub weight: &'a Weight,
    pub bias: Option<&'a [f32]>,
    pub output: &'a mut [f32],
}

struct Plan<'a> {
    weight: &'a Weight,
    bias: Option<&'a [f32]>,
    output: SharedPtr<f32>,
    rows: usize,
    chunk: usize,
    first_task: usize,
}

pub fn linear_many(inputs: &[f32], activations: &mut [Activation], jobs: &mut [Linear<'_>]) {
    assert!(jobs.len() <= MAX_JOBS);
    let tokens = activations.len();
    assert!(tokens > 0 && inputs.len().is_multiple_of(tokens));
    let columns = inputs.len() / tokens;
    let quantize_q4 = jobs
        .iter()
        .any(|job| matches!(job.weight, Weight::Q4(_)) && !job.output.is_empty());
    let quantize_q8k = jobs.iter().any(|job| {
        matches!(job.weight, Weight::Gguf(matrix) if matrix.uses_q8k()) && !job.output.is_empty()
    });
    let int8_block = jobs.iter().find_map(|job| match job.weight {
        Weight::Q8(matrix) if !job.output.is_empty() => Some(matrix.block()),
        _ => None,
    });
    if let Some(block) = int8_block {
        // 同一次调用中的 INT8 矩阵共用一份激活量化，块长必须相同。
        assert!(jobs.iter().all(|job| match job.weight {
            Weight::Q8(matrix) => matrix.block() == block,
            _ => true,
        }));
    }
    if quantize_q4 || int8_block.is_some() || quantize_q8k {
        // 各 token 的激活量化互不相干；prefill 时分给线程池，避免其他线程空等这一段。
        let shared = SharedPtr(activations.as_mut_ptr());
        crate::pool::parallel_units(tokens, columns, &|range| {
            for token in range {
                let activation = unsafe { &mut *shared.get().add(token) };
                let input = &inputs[token * columns..(token + 1) * columns];
                if quantize_q4 {
                    activation.quantize(input);
                }
                if let Some(block) = int8_block {
                    activation.int8.quantize(input, block);
                }
                if quantize_q8k {
                    activation.gguf.quantize(input);
                }
            }
        });
    }
    let total_rows: usize = jobs.iter().map(|job| job.output.len() / tokens).sum();
    // 8 的倍数：INT8 矩阵按 8 行一组计算，任务从组的边界开始；其他格式逐行计算，不受影响。
    let chunk = total_rows
        .div_ceil(crate::pool::threads() * CHUNKS_PER_THREAD)
        .max(1)
        .next_multiple_of(8);
    let mut plans: [Option<Plan<'_>>; MAX_JOBS] = [const { None }; MAX_JOBS];
    let mut tasks = 0;
    let mut weights = 0_usize;
    for (plan, job) in plans.iter_mut().zip(jobs.iter_mut()) {
        assert_eq!(job.output.len() % tokens, 0);
        let rows = job.output.len() / tokens;
        match job.weight {
            Weight::F32(values) => assert_eq!(values.len(), rows * columns),
            Weight::Q4(matrix) => assert!(matrix.rows == rows && matrix.columns == columns),
            Weight::Q8(matrix) => assert!(matrix.rows == rows && matrix.columns == columns),
            Weight::BF16(values) => assert_eq!(values.len(), rows * columns),
            Weight::Gguf(matrix) => assert!(matrix.rows == rows && matrix.columns == columns),
        }
        if let Some(bias) = job.bias {
            assert_eq!(bias.len(), rows);
        }
        *plan = Some(Plan {
            weight: job.weight,
            bias: job.bias,
            output: SharedPtr(job.output.as_mut_ptr()),
            rows,
            chunk,
            first_task: tasks,
        });
        tasks += rows.div_ceil(chunk);
        weights = weights.saturating_add(rows.saturating_mul(columns));
    }
    let activations = &*activations;
    let run = |task: usize| {
        let plan = plans
            .iter()
            .flatten()
            .rev()
            .find(|plan| plan.first_task <= task)
            .expect("task belongs to a plan");
        let start = (task - plan.first_task) * plan.chunk;
        let end = (start + plan.chunk).min(plan.rows);
        let output = unsafe { plan.output.get().add(start) };
        match plan.weight {
            Weight::F32(values) => unsafe {
                crate::linear::linear_rows(
                    values,
                    columns,
                    inputs,
                    start..end,
                    plan.bias,
                    output,
                    plan.rows,
                )
            },
            Weight::Q4(matrix) => unsafe {
                matrix.compute_rows(activations, start..end, plan.bias, output, plan.rows)
            },
            Weight::Q8(matrix) => unsafe {
                matrix.compute_rows(activations, start..end, plan.bias, output, plan.rows)
            },
            Weight::BF16(values) => unsafe {
                crate::linear::linear_rows_bf16(
                    values,
                    columns,
                    inputs,
                    start..end,
                    plan.bias,
                    output,
                    plan.rows,
                )
            },
            Weight::Gguf(matrix) if matrix.uses_q8k() => unsafe {
                matrix.compute_rows_q8k(activations, start..end, plan.bias, output, plan.rows)
            },
            Weight::Gguf(matrix) => unsafe {
                matrix.compute_rows(inputs, start..end, plan.bias, output, plan.rows)
            },
        }
    };
    if weights < PARALLEL_WEIGHTS {
        for task in 0..tasks {
            run(task);
        }
    } else {
        parallel_for(tasks, &run);
    }
}

pub fn linear_into(weight: &Weight, input: &[f32], output: &mut [f32]) {
    linear_many(
        input,
        &mut [Activation::default()],
        &mut [Linear {
            weight,
            bias: None,
            output,
        }],
    );
}

/// 单 token 行区间并行量化矩阵乘向量：计算 `rows` 对应输出写入 `output[..rows.len()]`，
/// 供 CPU + GPU 协同按行切分复用，结果与整矩阵 [`linear_into`] 逐位一致。
pub fn linear_rows_1tok(
    weight: &Weight,
    input: &[f32],
    rows: Range<usize>,
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let count = rows.len();
    assert_eq!(output.len(), count);
    if count == 0 {
        return;
    }
    let columns = input.len();
    let mut activation = Activation::default();
    match weight {
        Weight::Q4(_) => activation.quantize(input),
        Weight::Q8(matrix) => activation.int8.quantize(input, matrix.block()),
        Weight::Gguf(matrix) if matrix.uses_q8k() => activation.gguf.quantize(input),
        _ => {}
    }
    let total_weights = count.saturating_mul(columns);
    if total_weights < PARALLEL_WEIGHTS {
        weight.compute_rows_1tok(input, &activation, rows, bias, output);
        return;
    }
    let chunk = count
        .div_ceil(crate::pool::threads() * CHUNKS_PER_THREAD)
        .max(1)
        .next_multiple_of(8);
    let tasks = count.div_ceil(chunk);
    let out_ptr = SharedPtr(output.as_mut_ptr());
    let base = rows.start;
    let end_limit = rows.end;
    let activation = &activation;
    parallel_for(tasks, &|task| {
        let local_start = task * chunk;
        let row_start = base + local_start;
        let row_end = (row_start + chunk).min(end_limit);
        let len = row_end - row_start;
        // SAFETY: 各 task 写入互不重叠的 `output[local_start..local_start + len]`。
        let slice = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(local_start), len) };
        weight.compute_rows_1tok(input, activation, row_start..row_end, bias, slice);
    });
}

/// 通用多 token / 单 token 量化线性变换：`input` 为 `[tokens][columns]`，返回 `[tokens][rows]`。
pub fn linear(
    weight: &Weight,
    rows: usize,
    columns: usize,
    input: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    if input.is_empty() || rows == 0 {
        return Vec::new();
    }
    assert_eq!(input.len() % columns, 0);
    let tokens = input.len() / columns;
    let mut output = vec![0.0; tokens * rows];
    let mut activations: Vec<Activation> = (0..tokens).map(|_| Activation::default()).collect();
    linear_many(
        input,
        &mut activations,
        &mut [Linear {
            weight,
            bias,
            output: &mut output,
        }],
    );
    output
}

/// 最小二乘 Q4 步长搜索参数：17 个候选倍率 × 正负符号（纯 Rust 实现，
/// 相比简单 absmax/7 量化权重相对均方误差低约 32%）。
const Q4_ROW_HEADROOM: f32 = 1.3;
const Q4_GPTQ_DAMP: f64 = 0.01;
const Q4_GPTQ_BLOCK: usize = 128;
const Q4_GPTQ_HEADROOM: f64 = 1.5;

#[inline]
fn search_group_code_f32(block: &[f32; GROUP_SIZE], safe_scale: f32) -> i8 {
    let mut peak = 0.0_f32;
    for &v in block {
        peak = peak.max(v.abs());
    }
    if peak == 0.0 {
        return 0;
    }
    let base = peak / 7.0;
    let mut best_err = f32::INFINITY;
    let mut best_code = 0_i8;
    for idx in 0..17 {
        let mult = 0.8 + 0.025 * idx as f32;
        for sign in [1.0_f32, -1.0_f32] {
            let trial = base * (mult * sign);
            let inv_trial = if trial != 0.0 { 1.0 / trial } else { 1.0 };
            let mut num = 0.0_f32;
            let mut den = 0.0_f32;
            for &v in block {
                let q = (v * inv_trial).round_ties_even().clamp(-8.0, 7.0);
                num += v * q;
                den += q * q;
            }
            let fitted = if den > 0.0 { num / den } else { 0.0 };
            let code = (fitted / safe_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            let step = f32::from(code) * safe_scale;
            let inv_step = if step != 0.0 { 1.0 / step } else { 0.0 };
            let mut err = 0.0_f32;
            for &v in block {
                let rq = if step != 0.0 {
                    (v * inv_step).round_ties_even().clamp(-8.0, 7.0)
                } else {
                    0.0
                };
                let d = rq * step - v;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
    }
    best_code
}

#[inline]
fn search_group_code_f64(block: &[f64], safe_scale: f64) -> i8 {
    let mut peak = 0.0_f64;
    for &v in block {
        peak = peak.max(v.abs());
    }
    if peak == 0.0 {
        return 0;
    }
    let base = peak / 7.0;
    let mut best_err = f64::INFINITY;
    let mut best_code = 0_i8;
    for idx in 0..17 {
        let mult = 0.8 + 0.025 * idx as f64;
        for sign in [1.0_f64, -1.0_f64] {
            let trial = base * (mult * sign);
            let inv_trial = if trial != 0.0 { 1.0 / trial } else { 1.0 };
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &v in block {
                let q = (v * inv_trial).round_ties_even().clamp(-8.0, 7.0);
                num += v * q;
                den += q * q;
            }
            let fitted = num / den.max(1e-30);
            let code = (fitted / safe_scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            let step = f64::from(code) * safe_scale;
            let inv_step = if step != 0.0 { 1.0 / step } else { 0.0 };
            let mut err = 0.0_f64;
            for &v in block {
                let rq = if step != 0.0 {
                    (v * inv_step).round_ties_even().clamp(-8.0, 7.0)
                } else {
                    0.0
                };
                let d = rq * step - v;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
    }
    best_code
}

/// 最小二乘步长搜索 Q4 编码（纯 Rust 多线程并行）：
/// 对每 32 列一组尝试 17 个候选倍率与正负符号，拟合最小二乘步长并选还原误差最小者。
pub fn encode_least_squares(values: &[f32], rows: usize, columns: usize) -> Result<Vec<u8>> {
    if rows.checked_mul(columns) != Some(values.len()) {
        return Err(Error::InvalidArgument("Q4 量化输入长度与形状不符"));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidModel("权重包含非有限值"));
    }
    let total = matrix_bytes(rows, columns).ok_or(Error::InvalidModel("Q4 矩阵尺寸溢出"))?;
    let groups = groups(columns);
    let mut bytes = vec![0u8; total];
    let scales_len = rows * SCALE_BYTES;
    let codes_len = rows * groups;
    let scales_ptr = SharedPtr(bytes.as_mut_ptr());
    let codes_ptr = SharedPtr(unsafe { bytes.as_mut_ptr().add(scales_len) });
    let nibbles_ptr = SharedPtr(unsafe { bytes.as_mut_ptr().add(scales_len + codes_len) });

    let overflow = std::sync::atomic::AtomicBool::new(false);
    let row_chunk = 32;
    let chunks = rows.div_ceil(row_chunk);
    parallel_for(chunks, &|ci| {
        let scales = &scales_ptr;
        let codes = &codes_ptr;
        let nibbles = &nibbles_ptr;
        let r_start = ci * row_chunk;
        let r_end = (r_start + row_chunk).min(rows);
        let mut block = [0.0_f32; GROUP_SIZE];
        for row in r_start..r_end {
            let row_vals = &values[row * columns..(row + 1) * columns];
            let mut row_peak = 0.0_f32;
            for &v in row_vals {
                row_peak = row_peak.max(v.abs());
            }
            let row_scale = (row_peak / 7.0) * (Q4_ROW_HEADROOM / 127.0);
            if !row_scale.is_finite() {
                overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            let safe_scale = if row_scale > 0.0 { row_scale } else { 1.0 };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row_scale.to_le_bytes().as_ptr(),
                    scales.0.add(row * SCALE_BYTES),
                    SCALE_BYTES,
                );
            }
            for g in 0..groups {
                block.fill(0.0);
                let start = g * GROUP_SIZE;
                let end = (start + GROUP_SIZE).min(columns);
                block[..end - start].copy_from_slice(&row_vals[start..end]);
                let code = search_group_code_f32(&block, safe_scale);
                let step = f32::from(code) * safe_scale;
                let mut packed = [0x88_u8; NIBBLE_BYTES];
                if step != 0.0 {
                    let inv_step = 1.0 / step;
                    for (pair, slot) in packed.iter_mut().enumerate() {
                        let q0 = (block[pair * 2] * inv_step)
                            .round_ties_even()
                            .clamp(-8.0, 7.0) as i8;
                        let q1 = (block[pair * 2 + 1] * inv_step)
                            .round_ties_even()
                            .clamp(-8.0, 7.0) as i8;
                        *slot = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                    }
                }
                unsafe {
                    *codes.0.add(row * groups + g) = code as u8;
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        nibbles.0.add((row * groups + g) * NIBBLE_BYTES),
                        NIBBLE_BYTES,
                    );
                }
            }
        }
    });
    if overflow.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(Error::InvalidModel("Q4 行 scale 超出 float32 范围"));
    }
    Ok(bytes)
}

/// 下三角 Cholesky 分解：`L L^T = a`（方阵 `n × n`，行主序）；若非正定返回 `None`。
fn cholesky_lower(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let li = &l[i * n..i * n + j];
            let lj = &l[j * n..j * n + j];
            for (&a_ik, &a_jk) in li.iter().zip(lj) {
                sum -= a_ik * a_jk;
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// 计算 `H^{-1}` 的上三角 Cholesky 因子 `U`（满足 `U^T U = H^{-1}`），对应 GPTQ 误差分摊矩阵。
fn gptq_cholesky_inverse_upper(matrix: &[f64], n: usize) -> Result<Vec<f64>> {
    let diag_mean = (0..n).map(|i| matrix[i * n + i]).sum::<f64>() / n.max(1) as f64;
    let mut damp = Q4_GPTQ_DAMP * diag_mean.max(1e-12);
    let mut l_opt = None;
    for _ in 0..6 {
        let mut reg = matrix.to_vec();
        for i in 0..n {
            reg[i * n + i] += damp;
        }
        if let Some(l) = cholesky_lower(&reg, n) {
            l_opt = Some(l);
            break;
        }
        damp *= 10.0;
    }
    let l = l_opt.ok_or(Error::InvalidModel("GPTQ Hessian 无法完成 Cholesky 分解"))?;

    // 求解下三角 L^{-1}（按列并行前代）
    let mut l_inv = vec![0.0_f64; n * n];
    for j in 0..n {
        l_inv[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut sum = 0.0_f64;
            for k in j..i {
                sum += l[i * n + k] * l_inv[k * n + j];
            }
            l_inv[i * n + j] = -sum / l[i * n + i];
        }
    }

    // H^{-1} = L^{-T} L^{-1}（按行并行计算下三角，再镜像补全上三角，无写竞争）
    let mut h_inv = vec![0.0_f64; n * n];
    let h_inv_ptr = SharedPtr(h_inv.as_mut_ptr());
    let row_chunk = 16;
    let chunks = n.div_ceil(row_chunk);
    parallel_for(chunks, &|ci| {
        let out = &h_inv_ptr;
        let start = ci * row_chunk;
        let end = (start + row_chunk).min(n);
        for i in start..end {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for k in i..n {
                    sum += l_inv[k * n + i] * l_inv[k * n + j];
                }
                unsafe {
                    *out.0.add(i * n + j) = sum;
                }
            }
        }
    });
    for i in 0..n {
        for j in 0..i {
            h_inv[j * n + i] = h_inv[i * n + j];
        }
    }

    // U = L_2^T，其中 L_2 L_2^T = H^{-1}，因此 U^T U = H^{-1}
    let l2 = cholesky_lower(&h_inv, n).ok_or(Error::InvalidModel(
        "GPTQ 逆 Hessian 无法完成 Cholesky 分解",
    ))?;
    let mut u = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = l2[j * n + i];
        }
    }
    Ok(u)
}

/// 纯 Rust GPTQ 校准 Q4 量化：
/// `hessian` 为行主序 `columns × columns` 输入二阶矩 `E[x x^T]`。
pub fn encode_gptq(
    values: &[f32],
    rows: usize,
    columns: usize,
    hessian: &[f64],
) -> Result<Vec<u8>> {
    if rows.checked_mul(columns) != Some(values.len()) {
        return Err(Error::InvalidArgument("GPTQ 权重长度与形状不符"));
    }
    if columns.checked_mul(columns) != Some(hessian.len()) {
        return Err(Error::InvalidArgument("GPTQ Hessian 尺寸与列数不符"));
    }
    if values.iter().any(|v| !v.is_finite()) || hessian.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidModel("GPTQ 输入包含非有限值"));
    }
    let total = matrix_bytes(rows, columns).ok_or(Error::InvalidModel("Q4 矩阵尺寸溢出"))?;
    let groups = groups(columns);
    let width = groups * GROUP_SIZE;

    let mut mat = vec![0.0_f64; width * width];
    let mut dead = vec![false; width];
    for r in 0..columns {
        mat[r * width..r * width + columns]
            .copy_from_slice(&hessian[r * columns..(r + 1) * columns]);
    }
    for (c, is_dead) in dead.iter_mut().enumerate() {
        if c >= columns || mat[c * width + c] <= 0.0 {
            *is_dead = true;
            mat[c * width + c] = 1.0;
        }
    }
    let u = gptq_cholesky_inverse_upper(&mat, width)?;

    let mut bytes = vec![0u8; total];
    let scales_len = rows * SCALE_BYTES;
    let codes_len = rows * groups;
    let scales_ptr = SharedPtr(bytes.as_mut_ptr());
    let codes_ptr = SharedPtr(unsafe { bytes.as_mut_ptr().add(scales_len) });
    let nibbles_ptr = SharedPtr(unsafe { bytes.as_mut_ptr().add(scales_len + codes_len) });

    // 按行分块并行执行 block-128 GPTQ 误差传播
    let row_chunk = 32;
    let chunks = rows.div_ceil(row_chunk);
    parallel_for(chunks, &|ci| {
        let scales = &scales_ptr;
        let codes = &codes_ptr;
        let nibbles = &nibbles_ptr;
        let mut w_row = vec![0.0_f64; width];
        let mut err_buf = vec![0.0_f64; Q4_GPTQ_BLOCK];
        let mut q_row = vec![0_i8; width];
        let r_start = ci * row_chunk;
        let r_end = (r_start + row_chunk).min(rows);
        for row in r_start..r_end {
            w_row.fill(0.0);
            let src = &values[row * columns..(row + 1) * columns];
            let mut row_peak = 0.0_f64;
            for ((dst, &val), &is_dead) in w_row.iter_mut().zip(src).zip(&dead) {
                let v = if is_dead { 0.0 } else { f64::from(val) };
                *dst = v;
                row_peak = row_peak.max(v.abs());
            }
            let row_scale = ((row_peak / 7.0) * Q4_GPTQ_HEADROOM / 127.0) as f32;
            let safe_scale = if row_scale > 0.0 {
                f64::from(row_scale)
            } else {
                1.0
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row_scale.to_le_bytes().as_ptr(),
                    scales.0.add(row * SCALE_BYTES),
                    SCALE_BYTES,
                );
            }
            q_row.fill(0);
            let mut step = 0.0_f64;
            let mut first = 0;
            while first < width {
                let last = (first + Q4_GPTQ_BLOCK).min(width);
                let blk_len = last - first;
                for (offset, err_slot) in err_buf.iter_mut().enumerate().take(blk_len) {
                    let col = first + offset;
                    if col % GROUP_SIZE == 0 {
                        let code = search_group_code_f64(&w_row[col..col + GROUP_SIZE], safe_scale);
                        unsafe {
                            *codes.0.add(row * groups + col / GROUP_SIZE) = code as u8;
                        }
                        step = f64::from(code) * safe_scale;
                    }
                    let val = w_row[col];
                    let level = if step != 0.0 {
                        (val / step).round_ties_even().clamp(-8.0, 7.0)
                    } else {
                        0.0
                    };
                    q_row[col] = level as i8;
                    let diag = u[col * width + col];
                    let err = (val - level * step) / diag;
                    *err_slot = err;
                    let u_row = &u[col * width..];
                    for (dst, &u_val) in w_row[first + offset..first + blk_len]
                        .iter_mut()
                        .zip(&u_row[first + offset..first + blk_len])
                    {
                        *dst -= err * u_val;
                    }
                }
                if last < width {
                    for (offset, &err) in err_buf.iter().enumerate().take(blk_len) {
                        if err == 0.0 {
                            continue;
                        }
                        let u_row = &u[(first + offset) * width..];
                        for (dst, &u_val) in w_row[last..width].iter_mut().zip(&u_row[last..width])
                        {
                            *dst -= err * u_val;
                        }
                    }
                }
                first = last;
            }
            for g in 0..groups {
                let mut packed = [0u8; NIBBLE_BYTES];
                for (pair, slot) in packed.iter_mut().enumerate() {
                    let q0 = q_row[g * GROUP_SIZE + pair * 2];
                    let q1 = q_row[g * GROUP_SIZE + pair * 2 + 1];
                    *slot = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        nibbles.0.add((row * groups + g) * NIBBLE_BYTES),
                        NIBBLE_BYTES,
                    );
                }
            }
        }
    });
    Ok(bytes)
}

/// 把行主序的 f32 编码成 Q4（每 32 列一组，奇数组的组码取负，覆盖负的组码）。
pub fn encode(values: &[f32], rows: usize, columns: usize) -> Vec<u8> {
    let groups = groups(columns);
    let mut scales = Vec::new();
    let mut codes = Vec::new();
    let mut nibbles = Vec::new();
    for row in 0..rows {
        let row_values = &values[row * columns..(row + 1) * columns];
        let steps: Vec<f32> = (0..groups)
            .map(|group| {
                let end = ((group + 1) * GROUP_SIZE).min(columns);
                row_values[group * GROUP_SIZE..end]
                    .iter()
                    .fold(0.0_f32, |peak, value| peak.max(value.abs()))
                    / 7.0
            })
            .collect();
        let scale = steps.iter().copied().fold(0.0_f32, f32::max) / 127.0;
        scales.extend_from_slice(&scale.to_le_bytes());
        for (group, step) in steps.iter().enumerate() {
            let magnitude = if *step > 0.0 {
                (step / scale).ceil().clamp(1.0, 127.0) as i8
            } else {
                0
            };
            let code = if group % 2 == 1 {
                -magnitude
            } else {
                magnitude
            };
            codes.push(code as u8);
            let step = scale * f32::from(code);
            let mut packed = [0x88_u8; NIBBLE_BYTES];
            let end = ((group + 1) * GROUP_SIZE).min(columns);
            for (index, value) in row_values[group * GROUP_SIZE..end].iter().enumerate() {
                let quantized = if step != 0.0 {
                    (value / step).round_ties_even().clamp(-8.0, 7.0) as i8
                } else {
                    0
                };
                let nibble = (quantized + 8) as u8;
                if index % 2 == 0 {
                    packed[index / 2] = (packed[index / 2] & 0xf0) | nibble;
                } else {
                    packed[index / 2] = (packed[index / 2] & 0x0f) | (nibble << 4);
                }
            }
            nibbles.extend_from_slice(&packed);
        }
    }
    let mut bytes = scales;
    bytes.extend_from_slice(&codes);
    bytes.extend_from_slice(&nibbles);
    bytes.resize(matrix_bytes(rows, columns).unwrap(), 0);
    bytes
}

#[cfg(test)]
pub(crate) mod test_support {
    pub(crate) fn pseudo_random(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1_u32 << 23) as f32 - 1.0
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::pseudo_random;
    use super::*;

    fn matrix(rows: usize, columns: usize, seed: u64) -> (Vec<f32>, Q4Matrix) {
        let values = pseudo_random(rows * columns, seed);
        let matrix = Q4Matrix::new(rows, columns, encode(&values, rows, columns)).unwrap();
        (values, matrix)
    }

    #[test]
    fn layout_places_scale_code_and_nibbles() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.25_f32.to_le_bytes());
        bytes.push(2);
        bytes.push(0xa9);
        bytes.extend_from_slice(&[0x88; 15]);
        bytes.extend_from_slice(&[0; 3]);
        let matrix = Q4Matrix::new(1, 32, bytes).unwrap();
        let mut row = vec![0.0; 32];
        matrix.dequantize_row(0, &mut row);
        assert_eq!(&row[..3], &[0.5, 1.0, 0.0]);
        let mut input = vec![0.0; 32];
        input[0] = 2.0;
        input[1] = 3.0;
        let output = linear(&Weight::Q4(matrix), 1, 32, &input, None);
        assert!((output[0] - 4.0).abs() < 0.05, "{}", output[0]);
    }

    #[test]
    fn negative_group_codes_flip_the_group() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.25_f32.to_le_bytes());
        bytes.push((-2_i8) as u8);
        bytes.push(0xa9);
        bytes.extend_from_slice(&[0x88; 15]);
        bytes.extend_from_slice(&[0; 3]);
        let matrix = Q4Matrix::new(1, 32, bytes).unwrap();
        let mut row = vec![0.0; 32];
        matrix.dequantize_row(0, &mut row);
        assert_eq!(&row[..3], &[-0.5, -1.0, 0.0]);
    }

    #[test]
    fn dequantized_rows_stay_within_half_a_step() {
        let (values, matrix) = matrix(3, 70, 7);
        let restored = Weight::Q4(matrix.clone()).into_f32();
        for row in 0..3 {
            let scale = matrix.row_scale(row);
            for column in 0..70 {
                let step = scale * group_code(matrix.row_codes(row)[column / GROUP_SIZE]).abs();
                let index = row * 70 + column;
                assert!(
                    (restored[index] - values[index]).abs() <= step * 0.5001,
                    "row={row} column={column}"
                );
            }
        }
    }

    #[test]
    fn quantized_linear_tracks_dequantized_reference() {
        for (rows, columns) in [(5, 32), (4, 70), (9, 257), (3, 1024)] {
            let (_, matrix) = matrix(rows, columns, 11 + columns as u64);
            let input = pseudo_random(columns, 99);
            let bias = pseudo_random(rows, 5);
            let restored = Weight::Q4(matrix.clone()).into_f32();
            let expected = crate::linear::linear(&restored, rows, columns, &input, Some(&bias));
            let actual = linear(&Weight::Q4(matrix), rows, columns, &input, Some(&bias));
            let norm = restored
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            for (actual, expected) in actual.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() < 0.02 * norm.max(1.0),
                    "{rows}x{columns}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn reused_activation_drops_old_padding_and_corrections() {
        let mut reused = Activation::default();
        for n in [96, 95, 65, 63, 33, 32, 31, 1, 0] {
            for x in [0.0, -0.25, f32::NAN, f32::INFINITY] {
                reused.quantize(&[1.0; 96]);
                let values = vec![x; n];
                let mut fresh = Activation::default();
                fresh.quantize(&values);
                reused.quantize(&values);
                assert_eq!(reused.blocks, fresh.blocks);
                assert_eq!(reused.scales.len(), fresh.scales.len());
                for (a, b) in reused.scales.iter().zip(&fresh.scales) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn vectorized_paths_match_scalar_bit_for_bit() {
        for (rows, columns) in [(6, 32), (5, 70), (7, 513), (4, 1024)] {
            let (_, matrix) = matrix(rows, columns, 3 + rows as u64);
            let mut input = pseudo_random(columns, 17);
            input[columns / 2] = 250.0;
            input[0] = -0.0;
            let mut reference = Activation::default();
            reference.reset(groups(columns));
            for group in 0..groups(columns) {
                let end = ((group + 1) * GROUP_SIZE).min(columns);
                reference.quantize_group(group, &input[group * GROUP_SIZE..end]);
            }
            let mut activation = Activation::default();
            activation.quantize(&input);
            assert_eq!(activation.blocks, reference.blocks);
            assert_eq!(
                activation
                    .scales
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                reference
                    .scales
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            let bias = pseudo_random(rows, 23);
            let scalar: Vec<f32> = (0..rows)
                .map(|row| matrix.row_scalar(&reference, row, Some(&bias)))
                .collect();
            let mut dispatched = vec![0.0; rows];
            matrix.compute_rows_into(&activation, 0..rows, Some(&bias), &mut dispatched);
            assert_eq!(
                scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                dispatched.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn four_row_decode_preserves_reduction_and_signed_zero() {
        let (rows, columns) = (12, 1024 + 13);
        let (_, mut matrix) = matrix(rows, columns, 700);
        // 非对齐起点、两个完整四行组、三行尾部。全零输入且无偏置时，首个输出为负零。
        matrix.bytes[SCALE_BYTES..2 * SCALE_BYTES].copy_from_slice(&(-0.0_f32).to_le_bytes());
        let mut activation = Activation::default();
        let bias = pseudo_random(rows, 701);
        for input in [vec![0.0; columns], pseudo_random(columns, 702)] {
            activation.quantize(&input);
            for add in [None, Some(bias.as_slice())] {
                let mut actual = vec![f32::INFINITY; rows + 1];
                matrix.compute_rows_into(&activation, 1..rows, add, &mut actual[1..rows]);
                assert_eq!(actual[0], f32::INFINITY);
                assert_eq!(actual[rows], f32::INFINITY);
                for (row, value) in actual.iter().enumerate().take(rows).skip(1) {
                    let expected = matrix.row_scalar(&activation, row, add);
                    assert_eq!(value.to_bits(), expected.to_bits(), "row={row}");
                }
            }
        }
    }

    #[test]
    fn signed_q4_tiles_and_avx2_fallback_match_scalar_bits() {
        // 8 个整组加一组列尾，非整行起点、两次 4 行解码和剩余单行。
        let (rows, columns, stride) = (11, 8 * GROUP_SIZE + 13, 15);
        let (start, end) = (1, 10);
        let mut bytes = vec![0_u8; matrix_bytes(rows, columns).unwrap()];
        let (scales, rest) = bytes.split_at_mut(rows * SCALE_BYTES);
        let (codes, nibbles) = rest.split_at_mut(rows * groups(columns));
        for scale in scales.chunks_exact_mut(SCALE_BYTES) {
            scale.copy_from_slice(&0.003_f32.to_le_bytes());
        }
        for (index, code) in codes.iter_mut().enumerate() {
            *code = [i8::MIN as u8, 127, 0, 1, 255][index % 5];
        }
        for (index, packed) in nibbles.iter_mut().enumerate() {
            *packed = [0x00, 0xff, 0x0f, 0xf0, 0x88, 0xa4][index % 6];
        }
        let matrix = Q4Matrix::new(rows, columns, bytes).unwrap();
        let bias = pseudo_random(rows, 79);
        let activations: Vec<_> = (0..=9)
            .map(|token| {
                let mut input = pseudo_random(columns, 3 + token);
                match token {
                    0 => input.fill(-1.0),
                    1 => input.fill(1.0),
                    2 => input.fill(0.0),
                    _ => {}
                }
                let mut activation = Activation::default();
                activation.quantize(&input);
                activation
            })
            .collect();
        for count in 1..=activations.len() {
            let tile = &activations[..count];
            let mut expected = vec![f32::INFINITY.to_bits(); count * stride];
            for (token, activation) in tile.iter().enumerate() {
                for row in start..end {
                    expected[token * stride + row] =
                        matrix.row_scalar(activation, row, Some(&bias)).to_bits();
                }
            }
            let mut actual = vec![f32::INFINITY; expected.len()];
            unsafe {
                matrix.compute_rows(
                    tile,
                    start..end,
                    Some(&bias),
                    actual.as_mut_ptr().add(start),
                    stride,
                );
            }
            assert!(
                actual
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().copied()),
                "dispatch, tokens={count}"
            );
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                actual.fill(f32::INFINITY);
                unsafe {
                    matrix.compute_rows_avx2::<false>(
                        tile,
                        start..end,
                        Some(&bias),
                        actual.as_mut_ptr().add(start),
                        stride,
                    );
                }
                assert!(
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().copied()),
                    "AVX2, tokens={count}"
                );
            }
        }
    }

    #[test]
    fn parallel_dispatch_matches_serial_rows() {
        let (rows, columns) = (300, 1024);
        let (_, matrix) = matrix(rows, columns, 41);
        let input = pseudo_random(columns, 43);
        let mut activation = Activation::default();
        activation.quantize(&input);
        let mut serial = vec![0.0; rows];
        matrix.compute_rows_into(&activation, 0..rows, None, &mut serial);
        let weight = Weight::Q4(matrix);
        let mut first = vec![0.0; rows];
        let mut second = vec![0.0; rows];
        linear_many(
            &input,
            std::slice::from_mut(&mut activation),
            &mut [
                Linear {
                    weight: &weight,
                    bias: None,
                    output: &mut first,
                },
                Linear {
                    weight: &weight,
                    bias: None,
                    output: &mut second,
                },
            ],
        );
        assert_eq!(first, serial);
        assert_eq!(second, serial);
    }

    #[test]
    fn batched_tokens_match_single_token_bit_for_bit() {
        for (rows, columns, tokens) in [
            (300, 1024, 17),
            (300, 1024, 8),
            (300, 1024, 7),
            (9, 70, 9),
            (9, 70, 5),
            (40, 96, 4),
            (300, 1024, 1),
        ] {
            let (_, matrix) = matrix(rows, columns, 50 + tokens as u64);
            let weight = Weight::Q4(matrix);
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
                    "{rows}x{columns} token {token}"
                );
            }
        }
    }

    #[test]
    fn zero_and_non_finite_inputs_are_handled() {
        let (_, matrix) = matrix(2, 64, 5);
        let weight = Weight::Q4(matrix);
        assert_eq!(linear(&weight, 2, 64, &[0.0; 64], None), vec![0.0, 0.0]);
        let mut input = vec![1.0; 64];
        input[40] = f32::NAN;
        assert!(
            linear(&weight, 2, 64, &input, None)
                .iter()
                .all(|v| v.is_nan())
        );
        input[40] = f32::INFINITY;
        assert!(
            linear(&weight, 2, 64, &input, None)
                .iter()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn rejects_invalid_scale_and_size() {
        let mut bytes = vec![0x88; matrix_bytes(1, 32).unwrap()];
        bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Q4Matrix::new(1, 32, bytes.clone()).is_err());
        bytes[..4].copy_from_slice(&(-1.0_f32).to_le_bytes());
        assert!(Q4Matrix::new(1, 32, bytes.clone()).is_err());
        bytes[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        assert!(Q4Matrix::new(1, 32, bytes.clone()).is_ok());
        bytes.push(0);
        assert!(Q4Matrix::new(1, 32, bytes).is_err());
        assert_eq!(matrix_bytes(2, 33), Some(2 * (4 + 2 * 17)));
        assert_eq!(matrix_bytes(usize::MAX, 64), None);
    }

    #[test]
    fn linear_rows_1tok_matches_full_linear_bit_for_bit() {
        let (rows, columns) = (195, 128);
        let (raw, q4) = matrix(rows, columns, 77);
        let input: Vec<f32> = (0..columns)
            .map(|i| ((i * 19) % 41) as f32 * 0.05 - 1.0)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|i| (i % 13) as f32 * 0.03 - 0.2).collect();
        let weights = [
            ("f32", Weight::F32(raw.clone())),
            ("bf16", Weight::from_f32_as_bf16(&raw)),
            ("q4", Weight::Q4(q4)),
            (
                "q8_32",
                Weight::quantize_q8(&raw, rows, columns, 32).unwrap(),
            ),
            (
                "q8_64",
                Weight::quantize_q8(&raw, rows, columns, 64).unwrap(),
            ),
        ];
        for (name, weight) in weights {
            let full = linear(&weight, rows, columns, &input, Some(&bias));
            let mut split = vec![0.0_f32; rows];
            linear_rows_1tok(&weight, &input, 0..64, Some(&bias), &mut split[..64]);
            linear_rows_1tok(&weight, &input, 64..rows, Some(&bias), &mut split[64..]);
            assert_eq!(
                full.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                split.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{name} 分段与整矩阵应逐位一致"
            );
        }
    }

    #[test]
    fn least_squares_q4_validates_and_beats_absmax() {
        // 拒绝 NaN / Inf
        let mut bad = vec![0.1_f32; 64];
        bad[7] = f32::NAN;
        assert!(encode_least_squares(&bad, 2, 32).is_err());
        bad[7] = f32::INFINITY;
        assert!(encode_least_squares(&bad, 2, 32).is_err());

        // 全零矩阵产生全零还原
        let zero = encode_least_squares(&vec![0.0; 2 * 37], 2, 37).unwrap();
        let zm = Q4Matrix::new(2, 37, zero).unwrap();
        assert_eq!(zm.row_scale(0), 0.0);
        let mut out = vec![1.0; 37];
        zm.dequantize_row(1, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));

        // 含离群值的矩阵上最小二乘步长搜索的 MSE 显著低于朴素 absmax/7
        let (rows, cols) = (32, 128);
        let mut vals = pseudo_random(rows * cols, 2026);
        for r in 0..rows {
            vals[r * cols] = 4.5;
        }
        let naive = Q4Matrix::new(rows, cols, encode(&vals, rows, cols)).unwrap();
        let ls =
            Q4Matrix::new(rows, cols, encode_least_squares(&vals, rows, cols).unwrap()).unwrap();
        let mse = |m: &Q4Matrix| -> f64 {
            let mut buf = vec![0.0; cols];
            let mut sum = 0.0;
            for r in 0..rows {
                m.dequantize_row(r, &mut buf);
                for c in 0..cols {
                    let d = f64::from(buf[c] - vals[r * cols + c]);
                    sum += d * d;
                }
            }
            sum / (rows * cols) as f64
        };
        assert!(
            mse(&ls) < mse(&naive) * 0.85,
            "ls_mse={} naive_mse={}",
            mse(&ls),
            mse(&naive)
        );
    }

    #[test]
    fn gptq_reduces_hessian_weighted_output_error() {
        let (rows, cols) = (24, 64);
        let vals = pseudo_random(rows * cols, 99);
        // 构造高度相关且各列方差不均的校准输入 X (256 x 64)
        let samples = 256;
        let base = pseudo_random(samples * cols, 314);
        let mut x = vec![0.0_f64; samples * cols];
        for s in 0..samples {
            for c in 0..cols {
                let scale = if c % 8 == 0 { 6.0 } else { 0.4 };
                let corr = if c > 0 {
                    0.7 * f64::from(base[s * cols + (c - 1)])
                } else {
                    0.0
                };
                x[s * cols + c] = (f64::from(base[s * cols + c]) + corr) * scale;
            }
        }
        let mut h = vec![0.0_f64; cols * cols];
        for s in 0..samples {
            let row = &x[s * cols..(s + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += row[i] * row[j] / samples as f64;
                }
            }
        }
        let ls =
            Q4Matrix::new(rows, cols, encode_least_squares(&vals, rows, cols).unwrap()).unwrap();
        let gptq = Q4Matrix::new(rows, cols, encode_gptq(&vals, rows, cols, &h).unwrap()).unwrap();
        let output_err = |m: &Q4Matrix| -> f64 {
            let mut dq = vec![0.0; cols];
            let mut err = 0.0;
            for r in 0..rows {
                m.dequantize_row(r, &mut dq);
                for i in 0..cols {
                    let di = f64::from(dq[i] - vals[r * cols + i]);
                    for j in 0..cols {
                        let dj = f64::from(dq[j] - vals[r * cols + j]);
                        err += di * h[i * cols + j] * dj;
                    }
                }
            }
            err
        };
        assert!(
            output_err(&gptq) < output_err(&ls),
            "gptq={} should beat ls={}",
            output_err(&gptq),
            output_err(&ls)
        );
    }
}
