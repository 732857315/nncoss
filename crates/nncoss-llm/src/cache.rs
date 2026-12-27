use crate::math::{Bf16, Scalar, f16_to_f32, f32_to_f16};
use crate::{Error, KvPrecision, Result};

pub(crate) trait KvValue: Scalar {
    /// 为 true 时每个位置、每个 KV 头另存一个缩放系数，真实值 = 系数 × to_f32()。
    const SCALED: bool = false;

    fn from_f32(value: f32) -> Self;

    fn store(values: &[f32], output: &mut [Self]) {
        for (slot, value) in output.iter_mut().zip(values) {
            *slot = Self::from_f32(*value);
        }
    }

    /// 存入一行（一个位置的一个 KV 头），返回这一行的缩放系数。
    fn store_row(values: &[f32], output: &mut [Self]) -> f32 {
        Self::store(values, output);
        1.0
    }
}

impl KvValue for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }
}

/// bf16 权重（嵌入与 LM Head）借用同一套点积：`to_f32` 是精确扩展，结果与 f32 权重逐位相同。
impl KvValue for Bf16 {
    fn from_f32(value: f32) -> Self {
        Bf16::from_f32(value)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct F16(pub u16);

impl Scalar for F16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16_to_f32(self.0)
    }
}

impl KvValue for F16 {
    fn from_f32(value: f32) -> Self {
        Self(f32_to_f16(value))
    }

    fn store(values: &[f32], output: &mut [Self]) {
        let length = values.len().min(output.len());
        #[cfg(target_arch = "x86_64")]
        let done = if std::arch::is_x86_feature_detected!("f16c") {
            unsafe { store_f16c(&values[..length], &mut output[..length]) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        for (slot, value) in output[done..length].iter_mut().zip(&values[done..length]) {
            *slot = Self::from_f32(*value);
        }
    }
}

/// 对称 int8：每行按绝对值最大值缩放到 ±127，系数单独存放。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct I8(pub i8);

impl Scalar for I8 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self.0)
    }
}

impl KvValue for I8 {
    const SCALED: bool = true;

    fn from_f32(value: f32) -> Self {
        Self(value.round().clamp(-127.0, 127.0) as i8)
    }

    fn store_row(values: &[f32], output: &mut [Self]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { store_row_i8_avx2(values, output) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return unsafe { store_row_i8_wasm(values, output) };
        }
        #[allow(unreachable_code)]
        {
            let peak = values
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            if !peak.is_finite() || peak == 0.0 {
                output[..values.len()].fill(Self(0));
                return if peak.is_finite() { 0.0 } else { peak };
            }
            let inverse = 127.0 / peak;
            for (slot, value) in output.iter_mut().zip(values) {
                *slot = Self::from_f32(value * inverse);
            }
            peak / 127.0
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn store_f16c(values: &[f32], output: &mut [F16]) -> usize {
    use std::arch::x86_64::*;

    let blocks = values.len().min(output.len()) / 8;
    for block in 0..blocks {
        unsafe {
            let packed = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(
                values.as_ptr().add(block * 8),
            ));
            _mm_storeu_si128(output.as_mut_ptr().add(block * 8).cast(), packed);
        }
    }
    blocks * 8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store_row_i8_avx2(values: &[f32], output: &mut [I8]) -> f32 {
    use std::arch::x86_64::*;

    let length = values.len().min(output.len());
    let peak = values[..length]
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    if !peak.is_finite() || peak == 0.0 {
        output[..length].fill(I8(0));
        return if peak.is_finite() { 0.0 } else { peak };
    }
    let inverse = 127.0 / peak;
    let scale = _mm256_set1_ps(inverse);
    let absolute = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let upper = _mm256_set1_ps(127.0);
    let lower = _mm256_set1_ps(-127.0);
    let natural = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let blocks = length / 32;
    for block in 0..blocks {
        unsafe {
            let source = values.as_ptr().add(block * 32);
            let integers: [__m256i; 4] = std::array::from_fn(|part| {
                let value = _mm256_mul_ps(_mm256_loadu_ps(source.add(part * 8)), scale);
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
            _mm256_storeu_si256(output.as_mut_ptr().add(block * 32).cast(), bytes);
        }
    }
    for index in blocks * 32..length {
        output[index] = I8::from_f32(values[index] * inverse);
    }
    peak / 127.0
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn store_row_i8_wasm(values: &[f32], output: &mut [I8]) -> f32 {
    use std::arch::wasm32::*;

    let length = values.len().min(output.len());
    let peak = values[..length]
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    if !peak.is_finite() || peak == 0.0 {
        output[..length].fill(I8(0));
        return if peak.is_finite() { 0.0 } else { peak };
    }
    let inverse = 127.0 / peak;
    let scale = f32x4_splat(inverse);
    let sign_mask = u32x4_splat(0x8000_0000);
    let half = f32x4_splat(0.5);
    let one = f32x4_splat(1.0);
    let upper = f32x4_splat(127.0);
    let lower = f32x4_splat(-127.0);
    let blocks = length / 16;
    for block in 0..blocks {
        unsafe {
            let source = values.as_ptr().add(block * 16);
            let integers: [v128; 4] = std::array::from_fn(|part| {
                let value = f32x4_mul(v128_load(source.add(part * 4).cast()), scale);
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
            v128_store(output.as_mut_ptr().add(block * 16).cast(), bytes);
        }
    }
    for index in blocks * 16..length {
        output[index] = I8::from_f32(values[index] * inverse);
    }
    peak / 127.0
}

#[derive(Debug)]
struct LayerCache<T> {
    keys: Vec<T>,
    values: Vec<T>,
    key_scales: Vec<f32>,
    value_scales: Vec<f32>,
    capacity: usize,
}

impl<T: KvValue> LayerCache<T> {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            key_scales: Vec::new(),
            value_scales: Vec::new(),
            capacity: 0,
        }
    }

    fn reserve(
        &mut self,
        minimum: usize,
        heads: usize,
        head_dim: usize,
        maximum: usize,
    ) -> Result<()> {
        if minimum <= self.capacity {
            return Ok(());
        }
        let doubled = self.capacity.saturating_mul(2);
        let capacity = doubled.max(16).min(maximum).max(minimum);
        let length = capacity
            .checked_mul(heads)
            .and_then(|length| length.checked_mul(head_dim))
            .ok_or(Error::InvalidArgument("KV Cache 尺寸溢出"))?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(length)
            .map_err(|_| Error::Allocation)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(length)
            .map_err(|_| Error::Allocation)?;
        let scale_length = if T::SCALED { capacity * heads } else { 0 };
        let mut key_scales = Vec::new();
        let mut value_scales = Vec::new();
        key_scales
            .try_reserve_exact(scale_length)
            .and_then(|()| value_scales.try_reserve_exact(scale_length))
            .map_err(|_| Error::Allocation)?;
        keys.resize(length, T::default());
        values.resize(length, T::default());
        key_scales.resize(scale_length, 0.0);
        value_scales.resize(scale_length, 0.0);
        let old = self.capacity * head_dim;
        let new = capacity * head_dim;
        for head in 0..heads.min(self.keys.len().checked_div(old).unwrap_or(0)) {
            keys[head * new..head * new + old]
                .copy_from_slice(&self.keys[head * old..(head + 1) * old]);
            values[head * new..head * new + old]
                .copy_from_slice(&self.values[head * old..(head + 1) * old]);
            if T::SCALED {
                let (old, new) = (self.capacity, capacity);
                key_scales[head * new..head * new + old]
                    .copy_from_slice(&self.key_scales[head * old..(head + 1) * old]);
                value_scales[head * new..head * new + old]
                    .copy_from_slice(&self.value_scales[head * old..(head + 1) * old]);
            }
        }
        self.keys = keys;
        self.values = values;
        self.key_scales = key_scales;
        self.value_scales = value_scales;
        self.capacity = capacity;
        Ok(())
    }

    fn write(&mut self, position: usize, keys: &[f32], values: &[f32], head_dim: usize) {
        for (head, (keys, values)) in keys
            .chunks_exact(head_dim)
            .zip(values.chunks_exact(head_dim))
            .enumerate()
        {
            let row = head * self.capacity + position;
            let start = row * head_dim;
            let key_scale = T::store_row(keys, &mut self.keys[start..start + head_dim]);
            let value_scale = T::store_row(values, &mut self.values[start..start + head_dim]);
            if T::SCALED {
                self.key_scales[row] = key_scale;
                self.value_scales[row] = value_scale;
            }
        }
    }

    fn view(&self) -> KvView<'_, T> {
        KvView {
            keys: &self.keys,
            values: &self.values,
            key_scales: &self.key_scales,
            value_scales: &self.value_scales,
            capacity: self.capacity,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct KvView<'a, T> {
    pub keys: &'a [T],
    pub values: &'a [T],
    /// 仅 int8 缓存使用，布局为 [头 × 容量 + 位置]；其他精度为空。
    pub key_scales: &'a [f32],
    pub value_scales: &'a [f32],
    pub capacity: usize,
}

/// 一段 K/V 行各自的缩放系数，键的系数乘到注意力分数上，值的系数乘到注意力权重上。
pub(crate) type RowScales<'a> = Option<(&'a [f32], &'a [f32])>;

impl<'a, T> KvView<'a, T> {
    pub fn head(&self, head: usize, count: usize, head_dim: usize) -> (&'a [T], &'a [T]) {
        let start = head * self.capacity * head_dim;
        let end = start + count * head_dim;
        (&self.keys[start..end], &self.values[start..end])
    }

    pub fn scales(&self, head: usize, count: usize) -> RowScales<'a> {
        if self.key_scales.is_empty() {
            return None;
        }
        let start = head * self.capacity;
        Some((
            &self.key_scales[start..start + count],
            &self.value_scales[start..start + count],
        ))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum KvLayer<'a> {
    F32(KvView<'a, f32>),
    F16(KvView<'a, F16>),
    I8(KvView<'a, I8>),
}

#[derive(Debug)]
enum Layers {
    F32(Vec<LayerCache<f32>>),
    F16(Vec<LayerCache<F16>>),
    I8(Vec<LayerCache<I8>>),
}

#[derive(Debug)]
pub(crate) struct KvCache {
    layers: Layers,
    heads: usize,
    head_dim: usize,
    len: usize,
}

impl KvCache {
    pub fn new(layer_count: usize, heads: usize, head_dim: usize, precision: KvPrecision) -> Self {
        let layers = match precision {
            KvPrecision::F32 => Layers::F32((0..layer_count).map(|_| LayerCache::new()).collect()),
            KvPrecision::F16 => Layers::F16((0..layer_count).map(|_| LayerCache::new()).collect()),
            KvPrecision::I8 => Layers::I8((0..layer_count).map(|_| LayerCache::new()).collect()),
        };
        Self {
            layers,
            heads,
            head_dim,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// 以 token 为行写入一整批 K/V。写入前只扩容一次，避免逐行增长时反复搬移旧的头。
    pub fn write(
        &mut self,
        layer: usize,
        position: usize,
        keys: &[f32],
        values: &[f32],
        maximum: usize,
    ) -> Result<()> {
        let kv_dim = self.heads * self.head_dim;
        if kv_dim == 0
            || keys.is_empty()
            || !keys.len().is_multiple_of(kv_dim)
            || values.len() != keys.len()
        {
            return Err(Error::InvalidArgument("K/V 维度不一致"));
        }
        let count = keys.len() / kv_dim;
        if count > maximum.saturating_sub(position) {
            return Err(Error::InvalidArgument("KV Cache 位置超出上限"));
        }
        let (heads, head_dim) = (self.heads, self.head_dim);
        fn store<T: KvValue>(
            cache: &mut LayerCache<T>,
            positions: std::ops::Range<usize>,
            keys: &[f32],
            values: &[f32],
            heads: usize,
            head_dim: usize,
            maximum: usize,
        ) -> Result<()> {
            // 给预填充后的生成留出余量，避免首步 decode 立即搬移所有头。
            // 单步生成仍沿用几何扩容，已分配的空间足够时不主动扩容。
            let minimum = if positions.len() > 1 && positions.end > cache.capacity {
                positions.end.saturating_add(16).min(maximum)
            } else {
                positions.end
            };
            cache.reserve(minimum, heads, head_dim, maximum)?;
            let width = heads * head_dim;
            for (pos, (k, v)) in
                positions.zip(keys.chunks_exact(width).zip(values.chunks_exact(width)))
            {
                cache.write(pos, k, v, head_dim);
            }
            Ok(())
        }
        let range = position..position + count;
        match &mut self.layers {
            Layers::F32(layers) => store(
                &mut layers[layer],
                range,
                keys,
                values,
                heads,
                head_dim,
                maximum,
            ),
            Layers::F16(layers) => store(
                &mut layers[layer],
                range,
                keys,
                values,
                heads,
                head_dim,
                maximum,
            ),
            Layers::I8(layers) => store(
                &mut layers[layer],
                range,
                keys,
                values,
                heads,
                head_dim,
                maximum,
            ),
        }
    }

    pub fn layer(&self, layer: usize) -> KvLayer<'_> {
        match &self.layers {
            Layers::F32(layers) => KvLayer::F32(layers[layer].view()),
            Layers::F16(layers) => KvLayer::F16(layers[layer].view()),
            Layers::I8(layers) => KvLayer::I8(layers[layer].view()),
        }
    }

    pub fn precision(&self) -> KvPrecision {
        match self.layers {
            Layers::F32(_) => KvPrecision::F32,
            Layers::F16(_) => KvPrecision::F16,
            Layers::I8(_) => KvPrecision::I8,
        }
    }

    pub fn finish_tokens(&mut self, count: usize) {
        self.len += count;
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    #[cfg(test)]
    pub fn append(
        &mut self,
        layer: usize,
        keys: &[f32],
        values: &[f32],
        maximum: usize,
    ) -> Result<()> {
        self.write(layer, self.len, keys, values, maximum)
    }

    #[cfg(test)]
    pub fn finish_token(&mut self) {
        self.finish_tokens(1);
    }

    #[cfg(test)]
    fn entry(&self, layer: usize, position: usize, head: usize, values: bool) -> Vec<f32> {
        fn read<T: KvValue>(
            view: KvView<'_, T>,
            position: usize,
            head: usize,
            head_dim: usize,
            values: bool,
        ) -> Vec<f32> {
            let (keys, value_rows) = view.head(head, position + 1, head_dim);
            let rows = if values { value_rows } else { keys };
            let scale = view
                .scales(head, position + 1)
                .map_or(1.0, |(keys, value_rows)| {
                    let scales = if values { value_rows } else { keys };
                    scales[position]
                });
            rows[position * head_dim..(position + 1) * head_dim]
                .iter()
                .map(|value| scale * value.to_f32())
                .collect()
        }
        match self.layer(layer) {
            KvLayer::F32(view) => read(view, position, head, self.head_dim, values),
            KvLayer::F16(view) => read(view, position, head, self.head_dim, values),
            KvLayer::I8(view) => read(view, position, head, self.head_dim, values),
        }
    }

    #[cfg(test)]
    fn capacity(&self, layer: usize) -> usize {
        match self.layer(layer) {
            KvLayer::F32(view) => view.capacity,
            KvLayer::F16(view) => view.capacity,
            KvLayer::I8(view) => view.capacity,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_grows_without_losing_history_and_reuses_capacity_after_reset() {
        for precision in [KvPrecision::F32, KvPrecision::F16] {
            let mut cache = KvCache::new(1, 2, 2, precision);
            for token in 0..40 {
                let value = token as f32;
                cache
                    .append(
                        0,
                        &[value, 1.0, -value, 0.5],
                        &[value, 2.0, 3.0, -value],
                        64,
                    )
                    .unwrap();
                cache.finish_token();
            }
            assert_eq!(cache.len(), 40);
            assert_eq!(cache.entry(0, 7, 0, false), vec![7.0, 1.0]);
            assert_eq!(cache.entry(0, 7, 1, false), vec![-7.0, 0.5]);
            assert_eq!(cache.entry(0, 39, 0, true), vec![39.0, 2.0]);
            assert_eq!(cache.entry(0, 39, 1, true), vec![3.0, -39.0]);
            assert_eq!(cache.entry(0, 3, 1, true), vec![3.0, -3.0]);
            let capacity = cache.capacity(0);
            cache.reset();
            cache
                .append(0, &[9.0, 1.0, 4.0, 4.0], &[8.0, 2.0, 5.0, 5.0], 64)
                .unwrap();
            assert_eq!(cache.capacity(0), capacity);
            assert_eq!(cache.entry(0, 0, 0, false), vec![9.0, 1.0]);
            assert_eq!(cache.entry(0, 0, 1, true), vec![5.0, 5.0]);
        }
    }

    #[test]
    fn i8_cache_keeps_per_row_scales_through_growth() {
        let mut cache = KvCache::new(1, 2, 4, KvPrecision::I8);
        let rows: Vec<[f32; 8]> = (0..40)
            .map(|token| {
                let value = token as f32 + 1.0;
                [value, -0.5, 0.25, 0.0, -value * 3.0, 1.0, 2.0, 0.1]
            })
            .collect();
        for row in &rows {
            cache
                .append(0, row, &row.map(|value| value * 0.5), 64)
                .unwrap();
            cache.finish_token();
        }
        for (position, row) in rows.iter().enumerate() {
            for head in 0..2 {
                let expected = &row[head * 4..(head + 1) * 4];
                let peak = expected
                    .iter()
                    .fold(0.0_f32, |peak, value| peak.max(value.abs()));
                for (stored, original) in cache.entry(0, position, head, false).iter().zip(expected)
                {
                    assert!(
                        (stored - original).abs() <= peak / 254.0 + 1e-6,
                        "{stored} {original}"
                    );
                }
                for (stored, original) in cache.entry(0, position, head, true).iter().zip(expected)
                {
                    assert!((stored - original * 0.5).abs() <= peak / 508.0 + 1e-6);
                }
            }
        }
        let mut zero = KvCache::new(1, 1, 2, KvPrecision::I8);
        zero.append(0, &[0.0, 0.0], &[0.0, -0.0], 4).unwrap();
        assert_eq!(zero.entry(0, 0, 0, false), vec![0.0, 0.0]);
    }

    #[test]
    fn f16_storage_rounds_values() {
        let mut cache = KvCache::new(1, 1, 2, KvPrecision::F16);
        cache
            .append(0, &[0.1, 70000.0], &[1.0 / 3.0, -2.5], 4)
            .unwrap();
        assert_eq!(
            cache.entry(0, 0, 0, false),
            vec![f16_to_f32(f32_to_f16(0.1)), f32::INFINITY]
        );
        assert_eq!(cache.entry(0, 0, 0, true)[1], -2.5);
        assert!((cache.entry(0, 0, 0, true)[0] - 1.0 / 3.0).abs() < 1e-3);
    }

    #[test]
    fn bulk_f16_store_matches_scalar_conversion() {
        let values: Vec<f32> = (0..1037_i32)
            .map(|index| ((index as f32) * 0.731).sin() * 10f32.powi(index % 13 - 6))
            .chain([0.0, -0.0, 65520.0, -1e-9, f32::INFINITY, 70000.0])
            .collect();
        let mut bulk = vec![F16::default(); values.len()];
        F16::store(&values, &mut bulk);
        for (value, stored) in values.iter().zip(&bulk) {
            assert_eq!(stored.0, f32_to_f16(*value), "{value:e}");
        }
    }

    #[test]
    fn oversized_growth_reports_allocation_error_without_mutation() {
        let mut layer = LayerCache::<f32>::new();
        let result = layer.reserve(1, 1, usize::MAX / 32, usize::MAX);
        assert_eq!(result, Err(Error::Allocation));
        assert_eq!(layer.capacity, 0);
        assert!(layer.keys.is_empty() && layer.values.is_empty());
    }

    #[test]
    fn mismatched_dimensions_are_rejected() {
        let mut cache = KvCache::new(1, 2, 2, KvPrecision::F32);
        assert!(cache.append(0, &[1.0; 4], &[1.0; 3], 8).is_err());
        assert!(cache.append(0, &[1.0; 2], &[1.0; 2], 8).is_err());
        assert!(cache.write(0, 8, &[1.0; 4], &[1.0; 4], 8).is_err());
        assert!(cache.write(0, 7, &[1.0; 8], &[1.0; 8], 8).is_err());
        assert!(cache.write(0, usize::MAX, &[1.0; 4], &[1.0; 4], 8).is_err());
        assert!(cache.write(0, 0, &[], &[], 8).is_err());
        assert_eq!(cache.capacity(0), 0);
    }

    #[test]
    fn batched_write_reserves_once_and_preserves_heads_and_scales() {
        for precision in [KvPrecision::F32, KvPrecision::F16, KvPrecision::I8] {
            let mut batch = KvCache::new(1, 2, 2, precision);
            let mut single = KvCache::new(1, 2, 2, precision);
            let keys: Vec<_> = (0..41 * 4).map(|i| i as f32 * 0.1 - 4.0).collect();
            let values: Vec<_> = keys.iter().rev().copied().collect();
            for (k, v) in keys.chunks_exact(4).zip(values.chunks_exact(4)) {
                single.append(0, k, v, 64).unwrap();
                single.finish_token();
            }
            batch.write(0, 0, &keys[..76], &values[..76], 64).unwrap();
            assert_eq!(batch.capacity(0), 35);
            batch.write(0, 19, &keys[76..], &values[76..], 64).unwrap();
            assert_eq!(batch.capacity(0), 64);
            for pos in 0..41 {
                for head in 0..2 {
                    for value in [false, true] {
                        assert_eq!(
                            batch.entry(0, pos, head, value),
                            single.entry(0, pos, head, value)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn decode_after_prefill_reuses_storage_and_stays_within_context() {
        for precision in [KvPrecision::F32, KvPrecision::F16, KvPrecision::I8] {
            let mut cache = KvCache::new(1, 2, 64, precision);
            let k = vec![0.5; 256 * 128];
            let v = vec![-0.75; 256 * 128];
            cache.write(0, 0, &k, &v, 259).unwrap();
            let capacity = cache.capacity(0);
            assert_eq!(capacity, 259);
            cache.write(0, 256, &k[..128], &v[..128], 259).unwrap();
            assert_eq!(cache.capacity(0), capacity);
            for head in 0..2 {
                for values in [false, true] {
                    assert_eq!(
                        cache.entry(0, 255, head, values),
                        cache.entry(0, 256, head, values)
                    );
                }
            }
        }
    }

    #[test]
    fn truncate_rewinds_positions_and_keeps_capacity() {
        let mut cache = KvCache::new(1, 1, 1, KvPrecision::F32);
        for token in 0..5 {
            cache
                .append(0, &[token as f32], &[token as f32], 8)
                .unwrap();
            cache.finish_token();
        }
        let capacity = cache.capacity(0);
        cache.truncate(2);
        assert_eq!(cache.len(), 2);
        cache.truncate(10);
        assert_eq!(cache.len(), 2);
        cache.append(0, &[7.0], &[7.0], 8).unwrap();
        cache.finish_token();
        assert_eq!(cache.entry(0, 2, 0, false), vec![7.0]);
        assert_eq!(cache.entry(0, 1, 0, false), vec![1.0]);
        assert_eq!(cache.capacity(0), capacity);
    }
}
