//! 张量的小工具：维度重排（加载时把 PyTorch 的权重排成计算需要的顺序）与逐元素运算。

use nncoss_core::pool::parallel_chunks_mut;

/// 维度重排：`data` 的形状为 `shape`（行主序），返回 `order` 指定的维度顺序的副本，
/// 即结果的第 i 维是原来的第 `order[i]` 维（与 PyTorch 的 `permute` 相同）。
pub fn permute(data: &[f32], shape: &[usize], order: &[usize]) -> Vec<f32> {
    assert_eq!(shape.len(), order.len(), "permute 的维数不一致");
    assert_eq!(
        data.len(),
        shape.iter().product::<usize>(),
        "permute 的数据长度不符"
    );
    let rank = shape.len();
    let mut strides = vec![1; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    let new_shape: Vec<usize> = order.iter().map(|axis| shape[*axis]).collect();
    let new_strides: Vec<usize> = order.iter().map(|axis| strides[*axis]).collect();
    let mut out = Vec::with_capacity(data.len());
    let mut index = vec![0usize; rank];
    let mut source = 0;
    for _ in 0..data.len() {
        out.push(data[source]);
        // 结果按行主序推进，原数据中的位置随之加减。
        for axis in (0..rank).rev() {
            index[axis] += 1;
            source += new_strides[axis];
            if index[axis] < new_shape[axis] {
                break;
            }
            source -= new_strides[axis] * new_shape[axis];
            index[axis] = 0;
        }
    }
    out
}

/// 二维转置：`[rows][columns]` → `[columns][rows]`。
pub fn transpose(data: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    permute(data, &[rows, columns], &[1, 0])
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// target += source（逐元素，AVX2 与标量 0-ULP 逐位一致）。
pub fn add(target: &mut [f32], source: &[f32]) {
    let len = target.len().min(source.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { add_avx2(&mut target[..len], &source[..len]) };
        return;
    }
    for (target, source) in target[..len].iter_mut().zip(&source[..len]) {
        *target += source;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2(target: &mut [f32], source: &[f32]) {
    use std::arch::x86_64::*;

    let (tp, sp) = (target.as_mut_ptr(), source.as_ptr());
    let mut i = 0;
    while i + 8 <= target.len() {
        unsafe {
            let t = _mm256_loadu_ps(tp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(tp.add(i), _mm256_add_ps(t, s));
        }
        i += 8;
    }
    while i < target.len() {
        target[i] += source[i];
        i += 1;
    }
}

/// target += source（逐元素，并行）。
pub fn add_parallel(target: &mut [f32], source: &[f32]) {
    let n = target.len().min(source.len());
    const BLOCK: usize = 4096;
    parallel_chunks_mut(&mut target[..n], BLOCK, BLOCK, &|idx, dst| {
        let start = idx * BLOCK;
        add(dst, &source[start..start + dst.len()]);
    });
}

/// 每一行（`scale.len()` 个值）：target += scale ⊙ update（层缩放的残差连接，AVX2 0-ULP 逐位一致）。
pub fn add_scaled(target: &mut [f32], update: &[f32], scale: &[f32]) {
    let width = scale.len();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2();
    parallel_chunks_mut(target, width, width, &|row, dst| {
        let src = &update[row * width..row * width + dst.len()];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { add_scaled_avx2(dst, src, scale) };
            return;
        }
        for ((target, update), scale) in dst.iter_mut().zip(src).zip(scale) {
            *target += scale * update;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled_avx2(target: &mut [f32], update: &[f32], scale: &[f32]) {
    use std::arch::x86_64::*;

    let len = target.len().min(update.len()).min(scale.len());
    let (tp, up, sp) = (target.as_mut_ptr(), update.as_ptr(), scale.as_ptr());
    let mut i = 0;
    while i + 8 <= len {
        unsafe {
            let t = _mm256_loadu_ps(tp.add(i));
            let u = _mm256_loadu_ps(up.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(tp.add(i), _mm256_add_ps(t, _mm256_mul_ps(s, u)));
        }
        i += 8;
    }
    while i < len {
        target[i] += scale[i] * update[i];
        i += 1;
    }
}

/// 每一行加上同一个向量（例如位置编码之外的偏置）。
pub fn add_rows(target: &mut [f32], row: &[f32]) {
    for target in target.chunks_exact_mut(row.len()) {
        add(target, row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permute_matches_index_definition() {
        let shape = [2, 3, 4];
        let data: Vec<f32> = (0..24).map(|value| value as f32).collect();
        let out = permute(&data, &shape, &[2, 0, 1]);
        for a in 0..2 {
            for b in 0..3 {
                for c in 0..4 {
                    assert_eq!(out[(c * 2 + a) * 3 + b], data[(a * 3 + b) * 4 + c]);
                }
            }
        }
        assert_eq!(
            transpose(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert_eq!(permute(&[5.0], &[], &[]), [5.0]);
    }
}
