//! f32 矩阵乘（推理的各种层与 nncoss-train 的训练共用）：C (m×n) = A (m×k) · B (k×n)，或累加到 C 上。A、B 各自可以是行主序或
//! 转置的，于是前向的 X·Wᵀ、反向的 dY·W 与 dYᵀ·X 都是同一个函数。
//!
//! 做法与 BLIS 相同：把 A 打包成 6 行一组、B 打包成 16 列一组的面板，6×16 的微内核在 k 方向上
//! 累加（x86_64 上运行时检测 AVX2，用 12 个 256 位寄存器；其他平台用可自动向量化的通用代码）。
//! C 切成若干块分给统一线程池，每块自己打包用到的 A 与 B（多打包的部分相对计算量很小），
//! 各块互不重叠。
//!
//! 每个结果的运算顺序与分块、线程数和指令集无关：k 方向每 KC 个一段，段内从 +0 起依次加上
//! 乘积（先乘后加，不合并成 FMA），段的结果再加到 C 上（不累加时第一段直接写入）。于是 AVX2、
//! 通用代码、WASM 与 GPU 内核（nncoss-gpu-kernels 的 `nn` 模块）逐位相同。

use nncoss_core::pool::{SharedPtr, parallel_for, threads};

#[cfg(target_arch = "wasm32")]
const MR: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const MR: usize = 6;
#[cfg(target_arch = "wasm32")]
const NR: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const NR: usize = 16;
/// k 方向一次打包的长度（各架构与 GPU 逐位一致的分段长度）。
const KC: usize = 256;
/// 一块 C 最多的行数与列数（行是 MR 的倍数，列是 NR 的倍数）。
const MC: usize = 96;
const NC: usize = 512;
/// 计算量小于这个（m·n·k）时不分线程。
const SERIAL_WORK: usize = 1 << 18;

/// 矩阵的一种访问方式：第 (行, 列) 个元素在 `data` 中的位置。
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [f32],
    stride: usize,
    transposed: bool,
}

impl<'a> Matrix<'a> {
    /// 行主序：(i, j) 在 `data[i * stride + j]`。
    pub fn rows(data: &'a [f32], stride: usize) -> Self {
        Self {
            data,
            stride,
            transposed: false,
        }
    }

    /// 转置：(i, j) 在 `data[j * stride + i]`（`data` 是行主序矩阵，取它的转置）。
    pub fn transposed(data: &'a [f32], stride: usize) -> Self {
        Self {
            data,
            stride,
            transposed: true,
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn at(&self, row: usize, column: usize) -> f32 {
        if self.transposed {
            self.data[column * self.stride + row]
        } else {
            self.data[row * self.stride + column]
        }
    }
}

/// C 的一块：行 [row, row + rows)，列 [column, column + columns)。
#[derive(Clone, Copy)]
struct Tile {
    row: usize,
    rows: usize,
    column: usize,
    columns: usize,
}

/// C（行步长 `ldc`）(+)= A·B。`accumulate` 为 false 时覆盖 C。
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    m: usize,
    n: usize,
    k: usize,
    a: Matrix<'_>,
    b: Matrix<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    gemm_with(m, n, k, a, b, c, ldc, accumulate, true);
}

/// 同 [`gemm`]，只用当前线程（已经在线程池里分好工时用）。
#[allow(clippy::too_many_arguments)]
pub fn gemm_serial(
    m: usize,
    n: usize,
    k: usize,
    a: Matrix<'_>,
    b: Matrix<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    gemm_with(m, n, k, a, b, c, ldc, accumulate, false);
}

#[allow(clippy::too_many_arguments)]
fn gemm_with(
    m: usize,
    n: usize,
    k: usize,
    a: Matrix<'_>,
    b: Matrix<'_>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    parallel: bool,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= n && c.len() >= (m - 1) * ldc + n, "C 太小");
    if k == 0 {
        if !accumulate {
            for row in c.chunks_mut(ldc).take(m) {
                row[..n].fill(0.0);
            }
        }
        return;
    }
    let thread_count = threads();
    let parallel = parallel && m * n * k >= SERIAL_WORK && thread_count > 1;
    // 块的大小：线程多、矩阵小时切得细一些，让每个线程都有活。
    let (mut mc, mut nc) = (MC.min(round_up(m, MR)), NC.min(round_up(n, NR)));
    if parallel {
        let wanted = thread_count * 2;
        while m.div_ceil(mc) * n.div_ceil(nc) < wanted && (nc > NR * 4 || mc > MR * 2) {
            if nc > NR * 4 && (nc >= mc * 2 || mc <= MR * 2) {
                nc = round_up(nc / 2, NR);
            } else {
                mc = round_up(mc / 2, MR);
            }
        }
    }
    let tiles: Vec<Tile> = (0..m)
        .step_by(mc)
        .flat_map(|row| {
            (0..n).step_by(nc).map(move |column| Tile {
                row,
                rows: mc.min(m - row),
                column,
                columns: nc.min(n - column),
            })
        })
        .collect();
    let output = SharedPtr(c.as_mut_ptr());
    let run = |index: usize| {
        // 每块只写自己的行列；各块不重叠。
        unsafe { compute_tile(tiles[index], k, a, b, output.get(), ldc, accumulate) }
    };
    if parallel {
        parallel_for(tiles.len(), &run);
    } else {
        for index in 0..tiles.len() {
            run(index);
        }
    }
}

fn round_up(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple) * multiple
}

thread_local! {
    static PACKED: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const {
        std::cell::RefCell::new((Vec::new(), Vec::new()))
    };
}

/// 计算一块 C。
unsafe fn compute_tile(
    tile: Tile,
    k: usize,
    a: Matrix<'_>,
    b: Matrix<'_>,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
) {
    let row_panels = tile.rows.div_ceil(MR);
    let column_panels = tile.columns.div_ceil(NR);
    PACKED.with(|packed| {
        let (packed_a, packed_b) = &mut *packed.borrow_mut();
        packed_a.resize(row_panels * MR * KC, 0.0);
        packed_b.resize(column_panels * NR * KC, 0.0);
        let mut depth = 0;
        while depth < k {
            let kc = KC.min(k - depth);
            pack(packed_a, a, tile.row, tile.rows, depth, kc, MR, false);
            pack(packed_b, b, tile.column, tile.columns, depth, kc, NR, true);
            let overwrite = depth == 0 && !accumulate;
            for panel_row in 0..row_panels {
                let rows = MR.min(tile.rows - panel_row * MR);
                let panel_a = &packed_a[panel_row * MR * kc..(panel_row + 1) * MR * kc];
                for panel_column in 0..column_panels {
                    let columns = NR.min(tile.columns - panel_column * NR);
                    let panel_b = &packed_b[panel_column * NR * kc..(panel_column + 1) * NR * kc];
                    let mut block = [0.0f32; MR * NR];
                    kernel(kc, panel_a, panel_b, &mut block);
                    let base = (tile.row + panel_row * MR) * ldc + tile.column + panel_column * NR;
                    for row in 0..rows {
                        let target = unsafe { c.add(base + row * ldc) };
                        for column in 0..columns {
                            let value = block[row * NR + column];
                            unsafe {
                                let slot = target.add(column);
                                *slot = if overwrite { value } else { *slot + value };
                            }
                        }
                    }
                }
            }
            depth += kc;
        }
    });
}

/// 把 `source` 的 [start, start + count) 行（`columns` 为 true 时是列）与 k 方向的
/// [depth, depth + kc) 打包成每组 `width` 条的面板：组内按 k 排列，每个 k 连续放 `width` 个值，
/// 不足的补零。A 的行与 B 的列都用它（B 按列取即 (k, 列)）。
#[allow(clippy::too_many_arguments)]
fn pack(
    packed: &mut [f32],
    source: Matrix<'_>,
    start: usize,
    count: usize,
    depth: usize,
    kc: usize,
    width: usize,
    columns: bool,
) {
    // columns ^ transposed 为真时，沿 offset 方向在内存中连续，可直接块复制。
    let contiguous = columns != source.transposed;
    for (panel, chunk) in packed[..count.div_ceil(width) * width * kc]
        .chunks_exact_mut(width * kc)
        .enumerate()
    {
        let first = start + panel * width;
        let valid = width.min(start + count - first);
        if contiguous {
            for p in 0..kc {
                let slots = &mut chunk[p * width..(p + 1) * width];
                let base = (depth + p) * source.stride + first;
                slots[..valid].copy_from_slice(&source.data[base..base + valid]);
                if valid < width {
                    slots[valid..].fill(0.0);
                }
            }
        } else {
            for p in 0..kc {
                let slots = &mut chunk[p * width..(p + 1) * width];
                for (offset, slot) in slots[..valid].iter_mut().enumerate() {
                    *slot = source.data[(first + offset) * source.stride + depth + p];
                }
                if valid < width {
                    slots[valid..].fill(0.0);
                }
            }
        }
    }
}

/// MR×NR 的块：block[i][j] = Σ_p a[p][i] · b[p][j]（先乘后加，不合并 FMA）。
fn kernel(kc: usize, a: &[f32], b: &[f32], block: &mut [f32; MR * NR]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2() {
            unsafe { kernel_avx2(kc, a, b, block) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { kernel_wasm(kc, a, b, block) };
        return;
    }
    #[allow(unreachable_code)]
    kernel_generic(kc, a, b, block);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn kernel_wasm(kc: usize, a: &[f32], b: &[f32], block: &mut [f32; MR * NR]) {
    use std::arch::wasm32::*;

    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    // MR = 4, NR = 8：8 个累加器 + 2 个 B + 1 个 A = 11 个 v128，在 16 寄存器后端零溢出。
    let mut acc = [f32x4_splat(0.0); 2 * MR];
    for p in 0..kc {
        unsafe {
            let low = v128_load(b.add(p * NR).cast());
            let high = v128_load(b.add(p * NR + 4).cast());
            for i in 0..MR {
                let value = f32x4_splat(*a.add(p * MR + i));
                acc[2 * i] = f32x4_add(acc[2 * i], f32x4_mul(value, low));
                acc[2 * i + 1] = f32x4_add(acc[2 * i + 1], f32x4_mul(value, high));
            }
        }
    }
    for i in 0..MR {
        unsafe {
            v128_store(block.as_mut_ptr().add(i * NR).cast(), acc[2 * i]);
            v128_store(block.as_mut_ptr().add(i * NR + 4).cast(), acc[2 * i + 1]);
        }
    }
}

fn kernel_generic(kc: usize, a: &[f32], b: &[f32], block: &mut [f32; MR * NR]) {
    for p in 0..kc {
        let column = &a[p * MR..(p + 1) * MR];
        let row = &b[p * NR..(p + 1) * NR];
        for (i, value) in column.iter().enumerate() {
            let target = &mut block[i * NR..(i + 1) * NR];
            for (slot, other) in target.iter_mut().zip(row) {
                *slot += value * other;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_avx2(kc: usize, a: &[f32], b: &[f32], block: &mut [f32; MR * NR]) {
    use std::arch::x86_64::*;
    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 2 * MR];
    for p in 0..kc {
        unsafe {
            let low = _mm256_loadu_ps(b.add(p * NR));
            let high = _mm256_loadu_ps(b.add(p * NR + 8));
            for i in 0..MR {
                let value = _mm256_broadcast_ss(&*a.add(p * MR + i));
                acc[2 * i] = _mm256_add_ps(acc[2 * i], _mm256_mul_ps(value, low));
                acc[2 * i + 1] = _mm256_add_ps(acc[2 * i + 1], _mm256_mul_ps(value, high));
            }
        }
    }
    for i in 0..MR {
        unsafe {
            _mm256_storeu_ps(block.as_mut_ptr().add(i * NR), acc[2 * i]);
            _mm256_storeu_ps(block.as_mut_ptr().add(i * NR + 8), acc[2 * i + 1]);
        }
    }
}

#[cfg(all(nncoss_gpu, not(test)))]
const GPU_GEMM_WORK: usize = 1 << 23;
#[cfg(all(nncoss_gpu, test))]
const GPU_GEMM_WORK: usize = 1 << 16;

#[cfg(nncoss_gpu)]
thread_local! {
    static ACTIVE_GPU: std::cell::RefCell<Option<std::sync::Arc<nncoss_gpu::nn::Context>>> =
        const { std::cell::RefCell::new(None) };
}

/// 在当前线程作用域内将 [`forward`] / [`backward_input`] / [`backward_weight`] 的大矩阵乘
/// 自动卸载到指定 GPU/Hybrid 设备（与 CPU BLIS 路径 0-ULP 逐位一致；退出或 panic 时自动恢复）。
pub fn with_device<R>(device: &crate::device::Device, f: impl FnOnce() -> R) -> R {
    #[cfg(nncoss_gpu)]
    {
        let next = match device {
            crate::device::Device::Gpu(ctx) | crate::device::Device::Hybrid(ctx) => {
                Some(ctx.clone())
            }
            crate::device::Device::Cpu => None,
        };
        struct Guard(Option<std::sync::Arc<nncoss_gpu::nn::Context>>);
        impl Drop for Guard {
            fn drop(&mut self) {
                ACTIVE_GPU.with(|cell| *cell.borrow_mut() = self.0.take());
            }
        }
        let prev = ACTIVE_GPU.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), next));
        let _guard = Guard(prev);
        f()
    }
    #[cfg(not(nncoss_gpu))]
    {
        let _ = device;
        f()
    }
}

#[cfg(nncoss_gpu)]
fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    if rows * cols >= 1 << 16 {
        nncoss_core::pool::parallel_chunks_mut(&mut dst, rows, rows * 4, &|c, dst_col| {
            for (r, d) in dst_col.iter_mut().enumerate() {
                *d = src[r * cols + c];
            }
        });
    } else {
        for r in 0..rows {
            let row = &src[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c * rows + r] = row[c];
            }
        }
    }
    dst
}

#[cfg(nncoss_gpu)]
#[allow(clippy::too_many_arguments)]
fn try_gpu_forward(
    a_rows: &[f32],
    b_t_rows: &[f32],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
    add: bool,
) -> bool {
    if m == 0 || n == 0 || k == 0 || m.saturating_mul(n).saturating_mul(k) < GPU_GEMM_WORK {
        return false;
    }
    let ctx = ACTIVE_GPU.with(|cell| cell.borrow().clone());
    let Some(ctx) = ctx else {
        return false;
    };
    let Ok(a_gpu) = ctx.upload(a_rows) else {
        return false;
    };
    let Ok(b_gpu) = ctx.upload(b_t_rows) else {
        return false;
    };
    let Ok(c_gpu) = ctx.gemm(
        &a_gpu,
        nncoss_gpu::nn::Input::Rows { offset: 0 },
        &b_gpu,
        None,
        (m, n, k),
    ) else {
        return false;
    };
    let Ok(host) = c_gpu.download() else {
        return false;
    };
    if add {
        for (d, &s) in out[..m * n].iter_mut().zip(&host) {
            *d += s;
        }
    } else {
        out[..m * n].copy_from_slice(&host);
    }
    true
}

/// out (rows×n) (+)= x (rows×k) · wᵀ，w 为 n×k 的行主序矩阵（线性层的前向）。
pub fn forward(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize, out: &mut [f32], add: bool) {
    #[cfg(nncoss_gpu)]
    if try_gpu_forward(&x[..rows * k], &w[..n * k], rows, k, n, out, add) {
        return;
    }
    gemm(
        rows,
        n,
        k,
        Matrix::rows(x, k),
        Matrix::transposed(w, k),
        out,
        n,
        add,
    );
}

/// out (rows×k) (+)= dy (rows×n) · w（线性层对输入的梯度）。
pub fn backward_input(
    dy: &[f32],
    w: &[f32],
    rows: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    add: bool,
) {
    #[cfg(nncoss_gpu)]
    if rows.saturating_mul(n).saturating_mul(k) >= GPU_GEMM_WORK
        && ACTIVE_GPU.with(|cell| cell.borrow().is_some())
    {
        let wt = transpose_2d(&w[..n * k], n, k);
        if try_gpu_forward(&dy[..rows * n], &wt, rows, n, k, out, add) {
            return;
        }
    }
    gemm(
        rows,
        k,
        n,
        Matrix::rows(dy, n),
        Matrix::rows(w, k),
        out,
        k,
        add,
    );
}

/// out (n×k) (+)= dyᵀ (n×rows) · x (rows×k)（线性层对权重的梯度）。
pub fn backward_weight(
    dy: &[f32],
    x: &[f32],
    rows: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
    add: bool,
) {
    #[cfg(nncoss_gpu)]
    if rows.saturating_mul(n).saturating_mul(k) >= GPU_GEMM_WORK
        && ACTIVE_GPU.with(|cell| cell.borrow().is_some())
    {
        let dyt = transpose_2d(&dy[..rows * n], rows, n);
        let xt = transpose_2d(&x[..rows * k], rows, k);
        if try_gpu_forward(&dyt, &xt, n, rows, k, out, add) {
            return;
        }
    }
    gemm(
        n,
        k,
        rows,
        Matrix::transposed(dy, n),
        Matrix::rows(x, k),
        out,
        k,
        add,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn naive(m: usize, n: usize, k: usize, a: Matrix<'_>, b: Matrix<'_>) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k)
                    .map(|p| f64::from(a.at(i, p)) * f64::from(b.at(p, j)))
                    .sum();
            }
        }
        c
    }

    #[test]
    fn every_layout_and_shape_matches_the_naive_product() {
        for (m, n, k) in [
            (1, 1, 1),
            (5, 17, 3),
            (7, 33, 300),
            (100, 70, 513),
            (13, 600, 64),
            (200, 9, 40),
            (64, 64, 0),
        ] {
            for (a_transposed, b_transposed) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let a_data = values(m * k, 1 + m as u64);
                let b_data = values(k * n, 7 + n as u64);
                let a = if a_transposed {
                    Matrix::transposed(&a_data, m)
                } else {
                    Matrix::rows(&a_data, k)
                };
                let b = if b_transposed {
                    Matrix::transposed(&b_data, k)
                } else {
                    Matrix::rows(&b_data, n)
                };
                let expected = naive(m, n, k, a, b);
                // C 比 n 宽（ldc > n），多出的列不能被改。
                let ldc = n + 3;
                let mut c = vec![9.0f32; m * ldc];
                gemm(m, n, k, a, b, &mut c, ldc, false);
                let mut serial = vec![9.0f32; m * ldc];
                gemm_serial(m, n, k, a, b, &mut serial, ldc, false);
                for i in 0..m {
                    for j in 0..n {
                        let (got, want) = (c[i * ldc + j], expected[i * n + j]);
                        assert!(
                            (f64::from(got) - want).abs() < 1e-3,
                            "{m}×{n}×{k} ({i},{j}): {got} {want}"
                        );
                        assert_eq!(got, serial[i * ldc + j]);
                    }
                    for j in n..ldc {
                        assert_eq!(c[i * ldc + j], 9.0);
                    }
                }
                // 累加。
                gemm(m, n, k, a, b, &mut c, ldc, true);
                for i in 0..m {
                    for j in 0..n {
                        let want = 2.0 * expected[i * n + j];
                        assert!((f64::from(c[i * ldc + j]) - want).abs() < 2e-3);
                    }
                }
            }
        }
    }

    #[test]
    fn linear_layer_helpers_agree_with_each_other() {
        let (rows, k, n) = (9, 20, 11);
        let x = values(rows * k, 3);
        let w = values(n * k, 4);
        let dy = values(rows * n, 5);
        let mut y = vec![0.0; rows * n];
        forward(&x, &w, rows, k, n, &mut y, false);
        let mut dx = vec![0.0; rows * k];
        backward_input(&dy, &w, rows, n, k, &mut dx, false);
        let mut dw = vec![0.0; n * k];
        backward_weight(&dy, &x, rows, n, k, &mut dw, false);
        // ⟨dy, x·wᵀ⟩ = ⟨dx, x⟩ = ⟨dw, w⟩（同一个双线性型的三种算法）。
        let dot =
            |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>();
        let total = dot(&dy, &y);
        assert!((total - dot(&dx, &x)).abs() < 1e-3);
        assert!((total - dot(&dw, &w)).abs() < 1e-3);
    }
}
