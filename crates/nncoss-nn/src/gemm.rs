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

use std::sync::OnceLock;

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
/// 配合 `panel_column` 外、`panel_row` 内的循环顺序，`panel_b`（16×256 = 16 KB）常驻 L1，
/// `packed_a`（96×256 = 96 KB）常驻 L2。
const MC: usize = 96;
const NC: usize = 512;
/// 计算量小于这个（m·n·k）时不分线程。
const SERIAL_WORK: usize = 1 << 18;
/// 预打包 B 时，计算量达到该阈值且跨多个行块复用时先一次性并行打包 B。
const PREPACK_B_WORK: usize = 1 << 15;

thread_local! {
    /// 可选 CPU 近似快速模式（`--approximate` 且仅在 CPU 上显式启用时生效）：允许 AVX2+FMA 乘加融合。
    /// 默认 `false`，保证 CPU ↔ GPU ↔ WASM 严格 0-ULP 逐位一致。
    static CPU_APPROXIMATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// 在当前线程作用域内设置 CPU 近似快速模式（启用 AVX2+FMA；退出或 panic 时自动恢复）。
pub fn with_cpu_approximate<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            CPU_APPROXIMATE.with(|flag| flag.set(self.0));
        }
    }
    let prev = CPU_APPROXIMATE.with(|flag| flag.replace(enabled));
    let _guard = Guard(prev);
    f()
}

#[inline]
pub fn cpu_approximate() -> bool {
    CPU_APPROXIMATE.with(std::cell::Cell::get)
}

/// 预打包的右矩阵 B（k × n）：按 k 方向 `KC = 256` 分段、每段内按 `NR` 列面板连续排列。
///
/// 静态权重（[`Linear`](crate::layers::Linear)、[`Conv2d`](crate::layers::Conv2d)、
/// [`Conv1d`](crate::layers::Conv1d)）在首次 CPU 前向时懒打包一次并缓存，后续所有前向与
/// 所有分块零打包开销，且运算顺序与动态打包路径完全一致（0-ULP 逐位相同）。
#[derive(Debug, Clone)]
pub struct PackedB {
    k: usize,
    n: usize,
    n_padded: usize,
    data: Vec<f32>,
}

impl PackedB {
    /// 将 `b`（逻辑形状 `k × n`）打包为 BLIS 面板布局。
    pub fn pack(b: Matrix<'_>, k: usize, n: usize) -> Self {
        let n_padded = round_up(n, NR);
        if k == 0 || n == 0 {
            return Self {
                k,
                n,
                n_padded,
                data: Vec::new(),
            };
        }
        let mut data = vec![0.0f32; k * n_padded];
        let col_panels = n_padded / NR;
        let depth_blocks = k.div_ceil(KC);
        let total_work = k.saturating_mul(n);
        if total_work >= PREPACK_B_WORK && col_panels >= 2 && threads() > 1 {
            let ptr = SharedPtr(data.as_mut_ptr());
            let tasks = depth_blocks * col_panels;
            parallel_for(tasks, &|task| {
                let db = task / col_panels;
                let pc = task % col_panels;
                let depth = db * KC;
                let kc = KC.min(k - depth);
                let first = pc * NR;
                let valid = NR.min(n - first);
                let dst_offset = depth * n_padded + pc * NR * kc;
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr.get().add(dst_offset), NR * kc) };
                pack_one_panel(dst, b, first, valid, depth, kc, NR, true);
            });
        } else {
            let mut depth = 0;
            while depth < k {
                let kc = KC.min(k - depth);
                let block = &mut data[depth * n_padded..(depth + kc) * n_padded];
                pack(block, b, 0, n, depth, kc, NR, true);
                depth += kc;
            }
        }
        Self {
            k,
            n,
            n_padded,
            data,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    #[inline]
    fn panel(&self, depth: usize, kc: usize, panel_column: usize) -> &[f32] {
        let start = depth * self.n_padded + panel_column * NR * kc;
        &self.data[start..start + NR * kc]
    }
}

/// 静态权重的懒预打包缓存：首次 CPU 调用时打包一次，克隆或权重变更时自动重置，GPU 专属路径零开销。
#[derive(Default)]
pub struct PackedBCache {
    packed: OnceLock<Box<PackedB>>,
}

impl PackedBCache {
    pub fn get_or_pack(&self, data: &[f32], k: usize, n: usize, transposed: bool) -> &PackedB {
        self.packed.get_or_init(|| {
            let matrix = if transposed {
                Matrix::transposed(data, k)
            } else {
                Matrix::rows(data, n)
            };
            Box::new(PackedB::pack(matrix, k, n))
        })
    }
}

impl Clone for PackedBCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for PackedBCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PackedBCache")
    }
}

/// 单个预打包线性投影目标（用于共享输入 `A` 的多路融合 GEMM，如 Q/K/V 与 SwiGLU gate/up）。
pub struct PackedBJob<'a> {
    pub packed_b: &'a PackedB,
    pub bias: Option<&'a [f32]>,
    pub c: &'a mut [f32],
    pub ldc: usize,
}

#[derive(Clone, Copy)]
enum StoreMode<'a> {
    Overwrite,
    Accumulate,
    Bias(&'a [f32]),
}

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

/// 使用预打包权重 [`PackedB`] 计算 `C (+)= A · B [+ bias]`（多线程，零权重打包开销）。
#[allow(clippy::too_many_arguments)]
pub fn gemm_packed_b(
    m: usize,
    a: Matrix<'_>,
    b: &PackedB,
    bias: Option<&[f32]>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    gemm_packed_b_with(m, a, b, bias, c, ldc, accumulate, true);
}

/// 同 [`gemm_packed_b`]，仅在当前线程执行（供外部已并行切分的卷积等调用）。
#[allow(clippy::too_many_arguments)]
pub fn gemm_packed_b_serial(
    m: usize,
    a: Matrix<'_>,
    b: &PackedB,
    bias: Option<&[f32]>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    gemm_packed_b_with(m, a, b, bias, c, ldc, accumulate, false);
}

/// 单次共享打包 `A` 的上限（f32 个数，1M floats = 4 MiB，确保完整驻留 L3 缓存）。
const SHARED_PACKED_A_LIMIT: usize = 1 << 20;

thread_local! {
    /// 调用线程持有的共享 `PackedA` 缓冲（按每个 `KC=256` 切片并行一次性打包 `A`，跨全部列块与多路融合作业零重复打包）。
    static SHARED_PACKED_A: std::cell::RefCell<Vec<f32>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

/// 将 `A[0..m, depth..depth+kc]` 按 `MR` 行面板并行一次性打包进 `dst`（长度须 >= `m.div_ceil(MR) * MR * kc`）。
fn pack_a_parallel_slice(dst: &mut [f32], a: Matrix<'_>, m: usize, depth: usize, kc: usize) {
    let total_panels = m.div_ceil(MR);
    if total_panels == 0 || kc == 0 {
        return;
    }
    let thread_count = threads();
    if thread_count > 1 && total_panels >= 4 && m.saturating_mul(kc) >= 16_384 {
        let tasks = total_panels.min(thread_count * 4);
        let panels_per_task = total_panels.div_ceil(tasks);
        let actual_tasks = total_panels.div_ceil(panels_per_task);
        let ptr = SharedPtr(dst.as_mut_ptr());
        parallel_for(actual_tasks, &|task| {
            let p_start = task * panels_per_task;
            let p_end = (p_start + panels_per_task).min(total_panels);
            for panel in p_start..p_end {
                let first = panel * MR;
                let valid = MR.min(m - first);
                let chunk = unsafe {
                    std::slice::from_raw_parts_mut(ptr.get().add(panel * MR * kc), MR * kc)
                };
                pack_one_panel(chunk, a, first, valid, depth, kc, MR, false);
            }
        });
    } else {
        pack(dst, a, 0, m, depth, kc, MR, false);
    }
}

/// 融合多个共享同一输入 `A` 的预打包矩阵乘：每个 `KC=256` 切片并行打包一次 `A`，跨全部作业与列块共享，
/// 同时保持 `MC = 96`（16× L1 复用 `B`）并按列块优先排列以最大化 L2 局部性。
pub fn gemm_packed_b_many(m: usize, k: usize, a: Matrix<'_>, jobs: &mut [PackedBJob<'_>]) {
    if m == 0 || jobs.is_empty() {
        return;
    }
    if jobs.len() == 1 {
        let job = &mut jobs[0];
        gemm_packed_b(m, a, job.packed_b, job.bias, job.c, job.ldc, false);
        return;
    }
    let total_n: usize = jobs.iter().map(|j| j.packed_b.n).sum();
    if total_n == 0 {
        return;
    }
    for job in jobs.iter() {
        debug_assert_eq!(job.packed_b.k, k);
        assert!(
            job.packed_b.n == 0
                || (job.ldc >= job.packed_b.n && job.c.len() >= (m - 1) * job.ldc + job.packed_b.n),
            "C 太小"
        );
    }
    if k == 0 {
        for job in jobs.iter_mut() {
            fill_zero_k(m, job.packed_b.n, job.bias, job.c, job.ldc, false);
        }
        return;
    }
    let thread_count = threads();
    let approx = cpu_approximate();
    let total_work = m.saturating_mul(total_n).saturating_mul(k);
    let parallel = total_work >= SERIAL_WORK && thread_count > 1;
    let total_row_panels = m.div_ceil(MR);
    let need_a = total_row_panels * MR * KC.min(k);

    if parallel && need_a <= SHARED_PACKED_A_LIMIT {
        struct JobDesc<'a> {
            packed_b: &'a PackedB,
            bias: Option<&'a [f32]>,
            c: SharedPtr<f32>,
            ldc: usize,
        }
        #[derive(Clone, Copy)]
        struct ManyTile {
            job_idx: usize,
            row: usize,
            rows: usize,
            col: usize,
            cols: usize,
        }
        let descs: Vec<JobDesc<'_>> = jobs
            .iter_mut()
            .map(|j| JobDesc {
                packed_b: j.packed_b,
                bias: j.bias,
                c: SharedPtr(j.c.as_mut_ptr()),
                ldc: j.ldc,
            })
            .collect();
        // 优先保留大 MC（16× L1 复用 B），先沿各作业的 N 切分以喂饱异构 P+E 核心。
        let wanted = thread_count * 4;
        let mut mc = MC.min(round_up(m, MR));
        let max_n = descs.iter().map(|d| d.packed_b.n).max().unwrap_or(0);
        let mut nc = NC.min(round_up(max_n, NR));
        let tile_count = |mc: usize, nc: usize| -> usize {
            let rt = m.div_ceil(mc);
            descs.iter().map(|d| rt * d.packed_b.n.div_ceil(nc)).sum()
        };
        while tile_count(mc, nc) < wanted && (nc > NR * 2 || mc > MR * 4) {
            if nc > NR * 2 {
                nc = round_up(nc / 2, NR);
            } else {
                mc = round_up(mc / 2, MR);
            }
        }
        // 列块在外、行块在内：同一线程连续取任务时 B 面板持续留在 L2。
        let mut tiles = Vec::with_capacity(tile_count(mc, nc));
        for (job_idx, desc) in descs.iter().enumerate() {
            let n = desc.packed_b.n;
            for col in (0..n).step_by(nc) {
                let cols = nc.min(n - col);
                for row in (0..m).step_by(mc) {
                    tiles.push(ManyTile {
                        job_idx,
                        row,
                        rows: mc.min(m - row),
                        col,
                        cols,
                    });
                }
            }
        }
        SHARED_PACKED_A.with(|cell| {
            let mut packed_a = cell.borrow_mut();
            if packed_a.len() < need_a {
                packed_a.resize(need_a, 0.0);
            }
            let mut depth = 0;
            while depth < k {
                let kc = KC.min(k - depth);
                pack_a_parallel_slice(&mut packed_a[..total_row_panels * MR * kc], a, m, depth, kc);
                let packed_a_ref: &[f32] = &packed_a[..total_row_panels * MR * kc];
                parallel_for(tiles.len(), &|tile_idx| {
                    let tile = tiles[tile_idx];
                    let desc = &descs[tile.job_idx];
                    let first_pr = tile.row / MR;
                    let row_panels = tile.rows.div_ceil(MR);
                    let first_pc = tile.col / NR;
                    let col_panels = tile.cols.div_ceil(NR);
                    for pc in 0..col_panels {
                        let col = tile.col + pc * NR;
                        let cols = NR.min(tile.cols - pc * NR);
                        let panel_b = desc.packed_b.panel(depth, kc, first_pc + pc);
                        let mode = if depth > 0 {
                            StoreMode::Accumulate
                        } else if let Some(bias) = desc.bias {
                            StoreMode::Bias(&bias[col..col + cols])
                        } else {
                            StoreMode::Overwrite
                        };
                        for pr in 0..row_panels {
                            let r_cnt = MR.min(tile.rows - pr * MR);
                            let panel_a = &packed_a_ref
                                [(first_pr + pr) * MR * kc..(first_pr + pr + 1) * MR * kc];
                            let c_ptr =
                                unsafe { desc.c.get().add((tile.row + pr * MR) * desc.ldc + col) };
                            unsafe {
                                kernel_store(
                                    kc, panel_a, panel_b, c_ptr, desc.ldc, r_cnt, cols, mode,
                                    approx,
                                );
                            }
                        }
                    }
                });
                depth += kc;
            }
        });
        return;
    }

    // 超大行数或串行回退：按行块逐条带融合共享局部 packed_a。
    for job in jobs.iter_mut() {
        gemm_packed_b_with(
            m,
            a,
            job.packed_b,
            job.bias,
            job.c,
            job.ldc,
            false,
            parallel,
        );
    }
}

fn fill_zero_k(
    m: usize,
    n: usize,
    bias: Option<&[f32]>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
) {
    if let Some(bias) = bias {
        for row in c.chunks_mut(ldc).take(m) {
            row[..n].copy_from_slice(&bias[..n]);
        }
    } else if !accumulate {
        for row in c.chunks_mut(ldc).take(m) {
            row[..n].fill(0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_packed_b_with(
    m: usize,
    a: Matrix<'_>,
    b: &PackedB,
    bias: Option<&[f32]>,
    c: &mut [f32],
    ldc: usize,
    accumulate: bool,
    parallel: bool,
) {
    let (k, n) = (b.k, b.n);
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= n && c.len() >= (m - 1) * ldc + n, "C 太小");
    if let Some(bias) = bias {
        debug_assert_eq!(bias.len(), n);
        debug_assert!(!accumulate, "gemm_packed_b 不能同时指定 bias 与 accumulate");
    }
    if k == 0 {
        fill_zero_k(m, n, bias, c, ldc, accumulate);
        return;
    }
    let thread_count = threads();
    let parallel =
        parallel && m.saturating_mul(n).saturating_mul(k) >= SERIAL_WORK && thread_count > 1;
    let approx = cpu_approximate();
    let total_row_panels = m.div_ceil(MR);
    let need_a = total_row_panels * MR * KC.min(k);

    // 并行且需要沿 N 切多列块时，按 KC 切片一次性并行打包 A（驻留 L3），消除 N 倍重复打包 A，
    // 同时维持 MC = 96 使 16 KB panel_b 在 L1 中复用 16 次。
    if parallel && need_a <= SHARED_PACKED_A_LIMIT && n > NR * 2 {
        let wanted = thread_count * 4;
        let mut mc = MC.min(round_up(m, MR));
        let mut nc = NC.min(round_up(n, NR));
        while m.div_ceil(mc) * n.div_ceil(nc) < wanted && (nc > NR * 2 || mc > MR * 4) {
            if nc > NR * 2 {
                nc = round_up(nc / 2, NR);
            } else {
                mc = round_up(mc / 2, MR);
            }
        }
        if n.div_ceil(nc) >= 2 {
            // 列块在外、行块在内：连续任务共享热 B 面板。
            let tiles: Vec<Tile> = (0..n)
                .step_by(nc)
                .flat_map(|column| {
                    (0..m).step_by(mc).map(move |row| Tile {
                        row,
                        rows: mc.min(m - row),
                        column,
                        columns: nc.min(n - column),
                    })
                })
                .collect();
            let output = SharedPtr(c.as_mut_ptr());
            SHARED_PACKED_A.with(|cell| {
                let mut packed_a = cell.borrow_mut();
                if packed_a.len() < need_a {
                    packed_a.resize(need_a, 0.0);
                }
                let mut depth = 0;
                while depth < k {
                    let kc = KC.min(k - depth);
                    pack_a_parallel_slice(
                        &mut packed_a[..total_row_panels * MR * kc],
                        a,
                        m,
                        depth,
                        kc,
                    );
                    let packed_a_ref: &[f32] = &packed_a[..total_row_panels * MR * kc];
                    parallel_for(tiles.len(), &|index| {
                        let tile = tiles[index];
                        let first_pr = tile.row / MR;
                        let row_panels = tile.rows.div_ceil(MR);
                        let first_pc = tile.column / NR;
                        let col_panels = tile.columns.div_ceil(NR);
                        for pc in 0..col_panels {
                            let col = tile.column + pc * NR;
                            let cols = NR.min(tile.columns - pc * NR);
                            let panel_b = b.panel(depth, kc, first_pc + pc);
                            let mode = if depth > 0 || accumulate {
                                StoreMode::Accumulate
                            } else if let Some(bias) = bias {
                                StoreMode::Bias(&bias[col..col + cols])
                            } else {
                                StoreMode::Overwrite
                            };
                            for pr in 0..row_panels {
                                let r_cnt = MR.min(tile.rows - pr * MR);
                                let panel_a = &packed_a_ref
                                    [(first_pr + pr) * MR * kc..(first_pr + pr + 1) * MR * kc];
                                let c_ptr =
                                    unsafe { output.get().add((tile.row + pr * MR) * ldc + col) };
                                unsafe {
                                    kernel_store(
                                        kc, panel_a, panel_b, c_ptr, ldc, r_cnt, cols, mode, approx,
                                    );
                                }
                            }
                        }
                    });
                    depth += kc;
                }
            });
            return;
        }
    }

    let (mut mc, mut nc) = (MC.min(round_up(m, MR)), NC.min(round_up(n, NR)));
    if parallel {
        let wanted = thread_count * 4;
        while m.div_ceil(mc) * n.div_ceil(nc) < wanted && (mc > MR * 2 || nc > NR * 2) {
            if mc > MR * 2 && (mc >= nc / 2 || nc <= NR * 2) {
                mc = round_up(mc / 2, MR);
            } else {
                nc = round_up(nc / 2, NR);
            }
        }
    }
    let tiles: Vec<Tile> = (0..n)
        .step_by(nc)
        .flat_map(|column| {
            (0..m).step_by(mc).map(move |row| Tile {
                row,
                rows: mc.min(m - row),
                column,
                columns: nc.min(n - column),
            })
        })
        .collect();
    let output = SharedPtr(c.as_mut_ptr());
    let run = |index: usize| unsafe {
        compute_tile_packed_b(
            tiles[index],
            a,
            b,
            bias,
            output.get(),
            ldc,
            accumulate,
            approx,
        )
    };
    if parallel {
        parallel_for(tiles.len(), &run);
    } else {
        for index in 0..tiles.len() {
            run(index);
        }
    }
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
        fill_zero_k(m, n, None, c, ldc, accumulate);
        return;
    }
    let thread_count = threads();
    let parallel =
        parallel && m.saturating_mul(n).saturating_mul(k) >= SERIAL_WORK && thread_count > 1;
    // 动态 GEMM（如训练反向传播）当行数足够多时，一次性并行预打包 B 供全部行块共享，避免每行块重复打包 B。
    if parallel && m >= MC * 2 && n.saturating_mul(k) >= PREPACK_B_WORK {
        let packed_b = PackedB::pack(b, k, n);
        gemm_packed_b_with(m, a, &packed_b, None, c, ldc, accumulate, true);
        return;
    }
    let approx = cpu_approximate();
    // 块的大小：线程多、矩阵小时切得细一些，让每个线程都有活。
    let (mut mc, mut nc) = (MC.min(round_up(m, MR)), NC.min(round_up(n, NR)));
    if parallel {
        let wanted = thread_count * 4;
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
        unsafe { compute_tile(tiles[index], k, a, b, output.get(), ldc, accumulate, approx) }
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

/// 用预打包 `B` 计算一块 C：`panel_column` 外循环使 `panel_b`（16 KB）常驻 L1，`packed_a` 常驻 L2。
#[allow(clippy::too_many_arguments)]
unsafe fn compute_tile_packed_b(
    tile: Tile,
    a: Matrix<'_>,
    b: &PackedB,
    bias: Option<&[f32]>,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
    approx: bool,
) {
    let k = b.k;
    let row_panels = tile.rows.div_ceil(MR);
    let first_col_panel = tile.column / NR;
    let column_panels = tile.columns.div_ceil(NR);
    debug_assert_eq!(tile.column % NR, 0);
    PACKED.with(|packed| {
        let (packed_a, _) = &mut *packed.borrow_mut();
        let need_a = row_panels * MR * KC;
        if packed_a.len() < need_a {
            packed_a.resize(need_a, 0.0);
        }
        let mut depth = 0;
        while depth < k {
            let kc = KC.min(k - depth);
            pack(packed_a, a, tile.row, tile.rows, depth, kc, MR, false);
            for panel_column in 0..column_panels {
                let col = tile.column + panel_column * NR;
                let columns = NR.min(tile.columns - panel_column * NR);
                let panel_b = b.panel(depth, kc, first_col_panel + panel_column);
                let mode = if depth > 0 || accumulate {
                    StoreMode::Accumulate
                } else if let Some(bias) = bias {
                    StoreMode::Bias(&bias[col..col + columns])
                } else {
                    StoreMode::Overwrite
                };
                for panel_row in 0..row_panels {
                    let rows = MR.min(tile.rows - panel_row * MR);
                    let panel_a = &packed_a[panel_row * MR * kc..(panel_row + 1) * MR * kc];
                    let c_ptr = unsafe { c.add((tile.row + panel_row * MR) * ldc + col) };
                    unsafe {
                        kernel_store(
                            kc, panel_a, panel_b, c_ptr, ldc, rows, columns, mode, approx,
                        );
                    }
                }
            }
            depth += kc;
        }
    });
}

/// 计算一块 C（动态打包 A 与 B）。
#[allow(clippy::too_many_arguments)]
unsafe fn compute_tile(
    tile: Tile,
    k: usize,
    a: Matrix<'_>,
    b: Matrix<'_>,
    c: *mut f32,
    ldc: usize,
    accumulate: bool,
    approx: bool,
) {
    let row_panels = tile.rows.div_ceil(MR);
    let column_panels = tile.columns.div_ceil(NR);
    PACKED.with(|packed| {
        let (packed_a, packed_b) = &mut *packed.borrow_mut();
        let need_a = row_panels * MR * KC;
        let need_b = column_panels * NR * KC;
        if packed_a.len() < need_a {
            packed_a.resize(need_a, 0.0);
        }
        if packed_b.len() < need_b {
            packed_b.resize(need_b, 0.0);
        }
        let mut depth = 0;
        while depth < k {
            let kc = KC.min(k - depth);
            pack(packed_a, a, tile.row, tile.rows, depth, kc, MR, false);
            pack(packed_b, b, tile.column, tile.columns, depth, kc, NR, true);
            let mode = if depth == 0 && !accumulate {
                StoreMode::Overwrite
            } else {
                StoreMode::Accumulate
            };
            for panel_column in 0..column_panels {
                let col = tile.column + panel_column * NR;
                let columns = NR.min(tile.columns - panel_column * NR);
                let panel_b = &packed_b[panel_column * NR * kc..(panel_column + 1) * NR * kc];
                for panel_row in 0..row_panels {
                    let rows = MR.min(tile.rows - panel_row * MR);
                    let panel_a = &packed_a[panel_row * MR * kc..(panel_row + 1) * MR * kc];
                    let c_ptr = unsafe { c.add((tile.row + panel_row * MR) * ldc + col) };
                    unsafe {
                        kernel_store(
                            kc, panel_a, panel_b, c_ptr, ldc, rows, columns, mode, approx,
                        );
                    }
                }
            }
            depth += kc;
        }
    });
}

/// 打包单个宽为 `width` 的面板（`valid <= width` 条有效行/列，不足部分补零）。
#[allow(clippy::too_many_arguments)]
fn pack_one_panel(
    chunk: &mut [f32],
    source: Matrix<'_>,
    first: usize,
    valid: usize,
    depth: usize,
    kc: usize,
    width: usize,
    columns: bool,
) {
    let contiguous = columns != source.transposed;
    if contiguous {
        for p in 0..kc {
            let slots = &mut chunk[p * width..(p + 1) * width];
            let base = (depth + p) * source.stride + first;
            slots[..valid].copy_from_slice(&source.data[base..base + valid]);
            if valid < width {
                slots[valid..].fill(0.0);
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        if width == 6 && valid == 6 && kc >= 8 {
            unsafe {
                pack_strided_6_avx2(chunk, source.data, source.stride, first, depth, kc);
            }
            return;
        }
        if width == 16 && valid == 16 && kc >= 8 {
            unsafe {
                pack_strided_16_avx2(chunk, source.data, source.stride, first, depth, kc);
            }
            return;
        }
    }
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
    for (panel, chunk) in packed[..count.div_ceil(width) * width * kc]
        .chunks_exact_mut(width * kc)
        .enumerate()
    {
        let first = start + panel * width;
        let valid = width.min(start + count - first);
        pack_one_panel(chunk, source, first, valid, depth, kc, width, columns);
    }
}

/// AVX2 6×8 寄存器转置打包：把 6 条连续输入行转置为 `[p][6]` 布局（与标量打包逐位一致）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_strided_6_avx2(
    chunk: &mut [f32],
    data: &[f32],
    stride: usize,
    first: usize,
    depth: usize,
    kc: usize,
) {
    use std::arch::x86_64::*;

    let src0 = unsafe { data.as_ptr().add(first * stride + depth) };
    let src1 = unsafe { data.as_ptr().add((first + 1) * stride + depth) };
    let src2 = unsafe { data.as_ptr().add((first + 2) * stride + depth) };
    let src3 = unsafe { data.as_ptr().add((first + 3) * stride + depth) };
    let src4 = unsafe { data.as_ptr().add((first + 4) * stride + depth) };
    let src5 = unsafe { data.as_ptr().add((first + 5) * stride + depth) };
    let dst_base = chunk.as_mut_ptr();
    let mut p = 0;
    while p + 8 <= kc {
        unsafe {
            let r0 = _mm256_loadu_ps(src0.add(p));
            let r1 = _mm256_loadu_ps(src1.add(p));
            let r2 = _mm256_loadu_ps(src2.add(p));
            let r3 = _mm256_loadu_ps(src3.add(p));
            let r4 = _mm256_loadu_ps(src4.add(p));
            let r5 = _mm256_loadu_ps(src5.add(p));

            let t0 = _mm256_unpacklo_ps(r0, r1);
            let t1 = _mm256_unpackhi_ps(r0, r1);
            let t2 = _mm256_unpacklo_ps(r2, r3);
            let t3 = _mm256_unpackhi_ps(r2, r3);
            let q04 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let q15 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let q26 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let q37 = _mm256_shuffle_ps::<0xEE>(t1, t3);

            let u0 = _mm256_unpacklo_ps(r4, r5);
            let u1 = _mm256_unpackhi_ps(r4, r5);
            let u0_lo = _mm_castps_pd(_mm256_castps256_ps128(u0));
            let u0_hi = _mm_castps_pd(_mm256_extractf128_ps::<1>(u0));
            let u1_lo = _mm_castps_pd(_mm256_castps256_ps128(u1));
            let u1_hi = _mm_castps_pd(_mm256_extractf128_ps::<1>(u1));

            let dst = dst_base.add(p * 6);
            _mm_storeu_ps(dst, _mm256_castps256_ps128(q04));
            _mm_storel_pd(dst.add(4).cast(), u0_lo);
            _mm_storeu_ps(dst.add(6), _mm256_castps256_ps128(q15));
            _mm_storeh_pd(dst.add(10).cast(), u0_lo);
            _mm_storeu_ps(dst.add(12), _mm256_castps256_ps128(q26));
            _mm_storel_pd(dst.add(16).cast(), u1_lo);
            _mm_storeu_ps(dst.add(18), _mm256_castps256_ps128(q37));
            _mm_storeh_pd(dst.add(22).cast(), u1_lo);

            _mm_storeu_ps(dst.add(24), _mm256_extractf128_ps::<1>(q04));
            _mm_storel_pd(dst.add(28).cast(), u0_hi);
            _mm_storeu_ps(dst.add(30), _mm256_extractf128_ps::<1>(q15));
            _mm_storeh_pd(dst.add(34).cast(), u0_hi);
            _mm_storeu_ps(dst.add(36), _mm256_extractf128_ps::<1>(q26));
            _mm_storel_pd(dst.add(40).cast(), u1_hi);
            _mm_storeu_ps(dst.add(42), _mm256_extractf128_ps::<1>(q37));
            _mm_storeh_pd(dst.add(46).cast(), u1_hi);
        }
        p += 8;
    }
    while p < kc {
        let dst = &mut chunk[p * 6..(p + 1) * 6];
        for (offset, slot) in dst.iter_mut().enumerate() {
            *slot = data[(first + offset) * stride + depth + p];
        }
        p += 1;
    }
}

/// AVX2 8×8 寄存器转置（将 8 行 × 8 列写入步长为 `dst_stride` 的目标面板半块）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_8x8_store(src_ptrs: [*const f32; 8], dst: *mut f32, dst_stride: usize) {
    use std::arch::x86_64::*;

    unsafe {
        let r0 = _mm256_loadu_ps(src_ptrs[0]);
        let r1 = _mm256_loadu_ps(src_ptrs[1]);
        let r2 = _mm256_loadu_ps(src_ptrs[2]);
        let r3 = _mm256_loadu_ps(src_ptrs[3]);
        let r4 = _mm256_loadu_ps(src_ptrs[4]);
        let r5 = _mm256_loadu_ps(src_ptrs[5]);
        let r6 = _mm256_loadu_ps(src_ptrs[6]);
        let r7 = _mm256_loadu_ps(src_ptrs[7]);

        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);

        let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

        _mm256_storeu_ps(dst, _mm256_permute2f128_ps::<0x20>(s0, s4));
        _mm256_storeu_ps(dst.add(dst_stride), _mm256_permute2f128_ps::<0x20>(s1, s5));
        _mm256_storeu_ps(
            dst.add(2 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s2, s6),
        );
        _mm256_storeu_ps(
            dst.add(3 * dst_stride),
            _mm256_permute2f128_ps::<0x20>(s3, s7),
        );
        _mm256_storeu_ps(
            dst.add(4 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s0, s4),
        );
        _mm256_storeu_ps(
            dst.add(5 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s1, s5),
        );
        _mm256_storeu_ps(
            dst.add(6 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s2, s6),
        );
        _mm256_storeu_ps(
            dst.add(7 * dst_stride),
            _mm256_permute2f128_ps::<0x31>(s3, s7),
        );
    }
}

/// AVX2 16×8 寄存器转置打包：把 16 条权重行转置为 `[p][16]` 面板（与标量打包逐位一致）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_strided_16_avx2(
    chunk: &mut [f32],
    data: &[f32],
    stride: usize,
    first: usize,
    depth: usize,
    kc: usize,
) {
    let lo_base: [*const f32; 8] =
        std::array::from_fn(|i| unsafe { data.as_ptr().add((first + i) * stride + depth) });
    let hi_base: [*const f32; 8] =
        std::array::from_fn(|i| unsafe { data.as_ptr().add((first + 8 + i) * stride + depth) });
    let dst_base = chunk.as_mut_ptr();
    let mut p = 0;
    while p + 8 <= kc {
        unsafe {
            let lo_ptrs = std::array::from_fn(|i| lo_base[i].add(p));
            let hi_ptrs = std::array::from_fn(|i| hi_base[i].add(p));
            transpose_8x8_store(lo_ptrs, dst_base.add(p * 16), 16);
            transpose_8x8_store(hi_ptrs, dst_base.add(p * 16 + 8), 16);
        }
        p += 8;
    }
    while p < kc {
        let dst = &mut chunk[p * 16..(p + 1) * 16];
        for (offset, slot) in dst.iter_mut().enumerate() {
            *slot = data[(first + offset) * stride + depth + p];
        }
        p += 1;
    }
}

/// MR×NR 微内核并直接写回/累加到 `C`（x86_64 上消除栈中转与标量写回循环）。
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_store(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: *mut f32,
    ldc: usize,
    rows: usize,
    columns: usize,
    mode: StoreMode<'_>,
    approx: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if approx && avx2_fma() {
            unsafe {
                if rows == 1 {
                    kernel_1x16_fma_store(kc, a, b, c, columns, mode);
                } else {
                    kernel_6x16_fma_store(kc, a, b, c, ldc, rows, columns, mode);
                }
            }
            return;
        }
        if avx2() {
            unsafe {
                if rows == 1 {
                    kernel_1x16_avx2_store(kc, a, b, c, columns, mode);
                } else {
                    kernel_6x16_avx2_store(kc, a, b, c, ldc, rows, columns, mode);
                }
            }
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = approx;
    let mut block = [0.0f32; MR * NR];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        kernel_wasm(kc, a, b, &mut block);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    kernel_generic(kc, a, b, &mut block);
    unsafe { store_block_scalar(&block, c, ldc, rows, columns, mode) };
}

#[inline]
unsafe fn store_block_scalar(
    block: &[f32; MR * NR],
    c: *mut f32,
    ldc: usize,
    rows: usize,
    columns: usize,
    mode: StoreMode<'_>,
) {
    match mode {
        StoreMode::Overwrite => {
            for row in 0..rows {
                let target = unsafe { c.add(row * ldc) };
                for column in 0..columns {
                    unsafe { *target.add(column) = block[row * NR + column] };
                }
            }
        }
        StoreMode::Accumulate => {
            for row in 0..rows {
                let target = unsafe { c.add(row * ldc) };
                for column in 0..columns {
                    unsafe { *target.add(column) += block[row * NR + column] };
                }
            }
        }
        StoreMode::Bias(bias) => {
            for row in 0..rows {
                let target = unsafe { c.add(row * ldc) };
                for column in 0..columns {
                    unsafe { *target.add(column) = bias[column] + block[row * NR + column] };
                }
            }
        }
    }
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

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_acc_avx2(
    acc: &[std::arch::x86_64::__m256; 2 * MR],
    c: *mut f32,
    ldc: usize,
    rows: usize,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    if columns == NR {
        match mode {
            StoreMode::Overwrite => {
                for i in 0..rows {
                    unsafe {
                        let dst = c.add(i * ldc);
                        _mm256_storeu_ps(dst, acc[2 * i]);
                        _mm256_storeu_ps(dst.add(8), acc[2 * i + 1]);
                    }
                }
            }
            StoreMode::Accumulate => {
                for i in 0..rows {
                    unsafe {
                        let dst = c.add(i * ldc);
                        let c0 = _mm256_loadu_ps(dst);
                        let c1 = _mm256_loadu_ps(dst.add(8));
                        _mm256_storeu_ps(dst, _mm256_add_ps(c0, acc[2 * i]));
                        _mm256_storeu_ps(dst.add(8), _mm256_add_ps(c1, acc[2 * i + 1]));
                    }
                }
            }
            StoreMode::Bias(bias) => {
                let (b0, b1) = unsafe {
                    (
                        _mm256_loadu_ps(bias.as_ptr()),
                        _mm256_loadu_ps(bias.as_ptr().add(8)),
                    )
                };
                for i in 0..rows {
                    unsafe {
                        let dst = c.add(i * ldc);
                        _mm256_storeu_ps(dst, _mm256_add_ps(b0, acc[2 * i]));
                        _mm256_storeu_ps(dst.add(8), _mm256_add_ps(b1, acc[2 * i + 1]));
                    }
                }
            }
        }
        return;
    }
    let mut block = [0.0f32; MR * NR];
    for i in 0..rows {
        unsafe {
            _mm256_storeu_ps(block.as_mut_ptr().add(i * NR), acc[2 * i]);
            _mm256_storeu_ps(block.as_mut_ptr().add(i * NR + 8), acc[2 * i + 1]);
        }
    }
    unsafe { store_block_scalar(&block, c, ldc, rows, columns, mode) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_1x16_avx2(
    acc0: std::arch::x86_64::__m256,
    acc1: std::arch::x86_64::__m256,
    c: *mut f32,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    if columns == NR {
        unsafe {
            match mode {
                StoreMode::Overwrite => {
                    _mm256_storeu_ps(c, acc0);
                    _mm256_storeu_ps(c.add(8), acc1);
                }
                StoreMode::Accumulate => {
                    _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c), acc0));
                    _mm256_storeu_ps(c.add(8), _mm256_add_ps(_mm256_loadu_ps(c.add(8)), acc1));
                }
                StoreMode::Bias(bias) => {
                    _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(bias.as_ptr()), acc0));
                    _mm256_storeu_ps(
                        c.add(8),
                        _mm256_add_ps(_mm256_loadu_ps(bias.as_ptr().add(8)), acc1),
                    );
                }
            }
        }
        return;
    }
    let mut row = [0.0f32; NR];
    unsafe {
        _mm256_storeu_ps(row.as_mut_ptr(), acc0);
        _mm256_storeu_ps(row.as_mut_ptr().add(8), acc1);
        match mode {
            StoreMode::Overwrite => {
                for (j, &val) in row.iter().enumerate().take(columns) {
                    *c.add(j) = val;
                }
            }
            StoreMode::Accumulate => {
                for (j, &val) in row.iter().enumerate().take(columns) {
                    *c.add(j) += val;
                }
            }
            StoreMode::Bias(bias) => {
                for (j, (&b, &val)) in bias.iter().zip(row.iter()).enumerate().take(columns) {
                    *c.add(j) = b + val;
                }
            }
        }
    }
}

/// 精确 0-ULP 6×16 AVX2 微内核：4 路 K 展开 + 软件预取 + 融合直写 C（先乘后加，不合并 FMA）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_6x16_avx2_store(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: *mut f32,
    ldc: usize,
    rows: usize,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 2 * MR];

    macro_rules! step_exact {
        ($p:expr) => {{
            let bp = b.add($p * NR);
            let ap = a.add($p * MR);
            let low = _mm256_loadu_ps(bp);
            let high = _mm256_loadu_ps(bp.add(8));
            let v0 = _mm256_broadcast_ss(&*ap);
            acc[0] = _mm256_add_ps(acc[0], _mm256_mul_ps(v0, low));
            acc[1] = _mm256_add_ps(acc[1], _mm256_mul_ps(v0, high));
            let v1 = _mm256_broadcast_ss(&*ap.add(1));
            acc[2] = _mm256_add_ps(acc[2], _mm256_mul_ps(v1, low));
            acc[3] = _mm256_add_ps(acc[3], _mm256_mul_ps(v1, high));
            let v2 = _mm256_broadcast_ss(&*ap.add(2));
            acc[4] = _mm256_add_ps(acc[4], _mm256_mul_ps(v2, low));
            acc[5] = _mm256_add_ps(acc[5], _mm256_mul_ps(v2, high));
            let v3 = _mm256_broadcast_ss(&*ap.add(3));
            acc[6] = _mm256_add_ps(acc[6], _mm256_mul_ps(v3, low));
            acc[7] = _mm256_add_ps(acc[7], _mm256_mul_ps(v3, high));
            let v4 = _mm256_broadcast_ss(&*ap.add(4));
            acc[8] = _mm256_add_ps(acc[8], _mm256_mul_ps(v4, low));
            acc[9] = _mm256_add_ps(acc[9], _mm256_mul_ps(v4, high));
            let v5 = _mm256_broadcast_ss(&*ap.add(5));
            acc[10] = _mm256_add_ps(acc[10], _mm256_mul_ps(v5, low));
            acc[11] = _mm256_add_ps(acc[11], _mm256_mul_ps(v5, high));
        }};
    }

    let mut p = 0;
    while p + 4 <= kc {
        unsafe {
            if p + 16 < kc {
                _mm_prefetch::<_MM_HINT_T0>(b.add((p + 16) * NR).cast());
                _mm_prefetch::<_MM_HINT_T0>(a.add((p + 16) * MR).cast());
            }
            step_exact!(p);
            step_exact!(p + 1);
            step_exact!(p + 2);
            step_exact!(p + 3);
        }
        p += 4;
    }
    while p < kc {
        unsafe { step_exact!(p) };
        p += 1;
    }
    unsafe { store_acc_avx2(&acc, c, ldc, rows, columns, mode) };
}

/// 精确 0-ULP 1×16 AVX2 微内核：单行矩阵乘避免 5/6 空算。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_1x16_avx2_store(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: *mut f32,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut p = 0;
    while p + 4 <= kc {
        unsafe {
            if p + 16 < kc {
                _mm_prefetch::<_MM_HINT_T0>(b.add((p + 16) * NR).cast());
            }
            for off in 0..4 {
                let bp = b.add((p + off) * NR);
                let v = _mm256_broadcast_ss(&*a.add((p + off) * MR));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v, _mm256_loadu_ps(bp)));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v, _mm256_loadu_ps(bp.add(8))));
            }
        }
        p += 4;
    }
    while p < kc {
        unsafe {
            let bp = b.add(p * NR);
            let v = _mm256_broadcast_ss(&*a.add(p * MR));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v, _mm256_loadu_ps(bp)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v, _mm256_loadu_ps(bp.add(8))));
        }
        p += 1;
    }
    unsafe { store_1x16_avx2(acc0, acc1, c, columns, mode) };
}

/// 近似快速模式（`--approximate`）6×16 AVX2+FMA 微内核：单周期 32 FLOP/核（双倍理论算力）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_6x16_fma_store(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: *mut f32,
    ldc: usize,
    rows: usize,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_ps(); 2 * MR];

    macro_rules! step_fma {
        ($p:expr) => {{
            let bp = b.add($p * NR);
            let ap = a.add($p * MR);
            let low = _mm256_loadu_ps(bp);
            let high = _mm256_loadu_ps(bp.add(8));
            let v0 = _mm256_broadcast_ss(&*ap);
            acc[0] = _mm256_fmadd_ps(v0, low, acc[0]);
            acc[1] = _mm256_fmadd_ps(v0, high, acc[1]);
            let v1 = _mm256_broadcast_ss(&*ap.add(1));
            acc[2] = _mm256_fmadd_ps(v1, low, acc[2]);
            acc[3] = _mm256_fmadd_ps(v1, high, acc[3]);
            let v2 = _mm256_broadcast_ss(&*ap.add(2));
            acc[4] = _mm256_fmadd_ps(v2, low, acc[4]);
            acc[5] = _mm256_fmadd_ps(v2, high, acc[5]);
            let v3 = _mm256_broadcast_ss(&*ap.add(3));
            acc[6] = _mm256_fmadd_ps(v3, low, acc[6]);
            acc[7] = _mm256_fmadd_ps(v3, high, acc[7]);
            let v4 = _mm256_broadcast_ss(&*ap.add(4));
            acc[8] = _mm256_fmadd_ps(v4, low, acc[8]);
            acc[9] = _mm256_fmadd_ps(v4, high, acc[9]);
            let v5 = _mm256_broadcast_ss(&*ap.add(5));
            acc[10] = _mm256_fmadd_ps(v5, low, acc[10]);
            acc[11] = _mm256_fmadd_ps(v5, high, acc[11]);
        }};
    }

    let mut p = 0;
    while p + 4 <= kc {
        unsafe {
            if p + 16 < kc {
                _mm_prefetch::<_MM_HINT_T0>(b.add((p + 16) * NR).cast());
                _mm_prefetch::<_MM_HINT_T0>(a.add((p + 16) * MR).cast());
            }
            step_fma!(p);
            step_fma!(p + 1);
            step_fma!(p + 2);
            step_fma!(p + 3);
        }
        p += 4;
    }
    while p < kc {
        unsafe { step_fma!(p) };
        p += 1;
    }
    unsafe { store_acc_avx2(&acc, c, ldc, rows, columns, mode) };
}

/// 近似快速模式（`--approximate`）1×16 AVX2+FMA 微内核。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_1x16_fma_store(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: *mut f32,
    columns: usize,
    mode: StoreMode<'_>,
) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= kc * MR && b.len() >= kc * NR);
    let (a, b) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut p = 0;
    while p + 4 <= kc {
        unsafe {
            if p + 16 < kc {
                _mm_prefetch::<_MM_HINT_T0>(b.add((p + 16) * NR).cast());
            }
            for off in 0..4 {
                let bp = b.add((p + off) * NR);
                let v = _mm256_broadcast_ss(&*a.add((p + off) * MR));
                acc0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bp), acc0);
                acc1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bp.add(8)), acc1);
            }
        }
        p += 4;
    }
    while p < kc {
        unsafe {
            let bp = b.add(p * NR);
            let v = _mm256_broadcast_ss(&*a.add(p * MR));
            acc0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bp), acc0);
            acc1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(bp.add(8)), acc1);
        }
        p += 1;
    }
    unsafe { store_1x16_avx2(acc0, acc1, c, columns, mode) };
}

#[cfg(all(nncoss_gpu, not(test)))]
const GPU_GEMM_WORK: usize = 1 << 25;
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

    #[test]
    fn packed_b_and_fused_many_match_gemm_bit_for_bit() {
        for (m, n, k) in [
            (1, 16, 27),
            (1, 37, 300),
            (6, 32, 384),
            (73, 192, 520),
            (200, 64, 260),
        ] {
            let a_data = values(m * k, 101 + m as u64);
            let b_data = values(n * k, 203 + n as u64);
            let bias = values(n, 307 + k as u64);
            let a = Matrix::rows(&a_data, k);
            let b = Matrix::transposed(&b_data, k);
            let packed = PackedB::pack(b, k, n);

            // 参考：先填 bias 再 gemm_serial(..., accumulate = true)
            let mut reference = vec![0.0f32; m * n];
            for row in reference.chunks_exact_mut(n) {
                row.copy_from_slice(&bias);
            }
            gemm_serial(m, n, k, a, b, &mut reference, n, true);

            let mut out_par = vec![0.0f32; m * n];
            gemm_packed_b(m, a, &packed, Some(&bias), &mut out_par, n, false);
            let mut out_ser = vec![0.0f32; m * n];
            gemm_packed_b_serial(m, a, &packed, Some(&bias), &mut out_ser, n, false);

            for i in 0..m * n {
                assert_eq!(
                    out_par[i].to_bits(),
                    reference[i].to_bits(),
                    "packed_b par mismatch at {i} for {m}×{n}×{k}"
                );
                assert_eq!(
                    out_ser[i].to_bits(),
                    reference[i].to_bits(),
                    "packed_b ser mismatch at {i} for {m}×{n}×{k}"
                );
            }

            // 多路融合共享 A
            let b2_data = values((n + 5) * k, 409);
            let bias2 = values(n + 5, 419);
            let packed2 = PackedB::pack(Matrix::transposed(&b2_data, k), k, n + 5);
            let mut ref2 = vec![0.0f32; m * (n + 5)];
            for row in ref2.chunks_exact_mut(n + 5) {
                row.copy_from_slice(&bias2);
            }
            gemm_serial(
                m,
                n + 5,
                k,
                a,
                Matrix::transposed(&b2_data, k),
                &mut ref2,
                n + 5,
                true,
            );
            let mut out1 = vec![0.0f32; m * n];
            let mut out2 = vec![0.0f32; m * (n + 5)];
            gemm_packed_b_many(
                m,
                k,
                a,
                &mut [
                    PackedBJob {
                        packed_b: &packed,
                        bias: Some(&bias),
                        c: &mut out1,
                        ldc: n,
                    },
                    PackedBJob {
                        packed_b: &packed2,
                        bias: Some(&bias2),
                        c: &mut out2,
                        ldc: n + 5,
                    },
                ],
            );
            for i in 0..m * n {
                assert_eq!(out1[i].to_bits(), reference[i].to_bits());
            }
            for i in 0..m * (n + 5) {
                assert_eq!(out2[i].to_bits(), ref2[i].to_bits());
            }

            // 可选近似 FMA 模式须保持高精度且退出作用域后自动恢复 0-ULP
            let mut out_fma = vec![0.0f32; m * n];
            with_cpu_approximate(true, || {
                gemm_packed_b(m, a, &packed, Some(&bias), &mut out_fma, n, false);
            });
            assert!(!cpu_approximate());
            for i in 0..m * n {
                assert!(
                    (out_fma[i] - reference[i]).abs() <= 1e-3 * (1.0 + reference[i].abs()),
                    "fma mismatch at {i}: {} vs {}",
                    out_fma[i],
                    reference[i]
                );
            }
        }
    }
}
