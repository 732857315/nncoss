//! 统一的零依赖工作窃取线程池（原生多线程、WASM 自动退化为单线程）。
//!
//! 整个进程的所有矩阵乘与算子共享这唯一一个线程池，避免 `nncoss-llm` 与 `nncoss-nn` 各自起池
//! 争抢物理核心；支持环境变量 `NNCOSS_THREADS` 覆盖线程数。

use std::ops::Range;

/// 将 `0..tasks` 分发到统一线程池并行执行（允许嵌套调用：内层自动退化为当前线程串行）。
pub fn parallel_for(tasks: usize, body: &(dyn Fn(usize) + Sync)) {
    #[cfg(not(target_arch = "wasm32"))]
    if tasks > 1 {
        native::pool().run(tasks, body);
        return;
    }
    for task in 0..tasks {
        body(task);
    }
}

thread_local! {
    /// 测试用：让当前线程上的 `parallel_units` 按顺序执行，以验证并行与串行逐位一致。
    static FORCE_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// 可选 CPU 近似快速模式（`--approximate` 且仅在 CPU 上显式启用时生效）：允许 AVX2+FMA 乘加融合。
    /// 默认关闭。仅当前调用派发的工作线程继承该标志。
    static CPU_APPROXIMATE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// 在当前线程及其派发的线程池工作线程作用域内设置 CPU 近似快速模式（退出或 panic 时自动恢复）。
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

/// 查询当前线程是否处于 CPU 近似快速模式。
#[inline]
pub fn cpu_approximate() -> bool {
    CPU_APPROXIMATE.with(std::cell::Cell::get)
}

/// 临时强制当前线程的 `parallel_units` 串行运行（供对拍测试使用）。
pub fn set_force_serial(enabled: bool) {
    FORCE_SERIAL.with(|flag| flag.set(enabled));
}

/// 并行处理 `count` 个互不相干的单元：`work` 是每单元近似工作量，过小时直接串行避免唤醒开销。
pub fn parallel_units(count: usize, work: usize, body: &(dyn Fn(Range<usize>) + Sync)) {
    #[cfg(not(test))]
    const MIN_PARALLEL_WORK: usize = 1 << 15;
    #[cfg(test)]
    const MIN_PARALLEL_WORK: usize = 1;
    let serial = FORCE_SERIAL.with(std::cell::Cell::get);
    let tasks = count.min(threads() * 4);
    if serial || tasks <= 1 || count.saturating_mul(work) < MIN_PARALLEL_WORK {
        body(0..count);
        return;
    }
    let chunk = count.div_ceil(tasks);
    parallel_for(count.div_ceil(chunk), &|task| {
        body(task * chunk..((task + 1) * chunk).min(count))
    });
}

/// 安全地将可变切片按定长块并行就地处理（末块可短于 `chunk_len`），各块互不重叠。
pub fn parallel_chunks_mut<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    work_per_chunk: usize,
    body: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    if chunk_len == 0 || slice.is_empty() {
        return;
    }
    let total = slice.len();
    let count = total.div_ceil(chunk_len);
    let ptr = SharedPtr(slice.as_mut_ptr());
    parallel_units(count, work_per_chunk, &|range| {
        for idx in range {
            let start = idx * chunk_len;
            let len = (total - start).min(chunk_len);
            // SAFETY: 每个 idx 映射到互不相交的 [start, start + len)。
            let chunk = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(start), len) };
            body(idx, chunk);
        }
    });
}

/// 并行将 `0..count` 映射为等长结果 `Vec<T>`，各元素独立写入且保持原有顺序。
pub fn parallel_map<T: Send>(
    count: usize,
    work_per_item: usize,
    body: &(dyn Fn(usize) -> T + Sync),
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let ptr = SharedPtr(slots.as_mut_ptr());
    parallel_units(count, work_per_item, &|range| {
        for idx in range {
            // SAFETY: 每个 idx 仅由唯一任务写入，范围在 0..count 内。
            unsafe { *ptr.get().add(idx) = Some(body(idx)) };
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.expect("parallel_map 槽位已初始化"))
        .collect()
}

/// 在线程池首次初始化之前设置线程数上限（1..=64；WASM 无效）。
/// 若线程池已初始化，返回当前实际线程数并报错提示需在首次并行前调用。
pub fn set_threads(count: usize) -> Result<usize, String> {
    if count == 0 {
        return Err("线程数必须大于 0".into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        native::set_threads(count)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = count;
        Ok(1)
    }
}

/// 当前线程池总线程数（含调用线程；WASM 恒为 1）。
pub fn threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        native::pool().threads()
    }
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
}

/// 用于向并行任务传递互不重叠区域的可变裸指针。
pub struct SharedPtr<T>(pub *mut T);

unsafe impl<T> Send for SharedPtr<T> {}
unsafe impl<T> Sync for SharedPtr<T> {}

impl<T> SharedPtr<T> {
    #[inline(always)]
    pub fn get(&self) -> *mut T {
        self.0
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::cell::UnsafeCell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const MAX_THREADS: usize = 64;
    const DEFAULT_THREADS: usize = 16;
    const SPIN_BEFORE_SLEEP: Duration = Duration::from_micros(1500);
    // 短任务之间仍然忙等。长时间没有进展时给被抢占的工作线程运行机会，
    // 避免其余核心都在等同一个尚未退出本轮的线程。
    const SPINS_BEFORE_YIELD: u32 = 512;

    type Body<'a> = dyn Fn(usize) + Sync + 'a;

    /// 独立占据整条 64 字节缓存行的原子计数器，避免 `state`/`active`/`sleepers` 之间的伪共享。
    #[repr(align(64))]
    struct CacheAlignedUsize(AtomicUsize);

    impl std::ops::Deref for CacheAlignedUsize {
        type Target = AtomicUsize;
        #[inline(always)]
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    struct Shared {
        state: CacheAlignedUsize,
        active: CacheAlignedUsize,
        sleepers: CacheAlignedUsize,
        cursors: [Cursor; MAX_THREADS],
        segments: AtomicUsize,
        cpu_approximate: AtomicBool,
        body: UnsafeCell<Option<*const Body<'static>>>,
        panicked: AtomicBool,
        sleep_lock: Mutex<()>,
        wake: Condvar,
    }

    #[repr(align(64))]
    struct Cursor(AtomicU64);

    impl Cursor {
        fn set(&self, front: usize, back: usize) {
            self.0
                .store((front as u64) << 32 | back as u64, Ordering::Relaxed);
        }

        fn take(&self, from_front: bool) -> Option<usize> {
            let mut current = self.0.load(Ordering::Relaxed);
            loop {
                let (front, back) = (current >> 32, current & 0xffff_ffff);
                if front >= back {
                    return None;
                }
                let (next, task) = if from_front {
                    ((front + 1) << 32 | back, front)
                } else {
                    (front << 32 | (back - 1), back - 1)
                };
                match self.0.compare_exchange_weak(
                    current,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Some(task as usize),
                    Err(actual) => current = actual,
                }
            }
        }
    }

    impl Shared {
        fn claim(&self, home: usize, segments: usize) -> Option<usize> {
            if let Some(task) = self.cursors[home].take(true) {
                return Some(task);
            }
            (1..segments).find_map(|step| self.cursors[(home + step) % segments].take(false))
        }
    }

    unsafe impl Sync for Shared {}
    unsafe impl Send for Shared {}

    pub(super) struct Pool {
        shared: Arc<Shared>,
        workers: usize,
        run_lock: Mutex<()>,
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    static REQUESTED_THREADS: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn set_threads(count: usize) -> Result<usize, String> {
        let clamped = count.clamp(1, MAX_THREADS);
        if let Some(pool) = POOL.get() {
            if pool.threads() == clamped {
                return Ok(clamped);
            }
            return Err(format!(
                "全局线程池已按 {} 线程初始化，无法改为 {clamped}",
                pool.threads()
            ));
        }
        REQUESTED_THREADS.store(clamped, Ordering::Release);
        Ok(clamped)
    }

    pub(super) fn pool() -> &'static Pool {
        POOL.get_or_init(|| Pool::new(thread_count()))
    }

    fn thread_count() -> usize {
        let requested = REQUESTED_THREADS.load(Ordering::Acquire);
        if requested > 0 {
            return requested.min(MAX_THREADS);
        }
        if let Some(count) = std::env::var("NNCOSS_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|count| *count > 0)
        {
            return count.min(MAX_THREADS);
        }
        let logical = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1);
        let physical = if cfg!(target_arch = "x86_64") {
            logical.div_ceil(2)
        } else {
            logical
        };
        physical.clamp(1, DEFAULT_THREADS)
    }

    impl Pool {
        fn new(threads: usize) -> Self {
            let shared = Arc::new(Shared {
                state: CacheAlignedUsize(AtomicUsize::new(0)),
                active: CacheAlignedUsize(AtomicUsize::new(0)),
                sleepers: CacheAlignedUsize(AtomicUsize::new(0)),
                cursors: std::array::from_fn(|_| Cursor(AtomicU64::new(0))),
                segments: AtomicUsize::new(1),
                cpu_approximate: AtomicBool::new(false),
                body: UnsafeCell::new(None),
                panicked: AtomicBool::new(false),
                sleep_lock: Mutex::new(()),
                wake: Condvar::new(),
            });
            let mut workers = 0;
            for index in 1..threads.min(MAX_THREADS) {
                let shared = Arc::clone(&shared);
                let spawned = std::thread::Builder::new()
                    .name(format!("nncoss-worker-{index}"))
                    .spawn(move || worker(&shared, index));
                if spawned.is_ok() {
                    workers += 1;
                }
            }
            Self {
                shared,
                workers,
                run_lock: Mutex::new(()),
            }
        }

        pub(super) fn threads(&self) -> usize {
            self.workers + 1
        }

        pub(super) fn run(&self, tasks: usize, body: &Body<'_>) {
            let guard = match self.run_lock.try_lock() {
                Ok(guard) if self.workers > 0 && tasks <= u32::MAX as usize => guard,
                _ => {
                    for task in 0..tasks {
                        body(task);
                    }
                    return;
                }
            };
            let shared = &*self.shared;
            let erased: *const Body<'static> =
                unsafe { std::mem::transmute::<&Body<'_>, &'static Body<'static>>(body) };
            unsafe { *shared.body.get() = Some(erased) };
            let segments = (self.workers + 1).min(tasks);
            shared.segments.store(segments, Ordering::Relaxed);
            for (segment, cursor) in shared.cursors[..segments].iter().enumerate() {
                let start = (tasks as u64 * segment as u64 / segments as u64) as usize;
                let end = (tasks as u64 * (segment + 1) as u64 / segments as u64) as usize;
                cursor.set(start, end);
            }
            shared.panicked.store(false, Ordering::Relaxed);
            // 同 segments 一样，在递增 state 发布任务之前写入，工作线程在读取本轮 state 后取值。
            shared
                .cpu_approximate
                .store(super::cpu_approximate(), Ordering::Relaxed);
            shared.state.fetch_add(1, Ordering::SeqCst);
            if shared.sleepers.load(Ordering::SeqCst) > 0 {
                let _sleep = shared
                    .sleep_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                shared.wake.notify_all();
            }
            let close = Close(shared);
            while let Some(task) = shared.claim(0, segments) {
                body(task);
            }
            drop(close);
            // 必须在释放 run_lock 之前读取 panicked，避免下一个并发调用在读取前将其清零。
            let panicked = shared.panicked.load(Ordering::Acquire);
            drop(guard);
            if panicked {
                panic!("并行任务在工作线程中 panic");
            }
        }
    }

    struct Close<'a>(&'a Shared);

    impl Drop for Close<'_> {
        fn drop(&mut self) {
            self.0.state.fetch_add(1, Ordering::SeqCst);
            if self.0.active.load(Ordering::SeqCst) != 0 {
                let mut spins = 0_u32;
                while self.0.active.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if spins.is_multiple_of(SPINS_BEFORE_YIELD) {
                        std::thread::yield_now();
                    }
                }
            }
        }
    }

    fn open_state(shared: &Shared, seen: usize, ordering: Ordering) -> bool {
        let state = shared.state.load(ordering);
        state != seen && state & 1 == 1
    }

    fn wait_for_job(shared: &Shared, seen: usize) {
        let mut spins = 0_u32;
        let mut started = None;
        loop {
            if open_state(shared, seen, Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(SPINS_BEFORE_YIELD) {
                continue;
            }
            let now = Instant::now();
            let since = *started.get_or_insert(now);
            if now.duration_since(since) < SPIN_BEFORE_SLEEP {
                if shared.active.load(Ordering::Relaxed) != 0 {
                    std::thread::yield_now();
                }
                continue;
            }
            let mut guard = shared
                .sleep_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            while !open_state(shared, seen, Ordering::SeqCst) {
                guard = shared
                    .wake
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            shared.sleepers.fetch_sub(1, Ordering::SeqCst);
            return;
        }
    }

    fn worker(shared: &Shared, index: usize) {
        let mut seen = 0;
        loop {
            wait_for_job(shared, seen);
            shared.active.fetch_add(1, Ordering::SeqCst);
            let state = shared.state.load(Ordering::SeqCst);
            if state != seen && state & 1 == 1 {
                seen = state;
                let segments = shared.segments.load(Ordering::Relaxed);
                let approx = shared.cpu_approximate.load(Ordering::Relaxed);
                if let Some(body) = unsafe { *shared.body.get() } {
                    let body = unsafe { &*body };
                    super::with_cpu_approximate(approx, || {
                        while let Some(task) = shared.claim(index % segments, segments) {
                            if catch_unwind(AssertUnwindSafe(|| body(task))).is_err() {
                                shared.panicked.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }
            }
            shared.active.fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn every_task_runs_exactly_once() {
        for tasks in [0, 1, 2, 7, 64, 1000] {
            let counters: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..50 {
                parallel_for(tasks, &|task| {
                    counters[task].fetch_add(1, Ordering::Relaxed);
                });
            }
            assert!(
                counters
                    .iter()
                    .all(|counter| counter.load(Ordering::Relaxed) == 50)
            );
        }
    }

    #[test]
    fn nested_and_concurrent_calls_complete() {
        let total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20 {
                        parallel_for(8, &|_| {
                            parallel_for(4, &|_| {
                                total.fetch_add(1, Ordering::Relaxed);
                            });
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Ordering::Relaxed), 4 * 20 * 8 * 4);
    }

    #[test]
    fn parallel_chunks_mut_writes_every_chunk() {
        let mut values = vec![0usize; 64 * 16];
        parallel_chunks_mut(&mut values, 16, 16, &|idx, chunk| {
            chunk.fill(idx + 1);
        });
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(v, i / 16 + 1);
        }
    }

    #[test]
    fn precision_scopes_are_local_and_restore_after_unwinding() {
        assert!(!cpu_approximate());
        with_cpu_approximate(true, || {
            assert!(!with_cpu_approximate(false, cpu_approximate));
            let failed = std::panic::catch_unwind(|| {
                with_cpu_approximate(false, || panic!("test unwinding"));
            });
            assert!(failed.is_err());
            assert!(cpu_approximate());
        });
        assert!(!cpu_approximate());

        std::thread::scope(|scope| {
            for enabled in [false, true] {
                scope.spawn(move || {
                    with_cpu_approximate(enabled, || {
                        parallel_for(64, &|_| {
                            assert_eq!(cpu_approximate(), enabled);
                            parallel_for(2, &|_| assert_eq!(cpu_approximate(), enabled));
                        });
                    });
                    assert!(!cpu_approximate());
                });
            }
        });
    }

    #[test]
    fn cpu_approximate_propagates_to_workers_and_isolates_concurrent_callers() {
        assert!(!cpu_approximate());

        // 1) 开启近似模式时，主线程、工作线程及嵌套 parallel_for 均应读到 true。
        let observed = (0..64)
            .map(|_| AtomicUsize::new(usize::MAX))
            .collect::<Vec<_>>();
        with_cpu_approximate(true, || {
            parallel_for(64, &|task| {
                let outer = usize::from(cpu_approximate());
                let inner = AtomicUsize::new(0);
                parallel_for(2, &|_| {
                    inner.fetch_add(usize::from(cpu_approximate()), Ordering::Relaxed);
                });
                observed[task].store(
                    outer * 10 + inner.load(Ordering::Relaxed),
                    Ordering::Relaxed,
                );
            });
        });
        assert!(!cpu_approximate());
        assert!(observed.iter().all(|v| v.load(Ordering::Relaxed) == 12));

        // 2) 退出后再次派发任务，全部工作线程均恢复 false。
        let after = (0..64)
            .map(|_| AtomicUsize::new(usize::MAX))
            .collect::<Vec<_>>();
        parallel_for(64, &|task| {
            after[task].store(usize::from(cpu_approximate()), Ordering::Relaxed);
        });
        assert!(after.iter().all(|v| v.load(Ordering::Relaxed) == 0));

        // 3) 并发线程分别使用 Exact(false) 与 Approximate(true) 时互不串扰。
        let exact_wrong = AtomicUsize::new(0);
        let approx_wrong = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..40 {
                    with_cpu_approximate(false, || {
                        parallel_for(32, &|_| {
                            if cpu_approximate() {
                                exact_wrong.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                    });
                }
            });
            scope.spawn(|| {
                for _ in 0..40 {
                    with_cpu_approximate(true, || {
                        parallel_for(32, &|_| {
                            if !cpu_approximate() {
                                approx_wrong.fetch_add(1, Ordering::Relaxed);
                            }
                        });
                    });
                }
            });
        });
        assert_eq!(exact_wrong.load(Ordering::Relaxed), 0);
        assert_eq!(approx_wrong.load(Ordering::Relaxed), 0);
    }
}
