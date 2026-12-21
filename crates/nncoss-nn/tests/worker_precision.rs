//! 卷积分块在工作线程内部调用串行 GEMM，必须继承调用者指定的精度。
#![cfg(not(target_arch = "wasm32"))]

use nncoss_core::pool::{parallel_chunks_mut, set_threads, threads};
use nncoss_nn::gemm::{
    Matrix, PackedB, cpu_approximate, gemm_packed_b_serial, with_cpu_approximate,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[test]
fn packed_gemm_in_worker_uses_the_callers_precision() {
    // 单独的测试进程，显式启动一个工作线程，避免小样本全由调用线程完成。
    set_threads(2).unwrap();
    assert_eq!(threads(), 2);
    let caller = std::thread::current().id();
    // -1 + (1 + ε)(1 - ε) 在分步舍入时为 0，融合乘加时为 -ε²。
    let x = 1.0 + f32::EPSILON;
    let y = 1.0 - f32::EPSILON;
    let a = [-1.0, x].repeat(6);
    let b = [1.0, y].repeat(16);
    let packed = PackedB::pack(Matrix::transposed(&b, 2), 2, 16);
    let run = |out: &mut [f32]| {
        gemm_packed_b_serial(6, Matrix::rows(&a, 2), &packed, None, out, 16, false)
    };

    for enabled in [false, true, false] {
        let mut reference = [0.0; 96];
        let mut result = [0.0; 192];
        let worker_ran = AtomicBool::new(false);
        let worker_mode = AtomicBool::new(!enabled);
        with_cpu_approximate(enabled, || {
            run(&mut reference);
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let expected = if enabled { x.mul_add(y, -1.0) } else { 0.0 };
                assert_eq!(reference[0].to_bits(), expected.to_bits());
            }
            parallel_chunks_mut(&mut result, 96, 1 << 15, &|_, out| {
                if std::thread::current().id() == caller {
                    let start = Instant::now();
                    while !worker_ran.load(Ordering::Acquire)
                        && start.elapsed() < Duration::from_secs(5)
                    {
                        std::thread::yield_now();
                    }
                } else {
                    worker_mode.store(cpu_approximate(), Ordering::Relaxed);
                    worker_ran.store(true, Ordering::Release);
                }
                run(out);
            });
        });
        assert!(worker_ran.load(Ordering::Acquire));
        assert!(!cpu_approximate());
        for (i, actual) in result.iter().enumerate() {
            assert_eq!(
                actual.to_bits(),
                reference[i % 96].to_bits(),
                "approx={enabled} idx={i} value={actual} reference={}",
                reference[i % 96]
            );
        }
        assert_eq!(worker_mode.load(Ordering::Relaxed), enabled);
    }
}
