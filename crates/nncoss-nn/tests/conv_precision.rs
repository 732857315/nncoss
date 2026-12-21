//! 用实际的分块卷积检查切换精度后，串行与并行路径的舍入逐位一致。
#![cfg(not(target_arch = "wasm32"))]

use nncoss_core::pool::{set_force_serial, set_threads, threads};
use nncoss_nn::{gemm::with_cpu_approximate, layers::Conv2d};

#[test]
fn tiled_convolution_matches_serial_after_precision_changes() {
    set_threads(4).unwrap();
    assert_eq!(threads(), 4);
    // 每个输出通道只保留两个非零权重，让乘加融合的舍入差异可观察。
    let mut weights = [0.0_f32; 18];
    weights[0] = 1.0;
    weights[9] = 1.0 - f32::EPSILON;
    let conv = Conv2d::new(&weights.repeat(16), None, 2, 16, (3, 3)).unwrap();
    let input = [-1.0, 1.0 + f32::EPSILON].repeat(66 * 66);
    for approximate in [false, true, false] {
        let forward = || with_cpu_approximate(approximate, || conv.forward(&input, 66, 66).0);
        set_force_serial(true);
        let serial = forward();
        set_force_serial(false);
        assert_eq!(serial.len(), 64 * 64 * 16);
        for _ in 0..8 {
            let parallel = forward();
            assert_eq!(parallel.len(), serial.len());
            for (i, (a, b)) in serial.iter().zip(&parallel).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "approx={approximate} index={i}");
            }
        }
    }
}
