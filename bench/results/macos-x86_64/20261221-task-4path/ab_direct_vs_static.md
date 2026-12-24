## macOS Same-Commit Release 4-Path A/B: Direct vs Static Task Provider (bench-static-vision)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`static (release, same-commit)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_cpu6_direct_vs_static | p50_ms | 28 | 90.847 | 92.586 | 91.457 | 92.510 | 1.15132% | ±1.61792% | 0.1558/0.3025 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | p95_ms | 28 | 96.702 | 97.365 | 98.075 | 99.774 | 1.73298% | ±3.22845% | 0.2805/0.3404 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | fps | 28 | 11.008 | 10.801 | 10.951 | 10.828 | -1.12685% | ±1.58079% | 0.1551/0.3049 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | load_ms | 28 | 13.924 | 13.830 | 13.770 | 13.771 | 0.00772153% | ±1.97898% | 0.9937/0.9964 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | load_discover_ms | 28 | 0.000 | 0.011 | 0.000 | 0.011 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_model_open_ms | 28 | 13.924 | 13.815 | 13.770 | 13.756 | -0.105387% | ±1.97609% | 0.9137/0.9508 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | first_frame_ms | 28 | 92.973 | 96.700 | 95.129 | 97.297 | 2.27965% | ±3.21242% | 0.1569/0.2121 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | peak_rss_mb | 28 | 63.600 | 64.600 | 63.500 | 64.614 | 1.75478% | ±0.280923% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | p50_ms | 28 | 98.147 | 97.817 | 98.042 | 97.721 | -0.326634% | ±0.702269% | 0.3484/0.3152 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | p95_ms | 28 | 101.018 | 100.816 | 101.064 | 100.715 | -0.345007% | ±0.670673% | 0.3006/0.2742 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | fps | 28 | 10.189 | 10.223 | 10.201 | 10.235 | 0.32599% | ±0.708243% | 0.3533/0.3191 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_ms | 28 | 57.510 | 55.416 | 59.016 | 56.630 | -4.04292% | ±5.62385% | 0.1518/0.1307 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_discover_ms | 28 | 0.000 | 0.008 | 0.000 | 0.010 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_model_open_ms | 28 | 57.510 | 55.404 | 59.016 | 56.615 | -4.06728% | ±5.62319% | 0.1494/0.1284 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | first_frame_ms | 28 | 139.200 | 137.841 | 140.125 | 139.609 | -0.368829% | ±2.009% | 0.7093/0.7535 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | peak_rss_mb | 28 | 48.800 | 49.500 | 48.811 | 49.507 | 1.42679% | ±0.293669% | 0.0000/0.0000 | 一致 | **INFO** |
