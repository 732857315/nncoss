## macOS Same-Commit Release 4-Path A/B: Direct vs Built-in Registry (vision)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`registry (release, same-commit)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_cpu6_direct_vs_registry | p50_ms | 28 | 91.043 | 91.651 | 94.251 | 94.164 | -0.0932729% | ±3.97995% | 0.9620/0.9692 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | p95_ms | 28 | 96.448 | 99.344 | 104.883 | 101.467 | -3.25669% | ±7.06636% | 0.3527/0.4568 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | fps | 28 | 10.984 | 10.911 | 10.693 | 10.670 | -0.211165% | ±2.99712% | 0.8861/0.9140 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | load_ms | 28 | 13.913 | 13.885 | 13.798 | 13.973 | 1.27116% | ±2.55262% | 0.3160/0.2893 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | load_discover_ms | 28 | 0.000 | 0.006 | 0.000 | 0.006 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_model_open_ms | 28 | 13.913 | 13.871 | 13.798 | 13.960 | 1.17519% | ±2.55026% | 0.3528/0.3266 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | first_frame_ms | 28 | 98.995 | 97.153 | 101.955 | 99.461 | -2.44642% | ±4.99549% | 0.3239/0.3658 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | peak_rss_mb | 28 | 63.500 | 64.550 | 63.482 | 64.546 | 1.67651% | ±0.241605% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p50_ms | 28 | 97.940 | 97.952 | 97.960 | 98.050 | 0.0920785% | ±0.645135% | 0.7719/0.7600 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p95_ms | 28 | 101.098 | 100.572 | 100.939 | 100.661 | -0.275466% | ±0.691528% | 0.4209/0.3398 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | fps | 28 | 10.210 | 10.209 | 10.210 | 10.200 | -0.0967069% | ±0.645007% | 0.7607/0.7480 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_ms | 28 | 56.145 | 55.760 | 59.674 | 58.047 | -2.72677% | ±5.61705% | 0.3281/0.4058 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_discover_ms | 28 | 0.000 | 0.004 | 0.000 | 0.005 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_model_open_ms | 28 | 56.145 | 55.750 | 59.674 | 58.037 | -2.74344% | ±5.61706% | 0.3252/0.4030 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | first_frame_ms | 28 | 136.218 | 138.323 | 137.636 | 139.774 | 1.55325% | ±1.64331% | 0.0630/0.1389 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | peak_rss_mb | 28 | 48.850 | 49.500 | 48.807 | 49.543 | 1.50739% | ±0.270254% | 0.0000/0.0000 | 一致 | **INFO** |
