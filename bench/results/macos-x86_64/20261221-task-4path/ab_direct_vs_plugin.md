## macOS Same-Commit Release 4-Path A/B: Direct vs External Native Dylib (vision-plugin-bench)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`plugin (release, same-commit)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_cpu6_direct_vs_plugin | p50_ms | 28 | 89.649 | 89.748 | 90.306 | 89.850 | -0.50453% | ±1.90235% | 0.5908/0.5893 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | p95_ms | 28 | 97.089 | 95.257 | 98.308 | 95.885 | -2.46465% | ±3.22146% | 0.1281/0.1273 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | fps | 28 | 11.155 | 11.142 | 11.092 | 11.137 | 0.405248% | ±1.86054% | 0.6585/0.6579 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | load_ms | 28 | 13.472 | 35.279 | 13.432 | 34.790 | 159.008% | ±4.0085% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_plugin | load_discover_ms | 28 | 0.000 | 0.107 | 0.000 | 0.108 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_integrity_ms | 28 | 0.000 | 19.876 | 0.000 | 19.487 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_dlopen_ms | 28 | 0.000 | 1.283 | 0.000 | 1.298 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_model_open_ms | 28 | 13.472 | 13.972 | 13.432 | 13.869 | 3.25165% | ±1.97672% | 0.0022/0.0736 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | first_frame_ms | 28 | 94.463 | 93.971 | 94.350 | 94.160 | -0.201071% | ±2.89834% | 0.8879/0.8798 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | peak_rss_mb | 28 | 63.600 | 66.000 | 63.521 | 66.021 | 3.93568% | ±0.22041% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p50_ms | 28 | 97.750 | 98.467 | 98.030 | 98.474 | 0.453413% | ±0.590233% | 0.1266/0.1243 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p95_ms | 28 | 101.047 | 102.119 | 101.192 | 102.236 | 1.03121% | ±0.731923% | 0.0075/0.0028 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | fps | 28 | 10.230 | 10.156 | 10.202 | 10.156 | -0.457201% | ±0.589214% | 0.1230/0.1203 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_ms | 28 | 54.722 | 72.243 | 56.473 | 74.003 | 31.0412% | ±5.66095% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_discover_ms | 28 | 0.000 | 0.080 | 0.000 | 0.086 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_integrity_ms | 28 | 0.000 | 15.246 | 0.000 | 16.033 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_dlopen_ms | 28 | 0.000 | 1.112 | 0.000 | 1.198 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_model_open_ms | 28 | 54.722 | 56.223 | 56.473 | 56.661 | 0.332483% | ±5.24225% | 0.8974/0.8972 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | first_frame_ms | 28 | 138.814 | 142.155 | 139.477 | 141.385 | 1.36755% | ±2.58942% | 0.2881/0.2156 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | peak_rss_mb | 28 | 48.800 | 50.850 | 48.786 | 50.875 | 4.28258% | ±0.300011% | 0.0000/0.0000 | 一致 | **INFO** |
