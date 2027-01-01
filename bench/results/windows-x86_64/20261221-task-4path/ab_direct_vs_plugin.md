## Windows Same-Commit Release 4-Path A/B: Direct vs External Native DLL (vision-plugin-bench)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`plugin (release, same-commit)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_plugin | p50_ms | 36 | 12.988 | 13.313 | 13.417 | 13.490 | 0.545325% | ±3.05544% | 0.7193/0.7238 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_plugin | p95_ms | 36 | 14.841 | 14.636 | 15.798 | 15.256 | -3.43406% | ±9.28557% | 0.4578/0.4351 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | fps | 36 | 76.997 | 75.117 | 74.950 | 74.246 | -0.938199% | ±2.65985% | 0.4787/0.4870 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_plugin | load_ms | 36 | 179.827 | 195.219 | 180.631 | 196.355 | 8.70505% | ±2.37606% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_plugin | load_discover_ms | 36 | 0.000 | 0.202 | 0.000 | 0.219 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | load_integrity_ms | 36 | 0.000 | 11.974 | 0.000 | 12.177 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | load_dlopen_ms | 36 | 0.000 | 0.414 | 0.000 | 0.446 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | load_model_open_ms | 36 | 179.827 | 182.514 | 180.631 | 183.491 | 1.58359% | ±2.37711% | 0.1849/0.1631 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | first_frame_ms | 36 | 55.078 | 54.796 | 57.131 | 56.197 | -1.63339% | ±5.59848% | 0.5575/0.5456 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | peak_rss_mb | 36 | 115.300 | 116.000 | 115.347 | 116.014 | 0.577965% | ±0.0475577% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_plugin | peak_vram_mb | 36 | 621.000 | 621.000 | 621.000 | 621.000 | 0% | ±0% | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | p50_ms | 20 | 37.272 | 37.588 | 37.303 | 37.656 | 0.946038% | ±0.772546% | 0.0190/0.0227 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_plugin | p95_ms | 20 | 39.135 | 39.370 | 39.160 | 39.366 | 0.526364% | ±1.06228% | 0.3127/0.3960 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | fps | 20 | 26.830 | 26.604 | 26.811 | 26.561 | -0.929934% | ±0.757861% | 0.0188/0.0228 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_plugin | load_ms | 20 | 7.855 | 20.701 | 8.586 | 21.735 | 153.157% | ±11.8724% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_plugin | load_discover_ms | 20 | 0.000 | 0.197 | 0.000 | 0.215 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | load_integrity_ms | 20 | 0.000 | 11.839 | 0.000 | 12.638 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | load_dlopen_ms | 20 | 0.000 | 0.391 | 0.000 | 0.408 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | load_model_open_ms | 20 | 7.855 | 8.279 | 8.586 | 8.453 | -1.54384% | ±9.07626% | 0.7258/0.7511 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | first_frame_ms | 20 | 41.077 | 42.032 | 41.372 | 41.876 | 1.21749% | ±2.67735% | 0.3532/0.3517 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_plugin | peak_rss_mb | 20 | 54.700 | 55.350 | 54.660 | 55.380 | 1.31723% | ±0.465341% | 0.0000/0.0000 | 一致 | **INFO** |
