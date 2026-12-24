## Windows Same-Commit Release 4-Path A/B: Direct vs Static Task Provider (bench-static-vision)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`static (release, same-commit)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_static | p50_ms | 36 | 12.772 | 13.077 | 12.922 | 13.290 | 2.84525% | ±2.90123% | 0.0543/0.0496 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_static | p95_ms | 36 | 14.046 | 14.084 | 14.466 | 14.872 | 2.80961% | ±5.8619% | 0.3372/0.3159 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | fps | 36 | 78.299 | 76.471 | 77.477 | 75.584 | -2.44335% | ±2.32395% | 0.0399/0.0374 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_static | load_ms | 36 | 174.927 | 177.848 | 178.318 | 180.457 | 1.19958% | ±2.71875% | 0.3765/0.3829 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_static | load_discover_ms | 36 | 0.000 | 0.007 | 0.000 | 0.007 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | load_integrity_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | load_dlopen_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | load_model_open_ms | 36 | 174.927 | 177.837 | 178.318 | 180.448 | 1.19423% | ±2.71868% | 0.3786/0.3850 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | first_frame_ms | 36 | 53.492 | 53.655 | 54.381 | 54.694 | 0.574302% | ±3.13256% | 0.7120/0.7251 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | peak_rss_mb | 36 | 115.300 | 115.600 | 115.336 | 115.633 | 0.257701% | ±0.0522367% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_static | peak_vram_mb | 36 | 621.000 | 621.000 | 621.000 | 621.000 | 0% | ±0% | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | p50_ms | 36 | 37.412 | 37.561 | 37.920 | 37.959 | 0.101273% | ±0.68345% | 0.7653/0.8886 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_static | p95_ms | 36 | 38.826 | 39.194 | 39.426 | 39.531 | 0.267112% | ±1.04637% | 0.6076/0.7400 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | fps | 36 | 26.729 | 26.623 | 26.401 | 26.361 | -0.151164% | ±0.656346% | 0.6430/0.8274 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_static | load_ms | 36 | 7.719 | 7.653 | 8.007 | 8.317 | 3.87411% | ±7.05379% | 0.2725/0.2522 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_static | load_discover_ms | 36 | 0.000 | 0.007 | 0.000 | 0.008 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | load_integrity_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | load_dlopen_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | load_model_open_ms | 36 | 7.719 | 7.645 | 8.007 | 8.307 | 3.75043% | ±7.04733% | 0.2874/0.2670 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | first_frame_ms | 36 | 40.709 | 41.100 | 41.630 | 41.488 | -0.342414% | ±3.56648% | 0.8466/0.8355 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_static | peak_rss_mb | 36 | 54.800 | 54.900 | 54.811 | 54.997 | 0.33955% | ±0.361201% | 0.0646/0.0903 | 一致 | **INFO** |
