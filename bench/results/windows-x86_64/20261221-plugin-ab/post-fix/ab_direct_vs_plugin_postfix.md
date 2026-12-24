## Windows Post-RgbView-Fix Strict Gate: Direct vs External Native DLL Plugin (RTX 4060 & CPU10 Exact)

- **基线 (A)**：`direct (post-RgbView)`
- **候选 (B)**：`external DLL vision-plugin-bench (post-RgbView)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_external_dll | p50_ms | 14 | 13.459 | 14.526 | 13.562 | 14.800 | 9.1294% | ±5.77255% | 0.0046/0.0004 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_external_dll | p95_ms | 14 | 14.319 | 15.359 | 15.013 | 15.743 | 4.86595% | ±11.8114% | 0.3896/0.2750 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | fps | 14 | 74.300 | 68.845 | 73.934 | 67.755 | -8.35692% | ±4.95861% | 0.0030/0.0002 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_external_dll | load_ms | 14 | 182.985 | 195.155 | 184.080 | 195.271 | 6.07965% | ±2.87564% | 0.0005/0.0003 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | first_frame_ms | 14 | 54.410 | 56.315 | 55.125 | 56.906 | 3.23162% | ±5.34185% | 0.2139/0.2409 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | peak_rss_mb | 14 | 115.050 | 117.500 | 115.057 | 117.550 | 2.16663% | ±0.0973554% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | peak_vram_mb | 14 | 621.000 | 621.000 | 620.857 | 620.714 | -0.0230097% | ±0.114523% | 0.6714/0.6597 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_external_dll | p50_ms | 14 | 36.835 | 38.548 | 36.944 | 38.426 | 4.01246% | ±1.37282% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_external_dll | fps | 14 | 27.145 | 25.945 | 27.073 | 26.031 | -3.84676% | ±1.30061% | 0.0000/0.0000 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_external_dll | load_ms | 14 | 8.670 | 22.405 | 9.360 | 22.870 | 144.338% | ±14.5742% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_external_dll | peak_rss_mb | 14 | 54.150 | 56.500 | 54.000 | 56.521 | 4.66931% | ±0.750429% | 0.0000/0.0000 | 一致 | **INFO** |
