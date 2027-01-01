## Windows Strict Zero-Regression Gate 2b: Same-Commit Direct vs External Native DLL Plugin (RTX 4060 & CPU Exact)

- **基线 (A)**：`direct (9ebaed7)`
- **候选 (B)**：`external DLL vision-plugin-bench (9ebaed7)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_external_dll | p50_ms | 20 | 13.502 | 14.622 | 13.839 | 15.384 | 11.1576% | ±9.25303% | 0.0207/0.0265 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_external_dll | p95_ms | 20 | 14.125 | 15.503 | 14.815 | 17.294 | 16.7314% | ±12.8378% | 0.0134/0.0293 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | fps | 20 | 74.065 | 68.390 | 72.970 | 66.121 | -9.38673% | ±5.44573% | 0.0019/0.0034 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_external_dll | load_ms | 20 | 184.180 | 197.140 | 186.090 | 201.162 | 8.09958% | ±3.29982% | 0.0001/0.0001 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | first_frame_ms | 20 | 55.640 | 56.400 | 55.881 | 57.667 | 3.19697% | ±6.18315% | 0.2927/0.2244 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | peak_rss_mb | 20 | 115.050 | 117.500 | 115.025 | 117.475 | 2.12997% | ±0.076406% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_external_dll | peak_vram_mb | 20 | 621.000 | 621.000 | 621.000 | 620.550 | -0.0724638% | ±0.105099% | 0.1653/0.1653 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_external_dll | p50_ms | 10 | 37.550 | 38.252 | 37.622 | 38.710 | 2.89221% | ±2.17258% | 0.0147/0.0293 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_external_dll | fps | 10 | 26.635 | 26.140 | 26.600 | 25.849 | -2.82331% | ±2.06945% | 0.0130/0.0267 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_external_dll | load_ms | 10 | 7.530 | 20.890 | 7.842 | 22.142 | 182.351% | ±22.4841% | 0.0000/0.0000 | 一致 | **INFO** |
