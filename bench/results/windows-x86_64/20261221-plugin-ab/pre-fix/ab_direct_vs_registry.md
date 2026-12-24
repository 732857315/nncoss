## Windows Strict Zero-Regression Gate 2a: Same-Commit Direct vs Built-in Registry (RTX 4060 & CPU Exact)

- **基线 (A)**：`direct (9ebaed7)`
- **候选 (B)**：`registry (9ebaed7)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_registry | p50_ms | 10 | 13.450 | 14.341 | 13.634 | 14.362 | 5.33731% | ±3.9829% | 0.0142/0.0014 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_registry | p95_ms | 10 | 14.008 | 15.323 | 14.243 | 15.162 | 6.45664% | ±5.62259% | 0.0288/0.0084 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | fps | 10 | 74.350 | 69.730 | 73.430 | 69.662 | -5.13142% | ±3.74421% | 0.0127/0.0013 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_rtx4060_direct_vs_registry | load_ms | 10 | 185.160 | 181.165 | 187.003 | 185.379 | -0.868435% | ±5.77624% | 0.7416/0.7707 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | first_frame_ms | 10 | 51.660 | 55.180 | 53.249 | 54.987 | 3.26391% | ±5.88954% | 0.2416/0.2429 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_rss_mb | 10 | 115.000 | 117.100 | 114.980 | 117.090 | 1.8351% | ±0.107561% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_vram_mb | 10 | 621.000 | 621.000 | 621.000 | 621.000 | 0% | ±0% | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | p50_ms | 20 | 37.444 | 37.874 | 37.552 | 38.044 | 1.31072% | ±1.06413% | 0.0184/0.0406 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_registry | fps | 20 | 26.705 | 26.405 | 26.636 | 26.296 | -1.27459% | ±1.03633% | 0.0186/0.0403 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu10_direct_vs_registry | load_ms | 20 | 7.825 | 7.710 | 9.405 | 8.408 | -10.6013% | ±22.1033% | 0.3281/0.3132 | 一致 | **INFO** |
