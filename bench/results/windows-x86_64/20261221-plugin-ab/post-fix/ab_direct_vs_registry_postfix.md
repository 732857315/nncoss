## Windows Post-RgbView-Fix Strict Gate: Direct vs Built-in Registry (RTX 4060 & CPU10 Exact)

- **基线 (A)**：`direct (post-RgbView)`
- **候选 (B)**：`registry (post-RgbView)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_registry | p50_ms | 40 | 13.478 | 13.533 | 13.953 | 13.728 | -1.6126% | ±3.34121% | 0.3350/0.3395 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_registry | p95_ms | 40 | 14.579 | 14.344 | 15.274 | 14.938 | -2.20051% | ±6.79189% | 0.5161/0.5025 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | fps | 40 | 74.195 | 73.895 | 72.104 | 73.119 | 1.40769% | ±2.90249% | 0.3326/0.3486 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_registry | load_ms | 40 | 178.015 | 179.625 | 180.276 | 182.457 | 1.20981% | ±1.84914% | 0.1934/0.2441 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | first_frame_ms | 40 | 54.015 | 52.805 | 56.286 | 53.821 | -4.37986% | ±4.50622% | 0.0564/0.0453 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_rss_mb | 40 | 115.000 | 115.100 | 115.010 | 115.122 | 0.0978176% | ±0.0587995% | 0.0017/0.0008 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_vram_mb | 40 | 621.000 | 621.000 | 620.950 | 620.975 | 0.00402609% | ±0.0183953% | 0.6604/0.6564 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | p50_ms | 40 | 37.350 | 37.328 | 37.359 | 37.367 | 0.0206109% | ±0.881614% | 0.9625/0.9579 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_registry | fps | 40 | 26.775 | 26.790 | 26.774 | 26.772 | -0.00560255% | ±0.875665% | 0.9897/0.9885 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_registry | load_ms | 40 | 7.415 | 7.490 | 7.467 | 7.636 | 2.25652% | ±2.22493% | 0.0470/0.0343 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | peak_rss_mb | 40 | 53.900 | 54.200 | 53.977 | 54.138 | 0.29642% | ±0.36887% | 0.1121/0.0974 | 一致 | **INFO** |
