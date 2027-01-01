## Windows Same-Commit Release 4-Path A/B: Direct vs Built-in Registry (vision)

- **基线 (A)**：`direct (release, same-commit)`
- **候选 (B)**：`registry (release, same-commit)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| v10_cnn448_rtx4060_direct_vs_registry | p50_ms | 36 | 12.874 | 13.084 | 13.212 | 13.330 | 0.892341% | ±3.34085% | 0.5911/0.5766 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_registry | p95_ms | 36 | 14.358 | 14.697 | 15.033 | 15.689 | 4.36409% | ±6.91606% | 0.2086/0.2225 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | fps | 36 | 77.675 | 76.432 | 76.068 | 75.207 | -1.13232% | ±2.82925% | 0.4220/0.4036 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_registry | load_ms | 36 | 178.643 | 175.887 | 184.794 | 178.642 | -3.3287% | ±5.36026% | 0.2158/0.2146 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_rtx4060_direct_vs_registry | load_discover_ms | 36 | 0.000 | 0.003 | 0.000 | 0.003 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | load_integrity_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | load_dlopen_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | load_model_open_ms | 36 | 178.643 | 175.883 | 184.794 | 178.637 | -3.33163% | ±5.36027% | 0.2154/0.2142 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | first_frame_ms | 36 | 54.429 | 53.151 | 55.690 | 55.016 | -1.20892% | ±4.38781% | 0.5795/0.5905 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_rss_mb | 36 | 115.300 | 115.600 | 115.328 | 115.608 | 0.243268% | ±0.0528644% | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_rtx4060_direct_vs_registry | peak_vram_mb | 36 | 621.000 | 621.000 | 621.000 | 621.000 | 0% | ±0% | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | p50_ms | 36 | 37.395 | 37.613 | 37.474 | 37.645 | 0.454973% | ±0.548835% | 0.1013/0.0955 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_registry | p95_ms | 36 | 38.985 | 39.041 | 39.113 | 39.063 | -0.126393% | ±0.718655% | 0.7232/0.7161 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | fps | 36 | 26.742 | 26.587 | 26.689 | 26.567 | -0.455922% | ±0.542793% | 0.0970/0.0913 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_registry | load_ms | 36 | 7.641 | 7.642 | 8.219 | 8.058 | -1.95416% | ±8.20069% | 0.6316/0.6015 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu10_direct_vs_registry | load_discover_ms | 36 | 0.000 | 0.003 | 0.000 | 0.003 | N/A | ±N/A | 0.0000/0.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | load_integrity_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | load_dlopen_ms | 36 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | load_model_open_ms | 36 | 7.641 | 7.636 | 8.219 | 8.053 | -2.01932% | ±8.19835% | 0.6202/0.5893 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | first_frame_ms | 36 | 41.134 | 41.396 | 41.222 | 41.914 | 1.67743% | ±1.97412% | 0.0933/0.0874 | 一致 | **INFO** |
| v10_cnn448_cpu10_direct_vs_registry | peak_rss_mb | 36 | 54.700 | 54.900 | 54.725 | 55.014 | 0.527892% | ±0.29477% | 0.0009/0.0013 | 一致 | **INFO** |
