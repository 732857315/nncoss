## macOS Same-Commit Release Strict All-Metrics A/B (Post-Opt): Direct vs Built-in Registry (vision)

- **基线 (A)**：`direct (release, same-commit, post-opt)`
- **候选 (B)**：`registry (release, same-commit, post-opt)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_registry | p50_ms | 28 | 88.041 | 87.718 | 94.186 | 93.500 | -0.728095% | ±4.93656% | 0.7645/0.8512 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | p95_ms | 28 | 100.623 | 106.828 | 112.652 | 115.616 | 2.63098% | ±16.7382% | 0.7495/0.7332 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | fps | 28 | 11.359 | 11.400 | 10.818 | 10.870 | 0.479671% | ±4.38328% | 0.8240/0.8863 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | load_ms | 28 | 13.625 | 13.581 | 13.794 | 13.582 | -1.53928% | ±2.59096% | 0.2334/0.3811 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | first_frame_ms | 28 | 95.874 | 92.722 | 103.964 | 101.200 | -2.65915% | ±11.7913% | 0.6473/0.6664 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | peak_rss_mb | 28 | 61.650 | 61.754 | 61.652 | 61.752 | 0.162472% | ±0.18045% | 0.0757/0.0682 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | load_discover_ms | 28 | 0.000 | 0.005 | 0.000 | 0.005 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_registry | load_model_open_ms | 28 | 13.625 | 13.537 | 13.794 | 13.536 | -1.87019% | ±2.59141% | 0.1502/0.2880 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p50_ms | 28 | 98.979 | 99.284 | 98.758 | 98.937 | 0.181428% | ±0.749486% | 0.6234/0.6082 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p95_ms | 28 | 102.947 | 101.761 | 108.041 | 109.405 | 1.26311% | ±10.7813% | 0.8118/0.7995 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | fps | 28 | 10.103 | 10.072 | 10.127 | 10.109 | -0.179019% | ±0.748784% | 0.6277/0.6135 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_ms | 28 | 64.179 | 63.277 | 69.722 | 68.224 | -2.14811% | ±14.942% | 0.7703/0.7584 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | first_frame_ms | 28 | 146.649 | 143.994 | 153.221 | 147.749 | -3.57118% | ±7.0423% | 0.3073/0.2818 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | peak_rss_mb | 28 | 49.041 | 48.975 | 49.082 | 48.978 | -0.211188% | ±0.346468% | 0.2218/0.1868 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_discover_ms | 28 | 0.000 | 0.005 | 0.000 | 0.005 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_model_open_ms | 28 | 64.179 | 63.232 | 69.722 | 68.174 | -2.2192% | ±14.942% | 0.7629/0.7506 | 可比 | 一致 | **INFO** |
