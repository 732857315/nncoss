## macOS Same-Commit Release v3 Strict A/B (In-Process Typed Bind): Direct vs Built-in Registry (vision, in-process typed bind)

- **基线 (A)**：`direct (release, same-commit, v3)`
- **候选 (B)**：`registry (release, same-commit, v3)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_registry | p50_ms | 60 | 80.114 | 80.231 | 80.293 | 80.334 | 0.0505471% | ±0.697542% | 0.8852/0.9237 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | p95_ms | 60 | 83.688 | 83.478 | 87.132 | 94.781 | 8.77788% | ±6.6204% | 0.0102/0.0124 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_registry | fps | 60 | 12.482 | 12.464 | 12.462 | 12.460 | -0.0204857% | ±0.688136% | 0.9527/0.9685 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | load_ms | 60 | 12.606 | 12.614 | 12.587 | 13.542 | 7.5939% | ±11.7924% | 0.2026/0.2062 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | first_frame_ms | 60 | 82.716 | 83.842 | 83.972 | 85.558 | 1.88933% | ±3.92165% | 0.3390/0.3409 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | peak_rss_mb | 60 | 61.424 | 61.748 | 61.497 | 61.558 | 0.0991962% | ±0.179015% | 0.2720/0.2705 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_registry | [诊断] load_discover_ms | 60 | 0.000 | 0.007 | 0.000 | 0.012 | N/A | ±N/A | 0.0173/0.0173 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_registry | [诊断] load_integrity_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_registry | [诊断] load_dlopen_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_registry | [诊断] load_model_open_ms | 60 | 12.606 | 12.569 | 12.587 | 13.499 | 7.24716% | ±11.7679% | 0.2227/0.2265 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p50_ms | 60 | 107.228 | 107.295 | 107.187 | 107.250 | 0.0588415% | ±0.0638061% | 0.0700/0.0904 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | p95_ms | 60 | 107.614 | 107.681 | 108.785 | 108.193 | -0.544557% | ±1.501% | 0.4707/0.4633 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | fps | 60 | 9.326 | 9.320 | 9.330 | 9.324 | -0.0587919% | ±0.0639218% | 0.0707/0.0910 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | load_ms | 60 | 60.077 | 60.129 | 59.986 | 60.192 | 0.342079% | ±0.528147% | 0.2000/0.1980 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | first_frame_ms | 60 | 168.814 | 168.991 | 168.831 | 168.303 | -0.312739% | ±0.539439% | 0.2507/0.2043 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | peak_rss_mb | 60 | 48.799 | 48.873 | 48.810 | 48.844 | 0.0680248% | ±0.205688% | 0.5107/0.4840 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_registry | [诊断] load_discover_ms | 60 | 0.000 | 0.007 | 0.000 | 0.008 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_registry | [诊断] load_integrity_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_registry | [诊断] load_dlopen_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_registry | [诊断] load_model_open_ms | 60 | 60.077 | 60.090 | 59.986 | 60.153 | 0.277653% | ±0.528013% | 0.2970/0.2953 | 可比 | 一致 | **DIAGNOSTIC** |
