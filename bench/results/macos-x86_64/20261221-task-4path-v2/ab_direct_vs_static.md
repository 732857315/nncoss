## macOS Same-Commit Release Strict All-Metrics A/B (Post-Opt): Direct vs Static Task Provider (bench-static-vision)

- **基线 (A)**：`direct (release, same-commit, post-opt)`
- **候选 (B)**：`static (release, same-commit, post-opt)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_static | p50_ms | 28 | 89.598 | 91.944 | 91.787 | 95.401 | 3.93784% | ±3.9753% | 0.0520/0.1405 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | p95_ms | 28 | 96.527 | 118.370 | 113.031 | 121.771 | 7.73213% | ±14.7845% | 0.2927/0.2887 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | fps | 28 | 11.161 | 10.877 | 10.943 | 10.597 | -3.15721% | ±3.14195% | 0.0490/0.1540 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_static | load_ms | 28 | 13.725 | 13.800 | 13.986 | 14.042 | 0.398686% | ±5.9223% | 0.8912/0.8881 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | first_frame_ms | 28 | 92.940 | 93.722 | 99.735 | 100.443 | 0.710069% | ±10.5365% | 0.8910/0.8908 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | peak_rss_mb | 28 | 61.605 | 61.764 | 61.588 | 61.762 | 0.282244% | ±0.193466% | 0.0058/0.0027 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_static | load_discover_ms | 28 | 0.000 | 0.016 | 0.000 | 0.016 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_static | load_model_open_ms | 28 | 13.725 | 13.749 | 13.986 | 13.984 | -0.0128874% | ±5.91674% | 0.9965/0.9964 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | p50_ms | 28 | 99.444 | 99.322 | 99.665 | 99.234 | -0.431747% | ±0.465213% | 0.0676/0.0864 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | p95_ms | 28 | 102.292 | 102.674 | 105.575 | 107.153 | 1.49453% | ±5.55181% | 0.5853/0.5809 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | fps | 28 | 10.056 | 10.068 | 10.035 | 10.078 | 0.426851% | ±0.464657% | 0.0703/0.0885 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_ms | 28 | 63.236 | 63.286 | 65.753 | 65.368 | -0.585737% | ±3.46224% | 0.7312/0.8073 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | first_frame_ms | 28 | 145.043 | 144.631 | 154.228 | 150.287 | -2.55553% | ±8.24172% | 0.5300/0.5540 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | peak_rss_mb | 28 | 48.910 | 49.027 | 48.965 | 49.074 | 0.22195% | ±0.288881% | 0.1266/0.1095 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_discover_ms | 28 | 0.000 | 0.015 | 0.000 | 0.015 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_integrity_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_dlopen_ms | 28 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_model_open_ms | 28 | 63.236 | 63.230 | 65.753 | 65.311 | -0.67214% | ±3.46209% | 0.6935/0.7795 | 可比 | 一致 | **INFO** |
