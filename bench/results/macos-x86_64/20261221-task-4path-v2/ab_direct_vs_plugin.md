## macOS Same-Commit Release Strict All-Metrics A/B (Post-Opt): Direct vs External Native Dylib (vision-plugin-bench)

- **基线 (A)**：`direct (release, same-commit, post-opt)`
- **候选 (B)**：`plugin (release, same-commit, post-opt)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_plugin | p50_ms | 28 | 89.105 | 88.956 | 90.032 | 90.864 | 0.923706% | ±3.04331% | 0.5387/0.5987 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | p95_ms | 28 | 108.538 | 95.297 | 116.993 | 108.236 | -7.48439% | ±15.9109% | 0.3430/0.3142 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | fps | 28 | 11.223 | 11.241 | 11.144 | 11.051 | -0.827003% | ±2.68883% | 0.5333/0.6041 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | load_ms | 28 | 13.591 | 34.464 | 13.571 | 34.622 | 155.121% | ±4.53206% | 0.0000/0.0000 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_plugin | first_frame_ms | 28 | 92.938 | 91.741 | 99.274 | 103.341 | 4.0976% | ±15.7574% | 0.5980/0.6088 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | peak_rss_mb | 28 | 61.668 | 62.072 | 61.663 | 62.066 | 0.654075% | ±0.163707% | 0.0000/0.0000 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_plugin | load_discover_ms | 28 | 0.000 | 0.154 | 0.000 | 0.167 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_integrity_ms | 28 | 0.000 | 19.623 | 0.000 | 19.565 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_dlopen_ms | 28 | 0.000 | 1.249 | 0.000 | 1.271 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_cpu6_direct_vs_plugin | load_model_open_ms | 28 | 13.591 | 13.447 | 13.571 | 13.586 | 0.113207% | ±2.33547% | 0.9215/0.9392 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p50_ms | 28 | 98.899 | 99.268 | 99.142 | 98.994 | -0.149584% | ±0.613372% | 0.6209/0.7157 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p95_ms | 28 | 102.092 | 101.790 | 110.597 | 107.608 | -2.7024% | ±8.46193% | 0.5178/0.5110 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | fps | 28 | 10.111 | 10.074 | 10.089 | 10.104 | 0.152314% | ±0.616415% | 0.6163/0.7103 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_ms | 28 | 65.783 | 87.581 | 72.865 | 92.676 | 27.1873% | ±10.914% | 0.0000/0.0000 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | first_frame_ms | 28 | 147.884 | 148.197 | 155.180 | 154.554 | -0.403418% | ±4.9175% | 0.8676/0.8784 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | peak_rss_mb | 28 | 49.014 | 49.324 | 49.047 | 49.264 | 0.442016% | ±0.237129% | 0.0007/0.0018 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_discover_ms | 28 | 0.000 | 0.164 | 0.000 | 0.221 | N/A | ±N/A | 0.0001/0.0001 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_integrity_ms | 28 | 0.000 | 20.031 | 0.000 | 20.984 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_dlopen_ms | 28 | 0.000 | 1.304 | 0.000 | 1.336 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **INFO** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_model_open_ms | 28 | 65.783 | 65.966 | 72.865 | 70.101 | -3.79366% | ±10.593% | 0.4688/0.4949 | 可比 | 一致 | **INFO** |
