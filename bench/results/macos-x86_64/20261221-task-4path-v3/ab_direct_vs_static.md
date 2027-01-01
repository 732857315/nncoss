## macOS Same-Commit Release v3 Strict A/B (In-Process Typed Bind): Direct vs Static Task Provider (bench-static-vision, in-process typed bind)

- **基线 (A)**：`direct (release, same-commit, v3)`
- **候选 (B)**：`static (release, same-commit, v3)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_static | p50_ms | 60 | 78.153 | 78.047 | 78.599 | 78.150 | -0.571178% | ±0.688855% | 0.1024/0.1821 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | p95_ms | 60 | 80.995 | 80.376 | 87.540 | 85.697 | -2.10564% | ±5.27109% | 0.4273/0.3867 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | fps | 60 | 12.795 | 12.813 | 12.732 | 12.799 | 0.523756% | ±0.621119% | 0.0968/0.1871 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | load_ms | 60 | 12.225 | 12.200 | 12.293 | 12.262 | -0.254936% | ±0.847798% | 0.5497/0.7127 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | first_frame_ms | 60 | 80.712 | 80.425 | 83.541 | 83.744 | 0.243086% | ±5.82186% | 0.9337/0.9340 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | peak_rss_mb | 60 | 61.676 | 61.762 | 61.545 | 61.574 | 0.047814% | ±0.160277% | 0.5528/0.5797 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_static | [诊断] load_discover_ms | 60 | 0.000 | 0.013 | 0.000 | 0.014 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_static | [诊断] load_integrity_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_static | [诊断] load_dlopen_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_static | [诊断] load_model_open_ms | 60 | 12.225 | 12.157 | 12.293 | 12.216 | -0.628536% | ±0.845536% | 0.1422/0.3642 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_static | p50_ms | 60 | 107.436 | 107.473 | 107.484 | 107.503 | 0.0179057% | ±0.0715099% | 0.6182/0.7178 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | p95_ms | 60 | 107.954 | 107.881 | 108.026 | 108.358 | 0.307404% | ±0.641195% | 0.3413/0.3589 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | fps | 60 | 9.308 | 9.305 | 9.304 | 9.302 | -0.0175657% | ±0.0716183% | 0.6254/0.7230 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | load_ms | 60 | 59.956 | 60.096 | 61.047 | 60.091 | -1.56592% | ±3.2162% | 0.3339/0.3198 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | first_frame_ms | 60 | 168.982 | 168.798 | 168.895 | 168.310 | -0.34633% | ±0.540065% | 0.2044/0.1911 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | peak_rss_mb | 60 | 48.848 | 48.857 | 48.854 | 48.840 | -0.0299838% | ±0.182381% | 0.7433/0.7572 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_static | [诊断] load_discover_ms | 60 | 0.000 | 0.014 | 0.000 | 0.015 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_static | [诊断] load_integrity_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_static | [诊断] load_dlopen_ms | 60 | 0.000 | 0.000 | 0.000 | 0.000 | N/A | ±N/A | 1.0000/1.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_static | [诊断] load_model_open_ms | 60 | 59.956 | 60.050 | 61.047 | 60.044 | -1.642% | ±3.21609% | 0.3111/0.2970 | 可比 | 一致 | **DIAGNOSTIC** |
