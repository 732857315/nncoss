## macOS Same-Commit Release v3 Strict A/B (In-Process Typed Bind): Direct vs External Native Dylib (vision-plugin-bench, C ABI zero-DOM)

- **基线 (A)**：`direct (release, same-commit, v3)`
- **候选 (B)**：`plugin (release, same-commit, v3)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| v10_cnn448_cpu6_direct_vs_plugin | p50_ms | 28 | 84.139 | 82.642 | 83.864 | 83.927 | 0.0751716% | ±2.92265% | 0.9583/0.9624 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | p95_ms | 28 | 88.567 | 86.008 | 96.395 | 96.676 | 0.291487% | ±16.8663% | 0.9720/0.9699 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | fps | 28 | 11.885 | 12.100 | 11.945 | 11.966 | 0.174406% | ±2.49775% | 0.8871/0.9025 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | load_ms | 28 | 12.900 | 33.179 | 12.959 | 34.439 | 165.743% | ±22.9613% | 0.0000/0.0000 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_plugin | first_frame_ms | 28 | 85.572 | 85.779 | 88.082 | 89.641 | 1.77032% | ±7.37055% | 0.6261/0.6207 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_cpu6_direct_vs_plugin | peak_rss_mb | 28 | 61.699 | 62.055 | 61.570 | 61.949 | 0.616316% | ±0.209398% | 0.0000/0.0000 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_cpu6_direct_vs_plugin | [诊断] load_discover_ms | 28 | 0.000 | 0.120 | 0.000 | 0.134 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_plugin | [诊断] load_integrity_ms | 28 | 0.000 | 18.952 | 0.000 | 20.106 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_plugin | [诊断] load_dlopen_ms | 28 | 0.000 | 1.133 | 0.000 | 1.139 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_cpu6_direct_vs_plugin | [诊断] load_model_open_ms | 28 | 12.900 | 12.952 | 12.959 | 13.035 | 0.581537% | ±2.57261% | 0.6465/0.7900 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p50_ms | 28 | 98.128 | 97.747 | 97.934 | 97.851 | -0.0849847% | ±0.436433% | 0.6926/0.7797 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | p95_ms | 28 | 101.295 | 100.851 | 101.038 | 101.011 | -0.0272043% | ±0.726774% | 0.9393/0.9505 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | fps | 28 | 10.191 | 10.231 | 10.212 | 10.221 | 0.0808045% | ±0.435731% | 0.7065/0.7906 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | load_ms | 28 | 58.256 | 71.122 | 61.188 | 72.992 | 19.2911% | ±8.10055% | 0.0000/0.0003 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | first_frame_ms | 28 | 138.388 | 141.446 | 140.431 | 141.775 | 0.956586% | ±2.62209% | 0.4606/0.4476 | 可比 | 一致 | **INCONCLUSIVE(NOISY)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | peak_rss_mb | 28 | 48.828 | 49.062 | 48.835 | 49.071 | 0.483649% | ±0.332177% | 0.0059/0.0026 | 可比 | 一致 | **FAIL(REGRESSION)** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | [诊断] load_discover_ms | 28 | 0.000 | 0.107 | 0.000 | 0.127 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | [诊断] load_integrity_ms | 28 | 0.000 | 14.983 | 0.000 | 15.913 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | [诊断] load_dlopen_ms | 28 | 0.000 | 1.019 | 0.000 | 1.102 | N/A | ±N/A | 0.0000/0.0000 | 可比 | 一致 | **DIAGNOSTIC** |
| v10_cnn448_moltenvk555x_direct_vs_plugin | [诊断] load_model_open_ms | 28 | 58.256 | 54.492 | 61.188 | 55.826 | -8.76289% | ±8.44081% | 0.0424/0.0676 | 可比 | 一致 | **DIAGNOSTIC** |
