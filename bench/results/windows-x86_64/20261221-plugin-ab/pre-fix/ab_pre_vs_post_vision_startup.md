## Windows Zero-Regression Gate 1b: Pre-plugin (3508e44) vs Post-plugin (9ebaed7) — Startup / Vision / Ops

- **基线 (A)**：`pre-plugin (3508e44)`
- **候选 (B)**：`post-plugin (9ebaed7)`
- **总判定**：**FAIL**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| cli_empty_startup | wall_ms | 24 | 20.612 | 21.055 | 20.604 | 21.599 | 4.82725% | ±4.26762% | 0.0283/0.0265 | 未验证 | **FAIL(REGRESSION)** |
| vision_v10_cnn448_rtx4060_exact | p50_ms | 30 | 13.078 | 13.161 | 13.618 | 13.445 | -1.27018% | ±5.38471% | 0.6331/0.6286 | 未验证 | **INCONCLUSIVE(NOISY)** |
| vision_v10_cnn448_rtx4060_exact | p95_ms | 30 | 14.074 | 14.074 | 14.784 | 14.560 | -1.51898% | ±7.13857% | 0.6666/0.6646 | 未验证 | **INFO** |
| vision_v10_cnn448_rtx4060_exact | fps_p50 | 30 | 76.478 | 75.985 | 74.222 | 74.807 | 0.788163% | ±4.47109% | 0.7211/0.7203 | 未验证 | **INCONCLUSIVE(NOISY)** |
| vision_v10_cnn448_rtx4060_exact | cold_ms | 30 | 54.551 | 52.957 | 62.606 | 60.536 | -3.30646% | ±5.51167% | 0.2297/0.8270 | 未验证 | **INFO** |
| vision_v10_cnn448_rtx4060_exact | peak_rss_mb | 30 | 112.959 | 112.984 | 113.652 | 113.670 | 0.015925% | ±0.0663854% | 0.6274/0.9856 | 未验证 | **INFO** |
| vision_v10_cnn448_rtx4060_exact | peak_vram_mb | 30 | 621.000 | 621.000 | 620.900 | 621.000 | 0.0161057% | ±0.0329398% | 0.3256/0.3256 | 未验证 | **INFO** |
| vision_v10_dinocrop_jepa_rtx4060_exact | p50_ms | 8 | 58.427 | 61.755 | 58.182 | 61.920 | 6.42425% | ±3.11688% | 0.0018/0.0070 | 未验证 | **FAIL(REGRESSION)** |
| vision_v10_dinocrop_jepa_rtx4060_exact | fps_p50 | 8 | 17.116 | 16.193 | 17.194 | 16.180 | -5.89656% | ±2.7219% | 0.0014/0.0064 | 未验证 | **FAIL(REGRESSION)** |
| vision_v10_dinocrop_jepa_rtx4060_exact | cold_ms | 8 | 144.996 | 138.269 | 153.460 | 148.810 | -3.03042% | ±4.18438% | 0.1305/0.7709 | 未验证 | **INFO** |
| vision_v10_dinocrop_jepa_rtx4060_exact | peak_rss_mb | 8 | 277.551 | 277.609 | 279.483 | 279.529 | 0.0164226% | ±0.163006% | 0.8185/0.9869 | 未验证 | **INFO** |
| vision_v10_dinocrop_jepa_rtx4060_exact | peak_vram_mb | 8 | 1272.000 | 1272.000 | 1272.000 | 1272.000 | 0% | ±0% | 1.0000/1.0000 | 未验证 | **INFO** |
| ops_gpu_rtx4060_exact | linear_256x1024_p50_ms | 20 | 0.667 | 0.666 | 0.678 | 0.670 | -1.2192% | ±4.01019% | 0.5322/0.5969 | 未验证 | **INCONCLUSIVE(NOISY)** |
| ops_gpu_rtx4060_exact | conv2d_56x56_64_p50_ms | 20 | 0.492 | 0.372 | 0.448 | 0.426 | -5.00251% | ±15.2334% | 0.5002/0.4855 | 未验证 | **INCONCLUSIVE(NOISY)** |
