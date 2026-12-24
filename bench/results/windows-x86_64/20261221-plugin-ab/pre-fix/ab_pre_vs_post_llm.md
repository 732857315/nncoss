## Windows Strict Zero-Regression Gate 1a: Pre-plugin (3508e44) vs Post-plugin (9ebaed7, No Plugins) — LLM Exact

- **基线 (A)**：`pre-plugin (3508e44)`
- **候选 (B)**：`post-plugin (9ebaed7)`
- **总判定**：**INCONCLUSIVE**

| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| llm_qwen3_0.6b_q4_rtx4060_exact | prefill_tps | 30 | 3811.662 | 3814.766 | 3806.803 | 3809.466 | 0.0699488% | ±0.315903% | 0.6540/0.6371 | 一致 | **INCONCLUSIVE(NOISY)** |
| llm_qwen3_0.6b_q4_rtx4060_exact | decode_tps | 30 | 312.738 | 319.573 | 313.562 | 317.021 | 1.10312% | ±1.61294% | 0.1725/0.1787 | 一致 | **INCONCLUSIVE(NOISY)** |
| llm_qwen3_0.6b_q4_rtx4060_exact | ttft_ms | 30 | 67.162 | 67.108 | 67.250 | 67.203 | -0.0706613% | ±0.31946% | 0.6544/0.6375 | 一致 | **INFO** |
| llm_qwen3_0.6b_q4_rtx4060_exact | load_ms | 30 | 478.117 | 480.163 | 513.175 | 504.359 | -1.71796% | ±3.0895% | 0.2647/0.7966 | 一致 | **INFO** |
| llm_qwen3_0.6b_q4_rtx4060_exact | peak_rss_mb | 30 | 585.877 | 585.979 | 586.248 | 586.230 | -0.00310946% | ±0.15902% | 0.9684/0.9883 | 一致 | **INFO** |
| llm_qwen3_0.6b_q4_rtx4060_exact | peak_vram_mb | 30 | 845.000 | 845.000 | 845.000 | 845.000 | 0% | ±0% | 1.0000/1.0000 | 一致 | **INFO** |
| llm_qwen3_0.6b_q4_cpu10_exact | prefill_tps | 30 | 465.071 | 465.521 | 464.537 | 462.805 | -0.372792% | ±0.996706% | 0.4505/0.5194 | 一致 | **INCONCLUSIVE(NOISY)** |
| llm_qwen3_0.6b_q4_cpu10_exact | decode_tps | 30 | 130.707 | 130.405 | 130.645 | 129.924 | -0.552501% | ±0.873066% | 0.2058/0.2845 | 一致 | **INCONCLUSIVE(NOISY)** |
| llm_qwen3_0.6b_q4_cpu10_exact | load_ms | 30 | 105.388 | 105.976 | 106.344 | 107.463 | 1.05244% | ±3.37184% | 0.5282/0.5028 | 一致 | **INFO** |
| llm_qwen3_0.6b_q4_cpu10_exact | peak_rss_mb | 30 | 337.104 | 336.992 | 337.196 | 337.032 | -0.0488093% | ±0.0445184% | 0.0328/0.0327 | 一致 | **INFO** |
