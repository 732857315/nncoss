# `bench/` 基准结果与基线索引

本目录按平台与提交保存每一轮可复现基准测试的原始结果（小体积 JSON/CSV，大日志仍放 `tmp/`）。

## 目录结构

```
bench/
  README.md
  baselines.json
  results/
    <platform>/                  # windows-x86_64 | macos-x86_64 | linux-x86_64 | wasm32
      <YYYYMMDD>-<short_sha>/
        env.json                 # OS、CPU、GPU、驱动、rustc、构建标志、对手仓库与提交 SHA
        vision.json              # nncoss vision bench 或 tools/bench_vision.py 输出
        llm.json                 # nncoss bench llm 输出
        ops.json                 # nncoss bench ops 输出
        compare.json             # tools/bench_compare.py 多框架交替轮次输出
```

## 常用约定

- **时间单位**：延迟统一 `ms`（或算子微基准标注 `us`），吞吐统一 `FPS` 或 `tok/s`，内存统一 `MiB`。
- **精度分离**：`precision` 字段区分 `exact`（严格 0-ULP，必须通过原始位对拍）与 `approximate`（允许 FMA/快速路径，单列报告）。
- **统计口径**：`cold_ms` 为首帧冷启动（含管线创建）；丢弃 `warmup` 轮后对 `iters` 轮计算 `p50_ms`、`p95_ms`、`mean_ms`、`std_ms`、`cv`（`std / mean`）。
- **基线指针**：`baselines.json` 为每个平台维护 `previous`（上一版）与 `long_term_baseline`（首次全面领先外部对手后的固定提交，未达成前为 `null`）。
