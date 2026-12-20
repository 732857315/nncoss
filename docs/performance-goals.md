# 长期性能目标与验收准则

本文档定义 `nncoss` 的长期性能优化路线、横评口径、平台覆盖矩阵及第二阶段（超越外部对手后的自我迭代）数据规范。所有工程文档、基准脚本与后续验收均以本文为准。

## 一、两阶段总体目标

### 第一阶段：跨平台共同可比任务全面领先

在 `nncoss` 声明支持的每个平台上，在**共同支持的可比任务**中，显著领先以下外部推理引擎：

- `llama.cpp`（[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)）
- `ncnn_llm`（[futz12/ncnn_llm](https://github.com/futz12/ncnn_llm)）
- `ncnn`（[Tencent/ncnn](https://github.com/Tencent/ncnn)）
- `ncnn-MoE-Runtime`（[crafcat7/ncnn-MoE-Runtime](https://github.com/crafcat7/ncnn-MoE-Runtime)）

> 注：外部仓库的实际默认分支、最新 release 标签与 commit SHA 在每次横评前实时核实，并在当期 `bench/results/<platform>/<date>-<sha>/env.json` 中固化。若在 AVX2-only 等环境下需附带未合入上游的修正 PR（例如 `futz12/ncnn#4`、`crafcat7/ncnn-MoE-Runtime#28`），必须同时记录原版与修正版。

**平台推进顺序**：

1. **Windows x86-64（当前第一优先）**：`i7-13700H`（14C/20T，45 W TDP）+ `NVIDIA GeForce RTX 4060 Laptop GPU`（8 GiB VRAM）。优先建立可复现基线、定位并修复 RTX 4060 Exact 视觉任务慢于 CPU 的问题、完成与上述对手的可复现横评，并按瓶颈逐项优化。
2. **macOS x86-64**：`i7-9750H`（6C/12T）+ `AMD Radeon Pro 555X`（4 GiB VRAM，MoltenVK）。保留兼容并持续记录基准，深度调优在 Windows 阶段后推进。
3. **Linux x86-64**：原生 CPU / Vulkan GPU（无原生设备时若使用 WSL2 仅测 CPU 并显式注明虚拟化）。
4. **WASM（`wasm32-unknown-unknown` + SIMD128）**：`wasmtime` 与浏览器宿主（与外部 WASM 构建对照；若无对方构建则单列未测）。
5. **Android / iOS / ARM64**：缺设备时在下方平台矩阵中标为“缺设备未测”，不得计为领先。

### 第二阶段：全面领先后的自我超越

当某平台全部可比任务均已显著领先最快可比对手后，优化工作**不停止**，立即转入第二阶段——**与 `nncoss` 自身比速度**：

1. 将**首次全面领先的提交 SHA、构建配置、测试数据集与原始结果**写入 [bench/baselines.json](../bench/baselines.json) 固定为长期基线（`long_term_baseline`）。
2. 每轮优化同时对照：
   - **长期基线**（累计收益）
   - **优化前一版**（`previous`，单次收益）
3. 逐算子（GEMM/GEMV、卷积、Attention、量化/反量化、归一化、算子融合、内存访问与拷贝、线程调度、GPU 提交与同步）与端到端全部列明：
   - 原耗时、新耗时、绝对差（ms 或 µs）
   - 加速倍数（`old / new`）
   - 延迟降幅（`(old - new) / old`）
   - 吞吐提升（`new_tps / old_tps - 1`）
   - 波动（标准差与变异系数 CV = `std / mean`）
4. **Exact 与近似路径严格分开报告**；每次提交均须验证正确性（Exact 0-ULP 逐位一致或原始 `f32::to_bits()` 校验）、峰值内存/显存与端到端无回退。
5. **持续保留外部对照复测**，防止在后续功能或架构演进中失去相对外部框架的领先地位。

> 从第一阶段起即保存每一版原始基准数据到 `bench/results/`，为第二阶段建立连续可追溯的历史曲线。

## 二、公平对比与工程红线

1. **公平对比条件**：
   - 同硬件、同 OS、同模型权重（逐位相同，或明确注明“近似等效量化”并附困惑度 PPL 与贪心 token 一致率）。
   - 相同输入提示、生成长度、上下文深度、批大小与资源预算。
   - **另列**各自调优后的最佳配置（最佳线程数、Flash-Attention、批大小等），与“同资源/同配置”主表分开。
2. **禁止作弊与特化**：
   - 不得以降精度、剪算子、跳过任务、减小上下文或吞掉校验换取领先。
   - 不得为单一机型、单一模型或跑分输入硬编码；所有优化必须进入通用内核、调度策略与按硬件能力（AVX2/FMA/NEON/SIMD128/Vulkan dot product/正确舍入探针）动态分派的后端，并保留可移植标量/WASM 回退路径。
3. **必备指标**：
   - **LLM**：分开测量首 token 延迟（TTFT）、prefill 吞吐、decode 吞吐，覆盖上下文长度 `24 / 256 / 1024 / 4096` 与批量 `1`（及各方共同支持的 `>1`）。
   - **视觉与 `ncnn`**：同模型视觉端到端、算子级（`nncoss bench ops` vs `ncnn` 同形状微基准）分开比较；`ncnn` 默认 `benchncnn` 单独列为参考，不混入同模型主表。
   - **全表元数据**：构建参数（优化级别、LTO、CGU、编译器版本）、仓库提交 SHA、线程数、设备名与驱动版本、冷启动首帧（单列）、预热轮数、正式轮数、P50 / P95 / 均值 / CV、吞吐、峰值内存（RSS / PeakWorkingSetSize）与峰值显存（VRAM）、精度模式（Exact 必验，近似单列）。
4. **诚实汇报口径**：
   - 每平台每项明确写出**相对最快可比对手的倍率**（`nncoss / fastest_competitor` 对吞吐，`fastest_competitor / nncoss` 对延迟，统一标注“>1 为领先”）。
   - 单独列出**未领先项与下一步优化方案**。
   - 缺设备、无共同模型、未支持、资源不足或未实测一律明确标注，**不算赢**；不得用单项胜出推断全平台领先。

## 三、平台覆盖矩阵（当前状态）

| 平台 | 架构 / 后端 | 参考硬件 | 第一阶段横评状态 | 第二阶段基线 |
|---|---|---|---|---|
| Windows | x86-64 CPU + Vulkan GPU（+ 混合） | i7-13700H / RTX 4060 Laptop 8 GB | **首轮四框架 25 任务 + ncnn 算子横评已归档**（CPU 短上下文与 `ncnn_llm` 领先；长 Prefill 与 Vulkan 待攻关） | 待达成 |
| macOS | x86-64 CPU + MoltenVK GPU（+ 混合） | i7-9750H / Radeon Pro 555X 4 GB | 2026-12-21 120 条算子基线已归档；LLM 历史对照见 `benchmarks.md`，真实模型新版待补权重 | 待达成 |
| Linux | x86-64 CPU + Vulkan GPU | 未配置原生机（可评估 WSL2 CPU） | 未实测 | 待达成 |
| WASM | `wasm32` + SIMD128（`wasmtime`） | macOS / Windows 宿主 | 已有 tiny 验收，缺真实大模型新版对照 | 待达成 |
| Android | ARM64 CPU + Vulkan GPU | 缺设备 | 缺设备未测 | 待达成 |
| iOS | ARM64 CPU + Metal/MoltenVK | 缺设备 | 缺设备未测 | 待达成 |

## 四、数据目录与对比工具

- 原始结果归档：[bench/README.md](../bench/README.md) 说明 `bench/results/<platform>/<YYYYMMDD>-<short_sha>/` 目录结构与 JSON 规范。
- 基线指针：[bench/baselines.json](../bench/baselines.json) 记录每平台的 `previous` 与 `long_term_baseline`。
- 差异与回归报告：`tools/bench_diff.py` 读取基线/上一版/本版 JSON 生成逐项单次与累计收益对比（高亮任何回退）。
- 历史与最新横评表：[benchmarks.md](benchmarks.md)；RTX 4060 / 555X GPU 剖析：[gpu.md](gpu.md)。
