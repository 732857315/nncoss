# 与其他推理框架的速度对比

长期性能目标、跨平台矩阵与第二阶段自我迭代数据规范见[长期性能目标](performance-goals.md)与 [bench/README.md](../bench/README.md)。

在同一台机器上、用同一份权重，比较 nncoss 与 llama.cpp、ncnn_llm、ncnn-MoE-Runtime 的 prefill 与 decode 速度。结果只代表这台机器和这几个模型，不构成性能承诺。方法与历次结果的来龙去脉见[决策记录](decisions.md)，模型来源与校验值见[模型说明](models.md)。每次运行的结果与各框架基准程序的原始输出发布在 Hugging Face 数据集 [w732857315/nncoss](https://huggingface.co/datasets/w732857315/nncoss)。编译器、链接器与代码位置的影响见[编译器与工具链](#编译器与工具链)一节。

## 重放相同的输入

用 `nncoss bench llm --prompt-ids` 重放对照引擎实际接收的 token。输入文件为逗号分隔的十进制 ID，可在 ID 两侧留空白。必须使用相同的分词器、词表和特殊 token 约定。命令不会自动添加 BOS 或 EOS，也不能同时传 `--prompt-tokens`。

```sh
nncoss bench llm --model "$MODEL" --device cpu --prompt-ids tmp/prompt.txt --gen 64 --warmup 1 --rounds 3 --out tmp/cpu.json
nncoss bench llm --model "$MODEL" --device gpu --prompt-ids tmp/prompt.txt --gen 64 --warmup 1 --rounds 3 --out tmp/gpu.json
cargo run --release -p nncoss-gpu --example llm -- --model "$MODEL" --tokens tmp/prompt.txt --decode 63 --compare
```

前两条命令统计首 token 和后续 63 步。JSON 中 `prompt_hash` 用于核对输入序列，`tokens_hash` 用于核对输出序列。两者都使用按小端 u32 字节计算的 FNV-1a，不能代替逐位校验。第三条命令对稠密 GPU 模型逐步比较全部 logits，Exact 模式下有差异即返回失败。

跨框架配置中的 nncoss 与 ncnn-MoE-Runtime 候选可指定 `prompt_ids_path`，仍须保留 `prompt_tokens` 核对实际长度。省略路径或设为 `null` 时使用合成序列。llama-bench 与 benchllm 自己生成输入，给这两项传路径会报错。已知输入哈希不同的候选不计算倍率。哈希缺失时仍须单独核实输入。

`decode_p50_ms` 和 `decode_p95_ms` 衡量每轮从首 token 到生成结束的总延迟，查看慢请求时使用后者。`decode_p95_tps` 是吞吐量的高分位。仅生成首 token 时，这三项均为 `null`。

`tools/bench_compare.py` 单列两种计时边界。与 llama-bench 比较时取纯预填充，与 ncnn_llm、ncnn-MoE-Runtime 比较时用提示长度除以首 token 延迟。后者还可能包含分词、采样或输出处理开销。ncnn-MoE-Runtime 的 GPU 配置使用 hybrid，须单列为混合后端。没有复核实际输入、权重和设备的结果仅供诊断。

## 复核本地生成基准

下面的命令用于核对 `nncoss-llm` 的普通和推测生成。将 `$MODEL` 指向同一份对话模型包，固定设备、线程数、提示和采样配置。

```sh
NNCOSS_THREADS=2 cargo run --locked --release -p nncoss-llm --example bench -- \
  --model "$MODEL" --prompt 256 --decode 64 --generate --greedy --kv f16 --iterations 10
```

- 两种模式各预热一次，随后每轮交换先后顺序。每次创建独立会话，沿用相同的 KV 精度、稀疏度和采样种子。贪心输出逐轮与首次普通生成比对，预热也参与校验。
- `generation_sample` 记录每次正式测量的模式、轮次、实际生成量、秒数、草拟数和接受数。计时从处理提示的最后一个 token 开始，历史提示已提前填充。按模式对每轮的 `tokens / seconds` 取中位数，偶数轮取中间两项的均值。汇总行的生成量、草拟数和接受数来自该模式最后一轮。遇到立即终止的样本时不能据此评估吞吐。
- 省略 `--generate` 时，`inference_sample` 给出同轮的预填充和解码时长，单位为毫秒。两种计时均不覆盖完整请求的首 token 延迟。
- 加上 `--hybrid` 时，`hybrid_attached=true` 表示会话挂接了混合运行状态。具体算子仍可能回退到 CPU，确认 GPU 加速需另查实际提交和执行记录。

## 环境

- **CPU**：Intel Core i7-9750H，6 核 12 线程，支持 AVX2、FMA、F16C，不支持 AVX-512 与 VNNI。
- **内存**：16 GB。
- **系统与编译器**：macOS 15（Darwin 24.6），Apple Clang 17。
- **OpenMP**：本地 libomp，供需要它的框架使用。
- **机器负载**：机器同时运行着其他程序，测量期间负载在 1.8–7.0 之间。
- **测量时间**：2026-11-28。

## 方法

- **同一份权重**：每组对比里各框架运行的权重逐位相同。nncoss 用的三个模型已发布到 Hugging Face，现在是模型包（`.nncoss`），其中的解码器与测量时的 `.nncossllm` 文件逐字节相同，下载命令见[模型说明](models.md#已发布模型与数据集)。Qwen3-0.6B 的 Q8_0 GGUF 已从 Hugging Face 移除，生成命令与 SHA-256 见[模型说明](models.md#q8_0-模型与-llamacppncnn-moe-runtime-同一份权重对比用)。
  - **Q8_0 组**：llama.cpp 与 ncnn-MoE-Runtime 直接读 GGUF，nncoss 读无损转换后的包（现由纯 Rust `nncoss pack --precision int8` 完成；历史测量使用已归档脚本）。
  - **INT8 组**：ncnn_llm 读 ncnn 模型库的 `qwen3_0.6b_int8`，nncoss 读逐码导入的包（现由纯 Rust `nncoss pack` 直接导入 ncnn 目录；历史测量使用已归档脚本）。
- **各用自带的基准**：
  - **llama.cpp**（8e23278，CPU 构建）：`llama-bench -p 256 -n 64 -d 0,256 -r 3`。prefill 取空上下文的 pp256，decode 取深度 256 的 tg64。
  - **nncoss**（0c03a94）：`bench --tokens <256 个 token> --decode 64 --greedy --iterations 3`。
  - **ncnn_llm**（0538ae8）：自带的 `benchllm 4 <线程数>`（pp256、tg64）。
  - **ncnn-MoE-Runtime**（bc51ff2）：CLI 的 `run --metrics` 报告的 Prompt 与 Generation 速度。它的 CLI 会给提示加上聊天模板，多出十来个 token。
- **输入**：提示都是 256 个 token，由 ncnn_llm 的 benchllm 所用的同一段英文构造，贪心生成 64 个 token。
- **线程与轮次**：6 线程与 1 线程。每个组合跑两轮，第二轮倒序，以抵消机器状态随时间的漂移。表中两个数字分别是两轮的结果，两轮相同时只写一个。
- **原版与修正版**：ncnn_llm 与 ncnn-MoE-Runtime 同时测原版和加上本项目所提 PR 的版本。

  | 框架 | PR | 修正内容 |
  |---|---|---|
  | ncnn-MoE-Runtime | [crafcat7/ncnn-MoE-Runtime#28](https://github.com/crafcat7/ncnn-MoE-Runtime/pull/28) | GGUF 量化内核原先只在 MSVC 下编译 SIMD 版本 |
  | ncnn_llm | [futz12/ncnn_llm#61](https://github.com/futz12/ncnn_llm/pull/61) | LM Head 改读精确的 bf16 副本 |

  原版的 ncnn-MoE-Runtime 在 macOS 上要加上 [#27](https://github.com/crafcat7/ncnn-MoE-Runtime/pull/27) 才能编译。
- **ncnn_llm 的 ncnn 子模块**：子模块固定的 ncnn 在只有 AVX2 的 CPU 上 INT8 结果错误，生成乱码，所以 ncnn_llm 的两个版本都带着 [futz12/ncnn#4](https://github.com/futz12/ncnn/pull/4) 的修正。

## 结果

单位为 tokens/s。

### MNN-Pocket-0.3B Q8_0（官方 GGUF）

| 框架 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| **nncoss** | **465.7 / 444.5** | **78.9 / 80.1** | **156.0 / 157.3** | **57.8 / 58.2** |
| llama.cpp | 290.4 / 309.3 | 72.2 / 68.7 | 122.4 / 117.3 | 29.7 |
| ncnn-MoE-Runtime + #28 | 73.8 / 71.0 | 36.9 / 37.3 | 23.1 / 19.2 | 12.9 / 13.3 |
| ncnn-MoE-Runtime 原版 | 74.0 / 73.8 | 9.6 / 9.2 | 23.1 / 23.2 | 2.4 |

### Qwen3-0.6B Q8_0（由 Hugging Face 权重经 llama.cpp 转换量化）

| 框架 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| **nncoss** | **276.3 / 275.9** | **37.9 / 41.2** | **87.5 / 86.0** | **27.3 / 28.0** |
| llama.cpp | 206.6 / 179.8 | 32.3 / 36.1 | 64.2 / 64.7 | 14.3 / 14.5 |
| ncnn-MoE-Runtime + #28 | 46.1 / 40.3 | 26.8 / 26.1 | 12.7 / 10.2 | 6.4 |
| ncnn-MoE-Runtime 原版 | 48.3 / 45.5 | 5.2 | 12.5 / 12.6 | 1.2 |

### Qwen3-0.6B INT8（ncnn 模型库，64 元素一块）

| 框架 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| nncoss | 306.8 / 306.6 | 27.1 / 27.5 | 92.1 / 92.5 | 15.2 / 15.7 |
| ncnn_llm 原版 | **400.7 / 397.2** | 16.7 / 17.0 | **103.7 / 103.0** | 15.1 / 15.0 |
| ncnn_llm + #61 | 397.1 / 396.3 | **29.9 / 30.1** | 102.5 / 102.7 | **17.6 / 17.5** |

## 结论

- **与 llama.cpp 比（同一份 Q8_0 权重）**：nncoss 的 prefill 在 6 线程下是 llama.cpp 的 1.3–1.6 倍，1 线程约为 1.3 倍；decode 在 6 线程下快 9–17%，1 线程约为 llama.cpp 的 1.9–2.0 倍。
- **与 ncnn_llm 比（同一个 INT8 模型）**：
  - 两边的 LM Head 都读 622 MB 的 f32 时，nncoss 的 decode 在 6 线程下约为 ncnn_llm 的 1.6 倍。
  - ncnn_llm 加上 #61 后 LM Head 改读 bf16，每个 token 少读 311 MB，decode 反超 nncoss 约 10%。本次测量时 nncoss 的 INT8 模型 LM Head 仍为 f32（后续版本已支持 bf16 与 INT8 LM Head，见 [模型说明](models.md#qwen3-06b-int8与-ncnn_llm-同一模型对比用)）。
  - prefill 仍是 ncnn_llm 快，6 线程约为 nncoss 的 1.3 倍，1 线程约为 1.1 倍。
- **ncnn-MoE-Runtime**：在这台机器上明显慢。#28 让 decode 提高到原来的 3.8–5.4 倍，但 prefill 仍把量化权重还原成 f32 再做 f32 GEMM，只有其他框架的 1/4 到 1/6 左右。
- **误差范围**：机器负载变化时，同一格两轮相差可达约 15%，小于这个幅度的差别不应解读。


## 编译器与工具链

在同一台机器上，比较编译器、链接器与代码在内存中的位置对 nncoss、ncnn_llm、llama.cpp 速度的影响。测量时间为 2026-11-28 至 29，结果只代表这台机器（Intel Core i7-9750H，macOS 15）。

### 比较的工具链

| 框架 | 默认工具链 | 另外比较 |
|---|---|---|
| nncoss（main，a57947d 起的代码） | rustc 1.96.1（自带 LLVM 22.1.2）+ 苹果 ld（ld-1167.5） | lld 23.1.6 或 mold 3.0.0 链接；`-C llvm-args=-align-loops=32`；由 LLVM 23.1.6 生成机器码 |
| ncnn_llm（cb7d040，即 0538ae8 加 #61，ncnn 子模块带 futz12/ncnn#4） | 苹果 clang 17.0.0（Command Line Tools 16.4） | Clang 23.1.6 |
| llama.cpp（8e23278） | 苹果 clang 17.0.0，CMake 找不到 OpenMP，构建不带 OpenMP | Clang 23.1.6，带 OpenMP 与不带 OpenMP 各一份 |

- **LLVM/Clang 23.1.6** 来自 conda-forge，因为 LLVM 官方的 macOS 预编译包只有 ARM64 版。
- **OpenMP 运行库**：ncnn_llm 的两个构建都用 libomp 23.1.6，所以只差编译器。
- **nncoss 用 LLVM 23 生成机器码**：用 `-C linker-plugin-lto` 让 rustc 输出 LLVM bitcode，再由 lld 23 在链接时完成 LTO 与代码生成。rustc 传给链接器的是 ELF 链接器的参数写法，macOS 的 ld64.lld 不接受，需要一个转换参数的包装脚本。
- **mold 3.0.0**（331ac663）是 Rust 重写的版本，支持 Mach-O，以 `ld64.mold` 的名字调用时按苹果链接器的方式工作。

### 方法

- **基准与参数**：与前文“方法”一节相同，同一份权重。所有构建在一次运行里交替执行，6 线程与 1 线程各两轮，第二轮倒序。
- **正确性**：
  - nncoss 的六个构建生成的 token 完全相同。LLVM 23 构建通过 nncoss-llm 的全部测试，mold 链接的构建通过整个工作区的测试。
  - ncnn_llm 两个构建的 ctest 都是 3/3。
  - llama.cpp 三个构建的 ctest 结果相同，只有三项因本机环境失败：参数解析测试里需要联网的下载部分、没有下载的 Git LFS 词表、需要 torch 2.11 以上的 FP8 转换测试。
- **机器负载**：第一轮 6 线程时负载在 8–10 之间，所有框架的 decode 都偏低（例如 MNN-Pocket 约 43 tokens/s，第二轮为 60–75）。比较只在同一轮内进行；跨框架的数字以第二轮为准。

### 构建与链接耗时

从零构建，`-j 10`，各测一次：

| 项目 | 苹果 clang 17：配置 / 编译 | Clang 23：配置 / 编译 |
|---|---|---|
| ncnn_llm（含 ncnn） | 102 s / 227 s | 115 s / 291 s |
| llama.cpp | 5 s / 209 s | 13 s / 241 s（不带 OpenMP：10 s / 249 s） |

nncoss 基准程序的最终链接，用 rustc 给出的同一条链接命令交替执行 10 次：

| 链接器 | 中位数 | 最快 |
|---|---|---|
| mold 3.0.0 | 79 ms | 75 ms |
| 苹果 ld（ld-1167.5） | 120 ms | 112 ms |
| lld 23.1.6 | 361 ms | 346 ms |

### 运行速度

单位为 tokens/s，两个数字分别是两轮的结果，两轮相同时只写一个。

#### MNN-Pocket-0.3B Q8_0

| 框架与工具链 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| llama.cpp，苹果 clang 17（无 OpenMP） | 273.4 / 279.4 | 43.2 / 66.8 | 99.4 / 120.0 | 24.7 / 29.6 |
| llama.cpp，Clang 23 + OpenMP | 284.1 / 278.6 | 43.4 / 60.4 | 99.7 / 120.4 | 25.1 / 29.8 |
| llama.cpp，Clang 23（无 OpenMP） | 288.3 / 310.1 | 43.0 / 63.4 | 98.4 / 118.7 | 23.2 / 29.8 |
| nncoss，LLVM 22 + 苹果 ld（默认） | 345.0 / 424.4 | 44.6 / 75.3 | 154.8 / 135.3 | 57.8 / 51.2 |
| nncoss，LLVM 22 + lld 23 | 361.7 / 450.9 | 44.0 / 75.0 | 168.8 / 162.5 | 52.7 / 48.8 |
| nncoss，LLVM 22 + mold 3.0 | 336.8 / 442.1 | 43.7 / 74.5 | 164.0 / 160.3 | 53.0 / 49.6 |
| nncoss，LLVM 22 + 循环 32 字节对齐 | 347.6 / 456.7 | 43.9 / 75.3 | 173.8 / 160.4 | 56.3 / 52.9 |
| nncoss，LLVM 23（链接时 LTO） | 304.3 / 420.9 | 41.8 / 75.7 | 155.1 / 143.0 | 57.4 / 53.2 |
| nncoss，LLVM 23 + 循环 32 字节对齐 | 349.2 / 459.5 | 44.3 / 75.2 | 173.8 / 163.0 | 56.8 / 53.2 |

#### Qwen3-0.6B Q8_0

| 框架与工具链 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| llama.cpp，苹果 clang 17（无 OpenMP） | 177.5 / 170.8 | 22.3 / 33.4 | 54.6 / 66.6 | 12.0 / 14.2 |
| llama.cpp，Clang 23 + OpenMP | 158.1 / 167.2 | 22.8 / 33.3 | 54.3 / 67.1 | 11.5 / 14.0 |
| llama.cpp，Clang 23（无 OpenMP） | 165.9 / 169.8 | 22.6 / 33.3 | 56.0 / 66.5 | 11.9 / 14.1 |
| nncoss，LLVM 22 + 苹果 ld（默认） | 215.1 / 238.8 | 22.6 / 38.4 | 86.8 / 86.3 | 27.1 / 27.0 |
| nncoss，LLVM 22 + lld 23 | 194.3 / 256.1 | 21.8 / 38.1 | 95.1 / 93.0 | 26.2 / 25.2 |
| nncoss，LLVM 22 + mold 3.0 | 212.6 / 233.8 | 22.4 / 37.6 | 95.5 / 94.2 | 26.3 / 26.0 |
| nncoss，LLVM 22 + 循环 32 字节对齐 | 220.3 / 239.3 | 22.7 / 38.1 | 94.6 / 86.5 | 27.2 / 25.9 |
| nncoss，LLVM 23（链接时 LTO） | 209.7 / 237.5 | 22.1 / 37.7 | 85.6 / 81.2 | 27.2 / 25.9 |
| nncoss，LLVM 23 + 循环 32 字节对齐 | 219.6 / 254.6 | 22.0 / 39.3 | 96.8 / 88.6 | 27.6 / 25.5 |

#### Qwen3-0.6B INT8（ncnn 模型库）

| 框架与工具链 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|
| ncnn_llm，苹果 clang 17 | 269.8 / 326.6 | 18.1 / 27.7 | 85.3 / 97.6 | 12.7 / 17.3 |
| ncnn_llm，Clang 23 | 262.9 / 332.9 | 17.9 / 27.3 | 94.1 / 95.1 | 15.0 / 15.9 |
| nncoss，LLVM 22 + 苹果 ld（默认） | 220.5 / 255.7 | 14.6 / 25.4 | 90.9 / 85.7 | 15.5 / 14.4 |
| nncoss，LLVM 22 + lld 23 | 212.0 / 257.7 | 14.2 / 25.4 | 101.0 / 95.1 | 15.1 / 14.2 |
| nncoss，LLVM 22 + mold 3.0 | 236.7 / 283.6 | 14.6 / 25.5 | 103.1 / 94.2 | 15.0 / 14.1 |
| nncoss，LLVM 22 + 循环 32 字节对齐 | 232.6 / 254.2 | 14.7 / 24.9 | 103.4 / 95.4 | 15.2 / 14.4 |
| nncoss，LLVM 23（链接时 LTO） | 204.5 / 252.9 | 14.6 / 24.7 | 83.1 / 86.0 | 13.5 / 14.3 |
| nncoss，LLVM 23 + 循环 32 字节对齐 | 230.4 / 275.6 | 14.5 / 24.8 | 91.5 / 94.7 | 13.5 / 13.8 |

### 结论

- **编译器**：苹果 clang 17 与 Clang 23 对 ncnn_llm 和 llama.cpp 没有稳定的差别。差别的方向在两轮之间不一致，幅度在机器波动之内；两者的热点都是手写的 SIMD 内核。Clang 23 编译要多花 15–28% 的时间。
- **OpenMP**：llama.cpp 用 Clang 23 带上 OpenMP 并没有更快，6 线程 prefill 反而略低（Qwen3 Q8_0：158.1 / 167.2，不带 OpenMP 为 165.9 / 169.8），它自带的线程池已经足够。
- **LLVM 23 生成的 nncoss 代码**与 LLVM 22 速度相同，token 也完全相同。换用 LLVM 23 没有收益，还需要包装链接器。
- **代码位置**：nncoss 换用 lld 或 mold 链接，或把循环对齐到 32 字节，单线程 prefill 提高约 8–20%，decode 不变：
  - Qwen3 Q8_0：86.8 / 86.3 → 93.0–95.5（lld、mold）；
  - INT8：90.9 / 85.7 → 101.0–103.4 / 94.2–95.4；
  - MNN-Pocket：154.8 / 135.3 → 164.0–173.8 / 160.3–163.0。

  这台 i7-9750H 受 Intel 的 JCC 勘误影响：热循环里的跳转跨越或止于 32 字节边界时用不上解码缓存，速度随代码在内存中的位置变化。三种做法都让热点落在了更好的位置，其中只有循环对齐是确定的，不依赖链接器碰巧的布局。本次测量后，仓库已在 `.cargo/config.toml` 中为 `x86_64` 目标默认启用 `-C llvm-args=-align-loops=32`。
- **链接速度**：mold 最快，苹果 ld 次之，lld 23 最慢，但 nncoss 的链接只占构建时间很小的一部分。
- **同一份权重下的框架差距**（第二轮，6 线程）基本不随工具链改变：
  - Q8_0 上 nncoss 的 prefill 约为 llama.cpp 的 1.4–1.6 倍。MNN-Pocket 各构建为 420.9–459.5 对 278.6–310.1，Qwen3 为 233.8–256.1 对 167.2–170.8。decode 快 11–25%。
  - INT8 上 ncnn_llm 的 6 线程 prefill 仍快 15–32%（326.6 / 332.9 对 252.9–283.6）。单线程时，nncoss 加上代码位置的改善后与 ncnn_llm 相当（第二轮 94.2–95.4 对 95.1–97.6）。

## 模型包统一前后

2026-12-06 在同一台 i7-9750H 上，比较对话模型改为模型包之前与之后的速度。
- **合并前**：main 15a0bda，读单独的 `.nncossllm`。
- **合并后**：PR #30 合并后的 e635d73，读 `.nncoss`。

旧版用的 `.nncossllm` 从模型包中取出，与包中的解码器逐字节相同。测量期间机器上没有运行其他测量或编译。

- **端到端**：`nncoss chat --model <模型> --prompt 你好 --decode 1 --temperature 0` 的墙钟时间，包括读文件、加载解码器与分词器、prefill 和生成一个 token。
- **解码器加载与速度**：`bench --model <模型> --prompt 256 --decode 64 --greedy --iterations 3`，线程数由 `NNCOSS_THREADS` 指定。
  - 解码器加载是 `Model::from_bytes` 的时间，不含读文件；表中是每个版本四次测量（两轮 × 两种线程数）的范围。
  - prefill 与 decode 的单位为 tokens/s。
- **轮次**：每个组合跑两轮，第二轮倒序，同一模型内新旧版本交替。表中两个数字分别是两轮的结果，两轮相同时只写一个。

| 模型 | 版本 | 端到端（s） | 解码器加载（ms） | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|---|---|---|
| MNN-Pocket-0.3B QAT Q4 | 合并前 | 0.70 / 0.43 | 92–106 | 415.1 / 443.2 | 132.9 / 141.9 | 102.8 / 103.9 | 46.4 / 46.3 |
|  | 合并后 | 0.61 / 0.47 | 99–107 | 394.9 / 455.4 | 135.3 / 145.9 | 105.9 / 97.6 | 45.7 / 43.0 |
| MNN-Pocket-0.3B Q8_0 | 合并前 | 1.00 / 1.05 | 535–598 | 660.3 / 665.5 | 82.8 / 82.2 | 169.2 / 168.0 | 55.8 / 55.9 |
|  | 合并后 | 0.99 / 1.01 | 541–583 | 658.7 / 675.5 | 83.1 / 81.5 | 170.3 / 168.2 | 55.8 / 55.6 |
| MNN-Pocket-0.3B QAT f32 | 合并前 | 2.10 / 2.13 | 1231–1735 | 239.4 / 206.5 | 25.5 / 24.5 | 55.1 / 55.5 | 14.4 / 14.3 |
|  | 合并后 | 2.31 / 2.04 | 1263–1422 | 231.4 / 244.5 | 25.4 / 25.7 | 56.4 / 55.8 | 14.3 |
| Qwen3-0.6B Q4 | 合并前 | 1.06 / 0.95 | 183–193 | 249.3 / 222.4 | 75.0 / 69.8 | 59.3 / 61.1 | 24.3 / 25.2 |
|  | 合并后 | 1.01 / 1.00 | 187–214 | 213.7 / 251.2 | 61.9 / 76.8 | 61.1 / 59.2 | 24.9 / 23.3 |
| Qwen3-0.6B Q8_0 | 合并前 | 2.21 / 2.11 | 1202–1236 | 367.4 / 357.2 | 41.9 / 41.7 | 91.1 / 92.7 | 26.9 / 26.5 |
|  | 合并后 | 2.15 / 2.06 | 1204–1252 | 361.5 / 365.1 | 42.1 / 41.5 | 92.9 / 90.7 | 26.4 / 26.7 |
| Qwen3-0.6B INT8（ncnn） | 合并前 | 2.40 / 2.30 | 1335–1428 | 387.4 / 379.8 | 37.1 / 37.2 | 96.6 / 98.3 | 19.7 |
|  | 合并后 | 2.26 / 2.19 | 1326–1403 | 377.0 / 386.9 | 37.2 | 98.7 / 96.6 | 19.7 / 19.5 |
| Qwen3-1.7B Q4 | 合并前 | 1.85 | 548–743 | 81.3 / 55.3 | 25.3 / 21.4 | 20.5 | 8.8 |
|  | 合并后 | 1.65 / 2.14 | 575–842 | 65.6 / 56.1 | 23.3 / 20.9 | 19.3 / 20.6 | 7.9 / 8.6 |

语音模型在合并前的 main 上还不存在，所以与第一版模型包 51d05a9 比较，用的是同一个 INT8 模型包：
- **ASR**：识别一段 8.8 s 的中文录音。
- **TTS**：朗读“吻灵枢是基于 WebAssembly、以 LLVM 为编译基础的跨平台神经网络框架。”。

实时率是生成与解码所用的时间除以音频时长。

| 模型 | 版本 | 加载（s） | 实时率 | 端到端（s） | 峰值内存（GB） |
|---|---|---|---|---|---|
| Qwen3-ASR-0.6B INT8 | 51d05a9 | 2.8 / 2.4 | 0.18 | 5.24 / 4.23 | 1.52 |
|  | 合并后 | 2.4 / 2.5 | 0.18 | 4.21 / 4.27 | 1.51 |
| Qwen3-TTS-12Hz-0.6B-CustomVoice INT8 | 51d05a9 | 2.8 / 2.9 | 1.19 / 1.24 | 11.92 / 12.34 | 1.20 / 1.19 |
|  | 合并后 | 2.7 / 2.6 | 1.19 | 11.70 / 11.68 | 1.22 / 1.20 |

结论：

- **速度没有变化**。新旧版本之间的差别都在同一版本两轮之间的波动之内，也没有一致的方向：
  - Qwen3-0.6B Q4 的 6 线程 decode，同一版本两轮之间就相差 7–24%；
  - 1.7B 的 6 线程 prefill，合并前两轮相差 47%。
- **原因**：改动只涉及模型文件的格式与加载代码，推理内核没有改。从包中读解码器与从单独文件读用时相同。bench 的峰值内存新旧完全相同；端到端的峰值内存相差不到 3%，同一版本两轮之间也相差约 2%。
- **输出完全相同**：每个模型新旧版本生成的 token 校验和相同，对话的回复相同，两个版本的 ASR 文字与 TTS 写出的 WAV 也逐字节相同。
- **看起来变慢的几项来自 CPU 频率的变化**（同日复查）。对上表中新版较慢的几项（Qwen3-0.6B／1.7B Q4、MNN Q4 与端到端）再做 6 对交替测量：
  - 测量期间 `pmset -g therm` 报告的 `CPU_Speed_Limit` 在 40–100 之间变化。
  - 改用不受频率影响的计数：单线程，每次运行前等 `CPU_Speed_Limit` 回到 100，看 `/usr/bin/time -l` 的指令数与周期数（`--prompt 128 --decode 64 --greedy --iterations 2`，各 3 次）：

  | 模型 | 指令数 新/旧 | 周期数 新/旧 |
  |---|---|---|
  | Qwen3-1.7B Q4 | 0.9999 | 1.0036 |
  | Qwen3-0.6B Q4 | 1.0002 | 1.0050 |
  | MNN-Pocket-0.3B QAT Q4 | 1.0000 | 1.0031 |

  两个版本执行的指令数相同，周期数只多 0.3–0.5%。多出的这点周期可能来自代码与数据在内存中的位置（见[编译器与工具链](#编译器与工具链)中的 JCC 勘误），比频率带来的波动小得多。

  同一批运行中，由周期数与用时推算的频率在 3.4–4.1 GHz 之间，decode 速度随频率变化，最多相差约 20%。最慢的两次分别是 3.4 GHz 下的旧版与新版。

  因此，比较版本之间的速度应以指令数与周期数为准；tokens/s 只有在频率稳定时才能比较。

### GPU 与 WASM

同日在 GPU 与 WASM 上做同样的对比，测量期间 `CPU_Speed_Limit` 一直是 100。表中是中位数，左边是合并前，右边是合并后。

**GPU**：Radeon Pro 555X，MoltenVK 1.4.2。
- 用的是各自版本的 `nncoss-gpu` 示例 `llm`：旧版读 `.nncossllm`，新版读模型包。参数为 `--prompt 256 --decode 64 --iterations 3`，新旧交替 3 对。
- 读取是从文件得到 `Model` 的时间，上传是写入显存的时间。prefill 与 decode 的单位为 tokens/s。

| 模型 | 读取（s） | 上传（s） | prefill | decode | GPU 每 token（ms） |
|---|---|---|---|---|---|
| MNN-Pocket-0.3B QAT Q4 | 0.19 → 0.12 | 0.53 → 0.54 | 163.0 → 162.9 | 54.7 → 56.0 | 17.97 → 17.64 |
| MNN-Pocket-0.3B Q8_0 | 0.80 → 0.65 | 2.42 → 2.30 | 388.1 → 387.9 | 65.0 → 65.4 | 15.07 → 15.08 |
| MNN-Pocket-0.3B QAT f32 | 1.83 → 1.41 | 2.22 → 2.21 | 361.4 → 360.2 | 49.4 → 49.6 | 19.93 → 19.95 |
| Qwen3-0.6B Q4 | 0.35 → 0.23 | 0.82 → 0.87 | 85.8 → 85.8 | 40.7 → 40.9 | 23.86 → 23.94 |
| Qwen3-0.6B Q8_0 | 1.58 → 1.34 | 4.04 → 4.10 | 224.4 → 224.6 | 34.2 → 34.4 | 28.51 → 28.59 |
| Qwen3-0.6B INT8（ncnn） | 1.81 → 1.44 | 3.63 → 3.80 | 288.7 → 288.8 | 41.5 → 41.8 | 23.34 → 23.40 |
| Qwen3-1.7B Q4 | 1.05 → 0.66 | 2.08 → 2.07 | 27.3 → 27.3 | 19.9 → 20.0 | 49.44 → 49.50 |

**WASM**：wasmtime 50.0.1。
- 两个版本各自编译 `nncoss_llm.wasm`（新版大 1,180 字节，多了以嵌入为输入等接口）。
- 由宿主脚本（现整合至 `tools/check_wasm.py`，原生分块核验已迁入纯 Rust `nncoss verify chunked`）按 1 MiB 分块写入同一份解码器，prompt 16 个 token，贪心 decode 8 个，新旧交替 2 对。
- 指令数与周期数是整个宿主进程的计数，包括 wasmtime 编译模块。

| 模型 | 分块加载（s） | prefill（s） | decode（s） | 指令数 新/旧 | 周期数 新/旧 |
|---|---|---|---|---|---|
| MNN-Pocket-0.3B QAT Q4 | 0.15 → 0.12 | 6.44 → 6.38 | 3.98 → 3.96 | 0.9999 | 0.9982 |
| MNN-Pocket-0.3B Q8_0 | 0.92 → 0.92 | 7.48 → 7.23 | 4.56 → 4.56 | 1.0002 | 0.9985 |
| MNN-Pocket-0.3B QAT f32 | 2.60 → 2.16 | 9.28 → 9.18 | 5.83 → 5.84 | 1.0043 | 0.9914 |
| Qwen3-0.6B Q4 | 0.29 → 0.24 | 12.29 → 12.33 | 8.20 → 8.17 | 0.9999 | 0.9992 |
| Qwen3-0.6B Q8_0 | 1.96 → 1.69 | 13.17 → 12.56 | 8.62 → 8.43 | 1.0001 | 0.9911 |
| Qwen3-0.6B INT8（ncnn） | 2.07 → 2.03 | 11.97 → 12.04 | 8.04 → 8.11 | 1.0005 | 1.0000 |
| Qwen3-1.7B Q4 | 0.82 → 0.75 | 36.61 → 36.58 | 22.31 → 22.28 | 0.9998 | 0.9996 |

结论：

- **GPU 上推理速度不变**：
  - prefill、decode 与每 token 的 GPU 时间相差都在 1% 以内。MNN Q4 除外：它的 decode 两边都在 54–61 之间波动，每 token 的调度次数与贪心 token 的校验和完全相同。
  - 内核与 `nncoss-gpu` 本身没有改动。
- **GPU 示例读模型快了 15–37%**：
  - 旧示例先把整个文件读进内存，再交给 `Model::from_bytes`；新示例经 `load_decoder` 把包中的解码器按 8 MB 分块写入 `ModelLoader`，不再另存整个文件。
  - 对话程序在 CPU 上以前就是分块读入，所以前面的端到端时间没有这项变化。
- **WASM 上速度不变**：
  - 指令数相同（新/旧在 0.9998–1.0005 之间，MNN f32 为 1.0043），prefill 与 decode 的用时相差都在 5% 以内（多数在 1% 以内），没有一致的方向，贪心 token 相同。
  - 分块加载两边用的是同一个宿主脚本与同一个文件，用时的差别属于波动。

### ASR 与 TTS

这一节比较的是 CPU 上的速度（测量时语音模型还没有 GPU 与 WASM 版本，之后的结果见[统一接口的 WASM 与原生对拍](#统一接口的-wasm-与原生对拍)）。比较三个版本：
- **ce7e9fb**：加入 ASR 时，只能读 Hugging Face 目录；
- **main**：PR #30 合并后；
- **修正后**：本节末尾说明的修正。

（第一版模型包 51d05a9 另测一轮，结果与 main 相同。）

每个版本分别从 HF 目录和 INT8 模型包加载，任务与上文相同：识别 8.8 s 的中文录音，朗读一句中文。
- **默认线程**：跑 3 轮，表中是中位数。实时率是推理用时除以音频时长；总用时包括启动、加载与推理。
- **单线程**：`NNCOSS_THREADS=1`、`RAYON_NUM_THREADS=1`，跑 2 轮，记录周期数（整个进程）。
- **测量条件**：每次运行前等 `CPU_Speed_Limit` 回到 100。

| 模型 | 版本 | 来源 | 加载（s） | 实时率 | 总用时（s） | 峰值内存（GB） | 单线程周期数 |
|---|---|---|---|---|---|---|---|
| Qwen3-ASR-0.6B | ce7e9fb | 目录 | 6.5 | 0.18 | 8.3 | 1.87 | 38.3 G |
|  | main | 目录 | 6.1 | 0.18 | 7.9 | 1.98 | 39.3 G |
|  | 修正后 | 目录 | 6.0 | 0.18 | 7.8 | 1.87 | 38.0 G |
|  | main | 模型包 | 2.6 | 0.18 | 4.4 | 1.52 | 26.6 G |
|  | 修正后 | 模型包 | 2.4 | 0.18 | 4.1 | 1.51 | 26.7 G |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | ce7e9fb | 目录 | 5.9 | 1.19 | 14.9 | 1.17 | 99.0 G |
|  | main | 目录 | 5.7 | 1.18 | 14.7 | 1.15 | 98.7 G |
|  | 修正后 | 目录 | 5.7 | 1.17 | 14.7 | 1.15 | 98.9 G |
|  | main | 模型包 | 2.8 | 1.20 | 12.0 | 1.19 | 89.5 G |
|  | 修正后 | 模型包 | 2.7 | 1.19 | 11.7 | 1.18 | 89.4 G |

结论：

- **推理速度在各版本之间不变**：
  - ASR 的实时率都是 0.18（单线程 0.53–0.55），TTS 都是 1.17–1.20（单线程 2.78–2.86）；
  - 编码、解码与声码器各段的用时也相同；
  - 所有组合识别出的文字相同，写出的 WAV 逐字节相同。
- **模型包加载快 2.0–2.5 倍**：
  - ASR 6.0–6.5 s → 2.4–2.6 s，总用时约 8 s → 4.1–4.4 s，峰值内存 1.87 → 1.51 GB，周期数少约 30%；
  - TTS 5.7–5.9 s → 2.7–2.8 s，总用时约 14.8 s → 11.7–12.0 s。
- **从目录加载 ASR 的一处退步与修正**：
  - **现象**：51d05a9 起，峰值内存从 1.87 GB 增加到 1.98–2.00 GB，单线程周期数多约 3%。
  - **原因**：建立解码器时改为自己读嵌入表（`Embedding::Tensors`），读出的表又被 `extend` 复制进一个新的 `Vec`，约 600 MB 的词嵌入有两份同时占内存。
  - **修正**：第一张表直接用读出的存储，其余的表一次留够位置再接在后面。修正后 ASR 回到 1.87 GB，周期数回到 ce7e9fb 的水平，重新生成的 ASR 与 TTS 模型包与 HF 上的逐字节相同。
  - **对话也受益**：对话从 Qwen3-0.6B 的 HF 目录加载（`--model model/Qwen3-0.6B`）走同一个函数，修正后峰值内存 1.25 → 1.15 GB，总用时 5.5 → 5.1 s。
  - TTS 的嵌入表都很小，没有可测的差别。

## 统一接口的 WASM 与原生对拍

2026-12-06 在 i7-9750H（macOS 15.8.1）与 Radeon Pro 555X（MoltenVK 1.4.2）上，用 `tools/check_wasm.py models --gpu`（原 `check_wasm_models.py`，[统一运行接口](runtime.md)）对同一个模型包、同一个请求比较三个目标：WASM 模块（wasmtime 50.0.1）、原生 CPU 与原生 GPU（`nncoss run --device gpu`）。测量期间 `CPU_Speed_Limit` 为 100，都是 release 构建。

请求：
- **对话** Qwen3-0.6B Q4：`{"prompt": "The capital of France is", "max_tokens": 24}`，贪心。
- **语音合成** Qwen3-TTS-12Hz-0.6B-CustomVoice INT8：朗读“吻灵枢是跨平台的神经网络框架。”，贪心，58 帧（4.64 s）。
- **语音识别** Qwen3-ASR-0.6B INT8：输入是上面在原生 CPU 上合成的语音。

| 模型 | 比较的内容 | 结果 | 原生 CPU 加载／运行（s） | 原生 GPU 加载／运行（s） | WASM 加载／运行（s） | WASM 线性内存 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q4 | 生成的 token | 三者相同 | 1.0 / 0.4 | 1.9 / 0.7 | 1.0 / 32.2 | 389 MiB |
| Qwen3-TTS INT8 | 每句的码与波形 | 三者逐位相同（波形最大差 0） | 3.0 / 6.7 | 7.4 / 9.2 | 6.2 / 371.4 | 1365 MiB |
| Qwen3-ASR INT8 | 语言与文字 | 三者相同：Chinese“稳灵书是跨平台的神经网络框架。” | 3.3 / 1.7 | 6.9 / 2.8 | 4.8 / 103.0 | 1424 MiB |

表中原生的时间来自 `nncoss run --timing`，各运行一次，第一次运行包括创建 GPU 管线与上传编码器、声码器的权重。GPU 的加载包括把解码器上传到显存。表中是修正 GPU 的两处开销之后的结果（见下文）。同一个请求连续运行 3 次（`--repeat 3`）的时间：

| 模型 | CPU 加载 | CPU 运行 | GPU 加载 | GPU 运行 |
|---|---|---|---|---|
| Qwen3-0.6B Q4 | 0.84 | 0.38 / 0.31 / 0.31 | 1.71 | 0.74 / 0.63 / 0.63 |
| Qwen3-TTS INT8 | 2.65 | 6.12 / 6.13 / 6.15 | 6.90 | 9.11 / 8.34 / 8.40 |
| Qwen3-ASR INT8 | 2.46 | 0.97 / 0.96 / 1.00 | 8.39 | 2.85 / 1.25 / 1.27 |

单位为秒。两个设备合成的 f32 采样逐字节相同。

结论：

- **三个目标的结果相同**。在此之前，语音合成在 WASM 上生成 104 帧、在原生上生成 108 帧：WASM 上标准库的 exp 等与原生的实现不同，AVX2 矩阵乘用 FMA 而 WASM 先乘后加，最后一位的差别让逐步生成的码走上不同的路。改用与平台无关的数学函数（`nncoss_nn::math`）、矩阵乘不再用 FMA 之后逐位相同。代价是 CPU 上声码器每帧约 38 → 42 ms，语音识别的编码约 0.72 → 0.78 s。
- **WASM 比原生 CPU 慢约 60–110 倍**：本次（2026-12-06）测量时模块还是单线程标量代码（没有 WASM SIMD 与多线程），原生用 12 个线程与 AVX2（注：2026-12-12 起 `wasm32-unknown-unknown` 已默认启用 `+simd128` 与逐位一致的 WASM SIMD 内核，合成 `small` 基准 prefill 提速约 8.1 倍、decode 约 5.2 倍，真机大模型尚未重测）。
- **555X 上 GPU 比 6 核 CPU 慢**（对话约 1.9 倍，语音合成约 1.4 倍，语音识别约 1.3 倍）：
  - 查出两处实现上的开销并已修正：
    - 很短的 prompt 也走按 16 个 token 一块的批量 prefill；
    - 每次请求重新建立 GPU 会话。
  - 修正前对话 0.86–0.89 s、语音合成 9.46–10.26 s、语音识别 1.40–1.41 s。
  - 剩下的差距在内核的效率：每个 token 的 decode 只用到显存带宽的 10–21 GB/s（共 81 GB/s）；各种层的 f32 矩阵乘约 100 GFLOPS。
  - 这台机器的内存带宽约 38 GB/s，555X 约是它的 2 倍，所以即使内核读满带宽，decode 也最多快约 2 倍。
  - 分析与修正前后的对比见 [GPU](gpu.md#555x-上为什么比-cpu-慢)；有整数点积指令的显卡（RTX 4060）上同样的内核比 CPU 快得多（见 [GPU](gpu.md#已验证的范围)）。

## Windows 实机基线、视觉分解与轻量 LLM 100 tok/s 核验（2026-12-21）

原始 JSON 归档于 [bench/results/windows-x86_64/20261221-812ebed](../bench/results/windows-x86_64/20261221-812ebed/)（`env.json`、`vision.json`、`llm.json`、`ops.json`）。

### 硬件与同条件构建

- **设备**：13th Gen Intel Core i7-13700H（14 核 20 线程：6P+8E，AVX2+FMA+F16C），15.71 GB 内存；NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB，驱动 `610.78`，Vulkan 1.3）。
- **系统与编译**：Windows 11 (`10.0.26300`)，`rustc 1.97.1` + VS 2022 BuildTools (`vcvarsall x64`)；对比双方（基线 `7945754` 与新版本 `812ebed`）使用**完全相同的构建参数**（`CARGO_PROFILE_RELEASE_LTO=thin`、`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`）。
- **测量协议**：
  - 视觉：由 [tools/bench_vision.py](../tools/bench_vision.py) 统一采集，单列冷启动首帧，丢弃 `warmup=3` 帧，取 `iters=12` 稳态帧报告 P50 / P95 / FPS / 峰值显存；严格区分 **默认线程变化（8T→10T）**、**同线程优化（10T→10T、14T→14T）**、**峰值选优（Exact 最佳线程）** 与 **`--approximate` FMA 近似模式**。
  - LLM：由 `nncoss bench llm` 统一采集，`prompt_tokens=24,256,1024`，`gen=64`，`warmup=1`，`rounds=3`，记录 TTFT / prefill / decode P50 与贪心输出 64 位 FNV-1a 哈希。

### 视觉推理同条件前后对比（P50 ms，冷态首帧单列）

| 模型 / 图像（目标数） | 基线默认 8T Exact | 新版默认 10T Exact | 默认变化倍率 | 同线程 10T（旧→新） | 同线程 14T（旧→新） | 峰值 Exact（旧→新） | 新版 CPU Approx（10T / 峰值） | RTX 4060 Exact（冷 / 热 P50 / P95 / FPS） | RTX 4060 Approx 热 P50（FPS） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v10-cnn448` / 14 颗 | 101.41 | 29.97 | 3.38× | 109.09→30.49（**3.58×**） | 108.20→27.39（**3.95×**） | 101.41→27.39（**3.70×**） | 24.21 / 22.96（1.26×） | 117.0 / **19.71** / 20.76（50.7 FPS） | 17.21（58.1 FPS） |
| `v10-cnn448` / 29 颗 | 173.47 | 37.95 | 4.57× | 182.80→37.92（**4.82×**） | 174.98→33.78（**5.18×**） | 173.47→33.78（**5.13×**） | 29.97 / 27.55（1.27×） | 124.1 / **31.14** / 35.17（32.1 FPS） | 29.90（33.5 FPS） |
| `v10-dinocrop-jepa` / 14 颗 | 267.23 | 155.72 | 1.72× | 256.80→164.76（**1.56×**） | 244.28→145.64（**1.68×**） | 239.42→145.64（**1.64×**） | 130.34 / 121.98（1.26×） | 191.0 / **40.38** / 42.47（24.8 FPS） | 38.35（26.1 FPS） |
| `v10-dinocrop-jepa` / 29 颗 | 596.43 | 367.19 | 1.62× | 549.73→353.10（**1.56×**） | 443.27→321.65（**1.38×**） | 439.25→289.89（**1.52×**） | 255.94 / 230.70（1.38×） | 164.3 / **69.44** / 79.14（14.4 FPS） | 66.72（15.0 FPS） |
| `v10b-dinocrop-jepa` / 12 颗 | 238.11 | 130.16 | 1.83× | 220.86→129.31（**1.71×**） | 214.76→139.12（**1.54×**） | 213.05→129.31（**1.65×**） | 111.16 / 111.16（1.16×） | 146.6 / **33.47** / 35.63（29.9 FPS） | 33.00（30.3 FPS） |
| `v10b-dinocrop-jepa` / 27 颗 | 576.46 | 299.89 | 1.92× | 489.18→312.64（**1.56×**） | 420.19→289.89（**1.45×**） | 420.19→274.05（**1.53×**） | 236.30 / 220.52（1.32×） | 184.8 / **65.12** / 79.07（15.4 FPS） | 62.34（16.0 FPS） |
| `real-v7` / 12 颗 | 88.97 | 26.58 | 3.35× | 97.02→25.80（**3.76×**） | 105.58→25.93（**4.07×**） | 88.97→25.80（**3.45×**） | 22.12 / 21.36（1.17×） | 82.2 / **16.47** / 17.40（60.7 FPS） | 14.99（66.7 FPS） |
| `real-v7` / 27 颗 | 167.31 | 33.95 | 4.93× | 163.92→32.99（**4.97×**） | 174.21→32.26（**5.40×**） | 163.92→31.20（**5.25×**） | 27.76 / 26.38（1.19×） | 118.7 / **28.59** / 30.03（35.0 FPS） | 27.05（37.0 FPS） |

说明：RTX 4060 Exact 冷态首帧包含 80+ MB 权重上传与 Vulkan SPIR-V 管线编译（82–191 ms）；热态稳态下 RTX 4060 Exact 已全面领先 CPU Exact（`v10-dinocrop-jepa` 达 **4.08×–5.08×**，`v10-cnn448` 达 **1.22×–1.55×**），且与 CPU 严格 0-ULP 逐位一致。

### 93 张真实板栗照片全量原始浮点位对拍（CPU Exact ↔ RTX 4060 Exact）

使用 `nncoss vision verify --model <模型> --gpu --parity-dir tmp\chestnut_v4_clean\yolo_val\images --expect-min 900`（逐张非空断言、拒绝长度截断与非有限值、直接比较原始 `f32::to_bits()`）：

| 模型 | 验证图像（非空） | 总检测板栗数 | 原始 `f32` 位核对字段数 | 位不一致数 | FTZ 次正规数 | CPU(10T) P50 | RTX 4060 P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chestnut-vision-v10-dinocrop-jepa.nncoss` | 93（87） | 1278 | 316,944 | **0** | **0** | 66.46 ms | **30.44 ms** |
| `chestnut-vision-v10-cnn448.nncoss` | 93（87） | 1278 | 153,360 | **0** | **0** | 29.82 ms | **9.88 ms** |
| `chestnut-vision-v9-rfdetr-jepa.nncoss` | 93（93） | 1826 | 452,848 | **0** | **0** | 253.20 ms | **112.38 ms** |

### Windows 轻量 LLM 100 tokens/s 目标核验（Exact 精确模式，batch=1，gen=64）

| 模型（量化） | 设备 / 线程 | 上下文 24（TTFT / prefill / decode） | 上下文 256（TTFT / prefill / decode） | 上下文 1024（TTFT / prefill / decode） | 峰值 RSS | CPU↔GPU 贪心哈希一致 |
|---|---|---:|---:|---:|---:|---|
| `MNN-Pocket-0.3B` (Q4) | CPU 1T | 142.2 ms / 168.8 / 75.4 tok/s | 1603.9 ms / 159.6 / 70.3 tok/s | 7245.3 ms / 141.3 / 61.3 tok/s | 184.8 MB | 3/3 一致 |
| `MNN-Pocket-0.3B` (Q4) | CPU 6T | 32.0 ms / 750.5 / **254.7 tok/s** | 327.6 ms / 781.4 / **247.0 tok/s** | 2806.2 ms / 364.9 / **153.5 tok/s** | 184.4 MB | 3/3 一致 |
| `MNN-Pocket-0.3B` (Q4) | CPU 14T | 26.8 ms / 896.7 / **266.3 tok/s** | 292.1 ms / 876.5 / **223.9 tok/s** | 1877.9 ms / 545.3 / **197.2 tok/s** | 185.8 MB | 3/3 一致 |
| `MNN-Pocket-0.3B` (Q4) | RTX 4060 | 6.3 ms / 3831.3 / **481.9 tok/s** | 38.8 ms / 6596.1 / **388.8 tok/s** | 193.8 ms / 5284.4 / **390.4 tok/s** | 387.5 MB | **3/3 逐位一致** |
| `Qwen3-0.6B` (Q4) | CPU 1T | 241.8 ms / 99.3 / 35.6 tok/s | 2756.4 ms / 92.9 / 33.4 tok/s | 12186.7 ms / 84.0 / 26.1 tok/s | 441.8 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q4) | CPU 6T | 57.7 ms / 416.0 / **130.1 tok/s** | 898.9 ms / 284.8 / 92.3 tok/s | 4311.5 ms / 237.5 / 72.0 tok/s | 442.1 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q4) | CPU 14T | 48.3 ms / 496.5 / **145.8 tok/s** | 559.1 ms / 457.8 / **117.5 tok/s** | 2566.5 ms / 399.0 / 93.9 tok/s | 443.0 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q4) | RTX 4060 | 10.6 ms / 2274.9 / **320.7 tok/s** | 67.2 ms / 3808.9 / **296.4 tok/s** | 349.9 ms / 2926.9 / **259.6 tok/s** | 631.3 MB | **3/3 逐位一致** |
| `Qwen3-1.7B` (Q4) | CPU 1T | 819.8 ms / 29.3 / 11.4 tok/s | 8386.0 ms / 30.5 / 11.0 tok/s | 34891.1 ms / 29.3 / 10.0 tok/s | 1010.9 MB | 3/3 一致 |
| `Qwen3-1.7B` (Q4) | CPU 6T | 247.3 ms / 97.0 / 32.5 tok/s | 2777.0 ms / 92.2 / 31.7 tok/s | 11315.0 ms / 90.5 / 28.3 tok/s | 1013.7 MB | 3/3 一致 |
| `Qwen3-1.7B` (Q4) | CPU 14T | 150.7 ms / 159.2 / 50.6 tok/s | 1546.9 ms / 165.5 / 48.5 tok/s | 7606.3 ms / 134.6 / 43.7 tok/s | 1012.0 MB | 3/3 一致 |
| `Qwen3-1.7B` (Q4) | RTX 4060 | 24.8 ms / 968.7 / **182.8 tok/s** | 182.9 ms / 1399.7 / **165.4 tok/s** | 811.9 ms / 1261.3 / **153.3 tok/s** | 1529.8 MB | **3/3 逐位一致** |
| `Qwen3-0.6B` (Q8_0) | CPU 1T | 151.1 ms / 158.9 / 35.0 tok/s | 1744.7 ms / 146.7 / 34.5 tok/s | 8403.8 ms / 121.8 / 27.0 tok/s | 778.4 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q8_0) | CPU 6T | 41.7 ms / 576.2 / 71.6 tok/s | 587.8 ms / 435.5 / 61.0 tok/s | 2872.5 ms / 356.5 / 53.9 tok/s | 779.3 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q8_0) | CPU 14T | 36.0 ms / 666.0 / 82.6 tok/s | 362.5 ms / 706.1 / 75.3 tok/s | 1843.3 ms / 555.5 / 65.0 tok/s | 778.9 MB | 3/3 一致 |
| `Qwen3-0.6B` (Q8_0) | RTX 4060 | 10.0 ms / 2405.4 / **227.4 tok/s** | 40.6 ms / 6309.7 / **237.1 tok/s** | 243.4 ms / 4206.6 / **205.4 tok/s** | 1501.6 MB | **3/3 逐位一致** |

结论：在 Windows i7-13700H 上，**轻量 LLM 100 tokens/s 目标在纯 CPU 多核与 RTX 4060 Vulkan GPU 上均已实测达成**（`MNN-Pocket-0.3B Q4` CPU 6T/14T 全上下文 153–266 tok/s、GPU 389–482 tok/s；`Qwen3-0.6B Q4` CPU 14T 在 p=24/256 达 145.8 / 117.5 tok/s、GPU 全上下文 260–321 tok/s；`Qwen3-0.6B Q8_0` GPU 205–237 tok/s；`Qwen3-1.7B Q4` GPU 全上下文 153–183 tok/s），且 CPU 1T/6T/14T 与 RTX 4060 Vulkan 在全部 12 组 `(模型 × 上下文)` 上的 64-token 贪心输出哈希 **100% 逐位一致**。单核 CPU、`Qwen3-0.6B Q8_0` CPU 多核与 `Qwen3-1.7B` CPU 多核尚未达 100 tok/s（诚实列明）。RTX 4060 0-ULP GPU 优化进展归档于 [bench/results/windows-x86_64/20261221-3508e44](../bench/results/windows-x86_64/20261221-3508e44/)，详见 [GPU](gpu.md#rtx-4060-exact-0-ulp-优化前后对比2026-12-21812ebed--3508e44)。

## Windows 四框架同机横评（i7-13700H + RTX 4060，2026-12-21）

> **归档口径与版本说明**：首批 25 组原始数据保留于 [bench/results/windows-x86_64/20261221-3508e44-compare](../bench/results/windows-x86_64/20261221-3508e44-compare/)（对应插件化前提交 `3508e44`，由补丁前 `bench_compare.py` schema v1 采集：每组交替 3 轮、`warmup=1`）。按原表汇总，**25 组中仅 9 组双吞吐均高于最快可比对手，RTX 4060 Vulkan 全部 6 组均落后于 `llama.cpp` Vulkan**（其中 `Qwen3-0.6B Q8_0 p=1024` 仅 **0.224× / 0.810×**）。原 schema v1 存在三处口径偏差，现已在 `crates/nncoss-cli/src/bench.rs` 与 `tools/bench_compare.py`（schema v2）中修正并保留原数据备查：① 旧 `nncoss bench llm --gen 64` 实际解码 63 步而 `llama-bench`/`benchllm` 测 64 步，新口径统一对齐为 `decode_tokens = gen - 1` 且强制核验步数与深度；② 旧 `prefill` 计时包含首 token 选出，新口径将 `prefill` 截到 `session.prefill` 返回、TTFT 截到首 token 选出；③ 旧表把未实测的 `llama.cpp`/`ncnn_llm` TTFT 按 `p / prefill_tps` 推算，新口径未测一律留空（`未实测`）。以下原表先按 `3508e44` 原始归档诚实记录，后续优化与修正口径复测单列于新归档。

### 参评框架与实机版本元数据（`3508e44` 归档）

| 框架 | 实际仓库 | 实测分支/标签/提交 | 构建参数与后端 |
|---|---|---|---|
| `nncoss` | [732857315/nncoss](https://github.com/732857315/nncoss) | `3508e44`（插件化前基线） | `cargo build --release`（`LTO=thin`, `CGU=16`, AVX2, Vulkan 0-ULP Exact / Approx 单列） |
| `llama.cpp` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `b13550` (`60623daf32`) | 官方 Win x64 Release（CPU AVX2 + `-dev Vulkan1` RTX 4060；默认与 `-fa 1` 均测） |
| `ncnn-MoE-Runtime` | [crafcat7/ncnn-MoE-Runtime](https://github.com/crafcat7/ncnn-MoE-Runtime) | `main` (`00991959a2`) | MSVC 19.44 Ninja Release（CPU + Vulkan CooperativeMatrix `--device 2` RTX 4060） |
| `ncnn_llm` | [futz12/ncnn_llm](https://github.com/futz12/ncnn_llm) | `main` (`0538ae8b9e`) | MSVC 19.44 Ninja Release（`-DNCNN_VULKAN=OFF`，CPU AVX2+OpenMP） |
| `ncnn` | [Tencent/ncnn](https://github.com/Tencent/ncnn) | `master` (`ca64aee9`) | MSVC 19.44 Ninja Release（CPU AVX2+OpenMP，`ncnn_opbench_v4` 与默认 `benchncnn`） |

### LLM 25 组同权重可比任务倍率汇总（`3508e44` 原归档，Exact P50 tokens/s；仅 9/25 组双吞吐较高，Vulkan 6/6 均落后）

| 模型（同权重） | 设备 / 线程 | 上下文 | `nncoss` Prefill | 最快对手 Prefill | Prefill 倍率 | `nncoss` Decode | 最快对手 Decode | Decode 倍率 | 判定 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `MNN-Pocket-0.3B Q8_0` | CPU 1T | p=24 g=64 | 286.1 | 155.9 (`llama.cpp`) | **1.835×** | 71.7 | 17.7 (`ncnn-MoE`) | **4.041×** | 双吞吐较高 |
| `MNN-Pocket-0.3B Q8_0` | CPU 1T | p=256 g=64 | 133.9 | 3323.2 (`llama.cpp`) | **0.040×** | 13.6 | 11.7 (`llama.cpp`) | **1.167×** | Prefill 落后 |
| `MNN-Pocket-0.3B Q8_0` | CPU 6T | p=24 g=64 | 1178.2 | 414.1 (`llama.cpp`) | **2.845×** | 167.9 | 153.7 (`llama.cpp`) | **1.092×** | 双吞吐较高 |
| `MNN-Pocket-0.3B Q8_0` | CPU 6T | p=256 g=64 | 1108.7 | 3760.6 (`llama.cpp`) | **0.295×** | 151.0 | 131.8 (`llama.cpp`) | **1.146×** | Prefill 落后 |
| `MNN-Pocket-0.3B Q8_0` | CPU 14T | p=24 g=64 | 1308.2 | 424.0 (`llama.cpp`) | **3.085×** | 158.0 | 126.8 (`llama.cpp`) | **1.246×** | 双吞吐较高 |
| `MNN-Pocket-0.3B Q8_0` | CPU 14T | p=256 g=64 | 1336.1 | 3606.3 (`llama.cpp`) | **0.371×** | 150.4 | 122.2 (`llama.cpp`) | **1.231×** | Prefill 落后 |
| `MNN-Pocket-0.3B Q8_0` | CPU 14T | p=1024 g=64 | 186.6 | 6201.1 (`llama.cpp`) | **0.030×** | 8.3 | 108.1 (`llama.cpp`) | **0.077×** | 落后（长上下文瓶颈） |
| `MNN-Pocket-0.3B Q8_0` | RTX 4060 | p=24 g=64 | 3335.7 | 6838.4 (`llama.cpp fa1`) | **0.488×** | 418.5 | 468.5 (`llama.cpp`) | **0.893×** | 落后（高于 `ncnn-MoE` 1.25×） |
| `MNN-Pocket-0.3B Q8_0` | RTX 4060 | p=256 g=64 | 11627.0 | 23996.8 (`llama.cpp`) | **0.485×** | 377.5 | 466.8 (`llama.cpp fa1`) | **0.809×** | 落后（高于 `ncnn-MoE` 1.11×） |
| `MNN-Pocket-0.3B Q8_0` | RTX 4060 | p=1024 g=64 | 7885.9 | 29922.6 (`llama.cpp`) | **0.264×** | 360.8 | 445.8 (`llama.cpp`) | **0.809×** | 落后（高于 `ncnn-MoE` 1.24×） |
| `Qwen3-0.6B Q8_0` | CPU 1T | p=24 g=64 | 153.9 | 88.7 (`llama.cpp`) | **1.735×** | 8.6 | 6.3 (`llama.cpp`) | **1.375×** | 双吞吐较高 |
| `Qwen3-0.6B Q8_0` | CPU 1T | p=256 g=64 | 20.4 | 1813.3 (`llama.cpp`) | **0.011×** | 7.0 | 6.2 (`llama.cpp`) | **1.128×** | Prefill 落后 |
| `Qwen3-0.6B Q8_0` | CPU 6T | p=24 g=64 | 633.9 | 261.2 (`llama.cpp`) | **2.427×** | 81.6 | 70.0 (`llama.cpp`) | **1.166×** | 双吞吐较高 |
| `Qwen3-0.6B Q8_0` | CPU 6T | p=256 g=64 | 692.4 | 2460.6 (`llama.cpp`) | **0.281×** | 42.7 | 62.9 (`llama.cpp`) | **0.679×** | 落后 |
| `Qwen3-0.6B Q8_0` | CPU 14T | p=24 g=64 | 705.1 | 237.2 (`ncnn-MoE`) | **2.973×** | 87.4 | 66.0 (`llama.cpp`) | **1.324×** | 双吞吐较高 |
| `Qwen3-0.6B Q8_0` | CPU 14T | p=256 g=64 | 808.4 | 2266.2 (`llama.cpp`) | **0.357×** | 54.3 | 61.0 (`llama.cpp`) | **0.890×** | 落后 |
| `Qwen3-0.6B Q8_0` | CPU 14T | p=1024 g=64 | 476.6 | 3537.8 (`llama.cpp`) | **0.135×** | 62.4 | 49.0 (`llama.cpp`) | **1.273×** | Prefill 落后 / Decode 较高 |
| `Qwen3-0.6B Q8_0` | RTX 4060 | p=24 g=64 | 2278.4 | 4858.3 (`llama.cpp fa1`) | **0.469×** | 217.6 | 292.6 (`llama.cpp fa1`) | **0.744×** | 落后（高于 `ncnn-MoE` 1.03×） |
| `Qwen3-0.6B Q8_0` | RTX 4060 | p=256 g=64 | 6269.3 | 17689.6 (`llama.cpp fa1`) | **0.354×** | 214.7 | 284.8 (`llama.cpp`) | **0.754×** | 落后（高于 `ncnn-MoE` 1.02×） |
| `Qwen3-0.6B Q8_0` | RTX 4060 | p=1024 g=64 | 4187.8 | 18711.8 (`llama.cpp`) | **0.224×** | 210.2 | 259.6 (`llama.cpp`) | **0.810×** | 落后（高于 `ncnn-MoE` 1.11×） |
| `Qwen3-0.6B ncnn-INT8` | CPU 1T | p=256 g=64 | 131.0 | 188.1 (`ncnn_llm`) | **0.696×** | 21.0 | 15.1 (`ncnn_llm`) | **1.391×** | Prefill 落后 / Decode 较高 |
| `Qwen3-0.6B ncnn-INT8` | CPU 6T | p=256 g=64 | 635.4 | 534.8 (`ncnn_llm`) | **1.188×** | 53.6 | 29.7 (`ncnn_llm`) | **1.805×** | 双吞吐较高 |
| `Qwen3-0.6B ncnn-INT8` | CPU 14T | p=24 g=64 | 704.3 | 419.9 (`ncnn_llm`) | **1.677×** | 71.4 | 15.6 (`ncnn_llm`) | **4.577×** | 双吞吐较高 |
| `Qwen3-0.6B ncnn-INT8` | CPU 14T | p=256 g=64 | 796.2 | 679.8 (`ncnn_llm`) | **1.171×** | 65.3 | 15.3 (`ncnn_llm`) | **4.268×** | 双吞吐较高 |
| `Qwen3-0.6B ncnn-INT8` | CPU 14T | p=1024 g=64 | 513.4 | 552.8 (`ncnn_llm`) | **0.929×** | 49.7 | 14.6 (`ncnn_llm`) | **3.404×** | Prefill 略慢 / Decode 较高 |

- **贪心输出质量核验（`quality_check.json`）**：在 `Qwen3-0.6B Q8_0` 上，`nncoss` CPU Exact 与 RTX 4060 GPU Exact 生成的 24 个 token ID 逐一相同（`" Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The"`）；`llama.cpp` 默认带聊天模板输出 `<think>...France's capital`，语义一致。
- **近似模式单列**：RTX 4060 `--approximate` 将 `MNN-Pocket-0.3B Q8_0` decode 推升至 `437.9 tok/s`（p=24）/ `385.7 tok/s`（p=1024），`Qwen3-0.6B Q8_0` 推升至 `222.3 / 216.8 tok/s`，完整原始数据见 `compare.md`。

### 算子微基准对照：`nncoss bench ops` vs `ncnn`（i7-13700H 10T AVX2，P50 ms）

| 算子 | 形状 | `ncnn` (AVX2+OMP) | `nncoss` CPU 10T Exact（倍率） | `nncoss` CPU 10T Approx（倍率） | `nncoss` RTX 4060 Exact |
|---|---|---:|---:|---:|---:|
| `linear_f32` | `1x1024x1024` | 0.028 | 0.032（0.88×） | **0.026（1.09×）** | 0.143 |
| `linear_f32` | `1x1024x4096` | 0.089 | **0.066（1.35×）** | **0.062（1.45×）** | 0.252 |
| `linear_f32` | `105x384x384` | 0.078 | 0.206（0.38×） | 0.190（0.41×） | 0.153 |
| `linear_f32` | `256x1024x1024` | 1.849 | **1.539（1.20×）** | **1.250（1.48×）** | **0.685** |
| `linear_f32` | `512x1024x1024` | 2.110 | 2.997（0.70×） | 2.227（0.95×） | **1.062** |
| `conv2d` | `3x3_s2_224x224_32to64` | 3.164 | **2.107（1.50×）** | **1.689（1.87×）** | **1.141** |
| `conv2d` | `3x3_s1_56x56_64to64` | 0.330 | 1.008（0.33×） | 0.896（0.37×） | **0.307** |
| `conv2d` | `1x1_s1_56x56_128to128` | 0.569 | 0.683（0.83×） | 0.767（0.74×） | 0.583 |
| `conv2d` | `dw3x3_56x56_64to64` | 0.068 | 0.501（0.14×） | 0.564（0.12×） | 0.186 |
| `layer_norm` | `105x384` | 0.044 | **0.017（2.63×）** | **0.017（2.61×）** | 0.077 |
| `layer_norm` | `256x1024` | 0.321 | 0.560（0.57×） | 0.626（0.51×） | 0.457 |
| `layer_norm` | `1024x1024` | 1.016 | 1.798（0.56×） | 1.694（0.60×） | 1.387 |

- **`ncnn` 默认 `benchncnn` 独立参考**（`benchncnn.json`，`i7-13700H` `10T / 14T`，`loop=8`，不混入同模型主表）：`squeezenet` 2.55 / 3.35 ms、`mobilenet_v2` 3.10 / 3.87 ms、`resnet18` 6.21 / 7.23 ms、`resnet50` 21.57 / 19.28 ms、`yolov4-tiny` 20.22 / 19.63 ms、`nanodet_m` 7.81 / 8.46 ms、`vision_transformer` 82.91 / 71.19 ms。

### Windows Schema v2 修正口径复测与 RTX 4060 0-ULP 长上下文 GPU 优化对照（2026-12-21）

完整原始数据归档于 [bench/results/windows-x86_64/20261221-v2-gpu-opt](../bench/results/windows-x86_64/20261221-v2-gpu-opt/)（`compare_v2.json`、`compare_v2.md`，基于 `c1cd302` 吸收 `nn-bench.patch` / `nn-compare.patch` / `nn-ab.patch` 并在本地工作区叠加 0-ULP 长上下文 GPU 优化 v3）。

#### 1. 0-ULP 长上下文 Vulkan GPU 优化改动与 RTX 4060 分阶段实测（`llm.exe --profile --compare`）

- **核心优化（全部保持 0-ULP CPU↔GPU 逐位一致，RTX 4060 14/14 合成测试 + `Qwen3-0.6B Q8_0 p=256/1024 + 64 步 decode` 零位差、最大相对误差 `0.00e0`）**：
  1. `Gpu::zeroed_many` / `Gpu::upload_many`：将 `Prefill::new()` + `Prefill::record()` 中约 128 次串行 WDDM `vkQueueSubmit + vkWaitForFences` 合并为 2 次批量提交（`Scratch::new()` 同步批量化）；
  2. `attention_prefill`（f16 KV 打包 `QT=4 × KT=32` 共享内存 + 步长 129/65 消 bank 冲突 + 因果空段跳过，SMEM 仅 14.8 KB）与 `attention_prefill_f32`（`QT=8 × KT=16`）；
  3. `gemm64_dot32` / `gemm64_add_dot32` / `gemm32_dot32` / `gemm32_add_dot32`（128 线程 **4×4 寄存器分块** `64 行 × 32 token`，仅 2.2 KB SMEM、4× 更少 SMEM 读取、128 位 `U32x4Buffer` 激活读取）。
- **`Qwen3-0.6B Q8_0 p=1024` RTX 4060 Batch 1（256 token）分阶段耗时（优化前 → v3 优化后）**：
  - `RMSNorm + Q/K/V`：`7.017 → 6.026 ms`（**-14.1%**）
  - `注意力`：`9.424 → 6.040 ms`（**-35.9%**；Q4 `9.477 → 5.979 ms`，**-36.9%**）
  - `合并 + o_proj`：`5.234 → 4.871 ms`（**-6.9%**）
  - `RMSNorm + gate/up + SwiGLU`：`9.896 → 8.357 ms`（**-15.6%**）
  - `down_proj`：`8.662 → 8.189 ms`（**-5.5%**）
  - Batch 1 合计：`41.925 → 35.185 ms`（**-16.1%**）；`llm.exe` 冷会话端到端 `p=256` `3027.8 → 5686.7 tok/s`（**+87.8%**），`p=1024` `3555.4 → 4917.1 tok/s`（**+38.3%**），decode `211.2 → 213.4 tok/s`。

#### 2. RTX 4060 Vulkan 6 组任务优化前后与 `llama.cpp` 对照（Schema v2 对齐 `decode=63`，未测 TTFT 留空）

> 注：修正后 `nncoss bench llm` 每轮独立创建新会话（故 `p=24` 包含单次批量建图约 5–6 ms，较旧版复用会话显得偏低，但更反映真实单次首提示延迟）；`ncnn-MoE-Runtime` (`00991959a2`) 的 `done.timing` 未输出 `prompt_tokens`/`decode_tokens` 字段，按 schema v2 严格核验规则被标记失败、不凭空造倍率。下表列 `nncoss`（Exact / Approx）与严格对齐 `-d 0,p -n 63` 的 `llama.cpp b13550 -dev Vulkan1` 实测值。

| 模型（RTX 4060 Vulkan） | 上下文（`decode=63`） | `3508e44` Prefill / Decode | v3 优化后 `nncoss` Exact（Prefill / Decode / TTFT / VRAM） | v3 Approx（Prefill / Decode） | `llama.cpp` Vulkan（Prefill / Decode / TTFT） | v3 相对 `llama.cpp`（Prefill / Decode） |
|---|---|---:|---:|---:|---:|---:|
| `MNN-Pocket-0.3B Q8_0` | `p=24` | 3335.7 / 418.5 | 2162.2 / 412.9 / 11.2 ms / 1069 MB | 2248.6 / 415.9 | 6244.1 / 465.1 / 未实测 | 0.346× / 0.888× |
| `MNN-Pocket-0.3B Q8_0` | `p=256` | 11627.0 / 377.5 | 11407.3 / **383.8** / 22.8 ms / 1073 MB | 11881.5 / 388.7 | 22708.3 / 461.1 / 未实测 | 0.502× / 0.832× |
| `MNN-Pocket-0.3B Q8_0` | `p=1024` | 7885.9 / 360.8 | **8850.6**（+12.2%） / **380.5**（+5.5%） / 115.8 ms / 1087 MB | 9400.5 / 385.4 | 28727.3 / 448.9 / 未实测 | 0.308× / 0.848× |
| `Qwen3-0.6B Q8_0` | `p=24` | 2278.4 / 217.6 | 1478.5 / **227.9** / 16.3 ms / 1616 MB | 1615.7 / 244.3 | 4961.4 / 268.9 / 未实测 | 0.298× / 0.848× |
| `Qwen3-0.6B Q8_0` | `p=256` | 6269.3 / 214.7 | **7236.7**（+15.4%） / **232.3**（+8.2%） / 35.6 ms / 1646 MB | 7352.6 / 211.4 | 17699.2 / 290.4 / 未实测 | 0.409× / 0.800× |
| `Qwen3-0.6B Q8_0` | `p=1024` | 4187.8 / 210.2 | **5211.8**（**+24.5%**） / **223.3**（**+6.2%**） / 196.6 ms / 1737 MB | 5419.6 / 224.7 | 18598.6 / 259.1 / 未实测 | **0.280× / 0.862×** |

#### 3. 同步 CPU 复测要点（Schema v2 对齐 `decode=63`，空闲整机）

- **vs `ncnn_llm`（`Qwen3-0.6B ncnn INT8 p=256 tg63`）**：`t=6` `717.8 / 56.2` vs `378.5 / 28.8`（**1.90× / 1.95×**，双吞吐较高）；`t=14` `846.8 / 67.8` vs `648.7 / 15.3`（**1.30× / 4.43×**，双吞吐较高）；`t=1` `155.9 / 23.5` vs `258.7 / 21.6`（0.60× / 1.09×）。
- **vs `llama.cpp` CPU（`Qwen3-0.6B Q8_0` & `MNN-Pocket-0.3B Q8_0`）**：`nncoss` Exact Decode 在全部测试线程与上下文均高于 `llama.cpp`（`Qwen3-0.6B` `t=1/6/14` 达 **1.13×–1.63×**，`MNN-0.3B t=14 p=1024` 达 `133.3 vs 97.6` = **1.37×**），`p=24` 双吞吐领先（**1.79×–3.90×** prefill）；但 CPU `p=256/1024` 长提示 prefill（`0.07×–0.34×`）仍明显落后于 `llama.cpp` 的分块 AVX2 GEMM。
- **诚实未领先项说明**：RTX 4060 Vulkan 6 组虽在 `Qwen3-0.6B p=1024` 将相对倍率从 `0.224× / 0.810×` 提升至 **`0.280× / 0.862×`**，仍全面落后于 `llama.cpp` Vulkan（原因：`nncoss` 0-ULP 路径受限于 RTX 4060 标量 `IDP4A` ~14.5 TOPS 硬件上限与 `NoContraction` 严格顺序注意力，而 `llama.cpp` Vulkan 使用 `VK_KHR_cooperative_matrix` Tensor Core 100+ TOPS 与 FlashAttention 融合核）。

### 未领先项根因剖析与下一步优化路线（诚实记录）

1. **CPU 长提示 Prefill（`p=256 / 1024`）落后 `llama.cpp`（`0.03×–0.37×`）**：`nncoss-llm` 对 `Q8_0` 长 prefill 尚未使用实时输入量化 + AVX2 `i8×i8`（`_mm256_maddubs_epi16` / VNNI）分块微核，且 14T 跨大小核在长上下文时出现 E-core 拖尾与高波动。下一步引入统一分块 `Q8_0×Q8_0` AVX2 GEMM 微核与 P-core 优先调度。
2. **RTX 4060 Vulkan Prefill（`0.22×–0.49×`）与 Decode（`0.74×–0.89×`）落后 `llama.cpp` Vulkan**：`nncoss` 当前 0-ULP SPIR-V 尚未使用 `VK_KHR_cooperative_matrix`（Tensor Core）与分块 FlashAttention，也未启用 subgroup 归约版 `Q8_0` matvec。下一步在保留 0-ULP Exact 路径的同时，为 Vulkan 增加共享内存分块 Q8/Q4 GEMM、FlashAttention 与可选 CooperativeMatrix（Approximate 模式）加速。
3. **CPU 3×3 Depthwise Conv（`0.14×`）与 3×3 s1 Conv（`0.33×`）落后 `ncnn`**：`nncoss-nn` 需补充 AVX2 专用 3×3 深度卷积滑窗核与小步长 3×3 Winograd `F(4,3)`（Approximate 模式）及小 M 零重排 GEMM 路径。
4. **未验证 / 缺设备项（不计为领先）**：Linux 原生机、Android ARM64、iOS ARM64、WASM 真实大模型新版对拍与视觉端到端跨框架同权重对照（缺少与板栗模型结构逐层一致的第三方 ncnn 权重），均诚实标为未测。

## macOS 算子微基准归档（i7-9750H + MoltenVK 555X，2026-12-21）

原始 120 条算子数据归档于 [bench/results/macos-x86_64/20261221-fb803d0](../bench/results/macos-x86_64/20261221-fb803d0/)（`env.json`、`ops.json`，提交 `fb803d0`，Intel Core i7-9750H 6C/12T + AMD Radeon Pro 555X MoltenVK）。因本机 `model/` 大模型副本已按先前清理要求移除，此处仅归档通用算子实测基线，真实 LLM 与视觉重测标为待补权重：

| 算子 | 形状 | CPU 6T Exact (ms) | CPU 6T Approx (ms) | MoltenVK 555X Exact (ms) | MoltenVK 555X Approx (ms) |
|---|---|---:|---:|---:|---:|
| `linear_f32` | `1x1024x4096` | 0.298 | 0.279 | 3.443 | 3.804 |
| `linear_f32` | `256x1024x1024` | 2.697 | 1.751 | 6.415 | 4.940 |
| `linear_f32` | `512x1024x1024` | 4.961 | 3.021 | 12.196 | 8.808 |
| `conv2d` | `3x3_s2_224x224_32to64` | 3.232 | 2.786 | 7.552 | 4.385 |
| `conv2d` | `3x3_s1_56x56_64to64` | 1.160 | 0.913 | 4.188 | 2.049 |
| `conv2d` | `dw3x3_56x56_64to64` | 0.223 | 0.214 | 1.473 | 0.713 |
| `layer_norm` | `1024x1024` | 1.160 | 1.223 | 13.535 | 4.761 |
| `rms_norm` | `1024x1024` | 1.309 | 1.375 | 7.628 | 3.564 |
