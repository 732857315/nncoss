# 与其他推理框架的速度对比

在同一台机器上、用同一份权重，比较 nncoss 与 llama.cpp、ncnn_llm、ncnn-MoE-Runtime 的 prefill 与 decode 速度。结果只代表这台机器和这几个模型，不构成性能承诺。方法与历次结果的来龙去脉见[决策记录](decisions.md)，模型来源与校验值见[模型说明](models.md)。每次运行的结果与各框架基准程序的原始输出发布在 Hugging Face 数据集 [w732857315/nncoss](https://huggingface.co/datasets/w732857315/nncoss)。编译器、链接器与代码位置的影响见[编译器与工具链](#编译器与工具链)一节。

## 环境

- **CPU**：Intel Core i7-9750H，6 核 12 线程，支持 AVX2、FMA、F16C，不支持 AVX-512 与 VNNI。
- **内存**：16 GB。
- **系统与编译器**：macOS 15（Darwin 24.6），Apple Clang 17。
- **OpenMP**：本地 libomp，供需要它的框架使用。
- **机器负载**：机器同时运行着其他程序，测量期间负载在 1.8–7.0 之间。
- **测量时间**：2026-11-28。

## 方法

- **同一份权重**：每组对比里各框架运行的权重逐位相同。nncoss 用的三个模型已发布到 Hugging Face，现在是模型包（`.nncoss`），其中的解码器与测量时的 `.nncossllm` 文件逐字节相同，下载命令见[模型说明](models.md#已发布模型与数据集)。Qwen3-0.6B 的 Q8_0 GGUF 已从 Hugging Face 移除，生成命令与 SHA-256 见[模型说明](models.md#q8_0-模型与-llamacppncnn-moe-runtime-同一份权重对比用)。
  - **Q8_0 组**：llama.cpp 与 ncnn-MoE-Runtime 直接读 GGUF，nncoss 读由 `tools/gguf_to_nncoss.py` 原样转换的文件。
  - **INT8 组**：ncnn_llm 读 ncnn 模型库的 `qwen3_0.6b_int8`，nncoss 读由 `tools/ncnn_int8_to_nncoss.py` 原样转换的文件。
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
  - ncnn_llm 加上 #61 后 LM Head 改读 bf16，每个 token 少读 311 MB，decode 反超 nncoss 约 10%。nncoss 的 INT8 模型目前 LM Head 只能是 f32。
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

  这台 i7-9750H 受 Intel 的 JCC 勘误影响：热循环里的跳转跨越或止于 32 字节边界时用不上解码缓存，速度随代码在内存中的位置变化。三种做法都让热点落在了更好的位置，其中只有循环对齐是确定的，不依赖链接器碰巧的布局。nncoss 目前尚未采用其中任何一种。
- **链接速度**：mold 最快，苹果 ld 次之，lld 23 最慢，但 nncoss 的链接只占构建时间很小的一部分。
- **同一份权重下的框架差距**（第二轮，6 线程）基本不随工具链改变：
  - Q8_0 上 nncoss 的 prefill 约为 llama.cpp 的 1.4–1.6 倍。MNN-Pocket 各构建为 420.9–459.5 对 278.6–310.1，Qwen3 为 233.8–256.1 对 167.2–170.8。decode 快 11–25%。
  - INT8 上 ncnn_llm 的 6 线程 prefill 仍快 15–32%（326.6 / 332.9 对 252.9–283.6）。单线程时，nncoss 加上代码位置的改善后与 ncnn_llm 相当（第二轮 94.2–95.4 对 95.1–97.6）。
