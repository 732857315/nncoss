## Windows Schema v2 Cross-Framework Benchmark (i7-13700H + RTX 4060, 0-ULP GPU Opt v3)

- **平台**：windows-x86_64
- **轮次策略**：正序/倒序交替 3 轮，报告 P50 / P95 / CV
- 生成总数包含首 token，Decode 步数为生成总数减一。

### 参评框架与构建元数据

| 框架 | 仓库 | 分支/提交 | 构建参数 | 状态 |
|---|---|---|---|---|
| `nncoss` | https://github.com/732857315/nncoss | `c1cd302+working-tree-gpu-opt-v3` | `cargo build --release (thin LTO, CGU=16, AVX2, Vulkan 0-ULP attention_prefill QT4xKT32 + gemm_dot32 + batched setup)` | ok |
| `llama.cpp` | https://github.com/ggml-org/llama.cpp | `b13550 (60623daf32)` | `official Win x64 Vulkan+CPU release (b13550)` | ok |
| `ncnn-MoE-Runtime` | https://github.com/crafcat7/ncnn-MoE-Runtime | `00991959a2` | `MSVC 19.44 Ninja Release (CPU+Vulkan CooperativeMatrix)` | ok |
| `ncnn_llm` | https://github.com/futz12/ncnn_llm | `0538ae8b9e` | `-G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF` | ok |

### 可比任务横评结果（P50 tokens/s 与相对最快可比对手倍率）

| 任务 / 模型 / 设备 / 上下文 | 框架 | 精度 | Prefill P50 (tok/s) | Decode P50 (tok/s) | TTFT P50 (ms) | Decode CV | 峰值显存 (MB) | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `nncoss` | exact | 2162.2 | 412.9 | 11.2 | 3.4% | 1069 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `nncoss` | approximate | 2248.6 | 415.9 | 10.9 | 3.1% | 1069 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 6244.1 | 465.1 | 未实测 | 4.2% | 774 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `nncoss` | exact | 11407.3 | 383.8 | 22.8 | 0.7% | 1073 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `nncoss` | approximate | 11881.5 | 388.7 | 21.6 | 0.9% | 1073 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 22708.3 | 461.1 | 未实测 | 2.3% | 891 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `nncoss` | exact | 8850.6 | 380.5 | 115.8 | 1.3% | 1087 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `nncoss` | approximate | 9400.5 | 385.4 | 109.0 | 0.2% | 1087 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `llama.cpp` | q8_0 | 28727.3 | 448.9 | 未实测 | 2.8% | 913 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=1024, got None |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `nncoss` | exact | 1478.5 | 227.9 | 16.3 | 5.4% | 1616 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `nncoss` | approximate | 1615.7 | 244.3 | 15.0 | 5.2% | 1616 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 4961.4 | 268.9 | 未实测 | 4.2% | 1125 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `nncoss` | exact | 7236.7 | 232.3 | 35.6 | 5.4% | 1646 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `nncoss` | approximate | 7352.6 | 211.4 | 34.9 | 7.4% | 1646 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 17699.2 | 290.4 | 未实测 | 0.3% | 1290 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `nncoss` | exact | 5211.8 | 223.3 | 196.6 | 0.6% | 1737 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `nncoss` | approximate | 5419.6 | 224.7 | 189.1 | 0.7% | 1737 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `llama.cpp` | q8_0 | 18598.6 | 259.1 | 未实测 | 2.5% | 1580 | ok |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=1024, got None |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `nncoss` | exact | 289.7 | 71.6 | 82.9 | 3.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `nncoss` | approximate | 287.8 | 74.4 | 83.4 | 1.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 161.6 | 50.5 | 未实测 | 1.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | exact | 272.8 | 68.5 | 938.3 | 0.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | approximate | 276.5 | 67.7 | 925.9 | 4.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 3476.8 | 44.0 | 未实测 | 3.8% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | exact | 1224.4 | 149.9 | 209.1 | 1.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | approximate | 1159.8 | 157.7 | 220.8 | 1.6% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 3735.4 | 126.8 | 未实测 | 6.2% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `nncoss` | exact | 1211.8 | 164.0 | 19.8 | 3.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `nncoss` | approximate | 1318.7 | 158.4 | 18.3 | 1.7% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 418.1 | 131.3 | 未实测 | 3.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | exact | 1312.6 | 142.9 | 195.1 | 5.0% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | approximate | 1278.8 | 145.8 | 200.2 | 2.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 3649.1 | 124.7 | 未实测 | 0.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `nncoss` | exact | 749.3 | 133.3 | 1366.7 | 1.0% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `nncoss` | approximate | 749.1 | 132.3 | 1367.0 | 2.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `llama.cpp` | q8_0 | 6180.6 | 97.6 | 未实测 | 8.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=1024, got None |
| Qwen3-0.6B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `nncoss` | exact | 150.9 | 33.3 | 159.1 | 5.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `nncoss` | approximate | 151.1 | 33.4 | 158.9 | 3.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 89.7 | 21.1 | 未实测 | 20.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| Qwen3-0.6B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | exact | 148.6 | 34.7 | 1722.5 | 5.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | approximate | 149.9 | 33.1 | 1707.9 | 1.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 2208.9 | 21.3 | 未实测 | 1.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | exact | 652.8 | 75.8 | 392.2 | 2.5% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | approximate | 664.7 | 73.9 | 385.2 | 2.1% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 2457.6 | 64.9 | 未实测 | 2.1% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| Qwen3-0.6B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `nncoss` | exact | 699.8 | 84.4 | 34.4 | 0.9% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `nncoss` | approximate | 656.8 | 80.6 | 36.7 | 18.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `llama.cpp` | q8_0 | 179.6 | 74.9 | 未实测 | 4.6% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=24, got None |
| Qwen3-0.6B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | exact | 776.4 | 78.8 | 329.8 | 1.5% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | approximate | 769.8 | 78.7 | 332.6 | 1.5% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `llama.cpp` | q8_0 | 2304.4 | 65.5 | 未实测 | 2.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=256, got None |
| Qwen3-0.6B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `nncoss` | exact | 482.0 | 63.4 | 2124.9 | 4.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `nncoss` | approximate | 531.5 | 63.9 | 1926.7 | 0.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `llama.cpp` | q8_0 | 3732.6 | 53.1 | 未实测 | 4.6% | - | ok |
| Qwen3-0.6B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | `ncnn-MoE-Runtime` | q8_0 | - | - | - | - | - | failed: expected measured prompt_tokens=1024, got None |
| Qwen3-0.6B ncnn INT8 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | exact | 155.9 | 23.5 | 1641.8 | 4.8% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=1 p=256 gen=64 (decode=63) | `nncoss` | approximate | 153.9 | 24.3 | 1664.0 | 0.8% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=1 p=256 gen=64 (decode=63) | `ncnn_llm` | int8 | 258.7 | 21.6 | 未实测 | 5.9% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | exact | 717.8 | 56.2 | 356.7 | 0.4% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=6 p=256 gen=64 (decode=63) | `nncoss` | approximate | 696.7 | 56.8 | 367.6 | 2.4% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=6 p=256 gen=64 (decode=63) | `ncnn_llm` | int8 | 378.5 | 28.8 | 未实测 | 3.1% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | exact | 846.8 | 67.8 | 302.4 | 1.1% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=14 p=256 gen=64 (decode=63) | `nncoss` | approximate | 844.1 | 67.5 | 303.4 | 1.1% | - | ok |
| Qwen3-0.6B ncnn INT8 | CPU t=14 p=256 gen=64 (decode=63) | `ncnn_llm` | int8 | 648.7 | 15.3 | 未实测 | 0.4% | - | ok |

### 相对最快可比对手倍率汇总

| 任务 | nncoss Prefill | 最快对手 Prefill | Prefill 倍率 | nncoss Decode | 最快对手 Decode | Decode 倍率 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | RTX 4060 Vulkan p=1024 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | 272.8 | 3476.8 (llama_cpp_cpu) | **0.08×** | 68.5 | 44.0 (llama_cpp_cpu) | **1.56×** | 持平或有落后项 |
| MNN-Pocket-0.3B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| MNN-Pocket-0.3B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | CPU t=1 p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | CPU t=1 p=256 gen=64 (decode=63) | 148.6 | 2208.9 (llama_cpp_cpu) | **0.07×** | 34.7 | 21.3 (llama_cpp_cpu) | **1.63×** | 持平或有落后项 |
| Qwen3-0.6B Q8_0 | CPU t=6 p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | CPU t=14 p=24 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | CPU t=14 p=256 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B Q8_0 | CPU t=14 p=1024 gen=64 (decode=63) | - | - | - | - | - | - | 未完整对照（need one stable Exact nncoss result and complete competitors with matching prompt/decode counts） |
| Qwen3-0.6B ncnn INT8 | CPU t=1 p=256 gen=64 (decode=63) | 155.9 | 258.7 (ncnn_llm_cpu) | **0.60×** | 23.5 | 21.6 (ncnn_llm_cpu) | **1.09×** | 持平或有落后项 |
| Qwen3-0.6B ncnn INT8 | CPU t=6 p=256 gen=64 (decode=63) | 717.8 | 378.5 (ncnn_llm_cpu) | **1.90×** | 56.2 | 28.8 (ncnn_llm_cpu) | **1.95×** | 两项吞吐均较高 |
| Qwen3-0.6B ncnn INT8 | CPU t=14 p=256 gen=64 (decode=63) | 846.8 | 648.7 (ncnn_llm_cpu) | **1.30×** | 67.8 | 15.3 (ncnn_llm_cpu) | **4.43×** | 两项吞吐均较高 |
