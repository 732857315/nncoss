## Windows (i7-13700H + RTX 4060 Laptop) 四框架同机横评

- **平台**：Windows-x86_64 | Intel Core i7-13700H (14C/20T, 16 GiB RAM) + NVIDIA GeForce RTX 4060 Laptop (8 GiB, Driver 610.78)
- **轮次策略**：正序/倒序交替 3 轮，报告 P50 / P95 / CV

### 参评框架与构建元数据

| 框架 | 仓库 | 分支/提交 | 构建参数 | 状态 |
|---|---|---|---|---|
| `nncoss` | https://github.com/732857315/nncoss | `3508e44` | `cargo build --release (thin LTO, CGU=16, AVX2, Vulkan 0-ULP)` | ok |
| `llama.cpp` | https://github.com/ggml-org/llama.cpp | `b13550 (60623daf32)` | `official Win x64 Vulkan+CPU release (b13550)` | ok |
| `ncnn-MoE-Runtime` | https://github.com/crafcat7/ncnn-MoE-Runtime | `00991959a2` | `MSVC 19.44 Ninja Release (CPU+Vulkan CooperativeMatrix)` | ok |
| `ncnn_llm` | https://github.com/futz12/ncnn_llm | `0538ae8b9e` | `-G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF` | ok |

### 可比任务横评结果（P50 tokens/s 与相对最快可比对手倍率）

| 任务 / 模型 / 设备 / 上下文 | 框架 | 精度 | Prefill P50 (tok/s) | Decode P50 (tok/s) | TTFT P50 (ms) | Decode CV | 峰值显存 (MB) | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=24 g=64 | `nncoss` | exact | 286.1 | 71.7 | 83.9 | 1.4% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=24 g=64 | `nncoss` | approximate | 282.9 | 69.7 | 84.8 | 9.4% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=24 g=64 | `llama.cpp` | q8_0 | 155.9 | 12.7 | 153.9 | 2.6% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 92.1 | 17.7 | 260.5 | 3.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=256 g=64 | `nncoss` | exact | 133.9 | 13.6 | 1912.2 | 11.6% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=256 g=64 | `nncoss` | approximate | 106.6 | 14.1 | 2401.0 | 9.9% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=256 g=64 | `llama.cpp` | q8_0 | 3323.2 | 11.7 | 77.0 | 1.8% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=24 g=64 | `nncoss` | exact | 1178.2 | 167.9 | 20.4 | 5.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=24 g=64 | `nncoss` | approximate | 1259.1 | 166.1 | 19.1 | 2.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=24 g=64 | `llama.cpp` | q8_0 | 414.1 | 153.7 | 58.0 | 3.0% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 271.0 | 71.7 | 88.5 | 5.8% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=256 g=64 | `nncoss` | exact | 1108.7 | 151.0 | 230.9 | 0.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=256 g=64 | `nncoss` | approximate | 1114.1 | 155.5 | 229.8 | 9.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=256 g=64 | `llama.cpp` | q8_0 | 3760.6 | 131.8 | 68.1 | 2.8% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0 | 478.8 | 24.2 | 534.7 | 4.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=24 g=64 | `nncoss` | exact | 1308.2 | 158.0 | 18.3 | 0.9% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=24 g=64 | `nncoss` | approximate | 1235.3 | 157.5 | 19.4 | 5.9% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=24 g=64 | `llama.cpp` | q8_0 | 424.0 | 126.8 | 56.6 | 6.2% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 200.3 | 71.3 | 119.8 | 6.3% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=256 g=64 | `nncoss` | exact | 1336.1 | 150.4 | 191.6 | 1.5% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=256 g=64 | `nncoss` | approximate | 1369.1 | 151.1 | 187.0 | 2.6% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=256 g=64 | `llama.cpp` | q8_0 | 3606.3 | 122.2 | 71.0 | 1.1% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0 | 95.3 | 6.7 | 2687.4 | 4.4% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=1024 g=64 | `nncoss` | exact | 186.6 | 8.3 | 5487.3 | 10.0% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=1024 g=64 | `nncoss` | approximate | 170.2 | 8.5 | 6016.9 | 7.0% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=1024 g=64 | `llama.cpp` | q8_0 | 6201.1 | 108.1 | 165.1 | 5.4% | - | ok |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=1024 g=64 | `ncnn-MoE-Runtime` | q8_0 | 130.8 | 6.2 | 7827.9 | 4.9% | - | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `nncoss` | exact | 3335.7 | 418.5 | 7.2 | 2.0% | 1078 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `nncoss` | approximate | 3395.9 | 437.9 | 7.1 | 2.5% | 1078 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `llama.cpp` | q8_0 | 6742.0 | 468.5 | 3.6 | 12.0% | 783 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `llama.cpp` | q8_0(fa1) | 6838.4 | 462.5 | 3.5 | 1.5% | 783 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 1318.8 | 333.8 | 18.2 | 19.8% | 1266 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `nncoss` | exact | 11627.0 | 377.5 | 22.0 | 2.6% | 1082 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `nncoss` | approximate | 11780.8 | 376.5 | 21.7 | 6.6% | 1082 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `llama.cpp` | q8_0 | 23996.8 | 462.5 | 10.7 | 2.2% | 896 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `llama.cpp` | q8_0(fa1) | 23664.9 | 466.8 | 10.8 | 4.1% | 900 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 9209.3 | 338.6 | 27.8 | 2.8% | 1284 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `nncoss` | exact | 7885.9 | 360.8 | 129.9 | 1.4% | 1096 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `nncoss` | approximate | 8369.5 | 385.7 | 122.3 | 0.5% | 1095 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `llama.cpp` | q8_0 | 29922.6 | 445.8 | 34.2 | 1.4% | 922 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `llama.cpp` | q8_0(fa1) | 28343.5 | 445.2 | 36.1 | 1.6% | 922 | ok |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 11798.1 | 291.7 | 86.8 | 5.2% | 1409 | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=24 g=64 | `nncoss` | exact | 153.9 | 8.6 | 155.9 | 8.1% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=24 g=64 | `nncoss` | approximate | 156.7 | 8.3 | 153.2 | 4.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=24 g=64 | `llama.cpp` | q8_0 | 88.7 | 6.3 | 270.6 | 3.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 51.9 | 5.1 | 462.6 | 5.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=256 g=64 | `nncoss` | exact | 20.4 | 7.0 | 12537.7 | 4.2% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=256 g=64 | `nncoss` | approximate | 22.4 | 7.6 | 11450.4 | 6.1% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 1T | p=256 g=64 | `llama.cpp` | q8_0 | 1813.3 | 6.2 | 141.2 | 3.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=24 g=64 | `nncoss` | exact | 633.9 | 81.6 | 37.9 | 7.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=24 g=64 | `nncoss` | approximate | 545.5 | 82.5 | 44.0 | 2.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=24 g=64 | `llama.cpp` | q8_0 | 261.2 | 70.0 | 91.9 | 2.2% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 217.8 | 45.5 | 110.2 | 6.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=256 g=64 | `nncoss` | exact | 692.4 | 42.7 | 369.8 | 45.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=256 g=64 | `nncoss` | approximate | 696.9 | 39.1 | 367.3 | 48.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=256 g=64 | `llama.cpp` | q8_0 | 2460.6 | 62.9 | 104.0 | 1.1% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 6T | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0 | 165.8 | 7.8 | 1543.9 | 2.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=24 g=64 | `nncoss` | exact | 705.1 | 87.4 | 34.0 | 1.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=24 g=64 | `nncoss` | approximate | 720.5 | 87.0 | 33.3 | 0.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=24 g=64 | `llama.cpp` | q8_0 | 236.9 | 66.0 | 101.3 | 9.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0 | 237.2 | 40.7 | 101.2 | 4.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=256 g=64 | `nncoss` | exact | 808.4 | 54.3 | 316.7 | 70.5% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=256 g=64 | `nncoss` | approximate | 817.4 | 32.9 | 313.2 | 90.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=256 g=64 | `llama.cpp` | q8_0 | 2266.2 | 61.0 | 113.0 | 5.8% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0 | 63.7 | 3.3 | 4016.6 | 1.7% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=1024 g=64 | `nncoss` | exact | 476.6 | 62.4 | 2148.5 | 5.0% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=1024 g=64 | `nncoss` | approximate | 506.4 | 62.2 | 2022.2 | 4.3% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=1024 g=64 | `llama.cpp` | q8_0 | 3537.8 | 49.0 | 289.4 | 8.4% | - | ok |
| Qwen3-0.6B Q8_0 | CPU 14T | p=1024 g=64 | `ncnn-MoE-Runtime` | q8_0 | 138.8 | 9.3 | 7378.8 | 0.6% | - | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `nncoss` | exact | 2278.4 | 217.6 | 10.5 | 9.8% | 1625 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `nncoss` | approximate | 2285.0 | 222.3 | 10.5 | 7.6% | 1625 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `llama.cpp` | q8_0 | 4790.7 | 291.1 | 5.0 | 1.1% | 1134 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `llama.cpp` | q8_0(fa1) | 4858.3 | 292.6 | 4.9 | 5.7% | 1134 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 1135.3 | 210.6 | 21.1 | 8.1% | 1852 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `nncoss` | exact | 6269.3 | 214.7 | 40.8 | 4.3% | 1655 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `nncoss` | approximate | 6568.5 | 204.7 | 39.0 | 2.1% | 1655 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `llama.cpp` | q8_0 | 17554.2 | 284.8 | 14.6 | 0.2% | 1412 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `llama.cpp` | q8_0(fa1) | 17689.6 | 282.8 | 14.5 | 2.2% | 1413 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 4723.2 | 209.7 | 54.2 | 0.3% | 1916 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `nncoss` | exact | 4187.8 | 210.2 | 244.5 | 1.2% | 1746 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `nncoss` | approximate | 4412.2 | 216.8 | 232.1 | 0.9% | 1746 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `llama.cpp` | q8_0 | 18711.8 | 259.6 | 54.7 | 1.3% | 1589 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `llama.cpp` | q8_0(fa1) | 18632.2 | 258.5 | 55.0 | 1.7% | 1589 | ok |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | `ncnn-MoE-Runtime` | q8_0(vk) | 6301.8 | 189.8 | 162.5 | 2.1% | 2330 | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 1T | p=256 g=64 | `nncoss` | exact | 131.0 | 21.0 | 1954.3 | 8.1% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 1T | p=256 g=64 | `nncoss` | approximate | 132.9 | 20.2 | 1926.5 | 6.8% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 1T | p=256 g=64 | `ncnn_llm` | int8_blk64 | 188.1 | 15.1 | 1361.0 | 8.5% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 6T | p=256 g=64 | `nncoss` | exact | 635.4 | 53.6 | 402.9 | 3.1% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 6T | p=256 g=64 | `nncoss` | approximate | 669.4 | 56.4 | 382.4 | 4.2% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 6T | p=256 g=64 | `ncnn_llm` | int8_blk64 | 534.8 | 29.7 | 478.7 | 5.1% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=24 g=64 | `nncoss` | exact | 704.3 | 71.4 | 34.1 | 3.9% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=24 g=64 | `nncoss` | approximate | 706.2 | 72.9 | 34.0 | 3.0% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=24 g=64 | `ncnn_llm` | int8_blk64 | 419.9 | 15.6 | 57.2 | 1.9% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=256 g=64 | `nncoss` | exact | 796.2 | 65.3 | 321.5 | 1.4% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=256 g=64 | `nncoss` | approximate | 779.0 | 63.4 | 328.6 | 5.6% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=256 g=64 | `ncnn_llm` | int8_blk64 | 679.8 | 15.3 | 376.6 | 2.4% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=1024 g=64 | `nncoss` | exact | 513.4 | 49.7 | 1994.6 | 75.0% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=1024 g=64 | `nncoss` | approximate | 582.0 | 52.5 | 1759.4 | 73.3% | - | ok |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=1024 g=64 | `ncnn_llm` | int8_blk64 | 552.8 | 14.6 | 1852.4 | 49.5% | - | ok |

### 相对最快可比对手倍率汇总

| 任务 | nncoss Prefill | 最快对手 Prefill | Prefill 倍率 | nncoss Decode | 最快对手 Decode | Decode 倍率 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=24 g=64 | 286.1 | 155.9 (llama_cpp_cpu) | **1.83×** | 71.7 | 17.7 (ncnn_moe_cpu) | **4.04×** | 领先 |
| MNN-Pocket-0.3B Q8_0 | CPU 1T | p=256 g=64 | 133.9 | 3323.2 (llama_cpp_cpu) | **0.04×** | 13.6 | 11.7 (llama_cpp_cpu) | **1.17×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=24 g=64 | 1178.2 | 414.1 (llama_cpp_cpu) | **2.85×** | 167.9 | 153.7 (llama_cpp_cpu) | **1.09×** | 领先 |
| MNN-Pocket-0.3B Q8_0 | CPU 6T | p=256 g=64 | 1108.7 | 3760.6 (llama_cpp_cpu) | **0.29×** | 151.0 | 131.8 (llama_cpp_cpu) | **1.15×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=24 g=64 | 1308.2 | 424.0 (llama_cpp_cpu) | **3.08×** | 158.0 | 126.8 (llama_cpp_cpu) | **1.25×** | 领先 |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=256 g=64 | 1336.1 | 3606.3 (llama_cpp_cpu) | **0.37×** | 150.4 | 122.2 (llama_cpp_cpu) | **1.23×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | CPU 14T | p=1024 g=64 | 186.6 | 6201.1 (llama_cpp_cpu) | **0.03×** | 8.3 | 108.1 (llama_cpp_cpu) | **0.08×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=24 g=64 | 3335.7 | 6838.4 (llama_cpp_vk_fa1) | **0.49×** | 418.5 | 468.5 (llama_cpp_vk_def) | **0.89×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=256 g=64 | 11627.0 | 23996.8 (llama_cpp_vk_def) | **0.48×** | 377.5 | 466.8 (llama_cpp_vk_fa1) | **0.81×** | 部分/全部落后 |
| MNN-Pocket-0.3B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | 7885.9 | 29922.6 (llama_cpp_vk_def) | **0.26×** | 360.8 | 445.8 (llama_cpp_vk_def) | **0.81×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | CPU 1T | p=24 g=64 | 153.9 | 88.7 (llama_cpp_cpu) | **1.74×** | 8.6 | 6.3 (llama_cpp_cpu) | **1.38×** | 领先 |
| Qwen3-0.6B Q8_0 | CPU 1T | p=256 g=64 | 20.4 | 1813.3 (llama_cpp_cpu) | **0.01×** | 7.0 | 6.2 (llama_cpp_cpu) | **1.13×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | CPU 6T | p=24 g=64 | 633.9 | 261.2 (llama_cpp_cpu) | **2.43×** | 81.6 | 70.0 (llama_cpp_cpu) | **1.17×** | 领先 |
| Qwen3-0.6B Q8_0 | CPU 6T | p=256 g=64 | 692.4 | 2460.6 (llama_cpp_cpu) | **0.28×** | 42.7 | 62.9 (llama_cpp_cpu) | **0.68×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | CPU 14T | p=24 g=64 | 705.1 | 237.2 (ncnn_moe_cpu) | **2.97×** | 87.4 | 66.0 (llama_cpp_cpu) | **1.32×** | 领先 |
| Qwen3-0.6B Q8_0 | CPU 14T | p=256 g=64 | 808.4 | 2266.2 (llama_cpp_cpu) | **0.36×** | 54.3 | 61.0 (llama_cpp_cpu) | **0.89×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | CPU 14T | p=1024 g=64 | 476.6 | 3537.8 (llama_cpp_cpu) | **0.14×** | 62.4 | 49.0 (llama_cpp_cpu) | **1.27×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=24 g=64 | 2278.4 | 4858.3 (llama_cpp_vk_fa1) | **0.47×** | 217.6 | 292.6 (llama_cpp_vk_fa1) | **0.74×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=256 g=64 | 6269.3 | 17689.6 (llama_cpp_vk_fa1) | **0.35×** | 214.7 | 284.8 (llama_cpp_vk_def) | **0.75×** | 部分/全部落后 |
| Qwen3-0.6B Q8_0 | RTX4060 Vulkan | p=1024 g=64 | 4187.8 | 18711.8 (llama_cpp_vk_def) | **0.22×** | 210.2 | 259.6 (llama_cpp_vk_def) | **0.81×** | 部分/全部落后 |
| Qwen3-0.6B ncnn-INT8 | CPU 1T | p=256 g=64 | 131.0 | 188.1 (ncnn_llm_cpu) | **0.70×** | 21.0 | 15.1 (ncnn_llm_cpu) | **1.39×** | 部分/全部落后 |
| Qwen3-0.6B ncnn-INT8 | CPU 6T | p=256 g=64 | 635.4 | 534.8 (ncnn_llm_cpu) | **1.19×** | 53.6 | 29.7 (ncnn_llm_cpu) | **1.80×** | 领先 |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=24 g=64 | 704.3 | 419.9 (ncnn_llm_cpu) | **1.68×** | 71.4 | 15.6 (ncnn_llm_cpu) | **4.58×** | 领先 |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=256 g=64 | 796.2 | 679.8 (ncnn_llm_cpu) | **1.17×** | 65.3 | 15.3 (ncnn_llm_cpu) | **4.27×** | 领先 |
| Qwen3-0.6B ncnn-INT8 | CPU 14T | p=1024 g=64 | 513.4 | 552.8 (ncnn_llm_cpu) | **0.93×** | 49.7 | 14.6 (ncnn_llm_cpu) | **3.40×** | 部分/全部落后 |
