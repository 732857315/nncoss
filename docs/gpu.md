# GPU：Rust 内核经 LLVM 编译到 Vulkan

本文记录 nncoss 的 GPU 原型。内核用普通 Rust 编写，经 rustc、`nncoss-gpuc` 与 LLVM 23 的 SPIR-V 后端编译成 Vulkan 计算着色器，由 `nncoss-gpu` 通过 Vulkan 调度。

目前只有 INT8 分块矩阵乘向量（decode 的线性层与 LM Head）和一个向量加法测试内核，尚未接入 `nncoss-llm` 的推理流程。已验证的范围见[已验证的范围](#已验证的范围)，其他 GPU、驱动与平台都未经验证。

## 组成

| 位置 | 作用 |
|---|---|
| [`crates/nncoss-gpu-kernels`](../crates/nncoss-gpu-kernels) | 内核源码（`no_std` Rust）与 `gpu` 模块：缓冲区、共享内存、线程编号与屏障 |
| [`crates/nncoss-gpuc`](../crates/nncoss-gpuc) | 把 rustc 生成的 wasm32 LLVM IR 改写成 SPIR-V 后端能接受的形式 |
| [`tools/build_gpu_kernels.py`](../tools/build_gpu_kernels.py) | 串起整条编译流程，生成 `crates/nncoss-gpu/kernels/*.spv` 与哈希清单 |
| [`crates/nncoss-gpu`](../crates/nncoss-gpu) | Vulkan 运行时（[ash](https://crates.io/crates/ash) 0.38）：设备、显存、管线、调度与 `Q8Matvec` |

生成的 SPIR-V 入库，`nncoss-gpu` 用 `include_bytes!` 嵌入，构建 nncoss 不需要 LLVM 23。Vulkan 在运行时动态加载，没有 Vulkan 的机器上 `Gpu::new` 返回错误，其余代码照常编译与运行。

## 编译流程

```text
crates/nncoss-gpu-kernels/src/lib.rs
   │  rustc --target wasm32-unknown-unknown -C opt-level=0 --emit=llvm-ir
   ▼
nncoss-gpuc kernel   入口函数加上 "hlsl.shader"="compute" 与 "hlsl.numthreads"；
   │                 缓冲区读写换成 llvm.spv.resource.*，线程编号与屏障换成 llvm.spv.* 内建量
   ▼
opt -O3 -mtriple=spirv-unknown-vulkan1.3-compute
   ▼
nncoss-gpuc shared   共享内存访问换成 addrspace(3) 的工作组数组
   ▼
llc -O3 -mtriple=spirv-unknown-vulkan1.3-compute -filetype=obj   →  *.spv
   ▼
spirv-val --target-env vulkan1.2
```

wasm32 是 rustc 自带、不依赖操作系统的目标，内核与 nncoss 其他代码一样先得到 LLVM IR。各阶段这样安排的原因：

- **rustc 用 -O0**：rustc 不知道屏障是 convergent 的，优化时会把屏障复制进分支，生成非法的 SPIR-V。先在 -O0 下把屏障改写成 `llvm.spv.group.memory.barrier.with.group.sync`，再交给 opt 优化。-O0 下只有标了 `#[inline(always)]` 的函数会内联，所以内核不能调用 core 里的函数。
- **共享内存在 opt 之后改写**：opt 会把类型化的数组下标改成字节偏移，SPIR-V 后端在逻辑寻址下处理不了。共享内存的读写先保留为函数调用，opt 之后再改成 `[N x float] addrspace(3)` 上的类型化下标。
- **每个缓冲区的名字唯一**：`llvm.spv.resource.handlefrombinding` 的名字参数相同时，后端会把不同绑定合并成一个资源。

在本机运行 `tools/build_gpu_kernels.py`：

```sh
NNCOSS_LLVM_BIN=/path/to/llvm-23/bin NNCOSS_SPIRV_TOOLS_BIN=/path/to/spirv-tools/bin \
  python3 tools/build_gpu_kernels.py
```

LLVM 23 与 SPIRV-Tools 的取得方式不限，需要 `llc --version` 列出 `spirv` 目标。当前入库的 SPIR-V 由 conda-forge 的 LLVM 23.1.6 与 spirv-tools 2026.4 生成。脚本同时写出 `crates/nncoss-gpu/kernels/manifest.json`，记录内核源码、`nncoss-gpuc` 改写代码与 SPIR-V 的 SHA-256。`python3 tools/build_gpu_kernels.py --check` 只核对这些哈希、不需要 LLVM，CI 用它发现改了内核却没有重新生成 SPIR-V 的提交。

## 内核写法

内核只通过 `gpu` 模块访问 GPU：

```rust
use nncoss_gpu_kernels::gpu::{F32Buffer, U32Buffer, thread_id};

/// out[i] = a[i] + b[i]。每组 64 个线程。
/// 缓冲区：0 a，1 b，2 out（f32），3 参数 [元素个数]（u32）。
#[unsafe(no_mangle)]
pub extern "C" fn vector_add() {
    let (a, b, out, params) = (F32Buffer::<0>, F32Buffer::<1>, F32Buffer::<2>, U32Buffer::<3>);
    let index = thread_id(0);
    if index < params.get(0) {
        out.set(index, a.get(index) + b.get(index));
    }
}
```

- 缓冲区用常量泛型表示绑定号：`F32Buffer<B>`、`U32Buffer<B>`；共享内存为 `SharedF32<SLOT, SIZE>`；另有 `thread_id`、`local_id`、`group_id` 与 `barrier`。
- 不使用指针，不调用 core 里的函数：用 `while` 而不是区间 `for`，不用切片和数组下标，不用 `min` 等方法，辅助函数标 `#[inline(always)]`。
- 屏障必须放在组内所有线程都会执行到的位置。
- 每个内核在文档注释里写明缓冲区的绑定与每组线程数，主机端按同样的约定调度；新增内核时同时加入 `tools/build_gpu_kernels.py` 的 `KERNELS` 列表。

LLVM 23 的 SPIR-V 后端还有两处会崩溃（`SPIRVLegalizePointerCast`），内核里做了绕开处理：

- 共享内存下标中的 `or disjoint`：`nncoss-gpuc shared` 把它改成等价的 `add`。
- 在循环里读共享内存再写出到缓冲区：`q8_matvec` 的最后求和改为展开的 64 次加法，顺序与循环相同。

这两处问题尚未向 LLVM 报告。

## INT8 矩阵乘向量

`q8_matvec` 的权重布局与 nncoss 的 INT8 文件相同：每 64 个元素一块，每块一个 f32 还原系数，int8 码按行连续存放。每个工作组 64 个线程算 8 行：

1. 先把 x 协作读入共享内存。
2. 线程按 lane、lane+64、… 读 4 字节一组的码，相邻线程读相邻的地址，访存可以合并；同一份 x 同时用于 8 行。
3. 部分和写入共享内存，每行由一个线程按 lane 顺序求和。

求和顺序固定，`q8_matvec_reference` 在 CPU 上按同样的顺序计算，可以逐位核对。目前要求列数是 64 的倍数且不超过 1024（x 放在共享内存里），Qwen3-0.6B 中除 down_proj（3072 列）外的线性层都满足。

## 已验证的范围

本机为 MacBook Pro（macOS 15.8.1，Intel i7-9750H），Vulkan 由 conda-forge 的 MoltenVK 1.4.2 与 Vulkan loader 1.4.357 提供。运行时设置：

```sh
V=/path/to/vulkan-prefix
export DYLD_LIBRARY_PATH=$V/lib VK_ICD_FILENAMES=$V/share/vulkan/icd.d/MoltenVK_icd.json
export MVK_CONFIG_LOG_LEVEL=1            # 只输出错误
export MVK_CONFIG_FAST_MATH_ENABLED=0    # 关闭 Metal 快速数学，AMD 上与 CPU 逐位一致
cargo run --release -p nncoss-gpu --example q8_matvec [discrete|integrated]
```

Qwen3-0.6B 形状的随机 INT8 权重，x 为 1024 维，下表为调度 100–1000 次的平均值。每块显卡先完整跑一轮再计时，因为 macOS 会给闲置的独立显卡降频。“逐位相同”是与 CPU 参考顺序比较、结果逐位相同的行数比例：

| GPU | 内核 | FFN 3072×1024 | LM Head 151936×1024 | 逐位相同 |
|---|---|---|---|---|
| AMD Radeon Pro 555X（4 GB GDDR5） | 每线程一行 | 0.769 ms，4.3 GB/s | 12.459 ms，13.3 GB/s | 全部 |
| | 每组 4 行协作 | 0.312 ms，10.7 GB/s | 15.058 ms，11.0 GB/s | 全部 |
| | **每组 8 行、x 进共享内存（入库）** | **0.095 ms，35.2 GB/s** | **3.119 ms，53.0 GB/s** | 全部 |
| Intel UHD Graphics 630（共享内存） | 每线程一行 | 0.273 ms，12.2 GB/s | 9.570 ms，17.3 GB/s | 约 22% |
| | **每组 8 行（入库）** | **0.198 ms，16.9 GB/s** | **9.985 ms，16.6 GB/s** | 约 24% |

- 带宽按权重字节（int8 码与还原系数）计算。在 Radeon 上，同一流程编译的 `vector_add` 达到 79.1 GB/s，接近显存的理论带宽；Intel 上为 23.1 GB/s，受系统内存带宽限制，三种写法差别不大。
- Radeon 关闭快速数学后与 CPU 参考逐位相同，打开后约 27% 的行逐位相同，最大相对误差 2.5e-7。Intel 无论是否打开都只有约四分之一的行逐位相同，最大相对误差 2.5e-7，原因可能是驱动合并了乘加，尚未确认。
- MoltenVK 下的 Intel UHD 630 不支持子组操作，内核只用共享内存归约。

CI 的 `gpu-acceptance` 在 Ubuntu 上安装 Mesa 的 lavapipe（CPU 上的 Vulkan 实现），设置 `NNCOSS_GPU_REQUIRED=1` 运行 `nncoss-gpu` 的测试：没有 Vulkan 设备时测试失败而不是跳过。lavapipe 只验证 SPIR-V 与主机代码的正确性，不代表任何 GPU 的速度。

## 其他接口与路线

- **OpenCL**：macOS 只有已弃用的 Apple OpenCL 1.2，只接受 OpenCL C 源码，不能载入 SPIR-V。AI 只能用 Rust 编写功能代码，因此这条路暂不实现；在支持 OpenCL 2.1／3.0 SPIR-V 的平台上，可以用同一流程改为 `spirv64` 目标生成内核。
- **Metal**：目前经 MoltenVK 运行 Vulkan，没有直接生成 Metal 代码。
- **CubeCL**：曾试过用 CubeCL 0.11.4 写内核，最后改用现在的流程。它自己生成的 SPIR-V 在 MoltenVK 上编译失败（缺少 `gl_WorkGroupID` 的声明），只能经 WGSL 转换，引入约 500 个依赖，内核也要用 CubeCL 的专用写法。现在的流程只用 rustc 与 LLVM，与 nncoss 其他代码共用同一套编译器，符合 [README](../README.md#编译流水线) 中 Rust → LLVM IR → GPU 内核的设计。

下一步：

- 用于 prefill 的分块矩阵乘；
- 列数超过 1024 的 matvec（down_proj）；
- 在 GPU 上完成整个前向：RMSNorm、RoPE、注意力与 KV Cache、SwiGLU、LM Head；
- 接入 `nncoss-llm`，再与 CPU 及 llama.cpp 的 Vulkan 后端比较端到端速度。
