# GPU：Rust 内核经 LLVM 编译到 Vulkan

nncoss 的 GPU 推理原型。内核用普通 Rust 编写，经 rustc、`nncoss-gpuc` 与 LLVM 23 的 SPIR-V 后端编译成 Vulkan 计算着色器，由 `nncoss-gpu` 通过 Vulkan 调度；macOS 上经 MoltenVK 转成 Metal 运行。

`GpuModel`／`GpuSession` 在 GPU 上运行 nncoss-llm 的 INT8、Q4 与 f32 模型（prefill 与 decode），**logits 与 CPU 推理逐位相同**。只针对 AMD Radeon Pro 555X 优化；在 555X 与 Windows 上的 RTX 4060 Laptop、Iris Xe 上验证，范围见[已验证的范围](#已验证的范围)。

nncoss-nn 的各种层（线性、归一化、激活、注意力、一维与二维卷积、转置卷积……）也都有 GPU 内核，与 CPU 同样逐位相同。由这些层组成的模型（语音识别、语音合成，以及以后新增的模型）不需要另写 GPU 代码，加载时选择设备即可，见[各种层与所有模型](#各种层与所有模型)。

## 组成

| 位置 | 作用 |
|---|---|
| [`crates/nncoss-gpu-kernels`](../crates/nncoss-gpu-kernels) | 内核源码（`no_std` Rust）：`gpu` 模块（缓冲区、共享内存、线程编号、屏障、数学与子组函数）、`math`（与 CPU 逐位相同的 exp、silu、erf、tanh、sin、f16 转换等）、`llm`（decode）、`prefill`（INT8 模型的多个 token）、`q4`（Q4 模型的矩阵乘向量、矩阵乘、激活量化与嵌入）、`dense`（f32 权重的矩阵乘向量与矩阵乘）、`nn`（nncoss-nn 各种层） |
| [`crates/nncoss-gpuc`](../crates/nncoss-gpuc) | 把 rustc 生成的 wasm32 LLVM IR 改写成 SPIR-V 后端能接受的形式，修正后端生成的 SPIR-V，并由 `nncoss-gpuc build [--check]` 串联整条编译流程、生成 `crates/nncoss-gpu/kernels/*.spv` 与哈希清单 |
| [`crates/nncoss-gpu`](../crates/nncoss-gpu) | Vulkan 运行时（[ash](https://crates.io/crates/ash) 0.38）：设备、显存、预先录制的命令缓冲（支持同步与非阻塞 `submit_async`/`wait`）、`GpuModel`／`GpuSession`；`nn::Context`（各种层的运算，并复用预编译 BF16／INT8／Q4 量化线性核与零分配异步 `GpuMatvecRunner`/`GpuSwiGluRunner`）；单独的 `Q8Matvec` 测速 |
| `nncoss_nn::{Device, Array, Param, WeightParam}` | 模型代码用的设备抽象（`cpu`、`gpu` 与 `hybrid` CPU+GPU 协同）：激活在主机或显存中，各层的 `run` 在激活所在的设备上计算，`WeightParam` 统一承载 F32／BF16／Q8／Q4／GGUF 权重并按需懒上传 GPU |
| `nncoss_llm::{Decoder, DecoderSession, export}` | 统一因果语言模型解码器会话（稠密快路径走 `GpuSession`，混合／MoE 架构经 `nncoss-nn` 通用层执行）及只读权重导出视图 |
| `nncoss_llm::synthetic`（feature `synthetic`） | 测试用的合成模型（f32、INT8 与 Q4），nncoss-gpu 的测试用它与 CPU 对拍 |

生成的 SPIR-V 入库，`nncoss-gpu` 用 `include_bytes!` 嵌入，构建 nncoss 不需要 LLVM 23。Vulkan 在运行时动态加载，没有 Vulkan 的机器上 `Gpu::new` 返回错误，其余代码照常编译与运行。

## 用法

```rust
use std::path::Path;
use std::sync::Arc;
use nncoss_gpu::{Gpu, GpuModel, GpuSession, Preference};
use nncoss_llm as llm;
use nncoss_nn::Source;

let source = Source::open(Path::new("model/Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss"))?;
let model = Arc::new(llm::load_decoder(&source, None)?);
let gpu = Gpu::new(Preference::Discrete)?;
let gpu_model = Arc::new(GpuModel::new(&gpu, &model)?);
let mut session = GpuSession::new(gpu_model.clone(), 2048)?; // 会话共享同一份显存中的权重
session.prefill(&prompt)?;
let logits = session.last_logits()?; // 与 nncoss_llm::Session 逐位相同
```

示例与测速：

```sh
V=/path/to/vulkan-prefix   # MoltenVK 与 Vulkan loader（见下文）
export DYLD_LIBRARY_PATH=$V/lib VK_ICD_FILENAMES=$V/share/vulkan/icd.d/MoltenVK_icd.json MVK_CONFIG_LOG_LEVEL=1
cargo run --release -p nncoss-gpu --example llm -- --model model/Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss \
  --tokens prompt.txt --decode 64 --compare --profile
```

`--compare` 同时在 CPU 上计算，比较 prefill 之后与每一步 decode 的全部 logits（不同时给出最大误差与贪心 token 不同的次数）；`--profile` 分别计时 decode 与一批 prefill 中的每类调度。输出的 `greedy_checksum` 与 nncoss-llm 的 `bench` 算法相同。

## 编译流程

```text
crates/nncoss-gpu-kernels/src/*.rs
   │  rustc --target wasm32-unknown-unknown -C opt-level=0 --emit=llvm-ir
   ▼
nncoss-gpuc kernel   入口加上 "hlsl.shader"="compute" 与 "hlsl.numthreads"；缓冲区读写换成
   │                 llvm.spv.resource.*，线程编号、屏障、子组运算换成 llvm.spv.* 内建量，
   │                 sqrt、fma、trunc 等换成 LLVM 内建函数
   ▼
opt -O3 -mtriple=spirv-unknown-vulkan1.3-compute
   ▼
nncoss-gpuc shared   共享内存访问换成 addrspace(3) 的工作组数组；类型与指针元素不同的 load／store
   │                 改回元素类型；fcmp uno／ord 改成与自身比较
   ▼
llc -O3 -disable-lsr -mtriple=spirv-unknown-vulkan1.3-compute -filetype=obj
   ▼
nncoss-gpuc merges   合并指令（OpSelectionMerge／OpLoopMerge）移到所属的分支之前   →  *.spv
   ▼
spirv-val --target-env vulkan1.2
```

wasm32 是 rustc 自带、不依赖操作系统的目标，内核与 nncoss 其他代码一样先得到 LLVM IR。在本机运行：

```sh
NNCOSS_LLVM_BIN=/path/to/llvm-23/bin NNCOSS_SPIRV_TOOLS_BIN=/path/to/spirv-tools/bin \
  cargo run -p nncoss-gpuc -- build          # 全部内核，并更新清单
cargo run -p nncoss-gpuc -- build --check    # 只核对哈希，不需要 LLVM（CI 用）
```

LLVM 23 与 SPIRV-Tools 的取得方式不限，需要 `llc --version` 列出 `spirv` 目标。当前由 Rust 编译的 128 个 SPIR-V 内核（120 个严格 0-ULP 基线 + 8 个 `--approximate` 硬件 FMA 与并行树状归约快速内核：`nn_gemm_fast`、`nn_gemm_conv2d_fast`、`nn_gemm_conv2d_batch_fast`、`nn_layer_norm_fast`、`nn_rms_norm_fast`、`nn_attention_fast`、`nn_attention_tiled_fast`、`nn_attention_tiled64_fast`）使用 LLVM 23.1.6 和 23.1.9，分组版本见[内核清单](../crates/nncoss-gpu/kernels/manifest.json)。本地可使用 LLVM 23.1.6 与 spirv-tools 2026.4 重建（未安装 conda 时可用单文件 `micromamba` 直接安装到 `tmp/llvm23`：`micromamba create -y -p tmp/llvm23 -c conda-forge --override-channels llvm=23.1.6 llvm-tools=23.1.6 spirv-tools=2026.4`）。给内核名作参数时只编译这些内核（调试用），不更新清单。

### LLVM 23 SPIR-V 后端的问题与绕开方法

这些问题都在本仓库的内核上遇到，尚未向 LLVM 报告：

| 现象 | 原因 | 处理 |
|---|---|---|
| 屏障被复制进分支 | rustc 优化时不知道屏障是 convergent 的 | rustc 用 -O0，先改写再交给 opt |
| 共享内存下标变成字节偏移，后端无法表达 | opt 规范化 GEP | 共享内存访问在 opt 之后才改写 |
| `SPIRVLegalizePointerCast` 崩溃 | opt 把“位转换后再存”合并成存另一种类型（如向 f32 缓冲区存 i32）；`or disjoint` 作下标 | 改回元素类型加 bitcast；`or disjoint` 改成 `add` |
| 循环里访问共享内存时 llc 崩溃 | llc 的循环强度削减（LSR）生成字节偏移的 GEP | `llc -disable-lsr` |
| `OpUnordered requires Kernel` | `x != x` 被 opt 改成 `fcmp uno` | 改成 `fcmp une x, x` 等与自身比较 |
| `OpSelectionMerge must immediately precede ...` | 后端把普通指令排在合并指令与分支之间 | `nncoss-gpuc merges` 在 SPIR-V 中移动合并指令 |
| 结构化控制流不合法、指针 phi | 多个提前返回、嵌套的短路条件、按条件选择两个缓冲区 | 内核写成“先算出所有值再选择”、不提前返回；两种数据放进同一个缓冲区按偏移区分 |
| llc 在 `select(条件, fneg x, x)` 上崩溃 | erf、tanh 中的 `if x < 0.0 { -r } else { r }` | 用整数把 x 的符号位异或到结果上（`math::with_sign_of`），结果相同 |
| 后端不支持 `llvm.usub.sat` | opt 把“大于时相减、否则为 0”合并成饱和减法 | 由主机保证不会小于 0，直接相减 |
| `SPIRVLegalizePointerCast` 崩溃 | 循环里读共享内存再写出；循环体里有分支 | 展开成固定次数的相加（顺序不变）；循环的起止事先算好，循环体里不再判断 |
| 内核里出现无法编译的 panic 路径 | 除数在运行时才知道时，rustc 为 `/`、`%` 插入除数为零的检查 | `gpu::udiv`／`gpu::urem`，由 `nncoss-gpuc` 换成不检查的 `udiv`／`urem` |

### 内核写法

- 只通过 `gpu` 模块访问缓冲区、共享内存、线程编号与屏障，不使用指针；缓冲区用常量泛型表示绑定号（`F32Buffer<B>`、`U32x4Buffer<B>`），共享内存为 `SharedF32<SLOT, SIZE>`。
- rustc -O0 只内联 `#[inline(always)]` 的函数：不调用 core 的方法（用 `while` 而不是区间 `for`，不用切片、数组下标与 `min`、`is_nan` 等），不用闭包；宏里的变量名要从调用处传入（宏卫生）。
- 屏障放在组内所有线程都会执行到的位置；条件在组内一致时可以放在条件里。
- 不按条件写缓冲区时写到一个空位，减少分支（GEMM 的输出）。
- 子组的大小不可信：MoltenVK 在 555X 上报告 32，实际是 64（测试 `subgroups_report_their_layout`），跨线程的归约都经共享内存。

## 如何与 CPU 逐位相同

CPU 的运算顺序都是确定的（AVX2 与标量路径逐位相同，批量 prefill 与逐个 token 的 decode 逐位相同），GPU 内核照抄每一步：

- **INT8 线性层**：激活按块量化为 int8（absmax/127，四舍五入远离零），每块的整数点积精确，再按块的顺序累加 `点积 × (权重系数 × 激活系数)`。GPU 上每 (行, 块) 的整数点积在哪个线程算都一样，按块顺序的累加由一个线程完成。prefill 的 GEMM 把权重存成 code + 128 的无符号字节，用 f32 乘加：部分和都是绝对值小于 2^24 的整数，在 f32 中精确，减去 128·Σa 即为整数点积。
- **bf16 LM Head**：CPU 每行 16 路，第 L 路依次累加第 16i + L 列，再按固定的树合并；GPU 每行两个线程各负责 8 路。
- **f32 线性层与 LM Head**：与 bf16 相同的 16 路（`dot_avx2`，先乘后加），GPU 每行 16 个线程各负责一路，最后经共享内存按同样的树合并。prefill 的 GEMM 每个线程一路、16 个 token，每个 token 的累加顺序与 decode 相同。列数须是 16 的倍数（CPU 把不足 16 的余数最后依次累加，GPU 不支持这种形状）。
- **f32 KV Cache**（f32 模型的默认精度）：K、V 按 f32 原样存放；注意力的运算顺序与 f16 缓存相同（CPU `chunk_blocked_f32`）。
- **RMSNorm**：8 路平方和按 CPU 的顺序（每路依次累加），再 `sum_lanes`、`sqrt`、`1/x`。
- **注意力**：按 CPU 的 256 个位置一段、`dot_rows` 的 16 路点积、自写的 `exp` 多项式、8 路求和、依次累加 V，再按段的顺序在线合并。
- **f16 KV Cache**：照抄 CPU 的就近取偶转换；读取用硬件的 f16 → f32（精确）。

- **Q4 线性层**（CPU `Q4Matrix::row_scalar`）：激活每 32 个一组，按 `round_ties_even(x × 127 / 峰值)` 量化，组内第 c 个元素放在第 c / 2 + (c % 2) × 16 个槽位。每行 8 路，第 L 路负责 4 个槽位：每组先算精确的整数 Σ (半字节 − 8) × 码，再累加 `整数 × (组码 × 激活系数)`；8 路按 `sum_lanes` 合并后乘以行系数。GPU 上每行 4 个线程，第 w 个线程读每组 16 字节中的第 w 个 u32，低 4 位是第 w 路、高 4 位是第 w + 4 路，按组的顺序各自累加；两路之和正是 `sum_lanes` 最里层的 l_w + l_{w+4}，最后按 (p0 + p2) + (p1 + p3) 合并。半字节减 8 后成为有符号字节，与 INT8 一样用 4 字节的整数点积（有整数点积指令时用指令）。
- **INT8 与 Q4 的两套内核**：名字以 `_dot` 结尾的内核用打包的 4×8 位整数点积指令（SPIR-V `OpSDot`，Vulkan 1.3 的 `shaderIntegerDotProduct`），点积是精确的整数，结果与另一套逐位相同。设备报告 `integerDotProduct4x8BitPackedSignedAccelerated` 时使用，Intel 的设备支持就使用；`Gpu::set_integer_dot`（`llm` 示例的 `--dot`／`--no-dot`）可以改。555X 没有硬件加速，强制打开时 prefill 慢约 30%，默认不用；Windows 上的 RTX 4060 与 Iris Xe 报告有硬件加速，默认使用，Q8_0 的 prefill 分别快约 30% 与 80%（见[已验证的范围](#已验证的范围)）。

设备上的前提由 `Gpu::new` 核对：

- 除法与开方正确舍入。MoltenVK 默认打开 Metal 的快速数学，`Gpu::new` 经 `VK_EXT_layer_settings` 把它关掉（等同于环境变量 `MVK_CONFIG_FAST_MATH_ENABLED=0`）。Vulkan 本身只要求除法误差不超过 2.5 ULP、开方的误差由 `1 / inversesqrt` 推出，NVIDIA 与 Intel 的 Windows 驱动的除法或开方不是正确舍入（[#21](https://github.com/732857315/nncoss/issues/21)），这符合规范，也没有选项可以关闭。遇到这样的设备，每个内核在创建管线前由 `nncoss_gpuc::correct_rounding` 把除法与开方换成函数调用：先用设备的运算得到近似值，再用 32 位整数算出余数，修正并就近舍入。近似值的误差在 ±7 ULP 以内时结果就是正确舍入的，与设备的浮点实现无关。操作数或结果为零、次正规数、无穷大或 NaN 时仍用设备的结果。设备合格时（MoltenVK 关掉快速数学后的 555X）内核不变。修正之后仍不满足时返回错误。
- 乘与加不合并。设备会把 `a × b + c` 合并成一次舍入的乘加时，每个内核在创建管线前由 `nncoss_gpuc::forbid_contraction` 给浮点乘、加、减加上 NoContraction。MoltenVK 关掉快速数学后不合并，用未修改的内核：加上 NoContraction 后 SPIRV-Cross 生成的 Metal 代码慢约 40%。
- 之后再核对一遍：除法、开方、乘加与 exp 都与 CPU 相同时 `Gpu::bit_exact()` 为真，否则结果只是接近。lavapipe（llvmpipe 21）不加 NoContraction 时会合并乘加，加上之后除 exp(NaN) 外都相同（它把 `x × 0` 当作 0，exp(NaN) 不是 NaN；推理中不会出现）。lavapipe 在调用线程上用 LLVM 编译着色器，需要较大的栈（CI 中 `RUST_MIN_STACK=33554432`）。
- GPU 把次正规数当作零（输入、中间结果与输出都是）。推理中的激活远大于 1.2e-38，实际不受影响；涉及次正规数时可能与 CPU 不同。

### 近似模式

`Gpu::with_precision(preference, Precision::Approximate)`（`llm` 示例的 `--approximate` 与 `--integrated`，以及 `nncoss run`／`chat`／`tui`／`web`／`vision`／`tts`／`asr`／`nncoss-know` 的 `--approximate` 与 `--gpu-preference`）直接用设备的除法、开方与乘加，不改写内核，也不因浮点核对不合格而拒绝设备。结果只与 CPU 接近：INT8 激活的取整会放大细小的差别，生成的 token 可能与 CPU 不同，`Gpu::bit_exact()` 为假。`Gpu::new` 等同于默认的 `Precision::Exact`，不会自动退到近似模式。

在 555X 上打开 MoltenVK 的快速数学（除法与开方变成近似，`Gpu::new` 原来会拒绝，与 #21 的现象相同），MNN-Pocket-0.3B Q8_0 的结果（256 个 token 的 prefill，64 步贪心 decode）：

| 模式 | 与 CPU 逐位不同 | 贪心 token 不同 | 最大相对误差 | prefill | decode |
|---|---:|---:|---:|---:|---:|
| 默认（NoContraction，修正除法与开方） | 0 / 65 | 0 | 0 | 374.6 | 55.5 |
| 近似 | 65 / 65 | 1 | 9.7% | 400.3 | 58.8 |

速度单位为 tokens/s，各测一次（3 轮取中位数）。之后重测默认模式（1 轮）为 368.1／51.7，波动与两种模式的差距相当，不能据此判断近似模式更快；它主要用于默认模式下仍被拒绝的设备。

改写的代价（MNN-Pocket-0.3B-qat f32，交替运行两轮）：打开快速数学并改写（NoContraction，修正除法与开方）时 prefill 293.5／252.6、decode 39.3／37.7，关掉快速数学、不改写的正常路径 prefill 369.0／347.0、decode 38.7／39.3。decode 没有可见的差别，prefill 慢 20%–27%；没有分别测量 NoContraction 与除法、开方修正各占多少。

## 实现

一个 token 的 decode 录制成一个命令缓冲，每个 token 只写入 [位置, token]、提交、读回 logits。每层 6 次调度：

| 调度 | 内容 |
|---|---|
| RMSNorm + Q/K/V | 每组先算 RMSNorm 并量化（写入共享内存），再做 INT8 矩阵乘向量；可加偏置 |
| Q/K 归一化与 RoPE | 每组一个头；K、V 转成 f16 写入缓存 |
| 注意力 | 组 (段, Q 头)，每段 256 个位置 |
| 合并 + o_proj | 每组先合并各段并量化，再矩阵乘向量，加到残差上 |
| RMSNorm + gate/up + SwiGLU | gate 与 up 按组交错，同一组算出 silu(gate) × up |
| down_proj | 每组量化 SwiGLU 的输出，再矩阵乘向量，加到残差上 |

另有嵌入与 LM Head（bf16 时另有一次 RMSNorm；INT8 时先量化一次再读）。权重上传时改排：decode 的 INT8 矩阵为分块布局（每组若干行，相邻线程读相邻的 16 字节），bf16 表每 32 行一组、每步 32 行 × 16 个 bf16 连续。

prefill 每批最多 256 个 token：每个 token 的 RMSNorm、RoPE、注意力、合并与 SwiGLU 各在网格中多一维；线性层用 GEMM（每组 64 行 × 16 个 token，每块的激活先读进共享内存），权重另存一份“每个线程一行”的布局（Qwen3-0.6B 多占约 440 MB 显存）。最后一个 token 的 state 交给 decode 的 LM Head。

Q4 模型 decode 的调度与 INT8 相同（每层 6 次，激活的计算与量化融合在矩阵乘向量里）；LM Head 前 RMSNorm、量化各调度一次。权重每 64 行一个行块，每项（行块 × 组 × 行）16 字节的半字节连续存放，256 个线程一次读 1 KB；组码每项一个字节，之后是每行的系数（布局见内核 `q4` 模块）。gate/up 每 16 行交错（8 行 gate、8 行 up），decode 与 prefill 都在同一组里算出 SwiGLU。prefill 读同一份权重（不像 INT8 另存一份）：每层 RMSNorm（f32）、量化（每个线程一组）、GEMM（每组 16 行 × 16 个 token，每行 4 个线程，每 4 组的激活先读进共享内存），注意力各段的合并用 f32 模型的 `merge_rows`。

f32 模型每层 9 次调度：RMSNorm、Q/K/V、RoPE、注意力、各段合并（`merge_rows`）、o_proj、RMSNorm、gate/up + SwiGLU、down_proj。RMSNorm 与合并单独调度，矩阵乘直接从显存读 f32 的输入；与 INT8 模型相比，每个矩阵是 4 倍大，多出的调度开销所占比例很小。权重为每 16 行一组、每步 16 行 × 16 列（1 KB）连续的布局，decode 的矩阵乘向量与 prefill 的 GEMM 读同一份，不另存；共享的 f32 嵌入也只存一份，嵌入按行读、LM Head 按矩阵读。prefill 的 GEMM 每组 16 行 × 16 个 token，每 256 列把 16 个 token 的激活读进共享内存；网格的第一维是 token，同一组行的各组同时运行，权重多从 L2 缓存读到。Qwen3-0.6B f32 约占 2.4 GB 显存（不含 KV Cache）。

## 各种层与所有模型

`GpuModel` 是为解码器专门录制的流水线。模型的其余部分（语音识别的音频编码器、语音合成的文本投影与声码器，以及以后新增的模型）由 nncoss-nn 的通用层组成，这些层也都在 GPU 上实现，所以模型的前向只写一次，加载时选择设备即可：`nncoss run --device gpu`，或 C ABI 的加载选项 `"device": "gpu"`（见[统一运行接口](runtime.md)）。

| 部分 | 作用 |
|---|---|
| `nncoss_gpu::nn::Context` | 一块 GPU 上的执行环境。激活放在显存里（`DeviceArray`），每个运算是一次调度，按顺序记进队列，读回结果时才录制成一个命令缓冲提交，中间结果不回到主机；上传与调度按缓冲区读写依赖插入屏障，批处理上传并在进程内复用 `vk::PipelineCache` 与持久传输命令缓冲。显存按大小分档复用；队列超过 512 次调度或新分配超过 512 MB 时先提交一次，限制峰值占用。 |
| `nncoss_nn::Device` | `Cpu`、`Gpu` 或 `Hybrid`（CPU + GPU 协同，对大词表 LM Head 按行双总线并行，并支持页对齐 MoE）。`Device::open_with(DeviceOptions)` 打开进程共用的 GPU（按 `(偏好, 精度)` 缓存，默认独显、精确舍入；对话、视觉、语音合成、语音识别、网页与知识问答共用同一设备实例），没有 Vulkan 设备时报错。 |
| `nncoss_nn::Array` | 激活：主机上的 `Vec<f32>` 或显存中的 `DeviceArray`。各层的 `run` 在输入所在的设备上计算，`into_vec` 读回。 |
| `nncoss_nn::Param`／`WeightParam` | 权重：主机上的 f32 或量化权重（`F32`／`BF16`／`Q8`／`Q4`／`Gguf`），第一次在某块 GPU 上用到时上传并缓存（BF16／Q8／Q4 直接复用预编译量化核）。 |
| `nncoss_llm::Decoder`／`DecoderSession` | 统一因果语言模型解码器：稠密模型在 GPU 支持范围内用 `GpuSession`，混合／MoE 架构（如 Qwen4-MoE）由 `ModularModel` 经 `nncoss-nn` 通用层在 CPU／GPU／WASM 上运行，对外共享同一套会话接口。 |

各层的内核在 `nncoss-gpu-kernels` 的 `nn` 与 `kquant` 模块（共 40 个，含 `quantize_rows_q8k` 与 3 个原生 K-Quant 核）：

| 层 | 内核 | 在 CPU 上计算的情况 |
|---|---|---|
| `Linear`、`Mlp`（F32／BF16／Q8／Q4） | `nn_gemm`（64×64）；`bf16_matvec`；`quantize_rows_q8` + `gemm32/64`；`quantize_rows_q4` + `matvec_q4_loaded`/`gemm_q4`（无整数点积设备改用逐位一致的 f32 FMA）；门控 `nn_gated_*`（含 `identity` 与 `sigmoid`） | 超出 65535 网格上限或非 16/32/64 兼容形状 |
| `Linear`（原生 GGUF K-Quant：`Q4_K`/`Q5_K`/`Q6_K`） | `quantize_rows_q8k`、`nn_matvec_q4k`、`nn_matvec_q5k`、`nn_matvec_q6k`（直接消费压缩超块，与 CPU `Q8_K` 0-ULP 逐位一致） | 列数非 256 倍数或总字节数超 `u32` 上限 |
| `LayerNorm`、`RmsNorm`、`GroupedRmsNorm`、`RmsNormGated` | `nn_layer_norm`、`nn_rms_norm`、`nn_grouped_rms_norm`（每组一行） | 行宽超过 4096 |
| `GroupNorm` | `nn_group_norm`（64 路并行归约，无 4096 空间限制） | — |
| `Activation`（ReLU、GELU、tanh GELU、SiLU、Sigmoid）、`Snake` | `nn_relu`、`nn_gelu`、`nn_gelu_tanh`、`nn_silu`、`nn_sigmoid`、`nn_snake` | — |
| `Attention`（RoPE、QK 归一化、四种掩码） | `nn_rope`、`nn_attention`（每组一个 (头, 位置)） | 一个位置看到的范围超过 4096 个位置 |
| `Conv1d`、`CausalDepthwiseConv1d` | `nn_gemm_conv1d`、`nn_depthwise1d`、`nn_conv1d_single`；分组卷积复用 `nn_slice_channels` + `nn_scatter_channels` | — |
| `ConvTranspose1d` | 分块用 `nn_gemm` 算出每个输入时刻的贡献，再由 `nn_overlap_add` 重叠相加 | — |
| `Conv2d` | `nn_gemm_conv2d`、`nn_depthwise2d`；分组卷积复用 `nn_slice_channels` + `nn_scatter_channels` | — |
| `MaxPool2d`、`AvgPool2d`、`GlobalAvgPool2d`、`Upsample2d`、`concat_channels`、`roi_align2d` | `nn_max_pool2d`、`nn_avg_pool2d`、`nn_global_avg_pool2d`、`nn_upsample2d`、`nn_scatter_channels`、`nn_roi_align2d` | — |
| `GatedDeltaNet` | 投影、全 GPU 路径的 `nn_deltanet_step`（常驻显存递推，与 CPU 0-ULP 逐位一致）与 `RmsNormGated` 均在 GPU | `head_k_dim > 256` 或单 token GGUF/Q4/Q8 主机重叠路径 |
| `Array` 的相加、缩放相加、限幅、切片、拼接、截断 | `nn_add`、`nn_add_scaled`、`nn_clamp`；切片与拼接是显存内的复制 | — |

在 CPU 上计算时读回输入，用 CPU 的实现算完再上传，结果相同，只是慢。

与 CPU 逐位相同的做法与解码器相同，内核照抄 CPU 的运算顺序：

- **矩阵乘**：每个输出在 k 方向每 256 个（CPU 矩阵乘的 KC）一段，段内从 +0 起依次加上乘积（先乘后加），第一段直接写出（有偏置时加在偏置上），之后的段加到结果上。这个顺序与 CPU 的分块和线程数无关。为此 CPU 的 AVX2 微内核不再用 FMA，与通用代码、WASM 相同。
- **求和的起点**：`Iterator::sum` 从 −0 起，`fill(0.0)` 之后的累加从 +0 起；归一化的均值与方差、注意力的最大值与权重之和，都由一个线程依次求出。
- **数学函数**：exp、erf、tanh、sin 等统一放在零依赖底座 `nncoss_core::math`（由 `nncoss_nn::math` 重新导出），只含加减乘除与开方，CPU、WASM 与 GPU 是同一个算法，不用平台的数学库。WASM 上标准库的 exp 与原生不同，最后一位的差别曾让语音合成在原生与 WASM 上生成不同的码（108 帧与 104 帧）。

`cargo test -p nncoss-nn --release --lib gpu` 在 GPU 上逐一检查这些层与回到 CPU 的情况，以及会话的复用（需要 `NNCOSS_GPU_REQUIRED=1`，否则跳过）。`Gpu::bit_exact()` 为真时逐位比较，555X 上全部逐位相同；CI 在 lavapipe 上运行。

真实模型（2026-12-06，555X；`tools/check_wasm.py models --gpu`，请求与 [benchmarks.md](benchmarks.md#统一接口的-wasm-与原生对拍) 相同）：

| 模型 | 在 GPU 上的部分 | 与 CPU 比较 | CPU 运行（s） | GPU 运行（s） |
|---|---|---|---|---|
| Qwen3-0.6B Q4，生成 24 个 token | 解码器（`GpuSession`） | token 相同 | 0.31–0.38 | 0.63（第一次 0.74） |
| Qwen3-TTS INT8，58 帧 | talker、码本预测器（`GpuSession`），文本投影与声码器（各种层） | 码与波形逐位相同 | 6.12–6.15 | 8.34–8.40（第一次 9.11） |
| Qwen3-ASR INT8，4.6 s 的语音 | 音频编码器（各种层），文本解码器（`GpuSession`） | 语言与文字相同 | 0.96–1.00 | 1.25–1.27（第一次 2.85） |

运行时间是同一个请求连续 3 次的范围，不含加载。GPU 的加载多出上传解码器的时间（对话 0.84 → 1.71 s，语音合成 2.65 → 6.90 s，语音识别 2.46 → 8.39 s）；第一次运行另外包括创建各种层的管线、上传编码器与声码器的权重。三个模型的 WASM 结果也与之相同，见 [benchmarks.md](benchmarks.md#统一接口的-wasm-与原生对拍)。

### 555X 上为什么比 CPU 慢

这些请求在 555X 上都比 6 核 CPU 慢，原因分两部分。

**两处实现上的开销（2026-12-06 已修正）**：

- **很短的 prompt 也走批量 prefill**：批量 prefill 的 GEMM 每组 16 个 token，只有几个 token 时组数太少，GPU 大部分空闲。Qwen3-0.6B 的 Q4 与 INT8 批量 prefill 至少约 0.18–0.20 s，而逐个 decode 每个 23–27 ms，分界在 7–9 个位置。现在少于 `SMALL_PREFILL`（8）个位置时逐个 decode，中间的位置不算 LM Head，结果逐位相同。对话的 prompt（5 个 token）与语音合成码本预测器每帧开头的 2 个嵌入都受益：预测器 58 帧的 prefill 从 1.74 s 降到 0.55 s。
- **每次请求重新建立会话**：分配显存、录制一个 token 的命令、第一次批量 prefill 的准备，对话约 0.1 s，语音合成的两个会话约 0.17 s。现在 `Decoder` 把用完的会话留给下一次（最多 2 个，容量按 256 个位置取整），复用时回到空的上下文与默认设置。

修正前后（同一个请求连续 3 次，单位秒）：

| 模型 | CPU | GPU 修正前 | GPU 修正后 |
|---|---|---|---|
| Qwen3-0.6B Q4，24 个 token | 0.31–0.38 | 0.86–0.89 | 0.63 |
| 同上，只生成 1 个 token（每次请求的固定开销） | 0.02–0.03 | 0.33–0.35 | 0.10 |
| Qwen3-TTS INT8，58 帧 | 6.12–6.15 | 9.46–10.26 | 8.34–8.40 |
| Qwen3-ASR INT8 | 0.96–1.00 | 1.40–1.41 | 1.25–1.27 |

**剩下的差距在内核的效率**：

- **逐个 token 的 decode**：Qwen3-0.6B Q4 每个 token 22.5 ms（CPU 12.5 ms），Q8_0 约 29–31 ms（CPU 约 24 ms）。按调度分类计时（`llm` 示例的 `--profile`），每层的 4 次矩阵乘向量只达到 10–21 GB/s，而 555X 的显存带宽是 81 GB/s。主要原因见下文[为什么不更快](#为什么不更快)：
  - 每次调度有约 60–70 µs 不能与读取重叠，28 层的 112 次矩阵乘向量约占一半；
  - 每组开头要依次算 RMSNorm 与量化；
  - 555X 没有整数点积指令，Q4 每 8 个权重约 80 条指令模拟（Q/K/V 读的字节只有 Q8_0 的一半，用时却相近）。
- **各种层的 f32 矩阵乘**（编码器、声码器）：只有约 100 GFLOPS，约为 555X 峰值的 8%。为了与 CPU 逐位相同，乘与加是两条指令，可用的峰值本来就只有一半。51 秒的语音，编码在 CPU 上 4.05 s，GPU 上 4.76 s。
- **硬件的上限**：本机内存是 DDR4-2400 双通道（约 38 GB/s），555X 的显存带宽约是它的 2 倍。一次只处理一个 token 的 decode 受带宽限制，即使内核读满带宽，这台机器上的 GPU 也最多比 CPU 快约 2 倍。有整数点积指令、带宽更高的显卡上，同样的内核快得多：RTX 4060 Laptop 上 MNN-Pocket-0.3B Q8_0 的 decode 为 384 tokens/s，8 线程 CPU 为 40.8（见下文）。
- **可以继续做的**：
  - ~~没有整数点积指令的设备上，Q4 的矩阵乘向量改用 f32 乘加（部分和都是小于 2^24 的整数，结果不变）~~（已于 PR #54 合入，覆盖全部非 `_dot` Q4 matvec 与 GEMM；INT8 `Expanded::dot4` 亦已于 `feat/wave2-complete` 改为 0-ULP 逐位一致的 f32 FMA，4 项和 ∈ `[-65536, 65536] ≪ 2^24`）；
  - 各种层的 GEMM 用更大的寄存器分块；
  - 减少每层的调度次数。

## 已验证的范围

本机为 MacBook Pro（macOS 15.8.1，Intel i7-9750H），Vulkan 由 conda-forge 的 MoltenVK 1.4.2 与 Vulkan loader 1.4.357 提供。

| 模型 | 比较的范围 | 结果 |
|---|---|---|
| Qwen3-0.6B INT8（ncnn，64 元素一块，bf16 嵌入与 LM Head） | 256 个 token 的 prefill 与之后 64 步 decode | logits 逐位相同，生成的 token 与 CPU `bench` 相同 |
| Qwen3-0.6B Q8_0（32 元素一块，INT8 嵌入） | 同上 | 同上 |
| MNN-Pocket-0.3B Q8_0（14 个 Q 头对 2 个 KV 头） | 同上 | 同上 |
| Qwen3-0.6B f32（共享的 f32 嵌入，f32 KV Cache） | 256 个 token 的 prefill 与之后 32 步 decode 与 CPU 逐步比较；64 步 decode 生成的 token | logits 逐位相同，生成的 token 与 CPU `bench` 相同 |
| MNN-Pocket-0.3B-qat f32 | 同上 | 同上 |
| MNN-Pocket-0.3B Q8_0 与 MNN-Pocket-0.3B-qat f32，555X 打开快速数学（模拟除法与开方不合格的设备） | 256 个 token 的 prefill 与之后 64 步 decode | logits 逐位相同 |
| MNN-Pocket-0.3B Q8_0，Intel UHD 630 打开快速数学 | 4 个 token 的 prefill 与之后 16 步 decode | logits 逐位相同 |
| Qwen3-0.6B Q4、Qwen3-1.7B Q4、MNN-Pocket-0.3B-qat Q4（全部矩阵为 Q4，f16 KV Cache） | 256 个 token 的 prefill 与之后 64 步 decode | logits 逐位相同 |
| MNN-Pocket-0.3B-qat Q4，Intel UHD 630（整数点积） | 64 个 token 的 prefill 与之后 16 步 decode | logits 逐位相同 |
| 合成模型（CI 中在 lavapipe 上，加上 NoContraction；另强制修正除法与开方再跑一遍） | INT8 模型：块长 32／64；bf16／f32／INT8 嵌入；Q4 模型（hidden、intermediate 不是 32 的倍数）；f32 模型；共享与不共享的 LM Head（bf16、f32、INT8、Q4）；Q/K/V 偏置；QK 归一化；两种 RoPE；每个 KV 头 2／4／8 个 Q 头；补齐的列；跨段的注意力；多批 prefill | 每一步逐位相同 |

速度（同一时段测量，机器负载 4–6.5；prefill 256 个 token，decode 64 个 token，贪心；CPU 为 nncoss-llm 的 `bench`，6 线程）：

| 模型 | CPU prefill | GPU prefill | CPU decode | GPU decode |
|---|---:|---:|---:|---:|
| Qwen3-0.6B INT8 | 287.3 | 237.0 | 30.3 | **40.0** |
| Qwen3-0.6B Q8_0 | 267.5 | 199.7 | 34.9 | 33.0 |
| MNN-Pocket-0.3B Q8_0 | 482.7 | 311.2 | 69.0 | 59.8 |

单位为 tokens/s。555X 只在 INT8 模型（bf16 LM Head）的 decode 上快于 6 核 CPU，其余都更慢。GPU 运行时 CPU 空闲。

f32 模型（2026-11-29，交替运行两轮，第二轮倒序，机器负载 2.6–7.7；两个数字分别是两轮的结果，相同时只写一个；GPU 的速度与 CPU 线程数无关，两组都测了）：

| 模型 | 设备 | prefill 6 线程 | decode 6 线程 | prefill 1 线程 | decode 1 线程 |
|---|---|---|---|---|---|
| Qwen3-0.6B f32 | CPU | 106.4 / 112.2 | 12.5 / 12.7 | 28.0 / 29.7 | 6.0 / 6.5 |
| Qwen3-0.6B f32 | GPU | **197.4 / 197.6** | **26.6** | **197.6** | **26.7 / 26.6** |
| MNN-Pocket-0.3B-qat f32 | CPU | 186.2 / 210.0 | 21.8 / 25.3 | 53.6 / 56.8 | 14.4 / 14.5 |
| MNN-Pocket-0.3B-qat f32 | GPU | **354.1 / 362.0** | **47.4 / 47.1** | **356.8 / 362.2** | **47.1 / 47.0** |

f32 模型上 555X 的 prefill 约为 6 核 CPU 的 1.8 倍，decode 约 2 倍；相对单核 CPU，prefill 6–7 倍，decode 3–4 倍。Qwen3-0.6B f32 每个 token 读约 2.4 GB 权重，GPU decode 约 63 GB/s（显存带宽约 81 GB/s），CPU 约 30 GB/s。与 INT8 模型不同，这里每个矩阵有 8–25 MB，调度的固定开销与读不满带宽的影响都小得多，接近两者带宽之比。

Windows 上的 NVIDIA 与 Intel 显卡（#21 中的机器，i7-13700H，提交 92330b4；两块显卡都启用了 NoContraction 与除法、开方的修正，MNN-Pocket-0.3B，3 轮取中位数，CPU 为此前另测的 8 线程 `bench`，单位 tokens/s）：

| 设备（驱动） | 模型 | prefill（256） | decode（64） | 与 CPU 逐位不同 |
|---|---|---:|---:|---:|
| RTX 4060 Laptop（32.0.16.1078） | Q8_0 | 2769.9 | 274.2 | 0 / 65 |
| RTX 4060 Laptop | f32 | 1640.6 | 132.7 | 0 / 65 |
| Iris Xe（31.0.101.4255） | Q8_0 | 450.4 | 65.7 | 0 / 65 |
| Iris Xe | f32 | 434.6 | 39.1 | 0 / 65 |
| CPU，8 线程 | Q8_0 | 281.2 | 40.8 | — |
| CPU，8 线程 | f32 | 255.0 | 21.3 | — |

两块显卡与 macOS 上的 555X 生成的 token 相同（`greedy_checksum` 一致，另核对了 16 个 token 的 prompt 与 16 步 decode）。`nncoss-gpu` 的 16 个测试在 RTX 4060 上全部通过；测试只选独显，Iris Xe 只核对了上面两个真实模型，没有测 64 元素一块的 INT8 与 bf16 嵌入。Windows 默认在一次提交超过 2 秒时重置显卡（TDR），这次没有发生，更大的模型或更慢的集成显卡仍可能触发。

Intel UHD Graphics 630：用浮点乘加的 GEMM 时，256 个 token 的一批 prefill 触发 macOS 的 GPU 超时（`kIOAccelCommandBufferCallbackErrorTimeout`）；改用整数点积的内核后可以运行，MNN-Pocket-0.3B Q8_0 的 logits 与 CPU 逐位相同，但很慢（prefill 19–22、decode 约 3 tokens/s），f32 模型没有测。

屏障与读回内存（12-02，555X，与之前的版本交替运行三轮，256 个 token 的 prefill 与 64 步 decode，单位 tokens/s）：调度之间的内存屏障只同步计算阶段，复制与主机访问只在用到的地方同步；读回 logits 的缓冲区放在带 CPU 缓存的内存里。两项没有分开测。

| 模型 | 之前 prefill | 现在 prefill | 之前 decode | 现在 decode |
|---|---|---|---|---|
| MNN-Pocket-0.3B Q8_0 | 334.1 / 337.9 / 325.4 | 333.9 / 334.3 / 332.7 | 54.4 / 53.6 / 53.7 | **58.3 / 59.6 / 59.1** |
| MNN-Pocket-0.3B-qat f32 | 366.6 / 375.1 / 358.4 | 374.8 / 363.6 / 355.5 | 41.2 / 41.9 / 41.4 | **43.4 / 43.5 / 43.2** |

整数点积与这两项在 Windows 上的结果（[#23](https://github.com/732857315/nncoss/issues/23)，机器与驱动同上；旧版为提交 98f6620，新版为合并后的 deb5407；MNN-Pocket-0.3B，256 个 token 的 prefill 与 64 步贪心 decode，交替运行两轮，每轮 5 次取中位数；单位 tokens/s，两个数字分别是两轮的结果，相同时只写一个；括号内为 decode 每个 token 从提交到完成的 GPU 时间，单位 ms）：

| 设备 | 模型 | 版本 | prefill | decode（GPU 时间） |
|---|---|---|---|---|
| RTX 4060 Laptop | Q8_0 | 旧版 | 2877.9 / 2924.5 | 289.0 / 256.9（2.90） |
| RTX 4060 Laptop | Q8_0 | 新版，`--no-dot` | 3003.9 / 2990.5 | 370.4 / 376.4（2.56 / 2.53） |
| RTX 4060 Laptop | Q8_0 | 新版（默认用整数点积） | **4011.9 / 3886.7** | **384.1（2.49）** |
| RTX 4060 Laptop | f32 | 旧版 | 1943.0 / 1935.3 | 131.9 / 128.4（6.52 / 6.53） |
| RTX 4060 Laptop | f32 | 新版 | 1927.8 / 1921.1 | **162.2 / 163.1（5.98 / 5.97）** |
| Iris Xe | Q8_0 | 旧版 | 517.3 / 530.5 | 72.0 / 71.9（13.12 / 13.09） |
| Iris Xe | Q8_0 | 新版，`--no-dot` | 531.6 / 527.8 | 74.5 / 74.3（13.26 / 13.27） |
| Iris Xe | Q8_0 | 新版（默认用整数点积） | **964.6 / 967.0** | **77.8 / 77.5（12.71）** |
| Iris Xe | f32 | 旧版 | 526.0 / 514.1 | 46.5 / 46.4（20.72 / 20.70） |
| Iris Xe | f32 | 新版 | 516.8 / 518.8 | 47.6 / 47.5（20.85 / 20.90） |

- 两块显卡都报告 4×8 位点积有硬件加速，默认使用。整数点积使 Q8_0 的 prefill 比 `--no-dot` 快约 32%（RTX 4060）与 82%（Iris Xe），decode 的 GPU 时间少 2%–4%。
- decode 的提升主要在 GPU 时间之外：每个 token 的墙钟时间减去 GPU 时间，旧版为 0.6–1.3 ms，新版为 0.1–0.2 ms。这部分应来自读回内存（每个 token 读 256 KB 的 logits 求 argmax），没有单独测量。RTX 4060 上屏障的改动另使 GPU 时间少 8%–12%；Iris Xe 上 `--no-dot` 与 f32 的 GPU 时间比旧版多约 1%，墙钟时间仍更短。
- 所有运行与 CPU 逐位相同，`greedy_checksum` 与 555X 相同；`nncoss-gpu` 的 17 个测试（含强制使用整数点积的测试）在 RTX 4060 上全部通过，没有跳过。没有发生 TDR。

prefill 量化内核的共享内存（12-02，555X，与之前的版本交替运行，256 个 token 的 prefill 与 64 步贪心 decode，单位 tokens/s；原因见[为什么不更快](#为什么不更快)）：

| 模型 | 之前 prefill | 现在 prefill |
|---|---|---|
| MNN-Pocket-0.3B Q8_0 | 338.2 / 335.2 / 332.4 | **394.0 / 383.2 / 380.5** |
| Qwen3-0.6B INT8 | 237.5 / 237.4 | **285.2 / 287.7** |

decode 不变，`greedy_checksum` 不变。UHD 630（整数点积）上 MNN-Pocket-0.3B Q8_0 的 prefill 从 19.5 提高到 22.0，logits 与 CPU 逐位相同。只改了 `swiglu_rows` 与 `finish_rows`，f32 模型不受影响。

Windows 上的结果（[#27](https://github.com/732857315/nncoss/issues/27)，机器与驱动同上；旧版为提交 6e2623e，新版为合并后的 f77792d；MNN-Pocket-0.3B Q8_0，256 个 token 的 prefill 与 64 步贪心 decode，交替运行两轮，每轮 5 次取中位数；单位 tokens/s，两个数字分别是两轮的结果，括号内为 decode 每个 token 的 GPU 时间，单位 ms）：

| 设备 | 版本 | prefill | decode（GPU 时间） |
|---|---|---|---|
| RTX 4060 Laptop | 旧版 | 2155.0 / 2520.7 | 261.6 / 280.5（3.24 / 3.10） |
| RTX 4060 Laptop | 新版 | 1738.3 / 2296.2 | 279.1 / 312.1（3.04 / 2.86） |
| Iris Xe | 旧版 | 355.1 / 457.1 | 72.5 / 72.7（13.13 / 13.19） |
| Iris Xe | 新版 | 519.1 / 382.8 | 75.1 / 73.1（12.88 / 12.95） |

- 所有运行与 CPU 逐位相同，`greedy_checksum` 均为 `10593632207381849321`；`nncoss-gpu` 的 7 个与 10 个测试在 RTX 4060 上全部通过，没有 TDR。
- 速度没有结论：同一版本两轮之间相差 17%–36%，不小于两个版本之间的差别。新版随后的 profile 运行中，RTX 4060 的 prefill 为 3014.9，高于上表的四个结果；Iris Xe 上的结果只有上面 #23 中同一模型与设置（964.6 / 967.0）的 37%–54%，两次测量时机器的状态不同。
- Iris Xe 的 profile 中 down_proj（含 SwiGLU 输出的量化）仍占一批 256 个 token 的 41%（89.5 ms，#23 为 91.6 ms），是 gate/up（34.8 ms）的 2.6 倍；RTX 4060 上两者为 6.6 ms 与 7.4 ms。Iris Xe 上 down_proj 慢的主要原因不是共享内存，尚未确定。

Q4 模型（12-02，555X，256 个 token 的 prefill 与 64 步贪心 decode，单位 tokens/s；GPU 为 3 次的中位数，CPU 为 nncoss-llm 的 `bench`，6 线程，1 次，没有交替运行）：

| 模型 | CPU prefill | GPU prefill | CPU decode | GPU decode |
|---|---:|---:|---:|---:|
| MNN-Pocket-0.3B-qat Q4 | 373.0 | 164.1 | 123.0 | 55.7 |
| Qwen3-0.6B Q4 | 201.6 | 86.3 | 52.0 | 37.2 |
| Qwen3-1.7B Q4 | 64.0 | 27.4 | 21.0 | 18.9 |

555X 上 Q4 都慢于 6 核 CPU：它没有整数点积指令，Q4 每字节权重的整数点积是 INT8 的两倍，用移位与乘法模拟。临时把点积换成不计算的占位运算，Qwen3-0.6B Q4 每个 token 的 GPU 时间从约 30 ms 降到约 16.5 ms，约一半花在模拟点积上。有整数点积指令的设备（RTX 4060、Iris Xe）默认用 `_dot` 内核。UHD 630 上 MNN-Pocket-0.3B-qat Q4 prefill 6.7、decode 2.6 tokens/s。

Windows 实测（12-19，[#29](https://github.com/732857315/nncoss/issues/29)，`MSI2024`，提交 `47faad7`；RTX 4060 Laptop 驱动 `610.78` / Vulkan `1.4.341`，Intel Iris Xe 驱动 `31.0.101.4255` / Vulkan `1.3.240`；256 个 token 的 prefill 与 64 步贪心 decode，3 次取中位数，`--compare` 全部 0 位差、最大相对误差 `0.00e0`，无 TDR；单位 tokens/s，括号内为 decode 单步 GPU 时间 ms）：

| 设备 | 模型 | prefill | decode（GPU 时间） |
|---|---|---:|---:|
| RTX 4060 Laptop | MNN-Pocket-0.3B-qat Q4 | 3080.5 | 445.5（2.17） |
| RTX 4060 Laptop | Qwen3-0.6B Q4 | 1551.3 | 307.2（3.10） |
| RTX 4060 Laptop | Qwen3-1.7B Q4 | 1112.4 | 170.8（5.63） |
| RTX 4060 Laptop | Qwen3-0.6B Q8_0 | 2641.5 | 233.9（4.05） |
| Iris Xe | MNN-Pocket-0.3B-qat Q4 | 1040.7 | 109.6（8.97） |
| Iris Xe | Qwen3-0.6B Q4 | 626.1 | 77.1（12.82） |
| Iris Xe | Qwen3-1.7B Q4 | 226.4 | 35.3（28.16） |
| Iris Xe | Qwen3-0.6B Q8_0 | 1120.3 | 41.4（23.95） |

- 两块显卡均报告 `与 CPU 逐位相同：true（NoContraction：true，修正除法与开方：true，整数点积：true）`，4 个 `greedy_checksum` 跨设备完全一致；RTX 4060 上 `--release` 单元测试（`NNCOSS_GPU_REQUIRED=1 -- --test-threads=1`：`nncoss-gpu` 8+14、`nncoss-nn` 10、`nncoss-diffusion` 4、`nncoss-vision` 11）全部通过。
- 在具备硬件整数点积指令的设备上，Q4 在 decode 阶段明显快于 Q8_0（RTX 4060 快 31.3%，Iris Xe 快 86.2%），但在 prefill 阶段仍慢于 Q8_0（`Qwen3-0.6B Q4` 的 `--profile` 运行测得 RTX 4060 为 `2244.9 / 317.8`，2.94 ms；Iris Xe 为 `604.2 / 76.1`，12.94 ms）。

## RTX 4060 Exact 剖析（2026-12-21，`0e51e7a`）

以下历史数据使用带 Vulkan 硬件时间戳的开发版本（`NNCOSS_GPU_PROFILE=1`）采集。当前主线已移除该临时计时路径。当时在 Windows `i7-13700H` + `NVIDIA GeForce RTX 4060 Laptop GPU`（驱动 `610.78`）实测三款视觉模型（实拍 14 颗板栗图 `微信图片_20261011121218.jpg`）：

- **冷启动误判澄清**：此前记录的 `v10-dinocrop-jepa` RTX 4060 Exact `240.2 ms` 为**首帧冷启动**（含 `82.77 MB` H2D 权重上传与 SPIR-V 管线编译）；热态实测仅 **`51.10 ms`（19.6 FPS）**，显著快于 CPU Exact（`140.5–156.6 ms`）。
- **逐帧与热点分解**（`exact_no_contract=true`, `rounding_fix=true`；括号内为占所在 flush 的 GPU 硬件时间比例）：

| 模型 | 模式 | 首帧冷态 | 热态端到端 | `Σwait` / CPU 侧 | 主要 GPU 算子热点（热态单帧 `gpu_ts`） |
|---|---|---:|---:|---:|---|
| `v10-dinocrop-jepa`（14 颗） | Exact | `147.98 ms` | `51.10 ms` | `32.43 / 18.67 ms` | `nn_gemm` `14.68 ms`（57.1% ViT）+ `nn_gemm_conv2d` `3.48 ms`、`nn_attention` `8.80 ms`（34.2% ViT，~0.16 TFLOP/s）、`nn_layer_norm` `1.37 ms`（5.3%） |
| `v10-dinocrop-jepa`（14 颗） | Approx | `128.25 ms` | `39.69 ms` | `28.27 / 11.42 ms` | `nn_gemm_fast` `13.86 ms`（仅比 Exact 快 5.9%）、`nn_attention_fast` `7.98 ms`、`nn_layer_norm_fast` `0.50 ms`（快 2.75×） |
| `v10-cnn448`（14 颗） | Exact | `95.48 ms` | `22.29 ms` | `15.13 / 7.16 ms` | 二阶段 `nn_gemm_conv2d` `9.83 ms`（91.2%，**168 次串行小调用 / 420 屏障**）+ 检测 `3.26 ms` |
| `v10-cnn448`（14 颗） | Approx | `90.14 ms` | `18.99 ms` | `14.28 / 4.71 ms` | 二阶段 `nn_gemm_conv2d_fast` `9.34 ms` + 检测 `3.17 ms` |
| `v9-rfdetr-jepa`（18 颗） | Exact | `265.40 ms` | `141.43 ms` | `~105 / ~36 ms` | `nn_attention` **共 `~54.8 ms`（主干 `34.97 ms` 73.9% + 二阶段 `19.83 ms` 39.7%）**、`nn_gemm` `36.51 ms`、`nn_layer_norm` `3.46 ms` |

- **根因结论**：Exact 的 `NoContraction` 与除法/开方修正对 `nn_gemm` 仅造成 **~5.9%** 差额；真正制约 RTX 4060 的是：① `nn_attention` 声明 `MAX_SPAN=4096` 共享内存（19 KB/wg）、无 K/V 分块共享、串行读全局 `key`；② `nn_gemm_conv2d` 在 CNN 精分类中按单果串行派发 168 次小调度；③ `nn_gemm` 采用 `64×64` 瓦片/`DEPTH=16`（约 2.5 TFLOP/s，远低于 4060 峰值）；④ `nn_layer_norm` 63/64 线程空转；⑤ GPU 路径 CPU 侧仍占 `~18.7 ms`。

### RTX 4060 Exact 0-ULP 优化前后对比（2026-12-21，`812ebed` → `3508e44`）

基于上述时间戳，本轮落地了 3 项严格 0-ULP GPU 优化（并按实测回退了跨步未合并读导致 2.28× 退步的 `nn_layer_norm_rows` 试验核）：
1. **批量二维卷积** `nn_gemm_conv2d_batch` + 显存直拼（`Array::concat` 消除中间 D2H/H2D 回读）：将 CNN 二阶段 168 次串行调度合为 12 次批量调度，二阶段 GPU 硬件耗时由 `9.83 ms` 降至 **`1.91 ms`（5.14×）**；
2. **高占用零 bank 冲突分块注意力** `nn_attention_tiled64`（128 线程 4 warp、`Q_TILE=4, K_TILE=32, KV_STRIDE=65`，总共享内存 19.67 KB < 24 KB，每 SM 常驻 2 组 = 8 warp，彻底消除 16-way 共享内存 bank 冲突）与通用 `nn_attention_tiled`（`KV_STRIDE=129`）：`v10-dinocrop-jepa` 注意力由 `8.80 ms` 降至 **`2.57 ms`（3.42×）**，`v9-rfdetr-jepa` 主干注意力由 `35.28 ms` 降至 **`9.61 ms`（3.67×）**、二阶段由 `19.83 ms` 降至 **`6.29 ms`（3.15×）**；
3. **满 warp `DEPTH=32` 线性矩阵乘** `nn_gemm` / `nn_gemm_fast`：每 warp 32 线程连续加载精确 128B 缓存行，屏障减半且仍按 `SEGMENT=256` 严格分段折叠（0-ULP），`linear_f32 105×384×384` 提速 **1.31×**。

| 模型（14 颗 / 29 颗实拍图，Exact） | 优化前 RTX 4060 P50 | 优化后 RTX 4060 P50（FPS） | 端到端提速 | 93 张全量原始 `f32` 位核对 |
|---|---:|---:|---:|---|
| `v10-cnn448`（14 颗） | `19.71 ms`（50.7 FPS） | **`9.57 ms`（104.5 FPS）** | **2.06×**（-51.5%） | 153,360 字段 / 0 位差 / 0 FTZ |
| `v10-cnn448`（29 颗） | `31.14 ms`（32.1 FPS） | **`14.28 ms`（70.0 FPS）** | **2.18×**（-54.1%） | 同上 |
| `real-v7`（14 颗 / 29 颗） | `16.47 / 28.59 ms` | **`8.63 / 13.25 ms`（115.8 / 75.5 FPS）** | **1.91× / 2.16×** | — |
| `v10-dinocrop-jepa`（14 颗） | `40.38 ms`（24.8 FPS） | **`32.55 ms`（30.7 FPS）** | **1.24×**（-19.4%） | 316,944 字段 / 0 位差 / 0 FTZ |
| `v10-dinocrop-jepa`（29 颗） | `69.44 ms`（14.4 FPS） | **`59.21 ms`（16.9 FPS）** | **1.17×**（-14.7%） | 同上 |
| `v10b-dinocrop-jepa`（14 颗 / 29 颗） | `33.47 / 65.12 ms` | **`29.03 / 55.37 ms`（34.5 / 18.1 FPS）** | **1.15× / 1.18×** | — |
| `v9-rfdetr-jepa`（14 颗，18 目标） | `141.43 ms`（7.1 FPS） | **`90.81 ms`（11.0 FPS）** | **1.56×**（-35.8%） | 452,848 字段 / 0 位差 / 0 FTZ |
| `v9-rfdetr-jepa`（29 颗，61 目标） | `280.31 ms`（3.6 FPS） | **`216.21 ms`（4.6 FPS）** | **1.30×**（-22.9%） | 同上 |

## 为什么不更快

- **每次调度的固定开销**：Metal 在 555X 上顺序执行各次调度，极小的调度每次约 8–25 µs（随 GPU 频率变化，`examples/overhead.rs`），去掉调度之间的内存屏障也一样。decode 每个 token 约 170 次调度。
- **小矩阵读不满带宽**：每个线程一行的 INT8 矩阵乘向量在 4096 × 1024（4 MB）上只有 36 GB/s，16384 × 1024 为 57 GB/s，65536 × 1024 为 76 GB/s。decode 的矩阵大多是 2–6 MB，一次调度里约有 60–70 µs 无法和读取重叠；bf16 LM Head（311 MB）达到约 72 GB/s。把整数点积换成 f32 乘加、改变访存方式都没有明显变化，瓶颈不在计算。
- **串行的小步骤**：为了逐位相同，RMSNorm 的 8 路平方和、量化时的峰值等必须按 CPU 的顺序串行执行，每次几十微秒；融合进矩阵乘向量省掉了调度，但仍在每组的开头串行执行。
- **prefill 的 GEMM 只达到 FMA 峰值的 10%–25%**：试过 4 × 4 的寄存器分块（更慢）、按存储体错开共享内存（几乎无变化）；没有 GPU 指令级的分析工具，原因未确定。
- **没有整数点积指令的设备**：每 4 个字节的点积要拆成符号扩展、4 次乘法与加法。555X 上 INT8 与 Q4 的矩阵乘都受它限制，Q4 更明显（见上）。可以像 INT8 的 prefill 那样改用 f32 乘加（部分和都是小于 2^24 的整数，结果不变），尚未实现。
- **共享内存占得多，同时驻留的组就少**：prefill 的两个量化内核原来都按整行（最多 2048 个数）声明共享内存，每组约 17 KB，而 `swiglu_rows` 每组只处理 64 个数，`finish_rows` 每组只处理一个头。Windows 的 profile 中 down_proj（含 SwiGLU 输出的量化）在 Iris Xe 上占一批 256 个 token 的 46%（91.6 ms），是乘加次数多一倍的 gate/up（34.0 ms）的 2.7 倍；在 555X 上把量化单独计时，`swiglu_rows` 约 105 ms、`finish_rows` 约 40 ms，去掉它们后 down_proj、o_proj 与 Q/K/V 的 GEMM 每次乘加的用时相近。改为按各内核最多处理的元素个数声明（`swiglu_rows` 552 字节，`finish_rows` 2208 字节）后，结果不变，prefill 在 555X 上快 13%–21%；Windows 上没有测出确定的变化，Iris Xe 的 down_proj 仍占 41%，那里另有原因（见[已验证的范围](#已验证的范围)）。decode 的矩阵乘向量每组要暂存整个输入，仍占 15–22 KB；它们每次调度只有几十个组，这次没有改，影响也没有测量。

## 其他接口与路线

- **OpenCL**：macOS 只有已弃用的 Apple OpenCL 1.2，只接受 OpenCL C 源码，不能载入 SPIR-V；同一流程改为 `spirv64` 目标即可生成支持 SPIR-V 的 OpenCL 的内核，尚未实现。
- **Metal**：目前经 MoltenVK 运行 Vulkan，没有直接生成 Metal 代码。
- **CubeCL**：曾试过用 CubeCL 0.11.4 写内核，最后改用现在的流程。它自己生成的 SPIR-V 在 MoltenVK 上编译失败（缺少 `gl_WorkGroupID` 的声明），只能经 WGSL 转换，引入约 500 个依赖，内核也要用 CubeCL 的专用写法。现在的流程只用 rustc 与 LLVM，与 nncoss 其他代码共用同一套编译器，符合 [README](../README.md#编译流水线) 中 Rust → LLVM IR → GPU 内核的设计。

`GpuModel` 的支持范围（`nncoss_gpu::supports`，超出时 `Decoder` 在 CPU 上运行，原因在 `gpu_unsupported` 中）：

- INT8 模型：投影矩阵为 INT8（块长 32 或 64），f16 KV Cache；hidden 与 q_dim ≤ 2048，补齐后的 intermediate ≤ 6144，`head_dim` 为块长的整数倍，Q 头不超过 32 个。
- Q4 模型：全部矩阵为 Q4，f16 KV Cache；hidden 与 q_dim ≤ 2048，intermediate ≤ 6144，Q 头不超过 32 个。
- f32 模型：f32 KV Cache；hidden、q_dim、intermediate 是 16 的倍数，hidden ≤ 8192。
- 嵌入为 bf16、f32、INT8 或 Q4（INT8、Q4 只用于同类模型），LM Head 为 bf16、f32、INT8 或 Q4，f32 表的列数是 16 的倍数。head_dim 为 16 的倍数、2 的幂且不超过 256。
- 稠密解码会话最多容纳 8192 个位置（`nncoss_gpu::MAX_CONTEXT`），输入和后续解码共用这一容量。实际可用长度还受模型上限、设备单个存储缓冲区上限和可用显存约束。聊天默认值仍为 4096。通用 `nn_attention` 的掩码范围限制另见上表。

采样（目前由调用方按 logits 采样）与投机解码尚未在 GPU 上实现。

## 分页 MoE 的四种执行方式

对具有分包词嵌入、原生 K 量化专家和驻留输出层的模块化模型，可以用同一份输入 ID 比较四种执行方式。下表列的是 `bench llm` 的选项。

| 选项 | CPU 上的模型计算 | GPU 上的模型计算 |
|---|---|---|
| `--device cpu` | 全部 | 无 |
| `--device hybrid` | 嵌入、前约六成完整层、选词 | 其余连续尾层、输出投影 |
| `--device gpu` | 词嵌入、初始归一化、流展开、选词 | 主干各层、路由、专家和输出投影 |
| `--device gpu --gpu-resident` | 无 | 含词嵌入、位置角、主干、路由、专家和选词 |

全 GPU 计算仍由主机加载权重、分词、提交命令和管理缓存。路由和 PLE 的索引由设备算出，主机读回索引后按需读取压缩页。受显存容量限制，权重可以在磁盘和显存之间调页。该方式要求位置角计算所需的 shaderFloat64 支持，遇到不支持的线性层或归一化回退会报错。

在 `bench llm` 中，分页专家模型默认按 1024 个 token 分块预填充，其他模块化模型按 256 个 token 分块。长提示共用同一批专家页能减少重复读取，内存有限时可减小分块。 `--prefill-chunk` 可以显式指定上限。用 `--prompt-ids` 传入相同的逗号分隔 ID，`--gen 128` 的首个 token 来自预填充，后续 127 步计入解码。历史横评使用 `total_cmp` 并列取末项，普通贪心生成使用有限值且并列取首项。对比时应固定同一规则。

`ModularSession::set_gpu_resident(true)` 在空会话上开启驻留计算。只需要贪心 ID 时再调用 `set_device_greedy(true)`，通过 `selected_token()` 取结果。需要完整 logits 时关闭设备选词。运行 [moe_modes 示例](../crates/nncoss-llm/examples/moe_modes.rs) 可分别查看预填充和解码完成的内核次数。示例的 `document` 模式从 `NNCOSS_BENCH_TEXT` 读取 UTF-8 原文，检查输入超过 4096 个 token。示例的 `cpu`、`hybrid`、`gpu-main`、`gpu` 依次对应上表。JSON 的 `execution_mode` 使用基准的设备名称，`selection` 标明选词规则。示例在设置 `NNCOSS_BENCH_TRACE` 后会把完整输入 ID 写入首行 JSON，可用于跨引擎复现。长提示中的 ID 可以还原原文，分享结果前应检查其中是否有敏感内容。

如两个引擎的贪心输出分叉，可以给示例设置 `NNCOSS_BENCH_REPLAY_IDS`，指向包含参照引擎前 N−1 个输出 ID 的 JSON 数组，N 为本轮请求输出数。示例逐步喂入这些 ID，同时独立计算每步的模型预测。结果中 `replay_input_hash` 非空表示强制回放，只能作为固定输入的解码对比，不能用作自由生成的质量或速度。

### 分层缓存与显存占用

对于分包的原生 Q4_K / Q5_K 专家，`prepare` 先上传每步都用到的投影和输出头。CPU 主算时，原生分包且输出头驻留的模型只预热连续尾层和输出头。主干激活在层间边界上传一次，专家缓存按实际卸载的层数分配。词嵌入和 PLE 大表按行加载。长提示首次预填充按专家编号组织读取批次，各页并行读取，后台线程准备下一批压缩权重，GPU 在设备内保留本批使用频率较高的页。后续分块只填空槽，不覆盖已有解码热页。同一输入的多路 K 量化投影在前向期间共用一份 Q8_K 激活。

单步解码优先使用本地显存槽。需要腾出槽位时，GPU 把解码用过的页移到非本地、主机可见的 Vulkan 内存。只在预填充中出现过的页直接淘汰，避免写回整批提示的权重。下次命中由 GPU 复制回本地槽。两级均未命中才查主机压缩页缓存，再由文件读取缺失页。设备只有统一内存堆时跳过第二级。Windows 的共享显存占用系统内存，实际物理驻留由驱动和操作系统决定。

| 环境变量 | 含义，单位为 MiB |
|---|---|
| `NNCOSS_GPU_EXPERT_CACHE_MB` | 本地专家槽上限。缺省按首个专家批次的本地堆总量减去 nncoss 已分配的设备缓冲区估算。设为 0 时不保留解码槽。 |
| `NNCOSS_GPU_SHARED_CACHE_MB` | 共享专家页上限。自动模式下按非本地堆容量按需增长。若显式指定本地上限，需同时指定共享上限才能启用共享层。设为 0 可单独比较本地缓存。 |
| `NNCOSS_EXPERT_CACHE_MB` | 主机压缩专家页缓存上限，独立于操作系统的文件缓存。 |

设备上限不包含其他进程的用量，实际分配可能更小。专家槽按层分配，先为完整的一组选中专家留出空间。示例用 `traffic_prefill` 与 `traffic_end` 的差值报告独显命中、共享命中、主机缓存命中和文件请求。共享回迁与主机上传分别计数。工作区、激活和驱动开销应另看进程的显存采样。设备工作区分配失败时先提交在途命令并释放空闲池。若本地堆重试仍失败，临时工作区可以使用共享堆，计算继续在 GPU 上进行。共享工作区不放入本地池，示例的 `workspace_spill_bytes` 记录累计分配量。

### 构建和验证 WGSL 内核

[WGSL 源码](../crates/nncoss-gpu-kernels/wgsl) 使用[独立的离线生成器](../tools/wgsl/src/main.rs)生成 SPIR-V。生成器不参与推理程序的依赖解析。运行 `cargo run --locked --manifest-path tools/wgsl/Cargo.toml` 更新内核，追加 `-- --check` 校验产物是否一致。GPU 验收工作流还会用 `spirv-val --target-env vulkan1.1` 校验每个模块。打包整数点积与兼容版本分别生成，运行时按设备能力选择。
