# 多语言精准分工架构

本文说明 `nncoss` 的**多语言精准分工架构（Polyglot Precision Division）**：围绕“跨平台可移植、极致硬件吞吐、AI 时代的代码可信度、以及 `nncoss` 自身闭环训练”四大目标，为架构每一层选择最合适的语言与验证手段，并划清严格边界。

## 一、设计原则

1. **不做单一语言教条，也不做无边界大杂烩**：每一层只固定 1 种主导语言（或受控组合），通过清晰契约衔接，禁止跨层混乱耦合。
2. **训练必须 100% 由 `nncoss` 自身承担**：严禁依赖 PyTorch / JAX / TensorFlow 等外部语言框架替代 `nncoss` 训练。无论是反向传播训练（`nncoss-nn::autograd`、`nncoss-train`、`nncoss-vision::train`，支持 CPU / Vulkan GPU / 协同卸载）还是非传统猜测式自治自我进化（`nncoss-edit evolve`），都必须由框架自身原生实现。
3. **把形式化证明用在刀刃上**：Rattle（`anthropics/rattle`）与 AnTT 机器码证明只用于“零外部依赖、零 FFI、写错即致命”的可信微核，不强行重写重度绑定 Vulkan FFI、WASM `simd128` 或 Web/TUI I/O 的主干代码。
4. **跨平台 0-ULP 一致性由中心内核传递**：先保证标量/微核逻辑的数学正确性，再由 CPU（AVX2/标量）、Vulkan GPU 与 WebAssembly（`simd128`）之间的 0-ULP 逐位对拍守住端到端正确性。

## 二、五层精准分工表

| 架构层 | 仓库目录 | 主导语言 | 核心职责与边界 | 验收与门禁 |
|---|---|---|---|---|
| **1. 形式化可信微核层** | `verified/*` ↔ `crates/nncoss-core/src/verified.rs` | **Rattle（`.rt` + `specs/*.antt` + Bazel）** | 零外部依赖、零 FFI 的高危边界与强不变式核心（状态机、二进制头防溢出、标量真值核） | `tools/check_verified_kernels.py`（CI 强制）、`#[cfg(kani)]` 证明、全量属性单测、可选 `x86-64 Linux` 原生 Rattle/Bazel 证明 |
| **2. 编译器与 GPU 算子层** | `crates/nncoss-gpuc`、`crates/nncoss-gpu-kernels` | **Rust 主前端 + 可选 C++（LLVM / MLIR）与 Slang / WGSL** | `WASM → LLVM IR`、SPIR-V/多后端 GPU 算子生成与自动融合，同时服务推理与 `nncoss` 自研 GPU 训练 | `nncoss-gpuc build --check`、`spirv-val`、CPU/GPU 0-ULP 对拍（`gpu-acceptance`） |
| **3. 跨端推理与原生训练核心层** | `crates/nncoss-{core,gpu,nn,audio,llm,vision,diffusion,tts,asr,train,edit,runtime}` | **Rust** | 五层无环统一引擎、原生 CPU/GPU 训练与 `autograd`、自治进化、C ABI（`cdylib`/`staticlib`）与 `wasm32` | `cargo clippy`（原生 + 9 个 WASM crate）、全工作区单测、`check_wasm.py` 对拍（`llm-acceptance`） |
| **4. 交互工作台前端层** | `crates/nncoss-web` | **Rust 服务端 + 零 JS 安全回退 + 可选轻量 TypeScript** | 统一多模态浏览器工作台（对话 / 视觉 / 语音 / 训练与进化 / 模型中心），默认零 JS 完整可用，按需渐进增强交互画框与标定 | 纯 Rust 集成测试 `web_ui`、同源与 CSP 安全测试 |
| **5. 辅助工具与对拍脚本层** | `tools/` | **Python** | 数据整理、外部参考对拍（如黄金 logits 校验）、文档/微核校验、`wasmtime` 宿主调用；**禁止承担框架训练** | `tools/check_docs.py`、`py_compile`、`check_wasm.py` |

## 三、Rattle 形式化可信微核双轨工作流

官方 `anthropics/rattle` 目前仅原生支持 `x86-64 Linux`（无 macOS / Windows / ARM64 / WASM 后端）。为了在享受 Rattle + AnTT 形式化契约的同时不牺牲 `nncoss` 的全平台可移植性，本仓采用参考 `rf-rattle` 思想的**双轨验证架构**：

```mermaid
flowchart LR
    RT["verified/*/src/lib.rt + specs/Lib.antt"] --> BAZEL["MODULE.bazel + BUILD.bazel"]
    BAZEL --> LINUX["x86-64 Linux 原生 Rattle / AnTT 机器码证明"]
    RT --> SYNC["nncoss-core::verified（零 unsafe Rust 镜像）"]
    SYNC --> KANI["#[cfg(kani)] 有界模型检测 + 穷举属性测试"]
    SYNC --> PROD["生产运行时：CPU / Vulkan GPU / WASM"]
```

当前已落地的 2 个真实 Rattle 可信微核（均零 `unsafe`、零 `extern` FFI、零外部依赖）：

1. **`verified/nncoss-spec-latch/`**（状态机单调性与宕机复原不变量）：
   - `LatchKernelState` / `step_latch` / `merge_archived_latch`：以定点万分比（`u16`，`0..=10_000`）刻画板栗质检状态转移，形式化声明“一旦进入 `Bad` 终态锁存，任何后续帧或归档合并都绝不回退为 `Good`，且首锁帧与由好变坏标记严格不变”。该内核已直接接入 `nncoss-vision::tracker::QualityVerdict`。
   - `RecoveryRing` / `commit_generation` / `rollback_to_safe_point`：刻画 `nncoss-edit::evolve` 的类人脑宕机复原不变量，证明任意一代失败回滚总能落回有效 `Anchor` 或非退化 `Champion`，且初始健康锚点永不可篡改。
2. **`verified/nncoss-spec-pkg/`**（二进制模型包与 GGUF 防溢出边界校验）：
   - `validate_span`、`validate_tensor_bytes`、`checked_align_up`：以 `#[total]` + `#[never_panics]` 证明对任意 64 位恶意偏移/长度输入绝不触发 `u64` 回绕溢出、越界或 OOM 预算穿透。`validate_span` 已直接接入 `nncoss-core::storage::check_range`（统一守护 `.nncoss` 与 GGUF 随机读边界）。

在任何平台上运行：

```bash
python3 tools/check_verified_kernels.py
cargo test -p nncoss-core verified
```

若本机或远端节点为已安装 `anthropics/rattle` 与 Bazel 的 `x86-64 Linux`，可直接对 `verified/nncoss-spec-latch` 或 `verified/nncoss-spec-pkg` 执行 `bazel test //...` 进行原生 AnTT 机器码证明；也可配合 `rustflows rattle verify --remote <Linux节点>` 跨机送证。

## 四、`nncoss` 原生训练与 GPU 编译器演进

- **统一原生训练**：`nncoss-train`（LLM SFT / LoRA / DPO）与 `nncoss-vision`（两阶段高分视觉级联训练）均通过 `nncoss_nn::gemm::{forward, backward_input, backward_weight}` 与 `nncoss_nn::gemm::with_device` 接入统一设备抽象（`--device cpu|gpu|hybrid`），在不引入外部训练框架的前提下享受与推理同源的 0-ULP Vulkan GPU 矩阵乘加速。
- **GPU 编译器演进（规划）**：现有 `nncoss-gpuc` + 115 个 SPIR-V 内核（110 个严格 0-ULP 基线 + 5 个 `--approximate` 快速核）保持稳定；后续新增多后端（CUDA PTX / Metal MSL / 自动算子融合）时，允许在 `nncoss-gpuc` 下新增可选 C++（LLVM / MLIR）或 Slang/WGSL 算子编译路径，统一以“标量参考 + 0-ULP 对拍 + CI 校验”为准入标准。
- **相关文档**：开发约定见 [AGENTS.md](../AGENTS.md)，决策与实测演进见 [决策记录](decisions.md)，GPU 后端与精度契约见 [GPU 说明](gpu.md)，CI 门禁见 [CI/CD 验收](ci.md)。
