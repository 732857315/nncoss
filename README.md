<div align="center">

# 吻灵枢 · nncoss

**基于 WebAssembly，面向任意平台，支持任意语言调用与扩展的神经网络框架**

A WebAssembly-based neural network framework for any platform and language, with LLVM-powered native compilation

*吻灵枢，一点通。*

![status](https://img.shields.io/badge/status-pre--alpha-orange)
![compiler](https://img.shields.io/badge/compiler-LLVM-262d3a)
![deployment](https://img.shields.io/badge/deployment-WASM%20%2B%20native-654ff0)
![interface](https://img.shields.io/badge/interface-language%20neutral-dea584)

[快速开始](#快速开始) · [项目定位](#项目定位) · [编译流水线](#编译流水线) · [多语言调用](#多语言调用) · [扩展机制](#扩展机制) · [使用流程草案](#使用流程草案) · [引擎](#引擎) · [训练](#训练) · [推理](#推理) · [WASM LLM 原型](#wasm-llm-推理原型) · [知识库与权重改写](#知识库与权重改写实验) · [模型迁移](#模型迁移) · [路线图](#路线图)

</div>

---

吻灵枢（nncoss）是一个**基于 WebAssembly、以 LLVM 为编译基础、面向任意平台的神经网络框架**。它支持 **WASM 与原生二进制**两种部署形式，通过语言无关的接口，让任何语言都能调用框架并扩展其能力，覆盖引擎、训练、推理、示例模型与模型迁移。

WASM 承载可移植的计算与扩展模块；LLVM 负责优化与目标代码生成。同一模块既可以交给兼容的 WASM 运行环境执行，也可以提前编译为目标平台的可执行文件、动态库或静态库。应用与扩展通过统一协议接入，具体平台由运行时和宿主适配层连接。

「枢」是门轴，也是中枢。吻灵枢想做模型的枢纽：外部模型迁移进来，自己的模型训练出来，最终都能部署出去；同时保持克制，只接管你不想写的部分，点到为止。

> **项目状态**：当前仓库包含设计文档、验收工具、零依赖底座 `nncoss-core`、统一因果语言模型引擎 `nncoss-llm`（含稠密快路径、分片 GGUF 与 Qwen4-MoE 模块化路径），以及基于它们的统一多模态浏览器工作台 `nncoss-web`（`nncoss Studio`）、文本转语音 `nncoss-tts`、语音识别 `nncoss-asr`、实时视觉质检 `nncoss-vision`、外部知识库 `nncoss-knowledge` 与权重改写工具 `nncoss-edit`；`nncoss-runtime` 让这些模型经同一个接口在命令行、原生 C ABI 与 WASM 上运行。公开模型与训练数据属于本地实验产物，未纳入 CI 模型验收。除[快速开始](#快速开始)、[WASM LLM 原型](#wasm-llm-推理原型)与[知识库与权重改写实验](#知识库与权重改写实验)明确列出的能力外，下文 API、平台与命令仍为设计目标或使用草案。长期性能目标与跨平台矩阵见[长期性能目标](docs/performance-goals.md)。
>
> **当前状态**：已完成 `nncoss-core → nncoss-gpu → nncoss-nn → nncoss-llm → 上层 crate` 五层无环架构（19 个 crate，含统一插件宿主 `nncoss-plugin`）与 2 个 Rattle 形式化可信微核（`verified/`）：支持 f32／INT8（块 32／64）／Q4／分片 GGUF／Qwen4-MoE 统一因果语言模型、Qwen3-TTS、Qwen3-ASR、实时视觉质检与多目标追踪（[nncoss-vision](docs/vision.md)）、统一配置驱动的扩散／流匹配引擎（`nncoss-diffusion`，DiT + Flow-Matching + 2D VAE，已注册为 `nncoss-runtime` 的 `kind = "diffusion"`）、[可扩展插件系统](docs/plugins.md)（支持静态 Rust、版本化 C ABI 原生动态库 `.dll`/`.dylib`/`.so` 与受燃料／内存双约束的 `wasmi` WASM 沙箱插件，含独立板栗质检业务插件 `plugins/chestnut-quality`、本地 `nncoss plugin` 管理、Studio `/plugins` 零 JS 页面与 `--no-default-features` 静态精简构建）、128 个纯 Rust 编译的 Vulkan SPIR-V GPU 内核（120 个严格 0-ULP 基线 + 8 个 `--approximate` 硬件 FMA 与并行树状归约快速路径；含原生 `Q4_K`/`Q5_K`/`Q6_K`、`nn_deltanet_step`、视觉批卷积/零冲突平铺注意力/池化/GroupNorm，以及无整数点积设备 Q4 与 INT8 0-ULP 逐位一致的 f32 FMA 点积）、`nncoss-gpuc wasm` 标量数值核 WebAssembly → LLVM IR 编译器前端、通用反向自动微分（`nncoss-nn::autograd`，含 `Sgd` 与 `AdamW`）、CPU/GPU 训练与 DPO 偏好对齐（`nncoss-train`，含全参数与 LoRA DPO）、非传统训练猜测式自治自我进化引擎（`nncoss evolve` / `nncoss-edit evolve`，支持 `mutate` / `self` / `external` 提案器、文本探针、`perturb` 细粒度扰动与宕机自动复原锚点环）、纯 Rust ONNX 解析器（`nncoss-nn::onnx`，当前仅解析/检查结构，尚不执行前向推理）、受控 AI 浏览器交互工具与零 JS 多模态网页工作台（`nncoss-web`，含 `/` 对话、`/vision` 视觉、`/audio` 语音、`/train` 训练与进化、`/models` 模型中心、`/plugins` 插件中心）。完整 arbitrary-WASM/SIMD/GC/线程 AOT 编译器、OpenCL／原生 CUDA／原生 Metal 后端、真实 Z-Image／Qwen-Image／视频大模型权重对拍仍为规划或进行中。

## 快速开始

如需试用[纯编码器中英文文字对话](docs/encoder.md)，从仓库根目录执行 `cargo run --release -p nncoss-cli -- chat --encoder`，可直接使用仓库内的配置。默认从外部对话经历组合应答，可用 `/teach` 示范、`/choices` 查看候选、`/self` 探索。加 `--phones` 可查看双方的读音，`--structured` 可切回规则问答。

本段只介绍当前可运行的 LLM 原型。需要 Rust 1.88+、Python 3.11（本机验证版本）以及对应平台的 C/C++ 构建工具；使用 `modelbook/` 中的 Git LFS 资料时另需 Git LFS，仅下载并运行下列模型不需要。x86_64 原生目标在检测到 AVX2 时启用向量化与线程池，`wasm32-unknown-unknown` 默认启用 WASM SIMD128（与标量参考逐位一致），其他原生架构使用标量路径。以下以 `python3` 指向 Python 3.11 为例；在启用 PEP 668 或不允许向环境安装包的系统上，先执行 `python3.11 -m venv tmp/infer-env`，并用 `tmp/infer-env/bin/python` 替代后续命令中的 `python3`。

```bash
git clone https://github.com/732857315/nncoss && cd nncoss
cargo build --release
rustup target add wasm32-unknown-unknown
cargo build -p nncoss-runtime --release --target wasm32-unknown-unknown
python3 -m pip install huggingface_hub==0.36.2 wasmtime==50.0.1
```

下载已发布的 Qwen3-0.6B 校准蒸馏 Q4，不必先在本地执行量化。nncoss 的模型都是模型包（`.nncoss`，[格式](docs/format.md)）：一个文件装着模型运行所需的全部内容，对话模型的包里就有分词器：

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-Qwen3-0.6B', local_dir='model/Qwen3-0.6B', allow_patterns=['qwen3-0.6b-q4.nncoss'])"
```

统一命令 `nncoss`（原生后端，流式输出）：

```bash
target/release/nncoss chat --prompt "用一句话介绍 WebAssembly"   # 回答一次
target/release/nncoss chat                                       # 交互对话
target/release/nncoss tui                                        # 全屏终端界面
target/release/nncoss web                                        # 统一多模态浏览器工作台（对话 / 视觉质检 / 语音 / 训练与进化 / 模型中心，单端口）
target/release/nncoss models                                     # 列出本地的模型
target/release/nncoss tts --play "你好"                          # 文本转语音（先下载语音模型，见下文）
target/release/nncoss asr 录音.m4a                                # 语音识别（先下载识别模型，见下文）
target/release/nncoss vision --image 板栗.jpg --mm-per-px 0.15    # 实时视觉质检、追踪锁定与体积重量估算（亦支持 train / verify / --camera / --mjpeg-url / --dir）
target/release/nncoss evolve --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --probes tmp/probes.jsonl --proposer self --out tmp/evolved.nncoss  # 非传统训练自治自我进化
target/release/nncoss pack model/Qwen3-ASR-0.6B                  # 把 HF 目录、GGUF 或 ncnn 目录打包成 .nncoss（支持 q4/GPTQ）
target/release/nncoss verify inspect 模型.nncoss                  # 检查模型包清单与 SHA-256（亦支持 verify q4 / chunked）
target/release/nncoss plugin list                                # 查看与管理本地受信任外部插件（原生 DLL/.dylib/.so 与 WASM 沙箱）
target/release/nncoss run --model 模型.nncoss '{"prompt": "你好"}'  # 任意模型包与外部插件任务的统一接口，见下文
```

WASM／wasmtime 单次推理（薄 Python `wasmtime` 辅助宿主，直接加载统一 `nncoss_runtime.wasm`）：

```bash
python3 tools/check_wasm.py run \
  --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss \
  --prompt "用一句话介绍 WebAssembly"
```

`tools/check_wasm.py` 是薄辅助宿主脚本，不是独立的 Python 绑定；更多参数见[命令行对话](#命令行对话原生与-wasm)。本地 Web 界面使用原生后端：

```bash
target/release/nncoss-web
```

随后打开 `http://127.0.0.1:8765/`（单端口统一工作台：`/` 智能对话、`/vision` 视觉质检、`/audio` 语音工作台、`/train` 训练与进化、`/models` 模型中心，100% 纯 Rust + HTML5 + CSS3，零 JavaScript）。school-r1 模型、其他已发布模型及其训练数据集的下载方法见[模型说明](docs/models.md#已发布模型与数据集)；需要从头下载基座权重、导出或校准时，也在该文中给出。当前没有浏览器 JavaScript WASM 宿主，WASM 推理通过 Python `wasmtime` 辅助宿主执行。

## 项目定位

| 核心目标 | 设计方式 |
|----------|----------|
| 任意平台运行 | 以 WASM 为可移植核心，平台可通过兼容的 WASM 运行环境或 LLVM 原生编译与宿主适配接入 |
| WASM 与原生二进制 | 分发 `.wasm`，或针对目标操作系统与架构产出可执行文件、动态库、静态库 |
| 编译基于 LLVM | 框架编译器负责 WASM 与模型语义的转换，LLVM 负责优化和目标代码生成，LLD 负责链接 |
| 任意语言调用与扩展 | 提供 WASM 接口、原生 C ABI 与宿主桥接，支持外部算子、模型组件及运行时扩展 |

“任意平台”是可移植性的设计目标：每个平台需满足模块声明的 WASM 特性与资源要求，或具备相应的 LLVM 目标、链接环境和平台适配。CPU 路径提供基础计算能力，SIMD、多线程与 GPU 作为可选加速能力。

**仓库采用按层精准分工的多语言架构**：Rust 承担跨端推理、原生训练与 ABI 核心，Rattle（`verified/`）承担零 FFI 形式化可信微核，C++（LLVM/MLIR）与 Slang/WGSL 作为可选 GPU 编译器与多后端算子扩展，Python 仅用于数据与验证辅助脚本（严禁外部语言承担模型训练），工作台默认零 JS 并允许按需渐进增强 TypeScript。具体约定见[多语言精准分工架构](docs/polyglot.md)、[参与贡献](#参与贡献)与 [AGENTS.md](AGENTS.md)。

## 核心模块

| 模块 | 规划职责 | 规划能力 |
|------|----------|----------|
| [引擎](#引擎) | 一切计算的地基 | 张量、可移植算子内核、反向自动微分、CPU / GPU 调度 |
| [训练](#训练) | 把模型训出来 | 层与损失、优化器与学习率调度、Trainer、回调与断点、浏览器内微调 |
| [推理](#推理) | 把模型跑得又快又省 | 图优化与算子融合、整模型编译为 WASM、INT8 量化、KV Cache、多端接口 |
| [示例模型](#示例模型) | 开箱即用的参考实现 | MLP、LeNet-5、ResNet、Transformer、Tiny GPT、BERT，训练与推理俱全 |
| [模型迁移](#模型迁移) | 把外部模型接进来 | PyTorch / ONNX / Hugging Face 导入，键名映射、布局转换、数值校验 |

五个模块共用基于 LLVM 的[编译流水线](#编译流水线)，并通过[多语言接口](#多语言调用)与[扩展机制](#扩展机制)开放能力。引擎是地基，训练与推理构建其上；模型迁移负责接入外部模型，支持范围内的模型可继续训练或直接推理。

## 编译流水线

WASM 是统一的可移植分发格式；LLVM IR 是编译器内部用于优化与生成目标代码的表示。AI 编写的框架实现与扩展使用 Rust，人类贡献可使用 C/C++ 等语言，符合接口约定的外部 WASM 模块也可接入：

```text
框架源码与内置算子（AI：Rust；人类：Rust / C / C++ 等）
   │  rustc / Clang 等语言前端 + LLVM + LLD
   ▼
WASM 模块 ◀── 符合接口约定的外部 WASM 扩展
   │
   ├──▶ WASM 执行路径：兼容的浏览器或运行时 + 宿主适配
   │
   └──▶ nncoss-compiler：校验与转换 → LLVM IR → 目标代码
           ├── CPU：链接运行支持与宿主适配 → 可执行文件 / 动态库 / 静态库
           └── GPU：符合内核约束的计算部分 → NVPTX / AMDGPU / SPIR-V
```

- **生成 WASM**：Rust 实现通过 rustc 的 LLVM 后端编译，人类编写的 C/C++ 可通过 Clang 等工具链接入。语言前端负责语言语义，LLVM 与 LLD 负责优化、代码生成与链接。
- **WASM 执行**：宿主通过兼容的 WASM 运行环境实例化模块，并提供所需的导入接口。文件、网络、日志和线程等能力由宿主适配层提供；浏览器适配与 WASI 适配分别实现这些约定。Rust 标准库在目标上的可用范围参见 [Rust WASM 目标说明](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-unknown.html)。
- **原生二进制**：`nncoss-compiler` 将受支持的 WASM 转换为 LLVM IR，针对目标操作系统、架构和 CPU 特性生成机器码，再链接必要的运行支持。AOT 部署目标是不要求用户另行安装 LLVM 或通用 WASM 虚拟机；按需编译与动态加载未经 AOT 的 WASM 模块则需要额外的编译或执行组件。
- **GPU 加速**：编译器识别满足内核协议的计算部分，再交给 LLVM 的 GPU 后端。协议需定义线程索引、地址空间、共享内存、同步与可用操作；模型控制逻辑和设备调度保留在宿主侧。未满足约束的操作应使用已声明的 CPU 实现或报告不支持。后端约束可参考 [LLVM NVPTX 文档](https://llvm.org/docs/NVPTXUsage.html)。
- **依赖边界**：内置计算路径以 Rust 实现为基础，编译器依赖 LLVM 开发库，GPU 后端依赖对应驱动。人类贡献的其他语言实现需声明自身工具链与运行依赖，并遵守相同接口协议。

仓库的 `.cargo/config.toml` 已为 `wasm32-unknown-unknown` 默认启用 `+simd128`；下面给出配合 LTO 裁剪发布体积的配置草案。发布时需分别提供基础与加速配置，并声明所需 WASM 特性；原生编译器与各宿主适配另行构建：

```toml
# .cargo/config.toml（仅示例；仓库实际还包含 --cfg getrandom_backend="custom"，且原生 release 保留 unwind 以支持 C ABI 捕获 panic 返回 -99）
[target.wasm32-unknown-unknown]
rustflags = ["-C", "target-feature=+simd128", "--cfg", "getrandom_backend=\"custom\""]

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
```

> Apple GPU（Metal）与浏览器 WebGPU 的适配列为探索方向；初期在这些环境使用 CPU 路径。具体平台能力以[运行目标](#运行目标)与验收结果为准。

## 多语言调用

框架的张量计算、训练、推理、模型加载与扩展注册都通过版本化接口开放。Rust API 与其他语言绑定共享同一套底层能力；语言绑定负责参数转换、资源管理和错误映射。

| 接入方式 | 调用方举例 | 部署形式 |
|----------|------------|----------|
| WASM 导入与导出接口 | JavaScript / TypeScript，以及可嵌入 WASM 运行时的语言 | `.wasm` + 宿主适配 |
| 原生 C ABI | C/C++、Rust、Python、Go、Java / Kotlin、C#、Swift 等具备相应 FFI 或桥接的语言 | 动态库或静态库 + 语言绑定 |
| 宿主桥接 | 需要自身解释器、虚拟机或专用调用协议的语言 | 由宿主适配层连接框架与该语言的运行环境 |

统一接口需要明确以下约定：

- **版本与能力**：调用前协商 ABI 版本，查询可用设备、算子、数据类型及可选功能。
- **张量与资源**：用不透明句柄表示会话、张量与模型，定义形状、数据类型、布局、设备、所有权及释放方式；跨设备或跨模块传递时明确是否复制数据。
- **内存边界**：WASM 接口使用模块线性内存中的偏移与长度；原生 C ABI 使用本机指针或句柄。两者共享操作语义，各自遵守对应的内存约定。
- **错误与调用行为**：以状态码和可读取的消息报告错误，并定义同步、异步、线程安全与回调生命周期。Rust 绑定映射为 `Result`，其他绑定按语言习惯处理。

C ABI 入口由 Rust 实现。其他语言的 SDK、绑定与示例由人类维护；AI 按[多语言精准分工架构](docs/polyglot.md)维护各层代码、Python 验证辅助脚本、接口文档和非程序配置。各语言的现成绑定将分批提供，接入新语言可以围绕统一接口实现。

## 扩展机制

扩展点覆盖自定义算子及梯度、模型组件、损失与优化器、数据源、前后处理和训练回调；设备后端通过运行时扩展接口接入。

| 扩展形式 | 编写与接入方式 | 可移植范围 |
|----------|----------------|------------|
| WASM 扩展 | 将扩展编译为符合 nncoss 协议的 WASM 模块，声明入口与所需宿主能力 | 在满足模块特性与导入要求的宿主运行，也可纳入原生 AOT 编译 |
| 原生扩展 | 通过 C ABI 注册算子、回调或设备后端，可作为原生库链接或加载 | 按操作系统、架构及 ABI 构建对应产物 |
| 宿主语言扩展 | 人类使用 Python、JavaScript 等语言编写回调，由宿主桥接注册 | 在相应语言运行环境中执行；分发时需携带该运行依赖 |

每个扩展需声明名称与版本、接口版本、输入输出约束、支持设备和所需能力。训练用算子需提供反向计算或由可微分的基础算子组合；只有前向实现的算子标记为仅用于推理。注册时校验协议和能力，在执行前校验张量约束。

WASM 扩展的 CPU 可移植性与 GPU 内核兼容性分别声明。GPU 编译需满足[编译流水线](#编译流水线)中的内核约束；依赖宿主解释器或回调的扩展在对应宿主执行。

AI 编写的跨端推理与原生训练扩展使用 Rust，形式化可信微核（`verified/`）使用 Rattle，可选 GPU 编译器扩展允许 C++（LLVM/MLIR）与 Slang/WGSL（详见 [AGENTS.md](AGENTS.md)）。人类可以选择 C/C++ 或其他语言，按上述任一路径接入。

## 使用流程草案

> 以下是实现完成后的预期使用流程，用于说明设计目标；当前命令与示例尚不可运行，仓库地址为占位符。

开发 Rust 实现需要 Rust 1.88+（edition 2024）；构建 `nncoss-compiler` 另需兼容版本的 LLVM 开发库（初步以 LLVM 20+ 为基础，具体版本随原型验证固定）。使用预编译 WASM 或原生库的应用只需对应运行环境和语言绑定。以下 Rust 与浏览器示例展示预期开发流程，浏览器示例另需 Node.js：

```bash
rustup target add wasm32-unknown-unknown
```

跑一个示例模型：

```bash
git clone <仓库地址> nncoss && cd nncoss

# 训练：MNIST 手写数字识别（内核由 LLVM 从 WASM 编译为本机代码）
cargo run --release --example mnist -- train

# 推理：识别一张图片
cargo run --release --example mnist -- infer digit.png

# 浏览器：同一个模型跑在网页里
cd examples/web-mnist && npm install && npm run dev
```

Rust 依赖配置草案（仓库实现就绪后可使用，当前尚未发布到 crates.io / npm）：

```toml
[dependencies]
nncoss = { git = "<仓库地址>" }
```

## 引擎

引擎规划提供张量计算与自动微分，目标是在 WASM、原生 CPU 与支持的 GPU 后端保持算子语义一致，并按数据类型与运算定义数值误差容限。其余模块及各语言接口都规划构建于此。

- **张量**：f32 / f16 / bf16 / i8 等数据类型；步长视图、广播与切片，转置等视图变换零拷贝。
- **算子内核**：AI 使用 Rust 编写，人类可用其他语言通过扩展协议提供实现。基础路径提供标量实现，WASM SIMD 与原生向量化是可选优化；原生 AOT 根据目标优化，具体向量宽度与性能以生成代码和基准验证。符合 GPU 内核约束的实现可映射为并行线程。各后端均与标量参考实现对拍测试。
- **自动微分**：反向模式、动态建图（define-by-run），内置数值梯度检查。
- **调度**：CPU 上多线程并行（原生线程 / Web Worker），GPU 上按网格与工作组并行；张量内存由引擎统一分配与复用。

内核长这样：

```rust
use nncoss::kernel::prelude::*;

/// 逐元素 ReLU：每个线程处理一个元素
#[kernel]
pub fn relu(x: &[f32], y: &mut [f32]) {
    let i = global_id(0);
    if i < x.len() {
        y[i] = x[i].max(0.0);
    }
}
```

上述 `#[kernel]` 的设计需由启动包装层校验输入输出长度等约束；内核协议负责描述线程索引及设备能力。

内核之上，是张量接口。下面使用 Rust 展示 API，其他语言通过绑定访问相同操作：

```rust
use nncoss::prelude::*;

let device = Device::auto(); // 优先选择已支持的加速设备，否则用 CPU
let x = Tensor::randn([64, 784], &device)?;
let w = Tensor::randn([784, 10], &device)?.requires_grad();

let loss = x.matmul(&w)?.relu()?.mean()?;
let grads = loss.backward()?;
assert_eq!(grads[&w].dims(), [784, 10]);
```

## 训练

训练模块规划包括以下能力：

- **层与模型**：Linear、Conv2d、BatchNorm / LayerNorm、Embedding、多头注意力等；`#[derive(Module)]` 自动收集参数，一行保存与加载。
- **损失与优化器**：交叉熵、MSE 等损失；SGD、Adam、AdamW；Warmup、余弦退火等学习率调度。
- **Trainer**：训练 / 验证循环、指标、早停、断点续训、梯度累积与裁剪，进度与日志开箱即用。
- **端侧训练**：同一套训练代码可以编译到 WASM，直接在浏览器或设备上微调，数据不出端。

定义模型：

```rust
use nncoss::prelude::*;

#[derive(Module)]
pub struct Mlp {
    fc1: nn::Linear,
    fc2: nn::Linear,
}

impl Mlp {
    pub fn new(device: &Device) -> nncoss::Result<Self> {
        let fc1 = nn::Linear::new(28 * 28, 256, device)?;
        let fc2 = nn::Linear::new(256, 10, device)?;
        Ok(Self { fc1, fc2 })
    }
}

impl Forward for Mlp {
    fn forward(&self, x: &Tensor) -> nncoss::Result<Tensor> {
        let h = self.fc1.forward(&x.flatten_from(1)?)?.relu()?;
        self.fc2.forward(&h)
    }
}
```

训练它：

```rust
fn main() -> nncoss::Result<()> {
    let device = Device::auto();
    let (train_set, val_set) = data::mnist("data")?.shuffled(42).split_at(55_000);

    let mut trainer = Trainer::new(Mlp::new(&device)?)
        .loss(loss::cross_entropy)
        .optimizer(optim::AdamW::new(1e-3))
        .metric(metrics::Accuracy)
        .callback(callbacks::EarlyStopping::new("val/loss").patience(3))
        .batch_size(128)
        .epochs(10);

    trainer.fit(&train_set, &val_set)?;  // 进度条、断点、日志全自动
    trainer.save("mnist.safetensors")?;  // 权重：可继续训练，或由 Rust / WASM 加载
    trainer.export_onnx("mnist.onnx")?;  // 计算图 + 权重：交给推理与整模型编译
    Ok(())
}
```

输出示意：

```text
nncoss 0.1.0 · device=cuda:0 (sm_89) · params=203.5K
内核已由 LLVM 从 WASM 编译为 PTX（sm_89，命中缓存）
epoch 1/10 ━━━━━━━━━━━━━━━━━━━━ 430/430 · loss 0.3121 · val/loss 0.1547 · val/accuracy 0.9541
epoch 2/10 ━━━━━━━━━━━━━━━━━━━━ 430/430 · loss 0.1283 · val/loss 0.1036 · val/accuracy 0.9689
...
epoch 9/10 ━━━━━━━━━━━━━━━━━━━━ 430/430 · loss 0.0214 · val/loss 0.0763 · val/accuracy 0.9784
✓ 已收敛：早停于 epoch 9，最佳 val/loss 0.0698（epoch 6）
  梯度下降千万次，终于收敛于你。
```

多任务、GAN 等非标准流程，覆写 `Trainer` 的 `training_step` 即可；也可以完全手写训练循环，只复用优化器与自动微分。

## 推理

推理模块规划包括以下能力：

- **图捕获与优化**：把模型前向捕获为静态计算图，做常量折叠、算子融合（如 Conv + BN + ReLU）与死代码消除。
- **整模型编译**：将优化后的计算图、权重与所需内核打包为 WASM；再按部署需要通过 LLVM 编译为目标平台的原生二进制。GPU 路径编译符合约束的内核，并保留 CPU 侧的模型控制与设备调度。
- **内存规划**：按张量生命周期复用缓冲区，压低峰值内存——这对内存受限的 WASM 尤其重要。
- **量化与半精度**：INT8 权重量化；GPU 上可用 f16。
- **生成式推理**：KV Cache 与贪心、Top-k、Top-p 等采样策略，服务 GPT 类模型。
- **多端接口**：Rust 推理会话、WASM 接口与原生 C ABI 共享模型和张量约定。JavaScript / TypeScript、Python、C/C++ 及其他语言通过对应绑定或宿主桥接使用，详见[多语言调用](#多语言调用)。

部署产物按用途选择：

| 产物 | 使用方式 |
|------|----------|
| `.wasm` 模块 | 由兼容运行环境加载，宿主提供模块声明的导入接口 |
| 原生可执行文件 | 将模型与运行支持编译、链接为目标平台程序，按约定的输入输出方式运行 |
| 动态库（`.so` / `.dylib` / `.dll`） | 由各语言通过原生 C ABI 加载与调用 |
| 静态库（`.a` / `.lib`） | 链接进宿主应用，通过原生 C ABI 调用 |

原生产物分别针对操作系统、架构和 ABI 构建。模型包需记录接口版本、输入输出描述、权重及扩展依赖，供 WASM 与原生路径共同校验。

整模型编译命令草案（CLI 尚未发布；原生产物类型的选择参数待实现时固定，GPU 目标表示设备内核的编译）：

```bash
cargo install nncoss-cli

# 1. 计算图与用到的内核编译为一个 WASM（LLVM 生成并优化）
nncoss build mnist.onnx -o mnist.wasm

# 2. 同一个 WASM，按目标硬件再由 LLVM 编译
nncoss compile mnist.wasm --target x86_64-v3    # AVX2 CPU
nncoss compile mnist.wasm --target cuda:sm_89   # NVIDIA GPU
```

Rust：

```rust
use nncoss::prelude::*;
use nncoss::infer::{Optimize, Quantize, Session};

let session = Session::builder()
    .device(Device::auto())
    .optimize(Optimize::Full)  // 常量折叠、算子融合、内存复用
    .quantize(Quantize::Int8)  // 可选
    .load("mnist.onnx")?;      // 也可加载 nncoss build 产出的 .wasm，或用 Session::from_module 捕获 Rust 模型

let x = Tensor::from_slice(&pixels, [1, 1, 28, 28], session.device())?;
let digit = session.run(&x)?.argmax()?;
```

浏览器（现有 TypeScript 接口示意，相关代码由人类维护）：

```ts
import { init, Model, Tensor } from "nncoss";

await init(); // 加载引擎 WASM（C ABI + 手写 TypeScript 封装）

const model = await Model.load("/models/mnist.wasm"); // nncoss build 的产物，也可直接加载 .onnx
const pixels = new Float32Array(28 * 28); // 例如从 <canvas> 读取并归一化到 [0, 1]
const logits = await model.run(Tensor.from(pixels, [1, 1, 28, 28]));

console.log("识别结果：", logits.argmax());
```

浏览器首个验收路径使用预编译的 `.wasm`；示例中直接加载 `.onnx` 的能力需另行实现图解析与执行，再纳入支持清单。

需要自定义前后处理（分词、采样等）时，可将 Rust 或人类编写的其他语言实现接入为 WASM 扩展、原生扩展或宿主回调。规划中的 `examples/web-poetry` 将展示模型与前后处理的组合部署。

## WASM LLM 推理原型

`crates/nncoss-llm` 最初参考了 [ncnn 的 KV Cache 设计](https://github.com/Tencent/ncnn/wiki/kvcache)与 [ncnn_llm](https://github.com/futz12/ncnn_llm) 的嵌入／decoder／LM Head 拆分方式，现已完全采用原生 Rust 实现（不以 ncnn 作为默认后端，见[原生实现与对照基准](#原生实现与对照基准)）。标量路径作为参考与回退后端，x86_64 原生目标在检测到 AVX2 时启用向量化内核与线程池，`wasm32-unknown-unknown` 启用逐位一致的 WASM SIMD128 内核，Vulkan GPU 经 `nncoss-gpu` 运行并支持 `--hybrid` CPU+GPU 协同模式；现有 `.wasm` 与原生制品均不包含外部推理框架。

### 已实现范围

| 能力 | 当前实现 |
|------|----------|
| 模型结构 | 单 batch 因果语言模型：标准稠密架构（Llama／Qwen2／Qwen3／Mistral，RMSNorm、RoPE、GQA、SwiGLU、可选 QKV bias、QK norm、绑定或独立 LM Head）与混合／MoE 架构（Qwen4-MoE：`GatedDeltaNet`、`QsaAttention`、`SparseMoe`、`HyperConnection`、`NgramPle`） |
| 数值与算子 | f32、INT8（块长 32／64）、Q4、bf16 与纯 Rust 分片 GGUF（15 种 GGML 量化，含 `Q4_K`/`Q5_K`/`Q6_K` AVX2+F16C 融合核与 4 KiB 连续专家页 LRU 分页）；x86_64 AVX2、WASM SIMD128、Vulkan GPU 与标量路径逐位一致；RoPE 与数学函数统一在零依赖 `nncoss-core` 中实现 |
| 会话 | 多 token prefill、单 token decode、KV Cache 几何增长与容量复用、reset、EOS 停止 |
| 采样 | 贪心、temperature、top-k、top-p；可复现的 SplitMix64 随机序列 |
| 调用接口 | Rust API 与版本为 1 的 WASM／原生 C ABI；模型可整块从内存加载，或按声明的总长度分块流式加载；会话独立持有权重生命周期 |
| 验证 | 原生单元测试；手算 RoPE 旋转（两种布局、多频率）与 GQA 头映射；增量解码与无缓存参考前向在多层 GQA 模型的绑定／独立 LM Head、QKV bias、QK norm 与 RoPE 布局全部组合上对拍；分块加载在全部特性组合、每个二分切点与每个截断长度上与整块加载对拍；同一 tiny decoder 夹具的原生／WASM 数值与错误路径对拍 |

CI 验收覆盖仓库生成的 tiny decoder 和 6 个 Hugging Face 合成小模型。Qwen3-0.6B 的 f32 导出另在本地完成了短序列的原生／WASM／Hugging Face 对拍，见[分块加载与真实模型本地对拍](#分块加载与真实模型本地对拍)；该结果不属于 CI 门禁，也不代表该模型已通过长上下文、Tokenizer 或性能验收。Qwen3-1.7B 与 MNN-Pocket-0.3B 另有本地测评或对比结果（见[决策记录](docs/decisions.md)），同样未纳入 CI；其他公开尺寸的 Llama 或 Qwen 模型尚未验证。架构兼容与模型支持必须分别验证。

### 原生实现与对照基准

- **原生实现**：常见量化格式与训练、推理、实时进化、传统 CNN 等能力都在本项目中原生实现，不把 ncnn 等外部框架作为默认计算后端。实现方式不设限制，以结果为准。
- **外部框架作为对照**：ncnn、ncnn_llm、ncnn-MoE-Runtime 与 llama.cpp 用作参考和速度基线，比较时尽量运行同一模型、同一输入与同一线程数；llm.asm、unkernel 只参考代码与优化方法（unkernel 用于 WASM），不做性能比较。
- **分离构建能力**：原生 SIMD、WASM 标量、WASM SIMD 与多线程分别声明和验收，不能把某一构建的结果外推到全部目标。
- **按热点优化**：先分别测量 prefill 延迟、decode ms/token、tokens/s、峰值内存和模块体积，再针对不达标的 GEMM、注意力、KV Cache 或采样路径优化。
- **优化必须可验收**：自定义 kernel 保留标量回退路径，与标量参考逐位或在声明的容差内对拍，并用同输入基准报告延迟、吞吐与内存变化。

本机的对照结果记录在[决策记录](docs/decisions.md)。

### 构建与验收

```bash
cargo test -p nncoss-llm -p nncoss-runtime
cargo build -p nncoss-runtime --release
rustup target add wasm32-unknown-unknown
cargo build -p nncoss-runtime --release --target wasm32-unknown-unknown
```

WASM 产物位于 `target/wasm32-unknown-unknown/release/nncoss_runtime.wasm`（同时导出 `nncoss_runtime_*` 统一接口与 `nncoss_llm_*` 低层兼容接口）。安装 Python `wasmtime==50.0.1` 后，可以实际执行原生与 WASM 跨目标验收：

```bash
python3 tools/check_wasm.py abi
```

该工具是验收脚本而非 Python 绑定，依次覆盖模型加载、prefill、采样、logits 复制、decode、reset，以及模型句柄释放后的会话生命周期；并在两个目标上比较截断模型、越界 token、未 prefill 读取 logits、输出缓冲区过小和非法采样参数的错误码与错误消息。tiny decoder 来自已提交的夹具 `crates/nncoss-llm/tests/fixtures/tiny_v1.nncossllm`，Rust 单元测试会确认测试模型构造器与该夹具逐字节一致。

### 独立 PyTorch 黄金对拍

`crates/nncoss-llm/tests/golden.rs` 使用已提交的 Hugging Face 黄金数据，覆盖 Llama、Qwen2、Qwen3 的 6 个合成小模型，包括 MHA、GQA、MQA、绑定／独立 LM Head、QKV bias、QK norm 和 `head_dim != hidden_size / head_count`。参考值来自 float64 无缓存完整前向并转换为 f32；测试比较每个 token 位置的 logits、所有 prefill 切分点和贪心生成，容差为 `1e-4 + 1e-4 × |参考值|`。

原生与 WASM 使用同一组夹具验收，无需安装 PyTorch：

```bash
python3 tools/check_wasm.py golden
```

重新生成夹具需要仓库外的隔离 Python 环境和 `tools/golden_requirements.txt` 中的固定测试依赖。`make_golden_llm.py` 还会检查 HF 的 f32/f64 与 KV Cache 一致性，并对 RoPE 和每个导出张量执行反向变异对照：

```bash
python3 -m pip install -r tools/golden_requirements.txt
python3 tools/make_golden_llm.py --write
```

当前生成器使用 Transformers 4.57.6 的顶层 `rope_theta` 配置；Transformers 5 的 `rope_parameters` 格式暂不支持。黄金对拍验证的是所列合成配置，不替代公开模型的真实权重、Tokenizer 与长上下文验收。

### 分块加载与真实模型本地对拍

`ModelLoader` 与 `nncoss_llm_model_loader_*` 接口按声明的总长度接收任意大小的连续分块，逐个张量解析解码器（模型包中的 nncoss-llm 编码，见[模型包格式](docs/format.md)），解码器编码保持不变；`ModelLoader` 也实现了 `std::io::Write`，可以直接 `std::io::copy` 进去。加载器只保留 64 字节的头部与跨分块的不完整数值，每个张量在进入时按文件头给出的尺寸一次性可失败地分配；声明长度不足以容纳下一个张量时，在分配前即报告截断。整块加载 `Model::from_bytes` 与 `nncoss_llm_model_load` 复用同一解析器，已有错误码与错误消息不变。

整块加载要求输入缓冲区与解析后的权重同时驻留内存，且 wasm32 的单次分配不能超过 `isize::MAX`（2 GiB − 1 字节）。分块加载不需要整文件输入缓冲区，最大的单次分配是最大的单个权重张量。

模型文件不随 Git 仓库分发，可按[模型说明](docs/models.md)下载已发布的 Q4，或下载 Qwen3-0.6B 后用 `nncoss pack model/Qwen3-0.6B --precision f32` 生成 `model/Qwen3-0.6B-f32.nncoss`（其中的 f32 解码器 2,384,199,744 字节）。纯 Rust `nncoss verify chunked` 以分块流式加载核对同一模型包与整块加载的逐位一致性；跨目标（原生／WASM／GPU）统一对拍见 `tools/check_wasm.py models`：

```bash
target/release/nncoss verify chunked --model model/Qwen3-0.6B-f32.nncoss
python3 tools/check_wasm.py models --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss
```

2026-11-16 在 x86_64 macOS、Python `wasmtime==50.0.1` 上的本地结果：

| 项目 | 结果 |
|------|------|
| 整块路径（wasm32） | `nncoss_llm_alloc(2384199744)` 返回空指针，无法加载 |
| 分块路径最大单次分配 | 622,329,856 字节（词嵌入张量），分块缓冲区 1,048,576 字节 |
| WASM 线性内存 | 初始 1,114,112 字节；加载后 2,390,622,208 字节；上下文容量 11、推进 9 个 token 后仍为 2,390,622,208 字节（wasm32 上限 4,294,967,296 字节） |
| 原生／WASM | 4 个贪心 token 一致，5 组 logits 最大误差 5.722e-05 |
| 原生／Hugging Face | 4 个贪心 token 一致，5 组 logits 最大误差 8.965e-05 |
| WASM／Hugging Face | 4 个贪心 token 一致，5 组 logits 最大误差 1.001e-04 |

该对拍使用固定 token id，不经过 Tokenizer；只覆盖 9 个位置的短序列，不包含长上下文、采样分布或性能验收。KV Cache 随上下文增长，该模型每个 token 占 229,376 字节，更长上下文在 wasm32 的可用余量尚未实测。该脚本依赖本地导出的模型，不纳入 CI。

### Q4 量化与原生加速

纯 Rust `nncoss pack --precision q4`（内核位于 `nncoss-core::q4`）提供项目内的 Q4 权重编码，不改变模型 ABI 或分块加载协议。矩阵按 32 列分组，每个矩阵依次保存三段数据：每行一个 f32 行 scale、每组一个 i8 组倍率（可为负）、每组 16 字节的 4-bit 打包值，末尾补零到 4 字节对齐；权重还原值为 `行 scale × 组倍率 × q`，`q ∈ [-8, 7]`，平均约 4.25 bit／权重。导出器对每组尝试 17 个候选步长与两种符号，用最小二乘重新拟合步长并取还原误差最小者，在 Qwen3-0.6B 上比按 absmax/7 取整的权重相对均方误差低约 32%。Norm 与 bias 保持 f32，嵌入查表和 LM Head 共用同一编码。

推理时线性层的输入按同样的 32 列分组量化为 int8（每组一个 f32 scale），组内做整数点积后乘以 `组倍率 × 输入 scale` 累加。x86_64 在运行时检测到 AVX2 时使用向量化内核和常驻线程池（默认取物理核数，最多 8 个，可用环境变量 `NNCOSS_THREADS` 覆盖），每个线程顺序读取一段连续的权重行；prefill 每批 32 个 token，内核外层按每 4 个 token 一组、内层逐行计算，这组 token 的激活（约 4 KB）留在 L1，同一段权重行对各组 token 复用、从 L2 重读，注意力把每个 KV 头的历史位置切成固定的 256 个位置一块，按块分别计算局部最大值、指数和与未归一化输出，再按块的顺序合并；单 token decode 时（KV 头 × 块）并行，长上下文下 6 个线程负载均衡，prefill 每块的 K/V 对整批 token 复用。指数小于 e^-41 的注意力权重视为 0，以免产生非规格化浮点数拖慢计算，对结果的影响低于 f32 精度。分块与合并顺序与线程数无关，标量与 AVX2 路径逐位一致。KV Cache 按 `[KV 头][位置][head_dim]` 连续存放；Q4 模型的 KV Cache 以 f16 存储（Qwen3-0.6B 每个位置 114,688 字节），f32 模型保持 f32（每个位置 229,376 字节），f16 与 f32 之间的转换使用软件实现的就近舍入，原生目标在支持 F16C 时批量转换，WASM 在启用 SIMD128 时以向量路径转换，三者逐位一致。WASM 使用 SIMD128 向量内核，其他原生架构使用标量实现。另有可选的 int8 KV Cache，见下文。向量化与标量路径按相同的通道划分和求和顺序计算，RoPE 的幂与正余弦、softmax 与 SiLU 的指数使用只依赖 IEEE 754 基本运算的实现，因此原生与 WASM 的 logits 逐位一致；批量 prefill 与逐 token decode 的结果也逐位一致。

```bash
target/release/nncoss pack model/Qwen3-0.6B --out model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --precision q4
python3 tools/check_wasm.py models --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss
target/release/nncoss verify q4 --f32 model/Qwen3-0.6B-f32.nncoss --q4 model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss
cargo run -p nncoss-llm --release --example bench -- --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --prompt 24 --decode 64
```

本地 Qwen3-0.6B Q4 文件为 318,862,912 字节，约 304.1 MiB；不经校准导出约需 6 分钟，校准与蒸馏见下文。以下数据在一台 Intel Core i7-9750H（6 核 12 线程、16 GiB、macOS、接通电源）上测得，均为本地结果，不纳入 CI，也不构成性能承诺：

| 场景 | 优化前 | 当前 |
|------|--------|------|
| 原生 decode（prompt 24、生成 64、temperature 0.6／top-k 20／top-p 0.95） | 25.1 tokens/s | 78–81 tokens/s |
| 原生 decode（prompt 256、生成 64） | — | 68–69 tokens/s |
| 原生 decode（prompt 1024、生成 64） | — | 50–54 tokens/s |
| 原生 decode（prompt 2048、生成 64） | — | 约 36 tokens/s |
| 原生 prefill（24 token） | 31.2 tokens/s | 约 230 tokens/s |
| 原生 prefill（1024 token） | — | 约 6.1 秒（约 165 tokens/s） |
| WASM decode（wasmtime，开启 `+simd128` 前标量基线） | 约 1.2 tokens/s | 约 1.1–1.3 tokens/s（`+simd128` 实测见[速度对比](docs/benchmarks.md)） |

“优化前”为本次改动之前的 Q4 实现（每组 f32 scale、f32 激活）。表中数字是在机器较空闲时测得的；Q4 内核改为先按 token 分组再逐行之后，在机器空闲时（2026-11-27）交替测量、取中位数：Qwen3-1.7B prefill 256 token 从约 54.5 提高到约 67.5 tokens/s（+24%），单线程 Qwen3-0.6B prefill 256 token 从约 48.2 提高到约 58.4 tokens/s（+21%）；6 线程的 0.6B prefill 512、1024 token 不变（约 170、139 tokens/s），这时瓶颈已不在内核，而在每次矩阵运算的固定开销和线程等待。decode 不变，输出逐位相同。2026-11-26 在远程桌面、编辑器与其他测试同时运行时测得 0.6B 6 线程也提高了 18–31%，那是旧内核在干扰下更慢，不代表空闲时的收益。KV Cache 改为按头连续存放并对 Q4 模型使用 f16 之前，prompt 1024 的 decode 为 31 tokens/s，prefill 1024 个 token 约需 9.8 秒。单 token decode 每步需要读取全部约 317 MB 权重，另加随上下文增长的 KV Cache，速度受内存带宽限制。该机实测多线程顺序读带宽峰值约 30–33 GB/s，但受其他程序干扰时平均只有约 19–24 GB/s，对应的 decode 上限约为 75–100 tokens/s，当前已接近实际可用带宽。要稳定超过 100 tokens/s，需要更低比特的权重或带宽更高的硬件，这些均未采用，因为前者会降低质量。

`Session::generate` 默认启用推测解码：在会话已有的 token 中查找与当前末尾相同的 2–3 个 token 片段，取其后一个 token 作为草稿，与新采样的 token 组成 2 个 token 的批次一起前向，再按草稿验证规则接受或拒绝。贪心时只在草稿等于 argmax 时接受；采样时以目标分布中草稿的概率接受，拒绝时从去掉草稿后重新归一化的分布中采样，因此生成分布与逐 token 采样完全相同。贪心输出与关闭推测解码时逐 token 一致；采样输出的分布不变，但同一种子下随机数的使用顺序不同，具体序列可能不同。`Session::set_speculation(false)` 可关闭该功能；C ABI 的 `decode`／`sample` 逐 token 接口不受影响。2 个 token 的前向约为单步的 1.2 倍，在 7 组真实多轮对话上实测：代码类约快 10–20%，摘要类约 5–10%，开放式对话约 0–10%，整体约 5–8%（测量噪声约 ±6%）。

**int8 KV Cache（可选）**：`Session::set_kv_precision(KvPrecision::I8)` 把 K、V 存成 int8，每个位置的每个 KV 头另存一个 f32 系数（绝对值最大值 / 127），每个位置约 58 KB，是 f16 的一半。键的系数乘到注意力分数上，值的系数乘到注意力权重上，因此复用同一套分块注意力内核，标量与 AVX2 路径逐位一致。Qwen3 的键里有少数数值很大的维度，按行缩放会让其余维度几乎没有精度；因此 int8 模式下对 Q、K、V 做同一个归一化的 Hadamard 旋转把离群值摊开（Q·K 不变），注意力输出再旋转回来。在 3 段约 1500 token 的真实检索对话上，以 f32 KV Cache 为参照逐位置比较后半段的下一个 token 分布：

| KV Cache | 平均 KL | 最大 KL | top-1 一致率 |
|----------|---------|---------|--------------|
| f16（Q4 模型默认） | 0.0016–0.0018 | 0.028–0.050 | 0.969–0.983 |
| int8 + Hadamard 旋转 | 0.0040–0.0046 | 0.12–0.20 | 0.965–0.975 |
| int8，不旋转 | 0.10–0.14（以 f16 为参照） | 6.5–9.2 | 0.86–0.87 |

int8 的误差约为 f16 的 2.5 倍，但远小于 Q4 权重本身的误差（平均 KL 0.111）。速度收益只在长上下文时出现；测量时机器上同时运行着其他任务，两轮结果互相矛盾，所以还没有可靠的速度数据，默认仍使用 f16。

**decode 时的输入通道稀疏化（可选，实验性）**：`Session::set_input_sparsity(InputSparsity)` 让每个 token 只保留矩阵乘法输入中绝对值最大的一部分通道，被丢弃的通道对应的权重列不再读取。作用于三部分：q/k/v 投影的输入（`attention`）、gate/up 投影的输入（`mlp`）和输出层的输入（`head`），三者约占每步权重读取量的四分之三；o 与 down 只有 1024 行，按列跳读时每个线程每列只读 128 字节，比稠密内核更慢，所以始终完整计算。实现上为 Q4 矩阵另存一份按列存放的副本：每行的 scale 与每行每 32 列的 code 与原矩阵相同，只是半字节按列连续存放，q/k/v 与 gate/up 按行拼接，使每列成为 2–3 KB 的连续数据。因此结果等于把丢弃的通道置零后用原矩阵计算，只有浮点求和顺序不同。第一次启用某一部分时按需建立对应的按列副本（`qkv`、`gate_up` 与 `head` 相互独立，三部分全开约增加 240 MB，Qwen3-0.6B）。稀疏化同时作用于逐 token decode 与推测解码的两 token 校验（两 token 校验与单 token 稀疏 decode 逐位一致）；prefill 仍完整计算。默认关闭，只支持 Q4 模型。文本形式为单个比例（三部分相同）或 `attn=0.15,mlp=0.15,head=0.3`，`bench`、`nncoss-know` 与测评脚本的 `--sparsity` 都用这种写法。

在约 1500 token 的真实对话上以完整计算为参照（方法同上表），以及在 24 token prompt、128 token decode 上交替测 4 轮的速度中位数：

| 丢弃比例（attn / mlp / head） | 少读的权重 | 平均 KL | top-1 一致率 | decode 速度 |
|---|---|---|---|---|
| 15% / 15% / 30% | 15% | 0.026 | 0.906 | 1.06 倍 |
| 0 / 0 / 50% | 13% | 0.086 | 0.867 | 1.09 倍 |
| 25% / 25% / 25% | 19% | 0.049 | 0.879 | 1.13 倍 |
| 40% / 40% / 40% | 30% | 0.209 | 0.772 | 1.26 倍 |
| 10% / 10% / 10% | 8% | — | — | 0.94 倍 |

测速时机器处于温度降频（CPU 速度上限在 42%–100% 之间变化），稠密 decode 只有约 45 tokens/s，倍数仅供参考。丢 10% 时选择通道等固定开销超过省下的读取，反而更慢。这些误差都不小：丢 25% 的 KL 约为 Q4 量化本身（0.111）的一半；但在高考单选题上（贪心，不用工具），三部分各丢 25% 不降正确率：108 道测验题上都是 41.7%，另外 373 道题上为 41.3% 对 40.5%，见[实验记录](docs/brain-experiments.md#64-逐-token-的动态结构)。实际生成时，当年测得的提速比上表小：当时推测解码的两 token 校验仍完整计算，373 道题的测评用时只少 2.6%；此后两 token 校验也已支持输入通道稀疏化（与单 token 稀疏 decode 逐位一致）。

纯 Rust `nncoss verify q4` 在内置的 7 段文本（中英文问答、故事、邮件、数学推导、JSON 与 Rust 代码）上按 teacher forcing 比较 Q4 与 f32 模型的下一 token 分布，共 908 个位置。本地 Q4 模型按下文的校准量化与蒸馏生成，top-1 一致率为 0.859，平均 KL(f32‖Q4) 为 0.111，困惑度从 9.489 升至 9.676（比值 1.020）。默认阈值按这组结果留出余量，只用于发现回归；不经校准导出的 Q4 达不到默认阈值。该校验依赖本地模型，不纳入 CI。

#### 校准量化与蒸馏

两步均已完全由**纯 Rust `nncoss`** 实现，只改变权重数值，不改变 Q4 文件格式、文件大小与推理速度，运行时代码不需要任何改动：

- **GPTQ 量化**：`nncoss pack <模型目录> --precision q4 --calibration FILE...` 用 `nncoss-llm` 自身以 f32 运行原模型，统计每个线性层输入的二阶矩 E[xxᵀ]，再经纯 Rust f64 Cholesky 逐列量化：每列量化后把舍入误差按输入协方差分摊到尚未量化的列，使每层输出的误差最小。组步长仍按最小二乘候选搜索。校准 token 按文件平均分配，默认最多 65,536 个。不传 `--calibration` 时保持原来的最小二乘量化。
- **蒸馏**：`nncoss train distill` 以 f32 原模型为教师，在校准文本上最小化 KL(f32‖Q4)，只训练 Q4 文件中本来就以 f32 保存的参数，即每行 scale、RMSNorm 权重与 QKV bias；4-bit 值与组倍率保持逐位不变。

`tools/calibration/qwen3_chat.txt` 是 Qwen3-0.6B 按 96 条中英文提示（科普、生活、写作、编程、数学、翻译等）生成的对话，与 `nncoss verify q4` 的评估文本不重叠。只用对话文本校准的效果不如混合文本，因此校准同时使用 README 与几份 Rust 源码：

```bash
target/release/nncoss pack model/Qwen3-0.6B --out tmp/qwen3-0.6b-q4-gptq.nncoss --precision q4 \
  --calibration tools/calibration/qwen3_chat.txt --calibration README.md \
  --calibration crates/nncoss-llm/src/session.rs --calibration crates/nncoss-llm/src/model.rs \
  --calibration crates/nncoss-web/src/lib.rs
target/release/nncoss train distill --teacher model/Qwen3-0.6B-f32.nncoss \
  --student tmp/qwen3-0.6b-q4-gptq.nncoss --out model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --steps 300 \
  --data tools/calibration/qwen3_chat.txt README.md crates/nncoss-llm/src/session.rs \
  crates/nncoss-llm/src/model.rs crates/nncoss-web/src/lib.rs
```

校准结果取决于具体文本，README 与源码改动后重新生成的模型会有细微差别。同一组 908 个位置上三种导出方式的对比：

| 导出方式 | top-1 一致率 | 平均 KL(f32‖Q4) | 困惑度比值 |
|----------|--------------|-----------------|------------|
| 最小二乘，无校准 | 0.801 | 0.215 | 1.091 |
| GPTQ | 0.849 | 0.137 | 1.066 |
| GPTQ + 蒸馏（当前） | 0.859 | 0.111 | 1.020 |

### INT8 分块权重

模型 flags 的第 5 位（值 32）表示 INT8 权重：7 个投影矩阵（q、k、v、o、gate、up、down）按块量化，每块一个 f32 还原系数，码限制在 [-127, 127]，还原值为 `码 × 还原系数`。默认每 64 个元素一块，与 ncnn 的 weight block quant（8 bit、block_size 64）相同；第 6 位（值 64）把块长改为 32，与 GGUF 的 Q8_0 相同（Q8_0 的 f16 系数无损展开成 f32）；第 7 位（值 128）让嵌入与 LM Head 也用同样的 INT8 分块，否则它们与 Norm、bias 一样为 f32。第 6、7 位只能与第 5 位一起使用，INT8 与 Q4（第 4 位）不能同时使用。第 8 位（值 256）让嵌入与 LM Head 以 bf16 存储（每个值 2 字节），不能与 Q4 或第 7 位同时使用：计算时每个值精确扩展成 f32，乘加顺序与 f32 内核相同，结果与存成 f32 时逐位相同，而 decode 时 LM Head 每个 token 少读一半字节。每个 INT8 矩阵依次保存两段数据：`rows × blocks` 个 f32 还原系数，`rows × blocks × 块长` 个 int8 码（每行补零到整块）。

推理时线性层的输入按同样的块长量化为 int8（还原系数为块内 absmax / 127，码四舍五入远离零，与 ncnn 和 llama.cpp 相同；x86_64 用 AVX2 量化，与标量逐位一致）。载入时 INT8 矩阵改排成面板：每 8 行一组，按列每 4 个一步，一步 32 字节。x86_64 检测到 AVX2 时，每步读一次权重，供最多 4 个 token 共用，每个 token 把 4 个激活码广播到 8 行，用 `vpsignb`／`vpmaddubsw`／`vpmaddwd` 求整数点积，8 个 lane 分别累加 8 行；块末每行乘以 `权重系数 × 激活系数` 后累加。每块的整数点积是精确的，标量路径与 WASM SIMD128 路径按同样的块顺序累加，与 AVX2 路径逐位一致，也与分组和 token 分块无关。INT8 模型的 KV Cache 默认为 f16。

模型可由纯 Rust `nncoss pack` 直接从三处无损转换（见[模型说明](docs/models.md)）：Hugging Face 目录（默认 INT8，也支持 `--precision q4`／`f32`）、ncnn_llm 的 INT8 Qwen3 目录（块长 64，嵌入默认原样保留为 bf16，需 `--tokenizer`），以及稠密 GGUF（Q8_0 经 `--precision int8` 逐码无损写成块长 32 的 INT8，嵌入与输出层字节相同时写成共用 LM Head）。`nncoss-edit` 已支持 INT8（块长 32／64）与 bf16 嵌入的模型改写；WASM 的 INT8 与 Q4 路径均已启用 SIMD128 优化，并通过 `tools/check_wasm.py models --tiny` 纳入原生／WASM 逐位对拍。

### 命令行对话（原生与 WASM）

`crates/nncoss-chat` 提供 Rust 编写的命令行对话与全屏的终端界面，以及它们与网页界面共用的对话引擎与模型工作台；`crates/nncoss-cli` 把三者合成统一命令 `nncoss`：`nncoss chat`、`nncoss tui`、`nncoss web` 与 `nncoss models`。原来的 `nncoss-chat`、`nncoss-tui`、`nncoss-web` 仍可直接运行。

- **模型工作台**：
  - `nncoss models`（加 `--json` 输出 JSON）列出 `model/` 与其下一层子目录中的对话模型（`.nncoss` 与单/多分片 `.gguf`，只读清单或头部），显示格式、参数量、大小与可以运行的设备；之后列出视觉质检、语音识别与语音合成的模型包。
  - `--model` 也支持 Hugging Face 目录（`qwen3`、`qwen2`、`llama`、`mistral`、`qwen4_moe`）与 `.gguf` 文件；`nncoss pack <路径>` 可预先打成原生 `.nncoss` 模型包（35B 级 MoE GGUF 支持低内存流式打包为 4 KiB 页对齐连续专家页，详见[模型说明](docs/models.md#qwen4-moe-原生-nncoss-与-gguf本地大参数量实测)）。
  - `--model` 可以写文件路径，也可以写模型名或名字的一部分。
  - 对话中可以换模型，已有的对话在新模型上按文字重放后接着说；历史放不进新模型的上下文时留在原来的模型上。
- **对话**：
  - 按分词器自动识别聊天模板（ChatML、Llama 3、Mistral 或 Raw）进行多轮对话，KV Cache 跨轮保留，每轮只 prefill 新的部分。
- 回复逐个 token 流式输出：多字节字符凑齐后才输出，思考与回答分开显示。
- 回复默认不限长度，直到模型结束或上下文用满（`--decode` 可设上限）；生成时按 Ctrl-C 停止，已生成的部分留在对话里，可以接着说；空闲时 Ctrl-C 或 Ctrl-D 退出。
- 默认在 CPU 上运行 Q4 模型（没有时自动选用 `model/` 下已发现的模型）；`--gpu` 在独立显卡上运行，`--hybrid` 启用 CPU+GPU 协同模式（对大词表 LM Head 按行双总线并行，且支持 35B MoE 模型）；支持 `--approximate` 与 `--gpu-preference discrete|integrated`（见 [GPU](docs/gpu.md)），并与视觉质检／语音合成／语音识别共用同一 GPU 设备实例。
- 支持 `--kv-precision f32|f16|i8`、`--knowledge <目录>`（挂接本地知识库）与 `--resume <文件.json>`（恢复已保存的对话快照）。

```bash
cargo build --release -p nncoss-cli
target/release/nncoss chat                                   # 交互对话
target/release/nncoss chat --model 1.7b                      # 按名字的一部分选模型
target/release/nncoss chat --prompt "我叫小明。" --prompt "我叫什么名字？"   # 同一个对话的两轮
echo "1+1 等于几？" | target/release/nncoss chat                # 从管道读入一条消息
target/release/nncoss chat --gpu --think                     # GPU 上的 INT8 模型，显示思考过程
```

交互模式用 rustyline 编辑输入：方向键移动与翻看历史（存在 `tmp/nncoss-chat-history.txt`），Tab 补全命令与模型名，行末加 `\` 换行继续输入。命令（命令行与终端界面相同）：

| 命令 | 作用 |
|---|---|
| `/models`、`/model <名字>` | 列出本地的模型；换模型，对话接着用 |
| `/retry` | 重新生成上一轮的回复 |
| `/reset`、`/system [文本]` | 清空对话；换系统提示并清空对话 |
| `/think [on\|off]` | 切换思考模式 |
| `/search [on\|off]` | 联网搜索：提问前先找资料，回答后列出来源 |
| `/tools [on\|off]` | 工具：模型可以调用其他模型、联网搜索、打开网页、计算、查询时间与检索知识库（见[工具](#工具模型互相调用)） |
| `/ask <模型> <问题>` | 直接问另一个模型，回答不进入当前对话 |
| `/set [项 值]` | 查看或修改 temperature、top-k、top-p、decode、seed |
| `/save [文件]` | 保存对话为 Markdown 或 `.json` 快照（默认 `tmp/conversations/`） |
| `/load <文件.json>` | 从 `.json` 快照恢复对话历史 |
| `/speak [on\|off\|list\|说话人]` | 朗读回答、列出或切换说话人（见[文本转语音](#文本转语音nncoss-tts)） |
| `/listen <音频文件>` | 语音输入：识别文件里的话，作为消息发出（见[语音识别](#语音识别nncoss-asr)） |
| `/info`、`/stats [on\|off]` | 当前的模型、上下文与设置；每轮后的统计 |
| `/help`、`/exit` | 显示命令；退出 |

非交互模式下标准输出只有回答，加载信息、思考过程与 `--stats` 的统计写到标准错误。`--temperature`、`--top-k`、`--top-p`、`--seed`、`--decode` 与 `--threads` 控制采样、长度与线程数，完整参数见 `nncoss chat --help`。

终端界面 `nncoss tui` 与 `nncoss chat` 的参数相同（没有 `--prompt`、`--listen` 与 `--stats`），需要在终端中运行：

```bash
target/release/nncoss tui
target/release/nncoss tui --gpu --think
```

上方是对话，回复流式显示，并按简单的 Markdown 排版（标题、引用、分隔线、列表、粗体、行内代码与代码块）；下方是多行输入框。模型在后台线程中运行，生成时界面照常响应。主要按键：

- 发送与输入：Enter 发送；Alt+Enter 或 Ctrl+J 换行；Tab 补全斜杠命令；↑↓ 在输入中移动，在首行或末行时翻看持久化的输入历史（`tmp/nncoss-chat-history.txt`）。
- 模型：F2 打开模型列表，↑↓ 选择、Enter 换模型，对话接着用；也可以输入上表的命令。
- 联网与工具：Ctrl+S 切换联网搜索，来源列在回答下方；F3 切换工具，工具调用与结果显示在回答之前。
- 生成与对话：Esc 停止生成，空闲时停止朗读；Ctrl+R 重新生成上一轮；Ctrl+L 清空对话；Ctrl+T 切换思考模式；Ctrl+O 展开或收起思考过程。
- 翻看与退出：PgUp、PgDn 翻看对话；Ctrl+C 停止生成，空闲且输入为空时退出。

F1 显示全部按键。标题栏显示模型、设备与已用的上下文，状态栏显示生成中的 token 数与速度。

#### 联网搜索

三种界面都可以联网搜索：命令行与终端界面用 `--search` 或 `/search on`，终端界面也可以按 Ctrl+S，网页勾选“联网”。

- **流程**：每次提问先用搜索引擎找资料，读前两个网页的正文，把标题、网址与摘录（约 2400 字）连同编号放在提问前面交给模型，回答后列出来源。
- **重用**：资料记在这一轮里，重新生成与换模型重放时照样带上。
- **浏览器工具**（`nncoss_chat::browser`）：有 Chrome、Chromium 或 Edge 时，用 Rust 实现的 Chrome DevTools 协议客户端打开搜索页与网页。
  - 用独立的配置目录 `tmp/nncoss-browser`，不碰你自己的浏览器资料。
  - 默认显示窗口；只用 Target、Page、DOM 命令读取 HTML，不在页面中执行脚本。
  - 依次用 Bing 与搜狗。
  - 网站要求验证时停下来，请在这个浏览器窗口中完成验证后再问，程序不会绕过验证码。
  - 实测：不带 Cookie 的程序请求与无窗口的浏览器，常被搜索引擎返回无关结果或验证码。所以默认显示窗口；没有浏览器时才直接发 HTTP 请求。
- **会发出的请求**：只有搜索词与要读的网址。搜索词发给 Bing／搜狗，网页从各自的网站读取。
- **环境变量**：

  | 变量 | 作用 |
  |---|---|
  | `NNCOSS_BROWSER` | 指定浏览器程序 |
  | `NNCOSS_BROWSER_HEADLESS=1` | 不显示窗口 |
  | `NNCOSS_SEARCH_HTTP=1` | 不用浏览器 |

```bash
target/release/nncoss chat --search --prompt "2025年诺贝尔物理学奖颁给了谁？"
```

#### 工具：模型互相调用

打开工具后（`--tools`、`/tools on`、终端界面按 F3、网页勾选“工具”），模型在回答中可以调用工具，结果交回模型接着回答；一轮之内可以调用多次。

- **内置工具**（`nncoss_chat::tools`）：

  | 工具 | 作用 |
  |---|---|
  | `ask_model` | 把问题交给另一个本地模型（由工作台加载，与当前模型同在 CPU 或 GPU 上），返回它的回答；被调用的模型看不到当前对话 |
  | `list_models` | 列出可以调用的本地模型 |
  | `web_search` | 用搜索引擎搜索，返回前几条结果与网页摘录（同[联网搜索](#联网搜索)） |
  | `open_page` | 打开公网上的 http／https 网页，返回标题与正文；不打开本机与局域网的地址 |
  | `calculate` | 计算数学表达式：整数的加减乘、整除、取余、乘方与阶乘精确计算 |
  | `current_time` | 返回当前日期、时间与星期（ISO-8601 格式） |
  | `search_knowledge` | 挂接 `--knowledge <目录>` 后自动启用，在本地知识库中检索相关段落 |

- **格式**：沿用 Qwen3 的聊天模板。工具的 JSON Schema 写在系统提示的 `# Tools` 一节，模型输出 `<tool_call>`，结果以 `<tool_response>` 交回。
  - 调用与结果记在这一轮里，重新生成、换模型与重放历史时照样带上。
  - 打开或关闭工具时按文字重放已有的对话，对话接着用。
- **显示**：
  - 命令行把调用写成 `⚙ 工具(参数)`，下面是结果的开头几行，或被调用模型的流式回答。
  - 终端界面与网页把调用显示在回答之前，网页上可以展开查看完整结果。
  - 统计中有调用次数与用时；生成速度不计 prefill 与执行工具的时间。
- **稳健性**：
  - 小模型漏写 `<tool_call>`、整个回答只是一个调用时照样执行。
  - 同一轮里重复的调用不再执行。
  - 一轮最多调用 5 次，之后让模型直接回答。
  - 停止生成时，正在运行的工具（例如被调用的模型）也停下。
- **扩展**：实现 `Tool`（名字、说明、参数的 JSON Schema 与执行）并加入 `Toolbox`；界面用 `Agent` 执行调用并接收事件。

```bash
target/release/nncoss chat --tools --prompt "帮我算一下 123456789 乘以 987654321"
target/release/nncoss chat --tools --prompt "请调用 qwen3-1.7b-q4-ls 模型写一首关于秋天的四行短诗"
target/release/nncoss chat --gpu --tools          # GPU 上被调用的模型也在 GPU 上运行
```

实测（Qwen3-0.6B Q4，CPU）：

- 乘法题调用 `calculate`，得到精确的 121932631112635269。
- 写诗交给 1.7B 模型：0.6B 调用 `ask_model`，转述 1.7B 写的诗，用时约 15 s。
- “2025年诺贝尔物理学奖颁给了谁？”先调用 `web_search`，再答出三位获奖者。

`tools/check_wasm.py run` 是薄 Python `wasmtime` 宿主，复用统一运行时 `nncoss_runtime.wasm` 运行任意 `.nncoss` 模型包，不是独立语言绑定（原生对话请直接使用 `nncoss chat`／`nncoss run`）：

```bash
python3 tools/check_wasm.py run --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --prompt "你好" --max-tokens 64
```

运行 WASM 目标仅需要 `wasmtime==50.0.1`（不再需要 Python `tokenizers`）。

### 本地 Web 统一工作台（nncoss Studio）

`crates/nncoss-web` 提供单端口统一多模态浏览器工作台（**100% 纯 Rust HTTP 服务 + HTML5 + CSS3，零 JavaScript**），默认只绑定 `127.0.0.1:8765`，一套入口整合全部模态能力，且在 `model/` 暂无对话模型时也能以待机模式正常启动（视觉、语音与模型中心立即可用）：

```bash
cargo build --release -p nncoss-cli
target/release/nncoss web                              # CPU 启动统一工作台
target/release/nncoss web --gpu                        # Vulkan GPU 模式启动（大参数模型切换时自动适配协同/CPU）
target/release/nncoss web --hybrid --think             # CPU+GPU 协同模式启动
```

打开 `http://127.0.0.1:8765/` 即可在左侧导航轨一键切换四个工作区：

- **`/` 智能对话**：
  - **流式排版与防重发**：回复边生成边流式输出并按 Markdown 排版（含代码块语言徽章与全量 HTML 转义）；携带会话序号防止刷新重发，支持零 JS 停止生成、流式完成后自动显露的重试（`POST /retry`）、导出 Markdown（`GET /export`）与清空（`POST /reset`）。
  - **商业级网页内即时切换**：顶栏一键点击切换任意本地 LLM 模型浮层（包括 35B MoE，自动适配 `GPU / 协同 / CPU` 且大文件加载前自动释放空闲引擎）、`GPU | 协同 | CPU` 计算设备热切（`POST /device`）、上下文占用 `<meter>` 进度条，以及实时生成参数浮层（温度、最大输出 Token、系统提示词，`POST /chat/settings`）。
  - **多对话历史与全站主题**：左侧栏提供「＋ 新建对话」与历史会话切换／删除（`/chat/new`、`/chat/select`、`/chat/delete`），左下角支持「浅色 / 自动 / 深色」全站主题一键切换（`POST /theme`，Cookie 持久化）。
  - **多模态协同**：支持联网搜索（[联网搜索](#联网搜索)）、工具调用与本地知识库检索（`--knowledge`），以及与对话共享设备的语音输入（`multipart/form-data`，最大 32 MiB）和朗读播放器（Range WAV）。
- **`/vision` 实时视觉质检**：内置 `nncoss-vision` 引擎，顶部三标签直达「质检与演示」（7 步交互时间轴、批量多图上传、标注 PNG 下载与工业级三轴／体积／理论重遥测）、「实时视频流」（内置演示流 / 本地目录 / HTTP MJPEG / 摄像头一点即切 + 8 秒无观看自动停流释放 GPU）与「标定与档案」（物理比例标定与跨重启 JSON 档案导出／导入），顶栏支持视觉引擎 `GPU | CPU` 热切（`POST /vision/device`）。
- **`/audio` 语音工作台**：独立 Qwen3-TTS 语音合成试听下载与 Qwen3-ASR 语音转写（支持一键发往对话），未安装模型时展示清晰配置引导。
- **`/models` 模型与运行时中心**：实时扫描 `model/` 下的全部 LLM / Vision / ASR / TTS 模型（按模态分组并显示真实 GPU 名称与磁盘占用），全部 LLM 均支持网页内一键切换，>1 GiB 大文件 SHA-256 校验自动走后台异步线程不阻塞页面。

其余参数与 `nncoss chat` 一致（支持 `--host`、`--port`、`--mock` 等，详见 `nncoss web --help`）。无模型的 mock 验收已集成在纯 Rust 测试中（启动本地 `--mock` HTTP 服务，检查全部核心与工作台路由、UTF-8、HTML 转义、Cookie 隔离及安全头）：

```bash
cargo test -p nncoss-web --test web_ui
```

### 训练与微调（nncoss-train）

`crates/nncoss-train` 在 CPU 上训练 nncoss-llm 能运行的模型，前向与反向都用 Rust 实现；`nncoss train` 是它的命令。

- **训练方式**：
  - 从头训练：`--init tiny|small|base`（可用 `--hidden`、`--layers`、`--heads`、`--kv-heads`、`--intermediate` 覆写结构）。Qwen3 结构，随机初始化，训练全部参数；词表取自分词器。
  - 全参数微调：`--model … --method full`，在已有模型上继续训练或做后训练。
  - LoRA：`--model …`（默认方式）。冻结原模型，只训练加在 q、k、v、o、gate、up、down 上的低秩适配器，保存时并入权重。
- **原模型**：支持模型包（f32、bf16、INT8 与 Q4）与 Hugging Face 目录，统一还原成 f32 训练。`--model` 可以写名字的一部分，分词器的找法与对话相同。
- **数据**：
  - `.txt` 纯文本：每个 token 都学，切成 `--length` 个 token 的片段。
  - `.jsonl` 对话：每行 `{"messages": [...]}`、`{"prompt": …, "response": …}`（也认 Alpaca 的 instruction／input／output）或 `{"text": …}`。
  - 对话数据按分词器自动识别聊天模板（ChatML、Llama 3、Mistral 或 Raw），只学助手的回答；`--val-split <比例>` 可按确定性切分留出验证集，配合 `--eval-every` 自动保留验证损失最优的模型（`<输出>-best.nncoss`）。
- **计算**：
  - 前向与推理是同一套计算：RMSNorm、Q/K 归一化、同一张 RoPE 表、分组查询注意力、SwiGLU。
  - 反向逐个算子手写，注意力的概率在反向时重新计算。
  - 矩阵乘复用 `nncoss-nn` 的分块微内核（AVX2 先乘后加，与标量／WASM 运算顺序一致）。
  - 优化器是 AdamW（两级并行步进），加确定性梯度裁剪；学习率先升温，再余弦下降。
  - 一批样本按 `--rows` 分成几次前向，梯度累加，以控制内存。
- **输出与断点续训**：
  - 默认写到 `model/<名字>.nncoss`：一个模型包，装着训练出的解码器、分词器与 `train.json`（设置与每步的损失）。解码器直接写进包里，不另存中间文件。`nncoss models` 与对话中的 `/model` 直接可用。
  - `--save int8` 写成全部矩阵 Q8_0 的 INT8 模型，约为 f32 的 28%，CPU 与 GPU 都能运行；原模型是量化的时默认如此。`--save-every N` 写出带步数后缀的 `<输出>-step<N>.nncoss`，不覆盖最终输出。
  - `--checkpoint <目录>` 与 `--resume <目录>` 支持原子断点保存与精确恢复（含全参数／LoRA 权重、AdamW 一二阶矩、步数与数据采样随机状态，续训与不中断逐位一致）。
  - 训练中按 Ctrl-C，做完这一步后保存。
- **验证**（`cargo test -p nncoss-train`，用合成模型，不需要下载）：
  - 训练的前向与推理的 logits 逐位置相差小于 2×10⁻⁴。
  - 全参数与 LoRA 的梯度与数值差分一致：105 个随机方向，中位相对误差 1×10⁻⁴。
  - LoRA 并入前后输出相同；小模型能记住训练的序列；写出的模型能读回。

```bash
cargo build --release -p nncoss-cli
# LoRA 微调：让 Qwen3-0.6B 记住新的身份（示例数据在 crates/nncoss-train/examples/）
target/release/nncoss train --model qwen3-0.6b-q4 --data crates/nncoss-train/examples/identity.jsonl \
    --eval crates/nncoss-train/examples/identity.jsonl --steps 40 --lr 5e-4
target/release/nncoss chat --model qwen3-0.6b-q4-lora --prompt "你是谁？"
# 从头训练一个小模型（纯文本）
target/release/nncoss train --init tiny --data corpus.txt --length 256 --steps 1000
```

实测（i7-9750H，12 线程）：

- **LoRA 微调**：
  - 上面的 LoRA 例子：Qwen3-0.6B Q4，32 条对话（含一般问答），40 步，用时 4 分 17 秒，约 60 token/s；训练数据上的损失从 4.06 降到 0.004。
  - 输出 671 MB 的 INT8 模型，CPU 与 GPU 上都回答“我是吻灵枢（nncoss）助手……”，没见过的问法也一样；一般问题照常回答。
- **从头训练**：tiny（42M 参数，大部分是 15 万词的嵌入）在 README 文本上约 450 token/s，40 步后损失从 12.0 降到 6.4。

GPU 训练与更快的反向仍是后续工作。

### 通用部件（nncoss-core、nncoss-nn 与 nncoss-audio）

框架采用五层无环架构（`nncoss-core → nncoss-gpu → nncoss-nn → nncoss-llm → 上层 crate`），各模型共用的底层与神经网络部件放在公共库里，按配置与张量形状工作，不针对某一个模型；模型 crate（`nncoss-llm`、`nncoss-vision`、`nncoss-tts`、`nncoss-asr`）只描述部件怎样连接。

- `crates/nncoss-core`：零依赖基础底座，提供与平台无关的数学近似（exp、erf、tanh、sin 等，CPU／GPU／WASM 逐位一致）、FIPS 180-4 SHA-256、统一线程池、无锁分页存储、采样器、纯 Rust 分片 GGUF 解析器与全部 Q4／Q8／K-Quant 量化与编码核（含纯 Rust 最小二乘与 GPTQ）。
- `crates/nncoss-nn`：
  - 模型的来源 `Source`：Hugging Face 模型目录、`.nncoss` 模型包与 `.gguf` 文件，配置、分词器与权重都经它读，多种来源共用同一份加载代码；
  - nncoss 模型包（`.nncoss`）：一个文件装下模型加载时读过的配置、分词器、张量、量化矩阵、4 KiB 对齐连续专家页或预编码解码器，格式见 [docs/format.md](docs/format.md)；
  - 权重：safetensors（f32、f16、bf16）、Hugging Face 分片（`*.index.json`）与模型包中的张量，按名字前缀取子模块；
  - 层：量化感知线性层（`WeightParam`/`Linear`）、1D／2D／转置／分组与深度可分离卷积、二维池化／上采样／`roi_align2d`、LayerNorm／RMSNorm／分组与门控范数、激活（GELU、tanh 近似 GELU、SiLU、ReLU）、Snake／SnakeBeta、嵌入与 EMA 码本、多头注意力、QSA 稀疏注意力、Gated DeltaNet、HyperConnection、SparseMoe、N-gram PLE、MLP、Pre-norm Transformer 块与正弦位置编码；
  - 分词器与聊天模板：读 `tokenizer.json`、`vocab.json`+`merges.txt` 或 GGUF 元数据，自动识别 ChatML／Llama 3／Mistral／Raw 聊天模板；
  - 设备与任务接口：激活 `Array` 在主机或显存中，各层的 `run` 在激活所在的设备上计算（支持 `Cpu`、`Gpu` 与 `Hybrid`），统一因果语言模型解码器 `Decoder`/`DecoderSession` 位于 `crates/nncoss-llm`（稠密模型在 GPU 支持范围内走 `GpuSession`，混合／MoE 模型走 `ModularModel`）；每种模型实现 `Task` 即可经 [nncoss-runtime](#统一运行接口nncoss-runtime) 在命令行、原生 C ABI 与 WASM 上运行。
- `crates/nncoss-audio`：WAV 读写（8／16／24／32 位整数与浮点，多声道混成单声道），其他格式交给系统的 ffmpeg 或 afconvert 转换，Kaiser 窗 sinc 重采样，梅尔频谱（Slaney／HTK，含 Whisper 对数梅尔特征），系统播放器。

`nncoss-tts`、`nncoss-asr`、`nncoss-vision` 与 `nncoss-llm` 的模块化路径均由这些通用部件直接拼装，确保原生 CPU、Vulkan GPU 与 WASM 运算顺序一致。

### 文本转语音（nncoss-tts）

`crates/nncoss-tts` 运行 [Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)，`nncoss tts` 是它的命令；三种对话界面也可以朗读回答。经[统一运行接口](#统一运行接口nncoss-runtime)也可以在 GPU 与 WASM 上运行，结果与 CPU 逐位相同。

- **模型**：
  - 9 个预置说话人（`nncoss tts --list` 列出），10 种语言与北京话、四川话；输出 24 kHz 单声道。
  - 直接读取 Hugging Face 的模型目录（`config.json`、`model.safetensors`、`vocab.json`、`merges.txt` 与 `speech_tokenizer/`），不需要 Python。下载方法见[模型说明](docs/models.md#语音合成模型)。
  - `nncoss pack <目录>` 把它转成 nncoss 模型包（[格式](docs/format.md)）：一个 1.79 GB 的文件，talker 与预测器已经转成 INT8，加载从约 6 s 缩短到约 2.7 s，输出与从目录加载逐字节相同。`model/` 下有模型包时优先使用。
- **计算**：
  - talker（28 层 Qwen3）与多码本预测器（5 层）在加载时逐层转成 nncoss-llm 模型，经 `nncoss-llm` 解码器会话在 CPU 或 GPU（`--device gpu`／`--gpu`）上推理。默认 INT8（Q8_0 分块），`--precision f32` 只用于对拍。
  - 文本投影与声码器保持 f32。声码器包括 RVQ 还原、滑动窗口 Transformer、ConvNeXt 与 SnakeBeta 卷积上采样，全部由 [nncoss-nn](#通用部件nncoss-corenncoss-nn-与-nncoss-audio) 的通用层组成。
  - 采样与官方实现相同：重复惩罚、温度、top-k、top-p，参数取自模型的 `generation_config.json`。声码器按官方方式解码，每块 300 帧，带 25 帧上下文。
- **长文本**：按句切开逐句合成，每合成完一句就可以先播放；`--markdown` 时先略去代码块、链接地址、表格线与强调符号。
- **对话中朗读**：
  - 命令行与终端界面：`/speak on|off|说话人` 或启动时加 `--speak`。回答结束后在后台合成并播放，发出下一条消息时停止；终端界面空闲时按 Esc 也会停止。
  - 网页：`model/` 下有语音模型时，每个回答下面有一个播放器，按下播放才合成，页面仍然没有 JavaScript。`nncoss web --speak` 让刚生成完的回答自动播放；浏览器可能要求先与页面交互过。
- **播放**：`--play` 用系统的播放器，macOS 为 afplay，Linux 为 paplay、pw-play 或 aplay；其他系统请用 `--out` 写成 WAV。

```bash
cargo build --release -p nncoss-cli
target/release/nncoss tts --list                                   # 说话人与语言
target/release/nncoss tts --play "你好，我是吻灵枢。"                  # 边合成边播放
target/release/nncoss tts --speaker ryan --language english --out tmp/hello.wav "Hello from nncoss."
target/release/nncoss tts --markdown --file README.md --out tmp/readme.wav
target/release/nncoss chat --speak                                 # 朗读每次的回答
```

实测（i7-9750H，12 线程，INT8）：

- 从目录加载约 6 s，从模型包约 2.7 s；合成 5 s 语音时峰值内存约 1.6 GB。
- talker 每秒生成约 14.5 帧，实时需要 12.5 帧（每帧 80 ms）。
- 声码器每秒音频约 0.4 s。
- 合计实时率约 1.3（计算用时 / 音频时长），所以逐句播放时句子之间偶尔会有停顿。

**验证**：`tools/check_tts.py` 用 PyTorch 另写了一份参考实现，与 Rust 版对拍。参考实现中，声码器用 `torch.nn.functional`，talker 与预测器用 transformers 的 `Qwen3Model`；没有导入官方 qwen-tts 包。

- 分词：与官方的加载方式（`fix_mistral_regex=True`）相同。
- f32：贪心生成 40 帧，逐帧的码完全相同；teacher forcing 下 talker 与预测器 logits 的最大误差分别为 2.7×10⁻⁵ 与 1.2×10⁻⁴。
- INT8：top-1 与参考一致的比例，talker 为 100%，预测器为 90.5%。
- 声码器：同一组码的波形信噪比 112 dB。

```bash
python3.11 -m venv tmp/tts-env
tmp/tts-env/bin/python -m pip install torch==2.2.2 transformers==4.57.6 safetensors "numpy<2"
tmp/tts-env/bin/python -I tools/check_tts.py
```

`cargo test -p nncoss-tts` 不需要模型，检查句子切分与命令行参数；声码器用到的层由 `cargo test -p nncoss-nn` 检查。

目前没有实现：

- 用自然语言指令控制语气（`instruct`）、声音克隆与声音设计；
- 流式解码（一句生成完才解码）。

### 语音识别（nncoss-asr）

`crates/nncoss-asr` 运行 [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)，`nncoss asr` 是它的命令；三种对话界面也可以用语音输入。经[统一运行接口](#统一运行接口nncoss-runtime)也可以在 GPU 与 WASM 上运行，识别结果与 CPU 相同。

- **模型**：
  - 30 种语言与 22 种中文方言，自动判断语言，也可以用 `--language` 指定（`nncoss asr --list` 列出）。
  - 直接读取 Hugging Face 的模型目录，不需要转换。下载方法见[模型说明](docs/models.md#语音识别模型)。
  - `nncoss pack <目录>` 把它转成 nncoss 模型包（[格式](docs/format.md)）：一个 1.05 GB 的文件，文本解码器已经转成 INT8，加载从约 6.4 s 缩短到约 2.5 s，输出与从目录加载逐字节相同。`model/` 下有模型包时优先使用。
- **输入**：WAV 直接读取；MP3、M4A、FLAC、OGG 等格式交给系统的 ffmpeg 转换，macOS 上也可以用自带的 afconvert。读入后混成单声道，重采样到 16 kHz。
- **计算**：
  - 特征：Whisper 的 128 维对数梅尔特征。
  - 音频编码器（f32）：每 100 帧一块，经三层步长 2 的二维卷积下采样，再接 18 层 Transformer，注意力限制在约 8 秒的窗口内。全部由 [nncoss-nn](#通用部件nncoss-corenncoss-nn-与-nncoss-audio) 的通用层组成。
  - 文本解码器：28 层 Qwen3，加载时逐层转成 nncoss-llm 模型，默认 INT8（支持 `--device gpu`／`--gpu`），`--precision f32` 只用于对拍。提示中的音频占位符换成编码器的输出，贪心解码。
- **长音频**：超过 5 分钟时在安静处切块，逐块识别后拼接。`--chunk-seconds` 改变块长。
- **上下文**：`--context` 给出专有名词、人名等，帮助识别。例如在测试录音中，“吻灵枢”默认识别成“稳灵书”，加上 `--context 吻灵枢` 后识别正确。
- **对话中的语音输入**：
  - 命令行与终端界面：`/listen <音频文件>`，可以把文件拖进终端；命令行 Tab 补全文件名。识别出的话作为这一轮的消息发出。终端界面在后台识别，Esc 停止。
  - 非交互：`nncoss chat --listen 问题.wav`，可以与 `--prompt` 交替给出。
  - 网页：见[本地 Web 统一工作台](#本地-web-统一工作台nncoss-studio)的语音输入与 `/audio` 语音工作台，页面不含 JavaScript。

```bash
cargo build --release -p nncoss-cli
target/release/nncoss asr 录音.m4a                                  # 输出文字
target/release/nncoss asr --verbose --language Chinese --context "吻灵枢" a.wav b.mp3
target/release/nncoss asr --json 会议.m4a                           # 每个文件一行 JSON
target/release/nncoss chat --listen 问题.wav                         # 用语音提问
```

实测（i7-9750H，12 线程，INT8）：

- 从目录加载约 6 s，峰值内存约 2.1 GB；从模型包加载约 2.5 s，峰值内存约 1.6 GB。
- 8.8 s 的中文录音用时 1.7 s，5.0 s 的英文录音用时 1.1 s，实时率约 0.2。

**验证**：`tools/check_asr.py` 与 PyTorch 参考实现对拍，没有导入官方 qwen-asr 包。

- 参考实现：梅尔特征用 transformers 的 WhisperFeatureExtractor；音频编码器按官方结构用 `torch.nn.functional` 另写；提示由模型目录的 chat_template 渲染；文本解码器用 transformers 的 `Qwen3Model`。
- 测试音频：中文 8.8 s（9 块、两个注意力窗口）、英文 5.0 s、只有一块的 0.73 s，以及指定语言加上下文的一例。
- 结果：
  - 梅尔特征的最大误差约 3×10⁻⁵；
  - 编码器输出的最大误差约 5×10⁻⁷；
  - 提示的 token 相同；
  - f32 下贪心生成的 token 完全相同，每步 logits 的最大误差约 1×10⁻⁴（logits 量级约 40）；
  - INT8 下每步的 top-1 都与参考一致，识别出的文字相同。

```bash
tmp/tts-env/bin/python -I tools/check_asr.py --audio 录音.wav --audio 录音.m4a
tmp/tts-env/bin/python -I tools/check_asr.py --audio 录音.wav --language Chinese --context "吻灵枢"
```

`cargo test -p nncoss-asr` 不需要模型，检查以下几项：

- 编码器输出长度的公式与官方一致；
- 输出解析、去重复与长音频切块；
- 命令行参数。

目前没有实现：

- 时间戳（官方的 ForcedAligner 模型）；
- 流式识别。

### 实时视觉质检（nncoss-vision）

`crates/nncoss-vision` 基于 `nncoss-nn` 通用二维视觉原语实现无锚框 FPN + RoIAlign 多任务质检引擎（好／坏主头、好果细类、坏果多标签缺陷与外观 Re-ID 嵌入），以及常速滤波追踪、跨图 Re-ID 持久身份档案、类型级不可逆坏果锁存状态机与椭圆三轴空间体积／理论重量估算。推理、纯 Rust 多任务自动微分训练（`nncoss vision train`，自动折叠 Conv+BN 并直写 `.nncoss`）、实时输入流（图片／目录／局域网 HTTP MJPEG／摄像头／视频）与端到端闭环验收（`nncoss vision verify --gpu`）均为 **100% 纯 Rust**，并直接内置于统一工作台 `nncoss web` 的 `/vision` 页面，详见[模型说明](docs/models.md#实时视觉质检模型板栗多任务原型)。

### 统一运行接口（nncoss-runtime）

每种模型（对话 `llm`、视觉质检 `vision`、语音识别 `asr`、语音合成 `tts`）实现同一个接口 `Task`：请求是 JSON 加上可选的输入字节，结果是 JSON 加上可选的输出字节，并支持流式回调。`nncoss-runtime` 只有一张“种类 → 加载函数”的注册表，同一份代码有三种入口：命令 `nncoss run`（支持 `--stream`、`messages` 与 `--device cpu|gpu|hybrid`）、原生动态库与静态库的 C ABI（含 `nncoss_runtime_run_stream`）、WASM 模块 `nncoss_runtime.wasm`（唯一的导入是宿主提供的按位置读取函数，模型包不必整个放进模块内存）。新的模型 crate 实现这个接口、在注册表里加一行，就在三种入口与 CPU、GPU 上都可用。

```bash
cargo build --release -p nncoss-cli
target/release/nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --input 录音.wav
target/release/nncoss run --model model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss --out 你好.wav '{"text": "你好"}'
target/release/nncoss run --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --device gpu '{"prompt": "The capital of France is"}'
target/release/nncoss run --model model/chestnut-vision/chestnut-vision-v1.nncoss --input 样本.png --out 标注.png '{"annotate": true}'
cargo build --release -p nncoss-runtime --target wasm32-unknown-unknown   # WASM 模块
python3 tools/check_wasm.py models --gpu                                  # WASM、原生 CPU 与 GPU 对拍
```

`--device gpu` 与 `--device hybrid` 经 Vulkan 计算（macOS 上需要 MoltenVK 的环境变量，见 [GPU](docs/gpu.md#用法)），WASM 模块只有 CPU。对话、视觉质检、语音识别与语音合成的 WASM、原生 CPU 与 GPU 结果对拍一致（文本/token 逐位一致，视觉检测框/概率与 TTS 波形在容差内一致，见[对拍结果](docs/benchmarks.md#统一接口的-wasm-与原生对拍)）。请求的字段、C ABI 与对拍方法见 [docs/runtime.md](docs/runtime.md)。

### 基准

`bench` 示例生成确定性的合成 decoder（tiny、small 两档，绑定 LM Head、带 QKV bias），测量模型加载、prefill 与贪心 decode 的中位耗时；WASM 脚本复用同一模型文件与 token 序列，两端输出的 `greedy_checksum` 应一致：

```bash
cargo run -p nncoss-llm --release --example bench -- --preset small
python3 tools/check_wasm.py bench --preset small
```

传入 `--model` 时改为测量真实模型：`--prompt`、`--decode` 设置 token 数，默认使用 temperature 0.6／top-k 20／top-p 0.95 采样，`--greedy` 改为贪心；输出 decode 的中位与最佳 tokens/s。`--tokens FILE` 从文件读取逗号或空白分隔的 prompt token；`--generate` 改为比较关闭与开启推测解码时 `Session::generate` 的速度，`--eos` 指定停止 token，贪心时同时检查两者输出是否一致。`--kv f32|f16|i8` 指定 KV Cache 精度；`--kv-compare` 配合 `--tokens` 以 f32 KV Cache 为参照，逐位置比较 f16 与 int8 的下一个 token 分布。`--sparsity SPEC` 启用 decode 时的输入通道稀疏化；`--sparsity-compare SPEC`（可重复）配合 `--tokens` 以完整计算为参照比较各稀疏设置。`examples/sparse_read.rs` 单独测量按块随机跳读内存时能省下多少时间。

基准用于记录基线与优化前后的对比，结果依赖具体机器，不构成性能承诺，也不纳入 CI 门禁。WASM 脚本的 decode 计时包含 Python 宿主逐 token 调用的开销。

在同一台 Intel Core i7-9750H 上，用逐位相同的权重与 llama.cpp、ncnn_llm、ncnn-MoE-Runtime 比较的结果见[速度对比](docs/benchmarks.md)。下表摘录 6 线程、256 token 提示、贪心生成 64 个 token 时的速度，单位为 tokens/s：

| 模型（同一份权重） | nncoss prefill / decode | 对照 prefill / decode |
|---|---|---|
| MNN-Pocket-0.3B Q8_0 | 445–466 / 79–80 | llama.cpp 290–309 / 69–72 |
| Qwen3-0.6B Q8_0 | 276 / 38–41 | llama.cpp 180–207 / 32–36 |
| Qwen3-0.6B INT8（ncnn） | 307 / 27–28 | ncnn_llm 397–401 / 17；加上 LM Head 修正后 396–397 / 30 |

### 导出模型

所有受支持的 Hugging Face 目录（`qwen3`、`qwen2`、`llama`、`mistral`、`qwen4_moe`、`qwen3_asr`、`qwen3_tts`、`nncoss_vision`）、单文件／分片 `.gguf`、ncnn_llm INT8 目录与旧版 `.nncossllm` 均统一由纯 Rust `nncoss pack` 转成 `.nncoss` 模型包，不依赖 Python、PyTorch 或 `safetensors` Python 包：

```bash
target/release/nncoss pack model/Qwen3-0.6B                                             # → model/Qwen3-0.6B-int8.nncoss
target/release/nncoss pack model/Qwen3-0.6B --out model.nncoss --precision q4           # 最小二乘 Q4（加 --calibration 启用纯 Rust GPTQ）
target/release/nncoss pack model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.gguf          # 流式打包 GGUF 为 4 KiB 连续专家页 .nncoss
target/release/nncoss verify inspect model.nncoss                                        # 检查清单、包与解码器大小及 SHA-256
```

导出 Q4 时可用 `--calibration` 做纯 Rust GPTQ 量化，再用 `nncoss train distill` 蒸馏，见[校准量化与蒸馏](#校准量化与蒸馏)。模型包与其中的解码器编码都是版本为 1 的原型格式，尚未承诺跨版本兼容。

### Rust 调用

```rust
use std::sync::Arc;
use nncoss_llm::{Model, SamplingConfig, Session};

fn generate(model_bytes: &[u8]) -> nncoss_llm::Result<Vec<u32>> {
    let model = Arc::new(Model::from_bytes(model_bytes)?);
    let mut session = Session::new(model, 4096)?;
    session.set_sampler(SamplingConfig {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
    }, 42)?;

    let prompt = vec![1, 2, 3];
    session.generate(&prompt, 128, &[4])
}
```

大模型可以从文件按固定大小分块加载，避免整文件缓冲区：

```rust
use std::fs::File;
use std::io::Read;
use nncoss_llm::{Model, ModelLoader};

fn load(path: &str) -> Result<Model, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let mut loader = ModelLoader::new(usize::try_from(file.metadata()?.len())?);
    let mut chunk = vec![0_u8; 1 << 20];
    loop {
        let length = file.read(&mut chunk)?;
        if length == 0 {
            break;
        }
        loader.write(&chunk[..length])?;
    }
    Ok(loader.finish()?)
}
```

### WASM ABI

宿主先通过 `nncoss_llm_alloc` 分配线性内存并写入模型，再调用 `nncoss_llm_model_load`；加载后可释放输入缓冲区。模型较大时改用分块加载：以模型总字节数调用 `nncoss_llm_model_loader_new`，分配一个固定大小的分块缓冲区，反复写入下一段数据并调用 `nncoss_llm_model_loader_write`，最后调用 `nncoss_llm_model_loader_finish` 取得模型句柄，并用 `nncoss_llm_model_loader_free` 释放加载器。`nncoss_llm_session_new` 创建独立会话，随后循环调用 `nncoss_llm_prefill`、`nncoss_llm_sample` 与 `nncoss_llm_decode`。若采样到 EOS，宿主停止循环且不再 decode 该 token。达到长度上限暂停时，最后一个已采样 token 尚未 decode；恢复同一会话前必须先 decode 它，或 reset 后重建上下文。Rust `Session::generate` 会自动提交所有返回的非 EOS token。

| 接口 | 用途 |
|------|------|
| `nncoss_llm_abi_version` / `nncoss_llm_last_error` | 查询 ABI 版本与当前线程最近的错误消息 |
| `nncoss_llm_alloc` / `nncoss_llm_dealloc` | 分配与释放供宿主写入的线性内存 |
| `nncoss_llm_model_load` / `nncoss_llm_model_free` | 整块加载模型与释放模型句柄 |
| `nncoss_llm_model_vocab_size` / `nncoss_llm_model_max_context` | 查询模型词表大小与最大上下文长度 |
| `nncoss_llm_model_loader_new` / `nncoss_llm_model_loader_write` / `nncoss_llm_model_loader_finish` / `nncoss_llm_model_loader_free` | 按声明的总长度分块加载模型；加载器须单独释放 |
| `nncoss_llm_session_new` / `nncoss_llm_session_free` | 创建与释放会话；会话在内部共享模型权重 |
| `nncoss_llm_prefill` / `nncoss_llm_decode` | 推进提示词与生成 token |
| `nncoss_llm_set_sampler` / `nncoss_llm_sample` | 配置采样并从最近 logits 选择 token |
| `nncoss_llm_copy_logits` / `nncoss_llm_session_position` / `nncoss_llm_session_reset` | 读取 logits、查询位置与重置会话 |

返回状态码的操作以 0 表示成功、负数表示失败；`nncoss_llm_alloc` 分配失败返回空指针。模型权重与 KV Cache 扩容的分配失败返回 `-9`，不再中止进程；prefill 失败时会话回退到调用前的位置并保留原有 logits，decode 失败不推进位置。Rust 的 `Error` 标记为 `#[non_exhaustive]`，后续可新增变体，已有状态码保持不变。错误指针在下一次 API 调用前有效。原生 release 的内部 panic 经 unwind 映射为 `-99`；`wasm32-unknown-unknown` 的内部 panic 按目标约定使当前调用 trap，不能依赖 `catch_unwind` 恢复。宿主必须使用匹配的分配长度释放缓冲区，不得并发调用同一会话。释放模型句柄不会销毁仍被会话引用的权重。

分块加载接口是 ABI 版本 1 的增量扩展，已有接口的签名与行为不变；宿主可通过导出符号是否存在判断其可用性。分块可以在任意字节处切分，累计写入不得超过声明的总长度。加载器报告模型格式、长度或分配错误后即释放已解析的权重，后续写入与 `finish` 返回同一错误；空句柄、空指针等参数错误不改变加载器状态。数据未写满就调用 `finish` 按截断处理。`finish` 无论成败只能调用一次，加载器句柄始终需要 `nncoss_llm_model_loader_free` 释放，模型句柄的生命周期与加载器无关。

当前已实现 Q4／INT8 权重量化、原生多线程、WASM SIMD128（与标量参考逐位一致）与统一运行时的流式 C ABI（`nncoss_runtime_run_stream`）及静态库产物；尚未实现 WASM 多线程与浏览器 JavaScript 宿主；GPU 推理见下文，支持 INT8、Q4 与 f32 模型。f32 权重约占每个参数 4 字节，Q4 约 0.53 字节，模型、KV Cache 与临时张量必须共同满足 wasm32 地址空间及宿主内存限制；超过 `isize::MAX` 字节的模型文件在 wasm32 上只能分块加载，权重总量接近或超过 4 GiB 的模型无法以当前 f32 格式装入 wasm32。

### GPU 推理（Vulkan）

内核用普通 Rust 编写，经 rustc（wasm32 LLVM IR）、`nncoss-gpuc` 与 LLVM 23 的 SPIR-V 后端编译成 Vulkan 计算着色器，由 `nncoss-gpu` 调度；macOS 上经 MoltenVK 运行。`GpuModel`／`GpuSession` 在 GPU 上运行 INT8、Q4 与 f32 模型的 prefill 与 decode，logits 与 CPU 推理逐位相同，已在 AMD Radeon Pro 555X 上用 Qwen3-0.6B INT8、Qwen3-0.6B Q8_0、MNN-Pocket-0.3B Q8_0、Qwen3-0.6B Q4、Qwen3-1.7B Q4、MNN-Pocket-0.3B-qat Q4、Qwen3-0.6B f32 与 MNN-Pocket-0.3B-qat f32 验证。f32 模型上 555X 的 prefill 约为 6 核 CPU 的 1.8 倍、decode 约 2 倍（Qwen3-0.6B f32：197.5 对 106–112、26.6 对 12.5–12.7 tokens/s）；INT8 模型只有 Qwen3-0.6B INT8 的 decode 快于 6 核 CPU（40.0 对 30.3 tokens/s），其余都更慢；555X 没有整数点积指令，Q4 模型的 prefill 与 decode 都慢于 6 核 CPU。原因、写法约束与支持范围见 [GPU](docs/gpu.md)。

nncoss-nn 的各种层也都有 GPU 内核，语音识别的编码器、语音合成的声码器与以后新增的模型由这些层组成，不需要另写 GPU 代码：`nncoss run --device gpu` 或 C ABI 的加载选项 `"device": "gpu"` 让整个模型在 GPU 上运行，结果与 CPU 逐位相同（[各种层与所有模型](docs/gpu.md#各种层与所有模型)）。

```sh
cargo run --release -p nncoss-gpu --example llm -- --model model.nncoss --tokens prompt.txt --compare
```

## 知识库与权重改写实验

这部分是“大脑与知识分离”的探索性实验：模型只负责理解和推理，知识放在外部文件里现查现学；同时尝试不经训练、直接改写权重或网络结构来改进模型。方向、判断标准与每项改动的原因见[决策记录](docs/decisions.md)，实验过程与结果见[实验记录](docs/brain-experiments.md)，用到的资料见[外部资料](docs/modelbook.md)，模型见[模型说明](docs/models.md)。以下工具都是实验原型，不属于框架的公开接口。

### 外部知识库：nncoss-knowledge

`crates/nncoss-knowledge` 提供命令行 `nncoss-know`，经 `nncoss-llm` 在 CPU 或 GPU（`--device gpu`／`--gpu`）上运行解码器，并把知识库作为工具交给模型使用：

- **知识库**：段落与模型自己写的笔记分别保存在 `passages.jsonl` 与 `notes.jsonl`，检索对全角／上下标／希腊字母做归一化，采用加权多粒度中文分词（trigram／bigram／非停用词 unigram）、高频模板词剪枝、BM25F 字段加权（来源与笔记问题加权，习题段落降权）、近重复抑制与结构化多查询 RRF 融合，并支持 `--source` 按来源过滤。
- **工具**：`search_knowledge` 检索，`write_note` 记笔记，可选的 `browse` 用 curl 打开公网网页并提取正文（拦截本机、私网、链路本地与云元数据地址及 DNS 解析结果，防止 SSRF）；调用格式沿用模型聊天模板并自动检测 EOS。模型抄进参数的 LaTeX 反斜杠不构成合法 JSON 转义时，会改成字面反斜杠后再解析；重复调用同一工具会被拦截，工具轮数用尽时告诉模型直接作答，再给它一次机会。
- **笔记依据检查**：按 IDF 加权检验笔记里的检索词依据度（至少 60% 出现在本题检索到的段落里），否则拒绝记录，避免把模型的臆测写进知识库。作答后若检索过资料，会再请模型归纳一条笔记（`--no-learn` 关闭）。
- **对照条件**：`--no-tools` 不提供工具；`--prefetch` 在作答前先用题目自动检索一次，作为“必然查到资料”的对照，配合 `--tool-rounds 0 --no-learn` 时模型只读这次预取的资料、各题互不影响；`--reference` 同样先用题目检索一次，但把查到的段落作为参考资料写在问题前面，不经过工具调用，配合 `--no-tools --no-learn` 时模型只读资料、不能再检索（1.7B 在 `--prefetch` 条件下常常坚持再次调用工具而不作答，见[实验记录 5.9](docs/brain-experiments.md#59-17b只读资料的两种写法)）；`--reply-prefix TEXT` 让第一轮回复由给定文字开头，模型接着写；`--think` 开启思考模式（默认按 Qwen 推荐的 temperature 0.6、top-k 20、top-p 0.95 采样，非思考模式默认贪心）；思考写满一轮的 token 仍未结束时，框架补上“思考时间有限，我现在根据已有的思考直接给出答案。”与 `</think>`，再让模型用最多 `--think-answer-tokens`（默认 512）个 token 作答。
- **把握不足才查书（单选题）**：`--consult-below P` 先不用工具作答，再在同一会话里追问“你的最终答案是哪个选项？只回答一个字母”，读出模型给 A–D 的概率；最高概率不低于 P 时采用这次回答，否则按其余选项（如 `--prefetch` 或 `--reference`）查资料重新作答。两次作答的记录都留在 transcript 中，`batch` 输出的 `confidence` 与 `consulted` 记录追问的把握和是否查了资料。阈值 0.8 在两组高考题上合计没有净收益（[实验记录 5.6](docs/brain-experiments.md#56-先自己作答没把握才查书)），这一方式只用于实验。

```bash
cargo build -p nncoss-knowledge --release
target/release/nncoss-know ingest --store modelbook/knowledge/store-base --input modelbook/knowledge/oiwiki.jsonl
target/release/nncoss-know search --store modelbook/knowledge/store-base --query "光合作用 产物"
target/release/nncoss-know ask --store tmp/store-try --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss \
  --question "光合作用的产物是什么？"
target/release/nncoss-know batch --store <知识库> --model <模型.nncoss> --input <题目.jsonl> --output <结果.jsonl>
target/release/nncoss-know prompt --input <题目.jsonl> --output <提示.jsonl> [--prefetch|--reference --store <知识库>]
target/release/nncoss-know probe --model <模型.nncoss> --input <batch 结果.jsonl> --output <把握.jsonl>
```

`ask` 与 `batch` 会把模型写的笔记存进 `--store` 指向的目录，试用时应先复制一份知识库。`prompt` 只输出模型开口前看到的完整提示，供测量脚本使用。`probe` 对 `batch` 已有的作答记录逐条追问最终选项，输出 A–D 的概率，追问与 `--consult-below` 相同，用来离线比较“把握不足才查书”等作答方式而不必重新作答；记录须以作答回复结束（`--no-learn`）。

### 权重改写：nncoss-edit

`crates/nncoss-edit` 提供命令行 `nncoss-edit`，按 JSON 改动计划直接改写对话模型包中的解码器（支持 f32、Q4、INT8 块长 32／64 与 bf16 嵌入），分词器等其余内容原样保留并在写出包时记录 `edits.json` 或 `merge.json`，不做任何训练：

- **缩放**：`{"op": "scale", "target": ..., "layer": ..., "index": [...], "factor": ...}`。支持 `mlp`（`up_proj` 行）、`gate`（`gate_proj` 行）、`kv_head`（`v_proj` 行）、`q_head`（`o_proj` 按块对齐的列）、`q_norm`、`k_norm`、`attn_norm`、`ffn_norm`、`final_norm`、`q_bias`、`k_bias`、`v_bias`、`token` 与 `lm_head`。写回前原子校验重复索引与浮点溢出；Q4 行 scale 不接受负数因子，INT8 负因子通过取反量化码保持还原系数非负。
- **删层与子层置零**：`{"op": "drop_layers", "layers": [...]}` 删除整层并重编号；`{"op": "drop_sublayer", "layers": [...], "part": "attention"|"mlp"}` 置零指定子层（推理时跳过）。
- **比较与融合**：`diff` 逐张量比较两个模型的差异；`merge` 按权重 `alpha` 线性融合两个同结构模型并支持 `--precision f32|int8`；`apply` 支持 `--dry-run` 预检。改动后默认用 `nncoss-llm` 的加载器检查模型能否加载，再原子地写出新文件。

```bash
cargo build -p nncoss-edit --release
target/release/nncoss-edit inspect model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss
target/release/nncoss-edit apply --input <模型> --output <新模型> --plan <改动.json> --edit '{"op": "drop_layers", "layers": [20]}'
target/release/nncoss-edit diff <模型A.nncoss> <模型B.nncoss>
target/release/nncoss-edit merge --a <模型A.nncoss> --b <模型B.nncoss> --alpha 0.5 --output <融合模型.nncoss>
```

### 测评与辅助脚本

Python 只承担薄的宿主调度、外部参考对拍与抽题判分辅助；全部核心计算、打包、量化、蒸馏、校验与训练逻辑均在 Rust 中实现。输出默认写到不入库的 `tmp/`。

| 脚本 | 作用 |
|------|------|
| `tools/check_wasm.py` | 统一薄 Python `wasmtime` 宿主，提供 `abi`、`golden`、`models`、`bench`、`run` 五个子命令 |
| `tools/check_docs.py` | CI 文档链接与标题锚点校验 |
| `tools/make_golden_llm.py` / `check_asr.py` / `check_tts.py` / `check_qwen4.py` | 外部 PyTorch／Hugging Face 参考对拍与黄金夹具生成（仅在手动对拍外部参考时使用） |
| `tools/quick_eval.py` | 快速考评，满分 100 分：随机抽 6 道高考客观题、2 道主观题、2 道 ACM 题，每题 10 分。ACM 程序在本机用官方测试数据判题；主观题由评审者按参考答案打分后用 `--finalize` 计分 |
| `tools/eval_gaokao.py` | 从 9 个单选题科目抽题并调用 Rust `nncoss-know` 作答与统计（`--split test|tune|wide`） |
| `tools/fetch_*.py` / `extract_passages.py` | 外部公开题库与教材下载、PDF 正文提取等本机资料整理辅助 |

> 2026-11 探索性实验阶段用于一次性离线 PyTorch 分析的 9 个测量脚本（神经元归因、删层、稀疏探索等）及被纯 Rust `nncoss pack`/`train distill`/`verify`/`nncoss-gpuc build`/`nncoss-web` 取代的导出与检查脚本已从主树移除，历史版本归档于提交 `e4b3627`。

## 示例模型

每个示例模型计划提供完整的参考实现：模型定义（位于 `nncoss-models`）、训练与推理程序、测试，部分附浏览器演示。实现完成后，它们将同时作为教程与各模块的验收标准；另需验证同一模型通过 WASM 接口与原生 C ABI 被不同语言调用。

| 模型 | 任务 | 数据 / 权重来源 | 重点展示 |
|------|------|-----------------|----------|
| MLP | 手写数字识别 | MNIST | 从零训练、浏览器推理 |
| LeNet-5 | 手写数字识别 | MNIST | 卷积网络、浏览器内训练 |
| ResNet-18 | 图像分类 | CIFAR-10 | 数据增强、GPU 训练、INT8 量化 |
| Transformer | 中文情感分类 | ChnSentiCorp | 嵌入、多头注意力、变长序列 |
| Tiny GPT | 唐诗生成（字符级） | 《全唐诗》 | 自回归生成、KV Cache、浏览器写诗 |
| ResNet-50 | 图像分类 | torchvision 预训练权重 | PyTorch 迁移、数值校验 |
| BERT | 中文文本表示 | Hugging Face `bert-base-chinese` | Hugging Face 迁移、下游微调 |

```bash
cargo run --release --example poetry -- train
cargo run --release --example poetry -- generate --prompt "心有灵犀"
```

## 模型迁移

迁移不只是「把权重读进来」：键名要对得上，布局要转换，数值要一致。吻灵枢规划将这三步整合为工具，并以参考实现和数值对拍验证迁移结果。

- **多种来源**：safetensors（PyTorch / Hugging Face）、PyTorch `.pt` / `.pth`（只解析张量数据，不执行任意代码）、ONNX 计算图、Hugging Face Hub（`config.json` + 权重）。
- **映射与转换**：内置常见模型的键名映射规则，也可用正则自定义；自动处理转置、NCHW / NHWC 布局、QKV 拆分与合并、数据类型转换。
- **数值校验**：与 PyTorch 导出的参考输入输出逐层比对，报告最大误差与余弦相似度，把差异定位到具体层。
- **双向互通**：ONNX 模型可直接推理，也可生成等价的 Rust 模型代码继续训练；nncoss 模型可导出为 ONNX / safetensors，回流到其他生态。

```rust
use nncoss::prelude::*;
use nncoss::migrate::{self, rules};

let mut model = models::resnet50(&Device::auto())?;

// 从 torchvision 权重迁移：按规则改名、转换布局，缺失与多余的键逐一报告
let report = migrate::safetensors("resnet50.safetensors")?
    .rules(rules::torchvision::resnet())
    .load_into(&mut model)?;
println!("{report}");

// 与 PyTorch 导出的参考输入输出逐层比对
migrate::verify(&model, "resnet50.reference.safetensors")?.assert_close(1e-4)?;
```

输出示意：

```text
迁移报告 · resnet50.safetensors → ResNet50
  已映射：267 / 320
  已忽略：53（*.num_batches_tracked，推理与微调都用不到）
  缺失：0 · 形状不符：0
数值校验 · 最大绝对误差 2.4e-5 · 余弦相似度 1.000000 · 通过（容差 1e-4）
```

规划中的迁移命令示意（尚未实现）：

```bash
# 迁移前先看一眼：键名、形状、参数量（ONNX 还会列出算子支持情况）
nncoss inspect resnet50.safetensors

# 映射 + 转换 + 数值校验
nncoss migrate resnet50.safetensors --model resnet50 \
  --verify resnet50.reference.safetensors -o resnet50-nncoss.safetensors
```

## 运行目标

以下均为规划目标，尚未完成平台验收。每个发布产物将列出已验证的平台、WASM 特性、可用算子与设备能力。

| 环境 | 运行方式 | 计算目标 | 典型用途 |
|------|----------|------|----------|
| 浏览器 | WASM 模块 + 浏览器宿主适配 | CPU；SIMD128 与 Web Worker 多线程按能力启用 | 端侧推理与微调 |
| Node.js · Deno · Bun · Cloudflare Workers | WASM 模块 + 对应宿主适配 | CPU；SIMD 按运行环境支持情况启用 | 边缘与 Serverless 推理 |
| WASI 运行时（Wasmtime、WasmEdge 等） | WASM 模块 + 匹配的导入接口或 WASI 适配 | CPU；声明所需 WASM / WASI 版本与特性 | 插件、沙箱化推理服务 |
| 桌面与服务器（Linux · macOS · Windows） | 原生可执行文件、动态库或静态库 | x86_64 / aarch64 等；可选 SIMD 与线程加速 | 训练、迁移、服务端推理与多语言嵌入 |
| 移动设备（Android · iOS 等） | 原生 AOT 库 + 平台语言桥接，或兼容的 WASM 运行环境 | CPU；按平台能力选择加速路径 | App 内推理与微调 |
| 嵌入式及其他平台 | 兼容的 WASM 运行环境，或 LLVM 目标与平台适配 | 按内存、操作系统服务与指令集裁剪能力 | 设备端计算 |
| 支持的原生 GPU | 宿主程序 + 编译后的设备内核 + 驱动适配 | Vulkan 设备（SPIR-V，已有内核原型）、OpenCL 设备（SPIR-V）、NVIDIA（NVPTX）、AMD（AMDGPU） | 加速训练与推理 |

> 浏览器共享内存多线程路径依赖 `SharedArrayBuffer` 与跨源隔离（COOP / COEP），并需相应 WASM 线程构建；另提供单线程产物。INT8 与 f32 模型的 Vulkan 推理已在 macOS（MoltenVK）的 AMD Radeon Pro 555X 与 Windows 的 RTX 4060 Laptop、Iris Xe 上验证，Q4 模型目前只在 555X 与 UHD 630 上验证，见 [GPU](docs/gpu.md)；Apple 芯片的 GPU 与浏览器 WebGPU 尚未验证，初期使用 CPU 路径。

## 设计原则

- **WASM 核心，双路径部署**：可移植核心与扩展以 WASM 分发，同时支持原生可执行文件、动态库和静态库。
- **编译基于 LLVM**：由语言前端与框架编译器处理输入语义，LLVM 负责优化和目标代码生成，LLD 负责链接。
- **语言无关的调用与扩展**：通过版本化 WASM 接口、原生 C ABI 与宿主桥接接入，各语言共享操作语义和资源约定。
- **AI 功能实现用 Rust，辅助脚本用 Python**：AI 生成或修改的框架与功能代码限于 Rust，脚本工具辅助只使用 Python；人类可用 C/C++ 等任意语言参与，实现须遵守接口与平台约定。
- **可移植性优先**：基础 CPU 路径与可选加速能力分别声明，跨平台的数值与功能一致性由测试验证。
- **错误跨语言可处理**：可恢复错误经接口返回状态码与消息，Rust 映射为 `Result`，其他绑定采用对应语言的错误处理方式；异常不得跨越 ABI 边界。
- **按需裁剪**：只编译用到的内核，借助 LLVM 的 LTO 与死代码消除，产物保持精简。
- **中文优先**：文档与示例中文先行；形状不匹配、设备不一致等常见错误附带中文排查建议。

## 项目结构

当前仓库中已有的内容：

```text
nncoss/
├── Cargo.toml              # workspace
├── crates/
│   ├── nncoss-core/        # 零依赖公共底座：数学、SHA-256、线程池、存储、采样、GGUF 解析与量化（含 Q4 最小二乘／GPTQ）核
│   ├── nncoss-llm/         # 统一因果语言模型引擎（f32／INT8／Q4／GGUF K-Quant／Qwen4-MoE／ncnn 导入／GPTQ），WASM（SIMD128）与原生，C ABI
│   ├── nncoss-cli/         # 统一命令 nncoss：chat、tui、web、train（含 distill）、tts、asr、vision、run、pack、verify、models
│   ├── nncoss-runtime/     # 统一运行接口：种类 → 加载函数的注册表，nncoss run、原生动态／静态库 C ABI 与 WASM 模块
│   ├── nncoss-nn/          # 通用部件：模型来源与模型包、权重读取、1D/2D 通用层、聊天模板、设备抽象、任务接口、分词器、矩阵乘
│   ├── nncoss-audio/       # 音频部件：WAV、重采样、梅尔频谱、播放
│   ├── nncoss-train/       # 语言模型训练：从头训练、全参数微调、LoRA、Q4 KL 蒸馏与断点续训（CPU，纯 Rust）
│   ├── nncoss-tts/         # 文本转语音：Qwen3-TTS 的 talker、多码本预测器与声码器（CPU／GPU／WASM）
│   ├── nncoss-asr/         # 语音识别：Qwen3-ASR 的音频编码器与文本解码器（CPU／GPU／WASM）
│   ├── nncoss-vision/      # 实时视觉质检：多任务检测／分类／Re-ID、不可逆坏果锁存、体积重量估算、纯 Rust 训练与流式监控（CPU／GPU／WASM）
│   ├── nncoss-chat/        # 命令行、终端界面、对话引擎、模型工作台与工具（CPU／GPU／协同，流式输出）
│   ├── nncoss-web/         # 统一多模态浏览器工作台 nncoss Studio（零 JS：对话／视觉／语音／模型中心）与纯 Rust HTTP 集成测试
│   ├── nncoss-knowledge/   # 外部知识库、BM25F/RRF 检索与笔记（CPU／GPU／协同），命令行 nncoss-know
│   ├── nncoss-edit/        # 改写模型包中解码器的权重、删层与 diff／merge，命令行 nncoss-edit
│   ├── nncoss-gpu-kernels/ # GPU 内核（no_std Rust）：decode、prefill 与通用层，经 LLVM 编译为 SPIR-V
│   ├── nncoss-gpuc/        # 把内核的 LLVM IR 改写为 SPIR-V 后端的形式，并由 `nncoss-gpuc build [--check]` 驱动完整构建与哈希校验
│   └── nncoss-gpu/         # Vulkan 运行时与 GpuModel/GpuSession，嵌入生成的 SPIR-V
├── modelbook/              # 外部资料：测验题、课本清单、OI Wiki；课本 PDF 与知识库只保存在本机
├── docs/                   # 文档：决策记录、速度基准、外部资料、模型、模型包格式、统一运行时、实验记录、GPU、CI/CD 验收、命名
├── tools/                  # 薄辅助脚本（Python）：wasmtime 宿主、文档校验、外部 PyTorch 参考对拍与公开资料下载／考评
├── model/                  # 本地模型文件，不入库，来源见 docs/models.md
└── tmp/                    # 临时数据：实验输出、日志与中间文件，不入库
```

以下模块、绑定和示例目录仍是规划结构：

```text
nncoss/
├── src/                  # 门面 crate nncoss：统一 API，按 feature 组合各模块
├── crates/
│   ├── nncoss-engine/    # 引擎：张量、自动微分、内存管理、设备调度
│   ├── nncoss-kernels/   # 内置算子与参考实现：AI 使用 Rust，编译为 WASM
│   ├── nncoss-compiler/  # 编译器：WASM → LLVM IR → CPU 机器码 / GPU 内核
│   ├── nncoss-infer/     # 推理：图捕获与优化、整模型编译、量化、推理会话
│   ├── nncoss-models/    # 示例模型：MLP、LeNet、ResNet、Transformer、GPT、BERT
│   ├── nncoss-migrate/   # 模型迁移：多来源导入、映射与转换、数值校验
│   ├── nncoss-abi/       # Rust 实现的版本化接口：WASM 接口与原生 C ABI
│   └── nncoss-extensions/ # 扩展协议、注册与能力校验
├── bindings/             # 各语言绑定；非 Rust 程序代码由人类维护
│   ├── js/               # JavaScript / TypeScript SDK
│   └── python/           # Python 绑定；其他语言按需加入
└── examples/             # 可运行示例：mnist、cifar10、poetry、web-mnist、web-poetry……
```

## 路线图

路线图按可验证的纵向切片推进：每个阶段以可运行产物、可复现测试和明确的支持范围为完成标准。后续能力可以先行设计，但在对应验收完成前不作为已支持功能宣传。

- [ ] **v0.1 最小计算与双路径验证**：限定 f32 张量、逐元素 / 归约 / 矩阵乘标量内核和固定结构 MLP 前向计算，形成最小张量与会话接口草案；实现一种 WASM 运行时路径和一个原生 CPU 的 LLVM AOT 可执行产物。验收：同一组输入与权重在两条路径上通过数值对拍，并记录目标特性、工具链版本和误差容限
- [ ] **v0.2 MNIST 训练闭环**：实现反向自动微分、Linear、交叉熵、SGD、数据加载、基础训练循环与断点保存。验收：MLP 在 MNIST 上完成训练、断点恢复和推理，同一模型在 WASM 与已支持原生 CPU 上获得容差内一致的结果
- [ ] **v0.3 多语言调用与扩展**：提供版本化 WASM 接口和 C ABI，补齐原生动态库与静态库，加入语言绑定、WASM 扩展与原生扩展注册、宿主回调。验收：至少两种宿主语言调用同一 MNIST 模型并使用同一 WASM 算子扩展；非 Rust 语言绑定由人类贡献
- [ ] **v0.4 推理与部署**：图捕获与优化、整模型 WASM 编译、原生模型库与可执行产物、推理会话。验收：同一模型经浏览器、原生程序及外部语言绑定获得容差内一致的结果
- [ ] **v0.5 模型迁移**：明确 PyTorch / Hugging Face / ONNX 支持范围，实现映射规则、数值校验与迁移工具。验收：ResNet-50 / BERT 参考模型迁移及逐层校验
- [ ] **v0.6 GPU 与高级推理**：按后端逐步验证内核子集，接入 NVPTX / AMDGPU / SPIR-V，推进 f16、INT8 与 KV Cache。验收：受支持算子的 CPU / GPU 对拍、训练与推理基准
- [ ] **v1.0 稳定**：冻结公开 API 与 ABI，发布平台及扩展兼容性矩阵、中文文档和多语言接入教程
- **持续扩展**：移动与嵌入式平台适配、更多语言绑定、Apple GPU 与浏览器 WebGPU 路径、riscv64 向量扩展调优

## 名字由来

| 名字 | 拆解 | 出处 |
|------|------|------|
| **nncoss** | **nn**（neural network，神经网络）+ **coss**（吻） | *coss* 为古英语名词"吻"，动词作 *cyssan*，后演变为现代英语 *kiss* |
| **吻灵枢** | **吻** + **灵枢**（神经中枢） | 吻，《说文解字》释"口边也"；灵枢，即《黄帝内经·灵枢经》，主论经络腧穴 |

合起来，便是「神经网络之吻」。取古形 *coss* 而不用 *kiss*，既为简短，也为添一层时间的浪漫——千年以前的吻，至今未变。

中文名读作 wěn líng shū。动词前置，有《楚辞》句式之韵，如一声私语；乍看又像医典篇目、针灸穴名。灵枢古称《针经》——一吻落下，正中穴位，一针见血。

古人早有"网络"之梦：经络之中气血传信，《华严经》里因陀罗网宝珠互映，《列子·汤问》中偃师造出能歌善舞的假人。吻灵枢借这些旧梦，做一件新事。

完整的词源考据与文化背景见 [docs/naming.md](docs/naming.md)。

### 命名彩蛋

深度学习里的几个术语，恰好都能读出另一层意思：

| 术语 | 技术含义 | 另一层意思 |
|------|----------|------------|
| 深吻 · deep kiss | 深度学习（deep learning） | 深度学习之吻 |
| 激活 · activation | 激活函数，决定神经元是否被点亮 | 一吻激活 |
| 嵌入 · embedding | 把离散符号映射为稠密向量 | 你嵌入我心里 |
| 收敛 · converge | 损失趋于稳定，训练完成 | 爱已定 |

所以训练收敛时，吻灵枢会在日志末尾轻轻补上一句：「梯度下降千万次，终于收敛于你。」（可关闭）

## 参与贡献

项目刚刚起步，欢迎围绕平台适配、调用接口、扩展协议与神经网络能力讨论设计。代码贡献请先开 Issue 对齐方案，再提交 PR。

- **AI 贡献**：遵循 [多语言精准分工架构](docs/polyglot.md) 与 [AGENTS.md](AGENTS.md)——跨端运行时与原生训练使用 Rust（**训练必须由 `nncoss` 自身实现，严禁使用外部训练框架**），零 FFI 形式化微核（`verified/`）使用 Rattle，可选 GPU 编译器后端可使用 C++（LLVM/MLIR）或 Slang/WGSL，前端默认保留零 JS 安全页并允许按需渐进增强轻量 TypeScript，Python 仅限数据与验证辅助脚本。
- **人类贡献**：人类可以使用 Rust、C/C++、Python、JavaScript 等任意语言，维护相应语言的绑定、示例与工具，并声明所需工具链和运行环境。
- **AI 提交流程**：默认在独立工作分支修改、验证和提交，通过 PR 合并进入主分支。只有人类明确确认允许直接提交主分支时才可例外，授权限于已确认的范围。未配置远程仓库或无法创建 PR 时，保留工作分支并说明情况。
- **CI/CD 验收**：PR 最新提交必须通过 GitHub 上全部必需的 CI/CD 验收检查，才能合并。检查未配置、未运行、失败、取消、跳过或状态不明时均不得合并；本地检查通过不能替代 GitHub 验收。需在 GitHub 规则集或分支保护中配置相应的合并门禁。
- **接口与平台**：贡献需遵守版本化调用或扩展协议。可移植核心与 WASM 扩展需通过所声明的 WASM / 原生路径测试；平台专用扩展需明确支持范围并在对应平台验证。
- **验证与示例**：新内核需附带标量参考实现和数值对拍；新语言绑定需验证资源释放与错误传递；新功能需附带可复现示例。

AI 协作的仓库规则见 [AGENTS.md](AGENTS.md)。当前 CI/CD 验收检查范围（文档、原生／WASM LLM 与统一运行时对拍、GPU lavapipe 与多平台发布）、本地运行方式及 GitHub 门禁配置见 [CI/CD 验收](docs/ci.md)。

## 致谢

吻灵枢的设计借鉴了 Rust 生态中的 [burn](https://github.com/tracel-ai/burn)、[candle](https://github.com/huggingface/candle) 与 [tract](https://github.com/sonos/tract)；LLM 会话与 KV Cache 原型参考了 [ncnn](https://github.com/Tencent/ncnn) 和 [ncnn_llm](https://github.com/futz12/ncnn_llm)；WASM 到本机代码的编译思路参考了 [WAMR](https://github.com/wasm-micro-runtime/wasm-micro-runtime)、[WasmEdge](https://github.com/WasmEdge/WasmEdge) 等基于 LLVM 的 AOT 编译器；整个项目构建于 [LLVM](https://llvm.org/) 之上，在此致谢。

## 许可证

尚未设置许可证。

---

<div align="center">
<sub>始于 2026 年秋。千年古词，一吻如新。</sub>
</div>
