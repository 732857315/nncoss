# nncoss 开发约定

## 项目定位

吻灵枢（nncoss）是基于 WebAssembly、以 LLVM 为编译基础的跨平台神经网络框架。设计目标包括 WASM 与原生二进制部署，以及任意语言的调用和扩展。原生产物涵盖可执行文件、动态库与静态库。

## 编码语言与多语言精准分工

`nncoss` 采用**按层精准分工的多语言架构**（详见 [多语言精准分工架构](docs/polyglot.md)），每一层只使用最匹配其工程与验证诉求的语言，不强求单一语言包打天下，也不引入无边界语言混写：

1. **形式化可信微核层（`verified/`）—— Rattle（`.rt` + `specs/*.antt` + Bazel）**：
   - 仅用于**零外部依赖、零 FFI**、具有强安全边界或严格数学不变量的微型逻辑核（如不可逆坏果锁存状态机 `QualityVerdict`、自治进化宕机复原锚点环、GGUF/`.nncoss` 二进制头防溢出校验、标量真值核）。
   - 采用双轨闭环：一方面保留官方 `anthropics/rattle` 规范的 `MODULE.bazel` / `BUILD.bazel` / `specs/Lib.antt` 供 `x86-64 Linux` 原生 AnTT 机器码证明；另一方面将等价零 `unsafe` 逻辑同步到 `nncoss-core::verified`（附 `#[cfg(kani)]` 形式化证明钩子与属性测试），保障 macOS / Windows / Linux / ARM64 / WASM 全平台一致编译。
2. **编译器与 GPU 算子生成层（`nncoss-gpuc`、`nncoss-gpu-kernels`）—— Rust 主前端 + 可选 C++（LLVM / MLIR 原生 API）与 Slang / WGSL**：
   - 保持现有纯 Rust 编译的 110 个 0-ULP SPIR-V 核稳定基线（另含 5 个 `--approximate` 快速路径核，共 115 个）；扩展多 GPU 后端（Vulkan / CUDA / Metal）与自动算子融合时，允许引入 C++（LLVM / MLIR）或 Slang / WGSL 算子源，产物经 `spirv-val` 与 CPU 标量核对拍后接入运行时，同时服务推理与 `nncoss` 自身 GPU 训练。
3. **跨端推理与原生训练核心层（`nncoss-core` → `nncoss-gpu` → `nncoss-nn` → `nncoss-llm` → 上层模态 crate 与 `nncoss-runtime`）—— Rust**：
   - **训练铁律：不允许使用外部语言或外部框架（如 PyTorch / JAX）承担模型训练，`nncoss` 必须自身完整支持训练**（含 `nncoss-nn::autograd`、`nncoss-train` 的 SFT/DPO/GPU 卸载、`nncoss-vision` 原生多任务 CPU/GPU 级联训练，以及 `nncoss-edit evolve` 非传统自治进化）。
   - 推理与训练核心继续坚守 Rust 底座，保证单二进制分发、零依赖底座、CPU / GPU / WASM 0-ULP 逐位一致以及稳定的 C ABI / WASM 接口。
4. **交互工作台前端层（`nncoss-web`）—— Rust 服务端 + 零 JS 安全回退 + 可选轻量 TypeScript / Canvas / WebGPU**：
   - 默认保留零 JavaScript 纯 HTML5 + CSS3 高安全回退页；当需要交互式参考尺标定、实时画框审图或浏览器端 `nncoss_runtime.wasm` / WebGPU 预览时，允许在严格同源与 CSP 约束下按需渐进增强轻量 TypeScript 模块。
5. **工程辅助与验证脚本层（`tools/`）—— Python**：
   - 仅限数据清洗与标注整理、数值/黄金基准对拍、文档与可信微核校验、`wasmtime` 宿主测试与构建编排，**严禁用于承担 `nncoss` 模型训练**。
6. **文档与人类扩展**：Markdown 文档与非程序配置由 AI 与人类共同维护；人类作者亦可通过 WASM 接口、原生 C ABI 或宿主桥接使用任意语言编写外部绑定与扩展。

## 分支、提交与合并

- AI 开始修改前先确认当前分支，默认在独立工作分支完成修改、验证和提交。通常的“提交”或“本地提交”请求按工作分支提交处理。
- AI 的改动默认只能通过 PR 合并进入主分支。主分支包括 `main`、`master` 或仓库实际默认分支；不得直接在主分支创建提交或直接推送，也不得通过本地合并、变基、挑选提交等方式绕过 PR。
- 只有人类明确确认允许 AI 直接提交主分支时才可例外。按已确认的变更与操作范围执行，该授权不自动扩展为后续任务的永久许可。
- 未配置远程仓库或暂时无法创建 PR 时，将改动保留在工作分支并说明情况，不能自行改为直接提交或合并主分支。

## GitHub CI/CD 验收

- PR 合并前，必须在 GitHub 上完成 CI/CD 验收：针对 PR 最新提交的全部必需检查均已完成并通过，才允许合并。
- 必需检查尚未配置、未触发、执行中、失败、取消、跳过或状态无法确认时，都不能视为验收通过，也不允许合并。本地检查通过不能替代 GitHub 验收结果。
- PR 新增或修改提交后，需确认新提交对应的验收结果，不得沿用旧提交的通过状态。
- GitHub 仓库需通过规则集或分支保护，将验收检查设为主分支合并的必需条件。AI 不得自行关闭、弱化或绕过这些检查；人类对直接提交的授权不自动包含对 CI/CD 验收要求的豁免。
- 验收范围随项目阶段与变更内容确定：文档阶段检查文档与规则一致性；实现就绪后纳入适用的 Rust 构建、测试、WASM 与原生目标验证、数值对拍，以及发布或部署流程检查。
- 未连接 GitHub 或尚未配置必需检查时，只能记录规则与完成本地验证，不得声称 GitHub 门禁已生效或已经通过验收。

## 接口与可移植性

- 对外能力通过版本化 WASM 接口、原生 C ABI 或宿主桥接开放。各层功能实现遵守上述多语言精准分工，调用者和人类扩展作者可以选择任意语言。
- 扩展需声明接口版本、输入输出约束、设备能力、运行依赖和支持平台。WASM 可移植扩展、原生扩展及宿主回调分别遵守对应的生命周期与内存约定。
- 框架采用五层无环架构（`nncoss-core → nncoss-gpu → nncoss-nn → nncoss-llm → 上层 crate`）：零依赖底座（数学、SHA-256、线程池、存储、采样、GGUF 解析与量化核）放在 `nncoss-core`，模型共用的通用部件（模型包与 `Source`、权重读取、1D/2D 与 MoE 量化感知通用层、分词器与聊天模板、设备与 `Task` 接口）放在 `nncoss-nn`，音频处理放在 `nncoss-audio`，统一因果语言模型解码器（稠密快路径与模块化 MoE）放在 `nncoss-llm`，按配置与张量形状工作，不为单个模型特化；模型 crate 只描述部件怎样连接。
- 每个模型都要能在 CPU、GPU（含可选 CPU+GPU 协同）与 WASM 上运行，而且由通用部件提供，不为单个模型另写：前向用 `nncoss-nn` 的 `Array` 与各层的 `run` 写一次，因果语言模型统一用 `nncoss-llm` 的 `Decoder` 会话，模型实现 `Task` 并在 `nncoss-runtime` 注册。新增的层同时提供 CPU 实现与 GPU 内核（暂时没有内核时在 CPU 上计算并说明），运算顺序在各目标上保持一致。
- LLVM 负责优化和目标代码生成；WASM 到 LLVM IR 的转换与 GPU 内核约束属于框架自身的编译器设计。

## 目录约定

- `verified/` 存放 Rattle 形式化可信微核（`.rt`、`specs/*.antt`、`MODULE.bazel`、`BUILD.bazel`），只收零外部依赖、零 FFI 的高危安全与强不变式核心，由 `tools/check_verified_kernels.py` 纳入 CI 校验。
- `modelbook/` 存放外部资料（测验题、课本、算法资料及由其生成的知识库）。可以再分发的部分入库；受版权保护或可重新获取、生成的部分只保存在本机并列入 `.gitignore`，获取方法写进 `docs/modelbook.md`。
- `docs/` 存放根目录 README 与 AGENTS.md 以外的全部文档。方向、判断标准与重要改动的原因记入 `docs/decisions.md`。
- `tmp/` 存放临时数据：实验输出、日志与中间文件，不入库。项目相关的下载与中间文件都放在仓库内的这几个目录，不放到仓库外或系统临时目录。
- `model/` 只存放本地模型文件，不入库，来源与生成方法写进 `docs/models.md`。

## 当前阶段与验证

- 当前仓库处于早期实现阶段（共 18 个 crate）：`nncoss-core` 提供零依赖基础与量化核；`nncoss-gpu`、`nncoss-gpuc`（含标量数值核 WASM→LLVM IR 前端 `nncoss-gpuc wasm`）与 `nncoss-gpu-kernels` 提供 Vulkan SPIR-V 编译器与 GPU 运行时；`nncoss-nn` 与 `nncoss-audio` 是各模型共用的通用部件；`nncoss-llm` 提供已经过原生与 WASM 对拍的 f32／INT8／Q4、分片 GGUF 与 Qwen4-MoE 统一因果语言模型引擎；`nncoss-vision`、`nncoss-diffusion`、`nncoss-tts`、`nncoss-asr` 实现实时视觉质检、配置驱动扩散／流匹配生成与语音能力，经 `nncoss-runtime` 在命令行、原生 C ABI 与 WASM 上统一运行；`nncoss-cli`、`nncoss-chat`、`nncoss-web`（统一多模态零 JS 浏览器工作台）、`nncoss-train`、`nncoss-knowledge` 与 `nncoss-edit`（含 `evolve` 自治自我进化引擎）是基于它们的工具与实验原型。其余未实现的 API、命令、绑定与平台支持仍应标为草案或规划，不描述为已经可用。
- 文档变更检查术语、内部链接和示例的一致性。对变更涉及的 WASM 与原生目标执行相应验证；具体模型、平台专用实现只承诺其已声明并验证的支持范围。
