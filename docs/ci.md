# CI/CD 验收

当前仓库包含设计文档、2 个 Rattle 形式化可信微核（`verified/`）与 19 个 Rust crate：零依赖底层底座 `nncoss-core`、Vulkan GPU 编译器与运行时（`nncoss-gpu-kernels`、`nncoss-gpuc`、`nncoss-gpu`）、通用部件 `nncoss-nn` 与 `nncoss-audio`、统一因果语言模型引擎 `nncoss-llm`（稠密快路径、混合／MoE 模块化路径与纯 Rust GGUF 加载）、受信任外部插件边界与运行时（`nncoss-plugin`），以及基于它们的 `nncoss-chat`、`nncoss-cli`、`nncoss-train`、`nncoss-tts`、`nncoss-asr`、`nncoss-vision`、`nncoss-diffusion`、`nncoss-runtime`、`nncoss-web`、`nncoss-knowledge` 与 `nncoss-edit`。验收由 [CI 工作流](../.github/workflows/ci.yml) 中的 `docs-acceptance`、`llm-acceptance` 与 `gpu-acceptance` 三个必需检查完成。工作流在 PR 更新、`main` 推送及手动触发（`workflow_dispatch`）时运行，不按修改路径跳过检查，并通过 `concurrency` 在 PR 连续推送时自动取消过期的在途任务；Cargo 依赖与构建产物通过按 commit SHA 固定的 `Swatinem/rust-cache` 缓存加速。多平台发布由 [Release 工作流](../.github/workflows/release.yml) 承担。

## 文档检查

[Python 校验脚本](../tools/check_docs.py)使用标准库，在 Python 3.9 及以上版本运行。从仓库根目录执行 `python3 tools/check_docs.py` 可完成相同的本地检查：

- 必需文档存在、可按 UTF-8 读取且非空。
- Markdown 围栏代码块闭合，无未解决的合并冲突标记。
- 行内 Markdown 链接所指向的仓库文件或目录存在。
- Markdown 链接中的标题锚点存在，支持中文标题及重复标题的数字后缀。

脚本处理当前文档使用的 `#` 标题、行内链接及围栏代码块；外部链接可用性、引用式链接、HTML 锚点和代码草案的可执行性不在自动检查范围内。新增其他 Markdown 语法时需同步扩展校验。框架定位、术语、示例与 [开发约定](../AGENTS.md)的一致性还需在 PR 中人工或 AI 审阅。

`docs-acceptance` 同时运行 [形式化可信微核校验脚本](../tools/check_verified_kernels.py)（`python3 tools/check_verified_kernels.py`）与 `python3 -m py_compile tools/*.py`，逐提交核对 `verified/` 下每个 Rattle 微核的 `MODULE.bazel` / `BUILD.bazel` / `specs/Lib.antt` / `src/lib.rt` 完整性、`#![no_std]`/`#![total]`/`#![never_panics]` 声明、零 `unsafe`、零 `extern` FFI、形式化 `requires`/`ensures` 契约，以及与 `crates/nncoss-core/src/verified.rs` 的 100% 函数名同步。

文档验收不代表框架能力已经实现。其他框架模块实现就绪后，需继续增加适用的 Rust 构建、测试、WASM 与原生目标验证、数值对拍及发布或部署检查。

## LLM 原型检查

`llm-acceptance` 执行以下检查：

- `cargo fmt --all --check`。
- `cargo clippy --workspace --exclude nncoss-gpu --exclude nncoss-gpuc --exclude nncoss-gpu-kernels --all-targets -- -D warnings`；全部 9 个 WASM 目标 crate（`nncoss-core`、`nncoss-nn`、`nncoss-audio`、`nncoss-llm`、`nncoss-asr`、`nncoss-tts`、`nncoss-vision`、`nncoss-diffusion` 与 `nncoss-runtime`）另在 `wasm32-unknown-unknown` 目标上直接执行 Clippy。
- 执行单次并行的 `cargo test --workspace --exclude nncoss-gpu --exclude nncoss-gpu-kernels` 与 `cargo test -p nncoss-llm --release`，覆盖全部非 GPU crate 的单元测试与集成测试：
- 执行 `cargo test -p nncoss-core`，覆盖零依赖数学近似（exp/tanh/erf/sin）、FIPS 180-4 SHA-256、采样器、统一线程池、分片 GGUF 解析与 K-Quant／Q4 最小二乘／GPTQ 编码核（标量与 AVX2 逐位一致）。
- 执行 `cargo test -p nncoss-vision`，覆盖多尺度视觉前向与 Conv+BN 折叠、有限差分梯度校验、纯 Rust 导出 `.nncoss` 闭环、椭圆体积／重量标定、跨图 Re-ID、不可逆坏果锁存状态机与持久档案校验。
- 在 debug 与 release 下执行 `cargo test -p nncoss-llm`，覆盖模型解析与非法头字段、分块加载在各特性组合、每个二分切点、每个截断长度与各错误路径上同整块加载的一致性、手算 RoPE 与 GQA 头映射、采样、KV Cache 扩容失败与回退、prefill／decode 失败后的状态保持，以及多层 GQA 模型各特性组合上的增量解码与无缓存参考前向对拍；纯 Rust GPTQ 校准量化与 ncnn_llm INT8 目录导入；int8 KV Cache 的按行缩放与扩容、注意力在 f32／f16／int8 三种缓存上与标量参考逐位一致、Hadamard 旋转的正交性，以及 int8 缓存下的 logits 与参考前向的偏差；输入通道稀疏化的按列副本在全保留时与稠密 Q4 内核一致、丢弃通道时等于把这些输入置零后的稠密结果，标量与 AVX2 路径一致，拼接矩阵与多任务分行正确，会话中全保留时与稠密 decode 一致、各部分可单独启用，非 Q4 模型与非法比例被拒绝，并验证 release 的原生 ABI panic 映射、分配错误回归和测试模型与已提交夹具逐字节一致。
- 执行 `cargo test -p nncoss-web`，覆盖表单解码（含 multipart 与上传的文件）、HTML 转义、Cookie、mock 对话历史、重试（`/retry`）、导出（`/export`）、重置、主题切换（`/theme`）、多对话管理（`/chat/new`、`/chat/select`、`/chat/delete`）、实时参数设置（`/chat/settings`）、计算设备切换（`/device`、`/vision/device`）、统一工作台路由（`/`、`/vision` 三标签、`/audio`、`/models` 防路径遍历校验）、NaN／CRLF 输入防护，朗读播放器与 `/speech` Range 响应，以及纯 Rust 集成测试 `tests/web_ui.rs`（以 `--mock` 拉起本地 HTTP 服务，验证 `/healthz`、对话全链路、Cookie 隔离及 `/vision`、`/vision/panel`、`/vision/status.json`、`/audio`、`/models` 路由，不加载模型）。
- 执行 `cargo test -p nncoss-knowledge`，覆盖 Unicode 归一化、加权多粒度中英文检索分词与 BM25F／RRF 排序、段落导入与笔记持久化、笔记去重与 IDF 加权依据检查、工具调用解析（含 LaTeX 反斜杠的容错）、模板与动态 EOS、资料写进提问的提示格式、追问把握的选项概率归一化，以及防 SSRF 网页抓取与正文提取，不加载模型、不访问网络。
- 执行 `cargo test -p nncoss-chat` 与 `cargo test -p nncoss-cli`：对话引擎的流式输出、停止、多轮的 KV Cache、上下文上限、换模型与重放、重新生成、会话快照保存与恢复；内置工具（含 `current_time` 与 `search_knowledge`）；模型列表与查找；共用的命令与参数（含 `/listen`、`--listen`、`--knowledge`、`--resume`，以及拖入终端的文件路径的引号与转义）；`nncoss pack` 的参数、多架构目录打包、默认输出路径与拒绝不支持的模型；终端界面的输入框、Tab 补全、排版、按键、选模型与后台识别语音（在 `TestBackend` 上绘制）。GPU 的对比在没有 Vulkan 时跳过，在 `gpu-acceptance` 中运行。
- 执行 `cargo test -p nncoss-nn`（不需要模型）：
  - 矩阵乘的各种转置与形状与朴素乘法一致；
  - safetensors 的 f32、f16 与 bf16 读取，分片索引与前缀的名字解析（拒绝指向别的目录的分片）；
  - 一维卷积（步长、膨胀、两侧与因果填充、深度可分离与分组）、跨块边界的一维转置卷积（各种裁剪）与二维卷积（含交换空间轴）与按定义逐项求和一致；
  - 线性层与输入重排、LayerNorm／RMSNorm、各种激活、SnakeBeta 用的 sin² 与 GELU 用的 erf 近似、嵌入与码本、注意力的四种掩码与两种 RoPE 配对、正弦位置编码、维度重排、HF 配置的读取；
  - 统一任务接口的请求字段检查、流式回调、聊天模板自动识别（ChatML／Llama 3／Mistral／Raw）、加载选项（含 `device`、`gpu_precision`、`gpu_preference`）的解析与按位置读取的存储；GPU 上各种层的对拍（`gpu_tests`）与 GPU 会话的复用在没有设置 `NNCOSS_GPU_REQUIRED` 时跳过，在 `gpu-acceptance` 中运行；
  - nncoss 模型包（[format.md](format.md)）：用一个很小的 Qwen3 结构目录生成 f32 与 INT8 的包，从包加载的 logits 与从目录加载完全相同，没有读过的文件不进包、只在解码器中用到的张量不另存，精度与种类不符时报错，查找模型包，两次生成逐字节相同，截断或改坏的文件报错；模型中的文件名不能指向包外。
- 执行 `cargo test -p nncoss-audio`：WAV 的各种位深与 WAVE_FORMAT_EXTENSIBLE、多声道混合与写回；重采样保留通带内的正弦并滤掉会混叠的高频；梅尔刻度的往返、单音的能量落在对应的梅尔带、Whisper 对数梅尔的帧数与动态范围。
- 执行 `cargo test -p nncoss-train`（用合成模型，不需要下载）：
  - 训练的前向与推理的 logits 逐位置一致；
  - 全参数与 LoRA 的每个张量的梯度与数值差分一致，LoRA 并入前后输出相同；
  - 小模型能记住训练的序列，LoRA 训练降低损失且不改原模型；
  - 写出的模型能被加载器读回，量化模型能还原成 f32；
  - 对话数据按模板只学助手的回答与验证集确定性切分；分批不超过行数上限；AdamW、确定性裁剪与学习率计划；纯 Rust Q4 KL 蒸馏降低 KL 且逐位保留 4-bit 值与组倍率；全参数与 LoRA 断点原子保存与逐位精确恢复；命令行参数检查。
- 执行 `cargo test -p nncoss-tts`（不需要语音模型）：Markdown 转朗读文本与句子切分，`nncoss tts` 的参数解析。
- 执行 `cargo test -p nncoss-asr`（不需要识别模型）：编码器输出长度与官方公式一致，输出中语言与文字的解析、失控重复的去除、各块语言的合并，长音频在安静处切块，argmax 取第一个最大值，`nncoss asr` 的参数解析。
- 执行 `cargo test -p nncoss-runtime` 与 `cargo test -p nncoss-plugin`，覆盖注册的种类与加载选项（种类、精度、设备）解析、无外部插件零开销回退、`nncoss-runtime --no-default-features --features vision` 静态精简构建、插件清单版本／依赖／冲突校验、受信任 SHA-256 校验、原生动态库版本升级／回滚／卸载后旧会话继续存活，以及 WASM 沙箱 ABI 拒绝与 fuel 死循环中断。

  `nncoss-llm` 的测试另外覆盖以嵌入为输入的 prefill／decode 与以 token 为输入逐位相同、隐藏状态乘输出层等于 logits、关闭 logits，以及流式写出的模型与 `write_model` 逐字节相同、`encoded_length` 等于写出的长度。与 PyTorch 参考实现的对拍（`tools/check_tts.py` 与 `tools/check_asr.py`）需要本地的模型（约 2.3 GB 与 1.9 GB），只在本地执行，不构成 GitHub 验收；用真实模型生成的模型包与目录的输出是否逐字节相同，同样只在本地检查（结果见 [format.md](format.md#实测)）。
- 执行 `cargo test -p nncoss-edit`，覆盖 f32、Q4、INT8（块长 32／64）与 bf16 嵌入模型上按神经元、门控、KV／Q 头、偏置、词嵌入、输出层和 Norm 元素的缩放、删除整层／置零子层、重复索引与浮点溢出的原子拒绝、`diff`／`merge` 及来源记录，以及改动后模型仍能被加载器正确加载。
- 分别构建原生发布产物（`nncoss-runtime` 动态库与静态库 C ABI，同时导出 `nncoss_runtime_*` 与兼容的 `nncoss_llm_*` 符号，以及 `nncoss` CLI）与 `wasm32-unknown-unknown` 发布产物（`nncoss_runtime.wasm`），并运行纯 Rust `nncoss verify chunked --chunk-bytes 7` 与 `nncoss verify docs` 核验分块加载与仓库文档。
- 使用薄 Python `wasmtime==50.0.1` 宿主 `tools/check_wasm.py` 执行三项 WASM 对拍：
  - `python3 tools/check_wasm.py abi`：读取已提交的 tiny decoder 夹具，比较原生与 WASM 的 prefill、采样、decode、reset 行为及 logits，以及各错误路径的状态码与错误消息；同一夹具再以 7 字节分块经 `nncoss_llm_model_loader_*` 加载，要求 logits 与整块加载逐位一致，并比较截断、声明长度不足、超长写入与重复结束的错误。
  - `python3 tools/check_wasm.py golden`：对原生和 WASM 运行 6 组 PyTorch／Hugging Face golden 夹具（Llama/Qwen2/Qwen3 合成模型的逐位置 logits、prefill 切分与贪心生成），不安装 PyTorch。
  - `python3 tools/check_wasm.py models --tiny --nncoss target/release/nncoss`（[统一运行接口](runtime.md)）：用 `nncoss pack` 把随机权重的小 Qwen3 打成 f32、INT8 与 Q4 三个模型包，并用 `nncoss vision train --input-size 64 --steps 1 --batch 2` 直接产出微型视觉模型包，先经纯 Rust `nncoss verify inspect`（以及 Qwen3 夹具的 `verify chunked`）核验，再由原生 `nncoss run` 与 `nncoss_runtime.wasm`（经宿主导入 `nncoss_host.read` 按位置读包）跑同一个请求，要求生成的 token 及视觉检测框／不可逆锁存／坏果概率一致。语音识别、语音合成与真实视觉模型的对拍需要本地模型，只在本地执行；`--gpu` 另把原生 GPU 的结果与原生 CPU 比较，也只在本地执行（结果见 [benchmarks.md](benchmarks.md#统一接口的-wasm-与原生对拍)）。
- 使用 `tools/make_golden_llm.py` 重新生成夹具时，需在仓库外环境安装 `tools/golden_requirements.txt` 的固定依赖；生成器会复现 Hugging Face f64 参考并运行反向变异对照测试。

本地执行完整 LLM 验收需先安装 Rust 的 `wasm32-unknown-unknown` 目标，构建原生与 WASM 发布产物，并在 Python 环境安装对应版本的 `wasmtime`。真实模型导出、量化、蒸馏与质量校验均已由纯 Rust `nncoss pack` / `nncoss train distill` / `nncoss verify` 承担，默认 CI 不下载公开模型；tiny decoder 对拍通过不代表任何具体公开模型已经完成数值或性能验收。`bench` 示例与 `tools/check_wasm.py bench` 仅用于本地记录基线，不属于 CI 检查。`nncoss verify chunked` 与 `nncoss verify q4` 对本地导出的真实模型包（获取方法见[模型说明](models.md)）进行分块一致性与 Q4/f32 分布校验，同样只在本地执行；模型文件不入库，CI 无法运行该检查，其结果不构成 GitHub 验收。

## GPU 检查

`gpu-acceptance`（纯 Rust，不依赖 Python）检查 [GPU](gpu.md) 推理：

- `cargo run -p nncoss-gpuc -- build --check`：入库的 SPIR-V 与内核源码、`nncoss-gpuc` 改写代码的哈希一致。CI 没有安装 LLVM 23，不重新编译内核；改动内核后需在本地运行 `cargo run -p nncoss-gpuc -- build` 重新生成。
- `cargo clippy -p nncoss-gpu -p nncoss-gpuc -p nncoss-gpu-kernels --all-targets -- -D warnings`；内核 crate 另在 `wasm32-unknown-unknown` 目标上执行 Clippy，nncoss-llm 另带 `synthetic` 特性执行 Clippy，并运行 `cargo test -p nncoss-gpu-kernels`。两项 Rust 验收都运行 `cargo fmt --all --check`。
- `cargo test -p nncoss-gpuc`：在固定的 IR 夹具与 SPIR-V 片段上检查入口属性、缓冲区类型推断、共享内存改写、load／store 改回元素类型、NaN 判断、合并指令的移动、NoContraction 修饰与非法内核的拒绝；除法与开方的修正另用解释器执行生成的指令，设备误差在 ±6 ULP 之间时都与 CPU 的正确舍入相同。
- 安装 Mesa 的 lavapipe 后，以 `NNCOSS_GPU_REQUIRED=1` 运行 `cargo test -p nncoss-gpu --release`：除法、开方、取整、f16 转换与 max 在设备上与 CPU 逐位相同（不计次正规数），强制修正除法与开方、并让设备的近似值偏 ±2 ULP 时也相同；CI 设备必须支持整数点积，并强制测试 `_dot` 内核，INT8 与 Q4 合成模型与 CPU 一致；`vector_add`、单独的 INT8 矩阵乘向量；合成模型上 GPU 的 decode 与批量 prefill 在每一步都与 nncoss-llm 的 CPU 推理一致，覆盖 INT8 的两种块长与三种嵌入、Q4 模型（hidden 与 intermediate 不是 32 的倍数）、f32 模型、共享与不共享的 LM Head、偏置、QK 归一化、两种 RoPE、不同的 GQA 分组与跨段的注意力；很短的 prompt（少于 `SMALL_PREFILL` 个 token，逐个按 decode 处理）在分界两侧都一致，空的 prefill 报错；不支持的模型被拒绝。没有 Vulkan 设备时测试失败而不是跳过。
- “一致”在 `Gpu::bit_exact()` 为真的设备上是逐位相同，否则是最大误差不超过最大 logit 的 5%。lavapipe 会合并乘加，`Gpu::new` 检测到后给内核加上 NoContraction，之后是逐位相同的设备，CI 中逐位比较；exp 与 SiLU 不比较非有限输入（lavapipe 把 `x × 0` 当作 0）。lavapipe 在调用线程上编译着色器，测试以 `RUST_MIN_STACK=33554432` 运行；并行的测试线程偶尔让 lavapipe 崩溃（SIGSEGV），所以用 `--test-threads=1` 逐个运行。同一步还运行 `nncoss-chat` 和 `nncoss-nn` 的全部库测试，以及 `cargo test -p nncoss-vision --release -- --nocapture --test-threads=1` 验证视觉模型在 GPU 上的前向一致性。会话的测试检查用完的 GPU 会话留给下一次复用时从空的上下文开始、设置回到默认、结果与 CPU 相同，容量按 256 取整、最多留 2 个；`gpu_tests` 用随机权重的各种层（线性层、两种归一化、各种激活与门控 MLP、Snake、三种卷积与转置卷积、注意力与 RoPE、Transformer 块、数组的相加、缩放相加、限幅、切片与拼接）在 GPU 与 CPU 上各算一遍，`Gpu::bit_exact()` 为真时逐位比较，否则相对误差不超过 1e-4；超出内核范围的注意力回到 CPU 计算，结果仍然相同。

lavapipe 在 CPU 上执行 Vulkan，只验证 SPIR-V 与主机代码；真实 GPU 上的结果与速度只在本地测量。

GPU 作业还用 `spirv-val --target-env vulkan1.2` 检查每份 SPIR-V，并在强制 Vulkan 的进程中用 `synthetic` 特性执行 LLM 库测试和 `decoder_gpu`。CI 要求精确设备，显式近似模式另行测试。混合会话设置 `NNCOSS_HYBRID_SPLIT=0.5` 和 `NNCOSS_HYBRID_MLP=1`，对 Q4 及块长 32、64 的 INT8 分别检查五次输出投影与四步逐层上投影的实际回收次数。清单纳入编译器构建配置，相关源码按 LF 检出。缺少或多出 SPIR-V 都会失败。

## 多平台发布 CD

[Release 工作流](../.github/workflows/release.yml)在推送 `v*` 标签或手动 `workflow_dispatch` 时运行，不占用日常 PR 的 CI 配额：

- **原生构建矩阵**：在 `ubuntu-latest`（`x86_64-linux`）、`macos-latest`（`aarch64-macos`）与 `windows-latest`（`x86_64-windows`）上分别构建 release 版 `nncoss` CLI 与统一的 `nncoss-runtime` 动态库／静态库（含 `nncoss_llm_*` 兼容符号），并运行 `nncoss verify chunked` 冒烟验证后打包归档。
- **WASM 构建**：在 `ubuntu-latest` 上构建 `wasm32-unknown-unknown` release 版 `nncoss_runtime.wasm` 并归档。
- 发布工作流先复用同一提交的三项 CI 验收。验收通过后才构建，原生平台均复核内核清单。手动运行只做验收和打包。只有推送形如 `v1.2.3` 或 `v1.2.3-rc.1` 的版本标签才允许发布。发布前重新核对轻量或单层附注标签、目标提交与 main 的祖先关系，并核对四份压缩包的名称、数量与非空状态，生成 `SHA256SUMS.txt`。已有发布不自动覆盖。

## GitHub 合并门禁

工作流文件只负责执行检查，仓库管理员还需在 GitHub 的规则集或分支保护中为 `main` 启用以下条件：

1. 更改必须通过 PR 合并。
2. 合并前必须通过状态检查，将 GitHub Actions 的 `docs-acceptance`、`llm-acceptance` 与 `gpu-acceptance` 设为必需检查。
3. 要求分支与目标分支保持同步，并将规则应用于管理员，不配置绕过权限。

首次检查运行后，可以在 GitHub 的必需检查列表中分别选择 `docs-acceptance`、`llm-acceptance` 与 `gpu-acceptance`。配置入口为[仓库规则设置](https://github.com/732857315/nncoss/settings/rules)。配置完成后需确认规则处于启用状态且覆盖 `main`；仅有本文件或绿色检查不能证明门禁已经生效。

PR 最新提交的全部必需检查完成并通过后才能合并。更新 PR 提交后，必须重新确认验收结果；本地检查不能替代 GitHub 验收。
