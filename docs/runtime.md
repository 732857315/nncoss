# 统一运行接口（nncoss-runtime）

每种模型（对话 llm、语音识别 asr、语音合成 tts、视觉质检 vision、扩散生成 diffusion……）都在自己的 crate 里实现同一个接口 `Task`，`nncoss-runtime` 只有一张“种类 → 加载函数”的注册表。加载后的模型都用同样的方式调用：请求是 JSON 加上可选的输入字节，结果是 JSON 加上可选的输出字节。同一份代码有三种入口：

| 入口 | 适用 | 模型包从哪里读 |
|------|------|----------------|
| 命令 `nncoss run` | 命令行、脚本 | 文件路径 |
| 原生动态库与静态库的 C ABI（`libnncoss_runtime.dylib`／`.so`／`.dll` 与 `.a`／`.lib`，同时导出兼容的 `nncoss_llm_*` 低层符号） | 任意语言的原生程序 | 路径，或宿主提供的读取回调 |
| WASM 模块 `nncoss_runtime.wasm`（`wasm32-unknown-unknown`，同时导出兼容的 `nncoss_llm_*` 符号） | 任意 WASM 宿主 | 宿主实现的导入函数 `nncoss_host.read`，按位置提供字节 |

新的模型 crate 实现 `Task`，在 `crates/nncoss-runtime/src/lib.rs` 的 `MODELS` 里加一行即可作为零开销静态内置种类在三种入口上可用；如需在不重新编译主程序的情况下扩展外部业务任务或自定义算子，可经 `nncoss-plugin` 安装受信任原生动态库（`.dll`/`.dylib`/`.so`）或 WASM 沙箱插件（详见 [插件架构](plugins.md)）。此外 `nncoss-runtime` 支持按 Cargo feature（`llm`/`asr`/`tts`/`vision`/`diffusion`/`plugins`）裁剪实现静态精简构建。

设备也不需要每个模型分别处理：模型的前向用 `nncoss-nn` 的 `Array` 与量化感知通用层的 `run` 写一次，因果语言模型统一用 `nncoss-llm` 的 `Decoder` 会话（覆盖标准稠密模型、Qwen4-MoE 等混合／MoE 架构以及纯 Rust 读取的单文件／多分片 `.gguf`），加载选项 `device`（`cpu`、`gpu` 或 `hybrid`）决定在哪里计算。原生入口可以选 GPU 或 CPU+GPU 协同，WASM 模块只有 CPU。各层与解码器在 GPU 上的实现见 [GPU](gpu.md#各种层与所有模型)。

## 构建

```sh
cargo build --release -p nncoss-cli                                          # nncoss run
cargo build --release -p nncoss-runtime                                      # 原生动态库与静态库
rustup target add wasm32-unknown-unknown
cargo build --release -p nncoss-runtime --target wasm32-unknown-unknown      # WASM 模块
```

WASM 模块约 5.0 MB（随多模态 crate 纳入），唯一的导入是 `nncoss_host.read`，不依赖 JavaScript 或 WASI。`wasm32-unknown-unknown` 没有随机数来源，分词器（tokenizers 经 ahash）只用随机数给散列表选种子，`.cargo/config.toml` 为这个目标设置了 `getrandom_backend="custom"`，由 `crates/nncoss-nn/src/wasm_random.rs` 提供确定的伪随机字节；分词结果与原生相同。WASM 中没有时钟，结果里的用时都是 0，由宿主自己计时。

## 命令行

```sh
nncoss run --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss '{"prompt": "The capital of France is", "max_tokens": 8}'
nncoss run --model model/模型-00001-of-00002.gguf '{"prompt": "Once upon a time", "max_tokens": 16}'
nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --input 录音.wav
nncoss run --model model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss --out 你好.wav '{"text": "你好"}'
nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --info      # 请求的字段、输入与输出
nncoss run --model model/Qwen3-ASR-0.6B-int8.nncoss --device gpu --input 录音.wav
nncoss run --model model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --stream '{"prompt": "The capital of France is", "max_tokens": 16}'
nncoss run --model model/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --device gpu --input 图片.jpg '{"messages": [{"role": "user", "content": "描述图片内容"}], "max_image_tokens": 256, "max_tokens": 64}'
nncoss run --model model/chestnut-vision/chestnut-vision-v1.nncoss --input 板栗.jpg --out 标注.png '{"mm_per_px": 0.15, "annotate": true}'
```

结果的 JSON 写到标准输出，结果的字节（例如 WAV 或标注 PNG）写进 `--out`；加上 `--stream` 时按行输出每段增量 JSON，最后输出汇总 JSON。目录加载没有记录模型的种类，要加 `--kind llm|asr|tts|vision|diffusion`；`--precision int8|f32` 是由目录加载时解码器的精度；`--device cpu|gpu|hybrid`（或简写 `--gpu` / `--hybrid`）选择设备（默认 cpu，GPU 经 Vulkan，macOS 上需要 MoltenVK 的环境变量，见 [GPU](gpu.md#用法)），并支持 `--approximate`（允许近似 GPU 舍入）与 `--gpu-preference discrete|integrated`。`--info` 中的 `device` 是实际的设备，`gpu_unsupported` 不为空时解码器超出 GPU 内核的支持范围，在 CPU 上运行。

## 请求与结果

| 种类 | 请求的字段 | 输入字节 | 结果 |
|------|------------|----------|------|
| [encoder](encoder.md) | `gates`、`sets`，可选 `study`、`probe`、`verify` 或结构状态 `evolve`，空闲时可用 `reflect` | 独立知识 JSON v1，可省略，整理时须为空 | 规则候选、未知量、集合和状态，学习时另输出知识文件，结构通过 JSON 返回 |
| [encoder 主动实验](encoder.md) | `think` 含状态和动作位数、起点、目标，可追加 `observe` | 可选转移观察 JSON 数组 | 接线候选、下一次实验、转移预测与计划 |
| [encoder 文字对话](encoder.md) | `chat` 中英文文本，可选 `context`、`brain`、`adapt` | 外部经历 JSON 数组 | `reply`、`pronunciation`、`context`、`brain`、`choices` 及编辑记录 `change` |
| [encoder 规则问答](encoder.md) | `chat`、`structured=true`，可选 `context` 和 `evolve` | 空 | `reply`、`pronunciation`、下一轮用的 `context` 及可选的结构状态 |
| llm | `prompt`（文本）、`tokens`（整数数组）或 `messages`（`[{"role","content"}]`，自动套用聊天模板，可配 `thinking` 开关），`max_tokens`（默认 64）、`max_image_tokens`（多模态视觉上限）、`temperature`（默认 0，贪心）、`top_k`、`top_p`、`seed`、`stop`（遇到结束符停止，默认 true） | 可选：多模态模型（含 `mmproj`）可传 PNG／JPEG 图像字节 | `text`、`tokens`、`prompt_tokens`、`finish`（eos、length 或 stopped）；流式回调逐 token 输出增量 `delta` 与 `token` |
| asr | `language`（默认由模型判断）、`context`、`max_new_tokens`、`chunk_seconds` | WAV（任意采样率与声道） | `language`、`text`、`raw`、`tokens`、`audio_seconds`、`truncated` |
| tts | `text`（必填）、`speaker`（默认 vivian）、`language`（默认 auto）、`seed`、`temperature`、`top_k`、`top_p`、`greedy`、`max_frames`、`format`（wav 或 f32）、`codes` | 不用 | 字节为 WAV（16 位 PCM）或小端 f32 采样；JSON 有 `sample_rate`、`frames`、`seconds`、`truncated`，`codes` 为 true 时附上每句的码 |
| vision | `score_threshold`、`raw_width`/`raw_height`、`mm_per_px`（或 `ref_mm`/`ref_px`）、`reset`、`archive_tracks`、`annotate`、`import_archive`、`export_archive` | PNG／JPEG／BMP／PNM 或原始 RGB24 | JSON 含 `frame_index`、`inference_ms`、`objects`（锁定 ID、是否之前板栗 `is_previous_instance`、不可逆坏果锁存 `quality`、物理尺寸／体积／理论重量 `physical`）与 `summary`；`annotate` 为 true 时字节返回标注 PNG |
| diffusion | `prompt`、`cond`（浮点条件向量）、`width`、`height`、`steps`、`shift`、`guidance`、`seed`、`format`（`png` 或 `raw`） | 不用 | 字节为 PNG（默认）或 RGB24；JSON 含 `family`、`width`、`height`、`steps`、`shift`、`guidance`、`seed`、`format`、`bytes`、`device`；`--stream` 逐采样步输出 `step`/`steps`/`sigma` |

字段写错或多出未知的字段时报错，不会悄悄忽略。`--info`（C ABI 为 `nncoss_runtime_model_info`）返回同样内容的说明。对话模型的 `prompt` 原样续写；传入 `messages` 时由 `nncoss_nn::chat_template::ChatFormat` 按分词器自动套用聊天模板（ChatML、Llama 3、Mistral、Harmony 或 Raw）。

## C ABI

原生动态库与 WASM 模块导出同样的函数（接口版本 `nncoss_runtime_abi_version()` = 1）：

| 函数 | 用途 |
|------|------|
| `nncoss_runtime_abi_version` / `nncoss_runtime_last_error` / `nncoss_runtime_kinds` | 接口版本、当前线程最近的错误（以 NUL 结尾的 UTF-8）、已注册的种类（JSON 数组） |
| `nncoss_runtime_alloc` / `nncoss_runtime_free` | 申请与释放供宿主写入参数的内存（WASM 宿主用它在模块内存中放 JSON、输入与名字） |
| `nncoss_runtime_open_path` | 原生：由路径加载（模型包，或 Hugging Face 目录加 `kind`） |
| `nncoss_runtime_open_reader` | 原生：由读取回调 `read(context, offset, buffer, length) -> i32` 加载，回调在模型关闭前都可能被调用，可能来自多个线程 |
| `nncoss_runtime_open_host` | WASM：由导入函数 `nncoss_host.read(file: i32, offset: i64, buffer: i32, length: i32) -> i32` 加载，`file` 是宿主自己的文件编号 |
| `nncoss_runtime_open_memory` | 整个包放在内存里（复制一份，只适合小模型） |
| `nncoss_runtime_model_info` / `nncoss_runtime_model_info_length` | 模型的说明（JSON），关闭模型前有效 |
| `nncoss_runtime_run` | 处理一次请求：请求 JSON 与输入字节（都可以为空），失败返回空指针 |
| `nncoss_runtime_run_stream` | 流式处理一次请求：额外传入回调 `callback(context, json, json_len, bytes, bytes_len) -> i32`（返回非 0 提前停止），最终返回完整结果 |
| `nncoss_runtime_result_json` / `_json_length` / `_bytes` / `_bytes_length` / `nncoss_runtime_result_free` | 读取与释放结果 |
| `nncoss_runtime_close` | 关闭模型 |

打开函数的加载选项是 JSON 对象（可以为空）：`kind`、`precision`、`device`（`cpu`、`gpu` 或 `hybrid`，WASM 中只有 `cpu`）、`gpu_precision`（`exact` 或 `approximate`，也可写布尔值 `approximate`）、`gpu_preference`（`discrete` 或 `integrated`）。读取函数读满返回 0，否则返回非 0，加载或运行随之失败并给出错误。宿主传入的字节只在调用期间读取。WASM 中模型包不放进模块内存：解码器分块读入，嵌入表等按行读取，读到的字节直接写进模块内存中的目标位置。

## 对拍

`tools/check_wasm.py models` 用 wasmtime 运行 WASM 模块、实现 `nncoss_host.read`，与原生的 `nncoss run` 跑同一个模型包、同一个请求：对话模型比较生成的 token，语音识别比较语言与文本，语音合成比较每句的码与波形（最大逐点差不超过 1e-3，实际逐位相同），视觉质检（`--model <vision.nncoss>`）比较检测框、不可逆质量锁存状态与坏果概率。加上 `--gpu` 时原生再以 `--device gpu` 运行一次，用同样的方法与原生 CPU 比较。

```sh
python3 tools/check_wasm.py models --tiny          # 随机权重的小 Qwen3（f32、INT8、Q4）与 1 步微型视觉模型，CI 用
python3 tools/check_wasm.py models                 # model/ 下的对话、语音合成与语音识别模型包
python3 tools/check_wasm.py models --gpu           # 同上，另外比较原生 GPU 与原生 CPU
```

不给模型时按顺序对拍 `model/` 下的 Qwen3-0.6B Q4、Qwen3-TTS INT8 与 Qwen3-ASR INT8；语音识别的输入是语音合成在原生上合成的语音，不需要另外的音频文件。2026-12-06 在 i7-9750H 与 Radeon Pro 555X 上，三个模型在 WASM、原生 CPU 与原生 GPU 上的结果都相同，详见 [基准](benchmarks.md#统一接口的-wasm-与原生对拍)。
