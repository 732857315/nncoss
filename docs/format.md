# nncoss 模型包（.nncoss）

模型包把一个模型运行所需的全部内容放进一个文件：配置与分词器文件、加载时用到的张量，以及预先转换好的解码器。加载时直接读入解码器，不再逐层转换与量化。

nncoss 的所有模型都用模型包：对话模型（种类 `llm`，`nncoss chat`、`tui`、`web`、`train`、`nncoss-know` 与 `nncoss-edit`）、实时视觉质检（`vision`，`nncoss vision` 与 `nncoss web` 的 `/vision`）、语音识别（`asr`）与文本转语音（`tts`）。解码器在包中按 nncoss-llm 的编码存放（f32、INT8 或 Q4，以前单独作为 `.nncossllm` 文件发布）；这种编码只是包的一部分，不再作为模型文件单独使用。

格式与生成代码都在通用库 `nncoss-nn`（`crates/nncoss-nn/src/package.rs` 与 `source.rs`），不为单个模型特化；对话模型的加载、打包与组装统一放在 `nncoss-llm`（`crates/nncoss-llm/src/task.rs`、`gguf.rs`、`ncnn.rs`、`gptq.rs` 与 `package_io.rs`），其余模型 crate 只提供一个调用 `nncoss_nn::pack` 的 `pack` 函数。`Source` 同时支持 Hugging Face 目录、`.nncoss` 模型包以及原生纯 Rust 读取的单文件／多分片 `.gguf`（如 `*-00001-of-0000N.gguf`）；单文件或多分片 GGUF、ncnn_llm INT8 目录与 Hugging Face 目录（含纯 Rust Q4／GPTQ 校准量化）均由纯 Rust `nncoss pack` 直接打包为原生 `.nncoss` 模型包，不再依赖 Python 导出脚本。

## 用法

```bash
cargo build --release -p nncoss-cli
target/release/nncoss pack model/Qwen3-0.6B                           # → model/Qwen3-0.6B-int8.nncoss
target/release/nncoss pack model/Qwen3-ASR-0.6B                       # → model/Qwen3-ASR-0.6B-int8.nncoss
target/release/nncoss pack model/Qwen3-TTS-12Hz-0.6B-CustomVoice      # → model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss
target/release/nncoss pack model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.gguf  # → 同目录同名 .nncoss（流式打包）
target/release/nncoss pack 旧模型.nncossllm --tokenizer tokenizer.json  # → 旧模型.nncoss
target/release/nncoss models                                          # 列出模型
target/release/nncoss asr --model model/Qwen3-ASR-0.6B-int8.nncoss 录音.wav
```

- 由 Hugging Face 目录生成时，`nncoss pack` 按 `config.json` 的 `model_type` 选择模型：`qwen3`、`qwen2`、`llama`、`mistral`、`qwen4_moe`／`qwen4_moe_text`、`qwen3_asr`、`qwen3_tts` 或 `nncoss_vision`。默认输出与目录同级的 `<目录名>-<精度>.nncoss`；`--precision f32` 写出 f32 的解码器，只用于对拍。标准稠密模型在包中存为预编码解码器，混合／MoE 架构（如 Qwen4-MoE）保留原始张量并统一标记为 `kind = "llm"`。
- 由单文件／多分片 `.gguf`（或仅含 GGUF 的目录）生成时，`nncoss pack` 以流式分块（32 GiB 模型峰值内存约 169 MiB）打包为原生 `.nncoss`：预序列化 `tokenizer.json` 与归一化 `config.json` 进 `files`，稠密量化矩阵写入 `quant_tensors`，MoE 层的 `gate`/`up`/`down` 3D 专家重排为 **4 KiB 页对齐的连续单专家页**（`expert_pages`），并自动跳过末尾 MTP 草稿层。默认 `--precision native` 无损保留 GGML 分块编码（推理 logits 与源 GGUF 逐位一致），亦支持 `--precision q4`、`int8` 或 `f32`；默认输出同目录同名 `.nncoss`。
- 由单独的解码器文件（以前的 `.nncossllm`，f32、INT8 或 Q4）生成时，解码器原样复制，与 `--tokenizer`（默认同目录的 `tokenizer.json`）一起装成对话模型的包，默认输出同名的 `.nncoss`。用 `nncoss pack` 直接由目录、GGUF 或 ncnn 目录打包时已直接写出模型包，不需要这一步；它只用来转换以前的文件。
- 输出已存在时需要 `--force`。
- `--model` 可以给模型包、目录或 `.gguf`。`model/` 下的模型包会被自动找到，优先于同一模型的目录与同目录同名 `.gguf`（`nncoss models` 中原生 `.nncoss` 保留主名，同目录同名 `.gguf` 自动加 `.gguf` 后缀消歧）；同一模型有多个包时优先 INT8。

在 Rust 中：

```rust
use std::path::Path;
use nncoss_asr::{AsrModel, WritePrecision};

let packed = nncoss_asr::pack(
    Path::new("model/Qwen3-ASR-0.6B"),
    Path::new("model/Qwen3-ASR-0.6B-int8.nncoss"),
    WritePrecision::Int8,
)?;
// 目录与模型包用同一个函数加载；None 表示按包中的精度（目录按 INT8）。
let model = AsrModel::load(Path::new("model/Qwen3-ASR-0.6B-int8.nncoss"), None)?;
```

对话模型统一由 `nncoss_llm` 加载与组装：

```rust
use std::path::Path;
use nncoss_llm as llm;
use nncoss_nn::{Content, Source};

// 模型包、Hugging Face 目录（稠密或 Qwen4-MoE）或单文件／分片 GGUF 统一由 load_any 加载。
let (decoder, tokenizer, eos) = llm::load_any(&Source::open(Path::new("model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss"))?, None)?;
// 把训练或改写得到的稠密解码器与分词器装成包；Content 可以是字节、文件或流式写入。
llm::assemble(
    Content::File("解码器.bin".into()),
    Content::File("tokenizer.json".into()),
    vec![("train.json".into(), Content::Bytes(b"{}".to_vec()))],
    Path::new("model/新模型.nncoss"),
)?;
```

## 内容怎样决定

包的内容不是为每个模型手写的转换规则，而是记录模型正常加载一次时实际读过的内容：

1. `nncoss_nn::pack` 用模型 crate 自己的加载函数加载 Hugging Face 目录。加载代码只通过 `Source` 读取文件与权重，此时 `Source` 记下读过的文件与张量。
2. 建立解码器时，`build_decoder` 写出的解码器字节交给记录，不再流式加载。
3. 只在建立解码器时读过的张量已经包含在解码器中，不另存。这包括各层权重、嵌入表和输出层。解码器之外也用到的张量照常保存，例如 TTS 的文本嵌入与预测器的输出头。
4. 没有读过的内容不进包。例如 Qwen3-TTS 的 `speech_tokenizer/model.safetensors` 中，语音编码器部分只在声音克隆时才需要，所以不进包；`README.md` 等文件同样不进包。

加载模型包时走的是同一份加载代码：

- 文件与张量从包中读取，张量仍是原来的 dtype，读取时转成 f32；
- 遇到解码器时，`build_decoder` 与 `build_causal_lm` 直接读入预先转换好的解码器，每次 8 MB 交给加载器（`ModelLoader` 实现了 `std::io::Write`），不在内存中另存整个文件。

因此新的模型只要它的加载代码经过 `Source`，就能生成模型包，不需要另写转换程序。

## 文件布局

所有整数都是小端序。

| 位置 | 长度 | 内容 |
|---|---|---|
| 0 | 8 | 魔数 `NNCSPKG\0` |
| 8 | 4 | 版本，u32，目前为 1 |
| 12 | 4 | 清单长度 N，u32，不超过 64 MiB |
| 16 | N | 清单，UTF-8 的 JSON |
| 对齐到 64 | 其余 | 数据区 |

- 数据区从 `16 + N` 向上对齐到 64 字节开始。
- 清单中的 `offset` 都是相对数据区起点的位置。
- 每一项（文件、张量、解码器）都按 64 字节对齐，项与项之间填 0。
- 数据区依次存放文件、各组的张量、各组的解码器，组内按名字排序。

## 清单

以 Qwen3-ASR 的包为例，节选：

```json
{
  "files": {
    "config.json": {"length": 6193, "offset": 0},
    "merges.txt": {"length": 1671853, "offset": 6400}
  },
  "format": "nncoss-package",
  "kind": "asr",
  "version": 1,
  "weights": {
    "model.safetensors": {
      "decoders": {
        "thinker.model": {"length": 670744640, "offset": 377220480, "precision": "int8"}
      },
      "tensors": {
        "thinker.audio_tower.conv2d1.weight": {"dtype": "BF16", "length": 8640, "offset": 4469056, "shape": [480, 1, 3, 3]}
      }
    }
  }
}
```

- `files`：模型中的文件，键是相对路径，用 `/` 分隔，不允许出现 `.`、`..`、空的部分、`\` 或以 `/` 开头，例如 `speech_tokenizer/config.json`。
- `kind`：模型的种类，由生成它的代码给出：`llm`、`vision`、`asr`、`tts`。加载时用它核对，把 ASR 的包交给 TTS 会报错。对话模型（`llm`）的分词器是 `tokenizer.json`，解码器在 `model.safetensors` 组的 `model` 处，与由 Hugging Face 目录生成时的位置相同；训练出的包另有 `train.json`，经 `nncoss-edit` 改写或融合出的包附带 `edits.json` 或 `merge.json`。
- `weights`：按原来的 safetensors 文件名分组，例如 `model.safetensors`、`speech_tokenizer/model.safetensors`。分片的模型以未分片的名字作为组名。
  - `tensors`：张量名、`dtype`（`F32`、`F16`、`BF16`）、`shape` 与数据位置，数据与 safetensors 中的原始字节相同。
  - `decoders`：键是解码器在权重中的前缀，例如 `thinker.model`；`precision` 是解码器的格式 `f32`、`int8` 或 `q4`（取自解码器的头部），数据是 nncoss-llm 编码的完整解码器。
  - `quant_tensors`（可选，v1 向后兼容扩展）：存放流式打包后的量化矩阵或大嵌入表（`encoding` 可为原生 `nncoss_q4`/`nncoss_q8_32`/`nncoss_q8_64` 或 GGML 块编码 `ggml:q4_k`/`ggml:q6_k`/`ggml:f32` 等、`rows`、`cols`、`offset`、`length`）；独立词嵌入与 20B 级 PLE 表在运行时直接按行 `pread`，零常驻内存。
  - `expert_pages`（可选，v1 向后兼容扩展）：存放 MoE 层按专家重排的 4 KiB（`EXPERT_PAGE_ALIGN`）对齐连续整页（`num_experts`、`hidden`、`intermediate`、`page_bytes` 及 `gate`/`up`/`down` 各自编码与字节数）。冷专家缺失时单次 `pread` 读入零拷贝 `GgmlSlab` 并经回收池复用预映射物理页，消除多张量随机寻道与大页缺页开销。
- `format_label`（可选）：由量化／MoE 模型包清单直接声明可读格式名（如 `nncoss-q4_k`），不含此字段的旧包仍按 `decoders` 头部推断。
- 键按字母顺序写出。同一个目录或 GGUF 以同样的精度生成，得到的文件逐字节相同。

## 加载时的检查

- 魔数、版本、`format` 与 `version` 必须相符；清单长度不超过上限，并且不超过文件长度。
- 每一项的范围都必须在文件之内；张量的长度必须等于形状各维之积乘以 dtype 的字节数。
- 文件名与组名必须符合上面的相对路径规则，不能指向包外。
- `kind` 必须与加载它的模型相符。
- 解码器的精度必须与要求的相同：不指定精度时按包中的；指定了不同的精度会报错，这时请用 Hugging Face 目录，或者另外生成对应精度的包。
- 对话模型的分词器词表不能大于解码器的词表。
- 解码器的尺寸必须与模型配置一致，包括 hidden、中间层、层数、头数、KV 头数、head_dim、norm eps、RoPE θ 与词表。

写包时先写到 `<输出>.partial`，写完再改名，然后重新打开检查清单。

## 实测

i7-9750H，12 线程，INT8。

| 模型 | 源文件 | 模型包 | 加载（源 → 包） | 峰值内存（源 → 包） |
|---|---|---|---|---|
| Qwen3-ASR-0.6B | 1.88 GB | 1.05 GB | 6.4 s → 2.5 s | 2.10 GB → 1.62 GB（识别 8.8 s 录音） |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | 2.50 GB | 1.79 GB | 6.0 s → 2.7 s | 1.56 GB → 1.53 GB（合成 60 帧） |
| Qwen4-35B-A3B-Q4_K_S（MoE，256 专家） | 32.31 GiB（GGUF） | 31.86 GiB（`.nncoss`） | 1.96 s → 1.52 s（热缓存） | 5.71–5.74 GiB（GGUF 4G）→ 3.76 GiB（默认 2G 包） |

在以下几项上，用模型包得到的输出与用源目录／源 GGUF 逐字节相同：

- ASR：梅尔特征、编码器输出、提示、每步 logits 与生成的 token；
- TTS：分词结果、声码器波形、INT8 采样生成的码与 WAV；
- Qwen4-35B-A3B-Q4_K_S：英／中／Rust 代码 3 组共 248 个贪心生成 token 与源 GGUF 逐 token 完全一致，流式打包 32.31 GiB GGUF 耗时 74.5 s、峰值 RSS 仅 169 MiB。

上表各模型包的 SHA-256 记在 [models.md](models.md)。

`cargo test -p nncoss-nn` 用一个很小的 Qwen3 结构目录检查以下几项：

- 生成与读取；
- f32 与 INT8 的 logits 与从目录加载完全相同；
- 没有读过的文件不进包；
- 只在解码器中用到的张量不另存；
- 精度与种类不符时报错；
- 查找模型包；
- 两次生成逐字节相同；
- 截断或改坏的文件报错；
- 对话模型包与目录加载出同样的模型与分词器，组装、替换解码器后其余文件不变，别的种类的包不能当作对话模型。

## 注意

- 模型包含有模型权重，许可与来源模型相同。和其他模型文件一样放在 `model/` 下，不入库。
- 格式版本 1 读取时用普通的文件读取，没有内存映射。
- 张量仍是原来的 dtype，TTS 的声码器保持 f32，所以包的大小主要取决于解码器之外的张量。
