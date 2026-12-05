# nncoss 模型包（.nncoss）

模型包把一个模型运行所需的全部内容放进一个文件：配置与分词器文件、加载时用到的张量，以及预先转换好的解码器。加载时直接读入解码器，不再逐层转换与量化。

目前语音识别（`nncoss-asr`）与文本转语音（`nncoss-tts`）使用模型包；对话模型仍然使用单个解码器的 `.nncossllm` 文件，见 [models.md](models.md#导出为-nncoss-格式)。两者的关系是：`.nncossllm` 只有一个解码器，`.nncoss` 是整个模型，其中可以有零个或多个 `.nncossllm`。

格式与生成代码都在通用库 `nncoss-nn`（`crates/nncoss-nn/src/package.rs` 与 `source.rs`），不为单个模型特化；模型的 crate 只提供一个调用 `nncoss_nn::pack` 的 `pack` 函数。

## 用法

```bash
cargo build --release -p nncoss-cli
target/release/nncoss pack model/Qwen3-ASR-0.6B                       # → model/Qwen3-ASR-0.6B-int8.nncoss
target/release/nncoss pack model/Qwen3-TTS-12Hz-0.6B-CustomVoice      # → model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss
target/release/nncoss models                                          # 列出模型与模型包
target/release/nncoss asr --model model/Qwen3-ASR-0.6B-int8.nncoss 录音.wav
```

- `nncoss pack` 按 `config.json` 的 `model_type` 选择模型：`qwen3_asr` 或 `qwen3_tts`。
- 默认输出与目录同级的 `<目录名>-<精度>.nncoss`；输出已存在时需要 `--force`。
- `--precision f32` 写出 f32 的解码器，只用于对拍。
- `--model` 可以给模型包，也可以给目录。`model/` 下的模型包会被自动找到，优先于同一模型的目录；同一模型有多个包时优先 INT8。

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

## 内容怎样决定

包的内容不是为每个模型手写的转换规则，而是记录模型正常加载一次时实际读过的内容：

1. `nncoss_nn::pack` 用模型 crate 自己的加载函数加载 Hugging Face 目录。加载代码只通过 `Source` 读取文件与权重，此时 `Source` 记下读过的文件与张量。
2. 建立解码器时，`build_decoder` 写出的 `.nncossllm` 字节交给记录，不再流式加载。
3. 只在建立解码器时读过的张量已经包含在解码器中，不另存。这包括各层权重、嵌入表和输出层。解码器之外也用到的张量照常保存，例如 TTS 的文本嵌入与预测器的输出头。
4. 没有读过的内容不进包。例如 Qwen3-TTS 的 `speech_tokenizer/model.safetensors` 中，语音编码器部分只在声音克隆时才需要，所以不进包；`README.md` 等文件同样不进包。

加载模型包时走的是同一份加载代码：

- 文件与张量从包中读取，张量仍是原来的 dtype，读取时转成 f32；
- 遇到解码器时，`build_decoder` 与 `build_causal_lm` 直接读入预先转换好的 `.nncossllm`，每次 8 MB 交给加载器，不在内存中另存整个文件。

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
- `kind`：模型的种类，由生成它的模型 crate 给出，例如 `asr`、`tts`。加载时用它核对，把 ASR 的包交给 TTS 会报错。
- `weights`：按原来的 safetensors 文件名分组，例如 `model.safetensors`、`speech_tokenizer/model.safetensors`。分片的模型以未分片的名字作为组名。
  - `tensors`：张量名、`dtype`（`F32`、`F16`、`BF16`）、`shape` 与数据位置，数据与 safetensors 中的原始字节相同。
  - `decoders`：键是解码器在权重中的前缀，例如 `thinker.model`；`precision` 是 `int8` 或 `f32`，数据是一个完整的 `.nncossllm`。
- 键按字母顺序写出。同一个目录以同样的精度生成，得到的文件逐字节相同。

## 加载时的检查

- 魔数、版本、`format` 与 `version` 必须相符；清单长度不超过上限，并且不超过文件长度。
- 每一项的范围都必须在文件之内；张量的长度必须等于形状各维之积乘以 dtype 的字节数。
- 文件名与组名必须符合上面的相对路径规则，不能指向包外。
- `kind` 必须与加载它的模型相符。
- 解码器的精度必须与要求的相同：不指定精度时按包中的；指定了不同的精度会报错，这时请用 Hugging Face 目录，或者另外生成对应精度的包。
- 解码器的尺寸必须与模型配置一致，包括 hidden、中间层、层数、头数、KV 头数、head_dim、norm eps、RoPE θ 与词表。

写包时先写到 `<输出>.partial`，写完再改名，然后重新打开检查清单。

## 实测

i7-9750H，12 线程，INT8。

| 模型 | 目录 | 模型包 | 加载（目录 → 包） | 峰值内存（目录 → 包） |
|---|---|---|---|---|
| Qwen3-ASR-0.6B | 1.88 GB | 1.05 GB | 6.4 s → 2.5 s | 2.10 GB → 1.62 GB（识别 8.8 s 录音） |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | 2.50 GB | 1.79 GB | 6.0 s → 2.7 s | 1.56 GB → 1.53 GB（合成 60 帧） |

在以下几项上，用模型包得到的输出与用目录逐字节相同：

- ASR：梅尔特征、编码器输出、提示、每步 logits 与生成的 token；
- TTS：分词结果、声码器波形、INT8 采样生成的码与 WAV。

两个包的 SHA-256 记在 [models.md](models.md)。

`cargo test -p nncoss-nn` 用一个很小的 Qwen3 结构目录检查以下几项：

- 生成与读取；
- f32 与 INT8 的 logits 与从目录加载完全相同；
- 没有读过的文件不进包；
- 只在解码器中用到的张量不另存；
- 精度与种类不符时报错；
- 查找模型包；
- 两次生成逐字节相同；
- 截断或改坏的文件报错。

## 注意

- 模型包含有模型权重，许可与来源模型相同。和其他模型文件一样放在 `model/` 下，不入库。
- 格式版本 1 读取时用普通的文件读取，没有内存映射。
- 张量仍是原来的 dtype，TTS 的声码器保持 f32，所以包的大小主要取决于解码器之外的张量。
