# 模型

模型文件不随 Git 仓库分发。nncoss 的模型都是模型包（`.nncoss`，格式见 [format.md](format.md)）：一个文件装着模型运行所需的全部内容，对话模型的包里有解码器与分词器，语音模型的包里还有其他张量。已发布的模型包与 school-r1 训练数据可从 Hugging Face 直接下载，本机不长期保留；其余模型在下文记录来源和生成方法，并给出测试机上得到的文件大小和 SHA-256，便于核对。整个 `model/` 目录都不纳入版本库，中间文件写到同样不入库的 `tmp/`。

测试机为 Intel Core i7-9750H（6 核 12 线程、16 GiB 内存、macOS），Python 3.11。模型打包、GPTQ 校准量化、Q4 蒸馏与视觉训练均已由纯 Rust `nncoss` 直接承担；仅在使用 `tools/` 中外部参考对拍或教材整理辅助脚本时，才需要按 [tools/knowledge_requirements.txt](../tools/knowledge_requirements.txt) 安装 Python 依赖。所有命令都从仓库根目录执行。

## 双向关系编码器 v1

从仓库根目录运行 `target/release/nncoss pack crates/nncoss-encoder/preset --out model/encoder-v1.nncoss`。包中仅含构造固定网络的配置。例题和归纳结果都保存在模型外，详见[实验步骤与能力边界](encoder.md)。

## 阅读编码器的微型表达模型

这是可选的实验权重。训练和导出都由 Rust 的 `nncoss-train` 完成，推理复用 `nncoss-llm::Decoder`。请从仓库根目录执行，先准备 `model/`，为每次实验指定尚不存在的直属子目录。

```sh
cargo run --release -p nncoss-encoder --features surface-training --example train_surface -- --out model/surface-trial-a --steps 500 --batch 4
```

只读取 `modelbook/knowledge/listening/` 中的 `wording`、`voices`、`retellings`、`inner_life`、`noticing`、`perspective_pairs` 和 `perspectives` 七份 JSON。整组按场景编号模 5 留出，剔除与留出句子重复的学习组。词表只由学习组建立，前缀不计入监督损失。不读取试题、小说正文、网页聊天或实时抓取材料。

输出包含字符表 `alphabet.json`、f32 权重 `weights.nncossllm` 和对照结果 `metrics.json`。将前两个文件一起放入阅读存档旁的子目录，例如 `model/habitat-01/surface/`，与 `model/habitat-01/reader.json` 配套。重启原 Studio 即可使用。没有该子目录时沿用纯编码器，有目录而缺文件时报告错误。更换或移开该目录需要重启。表达权重、字符表和聊天记忆都不写入编码器存档。

网络使用 1 层、32 维隐状态、2 个注意力头和 64 维前馈层，输入输出共享嵌入。当前 1178 个词表项对应 48064 个参数。留出评估将同类任务的前缀交换，固定目标字符，报告交叉熵、下一字符准确率和前缀错配带来的损失差。详细边界见[循环阅读与表达](encoder.md#循环阅读与表达)。

`mentor` 可另存数值探索策略，`habitat` 可用其初始化，并将探索策略、冻结副本和有限经历保存在 `model/<实验名>/checkpoint-*.json`。续跑时检查点优先。它们都属于本机实验状态，不修改编码器模型包。生成和恢复方法见[持续运行的探索环境](encoder.md)。

## 已发布模型与数据集

| 仓库 | 内容 |
|---|---|
| [w732857315/nncoss-Qwen3-0.6B](https://huggingface.co/w732857315/nncoss-Qwen3-0.6B) | Qwen3-0.6B 校准蒸馏 Q4、同权重速度对比用的 Q8_0 与 INT8、`nncoss train` 的 LoRA 示例，以及 4 个不推荐的权重改写实验模型 |
| [w732857315/nncoss-Qwen3-1.7B](https://huggingface.co/w732857315/nncoss-Qwen3-1.7B) | Qwen3-1.7B 未校准最小二乘 Q4 |
| [w732857315/nncoss-MNN-Pocket-0.3B](https://huggingface.co/w732857315/nncoss-MNN-Pocket-0.3B) | MNN-Pocket-0.3B 的 nncoss Q4、由官方 QAT Q4_1 精确还原的 f32，以及由官方 Q8_0 GGUF 原样转换的 INT8 |
| [w732857315/nncoss-Qwen3-0.6B-school](https://huggingface.co/w732857315/nncoss-Qwen3-0.6B-school) | school-r1 的 Q4 模型包，以及 f32 safetensors、配置与分词器 |
| [w732857315/nncoss-Qwen3-ASR-0.6B](https://huggingface.co/w732857315/nncoss-Qwen3-ASR-0.6B) | Qwen3-ASR-0.6B 的模型包，文本解码器为 INT8（见[语音识别模型](#语音识别模型)） |
| [w732857315/nncoss-Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/w732857315/nncoss-Qwen3-TTS-12Hz-0.6B-CustomVoice) | Qwen3-TTS-12Hz-0.6B-CustomVoice 的模型包，talker 与预测器为 INT8（见[语音合成模型](#语音合成模型)） |
| [w732857315/nncoss-Qwen4-35B-A3B-Uncen](https://huggingface.co/w732857315/nncoss-Qwen4-35B-A3B-Uncen) | Qwen4-35B-A3B-Uncen 原生 `.nncoss` 模型包（`Q4_K_S`，40 层 4 KiB 页对齐连续专家页，34.21 GB，见[Qwen4-MoE](#qwen4-moe-原生-nncoss-与-gguf本地大参数量实测)） |
| [w732857315/nncoss-chestnut-vision](https://huggingface.co/w732857315/nncoss-chestnut-vision) | 板栗实时质检多任务原生 `.nncoss` 模型包（纯 Rust `nncoss vision train` 训练并直接写出，3.40 MB f32，见[实时视觉质检模型](#实时视觉质检模型板栗多任务原型)） |
| [w732857315/nncoss-qwen3-0.6b-school-r1-data](https://huggingface.co/datasets/w732857315/nncoss-qwen3-0.6b-school-r1-data) | 891 条实际训练样本、575 条原始保留轨迹，以及 1,161／427 条训练／留出题库 |
| [w732857315/nncoss](https://huggingface.co/datasets/w732857315/nncoss)（数据集） | [速度对比](benchmarks.md)的 44 次运行结果（`results.csv`）、各框架基准程序的原始输出与所用提示 |
| [w732857315/nncoss](https://huggingface.co/w732857315/nncoss)（模型仓库） | 不含权重，只汇总以上模型与数据集的链接 |

以前发布的单个解码器文件（`.nncossllm`）、Qwen3-0.6B 的 Q8_0 GGUF 与 `school-r1/` 下的重复副本已经从这些仓库移除（仓库的提交历史中仍有）。模型包中的解码器与原来的 `.nncossllm` 逐字节相同，下文的表格同时给出整个包与其中解码器的 SHA-256。

以下公开文件来自本文记录的本地实验，未纳入 CI 模型验收；文件大小和 SHA-256 用于核对，不代表相应模型已经通过所有平台与任务测试。

安装下载依赖，并构建命令 `nncoss`：

```bash
python3 -m pip install huggingface_hub==0.36.2
cargo build --release -p nncoss-cli
```

下载常用模型。对话模型的命令使用 `allow_patterns`，只下载需要的模型包：

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-Qwen3-0.6B', local_dir='model/Qwen3-0.6B', allow_patterns=['qwen3-0.6b-q4.nncoss'])"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-Qwen3-0.6B-school', local_dir='model/Qwen3-0.6B-school-r1', allow_patterns=['*.nncoss'])"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-Qwen3-1.7B', local_dir='model/Qwen3-1.7B', allow_patterns=['*.nncoss'])"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-MNN-Pocket-0.3B', local_dir='model/MNN-Pocket-0.3B', allow_patterns=['*q4.nncoss'])"
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('w732857315/nncoss-Qwen3-ASR-0.6B', 'Qwen3-ASR-0.6B-int8.nncoss', local_dir='model')"
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('w732857315/nncoss-Qwen3-TTS-12Hz-0.6B-CustomVoice', 'Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss', local_dir='model')"
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('w732857315/nncoss-chestnut-vision', 'chestnut-vision-v1.nncoss', local_dir='model/chestnut-vision')"
```

`model/` 与其下一层子目录中的模型都会被自动找到：`nncoss chat` 不给 `--model` 时用 `model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss`，`--model` 也可以写模型名（例如 `qwen3-1.7b-q4-ls`）；`nncoss asr`、`nncoss tts` 与对话中的语音直接找到 `model/` 下的语音模型包。`nncoss models` 列出本地的全部模型。

下载与其他推理框架同权重比较速度所用的模型（见[速度对比](benchmarks.md)），生成方法见下文 [Q8_0 模型](#q8_0-模型与-llamacppncnn-moe-runtime-同一份权重对比用)与 [Qwen3-0.6B INT8](#qwen3-06b-int8与-ncnn_llm-同一模型对比用) 两节：

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-Qwen3-0.6B', local_dir='model/Qwen3-0.6B', allow_patterns=['qwen3-0.6b-q8_0.nncoss', 'qwen3-0.6b-ncnn-int8.nncoss'])"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-MNN-Pocket-0.3B', local_dir='model/MNN-Pocket-0.3B', allow_patterns=['mnn-pocket-0.3b-q8_0.nncoss'])"
```

运行 school-r1 Q4，或者用薄 Python `wasmtime` 宿主在 WASM 目标上运行（需要 `wasmtime==50.0.1` 与 `cargo build -p nncoss-runtime --release --target wasm32-unknown-unknown`）：

```bash
target/release/nncoss chat --model qwen3-0.6b-school-r1-q4 --prompt "用一句话介绍 WebAssembly"
python3 tools/check_wasm.py run \
  --model model/Qwen3-0.6B-school-r1/qwen3-0.6b-school-r1-q4.nncoss --prompt "用一句话介绍 WebAssembly"
```

读取训练数据集：

```bash
python3 -m pip install datasets==3.2.0 pyarrow==17.0.0
python3 -c "from datasets import load_dataset; data=load_dataset('w732857315/nncoss-qwen3-0.6b-school-r1-data', 'train', split='train'); print(len(data)); print(data[0]['text'])"
```

数据集另有 `raw` 与 `questions` 配置、字段说明、生成和筛选流程，详见数据集卡。下载后可按下文表格用纯 Rust `target/release/nncoss verify inspect <文件>` 或 `shasum -a 256 <文件>` 核对哈希。

## 基础模型

| 目录 | 来源 | 许可 |
|---|---|---|
| `Qwen3-0.6B/` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache License 2.0 |
| `Qwen3-1.7B/` | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Apache License 2.0 |
| `MNN-Pocket-0.3B/`（配置、分词器与 BF16 权重） | [taobao-mnn/MNN-Pocket-0.3B](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) | Apache License 2.0 |
| `MNN-Pocket-0.3B-GGUF/`（官方 QAT 后的 Q4_1） | [taobao-mnn/MNN-Pocket-0.3B-GGUF](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-GGUF) | Apache License 2.0 |

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='model/Qwen3-0.6B')"
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', local_dir='model/Qwen3-1.7B')"
```

测试机使用的 Qwen3-0.6B 权重 `model.safetensors` 的 SHA-256 为 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。

对话命令也可以直接用这些目录（`--model model/Qwen3-0.6B`，加载时转成 INT8）。`nncoss pack` 把目录预先转成模型包；f32 的包是 `nncoss verify chunked`、`nncoss verify q4` 与对话命令在没有 Q4 时默认用的参考模型：

```bash
target/release/nncoss pack model/Qwen3-0.6B                    # → model/Qwen3-0.6B-int8.nncoss
target/release/nncoss pack model/Qwen3-0.6B --precision f32    # → model/Qwen3-0.6B-f32.nncoss
```

2026-12-05 在 i7-9750H 上用上面 SHA-256 的权重执行第二条命令，用时 15 s，峰值内存约 4.8 GB。同样的输入写出的包逐字节相同：

| 文件 | 字节数 | SHA-256 | 其中解码器的 SHA-256 |
|---|---:|---|---|
| `Qwen3-0.6B-f32.nncoss` | 2,395,623,488 | `3fbc9da9a0abf38cda0c75c45f32919802bc95a09271c28ebb1bec4964f02fb3` | `1738cc3266f38cd84bee2ba9d9638fa0bca1902bbb46693e0871e8b76c97b632` |

包里有 `config.json`、`tokenizer.json` 与解码器（2,384,199,744 字节）。解码器与旧版导出的 `qwen3-0.6b-f32.nncossllm` 逐字节相同。f32 的包可以随时重新生成，因此不上传 Hugging Face。

## 语音合成模型

`nncoss tts`、对话中的 `/speak` 与网页的朗读（见 README 的[文本转语音](../README.md#文本转语音nncoss-tts)）可以直接读取 Hugging Face 上的模型目录，也可以读取由它生成的 nncoss 模型包，后者加载更快（见 [format.md](format.md)）。放在 `model/` 下时会被自动找到：模型包优先，其次是目录名含 “TTS” 的目录。

| 目录 | 来源 | 许可 |
|---|---|---|
| `Qwen3-TTS-12Hz-0.6B-CustomVoice/`（约 2.3 GB） | [Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) | Apache License 2.0 |

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice', local_dir='model/Qwen3-TTS-12Hz-0.6B-CustomVoice')"
```

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `model.safetensors`（talker 与多码本预测器，bf16） | 1,811,626,576 | `bc3c7e785eb961179c25450d1acff03f839e0002f2f3a5aeb67b5735c0fa2adb` |
| `speech_tokenizer/model.safetensors`（声码器） | 682,293,092 | `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` |

已发布的模型包可以直接下载（见[已发布模型与数据集](#已发布模型与数据集)），也可以由上面的目录生成（talker 与预测器预先转成 INT8；约 10 s）：

```bash
target/release/nncoss pack model/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss` | 1,785,280,832 | `0fa38d9e8546f44eb1d2875db9e69243e5438011201e00d1d73dad54416eac19` |

目前只支持预置说话人的 CustomVoice 模型，且没有实现模型卡中用自然语言指令控制语气（`instruct`）的用法；同系列其他模型的声音克隆与按描述设计声音也还没有实现。

## 语音识别模型

`nncoss asr`、对话中的 `/listen` 与网页的语音输入（见 README 的[语音识别](../README.md#语音识别nncoss-asr)）可以直接读取 Hugging Face 上的模型目录，也可以读取由它生成的 nncoss 模型包，后者加载更快（见 [format.md](format.md)）。放在 `model/` 下时会被自动找到：有几个模型时优先 0.6B，同一模型优先模型包，其次是目录名含 “ASR” 的目录。

| 目录 | 来源 | 许可 |
|---|---|---|
| `Qwen3-ASR-0.6B/`（约 1.9 GB） | [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)，revision `5eb144179a02acc5e5ba31e748d22b0cf3e303b0` | Apache License 2.0 |

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-0.6B', revision='5eb144179a02acc5e5ba31e748d22b0cf3e303b0', local_dir='model/Qwen3-ASR-0.6B')"
```

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `model.safetensors`（音频编码器与文本解码器，bf16） | 1,876,091,704 | `79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea` |

已发布的模型包可以直接下载（见[已发布模型与数据集](#已发布模型与数据集)），也可以由上面的目录生成（文本解码器预先转成 INT8；约 9 s）：

```bash
target/release/nncoss pack model/Qwen3-ASR-0.6B
```

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `Qwen3-ASR-0.6B-int8.nncoss` | 1,048,001,152 | `c0dfb3e59b819131ff24496ce264a8e4512ad2829dfdb1b1e2c1ad1f5cf36665` |

同一目录、同样的精度生成的模型包逐字节相同。

目前只验证了 0.6B。同系列的 [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 按配置读取尺寸，但没有下载与对拍过；时间戳用的 ForcedAligner 模型没有实现。

## 导出为 nncoss 格式

以下命令均由**纯 Rust `nncoss`** 直接写出原生对话模型包（`.nncoss`），不再依赖 Python 导出或蒸馏脚本。表中“解码器”一列是包中解码器部分的 SHA-256，与以前单独发布的 `.nncossllm` 文件相同；可用纯 Rust 命令核对：

```bash
target/release/nncoss verify inspect model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss
```

不需要 Q4 时，Hugging Face 目录直接用 `nncoss pack`（默认 INT8，见[基础模型](#基础模型)）。

Q4 模型先用纯 Rust `nncoss pack --precision q4 --calibration` 做 GPTQ 校准量化，再用 `nncoss train distill` 蒸馏行 scale、RMSNorm 与 QKV bias（命令与效果见 [README 的校准量化与蒸馏一节](../README.md#校准量化与蒸馏)）：

```bash
CAL_ARGS="--calibration tools/calibration/qwen3_chat.txt --calibration README.md --calibration crates/nncoss-llm/src/session.rs --calibration crates/nncoss-llm/src/model.rs --calibration crates/nncoss-web/src/lib.rs"
target/release/nncoss pack model/Qwen3-0.6B --out tmp/qwen3-0.6b-q4-gptq.nncoss --precision q4 $CAL_ARGS
target/release/nncoss train distill --teacher model/Qwen3-0.6B-f32.nncoss --student tmp/qwen3-0.6b-q4-gptq.nncoss \
  --out model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss --steps 300 --data tools/calibration/qwen3_chat.txt README.md crates/nncoss-llm/src/session.rs crates/nncoss-llm/src/model.rs crates/nncoss-web/src/lib.rs
```

在 zsh 中 `$CAL_ARGS` 不会自动按空格拆分，需要直接展开参数列表或改用 bash。

| 文件 | 字节数 | SHA-256 | 解码器的 SHA-256 |
|---|---|---|---|
| `Qwen3-0.6B/qwen3-0.6b-q4.nncoss` | 330,285,824 | `08159f828be04bed53ca105fad5c73f35b6679370724d69043016796c7ba389a` | `81c66fdfa82eb696172806cb265d5dc98012e435df20cf515f1fd8f9d1bbefba` |

上表哈希对应已发布到 Hugging Face 的参考包；不同线程数或纯 Rust 重训得到的 scale 会有微小浮点差异，可用纯 Rust `nncoss verify q4 --f32 <f32包> --q4 <q4包>` 检查质量是否达到 README 给出的水平。

### Qwen3-1.7B

1.7B 只做了不经校准的最小二乘 Q4 导出，用时几分钟，结果是确定的：

```bash
target/release/nncoss pack model/Qwen3-1.7B --out model/Qwen3-1.7B/qwen3-1.7b-q4-ls.nncoss --precision q4
```

| 文件 | 字节数 | SHA-256 | 解码器的 SHA-256 |
|---|---|---|---|
| `Qwen3-1.7B/qwen3-1.7b-q4-ls.nncoss` | 928,809,728 | `1ff86112c625553f4b4fd51620fe5db015b743707a9ab67eb3c8a08fd60e13e2` | `7307b7eb14782bd1e422a84cb77ead6dc502063d263e0254ca84bcc92caa0ab8` |

GPTQ 校准导出在 16 GiB 内存的测试机上没有完成：第一次进程无报错退出，第二次运行 3 小时 40 分钟后占用约 3.6 GB 交换空间，已手动停止。因此 1.7B 目前没有校准版。在 0.6B 上，不经校准的 Q4 与 f32 的平均 KL 约为校准加蒸馏版本的两倍（0.215 对 0.111）；1.7B 的对应数值没有测过。

### MNN-Pocket-0.3B（与 ncnn-MoE-Runtime 对比用）

MNN-Pocket-0.3B 是 Qwen3 结构的稠密模型（28 层、hidden 896、14/2 个注意力头、head_dim 64、FFN 2560、词表 65,536、嵌入与输出层共用）。为了与 [ncnn-MoE-Runtime](https://github.com/crafcat7/ncnn-MoE-Runtime) 用同一份权重比较，本项目的模型直接以官方 Q4_1 GGUF 为源，通过纯 Rust `nncoss pack` 直接反量化并导出成 f32 与 Q4 两种 `.nncoss` 格式（无需经过 Python safetensors 中转）。f32 版与 ncnn-MoE-Runtime 运行 Q4_1 时的权重完全相同；Q4 版在此基础上又按本项目的对称 4-bit 格式量化一次。下载时 Hugging Face 只能经本机代理访问，`huggingface_hub` 的下载停在 0 字节，改用带断点续传的 curl：

```bash
curl -L -C - -o model/MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q4_1.gguf \
  https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-GGUF/resolve/main/MNN-Pocket-0.3B-Instruct-Q4_1.gguf
target/release/nncoss pack model/MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q4_1.gguf \
  --out model/MNN-Pocket-0.3B/mnn-pocket-0.3b-qat-q4.nncoss --precision q4 --tokenizer model/MNN-Pocket-0.3B/tokenizer.json
target/release/nncoss pack model/MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q4_1.gguf \
  --out model/MNN-Pocket-0.3B/mnn-pocket-0.3b-qat-f32.nncoss --precision f32 --tokenizer model/MNN-Pocket-0.3B/tokenizer.json
```

| 文件 | 字节数 | SHA-256 | 解码器的 SHA-256 |
|---|---|---|---|
| `MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q4_1.gguf` | 191,896,672 | `a281c127e388b16537fd3f5d31ab32d3f87739e6dc514ac1093c80d9eac8d097` | — |
| `MNN-Pocket-0.3B/model.safetensors`（BF16，未在对比中使用） | 723,137,248 | — | — |
| `MNN-Pocket-0.3B/mnn-pocket-0.3b-qat-q4.nncoss` | 167,000,704 | `f24c1ba40c132a8d4bd8339db1f6a3d64d8d1a145d063a68938cff5496b6992a` | `c10cbd1ad2de3ea5acf7b2730d6fa3f0a9b70f61bf4bf4e3d133a7e7a7661b0e` |
| `MNN-Pocket-0.3B/mnn-pocket-0.3b-qat-f32.nncoss` | 1,216,090,752 | `e7ecad03e804791bf37ff8560dc77023d07ea9e50d5b886f3b5f7d82a2204740` | `55d1c285954adf016c48da6d4baec1daf53af65ce6a841e77eb7e3732190137e` |

对比方法与结果见[决策记录](decisions.md)。

### Q8_0 模型（与 llama.cpp、ncnn-MoE-Runtime 同一份权重对比用）

GGUF 的 Q8_0 每 32 个元素一块、每块一个 f16 系数，纯 Rust `nncoss pack --precision int8` 识别到稠密 Q8_0 GGUF 后会逐码无损写成本项目块长 32 的 INT8（f16 系数无损展开成 f32，int8 码逐字节保留，嵌入与 LM Head 也是 INT8），三个框架因此运行同一份权重。本项目的系数是 f32，每 32 个元素多 2 字节，每个 token 要读的字节约多 6%。

- **MNN-Pocket-0.3B**：直接使用官方的 Q8_0 GGUF（下载方式同上一节，文件名为 `MNN-Pocket-0.3B-Instruct-Q8_0.gguf`）。
- **Qwen3-0.6B**：官方 GGUF 未在本机下载，改从本机的 Hugging Face 权重（`model/Qwen3-0.6B`）用 llama.cpp（8e23278）自带的转换器导出 BF16 GGUF，再量化成 Q8_0。

```bash
python convert_hf_to_gguf.py model/Qwen3-0.6B --outtype bf16 --outfile model/Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf
llama-quantize model/Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf model/Qwen3-0.6B-GGUF/qwen3-0.6b-q8_0.gguf Q8_0
target/release/nncoss pack model/Qwen3-0.6B-GGUF/qwen3-0.6b-q8_0.gguf \
  --out model/Qwen3-0.6B/qwen3-0.6b-q8_0.nncoss --precision int8 --tokenizer model/Qwen3-0.6B/tokenizer.json
target/release/nncoss pack model/MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q8_0.gguf \
  --out model/MNN-Pocket-0.3B/mnn-pocket-0.3b-q8_0.nncoss --precision int8 --tokenizer model/MNN-Pocket-0.3B/tokenizer.json
```

两个 GGUF 都另存了与嵌入字节完全相同的 `output.weight`，转换时写成共用 LM Head。可选通过 `--tokenizer` 覆盖包内分词器（未指定时自动由 GGUF 元数据构建）。

| 文件 | 字节数 | SHA-256 | 解码器的 SHA-256 |
|---|---|---|---|
| `Qwen3-0.6B-GGUF/qwen3-0.6b-bf16.gguf` | 1,509,347,264 | `39ad5cb0a0a33c358ad29b637ee96e05ef2450d0b2452810653ef3844e2ace3e` | — |
| `Qwen3-0.6B-GGUF/qwen3-0.6b-q8_0.gguf` | 804,753,344 | `0586a13343ed9c8d4539087b325a78670a0c5396598118b5d1a71ee82587d44a` | — |
| `Qwen3-0.6B/qwen3-0.6b-q8_0.nncoss` | 682,167,552 | `8ce3c1e157e17ca2886c0168b306378b88352aec3776ae73e78f57825842b261` | `1f70080dc84d5106e9f02c6347d3ad145d999361fca618f09ad64989d2822c1f` |
| `MNN-Pocket-0.3B-GGUF/MNN-Pocket-0.3B-Instruct-Q8_0.gguf` | 386,751,520 | `31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690` | — |
| `MNN-Pocket-0.3B/mnn-pocket-0.3b-q8_0.nncoss` | 345,608,832 | `8f336e827aad0d6aac3730aa34898ef383fe8623c4e7b58c1f5d547259ea157a` | `0260e06c3ad08e095b9f22956c8f4ac41b453467bc46abbe13faced6ea0e85ce` |

对比方法与结果见[决策记录](decisions.md)。

### Qwen3-0.6B INT8（与 ncnn_llm 同一模型对比用）

为了与 [ncnn_llm](https://github.com/futz12/ncnn_llm) 在同一个 INT8 模型上比较，本项目不自己量化，而是由纯 Rust `nncoss pack` 直接导入 ncnn 模型库中的 `qwen3_0.6b_int8`（ncnn weight block quant：8 bit、每 64 个元素一块、minmax）并原样转换成 INT8 格式（见 README 的 [INT8 分块权重](../README.md#int8-分块权重)）。7 个投影矩阵的 int8 码逐字节保留，ncnn 每块的 scale（还原值 = 码 / scale）换成还原系数 1/scale；RMSNorm 权重原样保留；嵌入在 ncnn 中为 bf16，默认原样保留为 bf16（flags 第 8 位），与 LM Head 共用。`--embeddings f32` 时展开成 f32（无损），得到与旧版逐字节相同的文件，两种文件生成的 token 完全相同。

ncnn_llm 从这个模型的 `model.json` 读取 RoPE theta，值为 100000；Qwen3-0.6B 原版 `config.json` 为 1000000。为了让两边计算同一个函数，转换默认使用 ncnn_llm 实际用的 100000，可用 `--rope-theta` 改回原版的值。

```bash
for f in model.json qwen3_decoder.ncnn.param qwen3_decoder.ncnn.bin qwen3_embed_token.ncnn.bin qwen3_proj_out.ncnn.param; do
  curl -L -C - -o model/qwen3_0.6b_int8/$f https://mirrors.sdu.edu.cn/ncnn_modelzoo/qwen3_0.6b_int8/$f
done
target/release/nncoss pack model/qwen3_0.6b_int8 --out model/Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss \
  --tokenizer model/Qwen3-0.6B/tokenizer.json
```

纯 Rust 导入器解析 ncnn 的 param，按层读取 bin，检查每个矩阵的形状，并要求 bin 恰好读完，不依赖 Python 或 numpy。ncnn 的模型目录中没有 `tokenizer.json`，分词器取自 Qwen3-0.6B 的 Hugging Face 目录。

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `qwen3_0.6b_int8/model.json` | 1,727 | `33e433565ba3fb4982c8bf854e64f62952a6193ce94c26154f82bc1ae1ed6ee5` |
| `qwen3_0.6b_int8/qwen3_decoder.ncnn.param` | 69,902 | `c71fac81c6afc3250cd88611dd2ab6c1aabe60a015a086a634b0f9ff0cd6b22d` |
| `qwen3_0.6b_int8/qwen3_decoder.ncnn.bin` | 468,189,184 | `d625e72d8d4bc2d0557e3f96ccc85720e31b44a3cd78b74d01041e5492fd4c54` |
| `qwen3_0.6b_int8/qwen3_embed_token.ncnn.bin` | 311,164,932 | `297c38d88b9a0196016090f18ac0b84b8975566233bdafc2f610048d8c64cb5b` |
| `qwen3_0.6b_int8/qwen3_proj_out.ncnn.param` | 179 | `f541d86b9c837bc2718edfacca1ae5e21607f8bf5fdf0f20612386654cb86ca8` |
| `Qwen3-0.6B/qwen3-0.6b-ncnn-int8.nncoss`（bf16 嵌入，默认） | 790,777,088 | `683cea0c9de15e97e0010897d6162b4c8612191236af26a20c5e504cdec10877` |
| 其中的解码器 | 779,354,176 | `7b68d137b64f59a6989fb8816f2621d7c60c47fc0d031fd49adf82281a1dbf92` |
| `--embeddings f32` 时包中的解码器 | 1,090,519,104 | `70e18ed6e8f9097d4392144ce06e37edf424bb36d4803b6c83d24cf02c00de31` |

对比方法与结果见[决策记录](decisions.md)。

## 直接改写权重得到的模型

`nncoss-edit` 按改动计划改写对话模型包中解码器的权重（支持 f32、Q4、INT8 块长 32／64 与 bf16 嵌入）或删除整层／置零子层，并支持 `diff` 与 `merge`，分词器原样保留，几秒内完成，结果是确定的。用法见 [README](../README.md#知识库与权重改写实验)。目前保留的 Q4 改写实验模型：

```bash
cargo build -p nncoss-edit --release
target/release/nncoss-edit apply --input model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss \
  --output model/Qwen3-0.6B/edits/qwen3-0.6b-q4-l1n2997-off.nncoss \
  --edit '{"op": "scale", "target": "mlp", "layer": 1, "index": [2997], "factor": 0.0}'
```

| 文件（`model/Qwen3-0.6B/` 下，每个 330,285,824 字节） | SHA-256 | 解码器的 SHA-256 |
|---|---|---|
| `edits/qwen3-0.6b-q4-l1n2997-off.nncoss`（第 1 层 2997 号神经元置零） | `47e3897b6e0511c47b99902a8dfa01a4cf79e1cf0f4330602c65dee8810d8dcd` | `51c5a98653a6acb5a5d89aa310aff1d4d7e2fca128b52590021a2ff827f8cd8c` |
| `edits/qwen3-0.6b-q4-retrieval-gate.nncoss`（检索门改写，16 个 MLP 神经元） | `af78e0a8237fd60953e4a74ad4478d2e4da81c175ece123f1ce1b4e82a447747` | `8533724547a891030df0da9a9563b90d82f50603dd002766146293e13588a45e` |
| `edits/qwen3-0.6b-q4-gate-repetition.nncoss`（检索门 + 重复循环改写，另加 8 个 KV 头） | `3e432dbdfd25bfcadc49a2283a660cc46cfa099974f05c2489431b902e8c3aef` | `3c45b262024e7d68e00d7abe4767e3ff591df0cd15144c1aaa4b584f0ab33f2e` |
| `edits/qwen3-0.6b-q4-repetition.nncoss`（只有重复循环改写的 8 个 KV 头） | `410f097f3ea79903b76cfc8eaa0a4c9fb7dc32a3dc6b2f1846a8d0c2cc8d5784` | `677c230fad9ae3eacf9f8e2b99176b99ca35be02636da42add6996ee3586cd1d` |

后三个模型的改动计划由早期离线 PyTorch 定位实验得到（原分析脚本归档于提交 `e4b3627`，见[实验记录 5.5](brain-experiments.md#55-定位只依据资料作答的部件)），计划原文如下。把它们分别存为 `tmp/retrieval-gate.json` 与 `tmp/repetition.json` 后执行：

```bash
E=model/Qwen3-0.6B/edits
target/release/nncoss-edit apply --input model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss \
  --output $E/qwen3-0.6b-q4-retrieval-gate.nncoss --plan tmp/retrieval-gate.json
target/release/nncoss-edit apply --input $E/qwen3-0.6b-q4-retrieval-gate.nncoss \
  --output $E/qwen3-0.6b-q4-gate-repetition.nncoss --plan tmp/repetition.json
target/release/nncoss-edit apply --input model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss \
  --output $E/qwen3-0.6b-q4-repetition.nncoss --plan tmp/repetition.json
```

`tmp/retrieval-gate.json`：

```json
[
  {"op": "scale", "target": "mlp", "layer": 0, "index": [2], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 8, "index": [753], "factor": 0.5},
  {"op": "scale", "target": "mlp", "layer": 11, "index": [1372], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 13, "index": [1498], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 14, "index": [3007], "factor": 0.5},
  {"op": "scale", "target": "mlp", "layer": 14, "index": [1460], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 15, "index": [1357], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 17, "index": [3033], "factor": 0.5},
  {"op": "scale", "target": "mlp", "layer": 22, "index": [734], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 23, "index": [1706], "factor": 0.5},
  {"op": "scale", "target": "mlp", "layer": 24, "index": [613], "factor": 1.5},
  {"op": "scale", "target": "mlp", "layer": 27, "index": [47, 84, 1608], "factor": 0.5},
  {"op": "scale", "target": "mlp", "layer": 27, "index": [386, 1274], "factor": 1.5}
]
```

`tmp/repetition.json`：

```json
[
  {"op": "scale", "target": "kv_head", "layer": 6, "index": [5], "factor": 0.5},
  {"op": "scale", "target": "kv_head", "layer": 6, "index": [3], "factor": 1.5},
  {"op": "scale", "target": "kv_head", "layer": 10, "index": [3], "factor": 0.5},
  {"op": "scale", "target": "kv_head", "layer": 13, "index": [2], "factor": 0.5},
  {"op": "scale", "target": "kv_head", "layer": 13, "index": [0], "factor": 1.5},
  {"op": "scale", "target": "kv_head", "layer": 18, "index": [2], "factor": 0.5},
  {"op": "scale", "target": "kv_head", "layer": 18, "index": [1], "factor": 1.5},
  {"op": "scale", "target": "kv_head", "layer": 21, "index": [4], "factor": 0.5}
]
```

这三个改写模型在 108 道高考测验题上不用工具的正确率都低于原模型（35.2%、36.1%、30.6% 对 41.7%），只作为实验记录保留，不推荐使用。

以上哈希以本文给出的 Q4 基础模型为输入；基础模型的 scale 若因重新蒸馏而不同，改写结果也会不同。

## 自我学习模型（对照组）

`Qwen3-0.6B-school-r1/` 是在 Qwen3-0.6B 上做一轮拒绝采样自我学习得到的模型，继承 Apache License 2.0。实验过程与测评结果见[实验记录](brain-experiments.md)。可直接按[已发布模型与数据集](#已发布模型与数据集)下载，不必重新训练或量化。

生成它的是 Python 训练流程。按项目约定，功能代码须用 Rust 实现，所以这套流程已经从当前开发树删除，不再提供一键复现命令；当时的脚本和原始经验数据可以在提交 `aa625fd` 中查看。整理后的[训练数据集](https://huggingface.co/datasets/w732857315/nncoss-qwen3-0.6b-school-r1-data)包含 575 条原始保留轨迹、实际训练的 891 条增强与筛选后样本，以及训练／留出题库；文本、token ID、损失掩码和统计均已公开。

测试机上生成的模型文件如下；仓库还包含模型卡、`LICENSE`，以及与 f32 权重配套的 `config.json`、`generation_config.json`、`tokenizer.json` 与 `tokenizer_config.json`：

| 文件 | 字节数 | SHA-256 |
|---|---|---|
| `Qwen3-0.6B-school-r1/model.safetensors`（f32 合并权重，标准 Hugging Face 格式） | 3,006,565,056 | `9a2414a22822a1b830dd3325517906aad404ae1662b5b91c6c5920d5a037dc66` |
| `Qwen3-0.6B-school-r1/qwen3-0.6b-school-r1-q4.nncoss` | 330,285,824 | `9d611e0b3311b3a3db384d6deea37de5644c51c2c25887e7c6cddd0a9c8e8cf3` |
| 其中的解码器 | 318,862,912 | `f473d21bab9abb58b0337eef72b8152e4b448eb08c51c6de1308976e64411d85` |

## 训练示例

`nncoss train` 的 LoRA 示例（命令见 [README 的训练一节](../README.md#训练与微调nncoss-train)）：在 `qwen3-0.6b-q4` 上用 `crates/nncoss-train/examples/identity.jsonl` 训练 40 步（rank 8、学习率 5e-4、种子 42），合并后存为 INT8。包中另有训练记录 `train.json`。

| 文件 | 字节数 | SHA-256 | 解码器的 SHA-256 |
|---|---|---|---|
| `Qwen3-0.6B/qwen3-0.6b-q4-lora.nncoss` | 682,177,920 | `a91abd44ca025b0d3e4bc0df72ef69e4f36a01e2dc6bf84008264d31fb14caa9` | `7c68f52264092214c9895dfc411e6a2be8293cf12166deb0acc99f09a380e0d2` |

## Qwen4-MoE 原生 `.nncoss` 与 GGUF（本地大参数量实测）

`nncoss` 既可通过纯 Rust 分片 GGUF 读取器直接运行 `qwen4exp`／`qwen4moe` 架构模型，也推荐通过 `nncoss pack` 将其低内存流式打包为原生 `.nncoss` 模型包：包内预置序列化 `tokenizer.json` 与归一化 `config.json`、自动跳过末尾 MTP 草稿层，并将 MoE 3D 专家重排为 4 KiB 页对齐的单次 `pread` 连续专家页（`expert_pages`）；运行时配合跨层共享有界 LRU 与预映射页回收池（默认 2 GiB，可通过 `NNCOSS_EXPERT_CACHE_MB` 调整）以及零常驻内存按行直读的 `token_embd`／PLE 表，使 35B-A3B（55.5B 有效总参）在 16 GiB 内存主机以 3.76 GiB 峰值内存稳定运行。

| 本地路径 | 来源／生成方式 | 字节数 | 说明 |
|---|---|---:|---|
| `model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.gguf` | ModelScope `zonqio/Qwen4-35B-A3B-Uncen-GGUF`（Heretic 去审查全 256 专家版） | 34,694,258,848 | 40 主干层 + 1 MTP（自动跳过）、256 专家（top-8）、1M 上下文、248,320 词表，912 个张量（`Q4_K`/`Q5_K`/`Q6_K`/`Q5_0`/`BF16`/`F16`/`F32`） |
| `model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.nncoss` | [w732857315/nncoss-Qwen4-35B-A3B-Uncen](https://huggingface.co/w732857315/nncoss-Qwen4-35B-A3B-Uncen) 直接下载，或 `nncoss pack` 由源 GGUF 流式打包（74.5 s，峰值 RSS 169 MiB） | 34,205,730,112 | 原生 `.nncoss`（`nncoss-q4_k`），SHA-256 `d36e6df2391c35b82fb69fe1b8168bff412eae382ffce7274464651322f60d1d`，40 层 4 KiB 对齐连续专家页、预置 `tokenizer.json`、剔除 MTP 层，与源 GGUF 248/248 token 逐位一致 |

本地跨引擎对照还使用 `Qwen4-35B-A3B-Q4_K_S.trunk40.gguf`（34,207,518,208 字节）。从上表校验过的原生包提取 40 层主干，拼回拆分的投影，按专家编号将页内三组权重分别排列，得到 882 个张量。保留量化块和浮点值，未重新量化。按 [Qwen 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) 和 [llama.cpp 加载器](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) 的布局写入位置分段 `[11, 11, 10, 0]`。该对照文件没有原 GGUF 的 MTP 草稿层和聊天模板。测试时直接传入同一组 token ID，分别检查预填充时间、后续解码时间和输出差异。此重排只用于本地验证，文件不入库。

下载、打包与运行（同目录存在 `.nncoss` 时，`--model Qwen4-35B-A3B-Q4_K_S` 自动优先选择原生 `.nncoss`；亦支持 `--gpu` 与 `--hybrid` CPU+GPU 协同）：

```bash
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('w732857315/nncoss-Qwen4-35B-A3B-Uncen', 'Qwen4-35B-A3B-Q4_K_S.nncoss', local_dir='model/Qwen4-35B-A3B-Uncen')"
target/release/nncoss pack model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.gguf
NNCOSS_THREADS=6 target/release/nncoss chat --model Qwen4-35B-A3B-Q4_K_S --prompt "请直接计算 27 * 38，只给出最终数字。"
NNCOSS_THREADS=6 target/release/nncoss run --model model/Qwen4-35B-A3B-Uncen/Qwen4-35B-A3B-Q4_K_S.nncoss --stream \
  --request '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"max_tokens":32,"temperature":0,"thinking":false}'
```

i7-9750H（6 核 12 线程、16 GiB RAM）+ AMD Radeon Pro 555X（4 GiB VRAM）默认 2 GiB 缓存实测（原生 `.nncoss`）：
- **CPU（6 线程）**：英文 32 tok decode **5.77 tok/s**（尾段 **5.97 tok/s**），中文 MoE 解释 96 tok decode **6.36 tok/s**（尾段 **6.58 tok/s**，峰值 RSS **3.76 GiB**、0 swap），Rust 128 tok decode **6.22 tok/s**（稳态 **6.32 tok/s**）；
- **最佳 GPU（`--gpu`，AMD Radeon Pro 555X）**：稠密投影、共享专家与双段 LM Head 全量驻留独显，中文 96 tok 稳态 **2.80 tok/s**（尾段 **2.81 tok/s**，较旧版 0.68 tok/s 提速 4.1×）；
- **CPU + GPU 协同（`--hybrid`，词表头按行双总线并行）**：英文 32 tok 稳态 **6.04 tok/s**、尾段 **6.48 tok/s**（`lm_head` 单步由 14.69 ms 降至 **11.20 ms**）；长生成受笔记本共用热管 TDP 制约约 **5.86–5.94 tok/s**。详细优化与稠密 `.nncoss` 对比见 [decisions.md](decisions.md)。

## 实时视觉质检模型（板栗多任务原型）

`nncoss-vision` 基于 `nncoss-nn` 通用二维视觉层（`Conv2d`、`MaxPool2d`、`AvgPool2d`、`GlobalAvgPool2d`、`Upsample2d`、`roi_align2d_array`、`Linear`）实现无锚框 FPN 检测 + RoIAlign 多任务质检网络（好／坏必选主头 + 好果细类 + 坏果多标签缺陷 + Re-ID 外观嵌入），网络配置与分类体系完全由包内 `config.json` 驱动，支持原生 CPU、Vulkan GPU 与 `wasm32-unknown-unknown` 统一接口（`kind = "vision"`）。训练、微调、直接写出 `.nncoss`、实时输入流（图片／目录／HTTP MJPEG／摄像头／视频）、零 JS 实时监控服务端与端到端闭环验收全部使用 **100% 纯 Rust** 实现，不依赖 Python、PyTorch、OpenCV 或 Pillow。

| 本地路径 | 生成方式 | 字节数 | SHA-256 | 说明 |
|---|---|---:|---|---|
| `model/chestnut-vision/chestnut-vision-v1.nncoss` | [w732857315/nncoss-chestnut-vision](https://huggingface.co/w732857315/nncoss-chestnut-vision) 直接下载，或纯 Rust `nncoss vision train --input-size 256 --steps 320 --batch 8 --lr 0.003` 训练并直接写出（基于 `nncoss-nn` AVX2 GEMM 与 `PackageBuilder::tensor_f32`，6 核 CPU 用时 377.1 s） | 3,400,064 | `5a526620c61a2d90473e7940f7f562dca401753167b138d6bceb6f0fce71e593` | 849,741 参数 f32 原生 `.nncoss`（50 个折叠后张量）；合成数据独立验证好／坏准确率 **99.4%**、好果细类 **93.0%**、坏果多标签缺陷 F1 **61.2%**（召回 **93.8%**）、Re-ID 同体 **0.959** vs 异体 **-0.010**；支持 4 种好果形态（特大圆果／标准中果／小果／扁果）与 6 种坏果多标签缺陷（虫眼／霉变／裂口破损／干瘪空壳／发芽／黑斑畸形）；面向特定产线或实拍摄像头时可用 `--yolo-dir <YOLO目录>`、`--dataset <dir>` 或 `--crops <dir>` 配合 `--resume <模型>` 纯 Rust 微调 |

纯 Rust 训练、微调、实时流质检与跨目标对拍：

```bash
# 0. 直接下载已发布的原生 .nncoss 视觉质检模型包（或用下方命令纯 Rust 从零训练）
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('w732857315/nncoss-chestnut-vision', 'chestnut-vision-v1.nncoss', local_dir='model/chestnut-vision')"

# 1. 纯 Rust 训练并直接写出原生 .nncoss（零 Python / PyTorch；支持 --yolo-dir / --dataset / --crops / --resume 微调）
NNCOSS_THREADS=6 target/release/nncoss vision train \
  --out model/chestnut-vision/chestnut-vision-v1.nncoss --input-size 256 --steps 320 --batch 8 --lr 0.003

# 2. 推荐：启动统一多模态工作台（对话 / 视觉质检 / 语音 / 模型中心，浏览器打开 http://127.0.0.1:8765/vision）
target/release/nncoss web --gpu

# 3. 命令行单张或多张图片质检 + 跨图 Re-ID 存档 + 标注图输出
NNCOSS_THREADS=6 target/release/nncoss vision --model model/chestnut-vision/chestnut-vision-v1.nncoss \
  --mm-per-px 0.15 --archive tmp/chestnut_archive.json --save-vis tmp/vis_out --image a.jpg b.jpg

# 4. 独立实时摄像头 / 视频 / 局域网 MJPEG / 图片目录流 + 零 JS 暗色监控页（http://127.0.0.1:8766/、/stream.mjpg、/status.json）
NNCOSS_THREADS=6 target/release/nncoss vision --model model/chestnut-vision/chestnut-vision-v1.nncoss \
  --camera 0 --mm-per-px 0.15 --archive tmp/chestnut_archive.json --serve 127.0.0.1:8766
# 也可直接接零外部依赖的 --mjpeg-url http://192.168.1.10:8080/video 或 --dir frames/ --fps 15 --loop

# 5. 纯 Rust 端到端闭环验收（6 帧锁定、由好变坏永久锁存、翻回好面不回退、跨图 Re-ID、体积重量与 Vulkan GPU 0-ULP 对拍）
NNCOSS_THREADS=6 target/release/nncoss vision verify --model model/chestnut-vision/chestnut-vision-v1.nncoss --gpu

# 6. 统一 WASM / 原生 CPU / Vulkan GPU 对拍（复用统一宿主 check_wasm.py）
python3 tools/check_wasm.py models --model model/chestnut-vision/chestnut-vision-v1.nncoss --gpu

# 7. 可选：导入 Apache-2.0 预训练 DINOv2-with-Registers-Small 权重，100% 纯 Rust + Vulkan GPU 原生训练
#    v8-dinocrop（轻量 CNN 检测级 + 共享 DINOv2 门控补丁 MIL 精判）或全栈 RF-DETR（无 NMS 集合检测 + 共享 DINOv2 精判）
mkdir -p model/dinov2-with-registers-small
curl -sSL -o model/dinov2-with-registers-small/config.json \
  https://huggingface.co/facebook/dinov2-with-registers-small/resolve/main/config.json
curl -sSL -o model/dinov2-with-registers-small/model.safetensors \
  https://huggingface.co/facebook/dinov2-with-registers-small/resolve/main/model.safetensors

# 7a. 混合高速冠军（v8-dinocrop：12.7 FPS @ RTX 4060，93 图 F1=82.0%，WhiteAUC=0.980）
target/release/nncoss vision train --arch cnn-fpn --crop-arch dinov2 \
  --dinov2 model/dinov2-with-registers-small --resume model/chestnut-vision/chestnut-vision-real-v6.nncoss \
  --out model/chestnut-vision/chestnut-vision-v8-dinocrop.nncoss \
  --steps 0 --crop-size 140 --crop-steps 1600 --batch 16 --lr 0.0015 --gpu --dataset <单果训练集> --val-dataset <单果验证集>

# 7b. 端到端无 NMS RF-DETR + 共享 DINOv2 补丁 MIL（v8-rfdetr：mIoU=0.783，单果 51/52，WhiteAUC=0.985）
target/release/nncoss vision train --arch rf-detr --crop-arch dinov2 \
  --dinov2 model/dinov2-with-registers-small --out model/chestnut-vision/chestnut-vision-v8-rfdetr.nncoss \
  --d-model 192 --input-size 336 --crop-size 140 --queries 96 --dec-layers 3 \
  --steps 800 --crop-steps 1600 --batch 4 --lr 0.0010 --gpu \
  --yolo-dir <YOLO训练集> --val-yolo-dir <YOLO验证集> --dataset <单果训练集> --val-dataset <单果验证集>

# 8. 双轨 JEPA 世界模型融合与离线半监督自训练（100% 纯 Rust + Vulkan GPU，约 81 s @ RTX 4060）：
#    在已有 v8-dinocrop / v8-rfdetr 上原位融合空间 Patch-JEPA + 时序 OT-JEPA + Temporal Gated-MIL，
#    并可选在 --unlabeled-dir / --seq-dir 上执行翻转 TTA 伪标签自训练与严格不回退影子门控
target/release/nncoss vision self-train \
  --resume model/chestnut-vision/chestnut-vision-v8-dinocrop.nncoss \
  --dataset <单果训练集> --val-dataset <单果验证集> \
  --unlabeled-dir <无标注产线图片目录> --jepa-steps 600 --gpu \
  --out model/chestnut-vision/chestnut-vision-v9-dinocrop-jepa.nncoss

# 8b. 进阶（v10）：解冻 DINOv2 顶层 K 个 Transformer 块端到端原生微调 + 双轨 JEPA + --approximate 快速核
#     （v10-dinocrop-jepa：448×448 + 112×112 DINOv2 顶层 2 块解冻，RTX 4060 93 图均值 60.7 ms / 16.5 FPS，
#      12-13 颗实拍图 43.3 ms / 23.1 FPS，白底单果 AUC 0.9932、整体误杀率 -8.9%）
target/release/nncoss vision train --arch cnn-fpn --crop-arch dinov2 \
  --dinov2 model/dinov2-with-registers-small --resume model/chestnut-vision/chestnut-vision-v10-cnn448.nncoss \
  --out model/chestnut-vision/chestnut-vision-v10-dinocrop.nncoss \
  --crop-size 112 --crop-steps 800 --unfreeze-dino 2 --batch 12 --lr 0.0012 --gpu \
  --dataset <均衡单果训练集> --val-dataset <均衡单果验证集>
target/release/nncoss vision train --resume model/chestnut-vision/chestnut-vision-v10-dinocrop.nncoss \
  --jepa --jepa-steps 480 --steps 0 --crop-steps 0 --gpu \
  --dataset <均衡单果训练集> --val-dataset <均衡单果验证集> \
  --out model/chestnut-vision/chestnut-vision-v10-dinocrop-jepa.nncoss

# 9. 产线实时在线自训练（命令行或统一工作台零停机热切换 + 不可变 anchor.nncoss + 账本 self_train_ledger.jsonl）
target/release/nncoss vision --model model/chestnut-vision/chestnut-vision-v10-dinocrop-jepa.nncoss \
  --camera 0 --gpu --approximate --self-train --self-train-dir tmp/vision-selftrain --self-train-every 24
target/release/nncoss web --gpu --approximate --vision-model model/chestnut-vision/chestnut-vision-v10-dinocrop-jepa.nncoss --vision-self-train
```

## 直接编辑表达投影

可用同种子、同架构和相同字表顺序的两个原生 f32 存档做对照。先按上面的训练命令以新目录 `model/surface-trial-b` 和 `--steps 1100` 生成第二份存档。然后执行下面的命令。

```sh
cargo run --release -p nncoss-encoder --features surface-training --example train_surface -- --edit model/surface-trial-a --donor model/surface-trial-b --out model/surface-edit-c
```

编辑模式不做梯度更新。只将第一层注意力的 Q、K、V、O 四个矩阵按 75% 基线和 25% 第二份融合，词嵌入、归一化和前馈权重保持基线值。它会检查结构与词表，重新读取导出文件并报告实际变化数。输出目录与两个来源独立。只在验证后单独选择要挂接的版本。

阅读对话可用 `Exchange::last_output()` 取回上次实际显示的回答和问题，清空或新建会话后重新开始。诊断输出中的 `expression.decoder.review` 包含读回对齐分、初次路径、重复信号、复核轮数和是否采用修订。模型自己说过的话不写入 `reader.json`。

## 阅读编码器的可选语义权重

先按本文的下载步骤准备 `model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss`，另由常驻阅读学习导出 `model/habitat-01/reader.json`。关闭需要更新的读取进程后，可以在同一 NTFS 卷上用 PowerShell 建立只供读取的文件硬链接。文件已存在时先核实其来源。不同卷可复制同一模型包到相同目标路径。不要通过硬链接编辑模型包。

```powershell
$base = (Resolve-Path -LiteralPath 'model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss').Path
New-Item -ItemType HardLink -Path 'model/habitat-01/encoder.base' -Target $base
```

`encoder.base` 和 `surface/` 独立可选。Studio 和交互式 `readchat` 在启动时加载。没有前者时仍可使用字形、读音和小型投影，指定文件损坏时会报告错误。学习存档只保存自己的数值投影，外部模型权重不进入存档和 Git。

单独挂接语义权重时，Windows CPU 验证使用上述 Q4 包的分词器、按需读取的词嵌入、首层的输入归一化、Q/K 归一化和 Q/K/V/O 权重。将因果遮罩改成全双向注意力，使用 RoPE，将原始嵌入与加上注意力残差后的表示分别池化和归一化。每段超过 24 个词元时保留首尾并在中间均匀采样。注意力子层含 6,292,736 个参数，另有 155,582,464 个可寻址的嵌入参数。这里只采用首层注意力，不运行完整 0.6B 网络或其语言输出头。小型表达模型仍用独立的 48,064 个参数。语义权重文件的读取仅支持原生宿主，首层双向注意力仍在 CPU 上计算。WASM 编译使用无此文件的路径。

## 阅读编码器的联合表达权重

在上节的存档上可选增加两路原生因果网络。Windows 实验使用本页列出的 Qwen3-1.7B Q4-LS 和 Qwen3-0.6B Q4。前者作为较大的评分分支，后者作为较小的表达分支。两者都运行完整的 28 层，使用各自的 KV 缓存。双向阅读仍只用 `encoder.base` 中的首层注意力。小模型同时担任两个用途时，无须额外复制模型包。

下面的 PowerShell 片段用于尚未启用联合表达的本地存档。先准备两个模型包并停止读取该目录的服务。路径不存在时创建硬链接，不要改写链接内的权重。配置使用无 BOM 的 UTF-8。

```powershell
$dir = (Resolve-Path 'model/habitat-01').Path
$judge = (Resolve-Path 'model/Qwen3-1.7B/qwen3-1.7b-q4-ls.nncoss').Path
$voice = (Resolve-Path 'model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss').Path
foreach ($f in 'judge.base','voice.base','joint.json','joint.weights') {
    if (Test-Path "$dir/$f") { throw "已有文件 $f" }
}
New-Item -ItemType HardLink -Path "$dir/judge.base" -Target $judge
New-Item -ItemType HardLink -Path "$dir/voice.base" -Target $voice
$config = '{"gpu":true,"limit":88,"guide":"认真听对方说话。弄清谁对谁做了什么，注意时间、否定和后来补充的事实。先用一两句自己的话回答最后的问题，再简短说明依据。分清原话和推测，信息不足时说清缺少什么。发现错了就改，不编造动机。直接说重点，省去客套。Respond in the language of the user's last message."}'
[IO.File]::WriteAllText("$dir/joint.json", $config, [Text.UTF8Encoding]::new($false))
```

`gpu` 设为 `false` 可用 CPU。输出上限 `limit` 取 8 到 160，`guide` 最多 1024 字节。两路要求词表映射相同、上下文至少 1024 个词元。只在重新启动原生阅读器时读取配置。要停用联合表达，移走 `joint.json` 后重启即可。使用方式见[联合表达实验](encoder.md#联合表达实验)。

可选的 `joint.weights` 是独立的 JSON 数值投影。没有文件时从内置的两个隐元开始。下面的原生 Rust 命令在尚不存在的目录里输出一份投影和终端报告，不修改运行中的存档。它只读取参数指定的两份学习材料。不要把测试题、测试输出或验证答案当作练习材料。

```sh
cargo run --release --locked -p nncoss-encoder --features surface-training --example reflect_joint -- model/habitat-01 modelbook/knowledge/conversations.json modelbook/knowledge/reading-practice.json model/joint-trial
```

按输入文本稳定分组，实际提示词元完全相同的样本只用一次。每步先生成候选，统计目标词元是否在其中，再把真实词元作为下一步的前缀。`missing` 是两路都没有提出的目标数，`total` 是其余位置数。计算所有位置的命中比例用 `after / positions`。仅在练习组上尝试最多八次权重或结构修改，按命中数、较小宽度和分数间距依次比较。验证组总命中下降就保存原投影。分组比较只度量给定正确前缀时的预测能力。确认新对话效果后再将输出的 `joint.weights` 复制到相应存档。此过程不更新两个 Q4 文件。
