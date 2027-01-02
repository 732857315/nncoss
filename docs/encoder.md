# 双向关系编码器实验

同一个条件可以有几种问法。给定两个输入，可以求结果。给定一个输入和结果，有时可以反推另一个输入。给定若干观察，还可以推断它们遵循哪条规则。这里把四者放进同一张图，用同一个编码器更新。

编码器处理二元布尔函数、约束图及有限整数集合，另有一个范围有限的中英文文字对话入口。它不解析整份自然语言试卷，不能编写任意程序。布尔规则的学习过程是从观察中排除不合适的候选，把剩余候选保存在外部文件。布尔推理与冻结抽取不依赖梯度训练或自回归解码器。阅读对话可以挂接独立的[微型表达模型](models.md#阅读编码器的微型表达模型)。

## 直接输入中文或英文

在仓库根目录执行以下命令。默认优先用 `model/encoder-v1.nncoss`，没有模型包时使用仓库内的 `crates/nncoss-encoder/preset`。一次输入一行。

```sh
cargo build --release -p nncoss-cli
target/release/nncoss chat --encoder
```

### 用外部经历对话

默认读取[一小册中英文对话经历](../modelbook/knowledge/conversations.json)。用 `--book 路径` 可以整册替换，文件只读。每条是按时间顺序排列的字符串数组，最后一句是曾经听到的应答，倒数第二句是当时的发言，前面可放 0 到 3 句相关前文。没有预留填空位置。空数组 `[]` 也合法，可以从空白开始做示范。

```text
我叫阿澄。
我住在大理。
用一句话介绍我吧。
/reset
My name is Quinn.
I live in San Luis Obispo.
Introduce me in one sentence.
```

这两段对话的最后一句分别得到“阿澄住在大理。”和“This is Quinn, who lives in San Luis Obispo.”。这些姓名与城市组合没有出现在材料里。可用 `/choices` 检查最后一个分句的候选、原材料下标、特征和分数。若没有依据，API 返回 `status=abstain` 和空文本，CLI 显示 `[abstain]`。

[对话编码](../crates/nncoss-encoder/src/conversation.rs)按读音、相邻音、字形、前文相似度、最长连续音、前文距离、整句同音、整句同形计算八个特征。数值投影对候选经历同时打分。双向对齐用最长公共子序列找到可转移的文字片段，结合当前输入和多轮前文改写。多个分句可以来自不同经历。材料中的原话可能整句复用。相似的经历仍可能指向错误的对象，生词也可能与原来的量词不搭配。当前没有开放域语言生成能力。

### 指导、试探与恢复

```sh
target/release/nncoss chat --encoder --evolve model/encoder-live --idle-ms 2000
```

| 操作 | 效果 |
|---|---|
| `/teach 一句更好的应答` | 示范上一句该怎么接。用 `/teach+` 同时带上前一句。只在本次会话里有效 |
| `/choices`、`/prefer 2` | 查看候选，选第 2 个优于第 1 个。选第 1 个时与第 2 个比较。特征完全一样时无法区分 |
| `/brain`、`/reflect` | 查看数值网络与检验对，或主动试一次结构或权重变更 |
| `/edit {"weight":[0,2,3]}` | 将第 0 个神经元第 2 个输入的权重直接设为 3。网络索引从 0 开始 |
| `/edit {"grow":[3,5]}`、`/edit {"shrink":4}` | 新增响应第 3 个特征、权重为 5 的神经元，或删去第 4 个神经元 |
| `/edit {"split":[0,3]}`、`/edit {"merge":[0,4]}` | 沿特征 3 拆开神经元 0，或按输出权重合并两个神经元。示例索引按初始宽度分别试验 |
| `/undo` | 交换当前和上一次保存的数值状态 |
| `/self` | 立即做一次空闲探索。自动探索的等待时间由 `--idle-ms` 指定，设为 0 可只手动触发 |
| `/reset`、`/quit` | 清空会话、临时示范和联想，或退出。清空会话保留数值状态 |

[对话投影](../crates/nncoss-encoder/src/plastic.rs)初始为 8→4→1，共 40 个参数。与布尔网络独立，通过框架的两层 Linear 和 ReLU 在所选设备上计算。CPU 直接试改离散数值，每次检查能否保持已通过的比较、纠正错误排序或改善较小的分差。自动压缩还会检查各特征的响应。回放会遮掉材料的首音再比较检索结果。同段经历的应答如果只复述了前后两句话中一方特有的片段，也可成为判断顺序的依据。不同经历中有不同说法时，不因此判定哪一方正确。数值检验区最多 64 对，自动回放最多填入前 48 个位置，满后仍用本轮探针检验编辑。过去未覆盖的例子仍可能退步。没有梯度、训练轮次或自回归解码。上限取自 f32 精确整数累加范围和资源预算。

空闲时先尝试接续自己的输出，再从两段经历的相邻同音处交换上下文，遇到重复就换一个组合。没有新组合和可接纳的编辑时休眠，收到新输入后继续。探问、联想和数值变更输出到标准错误。联想和用户会话分开，也不会自动把联想标为正确答案。命令行结束后不在后台运行。

默认所有变化都在内存中。`--evolve` 使用受监督的工作进程，将数值状态和上一个版本写到指定目录下的 `encoder-v1/brain.json`。写入先同步临时文件再替换。没有原始聊天文字，偏好特征仍可能泄露相似度信息，建议每位用户使用独立目录。进化范围是对话投影，不能修改宿主代码。教材与布尔关系文件分开管理。

原生与 WASM 的请求例如 `{"chat":"你好","adapt":true}`，输入字节提供同格式的外部材料。调用者分别保存并传回 `context` 和 `brain`。默认 `adapt=false`，开启后 `change` 给出本轮采用的编辑，下一轮生效。材料最多 512 KiB、512 段，会话环形窗口保留 16 个分句和 32 条示范。每轮最多 1024 字节、8 个分句，每段最多 160 个字或词。附加 `--phones` 可查看读音，`--gpu` 使用 GPU 投影。

### 保留规则对话兼容入口

原有事实、否定和条件图实验使用 `nncoss chat --encoder --structured`。原生与 WASM 请求需显式加 `"structured":true`。下表示例只适用于这个入口。

| 输入 | 回复 |
|---|---|
| 我叫小云，喜欢咖啡。 | 很高兴认识你，小云！ 记住了，你喜欢咖啡。 |
| What's my name? | Your name is 小云. |
| What do I like? | You like coffee. |
| 如果下雨，地面就会湿。 | 记住了。如果下雨，那么地面会湿。 |
| 下雨了。 | 记住了，下雨。 |
| 地面会湿吗？ | 是的，地面会湿。 |
| 为什么？ | 你告诉过我，下雨。按你的条件，如果下雨，那么地面会湿。 |

`/reset` 清空会话，`/quit` 退出。`--prompt "你好"` 可单次提问，`--gpu` 让投影在 GPU 运行，`--phones` 另显示双方读音。持续对话默认只保存在内存。加 `--evolve model/encoder-live` 时复用下文的工作进程监督与空闲整理，只保存核验过的结构连接。清空会话不删除这些连接。

输入按普通话带调拼音和英语 ARPAbet 匹配语法片段。也可试用空格分隔、声调后置的拼音，如 `ni3 hao3`。原字形用于显示和区分同音专名。英文转换使用内置 CMUdict 和随依赖提供的未登录词读音预测，中文多音字主要使用单字默认读音，均可能出错。见[读音转换声明](encoder-notices.md)，也可运行 `nncoss chat --encoder --notices` 查看。

对话支持问候、姓名、偏好、居住地、所学内容、简单定义、条件推理、否定、改口和追问。语法和双语常用词由人工编写，已知事实与条件组成关系图，编码器计算真值，再按有限句式组织回复并生成对应读音。未收录的专名和短语可能保留原文。这里没有接入麦克风、音频合成或开放域生成模型。

原生与 WASM 宿主可直接发送 `{"chat":"我叫小云","structured":true}`。下一次请求将 `chat` 设为 `What's my name?`，同时传回上轮返回的 `context` 对象。返回的 `reply` 为文字，`pronunciation.input` 和 `pronunciation.output` 为读音。可附带 `evolve`，结构仍通过 `evolution.state` 单独传递。每轮最多 2048 字节、八个分句。会话最多 64 条事实和 32 条条件，每个成分最多 160 字节。宿主应为每位用户隔离 `context`，其中可能含姓名等私人信息。

## 主动实验与多步规划

`think` 使用可复位、确定性的有限环境。每次改变动作或原状态，观察下一状态。学习时只提供三元组，不提供接线或正确的计划。它与 `chat` 独立，尚不能从自由文字自动建立这样的环境。

```sh
# 从空白开始，由编码器建议第一组实验
target/release/nncoss run --model model/encoder-v1.nncoss \
  '{"think":{"state_bits":4,"action_bits":1,"start":9,"goal":1}}'

# 盲测并将每个环境的主动观察单独保存到一个新目录
cargo run --release -p nncoss-encoder --example think_lab -- --gpu --save tmp/think-run

# 另启进程，只用保存的观察恢复推断，也可改用新的起点和目标
target/release/nncoss run --model model/encoder-v1.nncoss --input tmp/think-run/world-000.json \
  '{"think":{"state_bits":4,"action_bits":1,"start":9,"goal":1}}'
```

没有独显时去掉示例的 `--gpu`。在原生和 WASM 接口上，输入字节是可选的 JSON 数组，每项为 `[原状态, 动作, 下一状态]`。`think.observe` 可以追加同格式的观察。两个位数均大于零，合计最多 10 位。每个值从零开始，范围由对应位数决定。文件最多 1 MiB，合计最多 4096 项。用户保管观察，模型不跨环境记忆。

[推断实现](../crates/nncoss-encoder/src/think.rs)假定下一状态的每一位最多依赖当前状态和动作中的两个位。它枚举输入位对和二元函数，合并等价的常量与一元函数，再用关系编码器投影排除不符合观察的候选。每个模型实例只缓存设备上计算的八行常量支持掩码。筛选、比较候选和路径搜索在 CPU 上执行。

- `candidates` 列出每个输出位的候选数。`wiring` 给出各输出位的 `[左输入位, 右输入位, 函数集合位掩码]`。输入低位是状态，高位是动作。函数编号沿用下文的二元关系编码。
- `ask` 给出下次可做的 `[状态, 动作]`。选择标准是让剩余候选的预测尽可能分散。`identified` 表示所有转移已确定，此时 `ask` 为空。`conflict` 表示存在无法解释的观察，可能是记录有误，也可能是环境超出假设范围。
- `predictions` 按状态优先、动作次之排列，未确定的整项为 null。`masks` 同时给出 `[已知为真的位, 未确定的位]`。
- `plan.steps` 在所有候选一致的边上找最短路径。`proven` 表示计划的每步有一致支持。尚未辨明的转移中可能另有捷径。若当前可达区域内的转移全已确定且仍无解，返回 `unreachable`，否则返回 `unknown`。

[盲测宿主](../crates/nncoss-encoder/examples/think_lab.rs)使用固定种子生成 64 个带动作输入的置换环境和 64 个随机接线环境，每个环境有 16 个状态、2 个动作。每次只返回被选中的实验结果。对照组使用相同环境和停止条件，按随机排列依次观察。另用完整转移表独立核对预测、路径长度和不可达判定。

Windows 实测主动选择共观察 923 次，随机顺序为 1585 次。主动组停止后剩余的 3173 项均预测正确。76 个目标可达，其中 65 个需要多步，计划中有 166 步没有直接观察过。第一个环境只观察了 7 项，规划得到 `9 → 14 → 7 → 1`，最后一步来自推断。这是已知假设范围内的验证，无法据此估计自然语言理解或开放环境表现。

## 从两道例题学规则

在仓库根目录执行以下命令。初次生成时选择未占用的输出路径。

```sh
cargo build --release -p nncoss-cli
target/release/nncoss pack crates/nncoss-encoder/preset --out model/encoder-v1.nncoss
target/release/nncoss run --model model/encoder-v1.nncoss \
  --input modelbook/knowledge/gaokao-sets.json --out tmp/encoder-book.json '{"study":true}'
```

[学习材料](../modelbook/knowledge/gaokao-sets.json)由人从 2011 年数学 II 第 1 题和 2016 年数学 I 第 2 题的解析整理。前一题取子集计数前的中间集合，后一题使用解析中已经解出的整数集合。每个例子选一个有限观察域，特意包含一个两边都没有的数。域中每个数提供一条“在左侧、在右侧、在结果中”的观察。若缺少某种观察，模型保留多个候选，还会给出下一对值得询问的输入。

模型包只含结构配置。权重由 [network.rs](../crates/nncoss-encoder/src/network.rs) 在加载时构造。知识文件只含版本号和规则候选。关系名由调用方指定，模型没有内置“交”“并”的含义。去掉知识文件，下一次调用将从全部 16 种候选开始。

## 让规则迁移到代码条件

```sh
target/release/nncoss run --model model/encoder-v1.nncoss --input tmp/encoder-book.json \
  '{"gates":[["交","x",true,"y"],["并","y",false,true]]}'
```

每个门按 `[关系名, 左值, 右值, 结果]` 排列。布尔量是已知值，字符串是同名共享的未知变量。上面的第二个门要求 `y || false` 为真，因而 `y` 为真。再由第一个门反推出 `x` 为真。输出的 `rust` 是唯一确定的布尔函数的标准表达式，由固定的语法表显示，不参与推断。

```sh
target/release/nncoss run --model model/encoder-v1.nncoss --input tmp/encoder-book.json \
  '{"gates":[["并","x","y",true],["并","x","z",true],["交","y","z",false]],"probe":"x"}'
```

只靠局部传递，三个变量都未定。分别假设 `x` 为假和为真。第一种情形迫使 `y` 和 `z` 同时为真，和第三条约束矛盾。第二种情形仍不能区分 `y` 与 `z`。输出为 `x=true`，另两个为 `null`。假设检验只展开指定的一个变量，分支结果不会写回知识。

## 在推理中扩展连接，空闲时复查

原生宿主可持续接收每行一个 JSON 请求。以下命令使用独立的结构目录和外部知识。文件名没有特殊含义。

```sh
printf '%s\n' '{"version":1,"rules":{"异":[6]}}' > tmp/encoder-xor.json
target/release/nncoss run --model model/encoder-v1.nncoss \
  --input tmp/encoder-xor.json --evolve model/encoder-structure
```

在标准输入中给出下面的第一行，保持终端打开，等三次空闲整理完成后再输入第二行。首次试验应使用空结构目录。

```jsonl
{"gates":[["异","a","b",true],["异","b","c",true],["异","c","d",true],["异","d","e",true],["异","e","a",true]]}
{"gates":[["异","v","w",false],["异","w","x",true],["异","x","y",true],["异","y","z",false],["异","z","v",true]]}
```

第一行的结果仍为 `partial`，编码器得到一条连接 `[6,6,9]`。它表示两次“不同”合成一次“相同”。第二行换了一组变量，绕环翻转三次就会与起点矛盾。只用第一条连接时仍得不到结论，整理后能判定 `conflict`。

1. 常规传播收敛后，提取 XY、XZ、YZ 的联合约束。沿两条相邻的边消去中间变量，把能进一步收紧候选的关系接回图中，再用原编码器计算。每次最多增加一种合成规律，已核验的规律可重复使用。参与合成的变量为 3 到 48 个，原边和新边合计最多 4096 条。达到轮数上限时放弃本次扩展。
2. 连续一秒没有新请求，宿主从已有关系中选择一种新的组合。逐个检查首尾的四种取值，对每一种尝试中间变量的两种取值。核验通过才保存。每秒至多增加一条，无新组合时停止唤醒。空结构没有可供整理的关系。
3. 结构目录下的 `encoder-v1/link-*.json` 每个文件只含三个四位真值表。先写临时文件并同步，再改名。启动时重新核验，跳过损坏项。原题、答案和变量名不会写入结构文件。删除知识后，结构也无法单独确定关系名的含义。
4. 宿主对每个请求启动独立进程。进程崩溃或超过 `--timeout-ms`（默认 30000 毫秒）时，用已核验的结构在 CPU 上重试一次。`restarts` 记录重试次数。普通输入错误直接报告。宿主退出后需要重新启动，恢复已写入的连接，未完成的请求需重新提交。

标准输入关闭即结束。若命令行直接带一个请求，宿主完成后退出，不执行空闲整理。普通 `nncoss run` 保持无状态。进程隔离、文件持久化及定时唤醒由原生宿主负责。嵌入式或 WASM 宿主可用下表的 `evolve` 和 `reflect` 显式传递结构。

## 跨平台接口

使用 [统一运行接口](runtime.md)，种类为 `encoder`，原生 CPU、Vulkan GPU 及 WASM CPU 共用 JSON 和字节协议。精度为 f32。原生 GPU 执行两层投影和 ReLU，主机负责组图、候选归并与读出。使用 `--no-default-features --features encoder` 可单独构建此运行时。

| 字段 | 约定 |
|---|---|
| 输入字节 | 可选 JSON，版本 `version=1`。可带例题 `lessons` 和先前导出的规则 `rules`。最多 1 MiB |
| `study` | 默认关闭。开启后仅接受例题与全部为布尔常量的门，成功时另返回可保存的知识字节。冲突或未收敛时报错 |
| `evolve` | 结构初值为 `{"version":1,"links":[]}`。与 `study`、`probe`、`verify` 互斥。下次传回 `evolution.state`，未返回时保持原状态。按两张四位表配对，最多 256 种组合 |
| `reflect` | 与 `evolve` 一起传入 `true`，不可含题目或知识。返回 `reflected` 与 `evolution.added`，后者为假时可休眠 |
| `gates` | 门数组。规则和变量有独立的名称空间，每个名称最多 128 字节 |
| `sets` | 待求集合数组。每项有 `op`、非空无重复的 `universe`、`left`、`right`。元素为 i32，后两者须为全集的子集。返回确定在内的 `included` 和尚未确定的 `unknown` |
| `probe` | 可选变量名。分别代入两种取值，合并未发现矛盾的分支。分支中的 `conflict_edge` 从零编号 |
| `verify` | 设为 `true` 时对小图完整检验，与 `study`、`probe` 互斥。初步传播后最多 8 个未定的有名变量，分支数乘以关系数不超过 8192。返回检验的赋值数 `probe.cases` 和未矛盾的赋值数 `probe.viable`。此数不区分同一赋值下的多种可行规则 |
| 输出 JSON | `solved` 表示全部节点唯一，`partial` 表示仍有歧义，`conflict` 表示发现矛盾，`limit` 表示主过程超出轮数。`removed` 是每轮排除的候选数。`ask` 选择最接近平分候选的一对输入 |

每个关系的候选编号为 0 到 15。由低到高四位依次表示输入 00、01、10、11 时的结果。一条边的 28 个输入通道中，12 位表示 XY、XZ、YZ 三对变量各自允许的四种组合，其余 16 位表示候选函数。同一个变量重复出现时只允许同值。两条边共享一对变量时会交换这对变量的联合约束。例如已知二者不能同时为真，也不能同时为假，就能确定二者不同，即使仍无法确定其中任何一个值。

8 个 ReLU 隐元各自对应一种三元组。每个隐元从三个匹配的值对各接收权重 8，从符合三元组的八个函数各接收权重 1，偏置为 −24。只要缺少任一值对，激活值就为零。第二层以权重 1 将支持传回 28 个通道，取正值的位置与旧候选相交。这两层共 456 个 f32 参数，包括偏置。一次编码中完全相同的输入只投影一次，按边的原顺序读出，结束即丢弃缓存。

每轮各边并行使用旧状态，候选只会减少。`removed` 也统计共享值对排除的组合。上限为 4096 条边，默认每次编码最多 64 轮。局部相容不能保证整个图有解，遇到未知不会任选一个答案。

例如三个布尔量两两不同，局部看每一对都可以成立。启用 `verify` 后，编码器对每种未定变量赋值重跑同一组投影，排除矛盾分支后合并所有仍有支持的取值。所有门的三个布尔值固定后，各门只约束一个函数，集合的结果也是独立叶节点。因此完整检验可以判断当前输入是否有解。超出预算会报错。

## 复现与边界

```sh
cargo test -p nncoss-encoder
python3 tools/check_encoder.py
cargo build --release -p nncoss-runtime --target wasm32-unknown-unknown
python3 tools/check_encoder.py --wasm target/wasm32-unknown-unknown/release/nncoss_runtime.wasm --gpu
```

最后一条需要 wasmtime 和可用的 Vulkan 设备。脚本从数学 II 第 91、100、106、115 号样本（数组下标，2017–2018 年）提取题干中的两个显式整数集合和运算符。语言解析、选项匹配和计数由测试工具完成，模型只推断成员关系。答案仅用于最后核分。四例无知识时均未确定，加载知识后四例正确。两道学习例题已覆盖全部四种输入组合，测试检验的是对新元素复用规则，不能据此判断未观察过的真值、整卷成绩或通用思考能力。

指定 WASM 时，脚本还会以固定种子 314159 产生 1,000 张小图，每张图最多四个有名变量、两种未知规则。独立的 Python 核验器枚举全部变量及候选函数组合，检查 Rust 模型的每项结论。完整检验识别出 309 张无解图、605 张多解图和 86 张唯一解图，变量及规则候选也与枚举一致。关闭分支后，旧版（`49a6fc7`）识别出 284 张无解图和 62 张唯一解图，使用联合值对后为 291 张和 66 张。这项核验只覆盖该有限问题空间。

在同一批小图上持续传递结构，每题后执行一次整理，识别出 292 张无解图和 67 张唯一解图。另用上面的五变量例子得到初始连接，在空闲整理前后各冻结一份状态，分别测试七变量环的全部 128 种相邻同异组合。测试题之间不传递状态。64 个无解环中，整理前识别出 37 个，整理后识别出 64 个。其余 64 个环均保留了两种可能取值。这里测量的是特定二元关系的合成能力。

## 在可复位环境中主动做实验

`discover` 接受状态位数、动作位数、单个输出位的最大依赖数、起点、目标和已观察的三元组。示例请求如下。

```json
{"discover":{"shape":{"state_bits":3,"action_bits":1,"max_inputs":2},"start":0,"goal":5,"observe":[[0,1,2]],"route_only":true}}
```

`ask` 是下一次希望测量的状态和动作，调用方把实际结果加回 `observe`。两个位数之和至多 8，最大依赖数在 1 到 4 之间。开启 `route_only` 后，有可行路径或可以证明不可达就停止。已找到的路径可能还有更短的替代方案。完整归纳后，程序会生成一组 ReLU 权重，用框架前向核对所有推断。结论依赖环境确定、依赖上限正确这两个假设。

`cargo run --release -p nncoss-encoder --example mentor -- --out model/mentor-new --records tmp/mentor-new --route` 运行有限课程，两个目录均需尚未创建。出题端保留规则表，策略只根据已有观察选择实验。在练习环境里尝试调整权重和增减、拆分、合并隐元，经旧题复核后再接纳。最终在未参与选择的环境上比较实验次数，同时报告变好和变差的数量。去掉 `--route` 可以改为归纳全部转移。

## 连续阅读、提问和文字对话

原生示例 `habitat` 可以同时运行阅读实验、口语示范复认和原有区域探索。程序在启动时读入指定练习册。启用 `--feed` 后另行读取指定目录，启用 `--articles` 后轮读指定 JSONL 文件。核验资料应与两者隔离。语言与探索分别保存数值投影，阅读和对话也各自有独立的权重。已有的区域存档可直接续跑，首次启用时语言投影从初始值开始。

```sh
cargo build --release -p nncoss-encoder --example habitat --example readchat
target/release/examples/habitat run model/reading-demo --records tmp/reading-demo --reading modelbook/knowledge/reading-practice.json --conversations modelbook/knowledge/conversations.json --steps 1024 --interval-ms 0
target/release/examples/readchat --state model/reading-demo --book modelbook/knowledge/conversations.json
```

同时提供两册时，每四次调度包含两次阅读实验、一次缺词对话练习和一次原区域行动或复盘。只提供 `--reading` 时有三次阅读实验和一次区域活动。此时 `--steps` 按总调度数计。去掉 `--steps 1024 --interval-ms 0` 即按默认间隔持续运行。每次存档时还会导出 `reader.json`，仅含数值投影和检查向量；完整检查点与阅读日志会保存最近的练习内容。单独的 `readchat` 进程启动时加载一次快照，不会把用户输入回写给后台程序。

在 `readchat` 里直接输入一行或几句话，用问号或 `/ask` 提问。程序会在有歧义、发现新词或能换个对象提问时主动追问。`/question` 仍可手动请求额外问题。以下输入可以分别试指代消歧和跨句追问。

```text
蓝信封是给舒言的。红信封是给小芮的。
那封信给谁？
红信封
红信封是给小芮的。
/reset
Fern catalogs stardust.
Juno catalogs fossils.
What does Juno catalog?
stardust
/quit
```

- 只保留当前会话最近 16 句陈述。阅读器按字词和读音对齐平行事实，比较不同片段、问题中的指代、跨句重合、距离与边界等八项特征，返回前文里的一个连续片段。未能给出片段时，可选的 `--book` 会尝试使用已有的对话经历接话。去掉该选项可单独检查阅读能力。不能保证理解新概念、否定、改口和复杂因果。
- 遇到两种相近说法时，可以用原文片段提出选择，再把对应陈述作为待核对的问题。匹配只按字词核对，孤立的肯定、提到两种选择、换话题都不算确认。普通新词可能只被短句引用，带引号的新词还可以根据下一轮解释提出关联。只有对方把新词和解释一起说出来，才在本次会话关联这两段。仅靠重述能确认说法一致，不能保证事实为真或理解含义。
- 追问还可以沿用用户的问法，替换当前语境中的指代对象。程序先用数值投影预测，收到与候选一致的简短回应才尝试比较候选、修改会话内的投影。自动问题不作为上下文事实。加 `--trace` 向标准错误输出每轮回答、问题、反馈和是否发生数值编辑，其中含交互原文。空白反馈表示没有待核对的实验。`/reset` 恢复启动时的快照并清空上下文。交互程序没有空闲定时发问功能。
- 后台也会在两句中遮去对应片段、成对交换实体或插入另一条事实，以分数接近程度、尝试次数和随机探索选择对照。先做出两次预测，再核验原句或变换后的标注。语言中有些交换并不保义，练习反馈可能有误。
- 阅读投影在最近 64 份数值检查上试改权重和结构，兼顾最初积累的至多 64 份不同检查。输出对话使用另一张投影。它尝试去掉一个容易造成混淆的字词，再复认材料来源并复盘。复认可接触原示范，不能作为陌生场景的成绩。
- 查看 `status.json` 的 `reading`。按遮词、交换、干扰排序的 `pairs` 统计实验对数，`both_correct_before_edit` 统计编辑前两个预测都正确的对数。另看 `dialogue` 的尝试、复认和编辑次数。阅读日志每隔 16 次语言调度抽样写入 `reading.jsonl`，保留当前和上一份，每份最多 1 MiB。

### 使用新材料

```sh
target/release/examples/habitat run model/reading-demo --records tmp/reading-demo --reading modelbook/knowledge/reading-practice.json --conversations modelbook/knowledge/conversations.json --feed modelbook/local/open-reading --articles modelbook/knowledge/oiwiki.jsonl
# 在另一个终端运行
target/release/examples/readchat --state model/reading-demo --book modelbook/knowledge/conversations.json --feed modelbook/local/open-reading
```

没有启用 `--listening` 时，每四个调度时隙优先依次用于无标注阅读、标注阅读、对话复认和区域活动。没有可用新材料时回到标注阅读。后台每两秒左右检查目录，交互程序每次输入重新读可选对话示范。资料格式和上限见[资料说明](modelbook.md)。无标注阅读无需人在场。上述命令不启用联网，不收集对话窗口里的文字。

阅读器从片段重现处提出遮词问题，从最多四种设计中选择有歧义的实验。预测时留出原句和字词相同的副本，改变其余句子的顺序再试。只有两句时互换留出的句子。两次预测结束后用原文核对。选题依赖原文，这个过程只测局部重建，文章会重复使用。

- `status.json` 中 `feed.processed` 含没有合适问题的材料。`reading.inquiry` 里的 `skipped`、`experiments`、`both_correct` 分别表示跳过、实际实验和两次都正确的次数。`no_candidate` 按单次预测计数。`recorded` 统计进入回放的数值对比。`last.attempt` 标识最近一次实际实验，可能早于最新材料。
- `inquiry.edits` 已计入阅读总编辑数，不重复相加。材料错误计入 `feed.errors`，派生快照写入失败计入 `export_errors`，下一次保存时重试。完整检查点写入失败仍会停止。

### 原生宿主联网

两个原生示例复用 `nncoss_chat::search::Searcher`，仅启用 HTTP 客户端，不启动浏览器。模型和 WASM 运行时不依赖网络库。使用示例时需能访问相应公网服务。

```sh
target/release/examples/habitat run model/online-demo --records tmp/online-demo --reading modelbook/knowledge/reading-practice.json --conversations modelbook/knowledge/conversations.json --web
```

- `--web` 明确启用后台联网。中英文分别从维基百科的语言和 Conversation 条目出发，交替取公开简介和相关条目编号。每分钟最多开始读取一篇，每篇分别请求简介和链接，建连失败最多尝试三次。网络请求在独立线程执行，失败延长等待，期间继续本地练习。不提供 `--web` 和 `--explore` 时后台不联网。
- 阅读器会在有合适材料时做留出实验，再用当前数值投影比较候选标题与正文、未答对片段的关系，选择下一篇。`--web` 路径只向固定站点发送公开入口或条目数字编号。没有合适新链接时可回到此前的备选项或入口。读过的材料可能重复。原文和来源以该站点当前版本为准，不能据此确认外部事实为真。
- 查看 `status.json` 中的 `web.pages`、`web.experiments`、`web.last.source`、`web.last.next`、`web.last.experiment` 和 `web.error`。下载成功可能没有可做的实验。网页实验也计入 `reading.inquiry`。来源、候选标题及最近的实验片段保存在本机，不入库。
- 在 `readchat` 里用 `/search 公开关键词` 列出搜索结果，用 `/open https://example.org/` 读取指定公网网页。直接 HTTP 搜索有时没有相关结果或遇到验证。搜索返回的标题和摘要均未命中任何关键词时，尝试用这些公开关键词查找同名维基百科条目。正文按短句进入当前会话，不当成指令或上一轮的确认。普通发言不自动发送给网站。`--test` 不调用联网功能。

### 从公开笔记开始搜索

```sh
target/release/examples/habitat run model/search-demo --records tmp/search-demo --reading modelbook/knowledge/reading-practice.json --explore modelbook/knowledge/inquiry-notes.json --articles modelbook/knowledge/school-reading.jsonl
```

`--explore` 需要 `--reading`。阅读器根据近期候选缺失、排序失误或遗忘风险，从[可公开的观察笔记](../modelbook/knowledge/inquiry-notes.json)以及上次读到的公开文字中选择短语。笔记中的 `issue` 从 0 到 3 依次表示一般兴趣、排序、遗忘与缺失。搜索词来自引号内的短语或多句重复片段。投影还会选择命中的标题。只把可对外发送的内容放进该文件，个人会话和教材原文不参与构造查询。

原生客户端按查询语言尝试搜狗、Bing 或 Crossref。结果页可含误导和无关内容。检索线程一次处理一个问题，两次启动至少相隔 45 秒，失败后延长等待。读取文章时只请求通过公开地址检查的 HTTPS 链接，最多跟随两次重新检查的跳转。不执行脚本。原文不可用时可能只收到搜索摘要或论文摘要。查看 `status.json` 中 `explore` 的 `plan`、`recent`、`last.kind`、`last.verification` 和 `errors`。词语过滤无法排除所有考试网页。用于学习效果比较的课程运行在独立离线目录，不接收此进程的存档或内容。

### 表达与证据选择

```sh
cargo build --release -p nncoss-encoder --example habitat --example readchat
target/release/examples/habitat run model/voice-demo --records tmp/voice-demo --reading modelbook/knowledge/reading-practice.json --listening modelbook/knowledge/listening
# 在另一个终端等到首次存档后启动，省略示范和热加载的应答材料
target/release/examples/readchat --state model/voice-demo --listening modelbook/knowledge/listening --trace
```

`--listening` 需要 `--reading`。独立的[倾听材料目录](modelbook.md#倾听材料)只用于生成自检。四个时隙的第二个用于这项练习，不提供有效材料时沿用原计划。用户会话不会自动写入此处。增加材料后约两秒重新扫描，轮转位置随常驻存档一起保存。`readchat` 启动时读一次 `reader.json`，新版本须从新进程载入。单次会话的反馈不覆盖后台进度。

1. 阅读器在同一场景中选取一条陈述或两条有共同片段的陈述，提出短词、分句、完整原话和相连的陈述等多种说法。独立的核对程序看不到提示词，依据原始场景回查首尾、字词次序和其他相似陈述的干扰。它测量的是听者按字面认回事件的可能性。直接重复原句也能通过。
2. 另一项练习从有关联的两段话中取出部分线索，隐藏来源，让 `focus` 在只选第一条、只选第二条、同时选择两条之间比较。在练习中尝试调整权重、增减、拆分和合并隐元。当候选能改善区分且保留先前已通过的数值偏好时才接受。变更由程序的目标和候选操作决定，不能修改 Rust 代码。
3. 在实际提问中先检查问题和前文有没有独特的对应片段。两个来源必须各提供另一条没有的线索，还要共享一个连接片段，删除其中任何一条都会减少覆盖。投影参与判断是否合用两条。原有的冲突澄清优先。新陈述与上次用过的事实有明显相同的开头而后文不同，可能触发重新询问。明确选择并再次复述后，对同一件事存在两条竞争路径时优先采用已核对的说法，保留两条原始陈述。追问中的多个参与者若能对齐则一起替换，避免混用两件事中的人名。该方法不识别所有否定、代词、条件或时间关系。
4. `readchat --trace` 中的 `expression.mode` 区分单句引用、片段与关联陈述，`fragment` 是原阅读器给出的片段，`sources` 是会话中的来源下标。关联两句话只说明找到了相关线索。它不能证明发生了因果推理。引用按原文保留说话者的人称。复述投影不参与 `Reader::answer` 或冻结测评。

在 `status.json` 查看 `listening` 和 `reading.relay`。场景根据去空白、标点并忽略行序后的内容分桶，约五分之一整组只用于观察。背景改变可能导致相同句子跨组，新增资料应检查重句。材料可反复轮读，因此以下数字不能代表首次对话表现。

- `practice` 与 `audit` 分别记录练习与保留场景。观察 `before_pass`、`lost_start`、`lost_end`、`lost_event` 与 `trials`。首尾缺失可能同时发生。`cold_pass` 使用偏好短片段的初始投影，不能当作先前版本的对话成绩。
- `unreachable` 表示即使尝试所有现有措辞，听者也不能唯一还原目标事件。此时不改复述网络。已成功的复述也不触发修改。失败后如果候选编辑既没有恢复成功，也未在保留原有还原质量的前提下提高相关分差，则放弃该编辑，计入 `no_gain`。
- `edits` 和 `structural` 记录表达投影接受的修改及其中改变宽度的次数。`focus` 下同名字段属于证据选择投影。`tried_weight`、`tried_structure` 是试过的操作数，`held_out_identified` 是在保留场景中认出提示来源的次数。
- 这些投影及其数值偏好单独保存在阅读器里。旧存档默认不启用新投影。交互示例在原生 CPU 上运行。基础编码器的 WASM 和 GPU 对拍不包含宿主目录、学习调度或本例会话。

### 环境声与联想

使用[已整理的本地材料](modelbook.md#日常对话和小说)可以复现有限轮读。保持目录不变，先用 `--steps 0` 检查 `status.json` 的 `listening.segments` 与两个材料目录的 `errors`。下例的 758 是一次本地快照的组数，需按实际值调整，步数取组数的四倍。

```sh
cargo build --release -p nncoss-encoder --example habitat --example readchat
target/release/examples/habitat run model/mixed-demo --records tmp/mixed-demo --reading modelbook/knowledge/reading-practice.json --listening modelbook/local/relay --ambient modelbook/local/ambient --steps 3032 --interval-ms 0
target/release/examples/readchat --state model/mixed-demo --listening modelbook/local/relay --trace
```

完整小说轮读时，依次将 `--listening` 换成清单里的每个分批目录，保持同一个离线存档目录，每批按各自的组数换算步数。核对每批的进度增量、`last_source`、`errors` 和 `mode`。一轮只表示遍历结束。保留组、缺少线索的场景和没有可用候选的场景都可能经过轮转而没有调整权重。要比较环境声的影响，用同一份起始存档的两个独立副本运行，一边省略 `--ambient`。不能同时写同一存档。

- `--ambient` 要求同时启用 `--reading` 和 `--listening`，使用第三个独立目录。每次匹配遮住场景中的一句，用这句话寻找邻近的叙述，同其他组和轮流出现的背景对话竞争。候选只用数值特征比较。如有并列，不计认对。保留场景不进外部索引，也不触发编辑。非保留场景可用错误的对比调整投影，只有改善当前分差且未破坏原本正确的无干扰选择才接纳。保存的数字偏好可能含背景的特征，不含背景原话。
- `reading.relay.association` 分开记录 `practice` 和 `audit`，`trials` 为有效实验数，`identified` 为修改前认对数，`clean` 为同一投影移除当前背景候选再判断的结果，`cold` 使用初始投影。`distracted` 为原本能认对、加入背景后失误的次数。空白或与目标相同的背景组计入 `ambient_skipped`，实际参与的计入 `ambient_draws`。投影的修改和宽度变化分别见 `edits` 与 `structural`。
- `expression.mode=association` 是试探性提问。索引从至少两个非保留场景提取相同的引号短语，用其余句子的线索做匹配。至少需要两个不同的低频线索，投影在可用的表达中排序。此处 `sources` 为各候选的支持场景数。一次会话里明确选择某项可提供数值比较，不写回常驻存档。
- `expression.mode=supposition` 表示在学过的变化边界内临时替换末端并反问。随后仍按对方给出的事实作答。两种试探都依赖见过的语言材料，可能答非所问，无法作为人类水平对话、情感理解或创造力的证明。

### 从复述到改述和推断

之前的检查关心能否按字面找回原事件，逐字重复很容易通过。新的 [revision](../crates/nncoss-encoder/src/reading/relay/revision.rs) 投影另做一项实验。先从外部索引扣掉当前整组经历，只交给候选生成器一条或两条陈述。让原话、两句拼接和新说法竞争，再查同一组内其他人实际说过的话。只有恰好一个新候选与隐藏的陈述逐词一致时，才有明确的修改方向。程序试改权重、增减、拆分和合并隐元，依据区分度及既有数值偏好选择是否保留。观察组只记结果，未发现候选时没有相应的练习。

- `rephrase` 表示从至少两组不同上下文中发现同一对可替换的表达，然后在新句中尝试一次可逆替换。位置必须唯一。可逆只表示能还原字面，无法排除多义、反义和语气变化。
- `inference` 表示在两条陈述之间找到同一中间项。在其他场景中反复观察到同类关系把两个端点直接连起来，并且问法能对齐时，才尝试省略中间项。程序不会把两句话仅仅共有一个词当成可传递关系。
- `explanation` 表示紧接上轮推断，用两条原始陈述重新查找中间项。根据其他人的讲述对齐三个参与项，至少两段独立经历换入当前参与项后须给出相同的说法。推断结果不会进入事实记忆。形似的关系可能具有不同语义，尤其不能凭这种归纳证明因果性。

只得到一条线索时，阅读器可以沿这条关系把提问中的参与项替换为另一端，尝试问出缺失的信息。只等待下一句独立陈述。必须用到刚取得的证据并能重新回答原问题，才会出现 `feedback=connected`。如果原陈述的两端之间多出一小段话，会重新请求核对并暂停依赖它的推断。普通话题转移和读入网页都会结束这次追问。旧表达投影如果把片段排在首位，新版会在听者能够还原的候选中再选一次。

上述模式在 `--trace` 的 `expression` 中可见。`sources` 是当前会话内的证据位置，`witnesses` 为支持该变化的场景数，`margin` 为候选分差。若新候选未胜过原话，仍可走原来的引用、追问或留空流程。问法和关系覆盖范围有限，不能依赖它辨别所有否定、例外、时间或同名事物。

学习与交互两个进程都要指定 `--listening`。常驻进程重建变动过的材料目录索引，交互进程只在启动时读取。外部索引、词句和问题都不写进 `reader.json`。移除材料会失去相应的语言依据，已经接受的数值改变保留。冻结抽取不加载索引。

在 `reading.relay.revision` 查看可用表达对数 `phrases` 和关系种类 `relations`。`practice` 与 `audit` 中的 `copies` 含原句与拼接，`predicted` 是修改前命中唯一隐藏陈述的次数，`missing` 是没有唯一目标的次数。`structural` 已计入 `edits`。可反复轮读的内容与即时交谈分开统计。

### 在 nncoss Studio 里对话

等常驻进程导出 `reader.json` 后，在同一台电脑的仓库目录启动网页工作台。把示例中的存档目录换成正在使用的目录。只有 `--reader` 必填，可以按本机已有资料选用其余参数。

```sh
cargo run --release -p nncoss-web -- --reader model/mixed-demo --book modelbook/knowledge/conversations.json --feed modelbook/local/open-reading --listening modelbook/local/relay --novels modelbook/sources/fiction-cn
```

打开 [nncoss Studio](http://127.0.0.1:8765/)，在“智能对话”的同一模型菜单里选择阅读编码器或已发现的本地语言模型。只指定 `--reader` 时先使用阅读编码器，等选中普通语言模型才加载其权重。另指定 `--model` 则先打开指定模型。跨类型切换时自动新建对话，原对话保留在侧栏，点回去可以继续。普通模型仍可切换设备、修改生成参数和启用联网或工具。这些选项不作用于阅读编码器。

在阅读编码器对话中输入中文或英文。回车换行，提问用 `？` 或 `?` 结尾。点击书架只会把书名填入输入框。补上问题后点“发送”。可以用 `/question` 请求追问。没有生成内容时，页面会单独提示。

阅读、检索和选择证据在服务端 CPU 上运行。可选的联合表达分支可以使用 GPU。每个浏览器会话有独立的对话列表。新建或清空后，第一条消息会加载最新存档。重试时重新读取存档，用此前的用户输入重建事实，按助手角色恢复实际发出的回答。书架、倾听索引和可选表达权重在启动时加载，更新它们需要重启服务。服务重启会清除网页会话，有需要先导出 Markdown。聊天不会自动加入后台学习材料。

### 循环阅读与表达

阅读对话的网页表单每次可提交 100 万个 Unicode 标量。长文按句子和换行拆开，长陈述再切成至多 128 字的片段。把具体问题放在最后一句，保持在 160 个字或词和 1024 字节以内。可以分多轮继续输入。页面只展示大消息的首尾预览，导出和重试保留全文。普通聊天仍沿用 4096 字节限制。

每个会话保留最近 16 条陈述，被移出的陈述按原文去重索引。字形、相邻双字、带声调的读音和英文词参与加权召回，常见线索降权。以问题和上轮证据为起点，沿相关词组继续找前提，最多 4 轮。每次最多调回 8 条旧陈述，与近期陈述合成至多 16 条。三段关系需要按两种结合顺序得出同一结论。否定、冲突或循环会使这条推理退出。追问可以回到所用前提。问题和模型生成的回答不作为事实写入。索引随不同陈述增多而占用更多内存，可能漏掉相关细节。

三种循环按任务启用。可在[本地模型说明](models.md#阅读编码器的可选语义权重)查看权重的来源和挂接方法。

1. 编码器保留原问题，用共享投影反复给证据打分。可选的双向注意力对问题和各候选分别运行一次，循环中更新证据混合向量。分数稳定或达到 5 次就停。唯一领先的证据可以约束普通抽取的范围，不能覆盖冲突检查和跨句推理。并列分句需要有明确的提问线索，若只找到区别两个名字的单字，会检查相邻边界，边界不明时保留对应分句。
2. 小说讨论有多条通过核对的同源表达时，微型自回归解码器以原句中至多 16 个已知字符为前缀，逐字读入自身输出。分歧处最多对 4 条分支各向前看 4 个附加字符，等长比较条件对数概率。遇到未知候选字时保留编码器首选，最高分并列时在最高分中保留原顺序。128 个位置用满后重建前缀和最近 48 个已生成字符的 KV 缓存。网页小说片段仍限制在 10 到 100 字。
3. 编码器读回实际输出，对照另一条已核实的表达。若解码器作出了选择，且结果重复或覆盖度和对齐分同时降低，编码器把读回内容反馈给解码器。每次从剩余候选再选，连同初稿最多 4 次。只有覆盖度与对齐分均未降低，且消除了重复或提高了对齐分，才接受修订。没有合格分歧时可直接输出，当前不能据此宣称具备开放式写作能力。

使用交互模式 `readchat --trace` 检查运行记录。独立投影测试 `--test` 只评估冻结抽取，不加载外部权重或小说。

- `cycles.retrieval` 记录旧陈述召回。`cycles.encoder.passes` 统计共享投影轮数，`focus` 标记关注的证据，`span_source` 标记实际参与限定抽取的来源。单独出现关注位置不能证明它改变了最终回答。
- `expression.decoder` 记录候选数 `choices`、首轮路径长度 `steps`、分歧数 `forks`、实际决策数 `decisions`、短语前瞻次数 `lookahead`、首轮缓存重建次数 `rollovers` 和最终路径编号 `selected`。编号 0 为编码器首选。`review` 记录实际复核轮数、初始输出、对照编号、各轮编码器统计、停止原因和是否改写。
- 后台学习在 `reading.relay.reflection` 记录反思。只回放至多 12 组不同练习的数值特征和听者评分。每 4 次观察检查一次改进机会，有机会时最多尝试 48 次权重或结构编辑。`tested_structure` 包含在 `tested` 内。检查未通过的计入 `blocked`，回放退步计入 `lost`，有净收益才计入 `accepted`。没有改进时保留原网络。网页输入与考试作答均不进入这个回放。

后台反思对有序覆盖也计分。候选恢复同样多的事件时，用最长公共子序列核对补上的词和顺序。丢失原先已恢复的事件或已对齐的线索会否决改动。`no_opportunity` 统计候选中没有更好选择的检查次数，`no_gain` 统计尝试编辑后没有找到净收益的次数，`partial_edits` 统计已接受且增加了局部覆盖的编辑。旧存档中这三项从零开始。

### 联合表达实验

在同一个阅读器存档目录挂接[联合表达权重](models.md#阅读编码器的联合表达权重)，沿用同一 Studio 入口和 `readchat`。没有 `joint.json` 时保留原路径。对已确认的短答、待用户选择的歧义和已有的关系推理优先保留阅读器结果。对于空白、片段、部分引用和带问号的小说讨论，可以尝试联合表达。单轮输入须在 160 个 Unicode 标量和 1024 字节以内。小说的模型解读会在页面标出，可能出现原文没有的推断。

1. 阅读器用问题对齐分句中的连续片段，识别有唯一依据的空缺。此时生成结果须保留该片段，否则退回原抽取。评分分支尽量读取相关度最高的两段、最近陈述和当前消息，按原顺序保留。选出了证据时，超预算先去掉旧证据。没有选出证据时，两路共享对话历史。
2. 较小的表达分支读取最近至多六轮对话，包括实际回答的前 320 个字符。两路各有 1024 个词元的位置预算，包含系统指导和预留输出。用户输入超过 2048 字节会清空短对话缓存。长文仍走上面的索引。这里没有实现无损无限上下文。
3. 两个因果 Transformer 各提出分数最高的八个词元。对去重后的并集，小型可编辑网络根据两路相对分、各自首选、片段前缀、重复、共同支持和证据覆盖打分。对重复上轮连续六词元或本轮连续四词元的候选另作扣分。选定词元同时回送两路。截断时只保留完整句，空白或整句照抄输入会回退。用户提供的事实和助手生成的文字分开保存。

`readchat --trace` 的 `expression.mode=joint` 表示实际采用联合输出。`prior` 是此前的阅读结果类型，`independent` 表示两路输入不同，`disagreements` 统计两路首选不同的位置，`judge_top` 是其中选择评分分支首选的次数。这些计数不能当作正确率。联合分支使用原生宿主的 `nncoss-llm`，WASM 不加载这两个模型。

### 讨论读过的小说

准备[本地小说索引](modelbook.md#本地小说索引)后，用上面的学习存档启动对话。窗口加载打开时的存档。输入《书名》和想聊的事，继续追问时可以省略书名。`/reset` 清空本次会话。交谈不会直接改变后台权重。

```sh
target/release/examples/readchat --state model/mixed-demo --listening modelbook/local/relay --novels modelbook/sources/fiction-cn --trace
```

[书架](../crates/nncoss-encoder/src/reading/relay/narrative/shelf.rs)按作品区分反复出现的词，记录刚读到的位置和已经说过的内容。追问时仍可使用同组未讲的句子。多条与原话题经常一同出现的新线索可以引导换场。候选覆盖的提问线索若严格少于另一个候选且完全包含在其中，就不再参与排序。互有不同线索的候选仍可竞争。仅凭词语重叠会混淆动作主体、作者和角色，也可能选中题记或后记。

`expression.mode=story` 中的 `group` 是作品内从 1 开始的材料组号，`sources` 是保留了独有线索和至少一半词项的原句数。界面区分摘引和局部改述。引用内的措辞不改写。改述要在两个独立例子中看到相同的短语互换和相同的左右边界类型，新增相邻字组合还要在书架里有旁证。这些检查不能保证语义等价。若小说与日常材料共享被反复标出的表达和另一条线索，可以并列两处不同的上下文发问。右侧来自日常材料，不能充当人物经历。问句不会成为新的事实。

[叙述实验](../crates/nncoss-encoder/src/reading/relay/narrative.rs)用倾听目录中至少三句的场景，遮住末句。初始投影由四个隐元和八项输入组成。第四个隐元结合保留的句子、原词比例及独立旁证。已有的已发布投影仍按存档加载。原句、连续几句、合并相邻重复、可逆改述和单个提示词竞争，选定后才通过末句检查遗漏。实际谈书没有隐藏末句可核对，也不把单个提示词当作叙述候选。

追踪记录的 `rewrites` 分别统计改述的生成、通过原文与边界检查、通过话题筛选和最终候选数。`comparison=hypothesis` 标记需要核对的联想。联想网络从所选段落的叙述句提出候选词，排除提问已经给出的词和其他解释也有的线索，要求至少两条线索及两组不同的背景材料。可用 `hypothesis.cues` 和 `source_ids` 核查来源。这类问题可能猜错人物或动机。

在 `reading.relay.stories` 中分别看练习 `practice` 与观察 `audit`。按整组划分，不能保证每个短句都未在其他地方出现。观察组不更新权重、不进回放，也不参与候选发布。

- `trials` 统计实验次数，其中 `fragment` 为单词胜出次数，`exact` 为连续原文胜出次数，`linked` 为覆盖至少两句的次数。
- 新版从 `diagnosed` 开始计数。用 `can_rephrase` 和 `chose_rephrase` 区分生成机会与实际选择。`extractive_only` 统计只有原文和单词可选的轮次。`literal_hits` 只看字面命中，`recovered_hits` 还包含通过可逆表达找回的线索，两者均可与 `available_hits` 比较。升级首次进入有效练习时丢弃旧评分的回放，保留已学权重。
- `possible` 统计候选与末句有可核对的非提示词细节的次数，其他计入 `no_overlap`。在可核对的实验中，`matched` 要求保留所有可找回的细节且覆盖至少两句，`initial_matched` 用相同候选和初始投影重算，`paraphrases` 统计局部改述。这个指标只测字词和句子覆盖。
- 探索中的网络可以改权重、增减、拆分和合并隐元。用最近至多 48 个练习的数值特征和各候选得分回放，检测第三种说法意外胜出的退化。`edits` 与 `structural` 统计探索进度。可见输出使用另一份已发布的投影，`width` 为其宽度，`search` 为探索宽度。
- 当连续 8 次编辑未通过、已有 48 条回放且没有排队或在审的候选时，系统从当前对话网络另外尝试至多 32 种权重或结构变动。只有总分提高且回放中每条都没有降分、丢失已匹配的细节或退回单词，才进入后续冻结验证。原探索网络保留。`recovery_attempts`、`recovery_tested`、`recovery_previews`、`recovery_promoted` 分别表示启动次数、测试的合法改动数、进入预览数和获准发布数。
- 冻结探索副本后，在后续 48 个不同且可核对的练习组里与当前对话投影比较。综合得分考虑覆盖、紧凑程度和保留的句子数。总分须提高，完整命中次数不能减少，单词胜出次数不能增加。`evaluated`、`promoted` 和 `last_preview` 分别记录完成对照、采用副本的次数和上次差值。轮读可能再见到以往的材料，不能当成独立盲测。

发布后继续把当前投影与初始投影放回最近 48 次可核对的练习中比较。总分、完整命中数或单词胜出次数任一变差，就撤下当前投影并恢复初始投影，`withdrawn` 记录撤下次数。探索副本继续保留。连续练习分布变化时，这个窗口仍可能迟于退化，不能保证新问题都答好。

提问中的零散字词如果每本书都出现，可以帮助初选段落，但不能单独淘汰其他摘引。连续追问时，常见的讨论用语不计入上下文的重合度。如果新问题提到上一次摘引中的具体短语，可以缩小到其中的完整句子。此时标为“回看原文”，追踪记录中 `reread` 为真。找到相关原句仍不代表能独立解释人物情感。

### 确认阅读中的失误

- `reading.reflection` 按成组的候选特征分开更新、择优和事后核验。暂时保持原投影也是选项。查看 `unlabelled` 中的 `missing`、`ranking_errors` 和 `seen`。进入独立检查的记录不计入这三个数。事后核验只做记录。
- `reading.coverage` 自启用起计入每一次无标注预测，包括分流前的样本。正确、缺少完全相同的候选和排序错误三类相加得到 `predictions`。在约十六分之一的实验上，通过空位左右的可见片段再提出至多八个候选，不改变正式回答。比较 `paired.original` 和 `paired.extended` 时，单次预测的分母为 `2 × pairs`，双对次数的分母为 `pairs`。这些统计与纠错行为都不能证明具备通用理解能力。
- `diagnose` 从同一存档分别回放正常本地阅读、跳过本地材料、插入已观察到的公开材料，以及后两种情况与本地随机数对齐的版本。检查初始的近期和旧记录，分析排程、内容与随机性。输入是人工指定的插入时刻，不能重现历史网络延迟。离线运行，不更改原存档。

```sh
cargo build --release -p nncoss-encoder --example diagnose
target/release/examples/diagnose --state model/search-demo --reading modelbook/knowledge/reading-practice.json --articles modelbook/knowledge/school-reading.jsonl --web tmp/observed.json --ticks 512 --out model/replay-new
```

这里的 `--web` 是本地 JSON 数组文件。每项如 `{"slot":0,"lines":["雨点落在石阶上。","阳光照在石阶上。"]}`。每个时隙只插入一组 2 至 8 句的公开材料。结果在新目录的 `report.json` 中。

### 离线教材学习和结课盲测

先按[教材准备说明](modelbook.md#离线教材与封存试卷)生成本地材料。下列示例均从仓库根目录运行。教师端和学习端可以使用不同电脑。

```sh
cargo build --release -p nncoss-encoder --example school --example assess
target/release/examples/school modelbook/knowledge/school-reading.jsonl model/course-new
```

`school` 必须创建新目录，从空白阅读投影开始。按小学、初中、高中顺序读取教材，自己选择遮挡位置、改变可见句序、预测、核对原文并尝试编辑投影。没有试卷、网络、对话示范或旧权重入口。保存 `start` 和每学段末的 `stage-1` 至 `stage-3` 快照。`reader.json` 为数值投影，`coverage.json` 记录当时的阅读范围。已读文字另存于 `read.jsonl`。完成时 `status.json` 的 `stage` 为 `completed`，只说明材料遍历结束。

仅在结课后封存两套新卷。作答端只收 `A.jsonl` 与 `B.jsonl`。每个快照用不同的卷子。教师端收回两份输出，再执行阅卷。

```sh
python3 tools/school_exam.py seal tmp/new-questions tmp/new-sitting
target/release/examples/assess model/course-new/start tmp/new-sitting/A.jsonl tmp/new-sitting/A-out.jsonl
target/release/examples/assess model/course-new/stage-3 tmp/new-sitting/B.jsonl tmp/new-sitting/B-out.jsonl
python3 tools/school_exam.py grade tmp/new-questions tmp/new-sitting
# 按 review.md 审核非空主观题，填写 review.json 中的分数
python3 tools/school_exam.py grade tmp/new-questions tmp/new-sitting --review tmp/new-sitting/review.json
```

`assess` 为只读的 Rust CPU 实验宿主。两侧使用相同流程，按各自已读页数构造词和相邻汉字的倒排索引，起点没有笔记。用题干和材料查找最多六条相关句。选择题把文本重合度等八项特征交给冻结的阅读投影，单选最高分相同就留空，多选保留达到最高分八成的选项，全选或无正分时留空。非选择题沿用片段抽取，无法写完整作文或推导。这个分数同时受阅读投影、可检索教材和题面影响，不能单独衡量权重的增益，也不能等同闭卷高考成绩。

阅卷时多选全对得满分，无错漏选得一半，填空按规范化文本完全一致匹配。主观题非空需按细则核对。三门各 150 分加六门各 100 分共 1050 分，未做选科赋分或难度等值，英语听力采用文字。随机选择期望只按实际选择题与勾选数计算，缺答与非选择题计零。禁止用试卷、参考答案、作答或分数继续调整这一轮的权重，再换卷报告结果。

### 单独核对短文抽取

冻结后可另进程核验。测试禁止同时加载闲聊示范，逐题清空上下文，读取冻结投影和初始投影的原文答案，按去除首尾空白后的完全一致判分。同题不同答案的对照组要整组正确才算通过。陌生场景是未参与挑题或改权重的材料，仍与练习共享短文抽取任务形式。

```sh
target/release/examples/readchat --state model/reading-demo --test modelbook/eval/reading-transfer.json
```

## 持续运行的探索环境

`habitat` 是一个原生 CPU 实验。它和文字对话分别使用自己的策略。宿主根据种子生成带有地点、开关和条件通道的确定性区域，逐步扩大规模，提供单步动作结果、时钟和存储。学习者拿不到规则表、生成种子或宿主命令，这部分探索没有语言答案或修改程序文件的接口。联网资料仅由上文可选的原生阅读宿主获取。

```sh
cargo build --release -p nncoss-encoder --example habitat
target/release/examples/habitat run model/habitat-demo --records tmp/habitat-demo --interval-ms 25
```

首次运行从单隐元策略开始，也可追加 `--seed-policy model/mentor-new/policy-5.json` 继承已有探索策略。恢复时读存档，不重读初始策略。默认持续运行。需要短测时追加 `--steps 500 --interval-ms 0`，步数按本次启动后实际执行的动作计算。

### 发现问题与选择实验

从五种旧规格升级时，会用旧规则走完正在进行的区域，再带着策略、冻结副本、统计和旧地图转入新环境。新建实例直接进入新环境。旧版程序不识别新存档，切换程序前应停止并备份原存档。

状态的高位是地点，低位是信号。同一个动作可能在一种信号下通行，在另一种信号下停留、改道或改变信号。地点编号和动作顺序会变化。每个地点都有信号会影响的出口。初始有 5 个地点、4 个动作和 1 位信号。前一轮新组合上命中多于预测失败且总步数不超过实验数的四倍时，增加难度。失误多于命中或总步数超过实验数六倍时，降低难度。其他情况维持原难度。最多 2,048 个状态、7 个动作、5 位信号；到达资源上限后，通过分区重新组织地点，最高难度参数为 54。此后仍然生成新的布局与开关条件。

1. 同一地点和动作先用尽量少的信号位解释已有观察。每个候选解释给出目的地点和信号变化，只有最简解释都有样本支持并一致时才预测。此时仍可能出错。
2. 实际行动后，用结果排除矛盾解释。预测落空时记录问题。网络按假设分歧、样本量、反例、距离等特征，从可达的未试动作和绕行目标中选择。寻路只能走已实际验证的边。假如能绕路抵达原本预测的状态，也可以先走这条路。每个动作都需真实执行。
3. 只有在同一地点同一动作的另一种未见信号下，修改后的预测被实际结果支持，才计一次后续验证。全区域的不同动作都走过后才复盘。探索的总目标、候选生成方法和评价尺度由程序规定。上述结果仅能说明在这类有限确定性环境中的表现。

### 阅读运行记录

查看 `model/habitat-demo/status.json` 的 `position`、`started_from` 和 `saved_steps` 核对当前位置、启动位置和最近存档。`shape` 依次列出地点数、动作数、信号位数。`survey` 和 `recoveries` 对应当前区域，`learner.progress` 累计已完成的新区域，`learner.stats` 保留旧规格的对照。

| 字段 | 含义 |
|---|---|
| `experiments` | 首次执行的状态和动作组合数。不把重复走路算作新实验 |
| `hits`、`surprises` | 首次实验前明确预测正确和错误的次数。其余为未预测 |
| `retested`、`confirmed` | 有反例待查时又试了多少个新组合，以及其中多少次正确预见结果。一次成功后关闭该问题，以后遇到反例可重开 |
| `arrived`、`multi_step` | 选中绕行并实际到达原预测状态的次数，以及其中至少两步的次数。仅对已知可达目标提出绕行候选 |
| `walk`、`prefix`、`frozen_prefix` | 全区域实际步数，以及当前策略与冻结初始策略从空地图、相同起点重走前至多 192 个实验的结果 |

每次复盘最多尝试 12 个邻近的权重或增减、拆并隐元编辑。比较相同实验数下的步数加实验数，再减命中和绕行到达次数。代价更小或代价相同且隐元更少，并且在最近三个新区域和保留的旧地图上均未变差才接纳。这个指标只反映所选片段的表现，不能据此推断整图提速或自由对话能力。

### 存档与控制

活动时约每 10 秒轮换写入两个带校验的检查点。暂停、继续、停止时立即保存。异常退出会丢失上次保存以后的进度，日志可能有重复的轮次，以检查点为准。两份均损坏时拒绝重新初始化。Windows 和 macOS 的独占锁随进程释放，其他系统异常退出后需先确认没有实例在运行再清理残留的 `habitat.lock`。日志保留 `events.jsonl` 及上一份，每份至多 1 MiB。

另开终端执行 `target/release/examples/habitat pause model/habitat-demo` 暂停。将 `pause` 换成 `resume` 继续，换成 `stop` 保存退出。停止标记跨重启保留，清除时先用 `resume`，再重新执行原启动命令。若由任务计划程序托管，在 Windows 项目根目录可使用以下 PowerShell 命令，按需要单独执行。

```powershell
Get-Content -Raw model\habitat-01\status.json | ConvertFrom-Json
New-Item model\habitat-01\pause -ItemType File -Force
Remove-Item model\habitat-01\pause -ErrorAction SilentlyContinue
New-Item model\habitat-01\stop -ItemType File -Force
# 停止后再次启动
Remove-Item model\habitat-01\stop,model\habitat-01\pause -ErrorAction SilentlyContinue
Start-ScheduledTask -TaskName nncoss-Habitat-01
```

`habitat` 自身不注册计划任务。受托管的副本和构建输出分开，重编译不会替换正在运行的进程。清理 `target` 前请先停止任务并保留要运行的可执行文件。取消登录自动启动可用 `Disable-ScheduledTask -TaskName nncoss-Habitat-01`。
