# 双向关系编码器实验

同一个条件可以有几种问法。给定两个输入，可以求结果。给定一个输入和结果，有时可以反推另一个输入。给定若干观察，还可以推断它们遵循哪条规则。这里把四者放进同一张图，用同一个编码器更新。

第一版只处理二元布尔函数、由它们组成的约束图，以及有限整数集合上的逐元素运算。它不解析自然语言试卷，不能编写任意程序。学习的含义是从观察中排除不合适的候选，把剩余候选保存在外部文件。没有梯度训练，也没有调用语言模型或自回归解码器。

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

## 跨平台接口

使用 [统一运行接口](runtime.md)，种类为 `encoder`，原生 CPU、Vulkan GPU 及 WASM CPU 共用 JSON 和字节协议。精度为 f32。原生 GPU 执行两层投影和 ReLU，主机负责组图、候选归并与读出。使用 `--no-default-features --features encoder` 可单独构建此运行时。

| 字段 | 约定 |
|---|---|
| 输入字节 | 可选 JSON，版本 `version=1`。可带例题 `lessons` 和先前导出的规则 `rules`。最多 1 MiB |
| `study` | 默认关闭。开启后仅接受例题与全部为布尔常量的门，成功时另返回可保存的知识字节。冲突或未收敛时报错 |
| `gates` | 门数组。规则和变量有独立的名称空间，每个名称最多 128 字节 |
| `sets` | 待求集合数组。每项有 `op`、非空无重复的 `universe`、`left`、`right`。元素为 i32，后两者须为全集的子集。返回确定在内的 `included` 和尚未确定的 `unknown` |
| `probe` | 可选变量名。分别代入两种取值，合并未发现矛盾的分支。分支中的 `conflict_edge` 从零编号 |
| `verify` | 设为 `true` 时对小图完整检验，与 `study`、`probe` 互斥。初步传播后最多 8 个未定的有名变量，分支数乘以关系数不超过 8192。返回检验的赋值数 `probe.cases` 和未矛盾的赋值数 `probe.viable`。此数不区分同一赋值下的多种可行规则 |
| 输出 JSON | `solved` 表示全部节点唯一，`partial` 表示仍有歧义，`conflict` 表示发现矛盾，`limit` 表示主过程超出轮数。`removed` 是每轮排除的候选数。`ask` 选择最接近平分候选的一对输入 |

每个关系的候选编号为 0 到 15。由低到高四位依次表示输入 00、01、10、11 时的结果。一条边有 25 个输入通道，分别表示三个布尔量的六个可能值、十六个函数候选和三个变量同一性标志。64 个 ReLU 隐元各验证一种“输入对和函数”组合，第二层向所有角色返回 22 个支持计数。每轮各边并行使用旧状态，共享节点对支持取交集，候选只会减少。上限为 4096 条边，默认每次编码最多 64 轮。局部相容不能保证整个图有解，遇到未知不会任选一个答案。

例如三个布尔量两两不同，局部看每一对都可以成立。启用 `verify` 后，编码器对每种未定变量赋值重跑同一组投影，排除矛盾分支后合并所有仍有支持的取值。所有门的三个布尔值固定后，各门只约束一个函数，集合的结果也是独立叶节点。因此完整检验可以判断当前输入是否有解。超出预算会报错。

## 复现与边界

```sh
cargo test -p nncoss-encoder
python3 tools/check_encoder.py
cargo build --release -p nncoss-runtime --target wasm32-unknown-unknown
python3 tools/check_encoder.py --wasm target/wasm32-unknown-unknown/release/nncoss_runtime.wasm --gpu
```

最后一条需要 wasmtime 和可用的 Vulkan 设备。脚本从数学 II 第 91、100、106、115 号样本（数组下标，2017–2018 年）提取题干中的两个显式整数集合和运算符。语言解析、选项匹配和计数由测试工具完成，模型只推断成员关系。答案仅用于最后核分。四例无知识时均未确定，加载知识后四例正确。两道学习例题已覆盖全部四种输入组合，测试检验的是对新元素复用规则，不能据此判断未观察过的真值、整卷成绩或通用思考能力。

指定 WASM 时，脚本还会以固定种子 314159 产生 1,000 张小图，每张图最多四个有名变量、两种未知规则。独立的 Python 核验器枚举全部变量及候选函数组合，检查 Rust 模型的每项结论。一次实测中，完整检验识别出 309 张无解图、605 张多解图和 86 张唯一解图，变量及规则候选也与枚举一致。这项核验只覆盖该有限问题空间。
