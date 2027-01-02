# 外部资料（modelbook）

`modelbook/` 保存知识与大脑分离实验用到的外部资料：测验题、课本、算法资料，以及由它们生成的知识库。课本和算法资料用于测验、检索及独立于模型的规则归纳。主动阅读实验单独使用下面的原创练习材料。

可以公开再分发的部分提交到仓库，大文件用 Git LFS 管理，并统一镜像到 Hugging Face 数据集 [w732857315/nncoss-knowledge](https://huggingface.co/datasets/w732857315/nncoss-knowledge)。受版权保护或能按下文重新获取、生成的部分只保存在本机，已列入 `.gitignore`。

范围是幼儿园到高中。课本来源 ChinaTextbook 只有小学、初中、高中，另有五四学制、大学与习题目录：五四学制与六三学制的内容相同，不重复选用；大学教材不在范围内。幼儿园没有全国统一教材，山东省使用的《山东省幼儿园课程指导》（山东省教学研究室与明天出版社编）没有公开的电子版，网上只有来源不明的个人上传，不予采用；幼儿园部分改用教育部公开发布的《3-6岁儿童学习与发展指南》（2012）与《幼儿园教育指导纲要（试行）》（2001），两者规定了 3–6 岁儿童在健康、语言、社会、科学、艺术五个领域的学习与发展目标和教育建议。

[对话经历](../modelbook/knowledge/conversations.json)是为[文字交互实验](encoder.md)另写的中英文示范。它们用于读音对齐、片段组合与排序回放，回放可影响独立的对话投影。它们与上面的课本和考试资料分开，不参与考试核分。

## 目录

| 路径 | 内容 | 入库 | 来源与许可 |
|---|---|---|---|
| `eval/gaokao/` | 2010–2022 年高考客观题 14 类共 1781 道，含标准答案与解析 | 是 | [GAOKAO-Bench](https://github.com/OpenLMLab/GAOKAO-Bench) 的 `Data/Objective_Questions/`，原样复制；Apache License 2.0，许可证原文见 `eval/gaokao/LICENSE` |
| `eval/gaokao/subjective/` | 2010–2022 年高考主观题 18 类共 1030 道（解答题、填空题、阅读、默写、写作技能、改错等），含参考答案与分值 | 是 | GAOKAO-Bench 的 `Data/Subjective_Questions/`，原样复制；许可同上 |
| `eval/code_contests/test.parquet` | 165 道 Codeforces 竞赛题（难度 800–3500），含公开、隐藏与生成的测试数据 | 否 | DeepMind [CodeContests](https://github.com/google-deepmind/code_contests) 测试集，CC BY 4.0，托管在 [Hugging Face](https://huggingface.co/datasets/deepmind/code_contests) |
| `knowledge/gaokao-sets.json` | 人工整理 2011 年数学 II 第 1 题、2016 年数学 I 第 2 题解析中的集合，扩充观察域并标注来源。供[双向编码器](encoder.md)学习，和核分题分开 | 是 | 改编自 GAOKAO-Bench，见 [Apache License 2.0](../modelbook/eval/gaokao/LICENSE) |
| `knowledge/oiwiki.jsonl` | OI Wiki 的算法与计算机知识，按标题切成 12138 段，每段带出处 | 是（LFS） | [OI Wiki](https://github.com/OI-wiki/OI-wiki)，CC BY-SA 4.0 与 The Star And Thank Author License；本文件作为改编作品同样按 CC BY-SA 4.0 提供 |
| `knowledge/textbooks-manifest.json` | 选用的 318 册小学、初中、高中课本清单：全部学科，每科一个版本（优先人教版、统编版），另加 19 套初中数学中考真题与练习；记录源仓库路径、分卷大小与 Git 对象哈希 | 是 | 课本来自 [ChinaTextbook](https://github.com/TapXWorld/ChinaTextbook)，版权归各出版社所有 |
| `textbooks/pdf/` | 按清单下载的课本 PDF，约 5.61 GB | 否 | 同上，受版权保护，仅供个人研究 |
| `textbooks/text/幼儿园/` | 上述两份幼儿园指导文件整理成的纯文本，共约 2.9 万字；原件在 `sources/kindergarten/` | 否 | 教育部[《3-6岁儿童学习与发展指南》](http://www.moe.gov.cn/srcsite/A06/s3327/201210/t20121009_143254.html)、[《幼儿园教育指导纲要（试行）》](http://www.moe.gov.cn/srcsite/A06/s3327/200107/t20010702_81984.html) |
| `textbooks/tree.json` | ChinaTextbook 仓库的完整文件树，重新选书时使用 | 否 | GitHub API |
| `knowledge/textbooks.jsonl` | 从课本 PDF 与幼儿园文本提取的正文段落，每段带出处 | 否 | 由课本生成，受版权保护 |
| `knowledge/store-base/` | 课本、幼儿园文本与 OI Wiki 合并后的知识库，`nncoss-know` 直接读取 | 否 | 由上面的段落生成 |
| `knowledge/store-160/` | 最初 160 册课本与 OI Wiki 的知识库，共 44,913 段；[实验记录](brain-experiments.md)第五章的结果都用它测得 | 否 | 同上 |
| `sources/` | OI Wiki 与 GAOKAO-Bench 的源码压缩包及解压目录，幼儿园文件原件 | 否 | 各自来源 |

## 已发布镜像

[nncoss-knowledge](https://huggingface.co/datasets/w732857315/nncoss-knowledge) 提供 GAOKAO-Bench 的逐题 JSONL 与原始 JSON、OI Wiki 的 12,138 段、CodeContests 的 165 行测试 Parquet，以及 318 册课本的来源清单。各来源分别保留 Apache-2.0、CC BY-SA 4.0 + SATA、CC BY 4.0 等许可和署名，详见数据集卡及其中 `licenses/`、`checksums.json`。课本 PDF、课本或幼儿园正文、含这些正文的知识库不上传，镜像中的 `textbooks` 配置只含路径、大小和 Git 对象哈希。

在仓库根目录执行以下命令，可按现有目录结构下载开放资料；不会下载课本正文：

```bash
python3 -m pip install huggingface_hub==0.36.2
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('w732857315/nncoss-knowledge', repo_type='dataset', local_dir='.', allow_patterns=['modelbook/eval/gaokao/**', 'modelbook/eval/code_contests/test.parquet', 'modelbook/knowledge/oiwiki.jsonl', 'modelbook/knowledge/textbooks-manifest.json'])"
```

本地 CodeContests 文件已核对为 165 行、63,077,400 字节，SHA-256 为 `aa426cbdb202bf8703b658bcb31fd1878ca7cfd33ca07d3b703dc94ca6a2b651`。`load_dataset` 的配置名、Parquet 显式读取方式和 `store-oiwiki` 建立方法见数据集卡。

## 复现

所有命令都从仓库根目录执行。课本与 OI Wiki 的处理需要 [tools/knowledge_requirements.txt](../tools/knowledge_requirements.txt) 中的 PyMuPDF。

1. 下载课本。脚本按清单下载到 `modelbook/textbooks/pdf/`，自动拼接分卷，并逐个分卷核对 Git 对象哈希；已下载的文件会跳过，加 `--verify` 时也重新核对：

   ```bash
   python3 tools/fetch_textbooks.py
   ```

   要调整选书，先取得完整文件树，再按脚本中 `WANT` 的版本规则重新生成清单：

   ```bash
   curl -sSL "https://api.github.com/repos/TapXWorld/ChinaTextbook/git/trees/master?recursive=1" -o modelbook/textbooks/tree.json
   python3 tools/fetch_textbooks.py --select modelbook/textbooks/tree.json
   ```

2. 下载幼儿园文件并整理成纯文本。`.doc` 与网页的转换用 macOS 自带的 textutil，其他系统需要 LibreOffice：

   ```bash
   python3 tools/fetch_kindergarten.py
   ```

3. 提取段落。课本 PDF 按页、按段落切分，并删除没有 Unicode 映射的字体造成的乱码，一段中可读字符不到一半时整段丢弃；纯文本按段落切分：

   ```bash
   python3 tools/extract_passages.py --textbooks modelbook/textbooks/pdf --texts modelbook/textbooks/text \
     --output modelbook/knowledge/textbooks.jsonl
   ```

   `oiwiki.jsonl` 已随 LFS 入库；如需从头重新生成，可先下载 OI Wiki 源码（`curl -sSL https://github.com/OI-wiki/OI-wiki/archive/refs/heads/master.tar.gz | tar -xz -C modelbook/sources/OI-wiki`），再由同一个脚本按 Markdown 标题切分：

   ```bash
   python3 tools/extract_passages.py --oiwiki modelbook/sources/OI-wiki/OI-wiki-master --output modelbook/knowledge/oiwiki.jsonl
   ```

4. 构建知识库工具并导入知识库：

   ```bash
   cargo build --release -p nncoss-knowledge
   target/release/nncoss-know ingest --store modelbook/knowledge/store-base --input modelbook/knowledge/textbooks.jsonl
   target/release/nncoss-know ingest --store modelbook/knowledge/store-base --input modelbook/knowledge/oiwiki.jsonl
   ```

5. 下载 CodeContests 测试集到 `modelbook/eval/code_contests/test.parquet`：

   ```bash
   python3 tools/fetch_eval.py
   ```

每段的格式为 `{"id": ..., "source": ..., "text": ...}`，与 `nncoss-know ingest` 的输入格式一致。测评时 `tools/eval_gaokao.py` 会把知识库复制到 `tmp/<标签>/store`，模型在测评中写下的笔记只进入这份副本，不改动 `store-base`。

## 原创中英文阅读材料

[阅读练习](../modelbook/knowledge/reading-practice.json)包含 40 段人工构造的短对话情境，中英文各 20 段。每段提供前文、问题和原文片段。运行时可以用它和[对话示范](../modelbook/knowledge/conversations.json)做数值权重和结构的无梯度试改。[迁移核验](../modelbook/eval/reading-transfer.json)单独编写，中英文各 12 段，含 6 组问题相同、事实不同的对照。核验文件仅用于冻结后计分，不能加入练习册或作为对话示范。详见[文字实验说明](encoder.md)。

### 临时扩充对话和阅读材料

将自行整理、有权使用的 UTF-8 资料放进 `modelbook/local/open-reading/`，此目录不入库。不要放入冻结核验题、私人聊天记录或敏感文字。目录只读取第一层，限制为 256 个目录项中最多 64 个材料文件，单文件最多 64 KiB，合计最多 512 KiB。可先写成其他扩展名，再改名发布。

- `.txt` 为无标注短文，用换行或句末标点分隔。程序过滤代码等内容，每组使用 2 至 8 句。新文件或改动会加入待阅读队列，队列上限 512 组。重启会重新读取目录里的文本。
- `.json` 为与[对话示范](../modelbook/knowledge/conversations.json)相同的二维字符串数组，每段 2 至 5 句，按时间顺序排列，最后一句为应答。合并后最多 512 段。程序会跳过不合规文件。
- `--articles` 单独指定每行包含 `text` 字符串的 JSONL，例如本库的 `knowledge/oiwiki.jsonl`。逐段读取，保存文章字节位置和段号，文件读完后循环。单条记录上限 64 KiB。

后台保存的检查点、状态和阅读日志可能含有材料片段。交互窗口只加载已导出的阅读器和对话示范，普通输入不加入材料目录。运行参数见[使用新材料](encoder.md#使用新材料)。

## 离线教材与封存试卷

准备好上文的本地课本正文，在仓库根目录运行 `python3 tools/prepare_school.py`。只使用 `modelbook/knowledge/textbooks.jsonl` 中按学段、科目和书目组织的记录。根据来源名、正文中的考试和答案标记以及成组选择项排除可疑页，切分可读句子。结果 `modelbook/knowledge/school-reading.jsonl` 保留学段、科目、来源页和文字，仅在本机使用。OCR 缺失、断句和漏标都会影响覆盖。应核对来源清单，发现混入考试材料时从清洁来源重建并重新开始独立课程。不要导入既有评估集、题库、解析、网络抓取或对话日志。

[离线教材学习和结课盲测](encoder.md#离线教材学习和结课盲测)使用另行命制的试卷，每次新建本地目录。每科一对 JSON 文件，如 `chinese.json` 和 `chinese-b.json`，存放在教师端 `tmp/` 内。九科为语文、数学、英语、思想政治、历史、地理、物理、化学、生物学。

- 顶层 `subject` 为科目名，`sections` 为材料数组。每组含 `title`、`context` 与 `items`。独立作答必需的信息写入材料或题干，题目不跨组引用。
- 每题提供 `ask`、`points`、`key`。选择题用 `choices` 存不带字母的选项，答案为升序大写字母，多选另设 `multi` 为真。填空接受用竖线分隔的等价答案，主观题另附 `rubric`。两卷每科各题型题数及总分应一致。
- 封存前检查题目、材料和选项指纹，交换选项顺序也按重复处理。保留教师端的 `tmp/code-encoder/exam-history.json` 和作答端的 `tmp/code-encoder/used-papers/`，清除本地记录会丢失相应的跨次检查。不同措辞、替换数字和近义题还需人工复核。只传盲卷给作答端，阅卷资料、试卷和成绩不进入学习目录或 Git。

## 倾听材料

[生活对话](../modelbook/knowledge/listening/scenes.json)和[变化与歧义](../modelbook/knowledge/listening/changes.json)提供原创中英文短场景。[不同说法](../modelbook/knowledge/listening/voices.json)在不同语境重复局部的表达变化。[关联叙述](../modelbook/knowledge/listening/paths.json)包含刻意平行的空间、事件和追问示例，用来观察能否补全缺失的一环。部分说法重复，见过这些形式后换入新对象仍属有限迁移。这些材料可参与[改述和推断](encoder.md#从复述到改述和推断)，不加载到回答示范库。需要增加本地材料时可将这些文件复制到 `modelbook/local/relay/`，将该目录同时交给两个宿主的 `--listening`。该目录不入库，不与 `--feed`、`--conversations` 所在的目录共用。

每个 JSON 文件为多个场景的数组，每个场景包含 2 至 8 个单行字符串。使用事先检查过的生活对话、观察与改口经历，保留来源和原话的不确定性。不要放入考试材料、个人对话日志或模型自己的猜测。热加载读取目录第一层，最多 64 个文件，每个文件最多 64 KiB，合计 512 KiB。状态会显示材料文件名。已有的字词过滤不能代替对内容来源的核对。

[换个角度看](../modelbook/knowledge/listening/viewpoints.json)有 18 组中文和 6 组英文原创短场景，涉及说话者视角、听错后的更正、角色互换和寻找反例。这里保留连贯的经历，供倾听过程自行抽取线索。将该文件复制到本地倾听目录即可在线加入，已有的阅读会话在下次启动宿主时才更新倾听索引。

### 日常对话和小说

倾听、背景交谈、试卷各用独立目录。倾听里增加了[看法和感受](../modelbook/knowledge/listening/perspectives.json)、[观察与想象](../modelbook/knowledge/listening/possibilities.json)、[临时假设](../modelbook/knowledge/listening/alternatives.json)和[有引号的表达](../modelbook/knowledge/listening/noticing.json)。[原创闲聊](../modelbook/knowledge/ambient/everyday.json)另放在背景里。生活叙事可以提及高考。不要引入试题、答案、解析、考卷或题库。宿主会拦截一部分明确标识，仍需检查来源和实际内容。

四份原创材料补充了叙事和表达练习。[阅读讨论](../modelbook/knowledge/listening/book_circle.json)用虚构书名引出 24 组关于情节和人物的对话。[复述](../modelbook/knowledge/listening/retellings.json)用 56 个生活片段展示怎样把经过讲短。[情绪线索](../modelbook/knowledge/listening/perspective_pairs.json)把 36 个场景中的言行和感受联系起来。[近义表达](../modelbook/knowledge/listening/wording.json)给出 28 对短语，每对出现在 4 种语境里，供阅读器观察哪些说法可以互换。

本地获取和清洗使用 Python 3.10 及以上版本。以下外部材料都保存在被忽略的 `modelbook/sources/` 中。原文、选段、署名、授权与清单留在本地，不将数据集页面的标签解释为原作的再发布许可。

- 运行 `python3 tools/prepare_ambient.py` 获取 [ChatterBot 固定版本](https://github.com/gunthercox/chatterbot-corpus/tree/eec45b284424c9784a5baab78368b1a9ff3b656f) 中六份中文或英文对话，依赖 PyYAML。保留 BSD 三条款许可和审核过的 44 组。
- 运行 `python3 tools/prepare_hf_ambient.py` 获取 [Haidass Chat 2.0](https://huggingface.co/datasets/DALabCommunity/Haidass-Chat-2.0-146M-Data) 中文第一分片的前 512 KiB。从 1,037 个完整记录中选取 30 段合成对话。保留 Apache 2.0 许可和 NOTICE。两份背景材料均使用固定内容校验和人工选段。
- [《和奶奶一起过暑假》](https://www.storybookscanada.ca/stories/zh/0243/)和[《离家进城的那一天》](https://www.storybookscanada.ca/stories/zh/0324/)为 2015 年儿童故事的中文译本。运行 `python3 tools/prepare_fiction_zh.py --fetch`，保留 CC BY 4.0 署名文件。
- [Starfish](https://archive.org/details/starfish_rifters)（1999）、[Makers](https://craphound.com/makers/download/)（2009）和 [For the Win](https://craphound.com/ftw/download/)（2010）限本地非商业阅读实验。按[脚本](../tools/prepare_fiction.py)内的 URL 和文件名保存三本完整 TXT 与第一本的校对 EPUB 到 `fiction/`，运行 `python3 tools/prepare_fiction.py`。第一本的 TXT 为 OCR，选段取自 EPUB。保留各自的 CC BY-NC-SA 2.5 或 3.0 署名与改动说明。
- 中文小说来自 [qhchina 固定快照](https://huggingface.co/datasets/qhchina/100_top_chinese_novels/tree/f5b27715a970cef23f8974dd939d2d8b139a3b4a/data) 的《活着》《白鹿原》《长恨歌》《马桥词典》和 [NovelStory 固定快照](https://huggingface.co/datasets/NovelStory/NovelStory/tree/1159658565a5d70fef36e160e2d8e65e96a47a58) 的《九州缥缈录》《哑舍》。年代按作品发表或系列早期出版年份核对。源站文件完整性由 SHA-256 核对，不保证与纸书逐字等同。按[本地整理脚本](../tools/prepare_novel_txt.py)的文件名将有权使用的 TXT 放到 `fiction-cn/`，保留源编码，运行 `python3 tools/prepare_novel_txt.py`。单卷《哑舍 2》与合集重复，不重复收录。
- 整理脚本只做文本预处理。它将正文按句子和长度切成小组，去除目录、链接、题卷标识和部分噪声，按整组内容去重。输出清单 `fiction-cn/inventory.json`、20 个独立轮读目录 `fiction-cn/batches/book*-*` 和常驻用的 194 组跨章节抽样 `fiction-cn/mixed/`。抽样包含《哑舍》里提到高考的两个片段。抽样源自同一套正文，不能拿来做独立测评。

[日常感受](../modelbook/knowledge/listening/inner_life.json)增加了 48 个原创生活场景，覆盖八种情感。末句标示的感受只代表该情境中的一种解读。按整组划分后有 41 组练习和 7 组观察。

手工将 `knowledge/listening/*.json`、`sources/fiction-cn/mixed/*.json`、`sources/fiction/fiction-en.json` 和 `sources/fiction-zh/fiction-zh.json` 复制到 `modelbook/local/relay/`，共 17 个文件、790 组。本机另有 `spoken01.json` 至 `spoken03.json` 共 16 组，合计 20 个文件、806 组。将 `knowledge/ambient/everyday.json`、`sources/chatterbot/everyday-web.json` 和 `sources/hf-chat/ambient-hf.json` 复制到 `modelbook/local/ambient/`。以上源路径相对于 `modelbook/`。元数据、授权文件和 TXT 留在原目录。运行方式见[环境声与联想](encoder.md#环境声与联想)。

### 本地小说索引

整理好中文小说后，可从仓库根目录启动对话。

```sh
cargo run --release -p nncoss-encoder --example readchat -- --listening modelbook/local/relay --novels modelbook/sources/fiction-cn
```

`--novels` 在启动时按 `inventory.json` 的书序读取 `batches/bookNN-NN/*.json`，跳过留出组，在内存中建立只读索引。可以用《书名》指定作品。`/reset` 清空会话并保留索引，更换材料后需重启。索引不写入模型，加载时不联网。小说目录及其子目录不能同时用作 `--listening`、`--feed` 或 `--book` 的来源。`--novels` 与 `--test` 互斥。
