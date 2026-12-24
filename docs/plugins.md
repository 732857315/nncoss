# 插件架构与零退化规范（nncoss-plugin）

`nncoss` 采用**内置静态零开销快路径 + 外部受信任插件按需加载**的统一插件架构，在复用 `nncoss-nn`（`Task`、`CustomOp`、`OpSpec`、`ExtensionRegistry`）与 `nncoss-runtime::open` 的前提下，将业务规则与扩展算子从通用内核解耦，同时保证主程序无需重新编译即可动态加载外部插件，并且支持 `--no-default-features` 静态精简构建。

## 分层边界与零退化铁律

1. **核心内核（不可替代的高性能基座）**：张量、内存池、线程池调度、基础数学、SIMD/GEMM/量化核、Vulkan SPIR-V 编译器与 0-ULP 算子内核留在 `nncoss-core` / `nncoss-gpu*` / `nncoss-nn` 中，不强迫核心计算经过通用插件分派。
2. **零锁直线内置快路径**：`nncoss-runtime::open` 先直线匹配内置 `MODELS` 表；命中内置模型（`llm` / `asr` / `tts` / `vision` / `diffusion`）时**零锁、零目录扫描、零动态库加载、零 WASM 初始化**，返回原有的原生直达 `Task` 实现。
3. **加载期一次性绑定**：清单校验、ABI 版本核对、SemVer 依赖检查、冲突拒绝与 SHA-256 信任校验均在 `install` / `enable` / `open` 阶段完成；热推理循环保留原有融合算子、缓冲区复用与异步 GPU 提交，无逐算子 JSON 序列化、锁或 GPU 回读。
4. **严格零退化、必测门禁与可比性验收**：任何插件路径须通过 [bench_ab.py](../tools/bench_ab.py) 正反交替 A/B 验收（≥10 轮，95% CI ≤ 1%，噪声超限自动扩测至 60 轮，绝不将测不准算通过）；除 Exact 输出哈希外，强制核对模型/量化、设备、精度、线程、预热、轮数与负载字段跨侧及后续轮无漂移，任一不一致返回 `INCONCLUSIVE(INCOMPARABLE)`；`p50_ms`、`p95_ms`、`fps`、`load_ms`、`first_frame_ms`、`peak_rss_mb` 及 GPU `peak_vram_mb` 均为**必测门禁项**，禁止设为 `gate=false` 或省略（违者返回 `INCONCLUSIVE(REQUIRED_METRIC_UNGATED)` / `REQUIRED_METRIC_MISSING`，即使 P50 下降而 P95/首帧/RSS 翻倍也绝不判 `PASS`）；四阶段加载分解须显式标记 `diagnostic=true` 输出为 `DIAGNOSTIC`（`[诊断]`），与必测门禁明确区分。出现可复现退化时阻止该路径替换默认实现。详见 [长期性能目标](performance-goals.md)。

## 插件形态与安全边界

| 插件形态 | 产物形式 | 跨边界约定 | 信任与隔离 |
|---|---|---|---|
| `static` | 编译期 Rust 静态链接 | 直接实现 `Task` / `CustomOp` 注册进 `PluginRegistry` | 全目标支持（含 `wasm32-unknown-unknown` 与精简静态构建） |
| `native` | 原生动态库（`.dll` / `.dylib` / `.so`） | 版本化 C ABI 函数表 `NncossPluginV1`（`ABI_VERSION = 1`）+ 不透明 `*mut c_void` 句柄 + 插件侧 `free_buffer`，**绝不跨库暴露 Rust trait 对象** | 仅加载显式启用且入口文件 SHA-256 匹配受信任指纹的插件；版本槽位隔离，旧会话持有 `Arc<LoadedNativePlugin>` 直至自然结束 |
| `wasm` | `wasm32-unknown-unknown` 模块（`.wasm`） | 纯 Rust `wasmi` 沙箱，导出 `nncoss_wasm_abi_version` / `alloc` / `free` / `op_specs` / `run_op` | 强制 `max_memory_bytes` 与 `max_fuel` 双重上限；宿主导入仅提供受能力门控的 `nncoss_plugin_host.log`，默认零文件与零网络权限 |

## 统一清单（`nncoss-plugin.json`）

```json
{
  "id": "nncoss.chestnut-quality",
  "name": "板栗质检业务插件",
  "version": "1.0.0",
  "abi_version": 1,
  "kind": "native",
  "entry": "nncoss_chestnut_quality.dll",
  "sha256": "<64位十六进制SHA-256>",
  "description": "将板栗商检分级、重量档位与批次验收规则从通用视觉引擎解耦",
  "capabilities": ["cpu", "gpu", "vision", "custom_op"],
  "dependencies": {},
  "provides": {
    "tasks": ["chestnut-quality"],
    "ops": ["chestnut.grade_score"]
  }
}
```

## 本地插件管理与使用示例

独立外部插件位于仓库 `plugins/` 目录（未纳入根 Cargo workspace，证明主程序无需重编即可动态加载）：
- `plugins/chestnut-quality`：首个独立业务插件，将板栗商检分级（特级/一级/二级/坏果拒收）、重量档位与批次合格判定从 `nncoss-vision` 通用视觉引擎中解耦，同时提供 `chestnut-quality` 任务与 `chestnut.grade_score` 自定义算子。
- `plugins/example-vision-passthrough`：零附加逻辑外部视觉任务插件（`vision-plugin-bench`），专供 `nncoss bench task --path direct|registry|plugin` 隔离测量插件边界开销。
- `plugins/example-op-native`：外部原生 C ABI 自定义算子示例（`plugin.scale_bias`）。
- `plugins/example-op-wasm`：外部 WASM 沙箱自定义算子示例（`wasm.affine_scale`）。

```bash
# 1. 独立编译并打包全部外部插件（不重新编译主程序 target/release/nncoss）
python3 tools/build_plugins.py --out tmp/plugins-dist

# 2. 安装、查看与显式启用插件（默认安装后未启用，须显式 enable）
target/release/nncoss plugin install tmp/plugins-dist/chestnut-quality --enable
target/release/nncoss plugin install tmp/plugins-dist/example-op-native --enable
target/release/nncoss plugin install tmp/plugins-dist/example-op-wasm --enable
target/release/nncoss plugin list
target/release/nncoss plugin info nncoss.chestnut-quality

# 3. 无需重编主程序，直接运行外部业务插件推理与自定义算子
target/release/nncoss run --kind chestnut-quality --model model/chestnut-vision/chestnut-vision-v10-cnn448.nncoss \
  --gpu --input sample.jpg '{"mm_per_px": 0.15}'
target/release/nncoss plugin run-op plugin.scale_bias --input 1,2,3,4 --attrs '{"scale":2.0,"bias":0.5}'
target/release/nncoss plugin run-op wasm.affine_scale --input 1,2,3,4 --attrs '{"scale":3.0,"bias":1.0}'

# 4. 升级、回滚、停用与卸载（旧会话持有旧版句柄直至结束）
target/release/nncoss plugin disable nncoss.chestnut-quality
target/release/nncoss plugin rollback nncoss.chestnut-quality
target/release/nncoss plugin remove nncoss.chestnut-quality

# 5. Studio 零 JS 网页管理：启动 nncoss web 后访问 http://127.0.0.1:8765/plugins
# 6. 静态精简构建验证（例如仅编译视觉引擎，不含外部插件与其他模态）：
cargo check -p nncoss-runtime --no-default-features --features vision
```

## 同提交 A/B 零退化验收命令

```bash
# 隔离比较直接调用、内置注册表、进程内静态注册与外部动态库插件四路径（同提交、同内核、同硬件）
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path direct --json
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path registry --json
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path static --json
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path plugin --kind vision-plugin-bench --plugin-dir <store> --json

# 四路径功能、负例拒绝、空目标无哈希与四阶段加载计时回归检查（需非空真实检测场景）
python3 tools/check_bench_task.py --nncoss target/release/nncoss --plugin-dir <store> --model <v10.nncoss> --image <sample.jpg> --cycles 3

# 自动正反交替 >=10 轮（95% CI > 1% 自动扩测至 60 轮），任何统计显著退化或哈希不一致立即失败
python3 tools/bench_ab.py --config <ab_cfg.json> --out <ab_report.json> --md <ab_report.md>
```

## Windows 真机零退化实测（i7-13700H + RTX 4060，修正版 `bench_ab.py`）

完整原始样本与逐轮哈希归档于 [bench/results/windows-x86_64/20261221-plugin-ab](../bench/results/windows-x86_64/20261221-plugin-ab)：

1. **主程序不重编加载外部插件实测（Windows `.dll` + `.wasm`）**：主程序 `nncoss.exe` 仅编译一次（SHA-256 保持不变），独立编译安装并显式启用全部 4 个外部插件后，实测通过 `plugin.scale_bias`（`[2.5,4.5,6.5,8.5]`）、`wasm.affine_scale`（`[4,7,10,13]`）、`chestnut.grade_score`（`[85,30]`）、RTX 4060 真实 29 颗板栗图 `chestnut-quality`（`objects=29`, `batch_verdict=REJECT`）以及 Studio `/plugins` 零 JS 发现页（HTTP 200）。
2. **严格 A/B 门禁捕获并修复 `VisionTask` 每帧拷贝退化**：
   - 修复前（`pre-fix/ab_direct_vs_registry.json`）：`VisionTask::execute` 每帧执行 `input.to_vec()` 拷贝 2.1 MB RGB24 图像，导致 `direct` vs 内置 `registry` 出现可复现退化：RTX 4060 P50 `13.45 → 14.34 ms`（`+5.34%`, `p=0.0014`）、CPU 10T `37.44 → 37.87 ms`（`+1.31%`, `p=0.0184`）、RSS `+2.1 MB`（`p=0.0000`），被严格门禁判定 `FAIL(REGRESSION)`。
   - 零拷贝 `RgbView<'a>` 修复后（`post-fix/ab_direct_vs_registry_postfix.json`，40 轮正反交替，Exact 原始 `f32::to_bits()` `output_hash` 100% 一致）：
     - RTX 4060：`p50_ms` `13.478 → 13.533 ms`（均值 `13.953 → 13.728 ms`, `-1.61%`, `p=0.3350`），`peak_vram_mb` `621.0 vs 621.0 MB`（`+0.004%`），`peak_rss_mb` `115.0 → 115.1 MB`（`+0.1 MB`）；
     - CPU 10T：`p50_ms` `37.350 → 37.328 ms`（均值 `37.359 → 37.367 ms`, `+0.0206%`, `p=0.9625`），`peak_rss_mb` `53.9 → 54.2 MB`；
     - 统计显著退化完全消除（按修正后严格零损失口径，置信区间跨越 0 诚实标为 `INCONCLUSIVE(NOISY)`，不伪称 `PASS`）。
3. **早期外部原生 DLL 边界实测（`post-fix/ab_direct_vs_plugin_postfix.json`，14 轮交替，Exact `output_hash` 100% 一致）**：
   - 注：该历史归档中外部 `nncoss_vision_passthrough.dll` 因旧脚本文件名笔误尚未随 `RgbView` 同提交重编，因此测得 RTX 4060 `p50_ms` `13.459 → 14.526 ms`（`+9.13%`, `p=0.0046`, `FAIL(REGRESSION)`）、CPU 10T `36.835 → 38.548 ms`（`+4.01%`, `p=0.0000`, `FAIL(REGRESSION)`）、RSS `+2.45 MB`；该历史归档保留原貌，同提交重编后的最新双端四路径实测见下节。
4. **插件化前后 LLM 对比（`pre-fix/ab_pre_vs_post_llm.json`，`3508e44` vs `9ebaed7`，30 轮交替，Exact `tokens_hash` 100% 一致）**：
   - RTX 4060 `Qwen3-0.6B Q4`：`prefill +0.07% ±0.32%`、`decode +1.10% ±1.61%`、`VRAM 845 vs 845 MB (0%)`、`RSS 586.25 vs 586.23 MB`；CPU 10T：`prefill -0.37% ±1.00%`、`decode -0.55% ±0.87%`（均无统计显著退化，`p > 0.17`）。空载 CLI 启动 `nncoss --version` 因默认内置 `wasmi` 增加约 `1.0 ms`（`21.0 → 22.0 ms`），对启动敏感场景可使用 `--no-default-features` 精简静态构建。

## 同提交 Release 四路径实测与加载四阶段分解（Windows + macOS）

吸收 `nn-task.patch`（`--path static` 真实 `register_static_task` 路径、外部插件拒绝内置名、全量 `TrackedObject` JSON 逐轮哈希、`objects == 0` 输出 `output_hash: null`、保留未舍入原始样本及 `tools/check_bench_task.py`）并接入**四阶段加载耗时分解**（`discover_ms`、`integrity_ms`、`dlopen_ms`、`model_open_ms`，**绝不跳过 SHA-256 完整性校验**）后，我们在 Windows（i7-13700H + RTX 4060）与 macOS（i7-8850H + AMD Radeon Pro 555X MoltenVK）均以**同提交 `--release` 统一编译参数**（`opt-level=3`、`lto=thin`、`codegen-units=16`、`strip=symbols`）重编主程序 `nncoss` 与 `plugins/example-vision-passthrough`（Win DLL `3.69 MiB` / Mac dylib `3.44 MiB`），在真实非空板栗场景（`chestnut-vision-v10-cnn448.nncoss` + `0003_multi_white_tray_c0f6a11b.jpg`）完成全量验收：

- 原始未舍入样本归档：
  - Windows：[bench/results/windows-x86_64/20261221-task-4path](../bench/results/windows-x86_64/20261221-task-4path)
  - macOS：[bench/results/macos-x86_64/20261221-task-4path](../bench/results/macos-x86_64/20261221-task-4path)
- **功能与跨端 Exact 核验**：
  - `tools/check_bench_task.py`（`--score-threshold 0.05`、CPU 2T、3 轮正反交替 × 4 路径 = 12 次/端，含 5 项负例拒绝与空场景 `output_hash: null` 断言）在 Windows 与 macOS 均全部通过：双端全部 24 次运行检出 `objects = 160`，全量 `TrackedObject` JSON 哈希跨系统完全一致（`56571233fa38a79b`），且 `plugin` 路径均实测 `integrity_ms > 0` 与 `dlopen_ms > 0`。
  - 默认模型阈值 A/B 实测（`objects = 29` 颗真实板栗）覆盖 Windows RTX 4060、Windows CPU10、macOS CPU6 与 macOS MoltenVK 555X 共 4 套后端、4 条路径、数百次独立进程，全量 `TrackedObject` JSON 哈希**逐轮逐端 100% 一致**（`8796b85341384cae`）。

### 同提交 Release 四路径交替 A/B 与加载四阶段分解汇总

| 平台与设备 | 对比（A=direct vs B） | 轮数 | 稳态 `p50_ms` (A → B, 相对变化, p) | 总加载 `load_ms` (A → B) | 查找 `discover` | SHA-256 `integrity` | 动态加载 `dlopen` | 模型打开 `model_open` (A → B) | RSS / VRAM | 判定 |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|
| Win RTX 4060 | `direct` vs `registry` | 36 | `12.874 → 13.084` (+0.89%, p=0.591) | `178.64 → 175.89` | `0.003` | `0.000` | `0.000` | `178.64 → 175.88` | `115.3→115.6` / `621→621` | `INCONCLUSIVE` |
| Win RTX 4060 | `direct` vs `static` | 36 | `12.772 → 13.077` (+2.85%, p=0.054/0.050; fps -2.44%, p=0.040) | `174.93 → 177.85` | `0.007` | `0.000` | `0.000` | `174.93 → 177.84` | `115.3→115.6` / `621→621` | **`FAIL`** |
| Win RTX 4060 | `direct` vs `plugin` (DLL) | 36 | `12.988 → 13.313` (+0.55%, p=0.719) | `179.83 → 195.22` (+8.71%, p=0.000) | `0.202` | **`11.974`** | `0.414` | `179.83 → 182.51` | `115.3→116.0` / `621→621` | **`FAIL`** (`load_ms`) |
| Win CPU 10T | `direct` vs `registry` | 36 | `37.395 → 37.613` (+0.45%, p=0.101) | `7.641 → 7.642` (-1.95%, p=0.632) | `0.003` | `0.000` | `0.000` | `7.641 → 7.636` | `54.7→54.9` | `INCONCLUSIVE` |
| Win CPU 10T | `direct` vs `static` | 36 | `37.412 → 37.561` (+0.10%, p=0.765) | `7.719 → 7.653` (+3.87%, p=0.273) | `0.007` | `0.000` | `0.000` | `7.719 → 7.645` | `54.8→54.9` | `INCONCLUSIVE` |
| Win CPU 10T | `direct` vs `plugin` (DLL) | 20 | `37.272 → 37.588` (+0.95%, p=0.019) | `7.855 → 20.701` (+153.2%, p=0.000) | `0.197` | **`11.839`** | `0.391` | `7.855 → 8.279` | `54.7→55.4` | **`FAIL`** (`p50/fps/load`) |
| Mac CPU 6T | `direct` vs `registry` | 28 | `91.043 → 91.651` (-0.09%, p=0.962) | `13.913 → 13.885` (+1.27%, p=0.316) | `0.006` | `0.000` | `0.000` | `13.913 → 13.871` | `63.5→64.6` | `INCONCLUSIVE` |
| Mac CPU 6T | `direct` vs `static` | 28 | `90.847 → 92.586` (+1.15%, p=0.156) | `13.924 → 13.830` (+0.01%, p=0.994) | `0.011` | `0.000` | `0.000` | `13.924 → 13.815` | `63.6→64.6` | `INCONCLUSIVE` |
| Mac CPU 6T | `direct` vs `plugin` (dylib) | 28 | `89.649 → 89.748` (-0.50%, p=0.591) | `13.472 → 35.279` (+159.0%, p=0.000) | `0.107` | **`19.876`** | `1.283` | `13.472 → 13.972` | `63.6→66.0` | **`FAIL`** (`load_ms`) |
| Mac MoltenVK 555X | `direct` vs `registry` | 28 | `97.940 → 97.952` (+0.09%, p=0.772) | `56.145 → 55.760` (-2.73%, p=0.328) | `0.004` | `0.000` | `0.000` | `56.145 → 55.750` | `48.9→49.5` | `INCONCLUSIVE` |
| Mac MoltenVK 555X | `direct` vs `static` | 28 | `98.147 → 97.817` (-0.33%, p=0.348) | `57.510 → 55.416` (-4.04%, p=0.152) | `0.008` | `0.000` | `0.000` | `57.510 → 55.404` | `48.8→49.5` | `INCONCLUSIVE` |
| Mac MoltenVK 555X | `direct` vs `plugin` (dylib) | 28 | `97.750 → 98.467` (+0.45%, p=0.127) | `54.722 → 72.243` (+31.0%, p=0.000) | `0.080` | **`15.246`** | `1.112` | `54.722 → 56.223` | `48.8→50.9` | **`FAIL`** (`load_ms`) |

> 注：表中 `p50_ms`、`load_ms`、`discover`、`integrity`、`dlopen`、`model_open` 均为多轮样本中位数（P50，单位 ms），`相对变化` 与 `p` 为 `bench_ab.py` 基于均值配对/Welch 检验输出。

### 结论与默认路径策略

1. **禁止放行外部动态库替换默认路径**：在同提交 `--release` 下，外部动态库虽已将 Windows RTX 4060 稳态差值从 `+9.13%` 降至 `+0.55%`（`p=0.719`）、CPU10 从 `+4.01%` 降至 `+0.95%`，但 CPU10 稳态仍存在约 `+0.32 ms/帧` 的跨 C ABI JSON 编组可复现退化（`p=0.019`），且双端冷加载 `load_ms` 均稳定慢 `+12.8 ~ +21.8 ms`（`p < 0.0001`）、RSS 增加 `+0.7 ~ +2.4 MB`。因此继续严格**保留 `direct` / 内置直达路径为默认**，外部动态库仅用于显式指定外部业务插件的按需扩展。
2. **加载开销主因定位（严禁跳过校验）**：四阶段分解明确证实，**完整 SHA-256 完整性校验（`integrity_ms`）占外部动态库加载增量的 78%～96%**（Windows 3.69 MiB DLL 约 `11.8 ~ 12.0 ms`，~318 MB/s；macOS 3.44 MiB dylib 约 `15.2 ~ 19.9 ms`，~185 MB/s），远大于查找（`0.08 ~ 0.20 ms`）与系统 `dlopen`/`LoadLibraryW`（`0.39 ~ 1.28 ms`）；而早期 debug 构建之所以出现 `1353.7 ms` 级加载耗时，正是未剥离调试符号的巨大 `.dylib` 叠加 `-O0` 标量 SHA-256 所致。

## 增量优化与全指标严格门禁复测（`20261221-task-4path-v2`）

针对上节实测退化与可比性门禁缺口，在保留 `direct` 默认路径与完整 SHA-256 校验的前提下完成以下优化，并将 `p50_ms`、`p95_ms`、`fps`、`load_ms`、`first_frame_ms`、`peak_rss_mb`（及 GPU `peak_vram_mb`）**全部纳入严格门禁**（仅四阶段加载子项保留 `INFO`）：

1. **`bench_ab.py` 可比性防误判与漂移门禁**：新增跨侧及逐轮元数据一致性核验（覆盖模型/量化、设备、精度、线程、预热、轮数与负载），并在 [test_bench_ab.py](../tools/test_bench_ab.py) 补齐负例（含复现归档 `tiny-qwen3` `F32` vs `INT8` 在 `p8/16, g1/8` 同 `tokens_hash` 跨模型误判、全维度失配、后续轮漂移与不对称缺失，全部 28 项单测通过）。
2. **加载与每帧转换优化**：
   - `nncoss-core::sha256`：新增 x86-64 运行期分派硬件 SHA-NI 核 + 8 轮展开滑动调度标量核，并将 `sha256_file` 缓冲由 `1 MiB` 堆 `Vec` 改为 `64 KiB` 栈数组（零堆分配）；
   - `nncoss-nn` / `nncoss-vision` / `nncoss-plugin`：将 `tokenizers` 设为可选默认 feature（视觉与插件关闭），外部插件按路径加载跳过宿主侧重复 `Source::open`，`NativePluginTask::info` 改为 `OnceLock` 惰性查询；
   - `Task::run_bytes` 零中间 JSON DOM 通道：`VisionTask`、`adapt_run_task`、`NativePluginTask` 与 `bench task` 直接收发 UTF-8 JSON 字节并流式写出 `FrameInspection`，消除每帧 `serde_json::Value` 树构造、重复编组与图像克隆。
3. **macOS 同提交 `--release` 全指标严格门禁实测**（归档：[bench/results/macos-x86_64/20261221-task-4path-v2](../bench/results/macos-x86_64/20261221-task-4path-v2)，`objects = 29`，全量 Exact 哈希 `8796b85341384cae` 跨路径与 `check_bench_task.py` `objects = 160` 哈希 `56571233fa38a79b` 100% 一致，可比性全部通过）：

| 设备与对比（A=`direct` vs B） | 轮数 | `p50_ms` (A→B, Δ, p) | `p95_ms` (A→B, Δ, p) | `first_frame_ms` (A→B, Δ, p) | `load_ms` (A→B, Δ, p) | `model_open_ms` (A→B) | `integrity` / `dlopen` | `peak_rss_mb` (A→B, Δ, p) | 总判定 |
|---|---:|---|---|---|---|---|---:|---|---|
| Mac CPU6 `vs registry` | 28 | `88.04→87.72` (-0.73%, p=0.765) | `100.6→106.8` (+2.63%, p=0.750) | `95.87→92.72` (-2.66%, p=0.647) | `13.63→13.58` (-1.54%, p=0.233) | `13.63→13.54` | `0` / `0` | `61.65→61.75` (+0.16%, p=0.076) | `INCONCLUSIVE` |
| Mac CPU6 `vs static` | 28 | `89.60→91.94` (+3.94%, p=0.052; fps -3.16%, p=0.049) | `96.53→118.4` (+7.73%, p=0.293) | `92.94→93.72` (+0.71%, p=0.891) | `13.73→13.80` (+0.40%, p=0.891) | `13.73→13.75` | `0` / `0` | `61.61→61.76` (+0.28%, p=0.006) | **`FAIL`** (`fps`/`rss`) |
| Mac CPU6 `vs plugin` | 28 | `89.11→88.96` (+0.92%, p=0.539) | `108.5→95.30` (-7.48%, p=0.343) | `92.94→91.74` (+4.10%, p=0.598) | `13.59→34.46` (+155.1%, p=0.000) | `13.59→13.45` | `19.62` / `1.25` | `61.67→62.07` (+0.65%, p=0.000) | **`FAIL`** (`load`/`rss`) |
| Mac 555X `vs registry` | 28 | `98.98→99.28` (+0.18%, p=0.623) | `102.9→101.8` (+1.26%, p=0.812) | `146.6→144.0` (-3.57%, p=0.307) | `64.18→63.28` (-2.15%, p=0.770) | `64.18→63.23` | `0` / `0` | `49.04→48.98` (-0.21%, p=0.222) | `INCONCLUSIVE` |
| Mac 555X `vs static` | 28 | `99.44→99.32` (-0.43%, p=0.068) | `102.3→102.7` (+1.49%, p=0.585) | `145.0→144.6` (-2.56%, p=0.530) | `63.24→63.29` (-0.59%, p=0.731) | `63.24→63.23` | `0` / `0` | `48.91→49.03` (+0.22%, p=0.127) | `INCONCLUSIVE` |
| Mac 555X `vs plugin` | 28 | `98.90→99.27` (-0.15%, p=0.621) | `102.1→101.8` (-2.70%, p=0.518) | `147.9→148.2` (-0.40%, p=0.868) | `65.78→87.58` (+27.2%, p=0.000) | `65.78→65.97` | `20.03` / `1.30` | `49.01→49.32` (+0.44%, p=0.001) | **`FAIL`** (`load`/`rss`) |

4. **已解决项与未解决项（诚实记录）**：
   - **已显著改善**：外部插件 `model_open_ms` 双重打开退化彻底消除（Mac CPU6 `+3.25% (p=0.002) → +0.11% (p=0.922)`）；`peak_rss_mb` 增量缩小 **6×～10×**（`registry` 由 `+1.05/+0.65 MB (p=0.000)` 降至 `+0.10/-0.07 MB`，无显著退化；`plugin` 由 `+2.40/+2.05 MB` 降至 `+0.40/+0.31 MB`）；MoltenVK 555X `plugin` 稳态 `p95_ms` 退化消除（`+1.03% (p=0.008) → -2.70% (p=0.518)`）。
   - **未解决与待验证项**：
     - **Windows 真机复测待执行（设备离线）**：本轮复测窗口内 `MSI2024`（`192.168.31.60`）处于离线不可达状态（`rustflows ctl devices --sync` 显示离线且 ICMP 100% 丢包），因此 Windows 实机硬件 SHA-NI 对拍与 RTX 4060 / CPU10 全指标门禁（含 `peak_vram_mb`）**尚未实测**（同步包 `tmp/win_sync_opt_v2.tar.gz` 与脚本 `tmp/win_task4_v2_opt.py` 已就绪待机上线后立即运行）；
     - **无 SHA-NI 平台的动态库完整性校验开销**：macOS i7-8850H（Coffee Lake，无 SHA-NI）对 `3.52 MiB` 动态库标量 SHA-256 仍需 `19.6 ~ 20.0 ms`（同机 OpenSSL AVX2+RORX 基线为 `9.52 ms`），且映射独立 cdylib 仍有 `+0.31 ~ +0.40 MB` RSS 增幅（`p ≤ 0.0018`），故继续禁止外部动态库替换默认 `direct` 路径；
     - **Mac CPU6 噪声与 `static` 边际 RSS**：Mac CPU6 6 核热抖动导致 `p95_ms` 95% CI 达 ±15–17%，`static` 路径仍有 `+0.16 MB` RSS（`p=0.006`）与 `fps -3.16%`（`p_paired=0.049`/`p_welch=0.154`）。

### 进程内零序列化绑定修复与 60 对扩测复测（`20261221-task-4path-v3`）

针对 `v2` 中 `static` CPU6 的 28 对退化（`fps 10.943→10.597`, `-3.157%`, 奇偶轮 `-4.22% / -2.09%`; `peak_rss_mb 61.588→61.762 MB`, `+178 KiB`, `p=0.0027`, 两项 `FAIL`）及 `registry` 6 项 `INCONCLUSIVE(NOISY)`，定位到进程内 `static`/`registry` 仍每帧经 `run_bytes` 做 ~18.5 KiB JSON 写出与 `FrameInspection` 重构分配。我们在 `Task` 新增通用进程内 `as_any()` 钩子（外部动态库 `NativePluginTask` 始终返回 `None`，严格不跨 C ABI 暴露 Rust 类型）与 `VisionTask::run_view`，在加载期一次绑定零序列化直达入口，并同步为 [bench_ab.py](../tools/bench_ab.py) 补齐必测门禁校验与 `[诊断]` 阶段耗时区分（[test_bench_ab.py](../tools/test_bench_ab.py) 30/30 全部通过）。

在**单任务无并发**条件下同提交 `--release` 重建并扩测复测（保留 `v2` 原始样本不动，新样本归档于 [bench/results/macos-x86_64/20261221-task-4path-v3](../bench/results/macos-x86_64/20261221-task-4path-v3)，`check_bench_task.py` 12/12 通过 `objects=160` 哈希 `56571233fa38a79b`，全部 6 组 A/B `required_metrics_ok=true`、`comparability_match=true`、`objects=29` 哈希 `8796b85341384cae` 100% 一致）：

| 设备与对比（A=`direct` vs B） | 轮数 | `p50_ms` (A→B, Δ, ±CI, p) | `fps` (A→B, 全部/偶/奇) | `p95_ms` (A→B P50 / Mean, Δ, p) | `first_frame_ms` (Δ, p) | `load_ms` (A→B, Δ, p) | `peak_rss_mb` (A→B, Δ KiB, p) | 判定 |
|---|---:|---|---|---|---|---|---|---|
| Mac CPU6 `vs static` | 60 | `78.60→78.15` (-0.57% ±0.69%, p=0.102) | `12.732→12.799` (+0.52% / +0.55% / +0.50%) | `81.00→80.38` / `87.54→85.70` (-2.11%, p=0.427) | +0.24%, p=0.934 | `12.23→12.20` (-0.25%, p=0.550) | `61.545→61.574` (+30.1 KiB, p=0.553) | `INCONCLUSIVE`（0 FAIL） |
| Mac 555X `vs static` | 60 | `107.48→107.50` (+0.02% ±0.07%, p=0.618) | `9.304→9.302` (-0.02% / +0.04% / -0.08%) | `107.95→107.88` / `108.03→108.36` (+0.31%, p=0.341) | -0.35%, p=0.204 | `59.96→60.10` (-1.57%, p=0.334) | `48.854→48.840` (-15.0 KiB, p=0.743) | `INCONCLUSIVE`（0 FAIL） |
| Mac CPU6 `vs registry` | 60 | `80.29→80.33` (+0.05% ±0.70%, p=0.885) | `12.462→12.460` (-0.02% / +0.01% / -0.05%) | `83.69→83.48` / `87.13→94.78` (+8.78%, p=0.010) | +1.89%, p=0.339 | `12.61→12.61` (+7.59%, p=0.203) | `61.497→61.558` (+62.5 KiB, p=0.272) | **`FAIL`**（CPU6 `p95_ms` 尾部尖峰） |
| Mac 555X `vs registry` | 60 | `107.19→107.25` (+0.06% ±0.06%, p=0.070) | `9.330→9.324` (-0.06% / -0.08% / -0.04%) | `107.61→107.68` / `108.79→108.19` (-0.54%, p=0.471) | -0.31%, p=0.251 | `60.08→60.13` (+0.34%, p=0.200) | `48.810→48.844` (+34.0 KiB, p=0.511) | `INCONCLUSIVE`（0 FAIL） |
| Mac CPU6 `vs plugin` | 28 | `83.86→83.93` (+0.08% ±2.92%, p=0.958) | `11.945→11.966` (+0.17% / -1.05% / +1.41%) | `88.57→86.01` / `96.40→96.68` (+0.29%, p=0.972) | +1.77%, p=0.626 | `12.90→33.18` (+165.7%, p=0.000; SHA-256 `18.95`) | `61.570→61.949` (+388.6 KiB, p=0.000) | **`FAIL`**（`load`/`rss`） |
| Mac 555X `vs plugin` | 28 | `97.93→97.85` (-0.08% ±0.44%, p=0.693) | `10.212→10.221` (+0.08% / +0.27% / -0.11%) | `101.30→100.85` / `101.04→101.01` (-0.03%, p=0.939) | +0.96%, p=0.461 | `58.26→71.12` (+19.3%, p=0.000; SHA-256 `14.98`) | `48.835→49.071` (+241.9 KiB, p=0.006) | **`FAIL`**（`load`/`rss`） |

- **复测结论**：
  1. `static` 两项原 `FAIL`（`fps` 与 `peak_rss_mb`）在 60 对扩测中**彻底消除**（CPU6 `fps +0.524%`，偶/奇轮 `+0.553% / +0.495%`；RSS `+30.1 KiB`, `p=0.553`；555X `p50 +0.018% ±0.072%`, RSS `-15.0 KiB`, `p=0.743`），12 项门禁零失败；
  2. `registry` 扩测至 60 对后，555X `p50_ms` 95% CI 收窄 11× 至 `±0.064%`、CPU6 `p50_ms` 收窄 7× 至 `±0.698%`（均值 `+0.051%`, `p=0.885`），但 CPU6 `p95_ms` 因 5 次 OS 调度单帧尖峰（`130–158 ms`，尽管中位 P95 更低 `83.69→83.48 ms`）均值偏高触发 `FAIL(REGRESSION)`，如实保留未剔除；
  3. 外部动态库 `plugin` 稳态 `p50`/`p95`/`fps`/`first_frame` 与 `model_open_ms` 均无统计显著退化，但冷加载（完整 SHA-256 `15.0–19.0 ms`）与 RSS（`+242–389 KiB`）仍 `FAIL`，继续保留 `direct` 为默认路径；Windows `MSI2024` 仍离线，待上线后执行 `tmp/win_sync_opt_v3.tar.gz` + `tmp/win_task4_v3_opt.py` 补测。
