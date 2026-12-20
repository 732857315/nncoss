# 插件架构与零退化规范（nncoss-plugin）

`nncoss` 采用**内置静态零开销快路径 + 外部受信任插件按需加载**的统一插件架构，在复用 `nncoss-nn`（`Task`、`CustomOp`、`OpSpec`、`ExtensionRegistry`）与 `nncoss-runtime::open` 的前提下，将业务规则与扩展算子从通用内核解耦，同时保证主程序无需重新编译即可动态加载外部插件，并且支持 `--no-default-features` 静态精简构建。

## 分层边界与零退化铁律

1. **核心内核（不可替代的高性能基座）**：张量、内存池、线程池调度、基础数学、SIMD/GEMM/量化核、Vulkan SPIR-V 编译器与 0-ULP 算子内核留在 `nncoss-core` / `nncoss-gpu*` / `nncoss-nn` 中，不强迫核心计算经过通用插件分派。
2. **零锁直线内置快路径**：`nncoss-runtime::open` 先直线匹配内置 `MODELS` 表；命中内置模型（`llm` / `asr` / `tts` / `vision` / `diffusion`）时**零锁、零目录扫描、零动态库加载、零 WASM 初始化**，返回原有的原生直达 `Task` 实现。
3. **加载期一次性绑定**：清单校验、ABI 版本核对、SemVer 依赖检查、冲突拒绝与 SHA-256 信任校验均在 `install` / `enable` / `open` 阶段完成；热推理循环保留原有融合算子、缓冲区复用与异步 GPU 提交，无逐算子 JSON 序列化、锁或 GPU 回读。
4. **严格零退化验收门禁**：任何插件路径须通过 [bench_ab.py](../tools/bench_ab.py) 正反交替 A/B 验收（≥10 轮，95% CI ≤ 1%，噪声超限自动扩测至 60 轮，绝不将测不准算通过）；出现可复现退化时阻止该路径替换默认实现。详见 [长期性能目标](performance-goals.md)。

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
# 隔离比较直接调用、内置注册表与外部插件路径（同提交、同内核、同硬件）
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path direct --json
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path registry --json
target/release/nncoss bench task --model <v10.nncoss> --image <sample.jpg> --device gpu --path plugin --kind vision-plugin-bench --json

# 自动正反交替 >=10 轮（95% CI > 1% 自动扩测至 60 轮），任何统计显著退化或哈希不一致立即失败
python3 tools/bench_ab.py --config <ab_cfg.json> --out <ab_report.json> --md <ab_report.md>
```
