# 实时视觉质检与多目标追踪（nncoss-vision）

`nncoss-vision` 是基于 `nncoss-nn` 通用层的实时视觉质检、多目标持久追踪与原生训练引擎。全部神经网络前向仅调用 `nncoss-nn` 的通用算子（`Conv2d`、`Upsample2d`、`GlobalAvgPool2d`、`roi_align2d_array`、`VitBackbone`、`MsDeformAttn`、`Linear` 等），一份代码即可在 CPU、Vulkan GPU 与 `wasm32-unknown-unknown` 上运行；在默认 `Exact` 模式下，CPU 与 Vulkan GPU 逐输出字段保持 0-ULP 原始 IEEE-754 位级一致。

> **架构边界**：`nncoss-vision` 负责通用视觉检测／分类／追踪／标定与纯 Rust 训练引擎；后续业务规则（如板栗质检预设、细类映射与缺陷策略）将在插件化重构中进一步解耦为独立业务插件（见 [长期性能目标](performance-goals.md) 与主仓库计划）。

## 模型架构与能力

1. **一阶段检测**：
   - `cnn-fpn`：多尺度无锚框 Conv+BN（导出自动折叠）特征金字塔检测器，兼顾超低延迟（RTX 4060 Exact `v10-cnn448` 达 104.5 FPS）。
   - `rf-detr`：基于预训练 DINOv2 主干 + 多尺度可变形注意力（`MsDeformAttn`）的端到端无 NMS 检测器。
2. **二阶段高分裁剪精分类**：
   - `cnn`：轻量双池化高分裁剪分类器（多任务好／坏、好果细类、坏果多标签缺陷与 Re-ID 嵌入）。
   - `dinov2`：共享 DINOv2 补丁主干 + 补丁多示例学习（MIL），支持训练期通过 `--unfreeze-dino <层数>` 解冻末段 Transformer 块微调。
3. **双轨 JEPA 世界模型融合（`--jepa`）**：
   - **空间 Patch-JEPA**：基于高分补丁特征的隐空间异常残差辅助判别微细表皮缺陷；
   - **时序 OT-JEPA**：面向视频连续帧的运动轨迹与隐状态预测，增强滚转遮挡下的目标关联稳定性。
4. **不可逆单调缺陷锁存与跨图 Re-ID**：
   - 底层锁存状态机复用经形式化规范同步的 `nncoss-core::verified::step_latch` / `merge_archived_latch`（对应 `verified/nncoss-spec-latch/src/lib.rt`）：目标一旦满足缺陷锁存条件进入 `BadLocked`，后续翻面即使露出好面也永不回退为好果。
   - 支持 `--archive <文件>` 持久化跨会话档案与 `--reid-each-image` 跨图重识别，以及参照物物理标定（`--mm-per-px` 或 `--ref-mm`/`--ref-px`）、轮廓椭圆拟合与体积／理论重量估算。
5. **纯 Rust 原生训练与产线自训练**：
   - 全部训练（检测、二阶段裁剪、DINOv2 末层微调、双轨 JEPA 与无标注半监督自训练）均由 `nncoss-vision` 自身纯 Rust 实现，不依赖外部训练框架；训练结束自动折叠 Conv+BN 并直接导出原生 `.nncoss` 包。
   - 产线运行期支持 `--self-train` 无感采集高置信／滚转轨迹、影子验证门控与原子热切换。

## 常用命令

```bash
# 单图质检、物理标定与标注导出（默认 CPU Exact；加 --gpu 启用 Vulkan 0-ULP GPU）
target/release/nncoss vision --model model/chestnut-vision/v10-cnn448.nncoss \
  --image sample.jpg --mm-per-px 0.15 --save-vis tmp/vis --json

# 多图跨会话 Re-ID 与不可逆锁存档案
target/release/nncoss vision --model model/chestnut-vision/v10-dinocrop-jepa.nncoss \
  --dir tmp/frames --reid-each-image --archive tmp/archive.json

# 纯 Rust 训练（支持 --arch cnn-fpn|rf-detr、--crop-arch cnn|dinov2、--unfreeze-dino N、--jepa、--gpu）
target/release/nncoss vision train --arch cnn-fpn --crop-arch dinov2 \
  --dinov2 model/dinov2-small --unfreeze-dino 2 --jepa --gpu \
  --yolo-dir <YOLO标注目录> --dataset <单果目录> --out tmp/model.nncoss

# 端到端闭环验收与整目录真实照片 CPU↔GPU 0-ULP 原始位级对拍
target/release/nncoss vision verify --model model/chestnut-vision/v10-dinocrop-jepa.nncoss --gpu
target/release/nncoss vision verify --model model/chestnut-vision/v10-dinocrop-jepa.nncoss \
  --gpu --parity-dir <照片目录> --expect-min 1

# 可复现性能基准（单列首帧、预热后 P50/P95、FPS 与峰值 RSS）
target/release/nncoss vision bench --model model/chestnut-vision/v10-cnn448.nncoss \
  --image sample.jpg --device gpu --warmup 3 --rounds 15 --json
```

## 数值对拍与性能基线

- **0-ULP 原始位级验证**：`nncoss vision verify --gpu --parity-dir` 直接使用 `f32::to_bits()` 逐目标、逐字段核对检测框、置信度、好坏概率、全部细类／缺陷分、Re-ID 向量与 JEPA 残差，并对缺项、多项与非有限值做失败断言（含内置负例单测）。在 Windows `RTX 4060` 93 张真实整图实拍集上，`v10-cnn448`、`v10-dinocrop-jepa` 与 `v9-rfdetr-jepa` 共 923,152 个原始 `f32` 字段全部实现 **0 bit diff、0 FTZ**。
- **详细基准与跨平台优化数据**：见 [基准](benchmarks.md) 与 [GPU 实测表](gpu.md)。
