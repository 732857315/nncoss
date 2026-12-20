//! 通用配置驱动的视觉 Transformer 主干（ViT / DINOv2 / DINOv2-with-Registers / RF-DETR 窗口 DINOv2）。
//!
//! 全部重算子（补丁卷积、LayerNorm、多头/分块注意力、MLP、LayerScale 残差）均复用
//! `nncoss-nn` 通用层，在 CPU AVX2、Vulkan GPU 与 WASM（`+simd128`）上严格 0-ULP 逐位一致。
//! 支持：
//! - 直接加载 Hugging Face `facebook/dinov2-with-registers-small` 等标准权重目录或 `.nncoss` 子前缀；
//! - 任意可被 `patch_size` 整除的输入分辨率（Keys `a = -0.75` 双三次二维位置编码插值）；
//! - 寄存器 token（`[CLS, reg_0..R-1, patch_0..N-1]`）与多阶段特征提取（`out_indices`）；
//! - RF-DETR 风格窗口/全局交替自注意力（`window_block_indexes` + `num_windows`）；
//! - 同尺寸多图单次批处理（`forward_batch` 借 `Mask::Blocks` 在 GPU 上一次性并发计算，无跨图泄漏）。

use super::activation::Activation;
use super::attention::Mask;
use super::block::{Block, BlockConfig, BlockNames};
use super::conv::Conv2d;
use super::norm::{LayerNorm, NormKind};
use crate::device::{Array, Device};
use crate::weights::Scope;

/// 标准 ImageNet 通道均值与方差（DINOv2 / RF-DETR 预处理标准）。
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// 将 `[0, 1]` 范围的 `[H][W][3]` RGB 图像做 ImageNet 标准化（大图像并行 + 0-ULP 逐位一致）。
pub fn normalize_imagenet_hwc(rgb_01: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rgb_01.len()];
    let inv_std = [
        1.0 / IMAGENET_STD[0],
        1.0 / IMAGENET_STD[1],
        1.0 / IMAGENET_STD[2],
    ];
    let mean = IMAGENET_MEAN;
    // 每块 3072 元素（1024 像素，3 的整数倍）：小裁剪图自动串行，整帧图自动多核并行。
    const BLOCK: usize = 3072;
    nncoss_core::pool::parallel_chunks_mut(&mut out, BLOCK, BLOCK * 2, &|idx, dst| {
        let start = idx * BLOCK;
        let src = &rgb_01[start..start + dst.len()];
        for (d, s) in dst.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
            d[0] = (s[0] - mean[0]) * inv_std[0];
            d[1] = (s[1] - mean[1]) * inv_std[1];
            d[2] = (s[2] - mean[2]) * inv_std[2];
        }
    });
    out
}

/// 通用 ViT / DINOv2 主干超参数配置（兼容 Hugging Face `config.json` 与 `.nncoss` 视觉配置）。
#[derive(Debug, Clone, PartialEq)]
pub struct VitConfig {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub patch_size: usize,
    /// 预训练位置编码对应的正方形边长（如 DINOv2-S 为 518，对应 37×37 网格）。
    pub image_size: usize,
    pub num_register_tokens: usize,
    pub layer_norm_eps: f32,
    /// 启用窗口局部注意力的 0-based 层索引（如 RF-DETR 为非全局层；为空表示全层全局注意力）。
    pub window_block_indexes: Vec<usize>,
    /// 空间窗口划分格数（`> 1` 且 `gh % num_windows == 0 && gw % num_windows == 0` 时生效）。
    pub num_windows: usize,
    /// 需要导出的 1-based 中间层索引（如 `[3, 6, 9, 12]`；为空时仅导出最后一层）。
    pub out_indices: Vec<usize>,
}

impl VitConfig {
    /// `facebook/dinov2-with-registers-small` 标准预设。
    pub fn dinov2_registers_small() -> Self {
        Self {
            hidden_size: 384,
            num_attention_heads: 6,
            num_hidden_layers: 12,
            patch_size: 14,
            image_size: 518,
            num_register_tokens: 4,
            layer_norm_eps: 1e-6,
            window_block_indexes: Vec::new(),
            num_windows: 1,
            out_indices: vec![3, 6, 9, 12],
        }
    }

    /// 解析 Hugging Face DINOv2 / DINOv2-with-Registers `config.json`。
    pub fn from_hf_json(json: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| format!("解析 ViT / DINOv2 config.json 失败：{e}"))?;
        let req_usize = |key: &str| -> Result<usize, String> {
            v.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| format!("ViT config.json 缺少整数字段 {key}"))
        };
        let opt_usize_vec = |key: &str| -> Vec<usize> {
            v.get(key)
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|item| item.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default()
        };
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let mut out_indices = opt_usize_vec("out_indices");
        if out_indices.is_empty() {
            out_indices = vec![num_hidden_layers];
        }
        let cfg = Self {
            hidden_size: req_usize("hidden_size")?,
            num_attention_heads: req_usize("num_attention_heads")?,
            num_hidden_layers,
            patch_size: req_usize("patch_size")?,
            image_size: req_usize("image_size")?,
            num_register_tokens: v
                .get("num_register_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize,
            layer_norm_eps: v
                .get("layer_norm_eps")
                .and_then(|x| x.as_f64())
                .unwrap_or(1e-6) as f32,
            window_block_indexes: opt_usize_vec("window_block_indexes"),
            num_windows: v.get("num_windows").and_then(|x| x.as_u64()).unwrap_or(1) as usize,
            out_indices,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err("VitConfig：hidden_size 必须能被 num_attention_heads 整除且大于 0".into());
        }
        if self.num_hidden_layers == 0 || self.patch_size == 0 || self.image_size < self.patch_size
        {
            return Err("VitConfig：层数、patch_size 或 image_size 无效".into());
        }
        if !self.image_size.is_multiple_of(self.patch_size) {
            return Err(format!(
                "VitConfig：image_size={} 必须能被 patch_size={} 整除",
                self.image_size, self.patch_size
            ));
        }
        for &idx in &self.out_indices {
            if idx == 0 || idx > self.num_hidden_layers {
                return Err(format!(
                    "VitConfig：out_indices 包含越界层 {idx}（有效范围 1..={}）",
                    self.num_hidden_layers
                ));
            }
        }
        Ok(())
    }

    /// 实际导出的 1-based 层索引列表（若为空则默认 `[num_hidden_layers]`）。
    pub fn resolved_out_indices(&self) -> Vec<usize> {
        if self.out_indices.is_empty() {
            vec![self.num_hidden_layers]
        } else {
            self.out_indices.clone()
        }
    }
}

/// 单张图像经 [`VitBackbone`] 前向后的输出特征。
#[derive(Debug, Clone)]
pub struct VitFeatures {
    /// 最终归一化后的 CLS 全局向量 `[hidden_size]`。
    pub cls: Vec<f32>,
    /// 最终归一化后的空间补丁特征 `[gh * gw * hidden_size]`。
    pub patches: Vec<f32>,
    /// 空间补丁网格尺寸 `(gh, gw)`。
    pub grid: (usize, usize),
    /// 按 `config.resolved_out_indices()` 顺序导出的多阶段空间特征，每项 `[gh * gw * hidden_size]`。
    pub stages: Vec<Vec<f32>>,
}

/// 通用 ViT / DINOv2 主干网络（CPU / Vulkan GPU / WASM 0-ULP 统一前向）。
#[derive(Debug, Clone)]
pub struct VitBackbone {
    config: VitConfig,
    cls_token: Vec<f32>,
    register_tokens: Vec<f32>,
    pos_embed: Vec<f32>,
    orig_grid: (usize, usize),
    patch_proj: Conv2d,
    blocks: Vec<Block>,
    final_norm: LayerNorm,
}

impl VitBackbone {
    /// 从 `scope` 加载 DINOv2 / DINOv2-with-Registers 权重（兼容原生 HF 根前缀或 `.nncoss` 内 `dino` 子前缀）。
    pub fn load(scope: &Scope, config: &VitConfig) -> Result<Self, String> {
        config.validate()?;
        let hidden = config.hidden_size;
        let ps = config.patch_size;

        let cls_t = scope.load("embeddings.cls_token")?;
        if cls_t.data.len() != hidden {
            return Err(format!(
                "embeddings.cls_token 长度 {} != hidden_size {}",
                cls_t.data.len(),
                hidden
            ));
        }

        let register_tokens = if config.num_register_tokens > 0 {
            let reg_t = scope.load("embeddings.register_tokens")?;
            let expected = config.num_register_tokens * hidden;
            if reg_t.data.len() != expected {
                return Err(format!(
                    "embeddings.register_tokens 长度 {} != {}",
                    reg_t.data.len(),
                    expected
                ));
            }
            reg_t.data
        } else {
            Vec::new()
        };

        let pos_t = scope.load("embeddings.position_embeddings")?;
        let orig_side = config.image_size / ps;
        let expected_pos = (1 + orig_side * orig_side) * hidden;
        if pos_t.data.len() != expected_pos {
            return Err(format!(
                "embeddings.position_embeddings 长度 {} != {}（1 + {}² 位置 × {}）",
                pos_t.data.len(),
                expected_pos,
                orig_side,
                hidden
            ));
        }

        let patch_proj = Conv2d::load(scope, "embeddings.patch_embeddings.projection")?
            .stride((ps, ps))
            .padding((0, 0));
        if patch_proj.outputs() != hidden {
            return Err(format!(
                "patch_embeddings 输出通道 {} != hidden_size {}",
                patch_proj.outputs(),
                hidden
            ));
        }

        let block_names = BlockNames::dinov2();
        let block_cfg = BlockConfig {
            norm: NormKind::Layer,
            norm_eps: config.layer_norm_eps,
            heads: config.num_attention_heads,
            kv_heads: config.num_attention_heads,
            activation: Activation::Gelu,
        };
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let layer_scope = scope.scope(&format!("encoder.layer.{i}"));
            blocks.push(Block::load(&layer_scope, &block_names, &block_cfg)?);
        }

        let final_norm = LayerNorm::load(scope, "layernorm", config.layer_norm_eps)?;

        Ok(Self {
            config: config.clone(),
            cls_token: cls_t.data,
            register_tokens,
            pos_embed: pos_t.data,
            orig_grid: (orig_side, orig_side),
            patch_proj,
            blocks,
            final_norm,
        })
    }

    pub fn config(&self) -> &VitConfig {
        &self.config
    }

    /// 批量构造多张同尺寸图像的初始 token 序列 `[B, 1 + R + gh*gw, C]`（复用单次二维位置编码插值与单次打包 `patch_proj`）。
    ///
    /// 因为 `patch_proj` 的卷积核与步长均为 `patch_size` 且零填充，将 `B` 张 `[H][W][3]` 沿高度纵向拼接为
    /// `[B*H][W][3]` 只需一次 GPU 卷积与一次读回，数学上与逐图卷积严格 0-ULP 逐位一致。
    fn embed_tokens_batch(
        &self,
        device: &Device,
        images_hwc: &[&[f32]],
        height: usize,
        width: usize,
        pos: &[f32],
    ) -> Result<(Vec<f32>, usize, usize), String> {
        let ps = self.config.patch_size;
        if height == 0 || width == 0 || !height.is_multiple_of(ps) || !width.is_multiple_of(ps) {
            return Err(format!(
                "ViT 输入尺寸 {height}×{width} 必须大于 0 且能被 patch_size={ps} 整除"
            ));
        }
        let img_len = height * width * 3;
        for &img_hwc in images_hwc {
            if img_hwc.len() != img_len {
                return Err(format!(
                    "ViT 输入长度 {} != {height}×{width}×3",
                    img_hwc.len()
                ));
            }
        }
        let b = images_hwc.len();
        let hidden = self.config.hidden_size;
        let stacked = if b == 1 {
            images_hwc[0].to_vec()
        } else {
            let mut buf = Vec::with_capacity(b * img_len);
            for &img_hwc in images_hwc {
                buf.extend_from_slice(img_hwc);
            }
            buf
        };
        let x_arr = device.array(stacked)?;
        let (patch_arr, total_gh, gw) = self.patch_proj.run(&x_arr, b * height, width)?;
        let patches = patch_arr.into_vec()?;
        let gh = total_gh / b;
        let n_patches = gh * gw;

        let n_reg = self.config.num_register_tokens;
        let seq_len = 1 + n_reg + n_patches;
        let mut cls_plus_pos = Vec::with_capacity(hidden);
        for (&cls_v, &pos_v) in self.cls_token.iter().zip(&pos[..hidden]) {
            cls_plus_pos.push(cls_v + pos_v);
        }

        let mut packed = Vec::with_capacity(b * seq_len * hidden);
        for bi in 0..b {
            // 1) CLS + cls_pos
            packed.extend_from_slice(&cls_plus_pos);
            // 2) Register tokens（不叠加位置编码，与 HF Dinov2WithRegistersEmbeddings 逐位一致）
            if n_reg > 0 {
                packed.extend_from_slice(&self.register_tokens);
            }
            // 3) Patch tokens + 插值后二维位置编码
            let img_patch_base = bi * n_patches * hidden;
            for i in 0..n_patches {
                let p_off = img_patch_base + i * hidden;
                let pos_off = (1 + i) * hidden;
                let p_row = &patches[p_off..p_off + hidden];
                let pos_row = &pos[pos_off..pos_off + hidden];
                for c in 0..hidden {
                    packed.push(p_row[c] + pos_row[c]);
                }
            }
        }
        Ok((packed, gh, gw))
    }

    /// 对单张 ImageNet 归一化后的 `[H][W][3]` 图像执行前向，返回 CLS、补丁与多阶段特征。
    pub fn forward(
        &self,
        device: &Device,
        img_hwc: &[f32],
        height: usize,
        width: usize,
    ) -> Result<VitFeatures, String> {
        let mut out = self.forward_batch(device, &[img_hwc], height, width)?;
        Ok(out.remove(0))
    }

    /// 对一批同尺寸 ImageNet 归一化图像执行前向，返回 CLS、末层补丁以及全部 `out_indices` 多阶段特征。
    ///
    /// 当无窗口切分时，通过 `Mask::Blocks(vec![T; B])` 将多图打包进单次 Vulkan GPU 分发，
    /// 在严格保持单图 0-ULP 逐位一致的前提下大幅提升密集多果 Stage-2 吞吐。
    pub fn forward_batch(
        &self,
        device: &Device,
        images_hwc: &[&[f32]],
        height: usize,
        width: usize,
    ) -> Result<Vec<VitFeatures>, String> {
        self.forward_batch_impl(device, images_hwc, height, width, true)
    }

    /// 同 [`forward_batch`](Self::forward_batch)，但仅计算并读回最终层 `cls` 与 `patches`（跳过中间
    /// `out_indices` 阶段归一化与 GPU→CPU 读回），专供 Stage-2 分类与 Patch-JEPA 消除无用管线停顿。
    pub fn forward_batch_final_only(
        &self,
        device: &Device,
        images_hwc: &[&[f32]],
        height: usize,
        width: usize,
    ) -> Result<Vec<VitFeatures>, String> {
        self.forward_batch_impl(device, images_hwc, height, width, false)
    }

    fn forward_batch_impl(
        &self,
        device: &Device,
        images_hwc: &[&[f32]],
        height: usize,
        width: usize,
        capture_stages: bool,
    ) -> Result<Vec<VitFeatures>, String> {
        if images_hwc.is_empty() {
            return Ok(Vec::new());
        }
        let ps = self.config.patch_size;
        if height == 0 || width == 0 || !height.is_multiple_of(ps) || !width.is_multiple_of(ps) {
            return Err(format!(
                "ViT 输入尺寸 {height}×{width} 必须大于 0 且能被 patch_size={ps} 整除"
            ));
        }
        let hidden = self.config.hidden_size;
        let prefix = 1 + self.config.num_register_tokens;
        let out_indices = if capture_stages {
            self.config.resolved_out_indices()
        } else {
            Vec::new()
        };
        let n_layers = self.blocks.len();
        let gh = height / ps;
        let gw = width / ps;
        let n_patches = gh * gw;
        let seq_len = prefix + n_patches;

        // 二维位置编码插值对同尺寸整批仅计算一次。
        let pos = interpolate_pos_embed_2d(
            &self.pos_embed,
            self.orig_grid.0,
            self.orig_grid.1,
            gh,
            gw,
            hidden,
        );

        // 限制单次批大小以控制显存峰值，同时让 20~32 颗密集多果在单次前向中完成（32 × 105 = 3360 ≤ 4096）。
        let max_batch = (4096 / seq_len.max(1)).clamp(1, 32);
        let use_windows = self.config.num_windows > 1
            && !self.config.window_block_indexes.is_empty()
            && gh.is_multiple_of(self.config.num_windows)
            && gw.is_multiple_of(self.config.num_windows);

        let mut results = Vec::with_capacity(images_hwc.len());

        for chunk in images_hwc.chunks(max_batch) {
            let b = chunk.len();
            let (packed, ig, iw) = self.embed_tokens_batch(device, chunk, height, width, &pos)?;
            debug_assert_eq!((ig, iw), (gh, gw));

            let mut state = device.array(packed)?;
            let batch_mask = if b == 1 {
                Mask::Full
            } else {
                Mask::Blocks(vec![seq_len; b])
            };

            let mut stage_arrays: Vec<Array> = Vec::with_capacity(out_indices.len());
            let capture_last_in_final = out_indices.contains(&n_layers);

            for (layer_idx, block) in self.blocks.iter().enumerate() {
                let is_window_layer =
                    use_windows && self.config.window_block_indexes.contains(&layer_idx);
                if is_window_layer {
                    let host = state.into_vec()?;
                    let (win_packed, win_len, n_win) = partition_windows(
                        &host,
                        b,
                        gh,
                        gw,
                        prefix,
                        hidden,
                        self.config.num_windows,
                    );
                    let win_mask = Mask::Blocks(vec![win_len; b * n_win]);
                    let win_arr = device.array(win_packed)?;
                    let win_out = block.run(win_arr, &win_mask, None)?.into_vec()?;
                    let restored = unpartition_windows(
                        &win_out,
                        b,
                        gh,
                        gw,
                        prefix,
                        hidden,
                        self.config.num_windows,
                    );
                    state = device.array(restored)?;
                } else {
                    state = block.run(state, &batch_mask, None)?;
                }

                let stage_num = layer_idx + 1;
                if stage_num < n_layers && out_indices.contains(&stage_num) {
                    // 仅在显存中排队做 final_norm，延迟到末层随 final_arr 合并成单次 GPU 读回。
                    stage_arrays.push(self.final_norm.run(state.clone())?);
                }
            }

            let final_arr = self.final_norm.run(state)?;
            let mut to_read: Vec<&Array> = Vec::with_capacity(stage_arrays.len() + 1);
            for arr in &stage_arrays {
                to_read.push(arr);
            }
            to_read.push(&final_arr);
            let mut fetched = Array::to_vecs(&to_read)?;
            let final_host = fetched.pop().expect("final_arr 必在末尾");

            let mut stage_captures: Vec<Vec<Vec<f32>>> =
                vec![Vec::with_capacity(out_indices.len()); b];
            for normed in &fetched {
                for (bi, cap) in stage_captures.iter_mut().enumerate().take(b) {
                    let base = (bi * seq_len + prefix) * hidden;
                    cap.push(normed[base..base + n_patches * hidden].to_vec());
                }
            }
            if capture_last_in_final {
                for (bi, cap) in stage_captures.iter_mut().enumerate().take(b) {
                    let base = (bi * seq_len + prefix) * hidden;
                    cap.push(final_host[base..base + n_patches * hidden].to_vec());
                }
            }

            for (bi, stages) in stage_captures.into_iter().enumerate() {
                let base = bi * seq_len * hidden;
                let cls = final_host[base..base + hidden].to_vec();
                let patch_base = base + prefix * hidden;
                let patches = final_host[patch_base..patch_base + n_patches * hidden].to_vec();
                results.push(VitFeatures {
                    cls,
                    patches,
                    grid: (gh, gw),
                    stages,
                });
            }
        }

        Ok(results)
    }

    /// 对一批同尺寸 ImageNet 归一化图像仅执行到第 `stop_layer` 个 Transformer 块之前，返回每张图
    /// 的中间 token 序列 `[1 + num_register_tokens + gh*gw, hidden_size]`。
    ///
    /// 供原生 Rust 训练引擎冻结前部 `0..stop_layer` 层并仅对最后 `num_layers - stop_layer` 层与
    /// `final_norm` 执行端到端微调（反向传播 + EMA）使用。
    pub fn forward_batch_up_to(
        &self,
        device: &Device,
        images_hwc: &[&[f32]],
        height: usize,
        width: usize,
        stop_layer: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        if images_hwc.is_empty() {
            return Ok(Vec::new());
        }
        let ps = self.config.patch_size;
        if height == 0 || width == 0 || !height.is_multiple_of(ps) || !width.is_multiple_of(ps) {
            return Err(format!(
                "ViT 输入尺寸 {height}×{width} 必须大于 0 且能被 patch_size={ps} 整除"
            ));
        }
        let stop = stop_layer.min(self.blocks.len());
        let hidden = self.config.hidden_size;
        let prefix = 1 + self.config.num_register_tokens;
        let gh = height / ps;
        let gw = width / ps;
        let seq_len = prefix + gh * gw;
        let pos = interpolate_pos_embed_2d(
            &self.pos_embed,
            self.orig_grid.0,
            self.orig_grid.1,
            gh,
            gw,
            hidden,
        );
        let max_batch = (4096 / seq_len.max(1)).clamp(1, 32);
        let use_windows = self.config.num_windows > 1
            && !self.config.window_block_indexes.is_empty()
            && gh.is_multiple_of(self.config.num_windows)
            && gw.is_multiple_of(self.config.num_windows);

        let mut results = Vec::with_capacity(images_hwc.len());
        for chunk in images_hwc.chunks(max_batch) {
            let b = chunk.len();
            let (packed, ig, iw) = self.embed_tokens_batch(device, chunk, height, width, &pos)?;
            debug_assert_eq!((ig, iw), (gh, gw));
            if stop == 0 {
                for bi in 0..b {
                    let base = bi * seq_len * hidden;
                    results.push(packed[base..base + seq_len * hidden].to_vec());
                }
                continue;
            }
            let mut state = device.array(packed)?;
            let batch_mask = if b == 1 {
                Mask::Full
            } else {
                Mask::Blocks(vec![seq_len; b])
            };
            for (layer_idx, block) in self.blocks.iter().enumerate().take(stop) {
                let is_window_layer =
                    use_windows && self.config.window_block_indexes.contains(&layer_idx);
                if is_window_layer {
                    let host = state.into_vec()?;
                    let (win_packed, win_len, n_win) = partition_windows(
                        &host,
                        b,
                        gh,
                        gw,
                        prefix,
                        hidden,
                        self.config.num_windows,
                    );
                    let win_mask = Mask::Blocks(vec![win_len; b * n_win]);
                    let win_arr = device.array(win_packed)?;
                    let win_out = block.run(win_arr, &win_mask, None)?.into_vec()?;
                    let restored = unpartition_windows(
                        &win_out,
                        b,
                        gh,
                        gw,
                        prefix,
                        hidden,
                        self.config.num_windows,
                    );
                    state = device.array(restored)?;
                } else {
                    state = block.run(state, &batch_mask, None)?;
                }
            }
            let host = state.into_vec()?;
            for bi in 0..b {
                let base = bi * seq_len * hidden;
                results.push(host[base..base + seq_len * hidden].to_vec());
            }
        }
        Ok(results)
    }
}

/// 将 `[B, prefix + gh*gw, C]` 拆分为 `[B * nw * nw, prefix + wh*ww, C]` 窗口序列（供 `Mask::Blocks` 使用）。
fn partition_windows(
    src: &[f32],
    batch: usize,
    gh: usize,
    gw: usize,
    prefix: usize,
    hidden: usize,
    nw: usize,
) -> (Vec<f32>, usize, usize) {
    let wh = gh / nw;
    let ww = gw / nw;
    let n_win = nw * nw;
    let win_len = prefix + wh * ww;
    let seq_len = prefix + gh * gw;
    let mut out = Vec::with_capacity(batch * n_win * win_len * hidden);

    for b in 0..batch {
        let base = b * seq_len * hidden;
        let pref = &src[base..base + prefix * hidden];
        let patch_base = base + prefix * hidden;
        for wy in 0..nw {
            for wx in 0..nw {
                out.extend_from_slice(pref);
                for dy in 0..wh {
                    let y = wy * wh + dy;
                    for dx in 0..ww {
                        let x = wx * ww + dx;
                        let off = patch_base + (y * gw + x) * hidden;
                        out.extend_from_slice(&src[off..off + hidden]);
                    }
                }
            }
        }
    }
    (out, win_len, n_win)
}

/// 将窗口输出还原为 `[B, prefix + gh*gw, C]`（前缀 token 取各窗口均值，补丁精确归位）。
fn unpartition_windows(
    src: &[f32],
    batch: usize,
    gh: usize,
    gw: usize,
    prefix: usize,
    hidden: usize,
    nw: usize,
) -> Vec<f32> {
    let wh = gh / nw;
    let ww = gw / nw;
    let n_win = nw * nw;
    let win_len = prefix + wh * ww;
    let seq_len = prefix + gh * gw;
    let inv_w = 1.0 / (n_win as f32);
    let mut out = vec![0.0f32; batch * seq_len * hidden];

    for b in 0..batch {
        let dst_base = b * seq_len * hidden;
        let dst_patch_base = dst_base + prefix * hidden;
        for wy in 0..nw {
            for wx in 0..nw {
                let w_idx = wy * nw + wx;
                let w_base = (b * n_win + w_idx) * win_len * hidden;
                for i in 0..prefix * hidden {
                    out[dst_base + i] += src[w_base + i] * inv_w;
                }
                let src_patch = w_base + prefix * hidden;
                for dy in 0..wh {
                    let y = wy * wh + dy;
                    for dx in 0..ww {
                        let x = wx * ww + dx;
                        let s_off = src_patch + (dy * ww + dx) * hidden;
                        let d_off = dst_patch_base + (y * gw + x) * hidden;
                        out[d_off..d_off + hidden].copy_from_slice(&src[s_off..s_off + hidden]);
                    }
                }
            }
        }
    }
    out
}

/// Keys 三次卷积核（`a = -0.75`，与 PyTorch `F.interpolate(mode="bicubic")` 一致）。
#[inline]
fn cubic_weight(x: f32) -> f32 {
    const A: f32 = -0.75;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax) + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

/// 对 `[1 + orig_h*orig_w, hidden]` 位置编码做二维双三次插值至 `[1 + dst_h*dst_w, hidden]`。
pub fn interpolate_pos_embed_2d(
    pos_embed: &[f32],
    orig_h: usize,
    orig_w: usize,
    dst_h: usize,
    dst_w: usize,
    hidden: usize,
) -> Vec<f32> {
    if orig_h == dst_h && orig_w == dst_w {
        return pos_embed.to_vec();
    }
    let mut out = vec![0.0f32; (1 + dst_h * dst_w) * hidden];
    out[..hidden].copy_from_slice(&pos_embed[..hidden]);

    let patch_pos = &pos_embed[hidden..];
    let scale_y = orig_h as f32 / dst_h as f32;
    let scale_x = orig_w as f32 / dst_w as f32;

    // 预计算每个目标坐标的一维 4 点索引与归一化权重（与 PyTorch align_corners=False 一致）
    let build_axis = |dst_n: usize, orig_n: usize, scale: f32| -> Vec<([usize; 4], [f32; 4])> {
        let max_i = (orig_n - 1) as isize;
        (0..dst_n)
            .map(|d| {
                let src_f = (d as f32 + 0.5) * scale - 0.5;
                let base = src_f.floor() as isize;
                let mut idxs = [0usize; 4];
                let mut ws = [0.0f32; 4];
                let mut w_sum = 0.0f32;
                for k in 0..4 {
                    let si = base - 1 + k as isize;
                    idxs[k] = si.clamp(0, max_i) as usize;
                    let w = cubic_weight(src_f - si as f32);
                    ws[k] = w;
                    w_sum += w;
                }
                if w_sum.abs() > 1e-12 {
                    for w in &mut ws {
                        *w /= w_sum;
                    }
                }
                (idxs, ws)
            })
            .collect()
    };

    let y_tab = build_axis(dst_h, orig_h, scale_y);
    let x_tab = build_axis(dst_w, orig_w, scale_x);

    for dy in 0..dst_h {
        let (y_idx, y_w) = y_tab[dy];
        for dx in 0..dst_w {
            let (x_idx, x_w) = x_tab[dx];
            let dst = &mut out[(1 + dy * dst_w + dx) * hidden..(2 + dy * dst_w + dx) * hidden];
            for ky in 0..4 {
                let wy = y_w[ky];
                let row_off = y_idx[ky] * orig_w;
                for kx in 0..4 {
                    let w = wy * x_w[kx];
                    let src_off = (row_off + x_idx[kx]) * hidden;
                    let src = &patch_pos[src_off..src_off + hidden];
                    for c in 0..hidden {
                        dst[c] += src[c] * w;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_values;
    use crate::weights::Weights;

    fn write_synthetic_dinov2(path: &std::path::Path, cfg: &VitConfig) {
        let h = cfg.hidden_size;
        let ps = cfg.patch_size;
        let orig = cfg.image_size / ps;
        let mlp_h = h * 4;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 10u32;
        let mut add = |name: &str, shape: Vec<usize>, scale: f32| {
            let n: usize = shape.iter().product();
            seed = seed.wrapping_add(7);
            let data = test_values(n, seed)
                .into_iter()
                .map(|v| v * scale)
                .collect();
            tensors.push((name.to_string(), shape, data));
        };

        add("embeddings.cls_token", vec![1, 1, h], 0.1);
        if cfg.num_register_tokens > 0 {
            add(
                "embeddings.register_tokens",
                vec![1, cfg.num_register_tokens, h],
                0.1,
            );
        }
        add(
            "embeddings.position_embeddings",
            vec![1, 1 + orig * orig, h],
            0.05,
        );
        add(
            "embeddings.patch_embeddings.projection.weight",
            vec![h, 3, ps, ps],
            0.05,
        );
        add("embeddings.patch_embeddings.projection.bias", vec![h], 0.01);

        for i in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{i}");
            add(&format!("{p}.norm1.weight"), vec![h], 1.0);
            add(&format!("{p}.norm1.bias"), vec![h], 0.01);
            for k in ["query", "key", "value"] {
                add(
                    &format!("{p}.attention.attention.{k}.weight"),
                    vec![h, h],
                    0.05,
                );
                add(&format!("{p}.attention.attention.{k}.bias"), vec![h], 0.01);
            }
            add(
                &format!("{p}.attention.output.dense.weight"),
                vec![h, h],
                0.05,
            );
            add(&format!("{p}.attention.output.dense.bias"), vec![h], 0.01);
            add(&format!("{p}.layer_scale1.lambda1"), vec![h], 0.5);
            add(&format!("{p}.norm2.weight"), vec![h], 1.0);
            add(&format!("{p}.norm2.bias"), vec![h], 0.01);
            add(&format!("{p}.mlp.fc1.weight"), vec![mlp_h, h], 0.05);
            add(&format!("{p}.mlp.fc1.bias"), vec![mlp_h], 0.01);
            add(&format!("{p}.mlp.fc2.weight"), vec![h, mlp_h], 0.05);
            add(&format!("{p}.mlp.fc2.bias"), vec![h], 0.01);
            add(&format!("{p}.layer_scale2.lambda1"), vec![h], 0.5);
        }
        add("layernorm.weight", vec![h], 1.0);
        add("layernorm.bias", vec![h], 0.01);

        let mut header_map = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in &tensors {
            let start = body.len();
            for &v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let end = body.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + body.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&body);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn vit_single_batch_window_and_interpolation_work() {
        let root = std::env::temp_dir().join(format!("nncoss-vit-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let cfg = VitConfig {
            hidden_size: 32,
            num_attention_heads: 4,
            num_hidden_layers: 2,
            patch_size: 8,
            image_size: 32,
            num_register_tokens: 2,
            layer_norm_eps: 1e-6,
            window_block_indexes: Vec::new(),
            num_windows: 1,
            out_indices: vec![1, 2],
        };
        let sf = root.join("model.safetensors");
        write_synthetic_dinov2(&sf, &cfg);
        let weights = Weights::open(&sf).unwrap();
        let vit = VitBackbone::load(&weights.scope(""), &cfg).unwrap();

        // 测试不同分辨率（48×48 → 6×6，触发双三次位置编码插值）与单图/批处理逐位一致
        let img1 = normalize_imagenet_hwc(&test_values(48 * 48 * 3, 101));
        let img2 = normalize_imagenet_hwc(&test_values(48 * 48 * 3, 202));
        let f1 = vit.forward(&Device::Cpu, &img1, 48, 48).unwrap();
        let f2 = vit.forward(&Device::Cpu, &img2, 48, 48).unwrap();
        let fb = vit
            .forward_batch(&Device::Cpu, &[img1.as_slice(), img2.as_slice()], 48, 48)
            .unwrap();

        assert_eq!(f1.grid, (6, 6));
        assert_eq!(f1.stages.len(), 2);
        assert_eq!(f1.cls, fb[0].cls);
        assert_eq!(f1.patches, fb[0].patches);
        assert_eq!(f2.cls, fb[1].cls);
        assert_eq!(f2.patches, fb[1].patches);
        assert_eq!(f1.stages, fb[0].stages);

        // 测试窗口注意力路径（第 0 层 2×2 窗口，第 1 层全局）
        let mut wcfg = cfg.clone();
        wcfg.window_block_indexes = vec![0];
        wcfg.num_windows = 2;
        let wvit = VitBackbone::load(&weights.scope(""), &wcfg).unwrap();
        let wf = wvit.forward(&Device::Cpu, &img1, 48, 48).unwrap();
        assert_eq!(wf.grid, (6, 6));
        assert!(wf.patches.iter().all(|v| v.is_finite()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(nncoss_gpu)]
    #[test]
    fn vit_gpu_matches_cpu_bit_for_bit() {
        let Ok(gpu) = Device::gpu() else {
            if std::env::var("NNCOSS_GPU_REQUIRED").is_ok() {
                panic!("NNCOSS_GPU_REQUIRED 已设置但未找到 Vulkan GPU");
            }
            return;
        };
        let root = std::env::temp_dir().join(format!("nncoss-vit-gpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let cfg = VitConfig {
            hidden_size: 32,
            num_attention_heads: 4,
            num_hidden_layers: 2,
            patch_size: 8,
            image_size: 32,
            num_register_tokens: 2,
            layer_norm_eps: 1e-6,
            window_block_indexes: vec![0],
            num_windows: 2,
            out_indices: vec![1, 2],
        };
        let sf = root.join("model.safetensors");
        write_synthetic_dinov2(&sf, &cfg);
        let weights = Weights::open(&sf).unwrap();
        let vit = VitBackbone::load(&weights.scope(""), &cfg).unwrap();

        let img1 = normalize_imagenet_hwc(&test_values(32 * 32 * 3, 77));
        let img2 = normalize_imagenet_hwc(&test_values(32 * 32 * 3, 88));
        let cpu = vit
            .forward_batch(&Device::Cpu, &[img1.as_slice(), img2.as_slice()], 32, 32)
            .unwrap();
        let gpu_out = vit
            .forward_batch(&gpu, &[img1.as_slice(), img2.as_slice()], 32, 32)
            .unwrap();
        for (c, g) in cpu.iter().zip(&gpu_out) {
            assert_eq!(c.cls, g.cls);
            assert_eq!(c.patches, g.patches);
            assert_eq!(c.stages, g.stages);
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
