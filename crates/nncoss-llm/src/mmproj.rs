//! 通用纯 Rust GGUF 多模态视觉投影器（`mmproj`）：将 PNG/JPEG/BMP 等图像字节编码为
//! 可直接注入 [`crate::DecoderSession::prefill_embeddings`] 的视觉嵌入序列。
//!
//! 特性：
//! - 全部超参与张量形状从 GGUF 头部读取（`clip.vision.*`），不含硬编码维度；
//! - 支持标准 2D-RoPE ViT（`pre_ln` / `post_ln`、双向分块窗口注意力 + 周期全局注意力、
//!   双线性插值 2D 位置编码、可选双核时间卷积静态图合并 `patch_embd.weight + patch_embd.weight.1`、
//!   `spatial_merge_size` pixel-shuffle 下采样与任意层数 `mm.k` 投影 MLP）；
//! - **零常驻权重**：仅持有 `Arc<Gguf>`（毫秒级解析头部），编码时逐层读取、转为 `F32`
//!   在 CPU（BLIS GEMM）或 GPU（`NN_GEMM`）上批处理前向并立即释放，单层峰值约 150–250 MB，
//!   编码完成后立即归还全部内存/显存，不挤占大语言模型阶段的 RAM/VRAM。

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

use image::imageops::FilterType;
use nncoss_core::pool::parallel_chunks_mut;
use nncoss_core::{Gguf, RopeMode};
use nncoss_nn::clock::Stopwatch;
use nncoss_nn::device::Device;
use nncoss_nn::layers::{Activation, LayerNorm, Linear, PartialRope};

/// `mmproj` 视觉编码器配置（从 GGUF `clip.vision.*` 解析）。
#[derive(Debug, Clone)]
pub struct VisionProjectorConfig {
    pub projector_type: String,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub projection_dim: usize,
    pub merge_size: usize,
    pub image_size: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub sparse_factor: usize,
    pub use_gelu: bool,
    pub swap_pos_wh: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// 编码后的一张图像视觉嵌入。
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// 行主序 `[num_tokens][projection_dim]`。
    pub embeddings: Vec<f32>,
    pub num_tokens: usize,
    pub projection_dim: usize,
    pub resized_width: usize,
    pub resized_height: usize,
}

/// 通用 GGUF `mmproj` 视觉投影器（仅保存头部句柄，零常驻权重）。
#[derive(Clone)]
pub struct VisionProjector {
    gguf: Arc<Gguf>,
    config: VisionProjectorConfig,
}

impl VisionProjector {
    /// 从磁盘路径打开 `mmproj` GGUF（只读头部，不加载权重）。
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = Arc::new(Gguf::open(path)?);
        Self::from_gguf(gguf)
    }

    /// 从已打开的 [`Gguf`] 构造视觉投影器。
    pub fn from_gguf(gguf: Arc<Gguf>) -> Result<Self, String> {
        let projector_type = gguf
            .meta("clip.vision.projector_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !matches!(projector_type.as_str(), "muse-glimmer-1.5" | "muse-glimmer") {
            return Err(format!(
                "mmproj {} 的 projector_type={projector_type:?} 暂不支持（当前支持：muse-glimmer-1.5、muse-glimmer）",
                gguf.path().display()
            ));
        }
        let patch_size = gguf.meta_usize("clip.vision.patch_size")?;
        let hidden_size = gguf.meta_usize("clip.vision.embedding_length")?;
        let intermediate_size = gguf.meta_usize("clip.vision.feed_forward_length")?;
        let num_layers = gguf.meta_usize("clip.vision.block_count")?;
        let num_heads = gguf.meta_usize("clip.vision.attention.head_count")?;
        let projection_dim = gguf.meta_usize("clip.vision.projection_dim")?;
        let merge_size = gguf
            .meta("clip.vision.spatial_merge_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(2)
            .max(1);
        let image_size = gguf
            .meta("clip.vision.image_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(896);
        let layer_norm_eps = gguf
            .meta("clip.vision.attention.layer_norm_rms_epsilon")
            .or_else(|| gguf.meta("clip.vision.attention.layer_norm_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rope_theta = gguf
            .meta("clip.vision.rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0);
        let use_gelu = gguf
            .meta("clip.use_gelu")
            .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|n| n != 0)))
            .unwrap_or(true);
        let image_mean = read_rgb3(&gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = read_rgb3(&gguf, "clip.vision.image_std", [0.5, 0.5, 0.5]);
        if patch_size == 0
            || hidden_size == 0
            || num_heads == 0
            || !hidden_size.is_multiple_of(num_heads)
        {
            return Err("mmproj 视觉维度或头数无效".into());
        }
        let head_dim = hidden_size / num_heads;
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(format!(
                "mmproj 2D RoPE 要求 head_dim={head_dim} 为 4 的倍数"
            ));
        }
        let swap_pos_wh = projector_type == "muse-glimmer";
        Ok(Self {
            gguf,
            config: VisionProjectorConfig {
                projector_type,
                patch_size,
                hidden_size,
                intermediate_size,
                num_layers,
                num_heads,
                projection_dim,
                merge_size,
                image_size,
                layer_norm_eps,
                rope_theta,
                sparse_factor: 4,
                use_gelu,
                swap_pos_wh,
                image_mean,
                image_std,
            },
        })
    }

    pub fn config(&self) -> &VisionProjectorConfig {
        &self.config
    }

    /// 图像在提示词中的起止控制标记。
    pub fn image_markers(&self) -> (&'static str, &'static str) {
        ("<|image_start|>", "<|image_end|>")
    }

    /// 解码图像字节（PNG/JPEG/BMP/PNM）并在指定设备上编码为视觉嵌入序列。
    /// `max_tokens` 为像素洗牌后的最大视觉 token 数（0 表示按默认 `256`，上限 `4096`）。
    pub fn encode_image_bytes(
        &self,
        bytes: &[u8],
        max_tokens: usize,
        device: &Device,
    ) -> Result<EncodedImage, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|error| format!("解码输入图像失败：{error}"))?
            .to_rgb8();
        let (src_w, src_h) = (img.width() as usize, img.height() as usize);
        if src_w == 0 || src_h == 0 {
            return Err("输入图像尺寸为空".into());
        }
        let cfg = &self.config;
        let cap = if max_tokens == 0 {
            256
        } else {
            max_tokens.clamp(1, 4096)
        };
        let patch_hw = cfg.patch_size * cfg.merge_size;
        let (target_w, target_h) = aspect_preserving_grid_size(src_w, src_h, patch_hw, cap);
        let resized = if target_w == src_w && target_h == src_h {
            img
        } else {
            image::imageops::resize(&img, target_w as u32, target_h as u32, FilterType::Lanczos3)
        };
        self.encode_rgb24(resized.as_raw(), target_w, target_h, device)
    }

    /// 编码已对齐到 `patch_size * merge_size` 倍数的 RGB24 像素缓冲。
    pub fn encode_rgb24(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        device: &Device,
    ) -> Result<EncodedImage, String> {
        let cfg = &self.config;
        let ps = cfg.patch_size;
        let ds = cfg.merge_size;
        let align = ps * ds;
        if width == 0
            || height == 0
            || !width.is_multiple_of(align)
            || !height.is_multiple_of(align)
        {
            return Err(format!(
                "图像尺寸 {width}×{height} 必须是 patch_size*merge_size={align} 的倍数"
            ));
        }
        if rgb.len() != width * height * 3 {
            return Err("RGB24 像素字节长度与尺寸不符".into());
        }
        let t_start = Stopwatch::start();
        let grid_w = width / ps;
        let grid_h = height / ps;
        let n_tok = grid_w * grid_h;
        let c_dim = cfg.hidden_size;
        let head_dim = c_dim / cfg.num_heads;
        let half_hd = head_dim / 2;

        // 1. 像素归一化并按 [c][kh][kw] 展开为 [n_tok][3*ps*ps]，再与 patch_embd (+ patch_embd.1) 做线性映射
        let patch_dim = 3 * ps * ps;
        let mut patches = vec![0.0_f32; n_tok * patch_dim];
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                let dst = &mut patches[(gy * grid_w + gx) * patch_dim..][..patch_dim];
                for kh in 0..ps {
                    let py = gy * ps + kh;
                    for kw in 0..ps {
                        let px = gx * ps + kw;
                        let base = (py * width + px) * 3;
                        for ch in 0..3 {
                            let val = rgb[base + ch] as f32 / 255.0;
                            dst[(ch * ps + kh) * ps + kw] =
                                (val - cfg.image_mean[ch]) / cfg.image_std[ch];
                        }
                    }
                }
            }
        }
        let mut patch_w = self.gguf.read_tensor_f32("v.patch_embd.weight")?;
        if patch_w.len() != c_dim * patch_dim {
            return Err(format!(
                "v.patch_embd.weight 长度 {} 与期望 {} 不符",
                patch_w.len(),
                c_dim * patch_dim
            ));
        }
        if self.gguf.contains("v.patch_embd.weight.1") {
            let patch_w1 = self.gguf.read_tensor_f32("v.patch_embd.weight.1")?;
            if patch_w1.len() != patch_w.len() {
                return Err("v.patch_embd.weight.1 长度不符".into());
            }
            for (a, b) in patch_w.iter_mut().zip(patch_w1) {
                *a += b;
            }
        }
        let patch_linear = Linear::new(patch_w, None, c_dim, patch_dim)?;
        let exec_dev = if device.is_gpu() {
            device
        } else {
            &Device::Cpu
        };
        let mut x = run_f32_linear(&patch_linear, &patches, exec_dev)?;
        drop(patches);
        drop(patch_linear);

        // 2. 叠加双线性插值后的学习位置编码
        let pos_raw = self.gguf.read_tensor_f32("v.position_embd.weight")?;
        let pos_count = pos_raw.len() / c_dim;
        let pgrid = (pos_count as f64).sqrt().round() as usize;
        if pgrid == 0 || pgrid * pgrid != pos_count || pos_raw.len() != pos_count * c_dim {
            return Err(format!(
                "v.position_embd.weight 形状与 hidden_size={c_dim} 不符"
            ));
        }
        let pos_emb = resize_pos_emb(&pos_raw, pgrid, c_dim, grid_w, grid_h, cfg.swap_pos_wh);
        for (v, p) in x.iter_mut().zip(&pos_emb) {
            *v += *p;
        }
        drop(pos_raw);
        drop(pos_emb);

        // 3. 稀疏窗口重排（pgrid × pgrid）
        let (sp_perm, inv_perm, sp_slens) = build_window_perm(grid_w, grid_h, pgrid);
        let mut x_perm = gather_rows(&x, c_dim, &sp_perm);
        drop(x);

        // 4. 可选 pre_ln
        if self.gguf.contains("v.pre_ln.weight") {
            let pre_ln = load_ln(&self.gguf, "v.pre_ln", c_dim, cfg.layer_norm_eps)?;
            pre_ln.forward_in_place(&mut x_perm);
        }

        // 预计算 2D RoPE 的 (cos_w, sin_w) 与 (cos_h, sin_h)（1-indexed，Interleaved）
        let rope_1d = PartialRope::new(half_hd, 1.0, cfg.rope_theta)?;
        let mut pos_w = Vec::with_capacity(n_tok);
        let mut pos_h = Vec::with_capacity(n_tok);
        for &orig in &sp_perm {
            pos_w.push((orig % grid_w) + 1);
            pos_h.push((orig / grid_w) + 1);
        }
        let max_pw = pos_w.iter().copied().max().unwrap_or(1);
        let max_ph = pos_h.iter().copied().max().unwrap_or(1);
        let cs_w: Vec<(Vec<f32>, Vec<f32>)> = (0..=max_pw).map(|p| rope_1d.cos_sin(p)).collect();
        let cs_h: Vec<(Vec<f32>, Vec<f32>)> = (0..=max_ph).map(|p| rope_1d.cos_sin(p)).collect();

        let activation = if cfg.use_gelu {
            Activation::Gelu
        } else {
            Activation::GeluTanh
        };
        let full_span = [n_tok];

        // 5. 逐层执行 ViT（每层加载后立即释放，稳态峰值仅 ~150-250 MB）
        for il in 0..cfg.num_layers {
            let blk = format!("v.blk.{il}");
            let is_global = il + 1 == cfg.num_layers || (il + 1).is_multiple_of(cfg.sparse_factor);
            let spans: &[usize] = if is_global { &full_span } else { &sp_slens };

            // Attention
            let ln1 = load_ln(&self.gguf, &format!("{blk}.ln1"), c_dim, cfg.layer_norm_eps)?;
            let normed1 = ln1.forward(&x_perm);
            let q_proj = load_f32_linear(&self.gguf, &format!("{blk}.attn_q"), c_dim, c_dim)?;
            let k_proj = load_f32_linear(&self.gguf, &format!("{blk}.attn_k"), c_dim, c_dim)?;
            let v_proj = load_f32_linear(&self.gguf, &format!("{blk}.attn_v"), c_dim, c_dim)?;
            let (mut q, mut k, v) = run_f32_triple(&q_proj, &k_proj, &v_proj, &normed1, exec_dev)?;
            drop((q_proj, k_proj, v_proj, normed1));

            apply_2d_rope(
                &mut q,
                n_tok,
                cfg.num_heads,
                head_dim,
                &rope_1d,
                &pos_w,
                &pos_h,
                &cs_w,
                &cs_h,
            );
            apply_2d_rope(
                &mut k,
                n_tok,
                cfg.num_heads,
                head_dim,
                &rope_1d,
                &pos_w,
                &pos_h,
                &cs_w,
                &cs_h,
            );
            let attn_ctx = windowed_bidirectional_sdpa(&q, &k, &v, cfg.num_heads, head_dim, spans);
            drop((q, k, v));

            let o_proj = load_f32_linear(&self.gguf, &format!("{blk}.attn_out"), c_dim, c_dim)?;
            let attn_out = run_f32_linear(&o_proj, &attn_ctx, exec_dev)?;
            drop((o_proj, attn_ctx));
            for (dst, src) in x_perm.iter_mut().zip(&attn_out) {
                *dst += *src;
            }
            drop(attn_out);

            // FFN
            let ln2 = load_ln(&self.gguf, &format!("{blk}.ln2"), c_dim, cfg.layer_norm_eps)?;
            let normed2 = ln2.forward(&x_perm);
            let up = load_f32_linear(
                &self.gguf,
                &format!("{blk}.ffn_up"),
                cfg.intermediate_size,
                c_dim,
            )?;
            let mut mid = run_f32_linear(&up, &normed2, exec_dev)?;
            drop((up, normed2));
            activation.apply(&mut mid);
            let down = load_f32_linear(
                &self.gguf,
                &format!("{blk}.ffn_down"),
                c_dim,
                cfg.intermediate_size,
            )?;
            let ffn_out = run_f32_linear(&down, &mid, exec_dev)?;
            drop((down, mid));
            for (dst, src) in x_perm.iter_mut().zip(&ffn_out) {
                *dst += *src;
            }
        }

        // 6. 可选 post_ln + 恢复光栅顺序
        if self.gguf.contains("v.post_ln.weight") {
            let post_ln = load_ln(&self.gguf, "v.post_ln", c_dim, cfg.layer_norm_eps)?;
            post_ln.forward_in_place(&mut x_perm);
        }
        let x_raster = gather_rows(&x_perm, c_dim, &inv_perm);
        drop(x_perm);

        // 7. Pixel-shuffle 下采样：out[o, c*(ds*ds) + s] = x_raster[src_tok, c]
        let out_w = grid_w / ds;
        let out_h = grid_h / ds;
        let n_out = out_w * out_h;
        let ds2 = ds * ds;
        let mut proj_in = vec![0.0_f32; n_out * c_dim * ds2];
        for oy in 0..out_h {
            for ox in 0..out_w {
                let o = oy * out_w + ox;
                let dst_row = &mut proj_in[o * c_dim * ds2..][..c_dim * ds2];
                for ry in 0..ds {
                    for rx in 0..ds {
                        let s = ry * ds + rx;
                        let src_tok = (oy * ds + ry) * grid_w + (ox * ds + rx);
                        let src_row = &x_raster[src_tok * c_dim..][..c_dim];
                        for c in 0..c_dim {
                            dst_row[c * ds2 + s] = src_row[c];
                        }
                    }
                }
            }
        }
        drop(x_raster);

        // 8. 逐层执行 mm.0 .. mm.k 投影 MLP（最后一层不加激活）
        let mut mm_layers = 0usize;
        while self.gguf.contains(&format!("mm.{mm_layers}.weight")) {
            mm_layers += 1;
        }
        if mm_layers == 0 {
            return Err("mmproj 缺少 mm.0.weight 投影权重".into());
        }
        let mut cur = proj_in;
        let mut cur_dim = c_dim * ds2;
        for idx in 0..mm_layers {
            let stem = format!("mm.{idx}");
            let info = self.gguf.tensor_info(&format!("{stem}.weight"))?;
            let [in_d, out_d] = info.dims[..] else {
                return Err(format!("{stem}.weight 形状 {:?} 不是二维", info.dims));
            };
            if in_d != cur_dim {
                return Err(format!(
                    "{stem}.weight 输入维 {in_d} 与上一层输出维 {cur_dim} 不符"
                ));
            }
            let linear = load_f32_linear(&self.gguf, &stem, out_d, in_d)?;
            cur = run_f32_linear(&linear, &cur, exec_dev)?;
            cur_dim = out_d;
            if idx + 1 < mm_layers {
                activation.apply(&mut cur);
            }
        }
        if cur_dim != cfg.projection_dim {
            return Err(format!(
                "mmproj 最终输出维 {cur_dim} 与 clip.vision.projection_dim={} 不符",
                cfg.projection_dim
            ));
        }

        if cfg.hidden_size >= 256 {
            eprintln!(
                "[nncoss] 图像编码完成：{width}×{height} -> {n_out} 视觉 token（{}），耗时 {:.2} s",
                exec_dev.name(),
                t_start.elapsed().as_secs_f64()
            );
        }

        Ok(EncodedImage {
            embeddings: cur,
            num_tokens: n_out,
            projection_dim: cur_dim,
            resized_width: width,
            resized_height: height,
        })
    }
}

/// 在同目录自动发现唯一的 `mmproj*.gguf`（用于未显式指定 `--mmproj` 的伴随视觉编码器）。
#[cfg(not(target_arch = "wasm32"))]
pub fn discover_sibling_mmproj(model_path: &Path) -> Option<std::path::PathBuf> {
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    let mut matches = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("mmproj") && lower.ends_with(".gguf") {
            matches.push(path);
        }
    }
    if matches.len() == 1 {
        matches.into_iter().next()
    } else {
        None
    }
}

/// 复现 `muse_glimmer_grid_size`：保持宽高比、对齐 `patch_hw` 且 token 数不超过 `max_tokens`。
pub fn aspect_preserving_grid_size(
    img_w: usize,
    img_h: usize,
    patch_hw: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as usize, i_nph.ceil() as usize];
    let ws = [i_npw.floor() as usize, i_npw.ceil() as usize];
    let target_ar = img_h as f64 / img_w as f64;
    let mut best: Option<(usize, usize, f64)> = None;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph.saturating_mul(npw) > max_tokens {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && nph * npw > bh * bw),
            };
            if better {
                best = Some((nph, npw, d));
            }
        }
    }
    let (nph, npw) = match best {
        Some((h, w, _)) => (h, w),
        None => (
            (i_nph.round() as usize).max(1),
            (i_npw.round() as usize).max(1),
        ),
    };
    (npw * patch_hw, nph * patch_hw)
}

fn read_rgb3(gguf: &Gguf, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(arr) = gguf.meta(key).and_then(|v| v.as_array()) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    [
        arr[0].as_f32().unwrap_or(default[0]),
        arr[1].as_f32().unwrap_or(default[1]),
        arr[2].as_f32().unwrap_or(default[2]),
    ]
}

fn load_ln(gguf: &Gguf, stem: &str, width: usize, eps: f32) -> Result<LayerNorm, String> {
    let w = gguf.read_tensor_f32(&format!("{stem}.weight"))?;
    let b_name = format!("{stem}.bias");
    let b = if gguf.contains(&b_name) {
        Some(gguf.read_tensor_f32(&b_name)?)
    } else {
        None
    };
    LayerNorm::new(Some(w), b, width, eps)
}

fn load_f32_linear(
    gguf: &Gguf,
    stem: &str,
    expected_out: usize,
    expected_in: usize,
) -> Result<Linear, String> {
    let w_name = format!("{stem}.weight");
    let mat = gguf.read_matrix(&w_name)?;
    if (mat.rows, mat.columns) != (expected_out, expected_in) {
        return Err(format!(
            "mmproj {w_name} 形状 {}×{} 与期望 {expected_out}×{expected_in} 不符",
            mat.rows, mat.columns
        ));
    }
    let b_name = format!("{stem}.bias");
    let bias = if gguf.contains(&b_name) {
        Some(gguf.read_tensor_f32(&b_name)?)
    } else {
        None
    };
    Linear::new(mat.into_f32(), bias, expected_out, expected_in)
}

fn run_f32_linear(layer: &Linear, x: &[f32], device: &Device) -> Result<Vec<f32>, String> {
    if !device.is_gpu() {
        return Ok(layer.forward(x));
    }
    let arr = device.array(x.to_vec())?;
    layer.run(&arr)?.into_vec()
}

type QkvTriple = (Vec<f32>, Vec<f32>, Vec<f32>);

fn run_f32_triple(
    a: &Linear,
    b: &Linear,
    c: &Linear,
    x: &[f32],
    device: &Device,
) -> Result<QkvTriple, String> {
    if !device.is_gpu() {
        return Ok((a.forward(x), b.forward(x), c.forward(x)));
    }
    let arr = device.array(x.to_vec())?;
    let (ya, yb, yc) = Linear::run_triple(a, b, c, &arr)?;
    Ok((ya.into_vec()?, yb.into_vec()?, yc.into_vec()?))
}

fn resize_pos_emb(
    src: &[f32],
    pgrid: usize,
    c_dim: usize,
    grid_w: usize,
    grid_h: usize,
    swap_wh: bool,
) -> Vec<f32> {
    let (out_w, out_h) = if swap_wh {
        (grid_h, grid_w)
    } else {
        (grid_w, grid_h)
    };
    if out_w == pgrid && out_h == pgrid {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; out_w * out_h * c_dim];
    let scale_y = pgrid as f32 / out_h as f32;
    let scale_x = pgrid as f32 / out_w as f32;
    for oy in 0..out_h {
        let fy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (pgrid - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(pgrid - 1);
        let wy = fy - y0 as f32;
        for ox in 0..out_w {
            let fx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (pgrid - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(pgrid - 1);
            let wx = fx - x0 as f32;
            let r00 = &src[(y0 * pgrid + x0) * c_dim..][..c_dim];
            let r01 = &src[(y0 * pgrid + x1) * c_dim..][..c_dim];
            let r10 = &src[(y1 * pgrid + x0) * c_dim..][..c_dim];
            let r11 = &src[(y1 * pgrid + x1) * c_dim..][..c_dim];
            let dst = &mut out[(oy * out_w + ox) * c_dim..][..c_dim];
            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;
            for c in 0..c_dim {
                dst[c] = r00[c] * w00 + r01[c] * w01 + r10[c] * w10 + r11[c] * w11;
            }
        }
    }
    out
}

fn build_window_perm(
    grid_w: usize,
    grid_h: usize,
    win: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n_tok = grid_w * grid_h;
    let nwin_h = grid_h.div_ceil(win);
    let nwin_w = grid_w.div_ceil(win);
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut sp_slens = Vec::new();
    for wy in 0..nwin_h {
        for wx in 0..nwin_w {
            let mut cnt = 0;
            for hh in 0..win {
                for ww in 0..win {
                    let gy = wy * win + hh;
                    let gx = wx * win + ww;
                    if gy < grid_h && gx < grid_w {
                        sp_perm.push(gy * grid_w + gx);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                sp_slens.push(cnt);
            }
        }
    }
    let mut inv_perm = vec![0usize; n_tok];
    for (i, &orig) in sp_perm.iter().enumerate() {
        inv_perm[orig] = i;
    }
    (sp_perm, inv_perm, sp_slens)
}

fn gather_rows(src: &[f32], cols: usize, perm: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0_f32; perm.len() * cols];
    for (i, &idx) in perm.iter().enumerate() {
        out[i * cols..(i + 1) * cols].copy_from_slice(&src[idx * cols..(idx + 1) * cols]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn apply_2d_rope(
    buf: &mut [f32],
    n_tok: usize,
    num_heads: usize,
    head_dim: usize,
    rope: &PartialRope,
    pos_w: &[usize],
    pos_h: &[usize],
    cs_w: &[(Vec<f32>, Vec<f32>)],
    cs_h: &[(Vec<f32>, Vec<f32>)],
) {
    let c_dim = num_heads * head_dim;
    let half = head_dim / 2;
    parallel_chunks_mut(buf, c_dim, c_dim * 4, &|t, row| {
        let (cw, sw) = &cs_w[pos_w[t]];
        let (ch, sh) = &cs_h[pos_h[t]];
        for h in 0..num_heads {
            let head = &mut row[h * head_dim..(h + 1) * head_dim];
            rope.apply_mode_in_place(&mut head[..half], cw, sw, RopeMode::Interleaved);
            rope.apply_mode_in_place(&mut head[half..], ch, sh, RopeMode::Interleaved);
        }
    });
    debug_assert_eq!(n_tok * c_dim, buf.len());
}

fn windowed_bidirectional_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    num_heads: usize,
    head_dim: usize,
    spans: &[usize],
) -> Vec<f32> {
    let c_dim = num_heads * head_dim;
    let n_tok = q.len() / c_dim;
    let scaling = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0_f32; n_tok * c_dim];
    let mut offset = 0usize;
    for &span in spans {
        let q_win = &q[offset * c_dim..(offset + span) * c_dim];
        let k_win = &k[offset * c_dim..(offset + span) * c_dim];
        let v_win = &v[offset * c_dim..(offset + span) * c_dim];
        let out_win = &mut out[offset * c_dim..(offset + span) * c_dim];
        parallel_chunks_mut(out_win, c_dim, c_dim * 2, &|qi, o_row| {
            let mut scores = vec![0.0_f32; span];
            for h in 0..num_heads {
                let qh = &q_win[qi * c_dim + h * head_dim..][..head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, score) in scores.iter_mut().enumerate() {
                    let kh = &k_win[ki * c_dim + h * head_dim..][..head_dim];
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * scaling;
                    *score = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0_f32;
                for s in &mut scores {
                    let w = (*s - max_s).exp();
                    *s = w;
                    denom += w;
                }
                let inv = 1.0 / denom;
                let oh = &mut o_row[h * head_dim..][..head_dim];
                oh.fill(0.0);
                for (ki, &w) in scores.iter().enumerate() {
                    let weight = w * inv;
                    let vh = &v_win[ki * c_dim + h * head_dim..][..head_dim];
                    for d in 0..head_dim {
                        oh[d] += weight * vh[d];
                    }
                }
            }
        });
        offset += span;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    use image::{ImageFormat, Rgb, RgbImage};
    use nncoss_core::MemoryStorage;
    use nncoss_core::gguf::{GgmlType, GgufBuilder, MetaValue};

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn tiny_mmproj() -> VisionProjector {
        let ps = 2usize;
        let ds = 2usize;
        let c = 8usize;
        let inter = 16usize;
        let heads = 2usize;
        let layers = 2usize;
        let proj_dim = 12usize;
        let pgrid = 2usize;
        let mut seed = 0x1234_5678_u64;
        let mut next = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 33) as f32 / (u32::MAX as f32) - 0.5) * 0.2
                })
                .collect()
        };
        let mut b = GgufBuilder::new()
            .meta("general.architecture", MetaValue::String("clip".into()))
            .meta(
                "clip.vision.projector_type",
                MetaValue::String("muse-glimmer-1.5".into()),
            )
            .meta("clip.vision.patch_size", MetaValue::U32(ps as u32))
            .meta("clip.vision.embedding_length", MetaValue::U32(c as u32))
            .meta(
                "clip.vision.feed_forward_length",
                MetaValue::U32(inter as u32),
            )
            .meta("clip.vision.block_count", MetaValue::U32(layers as u32))
            .meta(
                "clip.vision.attention.head_count",
                MetaValue::U32(heads as u32),
            )
            .meta(
                "clip.vision.projection_dim",
                MetaValue::U32(proj_dim as u32),
            )
            .meta("clip.vision.spatial_merge_size", MetaValue::U32(ds as u32))
            .meta("clip.vision.image_size", MetaValue::U32(8))
            .meta(
                "clip.vision.attention.layer_norm_epsilon",
                MetaValue::F32(1e-5),
            )
            .meta("clip.use_gelu", MetaValue::Bool(true))
            .tensor(
                "v.patch_embd.weight",
                vec![ps, ps, 3, c],
                GgmlType::F32,
                f32_bytes(&next(c * 3 * ps * ps)),
            )
            .tensor(
                "v.patch_embd.weight.1",
                vec![ps, ps, 3, c],
                GgmlType::F32,
                f32_bytes(&next(c * 3 * ps * ps)),
            )
            .tensor(
                "v.position_embd.weight",
                vec![c, pgrid * pgrid],
                GgmlType::F32,
                f32_bytes(&next(c * pgrid * pgrid)),
            )
            .tensor(
                "v.pre_ln.weight",
                vec![c],
                GgmlType::F32,
                f32_bytes(&vec![1.0; c]),
            )
            .tensor(
                "v.pre_ln.bias",
                vec![c],
                GgmlType::F32,
                f32_bytes(&vec![0.0; c]),
            )
            .tensor(
                "v.post_ln.weight",
                vec![c],
                GgmlType::F32,
                f32_bytes(&vec![1.0; c]),
            )
            .tensor(
                "v.post_ln.bias",
                vec![c],
                GgmlType::F32,
                f32_bytes(&vec![0.0; c]),
            );

        for i in 0..layers {
            let p = format!("v.blk.{i}");
            b = b
                .tensor(
                    format!("{p}.ln1.weight"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; c]),
                )
                .tensor(
                    format!("{p}.ln1.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&vec![0.0; c]),
                )
                .tensor(
                    format!("{p}.ln2.weight"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0; c]),
                )
                .tensor(
                    format!("{p}.ln2.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&vec![0.0; c]),
                )
                .tensor(
                    format!("{p}.attn_q.weight"),
                    vec![c, c],
                    GgmlType::F32,
                    f32_bytes(&next(c * c)),
                )
                .tensor(
                    format!("{p}.attn_q.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&next(c)),
                )
                .tensor(
                    format!("{p}.attn_k.weight"),
                    vec![c, c],
                    GgmlType::F32,
                    f32_bytes(&next(c * c)),
                )
                .tensor(
                    format!("{p}.attn_k.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&next(c)),
                )
                .tensor(
                    format!("{p}.attn_v.weight"),
                    vec![c, c],
                    GgmlType::F32,
                    f32_bytes(&next(c * c)),
                )
                .tensor(
                    format!("{p}.attn_v.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&next(c)),
                )
                .tensor(
                    format!("{p}.attn_out.weight"),
                    vec![c, c],
                    GgmlType::F32,
                    f32_bytes(&next(c * c)),
                )
                .tensor(
                    format!("{p}.attn_out.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&next(c)),
                )
                .tensor(
                    format!("{p}.ffn_up.weight"),
                    vec![c, inter],
                    GgmlType::F32,
                    f32_bytes(&next(inter * c)),
                )
                .tensor(
                    format!("{p}.ffn_up.bias"),
                    vec![inter],
                    GgmlType::F32,
                    f32_bytes(&next(inter)),
                )
                .tensor(
                    format!("{p}.ffn_down.weight"),
                    vec![inter, c],
                    GgmlType::F32,
                    f32_bytes(&next(c * inter)),
                )
                .tensor(
                    format!("{p}.ffn_down.bias"),
                    vec![c],
                    GgmlType::F32,
                    f32_bytes(&next(c)),
                );
        }
        let shuf = c * ds * ds;
        let bytes = b
            .tensor(
                "mm.0.weight",
                vec![shuf, 16],
                GgmlType::F32,
                f32_bytes(&next(16 * shuf)),
            )
            .tensor(
                "mm.1.weight",
                vec![16, proj_dim],
                GgmlType::F32,
                f32_bytes(&next(proj_dim * 16)),
            )
            .finish();
        let gguf = Arc::new(
            Gguf::from_storage(Arc::new(MemoryStorage::new("tiny-mmproj.gguf", bytes))).unwrap(),
        );
        VisionProjector::from_gguf(gguf).unwrap()
    }

    #[test]
    fn encodes_single_and_multi_window_png_images() {
        let proj = tiny_mmproj();
        for (size, expected_tokens) in [(4u32, 1usize), (8u32, 4usize)] {
            let mut img = RgbImage::new(size, size);
            for (x, y, px) in img.enumerate_pixels_mut() {
                *px = Rgb([(x * 31) as u8, (y * 57) as u8, ((x + y) * 19) as u8]);
            }
            let mut png = Vec::new();
            img.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
                .unwrap();
            let encoded = proj.encode_image_bytes(&png, 16, &Device::Cpu).unwrap();
            assert_eq!(encoded.num_tokens, expected_tokens);
            assert_eq!(encoded.projection_dim, 12);
            assert_eq!(encoded.embeddings.len(), expected_tokens * 12);
            assert!(encoded.embeddings.iter().all(|v| v.is_finite()));
            assert!(encoded.embeddings.iter().any(|v| v.abs() > 1e-6));
        }
        assert_eq!(aspect_preserving_grid_size(720, 1280, 28, 256), (336, 588));
    }
}
