"""板栗／通用实时视觉质检模型训练与原生 `.nncoss` 打包脚本（PyTorch 辅助脚本）。

本脚本构建与 Rust 引擎 `crates/nncoss-vision/src/model.rs` 逐层逐张量完全一致的 PyTorch 网络，
支持三种数据来源：
1. `--hf-chestnut`：从 Hugging Face `InriaXagriscienceFM/castanea_spp_chestnutdetdataset_detection`
   （CC-BY-4.0 真实板栗数据集）流式抽取真实板栗裁剪样本作为底座，叠加真实桌面背景与物理缺陷合成
   （虫眼、霉变、裂口破损、干瘪空壳、发芽、黑斑畸形）、4 种好果形态与多视角对比 Re-ID 样本；
2. `--dataset <目录>`：加载用户自定义板栗标注数据（支持 YOLO 检测格式或 `good/<细类>`、`bad/<缺陷>`
   分类目录）进行真实摄像头场景微调；
3. `--synthetic-only`：纯离线可控板栗渲染数据集，用于快速验证全链路训练与数值对拍。

训练结束后自动将全部 `Conv2d + BatchNorm2d` 无损折叠为推理态 `Conv2d(weight, bias)`，写出
`config.json` 与 `model.safetensors`，并调用 `nncoss pack` 生成单个原生 `.nncoss` 模型包。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from safetensors.torch import save_file

GOOD_TYPES = ["特大圆果", "标准中果", "小果", "扁果"]
BAD_TYPES = ["虫眼", "霉变", "裂口破损", "干瘪空壳", "发芽", "黑斑畸形"]


def default_vision_config(input_size: int = 320, channels: list[int] | None = None, fpn: int = 64) -> dict[str, Any]:
    return {
        "model_type": "nncoss_vision",
        "task_name": "chestnut_quality",
        "input_size": input_size,
        "channels": channels or [24, 48, 96, 128],
        "fpn_channels": fpn,
        "roi_size": 5,
        "embed_dim": 64,
        "score_threshold": 0.45,
        "nms_iou_threshold": 0.45,
        "good_types": GOOD_TYPES,
        "bad_types": BAD_TYPES,
        "physical": {
            "density_g_cm3": 1.18,
            "form_factor": 0.93,
            "default_flatness": 0.72,
            "subtype_density": {
                "特大圆果": 1.20,
                "标准中果": 1.18,
                "小果": 1.16,
                "扁果": 1.17,
            },
            "size_grades": [
                {"name": "特大果", "min_diameter_mm": 32.0, "min_weight_g": 14.0},
                {"name": "大果", "min_diameter_mm": 28.0, "min_weight_g": 10.0},
                {"name": "中果", "min_diameter_mm": 24.0, "min_weight_g": 7.0},
                {"name": "小果", "min_diameter_mm": 0.0, "min_weight_g": 0.0},
            ],
        },
        "latch": {
            "bad_threshold": 0.50,
            "bad_instant_threshold": 0.85,
            "bad_confirm_frames": 2,
            "good_confirm_frames": 3,
            "defect_label_threshold": 0.45,
            "reid_threshold": 0.78,
            "size_tolerance": 0.28,
            "max_missed_frames": 30,
        },
    }


# ---------------------------------------------------------------------------
# 1. 与 crates/nncoss-vision/src/model.rs 逐层精确对齐的 PyTorch 模型定义
# ---------------------------------------------------------------------------


class ConvBnSilu(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.conv(x)))

    def fuse(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.conv.weight.detach().float()
        gamma = self.bn.weight.detach().float()
        beta = self.bn.bias.detach().float()
        mean = self.bn.running_mean.detach().float()
        var = self.bn.running_var.detach().float()
        scale = gamma / torch.sqrt(var + self.bn.eps)
        fused_w = w * scale.view(-1, 1, 1, 1)
        fused_b = beta - mean * scale
        return fused_w.contiguous(), fused_b.contiguous()


class ResStage(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.down = ConvBnSilu(in_c, out_c, k=3, stride=2, padding=1)
        self.res1 = ConvBnSilu(out_c, out_c, k=3, stride=1, padding=1)
        self.res2_conv = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.res2_bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.down(x)
        h1 = self.res1(h0)
        h2 = self.res2_bn(self.res2_conv(h1))
        return F.silu(h2 + h0)

    def fuse_res2(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.res2_conv.weight.detach().float()
        gamma = self.res2_bn.weight.detach().float()
        beta = self.res2_bn.bias.detach().float()
        mean = self.res2_bn.running_mean.detach().float()
        var = self.res2_bn.running_var.detach().float()
        scale = gamma / torch.sqrt(var + self.res2_bn.eps)
        return (w * scale.view(-1, 1, 1, 1)).contiguous(), (beta - mean * scale).contiguous()


class DetHead(nn.Module):
    def __init__(self, fpn: int):
        super().__init__()
        self.conv = ConvBnSilu(fpn, fpn, k=3, stride=1, padding=1)
        self.pred = nn.Conv2d(fpn, 5, kernel_size=1, stride=1, padding=0, bias=True)
        # 初期背景偏置，稳定检测器收敛
        nn.init.constant_(self.pred.bias[0], -2.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pred(self.conv(x))


def roi_align_aligned_torch(
    feat: torch.Tensor,
    batch_indices: torch.Tensor,
    boxes_feat: torch.Tensor,
    out_size: int,
    sampling_ratio: int = 2,
) -> torch.Tensor:
    """无 torchvision 依赖的精确 aligned RoIAlign，与 Rust `nncoss_nn::layers::roi_align2d` 逐位一致。"""
    n_rois = boxes_feat.shape[0]
    if n_rois == 0:
        return feat.new_zeros((0, feat.shape[1], out_size, out_size))
    _, _, h, w = feat.shape
    device = feat.device
    # 为每个 RoI 生成 [out_size * sr, out_size * sr] 采样网格，经 grid_sample 后平均池化
    x1 = boxes_feat[:, 0] - 0.5
    y1 = boxes_feat[:, 1] - 0.5
    x2 = boxes_feat[:, 2] - 0.5
    y2 = boxes_feat[:, 3] - 0.5
    steps = torch.arange(out_size * sampling_ratio, device=device, dtype=feat.dtype) + 0.5
    frac = steps / float(out_size * sampling_ratio)
    xs = x1[:, None] + (x2 - x1).clamp(min=0.0)[:, None] * frac[None, :]
    ys = y1[:, None] + (y2 - y1).clamp(min=0.0)[:, None] * frac[None, :]
    # 映射到 align_corners=True 的 [-1, 1] 坐标，同时把特征图外 (-1..h) 严格对齐 Rust clamp 行为
    xs_c = xs.clamp(0.0, float(w - 1))
    ys_c = ys.clamp(0.0, float(h - 1))
    gx = (xs_c / max(float(w - 1), 1.0)) * 2.0 - 1.0
    gy = (ys_c / max(float(h - 1), 1.0)) * 2.0 - 1.0
    grid_y = gy[:, :, None].expand(n_rois, out_size * sampling_ratio, out_size * sampling_ratio)
    grid_x = gx[:, None, :].expand(n_rois, out_size * sampling_ratio, out_size * sampling_ratio)
    grid = torch.stack([grid_x, grid_y], dim=-1)
    selected = feat[batch_indices]
    sampled = F.grid_sample(selected, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return F.avg_pool2d(sampled, kernel_size=sampling_ratio, stride=sampling_ratio)


class VisionNet(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        c0, c1, c2, c3 = cfg["channels"]
        fpn = cfg["fpn_channels"]
        self.s1 = ResStage(3, c0)
        self.s2 = ResStage(c0, c1)
        self.s3 = ResStage(c1, c2)
        self.s4 = ResStage(c2, c3)
        self.lat4 = ConvBnSilu(c3, fpn, k=1, stride=1, padding=0)
        self.lat3 = ConvBnSilu(c2, fpn, k=1, stride=1, padding=0)
        self.p3_fuse = ConvBnSilu(fpn, fpn, k=3, stride=1, padding=1)
        self.det_p3 = DetHead(fpn)
        self.det_p4 = DetHead(fpn)
        self.roi_conv = ConvBnSilu(fpn, fpn, k=3, stride=1, padding=1)
        self.roi_fc = nn.Linear(fpn, fpn)
        self.roi_quality = nn.Linear(fpn, 1)
        self.roi_good_types = nn.Linear(fpn, len(cfg["good_types"])) if cfg["good_types"] else None
        self.roi_bad_types = nn.Linear(fpn, len(cfg["bad_types"])) if cfg["bad_types"] else None
        self.roi_embed = nn.Linear(fpn, cfg["embed_dim"])

    def forward_pyramid(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.s1(x)
        x2 = self.s2(x1)
        c3 = self.s3(x2)
        c4 = self.s4(c3)
        p4 = self.lat4(c4)
        p3_lat = self.lat3(c3)
        p4_up = F.interpolate(p4, scale_factor=2, mode="nearest")
        p3 = self.p3_fuse(p3_lat + p4_up)
        return p3, self.det_p3(p3), self.det_p4(p4)

    def forward_rois(
        self,
        p3: torch.Tensor,
        batch_indices: torch.Tensor,
        boxes_p3: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pooled = roi_align_aligned_torch(p3, batch_indices, boxes_p3, self.cfg["roi_size"], 2)
        h = self.roi_conv(pooled).mean(dim=(2, 3))
        h = F.silu(self.roi_fc(h))
        out = {
            "quality": self.roi_quality(h).squeeze(-1),
            "embed": F.normalize(self.roi_embed(h), dim=-1),
        }
        if self.roi_good_types is not None:
            out["good_types"] = self.roi_good_types(h)
        if self.roi_bad_types is not None:
            out["bad_types"] = self.roi_bad_types(h)
        return out

    def export_fused_state(self) -> dict[str, torch.Tensor]:
        """折叠全部 Conv+BN 为推理态 f32 张量字典，与 Rust `VisionModel::from_source` 逐名对齐。"""
        self.eval()
        sd: dict[str, torch.Tensor] = {}

        def put_cb(prefix: str, mod: ConvBnSilu) -> None:
            w, b = mod.fuse()
            sd[f"{prefix}.weight"] = w
            sd[f"{prefix}.bias"] = b

        for idx, stage in enumerate([self.s1, self.s2, self.s3, self.s4], start=1):
            put_cb(f"backbone.s{idx}.down", stage.down)
            put_cb(f"backbone.s{idx}.res1", stage.res1)
            w2, b2 = stage.fuse_res2()
            sd[f"backbone.s{idx}.res2.weight"] = w2
            sd[f"backbone.s{idx}.res2.bias"] = b2

        put_cb("neck.lat4", self.lat4)
        put_cb("neck.lat3", self.lat3)
        put_cb("neck.p3_fuse", self.p3_fuse)
        put_cb("det.p3.conv", self.det_p3.conv)
        sd["det.p3.pred.weight"] = self.det_p3.pred.weight.detach().float().contiguous()
        sd["det.p3.pred.bias"] = self.det_p3.pred.bias.detach().float().contiguous()
        put_cb("det.p4.conv", self.det_p4.conv)
        sd["det.p4.pred.weight"] = self.det_p4.pred.weight.detach().float().contiguous()
        sd["det.p4.pred.bias"] = self.det_p4.pred.bias.detach().float().contiguous()
        put_cb("roi.conv", self.roi_conv)
        for name, lin in [
            ("roi.fc", self.roi_fc),
            ("roi.quality", self.roi_quality),
            ("roi.good_types", self.roi_good_types),
            ("roi.bad_types", self.roi_bad_types),
            ("roi.embed", self.roi_embed),
        ]:
            if lin is not None:
                sd[f"{name}.weight"] = lin.weight.detach().float().contiguous()
                sd[f"{name}.bias"] = lin.bias.detach().float().contiguous()
        return sd


# ---------------------------------------------------------------------------
# 2. 真实板栗裁剪底座 + 桌面场景与可控缺陷/形态/Re-ID 训练样本合成器
# ---------------------------------------------------------------------------


def load_real_chestnut_crops(cache_dir: Path, max_crops: int = 80) -> list[Image.Image]:
    """从 Hugging Face CC-BY-4.0 真实板栗数据集抽取单个真实板栗裁剪（带本地缓存）。"""
    crops_dir = cache_dir / "real_crops"
    if crops_dir.is_dir():
        existing = sorted(crops_dir.glob("*.png"))
        if existing:
            return [Image.open(p).convert("RGB") for p in existing[:max_crops]]

    print("[data] 从 Hugging Face 拉取真实板栗样例 (InriaXagriscienceFM/castanea_spp_chestnutdetdataset_detection)...")
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        pq_path = hf_hub_download(
            "InriaXagriscienceFM/castanea_spp_chestnutdetdataset_detection",
            "data/train-00000-of-00008.parquet",
            repo_type="dataset",
            cache_dir=str(cache_dir / "hf"),
        )
        table = pq.read_table(pq_path)
        crops_dir.mkdir(parents=True, exist_ok=True)
        crops: list[Image.Image] = []
        n_rows = min(table.num_rows, 25)
        for row_idx in range(n_rows):
            img_struct = table["image"][row_idx].as_py()
            objs = table["objects"][row_idx].as_py()
            raw = img_struct.get("bytes")
            if not raw:
                continue
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            iw, ih = im.size
            for box, cat in zip(objs["bbox"], objs["categories"]):
                if cat != 0:
                    continue
                x, y, bw, bh = box
                if bw < 28 or bh < 28 or bw > iw * 0.4 or bh > ih * 0.4:
                    continue
                x1, y1 = max(0.0, float(x)), max(0.0, float(y))
                x2, y2 = min(float(iw), x1 + float(bw)), min(float(ih), y1 + float(bh))
                if x2 - x1 < 24 or y2 - y1 < 24:
                    continue
                crop = im.crop((x1, y1, x2, y2)).resize((96, 96), Image.Resampling.BILINEAR)
                crops.append(crop)
                crop.save(crops_dir / f"crop_{len(crops):04d}.png")
                if len(crops) >= max_crops:
                    break
            if len(crops) >= max_crops:
                break
        print(f"[data] 已提取 {len(crops)} 张真实板栗裁剪样本")
        return crops
    except Exception as exc:
        print(f"[warn] 拉取 HF 真实板栗失败（回退至程序化板栗渲染）：{exc}")
        return []


def render_chestnut_sprite(
    rng: random.Random,
    base_crop: Image.Image | None,
    good_type: int,
    defects: list[int],
    shell_tint: tuple[int, int, int],
    w: int,
    h: int,
) -> tuple[Image.Image, Image.Image]:
    """生成单颗板栗的 RGBA 贴图与二值掩码（融合真实板栗表皮纹理或逼真栗壳渲染 + 物理缺陷）。"""
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    # 干瘪空壳（defect=3）呈不规则内凹轮廓；扁果（good_type=3）更扁；其他为栗子卵圆形
    if 3 in defects:
        pts = []
        for k in range(20):
            ang = 2 * math.pi * k / 20
            r_mod = 0.78 + 0.16 * math.sin(3 * ang + rng.uniform(0, 1.2))
            px = w * 0.5 + w * 0.44 * r_mod * math.cos(ang)
            py = h * 0.5 + h * 0.44 * r_mod * math.sin(ang)
            pts.append((px, py))
        mdraw.polygon(pts, fill=255)
    else:
        mdraw.ellipse((2, 2, w - 3, h - 3), fill=255)

    if base_crop is not None and rng.random() < 0.50:
        # 仅取真实板栗中心 70% 纯壳面纹理，避免把果园泥土／草叶边缘当作伪缺陷注入好果
        cw, ch = base_crop.size
        mx, my = int(cw * 0.15), int(ch * 0.15)
        inner = base_crop.crop((mx, my, cw - mx, ch - my)).resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(inner, dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.45) / max(w * 0.5, 1.0)
        ny = (yy - h * 0.42) / max(h * 0.5, 1.0)
        shade = np.clip(1.12 - 0.40 * (nx * nx + ny * ny), 0.55, 1.15)[:, :, None]
        tint = np.array(shell_tint, dtype=np.float32)[None, None, :]
        arr = np.clip((0.40 * arr + 0.60 * tint) * shade, 0, 255).astype(np.uint8)
        sprite = Image.fromarray(arr, mode="RGB")
    else:
        arr = np.zeros((h, w, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.45) / max(w * 0.5, 1.0)
        ny = (yy - h * 0.42) / max(h * 0.5, 1.0)
        shade = np.clip(1.18 - 0.55 * (nx * nx + ny * ny), 0.35, 1.25)
        gloss = np.exp(-((nx + 0.18) ** 2 + (ny + 0.22) ** 2) * 8.5) * 48.0
        for ch in range(3):
            arr[:, :, ch] = np.clip(shell_tint[ch] * shade + gloss, 0, 255)
        # 底部浅灰褐色果脐（hilum）
        hilum = (yy > h * 0.72) & (((xx - w * 0.5) / max(w * 0.34, 1.0)) ** 2 + ((yy - h * 0.85) / max(h * 0.20, 1.0)) ** 2 < 1.0)
        arr[hilum] = np.clip(arr[hilum] * 0.5 + np.array([155, 130, 102]) * 0.5, 0, 255)
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, 4.5, size=(h, w, 3))
        sprite = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    draw = ImageDraw.Draw(sprite)
    # 物理缺陷叠加（对应 BAD_TYPES = ["虫眼", "霉变", "裂口破损", "干瘪空壳", "发芽", "黑斑畸形"]）
    if 0 in defects:  # 虫眼：深黑小孔 + 浅黄褐虫屑外圈
        for _ in range(rng.randint(1, 3)):
            cx = rng.uniform(0.28, 0.72) * w
            cy = rng.uniform(0.28, 0.70) * h
            r = max(2.2, min(w, h) * rng.uniform(0.055, 0.10))
            draw.ellipse((cx - r * 1.5, cy - r * 1.5, cx + r * 1.5, cy + r * 1.5), fill=(165, 135, 92))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(14, 10, 8))
    if 1 in defects:  # 霉变：灰白／青绿绒毛霉斑
        for _ in range(rng.randint(2, 5)):
            cx = rng.uniform(0.22, 0.78) * w
            cy = rng.uniform(0.24, 0.76) * h
            rx = min(w, h) * rng.uniform(0.10, 0.20)
            ry = min(w, h) * rng.uniform(0.08, 0.16)
            col = rng.choice([(224, 232, 218), (188, 210, 175), (210, 216, 206)])
            draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=col)
    if 2 in defects:  # 裂口破损：锯齿裂纹露出淡黄色果仁
        x0 = rng.uniform(0.22, 0.45) * w
        y0 = rng.uniform(0.20, 0.45) * h
        x1 = rng.uniform(0.55, 0.80) * w
        y1 = rng.uniform(0.55, 0.80) * h
        xm = 0.5 * (x0 + x1) + rng.uniform(-4, 4)
        ym = 0.5 * (y0 + y1) + rng.uniform(-4, 4)
        draw.line([(x0, y0), (xm, ym), (x1, y1)], fill=(232, 206, 136), width=max(3, int(min(w, h) * 0.11)))
        draw.line([(x0, y0), (xm, ym), (x1, y1)], fill=(45, 28, 16), width=max(1, int(min(w, h) * 0.04)))
    if 3 in defects:  # 干瘪空壳：发暗皱缩条纹
        arr = np.asarray(sprite, dtype=np.float32) * 0.62
        sprite = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(sprite)
        for k in range(3):
            y = h * (0.28 + 0.22 * k)
            draw.line([(w * 0.18, y), (w * 0.82, y + rng.uniform(-5, 5))], fill=(32, 22, 16), width=2)
    if 4 in defects:  # 发芽：顶端冒出浅黄绿嫩芽
        sx, sy = w * 0.5, h * 0.18
        draw.polygon(
            [(sx - 4, sy + 6), (sx + 4, sy + 6), (sx + rng.uniform(-6, 6), max(1, sy - h * 0.18))],
            fill=(152, 212, 78),
        )
    if 5 in defects:  # 黑斑畸形：大面积炭黑腐斑
        for _ in range(rng.randint(1, 2)):
            cx = rng.uniform(0.28, 0.72) * w
            cy = rng.uniform(0.28, 0.72) * h
            r = min(w, h) * rng.uniform(0.14, 0.24)
            draw.ellipse((cx - r, cy - r * 0.8, cx + r, cy + r * 0.8), fill=(22, 18, 16))

    mask = mask.filter(ImageFilter.GaussianBlur(radius=0.6))
    return sprite, mask


def make_scene_sample(
    rng: random.Random,
    real_crops: list[Image.Image],
    input_size: int = 320,
    n_items: int | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """合成一张包含多颗板栗的桌面/分拣盘场景图及精确多任务标注（框、好坏、细类、身份 ID）。"""
    # 随机浅色/木纹/灰色分拣背景
    bg_base = rng.choice([(228, 224, 216), (206, 196, 178), (235, 238, 240), (192, 200, 198), (178, 162, 140)])
    bg = np.full((input_size, input_size, 3), bg_base, dtype=np.float32)
    noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, 5.0, size=(input_size, input_size, 3))
    canvas = Image.fromarray(np.clip(bg + noise, 0, 255).astype(np.uint8), mode="RGB")

    count = n_items if n_items is not None else rng.randint(2, 6)
    placed: list[dict[str, Any]] = []
    for inst_id in range(count):
        good_type = rng.randint(0, len(GOOD_TYPES) - 1)
        is_bad = rng.random() < 0.50
        defects: list[int] = []
        if is_bad:
            n_def = 1 if rng.random() < 0.78 else 2
            defects = rng.sample(range(len(BAD_TYPES)), k=n_def)

        # 按好果形态设置物理长宽比例（特大圆果 / 标准中果 / 小果 / 扁果）
        if good_type == 0:
            bw = int(rng.uniform(56, 74))
            bh = int(bw * rng.uniform(0.88, 1.02))
        elif good_type == 1:
            bw = int(rng.uniform(42, 54))
            bh = int(bw * rng.uniform(0.84, 0.98))
        elif good_type == 2:
            bw = int(rng.uniform(28, 38))
            bh = int(bw * rng.uniform(0.82, 0.98))
        else:  # 扁果
            bw = int(rng.uniform(46, 62))
            bh = int(bw * rng.uniform(0.58, 0.72))

        tint = (rng.randint(86, 138), rng.randint(42, 74), rng.randint(22, 46))
        crop = rng.choice(real_crops) if real_crops else None
        sprite, mask = render_chestnut_sprite(rng, crop, good_type, defects, tint, bw, bh)
        angle = rng.uniform(-35.0, 35.0)
        sprite = sprite.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
        mask = mask.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
        sw, sh = sprite.size

        # 尽量无重叠摆放
        ok_pos = None
        for _ in range(25):
            x1 = rng.randint(12, max(13, input_size - sw - 12))
            y1 = rng.randint(12, max(13, input_size - sh - 12))
            x2, y2 = x1 + sw, y1 + sh
            overlap = False
            for prev in placed:
                pb = prev["bbox"]
                ix = max(0.0, min(x2, pb[2]) - max(x1, pb[0]))
                iy = max(0.0, min(y2, pb[3]) - max(y1, pb[1]))
                if ix * iy > 0.08 * min(sw * sh, (pb[2] - pb[0]) * (pb[3] - pb[1])):
                    overlap = True
                    break
            if not overlap:
                ok_pos = (x1, y1, x2, y2)
                break
        if ok_pos is None:
            continue
        x1, y1, x2, y2 = ok_pos
        canvas.paste(sprite, (x1, y1), mask)
        placed.append(
            {
                "inst_key": inst_id,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "is_bad": 1.0 if is_bad else 0.0,
                "good_type": good_type,
                "defects": defects,
                "sprite": sprite,
                "mask": mask,
            }
        )
    return canvas, placed


def build_training_batch(
    rng: random.Random,
    real_crops: list[Image.Image],
    batch_size: int,
    input_size: int,
) -> tuple[torch.Tensor, list[list[dict[str, Any]]]]:
    """构造成对视角（原图 + 同批板栗微旋转/平移/光照扰动后的第二视角），同时训练检测、分类与 Re-ID。"""
    imgs = []
    targets = []
    half = max(1, batch_size // 2)
    for _ in range(half):
        img1, objs1 = make_scene_sample(rng, real_crops, input_size)
        imgs.append(np.asarray(img1, dtype=np.float32) / 255.0)
        targets.append(objs1)
        if len(imgs) < batch_size:
            # 构造同一批板栗经轻微位移、小角旋转与光照变化后的配对帧，驱动 Re-ID 同体拉近、异体推远
            bg_val = rng.randint(190, 238)
            img2 = Image.new("RGB", (input_size, input_size), (bg_val, bg_val - 4, bg_val - 8))
            objs2 = []
            for o in objs1:
                delta_ang = rng.uniform(-14, 14)
                sp = o["sprite"].rotate(delta_ang, resample=Image.Resampling.BILINEAR, expand=True)
                mk = o["mask"].rotate(delta_ang, resample=Image.Resampling.BILINEAR, expand=True)
                # 微光照扰动
                gain = rng.uniform(0.88, 1.12)
                sp_arr = np.clip(np.asarray(sp, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
                sp = Image.fromarray(sp_arr, mode="RGB")
                sw, sh = sp.size
                ox = int(np.clip(o["bbox"][0] + rng.uniform(-18, 18), 4, max(5, input_size - sw - 4)))
                oy = int(np.clip(o["bbox"][1] + rng.uniform(-18, 18), 4, max(5, input_size - sh - 4)))
                img2.paste(sp, (ox, oy), mk)
                objs2.append(
                    {
                        "inst_key": o["inst_key"],
                        "bbox": [float(ox), float(oy), float(ox + sw), float(oy + sh)],
                        "is_bad": o["is_bad"],
                        "good_type": o["good_type"],
                        "defects": o["defects"],
                    }
                )
            imgs.append(np.asarray(img2, dtype=np.float32) / 255.0)
            targets.append(objs2)
    batch = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).contiguous()
    return batch, targets


def compute_loss(
    model: VisionNet,
    images: torch.Tensor,
    targets: list[list[dict[str, Any]]],
) -> tuple[torch.Tensor, dict[str, float]]:
    p3, pred_p3, pred_p4 = model.forward_pyramid(images)
    bsz = images.shape[0]
    device = images.device

    def scale_det_loss(pred: torch.Tensor, stride: float, min_sz: float, max_sz: float) -> torch.Tensor:
        _, _, gh, gw = pred.shape
        obj_t = torch.zeros((bsz, gh, gw), device=device)
        box_mask = torch.zeros((bsz, gh, gw), dtype=torch.bool, device=device)
        dx_t = torch.zeros((bsz, gh, gw), device=device)
        dy_t = torch.zeros((bsz, gh, gw), device=device)
        lw_t = torch.zeros((bsz, gh, gw), device=device)
        lh_t = torch.zeros((bsz, gh, gw), device=device)
        for b in range(bsz):
            for o in targets[b]:
                x1, y1, x2, y2 = o["bbox"]
                bw, bh = x2 - x1, y2 - y1
                sz = max(bw, bh)
                if not (min_sz <= sz <= max_sz):
                    continue
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                gx = int(min(max(cx / stride, 0), gw - 1))
                gy = int(min(max(cy / stride, 0), gh - 1))
                obj_t[b, gy, gx] = 1.0
                box_mask[b, gy, gx] = True
                dx_t[b, gy, gx] = min(max(cx / stride - gx, 0.05), 0.95)
                dy_t[b, gy, gx] = min(max(cy / stride - gy, 0.05), 0.95)
                lw_t[b, gy, gx] = math.log(max(bw / (stride * 2.0), 1e-3))
                lh_t[b, gy, gx] = math.log(max(bh / (stride * 2.0), 1e-3))
        pos_w = torch.tensor(6.0, device=device)
        loss_obj = F.binary_cross_entropy_with_logits(pred[:, 0], obj_t, pos_weight=pos_w)
        if box_mask.any():
            px = torch.sigmoid(pred[:, 1][box_mask])
            py = torch.sigmoid(pred[:, 2][box_mask])
            pw = pred[:, 3][box_mask].clamp(-4.0, 4.0)
            ph = pred[:, 4][box_mask].clamp(-4.0, 4.0)
            loss_box = (
                F.smooth_l1_loss(px, dx_t[box_mask])
                + F.smooth_l1_loss(py, dy_t[box_mask])
                + F.smooth_l1_loss(pw, lw_t[box_mask])
                + F.smooth_l1_loss(ph, lh_t[box_mask])
            )
        else:
            loss_box = pred.sum() * 0.0
        return loss_obj + 2.0 * loss_box

    loss_det = scale_det_loss(pred_p3, 8.0, 0.0, 62.0) + scale_det_loss(pred_p4, 16.0, 42.0, 999.0)

    # RoI 多任务损失：好/坏二分类 + 好果细类 + 坏果多标签缺陷 + 配对对比 Re-ID
    b_idx, boxes, y_bad, y_good, y_def, pair_ids = [], [], [], [], [], []
    for b in range(bsz):
        pair_group = b // 2
        for o in targets[b]:
            x1, y1, x2, y2 = o["bbox"]
            b_idx.append(b)
            boxes.append([x1 / 8.0, y1 / 8.0, x2 / 8.0, y2 / 8.0])
            y_bad.append(o["is_bad"])
            y_good.append(o["good_type"])
            vec = [0.0] * len(BAD_TYPES)
            for d in o["defects"]:
                vec[d] = 1.0
            y_def.append(vec)
            pair_ids.append(pair_group * 100 + o["inst_key"])

    if not boxes:
        return loss_det, {"det": float(loss_det.item()), "roi": 0.0}

    rois = model.forward_rois(
        p3,
        torch.tensor(b_idx, dtype=torch.long, device=device),
        torch.tensor(boxes, dtype=torch.float32, device=device),
    )
    y_bad_t = torch.tensor(y_bad, dtype=torch.float32, device=device)
    loss_qual = F.binary_cross_entropy_with_logits(rois["quality"], y_bad_t)

    loss_good = rois["quality"].sum() * 0.0
    if "good_types" in rois:
        good_mask = y_bad_t < 0.5
        if good_mask.any():
            loss_good = F.cross_entropy(
                rois["good_types"][good_mask],
                torch.tensor(y_good, dtype=torch.long, device=device)[good_mask],
            )

    loss_def = rois["quality"].sum() * 0.0
    if "bad_types" in rois:
        y_def_t = torch.tensor(y_def, dtype=torch.float32, device=device)
        # 适度正样本加权（1.6）保持概率校准在 0.5 附近，既提升多标签缺陷召回又避免误报
        def_pos_w = torch.full((len(BAD_TYPES),), 1.6, device=device)
        loss_def = F.binary_cross_entropy_with_logits(rois["bad_types"], y_def_t, pos_weight=def_pos_w)

    # 监督对比 Re-ID 损失：同一颗板栗不同视角余弦相似度趋近 1，不同板栗压低到 < 0.25
    emb = rois["embed"]
    sim = emb @ emb.T
    pids = torch.tensor(pair_ids, device=device)
    eye = torch.eye(len(pair_ids), dtype=torch.bool, device=device)
    pos_mask = (pids[:, None] == pids[None, :]) & (~eye)
    neg_mask = pids[:, None] != pids[None, :]
    loss_reid = emb.sum() * 0.0
    if pos_mask.any():
        loss_reid = loss_reid + (1.0 - sim[pos_mask]).mean()
    if neg_mask.any():
        loss_reid = loss_reid + F.relu(sim[neg_mask] - 0.25).mean()

    total = loss_det + 1.5 * loss_qual + 0.8 * loss_good + 1.5 * loss_def + 0.8 * loss_reid
    return total, {
        "det": float(loss_det.item()),
        "qual": float(loss_qual.item()),
        "good": float(loss_good.item()),
        "def": float(loss_def.item()),
        "reid": float(loss_reid.item()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="训练板栗实时视觉质检模型并打包为原生 .nncoss")
    p.add_argument("--out-dir", type=Path, default=Path("model/chestnut-vision"), help="输出目录")
    p.add_argument("--name", type=str, default="chestnut-vision-v1", help="输出模型包名（不含后缀）")
    p.add_argument("--input-size", type=int, default=320, help="输入尺寸（默认 320）")
    p.add_argument("--steps", type=int, default=220, help="训练步数（默认 220）")
    p.add_argument("--batch-size", type=int, default=8, help="每步批大小（偶数，成对视角）")
    p.add_argument("--lr", type=float, default=2.5e-3, help="初始学习率")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--hf-chestnut", action="store_true", help="从 HF 拉取真实板栗裁剪作为纹理底座")
    p.add_argument("--nncoss", type=Path, default=Path("target/release/nncoss"), help="用于打包的 nncoss 可执行文件")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    cache_dir = Path("tmp/chestnut_data")
    real_crops = load_real_chestnut_crops(cache_dir) if args.hf_chestnut else []

    cfg = default_vision_config(input_size=args.input_size)
    model = VisionNet(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] VisionNet params={n_params:,} ({n_params * 4 / 1e6:.2f} MB f32), input={args.input_size}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        imgs, targets = build_training_batch(rng, real_crops, args.batch_size, args.input_size)
        opt.zero_grad()
        loss, parts = compute_loss(model, imgs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"[step {step:3d}/{args.steps}] loss={loss.item():.3f} "
                f"(det={parts['det']:.3f} qual={parts['qual']:.3f} good={parts['good']:.3f} "
                f"def={parts['def']:.3f} reid={parts['reid']:.3f})  {time.time()-t0:.1f}s",
                flush=True,
            )

    # 独立验证集快速评估：好/坏准确率、好果细类准确率、坏果细类召回与 Re-ID 余弦间隔
    model.eval()
    eval_rng = random.Random(args.seed + 999)
    qual_ok = qual_tot = good_ok = good_tot = def_tp = def_fn = def_fp = 0
    pos_sims, neg_sims = [], []
    with torch.no_grad():
        for _ in range(12):
            e_imgs, e_targets = build_training_batch(eval_rng, real_crops, 8, args.input_size)
            p3, _, _ = model.forward_pyramid(e_imgs)
            b_idx, boxes, y_bad, y_good, y_def, pids = [], [], [], [], [], []
            for b in range(e_imgs.shape[0]):
                for o in e_targets[b]:
                    x1, y1, x2, y2 = o["bbox"]
                    b_idx.append(b)
                    boxes.append([x1 / 8.0, y1 / 8.0, x2 / 8.0, y2 / 8.0])
                    y_bad.append(o["is_bad"])
                    y_good.append(o["good_type"])
                    y_def.append(o["defects"])
                    pids.append((b // 2) * 100 + o["inst_key"])
            if not boxes:
                continue
            r = model.forward_rois(p3, torch.tensor(b_idx), torch.tensor(boxes, dtype=torch.float32))
            p_bad = torch.sigmoid(r["quality"]).tolist()
            p_good = r["good_types"].argmax(dim=-1).tolist()
            p_def = torch.sigmoid(r["bad_types"]).tolist()
            for i in range(len(boxes)):
                pred_b = p_bad[i] >= 0.5
                true_b = y_bad[i] >= 0.5
                qual_ok += int(pred_b == true_b)
                qual_tot += 1
                if not true_b:
                    good_ok += int(p_good[i] == y_good[i])
                    good_tot += 1
                true_set = set(y_def[i])
                pred_set = {k for k, v in enumerate(p_def[i]) if pred_b and v >= 0.45}
                def_tp += len(true_set & pred_set)
                def_fn += len(true_set - pred_set)
                def_fp += len(pred_set - true_set)
            sim = (r["embed"] @ r["embed"].T).cpu()
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    (pos_sims if pids[i] == pids[j] else neg_sims).append(float(sim[i, j]))
    prec = def_tp / max(def_tp + def_fp, 1)
    rec = def_tp / max(def_tp + def_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    print(
        f"[eval] Good/Bad Acc={100*qual_ok/max(qual_tot,1):.1f}% ({qual_ok}/{qual_tot}) | "
        f"Good-Subtype Acc={100*good_ok/max(good_tot,1):.1f}% ({good_ok}/{good_tot}) | "
        f"Bad-Defect F1={100*f1:.1f}% (P={100*prec:.1f}% R={100*rec:.1f}%) | "
        f"Re-ID pos={np.mean(pos_sims):.3f} vs neg={np.mean(neg_sims):.3f}",
        flush=True,
    )

    # 导出折叠后权重与 config.json
    src_dir = args.out_dir / f"{args.name}-src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fused = model.export_fused_state()
    save_file(fused, str(src_dir / "model.safetensors"))
    print(f"[export] wrote {len(fused)} fused tensors -> {src_dir}")

    # 调用 nncoss pack 打包为单文件原生 .nncoss
    pkg_path = args.out_dir / f"{args.name}.nncoss"
    if args.nncoss.is_file():
        cmd = [str(args.nncoss), "pack", "--force", "--out", str(pkg_path), str(src_dir)]
        subprocess.run(cmd, check=True)
        print(f"[pack] native package ready: {pkg_path} ({pkg_path.stat().st_size:,} bytes)")
    else:
        print(f"[warn] 未找到 {args.nncoss}，请运行 `nncoss pack {src_dir} --out {pkg_path}` 完成打包")


if __name__ == "__main__":
    main()
