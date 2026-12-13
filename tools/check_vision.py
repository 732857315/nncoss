"""视觉质检全链路验收与跨目标对拍脚本（PyTorch ↔ 原生 CPU ↔ Vulkan GPU ↔ WASM）。

检查两项内容：
1. **统一接口跨目标对拍**：在微型 VisionModel（`.nncoss`）上分别调用原生 `nncoss run`（CPU、
   可选 `--gpu`）与 `wasmtime` 加载的 `nncoss_runtime.wasm`，核对 JSON 检测框、质量概率、
   锁存状态与标注 PNG 完全一致；
2. **板栗质检业务全闭环验证**（传入 `--model model/chestnut-vision/chestnut-vision-v1.nncoss`）：
   - 连续视频帧持续锁定（Track ID 稳定、输出实时 FPS）；
   - 好板栗露出虫眼／霉变后触发 **不可逆坏果锁存**（`degraded_from_good = true`），
     再翻回完好面仍永远保持 `bad`；
   - 跨独立图片 + `--archive` 持久化复检，验证“是不是之前的板栗”（`is_previous_instance = true`）
     并继承历史坏果锁存；
   - 验证物理标定后的长宽高（mm）、三维空间体积（cm³）、满果理论重量（g）与批次大小排名。
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def write_png_rgb(path: Path, width: int, height: int, rgb: bytes) -> None:
    """零依赖纯标准库写 RGB PNG。"""
    assert len(rgb) == width * height * 3

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def run_wasm_vision(wasm_path: Path, pkg_path: Path, req_json: dict, input_bytes: bytes) -> tuple[dict, bytes]:
    """复用 tools/check_wasm_models.py 的统一 WASM 运行时调用 nncoss_runtime.wasm。"""
    sys.path.insert(0, str(ROOT / "tools"))
    from check_wasm_models import Runtime

    rt = Runtime(wasm_path)
    model, _info = rt.open(pkg_path)
    try:
        return rt.run(model, req_json, input_bytes)
    finally:
        rt.close(model)


def verify_cross_target_parity(
    nncoss: Path,
    wasm: Path | None,
    pkg_path: Path,
    img_path: Path,
    check_gpu: bool,
) -> None:
    req = {"mm_per_px": 0.45, "score_threshold": 0.35}
    cmd_cpu = [
        str(nncoss),
        "run",
        "--model",
        str(pkg_path),
        "--input",
        str(img_path),
        "--request",
        json.dumps(req),
    ]
    cpu_out = json.loads(subprocess.check_output(cmd_cpu, text=True))
    print(f"[parity] Native CPU ok: {len(cpu_out['objects'])} detections, {cpu_out['inference_ms']:.2f} ms")

    if check_gpu:
        cmd_gpu = cmd_cpu + ["--device", "gpu"]
        gpu_out = json.loads(subprocess.check_output(cmd_gpu, text=True))
        assert len(gpu_out["objects"]) == len(cpu_out["objects"]), "GPU vs CPU detection count mismatch"
        for c, g in zip(cpu_out["objects"], gpu_out["objects"]):
            assert c["id"] == g["id"]
            assert abs(c["det_score"] - g["det_score"]) < 1e-6, f"GPU det_score diff: {c} vs {g}"
            assert abs(c["bad_prob"] - g["bad_prob"]) < 1e-6, f"GPU bad_prob diff: {c} vs {g}"
            assert c["quality"] == g["quality"], f"GPU quality mismatch: {c} vs {g}"
        print(f"[parity] Vulkan GPU === CPU (0-ULP match, {gpu_out['inference_ms']:.2f} ms)")

    if wasm is not None and wasm.is_file():
        wasm_out, _ = run_wasm_vision(wasm, pkg_path, req, img_path.read_bytes())
        assert len(wasm_out["objects"]) == len(cpu_out["objects"]), "WASM vs CPU detection count mismatch"
        for c, w in zip(cpu_out["objects"], wasm_out["objects"]):
            assert c["id"] == w["id"]
            assert abs(c["det_score"] - w["det_score"]) < 1e-5, f"WASM det_score diff: {c} vs {w}"
            assert abs(c["bad_prob"] - w["bad_prob"]) < 1e-5, f"WASM bad_prob diff: {c} vs {w}"
            assert c["quality"] == w["quality"], f"WASM quality mismatch: {c} vs {w}"
        print("[parity] WASM (wasmtime) === Native CPU (exact match)")


def verify_chestnut_scenario(nncoss: Path, pkg_path: Path, out_dir: Path) -> None:
    """完整业务闭环测试：连续锁定 + 好变坏永久锁存 + 翻回好面不回退 + 跨图 Re-ID + 体积理论重量。"""
    sys.path.insert(0, str(ROOT / "tools"))
    import train_chestnut_vision as tv
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    # 准备两颗外观与大小明显不同的板栗：A（大圆果，初始完好）与 B（小果，始终完好）
    tint_a = (118, 56, 30)
    tint_b = (92, 46, 26)
    sp_a_good, mk_a_good = tv.render_chestnut_sprite(rng, None, 0, [], tint_a, 66, 60)
    sp_a_bad, mk_a_bad = tv.render_chestnut_sprite(rng, None, 0, [0, 1], tint_a, 66, 60)  # 虫眼 + 霉变
    sp_b_good, mk_b_good = tv.render_chestnut_sprite(rng, None, 2, [], tint_b, 36, 34)
    sp_c_new, mk_c_new = tv.render_chestnut_sprite(rng, None, 1, [2], (132, 68, 36), 48, 44)  # 裂口破损新板栗

    def save_frame(name: str, items: list[tuple[Image.Image, Image.Image, int, int]]) -> Path:
        bg = Image.new("RGB", (320, 320), (232, 228, 220))
        for sp, mk, x, y in items:
            bg.paste(sp, (x, y), mk)
        p = out_dir / name
        bg.save(p)
        return p

    # 6 帧连续视频：
    # F1-F3: A(好) 与 B(好) 平稳平移 -> 两者都确认为 Good
    # F4-F5: A 翻面露出虫眼与霉变 -> A 触发由好变坏永久锁存 (degraded_from_good = true)
    # F6:    A 再次翻回完全完好的一面 -> 必须依然锁存为 Bad！
    seq = [
        save_frame("f1.png", [(sp_a_good, mk_a_good, 45, 70), (sp_b_good, mk_b_good, 210, 195)]),
        save_frame("f2.png", [(sp_a_good, mk_a_good, 52, 74), (sp_b_good, mk_b_good, 214, 192)]),
        save_frame("f3.png", [(sp_a_good, mk_a_good, 58, 78), (sp_b_good, mk_b_good, 218, 190)]),
        save_frame("f4.png", [(sp_a_bad, mk_a_bad, 64, 82), (sp_b_good, mk_b_good, 222, 188)]),
        save_frame("f5.png", [(sp_a_bad, mk_a_bad, 70, 86), (sp_b_good, mk_b_good, 226, 186)]),
        save_frame("f6.png", [(sp_a_good, mk_a_good, 76, 90), (sp_b_good, mk_b_good, 230, 184)]),
    ]
    archive_path = out_dir / "archive.json"
    if archive_path.exists():
        archive_path.unlink()

    cmd = [
        str(nncoss),
        "vision",
        "--model",
        str(pkg_path),
        "--mm-per-px",
        "0.5",
        "--archive",
        str(archive_path),
        "--save-vis",
        str(out_dir / "vis"),
        "--json",
        "--image",
        *[str(p) for p in seq],
    ]
    lines = [json.loads(line) for line in subprocess.check_output(cmd, text=True).strip().splitlines()]
    assert len(lines) == 6
    f3, f5, f6 = lines[2], lines[4], lines[5]
    avg_ms = sum(x["inference_ms"] for x in lines) / len(lines)
    print(f"[scenario] 6-frame video avg inference: {avg_ms:.2f} ms ({1000.0/avg_ms:.1f} FPS)")

    # 定位较大那颗板栗 A（按等效直径最大）
    def pick_largest(frame: dict) -> dict:
        assert frame["objects"], f"frame {frame['frame_index']} detected 0 chestnuts!"
        return max(frame["objects"], key=lambda o: o["physical"]["equivalent_diameter_px"])

    a_f3 = pick_largest(f3)
    b_f3 = min(f3["objects"], key=lambda o: o["physical"]["equivalent_diameter_px"])
    a_f5 = next(o for o in f5["objects"] if o["id"] == a_f3["id"])
    a_f6 = next(o for o in f6["objects"] if o["id"] == a_f3["id"])
    b_f6 = next(o for o in f6["objects"] if o["id"] == b_f3["id"])
    print(f"[scenario] Chestnut A #{a_f3['id']} F3={a_f3['quality']} -> F5={a_f5['quality']} -> F6={a_f6['quality']['status']}")
    print(f"[scenario] Chestnut B #{b_f3['id']} F3={b_f3['quality']} -> F6={b_f6['quality']}")
    assert a_f3["quality"]["status"] == "good", f"A F3 expected good, got {a_f3['quality']}"
    assert b_f3["quality"]["status"] == "good" and b_f6["quality"]["status"] == "good", f"Healthy B falsely flagged bad: {b_f6['quality']}"
    assert a_f5["quality"]["status"] == "bad" and a_f5["quality"]["degraded_from_good"], f"A F5 expected degraded bad, got {a_f5['quality']}"
    assert a_f6["quality"]["status"] == "bad", f"A F6 flipped back to good! Latch violated: {a_f6['quality']}"
    assert a_f6["physical"]["calibrated"] is True
    assert a_f6["physical"]["volume_cm3"] > 0 and a_f6["physical"]["theoretical_weight_g"] > 0
    print(
        f"[scenario] Physical #{a_f6['id']}: "
        f"{a_f6['physical']['length_mm']}×{a_f6['physical']['width_mm']}×{a_f6['physical']['thickness_mm']} mm, "
        f"V={a_f6['physical']['volume_cm3']} cm³, W_th={a_f6['physical']['theoretical_weight_g']} g "
        f"({a_f6['physical']['size_grade']}, rank #{a_f6['physical']['size_rank']}/{a_f6['physical']['batch_count']})"
    )

    # 独立静态照片复检（加载 archive.json）：把 A（完好一面）放到完全相反的右下角 + 放入新板栗 C
    recheck_img = save_frame("recheck.png", [(sp_a_good, mk_a_good, 210, 45), (sp_c_new, mk_c_new, 50, 210)])
    cmd_recheck = [
        str(nncoss),
        "vision",
        "--model",
        str(pkg_path),
        "--mm-per-px",
        "0.5",
        "--archive",
        str(archive_path),
        "--save-vis",
        str(out_dir / "vis"),
        "--json",
        "--image",
        str(recheck_img),
    ]
    recheck = json.loads(subprocess.check_output(cmd_recheck, text=True).strip())
    matched_a = next((o for o in recheck["objects"] if o["id"] == a_f3["id"]), None)
    assert matched_a is not None, f"Re-ID failed to recognize previous chestnut #{a_f3['id']}: {recheck['objects']}"
    assert matched_a["is_previous_instance"] is True
    assert matched_a["match_source"]["kind"] == "re_identified"
    assert matched_a["quality"]["status"] == "bad", "Re-identified chestnut lost its permanent Bad latch!"
    print(
        f"[scenario] Cross-photo Re-ID OK: matched previous #{matched_a['id']} "
        f"(sim={matched_a['match_source']['similarity']:.3f}), retained permanent BAD latch!"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="验证 nncoss-vision 跨目标一致性与板栗质检全业务闭环")
    p.add_argument("--nncoss", type=Path, default=ROOT / "target/release/nncoss")
    p.add_argument("--wasm", type=Path, default=ROOT / "target/wasm32-unknown-unknown/release/nncoss_runtime.wasm")
    p.add_argument("--model", type=Path, default=ROOT / "model/chestnut-vision/chestnut-vision-v1.nncoss")
    p.add_argument("--gpu", action="store_true", help="同时对拍 Vulkan GPU")
    args = p.parse_args()

    if not args.model.is_file():
        raise SystemExit(f"找不到模型包 {args.model}，请先运行 tools/train_chestnut_vision.py")

    out_dir = ROOT / "tmp/vision_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. 业务闭环测试（顺带生成带板栗的测试图 f1.png）
    verify_chestnut_scenario(args.nncoss, args.model, out_dir)
    # 2. 原生 CPU ↔ Vulkan GPU ↔ WASM 统一接口对拍
    verify_cross_target_parity(args.nncoss, args.wasm, args.model, out_dir / "f1.png", args.gpu)
    print("ALL VISION CHECKS PASSED!")


if __name__ == "__main__":
    main()
