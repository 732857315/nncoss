"""实时摄像头／视频文件／图片目录推流助手：向 `nncoss vision --stream-rgb` 管道输送 RGB24 帧。

所有神经网络推理、追踪锁定、Re-ID 复检、不可逆坏果锁存、体积重量计算与画面标注均由 Rust 侧
`nncoss vision` 完成；本脚本只负责采集本机摄像头或读取视频帧并送入标准输入。

用法示例：
  # 1. 打开本机摄像头 0，开启浏览器/VLC 零 JS 实时监控 http://127.0.0.1:8766/stream.mjpg
  python3 tools/vision_camera.py --camera 0 --model model/chestnut-vision/chestnut-vision-v1.nncoss \\
    --mm-per-px 0.12 --serve 127.0.0.1:8766

  # 2. 对已有板栗视频文件做实时追踪与不可逆坏果锁存，并保存档案与标注帧
  python3 tools/vision_camera.py --video chestnuts.mp4 --model model/chestnut-vision/chestnut-vision-v1.nncoss \\
    --archive tmp/chestnut_archive.json --save-vis tmp/vis_out
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="向 nncoss vision 推送摄像头或视频 RGB24 帧流")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, help="本机摄像头编号（通常为 0）")
    src.add_argument("--video", type=Path, help="本地视频文件路径（mp4/mov/avi 等）")
    src.add_argument("--image-dir", type=Path, help="按文件名顺序循环推送目录中的图片")
    p.add_argument("--model", type=Path, required=True, help="视觉模型包（.nncoss）或目录")
    p.add_argument("--nncoss", type=Path, default=Path("target/release/nncoss"), help="nncoss 可执行文件路径")
    p.add_argument("--width", type=int, default=640, help="推流宽度（默认 640）")
    p.add_argument("--height", type=int, default=480, help="推流高度（默认 480）")
    p.add_argument("--fps", type=float, default=20.0, help="最大推流帧率（默认 20 FPS）")
    p.add_argument("--gpu", action="store_true", help="使用 Vulkan GPU 运行推理")
    p.add_argument("--score", type=float, default=None, help="覆盖检测置信度阈值")
    p.add_argument("--mm-per-px", type=float, default=None, help="尺度标定：每像素毫米数")
    p.add_argument("--ref-mm", type=float, default=None, help="参照物物理尺寸（mm）")
    p.add_argument("--ref-px", type=float, default=None, help="参照物像素尺寸（px）")
    p.add_argument("--archive", type=Path, default=None, help="持久板栗身份与坏果锁存档案 JSON")
    p.add_argument("--save-vis", type=Path, default=None, help="保存标注 PNG 的目录")
    p.add_argument("--serve", type=str, default="127.0.0.1:8766", help="实时 MJPEG 监控地址（空字符串关闭）")
    p.add_argument("--json", action="store_true", help="以 JSONL 输出每帧结果")
    return p.parse_args()


def build_nncoss_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        str(args.nncoss),
        "vision",
        "--model",
        str(args.model),
        "--stream-rgb",
        f"{args.width}x{args.height}",
    ]
    if args.gpu:
        cmd.append("--gpu")
    if args.score is not None:
        cmd += ["--score", str(args.score)]
    if args.mm_per_px is not None:
        cmd += ["--mm-per-px", str(args.mm_per_px)]
    elif args.ref_mm is not None and args.ref_px is not None:
        cmd += ["--ref-mm", str(args.ref_mm), "--ref-px", str(args.ref_px)]
    if args.archive is not None:
        cmd += ["--archive", str(args.archive)]
    if args.save_vis is not None:
        cmd += ["--save-vis", str(args.save_vis)]
    if args.serve:
        cmd += ["--serve", args.serve]
    if args.json:
        cmd.append("--json")
    return cmd


def stream_from_opencv(args: argparse.Namespace, proc: subprocess.Popen[bytes]) -> None:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "读取摄像头或视频文件需要 opencv-python：请运行 `pip install opencv-python` 或改用 `--image-dir`"
        ) from exc

    cap = cv2.VideoCapture(args.camera if args.camera is not None else str(args.video))
    if not cap.isOpened():
        raise SystemExit("无法打开摄像头或视频文件")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    interval = 1.0 / max(args.fps, 0.5)
    assert proc.stdin is not None
    try:
        while True:
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != args.width or frame.shape[0] != args.height:
                frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            proc.stdin.write(rgb.tobytes())
            proc.stdin.flush()
            dt = time.monotonic() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        cap.release()


def stream_from_dir(args: argparse.Namespace, proc: subprocess.Popen[bytes]) -> None:
    from PIL import Image

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".ppm"}
    files = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in exts)
    if not files:
        raise SystemExit(f"目录 {args.image_dir} 中未找到图片")
    interval = 1.0 / max(args.fps, 0.5)
    assert proc.stdin is not None
    try:
        for path in files:
            t0 = time.monotonic()
            img = Image.open(path).convert("RGB").resize((args.width, args.height), Image.Resampling.BILINEAR)
            proc.stdin.write(img.tobytes())
            proc.stdin.flush()
            dt = time.monotonic() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except (BrokenPipeError, KeyboardInterrupt):
        pass


def main() -> int:
    args = parse_args()
    if not args.nncoss.is_file():
        raise SystemExit(f"找不到 {args.nncoss}，请先运行 `cargo build --release -p nncoss-cli`")
    cmd = build_nncoss_cmd(args)
    env = os.environ.copy()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env)
    try:
        if args.image_dir is not None:
            stream_from_dir(args, proc)
        else:
            stream_from_opencv(args, proc)
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait()
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
