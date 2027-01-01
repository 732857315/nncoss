"""Cross-binary vision benchmark harness (supports baseline main and new binaries identically).

Measures cold first frame separately, drops `warmup` frames, runs `iters` frames, computes
P50/P95/mean/std/CV/FPS, and polls VRAM via nvidia-smi when running on GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def poll_nvidia_vram_mb(stop: threading.Event, samples: list[float]) -> None:
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                samples.append(float(out.splitlines()[0].strip()))
        except Exception:
            break
        stop.wait(0.05)


def run_case(
    exe: str,
    model: str,
    image: str,
    device: str,
    approximate: bool,
    threads: int | None,
    warmup: int,
    iters: int,
    score: float | None = None,
) -> dict:
    total = 1 + warmup + iters
    cmd = [exe, "vision", "--model", model, "--device", device, "--json"]
    if approximate:
        cmd.append("--approximate")
    if score is not None:
        cmd += ["--score", str(score)]
    cmd += ["--image"] + [image] * total

    env = os.environ.copy()
    if threads is not None:
        env["NNCOSS_THREADS"] = str(threads)
    else:
        env.pop("NNCOSS_THREADS", None)

    vram_samples: list[float] = []
    stop = threading.Event()
    poller = None
    if device == "gpu":
        poller = threading.Thread(target=poll_nvidia_vram_mb, args=(stop, vram_samples), daemon=True)
        poller.start()

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stop.set()
    if poller is not None:
        poller.join(timeout=2.0)

    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-800:]}")

    frames = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    if len(frames) != total:
        raise RuntimeError(f"Expected {total} JSON frames, got {len(frames)}")

    ms = [float(f["inference_ms"]) for f in frames]
    cold_ms = ms[0]
    steady = ms[1 + warmup :]
    steady_sorted = sorted(steady)
    mean_ms = statistics.fmean(steady)
    std_ms = statistics.stdev(steady) if len(steady) > 1 else 0.0
    p50_ms = percentile(steady_sorted, 50.0)
    p95_ms = percentile(steady_sorted, 95.0)
    cv = (std_ms / mean_ms) if mean_ms > 0 else 0.0
    objs = frames[-1].get("objects", [])
    return {
        "exe": exe,
        "model": os.path.basename(model),
        "image": os.path.basename(image),
        "device": device,
        "precision": "approximate" if approximate else "exact",
        "threads": threads if threads is not None else "default",
        "warmup": warmup,
        "iters": iters,
        "objects": len(objs),
        "cold_ms": round(cold_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "cv": round(cv, 4),
        "fps_p50": round(1000.0 / p50_ms, 2) if p50_ms > 0 else 0.0,
        "fps_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "wall_ms": round(wall_ms, 1),
        "peak_vram_mb": round(max(vram_samples), 1) if vram_samples else None,
        "samples_ms": [round(x, 3) for x in steady],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--approximate", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--score", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run_case(
        args.exe,
        args.model,
        args.image,
        args.device,
        args.approximate,
        args.threads,
        args.warmup,
        args.iters,
        args.score,
    )
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
