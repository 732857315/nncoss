"""Compare two or three bench/results JSON files (long-term baseline, previous, current).

Reports old/new latency, absolute delta, speedup, latency reduction %, throughput gain %, CV,
and highlights regressions for both single-step and cumulative comparisons.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_entries(path: str) -> dict[str, dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        for k in ("results", "vision", "llm", "ops"):
            if k in raw and isinstance(raw[k], list):
                items = raw[k]
                break
        else:
            items = [raw]
    else:
        raise ValueError(f"Unsupported benchmark JSON format in {path}")
    out: dict[str, dict] = {}
    for item in items:
        key = item.get("key") or "|".join(
            str(item.get(f, ""))
            for f in ("kind", "model", "image", "shape", "device", "precision", "threads", "prompt_tokens", "gen_tokens")
        )
        out[key] = item
    return out


def metric_pair(item: dict) -> tuple[str, float, float | None]:
    if "p50_ms" in item:
        return ("ms", float(item["p50_ms"]), item.get("cv"))
    if "decode_tps" in item:
        tps = float(item["decode_tps"])
        return ("tok/s", tps, item.get("cv"))
    if "mean_ms" in item:
        return ("ms", float(item["mean_ms"]), item.get("cv"))
    raise ValueError(f"Missing comparable metric in entry: {item}")


def diff_pair(label: str, old: dict, new: dict) -> list[str]:
    unit, ov, ocv = metric_pair(old)
    unit2, nv, ncv = metric_pair(new)
    if unit != unit2 or ov <= 0 or nv <= 0:
        return [f"| {label} | incompatible | {ov} {unit} | {nv} {unit2} | - | - | - | - | - |"]
    if unit == "ms":
        delta = nv - ov
        speedup = ov / nv
        lat_drop = (ov - nv) / ov * 100.0
        tps_gain = (speedup - 1.0) * 100.0
        flag = "REGRESSION" if speedup < 0.98 else ("OK" if speedup <= 1.02 else "FASTER")
    else:
        delta = nv - ov
        speedup = nv / ov
        lat_drop = (1.0 - ov / nv) * 100.0
        tps_gain = (nv / ov - 1.0) * 100.0
        flag = "REGRESSION" if speedup < 0.98 else ("OK" if speedup <= 1.02 else "FASTER")
    cv_s = f"{ncv*100:.1f}%" if isinstance(ncv, (int, float)) else "-"
    return [
        f"| {label} | {flag} | {ov:.2f} {unit} | {nv:.2f} {unit} | {delta:+.2f} {unit} | "
        f"{speedup:.3f}x | {lat_drop:+.1f}% | {tps_gain:+.1f}% | {cv_s} |"
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--previous", required=True, help="Previous benchmark JSON")
    ap.add_argument("--current", required=True, help="Current benchmark JSON")
    ap.add_argument("--baseline", default=None, help="Optional long-term baseline JSON")
    args = ap.parse_args()

    prev = load_entries(args.previous)
    curr = load_entries(args.current)
    base = load_entries(args.baseline) if args.baseline else None

    header = [
        "| Key | Status | Old | New | Delta | Speedup | Latency drop | Throughput gain | New CV |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    print("### Single-step (previous -> current)")
    print("\n".join(header))
    for key in sorted(set(prev) & set(curr)):
        for line in diff_pair(key, prev[key], curr[key]):
            print(line)

    if base is not None:
        print("\n### Cumulative (long_term_baseline -> current)")
        print("\n".join(header))
        for key in sorted(set(base) & set(curr)):
            for line in diff_pair(key, base[key], curr[key]):
                print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
