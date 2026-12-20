"""Alternating A/B zero-regression benchmark gate for nncoss pluginization & optimizations.

Enforces the hard zero-regression acceptance rules:
- Runs A (baseline / direct path) and B (candidate / registry / plugin path) in alternating ABAB order.
- Starts at `--rounds` (default 10) and automatically expands in batches (`--step`, default 10) up to
  `--max-rounds` (default 60) whenever the 95% CI half-width of any metric exceeds `--ci-rel` (default 1.0%).
- Reports raw samples, P50, P95, mean, std, CV, paired delta, Welch two-sided p-value, and 95% CI.
- Verifies exact output hash / payload equality when `hash_key` is configured.
- Hard gate:
  - Fails (exit 1) if ANY metric exhibits a statistically significant regression (p < 0.05 in worse direction),
  - Fails (exit 1) if exact output hash mismatches,
  - Fails (exit 2) if noise remains above `--ci-rel` even at `--max-rounds` (never counts noisy runs as pass).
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

if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "std": 0.0, "cv": 0.0, "samples": []}
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    cv = (std / mean) if mean > 0 else 0.0
    return {
        "n": len(vals),
        "p50": round(percentile(vals, 50.0), 4),
        "p95": round(percentile(vals, 95.0), 4),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "cv": round(cv, 5),
        "samples": [round(v, 4) for v in vals],
    }


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta (Numerical Recipes Lentz method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_tailed_p(t_abs: float, df: float) -> float:
    if df <= 0.0:
        return 1.0
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _betai(df / 2.0, 0.5, x)))


def student_t_crit_95(df: float) -> float:
    """Two-sided 95% critical t-value (alpha=0.05) solved via bisection."""
    if df <= 0.0:
        return 12.706
    lo, hi = 1.95996, 63.657
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if student_t_two_tailed_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyze_ab(a: list[float], b: list[float], higher_is_better: bool) -> dict:
    n = min(len(a), len(b))
    if n < 2:
        return {"n": n, "status": "insufficient"}
    a_s = a[:n]
    b_s = b[:n]
    mean_a = statistics.fmean(a_s)
    mean_b = statistics.fmean(b_s)
    var_a = statistics.variance(a_s)
    var_b = statistics.variance(b_s)

    # Paired differences (cancels slow thermal/load drift in ABAB order)
    diffs = [bv - av for av, bv in zip(a_s, b_s)]
    mean_d = statistics.fmean(diffs)
    std_d = statistics.stdev(diffs)
    se_paired = std_d / math.sqrt(n)
    df_paired = float(n - 1)
    if se_paired > 1e-15:
        t_paired = mean_d / se_paired
        p_paired = student_t_two_tailed_p(abs(t_paired), df_paired)
    else:
        p_paired = 0.0 if abs(mean_d) > 1e-12 else 1.0
    ci95_abs = student_t_crit_95(df_paired) * se_paired

    # Welch's two-sample t-test
    se_welch = math.sqrt(var_a / n + var_b / n)
    denom = ((var_a / n) ** 2 + (var_b / n) ** 2) / max(n - 1, 1)
    df_welch = ((var_a / n + var_b / n) ** 2 / denom) if denom > 0 else float(2 * n - 2)
    if se_welch > 1e-15:
        t_welch = (mean_b - mean_a) / se_welch
        p_welch = student_t_two_tailed_p(abs(t_welch), df_welch)
    else:
        p_welch = 0.0 if abs(mean_b - mean_a) > 1e-12 else 1.0

    base = abs(mean_a) if abs(mean_a) > 1e-12 else 1.0
    rel_delta = (mean_b - mean_a) / base
    ci95_rel = ci95_abs / base
    is_worse = (mean_b < mean_a) if higher_is_better else (mean_b > mean_a)
    p_eff = min(p_paired, p_welch)
    regressed = is_worse and (p_eff < 0.05) and (abs(rel_delta) > 1e-6)

    return {
        "n": n,
        "a": summarize(a_s),
        "b": summarize(b_s),
        "delta_abs": round(mean_d, 4),
        "delta_rel_pct": round(rel_delta * 100.0, 3),
        "ci95_rel_pct": round(ci95_rel * 100.0, 3),
        "p_paired": round(p_paired, 5),
        "p_welch": round(p_welch, 5),
        "higher_is_better": higher_is_better,
        "is_worse": is_worse,
        "regressed": regressed,
    }


def extract_json_path(obj: object, dotted: str) -> object:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(f"cannot traverse '{part}' in {type(cur).__name__}")
    return cur


def poll_vram(stop: threading.Event, out: list[float]) -> None:
    while not stop.is_set():
        try:
            txt = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if txt:
                out.append(float(txt.splitlines()[0].strip()))
        except Exception:
            break
        stop.wait(0.05)


def run_once(cmd: list[str], env: dict[str, str], use_gpu: bool, metrics_spec: list[dict], hash_key: str | None) -> tuple[dict[str, float], str | None]:
    vram: list[float] = []
    stop = threading.Event()
    t = None
    if use_gpu:
        t = threading.Thread(target=poll_vram, args=(stop, vram), daemon=True)
        t.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stop.set()
    if t is not None:
        t.join(timeout=2.0)
    if proc.returncode != 0:
        raise RuntimeError(f"cmd failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR: {proc.stderr[-800:]}")

    parsed = None
    needs_json = any(m.get("source", "json") == "json" for m in metrics_spec) or (hash_key is not None)
    if needs_json:
        stdout = proc.stdout.strip()
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            # Try last JSON line in case of log lines before JSON
            lines = [ln for ln in stdout.splitlines() if ln.strip()]
            parsed = json.loads(lines[-1])

    values: dict[str, float] = {}
    for m in metrics_spec:
        src = m.get("source", "json")
        if src == "wall_ms":
            values[m["name"]] = wall_ms
        elif src == "vram_mb":
            values[m["name"]] = max(vram) if vram else 0.0
        else:
            values[m["name"]] = float(extract_json_path(parsed, m["key"]))
    h = str(extract_json_path(parsed, hash_key)) if (hash_key and parsed is not None) else None
    return values, h


def render_md(report: dict) -> str:
    lines = [
        f"## {report.get('title', 'A/B 零退化验收报告')}",
        "",
        f"- **基线 (A)**：`{report['baseline_label']}`",
        f"- **候选 (B)**：`{report['candidate_label']}`",
        f"- **总判定**：**{report['overall_status']}**",
        "",
        "| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 精确哈希 | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for case in report["cases"]:
        h_ok = "一致" if case["hash_match"] else "**不一致**"
        for mname, st in case["metrics"].items():
            lines.append(
                f"| {case['name']} | {mname} | {st['n']} | {st['a']['p50']:.3f} | {st['b']['p50']:.3f} | "
                f"{st['a']['mean']:.3f} | {st['b']['mean']:.3f} | {st['delta_rel_pct']:+.2f}% | "
                f"±{st['ci95_rel_pct']:.2f}% | {st['p_paired']:.4f}/{st['p_welch']:.4f} | {h_ok} | **{st['verdict']}** |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON A/B spec")
    ap.add_argument("--out", required=True, help="Output JSON report path")
    ap.add_argument("--md", default=None, help="Optional Markdown summary path")
    ap.add_argument("--rounds", type=int, default=10, help="Initial alternating rounds (default 10)")
    ap.add_argument("--step", type=int, default=10, help="Rounds added when noisy (default 10)")
    ap.add_argument("--max-rounds", type=int, default=60, help="Max rounds before marking noisy/inconclusive")
    ap.add_argument("--ci-rel", type=float, default=1.0, help="Max 95%% CI half-width percent for primary metrics (default 1.0%%)")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report: dict = {
        "schema_version": 1,
        "title": cfg.get("title", "nncoss 插件化零退化 A/B 验收"),
        "baseline_label": cfg.get("baseline_label", "A (baseline)"),
        "candidate_label": cfg.get("candidate_label", "B (candidate)"),
        "ci_rel_limit_pct": args.ci_rel,
        "cases": [],
        "overall_status": "PASS",
    }

    any_regression = False
    any_noisy = False
    any_hash_fail = False

    for case in cfg["cases"]:
        cname = case["name"]
        use_gpu = bool(case.get("gpu", False))
        metrics_spec = case["metrics"]
        hash_key = case.get("hash_key")
        ci_limit = float(case.get("ci_rel_limit_pct", args.ci_rel))
        init_rounds = int(case.get("rounds", args.rounds))
        max_rounds = int(case.get("max_rounds", args.max_rounds))
        env_a = {**os.environ, **{k: str(v) for k, v in case.get("env_a", {}).items()}}
        env_b = {**os.environ, **{k: str(v) for k, v in case.get("env_b", {}).items()}}

        samples_a: dict[str, list[float]] = {m["name"]: [] for m in metrics_spec}
        samples_b: dict[str, list[float]] = {m["name"]: [] for m in metrics_spec}
        hashes_a: list[str] = []
        hashes_b: list[str] = []

        target_rounds = init_rounds
        done = 0
        while done < target_rounds:
            while done < target_rounds:
                # ABAB alternating order: even round A->B, odd round B->A
                if done % 2 == 0:
                    va, ha = run_once(case["cmd_a"], env_a, use_gpu, metrics_spec, hash_key)
                    vb, hb = run_once(case["cmd_b"], env_b, use_gpu, metrics_spec, hash_key)
                else:
                    vb, hb = run_once(case["cmd_b"], env_b, use_gpu, metrics_spec, hash_key)
                    va, ha = run_once(case["cmd_a"], env_a, use_gpu, metrics_spec, hash_key)
                for m in metrics_spec:
                    samples_a[m["name"]].append(va[m["name"]])
                    samples_b[m["name"]].append(vb[m["name"]])
                if ha is not None:
                    hashes_a.append(ha)
                if hb is not None:
                    hashes_b.append(hb)
                done += 1
            # Check CI tightness on gated metrics; auto-expand if noisy
            need_more = False
            for m in metrics_spec:
                if not m.get("gate", True):
                    continue
                st = analyze_ab(samples_a[m["name"]], samples_b[m["name"]], bool(m.get("higher_is_better", False)))
                if st["ci95_rel_pct"] > ci_limit and not st["regressed"]:
                    need_more = True
            if need_more and target_rounds < max_rounds:
                target_rounds = min(max_rounds, target_rounds + args.step)
                print(f"[bench_ab] {cname}: CI > {ci_limit}%, expanding to {target_rounds} rounds...", flush=True)
            else:
                break

        hash_match = True
        if hash_key is not None:
            hash_match = (len(set(hashes_a)) == 1 and len(set(hashes_b)) == 1 and hashes_a[0] == hashes_b[0])
            if not hash_match:
                any_hash_fail = True

        case_metrics: dict[str, dict] = {}
        for m in metrics_spec:
            mname = m["name"]
            gated = bool(m.get("gate", True))
            st = analyze_ab(samples_a[mname], samples_b[mname], bool(m.get("higher_is_better", False)))
            if not hash_match:
                verdict = "FAIL(HASH)"
            elif st["regressed"] and gated:
                verdict = "FAIL(REGRESSION)"
                any_regression = True
            elif gated and st["ci95_rel_pct"] > ci_limit:
                verdict = "INCONCLUSIVE(NOISY)"
                any_noisy = True
            else:
                verdict = "PASS"
            st["verdict"] = verdict
            st["gated"] = gated
            case_metrics[mname] = st
            print(
                f"[bench_ab] {cname} | {mname:20s} n={st['n']:2d} A={st['a']['mean']:8.3f} B={st['b']['mean']:8.3f} "
                f"d={st['delta_rel_pct']:+6.2f}% ci=+-{st['ci95_rel_pct']:.2f}% p={st['p_paired']:.4f}/{st['p_welch']:.4f} -> {verdict}",
                flush=True,
            )

        report["cases"].append({
            "name": cname,
            "hash_match": hash_match,
            "hashes_a": hashes_a[:3],
            "hashes_b": hashes_b[:3],
            "metrics": case_metrics,
        })

    if any_hash_fail or any_regression:
        report["overall_status"] = "FAIL"
        rc = 1
    elif any_noisy:
        report["overall_status"] = "INCONCLUSIVE"
        rc = 2
    else:
        report["overall_status"] = "PASS"
        rc = 0

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_md(report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
    print("\n" + md)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
