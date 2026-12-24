"""Alternating A/B zero-regression benchmark gate for nncoss pluginization & optimizations.

Enforces the hard zero-regression acceptance rules:
- Runs A (baseline / direct path) and B (candidate / registry / plugin path) in AB, BA pairs.
- Starts at `--rounds` (default 10) and automatically expands in batches (`--step`, default 10) up to
  `--max-rounds` (default 60) when a gated metric's 95% CI is too wide or still permits a slowdown.
- Reports raw samples, P50, P95, mean, std, CV, paired delta, Welch two-sided p-value, and 95% CI.
- Verifies exact output hash / payload equality when `hash_key` is configured.
- Hard gate:
  - Fails (exit 1) if ANY gated metric exhibits a statistically significant regression (p < 0.05 in worse direction),
  - Fails (exit 1) if exact output hash mismatches,
  - Inconclusive (exit 2) for missing metrics, missing Exact evidence or unresolved uncertainty.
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
        "p50": percentile(vals, 50.0),
        "p95": percentile(vals, 95.0),
        "mean": mean,
        "std": std,
        "cv": cv,
        "samples": list(vals),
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
    if n < 2 or len(a) != len(b) or not all(math.isfinite(v) for v in a + b):
        return {"n": n, "status": "insufficient"}
    a_s = a[:n]
    b_s = b[:n]
    mean_a = statistics.fmean(a_s)
    mean_b = statistics.fmean(b_s)
    var_a = statistics.variance(a_s)
    var_b = statistics.variance(b_s)

    # Paired differences reduce sensitivity to thermal/load drift across rounds.
    diffs = [bv - av for av, bv in zip(a_s, b_s)]
    mean_d = statistics.fmean(diffs)
    std_d = statistics.stdev(diffs)
    se_paired = std_d / math.sqrt(n)
    df_paired = float(n - 1)
    if se_paired > 0:
        t_paired = mean_d / se_paired
        p_paired = student_t_two_tailed_p(abs(t_paired), df_paired)
    else:
        p_paired = 0.0 if mean_d != 0 else 1.0
    ci95_abs = student_t_crit_95(df_paired) * se_paired

    # Welch's two-sample t-test
    se_welch = math.sqrt(var_a / n + var_b / n)
    denom = ((var_a / n) ** 2 + (var_b / n) ** 2) / max(n - 1, 1)
    df_welch = ((var_a / n + var_b / n) ** 2 / denom) if denom > 0 else float(2 * n - 2)
    if se_welch > 0:
        t_welch = (mean_b - mean_a) / se_welch
        p_welch = student_t_two_tailed_p(abs(t_welch), df_welch)
    else:
        p_welch = 0.0 if mean_b != mean_a else 1.0

    base = abs(mean_a)
    rel_delta = mean_d / base if base else None
    ci95_rel = ci95_abs / base if base else None
    is_worse = (mean_d < 0) if higher_is_better else (mean_d > 0)
    p_eff = min(p_paired, p_welch)
    regressed = is_worse and p_eff < 0.05

    return {
        "n": n,
        "a": summarize(a_s),
        "b": summarize(b_s),
        "delta_abs": mean_d,
        "delta_rel_pct": rel_delta * 100.0 if base else None,
        "ci95_abs": ci95_abs,
        "ci95_rel_pct": ci95_rel * 100.0 if base else None,
        "p_paired": p_paired,
        "p_welch": p_welch,
        "higher_is_better": higher_is_better,
        "is_worse": is_worse,
        "regressed": regressed,
    }


def uncertain(st: dict, ci_limit: float) -> bool:
    # The precision limit is never a permitted loss. An interval extending into
    # the worse direction still requires more samples, even if it is narrow.
    ci = st["ci95_rel_pct"]
    too_wide = ci > ci_limit if ci is not None else st["ci95_abs"] > 0
    return too_wide or st["is_worse"] or st["ci95_abs"] > abs(st["delta_abs"])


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


# Canonical comparability fields across nncoss bench schemas (LLM / vision task / ops).
# Any mismatch between A and B or drift on a subsequent round renders the pair incomparable.
COMPARABILITY_KEYS: tuple[str, ...] = (
    # Model & quantization
    "model",
    "model_path",
    "model_id",
    "model_sha256",
    "model_bytes",
    "quant",
    "quantization",
    "weights_quant",
    "weight_dtype",
    "dtype",
    "kv_quant",
    "kv_mode",
    "kv_dtype",
    "hybrid",
    # Device
    "device",
    "device_name",
    "gpu",
    "backend",
    # Precision
    "precision",
    "gpu_precision",
    "exact",
    "approximate",
    "bit_exact",
    # Threads, warmup, rounds
    "threads",
    "num_threads",
    "warmup",
    "warmup_rounds",
    "rounds",
    "iters",
    "iterations",
    "verified_rounds",
    # Workload
    "kind",
    "key",
    "prompt_tokens",
    "prefill_tokens",
    "gen_tokens",
    "decode_tokens",
    "max_tokens",
    "n_prompt",
    "n_gen",
    "ctx",
    "context",
    "batch",
    "batch_size",
    "op",
    "shape",
    "image",
    "image_width",
    "image_height",
    "image_sha256",
    "score_threshold",
    "objects",
    "hash_schema",
)

# Core zero-regression metrics that MUST be gated (cannot be demoted to gate=false / INFO
# or disguised as diagnostic-only stage timings).
MANDATORY_GATED_KEYS: frozenset[str] = frozenset({
    "p50_ms",
    "p95_ms",
    "fps",
    "load_ms",
    "first_frame_ms",
    "peak_rss_mb",
    "prefill_p50_ms",
    "prefill_p95_ms",
    "prefill_tps",
    "decode_tps",
    "decode_p95_tps",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "cold_ttft_ms",
})

TASK_BENCH_REQUIRED_KEYS: tuple[str, ...] = (
    "p50_ms",
    "p95_ms",
    "fps",
    "load_ms",
    "first_frame_ms",
    "peak_rss_mb",
)


def _metric_canonical_keys(m: dict) -> set[str]:
    keys: set[str] = set()
    name = m.get("name")
    if isinstance(name, str) and name.strip():
        keys.add(name.strip().lower())
    src = m.get("source", "json")
    if src == "vram_mb":
        keys.add("peak_vram_mb")
        keys.add("vram_mb")
    elif src == "json":
        k = m.get("key")
        if isinstance(k, str) and k.strip():
            keys.add(k.strip().lower())
            keys.add(k.strip().split(".")[-1].lower())
    return keys


def _is_mandatory_metric(m: dict, use_gpu: bool) -> bool:
    keys = _metric_canonical_keys(m)
    if keys & MANDATORY_GATED_KEYS:
        return True
    if use_gpu and (m.get("source", "json") == "vram_mb" or "peak_vram_mb" in keys):
        return True
    return False


def _infer_required_keys(
    meta_a: list[dict[str, object]],
    explicit_required: list[str],
    use_gpu: bool,
) -> list[str]:
    req: list[str] = []
    seen: set[str] = set()

    def add(k: str) -> None:
        kl = k.strip().lower()
        if kl and kl not in seen:
            seen.add(kl)
            req.append(kl)

    for k in explicit_required:
        add(k)
    ref = meta_a[0] if meta_a else {}
    kinds = {
        v for k, v in ref.items()
        if (k == "kind" or k.endswith(".kind")) and isinstance(v, str)
    }
    if "task_bench" in kinds:
        for k in TASK_BENCH_REQUIRED_KEYS:
            add(k)
        if use_gpu:
            add("peak_vram_mb")
    if "llm" in kinds:
        for k in ("prefill_tps", "load_ms", "peak_rss_mb"):
            add(k)
        for k, v in ref.items():
            if (k == "gen_tokens" or k.endswith(".gen_tokens")) and isinstance(v, int) and v > 1:
                add("decode_tps")
        if use_gpu:
            add("peak_vram_mb")
    return req


_MISSING = object()


def _canonical_meta_value(value: object) -> str:
    if value is _MISSING:
        return "<missing>"
    # Preserve Python/JSON type distinction (e.g. int 1 vs bool True vs str "1" vs float 1.0).
    return f"{type(value).__name__}:{json.dumps(value, sort_keys=True, allow_nan=False)}"


def _comparability_scopes(metrics_spec: list[dict], hash_key: str | None) -> list[str]:
    scopes: list[str] = [""]
    seen = {""}
    dotted_keys = [m["key"] for m in metrics_spec if m.get("source", "json") == "json" and m.get("key")]
    if hash_key:
        dotted_keys.append(hash_key)
    for dotted in dotted_keys:
        parts = dotted.split(".")
        for end in range(1, len(parts)):
            prefix = ".".join(parts[:end])
            if prefix not in seen:
                seen.add(prefix)
                scopes.append(prefix)
    return scopes


def extract_comparability(
    parsed: object,
    scopes: list[str],
    explicit_keys: list[str],
    hash_key: str | None = None,
) -> dict[str, object]:
    meta: dict[str, object] = {}
    if parsed is not None:
        for scope in scopes:
            container = parsed if scope == "" else None
            if scope != "":
                try:
                    container = extract_json_path(parsed, scope)
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
            if not isinstance(container, dict):
                continue
            for key in COMPARABILITY_KEYS:
                if key in container:
                    full_key = f"{scope}.{key}" if scope else key
                    if full_key == hash_key:
                        continue
                    meta[full_key] = container[key]
    for dotted in explicit_keys:
        if parsed is None:
            meta[dotted] = _MISSING
            continue
        try:
            meta[dotted] = extract_json_path(parsed, dotted)
        except (KeyError, TypeError, ValueError, IndexError):
            meta[dotted] = _MISSING
    return meta


def check_comparability(
    meta_a: list[dict[str, object]],
    meta_b: list[dict[str, object]],
    explicit_keys: list[str],
) -> tuple[bool, list[dict]]:
    if not meta_a or not meta_b:
        return True, []
    all_keys = sorted(set(explicit_keys).union(*(m.keys() for m in meta_a), *(m.keys() for m in meta_b)))
    if not all_keys:
        return True, []
    ref = meta_a[0]
    diffs: list[dict] = []
    for k in all_keys:
        ref_val = ref.get(k, _MISSING)
        if k in explicit_keys and ref_val is _MISSING:
            diffs.append({
                "key": k,
                "side": "a",
                "round": 0,
                "reason": "missing",
                "expected": "present",
                "actual": "<missing>",
            })
            continue
        ref_canon = _canonical_meta_value(ref_val)
        for side, seq in (("a", meta_a), ("b", meta_b)):
            for r, row in enumerate(seq):
                if side == "a" and r == 0:
                    continue
                val = row.get(k, _MISSING)
                if _canonical_meta_value(val) != ref_canon:
                    if val is _MISSING or ref_val is _MISSING:
                        reason = "missing"
                    elif r > 0 and (
                        (side == "a")
                        or (_canonical_meta_value(meta_b[0].get(k, _MISSING)) == ref_canon)
                    ):
                        reason = "drift"
                    else:
                        reason = "mismatch"
                    diffs.append({
                        "key": k,
                        "side": side,
                        "round": r,
                        "reason": reason,
                        "expected": "<missing>" if ref_val is _MISSING else ref_val,
                        "actual": "<missing>" if val is _MISSING else val,
                    })
                    break
    return len(diffs) == 0, diffs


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
            # Partial coverage cannot establish the peak of this run.
            out.clear()
            break
        stop.wait(0.05)


def run_once(
    cmd: list[str],
    env: dict[str, str],
    use_gpu: bool,
    metrics_spec: list[dict],
    hash_key: str | None,
    compare_scopes: list[str],
    explicit_compare_keys: list[str],
) -> tuple[dict[str, float], object, dict[str, object]]:
    vram: list[float] = []
    stop = threading.Event()
    t = None
    if use_gpu:
        t = threading.Thread(target=poll_vram, args=(stop, vram), daemon=True)
        t.start()
    try:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        wall_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        stop.set()
        if t is not None:
            t.join(timeout=2.0)
    if proc.returncode != 0:
        raise RuntimeError(f"benchmark exited with code {proc.returncode}")

    parsed = None
    needs_json = (
        any(m.get("source", "json") == "json" for m in metrics_spec)
        or (hash_key is not None)
        or bool(explicit_compare_keys)
    )
    if needs_json:
        stdout = proc.stdout.strip()
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            # Try last JSON line in case of log lines before JSON
            lines = [ln for ln in stdout.splitlines() if ln.strip()]
            if not lines:
                raise ValueError("missing JSON output")
            parsed = json.loads(lines[-1])

    values: dict[str, float] = {}
    for m in metrics_spec:
        src = m.get("source", "json")
        if src == "wall_ms":
            values[m["name"]] = wall_ms
        elif src == "vram_mb":
            if t is not None and not t.is_alive() and vram and all(math.isfinite(v) and v >= 0 for v in vram):
                values[m["name"]] = max(vram)
        elif src == "json":
            try:
                value = extract_json_path(parsed, m["key"])
                if not isinstance(value, bool) and math.isfinite(float(value)):
                    values[m["name"]] = float(value)
            except (KeyError, ValueError, TypeError, IndexError, OverflowError):
                # Omit unavailable measurements. The gate checks pair coverage.
                continue
    h = None
    if hash_key:
        try:
            raw = extract_json_path(parsed, hash_key)
        except (KeyError, TypeError, ValueError, IndexError):
            raw = None
        if isinstance(raw, str) and raw.strip():
            h = raw
        elif type(raw) is int or (isinstance(raw, (dict, list)) and raw):
            h = raw
    meta = extract_comparability(parsed, compare_scopes, explicit_compare_keys, hash_key)
    return values, h, meta


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6g}%"


def render_md(report: dict) -> str:
    lines = [
        f"## {report.get('title', 'A/B 零退化验收报告')}",
        "",
        f"- **基线 (A)**：`{report['baseline_label']}`",
        f"- **候选 (B)**：`{report['candidate_label']}`",
        f"- **总判定**：**{report['overall_status']}**",
        "",
        "| 场景 | 指标 | 轮数 | A P50 | B P50 | A Mean | B Mean | 相对变化 | 95% CI (±) | p (paired/Welch) | 可比性 | 精确哈希 | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for case in report["cases"]:
        h_ok = {None: "未验证", True: "一致", False: "**不一致**"}[case["hash_match"]]
        c_ok = {None: "—", True: "可比", False: "**不可比**"}[case.get("comparability_match")]
        for mname, st in case["metrics"].items():
            label = f"[诊断] {mname}" if st.get("diagnostic") else mname
            if "a" not in st:
                lines.append(f"| {case['name']} | {label} | {st['n']} | — | — | — | — | — | — | — | {c_ok} | {h_ok} | **{st['verdict']}** |")
                continue
            lines.append(
                f"| {case['name']} | {label} | {st['n']} | {st['a']['p50']:.3f} | {st['b']['p50']:.3f} | "
                f"{st['a']['mean']:.3f} | {st['b']['mean']:.3f} | {percent(st['delta_rel_pct'])} | "
                f"±{percent(st['ci95_rel_pct'])} | {st['p_paired']:.4f}/{st['p_welch']:.4f} | {c_ok} | {h_ok} | **{st['verdict']}** |"
            )
    if "error" in report:
        lines.extend(["", f"- {report['error']}"])
    for case in report["cases"]:
        if "error" in case:
            lines.extend(["", f"- {case['name']} INCONCLUSIVE — {case['error']}"])
    return "\n".join(lines) + "\n"


def run_case(case: dict, args: argparse.Namespace) -> dict:
    name = case["name"]
    metrics = case["metrics"]
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("no metrics configured")
    names = [m["name"] for m in metrics]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("metric names must be non-empty and unique")
    for m in metrics:
        if not isinstance(m.get("gate", True), bool) or not isinstance(m.get("higher_is_better", False), bool):
            raise ValueError("gate and higher_is_better must be booleans")
        if not isinstance(m.get("diagnostic", False), bool):
            raise ValueError("diagnostic must be a boolean")
        if m.get("source", "json") not in ("wall_ms", "vram_mb", "json"):
            raise ValueError(f"unknown metric source for {m['name']}")
    use_gpu = case.get("gpu", False)
    hash_key = case.get("hash_key") or None
    if not isinstance(use_gpu, bool) or (hash_key is not None and not isinstance(hash_key, str)):
        raise ValueError("invalid gpu or hash_key")
    explicit_required = case.get("required_metrics") or []
    if (
        not isinstance(explicit_required, list)
        or any(not isinstance(k, str) or not k.strip() for k in explicit_required)
    ):
        raise ValueError("required_metrics must be a list of non-empty strings")
    explicit_compare_keys = case.get("compare_keys") or []
    if (
        not isinstance(explicit_compare_keys, list)
        or any(not isinstance(k, str) or not k.strip() for k in explicit_compare_keys)
    ):
        raise ValueError("compare_keys must be a list of non-empty strings")
    compare_scopes = _comparability_scopes(metrics, hash_key)
    ci_limit = float(case.get("ci_rel_limit_pct", args.ci_rel))
    target = int(case.get("rounds", args.rounds))
    maximum = int(case.get("max_rounds", args.max_rounds))
    if not math.isfinite(ci_limit) or ci_limit < 0 or target < 2 or maximum < target or args.step < 1:
        raise ValueError("require 2 <= rounds <= max_rounds, step >= 1 and finite ci_limit >= 0")

    env = {side: {**os.environ, **{k: str(v) for k, v in case.get("env_" + side, {}).items()}}
           for side in ("a", "b")}
    same_invocation = case["cmd_a"] == case["cmd_b"] and env["a"] == env["b"]
    samples = {side: {n: [] for n in names} for side in ("a", "b")}
    hashes = {"a": [], "b": []}
    metas: dict[str, list[dict[str, object]]] = {"a": [], "b": []}
    done = 0
    while True:
        while done < target:
            for side in ("ab" if done % 2 == 0 else "ba"):
                values, digest, meta = run_once(
                    case["cmd_" + side],
                    env[side],
                    use_gpu,
                    metrics,
                    hash_key,
                    compare_scopes,
                    explicit_compare_keys,
                )
                for n in names:
                    if n in values:
                        samples[side][n].append(values[n])
                hashes[side].append(digest)
                metas[side].append(meta)
            done += 1

        # One missing digest invalidates Exact coverage, even if every other pair agrees.
        all_hashes = hashes["a"] + hashes["b"]
        # Preserve JSON types for token arrays and integer digests. A string
        # containing "[1]" must not compare equal to an actual token array.
        seen = {json.dumps(h, sort_keys=True, allow_nan=False) for h in all_hashes if h is not None}
        hash_match = None
        if hash_key and len(seen) > 1:
            hash_match = False
        elif hash_key and None not in all_hashes:
            hash_match = True

        comparable, comp_diffs = check_comparability(metas["a"], metas["b"], explicit_compare_keys)
        required_keys = _infer_required_keys(metas["a"], explicit_required, use_gpu)
        gated_key_union: set[str] = set()
        ungated_required: list[str] = []
        for m in metrics:
            if m.get("gate", True):
                gated_key_union.update(_metric_canonical_keys(m))
            elif _is_mandatory_metric(m, use_gpu) or (_metric_canonical_keys(m) & set(required_keys)):
                ungated_required.append(m["name"])
        missing_required = [k for k in required_keys if k not in gated_key_union]

        need_more = False
        results = {}
        for m in metrics:
            n = m["name"]
            gated = m.get("gate", True)
            diagnostic = m.get("diagnostic", False)
            is_ungated_req = n in ungated_required
            a, b = samples["a"][n], samples["b"][n]
            if len(a) < done or len(b) < done:
                st = {"n": min(len(a), len(b)), "status": "missing", "source": m.get("source", "json")}
            else:
                st = analyze_ab(a, b, m.get("higher_is_better", False))
            if is_ungated_req:
                verdict = "INCONCLUSIVE(REQUIRED_METRIC_UNGATED)"
            elif not comparable:
                if gated:
                    verdict = "INCONCLUSIVE(INCOMPARABLE)"
                else:
                    verdict = "DIAGNOSTIC(INCOMPARABLE)" if diagnostic else "INFO(INCOMPARABLE)"
            elif hash_match is False:
                verdict = "FAIL(HASH)"
            elif not gated:
                if diagnostic:
                    verdict = "DIAGNOSTIC(MISSING)" if "status" in st else "DIAGNOSTIC"
                else:
                    verdict = "INFO(MISSING)" if "status" in st else "INFO"
            elif "status" in st:
                verdict = "INCONCLUSIVE(MISSING)"
            elif same_invocation:
                verdict = "INCONCLUSIVE(IDENTICAL_COMMAND_AND_ENV)"
            elif st["regressed"]:
                verdict = "FAIL(REGRESSION)"
            elif uncertain(st, ci_limit):
                verdict = "INCONCLUSIVE(NOISY)"
                need_more = True
            elif hash_match is None:
                verdict = "INCONCLUSIVE(EXACT)"
            else:
                verdict = "PASS"
            st.update(verdict=verdict, gated=gated, diagnostic=diagnostic)
            results[n] = st
        if not comparable or ungated_required or missing_required or not need_more or target >= maximum:
            break
        target = min(maximum, target + args.step)
        print(f"[bench_ab] {name}: uncertainty unresolved, expanding to {target} rounds...", flush=True)

    baseline_meta = {
        k: ("<missing>" if v is _MISSING else v)
        for k, v in (metas["a"][0].items() if metas["a"] else ())
    }
    result = {
        "name": name,
        "hash_match": hash_match,
        "hashes_a": hashes["a"],
        "hashes_b": hashes["b"],
        "comparability_match": comparable,
        "comparability_baseline": baseline_meta,
        "comparability_diffs": comp_diffs,
        "required_metrics_ok": not ungated_required and not missing_required,
        "required_metrics_ungated": ungated_required,
        "required_metrics_missing": missing_required,
        "metrics": results,
        "ci_rel_limit_pct": ci_limit,
    }
    if not comparable:
        summary = "; ".join(
            f"{d['key']}({d['reason']}@{d['side']}[{d['round']}]: {d['expected']!r} != {d['actual']!r})"
            for d in comp_diffs[:6]
        )
        result["error"] = f"incomparable conditions: {summary}"
    elif ungated_required or missing_required:
        parts = []
        if ungated_required:
            parts.append("ungated=" + ",".join(ungated_required))
        if missing_required:
            parts.append("missing=" + ",".join(missing_required))
        result["error"] = "required zero-regression metrics incomplete: " + "; ".join(parts)
    elif not any(st["gated"] for st in results.values()):
        result["error"] = "no gated metrics"
    return result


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

    report = {
        "schema_version": 1,
        "ci_rel_limit_pct": args.ci_rel if math.isfinite(args.ci_rel) else None,
        "cases": [],
        "overall_status": "INCONCLUSIVE",
    }
    try:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or not isinstance(cfg.get("cases"), list) or not cfg["cases"]:
            raise ValueError("at least one benchmark case is required")
    except (OSError, ValueError) as exc:
        report["error"] = str(exc)
        cfg = {}
    report.update(
        title=cfg.get("title", "nncoss 插件化零退化 A/B 验收"),
        baseline_label=cfg.get("baseline_label", "A (baseline)"),
        candidate_label=cfg.get("candidate_label", "B (candidate)"),
    )
    for i, case in enumerate(cfg.get("cases", [])):
        try:
            result = run_case(case, args)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError, RuntimeError) as exc:
            name = case.get("name") if isinstance(case, dict) else None
            result = {"name": name or f"case {i + 1}", "hash_match": None, "metrics": {}, "error": str(exc)}
        report["cases"].append(result)
        for n, st in result["metrics"].items():
            print(f"[bench_ab] {result['name']} | {n} n={st['n']} -> {st['verdict']}", flush=True)

    verdicts = [st["verdict"] for c in report["cases"] for st in c["metrics"].values()]
    if any(v.startswith("FAIL") for v in verdicts):
        report["overall_status"] = "FAIL"
        rc = 1
    elif ("PASS" in verdicts and not any(v.startswith("INCONCLUSIVE") for v in verdicts)
          and not any("error" in c for c in report["cases"])):
        report["overall_status"] = "PASS"
        rc = 0
    else:
        rc = 2

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_md(report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
    print("\n" + md)
    return rc


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
