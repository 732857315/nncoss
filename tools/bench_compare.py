"""Cross-framework alternating benchmark harness for nncoss vs llama.cpp / ncnn_llm / ncnn / ncnn-MoE-Runtime.

Enforces fair, reproducible methodology per docs/performance-goals.md:
- Alternating forward/reverse execution order across rounds (>= 3 rounds) to cancel thermal/load drift
- Same hardware, same weights, equivalent quantization, separate Exact vs Approximate rows
- Tracks cold/warm, TTFT/prefill/decode, multi-context (24/256/1024), multi-thread + GPU, peak RSS & VRAM
- Records exact repo/branch/commit/compiler/flags metadata and marks any unbuilt/unmeasured/missing case explicitly
  as `unverified` (never counts unmeasured items as wins)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__" and hasattr(sys.stdout, "reconfigure"):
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
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "std": 0.0, "cv": 0.0, "samples": []}
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    cv = (std / mean) if mean > 0 else 0.0
    return {
        "p50": percentile(vals, 50.0),
        "p95": round(percentile(vals, 95.0), 3),
        "mean": round(mean, 3),
        "std": round(std, 3),
        "cv": round(cv, 4),
        "samples": vals,
    }


def poll_vram_mb(stop: threading.Event, samples: list[float]) -> None:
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


def run_with_vram(cmd: list[str], env: dict[str, str], use_gpu: bool, cwd: str | None = None) -> tuple[subprocess.CompletedProcess, float | None, float]:
    vram: list[float] = []
    stop = threading.Event()
    t = None
    if use_gpu:
        t = threading.Thread(target=poll_vram_mb, args=(stop, vram), daemon=True)
        t.start()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stop.set()
    if t is not None:
        t.join(timeout=2.0)
    peak_vram = round(max(vram), 1) if vram else None
    return proc, peak_vram, wall_ms


def workload(spec: dict) -> tuple[int, int]:
    """gen_tokens includes the first token from prefill. Only subsequent steps are timed."""
    prompt = spec.get("prompt_tokens")
    total = spec.get("gen_tokens", 64)
    path = spec.get("prompt_ids_path")
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError("prompt_ids_path must be a nonempty file path")
    if type(prompt) is not int or prompt <= 0 or type(total) is not int or total < 2:
        raise ValueError("need positive prompt_tokens and gen_tokens >= 2 for decode")
    return prompt, total - 1


def check_counts(result: dict, prompt: int, steps: int) -> None:
    for key, count in (("prompt_tokens", prompt), ("decode_tokens", steps)):
        if type(result.get(key)) is not int or result[key] != count:
            raise ValueError(f"expected measured {key}={count}, got {result.get(key)!r}")


def run_nncoss_llm(cfg: dict, spec: dict, round_idx: int) -> dict:
    prompt, steps = workload(spec)
    ids_path = spec.get("prompt_ids_path")
    env = os.environ.copy()
    if spec.get("threads"):
        env["NNCOSS_THREADS"] = str(spec["threads"])
    cmd = [
        cfg["exe"],
        "bench",
        "llm",
        "--model",
        spec["model_path"],
        "--device",
        spec["device"],
        "--prompt-ids" if ids_path else "--prompt-tokens",
        ids_path or str(prompt),
        "--gen",
        str(steps + 1),
        "--rounds",
        "1",
        "--warmup",
        "1",
        "--json",
    ]
    if spec.get("approximate"):
        cmd.append("--approximate")
    if spec.get("extra_args"):
        cmd.extend(spec["extra_args"])
    proc, vram, _ = run_with_vram(cmd, env, spec["device"] == "gpu")
    if proc.returncode != 0:
        raise RuntimeError(f"nncoss bench llm failed: {proc.stderr[-600:]}")
    data = json.loads(proc.stdout)
    c, = data["results"]
    if c.get("skipped"):
        raise ValueError(c["skipped"])
    if (c["gen_tokens"], c["device"], c["precision"]) != (steps + 1, spec["device"], precision_for(spec)):
        raise ValueError("nncoss returned a different workload or precision")
    check_counts(c, prompt, steps)
    if spec.get("threads") and c.get("threads") != spec["threads"]:
        raise ValueError("nncoss returned a different thread count")
    if ids_path and not c.get("prompt_hash"):
        raise ValueError("missing prompt_hash for explicit token IDs")
    return {
        "prefill_tps": float(c["prefill_tps"]),
        "decode_tps": float(c["decode_tps"]),
        "ttft_ms": float(c["ttft_p50_ms"]),
        "cold_ttft_ms": float(c.get("cold_ttft_ms") or 0.0),
        "load_ms": float(c.get("load_ms") or 0.0),
        "peak_rss_mb": float(c.get("peak_rss_mb") or 0.0),
        "peak_vram_mb": vram,
        "greedy_hash": c.get("tokens_hash"),
        "prompt_hash": c.get("prompt_hash"),
    }


def run_llama_cpp(cfg: dict, spec: dict, _round_idx: int) -> dict:
    if spec.get("prompt_ids_path") is not None:
        raise ValueError("llama-bench does not accept prompt_ids_path")
    env = os.environ.copy()
    p_tok, n_tok = workload(spec)
    ngl = "99" if spec["device"] == "gpu" else "0"
    threads = str(spec.get("threads", 1))
    # Run pp<p> (depth 0) and tg<n> at depth <p> to match real prefill+decode workload
    cmd = [
        cfg["exe"],
        "-m",
        spec["model_path"],
        "-t",
        threads,
        "-ngl",
        ngl,
        "-p",
        str(p_tok),
        "-n",
        str(n_tok),
        "-d",
        f"0,{p_tok}",
        "-r",
        "1",
        "-o",
        "json",
    ]
    if cfg.get("extra_args"):
        cmd.extend(cfg["extra_args"])
    if spec.get("extra_args"):
        cmd.extend(spec["extra_args"])
    proc, vram, _ = run_with_vram(cmd, env, spec["device"] == "gpu", cwd=cfg.get("cwd"))
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed: {proc.stderr[-600:]}")
    rows = json.loads(proc.stdout)

    def rate(prompt, gen, depth):
        matches = [r for r in rows if (r.get("n_prompt"), r.get("n_gen"), r.get("n_depth"))
                   == (prompt, gen, depth)]
        if len(matches) != 1:
            raise ValueError(f"expected one llama-bench row for pp={prompt}, tg={gen}, n_depth={depth}")
        return float(matches[0]["avg_ts"])

    return {
        "prefill_tps": rate(p_tok, 0, 0),
        "decode_tps": rate(0, n_tok, p_tok),
        "ttft_ms": None,
        "peak_rss_mb": None,
        "peak_vram_mb": vram,
        "greedy_hash": None,
    }


def run_ncnn_llm(cfg: dict, spec: dict, _round_idx: int) -> dict:
    if spec.get("prompt_ids_path") is not None:
        raise ValueError("benchllm does not accept prompt_ids_path")
    prompt, steps = workload(spec)
    env = os.environ.copy()
    threads = str(spec.get("threads", 1))
    # benchllm selects CPU/Vulkan via a positional argument, so one framework
    # can use different templates for its CPU and GPU candidates.
    template = spec.get("args_template", cfg.get("args_template", ["{model}", "{threads}", "{prompt}", "{gen}"]))
    cmd = [cfg["exe"]] + [
        s.replace("{threads}", threads)
        .replace("{model}", spec["model_path"])
        .replace("{prompt}", str(prompt))
        .replace("{gen}", str(steps))
        for s in template
    ]
    proc, vram, _ = run_with_vram(cmd, env, spec["device"] == "gpu", cwd=cfg.get("cwd"))
    if proc.returncode != 0:
        raise RuntimeError(f"ncnn_llm failed: {proc.stderr[-600:]}\n{proc.stdout[-400:]}")
    txt = proc.stdout + "\n" + proc.stderr
    # benchllm prints the requested device before the decoder loads its layers.
    # The loader can subsequently disable Vulkan for block-quantized Gemm.
    if spec["device"] == "gpu" and re.search(r"\bSwitching\s+decoder\s+to\s+CPU\b", txt, re.I):
        raise ValueError("ncnn_llm switched the decoder to CPU after Vulkan was requested")

    # SUMMARY repeats the requested lengths even if tokenization or EOS
    # changed the actual counts. Check the measured pass(es) first.
    if re.search(r"SUMMARY\s+pp\d+:", txt, re.I):
        settings = re.findall(r"Threads = (\d+), PP = (\d+), TG = (\d+), Loop = (\d+), Vulkan = (on|off)", txt)
        vulkan = "on" if spec["device"] == "gpu" else "off"
        if len(settings) != 1 or settings[0][:3] != (threads, str(prompt), str(steps)) or settings[0][4] != vulkan:
            raise ValueError(f"ncnn_llm settings mismatch: {settings}")
        prompts = re.findall(r'prompt: .*?\((\d+) tokens, ([^)]+)\)', txt)
        passes = re.findall(r"pass (\d+): .*?\((\d+)/(\d+) tok,", txt)
        loops = int(settings[0][3])
        if prompts != [(str(prompt), "exact")] or not passes or len(passes) != loops or any(
            row != (str(i), str(steps), str(steps)) for i, row in enumerate(passes, 1)
        ):
            raise ValueError(f"ncnn_llm incomplete or ambiguous measurement: {prompts}, {passes}")

    def rate(label):
        pattern = (rf"SUMMARY\s+{label}:.*?\(([0-9.]+)\s*tokens/s\)"
                   rf"|\b{label}\s*\|\s*([0-9.]+)(?=\s|\||$)")
        matches = list(re.finditer(pattern, txt, re.I))
        if len(matches) != 1:
            raise ValueError(f"expected one ncnn_llm result for {label}")
        return float(next(g for g in matches[0].groups() if g is not None))

    return {
        "prefill_tps": rate(f"pp{prompt}"),
        "decode_tps": rate(f"tg{steps}"),
        "ttft_ms": None,
        "peak_rss_mb": None,
        "peak_vram_mb": vram,
        "greedy_hash": None,
    }


def moe_timing(done: dict, prompt: int, steps: int) -> dict:
    """Validate a complete worker response before accepting either throughput."""
    if done.get("ok") is not True or done.get("stop") != "max_tokens":
        raise ValueError(f"ncnn_moe_worker incomplete generation: {done.get('stop')!r}")
    if type(done.get("tokens")) is not int or done["tokens"] != steps + 1:
        raise ValueError(f"expected {steps + 1} generated tokens, got {done.get('tokens')!r}")
    timing = done["timing"]
    # ncnn-moe-v3 includes the prefill token in output_tokens but excludes
    # it from gen_tps. Reject conflicting counts when both schemas are present.
    if "input_tokens" in timing or "output_tokens" in timing:
        output = timing.get("output_tokens")
        check_counts({"prompt_tokens": timing.get("input_tokens"),
                      "decode_tokens": output - 1 if type(output) is int else None}, prompt, steps)
    if "prompt_tokens" in timing or "decode_tokens" in timing or "input_tokens" not in timing:
        check_counts(timing, prompt, steps)
    return timing


def moe_prompt_ids(spec: dict, vocab: int) -> list[int]:
    """Replay the exact input, or use the same synthetic sequence as nncoss."""
    count = spec["prompt_tokens"]
    if spec.get("prompt_ids_path") is None:
        return [((i * 37 + 17) % max(vocab - 16, 1)) + min(16, vocab - 1) for i in range(count)]
    fields = Path(spec["prompt_ids_path"]).read_text(encoding="utf-8").split(",")
    if len(fields) != count:
        raise ValueError(f"expected {count} prompt IDs, got {len(fields)}")
    tokens = []
    for i, field in enumerate(fields, 1):
        value = field.strip()
        if not re.fullmatch(r"[+]?[0-9]+", value) or int(value) >= min(vocab, 1 << 32):
            raise ValueError(f"invalid prompt ID at position {i}")
        tokens.append(int(value))
    return tokens


def prompt_hash(ids: list[int]) -> str:
    """Same FNV-1a over little-endian u32 as nncoss bench llm."""
    h = 0xcbf29ce484222325
    for token in ids:
        for byte in token.to_bytes(4, "little"):
            h = ((h ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


def run_ncnn_moe(cfg: dict, spec: dict, _round_idx: int) -> dict:
    env = os.environ.copy()
    threads = int(spec.get("threads", 1))
    env["OMP_NUM_THREADS"] = str(threads)
    p_tok, steps = workload(spec)
    n_tok = steps + 1  # generate API, not a tg microbenchmark
    cmd = [cfg["exe"], spec["model_path"]]
    if spec["device"] == "gpu":
        cmd.extend(["--backend", "hybrid"])
    else:
        cmd.extend(["--backend", "cpu"])
    if cfg.get("extra_args"):
        cmd.extend(cfg["extra_args"])
    if spec.get("extra_args"):
        cmd.extend(spec["extra_args"])

    vram: list[float] = []
    stop = threading.Event()
    t = None
    if spec["device"] == "gpu":
        t = threading.Thread(target=poll_vram_mb, args=(stop, vram), daemon=True)
        t.start()
    proc = subprocess.Popen(
        cmd,
        cwd=cfg.get("cwd"),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    def send(**req):
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()

    def receive(event, session=None, token_ids=None):
        for line in proc.stdout:
            if not line.lstrip().startswith("{"):
                continue
            ev = json.loads(line)
            if ev.get("e") in ("error", "context_overflow"):
                raise RuntimeError(f"ncnn_moe_worker: {line[:300]}")
            if ev.get("e") == "t":
                # Text events carry the generation request ID, not necessarily a session ID.
                if token_ids is None or ev.get("request_id") != session or ev.get("session_id", session) != session:
                    raise ValueError("unexpected ncnn_moe_worker token stream")
                token = ev.get("id")
                if type(token) is not int or not 0 <= token < vocab or len(token_ids) >= count:
                    raise ValueError(f"invalid ncnn_moe_worker token: {token!r}")
                token_ids.append(token)
            if ev.get("e") == event:
                if token_ids is not None and ev.get("request_id") != session:
                    raise ValueError("unexpected ncnn_moe_worker generation request")
                if session is not None and ev.get("session_id") != session:
                    raise ValueError(f"unexpected {event} session: {ev.get('session_id')!r}")
                return ev
        raise RuntimeError(f"ncnn_moe_worker exited before {event}: {proc.stderr.read()[-500:]}")

    try:
        ready = receive("ready")
        backend = "hybrid" if spec["device"] == "gpu" else "cpu"
        if ready["resources"]["backend"] != backend or ready["hardware"]["cpu_threads"] != threads:
            raise ValueError(f"ncnn_moe_worker did not select {backend} with {threads} threads")
        vocab = ready["model"]["vocabulary_size"]
        if type(vocab) is not int or vocab <= 0:
            raise ValueError(f"invalid ncnn_moe_worker vocabulary size: {vocab!r}")
        prompt_ids = moe_prompt_ids(spec, vocab)
        for session, count in (("warm", min(16, n_tok)), ("run", n_tok)):
            send(op="create_session", session_id=session)
            receive("session_created", session)
            generated = []
            send(op="generate", session_id=session, request_id=session, prompt_tokens=prompt_ids,
                 stop_tokens=[], max_new_tokens=count, temperature=0.0)
            timing = moe_timing(receive("done", session, generated), p_tok, count - 1)
            if len(generated) != count:
                raise ValueError(f"ncnn_moe_worker emitted {len(generated)} token IDs, expected {count}")
        send(op="shutdown")
        proc.wait(timeout=30)
        if proc.returncode:
            raise RuntimeError(f"ncnn_moe_worker failed: {proc.stderr.read()[-500:]}")
    finally:
        stop.set()
        if t is not None:
            t.join(timeout=2.0)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
    pf = float(timing.get("prompt_tps") or 0.0)
    dc = float(timing.get("gen_tps") or 0.0)
    peak_vram = round(max(vram), 1) if vram else None
    return {
        "prefill_tps": pf,
        "decode_tps": dc,
        "ttft_ms": timing.get("ttft_ms"),
        "prompt_hash": prompt_hash(prompt_ids),
        "peak_rss_mb": None,
        "peak_vram_mb": peak_vram,
        "greedy_hash": prompt_hash(generated),
    }


RUNNERS = {
    "nncoss": run_nncoss_llm,
    "llama.cpp": run_llama_cpp,
    "ncnn_llm": run_ncnn_llm,
    "ncnn-MoE-Runtime": run_ncnn_moe,
}


def precision_for(spec: dict) -> str:
    return spec.get("precision", "approximate" if spec.get("approximate") else "exact")


def compare_rates(nn: dict, competitors: list[dict], basis: str) -> dict:
    """Compare only rates whose timers stop at the same boundary."""
    if basis == "through_first_token":
        if not nn.get("ttft_ms"):
            return {"status": "unverified", "reason": "need measured nncoss TTFT for all rounds"}
        nn_pf = statistics.median(nn["prompt_tokens"] * 1000 / ms for ms in nn["ttft_ms"]["samples"])
    else:
        nn_pf = nn["prefill"]["p50"]
    best_pf = max(competitors, key=lambda e: e["prefill"]["p50"])
    best_dc = max(competitors, key=lambda e: e["decode"]["p50"])
    return {
        "status": "compared",
        "prefill_basis": basis,
        "nncoss_prefill": nn_pf,
        "best_comp_prefill": best_pf["prefill"]["p50"],
        "best_comp_prefill_name": best_pf["id"],
        "prefill_ratio": round(nn_pf / best_pf["prefill"]["p50"], 3),
        "nncoss_decode": nn["decode"]["p50"],
        "best_comp_decode": best_dc["decode"]["p50"],
        "best_comp_decode_name": best_dc["id"],
        "decode_ratio": round(nn["decode"]["p50"] / best_dc["decode"]["p50"], 3),
    }


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append(f"## {report.get('title', '跨框架同机横评')}")
    lines.append("")
    meta = report.get("metadata", {})
    lines.append(f"- **平台**：{meta.get('platform', platform.platform())}")
    lines.append(f"- **轮次策略**：正序/倒序交替 {report.get('rounds', 3)} 轮，报告 P50 / P95 / CV")
    lines.append("- 生成总数包含首 token，Decode 步数为生成总数减一。")
    lines.append("- 明细保留各引擎原始读数。ncnn_llm 和 ncnn-MoE-Runtime 的提示计时含首 token，"
                 "倍率按 nncoss 每轮提示长度除以实测 TTFT 后的中位数计算，和 llama.cpp 的纯 Prefill 分列。")
    lines.append("- llama-bench 与 benchllm 各自构造输入，benchllm 还包含分词。MoE 的 GPU 路径使用 hybrid。")
    lines.append("")
    if report.get("frameworks"):
        lines.append("### 参评框架与构建元数据")
        lines.append("")
        lines.append("| 框架 | 仓库 | 分支/提交 | 构建参数 | 状态 |")
        lines.append("|---|---|---|---|---|")
        for name, fw in report["frameworks"].items():
            lines.append(
                f"| `{name}` | {fw.get('repo', '-')} | `{fw.get('commit', '-')}` | "
                f"`{fw.get('build_flags', '-')}` | {fw.get('status', 'ok')} |"
            )
        lines.append("")

    lines.append("### 可比任务横评结果（P50 tokens/s 与相对最快可比对手倍率）")
    lines.append("")
    lines.append("| 任务 / 模型 / 设备 / 上下文 | 框架 | 精度 | Prefill P50 (tok/s) | Decode P50 (tok/s) | TTFT P50 (ms) | Decode CV | 峰值显存 (MB) | 状态 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|")
    for task in report.get("tasks", []):
        label = task["label"].replace("|", r"\|")
        for entry in task.get("entries", []):
            if entry["status"] != "ok":
                lines.append(f"| {label} | `{entry['framework']}` | {entry.get('precision', '-')} | - | - | - | - | - | {entry['status']}: {entry.get('reason', '')} |")
            else:
                pf = entry["prefill"]["p50"]
                dc = entry["decode"]["p50"]
                ttft = f"{entry['ttft_ms']['p50']:.1f}" if entry.get("ttft_ms") else "未实测"
                cv = f"{entry['decode']['cv']*100:.1f}%"
                vram = f"{entry['peak_vram_mb']:.0f}" if entry.get("peak_vram_mb") else "-"
                lines.append(f"| {label} | `{entry['framework']}` | {entry.get('precision', 'exact')} | {pf:.1f} | {dc:.1f} | {ttft} | {cv} | {vram} | ok |")

    lines.append("")
    lines.append("### 相对最快可比对手倍率汇总")
    lines.append("")
    lines.append("| 任务 | nncoss Prefill | 最快对手 Prefill | Prefill 倍率 | nncoss Decode | 最快对手 Decode | Decode 倍率 | 判定 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for task in report.get("tasks", []):
        summary = task.get("summary", {})
        label = task["label"].replace("|", r"\|")
        for s in summary.get("comparisons", [summary]):
            if s.get("status") != "compared":
                lines.append(f"| {label} | - | - | - | - | - | - | 未完整对照（{s.get('reason', 'missing')}） |")
                continue
            basis = "含首 token" if s.get("prefill_basis") == "through_first_token" else "纯 Prefill"
            verdict = "两项吞吐均较高" if min(s["prefill_ratio"], s["decode_ratio"]) > 1.0 else "持平或有落后项"
            lines.append(
                f"| {label}（{basis}） | {s['nncoss_prefill']:.1f} | {s['best_comp_prefill']:.1f} ({s['best_comp_prefill_name']}) | "
                f"**{s['prefill_ratio']:.2f}×** | {s['nncoss_decode']:.1f} | {s['best_comp_decode']:.1f} ({s['best_comp_decode_name']}) | "
                f"**{s['decode_ratio']:.2f}×** | {verdict} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON comparison spec")
    ap.add_argument("--out", required=True, help="Output compare.json path")
    ap.add_argument("--md", default=None, help="Optional Markdown summary output path")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rounds = int(cfg.get("rounds", 3))
    frameworks = cfg["frameworks"]
    report: dict = {
        "schema_version": 2,
        "title": cfg.get("title", "跨框架同机横评"),
        "rounds": rounds,
        "metadata": cfg.get("metadata", {}),
        "frameworks": frameworks,
        "tasks": [],
    }

    for task in cfg["tasks"]:
        label = task["label"]
        candidates = task["candidates"]
        acc: dict[str, dict] = {}
        for c in candidates:
            fid = c["id"]
            if fid in acc:
                raise ValueError(f"{label}: duplicate candidate {fid}")
            fw = frameworks[c["framework"]]
            if fw.get("status") != "ok" or not c.get("model_path") or not Path(c["model_path"]).exists():
                acc[fid] = {
                    "id": fid,
                    "framework": c["framework"],
                    "precision": precision_for(c),
                    "status": "unverified",
                    "reason": fw.get("reason") or f"missing model or binary ({c.get('model_path')})",
                }
            else:
                acc[fid] = {
                    "id": fid,
                    "framework": c["framework"],
                    "precision": precision_for(c),
                    "status": "ok",
                    "pf": [],
                    "dc": [],
                    "ttft": [],
                    "rss": [],
                    "vram": [],
                    "hashes": [],
                    "prompt_hashes": [],
                }

        active = [c for c in candidates if acc[c["id"]]["status"] == "ok"]
        for r in range(rounds):
            order = active if (r % 2 == 0) else list(reversed(active))
            for c in order:
                fid = c["id"]
                if acc[fid]["status"] != "ok":
                    continue
                fw = frameworks[c["framework"]]
                runner = RUNNERS[fw["runner"]]
                try:
                    acc[fid]["prompt_tokens"], acc[fid]["decode_tokens"] = workload(c)
                    res = runner(fw, c, r)
                    ttft = res.get("ttft_ms")
                    for key in ("prefill_tps", "decode_tps", "ttft_ms"):
                        value = res.get(key)
                        if key == "ttft_ms" and value is None:
                            continue
                        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                            raise ValueError(f"invalid {key}: {value!r}")
                    acc[fid]["pf"].append(res["prefill_tps"])
                    acc[fid]["dc"].append(res["decode_tps"])
                    if ttft is not None:
                        acc[fid]["ttft"].append(ttft)
                    if res.get("peak_rss_mb"):
                        acc[fid]["rss"].append(res["peak_rss_mb"])
                    if res.get("peak_vram_mb"):
                        acc[fid]["vram"].append(res["peak_vram_mb"])
                    if isinstance(res.get("greedy_hash"), str) and res["greedy_hash"].strip():
                        acc[fid]["hashes"].append(res["greedy_hash"])
                    if res.get("prompt_hash"):
                        acc[fid]["prompt_hashes"].append(res["prompt_hash"])
                    ttft_text = f"{ttft:.1f}ms" if ttft is not None else "unmeasured"
                    print(f"[r{r+1}/{rounds}] {label} | {fid:24s} pf={res['prefill_tps']:7.1f} dc={res['decode_tps']:6.1f} ttft={ttft_text}", flush=True)
                except Exception as exc:
                    acc[fid]["status"] = "failed"
                    acc[fid]["reason"] = str(exc)[:300]
                    print(f"[r{r+1}/{rounds}] {label} | {fid:24s} FAILED: {exc}", flush=True)

        entries = []
        for c in candidates:
            a = acc[c["id"]]
            if a["status"] == "ok" and (rounds < 3 or len(a["pf"]) != rounds or len(a["dc"]) != rounds):
                a.update(status="unverified", reason="need at least 3 complete rounds")
            if a["status"] == "ok" and a["framework"] == "nncoss" and a["precision"] == "exact":
                if len(a["hashes"]) != rounds or len(set(a["hashes"])) != 1:
                    a.update(status="unverified", reason="missing or inconsistent Exact tokens_hash across rounds")
            if a["status"] == "ok" and a["prompt_hashes"] and (
                    len(a["prompt_hashes"]) != rounds or len(set(a["prompt_hashes"])) != 1):
                a.update(status="unverified", reason="inconsistent prompt_hash across rounds")
            if a["status"] != "ok":
                entries.append({k: a[k] for k in ("id", "framework", "precision", "status", "reason",
                                                   "prompt_tokens", "decode_tokens", "pf", "dc", "ttft", "hashes") if k in a})
            else:
                entries.append({
                    "id": a["id"],
                    "framework": a["framework"],
                    "precision": a["precision"],
                    "status": "ok",
                    "prompt_tokens": a["prompt_tokens"],
                    "decode_tokens": a["decode_tokens"],
                    "prefill": summarize(a["pf"]),
                    "decode": summarize(a["dc"]),
                    "ttft_ms": summarize(a["ttft"]) if len(a["ttft"]) == rounds else None,
                    **({"partial_ttft_ms": a["ttft"]} if 0 < len(a["ttft"]) < rounds else {}),
                    "peak_rss_mb": round(max(a["rss"]), 1) if a["rss"] else None,
                    "peak_vram_mb": round(max(a["vram"]), 1) if a["vram"] else None,
                    "greedy_hashes": a["hashes"],
                    "prompt_hash": next(iter(a["prompt_hashes"]), None),
                })

        # Compute summary ratio vs fastest comparable competitor (Exact nncoss primary)
        nn_ok = [e for e in entries if e["framework"] == "nncoss" and e["status"] == "ok" and e.get("precision") == "exact"]
        comp_ok = [e for e in entries if e["framework"] != "nncoss"]
        sizes = {(e.get("prompt_tokens"), e.get("decode_tokens")) for e in nn_ok + comp_ok}
        prompts = {e["prompt_hash"] for e in nn_ok + comp_ok if e.get("prompt_hash")}
        if len(prompts) > 1:
            summary = {"status": "unverified", "reason": "different prompt_hash across candidates"}
        elif len(nn_ok) == 1 and comp_ok and len(sizes) == 1 and all(e["status"] == "ok" for e in comp_ok):
            nn = nn_ok[0]
            groups = {}
            for entry in comp_ok:
                runner = frameworks[entry["framework"]]["runner"]
                basis = "through_first_token" if runner in ("ncnn_llm", "ncnn-MoE-Runtime") else "prefill"
                groups.setdefault(basis, []).append(entry)
            comparisons = [compare_rates(nn, group, basis) for basis, group in groups.items()]
            summary = comparisons[0] if len(comparisons) == 1 else {"status": "separate", "comparisons": comparisons}
        else:
            summary = {
                "status": "unverified",
                "reason": "need one stable Exact nncoss result and complete competitors with matching prompt/decode counts",
            }
        report["tasks"].append({"label": label, "entries": entries, "summary": summary})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
