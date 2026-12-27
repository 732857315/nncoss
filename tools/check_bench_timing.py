"""Exercise nncoss pack and bench llm on local synthetic fixtures. No downloads."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import check_wasm


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def run(exe, tmp):
    def cli(model, *args):
        return subprocess.run(
            [str(exe), "bench", "llm", "--device", "cpu", "--model", str(model),
             "--json", *args], cwd=tmp, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            env={**os.environ, "NNCOSS_THREADS": "2"}, timeout=90)

    models = check_wasm.build_tiny_packages(exe)
    ids = Path(tmp) / "ids.txt"
    def replay(*extra):
        return cli(models[0], "--prompt-ids", str(ids), "--gen", "4", "--rounds", "1", *extra)
    for bad in ("", "1,", "1,-1", "too big", "0,4294967295"):
        ids.write_text(bad, encoding="ascii")
        out = replay()
        check(out.returncode != 0 and "--prompt-ids" in out.stderr and "panicked" not in out.stderr, out)
    prompts = []
    for tokens in ("1, 2,3,4\n", "4,3,2,1"):
        ids.write_text(tokens, encoding="ascii")
        out = replay()
        out.check_returncode()
        row, = json.loads(out.stdout)["results"]
        check(row["prompt_tokens"] == 4 and row["key"].endswith("|ids=" + row["prompt_hash"]), row)
        prompts.append(row["prompt_hash"])
    check(prompts[0] != prompts[1], prompts)
    check(replay("--prompt-tokens", "4").returncode != 0, "ambiguous prompt")
    # Tiny packages have 128 positions. The first output needs no extra KV slot.
    for gen in (1, 4):
        limit = 128 - (gen - 1)
        out = cli(models[0], "--prompt-tokens", f"{limit + 1},{limit},8", "--gen", str(gen),
                  "--rounds", "1", "--warmup", "0")
        out.check_returncode()
        skipped, full, short = json.loads(out.stdout)["results"]
        check("128" in skipped["skipped"] and "tokens_hash" not in skipped, skipped)
        check(full["prompt_tokens"] == limit and full["decode_tokens"] == gen - 1, full)
        check(short["prompt_tokens"] == 8 and short["tokens_hash"], short)
    for model in models:
        for gen in (1, 8):
            out = cli(model, "--prompt-tokens", "8,16", "--gen", str(gen),
                      "--warmup", "1", "--rounds", "3")
            out.check_returncode()
            rows = json.loads(out.stdout)["results"]
            check([r["prompt_tokens"] for r in rows] == [8, 16], rows)
            for r in rows:
                pf, tt, dc = (r[k + "_samples_ms"] for k in ("prefill", "ttft", "decode"))
                check(r["precision"] == "exact" and r["tokens_hash"], r)
                check(len(pf) == len(tt) == r["rounds"] == 3 and r["warmup"] == 1, r)
                check(r["decode_tokens"] == gen - 1 and r["gen_tokens"] == gen, r)
                check(all(0 < p <= t < math.inf for p, t in zip(pf, tt)), r)
                check(r["cold_ttft_ms"] > 0, r)
                for phase, values in (("prefill", pf), ("ttft", tt), ("decode", dc)):
                    if not values:
                        check(phase == "decode" and r["decode_p50_ms"] is None and r["decode_p95_ms"] is None, r)
                        continue
                    p50 = statistics.median(values)
                    p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
                    check(math.isclose(r[phase + "_p50_ms"], p50), r)
                    check(math.isclose(r[phase + "_p95_ms"], p95), r)
                check(math.isclose(r["prefill_tps"], r["prompt_tokens"] * 1000 / statistics.median(pf)), r)
                if gen == 1:
                    check(dc == [] and all(r[k] is None for k in
                          ("decode_tps", "decode_p95_tps", "decode_mean_tps", "cv")), r)
                else:
                    check(len(dc) == 3 and min(dc) > 0, r)
                    check(math.isclose(r["decode_tps"], (gen - 1) * 1000 / statistics.median(dc)), r)
                print(json.dumps(r, ensure_ascii=False, allow_nan=False))
    for flag, value in (("--gen", "0"), ("--rounds", "0"), ("--prompt-tokens", "0"),
                        ("--prompt-tokens", "8,0"), ("--prompt-tokens", "")):
        out = cli(models[0], flag, value)
        check(out.returncode != 0 and flag in out.stderr and "panicked" not in out.stderr, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nncoss", required=True, type=Path)
    binary = parser.parse_args().nncoss.resolve(strict=True)
    temp_root = check_wasm.ROOT / "tmp"
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_root) as directory:
        check_wasm.WORK = Path(directory)
        run(binary, directory)
