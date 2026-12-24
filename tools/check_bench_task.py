"""Exercise the real vision loaders, using an explicit local passthrough plugin store."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile


def check(ok, details):
    if not ok:
        raise AssertionError(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("nncoss", "plugin-dir", "image", "model"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    check(args.cycles > 0, "need at least one cycle")
    root = Path(__file__).resolve().parents[1] / "tmp"
    root.mkdir(exist_ok=True)
    store = args.plugin_dir.resolve(strict=True)
    common = [str(args.nncoss.resolve(strict=True)), "bench", "task",
              "--model", str(args.model.resolve(strict=True)),
              "--image", str(args.image.resolve(strict=True)), "--device", "cpu",
              "--warmup", "1", "--rounds", "3", "--json"]
    modes = ["direct", "registry", "static", "plugin"]
    expected = dict(zip(modes, ["vision", "vision", "bench-static-vision", "vision-plugin-bench"]))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        def run(mode, directory, *extra, threshold=args.score_threshold):
            return subprocess.run(
                common + ["--path", mode, "--plugin-dir", str(directory),
                          "--score-threshold", str(threshold), *extra],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=tmp, timeout=120,
                env={**os.environ, "NNCOSS_THREADS": "2"})

        for mode, flags in (("plugin", ["--kind", "vision"]),
                            ("plugin", ["--kind", expected["plugin"]]),
                            ("registry", ["--kind", expected["plugin"]]),
                            ("static", ["--kind", "vision"]),
                            ("direct", ["--rounds", "0"])):
            bad = run(mode, tmp, *flags)
            check(bad.returncode != 0 and "panicked" not in bad.stderr, bad)
        empty = run("direct", tmp, threshold=1.0)
        empty.check_returncode()
        row = json.loads(empty.stdout)
        if row["objects"] == 0:
            check(row["output_hash"] is None, row)
        hashes = set()
        for cycle in range(args.cycles):
            for mode in modes if cycle % 2 == 0 else reversed(modes):
                flags = ["--kind", expected["plugin"]] if mode == "plugin" else []
                result = run(mode, store, *flags)
                result.check_returncode()
                row = json.loads(result.stdout)
                check(row["path"] == mode and row["task_kind"] == expected[mode], row)
                check(row["precision"] == "exact" and row["threads"] == 2, row)
                check(row["verified_rounds"] == 4 and len(row["samples_ms"]) == 3, row)
                check(math.isclose(statistics.median(row["samples_ms"]), row["p50_ms"]), row)
                check(row["objects"] > 0 and row["output_hash"], "need a non-empty detection scene")
                bd = row.get("load_breakdown_ms")
                check(isinstance(bd, dict), row)
                for k in ("discover_ms", "integrity_ms", "dlopen_ms", "model_open_ms"):
                    check(isinstance(bd.get(k), (int, float)) and math.isfinite(bd[k]) and bd[k] >= 0.0, (mode, bd))
                if mode == "plugin":
                    check(bd["integrity_ms"] > 0.0 and bd["dlopen_ms"] > 0.0, (mode, bd))
                hashes.add(row["output_hash"])
                check(len(hashes) == 1, (mode, hashes))
                print(json.dumps(dict(cycle=cycle, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
