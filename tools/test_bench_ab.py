"""Offline regression tests for bench_ab's verdicts, CLI reports and measurements."""
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import bench_ab as ab
else:
    import bench_ab as ab


def benchmark(**overrides):
    return {
        "name": "direct vs plugin",
        "cmd_a": ["A"],
        "cmd_b": ["B"],
        "metrics": [{"name": "latency", "key": "timing.ms"}],
        "hash_key": "exact",
        **overrides,
    }


def output(ms=100, exact="abc"):
    return json.dumps({"timing": {"ms": ms}, "exact": exact})


class BenchABTest(unittest.TestCase):
    def check(self, cases, expected, responses=None, extra=(), real=False):
        """Exercise the CLI with in-memory config and reports, without a GPU."""
        commands = []

        def run(cmd, **kwargs):
            commands.append(cmd[0])
            stdout = responses(cmd[0], len(commands)) if responses else output()
            return subprocess.CompletedProcess(cmd, 0, stdout, "")

        argv = ["bench_ab", "--config", "in", "--out", "out", "--md", "summary",
                "--rounds", "2", "--max-rounds", "4", "--step", "1", *extra]
        runner = contextlib.nullcontext() if real else patch.object(subprocess, "run", run)
        with patch.object(sys, "argv", argv), runner, patch.object(ab, "poll_vram"), \
                patch.object(Path, "read_text", return_value=json.dumps({"cases": cases})), \
                patch.object(Path, "mkdir"), patch.object(Path, "write_text") as write, \
                contextlib.redirect_stdout(io.StringIO()):
            rc = ab.main()
        self.assertEqual(rc, expected)
        self.report = json.loads(write.call_args_list[0].args[0])
        self.md = write.call_args_list[1].args[0]
        self.commands = commands
        self.assertEqual(self.report["overall_status"], ["PASS", "FAIL", "INCONCLUSIVE"][rc])
        self.assertIn(f"**{self.report['overall_status']}**", self.md)
        if self.report["cases"]:
            return self.report["cases"][0]

    def test_empty_evidence_is_not_a_pass(self):
        for cases in ([], [benchmark(metrics=[])], [benchmark(metrics=[
                {"name": "unused", "key": "timing.ms", "gate": False}])]):
            with self.subTest(cases=cases):
                self.check(cases, 2)

    def test_reject_invalid_control_parameters_before_running(self):
        for args in (("--rounds", "1"), ("--step", "0"), ("--max-rounds", "1"),
                     ("--ci-rel", "nan"), ("--ci-rel", "-1")):
            with self.subTest(args=args):
                self.check([benchmark()], 2, extra=args)
                self.assertEqual(self.commands, [])

    def test_invalid_metric_spec_does_not_duplicate_samples(self):
        for specs in ([{"name": "m", "key": "timing.ms"}] * 2,
                      [{"name": "m", "key": "timing.ms", "source": "typo"}],
                      [{"name": "m", "key": "timing.ms", "gate": "false"}]):
            with self.subTest(specs=specs):
                self.check([benchmark(metrics=specs)], 2)
                self.assertEqual(self.commands, [])

    def test_alternation_and_equality(self):
        result = self.check([benchmark()], 0)
        self.assertIs(result["hash_match"], True)
        self.assertEqual(self.commands, ["A", "B", "B", "A"])

    def test_same_binary_needs_a_path_difference(self):
        case = benchmark(cmd_a=["bench"], cmd_b=["bench"])
        self.check([case], 2)
        self.assertIn("IDENTICAL_COMMAND_AND_ENV", self.md)
        case.update(env_a={"BENCH_MODE": "direct"}, env_b={"BENCH_MODE": "plugin"})
        self.check([case], 0)

    def test_exact_payload_comparison_preserves_json_type(self):
        self.check([benchmark()], 0, lambda *_: output(exact=[1, 2]))
        self.check([benchmark()], 1, lambda side, _: output(exact=[1] if side == "A" else "[1]"))
        self.check([benchmark()], 2, lambda *_: output(exact=[]))

    def test_missing_hash_key_and_payload(self):
        case = benchmark()
        del case["hash_key"]
        for spec, payload in ((case, output()), (benchmark(), '{"timing":{"ms":1}}'),
                              (benchmark(), output(exact=None)), (benchmark(), output(exact=" ")),
                              (benchmark(), output(exact=False))):
            with self.subTest(payload=payload):
                result = self.check([spec], 2, lambda *args: payload)
                self.assertIsNone(result["hash_match"])
                self.assertIn("未验证", self.md)

    def test_one_missing_digest_invalidates_exact(self):
        result = self.check([benchmark()], 2, lambda _, i: output(exact=None if i == 3 else "ok"))
        self.assertIsNone(result["hash_match"])
        self.assertEqual(result["hashes_b"], ["ok", None])

    def test_mismatch_takes_precedence_over_missing_evidence(self):
        result = self.check([benchmark(), benchmark(metrics=[])], 1, lambda side, _: output(exact=side))
        self.assertIs(result["hash_match"], False)
        self.assertIn("FAIL(HASH)", self.md)

    def test_missing_gpu_sample_is_not_zero(self):
        vram = {"name": "GPU", "source": "vram_mb"}
        for gpu in (True, False):
            with self.subTest(gpu=gpu):
                result = self.check([benchmark(gpu=gpu, metrics=[vram])], 2)
                self.assertEqual(result["metrics"]["GPU"]["n"], 0)
                self.assertIn("INCONCLUSIVE(MISSING)", self.md)

    def test_missing_optional_measurement_cannot_claim_pass(self):
        case = benchmark()
        case["metrics"].append({"name": "GPU", "source": "vram_mb", "gate": False})
        result = self.check([case], 0)
        self.assertEqual(result["metrics"]["GPU"]["verdict"], "INFO(MISSING)")

    def test_non_numeric_and_missing_results(self):
        for value in (True, None, "bad", "NaN", "inf"):
            with self.subTest(value=value):
                self.check([benchmark()], 2, lambda side, _: output(value if side == "B" else 100))
        self.check([benchmark()], 2, lambda *_: "")
        self.check([benchmark()], 2, lambda *_: '{"exact":"abc"}')

    def test_tiny_reproducible_regression_both_directions(self):
        for higher, value in ((False, 100.00005), (True, 99.99995)):
            case = benchmark()
            case["metrics"][0]["higher_is_better"] = higher
            result = self.check([case], 1, lambda side, _: output(value if side == "B" else 100))
            st = result["metrics"]["latency"]
            self.assertEqual(st["verdict"], "FAIL(REGRESSION)")
            self.assertEqual(st["b"]["samples"], [value, value])
            self.assertNotEqual(st["delta_rel_pct"], 0.0)

    def test_uncertain_slowdown_repeats_even_with_narrow_ci(self):
        def vary(side, i):
            return output(100 if side == "A" else 100 + (0.01 if i % 2 else -0.01))
        result = self.check([benchmark()], 2, vary)
        st = result["metrics"]["latency"]
        self.assertLess(st["ci95_rel_pct"], 1.0)
        self.assertEqual(st["n"], 4)
        self.assertEqual(st["verdict"], "INCONCLUSIVE(NOISY)")

    def test_pass_does_not_hide_inconclusive_case(self):
        self.check([benchmark(), benchmark(metrics=[])], 2)
        self.assertIn("no metrics configured", self.md)

    def test_unpaired_samples_rejected(self):
        result = ab.analyze_ab([10, 10, 10], [10, 10], False)
        self.assertEqual(result["status"], "insufficient")

    def test_real_python_child_last_line_and_failed_command(self):
        def cmd(ms):
            return [sys.executable, "-B", "-c", f"print('progress'); print({output(ms)!r})"]
        case = benchmark(cmd_a=cmd(10), cmd_b=cmd(9))
        self.check([case], 0, real=True)
        case["cmd_b"] = [sys.executable, "-B", "-c", "raise SystemExit(7)"]
        self.check([case], 2, real=True)
        self.assertIn("code 7", self.md)

    def test_cross_model_replay_with_same_tokens_hash_is_incomparable(self):
        """Reproduces archived tiny-qwen3 F32 vs INT8 at p8/16, g1/8 sharing identical tokens_hash."""
        for pt, gen in ((8, 1), (8, 8), (16, 1), (16, 8)):
            with self.subTest(prompt_tokens=pt, gen_tokens=gen):
                case = benchmark(
                    metrics=[{"name": "prefill_tps", "key": "results.0.prefill_tps", "higher_is_better": True}],
                    hash_key="results.0.tokens_hash",
                )

                def reply(side, _):
                    is_b = side == "B"
                    return json.dumps({
                        "results": [{
                            "kind": "llm",
                            "model": "tiny-qwen3-int8.nncoss" if is_b else "tiny-qwen3-f32.nncoss",
                            "quant": "int8" if is_b else "f32",
                            "device": "cpu",
                            "precision": "exact",
                            "threads": 4,
                            "warmup": 1,
                            "rounds": 5,
                            "prompt_tokens": pt,
                            "gen_tokens": gen,
                            "prefill_tps": 120.0 if is_b else 100.0,
                            "tokens_hash": "deadbeefcafebabe",
                        }]
                    })

                result = self.check([case], 2, reply)
                self.assertIs(result["hash_match"], True)
                self.assertIs(result["comparability_match"], False)
                self.assertEqual(result["metrics"]["prefill_tps"]["verdict"], "INCONCLUSIVE(INCOMPARABLE)")
                self.assertIn("INCONCLUSIVE(INCOMPARABLE)", self.md)

    def test_comparability_mismatch_across_every_dimension_blocks_pass(self):
        base = {
            "kind": "task_bench",
            "model": "v10.nncoss",
            "quant": "f32",
            "device": "gpu",
            "precision": "exact",
            "threads": 10,
            "warmup": 5,
            "rounds": 15,
            "verified_rounds": 20,
            "prompt_tokens": 256,
            "gen_tokens": 64,
            "score_threshold": 0.25,
            "objects": 29,
            "image": "0003.jpg",
            "image_width": 800,
            "image_height": 600,
            "timing": {"ms": 10.0},
            "exact": "same-digest",
        }
        mutations = [
            ("model", "v10-other.nncoss"),
            ("quant", "int8"),
            ("device", "cpu"),
            ("precision", "approximate"),
            ("threads", 8),
            ("warmup", 3),
            ("rounds", 10),
            ("verified_rounds", 15),
            ("prompt_tokens", 128),
            ("gen_tokens", 32),
            ("score_threshold", 0.5),
            ("objects", 28),
            ("image", "other.jpg"),
            ("image_width", 640),
            ("image_height", 480),
        ]
        for field, bad_val in mutations:
            with self.subTest(field=field, bad_val=bad_val):
                def reply(side, _, f=field, bv=bad_val):
                    row = dict(base)
                    if side == "B":
                        row["timing"] = {"ms": 9.0}  # Strictly faster so only comparability blocks PASS.
                        row[f] = bv
                    return json.dumps(row)

                result = self.check([benchmark()], 2, reply)
                self.assertIs(result["comparability_match"], False)
                self.assertEqual(result["metrics"]["latency"]["verdict"], "INCONCLUSIVE(INCOMPARABLE)")
                self.assertTrue(any(d["key"] == field and d["reason"] == "mismatch" for d in result["comparability_diffs"]))

    def test_subsequent_round_drift_is_incomparable(self):
        base = {
            "model": "v10.nncoss",
            "quant": "f32",
            "device": "cpu",
            "precision": "exact",
            "threads": 8,
            "warmup": 2,
            "rounds": 5,
            "objects": 29,
            "timing": {"ms": 10.0},
            "exact": "same-digest",
        }
        for drift_side in ("A", "B"):
            for field, drifted in (("threads", 4), ("device", "gpu"), ("precision", "approximate"), ("objects", 27)):
                with self.subTest(drift_side=drift_side, field=field):
                    seen = {"A": 0, "B": 0}

                    def reply(side, _, ds=drift_side, f=field, dv=drifted, cnt=seen):
                        idx = cnt[side]
                        cnt[side] += 1
                        row = dict(base)
                        if side == "B":
                            row["timing"] = {"ms": 9.0}
                        if side == ds and idx >= 1:
                            row[f] = dv
                        return json.dumps(row)

                    result = self.check([benchmark()], 2, reply)
                    self.assertIs(result["comparability_match"], False)
                    self.assertEqual(result["metrics"]["latency"]["verdict"], "INCONCLUSIVE(INCOMPARABLE)")
                    self.assertTrue(any(d["key"] == field and d["reason"] == "drift" for d in result["comparability_diffs"]))

    def test_asymmetric_missing_metadata_and_explicit_compare_keys(self):
        def reply_missing_on_b(side, _):
            row = {"timing": {"ms": 9.0 if side == "B" else 10.0}, "exact": "ok", "model": "m.nncoss"}
            if side == "A":
                row["quant"] = "q8_0"
            return json.dumps(row)

        result = self.check([benchmark()], 2, reply_missing_on_b)
        self.assertIs(result["comparability_match"], False)
        self.assertTrue(any(d["key"] == "quant" and d["reason"] == "missing" for d in result["comparability_diffs"]))

        case = benchmark(compare_keys=["custom.required_tag"])
        result2 = self.check([case], 2, lambda side, _: output(9.0 if side == "B" else 10.0))
        self.assertIs(result2["comparability_match"], False)

    def test_different_path_and_task_kind_remain_comparable_when_workload_matches(self):
        def reply(side, _):
            return json.dumps({
                "kind": "task_bench",
                "path": "plugin" if side == "B" else "direct",
                "task_kind": "vision-plugin-bench" if side == "B" else "vision",
                "model": "v10.nncoss",
                "device": "gpu",
                "precision": "exact",
                "threads": 10,
                "warmup": 5,
                "rounds": 15,
                "objects": 29,
                "p50_ms": 9.0 if side == "B" else 10.0,
                "p95_ms": 9.5 if side == "B" else 10.5,
                "fps": 111.0 if side == "B" else 100.0,
                "load_ms": 170.0 if side == "B" else 180.0,
                "first_frame_ms": 48.0 if side == "B" else 52.0,
                "peak_rss_mb": 114.0 if side == "B" else 115.0,
                "load_breakdown_ms": {
                    "discover_ms": 0.1 if side == "B" else 0.0,
                    "integrity_ms": 2.0 if side == "B" else 0.0,
                    "dlopen_ms": 0.4 if side == "B" else 0.0,
                    "model_open_ms": 167.5 if side == "B" else 180.0,
                },
                "exact": "same-digest",
            })

        metrics = [
            {"name": "p50_ms", "key": "p50_ms", "higher_is_better": False, "gate": True},
            {"name": "p95_ms", "key": "p95_ms", "higher_is_better": False, "gate": True},
            {"name": "fps", "key": "fps", "higher_is_better": True, "gate": True},
            {"name": "load_ms", "key": "load_ms", "higher_is_better": False, "gate": True},
            {"name": "first_frame_ms", "key": "first_frame_ms", "higher_is_better": False, "gate": True},
            {"name": "peak_rss_mb", "key": "peak_rss_mb", "higher_is_better": False, "gate": True},
            {"name": "load_discover_ms", "key": "load_breakdown_ms.discover_ms", "gate": False, "diagnostic": True},
            {"name": "load_integrity_ms", "key": "load_breakdown_ms.integrity_ms", "gate": False, "diagnostic": True},
            {"name": "load_dlopen_ms", "key": "load_breakdown_ms.dlopen_ms", "gate": False, "diagnostic": True},
            {"name": "load_model_open_ms", "key": "load_breakdown_ms.model_open_ms", "gate": False, "diagnostic": True},
        ]
        result = self.check([benchmark(metrics=metrics)], 0, reply)
        self.assertIs(result["comparability_match"], True)
        self.assertIs(result["required_metrics_ok"], True)
        self.assertEqual(result["metrics"]["p50_ms"]["verdict"], "PASS")
        self.assertEqual(result["metrics"]["load_integrity_ms"]["verdict"], "DIAGNOSTIC")

    def test_ungated_required_metrics_cannot_pass_even_when_p50_improves_and_p95_first_rss_double(self):
        """Old configs setting gate=false on P95/first_frame/RSS must NOT pass when those double."""
        for doubled_field in ("p95_ms", "first_frame_ms", "peak_rss_mb"):
            for disguised_diag in (False, True):
                with self.subTest(doubled=doubled_field, disguised_diag=disguised_diag):
                    def reply(side, _, df=doubled_field):
                        row = {
                            "kind": "task_bench",
                            "model": "v10.nncoss",
                            "device": "cpu",
                            "precision": "exact",
                            "threads": 6,
                            "warmup": 3,
                            "rounds": 10,
                            "objects": 29,
                            "p50_ms": 80.0 if side == "B" else 100.0,  # P50 improves by 20%
                            "p95_ms": 110.0,
                            "fps": 12.5 if side == "B" else 10.0,
                            "load_ms": 12.0 if side == "B" else 14.0,
                            "first_frame_ms": 100.0,
                            "peak_rss_mb": 60.0,
                            "exact": "same-digest",
                        }
                        if side == "B":
                            row[df] = row[df] * 2.0  # Doubles (+100%) on B!
                        return json.dumps(row)

                    metrics = [
                        {"name": "p50_ms", "key": "p50_ms", "higher_is_better": False, "gate": True},
                        {"name": "fps", "key": "fps", "higher_is_better": True, "gate": True},
                        {"name": "load_ms", "key": "load_ms", "higher_is_better": False, "gate": True},
                        {"name": "p95_ms", "key": "p95_ms", "higher_is_better": False, "gate": doubled_field != "p95_ms", "diagnostic": disguised_diag and doubled_field == "p95_ms"},
                        {"name": "first_frame_ms", "key": "first_frame_ms", "higher_is_better": False, "gate": doubled_field != "first_frame_ms", "diagnostic": disguised_diag and doubled_field == "first_frame_ms"},
                        {"name": "peak_rss_mb", "key": "peak_rss_mb", "higher_is_better": False, "gate": doubled_field != "peak_rss_mb", "diagnostic": disguised_diag and doubled_field == "peak_rss_mb"},
                    ]
                    result = self.check([benchmark(metrics=metrics)], 2, reply)
                    self.assertIs(result["required_metrics_ok"], False)
                    self.assertIn(doubled_field, result["required_metrics_ungated"])
                    self.assertEqual(result["metrics"][doubled_field]["verdict"], "INCONCLUSIVE(REQUIRED_METRIC_UNGATED)")
                    self.assertIn("REQUIRED_METRIC_UNGATED", self.md)

    def test_omitted_required_task_bench_metrics_cannot_pass(self):
        """Omitting p95_ms/first_frame_ms/peak_rss_mb (or vram_mb on GPU) from a task_bench config cannot PASS."""
        def reply(side, _):
            return json.dumps({
                "kind": "task_bench",
                "model": "v10.nncoss",
                "device": "gpu",
                "precision": "exact",
                "threads": 10,
                "warmup": 5,
                "rounds": 15,
                "objects": 29,
                "p50_ms": 12.0 if side == "B" else 13.0,
                "exact": "same-digest",
            })

        case = benchmark(
            gpu=True,
            metrics=[{"name": "p50_ms", "key": "p50_ms", "higher_is_better": False, "gate": True}],
        )
        result = self.check([case], 2, reply)
        self.assertIs(result["required_metrics_ok"], False)
        for req in ("p95_ms", "fps", "load_ms", "first_frame_ms", "peak_rss_mb", "peak_vram_mb"):
            self.assertIn(req, result["required_metrics_missing"])


if __name__ == "__main__":
    unittest.main()
