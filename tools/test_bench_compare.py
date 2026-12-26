"""Offline checks for benchmark parsing, eligibility and reporting."""
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench_compare as bench


class BenchCompareTest(unittest.TestCase):
    def parse(self, runner, stdout):
        proc = subprocess.CompletedProcess([], 0, stdout, "")
        spec = dict(prompt_tokens=24, gen_tokens=8, model_path=__file__, device="cpu")
        with patch.object(bench, "run_with_vram", return_value=(proc, None, 0)) as run:
            result = runner({"exe": "mock"}, spec, 0)
            self.cmd = run.call_args.args[0]
            return result

    def test_llama_depth_and_unmeasured_ttft(self):
        rows = [dict(n_prompt=p, n_gen=g, n_depth=d, avg_ts=t)
                for p, g, d, t in [(24, 0, 24, 9), (0, 7, 0, 99), (24, 0, 0, 120), (0, 8, 24, 5), (0, 7, 24, 20)]]
        res = self.parse(bench.run_llama_cpp, json.dumps(rows))
        self.assertEqual(self.cmd[self.cmd.index("-n") + 1], "7")
        self.assertEqual((res["prefill_tps"], res["decode_tps"], res["ttft_ms"]), (120, 20, None))
        for bad in (rows[:-1], rows + rows[-1:]):
            with self.assertRaises(ValueError):
                self.parse(bench.run_llama_cpp, json.dumps(bad))

    def test_ncnn_unmeasured_ttft(self):
        output = (
            "Threads = 1, PP = 24, TG = 7, Loop = 1, Vulkan = off\n"
            '  prompt: "example..." (24 tokens, exact)\n'
            "  pass 1: pp = 200.00 ms   tg = 350.00 ms (7/7 tok, 50.00 ms/tok)\n"
            "  SUMMARY pp24: (120 tokens/s)\n  SUMMARY tg7: (20 tokens/s)"
        )
        self.assertIsNone(self.parse(bench.run_ncnn_llm, output)["ttft_ms"])
        self.assertEqual(self.cmd[-2:], ["24", "7"])
        for bad in (output.replace("pp24", "pp256"), output.replace("tg7", "tg8"),
                    output.replace("7/7", "6/7"), output.replace("24 tokens", "23 tokens"),
                    output.replace("off", "on"), output.replace("Loop = 1", "Loop = 2"),
                    output.replace("Threads = 1", "Threads = 2"), output + output,
                    "SUMMARY pp24: (120 tokens/s)\nSUMMARY tg7: (20 tokens/s)", "prefill 120 t/s\ndecode 20 t/s"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(bench.run_ncnn_llm, bad)

    def test_moe_measured_counts(self):
        timing = dict(input_tokens=24, output_tokens=8, prompt_tps=120, gen_tps=20)
        done = dict(ok=True, stop="max_tokens", tokens=8, timing=timing)
        self.assertIs(bench.moe_timing(done, 24, 7), timing)
        explicit = dict(prompt_tokens=24, decode_tokens=7)
        self.assertEqual(bench.moe_timing(dict(done, timing=explicit), 24, 7), explicit)
        for bad in (dict(done, ok=False), dict(done, stop="stop_token"), dict(done, tokens=7),
                    dict(done, tokens=8.0), dict(done, timing=dict(timing, output_tokens=7)),
                    dict(done, timing=dict(timing, input_tokens=23)), dict(done, timing=dict(timing, output_tokens=8.0)),
                    dict(done, timing=dict(timing, prompt_tokens=24, decode_tokens=8)),
                    dict(done, timing={"input_tokens": 24}), dict(done, timing={})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.moe_timing(bad, 24, 7)

    def test_total_generation_and_measured_steps(self):
        row = dict(prompt_tokens=24, gen_tokens=8, device="cpu", precision="exact",
                   prefill_tps=120, decode_tps=20, ttft_p50_ms=10)
        self.parse(bench.run_nncoss_llm, json.dumps({"results": [dict(row, decode_tokens=7)]}))
        self.assertEqual(self.cmd[self.cmd.index("--gen") + 1], "8")
        for bad in (row, dict(row, decode_tokens=8), dict(row, decode_tokens=0)):
            with self.assertRaisesRegex(ValueError, "decode_tokens"):
                self.parse(bench.run_nncoss_llm, json.dumps({"results": [bad]}))

    def test_nncoss_rejects_mislabeled_exact(self):
        row = dict(prompt_tokens=24, gen_tokens=8, device="cpu", precision="approximate",
                   prefill_tps=120, decode_tps=20, ttft_p50_ms=10)
        with self.assertRaisesRegex(ValueError, "precision"):
            self.parse(bench.run_nncoss_llm, json.dumps({"results": [row]}))

    def report(self, rounds=3, approximate=False, rate=20, partial=False, last_hash="abc", other_gen=8, mixed=False):
        candidates = [dict(id=f, framework=f, model_path=__file__, prompt_tokens=24, gen_tokens=8)
                      for f in ("nncoss", "llama.cpp")]
        candidates[0]["approximate"] = approximate
        candidates[1]["gen_tokens"] = other_gen
        frameworks = {c["id"]: dict(status="ok", runner="mock") for c in candidates}
        if mixed:
            candidates.append(dict(candidates[1], id="moe", framework="moe"))
            frameworks["moe"] = dict(status="ok", runner="ncnn-MoE-Runtime")
        cfg = dict(rounds=rounds, frameworks=frameworks, tasks=[dict(label="test | p24", candidates=candidates)])

        def run(fw, spec, r):
            if spec["id"] == "nncoss":
                return dict(prefill_tps=120, decode_tps=20, ttft_ms=10.0001 + r, greedy_hash=last_hash if r == 2 else "abc")
            return dict(prefill_tps=100, decode_tps=rate if r == 2 else 20, ttft_ms=10 if partial and r == 1 else None)

        with patch.dict(bench.RUNNERS, {"mock": run, "ncnn-MoE-Runtime": run}), redirect_stdout(io.StringIO()), \
                patch.object(sys, "argv", ["compare", "--config", "cfg", "--out", "out"]), \
                patch.object(Path, "read_text", return_value=json.dumps(cfg)), patch.object(Path, "write_text") as save:
            self.assertEqual(bench.main(), 0)
        return json.loads(save.call_args.args[0])

    def test_markdown_and_samples(self):
        report = self.report()
        task = report["tasks"][0]
        self.assertEqual(task["summary"]["status"], "compared")
        self.assertEqual([e["decode_tokens"] for e in task["entries"]], [7, 7])
        self.assertEqual(task["entries"][0]["ttft_ms"]["samples"], [10.0001, 11.0001, 12.0001])
        self.assertIsNone(task["entries"][1]["ttft_ms"])
        md = bench.render_markdown(report)
        self.assertIn("未实测", md)
        self.assertNotIn("两项吞吐均较高", md)
        entry = self.report(partial=True)["tasks"][0]["entries"][1]
        self.assertIsNone(entry["ttft_ms"])
        self.assertEqual(entry["partial_ttft_ms"], [10])

    def test_separate_timer_boundaries(self):
        report = self.report(mixed=True)
        summary = report["tasks"][0]["summary"]
        self.assertEqual(summary["status"], "separate")
        pure, full = summary["comparisons"]
        self.assertEqual((pure["nncoss_prefill"], pure["best_comp_prefill_name"]), (120, "llama.cpp"))
        self.assertEqual(full["best_comp_prefill_name"], "moe")
        self.assertAlmostEqual(full["nncoss_prefill"], 24000 / 11.0001)
        self.assertEqual(bench.compare_rates({}, [], "through_first_token")["status"], "unverified")
        md = bench.render_markdown(report)
        self.assertIn(r"test \| p24（含首 token）", md)
        self.assertIn(r"test \| p24（纯 Prefill）", md)

    def test_no_approximate_or_incomplete_comparison(self):
        for opts in [{"approximate": True}, {"rounds": 2}, {"last_hash": None}, {"last_hash": "def"},
                     {"other_gen": 1}, {"other_gen": 9}] + [
                {"rate": x} for x in (None, 0, -1, float("inf"), float("nan"))]:
            with self.subTest(opts=opts):
                task = self.report(**opts)["tasks"][0]
                self.assertEqual(task["summary"]["status"], "unverified")
                if "rate" in opts:
                    self.assertEqual(task["entries"][1]["dc"], [20, 20])


if __name__ == "__main__":
    unittest.main()
