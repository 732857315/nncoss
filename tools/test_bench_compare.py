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
        output = "SUMMARY pp24: (120 tokens/s)\nSUMMARY tg7: (20 tokens/s)"
        self.assertIsNone(self.parse(bench.run_ncnn_llm, output)["ttft_ms"])
        self.assertEqual(self.cmd[-2:], ["24", "7"])
        for bad in (output.replace("pp24", "pp256"), output.replace("tg7", "tg8"), "prefill 120 t/s\ndecode 20 t/s"):
            with self.assertRaises(ValueError):
                self.parse(bench.run_ncnn_llm, bad)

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

    def report(self, rounds=3, approximate=False, rate=20, partial=False, last_hash="abc", other_gen=8):
        candidates = [dict(id=f, framework=f, model_path=__file__, prompt_tokens=24, gen_tokens=8)
                      for f in ("nncoss", "llama.cpp")]
        candidates[0]["approximate"] = approximate
        candidates[1]["gen_tokens"] = other_gen
        frameworks = {c["id"]: dict(status="ok", runner="mock") for c in candidates}
        cfg = dict(rounds=rounds, frameworks=frameworks, tasks=[dict(label="test", candidates=candidates)])

        def run(fw, spec, r):
            if spec["id"] == "nncoss":
                return dict(prefill_tps=120, decode_tps=20, ttft_ms=10.0001 + r, greedy_hash=last_hash if r == 2 else "abc")
            return dict(prefill_tps=100, decode_tps=rate if r == 2 else 20, ttft_ms=10 if partial and r == 1 else None)

        with patch.dict(bench.RUNNERS, mock=run), redirect_stdout(io.StringIO()), \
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
