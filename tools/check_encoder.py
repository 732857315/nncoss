"""从题干提取显式列举的集合，在同一模型上比较有无知识。答案只在核分时使用。"""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tmp" / "check_encoder"
LESSONS = ROOT / "modelbook/knowledge/gaokao-sets.json"
EXAM = ROOT / "modelbook/eval/gaokao/2010-2022_Math_II_MCQs.json"


def numbers(text):
    return [int(n) for n in text.split(",")]


def cases():
    rows = json.loads(EXAM.read_text(encoding="utf8"))["example"]
    # 锁定 2017–2018 年 II 卷中两边都直接列举整数的四个例子。
    for index in (91, 100, 106, 115):
        row = rows[index]
        assert int(row["year"]) > 2016
        stem, *options = row["question"].splitlines()
        left, right = map(numbers, re.findall(r"\\\{([-\d,]+)\\\}", stem))
        op = {"cap": "交", "cup": "并"}[re.search(r"\\(cap|cup)\b", stem)[1]]
        problem = {"op": op, "left": left, "right": right,
                   "universe": sorted(set(left + right))}
        yield index, problem, "个数" in stem.replace(" ", ""), options, row["answer"]


def grade(output, count, options, key):
    if output["unknown"]:
        return "unknown"
    answer = output["included"]
    selected = []
    for line in options:
        letter, raw = line.split(".", 1)
        if count:
            matches = len(answer) == int(raw)
        else:
            matches = answer == sorted(numbers(re.search(r"\\\{([-\d,]+)\\\}", raw)[1]))
        if matches:
            selected.append(letter)
    return "correct" if selected == key else "wrong"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nncoss", type=Path, default=ROOT / "target/release/nncoss")
    parser.add_argument("--wasm", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    model = WORK / "encoder.nncoss"
    book = WORK / "book.json"
    subprocess.run([args.nncoss, "pack", ROOT / "crates/nncoss-encoder/preset",
                    "--out", model, "--force"], check=True)
    original = model.read_bytes()
    wasm = None
    if args.wasm:
        from check_wasm import WasmRuntime
        wasm = WasmRuntime(args.wasm)
        handle, _ = wasm.open(model)

    def compare(request, data=None):
        save = request.get("study", False)
        cmd = [args.nncoss, "run", "--model", model]
        if data:
            cmd += ["--input", data]
        if save:
            cmd += ["--out", book]
        payload = json.dumps(request, ensure_ascii=True)
        result = json.loads(subprocess.check_output([*cmd, payload]))
        binary = book.read_bytes() if save else b""
        if args.gpu:
            assert json.loads(subprocess.check_output([*cmd, "--gpu", payload])) == result
            if save:
                assert book.read_bytes() == binary
        if wasm:
            assert wasm.run(handle, request, data.read_bytes() if data else b"") == (result, binary)
        return result

    try:
        sample = list(cases())
        request = {"sets": [item[1] for item in sample]}
        before = compare(request)
        study = compare({"study": True}, LESSONS)
        after = compare(request, book)
        assert compare(request) == before and original == model.read_bytes()
        assert study["status"] == "solved"
        for i, (index, _, count, options, key) in enumerate(sample):
            states = [grade(r["sets"][i], count, options, key) for r in [before, after]]
            print(f"Math II [{index}]  {states[0]} -> {states[1]}")
            assert states == ["unknown", "correct"]
        reverse = {"gates": [["交", "x", True, "y"], ["并", "y", False, True]]}
        assert compare(reverse, book)["variables"] == {"x": True, "y": True}
        hypothesis = {"gates": [["并", "x", "y", True], ["并", "x", "z", True],
                                 ["交", "y", "z", False]]}
        assert compare(hypothesis, book)["variables"]["x"] is None
        hypothesis["probe"] = "x"
        assert compare(hypothesis, book)["variables"] == {"x": True, "y": None, "z": None}
        print(f"CPU OK, GPU={args.gpu}, WASM={bool(args.wasm)}, model unchanged")
    finally:
        if wasm:
            wasm.close(handle)


if __name__ == "__main__":
    main()
