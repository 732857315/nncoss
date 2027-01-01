"""从题干提取显式列举的集合，在同一模型上比较有无知识。答案只在核分时使用。"""
import argparse
import itertools
import json
import random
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


def check_graphs(wasm, handle):
    """用独立的枚举器核对变量取值与全部可行规则，包含别名、回路和无解图。"""
    rng = random.Random(314159)
    counts = {"conflict": 0, "partial": 0, "solved": 0}
    direct = counts.copy()
    for _ in range(1000):
        gates = [[rng.choice("pq"), *[rng.choice([True, False, *"abcd"]) for _ in range(3)]]
                 for _ in range(rng.randint(1, 8))]
        names = sorted({v for gate in gates for v in gate[1:] if isinstance(v, str)})
        rules = {k: rng.sample(range(16), rng.randint(1, 4)) for k in "pq"}
        data = json.dumps({"version": 1, "rules": rules}).encode()
        sols = []
        for bits in itertools.product([False, True], repeat=len(names)):
            values = dict(zip(names, bits))
            for p, q in itertools.product(rules["p"], rules["q"]):
                pair = {"p": p, "q": q}
                for op, x, y, z in gates:
                    a, b, c = (values.get(v, v) for v in (x, y, z))
                    if (pair[op] >> (2 * a + b)) & 1 != c:
                        break
                else:
                    sols.append((values, pair))
        requests = [{"gates": gates}]
        if names:
            requests.append({"gates": gates, "probe": rng.choice(names)})
        for request in requests:
            result, _ = wasm.run(handle, request, data)
            if "probe" not in request:
                direct[result["status"]] += 1
            if result["status"] == "solved":
                assert len(sols) == 1
            if sols:
                assert result["status"] != "conflict"
                for values, pair in sols:
                    assert all(result["variables"][k] in (None, v) for k, v in values.items())
                    assert all(v in result["rules"][k]["candidates"] for k, v in pair.items())
        result, _ = wasm.run(handle, {"gates": gates, "verify": True}, data)
        expected = "conflict" if not sols else "solved" if len(sols) == 1 else "partial"
        assert result["status"] == expected
        counts[expected] += 1
        if sols:
            for name in names:
                possible = {v[name] for v, _ in sols}
                assert result["variables"][name] == (possible.pop() if len(possible) == 1 else None)
            for op in rules:
                assert result["rules"][op]["candidates"] == sorted({p[op] for _, p in sols})
    print("1000 graphs without branching", direct)
    print("1000 graphs checked against exhaustive enumeration", counts)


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
        # x 和 y 都不确定，但二者必定不同。第三条关系的含义由本次输入的观察给出。
        joint = {"gates": [["交", "x", "y", False], ["并", "y", "x", True],
                           ["?", "x", "y", "z"],
                           *[["?", a, b, a != b] for a, b in itertools.product([False, True], repeat=2)]]}
        assert compare(joint, book)["variables"] == {"x": None, "y": None, "z": True}
        hypothesis = {"gates": [["并", "x", "y", True], ["并", "x", "z", True],
                                 ["交", "y", "z", False]]}
        assert compare(hypothesis, book)["variables"]["x"] is None
        hypothesis["probe"] = "x"
        assert compare(hypothesis, book)["variables"] == {"x": True, "y": None, "z": None}
        hypothesis.pop("probe")
        hypothesis["verify"] = True
        verified = compare(hypothesis, book)
        assert verified["probe"] == {"cases": 8, "viable": 3}
        assert verified["variables"] == {"x": True, "y": None, "z": None}
        if wasm:
            check_graphs(wasm, handle)
        print(f"CPU OK, GPU={args.gpu}, WASM={bool(args.wasm)}, model unchanged")
    finally:
        if wasm:
            wasm.close(handle)


if __name__ == "__main__":
    main()
