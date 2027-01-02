"""从题干提取显式列举的集合，在同一模型上比较有无知识。答案只在核分时使用。"""
import argparse
import itertools
import json
import random
import re
import subprocess
import tempfile
import time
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
    evolved = counts.copy()
    state = {"version": 1, "links": []}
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
        requests = [{"gates": gates}, {"gates": gates, "evolve": state}]
        if names:
            requests.append({"gates": gates, "probe": rng.choice(names)})
        for request in requests:
            result, _ = wasm.run(handle, request, data)
            if "evolve" in request:
                evolved[result["status"]] += 1
                if "evolution" in result:
                    state = result["evolution"]["state"]
                    idle, _ = wasm.run(handle, {"reflect": True, "evolve": state}, b"")
                    state = idle["evolution"]["state"]
            elif "probe" not in request:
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
    print("1000 graphs with online composition and reflection", evolved)
    print("1000 graphs checked against exhaustive enumeration", counts)


def check_rings(wasm, handle, initial, rested):
    """固定整理前后状态，独立测试 7 个变量的每一种相邻关系，不在各题之间传递状态。"""
    found = [0, 0]
    rules = b'{"version":1,"rules":{"other":[6]}}'
    for bits in itertools.product([False, True], repeat=7):
        gates = [["other", f"v{i}", f"v{(i+1)%7}", bit] for i, bit in enumerate(bits)]
        for idx, state in enumerate([initial, rested]):
            result, _ = wasm.run(handle, {"evolve": state, "gates": gates}, rules)
            # 沿环翻转奇数次不能回到原值。偶数次时两个互补解都必须保留。
            if sum(bits) % 2:
                found[idx] += int(result["status"] == "conflict")
            else:
                assert result["status"] == "partial"
                assert all(v is None for v in result["variables"].values())
    assert found[0] < found[1] == 64
    print("128 seven-variable rings, contradictions detected before/after idle", found)


def check_evolution(compare, nncoss, model):
    """同一道迁移题对照整理前后的结论，再检查宿主在空闲和重新打开后的状态。"""
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root = Path(tmp)
        rules = root / "rules.json"
        rules.write_text('{"version":1,"rules":{"p":[6]}}', encoding="utf8")

        def ring(prefix, outputs):
            return {"gates": [["p", f"{prefix}{i}", f"{prefix}{(i+1)%5}", z]
                              for i, z in enumerate(outputs)]}

        start = ring("start", [True]*5)
        test = ring("fresh", [False, True, True, False, True])
        initial = compare({**start, "evolve": {"version": 1, "links": []}}, rules)["evolution"]["state"]
        state = initial
        assert compare({**test, "evolve": state}, rules)["status"] == "partial"
        for _ in range(3):
            state = compare({"reflect": True, "evolve": state})["evolution"]["state"]
        assert compare({**test, "evolve": state}, rules)["status"] == "conflict"
        assert compare({**test, "verify": True}, rules)["status"] == "conflict"

        cmd = [nncoss, "run", "--model", model, "--input", rules, "--evolve", root]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                proc.stdin.write(json.dumps(start) + "\n")
                proc.stdin.flush()
                deadline = time.monotonic() + 15
                while not (root / "encoder-v1/link-99.json").exists():
                    assert proc.poll() is None and time.monotonic() < deadline
                    time.sleep(0.05)
                output, _ = proc.communicate(json.dumps(test) + "\n", timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
        first, second = map(json.loads, output.splitlines())
        assert first["status"] == "partial" and second["status"] == "conflict"
        assert second["evolution"]["state"] == state
        (root / "encoder-v1/link-66.json").write_text("[6,6,6]", encoding="utf8")
        result = json.loads(subprocess.check_output([*cmd, json.dumps(start)], timeout=15))
        assert result["status"] == "conflict"
        assert sorted(result["evolution"]["state"]["links"]) == sorted(state["links"])
        print("Online inference, idle closure and checkpoint recovery OK")
        return initial, state


def check_dialogue(compare, nncoss, model):
    """比较同一会话的读音、回答和状态，另测纯文本标准输入和进程隔离。"""
    lines = ["我叫小云，喜欢咖啡。", "What's my name?", "What do I like?",
             "If Luna likes tea then Luna is happy.", "Luna喜欢茶。", "Is Luna happy?",
             "Why?", "清空记忆", "我叫什么？"]
    state = {"version": 1, "links": []}
    context = {}
    replies = []
    for line in lines:
        result = compare({"structured": True, "chat": line, "context": context, "evolve": state})
        context = result["context"]
        state = result["evolution"]["state"]
        assert result["pronunciation"]["input"] and result["pronunciation"]["output"]
        replies.append(result["reply"])
    assert replies[1:3] == ["Your name is 小云.", "You like coffee."]
    assert replies[5] == "Yes. Luna is happy." and "Luna likes tea" in replies[6]
    assert "小云" not in replies[-1] and not context["facts"]
    cmd = [nncoss, "chat", "--encoder", "--structured", "--model", model]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        for opts in [[], ["--evolve", tmp]]:
            output = subprocess.check_output([*cmd, *opts], input="\n".join(lines) + "\n/quit\n",
                                             encoding="utf8", timeout=60)
            assert output.splitlines() == replies
        assert not list(Path(tmp).rglob("link-*.json"))
    print("Bilingual chat, phonetic input/output, inference, reset and isolation OK")


def check_adaptive_chat(compare, nncoss, model):
    book = ROOT / "modelbook/knowledge/conversations.json"
    args = {"adapt": True}
    for line in ["我叫阿澄。", "我住在大理。", "用一句话介绍我吧。", "My name is Quinn.",
                 "I live in San Luis Obispo.", "Introduce me in one sentence."]:
        result = compare({"chat": line, **args}, book)
        args.update(context=result["context"], brain=result["brain"])
        if line.startswith("用一句话"):
            assert result["reply"] == "阿澄住在大理。"
    assert result["reply"] == "This is Quinn, who lives in San Luis Obispo."
    assert compare({"chat": "你好"})["status"] == "abstain"
    cmd = [nncoss, "chat", "--encoder", "--model", model, "--book", book, "--idle-ms", "0"]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        def ask(lines):
            return subprocess.run([*cmd, "--evolve", tmp], input=lines, encoding="utf8",
                                  capture_output=True, timeout=60, check=True)
        before = book.read_bytes()
        guided = ask("我今天有点累但也很高兴。\n/prefer 2\n我今天有点累可我很高兴。\n")
        assert guided.stdout.splitlines() == ["今天最消耗你精力的是哪件事？", "有什么好事发生了？"]
        again = ask("我今天有点累可我很高兴。\n")
        assert again.stdout.strip() == "有什么好事发生了？"
        after = ask("/reset\n/self\n我跟搭档说实话之后，他很生气。\n"
                    "/teach 搭档生气的时候，你心里是什么滋味？\n我跟朋友说实话之后，他很生气。\n")
        assert "[探问]" in after.stderr and "[自言自语]" in after.stderr
        assert after.stdout.splitlines() == ["[abstain]", "朋友生气的时候，你心里是什么滋味？"]
        state = (Path(tmp) / "encoder-v1/brain.json").read_text(encoding="utf8")
        assert json.loads(state)["current"]["generation"] > 0
        assert not any(s in state for s in ("朋友", "搭档", "今天", "小彤"))
        assert before == book.read_bytes()
    print("Adaptive projections, external dialogue, self-talk, feedback and restart OK")


def check_thinking(compare):
    observations = []
    # 隐藏的两级延迟装置。动作依次经过两个开关，含不同的输入位序。
    world = [((s & 1) << 1) | a for s in range(4) for a in range(2)]
    while True:
        q = {"state_bits": 2, "action_bits": 1, "start": 0, "goal": 3,
             "observe": observations}
        result = compare({"think": q})
        for p, t in zip(result["predictions"], world):
            assert p is None or p == t
        if result["ask"] is None:
            break
        s, a = result["ask"]
        step = [s, a, world[2 * s + a]]
        assert step not in observations
        observations.append(step)
    assert result["status"] == "identified" and result["predictions"] == world
    assert result["plan"]["steps"] == [[0, 1, 1], [1, 1, 3]]
    q["observe"] = [[0, 0, 1], [0, 0, 3]]
    assert compare({"think": q})["status"] == "conflict"
    print("Active experiments, inferred transitions, multi-step plans and conflicts OK")


def check_discovery(compare):
    """只回答模型主动提出的实验，再用完整环境独立核验它合成的网络。"""
    shape = {"state_bits": 3, "action_bits": 1, "max_inputs": 2}
    query = {"shape": shape, "start": 0, "goal": 3}
    # 三级移位寄存器，移出的最高位与新动作异或后写回最低位。
    world = [((s & 3) << 1) | ((s >> 2) ^ a) for s in range(8) for a in range(2)]
    blank = compare({"discover": query})
    assert blank["predictions"] == [None] * len(world)
    assert blank["plan"]["status"] == "unknown"
    result = blank
    observations = []
    while result["ask"] is not None:
        assert result["status"] == "exploring" and result["network"] is None
        s, a = result["ask"]
        assert 0 <= s < 8 and 0 <= a < 2 and result["predictions"][2 * s + a] is None
        observations.append([s, a, world[2 * s + a]])
        result = compare({"discover": {**query, "observe": observations}})
        predictions = result["predictions"]
        assert len(predictions) == len(world)
        assert all(p is None or p == t for p, t in zip(predictions, world))
        assert all(predictions[2 * s + a] == t for s, a, t in observations)
    assert result["status"] == "identified" and result["predictions"] == world
    steps = [[0, 1, 1], [1, 1, 3]]
    assert result["plan"] == {"status": "proven", "steps": steps}

    net = result["network"]
    h = len(net["bias"])
    assert net["shape"] == shape and h > 0
    assert len(net["first"]) == 4 * h and len(net["second"]) == 3 * h
    for x, target in enumerate(world):
        # 合成网络按动作在低位、状态在高位排列输入。
        hidden = [max(0, b + sum(net["first"][4 * i + j] * ((x >> j) & 1) for j in range(4)))
                  for i, b in enumerate(net["bias"])]
        for bit in range(3):
            value = sum(net["second"][bit * h + i] * v for i, v in enumerate(hidden))
            assert value == ((target >> bit) & 1)

    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        history = Path(tmp) / "observations.json"
        history.write_text(json.dumps(steps[:1]), encoding="utf8")
        route = {**query, "route_only": True}
        pending = compare({"discover": route}, history)
        assert pending["ask"] is not None and pending["plan"]["status"] == "unknown"
        early = compare({"discover": {**route, "observe": steps[1:]}}, history)
        assert early["status"] == "decided" and early["ask"] is None
        assert early["plan"] == result["plan"] and early["network"] is None
        assert None in early["predictions"]
    blocked = compare({"discover": {**route, "observe": [[0, 0, 0], [0, 1, 0]]}})
    assert blocked["status"] == "decided" and blocked["ask"] is None
    assert blocked["plan"]["status"] == "unreachable" and blocked["network"] is None
    assert compare({"discover": query}) == blank
    print(f"Discovery, network replay, early stopping and isolation OK ({len(observations)} probes)")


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
        check_dialogue(compare, args.nncoss, model)
        check_adaptive_chat(compare, args.nncoss, model)
        check_thinking(compare)
        check_discovery(compare)
        initial, rested = check_evolution(compare, args.nncoss, model)
        if wasm:
            check_rings(wasm, handle, initial, rested)
            check_graphs(wasm, handle)
        print(f"CPU OK, GPU={args.gpu}, WASM={bool(args.wasm)}, model unchanged")
    finally:
        if wasm:
            wasm.close(handle)


if __name__ == "__main__":
    main()
