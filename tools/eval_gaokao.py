import argparse
import json
import os
import random
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = {
    "数学I": "2010-2022_Math_I_MCQs.json",
    "数学II": "2010-2022_Math_II_MCQs.json",
    "物理": "2010-2022_Physics_MCQs.json",
    "化学": "2010-2022_Chemistry_MCQs.json",
    "生物": "2010-2022_Biology_MCQs.json",
    "历史": "2010-2022_History_MCQs.json",
    "政治": "2010-2022_Political_Science_MCQs.json",
    "语文": "2010-2022_Chinese_Lang_and_Usage_MCQs.json",
    "英语": "2010-2013_English_MCQs.json",
}


def prepare(per_subject, seed):
    questions = []
    for subject, name in SUBJECTS.items():
        rows = json.loads((ROOT / "modelbook/eval/gaokao" / name).read_text(encoding="utf-8"))["example"]
        rows = [row for row in rows if len(row["answer"]) == 1 and row["answer"][0] in ("A", "B", "C", "D")]
        for row in random.Random(f"{seed}-{subject}").sample(rows, min(per_subject, len(rows))):
            questions.append({"id": f"{subject}-{row['year']}-{row['index']}", "subject": subject,
                              "question": row["question"].strip() + "\n请给出正确选项。", "answer": row["answer"][0]})
    return questions


# 测验题与定位题每科的标准题数；wide 题组避开这两组标准题。
STANDARD = 12
DEFAULT_PER_SUBJECT = {"test": STANDARD, "tune": STANDARD, "wide": 48}


def remainder(excluded, seed, per_subject):
    """按种子打乱各科全部题目，去掉 excluded 中的题后每科取前 per_subject 道。"""
    by_subject = {}
    for question in prepare(10_000, seed):
        if question["id"] not in excluded:
            by_subject.setdefault(question["subject"], []).append(question)
    return [question for items in by_subject.values() for question in items[:per_subject]]


def questions_for(split, per_subject=None):
    """test：测验题；tune：定位改动用的题，与 test 不重叠；
    wide：与标准的 test、tune 都不重叠的大题组（每科默认 48 道，物理、语文题少，取完为止），用于分辨较小的差别。"""
    per_subject = per_subject or DEFAULT_PER_SUBJECT[split]
    if split == "test":
        return prepare(per_subject, "gaokao")
    if split == "tune":
        return remainder({question["id"] for question in prepare(per_subject, "gaokao")}, "tune", per_subject)
    used = {question["id"] for question in prepare(STANDARD, "gaokao") + questions_for("tune", STANDARD)}
    return remainder(used, "wide", per_subject)


LETTER = r"(?<![A-Za-z])([A-D])(?![A-Za-z])"
# 模型明确给出结论的说法，如“答案：C”“正确选项是 **B**”“故选 D”“\\boxed{A}”。
STRONG_ANSWERS = (r"\\boxed\{([^{}]*)\}",
                  r"(?:答案|正确选项|正确的选项|故选|应选|选择)\s*(?:应?是|为|应为)?\s*[:：]?\s*\**\s*[（(]?([A-D])(?![A-Za-z])")
WEAK_ANSWERS = (r"选项\s*[:：]?\s*\**\s*([A-D])(?![A-Za-z])",)


def choice(reply):
    """取模型最后一处明确给出的选项。模型逐项分析时常写“分析各选项：**A.** …”，
    开头出现的字母并不是它的选择（旧版取第一处，曾把这类回答一律判成 A），最后的结论才是。"""
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    for patterns in (STRONG_ANSWERS, WEAK_ANSWERS):
        found = sorted((match.start(), match.group(1)) for pattern in patterns for match in re.finditer(pattern, text))
        for _, candidate in reversed(found):
            letters = re.findall(LETTER, candidate)
            if letters:
                return letters[0]
    letters = re.findall(LETTER, text)
    return letters[-1] if letters else None


def judge(questions, answers):
    by_id = {answer["id"]: answer for answer in answers}
    table = defaultdict(lambda: [0, 0])
    details = []
    for question in questions:
        answer = by_id.get(question["id"])
        picked = choice(answer["reply"]) if answer else None
        ok = picked == question["answer"]
        for key in (question["subject"], "全部"):
            table[key][0] += ok
            table[key][1] += 1
        details.append({"id": question["id"], "expected": question["answer"], "picked": picked, "ok": ok,
                        "searches": len(answer["searches"]) if answer else 0, "notes": len(answer["notes"]) if answer else 0,
                        "confidence": answer.get("confidence") if answer else None,
                        "consulted": bool(answer and answer.get("consulted"))})
    return {key: {"correct": value[0], "total": value[1], "accuracy": round(value[0] / value[1], 3)} for key, value in table.items()}, details


def other_questions(questions):
    """为每道题指定另一科目的一道题作检索词：按题目顺序错开一半，同科目时再往后找。"""
    n = len(questions)
    paired = {}
    for k, q in enumerate(questions):
        j = (k + n // 2) % n
        while questions[j]["id"].split("-")[0] == q["id"].split("-")[0]:
            j = (j + 1) % n
        paired[q["id"]] = questions[j]["question"]
    return paired


def main():
    parser = argparse.ArgumentParser(description="用 nncoss-know 在高考客观题上测评；作答由 Rust 完成，本脚本只负责抽题与判分")
    parser.add_argument("--model", type=Path, help="对话模型包（.nncoss，非 --rejudge 模式必填）")
    parser.add_argument("--store", type=Path, help="基础知识库目录；每次运行会复制一份，笔记只在这次运行中积累")
    parser.add_argument("--label", required=True)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--prefetch", action="store_true", help="作答前先用题目自动检索一次知识库")
    parser.add_argument("--reference", action="store_true",
                        help="作答前先用题目检索一次，把查到的段落作为参考资料写在问题前面；配合 --no-tools --no-learn 时只读资料")
    parser.add_argument("--reference-query", choices=["question", "other"], default="question",
                        help="--reference 的检索词：question 用题目本身；other 用另一科目的一道题，得到格式相同但不对题的资料（对照）")
    parser.add_argument("--tool-rounds", type=int, help="最多调用几轮工具；配合 --prefetch 用 0 时只读预取的资料")
    parser.add_argument("--no-learn", action="store_true", help="答题后不归纳笔记，各题互不影响")
    parser.add_argument("--per-subject", type=int, help="每科题数，默认 test、tune 为 12，wide 为 48")
    parser.add_argument("--split", choices=["test", "tune", "wide"], default="test",
                        help="test 为测验题，tune 为定位改动用的题，wide 为与两者都不重叠的大题组")
    parser.add_argument("--turn-tokens", type=int, default=0)
    parser.add_argument("--kv", choices=["f32", "f16", "i8"], help="KV Cache 精度，默认由引擎决定")
    parser.add_argument("--device", choices=["cpu", "gpu", "hybrid"], help="计算设备（传给 nncoss-know --device）")
    parser.add_argument("--gpu", action="store_true", help="使用 GPU 推理（等价于 --device gpu）")
    parser.add_argument("--sparsity", help="decode 时丢弃的输入通道比例，格式同 nncoss-know --sparsity")
    parser.add_argument("--reply-prefix", help="第一轮回复由这段文字开头，格式同 nncoss-know --reply-prefix")
    parser.add_argument("--consult-below", type=float, help="先不用工具作答，对最终选项的把握低于这个值才查资料重答，同 nncoss-know --consult-below")
    parser.add_argument("--work", type=Path, default=ROOT / "tmp")
    parser.add_argument("--resume", action="store_true",
                        help="保留已有 answers.jsonl 中的回答，只答剩下的题；要求 --no-learn（各题互不影响，分段作答与一次答完相同）")
    parser.add_argument("--rejudge", action="store_true", help="不重新作答，只用现有 answers.jsonl 重新判分并改写 report.json")
    args = parser.parse_args()
    work = args.work / args.label
    if args.rejudge:
        return rejudge(work, args.split, args.per_subject)
    if not args.model:
        parser.error("--model 在非 --rejudge 模式下必填")
    if args.resume and not args.no_learn:
        parser.error("--resume 要求 --no-learn：归纳笔记时前面的题会影响后面的题，不能分段作答")
    work.mkdir(parents=True, exist_ok=True)
    questions = questions_for(args.split, args.per_subject)
    answers_path = work / "answers.jsonl"
    done = {}
    if args.resume and answers_path.exists():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done[json.loads(line)["id"]] = line
    pending = [q for q in questions if q["id"] not in done]
    others = other_questions(questions) if args.reference_query == "other" else {}
    def line(q):
        row = {"id": q["id"], "question": q["question"]}
        if q["id"] in others:
            row["reference_query"] = others[q["id"]]
        return json.dumps(row, ensure_ascii=False) + "\n"
    (work / "questions.jsonl").write_text("".join(line(q) for q in questions), encoding="utf-8")
    batch_input, batch_output = work / "questions.jsonl", answers_path
    if done:
        batch_input, batch_output = work / "pending.jsonl", work / "answers-pending.jsonl"
        batch_input.write_text("".join(line(q) for q in pending), encoding="utf-8")
        print(f"接着已有的 {len(done)} 个回答，还剩 {len(pending)} 题", flush=True)
    store = work / "store"
    if store.exists():
        shutil.rmtree(store)
    if args.store and (not args.no_tools or args.reference):
        shutil.copytree(args.store, store)
    else:
        store.mkdir()
    know_bin = ROOT / "target/release" / ("nncoss-know.exe" if os.name == "nt" else "nncoss-know")
    command = [str(know_bin), "batch", "--store", str(store), "--model", str(args.model),
               "--input", str(batch_input), "--output", str(batch_output)]
    if args.gpu:
        command.append("--gpu")
    elif args.device:
        command += ["--device", args.device]
    if args.think:
        command.append("--think")
    if args.no_tools:
        command.append("--no-tools")
    if args.prefetch:
        command.append("--prefetch")
    if args.reference:
        command.append("--reference")
    if args.tool_rounds is not None:
        command += ["--tool-rounds", str(args.tool_rounds)]
    if args.no_learn:
        command.append("--no-learn")
    if args.kv:
        command += ["--kv", args.kv]
    if args.sparsity:
        command += ["--sparsity", args.sparsity]
    if args.reply_prefix:
        command += ["--reply-prefix", args.reply_prefix]
    if args.consult_below is not None:
        command += ["--consult-below", str(args.consult_below)]
    turn_tokens = args.turn_tokens or (3072 if args.think else 1024)
    command += ["--turn-tokens", str(turn_tokens)]
    started = time.time()
    if pending:
        subprocess.run(command, check=True)
    if done:
        fresh = {}
        if pending:
            for line in batch_output.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    fresh[json.loads(line)["id"]] = line
        merged = [done.get(q["id"]) or fresh[q["id"]] for q in questions]
        answers_path.write_text("".join(line + "\n" for line in merged), encoding="utf-8")
        for path in (batch_input, batch_output):
            path.unlink(missing_ok=True)
    answers = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    table, details = judge(questions, answers)
    report = {"label": args.label, "model": str(args.model), "think": args.think, "tools": not args.no_tools, "prefetch": args.prefetch, "reference": args.reference, "reference_query": args.reference_query, "kv": args.kv,
              "tool_rounds": args.tool_rounds, "learn": not args.no_learn,
              "sparsity": args.sparsity, "reply_prefix": args.reply_prefix, "consult_below": args.consult_below,
              "consulted": sum(d["consulted"] for d in details),
              "seconds": round(time.time() - started), "resumed_from": len(done), "notes_written": sum(d["notes"] for d in details),
              "searches": sum(d["searches"] for d in details), "table": table, "details": details}
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(args.label, json.dumps({key: value["accuracy"] for key, value in table.items()}, ensure_ascii=False),
          f"检索 {report['searches']} 次，新笔记 {report['notes_written']} 条，用时 {report['seconds']}s", flush=True)


def rejudge(work, split, per_subject):
    report = json.loads((work / "report.json").read_text(encoding="utf-8"))
    answers = [json.loads(line) for line in (work / "answers.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    table, details = judge(questions_for(split, per_subject), answers)
    before = report["table"]["全部"]["accuracy"]
    report.update(table=table, details=details)
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(report["label"], f"重新判分：{before} -> {table['全部']['accuracy']}",
          json.dumps({key: value["accuracy"] for key, value in table.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
