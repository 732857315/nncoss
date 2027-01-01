#!/usr/bin/env python3
"""双卷离线封存和阅卷。只处理本地文件，不调用学习器。"""
import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from contextlib import contextmanager

FORMS = ("A", "B")
SUBJECTS = {"语文": 150, "数学": 150, "英语": 150, "思想政治": 100, "历史": 100,
            "地理": 100, "物理": 100, "化学": 100, "生物学": 100}
ALIASES = {"政治": "思想政治", "生物": "生物学"}
HISTORY = Path(__file__).resolve().parents[1] / "tmp/code-encoder/exam-history.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, f"JSON 字段重复 {key}")
        result[key] = value
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=unique)


def read(path):
    return parse(path.read_text(encoding="utf-8-sig"))


def dump(data, pretty=False):
    return json.dumps(data, ensure_ascii=False, allow_nan=False,
                      indent=2 if pretty else None, separators=None if pretty else (",", ":"))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write(path, text):
    """同目录替换，避免另一进程读到半个账本或报告。"""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        tmp.write(text.encode("utf-8"))
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                if handle.tell() == 0:
                    handle.write(b"1")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"无法锁定 {path}，请确认没有其他阅卷进程") from exc
        yield


def norm(value):
    # 保留大小写、正负号和单位，避免把不同的化学式判为相同。
    return " ".join(unicodedata.normalize("NFKC", value).replace("−", "-").split())


def present(value):
    return isinstance(value, str) and bool(value.strip())


def question_type(row):
    if row["choices"]:
        return "多选" if row["multi"] else "单选"
    return "主观题" if row["rubric"] else "填空"


def papers(directory):
    pairs = {}
    paths = [p for p in directory.glob("*.json") if not p.stem.endswith("-b")]
    for path in paths:
        pair = [read(path), read(path.with_name(path.stem + "-b.json"))]
        names = [ALIASES.get(p["subject"], p["subject"]) for p in pair]
        check(names[0] == names[1] and names[0] in SUBJECTS and names[0] not in pairs,
              f"{path.name} 科目不符或重复")
        pairs[names[0]] = pair
    check(set(pairs) == set(SUBJECTS), f"缺少学科 {sorted(set(SUBJECTS) - set(pairs))}")
    check(len(list(directory.glob("*-b.json"))) == len(pairs), "B 卷文件未成对")
    result, blueprint = {}, {}
    for index, label in enumerate(FORMS):
        rows = []
        for subject, maximum in SUBJECTS.items():
            total = 0
            distribution = {}
            for section in pairs[subject][index]["sections"]:
                title, context = section["title"], section.get("context", "")
                check(present(title) and isinstance(context, str) and section["items"],
                      f"{label} 卷 {subject} 分组无效")
                for item in section["items"]:
                    number = len(rows) + 1
                    tag = f"{label} 卷 {subject} 第 {number} 题"
                    ask, key, points = item["ask"], item["key"], item["points"]
                    options, multi = item.get("choices", []), item.get("multi", False)
                    rubric = item.get("rubric")
                    check(present(ask) and present(key) and type(points) in (int, float)
                          and 0 < points <= maximum and (points * 2) % 1 == 0,
                          f"{tag} 题目、答案或分值无效")
                    check(isinstance(options, list) and type(multi) is bool, f"{tag} 题型无效")
                    if options:
                        check(2 <= len(options) <= 26 and all(map(present, options))
                              and len(set(map(norm, options))) == len(options), f"{tag} 选项无效")
                        check(rubric is None and key == "".join(sorted(set(key)))
                              and all("A" <= c < chr(65 + len(options)) for c in key)
                              and multi == (len(key) > 1), f"{tag} 选项答案无效")
                    else:
                        check(not multi and (present(rubric) if rubric is not None
                                              else all(map(present, key.split("|")))),
                              f"{tag} 主观题细则或填空答案无效")
                    rows.append(dict(id=number, subject=subject, section=title, context=context,
                                     ask=ask, choices=options, multi=multi, points=points,
                                     key=key, rubric=rubric))
                    kind = question_type(rows[-1])
                    count, subtotal = distribution.get(kind, (0, 0))
                    distribution[kind] = (count + 1, subtotal + points)
                    total += points
            check(total == maximum, f"{label} 卷 {subject} 满分应为 {maximum}，实际 {total}")
            reference = blueprint.setdefault(subject, distribution)
            check(reference == distribution,
                  f"{subject} 题型的题数或总分不符，A 卷 {reference}，B 卷 {distribution}")
        result[label] = rows
    return result


def fingerprint(row):
    # 不使用题号、顺序、科目、选项排列或密钥，交换选项不能复用同题。
    def canonical(s):
        return "".join(norm(s).split())
    return digest(dump([canonical(row["context"]), canonical(row["ask"]),
                        sorted(map(canonical, row["choices"]))]))


def blind(rows):
    keys = ("id", "context", "ask", "choices", "multi")
    return "".join(dump({k: r[k] for k in keys}) + "\n" for r in rows)


def md(text):
    # 保留题面中的行内数学公式，普通文字按 Markdown 转义。
    def escape(value):
        value = html.escape(value, quote=False)
        return re.sub(r"([\\`*_\[\]|<>#])", r"\\\1", value).replace("\n", "  \n")
    parts = re.split(r"(\$[^$\n]+\$)", text)
    return "".join(p if i % 2 and not re.search(r"<[a-zA-Z!/]", p) else escape(p)
                   for i, p in enumerate(parts))


def document(label, rows, mode):
    title = {"exam": "试卷", "answers": "参考答案与评分细则", "report": "逐题评分",
             "review": "人工阅卷清单"}[mode]
    lines = [f"# 原创九科模拟考试 {label} 卷 · {title}"]
    lines.append("九科合计 1050 分。英语听力用文字模拟。多选全对得满分，少选且无错项得一半分。")
    previous = None
    for row in rows:
        if mode == "review" and row["score"] is not None:
            continue
        group = (row["subject"], row["section"], row["context"])
        if group != previous:
            if not previous or group[0] != previous[0]:
                lines.append(f"## {group[0]}（{SUBJECTS[group[0]]} 分）")
            lines.append("### " + md(group[1]))
            if group[2] and mode != "answers":
                lines.append(md(group[2]))
            previous = group
        kind = question_type(row)
        lines.append(f"**第 {row['id']} 题（{kind}，{row['points']} 分）**")
        if mode != "answers":
            lines.append(md(row["ask"]))
            if row["choices"]:
                lines.append("  \n".join(f"{chr(65+i)}. {md(c)}" for i, c in enumerate(row["choices"])))
        if mode in ("report", "review"):
            lines.append("**作答**　" + md(row["answer"].strip() or "（空白）"))
        if mode != "exam":
            lines.append("**参考答案**　" + md(row["key"]))
            if row["rubric"]:
                lines.append("**评分细则**　" + md(row["rubric"]))
        if mode == "report":
            score = "待人工评分" if row["score"] is None else f"{row['score']:g} 分"
            lines.append("**得分**　" + score)
    return "\n\n".join(lines) + "\n"


def seal(directory, out, history):
    exams = papers(directory)
    with lock(history.with_name(history.name + ".lock")):
        ledger = read(history) if history.exists() else {"version": 1, "forms": []}
        check(ledger["version"] == 1 and isinstance(ledger["forms"], list), "指纹账本损坏")
        seen = {fp for form in ledger["forms"] for fp in form["items"]}
        for label, rows in exams.items():
            fingerprints = []
            for row in rows:
                fp = fingerprint(row)
                check(fp not in seen, f"{label} 卷第 {row['id']} 题与本次或历次试题重复")
                seen.add(fp)
                fingerprints.append(fp)
            ledger["forms"].append(dict(form=label, digest=digest(dump(sorted(fingerprints))),
                                        items=fingerprints))
        out.mkdir(parents=True, exist_ok=True)
        check(not any(out.iterdir()), f"导出目录非空 {out}")
        # 先预留指纹，防止进程中断后将已经暴露的题目再次发出。
        with (out / ".sealing").open("x"):
            write(history, dump(ledger, True))
            write(out / "manifest.json", dump({k: digest(dump(v)) for k,v in exams.items()}, True))
            for label, rows in exams.items():
                write(out / f"{label}.jsonl", blind(rows))
                write(out / f"{label}.md", document(label, rows, "exam"))
                write(out / f"{label}-answers.md", document(label, rows, "answers"))
        (out / ".sealing").unlink()
    print("封存完成", "，".join(f"{label} 卷 {len(rows)} 题" for label, rows in exams.items()))


def responses(path, count):
    answers = {}
    for line in path.read_text(encoding="utf-8-sig").split("\n"):
        if not line.strip():
            continue
        item = parse(line)
        check(isinstance(item, dict) and set(item) == {"id", "answer"},
              f"{path.name} 只接受 id 和 answer")
        number = item["id"]
        check(type(number) is int and 1 <= number <= count and number not in answers
              and isinstance(item["answer"], str), f"{path.name} 答卷字段、题号或重复作答错误")
        answers[number] = item["answer"]
    check(len(answers) == count, f"{path.name} 需要 {count} 条完整记录，实际 {len(answers)}")
    return answers


def score(row, answer):
    value, key, points = norm(answer), row["key"], row["points"]
    if not value:
        return 0
    if row["rubric"]:
        return None
    if not row["choices"]:
        return points if value in map(norm, key.split("|")) else 0
    letters = re.sub(r"[\s,、;]+", "", value.upper())
    if not letters or len(letters) != len(set(letters)) or not set(letters) <= set(key):
        return 0
    if set(letters) == set(key):
        return points
    return points / 2 if row["multi"] else 0


def conditional_chance(row):
    """在同题均匀随机选相同数量的字母。空白及非选择题按零分计。"""
    n = len(row["choices"])
    if not n:
        return 0
    a = len(re.sub(r"[\s,、;]+", "", row["answer"]))
    k = len(row["key"])
    if not 1 <= a <= k:
        return 0
    points = row["points"] if a == k else row["points"] / 2
    return points * math.comb(k, a) / math.comb(n, a)


def stats(rows):
    return dict(expected_choices=sum(conditional_chance(r) for r in rows),
                total=len(rows), answered=sum(bool(r["answer"].strip()) for r in rows),
                score=sum(r["score"] or 0 for r in rows), maximum=sum(r["points"] for r in rows),
                pending=sum(r["score"] is None for r in rows),
                pending_points=sum(r["points"] for r in rows if r["score"] is None))


def summary(report):
    lines = ["# 九科模拟考试成绩对比", "",
             "分数只累计已判题。待评题不计作零分。", "",
             "| 科目 | 满分 | A 卷已得 | A 卷待评题数 | B 卷已得 | B 卷待评题数 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in [*SUBJECTS, "合计"]:
        a, b = [e if name == "合计" else e["subjects"][name] for e in report.values()]
        lines.append(f"| {name} | {a['maximum']:g} | {a['score']:g} | {a['pending']} | "
                     f"{b['score']:g} | {b['pending']} |")
    lines.extend(["", "## 随机选择的参照值", "",
                  "只对实际勾选的选择题，按每题实际勾选数量等概率抽取选项。"
                  "未选和非选择题按零分计。按评分规则求数学期望，无需重考。", ""])
    for label, entry in report.items():
        lines.append(f"- {label} 卷共 {entry['total']} 题，其中非空 {entry['answered']} 题。"
                     f"随机选择期望为 {entry['expected_choices']:.2f} 分。")
    lines.extend(["", "两卷题型与分值对齐，难度未经等值校准。单次分差不能直接认定为能力变化。"])
    return "\n".join(lines) + "\n"


def grade(directory, out, review):
    exams = papers(directory)
    check(not (out / ".sealing").exists(), "封存尚未完成")
    manifest = read(out / "manifest.json")
    manual = read(review) if review else {}
    check(isinstance(manual, dict) and set(manual) <= set(FORMS), "人工评分表卷号无效")
    report, template = {}, {}
    for label, rows in exams.items():
        check(manifest[label] == digest(dump(rows)), f"{label} 卷原题或参考答案已变化")
        check((out / f"{label}.jsonl").read_bytes() == blind(rows).encode("utf-8"),
              f"{label} 卷盲测文件与封存内容不符")
        answers = responses(out / f"{label}-out.jsonl", len(rows))
        marks = manual.get(label, {})
        check(isinstance(marks, dict), f"{label} 卷评分表格式无效")
        template[label] = {}
        for row in rows:
            ident = str(row["id"])
            answer = answers[row["id"]]
            points = score(row, answer)
            if points is None:
                template[label][ident] = None
                points = marks.get(ident)
                check(points is None or (type(points) in (int, float) and math.isfinite(points)
                      and 0 <= points <= row["points"]), f"{label} 卷第 {ident} 题人工分数越界")
            row.update(answer=answer, score=points)
        check(set(marks) <= set(template[label]), f"{label} 卷人工评分包含未知题目或非待评题")
        subjects = {name: stats([r for r in rows if r["subject"] == name]) for name in SUBJECTS}
        report[label] = dict(**stats(rows), subjects=subjects, rows=rows)
    if not (out / "review.json").exists():
        write(out / "review.json", dump(template, True))
    write(out / "review.md", "\n".join(document(k,v,"review") for k,v in exams.items()))
    for label, rows in exams.items():
        write(out / f"{label}-report.md", document(label, rows, "report"))
    write(out / "summary.md", summary(report))
    write(out / "report.json", dump(report, True))
    print(summary(report))
    if any(r["pending"] for r in report.values()):
        print("请核对 review.md，填写 review.json 后用 --review 指定评分文件。")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("seal", "grade"):
        parser = commands.add_parser(name)
        parser.add_argument("directory", type=Path)
        parser.add_argument("out", type=Path)
        if name == "seal":
            parser.add_argument("--history", type=Path, default=HISTORY)
        else:
            parser.add_argument("--review", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "seal":
            seal(args.directory, args.out, args.history)
        else:
            grade(args.directory, args.out, args.review)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
