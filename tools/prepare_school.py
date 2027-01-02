"""Make local, page-cited curriculum extracts. No exam directory, web or model calls."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1] / "modelbook" / "knowledge"
HAN = r"[\u3400-\u9fff]"
GRADES = "一二三四五六七八九"
STAGES = ("小学", "初中", "高中")
SUBJECTS = (
    "语文", "数学", "英语", "科学", "道德与法治", "思想政治", "历史", "地理",
    "人文地理", "物理", "化学", "生物学", "信息技术", "通用技术", "体育与健康",
    "音乐", "美术", "艺术", "日语", "俄语", "语文·书法练习指导",
)
EXCLUDE = re.compile(
    r"高\s*考|中\s*考|真\s*题|全\s*国\s*卷|模拟卷|试题|试卷|普通高等学校|招生考试|"
    r"升学考试|参考答案|答案解析|历年考|gaokao|college entrance exam|"
    r"(?:^|\s)[AＡ][.．、].*[BＢ][.．、].*[CＣ][.．、]", re.I | re.M
)


def order(book):
    stage, subject, name = book.split("/", 2)
    grades = re.findall(r"([一二三四五六七八九])年级", name)
    grade = GRADES.index(grades[-1]) if grades else int("选择性" in name)
    return STAGES.index(stage), grade, SUBJECTS.index(subject), name.replace("下册", "末册")


def clean(text):
    lines = []
    for raw in text.splitlines():
        s = unicodedata.normalize("NFC", raw).strip()
        # Early readers interleave OCR of the phonetic guide with each Han glyph.
        if len(re.findall(HAN + r"[A-Za-z]{1,8}", s)) >= 3:
            s = re.sub(r"(?<=" + HAN + r")[a-zA-Z]{1,8}", "", s)
        s = re.sub(r"(?<=" + HAN + r") +(?=" + HAN + r"|[，。？！])", "", s)
        s = re.sub(r"^(?:第[一二三四五六七八九十]+单元\s*\d*|阅\s+读\s*)", "", s)
        if not re.search(r"[。！？!?]|[a-zA-Z]\.", s):
            continue
        if re.search("(" + HAN + r")\1\1", s) or s.startswith(("目录", "版权", "ISBN")):
            continue
        for part in re.split(r"(?<=[。！？!?])|(?<=[a-zA-Z]\.)\s+", s):
            part = " ".join(part.split())
            if len(part) < 5 or not part.endswith(("。", ".", "！", "？", "!", "?")):
                continue
            if len(part) > 155:
                lines.extend(q for q in re.split(r"[；;，]", part) if 5 <= len(q) <= 155)
            elif sum(c.isalpha() for c in part) >= 4:
                lines.append(part)
    return list(dict.fromkeys(lines))


def prepare(path):
    volumes = defaultdict(list)
    stats = Counter()
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            item = json.loads(line)
            name = item["source"]
            book = name.rsplit(" 第", 1)[0]
            parts = book.split("/", 2)
            if (len(parts) != 3 or parts[0] not in STAGES or parts[1] not in SUBJECTS
                    or EXCLUDE.search(name + "\n" + item["text"])):
                stats["excluded"] += 1
                continue
            lines = clean(item["text"])
            if len(lines) < 2:
                stats["too_short"] += 1
                continue
            volumes[book].append(dict(stage=parts[0], subject=parts[1],
                                      source=name, text="\n".join(lines)))
            stats[parts[0]] += 1
    if any(not stats[s] for s in STAGES):
        raise ValueError("incomplete curriculum")
    print(dict(stats), "volumes", len(volumes))
    return (unit for book in sorted(volumes, key=order) for unit in volumes[book])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "textbooks.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "school-reading.jsonl")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    data = prepare(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for item in data:
            print(json.dumps(item, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
