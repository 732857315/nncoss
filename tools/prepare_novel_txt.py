"""Turn locally held, complete TXT downloads into bounded reading directories.

Python 3.10+. No training or model I/O. Work only on the pinned local files.
The public dataset labels do not license redistribution of individual books.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "modelbook/sources/fiction-cn"
QH = "qhchina/100_top_chinese_novels/resolve/f5b27715a970cef23f8974dd939d2d8b139a3b4a/data/"
STORIES = "NovelStory/NovelStory/resolve/1159658565a5d70fef36e160e2d8e65e96a47a58/"
# First nonempty paragraph in the body (zero based), skipping indexes and editorial material.
BOOKS = [
    ("96_活著", "余华", 1992, 16, "7d04ae3c2e95b77a5dd6bc909011002046cd0ebe934d434ae054f2bde1fe1e81"),
    ("38_白鹿原", "陈忠实", 1992, 80, "2de587233a3aedfdadb370557463ddb481c6ba70a579255398aa142ebe0013a2"),
    ("39_长恨歌", "王安忆", 1995, 5, "08857fda9208c73e715938d8e092e487425e2049d12f0f19dbae91e4010466d5"),
    ("22_马桥词典", "韩少功", 1996, 5, "7108502799a8235c6c2fec6715879216795a4d73ae23b3d9a2c862f28d622495"),
    ("九州缥缈录", "江南", 2005, 116, "a01e525ec5b7cd0f05483cf5cd7ccb2ff41d6380a3dee9787867ccdaa7751933"),
    ("哑舍", "玄色", 2010, 2, "5652983c6c21ce42bc64ba82abe858cc06a635f7f614c3260e3e1298ce318d4e"),
]
EXAM = re.compile(
    r"高考(?:题|试题|原题|卷|答案|模拟|作文题|(?:语文|数学|英语)卷)|高等学校招生|中考|模拟卷|试卷|参考答案|题库|真题|"
    r"阅读下(?:列|面).{0,12}回答|下列.{0,20}正确的是|本题.{0,5}分|答题卡|答案解析|试题解析|"
    r"gaokao(?:test|paper|answer|question)|collegeentranceexampaper|examquestions|answersheet", re.I
)
OTHER = re.compile(r"https?://|www\.|\.com\b|电子书|本书下载|版权归|好读书柜|校对者|本章完|本书完|全书完|^第[一二三四五六七八九十百千零〇\d]+[章节部页]|^【|[\x00-\x1f\ufffd]")
END = re.compile(r"[^。！？!?]+[。！？!?]+[”’」』]*|[^。！？!?]+$")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def chunks(text):
    # Prefer sentence boundaries and then clause boundaries. Long strings of
    # punctuation or commands cannot be submitted as spoken observations.
    for match in END.finditer(text):
        sentence = match.group().strip()
        while len(sentence) > 145:
            pivot = max(sentence.rfind(c, 40, 145) for c in "，；：、")
            pos = pivot + 1 if pivot >= 0 else 145
            yield sentence[:pos].strip()
            sentence = sentence[pos:].strip()
        if sentence:
            yield sentence


def clean(lines):
    buffer = []
    for raw in lines:
        line = raw.replace("\ufeff", "").strip()
        if not line or OTHER.search(line) or EXAM.search(re.sub(r"\W", "", line)):
            if len(buffer) > 1:
                yield buffer
            buffer = []
            continue
        for sentence in chunks(line):
            if sentence.startswith("/") or not re.search(r"[\u4e00-\u9fff]", sentence):
                continue
            buffer.append(sentence)
            if len(buffer) >= 5 or (len(buffer) >= 2 and sum(map(len, buffer)) >= 152):
                yield buffer
                buffer = []
    if len(buffer) > 1:
        yield buffer


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace changed material: {path}")
    else:
        path.write_bytes(data)


def export(groups):
    # Keep all files comfortably below the host's per-file and per-scan limits.
    rows = []
    used = 2
    batch = []
    for group in groups:
        size = len(encode(group)) + 1
        if used + size > 60000:
            batch.append(rows)
            rows, used = [], 2
        rows.append(group)
        used += size
    if rows:
        batch.append(rows)
    return batch


def main():
    seen = set()
    selection = []
    books, batches = [], []
    for i, (title, author, year, start, digest) in enumerate(BOOKS):
        filename = title + ".txt"
        source = QH if "_" in title else STORIES
        data = (ROOT / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected TXT edition: {filename}")
        text = data.decode("utf-8-sig" if source == QH else "gb18030")
        lines = [s.strip() for s in text.splitlines() if s.strip()]
        groups = []
        for g in clean(lines[start:]):
            key = re.sub(r"\W", "", "".join(g)).lower()
            if len(key) < 8 or key in seen or EXAM.search(key):
                continue
            seen.add(key)
            groups.append(g)
        if not groups:
            raise ValueError(filename)
        # The live mixed environment gets a cross-section spread over the
        # whole book, including ordinary references to school life.
        candidates = [g for g in groups if sum(map(len, g)) <= 180]
        sample = {k * len(candidates) // 32 for k in range(min(len(candidates), 32))}
        sample.update(k for k, g in enumerate(candidates) if "高考" in "".join(g))
        selection.extend(candidates[k] for k in sorted(sample))
        pages = export(groups)
        for j in range(0, len(pages), 8):
            part = f"book{i+1:02}-{j//8+1:02}"
            count = 0
            for k, page in enumerate(pages[j:j+8]):
                write(ROOT / "batches" / part / f"{part}-{k}.json", encode(page))
                count += len(page)
            batches.append(dict(part=part, groups=count))
        books.append(dict(file=filename, author=author, year=year, bytes=len(data),
                          sha256=digest, url="https://huggingface.co/datasets/" + source + filename,
                          groups=len(groups), lines=sum(map(len, groups)), sample=len(sample),
                          mentions=sum("".join(g).count("高考") for g in groups)))
    files = []
    for i, page in enumerate(export(selection)):
        name = f"novels-{i+1:02}.json"
        write(ROOT / "mixed" / name, encode(page))
        files.append(name)
    write(ROOT / "inventory.json", encode(dict(books=books, batches=batches, mixed=files)))
    print("TXT", len(books), "groups", sum(b["groups"] for b in books),
          "batches", len(batches), "mixed", len(selection), "mentions", sum(b["mentions"] for b in books))


if __name__ == "__main__":
    main()
