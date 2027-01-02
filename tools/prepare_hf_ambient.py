"""Prepare reviewed Chinese chat excerpts from a pinned Hugging Face data shard.

Python 3.10+, standard library only. Keep LICENSE, README.source.md and NOTICE
with the selection. Only ambient-hf.json is intended for the listening loop.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1] / "modelbook/sources/hf-chat"
DATASET = "https://huggingface.co/datasets/DALabCommunity/Haidass-Chat-2.0-146M-Data"
REV = "1215c7d20ee5e1a8c0e7b4111a13b65278da9e77"
SHARD = f"{DATASET}/resolve/{REV}/zh/haidass_zh_part_00.jsonl.gz"
SIZE = 524288
PREFIX_SHA = "5e2b9425f257f4376fa3df6070af2f1df2c22fc24b02e63e318a8a7375299970"

# One continuous excerpt per manually reviewed row. Zero-based row and
# [start, stop) indices are valid only for the pinned, hash-checked prefix.
REVIEWED = {
    3: (0, 4), 28: (2, 4), 41: (0, 2), 51: (0, 2), 64: (0, 3),
    77: (0, 2), 136: (0, 2), 225: (0, 2), 251: (0, 2), 265: (0, 3),
    277: (0, 4), 288: (0, 2), 300: (0, 3), 323: (0, 3), 368: (0, 2),
    396: (0, 2), 405: (0, 2), 469: (0, 2), 564: (0, 2), 587: (0, 2),
    612: (0, 2), 729: (2, 4), 738: (2, 6), 842: (0, 2), 846: (0, 4),
    853: (0, 2), 971: (2, 4), 987: (0, 2), 1007: (0, 4), 1022: (0, 2),
}
CATEGORIES = {
    "文娱创作和生活小确幸", "餐桌和家务", "宠物和植物", "进修和兴趣运动",
    "亲友聚会与送礼", "出游和交通", "照顾家人和代沟", "emotion_life",
    "travel_food", "humor_story", "relationships_social",
}
SKIP = re.compile(
    r"[a-zA-Z\d@#/:|<>【】《》“”‘’*]|考|题|试卷|答案|模拟卷|下课|老师|学生|学校"
    r"|地址|号码|隐私|证件|药|病|医生|医院|工资|预算|投资|简历|危险|私信|手术"
    r"|退货|客服|偷拍|侵权|朋友圈|群里|广告|微信|转账|密码|合同|红包|链接|文件"
)


def fetch(name: str, url: str, digest: str, prefix: int = 0) -> bytes:
    path = ROOT / name
    if path.exists():
        data = path.read_bytes()
    else:
        headers = {"Range": f"bytes=0-{prefix - 1}"} if prefix else {}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
            # Bound the read even if the CDN ignores Range.
            data = resp.read(prefix or 65536)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    return data


def usable(text: str) -> bool:
    return 6 <= len(text) <= 55 and text.isprintable() and not SKIP.search(text)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    fetch("LICENSE", "https://www.apache.org/licenses/LICENSE-2.0.txt",
          "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")
    fetch("README.source.md", f"{DATASET}/raw/{REV}/README.md",
          "0614f924d41ecc5807f4beda21c62440ae47d0d07f3ad3d7d099e7590cdfe4a2")
    prefix = fetch("shard-00.prefix.gz", SHARD, PREFIX_SHA, SIZE)
    # The last line may be truncated, including inside a UTF-8 character.
    raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(prefix)
    lines = raw.split(b"\n")[:-1]
    stats = Counter()
    groups = []
    seen = set()
    for i, line in enumerate(lines):
        row = json.loads(line)
        if row["split"] != "zh_dialogue" or row["category"] not in CATEGORIES:
            stats["other_topic"] += 1
            continue
        messages = row["messages"]
        turns = [m["content"].strip() for m in messages]
        if not any(all(map(usable, turns[j:j + 2])) for j in range(0, len(turns) - 1, 2)):
            stats["no_short_pair"] += 1
            continue
        if i not in REVIEWED:
            stats["outside_reviewed_selection"] += 1
            continue
        start, stop = REVIEWED[i]
        group = turns[start:stop]
        if not (2 <= len(group) == stop - start <= 8 and all(map(usable, group))):
            raise ValueError(f"Invalid excerpt at row {i}")
        for j in range(start, stop):
            if messages[j]["role"] != ("user" if j % 2 == 0 else "assistant"):
                raise ValueError(f"Unexpected speaker at row {i}")
        for j, text in enumerate(group):
            key = re.sub(r"\W+", "", text)
            if not key or key in seen:
                raise ValueError(f"Empty or duplicate turn at row {i}")
            seen.add(key)
            if not text.endswith(("。", "！", "？", "…")):
                group[j] += "。"
        groups.append(group)
    if len(groups) != len(REVIEWED):
        raise ValueError("Missing reviewed rows")
    body = ",\n".join("  " + json.dumps(g, ensure_ascii=False) for g in groups)
    data = ("[\n" + body + "\n]\n").encode()
    (ROOT / "NOTICE").write_text(
        "DALabCommunity, Haidass Chat 2.0 Unified Bilingual Dataset (Apache-2.0)\n"
        f"{SHARD}\nBytes 0-{SIZE - 1} SHA-256 {PREFIX_SHA}\n"
        "Modified selection of synthetic Chinese dialogue excerpts. Original roles "
        "and metadata omitted, surrounding whitespace and final punctuation normalized.\n",
        encoding="utf-8",
    )
    (ROOT / "ambient-hf.json").write_bytes(data)
    print(f"{len(lines)} complete rows, exclusions {dict(stats)}")
    print(f"{len(groups)} groups, {len(seen)} distinct turns, {len(data)} bytes")
    print(f"ambient-hf.json SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
