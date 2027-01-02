"""Prepare reviewed CC BY 4.0 Chinese story excerpts for nncoss listening.

Run python3 tools/prepare_fiction_zh.py --fetch once to get the two translations.
Run without --fetch for offline regeneration from the same source files.
Keep fiction-zh.sources.txt with fiction-zh.json when copying the excerpts.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "modelbook/sources/fiction-zh"
REPO = "https://github.com/global-asp/global-asp"
SNAPSHOT = "b96577c6234d7f1606d0e19292346553373e29b5"
RAW = f"https://raw.githubusercontent.com/global-asp/global-asp/{SNAPSHOT}/zh/"

# Each tuple contains one or more consecutive, one-based picture-book pages.
STORIES = [
    {
        "file": "0243_和奶奶一起过暑假.md",
        "author": "Violet Otieno",
        "original": "Holidays with grandmother",
        "source": "https://africanstorybook.org/newviewer/index.php?bt=1&dual=false&id=12084",
        "first_zh": "b4f0ce1510c713c74b9cb1c4a406aaec8eead6e6",
        "sha256": "e09a727e5c95eadfdd26e956ac146a2babfef371348965bc18aac3385ce49921",
        "pages": [(1,), (2,), (3, 4), (5,), (8, 9, 10), (11, 12, 13),
                  (15, 16), (17,), (18, 19), (20,)],
    },
    {
        "file": "0324_离家进城的那一天.md",
        "author": "Lesley Koyi, Ursula Nafula",
        "original": "The day I left home for the city",
        "source": "https://africanstorybook.org/newviewer/index.php?bt=1&dual=false&id=15029",
        "first_zh": "a6d7b85a4f3380f9cabb56dbb795fb06488ffa5e",
        "sha256": "34b51ea72e51a5e271f775c6812e1f95e8ff934d3f7f9a386f055f4d9e1ab31f",
        "pages": [(1,), (3, 4), (5, 6), (7, 8), (9, 10, 11), (12, 13),
                  (14,), (15, 16)],
    },
]


def load(story, fetch):
    path = ROOT / story["file"]
    if fetch:
        with urlopen(RAW + quote(path.name), timeout=30) as response:
            data = response.read(65536)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != story["sha256"]:
        raise ValueError(f"Expected the reviewed Global ASP edition of {path.name}")
    if fetch:
        path.write_bytes(data)
    return data.decode("utf-8").split("##")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download pinned source files")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    excerpts = []
    credits = [
        "fiction-zh.json",
        "© African Storybook Initiative 2015",
        "中文翻译 Vicky Liu，2016 年收录于 Global ASP。",
        "中文文本按 CC BY 4.0 使用 https://creativecommons.org/licenses/by/4.0/",
        "仅摘录文字，按页选择、合并相邻页和分句，去除页面标记与空白。未收录图片和音频。",
    ]
    for story in STORIES:
        pages = load(story, args.fetch)
        start = len(excerpts) + 1
        for indices in story["pages"]:
            text = "".join(pages[i].strip() for i in indices)
            lines = re.findall(r".+?[。！？]”?", text)
            if ("".join(lines) != text or not 2 <= len(lines) <= 5
                    or any(len(s) > 160 or s.startswith("/") for s in lines)):
                raise ValueError(f"Invalid passage in {story['file']} on pages {indices}")
            excerpts.append(lines)
        credits.extend([
            "",
            f"第 {start}–{len(excerpts)} 段 《{pages[0].strip('# ').strip()}》",
            f"{story['original']} — {story['author']}",
            story["source"],
            f"https://www.storybookscanada.ca/stories/zh/{story['file'][:4]}/",
            f"{REPO}/commit/{story['first_zh']}",
            f"{REPO}/blob/{SNAPSHOT}/zh/{quote(story['file'])}",
            "各段原书页码 " + "；".join("、".join(map(str, p)) for p in story["pages"]),
        ])
    rows = [json.dumps(group, ensure_ascii=False) for group in excerpts]
    (ROOT / "fiction-zh.sources.txt").write_bytes(("\n".join(credits) + "\n").encode())
    (ROOT / "fiction-zh.json").write_bytes(("[\n  " + ",\n  ".join(rows) + "\n]\n").encode())
    print(f"{len(excerpts)} passages, {sum(map(len, excerpts))} sentences")


if __name__ == "__main__":
    main()
