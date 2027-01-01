"""Fetch pinned ChatterBot data and export the reviewed background conversations.

Run with Python 3.10+ and PyYAML. No downloaded code is imported or executed.
Keep the upstream license next to any redistributed selection.
"""

import hashlib
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1] / "modelbook/sources/chatterbot"
REPO = "gunthercox/chatterbot-corpus"
COMMIT = "eec45b284424c9784a5baab78368b1a9ff3b656f"
LICENSE = "a3ef744f9a7ddfb090596aeabe99c145adfe0d14f3eafdfb6a70207caded8aea"

# Each list is a manual allowlist for exactly one reviewed revision. Indices
# are zero-based. Tuples select (conversation, first turn, exclusive end).
FILES = {
    "chinese/greetings": (
        "3ee79c3f1c35af1022bf46049968ab22435044b3bc9a287d72c1733c05322329",
        [0, 2, 4, 6, 8, 9, 11, 12, 13, 14, 15, 17, 20, 22, 24],
    ),
    "chinese/conversations": (
        "b689bacb7b35467c5340f18b32a363a3affb76747c0e6bba78c17bbd15fafb66",
        [0, (1, 6, 13), 2, 3, (4, 2, 4), (5, 6, 8), 6, (7, 5, 7), 12, 13, 14],
    ),
    "chinese/emotion": (
        "b49abd01b2102d187dbb0d83ad989115d641d9b6798fa098adde2e7922ea4dff",
        [17, 32, 49],
    ),
    "chinese/sports": (
        "315658785fdefc6e15579d4c82971073a39dabe0ff9bf0b95ed10530dd206803",
        [10, 11],
    ),
    "english/greetings": (
        "0dd7eb8dcee8e2a38cd1a137bcfbd7f3eb732cddfa1bd396fac5a24b063a4d55",
        [4, 8, 11, 16, 20, 24],
    ),
    "english/conversations": (
        "1cf105b5802f377b2dc145f741f7df85629c9ca27e450538165286a75b5e3416",
        [0, (1, 6, 13), 3, (4, 2, 4), 6, 14, (15, 0, 3)],
    ),
}

# Punctuation, word spacing and a typo in the original translation.
EDITS = {
    "我挺好的，你呢": "我挺好的，你呢？",
    "Hi, How is it going?": "Hi, how is it going?",
    "你在作什么?": "你在做什么？",
    "没事谢谢，你呢?": "没事，谢谢，你呢？",
    "吃喝睡 还有旅行。 你喜欢旅行吗?": "吃喝睡，还有旅行。你喜欢旅行吗？",
    "什么让你不开心": "什么让你不开心？",
    "什么让你伤心。": "什么让你伤心？",
    "你会孤单": "你会孤单？",
    "你伤心吗": "你伤心吗？",
    "没有我像以前一样快乐。": "没有，我像以前一样快乐。",
    "你踢足球吗": "你踢足球吗？",
}


def fetch(path: str, expected: str) -> bytes:
    dest = ROOT / path
    if dest.exists():
        data = dest.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"
        try:
            with urllib.request.urlopen(url, timeout=12) as response:
                data = response.read(64 * 1024)
        except (urllib.error.URLError, TimeoutError):
            if not shutil.which("gh"):
                raise
            endpoint = f"repos/{REPO}/contents/{path}?ref={COMMIT}"
            data = subprocess.check_output(
                ["gh", "api", "-H", "Accept: application/vnd.github.raw+json", endpoint],
                timeout=45,
            )
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {dest}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def normalize(line: str, chinese: bool) -> str:
    text = EDITS.get(line.strip(), line.strip())
    if chinese:
        text = text.translate(str.maketrans(".?!,", "。？！，"))
        if not text.endswith(("。", "？", "！")):
            text += "。"
    elif not text.endswith((".", "?", "!")):
        text += "."
    if not 1 <= len(text) <= 160 or not text.isprintable() or text.startswith("/"):
        raise ValueError("Invalid conversational turn")
    return text


def main() -> None:
    fetch("license.md", LICENSE)
    groups = []
    for name, (digest, selections) in FILES.items():
        path = f"chatterbot_corpus/data/{name}.yml"
        rows = yaml.safe_load(fetch(path, digest))["conversations"]
        for selection in selections:
            if isinstance(selection, tuple):
                index, start, end = selection
                row = rows[index][start:end]
            else:
                row = rows[selection]
            group = [normalize(s, name.startswith("chinese/")) for s in row]
            if not 2 <= len(group) <= 8 or group in groups:
                raise ValueError(f"Invalid or repeated group in {path} at {selection}")
            groups.append(group)
    payload = (json.dumps(groups, ensure_ascii=False, indent=2) + "\n").encode()
    if len(payload) > 60 * 1024:
        raise ValueError("Ambient corpus exceeds 60 KiB")
    dest = ROOT / "everyday-web.json"
    dest.write_bytes(payload)
    print(f"{len(groups)} groups, {sum(map(len, groups))} turns, {len(payload)} bytes")
    print(hashlib.sha256(payload).hexdigest(), dest)


if __name__ == "__main__":
    main()
