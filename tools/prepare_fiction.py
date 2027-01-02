"""Extract reviewed passages from local CC BY-NC-SA editions for noncommercial reading.

Place the four files at the URLs below in modelbook/sources/fiction/ and run
python3 tools/prepare_fiction.py. Keep fiction-en.sources.json with the selection.
Only the selected passages go into the reading file. No network or training.
"""

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "modelbook/sources/fiction"
CC = "https://creativecommons.org/licenses/by-nc-sa/"
ARCHIVE = "https://archive.org/download/starfish_rifters/"

# Each selection is tied to a reviewed file. Indices are one-based TXT lines or
# XHTML paragraphs in ascending split-file order for the non-OCR Starfish text.
BOOKS = [
    {
        "title": "Starfish",
        "author": "Peter Watts",
        "first_published": 1999,
        "source": "https://archive.org/details/starfish_rifters",
        "edition": "Unglue.it archive. Use the EPUB for passages, the TXT is OCR.",
        "license": CC + "2.5/",
        "notice": "The EPUB and TXT both specify 2.5, despite the archive listing 3.0.",
        "file": "starfish.epub",
        "url": ARCHIVE + "starfish.epub",
        "sha256": "65ca103e64f89ee0f012bd36e675d55ec6d87ffe86e5af63cefa87d944938400",
        "ocr": {
            "file": "starfish_djvu.txt",
            "url": ARCHIVE + "starfish_djvu.txt",
            "sha256": "fe4208f582c9c8af14a9a892633e0f6d62ea43825048505adc45caac234a5228",
        },
        "paragraphs": [
            265, 291, 367, 403, 404, 436, 683, 726, 795, 887, 2663, 2986,
            3795, 4034, 4205, 4372, 4407, 4636, 4839,
        ],
    },
    {
        "title": "Makers",
        "author": "Cory Doctorow",
        "first_published": 2009,
        "source": "https://craphound.com/makers/download/",
        "edition": "Plain text updated 24 Jan 2012.",
        "license": CC + "3.0/",
        "notice": "The author describes a US license and links to 3.0 Unported.",
        "file": "Makers.txt",
        "url": "https://craphound.com/makers/Cory_Doctorow_-_Makers.txt",
        "sha256": "5cbea89a6bc6a25ad6066baf365170f82311bbc12d5aea97a8349699be54c993",
        "lines": [
            781, 2295, 2625, 3155, 4171, 4197, 4231, 4425, 4433, 4921, 5473,
            5477, 5529, 5549, 5557, 6579, 7387, 7695, 7849, 8635, 9492,
            10250, 10368,
        ],
    },
    {
        "title": "For the Win",
        "author": "Cory Doctorow",
        "first_published": 2010,
        "source": "https://craphound.com/ftw/download/",
        "edition": "Plain text updated 20 Nov 2012.",
        "license": CC + "3.0/",
        "notice": "The text includes 3.0 Unported terms and US license markup.",
        "file": "For_the_Win.txt",
        "url": "https://craphound.com/ftw/Cory_Doctorow_-_For_the_Win.txt",
        "sha256": "91e55b052c91beea3467e99b57f3ef56edc2d9e1bf0bab8de64573aaf5bfe2be",
        "lines": [
            522, 700, 870, 1194, 2514, 2634, 2876, 2914, 3672, 5396, 6160,
            6976,
        ],
    },
]


def verified_bytes(source):
    data = (ROOT / source["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"Unreviewed revision of {source['file']}")
    return data


def passages(book):
    data = verified_bytes(book)
    if "paragraphs" in book:
        verified_bytes(book["ocr"])
        lines = []
        with ZipFile(io.BytesIO(data)) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".htm"):
                    page = ET.fromstring(archive.read(name))
                    for paragraph in page.findall(".//{*}p"):
                        lines.append(" ".join("".join(paragraph.itertext()).split()))
        indices = book["paragraphs"]
    else:
        lines = data.decode("utf-8-sig").splitlines()
        indices = book["lines"]
    for index in indices:
        line = lines[index - 1].strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        group = re.split(r"(?<=[.!?]) +(?=[A-Z])", line)
        if not 2 <= len(group) <= 5 or any(not 12 <= len(s) <= 160 for s in group):
            raise ValueError(f"Check {book['file']} at {index}")
        yield group


def main():
    groups = []
    credits = []
    for book in BOOKS:
        first = len(groups) + 1
        groups.extend(passages(book))
        credits.append(dict(book, first_group=first, last_group=len(groups)))
    count = sum(map(len, groups))
    data = (json.dumps(groups, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if len(groups) > 54 or not 150 <= count <= 200 or len(data) >= 60 * 1024:
        raise ValueError("Review the size of the selection")
    digest = hashlib.sha256(data).hexdigest()
    metadata = {
        "selection": "fiction-en.json",
        "sha256": digest,
        "groups": len(groups),
        "sentences": count,
        "use": "Local noncommercial reading. Keep attribution and share alike per work.",
        "changes": "Selected passages, normalized spacing, removed outer speech quotes and split sentences.",
        "indexing": "One-based TXT lines or EPUB paragraphs in sorted .htm files.",
        "books": credits,
    }
    (ROOT / "fiction-en.sources.json").write_bytes(
        (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    )
    (ROOT / "fiction-en.json").write_bytes(data)
    print(f"{len(groups)} groups, {count} sentences, {len(data)} bytes, SHA256 {digest}")


if __name__ == "__main__":
    main()
