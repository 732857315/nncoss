"""nncoss 模型包（.nncoss）的读写，供辅助脚本使用。

格式见 docs/format.md，Rust 侧的实现在 crates/nncoss-nn/src/package.rs。这里只有脚本需要的部分：
读清单、取出包中的文件与对话模型的解码器，以及把解码器（`.nncossllm` 编码）与分词器装成对话模型
的包。同样的输入写出的文件与 `nncoss pack <解码器文件> --tokenizer <tokenizer.json>` 逐字节相同。
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import BinaryIO, Iterator, Union

MAGIC = b"NNCSPKG\0"
VERSION = 1
FORMAT = "nncoss-package"
ALIGN = 64
EXTENSION = ".nncoss"

# 对话模型的包：分词器与解码器的位置（与 crates/nncoss-llm/src/task.rs 相同）。
LLM_KIND = "llm"
LLM_WEIGHTS = "model.safetensors"
LLM_DECODER = "model"
TOKENIZER = "tokenizer.json"

# 解码器（nncoss-llm 的编码）头部：魔数与 flags 的位置。
DECODER_MAGIC = b"NNCSLLM\0"
DECODER_FLAGS_OFFSET = 48
FLAG_Q4_WEIGHTS = 8
FLAG_INT8_WEIGHTS = 32

CHUNK = 8 << 20

Content = Union[bytes, bytearray, str, os.PathLike]


def align(value: int) -> int:
    return (value + ALIGN - 1) // ALIGN * ALIGN


def decoder_format(header: bytes) -> str:
    """解码器的格式名（清单中的 precision）：q4、int8 或 f32。"""
    if header[: len(DECODER_MAGIC)] != DECODER_MAGIC or len(header) < DECODER_FLAGS_OFFSET + 4:
        raise ValueError("不是 nncoss-llm 编码的解码器")
    (flags,) = struct.unpack_from("<I", header, DECODER_FLAGS_OFFSET)
    if flags & FLAG_Q4_WEIGHTS:
        return "q4"
    if flags & FLAG_INT8_WEIGHTS:
        return "int8"
    return "f32"


def read_manifest(path: str | os.PathLike) -> tuple[dict, int]:
    """清单与数据区在文件中的起点。"""
    with open(path, "rb") as stream:
        head = stream.read(16)
        if len(head) < 16 or head[:8] != MAGIC:
            raise ValueError(f"{path} 不是 nncoss 模型包")
        version, length = struct.unpack("<II", head[8:16])
        if version != VERSION:
            raise ValueError(f"{path} 的格式版本 {version} 不受支持")
        text = stream.read(length)
    if len(text) != length:
        raise ValueError(f"{path} 被截断")
    manifest = json.loads(text)
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise ValueError(f"{path} 的清单不是 nncoss 模型包")
    return manifest, align(16 + length)


def is_package(path: str | os.PathLike) -> bool:
    with open(path, "rb") as stream:
        return stream.read(len(MAGIC)) == MAGIC


def _span(path: str | os.PathLike, entry: dict, start: int) -> tuple[int, int]:
    offset, length = start + entry["offset"], entry["length"]
    if offset + length > os.path.getsize(path):
        raise ValueError(f"{path} 被截断")
    return offset, length


def decoder_span(
    path: str | os.PathLike, group: str = LLM_WEIGHTS, prefix: str = LLM_DECODER
) -> tuple[int, int]:
    """解码器在文件中的（位置，长度）；默认是对话模型的解码器。"""
    manifest, start = read_manifest(path)
    try:
        entry = manifest["weights"][group]["decoders"][prefix]
    except KeyError:
        raise ValueError(f"{path} 中没有 {group} 的解码器 {prefix}") from None
    return _span(path, entry, start)


def read_decoder(path: str | os.PathLike) -> bytes:
    """对话模型包中解码器的全部字节。"""
    offset, length = decoder_span(path)
    with open(path, "rb") as stream:
        stream.seek(offset)
        return stream.read(length)


def read_file(path: str | os.PathLike, name: str) -> bytes:
    """包中的文件，例如 tokenizer.json。"""
    manifest, start = read_manifest(path)
    if name not in manifest["files"]:
        raise ValueError(f"{path} 中没有 {name}")
    offset, length = _span(path, manifest["files"][name], start)
    with open(path, "rb") as stream:
        stream.seek(offset)
        return stream.read(length)


def decoder_chunks(path: str | os.PathLike, chunk_size: int) -> Iterator[bytes]:
    """按固定大小分块读出对话模型包中的解码器（交给分块加载器，不在内存中另存整个解码器）。"""
    offset, length = decoder_span(path)
    with open(path, "rb") as stream:
        stream.seek(offset)
        while length:
            block = stream.read(min(chunk_size, length))
            if not block:
                raise ValueError(f"{path} 被截断")
            length -= len(block)
            yield block


def decoder_head(path: str | os.PathLike, count: int) -> bytes:
    """解码器开头的 `count` 个字节（头部）。"""
    offset, length = decoder_span(path)
    with open(path, "rb") as stream:
        stream.seek(offset)
        return stream.read(min(count, length))


def read_tokenizer(path: str | os.PathLike):
    """对话模型包中的分词器（需要 tokenizers）。"""
    from tokenizers import Tokenizer

    return Tokenizer.from_str(read_file(path, TOKENIZER).decode("utf-8"))


def decoder_sha256(path: str | os.PathLike) -> str:
    """解码器部分的 SHA-256（与原来单独的 `.nncossllm` 文件的 SHA-256 相同）。"""
    offset, length = decoder_span(path)
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        stream.seek(offset)
        while length:
            block = stream.read(min(CHUNK, length))
            if not block:
                raise ValueError(f"{path} 被截断")
            digest.update(block)
            length -= len(block)
    return digest.hexdigest()


def _length(content: Content) -> int:
    if isinstance(content, (bytes, bytearray)):
        return len(content)
    return os.path.getsize(content)


def _head(content: Content, count: int) -> bytes:
    if isinstance(content, (bytes, bytearray)):
        return bytes(content[:count])
    with open(content, "rb") as stream:
        return stream.read(count)


def _copy(content: Content, out: BinaryIO) -> None:
    if isinstance(content, (bytes, bytearray)):
        out.write(content)
        return
    with open(content, "rb") as stream:
        while block := stream.read(CHUNK):
            out.write(block)


def _check_name(name: str) -> None:
    parts = name.split("/")
    if not name or "\\" in name or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"包中的文件名不合法：{name!r}")


def write_llm(
    output: str | os.PathLike,
    decoder: Content,
    tokenizer: Content,
    extra: dict[str, Content] | None = None,
) -> int:
    """把解码器与分词器（以及 `extra` 中的其他文件）装成对话模型的包，返回文件大小。

    内容可以是 bytes 或文件路径。先写到 `<输出>.partial`，写完再改名。
    """
    files: dict[str, Content] = {TOKENIZER: tokenizer, **(extra or {})}
    for name in files:
        _check_name(name)
    offset = 0
    items: list[tuple[int, Content]] = []
    entries = {}

    def place(length: int) -> int:
        nonlocal offset
        at = align(offset)
        offset = at + length
        return at

    for name in sorted(files):
        length = _length(files[name])
        at = place(length)
        entries[name] = {"length": length, "offset": at}
        items.append((at, files[name]))
    decoder_length = _length(decoder)
    decoder_at = place(decoder_length)
    items.append((decoder_at, decoder))
    manifest = {
        "files": entries,
        "format": FORMAT,
        "kind": LLM_KIND,
        "version": VERSION,
        "weights": {
            LLM_WEIGHTS: {
                "decoders": {
                    LLM_DECODER: {
                        "length": decoder_length,
                        "offset": decoder_at,
                        "precision": decoder_format(_head(decoder, 64)),
                    }
                },
                "tensors": {},
            }
        },
    }
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    try:
        with open(partial, "wb") as out:
            out.write(MAGIC + struct.pack("<II", VERSION, len(text)) + text)
            data = align(out.tell())
            for at, content in items:
                out.write(b"\0" * (data + at - out.tell()))
                _copy(content, out)
                if out.tell() != data + at + _length(content):
                    raise ValueError("写入时内容的长度发生了变化")
        os.replace(partial, output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    read_manifest(output)
    return output.stat().st_size


@contextlib.contextmanager
def decoder_file(
    output: str | os.PathLike, tokenizer: str | os.PathLike, extra: dict[str, Content] | None = None
) -> Iterator[Path]:
    """导出对话模型时用：给出临时的解码器路径 `<输出>.decoder`，写完后与分词器装成包并删除它。

    分词器在开始写解码器之前检查，免得长时间的转换在最后一步失败。
    """
    if not Path(tokenizer).is_file():
        raise SystemExit(f"找不到分词器 {tokenizer}；用 --tokenizer 指定 tokenizer.json")
    output = Path(output)
    decoder = output.with_name(output.name + ".decoder")
    try:
        yield decoder
        size = write_llm(output, decoder, tokenizer, extra)
    finally:
        decoder.unlink(missing_ok=True)
    print(f"已写出模型包 {output}（{size:,} 字节，分词器 {tokenizer}）")
