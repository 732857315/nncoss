"""薄 Python wasmtime 宿主工具：仅负责在外部运行编译产物 .wasm 并与原生 Rust nncoss 对拍。

所有核心计算、量化、模型打包、蒸馏与 Web 验收均已由 nncoss 纯 Rust 代码承担；本脚本只提供
wasmtime 宿主桥接，统一整合原 check_wasm_llm / check_golden_llm / check_wasm_models /
bench_wasm_llm / run_qwen3(--target wasm) 五个脚本。

子命令：
  abi     对拍 libnncoss_runtime 与 nncoss_runtime.wasm 的全部 nncoss_llm_* ABI、分块加载与错误路径（CI 用）
  golden  对拍 6 组 PyTorch 黄金夹具在原生 C ABI 与 nncoss_runtime.wasm 上的一致性（CI 用）
  models  对拍 nncoss_runtime.wasm 与原生 `nncoss run`（支持 --tiny、--model、--gpu，CI 用）
  bench   测量 nncoss_runtime.wasm 在 tiny/small 合成基准上的速度
  run     用 nncoss_runtime.wasm 运行单个 .nncoss 模型包（单次 --prompt 或 JSON 请求）
"""
import argparse
import ctypes
import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tmp" / "check_wasm"
TINY_FIXTURE = ROOT / "crates/nncoss-llm/tests/fixtures/tiny_v1.nncossllm"
GOLDEN_DIR = ROOT / "crates/nncoss-llm/tests/fixtures/golden"
DEFAULT_RUNTIME_WASM = ROOT / "target/wasm32-unknown-unknown/release/nncoss_runtime.wasm"
DEFAULT_LLM_WASM = DEFAULT_RUNTIME_WASM
DEFAULT_NNCOSS = ROOT / "target/release/nncoss"

OK, INVALID_ARGUMENT, INVALID_MODEL, TOKEN_OUT_OF_RANGE, NO_LOGITS, OUTPUT_TOO_SMALL = 0, -1, -2, -5, -6, -7
GOLDEN_MAGIC, GOLDEN_VERSION = b"NNCSGLD\0", 1
GOLDEN_HEADER = struct.Struct("<4I")
ABS_TOLERANCE, REL_TOLERANCE = 1e-4, 1e-4
WAVE_TOLERANCE = 1e-3
PKG_MAGIC = b"NNCSPKG\0"
LOAD_LINE = re.compile(r"^加载 .*（\w+，(.*)）：([0-9.]+) s$")
RUN_LINE = re.compile(r"^运行：([0-9.]+) s$")

DEFAULT_REQUESTS = {
    "llm": {"prompt": "The capital of France is", "max_tokens": 24},
    "tts": {"text": "吻灵枢是跨平台的神经网络框架。", "greedy": True, "codes": True, "format": "f32"},
    "asr": {},
    "vision": {"raw_width": 256, "raw_height": 256, "mm_per_px": 0.5, "score_threshold": 0.35},
}
FOUND_MODELS = [
    "model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss",
    "model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss",
    "model/Qwen3-ASR-0.6B-int8.nncoss",
]

C = ctypes
NATIVE_SIGNATURES = {
    "nncoss_llm_abi_version": ([], C.c_uint32),
    "nncoss_llm_last_error": ([], C.c_void_p),
    "nncoss_llm_alloc": ([C.c_size_t], C.c_void_p),
    "nncoss_llm_dealloc": ([C.c_void_p, C.c_size_t], C.c_int),
    "nncoss_llm_model_load": ([C.c_void_p, C.c_size_t], C.c_void_p),
    "nncoss_llm_model_loader_new": ([C.c_size_t], C.c_void_p),
    "nncoss_llm_model_loader_write": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
    "nncoss_llm_model_loader_finish": ([C.c_void_p], C.c_void_p),
    "nncoss_llm_model_loader_free": ([C.c_void_p], None),
    "nncoss_llm_model_free": ([C.c_void_p], None),
    "nncoss_llm_model_vocab_size": ([C.c_void_p], C.c_uint32),
    "nncoss_llm_model_max_context": ([C.c_void_p], C.c_uint32),
    "nncoss_llm_session_new": ([C.c_void_p, C.c_size_t], C.c_void_p),
    "nncoss_llm_session_free": ([C.c_void_p], None),
    "nncoss_llm_session_reset": ([C.c_void_p], C.c_int),
    "nncoss_llm_session_position": ([C.c_void_p], C.c_size_t),
    "nncoss_llm_prefill": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
    "nncoss_llm_decode": ([C.c_void_p, C.c_uint32], C.c_int),
    "nncoss_llm_set_sampler": ([C.c_void_p, C.c_float, C.c_uint32, C.c_float, C.c_uint64], C.c_int),
    "nncoss_llm_sample": ([C.c_void_p, C.c_void_p], C.c_int),
    "nncoss_llm_copy_logits": ([C.c_void_p, C.c_void_p, C.c_size_t], C.c_int),
}
POINTER_RESULTS = {n for n, (_, r) in NATIVE_SIGNATURES.items() if r is C.c_void_p}


class GoldenMismatch(AssertionError):
    pass


def native_library_name():
    if sys.platform == "darwin":
        return "libnncoss_runtime.dylib"
    return "nncoss_runtime.dll" if sys.platform == "win32" else "libnncoss_runtime.so"


class NativeTarget:
    name = "原生"

    def __init__(self, path):
        lib = ctypes.CDLL(str(path))
        self.functions = {}
        for name, (argtypes, restype) in NATIVE_SIGNATURES.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
            self.functions[name] = fn

    def call(self, name, *args):
        val = self.functions[name](*args)
        return (val or 0) if name in POINTER_RESULTS else val

    def write(self, ptr, data):
        ctypes.memmove(ptr, data, len(data))

    def read(self, ptr, length):
        return ctypes.string_at(ptr, length)

    def read_c_string(self, ptr):
        return ctypes.string_at(ptr)


class WasmTarget:
    name = "WASM"

    def __init__(self, path, memory_reservation=64 * 1024 * 1024):
        try:
            from wasmtime import Config, Engine, FuncType, Linker, Module, Store, ValType
        except ImportError as err:
            raise SystemExit("WASM 验收依赖 wasmtime，请安装：pip install wasmtime==50.0.1") from err
        cfg = Config()
        cfg.memory_guard_size = 1 << 20
        cfg.memory_reservation = memory_reservation
        cfg.memory_reservation_for_growth = 64 * 1024 * 1024
        cfg.signals_based_traps = False
        cfg.parallel_compilation = False
        self.store = Store(Engine(cfg))
        module = Module.from_file(self.store.engine, str(path))
        linker = Linker(self.store.engine)
        read_ty = FuncType([ValType.i32(), ValType.i64(), ValType.i32(), ValType.i32()], [ValType.i32()])
        linker.define_func("nncoss_host", "read", read_ty, lambda _f, _o, _b, _l: -1)
        self.exports = linker.instantiate(self.store, module).exports(self.store)
        self.memory = self.exports["memory"]

    def call(self, name, *args):
        val = self.exports[name](self.store, *args)
        return (val & 0xFFFFFFFF) if name in POINTER_RESULTS else val

    def write(self, ptr, data):
        self.memory.write(self.store, data, ptr)

    def read(self, ptr, length):
        return bytes(self.memory.read(self.store, ptr, ptr + length))

    def read_c_string(self, ptr):
        out = bytearray()
        while (b := self.read(ptr + len(out), 1)) != b"\0":
            out.extend(b)
        return bytes(out)


def expect(cond, target, msg):
    if not cond:
        raise RuntimeError(f"{target.name} {msg}")


def last_error(target):
    ptr = target.call("nncoss_llm_last_error")
    expect(ptr != 0, target, "last_error 返回空指针")
    return target.read_c_string(ptr).decode("utf-8")


def with_buffer(target, length, fn):
    ptr = target.call("nncoss_llm_alloc", length)
    expect(ptr != 0, target, f"分配 {length} 字节失败")
    try:
        return fn(ptr)
    finally:
        expect(target.call("nncoss_llm_dealloc", ptr, length) == OK, target, "释放缓冲区失败")


def prefill(target, session, tokens):
    data = struct.pack(f"<{len(tokens)}I", *tokens)
    return with_buffer(
        target, len(data),
        lambda p: (target.write(p, data), st := target.call("nncoss_llm_prefill", session, p, len(tokens)),
                   (st, last_error(target) if st != OK else ""))[2],
    )


def copy_logits(target, session, length):
    def run(ptr):
        st = target.call("nncoss_llm_copy_logits", session, ptr, length)
        if st != OK:
            return st, None, last_error(target)
        return st, list(struct.unpack(f"<{length}f", target.read(ptr, length * 4))), ""
    return with_buffer(target, max(length, 1) * 4, run)


def sample(target, session):
    def run(ptr):
        st = target.call("nncoss_llm_sample", session, ptr)
        return st, struct.unpack("<I", target.read(ptr, 4))[0], (last_error(target) if st != OK else "")
    return with_buffer(target, 4, run)


def load_model(target, data):
    def run(ptr):
        target.write(ptr, data)
        m = target.call("nncoss_llm_model_load", ptr, len(data))
        return m, (last_error(target) if m == 0 else "")
    return with_buffer(target, len(data), run)


def stream_model(target, chunks, total, chunk_size):
    loader = target.call("nncoss_llm_model_loader_new", total)
    expect(loader != 0, target, "模型加载器创建失败")

    def run(ptr):
        for chunk in chunks:
            target.write(ptr, chunk)
            st = target.call("nncoss_llm_model_loader_write", loader, ptr, len(chunk))
            if st != OK:
                return 0, st, last_error(target)
        m = target.call("nncoss_llm_model_loader_finish", loader)
        return m, OK, (last_error(target) if m == 0 else "")

    try:
        return with_buffer(target, chunk_size, run)
    finally:
        target.call("nncoss_llm_model_loader_free", loader)


# ---------------------------------------------------------------------------
# 1. ABI 与错误路径对拍（nncoss_runtime.wasm vs libnncoss_runtime）
# ---------------------------------------------------------------------------

def run_abi_scenario(target, data):
    vocab, max_ctx, chunk_sz, errors = 5, 16, 7, []

    def expect_st(st, want, label, msg=None):
        expect(st == want, target, f"{label} 状态码为 {st}，预期 {want}")
        if want != OK:
            m = last_error(target) if msg is None else msg
            expect(m, target, f"{label} 未设置错误消息")
            errors.append((label, st, m))

    expect(target.call("nncoss_llm_abi_version") == 1, target, "ABI 版本错误")
    expect_st(target.call("nncoss_llm_dealloc", 0, 1), INVALID_ARGUMENT, "dealloc_null")
    truncated, msg = load_model(target, data[:-1])
    expect(truncated == 0 and msg, target, "截断模型被错误接受")
    errors.append(("model_load_truncated", None, msg))

    model, msg = load_model(target, data)
    expect(model != 0, target, "模型加载失败：" + msg)
    expect(target.call("nncoss_llm_model_vocab_size", model) == vocab, target, "词表尺寸错误")
    expect(target.call("nncoss_llm_model_max_context", model) == max_ctx, target, "上下文上限错误")
    session = target.call("nncoss_llm_session_new", model, 8)
    target.call("nncoss_llm_model_free", model)
    expect(session != 0, target, "会话创建失败")

    st, _, msg = copy_logits(target, session, vocab)
    expect_st(st, NO_LOGITS, "copy_logits_before_prefill", msg)
    st, msg = prefill(target, session, [1, 99])
    expect_st(st, TOKEN_OUT_OF_RANGE, "prefill_bad_token", msg)
    expect(target.call("nncoss_llm_session_position", session) == 0, target, "失败的 prefill 改变了位置")

    st, _ = prefill(target, session, [1, 2])
    expect_st(st, OK, "prefill")
    expect(target.call("nncoss_llm_session_position", session) == 2, target, "prefill 位置错误")
    st, _, msg = copy_logits(target, session, vocab - 1)
    expect_st(st, OUTPUT_TOO_SMALL, "copy_logits_too_small", msg)
    expect_st(target.call("nncoss_llm_set_sampler", session, 1.0, 0, 0.0, 0), INVALID_ARGUMENT, "set_sampler_bad_top_p")

    st, next_tok, _ = sample(target, session)
    expect_st(st, OK, "sample")
    st, first_logits, _ = copy_logits(target, session, vocab)
    expect_st(st, OK, "copy_logits")
    expect_st(target.call("nncoss_llm_decode", session, 99), TOKEN_OUT_OF_RANGE, "decode_bad_token")
    expect_st(target.call("nncoss_llm_decode", session, next_tok), OK, "decode")
    expect(target.call("nncoss_llm_session_position", session) == 3, target, "decode 位置错误")
    st, second_logits, _ = copy_logits(target, session, vocab)
    expect_st(st, OK, "copy_logits_after_decode")
    expect_st(target.call("nncoss_llm_session_reset", session), OK, "reset")
    expect(target.call("nncoss_llm_session_position", session) == 0, target, "reset 位置错误")
    st, _, msg = copy_logits(target, session, vocab)
    expect_st(st, NO_LOGITS, "copy_logits_after_reset", msg)
    target.call("nncoss_llm_session_free", session)

    chunks = lambda b: (b[i:i + chunk_sz] for i in range(0, len(b), chunk_sz))
    total = len(data)
    m, _, msg = stream_model(target, chunks(data), total, chunk_sz)
    expect(m != 0, target, "分块加载失败：" + msg)
    s = target.call("nncoss_llm_session_new", m, 8)
    target.call("nncoss_llm_model_free", m)
    st, _ = prefill(target, s, [1, 2])
    expect_st(st, OK, "stream_prefill")
    st, sl, _ = copy_logits(target, s, vocab)
    expect_st(st, OK, "stream_copy_logits")
    target.call("nncoss_llm_session_free", s)
    expect(sl == first_logits, target, "分块与整块 logits 不一致")

    m, st, msg = stream_model(target, chunks(data[:-1]), total, chunk_sz)
    expect(m == 0 and st == OK and msg, target, "截断分块被错误接受")
    errors.append(("loader_truncated", None, msg))
    m, st, msg = stream_model(target, chunks(data), total - 1, chunk_sz)
    expect(m == 0, target, "短声明长度被错误接受")
    expect_st(st, INVALID_MODEL, "loader_short_declared_length", msg)
    m, st, msg = stream_model(target, chunks(data + b"\0"), total, chunk_sz)
    expect(m == 0, target, "超长写入被错误接受")
    expect_st(st, INVALID_ARGUMENT, "loader_overlong_write", msg)

    loader = target.call("nncoss_llm_model_loader_new", total)
    expect(target.call("nncoss_llm_model_loader_finish", loader) == 0, target, "空加载器被接受")
    errors.append(("loader_finish_empty", None, last_error(target)))
    expect(target.call("nncoss_llm_model_loader_finish", loader) == 0, target, "加载器被重复结束")
    errors.append(("loader_finish_twice", None, last_error(target)))
    expect_st(target.call("nncoss_llm_model_loader_write", loader, 0, 0), INVALID_ARGUMENT, "loader_write_after_finish")
    target.call("nncoss_llm_model_loader_free", loader)
    expect_st(target.call("nncoss_llm_model_loader_write", 0, 0, 0), INVALID_ARGUMENT, "loader_write_null")
    return next_tok, first_logits, second_logits, errors


def cmd_abi(args):
    data = args.model.read_bytes()
    nt, n1, n2, ne = run_abi_scenario(NativeTarget(args.native), data)
    wt, w1, w2, we = run_abi_scenario(WasmTarget(args.wasm), data)
    if nt != wt:
        raise AssertionError(f"原生/WASM 采样不一致：{nt} != {wt}")
    if ne != we:
        raise AssertionError(f"原生/WASM 错误路径不一致：{ne} != {we}")
    for a, b in zip(n1 + n2, w1 + w2):
        if not math.isclose(a, b, rel_tol=1e-5, abs_tol=2e-5):
            raise AssertionError(f"原生/WASM logits 不一致：{a} != {b}")
    max_err = max(abs(a - b) for a, b in zip(n1 + n2, w1 + w2))
    print(f"原生/WASM LLM 验收通过：token={nt}，错误路径={len(ne)} 项一致，最大 logits 误差={max_err:.3g}")


# ---------------------------------------------------------------------------
# 2. PyTorch 黄金夹具对拍（同时供 make_golden_llm.py 复用）
# ---------------------------------------------------------------------------

def encode_golden(vocab, prompt, greedy, logits):
    tokens = list(prompt) + list(greedy)
    flat = [v for row in logits for v in row]
    return b"".join((
        GOLDEN_MAGIC,
        GOLDEN_HEADER.pack(GOLDEN_VERSION, vocab, len(prompt), len(greedy)),
        struct.pack(f"<{len(tokens)}I", *tokens),
        struct.pack(f"<{len(flat)}f", *flat),
    ))


def decode_golden(data):
    start = len(GOLDEN_MAGIC)
    if data[:start] != GOLDEN_MAGIC or len(data) < start + GOLDEN_HEADER.size:
        raise ValueError("黄金数据 magic 不匹配或被截断")
    ver, vocab, plen, glen = GOLDEN_HEADER.unpack_from(data, start)
    if ver != GOLDEN_VERSION or vocab == 0 or plen < 2:
        raise ValueError(f"无效的黄金数据头部：ver={ver} vocab={vocab} plen={plen}")
    count, off = plen + glen, start + GOLDEN_HEADER.size
    if len(data) != off + count * 4 + count * vocab * 4:
        raise ValueError("黄金数据长度与头部不符")
    tokens = list(struct.unpack_from(f"<{count}I", data, off))
    flat = struct.unpack_from(f"<{count * vocab}f", data, off + count * 4)
    return {
        "vocab": vocab,
        "prompt": tokens[:plen],
        "greedy": tokens[plen:],
        "logits": [list(flat[r * vocab:(r + 1) * vocab]) for r in range(count)],
    }


def within_tolerance(actual, expected):
    return abs(actual - expected) <= ABS_TOLERANCE + REL_TOLERANCE * abs(expected)


def run_case(target, name, model_bytes, golden):
    vocab, prompt, greedy, expected = golden["vocab"], golden["prompt"], golden["greedy"], golden["logits"]
    tokens = prompt + greedy
    model, msg = load_model(target, model_bytes)
    expect(model != 0, target, f"{name} 模型加载失败：{msg}")

    def check_logits(label, actual, exp):
        mx = 0.0
        for idx, (l, r) in enumerate(zip(actual, exp)):
            if not within_tolerance(l, r):
                raise GoldenMismatch(f"{target.name} {label} logit[{idx}]={l!r} != {r!r}")
            mx = max(mx, abs(l - r))
        return mx

    try:
        expect(target.call("nncoss_llm_model_vocab_size", model) == vocab, target, f"{name} 词表不符")
        maximum = 0.0
        session = target.call("nncoss_llm_session_new", model, 0)
        try:
            expect(prefill(target, session, tokens[:1])[0] == OK, target, f"{name} prefill 失败")
            for pos, tok in enumerate(tokens):
                if pos > 0:
                    expect(target.call("nncoss_llm_decode", session, tok) == OK, target, f"{name} decode 失败")
                st, lg, _ = copy_logits(target, session, vocab)
                expect(st == OK, target, f"{name} copy_logits 失败")
                maximum = max(maximum, check_logits(f"{name} 增量[{pos}]", lg, expected[pos]))
        finally:
            target.call("nncoss_llm_session_free", session)

        session = target.call("nncoss_llm_session_new", model, 0)
        try:
            split = len(prompt) // 2
            for part in (prompt[:split], prompt[split:]):
                expect(prefill(target, session, part)[0] == OK, target, f"{name} 分段 prefill 失败")
            st, lg, _ = copy_logits(target, session, vocab)
            expect(st == OK, target, f"{name} prefill copy_logits 失败")
            maximum = max(maximum, check_logits(f"{name} prefill", lg, expected[len(prompt) - 1]))
            for step, tok in enumerate(greedy):
                st, sampled, _ = sample(target, session)
                expect(st == OK, target, f"{name} sample 失败")
                if sampled != tok:
                    raise GoldenMismatch(f"{target.name} {name} 贪心[{step}]={sampled} != {tok}")
                expect(target.call("nncoss_llm_decode", session, tok) == OK, target, f"{name} decode 失败")
                st, lg, _ = copy_logits(target, session, vocab)
                expect(st == OK, target, f"{name} copy_logits 失败")
                maximum = max(maximum, check_logits(f"{name} 贪心[{step}]", lg, expected[len(prompt) + step]))
            expect(target.call("nncoss_llm_session_position", session) == len(tokens), target, f"{name} 位置错")
        finally:
            target.call("nncoss_llm_session_free", session)
        return maximum
    finally:
        target.call("nncoss_llm_model_free", model)


def load_fixtures(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    cases = []
    for entry in manifest["cases"]:
        name = entry["name"]
        m = (directory / f"{name}.nncossllm").read_bytes()
        g = (directory / f"{name}.golden").read_bytes()
        if hashlib.sha256(m).hexdigest() != entry["model_sha256"] or hashlib.sha256(g).hexdigest() != entry["golden_sha256"]:
            raise ValueError(f"{name} 校验和与 manifest.json 不符")
        cases.append((name, m, decode_golden(g)))
    return manifest, cases


def cmd_golden(args):
    manifest, cases = load_fixtures(args.fixtures)
    summary = [f"{t.name}最大 logits 误差={max(run_case(t, n, m, g) for n, m, g in cases):.3g}"
               for t in (NativeTarget(args.native), WasmTarget(args.wasm))]
    gen = manifest["generator"]
    print(f"PyTorch 黄金对拍通过：{len(cases)} 个用例，{'，'.join(summary)}"
          f"（参考实现 torch {gen['torch']}、transformers {gen['transformers']}）")


# ---------------------------------------------------------------------------
# 3. 统一运行时 nncoss_runtime.wasm 对拍与运行（llm / asr / tts / vision）
# ---------------------------------------------------------------------------

def package_kind(path):
    with open(path, "rb") as f:
        head = f.read(16)
        if head[:8] != PKG_MAGIC:
            raise SystemExit(f"{path} 不是 nncoss 模型包")
        return json.loads(f.read(struct.unpack("<I", head[12:16])[0]))["kind"]


class WasmRuntime:
    def __init__(self, wasm):
        try:
            from wasmtime import Config, Engine, FuncType, Linker, Module, Store, ValType
        except ImportError as err:
            raise SystemExit("需要 Python wasmtime 包（pip install wasmtime==50.0.1）") from err
        cfg = Config()
        cfg.memory_reservation = 2**32
        cfg.memory_guard_size = 1 << 20
        cfg.signals_based_traps = False
        self.store = Store(Engine(cfg))
        module = Module.from_file(self.store.engine, str(wasm))
        linker = Linker(self.store.engine)
        self.files = {}
        read_ty = FuncType([ValType.i32(), ValType.i64(), ValType.i32(), ValType.i32()], [ValType.i32()])
        linker.define_func("nncoss_host", "read", read_ty, self._host_read, access_caller=True)
        self.exports = linker.instantiate(self.store, module).exports(self.store)
        self.memory = self.exports["memory"]

    def _host_read(self, caller, fid, offset, buf, length):
        stream = self.files.get(fid)
        if stream is None:
            return 1
        stream.seek(offset)
        data = stream.read(length)
        if len(data) != length:
            return 2
        caller["memory"].write(caller, data, buf & 0xFFFFFFFF)
        return 0

    def _ptr(self, name, *args):
        return self.exports[name](self.store, *args) & 0xFFFFFFFF

    def _put(self, data):
        if not data:
            return 0, 0
        p = self._ptr("nncoss_runtime_alloc", len(data))
        if p == 0:
            raise RuntimeError(f"WASM 申请 {len(data)} 字节失败")
        self.memory.write(self.store, data, p)
        return p, len(data)

    def _free(self, ptr, length):
        if ptr:
            self.exports["nncoss_runtime_free"](self.store, ptr, length)

    def _read(self, ptr, length):
        return bytes(self.memory.read(self.store, ptr, ptr + length)) if length else b""

    def _error(self):
        p, out = self._ptr("nncoss_runtime_last_error"), bytearray()
        while (b := self._read(p + len(out), 1)) != b"\0":
            out += b
        return out.decode("utf-8")

    def open(self, path, options=None):
        fid = max(self.files.keys(), default=0) + 1
        handle = open(path, "rb")
        self.files[fid] = handle
        n, o = self._put(str(path).encode()), self._put(json.dumps(options or {}).encode())
        model = self._ptr("nncoss_runtime_open_host", fid, Path(path).stat().st_size, *n, *o)
        self._free(*n)
        self._free(*o)
        if model == 0:
            self.files.pop(fid, None)
            handle.close()
            raise RuntimeError(f"WASM 加载 {path} 失败：{self._error()}")
        if not hasattr(self, "model_files"):
            self.model_files = {}
        self.model_files[model] = fid
        info = self._read(self._ptr("nncoss_runtime_model_info", model),
                          self.exports["nncoss_runtime_model_info_length"](self.store, model))
        return model, json.loads(info)

    def run(self, model, request, data=b""):
        r, d = self._put(json.dumps(request).encode()), self._put(data)
        res = self._ptr("nncoss_runtime_run", model, *r, *d)
        self._free(*r)
        self._free(*d)
        if res == 0:
            raise RuntimeError(f"WASM 运行失败：{self._error()}")
        out = json.loads(self._read(self._ptr("nncoss_runtime_result_json", res),
                                    self.exports["nncoss_runtime_result_json_length"](self.store, res)))
        payload = self._read(self._ptr("nncoss_runtime_result_bytes", res),
                             self.exports["nncoss_runtime_result_bytes_length"](self.store, res))
        self.exports["nncoss_runtime_result_free"](self.store, res)
        return out, payload

    def close(self, model):
        self.exports["nncoss_runtime_close"](self.store, model)
        fid = getattr(self, "model_files", {}).pop(model, None)
        if fid is not None:
            handle = self.files.pop(fid, None)
            if handle is not None:
                handle.close()

    def memory_mib(self):
        return self.memory.data_len(self.store) / (1 << 20)


def run_native_cli(nncoss, model, request, data_path, label, device="cpu"):
    out = WORK / f"{label}.{device}.bin"
    cmd = [str(nncoss), "run", "--model", str(model), "--out", str(out), "--device", device, "--timing"]
    if data_path:
        cmd += ["--input", str(data_path)]
    cmd.append(json.dumps(request))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"原生运行失败：{' '.join(cmd)}\n{res.stderr}")
    found, ran = None, None
    for line in res.stderr.splitlines():
        if m := LOAD_LINE.match(line):
            found = m.groups()
        elif m := RUN_LINE.match(line):
            ran = float(m.group(1))
    timing = f"{found[0]} 加载 {float(found[1]):.1f} s、运行 {ran:.1f} s" if found and ran is not None else ""
    return json.loads(res.stdout), out.read_bytes(), timing


def compare_outputs(kind, nat, oth, nat_b, oth_b, label="WASM"):
    if kind == "llm":
        same = nat["tokens"] == oth["tokens"]
        return same, f"token {'相同' if same else '不同'}：{nat['text']!r}" + ("" if same else f" / {label} {oth['text']!r}")
    if kind == "asr":
        same = (nat["text"], nat["language"]) == (oth["text"], oth["language"])
        return same, f"文本{'相同' if same else '不同'}：{nat['language']} {nat['text']}"
    if kind == "tts":
        a = struct.unpack(f"<{len(nat_b) // 4}f", nat_b)
        b = struct.unpack(f"<{len(oth_b) // 4}f", oth_b)
        diff = max((abs(x - y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else math.inf
        ok = nat.get("codes") == oth.get("codes") and diff <= WAVE_TOLERANCE
        return ok, f"{nat['frames']} 帧，波形最大差 {diff:.2e}"
    if kind == "vision":
        a, b = nat.get("objects", []), oth.get("objects", [])
        same = len(a) == len(b) and all(
            x["id"] == y["id"]
            and abs(x["det_score"] - y["det_score"]) < 1e-5
            and abs(x["bad_prob"] - y["bad_prob"]) < 1e-5
            and x["quality"] == y["quality"]
            and all(abs(x["bbox"][k] - y["bbox"][k]) < 1e-4 for k in ("x1", "y1", "x2", "y2"))
            for x, y in zip(a, b)
        )
        return same, f"检测 {len(a)} 颗，检测框、锁存与概率{'一致' if same else '不一致'}"
    same = nat == oth and nat_b == oth_b
    return same, "结果相同" if same else "结果不同"


def build_tiny_packages(nncoss):
    d = WORK / "tiny-qwen3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
        "rope_theta": 10000, "vocab_size": 32, "max_position_embeddings": 128, "tie_word_embeddings": False,
    }))
    words = [f"w{i}" for i in range(30)] + ["[UNK]", "<|endoftext|>"]
    (d / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {w: i for i, w in enumerate(words)}, "unk_token": "[UNK]"},
    }))
    shapes = [("model.embed_tokens.weight", [32, 64]), ("model.norm.weight", [64]), ("lm_head.weight", [32, 64])]
    for l in range(2):
        for n, s in [("input_layernorm.weight", [64]), ("post_attention_layernorm.weight", [64]),
                     ("self_attn.q_proj.weight", [64, 64]), ("self_attn.k_proj.weight", [32, 64]),
                     ("self_attn.v_proj.weight", [32, 64]), ("self_attn.o_proj.weight", [64, 64]),
                     ("self_attn.q_norm.weight", [16]), ("self_attn.k_norm.weight", [16]),
                     ("mlp.gate_proj.weight", [128, 64]), ("mlp.up_proj.weight", [128, 64]),
                     ("mlp.down_proj.weight", [64, 128])]:
            shapes.append((f"model.layers.{l}.{n}", s))
    header, data, seed = {}, bytearray(), 1
    for name, shape in shapes:
        start = len(data)
        for _ in range(math.prod(shape)):
            seed = (seed * 1664525 + 1013904223) % 2**32
            v = (seed >> 8) / 2**24 - 0.5
            data += struct.pack("<f", 1.0 + v * 0.1 if name.endswith("norm.weight") else v * 0.5)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(data)]}
    hbytes = json.dumps(header).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(data))
    pkgs = []
    for prec in ("f32", "int8", "q4"):
        out = WORK / f"tiny-qwen3-{prec}.nncoss"
        subprocess.run([str(nncoss), "pack", str(d), "--out", str(out), "--precision", prec, "--force"],
                       check=True, capture_output=True)
        pkgs.append(out)
    return pkgs


def cmd_models(args):
    WORK.mkdir(parents=True, exist_ok=True)
    for p in (args.wasm, args.nncoss):
        if not p.is_file():
            raise SystemExit(f"找不到 {p}，请先构建（见 docs/runtime.md）")
    rt = WasmRuntime(args.wasm)
    cases = []
    if args.tiny:
        for pkg in build_tiny_packages(args.nncoss):
            subprocess.run([str(args.nncoss), "verify", "inspect", str(pkg)], check=True, capture_output=True)
            subprocess.run([str(args.nncoss), "verify", "chunked", "--chunk-bytes", "512", str(pkg)], check=True, capture_output=True)
            cases.append((pkg, {"prompt": "w1 w2 w3 w4", "max_tokens": 24, "stop": False}, None))
        tiny_vision = WORK / "tiny-vision.nncoss"
        subprocess.run(
            [str(args.nncoss), "vision", "train", "--input-size", "64", "--steps", "1", "--batch", "2", "--out", str(tiny_vision)],
            check=True,
            capture_output=True,
        )
        subprocess.run([str(args.nncoss), "verify", "inspect", str(tiny_vision)], check=True, capture_output=True)
        cases.append((tiny_vision, {"raw_width": 64, "raw_height": 64, "mm_per_px": 0.5, "score_threshold": 0.05}, None))
    models = args.model or ([] if args.tiny else [ROOT / p for p in FOUND_MODELS if (ROOT / p).is_file()])
    models.sort(key=lambda m: package_kind(m) == "asr")
    cases += [(m, DEFAULT_REQUESTS.get(package_kind(m), {}), None) for m in models]
    if not cases:
        raise SystemExit("没有可以对拍的模型包：请使用 --tiny 或 --model <路径>")
    failed = 0
    skipped = 0
    for model, req, data_path in cases:
        kind = package_kind(model)
        if kind == "asr":
            data_path = WORK / "tts.wav"
            if not data_path.is_file():
                print(f"跳过 asr {model.name}（缺少测试音频 {data_path}，请先运行 TTS 对拍生成）")
                skipped += 1
                continue
        elif kind == "vision" and data_path is None:
            vw, vh = int(req.get("raw_width", 256)), int(req.get("raw_height", 256))
            data_path = WORK / f"vision_{vw}x{vh}.rgb"
            buf = bytearray([232, 228, 220] * (vw * vh))
            cx, cy = vw / 2.0, vh / 2.0
            rx, ry = max(vw * 0.12, 4.0), max(vh * 0.10, 4.0)
            for y in range(vh):
                for x in range(vw):
                    if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0:
                        off = (y * vw + x) * 3
                        buf[off:off + 3] = b"\x70\x38\x1e"
            data_path.write_bytes(buf)
        nat_o, nat_b, nat_t = run_native_cli(args.nncoss, model, req, data_path, f"{kind}-{model.stem}")
        t0 = time.perf_counter()
        handle, info = rt.open(model)
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        wasm_o, wasm_b = rt.run(handle, req, data_path.read_bytes() if data_path else b"")
        t_run = time.perf_counter() - t1
        rt.close(handle)
        if kind == "tts":
            samples = struct.unpack(f"<{len(nat_b) // 4}f", nat_b)
            pcm = b"".join(struct.pack("<h", max(-32768, min(32767, round(v * 32767)))) for v in samples)
            sr = nat_o["sample_rate"]
            (WORK / "tts.wav").write_bytes(
                b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
                + b"data" + struct.pack("<I", len(pcm)) + pcm
            )
        ok, msg = compare_outputs(kind, nat_o, wasm_o, nat_b, wasm_b)
        print(f"{'通过' if ok else '失败'} {kind} {model.name}（WASM）：{msg}")
        print(f"    原生 {nat_t}；WASM（{info.get('device')}）加载 {t_load:.1f} s、运行 {t_run:.1f} s，线性内存 {rt.memory_mib():.0f} MiB")
        failed += not ok
        if args.gpu:
            gpu_o, gpu_b, gpu_t = run_native_cli(args.nncoss, model, req, data_path, f"{kind}-{model.stem}", "gpu")
            ok_g, msg_g = compare_outputs(kind, nat_o, gpu_o, nat_b, gpu_b, "GPU")
            print(f"{'通过' if ok_g else '失败'} {kind} {model.name}（GPU）：{msg_g}")
            print(f"    原生 {gpu_t}")
            failed += not ok_g
    checked = len(cases) - skipped
    if checked == 0:
        raise SystemExit("没有实际完成对拍的模型包（全部被跳过）")
    if failed:
        raise SystemExit(f"{failed} 次对拍与原生 CPU 不一致")
    suffix = f"（跳过 {skipped} 个）" if skipped else ""
    print(f"全部 {checked} 个模型的 WASM{' 与 GPU' if args.gpu else ''} 结果与原生 CPU 一致{suffix}")


# ---------------------------------------------------------------------------
# 4. WASM 基准与单次运行
# ---------------------------------------------------------------------------

def cmd_bench(args):
    presets = {"tiny": (512, 32, 32), "small": (4096, 64, 64)}
    vocab, plen, dlen = presets[args.preset]
    (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="nncoss-bench-") as tmp:
        path = Path(tmp) / f"{args.preset}.nncossllm"
        subprocess.run(["cargo", "run", "-q", "-p", "nncoss-llm", "--release", "--example", "bench", "--",
                        "--preset", args.preset, "--write-model", str(path)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        data = path.read_bytes()
    target = WasmTarget(args.wasm)
    buf = target.call("nncoss_llm_alloc", len(data))
    target.write(buf, data)
    loads, model = [], 0
    for it in range(args.iterations + 1):
        if model:
            target.call("nncoss_llm_model_free", model)
        t0 = time.perf_counter()
        model = target.call("nncoss_llm_model_load", buf, len(data))
        if it > 0:
            loads.append((time.perf_counter() - t0) * 1e3)
    target.call("nncoss_llm_dealloc", buf, len(data))
    scratch = target.call("nncoss_llm_alloc", plen * 4)
    pms, dms, gen = [], [], None
    tokens = [(i * 31 + 7) % vocab for i in range(plen)]
    for it in range(args.iterations + 1):
        s = target.call("nncoss_llm_session_new", model, plen + dlen)
        target.write(scratch, struct.pack(f"<{plen}I", *tokens))
        t0 = time.perf_counter()
        expect(target.call("nncoss_llm_prefill", s, scratch, plen) == OK, target, "prefill")
        pt = (time.perf_counter() - t0) * 1e3
        t1, out = time.perf_counter(), []
        for _ in range(dlen):
            expect(target.call("nncoss_llm_sample", s, scratch) == OK, target, "sample")
            tok = struct.unpack("<I", target.read(scratch, 4))[0]
            expect(target.call("nncoss_llm_decode", s, tok) == OK, target, "decode")
            out.append(tok)
        dt = (time.perf_counter() - t1) * 1e3
        target.call("nncoss_llm_session_free", s)
        gen = out
        if it > 0:
            pms.append(pt)
            dms.append(dt)
    target.call("nncoss_llm_dealloc", scratch, plen * 4)
    target.call("nncoss_llm_model_free", model)
    csum = 0
    for t in gen:
        csum = (csum * 31 + t) % (1 << 64)
    p_med, d_med = statistics.median(pms), statistics.median(dms)
    print(f"target: wasm32-unknown-unknown | preset={args.preset} load_ms={statistics.median(loads):.2f} "
          f"prefill_ms={p_med:.2f} ({plen / p_med * 1e3:.1f} tok/s) "
          f"decode_ms={d_med / dlen:.3f}/tok ({dlen / d_med * 1e3:.1f} tok/s) greedy_checksum={csum}")


def cmd_run(args):
    rt = WasmRuntime(args.wasm)
    handle, _ = rt.open(args.model)
    req = json.loads(args.request) if args.request else {"prompt": args.prompt, "max_tokens": args.max_tokens}
    data = args.input.read_bytes() if args.input else b""
    out, payload = rt.run(handle, req, data)
    rt.close(handle)
    if args.out and payload:
        args.out.write_bytes(payload)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_abi = sub.add_parser("abi", help="原生与 WASM LLM ABI 对拍")
    p_abi.add_argument("--native", type=Path, default=ROOT / "target/release" / native_library_name())
    p_abi.add_argument("--wasm", type=Path, default=DEFAULT_LLM_WASM)
    p_abi.add_argument("--model", type=Path, default=TINY_FIXTURE)
    p_abi.set_defaults(func=cmd_abi)

    p_gold = sub.add_parser("golden", help="6 组 PyTorch 黄金夹具对拍")
    p_gold.add_argument("--native", type=Path, default=ROOT / "target/release" / native_library_name())
    p_gold.add_argument("--wasm", type=Path, default=DEFAULT_LLM_WASM)
    p_gold.add_argument("--fixtures", type=Path, default=GOLDEN_DIR)
    p_gold.set_defaults(func=cmd_golden)

    p_mod = sub.add_parser("models", help="统一运行时 nncoss_runtime.wasm 与原生 CPU/GPU 对拍")
    p_mod.add_argument("--wasm", type=Path, default=DEFAULT_RUNTIME_WASM)
    p_mod.add_argument("--nncoss", type=Path, default=DEFAULT_NNCOSS)
    p_mod.add_argument("--tiny", action="store_true")
    p_mod.add_argument("--gpu", action="store_true")
    p_mod.add_argument("--model", type=Path, action="append", default=[])
    p_mod.set_defaults(func=cmd_models)

    p_bench = sub.add_parser("bench", help="WASM LLM 基准测试")
    p_bench.add_argument("--preset", choices=("tiny", "small"), default="tiny")
    p_bench.add_argument("--iterations", type=int, default=5)
    p_bench.add_argument("--wasm", type=Path, default=DEFAULT_LLM_WASM)
    p_bench.set_defaults(func=cmd_bench)

    p_run = sub.add_parser("run", help="在 WASM 中运行单个 .nncoss 模型包")
    p_run.add_argument("--wasm", type=Path, default=DEFAULT_RUNTIME_WASM)
    p_run.add_argument("--model", type=Path, required=True)
    p_run.add_argument("--prompt", default="")
    p_run.add_argument("--max-tokens", type=int, default=64)
    p_run.add_argument("--request", help="原始 JSON 请求（优先于 --prompt）")
    p_run.add_argument("--input", type=Path)
    p_run.add_argument("--out", type=Path)
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
