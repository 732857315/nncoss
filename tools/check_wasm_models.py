"""用 wasmtime 运行 nncoss-runtime 的 WASM 模块，与原生的 `nncoss run` 对拍：同一个模型包、同一个请求。

WASM 模块没有文件系统：本脚本实现模块导入的 `nncoss_host.read`，按位置把模型包的字节写进模块内存。
模块只在需要时读（解码器分块读入，嵌入行按需读取），不必把整个包放进内存。两边运行的是同一份 Rust
代码（nncoss_nn::task::Task 的各个实现），差别只在目标：原生用 AVX2 等指令与多线程，WASM 为单线程
的 SIMD128 代码（与标量参考逐位一致）。给出 --gpu 时，原生再以 `--device gpu` 运行一次，与原生 CPU 的结果比较。

按模型的种类对拍：
- llm：生成的 token 相同；
- asr：识别出的语言与文本相同；
- tts：每句生成的码相同，波形逐点接近（报告最大差与信噪比）。

用法：
  python3 tools/check_wasm_models.py [--wasm 路径] [--nncoss 路径] [--tiny] [--gpu] [--model 模型包 ...]
  --tiny：生成一个很小的 Qwen3 模型（随机权重），用 `nncoss pack` 装成模型包再对拍（CI 用，不需要下载）；
  --gpu：另外对拍原生 GPU 与原生 CPU（需要 Vulkan，macOS 上的环境变量见 docs/gpu.md）；
  --model：对拍给出的模型包（种类取自包的清单），默认的请求见 DEFAULT_REQUESTS；
  都不给时用 model/ 下找到的对话、语音合成与语音识别模型包（语音识别的输入是语音合成在原生上的输出）。
"""
import argparse
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tmp" / "check_wasm_models"
DEFAULT_WASM = ROOT / "target/wasm32-unknown-unknown/release/nncoss_runtime.wasm"
DEFAULT_NNCOSS = ROOT / "target/release/nncoss"
MAGIC = b"NNCSPKG\0"
# 默认的请求：语音合成用贪心（与采样无关），对话生成 24 个 token。
DEFAULT_REQUESTS = {
    "llm": {"prompt": "The capital of France is", "max_tokens": 24},
    "tts": {"text": "吻灵枢是跨平台的神经网络框架。", "greedy": True, "codes": True, "format": "f32"},
    "asr": {},
    "vision": {"raw_width": 256, "raw_height": 256, "mm_per_px": 0.5, "score_threshold": 0.35},
}
FOUND = [
    "model/Qwen3-0.6B/qwen3-0.6b-q4.nncoss",
    "model/Qwen3-TTS-12Hz-0.6B-CustomVoice-int8.nncoss",
    "model/Qwen3-ASR-0.6B-int8.nncoss",
]
# 波形允许的最大逐点差。各目标的运算顺序相同，在除法、开方与乘加都正确舍入的设备上逐位相同（最大差
# 为 0）；GPU 不满足时（`Gpu::bit_exact()` 为假）结果只能接近。
WAVE_TOLERANCE = 1e-3
# `nncoss run --timing` 在标准错误上的两行：加载 <路径>（<种类>，<设备>）：<秒> s，运行：<秒> s。
LOAD_LINE = re.compile(r"^加载 .*（\w+，(.*)）：([0-9.]+) s$")
RUN_LINE = re.compile(r"^运行：([0-9.]+) s$")


def package_kind(path):
    with open(path, "rb") as stream:
        head = stream.read(16)
        if head[:8] != MAGIC:
            raise SystemExit(f"{path} 不是 nncoss 模型包")
        length = struct.unpack("<I", head[12:16])[0]
        return json.loads(stream.read(length))["kind"]


class Runtime:
    """nncoss_runtime.wasm 的一个实例。"""

    def __init__(self, wasm):
        try:
            from wasmtime import Config, Engine, FuncType, Linker, Module, Store, ValType
        except ImportError as error:
            raise SystemExit("需要 Python 的 wasmtime 包（pip install wasmtime）") from error
        config = Config()
        config.memory_reservation = 2**32
        config.memory_guard_size = 1 << 20
        config.signals_based_traps = False
        self.store = Store(Engine(config))
        module = Module.from_file(self.store.engine, str(wasm))
        linker = Linker(self.store.engine)
        self.files = {}
        read_type = FuncType([ValType.i32(), ValType.i64(), ValType.i32(), ValType.i32()], [ValType.i32()])
        linker.define_func("nncoss_host", "read", read_type, self.host_read, access_caller=True)
        self.instance = linker.instantiate(self.store, module)
        self.exports = self.instance.exports(self.store)
        self.memory = self.exports["memory"]

    def host_read(self, caller, file, offset, buffer, length):
        stream = self.files.get(file)
        if stream is None:
            return 1
        stream.seek(offset)
        data = stream.read(length)
        if len(data) != length:
            return 2
        caller["memory"].write(caller, data, buffer & 0xFFFFFFFF)
        return 0

    def call(self, name, *arguments):
        return self.exports[name](self.store, *arguments)

    def pointer(self, name, *arguments):
        return self.call(name, *arguments) & 0xFFFFFFFF

    def put(self, data):
        if not data:
            return 0, 0
        pointer = self.pointer("nncoss_runtime_alloc", len(data))
        if pointer == 0:
            raise RuntimeError(f"WASM 申请 {len(data)} 字节失败")
        self.memory.write(self.store, data, pointer)
        return pointer, len(data)

    def free(self, pointer, length):
        if pointer:
            self.call("nncoss_runtime_free", pointer, length)

    def read(self, pointer, length):
        return bytes(self.memory.read(self.store, pointer, pointer + length)) if length else b""

    def error(self):
        pointer = self.pointer("nncoss_runtime_last_error")
        output = bytearray()
        while (byte := self.read(pointer + len(output), 1)) != b"\0":
            output += byte
        return output.decode("utf-8")

    def open(self, path, options=None):
        file = len(self.files) + 1
        self.files[file] = open(path, "rb")
        name = self.put(str(path).encode())
        options = self.put(json.dumps(options or {}).encode())
        model = self.pointer("nncoss_runtime_open_host", file, Path(path).stat().st_size, *name, *options)
        self.free(*name)
        self.free(*options)
        if model == 0:
            raise RuntimeError(f"WASM 加载 {path} 失败：{self.error()}")
        info = self.read(self.pointer("nncoss_runtime_model_info", model),
                         self.call("nncoss_runtime_model_info_length", model))
        return model, json.loads(info)

    def run(self, model, request, data=b""):
        request = self.put(json.dumps(request).encode())
        data = self.put(data)
        result = self.pointer("nncoss_runtime_run", model, *request, *data)
        self.free(*request)
        self.free(*data)
        if result == 0:
            raise RuntimeError(f"WASM 运行失败：{self.error()}")
        output = json.loads(self.read(self.pointer("nncoss_runtime_result_json", result),
                                      self.call("nncoss_runtime_result_json_length", result)))
        payload = self.read(self.pointer("nncoss_runtime_result_bytes", result),
                            self.call("nncoss_runtime_result_bytes_length", result))
        self.call("nncoss_runtime_result_free", result)
        return output, payload

    def close(self, model):
        self.call("nncoss_runtime_close", model)

    def memory_bytes(self):
        return self.memory.data_len(self.store)


def native(nncoss, model, request, data_path, label, device="cpu"):
    """原生运行一次，返回 (结果的 JSON, 结果的字节, 用时的说明)。"""
    out = WORK / f"{label}.{device}.bin"
    command = [str(nncoss), "run", "--model", str(model), "--out", str(out), "--device", device, "--timing"]
    if data_path:
        command += ["--input", str(data_path)]
    command.append(json.dumps(request))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"原生运行失败：{' '.join(command)}\n{result.stderr}")
    found, ran, notes = None, None, []
    for line in result.stderr.splitlines():
        if match := LOAD_LINE.match(line):
            found = match.groups()
        elif match := RUN_LINE.match(line):
            ran = float(match.group(1))
        elif line.strip():
            notes.append(line.strip())
    if found is None or ran is None:
        raise SystemExit(f"没有读到 --timing 的输出：{' '.join(command)}\n{result.stderr}")
    timing = f"{found[0]} 加载 {float(found[1]):.1f} s、运行 {ran:.1f} s" + "".join(f"；{note}" for note in notes)
    return json.loads(result.stdout), out.read_bytes(), timing


def floats(data):
    return struct.unpack(f"<{len(data) // 4}f", data)


def compare(kind, native_output, wasm_output, native_bytes, wasm_bytes, other="WASM"):
    """原生 CPU 的结果与另一个目标（`other`）的比较，返回 (是否一致, 说明)。"""
    if kind == "llm":
        same = native_output["tokens"] == wasm_output["tokens"]
        return same, f"token {'相同' if same else '不同'}：{native_output['text']!r}" + (
            "" if same else f" / {other} {wasm_output['text']!r}")
    if kind == "asr":
        same = (native_output["text"], native_output["language"]) == (wasm_output["text"], wasm_output["language"])
        return same, f"文本{'相同' if same else '不同'}：{native_output['language']} {native_output['text']}" + (
            "" if same else f" / {other} {wasm_output['language']} {wasm_output['text']}")
    if kind == "tts":
        same_codes = native_output.get("codes") == wasm_output.get("codes")
        a, b = floats(native_bytes), floats(wasm_bytes)
        if len(a) != len(b):
            return False, f"码{'相同' if same_codes else '不同'}，采样数不同：{len(a)} / {len(b)}"
        difference = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        signal = sum(x * x for x in a)
        noise = sum((x - y) ** 2 for x, y in zip(a, b))
        snr = math.inf if noise == 0 else 10 * math.log10(signal / noise)
        ok = same_codes and difference <= WAVE_TOLERANCE
        return ok, (f"{native_output['frames']} 帧，码{'相同' if same_codes else '不同'}，波形最大差 {difference:.2e}，"
                    f"信噪比 {snr:.1f} dB")
    if kind == "vision":
        a, b = native_output.get("objects", []), wasm_output.get("objects", [])
        same = (
            len(a) == len(b)
            and all(
                x["id"] == y["id"]
                and abs(x["det_score"] - y["det_score"]) < 1e-5
                and abs(x["bad_prob"] - y["bad_prob"]) < 1e-5
                and x["quality"] == y["quality"]
                for x, y in zip(a, b)
            )
        )
        return same, f"检测 {len(a)} 颗，锁存与概率{'一致' if same else '不一致'}"
    same = native_output == wasm_output and native_bytes == wasm_bytes
    return same, "结果相同" if same else "结果不同"


def check(runtime, nncoss, model, request, data_path=None, gpu=False):
    """对拍一个模型，返回不一致的目标数。"""
    kind = package_kind(model)
    label = f"{kind}-{Path(model).stem}"
    native_output, native_bytes, native_timing = native(nncoss, model, request, data_path, label)
    started = time.perf_counter()
    handle, info = runtime.open(model)
    loaded = time.perf_counter() - started
    data = Path(data_path).read_bytes() if data_path else b""
    started = time.perf_counter()
    wasm_output, wasm_bytes = runtime.run(handle, request, data)
    ran = time.perf_counter() - started
    runtime.close(handle)
    if kind == "tts":
        # 语音识别的输入：原生合成的语音（写成 WAV）。
        write_wav(WORK / "tts.wav", floats(native_bytes), native_output["sample_rate"])
    ok, message = compare(kind, native_output, wasm_output, native_bytes, wasm_bytes)
    print(f"{'通过' if ok else '失败'} {kind} {Path(model).name}（WASM）：{message}")
    print(f"    原生 {native_timing}；WASM（{info.get('device')}）加载 {loaded:.1f} s、运行 {ran:.1f} s，"
          f"线性内存 {runtime.memory_bytes() / 2**20:.0f} MiB")
    failed = not ok
    if gpu:
        gpu_output, gpu_bytes, gpu_timing = native(nncoss, model, request, data_path, label, "gpu")
        ok, message = compare(kind, native_output, gpu_output, native_bytes, gpu_bytes, "GPU")
        print(f"{'通过' if ok else '失败'} {kind} {Path(model).name}（GPU）：{message}")
        print(f"    原生 {gpu_timing}")
        failed += not ok
    return failed


def write_wav(path, samples, rate):
    pcm = b"".join(struct.pack("<h", max(-32768, min(32767, round(value * 32767)))) for value in samples)
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    Path(path).write_bytes(header + pcm)


def tiny_model(nncoss):
    """很小的 Qwen3（随机权重）的 Hugging Face 目录，用 nncoss pack 装成 f32 与 INT8 两个模型包。"""
    directory = WORK / "tiny-qwen3"
    directory.mkdir(parents=True, exist_ok=True)
    config = {"model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
              "rope_theta": 10000, "vocab_size": 32, "max_position_embeddings": 128, "tie_word_embeddings": False}
    (directory / "config.json").write_text(json.dumps(config))
    words = [f"w{index}" for index in range(30)] + ["[UNK]", "<|endoftext|>"]
    tokenizer = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
                 "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
                 "model": {"type": "WordLevel", "vocab": {word: index for index, word in enumerate(words)},
                           "unk_token": "[UNK]"}}
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer))
    hidden, inner, vocab = 64, 128, 32
    shapes = [("model.embed_tokens.weight", [vocab, hidden]), ("model.norm.weight", [hidden]),
              ("lm_head.weight", [vocab, hidden])]
    for layer in range(2):
        for name, shape in [("input_layernorm.weight", [hidden]), ("post_attention_layernorm.weight", [hidden]),
                            ("self_attn.q_proj.weight", [64, hidden]), ("self_attn.k_proj.weight", [32, hidden]),
                            ("self_attn.v_proj.weight", [32, hidden]), ("self_attn.o_proj.weight", [hidden, 64]),
                            ("self_attn.q_norm.weight", [16]), ("self_attn.k_norm.weight", [16]),
                            ("mlp.gate_proj.weight", [inner, hidden]), ("mlp.up_proj.weight", [inner, hidden]),
                            ("mlp.down_proj.weight", [hidden, inner])]:
            shapes.append((f"model.layers.{layer}.{name}", shape))
    header, data, seed = {}, bytearray(), 1
    for name, shape in shapes:
        count = math.prod(shape)
        start = len(data)
        for _ in range(count):
            seed = (seed * 1664525 + 1013904223) % 2**32
            value = (seed >> 8) / 2**24 - 0.5
            data += struct.pack("<f", 1.0 + value * 0.1 if name.endswith("norm.weight") else value * 0.5)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(data)]}
    text = json.dumps(header).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))
    packages = []
    for precision in ("f32", "int8"):
        output = WORK / f"tiny-qwen3-{precision}.nncoss"
        subprocess.run([str(nncoss), "pack", str(directory), "--out", str(output), "--precision", precision,
                        "--force"], check=True, capture_output=True)
        packages.append(output)
    return packages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wasm", type=Path, default=DEFAULT_WASM)
    parser.add_argument("--nncoss", type=Path, default=DEFAULT_NNCOSS)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--model", type=Path, action="append", default=[])
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # 输出写进日志时也逐行出现
    WORK.mkdir(parents=True, exist_ok=True)
    for path in (args.wasm, args.nncoss):
        if not path.is_file():
            raise SystemExit(f"找不到 {path}，请先构建（见 docs/runtime.md）")
    runtime = Runtime(args.wasm)
    cases = []
    if args.tiny:
        for package in tiny_model(args.nncoss):
            cases.append((package, {"prompt": "w1 w2 w3 w4", "max_tokens": 24, "stop": False}, None))
    models = args.model or ([] if args.tiny else [ROOT / path for path in FOUND if (ROOT / path).is_file()])
    # 语音识别的输入是语音合成在原生上合成的语音，所以语音合成排在语音识别之前。
    models.sort(key=lambda model: package_kind(model) == "asr")
    cases += [(model, DEFAULT_REQUESTS.get(package_kind(model), {}), None) for model in models]
    if not cases:
        print("没有可以对拍的模型包：用 --tiny，或用 --model 给出模型包（下载方法见 docs/models.md）")
        return
    checked, failed = 0, 0
    for model, request, data in cases:
        if package_kind(model) == "asr":
            data = WORK / "tts.wav"
            if not data.is_file():
                print(f"跳过 {model.name}：没有输入的语音（先对拍语音合成模型，用它的输出）")
                continue
        elif package_kind(model) == "vision" and data is None:
            data = WORK / "vision_256x256.rgb"
            buf = bytearray([232, 228, 220] * (256 * 256))
            for y in range(256):
                for x in range(256):
                    if ((x - 128) / 28.0) ** 2 + ((y - 128) / 24.0) ** 2 <= 1.0:
                        off = (y * 256 + x) * 3
                        buf[off : off + 3] = b"\x70\x38\x1e"
            data.write_bytes(buf)
        checked += 1
        failed += check(runtime, args.nncoss, model, request, data, args.gpu)
    targets = "WASM 与 GPU" if args.gpu else "WASM"
    if failed:
        raise SystemExit(f"{failed} 次对拍的结果与原生 CPU 不一致（{targets}）")
    print(f"全部 {checked} 个模型的 {targets} 结果与原生 CPU 一致")


if __name__ == "__main__":
    sys.exit(main())
