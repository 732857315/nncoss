"""Replay the ncnn_llm CPU INT8 ID comparison on Windows x64.

Use a trusted MSVC x64 developer shell and the local Release build described in
docs/ncnn-int8-diagnosis.md. The probe links and runs third-party native code.
It does not invoke the external project's build scripts or retain timings.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "bench/results/windows-x86_64/20261229-ncnn-int8/evidence.json"
MODEL = "qwen3_0.6b_int8"
ASSETS = (
    "model.json", "vocab.txt", "merges.txt",
    "qwen3_decoder.ncnn.bin", "qwen3_decoder.ncnn.param",
    "qwen3_embed_token.ncnn.bin", "qwen3_embed_token.ncnn.param",
    "qwen3_proj_out.ncnn.param",
)
LIBS = (
    "ncnn_llm.lib", "ncnn_tokenizer.lib", "ncnn/src/ncnn.lib",
    "ncnn/glslang/SPIRV/SPIRV.lib", "ncnn/glslang/glslang/glslang.lib",
)
SYSTEM_LIBS = (
    "user32.lib", "gdi32.lib", "kernel32.lib", "winspool.lib", "shell32.lib",
    "ole32.lib", "oleaut32.lib", "uuid.lib", "comdlg32.lib", "advapi32.lib",
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fnv(ids):
    value = 0xCBF29CE484222325
    for token in ids:
        for byte in token.to_bytes(4, "little"):
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def instrument(src):
    # Print token IDs in place. Stop once the first generation pass completes.
    pairs = [
        ("model_path_ = model_path;", r'''
        if (use_vulkan) std::abort();
        if (std::getenv("PROBE_FP32")) use_bf16 = false;
        std::fprintf(stderr, "ISA %d %d %d %d %d\n",
            !!ncnn::cpu_support_x86_avx2(), !!ncnn::cpu_support_x86_avx_vnni(),
            !!ncnn::cpu_support_x86_avx_vnni_int8(), !!ncnn::cpu_support_x86_avx512(),
            (int)ncnn::get_cpu_level2_cache_size());'''),
        ('load_net(*embed_net, "embed", embed_param, embed_bin);', r'''
        std::fprintf(stderr,"OPTIONS %d %d %d\n", decoder_net->opt.num_threads,
            (int)decoder_net->opt.use_vulkan_compute,(int)decoder_net->opt.use_bf16_storage);'''),
        ("if (bos >= 0) token_ids.insert(token_ids.begin(), bos);", r'''
        std::fprintf(stderr,"INPUT");
        for (auto id: token_ids) std::fprintf(stderr," %d",id);
        std::fprintf(stderr,"\n");'''),
        ("generated_tokens.push_back(ctx->cur_token);",
         r' std::fprintf(stderr,"ID %d\n",ctx->cur_token);'),
        ("generated_tokens.push_back(next_id);",
         r' std::fprintf(stderr,"ID %d\n",next_id);'),
        ("const auto t_decode_end = std::chrono::steady_clock::now();",
         " std::exit(0);"),
    ]
    for needle, add in pairs:
        require(needle in src, f"Missing probe anchor {needle}")
        src = src.replace(needle, needle + add, 1)
    return '#include <cstdio>\n#include <cstdlib>\n#include "cpu.h"\n' + src


def patch_header(src):
    # The AVX object owns the scheduler. The AVX2 object owns the unpacker.
    # Linking the two objects independently provides the four ablations.
    guard = "#if __AVX512F__"
    lines = src.splitlines()
    require(lines[8282] == guard and "jj + 7 < max_jj" in lines[8283],
            "Expected the 8x8 unpack loop on line 8284")
    require(lines[11846] == "#if __AVX2__" and "jj + 7 < max_jj" in lines[11847],
            "Expected the 8x8 compute loop on line 11848")
    lines[8282] = "#if __AVX2__"
    end = lines.index("}", 13969)
    require(end == len(lines) - 1, "Expected get_optimal_tile_mnk_wq_int8 last")
    lines[end:end] = [
        "#if NCNN_RUNTIME_CPU && NCNN_AVX2 && __AVX__ && !__AVX2__ && (defined(_M_X64) || defined(__x86_64__))",
        "    if (ncnn::cpu_support_x86_avx2())",
        "        TILE_N = (TILE_N + 7) / 8 * 8;",
        "#endif",
    ]
    return "\n".join(lines) + "\n"


def build_objects(repo, out, env):
    """Use fixed switches. No commands, flags or output paths from build.ninja."""
    build = repo / "build"
    ncnn = repo / "ncnn"
    src = ncnn / "src"
    generated = build / "ncnn/src"
    gpt = repo / "src"
    common = ["/nologo", "/c", "/DNOMINMAX", "/D_CRT_SECURE_NO_WARNINGS",
              "/DWIN32", "/D_WINDOWS", "/GR", "/EHsc", "/O2", "/Ob2",
              "/DNDEBUG", "/MD", "/utf-8", "/openmp"]
    gpt_includes = [
        gpt, gpt / "utils", gpt / "kernel", gpt / "kernel/x86", src, src / "layer",
        src / "layer/x86", generated / "src", gpt / "utils/tokenizer", generated,
        build / "_deps/nlohmann_json-src/include",
    ]
    x86_includes = [
        src / "layer/x86", src, generated, src / "layer", ncnn, ncnn / "glslang",
        build / "include",
    ]
    avx = ["/D_CRT_SECURE_NO_DEPRECATE", "/D_SCL_SECURE_NO_WARNINGS",
           "/DNCNN_STATIC_DEFINE", "/fp:fast", "/D__SSE2__", "/D__SSSE3__", "/D__SSE4_1__"]
    avx2 = [*avx, "/arch:AVX2", "/D__FMA__", "/D__F16C__"]

    def compile_unit(stem, flags, dirs):
        obj = out / (stem + ".obj")
        cmd = ["cl.exe", *common, *flags, *("/I" + str(d) for d in dirs),
               "/Fo" + str(obj), str(out / (stem + ".cpp"))]
        subprocess.run(cmd, check=True, cwd=out, env=env)
        return obj

    return (
        compile_unit("trace", ["/std:c++20"], gpt_includes),
        compile_unit("gemm_x86_avx", [*avx, "/arch:AVX"], x86_includes),
        compile_unit("gemm_x86_avx2", avx2, x86_includes),
    )


def read_result(log, no_bf16, reference):
    flags = re.search(r"^ISA ([^\r\n]+)", log, re.M)
    prompt = re.search(r"^INPUT ([^\r\n]+)", log, re.M)
    require(flags and prompt and "--- qwen3_0.6b_int8 (int8) ---" in log, "Missing INT8 trace")
    isa = dict(zip(["avx2", "avx_vnni", "avx_vnni_int8", "avx512", "l2_bytes"],
                   map(int, flags.group(1).split()), strict=True))
    require(isa["avx2"] and not isa["avx512"], "Requires AVX2 without AVX512")
    require(re.findall(r"^OPTIONS ([^\r\n]+)", log, re.M) == [f"6 0 {int(not no_bf16)}"],
            "Wrong decoder settings")
    ids = [int(x) for x in prompt.group(1).split()]
    tokens = [int(x) for x in re.findall(r"^ID (\d+)", log, re.M)]
    require(fnv(ids) == reference["prompt_hash"] and len(ids) == 256, "Wrong prompt")
    require(len(tokens) == 64, "Expected the first generation pass of 64 tokens")
    result = {
        "prompt_hash": fnv(ids), "first_16": tokens[:16], "count": len(tokens),
        "tokens_hash": fnv(tokens),
        "matches_reference": (fnv(tokens) == reference["tokens_hash"]
                              and tokens[:16] == reference["first_tokens"]),
    }
    return isa, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="ncnn_llm checkout with build/")
    parser.add_argument("--out", type=Path, required=True, help="new directory under nncoss/tmp/")
    parser.add_argument("--trust-build", action="store_true", required=True,
                        help="trust the specified sources and native build products for execution")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Requires Windows x64 with the MSVC developer environment")
    repo = args.repo.resolve(strict=True)
    out = args.out.resolve()
    require((ROOT / "tmp") in out.parents and not out.is_relative_to(repo),
            "Output must be below nncoss/tmp/ and outside ncnn_llm")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf8"))
    versions = {}
    for project, root in [("ncnn_llm", repo), ("ncnn", repo / "ncnn")]:
        version = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"],
            text=True).strip()
        require(version == evidence["revisions"][project], f"Unexpected {project} revision")
        versions[project] = version

    build = repo / "build"
    x86 = repo / "ncnn/src/layer/x86"
    generated = build / "ncnn/src/layer/x86"
    header = x86 / "gemm_wq_int8.h"
    gpt = repo / "src/ncnn_llm_gpt.cpp"
    bench = build / "CMakeFiles/benchllm.dir/benchmark/benchllm.cpp.obj"
    libs = [build / name for name in LIBS]
    copies = [x86 / "gemm_x86_avx2.cpp", generated / "gemm_x86_avx.cpp",
              generated / "gemm_x86_avx.h"]
    inputs = [header, gpt, repo / "benchmark/benchllm.cpp", bench, *copies, *libs]
    hashes = {p.name: sha(p) for p in inputs}
    for src in [header, gpt, repo / "benchmark/benchllm.cpp"]:
        require(hashes[src.name] == evidence["sha256"][src.name], f"Unexpected source {src.name}")
    out.mkdir(parents=True, exist_ok=False)
    # benchllm searches two levels above its cwd. Keep all lookups in the scratch tree.
    run = out / "run/cpu"
    model = run / "assets" / MODEL
    model.mkdir(parents=True)
    for name in ASSETS:
        dest = model / name
        shutil.copyfile(repo / "assets" / MODEL / name, dest)
        hashes[name] = sha(dest)
        require(hashes[name] == evidence["sha256"][name], f"Unexpected asset {name}")
    (out / header.name).write_text(patch_header(header.read_text(encoding="utf8")), encoding="utf8")
    (out / "trace.cpp").write_text(instrument(gpt.read_text(encoding="utf-8-sig")), encoding="utf8")
    for source in copies:
        shutil.copyfile(source, out / source.name)

    env = dict(os.environ, TEMP=str(out), TMP=str(out))
    for key in ["PROBE_FP32", "CL", "_CL_", "LINK", "_LINK_"]:
        env.pop(key, None)
    trace, avx, avx2 = build_objects(repo, out, env)
    argv = ["1", "6", "0", "-1", "0", "256", "63"]
    require(argv == evidence["workload"]["benchllm_argv"], "Unexpected workload")
    report = {"revisions": versions, "sha256": hashes, "benchllm_argv": argv, "runs": {}}
    for name, changes in [("stock", []), ("aligned", [avx]), ("unpack", [avx2]),
                          ("both", [avx, avx2])]:
        exe = out / (name + ".exe")
        cmd = ["link.exe", "/nologo", "/machine:x64", "/INCREMENTAL:NO", "/subsystem:console",
               "/OUT:" + str(exe), bench, trace, *changes, *libs, *SYSTEM_LIBS]
        subprocess.run(cmd, cwd=out, env=env, check=True)
        for no_bf16 in ([False, True] if name in ("stock", "both") else [False]):
            opts = dict(env, PROBE_FP32="1") if no_bf16 else env
            proc = subprocess.run([exe, *argv], cwd=run, env=opts, text=True, encoding="utf8",
                                  errors="replace", capture_output=True, check=True, timeout=120)
            key = name + ("_no_bf16" if no_bf16 else "")
            cpu, sample = read_result(proc.stderr, no_bf16, evidence["nncoss"]["cpu"])
            require(cpu == report.setdefault("cpu", cpu), "CPU dispatch changed between trials")
            report["runs"][key] = sample
            print(key, sample["first_16"][0], sample["tokens_hash"], flush=True)
            (out / "evidence.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for name, sample in report["runs"].items():
        require(sample == evidence["runs"][name], f"{name} differs from the archived result")


if __name__ == "__main__":
    main()
