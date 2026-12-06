"""把 crates/nncoss-gpu-kernels 中的 Rust 内核编译成 Vulkan 的 SPIR-V，写到 crates/nncoss-gpu/kernels/。

流程：rustc（wasm32，-O0，只做 #[inline(always)] 内联）→ nncoss-gpuc kernel → LLVM opt -O3
→ nncoss-gpuc shared → LLVM llc（SPIR-V 后端，关闭循环强度削减）→ nncoss-gpuc merges → spirv-val。
先改写再优化，优化器才知道屏障是 convergent 的；共享内存访问放到 opt 之后再改写，避免 opt 把类型化
下标改成字节偏移；llc 的循环强度削减同样会生成字节偏移；merges 修正后端排错位置的合并指令
（见 docs/gpu.md）。

需要带 SPIR-V 后端的 LLVM 23（opt、llc）与 SPIRV-Tools 的 spirv-val。用环境变量 NNCOSS_LLVM_BIN、
NNCOSS_SPIRV_TOOLS_BIN 指定所在目录，未设置时从 PATH 查找。中间文件写到 tmp/gpu-kernels/。

生成的 SPIR-V 入库，同时写出 kernels/manifest.json，记录内核源码、编译器改写代码与 SPIR-V 的 SHA-256。
`--check` 只核对这些哈希，不需要 LLVM：CI 用它发现改了内核却没有重新生成 SPIR-V 的提交。

用法：python3 tools/build_gpu_kernels.py [--check | 内核名…]
只给内核名时只编译这些内核（调试用），不更新清单。
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "crates/nncoss-gpu-kernels/src/lib.rs"
OUTPUT = ROOT / "crates/nncoss-gpu/kernels"
WORK = ROOT / "tmp/gpu-kernels"
TRIPLE = "spirv-unknown-vulkan1.3-compute"
# 内核名与每组线程数，与 nncoss-gpu 的调度一致。
KERNELS = [
    ("vector_add", 64), ("q8_matvec_f32", 64), ("probe_math", 64), ("probe_subgroup", 64),
    ("embed_bf16", 256), ("embed_f32", 256), ("embed_q8", 256), ("rms_norm", 256),
    ("matvec_norm", 256), ("matvec_norm32", 256), ("matvec_norm_swiglu", 256),
    ("matvec_norm_swiglu32", 256), ("matvec_quantize_add", 256), ("matvec_quantize_add32", 256),
    ("matvec_merge_add", 256), ("matvec_merge_add32", 256), ("matvec_loaded", 256),
    ("matvec_loaded32", 256), ("bf16_matvec", 64),
    ("qk_rope_cache", 128), ("attention", 128), ("norm_rows", 256), ("swiglu_rows", 64),
    ("finish_rows", 128), ("gemm64", 64), ("gemm64_add", 64), ("gemm32", 64), ("gemm32_add", 64),
    ("qk_rope_cache_f32", 128), ("attention_f32", 128), ("merge_rows", 128),
    ("dense_matvec", 256), ("dense_matvec_add", 256), ("dense_matvec_swiglu", 256),
    ("dense_gemm", 256), ("dense_gemm_add", 256), ("dense_gemm_swiglu", 256),
    ("matvec_norm_dot", 256), ("matvec_norm32_dot", 256), ("matvec_norm_swiglu_dot", 256),
    ("matvec_norm_swiglu32_dot", 256), ("matvec_quantize_add_dot", 256),
    ("matvec_quantize_add32_dot", 256), ("matvec_merge_add_dot", 256),
    ("matvec_merge_add32_dot", 256), ("matvec_loaded_dot", 256), ("matvec_loaded32_dot", 256),
    ("gemm64_dot", 64), ("gemm64_add_dot", 64), ("gemm32_dot", 64), ("gemm32_add_dot", 64),
    ("matvec_q4_norm", 256), ("matvec_q4_norm_swiglu", 256), ("matvec_q4_quantize_add", 256),
    ("matvec_q4_merge_add", 256), ("matvec_q4_loaded", 256), ("matvec_q4_norm_dot", 256),
    ("matvec_q4_norm_swiglu_dot", 256), ("matvec_q4_quantize_add_dot", 256),
    ("matvec_q4_merge_add_dot", 256), ("matvec_q4_loaded_dot", 256),
    ("quantize_rows_q4", 64), ("embed_q4", 256), ("gemm_q4", 64), ("gemm_q4_add", 64),
    ("gemm_q4_swiglu", 64), ("gemm_q4_dot", 64), ("gemm_q4_add_dot", 64),
    ("gemm_q4_swiglu_dot", 64),
    ("nn_gemm", 256), ("nn_gemm_conv1d", 256), ("nn_gemm_conv2d", 256), ("nn_layer_norm", 64),
    ("nn_rms_norm", 64), ("nn_relu", 256), ("nn_gelu", 256), ("nn_gelu_tanh", 256), ("nn_silu", 256),
    ("nn_gated_relu", 256), ("nn_gated_gelu", 256), ("nn_gated_gelu_tanh", 256), ("nn_gated_silu", 256),
    ("nn_add", 256), ("nn_add_scaled", 256), ("nn_snake", 256), ("nn_clamp", 256), ("nn_rope", 256),
    ("nn_attention", 64), ("nn_conv1d_single", 256), ("nn_depthwise1d", 256), ("nn_overlap_add", 256),
]
MANIFEST = OUTPUT / "manifest.json"
# 决定 SPIR-V 内容的源码。
SOURCES = sorted(ROOT.glob("crates/nncoss-gpu-kernels/src/*.rs")) + [ROOT / "crates/nncoss-gpuc/src/lib.rs"]


def tool(name, variable):
    directory = os.environ.get(variable)
    path = Path(directory) / name if directory else shutil.which(name)
    if not path or not Path(path).exists():
        sys.exit(f"找不到 {name}：请设置 {variable} 或把它加入 PATH")
    return str(path)


def run(*command):
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"{Path(str(command[0])).name} 失败：\n{result.stderr[-4000:]}")
    return result.stdout


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    """当前源码与 SPIR-V 的哈希，键为相对仓库根目录的路径。"""
    files = SOURCES + [OUTPUT / f"{kernel}.spv" for kernel, _ in KERNELS]
    return {str(path.relative_to(ROOT)): digest(path) for path in files if path.exists()}


def check():
    if not MANIFEST.exists():
        sys.exit(f"缺少 {MANIFEST.relative_to(ROOT)}：请运行 python3 tools/build_gpu_kernels.py")
    recorded = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {"kernels": [list(kernel) for kernel in KERNELS], "files": hashes()}
    stale = sorted(
        name for name in set(recorded["files"]) | set(expected["files"])
        if recorded["files"].get(name) != expected["files"].get(name)
    )
    if recorded["kernels"] != expected["kernels"]:
        stale.append("KERNELS 列表")
    if stale:
        sys.exit("SPIR-V 与源码不符，请用 LLVM 23 运行 python3 tools/build_gpu_kernels.py 重新生成：\n  "
                 + "\n  ".join(stale))
    print(f"GPU 内核清单一致：{len(KERNELS)} 个内核，{len(SOURCES)} 个源文件（{recorded['llvm']}）")


def main():
    if sys.argv[1:] == ["--check"]:
        return check()
    known = {kernel for kernel, _ in KERNELS}
    subset = sys.argv[1:]
    if any(name not in known for name in subset):
        sys.exit("用法：python3 tools/build_gpu_kernels.py [--check | 内核名…]")
    opt, llc = tool("opt", "NNCOSS_LLVM_BIN"), tool("llc", "NNCOSS_LLVM_BIN")
    validator = tool("spirv-val", "NNCOSS_SPIRV_TOOLS_BIN")
    version = run(llc, "--version")
    if "spirv " not in version:
        sys.exit("llc 没有 SPIR-V 后端（需要 LLVM 23 或更新的版本）")
    llvm = next((line.strip() for line in version.splitlines() if "LLVM version" in line), "LLVM")
    WORK.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run("cargo", "build", "--quiet", "--release", "-p", "nncoss-gpuc", "--manifest-path", ROOT / "Cargo.toml")
    gpuc = ROOT / "target/release/nncoss-gpuc"
    module = WORK / "kernels.ll"
    run("rustc", "--edition", "2024", "--crate-type=lib", "--crate-name", "nncoss_gpu_kernels",
        "--target", "wasm32-unknown-unknown", "-C", "opt-level=0", "-C", "panic=abort",
        "-C", "debug-assertions=off", "-C", "overflow-checks=off", "--emit=llvm-ir", "-o", module, SOURCE)
    for kernel, threads in KERNELS:
        if subset and kernel not in subset:
            continue
        lowered, optimized, final = (WORK / f"{kernel}.{stage}.ll" for stage in ("kernel", "opt", "shared"))
        spirv = OUTPUT / f"{kernel}.spv"
        run(gpuc, "kernel", module, kernel, threads, lowered)
        run(opt, "-O3", f"-mtriple={TRIPLE}", "-S", lowered, "-o", optimized)
        run(gpuc, "shared", optimized, final)
        raw = WORK / f"{kernel}.llc.spv"
        # 整数点积扩展只影响用到它的内核（名字以 _dot 结尾）。
        run(llc, "-O3", "-disable-lsr", "--spirv-ext=+SPV_KHR_integer_dot_product", f"-mtriple={TRIPLE}",
            "-filetype=obj", final, "-o", raw)
        run(gpuc, "merges", raw, spirv)
        try:
            run(validator, "--target-env", "vulkan1.2", spirv)
        except SystemExit:
            spirv.unlink()  # 不留下未通过校验的 SPIR-V
            raise
        print(f"{spirv.relative_to(ROOT)}：{spirv.stat().st_size} 字节，spirv-val 通过")
    if subset:
        print("只编译了部分内核，未更新清单")
        return
    manifest = {"llvm": llvm, "kernels": [list(kernel) for kernel in KERNELS], "files": hashes()}
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
