"""Build standalone external nncoss plugins under plugins/ and stage installable bundles.

Each plugin under plugins/ is excluded from the root Cargo workspace so the main nncoss
binary loads them dynamically without recompilation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dylib_name(crate_lib: str) -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return f"{crate_lib}.dll"
    if sys_name == "darwin":
        return f"lib{crate_lib}.dylib"
    return f"lib{crate_lib}.so"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PLUGINS = [
    {
        "dir": "plugins/example-op-native",
        "crate_lib": "nncoss_example_op_native",
        "id": "nncoss.example-op-native",
        "name": "Example Native CustomOp",
        "version": "1.0.0",
        "kind": "native",
        "description": "外部原生 C ABI 自定义算子示例（y = scale * x + bias）",
        "capabilities": ["cpu", "custom_op"],
        "provides": {"tasks": [], "ops": ["plugin.scale_bias"]},
    },
    {
        "dir": "plugins/example-op-wasm",
        "crate_lib": "nncoss_example_op_wasm",
        "id": "nncoss.example-op-wasm",
        "name": "Example WASM CustomOp",
        "version": "1.0.0",
        "kind": "wasm",
        "description": "外部 WASM 沙箱自定义算子示例（wasm.affine_scale）",
        "capabilities": ["cpu", "custom_op"],
        "provides": {"tasks": [], "ops": ["wasm.affine_scale"]},
        "wasm_limits": {"max_memory_bytes": 4 * 1024 * 1024, "max_fuel": 5_000_000},
    },
    {
        "dir": "plugins/example-vision-passthrough",
        "crate_lib": "nncoss_vision_passthrough",
        "id": "nncoss.vision-passthrough",
        "name": "Vision Passthrough Benchmark Plugin",
        "version": "1.0.0",
        "kind": "native",
        "description": "零附加逻辑外部原生视觉任务插件，用于同提交同内核 A/B 零退化隔离验收",
        "capabilities": ["cpu", "gpu", "vision"],
        "provides": {"tasks": ["vision-plugin-bench"], "ops": []},
    },
    {
        "dir": "plugins/chestnut-quality",
        "crate_lib": "nncoss_chestnut_quality",
        "id": "nncoss.chestnut-quality",
        "name": "板栗质检业务插件",
        "version": "1.0.0",
        "kind": "native",
        "description": "将板栗商检分级、重量档位、缺陷处置与批次验收规则从通用视觉引擎中解耦为独立动态库插件",
        "capabilities": ["cpu", "gpu", "vision", "custom_op"],
        "provides": {"tasks": ["chestnut-quality"], "ops": ["chestnut.grade_score"]},
    },
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tmp" / "plugins-dist"), help="Staged plugin bundle output root")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of plugin IDs or dir basenames")
    ap.add_argument("--profile", choices=["release", "debug"], default="release")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("CARGO_PROFILE_RELEASE_LTO", "thin")
    env.setdefault("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "16")
    # Share one external target dir across standalone plugins (still separate from root workspace target/)
    target_dir = Path(env.setdefault("CARGO_TARGET_DIR", str(ROOT / "tmp" / "plugins-target")))

    built = []
    for spec in PLUGINS:
        short = Path(spec["dir"]).name
        if args.only and spec["id"] not in args.only and short not in args.only:
            continue
        pdir = ROOT / spec["dir"]
        manifest_toml = pdir / "Cargo.toml"
        cmd = ["cargo", "build", "--manifest-path", str(manifest_toml)]
        if args.profile == "release":
            cmd.append("--release")
        run_env = env.copy()
        if spec["kind"] == "wasm":
            cmd.extend(["--target", "wasm32-unknown-unknown"])
            run_env["CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS"] = "-C target-feature=-simd128"
            artifact = target_dir / "wasm32-unknown-unknown" / args.profile / f"{spec['crate_lib']}.wasm"
            entry_name = f"{spec['crate_lib']}.wasm"
        else:
            entry_name = dylib_name(spec["crate_lib"])
            artifact = target_dir / args.profile / entry_name

        print(f"[build_plugins] + {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(pdir), env=run_env, check=True)
        if not artifact.is_file():
            raise FileNotFoundError(f"Expected plugin artifact not found: {artifact}")

        bundle_dir = out_root / short
        bundle_dir.mkdir(parents=True, exist_ok=True)
        dst_bin = bundle_dir / entry_name
        shutil.copy2(artifact, dst_bin)
        sha = sha256_file(dst_bin)
        manifest = {
            "id": spec["id"],
            "name": spec["name"],
            "version": spec["version"],
            "abi_version": 1,
            "kind": spec["kind"],
            "entry": entry_name,
            "sha256": sha,
            "description": spec["description"],
            "capabilities": spec["capabilities"],
            "dependencies": {},
            "provides": spec["provides"],
        }
        if "wasm_limits" in spec:
            manifest["wasm_limits"] = spec["wasm_limits"]
        (bundle_dir / "nncoss-plugin.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[build_plugins] OK {spec['id']}@{spec['version']} -> {bundle_dir} (sha256={sha[:12]}...)", flush=True)
        built.append({"id": spec["id"], "bundle": str(bundle_dir), "entry": str(dst_bin), "sha256": sha})

    print(json.dumps({"built": built}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
