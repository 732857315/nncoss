"""Audit Rattle verified microkernels under verified/ and verify sync with nncoss-core::verified."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
VERIFIED_DIR = ROOT / "verified"
MIRROR_RS = ROOT / "crates" / "nncoss-core" / "src" / "verified.rs"

REQUIRED_KERNELS = ("nncoss-spec-latch", "nncoss-spec-pkg")
REQUIRED_FILES = ("MODULE.bazel", "BUILD.bazel", "specs/Lib.antt", "src/lib.rt")

RE_UNSAFE = re.compile(r"\bunsafe\b")
RE_EXTERN = re.compile(r'\bextern\s+"')
RE_PUB_FN = re.compile(r"^\s*pub\s+(?:const\s+)?fn\s+([a-zA-Z0-9_]+)\s*\(", re.MULTILINE)
RE_CONTRACT = re.compile(r"\b(?:requires|ensures)\s*\{")


def strip_comments(src: str) -> str:
    out = []
    for line in src.splitlines():
        idx = line.find("//")
        out.append(line[:idx] if idx >= 0 else line)
    return "\n".join(out)


def main() -> int:
    errors = []
    if not VERIFIED_DIR.is_dir():
        print("verified/ directory is missing", file=sys.stderr)
        return 1
    if not MIRROR_RS.is_file():
        print(f"Missing Rust mirror: {MIRROR_RS.relative_to(ROOT)}", file=sys.stderr)
        return 1

    mirror_src = MIRROR_RS.read_text(encoding="utf-8")
    mirror_code = strip_comments(mirror_src)
    if RE_UNSAFE.search(mirror_code):
        errors.append(f"{MIRROR_RS.relative_to(ROOT)}: contains unsafe code (must be 100% safe)")
    if "#[cfg(kani)]" not in mirror_src:
        errors.append(f"{MIRROR_RS.relative_to(ROOT)}: missing #[cfg(kani)] proof module")
    mirror_fns = set(RE_PUB_FN.findall(mirror_code))

    kernel_dirs = sorted(p for p in VERIFIED_DIR.iterdir() if p.is_dir())
    found_names = {p.name for p in kernel_dirs}
    for req in REQUIRED_KERNELS:
        if req not in found_names:
            errors.append(f"verified/{req}: required verified microkernel is missing")

    total_contracts = 0
    total_fns = 0
    for kdir in kernel_dirs:
        rel_dir = kdir.relative_to(ROOT)
        for rf in REQUIRED_FILES:
            if not (kdir / rf).is_file():
                errors.append(f"{rel_dir}/{rf}: required Rattle/Bazel file is missing")
        rt_path = kdir / "src" / "lib.rt"
        if not rt_path.is_file():
            continue
        rt_src = rt_path.read_text(encoding="utf-8")
        rt_code = strip_comments(rt_src)
        for attr in ("#![no_std]", "#![total]", "#![never_panics]"):
            if attr not in rt_src:
                errors.append(f"{rel_dir}/src/lib.rt: missing required Rattle attribute {attr}")
        if RE_UNSAFE.search(rt_code):
            errors.append(f"{rel_dir}/src/lib.rt: contains unsafe (violates verified kernel boundary)")
        if RE_EXTERN.search(rt_code):
            errors.append(f"{rel_dir}/src/lib.rt: contains extern FFI (breaks IsCompiledFrom theorem)")
        contracts = RE_CONTRACT.findall(rt_code)
        if not contracts:
            errors.append(f"{rel_dir}/src/lib.rt: must declare at least one requires/ensures contract")
        total_contracts += len(contracts)

        rt_fns = RE_PUB_FN.findall(rt_code)
        total_fns += len(rt_fns)
        for fn_name in rt_fns:
            if fn_name not in mirror_fns:
                errors.append(
                    f"{rel_dir}/src/lib.rt: pub fn `{fn_name}` missing in crates/nncoss-core/src/verified.rs"
                )

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Verified microkernels acceptance passed: {len(kernel_dirs)} Rattle kernels, "
        f"{total_fns} synced functions, {total_contracts} formal contracts (0 unsafe, 0 extern FFI)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
