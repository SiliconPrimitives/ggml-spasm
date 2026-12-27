#!/usr/bin/env python3
"""Parallel kernel assembler verification for standalone .spasm files and manifest.json variants.

Kernels including `arch/ops.inc` are automatically verified against both `gfx1150` (RDNA 3.5)
and `gfx1201` (RDNA 4) via target overlay resolution.
"""

import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys


def verify_c_references(kernels_dir: str, all_spasm: list[str], jobs: list) -> list[tuple[str, str]]:
    """Cross-check every SPASM_K*(...) kernel reference in C sources against kernels/."""
    # Map stem -> list of relative paths
    by_stem: dict[str, list[str]] = {}
    for rel in all_spasm:
        stem = os.path.splitext(os.path.basename(rel))[0]
        by_stem.setdefault(stem, []).append(rel)

    c_files = sorted(glob.glob("src/*.c"))
    if not c_files:
        return []

    pat = re.compile(
        r'\bSPASM_K(?:|D|MM|MMD|35|35D|R4|R4D)\s*\(\s*[^,]+,\s*"([^"]+)"(?:\s*,\s*"([^"]*)")?\s*\)'
    )
    seen_refs: set[tuple[str, str | None]] = set()
    errs: list[tuple[str, str]] = []
    covered_stems_defs = set()
    for rel, defs, _ in jobs:
        covered_stems_defs.add((os.path.splitext(os.path.basename(rel))[0], defs))

    for cf in c_files:
        with open(cf, "r", encoding="utf-8") as f:
            txt = f.read()
        for m in pat.finditer(txt):
            name = m.group(1)
            defs = m.group(2) if m.group(2) else None
            key = (name, defs)
            if key in seen_refs:
                continue
            seen_refs.add(key)
            if name not in by_stem:
                errs.append((f"C-ref {name}", f"Referenced in {cf} but no matching .spasm found in {kernels_dir}/"))
            elif key not in covered_stems_defs:
                # Auto-add to jobs if parameterized kernel has a new defines combo not in manifest.json
                errs.append((f"C-ref {name} ({defs})", f"Referenced in {cf} but missing from {kernels_dir}/manifest.json"))
    return errs


def main() -> int:
    spasm_cli = sys.argv[1] if len(sys.argv) > 1 else "../spasm/target/release/spasm"
    kernels_dir = sys.argv[2] if len(sys.argv) > 2 else "kernels"
    manifest_path = os.path.join(kernels_dir, "manifest.json")

    manifest = []
    manifest_kernels = set()
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for entry in manifest:
            manifest_kernels.add(os.path.normpath(entry["kernel"]))

    all_spasm = sorted(
        os.path.relpath(p, kernels_dir).replace("\\", "/")
        for p in glob.glob(os.path.join(kernels_dir, "**", "*.spasm"), recursive=True)
    )
    all_spcl = sorted(
        rel
        for p in glob.glob(os.path.join(kernels_dir, "**", "*.spcl"), recursive=True)
        for rel in [os.path.relpath(p, kernels_dir).replace("\\", "/")]
        if not rel.startswith("common/inc/") and "/inc/" not in rel
    )
    all_kernels = sorted(all_spasm + all_spcl)

    dual_arch_cache = {}

    def is_dual_arch(rel: str) -> bool:
        if rel not in dual_arch_cache:
            with open(os.path.join(kernels_dir, rel), "r", encoding="utf-8") as f:
                txt = f.read()
            dual_arch_cache[rel] = 'arch/ops.inc' in txt
        return dual_arch_cache[rel]

    jobs = []
    for rel in all_spasm:
        if os.path.normpath(rel) not in manifest_kernels:
            if is_dual_arch(rel):
                jobs.append((rel, None, "gfx1150"))
                jobs.append((rel, None, "gfx1201"))
            else:
                jobs.append((rel, None, None))
    for rel in all_spcl:
        if os.path.normpath(rel) not in manifest_kernels:
            for arch in ("gfx1150", "gfx1201", "x86_64_avx512", "x86_64_avx2"):
                jobs.append((rel, None, arch))
    for entry in manifest:
        rel = entry["kernel"]
        defs = entry.get("defines") or None
        if rel.endswith(".spcl"):
            for arch in ("gfx1150", "gfx1201", "x86_64_avx512", "x86_64_avx2"):
                jobs.append((rel, defs, arch))
        elif is_dual_arch(rel):
            jobs.append((rel, defs, "gfx1150"))
            jobs.append((rel, defs, "gfx1201"))
        else:
            jobs.append((rel, defs, None))

    def run_one(job):
        rel, defs, arch = job
        full = os.path.join(kernels_dir, rel)
        cmd = [spasm_cli, "check", full, "-I", kernels_dir]
        if arch:
            cmd += ["--arch", arch]
        if defs:
            cmd += ["-D", defs]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            parts = [rel]
            if arch:
                parts.append(f"--arch {arch}")
            if defs:
                parts.append(f"-D {defs}")
            return (" ".join(parts), res.stderr.strip() or res.stdout.strip())
        if arch == "gfx1150" and not rel.endswith(".spcl"):
            pp_cmd = [spasm_cli, "preprocess", full, "--arch", "gfx1150", "-I", kernels_dir]
            if defs:
                pp_cmd += ["-D", defs]
            pp = subprocess.run(pp_cmd, capture_output=True, text=True)
            if pp.returncode == 0:
                for ln, line in enumerate(pp.stdout.splitlines(), 1):
                    code = line.split(";")[0]
                    if re.search(r"\bttmp\d+\b", code):
                        return (f"{rel} --arch gfx1150", f"stray GFX12 register in gfx1150 dual-arch kernel at preprocessed L{ln}: {code.strip()}")
        return (None, None)

    failures = verify_c_references(kernels_dir, all_kernels, jobs)
    # Enforce that every shared kernel directly in amd/rdna/*.spasm is dual-arch
    for rel in all_spasm:
        if rel.startswith("amd/rdna/") and rel.count("/") == 2 and not is_dual_arch(rel):
            failures.append((rel, "Shared kernel in amd/rdna/ must include arch/ops.inc (native dual-arch)"))
    workers = min(32, (os.cpu_count() or 4) * 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for label, err in ex.map(run_one, jobs):
            if err is not None:
                failures.append((label, err))

    if failures:
        for label, err in failures[:20]:
            print(f"FAIL {label}:\n{err}", file=sys.stderr)
        print(f"{len(failures)}/{len(jobs)} kernel checks failed.", file=sys.stderr)
        return 1

    n_spcl = sum(1 for rel, _, _ in jobs if rel.endswith(".spcl"))
    n_dual = sum(1 for rel, _, a in jobs if not rel.endswith(".spcl") and a is not None)
    print(
        f"All {len(jobs)} kernel checks passed cleanly "
        f"({n_dual // 2} dual-arch .spasm x 2 + {n_spcl // 4} portable .spcl x 4 + "
        f"{len(jobs) - n_dual - n_spcl} single-target)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
