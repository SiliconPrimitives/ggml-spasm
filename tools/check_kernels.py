#!/usr/bin/env python3
"""Parallel kernel assembler verification for standalone .spasm files and manifest.json variants.

Kernels including `arch/ops.inc` are automatically verified against both `gfx1150` (RDNA 3.5)
and `gfx1201` (RDNA 4) via target overlay resolution.
"""

import concurrent.futures
import glob
import json
import os
import subprocess
import sys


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
    for entry in manifest:
        rel = entry["kernel"]
        defs = entry.get("defines") or None
        if is_dual_arch(rel):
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
        return (None, None)

    failures = []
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

    n_dual = sum(1 for _, _, a in jobs if a is not None)
    print(f"All {len(jobs)} kernel checks passed cleanly ({n_dual // 2} dual-arch x 2 targets + {len(jobs) - n_dual} single-target).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
