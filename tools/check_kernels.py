#!/usr/bin/env python3
"""Parallel kernel assembler verification for standalone .spasm files and manifest.json variants."""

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

    jobs = []
    for rel in all_spasm:
        if os.path.normpath(rel) not in manifest_kernels:
            jobs.append((rel, None))
    for entry in manifest:
        jobs.append((entry["kernel"], entry.get("defines") or None))

    def run_one(job):
        rel, defs = job
        full = os.path.join(kernels_dir, rel)
        cmd = [spasm_cli, "check", full, "-I", kernels_dir]
        if defs:
            cmd += ["-D", defs]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            label = f"{rel} [{defs}]" if defs else rel
            return (label, res.stderr.strip() or res.stdout.strip())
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

    n_standalone = len(jobs) - len(manifest)
    print(f"All {len(jobs)} kernels assembled cleanly ({n_standalone} standalone + {len(manifest)} parameterized variants).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
