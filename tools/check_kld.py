#!/usr/bin/env python3
"""Measure PPL and KL divergence of ROCm, Vulkan, and SPASM against a CPU baseline.

Uses llama-perplexity's built-in --save-all-logits / --kl-divergence support so
CPU reference log-probabilities are computed once per (model, ctx, chunks) and
cached on disk. Supports both prefill (-b <ctx>) and single-token decode
(-b 1 -ub 1) evaluation across f16 and q8_0 KV caches.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HOME = Path.home()

DEFAULT_MODELS: Dict[str, Dict[str, str]] = {
    "qwen38": {
        "label": "Qwen3.8-27B",
        "path": str(HOME / "Models/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
    },
    "inkling": {
        "label": "Inkling-2-Mini",
        "path": str(HOME / "Models/Inkling-2-Mini-UD-Q4_K_M.gguf"),
    },
    "gemma4": {
        "label": "Gemma-4-31B",
        "path": str(HOME / "Models/gemma-4-31B-it-Q4_K_M.gguf"),
        "prefix": (
            "<|turn>user\nWrite an encyclopedia article about Robert Boulter.<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>"
        ),
    },
    "qwen4": {
        "label": "Qwen4-35B-A3B",
        "path": str(
            HOME
            / "Models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        ),
    },
    "glimmer": {
        "label": "Muse-Glimmer-1.5-30B",
        "path": str(HOME / "Models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
    },
    "nemochonk": {
        "label": "NemoChonk-Nano-95B-A7B",
        "path": str(HOME / "Models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"),
    },
}

DEFAULT_VULKAN_BIN = str(HOME / "code/llama.cpp/build-vulkan/bin/llama-perplexity")
DEFAULT_ROCM_BIN = str(HOME / "code/llama.cpp/build-rocm/bin/llama-perplexity")
DEFAULT_SPASM_SO = str(Path(__file__).resolve().parent.parent / "build/libggml-spasm.so")
DEFAULT_CORPUS = str(HOME / "Models/eval/wikitext-2-raw/wiki.test.raw")
DEFAULT_BASELINE_DIR = str(HOME / "Models/eval/kld")


def parse_kld_output(text: str) -> Dict[str, Optional[float]]:
    patterns = {
        "ppl_q": r"Mean PPL\(Q\)\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)",
        "ppl_base": r"Mean PPL\(base\)\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)",
        "ppl_diff": r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)",
        "kld_mean": r"Mean\s+KLD:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)",
        "kld_max": r"Maximum KLD:\s*([0-9.eE+-]+)",
        "kld_p99": r"99\.0%\s+KLD:\s*([0-9.eE+-]+)",
        "kld_median": r"Median\s+KLD:\s*([0-9.eE+-]+)",
        "dp_rms": r"RMS Δp\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)\s*%",
        "same_top_p": r"Same top p:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)\s*%",
    }
    res: Dict[str, Optional[float]] = {}
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if not m:
            res[key] = None
            continue
        res[key] = float(m.group(1))
        if m.lastindex and m.lastindex >= 2:
            res[f"{key}_unc"] = float(m.group(2))
    return res


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None) -> tuple[str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        sys.stderr.write(f"\n[ERROR] Command failed (rc={proc.returncode}): {' '.join(cmd)}\n")
        sys.stderr.write(proc.stdout[-4000:] + "\n")
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")
    return proc.stdout, dt


def ensure_cpu_baseline(
    model_key: str,
    model_path: str,
    corpus: str,
    baseline_path: Path,
    ctx: int,
    chunks: int,
    threads: int,
    vulkan_bin: str,
    rebuild: bool = False,
) -> float:
    if baseline_path.exists() and not rebuild:
        size_mb = baseline_path.stat().st_size / (1024 * 1024)
        print(
            f"[CPU] Using cached baseline {baseline_path.name} ({size_mb:.1f} MiB)",
            flush=True,
        )
        return 0.0

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = baseline_path.with_suffix(".kld.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        vulkan_bin,
        "-m",
        model_path,
        "-f",
        corpus,
        "-dev",
        "none",
        "-ngl",
        "0",
        "-t",
        str(threads),
        "-c",
        str(ctx),
        "-b",
        str(ctx),
        "-ub",
        str(ctx),
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "--chunks",
        str(chunks),
        "--save-all-logits",
        str(tmp_path),
    ]
    print(
        f"[CPU] Generating baseline for {model_key} (c={ctx}, chunks={chunks}, t={threads})...",
        flush=True,
    )
    _, dt = run_cmd(cmd)
    tmp_path.rename(baseline_path)
    size_mb = baseline_path.stat().st_size / (1024 * 1024)
    print(f"[CPU] Saved {baseline_path.name} ({size_mb:.1f} MiB) in {dt:.1f}s", flush=True)
    return dt


def run_backend_kld(
    backend: str,
    model_path: str,
    baseline_path: Path,
    ctx: int,
    chunks: int,
    mode: str,
    kv: str,
    threads: int,
    vulkan_bin: str,
    rocm_bin: str,
    spasm_so: str,
    rocm_dev: str = "ROCm0",
    vulkan_dev: str = "Vulkan0",
    spasm_dev: str = "SPASM0",
) -> Dict[str, object]:
    env = os.environ.copy()
    if backend == "rocm":
        binary = rocm_bin
        device = rocm_dev
    elif backend == "vulkan":
        binary = vulkan_bin
        device = vulkan_dev
    elif backend == "spasm":
        binary = vulkan_bin
        device = spasm_dev
        env["GGML_BACKEND_PATH"] = spasm_so
    else:
        raise ValueError(f"Unknown backend: {backend}")

    if mode == "prefill":
        n_batch = ctx
        n_ubatch = ctx
    elif mode == "decode":
        n_batch = 1
        n_ubatch = 1
    elif mode.startswith("batch"):
        n_batch = int(mode[len("batch") :])
        n_ubatch = n_batch
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if kv == "k8v4":
        ctk, ctv = "q8_0", "q4_0"
    elif kv == "k4v4":
        ctk, ctv = "q4_0", "q4_0"
    elif ":" in kv:
        ctk, ctv = kv.split(":", 1)
    else:
        ctk, ctv = kv, kv

    cmd = [
        binary,
        "-m",
        model_path,
        "-dev",
        device,
        "-fit",
        "off",
        "-t",
        str(threads),
        "-c",
        str(ctx),
        "-b",
        str(n_batch),
        "-ub",
        str(n_ubatch),
        "-fa",
        "on",
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "--chunks",
        str(chunks),
        "--kl-divergence-base",
        str(baseline_path),
        "--kl-divergence",
    ]
    out, dt = run_cmd(cmd, env=env)
    stats = parse_kld_output(out)
    if stats.get("kld_mean") is None:
        sys.stderr.write(out[-3000:] + "\n")
        raise RuntimeError(f"Failed to parse KLD stats for {backend} {mode} {kv}")
    stats["seconds"] = round(dt, 2)
    return stats


def fmt_kld(v: Optional[float]) -> str:
    if v is None:
        return "-"
    if abs(v) < 1e-4:
        return f"{v:.6f}"
    return f"{v:.5f}"


def print_markdown_table(rows: List[Dict[str, object]]) -> None:
    print()
    print(
        "| Model | Mode | KV | Backend | CPU PPL | PPL | ΔPPL | Mean KLD | 99% KLD | Max KLD | Same Top-1 | Time |"
    )
    print("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['label']} | {r['mode']} | `{r['kv']}` | {r['backend']} "
            f"| {r['ppl_base']:.4f} | {r['ppl_q']:.4f} | {r['ppl_diff']:+.4f} "
            f"| {fmt_kld(r['kld_mean'])} | {fmt_kld(r['kld_p99'])} | {fmt_kld(r['kld_max'])} "
            f"| {r['same_top_p']:.2f}% | {r['seconds']:.1f}s |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Check PPL & KL divergence vs CPU baseline.")
    ap.add_argument(
        "--models",
        default="qwen38,inkling,gemma4,qwen4,glimmer",
        help="Comma-separated model keys (default: all 5 benchmark models).",
    )
    ap.add_argument(
        "--backends",
        default="rocm,vulkan,spasm",
        help="Comma-separated backends: rocm,vulkan,spasm",
    )
    ap.add_argument(
        "--kv",
        default="f16,q8_0",
        help="Comma-separated KV types: f16,q8_0",
    )
    ap.add_argument(
        "--modes",
        default="prefill,decode",
        help="Comma-separated modes: prefill,decode,batch8,batch16",
    )
    ap.add_argument("--ctx", type=int, default=512, help="Context size per chunk (default: 512).")
    ap.add_argument("--chunks", type=int, default=2, help="Chunks for prefill/baseline (default: 2).")
    ap.add_argument(
        "--decode-chunks",
        type=int,
        default=1,
        help="Chunks for single-token decode mode (default: 1).",
    )
    ap.add_argument("--threads", type=int, default=12, help="CPU threads (default: 12).")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--baseline-dir", default=DEFAULT_BASELINE_DIR)
    ap.add_argument("--vulkan-bin", default=DEFAULT_VULKAN_BIN)
    ap.add_argument("--rocm-bin", default=DEFAULT_ROCM_BIN)
    ap.add_argument("--spasm-so", default=DEFAULT_SPASM_SO)
    ap.add_argument("--rocm-dev", default="ROCm0")
    ap.add_argument("--vulkan-dev", default="Vulkan0")
    ap.add_argument("--spasm-dev", default="SPASM0")
    ap.add_argument("--model-override", action="append", default=[], help="Override model path as key=/path/to/model.gguf")
    ap.add_argument("--rebuild-baseline", action="store_true")
    ap.add_argument("--delete-baseline", action="store_true")
    ap.add_argument("--json", dest="json_out", default="")
    args = ap.parse_args()

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    kvs = [k.strip() for k in args.kv.split(",") if k.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    all_rows: List[Dict[str, object]] = []
    baseline_dir = Path(args.baseline_dir)

    model_overrides: Dict[str, str] = {}
    for item in args.model_override:
        if "=" in item:
            k, v = item.split("=", 1)
            model_overrides[k.strip()] = v.strip()

    for mk in model_keys:
        if mk not in DEFAULT_MODELS:
            raise ValueError(f"Unknown model key '{mk}'. Valid: {', '.join(DEFAULT_MODELS)}")
        minfo = DEFAULT_MODELS[mk]
        mpath = model_overrides.get(mk, minfo["path"])
        label = minfo["label"]
        if not Path(mpath).exists():
            raise FileNotFoundError(f"Model not found: {mpath}")

        base_file = baseline_dir / f"{mk}_c{args.ctx}_n{args.chunks}_cpu_f16.kld"
        corpus_path = args.corpus
        prefix = minfo.get("prefix")
        if prefix:
            wrapped_path = baseline_dir / f"{mk}_wrapped_corpus.txt"
            baseline_dir.mkdir(parents=True, exist_ok=True)
            with open(args.corpus, "r", encoding="utf-8") as fin:
                raw_text = fin.read(65536)
            with open(wrapped_path, "w", encoding="utf-8") as fout:
                fout.write(prefix + raw_text)
            corpus_path = str(wrapped_path)

        ensure_cpu_baseline(
            model_key=mk,
            model_path=mpath,
            corpus=corpus_path,
            baseline_path=base_file,
            ctx=args.ctx,
            chunks=args.chunks,
            threads=args.threads,
            vulkan_bin=args.vulkan_bin,
            rebuild=args.rebuild_baseline,
        )

        for mode in modes:
            n_chunks = args.decode_chunks if mode == "decode" else args.chunks
            for kv in kvs:
                for backend in backends:
                    print(
                        f"[{label}] mode={mode} (chunks={n_chunks}) kv={kv} backend={backend}...",
                        flush=True,
                    )
                    stats = run_backend_kld(
                        backend=backend,
                        model_path=mpath,
                        baseline_path=base_file,
                        ctx=args.ctx,
                        chunks=n_chunks,
                        mode=mode,
                        kv=kv,
                        threads=args.threads,
                        vulkan_bin=args.vulkan_bin,
                        rocm_bin=args.rocm_bin,
                        spasm_so=args.spasm_so,
                        rocm_dev=args.rocm_dev,
                        vulkan_dev=args.vulkan_dev,
                        spasm_dev=args.spasm_dev,
                    )
                    row = {
                        "model": mk,
                        "label": label,
                        "ctx": args.ctx,
                        "chunks": n_chunks,
                        "mode": mode,
                        "kv": kv,
                        "backend": backend,
                        **stats,
                    }
                    all_rows.append(row)
                    print(
                        f"  -> PPL={row['ppl_q']:.4f} (base {row['ppl_base']:.4f}, Δ={row['ppl_diff']:+.4f}) "
                        f"KLD={fmt_kld(row['kld_mean'])} (p99={fmt_kld(row['kld_p99'])}, max={fmt_kld(row['kld_max'])}) "
                        f"top1={row['same_top_p']:.2f}% [{row['seconds']:.1f}s]",
                        flush=True,
                    )

        if args.delete_baseline and base_file.exists():
            base_file.unlink()
            print(f"[CPU] Removed temporary baseline {base_file.name}", flush=True)

        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.json_out, "w") as f:
                json.dump(all_rows, f, indent=2)

    print_markdown_table(all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
