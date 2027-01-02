# ggml-spasm

A dynamically loadable GGML compute backend built directly on [spasm](https://github.com/SiliconPrimitives/spasm)—no ROCm, HIP, CUDA, LLVM, or Vulkan runtime required.

Kernels are written in a portable SIMD language (`.spcl`) that lowers cleanly to every target, with an explicit handover to hand-tuned native assembly (`.spasm`) where architecture-specific instructions (such as RDNA WMMA and hardware-transposed loads) give additional performance.

## Supported Architectures

- **AMD RDNA 4** (`gfx1200`, `gfx1201`) — hand-tuned `.spasm` + `.spcl` via `/dev/kfd` native PM4 queues & SDMA
- **AMD RDNA 3.5** (`gfx1150`–`gfx1153`) — hand-tuned `.spasm` + `.spcl` via `/dev/kfd` native PM4 queues & GPU-cached GTT unified memory
- **AMD GCN 5 / Vega** (`gfx90c`) — pure `.spcl` (Wave64 FP16×2 GEMM/MoE) via `/dev/kfd` native PM4 queues & GTT unified memory
- **NVIDIA Turing** (`sm75`) — pure `.spcl` (Warp32 `IDP4A` GEMM/MoE) via clean-room `/dev/nvidia*` user-mode channels
- **x86-64 CPU** (`AVX2`, `AVX-512` + `VNNI`) — pure `.spcl` JIT

## Benchmarks

Throughput in tokens/sec (`t/s`, higher is better) at zero context (`d=0`); `vs Best` compares SPASM against `max(ROCm, Vulkan)`. See the linked benchmark reports in `docs/` for methodology, flags, context sweeps (`8K`–`1M`), speculative decoding, multimodal vision, KV quantization, and numerical fidelity (PPL/KLD).

### AMD RDNA 4 — Radeon AI PRO R9700 (`gfx1201`, 32 GiB)

| Model | Prefill (`t/s`) | vs Best | Decode (`t/s`) | vs Best |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | **`1,330.3`** | +13.2% | **`33.39`** | +10.1% |
| Inkling-2-Mini | **`2,745.0`** | +31.4% | **`81.37`** | +27.8% |
| Gemma-4-31B | **`1,156.2`** | +29.5% | **`30.68`** | +8.0% |
| Qwen4-35B-A3B | `3,290.8` | -3.6% | **`113.25`** | +14.5% |
| Muse-Glimmer-1.5-30B | **`1,391.6`** | +5.4% | **`38.57`** | +11.3% |
| NemoChonk-Nano-95B-A7B *(2× GPU)* | **`3,481.5`** | +35.8% | **`98.57`** | +24.1% |

Wins **89 / 106 (84.0%)** head-to-head cells across the full 6-model suite. Full results: [docs/BENCHMARKS-RDNA4.md](docs/BENCHMARKS-RDNA4.md).

### AMD RDNA 3.5 APU — Radeon 890M (`gfx1150`, 64 GiB LPDDR5X)

| Model | Prefill (`t/s`) | vs Best | Decode (`t/s`) | vs Best |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | **`183.6`** | +52.3% | **`5.56`** | +1.8% |
| Inkling-2-Mini | **`429.3`** | +41.3% | **`21.14`** | +10.1% |
| Gemma-4-31B | **`154.6`** | +44.7% | **`5.16`** | +2.0% |
| Qwen4-35B-A3B | **`722.3`** | +28.0% | **`25.07`** | +0.7% |
| Muse-Glimmer-1.5-30B | **`190.1`** | +45.3% | **`6.41`** | +2.4% |
| NemoChonk-Nano-95B-A7B | **`372.9`** | +32.1% | **`24.47`** | +2.5% |

Wins **102 / 106 (96.2%)** head-to-head cells across the full 6-model suite. Full results: [docs/BENCHMARKS-RDNA35.md](docs/BENCHMARKS-RDNA35.md).

### Hybrid Laptop — NVIDIA GTX 1660 Ti + AMD Vega 7 (`sm75` + `gfx90c`, 6 GiB + 56.5 GiB GTT)

| Model | Prefill (`t/s`) | vs Vulkan | Decode (`t/s`) | vs Vulkan |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | **`219.3`** | +6.0% | **`17.03`** | +11.7% |
| Inkling-2-Mini | **`92.6`** | +16.2% | **`6.98`** | +1.5% |

Pure portable `.spcl` kernels running cross-vendor NVIDIA + AMD hybrid MoE offload—wins **12 / 12 (100%)** head-to-head cells vs. Vulkan (12.6–14.6× faster prefill and ~2.0× faster decode than dGPU + CPU). Full results: [docs/BENCHMARKS-HYBRID-LAPTOP.md](docs/BENCHMARKS-HYBRID-LAPTOP.md).

## Documentation

- [docs/SUPPORTED-FEATURES.md](docs/SUPPORTED-FEATURES.md) — Supported architectures, data types, GGML operators, graph fusions, and runtime capabilities.
- [docs/BENCHMARKS-RDNA4.md](docs/BENCHMARKS-RDNA4.md) — Complete RDNA 4 (`gfx1201`) benchmark suite, KV-quant sweeps, power scaling, and PPL/KLD fidelity.
- [docs/BENCHMARKS-RDNA35.md](docs/BENCHMARKS-RDNA35.md) — Complete RDNA 3.5 APU (`gfx1150`) benchmark suite, KV-quant sweeps, and PPL/KLD fidelity.
- [docs/BENCHMARKS-HYBRID-LAPTOP.md](docs/BENCHMARKS-HYBRID-LAPTOP.md) — Cross-vendor NVIDIA Turing (`sm75`) + AMD Vega 7 (`gfx90c`) hybrid MoE benchmarks vs. Vulkan.
- [docs/APU-MEMORY.md](docs/APU-MEMORY.md) — Linux/KFD GTT vs. BIOS UMA carveout configuration for AMD APUs.
- [docs/RDNA4-OPTIMIZATION-IDEAS.md](docs/RDNA4-OPTIMIZATION-IDEAS.md) — Decode optimization roadmap from RDNA 4 roofline analysis.

## Repository Layout

- `src/` — Modular GGML backend plugin (`libggml-spasm.so`): runtime/buffers/events/replay (`spasm_core.c`), `MUL_MAT` (`spasm_mm.c`), `MUL_MAT_ID` (`spasm_mmi.c`), FlashAttention (`spasm_fa.c`), general ops (`spasm_ops.c`), graph fusion & scheduling (`spasm_fusion.c`), and `supports_op` (`spasm_supports.c`).
- `kernels/` — 218 portable `.spcl` kernels (`common/`) and 234 hand-tuned RDNA `.spasm` kernels (`amd/rdna/`), packed into an LZ4-compressed `SPPACK` archive (`kernels_pack.S`).
- `docs/` — Feature reference, benchmark reports, APU memory guide, and optimization notes.
- `tools/` — Kernel verifier (`check_kernels.py`), deep-context benchmark (`bench_deep_ctx.cpp`), roofline calculator (`calc_roofline.py`), and PPL/KLD regression checker (`check_kld.py`).

## Requirements

- Linux with a supported AMD GPU (`/dev/kfd` read/write access), NVIDIA Turing GPU (`/dev/nvidia*`), or x86-64 CPU (`AVX2` / `AVX-512`).
- Built [spasm](https://github.com/SiliconPrimitives/spasm) workspace (`cargo build --release` producing `libspasm.so` and `spasm`).
- Built `llama.cpp` with dynamic backend loading (`-DGGML_BACKEND_DL=ON`, producing `libggml-base.so`).
- C11 compiler (`gcc`) and Python 3.

## Building

Override `SPASM_ROOT`, `LLAMA_DIR`, and `LLAMA_BUILD_DIR` as needed:

```sh
make SPASM_ROOT=/path/to/spasm \
     LLAMA_DIR=/path/to/llama.cpp \
     LLAMA_BUILD_DIR=/path/to/llama.cpp/build
```

Output: `build/libggml-spasm.so`.

To verify that all kernels assemble and lower cleanly (no GPU required):

```sh
make check-kernels SPASM_ROOT=/path/to/spasm
```

## Usage with llama.cpp

Point `GGML_BACKEND_PATH` to `build/libggml-spasm.so` (or its directory) and select a `SPASM<N>` device:

```sh
# Benchmark
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    llama-bench -m /path/to/model.gguf -dev SPASM0 -fa on -ub 1024

# Server
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    llama-server -m /path/to/model.gguf -dev SPASM0 -fa on -ub 1024

# Backend operator test suite
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    test-backend-ops test -b SPASM0
```

## Environment Variables

- `GGML_BACKEND_PATH` — Path to `libggml-spasm.so` (used by `llama.cpp`'s dynamic backend loader).
- `GGML_OP_OFFLOAD_MIN_BATCH` — Minimum batch size for dynamic offloading of host-resident ops to GPU (default: `32`).
- `SPASM_PROFILE=1|2` — `1`: synchronous per-op timing breakdown; `2`: low-overhead graph wall time and dispatch counts (`SPASM_PROFILE_SLOW_US` filters slow ops).
- `SPASM_DISABLE_GRAPH_OPT=1` — Disable the `graph_optimize` wave-scheduling pass.
- `SPASM_GRAPH_REPLAY=0` — Disable the PM4 command-buffer replay cache on RDNA GPUs.
- `SPASM_REPACK=0` — Disable load-time `T16` weight repacking.
- `SPASM_QUEUE=aql` — Fall back from native PM4 compute queues to HSA AQL queues (handled by `spasm-runtime`).

## License

Licensed under either of Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)) or MIT license ([LICENSE-MIT](LICENSE-MIT)) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
