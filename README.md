# ggml-spasm

A dynamically loadable GGML GPU backend for AMD RDNA 4 (`gfx1200` / `gfx1201`) and RDNA 3.5 (`gfx1150`–`gfx1153`) built directly on [spasm](https://github.com/SiliconPrimitives/spasm).

All compute kernels are written in RDNA4 / RDNA 3.5 assembly (`.spasm`), assembled and lowered at runtime via `libspasm`, and dispatched directly to `/dev/kfd` user-mode queues (native PM4 compute queues + SDMA DMA engine, with automatic cached GTT unified-memory spillover on APUs). No ROCm, HIP, LLVM, or Vulkan runtime is required.

## Benchmarks

Summary highlights on a single idle AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, 210 W power limit) against `llama.cpp` (`ee4671584` / `4f96610ea`, `-ngl 99 -fa on -b 2048 -ub 1024`, `f16` KV cache). Throughput is in tokens/sec (`t/s`); `vs Best` compares SPASM against `max(ROCm, Vulkan)`.

| Model | Workload | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | Prefill (`pp2048`, `d=0`) | 1199.5 | 1036.6 | **`1229.4`** | +2.5% |
| Qwen3.8-27B | Prefill (`pp2048`, `d=64K`) | 696.1 | 602.1 | **`776.9`** | +11.6% |
| Qwen3.8-27B | Decode (`tg128`, `d=0`) | 28.70 | 29.61 | **`31.61`** | +6.8% |
| Qwen3.8-27B | Speculative (`MTP n=6`, short) | 61.79 | 55.35 | **`67.95`** | +10.0% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=0`) | 1753.7 | 1510.6 | **`2122.4`** | +21.0% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=64K`) | 655.7 | 898.1 | **`1110.3`** | +23.6% |
| Inkling-2-Mini | Decode (`tg128`, `d=0`) | 59.89 | 49.17 | **`70.12`** | +17.1% |
| Inkling-2-Mini | Speculative (`DFlash2 n=2`, short) | 92.11 | 62.80 | **`92.19`** | +0.1% |
| Gemma-4-31B | Prefill (`pp2048`, `d=0`) | 897.7 | 869.3 | **`1104.9`** | +23.1% |
| Gemma-4-31B | Prefill (`pp2048`, `d=64K`) | 206.7 | 451.5 | **`504.1`** | +11.7% |
| Gemma-4-31B | Decode (`tg128`, `d=0`) | 27.37 | 28.42 | **`29.64`** | +4.3% |
| Gemma-4-31B | Speculative (`MTP n=6`, short) | 79.78 | 76.44 | **`95.96`** | +20.3% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=0`) | 3461.1 | 3553.5 | **`3675.3`** | +3.4% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=64K`) | 1749.3 | 1657.3 | **`2491.1`** | +42.4% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=0`) | 58.56 | 86.71 | **`107.11`** | +23.5% |
| Qwen4-35B-A3B | Speculative (`MTP n=2`, short) | 82.61 | 98.71 | **`116.52`** | +18.0% |

SPASM wins **96 / 96** test cells across the full RDNA 4 210 W suite (and 72 / 72 at stock 300 W). See [BENCHMARKS-RDNA4.md](BENCHMARKS-RDNA4.md) for the complete RDNA 4 (`gfx1201`) 210 W and 300 W tables, scaling analysis, and full OS/hardware specifications.

### RDNA 3.5 APU Highlights (`AMD Radeon 890M`, `gfx1150`)

Summary highlights on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs, 64 GiB LPDDR5X unified memory, ~28 W sustained TDP, Fedora 45 / ROCm 7.2 / Mesa 26.3.2) against `llama.cpp` (`ca717f305`, `-ngl 99 -fa on -b 2048 -ub 1024`, `f16` KV cache):

| Model | Workload | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | Prefill (`pp2048`, `d=0`) | 115.4 | 119.0 | **`171.9`** | +44.5% |
| Qwen3.8-27B | Prefill (`pp2048`, `d=128K`) | 34.8 | 57.5 | **`66.9`** | +16.3% |
| Qwen3.8-27B | Decode (`tg128`, `d=0`) | 5.31 | 5.42 | **`5.46`** | +0.7% |
| Qwen3.8-27B | Speculative (`MTP n=6`, short) | 17.92 | 17.40 | **`19.54`** | +9.0% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=0`) | 233.1 | 268.7 | **`401.6`** | +49.5% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=256K`, `q8_0`) | 42.7 | 90.3 | **`137.5`** | +52.3% |
| Inkling-2-Mini | Decode (`tg128`, `d=256K`, `q8_0`) | 4.46 | 8.22 | **`9.21`** | +12.0% |
| Inkling-2-Mini | Speculative (`DFlash2 n=2`, long) | 14.68 | 16.85 | **`19.57`** | +16.1% |
| Gemma-4-31B | Prefill (`pp2048`, `d=0`) | 110.1 | 107.5 | **`149.1`** | +35.4% |
| Gemma-4-31B | Prefill (`pp2048`, `d=64K`) | 31.4 | 41.9 | **`54.9`** | +31.1% |
| Gemma-4-31B | Decode (`tg128`, `d=0`) | 4.29 | 4.97 | **`5.03`** | +1.2% |
| Gemma-4-31B | Speculative (`MTP n=6`, long) | 11.73 | 11.65 | **`14.50`** | +23.6% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=0`) | 477.6 | 558.1 | **`683.4`** | +22.5% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=128K`, `q8_0`) | 296.0 | 354.8 | **`492.9`** | +38.9% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=0`) | 21.93 | 24.50 | **`26.53`** | +8.3% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=128K`, `q8_0`) | 6.71 | 20.78 | **`23.98`** | +15.4% |
| Qwen4-35B-A3B | Speculative (`MTP n=2`, long, `q8_0`) | 27.31 | 31.84 | **`32.91`** | +3.4% |
| Muse-Glimmer-1.5-30B | Prefill (`pp2048`, `d=0`) | 120.3 | 119.0 | **`186.3`** | +54.9% |
| Muse-Glimmer-1.5-30B | Prefill (`pp2048`, `d=256K`, `q8_0`) | 47.4 | 56.1 | **`71.5`** | +27.4% |
| Muse-Glimmer-1.5-30B | Decode (`tg128`, `d=256K`, `q8_0`) | 4.48 | 5.32 | **`5.39`** | +1.3% |
| Muse-Glimmer-1.5-30B | Speculative (`DFlash2 n=15`, short) | 52.32 | 40.95 | **`64.99`** | +24.2% |
| Muse-Glimmer-1.5-30B | Vision (`mmproj`, `896×896`, latency) | 17,540 ms | 13,481 ms | **`10,728 ms`** | +25.7% |

On RDNA 3.5, SPASM wins **142 / 142 (100%)** test cells overall (**60 / 60** `llama-bench`, **44 / 44** `64K`–`256K` deep-context across all 5 models, **36 / 36** `llama-server`, and **2 / 2** multimodal vision), while matching or beating ROCm (`15 / 22`) and Vulkan (`14 / 22`) in CPU-referenced KL divergence across prefill and single-token decode (`f16` & `q8_0` KV). See [BENCHMARKS-RDNA35.md](BENCHMARKS-RDNA35.md) for the complete RDNA 3.5 (`gfx1150`) tables (`f16` and `q8_0` KV, 0–256K depths, short/long speculative runs, vision benchmarks, and PPL/KLD fidelity verification) and full OS/hardware specifications.

## Repository Layout

- `src/` - Modular GGML backend plugin (`libggml-spasm.so`): core runtime/buffers/events/PM4 graph replay cache (`spasm_core.c`), `MUL_MAT` (`spasm_mm.c`), `MUL_MAT_ID` (`spasm_mmi.c`), FlashAttention (`spasm_fa.c`), elementwise/norm/conv/SSM/RoPE ops (`spasm_ops.c`), graph fusion pass (`spasm_fusion.c`), `supports_op` queries (`spasm_supports.c`), and shared internal declarations (`spasm_internal.h`).
- `kernels/` - 342 hand-written `.spasm` compute kernels (276 native dual-arch RDNA 3.5 + RDNA 4 kernels under `amd/rdna/` using `arch/ops.inc` target overlays, plus 9 RDNA 4-specific and 57 RDNA 3.5-specific kernels; 944 target-checked variants across `manifest.json`) covering GEMV, WMMA GEMM, MoE `MUL_MAT_ID` & zero-LDS fused MoE `gate+up+SwiGLU`, FlashAttention, FWHT Hadamard rotation, single-pass RoPE/`SET_ROWS`, norms, activations, fused GDN conv-state+`SSM_CONV`+`SiLU`/GDN/RWKV/GLA, DeepSeek V4 HC & WMMA/Zero-LDS Lightning Indexer, multi-WG parallel radix `TOP_K`, fused softmax/sigmoid+bias `topk_moe`, fused `shared_expert_gate`, Inkling2 fused conv/ctrl/rel_bias/clip/SITU/mix, vision/audio conv/pool/upscale, sorting, training backward/optimizers, and vectorized elementwise ops.
- `kernels_pack.S` - Embeds the LZ4-compressed `build/kernels.sppk` (`SPPACK` archive produced by `spasm pack`) directly into `libggml-spasm.so`.
- `RDNA4-OPTIMIZATION-IDEAS.md` - Concise roadmap of RDNA 4 (`gfx1201`) decode optimization opportunities identified from the roofline and RDNA 3.5 profiling.
- `tools/check_kernels.py` - Parallel kernel assembler, C→manifest cross-reference, and dual-arch verifier (`make check-kernels`).
- `tools/bench_deep_ctx.cpp` - Deep-context (`64K`/`128K`/`256K`+) benchmark harness using `libllama` KV-state expansion (`make bench-deep-ctx`).
- `tools/calc_roofline.py` - Exact GGUF memory-bandwidth decode roofline calculator (`Theo tg` and `% Theo` in the benchmark docs).
- `tools/check_kld.py` - Perplexity & KL divergence regression checker (`ROCm` / `Vulkan` / `SPASM` vs. cached CPU `f16`-KV baseline across prefill and single-token decode).
- `Makefile` - Parallel build for `build/libggml-spasm.so` (`-Wall -Wextra -Werror`) plus `check-kernels` and `bench-deep-ctx` targets.

## Requirements

- Linux with `amdgpu` driver, AMD RDNA 4 (`gfx1200` / `gfx1201`) or RDNA 3.5 (`gfx1150`–`gfx1153`) GPU, and read/write access to `/dev/kfd`.
- Built `spasm` workspace (`cargo build --release` producing `libspasm.so` and `spasm`).
- Built `llama.cpp` with dynamic backend loading enabled (`-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=OFF` or similar, producing `libggml-base.so`).
- C11 compiler (`gcc`) and Python 3.

## Building

Override `SPASM_ROOT`, `LLAMA_DIR`, and `LLAMA_BUILD_DIR` as needed for your layout:

```sh
make SPASM_ROOT=/path/to/spasm \
     LLAMA_DIR=/path/to/llama.cpp \
     LLAMA_BUILD_DIR=/path/to/llama.cpp/build
```

Output: `build/libggml-spasm.so`.

To verify that every `.spasm` kernel assembles and lowers cleanly with the `spasm` CLI (no GPU required):

```sh
make check-kernels SPASM_ROOT=/path/to/spasm
```

## Usage with llama.cpp

Point `GGML_BACKEND_PATH` to `build/libggml-spasm.so` (or its directory) and select a `SPASM<N>` device:

```sh
# Benchmark
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    llama-bench -m /path/to/model.gguf -dev SPASM0 -ngl 99 -fa 1

# Completion / server
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    llama-server -m /path/to/model.gguf -dev SPASM0 -ngl 99 -fa 1

# Backend operator test suite
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    test-backend-ops test -b SPASM0

# Deep-context benchmark (64K / 128K / 256K+ via KV-state expansion)
make bench-deep-ctx
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    ./build/bench_deep_ctx /path/to/model.gguf q8_0 131072 SPASM0 1

# Numerical fidelity check (PPL & KL divergence vs. cached CPU baseline)
python3 tools/check_kld.py --models qwen38,inkling,gemma4,qwen4,glimmer
```

## Supported Features

- **Matrix Multiplication (`MUL_MAT`)**:
  - Weight types: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`.
  - Activation (`src1`) types: `F32`, `F16`, `BF16`.
  - Decode GEMV (`vec` / `q8_1`, including native RDNA 3.5 Wave64 1-row/wave `F32`/`F16`/`BF16`/`Q8_0`/`Q5_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` and multi-column `Q8_1` `Q8_0`/`Q4_K`), 16x16x16 INT8 WMMA small-batch `Q4_K`/`Q5_K`/`IQ4_XS` (`_mc` on RDNA 4) and 8-wave LDS-shared-X multi-column `v_dot4` (`_v8` on RDNA 3.5), tiled native FP32 GEMM (`32x32x16`), and double-buffered XOR-swizzled FP16/BF16 WMMA prefill tiles (`64x64x32`, `64x128x32`, `128x64x32`, `128x128x32`, including `Q2_K` and `Q3_K`).
- **Mixture of Experts (`MUL_MAT_ID`)**:
  - Same full weight and activation (`F32`/`F16`/`BF16`) type coverage as `MUL_MAT`.
  - Decode GEMV (including direct-F32 small-K paths and native RDNA 3.5 Wave64 `Q8_0`/`Q6_K`/`IQ4_XS`/`Q2_K` with optional fused expert scale), `grp8` multi-token kernels (including `Q2_K`/`Q3_K` and native RDNA 3.5 Wave64 `Q4_K`/`Q5_K`/`Q5_K K=512`), and expert-grouped FP16 WMMA prefill (`wmma32`, `wmma64` for `MXFP4` and `NVFP4`) with cached tile grouping, optional fused `ADD_ID`, and fused per-expert `src[3]` scale.
- **FlashAttention (`FLASH_ATTN_EXT`)**:
  - Query (`Q`) types: `F32`, `F16`.
  - KV cache types: `F16`, `BF16`, `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0` (including all mixed K/V pairs), with `SET_ROWS` covering `F32`/`F16`/`BF16` inputs to `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`.
  - Fast WMMA prefill (`128`, `256`, `512`, `576`) with zero-LDS K (`global_load_b128`) and RDNA 4 hardware-transposed V (`global_load_tr_b128`) in `256`/`512` plus native RDNA 3.5 WMMA prefill (`128`, `256`, `512`) with batched `global_load_b128` K/V prefetch and software-pipelined WMMA, one-shot `Q8_0 -> F16` scratch KV dequant, GQA + query-token-folded WMMA split-KV decode/verify (`256`, `512` on both RDNA 4 and RDNA 3.5, plus F16-direct `256` on RDNA 3.5), native RDNA 3.5 Wave64 sub-group `b128` split-KV F16/Q8_0 GQA decode (`gqa2`/`gqa3`/`gqa4`/`gqa6`), and high-GQA (`nr2 >= 4`) multi-Q-head decode (`64`, `128`, `256`, `512`), plus general streaming paths (`flash_attn_gen_vec`, `flash_attn_large_d`) with arbitrary head dimensions (`DK > 576`, `DV > 512`).
  - Supports split-KV, sparse-KV index compaction + gather WMMA (`n_kv_max`, RDNA 3.5 `256`/`512`), logit softcap, ALiBi, attention sinks, and indexed relative position bias (`has_bias`).
- **Graph Operations & Fusions**:
  - Norms (`RMS_NORM`, `NORM` / LayerNorm, `GROUP_NORM`, `L2_NORM`), RoPE (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`, `VISION` across `F32`/`F16`/`BF16` with YaRN and `freq_factors`), `SOFT_MAX`, `GET_ROWS` (all 28 types), `SET_ROWS`, `ARGSORT` (LDS bitonic for `ne[0] <= 4096`, multi-pass global bitonic for `ne[0] > 4096`), `TOP_K` (single-dispatch 4-pass MSB radix select), `TOP_K_MASK`, `ARANGE`, `SUM`, `SUM_ROWS`, `MEAN`, `ARGMAX`, `COUNT_EQUAL`, `DIAG`, `ROLL`, `SET`, `ACC`, `OUT_PROD`, `CONCAT` (with flat 2D and 32x32 LDS-tiled transpose paths), `REPEAT`, `PAD`, `PAD_REFLECT_1D`, `FILL`, `SCALE`, `CLAMP`, `TIMESTEP_EMBEDDING`, `CPY` / `CONT` / `DUP` (`F32`/`F16`/`BF16`/`I32`/`I16`/`I8`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, all same-type quant copies, 32x32 LDS-tiled 2D transpose, and general 4D non-contiguous dst permutations).
  - Elementwise, Unary & GLU ops: `ADD`/`SUB`/`MUL`/`DIV` (`F32`/`F16`/`BF16`/`I32` with mixed types and 4D modulo broadcast), `SQR`, `SQRT`, `SIN`, `COS`, `LEAKY_RELU`, all 22 `GGML_UNARY_OP_*` ops (`F32`/`F16`/`BF16`), and all 7 `GGML_GLU_OP_*` ops (`REGLU`, `GEGLU`, `SWIGLU`, `SWIGLU_OAI`, `GEGLU_ERF`, `GEGLU_QUICK`, `SILU` across `F32`/`F16`/`BF16`).
  - Hybrid / SSM / Recurrent / Next-gen LLM ops: `SSM_CONV` (tiled prefill + decode), `SSM_SCAN` (Mamba-1 & Mamba-2 with rollback snapshots), `GATED_DELTA_NET` (including `K > 1`, `S_v <= 256`, pending-token replay + tiled prefill fast path), `SOLVE_TRI`, `TRI`, `CUMSUM`, `RWKV_WKV6`, `RWKV_WKV7`, `GATED_LINEAR_ATTN`, `DSV4_HC_COMB`, `DSV4_HC_PRE`, `DSV4_HC_POST`, and `LIGHTNING_INDEXER` (tiled FP16 WMMA for `F16`/`F32` K plus all 9 K types).
  - Vision / Multimodal & Audio ops: `IM2COL` (single-dispatch flat 1D + 2D, `F32`/`F16`), `IM2COL_3D`, `COL2IM_1D` (`F32`/`F16`/`BF16`), `CONV_2D`, `CONV_2D_DW` (WHCN & CWHN), `CONV_3D`, `CONV_TRANSPOSE_1D`, `CONV_TRANSPOSE_2D`, `POOL_1D`, `POOL_2D`, and `UPSCALE` (`NEAREST`, `BILINEAR`, `BICUBIC`, `ANTIALIAS`, `ALIGN_CORNERS`).
  - Training backward pass & optimizers: `GET_ROWS_BACK`, `REPEAT_BACK`, `RMS_NORM_BACK`, `ROPE_BACK`, `SILU_BACK`, `SOFT_MAX_BACK`, `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`, and `OPT_STEP_SGD`.
  - Graph fusions: `TOPK_MOE`, `ADD + [MUL] + RMS_NORM + MUL`, `RMS_NORM + MUL` (1D & 2D gamma), `RMS_NORM + [SCALE/MUL] + ROPE/MROPE + SET_ROWS`, `FWHT` Hadamard KV rotation (`GGML_HINT_SRC0_IS_HADAMARD`) + fused `FWHT + SET_ROWS q8_0`, `SSM_CONV + SILU` (decode & tiled prefill), `SIGMOID + [SCALE] + DSV4_HC_POST`, `UNARY + MUL + [ADD]`, `ADD + SOFTPLUS + MUL`, `MUL + ADD_N`, `MUL_MAT + ADD`, and `MUL_MAT_ID + ADD_ID`.
  - Wave-scheduling `graph_optimize` pass that groups independent compute chains for concurrent `SPASM_DISPATCH_NO_BARRIER` execution while keeping fusion chains intact.
- **Backend Capabilities**:
  - Pinned GPU-mapped GTT host buffers (`SPASM<N>_Host`) with 256-byte aligned fallback, `mmap_support`, GPU-cached GTT unified-memory allocation on APUs, and dynamic batch-size `offload_op` (`GGML_OP_OFFLOAD_MIN_BATCH`).
  - Async transfer hooks (`set_tensor_async`, `get_tensor_async`, `set_tensor_2d_async`, `get_tensor_2d_async`, `cpy_tensor_async`) backed by hardware SDMA 7.0 and a coherent GTT staging ring.
  - GPU-side timeline events (`event_new`, `event_free`, `event_record`, `event_wait`, `event_synchronize`) using PM4 `RELEASE_MEM`/`WAIT_REG_MEM` and SDMA `POLL_REGMEM`/`FENCE` without host stalls.

## APU Memory Configuration (Linux / KFD)

On Linux APUs (e.g. Ryzen AI / Strix Point `gfx1150`), the `amdgpu` KFD driver routes **all** KFD compute allocations — for both **SPASM** and **ROCm** — into GPU-cached **GTT (Linux system RAM)** rather than the BIOS UMA VRAM carveout (even DRM VRAM buffers imported via `AMDKFD_IOC_IMPORT_DMABUF` are migrated to GTT by the kernel; only DRM CS clients such as Vulkan/RADV allocate directly inside the BIOS carveout).

Because the BIOS carveout is reserved away from Linux, the effective memory pool available to KFD compute + host processes is `Total RAM − BIOS UMA Carveout − OS overhead` (for example, ~`46.65 GiB` on a `64 GiB` system with a `16 GiB` carveout). On unified-memory APUs both regions sit on the same physical LPDDR5X bus at identical bandwidth, so **lowering the BIOS UMA / VRAM carveout** to the minimum your non-LLM workloads (e.g. games) need (`512 MiB`–`4 GiB`) directly expands usable model/KV capacity for SPASM, ROCm, and the OS alike. On kernels with a conservative default GTT cap (50% of system RAM), set `ttm.pages_limit` (in 4 KiB pages) and/or `amdgpu.gttsize` (in MiB) on the kernel command line to expose more of system RAM to GTT.

## Environment Variables

- `GGML_BACKEND_PATH` - Path to `libggml-spasm.so` (used by `llama.cpp` dynamic backend loader).
- `GGML_OP_OFFLOAD_MIN_BATCH` - Minimum batch size for dynamic offloading of host-resident ops to GPU (default: `32`).
- `SPASM_DISABLE_GRAPH_OPT=1` - Disable the `graph_optimize` node-reordering pass.
- `SPASM_PROFILE=1` - Synchronous per-op timing breakdown on stderr.
- `SPASM_PROFILE=2` - Low-overhead graph-level wall time and dispatch counters on stderr.
- `SPASM_QUEUE=aql` - Fall back from the default native GFX12 PM4 compute queue to the HSA AQL compute queue (handled by `spasm-runtime`).

## License

Licensed under either of Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)) or MIT license ([LICENSE-MIT](LICENSE-MIT)) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
