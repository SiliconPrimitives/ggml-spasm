# ggml-spasm

A dynamically loadable GGML GPU backend for AMD RDNA 4 (`gfx1200` / `gfx1201`) and RDNA 3.5 (`gfx1150`–`gfx1153`) built directly on [spasm](https://github.com/SiliconPrimitives/spasm).

All compute kernels are written in RDNA4 / RDNA 3.5 assembly (`.spasm`), assembled and lowered at runtime via `libspasm`, and dispatched directly to `/dev/kfd` user-mode queues (native PM4 compute queues + SDMA DMA engine, with automatic cached GTT unified-memory spillover on APUs). No ROCm, HIP, LLVM, or Vulkan runtime is required.

## Benchmarks

Summary highlights on AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM, 210 W power limit; single headless GPU, dual-GPU `-sm layer` for `NemoChonk`) against `llama.cpp` (`fb37e36ad` / `b13807`, `-fa on -ctk q8_0 -ctv q8_0 -ub 1024`). Throughput is in tokens/sec (`t/s`, higher is better) and vision latency in `ms` (lower is better); `vs Best` compares SPASM against `max(ROCm, Vulkan)`.

| Model | Workload | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | Prefill (`pp2048`, `d=0`) | 1,175.2 | 1,054.9 | **`1,330.3`** | +13.2% |
| Qwen3.8-27B | Decode (`tg128`, `d=0`) | 30.02 | 30.33 | **`33.39`** | +10.1% |
| Qwen3.8-27B | Speculative (`MTP n=6`, short) | 67.49 | 65.75 | **`72.41`** | +7.3% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=0`) | 2,088.4 | 1,905.4 | **`2,745.0`** | +31.4% |
| Inkling-2-Mini | Decode (`tg128`, `d=0`) | 63.67 | 62.47 | **`81.37`** | +27.8% |
| Inkling-2-Mini | Decode (`tg128`, `d=256K`) | 34.13 | 36.33 | **`42.41`** | +16.7% |
| Inkling-2-Mini | Vision (`mmproj`, `896×896`) | 791.6 ms | 692.2 ms | **`601.4 ms`** | +15.1% |
| Gemma-4-31B | Prefill (`pp2048`, `d=0`) | 892.6 | 852.0 | **`1,156.2`** | +29.5% |
| Gemma-4-31B | Decode (`tg128`, `d=0`) | 27.13 | 28.40 | **`30.68`** | +8.0% |
| Gemma-4-31B | Decode (`tg128`, `d=256K`) | 14.33 | TDR | **`17.64`** | +23.1% |
| Gemma-4-31B | Speculative (`MTP n=6`, short) | 77.61 | 78.92 | **`97.87`** | +24.0% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=256K`) | 1,808.0 | 1,677.3 | **`2,398.6`** | +32.7% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=0`) | 60.61 | 98.95 | **`113.25`** | +14.5% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=256K`) | 23.62 | 76.11 | **`96.44`** | +26.7% |
| Qwen4-35B-A3B | Speculative (`MTP n=2`, short) | 104.00 | 129.35 | **`131.47`** | +1.6% |
| Qwen4-35B-A3B | Vision (`mmproj`, `896×896`) | 760.0 ms | 513.8 ms | **`457.5 ms`** | +12.3% |
| Muse-Glimmer-1.5-30B | Prefill (`pp2048`, `d=0`) | 1,319.7 | 1,067.0 | **`1,391.6`** | +5.4% |
| Muse-Glimmer-1.5-30B | Decode (`tg128`, `d=0`) | 31.80 | 34.66 | **`38.57`** | +11.3% |
| Muse-Glimmer-1.5-30B | Speculative (`DFlash2 n=15`, long) | 70.96 | 50.27 | **`90.79`** | +27.9% |
| Muse-Glimmer-1.5-30B | Vision (`mmproj`, `896×896`) | 1,915.3 ms | 1,750.7 ms | **`1,478.8 ms`** | +18.4% |
| NemoChonk-Nano-95B-A7B | Prefill (`pp2048`, `d=0`) | 2,563.7 | 2,429.6 | **`3,481.5`** | +35.8% |
| NemoChonk-Nano-95B-A7B | Prefill (`pp2048`, `d=256K`) | 590.5 | 578.0 | **`1,354.0`** | +129.3% |
| NemoChonk-Nano-95B-A7B | Decode (`tg128`, `d=0`) | 68.07 | 79.45 | **`98.57`** | +24.1% |
| NemoChonk-Nano-95B-A7B | Decode (`tg32`, `d=1M`) | 22.19 | 28.37 | **`50.19`** | +76.9% |
| NemoChonk-Nano-95B-A7B | Vision (`mmproj`, `896×896`) | 1,094.0 ms | 1,106.3 ms | **`909.0 ms`** | +20.4% |

SPASM wins **89 / 106 (84.0%)** head-to-head cells across the standardized 6-model RDNA 4 `q8_0` suite (**28 / 37** prefill, **36 / 37** decode, **11 / 12** `llama-server` plain, **8 / 12** speculative, **6 / 8** vision). See [BENCHMARKS-RDNA4.md](BENCHMARKS-RDNA4.md) for the complete per-model RDNA 4 (`gfx1201`) tables, KV cache quantization sweeps, 210 W vs. 300 W power scaling notes, and numerical fidelity (PPL & KLD).

### RDNA 3.5 APU Highlights (`AMD Radeon 890M`, `gfx1150`)

Summary highlights on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs, 64 GiB LPDDR5X unified memory, ~24–28 W sustained APU envelope, Fedora 45 / ROCm 7.2 / Mesa 26.3.2) against `llama.cpp` (`fb37e36ad` / `b13807`, `-fa on -ctk q8_0 -ctv q8_0 -ub 1024`):

| Model | Workload | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | Prefill (`pp2048`, `d=0`) | 113.0 | 120.6 | **`183.6`** | +52.3% |
| Qwen3.8-27B | Decode (`tg128`, `d=0`) | 5.30 | 5.46 | **`5.56`** | +1.8% |
| Qwen3.8-27B | Decode (`tg128`, `d=256K`) | 1.21 | 3.31 | **`3.44`** | +3.9% |
| Qwen3.8-27B | Speculative (`MTP n=6`, long) | 9.79 | 9.67 | **`11.02`** | +12.6% |
| Inkling-2-Mini | Prefill (`pp2048`, `d=0`) | 234.6 | 303.9 | **`429.3`** | +41.3% |
| Inkling-2-Mini | Decode (`tg128`, `d=0`) | 18.68 | 19.20 | **`21.14`** | +10.1% |
| Inkling-2-Mini | Decode (`tg128`, `d=256K`) | 4.51 | 8.40 | **`10.14`** | +20.7% |
| Inkling-2-Mini | Vision (`mmproj`, `896×896`) | 3,574.6 ms | 3,187.4 ms | **`2,395.2 ms`** | +33.1% |
| Gemma-4-31B | Prefill (`pp2048`, `d=0`) | 95.4 | 106.8 | **`154.6`** | +44.7% |
| Gemma-4-31B | Decode (`tg128`, `d=0`) | 4.79 | 5.06 | **`5.16`** | +2.0% |
| Gemma-4-31B | Decode (`tg128`, `d=256K`) | 2.51 | TDR | **`2.98`** | +18.7% |
| Gemma-4-31B | Speculative (`MTP n=6`, long) | 14.67 | 13.86 | **`19.90`** | +35.7% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=0`) | 487.2 | 564.2 | **`722.3`** | +28.0% |
| Qwen4-35B-A3B | Prefill (`pp2048`, `d=256K`) | 245.4 | 304.3 | **`449.8`** | +47.8% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=0`) | 22.21 | 24.89 | **`25.07`** | +0.7% |
| Qwen4-35B-A3B | Decode (`tg128`, `d=256K`) | 3.51 | 18.88 | **`23.13`** | +22.5% |
| Qwen4-35B-A3B | Vision (`mmproj`, `896×896`) | 3,095.6 ms | 2,784.1 ms | **`2,296.0 ms`** | +21.3% |
| Muse-Glimmer-1.5-30B | Prefill (`pp2048`, `d=0`) | 118.6 | 130.9 | **`190.1`** | +45.3% |
| Muse-Glimmer-1.5-30B | Decode (`tg128`, `d=0`) | 5.93 | 6.26 | **`6.41`** | +2.4% |
| Muse-Glimmer-1.5-30B | Speculative (`DFlash2 n=15`, short) | 14.55 | 9.41 | **`18.39`** | +26.4% |
| Muse-Glimmer-1.5-30B | Vision (`mmproj`, `896×896`) | 17,780.9 ms | 13,128.5 ms | **`10,177.2 ms`** | +29.0% |
| NemoChonk-Nano-95B-A7B | Prefill (`pp2048`, `d=0`) | 270.6 | 282.2 | **`372.9`** | +32.1% |
| NemoChonk-Nano-95B-A7B | Prefill (`pp512`, `d=1M`) | 16.8 | 57.8 | **`116.1`** | +101.0% |
| NemoChonk-Nano-95B-A7B | Decode (`tg128`, `d=0`) | 20.64 | 23.88 | **`24.47`** | +2.5% |
| NemoChonk-Nano-95B-A7B | Decode (`tg32`, `d=1M`) | 4.68 | 8.98 | **`14.25`** | +58.7% |
| NemoChonk-Nano-95B-A7B | Vision (`mmproj`, `896×896`) | 8,244.3 ms | 7,231.7 ms | **`6,199.8 ms`** | +16.6% |

On RDNA 3.5, SPASM wins **102 / 106 (96.2%)** head-to-head cells across the standardized 6-model `q8_0` suite (**37 / 37** prefill, **36 / 37** decode, **12 / 12** `llama-server` plain, **9 / 12** speculative, **8 / 8** vision), with zero OOMs or timeouts up to `256K` / `1M` and CPU-referenced KL divergence matching or beating ROCm and Vulkan across prefill and decode. See [BENCHMARKS-RDNA35.md](BENCHMARKS-RDNA35.md) for the complete RDNA 3.5 (`gfx1150`) tables, KV cache quantization sweeps (`f16` / `q8_0` / `k8v4` / `k4v4`), and full PPL/KLD fidelity verification.

## Repository Layout

- `src/` - Modular GGML backend plugin (`libggml-spasm.so`): core runtime/buffers/events/PM4 graph replay cache (`spasm_core.c`), `MUL_MAT` (`spasm_mm.c`), `MUL_MAT_ID` (`spasm_mmi.c`), FlashAttention (`spasm_fa.c`), elementwise/norm/conv/SSM/RoPE ops (`spasm_ops.c`), graph fusion pass (`spasm_fusion.c`), `supports_op` queries (`spasm_supports.c`), and shared internal declarations (`spasm_internal.h`).
- `kernels/` - 234 hand-written unified dual-arch RDNA 3.5 + RDNA 4 `.spasm` compute kernels under `amd/rdna/` using `arch/ops.inc` target overlays (`419` manifest entries / `2,265` target-checked variants across `manifest.json`) covering GEMV, WMMA GEMM, MoE `MUL_MAT_ID` & zero-LDS fused MoE `gate+up+SwiGLU`, FlashAttention, FWHT Hadamard rotation, single-pass RoPE/`SET_ROWS`, norms, activations, fused GDN conv-state+`SSM_CONV`+`SiLU`/GDN/RWKV/GLA, DeepSeek V4 HC & WMMA/Zero-LDS Lightning Indexer, multi-WG parallel radix `TOP_K`, fused softmax/sigmoid+bias `topk_moe`, fused `shared_expert_gate`, Inkling2 fused conv/ctrl/rel_bias/clip/SITU/mix, vision/audio conv/pool/upscale, sorting, training backward/optimizers, and vectorized elementwise ops.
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
    llama-bench -m /path/to/model.gguf -dev SPASM0 -fa on -ub 1024

# Completion / server
GGML_BACKEND_PATH=$PWD/build/libggml-spasm.so \
    llama-server -m /path/to/model.gguf -dev SPASM0 -fa on -ub 1024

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
  - Decode GEMV (`vec` / `q8_1`, including native RDNA 3.5 Wave64 1-row/wave `F32`/`F16`/`BF16`/`Q8_0`/`Q5_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` and multi-column `Q8_1` `Q8_0`/`Q4_K`), 16x16x16 INT8 WMMA small-batch `Q4_K`/`Q5_K`/`IQ4_XS` (`_mc` on RDNA 4) and 8-wave LDS-shared-X multi-column `v_dot4` (`_v8` on RDNA 3.5), tiled native FP32 GEMM (`32x32x16`), double-buffered XOR-swizzled FP16/BF16 WMMA prefill tiles (`64x64x32`, `64x128x32`, `128x64x32`, `128x128x32`, including `Q2_K`, `Q3_K`, and `K%16` F16/BF16 tails), and zero-scratch on-the-fly BF16 WMMA prefill for `IQ1_M`/`IQ2_*`/`IQ3_*`.
- **Mixture of Experts (`MUL_MAT_ID`)**:
  - Same full weight and activation (`F32`/`F16`/`BF16`) type coverage as `MUL_MAT`.
  - Decode GEMV (including direct-F32 small-K paths and native RDNA 3.5 Wave64 `Q8_0`/`Q6_K`/`IQ4_XS`/`Q2_K` with optional fused expert scale), `grp8` multi-token kernels (including `Q2_K`/`Q3_K` and native RDNA 3.5 Wave64 `Q4_K`/`Q5_K`/`Q5_K K=512`), and expert-grouped FP16 WMMA prefill (`wmma32`, `wmma64` for `MXFP4` and `NVFP4`) with cached tile grouping, optional fused `ADD_ID`, and fused per-expert `src[3]` scale.
- **FlashAttention (`FLASH_ATTN_EXT`)**:
  - Query (`Q`) types: `F32`, `F16`.
  - KV cache types: `F16`, `BF16`, `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0` (including all mixed K/V pairs), with `SET_ROWS` covering `F32`/`F16`/`BF16` inputs to `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`.
  - Fast WMMA prefill (`128` including `D%8 <= 128`, `256`, `512`, `576`) with zero-LDS K (`global_load_b128`), RDNA 4 hardware-transposed V (`global_load_tr_b128`) in `256`/`512`, batched `global_load_b128` K/V prefetch and software-pipelined WMMA on RDNA 3.5, zero-scratch on-the-fly `Q4_0`/`Q8_0` WMMA prefill, GQA + query-token-folded WMMA split-KV decode/verify (`256`, `512` across `F16`/`Q8_0`/`Q4_0` with pipelined magic-FP16 unpack on both RDNA 4 and RDNA 3.5), native RDNA 3.5 Wave64 sub-group `b128` split-KV F16/Q8_0 GQA decode (`gqa2`/`gqa3`/`gqa4`/`gqa6`), and high-GQA (`nr2 >= 4`) multi-Q-head decode (`64`, `128`, `256`, `512`), plus general streaming paths (`flash_attn_gen_vec`, `flash_attn_large_d`) with arbitrary head dimensions (`DK > 576`, `DV > 512`).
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
