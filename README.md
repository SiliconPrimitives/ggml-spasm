# ggml-spasm

A dynamically loadable GGML GPU backend for AMD RDNA4 (`gfx1200` / `gfx1201`) built directly on [spasm](../spasm).

All compute kernels are written in RDNA4 assembly (`.spasm`), assembled at runtime via `libspasm`, and dispatched directly to `/dev/kfd` user-mode queues (native GFX12 PM4 compute queues + SDMA 7.0 DMA engine). No ROCm, HIP, LLVM, or Vulkan runtime is required.

## Benchmarks

Measured on a single idle AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM) against `llama.cpp` commit `ee4671584` (ROCm/HIP and Vulkan RADV built from the same commit). All runs use `-ngl 99 -fa on -b 2048 -ub 1024`. Throughput is reported in tokens/sec (`t/s`); the fastest backend in each row is bolded.

Models:
- `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
- `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
- `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, 3 reps)

| Model | KV | Depth | SPASM pp | ROCm pp | Vulkan pp | SPASM tg | ROCm tg | Vulkan tg |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | **1231.4** | 1199.5 | 1036.6 | **31.52** | 28.70 | 29.61 |
| Qwen3.8-27B | `f16` | 8K | **1136.3** | 1104.6 | 975.9 | **29.79** | 27.90 | 28.72 |
| Qwen3.8-27B | `f16` | 32K | **929.3** | 875.5 | 811.2 | 26.38 | 25.99 | **26.72** |
| Qwen3.8-27B | `f16` | 64K | **750.7** | 696.1 | 602.1 | 23.03 | 23.71 | **24.46** |
| Qwen3.8-27B | `q8_0` | 0 | 1133.4 | **1164.8** | 1022.0 | **30.95** | 28.26 | 29.40 |
| Qwen3.8-27B | `q8_0` | 8K | 1032.6 | **1082.6** | 944.8 | **29.08** | 27.12 | 28.70 |
| Qwen3.8-27B | `q8_0` | 32K | 823.9 | **862.8** | 783.2 | 25.38 | 24.82 | **27.33** |
| Qwen3.8-27B | `q8_0` | 64K | 635.0 | **675.2** | 632.3 | 21.61 | 21.92 | **25.69** |
| Inkling-2-Mini | `f16` | 0 | **1771.8** | 1753.7 | 1510.6 | **69.98** | 59.89 | 49.17 |
| Inkling-2-Mini | `f16` | 8K | **1601.5** | 1397.5 | 1399.3 | **62.01** | 56.84 | 47.45 |
| Inkling-2-Mini | `f16` | 32K | **1276.9** | 943.4 | 1154.0 | **51.89** | 48.34 | 44.48 |
| Inkling-2-Mini | `f16` | 64K | **1000.2** | 655.7 | 898.1 | 41.64 | **48.53** | 41.03 |
| Inkling-2-Mini | `q8_0` | 0 | **1739.4** | 1704.2 | 1479.5 | **65.87** | 57.84 | 47.96 |
| Inkling-2-Mini | `q8_0` | 8K | **1564.4** | 1362.2 | 1369.9 | **59.24** | 56.01 | 46.37 |
| Inkling-2-Mini | `q8_0` | 32K | **1230.2** | 924.9 | 1130.8 | 50.09 | **51.06** | 44.53 |
| Inkling-2-Mini | `q8_0` | 64K | **945.9** | 642.9 | 896.3 | 40.52 | **48.54** | 42.23 |
| Gemma-4-31B | `f16` | 0 | **1123.7** | 897.7 | 869.3 | **29.48** | 27.37 | 28.42 |
| Gemma-4-31B | `f16` | 8K | **947.2** | 600.9 | 776.8 | **26.56** | 25.45 | 26.40 |
| Gemma-4-31B | `f16` | 32K | **657.6** | 345.6 | 594.7 | 23.16 | 23.32 | **24.30** |
| Gemma-4-31B | `f16` | 64K | 445.6 | 206.7 | **451.5** | 19.70 | 21.30 | **21.99** |
| Gemma-4-31B | `q8_0` | 0 | 804.0 | **883.9** | 844.4 | 27.69 | 26.69 | **27.73** |
| Gemma-4-31B | `q8_0` | 8K | 681.4 | 596.9 | **747.2** | 24.89 | 24.36 | **26.07** |
| Gemma-4-31B | `q8_0` | 32K | 487.7 | 334.8 | **568.4** | 21.59 | 20.05 | **24.41** |
| Gemma-4-31B | `q8_0` | 64K | 343.1 | 210.2 | **427.0** | 18.25 | 16.40 | **22.51** |

### Plain vs. Speculative Decoding (`llama-server`, `-c 65536`, `--temp 0`, `n=256`, 2 reps)

| Model | KV | Mode | Prompt | SPASM tg | ROCm tg | Vulkan tg | Accept (S / R / V) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 354 | **31.12** | 28.33 | 29.33 | - |
| Qwen3.8-27B | `f16` | plain | 11,809 | **28.97** | 27.30 | 28.24 | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 354 | 31.77 | **61.79** | 55.35 | 54.7% / 54.0% / 54.2% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,809 | 20.95 | 38.54 | **43.40** | 40.4% / 30.3% / 34.3% |
| Qwen3.8-27B | `q8_0` | plain | 354 | **30.71** | 28.19 | 29.18 | - |
| Qwen3.8-27B | `q8_0` | plain | 11,809 | 28.36 | 26.81 | **28.38** | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 354 | 31.62 | **64.01** | 61.30 | 54.8% / 57.3% / 54.3% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,809 | 17.37 | 37.64 | **42.67** | 31.1% / 29.9% / 35.0% |
| Inkling-2-Mini | `f16` | plain | 358 | **67.64** | 58.39 | 48.37 | - |
| Inkling-2-Mini | `f16` | plain | 12,765 | **58.12** | 54.93 | 46.08 | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 358 | 31.10 | **92.11** | 62.80 | 0.0% / 73.8% / 59.7% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,765 | 24.74 | **81.95** | 64.57 | 0.0% / 68.4% / 67.6% |
| Inkling-2-Mini | `q8_0` | plain | 358 | **63.95** | 56.74 | 47.09 | - |
| Inkling-2-Mini | `q8_0` | plain | 12,765 | **55.76** | 53.54 | 45.42 | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 358 | 30.48 | **86.37** | 65.82 | 0.2% / 72.6% / 67.9% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,765 | 24.29 | **76.27** | 64.38 | 0.0% / 69.8% / 68.4% |
| Gemma-4-31B | `f16` | plain | 345 | **28.65** | 26.72 | 27.73 | - |
| Gemma-4-31B | `f16` | plain | 13,777 | 24.99 | 24.30 | **25.65** | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 345 | 36.62 | **79.78** | 76.44 | 60.8% / 63.7% / 60.3% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,777 | 22.62 | 56.02 | **64.83** | 51.3% / 55.4% / 54.5% |
| Gemma-4-31B | `q8_0` | plain | 345 | 26.97 | 26.36 | **27.19** | - |
| Gemma-4-31B | `q8_0` | plain | 13,777 | 23.47 | 22.69 | **25.31** | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 345 | 35.78 | **75.85** | 74.92 | 60.8% / 63.7% / 60.3% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,777 | 19.64 | 57.66 | **60.37** | 44.6% / 63.2% / 53.9% |

Notes on speculative decoding gaps identified above:
- **MTP verify batch (`n=7`)**: On both `Qwen3.8-27B` and `Gemma-4-31B`, SPASM matches ROCm/Vulkan on acceptance rate (~54-61%) and greedy output, but small-batch verify dispatch (`nq=7`) is currently much slower than `nq=1` decode.
- **Inkling-2-Mini `DFlash2`**: SPASM currently gets ~0% draft acceptance on the `DFlash2` draft graph (needs investigation; plain Inkling-2-Mini decode and prefill lead both ROCm and Vulkan).

## Repository Layout

- `ggml-spasm.c` - GGML backend plugin (`libggml-spasm.so`), graph executor, op fusion pass, buffer/host-buffer/event management, and kernel dispatchers.
- `kernels/` - 332 hand-written RDNA4 (`.spasm`) compute kernels (GEMV, WMMA GEMM, MoE `MUL_MAT_ID`, FlashAttention, RoPE, norms, activations, SSM/GDN/RWKV/GLA, DeepSeek V4 HC & Lightning Indexer, vision/audio conv/pool/upscale, sorting, training backward/optimizers, and elementwise ops).
- `embed_kernels.py` - Embeds `kernels/*.spasm` into `build/kernels_embed.h` at build time.
- `Makefile` - Builds `build/libggml-spasm.so` and provides `check-kernels` verification.

## Requirements

- Linux with `amdgpu` driver, AMD RDNA4 GPU (`gfx1200` / `gfx1201`), and read/write access to `/dev/kfd`.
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
```

## Supported Features

- **Matrix Multiplication (`MUL_MAT`)**:
  - Weight types: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`.
  - Activation (`src1`) types: `F32`, `F16`, `BF16`.
  - Decode GEMV (`vec` / `q8_1`), tiled native FP32 GEMM (`32x32x16`), and double-buffered XOR-swizzled FP16/BF16 WMMA prefill tiles (`64x64x32`, `64x128x32`, `128x64x32`, `128x128x32`, including `Q2_K` and `Q3_K`).
- **Mixture of Experts (`MUL_MAT_ID`)**:
  - Same full weight and activation (`F32`/`F16`/`BF16`) type coverage as `MUL_MAT`.
  - Decode GEMV (including direct-F32 small-K paths with optional fused expert scale), `grp8` multi-token kernels (including `Q2_K`/`Q3_K`), and expert-grouped FP16 WMMA prefill (`wmma32`, `wmma64` for MXFP4) with cached tile grouping and optional fused `ADD_ID`.
- **FlashAttention (`FLASH_ATTN_EXT`)**:
  - Query (`Q`) types: `F32`, `F16`.
  - KV cache types: `F16`, `BF16`, `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0` (including all mixed K/V pairs), with `SET_ROWS` covering `F32`/`F16`/`BF16` inputs to `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`.
  - Fast WMMA prefill (`128`, `256`, `512`, `576`) and high-GQA (`nr2 >= 4`) multi-Q-head decode (`64`, `128`, `256`, `512`), plus general streaming paths (`flash_attn_gen_vec`, `flash_attn_large_d`) with arbitrary head dimensions (`DK > 576`, `DV > 512`).
  - Supports split-KV, logit softcap, ALiBi, attention sinks, and indexed relative position bias (`has_bias`).
- **Graph Operations & Fusions**:
  - Norms (`RMS_NORM`, `NORM` / LayerNorm, `GROUP_NORM`, `L2_NORM`), RoPE (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`, `VISION` across `F32`/`F16`/`BF16` with YaRN and `freq_factors`), `SOFT_MAX`, `GET_ROWS` (all 28 types), `SET_ROWS`, `ARGSORT` (LDS bitonic for `ne[0] <= 4096`, multi-pass global bitonic for `ne[0] > 4096`), `TOP_K`, `TOP_K_MASK`, `ARANGE`, `SUM`, `SUM_ROWS`, `MEAN`, `ARGMAX`, `COUNT_EQUAL`, `DIAG`, `ROLL`, `SET`, `ACC`, `OUT_PROD`, `CONCAT`, `REPEAT`, `PAD`, `PAD_REFLECT_1D`, `FILL`, `SCALE`, `CLAMP`, `TIMESTEP_EMBEDDING`, `CPY` / `CONT` / `DUP` (`F32`/`F16`/`BF16`/`I32`/`I16`/`I8`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, all same-type quant copies, and general 4D non-contiguous dst permutations).
  - Elementwise, Unary & GLU ops: `ADD`/`SUB`/`MUL`/`DIV` (`F32`/`F16`/`BF16`/`I32` with mixed types and 4D modulo broadcast), `SQR`, `SQRT`, `SIN`, `COS`, `LEAKY_RELU`, all 22 `GGML_UNARY_OP_*` ops (`F32`/`F16`/`BF16`), and all 7 `GGML_GLU_OP_*` ops (`REGLU`, `GEGLU`, `SWIGLU`, `SWIGLU_OAI`, `GEGLU_ERF`, `GEGLU_QUICK`, `SILU` across `F32`/`F16`/`BF16`).
  - Hybrid / SSM / Recurrent / Next-gen LLM ops: `SSM_CONV`, `SSM_SCAN` (Mamba-1 & Mamba-2 with rollback snapshots), `GATED_DELTA_NET` (including `K > 1`, `S_v <= 256`, and replay), `SOLVE_TRI`, `TRI`, `CUMSUM`, `RWKV_WKV6`, `RWKV_WKV7`, `GATED_LINEAR_ATTN`, `DSV4_HC_COMB`, `DSV4_HC_PRE`, `DSV4_HC_POST`, and `LIGHTNING_INDEXER` (all 9 K types).
  - Vision / Multimodal & Audio ops: `IM2COL` (1D/2D, `F32`/`F16`), `IM2COL_3D`, `COL2IM_1D` (`F32`/`F16`/`BF16`), `CONV_2D`, `CONV_2D_DW` (WHCN & CWHN), `CONV_3D`, `CONV_TRANSPOSE_1D`, `CONV_TRANSPOSE_2D`, `POOL_1D`, `POOL_2D`, and `UPSCALE` (`NEAREST`, `BILINEAR`, `BICUBIC`, `ANTIALIAS`, `ALIGN_CORNERS`).
  - Training backward pass & optimizers: `GET_ROWS_BACK`, `REPEAT_BACK`, `RMS_NORM_BACK`, `ROPE_BACK`, `SILU_BACK`, `SOFT_MAX_BACK`, `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`, and `OPT_STEP_SGD`.
  - Decode graph fusions: `TOPK_MOE`, `ADD + [MUL] + RMS_NORM + MUL`, `RMS_NORM + [SCALE/MUL] + ROPE/MROPE + SET_ROWS`, `SSM_CONV + SILU`, `UNARY + MUL + [ADD]`, `ADD + SOFTPLUS + MUL`, `MUL + ADD_N`, `MUL_MAT + ADD`, and `MUL_MAT_ID + ADD_ID`.
  - Wave-scheduling `graph_optimize` pass that groups independent compute chains for concurrent `SPASM_DISPATCH_NO_BARRIER` execution while keeping fusion chains intact.
- **Backend Capabilities**:
  - Pinned GPU-mapped GTT host buffers (`SPASM<N>_Host`) with 256-byte aligned fallback, `mmap_support`, and dynamic batch-size `offload_op` (`GGML_OP_OFFLOAD_MIN_BATCH`).
  - Async transfer hooks (`set_tensor_async`, `get_tensor_async`, `set_tensor_2d_async`, `get_tensor_2d_async`, `cpy_tensor_async`) backed by hardware SDMA 7.0 and a coherent GTT staging ring.
  - GPU-side timeline events (`event_new`, `event_free`, `event_record`, `event_wait`, `event_synchronize`) using PM4 `RELEASE_MEM`/`WAIT_REG_MEM` and SDMA `POLL_REGMEM`/`FENCE` without host stalls.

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
