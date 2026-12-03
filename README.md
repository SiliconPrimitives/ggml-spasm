# ggml-spasm

A dynamically loadable GGML GPU backend for AMD RDNA4 (`gfx1200` / `gfx1201`) built directly on [spasm](../spasm).

All compute kernels are written in RDNA4 assembly (`.spasm`), assembled at runtime via `libspasm`, and dispatched directly to `/dev/kfd` user-mode queues (native GFX12 PM4 compute queues + SDMA 7.0 DMA engine). No ROCm, HIP, LLVM, or Vulkan runtime is required.

## Benchmarks

Measured on a single idle AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM) against `llama.cpp` commit `ee4671584` (ROCm/HIP and Vulkan RADV built from the same commit). All runs use `-ngl 99 -fa on -b 2048 -ub 1024`. Throughput is reported in tokens/sec (`t/s`); the fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`.

Models:
- `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
- `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
- `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, 3 reps)

| Model | KV | Depth | SPASM pp | ROCm pp | Vulkan pp | vs Best pp | SPASM tg | ROCm tg | Vulkan tg | vs Best tg |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | **`1229.4`** | 1199.5 | 1036.6 | +2.5% | **`31.61`** | 28.70 | 29.61 | +6.8% |
| Qwen3.8-27B | `f16` | 8K | **`1143.2`** | 1104.6 | 975.9 | +3.5% | **`30.51`** | 27.90 | 28.72 | +6.2% |
| Qwen3.8-27B | `f16` | 32K | **`944.2`** | 875.5 | 811.2 | +7.8% | **`27.80`** | 25.99 | 26.72 | +4.0% |
| Qwen3.8-27B | `f16` | 64K | **`776.9`** | 696.1 | 602.1 | +11.6% | **`25.25`** | 23.71 | 24.46 | +3.2% |
| Qwen3.8-27B | `q8_0` | 0 | **`1206.9`** | 1164.8 | 1022.0 | +3.6% | **`31.23`** | 28.26 | 29.40 | +6.2% |
| Qwen3.8-27B | `q8_0` | 8K | **`1115.9`** | 1082.6 | 944.8 | +3.1% | **`30.40`** | 27.12 | 28.70 | +5.9% |
| Qwen3.8-27B | `q8_0` | 32K | **`914.5`** | 862.8 | 783.2 | +6.0% | **`28.96`** | 24.82 | 27.33 | +6.0% |
| Qwen3.8-27B | `q8_0` | 64K | **`733.6`** | 675.2 | 632.3 | +8.6% | **`26.39`** | 21.92 | 25.69 | +2.7% |
| Inkling-2-Mini | `f16` | 0 | **`2122.4`** | 1753.7 | 1510.6 | +21.0% | **`70.12`** | 59.89 | 49.17 | +17.1% |
| Inkling-2-Mini | `f16` | 8K | **`1890.2`** | 1397.5 | 1399.3 | +35.1% | **`64.94`** | 56.84 | 47.45 | +14.3% |
| Inkling-2-Mini | `f16` | 32K | **`1457.5`** | 943.4 | 1154.0 | +26.3% | **`59.07`** | 48.34 | 44.48 | +22.2% |
| Inkling-2-Mini | `f16` | 64K | **`1110.3`** | 655.7 | 898.1 | +23.6% | **`53.51`** | 48.53 | 41.03 | +10.3% |
| Inkling-2-Mini | `q8_0` | 0 | **`2100.1`** | 1704.2 | 1479.5 | +23.2% | **`68.93`** | 57.84 | 47.96 | +19.2% |
| Inkling-2-Mini | `q8_0` | 8K | **`1848.5`** | 1362.2 | 1369.9 | +34.9% | **`65.29`** | 56.01 | 46.37 | +16.6% |
| Inkling-2-Mini | `q8_0` | 32K | **`1429.3`** | 924.9 | 1130.8 | +26.4% | **`61.18`** | 51.06 | 44.53 | +19.8% |
| Inkling-2-Mini | `q8_0` | 64K | **`1085.2`** | 642.9 | 896.3 | +21.1% | **`55.38`** | 48.54 | 42.23 | +14.1% |
| Gemma-4-31B | `f16` | 0 | **`1104.9`** | 897.7 | 869.3 | +23.1% | **`29.64`** | 27.37 | 28.42 | +4.3% |
| Gemma-4-31B | `f16` | 8K | **`975.8`** | 600.9 | 776.8 | +25.6% | **`27.51`** | 25.45 | 26.40 | +4.2% |
| Gemma-4-31B | `f16` | 32K | **`725.3`** | 345.6 | 594.7 | +22.0% | **`25.27`** | 23.32 | 24.30 | +4.0% |
| Gemma-4-31B | `f16` | 64K | **`504.1`** | 206.7 | 451.5 | +11.7% | **`22.82`** | 21.30 | 21.99 | +3.8% |
| Gemma-4-31B | `q8_0` | 0 | **`1076.3`** | 883.9 | 844.4 | +21.8% | **`28.84`** | 26.69 | 27.73 | +4.0% |
| Gemma-4-31B | `q8_0` | 8K | **`947.3`** | 596.9 | 747.2 | +26.8% | **`27.42`** | 24.36 | 26.07 | +5.2% |
| Gemma-4-31B | `q8_0` | 32K | **`707.9`** | 334.8 | 568.4 | +24.5% | **`26.04`** | 20.05 | 24.41 | +6.7% |
| Gemma-4-31B | `q8_0` | 64K | **`509.5`** | 210.2 | 427.0 | +19.3% | **`24.43`** | 16.40 | 22.51 | +8.5% |

### Plain vs. Speculative Decoding (`llama-server`, `-c 65536`, `--temp 0`, `n=256`, 2 reps)

| Model | KV | Mode | Prompt | SPASM tg | ROCm tg | Vulkan tg | vs Best | Accept (S / R / V) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 354 | **`31.45`** | 28.33 | 29.33 | +7.2% | - |
| Qwen3.8-27B | `f16` | plain | 11,809 | **`29.65`** | 27.30 | 28.24 | +5.0% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 354 | **`67.95`** | 61.79 | 55.35 | +10.0% | 54.5% / 54.0% / 54.2% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,809 | **`53.24`** | 38.54 | 43.40 | +22.7% | 41.2% / 30.3% / 34.3% |
| Qwen3.8-27B | `q8_0` | plain | 354 | **`30.81`** | 28.19 | 29.18 | +5.6% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,809 | **`29.80`** | 26.81 | 28.38 | +5.0% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 354 | **`65.40`** | 64.01 | 61.30 | +2.2% | 52.9% / 57.3% / 54.3% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,809 | **`51.51`** | 37.64 | 42.67 | +20.7% | 40.0% / 29.9% / 35.0% |
| Inkling-2-Mini | `f16` | plain | 358 | **`68.48`** | 58.39 | 48.37 | +17.3% | - |
| Inkling-2-Mini | `f16` | plain | 12,765 | **`63.00`** | 54.93 | 46.08 | +14.7% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 358 | **`92.19`** | 92.11 | 62.80 | +0.1% | 64.1% / 73.8% / 59.7% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,765 | **`88.33`** | 81.95 | 64.57 | +7.8% | 66.2% / 68.4% / 67.6% |
| Inkling-2-Mini | `q8_0` | plain | 358 | **`67.04`** | 56.74 | 47.09 | +18.2% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,765 | **`63.78`** | 53.54 | 45.42 | +19.1% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 358 | **`90.93`** | 86.37 | 65.82 | +5.3% | 63.4% / 72.6% / 67.9% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,765 | **`91.68`** | 76.27 | 64.38 | +20.2% | 68.7% / 69.8% / 68.4% |
| Gemma-4-31B | `f16` | plain | 345 | **`29.04`** | 26.72 | 27.73 | +4.7% | - |
| Gemma-4-31B | `f16` | plain | 13,777 | **`26.89`** | 24.30 | 25.65 | +4.8% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 345 | **`95.96`** | 79.78 | 76.44 | +20.3% | 60.2% / 63.7% / 60.3% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,777 | **`78.13`** | 56.02 | 64.83 | +20.5% | 52.8% / 55.4% / 54.5% |
| Gemma-4-31B | `q8_0` | plain | 345 | **`28.35`** | 26.36 | 27.19 | +4.3% | - |
| Gemma-4-31B | `q8_0` | plain | 13,777 | **`27.02`** | 22.69 | 25.31 | +6.8% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 345 | **`94.45`** | 75.85 | 74.92 | +24.5% | 60.8% / 63.7% / 60.3% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,777 | **`79.71`** | 57.66 | 60.37 | +32.0% | 55.5% / 63.2% / 53.9% |

## Repository Layout

- `ggml-spasm.c` - GGML backend plugin (`libggml-spasm.so`), graph executor, op fusion pass, buffer/host-buffer/event management, and kernel dispatchers.
- `kernels/` - 342 hand-written RDNA4 (`.spasm`) compute kernels (GEMV, WMMA GEMM, MoE `MUL_MAT_ID`, FlashAttention, FWHT Hadamard rotation, RoPE, norms, activations, SSM/GDN/RWKV/GLA, DeepSeek V4 HC & Lightning Indexer, vision/audio conv/pool/upscale, sorting, training backward/optimizers, and elementwise ops).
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
  - Decode GEMV (`vec` / `q8_1`), 16x16x16 INT8 WMMA small-batch `Q4_K`/`Q5_K`/`IQ4_XS` (`_mc`), tiled native FP32 GEMM (`32x32x16`), and double-buffered XOR-swizzled FP16/BF16 WMMA prefill tiles (`64x64x32`, `64x128x32`, `128x64x32`, `128x128x32`, including `Q2_K` and `Q3_K`).
- **Mixture of Experts (`MUL_MAT_ID`)**:
  - Same full weight and activation (`F32`/`F16`/`BF16`) type coverage as `MUL_MAT`.
  - Decode GEMV (including direct-F32 small-K paths with optional fused expert scale), `grp8` multi-token kernels (including `Q2_K`/`Q3_K`), and expert-grouped FP16 WMMA prefill (`wmma32`, `wmma64` for `MXFP4` and `NVFP4`) with cached tile grouping, optional fused `ADD_ID`, and fused per-expert `src[3]` scale.
- **FlashAttention (`FLASH_ATTN_EXT`)**:
  - Query (`Q`) types: `F32`, `F16`.
  - KV cache types: `F16`, `BF16`, `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0` (including all mixed K/V pairs), with `SET_ROWS` covering `F32`/`F16`/`BF16` inputs to `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`.
  - Fast WMMA prefill (`128`, `256`, `512`, `576`) with zero-LDS K (`global_load_b128`) and RDNA4 hardware-transposed V (`global_load_tr_b128`) in `256`/`512`, one-shot `Q8_0 -> F16` scratch KV dequant, GQA + query-token-folded WMMA split-KV decode/verify (`256`, `512`, with `global_load_tr_b128` F16 V) and high-GQA (`nr2 >= 4`) multi-Q-head decode (`64`, `128`, `256`, `512`), plus general streaming paths (`flash_attn_gen_vec`, `flash_attn_large_d`) with arbitrary head dimensions (`DK > 576`, `DV > 512`).
  - Supports split-KV, logit softcap, ALiBi, attention sinks, and indexed relative position bias (`has_bias`).
- **Graph Operations & Fusions**:
  - Norms (`RMS_NORM`, `NORM` / LayerNorm, `GROUP_NORM`, `L2_NORM`), RoPE (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`, `VISION` across `F32`/`F16`/`BF16` with YaRN and `freq_factors`), `SOFT_MAX`, `GET_ROWS` (all 28 types), `SET_ROWS`, `ARGSORT` (LDS bitonic for `ne[0] <= 4096`, multi-pass global bitonic for `ne[0] > 4096`), `TOP_K`, `TOP_K_MASK`, `ARANGE`, `SUM`, `SUM_ROWS`, `MEAN`, `ARGMAX`, `COUNT_EQUAL`, `DIAG`, `ROLL`, `SET`, `ACC`, `OUT_PROD`, `CONCAT`, `REPEAT`, `PAD`, `PAD_REFLECT_1D`, `FILL`, `SCALE`, `CLAMP`, `TIMESTEP_EMBEDDING`, `CPY` / `CONT` / `DUP` (`F32`/`F16`/`BF16`/`I32`/`I16`/`I8`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, all same-type quant copies, and general 4D non-contiguous dst permutations).
  - Elementwise, Unary & GLU ops: `ADD`/`SUB`/`MUL`/`DIV` (`F32`/`F16`/`BF16`/`I32` with mixed types and 4D modulo broadcast), `SQR`, `SQRT`, `SIN`, `COS`, `LEAKY_RELU`, all 22 `GGML_UNARY_OP_*` ops (`F32`/`F16`/`BF16`), and all 7 `GGML_GLU_OP_*` ops (`REGLU`, `GEGLU`, `SWIGLU`, `SWIGLU_OAI`, `GEGLU_ERF`, `GEGLU_QUICK`, `SILU` across `F32`/`F16`/`BF16`).
  - Hybrid / SSM / Recurrent / Next-gen LLM ops: `SSM_CONV`, `SSM_SCAN` (Mamba-1 & Mamba-2 with rollback snapshots), `GATED_DELTA_NET` (including `K > 1`, `S_v <= 256`, and replay), `SOLVE_TRI`, `TRI`, `CUMSUM`, `RWKV_WKV6`, `RWKV_WKV7`, `GATED_LINEAR_ATTN`, `DSV4_HC_COMB`, `DSV4_HC_PRE`, `DSV4_HC_POST`, and `LIGHTNING_INDEXER` (all 9 K types).
  - Vision / Multimodal & Audio ops: `IM2COL` (1D/2D, `F32`/`F16`), `IM2COL_3D`, `COL2IM_1D` (`F32`/`F16`/`BF16`), `CONV_2D`, `CONV_2D_DW` (WHCN & CWHN), `CONV_3D`, `CONV_TRANSPOSE_1D`, `CONV_TRANSPOSE_2D`, `POOL_1D`, `POOL_2D`, and `UPSCALE` (`NEAREST`, `BILINEAR`, `BICUBIC`, `ANTIALIAS`, `ALIGN_CORNERS`).
  - Training backward pass & optimizers: `GET_ROWS_BACK`, `REPEAT_BACK`, `RMS_NORM_BACK`, `ROPE_BACK`, `SILU_BACK`, `SOFT_MAX_BACK`, `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`, and `OPT_STEP_SGD`.
  - Decode graph fusions: `TOPK_MOE`, `ADD + [MUL] + RMS_NORM + MUL`, `RMS_NORM + [SCALE/MUL] + ROPE/MROPE + SET_ROWS`, `FWHT` Hadamard KV rotation (`GGML_HINT_SRC0_IS_HADAMARD`) + fused `FWHT + SET_ROWS q8_0`, `SSM_CONV + SILU`, `UNARY + MUL + [ADD]`, `ADD + SOFTPLUS + MUL`, `MUL + ADD_N`, `MUL_MAT + ADD`, and `MUL_MAT_ID + ADD_ID`.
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
