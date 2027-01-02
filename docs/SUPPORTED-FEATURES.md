# Supported Features

Source-verified summary of supported hardware targets, data types, GGML operators, graph fusions, and runtime capabilities in `ggml-spasm`.

## Supported Architectures

`ggml-spasm` ships a unified portable kernel library written in `.spcl` (`kernels/common/`, 216 files) with an explicit handover to hand-tuned `.spasm` assembly (`kernels/amd/rdna/`, 234 files) where architecture-specific matrix/memory instructions provide additional performance.

| Target | ISA / Execution Path | Kernel Layer | Transport & Memory |
| --- | --- | --- | --- |
| **AMD RDNA 4** (`gfx1200`, `gfx1201`) | Wave32 + FP16/BF16/INT8 WMMA | Hand-tuned `.spasm` + portable `.spcl` | Native `/dev/kfd` GFX12 PM4 queue (or HSA AQL), SDMA async transfers, 16-slot PM4 graph replay |
| **AMD RDNA 3.5** (`gfx1150`–`gfx1153`) | Wave32/Wave64 + FP16/BF16/INT8 WMMA | Hand-tuned `.spasm` + portable `.spcl` | Native `/dev/kfd` GFX11.5 PM4 queue (or HSA AQL), GPU-cached GTT unified memory, 16-slot PM4 graph replay |
| **AMD GCN 5 / Vega** (`gfx90c`) | Wave64 + 2×-rate packed FP16×2 (`hfma2`) | Pure `.spcl` (Wave64 GEMM/GEMV, grouped MoE, `F16`/`Q8_0` FA) | Native `/dev/kfd` GFX9 PM4 queue, GPU-cached GTT unified memory |
| **NVIDIA Turing** (`sm75`) | Warp32 + INT8 `IDP4A` (`dp4a`) | Pure `.spcl` (2D-tiled `Q4_K`/`Q6_K`/`Q8_0` GEMM, grouped MoE, `F16`/`Q8_0` FA) | Clean-room `/dev/nvidia*` user-mode channels & DMA (no CUDA/PTX/NVRTC) |
| **x86-64 CPU** (`AVX2`, `AVX-512` + `VNNI`) | 8/16-wide SIMD + `vpdpbusd` | Pure `.spcl` JIT (grouped `Q8_K`/`Q8_1` MoE & `MUL_MAT`) | Direct host memory, zero external runtime |

## Matrix Multiplication (`MUL_MAT`)

- **Weight (`src0`) types (28):** `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`.
- **Activation (`src1`) types:** `F32`, `F16`, `BF16`.
- **RDNA 4 & RDNA 3.5 fast paths:**
  - Decode GEMV (`vec` / `q8_1`, including native RDNA 3.5 Wave64 1-row/wave `F32`/`F16`/`BF16`/`Q8_0`/`Q5_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` and multi-column `Q8_1` `Q8_0`/`Q4_K`).
  - Small-batch 16×16×16 INT8 WMMA (`_mc` on RDNA 4) and 8-wave LDS-shared-X multi-column `v_dot4` (`_v8` on RDNA 3.5).
  - Tiled native FP32 GEMM (`32×32×16`) and double-buffered XOR-swizzled FP16/BF16 WMMA prefill tiles (`64×64×32`, `64×128×32`, `128×64×32`, `128×128×32`, including `Q2_K`, `Q3_K`, and `K%16` `F16`/`BF16` tails).
  - Zero-scratch on-the-fly BF16 WMMA prefill for `IQ1_M` / `IQ2_*` / `IQ3_*` and optional load-time `T16` weight repacking (`SPASM_REPACK`).
- **GCN 5 (`gfx90c`) fast paths:**
  - Direct-F32 register-resident Wave64 GEMV (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`) and 2×-rate packed FP16×2 (`hfma2`) `64×64` / `128×64` tiled GEMM (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`), plus general `Q8_1` / `mm_basic` fallback for all other types.
- **NVIDIA Turing (`sm75`) & x86-64 CPU fast paths:**
  - Warp32 `IDP4A` `64×64` 2D-tiled GEMM (`Q4_K`, `Q6_K`, `Q8_0`), multi-column `Q8_1`/`Q8_K` GEMV, and AVX-512 VNNI / AVX2 tiled `Q8_K`/`Q8_1` kernels, with general fallback covering all 28 weight types.

## Mixture of Experts (`MUL_MAT_ID`)

- Same full 28 weight types and `F32`/`F16`/`BF16` activation coverage as `MUL_MAT`, plus optional per-expert `src[3]` scaling and fused `ADD_ID`.
- **RDNA 4 & RDNA 3.5:** Decode GEMV (direct-F32 small-`K` and native RDNA 3.5 Wave64 `Q8_0`/`Q6_K`/`IQ4_XS`/`Q2_K`), `grp8` multi-token kernels, and expert-grouped FP16/BF16/INT8 WMMA prefill (`wmma32`, `wmma64` for `MXFP4`/`NVFP4`/`IQ1_M`/`IQ2_*`/`IQ3_*`) with cached `moe_group_ids` tile grouping and optional fused MoE `gate+up+SwiGLU`.
- **GCN 5 (`gfx90c`):** Direct-F32 Wave64 decode GEMV (`mmi_f32_w64_gemv`) and expert-grouped packed-FP16×2 `64×32` prefill (`mmi_fp16x2_w64_64x32`) with cached `moe_group_ids` tiles and dynamic `n_cols` skipping (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `MXFP4`, `NVFP4`).
- **NVIDIA Turing (`sm75`):** Expert-grouped Warp32 INT8 `IDP4A` `64×32` prefill (`mmi_q8_1_w32_grp`) with cached `moe_group_ids` tiles and cached `Q8_1` activations across `gate → up → down` (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `MXFP4`, `NVFP4`), plus cached-`Q8_1` decode GEMV.
- **x86-64 CPU:** Synchronous host-grouped expert tiling (`1..8` cols/tile) with cached `Q8_K`/`Q8_1` activations.

## FlashAttention (`FLASH_ATTN_EXT`)

- **Query (`Q`) types:** `F32`, `F16`.
- **KV cache types (11):** `F16`, `BF16`, `F32`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0` (including mixed K/V pairs).
- **Capabilities:** Split-KV parallel reduction, sparse-KV index compaction + gather WMMA (`n_kv_max`), logit softcap, ALiBi, attention sinks, indexed relative position bias (`has_bias`), and arbitrary head dimensions (`DK > 576`, `DV > 512` via streaming paths).
- **Architecture fast paths:**
  - **RDNA 4 & RDNA 3.5:** WMMA prefill (`D <= 128`, `256`, `512`, `576`) with zero-LDS K (`global_load_b128`), RDNA 4 hardware-transposed V (`global_load_tr_b128`), zero-scratch on-the-fly `Q4_0`/`Q8_0` WMMA prefill, GQA + query-token-folded WMMA split-KV decode/verify (`256`/`512` across `F16`/`Q8_0`/`Q4_0`), native RDNA 3.5 Wave64 sub-group `b128` split-KV GQA decode (`gqa2`/`gqa3`/`gqa4`/`gqa6`), and high-GQA (`nr2 >= 4`) multi-Q-head decode (`64`/`128`/`256`/`512`).
  - **GCN 5 (`gfx90c`) & NVIDIA Turing (`sm75`):** Dedicated `F16` & `Q8_0` KV FlashAttention-2 prefill (`fa_w32_prefill_f16`, `D <= 256`, packed `HFMA2`) and split-KV decode (`fa_w64_decode_f16`, `D = 64/128/256`, Wave64 on `gfx90c` / 4-warp CTA on `sm75`), including indexed relative position bias (`has_bias`), plus portable streaming `fa_gen` fallback for all other KV types/dimensions.
  - **x86-64 CPU:** Portable `fa_gen` covering all 11 KV types, split-KV, softcap, ALiBi, sinks, and arbitrary head sizes.

## Graph Operators

- **Views & Structural:** `NONE`, `RESHAPE`, `VIEW`, `PERMUTE`, `TRANSPOSE`, `CPY`, `CONT`, `DUP` (`F32`/`F16`/`BF16`/`I32`/`I16`/`I8`, float↔`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`, all same-type quant copies, 32×32 LDS-tiled 2D transpose, general 4D non-contiguous dst permutations), `CONCAT`, `REPEAT`, `PAD`, `PAD_REFLECT_1D`, `FILL`, `ROLL`, `DIAG`, `SET`, `ACC`, `ARANGE`.
- **Elementwise, Unary & GLU:**
  - Binary: `ADD`, `SUB`, `MUL`, `DIV` (`F32`/`F16`/`BF16`/`I32` with mixed float types and 4D modulo broadcast), `ADD_ID`, `OUT_PROD`, `SCALE`, `CLAMP`.
  - Standalone math: `SQR`, `SQRT`, `LOG`, `SIN`, `COS`, `LEAKY_RELU`.
  - All **22** `GGML_UNARY_OP_*` ops (`ABS`, `SGN`, `NEG`, `STEP`, `TANH`, `ELU`, `RELU`, `SIGMOID`, `GELU`, `GELU_QUICK`, `SILU`, `HARDSWISH`, `HARDSIGMOID`, `EXP`, `GELU_ERF`, `XIELU`, `FLOOR`, `CEIL`, `ROUND`, `TRUNC`, `EXPM1`, `SOFTPLUS`) across `F32`/`F16`/`BF16`.
  - All **7** `GGML_GLU_OP_*` ops (`REGLU`, `GEGLU`, `SWIGLU`, `SWIGLU_OAI`, `GEGLU_ERF`, `GEGLU_QUICK`, `SILU` across `F32`/`F16`/`BF16`).
- **Norms, RoPE, Softmax & Indexing:**
  - `RMS_NORM`, `NORM` (LayerNorm), `GROUP_NORM`, `L2_NORM`.
  - `ROPE` (`NORMAL`, `NEOX`, `MROPE`, `IMROPE`, `VISION` across `F32`/`F16`/`BF16` with YaRN and `freq_factors`).
  - `SOFT_MAX` (with mask, ALiBi, sinks), `GET_ROWS` (all 28 weight types + `I32`), `SET_ROWS` (`F32`/`F16`/`BF16` → `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`).
  - `SUM`, `SUM_ROWS`, `MEAN`, `ARGMAX`, `COUNT_EQUAL`, `ARGSORT` (LDS bitonic for `ne[0] <= 4096`, multi-pass global bitonic up to `2^26`), `TOP_K` (4-pass MSB radix select), `TOP_K_MASK`, `TIMESTEP_EMBEDDING`.
- **Hybrid, Recurrent & Sparse-Attention Ops:**
  - `SSM_CONV` (decode + tiled prefill), `SSM_SCAN` (Mamba-1 & Mamba-2 with rollback snapshots), `GATED_DELTA_NET` (standard GDN & KDA, `K >= 1` snapshots, `S_v <= 256`, pending-token replay, RDNA tiled prefill, and Wave64 register-resident `D=128`), `SOLVE_TRI`, `TRI`, `CUMSUM`.
  - `RWKV_WKV6`, `RWKV_WKV7`, `GATED_LINEAR_ATTN`.
  - `DSV4_HC_COMB`, `DSV4_HC_PRE`, `DSV4_HC_POST`, `LIGHTNING_INDEXER` (all 9 K types: `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`IQ4_NL`, plus tiled FP16 WMMA and compact shadow cache for indexed K).
- **Vision, Multimodal & Audio:**
  - `IM2COL` (1D & 2D, `F32`/`F16`), `IM2COL_3D`, `COL2IM_1D` (`F32`/`F16`/`BF16`), `CONV_2D`, `CONV_2D_DW` (WHCN & CWHN), `CONV_3D`, `CONV_TRANSPOSE_1D`, `CONV_TRANSPOSE_2D`, `POOL_1D`, `POOL_2D` (`MAX` & `AVG`), `UPSCALE` (`NEAREST`, `BILINEAR`, `BICUBIC`, `ANTIALIAS`, `ALIGN_CORNERS`).
- **Training Backward Pass & Optimizers:**
  - `GET_ROWS_BACK`, `REPEAT_BACK`, `RMS_NORM_BACK`, `ROPE_BACK`, `SILU_BACK`, `SOFT_MAX_BACK`, `CROSS_ENTROPY_LOSS`, `CROSS_ENTROPY_LOSS_BACK`, `OPT_STEP_ADAMW`, `OPT_STEP_SGD`.

## Graph Fusions & Scheduling

- **Norm, RoPE & KV Cache:** `RMS_NORM + MUL` (1D/2D gamma), `RMS_NORM + SCALE`, `ADD + [MUL] + RMS_NORM + MUL`, `RMS_NORM + ADD + RMS_NORM + MUL`, `RMS_NORM + [SCALE/MUL] + ROPE/MROPE + SET_ROWS`, `ROPE + SET_ROWS`, `FWHT` Hadamard rotation (`GGML_HINT_SRC0_IS_HADAMARD`) + fused `FWHT + SET_ROWS q8_0`.
- **MoE & Matmul:** `TOPK_MOE` (pre-softmax, post-softmax, and sigmoid+bias variants), `MUL_MAT + ADD`, `MUL_MAT_ID + ADD_ID`, `MUL_MAT_ID + MUL`, `MUL + ADD_N` / `ADD` chains, `UNARY + MUL + [ADD]`, `SCALE + SILU + Q8_1`, logit softcap, and optional fused dense/MoE `gate+up+SwiGLU`.
- **SSM, Hybrid & Sparse Attention:** `SSM_CONV + SILU` (decode & tiled prefill), fused `Q/K/V` conv-state + `SSM_CONV` + `SiLU`, `GATED_DELTA_NET` gate (`ADD + SOFTPLUS + MUL`) and fused `GDN + CPY`, `FA` output gating, `TOP_K_MASK + FLASH_ATTN_EXT`, `GET_ROWS + LIGHTNING_INDEXER`, `SIGMOID + [SCALE] + DSV4_HC_POST`, and Inkling-2 fused conv / ctrl / rel-bias / L2-norm-clip / SITU ops.
- **Wave Scheduling:** `graph_optimize` reorders independent compute chains for concurrent `SPASM_DISPATCH_NO_BARRIER` execution without breaking fusion patterns.

## Runtime & Backend Capabilities

- **Memory & Host Buffers:** Pinned GPU-mapped host buffers (`SPASM<N>_Host`) with 256-byte aligned fallback, `mmap` support, GPU-cached GTT unified memory on APUs, and dynamic batch-size `offload_op` (`GGML_OP_OFFLOAD_MIN_BATCH`).
- **Async Transfers & Events:** `set_tensor_async`, `get_tensor_async`, `set_tensor_2d_async`, `get_tensor_2d_async`, and `cpy_tensor_async` (SDMA engine + coherent staging ring on AMD GPUs; DMA copy engine on NVIDIA), plus GPU-side timeline events (`event_new`/`event_record`/`event_wait`/`event_synchronize`) without host stalls.
- **Graph Replay:** 16-slot captured PM4 command-buffer replay cache on RDNA 3.5 / RDNA 4 (`SPASM_GRAPH_REPLAY`).
