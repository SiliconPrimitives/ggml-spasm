# RDNA 4 (`gfx1201`) Optimization Ideas

Concise, actionable summary of decode optimization opportunities identified from the [RDNA 4 memory-bandwidth roofline](BENCHMARKS-RDNA4.md#theoretical-decode-roofline) (`640.0 GB/s` GDDR6 pin peak) and RDNA 3.5 (`gfx1150`) profiling/optimizations.

---

## Already Shared Automatically on RDNA 4 (Just Re-Benchmark!)

The following optimizations just landed as native `gfx1201` kernels and graph fusions in `ggml-spasm.c`, so RDNA 4 gets them out of the box—expect large immediate wins on `Inkling-2-Mini` and `Qwen4-35B-A3B`:

1. **Multi-WG Parallel `TOP_K` (`kernels/top_k_mwg_{hist,scan,filter,finish}.spasm`)**
   - Replaces single-WG `top_k_radix_f32` (which left **63 of 64 CUs idle** on RDNA 4 during single-row QSA decode `ne0 = 16K–32K, k = 512..2051`) with a 32-WG parallel 11-bit histogram + prefix scan + parallel filter + 3× 7-bit finish.
   - Expected RDNA 4 impact: ~10–15× speedup on `TOP_K` in `Qwen4-35B-A3B` 32K–128K decode (already 6.3× faster on 16-CU RDNA 3.5).

2. **Inkling-2-Mini Interleaved Graph Fusions (`-1,850` dispatches/token: `5,466 → 3,616`)**
   - `Inkling-2-Mini` was only **`43.8%–46.8%`** of `Theo tg` at `d=0` on RDNA 4 (`68.9–73.6 t/s` vs `157.1 t/s` = `6.4 ms` theoretical vs `13.6 ms` actual) largely because its 48 looped layers emit **`5,466` dispatches (`~3,700` serial barriers)** per token.
   - Four new `gfx1201` fusions (`l2_norm_clip_f32`, `inkling_conv_f32`, `inkling_ctrl_f32`, `situ_f32`) cut `1,850` dispatches/token (33.8% reduction):
     - `clip()`: `144/144` `[MUL ->] L2_NORM -> SCALE` → 1 dispatch (`-240`).
     - `convolve()`: `192/192` `CONCAT + CPY(state) + SSM_CONV + [4× dyn taps] + ADD + SCALE [+ ADD(res)]` → 1 dispatch (`-1,136`).
     - `control()` tail: `(cur - tanh(f)*cur) + tanh(g)*msg` → 1 dispatch (`-200..480`).
     - `SITU`: `48/48` 9-op MoE activation (`4×SCALE + 2×TANH + SIGMOID + 2×MUL`) → 1 dispatch (`-384`).
   - Expected RDNA 4 impact: **+20–35% decode speedup** on `Inkling-2-Mini` (`d=0..64K`) because barrier latency is a much larger share of a `13.6 ms` token on 640 GB/s GDDR6 than on 89.5 GB/s LPDDR5X.

3. **Overlapped `fast_q8_0` K+V Load Path in `flash_attn_gqa8_vec_512.spasm`**
   - Issues all 4 `Q8_0` K/V loads back-to-back and overlaps V load latency behind K dequant via `s_wait_loadcnt 2` (was previously serialized with two `s_wait_loadcnt 0` stalls).

4. **Fused `SCALE + SILU -> Q8_1` (`kernels/scale_silu_q8_1.spasm`)**
   - Replaces separate `SCALE + SILU + quantize_q8_1` with a single `gfx1201` dispatch (`-30` dispatches/token on `Qwen4-35B-A3B` base decode, `-60` with MTP).

5. **Inkling-2-Mini `mix()` Depth-Attention Fusion (`kernels/inkling_mix_f32.spasm`) & Fused `SITU -> Q8_1` (`kernels/situ_f32.spasm`)**
   - Fuses **100% (`113/113`)** of Inkling-2-Mini's `mix()` depth-attention calls (`SOFT_MAX: 113 → 0`, `REPEAT: 120 → 1`, `CONT` time `-52%`), handling all 3 BFS entry orders (`REPEAT`, `CONT`, `MUL_MAT`), broadcast `REPEAT(weight)`, and safe in-place execution.
   - `situ_f32.spasm` now emits fused SoA `Q8_1` directly into `q8_1_glu_scratch_va` (`-48` `quantize_q8_1` dispatches/token).
   - Delivered `+5.1%–7.0%` prefill and `+1%–4%` decode / `DFlash2` on RDNA 3.5; expected an even larger relative decode boost on RDNA 4 (`640 GB/s`) where dispatch/barrier overhead dominates short token times.

6. **Single-Pass Register-Cached Fused `RMS_NORM` / `RoPE` / `SET_ROWS` & Vectorized `b128` Elementwise / `GLU`**
   - `add_rms_norm_mul_f32.spasm`: single-pass register-cached fast paths (`ne00 <= 4096` and `<= 8192` + DPP), eliminating the redundant second DRAM read of `add_out` (`6× → 4×` DRAM traffic).
   - `rms_norm_mul_f32_w32.spasm` (new) & `rms_norm_f32_w32.spasm`: 4-row independent-Wave32 zero-LDS single-pass paths for `ne00 == 128 / 256 / 512` (eliminating 50–87.5% idle lanes and LDS barriers on Q/K/V norms).
   - `rms_norm_mul_rope_f32.spasm`, `rope_set_rows_f16.spasm`, `rope_set_rows_q8_0.spasm`: single-pass register-cached coalesced fast paths (`ne0 in {128, 256, 512}`, `n_dims == 0` or NEOX `{64, 128, 256}`) plus skipping `pass_loop` when `n_offs == 0 && n_dims == ne0`.
   - `binop_vec_f32.spasm` (`ADD`/`SUB`/`MUL`/`SCALE`), `binop_bcast0_vec_f32.spasm` (dim0-broadcast `ADD`/`SUB`/`MUL`), and `glu_vec_f32.spasm` (`SWIGLU`/`GEGLU`): 4×/2× coalesced `b128` `wg=256` vectorization — particularly high-impact on RDNA 4's `640 GB/s` GDDR6 where scalar `b32` `wg=64` leaves bandwidth on the table.

7. **Inkling-2-Mini End-to-End `control()`, `rel_bias`, and Sigmoid+Bias `topk_moe` Fusions (`-1,111` more dispatches/token: `3,121 → 2,010`)**
   - `inkling_ctrl_down_f32.spasm`: single-pass fused `CONCAT([cur, msg], dim=1) -> RMS_NORM(eps) -> MUL_MAT(W_down[4608, 64])` (`N <= 8`, matches `96/96` calls, `-192` dispatches/token).
   - `inkling_ctrl_apply_f32.spasm`: zero-LDS 16-lane half-wave DPP fused `W_gain + W_forget` GEMV + `2× TANH` + gate apply (`R == 64, N <= 8`), symmetric across BFS branch order (`96/96` matched, `-672` dispatches/token).
   - `inkling_rel_bias_f32.spasm`: fused `PAD(0,1,0,0) -> MUL_MAT(Rcur) -> SUB(sinks)` (`K == 16`, with safe 2-op `PAD -> MUL_MAT` fallback when `Rcur` is clobbered before `SUB`; eliminates all `48/48` `PAD`s and saves ~19 GB DRAM traffic in `pp2048`).
   - `topk_moe_f32.spasm` + BFS-interleaved matcher: pre-sigmoid, unbiased selection-bias, eps-renorm, and `w_scale` support, fusing all `48/48` Inkling2 MoE routers (and any DeepSeek-V3 / GLM-4.5/4.7 sigmoid+bias MoE router) from `8 → 1` dispatch (`-336` dispatches/token).
   - Expected RDNA 4 impact: massive additional decode boost on `Inkling-2-Mini` (`5,466 → 2,010` dispatches/token total — **63% of all dispatches eliminated!**).

8. **Coalesced `b128` GDN Conv-State + `SSM_CONV` + `SiLU` (`ssm_conv_state_silu_f32.spasm`) & Fused Shared-Expert Gate (`shared_expert_gate_f32.spasm`)**
   - `ssm_conv_state_silu_f32.spasm`: 4-channel/thread 100% `b128`-coalesced fusion of `CONCAT(past[3, D], cur[1, D]) -> CPY(state_dst) -> SSM_CONV(w[4, D]) [-> SILU]` (`N == 1`, safe in-place when `state_dst == past`), matching `30/30` GDN layers in `Qwen4-35B-A3B` (`-90` dispatches, `-1.40 ms/tok` on RDNA 3.5) and `48/48` GDN layers in `Qwen3.8-27B` (`-144` dispatches).
   - `shared_expert_gate_f32.spasm`: fused `MUL_MAT(w_gate[D, 1], cur) -> SIGMOID -> MUL(shexp, .) -> ADD(moe, .)` (`4 → 1` dispatch, matches `40/40` layers in `Qwen4-35B-A3B` for both decode and prefill, `-120` dispatches/token).
   - Combined with #4, cuts `Qwen4-35B-A3B` decode dispatches from `1,954 → 1,667` (`-287`/tok) automatically on RDNA 4 as well!

9. **PM4 Command-Buffer Graph Replay (`spasm_queue_capture_{begin,end}` / `spasm_queue_replay` + 8-Slot LRU Cache in `ggml-spasm.c`)**
   - Captures the compiled PM4 packet stream + persistent GPU kernarg buffer on the first live execution (`O(1)` `cgraph->uid` fast path + 128-bit structural/VA/`op_params` hash fallback, guarded by `scratch_gen`/`buf_free_gen`; `SPASM_GRAPH_REPLAY=0` disables) and replays the entire graph with a single `memcpy` + single MMIO doorbell ring.
   - Cut CPU host submit latency **~135–180×** on RDNA 3.5 (`1.1–2.1 ms → 5–16 us`), lifting `tg128` `+2.8%–3.7%` (`Qwen4-35B-A3B`: `25.69 → 26.42 t/s`, `Inkling-2-Mini`: `20.54 → 21.30 t/s`, `Qwen3.6-IQ4_XS`: `40.11 → 41.53 t/s`).
   - **Expected RDNA 4 impact:** **+15–25%** on fast MoE decode (`Qwen4-35B-A3B` and `Inkling-2-Mini`), where `1.5–2.5 ms/tok` of CPU graph construction + 50–67 doorbell writes was a large fraction of a `6–10 ms` GDDR6 decode step!

10. **19 Native `gfx1201` `T16` Prefill & `v8` Kernels Already Embedded (`Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0`)**
    - All 18 coalesced FP16 WMMA `T16` prefill tiles (`mul_mat_{q4_k,q5_k,iq4_xs,q6_k,q8_0}_t16_wmma{,_64x128,_128x64,_lg}.spasm`) plus `mul_mat_iq4_xs_t16_q8_1_v8.spasm` are written in native `gfx1201` and already embedded in `ggml-spasm.c` (with transparent reversible load-time repacking via `spasm_buf_set_tensor` / `spasm_buf_get_tensor`, `0%` extra VRAM, `+1.09 s` load overhead on 17 GiB). See Follow-Up #8 below to enable `SPASM_REPACK` on RDNA 4!

11. **`nq <= 16` GQA-Folded Split-KV WMMA FlashAttention & Concurrency / Partial-VA-Overlap Hardening**
    - Extended `can_gqa_wmma` from `nq <= 8` to `nq <= 16`, eliminating the `nq == 16` speculative-verify (`DFlash2 n=15` / `pp16`) cliff (`3.00×` f16 / `2.86×` q8_0 FlashAttention speedup at `d=8192`, `+8.3%`/`+9.9%` e2e on `Qwen3.8-27B`).
    - Added `claim_q8_1_scratch()` barrier before every non-cached temporary `q8_1_scratch` write, `next_no_barrier = false` before `src1_f32_scratch` writes, and unconditional partial-VA-overlap guards in `can_fuse_add_rms_norm_mul`, `can_fuse_rms_norm_mul`, and `can_fuse_rms_norm_scale` (fixing a cross-WG race when `ggml_gallocr` reuses a dead `ADD` input buffer for downstream `RMS_NORM+MUL` at a shifted row offset, restoring bit-exact determinism across all 5 benchmark models).

12. **Coalesced `b128` Fused `DFlash2` Grouped Dynamic Convolution (`kernels/dflash2_conv_f32.spasm`)**
    - Collapses `llama.cpp`'s `build_dflash2_conv()` (`CONT(coeffs_side) -> REPEAT_4D(group_size) -> ADD(base_side) -> sum_tap MUL(CONT(VIEW(w_all)), [PAD_EXT(VIEW(blocks))])`) across all `20/20` convs per draft step (`Muse-Glimmer-1.5-30B` and `Inkling-2-Mini` `DFlash2` drafters), using a `256 KiB` `dflash2_dyn_scratch` save for BFS-interleaved `side=1` slices whose `dynamic` tensor is clobbered before attention/FFN finishes.
    - Eliminates **`~1,330` GPU dispatches per draft round** (`REPEAT: 325 → 0`, `CONT: 668 → 8`, `ADD: 351 → 32`, `MUL: 42 → ~2`, `PAD: 22 → 7`) with **bit-exact IEEE FP32 output** (`0` acceptance-rate drift: `187/989` and `185/1019` exact match on `Muse-Glimmer-1.5-30B`). Cuts `~5.0 ms/round` wall-clock (`-8.5 ms/round` profiled GPU time, `+2.2%–2.4%` e2e on RDNA 3.5); expected **+12–15%** end-to-end `DFlash2` speedup on discrete 640 GB/s RDNA 4 where target verify takes ~35 ms!

13. **Strided `CONT` Folding in `inkling_ctrl_{down,apply}_f32.spasm` (`-78` dispatches/token)**
    - Accepts packed `cur_nb0`/`msg_nb0` channel strides directly in `inkling_ctrl_down_f32` and `inkling_ctrl_apply_f32` (`can_fuse_inkling_ctrl_cont_def`), cutting Inkling-2-Mini `CONT` calls from `121 → 43` (`-78` dispatches/tok) and lifting `Inkling-2-Mini q8_0` decode from `17.32 → 18.27 t/s` (`32K`) and `12.61 → 13.71 t/s` (`128K`) on RDNA 3.5. Also fixed deferred `hazard_prepare` tracking for `SPASM_DEF_CTRL_DOWN` / `SPASM_DEF_REL_BIAS`.

14. **Streaming `b128` Wave32 Register `TOP_K` (`kernels/top_k_smallk_f32.spasm`, `4.5×–10.3×` faster)**
    - Native `.arch gfx1201` kernel (`27` VGPRs, `2,048 B` LDS) for `1 <= k <= 32, ne0 >= 2048` using 2×-prefetched `b128` streaming loads, a 4-VALU threshold filter, and zero-LDS Wave32 register-resident sorted top-`k` insertion via `v_mov_b32_dpp row_shr:1` + `v_readlane_b32`/`v_writelane_b32`.
    - Cuts `Muse-Glimmer DFlash2` selector `202048 × 16, k=16` from `0.879 → 0.194 ms` (**4.53×** faster) and `k=32` from `2.129 → 0.207 ms` (**10.3×** faster), single-dispatch when `n_chunks == 1`.

15. **Incremental Coalesced `b128` Shadow Cache Sync (`kernels/kpool_sync.spasm`, ready for RDNA 4 QSA)**
    - Native `.arch gfx1201` Wave32 kernel (`19` VGPRs, `0` LDS) that incrementally syncs a tight contiguous shadow copy (`256 B` F16 / `136 B` Q8_0) of strided/pooled sparse indexer keys (`Qwen4-35B-A3B` `nb1=512B × kpool=4 = 2048B` power-of-2 stride collapses DRAM/L2 channel interleaving to Channel 0 = `18.9 GB/s` vs `90.2 GB/s` contiguous — **4.76×** speedup on F16, **2.66×** on Q8_0!). Scans 128 pool IDs per Wave32 in 2 coalesced `b128` loads (`~3 us/32K` fast path), with exact `SET_ROWS` dirty-ID tracking, buffer write/free invalidation, LRU eviction, and full PM4 replay compatibility. Immediately activates on RDNA 4 once Follow-Up #1 below is ported.

16. **`0x64646464` `v_perm_b32` Magic FP16 Dequant Across 36+ `gfx1201` Kernels**
    - Replaced 10–14 op F32/i16 unpack+scale+pack sequences with 6–8 op native packed FP16 dequant (`v_perm_b32 0x64646464` -> `v_pk_add_f16` -> `v_pk_mul_f16`/`v_pk_fma_f16`) across all 14 `mul_mat_{q4_k,q5_k,q6_k,q8_0}_t16_wmma*.spasm`, all 14 raw `mul_mat_{q4_k,q5_k,q6_k,q8_0}_wmma*.spasm`, all 4 `mul_mat_id_*_wmma32.spasm`, `flash_attn_gqa8_vec_512.spasm`, and `cpy_{q8_0,q4_0}_f16.spasm` (all native `.arch gfx1201`, zero VGPR increase, `-4,470` lines). Delivered `+1.9%–3.7%` `pp2048` immediately on RDNA 3.5 and benefits RDNA 4 WMMA prefill out of the box.

17. **Fused Attention Output Gate (`flash_attn_split_reduce.spasm` + `kernels/sigmoid_strided_mul_f32.spasm`)**
    - Native `.arch gfx1201` epilogue in `flash_attn_split_reduce` (`ptr_gate != 0`, zero VGPR increase) fuses `sigmoid(gate) * attn_out` directly into FlashAttention split-KV decode (`Qwen3.6`/`Qwen3.8`/`Qwen4`), with 3D-strided `sigmoid_strided_mul_f32.spasm` (`6` VGPRs) covering prefill and FWHT-separated gates.

18. **1-Launch Zero-LDS Attention QKV-Prep (`kernels/attn_qkv_prep_f32.spasm`) & `FWHT + SET_ROWS Q4_0` (`kernels/fwht_set_rows_q4_0.spasm`)**
    - Native `.arch gfx1201` Wave32 kernels (`40` / `32` VGPRs, `0 B` LDS) collapsing per-layer Q/K/V `RMS_NORM + w + RoPE/NORMAL/MRoPE/IMRoPE + FWHT + SET_ROWS (F16/Q8_0/Q4_0)` into ONE dispatch (`60/60` layers on `Gemma-4-31B`, `52/52` on `Muse-Glimmer`, `10/10` full-attn layers on `Qwen3.6`, `+2.9%–3.35%` decode on RDNA 3.5; even bigger relative dispatch savings on 640 GB/s RDNA 4!).

19. **Vectorized `b128` Logit Softcap (`kernels/logit_softcap_f32.spasm`) & `Q8_1` Strided VA Span Audit**
    - Native `.arch gfx1201` kernel (`11` VGPRs) collapsing `SCALE -> [SCALE ->] TANH -> [SCALE]` at the LM head (`Gemma-4` 262K, `Muse-Glimmer` 202K, `Inkling` 201K) into one `b128` pass, plus `q8_1_tensor_va_span()` guarding all `Q8_1` cache producers on strided views.

---

## High-Impact RDNA 4 (`gfx1201`) Follow-Up Targets

Ordered by estimated decode speedup on `gfx1201`:

### 1. Native `gfx1201` Zero-LDS `LIGHTNING_INDEXER` + Fused `GET_ROWS` + `kpool_sync` (`Qwen4-35B-A3B`: `45.0%–45.3%` Theo at 64K)
- **Bottleneck:** On RDNA 4, `op_lightning_indexer_ex` currently falls back to `kernels/lightning_indexer.spasm` for decode (`n_tokens < 4`), which launches 1 Wave32 per single `ik` (`16K–32K` WGs!), reloads Q (`2 KB`) per `ik`, and decodes K through 2 KiB LDS—AND cannot fuse the preceding `GET_ROWS(k_pool, pool_cells)` (`can_fuse_get_rows_lightning_indexer` currently requires `k_lightning_indexer_rdna35_vec != NULL`).
- **Fix:** Port `kernels/lightning_indexer_rdna35_vec.spasm` (Zero-LDS, 1 wave per 32 KV tokens, Q loaded once into VGPRs, 2×-pipelined contiguous F16 & Q8_0 fast paths, SMEM `row_ids` prefetch, overlapped mask load) to native `gfx1201` Wave32/Wave64, and enable `can_fuse_get_rows_lightning_indexer` + `spasm_kpool_sync_shadow` on RDNA 4 (`kernels/kpool_sync.spasm` is **already native `gfx1201`** and eliminates the `2,048 B` power-of-2 DRAM/L2 channel-interleave banking collapse on `Qwen4-35B-A3B` F16/Q8_0 pooled keys!).
- **Expected win:** Eliminates the full `GET_ROWS` F16→F32 gather pass, fixes power-of-2 DRAM channel banking (4.76× F16 / 2.66× Q8_0 speedup proven on RDNA 3.5), and speeds up `LIGHTNING_INDEXER` decode ~4–8× on RDNA 4.

### 2. Native `gfx1201` Sparse-Gather WMMA FlashAttention + `fa_top_k_to_idx` (`Qwen4-35B-A3B` 32K–128K)
- **Bottleneck:** `can_sparse_wmma` in `ggml-spasm.c` currently only runs on RDNA 3.5 (`k_flash_attn_rdna35_sparse_wmma_{256,512}`), so RDNA 4 still materializes the full `n_kv` F16 `-inf` mask via `TOP_K_MASK` and scans all `64K–128K` mask entries inside `FLASH_ATTN_EXT` even though `n_kv_max = 2051`.
- **Fix:** Add native `gfx1201` sparse-gather WMMA FA kernels (`256` & `512` head dim, mirroring `flash_attn_rdna35_sparse_wmma_{256,512}`), and enable `can_fuse_top_k_mask_fa` on RDNA 4. `kernels/fa_top_k_to_idx.spasm` is **already written in `gfx1201`** and ready to reuse directly!
- **Expected win:** Eliminates `TOP_K_MASK` writes + `64K–128K` mask scan in FA; together with #1 should lift `Qwen4-35B-A3B` 64K decode from `~85 t/s (45%)` toward `115–130+ t/s (60–68%)`.

### 3. `Inkling-2-Mini` Remaining Grouped-Projection Opportunity
- With `clip()`, `convolve()`, `control()` (down + apply `96/96` + folded strided `CONT` views), `rel_bias` (`48/48`), `mix()` (`113/113`), `SITU -> Q8_1` (`48/48`), and sigmoid+bias `topk_moe` (`48/48`) all now fused on `gfx1201` (`5,466 → ~1,932` dispatches/token!), the remaining small-op target on `Inkling-2-Mini` is:
  - **Fuse `MUL_MAT(wq/wk/wv/wqkv_gate/attn_rel)` sharing the same `RMS_NORM` input** on SWA layers (`36` layers × 4–5 matmuls sharing `inputs[0]`).

### 4. Native `gfx1201` GQA-2 `Q8_0` & `F16` Decode Kernel (`Gemma-4-31B` `q8_0` `82.5%` vs `f16` `87.4%` Theo)
- **Bottleneck:** `Gemma-4-31B`'s 50 SWA layers (`D=256, hq=32, hkv=16, rk2=2, n_swa=1024`) miss both `can_gqa_wmma` (only triggers for higher `nq * rk2`) and `can_gqa8` (`rk2 >= 4`), falling back to GQA-1 (`flash_attn_q8_0_vec` / `flash_attn_f16_vec`) and reading the 50 SWA KV caches **2.0×** per token!
- **Fix:** Add a native `gfx1201` Wave32 1-or-2-wave GQA-2 `Q8_0` (using `v_dot4_i32_i8` / 4B-aligned `global_load_b96` + SMEM `-inf` mask skip, matching `flash_attn_q8_0_rdna35_gqa3_vec.spasm`) and GQA-2 `F16` decode kernel.
- **Expected win:** Cuts SWA KV traffic in half across all 50 SWA layers on `Gemma-4-31B`, closing most of the ~4.5 percentage-point gap between `q8_0` (`82.5%`) and `f16` (`87.4%`) across all depths (`0..64K`) and lifting `Gemma-4-31B` `f16` too.

### 5. `Qwen4-35B-A3B` Base Decode (`d=0`, `55.5%` Theo = `107 t/s` vs `192.9 t/s`)
- **Bottleneck:** Even after the shared `ssm_conv_state_silu_f32` and `shared_expert_gate_f32` fusions (`1,954 → 1,667` dispatches/token), `Qwen4-35B-A3B` streams only `3.32 GB` of active weights per token (`5.2 ms` theoretical at `640 GB/s`), so small-op/barrier overhead and `MUL_MAT_ID` occupancy dominate on RDNA 4.
- **Fix:**
  - Port the zero-LDS 1-wave fused MoE `gate + up + SwiGLU` kernels (`mul_mat_id_gate_up_swiglu_{q4_k,q5_k,iq4_xs}_rdna35_w64`, wired via BFS-aware `SPASM_DEF_MMID_GU_SWIGLU` for `40/40` layers in `Qwen4-35B-A3B`, `-80` dispatches/tok) to `gfx1201` (keep 1-wave zero-LDS `wg=32`/`wg=64` scheduling — avoid multi-wave LDS `wg=512` which hurts concurrent scheduling vs `wg=64` + `glu_q8_1`), AND port `k_glu_q8_1_rdna35_w64` to `gfx1201` for `Q8_1` `down_exps` consumers!
  - Port `k_rms_norm_mul_q8_1_rdna35_w64`, `k_add_rms_norm_mul_q8_1_rdna35_w64`, and `k_dsv4_hc_pre_q8_1_rdna35_w64` fused `Q8_1` activation quantizers to `gfx1201` (`-200+` dispatches/token and eliminates separate `quantize_q8_1` barriers!).
  - Port the 4-row/2-row `Q4_K`/`Q5_K` `MUL_MAT_ID` `Q8_1` `v_dot4` design (`mul_mat_id_q4_k_rdna35_w64` / `mul_mat_id_q5_k_rdna35_w64`, which cut Qwen4 `Q4_K` MoE gate+up by `-14.7%` on RDNA 3.5) and `mul_mat_q8_0_q8_1_smallk_rdna35_w64` to `gfx1201`.

### 6. Speculative Verification (`N = 9..32`) INT8 WMMA & Small-N MoE Bypass
- **Finding from RDNA 3.5:** Adding 32×16 INT8 WMMA small-batch kernels (`N = 9..16`, `1×` weight reads) for `Q5_K`, `IQ4_XS`, and `Q6_K` boosted `Qwen3.8-27B pp16` by **`+71.5%`** and `Gemma-4-31B pp16` by **`+11.4%`**, adding the `32×32` INT8 WMMA `T16` tier (`mul_mat_{q8_0,q4_k,q5_k,iq4_xs,q6_k}_t16_q8_1_mc32_rdna35.spasm`, `N = 17..32`, 1× weight read & unpack across all 32 cols, `d_a`/`-dmin_a` folded per subblock to stay `<= 128` VGPRs) sped up `N = 20..32` by **`1.12×–1.53×`** across all 5 formats (`q4_K [12288×4096]`: `0.935 → 0.678 ms`; `iq4_xs`: `1.045 → 0.712 ms`), and bypassing `moe_group_ids` + `mul_mat_id_scale_f32` for `n_tok <= 3` boosted `Inkling-2-Mini pp2` by **`+10.9%`**.
- **Fix for RDNA 4:** Verify `N = 9..16` INT8 WMMA coverage across `IQ4_XS` and `Q6_K` (matching `mul_mat_q4_k_q8_1_mc` / `mul_mat_q5_k_q8_1_mc`), port the `32×32` INT8 WMMA `T16` tier for `N = 17..32` alongside Follow-Up #8, and add a direct small-N (`n_tok <= 3`) `MUL_MAT_ID` bypass on `NVFP4`/`IQ4_XS` so `DFlash2 (n=2)` and `MTP (n=2)` skip expert-grouping dispatch overhead on `640 GB/s` GDDR6.

### 7. `D = 512` `BQ = 32` Pipelined Deep-Context FlashAttention Prefill (`Gemma-4-31B` `32K–128K`)
- **Finding from RDNA 3.5:** Implemented `kernels/flash_attn_rdna35_wmma_512_bq32.spasm` (`128` VGPRs exact = 4 waves/SIMD, `54,848 B` LDS with zero-bank-conflict `672 B` 8-row padded blocks, cooperative 2-wave pipelined K/V loads, 0-conflict striped S reduction, L2-friendly `grid=(hq*256, ceil(nq/32), b)`). Lifted isolated `D=512` FA prefill `1.65×` (`6.08 TFLOP/s`) and end-to-end `Gemma-4-31B pp2048` by **`+22.4%–23.1%`** at `32K` (`78.1 → 96.2` f16, `76.7 → 93.9` q8_0) and **`+25.8%–33.8%`** at `64K` (`54.9 → 69.1` f16, `51.2 → 68.5` q8_0)!
- **Fix for RDNA 4:** Mirror the exact `BQ = 32` pipelined `D = 512` design in native `.arch gfx1201` (using `v_wmma_f32_16x16x16_f16` + zero-bank-conflict padded LDS + cooperative K/V prefetch, plus an optional `ptr_k == ptr_v` shared-KV reuse path). Expected upside: **1.5–1.8× faster** `D = 512` deep-context prefill on RDNA 4 as well.

### 8. Enable 0%-Overhead `T16` Load-Time Weight Repacking on RDNA 4 (`Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0`)
- **Finding from RDNA 3.5:** Repacking 16-row tiles of 2D `Q4_K`, `Q5_K`, `IQ4_XS`, `Q6_K`, and `Q8_0` weights in-place during `spasm_buf_set_tensor` eliminates raw `2B`/`8B` block misalignment (`Q6_K` `210 B`, `Q8_0` `34 B`, `IQ4_XS` `136 B`) and turns 16 strided row loads into contiguous 16B-aligned `256 B` cache-line bursts (`0%` extra VRAM, reversible in `spasm_buf_get_tensor`, `+0.35 s` load time on `Qwen4-35B-A3B`, `+1.09 s` on 17 GiB dense). Combined with a 48-VGPR DPP `Q8_0_T16 r4` small-`M` kernel, software-pipelined `N=1` `Q8_0_T16 r16`, zero-LDS `v_permlane64_b32`, and keeping huge `Q8_0` LM heads (`m >= 65536`) raw (`104.5 GB/s` direct-F32 vs `96.2 GB/s` `Q8_0_T16`), this delivered **`+9.3%–12.6%` on `pp16`**, **`+1.8%–4.8%` on `pp512`/`pp2048`**, **`+1.9%–5.5%` on `tg128`**, **`+6.2%` on `DFlash2 n=15`**, and **`+92%` on `Q8_0` `N=5..8`**.
- **Important negative finding (do NOT extend `T16` to 3D MoE `*_exps`):** We implemented and profiled full 3D MoE `T16` (`wmma32`, `grp8`, `N=1`, and fused `gate+up+SwiGLU` across `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`). Because MoE experts have small `K` (`K=512` in `Qwen4-35B-A3B` `down_exps` = 2 super-blocks; `K=768` in `Muse-Glimmer`) and small `M` (`M=512`), `T16`'s 16-row × 4-lane-per-row Wave64 leaves `25–50%` of lanes idle on `down_exps` and launches `4×` fewer waves than raw 4-row-per-wave `mul_mat_id`, regressing `N=1` `MUL_MAT_ID` by **`6–11%`** per kernel while adding **`+2.3–3.2 s`** of model load time for only `+1%` e2e `pp512`. Keep `T16` strictly on 2D weights!
- **Fix for RDNA 4:** All 18 FP16 WMMA `T16` prefill kernels and `mul_mat_iq4_xs_t16_q8_1_v8.spasm` are **already native `gfx1201`**! Currently `SPASM_REPACK` is gated on `arch_is_rdna35(dctx->arch)` only because the `N <= 16` `T16` kernels (`*_t16_q8_1_rdna35_w64` / `*_t16_q8_1_mc_rdna35`) are `.arch gfx1150`. Porting the 5 `w64` (`N=1`), `Q8_0_T16 r4`, and 5 `mc` (`N=2..16`) `T16` kernels to `gfx1201` (Wave32 `v_wmma_i32_16x16x16_i8` / `v_dot4_i32_i8`) unlocks full 2D `T16` repacking across all 5 quant formats on RDNA 4 as well!

### 9. FreeToken-Inspired GPU-Resident Global LRU Expert Cache + Async SDMA Streaming (Discrete 16–32 GiB RDNA 4 GPUs)
- **Motivation:** Inspired by [FreeToken](https://github.com/FlashML-org/FreeToken) (arXiv:2608.16157). On discrete RDNA 4 cards (e.g., 16 GiB RX 9070 XT), large MoE models (`Qwen4-35B-A3B` `32.8 GiB`, `DeepSeek`/`Qwen3-235B`, etc.) exceed VRAM and currently either split entire layers to CPU or spill whole 3D `*_exps` tensors into slow PCIe/GTT memory (`~25–50 GB/s` instead of `640 GB/s` GDDR6).
- **Design for `ggml-spasm`:** Keep all non-expert weights, KV cache, and activations pinned in `640 GB/s` GDDR6, and allocate the remaining VRAM as a **global fixed-slot expert cache** across all MoE layers (managed by an LRU table mapping `(layer, expert_id) -> vram_slot`). Because `spasm` already owns raw SDMA rings + KFD events (`ev_dma_done`), a layer's `topk_moe` router output can trigger async SDMA copies from pinned host RAM (`GttCached`) for any cache-missed experts while already-cached experts execute in parallel on the compute ring — dramatically raising effective GDDR6 hit rate on skewed real-world MoE expert distributions without full-layer CPU fallback.

### 10. Fast `K8V4` (`q8_0`/`q4_0`) & `K4V4` (`q4_0`/`q4_0`) Decode on RDNA 4 (`gfx1201`) + Future `FP8` WMMA KV
- **Already working natively on RDNA 4:** `kernels/cpy_q4_0_f16.spasm` (`.arch gfx1201`) and `can_dequant_quant_kv` in `ggml-spasm.c` already give RDNA 4 full-speed F16 WMMA prefill (`128`/`256`/`512`/`576`) for `K8V4` and `K4V4`, and `kernels/flash_attn_gqa8_vec_512.spasm` (`.arch gfx1201`) already supports overlapped `Q4_0`/`K8V4` `D=512` decode with `K==V` dedup.
- **Follow-up for RDNA 4 decode (`D = 128/256`):** Port the 6 Wave64 `b96`/`b64` `v_dot4_i32_i8` `K8V4`/`K4V4` GQA decode kernels (`flash_attn_{k8v4,k4v4}_rdna35_gqa{3,6,8}_vec.spasm`) and native `Q4_0` K/V unpack in `flash_attn_gqa_wmma_{256,512}` to native `gfx1201` (Wave32/Wave64) — on RDNA 3.5 this delivered **`+13.0%` (`k8v4`) / `+29.4%` (`q4_0`)** at 256K on Inkling-2-Mini and **`+7.2%` / `+10.9%`** at 128K on Qwen3.8-27B while shrinking KV VRAM by `24%–47%` vs `q8_0` (`62%–74%` vs `f16`).
- **RDNA 4-exclusive option (`f8_e4m3` KV):** Unlike RDNA 3.5, `gfx1201` has native FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8`). Once `spasm` adds `gfx1201` FP8 WMMA encoding, an FP8 prefill/decode path could accelerate `-ctk f8_e4m3 -ctv f8_e4m3` on RDNA 4 (though `k8v4` still saves more VRAM with better uncalibrated KLD than uncalibrated `f8_e4m3`).

### 11. Native `gfx1201` Dense Fused `T16` `gate + up + SwiGLU/GeGLU -> Q8_1` & FA Prefill Q Pre-Scale / All-Zero Mask Skip
- **Finding from RDNA 3.5:**
  - `mul_mat_gate_up_glu_{q4_k,q5_k,iq4_xs}_t16_q8_1_rdna35_w64.spasm` (`60`/`64`/`59` VGPRs, `0 B` LDS, 32 rows/Wave64 = 1 complete `Q8_1` block, 4× X reuse per superblock, reading `slot0` and emitting directly into `q8_1_glu_scratch`) fused `60/60` layers on `Gemma-4-31B` (`GeGLU`, `tg128 5.03 → 5.19 t/s`, `79.5%` of DRAM pin peak!), `52/52` on `Muse-Glimmer-1.5-30B` (`SwiGLU`, `6.34 t/s`, `78.9%` of peak), and `39/64` on `Qwen3.8-27B`, cutting dense MLP blocks down to just 3 launches (`ADD_RMS_NORM_MUL_Q8_1 -> GATE_UP_GLU_Q8_1 -> DOWN`).
  - Adding Q pre-multiply by `scale` (`s100`), all-zero interior mask tile skip (`s99`, skipping 72 `mask_apply` ops/tile), and `0x64646464` magic FP16 `Q8_0` KV dequant (`32 → 18` ops per 8-elem chunk) to `flash_attn_rdna35_wmma_{128,256,512_bq32}.spasm` boosted `Gemma-4-31B` `q8_0` `pp2048` by **`+5.7%`** (`145.4 → 153.7 t/s`) at `d=0` and **`+11.1%`** (`116.5 → 129.4 t/s`) at `d=8192`, and `Muse-Glimmer` `q8_0` `pp2048` by **`+3.3%–3.9%`** (`191.9` / `179.8 t/s`).
- **Fix for RDNA 4:** Port the dense `T16` fused `gate+up+SwiGLU/GeGLU -> Q8_1` kernel alongside Follow-Up #8 (`T16` on `gfx1201`), and apply the exact same Q pre-scale, all-zero interior mask skip, and `0x64646464` `Q8_0` KV dequant patch to `kernels/flash_attn_wmma_{128,256,512}.spasm` on `gfx1201`!
