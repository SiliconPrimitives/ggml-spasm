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

---

## High-Impact RDNA 4 (`gfx1201`) Follow-Up Targets

Ordered by estimated decode speedup on `gfx1201`:

### 1. Native `gfx1201` Zero-LDS `LIGHTNING_INDEXER` + Fused `GET_ROWS` (`Qwen4-35B-A3B`: `45.0%–45.3%` Theo at 64K)
- **Bottleneck:** On RDNA 4, `op_lightning_indexer_ex` currently falls back to `kernels/lightning_indexer.spasm` for decode (`n_tokens < 4`), which launches 1 Wave32 per single `ik` (`16K–32K` WGs!), reloads Q (`2 KB`) per `ik`, and decodes K through 2 KiB LDS—AND cannot fuse the preceding `GET_ROWS(k_pool, pool_cells)` (`can_fuse_get_rows_lightning_indexer` currently requires `k_lightning_indexer_rdna35_vec != NULL`).
- **Fix:** Port `kernels/lightning_indexer_rdna35_vec.spasm` (Zero-LDS, 1 wave per 32 KV tokens, Q loaded once into VGPRs, SMEM `row_ids` prefetch, overlapped mask load, supports `ptr_ids` indirect gather) to native `gfx1201` Wave32 (or Wave64), and enable `can_fuse_get_rows_lightning_indexer` on RDNA 4.
- **Expected win:** Eliminates the full `GET_ROWS` F16→F32 gather pass (saving 3× traffic on pooled indexer keys) and speeds up `LIGHTNING_INDEXER` decode ~3–5× on RDNA 4.

### 2. Native `gfx1201` Sparse-Gather WMMA FlashAttention + `fa_top_k_to_idx` (`Qwen4-35B-A3B` 32K–128K)
- **Bottleneck:** `can_sparse_wmma` in `ggml-spasm.c` currently only runs on RDNA 3.5 (`k_flash_attn_rdna35_sparse_wmma_{256,512}`), so RDNA 4 still materializes the full `n_kv` F16 `-inf` mask via `TOP_K_MASK` and scans all `64K–128K` mask entries inside `FLASH_ATTN_EXT` even though `n_kv_max = 2051`.
- **Fix:** Add native `gfx1201` sparse-gather WMMA FA kernels (`256` & `512` head dim, mirroring `flash_attn_rdna35_sparse_wmma_{256,512}`), and enable `can_fuse_top_k_mask_fa` on RDNA 4. `kernels/fa_top_k_to_idx.spasm` is **already written in `gfx1201`** and ready to reuse directly!
- **Expected win:** Eliminates `TOP_K_MASK` writes + `64K–128K` mask scan in FA; together with #1 should lift `Qwen4-35B-A3B` 64K decode from `~85 t/s (45%)` toward `115–130+ t/s (60–68%)`.

### 3. `Inkling-2-Mini` Remaining Small-Op & `F32` Control-Matmul Fusions (`43.8%–55.1%` Theo)
- **Remaining dispatch hotspots** even after the `-1,850` fusion win (`3,616` dispatches still remain per token):
  - **Catch remaining `control()` calls (`56/96`):** When `tanh(g)` appears before `tanh(f)` in `ggml_cgraph`'s BFS order, `can_fuse_inkling_ctrl_def` currently skips it. Matching symmetrically from either `tanh(f)` or `tanh(g)` eliminates another ~`280` dispatches/token.
  - **Fuse `control()` head (`CONCAT(cur, msg) -> RMS_NORM` + paired `ctrl_gain`/`ctrl_forget` `F32` matmuls):** `96` calls/token of `CONCAT + RMS_NORM` (`-96` dispatches) and `96` pairs of `F32 [64, 2304]` matmuls sharing the exact same 64-element input `gate` (fusing `gain` + `forget` matmul + `inkling_ctrl_f32` tail into 1 kernel eliminates `288` dispatches + reads `gate`/`cur`/`msg` once!).
  - **Fuse `mix()` depth-attention (`RMS_NORM + CONCAT + TRANSPOSE + CONT + 2× small MUL_MAT + SOFT_MAX`):** Runs `~96` times/token (`305 CONT` + `221 CONCAT` + `96 SOFT_MAX` + `192` tiny `MUL_MAT`!).
  - **Fuse `PAD(rel_bias) -> MUL_MAT(Rcur) -> SUB(sinks)` (`48` calls/token):** Explicitly noted in `llama.cpp/src/models/inkling2.cpp:382` as consecutive for backend fusion (`-96` dispatches).
  - **Fuse `MUL_MAT(wq/wk/wv/wqkv_gate/attn_rel)` sharing the same `RMS_NORM` input** on SWA layers (`36` layers × 4–5 matmuls sharing `inputs[0]`).

### 4. Native `gfx1201` GQA-2 `Q8_0` & `F16` Decode Kernel (`Gemma-4-31B` `q8_0` `82.5%` vs `f16` `87.4%` Theo)
- **Bottleneck:** `Gemma-4-31B`'s 50 SWA layers (`D=256, hq=32, hkv=16, rk2=2, n_swa=1024`) miss both `can_gqa_wmma` (only triggers for higher `nq * rk2`) and `can_gqa8` (`rk2 >= 4`), falling back to GQA-1 (`flash_attn_q8_0_vec` / `flash_attn_f16_vec`) and reading the 50 SWA KV caches **2.0×** per token!
- **Fix:** Add a native `gfx1201` Wave32 1-or-2-wave GQA-2 `Q8_0` (using `v_dot4_i32_i8` / 4B-aligned `global_load_b96` + SMEM `-inf` mask skip, matching `flash_attn_q8_0_rdna35_gqa3_vec.spasm`) and GQA-2 `F16` decode kernel.
- **Expected win:** Cuts SWA KV traffic in half across all 50 SWA layers on `Gemma-4-31B`, closing most of the ~4.5 percentage-point gap between `q8_0` (`82.5%`) and `f16` (`87.4%`) across all depths (`0..64K`) and lifting `Gemma-4-31B` `f16` too.

### 5. `Qwen4-35B-A3B` Base Decode (`d=0`, `55.5%` Theo = `107 t/s` vs `192.9 t/s`)
- **Bottleneck:** `Qwen4-35B-A3B` has `1,932` dispatches (`1,477` serial barriers) per token for only `3.32 GB` of active weights (`5.2 ms` theoretical at `640 GB/s`, vs `9.3 ms` actual -> `~4.1 ms` is small-op/barrier overhead + low-CU utilization on small `dsv4` / `GDN` / `MoE` projections!).
- **Fix:**
  - Fuse `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU` (or `GLU -> Q8_1` quantize, already done for RDNA 3.5 via `k_glu_q8_1_rdna35_w64` — port to `gfx1201`!) across the 40 MoE layers (`-80` dispatches + eliminates intermediate write/read).
  - Port `k_rms_norm_mul_q8_1_rdna35_w64`, `k_add_rms_norm_mul_q8_1_rdna35_w64`, and `k_dsv4_hc_pre_q8_1_rdna35_w64` fused `Q8_1` activation quantizers to `gfx1201` (`-200+` dispatches/token and eliminates separate `quantize_q8_1` barriers!).
  - Investigate `GATED_DELTA_NET` (`30` calls/token) + `UNARY` (`306` calls/token) fusion opportunities on `qwen4exp`.
