# Benchmarks — RDNA 3.5 APU (`AMD Radeon 890M`, `gfx1150`)

Full benchmark results on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs) across 5 models — the 4 models from the [RDNA 4 benchmarks](BENCHMARKS-RDNA4.md) plus `Muse-Glimmer-1.5-30B` (base, `DFlash2` `b=16` speculative decoding, and `mmproj` 50-layer ViT vision encoder) — plus a `NemoChonk-Nano-95B-A7B` (`IQ2_S`) section including `1M` native context. On Linux APUs, KFD backends (both SPASM and ROCm) allocate all GPU buffers in cached GTT (Linux system RAM, `46.65 GiB` here), leaving the `16 GiB` BIOS VRAM carveout unused (only Vulkan/DRM allocates inside the carveout). See [APU Memory Configuration](README.md#apu-memory-configuration-linux--kfd) for BIOS carveout recommendations.

SPASM wins **142 / 142 (100%)** cells overall: **60 / 60** `llama-bench` cells (`30 / 30` prefill `pp2048` and `30 / 30` decode `tg128` across `0`, `8K`, and `32K` depths on both `f16` and `q8_0` KV caches), **44 / 44** deep-context cells (`64K`, `128K`, and `256K` across all 5 models within safe APU RAM headroom), **36 / 36** `llama-server` cells (`16 / 16` plain and `20 / 20` speculative `MTP` / `DFlash2` across short and ~9K–13K long prompts), and **2 / 2** multimodal vision cells (`448×448` and `896×896`).

## Test Environment

| Component | Specification |
| --- | --- |
| GPU | AMD Radeon 890M Graphics (`gfx1150`, RDNA 3.5 / Strix Point, 16 CUs, ~28 W sustained APU TDP) |
| CPU | AMD Ryzen AI 9 HX 370 (12 cores / 24 threads) |
| System / Memory | GPD G1628-04, 64 GiB LPDDR5X unified RAM (16 GiB BIOS VRAM carveout + 46.65 GiB Linux/GTT; KFD backends SPASM/ROCm use the 46.65 GiB GTT pool) |
| OS | Fedora Linux 45 (Workstation Edition) |
| Kernel | `7.3.10-300.fc45.x86_64` |
| `llama.cpp` | commit `ca717f305` (full 142-cell sweep) + commit `9835ebd03` spot-check (SPASM, ROCm/HIP, and Vulkan all built from the same commit) |
| `ggml-spasm` | `526` kernels (RDNA 4->3.5 lowering including sink-driven backward fusion pre-pass `plan_deferred_sink_fusions` with O(1) `ref_table_node_idx` lookup, `unwrap_views`, and shared `spasm_check_dst_alias_ex` scratch staging across legacy `CONT(VIEW)` and modern `#35255`/`#35371`/`#34944` graphs; `IQ1–IQ3` dequant-to-F16 WMMA prefill, expert-grouped `IQ1–IQ3` `grp8` & `64×32×32` FP16 WMMA `MUL_MAT_ID` MoE prefill, RDNA 3.5 Wave64 4-row LDS-LUT overlapped-DRAM `IQ2–IQ3` 2D & 3D MoE decode + 2-row `IQ1_M`, fused clamped ReLU² softcap in `logit_softcap_f32` and 3-stream HyperConnections read/write `hc_read_rms_norm_mul_f32` / `hc_write_mix_f32`; `0x64646464` `v_perm_b32` magic FP16 dequant across 38 WMMA/MoE/FA/CPY kernels, fused attention output gate inside `flash_attn_split_reduce` + 3D-strided `sigmoid_strided_mul_f32`, 1-launch zero-LDS `attn_qkv_prep_f32` (`RMS_NORM+w+RoPE/NORMAL/MRoPE/IMRoPE+FWHT+SET_ROWS F16/Q8_0/Q4_0`) + `fwht_set_rows_q4_0`, dense zero-LDS `T16` fused `gate+up+SwiGLU/GeGLU -> Q8_1` (`Q4_K`/`Q5_K`/`IQ4_XS`, 4× X reuse), vectorized `b128` `logit_softcap_f32`, FA prefill Q pre-scale + all-zero interior mask skip + `Q8_0` magic FP16 dequant, `Q4_1` FP16 WMMA `64×64`/`128×128`/`64×128`/`128×64`, 0%-VRAM-overhead load-time `T16` 16-row weight repacking (`SPASM_REPACK`, default-on) across `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0` (zero-LDS `v_permlane64_b32` `w64` small-N, 48-VGPR DPP `Q8_0_T16` `r4` & software-pipelined `N=1` `r16` while keeping `Q8_0` LM heads raw, `IQ4_XS_T16` `v8`, 32×16 INT8 WMMA `mc_rdna35` for `N<=16` & 32×32 INT8 WMMA `mc32_rdna35` for `N=17..32` across all 5 formats, and coalesced `64×64`/`64×128`/`128×64`/`128×128` FP16 WMMA), streaming `b128` Wave32 register `TOP_K` (`top_k_smallk_f32`, `k<=32`) & multi-WG parallel radix `TOP_K`, incremental coalesced `b128` `kpool_sync` shadow cache + 2×-pipelined contiguous Q8_0/F16 `LIGHTNING_INDEXER`, fused `TOP_K_MASK -> FLASH_ATTN_EXT` index compaction `fa_top_k_to_idx`, fused `SCALE + SILU -> Q8_1`, overlapped `fast_q8_0`/`fast_q4`/`fast_k8v4` `D=512` `gqa8` FA, `cpy_q4_0_f16` one-shot `Q4_0 -> F16` WMMA prefill, native `Q4_0` K/V in 1-wave `gqa_wmma_128`, and 6 Wave64 `b96`/`b64` `v_dot4_i32_i8` `K8V4` (`-ctk q8_0 -ctv q4_0`) & `K4V4` (`-ctk q4_0 -ctv q4_0`) GQA decode kernels (`gqa3` with `has_bias` & `rk2=2/3/6`, `gqa6`, `gqa8` including `D=512` with `K==V` dedup), Inkling2 interleaved graph fusions `l2_norm_clip`/`inkling_conv`/`inkling_ctrl_down` (`96/96`)/`inkling_ctrl_apply` (`96/96`)/2D-strided `inkling_ctrl_f32`/`inkling_rel_bias` (`48/48`)/`situ -> Q8_1`/`inkling_mix` (`120/120`, supporting both `#35255` `OUT_PROD` `[D,Q,N]` and legacy `[Q,D,N]`), sigmoid+bias+renorm+scale `topk_moe_f32` (`48/48`), coalesced `b128` fused GDN conv-state+`SSM_CONV`+`SiLU` (`ssm_conv_state_silu_f32`), coalesced `b128` fused `DFlash2` grouped dynamic convolution (`dflash2_conv_f32`, `20/20`, `-1,340` dispatches/round with zero conv `PAD`s), fused `shared_expert_gate_f32` (`40/40`), zero-LDS Wave64 fused MoE `gate+up+SwiGLU` (`mul_mat_id_gate_up_swiglu_{q4_k,q5_k,iq4_xs}_rdna35_w64`, `40/40`), 8-slot LRU PM4 command-buffer graph replay cache (`SPASM_GRAPH_REPLAY`, `5–16 us` host submit), single-pass register-cached fused `ADD+RMS_NORM+MUL`/`RMS_NORM_MUL_W32`/`RMS_NORM+RoPE+SET_ROWS_{F16,Q8_0}`, and vectorized `b128` `ADD`/`SUB`/`MUL`/`SCALE`/`GLU` + native RDNA 3.5 WMMA FA `128`/`256`/`512` prefill (including `BQ=32` pipelined `D=512` with zero-bank-conflict padded LDS) with hybrid one-shot / native on-the-fly `Q8_0` LDS dequant for unlimited context, GQA decode/verify `128`/`256`/`512` (`nq <= 16` GQA-folded split-KV WMMA including 1-wave zero-barrier `128` & F16-direct `256`), single-pass `b128` sparse-KV compacted gather, & Wave64 sub-group `b128`/`b96` F16/Q8_0 FA GQA decode `gqa2`/`gqa3` (with `v_dot4_i32_i8`, `rk2=2` SWA support & relative position bias)/`gqa4`/`gqa6`/`gqa8`, WMMA & 2×-pipelined Zero-LDS fused-`GET_ROWS` `LIGHTNING_INDEXER`, 32×16 INT8 WMMA `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`×`Q8_1` (`N=9..16`) & zero-LDS 32×16 `BF16` WMMA for small-N / speculative verify, Wave64 `N=1` & multi-column `Q8_1` decode including small-K multi-row `Q8_0`, Wave64 `MUL_MAT_ID` decode (`Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0`/`Q2_K`/`NVFP4`) with small-N (`n_tok<=3`) bypass & expert-grouped `grp8`, multi-row fused `Q8_1` producers up to `ne00 <= 8192` with 2-slot Q8_1 caching, batched `b128` `CPY` transpose, and vectorized `SOFT_MAX`) |
| `spasm` | RDNA 3.5 (`gfx1150`) assembler/lowering, native GFX11.5 PM4 compute queue with 2 MiB GPUVM VA alignment, PM4 command-buffer tee-capture & single-doorbell replay (`spasm_queue_capture_{begin,end}` / `spasm_queue_replay`), KFD hardware-interrupt sync (`AMDKFD_IOC_WAIT_EVENTS`), and APU `GttCached` unified memory spillover |
| ROCm / HIP | HIP `7.2.53211-9999` (`clang 22.0.0.rocm`) |
| Vulkan | Mesa `26.3.2` RADV STRIX1 (`Vulkan API 1.4.363`) |

## Methodology & Models

- All runs execute on a single idle GPU with `-ngl 99 -fa on -b 2048 -ub 1024` (and `-c 32768`, `--temp 0`, `n=256` via `/v1/chat/completions` for `llama-server`).
- Throughput is reported in tokens/sec (`t/s`). The fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`. For memory-bound plain decode (`tg128`), `Theo tg` is the hardware memory-bandwidth ceiling and `% Theo` is SPASM's achieved fraction (`SPASM tg / Theo tg`).
- Models:
  - `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
  - `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
  - `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`
  - `Qwen4-35B-A3B`: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards with lazy-loaded 20B PLE table + built-in `blk.40` MTP head)
  - `Muse-Glimmer-1.5-30B`: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`--spec-type draft-dflash2 --spec-draft-n-max 15`) + `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`50`-layer `Q4_1`/`Q8_0` ViT)

Note: KFD interrupt-driven sync reduces host CPU usage during decode from 99% to ~0.7%, freeing APU power budget within the ~28 W STAPM envelope while PM4 command-buffer graph replay cuts host submit latency ~150× (`1.1–2.1 ms → 5–16 us`) and 2 MiB GPUVM VA alignment eliminates TLB miss stalls across large unified-memory models. Native RDNA 3.5 Wave64 `N=1` and multi-column `Q8_1` decode (`Q8_0` including small-K multi-row, `Q4_K`), 32×16 INT8 WMMA `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`×`Q8_1` and zero-LDS `BF16` WMMA small-batch kernels, Wave64 small-N (`n_tok<=3`) MoE bypass, zero-LDS fused MoE `gate+up+SwiGLU`, and expert-grouped `grp8` `MUL_MAT_ID`, multi-row fused `Q8_1` producers (`ne00 <= 8192`, `scale_silu_q8_1`, `situ -> Q8_1`) with 2-slot caching, single-pass register-cached `ADD+RMS_NORM+MUL` / `RMS_NORM+RoPE+SET_ROWS` and vectorized `b128` elementwise/GLU, WMMA `128`/`256`/`512` prefill, 1-wave GQA-folded WMMA `128` + sub-group `b128`/`b96` F16/Q8_0 GQA FlashAttention decode, fused QSA (`GET_ROWS -> LIGHTNING_INDEXER` with 2× pipelining, multi-WG parallel `TOP_K`, `TOP_K_MASK -> FLASH_ATTN_EXT`), Inkling2 interleaved & depth-attention `mix()` fusions (`113/113` fused), and `Q4_1` FP16 WMMA vision kernels push prefill up to **+54.9%** over the fastest competing backend (`186.3 t/s` on `Muse-Glimmer-1.5-30B`, `173.0 t/s` on `Qwen3.8-27B`, `402.2 t/s` on `Inkling-2-Mini`, `683.4 t/s` on `Qwen4-35B-A3B`), plain decode up to **+15.4%** (`26.53 t/s` at `d=0` and `23.98 t/s` at `128K q8_0` on `Qwen4-35B-A3B`, `21.30 t/s` on `Inkling-2-Mini`, `6.25 t/s` on `Muse-Glimmer-1.5-30B`), speculative decoding up to **+26.0%** (`64.99 t/s` on `Muse-Glimmer-1.5-30B` `DFlash2 n=15` — **10.4×** plain 30B decode, `19.60 t/s` on `Qwen3.8-27B`, `21.48 t/s` on `Inkling-2-Mini`, `17.63 t/s` on `Gemma-4-31B`, and `32.91 t/s` on `Qwen4-35B-A3B`), and multimodal vision prompt eval up to **+25.7%** faster (`10.73 s` vs `13.48 s` Vulkan / `17.54 s` ROCm at `896×896`).

## Theoretical Decode Roofline

Single-token autoregressive decode (`tg128`) is memory-bandwidth bound: each generated token must stream all active model weights, recurrent state updates, and active KV cache entries from memory.

- **Hardware DRAM pin peak (`BW_peak`):** **`120.0 GB/s`** (decimal `10^9 B/s`), from the 128-bit LPDDR5X-7500 unified memory bus (`pp_dpm_mclk = 937.5 MHz`, `7500 MT/s × 16 B`).
- **Measured GPU streaming ceiling (`BW_stream`):** **`~89.5 GB/s`** (~74.6% of DRAM pin peak) on isolated single-op read microbenchmarks on this Radeon 890M (`SUM_ROWS F32` `89.3 GB/s`, `MUL_MAT Q8_0 N=1` `89.5 GB/s`, `MUL_MAT Q4_K N=1` `89.0 GB/s`) due to APU Infinity Fabric/UMC overhead and the ~28 W STAPM envelope. End-to-end dense decode reaches up to **`92–96 GB/s`** effective against `BW_peak` thanks to L2/cache reuse on activations and working sets.
- **Formula:**
  $$\text{Theo tg}(d) = \frac{\text{BW}_{\text{peak}}}{B_{\text{weights,active}} + B_{\text{state,rw}} + B_{\text{KV,active}}(d + n_{\text{tg}}/2)}$$
  evaluated at the average generation depth $d + 64$ ($n_{\text{tg}} = 128$). All active byte counts are computed directly from the exact GGUF tensor headers and quantization block sizes via [`tools/calc_roofline.py`](tools/calc_roofline.py) (`python3 tools/calc_roofline.py --bw 120.0`):
  - Excludes 1-row embedding lookups (`token_embd.weight` when a separate `output.weight` exists, `per_layer_token_embd.weight`) and unexecuted `nextn` / MTP blocks; includes `token_embd.weight` when tied as the LM head (`Gemma-4-31B`).
  - Scales MoE `*_exps` tensors by $K/E$ (`8/128` on `Inkling-2-Mini`, `8/256` on `Qwen4-35B-A3B`) and looped blocks by `loop.count` (`3×` on `Inkling-2-Mini` `blk.6..17`, whose `360 MB` dense weights exceed L2).
  - Counts recurrent GDN state as read + write ($2\times$ F32 state) and active KV cache according to each model's attention geometry (full K+V, SWA-capped K+V, and QSA sparse `top_k = 2048` K+V + `compress_ratio = 4` pooled indexer keys).
  - Speculative decoding (`MTP` / `DFlash2`) amortizes weight reads across $1 + \bar{a} \cdot n_{\text{draft}}$ accepted tokens per verification step, allowing throughput to exceed the single-token ceiling by up to the mean accepted tokens per step (e.g. `Muse-Glimmer-1.5-30B` `DFlash2 n=15` hits `64.99 t/s` — `8.1×` its `8.04 t/s` plain-decode ceiling).

| Model | Active Weights | Recr State R+W | Active Base | KV / 1K (`f16`) | KV / 1K (`q8_0`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | 16.58 GB | 302 MB | 16.88 GB | 67.11 MB | 35.65 MB | 48 GDN + 16 full |
| Inkling-2-Mini | 4.06 GB | 0 MB | 4.06 GB | 33.55 MB | 17.83 MB | MoE 8/128, loop 3×, 40 SWA-1024 + 8 full |
| Gemma-4-31B | 18.31 GB | 0 MB | 18.31 GB | 83.89 MB | 44.56 MB | 50 SWA-1024 + 10 full, tied LM head |
| Qwen4-35B-A3B | 3.19 GB | 126 MB | 3.32 GB | 0.66 MB | 0.35 MB | MoE 8/256, 30 GDN + 10 full, QSA top-2048 |
| Muse-Glimmer-1.5-30B | 14.92 GB | 0 MB | 14.92 GB | 13.63 MB | 7.24 MB | 39 SWA-2048 + 13 full |

**Optimization Headroom:** Dense 27B–31B models (`Qwen3.8-27B`, `Gemma-4-31B`, `Muse-Glimmer-1.5-30B`) run at **`73.9%–80.0%`** of DRAM pin peak (`88.7–96.1 GB/s`, at or above the single-op `BW_stream` ceiling). Following our QSA fusions (`GET_ROWS -> LIGHTNING_INDEXER`, incremental `kpool_sync` shadow cache + 2×-pipelined contiguous Q8_0/F16 `LIGHTNING_INDEXER`, multi-WG parallel `TOP_K`, `TOP_K_MASK -> FLASH_ATTN_EXT`, `scale_silu_q8_1`, small-K `Q8_0` GEMV), PM4 command-buffer graph replay (`~5–16 us` host submit), RDNA 3.5 Wave64 `Q4_K`/`Q5_K` `MUL_MAT_ID` + zero-LDS fused MoE `gate+up+SwiGLU`, coalesced GDN conv-state + `SSM_CONV` + `SiLU`, fused `shared_expert_gate`, Inkling2 `control()` (including folded strided `CONT` views, `-78` dispatches/tok) / `rel_bias` / `mix()` / sigmoid+bias `topk_moe` fusions, **0%-overhead load-time `T16` weight repacking** (`SPASM_REPACK=1`, default-on across `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0` with `+1.09 s` load overhead on 17 GiB), `32×32` INT8 WMMA `T16` (`N=17..32`, `1.12×–1.53×` faster across all 5 formats), `BQ=32` pipelined `D=512` FA prefill (`+22%–34%` on `Gemma-4-31B` `32K–64K`), streaming Wave32 register `top_k_smallk_f32` (`4.5×–10.3×` faster for `k<=32`), and `nq <= 16` GQA-WMMA FlashAttention + `Q8_0_T16 r4`/pipelined-`r16` + raw `Q8_0` LM-head tuning, **`Qwen4-35B-A3B`** reaches **`73.3%`** of DRAM pin peak at `d=0` (`26.53 t/s` `f16`, `26.33 t/s` `q8_0`, holding `66.4%–73.3%` out to `128K` with `23.15 t/s` `f16` / `24.07 t/s` `q8_0`) and **`Inkling-2-Mini`** reaches **`72.3%–73.5%`** across `d=0..128K` (`21.30 t/s` at `d=0`, `18.27 t/s` at `32K q8_0`, `13.71 t/s` at `128K q8_0`, `96%+` of single-op `BW_stream`). In paired `SPASM_REPACK=0` vs `1` runs (`-fa 1 -p 16,2048 -n 128 -r 3`), full 5-format `T16` repacking plus the `Q8_0_T16 r4`/pipelined-`r16` and `nq <= 16` GQA-WMMA updates lift **`Qwen4-35B-A3B`** `pp16` `+12.6%` (`130.5 → 146.9 t/s`) and `pp2048 q8_0` to **`688.6 t/s`**, **`Inkling-2-Mini`** `pp16` `+9.3%` (`68.2 → 74.3 t/s`) and `pp2048` to **`408.6 t/s`**, **`Qwen3.8-27B`** `pp16 @ d=8192` `+8.3%`/`+9.9%` e2e (`66.44` `f16` / `65.44` `q8_0` t/s, `3.00×`/`2.86×` FA speedup) and `pp2048` to **`177.5 t/s`**, and **`Muse-Glimmer-1.5-30B`** `pp2048` to **`189.0 t/s`**, `tg128` to **`6.37 t/s`** (`79.2%` of DRAM pin peak), and `DFlash2 n=15` `+6.2%` (`25.95 → 27.55 t/s` avg with identical acceptance rates), while `Q8_0_T16` INT8 WMMA jumps **`+92.3%`** at `N=5..8` and **`+8.6%`** at `N=512` (`9.90 TFLOPS`). See [RDNA4-OPTIMIZATION-IDEAS.md](RDNA4-OPTIMIZATION-IDEAS.md) for how these wins translate to RDNA 4 (`640 GB/s`).

## Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`)

| Model | KV | Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | 115.4 | 119.0 | **`174.2`** | +46.4% | 5.31 | 5.42 | **`5.46`** | +0.7% | 7.11 | 76.8% |
| Qwen3.8-27B | `f16` | 8K | 93.2 | 111.1 | **`155.7`** | +40.1% | 5.05 | 5.26 | **`5.29`** | +0.6% | 6.89 | 76.8% |
| Qwen3.8-27B | `f16` | 32K | 78.0 | 92.7 | **`125.0`** | +34.9% | 4.52 | 4.86 | **`4.92`** | +1.2% | 6.30 | 78.0% |
| Qwen3.8-27B | `q8_0` | 0 | 134.6 | 122.3 | **`174.7`** | +29.8% | 5.25 | 5.41 | **`5.46`** | +0.9% | 7.11 | 76.8% |
| Qwen3.8-27B | `q8_0` | 8K | 109.2 | 110.9 | **`153.0`** | +38.0% | 5.10 | 5.30 | **`5.33`** | +0.6% | 6.99 | 76.3% |
| Qwen3.8-27B | `q8_0` | 32K | 78.3 | 93.1 | **`120.8`** | +29.8% | 4.13 | 5.04 | **`5.11`** | +1.4% | 6.66 | 76.8% |
| Inkling-2-Mini | `f16` | 0 | 233.1 | 268.7 | **`401.6`** | +49.5% | 19.50 | 19.03 | **`21.30`** | +9.2% | 29.46 | 72.3% |
| Inkling-2-Mini | `f16` | 8K | 215.9 | 260.7 | **`382.8`** | +46.8% | 16.22 | 17.72 | **`19.14`** | +8.0% | 26.67 | 71.8% |
| Inkling-2-Mini | `f16` | 32K | 157.0 | 222.5 | **`331.7`** | +49.1% | 12.18 | 15.39 | **`16.67`** | +8.3% | 22.62 | 73.7% |
| Inkling-2-Mini | `q8_0` | 0 | 227.6 | 271.9 | **`402.2`** | +47.9% | 19.44 | 18.61 | **`21.39`** | +10.0% | 29.50 | 72.5% |
| Inkling-2-Mini | `q8_0` | 8K | 215.4 | 259.4 | **`377.6`** | +45.6% | 17.94 | 17.91 | **`19.57`** | +9.1% | 27.95 | 70.0% |
| Inkling-2-Mini | `q8_0` | 32K | 155.5 | 220.4 | **`327.2`** | +48.5% | 15.39 | 16.20 | **`18.27`** | +12.8% | 25.42 | 71.9% |
| Gemma-4-31B | `f16` | 0 | 110.1 | 107.5 | **`156.1`** | +41.8% | 4.29 | 4.97 | **`5.19`** | +4.4% | 6.53 | 79.5% |
| Gemma-4-31B | `f16` | 8K | 81.9 | 90.5 | **`119.0`** | +31.5% | 4.09 | 4.60 | **`4.62`** | +0.4% | 6.05 | 76.3% |
| Gemma-4-31B | `f16` | 32K | 50.8 | 61.1 | **`96.2`** | +57.4% | 3.84 | 4.20 | **`4.26`** | +1.4% | 5.50 | 77.5% |
| Gemma-4-31B | `q8_0` | 0 | 109.3 | 106.5 | **`153.7`** | +40.6% | 4.53 | 5.01 | **`5.17`** | +3.2% | 6.54 | 79.1% |
| Gemma-4-31B | `q8_0` | 8K | 80.4 | 89.4 | **`129.4`** | +44.7% | 4.27 | 4.73 | **`4.75`** | +0.4% | 6.28 | 75.7% |
| Gemma-4-31B | `q8_0` | 32K | 51.5 | 59.9 | **`93.9`** | +56.8% | 4.21 | 4.42 | **`4.49`** | +1.6% | 5.95 | 75.5% |
| Qwen4-35B-A3B | `f16` | 0 | 477.6 | 558.1 | **`683.4`** | +22.5% | 21.93 | 24.50 | **`26.53`** | +8.3% | 36.17 | 73.3% |
| Qwen4-35B-A3B | `f16` | 8K | 363.3 | 461.3 | **`572.2`** | +24.0% | 21.40 | 23.59 | **`25.46`** | +7.9% | 35.68 | 71.4% |
| Qwen4-35B-A3B | `f16` | 32K | 381.3 | 411.6 | **`539.7`** | +31.1% | 20.08 | 22.75 | **`24.78`** | +8.9% | 35.52 | 69.8% |
| Qwen4-35B-A3B | `q8_0` | 0 | 463.5 | 552.1 | **`680.4`** | +23.2% | 22.96 | 24.85 | **`26.33`** | +6.0% | 36.18 | 72.8% |
| Qwen4-35B-A3B | `q8_0` | 8K | 362.6 | 465.4 | **`618.2`** | +32.8% | 19.86 | 24.16 | **`25.51`** | +5.6% | 35.92 | 71.0% |
| Qwen4-35B-A3B | `q8_0` | 32K | 382.7 | 412.8 | **`588.0`** | +42.4% | 16.57 | 23.32 | **`25.23`** | +8.2% | 35.83 | 70.4% |
| Muse-Glimmer-1.5-30B | `f16` | 0 | 120.3 | 119.0 | **`188.5`** | +56.7% | 5.86 | 6.17 | **`6.25`** | +1.3% | 8.04 | 77.7% |
| Muse-Glimmer-1.5-30B | `f16` | 8K | 104.5 | 121.0 | **`174.5`** | +44.2% | 5.67 | 6.13 | **`6.15`** | +0.3% | 7.94 | 77.4% |
| Muse-Glimmer-1.5-30B | `f16` | 32K | 109.4 | 105.3 | **`152.5`** | +39.5% | 4.65 | 6.00 | **`6.02`** | +0.3% | 7.77 | 77.4% |
| Muse-Glimmer-1.5-30B | `q8_0` | 0 | 121.8 | 129.8 | **`191.9`** | +47.8% | 5.83 | 6.21 | **`6.34`** | +2.1% | 8.04 | 78.9% |
| Muse-Glimmer-1.5-30B | `q8_0` | 8K | 103.7 | 120.0 | **`179.8`** | +49.8% | 5.07 | 6.09 | **`6.16`** | +1.1% | 7.99 | 77.1% |
| Muse-Glimmer-1.5-30B | `q8_0` | 32K | 110.8 | 106.6 | **`146.8`** | +32.5% | 5.58 | 6.05 | **`6.08`** | +0.5% | 7.90 | 77.0% |

## Plain vs. Speculative Decoding (`llama-server`, `-c 32768`, `--temp 0`, `n=256`)

| Model | KV | Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 336 | 5.28 | 5.17 | **`5.42`** | +2.7% | - |
| Qwen3.8-27B | `f16` | plain | 11,478 | 4.53 | 5.02 | **`5.03`** | +0.2% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 336 | 17.92 | 17.40 | **`19.54`** | +9.0% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,478 | 7.88 | 7.29 | **`8.05`** | +2.2% | 29.1% / 28.6% / 27.8% |
| Qwen3.8-27B | `q8_0` | plain | 336 | 4.66 | 5.00 | **`5.19`** | +3.8% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,478 | 4.52 | 4.97 | **`5.31`** | +6.8% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 336 | 17.88 | 17.25 | **`19.60`** | +9.6% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,478 | 7.89 | 6.72 | **`8.09`** | +2.5% | 29.1% / 28.7% / 27.7% |
| Inkling-2-Mini | `f16` | plain | 329 | 18.22 | 18.33 | **`19.11`** | +4.3% | - |
| Inkling-2-Mini | `f16` | plain | 12,476 | 12.97 | 16.83 | **`17.27`** | +2.6% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 329 | 18.48 | 17.63 | **`20.62`** | +11.6% | 54.1% / 54.1% / 54.1% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,476 | 14.68 | 16.85 | **`19.57`** | +16.1% | 45.5% / 52.8% / 55.0% |
| Inkling-2-Mini | `q8_0` | plain | 329 | 17.94 | 18.19 | **`19.22`** | +5.7% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,476 | 15.61 | 17.27 | **`17.67`** | +2.3% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 329 | 18.23 | 18.73 | **`21.48`** | +14.7% | 53.3% / 60.4% / 63.1% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,476 | 15.93 | 15.68 | **`18.07`** | +13.4% | 49.8% / 44.8% / 44.8% |
| Gemma-4-31B | `f16` | plain | 312 | 4.04 | 4.34 | **`4.36`** | +0.5% | - |
| Gemma-4-31B | `f16` | plain | 13,460 | 3.15 | 4.26 | **`4.32`** | +1.4% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 312 | 15.42 | 14.06 | **`17.14`** | +11.2% | 61.2% / 61.2% / 61.2% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,460 | 11.73 | 11.65 | **`14.50`** | +23.6% | 60.1% / 62.0% / 59.6% |
| Gemma-4-31B | `q8_0` | plain | 312 | 4.25 | 4.42 | **`4.47`** | +1.1% | - |
| Gemma-4-31B | `q8_0` | plain | 13,460 | 3.48 | 4.41 | **`4.60`** | +4.3% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 312 | 15.49 | 14.62 | **`17.63`** | +13.8% | 62.6% / 61.2% / 62.7% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,460 | 11.97 | 11.99 | **`14.40`** | +20.1% | 58.8% / 59.6% / 55.7% |
| Qwen4-35B-A3B | `f16` | plain | 307 | 22.40 | 24.02 | **`24.86`** | +3.5% | - |
| Qwen4-35B-A3B | `f16` | plain | 11,448 | 22.00 | 23.25 | **`24.07`** | +3.5% | - |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 307 | 26.97 | 31.14 | **`31.50`** | +1.2% | 57.1% / 68.7% / 65.5% |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 11,448 | 27.57 | 28.38 | **`28.63`** | +0.9% | 64.1% / 59.2% / 60.4% |
| Qwen4-35B-A3B | `q8_0` | plain | 307 | 21.96 | 24.51 | **`24.80`** | +1.2% | - |
| Qwen4-35B-A3B | `q8_0` | plain | 11,448 | 19.84 | 23.79 | **`24.34`** | +2.3% | - |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 307 | 26.98 | 30.37 | **`30.82`** | +1.5% | 56.2% / 66.5% / 65.2% |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 11,420 | 27.31 | 31.84 | **`32.91`** | +3.4% | 68.4% / 71.4% / 69.2% |
| Muse-Glimmer-1.5-30B | `f16` | DFlash2 (n=15) | 424 | 52.32 | 40.95 | **`64.99`** | +24.2% | 99.6% / 99.6% / 99.6% |
| Muse-Glimmer-1.5-30B | `f16` | DFlash2 (n=15) | 9,167 | 10.12 | 7.44 | **`11.71`** | +15.7% | 16.7% / 13.8% / 14.3% |
| Muse-Glimmer-1.5-30B | `q8_0` | DFlash2 (n=15) | 424 | 51.78 | 40.71 | **`64.67`** | +24.9% | 99.6% / 99.6% / 99.6% |
| Muse-Glimmer-1.5-30B | `q8_0` | DFlash2 (n=15) | 9,167 | 9.29 | 8.10 | **`11.71`** | +26.0% | 15.4% / 15.6% / 14.6% |

## Multimodal Vision (`llama-server`, `mmproj`, `f16` KV)

End-to-end multimodal prompt evaluation latency (ViT image encode + LLM prefill, lower is better; `vs Best` = `min(ROCm, Vulkan) / SPASM - 1`) using `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`50`-layer `Q4_1`/`Q8_0` ViT, `-mmdev SPASM0`):

| Model | Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B | `448×448` (424 tok) | 5,275.7 ms | 4,943.5 ms | **`3,968.1 ms`** | +24.6% |
| Muse-Glimmer-1.5-30B | `896×896` (1,192 tok) | 17,540.1 ms | 13,480.6 ms | **`10,728.3 ms`** | +25.7% |

## Deep-Context Sweep (`64K` / `128K` / `256K`, `pp2048` / `tg128`)

Measured across all 5 models (`-ngl 99 -fa on -b 2048 -ub 1024`, `swa_full = false`) using a `libllama` KV-state expansion harness (prefilling 2,048 real tokens and expanding all full-attention KV sections + shifting SWA / recurrent cell positions via `llama_state_seq_{get,set}_data`, validated within <1–2% of `llama-bench` at `d=32K` on all 5 models so the full `64K`–`256K` KV cache is live in GPU memory with real finite values). Depths are capped per model to stay comfortably within the 64 GiB unified-memory budget (skipping configurations that risk host OOM on ROCm's `256K` workspace / KV-restore footprint: `Qwen3.8-27B` `256K`, `Inkling-2-Mini` `f16 256K`, `Gemma-4-31B` `f16 128K` / `256K`, and `Qwen4-35B-A3B` `256K`).

| Model | KV | Depth | KV State | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 64K | 4.15 GiB | 53.2 | 76.5 | **`97.2`** | +27.0% | 3.93 | 4.42 | **`4.45`** | +0.7% | 5.66 | 78.6% |
| Qwen3.8-27B | `f16` | 128K | 8.15 GiB | 34.8 | 57.5 | **`66.9`** | +16.3% | 3.06 | 3.74 | **`3.77`** | +0.8% | 4.71 | 80.0% |
| Qwen3.8-27B | `q8_0` | 64K | 2.27 GiB | 53.3 | 77.0 | **`95.8`** | +24.5% | 3.25 | 4.71 | **`4.80`** | +1.9% | 6.26 | 76.7% |
| Qwen3.8-27B | `q8_0` | 128K | 4.40 GiB | 35.0 | 58.0 | **`64.3`** | +10.8% | 2.02 | 4.15 | **`4.25`** | +2.4% | 5.59 | 76.0% |
| Inkling-2-Mini | `f16` | 64K | 2.16 GiB | 107.0 | 178.0 | **`271.7`** | +52.6% | 8.35 | 13.04 | **`13.95`** | +7.0% | 18.81 | 74.2% |
| Inkling-2-Mini | `f16` | 128K | 4.16 GiB | 43.6 | 133.8 | **`206.6`** | +54.4% | 5.17 | 10.17 | **`10.81`** | +6.3% | 14.08 | 76.8% |
| Inkling-2-Mini | `q8_0` | 64K | 1.15 GiB | 107.8 | 178.0 | **`265.9`** | +49.4% | 11.86 | 14.06 | **`15.42`** | +9.7% | 22.68 | 68.0% |
| Inkling-2-Mini | `q8_0` | 128K | 2.21 GiB | 72.8 | 135.1 | **`199.9`** | +48.0% | 8.00 | 11.49 | **`13.71`** | +19.3% | 18.65 | 73.5% |
| Inkling-2-Mini | `q8_0` | 256K | 4.34 GiB | 42.7 | 90.3 | **`137.5`** | +52.3% | 4.46 | 8.22 | **`9.21`** | +12.0% | 13.77 | 66.9% |
| Gemma-4-31B | `f16` | 64K | 5.78 GiB | 31.4 | 41.9 | **`69.1`** | +64.9% | 3.65 | 3.76 | **`3.85`** | +2.4% | 4.89 | 78.7% |
| Gemma-4-31B | `q8_0` | 64K | 3.07 GiB | 31.4 | 44.5 | **`68.5`** | +53.9% | 3.82 | 4.01 | **`4.17`** | +4.0% | 5.55 | 75.1% |
| Gemma-4-31B | `q8_0` | 128K | 5.73 GiB | 18.6 | TDR† | **`30.9`** | +66.1% | 3.24 | TDR† | **`3.63`** | +12.0% | 4.91 | 73.9% |
| Qwen4-35B-A3B | `f16` | 64K | 1.63 GiB | 341.3 | 389.7 | **`527.8`** | +35.4% | 19.81 | 21.48 | **`24.24`** | +12.8% | 35.30 | 68.7% |
| Qwen4-35B-A3B | `f16` | 128K | 3.19 GiB | 303.3 | 356.1 | **`478.0`** | +34.2% | 18.15 | 19.76 | **`23.15`** | +17.2% | 34.87 | 66.4% |
| Qwen4-35B-A3B | `q8_0` | 64K | 0.89 GiB | 320.6 | 389.5 | **`554.4`** | +42.3% | 11.65 | 22.08 | **`24.59`** | +11.4% | 35.71 | 68.9% |
| Qwen4-35B-A3B | `q8_0` | 128K | 1.73 GiB | 296.0 | 354.8 | **`492.9`** | +38.9% | 6.71 | 20.78 | **`24.07`** | +15.8% | 35.47 | 67.9% |
| Muse-Glimmer-1.5-30B | `f16` | 64K | 0.89 GiB | 87.3 | 94.9 | **`131.0`** | +38.0% | 5.56 | 5.82 | **`5.86`** | +0.7% | 7.56 | 77.5% |
| Muse-Glimmer-1.5-30B | `f16` | 128K | 1.70 GiB | 68.1 | 77.4 | **`102.4`** | +32.3% | 5.24 | 5.53 | **`5.57`** | +0.7% | 7.17 | 77.7% |
| Muse-Glimmer-1.5-30B | `f16` | 256K | 3.33 GiB | 47.5 | 55.4 | **`71.0`** | +28.1% | 4.83 | 5.00 | **`5.04`** | +0.8% | 6.49 | 77.7% |
| Muse-Glimmer-1.5-30B | `q8_0` | 64K | 0.47 GiB | 87.8 | 95.0 | **`131.1`** | +38.0% | 5.48 | 5.94 | **`5.97`** | +0.5% | 7.78 | 76.7% |
| Muse-Glimmer-1.5-30B | `q8_0` | 128K | 0.91 GiB | 68.0 | 77.0 | **`102.4`** | +33.0% | 5.10 | 5.74 | **`5.76`** | +0.3% | 7.55 | 76.3% |
| Muse-Glimmer-1.5-30B | `q8_0` | 256K | 1.77 GiB | 47.4 | 56.1 | **`71.5`** | +27.4% | 4.48 | 5.32 | **`5.39`** | +1.3% | 7.14 | 75.5% |

† On `Gemma-4-31B q8_0 128K` (`d=512` global attention), Vulkan/RADV hit a GPU TDR (`device lost`) during `pp2048`, so `vs Best` compares SPASM against ROCm.

## 4-Bit KV Cache Support (`K8V4` & `K4V4`)

SPASM provides full-speed native prefill, decode, and speculative-verify support for mixed **`K8V4`** (`-ctk q8_0 -ctv q4_0`) and full 4-bit **`K4V4`** (`-ctk q4_0 -ctv q4_0`) KV caches:
- **Prefill (`nq >= 16`):** `cpy_q4_0_f16.spasm` (`.arch gfx1201`, shared across RDNA 3.5 & RDNA 4) dequantizes `Q4_0` K/V once into F16 scratch so all WMMA prefill kernels (`128`/`256`/`512`/`512_bq32`) run at peak F16 WMMA throughput.
- **Decode (`nq = 1`):** 6 native RDNA 3.5 Wave64 2×-pipelined kernels (`flash_attn_{k8v4,k4v4}_rdna35_gqa{3,6,8}_vec.spasm`, `65–138` VGPRs) using 4B-aligned `global_load_b64` for `Q4_0` (zero `u16` scale loads), hardware `v_dot4_i32_i8` with borrow-free nibble→int8 unpack (`((n + 0x78) ^ 0x80)`), `D=512` Wave64 with `K==V` dedup (`Gemma-4-31B`), relative position bias (`Inkling-2-Mini`), and split-half coalesced `O` stores; plus upgraded `flash_attn_gqa8_vec_512.spasm` (`.arch gfx1201`) for cross-arch `D=512`.
- **High-GQA / Speculative Verify (`D <= 128`, `rk2 = 16` or `nq = 2..16`):** Native on-the-fly `Q4_0` K/V unpack in 1-wave `flash_attn_rdna35_gqa_wmma_128.spasm` (`Muse-Glimmer-1.5-30B` `rk2 = 16` and `DFlash2 n=15`).

### Deep-Context Throughput (`bench_deep_ctx`, SPASM `q8_0` vs `k8v4` vs `q4_0`)

| Model | Depth | `q8_0` State / pp2048 / tg | `k8v4` State / pp2048 / tg | `q4_0` State / pp2048 / tg | `k8v4` vs `q8_0` tg | `q4_0` vs `q8_0` tg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | 32K | 0.62 GiB / 317.1 / 18.25 | 0.47 GiB / 315.6 / **`18.72`** | 0.33 GiB / 316.2 / **`19.29`** | +2.6% | +5.7% |
| Inkling-2-Mini | 128K | 2.21 GiB / 201.2 / 13.70 | 1.69 GiB / 200.6 / **`14.85`** | 1.17 GiB / 199.6 / **`16.17`** | +8.4% | +18.0% |
| Inkling-2-Mini | 256K | 4.34 GiB / 134.4 / 10.22 | 3.32 GiB / 137.0 / **`11.55`** | 2.30 GiB / 137.8 / **`13.22`** | **+13.0%** | **+29.4%** |
| Qwen3.8-27B | 32K | 1.21 GiB / 123.4 / 5.21 | 0.96 GiB / 123.3 / **`5.29`** | 0.71 GiB / 123.3 / **`5.35`** | +1.5% | +2.7% |
| Qwen3.8-27B | 128K | 4.40 GiB / 64.3 / 4.31 | 3.40 GiB / 64.4 / **`4.62`** | 2.40 GiB / 64.5 / **`4.78`** | **+7.2%** | **+10.9%** |
| Muse-Glimmer-1.5-30B | 64K | 0.47 GiB / 131.5 / 6.11 | 0.36 GiB / 132.5 / **`6.15`** | 0.25 GiB / 132.6 / **`6.18`** | +0.7% | +1.1% |
| Muse-Glimmer-1.5-30B | 128K | 0.91 GiB / 100.1 / 5.90 | 0.69 GiB / 100.1 / **`5.96`** | 0.48 GiB / 100.1 / **`6.03`** | +1.0% | +2.2% |
| Gemma-4-31B | 32K | 1.74 GiB / 90.6 / 4.62 | 1.33 GiB / 90.6 / **`4.71`** | 0.92 GiB / 91.2 / **`4.73`** | +1.9% | +2.4% |
| Gemma-4-31B | 64K | 3.07 GiB / 66.5 / 4.26 | 2.35 GiB / 67.6 / **`4.44`** | 1.63 GiB / 66.3 / **`4.44`** | +4.2% | +4.2% |
| Gemma-4-31B | 128K | 5.73 GiB / 43.2 / 3.68 | 4.38 GiB / 43.3 / **`3.89`** | 3.03 GiB / 43.2 / **`3.92`** | **+5.7%** | **+6.5%** |

### 4-Bit KV Numerical Fidelity (`check_kld.py`, SPASM vs CPU `f16` Baseline, `c=512`)

| Model | Mode | `q8_0` KLD (Top-1) | `k8v4` KLD (Top-1) | `q4_0` KLD (Top-1) |
| --- | --- | ---: | ---: | ---: |
| Inkling-2-Mini (`2` chunks) | prefill / decode | 0.00216 (98.2%) / 0.00182 (98.4%) | **0.00472 (97.3%) / 0.00460 (97.7%)** | 0.00773 (94.7%) / 0.00702 (96.1%) |
| Qwen3.8-27B (`1` chunk) | prefill / decode | 0.00136 (99.2%) / 0.00159 (99.2%) | **0.00215 (98.8%) / 0.00241 (98.8%)** | 0.00299 (98.4%) / 0.00364 (97.7%) |
| Muse-Glimmer-1.5-30B (`1` chunk) | prefill / decode | 0.00136 (97.7%) / 0.00142 (98.4%) | **0.00342 (97.3%) / 0.00343 (96.9%)** | 0.00928 (94.9%) / 0.01051 (95.7%) |
| Gemma-4-31B‡ (`1` chunk) | prefill / decode | 0.00959 (98.0%) / 0.00718 (97.3%) | **0.02449 (95.3%) / 0.02862 (95.7%)** | 0.02917 (95.7%) / 0.06081 (95.3%) |

`k8v4` (`-ctk q8_0 -ctv q4_0`) cuts KV memory by **~24%** vs `q8_0` (**~62%** vs `f16`), lifts 128K–256K decode by **+5.7%–13.0%**, and keeps Mean KLD within **`0.0021–0.0047`** (`96.9%–98.8%` top-1 agreement vs CPU `f16`) on Qwen3.8, Inkling, and Muse-Glimmer (Vulkan cross-checks on Inkling `k8v4`/`q4_0` and Gemma-4 `q4_0` confirm SPASM matches Vulkan KLD within noise).

## Numerical Fidelity (Perplexity & KL Divergence vs. CPU)

Measured with [`tools/check_kld.py`](tools/check_kld.py) using `llama-perplexity`'s built-in `--save-all-logits` / `--kl-divergence` against a single cached **CPU `f16`-KV baseline** (`-dev none -ngl 0 -fa on -ctk f16 -ctv f16`) on `wikitext-2-raw/wiki.test.raw`. Every model is tested in both **prefill** (`-b 512 -ub 512`, `2` chunks = `510` scored tokens) and **single-token decode** (`-b 1 -ub 1`, `1` chunk = `255` scored tokens, forcing every token through `N=1` decode GEMV, `MUL_MAT_ID`, fused graph ops, and decode FlashAttention) across both `f16` and `q8_0` KV caches, plus a `4K`-context prefill check on `Qwen4-35B-A3B` (`2,047` scored tokens) so QSA `LIGHTNING_INDEXER` + `TOP_K` actively prunes 50% of the KV cache. Lower KLD is closer to CPU.

| Model | Mode | KV | CPU PPL | ROCm KLD | Vulkan KLD | SPASM KLD | PPL (R / V / S) | Same Top-1 (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | prefill | `f16` | 6.131 | 0.00196 | 0.00194 | **`0.00176`** | 6.137 / 6.137 / 6.140 | 98.4% / 98.0% / 98.2% |
| Qwen3.8-27B | prefill | `q8_0` | 6.131 | 0.00197 | 0.00179 | **`0.00177`** | 6.130 / 6.140 / 6.138 | 98.2% / 98.6% / 98.4% |
| Qwen3.8-27B | decode | `f16` | 4.330 | 0.00164 | 0.00146 | `0.00152` | 4.322 / 4.323 / 4.315 | 99.2% / 99.2% / 98.8% |
| Qwen3.8-27B | decode | `q8_0` | 4.330 | 0.00157 | 0.00139 | `0.00152` | 4.324 / 4.327 / 4.318 | 98.8% / 99.2% / 99.6% |
| Inkling-2-Mini | prefill | `f16` | 6.466 | 0.00236 | 0.00185 | **`0.00150`** | 6.442 / 6.457 / 6.481 | 97.1% / 98.0% / 98.0% |
| Inkling-2-Mini | prefill | `q8_0` | 6.466 | 0.00172 | 0.00206 | `0.00181` | 6.476 / 6.478 / 6.467 | 98.2% / 97.5% / 98.4% |
| Inkling-2-Mini | decode | `f16` | 5.274 | 0.00150 | 0.00149 | **`0.00136`** | 5.260 / 5.240 / 5.272 | 98.4% / 99.2% / 98.8% |
| Inkling-2-Mini | decode | `q8_0` | 5.274 | 0.00132 | 0.00174 | `0.00162` | 5.245 / 5.271 / 5.222 | 98.4% / 98.4% / 98.8% |
| Gemma-4-31B‡ | prefill | `f16` | 14.466 | 0.01207 | 0.00802 | `0.00924` | 16.636 / 16.543 / 16.717 | 96.5% / 97.6% / 98.0% |
| Gemma-4-31B‡ | prefill | `q8_0` | 14.466 | 0.01039 | 0.00935 | **`0.00858`** | 16.772 / 16.671 / 16.612 | 96.5% / 98.4% / 98.0% |
| Gemma-4-31B‡ | decode | `f16` | 14.466 | 0.00944 | 0.01117 | **`0.00751`** | 16.425 / 16.600 / 16.469 | 97.6% / 97.6% / 97.6% |
| Gemma-4-31B‡ | decode | `q8_0` | 14.466 | 0.00826 | 0.01156 | `0.00953` | 16.530 / 16.796 / 16.702 | 97.6% / 97.6% / 97.6% |
| Qwen4-35B-A3B | prefill | `f16` | 4.749 | 0.02059 | 0.01914 | `0.02049` | 4.742 / 4.758 / 4.733 | 94.7% / 94.9% / 93.5% |
| Qwen4-35B-A3B | prefill | `q8_0` | 4.749 | 0.02251 | 0.02216 | `0.02662` | 4.741 / 4.742 / 4.739 | 94.5% / 93.5% / 93.9% |
| Qwen4-35B-A3B | decode | `f16` | 3.711 | 0.02258 | 0.02585 | **`0.01864`** | 3.769 / 3.672 / 3.715 | 94.9% / 93.7% / 94.5% |
| Qwen4-35B-A3B | decode | `q8_0` | 3.711 | 0.02178 | 0.02425 | `0.02220` | 3.713 / 3.667 / 3.722 | 95.7% / 94.5% / 94.9% |
| Qwen4-35B-A3B (`4K` QSA) | prefill | `f16` | 7.817 | 0.02073 | 0.01870 | `0.02199` | 7.803 / 7.831 / 7.792 | 93.8% / 93.5% / 93.5% |
| Qwen4-35B-A3B (`4K` QSA) | prefill | `q8_0` | 7.817 | 0.02019 | 0.02066 | `0.02143` | 7.812 / 7.887 / 7.837 | 93.8% / 93.0% / 93.1% |
| Muse-Glimmer-1.5-30B | prefill | `f16` | 5.632 | 0.00175 | 0.00164 | **`0.00152`** | 5.626 / 5.623 / 5.616 | 98.0% / 97.8% / 98.0% |
| Muse-Glimmer-1.5-30B | prefill | `q8_0` | 5.632 | 0.00180 | 0.00169 | **`0.00152`** | 5.628 / 5.628 / 5.614 | 97.6% / 98.0% / 97.7% |
| Muse-Glimmer-1.5-30B | decode | `f16` | 4.801 | 0.00138 | 0.00139 | **`0.00138`** | 4.785 / 4.778 / 4.780 | 98.4% / 98.4% / 98.8% |
| Muse-Glimmer-1.5-30B | decode | `q8_0` | 4.801 | 0.00144 | 0.00144 | **`0.00137`** | 4.787 / 4.787 / 4.768 | 98.8% / 98.4% / 98.4% |

Across all **22 configurations (66 runs)**, SPASM achieves the **lowest (or tied lowest) KLD vs. CPU in 10 / 22 configs** — beating or matching ROCm in `15 / 22` and Vulkan in `14 / 22` — with `0.0014–0.0019` mean KLD on dense/hybrid models (`Qwen3.8-27B`, `Inkling-2-Mini`, `Muse-Glimmer-1.5-30B`), `0.0075–0.0097` on `Gemma-4-31B`, and `0.0186–0.0266` on `Qwen4-35B-A3B` (where discrete `top-k` MoE routing flips set an identical `~0.02` GPU-vs-CPU floor across all three backends).

‡ `Gemma-4-31B-it` is evaluated on `1` chunk (`c=512`, `255` scored tokens) wrapped in Gemma 4's `<|turn>user...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>` header (raw WikiText-2 without turn tags is out-of-distribution for the `-it` checkpoint on all backends including CPU). Because `llama-perplexity`'s `--save-all-logits` quantizes reference log-probs to `uint16` clamped at `NLL <= 16.0` (`9 / 255` rare tokens exceed `16.0`), the stored `CPU PPL` reads `14.466` while ROCm, Vulkan, and SPASM all agree closely at `16.43–16.80`.

## Upstream `llama.cpp` `9835ebd03` Spot-Check (`f16`, `d=0`, `pp2048` / `tg128`)

Following the 153-commit upstream pull (`ca717f305 → 9835ebd03`, bringing Vulkan `#35000` larger MMV workgroups, ROCm `#34307` grouped MMVQ, `#35255` Inkling2 `OUT_PROD` depth-mix, `#35371` DFlash2 strided convs, and `#34944` in-place GLU) and SPASM's sink-driven backward matcher pre-pass (`plan_deferred_sink_fusions`), all three backends were re-checked head-to-head (`-ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 3`):

| Model | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | 235.1 | 303.6 | **`417.5`** | +37.5% | 18.46 | 19.49 | **`21.71`** | +11.4% |
| Qwen4-35B-A3B | 471.1 | 557.0 | **`697.1`** | +25.2% | 22.18 | 25.00 | **`26.03`** | +4.1% |
| Muse-Glimmer-1.5-30B | 126.1 | 129.6 | **`191.6`** | +47.8% | 4.79 | 6.02 | **`6.26`** | +4.0% |

SPASM maintains a clean sweep across all tested models while advancing `Inkling-2-Mini` (`417.5` pp / `21.71` tg), `Qwen4-35B-A3B` (`697.1` pp), and `Muse-Glimmer-1.5-30B` (`191.6` pp / `6.26` tg), with unchanged CPU-baseline KLD (`0.00166`/`0.00169` on `Inkling-2-Mini`, `0.02765`/`0.02260` on `Qwen4-35B-A3B`, `0.00153`/`0.00145` on `Muse-Glimmer-1.5-30B`).

## `NemoChonk-Nano-95B-A7B-Preview` (`IQ2_S`, `9835ebd03`)

Head-to-head benchmark of `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` (`31.70 GiB`, 95.19B total / ~7B active, 40 layers: 32 Gated Delta Product + 8 MQA-16 w/ `LIGHTNING_INDEXER` + 3-stream HyperConnections + 512-expert MoE `10/512` active, `3.10 GB` active weights + `50 MB` GDN state R+W = `3.15 GB` active base → `38.13 t/s` DRAM-pin roofline) run sequentially at `-ngl 99 -fa 1 -b 512 -ub 512 -p 512 -n 32 -r 3` on `llama.cpp 9835ebd03` to stay safely inside the 64 GiB unified RAM envelope:

| Model | Test | ROCm | Vulkan | SPASM | vs Best | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk-Nano-95B-A7B (`IQ2_S`) | `pp512` | 248.34 ± 0.76 | 240.93 ± 0.81 | **`256.33 ± 1.50`** | +3.2% | - | - |
| NemoChonk-Nano-95B-A7B (`IQ2_S`) | `tg32` | 20.27 ± 0.39 | 23.64 ± 0.06 | **`24.73 ± 0.04`** | +4.6% | 38.13 | 64.8% |

**Numerical fidelity (`wikitext-2-raw/wiki.test.raw`, `-c 512 --chunks 1`, vs. CPU `f16` baseline `PPL = 4.5460`):**

| Mode | KV | ROCm KLD | Vulkan KLD | SPASM KLD | PPL (R / V / S) | Same Top-1 (R / V / S) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| prefill (`b=512`) | `f16` | 0.00239 | 0.00246 | **`0.00209`** | 4.567 / 4.558 / 4.570 | 97.6% / 98.8% / **99.2%** |
| decode (`b=1`) | `f16` | - | - | **`0.00217`** | - / - / 4.597 | - / - / **98.8%** |

### 1M Native Context (`1,048,576` Live KV Cells, `SPASM0`)

Measured with [`tools/bench_deep_ctx.cpp`](tools/bench_deep_ctx.cpp) (disk-streamed KV state expansion, `-b 128 -ub 128 -fa 1 -ngl 99`, `793 MiB` GPU compute buffer) using `Q8_0`/`Q4_0` magic-FP16 `LIGHTNING_INDEXER` WMMA (`lightning_indexer_rdna35_wmma`) + Wave64 vector decode (`lightning_indexer_rdna35_vec`) + inferred-`n_kv_max` `TOP_K_MASK → FA` fusion (`fa_top_k_to_idx` + `flash_attn_rdna35_sparse_wmma_256` with native `Q8_0`/`Q4_0` K/V unpack):

| Depth | KV | KV + Indexer + RS | Total GPU Footprint | `pp512` (`ub=128`) | `tg32` | `4K` Active-Sparse PPL (`c=4096`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1M (`1,048,576`) | `q8_0` | 5.39 GiB | 36.34 GiB | **`65.66 t/s`** | **`16.68 t/s`** | **7.8497** (Vulkan `q8_0`: 7.8571; SPASM `f16`: 7.8478) |
| 1M (`1,048,576`) | `k8v4` | 4.39 GiB | 35.34 GiB | **`66.27 t/s`** | **`16.64 t/s`** | **7.8692** (+0.27% vs `f16`) |
| 1M (`1,048,576`) | `k4v4` | 2.89 GiB | 33.84 GiB | **`67.34 t/s`** | **`18.47 t/s`** | **7.8799** (+0.41% vs `f16`) |
