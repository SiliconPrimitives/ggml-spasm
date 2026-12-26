# Benchmarks — RDNA 3.5 APU (`AMD Radeon 890M`, `gfx1150`)

Full benchmark results on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs) across 6 models — the 4 models from the [RDNA 4 benchmarks](BENCHMARKS-RDNA4.md), `Muse-Glimmer-1.5-30B` (base, `DFlash2` `b=16` speculative decoding, and `mmproj` 50-layer ViT vision encoder), and `NemoChonk-Nano-95B-A7B-Preview` (`IQ2_S`, including `1M` native context, standalone `MXFP4` MTP draft head, and `mmproj` 30-layer Pixtral vision encoder). On Linux APUs, KFD backends (both SPASM and ROCm) allocate all GPU buffers in cached GTT (Linux system RAM), leaving the BIOS UMA VRAM carveout unused (only Vulkan/DRM allocates inside the carveout). See [APU Memory Configuration](README.md#apu-memory-configuration-linux--kfd) for BIOS carveout recommendations.

All head-to-head **ROCm vs. Vulkan vs. SPASM** tables standardize on **`q8_0` KV cache** (`-ctk q8_0 -ctv q8_0`), which is natively optimized across stock builds of all three backends (stock ROCm builds compile symmetric `f16`/`q8_0`/`q4_0` FA quants only, not mixed `k8v4`). SPASM's full **`f16` vs. `q8_0` vs. `k8v4` vs. `k4v4`** comparison — highlighting **`k8v4`** (`-ctk q8_0 -ctv q4_0`) as the practical sweet spot for accuracy vs. compactness — is reported in its own [KV Cache Quantization](#kv-cache-quantization-spasm-f16-vs-q8_0-vs-k8v4-vs-k4v4) section below.

SPASM wins **82 / 84 (97.6%)** head-to-head cells overall (**76 / 76** across the 5 primary models + base NemoChonk `llama-bench`): **30 / 30** `llama-bench` cells (`15 / 15` prefill `pp2048` and `15 / 15` decode `tg128` across `0`, `8K`, and `32K` depths), **24 / 24** deep-context cells (`64K`, `128K`, and `256K` across all 5 primary models), **18 / 18** primary `llama-server` cells (`8 / 8` plain and `10 / 10` speculative `MTP` / `DFlash2`), **4 / 4** multimodal vision cells (`Muse-Glimmer` & `NemoChonk` at `448×448` and `896×896`), and **6 / 8** `NemoChonk-Nano-95B-A7B` (`IQ2_S`) cells (`pp512`/`tg32`, `plain` code/long `pp`+`tg`, and `mtp(n=1)` long `pp`, with Vulkan ahead on `mtp(n=1)` `tg`).

## Test Environment

| Component | Specification |
| --- | --- |
| GPU | AMD Radeon 890M Graphics (`gfx1150`, RDNA 3.5 / Strix Point, 16 CUs, ~28 W sustained APU TDP) |
| CPU | AMD Ryzen AI 9 HX 370 (12 cores / 24 threads) |
| System / Memory | GPD G1628-04, 64 GiB LPDDR5X unified RAM (`16 GiB` BIOS carveout / `46.65 GiB` KFD GTT during the initial 5-model sweep; `4 GiB` carveout / `58.46 GiB` KFD GTT for the `9835ebd03` `q8_0` NemoChonk & `Qwen4 128K` updates) |
| OS | Fedora Linux 45 (Workstation Edition) |
| Kernel | `7.3.10-300.fc45.x86_64` |
| `llama.cpp` | commit `ca717f305` (full 5-model sweep) + commit `9835ebd03` (`NemoChonk-Nano-95B-A7B`, `Qwen4 128K`, and 3-model spot-check; SPASM, ROCm/HIP, and Vulkan all built from the same commit) |
| `ggml-spasm` | `531` kernels (RDNA 4->3.5 lowering including sink-driven backward fusion pre-pass `plan_deferred_sink_fusions` with O(1) `ref_table_node_idx` lookup, `unwrap_views`, and shared `spasm_check_dst_alias_ex` scratch staging across legacy `CONT(VIEW)` and modern `#35255`/`#35371`/`#34944` graphs; `IQ1–IQ3` dequant-to-F16 WMMA prefill, expert-grouped `IQ1–IQ3` `grp8` & `64×32×32` BF16 WMMA `MUL_MAT_ID` MoE prefill (`IQ1–IQ3` & `MXFP4`, preventing `ReLU² > 65504` FP16 overflow), RDNA 3.5 Wave64 4-row LDS-LUT overlapped-DRAM `IQ2–IQ3` 2D & 3D MoE decode + 2-row×4-col LDS-LUT `IQ2–IQ3` multi-column verification (`N=2..15`) + 2-row `IQ1_M`, fused clamped ReLU² softcap in `logit_softcap_f32` and 3-stream HyperConnections read/write `hc_read_rms_norm_mul_f32` / `hc_write_mix_f32`; `Q8_0`/`Q4_0` magic-FP16 `LIGHTNING_INDEXER` WMMA & Wave64 vector decode, inferred-`n_kv_max` `TOP_K_MASK → FA` fusion with target-`dst` VA-overlap guard and native `Q8_0`/`Q4_0` K/V unpack in `flash_attn_rdna35_sparse_wmma_256`; `0x64646464` `v_perm_b32` magic FP16 dequant across WMMA/MoE/FA/CPY kernels, fused attention output gate inside `flash_attn_split_reduce` + 3D-strided `sigmoid_strided_mul_f32`, 1-launch zero-LDS `attn_qkv_prep_f32` (`RMS_NORM+w+RoPE/NORMAL/MRoPE/IMRoPE+FWHT+SET_ROWS F16/Q8_0/Q4_0`) + `fwht_set_rows_q4_0`, dense zero-LDS `T16` fused `gate+up+SwiGLU/GeGLU -> Q8_1` (`Q4_K`/`Q5_K`/`IQ4_XS`, 4× X reuse), 0%-VRAM-overhead load-time `T16` 16-row weight repacking (`SPASM_REPACK`, default-on) across `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0`, streaming `b128` Wave32 register `TOP_K` & multi-WG parallel radix `TOP_K`, incremental coalesced `b128` `kpool_sync` shadow cache, 6 Wave64 `b96`/`b64` `v_dot4_i32_i8` `K8V4`/`K4V4` GQA decode kernels + native `Q4_0` in 1-wave `gqa_wmma_128`, Inkling2 interleaved graph fusions, coalesced `b128` GDN conv-state+`SSM_CONV`+`SiLU` & `DFlash2` grouped dynamic convolution, zero-LDS Wave64 fused MoE `gate+up+SwiGLU`, and 8-slot LRU PM4 command-buffer graph replay cache (`SPASM_GRAPH_REPLAY`, `5–16 us` host submit)) |
| `spasm` | RDNA 3.5 (`gfx1150`) assembler/lowering, native GFX11.5 PM4 compute queue with 2 MiB GPUVM VA alignment, PM4 command-buffer tee-capture & single-doorbell replay (`spasm_queue_capture_{begin,end}` / `spasm_queue_replay`), KFD hardware-interrupt sync (`AMDKFD_IOC_WAIT_EVENTS`), and GPU-cached GTT unified memory |
| ROCm / HIP | HIP `7.2.53211-9999` (`clang 22.0.0.rocm`) |
| Vulkan | Mesa `26.3.2` RADV STRIX1 (`Vulkan API 1.4.363`) |

## Methodology & Models

- All primary 5-model runs execute on a single idle GPU with `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024` (and `-c 32768`, `--temp 0`, `n=256` via `/v1/chat/completions` for `llama-server`).
- Throughput is reported in tokens/sec (`t/s`). The fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`. For memory-bound plain decode (`tg`), `Theo tg` is the hardware memory-bandwidth ceiling and `% Theo` is SPASM's achieved fraction (`SPASM tg / Theo tg`).
- Models:
  - `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
  - `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
  - `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`
  - `Qwen4-35B-A3B`: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards with lazy-loaded 20B PLE table + built-in `blk.40` MTP head)
  - `Muse-Glimmer-1.5-30B`: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`--spec-type draft-dflash2 --spec-draft-n-max 15`) + `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`50`-layer `Q4_1`/`Q8_0` ViT)
  - `NemoChonk-Nano-95B-A7B`: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` (`31.70 GiB`, 95.19B total / ~7B active, 32 Gated Delta Product + 8 MQA-16 w/ `LIGHTNING_INDEXER` + 3-stream HyperConnections + 512-expert MoE `10/512` active) + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.29 GiB`, `--spec-type draft-mtp --spec-draft-n-max 1`) + `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`1.70 GiB`, `30`-layer Pixtral vision encoder)

Note: KFD interrupt-driven sync reduces host CPU usage during decode from 99% to ~0.7%, freeing APU power budget within the ~28 W STAPM envelope while PM4 command-buffer graph replay cuts host submit latency ~150× (`1.1–2.1 ms → 5–16 us`) and 2 MiB GPUVM VA alignment eliminates TLB miss stalls across large unified-memory models. See [RDNA4-OPTIMIZATION-IDEAS.md](RDNA4-OPTIMIZATION-IDEAS.md) for how these wins translate to RDNA 4 (`640 GB/s`).

## Theoretical Decode Roofline

Single-token autoregressive decode (`tg128`) is memory-bandwidth bound: each generated token must stream all active model weights, recurrent state updates, and active KV cache entries from memory.

- **Hardware DRAM pin peak (`BW_peak`):** **`120.0 GB/s`** (decimal `10^9 B/s`), from the 128-bit LPDDR5X-7500 unified memory bus (`pp_dpm_mclk = 937.5 MHz`, `7500 MT/s × 16 B`).
- **Measured GPU streaming ceiling (`BW_stream`):** **`~89.5 GB/s`** (~74.6% of DRAM pin peak) on isolated single-op read microbenchmarks on this Radeon 890M (`SUM_ROWS F32` `89.3 GB/s`, `MUL_MAT Q8_0 N=1` `89.5 GB/s`, `MUL_MAT Q4_K N=1` `89.0 GB/s`) due to APU Infinity Fabric/UMC overhead and the ~28 W STAPM envelope. End-to-end dense decode reaches up to **`92–96 GB/s`** effective against `BW_peak` thanks to L2/cache reuse on activations and working sets.
- **Formula:**
  $$\text{Theo tg}(d) = \frac{\text{BW}_{\text{peak}}}{B_{\text{weights,active}} + B_{\text{state,rw}} + B_{\text{KV,active}}(d + n_{\text{tg}}/2)}$$
  computed directly from exact GGUF tensor headers via [`tools/calc_roofline.py`](tools/calc_roofline.py) (`python3 tools/calc_roofline.py --bw 120.0`):
  - Excludes 1-row embedding lookups (`token_embd.weight` when a separate `output.weight` exists, `per_layer_token_embd.weight`) and unexecuted `nextn` / MTP blocks; includes `token_embd.weight` when tied as the LM head (`Gemma-4-31B`).
  - Scales MoE `*_exps` tensors by $K/E$ (`8/128` on `Inkling-2-Mini`, `8/256` on `Qwen4-35B-A3B`, `10/512` on `NemoChonk-Nano-95B-A7B`) and looped blocks by `loop.count` (`3×` on `Inkling-2-Mini`).
  - Counts recurrent GDN/GDP state as read + write ($2\times$ F32 state) and active KV cache according to each model's attention geometry (full K+V, SWA-capped K+V, and sparse `top_k = 2048` K+V + indexer keys).

| Model | Active Weights | Recr State R+W | Active Base | KV / 1K (`q8_0`) | KV / 1K (`k8v4`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | 16.58 GB | 302 MB | 16.88 GB | 35.65 MB | 27.26 MB | 48 GDN + 16 full |
| Inkling-2-Mini | 4.06 GB | 0 MB | 4.06 GB | 17.83 MB | 13.63 MB | MoE 8/128, loop 3×, 40 SWA-1024 + 8 full |
| Gemma-4-31B | 18.31 GB | 0 MB | 18.31 GB | 44.56 MB | 34.08 MB | 50 SWA-1024 + 10 full, tied LM head |
| Qwen4-35B-A3B | 3.19 GB | 126 MB | 3.32 GB | 0.35 MB | 0.27 MB | MoE 8/256, 30 GDN + 10 full, QSA top-2048 |
| Muse-Glimmer-1.5-30B | 14.92 GB | 0 MB | 14.92 GB | 7.24 MB | 5.54 MB | 39 SWA-2048 + 13 full |
| NemoChonk-Nano-95B-A7B | 3.10 GB | 50 MB | 3.15 GB | 5.57 MB | 4.52 MB | MoE 10/512 (`IQ2_S`), 32 GDP + 8 MQA-16 top-2048 |

## Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, `q8_0` KV)

| Model | Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 0 | 134.6 | 122.3 | **`174.7`** | +29.8% | 5.25 | 5.41 | **`5.46`** | +0.9% | 7.11 | 76.8% |
| Qwen3.8-27B | 8K | 109.2 | 110.9 | **`153.0`** | +38.0% | 5.10 | 5.30 | **`5.33`** | +0.6% | 6.99 | 76.3% |
| Qwen3.8-27B | 32K | 78.3 | 93.1 | **`120.8`** | +29.8% | 4.13 | 5.04 | **`5.11`** | +1.4% | 6.66 | 76.8% |
| Inkling-2-Mini | 0 | 227.6 | 271.9 | **`402.2`** | +47.9% | 19.44 | 18.61 | **`21.39`** | +10.0% | 29.50 | 72.5% |
| Inkling-2-Mini | 8K | 215.4 | 259.4 | **`377.6`** | +45.6% | 17.94 | 17.91 | **`19.57`** | +9.1% | 27.95 | 70.0% |
| Inkling-2-Mini | 32K | 155.5 | 220.4 | **`327.2`** | +48.5% | 15.39 | 16.20 | **`18.27`** | +12.8% | 25.42 | 71.9% |
| Gemma-4-31B | 0 | 109.3 | 106.5 | **`153.7`** | +40.6% | 4.53 | 5.01 | **`5.17`** | +3.2% | 6.54 | 79.1% |
| Gemma-4-31B | 8K | 80.4 | 89.4 | **`129.4`** | +44.7% | 4.27 | 4.73 | **`4.75`** | +0.4% | 6.28 | 75.7% |
| Gemma-4-31B | 32K | 51.5 | 59.9 | **`93.9`** | +56.8% | 4.21 | 4.42 | **`4.49`** | +1.6% | 5.95 | 75.5% |
| Qwen4-35B-A3B | 0 | 463.5 | 552.1 | **`680.4`** | +23.2% | 22.96 | 24.85 | **`26.33`** | +6.0% | 36.18 | 72.8% |
| Qwen4-35B-A3B | 8K | 362.6 | 465.4 | **`618.2`** | +32.8% | 19.86 | 24.16 | **`25.51`** | +5.6% | 35.92 | 71.0% |
| Qwen4-35B-A3B | 32K | 382.7 | 412.8 | **`588.0`** | +42.4% | 16.57 | 23.32 | **`25.23`** | +8.2% | 35.83 | 70.4% |
| Muse-Glimmer-1.5-30B | 0 | 121.8 | 129.8 | **`191.9`** | +47.8% | 5.83 | 6.21 | **`6.34`** | +2.1% | 8.04 | 78.9% |
| Muse-Glimmer-1.5-30B | 8K | 103.7 | 120.0 | **`179.8`** | +49.8% | 5.07 | 6.09 | **`6.16`** | +1.1% | 7.99 | 77.1% |
| Muse-Glimmer-1.5-30B | 32K | 110.8 | 106.6 | **`146.8`** | +32.5% | 5.58 | 6.05 | **`6.08`** | +0.5% | 7.90 | 77.0% |

## Plain vs. Speculative Decoding (`llama-server`, `-c 32768`, `--temp 0`, `n=256`, `q8_0` KV)

| Model | Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | plain | 336 | 4.66 | 5.00 | **`5.19`** | +3.8% | - |
| Qwen3.8-27B | plain | 11,478 | 4.52 | 4.97 | **`5.31`** | +6.8% | - |
| Qwen3.8-27B | MTP (n=6) | 336 | 17.88 | 17.25 | **`19.60`** | +9.6% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | MTP (n=6) | 11,478 | 7.89 | 6.72 | **`8.09`** | +2.5% | 29.1% / 28.7% / 27.7% |
| Inkling-2-Mini | plain | 329 | 17.94 | 18.19 | **`19.22`** | +5.7% | - |
| Inkling-2-Mini | plain | 12,476 | 15.61 | 17.27 | **`17.67`** | +2.3% | - |
| Inkling-2-Mini | DFlash2 (n=2) | 329 | 18.23 | 18.73 | **`21.48`** | +14.7% | 53.3% / 60.4% / 63.1% |
| Inkling-2-Mini | DFlash2 (n=2) | 12,476 | 15.93 | 15.68 | **`18.07`** | +13.4% | 49.8% / 44.8% / 44.8% |
| Gemma-4-31B | plain | 312 | 4.25 | 4.42 | **`4.47`** | +1.1% | - |
| Gemma-4-31B | plain | 13,460 | 3.48 | 4.41 | **`4.60`** | +4.3% | - |
| Gemma-4-31B | MTP (n=6) | 312 | 15.49 | 14.62 | **`17.63`** | +13.8% | 62.6% / 61.2% / 62.7% |
| Gemma-4-31B | MTP (n=6) | 13,460 | 11.97 | 11.99 | **`14.40`** | +20.1% | 58.8% / 59.6% / 55.7% |
| Qwen4-35B-A3B | plain | 307 | 21.96 | 24.51 | **`24.80`** | +1.2% | - |
| Qwen4-35B-A3B | plain | 11,448 | 19.84 | 23.79 | **`24.34`** | +2.3% | - |
| Qwen4-35B-A3B | MTP (n=2) | 307 | 26.98 | 30.37 | **`30.82`** | +1.5% | 56.2% / 66.5% / 65.2% |
| Qwen4-35B-A3B | MTP (n=2) | 11,420 | 27.31 | 31.84 | **`32.91`** | +3.4% | 68.4% / 71.4% / 69.2% |
| Muse-Glimmer-1.5-30B | DFlash2 (n=15) | 424 | 51.78 | 40.71 | **`64.67`** | +24.9% | 99.6% / 99.6% / 99.6% |
| Muse-Glimmer-1.5-30B | DFlash2 (n=15) | 9,167 | 9.29 | 8.10 | **`11.71`** | +26.0% | 15.4% / 15.6% / 14.6% |

## Multimodal Vision (`llama-server`, `mmproj`)

End-to-end multimodal prompt evaluation latency (vision image encode + LLM prefill, lower is better; `vs Best` = `min(ROCm, Vulkan) / SPASM - 1`) with `-mmdev SPASM0`:
- `Muse-Glimmer-1.5-30B`: `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`50`-layer `Q4_1`/`Q8_0` ViT, `f16` KV)
- `NemoChonk-Nano-95B-A7B`: `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`30`-layer `Q8_0` Pixtral vision encoder, `q8_0` KV, `llama.cpp 9835ebd03`)

| Model | Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B | `448×448` (424 tok) | 5,275.7 ms | 4,943.5 ms | **`3,968.1 ms`** | +24.6% |
| Muse-Glimmer-1.5-30B | `896×896` (1,192 tok) | 17,540.1 ms | 13,480.6 ms | **`10,728.3 ms`** | +25.7% |
| NemoChonk-Nano-95B-A7B | `448×448` (294 tok) | 2,293.9 ms | 2,325.9 ms | **`2,061.1 ms`** | +11.3% |
| NemoChonk-Nano-95B-A7B | `896×896` (1,078 tok) | 8,652.8 ms | 7,648.5 ms | **`6,924.8 ms`** | +10.5% |

## Deep-Context Sweep (`64K` / `128K` / `256K`, `pp2048` / `tg128`, `q8_0` KV)

Measured across all 5 primary models (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024`, `swa_full = false`) using [`tools/bench_deep_ctx.cpp`](tools/bench_deep_ctx.cpp) (real finite KV state expansion via `llama_state_seq_{get,set}_data`, validated within <1–2% of `llama-bench` at `d=32K` on all 5 models).

| Model | Depth | KV State | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 64K | 2.27 GiB | 53.3 | 77.0 | **`95.8`** | +24.5% | 3.25 | 4.71 | **`4.80`** | +1.9% | 6.26 | 76.7% |
| Qwen3.8-27B | 128K | 4.40 GiB | 35.0 | 58.0 | **`64.3`** | +10.8% | 2.02 | 4.15 | **`4.25`** | +2.4% | 5.59 | 76.0% |
| Inkling-2-Mini | 64K | 1.15 GiB | 107.8 | 178.0 | **`265.9`** | +49.4% | 11.86 | 14.06 | **`15.42`** | +9.7% | 22.68 | 68.0% |
| Inkling-2-Mini | 128K | 2.21 GiB | 72.8 | 135.1 | **`199.9`** | +48.0% | 8.00 | 11.49 | **`13.71`** | +19.3% | 18.65 | 73.5% |
| Inkling-2-Mini | 256K | 4.34 GiB | 42.7 | 90.3 | **`137.5`** | +52.3% | 4.46 | 8.22 | **`9.21`** | +12.0% | 13.77 | 66.9% |
| Gemma-4-31B | 64K | 3.07 GiB | 31.4 | 44.5 | **`68.5`** | +53.9% | 3.82 | 4.01 | **`4.17`** | +4.0% | 5.55 | 75.1% |
| Gemma-4-31B | 128K | 5.73 GiB | 18.6 | TDR† | **`30.9`** | +66.1% | 3.24 | TDR† | **`3.63`** | +12.0% | 4.91 | 73.9% |
| Qwen4-35B-A3B | 64K | 0.89 GiB | 320.6 | 389.5 | **`554.4`** | +42.3% | 11.65 | 22.08 | **`24.59`** | +11.4% | 35.71 | 68.9% |
| Qwen4-35B-A3B | 128K | 1.73 GiB | 296.0 | 354.8 | **`539.2`** | +52.0% | 6.71 | 20.78 | **`24.43`** | +17.6% | 35.47 | 68.9% |
| Muse-Glimmer-1.5-30B | 64K | 0.47 GiB | 87.8 | 95.0 | **`131.1`** | +38.0% | 5.48 | 5.94 | **`5.97`** | +0.5% | 7.78 | 76.7% |
| Muse-Glimmer-1.5-30B | 128K | 0.91 GiB | 68.0 | 77.0 | **`102.4`** | +33.0% | 5.10 | 5.74 | **`5.76`** | +0.3% | 7.55 | 76.3% |
| Muse-Glimmer-1.5-30B | 256K | 1.77 GiB | 47.4 | 56.1 | **`71.5`** | +27.4% | 4.48 | 5.32 | **`5.39`** | +1.3% | 7.14 | 75.5% |

† On `Gemma-4-31B q8_0 128K` (`d=512` global attention), Vulkan/RADV hit a GPU TDR (`device lost`) during `pp2048`, so `vs Best` compares SPASM against ROCm.

## `NemoChonk-Nano-95B-A7B-Preview` (`IQ2_S`, `9835ebd03`, `q8_0` KV)

Head-to-head `llama-bench` (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 -p 512 -n 32 -r 3`, `llama.cpp 9835ebd03`):

| Model | Test | ROCm | Vulkan | SPASM | vs Best | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk-Nano-95B-A7B (`IQ2_S`) | `pp512` | 249.79 ± 1.98 | 243.11 ± 1.15 | **`261.17 ± 2.92`** | +4.6% | - | - |
| NemoChonk-Nano-95B-A7B (`IQ2_S`) | `tg32` | 20.70 ± 0.04 | 23.84 ± 0.02 | **`24.73 ± 0.04`** | +3.7% | 38.13 | 64.8% |

Head-to-head `llama-server` plain vs. standalone MTP (`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, `-c 16384 -b 512 -ub 512 --temp 0`, `n=256`, `q8_0` KV). Because the standalone MTP head stores its `262,144`-vocab `output.weight` in `Q8_0` (`855.6 MB`, ~`9.1 ms` minimum DRAM stream per draft step), `--spec-draft-n-max 1` is the optimal setting on all three backends (`n_max = 3` is slower than plain decode on all backends, with SPASM leading at `18.70 t/s` vs. ROCm `17.05` and Vulkan `17.08`, `+9.5%`):

| Mode & Prompt | Metric | ROCm | Vulkan | SPASM | vs Best | Accept (R / V / S) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `plain` — `code` (`54` tok) | `tg` | 20.40 | 23.42 | **`23.79`** | +1.6% | - |
| `mtp(n=1)` — `code` (`54` tok) | `tg` | 21.40 | **`24.31`** | 23.91 | -1.6% | 63.9% / 66.7% / 69.3% |
| `plain` — `long` (`8,912` tok) | `pp` / `tg` | 212.26 / 19.38 | 216.15 / 22.11 | **`244.69`** / **`23.64`** | +13.2% / +6.9% | - |
| `mtp(n=1)` — `long` (`8,912` tok) | `pp` / `tg` | 205.64 / 21.17 | 207.86 / **`23.84`** | **`221.65`** / 22.95 | +6.6% / -3.7% | 70.5% / 72.3% / 63.5% |

*(On `mtp(n=1)` long context, SPASM's per-step latency is faster than Vulkan — `71.2 ms/step` vs. `72.3 ms/step`, and `80.5 ms/step` on ROCm — with the decode gap due to lower draft acceptance `63.5%` vs. `72.3%` on that continuation.)*

## KV Cache Quantization (SPASM: `f16` vs. `q8_0` vs. `k8v4` vs. `k4v4`)

While the head-to-head tables above use `q8_0` for fair apples-to-apples comparison against stock ROCm and Vulkan builds, **`k8v4`** (`-ctk q8_0 -ctv q4_0`) is the recommended daily-driver setting on SPASM: it cuts KV memory by **~24% vs. `q8_0`** (**~62% vs. `f16`**), speeds up deep-context decode by up to **+13% over `q8_0`**, and keeps Mean KLD within **`0.0021–0.0047`** (`96.9%–98.8%` top-1 agreement vs. CPU `f16`) on Qwen3.8, Inkling, and Muse-Glimmer. For ultra-deep sparse contexts such as `NemoChonk` at **1M tokens**, **`k4v4`** (`-ctk q4_0 -ctv q4_0`) cuts total KV + indexer state to **`2.89 GiB`** and pushes 1M decode to **`18.47 t/s`** with only `+0.41%` PPL delta.

SPASM KV-quant kernel support:
- **Prefill (`nq >= 16`):** `cpy_q8_0_f16.spasm` & `cpy_q4_0_f16.spasm` (`.arch gfx1201`, shared across RDNA 3.5 & RDNA 4) dequantize `Q8_0`/`Q4_0` K/V into F16 scratch so all WMMA prefill kernels (`128`/`256`/`512`/`512_bq32`) run at peak F16 WMMA throughput.
- **Dense/SWA Decode (`nq = 1`):** 6 native RDNA 3.5 Wave64 2×-pipelined `v_dot4_i32_i8` kernels (`flash_attn_{k8v4,k4v4}_rdna35_gqa{3,6,8}_vec.spasm`) with 4B-aligned `global_load_b64` `Q4_0` loads, `D=512` `K==V` dedup (`Gemma-4-31B`), relative position bias (`Inkling-2-Mini`), plus native `Q4_0` K/V unpack in 1-wave `flash_attn_rdna35_gqa_wmma_128.spasm` (`Muse-Glimmer-1.5-30B` `rk2=16` & `DFlash2`).
- **Sparse/Indexer Attention (`D <= 256`):** `Q8_0`/`Q4_0` magic-FP16 dequant in `lightning_indexer_rdna35_wmma` (and RDNA 4 `lightning_indexer_wmma`), 2×-pipelined Wave64 `Q8_0`/`Q4_0` in `lightning_indexer_rdna35_vec`, and inferred-`n_kv_max` `TOP_K_MASK → FA` fusion with native `Q8_0`/`Q4_0` K/V unpack in `flash_attn_rdna35_sparse_wmma_256`.

### SPASM Throughput & State Size by KV Quantization (`bench_deep_ctx`)

| Model | Depth | `f16` State / pp / tg | `q8_0` State / pp / tg | `k8v4` State / pp / tg | `k4v4` State / pp / tg | `k8v4` vs `q8_0` tg | `k4v4` vs `q8_0` tg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | 32K | 1.15 GiB / 331.7 / 16.67 | 0.62 GiB / 317.1 / 18.25 | 0.47 GiB / 315.6 / **`18.72`** | 0.33 GiB / 316.2 / **`19.29`** | +2.6% | +5.7% |
| Inkling-2-Mini | 128K | 4.16 GiB / 206.6 / 10.81 | 2.21 GiB / 201.2 / 13.70 | 1.69 GiB / 200.6 / **`14.85`** | 1.17 GiB / 199.6 / **`16.17`** | +8.4% | +18.0% |
| Inkling-2-Mini | 256K | - | 4.34 GiB / 134.4 / 10.22 | 3.32 GiB / 137.0 / **`11.55`** | 2.30 GiB / 137.8 / **`13.22`** | **+13.0%** | **+29.4%** |
| Qwen3.8-27B | 32K | 2.25 GiB / 125.0 / 4.92 | 1.21 GiB / 123.4 / 5.21 | 0.96 GiB / 123.3 / **`5.29`** | 0.71 GiB / 123.3 / **`5.35`** | +1.5% | +2.7% |
| Qwen3.8-27B | 128K | 8.15 GiB / 66.9 / 3.77 | 4.40 GiB / 64.3 / 4.31 | 3.40 GiB / 64.4 / **`4.62`** | 2.40 GiB / 64.5 / **`4.78`** | **+7.2%** | **+10.9%** |
| Muse-Glimmer-1.5-30B | 64K | 0.89 GiB / 131.0 / 5.86 | 0.47 GiB / 131.5 / 6.11 | 0.36 GiB / 132.5 / **`6.15`** | 0.25 GiB / 132.6 / **`6.18`** | +0.7% | +1.1% |
| Muse-Glimmer-1.5-30B | 128K | 1.70 GiB / 102.4 / 5.57 | 0.91 GiB / 100.1 / 5.90 | 0.69 GiB / 100.1 / **`5.96`** | 0.48 GiB / 100.1 / **`6.03`** | +1.0% | +2.2% |
| Gemma-4-31B | 32K | 3.25 GiB / 96.2 / 4.26 | 1.74 GiB / 90.6 / 4.62 | 1.33 GiB / 90.6 / **`4.71`** | 0.92 GiB / 91.2 / **`4.73`** | +1.9% | +2.4% |
| Gemma-4-31B | 64K | 5.78 GiB / 69.1 / 3.85 | 3.07 GiB / 66.5 / 4.26 | 2.35 GiB / 67.6 / **`4.44`** | 1.63 GiB / 66.3 / **`4.44`** | +4.2% | +4.2% |
| Gemma-4-31B | 128K | - | 5.73 GiB / 43.2 / 3.68 | 4.38 GiB / 43.3 / **`3.89`** | 3.03 GiB / 43.2 / **`3.92`** | **+5.7%** | **+6.5%** |
| Qwen4-35B-A3B | 128K | 3.19 GiB / 478.0 / 23.15 | 1.73 GiB / 539.2 / **`24.43`** | 1.42 GiB / **`555.2`** / 24.29 | 0.95 GiB / **`559.5`** / 22.33* | -0.6% | -8.6%* |
| NemoChonk-Nano-95B (`pp512`/`tg32`, `ub=128`) | **1M** | - | 5.39 GiB / 65.7 / 16.68 | 4.39 GiB / 66.3 / 16.64 | 2.89 GiB / **`67.3`** / **`18.47`** | -0.2% | **+10.7%** |

\* On `Qwen4-35B-A3B` `k4v4`, `spasm_kpool_sync_shadow` currently compacts `f16`/`q8_0` pooled keys only (not `q4_0`), while `k8v4` retains the `q8_0` shadow cache and matches `q8_0` decode speed while cutting KV state by 18%.

### SPASM KV Quantization Numerical Fidelity (`check_kld.py`, vs. CPU `f16` Baseline, `c=512`)

| Model | Mode | `f16` KLD (Top-1) | `q8_0` KLD (Top-1) | `k8v4` KLD (Top-1) | `k4v4` KLD (Top-1) |
| --- | --- | ---: | ---: | ---: | ---: |
| Inkling-2-Mini (`2` chunks) | prefill / decode | 0.00150 (98.0%) / 0.00136 (98.8%) | 0.00216 (98.2%) / 0.00182 (98.4%) | **0.00472 (97.3%) / 0.00460 (97.7%)** | 0.00773 (94.7%) / 0.00702 (96.1%) |
| Qwen3.8-27B (`1` chunk) | prefill / decode | 0.00176 (98.2%) / 0.00152 (98.8%) | 0.00136 (99.2%) / 0.00159 (99.2%) | **0.00215 (98.8%) / 0.00241 (98.8%)** | 0.00299 (98.4%) / 0.00364 (97.7%) |
| Muse-Glimmer-1.5-30B (`1` chunk) | prefill / decode | 0.00152 (98.0%) / 0.00138 (98.8%) | 0.00136 (97.7%) / 0.00142 (98.4%) | **0.00342 (97.3%) / 0.00343 (96.9%)** | 0.00928 (94.9%) / 0.01051 (95.7%) |
| Gemma-4-31B‡ (`1` chunk) | prefill / decode | 0.00924 (98.0%) / 0.00751 (97.6%) | 0.00959 (98.0%) / 0.00718 (97.3%) | **0.02449 (95.3%) / 0.02862 (95.7%)** | 0.02917 (95.7%) / 0.06081 (95.3%) |

- **`NemoChonk-Nano-95B-A7B` `4K` active-sparse PPL (`wikitext-2`, `c=4096 > top_k=2048`):** SPASM `f16` = **`7.8478`**, `q8_0` = **`7.8497`** (vs. Vulkan `q8_0` `7.8571`), **`k8v4`** = **`7.8692`** (+0.27% vs `f16`), **`k4v4`** = **`7.8799`** (+0.41% vs `f16`).

## Cross-Backend Numerical Fidelity (Perplexity & KL Divergence vs. CPU `f16`)

Measured with [`tools/check_kld.py`](tools/check_kld.py) using `llama-perplexity`'s `--save-all-logits` / `--kl-divergence` against a single cached **CPU `f16`-KV baseline** (`-dev none -ngl 0 -fa on -ctk f16 -ctv f16`) on `wikitext-2-raw/wiki.test.raw`, in both **prefill** (`-b 512 -ub 512`) and **single-token decode** (`-b 1 -ub 1`), plus a `4K`-context QSA prefill check on `Qwen4-35B-A3B`. Lower KLD is closer to CPU.

| Model | Mode | KV | CPU PPL | ROCm KLD | Vulkan KLD | SPASM KLD | PPL (R / V / S) | Same Top-1 (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | prefill | `q8_0` | 6.131 | 0.00197 | 0.00179 | **`0.00177`** | 6.130 / 6.140 / 6.138 | 98.2% / 98.6% / 98.4% |
| Qwen3.8-27B | decode | `q8_0` | 4.330 | 0.00157 | 0.00139 | `0.00152` | 4.324 / 4.327 / 4.318 | 98.8% / 99.2% / 99.6% |
| Inkling-2-Mini | prefill | `q8_0` | 6.466 | 0.00172 | 0.00206 | `0.00181` | 6.476 / 6.478 / 6.467 | 98.2% / 97.5% / 98.4% |
| Inkling-2-Mini | decode | `q8_0` | 5.274 | 0.00132 | 0.00174 | `0.00162` | 5.245 / 5.271 / 5.222 | 98.4% / 98.4% / 98.8% |
| Gemma-4-31B‡ | prefill | `q8_0` | 14.466 | 0.01039 | 0.00935 | **`0.00858`** | 16.772 / 16.671 / 16.612 | 96.5% / 98.4% / 98.0% |
| Gemma-4-31B‡ | decode | `q8_0` | 14.466 | 0.00826 | 0.01156 | `0.00953` | 16.530 / 16.796 / 16.702 | 97.6% / 97.6% / 97.6% |
| Qwen4-35B-A3B | prefill | `q8_0` | 4.749 | 0.02251 | 0.02216 | `0.02662` | 4.741 / 4.742 / 4.739 | 94.5% / 93.5% / 93.9% |
| Qwen4-35B-A3B | decode | `q8_0` | 3.711 | 0.02178 | 0.02425 | `0.02220` | 3.713 / 3.667 / 3.722 | 95.7% / 94.5% / 94.9% |
| Qwen4-35B-A3B (`4K` QSA) | prefill | `q8_0` | 7.817 | 0.02019 | 0.02066 | `0.02143` | 7.812 / 7.887 / 7.837 | 93.8% / 93.0% / 93.1% |
| Muse-Glimmer-1.5-30B | prefill | `q8_0` | 5.632 | 0.00180 | 0.00169 | **`0.00152`** | 5.628 / 5.628 / 5.614 | 97.6% / 98.0% / 97.7% |
| Muse-Glimmer-1.5-30B | decode | `q8_0` | 4.801 | 0.00144 | 0.00144 | **`0.00137`** | 4.787 / 4.787 / 4.768 | 98.8% / 98.4% / 98.4% |
| NemoChonk-Nano-95B | prefill | `f16` | 4.546 | 0.00239 | 0.00246 | **`0.00209`** | 4.567 / 4.558 / 4.570 | 97.6% / 98.8% / 99.2% |
| NemoChonk-Nano-95B | decode | `f16` | 4.546 | - | - | **`0.00217`** | - / - / 4.597 | - / - / 98.8% |
| NemoChonk-Nano-95B | prefill (`2` ch) | `q8_0` | 5.865 | - | - | **`0.00236`** | - / - / 5.906 | - / - / 98.6% |
| NemoChonk-Nano-95B | decode (`1` ch) | `q8_0` | 4.546 | - | - | **`0.00222`** | - / - / 4.567 | - / - / 98.4% |

‡ `Gemma-4-31B-it` is evaluated on `1` chunk (`c=512`, `255` scored tokens) wrapped in Gemma 4's `<|turn>user...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>` header. Because `llama-perplexity`'s `--save-all-logits` quantizes reference log-probs to `uint16` clamped at `NLL <= 16.0` (`9 / 255` rare tokens exceed `16.0`), the stored `CPU PPL` reads `14.466` while ROCm, Vulkan, and SPASM all agree closely at `16.53–16.80`.

## Upstream `llama.cpp` `9835ebd03` Spot-Check (`f16`, `d=0`, `pp2048` / `tg128`)

Following the 153-commit upstream pull (`ca717f305 → 9835ebd03`, bringing Vulkan `#35000` larger MMV workgroups, ROCm `#34307` grouped MMVQ, `#35255` Inkling2 `OUT_PROD` depth-mix, `#35371` DFlash2 strided convs, and `#34944` in-place GLU) and SPASM's sink-driven backward matcher pre-pass (`plan_deferred_sink_fusions`), three models were re-checked head-to-head (`-ngl 99 -fa 1 -b 2048 -ub 1024 -p 2048 -n 128 -r 3`):

| Model | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini | 235.1 | 303.6 | **`417.5`** | +37.5% | 18.46 | 19.49 | **`21.71`** | +11.4% |
| Qwen4-35B-A3B | 471.1 | 557.0 | **`697.1`** | +25.2% | 22.18 | 25.00 | **`26.03`** | +4.1% |
| Muse-Glimmer-1.5-30B | 126.1 | 129.6 | **`191.6`** | +47.8% | 4.79 | 6.02 | **`6.26`** | +4.0% |

SPASM maintains a clean sweep across all tested models while advancing `Inkling-2-Mini` (`417.5` pp / `21.71` tg), `Qwen4-35B-A3B` (`697.1` pp), and `Muse-Glimmer-1.5-30B` (`191.6` pp / `6.26` tg), with unchanged CPU-baseline KLD (`0.00166`/`0.00169` on `Inkling-2-Mini`, `0.02765`/`0.02260` on `Qwen4-35B-A3B`, `0.00153`/`0.00145` on `Muse-Glimmer-1.5-30B`).
