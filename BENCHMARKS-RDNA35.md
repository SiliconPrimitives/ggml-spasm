# Benchmarks — RDNA 3.5 APU (`AMD Radeon 890M`, `gfx1150`)

Full benchmark results on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs) using the exact same 4 models and quantization files as the [RDNA 4 benchmarks](BENCHMARKS-RDNA4.md) (all models exceed the 16 GiB VRAM carveout and spill seamlessly into cached GTT unified memory).

SPASM wins **54 / 80** cells overall, including **24 / 24 (100%)** prefill (`pp2048`) configs across all 4 models and depths (`0`, `8K`, `32K`), **12 / 16** speculative decoding (`MTP` / `DFlash2`) configs, **19 / 20** cells on `Inkling-2-Mini`, and **10 / 12** `llama-bench` cells on `Qwen4-35B-A3B`.

## Test Environment

| Component | Specification |
| --- | --- |
| GPU | AMD Radeon 890M Graphics (`gfx1150`, RDNA 3.5 / Strix Point, 16 CUs, ~28 W sustained APU TDP) |
| CPU | AMD Ryzen AI 9 HX 370 (12 cores / 24 threads) |
| System / Memory | GPD G1628-04, 64 GiB LPDDR5X unified RAM (16 GiB VRAM carveout + 46.65 GiB GTT, 64,150 MiB reported to GPU) |
| OS | Fedora Linux 43 (Workstation Edition) |
| Kernel | `7.3.4-100.fc43.x86_64` |
| `llama.cpp` | commit `ca717f305` (SPASM, ROCm/HIP, and Vulkan all built from the same commit) |
| `ggml-spasm` | `379` kernels (RDNA 4->3.5 lowering + native RDNA 3.5 WMMA FA `256`/`512` prefill, GQA decode/verify, single-pass `b128` sparse-KV compacted gather, & Wave64 sub-group `b128` F16 FA decode `128`/`256`, WMMA `LIGHTNING_INDEXER`, Wave64 `N=1` `F32`/`F16`/`BF16`/`Q8_0`/`Q5_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS` + `MUL_MAT_ID` `Q8_0`/`Q6_K`/`IQ4_XS`/`Q2_K`, 8-wave multi-column `Q5_K`/`IQ4_XS` `v_dot4`, batched `b128` `CPY` transpose, single-pass register-cached `RMS_NORM`/`RMS_NORM_MUL`, and vectorized `SOFT_MAX`) |
| `spasm` | RDNA 3.5 (`gfx1150`) assembler/lowering, native GFX11.5 PM4 compute queue with KFD hardware-interrupt sync (`AMDKFD_IOC_WAIT_EVENTS`), and APU `GttCached` unified memory spillover |
| ROCm / HIP | HIP `6.4.43484-9999` (`clang 19.0.0git`) |
| Vulkan | Mesa `25.3.6` RADV (`Vulkan API 1.4.328`) |

## Methodology & Models

- All runs execute on a single idle GPU with `-ngl 99 -fa on -b 2048 -ub 1024` (and `-c 32768`, `--temp 0`, `n=256` via `/v1/chat/completions` for `llama-server`).
- Throughput is reported in tokens/sec (`t/s`). The fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`.
- Models:
  - `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
  - `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
  - `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`
  - `Qwen4-35B-A3B`: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards with lazy-loaded 20B PLE table + built-in `blk.40` MTP head)

Note: Under the ~28 W sustained STAPM power envelope of this compact APU, continuous back-to-back `pp2048` + `tg128` sweeps draw sustained thermal/power budget before decode begins (in back-to-back standalone `tg128` head-to-head runs under identical thermal conditions, SPASM matches or edges out Vulkan on `Qwen3.8-27B`: `5.29` vs. `5.22 t/s` peak, `4.60` vs. `4.59 t/s` 3-run avg; `Gemma-4-31B` reaches `4.94 t/s` standalone). KFD interrupt-driven sync reduces host CPU usage during decode from 99% to ~0.7%. Native Wave64 `N=1` decode (`Q8_0`, `F32`, `BF16`, `Q5_0`, `Q3_K`, `IQ4_NL`, `MUL_MAT_ID` `IQ4_XS`/`Q2_K`), sub-group `b128` F16 FlashAttention decode, and batched `CPY` transpose push `Qwen4-35B-A3B` decode to **`24.35 t/s`** (`f16`, `d=0`, +2.6% vs. Vulkan) and **`23.71 t/s`** (`q8_0`, `d=8K`, +1.6%), `Qwen4-35B-A3B` prefill to **`596.6 t/s`** (`q8_0`, `d=0`, +8.8%) and **`529.5 t/s`** (`q8_0`, `d=32K`, +33.1%), and `Inkling-2-Mini` `q8_0` decode to **`19.46 / 18.14 / 16.29 t/s`** (+5.0% to +11.2% vs. best).

## Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`)

| Model | KV | Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | 126.1 | 117.7 | **`164.1`** | +30.2% | 5.17 | **`5.38`** | 4.99 | -7.2% |
| Qwen3.8-27B | `f16` | 8K | 75.4 | 107.2 | **`148.4`** | +38.4% | 4.81 | **`5.23`** | 4.90 | -6.3% |
| Qwen3.8-27B | `f16` | 32K | 35.5 | 88.0 | **`117.6`** | +33.6% | 3.96 | **`4.83`** | 4.67 | -3.3% |
| Qwen3.8-27B | `q8_0` | 0 | 125.8 | 117.4 | **`162.9`** | +29.5% | 5.05 | **`5.38`** | 5.09 | -5.4% |
| Qwen3.8-27B | `q8_0` | 8K | 75.2 | 107.3 | **`148.2`** | +38.1% | 4.85 | **`5.25`** | 5.00 | -4.8% |
| Qwen3.8-27B | `q8_0` | 32K | 35.5 | 88.1 | **`116.0`** | +31.7% | 4.13 | **`4.91`** | 4.80 | -2.2% |
| Inkling-2-Mini | `f16` | 0 | 210.7 | 268.4 | **`284.8`** | +6.1% | **`18.85`** | 17.90 | 18.74 | -0.6% |
| Inkling-2-Mini | `f16` | 8K | 184.6 | 239.6 | **`254.9`** | +6.4% | 15.73 | 16.46 | **`16.98`** | +3.2% |
| Inkling-2-Mini | `f16` | 32K | 122.5 | 193.3 | **`208.3`** | +7.8% | 11.80 | 14.51 | **`15.32`** | +5.6% |
| Inkling-2-Mini | `q8_0` | 0 | 213.3 | 267.8 | **`303.9`** | +13.5% | 18.53 | 17.79 | **`19.46`** | +5.0% |
| Inkling-2-Mini | `q8_0` | 8K | 183.7 | 238.7 | **`265.2`** | +11.1% | 16.20 | 16.45 | **`18.14`** | +10.3% |
| Inkling-2-Mini | `q8_0` | 32K | 121.8 | 192.8 | **`202.9`** | +5.2% | 13.46 | 14.65 | **`16.29`** | +11.2% |
| Gemma-4-31B | `f16` | 0 | 81.9 | 100.4 | **`134.7`** | +34.1% | 4.16 | **`4.93`** | 4.52 | -8.3% |
| Gemma-4-31B | `f16` | 8K | 60.8 | 84.4 | **`109.8`** | +30.1% | 4.00 | **`4.60`** | 4.28 | -7.0% |
| Gemma-4-31B | `f16` | 32K | 46.4 | 57.2 | **`74.6`** | +30.4% | 3.78 | **`4.20`** | 4.08 | -2.9% |
| Gemma-4-31B | `q8_0` | 0 | 85.9 | 99.3 | **`136.9`** | +37.9% | 4.17 | **`4.90`** | 4.86 | -0.8% |
| Gemma-4-31B | `q8_0` | 8K | 64.7 | 83.4 | **`113.7`** | +36.3% | 4.08 | 4.59 | **`4.66`** | +1.5% |
| Gemma-4-31B | `q8_0` | 32K | 44.5 | 57.5 | **`76.3`** | +32.8% | 3.93 | 4.13 | **`4.43`** | +7.3% |
| Qwen4-35B-A3B | `f16` | 0 | 445.5 | 550.3 | **`577.0`** | +4.9% | 22.84 | 23.74 | **`24.35`** | +2.6% |
| Qwen4-35B-A3B | `f16` | 8K | 381.9 | 451.4 | **`508.8`** | +12.7% | 20.02 | 23.00 | **`23.55`** | +2.4% |
| Qwen4-35B-A3B | `f16` | 32K | 380.1 | 395.9 | **`482.3`** | +21.8% | 21.17 | **`22.06`** | 21.87 | -0.9% |
| Qwen4-35B-A3B | `q8_0` | 0 | 482.7 | 548.6 | **`596.6`** | +8.8% | 22.58 | 24.03 | **`24.19`** | +0.7% |
| Qwen4-35B-A3B | `q8_0` | 8K | 411.9 | 455.8 | **`550.1`** | +20.7% | 21.37 | 23.33 | **`23.71`** | +1.6% |
| Qwen4-35B-A3B | `q8_0` | 32K | 378.0 | 397.8 | **`529.5`** | +33.1% | 18.57 | **`22.61`** | 22.37 | -1.1% |

## Plain vs. Speculative Decoding (`llama-server`, `-c 32768`, `--temp 0`, `n=256`)

| Model | KV | Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 336 | 4.27 | 4.60 | **`5.12`** | +11.3% | - |
| Qwen3.8-27B | `f16` | plain | 11,485 | 3.70 | **`4.64`** | 4.00 | -13.8% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 336 | 17.90 | 17.00 | **`18.09`** | +1.1% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,485 | **`8.21`** | 7.65 | 8.04 | -2.1% | 33.5% / 32.1% / 34.7% |
| Qwen3.8-27B | `q8_0` | plain | 336 | 4.17 | **`4.65`** | 3.95 | -15.1% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,485 | 4.07 | **`4.70`** | 3.77 | -19.8% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 336 | 17.97 | 17.04 | **`18.05`** | +0.4% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,485 | **`9.07`** | 7.33 | 7.46 | -17.8% | 38.4% / 30.9% / 30.5% |
| Inkling-2-Mini | `f16` | plain | 329 | 17.00 | 16.93 | **`17.82`** | +4.8% | - |
| Inkling-2-Mini | `f16` | plain | 12,453 | 11.72 | 15.64 | **`16.45`** | +5.2% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 329 | 18.17 | 17.42 | **`20.01`** | +10.1% | 54.1% / 59.9% / 54.1% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,453 | 15.75 | 13.82 | **`19.41`** | +23.2% | 49.2% / 41.9% / 53.7% |
| Inkling-2-Mini | `q8_0` | plain | 329 | 16.72 | 16.92 | **`17.95`** | +6.1% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,453 | 13.39 | 15.64 | **`16.94`** | +8.3% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 329 | 17.87 | 17.46 | **`18.95`** | +6.0% | 53.3% / 60.4% / 49.4% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,453 | 15.65 | 15.48 | **`19.84`** | +26.8% | 50.6% / 53.0% / 54.1% |
| Gemma-4-31B | `f16` | plain | 312 | 3.63 | **`4.05`** | 3.52 | -13.1% | - |
| Gemma-4-31B | `f16` | plain | 13,442 | 2.90 | **`4.05`** | 3.24 | -20.0% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 312 | **`16.29`** | 14.33 | 16.25 | -0.2% | 62.7% / 61.2% / 61.2% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,442 | 13.28 | 10.54 | **`14.33`** | +7.9% | 68.8% / 54.9% / 55.9% |
| Gemma-4-31B | `q8_0` | plain | 312 | 3.74 | **`4.12`** | 3.58 | -13.1% | - |
| Gemma-4-31B | `q8_0` | plain | 13,442 | 3.18 | **`4.21`** | 3.43 | -18.5% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 312 | 16.46 | 13.95 | **`16.62`** | +1.0% | 64.1% / 61.2% / 61.2% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,442 | 11.31 | 10.55 | **`14.32`** | +26.6% | 54.5% / 54.3% / 54.3% |
| Qwen4-35B-A3B | `f16` | plain | 307 | 21.49 | 23.19 | **`23.71`** | +2.2% | - |
| Qwen4-35B-A3B | `f16` | plain | 11,455 | 21.71 | **`22.48`** | 21.79 | -3.1% | - |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 307 | 26.69 | 27.34 | **`30.24`** | +10.6% | 57.1% / 57.1% / 61.8% |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 11,455 | **`29.21`** | 28.07 | 28.99 | -0.8% | 64.9% / 62.4% / 69.5% |
| Qwen4-35B-A3B | `q8_0` | plain | 307 | 21.54 | 23.35 | **`23.63`** | +1.2% | - |
| Qwen4-35B-A3B | `q8_0` | plain | 11,455 | 20.87 | **`22.81`** | 22.47 | -1.5% | - |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 307 | 26.64 | 29.50 | **`30.03`** | +1.8% | 56.2% / 67.3% / 61.4% |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 11,455 | 27.29 | 28.81 | **`31.46`** | +9.2% | 70.3% / 63.8% / 79.2% |
