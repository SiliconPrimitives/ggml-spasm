# Benchmarks — RDNA 4 (`AMD Radeon AI PRO R9700`, `gfx1201`)

Full benchmark results comparing `llama.cpp`'s ROCm/HIP and Vulkan RADV backends against `ggml-spasm` on an **AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4)** at both **210 W** (quiet power-limited profile) and **300 W** (stock TDP). See [BENCHMARKS-RDNA35.md](BENCHMARKS-RDNA35.md) for RDNA 3.5 APU (`gfx1150`) results.

## Test Environment

| Component | Specification |
| --- | --- |
| GPU | AMD Radeon AI PRO R9700 (`gfx1201`, Navi 48, 64 CUs, 32 GiB VRAM, 300 W stock TDP) |
| CPU | AMD Ryzen 9 7950X (16 cores / 32 threads) |
| System RAM | 96 GB (93.9 GiB usable) |
| OS | Fedora Linux 45 (Workstation Edition) |
| Kernel | `7.3.4-300.fc45.x86_64` |
| `llama.cpp` | commit `ee4671584` (`Qwen3.8-27B`, `Inkling-2-Mini`, `Gemma-4-31B`); commit `4f96610ea` (`Qwen4-35B-A3B`, ROCm/HIP and Vulkan built from the same commit) |
| `ggml-spasm` | commit `4135d83` (`Qwen3.8-27B`, `Inkling-2-Mini`, `Gemma-4-31B`); commit `2b85025` (`Qwen4-35B-A3B`) |
| `spasm` | commit `7b3ecc0` |
| ROCm / HIP | HIP `7.2.53211-9999` (`clang 22.0.0.rocm`) |
| Vulkan | Mesa `26.2.7` RADV (`Vulkan API 1.4.354`) |
| Power profiles | 210 W cap (`power1_cap=210000000` uW) and stock 300 W (`power1_cap=300000000` uW) |

## Methodology & Models

- All runs execute on a single idle GPU with `-ngl 99 -fa on -b 2048 -ub 1024`.
- Throughput is reported in tokens/sec (`t/s`). The fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`. For memory-bound plain decode (`tg128`), `Theo tg` is the hardware memory-bandwidth ceiling and `% Theo` is SPASM's achieved fraction (`SPASM tg / Theo tg`).
- Models:
  - `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
  - `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
  - `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`
  - `Qwen4-35B-A3B`: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards with lazy-loaded 20B PLE table + built-in `blk.40` MTP head)

## 210 W vs. 300 W Scaling Summary

Geometric mean throughput gain when raising the GPU power cap from 210 W to stock 300 W (+43% power limit):

| Workload | ROCm | Vulkan | SPASM |
| --- | ---: | ---: | ---: |
| Prefill (`llama-bench pp2048`, 24 configs) | +11.6% | +11.3% | +13.2% |
| Plain decode (`llama-bench tg128`, 24 configs) | +3.8% | +3.0% | +2.4% |
| Plain decode (`llama-server`, 12 configs) | +2.9% | +2.9% | +2.4% |
| Speculative decode (`llama-server`, 12 configs) | +6.1% | +7.3% | +2.6% |

At 210 W (70% of stock power), plain decode retains ~97-98% of stock throughput and most prefill workloads retain ~88-93%, except compute-heavy `Gemma-4-31B` long-context prefill where 300 W adds +20-31% on SPASM (`head_dim=512` WMMA FlashAttention).

## Theoretical Decode Roofline

Single-token autoregressive decode (`tg128`) is memory-bandwidth bound: each generated token must stream all active model weights, recurrent state updates, and active KV cache entries from VRAM.

- **Hardware VRAM pin peak (`BW_peak`):** **`640.0 GB/s`** (decimal `10^9 B/s`), from the 256-bit GDDR6 @ 20 Gbps memory bus (`32 B × 20 GT/s`).
- **Formula:**
  $$\text{Theo tg}(d) = \frac{\text{BW}_{\text{peak}}}{B_{\text{weights,active}} + B_{\text{state,rw}} + B_{\text{KV,active}}(d + n_{\text{tg}}/2)}$$
  evaluated at the average generation depth $d + 64$ ($n_{\text{tg}} = 128$). Active byte counts are computed directly from the exact GGUF tensor headers and quantization block sizes via [`tools/calc_roofline.py`](tools/calc_roofline.py) (`python3 tools/calc_roofline.py --bw 640.0`): excludes 1-row embedding lookups (`token_embd.weight` when `output.weight` exists, `per_layer_token_embd.weight`) and unexecuted `nextn` / MTP blocks; includes tied `token_embd.weight` as the LM head on `Gemma-4-31B`; scales MoE `*_exps` by $K/E$ and looped blocks by `loop.count` (`3×` on `Inkling-2-Mini` `blk.6..17`); counts recurrent GDN state as read + write ($2\times$ F32); and accounts for full K+V, SWA-capped K+V, and QSA sparse `top_k = 2048` K+V + pooled indexer keys.
- Speculative decoding (`MTP` / `DFlash2`) amortizes weight reads across $1 + \bar{a} \cdot n_{\text{draft}}$ accepted tokens per verification step, allowing throughput to exceed the single-token memory ceiling (e.g. `Gemma-4-31B` `MTP n=6` hits `100.38 t/s` — `2.9×` its `34.85 t/s` plain-decode ceiling).

| Model | Active Weights | Recr State R+W | Active Base | KV / 1K (`f16`) | KV / 1K (`q8_0`) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | 16.58 GB | 302 MB | 16.88 GB | 67.11 MB | 35.65 MB | 48 GDN + 16 full |
| Inkling-2-Mini | 4.06 GB | 0 MB | 4.06 GB | 33.55 MB | 17.83 MB | MoE 8/128, loop 3×, 40 SWA-1024 + 8 full |
| Gemma-4-31B | 18.31 GB | 0 MB | 18.31 GB | 83.89 MB | 44.56 MB | 50 SWA-1024 + 10 full, tied LM head |
| Qwen4-35B-A3B | 3.19 GB | 126 MB | 3.32 GB | 0.66 MB | 0.35 MB | MoE 8/256, 30 GDN + 10 full, QSA top-2048 |

**Optimization Headroom:** Dense 27B–31B models already reach **`79.0%–88.6%`** of GDDR6 pin peak (`506–567 GB/s`, peaking at `88.6%` on `Gemma-4-31B f16 64K` at 300 W). Sparse and looped MoE models retain the largest decode optimization headroom on RDNA 4: **`Qwen4-35B-A3B`** achieves **`45.0%–55.5%`** (falling with depth due to QSA indexer/selection overhead) and **`Inkling-2-Mini`** achieves **`43.8%–55.1%`** (looped `NVFP4` MoE + small-tensor kernel launch overhead).

## 210 W Profile

SPASM wins **96 / 96** cells across both tables.

Note: In the 210 W speculative table below, `Qwen3.8-27B` MTP rows were measured on `ggml-spasm` commit `6e51153` (just before `4135d83` added the small-batch `Q4_K` INT8 WMMA kernel); `Qwen4-35B-A3B` rows were measured on `llama.cpp` `4f96610ea` and `ggml-spasm` `2b85025` (`348` kernels, including WMMA `LIGHTNING_INDEXER`, single-dispatch radix `TOP_K`, tiled transpose/conv, and GDN prefill replay). All other 210 W rows and all 300 W rows reflect `llama.cpp` `ee4671584` and `ggml-spasm` `4135d83`.

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, 3 reps)

| Model | KV | Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | 1199.5 | 1036.6 | **`1229.4`** | +2.5% | 28.70 | 29.61 | **`31.61`** | +6.8% | 37.90 | 83.4% |
| Qwen3.8-27B | `f16` | 8K | 1104.6 | 975.9 | **`1143.2`** | +3.5% | 27.90 | 28.72 | **`30.51`** | +6.2% | 36.73 | 83.1% |
| Qwen3.8-27B | `f16` | 32K | 875.5 | 811.2 | **`944.2`** | +7.8% | 25.99 | 26.72 | **`27.80`** | +4.0% | 33.62 | 82.7% |
| Qwen3.8-27B | `f16` | 64K | 696.1 | 602.1 | **`776.9`** | +11.6% | 23.71 | 24.46 | **`25.25`** | +3.2% | 30.21 | 83.6% |
| Qwen3.8-27B | `q8_0` | 0 | 1164.8 | 1022.0 | **`1206.9`** | +3.6% | 28.26 | 29.40 | **`31.23`** | +6.2% | 37.90 | 82.4% |
| Qwen3.8-27B | `q8_0` | 8K | 1082.6 | 944.8 | **`1115.9`** | +3.1% | 27.12 | 28.70 | **`30.40`** | +5.9% | 37.27 | 81.6% |
| Qwen3.8-27B | `q8_0` | 32K | 862.8 | 783.2 | **`914.5`** | +6.0% | 24.82 | 27.33 | **`28.96`** | +6.0% | 35.50 | 81.6% |
| Qwen3.8-27B | `q8_0` | 64K | 675.2 | 632.3 | **`733.6`** | +8.6% | 21.92 | 25.69 | **`26.39`** | +2.7% | 33.39 | 79.0% |
| Inkling-2-Mini | `f16` | 0 | 1753.7 | 1510.6 | **`2122.4`** | +21.0% | 59.89 | 49.17 | **`70.12`** | +17.1% | 157.12 | 44.6% |
| Inkling-2-Mini | `f16` | 8K | 1397.5 | 1399.3 | **`1890.2`** | +35.1% | 56.84 | 47.45 | **`64.94`** | +14.3% | 142.25 | 45.7% |
| Inkling-2-Mini | `f16` | 32K | 943.4 | 1154.0 | **`1457.5`** | +26.3% | 48.34 | 44.48 | **`59.07`** | +22.2% | 120.65 | 49.0% |
| Inkling-2-Mini | `f16` | 64K | 655.7 | 898.1 | **`1110.3`** | +23.6% | 48.53 | 41.03 | **`53.51`** | +10.3% | 100.34 | 53.3% |
| Inkling-2-Mini | `q8_0` | 0 | 1704.2 | 1479.5 | **`2100.1`** | +23.2% | 57.84 | 47.96 | **`68.93`** | +19.2% | 157.34 | 43.8% |
| Inkling-2-Mini | `q8_0` | 8K | 1362.2 | 1369.9 | **`1848.5`** | +34.9% | 56.01 | 46.37 | **`65.29`** | +16.6% | 149.06 | 43.8% |
| Inkling-2-Mini | `q8_0` | 32K | 924.9 | 1130.8 | **`1429.3`** | +26.4% | 51.06 | 44.53 | **`61.18`** | +19.8% | 135.55 | 45.1% |
| Inkling-2-Mini | `q8_0` | 64K | 642.9 | 896.3 | **`1085.2`** | +21.1% | 48.54 | 42.23 | **`55.38`** | +14.1% | 120.94 | 45.8% |
| Gemma-4-31B | `f16` | 0 | 897.7 | 869.3 | **`1104.9`** | +23.1% | 27.37 | 28.42 | **`29.64`** | +4.3% | 34.85 | 85.1% |
| Gemma-4-31B | `f16` | 8K | 600.9 | 776.8 | **`975.8`** | +25.6% | 25.45 | 26.40 | **`27.51`** | +4.2% | 32.29 | 85.2% |
| Gemma-4-31B | `f16` | 32K | 345.6 | 594.7 | **`725.3`** | +22.0% | 23.32 | 24.30 | **`25.27`** | +4.0% | 29.31 | 86.2% |
| Gemma-4-31B | `f16` | 64K | 206.7 | 451.5 | **`504.1`** | +11.7% | 21.30 | 21.99 | **`22.82`** | +3.8% | 26.10 | 87.4% |
| Gemma-4-31B | `q8_0` | 0 | 883.9 | 844.4 | **`1076.3`** | +21.8% | 26.69 | 27.73 | **`28.84`** | +4.0% | 34.90 | 82.6% |
| Gemma-4-31B | `q8_0` | 8K | 596.9 | 747.2 | **`947.3`** | +26.8% | 24.36 | 26.07 | **`27.42`** | +5.2% | 33.49 | 81.9% |
| Gemma-4-31B | `q8_0` | 32K | 334.8 | 568.4 | **`707.9`** | +24.5% | 20.05 | 24.41 | **`26.04`** | +6.7% | 31.71 | 82.1% |
| Gemma-4-31B | `q8_0` | 64K | 210.2 | 427.0 | **`509.5`** | +19.3% | 16.40 | 22.51 | **`24.43`** | +8.5% | 29.62 | 82.5% |
| Qwen4-35B-A3B | `f16` | 0 | 3461.1 | 3553.5 | **`3675.3`** | +3.4% | 58.56 | 86.71 | **`107.11`** | +23.5% | 192.93 | 55.5% |
| Qwen4-35B-A3B | `f16` | 8K | 3324.6 | 3222.3 | **`3408.9`** | +2.5% | 56.30 | 83.03 | **`101.50`** | +22.2% | 190.30 | 53.3% |
| Qwen4-35B-A3B | `f16` | 32K | 2420.8 | 2433.1 | **`2854.9`** | +17.3% | 50.77 | 76.06 | **`92.41`** | +21.5% | 189.42 | 48.8% |
| Qwen4-35B-A3B | `f16` | 64K | 1749.3 | 1657.3 | **`2491.1`** | +42.4% | 48.68 | 71.10 | **`85.20`** | +19.8% | 188.25 | 45.3% |
| Qwen4-35B-A3B | `q8_0` | 0 | 3691.5 | 3510.6 | **`4508.7`** | +22.1% | 59.00 | 85.81 | **`105.12`** | +22.5% | 192.97 | 54.5% |
| Qwen4-35B-A3B | `q8_0` | 8K | 3351.8 | 3111.6 | **`4055.3`** | +21.0% | 56.34 | 81.79 | **`101.31`** | +23.9% | 191.56 | 52.9% |
| Qwen4-35B-A3B | `q8_0` | 32K | 2454.7 | 2280.8 | **`3177.4`** | +29.4% | 52.58 | 76.23 | **`92.85`** | +21.8% | 191.08 | 48.6% |
| Qwen4-35B-A3B | `q8_0` | 64K | 1819.0 | 1641.3 | **`2621.1`** | +44.1% | 48.12 | 71.14 | **`85.75`** | +20.5% | 190.45 | 45.0% |

### Plain vs. Speculative Decoding (`llama-server`, `-c 65536`, `--temp 0`, `n=256`, 2 reps)

| Model | KV | Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 354 | 28.33 | 29.33 | **`31.45`** | +7.2% | - |
| Qwen3.8-27B | `f16` | plain | 11,809 | 27.30 | 28.24 | **`29.65`** | +5.0% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 354 | 61.79 | 55.35 | **`67.95`** | +10.0% | 54.0% / 54.2% / 54.5% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,809 | 38.54 | 43.40 | **`53.24`** | +22.7% | 30.3% / 34.3% / 41.2% |
| Qwen3.8-27B | `q8_0` | plain | 354 | 28.19 | 29.18 | **`30.81`** | +5.6% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,809 | 26.81 | 28.38 | **`29.80`** | +5.0% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 354 | 64.01 | 61.30 | **`65.40`** | +2.2% | 57.3% / 54.3% / 52.9% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,809 | 37.64 | 42.67 | **`51.51`** | +20.7% | 29.9% / 35.0% / 40.0% |
| Inkling-2-Mini | `f16` | plain | 358 | 58.39 | 48.37 | **`68.48`** | +17.3% | - |
| Inkling-2-Mini | `f16` | plain | 12,765 | 54.93 | 46.08 | **`63.00`** | +14.7% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 358 | 92.11 | 62.80 | **`92.19`** | +0.1% | 73.8% / 59.7% / 64.1% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,765 | 81.95 | 64.57 | **`88.33`** | +7.8% | 68.4% / 67.6% / 66.2% |
| Inkling-2-Mini | `q8_0` | plain | 358 | 56.74 | 47.09 | **`67.04`** | +18.2% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,765 | 53.54 | 45.42 | **`63.78`** | +19.1% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 358 | 86.37 | 65.82 | **`90.93`** | +5.3% | 72.6% / 67.9% / 63.4% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,765 | 76.27 | 64.38 | **`91.68`** | +20.2% | 69.8% / 68.4% / 68.7% |
| Gemma-4-31B | `f16` | plain | 345 | 26.72 | 27.73 | **`29.04`** | +4.7% | - |
| Gemma-4-31B | `f16` | plain | 13,777 | 24.30 | 25.65 | **`26.89`** | +4.8% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 345 | 79.78 | 76.44 | **`95.96`** | +20.3% | 63.7% / 60.3% / 60.2% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,777 | 56.02 | 64.83 | **`78.13`** | +20.5% | 55.4% / 54.5% / 52.8% |
| Gemma-4-31B | `q8_0` | plain | 345 | 26.36 | 27.19 | **`28.35`** | +4.3% | - |
| Gemma-4-31B | `q8_0` | plain | 13,777 | 22.69 | 25.31 | **`27.02`** | +6.8% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 345 | 75.85 | 74.92 | **`94.45`** | +24.5% | 63.7% / 60.3% / 60.8% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,777 | 57.66 | 60.37 | **`79.71`** | +32.0% | 63.2% / 53.9% / 55.5% |
| Qwen4-35B-A3B | `f16` | plain | 324 | 58.46 | 84.39 | **`106.44`** | +26.1% | - |
| Qwen4-35B-A3B | `f16` | plain | 11,779 | 54.60 | 81.42 | **`100.44`** | +23.4% | - |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 324 | 82.61 | 98.71 | **`116.52`** | +18.0% | 55.8% / 50.8% / 59.5% |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 11,779 | 79.76 | 109.71 | **`114.77`** | +4.6% | 59.2% / 67.6% / 64.1% |
| Qwen4-35B-A3B | `q8_0` | plain | 324 | 57.55 | 83.69 | **`104.93`** | +25.4% | - |
| Qwen4-35B-A3B | `q8_0` | plain | 11,779 | 55.01 | 80.32 | **`99.06`** | +23.3% | - |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 324 | 86.61 | 100.36 | **`109.80`** | +9.4% | 62.3% / 53.5% / 54.3% |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 11,779 | 78.52 | 96.79 | **`115.23`** | +19.1% | 59.1% / 55.6% / 65.2% |

## 300 W Profile (Stock TDP)

SPASM wins **72 / 72** cells across both tables.

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, 3 reps)

| Model | KV | Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best pp | ROCm tg | Vulkan tg | SPASM tg | vs Best tg | Theo tg | % Theo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | 1350.5 | 1183.0 | **`1358.9`** | +0.6% | 29.54 | 30.31 | **`31.93`** | +5.3% | 37.90 | 84.3% |
| Qwen3.8-27B | `f16` | 8K | 1221.9 | 1101.1 | **`1263.5`** | +3.4% | 28.73 | 29.37 | **`30.79`** | +4.8% | 36.73 | 83.8% |
| Qwen3.8-27B | `f16` | 32K | 974.7 | 901.3 | **`1048.0`** | +7.5% | 26.83 | 27.30 | **`27.93`** | +2.3% | 33.62 | 83.1% |
| Qwen3.8-27B | `f16` | 64K | 769.9 | 662.7 | **`855.6`** | +11.1% | 24.55 | 24.95 | **`25.28`** | +1.3% | 30.21 | 83.7% |
| Qwen3.8-27B | `q8_0` | 0 | 1343.3 | 1171.9 | **`1365.6`** | +1.7% | 29.38 | 30.15 | **`31.81`** | +5.5% | 37.90 | 83.9% |
| Qwen3.8-27B | `q8_0` | 8K | 1214.4 | 1071.2 | **`1247.7`** | +2.7% | 28.52 | 29.40 | **`31.05`** | +5.6% | 37.27 | 83.3% |
| Qwen3.8-27B | `q8_0` | 32K | 956.3 | 875.1 | **`1027.4`** | +7.4% | 26.16 | 28.07 | **`29.57`** | +5.3% | 35.50 | 83.3% |
| Qwen3.8-27B | `q8_0` | 64K | 749.9 | 712.0 | **`829.6`** | +10.6% | 23.29 | 26.56 | **`26.95`** | +1.5% | 33.39 | 80.7% |
| Inkling-2-Mini | `f16` | 0 | 1923.5 | 1655.5 | **`2368.0`** | +23.1% | 61.63 | 51.25 | **`73.57`** | +19.4% | 157.12 | 46.8% |
| Inkling-2-Mini | `f16` | 8K | 1494.9 | 1513.6 | **`2064.2`** | +36.4% | 59.29 | 49.39 | **`67.83`** | +14.4% | 142.25 | 47.7% |
| Inkling-2-Mini | `f16` | 32K | 1024.1 | 1225.5 | **`1556.7`** | +27.0% | 54.78 | 46.10 | **`61.35`** | +12.0% | 120.65 | 50.8% |
| Inkling-2-Mini | `f16` | 64K | 719.5 | 940.3 | **`1172.1`** | +24.7% | 49.86 | 42.32 | **`55.32`** | +11.0% | 100.34 | 55.1% |
| Inkling-2-Mini | `q8_0` | 0 | 1906.4 | 1644.4 | **`2330.1`** | +22.2% | 59.54 | 50.01 | **`71.82`** | +20.6% | 157.34 | 45.6% |
| Inkling-2-Mini | `q8_0` | 8K | 1486.6 | 1502.8 | **`1997.3`** | +32.9% | 57.78 | 48.51 | **`67.57`** | +16.9% | 149.06 | 45.3% |
| Inkling-2-Mini | `q8_0` | 32K | 1018.2 | 1220.5 | **`1518.1`** | +24.4% | 54.61 | 46.49 | **`63.19`** | +15.7% | 135.55 | 46.6% |
| Inkling-2-Mini | `q8_0` | 64K | 714.3 | 953.0 | **`1141.5`** | +19.8% | 50.45 | 44.02 | **`57.18`** | +13.3% | 120.94 | 47.3% |
| Gemma-4-31B | `f16` | 0 | 1017.8 | 994.1 | **`1306.1`** | +28.3% | 28.39 | 29.07 | **`30.25`** | +4.1% | 34.85 | 86.8% |
| Gemma-4-31B | `f16` | 8K | 696.9 | 880.1 | **`1132.8`** | +28.7% | 26.02 | 26.90 | **`28.01`** | +4.1% | 32.29 | 86.8% |
| Gemma-4-31B | `f16` | 32K | 382.5 | 670.1 | **`876.1`** | +30.7% | 23.29 | 24.70 | **`25.66`** | +3.9% | 29.31 | 87.6% |
| Gemma-4-31B | `f16` | 64K | 237.7 | 509.8 | **`660.8`** | +29.6% | 21.95 | 22.33 | **`23.12`** | +3.5% | 26.10 | 88.6% |
| Gemma-4-31B | `q8_0` | 0 | 1002.6 | 964.7 | **`1274.0`** | +27.1% | 27.69 | 28.46 | **`29.46`** | +3.5% | 34.90 | 84.4% |
| Gemma-4-31B | `q8_0` | 8K | 689.9 | 846.6 | **`1108.7`** | +31.0% | 25.05 | 26.72 | **`28.01`** | +4.8% | 33.49 | 83.6% |
| Gemma-4-31B | `q8_0` | 32K | 369.1 | 641.0 | **`842.4`** | +31.4% | 20.35 | 25.18 | **`26.61`** | +5.7% | 31.71 | 83.9% |
| Gemma-4-31B | `q8_0` | 64K | 236.5 | 484.5 | **`628.3`** | +29.7% | 16.46 | 23.49 | **`24.97`** | +6.3% | 29.62 | 84.3% |

### Plain vs. Speculative Decoding (`llama-server`, `-c 65536`, `--temp 0`, `n=256`, 2 reps)

| Model | KV | Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 354 | 29.20 | 30.00 | **`31.85`** | +6.2% | - |
| Qwen3.8-27B | `f16` | plain | 11,809 | 28.30 | 28.87 | **`30.09`** | +4.2% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 354 | 65.54 | 65.33 | **`70.31`** | +7.3% | 54.0% / 54.2% / 52.7% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,809 | 41.16 | 46.01 | **`50.73`** | +10.3% | 30.3% / 34.3% / 34.9% |
| Qwen3.8-27B | `q8_0` | plain | 354 | 29.09 | 29.86 | **`31.58`** | +5.8% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,809 | 28.10 | 29.08 | **`30.53`** | +5.0% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 354 | 67.32 | 64.73 | **`72.72`** | +8.0% | 57.3% / 54.3% / 54.7% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,809 | 40.49 | 45.23 | **`48.42`** | +7.1% | 29.9% / 35.0% / 32.5% |
| Inkling-2-Mini | `f16` | plain | 358 | 60.49 | 50.51 | **`70.87`** | +17.2% | - |
| Inkling-2-Mini | `f16` | plain | 12,765 | 55.18 | 47.88 | **`64.85`** | +17.5% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 358 | 96.13 | 65.88 | **`96.94`** | +0.8% | 73.8% / 59.7% / 64.1% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,765 | 86.06 | 67.38 | **`92.44`** | +7.4% | 68.4% / 67.6% / 66.2% |
| Inkling-2-Mini | `q8_0` | plain | 358 | 58.54 | 49.21 | **`69.82`** | +19.3% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,765 | 55.24 | 47.21 | **`65.69`** | +18.9% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 358 | 90.70 | 69.25 | **`95.21`** | +5.0% | 72.6% / 67.9% / 63.4% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,765 | 80.48 | 67.30 | **`94.39`** | +17.3% | 69.8% / 68.4% / 68.7% |
| Gemma-4-31B | `f16` | plain | 345 | 27.71 | 28.26 | **`29.56`** | +4.6% | - |
| Gemma-4-31B | `f16` | plain | 13,777 | 24.87 | 26.09 | **`27.35`** | +4.8% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 345 | 85.08 | 82.79 | **`100.38`** | +18.0% | 63.7% / 60.3% / 60.8% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,777 | 59.73 | 70.03 | **`79.02`** | +12.8% | 55.4% / 54.5% / 52.1% |
| Gemma-4-31B | `q8_0` | plain | 345 | 27.03 | 27.85 | **`28.88`** | +3.7% | - |
| Gemma-4-31B | `q8_0` | plain | 13,777 | 23.07 | 26.07 | **`27.54`** | +5.6% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 345 | 82.07 | 81.50 | **`98.03`** | +19.4% | 63.7% / 60.3% / 60.8% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,777 | 61.25 | 65.76 | **`81.18`** | +23.4% | 63.2% / 53.9% / 54.0% |
