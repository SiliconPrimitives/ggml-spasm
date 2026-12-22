# Benchmarks

Full benchmark results comparing `ggml-spasm` against `llama.cpp`'s ROCm/HIP and Vulkan RADV backends on:

1. **AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4)** at both **210 W** (quiet power-limited profile) and **300 W** (stock TDP).
2. **AMD Radeon 890M (`gfx1150`, RDNA 3.5 APU)** in a 64 GiB LPDDR5X unified-memory laptop/handheld (~28 W sustained TDP, exercising APU GTT spillover beyond the 16 GiB VRAM carveout).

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
- Throughput is reported in tokens/sec (`t/s`). The fastest backend in each row is highlighted (**`value`**), and `vs Best` shows SPASM's percentage difference against `max(ROCm, Vulkan)`.
- Models:
  - `Qwen3.8-27B`: `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head)
  - `Inkling-2-Mini`: `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf`
  - `Gemma-4-31B`: `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf`
  - `Qwen4-35B-A3B`: `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards with lazy-loaded 20B PLE table + built-in `blk.40` MTP head)

## 210 W vs. 300 W Scaling Summary

Geometric mean throughput gain when raising the GPU power cap from 210 W to stock 300 W (+43% power limit):

| Workload | SPASM | ROCm | Vulkan |
| --- | ---: | ---: | ---: |
| Prefill (`llama-bench pp2048`, 24 configs) | +13.2% | +11.6% | +11.3% |
| Plain decode (`llama-bench tg128`, 24 configs) | +2.4% | +3.8% | +3.0% |
| Plain decode (`llama-server`, 12 configs) | +2.4% | +2.9% | +2.9% |
| Speculative decode (`llama-server`, 12 configs) | +2.6% | +6.1% | +7.3% |

At 210 W (70% of stock power), plain decode retains ~97-98% of stock throughput and most prefill workloads retain ~88-93%, except compute-heavy `Gemma-4-31B` long-context prefill where 300 W adds +20-31% on SPASM (`head_dim=512` WMMA FlashAttention).

## 210 W Profile

SPASM wins **96 / 96** cells across both tables.

Note: In the 210 W speculative table below, `Qwen3.8-27B` MTP rows were measured on `ggml-spasm` commit `6e51153` (just before `4135d83` added the small-batch `Q4_K` INT8 WMMA kernel); `Qwen4-35B-A3B` rows were measured on `llama.cpp` `4f96610ea` and `ggml-spasm` `2b85025` (`348` kernels, including WMMA `LIGHTNING_INDEXER`, single-dispatch radix `TOP_K`, tiled transpose/conv, and GDN prefill replay). All other 210 W rows and all 300 W rows reflect `llama.cpp` `ee4671584` and `ggml-spasm` `4135d83`.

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
| Qwen4-35B-A3B | `f16` | 0 | **`3675.3`** | 3461.1 | 3553.5 | +3.4% | **`107.11`** | 58.56 | 86.71 | +23.5% |
| Qwen4-35B-A3B | `f16` | 8K | **`3408.9`** | 3324.6 | 3222.3 | +2.5% | **`101.50`** | 56.30 | 83.03 | +22.2% |
| Qwen4-35B-A3B | `f16` | 32K | **`2854.9`** | 2420.8 | 2433.1 | +17.3% | **`92.41`** | 50.77 | 76.06 | +21.5% |
| Qwen4-35B-A3B | `f16` | 64K | **`2491.1`** | 1749.3 | 1657.3 | +42.4% | **`85.20`** | 48.68 | 71.10 | +19.8% |
| Qwen4-35B-A3B | `q8_0` | 0 | **`4508.7`** | 3691.5 | 3510.6 | +22.1% | **`105.12`** | 59.00 | 85.81 | +22.5% |
| Qwen4-35B-A3B | `q8_0` | 8K | **`4055.3`** | 3351.8 | 3111.6 | +21.0% | **`101.31`** | 56.34 | 81.79 | +23.9% |
| Qwen4-35B-A3B | `q8_0` | 32K | **`3177.4`** | 2454.7 | 2280.8 | +29.4% | **`92.85`** | 52.58 | 76.23 | +21.8% |
| Qwen4-35B-A3B | `q8_0` | 64K | **`2621.1`** | 1819.0 | 1641.3 | +44.1% | **`85.75`** | 48.12 | 71.14 | +20.5% |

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
| Qwen4-35B-A3B | `f16` | plain | 324 | **`106.44`** | 58.46 | 84.39 | +26.1% | - |
| Qwen4-35B-A3B | `f16` | plain | 11,779 | **`100.44`** | 54.60 | 81.42 | +23.4% | - |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 324 | **`116.52`** | 82.61 | 98.71 | +18.0% | 59.5% / 55.8% / 50.8% |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 11,779 | **`114.77`** | 79.76 | 109.71 | +4.6% | 64.1% / 59.2% / 67.6% |
| Qwen4-35B-A3B | `q8_0` | plain | 324 | **`104.93`** | 57.55 | 83.69 | +25.4% | - |
| Qwen4-35B-A3B | `q8_0` | plain | 11,779 | **`99.06`** | 55.01 | 80.32 | +23.3% | - |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 324 | **`109.80`** | 86.61 | 100.36 | +9.4% | 54.3% / 62.3% / 53.5% |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 11,779 | **`115.23`** | 78.52 | 96.79 | +19.1% | 65.2% / 59.1% / 55.6% |

## 300 W Profile (Stock TDP)

SPASM wins **72 / 72** cells across both tables.

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`, 3 reps)

| Model | KV | Depth | SPASM pp | ROCm pp | Vulkan pp | vs Best pp | SPASM tg | ROCm tg | Vulkan tg | vs Best tg |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | **`1358.9`** | 1350.5 | 1183.0 | +0.6% | **`31.93`** | 29.54 | 30.31 | +5.3% |
| Qwen3.8-27B | `f16` | 8K | **`1263.5`** | 1221.9 | 1101.1 | +3.4% | **`30.79`** | 28.73 | 29.37 | +4.8% |
| Qwen3.8-27B | `f16` | 32K | **`1048.0`** | 974.7 | 901.3 | +7.5% | **`27.93`** | 26.83 | 27.30 | +2.3% |
| Qwen3.8-27B | `f16` | 64K | **`855.6`** | 769.9 | 662.7 | +11.1% | **`25.28`** | 24.55 | 24.95 | +1.3% |
| Qwen3.8-27B | `q8_0` | 0 | **`1365.6`** | 1343.3 | 1171.9 | +1.7% | **`31.81`** | 29.38 | 30.15 | +5.5% |
| Qwen3.8-27B | `q8_0` | 8K | **`1247.7`** | 1214.4 | 1071.2 | +2.7% | **`31.05`** | 28.52 | 29.40 | +5.6% |
| Qwen3.8-27B | `q8_0` | 32K | **`1027.4`** | 956.3 | 875.1 | +7.4% | **`29.57`** | 26.16 | 28.07 | +5.3% |
| Qwen3.8-27B | `q8_0` | 64K | **`829.6`** | 749.9 | 712.0 | +10.6% | **`26.95`** | 23.29 | 26.56 | +1.5% |
| Inkling-2-Mini | `f16` | 0 | **`2368.0`** | 1923.5 | 1655.5 | +23.1% | **`73.57`** | 61.63 | 51.25 | +19.4% |
| Inkling-2-Mini | `f16` | 8K | **`2064.2`** | 1494.9 | 1513.6 | +36.4% | **`67.83`** | 59.29 | 49.39 | +14.4% |
| Inkling-2-Mini | `f16` | 32K | **`1556.7`** | 1024.1 | 1225.5 | +27.0% | **`61.35`** | 54.78 | 46.10 | +12.0% |
| Inkling-2-Mini | `f16` | 64K | **`1172.1`** | 719.5 | 940.3 | +24.7% | **`55.32`** | 49.86 | 42.32 | +11.0% |
| Inkling-2-Mini | `q8_0` | 0 | **`2330.1`** | 1906.4 | 1644.4 | +22.2% | **`71.82`** | 59.54 | 50.01 | +20.6% |
| Inkling-2-Mini | `q8_0` | 8K | **`1997.3`** | 1486.6 | 1502.8 | +32.9% | **`67.57`** | 57.78 | 48.51 | +16.9% |
| Inkling-2-Mini | `q8_0` | 32K | **`1518.1`** | 1018.2 | 1220.5 | +24.4% | **`63.19`** | 54.61 | 46.49 | +15.7% |
| Inkling-2-Mini | `q8_0` | 64K | **`1141.5`** | 714.3 | 953.0 | +19.8% | **`57.18`** | 50.45 | 44.02 | +13.3% |
| Gemma-4-31B | `f16` | 0 | **`1306.1`** | 1017.8 | 994.1 | +28.3% | **`30.25`** | 28.39 | 29.07 | +4.1% |
| Gemma-4-31B | `f16` | 8K | **`1132.8`** | 696.9 | 880.1 | +28.7% | **`28.01`** | 26.02 | 26.90 | +4.1% |
| Gemma-4-31B | `f16` | 32K | **`876.1`** | 382.5 | 670.1 | +30.7% | **`25.66`** | 23.29 | 24.70 | +3.9% |
| Gemma-4-31B | `f16` | 64K | **`660.8`** | 237.7 | 509.8 | +29.6% | **`23.12`** | 21.95 | 22.33 | +3.5% |
| Gemma-4-31B | `q8_0` | 0 | **`1274.0`** | 1002.6 | 964.7 | +27.1% | **`29.46`** | 27.69 | 28.46 | +3.5% |
| Gemma-4-31B | `q8_0` | 8K | **`1108.7`** | 689.9 | 846.6 | +31.0% | **`28.01`** | 25.05 | 26.72 | +4.8% |
| Gemma-4-31B | `q8_0` | 32K | **`842.4`** | 369.1 | 641.0 | +31.4% | **`26.61`** | 20.35 | 25.18 | +5.7% |
| Gemma-4-31B | `q8_0` | 64K | **`628.3`** | 236.5 | 484.5 | +29.7% | **`24.97`** | 16.46 | 23.49 | +6.3% |

### Plain vs. Speculative Decoding (`llama-server`, `-c 65536`, `--temp 0`, `n=256`, 2 reps)

| Model | KV | Mode | Prompt | SPASM tg | ROCm tg | Vulkan tg | vs Best | Accept (S / R / V) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 354 | **`31.85`** | 29.20 | 30.00 | +6.2% | - |
| Qwen3.8-27B | `f16` | plain | 11,809 | **`30.09`** | 28.30 | 28.87 | +4.2% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 354 | **`70.31`** | 65.54 | 65.33 | +7.3% | 52.7% / 54.0% / 54.2% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,809 | **`50.73`** | 41.16 | 46.01 | +10.3% | 34.9% / 30.3% / 34.3% |
| Qwen3.8-27B | `q8_0` | plain | 354 | **`31.58`** | 29.09 | 29.86 | +5.8% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,809 | **`30.53`** | 28.10 | 29.08 | +5.0% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 354 | **`72.72`** | 67.32 | 64.73 | +8.0% | 54.7% / 57.3% / 54.3% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,809 | **`48.42`** | 40.49 | 45.23 | +7.1% | 32.5% / 29.9% / 35.0% |
| Inkling-2-Mini | `f16` | plain | 358 | **`70.87`** | 60.49 | 50.51 | +17.2% | - |
| Inkling-2-Mini | `f16` | plain | 12,765 | **`64.85`** | 55.18 | 47.88 | +17.5% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 358 | **`96.94`** | 96.13 | 65.88 | +0.8% | 64.1% / 73.8% / 59.7% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,765 | **`92.44`** | 86.06 | 67.38 | +7.4% | 66.2% / 68.4% / 67.6% |
| Inkling-2-Mini | `q8_0` | plain | 358 | **`69.82`** | 58.54 | 49.21 | +19.3% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,765 | **`65.69`** | 55.24 | 47.21 | +18.9% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 358 | **`95.21`** | 90.70 | 69.25 | +5.0% | 63.4% / 72.6% / 67.9% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,765 | **`94.39`** | 80.48 | 67.30 | +17.3% | 68.7% / 69.8% / 68.4% |
| Gemma-4-31B | `f16` | plain | 345 | **`29.56`** | 27.71 | 28.26 | +4.6% | - |
| Gemma-4-31B | `f16` | plain | 13,777 | **`27.35`** | 24.87 | 26.09 | +4.8% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 345 | **`100.38`** | 85.08 | 82.79 | +18.0% | 60.8% / 63.7% / 60.3% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,777 | **`79.02`** | 59.73 | 70.03 | +12.8% | 52.1% / 55.4% / 54.5% |
| Gemma-4-31B | `q8_0` | plain | 345 | **`28.88`** | 27.03 | 27.85 | +3.7% | - |
| Gemma-4-31B | `q8_0` | plain | 13,777 | **`27.54`** | 23.07 | 26.07 | +5.6% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 345 | **`98.03`** | 82.07 | 81.50 | +19.4% | 60.8% / 63.7% / 60.3% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,777 | **`81.18`** | 61.25 | 65.76 | +23.4% | 54.0% / 63.2% / 53.9% |

## RDNA 3.5 APU — AMD Radeon 890M (`gfx1150`)

Full benchmark results on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs) using the exact same 4 models and quantization files as the RDNA 4 benchmarks above (all models exceed the 16 GiB VRAM carveout and spill seamlessly into cached GTT unified memory).

SPASM wins **54 / 80** cells overall, including **24 / 24 (100%)** prefill (`pp2048`) configs across all 4 models and depths (`0`, `8K`, `32K`), **12 / 16** speculative decoding (`MTP` / `DFlash2`) configs, **19 / 20** cells on `Inkling-2-Mini`, and **10 / 12** `llama-bench` cells on `Qwen4-35B-A3B`.

### Test Environment (RDNA 3.5)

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

Note: Runs use `-ngl 99 -fa on -b 2048 -ub 1024` (and `-c 32768`, `--temp 0`, `n=256` via `/v1/chat/completions` for `llama-server`). Under the ~28 W sustained STAPM power envelope of this compact APU, continuous back-to-back `pp2048` + `tg128` sweeps draw sustained thermal/power budget before decode begins (in back-to-back standalone `tg128` head-to-head runs under identical thermal conditions, SPASM matches or edges out Vulkan on `Qwen3.8-27B`: `5.29` vs. `5.22 t/s` peak, `4.60` vs. `4.59 t/s` 3-run avg; `Gemma-4-31B` reaches `4.94 t/s` standalone). KFD interrupt-driven sync reduces host CPU usage during decode from 99% to ~0.7%. Native Wave64 `N=1` decode (`Q8_0`, `F32`, `BF16`, `Q5_0`, `Q3_K`, `IQ4_NL`, `MUL_MAT_ID` `IQ4_XS`/`Q2_K`), sub-group `b128` F16 FlashAttention decode, and batched `CPY` transpose push `Qwen4-35B-A3B` decode to **`24.35 t/s`** (`f16`, `d=0`, +2.6% vs. Vulkan) and **`23.71 t/s`** (`q8_0`, `d=8K`, +1.6%), `Qwen4-35B-A3B` prefill to **`596.6 t/s`** (`q8_0`, `d=0`, +8.8%) and **`529.5 t/s`** (`q8_0`, `d=32K`, +33.1%), and `Inkling-2-Mini` `q8_0` decode to **`19.46 / 18.14 / 16.29 t/s`** (+5.0% to +11.2% vs. best).

### Context Depth Sweep (`llama-bench`, `pp2048` / `tg128`)

| Model | KV | Depth | SPASM pp | ROCm pp | Vulkan pp | vs Best pp | SPASM tg | ROCm tg | Vulkan tg | vs Best tg |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | `f16` | 0 | **`164.1`** | 126.1 | 117.7 | +30.2% | 4.99 | 5.17 | **`5.38`** | -7.2% |
| Qwen3.8-27B | `f16` | 8K | **`148.4`** | 75.4 | 107.2 | +38.4% | 4.90 | 4.81 | **`5.23`** | -6.3% |
| Qwen3.8-27B | `f16` | 32K | **`117.6`** | 35.5 | 88.0 | +33.6% | 4.67 | 3.96 | **`4.83`** | -3.3% |
| Qwen3.8-27B | `q8_0` | 0 | **`162.9`** | 125.8 | 117.4 | +29.5% | 5.09 | 5.05 | **`5.38`** | -5.4% |
| Qwen3.8-27B | `q8_0` | 8K | **`148.2`** | 75.2 | 107.3 | +38.1% | 5.00 | 4.85 | **`5.25`** | -4.8% |
| Qwen3.8-27B | `q8_0` | 32K | **`116.0`** | 35.5 | 88.1 | +31.7% | 4.80 | 4.13 | **`4.91`** | -2.2% |
| Inkling-2-Mini | `f16` | 0 | **`284.8`** | 210.7 | 268.4 | +6.1% | 18.74 | **`18.85`** | 17.90 | -0.6% |
| Inkling-2-Mini | `f16` | 8K | **`254.9`** | 184.6 | 239.6 | +6.4% | **`16.98`** | 15.73 | 16.46 | +3.2% |
| Inkling-2-Mini | `f16` | 32K | **`208.3`** | 122.5 | 193.3 | +7.8% | **`15.32`** | 11.80 | 14.51 | +5.6% |
| Inkling-2-Mini | `q8_0` | 0 | **`303.9`** | 213.3 | 267.8 | +13.5% | **`19.46`** | 18.53 | 17.79 | +5.0% |
| Inkling-2-Mini | `q8_0` | 8K | **`265.2`** | 183.7 | 238.7 | +11.1% | **`18.14`** | 16.20 | 16.45 | +10.3% |
| Inkling-2-Mini | `q8_0` | 32K | **`202.9`** | 121.8 | 192.8 | +5.2% | **`16.29`** | 13.46 | 14.65 | +11.2% |
| Gemma-4-31B | `f16` | 0 | **`134.7`** | 81.9 | 100.4 | +34.1% | 4.52 | 4.16 | **`4.93`** | -8.3% |
| Gemma-4-31B | `f16` | 8K | **`109.8`** | 60.8 | 84.4 | +30.1% | 4.28 | 4.00 | **`4.60`** | -7.0% |
| Gemma-4-31B | `f16` | 32K | **`74.6`** | 46.4 | 57.2 | +30.4% | 4.08 | 3.78 | **`4.20`** | -2.9% |
| Gemma-4-31B | `q8_0` | 0 | **`136.9`** | 85.9 | 99.3 | +37.9% | 4.86 | 4.17 | **`4.90`** | -0.8% |
| Gemma-4-31B | `q8_0` | 8K | **`113.7`** | 64.7 | 83.4 | +36.3% | **`4.66`** | 4.08 | 4.59 | +1.5% |
| Gemma-4-31B | `q8_0` | 32K | **`76.3`** | 44.5 | 57.5 | +32.8% | **`4.43`** | 3.93 | 4.13 | +7.3% |
| Qwen4-35B-A3B | `f16` | 0 | **`577.0`** | 445.5 | 550.3 | +4.9% | **`24.35`** | 22.84 | 23.74 | +2.6% |
| Qwen4-35B-A3B | `f16` | 8K | **`508.8`** | 381.9 | 451.4 | +12.7% | **`23.55`** | 20.02 | 23.00 | +2.4% |
| Qwen4-35B-A3B | `f16` | 32K | **`482.3`** | 380.1 | 395.9 | +21.8% | 21.87 | 21.17 | **`22.06`** | -0.9% |
| Qwen4-35B-A3B | `q8_0` | 0 | **`596.6`** | 482.7 | 548.6 | +8.8% | **`24.19`** | 22.58 | 24.03 | +0.7% |
| Qwen4-35B-A3B | `q8_0` | 8K | **`550.1`** | 411.9 | 455.8 | +20.7% | **`23.71`** | 21.37 | 23.33 | +1.6% |
| Qwen4-35B-A3B | `q8_0` | 32K | **`529.5`** | 378.0 | 397.8 | +33.1% | 22.37 | 18.57 | **`22.61`** | -1.1% |

### Plain vs. Speculative Decoding (`llama-server`, `-c 32768`, `--temp 0`, `n=256`)

| Model | KV | Mode | Prompt | SPASM tg | ROCm tg | Vulkan tg | vs Best | Accept (S / R / V) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | `f16` | plain | 336 | **`5.12`** | 4.27 | 4.60 | +11.3% | - |
| Qwen3.8-27B | `f16` | plain | 11,485 | 4.00 | 3.70 | **`4.64`** | -13.8% | - |
| Qwen3.8-27B | `f16` | MTP (n=6) | 336 | **`18.09`** | 17.90 | 17.00 | +1.1% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `f16` | MTP (n=6) | 11,485 | 8.04 | **`8.21`** | 7.65 | -2.1% | 34.7% / 33.5% / 32.1% |
| Qwen3.8-27B | `q8_0` | plain | 336 | 3.95 | 4.17 | **`4.65`** | -15.1% | - |
| Qwen3.8-27B | `q8_0` | plain | 11,485 | 3.77 | 4.07 | **`4.70`** | -19.8% | - |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 336 | **`18.05`** | 17.97 | 17.04 | +0.4% | 85.5% / 85.5% / 85.5% |
| Qwen3.8-27B | `q8_0` | MTP (n=6) | 11,485 | 7.46 | **`9.07`** | 7.33 | -17.8% | 30.5% / 38.4% / 30.9% |
| Inkling-2-Mini | `f16` | plain | 329 | **`17.82`** | 17.00 | 16.93 | +4.8% | - |
| Inkling-2-Mini | `f16` | plain | 12,453 | **`16.45`** | 11.72 | 15.64 | +5.2% | - |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 329 | **`20.01`** | 18.17 | 17.42 | +10.1% | 54.1% / 54.1% / 59.9% |
| Inkling-2-Mini | `f16` | DFlash2 (n=2) | 12,453 | **`19.41`** | 15.75 | 13.82 | +23.2% | 53.7% / 49.2% / 41.9% |
| Inkling-2-Mini | `q8_0` | plain | 329 | **`17.95`** | 16.72 | 16.92 | +6.1% | - |
| Inkling-2-Mini | `q8_0` | plain | 12,453 | **`16.94`** | 13.39 | 15.64 | +8.3% | - |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 329 | **`18.95`** | 17.87 | 17.46 | +6.0% | 49.4% / 53.3% / 60.4% |
| Inkling-2-Mini | `q8_0` | DFlash2 (n=2) | 12,453 | **`19.84`** | 15.65 | 15.48 | +26.8% | 54.1% / 50.6% / 53.0% |
| Gemma-4-31B | `f16` | plain | 312 | 3.52 | 3.63 | **`4.05`** | -13.1% | - |
| Gemma-4-31B | `f16` | plain | 13,442 | 3.24 | 2.90 | **`4.05`** | -20.0% | - |
| Gemma-4-31B | `f16` | MTP (n=6) | 312 | 16.25 | **`16.29`** | 14.33 | -0.2% | 61.2% / 62.7% / 61.2% |
| Gemma-4-31B | `f16` | MTP (n=6) | 13,442 | **`14.33`** | 13.28 | 10.54 | +7.9% | 55.9% / 68.8% / 54.9% |
| Gemma-4-31B | `q8_0` | plain | 312 | 3.58 | 3.74 | **`4.12`** | -13.1% | - |
| Gemma-4-31B | `q8_0` | plain | 13,442 | 3.43 | 3.18 | **`4.21`** | -18.5% | - |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 312 | **`16.62`** | 16.46 | 13.95 | +1.0% | 61.2% / 64.1% / 61.2% |
| Gemma-4-31B | `q8_0` | MTP (n=6) | 13,442 | **`14.32`** | 11.31 | 10.55 | +26.6% | 54.3% / 54.5% / 54.3% |
| Qwen4-35B-A3B | `f16` | plain | 307 | **`23.71`** | 21.49 | 23.19 | +2.2% | - |
| Qwen4-35B-A3B | `f16` | plain | 11,455 | 21.79 | 21.71 | **`22.48`** | -3.1% | - |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 307 | **`30.24`** | 26.69 | 27.34 | +10.6% | 61.8% / 57.1% / 57.1% |
| Qwen4-35B-A3B | `f16` | MTP (n=2) | 11,455 | 28.99 | **`29.21`** | 28.07 | -0.8% | 69.5% / 64.9% / 62.4% |
| Qwen4-35B-A3B | `q8_0` | plain | 307 | **`23.63`** | 21.54 | 23.35 | +1.2% | - |
| Qwen4-35B-A3B | `q8_0` | plain | 11,455 | 22.47 | 20.87 | **`22.81`** | -1.5% | - |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 307 | **`30.03`** | 26.64 | 29.50 | +1.8% | 61.4% / 56.2% / 67.3% |
| Qwen4-35B-A3B | `q8_0` | MTP (n=2) | 11,455 | **`31.46`** | 27.29 | 28.81 | +9.2% | 79.2% / 70.3% / 63.8% |
