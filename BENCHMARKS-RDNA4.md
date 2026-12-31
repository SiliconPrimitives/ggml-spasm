# Benchmarks — RDNA 4 (`AMD Radeon AI PRO R9700`, `gfx1201`)

Head-to-head benchmarks comparing `llama.cpp`'s **ROCm/HIP**, **Vulkan (RADV)**, and **SPASM** backends on **AMD Radeon AI PRO R9700 (`gfx1201`, 64 CUs, 32 GiB VRAM)** across the same 6-model suite as [BENCHMARKS-RDNA35.md](BENCHMARKS-RDNA35.md). Single-GPU models run on the headless card (`0000:09:00.0`, avoiding display/compositor jitter); `NemoChonk-Nano-95B-A7B` (`31.70 GiB`) runs across both R9700s via `-sm layer` (noting that the second card is attached via PCIe Gen4 x4).

All tests are run at a **210 W power cap** (`70%` of the 300 W stock TDP) because it is significantly quieter and more power-efficient while retaining nearly all throughput. Raising the power limit by +43% to stock **300 W** yields only modest geometric-mean gains across backends:
- **Prefill (`llama-bench pp2048`, 24 configs):** ROCm **+11.6%**, Vulkan **+11.3%**, SPASM **+13.2%** (compute-heavy `Gemma-4-31B` long-context `head_dim=512` prefill benefits most at +20–31%).
- **Plain decode (`llama-bench tg128`, 24 configs):** ROCm **+3.8%**, Vulkan **+3.0%**, SPASM **+2.4%** (`llama-server` plain: +2.9% / +2.9% / +2.4%).
- **Speculative decode (`llama-server`, 12 configs):** ROCm **+6.1%**, Vulkan **+7.3%**, SPASM **+2.6%**.

All head-to-head comparisons standardize on **`q8_0` KV cache** (`-ctk q8_0 -ctv q8_0`). SPASM wins **86 / 106 (81.1%)** head-to-head cells overall: **30 / 37** context-sweep prefill, **32 / 37** context-sweep decode, **11 / 12** `llama-server` plain, **8 / 12** speculative decoding, and **5 / 8** multimodal vision (`mmproj`).

## At a Glance (`q8_0` KV, 210 W)

Throughput in tokens/sec (`t/s`, higher is better) and vision latency in `ms` (lower is better); `vs Best` compares SPASM against `max(ROCm, Vulkan)` (or `min / SPASM - 1` for latency).

| Model | Architecture (Active Weights) | Prefill (`d=0`) | Decode (`d=0`) | Best Speculative (`tg`) | Deepest Context (`tg`) | Vision (`896×896`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](#qwen38-27b) | Dense, 48 GDN + 16 full (16.6 GB) | **`1,330.3`** (+13.2%) | **`33.39`** (+10.1%) | **`72.41`** `MTP (n=6)` (+7.3%) | `14.67` @ 256K (-23.2%) |  |
| [Inkling-2-Mini](#inkling-2-mini) | MoE 8/128, 3× loop + ViT (4.1 GB) | **`2,745.0`** (+31.4%) | **`81.37`** (+27.8%) | **`85.69`** `DFlash2 (n=2)` (+3.6%) | **`41.49`** @ 256K (+14.2%) | **`601 ms`** (+15.1%) |
| [Gemma-4-31B](#gemma-4-31b) | Dense, 50 SWA + 10 global (18.3 GB) | **`1,156.2`** (+29.5%) | **`30.68`** (+8.0%) | **`97.87`** `MTP (n=6)` (+24.0%) | **`16.59`** @ 256K (+15.8%) |  |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | MoE 8/256, 30 GDN + QSA + ViT (3.2 GB) | `3,290.8` (-3.6%) | **`113.25`** (+14.5%) | **`131.47`** `MTP (n=2)` (+1.6%) | `11.15` @ 256K (-85.4%) | `2,317 ms` (-77.8%) |
| [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) | Dense, 39 SWA + 13 full + ViT (14.9 GB) | **`1,391.6`** (+5.4%) | **`38.57`** (+11.3%) | **`90.79`** `DFlash2 (n=15)` (+27.9%) | `27.70` @ 256K (-6.4%) | **`1,479 ms`** (+18.4%) |
| [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b-preview) | MoE 10/512 `IQ2_S`, 32 GDP + ViT (3.1 GB) | **`3,500.8`** (+36.6%) | **`94.51`** (+19.0%) | **`87.55`** `MTP (n=1)` (+2.6%) | **`50.19`** @ 1M (+76.9%) | **`909 ms`** (+20.4%) |

## Test Environment & Methodology

| Component | Specification |
| --- | --- |
| GPU | 2× AMD Radeon AI PRO R9700 (`gfx1201`, Navi 48 / RDNA 4, 64 CUs, 32 GiB GDDR6 @ `640.0 GB/s`, 210 W cap via `power1_cap=210000000` uW); 1-GPU tests on headless `0000:09:00.0` (`ROCm1`/`Vulkan1`/`SPASM1`), `NemoChonk` on both cards (`-sm layer`; `0000:03:00.0` Gen5 x16 + `0000:09:00.0` Gen4 x4) |
| CPU / RAM | AMD Ryzen 9 7950X (16 cores / 32 threads), 96 GiB DDR5 |
| OS / Kernel | Fedora Linux 45 (Workstation Edition), Linux `7.3.8-300.fc45.x86_64` |
| `llama.cpp` | `fb37e36ad` (`b13807`) — ROCm/HIP, Vulkan, and SPASM host binaries all built from the same commit |
| `ggml-spasm` / `spasm` | `ggml-spasm` `f606324` (`2,241` target checks, dual-arch RDNA kernels, async cross-GPU SDMA copy, 16-slot PM4 graph replay), `spasm` `7a27adc` |
| ROCm / HIP | `rocm-hip-devel` `7.2.2-4.fc45` |
| Vulkan | Mesa `26.2.8` RADV (`GFX1201`) |

- **Flags:** `-fa on -ctk q8_0 -ctv q8_0 -ub 1024` (`-p 2048 -r 3` for `llama-bench`; `-fit off -c 32768 --temp 0`, `n=256`, 2 reps via `/v1/chat/completions` for `llama-server`). Default `-ngl` (`-1` / all layers) and `-b 2048` are used.
- **Context depths:** `0`, `8K`, `32K` use `llama-bench` (`pp2048` / `tg128`); `64K`, `128K`, `256K`, `1M` (marked `*`) use [`tools/bench_deep_ctx.cpp`](tools/bench_deep_ctx.cpp) (`1M` uses `pp512` / `tg32` at `-ub 128`).
- **Formatting:** Fastest backend in each row is **`bolded`**. `OOM` indicates the configuration exceeded device memory; blank cells indicate no `mmproj` available. `Theo tg` and `% Theo` reference the hardware memory-bandwidth decode roofline (see [Theoretical Decode Roofline](#theoretical-decode-roofline)).

---

## Qwen3.8-27B

> **Files:** `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head) · **Architecture:** Dense, 48 GDN + 16 full attention · **Active per token:** `16.58 GB` weights + `302 MB` GDN state R+W (`16.88 GB` base) · **KV / 1K:** `67.11 MB` (`f16`) / `35.65 MB` (`q8_0`) / `27.26 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,175.2 | 1,054.9 | **`1,330.3`** | +13.2% | 30.02 | 30.33 | **`33.39`** | +10.1% | 37.90 (88.1%) |
| 8K | 1,080.3 | 975.7 | **`1,192.9`** | +10.4% | 28.94 | 29.65 | **`32.14`** | +8.4% | 37.27 (86.2%) |
| 32K | 852.1 | 795.8 | **`900.8`** | +5.7% | 26.06 | 28.19 | **`28.75`** | +2.0% | 35.50 (81.0%) |
| 64K* | 676.0 | 674.9 | **`682.6`** | +1.0% | 22.92 | **`26.51`** | 25.29 | -4.6% | 33.39 (75.7%) |
| 128K* | 476.7 | **`500.7`** | 457.4 | -8.7% | 16.00 | **`23.63`** | 20.35 | -13.9% | 29.84 (68.2%) |
| 256K* | 301.0 | **`318.4`** | 256.5 | -19.5% | 8.73 | **`19.10`** | 14.67 | -23.2% | 24.60 (59.6%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `2.27 GiB` at `64K`, `4.40 GiB` at `128K`, `8.65 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 119 | 29.88 | 30.25 | **`33.34`** | +10.2% | — |
| plain | 11,252 | 28.49 | 29.16 | **`31.61`** | +8.4% | — |
| MTP (n=6) | 119 | 67.49 | 65.75 | **`72.41`** | +7.3% | 55.4% / 52.9% / 56.6% |
| MTP (n=6) | 11,252 | **`54.58`** | 53.82 | 49.15 | -9.9% | 46.3% / 45.3% / 35.4% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` |  |  |  |  |
| `896×896` |  |  |  |  |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 2.15 GiB | 931.6 | **`29.69`** | +2.8% |
| 32K | `q8_0` | 1.21 GiB | 916.6 | 28.89 | — |
| 32K | `k8v4` | 0.96 GiB | 914.5 | 29.20 | +1.1% |
| 32K | `k4v4` | 0.71 GiB | 907.6 | 29.02 | +0.4% |
| 64K | `f16` | 4.15 GiB | 705.8 | **`26.83`** | +5.6% |
| 64K | `q8_0` | 2.27 GiB | 690.3 | 25.41 | — |
| 64K | `k8v4` | 1.77 GiB | 689.0 | 25.94 | +2.1% |
| 64K | `k4v4` | 1.27 GiB | 685.9 | 25.74 | +1.3% |
| 128K | `f16` | 8.15 GiB | 466.5 | **`22.56`** | +10.2% |
| 128K | `q8_0` | 4.40 GiB | 454.2 | 20.48 | — |
| 128K | `k8v4` | 3.40 GiB | 453.1 | 21.23 | +3.7% |
| 128K | `k4v4` | 2.40 GiB | 451.8 | 20.99 | +2.5% |
| 256K | `f16` |  | OOM | OOM |  |
| 256K | `q8_0` | 8.65 GiB | 258.0 | 14.73 | — |
| 256K | `k8v4` | 6.65 GiB | 8.9 | **`15.47`** | +5.0% |
| 256K | `k4v4` |  | Timeout† | Timeout† |  |

*†Hit 120 s per-dispatch timeout when dequantized F16 K+V exceeded RDNA 4's `640 MiB` scratch cap and fell back to scalar `Q4_0` prefill.*

---

## Inkling-2-Mini

> **Files:** `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf` + `Inkling-2-Mini-UD-mmproj.gguf` · **Architecture:** MoE 8/128, 3× looped blocks, 40 SWA-1024 + 8 full attention · **Active per token:** `4.06 GB` weights · **KV / 1K:** `33.55 MB` (`f16`) / `17.83 MB` (`q8_0`) / `13.63 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,088.4 | 1,905.4 | **`2,745.0`** | +31.4% | 63.67 | 62.47 | **`81.37`** | +27.8% | 157.34 (51.7%) |
| 8K | 1,754.9 | 1,726.8 | **`2,369.4`** | +35.0% | 61.46 | 60.04 | **`74.76`** | +21.6% | 149.06 (50.2%) |
| 32K | 1,284.5 | 1,365.4 | **`1,743.0`** | +27.7% | 57.87 | 56.73 | **`68.89`** | +19.0% | 135.55 (50.8%) |
| 64K* | 937.5 | 1,094.8 | **`1,293.2`** | +18.1% | 52.74 | 52.84 | **`63.22`** | +19.6% | 120.94 (52.3%) |
| 128K* | 616.2 | 780.0 | **`851.9`** | +9.2% | 45.20 | 46.41 | **`54.06`** | +16.5% | 99.49 (54.3%) |
| 256K* | 322.3 | **`397.6`** | 375.9 | -5.4% | 34.13 | 36.33 | **`41.49`** | +14.2% | 73.44 (56.5%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `1.15 GiB` at `64K`, `2.21 GiB` at `128K`, `4.34 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 89 | 62.53 | 61.52 | **`78.11`** | +24.9% | — |
| plain | 11,802 | 56.95 | 57.25 | **`63.76`** | +11.4% | — |
| DFlash2 (n=2) | 89 | 82.74 | 72.47 | **`85.69`** | +3.6% | 56.5% / 59.7% / 59.2% |
| DFlash2 (n=2) | 11,802 | **`74.02`** | 69.16 | 73.38 | -0.9% | 63.8% / 59.2% / 58.8% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (170 tok) | 455.2 ms | 418.0 ms | **`365.4 ms`** | +14.4% |
| `896×896` (555 tok) | 791.6 ms | 692.2 ms | **`601.4 ms`** | +15.1% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 1.16 GiB | 1,778.3 | 65.01 | -6.6% |
| 32K | `q8_0` | 0.62 GiB | 1,739.4 | 69.62 | — |
| 32K | `k8v4` | 0.47 GiB | 1,723.5 | **`69.70`** | +0.1% |
| 32K | `k4v4` | 0.33 GiB | 1,710.9 | 69.59 | -0.0% |
| 64K | `f16` | 2.16 GiB | 1,334.1 | 55.31 | -12.6% |
| 64K | `q8_0` | 1.15 GiB | 1,304.0 | 63.26 | — |
| 64K | `k8v4` | 0.88 GiB | 1,306.8 | **`63.40`** | +0.2% |
| 64K | `k4v4` | 0.61 GiB | 1,299.4 | 63.29 | +0.0% |
| 128K | `f16` | 4.16 GiB | 688.8 | 42.23 | -21.5% |
| 128K | `q8_0` | 2.21 GiB | 676.8 | 53.80 | — |
| 128K | `k8v4` | 1.69 GiB | 677.0 | **`53.87`** | +0.1% |
| 128K | `k4v4` | 1.17 GiB | 679.6 | 53.64 | -0.3% |
| 256K | `f16` | 8.16 GiB | 392.7 | 28.88 | -30.4% |
| 256K | `q8_0` | 4.34 GiB | 378.7 | 41.48 | — |
| 256K | `k8v4` | 3.32 GiB | 26.6 | **`41.63`** | +0.4% |
| 256K | `k4v4` | 2.30 GiB | 22.5 | 41.28 | -0.5% |

---

## Gemma-4-31B

> **Files:** `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf` · **Architecture:** Dense, 50 SWA-1024 + 10 global (`head_dim=512`), tied LM head · **Active per token:** `18.31 GB` weights · **KV / 1K:** `83.89 MB` (`f16`) / `44.56 MB` (`q8_0`) / `34.08 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 892.6 | 852.0 | **`1,156.2`** | +29.5% | 27.13 | 28.40 | **`30.68`** | +8.0% | 34.90 (87.9%) |
| 8K | 597.6 | 754.4 | **`951.1`** | +26.1% | 25.68 | 26.58 | **`28.80`** | +8.4% | 33.49 (86.0%) |
| 32K | 317.6 | 571.7 | **`638.5`** | +11.7% | 23.83 | 24.83 | **`26.77`** | +7.8% | 31.71 (84.4%) |
| 64K* | 198.8 | 437.6 | **`449.8`** | +2.8% | 21.82 | 22.89 | **`24.56`** | +7.3% | 29.62 (82.9%) |
| 128K* | 112.4 | **`296.1`** | 153.0 | -48.3% | 18.56 | 19.91 | **`21.04`** | +5.7% | 26.16 (80.4%) |
| 256K* | 59.8 | TDR† | **`82.1`** | +37.2% | 14.33 | TDR† | **`16.59`** | +15.8% | 21.22 (78.2%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `3.07 GiB` at `64K`, `5.73 GiB` at `128K`, `11.04 GiB` at `256K`). †Vulkan/RADV hit a GPU TDR (`device lost`) at `256K`; `vs Best` compares SPASM against ROCm.*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 90 | 26.89 | 28.06 | **`30.11`** | +7.3% | — |
| plain | 11,214 | 23.57 | **`25.72`** | 24.96 | -3.0% | — |
| MTP (n=6) | 90 | 77.61 | 78.92 | **`97.87`** | +24.0% | 61.2% / 59.8% / 64.4% |
| MTP (n=6) | 11,214 | 71.98 | 78.19 | **`96.15`** | +23.0% | 78.7% / 73.8% / 77.8% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` |  |  |  |  |
| `896×896` |  |  |  |  |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 3.28 GiB | 657.4 | 26.55 | -0.9% |
| 32K | `q8_0` | 1.74 GiB | 651.2 | **`26.80`** | — |
| 32K | `k8v4` | 1.33 GiB | 649.1 | 22.86 | -14.7% |
| 32K | `k4v4` | 0.92 GiB | 658.1 | 22.63 | -15.6% |
| 64K | `f16` | 5.78 GiB | 459.7 | 23.80 | -3.3% |
| 64K | `q8_0` | 3.07 GiB | 454.6 | **`24.61`** | — |
| 64K | `k8v4` | 2.35 GiB | 454.1 | 18.67 | -24.1% |
| 64K | `k4v4` | 1.63 GiB | 459.3 | 18.39 | -25.3% |
| 128K | `f16` | 10.78 GiB | 284.6 | 19.75 | -6.4% |
| 128K | `q8_0` | 5.73 GiB | 153.5 | **`21.09`** | — |
| 128K | `k8v4` | 4.38 GiB | 12.2 | 13.62 | -35.4% |
| 128K | `k4v4` | 3.03 GiB | 9.6 | 13.34 | -36.7% |
| 256K | `f16` |  | OOM | OOM |  |
| 256K | `q8_0` | 11.04 GiB | 82.4 | **`16.63`** | — |
| 256K | `k8v4` |  | Timeout† | Timeout† |  |
| 256K | `k4v4` |  | Timeout† | Timeout† |  |

*†Hit 120 s per-dispatch timeout when dequantized F16 K+V exceeded RDNA 4's `640 MiB` scratch cap and fell back to scalar `Q4_0` prefill.*

---

## Qwen4-35B-A3B

> **Files:** `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards, lazy-loaded 20B PLE + built-in `blk.40` MTP head) + `mmproj-Qwen4-35B-A3B-UD-F16.gguf` · **Architecture:** MoE 8/256, 30 GDN + 10 full w/ QSA top-2048 · **Active per token:** `3.19 GB` weights + `126 MB` GDN state R+W (`3.32 GB` base) · **KV / 1K:** `0.66 MB` (`f16`) / `0.35 MB` (`q8_0`) / `0.27 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **`3,414.4`** | 3,391.0 | 3,290.8 | -3.6% | 60.61 | 98.95 | **`113.25`** | +14.5% | 192.97 (58.7%) |
| 8K | **`3,135.1`** | 2,904.3 | 2,971.8 | -5.2% | 57.88 | 95.54 | **`108.50`** | +13.6% | 191.56 (56.6%) |
| 32K | 2,798.8 | 2,572.2 | **`2,925.6`** | +4.5% | 53.91 | 91.98 | **`103.38`** | +12.4% | 191.08 (54.1%) |
| 64K* | 2,782.2 | 2,643.1 | **`3,256.2`** | +17.0% | 49.60 | 89.75 | **`103.45`** | +15.3% | 190.45 (54.3%) |
| 128K* | 2,420.4 | 2,293.4 | **`2,915.9`** | +20.5% | 39.02 | 84.58 | **`98.90`** | +16.9% | 189.20 (52.3%) |
| 256K* | **`1,808.0`** | 1,677.3 | 187.2 | -89.6% | 23.62 | **`76.11`** | 11.15 | -85.4% | 186.74 (6.0%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.89 GiB` at `64K`, `1.73 GiB` at `128K`, `3.39 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 89 | 61.06 | 100.35 | **`111.40`** | +11.0% | — |
| plain | 11,222 | 57.89 | 97.87 | **`108.80`** | +11.2% | — |
| MTP (n=2) | 89 | 104.00 | 129.35 | **`131.47`** | +1.6% | 67.3% / 64.1% / 60.4% |
| MTP (n=2) | 11,222 | 91.36 | **`128.16`** | 123.16 | -3.9% | 61.1% / 68.4% / 56.5% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (227 tok) | 357.0 ms | **`304.5 ms`** | 476.2 ms | -36.1% |
| `896×896` (815 tok) | 760.0 ms | **`513.8 ms`** | 2,316.7 ms | -77.8% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.84 GiB | 3,642.0 | **`107.30`** | +1.3% |
| 32K | `q8_0` | 0.48 GiB | 3,452.1 | 105.89 | — |
| 32K | `k8v4` | 0.40 GiB | 3,536.1 | 105.73 | -0.2% |
| 32K | `k4v4` | 0.28 GiB | 3,584.2 | 106.68 | +0.7% |
| 64K | `f16` | 1.63 GiB | 3,413.5 | **`104.89`** | +1.4% |
| 64K | `q8_0` | 0.89 GiB | 3,260.4 | 103.40 | — |
| 64K | `k8v4` | 0.74 GiB | 3,314.9 | 103.61 | +0.2% |
| 64K | `k4v4` | 0.50 GiB | 3,364.0 | 102.99 | -0.4% |
| 128K | `f16` | 3.19 GiB | 2,715.2 | **`99.38`** | +0.6% |
| 128K | `q8_0` | 1.73 GiB | 2,883.3 | 98.81 | — |
| 128K | `k8v4` | 1.42 GiB | 2,936.9 | 98.83 | +0.0% |
| 128K | `k4v4` | 0.95 GiB | 2,963.7 | 95.91 | -2.9% |
| 256K | `f16` | 6.32 GiB | 188.4 | 11.15 | -0.1% |
| 256K | `q8_0` | 3.39 GiB | 188.4 | **`11.16`** | — |
| 256K | `k8v4` | 2.77 GiB | 188.6 | **`11.16`** | +0.0% |
| 256K | `k4v4` | 1.83 GiB | 188.8 | 11.04 | -1.1% |

---

## Muse-Glimmer-1.5-30B

> **Files:** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`DFlash2` `b=16`) + `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (50-layer `Q4_1`/`Q8_0` ViT) · **Architecture:** Dense, 39 SWA-2048 + 13 full attention · **Active per token:** `14.92 GB` weights · **KV / 1K:** `13.63 MB` (`f16`) / `7.24 MB` (`q8_0`) / `5.54 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,319.7 | 1,067.0 | **`1,391.6`** | +5.4% | 31.80 | 34.66 | **`38.57`** | +11.3% | 42.90 (89.9%) |
| 8K | 1,213.9 | 1,001.4 | **`1,296.5`** | +6.8% | 31.14 | 34.13 | **`37.14`** | +8.8% | 42.61 (87.2%) |
| 32K | 1,045.2 | 873.1 | **`1,128.8`** | +8.0% | 30.22 | 33.52 | **`35.91`** | +7.1% | 42.13 (85.2%) |
| 64K* | 889.3 | 757.0 | **`964.0`** | +8.4% | 29.18 | 32.84 | **`34.44`** | +4.9% | 41.49 (83.0%) |
| 128K* | 683.4 | 592.8 | **`739.0`** | +8.1% | 27.29 | 31.68 | **`31.85`** | +0.5% | 40.28 (79.1%) |
| 256K* | 468.2 | 450.0 | **`488.5`** | +4.3% | 23.95 | **`29.58`** | 27.70 | -6.4% | 38.06 (72.8%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.47 GiB` at `64K`, `0.91 GiB` at `128K`, `1.77 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 217 | 31.65 | 34.26 | **`38.11`** | +11.2% | — |
| plain | 10,983 | 30.21 | 33.62 | **`36.24`** | +7.8% | — |
| DFlash2 (n=15) | 217 | **`86.18`** | 49.18 | 79.03 | -8.3% | 21.9% / 19.7% / 15.9% |
| DFlash2 (n=15) | 10,983 | 70.96 | 50.27 | **`90.79`** | +27.9% | 19.4% / 22.4% / 24.7% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (417 tok) | 666.6 ms | 706.5 ms | **`561.3 ms`** | +18.8% |
| `896×896` (1,185 tok) | 1,915.3 ms | 1,750.7 ms | **`1,478.8 ms`** | +18.4% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.48 GiB | 1,184.5 | **`37.00`** | +2.8% |
| 32K | `q8_0` | 0.26 GiB | 1,163.5 | 35.98 | — |
| 32K | `k8v4` | 0.20 GiB | 1,158.4 | 36.11 | +0.4% |
| 32K | `k4v4` | 0.14 GiB | 1,156.3 | 36.43 | +1.3% |
| 64K | `f16` | 0.89 GiB | 996.7 | **`35.76`** | +3.7% |
| 64K | `q8_0` | 0.47 GiB | 983.2 | 34.50 | — |
| 64K | `k8v4` | 0.36 GiB | 981.4 | 34.70 | +0.6% |
| 64K | `k4v4` | 0.25 GiB | 978.8 | 35.10 | +1.7% |
| 128K | `f16` | 1.70 GiB | 741.3 | **`33.65`** | +5.7% |
| 128K | `q8_0` | 0.91 GiB | 732.6 | 31.83 | — |
| 128K | `k8v4` | 0.69 GiB | 731.8 | 32.15 | +1.0% |
| 128K | `k4v4` | 0.48 GiB | 731.1 | 32.69 | +2.7% |
| 256K | `f16` | 3.33 GiB | 499.1 | **`30.10`** | +8.6% |
| 256K | `q8_0` | 1.77 GiB | 493.4 | 27.71 | — |
| 256K | `k8v4` | 1.35 GiB | 493.6 | 28.11 | +1.4% |
| 256K | `k4v4` | 0.94 GiB | 493.1 | 28.84 | +4.1% |

---

## NemoChonk-Nano-95B-A7B-Preview

> **Dual-GPU (`-sm layer`, `0/1`; card 1 on PCIe Gen4 x4)** · **Files:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` (`31.70 GiB`, 95.19B / ~7B active) + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.29 GiB`) + `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`1.70 GiB`, 30-layer Pixtral ViT) · **Architecture:** MoE 10/512 (`IQ2_S`), 32 Gated Delta Product + 8 MQA-16 w/ `LIGHTNING_INDEXER` (top-2048) + 3-stream HyperConnections · **Active per token:** `3.10 GB` weights + `50 MB` GDP state R+W (`3.15 GB` base) · **KV / 1K:** `5.57 MB` (`q8_0`) / `4.52 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,563.7 | 2,429.6 | **`3,500.8`** | +36.6% | 68.07 | 79.45 | **`94.51`** | +19.0% | 203.17 (46.5%) |
| 8K | 2,214.7 | 2,059.0 | **`3,069.4`** | +38.6% | 64.23 | 74.85 | **`90.25`** | +20.6% | 200.28 (45.1%) |
| 32K | 1,813.7 | 1,726.3 | **`2,916.8`** | +60.8% | 61.58 | 70.42 | **`88.95`** | +26.3% | 192.04 (46.3%) |
| 64K* | 1,640.9 | 1,505.2 | **`2,961.7`** | +80.5% | 57.83 | 68.03 | **`86.78`** | +27.6% | 182.06 (47.7%) |
| 128K* | 1,193.1 | 1,083.8 | **`2,442.7`** | +104.7% | 52.80 | 61.97 | **`81.73`** | +31.9% | 164.94 (49.6%) |
| 256K* | 590.5 | 578.0 | **`1,354.0`** | +129.3% | 44.40 | 53.40 | **`73.85`** | +38.3% | 138.86 (53.2%) |
| 1M* | 150.1 | 232.5 | **`359.0`** | +54.4% | 22.19 | 28.37 | **`50.19`** | +76.9% | 71.20 (70.5%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.39 GiB` at `64K`, `0.72 GiB` at `128K`, `1.39 GiB` at `256K`, `5.39 GiB` at `1M`). `1M*` uses `pp512` / `tg32` at `-ub 128`.*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 81 | 67.00 | 77.54 | **`89.86`** | +15.9% | — |
| plain | 10,939 | 62.58 | 73.17 | **`85.89`** | +17.4% | — |
| MTP (n=1) | 81 | 79.85 | 80.14 | **`85.13`** | +6.2% | 67.1% / 62.8% / 60.8% |
| MTP (n=1) | 10,939 | 79.50 | 85.31 | **`87.55`** | +2.6% | 77.1% / 81.4% / 74.7% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (294 tok) | **`400.2 ms`** | 445.5 ms | 582.0 ms | -31.2% |
| `896×896` (1,078 tok) | 1,094.0 ms | 1,106.3 ms | **`909.0 ms`** | +20.4% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.37 GiB | 3,339.0 | **`90.25`** | +1.9% |
| 32K | `q8_0` | 0.22 GiB | 3,256.0 | 88.53 | — |
| 32K | `k8v4` | 0.19 GiB | 3,258.7 | 89.05 | +0.6% |
| 32K | `k4v4` | 0.14 GiB | 3,267.4 | 88.87 | +0.4% |
| 64K | `f16` | 0.68 GiB | 3,133.7 | **`87.73`** | +1.4% |
| 64K | `q8_0` | 0.39 GiB | 2,983.7 | 86.51 | — |
| 64K | `k8v4` | 0.32 GiB | 2,990.2 | 86.82 | +0.4% |
| 64K | `k4v4` | 0.23 GiB | 3,010.4 | 86.73 | +0.3% |
| 128K | `f16` | 1.31 GiB | 1,890.7 | **`83.61`** | +2.9% |
| 128K | `q8_0` | 0.72 GiB | 1,816.9 | 81.29 | — |
| 128K | `k8v4` | 0.59 GiB | 1,824.8 | 81.61 | +0.4% |
| 128K | `k4v4` | 0.41 GiB | 1,833.7 | 82.00 | +0.9% |
| 256K | `f16` | 2.56 GiB | 1,408.6 | **`76.44`** | +3.4% |
| 256K | `q8_0` | 1.39 GiB | 1,356.8 | 73.94 | — |
| 256K | `k8v4` | 1.14 GiB | 1,364.0 | 74.30 | +0.5% |
| 256K | `k4v4` | 0.76 GiB | 1,360.5 | 75.02 | +1.5% |
| **1M** | `f16` | 10.08 GiB | 375.5 | **`53.81`** | +7.4% |
| **1M** | `q8_0` | 5.39 GiB | 359.9 | 50.10 | — |
| **1M** | `k8v4` | 4.39 GiB | 361.4 | 50.27 | +0.3% |
| **1M** | `k4v4` | 2.89 GiB | 359.6 | 52.33 | +4.5% |

*`1M` rows use `pp512` / `tg32` at `-ub 128`.*

---

## Theoretical Decode Roofline

Single-token autoregressive decode (`tg128`) is memory-bandwidth bound: each generated token must stream all active model weights, recurrent state updates, and active KV cache entries from memory.

- **Hardware VRAM pin peak (`BW_peak`):** **`640.0 GB/s`** (decimal `10^9 B/s`, 256-bit GDDR6 @ 20 Gbps: `32 B × 20 GT/s`).
- **Formula** (computed from exact GGUF tensor headers via [`tools/calc_roofline.py`](tools/calc_roofline.py) `--bw 640.0`):
  $$\text{Theo tg}(d) = \frac{\text{BW}_{\text{peak}}}{B_{\text{weights,active}} + B_{\text{state,rw}} + B_{\text{KV,active}}(d + n_{\text{tg}}/2)}$$
  Excludes 1-row embedding lookups (`token_embd.weight` when a separate `output.weight` exists, `per_layer_token_embd.weight`) and unexecuted MTP blocks; includes tied `token_embd.weight` (`Gemma-4-31B`); scales MoE `*_exps` by $K/E$ and looped blocks by `loop.count`; counts recurrent GDN/GDP state as read + write ($2\times$ F32); and models full, SWA-capped, and sparse `top_k = 2048` KV + indexer geometry.

## Numerical Fidelity (Perplexity & KL Divergence vs. CPU `f16`)

Measured with [`tools/check_kld.py`](tools/check_kld.py) using `llama-perplexity` (`--save-all-logits` / `--kl-divergence`) against a cached **CPU `f16`-KV baseline** (`-dev none -ngl 0 -fa on -ctk f16 -ctv f16`) on `wikitext-2-raw/wiki.test.raw`, in both **prefill** (`-b 512 -ub 512`, `2` chunks except `1` chunk on `Gemma-4-31B`) and **single-token decode** (`-b 1 -ub 1`, `1` chunk). Lower KLD is closer to CPU.

### Cross-Backend Fidelity (`ROCm` vs. `Vulkan` vs. `SPASM`, `q8_0` KV)

| Model | Mode | CPU PPL | ROCm KLD | Vulkan KLD | SPASM KLD | PPL (R / V / S) | Same Top-1 (R / V / S) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | prefill | 6.131 | 0.00187 | 0.00195 | **`0.00177`** | 6.128 / 6.136 / 6.138 | 98.2% / 97.8% / 98.4% |
| Qwen3.8-27B | decode | 4.330 | 0.00169 | **`0.00139`** | 0.00152 | 4.326 / 4.319 / 4.320 | 98.8% / 99.6% / 99.6% |
| Inkling-2-Mini | prefill | 6.466 | 0.00229 | 0.00198 | **`0.00175`** | 6.459 / 6.441 / 6.476 | 97.8% / 97.6% / 98.0% |
| Inkling-2-Mini | decode | 5.274 | 0.00171 | 0.00180 | **`0.00168`** | 5.270 / 5.262 / 5.245 | 98.0% / 98.4% / 99.2% |
| Gemma-4-31B‡ | prefill | 14.466 | 0.00846 | 0.01035 | **`0.00823`** | 16.428 / 16.154 / 16.545 | 98.0% / 97.6% / 98.0% |
| Gemma-4-31B‡ | decode | 14.466 | **`0.00784`** | 0.00847 | 0.01164 | 16.599 / 16.435 / 16.821 | 98.0% / 97.3% / 98.4% |
| Qwen4-35B-A3B | prefill | 4.749 | 0.02334 | **`0.01974`** | 0.02546 | 4.761 / 4.839 / 4.756 | 95.7% / 94.5% / 92.9% |
| Qwen4-35B-A3B | decode | 3.711 | 0.02197 | **`0.02113`** | 0.02167 | 3.711 / 3.691 / 3.731 | 94.9% / 95.7% / 95.7% |
| Muse-Glimmer-1.5-30B | prefill | 5.632 | 0.00181 | 0.00217 | **`0.00158`** | 5.632 / 5.638 / 5.611 | 97.6% / 97.1% / 97.8% |
| Muse-Glimmer-1.5-30B | decode | 4.801 | 0.00145 | **`0.00145`** | 0.00146 | 4.773 / 4.785 / 4.769 | 97.6% / 98.0% / 97.3% |
| NemoChonk-Nano-95B | prefill | 5.865 | 0.00281 | 0.00256 | **`0.00231`** | 5.925 / 5.923 / 5.911 | 98.8% / 98.2% / 98.2% |
| NemoChonk-Nano-95B | decode | 4.546 | 0.00232 | **`0.00205`** | 0.00251 | 4.560 / 4.562 / 4.561 | 98.0% / 98.8% / 99.2% |

‡ `Gemma-4-31B-it` is evaluated on `1` chunk (`c=512`, `255` scored tokens) wrapped in Gemma 4's turn header. Because `llama-perplexity`'s `--save-all-logits` clamps reference log-probs at `NLL <= 16.0`, the stored `CPU PPL` reads `14.466` while ROCm, Vulkan, and SPASM all agree closely around `16.2–16.8`.

### SPASM KV Quantization Fidelity (`c=512`, vs. CPU `f16` Baseline)

| Model | Mode | `f16` KLD (Top-1) | `q8_0` KLD (Top-1) | `k8v4` KLD (Top-1) | `k4v4` KLD (Top-1) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | prefill | 0.00177 (98.2%) | 0.00177 (98.4%) | **0.00252 (97.5%)** | 0.00364 (97.6%) |
| Qwen3.8-27B | decode | 0.00146 (98.4%) | 0.00152 (99.6%) | **0.00242 (98.0%)** | 0.00338 (98.0%) |
| Inkling-2-Mini | prefill | 0.00202 (97.8%) | 0.00175 (98.0%) | **0.00461 (96.7%)** | 0.00688 (96.9%) |
| Inkling-2-Mini | decode | 0.00120 (98.0%) | 0.00168 (99.2%) | **0.00503 (96.1%)** | 0.00762 (95.3%) |
| Gemma-4-31B‡ | prefill | 0.01046 (98.0%) | 0.00823 (98.0%) | **0.03719 (95.3%)** | 0.03701 (93.7%) |
| Gemma-4-31B‡ | decode | 0.01170 (98.0%) | 0.01164 (98.4%) | **0.03902 (95.3%)** | 0.06182 (93.3%) |
| Qwen4-35B-A3B | prefill | 0.02179 (93.7%) | 0.02546 (92.9%) | **0.03338 (94.5%)** | 0.02971 (93.5%) |
| Qwen4-35B-A3B | decode | 0.01610 (96.5%) | 0.02167 (95.7%) | **0.02380 (96.9%)** | 0.02702 (96.1%) |
| Muse-Glimmer-1.5-30B | prefill | 0.00153 (98.0%) | 0.00158 (97.8%) | **0.00379 (96.5%)** | 0.01089 (95.3%) |
| Muse-Glimmer-1.5-30B | decode | 0.00142 (98.4%) | 0.00146 (97.3%) | **0.00333 (98.0%)** | 0.00874 (95.3%) |
| NemoChonk-Nano-95B | prefill | 0.00243 (98.4%) | 0.00231 (98.2%) | **0.00286 (98.4%)** | 0.00405 (98.4%) |
| NemoChonk-Nano-95B | decode | 0.00213 (98.0%) | 0.00251 (99.2%) | **0.00329 (98.4%)** | 0.00317 (98.8%) |
