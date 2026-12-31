# Benchmarks — RDNA 3.5 APU (`AMD Radeon 890M`, `gfx1150`)

Head-to-head benchmarks comparing `llama.cpp`'s **ROCm/HIP**, **Vulkan (RADV)**, and **SPASM** backends on an integrated AMD Radeon 890M (`gfx1150`, 16 CUs) across 6 models (dense, MoE, looped, sparse-attention, speculative, and multimodal vision). See [BENCHMARKS-RDNA4.md](BENCHMARKS-RDNA4.md) for discrete RDNA 4 (`gfx1201`) results and [APU Memory Configuration](README.md#apu-memory-configuration-linux--kfd) for Linux/KFD UMA carveout guidance.

All head-to-head comparisons standardize on **`q8_0` KV cache** (`-ctk q8_0 -ctv q8_0`). SPASM wins **98 / 106 (92.5%)** head-to-head cells overall: **36 / 37** context-sweep prefill, **35 / 37** context-sweep decode, **12 / 12** `llama-server` plain, **9 / 12** speculative decoding, and **6 / 8** multimodal vision (`mmproj`).

## At a Glance (`q8_0` KV)

Throughput in tokens/sec (`t/s`, higher is better) and vision latency in `ms` (lower is better); `vs Best` compares SPASM against `max(ROCm, Vulkan)` (or `min / SPASM - 1` for latency).

| Model | Architecture (Active Weights) | Prefill (`d=0`) | Decode (`d=0`) | Best Speculative (`tg`) | Deepest Context (`tg`) | Vision (`896×896`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](#qwen38-27b) | Dense, 48 GDN + 16 full (16.6 GB) | **`183.6`** (+52.3%) | **`5.56`** (+1.8%) | **`11.02`** `MTP (n=6)` (+12.6%) | **`3.44`** @ 256K (+3.9%) |  |
| [Inkling-2-Mini](#inkling-2-mini) | MoE 8/128, 3× loop + ViT (4.1 GB) | **`429.3`** (+41.3%) | **`21.14`** (+10.1%) | **`20.61`** `DFlash2 (n=2)` (+7.1%) | **`10.14`** @ 256K (+20.7%) | **`2,395 ms`** (+33.1%) |
| [Gemma-4-31B](#gemma-4-31b) | Dense, 50 SWA + 10 global (18.3 GB) | **`154.6`** (+44.7%) | **`5.16`** (+2.0%) | **`19.90`** `MTP (n=6)` (+35.7%) | **`2.92`** @ 256K (+16.3%) |  |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | MoE 8/256, 30 GDN + QSA + ViT (3.2 GB) | **`722.3`** (+28.0%) | **`25.07`** (+0.7%) | `31.60` `MTP (n=2)` (-0.1%) | `13.14` @ 256K (-30.4%) | `18,336 ms` (-84.8%) |
| [Muse-Glimmer-1.5-30B](#muse-glimmer-15-30b) | Dense, 39 SWA + 13 full + ViT (14.9 GB) | **`190.1`** (+45.3%) | **`6.41`** (+2.4%) | **`18.39`** `DFlash2 (n=15)` (+26.4%) | **`5.54`** @ 256K (+1.8%) | **`10,177 ms`** (+29.0%) |
| [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b-preview) | MoE 10/512 `IQ2_S`, 32 GDP + ViT (3.1 GB) | **`344.5`** (+22.1%) | **`24.45`** (+2.4%) | **`25.04`** `MTP (n=1)` (+2.8%) | **`14.25`** @ 1M (+58.7%) | **`6,200 ms`** (+16.6%) |

## Test Environment & Methodology

| Component | Specification |
| --- | --- |
| GPU | AMD Radeon 890M (`gfx1150`, RDNA 3.5 / Strix Point, 16 CUs, ~24–28 W sustained APU STAPM envelope) |
| CPU / RAM | AMD Ryzen AI 9 HX 370 (12 cores / 24 threads), 64 GiB LPDDR5X-7500 unified RAM (`120.0 GB/s` pin peak; `4 GiB` BIOS carveout / `58.46 GiB` KFD GTT) |
| OS / Kernel | Fedora Linux 45 (Workstation Edition), Linux `7.3.10-300.fc45.x86_64` |
| `llama.cpp` | `fb37e36ad` (`b13807`) — ROCm/HIP, Vulkan, and SPASM host binaries all built from the same commit |
| `ggml-spasm` / `spasm` | `ggml-spasm` `f606324` (`2,241` target checks, RDNA 4→3.5 lowering, native GFX11.5 PM4 queue, KFD interrupt sync, 16-slot PM4 graph replay, load-time `T16` weight repacking, native `Q8_0`/`Q4_0` KV kernels), `spasm` `7a27adc` |
| ROCm / HIP | `rocm-hip-devel` `7.2.2-4.fc45` |
| Vulkan | Mesa `26.3.2` RADV STRIX1 |

- **Flags:** Single idle GPU, `-fa on -ctk q8_0 -ctv q8_0 -ub 1024` (`-p 2048 -r 3` for `llama-bench`; `-fit off -c 32768 --temp 0`, `n=256` via `/v1/chat/completions` for `llama-server`). Default `-ngl` (`-1` / all layers) and `-b 2048` are used.
- **Context depths:** `0`, `8K` use `llama-bench` (`pp2048` / `tg128`); `32K`, `64K`, `128K`, `256K`, `1M` (marked `*`) use [`tools/bench_deep_ctx.cpp`](tools/bench_deep_ctx.cpp) (`1M` uses `pp512` / `tg32` at `-ub 128`).
- **Thermal control:** Between every test (and between `pp` and `tg` stages), the harness cools the APU back to `<= 45 °C` (30 s fallback if sensor unavailable, 60 s max wait) to minimize STAPM `fclk` drift across consecutive runs.
- **Formatting:** Fastest backend in each row is **`bolded`**. `OOM` indicates the configuration exceeded device memory; blank cells indicate no `mmproj` available. `Theo tg` and `% Theo` reference the hardware memory-bandwidth decode roofline (see [Theoretical Decode Roofline](#theoretical-decode-roofline)).

---

## Qwen3.8-27B

> **Files:** `Qwen3.8-27B-UD-Q4_K_XL.gguf` (built-in MTP head) · **Architecture:** Dense, 48 GDN + 16 full attention · **Active per token:** `16.58 GB` weights + `302 MB` GDN state R+W (`16.88 GB` base) · **KV / 1K:** `67.11 MB` (`f16`) / `35.65 MB` (`q8_0`) / `27.26 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 113.0 | 120.6 | **`183.6`** | +52.3% | 5.30 | 5.46 | **`5.56`** | +1.8% | 7.11 (78.2%) |
| 8K | 94.9 | 112.3 | **`166.1`** | +47.8% | 5.07 | 5.34 | **`5.47`** | +2.4% | 6.99 (78.3%) |
| 32K* | 74.0 | 94.4 | **`129.9`** | +37.5% | 4.27 | 5.07 | **`5.21`** | +2.8% | 6.66 (78.2%) |
| 64K* | 53.9 | 78.5 | **`99.9`** | +27.2% | 3.35 | 4.74 | **`4.88`** | +3.0% | 6.26 (78.0%) |
| 128K* | 35.5 | 59.7 | **`66.2`** | +10.9% | 2.18 | 4.17 | **`4.31`** | +3.4% | 5.59 (77.1%) |
| 256K* | 21.4 | 40.1 | **`40.8`** | +1.8% | 1.21 | 3.31 | **`3.44`** | +3.9% | 4.61 (74.6%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `1.21 GiB` at `32K`, `2.27 GiB` at `64K`, `4.40 GiB` at `128K`, `8.65 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 119 | 5.30 | 5.44 | **`5.55`** | +2.0% | — |
| plain | 11,252 | 5.05 | 5.27 | **`5.42`** | +2.8% | — |
| MTP (n=6) | 119 | **`12.50`** | 12.43 | 10.31 | -17.5% | 56.6% / 56.6% / 37.2% |
| MTP (n=6) | 11,252 | 9.79 | 9.67 | **`11.02`** | +12.6% | 43.5% / 44.4% / 44.7% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` |  |  |  |  |
| `896×896` |  |  |  |  |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 2.15 GiB | 132.5 | 5.01 | -3.8% |
| 32K | `q8_0` | 1.21 GiB | 130.3 | 5.21 | — |
| 32K | `k8v4` | 0.96 GiB | 130.5 | 5.29 | +1.5% |
| 32K | `k4v4` | 0.71 GiB | 130.5 | **`5.35`** | +2.7% |
| 64K | `f16` | 4.15 GiB | 102.9 | 4.55 | -7.0% |
| 64K | `q8_0` | 2.27 GiB | 99.9 | 4.89 | — |
| 64K | `k8v4` | 1.77 GiB | 100.3 | 5.04 | +3.1% |
| 64K | `k4v4` | 1.27 GiB | 100.2 | **`5.17`** | +5.7% |
| 128K | `f16` | 8.15 GiB | 70.3 | 3.85 | -10.7% |
| 128K | `q8_0` | 4.40 GiB | 66.2 | 4.31 | — |
| 128K | `k8v4` | 3.40 GiB | 66.2 | 4.61 | +7.0% |
| 128K | `k4v4` | 2.40 GiB | 66.6 | **`4.81`** | +11.6% |
| 256K | `f16` | 16.15 GiB | 42.8 | 2.93 | -14.8% |
| 256K | `q8_0` | 8.65 GiB | 40.8 | 3.44 | — |
| 256K | `k8v4` | 6.65 GiB | 40.9 | 3.93 | +14.2% |
| 256K | `k4v4` | 4.65 GiB | 41.0 | **`4.17`** | +21.2% |

---

## Inkling-2-Mini

> **Files:** `Inkling-2-Mini-UD-Q4_K_M.gguf` + `Inkling-2-Mini-DFlash2-Q8_0.gguf` + `Inkling-2-Mini-UD-mmproj.gguf` · **Architecture:** MoE 8/128, 3× looped blocks, 40 SWA-1024 + 8 full attention · **Active per token:** `4.06 GB` weights · **KV / 1K:** `33.55 MB` (`f16`) / `17.83 MB` (`q8_0`) / `13.63 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 234.6 | 303.9 | **`429.3`** | +41.3% | 18.68 | 19.20 | **`21.14`** | +10.1% | 29.50 (71.7%) |
| 8K | 198.2 | 279.0 | **`402.2`** | +44.2% | 17.12 | 17.71 | **`19.78`** | +11.7% | 27.95 (70.8%) |
| 32K* | 141.7 | 234.3 | **`339.8`** | +45.0% | 15.10 | 16.21 | **`18.07`** | +11.5% | 25.42 (71.1%) |
| 64K* | 105.0 | 193.2 | **`281.3`** | +45.6% | 12.17 | 14.50 | **`16.28`** | +12.3% | 22.68 (71.8%) |
| 128K* | 69.7 | 142.2 | **`211.9`** | +49.0% | 8.05 | 11.73 | **`13.59`** | +15.9% | 18.65 (72.9%) |
| 256K* | 41.9 | 95.5 | **`137.8`** | +44.2% | 4.51 | 8.40 | **`10.14`** | +20.7% | 13.77 (73.6%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.62 GiB` at `32K`, `1.15 GiB` at `64K`, `2.21 GiB` at `128K`, `4.34 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 89 | 18.47 | 18.77 | **`20.47`** | +9.1% | — |
| plain | 11,802 | 15.25 | 17.33 | **`18.38`** | +6.1% | — |
| DFlash2 (n=2) | 89 | 19.05 | 18.65 | **`20.05`** | +5.2% | 52.8% / 56.2% / 53.0% |
| DFlash2 (n=2) | 11,802 | 19.08 | 19.25 | **`20.61`** | +7.1% | 73.8% / 65.2% / 64.1% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (170 tok) | 1,681.9 ms | 1,639.4 ms | **`1,166.0 ms`** | +40.6% |
| `896×896` (555 tok) | 3,574.6 ms | 3,187.4 ms | **`2,395.2 ms`** | +33.1% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 1.16 GiB | 344.3 | 16.83 | -6.9% |
| 32K | `q8_0` | 0.62 GiB | 340.1 | 18.07 | — |
| 32K | `k8v4` | 0.47 GiB | 340.8 | 18.71 | +3.5% |
| 32K | `k4v4` | 0.33 GiB | 339.1 | **`19.22`** | +6.4% |
| 64K | `f16` | 2.16 GiB | 290.5 | 14.29 | -12.3% |
| 64K | `q8_0` | 1.15 GiB | 283.2 | 16.29 | — |
| 64K | `k8v4` | 0.88 GiB | 285.9 | 17.15 | +5.3% |
| 64K | `k4v4` | 0.61 GiB | 286.7 | **`18.03`** | +10.7% |
| 128K | `f16` | 4.16 GiB | 217.1 | 10.98 | -19.2% |
| 128K | `q8_0` | 2.21 GiB | 210.3 | 13.59 | — |
| 128K | `k8v4` | 1.69 GiB | 212.1 | 14.74 | +8.5% |
| 128K | `k4v4` | 1.17 GiB | 213.2 | **`16.08`** | +18.3% |
| 256K | `f16` | 8.16 GiB | 147.9 | 7.43 | -26.8% |
| 256K | `q8_0` | 4.34 GiB | 143.9 | 10.15 | — |
| 256K | `k8v4` | 3.32 GiB | 140.7 | 11.48 | +13.1% |
| 256K | `k4v4` | 2.30 GiB | 145.6 | **`13.12`** | +29.3% |

---

## Gemma-4-31B

> **Files:** `gemma-4-31B-it-Q4_K_M.gguf` + `mtp-gemma-4-31B-it.gguf` · **Architecture:** Dense, 50 SWA-1024 + 10 global (`head_dim=512`), tied LM head · **Active per token:** `18.31 GB` weights · **KV / 1K:** `83.89 MB` (`f16`) / `44.56 MB` (`q8_0`) / `34.08 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 95.4 | 106.8 | **`154.6`** | +44.7% | 4.79 | 5.06 | **`5.16`** | +2.0% | 6.54 (78.9%) |
| 8K | 69.3 | 90.5 | **`132.3`** | +46.1% | 4.34 | 4.78 | **`4.92`** | +2.9% | 6.28 (78.3%) |
| 32K* | 47.1 | 59.7 | **`96.5`** | +61.7% | 4.20 | 4.45 | **`4.64`** | +4.3% | 5.95 (78.0%) |
| 64K* | 32.1 | 41.6 | **`70.7`** | +70.1% | 3.83 | 4.09 | **`4.29`** | +4.9% | 5.55 (77.3%) |
| 128K* | 19.6 | TDR† | **`46.1`** | +135.4% | 3.26 | TDR† | **`3.71`** | +13.8% | 4.91 (75.6%) |
| 256K* | 11.0 | TDR† | **`12.8`** | +16.8% | 2.51 | TDR† | **`2.92`** | +16.3% | 3.98 (73.4%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `1.74 GiB` at `32K`, `3.07 GiB` at `64K`, `5.73 GiB` at `128K`, `11.04 GiB` at `256K`). †Vulkan/RADV hit a GPU TDR (`device lost`) at `128K`; `vs Best` compares SPASM against ROCm. †Vulkan/RADV hit a GPU TDR (`device lost`) at `256K`; `vs Best` compares SPASM against ROCm.*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 90 | 4.76 | 5.01 | **`5.14`** | +2.6% | — |
| plain | 11,214 | 4.10 | 4.63 | **`4.78`** | +3.2% | — |
| MTP (n=6) | 90 | 15.05 | 12.81 | **`17.66`** | +17.3% | 61.2% / 58.4% / 59.8% |
| MTP (n=6) | 11,214 | 14.67 | 13.86 | **`19.90`** | +35.7% | 77.4% / 78.9% / 79.9% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` |  |  |  |  |
| `896×896` |  |  |  |  |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 3.28 GiB | 95.3 | 4.36 | -5.8% |
| 32K | `q8_0` | 1.74 GiB | 96.5 | 4.63 | — |
| 32K | `k8v4` | 1.33 GiB | 96.7 | 4.76 | +2.8% |
| 32K | `k4v4` | 0.92 GiB | 96.8 | **`4.79`** | +3.5% |
| 64K | `f16` | 5.78 GiB | 71.7 | 3.92 | -8.6% |
| 64K | `q8_0` | 3.07 GiB | 70.8 | 4.29 | — |
| 64K | `k8v4` | 2.35 GiB | 71.0 | 4.46 | +4.0% |
| 64K | `k4v4` | 1.63 GiB | 71.1 | **`4.48`** | +4.4% |
| 128K | `f16` | 10.78 GiB | 46.9 | 3.23 | -12.9% |
| 128K | `q8_0` | 5.73 GiB | 46.1 | 3.71 | — |
| 128K | `k8v4` | 4.38 GiB | 46.3 | **`3.92`** | +5.7% |
| 128K | `k4v4` | 3.03 GiB | 46.3 | 3.86 | +4.0% |
| 256K | `f16` | 20.78 GiB | 27.4 | 2.39 | -18.4% |
| 256K | `q8_0` | 11.04 GiB | 12.9 | **`2.93`** | — |
| 256K | `k8v4` |  | Timeout† | Timeout† |  |
| 256K | `k4v4` |  | Timeout† | Timeout† |  |

*†Hit 120 s per-dispatch timeout when dequantized F16 K+V exceeded RDNA 3.5's `1,280 MiB` scratch cap and fell back to scalar `Q4_0` prefill.*

---

## Qwen4-35B-A3B

> **Files:** `Qwen4-35B-A3B-UD-Q4_K_M` (2 shards, lazy-loaded 20B PLE + built-in `blk.40` MTP head) + `mmproj-Qwen4-35B-A3B-UD-F16.gguf` · **Architecture:** MoE 8/256, 30 GDN + 10 full w/ QSA top-2048 · **Active per token:** `3.19 GB` weights + `126 MB` GDN state R+W (`3.32 GB` base) · **KV / 1K:** `0.66 MB` (`f16`) / `0.35 MB` (`q8_0`) / `0.27 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 487.2 | 564.2 | **`722.3`** | +28.0% | 22.21 | 24.89 | **`25.07`** | +0.7% | 36.18 (69.3%) |
| 8K | 384.1 | 472.5 | **`653.8`** | +38.4% | 20.63 | **`24.01`** | 23.87 | -0.6% | 35.92 (66.5%) |
| 32K* | 361.2 | 438.2 | **`630.8`** | +43.9% | 16.16 | 23.31 | **`24.82`** | +6.5% | 35.83 (69.3%) |
| 64K* | 337.3 | 396.7 | **`594.9`** | +49.9% | 11.85 | 22.17 | **`24.32`** | +9.7% | 35.71 (68.1%) |
| 128K* | 298.6 | 360.9 | **`529.2`** | +46.6% | 6.97 | 21.09 | **`23.89`** | +13.3% | 35.47 (67.4%) |
| 256K* | 245.4 | **`304.3`** | 233.7 | -23.2% | 3.51 | **`18.88`** | 13.14 | -30.4% | 35.01 (37.5%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.48 GiB` at `32K`, `0.89 GiB` at `64K`, `1.73 GiB` at `128K`, `3.39 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 89 | 21.98 | 24.69 | **`24.97`** | +1.1% | — |
| plain | 11,222 | 20.06 | 24.04 | **`24.78`** | +3.1% | — |
| MTP (n=2) | 89 | 28.09 | 31.11 | **`31.57`** | +1.5% | 59.2% / 66.5% / 63.1% |
| MTP (n=2) | 11,222 | 29.11 | **`31.64`** | 31.60 | -0.1% | 75.0% / 71.4% / 67.3% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (227 tok) | **`1,123.9 ms`** | 1,158.2 ms | 3,495.1 ms | -67.8% |
| `896×896` (815 tok) | 3,095.6 ms | **`2,784.1 ms`** | 18,335.7 ms | -84.8% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.84 GiB | 572.8 | 24.55 | -1.2% |
| 32K | `q8_0` | 0.48 GiB | 632.4 | **`24.84`** | — |
| 32K | `k8v4` | 0.40 GiB | 641.4 | 24.78 | -0.2% |
| 32K | `k4v4` | 0.28 GiB | 650.4 | 24.47 | -1.5% |
| 64K | `f16` | 1.63 GiB | 542.5 | 24.01 | -2.6% |
| 64K | `q8_0` | 0.89 GiB | 598.8 | **`24.65`** | — |
| 64K | `k8v4` | 0.74 GiB | 611.6 | 24.58 | -0.3% |
| 64K | `k4v4` | 0.50 GiB | 619.3 | 23.65 | -4.1% |
| 128K | `f16` | 3.19 GiB | 487.4 | 23.39 | -2.5% |
| 128K | `q8_0` | 1.73 GiB | 524.0 | 24.00 | — |
| 128K | `k8v4` | 1.42 GiB | 543.6 | **`24.07`** | +0.3% |
| 128K | `k4v4` | 0.95 GiB | 549.0 | 22.07 | -8.0% |
| 256K | `f16` | 6.32 GiB | 224.8 | 12.58 | -5.9% |
| 256K | `q8_0` | 3.39 GiB | 236.5 | **`13.37`** | — |
| 256K | `k8v4` | 2.77 GiB | 236.2 | 13.26 | -0.8% |
| 256K | `k4v4` | 1.83 GiB | 239.2 | 12.02 | -10.1% |

---

## Muse-Glimmer-1.5-30B

> **Files:** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`DFlash2` `b=16`) + `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (50-layer `Q4_1`/`Q8_0` ViT) · **Architecture:** Dense, 39 SWA-2048 + 13 full attention · **Active per token:** `14.92 GB` weights · **KV / 1K:** `13.63 MB` (`f16`) / `7.24 MB` (`q8_0`) / `5.54 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 118.6 | 130.9 | **`190.1`** | +45.3% | 5.93 | 6.26 | **`6.41`** | +2.4% | 8.04 (79.7%) |
| 8K | 106.9 | 123.1 | **`178.2`** | +44.7% | 5.70 | 6.17 | **`6.33`** | +2.6% | 7.99 (79.2%) |
| 32K* | 101.1 | 109.3 | **`157.4`** | +44.0% | 5.68 | 6.09 | **`6.11`** | +0.3% | 7.90 (77.3%) |
| 64K* | 87.2 | 95.8 | **`135.3`** | +41.2% | 5.49 | 5.99 | **`6.13`** | +2.3% | 7.78 (78.8%) |
| 128K* | 68.0 | 78.0 | **`106.0`** | +36.0% | 5.13 | 5.78 | **`5.92`** | +2.4% | 7.55 (78.4%) |
| 256K* | 47.9 | 56.5 | **`74.0`** | +30.9% | 4.51 | 5.44 | **`5.54`** | +1.8% | 7.14 (77.6%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.26 GiB` at `32K`, `0.47 GiB` at `64K`, `0.91 GiB` at `128K`, `1.77 GiB` at `256K`).*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 217 | 5.91 | 6.22 | **`6.37`** | +2.4% | — |
| plain | 10,983 | 5.66 | 6.14 | **`6.27`** | +2.1% | — |
| DFlash2 (n=15) | 217 | 14.55 | 9.41 | **`18.39`** | +26.4% | 20.9% / 17.8% / 21.2% |
| DFlash2 (n=15) | 10,983 | 12.35 | 11.57 | **`15.39`** | +24.6% | 20.3% / 26.1% / 19.0% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (417 tok) | 5,234.3 ms | 4,838.4 ms | **`3,763.8 ms`** | +28.6% |
| `896×896` (1,185 tok) | 17,780.9 ms | 13,128.5 ms | **`10,177.2 ms`** | +29.0% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.48 GiB | 157.3 | 6.18 | -1.0% |
| 32K | `q8_0` | 0.26 GiB | 156.8 | 6.24 | — |
| 32K | `k8v4` | 0.20 GiB | 157.0 | 6.26 | +0.3% |
| 32K | `k4v4` | 0.14 GiB | 156.9 | **`6.29`** | +0.8% |
| 64K | `f16` | 0.89 GiB | 135.0 | 6.02 | -1.6% |
| 64K | `q8_0` | 0.47 GiB | 135.2 | 6.12 | — |
| 64K | `k8v4` | 0.36 GiB | 135.5 | 6.17 | +0.8% |
| 64K | `k4v4` | 0.25 GiB | 135.5 | **`6.21`** | +1.5% |
| 128K | `f16` | 1.70 GiB | 105.4 | 5.70 | -3.7% |
| 128K | `q8_0` | 0.91 GiB | 105.9 | 5.92 | — |
| 128K | `k8v4` | 0.69 GiB | 106.1 | 5.99 | +1.2% |
| 128K | `k4v4` | 0.48 GiB | 106.0 | **`6.06`** | +2.4% |
| 256K | `f16` | 3.33 GiB | 73.2 | 5.16 | -6.7% |
| 256K | `q8_0` | 1.77 GiB | 73.7 | 5.53 | — |
| 256K | `k8v4` | 1.35 GiB | 74.2 | 5.65 | +2.2% |
| 256K | `k4v4` | 0.94 GiB | 74.1 | **`5.80`** | +4.9% |

---

## NemoChonk-Nano-95B-A7B-Preview

> **Files:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` (`31.70 GiB`, 95.19B / ~7B active) + `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.29 GiB`) + `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`1.70 GiB`, 30-layer Pixtral ViT) · **Architecture:** MoE 10/512 (`IQ2_S`), 32 Gated Delta Product + 8 MQA-16 w/ `LIGHTNING_INDEXER` (top-2048) + 3-stream HyperConnections · **Active per token:** `3.10 GB` weights + `50 MB` GDP state R+W (`3.15 GB` base) · **KV / 1K:** `5.57 MB` (`q8_0`) / `4.52 MB` (`k8v4`)

### Context Depth Sweep (`q8_0` KV, `pp2048` / `tg128`)

| Depth | ROCm pp | Vulkan pp | SPASM pp | vs Best | ROCm tg | Vulkan tg | SPASM tg | vs Best | Theo tg (% Theo) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 270.6 | 282.2 | **`344.5`** | +22.1% | 20.64 | 23.88 | **`24.45`** | +2.4% | 38.13 (64.1%) |
| 8K | 235.0 | 260.0 | **`333.2`** | +28.2% | 19.64 | 23.27 | **`23.91`** | +2.8% | 37.55 (63.7%) |
| 32K* | 190.6 | 241.4 | **`334.0`** | +38.3% | 18.38 | 22.56 | **`23.44`** | +3.9% | 36.01 (65.1%) |
| 64K* | 144.4 | 205.8 | **`315.8`** | +53.4% | 16.79 | 21.06 | **`23.11`** | +9.7% | 34.14 (67.7%) |
| 128K* | 97.3 | 170.6 | **`290.1`** | +70.1% | 14.37 | 19.11 | **`22.18`** | +16.1% | 30.93 (71.7%) |
| 256K* | 59.8 | 132.9 | **`250.3`** | +88.3% | 11.19 | 16.22 | **`20.56`** | +26.8% | 26.04 (79.0%) |
| 1M* | 16.8 | 57.8 | **`116.1`** | +101.0% | 4.68 | 8.98 | **`14.25`** | +58.7% | 13.35 (106.7%) |

*\*Measured with `bench_deep_ctx.cpp` (`q8_0` KV state: `0.22 GiB` at `32K`, `0.39 GiB` at `64K`, `0.72 GiB` at `128K`, `1.39 GiB` at `256K`, `5.39 GiB` at `1M`). `1M*` uses `pp512` / `tg32` at `-ub 128`.*

### Plain vs. Speculative Decoding (`llama-server`, `q8_0` KV)

| Mode | Prompt | ROCm tg | Vulkan tg | SPASM tg | vs Best | Accept (R / V / S) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 81 | 20.54 | 23.38 | **`23.51`** | +0.6% | — |
| plain | 10,939 | 19.35 | 22.61 | **`23.20`** | +2.6% | — |
| MTP (n=1) | 81 | 21.57 | **`23.63`** | 23.43 | -0.8% | 62.4% / 59.4% / 61.8% |
| MTP (n=1) | 10,939 | 21.93 | 24.35 | **`25.04`** | +2.8% | 77.1% / 74.7% / 77.6% |

### Multimodal Vision (`llama-server`, `mmproj`, `q8_0` KV, latency↓)

| Image Size (Total Tokens) | ROCm | Vulkan | SPASM | vs Best |
| --- | ---: | ---: | ---: | ---: |
| `448×448` (294 tok) | 2,450.3 ms | 2,329.7 ms | **`1,987.1 ms`** | +17.2% |
| `896×896` (1,078 tok) | 8,244.3 ms | 7,231.7 ms | **`6,199.8 ms`** | +16.6% |

### KV Cache Quantization (SPASM, `bench_deep_ctx`)

| Depth | KV | State | `pp2048` | `tg128` | vs `q8_0` tg |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32K | `f16` | 0.37 GiB | 334.9 | 23.46 | -0.6% |
| 32K | `q8_0` | 0.22 GiB | 333.6 | 23.59 | — |
| 32K | `k8v4` | 0.19 GiB | 334.8 | 23.55 | -0.2% |
| 32K | `k4v4` | 0.14 GiB | 335.5 | **`23.69`** | +0.4% |
| 64K | `f16` | 0.68 GiB | 318.7 | 22.94 | -0.7% |
| 64K | `q8_0` | 0.39 GiB | 316.4 | 23.10 | — |
| 64K | `k8v4` | 0.32 GiB | 310.3 | 23.26 | +0.7% |
| 64K | `k4v4` | 0.23 GiB | 311.2 | **`23.35`** | +1.1% |
| 128K | `f16` | 1.31 GiB | 288.8 | 21.37 | -3.3% |
| 128K | `q8_0` | 0.72 GiB | 282.2 | 22.09 | — |
| 128K | `k8v4` | 0.59 GiB | 291.2 | 22.06 | -0.1% |
| 128K | `k4v4` | 0.41 GiB | 293.4 | **`22.63`** | +2.4% |
| 256K | `f16` | 2.56 GiB | 244.7 | 19.42 | -5.3% |
| 256K | `q8_0` | 1.39 GiB | 249.4 | 20.50 | — |
| 256K | `k8v4` | 1.14 GiB | 250.7 | 20.70 | +1.0% |
| 256K | `k4v4` | 0.76 GiB | 244.1 | **`21.10`** | +2.9% |
| **1M** | `f16` | 10.08 GiB | 114.2 | 12.17 | -13.7% |
| **1M** | `q8_0` | 5.39 GiB | 113.6 | 14.10 | — |
| **1M** | `k8v4` | 4.39 GiB | 117.0 | 14.21 | +0.8% |
| **1M** | `k4v4` | 2.89 GiB | 113.6 | **`15.20`** | +7.8% |

*`1M` rows use `pp512` / `tg32` at `-ub 128`.*

---

## Theoretical Decode Roofline

Single-token autoregressive decode (`tg128`) is memory-bandwidth bound: each generated token must stream all active model weights, recurrent state updates, and active KV cache entries from memory.

- **Hardware DRAM pin peak (`BW_peak`):** **`120.0 GB/s`** (decimal `10^9 B/s`, 128-bit LPDDR5X-7500 unified bus: `7500 MT/s × 16 B`).
- **Formula** (computed from exact GGUF tensor headers via [`tools/calc_roofline.py`](tools/calc_roofline.py) `--bw 120.0`):
  $$\text{Theo tg}(d) = \frac{\text{BW}_{\text{peak}}}{B_{\text{weights,active}} + B_{\text{state,rw}} + B_{\text{KV,active}}(d + n_{\text{tg}}/2)}$$
  Excludes 1-row embedding lookups (`token_embd.weight` when a separate `output.weight` exists, `per_layer_token_embd.weight`) and unexecuted MTP blocks; includes tied `token_embd.weight` (`Gemma-4-31B`); scales MoE `*_exps` by $K/E$ and looped blocks by `loop.count`; counts recurrent GDN/GDP state as read + write ($2\times$ F32); and models full, SWA-capped, and sparse `top_k = 2048` KV + indexer geometry.

## Numerical Fidelity (Perplexity & KL Divergence vs. CPU `f16`)

Measured with [`tools/check_kld.py`](tools/check_kld.py) using `llama-perplexity` (`--save-all-logits` / `--kl-divergence`) against a cached **CPU `f16`-KV baseline** (`-dev none -ngl 0 -fa on -ctk f16 -ctv f16`) on `wikitext-2-raw/wiki.test.raw`, in both **prefill** (`-b 512 -ub 512`, `2` chunks except `1` chunk on `Gemma-4-31B`) and **single-token decode** (`-b 1 -ub 1`, `1` chunk). Lower KLD is closer to CPU.

### Cross-Backend Fidelity (`ROCm` vs. `Vulkan` vs. `SPASM`, `q8_0` KV)

| Model | Mode | CPU PPL | ROCm KLD | Vulkan KLD | SPASM KLD | PPL (R / V / S) | Same Top-1 (R / V / S) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | prefill | 6.131 | 0.00197 | 0.00191 | **`0.00177`** | 6.130 / 6.138 / 6.138 | 98.2% / 97.6% / 98.4% |
| Qwen3.8-27B | decode | 4.330 | 0.00157 | **`0.00139`** | 0.00155 | 4.324 / 4.328 / 4.323 | 98.8% / 99.2% / 98.4% |
| Inkling-2-Mini | prefill | 6.466 | **`0.00172`** | 0.00181 | 0.00198 | 6.476 / 6.454 / 6.483 | 98.2% / 98.0% / 98.4% |
| Inkling-2-Mini | decode | 5.274 | **`0.00132`** | 0.00186 | 0.00168 | 5.245 / 5.245 / 5.245 | 98.4% / 98.8% / 99.2% |
| Gemma-4-31B‡ | prefill | 14.466 | 0.01039 | 0.00935 | **`0.00912`** | 16.772 / 16.671 / 16.667 | 96.5% / 98.4% / 98.0% |
| Gemma-4-31B‡ | decode | 14.466 | 0.00826 | 0.00909 | **`0.00813`** | 16.530 / 16.378 / 16.621 | 97.6% / 98.0% / 98.0% |
| Qwen4-35B-A3B | prefill | 4.749 | 0.02251 | **`0.02136`** | 0.02581 | 4.741 / 4.767 / 4.771 | 94.5% / 94.3% / 93.7% |
| Qwen4-35B-A3B | decode | 3.711 | 0.02178 | 0.02493 | **`0.02136`** | 3.713 / 3.720 / 3.636 | 95.7% / 95.3% / 96.5% |
| Muse-Glimmer-1.5-30B | prefill | 5.632 | 0.00180 | 0.00169 | **`0.00154`** | 5.628 / 5.628 / 5.616 | 97.6% / 98.0% / 97.8% |
| Muse-Glimmer-1.5-30B | decode | 4.801 | 0.00144 | **`0.00139`** | 0.00147 | 4.787 / 4.774 / 4.766 | 98.8% / 98.4% / 97.6% |
| NemoChonk-Nano-95B | prefill | 5.865 | 0.00281 | 0.00260 | **`0.00237`** | 5.932 / 5.896 / 5.906 | 98.6% / 99.0% / 98.4% |
| NemoChonk-Nano-95B | decode | 4.546 | 0.00229 | **`0.00214`** | 0.00247 | 4.554 / 4.575 / 4.571 | 98.8% / 98.8% / 98.4% |

‡ `Gemma-4-31B-it` is evaluated on `1` chunk (`c=512`, `255` scored tokens) wrapped in Gemma 4's turn header. Because `llama-perplexity`'s `--save-all-logits` clamps reference log-probs at `NLL <= 16.0`, the stored `CPU PPL` reads `14.466` while ROCm, Vulkan, and SPASM all agree closely around `16.2–16.8`.

### SPASM KV Quantization Fidelity (`c=512`, vs. CPU `f16` Baseline)

| Model | Mode | `f16` KLD (Top-1) | `q8_0` KLD (Top-1) | `k8v4` KLD (Top-1) | `k4v4` KLD (Top-1) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | prefill | 0.00177 (98.2%) | 0.00177 (98.4%) | **0.00254 (97.5%)** | 0.00368 (97.6%) |
| Qwen3.8-27B | decode | 0.00161 (98.8%) | 0.00155 (98.4%) | **0.00242 (98.0%)** | 0.00338 (98.0%) |
| Inkling-2-Mini | prefill | 0.00195 (97.8%) | 0.00198 (98.4%) | **0.00498 (96.5%)** | 0.00639 (95.7%) |
| Inkling-2-Mini | decode | 0.00153 (98.4%) | 0.00168 (99.2%) | **0.00503 (96.1%)** | 0.00762 (95.3%) |
| Gemma-4-31B‡ | prefill | 0.00991 (97.6%) | 0.00912 (98.0%) | **0.03112 (95.7%)** | 0.05342 (95.3%) |
| Gemma-4-31B‡ | decode | 0.01023 (97.6%) | 0.00813 (98.0%) | **0.03902 (95.3%)** | 0.06182 (93.3%) |
| Qwen4-35B-A3B | prefill | 0.02388 (93.9%) | 0.02581 (93.7%) | **0.03290 (94.1%)** | 0.03873 (92.5%) |
| Qwen4-35B-A3B | decode | 0.01904 (96.9%) | 0.02136 (96.5%) | **0.02380 (96.9%)** | 0.02702 (96.1%) |
| Muse-Glimmer-1.5-30B | prefill | 0.00153 (98.0%) | 0.00154 (97.8%) | **0.00365 (97.5%)** | 0.00979 (94.5%) |
| Muse-Glimmer-1.5-30B | decode | 0.00153 (98.4%) | 0.00147 (97.6%) | **0.00343 (97.3%)** | 0.01044 (97.6%) |
| NemoChonk-Nano-95B | prefill | 0.00235 (98.4%) | 0.00237 (98.4%) | **0.00303 (98.0%)** | 0.00429 (98.0%) |
| NemoChonk-Nano-95B | decode | 0.00230 (98.0%) | 0.00247 (98.4%) | **0.00292 (99.2%)** | 0.00346 (98.0%) |
