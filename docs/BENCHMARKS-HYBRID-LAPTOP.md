# Benchmarks — Hybrid Laptop (`NVIDIA GTX 1660 Ti` + `AMD Vega 7`, `sm75` + `gfx90c`)

Head-to-head benchmarks comparing `llama.cpp`'s **Vulkan** (`Vulkan1/Vulkan0`: NVIDIA Vulkan + Mesa RADV) and **SPASM** (`SPASM1/SPASM0`: clean-room `/dev/nvidia*` + native `/dev/kfd`) backends on a cross-vendor hybrid laptop combining a **6 GiB NVIDIA GeForce GTX 1660 Ti** (`sm75`) with an **AMD Radeon Vega 7** iGPU (`gfx90c`, `56.5 GiB` KFD GTT unified memory). See [BENCHMARKS-RDNA4.md](BENCHMARKS-RDNA4.md) and [BENCHMARKS-RDNA35.md](BENCHMARKS-RDNA35.md) for RDNA 4 and RDNA 3.5 results, and [APU Memory Configuration](APU-MEMORY.md) for Linux/KFD GTT setup.

Both SPASM targets run **100% portable `.spcl` kernels**—no hand-written assembly, no CUDA/PTX/NVRTC, no ROCm/HIP, and no Vulkan runtime. Because the 6 GiB discrete GPU cannot hold multi-tens-of-GB MoE models on its own, placing the dense layers, KV cache, and as many routed MoE layers as fit on the GTX 1660 Ti (`288 GB/s` GDDR6) while offloading the remaining cold routed experts to the Vega 7 iGPU (`~51 GB/s` DDR4-3200 via GTT) yields **12.6–14.6× faster prefill** and **1.97–1.99× faster decode** than offloading those same experts to the CPU (`SPASM1 + CPU`), winning **12 / 12 (100%)** head-to-head cells against `Vulkan1/Vulkan0`.

## At a Glance (`q8_0` KV, `d=0`)

Throughput in tokens/sec (`t/s`, higher is better) with `-fa 1 -ctk q8_0 -ctv q8_0 -ub 1024`; `vs Vulkan` compares `SPASM1/SPASM0` against `Vulkan1/Vulkan0`.

| Model | Architecture (Size) | dGPU / iGPU Split | `pp512` (vs Vulkan) | `pp2048` (vs Vulkan) | `tg128` (vs Vulkan) | vs `SPASM1 + CPU` (`pp512` / `tg`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | MoE 8/256, 30 GDN + 10 QSA (`32.76 GiB`) | `blk.0..3` dGPU, `blk.4..39` iGPU | **`199.16`** (+22.7%) | **`219.34`** (+6.0%) | **`17.03`** (+11.7%) | **12.6×** / **1.97×** |
| [Inkling-2-Mini](#inkling-2-mini) | MoE 8/128, 3× loop, `NVFP4`/`Q5_K` (`15.46 GiB`) | `blk.6..9` (12/48 eff.) dGPU, rest iGPU | **`88.09`** (+36.4%) | **`92.59`** (+16.2%) | **`6.98`** (+1.5%) | **14.6×** / **1.99×** |

## Test Environment & Methodology

| Component | Specification |
| --- | --- |
| Discrete GPU (`SPASM1` / `Vulkan1`) | NVIDIA GeForce GTX 1660 Ti Mobile (`sm75`, Turing, 6 GiB GDDR6, `288 GB/s` peak) |
| Integrated GPU (`SPASM0` / `Vulkan0`) | AMD Radeon Graphics — Vega 7 (`gfx90c`, GCN 5 / Renoir, 7 CUs, `56.5 GiB` KFD GTT) |
| CPU / RAM | AMD Ryzen 7 4800H (8 cores / 16 threads), 62 GiB DDR4-3200 (`51.2 GB/s` dual-channel peak) |
| OS / Kernel | Fedora Linux 45 (Workstation Edition), Linux `7.3.11-300.fc45.x86_64` |
| `llama.cpp` | `fb37e36ad` (`b13807`) — Vulkan and SPASM host binaries built from the same commit |
| `spasm` | `4215df6` (clean-room Turing `/dev/nvidia*` + native GFX9 `/dev/kfd` PM4 + portable `.spcl` compiler) |
| Vulkan Drivers | NVIDIA `620.85.02` (`Vulkan1`) + Mesa `26.3.3` RADV RENOIR (`Vulkan0`) |

- **Why vs. Vulkan (no CUDA + ROCm):** `llama.cpp` can pair an NVIDIA dGPU and an AMD iGPU inside one hybrid graph under both **Vulkan** (`Vulkan1/Vulkan0`) and **SPASM** (`SPASM1/SPASM0`). Both backends use the exact same `-ts 1/0` and `-ot` expert placement rules so comparisons are strictly apples-to-apples.
- **Flags:** `-fa 1 -ctk q8_0 -ctv q8_0 -ub 1024`, default `-ngl -1`, `-r 3` at `d=0`, and `-r 2` at `d=8192` (`-r 1` where noted).
- **Formatting:** Fastest hybrid GPU backend in each row is **`bolded`**. `SPASM1 + CPU` reference rows keep the exact same dGPU layers on the GTX 1660 Ti and place the offloaded routed experts on `CPU` instead of `SPASM0` (Vega 7).

---

## Qwen4-35B-A3B

> **File:** `Qwen4-35B-A3B-UD-Q4_K_M` (`32.76 GiB`, `56.38 B` params) · **Architecture:** MoE 8/256, 40 layers (30 GDN + 10 QSA) · **Placement:** `-ts 1/0` keeps all non-routed weights (`attn_*`, `ssm_*`, `ffn_*_shexp`, `token_embd`, `output`), KV cache, and `blk.0..3` routed experts on the GTX 1660 Ti; `blk.4..39` routed experts run on Vega 7 (`SPASM0` / `Vulkan0`), and `per_layer_token_embd.weight` stays on CPU. Keeping 5 expert layers (`blk.0..4`) on the dGPU OOMs both SPASM and Vulkan at `pp2048` / `ub 1024`.

### Hybrid GPU vs. Vulkan (`q8_0` KV, `-ub 1024`)

| Depth | Test | `Vulkan1/Vulkan0` (`t/s`) | `SPASM1/SPASM0` (`t/s`) | vs Vulkan | `SPASM1 + CPU` (`t/s`) | Hybrid vs CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `pp512` | `162.35 ± 7.81` | **`199.16 ± 0.76`** | +22.7% | `15.84 ± 0.47` | 12.6× |
| 0 | `pp2048` | `207.00 ± 1.19` | **`219.34 ± 0.63`** | +6.0% | — | — |
| 0 | `tg128` | `15.24 ± 0.08` | **`17.03 ± 0.02`** | +11.7% | `8.64 ± 0.60`* | 1.97× |
| 8K | `pp512` | `159.93 ± 1.26` | **`187.46 ± 3.47`** | +17.2% | — | — |
| 8K | `pp2048` | `193.26 ± 0.92` | **`201.06 ± 0.13`** | +4.0% | — | — |
| 8K | `tg128` | `15.26 ± 0.22` | **`16.48 ± 0.01`** | +8.0% | — | — |

*\*`SPASM1 + CPU` decode measured as `tg64` (`-r 2`).*

### Reproducible Command

```sh
# SPASM hybrid (replace SPASM1/SPASM0 and =SPASM0 with Vulkan1/Vulkan0 and =Vulkan0 for Vulkan)
llama-bench -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -dev SPASM1/SPASM0 -ts 1/0 \
  -ot 'per_layer_token_embd\.weight=CPU;blk\.([4-9]|[1-3][0-9]|40)\.ffn_.*_exps\.weight=SPASM0' \
  -fa 1 -ctk q8_0 -ctv q8_0 -ub 1024 -p 512,2048 -n 128 -d 0,8192 -r 3
```

---

## Inkling-2-Mini

> **File:** `Inkling-2-Mini-UD-Q4_K_M.gguf` (`15.46 GiB`, `26.07 B` params) · **Architecture:** MoE 8/128, 24 physical / 48 effective layers (`blk.6..17` looped 3×), `blk.0..19` `NVFP4`, `blk.20..23` `Q5_K`, indexed relative position bias (`has_bias`) on every attention layer · **Placement:** Because `blk.6..17` execute 3× per token, placing **4 looped layers (`blk.6..9`)** on the GTX 1660 Ti puts **12 / 48 effective MoE layers (25%)** on GDDR6 while fitting comfortably inside 6 GiB with `-ub 1024` and `d=8192` (5 looped layers OOMs `Vulkan1`). The remaining routed experts (`blk.0..5`, `blk.10..23`) run on Vega 7.

### Hybrid GPU vs. Vulkan (`q8_0` KV, `-ub 1024`)

| Depth | Test | `Vulkan1/Vulkan0` (`t/s`) | `SPASM1/SPASM0` (`t/s`) | vs Vulkan | `SPASM1 + CPU` (`t/s`) | Hybrid vs CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | `pp512` | `64.57 ± 2.78` | **`88.09 ± 0.42`** | +36.4% | `6.02 ± 0.02` | 14.6× |
| 0 | `pp2048` | `79.68 ± 1.99` | **`92.59 ± 0.20`** | +16.2% | — | — |
| 0 | `tg128` | `6.88 ± 0.08` | **`6.98 ± 0.02`** | +1.5% | `3.51 ± 0.05`* | 1.99× |
| 8K | `pp512` | `66.52 ± 0.83` | **`87.34 ± 0.22`** | +31.3% | — | — |
| 8K | `pp2048` | `79.94 ± 0.56` | **`90.21 ± 0.70`** | +12.8% | — | — |
| 8K | `tg128` | `timeout (>480 s)`† | **`6.85 ± 0.04`** | — | — | — |

*\*`SPASM1 + CPU` decode measured as `tg32` (`-r 2`).*  
*†`Vulkan1/Vulkan0` `tg128 @ d8192` repeatedly timed out even at `-r 1` with a 480 s timeout; `SPASM1/SPASM0` completed `-r 2` cleanly at `6.85 ± 0.04 t/s`.*

### Reproducible Command

```sh
# SPASM hybrid (replace SPASM1/SPASM0 and =SPASM0 with Vulkan1/Vulkan0 and =Vulkan0 for Vulkan)
llama-bench -m /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -dev SPASM1/SPASM0 -ts 1/0 \
  -ot 'blk\.([0-5]|1[0-9]|2[0-3])\.ffn_.*_exps\.weight=SPASM0' \
  -fa 1 -ctk q8_0 -ctv q8_0 -ub 1024 -p 512,2048 -n 128 -d 0,8192 -r 3
```
