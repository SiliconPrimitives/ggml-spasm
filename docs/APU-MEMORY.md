# APU Memory Configuration (Linux / KFD)

On Linux APUs (e.g. Ryzen AI / Strix Point `gfx1150` or Ryzen 4000 / Renoir `gfx90c`), the `amdgpu` KFD driver routes **all** KFD compute allocations—for both **SPASM** and **ROCm**—into GPU-cached **GTT (Linux system RAM)** rather than the BIOS UMA VRAM carveout (even DRM VRAM buffers imported via `AMDKFD_IOC_IMPORT_DMABUF` are migrated to GTT by the kernel; only DRM CS clients such as Vulkan/RADV allocate directly inside the BIOS carveout).

Because the BIOS carveout is reserved away from Linux, the effective memory pool available to KFD compute + host processes is `Total RAM − BIOS UMA Carveout − OS overhead` (for example, ~`46.65 GiB` on a `64 GiB` system with a `16 GiB` carveout). On unified-memory APUs both regions sit on the same physical memory bus at identical bandwidth, so **lowering the BIOS UMA / VRAM carveout** to the minimum your non-LLM workloads (e.g. games) need (`512 MiB`–`4 GiB`) directly expands usable model and KV-cache capacity for SPASM, ROCm, and the OS alike.

On kernels with a conservative default GTT cap (50% of system RAM), set `ttm.pages_limit` (in 4 KiB pages) and/or `amdgpu.gttsize` (in MiB) on the kernel command line to expose more of system RAM to GTT.
