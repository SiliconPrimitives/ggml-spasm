; RDNA 4 (gfx1200 / gfx1201) default uarch tuning parameters (`arch/tuning.inc`)
; Model-specific overrides can live in `amd/rdna/rdna4/<model>/arch/tuning.inc`.

.set ARCH_IS_RDNA35,       0
.set ARCH_IS_RDNA4,        1
.set ARCH_MAX_LDS_BYTES,   65536
.set ARCH_DEFAULT_WAVE,    32
.set ARCH_HAS_SCALAR_F32,  1
.set ARCH_HAS_V_DUAL,      1
