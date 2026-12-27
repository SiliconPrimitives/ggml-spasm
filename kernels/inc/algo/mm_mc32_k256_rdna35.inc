; Quantization-neutral RDNA 3.5 (gfx1150) 32x32 INT8 WMMA MUL_MAT K256_T16 x Q8_1 -> F32
;
; Instantiated by setting:
;   .setstr MC_QUANT, "q4_k" | "q5_k" | "q6_k" | "iq4_xs"
;   .include "inc/algo/mm_mc32_k256_rdna35.inc"

.ifndef MC_QUANT
    .error "mm_mc32_k256_rdna35.inc: caller must define .setstr MC_QUANT"
.endif

; Reserve fixed algorithm register ranges so both algorithm & quant trait can .valloc/.salloc.
.vreserve 0, 88
.sreserve 0, 44
.sreserve 48, 16

.valloc v_lm, 1
.valloc v_hf, 1
.valloc v_a,  1
.valloc v_xl, 1
.valloc v_xh, 1
.valloc v_ds, 4
.valloc v_t0, 1
.valloc v_t1, 1
.valloc v_t2, 1

.include "../mm_mc_rdna35_common.inc"
.include "../quant/$(MC_QUANT).inc"

.arch gfx1150
.wg_dims 3
.lds $(4096 + Q_LDS_BASE)

    MC32_PROLOGUE v_lm, v_hf, v_a, v_xl, v_xh, v_ds, v_t0, v_t1, v_t2, Q_HAS_LUT
    MC32_Q_ALLOC_AND_INIT
    MC32_K_INIT (Q_SB_RAW_BYTES * 16)

k_loop:
    MC32_Q_LOAD_SUPERBLOCK
    global_load_b128   v[72:75], v$(v_ds),   s[20:21], offset:0
    global_load_b128   v[76:79], v$(v_ds+1), s[20:21], offset:0
    global_load_b128   v[80:83], v$(v_ds+2), s[20:21], offset:0
    global_load_b128   v[84:87], v$(v_ds+3), s[20:21], offset:0
    MC32_LOAD_X v_xl, v_xh, 0
    s_waitcnt          vmcnt(0)
    MC32_Q_PREPARE_SUPERBLOCK
.if Q_HAS_MIN
    MC32_PRECOMPUTE_DS_SUM v_t0, v_t1
.endif

    .for _g, 0, 4
        .if _g > 0
    s_waitcnt          vmcnt(0)
        .endif
    MC32_Q_PROCESS_HALF 0, _g
    s_waitcnt          vmcnt(0)
    MC32_Q_PROCESS_HALF 1, _g
    .endr

    MC32_K_STEP (Q_SB_RAW_BYTES * 32)
    MC32_EPILOGUE v_lm, v_hf, v_t0, v_t1, Q_LDS_BASE
