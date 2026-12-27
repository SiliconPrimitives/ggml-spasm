; Quantization-neutral RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT K256[_T16] x Q8_1 -> F32
;
; Instantiated by setting:
;   .setstr MC_QUANT, "q4_k" | "q5_k" | "q6_k" | "iq4_xs"
;   .set    MC_T16,   0 (plain) | 1 (T16 repacked)
;   .include "inc/algo/mm_mc16_k256_rdna35.inc"

.ifndef MC_QUANT
    .error "mm_mc16_k256_rdna35.inc: caller must define .setstr MC_QUANT"
.endif
.ifndef MC_T16
    .error "mm_mc16_k256_rdna35.inc: caller must define .set MC_T16 (0 or 1)"
.endif

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)

; Reserve algorithm-owned registers so the quant trait can .valloc/.salloc freely.
.vreserve 0, 92
.sreserve 0, 44
.sreserve 48, 24

.include "../mm_mc_rdna35_common.inc"
.include "../quant/$(MC_QUANT).inc"

.set MC_SB_BYTES, (Q_SB_RAW_BYTES * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds Q_LDS_BYTES

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=Q_HAS_LUT
    Q_ALLOC_AND_INIT
    MC16_DISPATCH

.macro MC16_K256_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    Q_LOAD_SUPERBLOCK
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, Q_HAS_MIN
.if Q_HAS_MIN
    s_waitcnt          vmcnt(2)
    MC16_PRECOMPUTE_DS_SUM \nv_regs
.endif

.rfor _it, ctr=s42, limit=2, step=1, unroll=1
.rinit
    s_mov_b64          s[64:65], s[48:49]
    s_mov_b64          s[66:67], s[52:53]
    s_mov_b64          s[68:69], s[56:57]
    s_mov_b64          s[70:71], s[60:61]
.rbody
    .for _grp, 0, 2
        .if _grp > 0 || !Q_HAS_MIN
    s_waitcnt          vmcnt(2)
        .endif
    Q_PROCESS_HALF 0, _grp, \nv_regs, \is_fast, \lbl
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 64, 68, _grp, Q_ACCUM_SRC, Q_HAS_MIN

        .if _grp == 0
    s_waitcnt          vmcnt($(Q_HI_WAIT))
        .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_wait0
    s_waitcnt          vmcnt($(Q_HI_WAIT))
    s_branch           \lbl()_wait_dn
\lbl()_wait0:
    s_waitcnt          vmcnt(0)
\lbl()_wait_dn:
        .endif
    Q_PROCESS_HALF 1, _grp, \nv_regs, \is_fast, \lbl
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 66, 70, _grp, Q_ACCUM_SRC, Q_HAS_MIN
    .endr
.rstep
.if Q_A_HALF_STEP > 0
    s_add_u32          s16, s16, $(Q_A_HALF_STEP)
    s_addc_u32         s17, s17, 0
.endif
    s_add_u32          s18, s18, 128
    s_addc_u32         s19, s19, 0
    s_mov_b64          s[64:65], s[50:51]
    s_mov_b64          s[66:67], s[54:55]
    s_mov_b64          s[68:69], s[58:59]
    s_mov_b64          s[70:71], s[62:63]
    Q_HALF_STEP
.if Q_HAS_MIN
    s_waitcnt          vmcnt(2)
.endif
.endrfor

    MC16_FINALIZE_SB \nv_regs, v$(Q_D_REG), Q_HAS_MIN
    s_add_u32          s41, s41, 2
    s_add_u32          s16, s16, $(2*MC_SB_BYTES - Q_A_HALF_STEP)
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 384
    s_addc_u32         s19, s19, 0
    s_add_u32          s20, s20, 128
    s_addc_u32         s21, s21, 0
    s_cmp_lt_u32       s41, s40
    s_cbranch_scc1     \lbl
    .if \is_last == 0
    s_branch           k_loop_done
    .endif
.endm

    MC16_K256_LOOP 8, 0, k_loop_16,  0
    MC16_K256_LOOP 8, 1, k_loop_16f, 0
    MC16_K256_LOOP 4, 0, k_loop_8,   0
    MC16_K256_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE Q_LDS_BASE
