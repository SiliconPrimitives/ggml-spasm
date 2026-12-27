; Template for RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT Q4_K[_T16] x Q8_1 -> F32
; Caller defines: .set MC_T16, 0 (plain) or 1 (T16 repacked)

.ifndef MC_T16
    .error "mm_q4_k_mc_rdna35.inc: caller must define MC_T16 (0 or 1)"
.endif
.include "mm_mc_rdna35_common.inc"

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)
.set MC_SB_BYTES, (144 * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds 2048

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=0, s44_early=1
    MC16_DISPATCH

.macro Q4K_UNPACK_LO_WMMA qbase, xbase, acc
    .for _k, 0, 4
    v_and_b32          v$(52+_k), s44, v$(\qbase+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro Q4K_UNPACK_HI_WMMA qbase, xbase, acc
    .for _k, 0, 4
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s44, v$(52+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro Q4K_EXTRACT_SC_MIN_LO idx
    v_bfe_u32          v78, v25, $(\idx*8), 6
    v_bfe_u32          v79, v26, $(\idx*8), 6
    v_cvt_f32_u32      v78, v78
    v_cvt_f32_u32      v79, v79
.endm

.macro Q4K_ACCUM_PERMLANE_DYN nv_regs, ds_lo, ds_hi, s_off, src_base
    v_mov_b32          v90, v79
    .for _p, 0, (\nv_regs / 2)
        .set _ds_reg, (_p < 2 ? \ds_lo : \ds_hi)
        .set _sm0, ((_p & 1) == 0 ? 64 + \s_off : 68 + \s_off)
        .set _sm1, ((_p & 1) == 0 ? 66 + \s_off : 70 + \s_off)
    v_permlane16_b32   v88, v$(_ds_reg), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v89, v$(_ds_reg), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(8+_p*2), v88, v$(\src_base+_p*2) :: v_dual_fmac_f32 v$(9+_p*2), v89, v$(\src_base+_p*2+1)
    v_permlane16_b32   v88, v$(_ds_reg+1), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v89, v$(_ds_reg+1), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(16+_p*2), v88, v90 :: v_dual_fmac_f32 v$(17+_p*2), v89, v79
    .endr
.endm

.macro Q4K_MC16_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    global_load_b128   v[24:27], v74, s[16:17], offset:0
    global_load_b128   v[28:31], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, 1
    s_waitcnt          vmcnt(2)
    MC16_PRECOMPUTE_DS_SUM \nv_regs

.rfor _it, ctr=s42, limit=2, step=1, unroll=1
.rinit
    s_mov_b64          s[64:65], s[48:49]
    s_mov_b64          s[66:67], s[52:53]
    s_mov_b64          s[68:69], s[56:57]
    s_mov_b64          s[70:71], s[60:61]
.rbody
    ; Group even (0 or 2): _qb=28, _nb=36
    Q4K_UNPACK_LO_WMMA 28, 44, 0
    Q4K_UNPACK_LO_WMMA 32, 48, v[56:63]
    global_load_b128   v[36:39], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(64*MC_OFF_MUL)
    MC16_LOAD_X 44, 64, \is_fast
    Q4K_EXTRACT_SC_MIN_LO 0
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    Q4K_ACCUM_PERMLANE_DYN \nv_regs, 64, 68, 0, 56

    s_waitcnt          vmcnt(4)
    Q4K_UNPACK_HI_WMMA 28, 80, 0
    Q4K_UNPACK_HI_WMMA 32, 84, v[56:63]
    MC16_LOAD_X 80, 96, \is_fast
    Q4K_EXTRACT_SC_MIN_LO 1
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    Q4K_ACCUM_PERMLANE_DYN \nv_regs, 66, 70, 0, 56

    ; Group odd (1 or 3): _qb=36, _nb=28
    s_waitcnt          vmcnt(2)
    Q4K_UNPACK_LO_WMMA 36, 44, 0
    Q4K_UNPACK_LO_WMMA 40, 48, v[56:63]
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf0
    global_load_b128   v[28:31], v74, s[16:17], offset:$(80*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(96*MC_OFF_MUL)
    MC16_LOAD_X 44, 128, \is_fast
\lbl()_nopf0:
    Q4K_EXTRACT_SC_MIN_LO 2
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    Q4K_ACCUM_PERMLANE_DYN \nv_regs, 64, 68, 1, 56

    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_wait0
    s_waitcnt          vmcnt(4)
    s_branch           \lbl()_wait_dn
\lbl()_wait0:
    s_waitcnt          vmcnt(0)
\lbl()_wait_dn:
    Q4K_UNPACK_HI_WMMA 36, 80, 0
    Q4K_UNPACK_HI_WMMA 40, 84, v[56:63]
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, 160, \is_fast
\lbl()_nopf1:
    Q4K_EXTRACT_SC_MIN_LO 3
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    Q4K_ACCUM_PERMLANE_DYN \nv_regs, 66, 70, 1, 56
.rstep
    s_add_u32          s16, s16, $(64*MC_OFF_MUL)
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 128
    s_addc_u32         s19, s19, 0
    s_mov_b64          s[64:65], s[50:51]
    s_mov_b64          s[66:67], s[54:55]
    s_mov_b64          s[68:69], s[58:59]
    s_mov_b64          s[70:71], s[62:63]
    v_and_b32          v88, s44, v27
    v_lshrrev_b32      v89, 2, v25
    v_and_b32          v89, 0x30303030, v89
    v_or_b32           v25, v88, v89
    v_lshrrev_b32      v88, 4, v27
    v_and_b32          v88, s44, v88
    v_lshrrev_b32      v89, 2, v26
    v_and_b32          v89, 0x30303030, v89
    v_or_b32           v26, v88, v89
    s_waitcnt          vmcnt(2)
.endrfor

    MC16_FINALIZE_SB \nv_regs, v24, 1
    s_add_u32          s41, s41, 2
    s_add_u32          s16, s16, $(2*MC_SB_BYTES - 64*MC_OFF_MUL)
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

    Q4K_MC16_LOOP 8, 0, k_loop_16,  0
    Q4K_MC16_LOOP 8, 1, k_loop_16f, 0
    Q4K_MC16_LOOP 4, 0, k_loop_8,   0
    Q4K_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 0
