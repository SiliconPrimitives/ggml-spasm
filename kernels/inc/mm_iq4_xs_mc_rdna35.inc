; Template for RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT IQ4_XS[_T16] x Q8_1 -> F32
; Caller defines: .set MC_T16, 0 (plain) or 1 (T16 repacked)

.ifndef MC_T16
    .error "mm_iq4_xs_mc_rdna35.inc: caller must define MC_T16 (0 or 1)"
.endif
.include "mm_mc_rdna35_common.inc"

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)
.set MC_SB_BYTES, (136 * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds 2560

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=1, s44_early=0
    s_mov_b32          s44, 0x000001fe
    s_mov_b32          s45, 0x05010400
    s_mov_b32          s46, 0x05040100
    s_mov_b32          s47, 0x07060302
    MC16_DISPATCH

.macro IQ4XS_MC16_LUT_PAIR q0, q1, dst_lo, dst_hi
    v_lshlrev_b32      v88, 1, v$(\q0)
    v_and_b32          v88, s44, v88
    v_lshrrev_b32      v89, 7, v$(\q0)
    v_and_b32          v89, s44, v89
    v_lshrrev_b32      v90, 15, v$(\q0)
    v_and_b32          v90, s44, v90
    v_lshrrev_b32      v91, 23, v$(\q0)
    v_and_b32          v91, s44, v91
    ds_load_u16        v20, v88
    ds_load_u16        v21, v89
    ds_load_u16        v22, v90
    ds_load_u16        v23, v91
    v_lshlrev_b32      v88, 1, v$(\q1)
    v_and_b32          v88, s44, v88
    v_lshrrev_b32      v89, 7, v$(\q1)
    v_and_b32          v89, s44, v89
    v_lshrrev_b32      v90, 15, v$(\q1)
    v_and_b32          v90, s44, v90
    v_lshrrev_b32      v91, 23, v$(\q1)
    v_and_b32          v91, s44, v91
    ds_load_u16        v26, v88
    ds_load_u16        v27, v89
    ds_load_u16        v78, v90
    ds_load_u16        v79, v91
    s_waitcnt          lgkmcnt(0)
    v_perm_b32         v88, v21, v20, s45
    v_perm_b32         v89, v23, v22, s45
    v_perm_b32         v$(\dst_lo), v89, v88, s46
    v_perm_b32         v$(\dst_hi), v89, v88, s47
    v_perm_b32         v88, v27, v26, s45
    v_perm_b32         v89, v79, v78, s45
    v_perm_b32         v$(\dst_lo+1), v89, v88, s46
    v_perm_b32         v$(\dst_hi+1), v89, v88, s47
.endm

.macro IQ4XS_MC16_SUBBLOCK qbase, xbase, sb, nv_regs, ds_lo, ds_hi, s_idx, is_fast
    IQ4XS_MC16_LUT_PAIR \qbase, (\qbase+1), 52, 16
    IQ4XS_MC16_LUT_PAIR (\qbase+2), (\qbase+3), 54, 18
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], 0
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase+4):$(\xbase+7)], v[16:19], v[56:63]
.endm

.macro IQ4XS_MC16_SCALE_ACC sb, nv_regs, ds_lo, ds_hi, s_off
    v_bfe_u32          v78, v25, $(\sb*4), 4
    v_bfe_u32          v88, v24, $(16+\sb*2), 2
    v_lshl_or_b32      v78, v88, 4, v78
    v_add_nc_u32       v78, -32, v78
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE_DYN \nv_regs, \ds_lo, \ds_hi, \s_off, 56, 0
.endm

.macro IQ4XS_MC16_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    .if MC_T16
    v_lshrrev_b32      v24, 1, v74                  ; lane_m * 8
    global_load_b64    v[24:25], v24, s[16:17], offset:0
    .else
    global_load_b64    v[24:25], v74, s[16:17], offset:0
    .endif
    global_load_b128   v[28:31], v74, s[16:17], offset:$(8*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(24*MC_OFF_MUL)
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, 0

.rfor _it, ctr=s42, limit=2, step=1, unroll=1
.rinit
    s_mov_b64          s[64:65], s[48:49]
    s_mov_b64          s[66:67], s[52:53]
    s_mov_b64          s[68:69], s[56:57]
    s_mov_b64          s[70:71], s[60:61]
.rbody
    ; Group even (0 or 2): _qb=28, _nb=36
    s_waitcnt          vmcnt(2)
    IQ4XS_MC16_SUBBLOCK 28, 44, 0, \nv_regs, 64, 68, 0, \is_fast
    global_load_b128   v[36:39], v74, s[16:17], offset:$(40*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(56*MC_OFF_MUL)
    MC16_LOAD_X 44, 64, \is_fast
    IQ4XS_MC16_SCALE_ACC 0, \nv_regs, 64, 68, 0

    s_waitcnt          vmcnt(4)
    IQ4XS_MC16_SUBBLOCK 32, 80, 1, \nv_regs, 66, 70, 0, \is_fast
    MC16_LOAD_X 80, 96, \is_fast
    IQ4XS_MC16_SCALE_ACC 1, \nv_regs, 66, 70, 0

    ; Group odd (1 or 3): _qb=36, _nb=28
    s_waitcnt          vmcnt(2)
    IQ4XS_MC16_SUBBLOCK 36, 44, 2, \nv_regs, 64, 68, 1, \is_fast
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf0
    global_load_b128   v[28:31], v74, s[16:17], offset:$(72*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(88*MC_OFF_MUL)
    MC16_LOAD_X 44, 128, \is_fast
\lbl()_nopf0:
    IQ4XS_MC16_SCALE_ACC 2, \nv_regs, 64, 68, 1

    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_wait0
    s_waitcnt          vmcnt(4)
    s_branch           \lbl()_wait_dn
\lbl()_wait0:
    s_waitcnt          vmcnt(0)
\lbl()_wait_dn:
    IQ4XS_MC16_SUBBLOCK 40, 80, 3, \nv_regs, 66, 70, 1, \is_fast
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, 160, \is_fast
\lbl()_nopf1:
    IQ4XS_MC16_SCALE_ACC 3, \nv_regs, 66, 70, 1
.rstep
    s_add_u32          s16, s16, $(64*MC_OFF_MUL)
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 128
    s_addc_u32         s19, s19, 0
    s_mov_b64          s[64:65], s[50:51]
    s_mov_b64          s[66:67], s[54:55]
    s_mov_b64          s[68:69], s[58:59]
    s_mov_b64          s[70:71], s[62:63]
    v_lshrrev_b32      v25, 16, v25
    v_and_b32          v88, 0x0000ffff, v24
    v_lshrrev_b32      v89, 8, v24
    v_and_b32          v89, 0x00ff0000, v89
    v_or_b32           v24, v88, v89
.endrfor

    MC16_FINALIZE_SB \nv_regs, v24, 0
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

    IQ4XS_MC16_LOOP 8, 0, k_loop_16,  0
    IQ4XS_MC16_LOOP 8, 1, k_loop_16f, 0
    IQ4XS_MC16_LOOP 4, 0, k_loop_8,   0
    IQ4XS_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 512
