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

.macro IQ4XS_MC16_SCALE_ACC sb, nv_regs, ds_lo, ds_hi, s_idx
    v_bfe_u32          v78, v25, $(\sb*4), 4
    v_bfe_u32          v88, v24, $(16+\sb*2), 2
    v_lshl_or_b32      v78, v88, 4, v78
    v_add_nc_u32       v78, -32, v78
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE \nv_regs, \ds_lo, \ds_hi, \s_idx, 56, 0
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

    .for _g, 0, 4
        .set _qb, ((_g & 1) == 0 ? 28 : 36)
        .set _nb, ((_g & 1) == 0 ? 36 : 28)
        .set _aoff, ((40 + _g * 32) * MC_OFF_MUL)
    s_waitcnt          vmcnt(2)
    IQ4XS_MC16_SUBBLOCK _qb, 44, (_g*2), \nv_regs, 64, 68, _g, \is_fast
        .if _g < 3
    global_load_b128   v[$(_nb):$(_nb+3)], v74, s[16:17], offset:$(_aoff)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v74, s[16:17], offset:$(_aoff + 16*MC_OFF_MUL)
    MC16_LOAD_X 44, (64 + _g*64), \is_fast
        .endif
    IQ4XS_MC16_SCALE_ACC (_g*2), \nv_regs, 64, 68, _g

        .if _g < 3
    s_waitcnt          vmcnt(4)
        .else
    s_waitcnt          vmcnt(0)
        .endif
    IQ4XS_MC16_SUBBLOCK (_qb+4), 80, (_g*2+1), \nv_regs, 66, 70, _g, \is_fast
        .if _g < 3
    MC16_LOAD_X 80, (96 + _g*64), \is_fast
        .endif
    IQ4XS_MC16_SCALE_ACC (_g*2+1), \nv_regs, 66, 70, _g
    .endr

    MC16_FINALIZE_SB \nv_regs, v24, 0
    MC16_K_STEP (2*MC_SB_BYTES), \lbl, \is_last
.endm

    IQ4XS_MC16_LOOP 8, 0, k_loop_16,  0
    IQ4XS_MC16_LOOP 8, 1, k_loop_16f, 0
    IQ4XS_MC16_LOOP 4, 0, k_loop_8,   0
    IQ4XS_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 512
