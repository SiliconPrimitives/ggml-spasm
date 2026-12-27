; Template for RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT Q5_K[_T16] x Q8_1 -> F32
; Caller defines: .set MC_T16, 0 (plain) or 1 (T16 repacked)

.ifndef MC_T16
    .error "mm_q5_k_mc_rdna35.inc: caller must define MC_T16 (0 or 1)"
.endif
.include "mm_mc_rdna35_common.inc"

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)
.set MC_SB_BYTES, (176 * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds 2048

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=0, s44_early=0
    s_mov_b32          s44, 0x0f0f0f0f
    s_mov_b32          s45, 0x01010101
    MC16_DISPATCH

.macro Q5K_UNPACK_WMMA qbase, hbase, xbase, is_hi, hshift, acc
    .for _k, 0, 4
        .if \is_hi
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s44, v$(52+_k)
        .else
    v_and_b32          v$(52+_k), s44, v$(\qbase+_k)
        .endif
        .if \hshift == 0
    v_and_b32          v88, s45, v$(\hbase+_k)
        .else
    v_lshrrev_b32      v88, $(\hshift), v$(\hbase+_k)
    v_and_b32          v88, s45, v88
        .endif
    v_lshl_or_b32      v$(52+_k), v88, 4, v$(52+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro Q5K_EXTRACT_SC_MIN sb
    .if \sb < 4
    v_bfe_u32          v78, v25, $(\sb*8), 6
    v_bfe_u32          v79, v26, $(\sb*8), 6
    .else
        .set _j4, (\sb - 4)
    v_bfe_u32          v78, v27, $(_j4*8), 4
    v_bfe_u32          v88, v25, $(6+_j4*8), 2
    v_lshl_or_b32      v78, v88, 4, v78
    v_bfe_u32          v79, v27, $(4+_j4*8), 4
    v_bfe_u32          v88, v26, $(6+_j4*8), 2
    v_lshl_or_b32      v79, v88, 4, v79
    .endif
    v_cvt_f32_u32      v78, v78
    v_cvt_f32_u32      v79, v79
.endm

.macro Q5K_MC16_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    global_load_b128   v[24:27], v74, s[16:17], offset:0
    global_load_b128   v[92:95], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[96:99], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    global_load_b128   v[28:31], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(64*MC_OFF_MUL)
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, 1
    s_waitcnt          vmcnt(2)
    MC16_PRECOMPUTE_DS_SUM \nv_regs

    .for _g, 0, 4
        .set _qb, ((_g & 1) == 0 ? 28 : 36)
        .set _nb, ((_g & 1) == 0 ? 36 : 28)
        .set _aoff, ((80 + _g * 32) * MC_OFF_MUL)
        .if _g > 0
    s_waitcnt          vmcnt(2)
        .endif
    Q5K_UNPACK_WMMA _qb, 92, 44, 0, (_g*2), 0
    Q5K_UNPACK_WMMA (_qb+4), 96, 48, 0, (_g*2), v[56:63]
        .if _g < 3
    global_load_b128   v[$(_nb):$(_nb+3)], v74, s[16:17], offset:$(_aoff)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v74, s[16:17], offset:$(_aoff + 16*MC_OFF_MUL)
    MC16_LOAD_X 44, (64 + _g*64), \is_fast
        .endif
    Q5K_EXTRACT_SC_MIN (_g*2)
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE \nv_regs, 64, 68, _g, 56, 1

        .if _g < 3
    s_waitcnt          vmcnt(4)
        .else
    s_waitcnt          vmcnt(0)
        .endif
    Q5K_UNPACK_WMMA _qb, 92, 80, 1, (_g*2+1), 0
    Q5K_UNPACK_WMMA (_qb+4), 96, 84, 1, (_g*2+1), v[56:63]
        .if _g < 3
    MC16_LOAD_X 80, (96 + _g*64), \is_fast
        .endif
    Q5K_EXTRACT_SC_MIN (_g*2+1)
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE \nv_regs, 66, 70, _g, 56, 1
    .endr

    MC16_FINALIZE_SB \nv_regs, v24, 1
    MC16_K_STEP (2*MC_SB_BYTES), \lbl, \is_last
.endm

    Q5K_MC16_LOOP 8, 0, k_loop_16,  0
    Q5K_MC16_LOOP 8, 1, k_loop_16f, 0
    Q5K_MC16_LOOP 4, 0, k_loop_8,   0
    Q5K_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 0
