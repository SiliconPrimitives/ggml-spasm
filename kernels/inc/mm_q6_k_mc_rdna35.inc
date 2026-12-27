; Template for RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT Q6_K[_T16] x Q8_1 -> F32
; Caller defines: .set MC_T16, 0 (plain) or 1 (T16 repacked)

.ifndef MC_T16
    .error "mm_q6_k_mc_rdna35.inc: caller must define MC_T16 (0 or 1)"
.endif
.include "mm_mc_rdna35_common.inc"

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)
.set MC_SB_BYTES, (210 * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds 2048

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=0, s44_early=0
    s_mov_b32          s44, 0x0f0f0f0f
    s_mov_b32          s45, 0x03030303
    s_mov_b32          s46, 0x20202020
    MC16_DISPATCH

.macro Q6K_UNPACK_WMMA qbase, hbase, xbase, is_hi, hshift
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
    v_xor_b32          v88, s46, v$(52+_k)
    v_and_b32          v89, s46, v88
    v_lshl_or_b32      v88, v89, 1, v88
    v_lshl_or_b32      v$(52+_k), v89, 2, v88
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], 0
.endm

.macro Q6K_MC16_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    global_load_b128   v[24:27], v74, s[16:17], offset:$(192*MC_OFF_MUL)
    .if MC_T16
    v_lshrrev_b32      v92, 3, v74                  ; lane_m * 2
    global_load_u16    v92,      v92, s[16:17], offset:3328
    .else
    global_load_u16    v92,      v74, s[16:17], offset:208
    .endif
    global_load_b128   v[28:31], v74, s[16:17], offset:0
    global_load_b128   v[32:35], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[36:39], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[93:96], v74, s[16:17], offset:$(128*MC_OFF_MUL)
    global_load_b128   v[97:100], v74, s[16:17], offset:$(144*MC_OFF_MUL)
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, 0

    .for _h, 0, 2
        .for _nib, 0, 2
            .set _g, (_h * 2 + _nib)
            .set _sc_v, (24 + _g)
            .set _hs0, (_nib * 4)
            .set _hs1, (_nib * 4 + 2)
    s_waitcnt          vmcnt(2)
    Q6K_UNPACK_WMMA 28, 93, 44, _nib, _hs0
    v_bfe_i32          v78, v$(_sc_v), 0, 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_mul_f32
    Q6K_UNPACK_WMMA 32, 97, 48, _nib, _hs0
            .if _g < 3
    MC16_LOAD_X 44, (64 + _g*64), \is_fast
            .endif
    v_bfe_i32          v78, v$(_sc_v), 8, 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_fmac_f32
    MC16_ACCUM_PERMLANE \nv_regs, 64, 68, _g, 16, 0

            .if _g < 3
    s_waitcnt          vmcnt(2)
            .else
    s_waitcnt          vmcnt(0)
            .endif
    Q6K_UNPACK_WMMA 36, 93, 80, _nib, _hs1
    v_bfe_i32          v78, v$(_sc_v), 16, 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_mul_f32
    Q6K_UNPACK_WMMA 40, 97, 84, _nib, _hs1
            .if _g == 1
    global_load_b128   v[28:31], v74, s[16:17], offset:$(64*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(80*MC_OFF_MUL)
    global_load_b128   v[36:39], v74, s[16:17], offset:$(96*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(112*MC_OFF_MUL)
    global_load_b128   v[93:96], v74, s[16:17], offset:$(160*MC_OFF_MUL)
    global_load_b128   v[97:100], v74, s[16:17], offset:$(176*MC_OFF_MUL)
            .endif
            .if _g < 3
    MC16_LOAD_X 80, (96 + _g*64), \is_fast
            .endif
    v_bfe_i32          v78, v$(_sc_v), 24, 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_fmac_f32
    MC16_ACCUM_PERMLANE \nv_regs, 66, 70, _g, 16, 0
        .endr
    .endr

    MC16_FINALIZE_SB \nv_regs, v92, 0
    MC16_K_STEP (2*MC_SB_BYTES), \lbl, \is_last
.endm

    Q6K_MC16_LOOP 8, 0, k_loop_16,  0
    Q6K_MC16_LOOP 8, 1, k_loop_16f, 0
    Q6K_MC16_LOOP 4, 0, k_loop_8,   0
    Q6K_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 0
