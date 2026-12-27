; Shared prologue, 4-wave LDS reduction + 16x16 masked store epilogue, and K4 scale
; helpers for RDNA 4 (gfx1201) 16x16 INT8 WMMA MUL_MAT *_q8_1_mc kernels.
.once

.macro MM_WMMA_MC_PROLOGUE lds_bytes=3072, lm_v=20, lh_v=21, tmp0=84
.arch gfx1201
.wg_dims 3
.lds \lds_bytes

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

    v_and_b32          v84, 31, v0
    v_and_b32          v$(\lm_v), 15, v84
    v_lshrrev_b32      v$(\lh_v), 4, v84
    v_lshrrev_b32      v85, 5, v0
    v_readfirstlane_b32 s32, v85
    s_lshl_b32         s36, ttmp9, 4
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_and_b32          s11, ttmp7, 0xffff
    s_lshl_b32         s11, s11, 4
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done
    s_sub_co_u32       s37, s31, s11
    s_min_u32          s37, s37, 16
    s_min_u32          s39, s37, 8
    s_lshr_b32         s12, ttmp7, 16
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v$(\tmp0), s12
    v_mul_hi_u32       v$(\tmp0+1), v$(\tmp0), s29
    v_readfirstlane_b32 s13, v$(\tmp0+1)
head_a_done:
    v_mov_b32          v$(\tmp0), s36
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s25
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s25
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s16, s16, s4
    s_add_co_ci_u32    s17, s17, s5
    v_mov_b32          v$(\tmp0), s13
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s26
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s26
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s16, s16, s4
    s_add_co_ci_u32    s17, s17, s5
    v_mov_b32          v$(\tmp0), s11
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s27
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s27
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s22, s22, s4
    s_add_co_ci_u32    s23, s23, s5
    v_mov_b32          v$(\tmp0), s12
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s28
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s28
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s22, s22, s4
    s_add_co_ci_u32    s23, s23, s5
    s_lshl_b32         s4, s36, 2
    s_add_co_u32       s22, s22, s4
    s_add_co_ci_u32    s23, s23, 0
    s_mul_i32          s8, s12, s31
    s_add_co_u32       s8, s8, s11
    s_lshr_b32         s10, s24, 2
    v_mov_b32          v$(\tmp0), s8
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s24
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s24
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s18, s18, s4
    s_add_co_ci_u32    s19, s19, s5
    v_mov_b32          v$(\tmp0), s8
    v_mul_lo_u32       v$(\tmp0+1), v$(\tmp0), s10
    v_mul_hi_u32       v$(\tmp0+2), v$(\tmp0), s10
    v_readfirstlane_b32 s4, v$(\tmp0+1)
    v_readfirstlane_b32 s5, v$(\tmp0+2)
    s_add_co_u32       s20, s20, s4
    s_add_co_ci_u32    s21, s21, s5
.endm

; Unpack get_scale_min_k4(sb) from header words (h1, h2, h3) into f32 pairs (v86,v87) & (v88,v89).
.macro MM_WMMA_MC_K4_SCALES sb, h1, h2, h3
.if \sb < 4
    v_bfe_u32          v86, v$(\h1), $(\sb*8), 6
    v_bfe_u32          v88, v$(\h2), $(\sb*8), 6
.else
    v_bfe_u32          v86, v$(\h3), $((\sb-4)*8), 4
    v_bfe_u32          v84, v$(\h1), $((\sb-4)*8+6), 2
    v_lshl_or_b32      v86, v84, 4, v86
    v_bfe_u32          v88, v$(\h3), $((\sb-4)*8+4), 4
    v_bfe_u32          v84, v$(\h2), $((\sb-4)*8+6), 2
    v_lshl_or_b32      v88, v84, 4, v88
.endif
    v_cvt_f32_u32      v86, v86
    v_mov_b32          v87, v86
    v_cvt_f32_u32      v88, v88
    v_mov_b32          v89, v88
.endm

.macro MM_WMMA_MC_EPILOGUE lds_base=0, lm_v=20, lh_v=21
k_loop_done:
    v_lshl_or_b32      v84, v$(\lh_v), 4, v$(\lm_v)
    v_lshlrev_b32      v84, 5, v84
    s_cmp_eq_u32       s32, 0
    s_cbranch_scc1     red_wave0_wait
    s_sub_co_u32       s4, s32, 1
    s_lshl_b32         s4, s4, 10
.if \lds_base > 0
    s_add_co_u32       s4, s4, \lds_base
.endif
    v_add_nc_u32       v85, s4, v84
    ds_store_b128      v85, v[0:3], offset:0
    ds_store_b128      v85, v[4:7], offset:16
    s_wait_dscnt       0
red_wave0_wait:
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_cmp_eq_u32       s32, 0
    s_cbranch_scc0     done
    .for _w, 0, 3
    ds_load_b128       v[24:27], v84, offset:$(\lds_base + _w*1024)
    ds_load_b128       v[28:31], v84, offset:$(\lds_base + _w*1024 + 16)
    s_wait_dscnt       0
    v_dual_add_f32     v0, v0, v24 :: v_dual_add_f32 v1, v1, v25
    v_dual_add_f32     v2, v2, v26 :: v_dual_add_f32 v3, v3, v27
    v_dual_add_f32     v4, v4, v28 :: v_dual_add_f32 v5, v5, v29
    v_dual_add_f32     v6, v6, v30 :: v_dual_add_f32 v7, v7, v31
    .endr
    v_add_nc_u32       v85, s36, v$(\lm_v)
    v_cmp_gt_u32       vcc_lo, s30, v85
    s_mov_b32          s38, vcc_lo
    v_lshlrev_b32      v86, 3, v$(\lh_v)
    v_lshlrev_b32      v84, 2, v$(\lm_v)
    v_mul_lo_u32       v87, v86, s27
    v_add_nc_u32       v84, v84, v87
    .for _v, 0, 8
        .if _v > 0
    s_cmp_ge_u32       $(_v), s39
    s_cbranch_scc1     store_done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
        .endif
    v_add_nc_u32       v85, $(_v), v86
    v_cmp_gt_u32       vcc_lo, s37, v85
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   v84, v$(_v), s[22:23], offset:0 scope:SCOPE_CU
    s_mov_b32          exec_lo, s5
    .endr
store_done:
    s_wait_storecnt    0
done:
    s_endpgm
.endm
