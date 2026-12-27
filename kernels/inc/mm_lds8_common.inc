; Shared macros for RDNA 4 (gfx1201) 8-Wave/WG LDS-Shared-X 2-Row/Wave Multi-Column
; (2..8 cols) MUL_MAT *_q8_1 kernels.
.once

.macro MM_LDS8_PROLOGUE lds_bytes=10240, tid_v=60, wid_s=14
.include "arch/ops.inc"
.wg_dims 3
.lds \lds_bytes

    ARCH_WGID_YZ       s11, s12
    s_load_b512        s[16:31], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    v_mov_b32          v$(\tid_v), v0
    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s$(\wid_s), v1
    v_and_b32          v0, 31, v0

    s_lshl_b32         s11, s11, 3
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done
    ARCH_S_SUB_U32       s50, s31, s11
    s_min_u32          s50, s50, 8

    s_lshl_b32         s4, $(ARCH_WGID_X), 3
    ARCH_S_ADD_U32       s4, s4, s$(\wid_s)
    s_lshl_b32         s4, s4, 1
    ARCH_S_SUB_U32       s5, s30, s4
    s_cmp_lt_u32       s4, s30
    s_cselect_b32      s49, s5, 0
    ARCH_S_SUB_U32       s15, s30, 1
    s_min_u32          s4, s4, s15

    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s12
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s13, v4
head_a_done:

    v_mov_b32          v3, s4
    v_mul_lo_u32       v4, v3, s25
    v_mul_hi_u32       v5, v3, s25
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s16, s16, s14
    ARCH_S_ADDC_U32    s17, s17, s15
    v_mov_b32          v3, s13
    v_mul_lo_u32       v4, v3, s26
    v_mul_hi_u32       v5, v3, s26
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s16, s16, s14
    ARCH_S_ADDC_U32    s17, s17, s15

    s_cmp_ge_u32       s49, 2
    s_cselect_b32      s14, s25, 0
    ARCH_S_ADD_U32       s6, s16, s14
    ARCH_S_ADDC_U32    s7, s17, 0

    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s31
    v_readfirstlane_b32 s8, v4
    ARCH_S_ADD_U32       s8, s8, s11

    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s24
    v_mul_hi_u32       v5, v3, s24
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s18, s18, s14
    ARCH_S_ADDC_U32    s19, s19, s15

    s_lshr_b32         s9, s24, 2
    v_mul_lo_u32       v4, v3, s9
    v_mul_hi_u32       v5, v3, s9
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s20, s20, s14
    ARCH_S_ADDC_U32    s21, s21, s15

    v_mov_b32          v3, s11
    v_mul_lo_u32       v4, v3, s27
    v_mul_hi_u32       v5, v3, s27
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    s_lshl_b32         s14, s4, 2
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, 0
.endm

.macro MM_LDS8_COOP_X_SETUP_10K tid_v=60, tmp_v=61, tmp2_v=62, read_wid56=1, swizzle_v=0, ds_st_v=0
    v_lshrrev_b32      v$(\tmp_v), 6, v$(\tid_v)
    v_readfirstlane_b32 s52, v$(\tmp_v)
    s_cmp_lt_u32       s52, s50
    s_cselect_b32      s14, s52, 0
    s_mul_i32          s14, s14, s24
    ARCH_S_ADD_U32       s44, s18, s14
    ARCH_S_ADDC_U32    s45, s19, 0
    s_lshl_b32         s53, s24, 2
    v_and_b32          v6, 63, v$(\tid_v)
    v_lshlrev_b32      v6, 4, v6
    s_lshl_b32         s54, s52, 10
.if \swizzle_v > 0
    v_and_b32          v$(\tmp_v), 128, v6
    v_lshrrev_b32      v$(\tmp_v), 2, v$(\tmp_v)
    v_xor_b32          v$(\tmp_v), v6, v$(\tmp_v)
    v_add_nc_u32       v$(\swizzle_v), s54, v$(\tmp_v)
.endif
.if \read_wid56
    v_lshrrev_b32      v$(\tmp_v), 5, v$(\tid_v)
    v_readfirstlane_b32 s56, v$(\tmp_v)
.endif
    s_lshl_b32         s55, s56, 9
    ARCH_S_ADD_U32       s55, s55, 8192
.if \ds_st_v > 0
    v_lshlrev_b32      v$(\tmp_v), 4, v0
    v_add_nc_u32       v$(\ds_st_v), s55, v$(\tmp_v)
.endif
    v_lshrrev_b32      v$(\tmp_v), 4, v$(\tid_v)
    ARCH_S_SUB_U32       s14, s50, 1
    v_min_u32          v$(\tmp_v), s14, v$(\tmp_v)
    v_mul_lo_u32       v$(\tmp_v), v$(\tmp_v), s9
    v_and_b32          v$(\tmp2_v), 15, v$(\tid_v)
    v_lshlrev_b32      v$(\tmp2_v), 4, v$(\tmp2_v)
    v_add_nc_u32       v7, v$(\tmp_v), v$(\tmp2_v)
.endm

.macro MM_LDS8_COOP_X_LOAD_10K q0_v=40, q4_v=48, ds_v=44
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     skip_q0
    global_load_b128   v[$(\q0_v):$(\q0_v+3)], v6, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
skip_q0:
    ARCH_S_ADD_U32       s46, s44, s53
    ARCH_S_ADDC_U32    s47, s45, 0
    ARCH_S_ADD_U32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     skip_q4
    global_load_b128   v[$(\q4_v):$(\q4_v+3)], v6, s[46:47] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
skip_q4:
    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     skip_ds_ld
    global_load_b128   v[$(\ds_v):$(\ds_v+3)], v7, s[20:21] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
skip_ds_ld:
.endm

.macro MM_LDS8_TAIL_X_LOAD_10K q0_v=40, q4_v=48, ds_v=44
    v_cmp_gt_u32       vcc_lo, s57, v6
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    tail_qs_done
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     tail_skip_q0
    global_load_b128   v[$(\q0_v):$(\q0_v+3)], v6, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
tail_skip_q0:
    ARCH_S_ADD_U32       s46, s44, s53
    ARCH_S_ADDC_U32    s47, s45, 0
    ARCH_S_ADD_U32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     tail_qs_done
    global_load_b128   v[$(\q4_v):$(\q4_v+3)], v6, s[46:47] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
tail_qs_done:
    s_mov_b32          exec_lo, s58

    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     tail_ds_done
    s_lshr_b32         s59, s57, 6
    v_and_b32          v60, 15, v0
    v_cmp_gt_u32       vcc_lo, s59, v60
    s_and_saveexec_b32 s58, vcc_lo
    global_load_b128   v[$(\ds_v):$(\ds_v+3)], v7, s[20:21] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s58
tail_ds_done:
.endm

.macro MM_LDS8_K_NEXT stride_a, stride_x=1024, stride_ds=256
k_next:
    ARCH_S_ADD_U32       s16, s16, \stride_a
    ARCH_S_ADDC_U32    s17, s17, 0
    ARCH_S_ADD_U32       s6,  s6,  \stride_a
    ARCH_S_ADDC_U32    s7,  s7,  0
    ARCH_S_ADD_U32       s44, s44, \stride_x
    ARCH_S_ADDC_U32    s45, s45, 0
    ARCH_S_ADD_U32       s20, s20, \stride_ds
    ARCH_S_ADDC_U32    s21, s21, 0
    ARCH_S_SUB_U32       s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc0     reduce
    ARCH_BARRIER
    s_branch           k_loop
.endm

.macro MM_LDS8_REDUCE_STORE tmp_v=60, interleaved=0
reduce:
    s_cmp_eq_u32       s49, 0
    s_cbranch_scc1     done
    s_mov_b32          s40, 0x76543210
    s_mov_b32          s41, 0xfedcba98

    .for _c, 0, 8
        .if \interleaved
            .set _r0, 8 + _c*2
            .set _r1, 9 + _c*2
        .else
            .set _r0, 8  + _c
            .set _r1, 16 + _c
        .endif
        .if _c > 0
    s_cmp_gt_u32       s50, $(_c)
    s_cbranch_scc0     red_done
        .endif
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) row_xmask:4
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) row_xmask:4
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) row_xmask:8
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) row_xmask:8
    v_permlanex16_b32  v$(\tmp_v),   v$(_r0), s40, s41
    v_permlanex16_b32  v$(\tmp_v+1), v$(_r1), s40, s41
    v_add_f32          v$(_r0), v$(_r0), v$(\tmp_v)
    v_add_f32          v$(_r1), v$(_r1), v$(\tmp_v+1)
    .endr
red_done:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v$(\tmp_v), 0

    .for _c, 0, 8
        .if \interleaved
            .set _r0, 8 + _c*2
            .set _r1, 9 + _c*2
        .else
            .set _r0, 8  + _c
            .set _r1, 16 + _c
        .endif
        .if _c > 0
    s_cmp_gt_u32       s50, $(_c)
    s_cbranch_scc0     done
    ARCH_S_ADD_U32       s22, s22, s27
    ARCH_S_ADDC_U32    s23, s23, 0
        .endif
    global_store_b32   v$(\tmp_v), v$(_r0), s[22:23] offset:0 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_$(_c)
    global_store_b32   v$(\tmp_v), v$(_r1), s[22:23] offset:4 $(ARCH_SCOPE_CU)
st_next_$(_c):
    .endr
done:
    s_endpgm
.endm

; Shared Q4_K / Q5_K 10KB-LDS store (with precomputed {d0, d0*sum0, d1, d1*sum1}),
; scale unpack, and 8-col double-buffered VOPD dot loop.
.macro MM_LDS8_Q45K_STORE_LDS
k_loop_store_lds:
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     skip_sq0
    ds_store_b128      v77, v[40:43] offset:0
skip_sq0:
    ARCH_S_ADD_U32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     skip_sq4
    ds_store_b128      v77, v[48:51] offset:4096
skip_sq4:
    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     skip_ds_st
    v_bfe_i32          v60, v45, 0, 16
    v_ashrrev_i32      v61, 16, v45
    v_bfe_i32          v62, v47, 0, 16
    v_ashrrev_i32      v63, 16, v47
    v_add_nc_u32       v60, v60, v61
    v_add_nc_u32       v62, v62, v63
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v62, v62
    v_mul_f32          v45, v60, v44
    v_mul_f32          v47, v62, v46
    ds_store_b128      v78, v[44:47] offset:0
skip_ds_st:
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    ARCH_WAIT_LOAD     0
    s_mov_b32          vcc_lo, s36
    ds_load_b128       v[40:43], v3  offset:0
    ds_load_b128       v[44:47], v76 offset:0
    ds_load_b128       v[48:51], v4  offset:0
.endm

.macro MM_LDS8_Q45K_SCALE_UNPACK h
    v_mov_b32_dpp      v$(\h+1), v$(\h) quad_perm:[1,1,1,1]
    v_mov_b32_dpp      v$(\h+2), v$(\h) quad_perm:[2,2,2,2]
    v_mov_b32_dpp      v$(\h+3), v$(\h) quad_perm:[3,3,3,3]
    v_mov_b32_dpp      v$(\h),   v$(\h) quad_perm:[0,0,0,0]
    v_lshrrev_b32      v$(\h+1), v5, v$(\h+1)
    v_lshrrev_b32      v$(\h+2), v5, v$(\h+2)
    v_lshrrev_b32      v$(\h+3), v5, v$(\h+3)
    v_and_b32          v60, s39, v$(\h+1)
    v_and_b32          v61, s41, v$(\h+3)
    v_lshrrev_b32      v62, 2, v$(\h+1)
    v_and_or_b32       v61, s40, v62, v61
    v_cndmask_b32      v60, v60, v61, vcc_lo
    v_and_b32          v61, s39, v$(\h+2)
    v_lshrrev_b32      v62, 4, v$(\h+3)
    v_and_b32          v62, s41, v62
    v_lshrrev_b32      v63, 2, v$(\h+2)
    v_and_or_b32       v62, s40, v63, v62
    v_cndmask_b32      v61, v61, v62, vcc_lo
    v_cvt_f32_f16_e32  v62, v$(\h)
    v_lshrrev_b32      v63, 16, v$(\h)
    v_cvt_f32_f16_e32  v63, v63
    v_mul_f32          v63, -0.5, v63
    v_and_b32          v$(\h),   s42, v60
    v_lshrrev_b32      v$(\h+1), 8, v60
    v_and_b32          v$(\h+2), s42, v61
    v_lshrrev_b32      v$(\h+3), 8, v61
    v_cvt_f32_u32      v$(\h),   v$(\h)
    v_cvt_f32_u32      v$(\h+1), v$(\h+1)
    v_cvt_f32_u32      v$(\h+2), v$(\h+2)
    v_cvt_f32_u32      v$(\h+3), v$(\h+3)
    v_dual_mul_f32     v$(\h),   v62, v$(\h)   :: v_dual_mul_f32 v$(\h+3), v63, v$(\h+3)
    v_dual_mul_f32     v$(\h+2), v63, v$(\h+2) :: v_dual_mul_f32 v$(\h+1), v62, v$(\h+1)
.endm

.macro MM_LDS8_Q45K_COLS
    .for _c, 0, 8
        .set _cur, (((_c & 1) == 0) ? 40 : 64)
        .set _nxt, (((_c & 1) == 0) ? 64 : 40)
        .set _a0,  8 + _c*2
        .set _a1,  9 + _c*2
        .if _c < 7
    s_cmp_gt_u32       s50, $(_c+1)
    s_cbranch_scc0     col$(_c)_wait0
    ds_load_b128       v[$(_nxt):$(_nxt+3)],   v3  offset:$( (_c+1)*1024 )
    ds_load_b128       v[$(_nxt+4):$(_nxt+7)], v76 offset:$( (_c+1)*1024 )
    ds_load_b128       v[$(_nxt+8):$(_nxt+11)],v4  offset:$( (_c+1)*256 )
    ARCH_WAIT_DS       3
    s_branch           col$(_c)_exec
col$(_c)_wait0:
    ARCH_WAIT_DS       0
col$(_c)_exec:
        .else
    ARCH_WAIT_DS       0
        .endif
        .for _w, 0, 4
            .if _w == 0
    v_dot4_i32_i8      v60, v52, v$(_cur),   0
    v_dot4_i32_i8      v61, v28, v$(_cur+4), 0
    v_dot4_i32_i8      v62, v56, v$(_cur),   0
    v_dot4_i32_i8      v63, v36, v$(_cur+4), 0
            .else
    v_dot4_i32_i8      v60, v$(52+_w), v$(_cur+_w),   v60
    v_dot4_i32_i8      v61, v$(28+_w), v$(_cur+4+_w), v61
    v_dot4_i32_i8      v62, v$(56+_w), v$(_cur+_w),   v62
    v_dot4_i32_i8      v63, v$(36+_w), v$(_cur+4+_w), v63
            .endif
        .endr
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_cvt_f32_i32      v62, v62
    v_cvt_f32_i32      v63, v63
    v_dual_fmac_f32    v$(_a0), v26, v$(_cur+9)  :: v_dual_fmac_f32 v$(_a1), v35, v$(_cur+11)
    v_dual_mul_f32     v60, v24, v60             :: v_dual_mul_f32  v61, v25, v61
    v_dual_mul_f32     v62, v32, v62             :: v_dual_mul_f32  v63, v33, v63
    v_dual_fmac_f32    v$(_a0), v27, v$(_cur+11) :: v_dual_fmac_f32 v$(_a1), v34, v$(_cur+9)
    v_dual_fmac_f32    v$(_a0), v60, v$(_cur+8)  :: v_dual_fmac_f32 v$(_a1), v63, v$(_cur+10)
    v_dual_fmac_f32    v$(_a0), v61, v$(_cur+10) :: v_dual_fmac_f32 v$(_a1), v62, v$(_cur+8)
        .if _c < 7
    s_cmp_gt_u32       s50, $(_c+1)
    s_cbranch_scc0     k_next
        .endif
    .endr
.endm
