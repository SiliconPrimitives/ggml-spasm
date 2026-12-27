; Shared RDNA4 (gfx1201) 4-Wave/WG K512 / Direct-F32 & Q8_1 MUL_MAT_ID helpers.

.include "inc/mm_vec_rdna4_common.inc"

; Prologue for Direct-F32 4-Wave/WG MUL_MAT_ID kernels (q5_k_f32_k512, q6_k_f32_k512, q5_0_f32, q8_0_f32).
.macro MMI_F32_PROLOGUE
    s_load_b512        s[16:31], s[0:1], 0x0  scope:SCOPE_CU
    s_load_b256        s[32:39], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0

    v_lshrrev_b32      v3, 5, v0
    v_readfirstlane_b32 s14, v3            ; wave_id (0..3)
    v_and_b32          v0, 31, v0          ; lane (0..31)
    s_lshl_b32         s4, ttmp9, 4
    s_lshl_b32         s14, s14, 2
    s_add_co_u32       s4, s4, s14         ; row0 = wgid_x*16 + wave_id*4
    s_cmp_ge_u32       s4, s31
    s_cbranch_scc1     done
    s_sub_co_u32       s5, s31, s4
    s_mov_b32          s49, s5             ; n_valid

    s_and_b32          s11, ttmp7, 0xffff  ; e (slot)
    s_lshr_b32         s12, ttmp7, 16      ; t (tok)
    MM_VEC_ADD64_MUL   s22, s23, s11, s32, s14, s15
    MM_VEC_ADD64_MUL   s22, s23, s12, s33, s14, s15
    s_load_b32         s13, s[22:23], 0x0 scope:SCOPE_CU
    MM_VEC_ADD64_MUL   s20, s21, s11, s29, s14, s15
    MM_VEC_ADD64_MUL   s20, s21, s12, s30, s14, s15
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s20, s20, s14
    s_add_co_ci_u32    s21, s21, 0
    s_wait_kmcnt       0
    s_cmp_lt_i32       s13, 0
    s_cbranch_scc1     zero_out

    s_mov_b32          s50, 0x3f800000     ; 1.0f default
    s_or_b32           s14, s34, s35
    s_cmp_eq_u32       s14, 0
    s_cbranch_scc1     scale_done
    MM_VEC_ADD64_MUL   s34, s35, s11, s36, s14, s15
    MM_VEC_ADD64_MUL   s34, s35, s12, s37, s14, s15
    s_load_b32         s50, s[34:35], 0x0 scope:SCOPE_CU
scale_done:

    MM_VEC_ADD64_MUL   s16, s17, s4,  s25, s14, s15
    MM_VEC_ADD64_MUL   s16, s17, s13, s26, s14, s15
    s_cmp_ge_u32       s5, 2
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s6, s16, s14
    s_add_co_ci_u32    s7, s17, 0
    s_cmp_ge_u32       s5, 3
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s44, s6, s14
    s_add_co_ci_u32    s45, s7, 0
    s_cmp_ge_u32       s5, 4
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s46, s44, s14
    s_add_co_ci_u32    s47, s45, 0

    MM_VEC_ADD64_MUL   s18, s19, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s18, s19, s12, s28, s14, s15
    s_wait_kmcnt       0

    s_mov_b32          s40, 0x42fe0000     ; 127.0f
    s_mov_b32          s41, 0x3c010204     ; 1.0f / 127.0f
    s_mov_b32          s42, 0x00000400     ; perm lo2
    s_mov_b32          s43, 0x05040100     ; perm pack4
    s_mov_b32          s51, 0x01010101     ; sum16 ones
.endm

; Load 16 FP32 elements of X into v[24:39].
.macro MMI_F32_LOAD_X
.for i, 0, 4
    global_load_b128   v[$(24+i*4):$(27+i*4)], v3, s[18:19] offset:$(i*16) th:TH_LOAD_HT scope:SCOPE_CU
.endfor
.endm

; On-the-fly quantize 16 FP32 values in v[24:39] -> int8x4 v[10:13], dx in v14.
; sum_mode: 0 = none (q8_0), 1 = float sum16 (q5_k), 2 = 32*sum16 i32 (q6_k), 3 = 16*sum16 i32 (q5_0).
.macro MMI_F32_QUANT16 sum_mode
    v_max3_num_f32     v40, |v24|, |v25|, |v26|
    v_max3_num_f32     v41, |v27|, |v28|, |v29|
    v_max3_num_f32     v42, |v30|, |v31|, |v32|
    v_max3_num_f32     v43, |v33|, |v34|, |v35|
    v_max3_num_f32     v44, |v36|, |v37|, |v38|
    v_max3_num_f32     v40, v40, v41, v42
    v_max3_num_f32     v41, v43, v44, |v39|
    v_max_num_f32      v40, v40, v41
    v_mul_f32          v14, s41, v40
    v_rcp_f32          v41, v40
    v_mul_f32          v41, s40, v41
    v_cmp_lt_f32       vcc_lo, 0, v40
    v_cndmask_b32      v41, 0, v41, vcc_lo
.for i, 0, 4
    v_mul_f32          v42, v$(24+i*4), v41
    v_mul_f32          v43, v$(25+i*4), v41
    v_mul_f32          v44, v$(26+i*4), v41
    v_mul_f32          v45, v$(27+i*4), v41
    v_med3_num_f32     v42, v42, -s40, s40
    v_med3_num_f32     v43, v43, -s40, s40
    v_med3_num_f32     v44, v44, -s40, s40
    v_med3_num_f32     v45, v45, -s40, s40
    v_rndne_f32        v42, v42
    v_rndne_f32        v43, v43
    v_rndne_f32        v44, v44
    v_rndne_f32        v45, v45
    v_cvt_i32_f32      v42, v42
    v_cvt_i32_f32      v43, v43
    v_cvt_i32_f32      v44, v44
    v_cvt_i32_f32      v45, v45
    v_perm_b32         v42, v43, v42, s42
    v_perm_b32         v44, v45, v44, s42
    v_perm_b32         v$(10+i), v44, v42, s43
.endfor
.if \sum_mode > 0
    v_dot4_i32_i8      v15, v10, s51, 0
    v_dot4_i32_i8      v15, v11, s51, v15
    v_dot4_i32_i8      v15, v12, s51, v15
    v_dot4_i32_i8      v15, v13, s51, v15
.if \sum_mode == 1
    v_cvt_f32_i32      v15, v15
.elseif \sum_mode == 2
    v_lshlrev_b32      v15, 5, v15
.elseif \sum_mode == 3
    v_lshlrev_b32      v15, 4, v15
.endif
.endif
.endm

; Step 4 row pointers (s[16:17], s[6:7], s[44:45], s[46:47]) + ptr_b (s[18:19]) + optional tail handling.
.macro MMI_F32_LOOP_STEP a_step, b_step, has_tail=0
.if \has_tail
    s_cmp_lg_u32       s53, 0
    s_cbranch_scc1     tail_restore
.endif
    MM_VEC_STEP64      s16, s17, \a_step
    MM_VEC_STEP64      s6,  s7,  \a_step
    MM_VEC_STEP64      s44, s45, \a_step
    MM_VEC_STEP64      s46, s47, \a_step
    MM_VEC_STEP64      s18, s19, \b_step
    s_sub_co_u32       s33, s33, 1
    s_cmp_gt_u32       s33, 0
    s_cbranch_scc1     k_loop
.if \has_tail
do_tail:
    s_cmp_eq_u32       s52, 0
    s_cbranch_scc1     reduce
    s_mov_b32          s53, 1
    v_cmp_gt_u32       vcc_lo, s52, v0
    s_and_saveexec_b32 s54, vcc_lo
    s_branch           k_loop
tail_restore:
    s_mov_b32          exec_lo, s54
.endif
.endm

; Shared epilogue for Direct-F32 4-Wave/WG MUL_MAT_ID kernels (reduce + scale + guarded store + zero_out).
.macro MMI_F32_EPILOGUE
reduce:
    s_mov_b32          s34, 0x76543210
    s_mov_b32          s35, 0xfedcba98
.for r, 6, 10
    v_add_f32_dpp      v$(r), v$(r), v$(r) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(r), v$(r), v$(r) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(r), v$(r), v$(r) row_xmask:4
    v_add_f32_dpp      v$(r), v$(r), v$(r) row_xmask:8
    v_permlanex16_b32  v10, v$(r), s34, s35
    v_add_f32          v$(r), v$(r), v10
    v_mul_f32          v$(r), s50, v$(r)
.endfor
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    v_mov_b32          v10, 0
    global_store_b32   v10, v6, s[20:21] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     store_done
    global_store_b32   v10, v7, s[20:21] offset:4 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     store_done
    global_store_b32   v10, v8, s[20:21] offset:8 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     store_done
    global_store_b32   v10, v9, s[20:21] offset:12 scope:SCOPE_CU
store_done:
    s_mov_b32          exec_lo, s14
    s_wait_storecnt    0
    s_endpgm

zero_out:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    v_mov_b32          v10, 0
    v_mov_b32          v11, 0
    global_store_b32   v10, v11, s[20:21] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     zero_done
    global_store_b32   v10, v11, s[20:21] offset:4 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     zero_done
    global_store_b32   v10, v11, s[20:21] offset:8 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     zero_done
    global_store_b32   v10, v11, s[20:21] offset:12 scope:SCOPE_CU
zero_done:
    s_mov_b32          exec_lo, s14
    s_wait_storecnt    0
done:
    s_endpgm
.endm

; Shared Q5_K 16-lane/sb single-row compute body (used by both q5_k_f32_k512 and q5_k_q8_1_k512).
.macro MMI_Q5K_ROW hdr0, hdr1, hdr2, hdr3, qh0, qh1, qh2, qh3, qs0, qs1, qs2, qs3, s_nib, s_qh, acc
    v_lshrrev_b32      v41, v49, \qs0
    v_and_b32          v41, \s_nib, v41
    v_lshrrev_b32      v42, v2,  \qh0
    v_and_b32          v42, \s_qh, v42
    v_lshl_or_b32      v41, v42, 4, v41
    v_dot4_i32_i8      v40, v41, v10, 0
    v_lshrrev_b32      v41, v49, \qs1
    v_and_b32          v41, \s_nib, v41
    v_lshrrev_b32      v42, v2,  \qh1
    v_and_b32          v42, \s_qh, v42
    v_lshl_or_b32      v41, v42, 4, v41
    v_dot4_i32_i8      v40, v41, v11, v40
    v_lshrrev_b32      v41, v49, \qs2
    v_and_b32          v41, \s_nib, v41
    v_lshrrev_b32      v42, v2,  \qh2
    v_and_b32          v42, \s_qh, v42
    v_lshl_or_b32      v41, v42, 4, v41
    v_dot4_i32_i8      v40, v41, v12, v40
    v_lshrrev_b32      v41, v49, \qs3
    v_and_b32          v41, \s_nib, v41
    v_lshrrev_b32      v42, v2,  \qh3
    v_and_b32          v42, \s_qh, v42
    v_lshl_or_b32      v41, v42, 4, v41
    v_dot4_i32_i8      v40, v41, v13, v40
    v_cvt_f32_f16      v41, \hdr0
    v_lshrrev_b32      v42, 16, \hdr0
    v_cvt_f32_f16      v42, v42
    v_bfe_u32          v43, \hdr1, v51, 6
    v_bfe_u32          v44, \hdr2, v51, 6
    v_bfe_u32          v45, \hdr3, v51, 4
    v_bfe_u32          v46, \hdr1, v53, 2
    v_lshl_or_b32      v45, v46, 4, v45
    v_bfe_u32          v46, \hdr3, v52, 4
    v_bfe_u32          v47, \hdr2, v53, 2
    v_lshl_or_b32      v46, v47, 4, v46
    v_cmp_le_u32       vcc_lo, 4, v2
    v_cndmask_b32      v43, v43, v45, vcc_lo
    v_cndmask_b32      v44, v44, v46, vcc_lo
    v_cvt_f32_u32      v43, v43
    v_cvt_f32_u32      v44, v44
    v_mul_f32          v41, v41, v43
    v_mul_f32          v42, v42, v44
    v_cvt_f32_i32      v40, v40
    v_mul_f32          v40, v40, v41
    v_fma_f32          v40, -v42, v15, v40
    v_fma_f32          \acc, v40, v14, \acc
.endm

; Shared prologue for K512 Q8_1 MUL_MAT_ID kernels (q5_k_q8_1_k512, q6_k_q8_1_k512).
.macro MMI_K512_Q8_1_PROLOGUE row_wg_sh, row_w_sh, clamp_rows
    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_load_b128        s[40:43], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0

    v_lshrrev_b32      v3, 5, v0
    v_readfirstlane_b32 s14, v3
    v_and_b32          v0, 31, v0

    s_lshl_b32         s4, ttmp9, \row_wg_sh
    s_lshl_b32         s14, s14, \row_w_sh
    s_add_co_u32       s4, s4, s14
    s_cmp_ge_u32       s4, s30
    s_cbranch_scc1     done
.if \clamp_rows
    s_sub_co_u32       s5, s30, s4
    s_mov_b32          s49, s5
.endif

    s_and_b32          s11, ttmp7, 0xffff
    s_lshr_b32         s12, ttmp7, 16
    MM_VEC_ADD64_MUL   s40, s41, s11, s29, s14, s15
    MM_VEC_ADD64_MUL   s40, s41, s12, s42, s14, s15
    s_load_b32         s13, s[40:41], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    s_cmp_lt_i32       s13, 0
    s_cbranch_scc1     zero_out

    MM_VEC_ADD64_MUL   s16, s17, s4,  s25, s14, s15
    MM_VEC_ADD64_MUL   s16, s17, s13, s26, s14, s15
.if \clamp_rows
    s_cmp_ge_u32       s5, 2
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s6, s16, s14
    s_add_co_ci_u32    s7, s17, 0
    s_cmp_ge_u32       s5, 3
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s44, s6, s14
    s_add_co_ci_u32    s45, s7, 0
    s_cmp_ge_u32       s5, 4
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s46, s44, s14
    s_add_co_ci_u32    s47, s45, 0
.else
    s_add_co_u32       s6, s16, s25
    s_add_co_ci_u32    s7, s17, 0
    s_add_co_u32       s44, s6, s25
    s_add_co_ci_u32    s45, s7, 0
    s_add_co_u32       s46, s44, s25
    s_add_co_ci_u32    s47, s45, 0
.endif

    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s31
    v_readfirstlane_b32 s8, v4
    s_cmp_eq_u32       s43, 0
    s_cbranch_scc1     q8_col_done
    s_add_co_u32       s8, s8, s11
q8_col_done:
    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s24
    v_mul_hi_u32       v5, v3, s24
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s18, s18, s14
    s_add_co_ci_u32    s19, s19, s15
    s_lshr_b32         s9, s24, 2
    v_mul_lo_u32       v4, v3, s9
    v_mul_hi_u32       v5, v3, s9
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s20, s20, s14
    s_add_co_ci_u32    s21, s21, s15

    MM_VEC_ADD64_MUL   s22, s23, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s22, s23, s12, s28, s14, s15
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s22, s22, s14
    s_add_co_ci_u32    s23, s23, 0
.endm

.macro MMI_K512_Q8_1_ZERO_OUT r0, r1, r2, r3
zero_out:
    MM_VEC_ADD64_MUL   s22, s23, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s22, s23, s12, s28, s14, s15
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s22, s22, s14
    s_add_co_ci_u32    s23, s23, 0
    v_mov_b32          \r0, 0
    v_mov_b32          \r1, 0
    v_mov_b32          \r2, 0
    v_mov_b32          \r3, 0
    s_branch           store_out
.endm
