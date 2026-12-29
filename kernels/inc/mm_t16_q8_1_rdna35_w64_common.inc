; Shared macros for RDNA 3.5 / RDNA 4 Wave64 T16 (16-row repacked) x Q8_1 -> F32 kernels
.ifndef ARCH_IS_RDNA35
.include "arch/ops.inc"
.endif

.macro T16_PRECOMPUTE_COL_PTRS
    ARCH_S_ADD_U32          s52, s18, s24
    ARCH_S_ADDC_U32         s53, s19, 0
    ARCH_S_ADD_U32          s54, s52, s24
    ARCH_S_ADDC_U32         s55, s53, 0
    ARCH_S_ADD_U32          s56, s54, s24
    ARCH_S_ADDC_U32         s57, s55, 0
    ARCH_S_ADD_U32          s58, s20, s9
    ARCH_S_ADDC_U32         s59, s21, 0
    ARCH_S_ADD_U32          s60, s58, s9
    ARCH_S_ADDC_U32         s61, s59, 0
    ARCH_S_ADD_U32          s62, s60, s9
    ARCH_S_ADDC_U32         s63, s61, 0
.endm

.macro T16_PROLOGUE_4COL precompute_cols=1, is_r4=0
    s_mov_b32          s36, $(ARCH_WGID_X)
    ARCH_WGID_YZ       s37, s38
    s_load_b512        s[16:31], s[0:1], 0x0
    ARCH_WAIT_KM       0
  .if \is_r4
    s_lshl_b32         s32, s36, 2
    s_cmp_ge_u32       s32, s30
  .else
    s_lshl_b32         s36, s36, 4
    s_cmp_ge_u32       s36, s30
  .endif
    s_cbranch_scc1     done
    s_lshl_b32         s37, s37, 2
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done
    ARCH_S_SUB_U32          s50, s31, s37
    s_min_u32          s50, s50, 4
  .if \is_r4
    s_and_b32          s33, s32, 12
    s_and_b32          s36, s32, -16
  .endif
    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s39, s38, s29
head_a_done:
    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    ARCH_S_ADD_U32          s16, s16, s14
    ARCH_S_ADDC_U32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    ARCH_S_ADD_U32          s16, s16, s14
    ARCH_S_ADDC_U32         s17, s17, s15
  .if \is_r4
    ARCH_S_ADD_U32          s34, s16, 4352
    ARCH_S_ADDC_U32         s35, s17, 0
  .endif
    s_mul_i32          s8,  s38, s31
    ARCH_S_ADD_U32          s8,  s8,  s37
    s_mul_i32          s14, s8,  s24
    s_mul_hi_u32       s15, s8,  s24
    ARCH_S_ADD_U32          s18, s18, s14
    ARCH_S_ADDC_U32         s19, s19, s15
    s_lshr_b32         s9,  s24, 2
    s_mul_i32          s14, s8,  s9
    s_mul_hi_u32       s15, s8,  s9
    ARCH_S_ADD_U32          s20, s20, s14
    ARCH_S_ADDC_U32         s21, s21, s15
  .if \precompute_cols
    T16_PRECOMPUTE_COL_PTRS
  .endif
    s_mul_i32          s14, s37, s27
    s_mul_hi_u32       s15, s37, s27
    ARCH_S_ADD_U32          s22, s22, s14
    ARCH_S_ADDC_U32         s23, s23, s15
    s_mul_i32          s14, s38, s28
    s_mul_hi_u32       s15, s38, s28
    ARCH_S_ADD_U32          s22, s22, s14
    ARCH_S_ADDC_U32         s23, s23, s15
  .if \is_r4
    s_lshl_b32         s14, s32, 2
  .else
    s_lshl_b32         s14, s36, 2
  .endif
    ARCH_S_ADD_U32          s22, s22, s14
    ARCH_S_ADDC_U32         s23, s23, 0
.endm

.macro T16_ADVANCE_COL_PTRS nc, qs_step, ds_step
    ARCH_S_ADD_U32          s18, s18, \qs_step
    ARCH_S_ADDC_U32         s19, s19, 0
    ARCH_S_ADD_U32          s20, s20, \ds_step
    ARCH_S_ADDC_U32         s21, s21, 0
  .if \nc >= 2
    ARCH_S_ADD_U32          s52, s52, \qs_step
    ARCH_S_ADDC_U32         s53, s53, 0
    ARCH_S_ADD_U32          s58, s58, \ds_step
    ARCH_S_ADDC_U32         s59, s59, 0
  .endif
  .if \nc >= 3
    ARCH_S_ADD_U32          s54, s54, \qs_step
    ARCH_S_ADDC_U32         s55, s55, 0
    ARCH_S_ADD_U32          s60, s60, \ds_step
    ARCH_S_ADDC_U32         s61, s61, 0
  .endif
  .if \nc >= 4
    ARCH_S_ADD_U32          s56, s56, \qs_step
    ARCH_S_ADDC_U32         s57, s57, 0
    ARCH_S_ADD_U32          s62, s62, \ds_step
    ARCH_S_ADDC_U32         s63, s63, 0
  .endif
.endm

.macro T16_REDUCE_STORE_4COL lane_reg=v40, check_n1=1, is_r4=0
reduce_store:
  .if \is_r4
    .for _c, 0, 4
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) row_shr:4
    .endfor
    .for _c, 0, 4
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) row_shr:8
    .endfor
  .endif
    v_xor_b32          v10, 16, \lane_reg
    v_lshlrev_b32      v10, 2,  v10
    .for _c, 0, 4
    ds_bpermute_b32    v$(12 + _c), v10, v$(_c)
    .endfor
    ARCH_WAIT_DS       0
    .for _c, 0, 4
    v_add_f32          v$(_c), v$(_c), v$(12 + _c)
    .endfor
    .for _c, 0, 4
    v_permlane64_b32   v$(12 + _c), v$(_c)
    .endfor
    .for _c, 0, 4
    v_add_f32          v$(_c), v$(_c), v$(12 + _c)
    .endfor
  .if \is_r4
    s_mov_b32          exec_lo, 0x0000f000
    s_mov_b32          exec_hi, 0
    v_and_b32          v10, 3, \lane_reg
    v_lshlrev_b32      v10, 2, v10
  .else
    s_mov_b32          exec_lo, 0x0000ffff
    s_mov_b32          exec_hi, 0
    v_lshlrev_b32      v10, 2, \lane_reg
  .endif
    global_store_b32   v10, v0, s[22:23], offset:0
  .if \check_n1
    s_cmp_ge_u32       1, s50
    s_cbranch_scc1     store_done
  .endif
    ARCH_S_ADD_U32          s22, s22, s27
    ARCH_S_ADDC_U32         s23, s23, 0
    global_store_b32   v10, v1, s[22:23], offset:0
    s_cmp_ge_u32       2, s50
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32          s22, s22, s27
    ARCH_S_ADDC_U32         s23, s23, 0
    global_store_b32   v10, v2, s[22:23], offset:0
    s_cmp_ge_u32       3, s50
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32          s22, s22, s27
    ARCH_S_ADDC_U32         s23, s23, 0
    global_store_b32   v10, v3, s[22:23], offset:0
store_done:
    s_mov_b64          exec, -1
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm

; Shared 4x v_dot4_i32_i8 helper
.macro T16_DOT4_4 dst, w_base, x_base, init_zero=1
  .if \init_zero
    v_dot4_i32_i8      \dst, v$(\w_base),     v$(\x_base),     0
  .else
    v_dot4_i32_i8      \dst, v$(\w_base),     v$(\x_base),     \dst
  .endif
    v_dot4_i32_i8      \dst, v$(\w_base + 1), v$(\x_base + 1), \dst
    v_dot4_i32_i8      \dst, v$(\w_base + 2), v$(\x_base + 2), \dst
    v_dot4_i32_i8      \dst, v$(\w_base + 3), v$(\x_base + 3), \dst
.endm

; Shared Q4_K_T16 & Q5_K_T16 scale/min header unpack (v[16:19] -> v[43:50])
.macro T16_Q45K_UNPACK_SCALES
    v_cvt_f32_f16      v41, v16
    v_lshrrev_b32      v15, 16, v16
    v_cvt_f32_f16      v42, v15
    v_xor_b32          v42, 0x80000000, v42
    v_lshrrev_b32      v17, v8, v17
    v_lshrrev_b32      v18, v8, v18
    v_lshrrev_b32      v19, v8, v19
    v_bfe_u32          v10, v17, 0, 6
    v_bfe_u32          v11, v17, 8, 6
    v_bfe_u32          v12, v18, 0, 6
    v_bfe_u32          v13, v18, 8, 6
    v_cvt_f32_u32      v10, v10
    v_cvt_f32_u32      v11, v11
    v_cvt_f32_u32      v12, v12
    v_cvt_f32_u32      v13, v13
    v_mul_f32          v43, v41, v10
    v_mul_f32          v44, v41, v11
    v_mul_f32          v45, v42, v12
    v_mul_f32          v46, v42, v13
    v_bfe_u32          v10, v19, 0, 4
    v_bfe_u32          v14, v17, 6, 2
    v_lshl_or_b32      v10, v14, 4, v10
    v_bfe_u32          v11, v19, 8, 4
    v_bfe_u32          v14, v17, 14, 2
    v_lshl_or_b32      v11, v14, 4, v11
    v_bfe_u32          v12, v19, 4, 4
    v_bfe_u32          v14, v18, 6, 2
    v_lshl_or_b32      v12, v14, 4, v12
    v_bfe_u32          v13, v19, 12, 4
    v_bfe_u32          v14, v18, 14, 2
    v_lshl_or_b32      v13, v14, 4, v13
    v_cvt_f32_u32      v10, v10
    v_cvt_f32_u32      v11, v11
    v_cvt_f32_u32      v12, v12
    v_cvt_f32_u32      v13, v13
    v_mul_f32          v47, v41, v10
    v_mul_f32          v48, v41, v11
    v_mul_f32          v49, v42, v12
    v_mul_f32          v50, v42, v13
.endm

; Shared Q4_K_T16 & Q5_K_T16 single-column dot (col c = 0..3)
.macro T16_Q45K_DOT_COL c, qs_s, ds_s
  .if \c > 0
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:0
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:32
    global_load_b128   v[36:39], v7, s[\ds_s:$(\ds_s + 1)], offset:0
    ARCH_WAIT_LOAD     0
  .endif
    T16_DOT4_4         v10, 52, 28
    T16_DOT4_4         v11, 56, 32
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:128
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:160
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v10, v43, v10
    v_mul_f32          v11, v44, v11
    v_bfe_i32          v12, v37, v9, 16
    v_bfe_i32          v13, v39, v9, 16
    v_cvt_f32_i32      v12, v12
    v_cvt_f32_i32      v13, v13
    v_fmac_f32         v10, v45, v12
    v_fmac_f32         v11, v46, v13
    v_fmac_f32         v\c, v36, v10
    v_fmac_f32         v\c, v38, v11
    global_load_b128   v[36:39], v7, s[\ds_s:$(\ds_s + 1)], offset:32
    ARCH_WAIT_LOAD     0
    T16_DOT4_4         v10, 20, 28
    T16_DOT4_4         v11, 24, 32
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v10, v47, v10
    v_mul_f32          v11, v48, v11
    v_bfe_i32          v12, v37, v9, 16
    v_bfe_i32          v13, v39, v9, 16
    v_cvt_f32_i32      v12, v12
    v_cvt_f32_i32      v13, v13
    v_fmac_f32         v10, v49, v12
    v_fmac_f32         v11, v50, v13
    v_fmac_f32         v\c, v36, v10
    v_fmac_f32         v\c, v38, v11
.endm

; Shared Q8_0_T16 & Q8_0_T16_R4 single-column dot
.macro T16_Q8_0_DOT_COL w_base, x_base, d_w, d_x, acc
    T16_DOT4_4         v10, \w_base, \x_base
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v11, \d_w, \d_x
    v_fmac_f32         \acc, v11, v10
.endm

; Shared Q8_0_T16 & Q8_0_T16_R4 multi-column (N=4, 3, 2) body
.macro T16_Q8_0_MULTICOL_BODY is_r4=0
  .if \is_r4
    .set _Q8_H1_QS_OFF, 256
    .set _Q8_H1_DS_OFF, 64
    .set _Q8_A_STEP,    8704
    .set _Q8_QS_STEP,   512
    .set _Q8_DS_STEP,   128
  .else
    .set _Q8_H1_QS_OFF, 64
    .set _Q8_H1_DS_OFF, 16
    .set _Q8_A_STEP,    2176
    .set _Q8_QS_STEP,   128
    .set _Q8_DS_STEP,   32
  .endif
    .for _k, 0, 3
    .set _nc, 4 - _k
entry_n$(_nc):
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc1     tail_n$(_nc)
loop_n$(_nc):
    global_load_u16    v16,      v4, s[16:17], offset:0
    global_load_b128   v[20:23], v5, s[16:17], offset:0
    global_load_b128   v[24:27], v6, s[18:19], offset:0
    global_load_b32    v9,       v7, s[20:21], offset:0
    global_load_b128   v[28:31], v6, s[52:53], offset:0
    global_load_b32    v18,      v7, s[58:59], offset:0
    .if _nc >= 3
    global_load_b128   v[32:35], v6, s[54:55], offset:0
    global_load_b32    v19,      v7, s[60:61], offset:0
    .endif
    .if _nc >= 4
    global_load_b128   v[36:39], v6, s[56:57], offset:0
    global_load_b32    v40,      v7, s[62:63], offset:0
    .endif
    .if \is_r4
    global_load_u16    v17,      v4, s[34:35], offset:0
    global_load_b128   v[44:47], v5, s[34:35], offset:0
    .else
    global_load_u16    v17,      v4, s[16:17], offset:1088
    global_load_b128   v[44:47], v5, s[16:17], offset:1088
    .endif
    .if _nc == 2
    global_load_b128   v[32:35], v6, s[18:19], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v19,      v7, s[20:21], offset:$(_Q8_H1_DS_OFF)
    global_load_b128   v[36:39], v6, s[52:53], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v40,      v7, s[58:59], offset:$(_Q8_H1_DS_OFF)
    ARCH_S_ADD_U32          s16, s16, $(_Q8_A_STEP)
    ARCH_S_ADDC_U32         s17, s17, 0
      .if \is_r4
    ARCH_S_ADD_U32          s34, s34, $(_Q8_A_STEP)
    ARCH_S_ADDC_U32         s35, s35, 0
      .endif
    T16_ADVANCE_COL_PTRS 2, $(_Q8_QS_STEP), $(_Q8_DS_STEP)
    ARCH_WAIT_LOAD     6
    v_cvt_f32_f16      v16, v16
    T16_Q8_0_DOT_COL   20, 24, v16, v9,  v0
    T16_Q8_0_DOT_COL   20, 28, v16, v18, v1
    ARCH_WAIT_LOAD     0
    v_cvt_f32_f16      v17, v17
    T16_Q8_0_DOT_COL   44, 32, v17, v19, v0
    T16_Q8_0_DOT_COL   44, 36, v17, v40, v1
    .else
    ARCH_WAIT_LOAD     2
    v_cvt_f32_f16      v16, v16
    T16_Q8_0_DOT_COL   20, 24, v16, v9,  v0
    T16_Q8_0_DOT_COL   20, 28, v16, v18, v1
    T16_Q8_0_DOT_COL   20, 32, v16, v19, v2
      .if _nc >= 4
    T16_Q8_0_DOT_COL   20, 36, v16, v40, v3
      .endif
    global_load_b128   v[24:27], v6, s[18:19], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v9,       v7, s[20:21], offset:$(_Q8_H1_DS_OFF)
    global_load_b128   v[28:31], v6, s[52:53], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v18,      v7, s[58:59], offset:$(_Q8_H1_DS_OFF)
    global_load_b128   v[32:35], v6, s[54:55], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v19,      v7, s[60:61], offset:$(_Q8_H1_DS_OFF)
      .if _nc >= 4
    global_load_b128   v[36:39], v6, s[56:57], offset:$(_Q8_H1_QS_OFF)
    global_load_b32    v40,      v7, s[62:63], offset:$(_Q8_H1_DS_OFF)
      .endif
    ARCH_S_ADD_U32          s16, s16, $(_Q8_A_STEP)
    ARCH_S_ADDC_U32         s17, s17, 0
      .if \is_r4
    ARCH_S_ADD_U32          s34, s34, $(_Q8_A_STEP)
    ARCH_S_ADDC_U32         s35, s35, 0
      .endif
    T16_ADVANCE_COL_PTRS $(_nc), $(_Q8_QS_STEP), $(_Q8_DS_STEP)
    ARCH_WAIT_LOAD     0
    v_cvt_f32_f16      v17, v17
    T16_Q8_0_DOT_COL   44, 24, v17, v9,  v0
    T16_Q8_0_DOT_COL   44, 28, v17, v18, v1
    T16_Q8_0_DOT_COL   44, 32, v17, v19, v2
      .if _nc >= 4
    T16_Q8_0_DOT_COL   44, 36, v17, v40, v3
      .endif
    .endif
    ARCH_S_SUB_U32          s42, s42, 1
    s_cmp_gt_u32       s42, 0
    s_cbranch_scc1     loop_n$(_nc)
tail_n$(_nc):
    s_cmp_eq_u32       s43, 0
    s_cbranch_scc1     reduce_store
    global_load_u16    v16,      v4, s[16:17], offset:0
    global_load_b128   v[20:23], v5, s[16:17], offset:0
    global_load_b128   v[24:27], v6, s[18:19], offset:0
    global_load_b32    v9,       v7, s[20:21], offset:0
    global_load_b128   v[28:31], v6, s[52:53], offset:0
    global_load_b32    v18,      v7, s[58:59], offset:0
    .if _nc >= 3
    global_load_b128   v[32:35], v6, s[54:55], offset:0
    global_load_b32    v19,      v7, s[60:61], offset:0
    .endif
    .if _nc >= 4
    global_load_b128   v[36:39], v6, s[56:57], offset:0
    global_load_b32    v40,      v7, s[62:63], offset:0
    .endif
    ARCH_WAIT_LOAD     0
    v_cvt_f32_f16      v16, v16
    T16_Q8_0_DOT_COL   20, 24, v16, v9,  v0
    T16_Q8_0_DOT_COL   20, 28, v16, v18, v1
    .if _nc >= 3
    T16_Q8_0_DOT_COL   20, 32, v16, v19, v2
    .endif
    .if _nc >= 4
    T16_Q8_0_DOT_COL   20, 36, v16, v40, v3
    .endif
    .if _nc > 2
    s_branch           reduce_store
    .endif
    .endfor
.endm
