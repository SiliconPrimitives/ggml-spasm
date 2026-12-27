; Shared macros and templates for RDNA4 (gfx1201) 2D-batched SET_ROWS kernels.
.once

.macro _SR_ADD_STRIDE idx_v, nb_s, ptr_lo, ptr_hi
    v_mul_lo_u32       v3, \idx_v, \nb_s
    v_mul_hi_u32       v4, \idx_v, \nb_s
    v_readfirstlane_b32 s20, v3
    v_readfirstlane_b32 s21, v4
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, s20
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, s21
.endm

.macro SET_ROWS_PROLOGUE i2_v=22
.include "arch/ops.inc"
.wg_dims 2

    s_load_b128        s[4:7], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    s_load_b128        s[8:11], s[0:1], 0x10 $(ARCH_SCOPE_CU)
    s_load_b128        s[12:15], s[0:1], 0x20 $(ARCH_SCOPE_CU)
    s_load_b32         s16, s[0:1], 0x30 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    ARCH_WGID_Y        s19  ; i2

    ; Load row_dst_idx = *(u32*)(ptr_idx + row_src * idx_nb0 + i2 * idx_nb1)
    s_mul_i32          s20, $(ARCH_WGID_X), s13
    s_mul_i32          s21, s19, s16
    ARCH_S_ADD_U32       s20, s20, s21
    v_mov_b32          v1, s20
    global_load_b32    v2, v1, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0

    ; ptr_src += row_src * src_nb1 + i2 * src_nb2
    v_mov_b32          v5, $(ARCH_WGID_X)
    _SR_ADD_STRIDE     v5, s11, s4, s5
    v_mov_b32          v$(\i2_v), s19
    _SR_ADD_STRIDE     v$(\i2_v), s14, s4, s5

    ; ptr_dst += row_dst_idx * dst_nb1 + i2 * dst_nb2
    _SR_ADD_STRIDE     v2, s12, s8, s9
    _SR_ADD_STRIDE     v$(\i2_v), s15, s8, s9
.endm

.macro SET_ROWS_SCALAR_LOOP_BEGIN has_dst16=0
    s_mov_b32          s17, 0
copy_loop:
    v_add_nc_u32       v6, s17, v0
    v_cmp_gt_u32       vcc_lo, s10, v6
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz    copy_skip
    v_lshlrev_b32      v7, 2, v6
.if $(\has_dst16)
    v_lshlrev_b32      v9, 1, v6
.endif
    global_load_b32    v8, v7, s[4:5] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.endm

.macro SET_ROWS_SCALAR_LOOP_END store_op, dst_off_v
    \store_op          \dst_off_v, v8, s[8:9] $(ARCH_SCOPE_CU)
copy_skip:
    s_mov_b32          exec_lo, s18
    ARCH_S_ADD_U32       s17, s17, 32
    s_cmp_lt_u32       s17, s10
    s_cbranch_scc1     copy_loop

    ARCH_WAIT_STORE    0
    s_endpgm
.endm

.macro _SR_ABS_ARGMAX_DPP_STEP dpp_ctrl
    v_mov_b32_dpp      v11, v10 \dpp_ctrl
    v_mov_b32_dpp      v13, v12 \dpp_ctrl
    v_mov_b32_dpp      v15, v14 \dpp_ctrl
    v_cmp_lt_f32       vcc_lo, v10, v11
    s_mov_b32          s23, vcc_lo
    v_cmp_eq_f32       vcc_lo, v10, v11
    s_mov_b32          s27, vcc_lo
    v_cmp_lt_u32       vcc_lo, v15, v14
    s_and_b32          s27, s27, vcc_lo
    s_or_b32           vcc_lo, s23, s27
    v_cndmask_b32      v10, v10, v11, vcc_lo
    v_cndmask_b32      v12, v12, v13, vcc_lo
    v_cndmask_b32      v14, v14, v15, vcc_lo
.endm

; Unified 2D-batched SET_ROWS F32 -> {Q4_0, Q4_1, Q5_0, Q5_1} (16 lanes/blk, 2 blks/iter).
.macro SET_ROWS_F32_Q45_KERNEL has_min, has_qh, blk_bytes, qs_off, s24_val, s25_val, s26_val
    SET_ROWS_PROLOGUE  i2_v=22

    s_lshr_b32         s22, s10, 5         ; n_blks = ne00 / 32
    v_lshrrev_b32      v1, 4, v0           ; local_blk (0..1)
    v_and_b32          v2, 15, v0          ; sub (0..15)
    v_lshlrev_b32      v23, 2, v2          ; sub * 4
    v_add_nc_u32       v24, $(\qs_off), v2 ; qs_off + sub
    s_mov_b32          s24, \s24_val
    s_mov_b32          s25, \s25_val
    s_mov_b32          s26, \s26_val
    s_mov_b32          s17, 0              ; blk_base
blk_loop:
    v_add_nc_u32       v3, s17, v1         ; blk = blk_base + local_blk
    v_cmp_gt_u32       vcc_lo, s22, v3     ; blk < n_blks
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz    blk_skip

    v_lshlrev_b32      v4, 7, v3           ; blk * 128
    v_add_nc_u32       v4, v4, v23         ; blk * 128 + sub * 4
    global_load_b32    v8, v4, s[4:5] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v9, v4, s[4:5] offset:64 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.if $(\has_min)
    ARCH_V_MIN_F32      v10, v8, v9
    ARCH_V_MAX_F32      v12, v8, v9
    ARCH_V_MIN_F32_DPP v10, v10, v10, quad_perm:[1,0,3,2]
    ARCH_V_MAX_F32_DPP v12, v12, v12, quad_perm:[1,0,3,2]
    ARCH_V_MIN_F32_DPP v10, v10, v10, quad_perm:[2,3,0,1]
    ARCH_V_MAX_F32_DPP v12, v12, v12, quad_perm:[2,3,0,1]
    ARCH_V_MIN_F32_DPP v10, v10, v10, row_xmask:4
    ARCH_V_MAX_F32_DPP v12, v12, v12, row_xmask:4
    ARCH_V_MIN_F32_DPP v10, v10, v10, row_xmask:8
    ARCH_V_MAX_F32_DPP v12, v12, v12, row_xmask:8
    v_sub_f32          v14, v12, v10       ; max - min
    v_mul_f32          v15, s24, v14       ; approx d
    v_fma_f32          v17, -s26, v15, v14 ; rem
    v_fma_f32          v15, v17, s24, v15  ; refined d
    v_cvt_f16_f32      v20, v15            ; d_f16
    v_cvt_f16_f32      v21, v10            ; m_f16
.else
    v_and_b32          v10, 0x7fffffff, v8
    v_and_b32          v11, 0x7fffffff, v9
    v_add_nc_u32       v15, 16, v2
    v_cmp_lt_f32       vcc_lo, v10, v11
    v_cndmask_b32      v12, v8, v9, vcc_lo
    v_cndmask_b32      v10, v10, v11, vcc_lo
    v_cndmask_b32      v14, v2, v15, vcc_lo
    _SR_ABS_ARGMAX_DPP_STEP quad_perm:[1,0,3,2]
    _SR_ABS_ARGMAX_DPP_STEP quad_perm:[2,3,0,1]
    _SR_ABS_ARGMAX_DPP_STEP row_xmask:4
    _SR_ABS_ARGMAX_DPP_STEP row_xmask:8
    v_mul_f32          v15, s24, v12       ; d = max / -8 or -16
    v_cvt_f16_f32      v20, v15            ; d_f16
.endif
    v_rcp_f32          v16, v15
    v_fma_f32          v17, -v15, v16, 1.0
    v_fma_f32          v16, v16, v17, v16  ; IEEE 1/d
    v_mov_b32          v17, 0
    v_cmp_lg_f32       vcc_lo, 0, v15
    v_cndmask_b32      v16, v17, v16, vcc_lo
.if $(\has_min)
    v_sub_f32          v8, v8, v10
    v_sub_f32          v9, v9, v10
.endif
    v_mul_f32          v8, v8, v16
    v_mul_f32          v9, v9, v16
    v_add_f32          v8, s25, v8
    v_add_f32          v9, s25, v9
    ARCH_V_MAX_F32      v8, 0, v8
    ARCH_V_MIN_F32      v8, s26, v8
    ARCH_V_MAX_F32      v9, 0, v9
    ARCH_V_MIN_F32      v9, s26, v9
    v_cvt_u32_f32      v8, v8
    v_cvt_u32_f32      v9, v9
    v_mul_lo_u32       v17, v3, $(\blk_bytes)
    v_add_nc_u32       v18, v17, v24
    v_and_b32          v19, 15, v8
    v_and_b32          v25, 15, v9
    v_lshl_or_b32      v19, v25, 4, v19
    global_store_b8    v18, v19, s[8:9] $(ARCH_SCOPE_CU)
.if $(\has_qh)
    v_lshrrev_b32      v8, 4, v8
    v_lshrrev_b32      v9, 4, v9
    v_lshlrev_b32      v8, v2, v8
    v_add_nc_u32       v25, 16, v2
    v_lshlrev_b32      v9, v25, v9
    v_or_b32           v26, v8, v9
    v_or_b32_dpp       v26, v26, v26 quad_perm:[1,0,3,2]
    v_or_b32_dpp       v26, v26, v26 quad_perm:[2,3,0,1]
    v_or_b32_dpp       v26, v26, v26 row_xmask:4
    v_or_b32_dpp       v26, v26, v26 row_xmask:8
.endif
    v_cmp_eq_u32       vcc_lo, 0, v2
    s_and_saveexec_b32 s23, vcc_lo
    global_store_b16   v17, v20, s[8:9] offset:0 $(ARCH_SCOPE_CU)
.if $(\has_min)
    global_store_b16   v17, v21, s[8:9] offset:2 $(ARCH_SCOPE_CU)
.endif
.if $(\has_qh)
    global_store_b32   v17, v26, s[8:9] offset:$(\has_min ? 4 : 2) $(ARCH_SCOPE_CU)
.endif
    s_mov_b32          exec_lo, s23

blk_skip:
    s_mov_b32          exec_lo, s18
    ARCH_S_ADD_U32       s17, s17, 2
    s_cmp_lt_u32       s17, s22
    s_cbranch_scc1     blk_loop

    ARCH_WAIT_STORE    0
    s_endpgm
.endm
