; Shared macros and templates for RDNA4 (gfx1201) 3D-batched CPY kernels.
.once

.macro _CPY_ADD_STRIDE idx_s, nb_s, ptr_lo, ptr_hi
    v_mov_b32          v8, \idx_s
    v_mul_lo_u32       v9, v8, \nb_s
    v_mul_hi_u32       v10, v8, \nb_s
    v_readfirstlane_b32 s6, v9
    v_readfirstlane_b32 s7, v10
    s_add_co_u32       \ptr_lo, \ptr_lo, s6
    s_add_co_ci_u32    \ptr_hi, \ptr_hi, s7
.endm

; 3D-batched CPY prologue: loads ka_cpy into s[16:31], advances ptr_src/ptr_dst by i1, i2.
; swap_i1_wgx=0: i1 = ttmp7[15:0], i2 = ttmp7[31:16]
; swap_i1_wgx=1: i1 = ttmp9 (32-bit), blk_tile = ttmp7[15:0] -> s8, i2 = ttmp7[31:16]
.macro CPY_3D_PROLOGUE swap_i1_wgx=0
.arch gfx1201
.wg_dims 3

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

.if $(\swap_i1_wgx)
    s_mov_b32          s4, ttmp9           ; i1 (0..ne1-1, 32-bit)
    s_and_b32          s8, ttmp7, 0xffff   ; blk_tile
    s_lshr_b32         s5, ttmp7, 16       ; i2
.else
    s_and_b32          s4, ttmp7, 0xffff   ; i1
    s_lshr_b32         s5, ttmp7, 16       ; i2
.endif

    _CPY_ADD_STRIDE    s4, s23, s16, s17
    _CPY_ADD_STRIDE    s5, s25, s16, s17
    _CPY_ADD_STRIDE    s4, s24, s18, s19
    _CPY_ADD_STRIDE    s5, s26, s18, s19
.endm

; Scalar strided CPY setup: bounds check + src/dst offset + load into v4.
.macro CPY_SCALAR_LOAD load_op
    v_lshl_add_u32     v1, ttmp9, 6, v0
    v_cmp_gt_u32       vcc_lo, s20, v1
    s_and_saveexec_b32 s8, vcc_lo
    s_cbranch_execz    done

    v_mul_lo_u32       v2, v1, s21
    v_mul_lo_u32       v3, v1, s22
    \load_op           v4, v2, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
.endm

; Scalar strided CPY store + epilogue.
.macro CPY_SCALAR_STORE_END store_op
    \store_op          v3, v4, s[18:19] scope:SCOPE_CU
    s_wait_storecnt    0

done:
    s_endpgm
.endm

; RNE F32 -> BF16 (NaN-preserving) in v4 (clobbers v5..v7).
.macro CPY_CVT_F32_TO_BF16_RNE
    v_lshrrev_b32      v5, 16, v4
    v_and_b32          v6, 1, v5
    v_add_nc_u32       v6, 0x7fff, v6
    v_add_nc_u32       v6, v4, v6
    v_lshrrev_b32      v6, 16, v6
    v_and_b32          v7, 0x7fffffff, v4
    v_cmp_lt_u32       vcc_lo, 0x7f800000, v7
    v_or_b32           v5, 0x0040, v5
    v_cndmask_b32      v4, v6, v5, vcc_lo
.endm

; Block-quantized CPY thread setup.
; lanes_shift=4 (16 lanes/blk, 4 blks/WG) or lanes_shift=2 (4 lanes/blk, 16 blks/WG).
.macro CPY_BLK_SETUP lanes_shift, swap_i1_wgx=0
.if $(\lanes_shift) == 4
    s_lshl_b32         s8, ttmp9, 2
    v_lshrrev_b32      v1, 4, v0           ; local_blk (0..3)
    v_add_nc_u32       v1, s8, v1          ; blk
    v_and_b32          v2, 15, v0          ; sub (0..15)
.else
.if $(\swap_i1_wgx)
    s_lshl_b32         s8, s8, 4
.else
    s_lshl_b32         s8, ttmp9, 4
.endif
    v_lshrrev_b32      v1, 2, v0
    v_add_nc_u32       v1, s8, v1          ; blk
    v_and_b32          v2, 3, v0           ; sub (0..3)
.endif
    v_cmp_gt_u32       vcc_lo, s20, v1     ; blk < n_blks
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz    done
.endm

; One DPP step of 16-lane signed abs-argmax reduction with lowest-index tie-break.
.macro _CPY_ABS_ARGMAX_DPP_STEP dpp_ctrl
    v_mov_b32_dpp      v11, v10 \dpp_ctrl
    v_mov_b32_dpp      v13, v12 \dpp_ctrl
    v_mov_b32_dpp      v15, v14 \dpp_ctrl
    v_cmp_lt_f32       vcc_lo, v10, v11
    s_mov_b32          s28, vcc_lo
    v_cmp_eq_f32       vcc_lo, v10, v11
    s_mov_b32          s27, vcc_lo
    v_cmp_lt_u32       vcc_lo, v15, v14
    s_and_b32          s27, s27, vcc_lo
    s_or_b32           vcc_lo, s28, s27
    v_cndmask_b32      v10, v10, v11, vcc_lo
    v_cndmask_b32      v12, v12, v13, vcc_lo
    v_cndmask_b32      v14, v14, v15, vcc_lo
.endm

; Unified 3D-batched F32 -> {Q4_0, Q4_1, Q5_0, Q5_1} quantizer (16 lanes/blk, 4 blks/WG).
.macro CPY_F32_Q45_QUANT_KERNEL has_min, has_qh, blk_bytes, qs_off, s29_val, s30_val, s31_val
    CPY_3D_PROLOGUE
    CPY_BLK_SETUP      4

    v_lshlrev_b32      v3, 7, v1           ; blk * 128
    v_lshlrev_b32      v4, 2, v2           ; sub * 4
    v_add_nc_u32       v3, v3, v4
    global_load_b32    v8, v3, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b32    v9, v3, s[16:17] offset:64 scope:SCOPE_CU
    s_wait_loadcnt     0
.if $(\has_min)
    v_min_num_f32      v10, v8, v9
    v_max_num_f32      v12, v8, v9
    v_min_num_f32_dpp  v10, v10, v10 quad_perm:[1,0,3,2]
    v_max_num_f32_dpp  v12, v12, v12 quad_perm:[1,0,3,2]
    v_min_num_f32_dpp  v10, v10, v10 quad_perm:[2,3,0,1]
    v_max_num_f32_dpp  v12, v12, v12 quad_perm:[2,3,0,1]
    v_min_num_f32_dpp  v10, v10, v10 row_xmask:4
    v_max_num_f32_dpp  v12, v12, v12 row_xmask:4
    v_min_num_f32_dpp  v10, v10, v10 row_xmask:8
    v_max_num_f32_dpp  v12, v12, v12 row_xmask:8
    s_mov_b32          s29, \s29_val
    s_mov_b32          s30, \s30_val
    s_mov_b32          s31, \s31_val
    v_sub_f32          v14, v12, v10       ; max - min
    v_mul_f32          v15, s29, v14       ; approx d = (max - min) / 15 or 31
    v_fma_f32          v17, -s31, v15, v14 ; rem = diff - D * q
    v_fma_f32          v15, v17, s29, v15  ; refined d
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
    _CPY_ABS_ARGMAX_DPP_STEP quad_perm:[1,0,3,2]
    _CPY_ABS_ARGMAX_DPP_STEP quad_perm:[2,3,0,1]
    _CPY_ABS_ARGMAX_DPP_STEP row_xmask:4
    _CPY_ABS_ARGMAX_DPP_STEP row_xmask:8
    s_mov_b32          s29, \s29_val
    s_mov_b32          s30, \s30_val
    s_mov_b32          s31, \s31_val
    v_mul_f32          v15, s29, v12       ; d = max / -8 or -16
    v_cvt_f16_f32      v20, v15            ; d_f16
.endif
    v_rcp_f32          v16, v15
    v_fma_f32          v17, -v15, v16, 1.0
    v_fma_f32          v16, v16, v17, v16  ; 1 NR step for IEEE 1/d
    v_mov_b32          v17, 0
    v_cmp_lg_f32       vcc_lo, 0, v15
    v_cndmask_b32      v16, v17, v16, vcc_lo ; id
.if $(\has_min)
    v_sub_f32          v8, v8, v10
    v_sub_f32          v9, v9, v10
.endif
    v_mul_f32          v8, v8, v16
    v_mul_f32          v9, v9, v16
    v_add_f32          v8, s30, v8
    v_add_f32          v9, s30, v9
    v_max_num_f32      v8, 0, v8
    v_min_num_f32      v8, s31, v8
    v_max_num_f32      v9, 0, v9
    v_min_num_f32      v9, s31, v9
    v_cvt_u32_f32      v8, v8              ; q0
    v_cvt_u32_f32      v9, v9              ; q1
    v_mul_lo_u32       v3, v1, $(\blk_bytes)
    v_add_nc_u32       v4, $(\qs_off), v2
    v_add_nc_u32       v4, v3, v4          ; dst qs byte off
    v_and_b32          v18, 15, v8
    v_and_b32          v19, 15, v9
    v_lshl_or_b32      v18, v19, 4, v18    ; qs[sub]
    global_store_b8    v4, v18, s[18:19] offset:0 scope:SCOPE_CU
.if $(\has_qh)
    v_lshrrev_b32      v8, 4, v8
    v_lshrrev_b32      v9, 4, v9
    v_lshlrev_b32      v8, v2, v8          ; bit sub
    v_add_nc_u32       v19, 16, v2
    v_lshlrev_b32      v9, v19, v9         ; bit sub+16
    v_or_b32           v22, v8, v9
    v_or_b32_dpp       v22, v22, v22 quad_perm:[1,0,3,2]
    v_or_b32_dpp       v22, v22, v22 quad_perm:[2,3,0,1]
    v_or_b32_dpp       v22, v22, v22 row_xmask:4
    v_or_b32_dpp       v22, v22, v22 row_xmask:8
.endif
    v_cmp_eq_u32       vcc_lo, 0, v2
    s_and_saveexec_b32 s10, vcc_lo
    global_store_b16   v3, v20, s[18:19] offset:0 scope:SCOPE_CU
.if $(\has_min)
    global_store_b16   v3, v21, s[18:19] offset:2 scope:SCOPE_CU
.endif
.if $(\has_qh)
    global_store_b32   v3, v22, s[18:19] offset:$(\has_min ? 4 : 2) scope:SCOPE_CU
.endif
    s_mov_b32          exec_lo, s10
    s_wait_storecnt    0

done:
    s_endpgm
.endm

; Unified 3D-batched {Q4_0, Q4_1, Q5_0, Q5_1} -> F32 dequantizer (16 lanes/blk, 4 blks/WG).
.macro CPY_Q45_F32_DEQUANT_KERNEL has_min, has_qh, blk_bytes, qs_off, neg_bias
    CPY_3D_PROLOGUE
    CPY_BLK_SETUP      4

    v_mul_lo_u32       v3, v1, $(\blk_bytes)
    v_add_nc_u32       v4, $(\qs_off), v2
    v_add_nc_u32       v4, v3, v4
    global_load_u16    v6, v3, s[16:17] offset:0 scope:SCOPE_CU ; d
.if $(\has_min)
    global_load_u16    v7, v3, s[16:17] offset:2 scope:SCOPE_CU ; m
.endif
.if $(\has_qh)
    global_load_b32    v11, v3, s[16:17] offset:$(\has_min ? 4 : 2) scope:SCOPE_CU ; qh
.endif
    global_load_u8     v8, v4, s[16:17] offset:0 scope:SCOPE_CU ; qs[sub]
    s_wait_loadcnt     0
    v_cvt_f32_f16      v6, v6
.if $(\has_min)
    v_cvt_f32_f16      v7, v7
.endif
    v_and_b32          v9, 15, v8
    v_lshrrev_b32      v10, 4, v8
.if $(\has_qh)
    v_bfe_u32          v12, v11, v2, 1
    v_lshl_or_b32      v9, v12, 4, v9
    v_add_nc_u32       v13, 16, v2
    v_bfe_u32          v12, v11, v13, 1
    v_lshl_or_b32      v10, v12, 4, v10
.endif
.if $(\has_min)
    v_cvt_f32_u32      v9, v9
    v_cvt_f32_u32      v10, v10
    v_fma_f32          v9, v9, v6, v7
    v_fma_f32          v10, v10, v6, v7
.else
    v_add_nc_u32       v9, $(\neg_bias), v9
    v_add_nc_u32       v10, $(\neg_bias), v10
    v_cvt_f32_i32      v9, v9
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v9, v9, v6
    v_mul_f32          v10, v10, v6
.endif
    v_lshlrev_b32      v3, 7, v1
    v_lshlrev_b32      v4, 2, v2
    v_add_nc_u32       v3, v3, v4
    global_store_b32   v3, v9,  s[18:19] offset:0  scope:SCOPE_CU
    global_store_b32   v3, v10, s[18:19] offset:64 scope:SCOPE_CU
    s_wait_storecnt    0

done:
    s_endpgm
.endm

; Shared F16 magic-convert + scale + store tail for cpy_q4_0_f16 / cpy_q8_0_f16.
.macro CPY_Q48_F16_PACK_STORE bias_magic, xor_sign=0
    s_mov_b32          s10, 0x64646464
    s_mov_b32          s11, 0x04010400
    s_mov_b32          s12, 0x04030402
    s_mov_b32          s13, \bias_magic

    v_pack_b32_f16     v6, v6, v6          ; {d_f16, d_f16}
.if $(\xor_sign)
    v_xor_b32          v16, 0x80808080, v16
    v_xor_b32          v17, 0x80808080, v17
.endif

    v_perm_b32         v8,  s10, v16, s11
    v_perm_b32         v9,  s10, v16, s12
    v_perm_b32         v10, s10, v17, s11
    v_perm_b32         v11, s10, v17, s12

    v_pk_add_f16       v8,  v8,  s13
    v_pk_add_f16       v9,  v9,  s13
    v_pk_add_f16       v10, v10, s13
    v_pk_add_f16       v11, v11, s13

    v_pk_mul_f16       v8,  v8,  v6
    v_pk_mul_f16       v9,  v9,  v6
    v_pk_mul_f16       v10, v10, v6
    v_pk_mul_f16       v11, v11, v6

    ; dst_off = blk * 64 + sub * 16
    v_lshlrev_b32      v3, 6, v1
    v_lshlrev_b32      v4, 4, v2
    v_add_nc_u32       v3, v3, v4
    global_store_b128  v3, v[8:11], s[18:19] offset:0 scope:SCOPE_CU
    s_wait_storecnt    0

done:
    s_endpgm
.endm
