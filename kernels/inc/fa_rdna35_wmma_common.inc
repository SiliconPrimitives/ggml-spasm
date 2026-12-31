; Shared macros for RDNA 3.5 (gfx1150) Native WMMA FlashAttention-2 Prefill Kernels
; Used by: flash_attn_rdna35_wmma_{128,256,512,512_bq32}.spasm
.once

.macro fa35w_load_kernargs
    s_load_b128        s[4:7],   s[0:1], 0x00   ; ptr_q, ptr_k
    s_load_b128        s[8:11],  s[0:1], 0x10   ; ptr_v, ptr_mask
    s_load_b128        s[12:15], s[0:1], 0x20   ; ptr_sinks, ptr_dst
    s_load_b128        s[16:19], s[0:1], 0x30   ; dk, dv, nq, nkv
    s_load_b128        s[20:23], s[0:1], 0x40   ; hq, rk2, rv2, rk3
    s_load_b128        s[24:27], s[0:1], 0x50   ; rv3, hm, bm, flags
    s_load_b128        s[28:31], s[0:1], 0x60   ; scale, softcap, alibi_k0, alibi_k1
    s_load_b128        s[32:35], s[0:1], 0x70   ; n_head_log2, q_nb1, q_nb2, q_nb3
    s_load_b128        s[36:39], s[0:1], 0x80   ; k_nb1, k_nb2, k_nb3, v_nb1
    s_load_b128        s[40:43], s[0:1], 0x90   ; v_nb2, v_nb3, m_nb1, m_nb2
    s_load_b128        s[44:47], s[0:1], 0xa0   ; m_nb3, dst_nb1, dst_nb2, dst_nb3
    s_load_b128        s[76:79], s[0:1], 0xc0   ; ptr_bias_tbl, ptr_bias_idx
    s_load_b128        s[80:83], s[0:1], 0xd0   ; bt_nb1, bt_nb2, bi_nb1, pad2
    ARCH_WAIT_KM       0
.endm

.macro fa35w_consts
    s_mov_b32          s67, 0x05040100
    s_mov_b32          s68, 0x07060302
    s_mov_b32          s69, 0xfc00fc00
    s_mov_b32          s70, 0x76543210
    s_mov_b32          s71, 0xfedcba98
    s_mov_b32          s72, 0x3fb8aa3b          ; LOG2_E
    s_mov_b32          s73, 0xc038aa3b          ; -2 * LOG2_E
.endm

.macro fa35w_prescale_setup
    s_and_b32          s100, s28, 0x7fffffff
    s_cmp_ge_u32       s100, 0x3c800000         ; |scale| >= 0.015625
    s_cselect_b32      s99, 1, 0
    s_cmp_le_u32       s100, 0x41800000         ; |scale| <= 16.0
    s_cselect_b32      s100, s99, 0             ; q_prescaled
    s_cmp_lg_u32       s100, 0
    s_cselect_b32      s99, s28, 0x3f800000     ; q_mul during Q-load
.endm

.macro fa35w_q8_consts
    s_mov_b32          s101, 0x64646464         ; FP16 1024.0 magic byte
    s_mov_b32          s102, 0x04010400         ; perm lo2 -> {1024+b0, 1024+b1}
    s_mov_b32          s103, 0x04030402         ; perm hi2 -> {1024+b2, 1024+b3}
    s_mov_b32          s104, 0xe480e480         ; {-1152.0h, -1152.0h}
    s_mov_b32          s105, 0x80808080         ; i8 -> u8+128 XOR mask
.endm

.macro fa35w_sdiv num, den, dst, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 \dst, v48
    s_mul_i32          s58, \dst, \den
    s_cmp_lt_u32       \num, s58
    s_cbranch_scc0     \lbl()_f1
    ARCH_S_SUB_U32          \dst, \dst, 1
    ARCH_S_SUB_U32          s58, s58, \den
\lbl()_f1:
    ARCH_S_SUB_U32          s59, \num, s58
    s_cmp_ge_u32       s59, \den
    s_cbranch_scc0     \lbl()_dn
    ARCH_S_ADD_U32          \dst, \dst, 1
\lbl()_dn:
.endm

.macro fa35w_smod num, den, dst, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s58, v48
    s_mul_i32          s59, s58, \den
    s_cmp_lt_u32       \num, s59
    s_cbranch_scc0     \lbl()_f1
    ARCH_S_SUB_U32          s59, s59, \den
\lbl()_f1:
    ARCH_S_SUB_U32          \dst, \num, s59
    s_cmp_ge_u32       \dst, \den
    s_cbranch_scc0     \lbl()_dn
    ARCH_S_SUB_U32          \dst, \dst, \den
\lbl()_dn:
.endm

.macro fa35w_add_ptr64 idx, stride, ptr_lo, ptr_hi, t_lo, t_hi
    v_mov_b32          v48, \idx
    v_mul_lo_u32       v49, v48, \stride
    v_mul_hi_u32       v50, v48, \stride
    v_readfirstlane_b32 \t_lo, v49
    v_readfirstlane_b32 \t_hi, v50
    ARCH_S_ADD_U32          \ptr_lo, \ptr_lo, \t_lo
    ARCH_S_ADDC_U32         \ptr_hi, \ptr_hi, \t_hi
.endm

.macro fa35w_head_alibi_ptrs
    fa35w_sdiv         s50, s21, s52, ik2
    fa35w_sdiv         s50, s22, s53, iv2
    fa35w_sdiv         s51, s23, s54, ik3
    fa35w_sdiv         s51, s24, s55, iv3
    fa35w_smod         s50, s25, s56, im2
    fa35w_smod         s51, s26, s57, im3

    s_mov_b32          s60, 0x3f800000
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    s_cmp_lt_u32       s50, s32
    s_cbranch_scc0     alibi_hi
    ARCH_S_ADD_U32          s58, s50, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s30, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
    s_branch           alibi_done
alibi_hi:
    ARCH_S_SUB_U32          s58, s50, s32
    s_lshl_b32         s58, s58, 1
    ARCH_S_ADD_U32          s58, s58, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s31, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
alibi_done:

    fa35w_add_ptr64    s50, s34, s4,  s5,  s58, s59
    fa35w_add_ptr64    s51, s35, s4,  s5,  s58, s59
    fa35w_add_ptr64    s52, s37, s6,  s7,  s58, s59
    fa35w_add_ptr64    s54, s38, s6,  s7,  s58, s59
    fa35w_add_ptr64    s53, s40, s8,  s9,  s58, s59
    fa35w_add_ptr64    s55, s41, s8,  s9,  s58, s59
    fa35w_add_ptr64    s56, s43, s10, s11, s58, s59
    fa35w_add_ptr64    s57, s44, s10, s11, s58, s59
    fa35w_add_ptr64    s50, s45, s14, s15, s58, s59
    fa35w_add_ptr64    s51, s47, s14, s15, s58, s59

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_setup_done
    s_mul_i32          s58, s51, s18
    ARCH_S_ADD_U32          s58, s58, s64            ; row_qb_wave = iq3 * nq + q_wave_base
    fa35w_add_ptr64    s58, s81, s76, s77, s59, s65
    fa35w_add_ptr64    s50, s80, s76, s77, s59, s65
    fa35w_add_ptr64    s58, s82, s78, s79, s59, s65
bias_setup_done:

    s_lshl_b32         s61, s36, 5              ; 32 * k_nb1
    s_lshl_b32         s62, s39, 5              ; 32 * v_nb1
.endm

.macro fa35w_mask_load_body moff_v
.for r, 32, 40
    v_mov_b32          v$(r), s69
.endr
    ARCH_S_ADD_U32          s58, s63, 32
    s_cmp_ge_u32       s19, s58                 ; k0 + 32 <= nkv ?
    s_cbranch_scc0     mask_load_tail

    v_cmp_gt_u32       vcc_lo, s18, v6          ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
    global_load_b128   v[32:35], \moff_v, s[10:11] offset:0
    global_load_b128   v[36:39], \moff_v, s[10:11] offset:32
    ARCH_WAIT_LOAD     0
    s_mov_b32          exec_lo, s65
    s_branch           mask_check_active

mask_load_tail:
    v_lshlrev_b32      v48, 3, v3               ; half * 8
    v_add_nc_u32       v48, s63, v48            ; k_base = k0 + half * 8
    v_cmp_gt_u32       vcc_lo, s18, v6          ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
.for i, 0, 8
    .set _koff, (i / 4) * 16 + (i % 4) * 2
    .set _boff, (i / 4) * 32 + (i % 4) * 4
    v_mov_b32          v49, 0xfc00
    v_mov_b32          v50, 0xfc00
    v_add_nc_u32       v51, $(_koff), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v49, \moff_v, s[10:11] offset:$(_boff)
    s_mov_b32          exec_lo, s66
    v_add_nc_u32       v51, $(_koff + 1), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v50, \moff_v, s[10:11] offset:$(_boff + 2)
    s_mov_b32          exec_lo, s66
    ARCH_WAIT_LOAD     0
    v_perm_b32         v$(32+i), v50, v49, s67
.endr
    s_mov_b32          exec_lo, s65
.endm

.macro fa35w_mask_check_zero
    v_or_b32           v48, v32, v33
    v_or_b32           v49, v34, v35
    v_or_b32           v48, v48, v49
    v_or_b32           v49, v36, v37
    v_or_b32           v48, v48, v49
    v_or_b32           v49, v38, v39
    v_or_b32           v48, v48, v49
    v_and_b32          v48, 0x7fff7fff, v48
    v_cmp_ne_u32       vcc_lo, 0, v48
    s_mov_b32          s99, vcc_lo              ; 0 => entire wave mask is all 0.0
.endm

.macro fa35w_mask_check_neginf
    v_xor_b32          v48, s69, v32
.for r, 33, 40
    v_xor_b32          v49, s69, v$(r)
    v_or_b32           v48, v48, v49
.endr
    v_cmp_ne_u32       vcc_lo, 0, v48
.endm

.macro fa35w_q8_dequant_fast r0, r1, r2, r3, sel_v, sc_v, pa_v, pb_v
    v_mov_b32_dpp      \sc_v, \r0 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_pack_b32_f16     \sc_v, \sc_v, \sc_v
    v_perm_b32         \pa_v, \r1, \r0, \sel_v
    v_perm_b32         \pb_v, \r2, \r1, \sel_v
    v_xor_b32          \pa_v, s105, \pa_v
    v_xor_b32          \pb_v, s105, \pb_v
    v_perm_b32         \r0, s101, \pa_v, s102
    v_perm_b32         \r1, s101, \pa_v, s103
    v_perm_b32         \r2, s101, \pb_v, s102
    v_perm_b32         \r3, s101, \pb_v, s103
    v_pk_add_f16       \r0, \r0, s104
    v_pk_add_f16       \r1, \r1, s104
    v_pk_add_f16       \r2, \r2, s104
    v_pk_add_f16       \r3, \r3, s104
    v_pk_mul_f16       \r0, \r0, \sc_v
    v_pk_mul_f16       \r1, \r1, \sc_v
    v_pk_mul_f16       \r2, \r2, \sc_v
    v_pk_mul_f16       \r3, \r3, \sc_v
.endm

.macro fa35w_q4_dequant_to s0, s1, s2, d0, d1, d2, d3, sel_v, sh_v, sc_v, pa_v, pb_v
    v_mov_b32_dpp      \sc_v, \s0 quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_pack_b32_f16     \sc_v, \sc_v, \sc_v
    v_perm_b32         \pa_v, \s1, \s0, \sel_v
    v_perm_b32         \pb_v, \s2, \s1, \sel_v
    v_lshrrev_b32      \pa_v, \sh_v, \pa_v
    v_lshrrev_b32      \pb_v, \sh_v, \pb_v
    v_and_b32          \pa_v, 0x0f0f0f0f, \pa_v
    v_and_b32          \pb_v, 0x0f0f0f0f, \pb_v
    v_perm_b32         \d0, s101, \pa_v, s102
    v_perm_b32         \d1, s101, \pa_v, s103
    v_perm_b32         \d2, s101, \pb_v, s102
    v_perm_b32         \d3, s101, \pb_v, s103
    v_pk_add_f16       \d0, \d0, 0xe408e408
    v_pk_add_f16       \d1, \d1, 0xe408e408
    v_pk_add_f16       \d2, \d2, 0xe408e408
    v_pk_add_f16       \d3, \d3, 0xe408e408
    v_pk_mul_f16       \d0, \d0, \sc_v
    v_pk_mul_f16       \d1, \d1, \sc_v
    v_pk_mul_f16       \d2, \d2, \sc_v
    v_pk_mul_f16       \d3, \d3, \sc_v
.endm

.macro fa35w_q4_dequant_fast r0, r1, r2, r3, sel_v, sh_v, sc_v, pa_v, pb_v
    fa35w_q4_dequant_to \r0, \r1, \r2, \r0, \r1, \r2, \r3, \sel_v, \sh_v, \sc_v, \pa_v, \pb_v
.endm

.macro fa35w_scale_scores has_prescale
.if \has_prescale
    s_cmp_lg_u32       s100, 0
    s_cbranch_scc1     scale_scores_done
.endif
    v_mov_b32          v48, s28
    v_mov_b32          v49, s28
.for r, 16, 32, 2
    v_dual_mul_f32     v$(r), v48, v$(r) :: v_dual_mul_f32 v$(r+1), v49, v$(r+1)
.endr
.if \has_prescale
scale_scores_done:
.endif
.endm

.macro fa35w_softcap
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     softcap_done
.for r, 16, 32
    v_and_b32          v48, 0x7fffffff, v$(r)
    v_and_b32          v49, 0x80000000, v$(r)
    v_mul_f32          v48, s73, v48
    v_exp_f32          v48, v48
    v_sub_f32          v50, 1.0, v48
    v_add_f32          v48, 1.0, v48
    v_rcp_f32          v48, v48
    v_mul_f32          v$(r), v50, v48
    v_or_b32           v$(r), v$(r), v49
    v_mul_f32          v$(r), s29, v$(r)
.endr
softcap_done:
.endm

.macro fa35w_mask_and_tail_apply has_s99_skip
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_mask_apply
.if \has_s99_skip
    s_cmp_eq_u32       s99, 0
    s_cbranch_scc1     mask_tail_done
.endif
.if ARCH_IS_RDNA35
    v_cmp_ne_u32       vcc_lo, 0, v3            ; half == 1
.for g, 0, 2
    .set _m, 32 + g * 4
    v_perm_b32         v40, v$(_m+1), v$(_m),   s67
    v_perm_b32         v41, v$(_m+3), v$(_m+2), s67
    v_perm_b32         v42, v$(_m+1), v$(_m),   s68
    v_perm_b32         v43, v$(_m+3), v$(_m+2), s68
    v_permlanex16_b32  v44, v40, s70, s71
    v_permlanex16_b32  v45, v41, s70, s71
    v_permlanex16_b32  v46, v42, s70, s71
    v_permlanex16_b32  v47, v43, s70, s71
    v_cndmask_b32      v$(_m),   v40, v46, vcc_lo
    v_cndmask_b32      v$(_m+1), v41, v47, vcc_lo
    v_cndmask_b32      v$(_m+2), v44, v42, vcc_lo
    v_cndmask_b32      v$(_m+3), v45, v43, vcc_lo
.endr
.endif
.for i, 0, 8
    v_cvt_f32_f16      v48, v$(32+i)
    v_lshrrev_b32      v49, 16, v$(32+i)
    v_cvt_f32_f16      v49, v49
    v_fma_f32          v$(16+i*2), s60, v48, v$(16+i*2)
    v_fma_f32          v$(17+i*2), s60, v49, v$(17+i*2)
.endr
    s_branch           mask_tail_done

no_mask_apply:
    ARCH_S_ADD_U32          s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc1     mask_tail_done
.if ARCH_IS_RDNA35
    v_add_nc_u32       v48, s63, v3             ; k_base = k0 + half
    v_mov_b32          v49, 0xff800000          ; -INF
.for i, 0, 16
    v_add_nc_u32       v50, $(i*2), v48
    v_cmp_gt_u32       vcc_lo, s19, v50
    v_cndmask_b32      v$(16+i), v49, v$(16+i), vcc_lo
.endr
.else
    v_lshlrev_b32      v48, 3, v3               ; half * 8
    v_add_nc_u32       v48, s63, v48            ; k_base = k0 + half * 8
    v_mov_b32          v49, 0xff800000          ; -INF
.for h, 0, 2
.for i, 0, 8
    v_add_nc_u32       v50, $(h*16+i), v48
    v_cmp_gt_u32       vcc_lo, s19, v50
    v_cndmask_b32      v$(16+h*8+i), v49, v$(16+h*8+i), vcc_lo
.endr
.endr
.endif
mask_tail_done:
.endm

.macro fa35w_bias_slow_half k_start, off_base, s_base
.for r, 32, 40
    v_mov_b32          v$(r), 0
.endr
.for k, 0, 8
    v_add_nc_u32       v48, $(\k_start + (ARCH_IS_RDNA35 ? k*2 : k)), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(40+k), v53, s[78:79] offset:$(\off_base + (ARCH_IS_RDNA35 ? k*8 : k*4))
    s_mov_b32          exec_lo, s66
.endr
    ARCH_WAIT_LOAD     0
.for k, 0, 8
    v_lshl_add_u32     v$(40+k), v$(40+k), 2, v52
.endr
.for k, 0, 8
    v_add_nc_u32       v48, $(\k_start + (ARCH_IS_RDNA35 ? k*2 : k)), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(32+k), v$(40+k), s[76:77]
    s_mov_b32          exec_lo, s66
.endr
    ARCH_WAIT_LOAD     0
.for k, 0, 8
    v_fma_f32          v$(\s_base + k), s60, v$(32+k), v$(\s_base + k)
.endr
.endm

.macro fa35w_bias_apply_slow_body
    v_mul_lo_u32       v52, v2, s81             ; lane_m * bt_nb2
    v_mul_lo_u32       v53, v2, s82             ; lane_m * bi_nb1
.if ARCH_IS_RDNA35
    v_add_nc_u32       v54, s63, v3             ; k_base = k0 + half
.else
    v_lshlrev_b32      v54, 3, v3               ; half * 8
    v_add_nc_u32       v54, s63, v54            ; k_base = k0 + half * 8
.endif
    v_lshlrev_b32      v55, 2, v54              ; k_base * 4
    v_add_nc_u32       v53, v53, v55            ; bi_off0
    fa35w_bias_slow_half 0,  0,  16
    fa35w_bias_slow_half 16, 64, 24
    s_mov_b32          exec_lo, s65
.endm

.macro fa35w_rowmax_softmax
    ARCH_V_MAX_F32          v48, v16, v17
    ARCH_V_MAX_F32          v49, v18, v19
    ARCH_V_MAX_F32          v50, v20, v21
    ARCH_V_MAX_F32          v51, v22, v23
    ARCH_V_MAX_F32          v48, v48, v49
    ARCH_V_MAX_F32          v50, v50, v51
    ARCH_V_MAX_F32          v48, v48, v50
    ARCH_V_MAX_F32          v49, v24, v25
    ARCH_V_MAX_F32          v50, v26, v27
    ARCH_V_MAX_F32          v51, v28, v29
    ARCH_V_MAX_F32          v52, v30, v31
    ARCH_V_MAX_F32          v49, v49, v50
    ARCH_V_MAX_F32          v51, v51, v52
    ARCH_V_MAX_F32          v49, v49, v51
    ARCH_V_MAX_F32          v48, v48, v49
    v_permlanex16_b32  v49, v48, s70, s71
    ARCH_V_MAX_F32          v48, v48, v49

    v_cmp_eq_f32       vcc_lo, 0xff800000, v48
    s_mov_b32          s66, vcc_lo
    ARCH_V_MAX_F32          v49, v4, v48
    v_cndmask_b32      v49, v49, v4, vcc_lo
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    s_mov_b32          vcc_lo, s66
    v_mov_b32          v53, 0x3f800000
    v_cndmask_b32      v50, v50, v53, vcc_lo
    v_mul_f32          v5, v5, v50
    v_mov_b32          v4, v49
.endm

.macro fa35w_o_rescale base_v, n_tiles, use_d_base, exit_lbl
    v_mov_b32          v51, v50
.for i, 0, \n_tiles
    .set _o, \base_v + i * 8
.if \use_d_base
    ARCH_S_ADD_U32          s58, s74, $(i*16)
    s_cmp_ge_u32       s58, s17
    s_cbranch_scc1     \exit_lbl
.endif
    v_dual_mul_f32     v$(_o),   v50, v$(_o)   :: v_dual_mul_f32 v$(_o+1), v51, v$(_o+1)
    v_dual_mul_f32     v$(_o+2), v50, v$(_o+2) :: v_dual_mul_f32 v$(_o+3), v51, v$(_o+3)
    v_dual_mul_f32     v$(_o+4), v50, v$(_o+4) :: v_dual_mul_f32 v$(_o+5), v51, v$(_o+5)
    v_dual_mul_f32     v$(_o+6), v50, v$(_o+6) :: v_dual_mul_f32 v$(_o+7), v51, v$(_o+7)
.if \use_d_base == 0
.if i < (\n_tiles - 1)
    s_cmp_ge_u32       $((i+1)*16), s17
    s_cbranch_scc1     \exit_lbl
.endif
.endif
.endr
.endm

.macro fa35w_exp2_rowsum reload_vcc
    v_mov_b32          v51, 0
    v_xor_b32          v54, 0x80000000, v49
    v_mul_f32          v54, s72, v54
.if \reload_vcc
    s_mov_b32          vcc_lo, s66
.endif
.for r, 16, 32
    v_fma_f32          v$(r), v$(r), s72, v54
    v_exp_f32          v$(r), v$(r)
    v_cndmask_b32      v$(r), v$(r), v52, vcc_lo
    v_add_f32          v51, v51, v$(r)
.endr
    v_permlanex16_b32  v53, v51, s70, s71
    v_add_f32          v51, v51, v53
    v_add_f32          v5, v5, v51
.endm

.macro fa35w_pack_p_serial
.if ARCH_IS_RDNA35
    v_cmp_ne_u32       vcc_lo, 0, v3            ; half == 1
.for r, 16, 32, 2
    v_cvt_pk_rtz_f16_f32 v48, v$(r), v$(r+1)
    v_permlanex16_b32  v49, v48, s70, s71
    v_cndmask_b32      v50, v48, v49, vcc_lo
    v_cndmask_b32      v51, v49, v48, vcc_lo
    v_perm_b32         v$(r),   v51, v50, s67
    v_perm_b32         v$(r+1), v51, v50, s68
.endr
.else
.for h, 0, 2
    .set _b, 16 + h * 8
.for k, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(_b+k), v$(_b+k*2), v$(_b+k*2+1)
.endr
.endr
.endif
.endm

.macro fa35w_pack_p_batched
.if ARCH_IS_RDNA35
    v_cmp_ne_u32       vcc_lo, 0, v3
.for h, 0, 2
    .set _b, 16 + h * 8
.for k, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(40+k), v$(_b+k*2), v$(_b+k*2+1)
.endr
.for k, 0, 4
    v_permlanex16_b32  v$(44+k), v$(40+k), s70, s71
.endr
.for k, 0, 4
    v_cndmask_b32      v48, v$(40+k), v$(44+k), vcc_lo
    v_cndmask_b32      v49, v$(44+k), v$(40+k), vcc_lo
    v_perm_b32         v$(_b+k*2),   v49, v48, s67
    v_perm_b32         v$(_b+k*2+1), v49, v48, s68
.endr
.endr
.else
.for h, 0, 2
    .set _b, 16 + h * 8
.for k, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(_b+k), v$(_b+k*2), v$(_b+k*2+1)
.endr
.endr
.endif
.endm

.macro fa35w_v_transpose_store vlo, vhi, base_off
    v_perm_b32         v48, v$(\vhi),   v$(\vlo),   s67
    v_perm_b32         v49, v$(\vhi),   v$(\vlo),   s68
    v_perm_b32         v50, v$(\vhi+1), v$(\vlo+1), s67
    v_perm_b32         v51, v$(\vhi+1), v$(\vlo+1), s68
    ds_store_b32       v13, v48 offset:$(\base_off)
    ds_store_b32       v13, v49 offset:$(\base_off + 80)
    ds_store_b32       v13, v50 offset:$(\base_off + 160)
    ds_store_b32       v13, v51 offset:$(\base_off + 240)
    v_perm_b32         v48, v$(\vhi+2), v$(\vlo+2), s67
    v_perm_b32         v49, v$(\vhi+2), v$(\vlo+2), s68
    v_perm_b32         v50, v$(\vhi+3), v$(\vlo+3), s67
    v_perm_b32         v51, v$(\vhi+3), v$(\vlo+3), s68
    ds_store_b32       v13, v48 offset:$(\base_off + 320)
    ds_store_b32       v13, v49 offset:$(\base_off + 400)
    ds_store_b32       v13, v50 offset:$(\base_off + 480)
    ds_store_b32       v13, v51 offset:$(\base_off + 560)
.endm

.macro fa35w_kv_tile_next
kv_tile_next:
    ARCH_S_ADD_U32          s63, s63, 32
    ARCH_S_ADD_U32          s6, s6, s61
    ARCH_S_ADDC_U32         s7, s7, 0
    ARCH_S_ADD_U32          s8, s8, s62
    ARCH_S_ADDC_U32         s9, s9, 0
    ARCH_S_ADD_U32          s10, s10, 64
    ARCH_S_ADDC_U32         s11, s11, 0
    s_branch           kv_tile_loop
.endm

.macro fa35w_epilogue_sinks_hdr
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_no_sinks
    s_lshl_b32         s58, s50, 2
    ARCH_S_ADD_U32          s12, s12, s58
    ARCH_S_ADDC_U32         s13, s13, 0
    s_load_b32         s59, s[12:13], 0x0
    ARCH_WAIT_KM       0
    v_mov_b32          v48, s59
    ARCH_V_MAX_F32          v49, v4, v48
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_sub_f32          v51, v48, v49
    v_mul_f32          v51, s72, v51
    v_exp_f32          v51, v51
    v_fma_f32          v5, v5, v50, v51
.endm

.macro fa35w_epilogue_sinv
    v_rcp_f32          v50, v5
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0, v5
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50
.endm

.macro fa35w_epilogue_store_tile o_v, stg_v, off, d_col=-1
    v_dual_mul_f32     v40, v50, v$(\o_v)   :: v_dual_mul_f32 v41, v51, v$(\o_v+1)
    v_dual_mul_f32     v42, v50, v$(\o_v+2) :: v_dual_mul_f32 v43, v51, v$(\o_v+3)
    v_dual_mul_f32     v44, v50, v$(\o_v+4) :: v_dual_mul_f32 v45, v51, v$(\o_v+5)
    v_dual_mul_f32     v46, v50, v$(\o_v+6) :: v_dual_mul_f32 v47, v51, v$(\o_v+7)
.if ARCH_IS_RDNA35
.for k, 0, 8
    v_permlanex16_b32  v$(56+k), v$(40+k), s70, s71
.endr
    s_mov_b32          vcc_lo, s66
.for k, 0, 4
    v_cndmask_b32      v$(\stg_v + k*2),   v$(40+k), v$(60+k), vcc_lo
    v_cndmask_b32      v$(\stg_v + k*2+1), v$(56+k), v$(44+k), vcc_lo
.endr
.if \d_col >= 0
    s_and_b32          s59, s65, 0x0000ffff
    s_cmp_lt_u32       $(\d_col + 8), s17
    s_cselect_b32      s59, s65, s59
    s_and_saveexec_b32 s58, s59
.else
    s_and_saveexec_b32 s58, s65
.endif
    global_store_b128  v48, v[$(\stg_v):$(\stg_v+3)], s[14:15] offset:$(\off)
    global_store_b128  v48, v[$(\stg_v+4):$(\stg_v+7)], s[14:15] offset:$(\off + 16)
    s_mov_b32          exec_lo, s58
.else
.if \d_col >= 0
    s_and_b32          s59, s65, 0x0000ffff
    s_cmp_lt_u32       $(\d_col + 8), s17
    s_cselect_b32      s59, s65, s59
    s_and_saveexec_b32 s58, s59
.else
    s_and_saveexec_b32 s58, s65
.endif
    global_store_b128  v48, v[40:43], s[14:15] offset:$(\off)
    global_store_b128  v48, v[44:47], s[14:15] offset:$(\off + 16)
    s_mov_b32          exec_lo, s58
.endif
.endm

; Software-pipelined WMMA #2 (O += V^T @ P^T) for n_tiles (even >= 2) starting at o_base.
; Assumes v[40:47] and v[56:63] are already preloaded from v10 offsets 0..48.
.macro fa35w_wmma2_pipelined o_base, n_tiles, use_d_base, d_off, exit_lbl, lbl_pfx
.for _i, 0, $(\n_tiles - 1)
    .set _o, (\o_base) + _i * 8
    .set _nxt, (_i + 1) * 1280
.if $(\use_d_base)
    ARCH_S_ADD_U32          s58, s74, $((\d_off) + (_i + 1) * 16)
    s_cmp_lt_u32       s58, s17
.else
    s_cmp_lt_u32       $((_i + 1) * 16), s17
.endif
    s_cbranch_scc0     \lbl_pfx()_last_$(_i)
.if _i % 2 == 0
.if ARCH_IS_RDNA35
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[40:47], v[16:23], v[$(_o):$(_o+7)]
    ds_load_b128       v[32:35], v10 offset:$(_nxt)
    ds_load_b128       v[36:39], v10 offset:$(_nxt+16)
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[56:63], v[24:31], v[$(_o):$(_o+7)]
    ds_load_b128       v[64:67], v10 offset:$(_nxt+32)
    ds_load_b128       v[68:71], v10 offset:$(_nxt+48)
    s_branch           \lbl_pfx()_next_$(_i)
\lbl_pfx()_last_$(_i):
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[40:47], v[16:23], v[$(_o):$(_o+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[56:63], v[24:31], v[$(_o):$(_o+7)]
.else
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[40:43], v[16:19], v[$(_o):$(_o+7)]
    ds_load_b128       v[32:35], v10 offset:$(_nxt)
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[56:59], v[24:27], v[$(_o):$(_o+7)]
    ds_load_b128       v[64:67], v10 offset:$(_nxt+32)
    s_branch           \lbl_pfx()_next_$(_i)
\lbl_pfx()_last_$(_i):
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[40:43], v[16:19], v[$(_o):$(_o+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[56:59], v[24:27], v[$(_o):$(_o+7)]
.endif
.else
.if ARCH_IS_RDNA35
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[32:39], v[16:23], v[$(_o):$(_o+7)]
    ds_load_b128       v[40:43], v10 offset:$(_nxt)
    ds_load_b128       v[44:47], v10 offset:$(_nxt+16)
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[64:71], v[24:31], v[$(_o):$(_o+7)]
    ds_load_b128       v[56:59], v10 offset:$(_nxt+32)
    ds_load_b128       v[60:63], v10 offset:$(_nxt+48)
    s_branch           \lbl_pfx()_next_$(_i)
\lbl_pfx()_last_$(_i):
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[32:39], v[16:23], v[$(_o):$(_o+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[64:71], v[24:31], v[$(_o):$(_o+7)]
.else
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[32:35], v[16:19], v[$(_o):$(_o+7)]
    ds_load_b128       v[40:43], v10 offset:$(_nxt)
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[64:67], v[24:27], v[$(_o):$(_o+7)]
    ds_load_b128       v[56:59], v10 offset:$(_nxt+32)
    s_branch           \lbl_pfx()_next_$(_i)
\lbl_pfx()_last_$(_i):
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[32:35], v[16:19], v[$(_o):$(_o+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_o):$(_o+7)], v[64:67], v[24:27], v[$(_o):$(_o+7)]
.endif
.endif
    s_branch           \exit_lbl
\lbl_pfx()_next_$(_i):
.endr
    .set _olast, (\o_base) + ((\n_tiles) - 1) * 8
.if ARCH_IS_RDNA35
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(_olast):$(_olast+7)], v[32:39], v[16:23], v[$(_olast):$(_olast+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_olast):$(_olast+7)], v[64:71], v[24:31], v[$(_olast):$(_olast+7)]
.else
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(_olast):$(_olast+7)], v[32:35], v[16:19], v[$(_olast):$(_olast+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(_olast):$(_olast+7)], v[64:67], v[24:27], v[$(_olast):$(_olast+7)]
.endif
.endm
