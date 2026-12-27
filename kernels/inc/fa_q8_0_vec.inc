; Shared parameterized RDNA4 (gfx1201) FlashAttention-2 Q8_0/Q4_0/F16/BF16 General/Decode Kernel
; Included by flash_attn_q8_0_vec.spasm (D_MAX=256) and flash_attn_q8_0_vec_512.spasm (D_MAX=512).

.if D_MAX == 256
.set LDS_BYTES,       4608
.set LDS_WAVE_STRIDE, 1040
.set N_O_CHUNKS,      8
.set O_BASE,          10
.set Q_ADDR_V,        37
.set Q_IDX_V,         38
.set M_ADDR_V,        38
.set M_VAL_V,         37
.set F16_OFF_V,       20
.set Q8_D_V,          44
.set Q8_Q_V,          45
.set LDS_BASE_V,      37
.set LDS_OFF_V,       38
.set WM_BASE,         21
.set EP_LOAD_V,       29
.set EP_OFF_V,        38
.set EP_IDX_V,        37
.elseif D_MAX == 512
.set LDS_BYTES,       8256
.set LDS_WAVE_STRIDE, 2064
.set N_O_CHUNKS,      16
.set O_BASE,          20
.set Q_ADDR_V,        60
.set Q_IDX_V,         61
.set M_ADDR_V,        60
.set M_VAL_V,         61
.set F16_OFF_V,       36
.set Q8_D_V,          37
.set Q8_Q_V,          38
.set LDS_BASE_V,      60
.set LDS_OFF_V,       61
.set WM_BASE,         44
.set EP_LOAD_V,       52
.set EP_OFF_V,        60
.set EP_IDX_V,        61
.else
.error "fa_q8_0_vec.inc: unsupported D_MAX (expected 256 or 512)"
.endif

; --- Helper Macros ---

.macro FA_Q8_UDIV num, den, q_out, lbl_fix1, lbl_done
    v_cvt_f32_u32      v2, \num
    v_cvt_f32_u32      v3, \den
    v_rcp_f32          v3, v3
    v_mul_f32          v2, v2, v3
    v_cvt_u32_f32      v2, v2
    v_readfirstlane_b32 \q_out, v2
    s_mul_i32          s58, \q_out, \den
    s_cmp_lt_u32       \num, s58
    s_cbranch_scc0     \lbl_fix1
    s_sub_co_u32       \q_out, \q_out, 1
    s_sub_co_u32       s58, s58, \den
\lbl_fix1:
    s_sub_co_u32       s59, \num, s58
    s_cmp_ge_u32       s59, \den
    s_cbranch_scc0     \lbl_done
    s_add_co_u32       \q_out, \q_out, 1
\lbl_done:
.endm

.macro FA_Q8_UMOD num, den, r_out, lbl_fix1, lbl_done
    v_cvt_f32_u32      v2, \num
    v_cvt_f32_u32      v3, \den
    v_rcp_f32          v3, v3
    v_mul_f32          v2, v2, v3
    v_cvt_u32_f32      v2, v2
    v_readfirstlane_b32 s58, v2
    s_mul_i32          s59, s58, \den
    s_cmp_lt_u32       \num, s59
    s_cbranch_scc0     \lbl_fix1
    s_sub_co_u32       s59, s59, \den
\lbl_fix1:
    s_sub_co_u32       \r_out, \num, s59
    s_cmp_ge_u32       \r_out, \den
    s_cbranch_scc0     \lbl_done
    s_sub_co_u32       \r_out, \r_out, \den
\lbl_done:
.endm

.macro FA_Q8_PTR_ADD64 plo, phi, idx, stride
    v_mov_b32          v2, \idx
    v_mul_lo_u32       v3, v2, \stride
    v_mul_hi_u32       v4, v2, \stride
    v_readfirstlane_b32 s58, v3
    v_readfirstlane_b32 s59, v4
    s_add_co_u32       \plo, \plo, s58
    s_add_co_ci_u32    \phi, \phi, s59
.endm

.macro FA_Q8_LOAD_Q_CHUNK vdst, chunk_idx, do_check=1
    .if \chunk_idx == 0
    v_cmp_gt_u32       vcc_lo, s16, v1
    .else
    v_add_nc_u32       v$(Q_IDX_V), $(\chunk_idx * 32), v1
    v_cmp_gt_u32       vcc_lo, s16, v$(Q_IDX_V)
    .endif
    s_and_saveexec_b32 s58, vcc_lo
    global_load_b32    \vdst, v$(Q_ADDR_V), s[4:5] offset:$(\chunk_idx * 128) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .if \do_check
    s_cmp_ge_u32       $((\chunk_idx + 1) * 32), s16
    s_cbranch_scc1     q_loads_wait
    .endif
.endm

.macro FA_Q8_LOAD_QUANT_RANGE d_base, q_base, q_off_v, ptr_lo, ptr_hi, dim_reg, blk_bytes, q_op, start_c, count, lbl_done
    .for _i, 0, \count
    .set _c, (\start_c + _i)
    global_load_u16    v$(\d_base + _i), v$(Q8_D_V), s[\ptr_lo:\ptr_hi] offset:$(_c * \blk_bytes) scope:SCOPE_CU
    \q_op              v$(\q_base + _i), v$(\q_off_v), s[\ptr_lo:\ptr_hi] offset:$(_c * \blk_bytes) scope:SCOPE_CU
    .if _i < (\count - 1)
    s_cmp_ge_u32       $((_c + 1) * 32), \dim_reg
    s_cbranch_scc1     \lbl_done
    .endif
    .endfor
.endm

.if D_MAX == 256
.macro FA_256_LOAD_F16 vbase, ptr_lo, ptr_hi, dim_reg, lbl_done
    v_mov_b32          v$(\vbase + 0), 0
    v_mov_b32          v$(\vbase + 1), 0
    v_cmp_gt_u32       vcc_lo, \dim_reg, v1
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(\vbase + 0), v20, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    v_add_nc_u32       v38, 32, v1
    v_cmp_gt_u32       vcc_lo, \dim_reg, v38
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(\vbase + 1), v20, s[\ptr_lo:\ptr_hi] offset:64 scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    s_cmp_ge_u32       64, \dim_reg
    s_cbranch_scc1     \lbl_done
    v_mov_b32          v$(\vbase + 2), 0
    v_mov_b32          v$(\vbase + 3), 0
    .for _i, 2, 4
    v_add_nc_u32       v38, $(_i * 32), v1
    v_cmp_gt_u32       vcc_lo, \dim_reg, v38
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(\vbase + _i), v20, s[\ptr_lo:\ptr_hi] offset:$(_i * 64) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .endfor
    s_cmp_ge_u32       128, \dim_reg
    s_cbranch_scc1     \lbl_done
    .for _i, 4, 8
    v_mov_b32          v$(\vbase + _i), 0
    .endfor
    .for _i, 4, 8
    v_add_nc_u32       v38, $(_i * 32), v1
    v_cmp_gt_u32       vcc_lo, \dim_reg, v38
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(\vbase + _i), v20, s[\ptr_lo:\ptr_hi] offset:$(_i * 64) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .endfor
.endm

.macro FA_256_DOT_F16_OR_BF16 is_bf16
    .for _i, 0, 2
    .if \is_bf16
    v_lshlrev_b32      v$(21 + _i), 16, v$(21 + _i)
    .else
    v_cvt_f32_f16      v$(21 + _i), v$(21 + _i)
    .endif
    .endfor
    v_mul_f32          v40, v2, v21
    v_fma_f32          v40, v3, v22, v40
    s_cmp_ge_u32       64, s16
    s_cbranch_scc1     dot_reduce
    .for _i, 2, 4
    .if \is_bf16
    v_lshlrev_b32      v$(21 + _i), 16, v$(21 + _i)
    .else
    v_cvt_f32_f16      v$(21 + _i), v$(21 + _i)
    .endif
    .endfor
    v_fma_f32          v40, v4, v23, v40
    v_fma_f32          v40, v5, v24, v40
    s_cmp_ge_u32       128, s16
    s_cbranch_scc1     dot_reduce
    .for _i, 4, 8
    .if \is_bf16
    v_lshlrev_b32      v$(21 + _i), 16, v$(21 + _i)
    .else
    v_cvt_f32_f16      v$(21 + _i), v$(21 + _i)
    .endif
    .endfor
    .for _i, 4, 8
    v_fma_f32          v40, v$(2 + _i), v$(21 + _i), v40
    .endfor
.endm

.macro FA_256_UPD_V_F16_OR_BF16 is_bf16
    .for _i, 0, 2
    .if \is_bf16
    v_lshlrev_b32      v$(29 + _i), 16, v$(29 + _i)
    .else
    v_cvt_f32_f16      v$(29 + _i), v$(29 + _i)
    .endif
    .endfor
    v_mul_f32          v10, v10, v42
    v_mul_f32          v11, v11, v42
    v_fma_f32          v10, v43, v29, v10
    v_fma_f32          v11, v43, v30, v11
    s_cmp_ge_u32       64, s17
    s_cbranch_scc1     kv_next
    .for _i, 2, 4
    .if \is_bf16
    v_lshlrev_b32      v$(29 + _i), 16, v$(29 + _i)
    .else
    v_cvt_f32_f16      v$(29 + _i), v$(29 + _i)
    .endif
    .endfor
    v_mul_f32          v12, v12, v42
    v_mul_f32          v13, v13, v42
    v_fma_f32          v12, v43, v31, v12
    v_fma_f32          v13, v43, v32, v13
    s_cmp_ge_u32       128, s17
    s_cbranch_scc1     kv_next
    .for _i, 4, 8
    .if \is_bf16
    v_lshlrev_b32      v$(29 + _i), 16, v$(29 + _i)
    .else
    v_cvt_f32_f16      v$(29 + _i), v$(29 + _i)
    .endif
    .endfor
    .for _i, 4, 8
    v_mul_f32          v$(10 + _i), v$(10 + _i), v42
    .endfor
    .for _i, 4, 8
    v_fma_f32          v$(10 + _i), v43, v$(29 + _i), v$(10 + _i)
    .endfor
.endm
.else
.macro FA_512_K_QUANT_HALF is_q4, start_c, count, q_reg_base, lbl_wait, is_last=0
    .if \is_q4
    FA_Q8_LOAD_QUANT_RANGE 52, 44, 60, 6, 7, s16, 18, global_load_u8, \start_c, \count, \lbl_wait
    .else
    FA_Q8_LOAD_QUANT_RANGE 52, 44, 38, 6, 7, s16, 34, global_load_i8, \start_c, \count, \lbl_wait
    .endif
\lbl_wait:
    s_wait_loadcnt     0
    .for _i, 0, \count
    .set _c, (\start_c + _i)
    .if \is_q4
    v_lshrrev_b32      v$(44 + _i), v61, v$(44 + _i)
    v_and_b32          v$(44 + _i), 15, v$(44 + _i)
    v_add_nc_u32       v$(44 + _i), -8, v$(44 + _i)
    .endif
    v_cvt_f32_i32      v$(44 + _i), v$(44 + _i)
    v_cvt_f32_f16      v$(52 + _i), v$(52 + _i)
    v_mul_f32          v$(44 + _i), v$(44 + _i), v$(52 + _i)
    .if _c == 0
    v_mul_f32          v40, v$(\q_reg_base + _i), v$(44 + _i)
    .else
    v_fma_f32          v40, v$(\q_reg_base + _i), v$(44 + _i), v40
    .endif
    .if (\is_last == 0) || (_i < (\count - 1))
    s_cmp_ge_u32       $((_c + 1) * 32), s16
    s_cbranch_scc1     dot_reduce
    .endif
    .endfor
.endm

.macro FA_512_K_F16_HALF start_c, count, q_reg_base, lbl_wait, is_last=0
    .for _i, 0, \count
    v_mov_b32          v$(44 + _i), 0
    .endfor
    .for _i, 0, \count
    .set _c, (\start_c + _i)
    .if _c == 0
    v_cmp_gt_u32       vcc_lo, s16, v1
    .else
    v_add_nc_u32       v61, $(_c * 32), v1
    v_cmp_gt_u32       vcc_lo, s16, v61
    .endif
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(44 + _i), v36, s[6:7] offset:$(_c * 64) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .if _i < (\count - 1)
    s_cmp_ge_u32       $((_c + 1) * 32), s16
    s_cbranch_scc1     \lbl_wait
    .endif
    .endfor
\lbl_wait:
    s_wait_loadcnt     0
    s_and_b32          s58, s27, 256
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     \lbl_wait()_f16
    .for _i, 0, \count
    v_lshlrev_b32      v$(44 + _i), 16, v$(44 + _i)
    .endfor
    s_branch           \lbl_wait()_cvtdone
\lbl_wait()_f16:
    .for _i, 0, \count
    v_cvt_f32_f16      v$(44 + _i), v$(44 + _i)
    .endfor
\lbl_wait()_cvtdone:
    .for _i, 0, \count
    .set _c, (\start_c + _i)
    .if _c == 0
    v_mul_f32          v40, v$(\q_reg_base + _i), v$(44 + _i)
    .else
    v_fma_f32          v40, v$(\q_reg_base + _i), v$(44 + _i), v40
    .endif
    .if (\is_last == 0) || (_i < (\count - 1))
    s_cmp_ge_u32       $((_c + 1) * 32), s16
    s_cbranch_scc1     dot_reduce
    .endif
    .endfor
.endm

.macro FA_512_V_QUANT_HALF is_q4, start_c, o_reg_base, lbl_wait, is_last=0
    .if \is_q4
    FA_Q8_LOAD_QUANT_RANGE 52, 44, 60, 8, 9, s17, 18, global_load_u8, \start_c, 8, \lbl_wait
    .else
    FA_Q8_LOAD_QUANT_RANGE 52, 44, 38, 8, 9, s17, 34, global_load_i8, \start_c, 8, \lbl_wait
    .endif
\lbl_wait:
    s_wait_loadcnt     0
    .for _i, 0, 8
    .set _c, (\start_c + _i)
    v_cvt_f32_f16      v$(52 + _i), v$(52 + _i)
    v_mul_f32          v$(52 + _i), v43, v$(52 + _i)
    .if \is_q4
    v_lshrrev_b32      v$(44 + _i), v61, v$(44 + _i)
    v_and_b32          v$(44 + _i), 15, v$(44 + _i)
    v_add_nc_u32       v$(44 + _i), -8, v$(44 + _i)
    .endif
    v_cvt_f32_i32      v$(44 + _i), v$(44 + _i)
    v_mul_f32          v$(\o_reg_base + _i), v$(\o_reg_base + _i), v42
    v_fma_f32          v$(\o_reg_base + _i), v$(52 + _i), v$(44 + _i), v$(\o_reg_base + _i)
    .if (\is_last == 0) || (_i < 7)
    s_cmp_ge_u32       $((_c + 1) * 32), s17
    s_cbranch_scc1     kv_next
    .endif
    .endfor
.endm

.macro FA_512_V_F16_HALF start_c, o_reg_base, lbl_wait, is_last=0
    .for _i, 0, 8
    v_mov_b32          v$(44 + _i), 0
    .endfor
    .for _i, 0, 8
    .set _c, (\start_c + _i)
    .if _c == 0
    v_cmp_gt_u32       vcc_lo, s17, v1
    .else
    v_add_nc_u32       v61, $(_c * 32), v1
    v_cmp_gt_u32       vcc_lo, s17, v61
    .endif
    s_and_saveexec_b32 s58, vcc_lo
    global_load_u16    v$(44 + _i), v36, s[8:9] offset:$(_c * 64) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .if _i < 7
    s_cmp_ge_u32       $((_c + 1) * 32), s17
    s_cbranch_scc1     \lbl_wait
    .endif
    .endfor
\lbl_wait:
    s_wait_loadcnt     0
    s_and_b32          s58, s27, 512
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     \lbl_wait()_f16
    .for _i, 0, 8
    v_lshlrev_b32      v$(44 + _i), 16, v$(44 + _i)
    .endfor
    s_branch           \lbl_wait()_cvtdone
\lbl_wait()_f16:
    .for _i, 0, 8
    v_cvt_f32_f16      v$(44 + _i), v$(44 + _i)
    .endfor
\lbl_wait()_cvtdone:
    .for _i, 0, 8
    .set _c, (\start_c + _i)
    v_mul_f32          v$(\o_reg_base + _i), v$(\o_reg_base + _i), v42
    v_fma_f32          v$(\o_reg_base + _i), v43, v$(44 + _i), v$(\o_reg_base + _i)
    .if (\is_last == 0) || (_i < 7)
    s_cmp_ge_u32       $((_c + 1) * 32), s17
    s_cbranch_scc1     kv_next
    .endif
    .endfor
.endm
.endif

; --- Kernel Body ---

.arch gfx1201
.wg_dims 3
.lds LDS_BYTES

    s_load_b128        s[4:7],   s[0:1], 0x00 scope:SCOPE_CU   ; ptr_q, ptr_k
    s_load_b128        s[8:11],  s[0:1], 0x10 scope:SCOPE_CU   ; ptr_v, ptr_mask
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU   ; ptr_sinks, ptr_dst
    s_load_b128        s[16:19], s[0:1], 0x30 scope:SCOPE_CU   ; dk, dv, nq, nkv
    s_load_b128        s[20:23], s[0:1], 0x40 scope:SCOPE_CU   ; hq, rk2, rv2, rk3
    s_load_b128        s[24:27], s[0:1], 0x50 scope:SCOPE_CU   ; rv3, hm, bm, flags
    s_load_b128        s[28:31], s[0:1], 0x60 scope:SCOPE_CU   ; scale, softcap, alibi_k0, alibi_k1
    s_load_b128        s[32:35], s[0:1], 0x70 scope:SCOPE_CU   ; n_head_log2, q_nb1, q_nb2, q_nb3
    s_load_b128        s[36:39], s[0:1], 0x80 scope:SCOPE_CU   ; k_nb1, k_nb2, k_nb3, v_nb1
    s_load_b128        s[40:43], s[0:1], 0x90 scope:SCOPE_CU   ; v_nb2, v_nb3, m_nb1, m_nb2
    s_load_b128        s[44:47], s[0:1], 0xa0 scope:SCOPE_CU   ; m_nb3, dst_nb1, dst_nb2, dst_nb3
    s_load_b128        s[68:71], s[0:1], 0xb0 scope:SCOPE_CU   ; n_splits, split_kv, partial_bytes, pad
    s_load_b128        s[76:79], s[0:1], 0xc0 scope:SCOPE_CU   ; ptr_bias_tbl, ptr_bias_idx
    s_load_b128        s[80:83], s[0:1], 0xd0 scope:SCOPE_CU   ; bt_nb1, bt_nb2, bi_nb1, pad2
    s_wait_kmcnt       0

    v_and_b32          v1, 31, v0          ; lane (0..31)
    v_lshrrev_b32      v2, 5, v0
    v_readfirstlane_b32 s48, v2            ; wid (0..3)

    s_mov_b32          s49, ttmp9          ; iq1 (0..nq-1)
    s_mov_b32          s72, 0              ; split_id
    s_mov_b32          s73, 0              ; ik_start_base
    s_mov_b32          s74, s19            ; ik_end = nkv
    s_and_b32          s58, s27, 64        ; flags & 64 (SPLIT_KV)
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     split_setup_done
    v_cvt_f32_u32      v2, ttmp9
    v_cvt_f32_u32      v3, s68
    v_rcp_f32          v3, v3
    v_mul_f32          v2, v2, v3
    v_cvt_u32_f32      v2, v2
    v_readfirstlane_b32 s49, v2
    s_mul_i32          s58, s49, s68
    s_cmp_lt_u32       ttmp9, s58
    s_cbranch_scc0     sp_fix1
    s_sub_co_u32       s49, s49, 1
    s_sub_co_u32       s58, s58, s68
sp_fix1:
    s_sub_co_u32       s72, ttmp9, s58
    s_cmp_ge_u32       s72, s68
    s_cbranch_scc0     sp_div_done
    s_add_co_u32       s49, s49, 1
    s_sub_co_u32       s72, s72, s68
sp_div_done:
    s_mul_i32          s73, s72, s69
    s_add_co_u32       s74, s73, s69
    s_min_u32          s74, s74, s19
split_setup_done:
    s_and_b32          s50, ttmp7, 0xffff  ; iq2 (0..hq-1)
    s_lshr_b32         s51, ttmp7, 16      ; iq3 (0..b-1)

    FA_Q8_UDIV s50, s21, s52, ik2_fix1, ik2_done
    FA_Q8_UDIV s50, s22, s53, iv2_fix1, iv2_done
    FA_Q8_UDIV s51, s23, s54, ik3_fix1, ik3_done
    FA_Q8_UDIV s51, s24, s55, iv3_fix1, iv3_done
    FA_Q8_UMOD s50, s25, s56, im2_fix1, im2_done
    FA_Q8_UMOD s51, s26, s57, im3_fix1, im3_done

    ; ALiBi slope -> s60
    s_mov_b32          s60, 0x3f800000
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    s_cmp_lt_u32       s50, s32
    s_cbranch_scc0     alibi_hi
    s_add_co_u32       s58, s50, 1
    v_cvt_f32_u32      v2, s58
    v_mul_f32          v2, s30, v2
    v_exp_f32          v2, v2
    v_readfirstlane_b32 s60, v2
    s_branch           alibi_done
alibi_hi:
    s_sub_co_u32       s58, s50, s32
    s_lshl_b32         s58, s58, 1
    s_add_co_u32       s58, s58, 1
    v_cvt_f32_u32      v2, s58
    v_mul_f32          v2, s31, v2
    v_exp_f32          v2, v2
    v_readfirstlane_b32 s60, v2
alibi_done:

    ; Offset ptr_q, ptr_k, ptr_v, ptr_mask, ptr_dst, ptr_bias
    FA_Q8_PTR_ADD64 s4, s5, s49, s33
    FA_Q8_PTR_ADD64 s4, s5, s50, s34
    FA_Q8_PTR_ADD64 s4, s5, s51, s35
    s_add_co_u32       s63, s73, s48       ; ik0 = ik_start_base + wid
    FA_Q8_PTR_ADD64 s6, s7, s63, s36
    FA_Q8_PTR_ADD64 s6, s7, s52, s37
    FA_Q8_PTR_ADD64 s6, s7, s54, s38
    FA_Q8_PTR_ADD64 s8, s9, s63, s39
    FA_Q8_PTR_ADD64 s8, s9, s53, s40
    FA_Q8_PTR_ADD64 s8, s9, s55, s41
    FA_Q8_PTR_ADD64 s10, s11, s49, s42
    FA_Q8_PTR_ADD64 s10, s11, s56, s43
    FA_Q8_PTR_ADD64 s10, s11, s57, s44

    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     dst_off_split
    FA_Q8_PTR_ADD64 s14, s15, s50, s45
    FA_Q8_PTR_ADD64 s14, s15, s49, s46
    FA_Q8_PTR_ADD64 s14, s15, s51, s47
    s_branch           dst_off_done
dst_off_split:
    s_mul_i32          s58, s51, s20
    s_add_co_u32       s58, s58, s50
    s_mul_i32          s58, s58, s18
    s_add_co_u32       s58, s58, s49
    s_mul_i32          s58, s58, s68
    s_add_co_u32       s58, s58, s72
    FA_Q8_PTR_ADD64 s14, s15, s58, s70
dst_off_done:

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_off_done
    s_mul_i32          s66, s51, s18
    s_add_co_u32       s66, s66, s49       ; row_qb = iq3 * nq + iq1
    FA_Q8_PTR_ADD64 s76, s77, s66, s81
    FA_Q8_PTR_ADD64 s76, s77, s50, s80
    FA_Q8_PTR_ADD64 s78, s79, s66, s82
bias_off_done:

    s_lshl_b32         s61, s36, 2         ; 4 * k_nb1
    s_lshl_b32         s62, s39, 2         ; 4 * v_nb1
    s_mov_b32          s64, 0x76543210     ; permlanex16 lo
    s_mov_b32          s65, 0xfedcba98     ; permlanex16 hi

    ; Load Q[0..DK-1], pre-scaled by s28
    .for _i, 0, N_O_CHUNKS
    v_mov_b32          v$(2 + _i), 0
    .endfor
.if D_MAX == 512
    v_mov_b32          v62, 0
    v_mov_b32          v63, 0
.endif
    v_lshlrev_b32      v$(Q_ADDR_V), 2, v1 ; lane * 4
.if D_MAX == 256
    .for _i, 0, 8
    FA_Q8_LOAD_Q_CHUNK v$(2 + _i), $(_i), do_check=$(_i < 7)
    .endfor
.else
    .for _i, 0, 16
    FA_Q8_LOAD_Q_CHUNK v$(2 + _i), $(_i), do_check=1
    .endfor
    FA_Q8_LOAD_Q_CHUNK v62, 16, do_check=1
    FA_Q8_LOAD_Q_CHUNK v63, 17, do_check=0
.endif
q_loads_wait:
    s_wait_loadcnt     0
    .for _i, 0, N_O_CHUNKS
    v_mul_f32          v$(2 + _i), s28, v$(2 + _i)
    .endfor
.if D_MAX == 512
    v_mul_f32          v62, s28, v62
    v_mul_f32          v63, s28, v63
.endif

    .for _i, 0, N_O_CHUNKS
    v_mov_b32          v$(O_BASE + _i), 0
    .endfor
    v_mov_b32          v18, 0xff800000     ; m = -INF
    v_mov_b32          v19, 0              ; l_sum = 0.0f
    v_lshlrev_b32      v$(F16_OFF_V), 1, v1
    v_mov_b32          v$(Q8_D_V), 0
    v_add_nc_u32       v$(Q8_Q_V), 2, v1

kv_loop:
    s_cmp_lt_u32       s63, s74
    s_cbranch_scc0     kv_loop_done

    ; Check mask (flags & 1)
    v_mov_b32          v39, 0
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_mask_load
    s_lshl_b32         s58, s63, 1
    v_mov_b32          v$(M_ADDR_V), s58
    global_load_u16    v$(M_VAL_V), v$(M_ADDR_V), s[10:11] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_readfirstlane_b32 s58, v$(M_VAL_V)
    s_cmp_eq_u32       s58, 0xfc00
    s_cbranch_scc1     kv_next
    v_cvt_f32_f16      v39, v$(M_VAL_V)
    v_mul_f32          v39, s60, v39
no_mask_load:

    ; Add indexed bias (flags & 128)
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_bias_load
    s_lshl_b32         s58, s63, 2
    v_mov_b32          v$(M_ADDR_V), s58
    global_load_b32    v$(M_VAL_V), v$(M_ADDR_V), s[78:79] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_readfirstlane_b32 s58, v$(M_VAL_V)
    s_lshl_b32         s58, s58, 2
    v_mov_b32          v$(M_ADDR_V), s58
    global_load_b32    v$(M_VAL_V), v$(M_ADDR_V), s[76:77] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_fma_f32          v39, s60, v$(M_VAL_V), v39
no_bias_load:

.if D_MAX == 256
    ; --- Issue K loads ---
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_load_chk_q4
    FA_Q8_LOAD_QUANT_RANGE 46, 21, 45, 6, 7, s16, 34, global_load_i8, 0, 8, k_loads_issued
    s_branch           k_loads_issued
k_load_chk_q4:
    s_and_b32          s58, s27, 1024
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_load_f16
k_load_q4_0:
    v_and_b32          v38, 15, v1
    v_add_nc_u32       v38, 2, v38
    FA_Q8_LOAD_QUANT_RANGE 46, 21, 38, 6, 7, s16, 18, global_load_u8, 0, 8, k_loads_issued
    s_branch           k_loads_issued
k_load_f16:
    FA_256_LOAD_F16 21, 6, 7, s16, k_loads_issued

k_loads_issued:
    ; --- Issue V loads in parallel ---
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_load_chk_q4
    FA_Q8_LOAD_QUANT_RANGE 54, 29, 45, 8, 9, s17, 34, global_load_i8, 0, 8, v_loads_issued
    s_branch           v_loads_issued
v_load_chk_q4:
    s_and_b32          s58, s27, 2048
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_load_f16
v_load_q4_0:
    v_and_b32          v38, 15, v1
    v_add_nc_u32       v38, 2, v38
    FA_Q8_LOAD_QUANT_RANGE 54, 29, 38, 8, 9, s17, 18, global_load_u8, 0, 8, v_loads_issued
    s_branch           v_loads_issued
v_load_f16:
    FA_256_LOAD_F16 29, 8, 9, s17, v_loads_issued

v_loads_issued:
    s_wait_loadcnt     0

    ; --- Compute dot(Q_scaled, K) in v40 ---
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     dot_k_chk_q4
    .for _i, 0, 8
    v_cvt_f32_i32      v$(21 + _i), v$(21 + _i)
    v_cvt_f32_f16      v$(46 + _i), v$(46 + _i)
    v_mul_f32          v$(21 + _i), v$(21 + _i), v$(46 + _i)
    .if _i == 0
    v_mul_f32          v40, v2, v21
    .else
    v_fma_f32          v40, v$(2 + _i), v$(21 + _i), v40
    .endif
    .if _i < 7
    s_cmp_ge_u32       $((_i + 1) * 32), s16
    s_cbranch_scc1     dot_reduce
    .endif
    .endfor
    s_branch           dot_reduce

dot_k_chk_q4:
    s_and_b32          s58, s27, 1024
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     dot_k_chk_bf16
dot_k_q4_0:
    v_lshrrev_b32      v38, 4, v1
    v_lshlrev_b32      v38, 2, v38
    .for _i, 0, 8
    v_lshrrev_b32      v$(21 + _i), v38, v$(21 + _i)
    v_and_b32          v$(21 + _i), 15, v$(21 + _i)
    v_add_nc_u32       v$(21 + _i), -8, v$(21 + _i)
    v_cvt_f32_i32      v$(21 + _i), v$(21 + _i)
    v_cvt_f32_f16      v$(46 + _i), v$(46 + _i)
    v_mul_f32          v$(21 + _i), v$(21 + _i), v$(46 + _i)
    .if _i == 0
    v_mul_f32          v40, v2, v21
    .else
    v_fma_f32          v40, v$(2 + _i), v$(21 + _i), v40
    .endif
    .if _i < 7
    s_cmp_ge_u32       $((_i + 1) * 32), s16
    s_cbranch_scc1     dot_reduce
    .endif
    .endfor
    s_branch           dot_reduce

dot_k_chk_bf16:
    s_and_b32          s58, s27, 256
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     dot_k_f16
    FA_256_DOT_F16_OR_BF16 1
    s_branch           dot_reduce
dot_k_f16:
    FA_256_DOT_F16_OR_BF16 0
.else
    ; --- Compute dot(Q_scaled, K) in v40 (3 halves: 0..7, 8..15, 16..17) ---
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_dot_chk_q4
    FA_512_K_QUANT_HALF 0, 0,  8, 2,  k_q8_h0_wait, is_last=0
    FA_512_K_QUANT_HALF 0, 8,  8, 10, k_q8_h1_wait, is_last=0
    FA_512_K_QUANT_HALF 0, 16, 2, 62, k_q8_h2_wait, is_last=1
    s_branch           dot_reduce

k_dot_chk_q4:
    s_and_b32          s58, s27, 1024
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_dot_f16
k_dot_q4_0:
    v_and_b32          v60, 15, v1
    v_add_nc_u32       v60, 2, v60
    v_lshrrev_b32      v61, 4, v1
    v_lshlrev_b32      v61, 2, v61
    FA_512_K_QUANT_HALF 1, 0,  8, 2,  k_q4_h0_wait, is_last=0
    FA_512_K_QUANT_HALF 1, 8,  8, 10, k_q4_h1_wait, is_last=0
    FA_512_K_QUANT_HALF 1, 16, 2, 62, k_q4_h2_wait, is_last=1
    s_branch           dot_reduce

k_dot_f16:
    FA_512_K_F16_HALF  0,  8, 2,  k_f16_h0_wait, is_last=0
    FA_512_K_F16_HALF  8,  8, 10, k_f16_h1_wait, is_last=0
    FA_512_K_F16_HALF  16, 2, 62, k_f16_h2_wait, is_last=1
.endif

dot_reduce:
    v_add_f32_dpp      v40, v40, v40 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v40, v40, v40 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v40, v40, v40 row_xmask:4
    v_add_f32_dpp      v40, v40, v40 row_xmask:8
    v_permlanex16_b32  v41, v40, s64, s65
    v_add_f32          v40, v40, v41

    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_softcap
    v_and_b32          v41, 0x7fffffff, v40
    v_and_b32          v42, 0x80000000, v40
    v_mul_f32          v41, 0xc038aa3b, v41
    v_exp_f32          v41, v41
    v_sub_f32          v43, 1.0, v41
    v_add_f32          v41, 1.0, v41
    v_rcp_f32          v41, v41
    v_mul_f32          v40, v43, v41
    v_or_b32           v40, v40, v42
    v_mul_f32          v40, s29, v40
no_softcap:

    v_add_f32          v40, v40, v39
    v_readfirstlane_b32 s58, v40
    s_cmp_eq_u32       s58, 0xff800000
    s_cbranch_scc1     kv_next

    ; Online softmax update
    v_max_num_f32      v41, v18, v40
    v_sub_f32          v42, v18, v41
    v_mul_f32          v42, 0x3fb8aa3b, v42
    v_exp_f32          v42, v42
    v_cmp_eq_f32       vcc_lo, 0xff800000, v18
    v_mov_b32          v43, 0
    v_cndmask_b32      v42, v42, v43, vcc_lo   ; alpha

    v_sub_f32          v43, v40, v41
    v_mul_f32          v43, 0x3fb8aa3b, v43
    v_exp_f32          v43, v43                ; p

    v_fma_f32          v19, v19, v42, v43
    v_mov_b32          v18, v41

    ; --- Update O = O * alpha + p * V ---
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     upd_v_chk_q4
.if D_MAX == 256
    .for _i, 0, 8
    v_cvt_f32_f16      v$(54 + _i), v$(54 + _i)
    v_mul_f32          v$(54 + _i), v43, v$(54 + _i)
    v_cvt_f32_i32      v$(29 + _i), v$(29 + _i)
    v_mul_f32          v$(10 + _i), v$(10 + _i), v42
    v_fma_f32          v$(10 + _i), v$(54 + _i), v$(29 + _i), v$(10 + _i)
    .if _i < 7
    s_cmp_ge_u32       $((_i + 1) * 32), s17
    s_cbranch_scc1     kv_next
    .endif
    .endfor
    s_branch           kv_next

upd_v_chk_q4:
    s_and_b32          s58, s27, 2048
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     upd_v_chk_bf16
upd_v_q4_0:
    v_lshrrev_b32      v38, 4, v1
    v_lshlrev_b32      v38, 2, v38
    .for _i, 0, 8
    v_cvt_f32_f16      v$(54 + _i), v$(54 + _i)
    v_mul_f32          v$(54 + _i), v43, v$(54 + _i)
    v_lshrrev_b32      v$(29 + _i), v38, v$(29 + _i)
    v_and_b32          v$(29 + _i), 15, v$(29 + _i)
    v_add_nc_u32       v$(29 + _i), -8, v$(29 + _i)
    v_cvt_f32_i32      v$(29 + _i), v$(29 + _i)
    v_mul_f32          v$(10 + _i), v$(10 + _i), v42
    v_fma_f32          v$(10 + _i), v$(54 + _i), v$(29 + _i), v$(10 + _i)
    .if _i < 7
    s_cmp_ge_u32       $((_i + 1) * 32), s17
    s_cbranch_scc1     kv_next
    .endif
    .endfor
    s_branch           kv_next

upd_v_chk_bf16:
    s_and_b32          s58, s27, 512
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     upd_v_f16
    FA_256_UPD_V_F16_OR_BF16 1
    s_branch           kv_next
upd_v_f16:
    FA_256_UPD_V_F16_OR_BF16 0
.else
    FA_512_V_QUANT_HALF 0, 0, 20, v_q8_h0_wait, is_last=0
    FA_512_V_QUANT_HALF 0, 8, 28, v_q8_h1_wait, is_last=1
    s_branch           kv_next

upd_v_chk_q4:
    s_and_b32          s58, s27, 2048
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     upd_v_f16
upd_v_q4_0:
    v_and_b32          v60, 15, v1
    v_add_nc_u32       v60, 2, v60
    v_lshrrev_b32      v61, 4, v1
    v_lshlrev_b32      v61, 2, v61
    FA_512_V_QUANT_HALF 1, 0, 20, v_q4_h0_wait, is_last=0
    FA_512_V_QUANT_HALF 1, 8, 28, v_q4_h1_wait, is_last=1
    s_branch           kv_next

upd_v_f16:
    FA_512_V_F16_HALF   0, 20, v_f16_h0_wait, is_last=0
    FA_512_V_F16_HALF   8, 28, v_f16_h1_wait, is_last=1
.endif

kv_next:
    s_add_co_u32       s63, s63, 4
    s_add_co_u32       s6, s6, s61
    s_add_co_ci_u32    s7, s7, 0
    s_add_co_u32       s8, s8, s62
    s_add_co_ci_u32    s9, s9, 0
    s_branch           kv_loop

kv_loop_done:
    s_mul_i32          s58, s48, LDS_WAVE_STRIDE
    v_mov_b32          v$(LDS_BASE_V), s58

    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s59, vcc_lo
    ds_store_b32       v$(LDS_BASE_V), v18 offset:0
    ds_store_b32       v$(LDS_BASE_V), v19 offset:4
    s_mov_b32          exec_lo, s59

    v_lshlrev_b32      v$(LDS_OFF_V), 2, v1
    v_add_nc_u32       v$(LDS_OFF_V), v$(LDS_BASE_V), v$(LDS_OFF_V)
    .for _i, 0, N_O_CHUNKS
    ds_store_b32       v$(LDS_OFF_V), v$(O_BASE + _i) offset:$(8 + _i * 128)
    .if (D_MAX == 256 && _i < 4) || (D_MAX == 512 && _i < 15)
    s_cmp_ge_u32       $((_i + 1) * 32), s17
    s_cbranch_scc1     lds_store_done
    .endif
    .endfor

lds_store_done:
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     epilogue_exit

    v_mov_b32          v$(LDS_BASE_V), 0
    .for _w, 0, 4
    ds_load_b32        v$(WM_BASE + _w * 2),     v$(LDS_BASE_V) offset:$(_w * LDS_WAVE_STRIDE)
    ds_load_b32        v$(WM_BASE + _w * 2 + 1), v$(LDS_BASE_V) offset:$(_w * LDS_WAVE_STRIDE + 4)
    .endfor
    s_wait_dscnt       0

    v_max_num_f32      v40, v$(WM_BASE), v$(WM_BASE + 2)
    v_max_num_f32      v41, v$(WM_BASE + 4), v$(WM_BASE + 6)
    v_max_num_f32      v40, v40, v41

    v_mov_b32          v39, 0
    s_and_b32          s58, s27, 64
    s_cmp_lg_u32       s58, 0
    s_cbranch_scc1     no_sinks
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_sinks
    s_lshl_b32         s58, s50, 2
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s59, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v39, s59
    v_max_num_f32      v40, v40, v39
no_sinks:

    v_mov_b32          v43, 0
    .for _w, 0, 4
    v_sub_f32          v$(WM_BASE + _w * 2), v$(WM_BASE + _w * 2), v40
    v_mul_f32          v$(WM_BASE + _w * 2), 0x3fb8aa3b, v$(WM_BASE + _w * 2)
    v_exp_f32          v$(WM_BASE + _w * 2), v$(WM_BASE + _w * 2)
    v_cmp_eq_f32       vcc_lo, 0, v$(WM_BASE + _w * 2 + 1)
    v_cndmask_b32      v$(WM_BASE + _w * 2), v$(WM_BASE + _w * 2), v43, vcc_lo
    .endfor

    v_mul_f32          v41, v$(WM_BASE + 1), v$(WM_BASE)
    v_fma_f32          v41, v$(WM_BASE + 3), v$(WM_BASE + 2), v41
    v_fma_f32          v41, v$(WM_BASE + 5), v$(WM_BASE + 4), v41
    v_fma_f32          v41, v$(WM_BASE + 7), v$(WM_BASE + 6), v41

    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_normal
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s59, vcc_lo
    v_mov_b32          v$(LDS_BASE_V), 0
    global_store_b32   v$(LDS_BASE_V), v40, s[14:15] offset:0 scope:SCOPE_CU
    global_store_b32   v$(LDS_BASE_V), v41, s[14:15] offset:4 scope:SCOPE_CU
    s_mov_b32          exec_lo, s59
    s_add_co_u32       s14, s14, 8
    s_add_co_ci_u32    s15, s15, 0
    s_branch           epilogue_store_o

epilogue_normal:
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_sink_add
    v_sub_f32          v39, v39, v40
    v_mul_f32          v39, 0x3fb8aa3b, v39
    v_exp_f32          v39, v39
    v_add_f32          v41, v41, v39
no_sink_add:

    v_rcp_f32          v42, v41
    v_cmp_eq_f32       vcc_lo, 0, v41
    v_cndmask_b32      v42, v42, v43, vcc_lo

    .for _w, 0, 4
    v_mul_f32          v$(WM_BASE + _w * 2), v$(WM_BASE + _w * 2), v42
    .endfor

epilogue_store_o:
    v_lshlrev_b32      v$(EP_OFF_V), 2, v1
    .for _i, 0, N_O_CHUNKS
    ds_load_b32        v$(EP_LOAD_V + 0), v$(EP_OFF_V) offset:$(LDS_WAVE_STRIDE + 8 + _i * 128)
    ds_load_b32        v$(EP_LOAD_V + 1), v$(EP_OFF_V) offset:$(2 * LDS_WAVE_STRIDE + 8 + _i * 128)
    ds_load_b32        v$(EP_LOAD_V + 2), v$(EP_OFF_V) offset:$(3 * LDS_WAVE_STRIDE + 8 + _i * 128)
    s_wait_dscnt       0
    v_mul_f32          v$(O_BASE + _i), v$(O_BASE + _i), v$(WM_BASE)
    v_fma_f32          v$(O_BASE + _i), v$(EP_LOAD_V + 0), v$(WM_BASE + 2), v$(O_BASE + _i)
    v_fma_f32          v$(O_BASE + _i), v$(EP_LOAD_V + 1), v$(WM_BASE + 4), v$(O_BASE + _i)
    v_fma_f32          v$(O_BASE + _i), v$(EP_LOAD_V + 2), v$(WM_BASE + 6), v$(O_BASE + _i)
    .if _i == 0
    v_cmp_gt_u32       vcc_lo, s17, v1
    .else
    v_add_nc_u32       v$(EP_IDX_V), $(_i * 32), v1
    v_cmp_gt_u32       vcc_lo, s17, v$(EP_IDX_V)
    .endif
    s_and_saveexec_b32 s58, vcc_lo
    global_store_b32   v$(EP_OFF_V), v$(O_BASE + _i), s[14:15] offset:$(_i * 128) scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    .if _i < (N_O_CHUNKS - 1)
    s_cmp_ge_u32       $((_i + 1) * 32), s17
    s_cbranch_scc1     epilogue_wait
    .endif
    .endfor

epilogue_wait:
    s_wait_storecnt    0
epilogue_exit:
    s_endpgm
