; Unified RDNA 3.5 (gfx1150) GQA + Query-Token-Folded WMMA Split-KV FlashAttention
; Covers dense (F16-only & F16+Q8_0) and sparse (F16+Q8_0+Q4_0) for DK,DV <= 256 & 512.
;
; Instantiated by setting:
;   .set FA_IS_512,   0 (DK,DV<=256, 4 Wave32s/WG) | 1 (DK,DV<=512, 2 Wave32s/WG)
;   .set FA_F16_ONLY, 0 (F16 + quant KV) | 1 (F16-only KV with out-of-line tail handlers)
;   .set FA_SPARSE,   0 (dense) | 1 (sparse top-k KV gather)
;   .include "inc/algo/fa_gqa_wmma_rdna35.inc"

.ifndef FA_IS_512
    .error "fa_gqa_wmma_rdna35.inc: caller must define FA_IS_512 (0 or 1)"
.endif
.ifndef FA_F16_ONLY
    .set FA_F16_ONLY, 0
.endif
.ifndef FA_SPARSE
    .set FA_SPARSE, 0
.endif
.set FA_HAS_Q4, (FA_SPARSE && !FA_IS_512)

.arch gfx1150
.wg_dims 3
.if FA_SPARSE
  .if FA_IS_512
.lds 24576
  .else
.lds 19712
  .endif
.else
  .if FA_IS_512
.lds 24064
  .else
.lds 18688
  .endif
.endif

.include "../fa_rdna35_gqa_wmma_common.inc"

.macro _FA_GQA_PTR_ADD_MUL ptr_lo, ptr_hi, idx_s, stride_s
    v_mov_b32          v48, \idx_s
    v_mul_lo_u32       v49, v48, \stride_s
    v_mul_hi_u32       v50, v48, \stride_s
    v_readfirstlane_b32 s58, v49
    v_readfirstlane_b32 s59, v50
    s_add_u32          \ptr_lo, \ptr_lo, s58
    s_addc_u32         \ptr_hi, \ptr_hi, s59
.endm

.macro _FA_GQA_MASK_LOAD_TAIL
mask_load_tail:
    v_lshlrev_b32      v48, 3, v3               ; half * 8
    v_add_nc_u32       v48, s57, v48            ; k0 + half * 8
    s_and_saveexec_b32 s65, s52
    .for _m, 0, 8
        .set _koff, (_m < 4 ? _m * 2 : 16 + (_m - 4) * 2)
        .set _boff, (_m < 4 ? _m * 4 : 32 + (_m - 4) * 4)
    v_mov_b32          v49, 0xfc00
    v_mov_b32          v50, 0xfc00
    v_add_nc_u32       v51, $(_koff), v48
    v_cmp_gt_u32       vcc_lo, s49, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v49, v12, s[10:11] offset:$(_boff)
    s_mov_b32          exec_lo, s66
    v_add_nc_u32       v51, $(_koff + 1), v48
    v_cmp_gt_u32       vcc_lo, s49, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v50, v12, s[10:11] offset:$(_boff + 2)
    s_mov_b32          exec_lo, s66
    s_waitcnt          vmcnt(0)
    v_perm_b32         v$(32 + _m), v50, v49, s67
    .endr
    s_mov_b32          exec_lo, s65
.endm

    ; Save GFX11 hardware workgroup IDs (s2=split_id, s3=wg_y, s4=iq3)
    s_mov_b32          s96, s2
    s_mov_b32          s97, s3
    s_mov_b32          s98, s4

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
    s_load_b128        s[88:91], s[0:1], 0xb0   ; n_splits, split_kv, partial_bytes, pad
    s_load_b128        s[76:79], s[0:1], 0xc0   ; ptr_bias_tbl/ptr_idx, ptr_bias_idx
    s_load_b128        s[80:83], s[0:1], 0xd0   ; bt_nb1/n_kv_max, bt_nb2/hkv, bi_nb1/tiles_per_kv, pad2
    s_waitcnt          lgkmcnt(0)

    ; Thread / wave / WG coords
    v_and_b32          v1, 31, v0               ; lane (0..31)
    v_and_b32          v2, 15, v1               ; lane_m (0..15)
    v_lshrrev_b32      v3, 4, v1                ; half (0..1)
    v_lshrrev_b32      v48, 5, v0
    v_readfirstlane_b32 s48, v48                ; wid (0..3 in 256, 0..1=d_half in 512)
    s_mov_b32          s51, s98                 ; iq3 (batch)

    ; Constants in SGPRs
    s_mov_b32          s67, 0x05040100
    s_mov_b32          s68, 0x07060302
    s_mov_b32          s69, 0xfc00fc00
    s_mov_b32          s70, 0x76543210
    s_mov_b32          s71, 0xfedcba98
    s_mov_b32          s72, 0x3fb8aa3b          ; LOG2_E
    s_mov_b32          s73, 0xc038aa3b          ; -2 * LOG2_E
.if FA_HAS_Q4
    s_mov_b32          s101, 0x64646464         ; FP16 1024.0 magic byte
    s_mov_b32          s102, 0x04010400         ; perm lo2
    s_mov_b32          s103, 0x04030402         ; perm hi2
    s_mov_b32          s104, 0xe408e408         ; {-1032.0h, -1032.0h} for Q4_0
.endif

.if FA_IS_512
    s_lshl_b32         s74, s48, 8              ; d_base = d_half * 256
    s_lshl_b32         s75, s48, 9              ; d_base_bytes_f16 = d_half * 512
    s_mul_i32          s93, s48, 8448           ; q_lds_base = d_half * 8448
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     dhalf_hi_dims
    s_min_u32          s84, s16, 256
    s_min_u32          s85, s17, 256
    s_branch           dhalf_dims_done
dhalf_hi_dims:
    s_sub_u32          s58, s16, 256
    s_cmp_gt_u32       s16, 256
    s_cselect_b32      s84, s58, 0
    s_sub_u32          s58, s17, 256
    s_cmp_gt_u32       s17, 256
    s_cselect_b32      s85, s58, 0
dhalf_dims_done:
    s_mul_i32          s92, s48, 2560
    s_add_u32          s92, s92, 18944          ; v_lds_base
.else
    s_mov_b32          s74, 0                   ; d_base = 0
    s_mov_b32          s75, 0                   ; d_base_bytes_f16 = 0
    s_mov_b32          s84, s16                 ; dk_wave = dk
    s_mov_b32          s85, s17                 ; dv_wave = dv
    s_mov_b32          s93, 0                   ; q_lds_base = 0
    s_mul_i32          s92, s48, 2560
    s_add_u32          s92, s92, 8448           ; v_lds_base
.endif

.if FA_SPARSE
    ; Sparse wave-private LDS bases: s94 = idx[32], s95 = mask_f32[32]
    s_lshl_b32         s94, s48, 7
    s_add_u32          s94, s94, $(FA_IS_512 ? 24064 : 18688)
    s_lshl_b32         s95, s48, 7
    s_add_u32          s95, s95, $(FA_IS_512 ? 24320 : 19200)

    ; Sparse wg_y decomposition: wg_y = iq1 * (hkv * tiles_per_kv) + ikv2 * tiles_per_kv + tile_in_kv
    s_mul_i32          s62, s81, s82            ; stride_q = hkv * tiles_per_kv
    s_cmp_eq_u32       s62, 1
    s_cbranch_scc0     sp_q_div
    s_mov_b32          s99, s97                 ; iq1 = wg_y
    s_mov_b32          s100, 0                  ; rem = 0
    s_branch           sp_q_done
sp_q_div:
    v_cvt_f32_u32      v48, s97
    v_cvt_f32_u32      v49, s62
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s99, v48                ; iq1
    s_mul_i32          s58, s99, s62
    s_cmp_lt_u32       s97, s58
    s_cbranch_scc0     sp_q_f1
    s_sub_u32          s99, s99, 1
    s_sub_u32          s58, s58, s62
sp_q_f1:
    s_sub_u32          s100, s97, s58
    s_cmp_ge_u32       s100, s62
    s_cbranch_scc0     sp_q_done
    s_add_u32          s99, s99, 1
    s_sub_u32          s100, s100, s62
sp_q_done:
    s_cmp_eq_u32       s82, 1
    s_cbranch_scc0     sp_t_div
    s_mov_b32          s50, s100                ; ikv2 = rem
    s_mov_b32          s61, 0                   ; tile_in_kv = 0
    s_branch           sp_t_done
sp_t_div:
    v_cvt_f32_u32      v48, s100
    v_cvt_f32_u32      v49, s82
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s50, v48                ; ikv2
    s_mul_i32          s58, s50, s82
    s_cmp_lt_u32       s100, s58
    s_cbranch_scc0     sp_t_f1
    s_sub_u32          s50, s50, 1
    s_sub_u32          s58, s58, s82
sp_t_f1:
    s_sub_u32          s61, s100, s58
    s_cmp_ge_u32       s61, s82
    s_cbranch_scc0     sp_t_done
    s_add_u32          s50, s50, 1
    s_sub_u32          s61, s61, s82
sp_t_done:
    s_lshl_b32         s61, s61, 4              ; tile_in_kv * 16
    v_add_nc_u32       v41, s61, v2             ; local_q = tile_in_kv*16 + lane_m
    v_cmp_gt_u32       vcc_lo, s21, v41         ; local_q < rk2
    s_mov_b32          s52, vcc_lo              ; s_row_valid
    v_mov_b32          v42, 0
    v_cndmask_b32      v41, v42, v41, vcc_lo    ; local_q_safe
    v_mov_b32          v43, s99                 ; iq1 (uniform across WG)
    s_mul_i32          s58, s50, s21            ; ikv2 * rk2
    v_add_nc_u32       v44, s58, v41            ; iq2
    v_lshl_or_b32      v0, v44, 16, v43         ; v0 = iq1 | (iq2 << 16)
.else
    ; total_rows = nq * rk2; tiles_per_kv = (total_rows + 15) >> 4
    s_mul_i32          s62, s18, s21            ; total_rows
    s_add_u32          s63, s62, 15
    s_lshr_b32         s63, s63, 4              ; tiles_per_kv
    s_cmp_eq_u32       s63, 1
    s_cbranch_scc0     wgy_div
    s_mov_b32          s50, s97                 ; ikv2 = wg_y
    s_mov_b32          s61, 0                   ; tile_in_kv = 0
    s_branch           wgy_done
wgy_div:
    v_cvt_f32_u32      v48, s97
    v_cvt_f32_u32      v49, s63
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s50, v48
    s_mul_i32          s58, s50, s63
    s_cmp_lt_u32       s97, s58
    s_cbranch_scc0     wgy_f1
    s_sub_u32          s50, s50, 1
    s_sub_u32          s58, s58, s63
wgy_f1:
    s_sub_u32          s61, s97, s58
    s_cmp_ge_u32       s61, s63
    s_cbranch_scc0     wgy_dn
    s_add_u32          s50, s50, 1
    s_sub_u32          s61, s61, s63
wgy_dn:
wgy_done:

    s_lshl_b32         s61, s61, 4              ; tile_in_kv * 16
    v_add_nc_u32       v41, s61, v2             ; r = tile_in_kv*16 + lane_m
    v_cmp_gt_u32       vcc_lo, s62, v41         ; r < total_rows
    s_mov_b32          s52, vcc_lo              ; s_row_valid
    v_mov_b32          v42, 0
    v_cndmask_b32      v41, v42, v41, vcc_lo    ; r_safe
    s_cmp_eq_u32       s18, 1
    s_cbranch_scc0     row_div
    v_mov_b32          v43, 0                   ; iq1 = 0
    v_mov_b32          v44, v41                 ; local_q = r_safe
    s_branch           row_div_done
row_div:
    v_cvt_f32_u32      v43, v41
    v_cvt_f32_u32      v48, s21
    v_rcp_f32          v48, v48
    v_mul_f32          v43, v43, v48
    v_cvt_u32_f32      v43, v43
    v_mul_lo_u32       v48, v43, s21
    v_cmp_lt_u32       vcc_lo, v41, v48
    v_subrev_nc_u32    v49, 1, v43
    v_cndmask_b32      v43, v43, v49, vcc_lo
    v_subrev_nc_u32    v49, s21, v48
    v_cndmask_b32      v48, v48, v49, vcc_lo
    v_sub_nc_u32       v44, v41, v48
    v_cmp_le_u32       vcc_lo, s21, v44
    v_add_nc_u32       v49, 1, v43
    v_cndmask_b32      v43, v43, v49, vcc_lo
    v_subrev_nc_u32    v49, s21, v44
    v_cndmask_b32      v44, v44, v49, vcc_lo
row_div_done:
    s_mul_i32          s58, s50, s21            ; ikv2 * rk2
    v_add_nc_u32       v44, s58, v44            ; iq2
    v_lshl_or_b32      v0, v44, 16, v43         ; v0 = iq1 | (iq2 << 16)
.endif

    ; ik3 = iq3 / rk3, iv3 = iq3 / rv3, im3 = iq3 % bm
    v_cvt_f32_u32      v48, s51
    v_cvt_f32_u32      v49, s23
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s60, v48
    s_mul_i32          s58, s60, s23
    s_cmp_lt_u32       s51, s58
    s_cbranch_scc0     ik3_f1
    s_sub_u32          s60, s60, 1
    s_sub_u32          s58, s58, s23
ik3_f1:
    s_sub_u32          s59, s51, s58
    s_cmp_ge_u32       s59, s23
    s_cbranch_scc0     ik3_dn
    s_add_u32          s60, s60, 1
ik3_dn:
    v_cvt_f32_u32      v48, s51
    v_cvt_f32_u32      v49, s24
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s61, v48
    s_mul_i32          s58, s61, s24
    s_cmp_lt_u32       s51, s58
    s_cbranch_scc0     iv3_f1
    s_sub_u32          s61, s61, 1
    s_sub_u32          s58, s58, s24
iv3_f1:
    s_sub_u32          s59, s51, s58
    s_cmp_ge_u32       s59, s24
    s_cbranch_scc0     iv3_dn
    s_add_u32          s61, s61, 1
iv3_dn:
    v_cvt_f32_u32      v48, s51
    v_cvt_f32_u32      v49, s26
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s58, v48
    s_mul_i32          s59, s58, s26
    s_cmp_lt_u32       s51, s59
    s_cbranch_scc0     im3_f1
    s_sub_u32          s59, s59, s26
im3_f1:
    s_sub_u32          s63, s51, s59
    s_cmp_ge_u32       s63, s26
    s_cbranch_scc0     im3_dn
    s_sub_u32          s63, s63, s26
im3_dn:
    s_cmp_eq_u32       s25, 1
    s_cbranch_scc0     im2_mod
    v_mov_b32          v45, 0
    s_branch           im2_done
im2_mod:
    v_cvt_f32_u32      v48, v44
    v_cvt_f32_u32      v49, s25
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_mul_lo_u32       v49, v48, s25
    v_cmp_lt_u32       vcc_lo, v44, v49
    v_subrev_nc_u32    v50, s25, v49
    v_cndmask_b32      v49, v49, v50, vcc_lo
    v_sub_nc_u32       v45, v44, v49
    v_cmp_le_u32       vcc_lo, s25, v45
    v_subrev_nc_u32    v50, s25, v45
    v_cndmask_b32      v45, v45, v50, vcc_lo
im2_done:

    v_mov_b32          v14, 0x3f800000          ; alibi slope = 1.0
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    v_add_nc_u32       v48, 1, v44              ; iq2 + 1
    v_cvt_f32_u32      v48, v48
    v_mul_f32          v48, s30, v48
    v_exp_f32          v48, v48                 ; slope_lo
    v_subrev_nc_u32    v49, s32, v44            ; iq2 - n_head_log2
    v_lshlrev_b32      v49, 1, v49
    v_add_nc_u32       v49, 1, v49
    v_cvt_f32_u32      v49, v49
    v_mul_f32          v49, s31, v49
    v_exp_f32          v49, v49                 ; slope_hi
    v_cmp_gt_u32       vcc_lo, s32, v44         ; iq2 < n_head_log2
    v_cndmask_b32      v14, v49, v48, vcc_lo
alibi_done:

    _FA_GQA_PTR_ADD_MUL s4,  s5,  s51, s35
    _FA_GQA_PTR_ADD_MUL s6,  s7,  s50, s37
    _FA_GQA_PTR_ADD_MUL s6,  s7,  s60, s38
    _FA_GQA_PTR_ADD_MUL s8,  s9,  s50, s40
    _FA_GQA_PTR_ADD_MUL s8,  s9,  s61, s41
    _FA_GQA_PTR_ADD_MUL s10, s11, s63, s44
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     dst_base_done
    _FA_GQA_PTR_ADD_MUL s14, s15, s51, s47
dst_base_done:

.if FA_SPARSE
    _FA_GQA_PTR_ADD_MUL s10, s11, s99, s42
    s_mul_i32          s58, s63, s18            ; im3 * nq
    s_add_u32          s58, s58, s99            ; idx_row
    s_lshl_b32         s59, s80, 2              ; n_kv_max * 4
    _FA_GQA_PTR_ADD_MUL s76, s77, s58, s59
.else
    v_mul_lo_u32       v12, v43, s42            ; iq1 * m_nb1
    v_mul_lo_u32       v48, v45, s43            ; im2 * m_nb2
    v_add_nc_u32       v12, v12, v48
    v_lshlrev_b32      v48, 4, v3               ; half * 16
    v_add_nc_u32       v12, v12, v48            ; v12 = m_gmem_off
    v_mov_b32          v15, 0
    v_mov_b32          v72, 0
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_setup_done
    s_mul_i32          s60, s51, s18            ; iq3 * nq
    _FA_GQA_PTR_ADD_MUL s76, s77, s60, s81
    _FA_GQA_PTR_ADD_MUL s78, s79, s60, s82
    v_mul_lo_u32       v15, v43, s81            ; iq1 * bt_nb2
    v_mul_lo_u32       v48, v44, s80            ; iq2 * bt_nb1
    v_add_nc_u32       v15, v15, v48            ; v15 = v_bt_base
    v_mul_lo_u32       v72, v43, s82            ; v72 = v_bi_base
.endif
bias_setup_done:

    ; Preload Q (F32 -> F16) into Q_lds (stride 528 B)
    v_mul_lo_u32       v8, v2, 528
    v_add_nc_u32       v8, s93, v8              ; v8 = q_lds_rd (row lane_m)
    v_mul_lo_u32       v48, v43, s33            ; iq1 * q_nb1
    v_mul_lo_u32       v49, v44, s34            ; iq2 * q_nb2
    v_add_nc_u32       v48, v48, v49            ; q_row_off
.if FA_IS_512
    s_cmp_eq_u32       s84, 0
    s_cbranch_scc1     q_preload_done
    s_lshl_b32         s58, s74, 2              ; d_base * 4 (F32 gmem)
    v_add_nc_u32       v48, s58, v48
    v_lshlrev_b32      v49, 5, v3               ; half * 32B = 8 F32s
    v_add_nc_u32       v48, v48, v49
    v_lshlrev_b32      v51, 4, v3               ; half * 16B = 8 F16s
    v_add_nc_u32       v51, v8, v51             ; q_lds_wr
    .for _q, 0, 16
    s_cmp_ge_u32       $(_q * 16), s84
    s_cbranch_scc1     q_preload_done
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v34, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    s_and_saveexec_b32 s65, s52
    global_load_b128   v[32:35], v48, s[4:5] offset:$(_q * 64)
    global_load_b128   v[36:39], v48, s[4:5] offset:$(_q * 64 + 16)
    s_waitcnt          vmcnt(0)
    s_mov_b32          exec_lo, s65
    v_cvt_pk_rtz_f16_f32 v40, v32, v33
    v_cvt_pk_rtz_f16_f32 v41, v34, v35
    v_cvt_pk_rtz_f16_f32 v42, v36, v37
    v_cvt_pk_rtz_f16_f32 v43, v38, v39
    ds_store_b128      v51, v[40:43] offset:$(_q * 32)
    .endr
q_preload_done:
    s_waitcnt          lgkmcnt(0)
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc1     kv_dhalf_done
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_mov_b32          s59, 512
    s_mov_b32          s60, 272
    s_cselect_b32      s59, s59, s60            ; 256*2 (F16) or 8*34 (Q8_0)
    s_add_u32          s6, s6, s59
    s_addc_u32         s7, s7, 0
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_mov_b32          s59, 512
    s_cselect_b32      s59, s59, s60
    s_add_u32          s8, s8, s59
    s_addc_u32         s9, s9, 0
kv_dhalf_done:
.else
    s_lshl_b32         s58, s48, 6              ; d_w = wid * 64
    v_lshlrev_b32      v49, 5, v3               ; half * 32
    v_add_nc_u32       v50, s58, v49            ; d_start = wid*64 + half*32
    v_lshlrev_b32      v51, 2, v50              ; d_start * 4 (F32 gmem)
    v_add_nc_u32       v48, v48, v51            ; q_gmem_off
    v_lshlrev_b32      v51, 1, v50              ; d_start * 2 (F16 LDS)
    v_add_nc_u32       v51, v8, v51             ; q_lds_wr
    .for _q, 0, 4
    v_add_nc_u32       v52, $(_q * 8), v50
    v_cmp_gt_u32       vcc_lo, s16, v52
    s_and_b32          s59, vcc_lo, s52
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v34, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    s_and_saveexec_b32 s65, s59
    global_load_b128   v[32:35], v48, s[4:5] offset:$(_q * 32)
    global_load_b128   v[36:39], v48, s[4:5] offset:$(_q * 32 + 16)
    s_waitcnt          vmcnt(0)
    s_mov_b32          exec_lo, s65
    v_cvt_pk_rtz_f16_f32 v40, v32, v33
    v_cvt_pk_rtz_f16_f32 v41, v34, v35
    v_cvt_pk_rtz_f16_f32 v42, v36, v37
    v_cvt_pk_rtz_f16_f32 v43, v38, v39
    ds_store_b128      v51, v[40:43] offset:$(_q * 16)
    .endr
    s_waitcnt          lgkmcnt(0)
    s_barrier
.endif

    ; K offsets: F16 uses v6 = lane_m*k_nb1 + half*16; Q8_0 uses v6 = lane_m*k_nb1, v7 = v6 + 2 + half*8
    v_mul_lo_u32       v6, v2, s36              ; lane_m * k_nb1
    v_lshlrev_b32      v48, 3, v3               ; half * 8
    v_add_nc_u32       v7, 2, v48
    v_add_nc_u32       v7, v6, v7               ; Q8_0 K qs offset
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_off_done
    v_lshlrev_b32      v48, 4, v3               ; half * 16
    v_add_nc_u32       v6, v6, v48              ; F16 K offset
k_off_done:

    ; V LDS & global offsets (4 lanes per 2 KV rows, 16 d-rows x 32 kv-cols, stride 80 B)
    v_mul_lo_u32       v9, v2, 80
    v_add_nc_u32       v9, s92, v9              ; v9 = v_lds_rd
    v_and_b32          v48, 3, v1               ; c_v (0..3)
    v_lshrrev_b32      v49, 2, v1               ; kr_pair (0..7)
    v_mul_lo_u32       v10, v48, 320            ; c_v * 4 * 80
    v_lshlrev_b32      v50, 2, v49              ; kr_pair * 4
    v_add_nc_u32       v10, v10, v50
    v_add_nc_u32       v10, s92, v10            ; v10 = v_lds_wr
    v_lshlrev_b32      v50, 1, v49              ; kr_pair * 2
    v_mul_lo_u32       v11, v50, s39            ; (kr_pair*2) * v_nb1 (base for Q8_0 scale)
    v_lshlrev_b32      v51, 2, v48              ; c_v * 4
    v_add_nc_u32       v73, 2, v51
    v_add_nc_u32       v73, v11, v73            ; Q8_0 V qs0 offset
    v_add_nc_u32       v74, s39, v73            ; Q8_0 V qs1 offset
    s_and_b32          s58, s27, $(FA_HAS_Q4 ? 2080 : 32)
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_off_q8
    v_lshlrev_b32      v51, 3, v48              ; c_v * 8 (4 F16s)
    v_add_nc_u32       v11, v11, v51            ; F16 V row0 offset
v_off_q8:
    v_add_nc_u32       v13, s39, v11            ; V row1 offset

    ; Split-KV range setup
    s_mov_b32          s57, 0                   ; kv_start = 0
.if FA_SPARSE
    s_mov_b32          s49, s80                 ; kv_end = n_kv_max
.else
    s_mov_b32          s49, s19                 ; kv_end = nkv
.endif
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     split_range_done
    s_mul_i32          s57, s96, s89            ; kv_start = split_id * split_kv
    s_add_u32          s49, s57, s89
.if FA_SPARSE
    s_min_u32          s49, s49, s80            ; kv_end = min(kv_start + split_kv, n_kv_max)
.else
    s_min_u32          s49, s49, s19            ; kv_end = min(kv_start + split_kv, nkv)
.endif
split_range_done:
.if !FA_IS_512
    s_lshl_b32         s58, s48, 5              ; wid * 32
    s_add_u32          s57, s57, s58            ; k0 = kv_start + wid * 32
.endif
    s_cmp_eq_u32       s57, 0
    s_cbranch_scc1     kv_ptr_init_done
.if FA_SPARSE
    s_lshl_b32         s58, s57, 2
    s_add_u32          s76, s76, s58
    s_addc_u32         s77, s77, 0
.else
    _FA_GQA_PTR_ADD_MUL s6, s7, s57, s36
    _FA_GQA_PTR_ADD_MUL s8, s9, s57, s39
    s_lshl_b32         s58, s57, 1              ; k0 * 2 (F16 mask)
    s_add_u32          s10, s10, s58
    s_addc_u32         s11, s11, 0
.endif
kv_ptr_init_done:
.if FA_SPARSE
    s_mov_b32          s53, $(FA_IS_512 ? 32 : 128)
    s_mov_b32          s54, $(FA_IS_512 ? 128 : 512)
.else
    s_mov_b32          s53, $(FA_IS_512 ? 32 : 128)
    s_mul_i32          s54, s36, $(FA_IS_512 ? 32 : 128)
    s_mul_i32          s55, s39, $(FA_IS_512 ? 32 : 128)
    s_mov_b32          s56, $(FA_IS_512 ? 64 : 256)
    s_lshl_b32         s63, s36, 4              ; 16 * k_nb1
    s_lshl_b32         s64, s39, 4              ; 16 * v_nb1
.endif

    v_mov_b32          v4, 0xff800000           ; m_i = -INF
    v_mov_b32          v5, 0                    ; l_i = 0
    .for _z, 0, 64
    v_dual_mov_b32     v$(80 + _z * 2), 0 :: v_dual_mov_b32 v$(81 + _z * 2), 0
    .endr

kv_tile_loop:
    s_cmp_lt_u32       s57, s49
    s_cbranch_scc0     kv_tile_done

.if FA_SPARSE
    ; --- Sparse Index & Mask Gather (32 entries: k0 + 0..31) ---
    v_add_nc_u32       v48, s57, v1             ; pos = k0 + lane
    v_mov_b32          v49, -1                  ; default idx = -1 (padded/OOB)
    v_cmp_gt_u32       vcc_lo, s49, v48         ; pos < kv_end
    s_and_saveexec_b32 s65, vcc_lo
    v_lshlrev_b32      v50, 2, v1               ; lane * 4
    global_load_b32    v49, v50, s[76:77] offset:0
    s_waitcnt          vmcnt(0)
    s_mov_b32          exec_lo, s65

    v_cmp_le_i32       vcc_lo, 0, v49           ; idx >= 0
    s_mov_b32          s58, vcc_lo
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     kv_tile_done

    v_mov_b32          v51, 0xfc00              ; -INF F16
    s_and_saveexec_b32 s65, s58
    v_lshlrev_b32      v50, 1, v49              ; idx * 2
    global_load_u16    v51, v50, s[10:11] offset:0
    s_waitcnt          vmcnt(0)
    s_mov_b32          exec_lo, s65
    v_cvt_f32_f16      v51, v51
    v_lshlrev_b32      v50, 2, v1               ; lane * 4
    v_add_nc_u32       v52, s95, v50            ; lds_m_base + lane * 4
    ds_store_b32       v52, v51 offset:0

    v_max_i32          v50, 0, v49              ; idx_safe
    v_lshlrev_b32      v51, 2, v1
    v_add_nc_u32       v52, s94, v51            ; lds_idx_base + lane * 4
    ds_store_b32       v52, v50 offset:0
    s_waitcnt          lgkmcnt(0)

    v_permlanex16_b32  v51, v50, s70, s71
    v_cmp_ne_u32       vcc_lo, 0, v3            ; half == 1
    v_cndmask_b32      v52, v50, v51, vcc_lo    ; idx_lo
    v_cndmask_b32      v53, v51, v50, vcc_lo    ; idx_hi
    v_mul_lo_u32       v6,  v52, s36            ; idx_lo * k_nb1
    v_mul_lo_u32       v72, v53, s36            ; idx_hi * k_nb1
    s_and_b32          s58, s27, $(FA_HAS_Q4 ? 1040 : 16)
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     sp_k_off_q8
    v_lshlrev_b32      v48, 4, v3               ; half * 16
    v_add_nc_u32       v6,  v6,  v48            ; F16 K_lo offset
    v_add_nc_u32       v72, v72, v48            ; F16 K_hi offset
    s_branch           mask_skip_done
sp_k_off_q8:
    v_lshlrev_b32      v48, 3, v3               ; half * 8
    v_add_nc_u32       v48, 2, v48
    v_add_nc_u32       v7,  v6,  v48            ; Q8_0 K_lo qs offset
    v_add_nc_u32       v15, v72, v48            ; Q8_0 K_hi qs offset
.else
    ; Load 32-token F16 mask (v32..v39)
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_skip_done
    s_and_b32          s58, s27, 128
    .for _z, 0, 4
    v_dual_mov_b32     v$(32 + _z * 2), s69 :: v_dual_mov_b32 v$(33 + _z * 2), s69
    .endr
    s_add_u32          s58, s57, 32
    s_cmp_ge_u32       s49, s58                 ; full 32-token tile?
    s_cbranch_scc0     mask_load_tail
    s_and_saveexec_b32 s65, s52
    global_load_b128   v[32:35], v12, s[10:11] offset:0
    global_load_b128   v[36:39], v12, s[10:11] offset:32
    s_waitcnt          vmcnt(0)
    s_mov_b32          exec_lo, s65
    s_branch           mask_check_active
  .if !FA_F16_ONLY
    _FA_GQA_MASK_LOAD_TAIL
  .endif
mask_check_active:
    v_xor_b32          v48, s69, v32
    .for _m, 1, 8
    v_xor_b32          v49, s69, v$(32 + _m)
    v_or_b32           v48, v48, v49
    .endr
    v_cmp_ne_u32       vcc_lo, 0, v48
    s_cmp_eq_u32       vcc_lo, 0
    s_cbranch_scc1     kv_tile_next             ; all -INF -> skip tile!
    .for _m, 0, 8
    v_mov_b32          v$(64 + _m), v$(32 + _m)
    .endr
.endif
mask_skip_done:

    .for _z, 0, 8
    v_dual_mov_b32     v$(16 + _z * 2), 0 :: v_dual_mov_b32 v$(17 + _z * 2), 0
    .endr
    s_cmp_eq_u32       s84, 0
    s_cbranch_scc1     wmma1_done
.if !FA_SPARSE
    s_add_u32          s60, s6, s63             ; ptr_k_hi = ptr_k + 16*k_nb1
    s_addc_u32         s61, s7, 0
.endif
.if !FA_F16_ONLY
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_q8_path
.endif
.if FA_HAS_Q4
    s_and_b32          s58, s27, 1024
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_q4_path
.endif

    ; --- F16 K Path ---
    v_cmp_ne_u32       vcc_lo, 0, v3
    s_mov_b32          s66, vcc_lo              ; mask_half1
.if !FA_SPARSE
    s_add_u32          s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cbranch_scc0     k_f16_tail
.endif
.if FA_F16_ONLY
    fa_wmma_k_f16_fast FA_SPARSE, 0
.else
    fa_wmma_k_f16_fast FA_SPARSE, 1
    fa_wmma_k_f16_tail FA_SPARSE, 1
    fa_wmma_k_q8_path FA_SPARSE, FA_HAS_Q4
  .if FA_HAS_Q4
    fa_wmma_k_q4_path
  .endif
.endif
wmma1_done:

.if FA_IS_512
    ; Combine S_lo (wid=0) + S_hi (wid=1) through S_buf (16896)
    v_lshlrev_b32      v48, 6, v1               ; lane * 64B
    s_cmp_eq_u32       s48, 1
    s_cbranch_scc0     s_merge_w0_wait
    .for _b, 0, 4
    ds_store_b128      v48, v[$(16 + _b * 4):$(19 + _b * 4)] offset:$(16896 + _b * 16)
    .endr
    s_waitcnt          lgkmcnt(0)
s_merge_w0_wait:
    s_barrier
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     s_merge_w1_wait
    .for _b, 0, 4
    ds_load_b128       v[$(32 + _b * 4):$(35 + _b * 4)], v48 offset:$(16896 + _b * 16)
    .endr
    s_waitcnt          lgkmcnt(0)
    .for _p, 0, 8
    v_dual_add_f32     v$(16 + _p * 2), v$(16 + _p * 2), v$(32 + _p * 2) :: v_dual_add_f32 v$(17 + _p * 2), v$(17 + _p * 2), v$(33 + _p * 2)
    .endr
    .for _b, 0, 4
    ds_store_b128      v48, v[$(16 + _b * 4):$(19 + _b * 4)] offset:$(16896 + _b * 16)
    .endr
    s_waitcnt          lgkmcnt(0)
s_merge_w1_wait:
    s_barrier
    s_cmp_eq_u32       s48, 1
    s_cbranch_scc0     s_merge_done
    .for _b, 0, 4
    ds_load_b128       v[$(16 + _b * 4):$(19 + _b * 4)], v48 offset:$(16896 + _b * 16)
    .endr
    s_waitcnt          lgkmcnt(0)
s_merge_done:
.endif

    ; Scale S0, S1 by s28
    .for _r, 16, 32
    v_mul_f32          v$(_r), s28, v$(_r)
    .endr

    ; Optional logit softcap
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     softcap_done
    .for _r, 16, 32
    v_mul_f32          v48, s73, v$(_r)
    v_exp_f32          v48, v48
    v_add_f32          v49, 1.0, v48
    v_sub_f32          v48, 1.0, v48
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_mul_f32          v$(_r), s29, v48
    .endr
softcap_done:

.if FA_SPARSE
    ; Apply sparse F32 mask from wave-private LDS (half 0 -> even 0..30, half 1 -> odd 1..31)
    v_lshlrev_b32      v48, 2, v3               ; half * 4
    v_add_nc_u32       v48, s95, v48            ; lds_m_base + half * 4
    .for _k, 0, 4
    ds_load_2addr_b32  v[$(40 + _k * 2):$(41 + _k * 2)], v48 offset0:$(_k * 4) offset1:$(_k * 4 + 2)
    .endr
    .for _k, 0, 4
    ds_load_2addr_b32  v[$(49 + _k * 2):$(50 + _k * 2)], v48 offset0:$(16 + _k * 4) offset1:$(18 + _k * 4)
    .endr
    s_waitcnt          lgkmcnt(0)
    .for _k, 0, 8
    v_add_f32          v$(16 + _k), v$(16 + _k), v$(40 + _k)
    .endr
    .for _k, 0, 8
    v_add_f32          v$(24 + _k), v$(24 + _k), v$(49 + _k)
    .endr
.else
    ; Apply mask (F16 * per-lane ALiBi slope v14)
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_apply_done
    v_cmp_ne_u32       vcc_lo, 0, v3
    s_mov_b32          s66, vcc_lo
    .for _h, 0, 2
        .set _mb, (64 + _h * 4)
        .set _sb, (16 + _h * 8)
        .for _k, 0, 4
    v_permlanex16_b32  v$(40 + _k), v$(_mb + _k), s70, s71
        .endr
    s_mov_b32          vcc_lo, s66
        .for _k, 0, 4
    v_cndmask_b32      v$(48 + _k), v$(_mb + _k), v$(40 + _k), vcc_lo
    v_cndmask_b32      v$(52 + _k), v$(40 + _k), v$(_mb + _k), vcc_lo
        .endr
    v_lshlrev_b32      v44, 4, v3               ; half * 16
        .for _k, 0, 8
    v_lshrrev_b32      v45, v44, v$(48 + _k)
    v_cvt_f32_f16      v45, v45
    v_fma_f32          v$(_sb + _k), v14, v45, v$(_sb + _k)
        .endr
    .endr
mask_apply_done:

    s_add_u32          s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cbranch_scc1     mask_tail_done
    v_add_nc_u32       v48, s57, v3             ; k0 + half
    v_mov_b32          v49, 0xff800000
    .for _r, 0, 16
    v_add_nc_u32       v50, $(_r * 2), v48
    v_cmp_gt_u32       vcc_lo, s49, v50
    v_cndmask_b32      v$(16 + _r), v49, v$(16 + _r), vcc_lo
    .endr
mask_tail_done:

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_apply_done
    s_and_saveexec_b32 s65, s52
    v_add_nc_u32       v54, s57, v3             ; k0 + half
    v_lshlrev_b32      v55, 2, v54
    v_add_nc_u32       v53, v72, v55            ; bi_base + (k0+half)*4
    .for _h, 0, 2
        .for _k, 0, 8
    v_mov_b32          v$(32 + _k), 0
        .endr
        .for _k, 0, 8
    v_add_nc_u32       v48, $(_h * 16 + _k * 2), v54
    v_cmp_gt_u32       vcc_lo, s49, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(40 + _k), v53, s[78:79] offset:$(_h * 64 + _k * 8)
    s_mov_b32          exec_lo, s66
        .endr
    s_waitcnt          vmcnt(0)
        .for _k, 0, 8
    v_lshl_add_u32     v$(40 + _k), v$(40 + _k), 2, v15
        .endr
        .for _k, 0, 8
    v_add_nc_u32       v48, $(_h * 16 + _k * 2), v54
    v_cmp_gt_u32       vcc_lo, s49, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(32 + _k), v$(40 + _k), s[76:77]
    s_mov_b32          exec_lo, s66
        .endr
    s_waitcnt          vmcnt(0)
        .for _k, 0, 8
    v_fma_f32          v$(16 + _h * 8 + _k), v14, v$(32 + _k), v$(16 + _h * 8 + _k)
        .endr
    .endr
    s_mov_b32          exec_lo, s65
.endif
bias_apply_done:

    v_max_f32          v48, v16, v17
    v_max_f32          v49, v18, v19
    v_max_f32          v50, v20, v21
    v_max_f32          v51, v22, v23
    v_max_f32          v48, v48, v49
    v_max_f32          v50, v50, v51
    v_max_f32          v48, v48, v50
    v_max_f32          v49, v24, v25
    v_max_f32          v50, v26, v27
    v_max_f32          v51, v28, v29
    v_max_f32          v52, v30, v31
    v_max_f32          v49, v49, v50
    v_max_f32          v51, v51, v52
    v_max_f32          v49, v49, v51
    v_max_f32          v48, v48, v49
    v_permlanex16_b32  v49, v48, s70, s71
    v_max_f32          v48, v48, v49            ; m_tile

    v_cmp_eq_f32       vcc_lo, 0xff800000, v48
    s_mov_b32          s66, vcc_lo              ; all_inf_row
    v_max_f32          v49, v4, v48
    v_cndmask_b32      v49, v49, v4, vcc_lo     ; m_new
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50                 ; alpha
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    s_mov_b32          vcc_lo, s66
    v_mov_b32          v53, 0x3f800000
    v_cndmask_b32      v50, v50, v53, vcc_lo
    v_mul_f32          v5, v5, v50
    v_mov_b32          v4, v49
    v_mov_b32          v51, v50
    fa_wmma_o_rescale o_rescale_done
o_rescale_done:
    fa_wmma_exp_and_pack_p
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     wmma2_done
.if FA_SPARSE
    v_lshrrev_b32      v49, 2, v1               ; kr_pair (0..7)
    v_lshlrev_b32      v50, 3, v49              ; kr_pair * 8 bytes
    v_add_nc_u32       v50, s94, v50            ; lds_idx_base + kr_pair * 8
    ds_load_b64        v[75:76], v50 offset:0   ; idx0, idx1
    ds_load_b64        v[77:78], v50 offset:64  ; idx2, idx3
    s_waitcnt          lgkmcnt(0)
    .for _k, 75, 79
    v_mul_lo_u32       v$(_k), v$(_k), s39
    .endr
.else
    v_lshrrev_b32      v75, 2, v1               ; kr_pair (0..7)
    v_lshlrev_b32      v75, 1, v75              ; kr_pair * 2
    v_add_nc_u32       v75, s57, v75            ; k0_lo
    v_add_nc_u32       v76, 1, v75              ; k1_lo
    v_add_nc_u32       v77, 16, v75             ; k0_hi
    v_add_nc_u32       v78, 1, v77              ; k1_hi
.endif
.if !FA_F16_ONLY
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_q8_path
.endif
.if FA_HAS_Q4
    s_and_b32          s58, s27, 2048
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_q4_path
.endif

    ; --- F16 V Path (double-buffered b128, 32 dims/pass, private V_lds, 0 barriers!) ---
.if FA_SPARSE
    v_and_b32          v48, 3, v1               ; c_v (0..3)
    v_lshlrev_b32      v50, 4, v48              ; c_v * 16
    .for _k, 75, 79
    v_add_nc_u32       v$(_k), v$(_k), v50
    .endr
.else
    s_and_b32          s58, s85, 31
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_f16_tail
    s_add_u32          s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cbranch_scc0     v_f16_tail
    v_and_b32          v48, 3, v1               ; c_v (0..3)
    v_lshrrev_b32      v49, 2, v1               ; kr_pair (0..7)
    v_lshlrev_b32      v50, 3, v48              ; c_v * 8
    v_add_nc_u32       v75, v11, v50            ; v_b128_off0 = (kr_pair*2)*v_nb1 + c_v*16
    v_add_nc_u32       v76, s39, v75            ; v_b128_off1
    v_add_nc_u32       v77, s64, v75            ; v_b128_off0_hi
    v_add_nc_u32       v78, s64, v76            ; v_b128_off1_hi
.endif
    v_mul_lo_u32       v79, v48, 640            ; c_v * 8 * 80
    v_lshlrev_b32      v50, 2, v49              ; kr_pair * 4
    v_add_nc_u32       v79, v79, v50
    v_add_nc_u32       v79, s92, v79            ; v79 = v_lds_wr2
.if FA_F16_ONLY
    fa_wmma_v_f16_fast 0
.else
    fa_wmma_v_f16_fast 1
    fa_wmma_v_f16_tail 1
    fa_wmma_v_q8_path FA_SPARSE, FA_HAS_Q4
  .if FA_HAS_Q4
    fa_wmma_v_q4_path
  .endif
.endif
wmma2_done:

kv_tile_next:
    s_add_u32          s57, s57, s53
.if FA_SPARSE
    s_add_u32          s76, s76, s54
    s_addc_u32         s77, s77, 0
.else
    s_add_u32          s6, s6, s54
    s_addc_u32         s7, s7, 0
    s_add_u32          s8, s8, s55
    s_addc_u32         s9, s9, 0
    s_add_u32          s10, s10, s56
    s_addc_u32         s11, s11, 0
.endif
    s_branch           kv_tile_loop

kv_tile_done:
.if !FA_IS_512
    ; 4-Wave Reduction reusing Q_lds[0..8191]
    s_barrier
    s_lshl_b32         s58, s48, 7              ; wid * 128
    v_lshlrev_b32      v48, 3, v2               ; lane_m * 8
    v_add_nc_u32       v48, s58, v48
    v_cmp_eq_u32       vcc_lo, 0, v3            ; half == 0
    s_and_saveexec_b32 s65, vcc_lo
    ds_store_b64       v48, v[4:5] offset:0
    s_mov_b32          exec_lo, s65
    s_waitcnt          lgkmcnt(0)
    s_barrier
    v_lshlrev_b32      v48, 3, v2               ; lane_m * 8
    .for _w, 0, 4
    ds_load_b64        v[$(32 + _w * 2):$(33 + _w * 2)], v48 offset:$(_w * 128)
    .endr
    s_waitcnt          lgkmcnt(0)
    v_max_f32          v40, v32, v34
    v_max_f32          v41, v36, v38
    v_max_f32          v49, v40, v41            ; m_max
  .if !FA_SPARSE
    ; Fast exit for 100%-masked empty splits in split-KV mode
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mrg_not_empty
    v_cmp_ne_u32       vcc_lo, 0xff800000, v49
    s_cbranch_vccnz    mrg_not_empty
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     epilogue_exit
    v_and_b32          v43, 0xffff, v0          ; iq1
    v_lshrrev_b32      v44, 16, v0              ; iq2
    s_mul_i32          s58, s51, s20            ; iq3 * hq
    v_add_nc_u32       v48, s58, v44            ; iq3*hq + iq2
    v_mul_lo_u32       v48, v48, s18
    v_add_nc_u32       v48, v48, v43            ; (iq3*hq + iq2)*nq + iq1
    v_mul_lo_u32       v48, v48, s88            ; * n_splits
    v_add_nc_u32       v48, s96, v48            ; + split_id
    v_mul_lo_u32       v48, v48, s90            ; * partial_bytes
    v_mov_b32          v4, 0xff800000
    v_mov_b32          v5, 0
    v_cmp_eq_u32       vcc_lo, 0, v3
    s_and_b32          s58, vcc_lo, s52
    s_and_saveexec_b32 s65, s58
    global_store_b64   v48, v[4:5], s[14:15] offset:0
    s_mov_b32          exec_lo, s65
    s_branch           split_store_done
mrg_not_empty:
  .endif
    v_mov_b32          v52, 0
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50
    fa_wmma_o_rescale mrg_rescale_done
mrg_rescale_done:
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     mrg_l_done
    v_mov_b32          v5, 0
    .for _w, 0, 4
    v_sub_f32          v50, v$(32 + _w * 2), v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50
    v_cmp_eq_f32       vcc_lo, 0xff800000, v$(32 + _w * 2)
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_fma_f32          v5, v$(33 + _w * 2), v50, v5
    .endr
    v_mov_b32          v4, v49
mrg_l_done:
    fa_wmma_mrg_4wave_o
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     epilogue_exit
.endif
    v_and_b32          v43, 0xffff, v0          ; iq1
    v_lshrrev_b32      v44, 16, v0              ; iq2
    v_cmp_ne_u32       vcc_lo, 0, v3
    s_mov_b32          s66, vcc_lo              ; mask_half1

    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_final

    ; --- Split-KV Partial Store ---
    ; slot = ((iq3 * hq + iq2) * nq + iq1) * n_splits + split_id
    s_mul_i32          s58, s51, s20            ; iq3 * hq
    v_add_nc_u32       v48, s58, v44            ; iq3*hq + iq2
    v_mul_lo_u32       v48, v48, s18
    v_add_nc_u32       v48, v48, v43            ; (iq3*hq + iq2)*nq + iq1
    v_mul_lo_u32       v48, v48, s88            ; * n_splits
    v_add_nc_u32       v48, s96, v48            ; + split_id
    v_mul_lo_u32       v48, v48, s90            ; * partial_bytes
.if FA_IS_512
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     split_skip_ml
.endif
    v_cmp_eq_u32       vcc_lo, 0, v3
    s_and_b32          s58, vcc_lo, s52
    s_and_saveexec_b32 s65, s58
    global_store_b64   v48, v[4:5], s[14:15] offset:0
    s_mov_b32          exec_lo, s65
.if FA_IS_512
split_skip_ml:
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     epilogue_wait_exit
    s_lshl_b32         s58, s48, 10             ; d_half * 1024B
    v_add_nc_u32       v48, s58, v48
.endif
    v_lshlrev_b32      v49, 5, v3               ; half * 32
    v_add_nc_u32       v48, v48, v49
    fa_wmma_split_store_blocks

    fa_wmma_final_epilogue FA_IS_512

.if FA_F16_ONLY
; === Out-of-line tail handlers ===
    _FA_GQA_MASK_LOAD_TAIL
    s_branch           mask_check_active
    fa_wmma_k_f16_tail 0, 1
    s_branch           wmma1_done
    fa_wmma_v_f16_tail 1
    s_branch           wmma2_done
.endif
