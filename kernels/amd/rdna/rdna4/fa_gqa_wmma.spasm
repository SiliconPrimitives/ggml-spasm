; Shared RDNA4 (gfx1201) GQA + Query-Token-Folded WMMA Split-KV FlashAttention template.
; Included by:
;   - flash_attn_gqa_wmma_256.spasm (FA_RDNA4_512 = 0, DK/DV <= 256, 4 Wave32 KV stripes)
;   - flash_attn_gqa_wmma_512.spasm (FA_RDNA4_512 = 1, DK/DV <= 512, 2 Wave32 D-halves)
;
; Caller must define `.equ FA_RDNA4_512, 0|1` before `.include`.
.ifndef FA_RDNA4_512
    .error "fa_rdna4_gqa_wmma_common.inc: caller must define FA_RDNA4_512 (0 or 1)"
.endif

.arch gfx1201
.wg_dims 3
.if FA_RDNA4_512
.lds 13312
.else
.lds 10240
.endif

; ---- Helper macros ----

; 64-bit pointer += u32(idx_s) * u32(stride_s) using v48..v50, s58..s59
.macro FA4_PTR_ADD_MUL ptr_lo, ptr_hi, idx_s, stride_s
    v_mov_b32          v48, \idx_s
    v_mul_lo_u32       v49, v48, \stride_s
    v_mul_hi_u32       v50, v48, \stride_s
    v_readfirstlane_b32 s58, v49
    v_readfirstlane_b32 s59, v50
    s_add_co_u32       \ptr_lo, \ptr_lo, s58
    s_add_co_ci_u32    \ptr_hi, \ptr_hi, s59
.endm

; Scalar unsigned divmod: quot_s = num_s / den_s, rem_s = num_s % den_s
.macro FA4_SDIVMOD num_s, den_s, quot_s, rem_s, lbl_f1, lbl_dn
    v_cvt_f32_u32      v48, \num_s
    v_cvt_f32_u32      v49, \den_s
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 \quot_s, v48
    s_mul_i32          s58, \quot_s, \den_s
    s_cmp_lt_u32       \num_s, s58
    s_cbranch_scc0     \lbl_f1
    s_sub_co_u32       \quot_s, \quot_s, 1
    s_sub_co_u32       s58, s58, \den_s
\lbl_f1:
    s_sub_co_u32       \rem_s, \num_s, s58
    s_cmp_ge_u32       \rem_s, \den_s
    s_cbranch_scc0     \lbl_dn
    s_add_co_u32       \quot_s, \quot_s, 1
    s_sub_co_u32       \rem_s, \rem_s, \den_s
\lbl_dn:
.endm

; Vector unsigned divmod: quot_v = num_v / den_s, rem_v = num_v % den_s (uses v48, v49)
.macro FA4_VDIVMOD num_v, den_s, quot_v, rem_v
    v_cvt_f32_u32      \quot_v, \num_v
    v_cvt_f32_u32      v48, \den_s
    v_rcp_f32          v48, v48
    v_mul_f32          \quot_v, \quot_v, v48
    v_cvt_u32_f32      \quot_v, \quot_v
    v_mul_lo_u32       v48, \quot_v, \den_s
    v_cmp_lt_u32       vcc_lo, \num_v, v48
    v_subrev_nc_u32    v49, 1, \quot_v
    v_cndmask_b32      \quot_v, \quot_v, v49, vcc_lo
    v_subrev_nc_u32    v49, \den_s, v48
    v_cndmask_b32      v48, v48, v49, vcc_lo
    v_sub_nc_u32       \rem_v, \num_v, v48
    v_cmp_le_u32       vcc_lo, \den_s, \rem_v
    v_add_nc_u32       v49, 1, \quot_v
    v_cndmask_b32      \quot_v, \quot_v, v49, vcc_lo
    v_subrev_nc_u32    v49, \den_s, \rem_v
    v_cndmask_b32      \rem_v, \rem_v, v49, vcc_lo
.endm

; Unpack 4 signed bytes from src into 2 f16x2 regs (dst0, dst1), using tmp0/tmp1
.macro FA4_Q8_UNPACK4 dst0, dst1, src, tmp0, tmp1
    v_bfe_i32          \dst0, \src, 0, 8
    v_bfe_i32          \tmp0, \src, 8, 8
    v_bfe_i32          \dst1, \src, 16, 8
    v_ashrrev_i32      \tmp1, 24, \src
    v_cvt_f16_i16      \dst0.l, \dst0.l
    v_cvt_f16_i16      \dst0.h, \tmp0.l
    v_cvt_f16_i16      \dst1.l, \dst1.l
    v_cvt_f16_i16      \dst1.h, \tmp1.l
.endm

; Dequant 8 Q8_0 bytes (src0, src1) with packed scale dreg into v[50:53] and WMMA into acc with qreg
.macro FA4_KQ8_DEQUANT_WMMA src0, src1, dreg, acc, qreg
    FA4_Q8_UNPACK4     v50, v51, \src0, v54, v55
    FA4_Q8_UNPACK4     v52, v53, \src1, v54, v55
    v_pk_mul_f16       v50, v50, \dreg
    v_pk_mul_f16       v51, v51, \dreg
    v_pk_mul_f16       v52, v52, \dreg
    v_pk_mul_f16       v53, v53, \dreg
    v_wmma_f32_16x16x16_f16 \acc, v[50:53], \qreg, \acc
.endm

; Dequant & transpose a pair of Q8_0 V rows (d0, d1, q0, q1) and store 4 dwords to LDS v10 at base_off
.macro FA4_VQ8_DEQUANT_STORE d0, d1, q0, q1, base_off
    v_pack_b32_f16     \d0, \d0, \d0
    v_pack_b32_f16     \d1, \d1, \d1
    FA4_Q8_UNPACK4     v44, v45, \q0, v52, v53
    v_pk_mul_f16       v44, v44, \d0
    v_pk_mul_f16       v45, v45, \d0
    FA4_Q8_UNPACK4     v46, v47, \q1, v52, v53
    v_pk_mul_f16       v46, v46, \d1
    v_pk_mul_f16       v47, v47, \d1
    v_perm_b32         v48, v46, v44, s67
    v_perm_b32         v49, v46, v44, s68
    v_perm_b32         v50, v47, v45, s67
    v_perm_b32         v51, v47, v45, s68
    ds_store_b32       v10, v48, offset:\base_off
    ds_store_b32       v10, v49, offset:$(\base_off + 80)
    ds_store_b32       v10, v50, offset:$(\base_off + 160)
    ds_store_b32       v10, v51, offset:$(\base_off + 240)
.endm

; Transpose 2 F16 V row pairs (r0_lo,r0_hi) and (r1_lo,r1_hi) and store 4 dwords to LDS v10 at base_off
.macro FA4_VF16_TRANSPOSE_STORE r0_lo, r0_hi, r1_lo, r1_hi, base_off
    v_perm_b32         v44, \r1_lo, \r0_lo, s67
    v_perm_b32         v45, \r1_lo, \r0_lo, s68
    v_perm_b32         v46, \r1_hi, \r0_hi, s67
    v_perm_b32         v47, \r1_hi, \r0_hi, s68
    ds_store_b32       v10, v44, offset:\base_off
    ds_store_b32       v10, v45, offset:$(\base_off + 80)
    ds_store_b32       v10, v46, offset:$(\base_off + 160)
    ds_store_b32       v10, v47, offset:$(\base_off + 240)
.endm

; Rescale O accumulators v120..v247 by (scale_lo, scale_hi) with early exit to done_lbl
.macro FA4_RESCALE_O scale_lo, scale_hi, done_lbl
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     \done_lbl
.for __i, 0, 16
    .for __j, 0, 4
    v_dual_mul_f32 v$(120 + __i * 8 + __j * 2), \scale_lo, v$(120 + __i * 8 + __j * 2) :: v_dual_mul_f32 v$(120 + __i * 8 + __j * 2 + 1), \scale_hi, v$(120 + __i * 8 + __j * 2 + 1)
    .endr
    .if __i < 15
    s_cmp_ge_u32       $((__i + 1) * 16), s85
    s_cbranch_scc1     \done_lbl
    .endif
.endr
.endm

; Load 4 pairs of Q8_0 V rows into v28..v43 at byte offset off
.macro FA4_VQ8_LOAD_BLOCK off
    global_load_u16    v28, v15, s[8:9], offset:\off scope:SCOPE_CU
    global_load_u16    v29, v20, s[8:9], offset:\off scope:SCOPE_CU
    global_load_b32    v30, v8, s[8:9], offset:\off scope:SCOPE_CU
    global_load_b32    v31, v9, s[8:9], offset:\off scope:SCOPE_CU
    global_load_u16    v32, v15, s[88:89], offset:\off scope:SCOPE_CU
    global_load_u16    v33, v20, s[88:89], offset:\off scope:SCOPE_CU
    global_load_b32    v34, v8, s[88:89], offset:\off scope:SCOPE_CU
    global_load_b32    v35, v9, s[88:89], offset:\off scope:SCOPE_CU
    global_load_u16    v36, v15, s[90:91], offset:\off scope:SCOPE_CU
    global_load_u16    v37, v20, s[90:91], offset:\off scope:SCOPE_CU
    global_load_b32    v38, v8, s[90:91], offset:\off scope:SCOPE_CU
    global_load_b32    v39, v9, s[90:91], offset:\off scope:SCOPE_CU
    global_load_u16    v40, v15, s[92:93], offset:\off scope:SCOPE_CU
    global_load_u16    v41, v20, s[92:93], offset:\off scope:SCOPE_CU
    global_load_b32    v42, v8, s[92:93], offset:\off scope:SCOPE_CU
    global_load_b32    v43, v9, s[92:93], offset:\off scope:SCOPE_CU
.endm

; Load 2x16-col V tiles from private LDS v11 and run WMMA #2 into O[blk_idx*16 + 0..15]
.macro FA4_VQ8_LDS_WMMA2 blk_idx
    s_wait_dscnt       0
    ds_load_b128       v[48:51], v11, offset:0
    ds_load_b128       v[52:55], v11, offset:32
    s_wait_dscnt       1
    v_wmma_f32_16x16x16_f16 v[$(120 + \blk_idx * 16):$(127 + \blk_idx * 16)], v[48:51], v[16:19], v[$(120 + \blk_idx * 16):$(127 + \blk_idx * 16)]
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(120 + \blk_idx * 16):$(127 + \blk_idx * 16)], v[52:55], v[24:27], v[$(120 + \blk_idx * 16):$(127 + \blk_idx * 16)]
    ds_load_b128       v[48:51], v11, offset:1280
    ds_load_b128       v[52:55], v11, offset:1312
    s_wait_dscnt       1
    v_wmma_f32_16x16x16_f16 v[$(128 + \blk_idx * 16):$(135 + \blk_idx * 16)], v[48:51], v[16:19], v[$(128 + \blk_idx * 16):$(135 + \blk_idx * 16)]
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(128 + \blk_idx * 16):$(135 + \blk_idx * 16)], v[52:55], v[24:27], v[$(128 + \blk_idx * 16):$(135 + \blk_idx * 16)]
.endm

; Guarded F16 V tail row load
.macro FA4_VF16_TAIL_LOAD k_off, dst_lo, dst_hi, voff, sbase, boff
    v_add_nc_u32       v49, \k_off, v20
    v_cmp_gt_u32       vcc_lo, s53, v49
    s_and_b32          s58, vcc_lo, s94
    s_and_saveexec_b32 s64, s58
    global_load_b64    v[\dst_lo:\dst_hi], \voff, \sbase, offset:\boff scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
.endm

; Guarded Q8_0 V tail row load
.macro FA4_VQ8_TAIL_LOAD k_off, vd, vq, vdoff, vqoff, sbase, boff
    v_add_nc_u32       v49, \k_off, v21
    v_cmp_gt_u32       vcc_lo, s53, v49
    s_and_saveexec_b32 s64, vcc_lo
    global_load_u16    \vd, \vdoff, \sbase, offset:\boff scope:SCOPE_CU
    global_load_b32    \vq, \vqoff, \sbase, offset:\boff scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
.endm

; ---- Kernel entry ----

    s_load_b128        s[4:7], s[0:1], 0x00 scope:SCOPE_CU  ; ptr_q, ptr_k
    s_load_b128        s[8:11], s[0:1], 0x10 scope:SCOPE_CU  ; ptr_v, ptr_mask
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU  ; ptr_sinks, ptr_dst
    s_load_b128        s[16:19], s[0:1], 0x30 scope:SCOPE_CU  ; dk, dv, nq, nkv
    s_load_b128        s[20:23], s[0:1], 0x40 scope:SCOPE_CU  ; hq, rk2, rv2, rk3
    s_load_b128        s[24:27], s[0:1], 0x50 scope:SCOPE_CU  ; rv3, hm, bm, flags
    s_load_b128        s[28:31], s[0:1], 0x60 scope:SCOPE_CU  ; scale, softcap, alibi_k0, alibi_k1
    s_load_b128        s[32:35], s[0:1], 0x70 scope:SCOPE_CU  ; n_head_log2, q_nb1, q_nb2, q_nb3
    s_load_b128        s[36:39], s[0:1], 0x80 scope:SCOPE_CU  ; k_nb1, k_nb2, k_nb3, v_nb1
    s_load_b128        s[40:43], s[0:1], 0x90 scope:SCOPE_CU  ; v_nb2, v_nb3, m_nb1, m_nb2
    s_load_b128        s[44:47], s[0:1], 0xa0 scope:SCOPE_CU  ; m_nb3, dst_nb1, dst_nb2, dst_nb3
    s_load_b128        s[72:75], s[0:1], 0xb0 scope:SCOPE_CU  ; n_splits, split_kv, partial_bytes, pad
    s_load_b128        s[76:79], s[0:1], 0xc0 scope:SCOPE_CU  ; ptr_bias_tbl, ptr_bias_idx
    s_load_b128        s[80:83], s[0:1], 0xd0 scope:SCOPE_CU  ; bt_nb1, bt_nb2, bi_nb1, pad2
    s_wait_kmcnt       0

    v_and_b32          v40, 31, v0  ; lane (0..31)
    v_and_b32          v1, 15, v40  ; lane_m (0..15)
    v_lshrrev_b32      v2, 4, v40  ; half_l (0..1)
    v_lshrrev_b32      v48, 5, v0
    v_readfirstlane_b32 s48, v48  ; wid (0..3 in 256, 0..1=d_half in 512)
    s_mov_b32          s49, ttmp9  ; split_id
    s_and_b32          s60, ttmp7, 0xffff  ; wg_y
    s_lshr_b32         s51, ttmp7, 16  ; iq3
    s_mov_b32          s67, 0x05040100
    s_mov_b32          s68, 0x07060302
    s_mov_b32          s69, 0xfc00fc00
    s_mov_b32          s70, 0x76543210
    s_mov_b32          s71, 0xfedcba98

.if FA_RDNA4_512
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     dhalf_hi_dims
    s_min_u32          s84, s16, 256
    s_min_u32          s85, s17, 256
    s_branch           dhalf_dims_done
dhalf_hi_dims:
    s_sub_co_u32       s58, s16, 256
    s_cmp_gt_u32       s16, 256
    s_cselect_b32      s84, s58, 0
    s_sub_co_u32       s58, s17, 256
    s_cmp_gt_u32       s17, 256
    s_cselect_b32      s85, s58, 0
dhalf_dims_done:
.else
    s_mov_b32          s84, s16
    s_mov_b32          s85, s17
.endif

    ; total_rows = nq * rk2; tiles_per_kv = (total_rows + 15) >> 4
    s_mul_i32          s62, s18, s21  ; total_rows
    s_add_co_u32       s63, s62, 15
    s_lshr_b32         s63, s63, 4  ; tiles_per_kv
    s_cmp_eq_u32       s63, 1
    s_cbranch_scc0     wgy_div
    s_mov_b32          s50, s60  ; ikv2 = wg_y
    s_mov_b32          s61, 0  ; tile_in_kv = 0
    s_branch           wgy_done
wgy_div:
    FA4_SDIVMOD        s60, s63, s50, s61, wgy_f1, wgy_dn
wgy_done:

    s_lshl_b32         s61, s61, 4  ; tile_in_kv * 16
    v_add_nc_u32       v41, s61, v1  ; r = tile_in_kv*16 + lane_m
    v_cmp_gt_u32       vcc_lo, s62, v41  ; r < total_rows
    s_mov_b32          s52, vcc_lo  ; s_row_valid
    v_mov_b32          v42, 0
    v_cndmask_b32      v41, v42, v41, vcc_lo  ; r_safe
    s_cmp_eq_u32       s18, 1
    s_cbranch_scc0     row_div
    v_mov_b32          v43, 0  ; iq1 = 0
    v_mov_b32          v44, v41  ; local_q = r_safe
    s_branch           row_div_done
row_div:
    FA4_VDIVMOD        v41, s21, v43, v44
row_div_done:
    s_mul_i32          s58, s50, s21  ; ikv2 * rk2
    v_add_nc_u32       v44, s58, v44  ; iq2
    v_lshl_or_b32      v0, v44, 16, v43  ; v0 = iq1 | (iq2 << 16)

    FA4_SDIVMOD        s51, s23, s60, s59, ik3_f1, ik3_dn
    FA4_SDIVMOD        s51, s24, s61, s59, iv3_f1, iv3_dn
    FA4_SDIVMOD        s51, s26, s59, s63, im3_f1, im3_dn

    s_cmp_eq_u32       s25, 1
    s_cbranch_scc0     im2_mod
    v_mov_b32          v45, 0
    s_branch           im2_done
im2_mod:
    FA4_VDIVMOD        v44, s25, v46, v45
im2_done:
    v_mov_b32          v3, 0x3f800000  ; slope = 1.0f
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    v_cmp_gt_u32       vcc_lo, s32, v44  ; iq2 < n_head_log2
    v_add_nc_u32       v48, 1, v44
    v_cvt_f32_u32      v48, v48
    v_mul_f32          v48, s30, v48
    v_subrev_nc_u32    v49, s32, v44
    v_lshl_or_b32      v49, v49, 1, 1
    v_cvt_f32_u32      v49, v49
    v_mul_f32          v49, s31, v49
    v_cndmask_b32      v48, v49, v48, vcc_lo
    v_exp_f32          v3, v48
alibi_done:

    FA4_PTR_ADD_MUL    s4, s5, s51, s35
    FA4_PTR_ADD_MUL    s6, s7, s50, s37
    FA4_PTR_ADD_MUL    s6, s7, s60, s38
    FA4_PTR_ADD_MUL    s8, s9, s50, s40
    FA4_PTR_ADD_MUL    s8, s9, s61, s41
    FA4_PTR_ADD_MUL    s10, s11, s63, s44
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     dst_base_done
    FA4_PTR_ADD_MUL    s14, s15, s51, s47
dst_base_done:
    v_mul_lo_u32       v12, v43, s42
    v_mul_lo_u32       v48, v45, s43
    v_add_nc_u32       v12, v12, v48
    v_lshlrev_b32      v48, 4, v2
    v_add_nc_u32       v12, v12, v48  ; v12 = m_gmem_off
    v_mov_b32          v13, 0
    v_mov_b32          v14, 0
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_setup_done
    s_mul_i32          s60, s51, s18  ; iq3 * nq
    FA4_PTR_ADD_MUL    s76, s77, s60, s81
    FA4_PTR_ADD_MUL    s78, s79, s60, s82
    v_mul_lo_u32       v13, v43, s81
    v_mul_lo_u32       v48, v44, s80
    v_add_nc_u32       v13, v13, v48  ; v13 = v_bt_base
    v_mul_lo_u32       v14, v43, s82  ; v14 = v_bi_base
bias_setup_done:

    ; Pre-load Q into VGPRs v56..v119 as f16x2
.for i, 0, 32
    v_dual_mov_b32 v$(56 + i * 2), 0 :: v_dual_mov_b32 v$(57 + i * 2), 0
.endr
    s_cmp_eq_u32       s84, 0
    s_cbranch_scc1     q_preload_skip
    v_mul_lo_u32       v48, v43, s33  ; iq1 * q_nb1
    v_mul_lo_u32       v49, v44, s34  ; iq2 * q_nb2
    v_add_nc_u32       v48, v48, v49
    v_lshlrev_b32      v49, 5, v2  ; half_l * 32
    v_add_nc_u32       v48, v48, v49
.if FA_RDNA4_512
    s_lshl_b32         s58, s48, 10  ; d_half * 1024 B
    v_add_nc_u32       v48, s58, v48
.endif
    s_and_saveexec_b32 s64, s52  ; guard by s_row_valid
.for i, 0, 16
    global_load_b128   v[40:43], v48, s[4:5], offset:$(i * 64) scope:SCOPE_CU
    global_load_b128   v[44:47], v48, s[4:5], offset:$(i * 64 + 16) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_pk_rtz_f16_f32 v$(56 + i * 4), v40, v41
    v_cvt_pk_rtz_f16_f32 v$(57 + i * 4), v42, v43
    v_cvt_pk_rtz_f16_f32 v$(58 + i * 4), v44, v45
    v_cvt_pk_rtz_f16_f32 v$(59 + i * 4), v46, v47
    .if i < 15
    s_cmp_ge_u32       $((i + 1) * 16), s84
    s_cbranch_scc1     q_preload_done
    .endif
.endr
q_preload_done:
    s_mov_b32          exec_lo, s64
q_preload_skip:

.if FA_RDNA4_512
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc1     kv_dhalf_done
    s_mov_b32          s59, 512  ; F16: 512B
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_dhalf_add
    s_mov_b32          s59, 272  ; Q8_0: 8*34=272B
k_dhalf_add:
    s_add_co_u32       s6, s6, s59
    s_add_co_ci_u32    s7, s7, 0
    s_mov_b32          s59, 512
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_dhalf_add
    s_mov_b32          s59, 272
v_dhalf_add:
    s_add_co_u32       s8, s8, s59
    s_add_co_ci_u32    s9, s9, 0
kv_dhalf_done:
.endif

    v_lshl_or_b32      v40, v2, 4, v1  ; lane (0..31)
    v_mul_lo_u32       v6, v1, s36  ; lane_m * k_nb1
    v_lshlrev_b32      v48, 3, v2  ; half_l * 8
    v_add_nc_u32       v48, 2, v48
    v_add_nc_u32       v7, v6, v48  ; Q8_0 K qs offset
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_off_done
    v_lshlrev_b32      v48, 4, v2  ; half_l * 16
    v_add_nc_u32       v6, v6, v48  ; F16 K offset
k_off_done:
    v_lshrrev_b32      v48, 3, v40  ; kr_pair (0..3)
    v_and_b32          v49, 7, v40  ; c_v (0..7)
    v_lshlrev_b32      v50, 1, v48  ; 2 * kr_pair
    v_mul_lo_u32       v15, v50, s39  ; v_v_soff0 = (2*kr_pair) * v_nb1
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_off_q8
    v_lshlrev_b32      v51, 3, v49  ; c_v * 8
    v_add_nc_u32       v8, v15, v51  ; F16 v_v_off0
    s_branch           v_off_common
v_off_q8:
    v_lshlrev_b32      v51, 2, v49  ; c_v * 4
    v_add_nc_u32       v51, 2, v51
    v_add_nc_u32       v8, v15, v51  ; Q8_0 v_v_off0
v_off_common:
    v_add_nc_u32       v9, s39, v8  ; v_v_off1 = v_v_off0 + v_nb1
    s_mul_i32          s58, s48, 2560  ; wid * 2560
    v_mul_lo_u32       v10, v49, 320
    v_lshlrev_b32      v51, 2, v48
    v_add_nc_u32       v10, v10, v51
    v_add_nc_u32       v10, s58, v10  ; v_lds_wr
    v_mul_lo_u32       v11, v1, 80
    v_lshlrev_b32      v51, 4, v2
    v_add_nc_u32       v11, v11, v51
    v_add_nc_u32       v11, s58, v11  ; v_lds_rd

    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     split_range_setup
    s_mov_b32          s54, 0  ; k_start = 0
    s_mov_b32          s53, s19  ; k_end = nkv
    s_branch           split_range_done
split_range_setup:
    s_mul_i32          s54, s49, s73  ; k_start = split_id * split_kv
    s_add_co_u32       s53, s54, s73
    s_min_u32          s53, s53, s19  ; k_end = min(k_start + split_kv, nkv)
split_range_done:
.if !FA_RDNA4_512
    s_lshl_b32         s58, s48, 5  ; wid * 32
    s_add_co_u32       s54, s54, s58  ; k0 = k_start + wid * 32
.endif
    s_cmp_lt_u32       s54, s53
    s_cbranch_scc0     kv_ptr_init_done
    FA4_PTR_ADD_MUL    s6, s7, s54, s36
    FA4_PTR_ADD_MUL    s8, s9, s54, s39
    s_mov_b32          s60, 2
    FA4_PTR_ADD_MUL    s10, s11, s54, s60
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     kv_ptr_init_done
    s_mov_b32          s60, 4
    FA4_PTR_ADD_MUL    s78, s79, s54, s60
kv_ptr_init_done:
    s_lshl_b32         s66, s36, 4  ; 16 * k_nb1
    s_lshl_b32         s87, s39, 3  ; 8 * v_nb1
.if FA_RDNA4_512
    s_lshl_b32         s56, s36, 5  ; 32 * k_nb1
    s_lshl_b32         s57, s39, 5  ; 32 * v_nb1
    s_mov_b32          s86, 0  ; ping_pong = 0
.else
    s_lshl_b32         s56, s36, 7  ; 128 * k_nb1
    s_lshl_b32         s57, s39, 7  ; 128 * v_nb1
.endif

    v_mov_b32          v4, 0xff800000  ; m = -INF
    v_mov_b32          v5, 0  ; l_sum = 0.0f
.for i, 0, 64
    v_dual_mov_b32 v$(120 + i * 2), 0 :: v_dual_mov_b32 v$(121 + i * 2), 0
.endr

    ; Main KV tile loop
kv_tile_loop:
    s_cmp_lt_u32       s54, s53  ; k0 < k_end
    s_cbranch_scc0     kv_tile_done
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_skip_done
.for i, 0, 4
    v_dual_mov_b32 v$(32 + i * 2), s69 :: v_dual_mov_b32 v$(33 + i * 2), s69
.endr
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58  ; k0 + 32 <= k_end ?
    s_cbranch_scc0     mask_load_tail
    s_and_saveexec_b32 s64, s52
    global_load_b128   v[32:35], v12, s[10:11], offset:0 scope:SCOPE_CU
    global_load_b128   v[36:39], v12, s[10:11], offset:32 scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s64
    s_branch           mask_check_active
mask_load_tail:
    v_lshlrev_b32      v48, 3, v2  ; half_l * 8
    v_add_nc_u32       v48, s54, v48  ; k0 + half_l * 8
    s_and_saveexec_b32 s64, s52
.for i, 0, 8
    .set _mk, (i / 4) * 16 + (i % 4) * 2
    .set _mo, (i / 4) * 32 + (i % 4) * 4
    v_mov_b32          v49, 0xfc00
    v_mov_b32          v50, 0xfc00
    v_add_nc_u32       v51, $(_mk), v48
    v_cmp_gt_u32       vcc_lo, s53, v51
    s_and_saveexec_b32 s65, vcc_lo
    global_load_u16    v49, v12, s[10:11], offset:$(_mo) scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    v_add_nc_u32       v51, $(_mk + 1), v48
    v_cmp_gt_u32       vcc_lo, s53, v51
    s_and_saveexec_b32 s65, vcc_lo
    global_load_u16    v50, v12, s[10:11], offset:$(_mo + 2) scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    s_wait_loadcnt     0
    v_perm_b32         v$(32 + i), v50, v49, s67
.endr
    s_mov_b32          exec_lo, s64
mask_check_active:
    v_xor_b32          v48, s69, v32
.for i, 1, 8
    v_xor_b32          v49, s69, v$(32 + i)
    v_or_b32           v48, v48, v49
.endr
    v_cmp_ne_u32       vcc_lo, 0, v48
    s_cmp_eq_u32       vcc_lo, 0
    s_cbranch_scc1     kv_tile_next  ; all -INF -> skip tile (0 barriers!)
mask_skip_done:

    ; Direct Global -> VGPR -> WMMA #1 (zero LDS for K)
.for i, 0, 8
    v_dual_mov_b32 v$(16 + i * 2), 0 :: v_dual_mov_b32 v$(17 + i * 2), 0
.endr
.if FA_RDNA4_512
    s_cmp_eq_u32       s84, 0
    s_cbranch_scc1     wmma1_done
.endif
    s_add_co_u32       s88, s6, s66
    s_add_co_ci_u32    s89, s7, 0
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_q8_path
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58  ; full 32-row tile?
    s_cbranch_scc0     k_f16_tail
    global_load_b128   v[40:43], v6, s[6:7], offset:0 scope:SCOPE_CU
    global_load_b128   v[44:47], v6, s[88:89], offset:0 scope:SCOPE_CU
.for i, 0, 15
    .set _ca, 40 + (i % 2) * 8
    .set _na, 40 + ((i + 1) % 2) * 8
    s_cmp_ge_u32       $((i + 1) * 16), s84
    s_cbranch_scc1     k_f16_last_$(i)
    global_load_b128   v[$(_na):$(_na + 3)], v6, s[6:7], offset:$((i + 1) * 32) scope:SCOPE_CU
    global_load_b128   v[$(_na + 4):$(_na + 7)], v6, s[88:89], offset:$((i + 1) * 32) scope:SCOPE_CU
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[16:23], v[$(_ca):$(_ca + 3)], v[$(56 + i * 4):$(59 + i * 4)], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[$(_ca + 4):$(_ca + 7)], v[$(56 + i * 4):$(59 + i * 4)], v[24:31]
.endr
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[116:119], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[116:119], v[24:31]
    s_branch           wmma1_done
.for i, 0, 15
    .set _ca, 40 + (i % 2) * 8
k_f16_last_$(i):
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[16:23], v[$(_ca):$(_ca + 3)], v[$(56 + i * 4):$(59 + i * 4)], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[$(_ca + 4):$(_ca + 7)], v[$(56 + i * 4):$(59 + i * 4)], v[24:31]
    s_branch           wmma1_done
.endr
k_f16_tail:
    v_add_nc_u32       v48, s54, v1
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_mov_b32          s94, vcc_lo  ; k0_valid
    v_add_nc_u32       v48, 16, v48
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_mov_b32          s95, vcc_lo  ; k1_valid
.for i, 0, 16
    v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
    v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
    s_and_saveexec_b32 s64, s94
    global_load_b128   v[40:43], v6, s[6:7], offset:$(i * 32) scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
    s_and_saveexec_b32 s64, s95
    global_load_b128   v[44:47], v6, s[88:89], offset:$(i * 32) scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:43], v[$(56 + i * 4):$(59 + i * 4)], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[$(56 + i * 4):$(59 + i * 4)], v[24:31]
    .if i < 15
    s_cmp_ge_u32       $((i + 1) * 16), s84
    s_cbranch_scc1     wmma1_done
    .else
    s_branch           wmma1_done
    .endif
.endr

k_q8_path:
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58  ; full 32-row tile?
    s_cbranch_scc0     k_q8_tail
    global_load_u16    v40, v6, s[6:7], offset:0 scope:SCOPE_CU
    global_load_b64    v[42:43], v7, s[6:7], offset:0 scope:SCOPE_CU
    global_load_b64    v[44:45], v7, s[6:7], offset:16 scope:SCOPE_CU
    global_load_u16    v41, v6, s[88:89], offset:0 scope:SCOPE_CU
    global_load_b64    v[46:47], v7, s[88:89], offset:0 scope:SCOPE_CU
    global_load_b64    v[48:49], v7, s[88:89], offset:16 scope:SCOPE_CU
.for i, 0, 8
    s_wait_loadcnt     3
    v_pack_b32_f16     v40, v40, v40
    FA4_KQ8_DEQUANT_WMMA v42, v43, v40, v[16:23], v[$(56 + i * 8):$(59 + i * 8)]
    FA4_KQ8_DEQUANT_WMMA v44, v45, v40, v[16:23], v[$(60 + i * 8):$(63 + i * 8)]
    .if i < 7
    s_cmp_ge_u32       $((i + 1) * 32), s84
    s_cbranch_scc1     k_q8_last_$(i)
    global_load_u16    v40, v6, s[6:7], offset:$((i + 1) * 34) scope:SCOPE_CU
    global_load_b64    v[42:43], v7, s[6:7], offset:$((i + 1) * 34) scope:SCOPE_CU
    global_load_b64    v[44:45], v7, s[6:7], offset:$((i + 1) * 34 + 16) scope:SCOPE_CU
    s_wait_loadcnt     3
    .else
    s_wait_loadcnt     0
    .endif
    v_pack_b32_f16     v41, v41, v41
    FA4_KQ8_DEQUANT_WMMA v46, v47, v41, v[24:31], v[$(56 + i * 8):$(59 + i * 8)]
    FA4_KQ8_DEQUANT_WMMA v48, v49, v41, v[24:31], v[$(60 + i * 8):$(63 + i * 8)]
    .if i < 7
    global_load_u16    v41, v6, s[88:89], offset:$((i + 1) * 34) scope:SCOPE_CU
    global_load_b64    v[46:47], v7, s[88:89], offset:$((i + 1) * 34) scope:SCOPE_CU
    global_load_b64    v[48:49], v7, s[88:89], offset:$((i + 1) * 34 + 16) scope:SCOPE_CU
    .endif
.endr
    s_branch           wmma1_done
.for i, 0, 7
k_q8_last_$(i):
    s_wait_loadcnt     0
    v_pack_b32_f16     v41, v41, v41
    FA4_KQ8_DEQUANT_WMMA v46, v47, v41, v[24:31], v[$(56 + i * 8):$(59 + i * 8)]
    FA4_KQ8_DEQUANT_WMMA v48, v49, v41, v[24:31], v[$(60 + i * 8):$(63 + i * 8)]
    s_branch           wmma1_done
.endr
k_q8_tail:
    v_add_nc_u32       v48, s54, v1
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_mov_b32          s94, vcc_lo
    v_add_nc_u32       v48, 16, v48
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_mov_b32          s95, vcc_lo
.for i, 0, 8
    v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
    v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
    v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
    s_and_saveexec_b32 s64, s94
    global_load_u16    v40, v6, s[6:7], offset:$(i * 34) scope:SCOPE_CU
    global_load_b64    v[42:43], v7, s[6:7], offset:$(i * 34) scope:SCOPE_CU
    global_load_b64    v[44:45], v7, s[6:7], offset:$(i * 34 + 16) scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
    s_and_saveexec_b32 s64, s95
    global_load_u16    v41, v6, s[88:89], offset:$(i * 34) scope:SCOPE_CU
    global_load_b64    v[46:47], v7, s[88:89], offset:$(i * 34) scope:SCOPE_CU
    global_load_b64    v[48:49], v7, s[88:89], offset:$(i * 34 + 16) scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
    s_wait_loadcnt     0
    v_pack_b32_f16     v40, v40, v40
    FA4_KQ8_DEQUANT_WMMA v42, v43, v40, v[16:23], v[$(56 + i * 8):$(59 + i * 8)]
    FA4_KQ8_DEQUANT_WMMA v44, v45, v40, v[16:23], v[$(60 + i * 8):$(63 + i * 8)]
    v_pack_b32_f16     v41, v41, v41
    FA4_KQ8_DEQUANT_WMMA v46, v47, v41, v[24:31], v[$(56 + i * 8):$(59 + i * 8)]
    FA4_KQ8_DEQUANT_WMMA v48, v49, v41, v[24:31], v[$(60 + i * 8):$(63 + i * 8)]
    .if i < 7
    s_cmp_ge_u32       $((i + 1) * 32), s84
    s_cbranch_scc1     wmma1_done
    .endif
.endr
wmma1_done:
.if FA_RDNA4_512

    ; Cross-wave S = S_lo + S_hi via double-buffered S_buf (1 barrier)
    s_lshl_b32         s58, s86, 12  ; ping_pong * 4096
    s_add_co_u32       s58, s58, 5120  ; slot_base = 5120 + ping_pong*4096
    s_lshl_b32         s59, s48, 11  ; wid * 2048
    s_add_co_u32       s59, s58, s59
    s_xor_b32          s60, s48, 1
    s_lshl_b32         s60, s60, 11  ; (wid^1) * 2048
    s_add_co_u32       s60, s58, s60
    v_lshl_or_b32      v48, v2, 4, v1  ; lane
    v_lshlrev_b32      v48, 6, v48  ; lane * 64
    v_add_nc_u32       v49, s59, v48  ; own S_buf addr
    v_add_nc_u32       v50, s60, v48  ; partner S_buf addr
.for i, 0, 4
    ds_store_b128      v49, v[$(16 + i * 4):$(19 + i * 4)], offset:$(i * 16)
.endr
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
.for i, 0, 4
    ds_load_b128       v[$(40 + i * 4):$(43 + i * 4)], v50, offset:$(i * 16)
.endr
    s_wait_dscnt       0
.for i, 0, 8
    v_dual_add_f32 v$(16 + i * 2), v$(16 + i * 2), v$(40 + i * 2) :: v_dual_add_f32 v$(17 + i * 2), v$(17 + i * 2), v$(41 + i * 2)
.endr
    s_xor_b32          s86, s86, 1  ; toggle ping_pong
.endif

    ; Scale S
    v_mov_b32          v48, s28
    v_mov_b32          v49, s28
.for i, 0, 8
    v_dual_mul_f32 v$(16 + i * 2), v48, v$(16 + i * 2) :: v_dual_mul_f32 v$(17 + i * 2), v49, v$(17 + i * 2)
.endr
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     softcap_done
.for i, 16, 32
    v_and_b32          v48, 0x7fffffff, v$(i)
    v_and_b32          v49, 0x80000000, v$(i)
    v_mul_f32          v48, 0xc038aa3b, v48
    v_exp_f32          v48, v48
    v_sub_f32          v50, 1.0, v48
    v_add_f32          v48, 1.0, v48
    v_rcp_f32          v48, v48
    v_mul_f32          v$(i), v50, v48
    v_or_b32           v$(i), v$(i), v49
    v_mul_f32          v$(i), s29, v$(i)
.endr
softcap_done:
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_apply_done
.for i, 0, 8
    v_cvt_f32_f16      v48, v$(32 + i)
    v_lshrrev_b32      v49, 16, v$(32 + i)
    v_cvt_f32_f16      v49, v49
    v_fma_f32          v$(16 + i * 2), v3, v48, v$(16 + i * 2)
    v_fma_f32          v$(17 + i * 2), v3, v49, v$(17 + i * 2)
.endr
mask_apply_done:
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58
    s_cbranch_scc1     tail_clamp_done
    v_lshlrev_b32      v48, 3, v2  ; half_l * 8
    v_add_nc_u32       v48, s54, v48  ; k0 + half_l * 8
    v_mov_b32          v49, 0xff800000
.for i, 0, 16
    .set _ko, (i / 8) * 16 + (i % 8)
    v_add_nc_u32       v50, $(_ko), v48
    v_cmp_gt_u32       vcc_lo, s53, v50
    v_cndmask_b32      v$(16 + i), v49, v$(16 + i), vcc_lo
.endr
tail_clamp_done:
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_apply_done
    s_and_saveexec_b32 s64, s52
    v_lshlrev_b32      v53, 5, v2  ; half_l * 32
    v_add_nc_u32       v53, v14, v53  ; bi_off = v_bi_base + half_l*32
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58
    s_cbranch_scc0     bias_apply_tail
.for half, 0, 2
    global_load_b128   v[40:43], v53, s[78:79], offset:$(half * 64) scope:SCOPE_CU
    global_load_b128   v[44:47], v53, s[78:79], offset:$(half * 64 + 16) scope:SCOPE_CU
    s_wait_loadcnt     0
    .for j, 0, 8
    v_lshl_add_u32     v$(40 + j), v$(40 + j), 2, v13
    .endr
    .for j, 0, 8
    global_load_b32    v$(32 + j), v$(40 + j), s[76:77], scope:SCOPE_CU
    .endr
    s_wait_loadcnt     0
    .for j, 0, 8
    v_fma_f32          v$(16 + half * 8 + j), v3, v$(32 + j), v$(16 + half * 8 + j)
    .endr
.endr
    s_branch           bias_apply_restore
bias_apply_tail:
    v_lshlrev_b32      v54, 3, v2
    v_add_nc_u32       v54, s54, v54  ; k0 + half_l*8
.for half, 0, 2
    .for j, 0, 4
    v_dual_mov_b32 v$(32 + j * 2), 0 :: v_dual_mov_b32 v$(33 + j * 2), 0
    .endr
    .for j, 0, 8
    v_add_nc_u32       v48, $(half * 16 + j), v54
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_and_saveexec_b32 s65, vcc_lo
    global_load_b32    v$(40 + j), v53, s[78:79], offset:$(half * 64 + j * 4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    .endr
    s_wait_loadcnt     0
    .for j, 0, 8
    v_lshl_add_u32     v$(40 + j), v$(40 + j), 2, v13
    .endr
    .for j, 0, 8
    v_add_nc_u32       v48, $(half * 16 + j), v54
    v_cmp_gt_u32       vcc_lo, s53, v48
    s_and_saveexec_b32 s65, vcc_lo
    global_load_b32    v$(32 + j), v$(40 + j), s[76:77], scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    .endr
    s_wait_loadcnt     0
    .for j, 0, 8
    v_fma_f32          v$(16 + half * 8 + j), v3, v$(32 + j), v$(16 + half * 8 + j)
    .endr
.endr
bias_apply_restore:
    s_mov_b32          exec_lo, s64
bias_apply_done:

    ; Online softmax (32 KV cols)
    v_max_num_f32      v48, v16, v17
    v_max_num_f32      v49, v18, v19
    v_max_num_f32      v50, v20, v21
    v_max_num_f32      v51, v22, v23
    v_max_num_f32      v48, v48, v49
    v_max_num_f32      v50, v50, v51
    v_max_num_f32      v48, v48, v50
    v_max_num_f32      v49, v24, v25
    v_max_num_f32      v50, v26, v27
    v_max_num_f32      v51, v28, v29
    v_max_num_f32      v52, v30, v31
    v_max_num_f32      v49, v49, v50
    v_max_num_f32      v51, v51, v52
    v_max_num_f32      v49, v49, v51
    v_max_num_f32      v48, v48, v49
    v_permlanex16_b32  v49, v48, s70, s71
    v_max_num_f32      v48, v48, v49  ; tile_max
    v_cmp_eq_f32       vcc_lo, 0xff800000, v48
    s_mov_b32          s65, vcc_lo  ; invalid_row_mask (tile_max == -INF)
    v_max_num_f32      v49, v4, v48  ; m_new
    v_cndmask_b32      v49, v49, v4, vcc_lo
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50  ; alpha
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    s_mov_b32          vcc_lo, s65
    v_mov_b32          v53, 0x3f800000
    v_cndmask_b32      v50, v50, v53, vcc_lo
    v_mul_f32          v5, v5, v50  ; l_sum *= alpha
    v_mov_b32          v4, v49  ; m = m_new
    v_mov_b32          v51, v50
    FA4_RESCALE_O      v50, v51, o_rescale_done
o_rescale_done:
    s_mov_b32          vcc_lo, s65
    v_mov_b32          v51, 0
    v_mul_f32          v54, -v49, 0x3fb8aa3b
.for i, 16, 32
    v_fma_f32          v$(i), v$(i), 0x3fb8aa3b, v54
    v_exp_f32          v$(i), v$(i)
    v_cndmask_b32      v$(i), v$(i), v52, vcc_lo
    v_add_f32          v51, v51, v$(i)
.endr
    v_permlanex16_b32  v53, v51, s70, s71
    v_add_f32          v51, v51, v53
    v_add_f32          v5, v5, v51  ; l_sum += tile_sum
.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(16 + i), v$(16 + i * 2), v$(17 + i * 2)
.endr
.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(24 + i), v$(24 + i * 2), v$(25 + i * 2)
.endr

    ; Load V into per-wave private LDS (stride 80 B, 0 barriers) + WMMA #2
.if FA_RDNA4_512
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     wmma2_done
.endif
    s_add_co_u32       s88, s8, s87
    s_add_co_ci_u32    s89, s9, 0
    s_add_co_u32       s90, s88, s87
    s_add_co_ci_u32    s91, s89, 0
    s_add_co_u32       s92, s90, s87
    s_add_co_ci_u32    s93, s91, 0
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_q8_path
    s_and_b32          s58, s85, 31
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_f16_tail
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58
    s_cbranch_scc0     v_f16_tail
    v_and_b32          v52, 7, v1
    v_lshl_or_b32      v52, v2, 3, v52  ; tr_row = (half_l << 3) | (lane & 7)
    v_mul_lo_u32       v55, v52, s39
    v_and_b32          v53, 8, v1
    v_lshl_add_u32     v55, v53, 1, v55  ; v_tr_off = tr_row * v_nb1 + ((lane & 8) << 1)
    global_load_tr_b128 v[28:31], v55, s[8:9], offset:0 scope:SCOPE_CU
    global_load_tr_b128 v[32:35], v55, s[90:91], offset:0 scope:SCOPE_CU
    global_load_tr_b128 v[36:39], v55, s[8:9], offset:32 scope:SCOPE_CU
    global_load_tr_b128 v[40:43], v55, s[90:91], offset:32 scope:SCOPE_CU
.for i, 0, 7
    ; 3-slot rotating register ring: slot s in {0,1,2} -> v[28+s*8 .. 35+s*8]
    .set _s0, (i * 2) % 3
    .set _s1, (i * 2 + 1) % 3
    .set _s2, (i * 2 + 2) % 3
    .set _r0, 28 + _s0 * 8
    .set _r1, 28 + _s1 * 8
    .set _r2, 28 + _s2 * 8
    s_cmp_ge_u32       $((i + 1) * 32), s85
    s_cbranch_scc1     vf16_last_$(i)
    global_load_tr_b128 v[$(_r2):$(_r2 + 3)], v55, s[8:9], offset:$((i + 1) * 64) scope:SCOPE_CU
    global_load_tr_b128 v[$(_r2 + 4):$(_r2 + 7)], v55, s[90:91], offset:$((i + 1) * 64) scope:SCOPE_CU
    s_wait_loadcnt     4
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[$(_r0):$(_r0 + 3)], v[16:19], v[$(120 + i * 16):$(127 + i * 16)]
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[$(_r0 + 4):$(_r0 + 7)], v[24:27], v[$(120 + i * 16):$(127 + i * 16)]
    global_load_tr_b128 v[$(_r0):$(_r0 + 3)], v55, s[8:9], offset:$((i + 1) * 64 + 32) scope:SCOPE_CU
    global_load_tr_b128 v[$(_r0 + 4):$(_r0 + 7)], v55, s[90:91], offset:$((i + 1) * 64 + 32) scope:SCOPE_CU
    s_wait_loadcnt     4
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[$(_r1):$(_r1 + 3)], v[16:19], v[$(128 + i * 16):$(135 + i * 16)]
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[$(_r1 + 4):$(_r1 + 7)], v[24:27], v[$(128 + i * 16):$(135 + i * 16)]
.endr
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[232:239], v[44:47], v[16:19], v[232:239]
    v_wmma_f32_16x16x16_f16 v[232:239], v[48:51], v[24:27], v[232:239]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[240:247], v[28:31], v[16:19], v[240:247]
    v_wmma_f32_16x16x16_f16 v[240:247], v[32:35], v[24:27], v[240:247]
    s_branch           wmma2_done
.for i, 0, 7
    .set _s0, (i * 2) % 3
    .set _s1, (i * 2 + 1) % 3
    .set _r0, 28 + _s0 * 8
    .set _r1, 28 + _s1 * 8
vf16_last_$(i):
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[$(_r0):$(_r0 + 3)], v[16:19], v[$(120 + i * 16):$(127 + i * 16)]
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[$(_r0 + 4):$(_r0 + 7)], v[24:27], v[$(120 + i * 16):$(127 + i * 16)]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[$(_r1):$(_r1 + 3)], v[16:19], v[$(128 + i * 16):$(135 + i * 16)]
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[$(_r1 + 4):$(_r1 + 7)], v[24:27], v[$(128 + i * 16):$(135 + i * 16)]
    s_branch           wmma2_done
.endr
v_f16_tail:
    v_lshl_or_b32      v48, v2, 4, v1
    v_lshrrev_b32      v20, 3, v48
    v_lshlrev_b32      v20, 1, v20
    v_add_nc_u32       v20, s54, v20  ; k0 + 2*kr_pair
    v_and_b32          v21, 7, v1
    v_lshlrev_b32      v21, 2, v21  ; c_v * 4
.for i, 0, 8
    v_add_nc_u32       v48, $(i * 32), v21
    v_cmp_gt_u32       vcc_lo, s85, v48
    s_mov_b32          s94, vcc_lo  ; dim_valid
    .for z, 0, 8
    v_dual_mov_b32 v$(28 + z * 2), 0 :: v_dual_mov_b32 v$(29 + z * 2), 0
    .endr
    FA4_VF16_TAIL_LOAD 0, 28, 29, v8, s[8:9], $(i * 64)
    FA4_VF16_TAIL_LOAD 1, 30, 31, v9, s[8:9], $(i * 64)
    FA4_VF16_TAIL_LOAD 8, 32, 33, v8, s[88:89], $(i * 64)
    FA4_VF16_TAIL_LOAD 9, 34, 35, v9, s[88:89], $(i * 64)
    FA4_VF16_TAIL_LOAD 16, 36, 37, v8, s[90:91], $(i * 64)
    FA4_VF16_TAIL_LOAD 17, 38, 39, v9, s[90:91], $(i * 64)
    FA4_VF16_TAIL_LOAD 24, 40, 41, v8, s[92:93], $(i * 64)
    FA4_VF16_TAIL_LOAD 25, 42, 43, v9, s[92:93], $(i * 64)
    s_wait_loadcnt     0
    s_and_saveexec_b32 s64, s94
    FA4_VF16_TRANSPOSE_STORE v28, v29, v30, v31, 0
    FA4_VF16_TRANSPOSE_STORE v32, v33, v34, v35, 16
    FA4_VF16_TRANSPOSE_STORE v36, v37, v38, v39, 32
    FA4_VF16_TRANSPOSE_STORE v40, v41, v42, v43, 48
    s_mov_b32          exec_lo, s64
    s_wait_dscnt       0
    ds_load_b128       v[40:43], v11, offset:0
    ds_load_b128       v[44:47], v11, offset:32
    s_wait_dscnt       1
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[40:43], v[16:19], v[$(120 + i * 16):$(127 + i * 16)]
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[44:47], v[24:27], v[$(120 + i * 16):$(127 + i * 16)]
    s_cmp_ge_u32       $(i * 32 + 16), s85
    s_cbranch_scc1     wmma2_done
    ds_load_b128       v[48:51], v11, offset:1280
    ds_load_b128       v[52:55], v11, offset:1312
    s_wait_dscnt       1
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[48:51], v[16:19], v[$(128 + i * 16):$(135 + i * 16)]
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[52:55], v[24:27], v[$(128 + i * 16):$(135 + i * 16)]
    .if i < 7
    s_cmp_ge_u32       $((i + 1) * 32), s85
    s_cbranch_scc1     wmma2_done
    .else
    s_branch           wmma2_done
    .endif
.endr

v_q8_path:
    v_add_nc_u32       v20, s39, v15  ; v_v_soff1 = v_v_soff0 + v_nb1
    s_add_co_u32       s58, s54, 32
    s_cmp_ge_u32       s53, s58
    s_cbranch_scc0     v_q8_tail
    FA4_VQ8_LOAD_BLOCK 0
.for i, 0, 8
    s_wait_loadcnt     12
    FA4_VQ8_DEQUANT_STORE v28, v29, v30, v31, 0
    s_wait_loadcnt     8
    FA4_VQ8_DEQUANT_STORE v32, v33, v34, v35, 16
    s_wait_loadcnt     4
    FA4_VQ8_DEQUANT_STORE v36, v37, v38, v39, 32
    s_wait_loadcnt     0
    FA4_VQ8_DEQUANT_STORE v40, v41, v42, v43, 48
    .if i < 7
    s_cmp_ge_u32       $((i + 1) * 32), s85
    s_cbranch_scc1     vq8_last_$(i)
    FA4_VQ8_LOAD_BLOCK $((i + 1) * 34)
    .endif
    FA4_VQ8_LDS_WMMA2  $(i)
.endr
    s_branch           wmma2_done
.for i, 0, 7
vq8_last_$(i):
    FA4_VQ8_LDS_WMMA2  $(i)
    s_branch           wmma2_done
.endr
v_q8_tail:
    v_lshl_or_b32      v48, v2, 4, v1
    v_lshrrev_b32      v21, 3, v48
    v_lshlrev_b32      v21, 1, v21
    v_add_nc_u32       v21, s54, v21  ; k0 + 2*kr_pair
.for i, 0, 8
    .for z, 0, 8
    v_dual_mov_b32 v$(28 + z * 2), 0 :: v_dual_mov_b32 v$(29 + z * 2), 0
    .endr
    FA4_VQ8_TAIL_LOAD  0, v28, v30, v15, v8, s[8:9], $(i * 34)
    FA4_VQ8_TAIL_LOAD  1, v29, v31, v20, v9, s[8:9], $(i * 34)
    FA4_VQ8_TAIL_LOAD  8, v32, v34, v15, v8, s[88:89], $(i * 34)
    FA4_VQ8_TAIL_LOAD  9, v33, v35, v20, v9, s[88:89], $(i * 34)
    FA4_VQ8_TAIL_LOAD  16, v36, v38, v15, v8, s[90:91], $(i * 34)
    FA4_VQ8_TAIL_LOAD  17, v37, v39, v20, v9, s[90:91], $(i * 34)
    FA4_VQ8_TAIL_LOAD  24, v40, v42, v15, v8, s[92:93], $(i * 34)
    FA4_VQ8_TAIL_LOAD  25, v41, v43, v20, v9, s[92:93], $(i * 34)
    s_wait_loadcnt     0
    FA4_VQ8_DEQUANT_STORE v28, v29, v30, v31, 0
    FA4_VQ8_DEQUANT_STORE v32, v33, v34, v35, 16
    FA4_VQ8_DEQUANT_STORE v36, v37, v38, v39, 32
    FA4_VQ8_DEQUANT_STORE v40, v41, v42, v43, 48
    s_wait_dscnt       0
    ds_load_b128       v[40:43], v11, offset:0
    ds_load_b128       v[44:47], v11, offset:32
    ds_load_b128       v[48:51], v11, offset:1280
    ds_load_b128       v[52:55], v11, offset:1312
    s_wait_dscnt       3
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[40:43], v[16:19], v[$(120 + i * 16):$(127 + i * 16)]
    s_wait_dscnt       2
    v_wmma_f32_16x16x16_f16 v[$(120 + i * 16):$(127 + i * 16)], v[44:47], v[24:27], v[$(120 + i * 16):$(127 + i * 16)]
    s_wait_dscnt       1
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[48:51], v[16:19], v[$(128 + i * 16):$(135 + i * 16)]
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(128 + i * 16):$(135 + i * 16)], v[52:55], v[24:27], v[$(128 + i * 16):$(135 + i * 16)]
    .if i < 7
    s_cmp_ge_u32       $((i + 1) * 32), s85
    s_cbranch_scc1     wmma2_done
    .endif
.endr
wmma2_done:

kv_tile_next:
.if FA_RDNA4_512
    s_add_co_u32       s54, s54, 32
.else
    s_add_co_u32       s54, s54, 128
.endif
    s_add_co_u32       s6, s6, s56
    s_add_co_ci_u32    s7, s7, 0
    s_add_co_u32       s8, s8, s57
    s_add_co_ci_u32    s9, s9, 0
.if FA_RDNA4_512
    s_add_co_u32       s10, s10, 64
    s_add_co_ci_u32    s11, s11, 0
    s_add_co_u32       s78, s78, 128
.else
    s_add_co_u32       s10, s10, 256
    s_add_co_ci_u32    s11, s11, 0
    s_add_co_u32       s78, s78, 512
.endif
    s_add_co_ci_u32    s79, s79, 0
    s_branch           kv_tile_loop

kv_tile_done:
.if !FA_RDNA4_512
    ; 4-wave end-of-split online-softmax merge in LDS (10240 B)
    s_barrier_signal   -1
    s_barrier_wait     -1
    v_cmp_eq_u32       vcc_lo, 0, v2
    s_and_saveexec_b32 s64, vcc_lo
    s_lshl_b32         s58, s48, 7  ; wid * 128
    v_lshlrev_b32      v48, 3, v1  ; lane_m * 8
    v_add_nc_u32       v48, s58, v48
    ds_store_b64       v48, v[4:5], offset:0
    s_mov_b32          exec_lo, s64
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    v_lshlrev_b32      v48, 3, v1  ; lane_m * 8
.for w, 0, 4
    ds_load_b64        v[$(16 + w * 2):$(17 + w * 2)], v48, offset:$(w * 128)
.endr
    s_wait_dscnt       0
    v_mov_b32          v49, 0xff800000  ; M_wg
.for w, 0, 4
    v_cmp_lt_f32       vcc_lo, 0, v$(17 + w * 2)
    v_max_num_f32      v50, v49, v$(16 + w * 2)
    v_cndmask_b32      v49, v49, v50, vcc_lo
.endr
    v_mov_b32          v50, 0  ; L_wg
    v_mov_b32          v52, 0
.for w, 0, 4
    v_sub_f32          v$(24 + w), v$(16 + w * 2), v49
    v_mul_f32          v$(24 + w), 0x3fb8aa3b, v$(24 + w)
    v_exp_f32          v$(24 + w), v$(24 + w)
    v_cmp_lt_f32       vcc_lo, 0, v$(17 + w * 2)
    v_cndmask_b32      v$(24 + w), v52, v$(24 + w), vcc_lo
    v_fma_f32          v50, v$(17 + w * 2), v$(24 + w), v50
.endr
    v_mov_b32          v51, v24
.for w, 1, 4
    s_cmp_eq_u32       s48, $(w)
    s_cbranch_scc0     mrg_sc_not$(w)
    v_mov_b32          v51, v$(24 + w)
mrg_sc_not$(w):
.endr
    v_mov_b32          v4, v49
    v_mov_b32          v5, v50
    v_mov_b32          v52, v51
    FA4_RESCALE_O      v52, v51, mrg_oscale_done
mrg_oscale_done:
    v_lshl_or_b32      v48, v2, 4, v1  ; lane
    v_lshlrev_b32      v48, 6, v48  ; lane * 64
    s_lshl_b32         s58, s48, 11  ; wid * 2048
    s_add_co_u32       s58, s58, 512
    v_add_nc_u32       v49, s58, v48  ; own O_lds addr
    v_add_nc_u32       v50, 512, v48  ; wave0 base addr
.for blk, 0, 8
    .if blk > 0
    s_cmp_ge_u32       $(blk * 32), s85
    s_cbranch_scc1     mrg_o_done
    s_barrier_signal   -1
    s_barrier_wait     -1
    .endif
    .for q, 0, 4
    ds_store_b128      v49, v[$(120 + blk * 16 + q * 4):$(123 + blk * 16 + q * 4)], offset:$(q * 16)
    .endr
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     mrg_o_next_$(blk)
    .for w, 1, 4
        .for q, 0, 4
    ds_load_b128       v[$(32 + q * 4):$(35 + q * 4)], v50, offset:$(w * 2048 + q * 16)
        .endr
    s_wait_dscnt       0
        .for p, 0, 8
    v_dual_add_f32 v$(120 + blk * 16 + p * 2), v$(120 + blk * 16 + p * 2), v$(32 + p * 2) :: v_dual_add_f32 v$(121 + blk * 16 + p * 2), v$(121 + blk * 16 + p * 2), v$(33 + p * 2)
        .endr
    .endr
mrg_o_next_$(blk):
.endr
mrg_o_done:
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     epilogue_exit
.endif

    v_and_b32          v43, 0xffff, v0  ; iq1
    v_lshrrev_b32      v44, 16, v0  ; iq2
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_final
    ; Split-KV partial store -> ptr_partials (flash_attn_split_reduce layout)
    s_mul_i32          s58, s51, s20  ; iq3 * hq
    v_add_nc_u32       v48, s58, v44  ; iq3*hq + iq2
    v_mul_lo_u32       v48, v48, s18
    v_add_nc_u32       v48, v48, v43  ; (iq3*hq + iq2)*nq + iq1
    v_mul_lo_u32       v48, v48, s72
    v_add_nc_u32       v48, s49, v48  ; slot
    v_mul_lo_u32       v48, v48, s74  ; slot_byte_off
.if FA_RDNA4_512
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     split_ml_done
.endif
    v_cmp_eq_u32       vcc_lo, 0, v2
    s_and_b32          s58, vcc_lo, s52
    s_and_saveexec_b32 s64, s58
    global_store_b64   v48, v[4:5], s[14:15], offset:0 scope:SCOPE_CU
    s_mov_b32          exec_lo, s64
.if FA_RDNA4_512
split_ml_done:
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     epilogue_wait_exit
    s_lshl_b32         s58, s48, 10  ; d_half * 1024
    v_add_nc_u32       v48, s58, v48
.endif
    v_lshlrev_b32      v49, 5, v2  ; half_l * 32
    v_add_nc_u32       v48, v48, v49
    s_and_saveexec_b32 s64, s52
.for i, 0, 16
    global_store_b128  v48, v[$(120 + i * 8):$(123 + i * 8)], s[14:15], offset:$(i * 64 + 8) scope:SCOPE_CU
    global_store_b128  v48, v[$(124 + i * 8):$(127 + i * 8)], s[14:15], offset:$(i * 64 + 24) scope:SCOPE_CU
    .if i < 15
    s_cmp_ge_u32       $((i + 1) * 16), s85
    s_cbranch_scc1     split_store_done
    .endif
.endr
split_store_done:
    s_mov_b32          exec_lo, s64
    s_branch           epilogue_wait_exit

epilogue_final:
.if FA_RDNA4_512
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     epilogue_exit
.endif
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_no_sinks
    v_lshlrev_b32      v48, 2, v44  ; iq2 * 4
    s_and_saveexec_b32 s64, s52
    global_load_b32    v48, v48, s[12:13], offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s64
    v_max_num_f32      v49, v4, v48  ; m_fin
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50  ; ms
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_sub_f32          v51, v48, v49
    v_mul_f32          v51, 0x3fb8aa3b, v51
    v_exp_f32          v51, v51  ; vs
    v_fma_f32          v5, v5, v50, v51  ; l_sum = l_sum*ms + vs
    v_mov_b32          v51, v50
    FA4_RESCALE_O      v50, v51, epilogue_no_sinks
epilogue_no_sinks:
    v_rcp_f32          v50, v5
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0, v5
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50
    v_mul_lo_u32       v48, v44, s45
    v_mul_lo_u32       v49, v43, s46
    v_add_nc_u32       v48, v48, v49
    v_lshlrev_b32      v49, 5, v2
    v_add_nc_u32       v48, v48, v49
.if FA_RDNA4_512
    s_lshl_b32         s58, s48, 10
    v_add_nc_u32       v48, s58, v48
.endif
    s_and_saveexec_b32 s64, s52
.for i, 0, 16
    .for j, 0, 4
    v_dual_mul_f32 v$(120 + i * 8 + j * 2), v50, v$(120 + i * 8 + j * 2) :: v_dual_mul_f32 v$(121 + i * 8 + j * 2), v51, v$(121 + i * 8 + j * 2)
    .endr
    global_store_b128  v48, v[$(120 + i * 8):$(123 + i * 8)], s[14:15], offset:$(i * 64) scope:SCOPE_CU
    global_store_b128  v48, v[$(124 + i * 8):$(127 + i * 8)], s[14:15], offset:$(i * 64 + 16) scope:SCOPE_CU
    .if i < 15
    s_cmp_ge_u32       $((i + 1) * 16), s85
    s_cbranch_scc1     epilogue_store_done
    .endif
.endr
epilogue_store_done:
    s_mov_b32          exec_lo, s64
epilogue_wait_exit:
    s_wait_storecnt    0
epilogue_exit:
    s_endpgm
