; Shared RDNA4 (gfx1201) WMMA FlashAttention-2 F16 KV Prefill Kernel
; Parameter: FA_RDNA4_F16_512 (0 = DK,DV <= 256, 1 wave; 1 = DK,DV <= 512, 2 waves x D-half)
; BQ=16, BKV=32, zero-LDS K (global_load_b128), zero-LDS V (global_load_tr_b128).
; Kernarg: ka_flash_attn (224 bytes)

.ifndef FA_RDNA4_F16_512
    .error "fa_rdna4_f16_wmma_common.inc: caller must define FA_RDNA4_F16_512 (0 or 1)"
.endif

.macro fa4_f16_sdiv num, den, dst, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 \dst, v48
    s_mul_i32          s58, \dst, \den
    s_cmp_lt_u32       \num, s58
    s_cbranch_scc0     \lbl()_f1
    s_sub_co_u32       \dst, \dst, 1
    s_sub_co_u32       s58, s58, \den
\lbl()_f1:
    s_sub_co_u32       s59, \num, s58
    s_cmp_ge_u32       s59, \den
    s_cbranch_scc0     \lbl()_dn
    s_add_co_u32       \dst, \dst, 1
\lbl()_dn:
.endm

.macro fa4_f16_smod num, den, dst, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s58, v48
    s_mul_i32          s59, s58, \den
    s_cmp_lt_u32       \num, s59
    s_cbranch_scc0     \lbl()_f1
    s_sub_co_u32       s59, s59, \den
\lbl()_f1:
    s_sub_co_u32       \dst, \num, s59
    s_cmp_ge_u32       \dst, \den
    s_cbranch_scc0     \lbl()_dn
    s_sub_co_u32       \dst, \dst, \den
\lbl()_dn:
.endm

.macro fa4_f16_add_ptr64 idx, stride, ptr_lo, ptr_hi, t_lo, t_hi
    v_mov_b32          v48, \idx
    v_mul_lo_u32       v49, v48, \stride
    v_mul_hi_u32       v50, v48, \stride
    v_readfirstlane_b32 \t_lo, v49
    v_readfirstlane_b32 \t_hi, v50
    s_add_co_u32       \ptr_lo, \ptr_lo, \t_lo
    s_add_co_ci_u32    \ptr_hi, \ptr_hi, \t_hi
.endm

.macro fa4_f16_o_rescale exit_lbl
    v_mov_b32          v51, v50
.for i, 0, 16
    v_dual_mul_f32     v$(120+i*8), v50, v$(120+i*8) :: v_dual_mul_f32 v$(121+i*8), v51, v$(121+i*8)
    v_dual_mul_f32     v$(122+i*8), v50, v$(122+i*8) :: v_dual_mul_f32 v$(123+i*8), v51, v$(123+i*8)
    v_dual_mul_f32     v$(124+i*8), v50, v$(124+i*8) :: v_dual_mul_f32 v$(125+i*8), v51, v$(125+i*8)
    v_dual_mul_f32     v$(126+i*8), v50, v$(126+i*8) :: v_dual_mul_f32 v$(127+i*8), v51, v$(127+i*8)
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s75
    s_cbranch_scc1     \exit_lbl
.endif
.endr
.endm

.macro fa4_f16_bias_tail_half k_start, off_base, s_base
.for r, 32, 40
    v_mov_b32          v$(r), 0
.endr
.for k, 0, 8
    v_add_nc_u32       v48, $(\k_start + k), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(40+k), v53, s[78:79], offset:$(\off_base + k*4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
.endr
    s_wait_loadcnt     0
.for k, 0, 8
    v_lshl_add_u32     v$(40+k), v$(40+k), 2, v52
.endr
.for k, 0, 8
    v_add_nc_u32       v48, $(\k_start + k), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(32+k), v$(40+k), s[76:77], scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
.endr
    s_wait_loadcnt     0
.for k, 0, 8
    v_fma_f32          v$(\s_base + k), s60, v$(32+k), v$(\s_base + k)
.endr
.endm

.arch gfx1201
.wg_dims 3
.if FA_RDNA4_F16_512
.lds 8192
.else
.lds 0
.endif

    s_load_b128        s[4:7], s[0:1], 0x00 scope:SCOPE_CU ; ptr_q, ptr_k
    s_load_b128        s[8:11], s[0:1], 0x10 scope:SCOPE_CU ; ptr_v, ptr_mask
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU ; ptr_sinks, ptr_dst
    s_load_b128        s[16:19], s[0:1], 0x30 scope:SCOPE_CU ; dk, dv, nq, nkv
    s_load_b128        s[20:23], s[0:1], 0x40 scope:SCOPE_CU ; hq, rk2, rv2, rk3
    s_load_b128        s[24:27], s[0:1], 0x50 scope:SCOPE_CU ; rv3, hm, bm, flags
    s_load_b128        s[28:31], s[0:1], 0x60 scope:SCOPE_CU ; scale, softcap, alibi_k0, alibi_k1
    s_load_b128        s[32:35], s[0:1], 0x70 scope:SCOPE_CU ; n_head_log2, q_nb1, q_nb2, q_nb3
    s_load_b128        s[36:39], s[0:1], 0x80 scope:SCOPE_CU ; k_nb1, k_nb2, k_nb3, v_nb1
    s_load_b128        s[40:43], s[0:1], 0x90 scope:SCOPE_CU ; v_nb2, v_nb3, m_nb1, m_nb2
    s_load_b128        s[44:47], s[0:1], 0xa0 scope:SCOPE_CU ; m_nb3, dst_nb1, dst_nb2, dst_nb3
    s_load_b128        s[76:79], s[0:1], 0xc0 scope:SCOPE_CU ; ptr_bias_tbl, ptr_bias_idx
    s_load_b128        s[80:83], s[0:1], 0xd0 scope:SCOPE_CU ; bt_nb1, bt_nb2, bi_nb1, pad2
    s_wait_kmcnt       0

    ; Thread / wave / WG coords
    v_and_b32          v1, 31, v0                    ; lane (0..31)
    v_and_b32          v2, 15, v1                    ; lane_m (0..15)
    v_lshrrev_b32      v3, 4, v1                     ; half_l (0..1)
.if FA_RDNA4_F16_512
    v_lshrrev_b32      v48, 5, v0
    v_readfirstlane_b32 s73, v48                     ; d_half = wid (0..1)
    s_cmp_eq_u32       s73, 0
    s_cbranch_scc0     dhalf_hi_dims
    s_min_u32          s74, s16, 256                 ; dk_wave = min(dk, 256)
    s_min_u32          s75, s17, 256                 ; dv_wave = min(dv, 256)
    s_branch           dhalf_dims_done
dhalf_hi_dims:
    s_sub_co_u32       s58, s16, 256
    s_cmp_gt_u32       s16, 256
    s_cselect_b32      s74, s58, 0                   ; dk_wave = max(dk - 256, 0)
    s_sub_co_u32       s58, s17, 256
    s_cmp_gt_u32       s17, 256
    s_cselect_b32      s75, s58, 0                   ; dv_wave = max(dv - 256, 0)
dhalf_dims_done:
.else
    s_mov_b32          s73, 0                        ; d_half = 0
    s_mov_b32          s74, s16                      ; dk_wave = dk
    s_mov_b32          s75, s17                      ; dv_wave = dv
.endif
    s_lshl_b32         s64, ttmp9, 4                 ; q_wave_base = wgid_x * 16
    v_add_nc_u32       v6, s64, v2                   ; q_row = q_wave_base + lane_m
    s_and_b32          s50, ttmp7, 0xffff            ; iq2 (0..hq-1)
    s_lshr_b32         s51, ttmp7, 16                ; iq3 (0..b-1)

    ; Constant selectors in SGPRs
    s_mov_b32          s67, 0x05040100
    s_mov_b32          s68, 0x07060302
    s_mov_b32          s69, 0xfc00fc00
    s_mov_b32          s70, 0x76543210
    s_mov_b32          s71, 0xfedcba98

    fa4_f16_sdiv       s50, s21, s52, ik2
    fa4_f16_sdiv       s50, s22, s53, iv2
    fa4_f16_sdiv       s51, s23, s54, ik3
    fa4_f16_sdiv       s51, s24, s55, iv3
    fa4_f16_smod       s50, s25, s56, im2
    fa4_f16_smod       s51, s26, s57, im3

    s_mov_b32          s60, 0x3f800000
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    s_cmp_lt_u32       s50, s32
    s_cbranch_scc0     alibi_hi
    s_add_co_u32       s58, s50, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s30, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
    s_branch           alibi_done
alibi_hi:
    s_sub_co_u32       s58, s50, s32
    s_lshl_b32         s58, s58, 1
    s_add_co_u32       s58, s58, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s31, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
alibi_done:

    fa4_f16_add_ptr64  s50, s34, s4,  s5,  s58, s59
    fa4_f16_add_ptr64  s51, s35, s4,  s5,  s58, s59
    fa4_f16_add_ptr64  s52, s37, s6,  s7,  s58, s59
    fa4_f16_add_ptr64  s54, s38, s6,  s7,  s58, s59
    fa4_f16_add_ptr64  s53, s40, s8,  s9,  s58, s59
    fa4_f16_add_ptr64  s55, s41, s8,  s9,  s58, s59
    fa4_f16_add_ptr64  s56, s43, s10, s11, s58, s59
    fa4_f16_add_ptr64  s57, s44, s10, s11, s58, s59
    fa4_f16_add_ptr64  s50, s45, s14, s15, s58, s59
    fa4_f16_add_ptr64  s51, s47, s14, s15, s58, s59
.if FA_RDNA4_F16_512
    s_lshl_b32         s58, s73, 9                   ; d_half * 512 bytes
    s_add_co_u32       s6, s6, s58
    s_add_co_ci_u32    s7, s7, 0
    s_add_co_u32       s8, s8, s58
    s_add_co_ci_u32    s9, s9, 0
.endif

    ; Offset ptr_bias_tbl and ptr_bias_idx if (flags & 128)
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_setup_done
    s_mul_i32          s58, s51, s18
    s_add_co_u32       s58, s58, s64                 ; row_qb_wave = iq3 * nq + q_wave_base
    fa4_f16_add_ptr64  s58, s81, s76, s77, s59, s65
    fa4_f16_add_ptr64  s50, s80, s76, s77, s59, s65
    fa4_f16_add_ptr64  s58, s82, s78, s79, s59, s65
bias_setup_done:

    s_lshl_b32         s58, s36, 4                   ; 16 * k_nb1
    s_lshl_b32         s59, s39, 4                   ; 16 * v_nb1
    s_add_co_u32       s84, s6, s58                  ; ptr_k1 lo
    s_add_co_ci_u32    s85, s7, 0                    ; ptr_k1 hi
    s_add_co_u32       s86, s8, s59                  ; ptr_v1 lo
    s_add_co_ci_u32    s87, s9, 0                    ; ptr_v1 hi
    s_lshl_b32         s61, s36, 5                   ; 32 * k_nb1
    s_lshl_b32         s62, s39, 5                   ; 32 * v_nb1

    ; Pre-load Q directly into VGPRs v56..v119 as f16x2
.for r, 56, 120, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s74, 0
    s_cbranch_scc1     q_preload_skip
.endif
    v_mul_lo_u32       v48, v6, s33                  ; q_row * q_nb1
    v_lshlrev_b32      v49, 5, v3                    ; half_l * 32
    v_add_nc_u32       v48, v48, v49
.if FA_RDNA4_F16_512
    s_lshl_b32         s58, s73, 10                  ; d_half * 1024 bytes
    v_add_nc_u32       v48, s58, v48
.endif
    v_cmp_gt_u32       vcc_lo, s18, v6               ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
.for i, 0, 16
    global_load_b128   v[40:43], v48, s[4:5], offset:$(i*64) scope:SCOPE_CU
    global_load_b128   v[44:47], v48, s[4:5], offset:$(i*64+16) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_pk_rtz_f16_f32 v$(56+i*4), v40, v41
    v_cvt_pk_rtz_f16_f32 v$(57+i*4), v42, v43
    v_cvt_pk_rtz_f16_f32 v$(58+i*4), v44, v45
    v_cvt_pk_rtz_f16_f32 v$(59+i*4), v46, v47
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s74
    s_cbranch_scc1     q_preload_done
.endif
.endr
q_preload_done:
    s_mov_b32          exec_lo, s65
.if FA_RDNA4_F16_512
q_preload_skip:
.endif

    ; Precompute K, V_tr, mask, and S_buf offsets
    v_mul_lo_u32       v7, v2, s36                   ; lane_m * k_nb1
    v_lshlrev_b32      v48, 4, v3                    ; half_l * 16
    v_add_nc_u32       v7, v7, v48                   ; k_off = lane_m * k_nb1 + half_l * 16
    v_and_b32          v12, 7, v2
    v_lshl_or_b32      v12, v3, 3, v12               ; tr_row = (half_l << 3) | (lane_m & 7)
    v_and_b32          v13, 8, v2
    v_lshlrev_b32      v13, 1, v13                   ; tr_col_off = (lane_m & 8) << 1
    v_mul_lo_u32       v9, v12, s39
    v_add_nc_u32       v9, v9, v13                   ; v_tr_off = tr_row * v_nb1 + tr_col_off
    v_mul_lo_u32       v11, v6, s42                  ; q_row * m_nb1
    v_add_nc_u32       v11, v11, v48                 ; m_gmem_off = q_row * m_nb1 + half_l * 16
.if FA_RDNA4_F16_512
    s_lshl_b32         s58, s73, 11                  ; d_half * 2048
    v_lshlrev_b32      v48, 6, v1                    ; lane * 64
    v_add_nc_u32       v8, s58, v48                  ; s_lds_wr (buf 0)
    s_xor_b32          s59, s73, 1
    s_lshl_b32         s59, s59, 11                  ; (d_half ^ 1) * 2048
    v_add_nc_u32       v10, s59, v48                 ; s_lds_rd (buf 0)
.endif

    ; Init online softmax state and O accumulators
    v_mov_b32          v4, 0xff800000                ; m = -INF
    v_mov_b32          v5, 0                         ; l_sum = 0.0f
.for r, 120, 248, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr

    ; =====================================================================
    ; Main KV tile loop: k0 = 0; k0 < nkv; k0 += 32
    ; =====================================================================
    s_mov_b32          s63, 0                        ; k0 = 0
kv_tile_loop:
    s_cmp_lt_u32       s63, s19
    s_cbranch_scc0     kv_tile_done

    ; --- Step 4a: Load mask tile and skip all -INF tiles ---
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_skip_done
.for r, 32, 40
    v_mov_b32          v$(r), s69
.endr
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58                      ; k0 + 32 <= nkv ?
    s_cbranch_scc0     mask_load_tail
    v_cmp_gt_u32       vcc_lo, s18, v6               ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
    global_load_b128   v[32:35], v11, s[10:11], offset:0 scope:SCOPE_CU
    global_load_b128   v[36:39], v11, s[10:11], offset:32 scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s65
    s_branch           mask_check_active
mask_load_tail:
    v_lshlrev_b32      v48, 3, v3                    ; half_l * 8
    v_add_nc_u32       v48, s63, v48                 ; k_base = k0 + half_l * 8
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
.for i, 0, 8
    .set _koff, (i / 4) * 16 + (i % 4) * 2
    .set _boff, (i / 4) * 32 + (i % 4) * 4
    v_mov_b32          v49, 0xfc00
    v_mov_b32          v50, 0xfc00
    v_add_nc_u32       v51, $(_koff), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v49, v11, s[10:11], offset:$(_boff) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    v_add_nc_u32       v51, $(_koff + 1), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v50, v11, s[10:11], offset:$(_boff + 2) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    s_wait_loadcnt     0
    v_perm_b32         v$(32+i), v50, v49, s67
.endr
    s_mov_b32          exec_lo, s65
mask_check_active:
    v_xor_b32          v48, s69, v32
.for r, 33, 40
    v_xor_b32          v49, s69, v$(r)
    v_or_b32           v48, v48, v49
.endr
    v_cmp_ne_u32       vcc_lo, 0, v48
    s_cmp_eq_u32       vcc_lo, 0
    s_cbranch_scc1     kv_tile_next
mask_skip_done:

    ; --- Step 4b+4c: Zero-LDS K load + WMMA #1 (S = K @ Q^T) ---
.for r, 16, 32, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s74, 0
    s_cbranch_scc1     wmma1_done
.endif
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58                      ; full 32-row KV tile?
    s_cbranch_scc0     wmma1_tail
    global_load_b128   v[40:43], v7, s[6:7], offset:0 scope:SCOPE_CU
    global_load_b128   v[44:47], v7, s[84:85], offset:0 scope:SCOPE_CU
.for i, 0, 15
    .set _cur_a, 40 + (i % 2) * 8
    .set _cur_b, 44 + (i % 2) * 8
    .set _nxt_a, 40 + ((i + 1) % 2) * 8
    .set _nxt_b, 44 + ((i + 1) % 2) * 8
    .set _q0, 56 + i * 4
    s_cmp_ge_u32       $((i+1)*16), s74
    s_cbranch_scc1     wmma1_last_$(i)
    global_load_b128   v[$(_nxt_a):$(_nxt_a+3)], v7, s[6:7], offset:$((i+1)*32) scope:SCOPE_CU
    global_load_b128   v[$(_nxt_b):$(_nxt_b+3)], v7, s[84:85], offset:$((i+1)*32) scope:SCOPE_CU
    s_wait_loadcnt     3
    v_wmma_f32_16x16x16_f16 v[16:23], v[$(_cur_a):$(_cur_a+3)], v[$(_q0):$(_q0+3)], v[16:23]
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[24:31], v[$(_cur_b):$(_cur_b+3)], v[$(_q0):$(_q0+3)], v[24:31]
.endr
    s_wait_loadcnt     1
    v_wmma_f32_16x16x16_f16 v[16:23], v[48:51], v[116:119], v[16:23]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[24:31], v[52:55], v[116:119], v[24:31]
    s_branch           wmma1_done
.for i, 0, 15
    .set _cur_a, 40 + (i % 2) * 8
    .set _cur_b, 44 + (i % 2) * 8
    .set _q0, 56 + i * 4
wmma1_last_$(i):
    s_wait_loadcnt     1
    v_wmma_f32_16x16x16_f16 v[16:23], v[$(_cur_a):$(_cur_a+3)], v[$(_q0):$(_q0+3)], v[16:23]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[24:31], v[$(_cur_b):$(_cur_b+3)], v[$(_q0):$(_q0+3)], v[24:31]
    s_branch           wmma1_done
.endr
wmma1_tail:
    v_add_nc_u32       v48, s63, v2                  ; k0 + lane_m
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_mov_b32          s58, vcc_lo                   ; k0_valid_mask
    v_add_nc_u32       v49, 16, v48                  ; k0 + 16 + lane_m
    v_cmp_gt_u32       vcc_lo, s19, v49
    s_mov_b32          s59, vcc_lo                   ; k1_valid_mask
.for i, 0, 16
    .set _q0, 56 + i * 4
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32     v42, 0 :: v_dual_mov_b32 v43, 0
    v_dual_mov_b32     v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32     v46, 0 :: v_dual_mov_b32 v47, 0
    s_and_saveexec_b32 s65, s58
    global_load_b128   v[40:43], v7, s[6:7], offset:$(i*32) scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_b128   v[44:47], v7, s[84:85], offset:$(i*32) scope:SCOPE_CU
    s_mov_b32          exec_lo, s65
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:43], v[$(_q0):$(_q0+3)], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[$(_q0):$(_q0+3)], v[24:31]
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s74
    s_cbranch_scc1     wmma1_done
.endif
.endr
wmma1_done:

.if FA_RDNA4_F16_512
    ; Cross-wave sum S = S_lo + S_hi via double-buffered S_buf (1 barrier/tile)
    ds_store_b128      v8, v[16:19], offset:0
    ds_store_b128      v8, v[20:23], offset:16
    ds_store_b128      v8, v[24:27], offset:32
    ds_store_b128      v8, v[28:31], offset:48
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    ds_load_b128       v[40:43], v10, offset:0
    ds_load_b128       v[44:47], v10, offset:16
    ds_load_b128       v[48:51], v10, offset:32
    ds_load_b128       v[52:55], v10, offset:48
    s_wait_dscnt       0
    v_xor_b32          v8, 4096, v8
    v_xor_b32          v10, 4096, v10
.for i, 0, 16, 2
    v_dual_add_f32     v$(16+i), v$(16+i), v$(40+i) :: v_dual_add_f32 v$(17+i), v$(17+i), v$(41+i)
.endr
.endif

    ; --- Step 4d: Scale, softcap, mask, tail clamp, bias, online softmax ---
    v_mov_b32          v48, s28
    v_mov_b32          v49, s28
.for r, 16, 32, 2
    v_dual_mul_f32     v$(r), v48, v$(r) :: v_dual_mul_f32 v$(r+1), v49, v$(r+1)
.endr

    ; Optional logit_softcap (flags & 2)
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     softcap_done
.for r, 16, 32
    v_and_b32          v48, 0x7fffffff, v$(r)
    v_and_b32          v49, 0x80000000, v$(r)
    v_mul_f32          v48, 0xc038aa3b, v48
    v_exp_f32          v48, v48
    v_sub_f32          v50, 1.0, v48
    v_add_f32          v48, 1.0, v48
    v_rcp_f32          v48, v48
    v_mul_f32          v$(r), v50, v48
    v_or_b32           v$(r), v$(r), v49
    v_mul_f32          v$(r), s29, v$(r)
.endr
softcap_done:

    ; Optional mask bias (flags & 1) or tail clamp when unmasked
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_mask_apply
.for i, 0, 8
    v_cvt_f32_f16      v48, v$(32+i)
    v_lshrrev_b32      v49, 16, v$(32+i)
    v_cvt_f32_f16      v49, v49
    v_fma_f32          v$(16+i*2), s60, v48, v$(16+i*2)
    v_fma_f32          v$(17+i*2), s60, v49, v$(17+i*2)
.endr
    s_branch           mask_tail_done
no_mask_apply:
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc1     mask_tail_done
    v_lshlrev_b32      v48, 3, v3
    v_add_nc_u32       v48, s63, v48
    v_mov_b32          v49, 0xff800000
.for i, 0, 16
    .set _koff, (i / 8) * 16 + (i % 8)
    v_add_nc_u32       v50, $(_koff), v48
    v_cmp_gt_u32       vcc_lo, s19, v50
    v_cndmask_b32      v$(16+i), v49, v$(16+i), vcc_lo
.endr
mask_tail_done:

    ; Optional indexed relative position bias (flags & 128)
    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_apply_done
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
    v_mul_lo_u32       v52, v2, s81                  ; lane_m * bt_nb2
    v_mul_lo_u32       v53, v2, s82                  ; lane_m * bi_nb1
    v_lshlrev_b32      v54, 3, v3                    ; half_l * 8
    v_add_nc_u32       v54, s63, v54                 ; k_base = k0 + half_l * 8
    v_lshlrev_b32      v55, 2, v54
    v_add_nc_u32       v53, v53, v55
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc0     bias_apply_tail
.for h, 0, 2
    global_load_b128   v[40:43], v53, s[78:79], offset:$(h*64) scope:SCOPE_CU
    global_load_b128   v[44:47], v53, s[78:79], offset:$(h*64+16) scope:SCOPE_CU
    s_wait_loadcnt     0
.for k, 0, 8
    v_lshl_add_u32     v$(40+k), v$(40+k), 2, v52
.endr
.for k, 0, 8
    global_load_b32    v$(32+k), v$(40+k), s[76:77], scope:SCOPE_CU
.endr
    s_wait_loadcnt     0
.for k, 0, 8
    v_fma_f32          v$(16+h*8+k), s60, v$(32+k), v$(16+h*8+k)
.endr
.endr
    s_branch           bias_apply_restore
bias_apply_tail:
    fa4_f16_bias_tail_half 0,  0,  16
    fa4_f16_bias_tail_half 16, 64, 24
bias_apply_restore:
    s_mov_b32          exec_lo, s65
bias_apply_done:

    ; Row max across all 32 KV cols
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
    v_max_num_f32      v48, v48, v49

    v_cmp_eq_f32       vcc_lo, 0xff800000, v48
    s_mov_b32          s66, vcc_lo
    v_max_num_f32      v49, v4, v48                  ; m_new
    v_cndmask_b32      v49, v49, v4, vcc_lo
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50                      ; alpha
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    s_mov_b32          vcc_lo, s66
    v_mov_b32          v53, 0x3f800000
    v_cndmask_b32      v50, v50, v53, vcc_lo
    v_mul_f32          v5, v5, v50
    v_mov_b32          v4, v49

.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s75, 0
    s_cbranch_scc1     o_rescale_done
.endif
    fa4_f16_o_rescale  o_rescale_done
o_rescale_done:

    ; Compute P = exp2((S - m_new) * LOG2_E) and row sum
    s_mov_b32          vcc_lo, s66
    v_mov_b32          v51, 0
    v_mul_f32          v54, -v49, 0x3fb8aa3b
.for r, 16, 32
    v_fma_f32          v$(r), v$(r), 0x3fb8aa3b, v54
    v_exp_f32          v$(r), v$(r)
    v_cndmask_b32      v$(r), v$(r), v52, vcc_lo
    v_add_f32          v51, v51, v$(r)
.endr
    v_permlanex16_b32  v53, v51, s70, s71
    v_add_f32          v51, v51, v53
    v_add_f32          v5, v5, v51

.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(16+i), v$(16+i*2), v$(17+i*2)
.endr
.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(24+i), v$(24+i*2), v$(25+i*2)
.endr

    ; --- Step 4e+4f: Zero-LDS global_load_tr_b128 V + WMMA #2 (O += V^T @ P^T) ---
.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s75, 0
    s_cbranch_scc1     wmma2_done
.endif
    s_and_b32          s58, s75, 31
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     wmma2_tail
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc0     wmma2_tail
    global_load_tr_b128 v[28:31], v9, s[8:9], offset:0 scope:SCOPE_CU
    global_load_tr_b128 v[32:35], v9, s[8:9], offset:32 scope:SCOPE_CU
    global_load_tr_b128 v[36:39], v9, s[86:87], offset:0 scope:SCOPE_CU
    global_load_tr_b128 v[40:43], v9, s[86:87], offset:32 scope:SCOPE_CU
.for j, 0, 7
    .set _o0, 120 + j * 16
    .set _o1, 128 + j * 16
    s_cmp_ge_u32       $((j+1)*32), s75
    s_cbranch_scc1     wmma2_last_$(j)
.if j % 2 == 0
    global_load_tr_b128 v[44:47], v9, s[8:9], offset:$((j+1)*64) scope:SCOPE_CU
    global_load_tr_b128 v[48:51], v9, s[8:9], offset:$((j+1)*64+32) scope:SCOPE_CU
    global_load_tr_b128 v[52:55], v9, s[86:87], offset:$((j+1)*64) scope:SCOPE_CU
    global_load_tr_b128 v[20:23], v9, s[86:87], offset:$((j+1)*64+32) scope:SCOPE_CU
    s_wait_loadcnt     7
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[28:31], v[16:19], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     6
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[32:35], v[16:19], v[$(_o1):$(_o1+7)]
    s_wait_loadcnt     5
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[36:39], v[24:27], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     4
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[40:43], v[24:27], v[$(_o1):$(_o1+7)]
.else
    global_load_tr_b128 v[28:31], v9, s[8:9], offset:$((j+1)*64) scope:SCOPE_CU
    global_load_tr_b128 v[32:35], v9, s[8:9], offset:$((j+1)*64+32) scope:SCOPE_CU
    global_load_tr_b128 v[36:39], v9, s[86:87], offset:$((j+1)*64) scope:SCOPE_CU
    global_load_tr_b128 v[40:43], v9, s[86:87], offset:$((j+1)*64+32) scope:SCOPE_CU
    s_wait_loadcnt     7
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[44:47], v[16:19], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     6
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[48:51], v[16:19], v[$(_o1):$(_o1+7)]
    s_wait_loadcnt     5
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[52:55], v[24:27], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     4
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[20:23], v[24:27], v[$(_o1):$(_o1+7)]
.endif
.endr
    s_wait_loadcnt     3
    v_wmma_f32_16x16x16_f16 v[232:239], v[44:47], v[16:19], v[232:239]
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[240:247], v[48:51], v[16:19], v[240:247]
    s_wait_loadcnt     1
    v_wmma_f32_16x16x16_f16 v[232:239], v[52:55], v[24:27], v[232:239]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[240:247], v[20:23], v[24:27], v[240:247]
    s_branch           wmma2_done
.for j, 0, 7
    .set _o0, 120 + j * 16
    .set _o1, 128 + j * 16
wmma2_last_$(j):
.if j % 2 == 0
    s_wait_loadcnt     3
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[28:31], v[16:19], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[32:35], v[16:19], v[$(_o1):$(_o1+7)]
    s_wait_loadcnt     1
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[36:39], v[24:27], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[40:43], v[24:27], v[$(_o1):$(_o1+7)]
.else
    s_wait_loadcnt     3
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[44:47], v[16:19], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     2
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[48:51], v[16:19], v[$(_o1):$(_o1+7)]
    s_wait_loadcnt     1
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[52:55], v[24:27], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     0
    v_wmma_f32_16x16x16_f16 v[$(_o1):$(_o1+7)], v[20:23], v[24:27], v[$(_o1):$(_o1+7)]
.endif
    s_branch           wmma2_done
.endr
wmma2_tail:
    s_sub_co_u32       s58, s19, s63                 ; rem = nkv - k0 (>= 1)
    s_sub_co_u32       s59, s58, 1
    s_min_u32          s59, s59, 15                  ; max_r0 = min(rem - 1, 15)
    v_min_u32          v49, s59, v12
    v_mul_lo_u32       v14, v49, s39
    v_add_nc_u32       v14, v14, v13                 ; v_tr_off0_tail
    v_lshlrev_b32      v48, 3, v3                    ; half_l * 8
    v_mov_b32          v50, 0
    v_mov_b32          v51, 0x0000ffff
    v_mov_b32          v52, 0xffff0000
.for i, 0, 4
    v_add_nc_u32       v49, $(i*2), v48
    v_cmp_gt_u32       vcc_lo, s58, v49
    v_cndmask_b32      v$(32+i), v50, v51, vcc_lo
    v_add_nc_u32       v49, $(i*2+1), v48
    v_cmp_gt_u32       vcc_lo, s58, v49
    v_cndmask_b32      v53, v50, v52, vcc_lo
    v_or_b32           v$(32+i), v$(32+i), v53
.endr
    s_cmp_gt_u32       s58, 16
    s_cbranch_scc0     wmma2_tail_v0_only
    s_sub_co_u32       s59, s58, 16                  ; rem1 = rem - 16 (>= 1)
    s_sub_co_u32       s66, s59, 1
    s_min_u32          s66, s66, 15                  ; max_r1 = min(rem1 - 1, 15)
    v_min_u32          v49, s66, v12
    v_mul_lo_u32       v15, v49, s39
    v_add_nc_u32       v15, v15, v13                 ; v_tr_off1_tail
.for i, 0, 4
    v_add_nc_u32       v49, $(i*2), v48
    v_cmp_gt_u32       vcc_lo, s59, v49
    v_cndmask_b32      v$(36+i), v50, v51, vcc_lo
    v_add_nc_u32       v49, $(i*2+1), v48
    v_cmp_gt_u32       vcc_lo, s59, v49
    v_cndmask_b32      v53, v50, v52, vcc_lo
    v_or_b32           v$(36+i), v$(36+i), v53
.endr
.for i, 0, 16
    .set _o0, 120 + i * 8
    global_load_tr_b128 v[40:43], v14, s[8:9], offset:$(i*32) scope:SCOPE_CU
    global_load_tr_b128 v[44:47], v15, s[86:87], offset:$(i*32) scope:SCOPE_CU
    s_wait_loadcnt     1
    v_and_b32          v40, v40, v32
    v_and_b32          v41, v41, v33
    v_and_b32          v42, v42, v34
    v_and_b32          v43, v43, v35
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[40:43], v[16:19], v[$(_o0):$(_o0+7)]
    s_wait_loadcnt     0
    v_and_b32          v44, v44, v36
    v_and_b32          v45, v45, v37
    v_and_b32          v46, v46, v38
    v_and_b32          v47, v47, v39
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[44:47], v[24:27], v[$(_o0):$(_o0+7)]
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s75
    s_cbranch_scc1     wmma2_done
.endif
.endr
    s_branch           wmma2_done
wmma2_tail_v0_only:
.for i, 0, 16
    .set _o0, 120 + i * 8
    global_load_tr_b128 v[40:43], v14, s[8:9], offset:$(i*32) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_and_b32          v40, v40, v32
    v_and_b32          v41, v41, v33
    v_and_b32          v42, v42, v34
    v_and_b32          v43, v43, v35
    v_wmma_f32_16x16x16_f16 v[$(_o0):$(_o0+7)], v[40:43], v[16:19], v[$(_o0):$(_o0+7)]
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s75
    s_cbranch_scc1     wmma2_done
.endif
.endr
wmma2_done:

kv_tile_next:
    s_add_co_u32       s63, s63, 32
    s_add_co_u32       s6, s6, s61
    s_add_co_ci_u32    s7, s7, 0
    s_add_co_u32       s84, s84, s61
    s_add_co_ci_u32    s85, s85, 0
    s_add_co_u32       s8, s8, s62
    s_add_co_ci_u32    s9, s9, 0
    s_add_co_u32       s86, s86, s62
    s_add_co_ci_u32    s87, s87, 0
    s_add_co_u32       s10, s10, 64
    s_add_co_ci_u32    s11, s11, 0
    s_branch           kv_tile_loop

kv_tile_done:
    ; --- Epilogue: optional sinks ---
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_no_sinks
    s_lshl_b32         s58, s50, 2
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s59, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v48, s59                      ; sink
    v_max_num_f32      v49, v4, v48                  ; m_fin
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50                      ; ms
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_sub_f32          v51, v48, v49
    v_mul_f32          v51, 0x3fb8aa3b, v51
    v_exp_f32          v51, v51                      ; vs
    v_fma_f32          v5, v5, v50, v51
.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s75, 0
    s_cbranch_scc1     epilogue_no_sinks
.endif
    fa4_f16_o_rescale  epilogue_no_sinks
epilogue_no_sinks:
.if FA_RDNA4_F16_512
    s_cmp_eq_u32       s75, 0
    s_cbranch_scc1     epilogue_exit
.endif

    ; S_inv = (l_sum == 0.0f) ? 0.0f : 1.0f / l_sum
    v_rcp_f32          v50, v5
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0, v5
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50

    ; Normalize O and store coalesced b128 to dst
    v_mul_lo_u32       v48, v6, s46                  ; q_row * dst_nb2
    v_lshlrev_b32      v49, 5, v3                    ; half_l * 32
    v_add_nc_u32       v48, v48, v49
.if FA_RDNA4_F16_512
    s_lshl_b32         s58, s73, 10                  ; d_half * 1024 bytes
    v_add_nc_u32       v48, s58, v48
.endif
    v_cmp_gt_u32       vcc_lo, s18, v6               ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
.for i, 0, 16
    .set _o0, 120 + i * 8
    v_dual_mul_f32     v$(_o0), v50, v$(_o0) :: v_dual_mul_f32 v$(_o0+1), v51, v$(_o0+1)
    v_dual_mul_f32     v$(_o0+2), v50, v$(_o0+2) :: v_dual_mul_f32 v$(_o0+3), v51, v$(_o0+3)
    v_dual_mul_f32     v$(_o0+4), v50, v$(_o0+4) :: v_dual_mul_f32 v$(_o0+5), v51, v$(_o0+5)
    v_dual_mul_f32     v$(_o0+6), v50, v$(_o0+6) :: v_dual_mul_f32 v$(_o0+7), v51, v$(_o0+7)
    global_store_b128  v48, v[$(_o0):$(_o0+3)], s[14:15], offset:$(i*64) scope:SCOPE_CU
    global_store_b128  v48, v[$(_o0+4):$(_o0+7)], s[14:15], offset:$(i*64+16) scope:SCOPE_CU
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s75
    s_cbranch_scc1     epilogue_store_done
.endif
.endr
epilogue_store_done:
    s_mov_b32          exec_lo, s65
    s_wait_storecnt    0
.if FA_RDNA4_F16_512
epilogue_exit:
.endif
    s_endpgm
