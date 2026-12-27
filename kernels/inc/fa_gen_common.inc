; Shared parameterized RDNA4 (gfx1201) General / Large-D FlashAttention-2 Kernel
; Supports unlimited DK, all 11 KV types (F16, BF16, F32, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, Q1_0, TQ2_0), F32/F16 Q.
; Included by:
;   flash_attn_gen_vec.spasm  (.set IS_LARGE_D, 0  -- 4-wave LDS O buffer, DV <= 512, split-KV)
;   flash_attn_large_d.spasm  (.set IS_LARGE_D, 1  -- 1-wave global O buffer, unlimited DV)

.macro FA_GEN_UDIV num, den, q_out, lbl_f1, lbl_dn
    v_cvt_f32_u32      v16, \num
    v_cvt_f32_u32      v17, \den
    v_rcp_f32          v17, v17
    v_mul_f32          v16, v16, v17
    v_cvt_u32_f32      v16, v16
    v_readfirstlane_b32 \q_out, v16
    s_mul_i32          s58, \q_out, \den
    s_cmp_lt_u32       \num, s58
    s_cbranch_scc0     \lbl_f1
    s_sub_co_u32       \q_out, \q_out, 1
    s_sub_co_u32       s58, s58, \den
\lbl_f1:
    s_sub_co_u32       s59, \num, s58
    s_cmp_ge_u32       s59, \den
    s_cbranch_scc0     \lbl_dn
    s_add_co_u32       \q_out, \q_out, 1
\lbl_dn:
.endm

.macro FA_GEN_UMOD num, den, r_out, lbl_f1, lbl_dn
    v_cvt_f32_u32      v16, \num
    v_cvt_f32_u32      v17, \den
    v_rcp_f32          v17, v17
    v_mul_f32          v16, v16, v17
    v_cvt_u32_f32      v16, v16
    v_readfirstlane_b32 s58, v16
    s_mul_i32          s59, s58, \den
    s_cmp_lt_u32       \num, s59
    s_cbranch_scc0     \lbl_f1
    s_sub_co_u32       s59, s59, \den
\lbl_f1:
    s_sub_co_u32       \r_out, \num, s59
    s_cmp_ge_u32       \r_out, \den
    s_cbranch_scc0     \lbl_dn
    s_sub_co_u32       \r_out, \r_out, \den
\lbl_dn:
.endm

.macro FA_GEN_PTR_ADD64 plo, phi, idx, stride
    v_mov_b32          v16, \idx
    v_mul_lo_u32       v17, v16, \stride
    v_mul_hi_u32       v18, v16, \stride
    v_readfirstlane_b32 s58, v17
    v_readfirstlane_b32 s59, v18
    s_add_co_u32       \plo, \plo, s58
    s_add_co_ci_u32    \phi, \phi, s59
.endm

; Dequantize 32 elements (1 per lane) of K or V from any of the 11 KV types into v14
.macro FA_GEN_DEQUANT_11 type_s, ptr_lo, ptr_hi, pfx
    s_cmp_eq_u32       \type_s, 0
    s_cbranch_scc1     \pfx()_t0
    s_cmp_eq_u32       \type_s, 2
    s_cbranch_scc1     \pfx()_t2
    s_cmp_eq_u32       \type_s, 3
    s_cbranch_scc1     \pfx()_t3
    s_cmp_eq_u32       \type_s, 4
    s_cbranch_scc1     \pfx()_t4
    s_cmp_eq_u32       \type_s, 5
    s_cbranch_scc1     \pfx()_t5
    s_cmp_eq_u32       \type_s, 6
    s_cbranch_scc1     \pfx()_t6
    s_cmp_eq_u32       \type_s, 7
    s_cbranch_scc1     \pfx()_t7
    s_cmp_eq_u32       \type_s, 1
    s_cbranch_scc1     \pfx()_t1
    s_cmp_eq_u32       \type_s, 8
    s_cbranch_scc1     \pfx()_t8
    s_cmp_eq_u32       \type_s, 9
    s_cbranch_scc1     \pfx()_t9
    s_branch           \pfx()_t10
\pfx()_t0:
    v_lshlrev_b32      v17, 1, v16
    global_load_u16    v14, v17, s[\ptr_lo:\ptr_hi] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v14, v14
    s_branch           \pfx()_done
\pfx()_t1:
    v_lshlrev_b32      v17, 1, v16
    global_load_u16    v14, v17, s[\ptr_lo:\ptr_hi] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshlrev_b32      v14, 16, v14
    s_branch           \pfx()_done
\pfx()_t2:
    v_lshlrev_b32      v17, 2, v16
    global_load_b32    v14, v17, s[\ptr_lo:\ptr_hi] scope:SCOPE_CU
    s_wait_loadcnt     0
    s_branch           \pfx()_done
\pfx()_t3:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 34
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 2, v1
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_i8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_cvt_f32_i32      v20, v20
    v_mul_f32          v14, v20, v19
    s_branch           \pfx()_done
\pfx()_t4:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 18
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 2, v2
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_lshrrev_b32      v20, v3, v20
    v_and_b32          v20, 15, v20
    v_add_nc_u32       v20, -8, v20
    v_cvt_f32_i32      v20, v20
    v_mul_f32          v14, v20, v19
    s_branch           \pfx()_done
\pfx()_t5:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 20
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 4, v2
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_u16    v21, v17, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_cvt_f32_f16      v21, v21
    v_lshrrev_b32      v20, v3, v20
    v_and_b32          v20, 15, v20
    v_cvt_f32_u32      v20, v20
    v_fma_f32          v14, v20, v19, v21
    s_branch           \pfx()_done
\pfx()_t6:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 22
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 6, v2
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_b32    v21, v17, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_lshrrev_b32      v20, v3, v20
    v_and_b32          v20, 15, v20
    v_bfe_u32          v21, v21, v1, 1
    v_lshl_or_b32      v20, v21, 4, v20
    v_add_nc_u32       v20, -16, v20
    v_cvt_f32_i32      v20, v20
    v_mul_f32          v14, v20, v19
    s_branch           \pfx()_done
\pfx()_t7:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 24
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 8, v2
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_u16    v22, v17, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    global_load_b32    v21, v17, s[\ptr_lo:\ptr_hi] offset:4 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_cvt_f32_f16      v22, v22
    v_lshrrev_b32      v20, v3, v20
    v_and_b32          v20, 15, v20
    v_bfe_u32          v21, v21, v1, 1
    v_lshl_or_b32      v20, v21, 4, v20
    v_cvt_f32_u32      v20, v20
    v_fma_f32          v14, v20, v19, v22
    s_branch           \pfx()_done
\pfx()_t8:
    s_lshr_b32         s58, s55, 5
    s_mul_i32          s58, s58, 18
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, 2, v2
    v_add_nc_u32       v18, s58, v18
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_lshrrev_b32      v20, v3, v20
    v_and_b32          v20, 15, v20
    v_and_b32          v21, 7, v20
    v_perm_b32         v22, v27, v26, v21
    v_perm_b32         v21, v29, v28, v21
    v_cmp_lt_u32       vcc_lo, 7, v20
    v_cndmask_b32      v21, v22, v21, vcc_lo
    v_bfe_i32          v21, v21, 0, 8
    v_cvt_f32_i32      v21, v21
    v_mul_f32          v14, v21, v19
    s_branch           \pfx()_done
\pfx()_t9:
    s_lshr_b32         s58, s55, 7
    s_mul_i32          s58, s58, 18
    s_lshr_b32         s59, s55, 5
    s_and_b32          s59, s59, 3
    s_lshl_b32         s59, s59, 2
    s_add_co_u32       s59, s59, 2
    s_add_co_u32       s59, s58, s59
    v_mov_b32          v17, s58
    v_mov_b32          v18, s59
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_b32    v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_xor_b32          v21, 0x80000000, v19
    v_bfe_u32          v20, v20, v1, 1
    v_cmp_eq_u32       vcc_lo, 0, v20
    v_cndmask_b32      v14, v19, v21, vcc_lo
    s_branch           \pfx()_done
\pfx()_t10:
    s_lshr_b32         s58, s55, 6
    s_mul_i32          s58, s58, 18
    s_lshr_b32         s59, s55, 5
    s_and_b32          s59, s59, 1
    s_lshl_b32         s59, s59, 3
    s_add_co_u32       s59, s59, 2
    s_add_co_u32       s59, s58, s59
    v_mov_b32          v17, s58
    v_add_nc_u32       v18, s59, v4
    global_load_u16    v19, v17, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_u8     v20, v18, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v19, v19
    v_lshrrev_b32      v20, v5, v20
    v_and_b32          v20, 3, v20
    v_add_nc_u32       v20, -1, v20
    v_cvt_f32_i32      v20, v20
    v_mul_f32          v14, v20, v19
\pfx()_done:
.endm

; --- Kernel Body ---

.arch gfx1201
.wg_dims 3
.if IS_LARGE_D
.lds 0
.else
.lds 8256
.endif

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
    v_and_b32          v2, 15, v1          ; lane & 15
    v_lshrrev_b32      v3, 4, v1
    v_lshlrev_b32      v3, 2, v3           ; (lane >= 16) ? 4 : 0
    v_lshrrev_b32      v4, 2, v1           ; lane >> 2 (0..7)
    v_and_b32          v5, 3, v1
    v_lshlrev_b32      v5, 1, v5           ; (lane & 3) * 2
    v_lshlrev_b32      v7, 2, v1           ; lane * 4
    v_mov_b32          v26, 0xbfad9881     ; IQ4_NL LUT[0..3]
    v_mov_b32          v27, 0xf6eaddcf     ; IQ4_NL LUT[4..7]
    v_mov_b32          v28, 0x26190d01     ; IQ4_NL LUT[8..11]
    v_mov_b32          v29, 0x71594535     ; IQ4_NL LUT[12..15]
    s_mov_b32          s64, 0x76543210
    s_mov_b32          s65, 0xfedcba98

.if IS_LARGE_D
    s_mov_b32          s48, 0              ; wid = 0
    s_mov_b32          s49, ttmp9          ; iq1
    s_mov_b32          s72, 0              ; split_id
    s_mov_b32          s73, 0              ; ik_start
    s_mov_b32          s74, s19            ; ik_end = nkv
.else
    v_lshrrev_b32      v16, 5, v0
    v_readfirstlane_b32 s48, v16           ; wid (0..3)
    s_lshl_b32         s58, s48, 11        ; wid * 2048
    v_add_nc_u32       v6, s58, v7         ; wid * 2048 + lane * 4
    s_mov_b32          s49, ttmp9          ; iq1
    s_mov_b32          s72, 0              ; split_id
    s_mov_b32          s73, 0              ; ik_start
    s_mov_b32          s74, s19            ; ik_end = nkv
    s_and_b32          s58, s27, 64        ; SPLIT_KV
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     split_setup_done
    FA_GEN_UDIV        ttmp9, s68, s49, sp_div_f1, sp_div_dn
    s_mul_i32          s58, s49, s68
    s_sub_co_u32       s72, ttmp9, s58     ; split_id
    s_mul_i32          s73, s72, s69       ; ik_start
    s_add_co_u32       s74, s73, s69
    s_min_u32          s74, s74, s19       ; ik_end
split_setup_done:
.endif
    s_and_b32          s50, ttmp7, 0xffff  ; iq2 (0..hq-1)
    s_lshr_b32         s51, ttmp7, 16      ; iq3 (0..b-1)

    FA_GEN_UDIV        s50, s21, s52, ik2_f1, ik2_dn
    FA_GEN_UDIV        s50, s22, s53, iv2_f1, iv2_dn
    FA_GEN_UDIV        s51, s23, s54, ik3_f1, ik3_dn
    FA_GEN_UDIV        s51, s24, s55, iv3_f1, iv3_dn
    FA_GEN_UMOD        s50, s25, s56, im2_f1, im2_dn
    FA_GEN_UMOD        s51, s26, s57, im3_f1, im3_dn

    s_mov_b32          s60, 0x3f800000
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    s_cmp_lt_u32       s50, s32
    s_cbranch_scc0     alibi_hi
    s_add_co_u32       s58, s50, 1
    v_cvt_f32_u32      v16, s58
    v_mul_f32          v16, s30, v16
    v_exp_f32          v16, v16
    v_readfirstlane_b32 s60, v16
    s_branch           alibi_done
alibi_hi:
    s_sub_co_u32       s58, s50, s32
    s_lshl_b32         s58, s58, 1
    s_add_co_u32       s58, s58, 1
    v_cvt_f32_u32      v16, s58
    v_mul_f32          v16, s31, v16
    v_exp_f32          v16, v16
    v_readfirstlane_b32 s60, v16
alibi_done:

    FA_GEN_PTR_ADD64   s4, s5, s49, s33
    FA_GEN_PTR_ADD64   s4, s5, s50, s34
    FA_GEN_PTR_ADD64   s4, s5, s51, s35
    s_add_co_u32       s63, s73, s48       ; ik0 = ik_start + wid
    FA_GEN_PTR_ADD64   s6, s7, s63, s36
    FA_GEN_PTR_ADD64   s6, s7, s52, s37
    FA_GEN_PTR_ADD64   s6, s7, s54, s38
    FA_GEN_PTR_ADD64   s8, s9, s63, s39
    FA_GEN_PTR_ADD64   s8, s9, s53, s40
    FA_GEN_PTR_ADD64   s8, s9, s55, s41
    FA_GEN_PTR_ADD64   s10, s11, s49, s42
    FA_GEN_PTR_ADD64   s10, s11, s56, s43
    FA_GEN_PTR_ADD64   s10, s11, s57, s44

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_ptr_done
    s_mul_i32          s66, s51, s18       ; iq3 * nq
    s_add_co_u32       s66, s66, s49       ; row_qb = iq3 * nq + iq1
    FA_GEN_PTR_ADD64   s76, s77, s66, s81
    FA_GEN_PTR_ADD64   s76, s77, s50, s80
    FA_GEN_PTR_ADD64   s78, s79, s66, s82
bias_ptr_done:

.if IS_LARGE_D
    FA_GEN_PTR_ADD64   s14, s15, s50, s45
    FA_GEN_PTR_ADD64   s14, s15, s49, s46
    FA_GEN_PTR_ADD64   s14, s15, s51, s47
.else
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     dst_off_split
    FA_GEN_PTR_ADD64   s14, s15, s50, s45
    FA_GEN_PTR_ADD64   s14, s15, s49, s46
    FA_GEN_PTR_ADD64   s14, s15, s51, s47
    s_branch           dst_off_done
dst_off_split:
    s_mul_i32          s58, s51, s20
    s_add_co_u32       s58, s58, s50
    s_mul_i32          s58, s58, s18
    s_add_co_u32       s58, s58, s49
    s_mul_i32          s58, s58, s68
    s_add_co_u32       s58, s58, s72
    FA_GEN_PTR_ADD64   s14, s15, s58, s70
dst_off_done:
.endif

    s_lshr_b32         s52, s27, 16
    s_and_b32          s52, s52, 15        ; k_type (0..10)
    s_lshr_b32         s53, s27, 20
    s_and_b32          s53, s53, 15        ; v_type (0..10)
    s_and_b32          s54, s27, 4096      ; q_f16
.if IS_LARGE_D
    s_mov_b32          s56, s36            ; step_k_lo = k_nb1
    s_mov_b32          s57, 0              ; step_k_hi = 0
    s_mov_b32          s61, s39            ; step_v_lo = v_nb1
    s_mov_b32          s62, 0              ; step_v_hi = 0
.else
    s_lshl_b32         s56, s36, 2         ; (4 * k_nb1)_lo
    s_lshr_b32         s57, s36, 30        ; (4 * k_nb1)_hi
    s_lshl_b32         s61, s39, 2         ; (4 * v_nb1)_lo
    s_lshr_b32         s62, s39, 30        ; (4 * v_nb1)_hi
.endif
    v_mov_b32          v8, 0xff800000      ; m = -INF
    v_mov_b32          v9, 0               ; l = 0.0f
    v_mov_b32          v17, 0
    s_mov_b32          s55, 0
zero_o_loop:
    s_cmp_lt_u32       s55, s17
    s_cbranch_scc0     zero_o_done
    v_add_nc_u32       v16, s55, v1        ; col = d + lane
    v_cmp_gt_u32       vcc_lo, s17, v16
    s_and_saveexec_b32 s75, vcc_lo
.if IS_LARGE_D
    v_lshlrev_b32      v18, 2, v16
    global_store_b32   v18, v17, s[14:15] scope:SCOPE_CU
.else
    s_lshl_b32         s58, s55, 2
    v_add_nc_u32       v18, s58, v6        ; wid*2048 + (d+lane)*4
    ds_store_b32       v18, v17 offset:0
.endif
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           zero_o_loop
zero_o_done:
.if IS_LARGE_D
    s_wait_storecnt    0
.else
    s_wait_dscnt       0
.endif

    ; Main KV token loop
kv_loop:
    s_cmp_lt_u32       s63, s74
    s_cbranch_scc0     kv_loop_done

    ; Load mask + ALiBi + optional indexed bias; fast-skip -INF
    v_mov_b32          v11, 0              ; bias_sum = 0.0f
    s_and_b32          s58, s27, 1         ; has_mask
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_done
    s_lshl_b32         s58, s63, 1         ; ik * 2
    v_mov_b32          v16, s58
    global_load_u16    v11, v16, s[10:11] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v11, v11
    v_readfirstlane_b32 s58, v11
    s_cmp_eq_u32       s58, 0xff800000     ; mask == -INF -> skip token!
    s_cbranch_scc1     kv_next
    v_mul_f32          v11, s60, v11       ; * alibi_slope
mask_done:
    s_and_b32          s58, s27, 128       ; has_bias
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     ibias_done
    s_lshl_b32         s58, s63, 2         ; ik * 4
    v_mov_b32          v16, s58
    global_load_b32    v17, v16, s[78:79] scope:SCOPE_CU ; bias_idx
    s_wait_loadcnt     0
    v_lshlrev_b32      v17, 2, v17
    global_load_b32    v17, v17, s[76:77] scope:SCOPE_CU ; bias_val
    s_wait_loadcnt     0
    v_add_f32          v11, v11, v17
ibias_done:

    ; Dot product s = dot(Q, K[ik]) streaming d = 0, 32, ... < dk
    v_mov_b32          v10, 0              ; dot_acc
    s_mov_b32          s55, 0
k_dot_loop:
    s_cmp_lt_u32       s55, s16
    s_cbranch_scc0     k_dot_done
    v_add_nc_u32       v16, s55, v1        ; col = d + lane
    v_mov_b32          v14, 0
    v_mov_b32          v15, 0
    v_cmp_gt_u32       vcc_lo, s16, v16
    s_and_saveexec_b32 s75, vcc_lo
    s_cmp_eq_u32       s54, 0
    s_cbranch_scc0     q_load_f16
    v_lshlrev_b32      v17, 2, v16
    global_load_b32    v15, v17, s[4:5] scope:SCOPE_CU
    s_branch           q_load_done
q_load_f16:
    v_lshlrev_b32      v17, 1, v16
    global_load_u16    v15, v17, s[4:5] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v15, v15
q_load_done:
    FA_GEN_DEQUANT_11  s52, 6, 7, kd
    v_fma_f32          v10, v15, v14, v10
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           k_dot_loop
k_dot_done:
    ; Wave32 butterfly sum -> v10
    v_add_f32_dpp      v10, v10, v10 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v10, v10, v10 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v10, v10, v10 row_xmask:4
    v_add_f32_dpp      v10, v10, v10 row_xmask:8
    v_permlanex16_b32  v16, v10, s64, s65
    v_add_f32          v10, v10, v16
    v_mul_f32          v10, s28, v10       ; s *= scale

    ; Optional logit_softcap (flags & 2)
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_softcap
    v_and_b32          v16, 0x7fffffff, v10
    v_and_b32          v17, 0x80000000, v10
    v_mul_f32          v16, 0xc038aa3b, v16
    v_exp_f32          v16, v16
    v_sub_f32          v18, 1.0, v16
    v_add_f32          v16, 1.0, v16
    v_rcp_f32          v16, v16
    v_mul_f32          v10, v18, v16
    v_or_b32           v10, v10, v17
    v_mul_f32          v10, s29, v10
no_softcap:
    v_add_f32          v10, v10, v11       ; s += mask*alibi + bias
    v_readfirstlane_b32 s58, v10
    s_cmp_eq_u32       s58, 0xff800000
    s_cbranch_scc1     kv_next

    ; Online softmax update -> m(v8), l(v9), alpha(v12), p(v13)
    v_max_num_f32      v16, v8, v10        ; m_new
    v_sub_f32          v12, v8, v16
    v_mul_f32          v12, 0x3fb8aa3b, v12
    v_exp_f32          v12, v12
    v_cmp_eq_f32       vcc_lo, 0xff800000, v8
    v_mov_b32          v17, 0
    v_cndmask_b32      v12, v12, v17, vcc_lo ; alpha
    v_sub_f32          v13, v10, v16
    v_mul_f32          v13, 0x3fb8aa3b, v13
    v_exp_f32          v13, v13            ; p
    v_fma_f32          v9, v9, v12, v13    ; l = l * alpha + p
    v_mov_b32          v8, v16             ; m = m_new

    ; Update O = O * alpha + p * V[ik] streaming d = 0, 32, ... < dv
    s_mov_b32          s55, 0
v_upd_loop:
    s_cmp_lt_u32       s55, s17
    s_cbranch_scc0     v_upd_done
    v_add_nc_u32       v16, s55, v1        ; col = d + lane
    v_cmp_gt_u32       vcc_lo, s17, v16
    s_and_saveexec_b32 s75, vcc_lo
    FA_GEN_DEQUANT_11  s53, 8, 9, vd
.if IS_LARGE_D
    v_lshlrev_b32      v18, 2, v16
    global_load_b32    v15, v18, s[14:15] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_mul_f32          v15, v15, v12
    v_fma_f32          v15, v13, v14, v15
    global_store_b32   v18, v15, s[14:15] scope:SCOPE_CU
.else
    s_lshl_b32         s58, s55, 2
    v_add_nc_u32       v18, s58, v6        ; wid*2048 + (d+lane)*4
    ds_load_b32        v15, v18 offset:0
    s_wait_dscnt       0
    v_mul_f32          v15, v15, v12
    v_fma_f32          v15, v13, v14, v15
    ds_store_b32       v18, v15 offset:0
.endif
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           v_upd_loop
v_upd_done:
.if IS_LARGE_D
    s_wait_storecnt    0
.else
    s_wait_dscnt       0
.endif

kv_next:
.if IS_LARGE_D
    s_add_co_u32       s63, s63, 1
.else
    s_add_co_u32       s63, s63, 4
.endif
    s_add_co_u32       s6, s6, s56
    s_add_co_ci_u32    s7, s7, s57
    s_add_co_u32       s8, s8, s61
    s_add_co_ci_u32    s9, s9, s62
    s_branch           kv_loop

kv_loop_done:
.if IS_LARGE_D
    v_mov_b32          v12, 1.0            ; o_scale
    s_and_b32          s58, s27, 4         ; has_sinks
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     ld_no_sink
    s_lshl_b32         s58, s50, 2         ; iq2 * 4
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s58, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v16, s58            ; sink_val
    v_max_num_f32      v17, v8, v16        ; m_new = max(m, sink)
    v_sub_f32          v12, v8, v17
    v_mul_f32          v12, 0x3fb8aa3b, v12
    v_exp_f32          v12, v12
    v_cmp_lt_f32       vcc_lo, 0, v9
    v_mov_b32          v18, 0
    v_cndmask_b32      v12, v18, v12, vcc_lo ; o_scale
    v_sub_f32          v13, v16, v17
    v_mul_f32          v13, 0x3fb8aa3b, v13
    v_exp_f32          v13, v13            ; sink_w
    v_fma_f32          v9, v9, v12, v13    ; l_tot
ld_no_sink:
    v_rcp_f32          v16, v9
    v_fma_f32          v17, -v9, v16, 1.0
    v_fma_f32          v16, v16, v17, v16
    v_mul_f32          v12, v12, v16       ; o_scale / l_tot
    v_cmp_lt_f32       vcc_lo, 0, v9
    v_mov_b32          v17, 0
    v_cndmask_b32      v12, v17, v12, vcc_lo
    s_mov_b32          s55, 0
ld_norm_loop:
    s_cmp_lt_u32       s55, s17
    s_cbranch_scc0     ld_norm_done
    v_add_nc_u32       v16, s55, v1
    v_cmp_gt_u32       vcc_lo, s17, v16
    s_and_saveexec_b32 s75, vcc_lo
    v_lshlrev_b32      v18, 2, v16
    global_load_b32    v15, v18, s[14:15] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_mul_f32          v15, v15, v12
    global_store_b32   v18, v15, s[14:15] scope:SCOPE_CU
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           ld_norm_loop
ld_norm_done:
    s_wait_storecnt    0
    s_endpgm
.else
    s_lshl_b32         s58, s48, 3         ; wid * 8
    v_mov_b32          v16, s58
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s75, vcc_lo
    ds_store_b32       v16, v8 offset:8192
    ds_store_b32       v16, v9 offset:8196
    s_mov_b32          exec_lo, s75
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     epilogue_exit

    ; Wave 0 reduces (m0..m3, l0..l3) from LDS[8192..8223]
    v_mov_b32          v16, 0
    .for _w, 0, 4
    ds_load_b32        v$(17 + _w * 2), v16 offset:$(8192 + _w * 8)
    ds_load_b32        v$(18 + _w * 2), v16 offset:$(8196 + _w * 8)
    .endfor
    s_wait_dscnt       0

    v_mov_b32          v8, 0xff800000
    .for _w, 0, 4
    v_cmp_lt_f32       vcc_lo, 0, v$(18 + _w * 2)
    v_max_num_f32      v25, v8, v$(17 + _w * 2)
    v_cndmask_b32      v8, v8, v25, vcc_lo
    .endfor

    v_mov_b32          v15, 0              ; sink_w = 0
    s_and_b32          s58, s27, 64        ; split_kv?
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     ep_no_sink
    s_and_b32          s58, s27, 4         ; has_sinks?
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     ep_no_sink
    s_lshl_b32         s58, s50, 2
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s58, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v14, s58            ; sink_val
    v_max_num_f32      v8, v8, v14
    v_sub_f32          v15, v14, v8
    v_mul_f32          v15, 0x3fb8aa3b, v15
    v_exp_f32          v15, v15            ; sink_w
ep_no_sink:

    v_mov_b32          v14, 0
    .for _w, 0, 4
    v_sub_f32          v$(17 + _w * 2), v$(17 + _w * 2), v8
    v_mul_f32          v$(17 + _w * 2), 0x3fb8aa3b, v$(17 + _w * 2)
    v_exp_f32          v$(17 + _w * 2), v$(17 + _w * 2)
    v_cmp_lt_f32       vcc_lo, 0, v$(18 + _w * 2)
    v_cndmask_b32      v$(17 + _w * 2), v14, v$(17 + _w * 2), vcc_lo
    .endfor

    v_fma_f32          v9, v18, v17, v15
    v_fma_f32          v9, v20, v19, v9
    v_fma_f32          v9, v22, v21, v9
    v_fma_f32          v9, v24, v23, v9    ; l_tot

    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     ep_write_split

    v_rcp_f32          v16, v9
    v_fma_f32          v25, -v9, v16, 1.0
    v_fma_f32          v16, v16, v25, v16
    v_cmp_lt_f32       vcc_lo, 0, v9
    v_cndmask_b32      v16, v14, v16, vcc_lo ; inv_l
    s_mov_b32          s55, 0
ep_norm_loop:
    s_cmp_lt_u32       s55, s17
    s_cbranch_scc0     ep_store_done
    v_add_nc_u32       v10, s55, v1        ; col
    v_cmp_gt_u32       vcc_lo, s17, v10
    s_and_saveexec_b32 s75, vcc_lo
    v_lshlrev_b32      v11, 2, v10         ; col * 4
    ds_load_b32        v12, v11 offset:0
    ds_load_b32        v13, v11 offset:2048
    ds_load_b32        v14, v11 offset:4096
    ds_load_b32        v15, v11 offset:6144
    s_wait_dscnt       0
    v_mul_f32          v12, v12, v17
    v_fma_f32          v12, v13, v19, v12
    v_fma_f32          v12, v14, v21, v12
    v_fma_f32          v12, v15, v23, v12
    v_mul_f32          v12, v12, v16
    global_store_b32   v11, v12, s[14:15] scope:SCOPE_CU
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           ep_norm_loop

ep_write_split:
    v_mov_b32          v11, 0
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s75, vcc_lo
    global_store_b32   v11, v8, s[14:15] offset:0 scope:SCOPE_CU
    global_store_b32   v11, v9, s[14:15] offset:4 scope:SCOPE_CU
    s_mov_b32          exec_lo, s75
    s_mov_b32          s55, 0
ep_split_loop:
    s_cmp_lt_u32       s55, s17
    s_cbranch_scc0     ep_store_done
    v_add_nc_u32       v10, s55, v1
    v_cmp_gt_u32       vcc_lo, s17, v10
    s_and_saveexec_b32 s75, vcc_lo
    v_lshlrev_b32      v11, 2, v10
    ds_load_b32        v12, v11 offset:0
    ds_load_b32        v13, v11 offset:2048
    ds_load_b32        v14, v11 offset:4096
    ds_load_b32        v15, v11 offset:6144
    s_wait_dscnt       0
    v_mul_f32          v12, v12, v17
    v_fma_f32          v12, v13, v19, v12
    v_fma_f32          v12, v14, v21, v12
    v_fma_f32          v12, v15, v23, v12
    global_store_b32   v11, v12, s[14:15] offset:8 scope:SCOPE_CU
    s_mov_b32          exec_lo, s75
    s_add_co_u32       s55, s55, 32
    s_branch           ep_split_loop

ep_store_done:
    s_wait_storecnt    0
epilogue_exit:
    s_endpgm
.endif
