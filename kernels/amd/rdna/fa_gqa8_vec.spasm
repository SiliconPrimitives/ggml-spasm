; Shared parameterized RDNA4 (gfx1201) High-GQA Multi-Q-Head FlashAttention-2 Decode Kernel
; Included by flash_attn_gqa8_vec{,_64,_128,_512}.spasm with:
;   .set D_MAX, 64 | 128 | 256 | 512

.set EPL,            (D_MAX / 32)
.set Q_PAIRS,        (EPL / 2)
.set TOKEN_BYTES,    (D_MAX * 2)

.if D_MAX == 64
.set EPL_LOG2,       1
.set BKV,            32
.set BKV_LOG2,       5
.set TOKEN_LOG2,     7
.set O_BASE,         34
.set SC_BASE,        20
.elseif D_MAX == 128
.set EPL_LOG2,       2
.set BKV,            16
.set BKV_LOG2,       4
.set TOKEN_LOG2,     8
.set O_BASE,         36
.set SC_BASE,        40
.elseif D_MAX == 256
.set EPL_LOG2,       3
.set BKV,            8
.set BKV_LOG2,       3
.set TOKEN_LOG2,     9
.set O_BASE,         40
.set SC_BASE,        20
.elseif D_MAX == 512
.set EPL_LOG2,       4
.set BKV,            8
.set BKV_LOG2,       3
.set TOKEN_LOG2,     10
.set O_BASE,         40
.set SC_BASE,        56
.else
.error "fa_gqa8_vec.inc: unsupported D_MAX (expected 64, 128, 256, or 512)"
.endif

.set T_PER_WAVE,     (BKV / 8)
.set LANE_BYTES_L2,  (EPL_LOG2 + 1)
.set LDS_STEP,       (8 * TOKEN_BYTES)
.set LDS_V_OFF,      (BKV * TOKEN_BYTES)
.set LDS_MASK_OFF,   (2 * LDS_V_OFF)
.set LDS_BYTES,      (LDS_MASK_OFF + BKV * 2)
.set Q8_BLK_SHIFT,   (5 - EPL_LOG2)
.set Q8_LANE_MASK,   ((1 << Q8_BLK_SHIFT) - 1)

; --- Helper Macros ---

.macro FA_UDIVMOD num, den, q_out, r_out, lbl_fix1, lbl_done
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
    s_sub_co_u32       \r_out, \num, s58
    s_cmp_ge_u32       \r_out, \den
    s_cbranch_scc0     \lbl_done
    s_add_co_u32       \q_out, \q_out, 1
    s_sub_co_u32       \r_out, \r_out, \den
\lbl_done:
.endm

.macro FA_PTR_ADD64 plo, phi, idx, stride
    v_mov_b32          v2, \idx
    v_mul_lo_u32       v3, v2, \stride
    v_mul_hi_u32       v4, v2, \stride
    v_readfirstlane_b32 s58, v3
    v_readfirstlane_b32 s59, v4
    s_add_co_u32       \plo, \plo, s58
    s_add_co_ci_u32    \phi, \phi, s59
.endm

.macro FA_SOFTCAP vreg
    v_and_b32          v3, 0x7fffffff, \vreg
    v_and_b32          v4, 0x80000000, \vreg
    v_mul_f32          v3, 0xc038aa3b, v3
    v_exp_f32          v3, v3
    v_sub_f32          v5, 1.0, v3
    v_add_f32          v3, 1.0, v3
    v_rcp_f32          v3, v3
    v_mul_f32          \vreg, v5, v3
    v_or_b32           \vreg, \vreg, v4
    v_mul_f32          \vreg, s29, \vreg
.endm

.macro FA_DEQUANT_Q8_PK_4 src_base, scale_reg
    .for _i, 0, 4
    v_xor_b32          v$(\src_base + _i), 0x80808080, v$(\src_base + _i)
    v_perm_b32         v$(8 + _i * 2), s92, v$(\src_base + _i), s93
    v_perm_b32         v$(9 + _i * 2), s92, v$(\src_base + _i), s94
    v_pk_add_f16       v$(8 + _i * 2), v$(8 + _i * 2), s95
    v_pk_add_f16       v$(9 + _i * 2), v$(9 + _i * 2), s95
    v_pk_mul_f16       v$(8 + _i * 2), v$(8 + _i * 2), \scale_reg
    v_pk_mul_f16       v$(9 + _i * 2), v$(9 + _i * 2), \scale_reg
    .endfor
.endm

.macro FA_DEQUANT_Q4_PK_4 src_base, shift_reg, scale_reg
    .for _i, 0, 4
    v_lshrrev_b32      v$(\src_base + _i), \shift_reg, v$(\src_base + _i)
    v_and_b32          v$(\src_base + _i), 0x0f0f0f0f, v$(\src_base + _i)
    v_perm_b32         v$(8 + _i * 2), s92, v$(\src_base + _i), s93
    v_perm_b32         v$(9 + _i * 2), s92, v$(\src_base + _i), s94
    v_pk_add_f16       v$(8 + _i * 2), v$(8 + _i * 2), s96
    v_pk_add_f16       v$(9 + _i * 2), v$(9 + _i * 2), s96
    v_pk_mul_f16       v$(8 + _i * 2), v$(8 + _i * 2), \scale_reg
    v_pk_mul_f16       v$(9 + _i * 2), v$(9 + _i * 2), \scale_reg
    .endfor
.endm

.macro FA_DS_STORE_Q_PAIRS lds_off
    .if D_MAX == 64
    ds_store_b32       v26, v8 offset:\lds_off
    .elseif D_MAX == 128
    ds_store_b64       v26, v[8:9] offset:\lds_off
    .elseif D_MAX == 256
    ds_store_b128      v26, v[8:11] offset:\lds_off
    .elseif D_MAX == 512
    ds_store_b128      v26, v[8:11] offset:\lds_off
    ds_store_b128      v26, v[12:15] offset:$(\lds_off + 16)
    .endif
.endm

.macro FA_GQA8_GEN_LOAD_KV kv, t, q8_bit, q4_bit, dim_reg, ptr_lo, ptr_hi, lds_off
    s_and_b32          s58, s27, \q8_bit
    s_cmp_lg_u32       s58, 0
    s_cbranch_scc1     load_\kv()_\t()_q8
    .if D_MAX == 512
    s_and_b32          s58, s27, \q4_bit
    s_cmp_lg_u32       s58, 0
    s_cbranch_scc1     load_\kv()_\t()_q4
    .endif
    .for _p, 0, Q_PAIRS
    v_mov_b32          v$(8 + _p), 0
    .endfor
    v_lshlrev_b32      v2, EPL_LOG2, v1
    v_add_nc_u32       v3, EPL, v2
    v_cmp_ge_u32       vcc_lo, \dim_reg, v3
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    load_\kv()_\t()_f16_tail_chk
    v_lshlrev_b32      v4, 1, v2
    .if D_MAX == 64
    global_load_b32    v8, v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 128
    global_load_b64    v[8:9], v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 256
    global_load_b128   v[8:11], v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 512
    global_load_b128   v[8:11], v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_b128   v[12:15], v4, s[\ptr_lo:\ptr_hi] offset:16 scope:SCOPE_CU
    .endif
load_\kv()_\t()_f16_tail_chk:
    s_mov_b32          exec_lo, s58
    .if D_MAX > 64
    s_and_b32          s59, \dim_reg, $(EPL - 1)
    s_cmp_eq_u32       s59, 0
    s_cbranch_scc1     load_\kv()_\t()_f16_wait
    v_cmp_lt_u32       vcc_lo, \dim_reg, v3
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    load_\kv()_\t()_f16_tail_done
    v_lshlrev_b32      v4, 1, v2
    .for _p, 0, Q_PAIRS
    .if _p == 0
    v_mov_b32          v5, v2
    .else
    v_add_nc_u32       v5, $(_p * 2), v2
    .endif
    v_cmp_gt_u32       vcc_lo, \dim_reg, v5
    s_and_saveexec_b32 s59, vcc_lo
    global_load_b32    v$(8 + _p), v4, s[\ptr_lo:\ptr_hi] offset:$(_p * 4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s59
    .endfor
load_\kv()_\t()_f16_tail_done:
    s_mov_b32          exec_lo, s58
load_\kv()_\t()_f16_wait:
    .endif
    s_wait_loadcnt     0
    FA_DS_STORE_Q_PAIRS \lds_off
    s_branch           load_\kv()_\t()_done
load_\kv()_\t()_q8:
    .for _p, 0, Q_PAIRS
    v_mov_b32          v$(8 + _p), 0
    .endfor
    v_lshrrev_b32      v2, Q8_BLK_SHIFT, v1
    v_and_b32          v3, Q8_LANE_MASK, v1
    v_lshlrev_b32      v4, 5, v2
    v_cmp_gt_u32       vcc_lo, \dim_reg, v4
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    load_\kv()_\t()_q8_store
    v_mul_lo_u32       v4, v2, 34
    v_lshl_add_u32     v5, v3, EPL_LOG2, v4
    global_load_u16    v3,     v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    .if D_MAX == 64
    global_load_u16    v4,     v5, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    .elseif D_MAX == 128
    global_load_b32    v4,     v5, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    .elseif D_MAX == 256
    global_load_b64    v[4:5], v5, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    .elseif D_MAX == 512
    global_load_b128   v[4:7], v5, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    .endif
    s_wait_loadcnt     0
    .if D_MAX == 512
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q8_PK_4 4, v3
    .else
    v_cvt_f32_f16      v3, v3
    v_mul_f32          v2, 0xc3000000, v3
    v_xor_b32          v4, 0x80808080, v4
    v_cvt_f32_ubyte0   v16, v4
    v_cvt_f32_ubyte1   v17, v4
    v_fma_f32          v16, v16, v3, v2
    v_fma_f32          v17, v17, v3, v2
    v_cvt_pk_rtz_f16_f32 v8, v16, v17
    .if D_MAX >= 128
    v_cvt_f32_ubyte2   v16, v4
    v_cvt_f32_ubyte3   v17, v4
    v_fma_f32          v16, v16, v3, v2
    v_fma_f32          v17, v17, v3, v2
    v_cvt_pk_rtz_f16_f32 v9, v16, v17
    .endif
    .if D_MAX >= 256
    v_xor_b32          v5, 0x80808080, v5
    v_cvt_f32_ubyte0   v16, v5
    v_cvt_f32_ubyte1   v17, v5
    v_fma_f32          v16, v16, v3, v2
    v_fma_f32          v17, v17, v3, v2
    v_cvt_pk_rtz_f16_f32 v10, v16, v17
    v_cvt_f32_ubyte2   v16, v5
    v_cvt_f32_ubyte3   v17, v5
    v_fma_f32          v16, v16, v3, v2
    v_fma_f32          v17, v17, v3, v2
    v_cvt_pk_rtz_f16_f32 v11, v16, v17
    .endif
    .endif
load_\kv()_\t()_q8_store:
    s_mov_b32          exec_lo, s58
    FA_DS_STORE_Q_PAIRS \lds_off
    .if D_MAX == 512
    s_branch           load_\kv()_\t()_done
load_\kv()_\t()_q4:
    .for _p, 0, 8
    v_mov_b32          v$(8 + _p), 0
    .endfor
    v_lshrrev_b32      v2, 1, v1
    v_and_b32          v3, 1, v1
    v_lshlrev_b32      v18, 2, v3
    v_lshlrev_b32      v4, 5, v2
    v_cmp_gt_u32       vcc_lo, \dim_reg, v4
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    load_\kv()_\t()_q4_store
    v_mul_lo_u32       v4, v2, 18
    global_load_u16    v3,     v4, s[\ptr_lo:\ptr_hi] offset:0 scope:SCOPE_CU
    global_load_b128   v[4:7], v4, s[\ptr_lo:\ptr_hi] offset:2 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q4_PK_4 4, v18, v3
load_\kv()_\t()_q4_store:
    s_mov_b32          exec_lo, s58
    FA_DS_STORE_Q_PAIRS \lds_off
    .endif
load_\kv()_\t()_done:
.endm

; --- Kernel Body ---

.arch gfx1201
.wg_dims 3
.lds LDS_BYTES

    s_load_b128        s[4:7],   s[0:1], 0x00 scope:SCOPE_CU   ; ptr_q, ptr_k
    s_load_b128        s[8:11],  s[0:1], 0x10 scope:SCOPE_CU   ; ptr_v, ptr_mask
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU   ; ptr_sinks, ptr_dst
    s_load_b128        s[16:19], s[0:1], 0x30 scope:SCOPE_CU   ; dk, dv, nq(=1), nkv
    s_load_b128        s[20:23], s[0:1], 0x40 scope:SCOPE_CU   ; hq, rk2, rv2, rk3
    s_load_b128        s[24:27], s[0:1], 0x50 scope:SCOPE_CU   ; rv3, hm, bm, flags
    s_load_b128        s[28:31], s[0:1], 0x60 scope:SCOPE_CU   ; scale, softcap, alibi_k0, alibi_k1
    s_load_b128        s[32:35], s[0:1], 0x70 scope:SCOPE_CU   ; n_head_log2, q_nb1, q_nb2, q_nb3
    s_load_b128        s[36:39], s[0:1], 0x80 scope:SCOPE_CU   ; k_nb1, k_nb2, k_nb3, v_nb1
    s_load_b128        s[40:43], s[0:1], 0x90 scope:SCOPE_CU   ; v_nb2, v_nb3, m_nb1, m_nb2
    s_load_b128        s[44:47], s[0:1], 0xa0 scope:SCOPE_CU   ; m_nb3, dst_nb1, dst_nb2, dst_nb3
    s_load_b128        s[68:71], s[0:1], 0xb0 scope:SCOPE_CU   ; n_splits, split_kv, partial_bytes, pad
    s_wait_kmcnt       0

.if D_MAX == 512
    s_mov_b32          s92, 0x64646464
    s_mov_b32          s93, 0x04010400
    s_mov_b32          s94, 0x04030402
    s_mov_b32          s95, 0xe480e480     ; {-1152.0h, -1152.0h} for Q8_0
    s_mov_b32          s96, 0xe408e408     ; {-1032.0h, -1032.0h} for Q4_0
.endif

    v_and_b32          v1, 31, v0          ; lane (0..31)
    v_lshrrev_b32      v2, 5, v0
    v_readfirstlane_b32 s48, v2            ; wid (0..7)

    s_mov_b32          s72, ttmp9          ; split_id
    s_and_b32          s49, ttmp7, 0xffff  ; wg_y
    s_lshr_b32         s51, ttmp7, 16      ; iq3

    s_add_co_u32       s58, s21, 7
    s_lshr_b32         s64, s58, 3         ; g_per_kv
    s_cmp_eq_u32       s64, 1
    s_cbranch_scc0     gkv_div
    s_mov_b32          s52, s49
    s_mov_b32          s65, 0
    s_branch           gkv_done
gkv_div:
    FA_UDIVMOD s49, s64, s52, s65, gkv_dm_fix1, gkv_dm_done
gkv_done:
    s_lshl_b32         s65, s65, 3
    s_add_co_u32       s65, s65, s48       ; local_q = g_idx * 8 + wid
    s_mov_b32          s66, 0
    s_cmp_lt_u32       s65, s21
    s_cbranch_scc0     q_head_clamped
    s_mov_b32          s66, 1
    s_branch           q_head_ok
q_head_clamped:
    s_mov_b32          s65, 0
q_head_ok:
    s_mul_i32          s50, s52, s21
    s_add_co_u32       s50, s50, s65       ; iq2
    s_mov_b32          s64, 0x76543210     ; permlanex16 lo
    s_mov_b32          s65, 0xfedcba98     ; permlanex16 hi

    FA_UDIVMOD s51, s23, s54, s59, ik3_fix1, ik3_done
    FA_UDIVMOD s51, s24, s55, s59, iv3_fix1, iv3_done
    FA_UDIVMOD s50, s25, s59, s56, im2_fix1, im2_done
    FA_UDIVMOD s51, s26, s59, s57, im3_fix1, im3_done

    s_mov_b32          s78, 0
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     smask_chk_done
    s_cmp_eq_u32       s25, 1
    s_cbranch_scc0     smask_chk_done
    s_mov_b32          s78, 1
smask_chk_done:
    s_mov_b32          s91, 0
.if D_MAX == 512
    s_and_b32          s58, s27, 3120      ; k_q8|v_q8|k_q4|v_q4 (16|32|1024|2048)
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     fast_quant_chk
    s_or_b32           s58, s16, s17
    s_and_b32          s58, s58, 15
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     fast_f16_chk_done
    s_mov_b32          s91, 1
    s_branch           fast_f16_chk_done
fast_quant_chk:
    s_cmp_eq_u32       s16, s17
    s_cbranch_scc0     fast_f16_chk_done
    s_cmp_gt_u32       s16, 0
    s_cbranch_scc0     fast_f16_chk_done
    s_and_b32          s59, s16, 31
    s_cmp_eq_u32       s59, 0
    s_cbranch_scc0     fast_f16_chk_done
    s_cmp_eq_u32       s58, 48             ; Q8_0 / Q8_0
    s_cbranch_scc0     fast_q4_chk
    s_mov_b32          s91, 2
    s_branch           fast_f16_chk_done
fast_q4_chk:
    s_cmp_eq_u32       s58, 3072           ; Q4_0 / Q4_0 (K4V4)
    s_cbranch_scc0     fast_k8v4_chk
    s_mov_b32          s91, 3
    s_branch           fast_f16_chk_done
fast_k8v4_chk:
    s_cmp_eq_u32       s58, 2064           ; Q8_0 / Q4_0 (K8V4)
    s_cbranch_scc0     fast_f16_chk_done
    s_mov_b32          s91, 4
.else
    s_and_b32          s58, s27, 48
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     fast_f16_chk_done
    s_or_b32           s58, s16, s17
    s_and_b32          s58, s58, $(EPL - 1)
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     fast_f16_chk_done
    s_mov_b32          s91, 1
.endif
fast_f16_chk_done:

    s_mov_b32          s73, 0
    s_mov_b32          s74, s19
    s_and_b32          s58, s27, 64
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     split_range_done
    s_mul_i32          s73, s72, s69
    s_add_co_u32       s74, s73, s69
    s_min_u32          s74, s74, s19
split_range_done:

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

    FA_PTR_ADD64 s4, s5, s50, s34
    FA_PTR_ADD64 s4, s5, s51, s35
    s_add_co_u32       s76, s73, s48       ; ik_load0 = kv_start + wid
    FA_PTR_ADD64 s6, s7, s76, s36
    FA_PTR_ADD64 s6, s7, s52, s37
    FA_PTR_ADD64 s6, s7, s54, s38
    FA_PTR_ADD64 s8, s9, s76, s39
    FA_PTR_ADD64 s8, s9, s52, s40
    FA_PTR_ADD64 s8, s9, s55, s41
    FA_PTR_ADD64 s10, s11, s56, s43
    FA_PTR_ADD64 s10, s11, s57, s44
    s_and_b32          s58, s27, 64
    s_cmp_lg_u32       s58, 0
    s_cbranch_scc1     dst_split_off
    FA_PTR_ADD64 s14, s15, s50, s45
    FA_PTR_ADD64 s14, s15, s51, s47
    s_branch           dst_off_done
dst_split_off:
    s_mul_i32          s58, s51, s20
    s_add_co_u32       s58, s58, s50
    s_mul_i32          s58, s58, s68
    s_add_co_u32       s58, s58, s72
    FA_PTR_ADD64 s14, s15, s58, s70
dst_off_done:

    s_lshl_b32         s61, s36, BKV_LOG2
    s_lshr_b32         s62, s36, $(32 - BKV_LOG2)
    s_lshl_b32         s63, s39, BKV_LOG2
    s_lshr_b32         s67, s39, $(32 - BKV_LOG2)
.if T_PER_WAVE > 1
    s_lshl_b32         s86, s36, 3
    s_lshr_b32         s87, s36, 29
    s_lshl_b32         s88, s39, 3
    s_lshr_b32         s89, s39, 29
.endif

    v_lshlrev_b32      v24, LANE_BYTES_L2, v1
    s_lshl_b32         s58, s48, TOKEN_LOG2
    v_add_nc_u32       v26, s58, v24       ; lds_wr_addr (for t=0)
    s_lshl_b32         s58, s48, 1
    v_mov_b32          v30, s58            ; wid * 2 (for lds_mask store)
    v_mov_b32          v31, 0              ; constant 0

    .for _p, 0, Q_PAIRS
    v_mov_b32          v$(32 + _p), 0
    .endfor
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     q_load_done
    v_lshlrev_b32      v2, EPL_LOG2, v1
    .for _p, 0, Q_PAIRS
    v_mov_b32          v4, 0
    v_mov_b32          v5, 0
    .if _p == 0
    v_mov_b32          v3, v2
    .else
    v_add_nc_u32       v3, $(_p * 2), v2
    .endif
    v_cmp_gt_u32       vcc_lo, s16, v3
    s_and_saveexec_b32 s58, vcc_lo
    v_lshlrev_b32      v6, 2, v3
    global_load_b64    v[4:5], v6, s[4:5] scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    s_wait_loadcnt     0
    v_cvt_pk_rtz_f16_f32 v$(32 + _p), v4, v5
    .endfor
q_load_done:

    v_mov_b32          v28, 0xff800000     ; m = -inf
    v_mov_b32          v29, 0              ; l = 0.0
    .for _e, 0, EPL
    v_mov_b32          v$(O_BASE + _e), 0
    .endfor

kv_tile_loop:
    s_cmp_lt_u32       s73, s74
    s_cbranch_scc0     kv_tile_done

    s_mov_b32          s90, 0
    s_cmp_eq_u32       s78, 0
    s_cbranch_scc1     mask_no_shared
    .for _t, 0, T_PER_WAVE
    v_mov_b32          v$(2 + _t), 0xfc00
    .if _t == 0
    s_cmp_lt_u32       s76, s74
    s_cbranch_scc0     sm_ld_skip_0
    s_lshl_b32         s58, s76, 1
    .else
    s_add_co_u32       s58, s76, $(_t * 8)
    s_cmp_lt_u32       s58, s74
    s_cbranch_scc0     sm_ld_skip_$(_t)
    s_lshl_b32         s58, s58, 1
    .endif
    v_mov_b32          v$(16 + _t), s58
    global_load_u16    v$(2 + _t), v$(16 + _t), s[10:11] scope:SCOPE_CU
sm_ld_skip_$(_t):
    .endfor
    s_wait_loadcnt     0
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s58, vcc_lo
    .for _t, 0, T_PER_WAVE
    ds_store_b16       v30, v$(2 + _t) offset:$(LDS_MASK_OFF + _t * 16)
    .endfor
    s_mov_b32          exec_lo, s58
    .for _t, 0, T_PER_WAVE
    v_readfirstlane_b32 s58, v$(2 + _t)
    s_cmp_eq_u32       s58, 0xfc00
    s_cbranch_scc1     sm_bit_skip_$(_t)
    s_or_b32           s90, s90, $(1 << _t)
sm_bit_skip_$(_t):
    .endfor
    s_branch           kv_load_dispatch
mask_no_shared:
    .for _t, 0, T_PER_WAVE
    .if _t == 0
    s_cmp_lt_u32       s76, s74
    .else
    s_add_co_u32       s58, s76, $(_t * 8)
    s_cmp_lt_u32       s58, s74
    .endif
    s_cbranch_scc0     nsh_bit_skip_$(_t)
    s_or_b32           s90, s90, $(1 << _t)
nsh_bit_skip_$(_t):
    .endfor

kv_load_dispatch:
    s_cmp_eq_u32       s90, 0
    s_cbranch_scc1     skip_kv_load
    s_cmp_eq_u32       s91, 0
    s_cbranch_scc1     kv_load_general
.if D_MAX == 512
    s_cmp_eq_u32       s91, 2
    s_cbranch_scc1     kv_load_fast_q8
    s_cmp_eq_u32       s91, 3
    s_cbranch_scc1     kv_load_fast_q4
    s_cmp_eq_u32       s91, 4
    s_cbranch_scc1     kv_load_fast_k8v4
.endif

    v_lshlrev_b32      v2, EPL_LOG2, v1
    v_lshlrev_b32      v4, 1, v2           ; lane byte offset
    v_cmp_gt_u32       vcc_lo, s16, v2     ; d0 < dk (exact since dk % elem_per_lane == 0)
    s_mov_b32          s54, vcc_lo         ; k_exec_mask
    v_cmp_gt_u32       vcc_lo, s17, v2     ; d0 < dv
    s_mov_b32          s55, vcc_lo         ; v_exec_mask
    .for _r, 8, 16
    v_mov_b32          v$(_r), 0
    .endfor
.if D_MAX == 512
    .for _r, 16, 24
    v_mov_b32          v$(_r), 0
    .endfor
.endif
    s_mov_b32          s56, s6
    s_mov_b32          s57, s7
    s_mov_b32          s52, s8
    s_mov_b32          s53, s9
    .for _t, 0, T_PER_WAVE
    .if _t > 0
    s_add_co_u32       s56, s56, s86
    s_add_co_ci_u32    s57, s57, s87
    s_add_co_u32       s52, s52, s88
    s_add_co_ci_u32    s53, s53, s89
    .endif
    s_bitcmp1_b32      s90, _t
    s_cbranch_scc0     bf16_ld_next_$(_t)
    s_and_saveexec_b32 s58, s54
    .if D_MAX == 64
    global_load_b32    v$(8 + _t), v4, s[56:57] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 128
    global_load_b64    v[$(8 + _t * 2):$(9 + _t * 2)], v4, s[56:57] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 256
    global_load_b128   v[8:11], v4, s[56:57] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 512
    global_load_b128   v[8:11], v4, s[56:57] offset:0 scope:SCOPE_CU
    global_load_b128   v[12:15], v4, s[56:57] offset:16 scope:SCOPE_CU
    .endif
    s_mov_b32          exec_lo, s58
    s_and_saveexec_b32 s58, s55
    .if D_MAX == 64
    global_load_b32    v$(12 + _t), v4, s[52:53] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 128
    global_load_b64    v[$(12 + _t * 2):$(13 + _t * 2)], v4, s[52:53] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 256
    global_load_b128   v[12:15], v4, s[52:53] offset:0 scope:SCOPE_CU
    .elseif D_MAX == 512
    global_load_b128   v[16:19], v4, s[52:53] offset:0 scope:SCOPE_CU
    global_load_b128   v[20:23], v4, s[52:53] offset:16 scope:SCOPE_CU
    .endif
    s_mov_b32          exec_lo, s58
bf16_ld_next_$(_t):
    .endfor
    s_wait_loadcnt     0
    .for _t, 0, T_PER_WAVE
    s_bitcmp1_b32      s90, _t
    s_cbranch_scc0     bf16_st_next_$(_t)
    .if D_MAX == 64
    ds_store_b32       v26, v$(8 + _t) offset:$(_t * LDS_STEP)
    ds_store_b32       v26, v$(12 + _t) offset:$(LDS_V_OFF + _t * LDS_STEP)
    .elseif D_MAX == 128
    ds_store_b64       v26, v[$(8 + _t * 2):$(9 + _t * 2)] offset:$(_t * LDS_STEP)
    ds_store_b64       v26, v[$(12 + _t * 2):$(13 + _t * 2)] offset:$(LDS_V_OFF + _t * LDS_STEP)
    .elseif D_MAX == 256
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:4096
    .elseif D_MAX == 512
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    ds_store_b128      v26, v[16:19] offset:8192
    ds_store_b128      v26, v[20:23] offset:8208
    .endif
bf16_st_next_$(_t):
    .endfor
    s_branch           skip_kv_load

.if D_MAX == 512
kv_load_fast_q8:
    .for _r, 8, 16
    v_mov_b32          v$(_r), 0
    .endfor
    v_lshrrev_b32      v2, 1, v1           ; blk = lane >> 1 (0..15)
    v_and_b32          v3, 1, v1           ; half = lane & 1 (0..1)
    v_lshlrev_b32      v4, 5, v2           ; blk * 32
    v_cmp_gt_u32       vcc_lo, s16, v4     ; blk * 32 < dk (== dv)
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    fq8_store_zeros
    v_mul_lo_u32       v4, v2, 34
    v_lshl_add_u32     v5, v3, 4, v4
    global_load_u16    v3,       v4, s[6:7] offset:0 scope:SCOPE_CU
    global_load_b128   v[16:19], v5, s[6:7] offset:2 scope:SCOPE_CU
    global_load_u16    v2,       v4, s[8:9] offset:0 scope:SCOPE_CU
    global_load_b128   v[20:23], v5, s[8:9] offset:2 scope:SCOPE_CU
    s_wait_loadcnt     2
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q8_PK_4 16, v3
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    s_and_saveexec_b32 s58, vcc_lo
    s_wait_loadcnt     0
    v_pack_b32_f16     v2, v2, v2
    FA_DEQUANT_Q8_PK_4 20, v2
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:8192
    ds_store_b128      v26, v[12:15] offset:8208
    s_branch           skip_kv_load
fq8_store_zeros:
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    ds_store_b128      v26, v[8:11] offset:8192
    ds_store_b128      v26, v[12:15] offset:8208
    s_branch           skip_kv_load

kv_load_fast_q4:
    .for _r, 8, 16
    v_mov_b32          v$(_r), 0
    .endfor
    v_lshrrev_b32      v2, 1, v1           ; blk = lane >> 1 (0..15)
    v_and_b32          v5, 1, v1           ; half = lane & 1 (0..1)
    v_lshlrev_b32      v5, 2, v5           ; shift = half * 4 (0 or 4)
    v_lshlrev_b32      v4, 5, v2           ; blk * 32
    v_cmp_gt_u32       vcc_lo, s16, v4     ; blk * 32 < dk (== dv)
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    fq8_store_zeros
    v_mul_lo_u32       v4, v2, 18
    s_xor_b32          s54, s6, s8
    s_xor_b32          s55, s7, s9
    s_or_b32           s54, s54, s55
    s_cmp_eq_u32       s54, 0
    s_cbranch_scc1     fq4_k_eq_v
    global_load_u16    v3,       v4, s[6:7] offset:0 scope:SCOPE_CU
    global_load_b128   v[16:19], v4, s[6:7] offset:2 scope:SCOPE_CU
    global_load_u16    v2,       v4, s[8:9] offset:0 scope:SCOPE_CU
    global_load_b128   v[20:23], v4, s[8:9] offset:2 scope:SCOPE_CU
    s_wait_loadcnt     2
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q4_PK_4 16, v5, v3
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    s_and_saveexec_b32 s58, vcc_lo
    s_wait_loadcnt     0
    v_pack_b32_f16     v2, v2, v2
    FA_DEQUANT_Q4_PK_4 20, v5, v2
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:8192
    ds_store_b128      v26, v[12:15] offset:8208
    s_branch           skip_kv_load

fq4_k_eq_v:
    global_load_u16    v3,       v4, s[6:7] offset:0 scope:SCOPE_CU
    global_load_b128   v[16:19], v4, s[6:7] offset:2 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q4_PK_4 16, v5, v3
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    ds_store_b128      v26, v[8:11] offset:8192
    ds_store_b128      v26, v[12:15] offset:8208
    s_branch           skip_kv_load

kv_load_fast_k8v4:
    .for _r, 8, 16
    v_mov_b32          v$(_r), 0
    .endfor
    v_lshrrev_b32      v2, 1, v1           ; blk = lane >> 1 (0..15)
    v_and_b32          v3, 1, v1           ; half = lane & 1 (0..1)
    v_lshlrev_b32      v4, 5, v2           ; blk * 32
    v_cmp_gt_u32       vcc_lo, s16, v4     ; blk * 32 < dk (== dv)
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    fq8_store_zeros
    v_mul_lo_u32       v4, v2, 34          ; K Q8_0 blk off
    v_lshl_add_u32     v5, v3, 4, v4       ; K Q8_0 half off
    v_mul_lo_u32       v6, v2, 18          ; V Q4_0 blk off
    global_load_u16    v3,       v4, s[6:7] offset:0 scope:SCOPE_CU
    global_load_b128   v[16:19], v5, s[6:7] offset:2 scope:SCOPE_CU
    global_load_u16    v2,       v6, s[8:9] offset:0 scope:SCOPE_CU
    global_load_b128   v[20:23], v6, s[8:9] offset:2 scope:SCOPE_CU
    s_wait_loadcnt     2
    v_pack_b32_f16     v3, v3, v3
    FA_DEQUANT_Q8_PK_4 16, v3
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:0
    ds_store_b128      v26, v[12:15] offset:16
    s_and_saveexec_b32 s58, vcc_lo
    s_wait_loadcnt     0
    v_and_b32          v5, 1, v1
    v_lshlrev_b32      v5, 2, v5           ; shift = half * 4
    v_pack_b32_f16     v2, v2, v2
    FA_DEQUANT_Q4_PK_4 20, v5, v2
    s_mov_b32          exec_lo, s58
    ds_store_b128      v26, v[8:11] offset:8192
    ds_store_b128      v26, v[12:15] offset:8208
    s_branch           skip_kv_load
.endif

kv_load_general:
    s_mov_b32          s56, s6
    s_mov_b32          s57, s7
    s_mov_b32          s52, s8
    s_mov_b32          s53, s9
    .for _t, 0, T_PER_WAVE
    .if _t > 0
    s_add_co_u32       s56, s56, s86
    s_add_co_ci_u32    s57, s57, s87
    s_add_co_u32       s52, s52, s88
    s_add_co_ci_u32    s53, s53, s89
    .endif
    s_bitcmp1_b32      s90, _t
    s_cbranch_scc0     gen_ld_next_$(_t)
    FA_GQA8_GEN_LOAD_KV k, $(_t), 16, 1024, s16, 56, 57, $(_t * LDS_STEP)
    FA_GQA8_GEN_LOAD_KV v, $(_t), 32, 2048, s17, 52, 53, $(LDS_V_OFF + _t * LDS_STEP)
gen_ld_next_$(_t):
    .endfor

skip_kv_load:
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     tile_compute_done
    s_sub_co_u32       s77, s74, s73
    s_min_u32          s77, s77, BKV       ; n_tile (1..BKV)
    s_mov_b32          s75, s73            ; cur_ik = kv_base
    s_mov_b32          s79, 0              ; mask_lds_off = 0, 8, 16, ...
    v_mov_b32          v25, v24            ; lds_k_cur = lane * stride

j4_loop:
    s_cmp_eq_u32       s78, 0
    s_cbranch_scc1     j4_chk_nomask_fast
    v_mov_b32          v2, s79
    ds_load_b64        v[2:3], v2 offset:LDS_MASK_OFF
    s_wait_dscnt       0
    v_readfirstlane_b32 s80, v2
    v_readfirstlane_b32 s81, v3
.if T_PER_WAVE > 1
    s_or_b32           s58, s80, s81
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     j4_chk_allinf
    s_cmp_ge_u32       s77, 4
    s_cbranch_scc1     j4_fast4
j4_chk_allinf:
.endif
    s_cmp_eq_u32       s80, 0xfc00fc00
    s_cbranch_scc0     j4_do_scores
    s_cmp_eq_u32       s81, 0xfc00fc00
    s_cbranch_scc1     j4_next
    s_branch           j4_do_scores
j4_chk_nomask_fast:
.if T_PER_WAVE > 1
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     j4_do_scores
    s_cmp_ge_u32       s77, 4
    s_cbranch_scc0     j4_do_scores
j4_fast4:
    .for _j, 0, 4
    .if D_MAX == 64
    ds_load_b32        v$(16 + _j), v25 offset:$(_j * TOKEN_BYTES)
    .else
    ds_load_b64        v[$(16 + _j * 2):$(17 + _j * 2)], v25 offset:$(_j * TOKEN_BYTES)
    .endif
    .endfor
    .for _j, 0, 4
    .if D_MAX == 64
    ds_load_b32        v$(8 + _j), v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    .else
    ds_load_b64        v[$(8 + _j * 2):$(9 + _j * 2)], v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    .endif
    .endfor
    s_wait_dscnt       4
    .for _j, 0, 4
    v_mov_b32          v$(SC_BASE + _j), 0
    .endfor
    .for _p, 0, Q_PAIRS
    .for _j, 0, 4
    v_dot2_f32_f16     v$(SC_BASE + _j), v$(32 + _p), v$(16 + _j * Q_PAIRS + _p), v$(SC_BASE + _j)
    .endfor
    .endfor
    .for _j, 0, 4
    v_add_f32_dpp      v$(SC_BASE + _j), v$(SC_BASE + _j), v$(SC_BASE + _j) quad_perm:[1,0,3,2]
    .endfor
    .for _j, 0, 4
    v_add_f32_dpp      v$(SC_BASE + _j), v$(SC_BASE + _j), v$(SC_BASE + _j) quad_perm:[2,3,0,1]
    .endfor
    .for _j, 0, 4
    v_add_f32_dpp      v$(SC_BASE + _j), v$(SC_BASE + _j), v$(SC_BASE + _j) row_xmask:4
    .endfor
    .for _j, 0, 4
    v_add_f32_dpp      v$(SC_BASE + _j), v$(SC_BASE + _j), v$(SC_BASE + _j) row_xmask:8
    .endfor
    .for _j, 0, 4
    v_permlanex16_b32  v$(2 + _j), v$(SC_BASE + _j), s64, s65
    .endfor
    .for _j, 0, 4
    v_add_f32          v$(SC_BASE + _j), v$(SC_BASE + _j), v$(2 + _j)
    .endfor
    .for _j, 0, 4
    v_mul_f32          v$(SC_BASE + _j), s28, v$(SC_BASE + _j)
    .endfor
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     j4_fast4_no_sc
    .for _j, 0, 4
    FA_SOFTCAP         v$(SC_BASE + _j)
    .endfor
j4_fast4_no_sc:
    v_max_num_f32      v2, v$(SC_BASE), v$(SC_BASE + 1)
    v_max_num_f32      v3, v$(SC_BASE + 2), v$(SC_BASE + 3)
    v_max_num_f32      v2, v2, v3
    v_max_num_f32      v3, v28, v2         ; m_new
    v_sub_f32          v4, v28, v3
    v_mul_f32          v4, 0x3fb8aa3b, v4
    v_exp_f32          v4, v4
    v_cmp_eq_f32       vcc_lo, 0xff800000, v28
    v_mov_b32          v6, 0
    v_cndmask_b32      v4, v4, v6, vcc_lo  ; alpha
    .for _j, 0, 4
    v_sub_f32          v$(SC_BASE + _j), v$(SC_BASE + _j), v3
    v_mul_f32          v$(SC_BASE + _j), 0x3fb8aa3b, v$(SC_BASE + _j)
    v_exp_f32          v$(SC_BASE + _j), v$(SC_BASE + _j)
    .endfor
    v_add_f32          v5, v$(SC_BASE), v$(SC_BASE + 1)
    v_add_f32          v6, v$(SC_BASE + 2), v$(SC_BASE + 3)
    v_add_f32          v5, v5, v6
    v_fma_f32          v29, v29, v4, v5
    v_mov_b32          v28, v3
    .for _e, 0, EPL
    v_mul_f32          v$(O_BASE + _e), v$(O_BASE + _e), v4
    .endfor
    s_wait_dscnt       0
    .for _j, 0, 4
    .for _p, 0, Q_PAIRS
    v_lshrrev_b32      v7, 16, v$(8 + _j * Q_PAIRS + _p)
    v_cvt_f32_f16      v6, v$(8 + _j * Q_PAIRS + _p)
    v_cvt_f32_f16      v7, v7
    v_fma_f32          v$(O_BASE + _p * 2), v$(SC_BASE + _j), v6, v$(O_BASE + _p * 2)
    v_fma_f32          v$(O_BASE + _p * 2 + 1), v$(SC_BASE + _j), v7, v$(O_BASE + _p * 2 + 1)
    .endfor
    .endfor
    s_branch           j4_next
.endif
j4_do_scores:
    .for _j, 0, 4
    v_mov_b32          v$(SC_BASE + _j), 0xff800000
    s_mov_b32          s$(82 + _j), 0xff800000
    .if _j > 0
    s_cmp_gt_u32       s77, _j
    s_cbranch_scc0     sc$(_j)_done
    .endif
    v_mov_b32          v27, 0
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     sc$(_j)_no_mask
    s_cmp_eq_u32       s78, 0
    s_cbranch_scc1     sc$(_j)_mask_glob
    .if (_j & 1) == 0
    s_and_b32          s58, s$(80 + _j / 2), 0xffff
    .else
    s_lshr_b32         s58, s$(80 + _j / 2), 16
    .endif
    s_cmp_eq_u32       s58, 0xfc00
    s_cbranch_scc1     sc$(_j)_done
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     sc$(_j)_no_mask
    v_cvt_f32_f16      v27, s58
    v_mul_f32          v27, s60, v27
    s_branch           sc$(_j)_no_mask
sc$(_j)_mask_glob:
    .if _j == 0
    s_lshl_b32         s58, s75, 1
    .else
    s_add_co_u32       s58, s75, _j
    s_lshl_b32         s58, s58, 1
    .endif
    v_mov_b32          v2, s58
    global_load_u16    v27, v2, s[10:11] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_readfirstlane_b32 s58, v27
    s_cmp_eq_u32       s58, 0xfc00
    s_cbranch_scc1     sc$(_j)_done
    v_cvt_f32_f16      v27, v27
    v_mul_f32          v27, s60, v27
sc$(_j)_no_mask:
    .if D_MAX == 64
    ds_load_b32        v16, v25 offset:$(_j * TOKEN_BYTES)
    .elseif D_MAX == 128
    ds_load_b64        v[16:17], v25 offset:$(_j * TOKEN_BYTES)
    .elseif D_MAX == 256
    ds_load_b128       v[16:19], v25 offset:$(_j * TOKEN_BYTES)
    .elseif D_MAX == 512
    ds_load_b128       v[16:19], v25 offset:$(_j * TOKEN_BYTES)
    ds_load_b128       v[20:23], v25 offset:$(_j * TOKEN_BYTES + 16)
    .endif
    s_wait_dscnt       0
    v_mov_b32          v2, 0
    .for _p, 0, Q_PAIRS
    v_dot2_f32_f16     v2, v$(32 + _p), v$(16 + _p), v2
    .endfor
    v_add_f32_dpp      v2, v2, v2 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v2, v2, v2 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v2, v2, v2 row_xmask:4
    v_add_f32_dpp      v2, v2, v2 row_xmask:8
    v_permlanex16_b32  v3, v2, s64, s65
    v_add_f32          v2, v2, v3
    v_mul_f32          v2, s28, v2
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     sc$(_j)_no_sc
    FA_SOFTCAP         v2
sc$(_j)_no_sc:
    v_add_f32          v$(SC_BASE + _j), v2, v27
    v_readfirstlane_b32 s$(82 + _j), v$(SC_BASE + _j)
sc$(_j)_done:
    .endfor
    v_max_num_f32      v2, v$(SC_BASE), v$(SC_BASE + 1)
    v_max_num_f32      v3, v$(SC_BASE + 2), v$(SC_BASE + 3)
    v_max_num_f32      v2, v2, v3          ; m_blk
    v_readfirstlane_b32 s58, v2
    s_cmp_eq_u32       s58, 0xff800000     ; all 4 masked/OOB?
    s_cbranch_scc1     j4_next
    v_max_num_f32      v3, v28, v2         ; m_new
    v_sub_f32          v4, v28, v3
    v_mul_f32          v4, 0x3fb8aa3b, v4
    v_exp_f32          v4, v4
    v_cmp_eq_f32       vcc_lo, 0xff800000, v28
    v_mov_b32          v6, 0
    v_cndmask_b32      v4, v4, v6, vcc_lo  ; alpha
    .for _j, 0, 4
    v_sub_f32          v$(SC_BASE + _j), v$(SC_BASE + _j), v3
    v_mul_f32          v$(SC_BASE + _j), 0x3fb8aa3b, v$(SC_BASE + _j)
    v_exp_f32          v$(SC_BASE + _j), v$(SC_BASE + _j)
    .endfor
    v_add_f32          v5, v$(SC_BASE), v$(SC_BASE + 1)
    v_add_f32          v6, v$(SC_BASE + 2), v$(SC_BASE + 3)
    v_add_f32          v5, v5, v6
    v_fma_f32          v29, v29, v4, v5
    v_mov_b32          v28, v3
    .for _e, 0, EPL
    v_mul_f32          v$(O_BASE + _e), v$(O_BASE + _e), v4
    .endfor
    .for _j, 0, 4
    s_cmp_eq_u32       s$(82 + _j), 0xff800000
    s_cbranch_scc1     v_acc_skip_$(_j)
    .if D_MAX == 64
    ds_load_b32        v8, v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    .elseif D_MAX == 128
    ds_load_b64        v[8:9], v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    .elseif D_MAX == 256
    ds_load_b128       v[8:11], v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    .elseif D_MAX == 512
    ds_load_b128       v[8:11], v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES)
    ds_load_b128       v[12:15], v25 offset:$(LDS_V_OFF + _j * TOKEN_BYTES + 16)
    .endif
    s_wait_dscnt       0
    .for _p, 0, Q_PAIRS
    v_lshrrev_b32      v7, 16, v$(8 + _p)
    v_cvt_f32_f16      v6, v$(8 + _p)
    v_cvt_f32_f16      v7, v7
    v_fma_f32          v$(O_BASE + _p * 2), v$(SC_BASE + _j), v6, v$(O_BASE + _p * 2)
    v_fma_f32          v$(O_BASE + _p * 2 + 1), v$(SC_BASE + _j), v7, v$(O_BASE + _p * 2 + 1)
    .endfor
v_acc_skip_$(_j):
    .endfor
j4_next:
    v_add_nc_u32       v25, $(4 * TOKEN_BYTES), v25
    s_add_co_u32       s75, s75, 4
    s_add_co_u32       s79, s79, 8
    s_cmp_gt_u32       s77, 4
    s_cbranch_scc0     tile_compute_done
    s_sub_co_u32       s77, s77, 4
    s_branch           j4_loop

tile_compute_done:
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_add_co_u32       s73, s73, BKV
    s_add_co_u32       s76, s76, BKV
    s_add_co_u32       s6, s6, s61
    s_add_co_ci_u32    s7, s7, s62
    s_add_co_u32       s8, s8, s63
    s_add_co_ci_u32    s9, s9, s67
    s_branch           kv_tile_loop

kv_tile_done:
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     epi_exit
    s_and_b32          s58, s27, 64        ; SPLIT_KV?
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epi_normal
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s58, vcc_lo
    v_mov_b32          v2, 0
    global_store_b32   v2, v28, s[14:15] offset:0 scope:SCOPE_CU
    global_store_b32   v2, v29, s[14:15] offset:4 scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
    s_add_co_u32       s14, s14, 8
    s_add_co_ci_u32    s15, s15, 0
    v_mov_b32          v4, 1.0
    s_branch           epi_store_o
epi_normal:
    v_mov_b32          v4, 1.0
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epi_no_sinks
    s_lshl_b32         s58, s50, 2
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s59, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v3, s59
    v_max_num_f32      v5, v28, v3
    v_sub_f32          v4, v28, v5
    v_mul_f32          v4, 0x3fb8aa3b, v4
    v_exp_f32          v4, v4
    v_cmp_eq_f32       vcc_lo, 0, v29
    v_mov_b32          v6, 0
    v_cndmask_b32      v4, v4, v6, vcc_lo
    v_sub_f32          v3, v3, v5
    v_mul_f32          v3, 0x3fb8aa3b, v3
    v_exp_f32          v3, v3
    v_fma_f32          v29, v29, v4, v3
epi_no_sinks:
    v_rcp_f32          v5, v29
    v_cmp_eq_f32       vcc_lo, 0, v29
    v_mov_b32          v6, 0
    v_cndmask_b32      v5, v5, v6, vcc_lo
    v_mul_f32          v4, v4, v5
epi_store_o:
    v_lshlrev_b32      v2, EPL_LOG2, v1
    .for _e, 0, EPL
    v_mul_f32          v$(O_BASE + _e), v$(O_BASE + _e), v4
    .endfor
    v_add_nc_u32       v3, EPL, v2
    v_cmp_ge_u32       vcc_lo, s17, v3
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    epi_tail_chk
    v_lshlrev_b32      v5, 2, v2
.if D_MAX == 64
    global_store_b64   v5, v[34:35], s[14:15] offset:0 scope:SCOPE_CU
epi_tail_chk:
    s_mov_b32          exec_lo, s58
    s_wait_storecnt    0
.else
    .for _g, 0, (EPL / 4)
    global_store_b128  v5, v[$(O_BASE + _g * 4):$(O_BASE + _g * 4 + 3)], s[14:15] offset:$(_g * 16) scope:SCOPE_CU
    .endfor
epi_tail_chk:
    s_mov_b32          exec_lo, s58
    s_and_b32          s59, s17, $(EPL - 1)
    s_cmp_eq_u32       s59, 0
    s_cbranch_scc1     epi_wait
    v_cmp_lt_u32       vcc_lo, s17, v3
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    epi_tail_done
    v_lshlrev_b32      v5, 2, v2
    .for _e, 0, EPL
    .if _e == 0
    v_mov_b32          v6, v2
    .else
    v_add_nc_u32       v6, _e, v2
    .endif
    v_cmp_gt_u32       vcc_lo, s17, v6
    s_and_saveexec_b32 s59, vcc_lo
    global_store_b32   v5, v$(O_BASE + _e), s[14:15] offset:$(_e * 4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s59
    .endfor
epi_tail_done:
    s_mov_b32          exec_lo, s58
epi_wait:
    s_wait_storecnt    0
.endif
epi_exit:
    s_endpgm
