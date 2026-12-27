; Parameterized template for mul_mat_q6_k_wmma.spasm (MM4_T16=0) and mul_mat_q6_k_t16_wmma.spasm (MM4_T16=1)
; 4 Wave32s/WG (wg_x = 128), 2x2 wave tiling, overlapped b128 A+B loads, 10240 B LDS.
; Launch: grid = (ceil(M / 64) * 128, ceil(N / 64), ne12), wg = (128, 1, 1)

.ifndef MM4_T16
    .error "mm_q6_k_wmma64_rdna4.inc: caller must define MM4_T16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

    MM4_64_PROLOGUE_HEADONLY magic_sub=0xe420e420

    .if MM4_T16
    s_lshl_b32         s8, s23, 4
    v_lshrrev_b32      v7, 4, v6
    v_and_b32          v6, 15, v6
    v_mul_lo_u32       v10, v7, s8
    v_lshlrev_b32      v7, 1, v6
    v_add_nc_u32       v113, v10, v7       ; a_d_off (Q6_K_T16)
    v_lshlrev_b32      v6, 4, v6
    v_add_nc_u32       v10, v10, v6        ; a_sc_off (Q6_K_T16)
    .else
    v_mul_lo_u32       v10, v6, s23        ; a_row_byte_off
    .endif

    MM4_64_PROLOGUE_B_HEADONLY
    MM4_64_ZERO_ACC

    s_mov_b32          s13, 0
    v_mov_b32          v75, 0xc2000000     ; -32.0f
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0x03030303
    .if MM4_T16
    v_lshlrev_b32      v77, 8, v12         ; h * 256 (Q6_K_T16)
    .else
    v_lshlrev_b32      v77, 4, v12         ; h * 16
    .endif

k_loop:
    global_load_b128   v[80:83], v11, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[84:87], v11, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[88:91], v11, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[92:95], v11, s[18:19] offset:48 scope:SCOPE_CU
    s_and_b32          s43, s13, 7         ; sub (0..7)
    s_lshr_b32         s44, s43, 2         ; n (0..1)
    s_and_b32          s45, s43, 3         ; q_grp (0..3)
    s_cmp_lg_u32       s45, 0              ; q_grp != 0 -> all A cached!
    s_cbranch_scc1     q6k_loads_wait
    v_add_nc_u32       v3, v10, v77
    .if MM4_T16
    s_lshl_b32         s47, s44, 10        ; 1024 * n (Q6_K_T16)
    .else
    s_lshl_b32         s47, s44, 6         ; 64 * n
    .endif
    v_add_nc_u32       v4, s47, v3         ; ql0 offset
    .if MM4_T16
    s_lshl_b32         s48, s44, 9         ; 512 * n (Q6_K_T16)
    s_add_co_u32       s48, s48, 2048
    .else
    s_lshl_b32         s48, s44, 5         ; 32 * n
    s_add_co_u32       s48, s48, 128
    .endif
    v_add_nc_u32       v5, s48, v3         ; qh offset
    global_load_b128   v[105:108], v4, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[109:112], v4, s[16:17] offset:$(MM4_T16 ? 512 : 32) scope:SCOPE_CU
    global_load_b128   v[101:104], v5, s[16:17] offset:0 scope:SCOPE_CU
    s_cmp_lg_u32       s43, 0              ; sub == 0 -> also load d & scales[0..15]
    s_cbranch_scc1     q6k_loads_wait
    .if MM4_T16
    global_load_u16    v96,       v113, s[16:17] offset:3328 scope:SCOPE_CU
    global_load_b128   v[97:100], v10,  s[16:17] offset:3072 scope:SCOPE_CU
    .else
    global_load_u16    v96,       v10, s[16:17] offset:208 scope:SCOPE_CU
    global_load_b128   v[97:100], v10, s[16:17] offset:192 scope:SCOPE_CU
    .endif
q6k_loads_wait:
    s_wait_loadcnt     0
    MM4_64_PACK_STORE_B src_base=80, lds_off=5120

    s_cmp_lg_u32       s43, 0
    s_cbranch_scc1     q6k_d_cached
    v_cvt_f32_f16      v96, v96
q6k_d_cached:
    s_lshr_b32         s46, s43, 1         ; dw_idx (0..3)
    s_cmp_eq_u32       s46, 0
    s_cbranch_scc0     q6k_sc_not0
    v_mov_b32          v2, v97
    s_branch           q6k_sc_got
q6k_sc_not0:
    s_cmp_eq_u32       s46, 1
    s_cbranch_scc0     q6k_sc_not1
    v_mov_b32          v2, v98
    s_branch           q6k_sc_got
q6k_sc_not1:
    s_cmp_eq_u32       s46, 2
    s_cbranch_scc0     q6k_sc_is3
    v_mov_b32          v2, v99
    s_branch           q6k_sc_got
q6k_sc_is3:
    v_mov_b32          v2, v100
q6k_sc_got:
    s_and_b32          s46, s43, 1
    s_lshl_b32         s46, s46, 4         ; (sub & 1) * 16
    v_lshlrev_b32      v3, 3, v12          ; h * 8
    v_add_nc_u32       v3, s46, v3         ; bit offset (0, 8, 16, or 24)
    v_bfe_i32          v2, v2, v3, 8       ; signed int8 scale
    v_cvt_f32_i32      v2, v2
    v_mul_f32          v1, v96, v2         ; d_eff = d * sc
    s_and_b32          s46, s45, 1
    s_cmp_eq_u32       s46, 0
    s_cbranch_scc0     q6k_use_ql1
    .for _w, 0, 4
    v_mov_b32          v$(68 + _w), v$(105 + _w)
    .endr
    s_branch           q6k_ql_ready
q6k_use_ql1:
    .for _w, 0, 4
    v_mov_b32          v$(68 + _w), v$(109 + _w)
    .endr
q6k_ql_ready:
    s_lshr_b32         s47, s45, 1
    s_lshl_b32         s47, s47, 2         ; ql_sh (0 or 4)
    s_lshl_b32         s49, s45, 1         ; qh_sh (0, 2, 4, 6)
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    .for _w, 0, 4
        .set _d0, (6 + (_w % 2) * 2)
    v_lshrrev_b32      v5, s47, v$(68 + _w)
    v_lshrrev_b32      v64, s49, v$(101 + _w)
    v_and_b32          v5, s41, v5
    v_and_b32          v64, s42, v64
    v_lshl_or_b32      v5, v64, 4, v5
    v_perm_b32         v$(_d0),     s50, v5, s51
    v_perm_b32         v$(_d0 + 1), s50, v5, s52
    v_pk_add_f16       v$(_d0),     v$(_d0),     s53
    v_pk_add_f16       v$(_d0 + 1), v$(_d0 + 1), s53
    v_pk_mul_f16       v$(_d0),     v$(_d0),     v1
    v_pk_mul_f16       v$(_d0 + 1), v$(_d0 + 1), v1
        .if (_w % 2) == 1
    ds_store_b128      v13, v[6:9] offset:$((_w / 2) * 16)
        .endif
    .endr
    s_cmp_eq_u32       s43, 7
    s_cbranch_scc0     q6k_no_adv
    s_add_co_u32       s16, s16, $(MM4_T16 ? 3360 : 210)
    s_add_co_ci_u32    s17, s17, 0
q6k_no_adv:

    MM4_64_WMMA_STEP
    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s22
    s_cbranch_scc1     k_loop

    MM4_64_EPILOGUE_HEADONLY
