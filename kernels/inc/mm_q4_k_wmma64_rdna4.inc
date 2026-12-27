; Parameterized template for mul_mat_q4_k_wmma.spasm (MM4_T16=0) and mul_mat_q4_k_t16_wmma.spasm (MM4_T16=1)
; 4 Wave32s/WG (wg_x = 128), 2x2 wave tiling, overlapped b128 A+B loads, 10240 B LDS.
; Launch: grid = (ceil(M / 64) * 128, ceil(N / 64), ne12), wg = (128, 1, 1)

.ifndef MM4_T16
    .error "mm_q4_k_wmma64_rdna4.inc: caller must define MM4_T16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

    MM4_64_PROLOGUE_HEADONLY magic_sub=0xe400e400

    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_sb * 2304
    v_lshrrev_b32      v7, 4, v6
    v_and_b32          v6, 15, v6
    v_mul_lo_u32       v10, v7, s8
    v_lshlrev_b32      v6, 4, v6
    v_add_nc_u32       v10, v10, v6        ; a_hdr_byte_off (Q4_K_T16)
    .else
    v_mul_lo_u32       v10, v6, s23        ; a_row_byte_off
    .endif

    MM4_64_PROLOGUE_B_HEADONLY
    MM4_64_ZERO_ACC

    s_mov_b32          s13, 0
    s_mov_b32          s40, 0x3f3f3f3f
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0x30303030
    .if MM4_T16
    v_lshlrev_b32      v77, 8, v12         ; h * 256 (Q4_K_T16)
    .else
    v_lshlrev_b32      v77, 4, v12         ; h * 16
    .endif

k_loop:
    global_load_b128   v[80:83], v11, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[84:87], v11, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[88:91], v11, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[92:95], v11, s[18:19] offset:48 scope:SCOPE_CU
    s_and_b32          s43, s13, 7         ; sb (0..7)
    s_and_b32          s44, s43, 1         ; sb & 1
    s_cmp_lg_u32       s44, 0              ; odd sb -> qs & hdr already cached!
    s_cbranch_scc1     q4k_loads_wait
    s_lshr_b32         s44, s43, 1         ; g = sb >> 1 (0..3)
    .if MM4_T16
    s_lshl_b32         s44, s44, 9         ; g * 512 (Q4_K_T16)
    s_add_co_u32       s44, s44, 256       ; 256 + g * 512
    .else
    s_lshl_b32         s44, s44, 5         ; g * 32
    s_add_co_u32       s44, s44, 16        ; 16 + g * 32
    .endif
    v_add_nc_u32       v2, v10, v77        ; a_row_off + h * 16
    v_add_nc_u32       v2, s44, v2         ; qs gmem offset
    global_load_b128   v[68:71], v2,  s[16:17] offset:0 scope:SCOPE_CU
    s_cmp_lg_u32       s43, 0              ; sb == 0 -> also load hdr
    s_cbranch_scc1     q4k_loads_wait
    global_load_b128   v[64:67], v10, s[16:17] offset:0 scope:SCOPE_CU
q4k_loads_wait:
    s_wait_loadcnt     0
    MM4_64_PACK_STORE_B src_base=80, lds_off=5120

    s_cmp_lg_u32       s43, 0
    s_cbranch_scc1     q4k_hdr_cached
    v_lshrrev_b32      v97, 16, v64
    v_cvt_f32_f16      v96, v64            ; d
    v_cvt_f32_f16      v97, v97            ; dmin
    v_xor_b32          v97, 0x80000000, v97 ; -dmin
    v_and_b32          v98, s40, v65       ; sc[0..3]
    v_and_b32          v99, s40, v66       ; m[0..3]
    v_and_b32          v100, s41, v67
    v_lshrrev_b32      v5, 2, v65
    v_and_b32          v5, s42, v5
    v_or_b32           v100, v100, v5      ; sc[4..7]
    v_lshrrev_b32      v101, 4, v67
    v_and_b32          v101, s41, v101
    v_lshrrev_b32      v5, 2, v66
    v_and_b32          v5, s42, v5
    v_or_b32           v101, v101, v5      ; m[4..7]
q4k_hdr_cached:
    s_and_b32          s45, s43, 3
    s_lshl_b32         s45, s45, 3
    s_cmp_lt_u32       s43, 4
    s_cbranch_scc0     q4k_sc_hi
    v_lshrrev_b32      v3, s45, v98
    v_lshrrev_b32      v4, s45, v99
    s_branch           q4k_sc_sel
q4k_sc_hi:
    v_lshrrev_b32      v3, s45, v100
    v_lshrrev_b32      v4, s45, v101
q4k_sc_sel:
    v_and_b32          v3, 0xff, v3
    v_and_b32          v4, 0xff, v4
    v_cvt_f32_u32      v3, v3
    v_cvt_f32_u32      v4, v4
    v_mul_f32          v1, v96, v3         ; d_eff = d * sc
    v_mul_f32          v2, v97, v4         ; -m_eff = -dmin * m
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    v_cvt_pk_rtz_f16_f32 v2, v2, v2
    s_and_b32          s46, s43, 1
    s_lshl_b32         s46, s46, 2
    .for _w, 0, 4
        .set _d0, (6 + (_w % 2) * 2)
    v_lshrrev_b32      v5, s46, v$(68 + _w)
    v_and_b32          v5, s41, v5
    v_perm_b32         v$(_d0),     s50, v5, s51
    v_perm_b32         v$(_d0 + 1), s50, v5, s52
    v_pk_add_f16       v$(_d0),     v$(_d0),     s53
    v_pk_add_f16       v$(_d0 + 1), v$(_d0 + 1), s53
    v_pk_fma_f16       v$(_d0),     v$(_d0),     v1, v2
    v_pk_fma_f16       v$(_d0 + 1), v$(_d0 + 1), v1, v2
        .if (_w % 2) == 1
    ds_store_b128      v13, v[6:9] offset:$((_w / 2) * 16)
        .endif
    .endr
    s_cmp_eq_u32       s43, 7
    s_cbranch_scc0     q4k_no_adv
    s_add_co_u32       s16, s16, $(MM4_T16 ? 2304 : 144)
    s_add_co_ci_u32    s17, s17, 0
q4k_no_adv:

    MM4_64_WMMA_STEP
    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s22
    s_cbranch_scc1     k_loop

    MM4_64_EPILOGUE_HEADONLY
