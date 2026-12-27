; Template for RDNA 4 (gfx1201) 64x64x32 WMMA MUL_MAT Q5_K[_T16] x F32 -> F32
; Caller defines: .set MM4_T16, 0 (plain) | 1 (T16 repacked)

.ifndef MM4_T16
    .error "mm_q5_k_wmma64_rdna4.inc: caller must define MM4_T16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.set Q5K64_MUL, (MM4_T16 ? 16 : 1)
.set Q5K64_SB,  (176 * Q5K64_MUL)

    MM4_64_PROLOGUE_PTRS has_magic=1, magic_sub=0xe400e400

    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_sb * 2816
    v_lshrrev_b32      v7, 4, v6
    v_and_b32          v6, 15, v6
    v_mul_lo_u32       v10, v7, s8
    v_lshlrev_b32      v6, 4, v6
    v_add_nc_u32       v10, v10, v6        ; a_hdr_off (Q5_K_T16)
    v_lshlrev_b32      v6, 8, v5           ; half * 256
    v_add_nc_u32       v12, v10, v6        ; a_qs_base (Q5_K_T16)
    .else
    v_mul_lo_u32       v10, v6, s23
    v_lshlrev_b32      v6, 4, v5
    v_add_nc_u32       v12, v10, v6
    .endif

    MM4_64_PROLOGUE_B
    s_mov_b32          s40, 0x3f3f3f3f
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0x30303030
    s_mov_b32          s43, 0x000000ff
    s_mov_b32          s44, 0x10101010
    MM4_64_ZERO_ACC

    s_lshr_b32         s14, s22, 3
    s_mov_b32          s13, 0
sb_loop:
    global_load_b128   v[64:67], v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[96:99], v12, s[16:17] offset:$(16*Q5K64_MUL) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v2, 16, v64
    v_cvt_f32_f16      v72, v64
    v_cvt_f32_f16      v73, v2
    v_xor_b32          v73, 0x80000000, v73
    v_and_b32          v74, s40, v65
    v_and_b32          v75, s40, v66
    v_and_b32          v76, s41, v67
    v_lshrrev_b32      v5, 2, v65
    v_and_b32          v5, s42, v5
    v_or_b32           v76, v76, v5
    v_lshrrev_b32      v77, 4, v67
    v_and_b32          v77, s41, v77
    v_lshrrev_b32      v5, 2, v66
    v_and_b32          v5, s42, v5
    v_or_b32           v77, v77, v5

    .for _sb, 0, 8
        .if (_sb & 1) == 0
    global_load_b128   v[68:71], v12, s[16:17] offset:$((48 + (_sb/2)*32)*Q5K64_MUL) scope:SCOPE_CU
        .endif
    MM4_64_LOAD_STORE_B
        .set _sc_r, (_sb < 4 ? 74 : 76)
        .set _m_r,  (_sb < 4 ? 75 : 77)
        .set _sh,   ((_sb & 3) * 8)
        .if _sh == 0
    v_and_b32          v3, s43, v$(_sc_r)
    v_and_b32          v4, s43, v$(_m_r)
        .else
    v_lshrrev_b32      v3, $(_sh), v$(_sc_r)
    v_lshrrev_b32      v4, $(_sh), v$(_m_r)
    v_and_b32          v3, s43, v3
    v_and_b32          v4, s43, v4
        .endif
    v_cvt_f32_u32      v3, v3
    v_cvt_f32_u32      v4, v4
    v_mul_f32          v1, v72, v3
    v_mul_f32          v2, v73, v4
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    v_cvt_pk_rtz_f16_f32 v2, v2, v2
        .for _w, 0, 4
            .set _d0, ((_w & 1) == 0 ? 6 : 8)
            .if (_sb & 1) != 0
    v_lshrrev_b32      v5, 4, v$(68+_w)
    v_and_b32          v5, s41, v5
            .else
    v_and_b32          v5, s41, v$(68+_w)
            .endif
            .if _sb < 4
    v_lshlrev_b32      v16, $(4-_sb), v$(96+_w)
    v_and_or_b32       v5, v16, s44, v5
            .else
                .if _sb == 4
    v_and_or_b32       v5, v$(96+_w), s44, v5
                .else
    v_lshrrev_b32      v16, $(_sb-4), v$(96+_w)
    v_and_or_b32       v5, v16, s44, v5
                .endif
            .endif
    v_perm_b32         v$(_d0),   s50, v5, s51
    v_perm_b32         v$(_d0+1), s50, v5, s52
    v_pk_add_f16       v$(_d0),   v$(_d0),   s53
    v_pk_add_f16       v$(_d0+1), v$(_d0+1), s53
    v_pk_fma_f16       v$(_d0),   v$(_d0),   v1, v2
    v_pk_fma_f16       v$(_d0+1), v$(_d0+1), v1, v2
            .if _w == 1
    ds_store_b128      v13, v[6:9] offset:0
            .endif
            .if _w == 3
    ds_store_b128      v13, v[6:9] offset:16
            .endif
        .endr
    MM4_64_WMMA_STEP
    .endr

    s_add_co_u32       s16, s16, $(Q5K64_SB)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s14
    s_cbranch_scc1     sb_loop

    MM4_64_EPILOGUE
