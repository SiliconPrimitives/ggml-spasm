; Template for RDNA 4 (gfx1201) 64x64x32 WMMA MUL_MAT IQ4_XS[_T16] x F32 -> F32
; Caller defines: .set MM4_T16, 0 (plain) | 1 (T16 repacked)

.ifndef MM4_T16
    .error "mm_iq4_xs_wmma64_rdna4.inc: caller must define MM4_T16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.set IQ464_MUL,  (MM4_T16 ? 16 : 1)
.set IQ464_SB,   (136 * IQ464_MUL)
.set IQ464_QOFF, (MM4_T16 ? 96 : 10)

    MM4_64_PROLOGUE_PTRS

    .if MM4_T16
    s_lshl_b32         s8, s23, 4
    v_lshrrev_b32      v7, 4, v6
    v_and_b32          v6, 15, v6
    v_mul_lo_u32       v10, v7, s8
    v_lshlrev_b32      v7, 4, v6
    v_add_nc_u32       v96, v10, v7
    v_lshlrev_b32      v6, 3, v6
    v_add_nc_u32       v10, v10, v6
    .else
    v_mul_lo_u32       v10, v6, s23
    .endif
    v_lshlrev_b32      v77, 2, v5

    MM4_64_PROLOGUE_B
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0xc3000000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x01010101
    v_mov_b32          v64, 0x3f2d1801
    v_mov_b32          v65, 0x766a5d4f
    v_mov_b32          v66, 0xa6998d81
    v_mov_b32          v67, 0xf1d9c5b5
    MM4_64_ZERO_ACC

    s_lshr_b32         s14, s22, 3
    s_mov_b32          s13, 0
sb_loop:
    global_load_b64    v[72:73], v10, s[16:17] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v74, v72
    v_lshrrev_b32      v75, 16, v72
    v_mov_b32          v76, v73

    .for _sb, 0, 8
    global_load_b128   v[68:71], v$(IQ464_QOFF), s[16:17] offset:$((8 + _sb*16)*IQ464_MUL) scope:SCOPE_CU
    MM4_64_LOAD_STORE_B
        .if _sb == 0
    v_and_b32          v3, 15, v76
    v_and_b32          v4, 3, v75
        .else
    v_bfe_u32          v3, v76, $(_sb*4), 4
    v_bfe_u32          v4, v75, $(_sb*2), 2
        .endif
    v_lshl_or_b32      v3, v4, 4, v3
    v_add_nc_u32       v3, -32, v3
    v_cvt_f32_i32      v3, v3
    v_mul_f32          v1, v74, v3
    v_mul_f32          v12, s42, v1
        .for _w, 0, 4
            .set _d0, ((_w & 1) == 0 ? 6 : 8)
    v_lshrrev_b32      v2, v77, v$(68+_w)
    v_and_b32          v2, s41, v2
    v_and_b32          v5, s43, v2
    v_perm_b32         v3, v65, v64, v5
    v_perm_b32         v4, v67, v66, v5
    v_lshrrev_b32      v5, 3, v2
    v_and_b32          v5, s44, v5
    v_mul_lo_u32       v5, 255, v5
    v_bfi_b32          v2, v5, v4, v3
    v_cvt_f32_ubyte0   v3, v2
    v_cvt_f32_ubyte1   v4, v2
    v_fma_f32          v3, v3, v1, v12
    v_fma_f32          v4, v4, v1, v12
    v_cvt_pk_rtz_f16_f32 v$(_d0), v3, v4
    v_cvt_f32_ubyte2   v3, v2
    v_cvt_f32_ubyte3   v4, v2
    v_fma_f32          v3, v3, v1, v12
    v_fma_f32          v4, v4, v1, v12
    v_cvt_pk_rtz_f16_f32 v$(_d0+1), v3, v4
            .if _w == 1
    ds_store_b128      v13, v[6:9] offset:0
            .endif
            .if _w == 3
    ds_store_b128      v13, v[6:9] offset:16
            .endif
        .endr
    MM4_64_WMMA_STEP
    .endr

    s_add_co_u32       s16, s16, $(IQ464_SB)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s14
    s_cbranch_scc1     sb_loop

    MM4_64_EPILOGUE
