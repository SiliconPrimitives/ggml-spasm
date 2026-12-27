; Template for RDNA 4 (gfx1201) 64x64x32 WMMA MUL_MAT IQ4_NL & MXFP4 x F32 -> F32
; Caller defines:
;   .set MM4_IS_MXFP4, 0 (IQ4_NL) | 1 (MXFP4)

.ifndef MM4_IS_MXFP4
    .error "mm_lut4_wmma64_rdna4.inc: caller must define MM4_IS_MXFP4 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.set LUT4_BLK_BYTES, (MM4_IS_MXFP4 ? 17 : 18)
.set LUT4_QS_OFF,    (MM4_IS_MXFP4 ? 1  : 2)

    MM4_64_PROLOGUE_PTRS
    v_mul_lo_u32       v10, v6, s23
    v_add_nc_u32       v12, LUT4_QS_OFF, v10
    v_lshlrev_b32      v77, 2, v5

    MM4_64_PROLOGUE_B
    s_mov_b32          s41, 0x0f0f0f0f
    .if MM4_IS_MXFP4
    s_mov_b32          s42, 0xc1800000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x01010101
    v_mov_b32          v64, 0x13121110
    v_mov_b32          v65, 0x1c181614
    v_mov_b32          v66, 0x0d0e0f10
    v_mov_b32          v67, 0x04080a0c
    .else
    s_mov_b32          s42, 0xc3000000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x01010101
    v_mov_b32          v64, 0x3f2d1801
    v_mov_b32          v65, 0x766a5d4f
    v_mov_b32          v66, 0xa6998d81
    v_mov_b32          v67, 0xf1d9c5b5
    .endif
    MM4_64_ZERO_ACC

    s_mov_b32          s13, 0
k_loop:
    global_load_b128   v[80:83], v11, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[84:87], v11, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[88:91], v11, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[92:95], v11, s[18:19] offset:48 scope:SCOPE_CU
    .if MM4_IS_MXFP4
    global_load_u8     v1, v10, s[16:17] scope:SCOPE_CU
    .else
    global_load_u16    v1, v10, s[16:17] scope:SCOPE_CU
    .endif
    global_load_b128   v[68:71], v12, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
    MM4_64_PACK_STORE_B
    .if MM4_IS_MXFP4
    v_cmp_gt_u32       vcc_lo, 2, v1
    v_mov_b32          v2, 0x00200000
    v_lshlrev_b32      v2, v1, v2
    v_add_nc_u32       v3, -1, v1
    v_lshlrev_b32      v3, 23, v3
    v_cndmask_b32      v1, v3, v2, vcc_lo
    .else
    v_cvt_f32_f16      v1, v1
    .endif
    v_mul_f32          v75, s42, v1
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
    v_lshrrev_b32      v2, v77, v$(68 + _w)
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
    v_fma_f32          v3, v3, v1, v75
    v_fma_f32          v4, v4, v1, v75
    v_cvt_pk_rtz_f16_f32 v$(_d0), v3, v4
    v_cvt_f32_ubyte2   v3, v2
    v_cvt_f32_ubyte3   v4, v2
    v_fma_f32          v3, v3, v1, v75
    v_fma_f32          v4, v4, v1, v75
    v_cvt_pk_rtz_f16_f32 v$(_d0+1), v3, v4
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:0
        .elseif _w == 3
    ds_store_b128      v13, v[6:9] offset:16
        .endif
    .endr
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    MM4_64_WMMA_BODY
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_add_co_u32       s16, s16, LUT4_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s22
    s_cbranch_scc1     k_loop

    MM4_64_EPILOGUE
