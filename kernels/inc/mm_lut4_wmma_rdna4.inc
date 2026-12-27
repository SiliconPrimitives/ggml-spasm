; Template for RDNA 4 (gfx1201) Large 128x128x32 Double-Buffered XOR-Swizzled WMMA
; MUL_MAT IQ4_NL & MXFP4 x F32 -> F32 (4-bit LUT-dequantized 32-elem blocks)
; Caller defines:
;   .set MM4_IS_MXFP4, 0 (IQ4_NL) | 1 (MXFP4)

.ifndef MM4_IS_MXFP4
    .error "mm_lut4_wmma_rdna4.inc: caller must define MM4_IS_MXFP4 (0 or 1)"
.endif
.set MM4_TILE, 0
.set MM4_T16, 0
.include "mm_rdna4_wmma_common.inc"

.set LUT4_BLK_BYTES, (MM4_IS_MXFP4 ? 17 : 18)
.set LUT4_QS_OFF,    (MM4_IS_MXFP4 ? 1  : 2)

    MM4_HEADER
    MM4_PROLOGUE_PTRS

    v_mul_lo_u32       v10, v3, s23
    v_add_nc_u32       v11, LUT4_QS_OFF, v10
    v_lshlrev_b32      v124, 2, v2

    MM4_PROLOGUE_B_SWIZ
    s_mov_b32          s41, 0x0f0f0f0f
    .if MM4_IS_MXFP4
    s_mov_b32          s42, 0xc1800000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x01010101
    v_mov_b32          v128, 0x13121110
    v_mov_b32          v129, 0x1c181614
    v_mov_b32          v130, 0x0d0e0f10
    v_mov_b32          v131, 0x04080a0c
    .else
    s_mov_b32          s42, 0xc3000000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x01010101
    v_mov_b32          v128, 0x3f2d1801
    v_mov_b32          v129, 0x766a5d4f
    v_mov_b32          v130, 0xa6998d81
    v_mov_b32          v131, 0xf1d9c5b5
    .endif
    MM4_ZERO_ACC

.macro LUT4_LOAD_A
    .if MM4_IS_MXFP4
    global_load_u8     v1, v10, s[16:17] scope:SCOPE_CU
    .else
    global_load_u16    v1, v10, s[16:17] scope:SCOPE_CU
    .endif
    global_load_b128   v[2:5], v11, s[16:17] scope:SCOPE_CU
.endm

.macro LUT4_UNPACK_A buf
    .set _off, (\buf * MM4_BUF_STRIDE)
    s_wait_loadcnt     4
    .if MM4_IS_MXFP4
    v_cmp_gt_u32       vcc_lo, 2, v1
    v_mov_b32          v16, 0x00200000
    v_lshlrev_b32      v16, v1, v16
    v_add_nc_u32       v17, -1, v1
    v_lshlrev_b32      v17, 23, v17
    v_cndmask_b32      v1, v17, v16, vcc_lo
    .else
    v_cvt_f32_f16      v1, v1
    .endif
    v_mul_f32          v99, s42, v1
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
    v_lshrrev_b32      v16, v124, v$(2 + _w)
    v_and_b32          v16, s41, v16
    v_and_b32          v19, s43, v16
    v_perm_b32         v17, v129, v128, v19
    v_perm_b32         v18, v131, v130, v19
    v_lshrrev_b32      v19, 3, v16
    v_and_b32          v19, s44, v19
    v_mul_lo_u32       v19, 255, v19
    v_bfi_b32          v16, v19, v18, v17
    v_cvt_f32_ubyte0   v17, v16
    v_cvt_f32_ubyte1   v18, v16
    v_fma_f32          v17, v17, v1, v99
    v_fma_f32          v18, v18, v1, v99
    v_cvt_pk_rtz_f16_f32 v$(_d0), v17, v18
    v_cvt_f32_ubyte2   v17, v16
    v_cvt_f32_ubyte3   v18, v16
    v_fma_f32          v17, v17, v1, v99
    v_fma_f32          v18, v18, v1, v99
    v_cvt_pk_rtz_f16_f32 v$(_d0+1), v17, v18
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:_off
        .elseif _w == 3
    ds_store_b128      v14, v[6:9] offset:_off
        .endif
    .endr
.endm

    LUT4_LOAD_A
    MM4_LOAD_B
    LUT4_UNPACK_A 0
    MM4_STORE_B_NO_ADV 0

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, LUT4_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    .for _st, 0, 2
    LUT4_LOAD_A
    MM4_LOAD_B
    MM4_WMMA_STEP _st
    LUT4_UNPACK_A $(1 - _st)
    MM4_STORE_B_NO_ADV $(1 - _st)

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf$(1 - _st)

    s_add_co_u32       s16, s16, LUT4_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    .endr
    s_branch           pipe_loop

tail_buf0:
    MM4_WMMA_STEP 0
    s_branch           epilogue

tail_buf1:
    MM4_WMMA_STEP 1
    MM4_EPILOGUE
