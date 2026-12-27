; Template for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT IQ4_XS[_T16] x F32 -> F32
; Caller defines:
;   .set MM4_TILE, 0 (128x128 lg) | 1 (128x64) | 2 (64x128)
;   .set MM4_T16,  0 (plain)      | 1 (T16 repacked)

.include "inc/mm_rdna4_wmma_common.inc"

.set IQ4_OFF_MUL, (MM4_T16 ? 16 : 1)
.set IQ4_SB_BYTES, (136 * IQ4_OFF_MUL)
.set IQ4_QOFF_V,  (MM4_T16 ? 11 : 10)
.set IQ4_BIAS,    (99  + MM4_R)
.set IQ4_H4,      (124 + MM4_R)
.set IQ4_SEL,     (125 + MM4_R)
.set IQ4_HDR,     (126 + MM4_R)
.set IQ4_LUT0,    (128 + MM4_R)
.set IQ4_D,       (132 + MM4_R)
.set IQ4_SCH,     (133 + MM4_R)
.set IQ4_SCL,     (134 + MM4_R)
.set IQ4_QS,      (136 + MM4_R)

    MM4_HEADER
    MM4_PROLOGUE_PTRS 0, 0

    .if MM4_T16
    s_lshl_b32         s8, s23, 4
    v_lshrrev_b32      v4, 4, v3
    v_and_b32          v5, 15, v3
    v_mul_lo_u32       v10, v4, s8
    v_lshlrev_b32      v6, 4, v5
    v_add_nc_u32       v11, v10, v6
    v_lshlrev_b32      v5, 3, v5
    v_add_nc_u32       v10, v10, v5
    .else
    v_mul_lo_u32       v10, v3, s23
    .endif
    v_lshlrev_b32      v$(IQ4_H4), 2, v2

    MM4_PROLOGUE_B_SWIZ
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0xc3000000
    s_mov_b32          s43, 0x07070707
    s_mov_b32          s44, 0x08080808
    v_mov_b32          v$(IQ4_SEL),    0x00008000
    v_mov_b32          v$(IQ4_LUT0),   0x3f2d1801
    v_mov_b32          v$(IQ4_LUT0+1), 0x766a5d4f
    v_mov_b32          v$(IQ4_LUT0+2), 0xa6998d81
    v_mov_b32          v$(IQ4_LUT0+3), 0xf1d9c5b5
    MM4_ZERO_ACC

    s_lshr_b32         s12, s22, 3

.macro IQ4_UNPACK_STORE buf
    .set _off, (\buf * MM4_BUF_STRIDE)
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
    v_lshrrev_b32      v16, v$(IQ4_H4), v$(IQ4_QS+_w)
    v_and_b32          v16, s41, v16
    v_and_b32          v19, s43, v16
    v_perm_b32         v17, v$(IQ4_LUT0+1), v$(IQ4_LUT0),   v19
    v_perm_b32         v18, v$(IQ4_LUT0+3), v$(IQ4_LUT0+2), v19
    v_and_b32          v19, s44, v16
    v_perm_b32         v19, 0, v$(IQ4_SEL), v19
    v_bfi_b32          v16, v19, v18, v17
    v_cvt_f32_ubyte0   v17, v16
    v_cvt_f32_ubyte1   v18, v16
    v_fma_f32          v17, v17, v1, v$(IQ4_BIAS)
    v_fma_f32          v18, v18, v1, v$(IQ4_BIAS)
    v_cvt_pk_rtz_f16_f32 v$(_d0), v17, v18
    v_cvt_f32_ubyte2   v17, v16
    v_cvt_f32_ubyte3   v18, v16
    v_fma_f32          v17, v17, v1, v$(IQ4_BIAS)
    v_fma_f32          v18, v18, v1, v$(IQ4_BIAS)
    v_cvt_pk_rtz_f16_f32 v$(_d0+1), v17, v18
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:$(_off)
        .endif
        .if _w == 3
    ds_store_b128      v14, v[6:9] offset:$(_off)
        .endif
    .endr
.endm

.macro IQ4_DEQ_SB sb, buf, is_hdr, lbl_skip
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     \lbl_skip
    .endif
    s_wait_loadcnt     $(MM4_B_LOADS)
    .if \is_hdr
    v_cvt_f32_f16      v$(IQ4_D), v$(IQ4_HDR)
    v_lshrrev_b32      v$(IQ4_SCH), 16, v$(IQ4_HDR)
    v_mov_b32          v$(IQ4_SCL), v$(IQ4_HDR+1)
    v_and_b32          v3, 15, v$(IQ4_SCL)
    v_and_b32          v4, 3, v$(IQ4_SCH)
    .else
    v_bfe_u32          v3, v$(IQ4_SCL), $(\sb*4), 4
    v_bfe_u32          v4, v$(IQ4_SCH), $(\sb*2), 2
    .endif
    v_lshl_or_b32      v3, v4, 4, v3
    v_add_nc_u32       v3, -32, v3
    v_cvt_f32_i32      v3, v3
    v_mul_f32          v1, v$(IQ4_D), v3
    v_mul_f32          v$(IQ4_BIAS), s42, v1
    IQ4_UNPACK_STORE \buf
    .if MM4_A_GUARD
\lbl_skip:
    .endif
.endm

    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_aload_0
    .endif
    global_load_b64    v[$(IQ4_HDR):$(IQ4_HDR+1)], v10, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[$(IQ4_QS):$(IQ4_QS+3)], v$(IQ4_QOFF_V), s[16:17] offset:$(8*IQ4_OFF_MUL) scope:SCOPE_CU
    .if MM4_A_GUARD
skip_aload_0:
    .endif
    MM4_LOAD_B
    IQ4_DEQ_SB 0, 0, 1, skip_adeq_1
    MM4_STORE_B_AND_SYNC 0

sb_loop:
    .for _sb, 0, 7
        .set _cur_buf, (_sb & 1)
        .set _nxt_buf, (1 - _cur_buf)
        .set _nxt_sb,  (_sb + 1)
        .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_aload_$(_sb+2)
        .endif
    global_load_b128   v[$(IQ4_QS):$(IQ4_QS+3)], v$(IQ4_QOFF_V), s[16:17] offset:$((8 + _nxt_sb*16)*IQ4_OFF_MUL) scope:SCOPE_CU
        .if MM4_A_GUARD
skip_aload_$(_sb+2):
        .endif
    MM4_LOAD_B
    MM4_WMMA_STEP _cur_buf
    IQ4_DEQ_SB _nxt_sb, _nxt_buf, 0, skip_adeq_$(_sb+10)
        .if _sb < 6
    MM4_STORE_B_AND_SYNC _nxt_buf
        .else
    MM4_STORE_B_NO_ADV _nxt_buf
        .endif
    .endr

    s_sub_co_u32       s12, s12, 1
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     tail_buf1
    s_add_co_u32       s16, s16, $(IQ4_SB_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_aload_next
    .endif
    global_load_b64    v[$(IQ4_HDR):$(IQ4_HDR+1)], v10, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[$(IQ4_QS):$(IQ4_QS+3)], v$(IQ4_QOFF_V), s[16:17] offset:$(8*IQ4_OFF_MUL) scope:SCOPE_CU
    .if MM4_A_GUARD
skip_aload_next:
    .endif
    MM4_LOAD_B
    MM4_WMMA_STEP 1
    IQ4_DEQ_SB 0, 0, 1, skip_adeq_next
    MM4_STORE_B_AND_SYNC 0
    s_branch           sb_loop

tail_buf1:
    MM4_WMMA_STEP 1
    MM4_EPILOGUE
