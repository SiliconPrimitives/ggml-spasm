; Template for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT Q8_0[_T16] x F32 -> F32
; Caller defines:
;   .set MM4_TILE, 0 (128x128 lg) | 1 (128x64) | 2 (64x128)
;   .set MM4_T16,  0 (plain)      | 1 (T16 repacked)

.include "inc/mm_rdna4_wmma_common.inc"

.set Q80_BLK_BYTES, (MM4_T16 ? 544 : 34)

    MM4_HEADER
    MM4_PROLOGUE_PTRS 1, 0xe480e480

    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_blk * 544
    v_lshrrev_b32      v4, 4, v3           ; tile_local
    v_and_b32          v5, 15, v3          ; r (0..15)
    v_mul_lo_u32       v10, v4, s8         ; tile_off
    v_lshlrev_b32      v6, 4, v5           ; r * 16
    v_lshlrev_b32      v4, 8, v2           ; half * 256
    v_add_nc_u32       v6, v6, v4
    v_add_nc_u32       v6, 32, v6
    v_add_nc_u32       v11, v10, v6        ; a_qs_off
    v_lshlrev_b32      v5, 1, v5           ; r * 2
    v_add_nc_u32       v10, v10, v5        ; a_d_off
    .else
    v_mul_lo_u32       v10, v3, s23        ; a_d_off
    v_lshlrev_b32      v4, 4, v2
    v_add_nc_u32       v4, 2, v4
    v_add_nc_u32       v11, v10, v4        ; a_qs_off
    .endif

    MM4_PROLOGUE_B_SWIZ
    s_mov_b32          s41, 0x80808080
    s_mov_b32          s42, 0xc3000000
    MM4_ZERO_ACC

.macro Q80_LOAD_A lbl_skip
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     \lbl_skip
    .endif
    global_load_u16    v1, v10, s[16:17] scope:SCOPE_CU
    global_load_b128   v[2:5], v11, s[16:17] scope:SCOPE_CU
    .if MM4_A_GUARD
\lbl_skip:
    .endif
.endm

.macro Q80_UNPACK_A buf, lbl_skip
    .set _off, (\buf * MM4_BUF_STRIDE)
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     \lbl_skip
    .endif
    s_wait_loadcnt     $(MM4_B_LOADS)
    v_pack_b32_f16     v1, v1, v1
    .for _h, 0, 2
        .set _q0, (2 + _h * 2)
    v_xor_b32          v$(_q0),   s41, v$(_q0)
    v_xor_b32          v$(_q0+1), s41, v$(_q0+1)
    v_perm_b32         v6, s50, v$(_q0),   s51
    v_perm_b32         v7, s50, v$(_q0),   s52
    v_pk_add_f16       v6, v6, s53
    v_pk_add_f16       v7, v7, s53
    v_pk_mul_f16       v6, v6, v1
    v_pk_mul_f16       v7, v7, v1
    v_perm_b32         v8, s50, v$(_q0+1), s51
    v_perm_b32         v9, s50, v$(_q0+1), s52
    v_pk_add_f16       v8, v8, s53
    v_pk_add_f16       v9, v9, s53
    v_pk_mul_f16       v8, v8, v1
    v_pk_mul_f16       v9, v9, v1
    ds_store_b128      v$(13+_h), v[6:9] offset:$(_off)
    .endr
    .if MM4_A_GUARD
\lbl_skip:
    .endif
.endm

    Q80_LOAD_A skip_aload_0
    MM4_LOAD_B
    Q80_UNPACK_A 0, skip_adeq_1
    MM4_STORE_B_NO_ADV 0

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, $(Q80_BLK_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    Q80_LOAD_A skip_aload_2
    MM4_LOAD_B
    MM4_WMMA_STEP 0
    Q80_UNPACK_A 1, skip_adeq_3
    MM4_STORE_B_NO_ADV 1

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf1

    s_add_co_u32       s16, s16, $(Q80_BLK_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

    Q80_LOAD_A skip_aload_4
    MM4_LOAD_B
    MM4_WMMA_STEP 1
    Q80_UNPACK_A 0, skip_adeq_5
    MM4_STORE_B_NO_ADV 0

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, $(Q80_BLK_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_branch           pipe_loop

tail_buf0:
    MM4_WMMA_STEP 0
    s_branch           epilogue

tail_buf1:
    MM4_WMMA_STEP 1
    MM4_EPILOGUE
