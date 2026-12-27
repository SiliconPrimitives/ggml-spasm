; Template for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT Q4_0 & Q4_1 x F32 -> F32
; Caller defines:
;   .set MM4_TILE,    0 (128x128 lg) | 1 (128x64) | 2 (64x128)
;   .set MM4_IS_Q4_1, 0 (Q4_0)       | 1 (Q4_1)

.ifndef MM4_IS_Q4_1
    .error "mm_q4_0_1_wmma_rdna4.inc: caller must define MM4_IS_Q4_1 (0 or 1)"
.endif
.set MM4_T16, 0
.include "mm_rdna4_wmma_common.inc"

.set Q4_BLK_BYTES, (MM4_IS_Q4_1 ? 20 : 18)
.set Q4_QS_OFF,    (MM4_IS_Q4_1 ? 4  : 2)
.set Q4_BIAS,      (99  + MM4_R)
.set Q4_NIB_SH,    (124 + MM4_R)

    MM4_HEADER
    MM4_PROLOGUE_PTRS

    v_mul_lo_u32       v10, v3, s23        ; a_d_off
    v_add_nc_u32       v11, Q4_QS_OFF, v10 ; a_qs_off
    v_lshlrev_b32      v$(Q4_NIB_SH), 2, v2

    MM4_PROLOGUE_B_SWIZ
    s_mov_b32          s41, 0x0f0f0f0f
    .if !MM4_IS_Q4_1
    s_mov_b32          s42, 0xc1000000
    .endif
    MM4_ZERO_ACC

.macro Q4_LOAD_A
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_aload_\@
    .endif
    .if MM4_IS_Q4_1
    global_load_b32    v1, v10, s[16:17] scope:SCOPE_CU
    .else
    global_load_u16    v1, v10, s[16:17] scope:SCOPE_CU
    .endif
    global_load_b128   v[2:5], v11, s[16:17] scope:SCOPE_CU
    .if MM4_A_GUARD
skip_aload_\@:
    .endif
.endm

.macro Q4_UNPACK_A buf
    .set _off, (\buf * MM4_BUF_STRIDE)
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_adeq_\@
    .endif
    s_wait_loadcnt     MM4_B_LOADS
    .if MM4_IS_Q4_1
    v_lshrrev_b32      v$(Q4_BIAS), 16, v1
    v_cvt_f32_f16      v$(Q4_BIAS), v$(Q4_BIAS)
    v_cvt_f32_f16      v1, v1
    .else
    v_cvt_f32_f16      v1, v1
    v_mul_f32          v$(Q4_BIAS), s42, v1
    .endif
    .for _h, 0, 2
        .set _r0, (2 + _h * 2)
        .set _r1, (3 + _h * 2)
    v_lshrrev_b32      v$(_r0), v$(Q4_NIB_SH), v$(_r0)
    v_and_b32          v$(_r0), s41, v$(_r0)
    v_lshrrev_b32      v$(_r1), v$(Q4_NIB_SH), v$(_r1)
    v_and_b32          v$(_r1), s41, v$(_r1)
    v_cvt_f32_ubyte0   v6, v$(_r0)
    v_cvt_f32_ubyte1   v7, v$(_r0)
    v_fma_f32          v6, v6, v1, v$(Q4_BIAS)
    v_fma_f32          v7, v7, v1, v$(Q4_BIAS)
    v_cvt_pk_rtz_f16_f32 v6, v6, v7
    v_cvt_f32_ubyte2   v7, v$(_r0)
    v_cvt_f32_ubyte3   v8, v$(_r0)
    v_fma_f32          v7, v7, v1, v$(Q4_BIAS)
    v_fma_f32          v8, v8, v1, v$(Q4_BIAS)
    v_cvt_pk_rtz_f16_f32 v7, v7, v8
    v_cvt_f32_ubyte0   v8, v$(_r1)
    v_cvt_f32_ubyte1   v9, v$(_r1)
    v_fma_f32          v8, v8, v1, v$(Q4_BIAS)
    v_fma_f32          v9, v9, v1, v$(Q4_BIAS)
    v_cvt_pk_rtz_f16_f32 v8, v8, v9
    v_cvt_f32_ubyte2   v9, v$(_r1)
    v_cvt_f32_ubyte3   v2, v$(_r1)
    v_fma_f32          v9, v9, v1, v$(Q4_BIAS)
    v_fma_f32          v2, v2, v1, v$(Q4_BIAS)
    v_cvt_pk_rtz_f16_f32 v9, v9, v2
    ds_store_b128      v$(13 + _h), v[6:9] offset:_off
    .endr
    .if MM4_A_GUARD
skip_adeq_\@:
    .endif
.endm

    Q4_LOAD_A
    MM4_LOAD_B
    Q4_UNPACK_A 0
    MM4_STORE_B_NO_ADV 0

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, Q4_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    .for _st, 0, 2
    Q4_LOAD_A
    MM4_LOAD_B
    MM4_WMMA_STEP _st
    Q4_UNPACK_A $(1 - _st)
    MM4_STORE_B_NO_ADV $(1 - _st)

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf$(1 - _st)

    s_add_co_u32       s16, s16, Q4_BLK_BYTES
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
