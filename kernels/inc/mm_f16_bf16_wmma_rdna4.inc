; Template for RDNA 4 (gfx1201) Large 128x128x32 Double-Buffered XOR-Swizzled WMMA
; MUL_MAT F16 / BF16 x F32 -> F32
; Caller defines:
;   .set MM4_IS_BF16, 0 (F16) | 1 (BF16)

.ifndef MM4_IS_BF16
    .error "mm_f16_bf16_wmma_rdna4.inc: caller must define MM4_IS_BF16 (0 or 1)"
.endif
.set MM4_TILE, 0
.set MM4_T16, 0
.include "mm_rdna4_wmma_common.inc"

    MM4_HEADER
    MM4_PROLOGUE_PTRS is_bf16=MM4_IS_BF16

    v_mul_lo_u32       v10, v3, s23
    v_lshlrev_b32      v4, 5, v2
    v_add_nc_u32       v10, v10, v4        ; a_off (half * 32B)

    MM4_PROLOGUE_B_SWIZ_ZERO

.macro F16_LOAD_A
    global_load_b128   v[2:5], v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[6:9], v10, s[16:17] offset:16 scope:SCOPE_CU
.endm

.macro F16_STORE_A buf
    s_wait_loadcnt     4
    ds_store_b128      v13, v[2:5] offset:$(\buf * MM4_BUF_STRIDE)
    ds_store_b128      v14, v[6:9] offset:$(\buf * MM4_BUF_STRIDE)
.endm

    F16_LOAD_A
    MM4_LOAD_B
    F16_STORE_A 0
    MM4_STORE_B_NO_ADV 0, is_bf16=MM4_IS_BF16

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, 64
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    .for _st, 0, 2
    F16_LOAD_A
    MM4_LOAD_B
    MM4_WMMA_STEP _st, is_bf16=MM4_IS_BF16
    F16_STORE_A $(1 - _st)
    MM4_STORE_B_NO_ADV $(1 - _st), is_bf16=MM4_IS_BF16

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf$(1 - _st)

    s_add_co_u32       s16, s16, 64
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    .endr
    s_branch           pipe_loop

tail_buf0:
    MM4_WMMA_STEP 0, is_bf16=MM4_IS_BF16
    s_branch           epilogue

tail_buf1:
    MM4_WMMA_STEP 1, is_bf16=MM4_IS_BF16
    MM4_EPILOGUE
