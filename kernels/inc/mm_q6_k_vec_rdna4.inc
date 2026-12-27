; RDNA4 (gfx1201) 4-Row/Wave Exact FP32 (1-Superblock/Iter) MUL_MAT / MUL_MAT_ID Q6_K x F32 -> F32
; Requires IS_ID (0 = MUL_MAT, 1 = MUL_MAT_ID) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.macro Q6K_VEC_ROW_HALF ptr, d_v, acc, ql0_off, ql1_off, qh_off, sc0_off, sc1_off, sc2_off, sc3_off
    global_load_u8     v20, v0, \ptr offset:\ql0_off scope:SCOPE_CU
    global_load_u8     v21, v0, \ptr offset:\ql1_off scope:SCOPE_CU
    global_load_u8     v22, v0, \ptr offset:\qh_off  scope:SCOPE_CU
    global_load_i8     v23, v1, \ptr offset:\sc0_off scope:SCOPE_CU
    global_load_i8     v24, v1, \ptr offset:\sc1_off scope:SCOPE_CU
    global_load_i8     v25, v1, \ptr offset:\sc2_off scope:SCOPE_CU
    global_load_i8     v26, v1, \ptr offset:\sc3_off scope:SCOPE_CU
    s_wait_loadcnt     0
    v_and_b32          v27, 15, v20
    v_and_b32          v28, 3, v22
    v_lshlrev_b32      v28, 4, v28
    v_or_b32           v27, v27, v28
    v_cvt_f32_u32      v27, v27
    v_add_f32          v27, v27, v7
    v_cvt_f32_i32      v23, v23
    v_mul_f32          v27, v27, v23
    v_mul_f32          v29, v27, v16
    v_and_b32          v27, 15, v21
    v_lshrrev_b32      v28, 2, v22
    v_and_b32          v28, 3, v28
    v_lshlrev_b32      v28, 4, v28
    v_or_b32           v27, v27, v28
    v_cvt_f32_u32      v27, v27
    v_add_f32          v27, v27, v7
    v_cvt_f32_i32      v24, v24
    v_mul_f32          v27, v27, v24
    v_fma_f32          v29, v27, v17, v29
    v_lshrrev_b32      v27, 4, v20
    v_lshrrev_b32      v28, 4, v22
    v_and_b32          v28, 3, v28
    v_lshlrev_b32      v28, 4, v28
    v_or_b32           v27, v27, v28
    v_cvt_f32_u32      v27, v27
    v_add_f32          v27, v27, v7
    v_cvt_f32_i32      v25, v25
    v_mul_f32          v27, v27, v25
    v_fma_f32          v29, v27, v18, v29
    v_lshrrev_b32      v27, 4, v21
    v_lshrrev_b32      v28, 6, v22
    v_lshlrev_b32      v28, 4, v28
    v_or_b32           v27, v27, v28
    v_cvt_f32_u32      v27, v27
    v_add_f32          v27, v27, v7
    v_cvt_f32_i32      v26, v26
    v_mul_f32          v27, v27, v26
    v_fma_f32          v29, v27, v19, v29
    v_fma_f32          \acc, \d_v, v29, \acc
.endm

.arch gfx1201
.wg_dims 3

    MM_VEC_PROLOGUE    2, 0, IS_ID
    MM_VEC_CLAMP_ROW_PTRS 4

    v_lshrrev_b32      v1, 4, v0           ; is = lane >> 4 (0 or 1)
    v_lshlrev_b32      v2, 2, v0           ; lane * 4 (x byte offset)
    v_mov_b32          v6, 0               ; zero offset for d
    v_mov_b32          v7, 0xc2000000      ; -32.0f
    s_lshr_b32         s22, s22, 8         ; n_blocks = K / 256

.for r, 8, 12
    v_mov_b32          v$(r), 0
.endfor

k_loop:
    global_load_u16    v12, v6, s[16:17] offset:208 scope:SCOPE_CU
    global_load_u16    v13, v6, s[6:7]   offset:208 scope:SCOPE_CU
    global_load_u16    v14, v6, s[8:9]   offset:208 scope:SCOPE_CU
    global_load_u16    v15, v6, s[10:11] offset:208 scope:SCOPE_CU
    ; --- Half 0 (elements 0..127) ---
.for i, 0, 4
    global_load_b32    v$(16+i), v2, s[18:19] offset:$(i*128) scope:SCOPE_CU
.endfor
    s_wait_loadcnt     0
.for i, 12, 16
    v_cvt_f32_f16      v$(i), v$(i)
.endfor
    Q6K_VEC_ROW_HALF   s[16:17], v12, v8,  0, 32, 128, 192, 194, 196, 198
    Q6K_VEC_ROW_HALF   s[6:7],   v13, v9,  0, 32, 128, 192, 194, 196, 198
    Q6K_VEC_ROW_HALF   s[8:9],   v14, v10, 0, 32, 128, 192, 194, 196, 198
    Q6K_VEC_ROW_HALF   s[10:11], v15, v11, 0, 32, 128, 192, 194, 196, 198
    ; --- Half 1 (elements 128..255) ---
.for i, 0, 4
    global_load_b32    v$(16+i), v2, s[18:19] offset:$(512+i*128) scope:SCOPE_CU
.endfor
    s_wait_loadcnt     0
    Q6K_VEC_ROW_HALF   s[16:17], v12, v8,  64, 96, 160, 200, 202, 204, 206
    Q6K_VEC_ROW_HALF   s[6:7],   v13, v9,  64, 96, 160, 200, 202, 204, 206
    Q6K_VEC_ROW_HALF   s[8:9],   v14, v10, 64, 96, 160, 200, 202, 204, 206
    Q6K_VEC_ROW_HALF   s[10:11], v15, v11, 64, 96, 160, 200, 202, 204, 206

    MM_VEC_STEP_ROW_PTRS 4, 210, 1024
    s_sub_co_u32       s22, s22, 1
    s_cmp_lg_u32       s22, 0
    s_cbranch_scc1     k_loop

.for r, 8, 12
    MM_VEC_REDUCE_SWIZZLE v$(r), v3
.endfor

    MM_VEC_EPILOGUE_SCALAR 4, v0, s14, s4, s5, s15, v3, 1, IS_ID, v8, v9, v10, v11
.if IS_ID
    MM_VEC_ZERO_OUT    4, v8, v9, v10, v11
.endif
