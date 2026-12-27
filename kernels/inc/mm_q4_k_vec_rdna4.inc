; RDNA4 (gfx1201) 8-Row/Wave v_dot4_i32_i8 (1-Superblock/Iter) MUL_MAT / MUL_MAT_ID Q4_K x F32 -> F32
; Requires IS_ID (0 = MUL_MAT, 1 = MUL_MAT_ID) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.macro Q4K_VEC_QUANT_X x0, x1, x2, x3, dx, qx
    v_and_b32          v30, 0x7fffffff, \x0
    v_and_b32          v31, 0x7fffffff, \x1
    v_max_num_f32      v30, v30, v31
    v_and_b32          v31, 0x7fffffff, \x2
    v_max_num_f32      v30, v30, v31
    v_and_b32          v31, 0x7fffffff, \x3
    v_max_num_f32      v30, v30, v31
    ds_swizzle_b32     v31, v30 offset:0x041f
    s_wait_dscnt       0
    v_max_num_f32      v30, v30, v31
    ds_swizzle_b32     v31, v30 offset:0x081f
    s_wait_dscnt       0
    v_max_num_f32      v30, v30, v31
    ds_swizzle_b32     v31, v30 offset:0x101f
    s_wait_dscnt       0
    v_max_num_f32      v30, v30, v31
    v_mul_f32          \dx, s43, v30
    v_rcp_f32          v31, v30
    v_mul_f32          v31, s44, v31
    v_mov_b32          v32, 0
    v_cmp_eq_f32       vcc_lo, 0, v30
    v_cndmask_b32      v31, v31, v32, vcc_lo
    v_mul_f32          \x0, \x0, v31
    v_rndne_f32        \x0, \x0
    v_cvt_i32_f32      \x0, \x0
    v_mul_f32          \x1, \x1, v31
    v_rndne_f32        \x1, \x1
    v_cvt_i32_f32      \x1, \x1
    v_mul_f32          \x2, \x2, v31
    v_rndne_f32        \x2, \x2
    v_cvt_i32_f32      \x2, \x2
    v_mul_f32          \x3, \x3, v31
    v_rndne_f32        \x3, \x3
    v_cvt_i32_f32      \x3, \x3
    v_perm_b32         v32, \x1, \x0, s40
    v_perm_b32         v33, \x3, \x2, s40
    v_perm_b32         \qx, v33, v32, s41
.endm

.macro Q4K_VEC_ROW sh0, sh1, sh2, sh3, qv, acc
    s_and_b32          s64, \sh1, s45
    s_and_b32          s65, \sh2, s45
    s_and_b32          s66, \sh3, s42
    s_lshr_b32         s67, \sh1, 2
    s_and_b32          s67, s67, s46
    s_or_b32           s66, s66, s67
    s_lshr_b32         s68, \sh3, 4
    s_and_b32          s68, s68, s42
    s_lshr_b32         s67, \sh2, 2
    s_and_b32          s67, s67, s46
    s_or_b32           s68, s68, s67
    v_cmp_lt_u32       vcc_lo, 1, v1
    v_mov_b32          v30, s66
    v_cndmask_b32      v30, s64, v30, vcc_lo
    v_mov_b32          v31, s68
    v_cndmask_b32      v31, s65, v31, vcc_lo
    v_lshrrev_b32      v30, v5, v30
    v_lshrrev_b32      v31, v5, v31
    v_and_b32          v32, 0xff, v30
    v_lshrrev_b32      v33, 8, v30
    v_and_b32          v33, 0xff, v33
    v_and_b32          v38, 0xff, v31
    v_lshrrev_b32      v39, 8, v31
    v_and_b32          v39, 0xff, v39
    v_cvt_f32_u32      v32, v32
    v_cvt_f32_u32      v33, v33
    v_cvt_f32_u32      v38, v38
    v_cvt_f32_u32      v39, v39
    v_mov_b32          v40, \sh0
    v_lshrrev_b32      v41, 16, v40
    v_cvt_f32_f16      v40, v40
    v_cvt_f32_f16      v41, v41
    v_and_b32          v42, s42, \qv
    v_lshrrev_b32      v43, 4, \qv
    v_and_b32          v43, s42, v43
    v_mov_b32          v44, 0
    v_dot4_i32_i8      v44, v42, v24, v44
    v_mov_b32          v45, 0
    v_dot4_i32_i8      v45, v43, v25, v45
    v_cvt_f32_i32      v44, v44
    v_cvt_f32_i32      v45, v45
    v_mul_f32          v32, v32, v26
    v_mul_f32          v33, v33, v27
    v_mul_f32          v44, v32, v44
    v_fma_f32          v44, v33, v45, v44
    v_fma_f32          \acc, v40, v44, \acc
    v_mul_f32          v38, v38, v28
    v_fma_f32          v38, v39, v29, v38
    v_mul_f32          v38, v41, v38
    v_sub_f32          \acc, \acc, v38
.endm

.arch gfx1201
.wg_dims 3

    MM_VEC_PROLOGUE    3, 0, IS_ID
    MM_VEC_CLAMP_ROW_PTRS 8

    v_lshrrev_b32      v1, 3, v0           ; g (0..3)
    v_and_b32          v2, 7, v0           ; sub (0..7)
    v_lshlrev_b32      v3, 2, v0
    v_add_nc_u32       v3, 16, v3          ; qs_off = 16 + lane * 4
    v_lshlrev_b32      v4, 8, v1           ; g * 256 (64 floats)
    v_lshlrev_b32      v5, 4, v2           ; sub * 16 (4 floats)
    v_add_nc_u32       v4, v4, v5          ; x_lo_off
    v_and_b32          v5, 1, v1           ; g & 1
    v_lshlrev_b32      v5, 4, v5           ; (g & 1) * 16

    s_mov_b32          s40, 0x00000400
    s_mov_b32          s41, 0x05040100
    s_mov_b32          s42, 0x0f0f0f0f
    s_mov_b32          s43, 0x3c010204     ; 1/127.0f
    s_mov_b32          s44, 0x42fe0000     ; 127.0f
    s_mov_b32          s45, 0x3f3f3f3f
    s_mov_b32          s46, 0x30303030
    s_lshr_b32         s22, s22, 8         ; n_blocks = K / 256

.for r, 8, 16
    v_mov_b32          v$(r), 0
.endfor

k_loop:
    global_load_b128   v[16:19], v4, s[18:19] offset:0   scope:SCOPE_CU
    global_load_b128   v[20:23], v4, s[18:19] offset:128 scope:SCOPE_CU
    s_wait_loadcnt     0

    v_add_f32          v28, v16, v17
    v_add_f32          v30, v18, v19
    v_add_f32          v28, v28, v30
    v_add_f32          v29, v20, v21
    v_add_f32          v30, v22, v23
    v_add_f32          v29, v29, v30

    Q4K_VEC_QUANT_X    v16, v17, v18, v19, v26, v24
    Q4K_VEC_QUANT_X    v20, v21, v22, v23, v27, v25

    s_load_b128        s[48:51], s[16:17], 0x0 scope:SCOPE_CU
    global_load_b32    v34, v3, s[16:17] scope:SCOPE_CU
    s_load_b128        s[52:55], s[6:7], 0x0 scope:SCOPE_CU
    global_load_b32    v35, v3, s[6:7] scope:SCOPE_CU
    s_load_b128        s[56:59], s[8:9], 0x0 scope:SCOPE_CU
    global_load_b32    v36, v3, s[8:9] scope:SCOPE_CU
    s_load_b128        s[60:63], s[10:11], 0x0 scope:SCOPE_CU
    global_load_b32    v37, v3, s[10:11] scope:SCOPE_CU
    s_wait_kmcnt       0
    s_wait_loadcnt     0

.for i, 0, 4
    Q4K_VEC_ROW        s$(48+i*4), s$(49+i*4), s$(50+i*4), s$(51+i*4), v$(34+i), v$(8+i)
.endfor

    s_load_b128        s[48:51], s[32:33], 0x0 scope:SCOPE_CU
    global_load_b32    v34, v3, s[32:33] scope:SCOPE_CU
    s_load_b128        s[52:55], s[34:35], 0x0 scope:SCOPE_CU
    global_load_b32    v35, v3, s[34:35] scope:SCOPE_CU
    s_load_b128        s[56:59], s[36:37], 0x0 scope:SCOPE_CU
    global_load_b32    v36, v3, s[36:37] scope:SCOPE_CU
    s_load_b128        s[60:63], s[38:39], 0x0 scope:SCOPE_CU
    global_load_b32    v37, v3, s[38:39] scope:SCOPE_CU
    s_wait_kmcnt       0
    s_wait_loadcnt     0

.for i, 0, 4
    Q4K_VEC_ROW        s$(48+i*4), s$(49+i*4), s$(50+i*4), s$(51+i*4), v$(34+i), v$(12+i)
.endfor

    MM_VEC_STEP_ROW_PTRS 8, 144, 1024
    s_sub_co_u32       s22, s22, 1
    s_cmp_lg_u32       s22, 0
    s_cbranch_scc1     k_loop

.for r, 8, 16
    MM_VEC_REDUCE_SWIZZLE v$(r), v3
.endfor

    MM_VEC_EPILOGUE_SCALAR 8, v0, s14, s4, s5, s15, v3, 1, IS_ID, v8, v9, v10, v11, v12, v13, v14, v15
.if IS_ID
    MM_VEC_ZERO_OUT    8, v8, v9, v10, v11, v12, v13, v14, v15
.endif
