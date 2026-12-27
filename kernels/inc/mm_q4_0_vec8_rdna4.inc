; RDNA4 (gfx1201) 8-Row/Wave 2-Lane/Block b64 v_dot4 (16-Block/Iter) MUL_MAT / MUL_MAT_ID Q4_0 x F32 -> F32
; Requires IS_ID (0 = MUL_MAT, 1 = MUL_MAT_ID) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.macro Q4_0_VEC8_ROW wcnt, d_v, q0, q1, acc
    s_wait_loadcnt     \wcnt
    v_cvt_f32_f16      \d_v, \d_v
    v_and_b32          v4, s42, \q0
    v_and_b32          v5, s42, \q1
    v_dot4_i32_i8      v6, v4, v16, 0
    v_lshrrev_b32      v4, 4, \q0
    v_dot4_i32_i8      v6, v5, v17, v6
    v_and_b32          v4, s42, v4
    v_lshrrev_b32      v5, 4, \q1
    v_dot4_i32_i8      v6, v4, v18, v6
    v_and_b32          v5, s42, v5
    v_mul_f32          \d_v, \d_v, v7
    v_dot4_i32_i8      v6, v5, v19, v6
    v_sub_nc_u32       v6, v6, v20
    v_cvt_f32_i32      v6, v6
    v_fma_f32          \acc, \d_v, v6, \acc
.endm

.arch gfx1201
.wg_dims 3

    MM_VEC_PROLOGUE    3, 0, IS_ID
    MM_VEC_CLAMP_ROW_PTRS 8

    v_lshrrev_b32      v1, 1, v0           ; blk (0..15)
    v_and_b32          v2, 1, v0           ; sub (0..1)
    v_mul_lo_u32       v1, v1, 18          ; d_off = blk * 18
    v_lshlrev_b32      v3, 3, v2           ; sub * 8
    v_add_nc_u32       v3, 2, v3
    v_add_nc_u32       v2, v1, v3          ; qs_off
    v_lshrrev_b32      v3, 1, v0
    v_lshlrev_b32      v3, 7, v3           ; blk * 128
    v_and_b32          v4, 1, v0
    v_lshlrev_b32      v4, 5, v4           ; sub * 32
    v_add_nc_u32       v3, v3, v4          ; x_lo_off

    s_mov_b32          s40, 0x00000400
    s_mov_b32          s41, 0x05040100
    s_mov_b32          s42, 0x0f0f0f0f
    s_mov_b32          s43, 0x3c010204
    s_mov_b32          s44, 0x42fe0000
    s_mov_b32          s45, 0x01010101
    s_lshr_b32         s22, s22, 9         ; n_iters = K / 512

.for r, 8, 16
    v_mov_b32          v$(r), 0
.endfor

k_loop:
    global_load_b128   v[16:19], v3, s[18:19] offset:0  th:TH_LOAD_HT scope:SCOPE_CU
    global_load_b128   v[20:23], v3, s[18:19] offset:16 th:TH_LOAD_HT scope:SCOPE_CU
    global_load_b128   v[24:27], v3, s[18:19] offset:64 th:TH_LOAD_HT scope:SCOPE_CU
    global_load_b128   v[28:31], v3, s[18:19] offset:80 th:TH_LOAD_HT scope:SCOPE_CU

    global_load_u16    v32,      v1, s[16:17] scope:SCOPE_CU
    global_load_b64    v[36:37], v2, s[16:17] scope:SCOPE_CU
    global_load_u16    v33,      v1, s[6:7]   scope:SCOPE_CU
    global_load_b64    v[38:39], v2, s[6:7]   scope:SCOPE_CU
    global_load_u16    v34,      v1, s[8:9]   scope:SCOPE_CU
    global_load_b64    v[40:41], v2, s[8:9]   scope:SCOPE_CU
    global_load_u16    v35,      v1, s[10:11] scope:SCOPE_CU
    global_load_b64    v[42:43], v2, s[10:11] scope:SCOPE_CU

    s_wait_loadcnt     8

    v_max3_num_f32     v4, |v16|, |v17|, |v18|
    v_max3_num_f32     v5, |v19|, |v20|, |v21|
    v_max3_num_f32     v6, |v22|, |v23|, |v24|
    v_max3_num_f32     v7, |v25|, |v26|, |v27|
    v_max3_num_f32     v4, v4, |v28|, |v29|
    v_max3_num_f32     v5, v5, |v30|, |v31|
    v_max3_num_f32     v4, v4, v5, v6
    v_max_num_f32      v4, v4, v7
    v_max_num_f32_dpp  v4, v4, v4 quad_perm:[1,0,3,2]

    v_mul_f32          v7, s43, v4
    v_rcp_f32          v5, v4
    v_mul_f32          v5, s44, v5
    v_cmp_lt_f32       vcc_lo, 0, v4
    v_cndmask_b32      v5, 0, v5
    v_mov_b32          v4, v5

.for i, 0, 4
    MM_VEC_QUANT4_PACK v$(16+i*4), v$(17+i*4), v$(18+i*4), v$(19+i*4), v4, v5, v6, v$(17+i*4), v$(16+i), s40, s41
.endfor

    global_load_u16    v44,      v1, s[32:33] scope:SCOPE_CU
    global_load_b64    v[48:49], v2, s[32:33] scope:SCOPE_CU
    global_load_u16    v45,      v1, s[34:35] scope:SCOPE_CU
    global_load_b64    v[50:51], v2, s[34:35] scope:SCOPE_CU
    global_load_u16    v46,      v1, s[36:37] scope:SCOPE_CU
    global_load_b64    v[52:53], v2, s[36:37] scope:SCOPE_CU
    global_load_u16    v47,      v1, s[38:39] scope:SCOPE_CU
    global_load_b64    v[54:55], v2, s[38:39] scope:SCOPE_CU

    v_dot4_i32_i8      v20, s45, v16, 0
    v_dot4_i32_i8      v20, s45, v17, v20
    v_dot4_i32_i8      v20, s45, v18, v20
    v_dot4_i32_i8      v20, s45, v19, v20
    v_lshlrev_b32      v20, 3, v20

.for i, 0, 4
    Q4_0_VEC8_ROW      $(14-i*2), v$(32+i), v$(36+i*2), v$(37+i*2), v$(8+i)
.endfor
.for i, 0, 4
    Q4_0_VEC8_ROW      $(6-i*2), v$(44+i), v$(48+i*2), v$(49+i*2), v$(12+i)
.endfor

    MM_VEC_STEP_ROW_PTRS 8, 288, 2048
    s_sub_co_u32       s22, s22, 1
    s_cmp_lg_u32       s22, 0
    s_cbranch_scc1     k_loop

    MM_VEC_REDUCE_DPP8 v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, s40, s41
    MM_VEC_EPILOGUE_B128_8 s14, v3, IS_ID, v[8:11], v[12:15], v8, v9, v10, v11, v12, v13, v14
.if IS_ID
    MM_VEC_ZERO_OUT    8, v8, v9, v10, v11, v12, v13, v14, v15
.endif
