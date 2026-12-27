; RDNA4 (gfx1201) 8-Row/Wave v_dot4_i32_i8 (16-Block/Iter) MUL_MAT / MUL_MAT_ID Q8_0 x F32 -> F32
; Requires IS_ID (0 = MUL_MAT, 1 = MUL_MAT_ID) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.macro Q8_0_VEC4_ROW wcnt, q0, q1, q2, q3, d_v, acc
    s_wait_loadcnt     \wcnt
    v_dot4_i32_i8      v11, \q0, v16, 0
    v_dot4_i32_i8      v11, \q1, v17, v11
    v_dot4_i32_i8      v11, \q2, v18, v11
    v_dot4_i32_i8      v11, \q3, v19, v11
    v_cvt_f32_i32      v11, v11
    v_cvt_f32_f16      \d_v, \d_v
    v_mul_f32          \d_v, \d_v, v13
    v_fma_f32          \acc, v11, \d_v, \acc
.endm

.arch gfx1201
.wg_dims 3

    MM_VEC_PROLOGUE    3, 0, IS_ID
    MM_VEC_CLAMP_ROW_PTRS 8

    v_lshrrev_b32      v1, 1, v0
    v_mul_lo_u32       v1, v1, 34          ; d_lane_off
    v_and_b32          v2, 1, v0
    v_lshlrev_b32      v2, 4, v2
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2          ; qs_lane_off
    v_lshlrev_b32      v3, 6, v0           ; x_lane_off = lane * 64

.for r, 4, 8
    v_mov_b32          v$(r), 0
.endfor
.for r, 52, 56
    v_mov_b32          v$(r), 0
.endfor

    s_mov_b32          s12, 0              ; a_grp_off (step 544)
    s_mov_b32          s13, 0              ; b_grp_off (step 2048)
    s_mov_b32          s14, 0              ; g (0..n_groups-1)
    s_mov_b32          s40, 0x42fe0000     ; 127.0f
    s_mov_b32          s41, 0x3c010204     ; 1.0f / 127.0f
    s_mov_b32          s42, 0x00000400     ; perm lo2
    s_mov_b32          s43, 0x05040100     ; perm pack4

k_loop:
    v_add_nc_u32       v8, s12, v1
    v_add_nc_u32       v9, s12, v2
    v_add_nc_u32       v10, s13, v3

.for i, 0, 4
    global_load_b128   v[$(16+i*4):$(19+i*4)], v10, s[18:19] offset:$(i*16) th:TH_LOAD_HT scope:SCOPE_CU
.endfor

    global_load_u16    v32,      v8, s[16:17] scope:SCOPE_CU
    global_load_b128   v[36:39], v9, s[16:17] scope:SCOPE_CU
    global_load_u16    v33,      v8, s[6:7]   scope:SCOPE_CU
    global_load_b128   v[40:43], v9, s[6:7]   scope:SCOPE_CU
    global_load_u16    v34,      v8, s[8:9]   scope:SCOPE_CU
    global_load_b128   v[44:47], v9, s[8:9]   scope:SCOPE_CU
    global_load_u16    v35,      v8, s[10:11] scope:SCOPE_CU
    global_load_b128   v[48:51], v9, s[10:11] scope:SCOPE_CU

    s_wait_loadcnt     8

    v_max3_num_f32     v11, |v16|, |v17|, |v18|
    v_max3_num_f32     v12, |v19|, |v20|, |v21|
    v_max3_num_f32     v14, |v22|, |v23|, |v24|
    v_max3_num_f32     v15, |v25|, |v26|, |v27|
    v_max3_num_f32     v11, v11, |v28|, |v29|
    v_max3_num_f32     v12, v12, |v30|, |v31|
    v_max3_num_f32     v11, v11, v12, v14
    v_max_num_f32      v11, v11, v15
    v_max_num_f32_dpp  v11, v11, v11 quad_perm:[1,0,3,2]

    v_mul_f32          v13, s41, v11
    v_rcp_f32          v14, v11
    v_mul_f32          v14, s40, v14
    v_cmp_lt_f32       vcc_lo, 0, v11
    v_cndmask_b32      v14, 0, v14
    v_mov_b32          v15, v14

.for i, 0, 4
    MM_VEC_QUANT4_PACK v$(16+i*4), v$(17+i*4), v$(18+i*4), v$(19+i*4), v14, v15, v11, v12, v$(16+i), s42, s43, 40
.endfor

    global_load_u16    v56,      v8, s[32:33] scope:SCOPE_CU
    global_load_b128   v[60:63], v9, s[32:33] scope:SCOPE_CU
    global_load_u16    v57,      v8, s[34:35] scope:SCOPE_CU
    global_load_b128   v[64:67], v9, s[34:35] scope:SCOPE_CU
    global_load_u16    v58,      v8, s[36:37] scope:SCOPE_CU
    global_load_b128   v[68:71], v9, s[36:37] scope:SCOPE_CU
    global_load_u16    v59,      v8, s[38:39] scope:SCOPE_CU
    global_load_b128   v[72:75], v9, s[38:39] scope:SCOPE_CU

.for i, 0, 4
    Q8_0_VEC4_ROW      $(14-i*2), v$(36+i*4), v$(37+i*4), v$(38+i*4), v$(39+i*4), v$(32+i), v$(4+i)
.endfor
.for i, 0, 4
    Q8_0_VEC4_ROW      $(6-i*2), v$(60+i*4), v$(61+i*4), v$(62+i*4), v$(63+i*4), v$(56+i), v$(52+i)
.endfor

    s_add_co_u32       s12, s12, 544
    s_add_co_u32       s13, s13, 2048
    s_add_co_u32       s14, s14, 1
    s_cmp_lt_u32       s14, s22
    s_cbranch_scc1     k_loop

    MM_VEC_REDUCE_DPP8 v4, v5, v6, v7, v52, v53, v54, v55, v12, v13, v14, v15, v20, v21, v22, v23, s40, s41
    MM_VEC_EPILOGUE_B128_8 s15, v10, IS_ID, v[4:7], v[52:55], v4, v5, v6, v7, v52, v53, v54
.if IS_ID
    MM_VEC_ZERO_OUT    8, v4, v5, v6, v7, v52, v53, v54, v55
.endif
