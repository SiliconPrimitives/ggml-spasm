; Shared RDNA 3.5 (gfx1150) Wave64 v_dot4 MUL_MAT_ID Q4_K (IS_SWIGLU=0: 4-Row, IS_SWIGLU=1: 2-Pair Fused gate+up+SwiGLU)
.arch gfx1150
.wave64
.wgp_mode
.wg_dims 3

.include "mmi_w64_common.inc"

.macro Q4K_ROW_COMPUTE h0, q0, acc
    .for _i, 0, 4
    v_lshrrev_b32      v$(32 + _i), 4, v$(\q0 + _i)
    .endfor
    .for _i, 0, 4
    v_and_b32          v$(\q0 + _i), s60, v$(\q0 + _i)
    .endfor
    .for _i, 0, 4
    v_and_b32          v$(32 + _i), s60, v$(32 + _i)
    .endfor

    v_dot4_i32_i8      v28, v$(\q0 + 0), v16, 0
    v_dot4_i32_i8      v28, v$(\q0 + 1), v17, v28
    v_dot4_i32_i8      v28, v$(\q0 + 2), v18, v28
    v_dot4_i32_i8      v28, v$(\q0 + 3), v19, v28
    v_dot4_i32_i8      v29, v32, v20, 0
    v_dot4_i32_i8      v29, v33, v21, v29
    v_dot4_i32_i8      v29, v34, v22, v29
    v_dot4_i32_i8      v29, v35, v23, v29

    v_and_b32          v30, s61, v$(\h0 + 1)
    v_and_b32          v31, s60, v$(\h0 + 3)
    v_lshrrev_b32      v$(\h0 + 1), 2,   v$(\h0 + 1)
    v_and_or_b32       v31, v$(\h0 + 1), s62, v31
    v_cndmask_b32_e64  v$(\h0 + 1), v30, v31, s[54:55]
    v_lshrrev_b32      v30, 16,  v$(\h0 + 1)
    v_cndmask_b32_e64  v$(\h0 + 1), v$(\h0 + 1), v30, s[58:59]
    v_and_b32          v30, s61, v$(\h0 + 2)
    v_lshrrev_b32      v31, 4,   v$(\h0 + 3)
    v_and_b32          v31, s60, v31
    v_lshrrev_b32      v$(\h0 + 2), 2,   v$(\h0 + 2)
    v_and_or_b32       v31, v$(\h0 + 2), s62, v31
    v_cndmask_b32_e64  v$(\h0 + 2), v30, v31, s[54:55]
    v_lshrrev_b32      v30, 16,  v$(\h0 + 2)
    v_cndmask_b32_e64  v$(\h0 + 2), v$(\h0 + 2), v30, s[58:59]

    v_cvt_f32_ubyte0   v$(\q0 + 0), v$(\h0 + 1)
    v_cvt_f32_ubyte1   v$(\q0 + 1), v$(\h0 + 1)
    v_cvt_f32_ubyte0   v$(\q0 + 2), v$(\h0 + 2)
    v_cvt_f32_ubyte1   v$(\q0 + 3), v$(\h0 + 2)
    v_cvt_f32_i32      v28, v28
    v_cvt_f32_i32      v29, v29
    v_mul_f32          v30, v$(\q0 + 0), v24
    v_mul_f32          v31, v$(\q0 + 1), v26
    v_mul_f32          v28, v28, v30
    v_fma_f32          v28, v29, v31, v28
    v_mul_f32          v30, v$(\q0 + 2), v25
    v_fma_f32          v30, v$(\q0 + 3), v27, v30
    v_fma_mix_f32      \acc, v\h0,  v28, \acc op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32      \acc, v\h0, -v30, \acc op_sel:[1,0,0] op_sel_hi:[1,0,0]
.endm

.if IS_SWIGLU == 0
    MMI_LOAD_KA_AND_EXPERT_PTR 2, 1
.else
    MMI_LOAD_KA_AND_EXPERT_PTR 1, 1
.endif

    ; Lane mapping
    v_lshrrev_b32      v8,  3, v0          ; sb = lane >> 3 (0..7)
    v_bfe_u32          v9,  v0, 1, 2       ; grp = (lane >> 1) & 3 (0..3)
    v_and_b32          v10, 1, v0          ; sub = lane & 1 (0..1)

    v_mul_lo_u32       v4,  v8, 144        ; hdr_off = sb * 144
    v_lshlrev_b32      v5,  5, v9          ; grp * 32
    v_lshlrev_b32      v11, 4, v10         ; sub * 16
    v_add_nc_u32       v5,  v5, v11
    v_add_nc_u32       v5,  16, v5
    v_add_nc_u32       v5,  v4, v5         ; qs_a_off
    v_lshlrev_b32      v6,  8, v8          ; sb * 256
    v_lshlrev_b32      v12, 6, v9          ; grp * 64
    v_add_nc_u32       v6,  v6, v12
    v_add_nc_u32       v6,  v6, v11        ; qs_x_off
    v_lshlrev_b32      v7,  6, v8          ; sb * 64
    v_lshlrev_b32      v12, 4, v9          ; grp * 16
    v_add_nc_u32       v7,  v7, v12        ; ds_x_off

    MMI_Q8_1_COLS

    s_mov_b32          s54, 0xf0f0f0f0
    s_mov_b32          s55, 0xf0f0f0f0
    s_mov_b32          s56, 0xaaaaaaaa
    s_mov_b32          s57, 0xaaaaaaaa
    s_mov_b32          s58, 0xcccccccc
    s_mov_b32          s59, 0xcccccccc
    s_mov_b32          s60, 0x0f0f0f0f
    s_mov_b32          s61, 0x3f3f3f3f
    s_mov_b32          s62, 0x30303030

    MMI_WAIT_AND_SETUP_A 4

.if IS_SWIGLU == 0
    s_lshr_b32         s50, s24, 8
.else
    s_lshr_b32         s50, s64, 8
.endif
    s_lshr_b32         s33, s50, 3
    s_and_b32          s51, s50, 7
    s_mov_b32          s49, 0

    .for _r, 0, 4
    v_mov_b32          v$(_r), 0
    .endfor

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    s_clause           0x1
    global_load_b128   v[8:11],  v4, s[16:17] offset:0
    global_load_b128   v[12:15], v5, s[16:17] offset:0
    s_clause           0x2
.if IS_SWIGLU == 0
    global_load_b128   v[16:19], v6, s[18:19] offset:0
    global_load_b128   v[20:23], v6, s[18:19] offset:32
    global_load_b128   v[24:27], v7, s[20:21] offset:0
    s_clause           0x5
    global_load_b128   v[36:39], v4, s[6:7]   offset:0
    global_load_b128   v[40:43], v5, s[6:7]   offset:0
    global_load_b128   v[44:47], v4, s[44:45] offset:0
    global_load_b128   v[48:51], v5, s[44:45] offset:0
    global_load_b128   v[52:55], v4, s[46:47] offset:0
    global_load_b128   v[56:59], v5, s[46:47] offset:0
.else
    global_load_b128   v[16:19], v6, s[20:21] offset:0
    global_load_b128   v[20:23], v6, s[20:21] offset:32
    global_load_b128   v[24:27], v7, s[22:23] offset:0
    s_clause           0x5
    global_load_b128   v[36:39], v4, s[6:7]   offset:0
    global_load_b128   v[40:43], v5, s[6:7]   offset:0
    global_load_b128   v[44:47], v4, s[18:19] offset:0
    global_load_b128   v[48:51], v5, s[18:19] offset:0
    global_load_b128   v[52:55], v4, s[44:45] offset:0
    global_load_b128   v[56:59], v5, s[44:45] offset:0
.endif

    s_waitcnt          vmcnt(6)

    ; Unpack X sum*d ONCE in v25, v27
    v_ashrrev_i32      v28, 16, v25
    v_bfe_i32          v29, v25, 0, 16
    v_cndmask_b32_e64  v25, v29, v28, s[56:57]
    v_cvt_f32_i32      v25, v25
    v_mul_f32          v25, v25, v24
    v_ashrrev_i32      v28, 16, v27
    v_bfe_i32          v29, v27, 0, 16
    v_cndmask_b32_e64  v27, v29, v28, s[56:57]
    v_cvt_f32_i32      v27, v27
    v_mul_f32          v27, v27, v26

    Q4K_ROW_COMPUTE    8,  12, v0
    s_waitcnt          vmcnt(4)
    Q4K_ROW_COMPUTE    36, 40, v1
    s_waitcnt          vmcnt(2)
    Q4K_ROW_COMPUTE    44, 48, v2
    s_waitcnt          vmcnt(0)
    Q4K_ROW_COMPUTE    52, 56, v3

    s_cmp_lg_u32       s49, 0
    s_cbranch_scc1     tail_restore

    MMI_ADVANCE_PTRS   4, 1152

    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_eq_u32       s51, 0
    s_cbranch_scc1     reduce
    s_mov_b32          s49, 1
    v_lshrrev_b32      v28, 8, v6
    v_cmp_gt_u32       vcc, s51, v28
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz    tail_restore
    s_branch           k_loop

tail_restore:
    s_mov_b64          exec, s[52:53]

reduce:
    MMI_REDUCE_4_DPP   v0, v1, v2, v3
    MMI_LANE0_SUM_4    v0, v1, v2, v3, v4, v5, v6, v7
.if IS_SWIGLU == 0
    MMI_EPILOGUE_4_STD 0, 1, 2, 3, v4
.else
    MMI_EPILOGUE_SWIGLU_2
.endif
