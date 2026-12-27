; Shared RDNA 3.5 (gfx1150) Wave64 v_dot4 MUL_MAT_ID Q5_K (IS_SWIGLU=0: 2-Row, IS_SWIGLU=1: 1-Pair Fused gate+up+SwiGLU)
.arch gfx1150
.wave64
.wgp_mode
.wg_dims 3

.include "mmi_w64_common.inc"

.macro Q5K_ROW_COMPUTE h0, qh0, qs0, acc
    .for _i, 0, 4
    v_lshrrev_b32      v$(\qh0 + _i), v2, v$(\qh0 + _i)
    .endfor
    .for _i, 0, 4
    v_lshrrev_b32      v$(32 + _i), 4, v$(\qs0 + _i)
    v_lshlrev_b32      v52, 3, v$(\qh0 + _i)
    v_and_b32          v52, s63, v52
    v_and_or_b32       v$(32 + _i), v$(32 + _i), s60, v52
    .endfor
    .for _i, 0, 4
    v_lshlrev_b32      v52, 4, v$(\qh0 + _i)
    v_and_b32          v52, s63, v52
    v_and_or_b32       v$(\qs0 + _i), v$(\qs0 + _i), s60, v52
    .endfor

    v_dot4_i32_i8      v12, v$(\qs0 + 0), v16, 0
    v_dot4_i32_i8      v12, v$(\qs0 + 1), v17, v12
    v_dot4_i32_i8      v12, v$(\qs0 + 2), v18, v12
    v_dot4_i32_i8      v12, v$(\qs0 + 3), v19, v12
    v_dot4_i32_i8      v13, v32, v20, 0
    v_dot4_i32_i8      v13, v33, v21, v13
    v_dot4_i32_i8      v13, v34, v22, v13
    v_dot4_i32_i8      v13, v35, v23, v13

    v_and_b32          v14, s61, v$(\h0 + 1)
    v_and_b32          v15, s60, v$(\h0 + 3)
    v_lshrrev_b32      v$(\h0 + 1), 2,   v$(\h0 + 1)
    v_and_or_b32       v15, v$(\h0 + 1), s62, v15
    v_cndmask_b32_e64  v$(\h0 + 1), v14, v15, s[54:55]
    v_lshrrev_b32      v14, 16,  v$(\h0 + 1)
    v_cndmask_b32_e64  v$(\h0 + 1), v$(\h0 + 1), v14, s[58:59]
    v_and_b32          v14, s61, v$(\h0 + 2)
    v_lshrrev_b32      v15, 4,   v$(\h0 + 3)
    v_and_b32          v15, s60, v15
    v_lshrrev_b32      v$(\h0 + 2), 2,   v$(\h0 + 2)
    v_and_or_b32       v15, v$(\h0 + 2), s62, v15
    v_cndmask_b32_e64  v$(\h0 + 2), v14, v15, s[54:55]
    v_lshrrev_b32      v14, 16,  v$(\h0 + 2)
    v_cndmask_b32_e64  v$(\h0 + 2), v$(\h0 + 2), v14, s[58:59]

    v_cvt_f32_ubyte0   v36, v$(\h0 + 1)
    v_cvt_f32_ubyte1   v37, v$(\h0 + 1)
    v_cvt_f32_ubyte0   v38, v$(\h0 + 2)
    v_cvt_f32_ubyte1   v39, v$(\h0 + 2)
    v_cvt_f32_i32      v12, v12
    v_cvt_f32_i32      v13, v13
    v_mul_f32          v14, v36, v24
    v_mul_f32          v15, v37, v26
    v_mul_f32          v12, v12, v14
    v_fma_f32          v12, v13, v15, v12
    v_mul_f32          v14, v38, v25
    v_fma_f32          v14, v39, v27, v14
    v_fma_mix_f32      \acc, v\h0,  v12, \acc op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32      \acc, v\h0, -v14, \acc op_sel:[1,0,0] op_sel_hi:[1,0,0]
.endm

.if IS_SWIGLU == 0
    MMI_LOAD_KA_AND_EXPERT_PTR 1, 1
.else
    MMI_LOAD_KA_AND_EXPERT_PTR 0, 0
.endif

    ; Lane mapping
    v_lshrrev_b32      v8,  3, v0          ; sb (0..7)
    v_bfe_u32          v9,  v0, 1, 2       ; g (0..3)
    v_and_b32          v10, 1, v0          ; q16 (0..1)
    v_lshlrev_b32      v2,  1, v9          ; qh_shift = g * 2

    v_mul_lo_u32       v3,  v8, 176        ; hdr_off = sb * 176
    v_lshlrev_b32      v11, 4, v10         ; q16 * 16
    v_add_nc_u32       v4,  16, v11
    v_add_nc_u32       v4,  v3, v4         ; qh_off
    v_lshlrev_b32      v5,  5, v9
    v_add_nc_u32       v5,  v5, v11
    v_add_nc_u32       v5,  48, v5
    v_add_nc_u32       v5,  v3, v5         ; qs_off
    v_lshlrev_b32      v6,  8, v8
    v_lshlrev_b32      v12, 6, v9
    v_add_nc_u32       v6,  v6, v12
    v_add_nc_u32       v6,  v6, v11        ; x_qs_off
    v_lshlrev_b32      v7,  6, v8
    v_lshlrev_b32      v12, 4, v9
    v_add_nc_u32       v7,  v7, v12        ; x_ds_off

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
    s_mov_b32          s63, 0x10101010

    MMI_WAIT_AND_SETUP_A 2

.if IS_SWIGLU == 0
    s_lshr_b32         s50, s24, 8
.else
    s_lshr_b32         s50, s64, 8
.endif
    s_lshr_b32         s33, s50, 3
    s_and_b32          s51, s50, 7
    s_mov_b32          s49, 0

    v_mov_b32          v0, 0
    v_mov_b32          v1, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    s_clause           0x2
    global_load_b128   v[8:11],  v3, s[16:17] offset:0
    global_load_b128   v[12:15], v4, s[16:17] offset:0
    global_load_b128   v[28:31], v5, s[16:17] offset:0
    s_clause           0x2
.if IS_SWIGLU == 0
    global_load_b128   v[16:19], v6, s[18:19] offset:0
    global_load_b128   v[20:23], v6, s[18:19] offset:32
    global_load_b128   v[24:27], v7, s[20:21] offset:0
    s_clause           0x2
    global_load_b128   v[40:43], v3, s[6:7]   offset:0
    global_load_b128   v[44:47], v4, s[6:7]   offset:0
    global_load_b128   v[48:51], v5, s[6:7]   offset:0
.else
    global_load_b128   v[16:19], v6, s[20:21] offset:0
    global_load_b128   v[20:23], v6, s[20:21] offset:32
    global_load_b128   v[24:27], v7, s[22:23] offset:0
    s_clause           0x2
    global_load_b128   v[40:43], v3, s[18:19] offset:0
    global_load_b128   v[44:47], v4, s[18:19] offset:0
    global_load_b128   v[48:51], v5, s[18:19] offset:0
.endif

    s_waitcnt          vmcnt(3)

    v_ashrrev_i32      v36, 16, v25
    v_bfe_i32          v37, v25, 0, 16
    v_cndmask_b32_e64  v25, v37, v36, s[56:57]
    v_cvt_f32_i32      v25, v25
    v_mul_f32          v25, v25, v24
    v_ashrrev_i32      v36, 16, v27
    v_bfe_i32          v37, v27, 0, 16
    v_cndmask_b32_e64  v27, v37, v36, s[56:57]
    v_cvt_f32_i32      v27, v27
    v_mul_f32          v27, v27, v26

    Q5K_ROW_COMPUTE    8,  12, 28, v0
    s_waitcnt          vmcnt(0)
    Q5K_ROW_COMPUTE    40, 44, 48, v1

    s_cmp_lg_u32       s49, 0
    s_cbranch_scc1     tail_restore

    MMI_ADVANCE_PTRS   2, 1408

    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_eq_u32       s51, 0
    s_cbranch_scc1     reduce
    s_mov_b32          s49, 1
    v_lshrrev_b32      v12, 8, v6
    v_cmp_gt_u32       vcc, s51, v12
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz    tail_restore
    s_branch           k_loop

tail_restore:
    s_mov_b64          exec, s[52:53]

reduce:
    v_add_f32_dpp      v0, v0, v0 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v1, v1, v1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v0, v0, v0 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v1, v1, v1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v0, v0, v0 row_shr:4
    v_add_f32_dpp      v1, v1, v1 row_shr:4
    v_add_f32_dpp      v0, v0, v0 row_shr:8
    v_add_f32_dpp      v1, v1, v1 row_shr:8

    v_readlane_b32     s4,  v0, 15
    v_readlane_b32     s5,  v0, 31
    v_readlane_b32     s8,  v0, 47
    v_readlane_b32     s9,  v0, 63
    v_readlane_b32     s10, v1, 15
    v_readlane_b32     s11, v1, 31
    v_readlane_b32     s12, v1, 47
    v_readlane_b32     s13, v1, 63

    s_mov_b64          exec, 1
    v_mov_b32          v0, s4
    v_mov_b32          v2, s8
    v_mov_b32          v1, s10
    v_mov_b32          v3, s12
    v_add_f32          v0, s5,  v0
    v_add_f32          v2, s9,  v2
    v_add_f32          v1, s11, v1
    v_add_f32          v3, s13, v3
    v_add_f32          v0, v0, v2
    v_add_f32          v1, v1, v3

.if IS_SWIGLU == 0
    v_mov_b32          v4, 0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     store_one
    global_store_b64   v4, v[0:1], s[22:23] offset:0
    s_endpgm

store_one:
    global_store_b32   v4, v0, s[22:23] offset:0
    s_endpgm

zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v0, 0
    v_mov_b32          v1, 0
    v_mov_b32          v4, 0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     store_one
    global_store_b64   v4, v[0:1], s[22:23] offset:0
.else
    s_mov_b32          s4, 0xbfb8aa3b
    v_mul_f32          v2, s4, v0
    v_exp_f32          v2, v2
    v_add_f32          v2, 1.0, v2
    v_rcp_f32          v2, v2
    v_mul_f32          v0, v0, v2
    v_mul_f32          v0, v0, v1

    v_mov_b32          v4, 0
    global_store_b32   v4, v0, s[24:25] offset:0
    s_endpgm

zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v0, 0
    v_mov_b32          v4, 0
    global_store_b32   v4, v0, s[24:25] offset:0
.endif

done:
    s_endpgm
