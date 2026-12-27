; Shared RDNA 3.5 (gfx1150) Wave64 Register-LUT v_dot4 MUL_MAT_ID IQ4_XS (IS_SWIGLU=0: 4-Row, IS_SWIGLU=1: 2-Pair Fused gate+up+SwiGLU)
.arch gfx1150
.wave64
.wg_dims 3

.include "mmi_w64_common.inc"

.macro IQ4XS_ROW_COMPUTE h0, h1, q0, acc
    .for _i, 0, 4
    v_and_b32          v40, s34, v$(\q0 + _i)
    v_perm_b32         v41, v10, v9,  v40
    v_perm_b32         v42, v12, v11, v40
    v_and_b32          v40, s35, v$(\q0 + _i)
    v_perm_b32         v40, 0,   v13, v40
    v_bfi_b32          v41, v40, v42, v41
    .if _i == 0
    v_dot4_i32_i8      v43, v41, v18, 0
    .else
    v_dot4_i32_i8      v43, v41, v$(18 + _i), v43
    .endif
    v_lshrrev_b32      v39, 4,   v$(\q0 + _i)
    v_and_b32          v40, s34, v39
    v_perm_b32         v41, v10, v9,  v40
    v_perm_b32         v42, v12, v11, v40
    v_and_b32          v40, s35, v39
    v_perm_b32         v40, 0,   v13, v40
    v_bfi_b32          v41, v40, v42, v41
    v_dot4_i32_i8      v43, v41, v$(22 + _i), v43
    .endfor
    v_bfe_u32          v40, \h1, v6, 4
    v_bfe_u32          v41, \h0, v7, 2
    v_lshl_or_b32      v40, v41, 4, v40
    v_add_nc_u32       v40, -32, v40
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, \h0
    v_mul_f32          v40, v40, v41
    v_mul_f32          v40, v40, v26
    v_cvt_f32_i32      v43, v43
    v_fma_f32          \acc, v43, v40, \acc
.endm

.if IS_SWIGLU == 0
    MMI_LOAD_KA_AND_EXPERT_PTR 2, 1
.else
    MMI_LOAD_KA_AND_EXPERT_PTR 1, 1
.endif

    ; Lane mapping
    v_lshrrev_b32      v8,  3, v0          ; sb (0..7)
    v_and_b32          v5,  7, v0          ; ib (0..7)
    v_mul_lo_u32       v1,  v8, 136        ; hdr_off = sb * 136
    v_lshlrev_b32      v2,  4, v5
    v_add_nc_u32       v2,  8, v2
    v_add_nc_u32       v2,  v1, v2         ; qs_off = sb * 136 + 8 + ib * 16
    v_lshlrev_b32      v3,  5, v0          ; x_qs_off = lane * 32
    v_lshlrev_b32      v4,  3, v0          ; x_ds_off = lane * 8
    v_lshlrev_b32      v6,  2, v5          ; ib * 4
    v_lshlrev_b32      v7,  1, v5
    v_add_nc_u32       v7,  16, v7         ; 16 + ib * 2

    MMI_Q8_1_COLS
    MMI_WAIT_AND_SETUP_A 4

    ; Register-only IQ4_NL LUT
    v_mov_b32          v9,  0xbfad9881
    v_mov_b32          v10, 0xf6eaddcf
    v_mov_b32          v11, 0x26190d01
    v_mov_b32          v12, 0x71594535
    v_mov_b32          v13, 0x00008000
    s_mov_b32          s34, 0x07070707
    s_mov_b32          s35, 0x08080808

.if IS_SWIGLU == 0
    s_lshr_b32         s50, s24, 8
.else
    s_lshr_b32         s50, s64, 8
.endif
    s_lshr_b32         s33, s50, 3
    s_and_b32          s51, s50, 7
    s_mov_b32          s49, 0

    .for _r, 14, 18
    v_mov_b32          v$(_r), 0
    .endfor

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    s_clause           0x1
    global_load_b64    v[27:28], v1, s[16:17] offset:0
    global_load_b128   v[29:32], v2, s[16:17] offset:0
    s_clause           0x2
.if IS_SWIGLU == 0
    global_load_b128   v[18:21], v3, s[18:19] offset:0
    global_load_b128   v[22:25], v3, s[18:19] offset:16
    global_load_b32    v26,      v4, s[20:21] offset:0
    s_clause           0x5
    global_load_b64    v[33:34], v1, s[6:7]   offset:0
    global_load_b128   v[35:38], v2, s[6:7]   offset:0
    global_load_b64    v[44:45], v1, s[44:45] offset:0
    global_load_b128   v[46:49], v2, s[44:45] offset:0
    global_load_b64    v[50:51], v1, s[46:47] offset:0
    global_load_b128   v[52:55], v2, s[46:47] offset:0
.else
    global_load_b128   v[18:21], v3, s[20:21] offset:0
    global_load_b128   v[22:25], v3, s[20:21] offset:16
    global_load_b32    v26,      v4, s[22:23] offset:0
    s_clause           0x5
    global_load_b64    v[33:34], v1, s[6:7]   offset:0
    global_load_b128   v[35:38], v2, s[6:7]   offset:0
    global_load_b64    v[44:45], v1, s[18:19] offset:0
    global_load_b128   v[46:49], v2, s[18:19] offset:0
    global_load_b64    v[50:51], v1, s[44:45] offset:0
    global_load_b128   v[52:55], v2, s[44:45] offset:0
.endif

    s_waitcnt          vmcnt(6)
    IQ4XS_ROW_COMPUTE  v27, v28, 29, v14
    s_waitcnt          vmcnt(4)
    IQ4XS_ROW_COMPUTE  v33, v34, 35, v15
    s_waitcnt          vmcnt(2)
    IQ4XS_ROW_COMPUTE  v44, v45, 46, v16
    s_waitcnt          vmcnt(0)
    IQ4XS_ROW_COMPUTE  v50, v51, 52, v17

    s_cmp_lg_u32       s49, 0
    s_cbranch_scc1     tail_restore

    MMI_ADVANCE_PTRS   4, 1088

    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_eq_u32       s51, 0
    s_cbranch_scc1     reduce
    s_mov_b32          s49, 1
.if IS_SWIGLU == 0
    v_cmp_gt_u32       vcc, s51, v8
.else
    v_lshrrev_b32      v40, 8, v3
    v_cmp_gt_u32       vcc, s51, v40
.endif
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz    tail_restore
    s_branch           k_loop

tail_restore:
    s_mov_b64          exec, s[52:53]

reduce:
    MMI_REDUCE_4_DPP   v14, v15, v16, v17
.if IS_SWIGLU == 0
    MMI_LANE0_SUM_4    v14, v15, v16, v17, v1, v2, v3, v4
    MMI_EPILOGUE_4_STD 14, 15, 16, 17, v3
.else
    MMI_LANE0_SUM_4    v0, v1, v2, v3, v4, v5, v6, v7
    MMI_EPILOGUE_SWIGLU_2
.endif
