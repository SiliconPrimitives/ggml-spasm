; Shared macros for RDNA 3.5 (gfx1150) Wave64 Zero-LDS Fused Dense T16 gate+up+SwiGLU/GeGLU -> Q8_1 (N=1)

.macro GLU_T16_PROLOGUE
    s_mov_b32          s36, $(ARCH_WGID_X)
    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b128        s[32:35], s[0:1], 0x40
    ARCH_WAIT_KM       0

    s_lshl_b32         s37, s36, 5
    s_cmp_ge_u32       s37, s32
    s_cbranch_scc1     done

    s_mul_i32          s14, s37, s31
    s_mul_hi_u32       s15, s37, s31
    ARCH_S_ADD_U32          s16, s16, s14
    ARCH_S_ADDC_U32         s17, s17, s15
    ARCH_S_ADD_U32          s18, s18, s14
    ARCH_S_ADDC_U32         s19, s19, s15

    s_lshl_b32         s14, s31, 4
    s_lshr_b32         s15, s31, 28
    ARCH_S_ADD_U32          s44, s16, s14
    ARCH_S_ADDC_U32         s45, s17, s15
    ARCH_S_ADD_U32          s46, s18, s14
    ARCH_S_ADDC_U32         s47, s19, s15

    s_lshl_b32         s14, s37, 2
    ARCH_S_ADD_U32          s24, s24, s14
    ARCH_S_ADDC_U32         s25, s25, 0
    ARCH_S_ADD_U32          s26, s26, s37
    ARCH_S_ADDC_U32         s27, s27, 0
    s_lshl_b32         s14, s36, 3
    ARCH_S_ADD_U32          s28, s28, s14
    ARCH_S_ADDC_U32         s29, s29, 0
.endm

.macro GLU_T16_K_STEP sb_step
    ARCH_S_ADD_U32          s16, s16, \sb_step
    ARCH_S_ADDC_U32         s17, s17, 0
    ARCH_S_ADD_U32          s18, s18, \sb_step
    ARCH_S_ADDC_U32         s19, s19, 0
    ARCH_S_ADD_U32          s44, s44, \sb_step
    ARCH_S_ADDC_U32         s45, s45, 0
    ARCH_S_ADD_U32          s46, s46, \sb_step
    ARCH_S_ADDC_U32         s47, s47, 0
    ARCH_S_ADD_U32          s20, s20, 256
    ARCH_S_ADDC_U32         s21, s21, 0
    ARCH_S_ADD_U32          s22, s22, 64
    ARCH_S_ADDC_U32         s23, s23, 0
    ARCH_S_SUB_U32          s41, s41, 1
    s_cmp_gt_u32       s41, 0
    s_cbranch_scc1     k_loop
.endm

.macro GLU_T16_GEGLU_ONE g, u
    v_and_b32          v12, 0x7fffffff, \g
    v_mul_f32          v13, \g, \g
    v_fma_f32          v13, v13, s50, v20
    v_mul_f32          v13, v13, \g
    v_mul_f32          v13, s51, v13
    v_and_b32          v14, 0x7fffffff, v13
    v_and_b32          v15, 0x80000000, v13
    v_mul_f32          v14, s52, v14
    v_exp_f32          v14, v14
    v_sub_f32          v16, 1.0, v14
    v_add_f32          v14, 1.0, v14
    v_rcp_f32          v14, v14
    v_mul_f32          v14, v16, v14
    v_or_b32           v14, v14, v15
    v_add_f32          v14, 1.0, v14
    v_mul_f32          v14, 0.5, v14
    v_mul_f32          v14, \g, v14
    ARCH_V_MAX_F32          v16, 0, \g
    v_cmp_lt_f32       vcc, s53, v12
    v_cndmask_b32      \g, v14, v16, vcc
    v_mul_f32          \g, \g, \u
.endm

.macro GLU_T16_DPP16 op, reg
    \op                \reg, \reg, \reg quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    \op                \reg, \reg, \reg quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    \op                \reg, \reg, \reg row_half_mirror row_mask:0xf bank_mask:0xf
    \op                \reg, \reg, \reg row_mirror row_mask:0xf bank_mask:0xf
.endm

.macro GLU_T16_EPILOGUE
reduce_glu_q8:
    v_xor_b32          v10, 16, v40
    v_lshlrev_b32      v10, 2,  v10
    .for _c, 0, 4
    ds_bpermute_b32    v$(12 + _c), v10, v$(_c)
    .endfor
    ARCH_WAIT_DS       0
    .for _c, 0, 4
    v_add_f32          v$(_c), v$(_c), v$(12 + _c)
    .endfor
    .for _c, 0, 4
    v_permlane64_b32   v$(12 + _c), v$(_c)
    .endfor
    .for _c, 0, 4
    v_add_f32          v$(_c), v$(_c), v$(12 + _c)
    .endfor

    s_mov_b32          exec_lo, 0x0000ffff
    s_mov_b32          exec_hi, 0

    s_cmp_eq_u32       s33, 1
    s_cbranch_scc1     do_geglu

    s_mov_b32          s50, 0xbfb8aa3b
    v_mul_f32          v10, s50, v0
    v_mul_f32          v11, s50, v2
    v_exp_f32          v10, v10
    v_exp_f32          v11, v11
    v_add_f32          v10, 1.0, v10
    v_add_f32          v11, 1.0, v11
    v_rcp_f32          v10, v10
    v_rcp_f32          v11, v11
    v_mul_f32          v0,  v0,  v10
    v_mul_f32          v2,  v2,  v11
    v_mul_f32          v0,  v0,  v1
    v_mul_f32          v2,  v2,  v3
    s_branch           store_f32_and_q8

do_geglu:
    s_mov_b32          s50, 0x3d372713
    s_mov_b32          s51, 0x3f4c422a
    s_mov_b32          s52, 0xc038aa3b
    s_mov_b32          s53, 0x41200000
    v_mov_b32          v20, 1.0
    GLU_T16_GEGLU_ONE  v0, v1
    GLU_T16_GEGLU_ONE  v2, v3

store_f32_and_q8:
    v_lshlrev_b32      v10, 2, v40
    global_store_b32   v10, v0, s[24:25], offset:0
    global_store_b32   v10, v2, s[24:25], offset:64

    s_mov_b32          s50, 0x3c010204
    s_mov_b32          s51, 0x42fe0000
    s_mov_b32          s52, 0x05040100
    v_mov_b32          v16, 0xc2fe0000

    ARCH_V_MAX_F32          v12, |v0|, |v2|
.if ARCH_IS_RDNA35
    GLU_T16_DPP16      v_max_f32_dpp, v12
.else
    GLU_T16_DPP16      v_max_num_f32_dpp, v12
.endif

    v_mul_f32          v13, s50, v12
    v_rcp_f32          v14, v12
    v_mul_f32          v14, s51, v14
    v_cmp_lt_f32       vcc, 0, v12
    v_cndmask_b32      v14, 0, v14, vcc

    v_mul_f32          v0, v0, v14
    v_mul_f32          v2, v2, v14
    ARCH_V_MED3_F32         v0, v0, v16, s51
    ARCH_V_MED3_F32         v2, v2, v16, s51
    v_rndne_f32        v0, v0
    v_rndne_f32        v2, v2
    v_cvt_i32_f32      v0, v0
    v_cvt_i32_f32      v2, v2

    global_store_b8    v40, v0, s[26:27], offset:0
    global_store_b8    v40, v2, s[26:27], offset:16

    GLU_T16_DPP16      v_add_nc_u32_dpp, v0
    GLU_T16_DPP16      v_add_nc_u32_dpp, v2
    v_perm_b32         v14, v2, v0, s52

    s_mov_b32          exec_lo, 1
    v_mov_b32          v10, 0
    global_store_b64   v10, v[13:14], s[28:29], offset:0
    s_mov_b64          exec, -1
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm

; Shared Q4_K / Q5_K half0 & half1 scale-apply helpers
.macro GLU_T16_Q45K_SCALE_H0 acc
    v_bfe_u32          v43, v17, 0, 6
    v_bfe_u32          v44, v17, 8, 6
    v_bfe_u32          v45, v18, 0, 6
    v_bfe_u32          v46, v18, 8, 6
    v_cvt_f32_u32      v43, v43
    v_cvt_f32_u32      v44, v44
    v_cvt_f32_u32      v45, v45
    v_cvt_f32_u32      v46, v46
    v_mul_f32          v43, v41, v43
    v_mul_f32          v44, v41, v44
    v_mul_f32          v45, v42, v45
    v_mul_f32          v46, v42, v46
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v10, v43, v10
    v_mul_f32          v11, v44, v11
    v_fmac_f32         v10, v45, v37
    v_fmac_f32         v11, v46, v39
    v_fmac_f32         \acc, v36, v10
    v_fmac_f32         \acc, v38, v11
.endm

.macro GLU_T16_Q45K_UNPACK_SC1
    v_bfe_u32          v43, v19, 0, 4
    v_bfe_u32          v14, v17, 6, 2
    v_lshl_or_b32      v43, v14, 4, v43
    v_bfe_u32          v44, v19, 8, 4
    v_bfe_u32          v14, v17, 14, 2
    v_lshl_or_b32      v44, v14, 4, v44
    v_bfe_u32          v45, v19, 4, 4
    v_bfe_u32          v14, v18, 6, 2
    v_lshl_or_b32      v45, v14, 4, v45
    v_bfe_u32          v46, v19, 12, 4
    v_bfe_u32          v14, v18, 14, 2
    v_lshl_or_b32      v46, v14, 4, v46
.endm

.macro GLU_T16_Q45K_APPLY_H1 acc
    v_cvt_f32_u32      v43, v43
    v_cvt_f32_u32      v44, v44
    v_cvt_f32_u32      v45, v45
    v_cvt_f32_u32      v46, v46
    v_mul_f32          v43, v41, v43
    v_mul_f32          v44, v41, v44
    v_mul_f32          v45, v42, v45
    v_mul_f32          v46, v42, v46
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v10, v43, v10
    v_mul_f32          v11, v44, v11
    v_fmac_f32         v10, v45, v57
    v_fmac_f32         v11, v46, v59
    v_fmac_f32         \acc, v56, v10
    v_fmac_f32         \acc, v58, v11
.endm
