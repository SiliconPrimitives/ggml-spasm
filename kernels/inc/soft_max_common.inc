; Shared RDNA4 (gfx1201) macros for 2D-Batched SOFT_MAX F32 kernels

.macro SM_ADD_PTR_OFF p_lo, p_hi, v_idx, s_stride
    v_mul_lo_u32       v11, \v_idx, \s_stride
    v_mul_hi_u32       v12, \v_idx, \s_stride
    v_readfirstlane_b32 s20, v11
    v_readfirstlane_b32 s21, v12
    ARCH_S_ADD_U32       \p_lo, \p_lo, s20
    ARCH_S_ADDC_U32    \p_hi, \p_hi, s21
.endm

.macro SM_LOAD_ARGS_AND_PTRS
    s_load_b128        s[4:7],   s[0:1], 0x00 $(ARCH_SCOPE_CU)
    s_load_b128        s[8:11],  s[0:1], 0x10 $(ARCH_SCOPE_CU)
    s_load_b128        s[12:15], s[0:1], 0x20 $(ARCH_SCOPE_CU)
    s_load_b128        s[16:19], s[0:1], 0x30 $(ARCH_SCOPE_CU)
    s_load_b128        s[28:31], s[0:1], 0x40 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    ARCH_WGID_Y        s26; head (i2)

    ; ptr_src += row * src_nb1 + head * src_nb2
    v_mov_b32          v10, $(ARCH_WGID_X)
    SM_ADD_PTR_OFF     s4, s5, v10, s16
    v_mov_b32          v13, s26
    SM_ADD_PTR_OFF     s4, s5, v13, s19

    ; ptr_mask += row * mask_nb1 + head * mask_nb2
    SM_ADD_PTR_OFF     s6, s7, v10, s17
    SM_ADD_PTR_OFF     s6, s7, v13, s28

    ; ptr_dst += row * dst_nb1 + head * dst_nb2
    SM_ADD_PTR_OFF     s8, s9, v10, s18
    SM_ADD_PTR_OFF     s8, s9, v13, s29
.endm

.macro SM_W32_MAX v_acc, v_tmp
    .for _sh, 0, 5
        .set _off, $((0x4000 >> _sh) | 0x1f)
        ds_swizzle_b32 \v_tmp, \v_acc offset:$(_off)
        ARCH_WAIT_DS   0
        ARCH_V_MAX_F32  \v_acc, \v_acc, \v_tmp
    .endfor
.endm

.macro SM_W32_SUM_SWIZZLE v_acc, v_tmp
    .for _sh, 0, 5
        .set _off, $((0x4000 >> _sh) | 0x1f)
        ds_swizzle_b32 \v_tmp, \v_acc offset:$(_off)
        ARCH_WAIT_DS   0
        v_add_f32      \v_acc, \v_acc, \v_tmp
    .endfor
.endm

.macro SM_W32_SUM_DPP v_acc, v_tmp, s_lo, s_hi
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc quad_perm:[1,0,3,2]
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc quad_perm:[2,3,0,1]
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc row_xmask:4
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc row_xmask:8
    s_mov_b32          \s_lo, 0x76543210
    s_mov_b32          \s_hi, 0xfedcba98
    v_permlanex16_b32  \v_tmp, \v_acc, \s_lo, \s_hi
    v_add_f32          \v_acc, \v_acc, \v_tmp
.endm

.macro SM_WG256_LDS_MAX v_acc
    SM_W32_MAX         \v_acc, v20
    v_lshrrev_b32      v2,  5, v0
    v_and_b32          v20, 31, v0
    v_cmp_eq_u32       vcc_lo, 0, v20
    s_and_saveexec_b32 s20, vcc_lo
    v_lshlrev_b32      v21, 2, v2
    ds_store_b32       v21, \v_acc
    s_mov_b32          exec_lo, s20
    ARCH_WAIT_DS       0
    ARCH_BARRIER

    v_mov_b32          v2, 0
    ds_load_b128       v[20:23], v2 offset:0
    ds_load_b128       v[24:27], v2 offset:16
    ARCH_WAIT_DS       0
    ARCH_V_MAX_F32      v20, v20, v21
    ARCH_V_MAX_F32      v22, v22, v23
    ARCH_V_MAX_F32      v24, v24, v25
    ARCH_V_MAX_F32      v26, v26, v27
    ARCH_V_MAX_F32      v20, v20, v22
    ARCH_V_MAX_F32      v24, v24, v26
    ARCH_V_MAX_F32      \v_acc, v20, v24
.endm

.macro SM_WG256_LDS_SUM v_acc
    SM_W32_SUM_DPP     \v_acc, v20, s33, s34
    v_lshrrev_b32      v21, 5, v0
    v_and_b32          v20, 31, v0
    v_cmp_eq_u32       vcc_lo, 0, v20
    s_and_saveexec_b32 s20, vcc_lo
    v_lshlrev_b32      v21, 2, v21
    ds_store_b32       v21, \v_acc
    s_mov_b32          exec_lo, s20
    ARCH_WAIT_DS       0
    ARCH_BARRIER

    v_mov_b32          v2, 0
    ds_load_b128       v[20:23], v2 offset:0
    ds_load_b128       v[24:27], v2 offset:16
    ARCH_WAIT_DS       0
    v_add_f32          v20, v20, v21
    v_add_f32          v22, v22, v23
    v_add_f32          v24, v24, v25
    v_add_f32          v26, v26, v27
    v_add_f32          v20, v20, v22
    v_add_f32          v24, v24, v26
    v_add_f32          \v_acc, v20, v24
.endm
