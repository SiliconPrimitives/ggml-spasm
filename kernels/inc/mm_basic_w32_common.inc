; Unified RDNA4 (gfx1201) 3D-Batched Wave32 general-K MUL_MAT / MUL_MAT_ID template
; Supports: F32 (0), F16 (1), BF16 (2), Q4_0 (3), Q8_0 (4) x F32 -> F32.
;
; Macro: MM_BASIC_W32_KERNEL fmt, is_id=0
;   fmt: 0=F32, 1=F16, 2=BF16, 3=Q4_0, 4=Q8_0
.once

.macro _MMB_ADD_STRIDE idx_s, nb_s, ptr_lo, ptr_hi
    v_mov_b32          v8, \idx_s
    v_mul_lo_u32       v9, v8, \nb_s
    v_mul_hi_u32       v10, v8, \nb_s
    v_readfirstlane_b32 s21, v9
    v_readfirstlane_b32 s22, v10
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, s21
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, s22
.endm

.macro MM_BASIC_W32_KERNEL fmt, is_id=0
.include "arch/ops.inc"
.wg_dims 3

    ARCH_WGID_YZ       s18, s19
    s_load_b128        s[4:7], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    s_load_b128        s[8:11], s[0:1], 0x10 $(ARCH_SCOPE_CU)
    s_load_b128        s[12:15], s[0:1], 0x20 $(ARCH_SCOPE_CU)
    s_load_b64         s[16:17], s[0:1], 0x30 $(ARCH_SCOPE_CU)
.if $(\is_id)
    s_load_b32         s27, s[0:1], 0x3c $(ARCH_SCOPE_CU)
    s_load_b64         s[28:29], s[0:1], 0x40 $(ARCH_SCOPE_CU)
.endif
    ARCH_WAIT_KM       0

.if $(\is_id)
    ; Load expert_id = *(i32*)(ptr_ids + e * ids_nb0 + t * ids_nb1)
    _MMB_ADD_STRIDE    s18, s17, s28, s29
    _MMB_ADD_STRIDE    s19, s27, s28, s29
    s_load_b32         s20, s[28:29], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    s_cmp_lt_i32       s20, 0
    s_cbranch_scc1     zero_out
.else
    s_mov_b32          s20, s19
    s_cmp_eq_u32       s17, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v2, s19
    v_mul_hi_u32       v3, v2, s17
    v_readfirstlane_b32 s20, v3
head_a_done:
.endif

    _MMB_ADD_STRIDE    $(ARCH_WGID_X), s11, s4, s5
    _MMB_ADD_STRIDE    s20,   s12, s4, s5
    _MMB_ADD_STRIDE    s18,   s13, s6, s7
    _MMB_ADD_STRIDE    s19,   s14, s6, s7
    _MMB_ADD_STRIDE    s18,   s15, s8, s9
    _MMB_ADD_STRIDE    s19,   s16, s8, s9

.if $(\fmt) < 3
    v_mov_b32          v1, 0
    s_mov_b32          s23, 0

k_loop:
    v_add_nc_u32       v2, s23, v0
    v_cmp_gt_u32       vcc_lo, s10, v2
    s_and_saveexec_b32 s24, vcc_lo
    s_cbranch_execz    k_skip
.if $(\fmt) == 0
    v_lshlrev_b32      v3, 2, v2
    global_load_b32    v4, v3, s[4:5] $(ARCH_SCOPE_CU)
    global_load_b32    v5, v3, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.else
    v_lshlrev_b32      v3, 1, v2
    v_lshlrev_b32      v6, 2, v2
    global_load_u16    v4, v3, s[4:5] $(ARCH_SCOPE_CU)
    global_load_b32    v5, v6, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.if $(\fmt) == 1
    v_cvt_f32_f16      v4, v4
.else
    v_lshlrev_b32      v4, 16, v4
.endif
.endif
    v_fma_f32          v1, v4, v5, v1
k_skip:
    s_mov_b32          exec_lo, s24
    ARCH_S_ADD_U32       s23, s23, 32
    s_cmp_lt_u32       s23, s10
    s_cbranch_scc1     k_loop
.else
    s_lshr_b32         s10, s10, 5
    v_mov_b32          v1, 0
    s_mov_b32          s23, 0
    s_mov_b32          s24, 0
    s_mov_b32          s25, 0
.if $(\fmt) == 3
    v_and_b32          v11, 15, v0
    v_add_nc_u32       v11, 2, v11
    v_lshrrev_b32      v13, 4, v0
    v_lshlrev_b32      v13, 2, v13
    v_lshlrev_b32      v12, 2, v0
.else
    v_add_nc_u32       v11, 2, v0
    v_lshlrev_b32      v12, 2, v0
.endif

blk_loop:
    v_mov_b32          v2, s24
    v_add_nc_u32       v3, s24, v11
    v_add_nc_u32       v4, s25, v12
    global_load_u16    v5, v2, s[4:5] $(ARCH_SCOPE_CU)
.if $(\fmt) == 3
    global_load_u8     v6, v3, s[4:5] $(ARCH_SCOPE_CU)
.else
    global_load_i8     v6, v3, s[4:5] $(ARCH_SCOPE_CU)
.endif
    global_load_b32    v7, v4, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_cvt_f32_f16      v5, v5
.if $(\fmt) == 3
    v_bfe_u32          v6, v6, v13, 4
    v_add_nc_u32       v6, -8, v6
.endif
    v_cvt_f32_i32      v6, v6
    v_mul_f32          v6, v6, v5
    v_fma_f32          v1, v6, v7, v1

    ARCH_S_ADD_U32       s24, s24, $(\fmt == 3 ? 18 : 34)
    ARCH_S_ADD_U32       s25, s25, 128
    ARCH_S_ADD_U32       s23, s23, 1
    s_cmp_lt_u32       s23, s10
    s_cbranch_scc1     blk_loop
.endif

    ds_swizzle_b32     v6, v1 offset:0x401f
    ARCH_WAIT_DS       0
    v_add_f32          v1, v1, v6
    ds_swizzle_b32     v6, v1 offset:0x201f
    ARCH_WAIT_DS       0
    v_add_f32          v1, v1, v6
    ds_swizzle_b32     v6, v1 offset:0x101f
    ARCH_WAIT_DS       0
    v_add_f32          v1, v1, v6
    ds_swizzle_b32     v6, v1 offset:0x081f
    ARCH_WAIT_DS       0
    v_add_f32          v1, v1, v6
    ds_swizzle_b32     v6, v1 offset:0x041f
    ARCH_WAIT_DS       0
    v_add_f32          v1, v1, v6

.if $(\is_id)
store_out:
.endif
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s$(\fmt < 3 ? 24 : 26), vcc_lo
    s_lshl_b32         s21, $(ARCH_WGID_X), 2
    v_mov_b32          v7, s21
    global_store_b32   v7, v1, s[8:9] $(ARCH_SCOPE_CU)
    ARCH_WAIT_STORE    0
    s_endpgm

.if $(\is_id)
zero_out:
    _MMB_ADD_STRIDE    s18, s15, s8, s9
    _MMB_ADD_STRIDE    s19, s16, s8, s9
    v_mov_b32          v1, 0
    s_branch           store_out
.endif
.endm
