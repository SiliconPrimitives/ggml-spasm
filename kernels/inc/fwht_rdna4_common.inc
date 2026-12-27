; Shared RDNA4 (gfx1201) Wave32 FWHT + Q8_0/Q4_0 quantization macros

.macro FWHT_SIGN_MASKS
    v_lshlrev_b32      v1, 31, v0
    v_lshlrev_b32      v2, 30, v0
    v_and_b32          v2, 0x80000000, v2
    v_lshlrev_b32      v3, 29, v0
    v_and_b32          v3, 0x80000000, v3
    v_lshlrev_b32      v4, 28, v0
    v_and_b32          v4, 0x80000000, v4
    v_lshlrev_b32      v5, 27, v0
    v_and_b32          v5, 0x80000000, v5
.endm

.macro FWHT_SET_ROWS_PROLOGUE blk_bytes
    s_load_b128        s[4:7], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    s_load_b128        s[8:11], s[0:1], 0x10 $(ARCH_SCOPE_CU)
    s_load_b128        s[12:15], s[0:1], 0x20 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    ARCH_WGID_Y        s16
    s_mul_i32          s17, s16, s14
    v_mov_b32          v6, s17
    global_load_b32    v7, v6, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0

    v_mov_b32          v6, s16
    v_mul_lo_u32       v8, v6, s12
    v_mul_hi_u32       v9, v6, s12
    v_readfirstlane_b32 s17, v8
    v_readfirstlane_b32 s18, v9
    ARCH_S_ADD_U32       s4, s4, s17
    ARCH_S_ADDC_U32    s5, s5, s18
    s_lshl_b32         s19, s10, 2
    s_mul_i32          s17, $(ARCH_WGID_X), s19
    ARCH_S_ADD_U32       s4, s4, s17
    ARCH_S_ADDC_U32    s5, s5, 0

    v_mul_lo_u32       v8, v7, s13
    v_mul_hi_u32       v9, v7, s13
    v_readfirstlane_b32 s17, v8
    v_readfirstlane_b32 s18, v9
    ARCH_S_ADD_U32       s8, s8, s17
    ARCH_S_ADDC_U32    s9, s9, s18
    s_lshr_b32         s19, s10, 5
    s_mul_i32          s19, s19, \blk_bytes
    s_mul_i32          s17, $(ARCH_WGID_X), s19
    ARCH_S_ADD_U32       s8, s8, s17
    ARCH_S_ADDC_U32    s9, s9, 0

    FWHT_SIGN_MASKS
.endm

; Load n_regs F32 vectors (v8..v$(8+n_regs-1)) and multiply by scale_s
.macro FWHT_LOAD_SCALE n_regs, scale_s
    .for _i, 0, \n_regs
    global_load_b32    v$(8 + _i), v24, s[4:5] offset:$(_i * 128) $(ARCH_SCOPE_CU)
    .endfor
    ARCH_WAIT_LOAD     0
    .for _i, 0, \n_regs
    v_mul_f32          v$(8 + _i), \scale_s, v$(8 + _i)
    .endfor
.endm

; Intra-wave 32-lane FWHT, stage-outer order (fwht_f32, fwht_set_rows_q8_0)
.macro FWHT_INTRA_STAGE_OUTER n_regs, p_lo, p_hi
    .for _i, 0, \n_regs
    v_xor_b32          v6, v$(8 + _i), v1
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 quad_perm:[1,0,3,2]
    .endfor
    .for _i, 0, \n_regs
    v_xor_b32          v6, v$(8 + _i), v2
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 quad_perm:[2,3,0,1]
    .endfor
    .for _i, 0, \n_regs
    v_xor_b32          v6, v$(8 + _i), v3
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 row_xmask:4
    .endfor
    .for _i, 0, \n_regs
    v_xor_b32          v6, v$(8 + _i), v4
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 row_xmask:8
    .endfor
    .for _i, 0, \n_regs
    v_permlanex16_b32  v6, v$(8 + _i), \p_lo, \p_hi
    v_xor_b32          v7, v$(8 + _i), v5
    v_add_f32          v$(8 + _i), v6, v7
    .endfor
.endm

; Intra-wave 32-lane FWHT, reg-outer order (fwht_set_rows_q4_0)
.macro FWHT_INTRA_REG_OUTER n_regs, p_lo, p_hi
    .for _i, 0, \n_regs
    v_xor_b32          v6, v$(8 + _i), v1
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 quad_perm:[1,0,3,2]
    v_xor_b32          v6, v$(8 + _i), v2
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 quad_perm:[2,3,0,1]
    v_xor_b32          v6, v$(8 + _i), v3
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 row_xmask:4
    v_xor_b32          v6, v$(8 + _i), v4
    v_add_f32_dpp      v$(8 + _i), v$(8 + _i), v6 row_xmask:8
    v_permlanex16_b32  v6, v$(8 + _i), \p_lo, \p_hi
    v_xor_b32          v7, v$(8 + _i), v5
    v_add_f32          v$(8 + _i), v6, v7
    .endfor
.endm

; Cross-register butterfly stage of stride `stride` over n_regs vectors starting at v8
.macro FWHT_XREG_STAGE n_regs, stride
    .set _ng, \n_regs / (2 * \stride)
    .for _g, 0, $(_ng)
      .for _j, 0, \stride
        .set _a, 8 + _g * 2 * \stride + _j
        .set _b, _a + \stride
    v_add_f32          v6, v$(_a), v$(_b)
    v_sub_f32          v$(_b), v$(_a), v$(_b)
    v_mov_b32          v$(_a), v6
      .endfor
    .endfor
.endm

.macro FWHT_XREG_ALL n_regs
  .if \n_regs >= 2
    FWHT_XREG_STAGE    \n_regs, 1
  .endif
  .if \n_regs >= 4
    FWHT_XREG_STAGE    \n_regs, 2
  .endif
  .if \n_regs >= 8
    FWHT_XREG_STAGE    \n_regs, 4
  .endif
  .if \n_regs >= 16
    FWHT_XREG_STAGE    \n_regs, 8
  .endif
.endm
