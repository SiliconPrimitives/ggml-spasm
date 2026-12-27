; Shared prologue, loop epilogue, and dequant helpers for RDNA4 (gfx1201) GET_ROWS -> F32 kernels
.once

.macro GET_ROWS_PROLOGUE blk_shift, has_lut=0, use_off=0, lds_lut=0, lds_exec_s=20
    s_load_b128        s[4:7], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    s_load_b128        s[8:11], s[0:1], 0x10 $(ARCH_SCOPE_CU)
    s_load_b64         s[12:13], s[0:1], 0x20 $(ARCH_SCOPE_CU)
  .if \has_lut
    s_load_b64         s[14:15], s[0:1], 0x38 $(ARCH_SCOPE_CU)
  .endif
    ARCH_WAIT_KM       0
  .if \lds_lut > 0
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s$(\lds_exec_s), vcc_lo
    v_mov_b32          v16, 0
    .if \lds_lut == 1
    v_mov_b32          v20, 0xbfad9881
    v_mov_b32          v21, 0xf6eaddcf
    v_mov_b32          v22, 0x26190d01
    v_mov_b32          v23, 0x71594535
    .else
    v_mov_b32          v20, 0x03020100
    v_mov_b32          v21, 0x0c080604
    v_mov_b32          v22, 0xfdfeff00
    v_mov_b32          v23, 0xf4f8fafc
    .endif
    ds_store_b128      v16, v[20:23]
    s_mov_b32          exec_lo, s$(\lds_exec_s)
    ARCH_WAIT_DS       0
  .endif
  .if \has_lut
    s_mul_i32          s16, $(ARCH_WGID_X), s13
    v_mov_b32          v1, s16
    global_load_b32    v2, v1, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_mul_lo_u32       v3, v2, s11
    v_mul_hi_u32       v4, v2, s11
    v_readfirstlane_b32 s16, v3
    v_readfirstlane_b32 s17, v4
    ARCH_S_ADD_U32       s4, s4, s16
    ARCH_S_ADDC_U32    s5, s5, s17
    v_mov_b32          v5, $(ARCH_WGID_X)
    v_mul_lo_u32       v3, v5, s12
    v_mul_hi_u32       v4, v5, s12
    v_readfirstlane_b32 s16, v3
    v_readfirstlane_b32 s17, v4
    ARCH_S_ADD_U32       s8, s8, s16
    ARCH_S_ADDC_U32    s9, s9, s17
    s_lshr_b32         s10, s10, \blk_shift
    s_mov_b32          s18, 0
    s_mov_b32          s19, 0
    s_mov_b32          s20, 0
    s_mov_b32          s21, 0x00204081
    s_mov_b32          s22, 0x01010101
    s_mov_b32          s23, 0xff
    v_lshrrev_b32      v1, 2, v0
    v_and_b32          v2, 3, v0
    v_lshlrev_b32      v3, 5, v0
  .else
    s_mul_i32          s14, $(ARCH_WGID_X), s13
    v_mov_b32          v1, s14
    global_load_b32    v2, v1, s[6:7] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_mul_lo_u32       v3, v2, s11
    v_mul_hi_u32       v4, v2, s11
    v_readfirstlane_b32 s15, v3
    v_readfirstlane_b32 s16, v4
    ARCH_S_ADD_U32       s4, s4, s15
    ARCH_S_ADDC_U32    s5, s5, s16
    v_mov_b32          v5, $(ARCH_WGID_X)
    v_mul_lo_u32       v3, v5, s12
    v_mul_hi_u32       v4, v5, s12
    v_readfirstlane_b32 s15, v3
    v_readfirstlane_b32 s16, v4
    ARCH_S_ADD_U32       s8, s8, s15
    ARCH_S_ADDC_U32    s9, s9, s16
    s_lshr_b32         s10, s10, \blk_shift
    s_mov_b32          s17, 0
    .if \use_off
    s_mov_b32          s18, 0
    s_mov_b32          s19, 0
    .endif
  .endif
.endm

.macro GET_ROWS_EPILOGUE_PTR src_step, dst_step
    ARCH_S_ADD_U32       s4, s4, \src_step
    ARCH_S_ADDC_U32    s5, s5, 0
    ARCH_S_ADD_U32       s8, s8, \dst_step
    ARCH_S_ADDC_U32    s9, s9, 0
    ARCH_S_ADD_U32       s17, s17, 1
    s_cmp_lt_u32       s17, s10
    s_cbranch_scc1     blk_loop
    ARCH_WAIT_STORE    0
    s_endpgm
.endm

.macro GET_ROWS_EPILOGUE_OFF src_step, dst_step, has_lut=0
  .if \has_lut
    ARCH_S_ADD_U32       s19, s19, \src_step
    ARCH_S_ADD_U32       s20, s20, \dst_step
    ARCH_S_ADD_U32       s18, s18, 1
    s_cmp_lt_u32       s18, s10
  .else
    ARCH_S_ADD_U32       s18, s18, \src_step
    ARCH_S_ADD_U32       s19, s19, \dst_step
    ARCH_S_ADD_U32       s17, s17, 1
    s_cmp_lt_u32       s17, s10
  .endif
    s_cbranch_scc1     blk_loop
    ARCH_WAIT_STORE    0
    s_endpgm
.endm

; Shared sign-application + 8x i8->f32 store for LUT-based IQ1/IQ2/IQ3 GET_ROWS kernels.
.macro GET_ROWS_IQ_STORE_I8X8 has_signs=0, has_delta=0
  .if \has_signs
    .for _w, 0, 2
    v_mul_lo_u32       v30, v$(18 + _w), s21
    v_and_b32          v30, s22, v30
    v_mul_lo_u32       v31, s23, v30
    v_xor_b32          v$(16 + _w), v$(16 + _w), v31
    v_add_nc_u32       v$(16 + _w), v$(16 + _w), v30
    .endr
  .endif
    v_add_nc_u32       v8, s20, v3
    .for _w, 0, 2
      .for _b, 0, 4
    v_bfe_i32          v$(20 + _b), v$(16 + _w), $(_b * 8), 8
    v_cvt_f32_i32      v$(20 + _b), v$(20 + _b)
        .if \has_delta
    v_add_f32          v$(20 + _b), v$(20 + _b), v18
        .endif
    v_mul_f32          v$(20 + _b), v$(20 + _b), v12
      .endr
    global_store_b128  v8, v[20:23], s[8:9] offset:$(_w * 16) $(ARCH_SCOPE_CU)
    .endr
.endm

; Shared 8-subblock dequant+store for Q4_K (is_q5=0) and Q5_K (is_q5=1) GET_ROWS.
.macro GET_ROWS_K45_SUBBLOCKS is_q5=0
    .for _j, 0, 8
      .if _j < 4
        .if _j == 0
    s_and_b32          s24, s21, 63
    s_and_b32          s25, s22, 63
        .else
    s_lshr_b32         s24, s21, $(_j * 8)
    s_and_b32          s24, s24, 63
    s_lshr_b32         s25, s22, $(_j * 8)
    s_and_b32          s25, s25, 63
        .endif
      .else
        .set _j4, (_j - 4)
        .if _j4 == 0
    s_and_b32          s24, s23, 15
        .else
    s_lshr_b32         s24, s23, $(_j4 * 8)
    s_and_b32          s24, s24, 15
        .endif
    s_lshr_b32         s26, s21, $(6 + _j4 * 8)
    s_and_b32          s26, s26, 3
    s_lshl_b32         s26, s26, 4
    s_or_b32           s24, s24, s26
    s_lshr_b32         s25, s23, $(4 + _j4 * 8)
    s_and_b32          s25, s25, 15
    s_lshr_b32         s26, s22, $(6 + _j4 * 8)
    s_and_b32          s26, s26, 3
    s_lshl_b32         s26, s26, 4
    s_or_b32           s25, s25, s26
      .endif
    v_cvt_f32_u32      v16, s24
    v_cvt_f32_u32      v17, s25
    v_mul_f32          v16, v14, v16
    v_mul_f32          v17, v15, v17
      .if (_j & 1) == 0
    v_and_b32          v10, 15, v$(6 + (_j >> 1))
      .else
    v_lshrrev_b32      v10, 4, v$(6 + (_j >> 1))
      .endif
      .if \is_q5
        .if _j == 0
    v_and_b32          v13, 1, v11
        .else
    v_bfe_u32          v13, v11, $(_j), 1
        .endif
    v_lshlrev_b32      v13, 4, v13
    v_or_b32           v10, v10, v13
      .endif
    v_cvt_f32_u32      v10, v10
    v_mul_f32          v10, v10, v16
    v_sub_f32          v10, v10, v17
    global_store_b32   v12, v10, s[8:9] offset:$(_j * 128) $(ARCH_SCOPE_CU)
    .endr
.endm
