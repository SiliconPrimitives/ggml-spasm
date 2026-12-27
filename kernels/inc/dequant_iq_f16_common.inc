; Shared prologue, sign application, and F16 pack/store epilogue for
; dequant_iq{1_m,2_xxs,2_xs,2_s,3_xxs,3_s}_f16.spasm.
.once

.macro DEQUANT_IQ_PROLOGUE sb_bytes, has_sign_consts=1, scale_const=0
.include "arch/ops.inc"
.wg_dims 2

    s_load_b256        s[4:11], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    v_mov_b32          v1, $(ARCH_WGID_Y_RAW)
    v_mul_lo_u32       v2, v1, s10
    v_mul_hi_u32       v3, v1, s10
    v_readfirstlane_b32 s12, v2
    v_readfirstlane_b32 s13, v3
    ARCH_S_ADD_U32       s4, s4, s12
    ARCH_S_ADDC_U32    s5, s5, s13
    s_mul_i32          s14, $(ARCH_WGID_X), $(\sb_bytes)
    ARCH_S_ADD_U32       s4, s4, s14
    ARCH_S_ADDC_U32    s5, s5, 0

    v_mul_lo_u32       v2, v1, s11
    v_mul_hi_u32       v3, v1, s11
    v_readfirstlane_b32 s12, v2
    v_readfirstlane_b32 s13, v3
    ARCH_S_ADD_U32       s6, s6, s12
    ARCH_S_ADDC_U32    s7, s7, s13
    s_lshl_b32         s14, $(ARCH_WGID_X), 9
    ARCH_S_ADD_U32       s6, s6, s14
    ARCH_S_ADDC_U32    s7, s7, 0

.if $(\has_sign_consts)
    s_mov_b32          s21, 0x00204081
    s_mov_b32          s22, 0x01010101
    s_mov_b32          s23, 0xff
.endif
.if $(\scale_const) != 0
    s_mov_b32          s24, \scale_const
.endif
    v_lshrrev_b32      v1, 2, v0           ; ib = lane >> 2 (0..7)
    v_and_b32          v2, 3, v0           ; l = lane & 3 (0..3)
    v_lshlrev_b32      v3, 4, v0           ; dst_lane_off = lane * 16
.endm

.macro DEQUANT_IQ_PARITY_SIGNS src_reg
    v_bcnt_u32_b32     v30, \src_reg, 0
    v_and_b32          v30, 1, v30
    v_lshl_or_b32      \src_reg, v30, 7, \src_reg
    v_and_b32          v18, 15, \src_reg
    v_lshrrev_b32      v19, 4, \src_reg
.endm

.macro DEQUANT_IQ_APPLY_SIGNS
    v_mul_lo_u32       v30, v18, s21
    v_and_b32          v30, s22, v30
    v_mul_lo_u32       v31, s23, v30
    v_xor_b32          v16, v16, v31
    v_add_nc_u32       v16, v16, v30
    v_mul_lo_u32       v30, v19, s21
    v_and_b32          v30, s22, v30
    v_mul_lo_u32       v31, s23, v30
    v_xor_b32          v17, v17, v31
    v_add_nc_u32       v17, v17, v30
.endm

.macro DEQUANT_IQ_PACK_STORE has_delta=0
.for _p, 0, 4
    .set _src, 16 + (_p >> 1)
    .set _bit, (_p & 1) * 16
    .set _t0, 20 + _p * 2
    .set _t1, 21 + _p * 2
    v_bfe_i32          v$(_t0), v$(_src), $(_bit), 8
    v_cvt_f32_i32      v$(_t0), v$(_t0)
.if $(\has_delta)
    v_add_f32          v$(_t0), v$(_t0), v18
.endif
    v_mul_f32          v$(_t0), v$(_t0), v12
    v_bfe_i32          v$(_t1), v$(_src), $(_bit + 8), 8
    v_cvt_f32_i32      v$(_t1), v$(_t1)
.if $(\has_delta)
    v_add_f32          v$(_t1), v$(_t1), v18
.endif
    v_mul_f32          v$(_t1), v$(_t1), v12
    v_cvt_pk_rtz_f16_f32 v$(20 + _p), v$(_t0), v$(_t1)
.endr

    global_store_b128  v3, v[20:23], s[6:7] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_STORE    0
    s_endpgm
.endm
