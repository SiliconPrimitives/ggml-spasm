; Shared prologue, accumulator-zero, and epilogue macros for RDNA4 (gfx1201)
; expert-grouped 8-col MUL_MAT_ID *_q8_1_grp8 kernels (1-row/wave and 2-row/wave).
.once

.macro MMI_GRP8_PROLOGUE has_row1=1, lds_bytes=0
.include "arch/ops.inc"
.wg_dims 2
.if $(\lds_bytes) > 0
.lds $(\lds_bytes)
.endif

    s_load_b512        s[16:31], s[0:1], 0x0  $(ARCH_SCOPE_CU)
.if $(\has_row1)
    s_load_b64         s[32:33], s[0:1], 0x40 $(ARCH_SCOPE_CU)
.else
    s_load_b128        s[32:35], s[0:1], 0x40 $(ARCH_SCOPE_CU) ; b_ne1, b_has_slot, ptr_lut
.endif
    ARCH_WAIT_KM       0

.if $(\has_row1)
    s_lshl_b32         s36, $(ARCH_WGID_X), 1       ; row0 = wg_x * 2
    s_cmp_ge_u32       s36, s27
    s_cbranch_scc1     done
    ARCH_S_ADD_U32       s4, s36, 1
    s_cmp_lt_u32       s4, s27
    s_cselect_b32      s37, 1, 0           ; has_row1
.else
    s_mov_b32          s36, $(ARCH_WGID_X)          ; row = wg_x
    s_cmp_ge_u32       s36, s27
    s_cbranch_scc1     done
.endif

    ; Load tile_meta[tile_idx] (64 bytes)
    ARCH_WGID_Y        s4; tile_idx
    s_lshl_b32         s4, s4, 6           ; tile_idx * 64
    ARCH_S_ADD_U32       s24, s24, s4
    ARCH_S_ADDC_U32    s25, s25, 0
    s_load_b64         s[38:39], s[24:25], 0x0 $(ARCH_SCOPE_CU)  ; eid, n_cols
    s_load_b256        s[52:59], s[24:25], 0x8 $(ARCH_SCOPE_CU)  ; packed_st[0..7]
    ARCH_WAIT_KM       0

    ; eid == -1 -> unused tile; eid == -2 -> negative IDs, zero out
    s_cmp_eq_i32       s38, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s39, 0
    s_cbranch_scc1     done
    s_cmp_lt_i32       s38, 0
    s_cbranch_scc1     zero_out

    ; ptr_a0 += row0 * nb01 + eid * nb02
    v_mov_b32          v3, s36
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s16, s16, s4
    ARCH_S_ADDC_U32    s17, s17, s5
    v_mov_b32          v3, s38
    v_mul_lo_u32       v4, v3, s29
    v_mul_hi_u32       v5, v3, s29
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s16, s16, s4
    ARCH_S_ADDC_U32    s17, s17, s5

.if $(\has_row1)
    ; ptr_a1 = ptr_a0 + (has_row1 ? nb01 : 0)
    s_cmp_lg_u32       s37, 0
    s_cselect_b32      s4, s28, 0
    ARCH_S_ADD_U32       s34, s16, s4
    ARCH_S_ADDC_U32    s35, s17, 0
.endif

    ; Precompute qs_ptr[c] (s[60+2c:61+2c]) and ds_ptr[c] (s[76+2c:77+2c]) for c = 0..n_cols-1
    s_lshr_b32         s10, s26, 2         ; ds_col_bytes = K / 4
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     col_ptrs_done
.endif
    s_lshr_b32         s6, s$(52 + _c), 16
    s_and_b32          s7, s$(52 + _c), 0xffff
    v_mov_b32          v3, s6
    v_mul_lo_u32       v4, v3, s32         ; tok * b_ne1
    v_readfirstlane_b32 s8, v4
    s_cmp_eq_u32       s33, 0
    s_cselect_b32      s9, 0, s7
    ARCH_S_ADD_U32       s8, s8, s9          ; b_col
    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s26         ; b_col * K
    v_mul_hi_u32       v5, v3, s26
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s$(60 + 2 * _c), s18, s4
    ARCH_S_ADDC_U32    s$(61 + 2 * _c), s19, s5
    v_mul_lo_u32       v4, v3, s10         ; b_col * (K/4)
    v_mul_hi_u32       v5, v3, s10
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s$(76 + 2 * _c), s20, s4
    ARCH_S_ADDC_U32    s$(77 + 2 * _c), s21, s5
.endr
col_ptrs_done:
.endm

.macro MMI_GRP8_ZERO_ACCS has_row1=1
.if $(\has_row1)
.for _r, 10, 26
    v_mov_b32          v$(_r), 0
.endr
.else
.for _r, 10, 18
    v_mov_b32          v$(_r), 0
.endr
.endif
.endm

.macro MMI_GRP8_EPILOGUE has_row1=1
reduce:
    s_mov_b32          s12, 0x76543210
    s_mov_b32          s13, 0xfedcba98
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     store_out
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) quad_perm:[1,0,3,2]
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) quad_perm:[1,0,3,2]
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) quad_perm:[2,3,0,1]
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) quad_perm:[2,3,0,1]
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) row_xmask:4
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) row_xmask:4
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) row_xmask:8
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) row_xmask:8
.endif
    v_permlanex16_b32  v26, v$(10 + _c), s12, s13
.if $(\has_row1)
    v_permlanex16_b32  v27, v$(18 + _c), s12, s13
.endif
    v_add_f32          v$(10 + _c), v$(10 + _c), v26
.if $(\has_row1)
    v_add_f32          v$(18 + _c), v$(18 + _c), v27
.endif
.endr

store_out:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    s_lshl_b32         s15, s36, 2         ; row0 * 4
    v_mov_b32          v28, 0
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     store_wait
.endif
    s_lshr_b32         s6, s$(52 + _c), 16
    s_and_b32          s7, s$(52 + _c), 0xffff
    ARCH_S_ADD_U32       s8, s22, s15        ; ptr_c + row0 * 4
    ARCH_S_ADDC_U32    s9, s23, 0
    v_mov_b32          v3, s7
    v_mul_lo_u32       v4, v3, s30         ; slot * nb1
    v_mul_hi_u32       v5, v3, s30
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s8, s8, s4
    ARCH_S_ADDC_U32    s9, s9, s5
    v_mov_b32          v3, s6
    v_mul_lo_u32       v4, v3, s31         ; tok * nb2
    v_mul_hi_u32       v5, v3, s31
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    ARCH_S_ADD_U32       s8, s8, s4
    ARCH_S_ADDC_U32    s9, s9, s5
    global_store_b32   v28, v$(10 + _c), s[8:9] offset:0 $(ARCH_SCOPE_CU)
.if $(\has_row1)
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     st_skip_r1_$(_c)
    global_store_b32   v28, v$(18 + _c), s[8:9] offset:4 $(ARCH_SCOPE_CU)
st_skip_r1_$(_c):
.endif
.endr
store_wait:
    ARCH_WAIT_STORE    0
done:
    s_endpgm

zero_out:
    MMI_GRP8_ZERO_ACCS $(\has_row1)
    s_branch           store_out
.endm

.macro MMI_GRP8_LOOP_INIT blk_shift, div_shift, rem_mask, rem_shift=0
    s_lshr_b32         s4,  s26, $(\blk_shift)
    s_lshr_b32         s40, s4,  $(\div_shift)
    s_and_b32          s41, s4,  $(\rem_mask)
.if $(\rem_shift) > 0
    s_lshl_b32         s41, s41, $(\rem_shift)
.endif
    s_mov_b32          s42, 0
    s_cmp_eq_u32       s40, 0
    s_cbranch_scc1     do_tail
.endm

.macro MMI_GRP8_LOOP_END a_step, has_row1=1, qs_v=3, ds_v=4
k_cols_done:
    ARCH_S_ADD_U32       s16, s16, $(\a_step)
    ARCH_S_ADDC_U32    s17, s17, 0
.if $(\has_row1)
    ARCH_S_ADD_U32       s34, s34, $(\a_step)
    ARCH_S_ADDC_U32    s35, s35, 0
.endif
    v_add_nc_u32       v$(\qs_v), 1024, v$(\qs_v)
    v_add_nc_u32       v$(\ds_v), 256, v$(\ds_v)
    ARCH_S_SUB_U32       s40, s40, 1
    s_cmp_lg_u32       s40, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_lg_u32       s42, 0
    s_cbranch_scc1     tail_finished
    s_cmp_eq_u32       s41, 0
    s_cbranch_scc1     tail_finished
    s_mov_b32          s42, 1
    s_mov_b32          s40, 1
    v_cmp_gt_u32       vcc_lo, s41, v0
    s_and_saveexec_b32 s43, vcc_lo
    s_branch           k_loop

tail_finished:
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc1     reduce
    s_mov_b32          exec_lo, s43
.endm

; Build 512B dual-nibble LUT in LDS[0..511] from 16B base LUT at LDS[512..527].
; lut_kind: 1 = IQ4 (iq4_xs / iq4_nl), 2 = FP4 (mxfp4 / nvfp4).
.macro MMI_GRP8_BUILD_LDS_LUT lut_kind, vtmp=10
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s4, vcc_lo
    v_mov_b32          v$(\vtmp), 512
.if $(\lut_kind) == 1
    v_mov_b32          v$(\vtmp + 2), 0xbfad9881
    v_mov_b32          v$(\vtmp + 3), 0xf6eaddcf
    v_mov_b32          v$(\vtmp + 4), 0x26190d01
    v_mov_b32          v$(\vtmp + 5), 0x71594535
.else
    v_mov_b32          v$(\vtmp + 2), 0x03020100
    v_mov_b32          v$(\vtmp + 3), 0x0c080604
    v_mov_b32          v$(\vtmp + 4), 0xfdfeff00
    v_mov_b32          v$(\vtmp + 5), 0xf4f8fafc
.endif
    ds_store_b128      v$(\vtmp), v[$(\vtmp + 2):$(\vtmp + 5)]
    s_mov_b32          exec_lo, s4
    ARCH_WAIT_DS       0
    s_mov_b32          s4, 0
lut_init_loop:
    v_add_nc_u32       v$(\vtmp), s4, v0
    v_and_b32          v$(\vtmp + 1), 15, v$(\vtmp)
    v_add_nc_u32       v$(\vtmp + 1), 512, v$(\vtmp + 1)
    v_lshrrev_b32      v$(\vtmp + 2), 4, v$(\vtmp)
    v_add_nc_u32       v$(\vtmp + 2), 512, v$(\vtmp + 2)
    ds_load_u8         v$(\vtmp + 3), v$(\vtmp + 1)
    ds_load_u8         v$(\vtmp + 4), v$(\vtmp + 2)
    ARCH_WAIT_DS       0
    v_lshl_or_b32      v$(\vtmp + 3), v$(\vtmp + 4), 8, v$(\vtmp + 3)
    v_lshlrev_b32      v$(\vtmp + 5), 1, v$(\vtmp)
    ds_store_b16       v$(\vtmp + 5), v$(\vtmp + 3)
    ARCH_S_ADD_U32       s4, s4, 32
    s_cmp_lt_u32       s4, 256
    s_cbranch_scc1     lut_init_loop
    ARCH_WAIT_DS       0
.endm

; Unpack 4 packed nibble dwords (src_base..+3) via 512B LDS dual-nibble LUT.
; stride_pair=0: dst_lo+_i, dst_hi+_i (iq4_xs, iq4_nl, mxfp4).
; stride_pair=1: pairs interleaved in 2x4 layout (nvfp4).
.macro MMI_GRP8_LDS_LUT_UNPACK4 src_base, dst_lo, dst_hi, stride_pair=0
.for _i, 0, 4
    v_lshlrev_b32      v62, 1, v$(\src_base + _i)
    v_and_b32          v62, s44, v62
    v_lshrrev_b32      v63, 7, v$(\src_base + _i)
    v_and_b32          v63, s44, v63
    v_lshrrev_b32      v64, 15, v$(\src_base + _i)
    v_and_b32          v64, s44, v64
    v_lshrrev_b32      v65, 23, v$(\src_base + _i)
    v_and_b32          v65, s44, v65
    ds_load_u16        v66, v62
    ds_load_u16        v67, v63
    ds_load_u16        v68, v64
    ds_load_u16        v69, v65
    ARCH_WAIT_DS       0
    v_perm_b32         v62, v67, v66, s45
    v_perm_b32         v63, v69, v68, s45
.if $(\stride_pair)
    v_perm_b32         v$(\dst_lo + (_i & 1) + ((_i >> 1) * 4)), v63, v62, s46
    v_perm_b32         v$(\dst_lo + 2 + (_i & 1) + ((_i >> 1) * 4)), v63, v62, s47
.else
    v_perm_b32         v$(\dst_lo + _i), v63, v62, s46
    v_perm_b32         v$(\dst_hi + _i), v63, v62, s47
.endif
.endr
.endm

.macro MMI_GRP8_DOT4_N dst, a_base, x_base, count=8
.for _j, 0, $(\count)
.if _j == 0
    v_dot4_i32_i8      v$(\dst), v$(\a_base), v$(\x_base), 0
.else
    v_dot4_i32_i8      v$(\dst), v$(\a_base + _j), v$(\x_base + _j), v$(\dst)
.endif
.endr
.endm

; Shared 8-col dot loop for 2-row simple-scale formats (iq4_xs, iq4_nl, mxfp4, q8_0).
.macro MMI_GRP8_DOT8_2ROW_SIMPLE
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     k_cols_done
.endif
    global_load_b128   v[26:29], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[30:33], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b32    v34,      v4, s[$(76 + 2 * _c):$(77 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    MMI_GRP8_DOT4_N    62, 38, 26, 8
    MMI_GRP8_DOT4_N    63, 50, 26, 8
    v_cvt_f32_i32      v62, v62
    v_cvt_f32_i32      v63, v63
    v_mul_f32          v64, v46, v34
    v_mul_f32          v65, v58, v34
    v_fma_f32          v$(10 + _c), v62, v64, v$(10 + _c)
    v_fma_f32          v$(18 + _c), v63, v65, v$(18 + _c)
.endr
.endm

; Shared 8-col dot loop for 2-row Q4_0 (shift_bits=3) and Q5_0 (shift_bits=4).
.macro MMI_GRP8_DOT8_2ROW_SUBSUM shift_bits
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     k_cols_done
.endif
    global_load_b128   v[26:29], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[30:33], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[34:35], v4, s[$(76 + 2 * _c):$(77 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_bfe_i32          v64, v35, 0, 16
    v_bfe_i32          v65, v35, 16, 16
    v_add_nc_u32       v35, v64, v65
    v_lshlrev_b32      v35, $(\shift_bits), v35
    MMI_GRP8_DOT4_N    62, 38, 26, 8
    v_sub_nc_u32       v62, v62, v35
    MMI_GRP8_DOT4_N    63, 50, 26, 8
    v_sub_nc_u32       v63, v63, v35
    v_cvt_f32_i32      v62, v62
    v_cvt_f32_i32      v63, v63
    v_mul_f32          v64, v46, v34
    v_mul_f32          v65, v58, v34
    v_fma_f32          v$(10 + _c), v62, v64, v$(10 + _c)
    v_fma_f32          v$(18 + _c), v63, v65, v$(18 + _c)
.endr
.endm

; Shared 8-col dot loop for 1-row IQ1/IQ2/IQ3 formats.
; two_scales=0: single 8-dword dot (iq2_xxs, iq3_xxs, iq3_s).
; two_scales=1: two 4-dword dots scaled by v34, v35 (iq1_m, iq2_xs, iq2_s).
.macro MMI_GRP8_DOT8_1ROW_IQ two_scales=0
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     k_cols_done
.endif
    global_load_b128   v[36:39], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[40:43], v3, s[$(60 + 2 * _c):$(61 + 2 * _c)] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b32    v44,      v4, s[$(76 + 2 * _c):$(77 + 2 * _c)] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.if $(\two_scales)
    MMI_GRP8_DOT4_N    45, 24, 36, 4
    MMI_GRP8_DOT4_N    46, 28, 40, 4
    v_mul_lo_u32       v45, v45, v34
    v_mul_lo_u32       v46, v46, v35
    v_add_nc_u32       v45, v45, v46
.else
    MMI_GRP8_DOT4_N    45, 24, 36, 8
.endif
    v_cvt_f32_i32      v45, v45
    v_mul_f32          v46, v20, v44
    v_fma_f32          v$(10 + _c), v45, v46, v$(10 + _c)
.endr
.endm

; Apply 4-bit sign nibble in v[sreg] to 4 i8 bytes in v[reg].
.macro MMI_GRP8_IQ_APPLY_SIGNS4 reg, sreg
    v_mul_lo_u32       v37, v$(\sreg), s44
    v_and_b32          v37, s45, v37
    v_mul_lo_u32       v40, s46, v37
    v_xor_b32          v$(\reg), v$(\reg), v40
    v_add_nc_u32       v$(\reg), v$(\reg), v37
.endm

; Unpack 7-bit-with-parity signs from v[src_reg] at bit_off and apply to v[d0], v[d1].
.macro MMI_GRP8_IQ_PARITY_SIGNS src_reg, bit_off, d0, d1
    v_bfe_u32          v36, v$(\src_reg), $(\bit_off), 7
    v_bcnt_u32_b32     v37, v36, 0
    v_and_b32          v37, 1, v37
    v_lshl_or_b32      v36, v37, 7, v36
    v_and_b32          v38, 15, v36
    v_lshrrev_b32      v39, 4, v36
    MMI_GRP8_IQ_APPLY_SIGNS4 $(\d0), 38
    MMI_GRP8_IQ_APPLY_SIGNS4 $(\d1), 39
.endm

; Apply 8x 4-bit sign nibbles from v[src_reg] to v24..v31.
.macro MMI_GRP8_IQ_NIBBLE_SIGNS src_reg
.for _k, 0, 8
    v_bfe_u32          v38, v$(\src_reg), $(_k * 4), 4
    MMI_GRP8_IQ_APPLY_SIGNS4 $(24 + _k), 38
.endr
.endm
