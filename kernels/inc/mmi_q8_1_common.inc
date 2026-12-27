; Shared prologue, 4-row pointer advance, masked K-tail, wave32 DPP reduction,
; and output store / zero_out epilogue macros for RDNA 4 (gfx1201) 4-row/wave
; MUL_MAT (is_mmi=0) and MUL_MAT_ID (is_mmi=1) *_q8_1 decode kernels.
.once

.macro MMI_Q8_1_PROLOGUE is_mmi=1, has_lut=0, lds_bytes=0, is_4wave=0
.include "arch/ops.inc"
.wg_dims 3
.if \lds_bytes > 0
.lds \lds_bytes
.endif

    ARCH_WGID_YZ       s11, s12
    s_load_b512        s[16:31], s[0:1], 0x0  $(ARCH_SCOPE_CU)
.if \is_mmi
    s_load_b128        s[40:43], s[0:1], 0x40 $(ARCH_SCOPE_CU)
.if \has_lut
    s_load_b64         s[50:51], s[0:1], 0x60 $(ARCH_SCOPE_CU)
.endif
.else
.if \has_lut
    s_load_b64         s[50:51], s[0:1], 0x40 $(ARCH_SCOPE_CU)
.endif
.endif
    ARCH_WAIT_KM       0

.if \is_4wave
    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s48, v1
    v_and_b32          v0, 31, v0
    s_lshl_b32         s4, $(ARCH_WGID_X), 4
    s_lshl_b32         s14, s48, 2
    ARCH_S_ADD_U32       s4, s4, s14
.else
    s_lshl_b32         s4, $(ARCH_WGID_X), 2
.endif
    s_cmp_ge_u32       s4, s30
    s_cbranch_scc1     done
    ARCH_S_SUB_U32       s5, s30, s4
    s_mov_b32          s49, s5


.if \is_mmi
    ; expert_id = *(i32*)(ptr_ids + e * ids_nb0 + t * ids_nb1)
    v_mov_b32          v3, s11
    v_mul_lo_u32       v4, v3, s29
    v_mul_hi_u32       v5, v3, s29
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s40, s40, s14
    ARCH_S_ADDC_U32    s41, s41, s15

    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s42
    v_mul_hi_u32       v5, v3, s42
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s40, s40, s14
    ARCH_S_ADDC_U32    s41, s41, s15

    s_load_b32         s13, s[40:41], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    s_cmp_lt_i32       s13, 0
    s_cbranch_scc1     zero_out
.else
    ; GQA broadcast head_a = (s29 == 0) ? head : mul_hi(head, s29)
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s12
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s13, v4
head_a_done:
.endif

    ; ptr_a0 += row0 * nb01 + expert_id * nb02
    v_mov_b32          v3, s4
    v_mul_lo_u32       v4, v3, s25
    v_mul_hi_u32       v5, v3, s25
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s16, s16, s14
    ARCH_S_ADDC_U32    s17, s17, s15
    v_mov_b32          v3, s13
    v_mul_lo_u32       v4, v3, s26
    v_mul_hi_u32       v5, v3, s26
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s16, s16, s14
    ARCH_S_ADDC_U32    s17, s17, s15

    ; Clamped ptr_a1..ptr_a3
    s_cmp_ge_u32       s5, 2
    s_cselect_b32      s14, s25, 0
    ARCH_S_ADD_U32       s6, s16, s14
    ARCH_S_ADDC_U32    s7, s17, 0
    s_cmp_ge_u32       s5, 3
    s_cselect_b32      s14, s25, 0
    ARCH_S_ADD_U32       s44, s6, s14
    ARCH_S_ADDC_U32    s45, s7, 0
    s_cmp_ge_u32       s5, 4
    s_cselect_b32      s14, s25, 0
    ARCH_S_ADD_U32       s46, s44, s14
    ARCH_S_ADDC_U32    s47, s45, 0

    ; Q8_1 column index s8
    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s31
    v_readfirstlane_b32 s8, v4
.if \is_mmi
    s_cmp_eq_u32       s43, 0
    s_cbranch_scc1     q8_col_done
    ARCH_S_ADD_U32       s8, s8, s11
q8_col_done:
.else
    ARCH_S_ADD_U32       s8, s8, s11
.endif
    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s24
    v_mul_hi_u32       v5, v3, s24
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s18, s18, s14
    ARCH_S_ADDC_U32    s19, s19, s15
    s_lshr_b32         s9, s24, 2
    v_mul_lo_u32       v4, v3, s9
    v_mul_hi_u32       v5, v3, s9
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s20, s20, s14
    ARCH_S_ADDC_U32    s21, s21, s15

    ; ptr_c += e * nb1 + t * nb2 + row0 * 4
    v_mov_b32          v3, s11
    v_mul_lo_u32       v4, v3, s27
    v_mul_hi_u32       v5, v3, s27
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    s_lshl_b32         s14, s4, 2
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, 0
.endm

; Build 512B dual-nibble LUT in LDS[0..511] from 16B base LUT at LDS[512..527].
.macro MMI_Q8_1_LDS_LUT_BUILD w0, w1, w2, w3
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    v_mov_b32          v16, 512
    v_mov_b32          v20, \w0
    v_mov_b32          v21, \w1
    v_mov_b32          v22, \w2
    v_mov_b32          v23, \w3
    ds_store_b128      v16, v[20:23]
    s_mov_b32          exec_lo, s14
    ARCH_WAIT_DS       0
    s_mov_b32          s14, 0
lut_init_loop:
    v_add_nc_u32       v16, s14, v0
    v_and_b32          v17, 15, v16
    v_add_nc_u32       v17, 512, v17
    v_lshrrev_b32      v18, 4, v16
    v_add_nc_u32       v18, 512, v18
    ds_load_u8         v19, v17
    ds_load_u8         v20, v18
    ARCH_WAIT_DS       0
    v_lshl_or_b32      v19, v20, 8, v19
    v_lshlrev_b32      v21, 1, v16
    ds_store_b16       v21, v19
    ARCH_S_ADD_U32       s14, s14, 32
    s_cmp_lt_u32       s14, 256
    s_cbranch_scc1     lut_init_loop
    ARCH_WAIT_DS       0
.endm

; Lookup 4 dual-nibble bytes from LDS LUT, permute into lo/hi i8x4, and dot into v40.
.macro MMI_Q8_1_LDS_LUT_DOT qreg, x_lo, x_hi, is_first=0
    v_lshlrev_b32      v41, 1, \qreg
    v_and_b32          v41, s37, v41
    v_lshrrev_b32      v42, 7, \qreg
    v_and_b32          v42, s37, v42
    v_lshrrev_b32      v43, 15, \qreg
    v_and_b32          v43, s37, v43
    v_lshrrev_b32      v44, 23, \qreg
    v_and_b32          v44, s37, v44
    ds_load_u16        v45, v41
    ds_load_u16        v46, v42
    ds_load_u16        v47, v43
    ds_load_u16        v48, v44
    ARCH_WAIT_DS       0
    v_perm_b32         v41, v46, v45, s38
    v_perm_b32         v42, v48, v47, s38
    v_perm_b32         v43, v42, v41, s39
    v_perm_b32         v44, v42, v41, s48
.if \is_first
    v_dot4_i32_i8      v40, v43, \x_lo, 0
.else
    v_dot4_i32_i8      v40, v43, \x_lo, v40
.endif
    v_dot4_i32_i8      v40, v44, \x_hi, v40
.endm

; Advance the 4 row weight pointers (s[16:17], s[6:7], s[44:45], s[46:47]) + Q8_1 X/ds pointers
; and decrement loop counter s33.
.macro MMI_Q8_1_LOOP_ADV stride_a, stride_x=1024, stride_ds=256
    ARCH_S_ADD_U32       s16, s16, \stride_a
    ARCH_S_ADDC_U32    s17, s17, 0
    ARCH_S_ADD_U32       s6,  s6,  \stride_a
    ARCH_S_ADDC_U32    s7,  s7,  0
    ARCH_S_ADD_U32       s44, s44, \stride_a
    ARCH_S_ADDC_U32    s45, s45, 0
    ARCH_S_ADD_U32       s46, s46, \stride_a
    ARCH_S_ADDC_U32    s47, s47, 0
    ARCH_S_ADD_U32       s18, s18, \stride_x
    ARCH_S_ADDC_U32    s19, s19, 0
    ARCH_S_ADD_U32       s20, s20, \stride_ds
    ARCH_S_ADDC_U32    s21, s21, 0
    ARCH_S_SUB_U32       s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop
.endm

; Masked K-tail handling after k_loop (emits do_tail: and tail_finished:).
.macro MMI_Q8_1_TAIL rem_s=34, flag_s=35, save_s=36, short_form=0
do_tail:
.if \short_form
    s_cmp_eq_u32       s$(\rem_s), 0
    s_cbranch_scc1     reduce
    s_mov_b32          s$(\flag_s), 1
    v_cmp_gt_u32       vcc_lo, s$(\rem_s), v0
    s_and_saveexec_b32 s$(\save_s), vcc_lo
    s_branch           k_loop

tail_finished:
    s_mov_b32          exec_lo, s$(\save_s)
.else
    s_cmp_lg_u32       s$(\flag_s), 0
    s_cbranch_scc1     tail_finished
    s_cmp_eq_u32       s$(\rem_s), 0
    s_cbranch_scc1     tail_finished
    s_mov_b32          s$(\flag_s), 1
    s_mov_b32          s33, 1
    v_cmp_gt_u32       vcc_lo, s$(\rem_s), v0
    s_and_saveexec_b32 s$(\save_s), vcc_lo
    s_branch           k_loop

tail_finished:
    s_cmp_eq_u32       s$(\flag_s), 0
    s_cbranch_scc1     reduce
    s_mov_b32          exec_lo, s$(\save_s)
.endif
.endm

; Wave32 4-row DPP + permlanex16 reduction, lane-0 store (with optional fused ADD_ID bias),
; and negative-expert zero_out path (when is_mmi=1).
.macro MMI_Q8_1_EPILOGUE is_mmi=1, a0=6, a1=7, a2=8, a3=9, tmp0=40, use_dual=0, has_bias=0, emit_reduce_label=1
.if \emit_reduce_label
reduce:
.endif
    s_mov_b32          s40, 0x76543210
    s_mov_b32          s41, 0xfedcba98
    v_add_f32_dpp      v$(\a0), v$(\a0), v$(\a0) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(\a1), v$(\a1), v$(\a1) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(\a2), v$(\a2), v$(\a2) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(\a3), v$(\a3), v$(\a3) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(\a0), v$(\a0), v$(\a0) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(\a1), v$(\a1), v$(\a1) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(\a2), v$(\a2), v$(\a2) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(\a3), v$(\a3), v$(\a3) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(\a0), v$(\a0), v$(\a0) row_xmask:4
    v_add_f32_dpp      v$(\a1), v$(\a1), v$(\a1) row_xmask:4
    v_add_f32_dpp      v$(\a2), v$(\a2), v$(\a2) row_xmask:4
    v_add_f32_dpp      v$(\a3), v$(\a3), v$(\a3) row_xmask:4
    v_add_f32_dpp      v$(\a0), v$(\a0), v$(\a0) row_xmask:8
    v_add_f32_dpp      v$(\a1), v$(\a1), v$(\a1) row_xmask:8
    v_add_f32_dpp      v$(\a2), v$(\a2), v$(\a2) row_xmask:8
    v_add_f32_dpp      v$(\a3), v$(\a3), v$(\a3) row_xmask:8
    v_permlanex16_b32  v$(\tmp0),     v$(\a0), s40, s41
    v_permlanex16_b32  v$(\tmp0 + 1), v$(\a1), s40, s41
    v_permlanex16_b32  v$(\tmp0 + 2), v$(\a2), s40, s41
    v_permlanex16_b32  v$(\tmp0 + 3), v$(\a3), s40, s41
.if \use_dual
    v_dual_add_f32     v$(\a0), v$(\a0), v$(\tmp0) :: v_dual_add_f32 v$(\a1), v$(\a1), v$(\tmp0 + 1)
    v_dual_add_f32     v$(\a2), v$(\a2), v$(\tmp0 + 2) :: v_dual_add_f32 v$(\a3), v$(\a3), v$(\tmp0 + 3)
.else
    v_add_f32          v$(\a0), v$(\a0), v$(\tmp0)
    v_add_f32          v$(\a1), v$(\a1), v$(\tmp0 + 1)
    v_add_f32          v$(\a2), v$(\a2), v$(\tmp0 + 2)
    v_add_f32          v$(\a3), v$(\a3), v$(\tmp0 + 3)
.endif

.if \has_bias
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v$(\tmp0), 0
    s_load_b128        s[52:55], s[0:1], 0x50 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    s_or_b32           s55, s52, s53
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     store_vals
    v_mov_b32          v$(\tmp0 + 1), s13
    v_mul_lo_u32       v$(\tmp0 + 2), v$(\tmp0 + 1), s54
    v_mul_hi_u32       v$(\tmp0 + 3), v$(\tmp0 + 1), s54
    v_readfirstlane_b32 s14, v$(\tmp0 + 2)
    v_readfirstlane_b32 s15, v$(\tmp0 + 3)
    ARCH_S_ADD_U32       s52, s52, s14
    ARCH_S_ADDC_U32    s53, s53, s15
    s_lshl_b32         s14, s4, 2
    ARCH_S_ADD_U32       s52, s52, s14
    ARCH_S_ADDC_U32    s53, s53, 0
    v_mov_b32          v$(\tmp0 + 2), 0
    v_mov_b32          v$(\tmp0 + 3), 0
    v_mov_b32          v$(\tmp0 + 4), 0
    global_load_b32    v$(\tmp0 + 1), v$(\tmp0), s[52:53] offset:0  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     bias_wait
    global_load_b32    v$(\tmp0 + 2), v$(\tmp0), s[52:53] offset:4  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     bias_wait
    global_load_b32    v$(\tmp0 + 3), v$(\tmp0), s[52:53] offset:8  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     bias_wait
    global_load_b32    v$(\tmp0 + 4), v$(\tmp0), s[52:53] offset:12 $(ARCH_SCOPE_CU)
bias_wait:
    ARCH_WAIT_LOAD     0
    v_add_f32          v$(\a0), v$(\a0), v$(\tmp0 + 1)
    v_add_f32          v$(\a1), v$(\a1), v$(\tmp0 + 2)
    v_add_f32          v$(\a2), v$(\a2), v$(\tmp0 + 3)
    v_add_f32          v$(\a3), v$(\a3), v$(\tmp0 + 4)

store_vals:
    global_store_b32   v$(\tmp0), v$(\a0), s[22:23] offset:0  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     store_wait
    global_store_b32   v$(\tmp0), v$(\a1), s[22:23] offset:4  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     store_wait
    global_store_b32   v$(\tmp0), v$(\a2), s[22:23] offset:8  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     store_wait
    global_store_b32   v$(\tmp0), v$(\a3), s[22:23] offset:12 $(ARCH_SCOPE_CU)
store_wait:
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.else
.if \is_mmi || !\use_dual
store_out:
.endif
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v$(\tmp0), 0
    global_store_b32   v$(\tmp0), v$(\a0), s[22:23] offset:0  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 2
    .if \use_dual
    s_cbranch_scc0     done
    .else
    s_cbranch_scc0     store_wait
    .endif
    global_store_b32   v$(\tmp0), v$(\a1), s[22:23] offset:4  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 3
    .if \use_dual
    s_cbranch_scc0     done
    .else
    s_cbranch_scc0     store_wait
    .endif
    global_store_b32   v$(\tmp0), v$(\a2), s[22:23] offset:8  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s49, 4
    .if \use_dual
    s_cbranch_scc0     done
    .else
    s_cbranch_scc0     store_wait
    .endif
    global_store_b32   v$(\tmp0), v$(\a3), s[22:23] offset:12 $(ARCH_SCOPE_CU)
.if !\use_dual
store_wait:
    ARCH_WAIT_STORE    0
.endif
done:
    s_endpgm
.endif

.if \is_mmi
zero_out:
    v_mov_b32          v3, s11
    v_mul_lo_u32       v4, v3, s27
    v_mul_hi_u32       v5, v3, s27
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, s15
    s_lshl_b32         s14, s4, 2
    ARCH_S_ADD_U32       s22, s22, s14
    ARCH_S_ADDC_U32    s23, s23, 0
    v_mov_b32          v$(\a0), 0
    v_mov_b32          v$(\a1), 0
    v_mov_b32          v$(\a2), 0
    v_mov_b32          v$(\a3), 0
.if \has_bias
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v$(\tmp0), 0
    s_branch           store_vals
.else
    s_branch           store_out
.endif
.endif
.endm
