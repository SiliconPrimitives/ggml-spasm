; Shared helper macros for RDNA 3.5 (gfx1150) 1-Wave64/WG GQA FlashAttention Decode kernels
; Used by fa_k8v4_k4v4_rdna35_gqa_vec.inc and fa_f16_q8_rdna35_gqa_vec.inc.

; Helper: fast u32 quotient (num / den -> dst)
.macro udiv_s dst, num, den, lbl
    v_cvt_f32_u32      v2, \num
    v_cvt_f32_u32      v3, \den
    v_rcp_f32          v3, v3
    v_mul_f32          v2, v2, v3
    v_cvt_u32_f32      v2, v2
    v_readfirstlane_b32 \dst, v2
    s_mul_i32          s76, \dst, \den
    s_cmp_lt_u32       \num, s76
    s_cbranch_scc0     \lbl()_ok1
    ARCH_S_SUB_U32          \dst, \dst, 1
    ARCH_S_SUB_U32          s76, s76, \den
\lbl()_ok1:
    ARCH_S_SUB_U32          s77, \num, s76
    s_cmp_ge_u32       s77, \den
    s_cbranch_scc0     \lbl()_done
    ARCH_S_ADD_U32          \dst, \dst, 1
\lbl()_done:
.endm

; Helper: 64-bit pointer += s_idx * s_stride
.macro ptr_add_mul plo, phi, idx, stride
    s_mul_i32          s76, \idx, \stride
    s_mul_hi_u32       s77, \idx, \stride
    ARCH_S_ADD_U32          \plo, \plo, s76
    ARCH_S_ADDC_U32         \phi, \phi, s77
.endm

; Helper: online-softmax merge of peer (v[BUF_A+1], v[BUF_A+2], v[BUF_A+4..BUF_A+11]) into head h
.macro fa_merge_head_t h, mt0
    ARCH_V_MAX_F32          v$(\mt0), v$(ML_BASE+2*\h), v$(BUF_A+1)
    v_sub_f32          v$(\mt0+1), v$(ML_BASE+2*\h), v$(\mt0)
    v_mul_f32          v$(\mt0+1), s70, v$(\mt0+1)
    v_exp_f32          v$(\mt0+1), v$(\mt0+1)
    v_sub_f32          v$(\mt0+2), v$(BUF_A+1), v$(\mt0)
    v_mul_f32          v$(\mt0+2), s70, v$(\mt0+2)
    v_exp_f32          v$(\mt0+2), v$(\mt0+2)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*\h+1)
    v_cndmask_b32      v$(\mt0+1), 0, v$(\mt0+1), vcc
    v_cmp_lt_f32       vcc, 0, v$(BUF_A+2)
    v_cndmask_b32      v$(\mt0+2), 0, v$(\mt0+2), vcc
    v_mov_b32          v$(ML_BASE+2*\h), v$(\mt0)
    v_mul_f32          v$(ML_BASE+2*\h+1), v$(ML_BASE+2*\h+1), v$(\mt0+1)
    v_fma_f32          v$(ML_BASE+2*\h+1), v$(BUF_A+2), v$(\mt0+2), v$(ML_BASE+2*\h+1)
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*\h+j), v$(O_BASE+8*\h+j), v$(\mt0+1)
    v_fma_f32          v$(O_BASE+8*\h+j), v$(BUF_A+4+j), v$(\mt0+2), v$(O_BASE+8*\h+j)
.endfor
.endm

; Helper: merge split lanes across 16-lane/32-lane groups for D=128 or D=256
.macro fa_merge_lanes dim, mt0
.if \dim == 128
    v_xor_b32          v$(BUF_A), 16, v$(LANE_ID)
    v_lshlrev_b32      v$(BUF_A), 2, v$(BUF_A)
.for h, 0, $(GQA)
    ds_bpermute_b32    v$(BUF_A+1), v$(BUF_A), v$(ML_BASE+2*h)
    ds_bpermute_b32    v$(BUF_A+2), v$(BUF_A), v$(ML_BASE+2*h+1)
.for j, 0, 8
    ds_bpermute_b32    v$(BUF_A+4+j), v$(BUF_A), v$(O_BASE+8*h+j)
.endfor
    ARCH_WAIT_DS       0
    fa_merge_head_t    $(h), \mt0
.endfor
.endif
    s_mov_b32          s78, 0xffff
    s_mov_b32          s79, 0xffffffff
    s_cmp_eq_u32       s16, 256
    s_cselect_b32      s78, s79, s78
    v_and_b32          v$(BUF_A), 31, v$(LANE_ID)
    v_mul_lo_u32       v$(BUF_A), 48, v$(BUF_A)
.for h, 0, $(GQA)
    s_mov_b32          exec_lo, 0
    s_mov_b32          exec_hi, s78
    ds_store_b64       v$(BUF_A), v[$(ML_BASE+2*h):$(ML_BASE+2*h+1)] offset:0
    ds_store_b128      v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)] offset:16
    ds_store_b128      v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)] offset:32
    ARCH_WAIT_DS       0
    s_mov_b32          exec_lo, s78
    s_mov_b32          exec_hi, 0
    ds_load_b64        v[$(BUF_A+1):$(BUF_A+2)], v$(BUF_A) offset:0
    ds_load_b128       v[$(BUF_A+4):$(BUF_A+7)], v$(BUF_A) offset:16
    ds_load_b128       v[$(BUF_A+8):$(BUF_A+11)], v$(BUF_A) offset:32
    ARCH_WAIT_DS       0
    fa_merge_head_t    $(h), \mt0
.endfor
    s_mov_b64          exec, -1
    s_branch           out_store
.endm

; Helper: split range [s64, s65], head/batch divs, Q/K/V/mask/dst pointer setup
;   div_kv2  : 1 if ik2/iv2 computed via udiv (q_group*8 mode), 0 if s49 is ik2
;   mask_cond: 1 if mask ptr offset guarded by flags&1 (WGX_MODE==2), 0 otherwise
.macro fa_prolog_ptrs div_kv2, mask_cond=0
    ; [ik_start -> s64, ik_end -> s65]
    s_mov_b32          s64, 0
    s_mov_b32          s65, s19
    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     split_range_done
    s_mul_i32          s64, s51, s61
    s_min_u32          s64, s64, s19
    ARCH_S_ADD_U32          s65, s64, s61
    s_min_u32          s65, s65, s19
split_range_done:

.if \div_kv2
    udiv_s s52, s53, s21, ik2
    udiv_s s56, s53, s22, iv2
.endif
    udiv_s s54, s50, s23, ik3
    udiv_s s55, s50, s24, iv3
    v_cvt_f32_u32      v2, s50
    v_cvt_f32_u32      v3, s26
    v_rcp_f32          v3, v3
    v_mul_f32          v2, v2, v3
    v_cvt_u32_f32      v2, v2
    v_readfirstlane_b32 s76, v2
    s_mul_i32          s77, s76, s26
    s_cmp_lt_u32       s50, s77
    s_cbranch_scc0     im3_ok1
    ARCH_S_SUB_U32          s77, s77, s26
im3_ok1:
    ARCH_S_SUB_U32          s57, s50, s77
    s_cmp_ge_u32       s57, s26
    s_cbranch_scc0     im3_done
    ARCH_S_SUB_U32          s57, s57, s26
im3_done:

    ptr_add_mul s4, s5, s53, s34
    ptr_add_mul s4, s5, s50, s35
    ptr_add_mul s6, s7, s64, s36
.if \div_kv2
    ptr_add_mul s6, s7, s52, s37
.else
    ptr_add_mul s6, s7, s49, s37
.endif
    ptr_add_mul s6, s7, s54, s38
    ptr_add_mul s8, s9, s64, s39
.if \div_kv2
    ptr_add_mul s8, s9, s56, s40
.else
    ptr_add_mul s8, s9, s49, s40
.endif
    ptr_add_mul s8, s9, s55, s41
.if \mask_cond
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     mask_ptr_done
    ptr_add_mul s10, s11, s57, s44
    s_lshl_b32         s76, s64, 1
    ARCH_S_ADD_U32          s10, s10, s76
    ARCH_S_ADDC_U32         s11, s11, 0
mask_ptr_done:
.else
    s_lshl_b32         s76, s64, 1
    s_lshr_b32         s77, s64, 31
    ARCH_S_ADD_U32          s10, s10, s76
    ARCH_S_ADDC_U32         s11, s11, s77
    ptr_add_mul s10, s11, s57, s44
.endif
    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     dst_ptr_nosplit
    s_mul_i32          s76, s50, s20
    ARCH_S_ADD_U32          s76, s76, s53
    s_mul_i32          s76, s76, s60
    ARCH_S_ADD_U32          s76, s76, s51
    s_mul_i32          s78, s76, s62
    s_mul_hi_u32       s79, s76, s62
    ARCH_S_ADD_U32          s14, s14, s78
    ARCH_S_ADDC_U32         s15, s15, s79
    s_mul_i32          s58, s60, s62
    s_branch           dst_ptr_done
dst_ptr_nosplit:
    ptr_add_mul s14, s15, s53, s45
    ptr_add_mul s14, s15, s50, s47
    s_mov_b32          s58, s45
dst_ptr_done:
.endm
