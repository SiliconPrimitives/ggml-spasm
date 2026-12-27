; Shared template for RDNA 3.5 (gfx1150) 1-Wave64/WG GQA-{3,6,8} 2x-Pipelined
; K8V4 (K=Q8_0, V=Q4_0) and K4V4 (K=Q4_0, V=Q4_0) FlashAttention Decode kernels.
;
; Required .equ parameters set by caller before .include:
;   GQA        : 3, 6, or 8 (Q heads per KV load)
;   IS_K4V4    : 0 = K8V4 (K=Q8_0 b96), 1 = K4V4 (K=Q4_0 b64)
;   HAS_D512   : 0 or 1 (emit D=512 path; enabled for GQA=8)
;   HAS_BIAS   : 0 or 1 (emit bias_tbl / bias_idx flags&128 path; enabled for GQA=3)

.ifndef GQA
    .error "fa_k8v4_k4v4_rdna35_gqa_vec.inc: caller must define GQA (3, 6, or 8)"
.endif
.ifndef IS_K4V4
    .error "fa_k8v4_k4v4_rdna35_gqa_vec.inc: caller must define IS_K4V4 (0 or 1)"
.endif
.ifndef HAS_D512
    .error "fa_k8v4_k4v4_rdna35_gqa_vec.inc: caller must define HAS_D512 (0 or 1)"
.endif
.ifndef HAS_BIAS
    .error "fa_k8v4_k4v4_rdna35_gqa_vec.inc: caller must define HAS_BIAS (0 or 1)"
.endif

.arch gfx1150
.wave64
.wg_dims 3
.lds 1536

; Derived VGPR layout
.equ ML_BASE,   $(3 * GQA)
.equ IDX_BASE,  $(5 * GQA)
.equ K_OFF,     $(IDX_BASE + 0)
.equ V_OFF,     $(IDX_BASE + 1)
.equ V_PERM,    $(IDX_BASE + 2)
.if IS_K4V4
.equ D_SHIFT,   $(IDX_BASE + 3)
.equ LANE_ID,   $(IDX_BASE + 4)
.equ M_OFF,     $(IDX_BASE + 5)
.equ BUF_A,     $(IDX_BASE + 6)
.equ BUF_B,     $(BUF_A + 5)
.equ S_BASE,    $(BUF_B + 5)
.equ K_REGS,    2
.else
.equ K_PERM,    $(IDX_BASE + 3)
.equ D_SHIFT,   $(IDX_BASE + 4)
.equ LANE_ID,   $(IDX_BASE + 5)
.equ M_OFF,     $(IDX_BASE + 6)
.equ BUF_A,     $(IDX_BASE + 7)
.equ BUF_B,     $(BUF_A + 6)
.equ S_BASE,    $(BUF_B + 6)
.equ K_REGS,    3
.endif
.equ T0,        $(S_BASE + GQA + 0)
.equ T1,        $(S_BASE + GQA + 1)
.equ T2,        $(S_BASE + GQA + 2)
.equ T3,        $(S_BASE + GQA + 3)
.equ T4,        $(S_BASE + GQA + 4)
.equ T5,        $(S_BASE + GQA + 5)
.equ T6,        $(S_BASE + GQA + 6)
.equ O_BASE,    $(S_BASE + GQA + 7)
.equ Q_LOAD,    $(BUF_A)
.if HAS_BIAS
.equ CALL_S,    104
.else
.equ CALL_S,    92
.endif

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
    s_sub_u32          \dst, \dst, 1
    s_sub_u32          s76, s76, \den
\lbl()_ok1:
    s_sub_u32          s77, \num, s76
    s_cmp_ge_u32       s77, \den
    s_cbranch_scc0     \lbl()_done
    s_add_u32          \dst, \dst, 1
\lbl()_done:
.endm

; Helper: 64-bit pointer += s_idx * s_stride
.macro ptr_add_mul plo, phi, idx, stride
    s_mul_i32          s76, \idx, \stride
    s_mul_hi_u32       s77, \idx, \stride
    s_add_u32          \plo, \plo, s76
    s_addc_u32         \phi, \phi, s77
.endm

; Helper: compute block for one buffered KV slot (A or B) in D=128/256/512
;   dim      : 128, 256, or 512
;   tag      : label prefix (e.g. d128_ba, d128_bb, d128_ea, d128_eb, d128_tb)
;   buf      : BUF_A or BUF_B
;   sm0, sm1 : SMEM mask SGPRs (s88/s89 for A, s90/s91 for B)
;   is_tail  : 1 for tail block (no SMEM mask skip, VMEM mask & VMEM bias), 0 otherwise
.macro fa_compute_slot dim, tag, buf, sm0, sm1, is_tail
.if \is_tail == 0
    s_cmp_eq_u32       s72, 1
    s_cbranch_scc0     \tag()_do_k
    s_waitcnt          lgkmcnt(0)
.if \dim == 128
    s_mov_b32          s76, 0xfc00fc00
    s_xor_b32          s77, \sm0, s76
    s_xor_b32          s78, \sm1, s76
    s_or_b32           s77, s77, s78
    s_cmp_eq_u32       s77, 0
    s_cbranch_scc1     \tag()_skip_all
.elif \dim == 256
    s_mov_b32          s76, 0xfc00fc00
    s_xor_b32          s77, \sm0, s76
    s_cmp_eq_u32       s77, 0
    s_cbranch_scc1     \tag()_skip_all
.else
    s_lshr_b32         s76, \sm0, \sm1
    s_and_b32          s76, s76, 0xffff
    s_cmp_eq_u32       s76, 0xfc00
    s_cbranch_scc1     \tag()_skip_all
.endif
.endif
\tag()_do_k:
.if HAS_BIAS && (\is_tail == 0)
    s_and_b32          s76, s27, 128
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nobi_ld
.if \dim == 128
    s_load_b128        s[100:103], s[94:95], 0x0
    s_add_u32          s94, s94, 16
    s_addc_u32         s95, s95, 0
.else
    s_load_b64         s[100:101], s[94:95], 0x0
    s_add_u32          s94, s94, 8
    s_addc_u32         s95, s95, 0
.endif
\tag()_nobi_ld:
.endif
.if \buf == BUF_A
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_k_dot_a
.else
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_k_dot_b
.endif
    s_cmp_eq_u32       s72, 0
    s_cbranch_scc1     \tag()_nomask
.if \is_tail
    v_cvt_f32_f16      v$(T3), v$(\buf+K_REGS+2)
.for h, 0, $(GQA)
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
.elif \dim == 512
    s_lshr_b32         s76, \sm0, \sm1
    s_and_b32          s76, s76, 0xffff
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nomask
    v_cvt_f32_f16      v$(T3), s76
.for h, 0, $(GQA)
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
.else
    s_cmp_eq_u32       s72, 1
    s_cbranch_scc0     \tag()_vmask
.if \dim == 128
    s_or_b32           s76, \sm0, \sm1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nomask
    v_lshrrev_b32      v$(T4), 4, v$(LANE_ID)
    v_cmp_gt_u32       vcc, 2, v$(T4)
    v_mov_b32          v$(T5), \sm0
    v_cndmask_b32      v$(T3), \sm1, v$(T5), vcc
    v_and_b32          v$(T4), 1, v$(T4)
    v_lshlrev_b32      v$(T4), 4, v$(T4)
    v_lshrrev_b32      v$(T3), v$(T4), v$(T3)
.else
    s_mov_b32          s76, \sm0
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nomask
    v_lshrrev_b32      v$(T4), 5, v$(LANE_ID)
    v_mov_b32          v$(T3), \sm0
    v_lshlrev_b32      v$(T4), 4, v$(T4)
    v_lshrrev_b32      v$(T3), v$(T4), v$(T3)
.endif
    v_cvt_f32_f16      v$(T3), v$(T3)
.for h, 0, $(GQA)
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
    s_branch           \tag()_nomask
\tag()_vmask:
    v_cvt_f32_f16      v$(T3), v$(\buf+K_REGS+2)
.for h, 0, $(GQA)
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
.endif
\tag()_nomask:
.if HAS_BIAS
    s_and_b32          s76, s27, 128
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nobias
.if \is_tail
    v_lshlrev_b32      v$(T3), 1, v$(M_OFF)
    global_load_b32    v$(T3), v$(T3), s[94:95] offset:0
    s_waitcnt          vmcnt(0)
    v_lshlrev_b32      v$(T3), 2, v$(T3)
    v_add_nc_u32       v$(T5), s96, v$(T3)
    v_add_nc_u32       v$(T6), s97, v$(T3)
    s_clause           0x2
    global_load_b32    v$(T4), v$(T3), s[92:93] offset:0
    global_load_b32    v$(T5), v$(T5), s[92:93] offset:0
    global_load_b32    v$(T6), v$(T6), s[92:93] offset:0
    s_waitcnt          vmcnt(0)
    v_add_f32          v$(S_BASE+0), v$(S_BASE+0), v$(T4)
    v_add_f32          v$(S_BASE+1), v$(S_BASE+1), v$(T5)
    v_add_f32          v$(S_BASE+2), v$(S_BASE+2), v$(T6)
.else
    s_waitcnt          lgkmcnt(0)
    s_cmp_eq_u32       s100, s101
    s_cbranch_scc0     \tag()_bi_diff
.if \dim == 128
    s_cmp_eq_u32       s100, s102
    s_cbranch_scc0     \tag()_bi_diff
    s_cmp_eq_u32       s100, s103
    s_cbranch_scc0     \tag()_bi_diff
.endif
    s_cmp_eq_u32       s100, s56
    s_cbranch_scc1     \tag()_bi_hit
    s_mov_b32          s56, s100
    s_lshl_b32         s76, s100, 2
    s_add_u32          s78, s92, s76
    s_addc_u32         s79, s93, 0
    s_load_b32         s59, s[78:79], 0x0
    s_add_u32          s78, s78, s96
    s_addc_u32         s79, s79, 0
    s_load_b32         s68, s[78:79], 0x0
    s_add_u32          s78, s78, s96
    s_addc_u32         s79, s79, 0
    s_load_b32         s69, s[78:79], 0x0
    s_waitcnt          lgkmcnt(0)
\tag()_bi_hit:
    v_add_f32          v$(S_BASE+0), s59, v$(S_BASE+0)
    v_add_f32          v$(S_BASE+1), s68, v$(S_BASE+1)
    v_add_f32          v$(S_BASE+2), s69, v$(S_BASE+2)
    s_branch           \tag()_nobias
\tag()_bi_diff:
.if \dim == 128
    v_lshrrev_b32      v$(T4), 4, v$(LANE_ID)
    v_mov_b32          v$(T5), s101
    v_cmp_eq_u32       vcc, 1, v$(T4)
    v_cndmask_b32      v$(T3), s100, v$(T5), vcc
    v_mov_b32          v$(T5), s102
    v_cmp_eq_u32       vcc, 2, v$(T4)
    v_cndmask_b32      v$(T3), v$(T3), v$(T5), vcc
    v_mov_b32          v$(T5), s103
    v_cmp_eq_u32       vcc, 3, v$(T4)
    v_cndmask_b32      v$(T3), v$(T3), v$(T5), vcc
.else
    v_lshrrev_b32      v$(T4), 5, v$(LANE_ID)
    v_mov_b32          v$(T5), s101
    v_cmp_eq_u32       vcc, 1, v$(T4)
    v_cndmask_b32      v$(T3), s100, v$(T5), vcc
.endif
    v_lshlrev_b32      v$(T3), 2, v$(T3)
    v_add_nc_u32       v$(T5), s96, v$(T3)
    v_add_nc_u32       v$(T6), s97, v$(T3)
    s_clause           0x2
    global_load_b32    v$(T4), v$(T3), s[92:93] offset:0
    global_load_b32    v$(T5), v$(T5), s[92:93] offset:0
    global_load_b32    v$(T6), v$(T6), s[92:93] offset:0
    s_waitcnt          vmcnt(0)
    v_add_f32          v$(S_BASE+0), v$(S_BASE+0), v$(T4)
    v_add_f32          v$(S_BASE+1), v$(S_BASE+1), v$(T5)
    v_add_f32          v$(S_BASE+2), v$(S_BASE+2), v$(T6)
.endif
\tag()_nobias:
.endif
.if \buf == BUF_A
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_sm_v_a
.else
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_sm_v_b
.endif
.if \is_tail == 0
.if HAS_BIAS
    s_branch           \tag()_done
\tag()_skip_all:
.if \dim == 128
    s_add_u32          s94, s94, 16
.else
    s_add_u32          s94, s94, 8
.endif
    s_addc_u32         s95, s95, 0
.else
\tag()_skip_all:
.endif
.endif
\tag()_done:
.endm

; Helper: issue KV + mask prefetch load for D=128/256
.macro fa_issue_kv_load dim, pfx, buf, sm0, sm1, do_wait
    s_clause           0x1
.if IS_K4V4
    global_load_b64    v[$(\buf):$(\buf+1)], v$(K_OFF), s[6:7] offset:0
    global_load_b64    v[$(\buf+2):$(\buf+3)], v$(V_OFF), s[8:9] offset:0
.else
    global_load_b96    v[$(\buf):$(\buf+2)], v$(K_OFF), s[6:7] offset:0
    global_load_b64    v[$(\buf+3):$(\buf+4)], v$(V_OFF), s[8:9] offset:0
.endif
    s_cmp_eq_u32       s72, 0
    s_cbranch_scc1     \pfx()_nm
    s_cmp_eq_u32       s72, 1
    s_cbranch_scc0     \pfx()_vm
.if \dim == 128
    s_load_b64         s[\sm0:\sm1], s[10:11], 0x0
.else
    s_load_b32         s\sm0, s[10:11], 0x0
.endif
    s_add_u32          s10, s10, s83
    s_addc_u32         s11, s11, 0
    s_branch           \pfx()_nm
\pfx()_vm:
    global_load_u16    v$(\buf+K_REGS+2), v$(M_OFF), s[10:11] offset:0
    s_add_u32          s10, s10, s83
    s_addc_u32         s11, s11, 0
\pfx()_nm:
.if \do_wait
    s_cmp_eq_u32       s72, 2
    s_cbranch_scc1     \pfx()_w3
    s_waitcnt          vmcnt(2)
    s_branch           \pfx()_rdy
\pfx()_w3:
    s_waitcnt          vmcnt(3)
\pfx()_rdy:
.endif
    s_add_u32          s6, s6, s84
    s_addc_u32         s7, s7, 0
    s_add_u32          s8, s8, s85
    s_addc_u32         s9, s9, 0
.endm

; Helper: issue KV + mask prefetch load for D=512
.macro fa_issue_kv_load_d512 pfx, buf, sm0, sm1, do_wait
.if IS_K4V4
    global_load_b64    v[$(\buf):$(\buf+1)], v$(K_OFF), s[6:7] offset:0
    s_cmp_eq_u32       s59, 1
    s_cbranch_scc1     \pfx()_keqv
    global_load_b64    v[$(\buf+2):$(\buf+3)], v$(V_OFF), s[8:9] offset:0
\pfx()_keqv:
.else
    s_clause           0x1
    global_load_b96    v[$(\buf):$(\buf+2)], v$(K_OFF), s[6:7] offset:0
    global_load_b64    v[$(\buf+3):$(\buf+4)], v$(V_OFF), s[8:9] offset:0
.endif
    s_cmp_eq_u32       s72, 0
    s_cbranch_scc1     \pfx()_nm
    s_and_b32          s76, s10, 0xfffffffc
    s_mov_b32          s77, s11
    s_and_b32          s\sm1, s10, 2
    s_lshl_b32         s\sm1, s\sm1, 3
    s_load_b32         s\sm0, s[76:77], 0x0
    s_add_u32          s10, s10, 2
    s_addc_u32         s11, s11, 0
\pfx()_nm:
.if \do_wait
.if IS_K4V4
    s_cmp_eq_u32       s59, 1
    s_cbranch_scc1     \pfx()_w1
    s_waitcnt          vmcnt(2)
    s_branch           \pfx()_rdy
\pfx()_w1:
    s_waitcnt          vmcnt(1)
\pfx()_rdy:
.else
    s_waitcnt          vmcnt(2)
.endif
.endif
    s_add_u32          s6, s6, s84
    s_addc_u32         s7, s7, 0
    s_add_u32          s8, s8, s85
    s_addc_u32         s9, s9, 0
.endm

; Helper: online-softmax merge of peer (v[BUF_A+1], v[BUF_A+2], v[BUF_A+4..BUF_A+11]) into head h
.macro fa_merge_head h
    v_max_f32          v$(T3), v$(ML_BASE+2*\h), v$(BUF_A+1)
    v_sub_f32          v$(T4), v$(ML_BASE+2*\h), v$(T3)
    v_mul_f32          v$(T4), s70, v$(T4)
    v_exp_f32          v$(T4), v$(T4)
    v_sub_f32          v$(T5), v$(BUF_A+1), v$(T3)
    v_mul_f32          v$(T5), s70, v$(T5)
    v_exp_f32          v$(T5), v$(T5)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*\h+1)
    v_cndmask_b32      v$(T4), 0, v$(T4), vcc
    v_cmp_lt_f32       vcc, 0, v$(BUF_A+2)
    v_cndmask_b32      v$(T5), 0, v$(T5), vcc
    v_mov_b32          v$(ML_BASE+2*\h), v$(T3)
    v_mul_f32          v$(ML_BASE+2*\h+1), v$(ML_BASE+2*\h+1), v$(T4)
    v_fma_f32          v$(ML_BASE+2*\h+1), v$(BUF_A+2), v$(T5), v$(ML_BASE+2*\h+1)
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*\h+j), v$(O_BASE+8*\h+j), v$(T4)
    v_fma_f32          v$(O_BASE+8*\h+j), v$(BUF_A+4+j), v$(T5), v$(O_BASE+8*\h+j)
.endfor
.endm

; Helper: full D=128 or D=256 section (skip loop + 2x pipeline + epilogues + tail + merge)
.macro fa_emit_dim_section dim, dtag
\dtag()_entry:
    s_cmp_eq_u32       s72, 1
    s_cbranch_scc0     \dtag()_start
\dtag()_skip_loop:
    s_cmp_ge_u32       s67, 2
    s_cbranch_scc0     \dtag()_start
.if \dim == 128
    s_load_b128        s[88:91], s[10:11], 0x0
    s_waitcnt          lgkmcnt(0)
    s_mov_b32          s76, 0xfc00fc00
    s_xor_b32          s88, s88, s76
    s_xor_b32          s89, s89, s76
    s_xor_b32          s90, s90, s76
    s_xor_b32          s91, s91, s76
    s_or_b32           s88, s88, s89
    s_or_b32           s90, s90, s91
    s_or_b32           s88, s88, s90
    s_cmp_eq_u32       s88, 0
    s_cbranch_scc0     \dtag()_start
    s_sub_u32          s67, s67, 2
    s_add_u32          s10, s10, 16
.else
    s_load_b64         s[88:89], s[10:11], 0x0
    s_waitcnt          lgkmcnt(0)
    s_mov_b32          s76, 0xfc00fc00
    s_xor_b32          s88, s88, s76
    s_xor_b32          s89, s89, s76
    s_or_b32           s88, s88, s89
    s_cmp_eq_u32       s88, 0
    s_cbranch_scc0     \dtag()_start
    s_sub_u32          s67, s67, 2
    s_add_u32          s10, s10, 8
.endif
    s_addc_u32         s11, s11, 0
    s_lshl_b32         s76, s84, 1
    s_add_u32          s6, s6, s76
    s_addc_u32         s7, s7, 0
    s_lshl_b32         s77, s85, 1
    s_add_u32          s8, s8, s77
    s_addc_u32         s9, s9, 0
.if HAS_BIAS
.if \dim == 128
    s_add_u32          s94, s94, 32
.else
    s_add_u32          s94, s94, 16
.endif
    s_addc_u32         s95, s95, 0
.endif
    s_branch           \dtag()_skip_loop
\dtag()_start:
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_tail
    fa_issue_kv_load \dim, \dtag()_pro, $(BUF_A), 88, 89, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_epi_a
\dtag()_loop:
    fa_issue_kv_load \dim, \dtag()_la, $(BUF_B), 90, 91, 1
    fa_compute_slot \dim, \dtag()_ba, $(BUF_A), s88, s89, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_epi_b
    fa_issue_kv_load \dim, \dtag()_lb, $(BUF_A), 88, 89, 1
    fa_compute_slot \dim, \dtag()_bb, $(BUF_B), s90, s91, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc0     \dtag()_loop
\dtag()_epi_a:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_ea, $(BUF_A), s88, s89, 0
    s_branch           \dtag()_tail
\dtag()_epi_b:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_eb, $(BUF_B), s90, s91, 0
\dtag()_tail:
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     \dtag()_merge
.if \dim == 128
    v_lshrrev_b32      v$(T3), 4, v$(LANE_ID)
.else
    v_lshrrev_b32      v$(T3), 5, v$(LANE_ID)
.endif
    v_cmp_gt_u32       vcc, s66, v$(T3)
    s_and_saveexec_b64 s[80:81], vcc
    s_clause           0x1
.if IS_K4V4
    global_load_b64    v[$(BUF_B):$(BUF_B+1)], v$(K_OFF), s[6:7] offset:0
    global_load_b64    v[$(BUF_B+2):$(BUF_B+3)], v$(V_OFF), s[8:9] offset:0
.else
    global_load_b96    v[$(BUF_B):$(BUF_B+2)], v$(K_OFF), s[6:7] offset:0
    global_load_b64    v[$(BUF_B+3):$(BUF_B+4)], v$(V_OFF), s[8:9] offset:0
.endif
    s_cmp_eq_u32       s72, 0
    s_cbranch_scc1     \dtag()_t_nm
    global_load_u16    v$(BUF_B+K_REGS+2), v$(M_OFF), s[10:11] offset:0
\dtag()_t_nm:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_tb, $(BUF_B), s90, s91, 1
    s_mov_b64          exec, s[80:81]
\dtag()_merge:
.if \dim == 128
    v_xor_b32          v$(BUF_A), 16, v$(LANE_ID)
    v_lshlrev_b32      v$(BUF_A), 2, v$(BUF_A)
.for h, 0, $(GQA)
    ds_bpermute_b32    v$(BUF_A+1), v$(BUF_A), v$(ML_BASE+2*h)
    ds_bpermute_b32    v$(BUF_A+2), v$(BUF_A), v$(ML_BASE+2*h+1)
.for j, 0, 8
    ds_bpermute_b32    v$(BUF_A+4+j), v$(BUF_A), v$(O_BASE+8*h+j)
.endfor
    s_waitcnt          lgkmcnt(0)
    fa_merge_head $(h)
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
    s_waitcnt          lgkmcnt(0)
    s_mov_b32          exec_lo, s78
    s_mov_b32          exec_hi, 0
    ds_load_b64        v[$(BUF_A+1):$(BUF_A+2)], v$(BUF_A) offset:0
    ds_load_b128       v[$(BUF_A+4):$(BUF_A+7)], v$(BUF_A) offset:16
    ds_load_b128       v[$(BUF_A+8):$(BUF_A+11)], v$(BUF_A) offset:32
    s_waitcnt          lgkmcnt(0)
    fa_merge_head $(h)
.endfor
    s_mov_b64          exec, -1
    s_branch           out_store
.endm

; =============================================================================
; Kernel Entry
; =============================================================================
    s_mov_b32          s50, s4             ; iq3 = wgid_z
    s_mov_b32          s49, s3             ; ik2 or q_group = wgid_y
.if GQA == 3
    s_mov_b32          s48, s2             ; wgid_x
.else
    s_mov_b32          s51, s2             ; wgid_x
.endif

    s_load_b512        s[4:19],  s[0:1], 0x00
    s_load_b512        s[20:35], s[0:1], 0x40
    s_load_b256        s[36:43], s[0:1], 0x80
    s_load_b128        s[44:47], s[0:1], 0xa0
    s_load_b128        s[60:63], s[0:1], 0xb0
.if HAS_BIAS
    s_load_b128        s[92:95], s[0:1], 0xc0  ; ptr_bias_tbl, ptr_bias_idx
    s_load_b128        s[96:99], s[0:1], 0xd0  ; bt_nb1, bt_nb2, bi_nb1, pad2
.endif
    s_waitcnt          lgkmcnt(0)

    v_mov_b32          v$(LANE_ID), v0     ; lane_id

.if GQA == 8
    ; iq2_base = q_group * 8 -> s53
    s_lshl_b32         s53, s49, 3
.elif GQA == 6
    ; iq2_base = ik2 * 6 -> s53
    s_mul_i32          s53, s49, 6
.else
    ; Decode (split_idx -> s51, g_idx -> s52) from wgid_x (s48)
    s_cmp_eq_u32       s21, 6
    s_cbranch_scc0     g_rk3
    s_and_b32          s52, s48, 1
    s_lshr_b32         s51, s48, 1
    s_branch           g_dec_done
g_rk3:
    s_mov_b32          s52, 0
    s_mov_b32          s51, s48
g_dec_done:
    ; iq2_base = ik2 * rk2 + g_idx * 3 -> s53
    s_mul_i32          s53, s49, s21
    s_mul_i32          s76, s52, 3
    s_add_u32          s53, s53, s76
.endif

    ; [ik_start -> s64, ik_end -> s65]
    s_mov_b32          s64, 0
    s_mov_b32          s65, s19
    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     split_range_done
    s_mul_i32          s64, s51, s61
    s_min_u32          s64, s64, s19
    s_add_u32          s65, s64, s61
    s_min_u32          s65, s65, s19
split_range_done:

.if GQA == 8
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
    s_sub_u32          s77, s77, s26
im3_ok1:
    s_sub_u32          s57, s50, s77
    s_cmp_ge_u32       s57, s26
    s_cbranch_scc0     im3_done
    s_sub_u32          s57, s57, s26
im3_done:

    ptr_add_mul s4, s5, s53, s34
    ptr_add_mul s4, s5, s50, s35
    ptr_add_mul s6, s7, s64, s36
.if GQA == 8
    ptr_add_mul s6, s7, s52, s37
.else
    ptr_add_mul s6, s7, s49, s37
.endif
    ptr_add_mul s6, s7, s54, s38
    ptr_add_mul s8, s9, s64, s39
.if GQA == 8
    ptr_add_mul s8, s9, s56, s40
.else
    ptr_add_mul s8, s9, s49, s40
.endif
    ptr_add_mul s8, s9, s55, s41
    s_lshl_b32         s76, s64, 1
    s_lshr_b32         s77, s64, 31
    s_add_u32          s10, s10, s76
    s_addc_u32         s11, s11, s77
    ptr_add_mul s10, s11, s57, s44
    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     dst_ptr_nosplit
    s_mul_i32          s76, s50, s20
    s_add_u32          s76, s76, s53
    s_mul_i32          s76, s76, s60
    s_add_u32          s76, s76, s51
    s_mul_i32          s78, s76, s62
    s_mul_hi_u32       s79, s76, s62
    s_add_u32          s14, s14, s78
    s_addc_u32         s15, s15, s79
    s_mul_i32          s58, s60, s62
    s_branch           dst_ptr_done
dst_ptr_nosplit:
    ptr_add_mul s14, s15, s53, s45
    ptr_add_mul s14, s15, s50, s47
    s_mov_b32          s58, s45
dst_ptr_done:

.if HAS_BIAS
    ; Offset ptr_bias_tbl (s[92:93]) and ptr_bias_idx (s[94:95]) if (flags & 128)
    s_mov_b32          s56, 0xffffffff
    s_and_b32          s76, s27, 128
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     bias_ptr_done
    ptr_add_mul s92, s93, s50, s97
    ptr_add_mul s92, s93, s53, s96
    ptr_add_mul s94, s95, s50, s98
    s_lshl_b32         s76, s64, 2         ; ik_start * 4
    s_lshr_b32         s77, s64, 30
    s_add_u32          s94, s94, s76
    s_addc_u32         s95, s95, s77
    s_lshl_b32         s97, s96, 1         ; s97 = 2 * bt_nb1
bias_ptr_done:
.elif HAS_D512
.if IS_K4V4
    ; Detect K == V (identical base pointers & row stride, e.g., Gemma-4 D=512 global layers) -> s59
    s_xor_b32          s76, s6, s8
    s_xor_b32          s77, s7, s9
    s_or_b32           s76, s76, s77
    s_xor_b32          s77, s36, s39
    s_or_b32           s76, s76, s77
    s_cmp_eq_u32       s76, 0
    s_cselect_b32      s59, 1, 0
.else
    s_mov_b32          s59, 0
.endif
.endif

    s_mov_b32          s70, 0x3fb8aa3b     ; LOG2_E
    s_mov_b32          s71, 0x4038aa3b     ; 2 * LOG2_E
    s_mov_b32          s73, 0xc1000000     ; -8.0f (Q4_0 V offset)
    s_mov_b32          s74, 0x78787878     ; Q4_0 nibble->i8 add const
    s_mov_b32          s75, 0x80808080     ; Q4_0 nibble->i8 xor const
    s_mov_b32          s86, 0xc1a00000     ; -20.0f
    s_mov_b32          s87, 0x41a00000     ;  20.0f
    s_sub_u32          s66, s65, s64       ; n_kv_split

    ; s72 = mask_mode: 0=no mask, 1=aligned SMEM mask (s10&3==0), 2=unaligned VMEM fallback
    s_mov_b32          s72, 0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     mask_mode_done
    s_and_b32          s76, s10, 3
    s_cmp_eq_u32       s76, 0
    s_cselect_b32      s72, 1, 2
mask_mode_done:

.for r, $(O_BASE), $(O_BASE + 8 * GQA)
    v_mov_b32          v$(r), 0
.endfor
.for h, 0, $(GQA)
    v_mov_b32          v$(ML_BASE+2*h), 0xff800000
    v_mov_b32          v$(ML_BASE+2*h+1), 0
.endfor

    ; Fast empty-split exit before Q loads
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     out_store

.if HAS_D512
    s_cmp_eq_u32       s16, 512
    s_cbranch_scc1     map_d512
.if IS_K4V4
    s_mov_b32          s59, 0
.endif
.endif
    s_cmp_eq_u32       s16, 256
    s_cbranch_scc1     map_d256
    v_and_b32          v$(Q_LOAD), 15, v$(LANE_ID)        ; d = 0..15
    v_lshrrev_b32      v$(Q_LOAD+1), 4, v$(LANE_ID)       ; g = 0..3
    s_lshl_b32         s84, s36, 2         ; 4 * k_nb1
    s_lshl_b32         s85, s39, 2         ; 4 * v_nb1
    s_mov_b32          s83, 8
    s_lshr_b32         s67, s66, 2         ; n_full = n_kv_split / 4
    s_and_b32          s66, s66, 3         ; rem_kv = n_kv_split % 4
    s_branch           map_done
map_d256:
    v_and_b32          v$(Q_LOAD), 31, v$(LANE_ID)        ; d = 0..31
    v_lshrrev_b32      v$(Q_LOAD+1), 5, v$(LANE_ID)       ; g = 0..1
    s_lshl_b32         s84, s36, 1         ; 2 * k_nb1
    s_lshl_b32         s85, s39, 1         ; 2 * v_nb1
    s_mov_b32          s83, 4
    s_lshr_b32         s67, s66, 1         ; n_full = n_kv_split / 2
    s_and_b32          s66, s66, 1         ; rem_kv = n_kv_split % 2
    s_branch           map_done
.if HAS_D512
map_d512:
    v_mov_b32          v$(Q_LOAD), v$(LANE_ID)            ; d = 0..63
    v_mov_b32          v$(Q_LOAD+1), 0                    ; g = 0 (1 KV row/iter)
    s_mov_b32          s84, s36            ; 1 * k_nb1
    s_mov_b32          s85, s39            ; 1 * v_nb1
    s_mov_b32          s83, 2
    s_mov_b32          s67, s66            ; n_full = n_kv_split
    s_mov_b32          s66, 0              ; rem_kv = 0
    s_cmp_lg_u32       s72, 0
    s_cselect_b32      s72, 1, 0           ; D=512 always uses aligned SMEM mask
.endif
map_done:

    v_lshrrev_b32      v$(Q_LOAD+2), 2, v$(Q_LOAD)         ; blk = d >> 2
    v_and_b32          v$(Q_LOAD+3), 3, v$(Q_LOAD)         ; sub = d & 3
    v_and_b32          v$(Q_LOAD+4), 1, v$(Q_LOAD+2)       ; is_odd = blk & 1
    v_lshlrev_b32      v$(D_SHIFT), 4, v$(Q_LOAD+4)        ; d_shift = is_odd * 16

    ; Q4_0 V (and K in K4V4) 4B-aligned b64 offset & perm:
    v_lshlrev_b32      v$(Q_LOAD+5), 2, v$(Q_LOAD+3)       ; sub * 4
    v_lshlrev_b32      v$(Q_LOAD+6), 1, v$(Q_LOAD+4)       ; is_odd * 2
    v_sub_nc_u32       v$(Q_LOAD+5), v$(Q_LOAD+5), v$(Q_LOAD+6) ; rel_q4 = sub*4 - is_odd*2
    v_mul_lo_u32       v$(Q_LOAD+6), v$(Q_LOAD+2), 18
    v_add_nc_u32       v$(Q_LOAD+5), v$(Q_LOAD+6), v$(Q_LOAD+5) ; row_off_q4
    v_mul_lo_u32       v$(V_OFF), v$(Q_LOAD+1), s39
    v_add_nc_u32       v$(V_OFF), v$(V_OFF), v$(Q_LOAD+5)  ; v_off (Q4_0)
    v_mov_b32          v$(Q_LOAD+7), 0x05040302
    v_mov_b32          v$(Q_LOAD+8), 0x07060504
    v_cmp_ne_u32       vcc, 0, v$(Q_LOAD+4)
    v_cndmask_b32      v$(V_PERM), v$(Q_LOAD+7), v$(Q_LOAD+8), vcc ; v_perm (Q4_0)
.if IS_K4V4
    v_mul_lo_u32       v$(K_OFF), v$(Q_LOAD+1), s36
    v_add_nc_u32       v$(K_OFF), v$(K_OFF), v$(Q_LOAD+5)  ; k_off (Q4_0)
    ; Q offset for K4V4 (split-half): blk * 128 + sub * 16 (loads offset:0 and offset:64)
    v_lshlrev_b32      v$(Q_LOAD+5), 7, v$(Q_LOAD+2)
    v_lshlrev_b32      v$(Q_LOAD+6), 4, v$(Q_LOAD+3)
    v_add_nc_u32       v$(Q_LOAD+9), v$(Q_LOAD+5), v$(Q_LOAD+6)
.else
    ; Q8_0 K 4B-aligned b96 offset & perm:
    v_lshlrev_b32      v$(Q_LOAD+5), 3, v$(Q_LOAD+3)
    v_mov_b32          v$(K_PERM), 0x05040302
    v_add_nc_u32       v$(Q_LOAD+6), 2, v$(Q_LOAD+5)
    v_mov_b32          v$(Q_LOAD+7), 0x03020100
    v_mov_b32          v$(Q_LOAD+8), 0x07060504
    v_cmp_eq_u32       vcc, 0, v$(Q_LOAD+3)
    v_add_nc_u32       v$(Q_LOAD+9), -4, v$(Q_LOAD+6)
    v_cndmask_b32      v$(Q_LOAD+6), v$(Q_LOAD+6), v$(Q_LOAD+9), vcc
    v_cndmask_b32      v$(Q_LOAD+7), v$(Q_LOAD+7), v$(Q_LOAD+8), vcc
    v_cmp_eq_u32       vcc, 3, v$(Q_LOAD+3)
    v_add_nc_u32       v$(Q_LOAD+9), -4, v$(Q_LOAD+6)
    v_cndmask_b32      v$(Q_LOAD+6), v$(Q_LOAD+6), v$(Q_LOAD+9), vcc
    v_cndmask_b32      v$(Q_LOAD+7), v$(Q_LOAD+7), v$(Q_LOAD+8), vcc
    v_cmp_ne_u32       vcc, 0, v$(Q_LOAD+4)
    v_cndmask_b32      v$(Q_LOAD+5), v$(Q_LOAD+5), v$(Q_LOAD+6), vcc ; rel_q8
    v_cndmask_b32      v$(K_PERM), v$(K_PERM), v$(Q_LOAD+7), vcc     ; k_perm (Q8_0)
    v_mul_lo_u32       v$(Q_LOAD+6), v$(Q_LOAD+2), 34
    v_add_nc_u32       v$(Q_LOAD+5), v$(Q_LOAD+6), v$(Q_LOAD+5)      ; row_off_q8
    v_mul_lo_u32       v$(K_OFF), v$(Q_LOAD+1), s36
    v_add_nc_u32       v$(K_OFF), v$(K_OFF), v$(Q_LOAD+5)            ; k_off (Q8_0)
    ; Q offset for K8V4 (contiguous): d * 32 (loads offset:0 and offset:16)
    v_lshlrev_b32      v$(Q_LOAD+9), 5, v$(Q_LOAD)
.endif
    v_lshlrev_b32      v$(M_OFF), 1, v$(Q_LOAD+1)          ; m_off = g * 2

    s_mov_b32          s76, 0x3c010204     ; 1/127.0f = 0.0078740157f
    s_mov_b32          s77, 0x42fe0000     ;  127.0f
    v_mov_b32          v$(Q_LOAD+8), 0xc2fe0000 ; -127.0f
    s_mov_b32          s78, 0x0c0c0400     ; pack bytes (0, 4)
    s_mov_b32          s79, 0x05040100     ; pack i16 pairs -> 4x int8
.for h, 0, $(GQA)
.if (GQA == 3) && (h == 2)
    s_cmp_eq_u32       s21, 2
    s_cbranch_scc1     q_h2_skip
.endif
    s_clause           0x1
    global_load_b128   v[$(Q_LOAD):$(Q_LOAD+3)], v$(Q_LOAD+9), s[4:5] offset:0
.if IS_K4V4
    global_load_b128   v[$(Q_LOAD+4):$(Q_LOAD+7)], v$(Q_LOAD+9), s[4:5] offset:64
.else
    global_load_b128   v[$(Q_LOAD+4):$(Q_LOAD+7)], v$(Q_LOAD+9), s[4:5] offset:16
.endif
.if h < (GQA - 1)
    s_add_u32          s4, s4, s34
    s_addc_u32         s5, s5, 0
.endif
    s_waitcnt          vmcnt(0)
.for j, 0, 8
    v_mul_f32          v$(Q_LOAD+j), s28, v$(Q_LOAD+j)
.endfor
    v_max3_f32         v$(Q_LOAD+10), |v$(Q_LOAD+0)|, |v$(Q_LOAD+1)|, |v$(Q_LOAD+2)|
    v_max3_f32         v$(Q_LOAD+11), |v$(Q_LOAD+3)|, |v$(Q_LOAD+4)|, |v$(Q_LOAD+5)|
    v_max_f32          v$(Q_LOAD+10), v$(Q_LOAD+10), v$(Q_LOAD+11)
    v_max_f32          v$(Q_LOAD+10), v$(Q_LOAD+10), |v$(Q_LOAD+6)|
    v_max_f32          v$(Q_LOAD+10), v$(Q_LOAD+10), |v$(Q_LOAD+7)|
    v_max_f32_dpp      v$(Q_LOAD+10), v$(Q_LOAD+10), v$(Q_LOAD+10) quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp      v$(Q_LOAD+10), v$(Q_LOAD+10), v$(Q_LOAD+10) quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mul_f32          v$(3*h+2), s76, v$(Q_LOAD+10)
    v_rcp_f32          v$(Q_LOAD+11), v$(Q_LOAD+10)
    v_mul_f32          v$(Q_LOAD+11), s77, v$(Q_LOAD+11)
    v_cmp_lt_f32       vcc, 0, v$(Q_LOAD+10)
    v_cndmask_b32      v$(Q_LOAD+11), 0, v$(Q_LOAD+11), vcc
.for j, 0, 8
    v_mul_f32          v$(Q_LOAD+j), v$(Q_LOAD+j), v$(Q_LOAD+11)
    v_med3_f32         v$(Q_LOAD+j), v$(Q_LOAD+j), v$(Q_LOAD+8), s77
    v_rndne_f32        v$(Q_LOAD+j), v$(Q_LOAD+j)
    v_cvt_i32_f32      v$(Q_LOAD+j), v$(Q_LOAD+j)
.endfor
    v_perm_b32         v$(Q_LOAD+12), v$(Q_LOAD+1), v$(Q_LOAD+0), s78
    v_perm_b32         v$(Q_LOAD+13), v$(Q_LOAD+3), v$(Q_LOAD+2), s78
    v_perm_b32         v$(3*h+0), v$(Q_LOAD+13), v$(Q_LOAD+12), s79
    v_perm_b32         v$(Q_LOAD+12), v$(Q_LOAD+5), v$(Q_LOAD+4), s78
    v_perm_b32         v$(Q_LOAD+13), v$(Q_LOAD+7), v$(Q_LOAD+6), s78
    v_perm_b32         v$(3*h+1), v$(Q_LOAD+13), v$(Q_LOAD+12), s79
.if (GQA == 3) && (h == 2)
q_h2_skip:
.endif
.endfor

.if HAS_D512
    s_cmp_eq_u32       s16, 512
    s_cbranch_scc1     d512_entry
.endif
    s_cmp_eq_u32       s16, 256
    s_cbranch_scc1     d256_entry

    fa_emit_dim_section 128, d128
    fa_emit_dim_section 256, d256

.if HAS_D512
d512_entry:
    s_cmp_eq_u32       s72, 1
    s_cbranch_scc0     d512_start
    s_and_b32          s76, s10, 3
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc0     d512_start
d512_skip_loop:
    s_cmp_ge_u32       s67, 8
    s_cbranch_scc0     d512_start
    s_load_b128        s[88:91], s[10:11], 0x0
    s_waitcnt          lgkmcnt(0)
    s_mov_b32          s76, 0xfc00fc00
    s_xor_b32          s88, s88, s76
    s_xor_b32          s89, s89, s76
    s_xor_b32          s90, s90, s76
    s_xor_b32          s91, s91, s76
    s_or_b32           s88, s88, s89
    s_or_b32           s90, s90, s91
    s_or_b32           s88, s88, s90
    s_cmp_eq_u32       s88, 0
    s_cbranch_scc0     d512_start
    s_sub_u32          s67, s67, 8
    s_add_u32          s10, s10, 16
    s_addc_u32         s11, s11, 0
    s_lshl_b32         s76, s84, 3
    s_add_u32          s6, s6, s76
    s_addc_u32         s7, s7, 0
    s_lshl_b32         s77, s85, 3
    s_add_u32          s8, s8, s77
    s_addc_u32         s9, s9, 0
    s_branch           d512_skip_loop
d512_start:
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     out_store
    fa_issue_kv_load_d512 d512_pro, $(BUF_A), 88, 89, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     d512_epi_a
d512_loop:
    fa_issue_kv_load_d512 d512_la, $(BUF_B), 90, 91, 1
    fa_compute_slot 512, d512_ba, $(BUF_A), s88, s89, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     d512_epi_b
    fa_issue_kv_load_d512 d512_lb, $(BUF_A), 88, 89, 1
    fa_compute_slot 512, d512_bb, $(BUF_B), s90, s91, 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc0     d512_loop
d512_epi_a:
    s_waitcnt          vmcnt(0)
    fa_compute_slot 512, d512_ea, $(BUF_A), s88, s89, 0
    s_branch           out_store
d512_epi_b:
    s_waitcnt          vmcnt(0)
    fa_compute_slot 512, d512_eb, $(BUF_B), s90, s91, 0
    s_branch           out_store
.endif

out_store:
    v_lshrrev_b32      v$(BUF_A+1), 2, v$(LANE_ID)       ; blk = d >> 2
    v_and_b32          v$(BUF_A+2), 3, v$(LANE_ID)       ; sub = d & 3
    v_lshlrev_b32      v$(BUF_A+1), 7, v$(BUF_A+1)       ; blk * 128
    v_lshlrev_b32      v$(BUF_A+2), 4, v$(BUF_A+2)       ; sub * 16
    v_add_nc_u32       v$(BUF_A), v$(BUF_A+1), v$(BUF_A+2) ; o_off = blk*128 + sub*16
    s_mov_b32          s78, 0xffff
    s_mov_b32          s79, 0xffffffff
    s_cmp_ge_u32       s16, 256
    s_cselect_b32      s78, s79, s78
    s_cmp_eq_u32       s16, 512
    s_cselect_b32      s79, s79, 0

    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     out_nosplit
.for h, 0, $(GQA)
.if (GQA == 3) && (h == 2)
    s_cmp_eq_u32       s21, 2
    s_cbranch_scc1     split_h2_skip
.endif
    s_mov_b32          exec_lo, s78
    s_mov_b32          exec_hi, s79
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)], s[14:15] offset:8
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)], s[14:15] offset:72
    s_mov_b32          exec_lo, 1
    s_mov_b32          exec_hi, 0
    v_mov_b32          v$(BUF_A+1), 0
    global_store_b64   v$(BUF_A+1), v[$(ML_BASE+2*h):$(ML_BASE+2*h+1)], s[14:15] offset:0
.if h < (GQA - 1)
    s_add_u32          s14, s14, s58
    s_addc_u32         s15, s15, 0
.endif
.if (GQA == 3) && (h == 2)
split_h2_skip:
.endif
.endfor
    s_endpgm

out_nosplit:
    s_and_b32          s76, s27, 4
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     out_ns_nosink
    s_lshl_b32         s76, s53, 2
    s_add_u32          s12, s12, s76
    s_addc_u32         s13, s13, 0
.for h, 0, $(GQA)
.if (GQA == 3) && (h == 2)
    s_cmp_eq_u32       s21, 2
    s_cbranch_scc1     sink_h2_skip_ld
.endif
    s_load_b32         s$(80+h), s[12:13], 0x$(4*h:x)
.if (GQA == 3) && (h == 2)
sink_h2_skip_ld:
.endif
.endfor
    s_waitcnt          lgkmcnt(0)
.for h, 0, $(GQA)
.if (GQA == 3) && (h == 2)
    s_cmp_eq_u32       s21, 2
    s_cbranch_scc1     sink_skip_h2
.endif
    v_mov_b32          v$(BUF_A+1), s$(80+h)
    v_max_f32          v$(BUF_A+2), v$(ML_BASE+2*h), v$(BUF_A+1)
    v_cmp_ne_u32       vcc, 0xff800000, v$(BUF_A+2)
    s_cbranch_vccz     sink_skip_h$(h)
    v_sub_f32          v$(BUF_A+3), v$(ML_BASE+2*h), v$(BUF_A+2)
    v_mul_f32          v$(BUF_A+3), s70, v$(BUF_A+3)
    v_exp_f32          v$(BUF_A+3), v$(BUF_A+3)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*h+1)
    v_cndmask_b32      v$(BUF_A+3), 0, v$(BUF_A+3), vcc
    v_sub_f32          v$(BUF_A+4), v$(BUF_A+1), v$(BUF_A+2)
    v_mul_f32          v$(BUF_A+4), s70, v$(BUF_A+4)
    v_exp_f32          v$(BUF_A+4), v$(BUF_A+4)
    v_mul_f32          v$(ML_BASE+2*h+1), v$(ML_BASE+2*h+1), v$(BUF_A+3)
    v_add_f32          v$(ML_BASE+2*h+1), v$(ML_BASE+2*h+1), v$(BUF_A+4)
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*h+j), v$(O_BASE+8*h+j), v$(BUF_A+3)
.endfor
sink_skip_h$(h):
.endfor
out_ns_nosink:
    s_mov_b32          exec_lo, s78
    s_mov_b32          exec_hi, s79
.for h, 0, $(GQA)
.if (GQA == 3) && (h == 2)
    s_cmp_eq_u32       s21, 2
    s_cbranch_scc1     out_h2_skip
.endif
    v_rcp_f32          v$(BUF_A+3), v$(ML_BASE+2*h+1)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*h+1)
    v_cndmask_b32      v$(BUF_A+3), 0, v$(BUF_A+3), vcc
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*h+j), v$(O_BASE+8*h+j), v$(BUF_A+3)
.endfor
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)], s[14:15] offset:0
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)], s[14:15] offset:64
.if h < (GQA - 1)
    s_add_u32          s14, s14, s58
    s_addc_u32         s15, s15, 0
.endif
.if (GQA == 3) && (h == 2)
out_h2_skip:
.endif
.endfor
    s_endpgm

; =============================================================================
; Outlined Subroutines (keep inner loops compact inside 32 KB L0 I-cache)
; =============================================================================
sub_k_dot_a:
.if IS_K4V4
    v_perm_b32         v$(T3), v$(BUF_A+1), v$(BUF_A), v$(V_PERM)
    v_and_b32          v$(T0), 0x0f0f0f0f, v$(T3)
    v_lshrrev_b32      v$(T1), 4, v$(T3)
    v_and_b32          v$(T1), 0x0f0f0f0f, v$(T1)
    v_add_nc_u32       v$(T0), s74, v$(T0)
    v_xor_b32          v$(T0), s75, v$(T0)
    v_add_nc_u32       v$(T1), s74, v$(T1)
    v_xor_b32          v$(T1), s75, v$(T1)
    v_mov_b32_dpp      v$(T2), v$(BUF_A) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
.else
    v_perm_b32         v$(T0), v$(BUF_A+1), v$(BUF_A), v$(K_PERM)
    v_perm_b32         v$(T1), v$(BUF_A+2), v$(BUF_A+1), v$(K_PERM)
    v_mov_b32_dpp      v$(T2), v$(BUF_A) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
.endif
    s_branch           sub_k_dot_body

sub_k_dot_b:
.if IS_K4V4
    v_perm_b32         v$(T3), v$(BUF_B+1), v$(BUF_B), v$(V_PERM)
    v_and_b32          v$(T0), 0x0f0f0f0f, v$(T3)
    v_lshrrev_b32      v$(T1), 4, v$(T3)
    v_and_b32          v$(T1), 0x0f0f0f0f, v$(T1)
    v_add_nc_u32       v$(T0), s74, v$(T0)
    v_xor_b32          v$(T0), s75, v$(T0)
    v_add_nc_u32       v$(T1), s74, v$(T1)
    v_xor_b32          v$(T1), s75, v$(T1)
    v_mov_b32_dpp      v$(T2), v$(BUF_B) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
.else
    v_perm_b32         v$(T0), v$(BUF_B+1), v$(BUF_B), v$(K_PERM)
    v_perm_b32         v$(T1), v$(BUF_B+2), v$(BUF_B+1), v$(K_PERM)
    v_mov_b32_dpp      v$(T2), v$(BUF_B) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
.endif
sub_k_dot_body:
.for h, 0, $(GQA)
    v_dot4_i32_i8      v$(S_BASE+h), v$(3*h), v$(T0), 0
    v_dot4_i32_i8      v$(S_BASE+h), v$(3*h+1), v$(T1), v$(S_BASE+h)
.endfor
.for h, 0, $(GQA)
    v_add_nc_u32_dpp   v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
.endfor
.for h, 0, $(GQA)
    v_add_nc_u32_dpp   v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
.endfor
.for h, 0, $(GQA)
    v_cvt_f32_i32      v$(S_BASE+h), v$(S_BASE+h)
    v_mul_f32          v$(T3), v$(3*h+2), v$(T2)
    v_mul_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) row_half_mirror
.endfor
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) row_mirror
.endfor
    s_cmp_ge_u32       s16, 256
    s_cbranch_scc0     sub_k_dot_sc
.for h, 0, $(GQA)
    v_permlanex16_b32  v$(T3), v$(S_BASE+h), 0, 0
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T3)
.endfor
.if HAS_D512
    s_cmp_eq_u32       s16, 512
    s_cbranch_scc0     sub_k_dot_sc
.for h, 0, $(GQA)
    v_readlane_b32     s76, v$(S_BASE+h), 0
    v_readlane_b32     s77, v$(S_BASE+h), 32
    v_mov_b32          v$(S_BASE+h), s76
    v_add_f32          v$(S_BASE+h), s77, v$(S_BASE+h)
.endfor
.endif
sub_k_dot_sc:
    s_and_b32          s76, s27, 2
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     sub_k_dot_ret
.for h, 0, $(GQA)
    v_max_f32          v$(S_BASE+h), s86, v$(S_BASE+h)
    v_min_f32          v$(S_BASE+h), s87, v$(S_BASE+h)
    v_mul_f32          v$(S_BASE+h), s71, v$(S_BASE+h)
    v_exp_f32          v$(S_BASE+h), v$(S_BASE+h)
    v_add_f32          v$(S_BASE+h), 1.0, v$(S_BASE+h)
    v_rcp_f32          v$(S_BASE+h), v$(S_BASE+h)
    v_fma_f32          v$(S_BASE+h), -2.0, v$(S_BASE+h), 1.0
    v_mul_f32          v$(S_BASE+h), s29, v$(S_BASE+h)
.endfor
sub_k_dot_ret:
    s_setpc_b64        s[$(CALL_S):$(CALL_S+1)]

sub_sm_v_a:
.if IS_K4V4 && HAS_D512
    s_cmp_eq_u32       s59, 1
    s_cbranch_scc1     sub_sm_v_a_keqv
.endif
    v_mov_b32_dpp      v$(T2), v$(BUF_A+K_REGS) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
    v_perm_b32         v$(T0), v$(BUF_A+K_REGS+1), v$(BUF_A+K_REGS), v$(V_PERM)
    s_branch           sub_sm_v_body
.if IS_K4V4 && HAS_D512
sub_sm_v_a_keqv:
    v_perm_b32         v$(T0), v$(BUF_A+1), v$(BUF_A), v$(V_PERM)
    s_branch           sub_sm_v_body
.endif

sub_sm_v_b:
.if IS_K4V4 && HAS_D512
    s_cmp_eq_u32       s59, 1
    s_cbranch_scc1     sub_sm_v_b_keqv
.endif
    v_mov_b32_dpp      v$(T2), v$(BUF_B+K_REGS) quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf
    v_lshrrev_b32      v$(T2), v$(D_SHIFT), v$(T2)
    v_cvt_f32_f16      v$(T2), v$(T2)
    v_perm_b32         v$(T0), v$(BUF_B+K_REGS+1), v$(BUF_B+K_REGS), v$(V_PERM)
.if IS_K4V4 && HAS_D512
    s_branch           sub_sm_v_body
sub_sm_v_b_keqv:
    v_perm_b32         v$(T0), v$(BUF_B+1), v$(BUF_B), v$(V_PERM)
.endif
sub_sm_v_body:
.for h, 0, $(GQA)
    v_max_f32          v$(T3), v$(ML_BASE+2*h), v$(S_BASE+h)
    v_cmp_ne_u32       vcc, 0xff800000, v$(T3)
    s_cbranch_vccz     sub_sm_z_h$(h)
    v_cmp_ne_u32       vcc, v$(ML_BASE+2*h), v$(T3)
    s_cbranch_vccz     sub_sm_nr_h$(h)
    v_cmp_ne_u32       vcc, 0xff800000, v$(T3)
    v_sub_f32          v$(T4), v$(ML_BASE+2*h), v$(T3)
    v_mul_f32          v$(T4), s70, v$(T4)
    v_exp_f32          v$(T4), v$(T4)
    v_sub_f32          v$(T5), v$(S_BASE+h), v$(T3)
    v_mul_f32          v$(T5), s70, v$(T5)
    v_exp_f32          v$(T5), v$(T5)
    v_cndmask_b32      v$(T4), 0, v$(T4), vcc
    v_cndmask_b32      v$(T5), 0, v$(T5), vcc
    v_mov_b32          v$(ML_BASE+2*h), v$(T3)
    v_fma_f32          v$(ML_BASE+2*h+1), v$(ML_BASE+2*h+1), v$(T4), v$(T5)
    v_mul_f32          v$(S_BASE+h), v$(T5), v$(T2)
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*h+j), v$(O_BASE+8*h+j), v$(T4)
.endfor
    s_branch           sub_sm_ph_h$(h)
sub_sm_nr_h$(h):
    v_sub_f32          v$(T5), v$(S_BASE+h), v$(ML_BASE+2*h)
    v_mul_f32          v$(T5), s70, v$(T5)
    v_exp_f32          v$(T5), v$(T5)
    v_cmp_ne_u32       vcc, 0xff800000, v$(S_BASE+h)
    v_cndmask_b32      v$(T5), 0, v$(T5), vcc
    v_add_f32          v$(ML_BASE+2*h+1), v$(ML_BASE+2*h+1), v$(T5)
    v_mul_f32          v$(S_BASE+h), v$(T5), v$(T2)
    s_branch           sub_sm_ph_h$(h)
sub_sm_z_h$(h):
    v_mov_b32          v$(S_BASE+h), 0
sub_sm_ph_h$(h):
.endfor
    v_or_b32           v$(T3), v$(S_BASE+0), v$(S_BASE+1)
.for h, 2, $(GQA)
    v_or_b32           v$(T3), v$(T3), v$(S_BASE+h)
.endfor
    v_and_b32          v$(T3), 0x7fffffff, v$(T3)
    v_cmp_ne_u32       vcc, 0, v$(T3)
    s_cbranch_vccz     sub_sm_v_ret
    v_lshrrev_b32      v$(T1), 4, v$(T0)
    v_and_b32          v$(T0), 0x0f0f0f0f, v$(T0)
    v_and_b32          v$(T1), 0x0f0f0f0f, v$(T1)
    v_cvt_f32_ubyte0   v$(T3), v$(T0)
    v_cvt_f32_ubyte1   v$(T4), v$(T0)
    v_cvt_f32_ubyte2   v$(T5), v$(T0)
    v_cvt_f32_ubyte3   v$(T6), v$(T0)
    v_add_f32          v$(T3), s73, v$(T3)
    v_add_f32          v$(T4), s73, v$(T4)
    v_add_f32          v$(T5), s73, v$(T5)
    v_add_f32          v$(T6), s73, v$(T6)
.for h, 0, $(GQA)
    v_fmac_f32         v$(O_BASE+8*h+0), v$(S_BASE+h), v$(T3)
    v_fmac_f32         v$(O_BASE+8*h+1), v$(S_BASE+h), v$(T4)
    v_fmac_f32         v$(O_BASE+8*h+2), v$(S_BASE+h), v$(T5)
    v_fmac_f32         v$(O_BASE+8*h+3), v$(S_BASE+h), v$(T6)
.endfor
    v_cvt_f32_ubyte0   v$(T3), v$(T1)
    v_cvt_f32_ubyte1   v$(T4), v$(T1)
    v_cvt_f32_ubyte2   v$(T5), v$(T1)
    v_cvt_f32_ubyte3   v$(T6), v$(T1)
    v_add_f32          v$(T3), s73, v$(T3)
    v_add_f32          v$(T4), s73, v$(T4)
    v_add_f32          v$(T5), s73, v$(T5)
    v_add_f32          v$(T6), s73, v$(T6)
.for h, 0, $(GQA)
    v_fmac_f32         v$(O_BASE+8*h+4), v$(S_BASE+h), v$(T3)
    v_fmac_f32         v$(O_BASE+8*h+5), v$(S_BASE+h), v$(T4)
    v_fmac_f32         v$(O_BASE+8*h+6), v$(S_BASE+h), v$(T5)
    v_fmac_f32         v$(O_BASE+8*h+7), v$(S_BASE+h), v$(T6)
.endfor
sub_sm_v_ret:
    s_setpc_b64        s[$(CALL_S):$(CALL_S+1)]
