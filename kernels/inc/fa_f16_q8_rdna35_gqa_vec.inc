; Shared template for RDNA 3.5 (gfx1150) 1-Wave64/WG GQA-{2,3,4,6,8} 2x-Pipelined
; F16 and Q8_0 (F16-Q dot2/fma_mix) FlashAttention Decode kernels.
;
; Required .equ parameters set by caller before .include:
;   GQA              : 2, 3, 4, 6, or 8
;   IS_Q8            : 0 = F16 K/V, 1 = Q8_0 K/V
;   O_AFTER_TMP      : 1 (gqa8: ML before IDX, O at end) or 0 (O before ML)
;   WGX_MODE         : 0 (ik2=wgid_y, split=wgid_x),
;                      1 (q_group=wgid_y, iq2=q_group*8, udiv ik2/iv2),
;                      2 (wgid_x encodes split+g for rk2==8, gqa4),
;                      3 (wgid_x encodes split+g for rk2==6, gqa3)
;   SKIP_LOOP        : 0 = none, 1 = mask skip without align check, 2 = mask skip with s10&3==0
;   SPLIT_SKIP_EMPTY : 0 = store O unconditionally, 1 = skip O store when l==0 (f16_gqa2)
;   MAP_D_OFF        : offset from BUF_A for map temp (0 normally, 2 for f16_gqa3)

.ifndef GQA
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define GQA (2, 3, 4, 6, or 8)"
.endif
.ifndef IS_Q8
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define IS_Q8 (0 or 1)"
.endif
.ifndef O_AFTER_TMP
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define O_AFTER_TMP"
.endif
.ifndef WGX_MODE
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define WGX_MODE"
.endif
.ifndef SKIP_LOOP
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define SKIP_LOOP"
.endif
.ifndef SPLIT_SKIP_EMPTY
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define SPLIT_SKIP_EMPTY"
.endif
.ifndef MAP_D_OFF
    .error "fa_f16_q8_rdna35_gqa_vec.inc: caller must define MAP_D_OFF"
.endif

.arch gfx1150
.wave64
.wg_dims 3
.lds 1536

.if O_AFTER_TMP
.equ ML_BASE,   $(4 * GQA)
.equ IDX_BASE,  $(6 * GQA)
.else
.equ O_BASE,    $(4 * GQA)
.equ ML_BASE,   $(12 * GQA)
.equ IDX_BASE,  $(14 * GQA)
.endif

.if IS_Q8
.equ KD_OFF,    $(IDX_BASE + 0)
.equ KQ_OFF,    $(IDX_BASE + 1)
.equ VD_OFF,    $(IDX_BASE + 2)
.equ VQ_OFF,    $(IDX_BASE + 3)
.equ M_OFF,     $(IDX_BASE + 4)
.equ LANE_ID,   $(IDX_BASE + 5)
.equ BUF_A,     $(IDX_BASE + 6)
.equ BUF_B,     $(BUF_A + 7)
.equ UNPACK,    $(BUF_B + 7)
.equ S_BASE,    $(UNPACK + 4)
.else
.equ K_OFF,     $(IDX_BASE + 0)
.equ V_OFF,     $(IDX_BASE + 1)
.equ M_OFF,     $(IDX_BASE + 2)
.equ LANE_ID,   $(IDX_BASE + 3)
.equ BUF_A,     $(IDX_BASE + 4)
.equ BUF_B,     $(BUF_A + 9)
.equ S_BASE,    $(BUF_B + 9)
.endif

.equ T0,        $(S_BASE + GQA + 0)
.equ T1,        $(S_BASE + GQA + 1)
.equ T2,        $(S_BASE + GQA + 2)
.if WGX_MODE == 2
.equ MERGE_T0,  $(BUF_A + 12)
.else
.equ MERGE_T0,  $(T0)
.endif
.if IS_Q8
.equ M_SLOT,    6
.else
.equ M_SLOT,    8
.endif

.if O_AFTER_TMP
.equ O_BASE,    $(T0 + 3)
.endif

.equ MAP_D,     $(BUF_A + MAP_D_OFF)
.equ MAP_G,     $(MAP_D + 1)
.equ Q_OFF,     $(MAP_D + 2)
.equ Q_TMP,     $(MAP_D + 4)
.equ CALL_S,    92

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

; Helper: unpack 8x int8 in (q0, q1) to 4x packed f16 in UNPACK..UNPACK+3
.macro unpack_i8x8_to_f16 q0, q1
    v_bfe_i32          v$(T0), \q0, 0, 8
    v_bfe_i32          v$(T1), \q0, 8, 8
    v_cvt_f32_i32      v$(T0), v$(T0)
    v_cvt_f32_i32      v$(T1), v$(T1)
    v_cvt_pk_rtz_f16_f32 v$(UNPACK+0), v$(T0), v$(T1)
    v_bfe_i32          v$(T0), \q0, 16, 8
    v_ashrrev_i32      v$(T1), 24, \q0
    v_cvt_f32_i32      v$(T0), v$(T0)
    v_cvt_f32_i32      v$(T1), v$(T1)
    v_cvt_pk_rtz_f16_f32 v$(UNPACK+1), v$(T0), v$(T1)
    v_bfe_i32          v$(T0), \q1, 0, 8
    v_bfe_i32          v$(T1), \q1, 8, 8
    v_cvt_f32_i32      v$(T0), v$(T0)
    v_cvt_f32_i32      v$(T1), v$(T1)
    v_cvt_pk_rtz_f16_f32 v$(UNPACK+2), v$(T0), v$(T1)
    v_bfe_i32          v$(T0), \q1, 16, 8
    v_ashrrev_i32      v$(T1), 24, \q1
    v_cvt_f32_i32      v$(T0), v$(T0)
    v_cvt_f32_i32      v$(T1), v$(T1)
    v_cvt_pk_rtz_f16_f32 v$(UNPACK+3), v$(T0), v$(T1)
.endm

; Helper: issue KV + optional mask load
.macro fa_issue_kv_load pfx, buf, do_wait
.if IS_Q8
    s_clause           0x3
    global_load_u16    v$(\buf+0), v$(KD_OFF), s[6:7] offset:0
    global_load_b64    v[$(\buf+1):$(\buf+2)], v$(KQ_OFF), s[6:7] offset:0
    global_load_u16    v$(\buf+3), v$(VD_OFF), s[8:9] offset:0
    global_load_b64    v[$(\buf+4):$(\buf+5)], v$(VQ_OFF), s[8:9] offset:0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \pfx()_nm
    global_load_u16    v$(\buf+6), v$(M_OFF), s[10:11] offset:0
    s_add_u32          s10, s10, s83
    s_addc_u32         s11, s11, 0
.if \do_wait
    s_waitcnt          vmcnt(5)
    s_branch           \pfx()_rdy
\pfx()_nm:
    s_waitcnt          vmcnt(4)
\pfx()_rdy:
.else
\pfx()_nm:
.endif
.else
    s_clause           0x1
    global_load_b128   v[$(\buf+0):$(\buf+3)], v$(K_OFF), s[6:7] offset:0
    global_load_b128   v[$(\buf+4):$(\buf+7)], v$(V_OFF), s[8:9] offset:0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \pfx()_nm
    global_load_u16    v$(\buf+8), v$(M_OFF), s[10:11] offset:0
    s_add_u32          s10, s10, s83
    s_addc_u32         s11, s11, 0
.if \do_wait
    s_waitcnt          vmcnt(3)
    s_branch           \pfx()_rdy
\pfx()_nm:
    s_waitcnt          vmcnt(2)
\pfx()_rdy:
.else
\pfx()_nm:
.endif
.endif
    s_add_u32          s6, s6, s84
    s_addc_u32         s7, s7, 0
    s_add_u32          s8, s8, s85
    s_addc_u32         s9, s9, 0
.endm

; Helper: full slot body (emitted once per buffer A/B as outlined subroutines)
.macro fa_compute_slot_body tag, buf, is_tail=0
.if IS_Q8
    unpack_i8x8_to_f16 v$(\buf+1), v$(\buf+2)
.for h, 0, $(GQA)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+0), v$(UNPACK+0), 0
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+1), v$(UNPACK+1), v$(S_BASE+h)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+2), v$(UNPACK+2), v$(S_BASE+h)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+3), v$(UNPACK+3), v$(S_BASE+h)
.endfor
    v_cvt_f32_f16      v$(T0), v$(\buf+0)
.for h, 0, $(GQA)
    v_mul_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T0)
.endfor
.else
.for h, 0, $(GQA)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+0), v$(\buf+0), 0
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+1), v$(\buf+1), v$(S_BASE+h)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+2), v$(\buf+2), v$(S_BASE+h)
    v_dot2_f32_f16     v$(S_BASE+h), v$(4*h+3), v$(\buf+3), v$(S_BASE+h)
.endfor
.endif
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) quad_perm:[1,0,3,2]
.endfor
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) quad_perm:[2,3,0,1]
.endfor
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) row_half_mirror
.endfor
.for h, 0, $(GQA)
    v_add_f32_dpp      v$(S_BASE+h), v$(S_BASE+h), v$(S_BASE+h) row_mirror
.endfor
    s_cmp_eq_u32       s16, 256
    s_cbranch_scc0     \tag()_nod256
.if GQA == 4
.for h, 0, 4
    v_permlanex16_b32  v$(T0+h), v$(S_BASE+h), 0, 0
.endfor
.for h, 0, 4
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T0+h)
.endfor
.else
.for c, 0, $(GQA), 3
.for k, 0, 3
.if (c + k) < GQA
    v_permlanex16_b32  v$(T0+k), v$(S_BASE+c+k), 0, 0
.endif
.endfor
.for k, 0, 3
.if (c + k) < GQA
    v_add_f32          v$(S_BASE+c+k), v$(S_BASE+c+k), v$(T0+k)
.endif
.endfor
.endfor
.endif
\tag()_nod256:
    s_and_b32          s76, s27, 2
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nosc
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
\tag()_nosc:
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \tag()_nomask
.if IS_Q8
    v_cvt_f32_f16      v$(T0), v$(\buf+6)
.else
    v_cvt_f32_f16      v$(T0), v$(\buf+8)
.endif
.for h, 0, $(GQA)
    v_add_f32          v$(S_BASE+h), v$(S_BASE+h), v$(T0)
.endfor
\tag()_nomask:
.if (WGX_MODE == 2) && (\is_tail == 1)
    v_cmp_gt_u32       vcc, s66, v$(BUF_A+1)
.for h, 0, $(GQA)
    v_cndmask_b32      v$(S_BASE+h), 0xff800000, v$(S_BASE+h), vcc
.endfor
.endif
.if IS_Q8
    unpack_i8x8_to_f16 v$(\buf+4), v$(\buf+5)
.endif
.for h, 0, $(GQA)
    v_max_f32          v$(T0), v$(ML_BASE+2*h), v$(S_BASE+h)
    v_cmp_ne_u32       vcc, 0xff800000, v$(T0)
    s_cbranch_vccz     \tag()_skip_h$(h)
    v_sub_f32          v$(T1), v$(ML_BASE+2*h), v$(T0)
    v_mul_f32          v$(T1), s70, v$(T1)
    v_exp_f32          v$(T1), v$(T1)
    v_sub_f32          v$(T2), v$(S_BASE+h), v$(T0)
    v_mul_f32          v$(T2), s70, v$(T2)
    v_exp_f32          v$(T2), v$(T2)
    v_cndmask_b32      v$(T1), 0, v$(T1), vcc
    v_cndmask_b32      v$(T2), 0, v$(T2), vcc
    v_mov_b32          v$(ML_BASE+2*h), v$(T0)
    v_fma_f32          v$(ML_BASE+2*h+1), v$(ML_BASE+2*h+1), v$(T1), v$(T2)
.if IS_Q8
    v_cvt_f32_f16      v$(T0), v$(\buf+3)
    v_mul_f32          v$(T2), v$(T2), v$(T0)
.endif
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*h+j), v$(O_BASE+8*h+j), v$(T1)
.endfor
.if IS_Q8
.for k, 0, 4
    v_fma_mix_f32      v$(O_BASE+8*h+2*k+0), v$(T2), v$(UNPACK+k), v$(O_BASE+8*h+2*k+0) op_sel:[0,0,0] op_sel_hi:[0,1,0]
    v_fma_mix_f32      v$(O_BASE+8*h+2*k+1), v$(T2), v$(UNPACK+k), v$(O_BASE+8*h+2*k+1) op_sel:[0,1,0] op_sel_hi:[0,1,0]
.endfor
.else
.for k, 0, 4
    v_fma_mix_f32      v$(O_BASE+8*h+2*k+0), v$(T2), v$(\buf+4+k), v$(O_BASE+8*h+2*k+0) op_sel:[0,0,0] op_sel_hi:[0,1,0]
    v_fma_mix_f32      v$(O_BASE+8*h+2*k+1), v$(T2), v$(\buf+4+k), v$(O_BASE+8*h+2*k+1) op_sel:[0,1,0] op_sel_hi:[0,1,0]
.endfor
.endif
\tag()_skip_h$(h):
.endfor
.endm

; Helper: compute block for one buffered KV slot (calls outlined subroutine)
.macro fa_compute_slot dim, tag, buf, is_tail=0
.if (WGX_MODE == 2) && (\is_tail == 1)
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_slot_b_tail
.elif \buf == BUF_A
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_slot_a
.else
    s_call_b64         s[$(CALL_S):$(CALL_S+1)], sub_slot_b
.endif
.endm

; Helper: merge peer (v[BUF_A+1], v[BUF_A+2], v[BUF_A+4..BUF_A+11]) into head h
.macro fa_merge_head h
    v_max_f32          v$(MERGE_T0), v$(ML_BASE+2*\h), v$(BUF_A+1)
    v_sub_f32          v$(MERGE_T0+1), v$(ML_BASE+2*\h), v$(MERGE_T0)
    v_mul_f32          v$(MERGE_T0+1), s70, v$(MERGE_T0+1)
    v_exp_f32          v$(MERGE_T0+1), v$(MERGE_T0+1)
    v_sub_f32          v$(MERGE_T0+2), v$(BUF_A+1), v$(MERGE_T0)
    v_mul_f32          v$(MERGE_T0+2), s70, v$(MERGE_T0+2)
    v_exp_f32          v$(MERGE_T0+2), v$(MERGE_T0+2)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*\h+1)
    v_cndmask_b32      v$(MERGE_T0+1), 0, v$(MERGE_T0+1), vcc
    v_cmp_lt_f32       vcc, 0, v$(BUF_A+2)
    v_cndmask_b32      v$(MERGE_T0+2), 0, v$(MERGE_T0+2), vcc
    v_mov_b32          v$(ML_BASE+2*\h), v$(MERGE_T0)
    v_mul_f32          v$(ML_BASE+2*\h+1), v$(ML_BASE+2*\h+1), v$(MERGE_T0+1)
    v_fma_f32          v$(ML_BASE+2*\h+1), v$(BUF_A+2), v$(MERGE_T0+2), v$(ML_BASE+2*\h+1)
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*\h+j), v$(O_BASE+8*\h+j), v$(MERGE_T0+1)
    v_fma_f32          v$(O_BASE+8*\h+j), v$(BUF_A+4+j), v$(MERGE_T0+2), v$(O_BASE+8*\h+j)
.endfor
.endm

; Helper: emit full D=128 or D=256 section
.macro fa_emit_dim_section dim, dtag
\dtag()_entry:
.if SKIP_LOOP > 0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \dtag()_start
.if SKIP_LOOP == 2
    s_and_b32          s76, s10, 3
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc0     \dtag()_start
.endif
\dtag()_skip_loop:
.if \dim == 128
    s_cmp_ge_u32       s67, 2
.else
    s_cmp_ge_u32       s67, 4
.endif
    s_cbranch_scc0     \dtag()_start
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
.if \dim == 128
    s_sub_u32          s67, s67, 2
.else
    s_sub_u32          s67, s67, 4
.endif
    s_add_u32          s10, s10, 16
    s_addc_u32         s11, s11, 0
.if \dim == 128
    s_lshl_b32         s88, s84, 1
    s_add_u32          s6, s6, s88
    s_addc_u32         s7, s7, 0
    s_lshl_b32         s89, s85, 1
    s_add_u32          s8, s8, s89
    s_addc_u32         s9, s9, 0
.else
    s_lshl_b32         s88, s84, 2
    s_add_u32          s6, s6, s88
    s_addc_u32         s7, s7, 0
    s_lshl_b32         s89, s85, 2
    s_add_u32          s8, s8, s89
    s_addc_u32         s9, s9, 0
.endif
    s_branch           \dtag()_skip_loop
\dtag()_start:
.endif
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_tail
    fa_issue_kv_load \dtag()_pro, $(BUF_A), 0
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_epi_a
\dtag()_loop:
    fa_issue_kv_load \dtag()_la, $(BUF_B), 1
    fa_compute_slot \dim, \dtag()_ba, $(BUF_A)
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
    s_cbranch_scc1     \dtag()_epi_b
    fa_issue_kv_load \dtag()_lb, $(BUF_A), 1
    fa_compute_slot \dim, \dtag()_bb, $(BUF_B)
    s_sub_u32          s67, s67, 1
    s_cmp_eq_u32       s67, 0
.if SKIP_LOOP > 0
    s_cbranch_scc1     \dtag()_epi_a
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \dtag()_loop
.if SKIP_LOOP == 2
    s_and_b32          s76, s10, 3
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc0     \dtag()_loop
.endif
    v_cmp_ne_u32       vcc, 0xfc00, v$(BUF_B+M_SLOT)
    s_cbranch_vccnz    \dtag()_loop
    s_waitcnt          vmcnt(0)
    v_cmp_ne_u32       vcc, 0xfc00, v$(BUF_A+M_SLOT)
    s_cbranch_vccnz    \dtag()_loop
    s_branch           \dtag()_skip_loop
.else
    s_cbranch_scc0     \dtag()_loop
.endif
\dtag()_epi_a:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_ea, $(BUF_A)
    s_branch           \dtag()_tail
\dtag()_epi_b:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_eb, $(BUF_B)
\dtag()_tail:
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     \dtag()_merge
.if WGX_MODE == 2
.if \dim == 128
    v_and_b32          v$(BUF_A+0), 15, v$(LANE_ID)
    v_lshrrev_b32      v$(BUF_A+1), 4, v$(LANE_ID)
.else
    v_and_b32          v$(BUF_A+0), 31, v$(LANE_ID)
    v_lshrrev_b32      v$(BUF_A+1), 5, v$(LANE_ID)
.endif
    s_sub_u32          s76, s66, 1
    v_min_u32          v$(BUF_A+2), s76, v$(BUF_A+1)
    v_lshlrev_b32      v$(BUF_A+3), 4, v$(BUF_A+0)
    v_mul_lo_u32       v$(K_OFF), v$(BUF_A+2), s36
    v_add_nc_u32       v$(K_OFF), v$(K_OFF), v$(BUF_A+3)
    v_mul_lo_u32       v$(V_OFF), v$(BUF_A+2), s39
    v_add_nc_u32       v$(V_OFF), v$(V_OFF), v$(BUF_A+3)
    v_lshlrev_b32      v$(M_OFF), 1, v$(BUF_A+2)
.else
.if \dim == 128
    v_lshrrev_b32      v$(T0), 4, v$(LANE_ID)
.else
    v_lshrrev_b32      v$(T0), 5, v$(LANE_ID)
.endif
    v_cmp_gt_u32       vcc, s66, v$(T0)
    s_and_saveexec_b64 s[80:81], vcc
.endif
.if IS_Q8
    s_clause           0x3
    global_load_u16    v$(BUF_B+0), v$(KD_OFF), s[6:7] offset:0
    global_load_b64    v[$(BUF_B+1):$(BUF_B+2)], v$(KQ_OFF), s[6:7] offset:0
    global_load_u16    v$(BUF_B+3), v$(VD_OFF), s[8:9] offset:0
    global_load_b64    v[$(BUF_B+4):$(BUF_B+5)], v$(VQ_OFF), s[8:9] offset:0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \dtag()_t_nm
    global_load_u16    v$(BUF_B+6), v$(M_OFF), s[10:11] offset:0
.else
    s_clause           0x1
    global_load_b128   v[$(BUF_B+0):$(BUF_B+3)], v$(K_OFF), s[6:7] offset:0
    global_load_b128   v[$(BUF_B+4):$(BUF_B+7)], v$(V_OFF), s[8:9] offset:0
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     \dtag()_t_nm
    global_load_u16    v$(BUF_B+8), v$(M_OFF), s[10:11] offset:0
.endif
\dtag()_t_nm:
    s_waitcnt          vmcnt(0)
    fa_compute_slot \dim, \dtag()_tb, $(BUF_B), 1
.if WGX_MODE != 2
    s_mov_b64          exec, s[80:81]
.endif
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
.if (WGX_MODE == 2) || (WGX_MODE == 3)
    s_mov_b32          s48, s2             ; wgid_x = split_idx * groups_per_kv + g_idx
.else
    s_mov_b32          s51, s2             ; split_idx = wgid_x
.endif

    s_load_b512        s[4:19],  s[0:1], 0x00
    s_load_b512        s[20:35], s[0:1], 0x40
    s_load_b256        s[36:43], s[0:1], 0x80
    s_load_b128        s[44:47], s[0:1], 0xa0
    s_load_b128        s[60:63], s[0:1], 0xb0
    s_waitcnt          lgkmcnt(0)

    v_mov_b32          v$(LANE_ID), v0     ; lane_id

.if WGX_MODE == 1
    s_lshl_b32         s53, s49, 3
.elif WGX_MODE == 0
.if GQA == 2
    s_lshl_b32         s53, s49, 1
.else
    s_mul_i32          s53, s49, $(GQA)
.endif
.elif WGX_MODE == 2
    s_cmp_eq_u32       s21, 8
    s_cbranch_scc0     g_rk4
    s_and_b32          s52, s48, 1
    s_lshr_b32         s51, s48, 1
    s_branch           g_dec_done
g_rk4:
    s_mov_b32          s52, 0
    s_mov_b32          s51, s48
g_dec_done:
    s_mul_i32          s53, s49, s21
    s_lshl_b32         s76, s52, 2
    s_add_u32          s53, s53, s76
.else
    s_cmp_eq_u32       s21, 6
    s_cbranch_scc0     g_rk3
    s_and_b32          s52, s48, 1
    s_lshr_b32         s51, s48, 1
    s_branch           g_dec_done
g_rk3:
    s_mov_b32          s52, 0
    s_mov_b32          s51, s48
g_dec_done:
    s_mul_i32          s53, s49, s21
    s_mul_i32          s76, s52, 3
    s_add_u32          s53, s53, s76
.endif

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

.if WGX_MODE == 1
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
.if WGX_MODE == 1
    ptr_add_mul s6, s7, s52, s37
.else
    ptr_add_mul s6, s7, s49, s37
.endif
    ptr_add_mul s6, s7, s54, s38
    ptr_add_mul s8, s9, s64, s39
.if WGX_MODE == 1
    ptr_add_mul s8, s9, s56, s40
.else
    ptr_add_mul s8, s9, s49, s40
.endif
    ptr_add_mul s8, s9, s55, s41
.if WGX_MODE == 2
    s_and_b32          s76, s27, 1
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     mask_ptr_done
    ptr_add_mul s10, s11, s57, s44
    s_lshl_b32         s76, s64, 1
    s_add_u32          s10, s10, s76
    s_addc_u32         s11, s11, 0
mask_ptr_done:
.else
    s_lshl_b32         s76, s64, 1
    s_lshr_b32         s77, s64, 31
    s_add_u32          s10, s10, s76
    s_addc_u32         s11, s11, s77
    ptr_add_mul s10, s11, s57, s44
.endif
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

    s_mov_b32          s70, 0x3fb8aa3b     ; LOG2_E
    s_mov_b32          s71, 0x4038aa3b     ; 2 * LOG2_E
    s_mov_b32          s86, 0xc1a00000     ; -20.0f
    s_mov_b32          s87, 0x41a00000     ;  20.0f
    s_sub_u32          s66, s65, s64       ; n_kv_split

.for r, $(O_BASE), $(O_BASE + 8 * GQA)
    v_mov_b32          v$(r), 0
.endfor
.for h, 0, $(GQA)
    v_mov_b32          v$(ML_BASE+2*h), 0xff800000
    v_mov_b32          v$(ML_BASE+2*h+1), 0
.endfor

.if O_AFTER_TMP
    s_cmp_eq_u32       s66, 0
    s_cbranch_scc1     out_store
.endif
    s_cmp_eq_u32       s16, 256
    s_cbranch_scc1     map_d256
    v_and_b32          v$(MAP_D), 15, v$(LANE_ID)
    v_lshrrev_b32      v$(MAP_G), 4, v$(LANE_ID)
    s_lshl_b32         s84, s36, 2
    s_lshl_b32         s85, s39, 2
    s_mov_b32          s83, 8
    s_lshr_b32         s67, s66, 2
    s_and_b32          s66, s66, 3
    s_branch           map_done
map_d256:
    v_and_b32          v$(MAP_D), 31, v$(LANE_ID)
    v_lshrrev_b32      v$(MAP_G), 5, v$(LANE_ID)
    s_lshl_b32         s84, s36, 1
    s_lshl_b32         s85, s39, 1
    s_mov_b32          s83, 4
    s_lshr_b32         s67, s66, 1
    s_and_b32          s66, s66, 1
map_done:

.if IS_Q8
    v_lshrrev_b32      v$(Q_OFF), 2, v$(MAP_D)
    v_and_b32          v$(Q_OFF+1), 3, v$(MAP_D)
    v_mul_lo_u32       v$(Q_OFF), v$(Q_OFF), 34
    v_lshlrev_b32      v$(Q_OFF+1), 3, v$(Q_OFF+1)
    v_add_nc_u32       v$(Q_OFF+1), 2, v$(Q_OFF+1)
    v_mul_lo_u32       v$(KD_OFF), v$(MAP_G), s36
    v_add_nc_u32       v$(KD_OFF), v$(KD_OFF), v$(Q_OFF)
    v_add_nc_u32       v$(KQ_OFF), v$(KD_OFF), v$(Q_OFF+1)
    v_mul_lo_u32       v$(VD_OFF), v$(MAP_G), s39
    v_add_nc_u32       v$(VD_OFF), v$(VD_OFF), v$(Q_OFF)
    v_add_nc_u32       v$(VQ_OFF), v$(VD_OFF), v$(Q_OFF+1)
    v_lshlrev_b32      v$(M_OFF), 1, v$(MAP_G)
    v_lshlrev_b32      v$(Q_OFF), 5, v$(MAP_D)
.else
    v_lshlrev_b32      v$(Q_OFF), 4, v$(MAP_D)
    v_mul_lo_u32       v$(K_OFF), v$(MAP_G), s36
    v_add_nc_u32       v$(K_OFF), v$(K_OFF), v$(Q_OFF)
    v_mul_lo_u32       v$(V_OFF), v$(MAP_G), s39
    v_add_nc_u32       v$(V_OFF), v$(V_OFF), v$(Q_OFF)
    v_lshlrev_b32      v$(M_OFF), 1, v$(MAP_G)
    v_lshlrev_b32      v$(Q_OFF), 5, v$(MAP_D)
.endif

.for h, 0, $(GQA)
    s_clause           0x1
    global_load_b128   v[$(Q_TMP+0):$(Q_TMP+3)], v$(Q_OFF), s[4:5] offset:0
    global_load_b128   v[$(Q_TMP+4):$(Q_TMP+7)], v$(Q_OFF), s[4:5] offset:16
.if h < (GQA - 1)
    s_add_u32          s4, s4, s34
    s_addc_u32         s5, s5, 0
.endif
    s_waitcnt          vmcnt(0)
.for j, 0, 8
    v_mul_f32          v$(Q_TMP+j), s28, v$(Q_TMP+j)
.endfor
.for k, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(4*h+k), v$(Q_TMP+2*k), v$(Q_TMP+2*k+1)
.endfor
.endfor

    s_cmp_eq_u32       s16, 256
    s_cbranch_scc1     d256_entry

    fa_emit_dim_section 128, d128
    fa_emit_dim_section 256, d256

out_store:
    v_lshlrev_b32      v$(BUF_A), 5, v$(LANE_ID)
    s_mov_b32          s78, 0xffff
    s_mov_b32          s79, 0xffffffff
    s_cmp_eq_u32       s16, 256
    s_cselect_b32      s78, s79, s78

    s_and_b32          s76, s27, 64
    s_cmp_eq_u32       s76, 0
    s_cbranch_scc1     out_nosplit
.for h, 0, $(GQA)
.if SPLIT_SKIP_EMPTY
    s_mov_b32          exec_lo, 1
    s_mov_b32          exec_hi, 0
    v_mov_b32          v$(BUF_A+1), 0
    global_store_b64   v$(BUF_A+1), v[$(ML_BASE+2*h):$(ML_BASE+2*h+1)], s[14:15] offset:0
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*h+1)
    s_cbranch_vccz     sp_skip_o$(h)
    s_mov_b32          exec_lo, s78
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)], s[14:15] offset:8
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)], s[14:15] offset:24
sp_skip_o$(h):
.else
    s_mov_b32          exec_lo, s78
    s_mov_b32          exec_hi, 0
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)], s[14:15] offset:8
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)], s[14:15] offset:24
    s_mov_b32          exec_lo, 1
    v_mov_b32          v$(BUF_A+1), 0
    global_store_b64   v$(BUF_A+1), v[$(ML_BASE+2*h):$(ML_BASE+2*h+1)], s[14:15] offset:0
.endif
.if h < (GQA - 1)
    s_add_u32          s14, s14, s58
    s_addc_u32         s15, s15, 0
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
.if GQA == 8
    s_load_b256        s[80:87], s[12:13], 0x0
.elif GQA == 6
    s_load_b128        s[80:83], s[12:13], 0x0
    s_load_b64         s[84:85], s[12:13], 0x10
.elif GQA == 4
    s_load_b128        s[80:83], s[12:13], 0x0
.elif GQA == 3
    s_load_b64         s[80:81], s[12:13], 0x0
    s_load_b32         s82, s[12:13], 0x8
.else
    s_load_b64         s[80:81], s[12:13], 0x0
.endif
    s_waitcnt          lgkmcnt(0)
.for h, 0, $(GQA)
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
    s_mov_b32          exec_hi, 0
.for h, 0, $(GQA)
    v_rcp_f32          v$(BUF_A+3), v$(ML_BASE+2*h+1)
    v_cmp_lt_f32       vcc, 0, v$(ML_BASE+2*h+1)
    v_cndmask_b32      v$(BUF_A+3), 0, v$(BUF_A+3), vcc
.for j, 0, 8
    v_mul_f32          v$(O_BASE+8*h+j), v$(O_BASE+8*h+j), v$(BUF_A+3)
.endfor
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h):$(O_BASE+8*h+3)], s[14:15] offset:0
    global_store_b128  v$(BUF_A), v[$(O_BASE+8*h+4):$(O_BASE+8*h+7)], s[14:15] offset:16
.if h < (GQA - 1)
    s_add_u32          s14, s14, s58
    s_addc_u32         s15, s15, 0
.endif
.endfor
    s_endpgm

; =============================================================================
; Outlined Subroutines (keep inner loops compact inside 32 KB L0 I-cache)
; =============================================================================
sub_slot_a:
    fa_compute_slot_body sub_a, $(BUF_A), 0
    s_setpc_b64        s[$(CALL_S):$(CALL_S+1)]

sub_slot_b:
    fa_compute_slot_body sub_b, $(BUF_B), 0
    s_setpc_b64        s[$(CALL_S):$(CALL_S+1)]

.if WGX_MODE == 2
sub_slot_b_tail:
    fa_compute_slot_body sub_bt, $(BUF_B), 1
    s_setpc_b64        s[$(CALL_S):$(CALL_S+1)]
.endif
