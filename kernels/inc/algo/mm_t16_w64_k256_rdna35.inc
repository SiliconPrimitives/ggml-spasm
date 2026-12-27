; Quantization-neutral RDNA 3.5 (gfx1150) Wave64 Zero-LDS Multi-Column (1..4 cols)
; MUL_MAT K256_T16 x Q8_1 -> F32
;
; Instantiated by setting:
;   .setstr MC_QUANT, "q4_k" | "q5_k" | "q6_k" | "iq4_xs"
;   .include "inc/algo/mm_t16_w64_k256_rdna35.inc"

.ifndef MC_QUANT
    .error "mm_t16_w64_k256_rdna35.inc: caller must define .setstr MC_QUANT"
.endif

.arch gfx1150
.wave64
.wgp_mode
.wg_dims 3

.include "../mm_t16_q8_1_rdna35_w64_common.inc"
.include "../quant/$(MC_QUANT).inc"

    T16_PROLOGUE_4COL  1, 0
    T16_Q_INIT

    s_lshr_b32         s41, s24, 8
    v_mov_b32          v0,  0
    v_mov_b32          v1,  0
    v_mov_b32          v2,  0
    v_mov_b32          v3,  0

    s_cmp_eq_u32       s50, 1
    s_cbranch_scc1     loop_n1
    s_cmp_eq_u32       s50, 2
    s_cbranch_scc1     loop_n2
    s_cmp_eq_u32       s50, 3
    s_cbranch_scc1     loop_n3

.for _k, 0, 4
.set _nc, 4 - _k
loop_n$(_nc):
    T16_Q_LOAD_AND_UNPACK

    T16_Q_DOT_COL      0, 18, 20
    .if _nc >= 2
    T16_Q_DOT_COL      1, 52, 58
    .endif
    .if _nc >= 3
    T16_Q_DOT_COL      2, 54, 60
    .endif
    .if _nc >= 4
    T16_Q_DOT_COL      3, 56, 62
    .endif

    s_add_u32          s16, s16, $(Q_SB_RAW_BYTES * 16)
    s_addc_u32         s17, s17, 0
    T16_ADVANCE_COL_PTRS $(_nc), 256, 64
    s_sub_u32          s41, s41, 1
    s_cmp_gt_u32       s41, 0
    s_cbranch_scc1     loop_n$(_nc)
    s_branch           reduce_store
.endfor

    T16_REDUCE_STORE_4COL v40, 1, 0
