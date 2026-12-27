; Quantization-neutral RDNA 3.5 (gfx1150) Wave64 Zero-LDS Fused Dense K256_T16
; gate + up + SwiGLU/GeGLU -> Q8_1 (N=1)
;
; Instantiated by setting:
;   .setstr MC_QUANT, "q4_k" | "q5_k" | "iq4_xs"
;   .include "inc/algo/mm_gate_up_glu_t16_w64_k256_rdna35.inc"

.ifndef MC_QUANT
    .error "mm_gate_up_glu_t16_w64_k256_rdna35.inc: caller must define .setstr MC_QUANT"
.endif

.arch gfx1150
.wave64
.wgp_mode
.wg_dims 1

.include "../mm_gate_up_glu_t16_rdna35_w64_common.inc"
.include "../quant/$(MC_QUANT).inc"

    GLU_T16_PROLOGUE
    GLU_T16_Q_INIT

    s_lshr_b32         s41, s30, 8
    v_mov_b32          v0, 0
    v_mov_b32          v1, 0
    v_mov_b32          v2, 0
    v_mov_b32          v3, 0

k_loop:
    GLU_T16_Q_LOAD_X_AND_A0

    GLU_T16_Q_TILE     v0, 18
    GLU_T16_Q_TILE     v1, 44
    GLU_T16_Q_TILE     v2, 46
    GLU_T16_Q_TILE     v3, 0

    GLU_T16_K_STEP     $(Q_SB_RAW_BYTES * 16)
    GLU_T16_EPILOGUE
