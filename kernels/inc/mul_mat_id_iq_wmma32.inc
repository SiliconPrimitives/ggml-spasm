; Shared RDNA4 (gfx1201) Expert-Grouped 64x32x32 BF16 WMMA MUL_MAT_ID IQ* x F32 -> F32
; 4 Wave32s/WG (wg_x = 128), 2x2 waves (each 32x16 = 2x1 WMMAs/k_sub), 7680 B LDS.
; Launch: grid = (((M + 63) / 64) * 128, max_tiles, 1), wg = (128, 1, 1)
;
; Expects caller to define:
;   .equ IQ_BLK_BYTES, <bytes per 256-elem superblock>
;   .equ IQ_HALF_MUL,  <2 | 3 | 14>          (v58 = a_half * IQ_HALF_MUL)
;   .equ IQ_IS_IQ1_M,  <0 | 1>               (optional, default 0)
;   .equ IQ_SCALE_HEX, <f32 hex bits>        (optional: omit when scale factor is 1.0)
;   .macro iq_wmma32_subblock                (loads A+B, sets v[20:23] i8x4 & v1 dl, leaves 2 B loads in flight)

.ifndef IQ_BLK_BYTES
    .error "mul_mat_id_iq_wmma32.inc: caller must define IQ_BLK_BYTES"
.endif
.ifndef IQ_HALF_MUL
    .error "mul_mat_id_iq_wmma32.inc: caller must define IQ_HALF_MUL"
.endif
.ifndef IQ_IS_IQ1_M
.equ IQ_IS_IQ1_M, 0
.endif

.include "mmi_wmma32_common.inc"

.macro iq_i8x4_to_bf16x2_pair src_reg, dst_lo, dst_hi
.for _p, 0, 2
    v_bfe_i32          v4, \src_reg, $(_p * 16), 8
    v_cvt_f32_i32      v4, v4
    v_mul_f32          v4, v4, v1
    v_add_nc_u32       v4, 0x7fff, v4
    v_bfe_i32          v5, \src_reg, $(_p * 16 + 8), 8
    v_cvt_f32_i32      v5, v5
    v_mul_f32          v5, v5, v1
    v_add_nc_u32       v5, 0x7fff, v5
.if _p == 0
    v_perm_b32         \dst_lo, v5, v4, s51
.else
    v_perm_b32         \dst_hi, v5, v4, s51
.endif
.endr
.endm

MMI32_PROLOGUE_HEAD mode=IQ_LUT, a_half_reg=v12
MMI32_PROLOGUE_B

.if IQ_IS_IQ1_M
    s_mov_b32          s40, 0xf8f8f8f8
    s_mov_b32          s41, 0x01010101
    s_mov_b32          s42, 0x80808080
.else
    s_mov_b32          s40, 0x00204081
    s_mov_b32          s41, 0x01010101
    s_mov_b32          s42, 0xff
.endif
.ifdef IQ_SCALE_HEX
    s_mov_b32          s43, 0x$(IQ_SCALE_HEX:x)
.endif
    v_lshlrev_b32      v57, 2, v12         ; a_half * 4
.if IQ_HALF_MUL == 2
    v_lshlrev_b32      v58, 1, v12         ; a_half * 2
.else
    v_mul_lo_u32       v58, IQ_HALF_MUL, v12
.endif

    s_mov_b32          s51, 0x07060302     ; BF16 pack perm
    s_lshr_b32         s12, s24, 3         ; n_sb = K / 256
sb_loop:
.if IQ_IS_IQ1_M
    global_load_b64    v[16:17], v10, s[16:17] offset:48 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_bfe_u32          v56, v16, 12, 4
    v_lshrrev_b32      v2, 24, v16
    v_and_b32          v2, 0x00f0, v2
    v_or_b32           v56, v56, v2
    v_lshrrev_b32      v2, 4, v17
    v_and_b32          v2, 0x0f00, v2
    v_or_b32           v56, v56, v2
    v_lshrrev_b32      v2, 16, v17
    v_and_b32          v2, 0xf000, v2
    v_or_b32           v56, v56, v2
    v_cvt_f32_f16      v56, v56
    v_mul_f32          v56, s43, v56
.else
    global_load_u16    v56, v10, s[16:17] offset:0 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_f32_f16      v56, v56
.ifdef IQ_SCALE_HEX
    v_mul_f32          v56, s43, v56
.endif
.endif
    s_mov_b32          s14, 0              ; ib = 0..7
ib_loop:
    iq_wmma32_subblock

    ; Convert 16 signed i8 weights in v[20:23] -> 16 bf16 -> LDS A_tile
    iq_i8x4_to_bf16x2_pair v20, v6, v7
    iq_i8x4_to_bf16x2_pair v21, v8, v9
    ds_store_b128      v13, v[6:9] offset:0
    iq_i8x4_to_bf16x2_pair v22, v6, v7
    iq_i8x4_to_bf16x2_pair v23, v8, v9
    ds_store_b128      v13, v[6:9] offset:16

    ; Wait for B loads, convert 8 F32 -> 8 BF16 -> LDS B_tile, barrier, 4x BF16 WMMA
    s_wait_loadcnt     0
.for k, 0, 4
    v_add_nc_u32       v$(48 + k*2), 0x7fff, v$(48 + k*2)
    v_add_nc_u32       v$(49 + k*2), 0x7fff, v$(49 + k*2)
    v_perm_b32         v$(6 + k), v$(49 + k*2), v$(48 + k*2), s51
.endr
    ds_store_b128      v28, v[6:9] offset:0
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
.for ksub, 0, 2
    ds_load_b128       v[16:19], v14 offset:$(ksub * 32)
    ds_load_b128       v[20:23], v14 offset:$(1280 + ksub * 32)
    ds_load_b128       v[24:27], v15 offset:$(ksub * 32)
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[20:23], v[24:27], v[40:47]
.endr
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_add_co_u32       s14, s14, 1
    s_cmp_lt_u32       s14, 8
    s_cbranch_scc1     ib_loop

    s_add_co_u32       s16, s16, IQ_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0
    s_sub_co_u32       s12, s12, 1
    s_cmp_gt_u32       s12, 0
    s_cbranch_scc1     sb_loop

MMI32_EPILOGUE
