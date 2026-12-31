; Shared macro library for RDNA 3.5 (gfx1150) GQA & Sparse WMMA FlashAttention
; kernels (D=256 and D=512, F16 / Q8_0 / Q4_0 K & V).
.once

; =============================================================================
; K-path helpers
; =============================================================================

; Permute 4 packed F16 VGPRs across wave halves (s66 = mask_half1) and WMMA-FMA
.macro fa_k_perm_fma src, acc
.if ARCH_IS_RDNA35
    v_permlanex16_b32  v52, v$(\src+0), s70, s71
    v_permlanex16_b32  v53, v$(\src+1), s70, s71
    v_permlanex16_b32  v54, v$(\src+2), s70, s71
    v_permlanex16_b32  v55, v$(\src+3), s70, s71
    v_cndmask_b32      v48, v$(\src+0), v52, vcc_lo
    v_cndmask_b32      v52, v52, v$(\src+0), vcc_lo
    v_cndmask_b32      v49, v$(\src+1), v53, vcc_lo
    v_cndmask_b32      v53, v53, v$(\src+1), vcc_lo
    v_cndmask_b32      v50, v$(\src+2), v54, vcc_lo
    v_cndmask_b32      v54, v54, v$(\src+2), vcc_lo
    v_cndmask_b32      v51, v$(\src+3), v55, vcc_lo
    v_cndmask_b32      v55, v55, v$(\src+3), vcc_lo
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[48:55], v[56:63], v[$(\acc):$(\acc+7)]
.else
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[$(\src):$(\src+3)], v[56:59], v[$(\acc):$(\acc+7)]
.endif
.endm

; Dequantize 2x i32 (8x i8) in (q0, q1) with pk_f16 scale sc -> 4x packed f16 v[44:47]
.macro fa_k_dequant_q8 q0, q1, sc
    v_xor_b32          v77, 0x80808080, \q0
    v_perm_b32         v44, s101, v77, s102
    v_perm_b32         v45, s101, v77, s103
    v_pk_add_f16       v44, v44, s105
    v_pk_add_f16       v45, v45, s105
    v_pk_mul_f16       v44, v44, \sc
    v_pk_mul_f16       v45, v45, \sc
    v_xor_b32          v77, 0x80808080, \q1
    v_perm_b32         v46, s101, v77, s102
    v_perm_b32         v47, s101, v77, s103
    v_pk_add_f16       v46, v46, s105
    v_pk_add_f16       v47, v47, s105
    v_pk_mul_f16       v46, v46, \sc
    v_pk_mul_f16       v47, v47, \sc
.endm

; Dequantize Q4_0 nibbles (lo if shift==0, hi if shift==4) in (q0, q1) with pk_f16 scale sc -> v[44:47]
.macro fa_k_dequant_q4 q0, q1, sc, shift
.if \shift == 0
    v_and_b32          v77, 0x0f0f0f0f, \q0
.else
    v_lshrrev_b32      v77, 4, \q0
    v_and_b32          v77, 0x0f0f0f0f, v77
.endif
    v_perm_b32         v44, s101, v77, s102
    v_perm_b32         v45, s101, v77, s103
    v_pk_add_f16       v44, v44, s104
    v_pk_add_f16       v45, v45, s104
    v_pk_mul_f16       v44, v44, \sc
    v_pk_mul_f16       v45, v45, \sc
.if \shift == 0
    v_and_b32          v77, 0x0f0f0f0f, \q1
.else
    v_lshrrev_b32      v77, 4, \q1
    v_and_b32          v77, 0x0f0f0f0f, v77
.endif
    v_perm_b32         v46, s101, v77, s102
    v_perm_b32         v47, s101, v77, s103
    v_pk_add_f16       v46, v46, s104
    v_pk_add_f16       v47, v47, s104
    v_pk_mul_f16       v46, v46, \sc
    v_pk_mul_f16       v47, v47, \sc
.endm

; Double-buffered 2x-rolled F16 K WMMA fast path (preserves full double-buffering)
;   is_sparse : 0 (s[6:7]+v6, s[60:61]+v6) or 1 (s[6:7]+v6, s[6:7]+v72)
;   has_early : kept for signature compatibility (loop exits cleanly at s84)
.macro fa_wmma_k_f16_fast is_sparse, has_early=1
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
    s_mov_b32          s91, 16
    global_load_b128   v[32:35], v6, s[6:7] offset:0
.if \is_sparse
    global_load_b128   v[36:39], v72, s[6:7] offset:0
.else
    global_load_b128   v[36:39], v6, s[60:61] offset:0
.endif
    ds_load_b128       v[56:59], v79 offset:0
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:16
.endif
kf16_loop:
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kf16_last_even
    global_load_b128   v[40:43], v6, s[6:7] offset:32
.if \is_sparse
    global_load_b128   v[44:47], v72, s[6:7] offset:32
.else
    global_load_b128   v[44:47], v6, s[60:61] offset:32
.endif
    ARCH_WAIT_LOAD     2
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 32, 16
    fa_k_perm_fma 36, 24
    ds_load_b128       v[56:59], v79 offset:32
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:48
.endif
    ARCH_S_ADD_U32          s91, s91, 16
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kf16_last_odd
    ARCH_S_ADD_U32          s6, s6, 64
    ARCH_S_ADDC_U32         s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32          s60, s60, 64
    ARCH_S_ADDC_U32         s61, s61, 0
.endif
    v_add_nc_u32       v79, 64, v79
    global_load_b128   v[32:35], v6, s[6:7] offset:0
.if \is_sparse
    global_load_b128   v[36:39], v72, s[6:7] offset:0
.else
    global_load_b128   v[36:39], v6, s[60:61] offset:0
.endif
    ARCH_WAIT_LOAD     2
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 40, 16
    fa_k_perm_fma 44, 24
    ds_load_b128       v[56:59], v79 offset:0
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:16
.endif
    ARCH_S_ADD_U32          s91, s91, 16
    s_branch           kf16_loop
kf16_last_even:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 32, 16
    fa_k_perm_fma 36, 24
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
kf16_last_odd:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 40, 16
    fa_k_perm_fma 44, 24
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
.endm

; Rolled F16 K tail path (per-lane guarded)
.macro fa_wmma_k_f16_tail is_sparse, branch_end=0
k_f16_tail:
    v_add_nc_u32       v75, s57, v2             ; k0 + lane_m
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo              ; valid_k_lo
    v_add_nc_u32       v76, 16, v75
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo              ; valid_k_hi
.rfor k, ctr=s91, limit=s84, step=16, unroll=1, max=256
.rinit
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
.rbody
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v34, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    s_and_saveexec_b32 s65, s58
    global_load_b128   v[32:35], v6, s[6:7] offset:$(32*k)
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
.if \is_sparse
    global_load_b128   v[36:39], v72, s[6:7] offset:$(32*k)
.else
    global_load_b128   v[36:39], v6, s[60:61] offset:$(32*k)
.endif
    s_mov_b32          exec_lo, s65
    ds_load_b128       v[56:59], v79 offset:$(32*k)
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:$(32*k+16)
.endif
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 32, 16
    fa_k_perm_fma 36, 24
.rstep
    ARCH_S_ADD_U32          s6, s6, 32
    ARCH_S_ADDC_U32         s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32          s60, s60, 32
    ARCH_S_ADDC_U32         s61, s61, 0
.endif
    v_add_nc_u32       v79, 32, v79
.rfini
    s_mov_b64          s[6:7], s[86:87]
.endrfor
.if \branch_end
    s_branch           wmma1_done
.endif
.endm

; Fast full-tile (double-buffered on RDNA 4) + guarded tail Q8_0 K path (32 dims/iter)
.macro fa_wmma_k_q8_path is_sparse, has_q4=0
k_q8_path:
    v_cmp_ne_u32       vcc_lo, 0, v3
    s_mov_b32          s66, vcc_lo              ; mask_half1
.if !\is_sparse
    ARCH_S_ADD_U32     s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cbranch_scc0     k_q8_tail
.endif
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
.if !ARCH_IS_RDNA35
    ; RDNA 4: Double-buffered Q8_0 K (buf A: v[32:39],v40,v41; buf B: v[48:55],v60,v61)
    s_mov_b32          s91, 32
    s_clause           0x5
    global_load_u16    v40, v6, s[6:7] offset:0
    global_load_b64    v[32:33], v7, s[6:7] offset:0
    global_load_b64    v[34:35], v7, s[6:7] offset:16
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:0
    global_load_b64    v[36:37], v15, s[6:7] offset:0
    global_load_b64    v[38:39], v15, s[6:7] offset:16
.else
    global_load_u16    v41, v6, s[60:61] offset:0
    global_load_b64    v[36:37], v7, s[60:61] offset:0
    global_load_b64    v[38:39], v7, s[60:61] offset:16
.endif
    ds_load_b128       v[56:59], v79 offset:0
kq8_loop:
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kq8_last_even
    s_clause           0x5
    global_load_u16    v60, v6, s[6:7] offset:34
    global_load_b64    v[48:49], v7, s[6:7] offset:34
    global_load_b64    v[50:51], v7, s[6:7] offset:50
.if \is_sparse
    global_load_u16    v61, v72, s[6:7] offset:34
    global_load_b64    v[52:53], v15, s[6:7] offset:34
    global_load_b64    v[54:55], v15, s[6:7] offset:50
.else
    global_load_u16    v61, v6, s[60:61] offset:34
    global_load_b64    v[52:53], v7, s[60:61] offset:34
    global_load_b64    v[54:55], v7, s[60:61] offset:50
.endif
    ARCH_WAIT_LOAD     6
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q8 v32, v33, v40
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v36, v37, v41
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q8 v34, v35, v40
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v38, v39, v41
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    v_add_nc_u32       v79, 64, v79
    ds_load_b128       v[56:59], v79 offset:0
    ARCH_S_ADD_U32     s91, s91, 32
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kq8_last_odd
    ARCH_S_ADD_U32     s6, s6, 68
    ARCH_S_ADDC_U32    s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32     s60, s60, 68
    ARCH_S_ADDC_U32    s61, s61, 0
.endif
    s_clause           0x5
    global_load_u16    v40, v6, s[6:7] offset:0
    global_load_b64    v[32:33], v7, s[6:7] offset:0
    global_load_b64    v[34:35], v7, s[6:7] offset:16
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:0
    global_load_b64    v[36:37], v15, s[6:7] offset:0
    global_load_b64    v[38:39], v15, s[6:7] offset:16
.else
    global_load_u16    v41, v6, s[60:61] offset:0
    global_load_b64    v[36:37], v7, s[60:61] offset:0
    global_load_b64    v[38:39], v7, s[60:61] offset:16
.endif
    ARCH_WAIT_LOAD     6
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_k_dequant_q8 v48, v49, v60
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v52, v53, v61
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q8 v50, v51, v60
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v54, v55, v61
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    v_add_nc_u32       v79, 64, v79
    ds_load_b128       v[56:59], v79 offset:0
    ARCH_S_ADD_U32     s91, s91, 32
    s_branch           kq8_loop
kq8_last_even:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q8 v32, v33, v40
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v36, v37, v41
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q8 v34, v35, v40
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v38, v39, v41
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
kq8_last_odd:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_k_dequant_q8 v48, v49, v60
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v52, v53, v61
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q8 v50, v51, v60
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q8 v54, v55, v61
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
.else
    ; RDNA 3.5: Fast unguarded full-tile Q8_0 K with magic FP16 dequant
.rfor b, ctr=s91, limit=s84, step=32, unroll=1, max=256
.rbody
    s_clause           0x5
    global_load_u16    v40, v6, s[6:7] offset:$(34*b)
    global_load_b64    v[32:33], v7, s[6:7] offset:$(34*b)
    global_load_b64    v[34:35], v7, s[6:7] offset:$(34*b+16)
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:$(34*b)
    global_load_b64    v[36:37], v15, s[6:7] offset:$(34*b)
    global_load_b64    v[38:39], v15, s[6:7] offset:$(34*b+16)
.else
    global_load_u16    v41, v6, s[60:61] offset:$(34*b)
    global_load_b64    v[36:37], v7, s[60:61] offset:$(34*b)
    global_load_b64    v[38:39], v7, s[60:61] offset:$(34*b+16)
.endif
    ds_load_b128       v[56:59], v79 offset:$(64*b)
    ds_load_b128       v[60:63], v79 offset:$(64*b+16)
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q8 v32, v33, v40
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q8 v36, v37, v41
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
    ds_load_b128       v[56:59], v79 offset:$(64*b+32)
    ds_load_b128       v[60:63], v79 offset:$(64*b+48)
    fa_k_dequant_q8 v34, v35, v40
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q8 v38, v39, v41
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
.rstep
    ARCH_S_ADD_U32     s6, s6, 34
    ARCH_S_ADDC_U32    s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32     s60, s60, 34
    ARCH_S_ADDC_U32    s61, s61, 0
.endif
    v_add_nc_u32       v79, 64, v79
.rfini
    s_mov_b64          s[6:7], s[86:87]
.endrfor
    s_branch           wmma1_done
.endif
.if !\is_sparse
k_q8_tail:
    v_add_nc_u32       v75, s57, v2
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo              ; valid_k_lo
    v_add_nc_u32       v76, 16, v75
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo              ; valid_k_hi
.rfor b, ctr=s91, limit=s84, step=32, unroll=1, max=256
.rinit
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
.rbody
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v34, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    s_and_saveexec_b32 s65, s58
    global_load_u16    v40, v6, s[6:7] offset:$(34*b)
    global_load_b64    v[32:33], v7, s[6:7] offset:$(34*b)
    global_load_b64    v[34:35], v7, s[6:7] offset:$(34*b+16)
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_u16    v41, v6, s[60:61] offset:$(34*b)
    global_load_b64    v[36:37], v7, s[60:61] offset:$(34*b)
    global_load_b64    v[38:39], v7, s[60:61] offset:$(34*b+16)
    s_mov_b32          exec_lo, s65
    ds_load_b128       v[56:59], v79 offset:$(64*b)
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:$(64*b+16)
.endif
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q8 v32, v33, v40
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q8 v36, v37, v41
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
    ds_load_b128       v[56:59], v79 offset:$(64*b+32)
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:$(64*b+48)
.endif
    fa_k_dequant_q8 v34, v35, v40
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q8 v38, v39, v41
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
.rstep
    ARCH_S_ADD_U32     s6, s6, 34
    ARCH_S_ADDC_U32    s7, s7, 0
    ARCH_S_ADD_U32     s60, s60, 34
    ARCH_S_ADDC_U32    s61, s61, 0
    v_add_nc_u32       v79, 64, v79
.rfini
    s_mov_b64          s[6:7], s[86:87]
.endrfor
.if \has_q4
    s_branch           wmma1_done
.endif
.endif
.endm

; Fast full-tile (double-buffered on RDNA 4) + guarded tail Q4_0 K path (dense & sparse, D<=512)
.macro fa_wmma_k_q4_path is_sparse
k_q4_path:
    v_cmp_ne_u32       vcc_lo, 0, v3
    s_mov_b32          s66, vcc_lo              ; mask_half1
.if !\is_sparse
    ARCH_S_ADD_U32     s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cbranch_scc0     k_q4_tail
.endif
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
.if !ARCH_IS_RDNA35
    ; RDNA 4: Double-buffered Q4_0 K (buf A: v[32:33],v[36:37],v40,v41; buf B: v[48:49],v[52:53],v60,v61)
    s_mov_b32          s91, 32
    s_clause           0x3
    global_load_u16    v40, v6, s[6:7] offset:0
    global_load_b64    v[32:33], v7, s[6:7] offset:0
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:0
    global_load_b64    v[36:37], v15, s[6:7] offset:0
.else
    global_load_u16    v41, v6, s[60:61] offset:0
    global_load_b64    v[36:37], v7, s[60:61] offset:0
.endif
    ds_load_b128       v[56:59], v79 offset:0
kq4_loop:
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kq4_last_even
    s_clause           0x3
    global_load_u16    v60, v6, s[6:7] offset:18
    global_load_b64    v[48:49], v7, s[6:7] offset:18
.if \is_sparse
    global_load_u16    v61, v72, s[6:7] offset:18
    global_load_b64    v[52:53], v15, s[6:7] offset:18
.else
    global_load_u16    v61, v6, s[60:61] offset:18
    global_load_b64    v[52:53], v7, s[60:61] offset:18
.endif
    ARCH_WAIT_LOAD     4
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q4 v32, v33, v40, 0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v36, v37, v41, 0
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q4 v32, v33, v40, 4
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v36, v37, v41, 4
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    v_add_nc_u32       v79, 64, v79
    ds_load_b128       v[56:59], v79 offset:0
    ARCH_S_ADD_U32     s91, s91, 32
    s_cmp_ge_u32       s91, s84
    s_cbranch_scc1     kq4_last_odd
    ARCH_S_ADD_U32     s6, s6, 36
    ARCH_S_ADDC_U32    s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32     s60, s60, 36
    ARCH_S_ADDC_U32    s61, s61, 0
.endif
    s_clause           0x3
    global_load_u16    v40, v6, s[6:7] offset:0
    global_load_b64    v[32:33], v7, s[6:7] offset:0
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:0
    global_load_b64    v[36:37], v15, s[6:7] offset:0
.else
    global_load_u16    v41, v6, s[60:61] offset:0
    global_load_b64    v[36:37], v7, s[60:61] offset:0
.endif
    ARCH_WAIT_LOAD     4
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_k_dequant_q4 v48, v49, v60, 0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v52, v53, v61, 0
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q4 v48, v49, v60, 4
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v52, v53, v61, 4
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    v_add_nc_u32       v79, 64, v79
    ds_load_b128       v[56:59], v79 offset:0
    ARCH_S_ADD_U32     s91, s91, 32
    s_branch           kq4_loop
kq4_last_even:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q4 v32, v33, v40, 0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v36, v37, v41, 0
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q4 v32, v33, v40, 4
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v36, v37, v41, 4
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
kq4_last_odd:
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_k_dequant_q4 v48, v49, v60, 0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v52, v53, v61, 0
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    ds_load_b128       v[56:59], v79 offset:32
    fa_k_dequant_q4 v48, v49, v60, 4
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
    fa_k_dequant_q4 v52, v53, v61, 4
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[56:59], v[24:31]
    s_mov_b64          s[6:7], s[86:87]
    s_branch           wmma1_done
.else
.rfor b, ctr=s91, limit=s84, step=32, unroll=1, max=256
.rbody
    s_clause           0x3
    global_load_u16    v40, v6, s[6:7] offset:$(18*b)
    global_load_b64    v[32:33], v7, s[6:7] offset:$(18*b)
.if \is_sparse
    global_load_u16    v41, v72, s[6:7] offset:$(18*b)
    global_load_b64    v[36:37], v15, s[6:7] offset:$(18*b)
.else
    global_load_u16    v41, v6, s[60:61] offset:$(18*b)
    global_load_b64    v[36:37], v7, s[60:61] offset:$(18*b)
.endif
    ds_load_b128       v[56:59], v79 offset:$(64*b)
    ds_load_b128       v[60:63], v79 offset:$(64*b+16)
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q4 v32, v33, v40, 0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q4 v36, v37, v41, 0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
    ds_load_b128       v[56:59], v79 offset:$(64*b+32)
    ds_load_b128       v[60:63], v79 offset:$(64*b+48)
    fa_k_dequant_q4 v32, v33, v40, 4
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q4 v36, v37, v41, 4
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
.rstep
    ARCH_S_ADD_U32     s6, s6, 18
    ARCH_S_ADDC_U32    s7, s7, 0
.if !\is_sparse
    ARCH_S_ADD_U32     s60, s60, 18
    ARCH_S_ADDC_U32    s61, s61, 0
.endif
    v_add_nc_u32       v79, 64, v79
.rfini
    s_mov_b64          s[6:7], s[86:87]
.endrfor
.if !\is_sparse
    s_branch           wmma1_done
.endif
.endif
.if !\is_sparse
k_q4_tail:
    v_add_nc_u32       v75, s57, v2
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo              ; valid_k_lo
    v_add_nc_u32       v76, 16, v75
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo              ; valid_k_hi
.rfor b, ctr=s91, limit=s84, step=32, unroll=1, max=256
.rinit
    s_mov_b64          s[86:87], s[6:7]
    v_mov_b32          v79, v8
.rbody
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    s_and_saveexec_b32 s65, s58
    global_load_u16    v40, v6, s[6:7] offset:$(18*b)
    global_load_b64    v[32:33], v7, s[6:7] offset:$(18*b)
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_u16    v41, v6, s[60:61] offset:$(18*b)
    global_load_b64    v[36:37], v7, s[60:61] offset:$(18*b)
    s_mov_b32          exec_lo, s65
    ds_load_b128       v[56:59], v79 offset:$(64*b)
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:$(64*b+16)
.endif
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_DS       0
    v_pack_b32_f16     v40, v40, v40
    v_pack_b32_f16     v41, v41, v41
    fa_k_dequant_q4 v32, v33, v40, 0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q4 v36, v37, v41, 0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
    ds_load_b128       v[56:59], v79 offset:$(64*b+32)
.if ARCH_IS_RDNA35
    ds_load_b128       v[60:63], v79 offset:$(64*b+48)
.endif
    fa_k_dequant_q4 v32, v33, v40, 4
    ARCH_WAIT_DS       0
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 16
    fa_k_dequant_q4 v36, v37, v41, 4
    s_mov_b32          vcc_lo, s66
    fa_k_perm_fma 44, 24
.rstep
    ARCH_S_ADD_U32     s6, s6, 18
    ARCH_S_ADDC_U32    s7, s7, 0
    ARCH_S_ADD_U32     s60, s60, 18
    ARCH_S_ADDC_U32    s61, s61, 0
    v_add_nc_u32       v79, 64, v79
.rfini
    s_mov_b64          s[6:7], s[86:87]
.endrfor
.endif
.endm

; =============================================================================
; Softmax / O-rescale / P-pack helpers
; =============================================================================

; Outlined O-rescale subroutine body (emit once after epilogue_exit)
.macro fa_wmma_o_rescale_sub
fa_o_rescale_sub:
.for d, 0, 16
    s_cmp_ge_u32       $(16*d), s85
    s_cbranch_scc1     fa_o_rescale_ret
.for j, 0, 8, 2
    v_dual_mul_f32     v$(80+8*d+j), v50, v$(80+8*d+j) :: v_dual_mul_f32 v$(80+8*d+j+1), v51, v$(80+8*d+j+1)
.endfor
.endfor
fa_o_rescale_ret:
    s_setpc_b64        s[86:87]
.endm

; Call outlined O-rescale subroutine (rescaling v[80:207] by (v50, v51) up to s85)
.macro fa_wmma_o_rescale done_lbl
    s_call_b64         s[86:87], fa_o_rescale_sub
.endm

; Exp(S - m_new), row-sum l, and pack P into WMMA B-operand layout v[16:31]
.macro fa_wmma_exp_and_pack_p
    v_mov_b32          v51, 0
    v_xor_b32          v54, 0x80000000, v49
    v_mul_f32          v54, s72, v54
    s_mov_b32          vcc_lo, s66
.for r, 16, 32
    v_fma_f32          v$(r), v$(r), s72, v54
    v_exp_f32          v$(r), v$(r)
    v_cndmask_b32      v$(r), v$(r), v52, vcc_lo
    v_add_f32          v51, v51, v$(r)
.endfor
    v_permlanex16_b32  v53, v51, s70, s71
    v_add_f32          v51, v51, v53
    v_add_f32          v5, v5, v51

.if ARCH_IS_RDNA35
    v_cmp_ne_u32       vcc_lo, 0, v3
.for half, 0, 2
.for j, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(40+j), v$(16+8*half+2*j), v$(16+8*half+2*j+1)
.endfor
.for j, 0, 4
    v_permlanex16_b32  v$(44+j), v$(40+j), s70, s71
.endfor
.for j, 0, 4
    v_cndmask_b32      v48, v$(40+j), v$(44+j), vcc_lo
    v_cndmask_b32      v49, v$(44+j), v$(40+j), vcc_lo
    v_perm_b32         v$(16+8*half+2*j), v49, v48, s67
    v_perm_b32         v$(16+8*half+2*j+1), v49, v48, s68
.endfor
.endfor
.else
.for half, 0, 2
.for j, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(16+8*half+j), v$(16+8*half+2*j), v$(16+8*half+2*j+1)
.endfor
.endfor
.endif
.endm

; =============================================================================
; V-path helpers
; =============================================================================

; Permute & store 4x b128 V-tile from buf (32 or 56) into private V_lds (v79), then 4x WMMA into acc_base
.macro fa_v_f16_store_sub buf
vf16_store_\buf:
.for j, 0, 4
    v_perm_b32         v48, v$(\buf+4+j), v$(\buf+j), s67
    v_perm_b32         v49, v$(\buf+4+j), v$(\buf+j), s68
    ds_store_b32       v79, v48 offset:$(160*j)
    ds_store_b32       v79, v49 offset:$(160*j+80)
.endfor
.for j, 0, 4
    v_perm_b32         v50, v$(\buf+12+j), v$(\buf+8+j), s67
    v_perm_b32         v51, v$(\buf+12+j), v$(\buf+8+j), s68
    ds_store_b32       v79, v50 offset:$(160*j+32)
    ds_store_b32       v79, v51 offset:$(160*j+112)
.endfor
    ARCH_WAIT_DS       0
    s_setpc_b64        s[86:87]
.endm

.macro fa_v_f16_store_wmma buf, acc_base
    s_call_b64         s[86:87], vf16_store_\buf
.if ARCH_IS_RDNA35
    ds_load_b128       v[48:51], v9 offset:0
    ds_load_b128       v[52:55], v9 offset:16
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:55], v[16:23], v[$(\acc_base):$(\acc_base+7)]
.else
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:51], v[16:19], v[$(\acc_base):$(\acc_base+7)]
.endif
    ds_load_b128       v[48:51], v9 offset:32
    ds_load_b128       v[52:55], v9 offset:48
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:55], v[24:31], v[$(\acc_base):$(\acc_base+7)]
.else
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:51], v[24:27], v[$(\acc_base):$(\acc_base+7)]
.endif
    ds_load_b128       v[48:51], v9 offset:1280
    ds_load_b128       v[52:55], v9 offset:1296
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:55], v[16:23], v[$(\acc_base+8):$(\acc_base+15)]
.else
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:51], v[16:19], v[$(\acc_base+8):$(\acc_base+15)]
.endif
    ds_load_b128       v[48:51], v9 offset:1312
    ds_load_b128       v[52:55], v9 offset:1328
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:55], v[24:31], v[$(\acc_base+8):$(\acc_base+15)]
.else
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:51], v[24:27], v[$(\acc_base+8):$(\acc_base+15)]
.endif
.else
    ds_load_b128       v[48:51], v9 offset:0
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:51], v[16:19], v[$(\acc_base):$(\acc_base+7)]
    ds_load_b128       v[48:51], v9 offset:32
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc_base):$(\acc_base+7)], v[48:51], v[24:27], v[$(\acc_base):$(\acc_base+7)]
    ds_load_b128       v[48:51], v9 offset:1280
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:51], v[16:19], v[$(\acc_base+8):$(\acc_base+15)]
    ds_load_b128       v[48:51], v9 offset:1312
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc_base+8):$(\acc_base+15)], v[48:51], v[24:27], v[$(\acc_base+8):$(\acc_base+15)]
.endif
.endm

; Double-buffered 8-step F16 V WMMA fast path (32 dims/step = 256 dims)
.macro fa_wmma_v_f16_fast has_early=1
    global_load_b128   v[32:35], v75, s[8:9] offset:0
    global_load_b128   v[36:39], v76, s[8:9] offset:0
    global_load_b128   v[40:43], v77, s[8:9] offset:0
    global_load_b128   v[44:47], v78, s[8:9] offset:0
.for p, 0, 7
.if \has_early
    s_cmp_ge_u32       $(32*(p+1)), s85
    s_cbranch_scc1     vf16_last_$(p)
.endif
.if (p & 1) == 0
    global_load_b128   v[56:59], v75, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[60:63], v76, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[64:67], v77, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[68:71], v78, s[8:9] offset:$(64*(p+1))
    ARCH_WAIT_LOAD     4
    fa_v_f16_store_wmma 32, $(80+16*p)
.else
    global_load_b128   v[32:35], v75, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[36:39], v76, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[40:43], v77, s[8:9] offset:$(64*(p+1))
    global_load_b128   v[44:47], v78, s[8:9] offset:$(64*(p+1))
    ARCH_WAIT_LOAD     4
    fa_v_f16_store_wmma 56, $(80+16*p)
.endif
.endfor
    ARCH_WAIT_LOAD     0
    fa_v_f16_store_wmma 56, 192
    s_branch           wmma2_done
.if \has_early
.for p, 0, 7
vf16_last_$(p):
    ARCH_WAIT_LOAD     0
.if (p & 1) == 0
    fa_v_f16_store_wmma 32, $(80+16*p)
.else
    fa_v_f16_store_wmma 56, $(80+16*p)
.endif
    s_branch           wmma2_done
.endfor
.endif
    fa_v_f16_store_sub 32
    fa_v_f16_store_sub 56
.endm

; 16-step F16 V tail path (16 dims/step, per-lane guarded) using compact s_call_b64 helper
.macro fa_wmma_v_f16_tail
v_f16_tail:
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v77
    s_mov_b32          s60, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v78
    s_mov_b32          s61, vcc_lo
    v_add_nc_u32       v75, s64, v11            ; v_off0_hi = v11 + 16*v_nb1
    v_add_nc_u32       v76, s64, v13            ; v_off1_hi = v13 + 16*v_nb1
    s_mov_b32          s91, 0
.for d, 0, 16
.if d > 0
    s_cmp_ge_u32       $(16*d), s85
    s_cbranch_scc1     vf16_tail_restore
    ARCH_S_ADD_U32          s8, s8, 32
    ARCH_S_ADDC_U32         s9, s9, 0
    ARCH_S_ADD_U32          s91, s91, 32
.endif
    s_call_b64         s[86:87], vf16_tail_step
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(80+8*d):$(87+8*d)], v[40:47], v[16:23], v[$(80+8*d):$(87+8*d)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+8*d):$(87+8*d)], v[48:55], v[24:31], v[$(80+8*d):$(87+8*d)]
.else
    v_wmma_f32_16x16x16_f16 v[$(80+8*d):$(87+8*d)], v[40:43], v[16:19], v[$(80+8*d):$(87+8*d)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+8*d):$(87+8*d)], v[48:51], v[24:27], v[$(80+8*d):$(87+8*d)]
.endif
.endfor
vf16_tail_restore:
    ARCH_S_SUB_U32          s8, s8, s91
    ARCH_S_SUBB_U32         s9, s9, 0
    s_branch           wmma2_done

vf16_tail_step:
    v_dual_mov_b32     v32, 0 :: v_dual_mov_b32 v33, 0
    v_dual_mov_b32     v34, 0 :: v_dual_mov_b32 v35, 0
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    s_and_saveexec_b32 s65, s58
    global_load_b64    v[32:33], v11, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_b64    v[34:35], v13, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s60
    global_load_b64    v[36:37], v75, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s61
    global_load_b64    v[38:39], v76, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    ARCH_WAIT_LOAD     0
    v_perm_b32         v40, v34, v32, s67
    v_perm_b32         v41, v34, v32, s68
    v_perm_b32         v42, v35, v33, s67
    v_perm_b32         v43, v35, v33, s68
    ds_store_b32       v10, v40 offset:0
    ds_store_b32       v10, v41 offset:80
    ds_store_b32       v10, v42 offset:160
    ds_store_b32       v10, v43 offset:240
    v_perm_b32         v44, v38, v36, s67
    v_perm_b32         v45, v38, v36, s68
    v_perm_b32         v46, v39, v37, s67
    v_perm_b32         v47, v39, v37, s68
    ds_store_b32       v10, v44 offset:32
    ds_store_b32       v10, v45 offset:112
    ds_store_b32       v10, v46 offset:192
    ds_store_b32       v10, v47 offset:272
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[44:47], v9 offset:16
    ds_load_b128       v[48:51], v9 offset:32
    ds_load_b128       v[52:55], v9 offset:48
    ARCH_WAIT_DS       2
.else
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[48:51], v9 offset:32
    ARCH_WAIT_DS       1
.endif
    s_setpc_b64        s[86:87]
.endm

; Dequantize 1x i32 (4x i8) in src with pk_f16 scale sc -> 2x packed f16 (d0, d1)
.macro fa_v_dequant_q8_one src, sc, d0, d1
    v_xor_b32          v66, 0x80808080, \src
    v_perm_b32         \d0, s101, v66, s102
    v_perm_b32         \d1, s101, v66, s103
    v_pk_add_f16       \d0, \d0, s105
    v_pk_add_f16       \d1, \d1, s105
    v_pk_mul_f16       \d0, \d0, \sc
    v_pk_mul_f16       \d1, \d1, \sc
.endm

; Dequantize 1x Q4_0 half-word (lo if shift==0, hi if shift==4) with pk_f16 sc -> (d0, d1)
.macro fa_v_dequant_q4_one src, sc, shift, d0, d1
.if \shift == 0
    v_and_b32          v66, 0x0f0f0f0f, \src
.else
    v_lshrrev_b32      v66, 4, \src
    v_and_b32          v66, 0x0f0f0f0f, v66
.endif
    v_perm_b32         \d0, s101, v66, s102
    v_perm_b32         \d1, s101, v66, s103
    v_pk_add_f16       \d0, \d0, s104
    v_pk_add_f16       \d1, \d1, s104
    v_pk_mul_f16       \d0, \d0, \sc
    v_pk_mul_f16       \d1, \d1, \sc
.endm

; Permute v[32:39] -> private V_lds (v10), load via v9, and WMMA into acc
.macro fa_v_transpose_wmma acc
    v_perm_b32         v40, v34, v32, s67
    v_perm_b32         v41, v34, v32, s68
    v_perm_b32         v42, v35, v33, s67
    v_perm_b32         v43, v35, v33, s68
    ds_store_b32       v10, v40 offset:0
    ds_store_b32       v10, v41 offset:80
    ds_store_b32       v10, v42 offset:160
    ds_store_b32       v10, v43 offset:240
    v_perm_b32         v44, v38, v36, s67
    v_perm_b32         v45, v38, v36, s68
    v_perm_b32         v46, v39, v37, s67
    v_perm_b32         v47, v39, v37, s68
    ds_store_b32       v10, v44 offset:32
    ds_store_b32       v10, v45 offset:112
    ds_store_b32       v10, v46 offset:192
    ds_store_b32       v10, v47 offset:272
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[44:47], v9 offset:16
    ds_load_b128       v[48:51], v9 offset:32
    ds_load_b128       v[52:55], v9 offset:48
    ARCH_WAIT_DS       2
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[40:47], v[16:23], v[$(\acc):$(\acc+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[48:55], v[24:31], v[$(\acc):$(\acc+7)]
.else
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[48:51], v9 offset:32
    ARCH_WAIT_DS       1
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[40:43], v[16:19], v[$(\acc):$(\acc+7)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(\acc):$(\acc+7)], v[48:51], v[24:27], v[$(\acc):$(\acc+7)]
.endif
.endm

; Pipelined 8-block Q8_0 V path (32 dims/block = 256 dims total) with magic FP16 & single-wait bursts
.macro fa_wmma_v_q8_path is_sparse, has_q4=0
v_q8_path:
.if \is_sparse
    v_mov_b32          v11, v75
    v_mov_b32          v13, v76
    v_mov_b32          v75, v77
    v_mov_b32          v76, v78
    v_and_b32          v48, 3, v1
    v_lshlrev_b32      v48, 2, v48
    v_add_nc_u32       v48, 2, v48
    v_add_nc_u32       v73, v11, v48
    v_add_nc_u32       v74, v13, v48
    v_add_nc_u32       v77, v75, v48
    v_add_nc_u32       v78, v76, v48
.else
    ARCH_S_ADD_U32     s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cselect_b32      s62, 0, 1                ; 0 = full tile, 1 = tail tile
    s_cbranch_scc1     vq8_offs_done
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v77
    s_mov_b32          s60, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v78
    s_mov_b32          s61, vcc_lo
vq8_offs_done:
    v_add_nc_u32       v75, s64, v11
    v_add_nc_u32       v76, s64, v13
    v_add_nc_u32       v77, s64, v73
    v_add_nc_u32       v78, s64, v74
.endif
    s_mov_b32          s91, 0
    s_call_b64         s[86:87], vq8_load_blk
.for b, 0, 8
    ARCH_WAIT_LOAD     0
    s_call_b64         s[86:87], vq8_blk_sub0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[40:47], v[16:23], v[$(80+16*b):$(87+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[48:55], v[24:31], v[$(80+16*b):$(87+16*b)]
.else
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[40:43], v[16:19], v[$(80+16*b):$(87+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[48:51], v[24:27], v[$(80+16*b):$(87+16*b)]
.endif
    s_call_b64         s[86:87], vq8_blk_sub1_deq
.if b < 7
    s_cmp_ge_u32       $(32*(b+1)), s85
    s_cbranch_scc1     vq8_nopref_$(b)
    ARCH_S_ADD_U32     s8, s8, 34
    ARCH_S_ADDC_U32    s9, s9, 0
    ARCH_S_ADD_U32     s91, s91, 34
    s_call_b64         s[86:87], vq8_load_blk
vq8_nopref_$(b):
.endif
    s_call_b64         s[86:87], vq_lds_common
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[40:47], v[16:23], v[$(88+16*b):$(95+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[48:55], v[24:31], v[$(88+16*b):$(95+16*b)]
.else
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[40:43], v[16:19], v[$(88+16*b):$(95+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[48:51], v[24:27], v[$(88+16*b):$(95+16*b)]
.endif
.if b < 7
    s_cmp_ge_u32       $(32*(b+1)), s85
    s_cbranch_scc1     vq8_restore
.endif
.endfor
vq8_restore:
    ARCH_S_SUB_U32     s8, s8, s91
    ARCH_S_SUBB_U32    s9, s9, 0
    s_branch           wmma2_done

vq8_load_blk:
.if !\is_sparse
    s_cmp_eq_u32       s62, 0
    s_cbranch_scc0     vq8_load_tail
.endif
    s_clause           0xb
    global_load_u16    v58, v11, s[8:9] offset:0
    global_load_u16    v59, v13, s[8:9] offset:0
    global_load_u16    v60, v75, s[8:9] offset:0
    global_load_u16    v61, v76, s[8:9] offset:0
    global_load_b32    v62, v73, s[8:9] offset:0
    global_load_b32    v63, v74, s[8:9] offset:0
    global_load_b32    v64, v77, s[8:9] offset:0
    global_load_b32    v65, v78, s[8:9] offset:0
    global_load_b32    v68, v73, s[8:9] offset:16
    global_load_b32    v69, v74, s[8:9] offset:16
    global_load_b32    v70, v77, s[8:9] offset:16
    global_load_b32    v71, v78, s[8:9] offset:16
    s_setpc_b64        s[86:87]
.if !\is_sparse
vq8_load_tail:
    v_dual_mov_b32     v58, 0 :: v_dual_mov_b32 v59, 0
    v_dual_mov_b32     v60, 0 :: v_dual_mov_b32 v61, 0
    v_dual_mov_b32     v62, 0 :: v_dual_mov_b32 v63, 0
    v_dual_mov_b32     v64, 0 :: v_dual_mov_b32 v65, 0
    v_dual_mov_b32     v68, 0 :: v_dual_mov_b32 v69, 0
    v_dual_mov_b32     v70, 0 :: v_dual_mov_b32 v71, 0
    s_and_saveexec_b32 s65, s58
    global_load_u16    v58, v11, s[8:9] offset:0
    global_load_b32    v62, v73, s[8:9] offset:0
    global_load_b32    v68, v73, s[8:9] offset:16
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_u16    v59, v13, s[8:9] offset:0
    global_load_b32    v63, v74, s[8:9] offset:0
    global_load_b32    v69, v74, s[8:9] offset:16
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s60
    global_load_u16    v60, v75, s[8:9] offset:0
    global_load_b32    v64, v77, s[8:9] offset:0
    global_load_b32    v70, v77, s[8:9] offset:16
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s61
    global_load_u16    v61, v76, s[8:9] offset:0
    global_load_b32    v65, v78, s[8:9] offset:0
    global_load_b32    v71, v78, s[8:9] offset:16
    s_mov_b32          exec_lo, s65
    s_setpc_b64        s[86:87]
.endif

vq8_blk_sub1_deq:
    fa_v_dequant_q8_one v68, v58, v32, v33
    fa_v_dequant_q8_one v69, v59, v34, v35
    fa_v_dequant_q8_one v70, v60, v36, v37
    fa_v_dequant_q8_one v71, v61, v38, v39
    s_setpc_b64        s[86:87]

vq8_blk_sub0:
    v_pack_b32_f16     v58, v58, v58
    v_pack_b32_f16     v59, v59, v59
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_v_dequant_q8_one v62, v58, v32, v33
    fa_v_dequant_q8_one v63, v59, v34, v35
    fa_v_dequant_q8_one v64, v60, v36, v37
    fa_v_dequant_q8_one v65, v61, v38, v39

vq_lds_common:
    v_perm_b32         v40, v34, v32, s67
    v_perm_b32         v41, v34, v32, s68
    v_perm_b32         v42, v35, v33, s67
    v_perm_b32         v43, v35, v33, s68
    ds_store_b32       v10, v40 offset:0
    ds_store_b32       v10, v41 offset:80
    ds_store_b32       v10, v42 offset:160
    ds_store_b32       v10, v43 offset:240
    v_perm_b32         v44, v38, v36, s67
    v_perm_b32         v45, v38, v36, s68
    v_perm_b32         v46, v39, v37, s67
    v_perm_b32         v47, v39, v37, s68
    ds_store_b32       v10, v44 offset:32
    ds_store_b32       v10, v45 offset:112
    ds_store_b32       v10, v46 offset:192
    ds_store_b32       v10, v47 offset:272
    ARCH_WAIT_DS       0
.if ARCH_IS_RDNA35
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[44:47], v9 offset:16
    ds_load_b128       v[48:51], v9 offset:32
    ds_load_b128       v[52:55], v9 offset:48
    ARCH_WAIT_DS       2
.else
    ds_load_b128       v[40:43], v9 offset:0
    ds_load_b128       v[48:51], v9 offset:32
    ARCH_WAIT_DS       1
.endif
    s_setpc_b64        s[86:87]
.endm

; Pipelined 8-block Q4_0 V path (dense & sparse, D<=512)
.macro fa_wmma_v_q4_path is_sparse
v_q4_path:
.if \is_sparse
    v_mov_b32          v11, v75
    v_mov_b32          v13, v76
    v_mov_b32          v75, v77
    v_mov_b32          v76, v78
    v_and_b32          v48, 3, v1
    v_lshlrev_b32      v48, 2, v48
    v_add_nc_u32       v48, 2, v48
    v_add_nc_u32       v73, v11, v48
    v_add_nc_u32       v74, v13, v48
    v_add_nc_u32       v77, v75, v48
    v_add_nc_u32       v78, v76, v48
.else
    ARCH_S_ADD_U32     s58, s57, 32
    s_cmp_ge_u32       s49, s58
    s_cselect_b32      s62, 0, 1                ; 0 = full tile, 1 = tail tile
    s_cbranch_scc1     vq4_offs_done
    v_cmp_gt_u32       vcc_lo, s49, v75
    s_mov_b32          s58, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v76
    s_mov_b32          s59, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v77
    s_mov_b32          s60, vcc_lo
    v_cmp_gt_u32       vcc_lo, s49, v78
    s_mov_b32          s61, vcc_lo
vq4_offs_done:
    v_add_nc_u32       v75, s64, v11
    v_add_nc_u32       v76, s64, v13
    v_add_nc_u32       v77, s64, v73
    v_add_nc_u32       v78, s64, v74
.endif
    s_mov_b32          s91, 0
    s_call_b64         s[86:87], vq4_load_blk
.for b, 0, 8
    ARCH_WAIT_LOAD     0
    s_call_b64         s[86:87], vq4_blk_sub0
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[40:47], v[16:23], v[$(80+16*b):$(87+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[48:55], v[24:31], v[$(80+16*b):$(87+16*b)]
.else
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[40:43], v[16:19], v[$(80+16*b):$(87+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(80+16*b):$(87+16*b)], v[48:51], v[24:27], v[$(80+16*b):$(87+16*b)]
.endif
    s_call_b64         s[86:87], vq4_blk_sub1_deq
.if b < 7
    s_cmp_ge_u32       $(32*(b+1)), s85
    s_cbranch_scc1     vq4_nopref_$(b)
    ARCH_S_ADD_U32     s8, s8, 18
    ARCH_S_ADDC_U32    s9, s9, 0
    ARCH_S_ADD_U32     s91, s91, 18
    s_call_b64         s[86:87], vq4_load_blk
vq4_nopref_$(b):
.endif
    s_call_b64         s[86:87], vq_lds_common
.if ARCH_IS_RDNA35
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[40:47], v[16:23], v[$(88+16*b):$(95+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[48:55], v[24:31], v[$(88+16*b):$(95+16*b)]
.else
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[40:43], v[16:19], v[$(88+16*b):$(95+16*b)]
    ARCH_WAIT_DS       0
    v_wmma_f32_16x16x16_f16 v[$(88+16*b):$(95+16*b)], v[48:51], v[24:27], v[$(88+16*b):$(95+16*b)]
.endif
.if b < 7
    s_cmp_ge_u32       $(32*(b+1)), s85
    s_cbranch_scc1     vq4_restore
.endif
.endfor
vq4_restore:
    ARCH_S_SUB_U32     s8, s8, s91
    ARCH_S_SUBB_U32    s9, s9, 0
    s_branch           wmma2_done

vq4_load_blk:
.if !\is_sparse
    s_cmp_eq_u32       s62, 0
    s_cbranch_scc0     vq4_load_tail
.endif
    s_clause           0x7
    global_load_u16    v58, v11, s[8:9] offset:0
    global_load_u16    v59, v13, s[8:9] offset:0
    global_load_u16    v60, v75, s[8:9] offset:0
    global_load_u16    v61, v76, s[8:9] offset:0
    global_load_b32    v62, v73, s[8:9] offset:0
    global_load_b32    v63, v74, s[8:9] offset:0
    global_load_b32    v64, v77, s[8:9] offset:0
    global_load_b32    v65, v78, s[8:9] offset:0
    s_setpc_b64        s[86:87]
.if !\is_sparse
vq4_load_tail:
    v_dual_mov_b32     v58, 0 :: v_dual_mov_b32 v59, 0
    v_dual_mov_b32     v60, 0 :: v_dual_mov_b32 v61, 0
    v_dual_mov_b32     v62, 0 :: v_dual_mov_b32 v63, 0
    v_dual_mov_b32     v64, 0 :: v_dual_mov_b32 v65, 0
    s_and_saveexec_b32 s65, s58
    global_load_u16    v58, v11, s[8:9] offset:0
    global_load_b32    v62, v73, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s59
    global_load_u16    v59, v13, s[8:9] offset:0
    global_load_b32    v63, v74, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s60
    global_load_u16    v60, v75, s[8:9] offset:0
    global_load_b32    v64, v77, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_and_saveexec_b32 s65, s61
    global_load_u16    v61, v76, s[8:9] offset:0
    global_load_b32    v65, v78, s[8:9] offset:0
    s_mov_b32          exec_lo, s65
    s_setpc_b64        s[86:87]
.endif

vq4_blk_sub0:
    v_pack_b32_f16     v58, v58, v58
    v_pack_b32_f16     v59, v59, v59
    v_pack_b32_f16     v60, v60, v60
    v_pack_b32_f16     v61, v61, v61
    fa_v_dequant_q4_one v62, v58, 0, v32, v33
    fa_v_dequant_q4_one v63, v59, 0, v34, v35
    fa_v_dequant_q4_one v64, v60, 0, v36, v37
    fa_v_dequant_q4_one v65, v61, 0, v38, v39
    s_branch           vq_lds_common

vq4_blk_sub1_deq:
    fa_v_dequant_q4_one v62, v58, 4, v32, v33
    fa_v_dequant_q4_one v63, v59, 4, v34, v35
    fa_v_dequant_q4_one v64, v60, 4, v36, v37
    fa_v_dequant_q4_one v65, v61, 4, v38, v39
    s_setpc_b64        s[86:87]
.endm

; =============================================================================
; 4-Wave O-merge, Split-KV Store & Final Epilogue
; =============================================================================

; 4-wave LDS O-merge (8 chunks x 32 dims = 256 dims)
.macro fa_wmma_mrg_4wave_o
    s_lshl_b32         s58, s48, 11             ; wid * 2048
    v_lshlrev_b32      v50, 6, v1               ; lane * 64
    v_add_nc_u32       v49, s58, v50            ; wid*2048 + lane*64
.for c, 0, 8
.if c > 0
    s_cmp_ge_u32       $(32*c), s85
    s_cbranch_scc1     mrg_o_done
.endif
    ARCH_BARRIER
    ds_store_b128      v49, v[$(80+16*c):$(83+16*c)] offset:0
    ds_store_b128      v49, v[$(84+16*c):$(87+16*c)] offset:16
    ds_store_b128      v49, v[$(88+16*c):$(91+16*c)] offset:32
    ds_store_b128      v49, v[$(92+16*c):$(95+16*c)] offset:48
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    s_cmp_eq_u32       s48, 0
    s_cbranch_scc0     mrg_o_next_$(c)
.for w, 1, 4
    ds_load_b128       v[32:35], v50 offset:$(2048*w+0)
    ds_load_b128       v[36:39], v50 offset:$(2048*w+16)
    ds_load_b128       v[40:43], v50 offset:$(2048*w+32)
    ds_load_b128       v[44:47], v50 offset:$(2048*w+48)
    ARCH_WAIT_DS       0
.for j, 0, 16, 2
    v_dual_add_f32     v$(80+16*c+j), v$(80+16*c+j), v$(32+j) :: v_dual_add_f32 v$(80+16*c+j+1), v$(80+16*c+j+1), v$(32+j+1)
.endfor
.endfor
mrg_o_next_$(c):
.endfor
mrg_o_done:
.endm

; Store 16 blocks of O (v[80:207]) for split-KV partial store (offset 8 + 64*d)
.macro fa_wmma_split_store_blocks
.for d, 0, 16
    s_cmp_ge_u32       $(16*d), s85
    s_cbranch_scc1     split_store_done
.if ARCH_IS_RDNA35
.for j, 0, 8
    v_permlanex16_b32  v$(56+j), v$(80+8*d+j), s70, s71
.endfor
    s_mov_b32          vcc_lo, s66
.for j, 0, 4
    v_cndmask_b32      v$(64+2*j), v$(80+8*d+j), v$(60+j), vcc_lo
    v_cndmask_b32      v$(65+2*j), v$(56+j), v$(84+8*d+j), vcc_lo
.endfor
    s_and_saveexec_b32 s65, s52
    global_store_b128  v48, v[64:67], s[14:15] offset:$(8+64*d)
    global_store_b128  v48, v[68:71], s[14:15] offset:$(24+64*d)
    s_mov_b32          exec_lo, s65
.else
    s_and_saveexec_b32 s65, s52
    global_store_b128  v48, v[$(80+8*d):$(83+8*d)], s[14:15] offset:$(8+64*d)
    global_store_b128  v48, v[$(84+8*d):$(87+8*d)], s[14:15] offset:$(24+64*d)
    s_mov_b32          exec_lo, s65
.endif
.endfor
split_store_done:
    s_branch           epilogue_wait_exit
.endm

; Final epilogue: optional sinks rescale + 1/l normalize + transpose store
.macro fa_wmma_final_epilogue is_d512=0
epilogue_final:
.if \is_d512
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc1     epilogue_exit
.endif
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_no_sinks
    v_lshlrev_b32      v48, 2, v44              ; iq2 * 4
    s_and_saveexec_b32 s65, s52
    global_load_b32    v48, v48, s[12:13] offset:0
    ARCH_WAIT_LOAD     0
    s_mov_b32          exec_lo, s65
    ARCH_V_MAX_F32          v49, v4, v48             ; m_fin
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, s72, v50
    v_exp_f32          v50, v50
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_sub_f32          v51, v48, v49
    v_mul_f32          v51, s72, v51
    v_exp_f32          v51, v51
    v_fma_f32          v5, v5, v50, v51
    v_mov_b32          v51, v50
    fa_wmma_o_rescale epilogue_no_sinks
epilogue_no_sinks:
    v_rcp_f32          v50, v5
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0, v5
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50
    v_mul_lo_u32       v48, v44, s45            ; iq2 * dst_nb1
    v_mul_lo_u32       v49, v43, s46            ; iq1 * dst_nb2
    v_add_nc_u32       v48, v48, v49
.if \is_d512
    s_lshl_b32         s58, s48, 10             ; d_half * 1024B
    v_add_nc_u32       v48, s58, v48
.endif
    v_lshlrev_b32      v49, 5, v3               ; half * 32
    v_add_nc_u32       v48, v48, v49
.for d, 0, 16
    s_cmp_ge_u32       $(16*d), s85
    s_cbranch_scc1     epilogue_store_done
.for j, 0, 8, 2
    v_dual_mul_f32     v$(40+j), v50, v$(80+8*d+j) :: v_dual_mul_f32 v$(40+j+1), v51, v$(80+8*d+j+1)
.endfor
.if ARCH_IS_RDNA35
.for j, 0, 8
    v_permlanex16_b32  v$(56+j), v$(40+j), s70, s71
.endfor
    s_mov_b32          vcc_lo, s66
.for j, 0, 4
    v_cndmask_b32      v$(64+2*j), v$(40+j), v$(60+j), vcc_lo
    v_cndmask_b32      v$(65+2*j), v$(56+j), v$(44+j), vcc_lo
.endfor
    s_and_saveexec_b32 s65, s52
    global_store_b128  v48, v[64:67], s[14:15] offset:$(64*d)
    global_store_b128  v48, v[68:71], s[14:15] offset:$(64*d+16)
    s_mov_b32          exec_lo, s65
.else
    s_and_saveexec_b32 s65, s52
    global_store_b128  v48, v[40:43], s[14:15] offset:$(64*d)
    global_store_b128  v48, v[44:47], s[14:15] offset:$(64*d+16)
    s_mov_b32          exec_lo, s65
.endif
.endfor
epilogue_store_done:
epilogue_wait_exit:
    ARCH_WAIT_STORE    0
epilogue_exit:
    s_endpgm
.endm
