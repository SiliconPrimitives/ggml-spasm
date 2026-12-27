; RDNA4 (gfx1201) WMMA FlashAttention-2 Prefill Kernel Template (BKV=32, BQ=64)
; Parameters (define before .include):
;   FA4_DMAX   : 128 or 256
;   FA4_HAS_Q8 : 0 (F16-only KV) or 1 (Q8_0 / Q4_0 / BF16 / F16 KV)

.ifndef FA4_DMAX
    .error "fa_rdna4_bkv32_wmma.inc: caller must define FA4_DMAX (128 or 256)"
.endif
.ifndef FA4_HAS_Q8
    .error "fa_rdna4_bkv32_wmma.inc: caller must define FA4_HAS_Q8 (0 or 1)"
.endif
.include "fa_rdna4_wmma_helpers.inc"

.if FA4_DMAX == 128
.set FA4_Q_CHUNKS,    8
.set FA4_KV_BLKS,     4
.set FA4_K_STRIDE,    272
.set FA4_K_RD1_OFF,   4352
.set FA4_O_VBASE,     88
.set FA4_O_VEND,      152
.set FA4_MASK_LDS,    10240
.elif FA4_DMAX == 256
.set FA4_Q_CHUNKS,    16
.set FA4_KV_BLKS,     8
.set FA4_K_STRIDE,    528
.set FA4_K_RD1_OFF,   8448
.set FA4_O_VBASE,     120
.set FA4_O_VEND,      248
.set FA4_MASK_LDS,    20480
.else
    .error "fa_rdna4_bkv32_wmma.inc: unsupported FA4_DMAX=$(FA4_DMAX) (expected 128 or 256)"
.endif

.arch gfx1201
.wg_dims 3
.if FA4_DMAX == 128
.lds 10496
.else
.lds 20736
.endif

    FA4_LOAD_KERNARGS

    ; Thread / wave / WG coords
    v_and_b32          v1, 31, v0
    v_and_b32          v2, 15, v1
    v_lshrrev_b32      v3, 4, v1
    v_lshrrev_b32      v48, 5, v0
    v_readfirstlane_b32 s48, v48

    s_lshl_b32         s49, ttmp9, 6
    s_lshl_b32         s64, s48, 4
    s_add_co_u32       s64, s49, s64
    v_add_nc_u32       v6, s64, v2
    s_and_b32          s50, ttmp7, 0xffff
    s_lshr_b32         s51, ttmp7, 16

    FA4_SETUP_HEADS_ALIBI_PTRS

    s_lshl_b32         s61, s36, 5
    s_lshl_b32         s62, s39, 5

    ; Pre-load Q directly into VGPRs as f16x2 (zero LDS for Q)
    FA4_ZERO_VREGS 56, $(56 + FA4_Q_CHUNKS * 4)
    v_mul_lo_u32       v48, v6, s33
    v_lshlrev_b32      v49, 5, v3
    v_add_nc_u32       v48, v48, v49
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
    FA4_Q_LOAD_CHUNKS FA4_Q_CHUNKS, s16
q_preload_done:
    s_mov_b32          exec_lo, s65

    ; Precompute LDS and gmem addressing
    v_mul_lo_u32       v7, v2, $(FA4_K_STRIDE)
    v_lshlrev_b32      v48, 4, v3
    v_add_nc_u32       v7, v7, v48
    v_add_nc_u32       v8, $(FA4_K_RD1_OFF), v7

    v_mul_lo_u32       v9, v2, 80
    v_add_nc_u32       v9, v9, v48

    v_lshrrev_b32      v48, 2, v0
    v_and_b32          v49, 3, v0
    v_mul_lo_u32       v10, v48, $(FA4_K_STRIDE)
    v_lshlrev_b32      v50, 4, v49
    v_add_nc_u32       v10, v10, v50
    v_mul_lo_u32       v12, v48, s36
.if FA4_HAS_Q8
    s_and_b32          s65, s27, 1040
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc0     k_off_q8_done
    v_add_nc_u32       v12, v12, v50
k_off_q8_done:
.else
    v_add_nc_u32       v12, v12, v50
.endif

    v_lshrrev_b32      v48, 3, v0
    v_and_b32          v49, 7, v0
    v_mul_lo_u32       v11, v49, 320
    v_lshlrev_b32      v50, 2, v48
    v_add_nc_u32       v11, v11, v50
    v_lshlrev_b32      v51, 1, v48
    v_mul_lo_u32       v13, v51, s39
.if FA4_HAS_Q8
    s_and_b32          s65, s27, 2080
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc0     v_off_q8_done
    v_lshlrev_b32      v52, 3, v49
    v_add_nc_u32       v13, v13, v52
v_off_q8_done:
.else
    v_lshlrev_b32      v52, 3, v49
    v_add_nc_u32       v13, v13, v52
.endif
    v_add_nc_u32       v14, s39, v13

    v_mul_lo_u32       v15, v6, s42
    v_lshlrev_b32      v48, 4, v3
    v_add_nc_u32       v15, v15, v48

    ; Init online softmax state and O accumulators
    v_mov_b32          v4, 0xff800000
    v_mov_b32          v5, 0
    FA4_ZERO_VREGS FA4_O_VBASE, FA4_O_VEND

    ; =====================================================================
    ; Main KV tile loop: k0 = 0; k0 < nkv; k0 += 32
    ; =====================================================================
    s_mov_b32          s63, 0
kv_tile_loop:
    s_cmp_lt_u32       s63, s19
    s_cbranch_scc0     kv_tile_done

    ; --- Step 4a: Load mask tile (if flags & 1) and skip all -INF tiles ---
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_skip_done

.for r, 32, 40
    v_mov_b32          v$(r), s69
.endr
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc0     mask_load_tail

    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
    global_load_b128   v[32:35], v15, s[10:11] offset:0  scope:SCOPE_CU
    global_load_b128   v[36:39], v15, s[10:11] offset:32 scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s65
    s_branch           mask_check_active

mask_load_tail:
    v_lshlrev_b32      v48, 3, v3
    v_add_nc_u32       v48, s63, v48
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
.for p, 0, 4
    FA4_MASK_TAIL_PAIR $(32 + p), $(p * 2), $(p * 2 + 1), $(p * 4), $(p * 4 + 2)
.endr
.for p, 0, 4
    FA4_MASK_TAIL_PAIR $(36 + p), $(16 + p * 2), $(16 + p * 2 + 1), $(32 + p * 4), $(32 + p * 4 + 2)
.endr
    s_mov_b32          exec_lo, s65

mask_check_active:
    v_xor_b32          v48, s69, v32
.for r, 33, 40
    v_xor_b32          v49, s69, v$(r)
    v_or_b32           v48, v48, v49
.endr
    FA4_MASK_ACTIVE_BARRIER FA4_MASK_LDS

    ; --- Step 4b: Load K tile (32 x dk -> f16) into K_lds ---
.if FA4_HAS_Q8
    s_and_b32          s65, s27, 16
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc1     k_load_chk_q4
    v_lshrrev_b32      v48, 2, v0
    v_add_nc_u32       v48, s63, v48
    v_and_b32          v49, 3, v0
    v_lshlrev_b32      v49, 3, v49
    v_add_nc_u32       v49, 2, v49
    v_add_nc_u32       v52, v12, v49
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s16
    s_cbranch_scc1     k_lds_load_done
.endif
    FA4_K_Q8_BODY $(b * 34), $(b * 64)
.endr
    s_branch           k_lds_load_done
k_load_chk_q4:
    s_and_b32          s65, s27, 1024
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc1     k_load_f16
k_load_q4_0:
    v_lshrrev_b32      v48, 2, v0
    v_add_nc_u32       v48, s63, v48
    v_and_b32          v49, 3, v0
    v_and_b32          v50, 1, v49
    v_lshlrev_b32      v50, 3, v50
    v_add_nc_u32       v50, 2, v50
    v_add_nc_u32       v52, v12, v50
    v_lshrrev_b32      v53, 1, v49
    v_lshlrev_b32      v53, 2, v53
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s16
    s_cbranch_scc1     k_lds_load_done
.endif
    FA4_K_Q4_BODY $(b * 18), $(b * 64)
.endr
    s_branch           k_lds_load_done
k_load_f16:
.endif
    v_lshrrev_b32      v48, 2, v0
    v_add_nc_u32       v48, s63, v48
    v_and_b32          v49, 3, v0
    v_lshlrev_b32      v49, 3, v49
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s16
    s_cbranch_scc1     k_lds_load_done
.endif
    FA4_K_F16_BODY $(b), $(b * 32), $(b * 64), FA4_HAS_Q8
.endr
k_lds_load_done:
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    ; --- Step 4c: WMMA #1 (S = K @ Q^T) ---
.for p, 0, 8
    v_dual_mov_b32     v$(16 + p * 2), 0 :: v_dual_mov_b32 v$(17 + p * 2), 0
.endr
.for c, 0, FA4_Q_CHUNKS
.if c > 0
    s_cmp_ge_u32       $(c * 16), s16
    s_cbranch_scc1     wmma1_done
.endif
    ds_load_b128       v[40:43], v7 offset:$(c * 32)
    ds_load_b128       v[44:47], v8 offset:$(c * 32)
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:43], v[$(56 + c * 4):$(59 + c * 4)], v[16:23]
    v_wmma_f32_16x16x16_f16 v[24:31], v[44:47], v[$(56 + c * 4):$(59 + c * 4)], v[24:31]
.endr
wmma1_done:
    s_barrier_signal   -1
    s_barrier_wait     -1

    ; --- Step 4d: Scale, softcap, mask, tail clamp, online softmax ---
    v_mov_b32          v48, s28
    v_mov_b32          v49, s28
.for p, 0, 8
    v_dual_mul_f32     v$(16 + p * 2), v48, v$(16 + p * 2) :: v_dual_mul_f32 v$(17 + p * 2), v49, v$(17 + p * 2)
.endr

    FA4_SOFTCAP_RANGE 16, 32

    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     no_mask_apply
    FA4_MASK_APPLY_PAIRS 8
    s_branch           mask_tail_done
no_mask_apply:
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc1     mask_tail_done
    v_lshlrev_b32      v48, 3, v3
    v_add_nc_u32       v48, s63, v48
    v_mov_b32          v49, 0xff800000
    FA4_TAIL_CLAMP_8 16, 0
    FA4_TAIL_CLAMP_8 24, 16
mask_tail_done:

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_apply_done
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
    v_mul_lo_u32       v52, v2, s81
    v_mul_lo_u32       v53, v2, s82
    v_lshlrev_b32      v54, 3, v3
    v_add_nc_u32       v54, s63, v54
    v_lshlrev_b32      v55, 2, v54
    v_add_nc_u32       v53, v53, v55
    s_add_co_u32       s58, s63, 32
    s_cmp_ge_u32       s19, s58
    s_cbranch_scc0     bias_apply_tail
    FA4_BIAS_FAST_8 16, 0, 16
    FA4_BIAS_FAST_8 24, 64, 80
    s_branch           bias_apply_restore
bias_apply_tail:
    FA4_BIAS_TAIL_8 16, 0, 0
    FA4_BIAS_TAIL_8 24, 16, 64
bias_apply_restore:
    s_mov_b32          exec_lo, s65
bias_apply_done:

    ; Row max across all 32 KV cols for q_row
    v_max_num_f32      v48, v16, v17
    v_max_num_f32      v49, v18, v19
    v_max_num_f32      v50, v20, v21
    v_max_num_f32      v51, v22, v23
    v_max_num_f32      v48, v48, v49
    v_max_num_f32      v50, v50, v51
    v_max_num_f32      v48, v48, v50
    v_max_num_f32      v49, v24, v25
    v_max_num_f32      v50, v26, v27
    v_max_num_f32      v51, v28, v29
    v_max_num_f32      v52, v30, v31
    v_max_num_f32      v49, v49, v50
    v_max_num_f32      v51, v51, v52
    v_max_num_f32      v49, v49, v51
    v_max_num_f32      v48, v48, v49
    v_permlanex16_b32  v49, v48, s70, s71
    v_max_num_f32      v48, v48, v49

    v_cmp_eq_f32       vcc_lo, 0xff800000, v48
    s_mov_b32          s66, vcc_lo
    v_max_num_f32      v49, v4, v48
    v_cndmask_b32      v49, v49, v4, vcc_lo
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    s_mov_b32          vcc_lo, s66
    v_mov_b32          v53, 0x3f800000
    v_cndmask_b32      v50, v50, v53, vcc_lo
    v_mul_f32          v5, v5, v50
    v_mov_b32          v4, v49

    v_mov_b32          v51, v50
    FA4_O_SCALE_TILES FA4_O_VBASE, FA4_Q_CHUNKS, s17, o_rescale_done
o_rescale_done:

    v_mov_b32          v51, 0
    v_mul_f32          v54, -v49, 0x3fb8aa3b
    FA4_EXP_SUM_RANGE 16, 32
    v_permlanex16_b32  v53, v51, s70, s71
    v_add_f32          v51, v51, v53
    v_add_f32          v5, v5, v51

.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(16 + i), v$(16 + i * 2), v$(17 + i * 2)
.endr
.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(24 + i), v$(24 + i * 2), v$(25 + i * 2)
.endr

    ; --- Step 4e: Load V tile transposed into V_lds (stride 80 B) ---
.if FA4_HAS_Q8
    s_and_b32          s65, s27, 32
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc1     v_load_chk_q4
    v_lshrrev_b32      v48, 3, v0
    v_lshlrev_b32      v48, 1, v48
    v_add_nc_u32       v48, s63, v48
    v_add_nc_u32       v49, 1, v48
    v_and_b32          v50, 7, v0
    v_lshlrev_b32      v50, 2, v50
    v_add_nc_u32       v50, 2, v50
    v_add_nc_u32       v52, v13, v50
    v_add_nc_u32       v53, v14, v50
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s17
    s_cbranch_scc1     v_lds_load_done
.endif
    FA4_V_Q8_BODY $(b * 34), $(b * 2560), 80
.endr
    s_branch           v_lds_load_done
v_load_chk_q4:
    s_and_b32          s65, s27, 2048
    s_cmp_eq_u32       s65, 0
    s_cbranch_scc1     v_load_f16
v_load_q4_0:
    v_lshrrev_b32      v48, 3, v0
    v_lshlrev_b32      v48, 1, v48
    v_add_nc_u32       v48, s63, v48
    v_add_nc_u32       v49, 1, v48
    v_and_b32          v50, 7, v0
    v_and_b32          v51, 3, v50
    v_lshlrev_b32      v51, 2, v51
    v_add_nc_u32       v51, 2, v51
    v_add_nc_u32       v52, v13, v51
    v_add_nc_u32       v53, v14, v51
    v_lshrrev_b32      v54, 2, v50
    v_lshlrev_b32      v54, 2, v54
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s17
    s_cbranch_scc1     v_lds_load_done
.endif
    FA4_V_Q4_BODY $(b * 18), $(b * 2560), 80
.endr
    s_branch           v_lds_load_done
v_load_f16:
.endif
    v_lshrrev_b32      v48, 3, v0
    v_lshlrev_b32      v48, 1, v48
    v_add_nc_u32       v48, s63, v48
    v_add_nc_u32       v49, 1, v48
    v_and_b32          v50, 7, v0
    v_lshlrev_b32      v50, 2, v50
.for b, 0, FA4_KV_BLKS
.if b > 0
    s_cmp_ge_u32       $(b * 32), s17
    s_cbranch_scc1     v_lds_load_done
.endif
    FA4_V_F16_BODY $(b), $(b * 32), $(b * 64), $(b * 2560), 80, FA4_HAS_Q8
.endr
v_lds_load_done:
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    ; --- Step 4f: WMMA #2 (O += V^T @ P^T) ---
.for t, 0, FA4_Q_CHUNKS
.if t > 0
    s_cmp_ge_u32       $(t * 16), s17
    s_cbranch_scc1     wmma2_done
.endif
    ds_load_b128       v[40:43], v9 offset:$(t * 1280)
    ds_load_b128       v[44:47], v9 offset:$(t * 1280 + 32)
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[$(FA4_O_VBASE + t * 8):$(FA4_O_VBASE + t * 8 + 7)], v[40:43], v[16:19], v[$(FA4_O_VBASE + t * 8):$(FA4_O_VBASE + t * 8 + 7)]
    v_wmma_f32_16x16x16_f16 v[$(FA4_O_VBASE + t * 8):$(FA4_O_VBASE + t * 8 + 7)], v[44:47], v[24:27], v[$(FA4_O_VBASE + t * 8):$(FA4_O_VBASE + t * 8 + 7)]
.endr
wmma2_done:
    s_barrier_signal   -1
    s_barrier_wait     -1

kv_tile_next:
    s_add_co_u32       s63, s63, 32
    s_add_co_u32       s6, s6, s61
    s_add_co_ci_u32    s7, s7, 0
    s_add_co_u32       s8, s8, s62
    s_add_co_ci_u32    s9, s9, 0
    s_add_co_u32       s10, s10, 64
    s_add_co_ci_u32    s11, s11, 0
    s_branch           kv_tile_loop

kv_tile_done:
    ; --- Epilogue: optional sinks ---
    s_and_b32          s58, s27, 4
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     epilogue_no_sinks
    s_lshl_b32         s58, s50, 2
    s_add_co_u32       s12, s12, s58
    s_add_co_ci_u32    s13, s13, 0
    s_load_b32         s59, s[12:13], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v48, s59
    v_max_num_f32      v49, v4, v48
    v_sub_f32          v50, v4, v49
    v_mul_f32          v50, 0x3fb8aa3b, v50
    v_exp_f32          v50, v50
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0xff800000, v4
    v_cndmask_b32      v50, v50, v52, vcc_lo
    v_mov_b32          v51, v50
    v_sub_f32          v51, v48, v49
    v_mul_f32          v51, 0x3fb8aa3b, v51
    v_exp_f32          v51, v51
    v_fma_f32          v5, v5, v50, v51
    v_mov_b32          v51, v50
    FA4_O_SCALE_TILES FA4_O_VBASE, FA4_Q_CHUNKS, s17, epilogue_no_sinks
epilogue_no_sinks:

    ; S_inv = (l_sum == 0.0f) ? 0.0f : 1.0f / l_sum
    v_rcp_f32          v50, v5
    v_mov_b32          v52, 0
    v_cmp_eq_f32       vcc_lo, 0, v5
    v_cndmask_b32      v50, v50, v52, vcc_lo

    v_mov_b32          v51, v50
    v_mul_lo_u32       v48, v6, s46
    v_lshlrev_b32      v49, 5, v3
    v_add_nc_u32       v48, v48, v49
    v_cmp_gt_u32       vcc_lo, s18, v6
    s_and_saveexec_b32 s65, vcc_lo
    FA4_O_STORE_TILES FA4_O_VBASE, FA4_Q_CHUNKS, s17
epilogue_store_done:
    s_mov_b32          exec_lo, s65
    s_wait_storecnt    0
    s_endpgm
