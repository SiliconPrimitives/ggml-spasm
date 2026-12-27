; Unified RDNA 3.5 (gfx1150) Native WMMA FlashAttention-2 F16/Q8_0 KV Prefill Template
; BQ=64 (4 Wave32s x 16 Q rows), BKV=32, wg=(128, 1, 1).
; Used by:
;   flash_attn_rdna35_wmma_128.spasm (FA_D_MAX=128, Q in VGPRs, L2-swapped grid, fast bias)
;   flash_attn_rdna35_wmma_256.spasm (FA_D_MAX=256, Q in LDS, standard grid)
;
; Required parameters before .include:
;   FA_D_MAX       (128 or 256)
;   FA_LDS_BYTES   (10304 or 54528)
;   FA_SWAP_XY     (1 or 0)
;   FA_Q_IN_VGPR   (1 or 0)
;   FA_BIAS_FAST   (1 or 0)

.include "inc/fa_rdna35_wmma_common.inc"

.set FA_K_STRIDE,    FA_D_MAX * 2 + 16
.set FA_KV_LDS_BASE, FA_Q_IN_VGPR ? 0 : 33792
.set FA_MASK_LDS,    FA_Q_IN_VGPR ? 10240 : 54272
.set FA_N_K_CHUNKS,  FA_D_MAX / 32
.set FA_N_V_CHUNKS,  FA_D_MAX / 64
.set FA_N_O_TILES,   FA_D_MAX / 16

.arch gfx1150
.wg_dims 3
.lds $(FA_LDS_BYTES)

    ; Save GFX11 hardware workgroup IDs (s2=wgid_x, s3=wgid_y, s4=wgid_z)
.if FA_SWAP_XY
    s_mov_b32          s96, s3
    s_mov_b32          s97, s2
.else
    s_mov_b32          s96, s2
    s_mov_b32          s97, s3
.endif
    s_mov_b32          s98, s4

    fa35w_load_kernargs

    ; Thread / wave / WG coords
    v_and_b32          v1, 31, v0               ; lane (0..31)
    v_and_b32          v2, 15, v1               ; lane_m (0..15)
    v_lshrrev_b32      v3, 4, v1                ; half (0..1)
    v_lshrrev_b32      v48, 5, v0
    v_readfirstlane_b32 s48, v48                ; wid (0..3)

    s_lshl_b32         s49, s96, 6              ; q_block_base = wgid_q * 64
    s_lshl_b32         s64, s48, 4              ; wid * 16
    s_add_u32          s64, s49, s64            ; q_wave_base = q_block_base + wid * 16
    v_add_nc_u32       v6, s64, v2              ; q_row = q_wave_base + lane_m
    s_mov_b32          s50, s97                 ; iq2 (0..hq-1)
    s_mov_b32          s51, s98                 ; iq3 (0..b-1)

    fa35w_consts
    fa35w_prescale_setup
    fa35w_q8_consts
    fa35w_head_alibi_ptrs

.if FA_Q_IN_VGPR
    ; Load Q[q_row, 0..DK-1] directly into VGPRs v[144:207] (8 chunks x 8 packed F16x2)
    v_mul_lo_u32       v51, v6, s33             ; q_row * q_nb1
.for r, 144, 208, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.for i, 0, 8
    v_cmp_gt_u32       vcc_lo, s18, v6          ; q_row < nq
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b128   v[56:59], v51, s[4:5] offset:$(i*64)
    global_load_b128   v[60:63], v51, s[4:5] offset:$(i*64+16)
    global_load_b128   v[64:67], v51, s[4:5] offset:$(i*64+32)
    global_load_b128   v[68:71], v51, s[4:5] offset:$(i*64+48)
    s_waitcnt          vmcnt(0)
.for k, 0, 8
    v_mul_f32          v$(56+k*2), s99, v$(56+k*2)
    v_mul_f32          v$(57+k*2), s99, v$(57+k*2)
    v_cvt_pk_rtz_f16_f32 v$(144+i*8+k), v$(56+k*2), v$(57+k*2)
.endr
    s_mov_b32          exec_lo, s66
.if i < 7
    s_cmp_ge_u32       $((i+1)*16), s16
    s_cbranch_scc1     q_vgpr_done
.endif
.endr
q_vgpr_done:
.else
    ; Cooperative Q preload: 128 threads -> 64 rows x 2 halves of 16 F32 elems into LDS
    v_lshrrev_b32      v48, 1, v0               ; q_r (0..63)
    v_and_b32          v49, 1, v0               ; q_h (0..1)
    v_add_nc_u32       v50, s49, v48            ; q_g_row = q_block_base + q_r
    v_mul_lo_u32       v51, v50, s33            ; q_g_row * q_nb1
    v_lshlrev_b32      v53, 6, v49              ; q_h * 64B (16 F32s)
    v_add_nc_u32       v51, v51, v53            ; q_gmem_off
    v_mul_lo_u32       v52, v48, $(FA_K_STRIDE) ; q_r * 528
    v_lshlrev_b32      v53, 5, v49              ; q_h * 32B (16 F16s)
    v_add_nc_u32       v52, v52, v53            ; q_lds_wr_addr
    v_lshlrev_b32      v54, 4, v49              ; q_h * 16 (d offset)

.for i, 0, 8
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32     v42, 0 :: v_dual_mov_b32 v43, 0
    v_dual_mov_b32     v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32     v46, 0 :: v_dual_mov_b32 v47, 0
    v_add_nc_u32       v55, $(i*32), v54
    v_cmp_gt_u32       vcc_lo, s16, v55         ; d_col < dk
    s_and_saveexec_b32 s65, vcc_lo
    v_cmp_gt_u32       vcc_lo, s18, v50         ; q_g_row < nq
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b128   v[56:59], v51, s[4:5] offset:$(i*128)
    global_load_b128   v[60:63], v51, s[4:5] offset:$(i*128+16)
    global_load_b128   v[64:67], v51, s[4:5] offset:$(i*128+32)
    global_load_b128   v[68:71], v51, s[4:5] offset:$(i*128+48)
    s_waitcnt          vmcnt(0)
.for k, 0, 8
    v_mul_f32          v$(56+k*2), s99, v$(56+k*2)
    v_mul_f32          v$(57+k*2), s99, v$(57+k*2)
    v_cvt_pk_rtz_f16_f32 v$(40+k), v$(56+k*2), v$(57+k*2)
.endr
    s_mov_b32          exec_lo, s66
    ds_store_b128      v52, v[40:43] offset:$(i*64)
    ds_store_b128      v52, v[44:47] offset:$(i*64+16)
    s_mov_b32          exec_lo, s65
.if i < 7
    s_cmp_ge_u32       $((i+1)*32), s16
    s_cbranch_scc1     q_lds_done
.endif
.endr
q_lds_done:
    s_waitcnt          lgkmcnt(0)
    s_barrier
.endif

    ; Precompute LDS & gmem addressing
.if FA_KV_LDS_BASE == 0
    v_mul_lo_u32       v8, v2, $(FA_K_STRIDE)   ; k0_lds_rd_addr
    v_add_nc_u32       v9, $(16 * FA_K_STRIDE), v8 ; k1_lds_rd_addr
    v_mul_lo_u32       v10, v2, 80              ; v_lds_rd_addr
.else
    s_lshl_b32         s58, s48, 4              ; wid * 16
    v_add_nc_u32       v48, s58, v2             ; wid*16 + lane_m
    v_mul_lo_u32       v7, v48, $(FA_K_STRIDE)  ; q_lds_rd_addr
    v_mul_lo_u32       v48, v2, $(FA_K_STRIDE)  ; lane_m * 528
    v_add_nc_u32       v8, $(FA_KV_LDS_BASE), v48
    v_add_nc_u32       v9, $(FA_KV_LDS_BASE + 16 * FA_K_STRIDE), v48
    v_mul_lo_u32       v48, v2, 80
    v_add_nc_u32       v10, $(FA_KV_LDS_BASE), v48
.endif

    v_lshrrev_b32      v48, 2, v0               ; kr = tid >> 2 (0..31)
    v_and_b32          v49, 3, v0               ; c_k = tid & 3 (0..3)
    v_mul_lo_u32       v11, v48, $(FA_K_STRIDE)
    v_lshlrev_b32      v50, 4, v49              ; c_k * 16
    v_add_nc_u32       v11, v11, v50
.if FA_KV_LDS_BASE > 0
    v_add_nc_u32       v11, $(FA_KV_LDS_BASE), v11
.endif
    v_mul_lo_u32       v12, v48, s36            ; kr * k_nb1
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_off_f16
    v_lshlrev_b32      v50, 3, v49              ; Q8_0: rel = {0, 8, 16, 22}
    v_cmp_eq_u32       vcc_lo, 3, v49
    v_add_nc_u32       v51, -2, v50
    v_cndmask_b32      v50, v50, v51, vcc_lo
k_off_f16:
    v_add_nc_u32       v12, v12, v50            ; k_gmem_off

    v_lshrrev_b32      v48, 3, v0               ; kr_pair = tid >> 3 (0..15)
    v_and_b32          v49, 7, v0               ; c_v = tid & 7 (0..7)
    v_mul_lo_u32       v13, v49, 640            ; c_v * 8 * 80
    v_lshlrev_b32      v50, 2, v48              ; kr_pair * 4
    v_add_nc_u32       v13, v13, v50
.if FA_KV_LDS_BASE > 0
    v_add_nc_u32       v13, $(FA_KV_LDS_BASE), v13
.endif
    v_lshlrev_b32      v51, 1, v48              ; kr_pair * 2
    v_mul_lo_u32       v14, v51, s39            ; (kr_pair*2) * v_nb1
    v_lshlrev_b32      v52, 4, v49              ; c_v * 16B (8 F16 = b128)
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_off_f16
    v_lshrrev_b32      v52, 2, v49              ; Q8_0: (c_v>>2)*34 + rel(c_v&3)
    v_mul_lo_u32       v52, v52, 34
    v_and_b32          v53, 3, v49
    v_lshlrev_b32      v54, 3, v53
    v_cmp_eq_u32       vcc_lo, 3, v53
    v_add_nc_u32       v55, -2, v54
    v_cndmask_b32      v54, v54, v55, vcc_lo
    v_add_nc_u32       v52, v52, v54
v_off_f16:
    v_add_nc_u32       v14, v14, v52            ; v_gmem_off0
    v_add_nc_u32       v15, s39, v14            ; v_gmem_off1

    v_mul_lo_u32       v72, v6, s42             ; q_row * m_nb1
    v_lshlrev_b32      v48, 4, v3               ; half * 16
    v_add_nc_u32       v72, v72, v48            ; m_gmem_off

    ; Init online softmax state and O accumulators (v80..v$(80+FA_N_O_TILES*8-1))
    v_mov_b32          v4, 0xff800000           ; m = -INF
    v_mov_b32          v5, 0                    ; l_sum = 0.0f
.for r, 80, $(80 + FA_N_O_TILES * 8), 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr

    s_mov_b32          s63, 0                   ; k0 = 0
kv_tile_loop:
    s_cmp_lt_u32       s63, s19
    s_cbranch_scc0     kv_tile_done

    ; --- Step 4a: Load mask tile (if flags & 1) and skip all -INF tiles ---
    s_and_b32          s58, s27, 1
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     mask_skip_done
    fa35w_mask_load_body v72
mask_check_active:
    fa35w_mask_check_zero
    fa35w_mask_check_neginf
    v_mov_b32          v49, vcc_lo
    s_and_b32          s59, s63, 32
    s_lshr_b32         s59, s59, 1              ; 0 or 16
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s65, vcc_lo
    s_lshl_b32         s58, s48, 2
    s_add_u32          s58, s58, s59
    v_mov_b32          v50, s58
    ds_store_b32       v50, v49 offset:$(FA_MASK_LDS)
    s_mov_b32          exec_lo, s65
    s_waitcnt          lgkmcnt(0)
    s_barrier
    v_mov_b32          v50, s59
    ds_load_b32        v48, v50 offset:$(FA_MASK_LDS)
    ds_load_b32        v49, v50 offset:$(FA_MASK_LDS + 4)
    ds_load_b32        v51, v50 offset:$(FA_MASK_LDS + 8)
    ds_load_b32        v52, v50 offset:$(FA_MASK_LDS + 12)
    s_waitcnt          lgkmcnt(0)
    v_or_b32           v48, v48, v49
    v_or_b32           v51, v51, v52
    v_or_b32           v48, v48, v51
    v_readfirstlane_b32 s58, v48
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     kv_tile_next
mask_skip_done:

    ; --- Step 4b: Batched K tile load ---
    v_lshrrev_b32      v48, 2, v0               ; kr = tid >> 2 (0..31)
    v_add_nc_u32       v48, s63, v48            ; k0 + kr
    v_and_b32          v49, 3, v0
    v_lshlrev_b32      v49, 3, v49              ; (tid & 3) * 8
    v_cmp_gt_u32       vcc_lo, s19, v48         ; k0 + kr < nkv
    s_mov_b32          s66, vcc_lo
.for r, 16, 32, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.if FA_N_K_CHUNKS == 8
.for r, 40, 48, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.for r, 56, 64, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.endif
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     k_load_q8
.for i, 0, $(FA_N_K_CHUNKS)
    .set _r, 16 + i * 4 + (i / 4) * 8 + (i / 6) * 8
    v_add_nc_u32       v50, $(i*32), v49
    v_cmp_gt_u32       vcc_lo, s16, v50
    s_and_b32          s58, vcc_lo, s66
    s_and_saveexec_b32 s65, s58
    global_load_b128   v[$(_r):$(_r+3)], v12, s[6:7] offset:$(i*64)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_K_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*32), s16
    s_cbranch_scc1     k_loads_issued
.endif
.endr
    s_branch           k_loads_issued
k_load_q8:
.for i, 0, $(FA_N_K_CHUNKS)
    .set _r, 16 + i * 4 + (i / 4) * 8 + (i / 6) * 8
    v_add_nc_u32       v50, $(i*32), v49
    v_cmp_gt_u32       vcc_lo, s16, v50
    s_and_b32          s58, vcc_lo, s66
    s_and_saveexec_b32 s65, s58
    global_load_b96    v[$(_r):$(_r+2)], v12, s[6:7] offset:$(i*34)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_K_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*32), s16
    s_cbranch_scc1     k_loads_issued
.endif
.endr
k_loads_issued:
    s_waitcnt          vmcnt(0)
    s_and_b32          s58, s27, 16
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_dequant_done
    v_and_b32          v65, 3, v0
    v_cmp_eq_u32       vcc_lo, 3, v65
    v_mov_b32          v65, 0x07060504
    v_cndmask_b32      v64, 0x05040302, v65, vcc_lo
.for i, 0, $(FA_N_K_CHUNKS)
    .set _r, 16 + i * 4 + (i / 4) * 8 + (i / 6) * 8
    fa35w_q8_dequant_fast v$(_r), v$(_r+1), v$(_r+2), v$(_r+3), v64, v65, v66, v67
.if i < (FA_N_K_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*32), s16
    s_cbranch_scc1     k_dequant_done
.endif
.endr
k_dequant_done:
.for i, 0, $(FA_N_K_CHUNKS)
    .set _r, 16 + i * 4 + (i / 4) * 8 + (i / 6) * 8
    v_add_nc_u32       v50, $(i*32), v49
    v_cmp_gt_u32       vcc_lo, s16, v50
    s_and_saveexec_b32 s65, vcc_lo
    ds_store_b128      v11, v[$(_r):$(_r+3)] offset:$(i*64)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_K_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*32), s16
    s_cbranch_scc1     k_lds_load_done
.endif
.endr
k_lds_load_done:
    s_waitcnt          lgkmcnt(0)
    s_barrier

    ; --- Step 4c: WMMA #1 (S = K @ Q^T) ---
.for r, 16, 32, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.if FA_Q_IN_VGPR
    ds_load_b128       v[40:43], v8 offset:0
    ds_load_b128       v[44:47], v8 offset:16
    ds_load_b128       v[64:67], v9 offset:0
    ds_load_b128       v[68:71], v9 offset:16
.for i, 0, 7
    .set _q0, 144 + i * 8
    s_cmp_lt_u32       $((i+1)*16), s16
    s_cbranch_scc0     wmma1_last_$(i)
.if i % 2 == 0
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[$(_q0):$(_q0+7)], v[16:23]
    ds_load_b128       v[56:59], v8 offset:$((i+1)*32)
    ds_load_b128       v[60:63], v8 offset:$((i+1)*32+16)
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[24:31], v[64:71], v[$(_q0):$(_q0+7)], v[24:31]
    ds_load_b128       v[48:51], v9 offset:$((i+1)*32)
    ds_load_b128       v[52:55], v9 offset:$((i+1)*32+16)
    s_branch           wmma1_next_$(i)
wmma1_last_$(i):
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[$(_q0):$(_q0+7)], v[16:23]
    s_waitcnt          lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[24:31], v[64:71], v[$(_q0):$(_q0+7)], v[24:31]
.else
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[56:63], v[$(_q0):$(_q0+7)], v[16:23]
    ds_load_b128       v[40:43], v8 offset:$((i+1)*32)
    ds_load_b128       v[44:47], v8 offset:$((i+1)*32+16)
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[24:31], v[48:55], v[$(_q0):$(_q0+7)], v[24:31]
    ds_load_b128       v[64:67], v9 offset:$((i+1)*32)
    ds_load_b128       v[68:71], v9 offset:$((i+1)*32+16)
    s_branch           wmma1_next_$(i)
wmma1_last_$(i):
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[56:63], v[$(_q0):$(_q0+7)], v[16:23]
    s_waitcnt          lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[24:31], v[48:55], v[$(_q0):$(_q0+7)], v[24:31]
.endif
    s_branch           wmma1_done
wmma1_next_$(i):
.endr
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[56:63], v[200:207], v[16:23]
    s_waitcnt          lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[24:31], v[48:55], v[200:207], v[24:31]
.else
.for i, 0, 16
    ds_load_b128       v[56:59], v7 offset:$(i*32)
    ds_load_b128       v[60:63], v7 offset:$(i*32+16)
    ds_load_b128       v[40:43], v8 offset:$(i*32)
    ds_load_b128       v[44:47], v8 offset:$(i*32+16)
    ds_load_b128       v[64:67], v9 offset:$(i*32)
    ds_load_b128       v[68:71], v9 offset:$(i*32+16)
    s_waitcnt          lgkmcnt(2)
    v_wmma_f32_16x16x16_f16 v[16:23], v[40:47], v[56:63], v[16:23]
    s_waitcnt          lgkmcnt(0)
    v_wmma_f32_16x16x16_f16 v[24:31], v[64:71], v[56:63], v[24:31]
.if i < 15
    s_cmp_ge_u32       $((i+1)*16), s16
    s_cbranch_scc1     wmma1_done
.endif
.endr
.endif
wmma1_done:
    s_barrier

    ; --- Step 4d: Scale, softcap, mask/tail, bias, online softmax ---
    fa35w_scale_scores 1
    fa35w_softcap
    fa35w_mask_and_tail_apply 1

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_apply_done
    v_cmp_gt_u32       vcc_lo, s18, v6          ; q_row < nq
    s_and_saveexec_b32 s65, vcc_lo
.if FA_BIAS_FAST
    s_add_u32          s58, s63, 32
    s_cmp_ge_u32       s19, s58                 ; k0 + 32 <= nkv ?
    s_cbranch_scc0     bias_apply_tail
    v_mul_lo_u32       v52, v2, s81             ; lane_m * bt_nb2
    v_mul_lo_u32       v53, v2, s82             ; lane_m * bi_nb1
    v_lshlrev_b32      v54, 3, v3               ; half * 8
    v_add_nc_u32       v54, s63, v54            ; k0 + half * 8
    v_lshlrev_b32      v55, 2, v54              ; * 4 bytes
    v_add_nc_u32       v53, v53, v55            ; bi_off
    s_clause           0x3
    global_load_b128   v[32:35], v53, s[78:79] offset:0
    global_load_b128   v[36:39], v53, s[78:79] offset:16
    global_load_b128   v[40:43], v53, s[78:79] offset:64
    global_load_b128   v[44:47], v53, s[78:79] offset:80
    s_waitcnt          vmcnt(0)
    v_cmp_ne_u32       vcc_lo, 0, v3            ; half == 1
.for h, 0, 2
    .set _src, 32 + h * 8
    .set _dst, 56 + h * 8
.for k, 0, 4
    v_permlanex16_b32  v48, v$(_src+k*2),   s70, s71
    v_permlanex16_b32  v49, v$(_src+k*2+1), s70, s71
    v_cndmask_b32      v$(_dst+k),   v$(_src+k*2), v49, vcc_lo
    v_cndmask_b32      v$(_dst+4+k), v48, v$(_src+k*2+1), vcc_lo
.endr
.endr
.for k, 0, 16
    v_lshl_add_u32     v$(56+k), v$(56+k), 2, v52
.endr
.for k, 0, 16
    global_load_b32    v$(32+k), v$(56+k), s[76:77]
.endr
    s_waitcnt          vmcnt(0)
.for k, 0, 16
    v_fma_f32          v$(16+k), s60, v$(32+k), v$(16+k)
.endr
    s_mov_b32          exec_lo, s65
    s_branch           bias_apply_done
bias_apply_tail:
.endif
    fa35w_bias_apply_slow_body
bias_apply_done:

    ; --- Issue V tile global_loads now to overlap DRAM latency with softmax/O-rescale/P-pack ---
    v_lshrrev_b32      v48, 3, v0               ; kr_pair (0..15)
    v_lshlrev_b32      v48, 1, v48              ; kr_pair * 2
    v_add_nc_u32       v48, s63, v48            ; k0_idx
    v_add_nc_u32       v49, 1, v48              ; k1_idx
    v_and_b32          v50, 7, v0
    v_lshlrev_b32      v50, 3, v50              ; (tid & 7) * 8
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_mov_b32          s74, vcc_lo              ; k0_idx < nkv
    v_cmp_gt_u32       vcc_lo, s19, v49
    s_mov_b32          s75, vcc_lo              ; k1_idx < nkv
.for r, 32, 48, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.if FA_N_V_CHUNKS == 4
.for r, 56, 72, 2
    v_dual_mov_b32     v$(r), 0 :: v_dual_mov_b32 v$(r+1), 0
.endr
.endif
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     v_load_q8
.for i, 0, $(FA_N_V_CHUNKS)
    .set _r, 32 + i * 8 + (i / 2) * 8
    v_add_nc_u32       v51, $(i*64), v50
    v_cmp_gt_u32       vcc_lo, s17, v51
    s_mov_b32          s58, vcc_lo
    s_and_b32          s59, s58, s74
    s_and_saveexec_b32 s65, s59
    global_load_b128   v[$(_r):$(_r+3)], v14, s[8:9] offset:$(i*128)
    s_mov_b32          exec_lo, s65
    s_and_b32          s59, s58, s75
    s_and_saveexec_b32 s65, s59
    global_load_b128   v[$(_r+4):$(_r+7)], v15, s[8:9] offset:$(i*128)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_V_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*64), s17
    s_cbranch_scc1     v_loads_issued
.endif
.endr
    s_branch           v_loads_issued
v_load_q8:
.for i, 0, $(FA_N_V_CHUNKS)
    .set _r, 32 + i * 8 + (i / 2) * 8
    v_add_nc_u32       v51, $(i*64), v50
    v_cmp_gt_u32       vcc_lo, s17, v51
    s_mov_b32          s58, vcc_lo
    s_and_b32          s59, s58, s74
    s_and_saveexec_b32 s65, s59
    global_load_b96    v[$(_r):$(_r+2)], v14, s[8:9] offset:$(i*68)
    s_mov_b32          exec_lo, s65
    s_and_b32          s59, s58, s75
    s_and_saveexec_b32 s65, s59
    global_load_b96    v[$(_r+4):$(_r+6)], v15, s[8:9] offset:$(i*68)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_V_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*64), s17
    s_cbranch_scc1     v_loads_issued
.endif
.endr
v_loads_issued:

    fa35w_rowmax_softmax
    fa35w_o_rescale    80, $(FA_N_O_TILES), 0, o_rescale_done
o_rescale_done:
    fa35w_exp2_rowsum  0
    fa35w_pack_p_serial

    ; --- Step 4e: Transpose prefetched V tile into V_lds (80B stride) ---
    s_waitcnt          vmcnt(0)
    s_and_b32          s58, s27, 32
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_dequant_done
    v_and_b32          v49, 3, v0
    v_cmp_eq_u32       vcc_lo, 3, v49
    v_mov_b32          v49, 0x07060504
    v_cndmask_b32      v48, 0x05040302, v49, vcc_lo
.for i, 0, $(FA_N_V_CHUNKS)
    .set _r, 32 + i * 8 + (i / 2) * 8
    fa35w_q8_dequant_fast v$(_r),   v$(_r+1), v$(_r+2), v$(_r+3), v48, v49, v50, v51
    fa35w_q8_dequant_fast v$(_r+4), v$(_r+5), v$(_r+6), v$(_r+7), v48, v49, v50, v51
.if i < (FA_N_V_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*64), s17
    s_cbranch_scc1     v_dequant_done
.endif
.endr
v_dequant_done:
    v_and_b32          v52, 7, v0
    v_lshlrev_b32      v52, 3, v52              ; (tid & 7) * 8
.for i, 0, $(FA_N_V_CHUNKS)
    .set _r, 32 + i * 8 + (i / 2) * 8
    v_add_nc_u32       v53, $(i*64), v52
    v_cmp_gt_u32       vcc_lo, s17, v53
    s_and_saveexec_b32 s65, vcc_lo
    fa35w_v_transpose_store $(_r), $(_r+4), $(i*5120)
    s_mov_b32          exec_lo, s65
.if i < (FA_N_V_CHUNKS - 1)
    s_cmp_ge_u32       $((i+1)*64), s17
    s_cbranch_scc1     v_lds_load_done
.endif
.endr
v_lds_load_done:
    s_waitcnt          lgkmcnt(0)
    s_barrier

    ; --- Step 4f: Software-pipelined WMMA #2 (O += V^T @ P^T) ---
    ds_load_b128       v[40:43], v10 offset:0
    ds_load_b128       v[44:47], v10 offset:16
    ds_load_b128       v[56:59], v10 offset:32
    ds_load_b128       v[60:63], v10 offset:48
    fa35w_wmma2_pipelined 80, $(FA_N_O_TILES), 0, 0, wmma2_done, wmma2
wmma2_done:
    s_barrier

    fa35w_kv_tile_next

kv_tile_done:
    fa35w_epilogue_sinks_hdr
    fa35w_o_rescale    80, $(FA_N_O_TILES), 0, epilogue_no_sinks
epilogue_no_sinks:
    fa35w_epilogue_sinv

    ; Normalize, shuffle RDNA 3.5 O[even/odd] -> [0..7/8..15], store coalesced b128
    v_mul_lo_u32       v48, v6, s46             ; q_row * dst_nb2
    v_lshlrev_b32      v49, 5, v3               ; half * 32
    v_add_nc_u32       v48, v48, v49
    v_cmp_gt_u32       vcc_lo, s18, v6          ; q_row < nq
    s_mov_b32          s65, vcc_lo
    v_cmp_ne_u32       vcc_lo, 0, v3            ; half == 1
    s_mov_b32          s66, vcc_lo
.for i, 0, $(FA_N_O_TILES)
    fa35w_epilogue_store_tile $(80+i*8), 64, $(i*64)
.if i < (FA_N_O_TILES - 1)
    s_cmp_ge_u32       $((i+1)*16), s17
    s_cbranch_scc1     epilogue_store_done
.endif
.endr
epilogue_store_done:
    s_waitcnt_vscnt    null, 0
    s_endpgm
