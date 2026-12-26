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

.ifndef IQ_IS_IQ1_M
.equ IQ_IS_IQ1_M, 0
.endif

.arch gfx1201
.wg_dims 2
.lds 7680

.macro iq_i8x4_to_bf16x2_pair src_reg, dst_lo, dst_hi
    v_bfe_i32          v4, \src_reg, 0, 8
    v_cvt_f32_i32      v4, v4
    v_mul_f32          v4, v4, v1
    v_add_nc_u32       v4, 0x7fff, v4
    v_bfe_i32          v5, \src_reg, 8, 8
    v_cvt_f32_i32      v5, v5
    v_mul_f32          v5, v5, v1
    v_add_nc_u32       v5, 0x7fff, v5
    v_perm_b32         \dst_lo, v5, v4, s51
    v_bfe_i32          v4, \src_reg, 16, 8
    v_cvt_f32_i32      v4, v4
    v_mul_f32          v4, v4, v1
    v_add_nc_u32       v4, 0x7fff, v4
    v_bfe_i32          v5, \src_reg, 24, 8
    v_cvt_f32_i32      v5, v5
    v_mul_f32          v5, v5, v1
    v_add_nc_u32       v5, 0x7fff, v5
    v_perm_b32         \dst_hi, v5, v4, s51
.endm

    s_load_b512        s[16:31], s[0:1], 0x0  scope:SCOPE_CU
    s_load_b256        s[32:39], s[0:1], 0x40 scope:SCOPE_CU ; b_has_slot, bias_nb1, ptr_bias, ptr_lut(ptr_scale)
    s_wait_kmcnt       0
    s_mov_b32          s44, s36            ; ptr_lut_lo
    s_mov_b32          s45, s37            ; ptr_lut_hi

    s_and_b32          s8, ttmp7, 0xffff
    s_lshl_b32         s8, s8, 8
    s_add_co_u32       s22, s22, s8
    s_add_co_ci_u32    s23, s23, 0
    s_load_b64         s[36:37], s[22:23], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    ; s36 = eid, s37 = n_cols
    s_cmp_eq_i32       s36, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     done

    s_lshl_b32         s4, ttmp9, 6        ; row0 = wgid_x * 64
    v_and_b32          v1, 31, v0          ; lane
    v_and_b32          v29, 15, v1         ; r16 (0..15)
    v_lshrrev_b32      v30, 4, v1          ; k_half (0..1)
    v_lshrrev_b32      v2, 5, v0
    v_readfirstlane_b32 s10, v2            ; wid (0..3)
    s_and_b32          s11, s10, 1
    s_lshl_b32         s11, s11, 5         ; wx_m = (wid & 1) * 32
    s_lshr_b32         s13, s10, 1
    s_lshl_b32         s13, s13, 4         ; wy_n = (wid >> 1) * 16

.for r, 32, 48
    v_mov_b32          v$(r), 0
.endr

    s_cmp_eq_i32       s36, -2
    s_cbranch_scc1     epilogue

    ; ptr_a += eid * nb02 + row0 * nb01
    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9
    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9

    ; WMMA LDS read addresses
    v_add_nc_u32       v1, s11, v29
    v_mul_lo_u32       v14, v1, 80
    v_lshlrev_b32      v2, 4, v30
    v_add_nc_u32       v14, v14, v2        ; lds_a_rd
    v_add_nc_u32       v1, s13, v29
    v_mul_lo_u32       v15, v1, 80
    v_add_nc_u32       v15, v15, v2
    v_add_nc_u32       v15, 5120, v15      ; lds_b_rd

    ; A tile loader mapping: a_row = tid>>1 (0..63), a_half = tid&1 (0..1)
    v_lshrrev_b32      v4, 1, v0           ; a_row
    v_and_b32          v12, 1, v0          ; a_half
    v_mul_lo_u32       v13, v4, 80
    v_lshlrev_b32      v6, 5, v12
    v_add_nc_u32       v13, v13, v6        ; lds_a_wr
    s_sub_co_u32       s8, s25, 1
    s_sub_co_u32       s8, s8, s4          ; max_local_row = M - 1 - row0
    v_cmp_gt_u32       vcc_lo, s8, v4
    v_cndmask_b32      v6, s8, v4, vcc_lo
    v_mul_lo_u32       v10, v6, s26        ; a_row_off

    ; B tile loader mapping: b_col = tid>>2 (0..31), b_k8 = tid&3 (0..3)
    v_lshrrev_b32      v1, 2, v0           ; b_col
    v_and_b32          v2, 3, v0           ; b_k8
    v_mul_lo_u32       v28, v1, 80
    v_lshlrev_b32      v3, 4, v2
    v_add_nc_u32       v28, v28, v3
    v_add_nc_u32       v28, 5120, v28      ; lds_b_wr
    s_sub_co_u32       s8, s37, 1          ; n_cols - 1
    v_min_u32          v3, s8, v1          ; clamped_b_col
    v_lshlrev_b32      v3, 2, v3
    global_load_b32    v4, v3, s[22:23] offset:8 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v5, 16, v4          ; tok
    v_and_b32          v6, 0xffff, v4      ; slot
    v_mul_lo_u32       v11, v5, s29        ; tok * nb12
    s_cmp_eq_u32       s32, 0
    s_cbranch_scc1     b_no_slot
    v_mul_lo_u32       v5, v6, s28
    v_add_nc_u32       v11, v11, v5
b_no_slot:
    v_lshlrev_b32      v5, 5, v2           ; b_k8 * 32
    v_add_nc_u32       v11, v11, v5        ; b_off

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
    v_mul_lo_u32       v58, $(IQ_HALF_MUL), v12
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

    s_add_co_u32       s16, s16, $(IQ_BLK_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_sub_co_u32       s12, s12, 1
    s_cmp_gt_u32       s12, 0
    s_cbranch_scc1     sb_loop

epilogue:
    v_add_nc_u32       v4, s13, v29        ; local_n = wy_n + r16 (0..31)
    v_cmp_gt_u32       vcc_lo, s37, v4     ; local_n < n_cols
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz    epi_done

    v_lshlrev_b32      v2, 3, v30          ; lane_m0 (0 or 8)
    v_add_nc_u32       v3, s11, v2         ; local_m0 = wx_m + lane_m0
    v_add_nc_u32       v5, s4, v3          ; global_m0 = row0 + local_m0
    v_lshlrev_b32      v8, 2, v5           ; global_m0 * 4

    v_lshlrev_b32      v2, 2, v4
    global_load_b32    v6, v2, s[22:23] offset:8 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v2, 16, v6          ; tok
    v_and_b32          v6, 0xffff, v6      ; slot
    v_mul_lo_u32       v7, v2, s31         ; tok * nb2
    v_mul_lo_u32       v2, v6, s30         ; slot * nb1
    v_add_nc_u32       v7, v7, v2
    v_add_nc_u32       v7, v7, v8          ; c_off

    s_add_co_u32       s8, s4, s11
    s_add_co_u32       s8, s8, 32
    s_cmp_ge_u32       s25, s8
    s_cbranch_scc0     epilogue_edge

    s_or_b32           s8, s34, s35
    s_cmp_eq_u32       s8, 0
    s_cbranch_scc1     int_store
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     int_store
    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s33
    v_mul_hi_u32       v3, v1, s33
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s34, s34, s8
    s_add_co_ci_u32    s35, s35, s9
    global_load_b128   v[16:19], v8, s[34:35] offset:0  scope:SCOPE_CU
    global_load_b128   v[20:23], v8, s[34:35] offset:16 scope:SCOPE_CU
    global_load_b128   v[24:27], v8, s[34:35] offset:64 scope:SCOPE_CU
    global_load_b128   v[48:51], v8, s[34:35] offset:80 scope:SCOPE_CU
    s_wait_loadcnt     0
.for k, 0, 4
    v_add_f32          v$(32 + k), v$(32 + k), v$(16 + k)
    v_add_f32          v$(36 + k), v$(36 + k), v$(20 + k)
    v_add_f32          v$(40 + k), v$(40 + k), v$(24 + k)
    v_add_f32          v$(44 + k), v$(44 + k), v$(48 + k)
.endr
int_store:
    global_store_b128  v7, v[32:35], s[20:21] offset:0  scope:SCOPE_CU
    global_store_b128  v7, v[36:39], s[20:21] offset:16 scope:SCOPE_CU
    global_store_b128  v7, v[40:43], s[20:21] offset:64 scope:SCOPE_CU
    global_store_b128  v7, v[44:47], s[20:21] offset:80 scope:SCOPE_CU
    s_branch           epi_done

epilogue_edge:
    s_or_b32           s8, s34, s35
    s_cmp_eq_u32       s8, 0
    s_cbranch_scc1     edge_no_bias
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     edge_no_bias
    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s33
    v_mul_hi_u32       v3, v1, s33
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s34, s34, s8
    s_add_co_ci_u32    s35, s35, s9
.for m_idx, 0, 16
    .equ M_OFF, (m_idx < 8) ? m_idx : (16 + m_idx - 8)
    v_add_nc_u32       v9, $(M_OFF), v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_load_b32    v16, v8, s[34:35] offset:$(M_OFF * 4) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_add_f32          v$(32 + m_idx), v$(32 + m_idx), v16
    s_mov_b32          exec_lo, s9
.endr
edge_no_bias:
.for m_idx, 0, 16
    .equ M_OFF, (m_idx < 8) ? m_idx : (16 + m_idx - 8)
    v_add_nc_u32       v9, $(M_OFF), v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(32 + m_idx), s[20:21] offset:$(M_OFF * 4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s9
.endr
epi_done:
    s_mov_b32          exec_lo, s10
    s_wait_storecnt    0
done:
    s_endpgm
