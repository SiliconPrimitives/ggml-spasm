; Shared prologue, B-pack + 2x1 WMMA step, and epilogue macros for RDNA4 (gfx1201)
; MUL_MAT_ID *_wmma32 kernels (64x32 tile, 4 waves/WG = 128 threads, .lds 7680).
.once

; mode: STD | NVFP4 (save wscale s[46:48]) | MAGIC (load magic consts s[50:53]) | IQ_LUT (save ptr_lut s[44:45])
.macro MMI32_PROLOGUE_HEAD mode=STD, magic_sub=0, a_half_reg=v5
.include "arch/ops.inc"
.wg_dims 2
.lds 7680

    s_load_b512        s[16:31], s[0:1], 0x0  $(ARCH_SCOPE_CU)
    s_load_b256        s[32:39], s[0:1], 0x40 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
.ifeqs \mode, STD
.elseifeqs \mode, NVFP4
    s_mov_b32          s46, s36
    s_mov_b32          s47, s37
    s_mov_b32          s48, s38
.elseifeqs \mode, MAGIC
    s_mov_b32          s50, 0x64646464
    s_mov_b32          s51, 0x04010400
    s_mov_b32          s52, 0x04030402
    s_mov_b32          s53, $(\magic_sub)
.elseifeqs \mode, IQ_LUT
    s_mov_b32          s44, s36            ; ptr_lut_lo
    s_mov_b32          s45, s37            ; ptr_lut_hi
.else
    .error "MMI32_PROLOGUE_HEAD: unsupported mode '\mode' (expected STD, NVFP4, MAGIC, or IQ_LUT)"
.endif

    ARCH_WGID_Y        s8
    s_lshl_b32         s8, s8, 8
    ARCH_S_ADD_U32       s22, s22, s8
    ARCH_S_ADDC_U32    s23, s23, 0
    s_load_b64         s[36:37], s[22:23], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    s_cmp_eq_i32       s36, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     done

    s_lshl_b32         s4, $(ARCH_WGID_X), 6        ; row0 = wgid_x * 64
    v_and_b32          v1, 31, v0          ; lane
    v_and_b32          v29, 15, v1         ; r16 (0..15)
    v_lshrrev_b32      v30, 4, v1          ; k_half (0..1)
    v_lshrrev_b32      v2, 5, v0
    v_readfirstlane_b32 s10, v2            ; wid (0..3)
    s_and_b32          s11, s10, 1
    s_lshl_b32         s11, s11, 5         ; wx_m = (wid & 1) * 32
    s_lshr_b32         s13, s10, 1
    s_lshl_b32         s13, s13, 4         ; wy_n = (wid >> 1) * 16

.for _r, 32, 48
    v_mov_b32          v$(_r), 0
.endr

    s_cmp_eq_i32       s36, -2
    s_cbranch_scc1     epilogue

    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9

    v_add_nc_u32       v1, s11, v29
    v_mul_lo_u32       v14, v1, 80
.if !ARCH_IS_RDNA35
    v_lshlrev_b32      v2, 4, v30
    v_add_nc_u32       v14, v14, v2        ; lds_a_rd
.endif
    v_add_nc_u32       v1, s13, v29
    v_mul_lo_u32       v15, v1, 80
.if !ARCH_IS_RDNA35
    v_add_nc_u32       v15, v15, v2
.endif
    v_add_nc_u32       v15, 5120, v15      ; lds_b_rd

    v_lshrrev_b32      v4, 1, v0           ; a_row (0..63)
    v_and_b32          \a_half_reg, 1, v0  ; a_half (0..1)
    v_mul_lo_u32       v13, v4, 80
    v_lshlrev_b32      v6, 5, \a_half_reg
    v_add_nc_u32       v13, v13, v6        ; lds_a_wr
    ARCH_S_SUB_U32       s8, s25, 1
    ARCH_S_SUB_U32       s8, s8, s4          ; max_local_row = M - 1 - row0
    v_cmp_gt_u32       vcc_lo, s8, v4
    v_cndmask_b32      v6, s8, v4, vcc_lo
    v_mul_lo_u32       v10, v6, s26        ; a_row_off
.endm

.macro MMI32_PROLOGUE_B
    v_lshrrev_b32      v1, 2, v0           ; b_col (0..31)
    v_and_b32          v2, 3, v0           ; b_k8 (0..3)
    v_mul_lo_u32       v28, v1, 80
    v_lshlrev_b32      v3, 4, v2
    v_add_nc_u32       v28, v28, v3
    v_add_nc_u32       v28, 5120, v28      ; lds_b_wr
    ARCH_S_SUB_U32       s8, s37, 1          ; n_cols - 1
    v_min_u32          v3, s8, v1          ; clamped_b_col
    v_lshlrev_b32      v3, 2, v3
    global_load_b32    v4, v3, s[22:23] offset:8 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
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
.endm

; 2x1 WMMA step (K=32, 2x K=16 halves) from linear LDS (v14=A, v15=B).
; RDNA 4 uses 4-VGPR fragments v[16:19], v[20:23], v[24:27];
; RDNA 3.5 uses 8-VGPR v[16:23], v[80:87], v[88:95] (preserving v[28:30] = lds_b_wr, r16, k_half).
.macro MMI32_WMMA_STEP is_bf16=0
.for _kh, 0, 2
.if ARCH_IS_RDNA35
    ds_load_b128       v[16:19], v14 offset:$(_kh * 32)
    ds_load_b128       v[20:23], v14 offset:$(_kh * 32 + 16)
    ds_load_b128       v[80:83], v14 offset:$(1280 + _kh * 32)
    ds_load_b128       v[84:87], v14 offset:$(1280 + _kh * 32 + 16)
    ds_load_b128       v[88:91], v15 offset:$(_kh * 32)
    ds_load_b128       v[92:95], v15 offset:$(_kh * 32 + 16)
    ARCH_WAIT_DS       0
.if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:23], v[88:95], v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[80:87], v[88:95], v[40:47]
.else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:23], v[88:95], v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[80:87], v[88:95], v[40:47]
.endif
.else
    ds_load_b128       v[16:19], v14 offset:$(_kh * 32)
    ds_load_b128       v[20:23], v14 offset:$(1280 + _kh * 32)
    ds_load_b128       v[24:27], v15 offset:$(_kh * 32)
    ARCH_WAIT_DS       0
.if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[20:23], v[24:27], v[40:47]
.else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[20:23], v[24:27], v[40:47]
.endif
.endif
.endr
.endm

; Wait for B loads (v[48:55]), pack F32->F16 into LDS, barrier, 2x1 WMMA (K=32), barrier.
.macro MMI32_B_STORE_AND_WMMA adv_b=1
    ARCH_WAIT_LOAD     0
    v_cvt_pk_rtz_f16_f32 v6, v48, v49
    v_cvt_pk_rtz_f16_f32 v7, v50, v51
    v_cvt_pk_rtz_f16_f32 v8, v52, v53
    v_cvt_pk_rtz_f16_f32 v9, v54, v55
    ds_store_b128      v28, v[6:9] offset:0
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    MMI32_WMMA_STEP    is_bf16=0
    ARCH_BARRIER
.if $(\adv_b)
    ARCH_S_ADD_U32     s18, s18, 128
    ARCH_S_ADDC_U32    s19, s19, 0
.endif
.endm

.macro MMI32_EPILOGUE has_wscale=0
epilogue:
    ARCH_WMMA_ACC_SHUFFLE 32, 2
.if $(\has_wscale)
    s_or_b32           s9, s46, s47
    s_cmp_eq_u32       s9, 0
    s_cbranch_scc1     no_wscale
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     no_wscale
    s_mul_i32          s9, s36, s48
    ARCH_S_ADD_U32       s46, s46, s9
    ARCH_S_ADDC_U32    s47, s47, 0
    s_load_b32         s9, s[46:47], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
.for _r, 32, 48
    v_mul_f32          v$(_r), s9, v$(_r)
.endr
no_wscale:
.endif
    v_add_nc_u32       v4, s13, v29        ; local_n = wy_n + r16 (0..31)
    v_cmp_gt_u32       vcc_lo, s37, v4     ; local_n < n_cols
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz    epi_done

    v_lshlrev_b32      v2, 3, v30          ; lane_m0 (0 or 8)
    v_add_nc_u32       v3, s11, v2         ; local_m0 = wx_m + lane_m0
    v_add_nc_u32       v5, s4, v3          ; global_m0 = row0 + local_m0
    v_lshlrev_b32      v8, 2, v5           ; global_m0 * 4

    v_lshlrev_b32      v2, 2, v4
    global_load_b32    v6, v2, s[22:23] offset:8 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_lshrrev_b32      v2, 16, v6          ; tok
    v_and_b32          v6, 0xffff, v6      ; slot
    v_mul_lo_u32       v7, v2, s31         ; tok * nb2
    v_mul_lo_u32       v2, v6, s30         ; slot * nb1
    v_add_nc_u32       v7, v7, v2
    v_add_nc_u32       v7, v7, v8          ; c_off

    ARCH_S_ADD_U32       s8, s4, s11
    ARCH_S_ADD_U32       s8, s8, 32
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
    ARCH_S_ADD_U32       s34, s34, s8
    ARCH_S_ADDC_U32    s35, s35, s9
    global_load_b128   v[16:19], v8, s[34:35] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[20:23], v8, s[34:35] offset:16 $(ARCH_SCOPE_CU)
    global_load_b128   v[24:27], v8, s[34:35] offset:64 $(ARCH_SCOPE_CU)
    global_load_b128   v[48:51], v8, s[34:35] offset:80 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
.for _k, 0, 4
    v_add_f32          v$(32 + _k), v$(32 + _k), v$(16 + _k)
    v_add_f32          v$(36 + _k), v$(36 + _k), v$(20 + _k)
    v_add_f32          v$(40 + _k), v$(40 + _k), v$(24 + _k)
    v_add_f32          v$(44 + _k), v$(44 + _k), v$(48 + _k)
.endr
int_store:
    global_store_b128  v7, v[32:35], s[20:21] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[36:39], s[20:21] offset:16 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[40:43], s[20:21] offset:64 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[44:47], s[20:21] offset:80 $(ARCH_SCOPE_CU)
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
    ARCH_S_ADD_U32       s34, s34, s8
    ARCH_S_ADDC_U32    s35, s35, s9
.for _i, 0, 16
.set _off, ((_i / 8) * 16 + (_i % 8))
    v_add_nc_u32       v9, _off, v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_load_b32    v16, v8, s[34:35] offset:$(_off * 4) $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_add_f32          v$(32 + _i), v$(32 + _i), v16
    s_mov_b32          exec_lo, s9
.endr
edge_no_bias:
.for _i, 0, 16
.set _off, ((_i / 8) * 16 + (_i % 8))
    v_add_nc_u32       v9, _off, v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(32 + _i), s[20:21] offset:$(_off * 4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
.endr
epi_done:
    s_mov_b32          exec_lo, s10
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm
