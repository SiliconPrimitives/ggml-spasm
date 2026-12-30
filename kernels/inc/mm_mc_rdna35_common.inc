; Shared macros for RDNA 3.5 (gfx1150) 32-Row x 16-Col (MC16) and 32-Row x 32-Col (MC32)
; INT8 WMMA MUL_MAT K-quant / IQ4_XS x Q8_1 -> F32 kernels.
.once

; Dual-arch 16-byte quant chunk load (RDNA 3.5: b128 from vhdr; RDNA 4: b64 from v_a_q = vhdr + half*8)
.macro MC_LOAD_Q16 dst, vhdr, sptr, off
.if ARCH_IS_RDNA35
    global_load_b128   v[$(\dst):$(\dst+3)], \vhdr, \sptr, offset:$(\off)
.else
    global_load_b64    v[$(\dst):$(\dst+1)], v$(v_a_q), \sptr, offset:$(\off)
.endif
.endm

; Dual-arch 16x16x16 INT8 WMMA (RDNA 3.5: 4 VGPRs/operand; RDNA 4: 2 VGPRs/operand)
.macro MC_WMMA_I8 dst, a_base, b_base, acc
.if ARCH_IS_RDNA35
    v_wmma_i32_16x16x16_i8 v[$(\dst):$(\dst+7)], v[$(\a_base):$(\a_base+3)], v[$(\b_base):$(\b_base+3)], \acc
.else
    v_wmma_i32_16x16x16_i8 v[$(\dst):$(\dst+7)], v[$(\a_base):$(\a_base+1)], v[$(\b_base):$(\b_base+1)], \acc
.endif
.endm

; Build 512 B dual-nibble IQ4_XS LUT in LDS[0..511] via 16 B base at LDS[512..527].
; Uses v[vb..vb+7] as scratch (MC16: vb=84; MC32: vb=20).
.macro MC_IQ4XS_BUILD_LUT vb
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s4, vcc_lo
    v_mov_b32          v$(\vb), 512
    v_mov_b32          v$(\vb+4), 0xbfad9881
    v_mov_b32          v$(\vb+5), 0xf6eaddcf
    v_mov_b32          v$(\vb+6), 0x26190d01
    v_mov_b32          v$(\vb+7), 0x71594535
    ds_store_b128      v$(\vb), v[$(\vb+4):$(\vb+7)]
    s_mov_b32          exec_lo, s4
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    .for _lut_h, 0, 2
        .if _lut_h == 0
    v_mov_b32          v$(\vb), v0
        .else
    v_add_nc_u32       v$(\vb), 128, v0
        .endif
    v_and_b32          v$(\vb+1), 15, v$(\vb)
    v_add_nc_u32       v$(\vb+1), 512, v$(\vb+1)
    v_lshrrev_b32      v$(\vb+2), 4, v$(\vb)
    v_add_nc_u32       v$(\vb+2), 512, v$(\vb+2)
    ds_load_u8         v$(\vb+3), v$(\vb+1)
    ds_load_u8         v$(\vb+4), v$(\vb+2)
    ARCH_WAIT_DS       0
    v_lshl_or_b32      v$(\vb+3), v$(\vb+4), 8, v$(\vb+3)
    v_lshlrev_b32      v$(\vb+5), 1, v$(\vb)
    ds_store_b16       v$(\vb+5), v$(\vb+3)
    .endr
    ARCH_WAIT_DS       0
    ARCH_BARRIER
.endm

; ============================================================================
; MC16 (32-Row x 16-Col) shared prologue, loop helpers, and epilogue
; ============================================================================

.macro MC16_PROLOGUE sb_bytes, is_t16, has_lut
    s_mov_b32          s36, $(ARCH_WGID_X)          ; wgid_x
    ARCH_WGID_YZ       s11, s12                     ; wgid_y, wgid_z (head)

    s_load_b512        s[16:31], s[0:1], 0x0
    ARCH_WAIT_KM       0

    v_and_b32          v88, 31, v0                  ; lane (0..31)
    v_and_b32          v72, 15, v88                 ; lane_m (0..15)
    v_lshrrev_b32      v73, 4, v88                  ; half (0..1)
    v_lshrrev_b32      v89, 5, v0
    v_readfirstlane_b32 s32, v89                    ; wid (0..3)
    s_lshr_b32         s33, s32, 1                  ; pair_id (0..1)
    s_and_b32          s34, s32, 1                  ; k_wid (0..1)

    ; WG-level bounds (all 4 waves agree -> safe early exit before ARCH_BARRIER)
    s_lshl_b32         s36, s36, 5                  ; wg_row0 = wgid_x * 32
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_lshl_b32         s11, s11, 4                  ; col0 = wgid_y * 16
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done

    .if \has_lut
    MC_IQ4XS_BUILD_LUT 84
    .endif

    ; Pair row0 = wg_row0 + pair_id * 16
    s_lshl_b32         s4,  s33, 4
    ARCH_S_ADD_U32          s36, s36, s4                 ; row0 for this pair

    ARCH_S_SUB_U32          s37, s31, s11
    s_min_u32          s37, s37, 16                 ; n_cols (1..16)
.if ARCH_IS_RDNA35
    ARCH_S_ADD_U32     s39, s37, 1
    s_lshr_b32         s39, s39, 1                  ; nv = (n_cols + 1) >> 1 (1..8)
.else
    s_min_u32          s39, s37, 8                  ; nv = min(n_cols, 8) (1..8)
.endif

    ; Zero superblock accumulators v[0:7]
    .for _z, 0, 4
    v_dual_mov_b32     v$(_z*2), 0 :: v_dual_mov_b32 v$(_z*2+1), 0
    .endr

    ; If pair 1 is completely past M, skip K-loop but still hit ARCH_BARRIER!
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     k_loop_done

    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s13, s12, s29
head_a_done:

    ; ptr_a += row0 * nb01 + head_a * nb02
    s_mul_i32          s4,  s36, s25
    s_mul_hi_u32       s5,  s36, s25
    ARCH_S_ADD_U32          s16, s16, s4
    ARCH_S_ADDC_U32         s17, s17, s5
    s_mul_i32          s4,  s13, s26
    s_mul_hi_u32       s5,  s13, s26
    ARCH_S_ADD_U32          s16, s16, s4
    ARCH_S_ADDC_U32         s17, s17, s5

    ; ptr_c += col0 * nb1 + head * nb2 + row0 * 4
    s_mul_i32          s4,  s11, s27
    s_mul_hi_u32       s5,  s11, s27
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, s5
    s_mul_i32          s4,  s12, s28
    s_mul_hi_u32       s5,  s12, s28
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, s5
    s_lshl_b32         s4,  s36, 2
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, 0

    ; col_idx0 = head * N + col0; advance ptr_qs and ptr_ds
    s_mul_i32          s8,  s12, s31
    ARCH_S_ADD_U32          s8,  s8,  s11
    s_lshr_b32         s10, s24, 2                  ; ds_col_bytes = K / 4
    s_mul_i32          s4,  s8,  s24
    s_mul_hi_u32       s5,  s8,  s24
    ARCH_S_ADD_U32          s18, s18, s4
    ARCH_S_ADDC_U32         s19, s19, s5
    s_mul_i32          s4,  s8,  s10
    s_mul_hi_u32       s5,  s8,  s10
    ARCH_S_ADD_U32          s20, s20, s4
    ARCH_S_ADDC_U32         s21, s21, s5

    .if \is_t16
    v_lshlrev_b32      v74, 4,   v72                ; v_a_off = lane_m * 16
    .else
    ARCH_S_SUB_U32          s4,  s30, s36
    ARCH_S_SUB_U32          s4,  s4,  1
    v_min_u32          v89, s4,  v72
    v_mul_lo_u32       v74, v89, s25                ; v_a_off = row_safe * nb01
    .endif

    ; Per-lane X.qs offset (+ half*8 on RDNA 4, plus v_a_q = v74 + half*8)
    v_cmp_gt_u32       vcc_lo, s37, v72
    s_mov_b32          s38, vcc_lo                  ; s_col_valid
    v_mov_b32          v89, 0
    v_cndmask_b32      v89, v89, v72, vcc_lo
    v_mul_lo_u32       v75, v89, s24                ; v_x_off = col_safe * K
.if !ARCH_IS_RDNA35
    v_lshlrev_b32      v89, 3, v73                  ; half * 8
    v_add_nc_u32       v$(v_a_q), v74, v89
    v_add_nc_u32       v75, v75, v89
.endif

    ; Per-lane X.ds offsets: RDNA 3.5 -> 2*j_local+half (+8); RDNA 4 -> 8*half+j_local (+4)
    ARCH_S_SUB_U32     s4,  s37, 1
    v_lshrrev_b32      v89, 2, v72                  ; j_local (0..3)
.if ARCH_IS_RDNA35
    v_lshl_or_b32      v89, v89, 1, v73             ; 2*j_local + half
.else
    v_lshl_or_b32      v89, v73, 3, v89             ; 8*half + j_local
.endif
    v_and_b32          v90, 3, v72
    v_lshlrev_b32      v90, 4, v90                  ; pair * 16
    v_min_u32          v91, s4,  v89
    v_mul_lo_u32       v76, v91, s10
    v_add_nc_u32       v76, v76, v90                ; v_x_ds_lo_off
.if ARCH_IS_RDNA35
    v_add_nc_u32       v89, 8,   v89
.else
    v_add_nc_u32       v89, 4,   v89
.endif
    v_min_u32          v91, s4,  v89
    v_mul_lo_u32       v77, v91, s10
    v_add_nc_u32       v77, v77, v90                ; v_x_ds_hi_off

    ; Preload 16 broadcast masks for v_permlane16_b32 into s[48:63]
    .for _m, 0, 16
    s_mov_b32          s$(48+_m), $(_m * 0x11111111)
    .endr

    s_lshr_b32         s40, s24, 8                  ; n_sb = K / 256
    s_mov_b32          s41, s34                     ; sb_idx = k_wid (0..1)
    s_cmp_lt_u32       s41, s40
    s_cbranch_scc0     k_loop_done

    s_cmp_eq_u32       s34, 0
    s_cbranch_scc1     ptr_init_done
    ARCH_S_ADD_U32          s16, s16, $(\sb_bytes)
    ARCH_S_ADDC_U32         s17, s17, 0
    ARCH_S_ADD_U32          s18, s18, 256
    ARCH_S_ADDC_U32         s19, s19, 0
    ARCH_S_ADD_U32          s20, s20, 64
    ARCH_S_ADDC_U32         s21, s21, 0
ptr_init_done:
.endm

.macro MC16_DISPATCH
    s_cmp_eq_u32       s37, 16
    s_cbranch_scc1     k_loop_16f
.if ARCH_IS_RDNA35
    s_cmp_le_u32       s37, 4
    s_cbranch_scc1     k_loop_4
    s_cmp_le_u32       s37, 8
    s_cbranch_scc1     k_loop_8
.else
    ; RDNA 4 linear layout (col = 8*half + j): n_cols<=4 needs j=0..3 (nv_regs=4 = k_loop_8); n_cols>4 needs nv_regs=8
    s_cmp_le_u32       s37, 4
    s_cbranch_scc1     k_loop_8
.endif
.endm

.macro MC16_LOAD_X xbase, xoff, is_fast
.if ARCH_IS_RDNA35
    .if \is_fast == 0
    v_dual_mov_b32     v$(\xbase), 0 :: v_dual_mov_b32 v$(\xbase+1), 0
    v_dual_mov_b32     v$(\xbase+2), 0 :: v_dual_mov_b32 v$(\xbase+3), 0
    v_dual_mov_b32     v$(\xbase+4), 0 :: v_dual_mov_b32 v$(\xbase+5), 0
    v_dual_mov_b32     v$(\xbase+6), 0 :: v_dual_mov_b32 v$(\xbase+7), 0
    s_and_saveexec_b32 s4, s38
    .endif
    global_load_b128   v[$(\xbase):$(\xbase+3)], v75, s[18:19], offset:$(\xoff)
    global_load_b128   v[$(\xbase+4):$(\xbase+7)], v75, s[18:19], offset:$(\xoff+16)
    .if \is_fast == 0
    s_mov_b32          exec_lo, s4
    .endif
.else
    .if \is_fast == 0
    v_dual_mov_b32     v$(\xbase), 0 :: v_dual_mov_b32 v$(\xbase+1), 0
    v_dual_mov_b32     v$(\xbase+4), 0 :: v_dual_mov_b32 v$(\xbase+5), 0
    s_and_saveexec_b32 s4, s38
    .endif
    global_load_b64    v[$(\xbase):$(\xbase+1)], v75, s[18:19], offset:$(\xoff)
    global_load_b64    v[$(\xbase+4):$(\xbase+5)], v75, s[18:19], offset:$(\xoff+16)
    .if \is_fast == 0
    s_mov_b32          exec_lo, s4
    .endif
.endif
.endm

.macro MC16_LOAD_DS nv_regs
    global_load_b128   v[64:67], v76, s[20:21], offset:0
    .if \nv_regs == 8
    global_load_b128   v[68:71], v77, s[20:21], offset:0
    .endif
.endm

.macro MC16_ZERO_SUBACC nv_regs, has_m
    .for _z, 0, (\nv_regs / 2)
    v_dual_mov_b32     v$(8+_z*2), 0 :: v_dual_mov_b32 v$(9+_z*2), 0
        .if \has_m
    v_dual_mov_b32     v$(16+_z*2), 0 :: v_dual_mov_b32 v$(17+_z*2), 0
        .endif
    .endr
.endm

.macro MC16_PRECOMPUTE_DS_SUM nv_regs
    .for _d, 0, (\nv_regs == 8 ? 4 : 2)
    v_bfe_i32          v88, v$(65+_d*2), 0, 16
    v_ashrrev_i32      v89, 16, v$(65+_d*2)
    v_add_nc_u32       v88, v88, v89
    v_cvt_f32_i32      v88, v88
    v_mul_f32          v$(65+_d*2), v$(64+_d*2), v88
    .endr
.endm

.macro MC16_CVT_SCALE nv_regs, dst_base, dual_op
    v_mov_b32          v91, v78
    .for _r, 0, \nv_regs
    v_cvt_f32_i32      v$(56+_r), v$(56+_r)
    .endr
    .for _p, 0, (\nv_regs / 2)
    \dual_op           v$(\dst_base+_p*2), v78, v$(56+_p*2) :: \dual_op v$(\dst_base+_p*2+1), v91, v$(57+_p*2)
    .endr
.endm

; Dynamic permlane accumulation reading running masks from s[64:71] (swapped between .rfor halves).
.macro MC16_ACCUM_PERMLANE_DYN nv_regs, ds_lo, ds_hi, s_off, src_base, has_m
    .if \has_m
    v_mov_b32          v90, v79
    .endif
    .for _p, 0, (\nv_regs / 2)
        .set _ds_reg, (_p < 2 ? \ds_lo : \ds_hi)
        .set _sm0, ((_p & 1) == 0 ? 64 + \s_off : 68 + \s_off)
        .set _sm1, ((_p & 1) == 0 ? 66 + \s_off : 70 + \s_off)
    v_permlane16_b32   v88, v$(_ds_reg), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v89, v$(_ds_reg), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(8+_p*2), v88, v$(\src_base+_p*2) :: v_dual_fmac_f32 v$(9+_p*2), v89, v$(\src_base+_p*2+1)
        .if \has_m
    v_permlane16_b32   v88, v$(_ds_reg+1), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v89, v$(_ds_reg+1), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(16+_p*2), v88, v90 :: v_dual_fmac_f32 v$(17+_p*2), v89, v79
        .endif
    .endr
.endm

; Byte-parallel repack of Q4_K/Q5_K upper 4 subblock scales (v27 + top 2 bits of v25/v26 -> v25/v26).
.macro MC16_REPACK_K4_SCALES_HI m0f=s44
    v_and_b32          v88, \m0f, v27
    v_lshrrev_b32      v89, 2, v25
    v_and_b32          v89, 0x30303030, v89
    v_or_b32           v25, v88, v89
    v_lshrrev_b32      v88, 4, v27
    v_and_b32          v88, \m0f, v88
    v_lshrrev_b32      v89, 2, v26
    v_and_b32          v89, 0x30303030, v89
    v_or_b32           v26, v88, v89
.endm

.macro MC16_FINALIZE_SB nv_regs, d_vreg, has_dmin
    v_cvt_f32_f16      v88, \d_vreg
    .if \has_dmin
    v_lshrrev_b32      v90, 16, \d_vreg
    v_cvt_f32_f16      v90, v90
    v_xor_b32          v90, 0x80000000, v90
    v_mov_b32          v89, v88
    v_mov_b32          v91, v90
    .else
    v_mov_b32          v89, v88
    .endif
    .for _p, 0, (\nv_regs / 2)
    v_dual_fmac_f32    v$(_p*2), v88, v$(8+_p*2) :: v_dual_fmac_f32 v$(_p*2+1), v89, v$(9+_p*2)
        .if \has_dmin
    v_dual_fmac_f32    v$(_p*2), v90, v$(16+_p*2) :: v_dual_fmac_f32 v$(_p*2+1), v91, v$(17+_p*2)
        .endif
    .endr
.endm

.macro MC16_EPILOGUE lds_base
k_loop_done:
    v_lshl_or_b32      v88, v73, 4, v72             ; lane (0..31)
    v_lshlrev_b32      v88, 5, v88                  ; lane * 32
    s_lshl_b32         s4,  s33, 10                 ; pair_id * 1024
    .if \lds_base != 0
    ARCH_S_ADD_U32          s4,  s4,  $(\lds_base)
    .endif
    v_add_nc_u32       v88, s4,  v88                ; lds_off
    s_cmp_eq_u32       s34, 0
    s_cbranch_scc1     red_wave0_wait
    ds_store_b128      v88, v[0:3], offset:0
    ds_store_b128      v88, v[4:7], offset:16
    ARCH_WAIT_DS       0
red_wave0_wait:
    ARCH_BARRIER
    s_cmp_eq_u32       s34, 0
    s_cbranch_scc0     done
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    ds_load_b128       v[24:27], v88, offset:0
    ds_load_b128       v[28:31], v88, offset:16
    ARCH_WAIT_DS       0
    .for _r, 0, 4
    v_dual_add_f32     v$(_r*2), v$(_r*2), v$(24+_r*2) :: v_dual_add_f32 v$(_r*2+1), v$(_r*2+1), v$(25+_r*2)
    .endr
    ; Store C: RDNA 3.5 col = 2*j + half; RDNA 4 col = 8*half + j
    v_add_nc_u32       v89, s36, v72                ; row
    v_cmp_gt_u32       vcc_lo, s30, v89             ; row < M
    s_mov_b32          s38, vcc_lo                  ; row_valid
    v_lshlrev_b32      v88, 2, v72                  ; lane_m * 4
.if ARCH_IS_RDNA35
    v_mul_lo_u32       v90, v73, s27                ; half * nb1
    v_add_nc_u32       v88, v88, v90                ; dst_off for j=0
    s_lshl_b32         s6,  s27, 1                  ; 2 * nb1
.else
    v_lshlrev_b32      v90, 3, v73                  ; half * 8
    v_mul_lo_u32       v90, v90, s27                ; (half * 8) * nb1
    v_add_nc_u32       v88, v88, v90                ; dst_off for j=0
    s_mov_b32          s6,  s27                     ; nb1
.endif
    .for _j, 0, 8
.if ARCH_IS_RDNA35
    v_add_nc_u32       v89, $(_j*2), v73
.else
    v_lshl_or_b32      v89, v73, 3, $(_j)
.endif
    v_cmp_gt_u32       vcc_lo, s37, v89
    s_and_b32          s4,  vcc_lo, s38
    s_and_saveexec_b32 s5,  s4
    global_store_b32   v88, v$(_j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
        .if _j < 7
    s_cmp_ge_u32       $(_j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s6
    ARCH_S_ADDC_U32    s23, s23, 0
        .endif
    .endr
store_done:
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm

; ============================================================================
; MC32 (32-Row x 32-Col) shared prologue, loop helpers, and epilogue
; ============================================================================

.macro MC32_PROLOGUE v_lm, v_hf, v_a, v_xl, v_xh, v_ds0, v_t0, v_t1, v_t2, has_lut
    s_mov_b32          s36, $(ARCH_WGID_X)          ; wgid_x
    ARCH_WGID_YZ       s11, s12                     ; wgid_y, wgid_z (head)
    s_load_b512        s[16:31], s[0:1], 0x0
    ARCH_WAIT_KM       0

    v_and_b32          v$(\v_t0), 31, v0
    v_and_b32          v$(\v_lm), 15, v$(\v_t0)     ; lane_m (0..15)
    v_lshrrev_b32      v$(\v_hf), 4, v$(\v_t0)      ; half (0..1)
    v_lshrrev_b32      v$(\v_t1), 5, v0
    v_readfirstlane_b32 s32, v$(\v_t1)              ; wid (0..3)
    s_lshr_b32         s33, s32, 1                  ; pair_id (0..1)
    s_and_b32          s34, s32, 1                  ; k_wid (0..1)

    ; WG-level bounds (all 4 waves agree -> safe early exit before ARCH_BARRIER)
    s_lshl_b32         s36, s36, 5                  ; wg_row0 = wgid_x * 32
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_lshl_b32         s11, s11, 5                  ; col0 = wgid_y * 32
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done

    .if \has_lut
    MC_IQ4XS_BUILD_LUT 20
    .endif

    s_lshl_b32         s4, s33, 4
    ARCH_S_ADD_U32          s36, s36, s4                 ; row0 = wg_row0 + pair_id * 16
    ARCH_S_SUB_U32          s37, s31, s11
    s_min_u32          s37, s37, 32                 ; n_cols (1..32)
    s_min_u32          s35, s37, 16                 ; n_lo (1..16)
    ARCH_S_SUB_I32          s39, s37, 16
    s_max_i32          s39, s39, 0                  ; n_hi (0..16)

    ; Zero accumulators C_lo = v[0:7], C_hi = v[8:15]
    .for _z, 0, 8
    v_dual_mov_b32     v$(_z*2), 0 :: v_dual_mov_b32 v$(_z*2+1), 0
    .endr

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     k_loop_done

    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s13, s12, s29
head_a_done:
    ; ptr_a += row0 * nb01 + head_a * nb02
    s_mul_i32          s4,  s36, s25
    s_mul_hi_u32       s5,  s36, s25
    ARCH_S_ADD_U32          s16, s16, s4
    ARCH_S_ADDC_U32         s17, s17, s5
    s_mul_i32          s4,  s13, s26
    s_mul_hi_u32       s5,  s13, s26
    ARCH_S_ADD_U32          s16, s16, s4
    ARCH_S_ADDC_U32         s17, s17, s5
    ; ptr_c += col0 * nb1 + head * nb2 + row0 * 4
    s_mul_i32          s4,  s11, s27
    s_mul_hi_u32       s5,  s11, s27
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, s5
    s_mul_i32          s4,  s12, s28
    s_mul_hi_u32       s5,  s12, s28
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, s5
    s_lshl_b32         s4,  s36, 2
    ARCH_S_ADD_U32          s22, s22, s4
    ARCH_S_ADDC_U32         s23, s23, 0
    ; col_idx0 = head * N + col0; advance ptr_qs and ptr_ds
    s_mul_i32          s8,  s12, s31
    ARCH_S_ADD_U32          s8,  s8,  s11
    s_lshr_b32         s10, s24, 2                  ; ds_col_bytes = K / 4
    s_mul_i32          s4,  s8,  s24
    s_mul_hi_u32       s5,  s8,  s24
    ARCH_S_ADD_U32          s18, s18, s4
    ARCH_S_ADDC_U32         s19, s19, s5
    s_mul_i32          s4,  s8,  s10
    s_mul_hi_u32       s5,  s8,  s10
    ARCH_S_ADD_U32          s20, s20, s4
    ARCH_S_ADDC_U32         s21, s21, s5

    v_lshlrev_b32      v$(\v_a), 4, v$(\v_lm)       ; lane_m * 16
    ; X_lo.qs offset & mask (s38 = lo mask, s42 = hi mask)
    v_cmp_gt_u32       vcc_lo, s35, v$(\v_lm)
    s_mov_b32          s38, vcc_lo                  ; s_lo_valid
    v_mov_b32          v$(\v_t0), 0
    v_cndmask_b32      v$(\v_t0), v$(\v_t0), v$(\v_lm), vcc_lo
    v_mul_lo_u32       v$(\v_xl), v$(\v_t0), s24
    v_cmp_gt_u32       vcc_lo, s39, v$(\v_lm)
    s_mov_b32          s42, vcc_lo                  ; s_hi_valid
    v_add_nc_u32       v$(\v_t1), 16, v$(\v_lm)
    ARCH_S_SUB_U32     s4, s37, 1                   ; n_cols - 1
    v_min_u32          v$(\v_t0), s4, v$(\v_t1)
    v_mul_lo_u32       v$(\v_xh), v$(\v_t0), s24
.if !ARCH_IS_RDNA35
    v_lshlrev_b32      v$(\v_t0), 3, v$(\v_hf)    ; half * 8
    v_add_nc_u32       v$(v_a_q), v$(\v_a), v$(\v_t0)
    v_add_nc_u32       v$(\v_xl), v$(\v_xl), v$(\v_t0)
    v_add_nc_u32       v$(\v_xh), v$(\v_xh), v$(\v_t0)
.endif

    v_lshrrev_b32      v$(\v_t0), 2, v$(\v_lm)      ; j_local (0..3)
.if ARCH_IS_RDNA35
    v_lshl_or_b32      v$(\v_t0), v$(\v_t0), 1, v$(\v_hf)
.else
    v_lshl_or_b32      v$(\v_t0), v$(\v_hf), 3, v$(\v_t0)
.endif
    v_and_b32          v$(\v_t2), 3, v$(\v_lm)
    v_lshlrev_b32      v$(\v_t2), 4, v$(\v_t2)      ; pair * 16
    .for _ds, 0, 4
        .if _ds > 0
.if ARCH_IS_RDNA35
    v_add_nc_u32       v$(\v_t0), 8, v$(\v_t0)
.else
            .if _ds == 2
    v_add_nc_u32       v$(\v_t0), 12, v$(\v_t0)
            .else
    v_add_nc_u32       v$(\v_t0), 4, v$(\v_t0)
            .endif
.endif
        .endif
    v_min_u32          v$(\v_t1), s4, v$(\v_t0)
    v_mul_lo_u32       v$(\v_ds0+_ds), v$(\v_t1), s10
    v_add_nc_u32       v$(\v_ds0+_ds), v$(\v_ds0+_ds), v$(\v_t2)
    .endr
    .for _m, 0, 16
    s_mov_b32          s$(48+_m), $(_m * 0x11111111)
    .endr
.endm

.macro MC32_K_INIT sb_bytes
    s_lshr_b32         s40, s24, 8                  ; n_sb = K / 256
    s_mov_b32          s41, s34                     ; sb_idx = k_wid
    s_cmp_lt_u32       s41, s40
    s_cbranch_scc0     k_loop_done
    s_cmp_eq_u32       s34, 0
    s_cbranch_scc1     ptr_init_done
    ARCH_S_ADD_U32          s16, s16, $(\sb_bytes)
    ARCH_S_ADDC_U32         s17, s17, 0
    ARCH_S_ADD_U32          s18, s18, 256
    ARCH_S_ADDC_U32         s19, s19, 0
    ARCH_S_ADD_U32          s20, s20, 64
    ARCH_S_ADDC_U32         s21, s21, 0
ptr_init_done:
.endm

.macro MC32_LOAD_X v_xl, v_xh, xoff
.if ARCH_IS_RDNA35
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v38, 0 :: v_dual_mov_b32 v39, 0
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    v_dual_mov_b32     v42, 0 :: v_dual_mov_b32 v43, 0
    s_and_saveexec_b32 s4, s38
    global_load_b128   v[36:39], v$(\v_xl), s[18:19], offset:$(\xoff)
    global_load_b128   v[40:43], v$(\v_xl), s[18:19], offset:$(\xoff+16)
    s_mov_b32          exec_lo, s4
    v_dual_mov_b32     v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32     v46, 0 :: v_dual_mov_b32 v47, 0
    v_dual_mov_b32     v48, 0 :: v_dual_mov_b32 v49, 0
    v_dual_mov_b32     v50, 0 :: v_dual_mov_b32 v51, 0
    s_and_saveexec_b32 s4, s42
    global_load_b128   v[44:47], v$(\v_xh), s[18:19], offset:$(\xoff)
    global_load_b128   v[48:51], v$(\v_xh), s[18:19], offset:$(\xoff+16)
    s_mov_b32          exec_lo, s4
.else
    v_dual_mov_b32     v36, 0 :: v_dual_mov_b32 v37, 0
    v_dual_mov_b32     v40, 0 :: v_dual_mov_b32 v41, 0
    s_and_saveexec_b32 s4, s38
    global_load_b64    v[36:37], v$(\v_xl), s[18:19], offset:$(\xoff)
    global_load_b64    v[40:41], v$(\v_xl), s[18:19], offset:$(\xoff+16)
    s_mov_b32          exec_lo, s4
    v_dual_mov_b32     v44, 0 :: v_dual_mov_b32 v45, 0
    v_dual_mov_b32     v48, 0 :: v_dual_mov_b32 v49, 0
    s_and_saveexec_b32 s4, s42
    global_load_b64    v[44:45], v$(\v_xh), s[18:19], offset:$(\xoff)
    global_load_b64    v[48:49], v$(\v_xh), s[18:19], offset:$(\xoff+16)
    s_mov_b32          exec_lo, s4
.endif
.endm

.macro MC32_PRECOMPUTE_DS_SUM t0=101, t1=102
    .for _d, 0, 8
    v_bfe_i32          v$(\t0), v$(73+_d*2), 0, 16
    v_ashrrev_i32      v$(\t1), 16, v$(73+_d*2)
    v_add_nc_u32       v$(\t0), v$(\t0), v$(\t1)
    v_cvt_f32_i32      v$(\t0), v$(\t0)
    v_mul_f32          v$(73+_d*2), v$(72+_d*2), v$(\t0)
    .endr
.endm

; Extract K4/K5 6-bit subblock scale & min into sc_reg and m_reg (pre-multiplied by da_reg / dmin_reg).
.macro MC32_EXTRACT_K4_SC_MIN sb, da_reg, dmin_reg, sc_reg, m_reg, tmp
    .if \sb < 4
    v_bfe_u32          v$(\sc_reg), v17, $(\sb*8), 6
    v_bfe_u32          v$(\m_reg),  v18, $(\sb*8), 6
    .else
        .set _j4, (\sb - 4)
    v_bfe_u32          v$(\sc_reg), v19, $(_j4*8), 4
    v_bfe_u32          v$(\tmp),    v17, $(6+_j4*8), 2
    v_lshl_or_b32      v$(\sc_reg), v$(\tmp), 4, v$(\sc_reg)
    v_bfe_u32          v$(\m_reg),  v19, $(4+_j4*8), 4
    v_bfe_u32          v$(\tmp),    v18, $(6+_j4*8), 2
    v_lshl_or_b32      v$(\m_reg),  v$(\tmp), 4, v$(\m_reg)
    .endif
    v_cvt_f32_u32      v$(\sc_reg), v$(\sc_reg)
    v_cvt_f32_u32      v$(\m_reg),  v$(\m_reg)
    v_mul_f32          v$(\sc_reg), v$(\da_reg), v$(\sc_reg)
    v_mul_f32          v$(\m_reg),  v$(\dmin_reg), v$(\m_reg)
.endm

; Scale & accumulate 16-col half (C_lo or C_hi) for Q4_K/Q5_K/IQ4_XS MC32.
.macro MC32_SCALE_ACCUM_HALF c_base, w_base, ds0, ds1, s_idx, sc_reg, sc_dup, t0, t1, has_m, m_reg=100
    v_mov_b32          v$(\sc_dup), v$(\sc_reg)
    .for _r, 0, 8
    v_cvt_f32_i32      v$(\w_base+_r), v$(\w_base+_r)
    .endr
    .for _p, 0, 4
    v_dual_mul_f32     v$(\w_base+_p*2), v$(\sc_reg), v$(\w_base+_p*2) :: v_dual_mul_f32 v$(\w_base+_p*2+1), v$(\sc_dup), v$(\w_base+_p*2+1)
    .endr
    .if \has_m
    v_mov_b32          v$(\sc_dup), v$(\m_reg)
    .endif
    .for _p, 0, 4
        .set _ds_r, (_p < 2 ? \ds0 : \ds1)
        .set _sm0, ((_p & 1) == 0 ? 48 + \s_idx : 56 + \s_idx)
        .set _sm1, ((_p & 1) == 0 ? 52 + \s_idx : 60 + \s_idx)
    v_permlane16_b32   v$(\t0), v$(_ds_r), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v$(\t1), v$(_ds_r), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(\c_base+_p*2), v$(\t0), v$(\w_base+_p*2) :: v_dual_fmac_f32 v$(\c_base+_p*2+1), v$(\t1), v$(\w_base+_p*2+1)
        .if \has_m
    v_permlane16_b32   v$(\t0), v$(_ds_r+1), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v$(\t1), v$(_ds_r+1), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(\c_base+_p*2), v$(\t0), v$(\sc_dup) :: v_dual_fmac_f32 v$(\c_base+_p*2+1), v$(\t1), v$(\m_reg)
        .endif
    .endr
.endm

.macro MC32_K_STEP sb_step
    ARCH_S_ADD_U32          s41, s41, 2
    ARCH_S_ADD_U32          s16, s16, $(\sb_step)
    ARCH_S_ADDC_U32         s17, s17, 0
    ARCH_S_ADD_U32          s18, s18, 512                ; 2 * 256 B
    ARCH_S_ADDC_U32         s19, s19, 0
    ARCH_S_ADD_U32          s20, s20, 128                ; 2 * 64 B
    ARCH_S_ADDC_U32         s21, s21, 0
    s_cmp_lt_u32       s41, s40
    s_cbranch_scc1     k_loop
.endm

.macro MC32_EPILOGUE v_lm, v_hf, v_t0, v_t1, lds_base
k_loop_done:
    v_lshl_or_b32      v$(\v_t0), v$(\v_hf), 4, v$(\v_lm)
    s_lshl_b32         s4, s33, 11                  ; pair_id * 2048
    .if \lds_base != 0
    ARCH_S_ADD_U32          s4, s4, $(\lds_base)
    .endif
    v_lshlrev_b32      v$(\v_t1), 6, v$(\v_t0)      ; lane * 64
    v_add_nc_u32       v$(\v_t1), s4, v$(\v_t1)
    s_cmp_eq_u32       s34, 1
    s_cbranch_scc0     wait_reduce
    ds_store_b128      v$(\v_t1), v[0:3],   offset:0
    ds_store_b128      v$(\v_t1), v[4:7],   offset:16
    ds_store_b128      v$(\v_t1), v[8:11],  offset:32
    ds_store_b128      v$(\v_t1), v[12:15], offset:48
wait_reduce:
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    s_cmp_eq_u32       s34, 0
    s_cbranch_scc0     done
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    ds_load_b128       v[16:19], v$(\v_t1), offset:0
    ds_load_b128       v[20:23], v$(\v_t1), offset:16
    ds_load_b128       v[24:27], v$(\v_t1), offset:32
    ds_load_b128       v[28:31], v$(\v_t1), offset:48
    ARCH_WAIT_DS       0
    .for _r, 0, 8
    v_dual_add_f32     v$(_r*2), v$(_r*2), v$(16+_r*2) :: v_dual_add_f32 v$(_r*2+1), v$(_r*2+1), v$(17+_r*2)
    .endr

    ; Store up to 32 cols x 16 rows
    v_add_nc_u32       v$(\v_t0), s36, v$(\v_lm)
    v_cmp_gt_u32       vcc_lo, s30, v$(\v_t0)
    s_mov_b32          s38, vcc_lo                  ; row_valid
    v_lshlrev_b32      v$(\v_t0), 2, v$(\v_lm)      ; lane_m * 4
.if ARCH_IS_RDNA35
    v_mul_lo_u32       v$(\v_t1), v$(\v_hf), s27    ; half * nb1
    v_add_nc_u32       v$(\v_t0), v$(\v_t0), v$(\v_t1)
    s_lshl_b32         s6, s27, 1                   ; 2 * nb1
    ARCH_S_ADD_U32     s39, s37, 1
    s_lshr_b32         s39, s39, 1                  ; nv = (n_cols + 1) >> 1 (1..16)
    .for _j, 0, 16
    v_add_nc_u32       v$(\v_t1), $(_j*2), v$(\v_hf)
    v_cmp_gt_u32       vcc_lo, s37, v$(\v_t1)
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   v$(\v_t0), v$(_j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
        .if _j < 15
    s_cmp_ge_u32       $(_j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s6
    ARCH_S_ADDC_U32    s23, s23, 0
        .endif
    .endr
.else
    v_lshlrev_b32      v$(\v_t1), 3, v$(\v_hf)      ; half * 8
    v_mul_lo_u32       v$(\v_t1), v$(\v_t1), s27    ; (half * 8) * nb1
    v_add_nc_u32       v$(\v_t0), v$(\v_t0), v$(\v_t1)
    s_min_u32          s39, s37, 8
    .for _j, 0, 8
    v_lshl_or_b32      v$(\v_t1), v$(\v_hf), 3, $(_j)
    v_cmp_gt_u32       vcc_lo, s37, v$(\v_t1)
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   v$(\v_t0), v$(_j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
        .if _j < 7
    s_cmp_ge_u32       $(_j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s27
    ARCH_S_ADDC_U32    s23, s23, 0
        .endif
    .endr
    s_cmp_le_u32       s37, 16
    s_cbranch_scc1     store_done
    s_lshl_b32         s6, s27, 3
    ARCH_S_ADD_U32     s6, s6, s27                  ; 9 * nb1 (jump col 7 -> col 16)
    ARCH_S_ADD_U32     s22, s22, s6
    ARCH_S_ADDC_U32    s23, s23, 0
    ARCH_S_SUB_U32     s39, s37, 16
    s_min_u32          s39, s39, 8
    .for _j, 0, 8
    v_lshl_or_b32      v$(\v_t1), v$(\v_hf), 3, $(_j)
    v_add_nc_u32       v$(\v_t1), 16, v$(\v_t1)
    v_cmp_gt_u32       vcc_lo, s37, v$(\v_t1)
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   v$(\v_t0), v$(8+_j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
        .if _j < 7
    s_cmp_ge_u32       $(_j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s27
    ARCH_S_ADDC_U32    s23, s23, 0
        .endif
    .endr
.endif
store_done:
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm
