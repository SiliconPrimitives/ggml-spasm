; Shared RDNA 3.5 (gfx1150) Wave64 4-Row/Wave LDS-LUT Overlapped MUL_MAT / MUL_MAT_ID IQ{2,3} x Q8_1 -> F32
; Required defines before .include:
;   IS_MMI  : 0 = MUL_MAT, 1 = MUL_MAT_ID
;   IQ_TYPE : 0 = IQ2_S, 1 = IQ2_XS, 2 = IQ2_XXS, 3 = IQ3_S, 4 = IQ3_XXS
.arch gfx1150
.wave64
.wg_dims 3
.if IQ_TYPE == 0
.lds 8192
.set _IQ_SB_STEP, 328
.set _IQ_WAIT_N, 5
.elif IQ_TYPE == 1
.lds 4096
.set _IQ_SB_STEP, 296
.set _IQ_WAIT_N, 3
.elif IQ_TYPE == 2
.lds 2048
.set _IQ_SB_STEP, 264
.set _IQ_WAIT_N, 3
.elif IQ_TYPE == 3
.lds 2048
.set _IQ_SB_STEP, 440
.set _IQ_WAIT_N, 5
.elif IQ_TYPE == 4
.lds 1024
.set _IQ_SB_STEP, 392
.set _IQ_WAIT_N, 3
.endif

.macro IQ_LUT_PAIR ld_off0, ld_off1, ds_off0, ds_off1
    s_clause           0x1
    global_load_b128   v[10:13], v37, s[54:55] offset:\ld_off0
    global_load_b128   v[18:21], v37, s[54:55] offset:\ld_off1
    s_waitcnt          vmcnt(1)
    ds_store_b128      v37, v[10:13] offset:\ds_off0
    s_waitcnt          vmcnt(0)
    ds_store_b128      v37, v[18:21] offset:\ds_off1
.endm

.macro IQ_LOAD_ROW r0, r1, r2, r3, r4, p_lo, p_hi
.if IQ_TYPE == 0
    s_clause           0x4
    global_load_u16    \r0, v1, s[\p_lo:\p_hi] offset:0
    global_load_u16    \r1, v2, s[\p_lo:\p_hi] offset:0
    global_load_u16    \r2, v2, s[\p_lo:\p_hi] offset:32
    global_load_u8     \r3, v5, s[\p_lo:\p_hi] offset:0
    global_load_u8     \r4, v5, s[\p_lo:\p_hi] offset:8
.elif IQ_TYPE == 1
    s_clause           0x2
    global_load_u16    \r0, v1, s[\p_lo:\p_hi] offset:0
    global_load_b32    \r1, v2, s[\p_lo:\p_hi] offset:0
    global_load_u8     \r2, v5, s[\p_lo:\p_hi] offset:0
.elif IQ_TYPE == 2
    s_clause           0x2
    global_load_u16    \r0, v1, s[\p_lo:\p_hi] offset:0
    global_load_u16    \r1, v2, s[\p_lo:\p_hi] offset:0
    global_load_b32    \r2, v5, s[\p_lo:\p_hi] offset:0
.elif IQ_TYPE == 3
    s_clause           0x4
    global_load_u16    \r0, v1, s[\p_lo:\p_hi] offset:0
    global_load_b32    \r1, v2, s[\p_lo:\p_hi] offset:0
    global_load_u8     \r2, v5, s[\p_lo:\p_hi] offset:0
    global_load_u16    \r3, v6, s[\p_lo:\p_hi] offset:0
    global_load_u8     \r4, v7, s[\p_lo:\p_hi] offset:0
.elif IQ_TYPE == 4
    s_clause           0x2
    global_load_u16    \r0, v1, s[\p_lo:\p_hi] offset:0
    global_load_b32    \r1, v2, s[\p_lo:\p_hi] offset:0
    global_load_b32    \r2, v5, s[\p_lo:\p_hi] offset:0
.endif
.endm

.macro IQ_NEG_PARITY7 bit_off, dst0, dst1
    v_bfe_u32          v37, v15, \bit_off, 7
    v_bcnt_u32_b32     v38, v37, 0
    v_and_b32          v38, 1, v38
    v_lshl_or_b32      v37, v38, 7, v37
    v_and_b32          v39, 15, v37
    v_lshrrev_b32      v40, 4, v37
    v_mul_lo_u32       v38, v39, s44
    v_and_b32          v38, s45, v38
    v_mul_lo_u32       v41, s46, v38
    v_xor_b32          \dst0, \dst0, v41
    v_add_nc_u32       \dst0, \dst0, v38
    v_mul_lo_u32       v38, v40, s44
    v_and_b32          v38, s45, v38
    v_mul_lo_u32       v41, s46, v38
    v_xor_b32          \dst1, \dst1, v41
    v_add_nc_u32       \dst1, \dst1, v38
.endm

.macro IQ_DEQUANT_ROW wait_n, r0, r1, r2, r3, r4, acc, has_pf, pf_lo, pf_hi
    s_waitcnt          vmcnt(\wait_n)
.if IQ_TYPE == 0
    v_lshrrev_b32      v38, v17, \r3
    v_bfe_u32          v37, \r1, 0, 8
    v_bfe_u32          v39, v38, 0, 2
    v_lshl_or_b32      v37, v39, 8, v37
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[24:25], v37
    v_bfe_u32          v37, \r1, 8, 8
    v_bfe_u32          v39, v38, 2, 2
    v_lshl_or_b32      v37, v39, 8, v37
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[26:27], v37
    v_mov_b32          v15, \r2
    v_bfe_u32          v37, \r4, v17, 4
    v_lshl_or_b32      v37, v37, 1, 1
    v_cvt_f32_u32      v37, v37
    v_cvt_f32_f16      v23, \r0
    v_mul_f32          v23, s47, v23
    v_mul_f32          v23, v23, v37
    v_mul_f32          v23, v23, v14
.elif IQ_TYPE == 1
    v_bfe_u32          v37, \r1, 0, 9
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[24:25], v37
    v_bfe_u32          v37, \r1, 16, 9
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[26:27], v37
    v_mov_b32          v15, \r1
    v_bfe_u32          v37, \r2, v17, 4
    v_lshl_or_b32      v37, v37, 1, 1
    v_cvt_f32_u32      v37, v37
    v_cvt_f32_f16      v23, \r0
    v_mul_f32          v23, s47, v23
    v_mul_f32          v23, v23, v37
    v_mul_f32          v23, v23, v14
.elif IQ_TYPE == 2
    v_bfe_u32          v37, \r1, 0, 8
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[24:25], v37
    v_bfe_u32          v37, \r1, 8, 8
    v_lshlrev_b32      v37, 3, v37
    ds_load_b64        v[26:27], v37
    v_lshrrev_b32      v37, 28, \r2
    v_lshl_or_b32      v37, v37, 1, 1
    v_cvt_f32_u32      v37, v37
    v_cvt_f32_f16      v23, \r0
    v_mul_f32          v23, s47, v23
    v_mul_f32          v23, v23, v37
    v_mul_f32          v23, v23, v14
    v_lshrrev_b32      v15, v17, \r2
.elif IQ_TYPE == 3
    v_lshrrev_b32      v38, v17, \r2
    .for _i, 0, 4
    v_bfe_u32          v37, \r1, $(_i * 8), 8
    v_bfe_u32          v39, v38, $(_i), 1
    v_lshl_or_b32      v37, v39, 8, v37
    v_lshlrev_b32      v37, 2, v37
    ds_load_b32        v$(24 + _i), v37
    .endfor
    v_mov_b32          v15, \r3
    v_bfe_u32          v37, \r4, v9, 4
    v_lshl_or_b32      v37, v37, 1, 1
    v_cvt_f32_u32      v37, v37
    v_cvt_f32_f16      v23, \r0
    v_mul_f32          v23, v23, v37
    v_mul_f32          v23, v23, v14
.elif IQ_TYPE == 4
    .for _i, 0, 4
    v_bfe_u32          v37, \r1, $(_i * 8), 8
    v_lshlrev_b32      v37, 2, v37
    ds_load_b32        v$(24 + _i), v37
    .endfor
    v_lshrrev_b32      v37, 28, \r2
    v_lshl_or_b32      v37, v37, 1, 1
    v_cvt_f32_u32      v37, v37
    v_cvt_f32_f16      v23, \r0
    v_mul_f32          v23, s47, v23
    v_mul_f32          v23, v23, v37
    v_mul_f32          v23, v23, v14
    v_lshrrev_b32      v15, v17, \r2
.endif
.if \has_pf == 1
    IQ_LOAD_ROW        \r0, \r1, \r2, \r3, \r4, \pf_lo, \pf_hi
.endif
    s_waitcnt          lgkmcnt(0)
.if IQ_TYPE == 0 || IQ_TYPE == 3
    .for _i, 0, 4
    v_bfe_u32          v37, v15, $(_i * 4), 4
    v_mul_lo_u32       v38, v37, s44
    v_and_b32          v38, s45, v38
    v_mul_lo_u32       v39, s46, v38
    v_xor_b32          v$(24 + _i), v$(24 + _i), v39
    v_add_nc_u32       v$(24 + _i), v$(24 + _i), v38
    .endfor
.elif IQ_TYPE == 1
    IQ_NEG_PARITY7     9,  v24, v25
    IQ_NEG_PARITY7     25, v26, v27
.else
    IQ_NEG_PARITY7     0,  v24, v25
    IQ_NEG_PARITY7     7,  v26, v27
.endif
    v_dot4_i32_i8      v42, v24, v10, 0
    v_dot4_i32_i8      v42, v25, v11, v42
    v_dot4_i32_i8      v42, v26, v12, v42
    v_dot4_i32_i8      v42, v27, v13, v42
    v_cvt_f32_i32      v42, v42
    v_fma_f32          \acc, v42, v23, \acc
.endm

.macro IQ_STEP_4ROWS
    IQ_LOAD_ROW        v18, v19, v20, v21, v22, 16, 17
    s_clause           0x1
    global_load_b128   v[10:13], v3, s[18:19] offset:0
    global_load_b32    v14,      v4, s[20:21] offset:0
    IQ_LOAD_ROW        v32, v33, v34, v35, v36, 6, 7
    IQ_DEQUANT_ROW     $(_IQ_WAIT_N), v18, v19, v20, v21, v22, v28, 1, 56, 57
    IQ_DEQUANT_ROW     $(_IQ_WAIT_N), v32, v33, v34, v35, v36, v29, 1, 58, 59
    IQ_DEQUANT_ROW     $(_IQ_WAIT_N), v18, v19, v20, v21, v22, v30, 0, 0,  0
    IQ_DEQUANT_ROW     0,             v32, v33, v34, v35, v36, v31, 0, 0,  0
.endm

    s_mov_b32          s38, s4             ; z = wgid_z
    s_mov_b32          s37, s3             ; y = wgid_y
    s_lshl_b32         s36, s2, 2          ; row0 = wgid_x * 4

    s_load_b512        s[16:31], s[0:1], 0x00
.if IS_MMI == 1
    s_load_b128        s[40:43], s[0:1], 0x40
    s_load_b64         s[54:55], s[0:1], 0x60 ; ptr_lut
.else
    s_load_b64         s[54:55], s[0:1], 0x40 ; ptr_lut
.endif
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_sub_u32          s48, s30, s36       ; rem_rows = M - row0
.if IS_MMI == 1
    s_mul_i32          s14, s37, s29
    s_mul_hi_u32       s15, s37, s29
    s_add_u32          s40, s40, s14
    s_addc_u32         s41, s41, s15
    s_mul_i32          s14, s38, s42
    s_mul_hi_u32       s15, s38, s42
    s_add_u32          s40, s40, s14
    s_addc_u32         s41, s41, s15
    s_load_b32         s39, s[40:41], 0x0
.else
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done
    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s39, s38, s29
head_a_done:
.endif
    ; ptr_c += y * nb1 + z * nb2 + row0 * 4
    s_mul_i32          s14, s37, s27
    s_mul_hi_u32       s15, s37, s27
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_mul_i32          s14, s38, s28
    s_mul_hi_u32       s15, s38, s28
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_lshl_b32         s14, s36, 2
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, 0

.if IS_MMI == 1
    s_waitcnt          lgkmcnt(0)
    s_cmp_lt_i32       s39, 0
    s_cbranch_scc1     zero_out
.endif

    ; Populate LUT in LDS (single Wave64, no barrier needed)
    v_lshlrev_b32      v37, 4, v0          ; lane * 16
.if IQ_TYPE == 4
    global_load_b128   v[10:13], v37, s[54:55] offset:0
    s_waitcnt          vmcnt(0)
    ds_store_b128      v37, v[10:13] offset:0
.else
    IQ_LUT_PAIR        0, 1024, 0, 1024
  .if IQ_TYPE == 0 || IQ_TYPE == 1
    IQ_LUT_PAIR        2048, 3072, 2048, 3072
  .endif
  .if IQ_TYPE == 0
    s_add_u32          s54, s54, 4096
    s_addc_u32         s55, s55, 0
    IQ_LUT_PAIR        0, 1024, 4096, 5120
    IQ_LUT_PAIR        2048, 3072, 6144, 7168
  .endif
.endif

    ; Q8_1 column pointers (overlaps with final ds_store_b128!)
    s_mul_i32          s8, s38, s31
.if IS_MMI == 1
    s_cmp_eq_u32       s43, 0
    s_cselect_b32      s14, 0, s37
    s_add_u32          s8, s8, s14
.else
    s_add_u32          s8, s8, s37
.endif
    s_mul_i32          s14, s8, s24
    s_mul_hi_u32       s15, s8, s24
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_lshr_b32         s9, s24, 2
    s_mul_i32          s14, s8, s9
    s_mul_hi_u32       s15, s8, s9
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15

    ; ptr_a0..ptr_a3
    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_cmp_ge_u32       s48, 2
    s_cselect_b32      s14, s25, 0
    s_add_u32          s6,  s16, s14
    s_addc_u32         s7,  s17, 0
    s_cmp_ge_u32       s48, 3
    s_cselect_b32      s14, s25, 0
    s_add_u32          s56, s6,  s14
    s_addc_u32         s57, s7,  0
    s_cmp_ge_u32       s48, 4
    s_cselect_b32      s14, s25, 0
    s_add_u32          s58, s56, s14
    s_addc_u32         s59, s57, 0

    ; Lane mapping (v0 = 0..63): sb = lane>>4 (0..3), ib = (lane>>1)&7 (0..7), half = lane&1
    v_lshrrev_b32      v8,  4, v0
    v_lshrrev_b32      v37, 1, v0
    v_and_b32          v38, 7, v37
    v_and_b32          v39, 1, v0
    v_lshlrev_b32      v3,  4, v0          ; x_qs_off = lane * 16
    v_lshlrev_b32      v4,  3, v37         ; x_ds_off = (lane >> 1) * 8
.if IQ_TYPE == 0
    v_mul_lo_u32       v1,  82, v8
    v_lshlrev_b32      v2,  2, v38
    v_lshlrev_b32      v41, 1, v39
    v_add_nc_u32       v2,  2, v2
    v_add_nc_u32       v2,  v2, v41
    v_add_nc_u32       v2,  v1, v2
    v_add_nc_u32       v5,  66, v38
    v_add_nc_u32       v5,  v1, v5
    v_lshlrev_b32      v17, 2, v39
.elif IQ_TYPE == 1
    v_mul_lo_u32       v1,  74, v8
    v_lshlrev_b32      v2,  3, v38
    v_lshlrev_b32      v40, 2, v39
    v_add_nc_u32       v2,  2, v2
    v_add_nc_u32       v2,  v2, v40
    v_add_nc_u32       v2,  v1, v2
    v_add_nc_u32       v5,  66, v38
    v_add_nc_u32       v5,  v1, v5
    v_mov_b32          v17, v40
.elif IQ_TYPE == 2
    v_mul_lo_u32       v1,  66, v8
    v_lshlrev_b32      v2,  3, v38
    v_lshlrev_b32      v41, 1, v39
    v_add_nc_u32       v2,  2, v2
    v_add_nc_u32       v2,  v1, v2
    v_add_nc_u32       v5,  4, v2
    v_add_nc_u32       v2,  v2, v41
    v_mul_lo_u32       v17, 14, v39
.elif IQ_TYPE == 3
    v_mul_lo_u32       v1,  110, v8
    v_lshlrev_b32      v2,  3, v38
    v_lshlrev_b32      v40, 2, v39
    v_add_nc_u32       v2,  2, v2
    v_add_nc_u32       v2,  v2, v40
    v_add_nc_u32       v2,  v1, v2
    v_add_nc_u32       v5,  66, v38
    v_add_nc_u32       v5,  v1, v5
    v_lshlrev_b32      v6,  2, v38
    v_lshlrev_b32      v41, 1, v39
    v_add_nc_u32       v6,  74, v6
    v_add_nc_u32       v6,  v6, v41
    v_add_nc_u32       v6,  v1, v6
    v_lshrrev_b32      v7,  1, v38
    v_add_nc_u32       v7,  106, v7
    v_add_nc_u32       v7,  v1, v7
    v_and_b32          v9,  1, v38
    v_lshlrev_b32      v9,  2, v9
    v_mov_b32          v17, v40
.elif IQ_TYPE == 4
    v_mul_lo_u32       v1,  98, v8
    v_lshlrev_b32      v2,  3, v38
    v_lshlrev_b32      v40, 2, v39
    v_add_nc_u32       v2,  2, v2
    v_add_nc_u32       v2,  v2, v40
    v_add_nc_u32       v2,  v1, v2
    v_lshlrev_b32      v5,  2, v38
    v_add_nc_u32       v5,  66, v5
    v_add_nc_u32       v5,  v1, v5
    v_mul_lo_u32       v17, 14, v39
.endif
    s_mov_b32          s44, 0x00204081
    s_mov_b32          s45, 0x01010101
    s_mov_b32          s46, 0xff
.if IQ_TYPE == 0 || IQ_TYPE == 1 || IQ_TYPE == 2
    s_mov_b32          s47, 0x3e000000
.elif IQ_TYPE == 4
    s_mov_b32          s47, 0x3e800000
.endif
    s_lshr_b32         s50, s24, 8
    s_lshr_b32         s33, s50, 2
    s_and_b32          s51, s50, 3
    .for _r, 28, 32
    v_mov_b32          v$(_r), 0
    .endfor
    s_waitcnt          lgkmcnt(0)          ; ensure LDS LUT init complete
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    IQ_STEP_4ROWS
    s_add_u32          s16, s16, $(_IQ_SB_STEP)
    s_addc_u32         s17, s17, 0
    s_add_u32          s6,  s6,  $(_IQ_SB_STEP)
    s_addc_u32         s7,  s7,  0
    s_add_u32          s56, s56, $(_IQ_SB_STEP)
    s_addc_u32         s57, s57, 0
    s_add_u32          s58, s58, $(_IQ_SB_STEP)
    s_addc_u32         s59, s59, 0
    s_add_u32          s18, s18, 1024
    s_addc_u32         s19, s19, 0
    s_add_u32          s20, s20, 256
    s_addc_u32         s21, s21, 0
    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_eq_u32       s51, 0
    s_cbranch_scc1     reduce
    v_cmp_gt_u32       vcc, s51, v8
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz    tail_restore
    IQ_STEP_4ROWS
tail_restore:
    s_mov_b64          exec, s[52:53]

reduce:
    .for _r, 28, 32
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) quad_perm:[1,0,3,2]
    .endfor
    .for _r, 28, 32
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) quad_perm:[2,3,0,1]
    .endfor
    .for _r, 28, 32
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) row_shr:4
    .endfor
    .for _r, 28, 32
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) row_shr:8
    .endfor
    .for _i, 0, 4
    v_readlane_b32     s$(4 + _i * 4), v$(28 + _i), 15
    v_readlane_b32     s$(5 + _i * 4), v$(28 + _i), 31
    v_readlane_b32     s$(6 + _i * 4), v$(28 + _i), 47
    v_readlane_b32     s$(7 + _i * 4), v$(28 + _i), 63
    .endfor
    s_mov_b64          exec, 1
    .for _i, 0, 4
    v_mov_b32          v1, s$(4 + _i * 4)
    v_add_f32          v1, s$(5 + _i * 4), v1
    v_mov_b32          v2, s$(6 + _i * 4)
    v_add_f32          v2, s$(7 + _i * 4), v2
    v_add_f32          v$(28 + _i), v1, v2
    .endfor
store_out:
    v_mov_b32          v3, 0
    s_cmp_ge_u32       s48, 4
    s_cbranch_scc0     store_edge
    global_store_b128  v3, v[28:31], s[22:23] offset:0
    s_branch           done
store_edge:
    global_store_b32   v3, v28, s[22:23] offset:0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     done
    global_store_b32   v3, v29, s[22:23] offset:4
    s_cmp_ge_u32       s48, 3
    s_cbranch_scc0     done
    global_store_b32   v3, v30, s[22:23] offset:8
done:
    s_endpgm
.if IS_MMI == 1

zero_out:
    s_mov_b64          exec, 1
    .for _r, 28, 32
    v_mov_b32          v$(_r), 0
    .endfor
    s_branch           store_out
.endif
