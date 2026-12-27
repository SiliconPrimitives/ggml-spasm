; Shared RDNA 3.5 Wave64 helpers for MUL_MAT_ID (Q8_1 input) and fused gate+up+SwiGLU kernels

.macro MMI_LOAD_KA_AND_EXPERT_PTR shift_x, has_rem
    s_mov_b32          s38, s4             ; t = wgid_z
    s_mov_b32          s37, s3             ; e = wgid_y
.if \shift_x == 0
    s_mov_b32          s36, s2             ; row0 = wgid_x
.else
    s_lshl_b32         s36, s2, \shift_x   ; row0 = wgid_x << shift_x
.endif
.if IS_SWIGLU == 0
    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b128        s[40:43], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)
    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
  .if \has_rem == 1
    s_sub_u32          s48, s30, s36       ; rem_rows = M - row0
  .endif
    s_mul_i32          s14, s37, s29
    s_mul_hi_u32       s15, s37, s29
    s_add_u32          s40, s40, s14
    s_addc_u32         s41, s41, s15
    s_mul_i32          s14, s38, s42
    s_mul_hi_u32       s15, s38, s42
    s_add_u32          s40, s40, s14
    s_addc_u32         s41, s41, s15
    s_load_b32         s39, s[40:41], 0x0
    ; ptr_c += e * nb1 + t * nb2 + row0 * 4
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
.else
    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b512        s[64:79], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)
    s_cmp_ge_u32       s36, s65
    s_cbranch_scc1     done
  .if \has_rem == 1
    s_sub_u32          s48, s65, s36       ; rem_rows = M - row0
  .endif
    s_mul_i32          s14, s37, s72
    s_mul_hi_u32       s15, s37, s72
    s_add_u32          s30, s30, s14
    s_addc_u32         s31, s31, s15
    s_mul_i32          s14, s38, s73
    s_mul_hi_u32       s15, s38, s73
    s_add_u32          s30, s30, s14
    s_addc_u32         s31, s31, s15
    s_load_b32         s39, s[30:31], 0x0
    ; ptr_c (s[24:25]) += e * nb1 + t * nb2 + row0 * 4
    s_mul_i32          s14, s37, s70
    s_mul_hi_u32       s15, s37, s70
    s_add_u32          s24, s24, s14
    s_addc_u32         s25, s25, s15
    s_mul_i32          s14, s38, s71
    s_mul_hi_u32       s15, s38, s71
    s_add_u32          s24, s24, s14
    s_addc_u32         s25, s25, s15
    s_lshl_b32         s14, s36, 2
    s_add_u32          s24, s24, s14
    s_addc_u32         s25, s25, 0
.endif
.endm

.macro MMI_Q8_1_COLS
.if IS_SWIGLU == 0
    s_mul_i32          s8, s38, s31
    s_cmp_eq_u32       s43, 0
    s_cselect_b32      s14, 0, s37
    s_add_u32          s8, s8, s14
    s_mul_i32          s14, s8, s24
    s_mul_hi_u32       s15, s8, s24
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_lshr_b32         s9, s24, 2
    s_mul_i32          s14, s8, s9
    s_mul_hi_u32       s15, s8, s9
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15
.else
    s_mul_i32          s8, s38, s74
    s_cmp_eq_u32       s75, 0
    s_cselect_b32      s14, 0, s37
    s_add_u32          s8, s8, s14
    s_mul_i32          s14, s8, s64
    s_mul_hi_u32       s15, s8, s64
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15
    s_lshr_b32         s9, s64, 2
    s_mul_i32          s14, s8, s9
    s_mul_hi_u32       s15, s8, s9
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
.endif
.endm

.macro MMI_WAIT_AND_SETUP_A n_rows
    s_waitcnt          lgkmcnt(0)
    s_cmp_lt_i32       s39, 0
    s_cbranch_scc1     zero_out
.if IS_SWIGLU == 0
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
  .if \n_rows == 4
    s_cmp_ge_u32       s48, 3
    s_cselect_b32      s14, s25, 0
    s_add_u32          s44, s6,  s14
    s_addc_u32         s45, s7,  0
    s_cmp_ge_u32       s48, 4
    s_cselect_b32      s14, s25, 0
    s_add_u32          s46, s44, s14
    s_addc_u32         s47, s45, 0
  .endif
.else
    s_mul_i32          s14, s36, s66
    s_mul_hi_u32       s15, s36, s66
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s67
    s_mul_hi_u32       s15, s39, s67
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s36, s68
    s_mul_hi_u32       s15, s36, s68
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_mul_i32          s14, s39, s69
    s_mul_hi_u32       s15, s39, s69
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
  .if \n_rows == 4
    s_cmp_ge_u32       s48, 2
    s_cselect_b32      s14, s66, 0
    s_add_u32          s6,  s16, s14
    s_addc_u32         s7,  s17, 0
    s_cmp_ge_u32       s48, 2
    s_cselect_b32      s14, s68, 0
    s_add_u32          s44, s18, s14
    s_addc_u32         s45, s19, 0
  .endif
.endif
.endm

.macro MMI_ADVANCE_PTRS n_rows, a_step
.if IS_SWIGLU == 0
    s_add_u32          s16, s16, \a_step
    s_addc_u32         s17, s17, 0
    s_add_u32          s6,  s6,  \a_step
    s_addc_u32         s7,  s7,  0
  .if \n_rows == 4
    s_add_u32          s44, s44, \a_step
    s_addc_u32         s45, s45, 0
    s_add_u32          s46, s46, \a_step
    s_addc_u32         s47, s47, 0
  .endif
    s_add_u32          s18, s18, 2048
    s_addc_u32         s19, s19, 0
    s_add_u32          s20, s20, 512
    s_addc_u32         s21, s21, 0
.else
    s_add_u32          s16, s16, \a_step
    s_addc_u32         s17, s17, 0
  .if \n_rows == 4
    s_add_u32          s6,  s6,  \a_step
    s_addc_u32         s7,  s7,  0
  .endif
    s_add_u32          s18, s18, \a_step
    s_addc_u32         s19, s19, 0
  .if \n_rows == 4
    s_add_u32          s44, s44, \a_step
    s_addc_u32         s45, s45, 0
  .endif
    s_add_u32          s20, s20, 2048
    s_addc_u32         s21, s21, 0
    s_add_u32          s22, s22, 512
    s_addc_u32         s23, s23, 0
.endif
.endm

.macro MMI_REDUCE_4_DPP a0, a1, a2, a3
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a0, \a0, \a0 row_shr:4
    v_add_f32_dpp      \a1, \a1, \a1 row_shr:4
    v_add_f32_dpp      \a2, \a2, \a2 row_shr:4
    v_add_f32_dpp      \a3, \a3, \a3 row_shr:4
    v_add_f32_dpp      \a0, \a0, \a0 row_shr:8
    v_add_f32_dpp      \a1, \a1, \a1 row_shr:8
    v_add_f32_dpp      \a2, \a2, \a2 row_shr:8
    v_add_f32_dpp      \a3, \a3, \a3 row_shr:8
    v_readlane_b32     s4,  \a0, 15
    v_readlane_b32     s5,  \a0, 31
    v_readlane_b32     s8,  \a0, 47
    v_readlane_b32     s9,  \a0, 63
    v_readlane_b32     s10, \a1, 15
    v_readlane_b32     s11, \a1, 31
    v_readlane_b32     s12, \a1, 47
    v_readlane_b32     s13, \a1, 63
    v_readlane_b32     s14, \a2, 15
    v_readlane_b32     s15, \a2, 31
    v_readlane_b32     s16, \a2, 47
    v_readlane_b32     s17, \a2, 63
    v_readlane_b32     s18, \a3, 15
    v_readlane_b32     s19, \a3, 31
    v_readlane_b32     s20, \a3, 47
    v_readlane_b32     s21, \a3, 63
.endm

.macro MMI_LANE0_SUM_4 d0, d1, d2, d3, t0, t1, t2, t3
    s_mov_b64          exec, 1
    v_mov_b32          \d0, s4
    v_mov_b32          \t0, s8
    v_mov_b32          \d1, s10
    v_mov_b32          \t1, s12
    v_mov_b32          \d2, s14
    v_mov_b32          \t2, s16
    v_mov_b32          \d3, s18
    v_mov_b32          \t3, s20
    v_add_f32          \d0, s5,  \d0
    v_add_f32          \t0, s9,  \t0
    v_add_f32          \d1, s11, \d1
    v_add_f32          \t1, s13, \t1
    v_add_f32          \d2, s15, \d2
    v_add_f32          \t2, s17, \t2
    v_add_f32          \d3, s19, \d3
    v_add_f32          \t3, s21, \t3
    v_add_f32          \d0, \d0, \t0
    v_add_f32          \d1, \d1, \t1
    v_add_f32          \d2, \d2, \t2
    v_add_f32          \d3, \d3, \t3
.endm

.macro MMI_EPILOGUE_4_STD r0, r1, r2, r3, zreg
    v_mov_b32          \zreg, 0
    s_cmp_ge_u32       s48, 4
    s_cbranch_scc0     store_partial
    global_store_b128  \zreg, v[\r0:\r3], s[22:23] offset:0
    s_endpgm

store_partial:
    global_store_b32   \zreg, v\r0, s[22:23] offset:0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     done
    global_store_b32   \zreg, v\r1, s[22:23] offset:4
    s_cmp_ge_u32       s48, 3
    s_cbranch_scc0     done
    global_store_b32   \zreg, v\r2, s[22:23] offset:8
    s_endpgm

zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v\r0, 0
    v_mov_b32          v\r1, 0
    v_mov_b32          v\r2, 0
    v_mov_b32          v\r3, 0
    v_mov_b32          \zreg, 0
    s_cmp_ge_u32       s48, 4
    s_cbranch_scc0     store_partial
    global_store_b128  \zreg, v[\r0:\r3], s[22:23] offset:0

done:
    s_endpgm
.endm

.macro MMI_EPILOGUE_SWIGLU_2
    s_mov_b32          s4, 0xbfb8aa3b
    v_mul_f32          v4, s4, v0
    v_mul_f32          v5, s4, v1
    v_exp_f32          v4, v4
    v_exp_f32          v5, v5
    v_add_f32          v4, 1.0, v4
    v_add_f32          v5, 1.0, v5
    v_rcp_f32          v4, v4
    v_rcp_f32          v5, v5
    v_mul_f32          v0, v0, v4
    v_mul_f32          v1, v1, v5
    v_mul_f32          v0, v0, v2
    v_mul_f32          v1, v1, v3

    v_mov_b32          v4, 0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     store_one
    global_store_b64   v4, v[0:1], s[24:25] offset:0
    s_endpgm

store_one:
    global_store_b32   v4, v0, s[24:25] offset:0
    s_endpgm

zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v0, 0
    v_mov_b32          v1, 0
    v_mov_b32          v4, 0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     store_one
    global_store_b64   v4, v[0:1], s[24:25] offset:0

done:
    s_endpgm
.endm
