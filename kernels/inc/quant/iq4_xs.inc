; Quantization trait: IQ4_XS (256-elem superblock, 136 B raw, 8x32 subblocks + 512 B LDS LUT)
; Shared across RDNA 3.5 MC16 (plain & T16) and MC32 (T16) matmul algorithms.
.once

.set Q_SB_RAW_BYTES, 136
.set Q_HAS_MIN,      0
.set Q_HAS_LUT,      1
.set Q_LDS_BASE,     512
.set Q_LDS_BYTES,    2560
.set Q_ACCUM_SRC,    56
.set Q_HI_WAIT,      4
.set Q_D_REG,        24
.ifdef MC_OFF_MUL
.set Q_A_HALF_STEP,  (64 * MC_OFF_MUL)
.endif

; ---- Core shared primitives ----

.macro _IQ4XS_LUT_PAIR q0, q1, dst_lo, dst_hi, t0, t1, t2, t3, d0, d1, d2, d3, d4, d5, d6, d7
    v_lshlrev_b32      v$(\t0), 1, v$(\q0)
    v_and_b32          v$(\t0), s$(q_lut0), v$(\t0)
    v_lshrrev_b32      v$(\t1), 7, v$(\q0)
    v_and_b32          v$(\t1), s$(q_lut0), v$(\t1)
    v_lshrrev_b32      v$(\t2), 15, v$(\q0)
    v_and_b32          v$(\t2), s$(q_lut0), v$(\t2)
    v_lshrrev_b32      v$(\t3), 23, v$(\q0)
    v_and_b32          v$(\t3), s$(q_lut0), v$(\t3)
    ds_load_u16        v$(\d0), v$(\t0)
    ds_load_u16        v$(\d1), v$(\t1)
    ds_load_u16        v$(\d2), v$(\t2)
    ds_load_u16        v$(\d3), v$(\t3)
    v_lshlrev_b32      v$(\t0), 1, v$(\q1)
    v_and_b32          v$(\t0), s$(q_lut0), v$(\t0)
    v_lshrrev_b32      v$(\t1), 7, v$(\q1)
    v_and_b32          v$(\t1), s$(q_lut0), v$(\t1)
    v_lshrrev_b32      v$(\t2), 15, v$(\q1)
    v_and_b32          v$(\t2), s$(q_lut0), v$(\t2)
    v_lshrrev_b32      v$(\t3), 23, v$(\q1)
    v_and_b32          v$(\t3), s$(q_lut0), v$(\t3)
    ds_load_u16        v$(\d4), v$(\t0)
    ds_load_u16        v$(\d5), v$(\t1)
    ds_load_u16        v$(\d6), v$(\t2)
    ds_load_u16        v$(\d7), v$(\t3)
    s_waitcnt          lgkmcnt(0)
    v_perm_b32         v$(\t0), v$(\d1), v$(\d0), s$(q_lut1)
    v_perm_b32         v$(\t1), v$(\d3), v$(\d2), s$(q_lut1)
    v_perm_b32         v$(\dst_lo), v$(\t1), v$(\t0), s$(q_lut2)
    v_perm_b32         v$(\dst_hi), v$(\t1), v$(\t0), s$(q_lut3)
    v_perm_b32         v$(\t0), v$(\d5), v$(\d4), s$(q_lut1)
    v_perm_b32         v$(\t1), v$(\d7), v$(\d6), s$(q_lut1)
    v_perm_b32         v$(\dst_lo+1), v$(\t1), v$(\t0), s$(q_lut2)
    v_perm_b32         v$(\dst_hi+1), v$(\t1), v$(\t0), s$(q_lut3)
.endm

.macro _IQ4XS_INIT_CONSTS
    .salloc q_lut0, 1
    .salloc q_lut1, 1
    .salloc q_lut2, 1
    .salloc q_lut3, 1
    s_mov_b32          s$(q_lut0), 0x000001fe
    s_mov_b32          s$(q_lut1), 0x05010400
    s_mov_b32          s$(q_lut2), 0x05040100
    s_mov_b32          s$(q_lut3), 0x07060302
.endm

; ---- MC16 algorithm hooks ----

.macro Q_ALLOC_AND_INIT
    _IQ4XS_INIT_CONSTS
.endm

.macro Q_LOAD_SUPERBLOCK
    .if MC_T16
    v_lshrrev_b32      v24, 1, v74                  ; lane_m * 8
    global_load_b64    v[24:25], v24, s[16:17], offset:0
    .else
    global_load_b64    v[24:25], v74, s[16:17], offset:0
    .endif
    global_load_b128   v[28:31], v74, s[16:17], offset:$(8*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(24*MC_OFF_MUL)
.endm

.macro Q_PROCESS_HALF half, grp, nv_regs, is_fast, lbl
    .set _qb, (\grp == 0 ? 28 : 36)
    .set _nb, (\grp == 0 ? 36 : 28)
    .set _sb, (\grp * 2 + \half)
    .set _q0, (_qb + \half * 4)
    .set _x0, (\half == 0 ? 44 : 80)
    .set _xoff, (\grp * 64 + \half * 32 + 64)
    .set _aoff, ((40 + \grp * 32) * MC_OFF_MUL)
    _IQ4XS_LUT_PAIR _q0, (_q0+1), 52, 16, 88, 89, 90, 91, 20, 21, 22, 23, 26, 27, 78, 79
    _IQ4XS_LUT_PAIR (_q0+2), (_q0+3), 54, 18, 88, 89, 90, 91, 20, 21, 22, 23, 26, 27, 78, 79
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(_x0):$(_x0+3)], v[52:55], 0
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(_x0+4):$(_x0+7)], v[16:19], v[56:63]
    .if \half == 0
        .if \grp == 0
    global_load_b128   v[$(_nb):$(_nb+3)], v74, s[16:17], offset:$(_aoff)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v74, s[16:17], offset:$(_aoff + 16*MC_OFF_MUL)
    MC16_LOAD_X 44, _xoff, \is_fast
        .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf0
    global_load_b128   v[$(_nb):$(_nb+3)], v74, s[16:17], offset:$(_aoff)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v74, s[16:17], offset:$(_aoff + 16*MC_OFF_MUL)
    MC16_LOAD_X 44, _xoff, \is_fast
\lbl()_nopf0:
        .endif
    .else
        .if \grp == 0
    MC16_LOAD_X 80, _xoff, \is_fast
        .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, _xoff, \is_fast
\lbl()_nopf1:
        .endif
    .endif
    v_bfe_u32          v78, v25, $(_sb*4), 4
    v_bfe_u32          v88, v24, $(16+_sb*2), 2
    v_lshl_or_b32      v78, v88, 4, v78
    v_add_nc_u32       v78, -32, v78
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
.endm

.macro Q_HALF_STEP
    v_lshrrev_b32      v25, 16, v25
    v_and_b32          v88, 0x0000ffff, v24
    v_lshrrev_b32      v89, 8, v24
    v_and_b32          v89, 0x00ff0000, v89
    v_or_b32           v24, v88, v89
.endm

; ---- MC32 algorithm hooks ----

.macro MC32_Q_ALLOC_AND_INIT
    .valloc q_sc,  1
    .valloc q_t3,  1
    .valloc q_lut, 8
    .valloc q_b2,  4
    _IQ4XS_INIT_CONSTS
    v_lshrrev_b32      v19, 1, v$(v_a)              ; lane_m * 8 (header)
.endm

.macro MC32_Q_LOAD_SUPERBLOCK
    global_load_b64    v[16:17], v19,      s[16:17], offset:0
    global_load_b128   v[20:23], v$(v_a),  s[16:17], offset:128
    global_load_b128   v[24:27], v$(v_a),  s[16:17], offset:384
.endm

.macro MC32_Q_PREPARE_SUPERBLOCK
    v_cvt_f32_f16      v18, v16                     ; d_a
.endm

.macro _IQ4XS_MC32_WMMA qbase
    _IQ4XS_LUT_PAIR \qbase, (\qbase+1), 52, q_b2, v_t0, v_t1, v_t2, q_t3, q_lut, (q_lut+1), (q_lut+2), (q_lut+3), (q_lut+4), (q_lut+5), (q_lut+6), (q_lut+7)
    _IQ4XS_LUT_PAIR (\qbase+2), (\qbase+3), 54, (q_b2+2), v_t0, v_t1, v_t2, q_t3, q_lut, (q_lut+1), (q_lut+2), (q_lut+3), (q_lut+4), (q_lut+5), (q_lut+6), (q_lut+7)
    v_wmma_i32_16x16x16_i8 v[56:63], v[36:39], v[52:55], 0
    v_wmma_i32_16x16x16_i8 v[64:71], v[44:47], v[52:55], 0
    v_wmma_i32_16x16x16_i8 v[56:63], v[40:43], v[$(q_b2):$(q_b2+3)], v[56:63]
    v_wmma_i32_16x16x16_i8 v[64:71], v[48:51], v[$(q_b2):$(q_b2+3)], v[64:71]
.endm

.macro MC32_Q_PROCESS_HALF half, g
    .set _qb, ((\g & 1) == 0 ? 20 : 28)
    .set _nb, ((\g & 1) == 0 ? 28 : 20)
    .set _sb, (\g*2 + \half)
    .set _ds, (\half * 2)
    _IQ4XS_MC32_WMMA (_qb + \half * 4)
    .if \half == 0
        .if \g < 3
    global_load_b128   v[$(_nb):$(_nb+3)], v$(v_a), s[16:17], offset:$(640 + \g*512)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v$(v_a), s[16:17], offset:$(896 + \g*512)
        .endif
    MC32_LOAD_X v_xl, v_xh, (32 + \g*64)
    .else
        .if \g < 3
    MC32_LOAD_X v_xl, v_xh, (64 + \g*64)
        .endif
    .endif
    v_bfe_u32          v$(q_sc), v17, $(_sb*4), 4
    v_bfe_u32          v$(v_t0), v16, $(16+_sb*2), 2
    v_lshl_or_b32      v$(q_sc), v$(v_t0), 4, v$(q_sc)
    v_add_nc_u32       v$(q_sc), -32, v$(q_sc)
    v_cvt_f32_i32      v$(q_sc), v$(q_sc)
    v_mul_f32          v$(q_sc), v18, v$(q_sc)
    MC32_SCALE_ACCUM_HALF 0, 56, (72+_ds), (76+_ds), \g, q_sc, v_t2, v_t0, v_t1, 0
    MC32_SCALE_ACCUM_HALF 8, 64, (80+_ds), (84+_ds), \g, q_sc, v_t2, v_t0, v_t1, 0
.endm

; ---- T16 Wave64 (GEMV 1..4 cols & fused gate+up+GLU) hooks ----

.macro _IQ4XS_T16_INIT_LANE_AND_LUT
    v_and_b32          v10, 15, v0
    v_lshrrev_b32      v11, 4,  v0
    v_lshlrev_b32      v4,  3,  v10
    v_lshlrev_b32      v5,  4,  v0
    v_lshlrev_b32      v6,  5,  v11
    v_lshlrev_b32      v7,  3,  v11
    v_lshlrev_b32      v8,  2,  v11
    v_lshlrev_b32      v9,  1,  v11
    v_add_nc_u32       v9,  16, v9
    v_add_nc_u32       v48, 16, v8
    v_add_nc_u32       v49, 8,  v9
    v_mov_b32          v40, v0
    v_mov_b32          v41, 0xbfad9881
    v_mov_b32          v42, 0xf6eaddcf
    v_mov_b32          v43, 0x26190d01
    v_mov_b32          v44, 0x71594535
    v_mov_b32          v45, 0x00008000
    s_mov_b32          s42, 0x07070707
    s_mov_b32          s43, 0x08080808
.endm

.macro _IQ4XS_T16_LOAD_A s_base
    global_load_b64    v[16:17], v4, s[\s_base:$(\s_base+1)], offset:0
    global_load_b128   v[20:23], v5, s[\s_base:$(\s_base+1)], offset:128
    global_load_b128   v[24:27], v5, s[\s_base:$(\s_base+1)], offset:1152
.endm

.macro _IQ4XS_T16_UNPACK_SCALES
    v_cvt_f32_f16      v18, v16
    v_bfe_u32          v10, v17, v8,  4
    v_bfe_u32          v11, v16, v9,  2
    v_lshl_or_b32      v10, v11, 4,   v10
    v_add_nc_u32       v10, -32, v10
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v46, v18, v10
    v_bfe_u32          v10, v17, v48, 4
    v_bfe_u32          v11, v16, v49, 2
    v_lshl_or_b32      v10, v11, 4,   v10
    v_add_nc_u32       v10, -32, v10
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v47, v18, v10
.endm

.macro _IQ4XS_REG_LUT_NIB src, dst
    v_and_b32          v12, s42, \src
    v_perm_b32         v13, v42, v41, v12
    v_perm_b32         v14, v44, v43, v12
    v_and_b32          v12, s43, \src
    v_perm_b32         v12, 0,   v45, v12
    v_bfi_b32          \dst, v12, v14, v13
.endm

.macro T16_Q_INIT
    _IQ4XS_T16_INIT_LANE_AND_LUT
.endm

.macro T16_Q_LOAD_AND_UNPACK
    _IQ4XS_T16_LOAD_A  16
    global_load_b128   v[28:31], v6, s[18:19], offset:0
    global_load_b128   v[32:35], v6, s[18:19], offset:16
    global_load_b32    v36,      v7, s[20:21], offset:0
    s_waitcnt          vmcnt(0)
    _IQ4XS_T16_UNPACK_SCALES
    .for _d, 0, 4
    _IQ4XS_REG_LUT_NIB v$(20 + _d), v$(50 + _d)
    v_lshrrev_b32      v15, 4, v$(20 + _d)
    _IQ4XS_REG_LUT_NIB v15, v$(54 + _d)
    .endfor
    .for _d, 0, 4
    _IQ4XS_REG_LUT_NIB v$(24 + _d), v$(20 + _d)
    v_lshrrev_b32      v15, 4, v$(24 + _d)
    _IQ4XS_REG_LUT_NIB v15, v$(24 + _d)
    .endfor
.endm

.macro T16_Q_DOT_COL c, qs_s, ds_s
  .if \c > 0
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:0
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:16
    global_load_b32    v36,      v7, s[\ds_s:$(\ds_s + 1)], offset:0
    s_waitcnt          vmcnt(0)
  .endif
    T16_DOT4_4         v10, 50, 28, 1
    T16_DOT4_4         v10, 54, 32, 0
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:128
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:144
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v11, v46, v36
    v_fmac_f32         v\c, v11, v10
    global_load_b32    v36,      v7, s[\ds_s:$(\ds_s + 1)], offset:32
    s_waitcnt          vmcnt(0)
    T16_DOT4_4         v10, 20, 28, 1
    T16_DOT4_4         v10, 24, 32, 0
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v11, v47, v36
    v_fmac_f32         v\c, v11, v10
.endm

.macro GLU_T16_Q_INIT
    _IQ4XS_T16_INIT_LANE_AND_LUT
.endm

.macro GLU_T16_Q_LOAD_X_AND_A0
    global_load_b128   v[28:31], v6, s[20:21], offset:0
    global_load_b128   v[32:35], v6, s[20:21], offset:16
    global_load_b32    v36,      v7, s[22:23], offset:0
    global_load_b128   v[50:53], v6, s[20:21], offset:128
    global_load_b128   v[54:57], v6, s[20:21], offset:144
    global_load_b32    v58,      v7, s[22:23], offset:32
    _IQ4XS_T16_LOAD_A  16
    s_waitcnt          vmcnt(0)
.endm

.macro _IQ4XS_GLU_LUT_DOT src, x_lo, x_hi, init_zero=0
    _IQ4XS_REG_LUT_NIB \src, v19
  .if \init_zero
    v_dot4_i32_i8      v10, v19, \x_lo, 0
  .else
    v_dot4_i32_i8      v10, v19, \x_lo, v10
  .endif
    v_lshrrev_b32      v15, 4,   \src
    _IQ4XS_REG_LUT_NIB v15, v19
    v_dot4_i32_i8      v10, v19, \x_hi, v10
.endm

.macro GLU_T16_Q_TILE acc, next_s=0
    _IQ4XS_T16_UNPACK_SCALES
    .for _d, 0, 4
      .if _d == 0
    _IQ4XS_GLU_LUT_DOT v$(20 + _d), v$(28 + _d), v$(32 + _d), 1
      .else
    _IQ4XS_GLU_LUT_DOT v$(20 + _d), v$(28 + _d), v$(32 + _d), 0
      .endif
    .endfor
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v11, v46, v36
    v_fmac_f32         \acc, v11, v10
    .for _d, 0, 4
      .if _d == 0
    _IQ4XS_GLU_LUT_DOT v$(24 + _d), v$(50 + _d), v$(54 + _d), 1
      .else
    _IQ4XS_GLU_LUT_DOT v$(24 + _d), v$(50 + _d), v$(54 + _d), 0
      .endif
    .endfor
  .if \next_s > 0
    _IQ4XS_T16_LOAD_A  \next_s
  .endif
    v_cvt_f32_i32      v10, v10
    v_mul_f32          v11, v47, v58
    v_fmac_f32         \acc, v11, v10
  .if \next_s > 0
    s_waitcnt          vmcnt(0)
  .endif
.endm
