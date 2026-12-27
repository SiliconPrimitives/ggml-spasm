; Quantization trait: Q5_K (256-elem superblock, 176 B raw, 8x32 subblocks with scales + mins + qh)
; Shared across RDNA 3.5 MC16 (plain & T16) and MC32 (T16) matmul algorithms.
.once

.set Q_SB_RAW_BYTES, 176
.set Q_HAS_MIN,      1
.set Q_HAS_LUT,      0
.set Q_LDS_BASE,     0
.set Q_LDS_BYTES,    2048
.set Q_ACCUM_SRC,    56
.set Q_HI_WAIT,      4
.set Q_D_REG,        24
.ifdef MC_OFF_MUL
.set Q_A_HALF_STEP,  (64 * MC_OFF_MUL)
.endif

; ---- Core shared primitives ----

.macro _Q5K_UNPACK4 qbase, hbase, is_hi, hshift, tmp
    .for _k, 0, 4
        .if \is_hi
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s$(q_m0f), v$(52+_k)
        .else
    v_and_b32          v$(52+_k), s$(q_m0f), v$(\qbase+_k)
        .endif
        .if \hshift == 0
    v_and_b32          v$(\tmp), s$(q_m01), v$(\hbase+_k)
        .else
    v_lshrrev_b32      v$(\tmp), $(\hshift), v$(\hbase+_k)
    v_and_b32          v$(\tmp), s$(q_m01), v$(\tmp)
        .endif
    v_lshl_or_b32      v$(52+_k), v$(\tmp), 4, v$(52+_k)
    .endr
.endm

; ---- MC16 algorithm hooks ----

.macro Q_ALLOC_AND_INIT
    .valloc q_qh,  8
    .salloc q_m0f, 1
    .salloc q_m01, 1
    s_mov_b32          s$(q_m0f), 0x0f0f0f0f
    s_mov_b32          s$(q_m01), 0x01010101
.endm

.macro Q_LOAD_SUPERBLOCK
    global_load_b128   v[24:27], v74, s[16:17], offset:0
    global_load_b128   v[$(q_qh):$(q_qh+3)], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    global_load_b128   v[28:31], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(64*MC_OFF_MUL)
.endm

.macro _Q5K_MC16_WMMA qbase, hbase, xbase, is_hi, hshift, acc
    _Q5K_UNPACK4 \qbase, \hbase, \is_hi, \hshift, 88
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro _Q5K_SCALE idx
    v_bfe_u32          v78, v25, $(\idx*8), 6
    v_bfe_u32          v79, v26, $(\idx*8), 6
    v_cvt_f32_u32      v78, v78
    v_cvt_f32_u32      v79, v79
.endm

.macro Q_PROCESS_HALF half, grp, nv_regs, is_fast, lbl
    .set _qb, (\grp == 0 ? 28 : 36)
    .set _nb, (\grp == 0 ? 36 : 28)
    .set _hs, (\grp * 2 + \half)
    .set _xoff, (\grp * 64 + \half * 32 + 64)
    .set _aoff, ((80 + \grp * 32) * MC_OFF_MUL)
    .if \half == 0
    _Q5K_MC16_WMMA _qb, q_qh, 44, 0, _hs, 0
    _Q5K_MC16_WMMA (_qb+4), (q_qh+4), 48, 0, _hs, v[56:63]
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
    _Q5K_MC16_WMMA _qb, q_qh, 80, 1, _hs, 0
    _Q5K_MC16_WMMA (_qb+4), (q_qh+4), 84, 1, _hs, v[56:63]
        .if \grp == 0
    MC16_LOAD_X 80, _xoff, \is_fast
        .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, _xoff, \is_fast
\lbl()_nopf1:
        .endif
    .endif
    _Q5K_SCALE _hs
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
.endm

.macro Q_HALF_STEP
    MC16_REPACK_K4_SCALES_HI s$(q_m0f)
    .for _qh, 0, 8
    v_lshrrev_b32      v$(q_qh+_qh), 4, v$(q_qh+_qh)
    .endr
.endm

; ---- MC32 algorithm hooks ----

.macro MC32_Q_ALLOC_AND_INIT
    .valloc q_da,   1
    .valloc q_dmin, 1
    .valloc q_sc,   1
    .valloc q_mn,   1
    .valloc q_qh,   8
    .salloc q_m0f,  1
    .salloc q_m01,  1
    s_mov_b32          s$(q_m0f), 0x0f0f0f0f
    s_mov_b32          s$(q_m01), 0x01010101
.endm

.macro MC32_Q_LOAD_SUPERBLOCK
    global_load_b128   v[16:19],             v$(v_a), s[16:17], offset:0
    global_load_b128   v[$(q_qh):$(q_qh+3)], v$(v_a), s[16:17], offset:256
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v$(v_a), s[16:17], offset:512
    global_load_b128   v[20:23],             v$(v_a), s[16:17], offset:768
    global_load_b128   v[24:27],             v$(v_a), s[16:17], offset:1024
.endm

.macro MC32_Q_PREPARE_SUPERBLOCK
    v_cvt_f32_f16      v$(q_da), v16
    v_lshrrev_b32      v$(q_dmin), 16, v16
    v_cvt_f32_f16      v$(q_dmin), v$(q_dmin)
    v_xor_b32          v$(q_dmin), 0x80000000, v$(q_dmin)
.endm

.macro _Q5K_MC32_WMMA qbase, hbase, x_lo, x_hi, is_hi, hshift, acc_lo, acc_hi
    _Q5K_UNPACK4 \qbase, \hbase, \is_hi, \hshift, v_t0
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\x_lo):$(\x_lo+3)], v[52:55], \acc_lo
    v_wmma_i32_16x16x16_i8 v[64:71], v[$(\x_hi):$(\x_hi+3)], v[52:55], \acc_hi
.endm

.macro MC32_Q_PROCESS_HALF half, g
    .set _qb, ((\g & 1) == 0 ? 20 : 28)
    .set _nb, ((\g & 1) == 0 ? 28 : 20)
    .set _sb, (\g*2 + \half)
    .set _ds, (\half * 2)
    _Q5K_MC32_WMMA _qb, q_qh, 36, 44, \half, _sb, 0, 0
    _Q5K_MC32_WMMA (_qb+4), (q_qh+4), 40, 48, \half, _sb, v[56:63], v[64:71]
    .if \half == 0
        .if \g < 3
    global_load_b128   v[$(_nb):$(_nb+3)], v$(v_a), s[16:17], offset:$(1280 + \g*512)
    global_load_b128   v[$(_nb+4):$(_nb+7)], v$(v_a), s[16:17], offset:$(1536 + \g*512)
        .endif
    MC32_LOAD_X v_xl, v_xh, (32 + \g*64)
    .else
        .if \g < 3
    MC32_LOAD_X v_xl, v_xh, (64 + \g*64)
        .endif
    .endif
    MC32_EXTRACT_K4_SC_MIN _sb, q_da, q_dmin, q_sc, q_mn, v_t0
    MC32_SCALE_ACCUM_HALF 0, 56, (72+_ds), (76+_ds), \g, q_sc, v_t2, v_t0, v_t1, 1, q_mn
    MC32_SCALE_ACCUM_HALF 8, 64, (80+_ds), (84+_ds), \g, q_sc, v_t2, v_t0, v_t1, 1, q_mn
.endm

; ---- T16 Wave64 (GEMV 1..4 cols & fused gate+up+GLU) hooks ----

.macro _Q5K_T16_INIT_LANE_AND_CONSTS qh_off_reg, set_v60=1
    v_and_b32          v10, 15, v0
    v_lshrrev_b32      v11, 4,  v0
    v_lshrrev_b32      v12, 1,  v11
    v_and_b32          v13, 1,  v11
    v_lshlrev_b32      v4,  4,  v10
    v_lshlrev_b32      v5,  4,  v0
    v_lshlrev_b32      v$(\qh_off_reg), 8, v13
    v_add_nc_u32       v$(\qh_off_reg), v$(\qh_off_reg), v4
    v_lshlrev_b32      v6,  6,  v12
    v_lshlrev_b32      v14, 4,  v13
    v_add_nc_u32       v6,  v6, v14
    v_lshlrev_b32      v7,  4,  v12
    v_mov_b32          v8,  v7
    v_mov_b32          v9,  v14
  .if \set_v60
    v_lshlrev_b32      v60, 1,  v12
  .endif
    v_mov_b32          v40, v0
    s_mov_b32          s40, 0x0f0f0f0f
    s_mov_b32          s42, 0x10101010
.endm

.macro _Q5K_T16_LOAD_A s_base, qh_off_reg, qh_base
    global_load_b128   v[16:19],                    v4,              s[\s_base:$(\s_base+1)], offset:0
    global_load_b128   v[$(\qh_base):$(\qh_base+3)], v$(\qh_off_reg), s[\s_base:$(\s_base+1)], offset:256
    global_load_b128   v[20:23],                    v5,              s[\s_base:$(\s_base+1)], offset:768
    global_load_b128   v[24:27],                    v5,              s[\s_base:$(\s_base+1)], offset:1792
.endm

.macro T16_Q_INIT
    _Q5K_T16_INIT_LANE_AND_CONSTS 51, 1
.endm

.macro T16_Q_LOAD_AND_UNPACK
    _Q5K_T16_LOAD_A    16, 51, 64
    global_load_b128   v[28:31], v6,  s[18:19], offset:0
    global_load_b128   v[32:35], v6,  s[18:19], offset:32
    global_load_b128   v[36:39], v7,  s[20:21], offset:0
    s_waitcnt          vmcnt(0)
    T16_Q45K_UNPACK_SCALES
    .for _d, 0, 4
    v_lshrrev_b32      v$(64 + _d), v60, v$(64 + _d)
    .endfor
    .for _d, 0, 4
    v_lshlrev_b32      v14, 4, v$(64 + _d)
    v_and_b32          v14, s42, v14
    v_and_or_b32       v$(52 + _d), v$(20 + _d), s40, v14
    v_lshlrev_b32      v14, 3, v$(64 + _d)
    v_and_b32          v14, s42, v14
    v_lshrrev_b32      v15, 4, v$(20 + _d)
    v_and_or_b32       v$(56 + _d), v15, s40, v14
    .endfor
    .for _d, 0, 4
    v_and_b32          v14, s42, v$(64 + _d)
    v_and_or_b32       v$(20 + _d), v$(24 + _d), s40, v14
    v_lshrrev_b32      v14, 1, v$(64 + _d)
    v_and_b32          v14, s42, v14
    v_lshrrev_b32      v15, 4, v$(24 + _d)
    v_and_or_b32       v$(24 + _d), v15, s40, v14
    .endfor
.endm

.macro T16_Q_DOT_COL c, qs_s, ds_s
    T16_Q45K_DOT_COL   \c, \qs_s, \ds_s
.endm

.macro GLU_T16_Q_INIT
    _Q5K_T16_INIT_LANE_AND_CONSTS 47, 0
.endm

.macro GLU_T16_Q_LOAD_X_AND_A0
    global_load_b128   v[28:31], v6,  s[20:21], offset:0
    global_load_b128   v[32:35], v6,  s[20:21], offset:32
    global_load_b128   v[36:39], v7,  s[22:23], offset:0
    global_load_b128   v[48:51], v6,  s[20:21], offset:128
    global_load_b128   v[52:55], v6,  s[20:21], offset:160
    global_load_b128   v[56:59], v7,  s[22:23], offset:32
    _Q5K_T16_LOAD_A    16, 47, 60
    s_waitcnt          vmcnt(0)
    v_bfe_i32          v37, v37, v9, 16
    v_bfe_i32          v39, v39, v9, 16
    v_bfe_i32          v57, v57, v9, 16
    v_bfe_i32          v59, v59, v9, 16
    v_cvt_f32_i32      v37, v37
    v_cvt_f32_i32      v39, v39
    v_cvt_f32_i32      v57, v57
    v_cvt_f32_i32      v59, v59
.endm

.macro GLU_T16_Q_TILE acc, next_s=0
    v_cvt_f32_f16      v41, v16
    v_lshrrev_b32      v15, 16, v16
    v_cvt_f32_f16      v42, v15
    v_xor_b32          v42, 0x80000000, v42
    v_lshrrev_b32      v17, v8, v17
    v_lshrrev_b32      v18, v8, v18
    v_lshrrev_b32      v19, v8, v19
    v_lshrrev_b32      v15, 3, v8
    .for _d, 0, 4
    v_lshrrev_b32      v$(60 + _d), v15, v$(60 + _d)
    .endfor
    .for _d, 0, 4
    v_lshlrev_b32      v14, 4, v$(60 + _d)
    v_and_b32          v14, s42, v14
    v_and_or_b32       v43, v$(20 + _d), s40, v14
    v_lshlrev_b32      v14, 3, v$(60 + _d)
    v_and_b32          v14, s42, v14
    v_lshrrev_b32      v15, 4, v$(20 + _d)
    v_and_or_b32       v44, v15, s40, v14
      .if _d == 0
    v_dot4_i32_i8      v10, v43, v$(28 + _d), 0
    v_dot4_i32_i8      v11, v44, v$(32 + _d), 0
      .else
    v_dot4_i32_i8      v10, v43, v$(28 + _d), v10
    v_dot4_i32_i8      v11, v44, v$(32 + _d), v11
      .endif
    .endfor
    GLU_T16_Q45K_SCALE_H0 \acc
    .for _d, 0, 4
    v_and_b32          v14, s42, v$(60 + _d)
    v_and_or_b32       v43, v$(24 + _d), s40, v14
    v_lshrrev_b32      v14, 1, v$(60 + _d)
    v_and_b32          v14, s42, v14
    v_lshrrev_b32      v15, 4, v$(24 + _d)
    v_and_or_b32       v44, v15, s40, v14
      .if _d == 0
    v_dot4_i32_i8      v10, v43, v$(48 + _d), 0
    v_dot4_i32_i8      v11, v44, v$(52 + _d), 0
      .else
    v_dot4_i32_i8      v10, v43, v$(48 + _d), v10
    v_dot4_i32_i8      v11, v44, v$(52 + _d), v11
      .endif
    .endfor
    GLU_T16_Q45K_UNPACK_SC1
  .if \next_s > 0
    _Q5K_T16_LOAD_A    \next_s, 47, 60
  .endif
    GLU_T16_Q45K_APPLY_H1 \acc
  .if \next_s > 0
    s_waitcnt          vmcnt(0)
  .endif
.endm
