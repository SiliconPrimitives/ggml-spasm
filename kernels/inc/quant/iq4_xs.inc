; Quantization trait: IQ4_XS (256-elem superblock, 136 B raw, 8x32 subblocks + 512 B LDS LUT)
.once

.set Q_SB_RAW_BYTES, 136
.set Q_HAS_MIN,      0
.set Q_HAS_LUT,      1
.set Q_LDS_BASE,     512
.set Q_LDS_BYTES,    2560
.set Q_ACCUM_SRC,    56
.set Q_HI_WAIT,      4
.set Q_A_HALF_STEP,  (64 * MC_OFF_MUL)
.set Q_D_REG,        24

.macro Q_ALLOC_AND_INIT
    .salloc q_lut0, 1
    .salloc q_lut1, 1
    .salloc q_lut2, 1
    .salloc q_lut3, 1
    s_mov_b32          s$(q_lut0), 0x000001fe
    s_mov_b32          s$(q_lut1), 0x05010400
    s_mov_b32          s$(q_lut2), 0x05040100
    s_mov_b32          s$(q_lut3), 0x07060302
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

.macro _IQ4XS_LUT_PAIR q0, q1, dst_lo, dst_hi
    v_lshlrev_b32      v88, 1, v$(\q0)
    v_and_b32          v88, s$(q_lut0), v88
    v_lshrrev_b32      v89, 7, v$(\q0)
    v_and_b32          v89, s$(q_lut0), v89
    v_lshrrev_b32      v90, 15, v$(\q0)
    v_and_b32          v90, s$(q_lut0), v90
    v_lshrrev_b32      v91, 23, v$(\q0)
    v_and_b32          v91, s$(q_lut0), v91
    ds_load_u16        v20, v88
    ds_load_u16        v21, v89
    ds_load_u16        v22, v90
    ds_load_u16        v23, v91
    v_lshlrev_b32      v88, 1, v$(\q1)
    v_and_b32          v88, s$(q_lut0), v88
    v_lshrrev_b32      v89, 7, v$(\q1)
    v_and_b32          v89, s$(q_lut0), v89
    v_lshrrev_b32      v90, 15, v$(\q1)
    v_and_b32          v90, s$(q_lut0), v90
    v_lshrrev_b32      v91, 23, v$(\q1)
    v_and_b32          v91, s$(q_lut0), v91
    ds_load_u16        v26, v88
    ds_load_u16        v27, v89
    ds_load_u16        v78, v90
    ds_load_u16        v79, v91
    s_waitcnt          lgkmcnt(0)
    v_perm_b32         v88, v21, v20, s$(q_lut1)
    v_perm_b32         v89, v23, v22, s$(q_lut1)
    v_perm_b32         v$(\dst_lo), v89, v88, s$(q_lut2)
    v_perm_b32         v$(\dst_hi), v89, v88, s$(q_lut3)
    v_perm_b32         v88, v27, v26, s$(q_lut1)
    v_perm_b32         v89, v79, v78, s$(q_lut1)
    v_perm_b32         v$(\dst_lo+1), v89, v88, s$(q_lut2)
    v_perm_b32         v$(\dst_hi+1), v89, v88, s$(q_lut3)
.endm

.macro Q_PROCESS_HALF half, grp, nv_regs, is_fast, lbl
    .set _qb, (\grp == 0 ? 28 : 36)
    .set _nb, (\grp == 0 ? 36 : 28)
    .set _sb, (\grp * 2 + \half)
    .set _q0, (_qb + \half * 4)
    .set _x0, (\half == 0 ? 44 : 80)
    .set _xoff, (\grp * 64 + \half * 32 + 64)
    .set _aoff, ((40 + \grp * 32) * MC_OFF_MUL)
    _IQ4XS_LUT_PAIR _q0, (_q0+1), 52, 16
    _IQ4XS_LUT_PAIR (_q0+2), (_q0+3), 54, 18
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
