; Quantization trait: Q6_K (256-elem superblock, 210 B raw, 16x16 i8 scales, ql + qh)
.once

.set Q_SB_RAW_BYTES, 210
.set Q_HAS_MIN,      0
.set Q_HAS_LUT,      0
.set Q_LDS_BASE,     0
.set Q_LDS_BYTES,    2048
.set Q_ACCUM_SRC,    16
.set Q_HI_WAIT,      2
.set Q_A_HALF_STEP,  0

.macro Q_ALLOC_AND_INIT
    .valloc q_d,   1
    .valloc q_qh,  8
    .salloc q_m0f, 1
    .salloc q_m03, 1
    .salloc q_m20, 1
    .set Q_D_REG, q_d
    s_mov_b32          s$(q_m0f), 0x0f0f0f0f
    s_mov_b32          s$(q_m03), 0x03030303
    s_mov_b32          s$(q_m20), 0x20202020
.endm

.macro Q_LOAD_SUPERBLOCK
    global_load_b128   v[24:27], v74, s[16:17], offset:$(192*MC_OFF_MUL)
    .if MC_T16
    v_lshrrev_b32      v$(q_d), 3, v74              ; lane_m * 2
    global_load_u16    v$(q_d), v$(q_d), s[16:17], offset:3328
    .else
    global_load_u16    v$(q_d), v74, s[16:17], offset:208
    .endif
    global_load_b128   v[28:31], v74, s[16:17], offset:0
    global_load_b128   v[32:35], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[36:39], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[$(q_qh):$(q_qh+3)], v74, s[16:17], offset:$(128*MC_OFF_MUL)
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v74, s[16:17], offset:$(144*MC_OFF_MUL)
.endm

.macro _Q6K_UNPACK_WMMA qbase, hbase, xbase, is_hi, hshift
    .for _k, 0, 4
        .if \is_hi
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s$(q_m0f), v$(52+_k)
        .else
    v_and_b32          v$(52+_k), s$(q_m0f), v$(\qbase+_k)
        .endif
        .if \hshift == 0
    v_and_b32          v88, s$(q_m03), v$(\hbase+_k)
        .else
    v_lshrrev_b32      v88, $(\hshift), v$(\hbase+_k)
    v_and_b32          v88, s$(q_m03), v88
        .endif
    v_lshl_or_b32      v$(52+_k), v88, 4, v$(52+_k)
    v_xor_b32          v88, s$(q_m20), v$(52+_k)
    v_and_b32          v89, s$(q_m20), v88
    v_lshl_or_b32      v88, v89, 1, v88
    v_lshl_or_b32      v$(52+_k), v89, 2, v88
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], 0
.endm

.macro Q_PROCESS_HALF half, grp, nv_regs, is_fast, lbl
    .set _sc_v, (24 + \grp)
    .set _hs, (\grp * 4 + \half * 2)
    .set _q0, (\half == 0 ? 28 : 36)
    .set _q1, (\half == 0 ? 32 : 40)
    .set _x0, (\half == 0 ? 44 : 80)
    .set _x1, (\half == 0 ? 48 : 84)
    .set _xoff, (\grp * 64 + \half * 32 + 64)
    _Q6K_UNPACK_WMMA _q0, q_qh, _x0, \grp, _hs
    v_bfe_i32          v78, v$(_sc_v), $(\half*16), 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_mul_f32
    _Q6K_UNPACK_WMMA _q1, (q_qh+4), _x1, \grp, _hs
    .if \grp == 0
    MC16_LOAD_X _x0, _xoff, \is_fast
    .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf$(\half)
        .if \half == 1
    global_load_b128   v[28:31], v74, s[16:17], offset:$(64*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(80*MC_OFF_MUL)
    global_load_b128   v[36:39], v74, s[16:17], offset:$(96*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(112*MC_OFF_MUL)
    global_load_b128   v[$(q_qh):$(q_qh+3)], v74, s[16:17], offset:$(160*MC_OFF_MUL)
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v74, s[16:17], offset:$(176*MC_OFF_MUL)
        .endif
    MC16_LOAD_X _x0, _xoff, \is_fast
\lbl()_nopf$(\half):
    .endif
    v_bfe_i32          v78, v$(_sc_v), $(\half*16+8), 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_fmac_f32
.endm

.macro Q_HALF_STEP
    v_dual_mov_b32     v24, v26 :: v_dual_mov_b32 v25, v27
.endm
