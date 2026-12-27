; Quantization trait: Q6_K (256-elem superblock, 210 B raw, 16x16 i8 scales, ql + qh)
; Shared across RDNA 3.5 MC16 (plain & T16) and MC32 (T16) matmul algorithms.
.once

.set Q_SB_RAW_BYTES, 210
.set Q_HAS_MIN,      0
.set Q_HAS_LUT,      0
.set Q_LDS_BASE,     0
.set Q_LDS_BYTES,    2048
.set Q_ACCUM_SRC,    16
.set Q_HI_WAIT,      2
.set Q_A_HALF_STEP,  0

; ---- Core shared primitives ----

.macro _Q6K_UNPACK4 qbase, hbase, is_hi, hshift, t0, t1
    .for _k, 0, 4
        .if \is_hi
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s$(q_m0f), v$(52+_k)
        .else
    v_and_b32          v$(52+_k), s$(q_m0f), v$(\qbase+_k)
        .endif
        .if \hshift == 0
    v_and_b32          v$(\t0), s$(q_m03), v$(\hbase+_k)
        .else
    v_lshrrev_b32      v$(\t0), $(\hshift), v$(\hbase+_k)
    v_and_b32          v$(\t0), s$(q_m03), v$(\t0)
        .endif
    v_lshl_or_b32      v$(52+_k), v$(\t0), 4, v$(52+_k)
    v_xor_b32          v$(\t0), s$(q_m20), v$(52+_k)
    v_and_b32          v$(\t1), s$(q_m20), v$(\t0)
    v_lshl_or_b32      v$(\t0), v$(\t1), 1, v$(\t0)
    v_lshl_or_b32      v$(52+_k), v$(\t1), 2, v$(\t0)
    .endr
.endm

; ---- MC16 algorithm hooks ----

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

.macro _Q6K_MC16_WMMA qbase, hbase, xbase, is_hi, hshift
    _Q6K_UNPACK4 \qbase, \hbase, \is_hi, \hshift, 88, 89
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
    _Q6K_MC16_WMMA _q0, q_qh, _x0, \grp, _hs
    v_bfe_i32          v78, v$(_sc_v), $(\half*16), 8
    v_cvt_f32_i32      v78, v78
    MC16_CVT_SCALE \nv_regs, 16, v_dual_mul_f32
    _Q6K_MC16_WMMA _q1, (q_qh+4), _x1, \grp, _hs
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

; ---- MC32 algorithm hooks ----

.macro MC32_Q_ALLOC_AND_INIT
    .valloc q_doff, 1
    .valloc q_da,   1
    .valloc q_sc,   1
    .valloc q_sub,  16
    .valloc q_qh,   8
    .salloc q_m0f,  1
    .salloc q_m03,  1
    .salloc q_m20,  1
    v_lshlrev_b32      v$(q_doff), 1, v$(v_lm)      ; lane_m * 2 (d_a)
    s_mov_b32          s$(q_m0f), 0x0f0f0f0f
    s_mov_b32          s$(q_m03), 0x03030303
    s_mov_b32          s$(q_m20), 0x20202020
.endm

.macro MC32_Q_LOAD_SUPERBLOCK
    global_load_b128   v[16:19],             v$(v_a),    s[16:17], offset:3072
    global_load_u16    v$(q_da),             v$(q_doff), s[16:17], offset:3328
    global_load_b128   v[20:23],             v$(v_a),    s[16:17], offset:0
    global_load_b128   v[24:27],             v$(v_a),    s[16:17], offset:256
    global_load_b128   v[28:31],             v$(v_a),    s[16:17], offset:512
    global_load_b128   v[32:35],             v$(v_a),    s[16:17], offset:768
    global_load_b128   v[$(q_qh):$(q_qh+3)], v$(v_a),    s[16:17], offset:2048
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v$(v_a),  s[16:17], offset:2304
.endm

.macro MC32_Q_PREPARE_SUPERBLOCK
    v_cvt_f32_f16      v$(q_da), v$(q_da)
.endm

.macro _Q6K_MC32_WMMA qbase, hbase, x_lo, x_hi, is_hi, hshift
    _Q6K_UNPACK4 \qbase, \hbase, \is_hi, \hshift, v_t0, v_t1
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\x_lo):$(\x_lo+3)], v[52:55], 0
    v_wmma_i32_16x16x16_i8 v[64:71], v[$(\x_hi):$(\x_hi+3)], v[52:55], 0
.endm

.macro _Q6K_MC32_CVT_SCALE sc_v, bit_off, dual_op
    v_bfe_i32          v$(q_sc), v$(\sc_v), $(\bit_off), 8
    v_cvt_f32_i32      v$(q_sc), v$(q_sc)
    v_mul_f32          v$(q_sc), v$(q_da), v$(q_sc)
    v_mov_b32          v$(v_t2), v$(q_sc)
    .for _r, 0, 8
    v_cvt_f32_i32      v$(56+_r), v$(56+_r)
    v_cvt_f32_i32      v$(64+_r), v$(64+_r)
    .endr
    .for _p, 0, 4
    \dual_op           v$(q_sub+_p*2), v$(q_sc), v$(56+_p*2) :: \dual_op v$(q_sub+1+_p*2), v$(v_t2), v$(57+_p*2)
    \dual_op           v$(q_sub+8+_p*2), v$(q_sc), v$(64+_p*2) :: \dual_op v$(q_sub+9+_p*2), v$(v_t2), v$(65+_p*2)
    .endr
.endm

.macro _Q6K_MC32_ACCUM ds_off, s_idx
    .for _h, 0, 2
        .set _c0, (_h * 8)
        .set _t0, (q_sub + _h * 8)
        .set _d0, (72 + \ds_off + _h * 8)
        .for _p, 0, 4
            .set _dr, (_p < 2 ? _d0 : _d0 + 4)
            .set _sm0, ((_p & 1) == 0 ? 48 + \s_idx : 56 + \s_idx)
            .set _sm1, ((_p & 1) == 0 ? 52 + \s_idx : 60 + \s_idx)
    v_permlane16_b32   v$(v_t0), v$(_dr), s$(_sm0), s$(_sm0)
    v_permlane16_b32   v$(v_t1), v$(_dr), s$(_sm1), s$(_sm1)
    v_dual_fmac_f32    v$(_c0+_p*2), v$(v_t0), v$(_t0+_p*2) :: v_dual_fmac_f32 v$(_c0+_p*2+1), v$(v_t1), v$(_t0+_p*2+1)
        .endr
    .endr
.endm

.macro MC32_Q_PROCESS_HALF half, g
    .set _nib, (\g & 1)
    .set _sc_v, (16 + \g)
    .set _hs, (_nib * 4 + \half * 2)
    .set _q0, (\half == 0 ? 20 : 28)
    .set _q1, (\half == 0 ? 24 : 32)
    _Q6K_MC32_WMMA _q0, q_qh, 36, 44, _nib, _hs
    _Q6K_MC32_CVT_SCALE _sc_v, (\half * 16), v_dual_mul_f32
    _Q6K_MC32_WMMA _q1, (q_qh+4), 40, 48, _nib, _hs
    .if \half == 0
    MC32_LOAD_X v_xl, v_xh, (32 + \g*64)
    .else
        .if \g == 1
    global_load_b128   v[20:23],             v$(v_a), s[16:17], offset:1024
    global_load_b128   v[24:27],             v$(v_a), s[16:17], offset:1280
    global_load_b128   v[28:31],             v$(v_a), s[16:17], offset:1536
    global_load_b128   v[32:35],             v$(v_a), s[16:17], offset:1792
    global_load_b128   v[$(q_qh):$(q_qh+3)], v$(v_a), s[16:17], offset:2560
    global_load_b128   v[$(q_qh+4):$(q_qh+7)], v$(v_a), s[16:17], offset:2816
        .endif
        .if \g < 3
    MC32_LOAD_X v_xl, v_xh, (64 + \g*64)
        .endif
    .endif
    _Q6K_MC32_CVT_SCALE _sc_v, (\half * 16 + 8), v_dual_fmac_f32
    _Q6K_MC32_ACCUM (\half * 2), \g
.endm

; ---- T16 Wave64 (GEMV 1..4 cols) hooks ----

.macro T16_Q_INIT
    v_and_b32          v10, 15, v0
    v_lshrrev_b32      v11, 4,  v0
    v_lshrrev_b32      v12, 1,  v11
    v_and_b32          v13, 1,  v11
    v_lshlrev_b32      v4,  4,  v10
    v_lshlrev_b32      v41, 1,  v10
    v_lshlrev_b32      v5,  4,  v0
    v_lshlrev_b32      v42, 10, v12
    v_lshlrev_b32      v14, 8,  v13
    v_add_nc_u32       v42, v42, v14
    v_add_nc_u32       v42, v42, v4
    v_lshlrev_b32      v6,  7,  v12
    v_lshlrev_b32      v14, 4,  v13
    v_add_nc_u32       v6,  v6,  v14
    v_lshlrev_b32      v7,  5,  v12
    v_lshlrev_b32      v8,  3,  v13
    v_add_nc_u32       v9,  16, v8
    v_mov_b32          v40, v0
    v_cmp_eq_u32       vcc, 1, v12
    s_mov_b64          s[48:49], vcc
    s_mov_b32          s40, 0x0f0f0f0f
    s_mov_b32          s42, 0x03030303
    s_mov_b32          s43, 0x0c0c0c0c
    s_mov_b32          s44, 0x30303030
    s_mov_b32          s45, 0xc0c0c0c0
    s_mov_b32          s46, 0x60606060
    s_mov_b32          s47, 0x80808080
.endm

.macro T16_Q_LOAD_AND_UNPACK
    global_load_u16    v43,      v41, s[16:17], offset:3328
    global_load_b128   v[16:19], v4,  s[16:17], offset:3072
    global_load_b128   v[20:23], v42, s[16:17], offset:0
    global_load_b128   v[24:27], v42, s[16:17], offset:512
    global_load_b128   v[44:47], v5,  s[16:17], offset:2048
    global_load_b128   v[28:31], v6,  s[18:19], offset:0
    global_load_b128   v[32:35], v6,  s[18:19], offset:32
    global_load_b128   v[36:39], v7,  s[20:21], offset:0
    s_waitcnt          vmcnt(0)
    v_cvt_f32_f16      v43, v43
    v_cndmask_b32_e64  v16, v16, v18, s[48:49]
    v_cndmask_b32_e64  v17, v17, v19, s[48:49]
    v_bfe_i32          v10, v16, v8, 8
    v_bfe_i32          v11, v16, v9, 8
    v_bfe_i32          v12, v17, v8, 8
    v_bfe_i32          v13, v17, v9, 8
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_cvt_f32_i32      v12, v12
    v_cvt_f32_i32      v13, v13
    v_mul_f32          v48, v43, v10
    v_mul_f32          v49, v43, v11
    v_mul_f32          v50, v43, v12
    v_mul_f32          v51, v43, v13
    .for _d, 0, 4
    v_and_b32          v14, s40, v$(20 + _d)
    v_and_b32          v15, s42, v$(44 + _d)
    v_lshl_or_b32      v14, v15, 4, v14
    v_add_nc_u32       v14, s46, v14
    v_xor_b32          v$(52 + _d), s47, v14
    v_and_b32          v14, s40, v$(24 + _d)
    v_and_b32          v15, s43, v$(44 + _d)
    v_lshl_or_b32      v14, v15, 2, v14
    v_add_nc_u32       v14, s46, v14
    v_xor_b32          v$(56 + _d), s47, v14
    v_lshrrev_b32      v14, 4, v$(20 + _d)
    v_and_b32          v14, s40, v14
    v_and_or_b32       v14, v$(44 + _d), s44, v14
    v_add_nc_u32       v14, s46, v14
    v_xor_b32          v$(20 + _d), s47, v14
    v_lshrrev_b32      v14, 4, v$(24 + _d)
    v_and_b32          v14, s40, v14
    v_and_b32          v15, s45, v$(44 + _d)
    v_lshrrev_b32      v15, 2, v15
    v_or_b32           v14, v14, v15
    v_add_nc_u32       v14, s46, v14
    v_xor_b32          v$(24 + _d), s47, v14
    .endfor
.endm

.macro T16_Q_DOT_COL c, qs_s, ds_s
  .if \c > 0
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:0
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:32
    global_load_b128   v[36:39], v7, s[\ds_s:$(\ds_s + 1)], offset:0
    s_waitcnt          vmcnt(0)
  .endif
    T16_DOT4_4         v10, 52, 28
    T16_DOT4_4         v11, 56, 32
    global_load_b128   v[28:31], v6, s[\qs_s:$(\qs_s + 1)], offset:64
    global_load_b128   v[32:35], v6, s[\qs_s:$(\qs_s + 1)], offset:96
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v12, v48, v36
    v_mul_f32          v13, v49, v38
    v_fmac_f32         v\c, v12, v10
    v_fmac_f32         v\c, v13, v11
    global_load_b128   v[36:39], v7, s[\ds_s:$(\ds_s + 1)], offset:16
    s_waitcnt          vmcnt(0)
    T16_DOT4_4         v10, 20, 28
    T16_DOT4_4         v11, 24, 32
    v_cvt_f32_i32      v10, v10
    v_cvt_f32_i32      v11, v11
    v_mul_f32          v12, v50, v36
    v_mul_f32          v13, v51, v38
    v_fmac_f32         v\c, v12, v10
    v_fmac_f32         v\c, v13, v11
.endm
