; Quantization trait: Q4_K (256-elem superblock, 144 B raw, 8x32 subblocks with scales + mins)
.once

.set Q_SB_RAW_BYTES, 144
.set Q_HAS_MIN,      1
.set Q_HAS_LUT,      0
.set Q_LDS_BASE,     0
.set Q_LDS_BYTES,    2048
.set Q_ACCUM_SRC,    56
.set Q_HI_WAIT,      4
.set Q_A_HALF_STEP,  (64 * MC_OFF_MUL)
.set Q_D_REG,        24

.macro Q_ALLOC_AND_INIT
    .salloc q_m0f, 1
    s_mov_b32          s$(q_m0f), 0x0f0f0f0f
.endm

.macro Q_LOAD_SUPERBLOCK
    global_load_b128   v[24:27], v74, s[16:17], offset:0
    global_load_b128   v[28:31], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(32*MC_OFF_MUL)
.endm

.macro _Q4K_UNPACK_LO qbase, xbase, acc
    .for _k, 0, 4
    v_and_b32          v$(52+_k), s$(q_m0f), v$(\qbase+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro _Q4K_UNPACK_HI qbase, xbase, acc
    .for _k, 0, 4
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s$(q_m0f), v$(52+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro _Q4K_SCALE idx
    v_bfe_u32          v78, v25, $(\idx*8), 6
    v_bfe_u32          v79, v26, $(\idx*8), 6
    v_cvt_f32_u32      v78, v78
    v_cvt_f32_u32      v79, v79
.endm

; Process 32 elements (half=0 lo nibbles, half=1 hi nibbles) for group grp (0 or 1).
; Includes interleaved A+X prefetch so latency hiding matches hand-scheduled code.
.macro Q_PROCESS_HALF half, grp, nv_regs, is_fast, lbl
    .set _qb, (\grp == 0 ? 28 : 36)
    .set _nb, (\grp == 0 ? 36 : 28)
    .set _xoff, (\grp * 64 + \half * 32 + 64)
    .set _aoff, ((48 + \grp * 32) * MC_OFF_MUL)
    .if \half == 0
    _Q4K_UNPACK_LO _qb, 44, 0
    _Q4K_UNPACK_LO (_qb+4), 48, v[56:63]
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
    _Q4K_UNPACK_HI _qb, 80, 0
    _Q4K_UNPACK_HI (_qb+4), 84, v[56:63]
        .if \grp == 0
    MC16_LOAD_X 80, _xoff, \is_fast
        .else
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, _xoff, \is_fast
\lbl()_nopf1:
        .endif
    .endif
    _Q4K_SCALE (\grp * 2 + \half)
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
.endm

.macro Q_HALF_STEP
    MC16_REPACK_K4_SCALES_HI s$(q_m0f)
.endm
