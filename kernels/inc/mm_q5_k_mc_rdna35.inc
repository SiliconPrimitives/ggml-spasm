; Template for RDNA 3.5 (gfx1150) 32x16 INT8 WMMA MUL_MAT Q5_K[_T16] x Q8_1 -> F32
; Caller defines: .set MC_T16, 0 (plain) or 1 (T16 repacked)

.ifndef MC_T16
    .error "mm_q5_k_mc_rdna35.inc: caller must define MC_T16 (0 or 1)"
.endif
.include "mm_mc_rdna35_common.inc"

.set MC_OFF_MUL, (MC_T16 ? 16 : 1)
.set MC_SB_BYTES, (176 * MC_OFF_MUL)

.arch gfx1150
.wg_dims 3
.lds 2048

    MC16_PROLOGUE sb_bytes=MC_SB_BYTES, is_t16=MC_T16, has_lut=0, s44_early=0
    s_mov_b32          s44, 0x0f0f0f0f
    s_mov_b32          s45, 0x01010101
    MC16_DISPATCH

.macro Q5K_UNPACK_WMMA qbase, hbase, xbase, is_hi, hshift, acc
    .for _k, 0, 4
        .if \is_hi
    v_lshrrev_b32      v$(52+_k), 4, v$(\qbase+_k)
    v_and_b32          v$(52+_k), s44, v$(52+_k)
        .else
    v_and_b32          v$(52+_k), s44, v$(\qbase+_k)
        .endif
        .if \hshift == 0
    v_and_b32          v88, s45, v$(\hbase+_k)
        .else
    v_lshrrev_b32      v88, $(\hshift), v$(\hbase+_k)
    v_and_b32          v88, s45, v88
        .endif
    v_lshl_or_b32      v$(52+_k), v88, 4, v$(52+_k)
    .endr
    v_wmma_i32_16x16x16_i8 v[56:63], v[$(\xbase):$(\xbase+3)], v[52:55], \acc
.endm

.macro Q5K_EXTRACT_SC_MIN_LO idx
    v_bfe_u32          v78, v25, $(\idx*8), 6
    v_bfe_u32          v79, v26, $(\idx*8), 6
    v_cvt_f32_u32      v78, v78
    v_cvt_f32_u32      v79, v79
.endm

.macro Q5K_MC16_LOOP nv_regs, is_fast, lbl, is_last
\lbl:
    global_load_b128   v[24:27], v74, s[16:17], offset:0
    global_load_b128   v[92:95], v74, s[16:17], offset:$(16*MC_OFF_MUL)
    global_load_b128   v[96:99], v74, s[16:17], offset:$(32*MC_OFF_MUL)
    global_load_b128   v[28:31], v74, s[16:17], offset:$(48*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(64*MC_OFF_MUL)
    MC16_LOAD_DS \nv_regs
    MC16_LOAD_X 44, 0, \is_fast
    MC16_LOAD_X 80, 32, \is_fast
    MC16_ZERO_SUBACC \nv_regs, 1
    s_waitcnt          vmcnt(2)
    MC16_PRECOMPUTE_DS_SUM \nv_regs

.rfor _it, ctr=s42, limit=2, step=1, unroll=1
.rinit
    s_mov_b64          s[64:65], s[48:49]
    s_mov_b64          s[66:67], s[52:53]
    s_mov_b64          s[68:69], s[56:57]
    s_mov_b64          s[70:71], s[60:61]
.rbody
    ; Group even (0 or 2): _qb=28, _nb=36
    Q5K_UNPACK_WMMA 28, 92, 44, 0, 0, 0
    Q5K_UNPACK_WMMA 32, 96, 48, 0, 0, v[56:63]
    global_load_b128   v[36:39], v74, s[16:17], offset:$(80*MC_OFF_MUL)
    global_load_b128   v[40:43], v74, s[16:17], offset:$(96*MC_OFF_MUL)
    MC16_LOAD_X 44, 64, \is_fast
    Q5K_EXTRACT_SC_MIN_LO 0
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 64, 68, 0, 56, 1

    s_waitcnt          vmcnt(4)
    Q5K_UNPACK_WMMA 28, 92, 80, 1, 1, 0
    Q5K_UNPACK_WMMA 32, 96, 84, 1, 1, v[56:63]
    MC16_LOAD_X 80, 96, \is_fast
    Q5K_EXTRACT_SC_MIN_LO 1
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 66, 70, 0, 56, 1

    ; Group odd (1 or 3): _qb=36, _nb=28
    s_waitcnt          vmcnt(2)
    Q5K_UNPACK_WMMA 36, 92, 44, 0, 2, 0
    Q5K_UNPACK_WMMA 40, 96, 48, 0, 2, v[56:63]
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf0
    global_load_b128   v[28:31], v74, s[16:17], offset:$(112*MC_OFF_MUL)
    global_load_b128   v[32:35], v74, s[16:17], offset:$(128*MC_OFF_MUL)
    MC16_LOAD_X 44, 128, \is_fast
\lbl()_nopf0:
    Q5K_EXTRACT_SC_MIN_LO 2
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 64, 68, 1, 56, 1

    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_wait0
    s_waitcnt          vmcnt(4)
    s_branch           \lbl()_wait_dn
\lbl()_wait0:
    s_waitcnt          vmcnt(0)
\lbl()_wait_dn:
    Q5K_UNPACK_WMMA 36, 92, 80, 1, 3, 0
    Q5K_UNPACK_WMMA 40, 96, 84, 1, 3, v[56:63]
    s_cmp_eq_u32       s42, 0
    s_cbranch_scc0     \lbl()_nopf1
    MC16_LOAD_X 80, 160, \is_fast
\lbl()_nopf1:
    Q5K_EXTRACT_SC_MIN_LO 3
    MC16_CVT_SCALE \nv_regs, 56, v_dual_mul_f32
    MC16_ACCUM_PERMLANE_DYN \nv_regs, 66, 70, 1, 56, 1
.rstep
    s_add_u32          s16, s16, $(64*MC_OFF_MUL)
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 128
    s_addc_u32         s19, s19, 0
    s_mov_b64          s[64:65], s[50:51]
    s_mov_b64          s[66:67], s[54:55]
    s_mov_b64          s[68:69], s[58:59]
    s_mov_b64          s[70:71], s[62:63]
    MC16_REPACK_K4_SCALES_HI
    .for _qh, 0, 8
    v_lshrrev_b32      v$(92+_qh), 4, v$(92+_qh)
    .endr
    s_waitcnt          vmcnt(2)
.endrfor

    MC16_FINALIZE_SB \nv_regs, v24, 1
    s_add_u32          s41, s41, 2
    s_add_u32          s16, s16, $(2*MC_SB_BYTES - 64*MC_OFF_MUL)
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 384
    s_addc_u32         s19, s19, 0
    s_add_u32          s20, s20, 128
    s_addc_u32         s21, s21, 0
    s_cmp_lt_u32       s41, s40
    s_cbranch_scc1     \lbl
    .if \is_last == 0
    s_branch           k_loop_done
    .endif
.endm

    Q5K_MC16_LOOP 8, 0, k_loop_16,  0
    Q5K_MC16_LOOP 8, 1, k_loop_16f, 0
    Q5K_MC16_LOOP 4, 0, k_loop_8,   0
    Q5K_MC16_LOOP 2, 0, k_loop_4,   1
    MC16_EPILOGUE 0
