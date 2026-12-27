; Template for RDNA 4 (gfx1201) Double-Buffered 64x64x32 WMMA MUL_MAT F16 / BF16 x F32 -> F32
; Caller defines:
;   .set MM4_IS_BF16, 0 (F16) | 1 (BF16)

.ifndef MM4_IS_BF16
    .error "mm_f16_bf16_wmma64_rdna4.inc: caller must define MM4_IS_BF16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.arch gfx1201
.wg_dims 3
.lds 20480

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    .if MM4_IS_BF16
    s_mov_b32          s32, 0x07060302
    .endif

    s_lshl_b32         s4, ttmp9, 6
    s_and_b32          s5, ttmp7, 0xffff
    s_lshl_b32         s5, s5, 6
    s_lshr_b32         s13, ttmp7, 16

    s_mov_b32          s14, s13
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v1, s13
    v_mul_hi_u32       v2, v1, s29
    v_readfirstlane_b32 s14, v2
head_a_done:

    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s8, v1
    s_and_b32          s6, s8, 1
    s_lshl_b32         s6, s6, 5
    s_lshr_b32         s7, s8, 1
    s_lshl_b32         s7, s7, 5

    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s23
    v_mul_hi_u32       v3, v1, s23
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9

    v_mov_b32          v1, s14
    v_mul_lo_u32       v2, v1, s24
    v_mul_hi_u32       v3, v1, s24
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9

    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s25
    v_mul_hi_u32       v3, v1, s25
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s18, s18, s8
    s_add_co_ci_u32    s19, s19, s9

    v_mov_b32          v1, s13
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s18, s18, s8
    s_add_co_ci_u32    s19, s19, s9

    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s20, s20, s8
    s_add_co_ci_u32    s21, s21, s9

    v_mov_b32          v1, s13
    v_mul_lo_u32       v2, v1, s28
    v_mul_hi_u32       v3, v1, s28
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s20, s20, s8
    s_add_co_ci_u32    s21, s21, s9

    s_lshl_b32         s8, s4, 2
    s_lshr_b32         s9, s4, 30
    s_add_co_u32       s20, s20, s8
    s_add_co_ci_u32    s21, s21, s9

    v_lshrrev_b32      v1, 1, v0
    v_and_b32          v2, 1, v0

    s_sub_co_u32       s8, s30, 1
    s_sub_co_u32       s8, s8, s4
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1
    v_mul_lo_u32       v10, v3, s23
    v_lshlrev_b32      v4, 5, v2
    v_add_nc_u32       v10, v10, v4

    s_sub_co_u32       s8, s31, 1
    s_sub_co_u32       s8, s8, s5
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1
    v_mul_lo_u32       v12, v3, s25
    v_lshlrev_b32      v4, 6, v2
    v_add_nc_u32       v12, v12, v4

    v_mul_lo_u32       v13, v1, 80
    v_lshlrev_b32      v4, 5, v2
    v_add_nc_u32       v13, v13, v4

    v_and_b32          v1, 15, v0
    v_and_b32          v2, 16, v0
    v_add_nc_u32       v3, s6, v1
    v_mul_lo_u32       v14, v3, 80
    v_add_nc_u32       v14, v14, v2

    v_add_nc_u32       v3, s7, v1
    v_mul_lo_u32       v15, v3, 80
    v_add_nc_u32       v15, v15, v2
    v_add_nc_u32       v15, 5120, v15

    MM4_64_ZERO_ACC

.macro F16_64_LOAD_AB
    global_load_b128   v[2:5],   v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[6:9],   v10, s[16:17] offset:16 scope:SCOPE_CU
    global_load_b128   v[64:67], v12, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[68:71], v12, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[72:75], v12, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[76:79], v12, s[18:19] offset:48 scope:SCOPE_CU
.endm

.macro F16_64_STORE_AB buf
    .set _bo, (\buf * 10240)
    s_wait_loadcnt     4
    ds_store_b128      v13, v[2:5] offset:_bo
    ds_store_b128      v13, v[6:9] offset:$(_bo + 16)

    s_wait_loadcnt     0
    .if MM4_IS_BF16
        .for _h, 0, 2
            .for _p, 0, 4
    v_add_nc_u32       v$(64 + _h*8 + _p*2),     0x7fff, v$(64 + _h*8 + _p*2)
    v_add_nc_u32       v$(64 + _h*8 + _p*2 + 1), 0x7fff, v$(64 + _h*8 + _p*2 + 1)
    v_perm_b32         v$(6 + _p), v$(64 + _h*8 + _p*2 + 1), v$(64 + _h*8 + _p*2), s32
            .endr
    ds_store_b128      v13, v[6:9] offset:$(_bo + 5120 + _h*16)
        .endr
    .else
    MM4_64_PACK_STORE_B src_base=64, lds_off=$(_bo + 5120)
    .endif

    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
.endm

    F16_64_LOAD_AB
    F16_64_STORE_AB 0

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, 64
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    .for _st, 0, 2
    F16_64_LOAD_AB
    MM4_64_WMMA_BODY lds_off=$(_st * 10240), is_bf16=MM4_IS_BF16
    F16_64_STORE_AB $(1 - _st)

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf$(1 - _st)

    s_add_co_u32       s16, s16, 64
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    .endr
    s_branch           pipe_loop

tail_buf0:
    MM4_64_WMMA_BODY lds_off=0, is_bf16=MM4_IS_BF16
    s_branch           epilogue

tail_buf1:
    MM4_64_WMMA_BODY lds_off=10240, is_bf16=MM4_IS_BF16

epilogue:
    v_and_b32          v2, 15, v0
    v_and_b32          v3, 16, v0
    v_lshrrev_b32      v3, 1, v3

    v_add_nc_u32       v4, s7, v2
    v_mul_lo_u32       v1, v4, s27
    v_add_nc_u32       v5, s6, v3
    v_lshlrev_b32      v6, 2, v5
    v_add_nc_u32       v1, v1, v6

    s_add_co_u32       s8, s4, 64
    s_cmp_lt_u32       s30, s8
    s_cbranch_scc1     epilogue_tail
    s_add_co_u32       s9, s5, 64
    s_cmp_lt_u32       s31, s9
    s_cbranch_scc1     epilogue_tail

    global_store_b128  v1, v[32:35], s[20:21] offset:0  scope:SCOPE_CU
    global_store_b128  v1, v[36:39], s[20:21] offset:16 scope:SCOPE_CU
    global_store_b128  v1, v[48:51], s[20:21] offset:64 scope:SCOPE_CU
    global_store_b128  v1, v[52:55], s[20:21] offset:80 scope:SCOPE_CU

    s_lshl_b32         s8, s27, 4
    v_add_nc_u32       v1, s8, v1

    global_store_b128  v1, v[40:43], s[20:21] offset:0  scope:SCOPE_CU
    global_store_b128  v1, v[44:47], s[20:21] offset:16 scope:SCOPE_CU
    global_store_b128  v1, v[56:59], s[20:21] offset:64 scope:SCOPE_CU
    global_store_b128  v1, v[60:63], s[20:21] offset:80 scope:SCOPE_CU

    s_wait_storecnt    0
    s_endpgm

epilogue_tail:
    v_add_nc_u32       v2, s5, v4
    v_add_nc_u32       v3, s4, v5

    .for _c, 0, 2
        .if _c == 1
    v_add_nc_u32       v2, 16, v2
    s_lshl_b32         s8, s27, 4
    v_add_nc_u32       v1, s8, v1
        .endif
    v_cmp_gt_u32       vcc_lo, s31, v2
    s_and_saveexec_b32 s10, vcc_lo
        .for _h, 0, 2
            .for _i, 0, 8
                .if _i == 0
                    .if _h == 0
    v_mov_b32          v6, v3
                    .else
    v_add_nc_u32       v6, 16, v3
                    .endif
                .endif
    v_cmp_gt_u32       vcc_lo, s30, v6
    s_and_saveexec_b32 s11, vcc_lo
    global_store_b32   v1, v$(32 + _h*16 + _c*8 + _i), s[20:21] offset:$(_h*64 + _i*4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s11
                .if _i < 7
    v_add_nc_u32       v6, 1, v6
                .endif
            .endr
        .endr
    s_mov_b32          exec_lo, s10
    .endr

    s_wait_storecnt    0
    s_endpgm
