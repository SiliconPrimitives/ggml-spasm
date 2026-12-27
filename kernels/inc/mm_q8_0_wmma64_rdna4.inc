; Parameterized template for mul_mat_q8_0_wmma.spasm (MM4_T16=0) and mul_mat_q8_0_t16_wmma.spasm (MM4_T16=1)
; Tile: BM=64, BN=64, BK=32 (exact Q8_0 block size). 4 Wave32s (wg_x=128), 2x2 waves, 20 KiB double-buffered LDS.
; Launch: grid = (((M + 63) / 64) * 128, (N + 63) / 64, ne12), wg = (128, 1, 1)

.ifndef MM4_T16
    .error "mm_q8_0_wmma64_rdna4.inc: caller must define MM4_T16 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.set Q80_64_STRIDE, (MM4_T16 ? 544 : 34)

.macro Q80_64_LOAD_AB
    global_load_u16    v1, v10, s[16:17] scope:SCOPE_CU
    global_load_b128   v[2:5], v11, s[16:17] scope:SCOPE_CU
    global_load_b128   v[64:67], v12, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[68:71], v12, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[72:75], v12, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[76:79], v12, s[18:19] offset:48 scope:SCOPE_CU
.endm

.macro Q80_64_UNPACK_AB lds_off=0
    s_wait_loadcnt     4
    v_pack_b32_f16     v1, v1, v1
    .for _w, 0, 4
        .set _d0, (6 + (_w % 2) * 2)
    v_xor_b32          v$(2 + _w), 0x80808080, v$(2 + _w)
    v_perm_b32         v$(_d0),     s50, v$(2 + _w), s51
    v_perm_b32         v$(_d0 + 1), s50, v$(2 + _w), s52
    v_pk_add_f16       v$(_d0),     v$(_d0),     s53
    v_pk_add_f16       v$(_d0 + 1), v$(_d0 + 1), s53
    v_pk_mul_f16       v$(_d0),     v$(_d0),     v1
    v_pk_mul_f16       v$(_d0 + 1), v$(_d0 + 1), v1
        .if (_w % 2) == 1
    ds_store_b128      v13, v[6:9] offset:$(\lds_off + (_w / 2) * 16)
        .endif
    .endr
    s_wait_loadcnt     0
    MM4_64_PACK_STORE_B src_base=64, lds_off=$(\lds_off + 5120)
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
.endm

.arch gfx1201
.wg_dims 3
.lds 20480

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

    s_mov_b32          s50, 0x64646464
    s_mov_b32          s51, 0x04010400
    s_mov_b32          s52, 0x04030402
    s_mov_b32          s53, 0xe480e480     ; {-1152.0h, -1152.0h}

    s_lshl_b32         s4, ttmp9, 6        ; tile_m
    s_and_b32          s5, ttmp7, 0xffff
    s_lshl_b32         s5, s5, 6           ; tile_n
    s_lshr_b32         s13, ttmp7, 16      ; head

    s_mov_b32          s14, s13
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v1, s13
    v_mul_hi_u32       v2, v1, s29
    v_readfirstlane_b32 s14, v2
head_a_done:

    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s8, v1             ; wave_id (0..3)
    s_and_b32          s6, s8, 1
    s_lshl_b32         s6, s6, 5           ; wave_m (0 or 32)
    s_lshr_b32         s7, s8, 1
    s_lshl_b32         s7, s7, 5           ; wave_n (0 or 32)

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
    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_blk * 544
    v_lshrrev_b32      v4, 4, v3
    v_and_b32          v5, 15, v3
    v_mul_lo_u32       v10, v4, s8
    v_lshlrev_b32      v6, 4, v5
    v_lshlrev_b32      v4, 8, v2
    v_add_nc_u32       v6, v6, v4
    v_add_nc_u32       v6, 32, v6
    v_add_nc_u32       v11, v10, v6        ; a_qs_off (Q8_0_T16)
    v_lshlrev_b32      v5, 1, v5
    v_add_nc_u32       v10, v10, v5        ; a_d_off (Q8_0_T16)
    .else
    v_mul_lo_u32       v10, v3, s23        ; a_d_off
    v_lshlrev_b32      v4, 4, v2
    v_add_nc_u32       v4, 2, v4
    v_add_nc_u32       v11, v10, v4        ; a_qs_off
    .endif

    s_sub_co_u32       s8, s31, 1
    s_sub_co_u32       s8, s8, s5
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1
    v_mul_lo_u32       v12, v3, s25
    v_lshlrev_b32      v4, 6, v2
    v_add_nc_u32       v12, v12, v4        ; b_off

    v_mul_lo_u32       v13, v1, 80
    v_lshlrev_b32      v4, 5, v2
    v_add_nc_u32       v13, v13, v4        ; lds_st_off

    v_and_b32          v1, 15, v0
    v_and_b32          v2, 16, v0
    v_add_nc_u32       v3, s6, v1
    v_mul_lo_u32       v14, v3, 80
    v_add_nc_u32       v14, v14, v2        ; lds_a_rd_off

    v_add_nc_u32       v3, s7, v1
    v_mul_lo_u32       v15, v3, 80
    v_add_nc_u32       v15, v15, v2
    v_add_nc_u32       v15, 5120, v15      ; lds_b_rd_off

    MM4_64_ZERO_ACC

    ; Prologue: load & unpack block 0 into buf0
    Q80_64_LOAD_AB
    Q80_64_UNPACK_AB lds_off=0

    s_mov_b32          s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s16, s16, Q80_64_STRIDE
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0

pipe_loop:
    .for _st, 0, 2
    Q80_64_LOAD_AB
    MM4_64_WMMA_BODY lds_off=$(_st * 10240)
    Q80_64_UNPACK_AB lds_off=$((1 - _st) * 10240)

    s_add_co_u32       s12, s12, 1
    s_cmp_lt_u32       s12, s22
    s_cbranch_scc0     tail_buf$(1 - _st)

    s_add_co_u32       s16, s16, Q80_64_STRIDE
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    .endr
    s_branch           pipe_loop

tail_buf0:
    MM4_64_WMMA_BODY lds_off=0
    s_branch           epilogue

tail_buf1:
    MM4_64_WMMA_BODY lds_off=10240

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
            .if _h == 0
    v_mov_b32          v6, v3
            .else
    v_add_nc_u32       v6, 16, v3
            .endif
            .for _i, 0, 8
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
