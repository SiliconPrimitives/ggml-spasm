; Parameterized template for mul_mat_iq4_xs_q8_1_v8.spasm (MM_T16=0) and mul_mat_iq4_xs_t16_q8_1_v8.spasm (MM_T16=1)
; 256 threads (16 rows/WG), 10752 B LDS: [0..8191] swizzled Q8_1 qs, [8192..10239] Q8_1 ds, [10240..10751] 512B IQ4 LUT.
; Unpacks Row 0 + Row 1 IQ4_XS weights ONCE via LDS LUT, then streams 1..8 cols of X with double-buffered LDS loads.
; Requires K >= 256 and K % 256 == 0.
; Launch: grid = (((M + 15) / 16) * 256, (N + 7) / 8, ne12), wg = (256, 1, 1)

.ifndef MM_T16
    .error "mm_iq4_xs_q8_1_v8.inc: caller must define MM_T16 (0 or 1)"
.endif

.arch gfx1201
.wg_dims 3
.lds 10752

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU

    ; 1-store 512B 2-nibble IQ4 LUT init at LDS [10240..10751] (256 threads -> 256 u16 entries)
    v_mov_b32          v10, 0xbfad9881
    v_mov_b32          v11, 0xf6eaddcf
    v_mov_b32          v12, 0x26190d01
    v_mov_b32          v13, 0x71594535
    v_mov_b32          v14, 0x00008000
    s_mov_b32          s36, 0x00000707
    s_mov_b32          s37, 0x00000808
    v_and_b32          v16, 15, v0
    v_lshrrev_b32      v17, 4, v0
    v_lshl_or_b32      v16, v17, 8, v16
    v_and_b32          v17, s36, v16
    v_perm_b32         v18, v11, v10, v17
    v_perm_b32         v19, v13, v12, v17
    v_and_b32          v17, s37, v16
    v_perm_b32         v17, 0, v14, v17
    v_bfi_b32          v18, v17, v19, v18
    v_lshlrev_b32      v16, 1, v0
    ds_store_b16       v16, v18 offset:10240
    s_wait_kmcnt       0

    v_mov_b32          v60, v0
    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s14, v1
    v_and_b32          v0, 31, v0

    s_and_b32          s11, ttmp7, 0xffff
    s_lshl_b32         s11, s11, 3
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done
    s_sub_co_u32       s50, s31, s11
    s_min_u32          s50, s50, 8         ; n_cols_tile (1..8)

    s_lshl_b32         s4, ttmp9, 3
    s_add_co_u32       s4, s4, s14
    s_lshl_b32         s4, s4, 1
    s_sub_co_u32       s5, s30, s4
    s_cmp_lt_u32       s4, s30
    s_cselect_b32      s49, s5, 0
    s_sub_co_u32       s15, s30, 1
    s_min_u32          s4, s4, s15

    s_lshr_b32         s12, ttmp7, 16      ; head
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s12
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s13, v4
head_a_done:

    .if MM_T16
    s_lshl_b32         s6, ttmp9, 4
    v_mov_b32          v3, s6
    .else
    v_mov_b32          v3, s4
    .endif
    v_mul_lo_u32       v4, v3, s25
    v_mul_hi_u32       v5, v3, s25
    .if MM_T16
    v_readfirstlane_b32 s6, v4
    v_readfirstlane_b32 s7, v5
    s_add_co_u32       s16, s16, s6
    s_add_co_ci_u32    s17, s17, s7
    .else
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s16, s16, s14
    s_add_co_ci_u32    s17, s17, s15
    .endif
    v_mov_b32          v3, s13
    v_mul_lo_u32       v4, v3, s26
    v_mul_hi_u32       v5, v3, s26
    .if MM_T16
    v_readfirstlane_b32 s6, v4
    v_readfirstlane_b32 s7, v5
    s_add_co_u32       s16, s16, s6
    s_add_co_ci_u32    s17, s17, s7
    .else
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s16, s16, s14
    s_add_co_ci_u32    s17, s17, s15

    s_cmp_ge_u32       s49, 2
    s_cselect_b32      s14, s25, 0
    s_add_co_u32       s6, s16, s14
    s_add_co_ci_u32    s7, s17, 0
    .endif

    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s31
    v_readfirstlane_b32 s8, v4
    s_add_co_u32       s8, s8, s11
    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s24
    v_mul_hi_u32       v5, v3, s24
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s18, s18, s14
    s_add_co_ci_u32    s19, s19, s15
    s_lshr_b32         s9, s24, 2
    v_mul_lo_u32       v4, v3, s9
    v_mul_hi_u32       v5, v3, s9
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s20, s20, s14
    s_add_co_ci_u32    s21, s21, s15

    v_mov_b32          v3, s11
    v_mul_lo_u32       v4, v3, s27
    v_mul_hi_u32       v5, v3, s27
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s22, s22, s14
    s_add_co_ci_u32    s23, s23, s15
    v_mov_b32          v3, s12
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_co_u32       s22, s22, s14
    s_add_co_ci_u32    s23, s23, s15
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s22, s22, s14
    s_add_co_ci_u32    s23, s23, 0

    v_lshrrev_b32      v61, 6, v60
    v_readfirstlane_b32 s52, v61           ; wave_q (0..3)
    s_cmp_lt_u32       s52, s50
    s_cselect_b32      s14, s52, 0
    s_mul_i32          s14, s14, s24
    s_add_co_u32       s44, s18, s14
    s_add_co_ci_u32    s45, s19, 0
    s_lshl_b32         s53, s24, 2         ; 4 * K
    v_and_b32          v6, 63, v60
    v_lshlrev_b32      v6, 4, v6           ; (tid & 63) * 16
    s_lshl_b32         s54, s52, 10        ; wave_q * 1024
    v_and_b32          v61, 128, v6
    v_lshrrev_b32      v61, 2, v61
    v_xor_b32          v61, v6, v61
    v_add_nc_u32       v77, s54, v61       ; swizzled lds_qs_st_off

    v_lshrrev_b32      v61, 5, v60
    v_readfirstlane_b32 s56, v61           ; wave_id (0..7)
    s_lshl_b32         s55, s56, 9
    s_add_co_u32       s55, s55, 8192
    v_lshlrev_b32      v61, 4, v0
    v_add_nc_u32       v78, s55, v61       ; lds_ds_st_off
    v_lshrrev_b32      v61, 4, v60
    s_sub_co_u32       s14, s50, 1
    v_min_u32          v61, s14, v61
    v_mul_lo_u32       v61, v61, s9
    v_and_b32          v62, 15, v60
    v_lshlrev_b32      v62, 4, v62
    v_add_nc_u32       v7, v61, v62        ; coop_ds_global_off

    v_lshrrev_b32      v1, 3, v0           ; sb (0..3)
    v_and_b32          v2, 7, v0           ; sub (0..7)
    v_mul_lo_u32       v1, v1, $(MM_T16 ? 2176 : 136)
    v_lshlrev_b32      v79, 2, v2          ; v79 = sub * 4 (scales_l shift)
    v_lshlrev_b32      v80, 1, v2
    v_add_nc_u32       v80, 16, v80        ; v80 = 16 + sub * 2 (scales_h shift)
    .if MM_T16
    v_lshlrev_b32      v2, 8, v2
    v_add_nc_u32       v2, 128, v2
    v_add_nc_u32       v2, v1, v2
    s_lshl_b32         s6, s56, 4
    v_add_nc_u32       v1, s6, v1
    s_lshl_b32         s6, s56, 5
    v_add_nc_u32       v2, s6, v2
    .else
    v_lshlrev_b32      v2, 4, v2
    v_add_nc_u32       v2, 8, v2
    v_add_nc_u32       v2, v1, v2
    .endif
    v_lshlrev_b32      v62, 5, v0
    v_and_b32          v61, 128, v62
    v_lshrrev_b32      v61, 2, v61
    v_xor_b32          v3, v62, v61
    v_lshlrev_b32      v4, 3, v0
    v_add_nc_u32       v4, 8192, v4

    s_mov_b32          s37, 0x000001fe
    s_mov_b32          s38, 0x05010400
    s_mov_b32          s39, 0x05040100
    s_mov_b32          s48, 0x07060302
    s_add_co_u32       s33, s24, 1023
    s_lshr_b32         s33, s33, 10
    s_and_b32          s57, s24, 1023

    .for _r, 8, 24
    v_mov_b32          v$(_r), 0
    .endr
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

k_loop:
    s_cmp_eq_u32       s33, 1
    s_cbranch_scc0     k_loop_full
    s_cmp_lg_u32       s57, 0
    s_cbranch_scc1     k_loop_tail
k_loop_full:
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     skip_q0
    global_load_b128   v[40:43], v6, s[44:45] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
skip_q0:
    s_add_co_u32       s46, s44, s53
    s_add_co_ci_u32    s47, s45, 0
    s_add_co_u32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     skip_q4
    global_load_b128   v[48:51], v6, s[46:47] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
skip_q4:
    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     skip_ds_ld
    global_load_b128   v[44:47], v7, s[20:21] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
skip_ds_ld:
    .if MM_T16
    global_load_b64    v[24:25], v1, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[28:31], v2, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b64    v[32:33], v1, s[16:17] offset:8  scope:SCOPE_CU
    global_load_b128   v[36:39], v2, s[16:17] offset:16 scope:SCOPE_CU
    .else
    global_load_b64    v[24:25], v1, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[28:31], v2, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b64    v[32:33], v1, s[6:7]   offset:0 scope:SCOPE_CU
    global_load_b128   v[36:39], v2, s[6:7]   offset:0 scope:SCOPE_CU
    .endif
    s_wait_loadcnt     4
k_loop_store_lds:
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     skip_sq0
    ds_store_b128      v77, v[40:43] offset:0
skip_sq0:
    s_add_co_u32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     skip_sq4
    ds_store_b128      v77, v[48:51] offset:4096
skip_sq4:
    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     skip_ds_st
    ds_store_b128      v78, v[44:47] offset:0
skip_ds_st:
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_wait_loadcnt     0

    ; Unpack Row 0 (hdr v[24:25], qs v[28:31] -> lo v[52:55], hi v[28:31])
    ; and Row 1 (hdr v[32:33], qs v[36:39] -> lo v[56:59], hi v[36:39]) via 512B LDS LUT
    .for _row, 0, 2
        .set _hdr, (24 + _row * 8)
        .set _qbase, (28 + _row * 8)
        .set _lbase, (52 + _row * 4)
    v_bfe_u32          v60, v$(_hdr + 1), v79, 4
    v_bfe_u32          v61, v$(_hdr),     v80, 2
    v_lshl_or_b32      v60, v61, 4, v60
    v_add_nc_u32       v60, -32, v60
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_f16_e32  v61, v$(_hdr)
    v_mul_f32          v$(_hdr), v60, v61
        .for _w, 0, 4
    v_lshlrev_b32      v60, 1, v$(_qbase + _w)
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v$(_qbase + _w)
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v$(_qbase + _w)
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v$(_qbase + _w)
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v$(_lbase + _w), v61, v60, s39
    v_perm_b32         v$(_qbase + _w), v61, v60, s48
        .endr
    .endr

    ; Kick off Col 0 LDS read into Bank A (v[40:47], v48)
    ds_load_b128       v[40:43], v3 offset:0
    ds_load_b128       v[44:47], v3 offset:16
    ds_load_b32        v48,      v4 offset:0

    ; Stream Col 0..7 with double-buffered Bank A (v[40:48]) / Bank B (v[64:72]) LDS reads
    .for _c, 0, 8
        .set _xb,  ((_c % 2) == 0 ? 40 : 64)
        .set _db,  ((_c % 2) == 0 ? 48 : 72)
        .set _pxb, ((_c % 2) == 0 ? 64 : 40)
        .set _pdb, ((_c % 2) == 0 ? 72 : 48)
        .if _c < 7
    s_cmp_gt_u32       s50, $(_c + 1)
    s_cbranch_scc0     c$(_c)_no_pf
    ds_load_b128       v[$(_pxb):$(_pxb + 3)],     v3 offset:$((_c + 1) * 1024)
    ds_load_b128       v[$(_pxb + 4):$(_pxb + 7)], v3 offset:$((_c + 1) * 1024 + 16)
    ds_load_b32        v$(_pdb),                   v4 offset:$((_c + 1) * 256)
    s_wait_dscnt       3
    s_branch           c$(_c)_comp
c$(_c)_no_pf:
    s_wait_dscnt       0
c$(_c)_comp:
        .else
    s_wait_dscnt       0
        .endif
        .for _w, 0, 4
            .if _w == 0
    v_dot4_i32_i8      v60, v52, v$(_xb), 0
    v_dot4_i32_i8      v61, v56, v$(_xb), 0
            .else
    v_dot4_i32_i8      v60, v$(52 + _w), v$(_xb + _w), v60
    v_dot4_i32_i8      v61, v$(56 + _w), v$(_xb + _w), v61
            .endif
    v_dot4_i32_i8      v60, v$(28 + _w), v$(_xb + 4 + _w), v60
    v_dot4_i32_i8      v61, v$(36 + _w), v$(_xb + 4 + _w), v61
        .endr
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v$(8 + 2 * _c), v60, v$(_db), v$(8 + 2 * _c)
    v_fma_f32          v$(9 + 2 * _c), v61, v$(_db), v$(9 + 2 * _c)
        .if _c < 7
    s_cmp_gt_u32       s50, $(_c + 1)
    s_cbranch_scc0     k_next
        .endif
    .endr

k_next:
    s_add_co_u32       s16, s16, $(MM_T16 ? 8704 : 544)
    s_add_co_ci_u32    s17, s17, 0
    .if !MM_T16
    s_add_co_u32       s6,  s6,  544
    s_add_co_ci_u32    s7,  s7,  0
    .endif
    s_add_co_u32       s44, s44, 1024
    s_add_co_ci_u32    s45, s45, 0
    s_add_co_u32       s20, s20, 256
    s_add_co_ci_u32    s21, s21, 0
    s_sub_co_u32       s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc0     reduce
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_branch           k_loop

reduce:
    s_cmp_eq_u32       s49, 0
    s_cbranch_scc1     done
    s_mov_b32          s40, 0x76543210
    s_mov_b32          s41, 0xfedcba98
    .for _c, 0, 8
        .if _c > 0
    s_cmp_gt_u32       s50, $(_c)
    s_cbranch_scc0     red_done
        .endif
        .set _r0, (8 + 2 * _c)
        .set _r1, (9 + 2 * _c)
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) quad_perm:[1,0,3,2]
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) quad_perm:[2,3,0,1]
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) row_xmask:4
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) row_xmask:4
    v_add_f32_dpp      v$(_r0), v$(_r0), v$(_r0) row_xmask:8
    v_add_f32_dpp      v$(_r1), v$(_r1), v$(_r1) row_xmask:8
    v_permlanex16_b32  v60, v$(_r0), s40, s41
    v_permlanex16_b32  v61, v$(_r1), s40, s41
    v_add_f32          v$(_r0), v$(_r0), v60
    v_add_f32          v$(_r1), v$(_r1), v61
    .endr
red_done:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v60, 0
    .for _c, 0, 8
        .if _c > 0
    s_cmp_gt_u32       s50, $(_c)
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
        .endif
    global_store_b32   v60, v$(8 + 2 * _c), s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_$(_c)
    global_store_b32   v60, v$(9 + 2 * _c), s[22:23] offset:4 scope:SCOPE_CU
st_next_$(_c):
    .endr
done:
    s_endpgm

k_loop_tail:
    .irp _zr, 40, 41, 42, 43, 48, 49, 50, 51, 44, 45, 46, 47, 24, 25, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39
    v_mov_b32          v\_zr, 0
    .endr
    v_cmp_gt_u32       vcc_lo, s57, v6
    s_and_saveexec_b32 s58, vcc_lo
    s_cbranch_execz    tail_qs_done
    s_cmp_lt_u32       s52, s50
    s_cbranch_scc0     tail_skip_q0
    global_load_b128   v[40:43], v6, s[44:45] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
tail_skip_q0:
    s_add_co_u32       s46, s44, s53
    s_add_co_ci_u32    s47, s45, 0
    s_add_co_u32       s14, s52, 4
    s_cmp_lt_u32       s14, s50
    s_cbranch_scc0     tail_qs_done
    global_load_b128   v[48:51], v6, s[46:47] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
tail_qs_done:
    s_mov_b32          exec_lo, s58
    s_cmp_lt_u32       s56, 4
    s_cbranch_scc0     tail_ds_done
    s_lshr_b32         s59, s57, 6
    v_and_b32          v60, 15, v0
    v_cmp_gt_u32       vcc_lo, s59, v60
    s_and_saveexec_b32 s58, vcc_lo
    global_load_b128   v[44:47], v7, s[20:21] offset:0 th:TH_LOAD_HT scope:SCOPE_CU
    s_mov_b32          exec_lo, s58
tail_ds_done:
    s_lshr_b32         s59, s57, 5
    v_cmp_gt_u32       vcc_lo, s59, v0
    s_and_saveexec_b32 s58, vcc_lo
    .if MM_T16
    global_load_b64    v[24:25], v1, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[28:31], v2, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b64    v[32:33], v1, s[16:17] offset:8  scope:SCOPE_CU
    global_load_b128   v[36:39], v2, s[16:17] offset:16 scope:SCOPE_CU
    .else
    global_load_b64    v[24:25], v1, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[28:31], v2, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b64    v[32:33], v1, s[6:7]   offset:0 scope:SCOPE_CU
    global_load_b128   v[36:39], v2, s[6:7]   offset:0 scope:SCOPE_CU
    .endif
    s_mov_b32          exec_lo, s58
    s_wait_loadcnt     0
    s_branch           k_loop_store_lds
