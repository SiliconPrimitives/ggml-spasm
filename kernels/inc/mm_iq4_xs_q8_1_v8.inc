; Parameterized template for mul_mat_iq4_xs_q8_1_v8.spasm (MM_T16=0) and mul_mat_iq4_xs_t16_q8_1_v8.spasm (MM_T16=1)
; 256 threads (16 rows/WG), 10752 B LDS: [0..8191] swizzled Q8_1 qs, [8192..10239] Q8_1 ds, [10240..10751] 512B IQ4 LUT.
; Unpacks Row 0 + Row 1 IQ4_XS weights ONCE via LDS LUT, then streams 1..8 cols of X with double-buffered LDS loads.
; Requires K >= 256 and K % 256 == 0.
; Launch: grid = (((M + 15) / 16) * 256, (N + 7) / 8, ne12), wg = (256, 1, 1)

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

    ; Save tid in v60, wave_id = tid >> 5 (0..7), lane = tid & 31
    v_mov_b32          v60, v0
    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s14, v1
    v_and_b32          v0, 31, v0

    ; wgid_y -> col0 = wgid_y * 8
    s_and_b32          s11, ttmp7, 0xffff
    s_lshl_b32         s11, s11, 3
    s_cmp_ge_u32       s11, s31
    s_cbranch_scc1     done
    s_sub_co_u32       s50, s31, s11
    s_min_u32          s50, s50, 8         ; n_cols_tile (1..8)

    ; row0 = (wgid_x * 8 + wave_id) * 2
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
    ; ptr_a0 += (wgid_x * 16) * nb01 + head_a * nb02  (T16 tile base, shared by all 8 waves)
    s_lshl_b32         s6, ttmp9, 4
    v_mov_b32          v3, s6
    .else
    ; ptr_a0 += safe_row0 * nb01 + head_a * nb02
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
    ; Keep s14 = wave_id (0..7) intact! Note s6/s7 unused for ptr_a1 in T16.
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

    ; col_idx0 = head * N + col0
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

    ; ptr_c += col0 * nb1 + head * nb2 + safe_row0 * 4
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

    ; Cooperative X LDS load setup (identical to Q4_K)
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
    .if MM_T16
    v_mul_lo_u32       v1, v1, 2176        ; sb * 2176
    .else
    v_mul_lo_u32       v1, v1, 136         ; hdr_a_off = sb * 136
    .endif
    v_lshlrev_b32      v79, 2, v2          ; v79 = sub * 4 (scales_l shift)
    v_lshlrev_b32      v80, 1, v2
    v_add_nc_u32       v80, 16, v80        ; v80 = 16 + sub * 2 (scales_h shift)
    .if MM_T16
    v_lshlrev_b32      v2, 8, v2           ; sub * 256
    v_add_nc_u32       v2, 128, v2
    v_add_nc_u32       v2, v1, v2          ; sb*2176 + 128 + sub*256
    s_lshl_b32         s6, s56, 4          ; wave_id * 16 = r0 * 8
    v_add_nc_u32       v1, s6, v1          ; hdr_a_off for r0
    s_lshl_b32         s6, s56, 5          ; wave_id * 32 = r0 * 16
    v_add_nc_u32       v2, s6, v2          ; qs_a_off for r0
    .else
    v_lshlrev_b32      v2, 4, v2
    v_add_nc_u32       v2, 8, v2
    v_add_nc_u32       v2, v1, v2          ; qs_a_off = sb*136 + 8 + sub*16
    .endif
    v_lshlrev_b32      v62, 5, v0          ; lane * 32
    v_and_b32          v61, 128, v62
    v_lshrrev_b32      v61, 2, v61
    v_xor_b32          v3, v62, v61        ; swizzled lds_qs_lo_off (+16 = hi!)
    v_lshlrev_b32      v4, 3, v0
    v_add_nc_u32       v4, 8192, v4        ; lds_ds_off = 8192 + lane * 8

    s_mov_b32          s37, 0x000001fe
    s_mov_b32          s38, 0x05010400
    s_mov_b32          s39, 0x05040100
    s_mov_b32          s48, 0x07060302
    s_add_co_u32       s33, s24, 1023
    s_lshr_b32         s33, s33, 10
    s_and_b32          s57, s24, 1023

    v_mov_b32          v8, 0
    v_mov_b32          v9, 0
    v_mov_b32          v10, 0
    v_mov_b32          v11, 0
    v_mov_b32          v12, 0
    v_mov_b32          v13, 0
    v_mov_b32          v14, 0
    v_mov_b32          v15, 0
    v_mov_b32          v16, 0
    v_mov_b32          v17, 0
    v_mov_b32          v18, 0
    v_mov_b32          v19, 0
    v_mov_b32          v20, 0
    v_mov_b32          v21, 0
    v_mov_b32          v22, 0
    v_mov_b32          v23, 0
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

    ; Unpack Row 0 IQ4_XS via 512B LDS LUT
    v_bfe_u32          v60, v25, v79, 4
    v_bfe_u32          v61, v24,   v80, 2
    v_lshl_or_b32      v60, v61, 4, v60
    v_add_nc_u32       v60, -32, v60
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_f16_e32  v61, v24
    v_mul_f32          v24, v60, v61    ; dl0
    v_lshlrev_b32      v60, 1, v28
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v28
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v28
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v28
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v52, v61, v60, s39
    v_perm_b32         v28, v61, v60, s48
    v_lshlrev_b32      v60, 1, v29
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v29
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v29
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v29
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v53, v61, v60, s39
    v_perm_b32         v29, v61, v60, s48
    v_lshlrev_b32      v60, 1, v30
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v30
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v30
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v30
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v54, v61, v60, s39
    v_perm_b32         v30, v61, v60, s48
    v_lshlrev_b32      v60, 1, v31
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v31
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v31
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v31
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v55, v61, v60, s39
    v_perm_b32         v31, v61, v60, s48
    ; Unpack Row 1 IQ4_XS via 512B LDS LUT
    v_bfe_u32          v60, v33, v79, 4
    v_bfe_u32          v61, v32,   v80, 2
    v_lshl_or_b32      v60, v61, 4, v60
    v_add_nc_u32       v60, -32, v60
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_f16_e32  v61, v32
    v_mul_f32          v32, v60, v61    ; dl1
    v_lshlrev_b32      v60, 1, v36
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v36
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v36
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v36
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v56, v61, v60, s39
    v_perm_b32         v36, v61, v60, s48
    v_lshlrev_b32      v60, 1, v37
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v37
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v37
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v37
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v57, v61, v60, s39
    v_perm_b32         v37, v61, v60, s48
    v_lshlrev_b32      v60, 1, v38
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v38
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v38
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v38
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v58, v61, v60, s39
    v_perm_b32         v38, v61, v60, s48
    v_lshlrev_b32      v60, 1, v39
    v_and_b32          v60, s37, v60
    v_lshrrev_b32      v61, 7, v39
    v_and_b32          v61, s37, v61
    v_lshrrev_b32      v62, 15, v39
    v_and_b32          v62, s37, v62
    v_lshrrev_b32      v63, 23, v39
    v_and_b32          v63, s37, v63
    ds_load_u16        v40, v60 offset:10240
    ds_load_u16        v41, v61 offset:10240
    ds_load_u16        v42, v62 offset:10240
    ds_load_u16        v43, v63 offset:10240
    s_wait_dscnt       0
    v_perm_b32         v60, v41, v40, s38
    v_perm_b32         v61, v43, v42, s38
    v_perm_b32         v59, v61, v60, s39
    v_perm_b32         v39, v61, v60, s48

    ; Kick off Col 0 LDS read into Bank A (v[40:47], v48)
    ds_load_b128       v[40:43], v3 offset:0
    ds_load_b128       v[44:47], v3 offset:16
    ds_load_b32        v48,      v4 offset:0

    ; --- Col 0 -> v8, v9 ---
    s_cmp_gt_u32       s50, 1
    s_cbranch_scc0     c0_no_pf
    ds_load_b128       v[64:67], v3 offset:1024
    ds_load_b128       v[68:71], v3 offset:1040
    ds_load_b32        v72,              v4 offset:256
    s_wait_dscnt       3
    s_branch           c0_comp
c0_no_pf:
    s_wait_dscnt       0
c0_comp:
    v_dot4_i32_i8      v60, v52, v40,   0
    v_dot4_i32_i8      v61, v56, v40,   0
    v_dot4_i32_i8      v60, v28, v44,   v60
    v_dot4_i32_i8      v61, v36, v44,   v61
    v_dot4_i32_i8      v60, v53, v41, v60
    v_dot4_i32_i8      v61, v57, v41, v61
    v_dot4_i32_i8      v60, v29, v45, v60
    v_dot4_i32_i8      v61, v37, v45, v61
    v_dot4_i32_i8      v60, v54, v42, v60
    v_dot4_i32_i8      v61, v58, v42, v61
    v_dot4_i32_i8      v60, v30, v46, v60
    v_dot4_i32_i8      v61, v38, v46, v61
    v_dot4_i32_i8      v60, v55, v43, v60
    v_dot4_i32_i8      v61, v59, v43, v61
    v_dot4_i32_i8      v60, v31, v47, v60
    v_dot4_i32_i8      v61, v39, v47, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v8, v60, v48, v8
    v_fma_f32          v9, v61, v48, v9
    s_cmp_gt_u32       s50, 1
    s_cbranch_scc0     k_next
    ; --- Col 1 -> v10, v11 ---
    s_cmp_gt_u32       s50, 2
    s_cbranch_scc0     c1_no_pf
    ds_load_b128       v[40:43], v3 offset:2048
    ds_load_b128       v[44:47], v3 offset:2064
    ds_load_b32        v48,              v4 offset:512
    s_wait_dscnt       3
    s_branch           c1_comp
c1_no_pf:
    s_wait_dscnt       0
c1_comp:
    v_dot4_i32_i8      v60, v52, v64,   0
    v_dot4_i32_i8      v61, v56, v64,   0
    v_dot4_i32_i8      v60, v28, v68,   v60
    v_dot4_i32_i8      v61, v36, v68,   v61
    v_dot4_i32_i8      v60, v53, v65, v60
    v_dot4_i32_i8      v61, v57, v65, v61
    v_dot4_i32_i8      v60, v29, v69, v60
    v_dot4_i32_i8      v61, v37, v69, v61
    v_dot4_i32_i8      v60, v54, v66, v60
    v_dot4_i32_i8      v61, v58, v66, v61
    v_dot4_i32_i8      v60, v30, v70, v60
    v_dot4_i32_i8      v61, v38, v70, v61
    v_dot4_i32_i8      v60, v55, v67, v60
    v_dot4_i32_i8      v61, v59, v67, v61
    v_dot4_i32_i8      v60, v31, v71, v60
    v_dot4_i32_i8      v61, v39, v71, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v10, v60, v72, v10
    v_fma_f32          v11, v61, v72, v11
    s_cmp_gt_u32       s50, 2
    s_cbranch_scc0     k_next
    ; --- Col 2 -> v12, v13 ---
    s_cmp_gt_u32       s50, 3
    s_cbranch_scc0     c2_no_pf
    ds_load_b128       v[64:67], v3 offset:3072
    ds_load_b128       v[68:71], v3 offset:3088
    ds_load_b32        v72,              v4 offset:768
    s_wait_dscnt       3
    s_branch           c2_comp
c2_no_pf:
    s_wait_dscnt       0
c2_comp:
    v_dot4_i32_i8      v60, v52, v40,   0
    v_dot4_i32_i8      v61, v56, v40,   0
    v_dot4_i32_i8      v60, v28, v44,   v60
    v_dot4_i32_i8      v61, v36, v44,   v61
    v_dot4_i32_i8      v60, v53, v41, v60
    v_dot4_i32_i8      v61, v57, v41, v61
    v_dot4_i32_i8      v60, v29, v45, v60
    v_dot4_i32_i8      v61, v37, v45, v61
    v_dot4_i32_i8      v60, v54, v42, v60
    v_dot4_i32_i8      v61, v58, v42, v61
    v_dot4_i32_i8      v60, v30, v46, v60
    v_dot4_i32_i8      v61, v38, v46, v61
    v_dot4_i32_i8      v60, v55, v43, v60
    v_dot4_i32_i8      v61, v59, v43, v61
    v_dot4_i32_i8      v60, v31, v47, v60
    v_dot4_i32_i8      v61, v39, v47, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v12, v60, v48, v12
    v_fma_f32          v13, v61, v48, v13
    s_cmp_gt_u32       s50, 3
    s_cbranch_scc0     k_next
    ; --- Col 3 -> v14, v15 ---
    s_cmp_gt_u32       s50, 4
    s_cbranch_scc0     c3_no_pf
    ds_load_b128       v[40:43], v3 offset:4096
    ds_load_b128       v[44:47], v3 offset:4112
    ds_load_b32        v48,              v4 offset:1024
    s_wait_dscnt       3
    s_branch           c3_comp
c3_no_pf:
    s_wait_dscnt       0
c3_comp:
    v_dot4_i32_i8      v60, v52, v64,   0
    v_dot4_i32_i8      v61, v56, v64,   0
    v_dot4_i32_i8      v60, v28, v68,   v60
    v_dot4_i32_i8      v61, v36, v68,   v61
    v_dot4_i32_i8      v60, v53, v65, v60
    v_dot4_i32_i8      v61, v57, v65, v61
    v_dot4_i32_i8      v60, v29, v69, v60
    v_dot4_i32_i8      v61, v37, v69, v61
    v_dot4_i32_i8      v60, v54, v66, v60
    v_dot4_i32_i8      v61, v58, v66, v61
    v_dot4_i32_i8      v60, v30, v70, v60
    v_dot4_i32_i8      v61, v38, v70, v61
    v_dot4_i32_i8      v60, v55, v67, v60
    v_dot4_i32_i8      v61, v59, v67, v61
    v_dot4_i32_i8      v60, v31, v71, v60
    v_dot4_i32_i8      v61, v39, v71, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v14, v60, v72, v14
    v_fma_f32          v15, v61, v72, v15
    s_cmp_gt_u32       s50, 4
    s_cbranch_scc0     k_next
    ; --- Col 4 -> v16, v17 ---
    s_cmp_gt_u32       s50, 5
    s_cbranch_scc0     c4_no_pf
    ds_load_b128       v[64:67], v3 offset:5120
    ds_load_b128       v[68:71], v3 offset:5136
    ds_load_b32        v72,              v4 offset:1280
    s_wait_dscnt       3
    s_branch           c4_comp
c4_no_pf:
    s_wait_dscnt       0
c4_comp:
    v_dot4_i32_i8      v60, v52, v40,   0
    v_dot4_i32_i8      v61, v56, v40,   0
    v_dot4_i32_i8      v60, v28, v44,   v60
    v_dot4_i32_i8      v61, v36, v44,   v61
    v_dot4_i32_i8      v60, v53, v41, v60
    v_dot4_i32_i8      v61, v57, v41, v61
    v_dot4_i32_i8      v60, v29, v45, v60
    v_dot4_i32_i8      v61, v37, v45, v61
    v_dot4_i32_i8      v60, v54, v42, v60
    v_dot4_i32_i8      v61, v58, v42, v61
    v_dot4_i32_i8      v60, v30, v46, v60
    v_dot4_i32_i8      v61, v38, v46, v61
    v_dot4_i32_i8      v60, v55, v43, v60
    v_dot4_i32_i8      v61, v59, v43, v61
    v_dot4_i32_i8      v60, v31, v47, v60
    v_dot4_i32_i8      v61, v39, v47, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v16, v60, v48, v16
    v_fma_f32          v17, v61, v48, v17
    s_cmp_gt_u32       s50, 5
    s_cbranch_scc0     k_next
    ; --- Col 5 -> v18, v19 ---
    s_cmp_gt_u32       s50, 6
    s_cbranch_scc0     c5_no_pf
    ds_load_b128       v[40:43], v3 offset:6144
    ds_load_b128       v[44:47], v3 offset:6160
    ds_load_b32        v48,              v4 offset:1536
    s_wait_dscnt       3
    s_branch           c5_comp
c5_no_pf:
    s_wait_dscnt       0
c5_comp:
    v_dot4_i32_i8      v60, v52, v64,   0
    v_dot4_i32_i8      v61, v56, v64,   0
    v_dot4_i32_i8      v60, v28, v68,   v60
    v_dot4_i32_i8      v61, v36, v68,   v61
    v_dot4_i32_i8      v60, v53, v65, v60
    v_dot4_i32_i8      v61, v57, v65, v61
    v_dot4_i32_i8      v60, v29, v69, v60
    v_dot4_i32_i8      v61, v37, v69, v61
    v_dot4_i32_i8      v60, v54, v66, v60
    v_dot4_i32_i8      v61, v58, v66, v61
    v_dot4_i32_i8      v60, v30, v70, v60
    v_dot4_i32_i8      v61, v38, v70, v61
    v_dot4_i32_i8      v60, v55, v67, v60
    v_dot4_i32_i8      v61, v59, v67, v61
    v_dot4_i32_i8      v60, v31, v71, v60
    v_dot4_i32_i8      v61, v39, v71, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v18, v60, v72, v18
    v_fma_f32          v19, v61, v72, v19
    s_cmp_gt_u32       s50, 6
    s_cbranch_scc0     k_next
    ; --- Col 6 -> v20, v21 ---
    s_cmp_gt_u32       s50, 7
    s_cbranch_scc0     c6_no_pf
    ds_load_b128       v[64:67], v3 offset:7168
    ds_load_b128       v[68:71], v3 offset:7184
    ds_load_b32        v72,              v4 offset:1792
    s_wait_dscnt       3
    s_branch           c6_comp
c6_no_pf:
    s_wait_dscnt       0
c6_comp:
    v_dot4_i32_i8      v60, v52, v40,   0
    v_dot4_i32_i8      v61, v56, v40,   0
    v_dot4_i32_i8      v60, v28, v44,   v60
    v_dot4_i32_i8      v61, v36, v44,   v61
    v_dot4_i32_i8      v60, v53, v41, v60
    v_dot4_i32_i8      v61, v57, v41, v61
    v_dot4_i32_i8      v60, v29, v45, v60
    v_dot4_i32_i8      v61, v37, v45, v61
    v_dot4_i32_i8      v60, v54, v42, v60
    v_dot4_i32_i8      v61, v58, v42, v61
    v_dot4_i32_i8      v60, v30, v46, v60
    v_dot4_i32_i8      v61, v38, v46, v61
    v_dot4_i32_i8      v60, v55, v43, v60
    v_dot4_i32_i8      v61, v59, v43, v61
    v_dot4_i32_i8      v60, v31, v47, v60
    v_dot4_i32_i8      v61, v39, v47, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v20, v60, v48, v20
    v_fma_f32          v21, v61, v48, v21
    s_cmp_gt_u32       s50, 7
    s_cbranch_scc0     k_next
    ; --- Col 7 -> v22, v23 ---
    s_wait_dscnt       0
    v_dot4_i32_i8      v60, v52, v64,   0
    v_dot4_i32_i8      v61, v56, v64,   0
    v_dot4_i32_i8      v60, v28, v68,   v60
    v_dot4_i32_i8      v61, v36, v68,   v61
    v_dot4_i32_i8      v60, v53, v65, v60
    v_dot4_i32_i8      v61, v57, v65, v61
    v_dot4_i32_i8      v60, v29, v69, v60
    v_dot4_i32_i8      v61, v37, v69, v61
    v_dot4_i32_i8      v60, v54, v66, v60
    v_dot4_i32_i8      v61, v58, v66, v61
    v_dot4_i32_i8      v60, v30, v70, v60
    v_dot4_i32_i8      v61, v38, v70, v61
    v_dot4_i32_i8      v60, v55, v67, v60
    v_dot4_i32_i8      v61, v59, v67, v61
    v_dot4_i32_i8      v60, v31, v71, v60
    v_dot4_i32_i8      v61, v39, v71, v61
    v_cvt_f32_i32      v60, v60
    v_cvt_f32_i32      v61, v61
    v_mul_f32          v60, v24, v60
    v_mul_f32          v61, v32, v61
    v_fma_f32          v22, v60, v72, v22
    v_fma_f32          v23, v61, v72, v23

k_next:
    .if MM_T16
    s_add_co_u32       s16, s16, 8704
    .else
    s_add_co_u32       s16, s16, 544
    .endif
    s_add_co_ci_u32    s17, s17, 0
    .if MM_T16
    .else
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
    v_add_f32_dpp      v8, v8, v8 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v9, v9, v9 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v8, v8, v8 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v9, v9, v9 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v8, v8, v8 row_xmask:4
    v_add_f32_dpp      v9, v9, v9 row_xmask:4
    v_add_f32_dpp      v8, v8, v8 row_xmask:8
    v_add_f32_dpp      v9, v9, v9 row_xmask:8
    v_permlanex16_b32  v60, v8, s40, s41
    v_permlanex16_b32  v61, v9, s40, s41
    v_add_f32          v8, v8, v60
    v_add_f32          v9, v9, v61
    s_cmp_gt_u32       s50, 1
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v10, v10, v10 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v11, v11, v11 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v10, v10, v10 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v11, v11, v11 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v10, v10, v10 row_xmask:4
    v_add_f32_dpp      v11, v11, v11 row_xmask:4
    v_add_f32_dpp      v10, v10, v10 row_xmask:8
    v_add_f32_dpp      v11, v11, v11 row_xmask:8
    v_permlanex16_b32  v60, v10, s40, s41
    v_permlanex16_b32  v61, v11, s40, s41
    v_add_f32          v10, v10, v60
    v_add_f32          v11, v11, v61
    s_cmp_gt_u32       s50, 2
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v12, v12, v12 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v13, v13, v13 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v12, v12, v12 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v13, v13, v13 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v12, v12, v12 row_xmask:4
    v_add_f32_dpp      v13, v13, v13 row_xmask:4
    v_add_f32_dpp      v12, v12, v12 row_xmask:8
    v_add_f32_dpp      v13, v13, v13 row_xmask:8
    v_permlanex16_b32  v60, v12, s40, s41
    v_permlanex16_b32  v61, v13, s40, s41
    v_add_f32          v12, v12, v60
    v_add_f32          v13, v13, v61
    s_cmp_gt_u32       s50, 3
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v14, v14, v14 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v15, v15, v15 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v14, v14, v14 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v15, v15, v15 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v14, v14, v14 row_xmask:4
    v_add_f32_dpp      v15, v15, v15 row_xmask:4
    v_add_f32_dpp      v14, v14, v14 row_xmask:8
    v_add_f32_dpp      v15, v15, v15 row_xmask:8
    v_permlanex16_b32  v60, v14, s40, s41
    v_permlanex16_b32  v61, v15, s40, s41
    v_add_f32          v14, v14, v60
    v_add_f32          v15, v15, v61
    s_cmp_gt_u32       s50, 4
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v16, v16, v16 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v17, v17, v17 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v16, v16, v16 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v17, v17, v17 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v16, v16, v16 row_xmask:4
    v_add_f32_dpp      v17, v17, v17 row_xmask:4
    v_add_f32_dpp      v16, v16, v16 row_xmask:8
    v_add_f32_dpp      v17, v17, v17 row_xmask:8
    v_permlanex16_b32  v60, v16, s40, s41
    v_permlanex16_b32  v61, v17, s40, s41
    v_add_f32          v16, v16, v60
    v_add_f32          v17, v17, v61
    s_cmp_gt_u32       s50, 5
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v18, v18, v18 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v19, v19, v19 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v18, v18, v18 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v19, v19, v19 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v18, v18, v18 row_xmask:4
    v_add_f32_dpp      v19, v19, v19 row_xmask:4
    v_add_f32_dpp      v18, v18, v18 row_xmask:8
    v_add_f32_dpp      v19, v19, v19 row_xmask:8
    v_permlanex16_b32  v60, v18, s40, s41
    v_permlanex16_b32  v61, v19, s40, s41
    v_add_f32          v18, v18, v60
    v_add_f32          v19, v19, v61
    s_cmp_gt_u32       s50, 6
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v20, v20, v20 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v21, v21, v21 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v20, v20, v20 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v21, v21, v21 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v20, v20, v20 row_xmask:4
    v_add_f32_dpp      v21, v21, v21 row_xmask:4
    v_add_f32_dpp      v20, v20, v20 row_xmask:8
    v_add_f32_dpp      v21, v21, v21 row_xmask:8
    v_permlanex16_b32  v60, v20, s40, s41
    v_permlanex16_b32  v61, v21, s40, s41
    v_add_f32          v20, v20, v60
    v_add_f32          v21, v21, v61
    s_cmp_gt_u32       s50, 7
    s_cbranch_scc0     red_done
    v_add_f32_dpp      v22, v22, v22 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v23, v23, v23 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v22, v22, v22 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v23, v23, v23 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v22, v22, v22 row_xmask:4
    v_add_f32_dpp      v23, v23, v23 row_xmask:4
    v_add_f32_dpp      v22, v22, v22 row_xmask:8
    v_add_f32_dpp      v23, v23, v23 row_xmask:8
    v_permlanex16_b32  v60, v22, s40, s41
    v_permlanex16_b32  v61, v23, s40, s41
    v_add_f32          v22, v22, v60
    v_add_f32          v23, v23, v61
red_done:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v60, 0
    global_store_b32   v60, v8, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_0
    global_store_b32   v60, v9, s[22:23] offset:4 scope:SCOPE_CU
st_next_0:
    s_cmp_gt_u32       s50, 1
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v10, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_1
    global_store_b32   v60, v11, s[22:23] offset:4 scope:SCOPE_CU
st_next_1:
    s_cmp_gt_u32       s50, 2
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v12, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_2
    global_store_b32   v60, v13, s[22:23] offset:4 scope:SCOPE_CU
st_next_2:
    s_cmp_gt_u32       s50, 3
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v14, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_3
    global_store_b32   v60, v15, s[22:23] offset:4 scope:SCOPE_CU
st_next_3:
    s_cmp_gt_u32       s50, 4
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v16, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_4
    global_store_b32   v60, v17, s[22:23] offset:4 scope:SCOPE_CU
st_next_4:
    s_cmp_gt_u32       s50, 5
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v18, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_5
    global_store_b32   v60, v19, s[22:23] offset:4 scope:SCOPE_CU
st_next_5:
    s_cmp_gt_u32       s50, 6
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v20, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_6
    global_store_b32   v60, v21, s[22:23] offset:4 scope:SCOPE_CU
st_next_6:
    s_cmp_gt_u32       s50, 7
    s_cbranch_scc0     done
    s_add_co_u32       s22, s22, s27
    s_add_co_ci_u32    s23, s23, 0
    global_store_b32   v60, v22, s[22:23] offset:0 scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     st_next_7
    global_store_b32   v60, v23, s[22:23] offset:4 scope:SCOPE_CU
st_next_7:
done:
    s_endpgm

k_loop_tail:
    v_mov_b32          v40, 0
    v_mov_b32          v41, 0
    v_mov_b32          v42, 0
    v_mov_b32          v43, 0
    v_mov_b32          v48, 0
    v_mov_b32          v49, 0
    v_mov_b32          v50, 0
    v_mov_b32          v51, 0
    v_mov_b32          v44, 0
    v_mov_b32          v45, 0
    v_mov_b32          v46, 0
    v_mov_b32          v47, 0
    v_mov_b32          v24, 0
    v_mov_b32          v25, 0
    v_mov_b32          v28, 0
    v_mov_b32          v29, 0
    v_mov_b32          v30, 0
    v_mov_b32          v31, 0
    v_mov_b32          v32, 0
    v_mov_b32          v33, 0
    v_mov_b32          v36, 0
    v_mov_b32          v37, 0
    v_mov_b32          v38, 0
    v_mov_b32          v39, 0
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
