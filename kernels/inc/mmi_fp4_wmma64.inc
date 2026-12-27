; Template for RDNA 4 (gfx1201) Expert-Grouped 128x64x32 Double-Buffered XOR-Swizzled
; WMMA MUL_MAT_ID MXFP4 & NVFP4 x F32 -> F32
; Caller defines:
;   .set MMI_IS_NVFP4, 0 (MXFP4) | 1 (NVFP4)

.ifndef MMI_IS_NVFP4
    .error "mmi_fp4_wmma64.inc: caller must define MMI_IS_NVFP4 (0 or 1)"
.endif

.arch gfx1201
.wg_dims 2
.lds 24576

    s_load_b512        s[16:31], s[0:1], 0x0  scope:SCOPE_CU
    s_load_b256        s[32:39], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0

    .if MMI_IS_NVFP4
    s_mov_b32          s46, s36
    s_mov_b32          s47, s37
    s_mov_b32          s48, s38
    .endif

    s_and_b32          s8, ttmp7, 0xffff
    s_lshl_b32         s8, s8, 9
    s_add_co_u32       s22, s22, s8
    s_add_co_ci_u32    s23, s23, 0
    s_load_b64         s[36:37], s[22:23], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    s_cmp_eq_i32       s36, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     done

    s_lshl_b32         s4, ttmp9, 7        ; row0 = wgid_x * 128
    v_and_b32          v1, 31, v0          ; lane
    v_and_b32          v68, 15, v1         ; r16 (0..15)
    v_lshrrev_b32      v69, 4, v1          ; k_half (0..1)
    v_lshrrev_b32      v2, 5, v0
    v_readfirstlane_b32 s10, v2            ; wid (0..7)
    s_and_b32          s11, s10, 3
    s_lshl_b32         s11, s11, 5         ; wx_m = (wid & 3) * 32
    s_lshr_b32         s13, s10, 2
    s_lshl_b32         s13, s13, 5         ; wy_n = (wid >> 2) * 32

    .for _z, 0, 32
    v_mov_b32          v$(32+_z), 0
    .endr

    s_cmp_eq_i32       s36, -2
    s_cbranch_scc1     epilogue

    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9
    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s16, s16, s8
    s_add_co_ci_u32    s17, s17, s9

    v_lshrrev_b32      v3, 1, v68
    v_and_b32          v3, 3, v3
    v_xor_b32          v4, v69, v3
    v_lshlrev_b32      v4, 4, v4
    v_add_nc_u32       v5, 2, v69
    v_xor_b32          v5, v5, v3
    v_lshlrev_b32      v5, 4, v5
    v_add_nc_u32       v6, s11, v68
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v64, v6, v4
    v_add_nc_u32       v65, v6, v5
    v_add_nc_u32       v6, s13, v68
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v6, 8192, v6
    v_add_nc_u32       v66, v6, v4
    v_add_nc_u32       v67, v6, v5

    v_and_b32          v1, 127, v0
    v_lshrrev_b32      v2, 7, v0
    .if MMI_IS_NVFP4
    v_lshlrev_b32      v83, 3, v2
    .endif
    s_sub_co_u32       s8, s25, 1
    s_sub_co_u32       s8, s8, s4
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1, vcc_lo
    v_mul_lo_u32       v10, v3, s26
    v_lshl_add_u32     v11, v2, 3, v10
    .if MMI_IS_NVFP4
    v_add_nc_u32       v11, 4, v11
    v_lshrrev_b32      v3, 1, v1
    v_and_b32          v3, 3, v3
    v_lshlrev_b32      v4, 1, v2
    v_add_nc_u32       v5, 1, v4
    v_xor_b32          v4, v4, v3
    v_xor_b32          v5, v5, v3
    .else
    v_add_nc_u32       v11, 1, v11
    v_lshrrev_b32      v3, 1, v1
    v_and_b32          v3, 3, v3
    v_xor_b32          v4, v2, v3
    v_add_nc_u32       v5, 2, v2
    v_xor_b32          v5, v5, v3
    .endif
    v_lshlrev_b32      v6, 6, v1
    v_lshl_add_u32     v13, v4, 4, v6
    v_lshl_add_u32     v14, v5, 4, v6

    v_lshrrev_b32      v1, 2, v0
    v_and_b32          v2, 3, v0
    v_lshrrev_b32      v3, 1, v1
    v_and_b32          v3, 3, v3
    v_xor_b32          v4, v2, v3
    v_lshlrev_b32      v5, 6, v1
    v_add_nc_u32       v5, 8192, v5
    v_lshl_add_u32     v15, v4, 4, v5
    s_sub_co_u32       s8, s37, 1
    v_min_u32          v3, s8, v1
    v_lshlrev_b32      v3, 2, v3
    global_load_b32    v4, v3, s[22:23] offset:8 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v5, 16, v4
    v_and_b32          v6, 0xffff, v4
    v_mul_lo_u32       v12, v5, s29
    s_cmp_eq_u32       s32, 0
    s_cbranch_scc1     b_no_slot
    v_mul_lo_u32       v5, v6, s28
    v_add_nc_u32       v12, v12, v5
b_no_slot:
    v_lshl_add_u32     v12, v2, 5, v12

    s_mov_b32          s40, 0x07070707
    s_mov_b32          s41, 0x08080808
    s_mov_b32          s42, 0x05000400
    s_mov_b32          s43, 0x07000600
    v_mov_b32          v78, 0x42403c00
    v_mov_b32          v79, 0x4a484644

.macro FP4_LOAD_B
    global_load_b128   v[70:73], v12, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[74:77], v12, s[18:19] offset:16 scope:SCOPE_CU
.endm

.macro FP4_LOAD_A
    .if MMI_IS_NVFP4
    global_load_b32    v80,      v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b64    v[2:3],   v11, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b64    v[81:82], v11, s[16:17] offset:16 scope:SCOPE_CU
    .else
    global_load_u8     v1,       v10, s[16:17] scope:SCOPE_CU
    global_load_b64    v[2:3],   v11, s[16:17] scope:SCOPE_CU
    .endif
.endm

.macro FP4_DEQ_A q0, q1, buf, is_sub1=0
    .set _bo, (\buf * 12288)
    .if !MMI_IS_NVFP4
    s_wait_loadcnt     2
    v_cmp_gt_u32       vcc_lo, 2, v1
    v_mov_b32          v4, 0x00200000
    v_lshlrev_b32      v4, v1, v4
    v_add_nc_u32       v5, -1, v1
    v_lshlrev_b32      v5, 23, v5
    v_cndmask_b32      v1, v5, v4, vcc_lo
    .else
        .if \is_sub1
    v_add_nc_u32       v4, 16, v83
    v_lshrrev_b32      v1, v4, v80
        .else
    s_wait_loadcnt     2
    v_lshrrev_b32      v1, v83, v80
        .endif
    v_and_b32          v1, 255, v1
    v_and_b32          v4, 0x7f, v1
    v_lshlrev_b32      v5, 20, v4
    v_add_nc_u32       v5, 0x3b800000, v5
    v_and_b32          v6, 7, v1
    v_cvt_f32_u32      v6, v6
    v_mul_f32          v6, 0x3a800000, v6
    v_and_b32          v4, 0x78, v1
    v_cmp_eq_u32       vcc_lo, 0, v4
    v_cndmask_b32      v5, v5, v6, vcc_lo
    v_cmp_eq_u32       vcc_lo, 0x7f, v1
    v_mov_b32          v6, 0
    v_cndmask_b32      v1, v5, v6, vcc_lo
    .endif
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    .for _hi, 0, 2
        .for _w, 0, 2
            .set _qr, (_w == 0 ? \q0 : \q1)
            .set _d0, (6 + _w * 2)
            .if _hi == 0
    v_and_b32          v4, s40, v$(_qr)
    v_perm_b32         v4, v79, v78, v4
    v_and_b32          v5, s41, v$(_qr)
            .else
    v_lshrrev_b32      v16, 4, v$(_qr)
    v_and_b32          v4, s40, v16
    v_perm_b32         v4, v79, v78, v4
    v_and_b32          v5, s41, v16
            .endif
    v_lshl_or_b32      v4, v5, 4, v4
    v_perm_b32         v$(_d0),   v4, 0, s42
    v_perm_b32         v$(_d0+1), v4, 0, s43
    v_pk_mul_f16       v$(_d0),   v$(_d0),   v1
    v_pk_mul_f16       v$(_d0+1), v$(_d0+1), v1
        .endr
    ds_store_b128      v$(13 + _hi), v[6:9] offset:_bo
    .endr
.endm

.macro FP4_STORE_B_SYNC buf
    .set _bo, (\buf * 12288)
    s_wait_loadcnt     0
    v_cvt_pk_rtz_f16_f32 v6, v70, v71
    v_cvt_pk_rtz_f16_f32 v7, v72, v73
    v_cvt_pk_rtz_f16_f32 v8, v74, v75
    v_cvt_pk_rtz_f16_f32 v9, v76, v77
    ds_store_b128      v15, v[6:9] offset:_bo
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
.endm

.macro FP4_WMMA_STEP buf
    .set _bo, (\buf * 12288)
    .for _kh, 0, 2
    ds_load_b128       v[16:19], v$(64+_kh) offset:_bo
    ds_load_b128       v[20:23], v$(64+_kh) offset:$(_bo+1024)
    ds_load_b128       v[24:27], v$(66+_kh) offset:_bo
    ds_load_b128       v[28:31], v$(66+_kh) offset:$(_bo+1024)
    s_wait_dscnt       0
    v_wmma_f32_16x16x16_f16 v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_f16 v[40:47], v[16:19], v[28:31], v[40:47]
    v_wmma_f32_16x16x16_f16 v[48:55], v[20:23], v[24:27], v[48:55]
    v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[28:31], v[56:63]
    .endr
.endm

    FP4_LOAD_A
    FP4_LOAD_B
    FP4_DEQ_A 2, 3, 0, is_sub1=0
    FP4_STORE_B_SYNC 0

    .if MMI_IS_NVFP4
    s_add_co_u32       s16, s16, 36
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_lshr_b32         s12, s24, 1
    s_sub_co_u32       s12, s12, 1

k_loop:
    FP4_LOAD_B
    FP4_WMMA_STEP 0
    FP4_DEQ_A 81, 82, 1, is_sub1=1
    FP4_STORE_B_SYNC 1
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     k_tail_buf1

    FP4_LOAD_A
    FP4_LOAD_B
    FP4_WMMA_STEP 1
    FP4_DEQ_A 2, 3, 0, is_sub1=0
    FP4_STORE_B_SYNC 0
    s_add_co_u32       s16, s16, 36
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_sub_co_u32       s12, s12, 1
    s_branch           k_loop

k_tail_buf1:
    FP4_WMMA_STEP 1
    .else
    s_add_co_u32       s16, s16, 17
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_sub_co_u32       s12, s24, 1
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     k_tail_buf0

k_loop:
    .for _st, 0, 2
    FP4_LOAD_A
    FP4_LOAD_B
    FP4_WMMA_STEP _st
    FP4_DEQ_A 2, 3, $(1 - _st)
    FP4_STORE_B_SYNC $(1 - _st)
    s_add_co_u32       s16, s16, 17
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    s_sub_co_u32       s12, s12, 1
        .if _st == 0
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     k_tail_buf1
        .else
    s_cmp_lg_u32       s12, 0
    s_cbranch_scc1     k_loop
        .endif
    .endr

k_tail_buf0:
    FP4_WMMA_STEP 0
    s_branch           epilogue

k_tail_buf1:
    FP4_WMMA_STEP 1
    .endif

epilogue:
    s_add_co_u32       s8, s4, s11
    s_cmp_ge_u32       s8, s25
    s_cbranch_scc1     done

    .if MMI_IS_NVFP4
    s_or_b32           s9, s46, s47
    s_cmp_eq_u32       s9, 0
    s_cbranch_scc1     no_wscale
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     no_wscale
    s_mul_i32          s9, s36, s48
    s_add_co_u32       s46, s46, s9
    s_add_co_ci_u32    s47, s47, 0
    s_load_b32         s9, s[46:47], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    .for _z, 0, 32
    v_mul_f32          v$(32+_z), s9, v$(32+_z)
    .endr
no_wscale:
    .endif

    v_lshlrev_b32      v2, 3, v69
    v_add_nc_u32       v3, s11, v2
    v_add_nc_u32       v5, s4, v3
    v_lshlrev_b32      v8, 2, v5

    s_add_co_u32       s8, s8, 32
    s_cmp_ge_u32       s25, s8
    s_cbranch_scc0     epilogue_edge

    s_or_b32           s8, s34, s35
    s_cmp_eq_u32       s8, 0
    s_cbranch_scc1     int_store_cols
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     int_store_cols
    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s33
    v_mul_hi_u32       v3, v1, s33
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s34, s34, s8
    s_add_co_ci_u32    s35, s35, s9
    global_load_b128   v[16:19], v8, s[34:35] offset:0  scope:SCOPE_CU
    global_load_b128   v[20:23], v8, s[34:35] offset:16 scope:SCOPE_CU
    global_load_b128   v[24:27], v8, s[34:35] offset:64 scope:SCOPE_CU
    global_load_b128   v[28:31], v8, s[34:35] offset:80 scope:SCOPE_CU
    s_wait_loadcnt     0
    .for _i, 0, 8
    v_add_f32          v$(32+_i), v$(32+_i), v$(16+_i)
    v_add_f32          v$(40+_i), v$(40+_i), v$(16+_i)
    v_add_f32          v$(48+_i), v$(48+_i), v$(24+_i)
    v_add_f32          v$(56+_i), v$(56+_i), v$(24+_i)
    .endr

int_store_cols:
    .for _c, 0, 2
        .if _c == 0
    v_add_nc_u32       v4, s13, v68
        .else
    s_add_co_u32       s8, s13, 16
    v_add_nc_u32       v4, s8, v68
        .endif
    v_cmp_gt_u32       vcc_lo, s37, v4
    s_and_saveexec_b32 s44, vcc_lo
    s_cbranch_execz    int_col$(_c)_done
    v_lshlrev_b32      v2, 2, v4
    global_load_b32    v6, v2, s[22:23] offset:8 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v2, 16, v6
    v_and_b32          v6, 0xffff, v6
    v_mul_lo_u32       v7, v2, s31
    v_mul_lo_u32       v2, v6, s30
    v_add_nc_u32       v7, v7, v2
    v_add_nc_u32       v7, v7, v8
    global_store_b128  v7, v[$(32+_c*8):$(35+_c*8)], s[20:21] offset:0  scope:SCOPE_CU
    global_store_b128  v7, v[$(36+_c*8):$(39+_c*8)], s[20:21] offset:16 scope:SCOPE_CU
    global_store_b128  v7, v[$(48+_c*8):$(51+_c*8)], s[20:21] offset:64 scope:SCOPE_CU
    global_store_b128  v7, v[$(52+_c*8):$(55+_c*8)], s[20:21] offset:80 scope:SCOPE_CU
int_col$(_c)_done:
    s_mov_b32          exec_lo, s44
    .endr
    s_wait_storecnt    0
    s_branch           done

epilogue_edge:
    s_or_b32           s8, s34, s35
    s_cmp_eq_u32       s8, 0
    s_cbranch_scc1     edge_store_cols
    s_cmp_lt_i32       s36, 0
    s_cbranch_scc1     edge_store_cols
    v_mov_b32          v1, s36
    v_mul_lo_u32       v2, v1, s33
    v_mul_hi_u32       v3, v1, s33
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    s_add_co_u32       s34, s34, s8
    s_add_co_ci_u32    s35, s35, s9
    .for _h, 0, 2
        .for _i, 0, 8
    v_add_nc_u32       v9, $(_h*16 + _i), v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_load_b32    v16, v8, s[34:35] offset:$(_h*64 + _i*4) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_add_f32          v$(32 + _h*16 + _i), v$(32 + _h*16 + _i), v16
    v_add_f32          v$(40 + _h*16 + _i), v$(40 + _h*16 + _i), v16
    s_mov_b32          exec_lo, s9
        .endr
    .endr

edge_store_cols:
    .for _c, 0, 2
        .if _c == 0
    v_add_nc_u32       v4, s13, v68
        .else
    s_add_co_u32       s8, s13, 16
    v_add_nc_u32       v4, s8, v68
        .endif
    v_cmp_gt_u32       vcc_lo, s37, v4
    s_and_saveexec_b32 s44, vcc_lo
    s_cbranch_execz    edge_col$(_c)_done
    v_lshlrev_b32      v2, 2, v4
    global_load_b32    v6, v2, s[22:23] offset:8 scope:SCOPE_CU
    s_wait_loadcnt     0
    v_lshrrev_b32      v2, 16, v6
    v_and_b32          v6, 0xffff, v6
    v_mul_lo_u32       v7, v2, s31
    v_mul_lo_u32       v2, v6, s30
    v_add_nc_u32       v7, v7, v2
    v_add_nc_u32       v7, v7, v8
        .for _h, 0, 2
            .for _i, 0, 8
    v_add_nc_u32       v9, $(_h*16 + _i), v5
    v_cmp_gt_u32       vcc_lo, s25, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(32 + _h*16 + _c*8 + _i), s[20:21] offset:$(_h*64 + _i*4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s9
            .endr
        .endr
edge_col$(_c)_done:
    s_mov_b32          exec_lo, s44
    .endr
    s_wait_storecnt    0
done:
    s_endpgm
