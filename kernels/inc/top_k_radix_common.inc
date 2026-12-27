; Shared RDNA 4 (gfx1201) 8-wave packed GT/EQ prefix-sum & emit helper for radix Top-K
; Used by top_k_mwg_finish.spasm and top_k_radix_f32.spasm

.macro TOPK_RADIX_EMIT_BODY lds_off, post_barrier, v_out_idx, lbl_skip_ws, lbl_skip_gt, lbl_skip_eq
    v_mbcnt_lo_u32_b32 v4, s40, v21        ; gt_w_rank
    s_bcnt1_i32_b32    s46, s40
    v_mbcnt_lo_u32_b32 v5, s41, v21        ; eq_w_rank
    s_bcnt1_i32_b32    s47, s41

    s_lshl_b32         s48, s47, 16
    s_or_b32           s48, s46, s48
    v_cmp_eq_u32       s49, 0, v24
    s_and_saveexec_b32 s50, s49
    s_cbranch_execz    \lbl_skip_ws
    v_mov_b32          v6, s48
    ds_store_b32       v25, v6 offset:\lds_off
\lbl_skip_ws:
    s_mov_b32          exec_lo, s50
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    ds_load_b128       v[8:11],  v21 offset:\lds_off
    ds_load_b128       v[12:15], v21 offset:$(\lds_off + 16)
    s_wait_dscnt       0
.if \post_barrier != 0
    s_barrier_signal   -1
    s_barrier_wait     -1
.endif

    v_mov_b32          v6, 0
.for _w, 0, 7
    v_cmp_lt_u32       vcc_lo, $(_w), v23
    v_add_nc_u32       v7, v6, v$(8 + _w)
    v_cndmask_b32      v6, v6, v7, vcc_lo
.endfor

    v_add_nc_u32       v8,  v8,  v9
    v_add_nc_u32       v10, v10, v11
    v_add_nc_u32       v12, v12, v13
    v_add_nc_u32       v14, v14, v15
    v_add_nc_u32       v8,  v8,  v10
    v_add_nc_u32       v12, v12, v14
    v_add_nc_u32       v8,  v8,  v12
    v_readfirstlane_b32 s48, v8
    s_and_b32          s49, s48, 0xffff    ; tile_gt
    s_lshr_b32         s50, s48, 16        ; tile_eq

    v_and_b32          v7, 0xffff, v6      ; gt_w_off
    v_lshrrev_b32      v6, 16, v6          ; eq_w_off

    s_and_saveexec_b32 s51, s40
    s_cbranch_execz    \lbl_skip_gt
    v_add_nc_u32       v4, v4, v7
    v_add_nc_u32       v4, s44, v4
    v_lshlrev_b32      v4, 2, v4
    global_store_b32   v4, \v_out_idx, s[18:19] scope:SCOPE_CU
\lbl_skip_gt:
    s_mov_b32          exec_lo, s51

    v_add_nc_u32       v5, v5, v6
    v_add_nc_u32       v5, s45, v5
    v_cmp_gt_u32       s52, s43, v5
    s_and_b32          s52, s52, s41
    s_and_saveexec_b32 s51, s52
    s_cbranch_execz    \lbl_skip_eq
    v_add_nc_u32       v5, s35, v5
    v_lshlrev_b32      v5, 2, v5
    global_store_b32   v5, \v_out_idx, s[18:19] scope:SCOPE_CU
\lbl_skip_eq:
    s_mov_b32          exec_lo, s51

    s_add_co_u32       s44, s44, s49
    s_add_co_u32       s45, s45, s50
    s_add_co_u32       s37, s37, 256
.endm
