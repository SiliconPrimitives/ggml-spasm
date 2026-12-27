; Shared RDNA 4 (gfx1201) GPU MoE Expert Bucketing into (1 << TILE_SHIFT)-Column Tiles
; Caller defines TILE_SHIFT (3 -> 8 cols / 64B meta, 5 -> 32 cols / 256B meta, 6 -> 64 cols / 512B meta)
; Launch: grid = (256, 1, 1), wg = (256, 1, 1), lds = 6160

.arch gfx1201
.wg_dims 1
.lds 6160

.set TILE_COLS,  (1 << TILE_SHIFT)
.set TILE_MASK,  (TILE_COLS - 1)
.set META_SHIFT, (TILE_SHIFT + 3)

.macro MOE_DECODE_LOAD_BUCKET lbl_div, lbl_div_done
    s_cmp_eq_u32       s22, 1
    s_cbranch_scc0     \lbl_div
    v_mov_b32          v2, v1              ; tok = p
    v_mov_b32          v3, 0               ; slot = 0
    s_branch           \lbl_div_done
\lbl_div:
    v_mul_hi_u32       v2, v1, s26         ; tok = (p * mul) >> 32
    v_mul_lo_u32       v4, v2, s22
    v_sub_nc_u32       v3, v1, v4          ; slot = p - tok * n_used
\lbl_div_done:
    v_mul_lo_u32       v4, v3, s20
    v_mul_lo_u32       v5, v2, s21
    v_add_nc_u32       v4, v4, v5
    global_load_b32    v6, v4, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cmp_gt_u32       vcc_lo, s24, v6
    v_cndmask_b32      v7, s24, v6, vcc_lo ; bucket
    v_lshlrev_b32      v7, 2, v7
.endm

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

    ; Pass 0: Zero cnt[0..n_mats] and write_pos[0..n_mats]
    s_add_co_u32       s28, s24, 1
    v_mov_b32          v1, v0
    v_mov_b32          v2, 0
zero_lds_loop:
    v_cmp_gt_u32       vcc_lo, s28, v1
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    zero_lds_done
    v_lshlrev_b32      v3, 2, v1
    ds_store_b32       v3, v2
    v_add_nc_u32       v4, 4104, v3
    ds_store_b32       v4, v2
    v_add_nc_u32       v1, 256, v1
    s_mov_b32          exec_lo, s4
    s_branch           zero_lds_loop
zero_lds_done:
    s_mov_b32          exec_lo, s4
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    ; Pass 1: Histogram eid counts into cnt[bucket]
    v_mov_b32          v1, v0
    v_mov_b32          v10, 1
hist_loop:
    v_cmp_gt_u32       vcc_lo, s27, v1
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    hist_done
    MOE_DECODE_LOAD_BUCKET hist_div, hist_div_done
    ds_add_u32         v7, v10
    v_add_nc_u32       v1, 256, v1
    s_mov_b32          exec_lo, s4
    s_branch           hist_loop
hist_done:
    s_mov_b32          exec_lo, s4
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    ; Pass 2a: Prefix sum of ceil(cnt[b] / TILE_COLS) on thread 0
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    pass2a_done
    v_mov_b32          v1, 0
    v_mov_b32          v2, 0
prefix_loop:
    v_lshlrev_b32      v3, 2, v1
    ds_load_b32        v4, v3
    s_wait_dscnt       0
    v_add_nc_u32       v5, 2052, v3
    ds_store_b32       v5, v2
    v_add_nc_u32       v4, $(TILE_MASK), v4
    v_lshrrev_b32      v4, $(TILE_SHIFT), v4
    v_add_nc_u32       v2, v2, v4
    v_add_nc_u32       v1, 1, v1
    v_cmp_gt_u32       vcc_lo, s28, v1
    s_cmp_lg_u32       vcc_lo, 0
    s_cbranch_scc1     prefix_loop
    v_mov_b32          v5, 6156
    ds_store_b32       v5, v2
    s_wait_dscnt       0
pass2a_done:
    s_mov_b32          exec_lo, s4
    s_barrier_signal   -1
    s_barrier_wait     -1

    v_mov_b32          v5, 6156
    ds_load_b32        v2, v5
    s_wait_dscnt       0
    v_readfirstlane_b32 s29, v2

    ; Pass 2b: Write (eid, n_cols) header for every active tile
    v_mov_b32          v1, v0
init_active_loop:
    v_cmp_gt_u32       vcc_lo, s28, v1
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    init_active_done
    v_lshlrev_b32      v3, 2, v1
    ds_load_b32        v4, v3
    v_add_nc_u32       v5, 2052, v3
    ds_load_b32        v6, v5
    s_wait_dscnt       0
    v_mov_b32          v10, -2
    v_cmp_eq_u32       vcc_lo, s24, v1
    v_cndmask_b32      v8, v1, v10, vcc_lo
init_bucket_tiles:
    v_cmp_lt_u32       vcc_lo, 0, v4
    s_and_saveexec_b32 s5, vcc_lo
    s_cbranch_execz    init_bucket_done
    v_min_u32          v9, $(TILE_COLS), v4
    v_lshlrev_b32      v7, $(META_SHIFT), v6
    global_store_b64   v7, v[8:9], s[18:19] scope:SCOPE_CU
    v_sub_nc_u32       v4, v4, v9
    v_add_nc_u32       v6, 1, v6
    s_mov_b32          exec_lo, s5
    s_branch           init_bucket_tiles
init_bucket_done:
    s_mov_b32          exec_lo, s5
    v_add_nc_u32       v1, 256, v1
    s_mov_b32          exec_lo, s4
    s_branch           init_active_loop
init_active_done:
    s_mov_b32          exec_lo, s4

    ; Pass 2c: Mark trailing unused tiles with eid=-1, n_cols=0
    v_add_nc_u32       v1, s29, v0
    v_mov_b32          v8, -1
    v_mov_b32          v9, 0
init_empty_loop:
    v_cmp_gt_u32       vcc_lo, s25, v1
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    init_empty_done
    v_lshlrev_b32      v7, $(META_SHIFT), v1
    global_store_b64   v7, v[8:9], s[18:19] scope:SCOPE_CU
    v_add_nc_u32       v1, 256, v1
    s_mov_b32          exec_lo, s4
    s_branch           init_empty_loop
init_empty_done:
    s_mov_b32          exec_lo, s4

    ; Pass 3: Scatter packed_st = (tok << 16) | slot into tile_meta[t].packed_st[c]
    v_mov_b32          v1, v0
    v_mov_b32          v10, 1
scatter_loop:
    v_cmp_gt_u32       vcc_lo, s27, v1
    s_and_saveexec_b32 s4, vcc_lo
    s_cbranch_execz    scatter_done
    MOE_DECODE_LOAD_BUCKET scat_div, scat_div_done
    v_add_nc_u32       v8, 4104, v7
    ds_add_rtn_u32     v9, v8, v10
    v_add_nc_u32       v8, 2052, v7
    ds_load_b32        v11, v8
    s_wait_dscnt       0
    v_lshrrev_b32      v12, $(TILE_SHIFT), v9
    v_add_nc_u32       v11, v11, v12
    v_and_b32          v12, $(TILE_MASK), v9
    v_lshlrev_b32      v11, $(META_SHIFT), v11
    v_lshl_add_u32     v11, v12, 2, v11
    v_lshl_or_b32      v13, v2, 16, v3
    global_store_b32   v11, v13, s[18:19] offset:8 scope:SCOPE_CU
    v_add_nc_u32       v1, 256, v1
    s_mov_b32          exec_lo, s4
    s_branch           scatter_loop
scatter_done:
    s_mov_b32          exec_lo, s4
    s_wait_storecnt    0
    s_endpgm
