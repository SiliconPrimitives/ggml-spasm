; Shared RDNA4 (gfx1201) macros for 2D-Batched Vectorized RMS_NORM kernels

.macro RMS_ADD_PTR_OFF p_lo, p_hi, v_idx, s_stride, t_lo, t_hi
    v_mul_lo_u32       v9, \v_idx, \s_stride
    v_mul_hi_u32       v10, \v_idx, \s_stride
    v_readfirstlane_b32 \t_lo, v9
    v_readfirstlane_b32 \t_hi, v10
    s_add_co_u32       \p_lo, \p_lo, \t_lo
    s_add_co_ci_u32    \p_hi, \p_hi, \t_hi
.endm

.macro RMS_SUM_SQ_PAIR b0, b1, is_first=0
    .if \is_first
        v_mul_f32      v1, v\b0, v\b0
        v_mul_f32      v2, v\b1, v\b1
        .for _i, 1, 4
            v_fma_f32  v1, v$(\b0 + _i), v$(\b0 + _i), v1
            v_fma_f32  v2, v$(\b1 + _i), v$(\b1 + _i), v2
        .endfor
    .else
        .for _i, 0, 4
            v_fma_f32  v1, v$(\b0 + _i), v$(\b0 + _i), v1
            v_fma_f32  v2, v$(\b1 + _i), v$(\b1 + _i), v2
        .endfor
    .endif
.endm

.macro RMS_SUM_SQ_16
    RMS_SUM_SQ_PAIR    4, 8, 1
    RMS_SUM_SQ_PAIR    12, 16, 0
    v_add_f32          v1, v1, v2
.endm

.macro RMS_SUM_SQ_32
    RMS_SUM_SQ_PAIR    4, 8, 1
    RMS_SUM_SQ_PAIR    12, 16, 0
    RMS_SUM_SQ_PAIR    20, 24, 0
    RMS_SUM_SQ_PAIR    28, 32, 0
    v_add_f32          v1, v1, v2
.endm

.macro RMS_W32_SUM_DPP v_tmp, s_lo, s_hi, load_consts=1
    v_add_f32_dpp      v1, v1, v1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v1, v1, v1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v1, v1, v1 row_xmask:4
    v_add_f32_dpp      v1, v1, v1 row_xmask:8
    .if \load_consts
        s_mov_b32      \s_lo, 0x76543210
        s_mov_b32      \s_hi, 0xfedcba98
    .endif
    v_permlanex16_b32  \v_tmp, v1, \s_lo, \s_hi
    v_add_f32          v1, v1, \v_tmp
.endm

.macro RMS_WG256_LDS_REDUCE s_save, v_lane, v_off, lds_b, wait_sc=0
    v_lshrrev_b32      v2, 5, v0
    v_and_b32          \v_lane, 31, v0
    v_cmp_eq_u32       vcc_lo, 0, \v_lane
    s_and_saveexec_b32 \s_save, vcc_lo
    v_lshlrev_b32      \v_off, 2, v2
    ds_store_b32       \v_off, v1
    s_mov_b32          exec_lo, \s_save
    s_wait_dscnt       0
    .if \wait_sc
        s_wait_storecnt 0
    .endif
    s_barrier_signal   -1
    s_barrier_wait     -1

    v_mov_b32          v2, 0
    ds_load_b128       v[\lds_b:$(\lds_b + 3)], v2 offset:0
    ds_load_b128       v[$(\lds_b + 4):$(\lds_b + 7)], v2 offset:16
    s_wait_dscnt       0
    v_add_f32          v\lds_b,        v\lds_b,        v$(\lds_b + 1)
    v_add_f32          v$(\lds_b + 2), v$(\lds_b + 2), v$(\lds_b + 3)
    v_add_f32          v$(\lds_b + 4), v$(\lds_b + 4), v$(\lds_b + 5)
    v_add_f32          v$(\lds_b + 6), v$(\lds_b + 6), v$(\lds_b + 7)
    v_add_f32          v\lds_b,        v\lds_b,        v$(\lds_b + 2)
    v_add_f32          v$(\lds_b + 4), v$(\lds_b + 4), v$(\lds_b + 6)
    v_add_f32          v1,             v\lds_b,        v$(\lds_b + 4)
.endm

.macro RMS_DUAL_SCALE vb, n_pairs, r1=v1, r2=v2, rev=0
    .for _i, 0, \n_pairs
        .set _a, $(\vb + _i * 2)
        .set _b, $(\vb + _i * 2 + 1)
        .if \rev
            v_dual_mul_f32 v$(_a), \r1, v$(_a) :: v_dual_mul_f32 v$(_b), \r2, v$(_b)
        .else
            v_dual_mul_f32 v$(_a), v$(_a), \r1 :: v_dual_mul_f32 v$(_b), v$(_b), \r2
        .endif
    .endfor
.endm

.macro RMS_MUL_W vb, wb, n_regs
    .for _i, 0, \n_regs
        v_mul_f32      v$(\vb + _i), v$(\vb + _i), v$(\wb + _i)
    .endfor
.endm

.macro RMS_RSQRT_SCALE s_eps, s_inv, s_scale, v_eps=v2, v_copy=v2, do_copy=1
    v_mov_b32          \v_eps, \s_eps
    v_fma_f32          v1, v1, \s_inv, \v_eps
    v_rsq_f32          v1, v1
    v_mul_f32          v1, \s_scale, v1
  .if \do_copy
    v_mov_b32          \v_copy, v1
  .endif
.endm

.macro RMS_MASKED_LOAD_4 v_dst, v_off_base, c_off, s_nvec, s_save, p_lo, p_hi, src_lo=0, src_hi=0
    .for _v, \v_dst, $(\v_dst + 16)
        v_mov_b32      v$(_v), 0
    .endfor
    .if \c_off == 0
        v_lshlrev_b32  v3,  4, v0
        v_add_nc_u32   v$(\v_off_base + 1), 4096,  v3
        v_add_nc_u32   v$(\v_off_base + 2), 8192,  v3
        v_add_nc_u32   v$(\v_off_base + 3), 12288, v3
    .else
        s_add_co_u32   s\p_lo, s\src_lo, 16384
        s_add_co_ci_u32 s\p_hi, s\src_hi, 0
    .endif
    .for _c, 0, 4
        .set _off_v, $(_c == 0 ? 3 : \v_off_base + _c)
        .if (\c_off == 0) && (_c == 0)
            v_cmp_gt_u32 vcc_lo, \s_nvec, v0
        .else
            v_add_nc_u32 v2, $(\c_off + _c * 256), v0
            v_cmp_gt_u32 vcc_lo, \s_nvec, v2
        .endif
        s_and_saveexec_b32 \s_save, vcc_lo
        global_load_b128 v[$(\v_dst + _c * 4):$(\v_dst + _c * 4 + 3)], v$(_off_v), s[\p_lo:\p_hi] scope:SCOPE_CU
        s_mov_b32      exec_lo, \s_save
    .endfor
.endm

.macro RMS_GEN_SUM_PASS step, s_nvec, s_vend, s_ne00, s_idx, s_save, p_lo, p_hi, pfx=
    v_mov_b32          v1, 0
    s_cmp_eq_u32       \s_nvec, 0
    s_cbranch_scc1     \pfx()sum_vec_done

    s_mov_b32          \s_idx, 0
\pfx()sum_vec_loop:
    v_add_nc_u32       v2, \s_idx, v0
    v_cmp_gt_u32       vcc_lo, \s_nvec, v2
    s_and_saveexec_b32 \s_save, vcc_lo
    s_cbranch_execz    \pfx()sum_vec_skip
    v_lshlrev_b32      v3, 4, v2
    global_load_b128   v[4:7], v3, s[\p_lo:\p_hi] scope:SCOPE_CU
    s_wait_loadcnt     0
    .for _i, 4, 8
        v_fma_f32      v1, v$(_i), v$(_i), v1
    .endfor
\pfx()sum_vec_skip:
    s_mov_b32          exec_lo, \s_save
    s_add_co_u32       \s_idx, \s_idx, \step
    s_cmp_lt_u32       \s_idx, \s_nvec
    s_cbranch_scc1     \pfx()sum_vec_loop

\pfx()sum_vec_done:
    s_cmp_lt_u32       \s_vend, \s_ne00
    s_cbranch_scc0     \pfx()sum_tail_done
    v_add_nc_u32       v2, \s_vend, v0
    v_cmp_gt_u32       vcc_lo, \s_ne00, v2
    s_and_saveexec_b32 \s_save, vcc_lo
    s_cbranch_execz    \pfx()sum_tail_skip
    v_lshlrev_b32      v3, 2, v2
    global_load_b32    v4, v3, s[\p_lo:\p_hi] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_fma_f32          v1, v4, v4, v1
\pfx()sum_tail_skip:
    s_mov_b32          exec_lo, \s_save

\pfx()sum_tail_done:
.endm

.macro RMS_GEN_OUT_PASS step, s_nvec, s_vend, s_ne00, s_idx, s_save, src_lo, src_hi, dst_lo, dst_hi, has_w=0, w_lo=0, w_hi=0, copy_v12=0, scale_rev=1, pfx=
    s_cmp_eq_u32       \s_nvec, 0
    s_cbranch_scc1     \pfx()out_vec_done

    s_mov_b32          \s_idx, 0
\pfx()out_vec_loop:
    v_add_nc_u32       v2, \s_idx, v0
    v_cmp_gt_u32       vcc_lo, \s_nvec, v2
    s_and_saveexec_b32 \s_save, vcc_lo
    s_cbranch_execz    \pfx()out_vec_skip
    v_lshlrev_b32      v3, 4, v2
    global_load_b128   v[4:7], v3, s[\src_lo:\src_hi] scope:SCOPE_CU
  .if \has_w
    global_load_b128   v[8:11], v3, s[\w_lo:\w_hi] scope:SCOPE_CU
  .endif
    s_wait_loadcnt     0
  .if \copy_v12
    v_mov_b32          v12, v1
  .endif
    RMS_DUAL_SCALE     4, 2, v1, v12, \scale_rev
  .if \has_w
    RMS_MUL_W          4, 8, 4
  .endif
    global_store_b128  v3, v[4:7], s[\dst_lo:\dst_hi] scope:SCOPE_CU
\pfx()out_vec_skip:
    s_mov_b32          exec_lo, \s_save
    s_add_co_u32       \s_idx, \s_idx, \step
    s_cmp_lt_u32       \s_idx, \s_nvec
    s_cbranch_scc1     \pfx()out_vec_loop

\pfx()out_vec_done:
    s_cmp_lt_u32       \s_vend, \s_ne00
    s_cbranch_scc0     \pfx()out_tail_done
    v_add_nc_u32       v2, \s_vend, v0
    v_cmp_gt_u32       vcc_lo, \s_ne00, v2
    s_and_saveexec_b32 \s_save, vcc_lo
    s_cbranch_execz    \pfx()out_tail_skip
    v_lshlrev_b32      v3, 2, v2
    global_load_b32    v4, v3, s[\src_lo:\src_hi] scope:SCOPE_CU
  .if \has_w
    global_load_b32    v5, v3, s[\w_lo:\w_hi] scope:SCOPE_CU
  .endif
    s_wait_loadcnt     0
    v_mul_f32          v4, v4, v1
  .if \has_w
    v_mul_f32          v4, v4, v5
  .endif
    global_store_b32   v3, v4, s[\dst_lo:\dst_hi] scope:SCOPE_CU
\pfx()out_tail_skip:
    s_mov_b32          exec_lo, \s_save

\pfx()out_tail_done:
.endm
