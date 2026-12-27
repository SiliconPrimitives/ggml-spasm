; Shared macros for RDNA4 (gfx1201) WMMA FlashAttention-2 prefill kernels.
; Used by flash_attn_{f16,q8_0}_wmma_{128,256,512,576}.spasm.
.once

.macro FA4_LOAD_KERNARGS
    s_load_b128        s[4:7],   s[0:1], 0x00 scope:SCOPE_CU
    s_load_b128        s[8:11],  s[0:1], 0x10 scope:SCOPE_CU
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU
    s_load_b128        s[16:19], s[0:1], 0x30 scope:SCOPE_CU
    s_load_b128        s[20:23], s[0:1], 0x40 scope:SCOPE_CU
    s_load_b128        s[24:27], s[0:1], 0x50 scope:SCOPE_CU
    s_load_b128        s[28:31], s[0:1], 0x60 scope:SCOPE_CU
    s_load_b128        s[32:35], s[0:1], 0x70 scope:SCOPE_CU
    s_load_b128        s[36:39], s[0:1], 0x80 scope:SCOPE_CU
    s_load_b128        s[40:43], s[0:1], 0x90 scope:SCOPE_CU
    s_load_b128        s[44:47], s[0:1], 0xa0 scope:SCOPE_CU
    s_load_b128        s[76:79], s[0:1], 0xc0 scope:SCOPE_CU
    s_load_b128        s[80:83], s[0:1], 0xd0 scope:SCOPE_CU
    s_wait_kmcnt       0
.endm

.macro FA4_SDIV dst, num, den, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 \dst, v48
    s_mul_i32          s58, \dst, \den
    s_cmp_lt_u32       \num, s58
    s_cbranch_scc0     \lbl()_f1
    s_sub_co_u32       \dst, \dst, 1
    s_sub_co_u32       s58, s58, \den
\lbl()_f1:
    s_sub_co_u32       s59, \num, s58
    s_cmp_ge_u32       s59, \den
    s_cbranch_scc0     \lbl()_dn
    s_add_co_u32       \dst, \dst, 1
\lbl()_dn:
.endm

.macro FA4_SMOD dst, num, den, lbl
    v_cvt_f32_u32      v48, \num
    v_cvt_f32_u32      v49, \den
    v_rcp_f32          v49, v49
    v_mul_f32          v48, v48, v49
    v_cvt_u32_f32      v48, v48
    v_readfirstlane_b32 s58, v48
    s_mul_i32          s59, s58, \den
    s_cmp_lt_u32       \num, s59
    s_cbranch_scc0     \lbl()_f1
    s_sub_co_u32       s59, s59, \den
\lbl()_f1:
    s_sub_co_u32       \dst, \num, s59
    s_cmp_ge_u32       \dst, \den
    s_cbranch_scc0     \lbl()_dn
    s_sub_co_u32       \dst, \dst, \den
\lbl()_dn:
.endm

.macro FA4_PTR64_ADD plo, phi, idx, stride, tlo, thi
    v_mov_b32          v48, \idx
    v_mul_lo_u32       v49, v48, \stride
    v_mul_hi_u32       v50, v48, \stride
    v_readfirstlane_b32 \tlo, v49
    v_readfirstlane_b32 \thi, v50
    s_add_co_u32       \plo, \plo, \tlo
    s_add_co_ci_u32    \phi, \phi, \thi
.endm

.macro FA4_SETUP_HEADS_ALIBI_PTRS
    s_mov_b32          s67, 0x05040100
    s_mov_b32          s68, 0x07060302
    s_mov_b32          s69, 0xfc00fc00
    s_mov_b32          s70, 0x76543210
    s_mov_b32          s71, 0xfedcba98

    FA4_SDIV s52, s50, s21, ik2
    FA4_SDIV s53, s50, s22, iv2
    FA4_SDIV s54, s51, s23, ik3
    FA4_SDIV s55, s51, s24, iv3
    FA4_SMOD s56, s50, s25, im2
    FA4_SMOD s57, s51, s26, im3

    s_mov_b32          s60, 0x3f800000
    s_and_b32          s58, s27, 8
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     alibi_done
    s_cmp_lt_u32       s50, s32
    s_cbranch_scc0     alibi_hi
    s_add_co_u32       s58, s50, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s30, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
    s_branch           alibi_done
alibi_hi:
    s_sub_co_u32       s58, s50, s32
    s_lshl_b32         s58, s58, 1
    s_add_co_u32       s58, s58, 1
    v_cvt_f32_u32      v48, s58
    v_mul_f32          v48, s31, v48
    v_exp_f32          v48, v48
    v_readfirstlane_b32 s60, v48
alibi_done:

    FA4_PTR64_ADD s4,  s5,  s50, s34, s58, s59
    FA4_PTR64_ADD s4,  s5,  s51, s35, s58, s59
    FA4_PTR64_ADD s6,  s7,  s52, s37, s58, s59
    FA4_PTR64_ADD s6,  s7,  s54, s38, s58, s59
    FA4_PTR64_ADD s8,  s9,  s53, s40, s58, s59
    FA4_PTR64_ADD s8,  s9,  s55, s41, s58, s59
    FA4_PTR64_ADD s10, s11, s56, s43, s58, s59
    FA4_PTR64_ADD s10, s11, s57, s44, s58, s59
    FA4_PTR64_ADD s14, s15, s50, s45, s58, s59
    FA4_PTR64_ADD s14, s15, s51, s47, s58, s59

    s_and_b32          s58, s27, 128
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     bias_setup_done
    s_mul_i32          s58, s51, s18
    s_add_co_u32       s58, s58, s64
    FA4_PTR64_ADD s76, s77, s58, s81, s59, s65
    FA4_PTR64_ADD s76, s77, s50, s80, s59, s65
    FA4_PTR64_ADD s78, s79, s58, s82, s59, s65
bias_setup_done:
.endm

.macro FA4_ZERO_VREGS vfirst, vend
.for r, \vfirst, \vend
    v_mov_b32          v$(r), 0
.endr
.endm

.macro FA4_Q_LOAD_CHUNK qbase, off0, off1
    global_load_b128   v[40:43], v48, s[4:5] offset:$(\off0) scope:SCOPE_CU
    global_load_b128   v[44:47], v48, s[4:5] offset:$(\off1) scope:SCOPE_CU
    s_wait_loadcnt     0
    v_cvt_pk_rtz_f16_f32 v$(\qbase + 0), v40, v41
    v_cvt_pk_rtz_f16_f32 v$(\qbase + 1), v42, v43
    v_cvt_pk_rtz_f16_f32 v$(\qbase + 2), v44, v45
    v_cvt_pk_rtz_f16_f32 v$(\qbase + 3), v46, v47
.endm

.macro FA4_Q_LOAD_CHUNKS nchunks, dim_sreg
.for c, 0, \nchunks
.if c > 0
    s_cmp_ge_u32       $(c * 16), \dim_sreg
    s_cbranch_scc1     q_preload_done
.endif
    FA4_Q_LOAD_CHUNK $(56 + c * 4), $(c * 64), $(c * 64 + 16)
.endr
.endm

.macro FA4_MASK_TAIL_PAIR dst_idx, k0, k1, off0, off1
    v_mov_b32          v49, 0xfc00
    v_mov_b32          v50, 0xfc00
    v_add_nc_u32       v51, $(\k0), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v49, v15, s[10:11] offset:$(\off0) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    v_add_nc_u32       v51, $(\k1), v48
    v_cmp_gt_u32       vcc_lo, s19, v51
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v50, v15, s[10:11] offset:$(\off1) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    s_wait_loadcnt     0
    v_perm_b32         v$(\dst_idx), v50, v49, s67
.endm

.macro FA4_MASK_ACTIVE_BARRIER lds_off
    v_cmp_ne_u32       vcc_lo, 0, v48
    v_mov_b32          v49, vcc_lo
    v_cmp_eq_u32       vcc_lo, 0, v1
    s_and_saveexec_b32 s65, vcc_lo
    s_lshl_b32         s58, s48, 2
    v_mov_b32          v50, s58
    ds_store_b32       v50, v49 offset:$(\lds_off)
    s_mov_b32          exec_lo, s65
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1
    v_mov_b32          v50, 0
    ds_load_b32        v48, v50 offset:$(\lds_off)
    ds_load_b32        v49, v50 offset:$(\lds_off + 4)
    ds_load_b32        v51, v50 offset:$(\lds_off + 8)
    ds_load_b32        v52, v50 offset:$(\lds_off + 12)
    s_wait_dscnt       0
    v_or_b32           v48, v48, v49
    v_or_b32           v51, v51, v52
    v_or_b32           v48, v48, v51
    v_readfirstlane_b32 s58, v48
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc0     mask_skip_done
    s_barrier_signal   -1
    s_barrier_wait     -1
    s_branch           kv_tile_next
mask_skip_done:
.endm

.macro FA4_K_Q8_BODY gmem_off, lds_off
    v_mov_b32          v44, 0
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v44, v12, s[6:7] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b64    v[45:46], v52, s[6:7] offset:$(\gmem_off) scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s66
    v_cvt_f32_f16      v44, v44
    v_mov_b32          v47, v44
    v_bfe_i32          v16, v45, 0, 8
    v_bfe_i32          v17, v45, 8, 8
    v_bfe_i32          v18, v45, 16, 8
    v_ashrrev_i32      v19, 24, v45
    v_bfe_i32          v20, v46, 0, 8
    v_bfe_i32          v21, v46, 8, 8
    v_bfe_i32          v22, v46, 16, 8
    v_ashrrev_i32      v23, 24, v46
.for r, 16, 24
    v_cvt_f32_i32      v$(r), v$(r)
.endr
    v_dual_mul_f32     v16, v44, v16 :: v_dual_mul_f32 v17, v47, v17
    v_dual_mul_f32     v18, v44, v18 :: v_dual_mul_f32 v19, v47, v19
    v_dual_mul_f32     v20, v44, v20 :: v_dual_mul_f32 v21, v47, v21
    v_dual_mul_f32     v22, v44, v22 :: v_dual_mul_f32 v23, v47, v23
    v_cvt_pk_rtz_f16_f32 v40, v16, v17
    v_cvt_pk_rtz_f16_f32 v41, v18, v19
    v_cvt_pk_rtz_f16_f32 v42, v20, v21
    v_cvt_pk_rtz_f16_f32 v43, v22, v23
    ds_store_b128      v10, v[40:43] offset:$(\lds_off)
.endm

.macro FA4_K_Q4_BODY gmem_off, lds_off
    v_mov_b32          v44, 0
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v44, v12, s[6:7] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b64    v[45:46], v52, s[6:7] offset:$(\gmem_off) scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s66
    v_cvt_f32_f16      v44, v44
    v_mov_b32          v47, v44
    v_lshrrev_b32      v45, v53, v45
    v_lshrrev_b32      v46, v53, v46
    v_and_b32          v16, 15, v45
    v_bfe_u32          v17, v45, 8, 4
    v_bfe_u32          v18, v45, 16, 4
    v_bfe_u32          v19, v45, 24, 4
    v_and_b32          v20, 15, v46
    v_bfe_u32          v21, v46, 8, 4
    v_bfe_u32          v22, v46, 16, 4
    v_bfe_u32          v23, v46, 24, 4
.for r, 16, 24
    v_add_nc_u32       v$(r), -8, v$(r)
.endr
.for r, 16, 24
    v_cvt_f32_i32      v$(r), v$(r)
.endr
    v_dual_mul_f32     v16, v44, v16 :: v_dual_mul_f32 v17, v47, v17
    v_dual_mul_f32     v18, v44, v18 :: v_dual_mul_f32 v19, v47, v19
    v_dual_mul_f32     v20, v44, v20 :: v_dual_mul_f32 v21, v47, v21
    v_dual_mul_f32     v22, v44, v22 :: v_dual_mul_f32 v23, v47, v23
    v_cvt_pk_rtz_f16_f32 v40, v16, v17
    v_cvt_pk_rtz_f16_f32 v41, v18, v19
    v_cvt_pk_rtz_f16_f32 v42, v20, v21
    v_cvt_pk_rtz_f16_f32 v43, v22, v23
    ds_store_b128      v10, v[40:43] offset:$(\lds_off)
.endm

.macro FA4_K_F16_BODY blk_idx, col_off, byte_off, has_bf16
    v_mov_b32          v40, 0
    v_mov_b32          v41, 0
    v_mov_b32          v42, 0
    v_mov_b32          v43, 0
    v_add_nc_u32       v50, $(\col_off), v49
    v_cmp_gt_u32       vcc_lo, s16, v50
    s_and_saveexec_b32 s65, vcc_lo
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b128   v[40:43], v12, s[6:7] offset:$(\byte_off) scope:SCOPE_CU
    s_wait_loadcnt     0
    s_mov_b32          exec_lo, s66
.if \has_bf16
    s_and_b32          s58, s27, 256
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     k_bf16_skip_$(\blk_idx)
.for r, 40, 44
    v_lshlrev_b32      v51, 16, v$(r)
    v_and_b32          v52, 0xffff0000, v$(r)
    v_cvt_pk_rtz_f16_f32 v$(r), v51, v52
.endr
k_bf16_skip_$(\blk_idx):
.endif
    ds_store_b128      v10, v[40:43] offset:$(\byte_off)
    s_mov_b32          exec_lo, s65
.endm

.macro FA4_V_Q8_BODY gmem_off, lds_off, lds_stride
    v_mov_b32          v40, 0
    v_mov_b32          v42, 0
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v40, v13, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b32    v41, v52, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    v_cmp_gt_u32       vcc_lo, s19, v49
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v42, v14, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b32    v43, v53, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    s_wait_loadcnt     0
    v_cvt_f32_f16      v40, v40
    v_cvt_f32_f16      v42, v42
    v_mov_b32          v47, v40
    v_mov_b32          v51, v42
    v_bfe_i32          v32, v41, 0, 8
    v_bfe_i32          v33, v41, 8, 8
    v_bfe_i32          v34, v41, 16, 8
    v_ashrrev_i32      v35, 24, v41
    v_bfe_i32          v36, v43, 0, 8
    v_bfe_i32          v37, v43, 8, 8
    v_bfe_i32          v38, v43, 16, 8
    v_ashrrev_i32      v39, 24, v43
.for r, 32, 40
    v_cvt_f32_i32      v$(r), v$(r)
.endr
    v_dual_mul_f32     v32, v40, v32 :: v_dual_mul_f32 v33, v47, v33
    v_dual_mul_f32     v34, v40, v34 :: v_dual_mul_f32 v35, v47, v35
    v_dual_mul_f32     v36, v42, v36 :: v_dual_mul_f32 v37, v51, v37
    v_dual_mul_f32     v38, v42, v38 :: v_dual_mul_f32 v39, v51, v39
    v_cvt_pk_rtz_f16_f32 v32, v32, v33
    v_cvt_pk_rtz_f16_f32 v33, v34, v35
    v_cvt_pk_rtz_f16_f32 v34, v36, v37
    v_cvt_pk_rtz_f16_f32 v35, v38, v39
    v_perm_b32         v36, v34, v32, s67
    v_perm_b32         v37, v34, v32, s68
    v_perm_b32         v38, v35, v33, s67
    v_perm_b32         v39, v35, v33, s68
    ds_store_b32       v11, v36 offset:$(\lds_off + 0 * \lds_stride)
    ds_store_b32       v11, v37 offset:$(\lds_off + 1 * \lds_stride)
    ds_store_b32       v11, v38 offset:$(\lds_off + 2 * \lds_stride)
    ds_store_b32       v11, v39 offset:$(\lds_off + 3 * \lds_stride)
.endm

.macro FA4_V_Q4_BODY gmem_off, lds_off, lds_stride
    v_mov_b32          v40, 0
    v_mov_b32          v42, 0
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v40, v13, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b32    v41, v52, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    v_cmp_gt_u32       vcc_lo, s19, v49
    s_and_saveexec_b32 s66, vcc_lo
    global_load_u16    v42, v14, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    global_load_b32    v43, v53, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    s_wait_loadcnt     0
    v_cvt_f32_f16      v40, v40
    v_cvt_f32_f16      v42, v42
    v_mov_b32          v47, v40
    v_mov_b32          v51, v42
    v_lshrrev_b32      v41, v54, v41
    v_lshrrev_b32      v43, v54, v43
    v_and_b32          v32, 15, v41
    v_bfe_u32          v33, v41, 8, 4
    v_bfe_u32          v34, v41, 16, 4
    v_bfe_u32          v35, v41, 24, 4
    v_and_b32          v36, 15, v43
    v_bfe_u32          v37, v43, 8, 4
    v_bfe_u32          v38, v43, 16, 4
    v_bfe_u32          v39, v43, 24, 4
.for r, 32, 40
    v_add_nc_u32       v$(r), -8, v$(r)
.endr
.for r, 32, 40
    v_cvt_f32_i32      v$(r), v$(r)
.endr
    v_dual_mul_f32     v32, v40, v32 :: v_dual_mul_f32 v33, v47, v33
    v_dual_mul_f32     v34, v40, v34 :: v_dual_mul_f32 v35, v47, v35
    v_dual_mul_f32     v36, v42, v36 :: v_dual_mul_f32 v37, v51, v37
    v_dual_mul_f32     v38, v42, v38 :: v_dual_mul_f32 v39, v51, v39
    v_cvt_pk_rtz_f16_f32 v32, v32, v33
    v_cvt_pk_rtz_f16_f32 v33, v34, v35
    v_cvt_pk_rtz_f16_f32 v34, v36, v37
    v_cvt_pk_rtz_f16_f32 v35, v38, v39
    v_perm_b32         v36, v34, v32, s67
    v_perm_b32         v37, v34, v32, s68
    v_perm_b32         v38, v35, v33, s67
    v_perm_b32         v39, v35, v33, s68
    ds_store_b32       v11, v36 offset:$(\lds_off + 0 * \lds_stride)
    ds_store_b32       v11, v37 offset:$(\lds_off + 1 * \lds_stride)
    ds_store_b32       v11, v38 offset:$(\lds_off + 2 * \lds_stride)
    ds_store_b32       v11, v39 offset:$(\lds_off + 3 * \lds_stride)
.endm

.macro FA4_V_F16_BODY blk_idx, col_off, gmem_off, lds_off, lds_stride, has_bf16
    v_mov_b32          v32, 0
    v_mov_b32          v33, 0
    v_mov_b32          v34, 0
    v_mov_b32          v35, 0
    v_add_nc_u32       v51, $(\col_off), v50
    v_cmp_gt_u32       vcc_lo, s17, v51
    s_and_saveexec_b32 s65, vcc_lo
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b64    v[32:33], v13, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    v_cmp_gt_u32       vcc_lo, s19, v49
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b64    v[34:35], v14, s[8:9] offset:$(\gmem_off) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
    s_wait_loadcnt     0
.if \has_bf16
    s_and_b32          s58, s27, 512
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     v_bf16_skip_$(\blk_idx)
.for r, 32, 36
    v_lshlrev_b32      v40, 16, v$(r)
    v_and_b32          v41, 0xffff0000, v$(r)
    v_cvt_pk_rtz_f16_f32 v$(r), v40, v41
.endr
v_bf16_skip_$(\blk_idx):
.endif
    v_perm_b32         v36, v34, v32, s67
    v_perm_b32         v37, v34, v32, s68
    v_perm_b32         v38, v35, v33, s67
    v_perm_b32         v39, v35, v33, s68
    ds_store_b32       v11, v36 offset:$(\lds_off + 0 * \lds_stride)
    ds_store_b32       v11, v37 offset:$(\lds_off + 1 * \lds_stride)
    ds_store_b32       v11, v38 offset:$(\lds_off + 2 * \lds_stride)
    ds_store_b32       v11, v39 offset:$(\lds_off + 3 * \lds_stride)
    s_mov_b32          exec_lo, s65
.endm

.macro FA4_SOFTCAP_RANGE vfirst, vend
    s_and_b32          s58, s27, 2
    s_cmp_eq_u32       s58, 0
    s_cbranch_scc1     softcap_done
.for r, \vfirst, \vend
    v_and_b32          v48, 0x7fffffff, v$(r)
    v_and_b32          v49, 0x80000000, v$(r)
    v_mul_f32          v48, 0xc038aa3b, v48
    v_exp_f32          v48, v48
    v_sub_f32          v50, 1.0, v48
    v_add_f32          v48, 1.0, v48
    v_rcp_f32          v48, v48
    v_mul_f32          v$(r), v50, v48
    v_or_b32           v$(r), v$(r), v49
    v_mul_f32          v$(r), s29, v$(r)
.endr
softcap_done:
.endm

.macro FA4_MASK_APPLY_PAIRS npairs
.for p, 0, \npairs
    v_cvt_f32_f16      v48, v$(32 + p)
    v_lshrrev_b32      v49, 16, v$(32 + p)
    v_cvt_f32_f16      v49, v49
    v_fma_f32          v$(16 + p * 2), s60, v48, v$(16 + p * 2)
    v_fma_f32          v$(16 + p * 2 + 1), s60, v49, v$(16 + p * 2 + 1)
.endr
.endm

.macro FA4_TAIL_CLAMP_8 vbase, k_off
.for i, 0, 8
    v_add_nc_u32       v50, $(\k_off + i), v48
    v_cmp_gt_u32       vcc_lo, s19, v50
    v_cndmask_b32      v$(\vbase + i), v49, v$(\vbase + i), vcc_lo
.endr
.endm

.macro FA4_BIAS_FAST_8 sbase, bi_off0, bi_off1
    global_load_b128   v[40:43], v53, s[78:79] offset:$(\bi_off0) scope:SCOPE_CU
    global_load_b128   v[44:47], v53, s[78:79] offset:$(\bi_off1) scope:SCOPE_CU
    s_wait_loadcnt     0
.for i, 0, 8
    v_lshl_add_u32     v$(40 + i), v$(40 + i), 2, v52
.endr
.for i, 0, 8
    global_load_b32    v$(32 + i), v$(40 + i), s[76:77] scope:SCOPE_CU
.endr
    s_wait_loadcnt     0
.for i, 0, 8
    v_fma_f32          v$(\sbase + i), s60, v$(32 + i), v$(\sbase + i)
.endr
.endm

.macro FA4_BIAS_TAIL_8 sbase, k_off, bi_off
.for i, 0, 8
    v_mov_b32          v$(32 + i), 0
.endr
.for i, 0, 8
    v_add_nc_u32       v48, $(\k_off + i), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(40 + i), v53, s[78:79] offset:$(\bi_off + i * 4) scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
.endr
    s_wait_loadcnt     0
.for i, 0, 8
    v_lshl_add_u32     v$(40 + i), v$(40 + i), 2, v52
.endr
.for i, 0, 8
    v_add_nc_u32       v48, $(\k_off + i), v54
    v_cmp_gt_u32       vcc_lo, s19, v48
    s_and_saveexec_b32 s66, vcc_lo
    global_load_b32    v$(32 + i), v$(40 + i), s[76:77] scope:SCOPE_CU
    s_mov_b32          exec_lo, s66
.endr
    s_wait_loadcnt     0
.for i, 0, 8
    v_fma_f32          v$(\sbase + i), s60, v$(32 + i), v$(\sbase + i)
.endr
.endm

.macro FA4_O_SCALE_TILES obase, ntiles, dim_sreg, done_lbl
.for t, 0, \ntiles
.if t > 0
    s_cmp_ge_u32       $(t * 16), \dim_sreg
    s_cbranch_scc1     \done_lbl
.endif
    v_dual_mul_f32     v$(\obase + t * 8 + 0), v50, v$(\obase + t * 8 + 0) :: v_dual_mul_f32 v$(\obase + t * 8 + 1), v51, v$(\obase + t * 8 + 1)
    v_dual_mul_f32     v$(\obase + t * 8 + 2), v50, v$(\obase + t * 8 + 2) :: v_dual_mul_f32 v$(\obase + t * 8 + 3), v51, v$(\obase + t * 8 + 3)
    v_dual_mul_f32     v$(\obase + t * 8 + 4), v50, v$(\obase + t * 8 + 4) :: v_dual_mul_f32 v$(\obase + t * 8 + 5), v51, v$(\obase + t * 8 + 5)
    v_dual_mul_f32     v$(\obase + t * 8 + 6), v50, v$(\obase + t * 8 + 6) :: v_dual_mul_f32 v$(\obase + t * 8 + 7), v51, v$(\obase + t * 8 + 7)
.endr
.endm

.macro FA4_O_STORE_TILES obase, ntiles, dim_sreg
.for t, 0, \ntiles
.if t > 0
    s_cmp_ge_u32       $(t * 16), \dim_sreg
    s_cbranch_scc1     epilogue_store_done
.endif
    v_dual_mul_f32     v$(\obase + t * 8 + 0), v50, v$(\obase + t * 8 + 0) :: v_dual_mul_f32 v$(\obase + t * 8 + 1), v51, v$(\obase + t * 8 + 1)
    v_dual_mul_f32     v$(\obase + t * 8 + 2), v50, v$(\obase + t * 8 + 2) :: v_dual_mul_f32 v$(\obase + t * 8 + 3), v51, v$(\obase + t * 8 + 3)
    v_dual_mul_f32     v$(\obase + t * 8 + 4), v50, v$(\obase + t * 8 + 4) :: v_dual_mul_f32 v$(\obase + t * 8 + 5), v51, v$(\obase + t * 8 + 5)
    v_dual_mul_f32     v$(\obase + t * 8 + 6), v50, v$(\obase + t * 8 + 6) :: v_dual_mul_f32 v$(\obase + t * 8 + 7), v51, v$(\obase + t * 8 + 7)
    global_store_b128  v48, v[$(\obase + t * 8 + 0):$(\obase + t * 8 + 3)], s[14:15] offset:$(t * 64) scope:SCOPE_CU
    global_store_b128  v48, v[$(\obase + t * 8 + 4):$(\obase + t * 8 + 7)], s[14:15] offset:$(t * 64 + 16) scope:SCOPE_CU
.endr
.endm

.macro FA4_EXP_SUM_RANGE vfirst, vend
.for r, \vfirst, \vend
    v_fma_f32          v$(r), v$(r), 0x3fb8aa3b, v54
    v_exp_f32          v$(r), v$(r)
    v_cndmask_b32      v$(r), v$(r), v52, vcc_lo
    v_add_f32          v51, v51, v$(r)
.endr
.endm
