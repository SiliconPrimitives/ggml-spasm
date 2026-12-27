; Shared RDNA4 (gfx1201) implementation for 2D-Batched Fused [RMS_NORM + [MUL]] + ROPE/MROPE -> F32/F16/Q8_0
; Caller must set:
;   IS_MROPE : 0 (RoPE with single-pass register-cached fast paths) or 1 (MRoPE/IMRoPE)
;   DST_FMT  : 0 (F32), 1 (F16 SET_ROWS), 2 (Q8_0 SET_ROWS, requires .lds 4096)

.macro RF_ADD_PTR p_lo, p_hi, v_idx, s_stride
    v_mul_lo_u32       v11, \v_idx, \s_stride
    v_mul_hi_u32       v12, \v_idx, \s_stride
    v_readfirstlane_b32 s4, v11
    v_readfirstlane_b32 s5, v12
    s_add_co_u32       \p_lo, \p_lo, s4
    s_add_co_ci_u32    \p_hi, \p_hi, s5
.endm

.macro RF_FAST_ROT_PAIR pfx, idx, va, vb
    .if \idx == 0
        v_mov_b32      v1, v0
    .else
        v_add_nc_u32   v1, $(\idx * 32), v0
    .endif
    v_cvt_f32_u32      v14, v1
    v_mul_f32          v2, s39, v14
    v_exp_f32          v2, v2
    v_mul_f32          v2, v15, v2         ; theta_extrap
    s_and_b32          s55, s31, 2
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     \pfx()_\idx()_noff
    v_lshlrev_b32      v4, 2, v1
    global_load_b32    v5, v4, s[22:23] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_rcp_f32          v5, v5
    v_mul_f32          v2, v2, v5
\pfx()_\idx()_noff:
    v_mul_f32          v4, s38, v2         ; theta_interp
    s_and_b32          s55, s31, 4
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     \pfx()_\idx()_noyarn
    v_subrev_f32       v5, s44, v14
    v_mul_f32          v5, s45, v5
    v_med3_num_f32     v5, v5, 0, 1.0
    v_sub_f32          v5, 1.0, v5
    v_mul_f32          v5, s42, v5
    v_sub_f32          v2, v2, v4
    v_fma_f32          v4, v5, v2, v4
\pfx()_\idx()_noyarn:
    v_mul_f32          v2, 0x3e22f983, v4
    v_cvt_i32_f32      v4, v2
    v_cvt_f32_i32      v4, v4
    v_sub_f32          v2, v2, v4
    v_cos_f32          v5, v2
    v_sin_f32          v6, v2
    v_mul_f32          v5, s43, v5         ; cos * mscale_eff
    v_mul_f32          v6, s43, v6         ; sin * mscale_eff
    v_mul_f32          v7, \va, v5
    v_mul_f32          v8, \vb, v6
    v_sub_f32          v7, v7, v8
    v_mul_f32          v8, \va, v6
    v_fma_f32          \vb, \vb, v5, v8
    v_mov_b32          \va, v7
.endm

.macro RF_FAST_STORE_RANGE b0, b1
    .for _i, \b0, \b1
        .if DST_FMT == 0
            global_store_b32 v3, v$(16 + _i), s[18:19] offset:$(_i * 128) scope:SCOPE_CU
        .elseif DST_FMT == 1
            v_cvt_f16_f32    v$(16 + _i), v$(16 + _i)
            global_store_b16 v9, v$(16 + _i), s[18:19] offset:$(_i * 64) scope:SCOPE_CU
        .else
            ds_store_b32     v3, v$(16 + _i) offset:$(_i * 128)
        .endif
    .endfor
.endm

    s_load_b512        s[16:31], s[0:1], 0x0  scope:SCOPE_CU
    s_load_b512        s[32:47], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0

    s_and_b32          s48, ttmp7, 0xffff  ; tok (i2)

    ; ptr_src += head * src_nb1 + tok * src_nb2
    v_mov_b32          v10, ttmp9
    RF_ADD_PTR         s16, s17, v10, s32
    v_mov_b32          v9, s48
    RF_ADD_PTR         s16, s17, v9,  s33

.if DST_FMT == 0
    ; ptr_dst += head * dst_nb1 (s34) + tok * dst_nb2 (s35)
    RF_ADD_PTR         s18, s19, v10, s34
    RF_ADD_PTR         s18, s19, v9,  s35
.else
    ; SET_ROWS: load row_dst_idx = *(u32*)(ptr_idx + tok * idx_nb0)
    .if IS_MROPE
        s_mul_i32      s4, s48, s46
    .else
        s_mul_i32      s4, s48, s37
    .endif
    s_add_co_u32       s26, s26, s4
    s_add_co_ci_u32    s27, s27, 0
    s_load_b32         s6, s[26:27], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_mov_b32          v13, s6
    RF_ADD_PTR         s18, s19, v13, s34
    RF_ADD_PTR         s18, s19, v10, s35
.endif

.if !IS_MROPE
    ; --- Fast single-pass register-cached dispatch check ---
    s_cmp_eq_u32       s30, 0
    s_cbranch_scc0     general_path
    s_cmp_eq_u32       s28, 128
    s_cbranch_scc1     fast_chk_dims
    s_cmp_eq_u32       s28, 256
    s_cbranch_scc1     fast_chk_dims
    s_cmp_eq_u32       s28, 512
    s_cbranch_scc0     general_path
fast_chk_dims:
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     fast_enter
    s_and_b32          s55, s31, 1         ; NEOX required
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     general_path
    s_cmp_le_u32       s29, s28
    s_cbranch_scc0     general_path
    s_cmp_eq_u32       s29, 64
    s_cbranch_scc1     fast_enter
    s_cmp_eq_u32       s29, 128
    s_cbranch_scc1     fast_enter
    s_cmp_eq_u32       s29, 256
    s_cbranch_scc0     general_path

fast_enter:
    v_lshlrev_b32      v3, 2, v0
    .for _i, 0, 4
        global_load_b32 v$(16 + _i), v3, s[16:17] offset:$(_i * 128) scope:SCOPE_CU
    .endfor
    s_cmp_eq_u32       s28, 128
    s_cbranch_scc1     fast_loaded
    .for _i, 4, 8
        global_load_b32 v$(16 + _i), v3, s[16:17] offset:$(_i * 128) scope:SCOPE_CU
    .endfor
    s_cmp_eq_u32       s28, 256
    s_cbranch_scc1     fast_loaded
    .for _i, 8, 16
        global_load_b32 v$(16 + _i), v3, s[16:17] offset:$(_i * 128) scope:SCOPE_CU
    .endfor
fast_loaded:
    s_wait_loadcnt     0

    ; Optional RMS_NORM in registers
    s_mov_b32          s49, 0x3f800000
    s_and_b32          s55, s31, 8
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     fast_rms_done
    v_mul_f32          v1, v16, v16
    v_mul_f32          v2, v17, v17
    v_fma_f32          v1, v18, v18, v1
    v_fma_f32          v2, v19, v19, v2
    s_cmp_eq_u32       s28, 128
    s_cbranch_scc1     fast_rms_reduce
    .for _i, 0, 2
        v_fma_f32      v1, v$(20 + _i * 2), v$(20 + _i * 2), v1
        v_fma_f32      v2, v$(21 + _i * 2), v$(21 + _i * 2), v2
    .endfor
    s_cmp_eq_u32       s28, 256
    s_cbranch_scc1     fast_rms_reduce
    .for _i, 0, 4
        v_fma_f32      v1, v$(24 + _i * 2), v$(24 + _i * 2), v1
        v_fma_f32      v2, v$(25 + _i * 2), v$(25 + _i * 2), v2
    .endfor
fast_rms_reduce:
    v_add_f32          v1, v1, v2
    v_add_f32_dpp      v1, v1, v1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v1, v1, v1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v1, v1, v1 row_xmask:4
    v_add_f32_dpp      v1, v1, v1 row_xmask:8
    s_mov_b32          s4, 0x76543210
    s_mov_b32          s5, 0xfedcba98
    v_permlanex16_b32  v2, v1, s4, s5
    v_add_f32          v1, v1, v2
    v_mov_b32          v4, s40
    v_fma_f32          v1, v1, s41, v4
    v_rsq_f32          v1, v1
    v_readfirstlane_b32 s49, v1
fast_rms_done:

    ; Multiply cached values by rsqrt (and optional weight w)
    s_and_b32          s55, s31, 16
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     fast_no_w
    .for _i, 0, 4
        global_load_b32 v$(32 + _i), v3, s[24:25] offset:$(_i * 128) scope:SCOPE_CU
    .endfor
    .for _i, 0, 4
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor
    s_cmp_eq_u32       s28, 128
    s_cbranch_scc1     fast_w_128
    .for _i, 4, 8
        global_load_b32 v$(32 + _i), v3, s[24:25] offset:$(_i * 128) scope:SCOPE_CU
    .endfor
    .for _i, 4, 8
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor
    s_wait_loadcnt     0
    .for _i, 0, 8
        v_mul_f32      v$(16 + _i), v$(16 + _i), v$(32 + _i)
    .endfor
    s_cmp_eq_u32       s28, 256
    s_cbranch_scc1     fast_scale_done
    .for _i, 0, 8
        global_load_b32 v$(32 + _i), v3, s[24:25] offset:$((8 + _i) * 128) scope:SCOPE_CU
    .endfor
    .for _i, 8, 16
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor
    s_wait_loadcnt     0
    .for _i, 0, 8
        v_mul_f32      v$(24 + _i), v$(24 + _i), v$(32 + _i)
    .endfor
    s_branch           fast_scale_done
fast_w_128:
    s_wait_loadcnt     0
    .for _i, 0, 4
        v_mul_f32      v$(16 + _i), v$(16 + _i), v$(32 + _i)
    .endfor
    s_branch           fast_scale_done

fast_no_w:
    s_and_b32          s55, s31, 8
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     fast_scale_done
    .for _i, 0, 4
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor
    s_cmp_eq_u32       s28, 128
    s_cbranch_scc1     fast_scale_done
    .for _i, 4, 8
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor
    s_cmp_eq_u32       s28, 256
    s_cbranch_scc1     fast_scale_done
    .for _i, 8, 16
        v_mul_f32      v$(16 + _i), s49, v$(16 + _i)
    .endfor

fast_scale_done:
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     fast_store

    s_mul_i32          s4, s48, s36
    s_add_co_u32       s20, s20, s4
    s_add_co_ci_u32    s21, s21, 0
    s_load_b32         s4, s[20:21], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_cvt_f32_i32      v15, s4             ; pos

    s_cmp_eq_u32       s29, 64
    s_cbranch_scc1     fast_rot_64
    s_cmp_eq_u32       s29, 128
    s_cbranch_scc1     fast_rot_128

    ; NEOX n_dims == 256
    .for _p, 0, 4
        RF_FAST_ROT_PAIR fr256, $(_p), v$(16 + _p), v$(20 + _p)
    .endfor
    s_branch           fast_store

fast_rot_128:
    .for _p, 0, 2
        RF_FAST_ROT_PAIR fr128, $(_p), v$(16 + _p), v$(18 + _p)
    .endfor
    s_branch           fast_store

fast_rot_64:
    RF_FAST_ROT_PAIR   fr64, 0, v16, v17

fast_store:
    .if DST_FMT == 1
        v_lshlrev_b32  v9, 1, v0
    .endif
    RF_FAST_STORE_RANGE 0, 4
    s_cmp_eq_u32       s28, 128
    .if DST_FMT == 2
        s_cbranch_scc1 q8_quantize
    .else
        s_cbranch_scc1 fast_end
    .endif
    RF_FAST_STORE_RANGE 4, 8
    s_cmp_eq_u32       s28, 256
    .if DST_FMT == 2
        s_cbranch_scc1 q8_quantize
    .else
        s_cbranch_scc1 fast_end
    .endif
    RF_FAST_STORE_RANGE 8, 16
    .if DST_FMT == 2
        s_branch       q8_quantize
    .else
fast_end:
        s_wait_storecnt 0
        s_endpgm
    .endif

general_path:
.endif

    ; Optional RMS_NORM pass (flags bit 3 = has_rms)
    s_mov_b32          s49, 0x3f800000
    s_and_b32          s55, s31, 8
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     rms_done

    v_mov_b32          v1, 0
    s_mov_b32          s51, 0
rms_loop:
    v_add_nc_u32       v2, s51, v0
    v_cmp_gt_u32       vcc_lo, s28, v2
    s_and_saveexec_b32 s52, vcc_lo
    s_cbranch_execz    rms_skip
    v_lshlrev_b32      v3, 2, v2
    global_load_b32    v4, v3, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_fma_f32          v1, v4, v4, v1
rms_skip:
    s_mov_b32          exec_lo, s52
    s_add_co_u32       s51, s51, 32
    s_cmp_lt_u32       s51, s28
    s_cbranch_scc1     rms_loop

    v_add_f32_dpp      v1, v1, v1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v1, v1, v1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v1, v1, v1 row_xmask:4
    v_add_f32_dpp      v1, v1, v1 row_xmask:8
    s_mov_b32          s4, 0x76543210
    s_mov_b32          s5, 0xfedcba98
    v_permlanex16_b32  v2, v1, s4, s5
    v_add_f32          v1, v1, v2
    v_mov_b32          v3, s40
    v_fma_f32          v1, v1, s41, v3
    v_rsq_f32          v1, v1
    v_readfirstlane_b32 s49, v1
rms_done:

    s_lshr_b32         s50, s29, 1
    s_cmp_eq_u32       s50, 0
    s_cbranch_scc1     rot_done

.if !IS_MROPE
    ; Load pos[tok]
    s_mul_i32          s4, s48, s36
    s_add_co_u32       s20, s20, s4
    s_add_co_ci_u32    s21, s21, 0
    s_load_b32         s4, s[20:21], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    v_cvt_f32_i32      v15, s4

    s_mov_b32          s51, 0
rot_loop:
    v_add_nc_u32       v1, s51, v0
    v_cmp_gt_u32       vcc_lo, s50, v1
    s_and_saveexec_b32 s52, vcc_lo
    s_cbranch_execz    rot_skip

    v_cvt_f32_u32      v16, v1
    v_mul_f32          v2, s39, v16
    v_exp_f32          v2, v2
    v_mul_f32          v2, v15, v2

    s_and_b32          s55, s31, 2
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     no_ff
    v_lshlrev_b32      v3, 2, v1
    global_load_b32    v4, v3, s[22:23] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_rcp_f32          v4, v4
    v_mul_f32          v2, v2, v4
no_ff:
    v_mul_f32          v3, s38, v2
    s_and_b32          s55, s31, 4
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     yarn_done
    v_subrev_f32       v4, s44, v16
    v_mul_f32          v4, s45, v4
    v_med3_num_f32     v4, v4, 0, 1.0
    v_sub_f32          v4, 1.0, v4
    v_mul_f32          v4, s42, v4
    v_sub_f32          v2, v2, v3
    v_fma_f32          v3, v4, v2, v3
yarn_done:
    v_mul_f32          v2, 0x3e22f983, v3
    v_cvt_i32_f32      v3, v2
    v_cvt_f32_i32      v3, v3
    v_sub_f32          v2, v2, v3
    v_cos_f32          v5, v2
    v_sin_f32          v6, v2
    v_mul_f32          v5, s43, v5
    v_mul_f32          v6, s43, v6

    s_and_b32          s55, s31, 1
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     mode_normal
    v_add_nc_u32       v7, s30, v1
    v_add_nc_u32       v8, s50, v7
    s_branch           do_rot
mode_normal:
    v_lshlrev_b32      v7, 1, v1
    v_add_nc_u32       v7, s30, v7
    v_add_nc_u32       v8, 1, v7
do_rot:
.else
    ; Load 4 position planes (p_t, p_h, p_w, p_e) for tok
    s_mul_i32          s4, s48, s36
    s_add_co_u32       s20, s20, s4
    s_add_co_ci_u32    s21, s21, 0
    s_load_b32         s4, s[20:21], 0x0 scope:SCOPE_CU
    .for _p, 1, 4
        s_add_co_u32   s20, s20, s37
        s_add_co_ci_u32 s21, s21, 0
        s_load_b32     s$(4 + _p), s[20:21], 0x0 scope:SCOPE_CU
    .endfor
    s_wait_kmcnt       0

    .for _p, 0, 4
        v_cvt_f32_i32  v$(16 + _p), s$(4 + _p)
        v_mul_f32      v$(16 + _p), s38, v$(16 + _p)
    .endfor

    s_mul_i32          s8,  s42, 3
    s_mul_i32          s9,  s43, 3
    s_mul_i32          s10, s44, 3
    s_add_co_u32       s11, s42, s43
    s_add_co_u32       s12, s11, s44
    s_mov_b32          s13, 0xaaaaaaab
    v_mov_b32          v22, s45

    s_mov_b32          s51, 0
rot_loop:
    v_add_nc_u32       v1, s51, v0
    v_cmp_gt_u32       vcc_lo, s50, v1
    s_and_saveexec_b32 s52, vcc_lo
    s_cbranch_execz    rot_skip

    v_mov_b32          v20, v1
sec_mod_loop:
    v_cmp_le_u32       vcc_lo, s45, v20
    s_cbranch_vccz     sec_mod_done
    v_sub_nc_u32       v21, v20, v22
    v_cndmask_b32      v20, v20, v21
    s_branch           sec_mod_loop
sec_mod_done:

    v_mov_b32          v15, v19
    s_and_b32          s55, s31, 1
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     sel_mrope

    v_mul_hi_u32       v21, v20, s13
    v_lshrrev_b32      v21, 1, v21
    v_mul_lo_u32       v21, v21, 3
    v_sub_nc_u32       v21, v20, v21
    .for _k, 0, 3
        v_cmp_eq_u32   vcc_lo, $(_k), v21
        s_mov_b32      s14, vcc_lo
        v_cmp_gt_u32   vcc_lo, s$(8 + _k), v20
        s_and_b32      vcc_lo, s14, vcc_lo
        v_cndmask_b32  v15, v15, v$(16 + _k)
    .endfor
    s_branch           pos_selected

sel_mrope:
    v_cmp_gt_u32       vcc_lo, s12, v20
    v_cndmask_b32      v15, v15, v18
    v_cmp_gt_u32       vcc_lo, s11, v20
    v_cndmask_b32      v15, v15, v17
    v_cmp_gt_u32       vcc_lo, s42, v20
    v_cndmask_b32      v15, v15, v16

pos_selected:
    v_cvt_f32_u32      v2, v1
    v_mul_f32          v2, s39, v2
    v_exp_f32          v2, v2
    v_mul_f32          v2, v15, v2

    s_and_b32          s55, s31, 2
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     no_ff
    v_lshlrev_b32      v3, 2, v1
    global_load_b32    v4, v3, s[22:23] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_rcp_f32          v4, v4
    v_mul_f32          v2, v2, v4
no_ff:
    v_mul_f32          v2, 0x3e22f983, v2
    v_cvt_i32_f32      v3, v2
    v_cvt_f32_i32      v3, v3
    v_sub_f32          v2, v2, v3
    v_cos_f32          v5, v2
    v_sin_f32          v6, v2

    v_add_nc_u32       v7, s30, v1
    v_add_nc_u32       v8, s50, v7
.endif

    v_lshlrev_b32      v7, 2, v7
    v_lshlrev_b32      v8, 2, v8
    global_load_b32    v3, v7, s[16:17] scope:SCOPE_CU
    global_load_b32    v4, v8, s[16:17] scope:SCOPE_CU
    s_and_b32          s55, s31, 16
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     rot_no_w
    global_load_b32    v11, v7, s[24:25] scope:SCOPE_CU
    global_load_b32    v12, v8, s[24:25] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_mul_f32          v3, s49, v3
    v_mul_f32          v4, s49, v4
    v_mul_f32          v3, v3, v11
    v_mul_f32          v4, v4, v12
    s_branch           rot_apply
rot_no_w:
    s_wait_loadcnt     0
    v_mul_f32          v3, s49, v3
    v_mul_f32          v4, s49, v4
rot_apply:
    v_mul_f32          v13, v3, v5
    v_mul_f32          v14, v4, v6
    v_sub_f32          v13, v13, v14
    v_mul_f32          v14, v3, v6
    v_fma_f32          v14, v4, v5, v14
.if DST_FMT == 0
    global_store_b32   v7, v13, s[18:19] scope:SCOPE_CU
    global_store_b32   v8, v14, s[18:19] scope:SCOPE_CU
.elseif DST_FMT == 1
    v_lshrrev_b32      v9,  1, v7
    v_lshrrev_b32      v10, 1, v8
    v_cvt_f16_f32      v13, v13
    v_cvt_f16_f32      v14, v14
    global_store_b16   v9,  v13, s[18:19] scope:SCOPE_CU
    global_store_b16   v10, v14, s[18:19] scope:SCOPE_CU
.else
    ds_store_b32       v7, v13
    ds_store_b32       v8, v14
.endif

rot_skip:
    s_mov_b32          exec_lo, s52
    s_add_co_u32       s51, s51, 32
    s_cmp_lt_u32       s51, s50
    s_cbranch_scc1     rot_loop
rot_done:

.if !IS_MROPE
    s_cmp_eq_u32       s30, 0
    s_cbranch_scc0     do_pass
    s_cmp_eq_u32       s29, s28
    s_cbranch_scc1     gen_done
do_pass:
.endif
    s_add_co_u32       s54, s30, s29
    s_mov_b32          s51, 0
pass_loop:
    v_add_nc_u32       v1, s51, v0
    v_cmp_gt_u32       vcc_lo, s28, v1
    s_and_saveexec_b32 s52, vcc_lo
    s_cbranch_execz    pass_skip

    v_cmp_gt_u32       vcc_lo, s30, v1
    s_mov_b32          s14, vcc_lo
    v_cmp_le_u32       vcc_lo, s54, v1
    s_or_b32           s14, s14, vcc_lo
    s_and_saveexec_b32 s53, s14
    s_cbranch_execz    pass_inner_skip

    v_lshlrev_b32      v7, 2, v1
    global_load_b32    v3, v7, s[16:17] scope:SCOPE_CU
    s_and_b32          s55, s31, 16
    s_cmp_eq_u32       s55, 0
    s_cbranch_scc1     pass_no_w
    global_load_b32    v11, v7, s[24:25] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_mul_f32          v3, s49, v3
    v_mul_f32          v3, v3, v11
    s_branch           pass_store
pass_no_w:
    s_wait_loadcnt     0
    v_mul_f32          v3, s49, v3
pass_store:
.if DST_FMT == 0
    global_store_b32   v7, v3, s[18:19] scope:SCOPE_CU
.elseif DST_FMT == 1
    v_lshrrev_b32      v9, 1, v7
    v_cvt_f16_f32      v3, v3
    global_store_b16   v9, v3, s[18:19] scope:SCOPE_CU
.else
    ds_store_b32       v7, v3
.endif

pass_inner_skip:
    s_mov_b32          exec_lo, s53
pass_skip:
    s_mov_b32          exec_lo, s52
    s_add_co_u32       s51, s51, 32
    s_cmp_lt_u32       s51, s28
    s_cbranch_scc1     pass_loop

.if !IS_MROPE
gen_done:
.endif
.if DST_FMT == 2
.if !IS_MROPE
q8_quantize:
.endif
    ; Quantize LDS floats [0..ne0) -> Q8_0 blocks at ptr_dst (s[18:19])
    s_wait_dscnt       0
    s_lshr_b32         s50, s28, 5
    s_mov_b32          s55, 0x3c010204
    s_mov_b32          s56, 0x42fe0000
    s_mov_b32          s57, 0x00000400
    s_mov_b32          s58, 0x05040100

    v_lshrrev_b32      v1, 2, v0
    v_and_b32          v2, 3, v0
    v_lshlrev_b32      v23, 5, v2
    v_lshlrev_b32      v24, 3, v2
    v_add_nc_u32       v24, 2, v24

    s_mov_b32          s51, 0
q8_blk_loop:
    v_add_nc_u32       v3, s51, v1
    v_cmp_gt_u32       vcc_lo, s50, v3
    s_and_saveexec_b32 s52, vcc_lo
    s_cbranch_execz    q8_blk_skip

    v_lshlrev_b32      v4, 7, v3
    v_add_nc_u32       v4, v4, v23
    ds_load_b128       v[8:11],  v4 offset:0
    ds_load_b128       v[12:15], v4 offset:16
    s_wait_dscnt       0

    v_max3_num_f32     v4, |v8|,  |v9|,  |v10|
    v_max3_num_f32     v5, |v11|, |v12|, |v13|
    v_max3_num_f32     v4, v4,    |v14|, |v15|
    v_max_num_f32      v4, v4,    v5
    v_max_num_f32_dpp  v4, v4, v4 quad_perm:[1,0,3,2]
    v_max_num_f32_dpp  v4, v4, v4 quad_perm:[2,3,0,1]

    v_mul_f32          v20, s55, v4
    v_cvt_f16_f32      v20, v20
    v_rcp_f32          v6, v4
    v_mul_f32          v6, s56, v6
    v_cmp_lt_f32       vcc_lo, 0, v4
    v_cndmask_b32      v6, 0, v6
    v_mov_b32          v7, v6

    .for _i, 0, 4
        v_dual_mul_f32 v$(8 + _i * 2), v$(8 + _i * 2), v6 :: v_dual_mul_f32 v$(9 + _i * 2), v$(9 + _i * 2), v7
    .endfor
    .for _i, 8, 16
        v_med3_num_f32 v$(_i), v$(_i), -s56, s56
    .endfor
    .for _i, 8, 16
        v_rndne_f32    v$(_i), v$(_i)
    .endfor
    .for _i, 8, 16
        v_cvt_i32_f32  v$(_i), v$(_i)
    .endfor

    v_perm_b32         v4,  v9,  v8,  s57
    v_perm_b32         v5,  v11, v10, s57
    v_perm_b32         v16, v5,  v4,  s58
    v_perm_b32         v4,  v13, v12, s57
    v_perm_b32         v5,  v15, v14, s57
    v_perm_b32         v17, v5,  v4,  s58

    v_mul_lo_u32       v4, v3, 34
    v_add_nc_u32       v5, v4, v24
    global_store_b64   v5, v[16:17], s[18:19] scope:SCOPE_CU
    v_cmp_eq_u32       vcc_lo, 0, v2
    s_and_saveexec_b32 s53, vcc_lo
    global_store_b16   v4, v20, s[18:19] scope:SCOPE_CU
    s_mov_b32          exec_lo, s53

q8_blk_skip:
    s_mov_b32          exec_lo, s52
    s_add_co_u32       s51, s51, 8
    s_cmp_lt_u32       s51, s50
    s_cbranch_scc1     q8_blk_loop
.endif

    s_wait_storecnt    0
    s_endpgm
