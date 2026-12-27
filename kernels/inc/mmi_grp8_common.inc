; Shared prologue, accumulator-zero, and epilogue macros for RDNA4 (gfx1201)
; expert-grouped 8-col MUL_MAT_ID *_q8_1_grp8 kernels (1-row/wave and 2-row/wave).
.once

.macro MMI_GRP8_PROLOGUE has_row1=1, lds_bytes=0
.arch gfx1201
.wg_dims 2
.if $(\lds_bytes) > 0
.lds $(\lds_bytes)
.endif

    s_load_b512        s[16:31], s[0:1], 0x0  scope:SCOPE_CU
.if $(\has_row1)
    s_load_b64         s[32:33], s[0:1], 0x40 scope:SCOPE_CU
.else
    s_load_b128        s[32:35], s[0:1], 0x40 scope:SCOPE_CU ; b_ne1, b_has_slot, ptr_lut
.endif
    s_wait_kmcnt       0

.if $(\has_row1)
    s_lshl_b32         s36, ttmp9, 1       ; row0 = wg_x * 2
    s_cmp_ge_u32       s36, s27
    s_cbranch_scc1     done
    s_add_co_u32       s4, s36, 1
    s_cmp_lt_u32       s4, s27
    s_cselect_b32      s37, 1, 0           ; has_row1
.else
    s_mov_b32          s36, ttmp9          ; row = wg_x
    s_cmp_ge_u32       s36, s27
    s_cbranch_scc1     done
.endif

    ; Load tile_meta[tile_idx] (64 bytes)
    s_and_b32          s4, ttmp7, 0xffff   ; tile_idx
    s_lshl_b32         s4, s4, 6           ; tile_idx * 64
    s_add_co_u32       s24, s24, s4
    s_add_co_ci_u32    s25, s25, 0
    s_load_b64         s[38:39], s[24:25], 0x0 scope:SCOPE_CU  ; eid, n_cols
    s_load_b256        s[52:59], s[24:25], 0x8 scope:SCOPE_CU  ; packed_st[0..7]
    s_wait_kmcnt       0

    ; eid == -1 -> unused tile; eid == -2 -> negative IDs, zero out
    s_cmp_eq_i32       s38, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s39, 0
    s_cbranch_scc1     done
    s_cmp_lt_i32       s38, 0
    s_cbranch_scc1     zero_out

    ; ptr_a0 += row0 * nb01 + eid * nb02
    v_mov_b32          v3, s36
    v_mul_lo_u32       v4, v3, s28
    v_mul_hi_u32       v5, v3, s28
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s16, s16, s4
    s_add_co_ci_u32    s17, s17, s5
    v_mov_b32          v3, s38
    v_mul_lo_u32       v4, v3, s29
    v_mul_hi_u32       v5, v3, s29
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s16, s16, s4
    s_add_co_ci_u32    s17, s17, s5

.if $(\has_row1)
    ; ptr_a1 = ptr_a0 + (has_row1 ? nb01 : 0)
    s_cmp_lg_u32       s37, 0
    s_cselect_b32      s4, s28, 0
    s_add_co_u32       s34, s16, s4
    s_add_co_ci_u32    s35, s17, 0
.endif

    ; Precompute qs_ptr[c] (s[60+2c:61+2c]) and ds_ptr[c] (s[76+2c:77+2c]) for c = 0..n_cols-1
    s_lshr_b32         s10, s26, 2         ; ds_col_bytes = K / 4
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     col_ptrs_done
.endif
    s_lshr_b32         s6, s$(52 + _c), 16
    s_and_b32          s7, s$(52 + _c), 0xffff
    v_mov_b32          v3, s6
    v_mul_lo_u32       v4, v3, s32         ; tok * b_ne1
    v_readfirstlane_b32 s8, v4
    s_cmp_eq_u32       s33, 0
    s_cselect_b32      s9, 0, s7
    s_add_co_u32       s8, s8, s9          ; b_col
    v_mov_b32          v3, s8
    v_mul_lo_u32       v4, v3, s26         ; b_col * K
    v_mul_hi_u32       v5, v3, s26
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s$(60 + 2 * _c), s18, s4
    s_add_co_ci_u32    s$(61 + 2 * _c), s19, s5
    v_mul_lo_u32       v4, v3, s10         ; b_col * (K/4)
    v_mul_hi_u32       v5, v3, s10
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s$(76 + 2 * _c), s20, s4
    s_add_co_ci_u32    s$(77 + 2 * _c), s21, s5
.endr
col_ptrs_done:
.endm

.macro MMI_GRP8_ZERO_ACCS has_row1=1
.if $(\has_row1)
.for _r, 10, 26
    v_mov_b32          v$(_r), 0
.endr
.else
.for _r, 10, 18
    v_mov_b32          v$(_r), 0
.endr
.endif
.endm

.macro MMI_GRP8_EPILOGUE has_row1=1
reduce:
    s_mov_b32          s12, 0x76543210
    s_mov_b32          s13, 0xfedcba98
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     store_out
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) quad_perm:[1,0,3,2]
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) quad_perm:[1,0,3,2]
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) quad_perm:[2,3,0,1]
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) quad_perm:[2,3,0,1]
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) row_xmask:4
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) row_xmask:4
.endif
    v_add_f32_dpp      v$(10 + _c), v$(10 + _c), v$(10 + _c) row_xmask:8
.if $(\has_row1)
    v_add_f32_dpp      v$(18 + _c), v$(18 + _c), v$(18 + _c) row_xmask:8
.endif
    v_permlanex16_b32  v26, v$(10 + _c), s12, s13
.if $(\has_row1)
    v_permlanex16_b32  v27, v$(18 + _c), s12, s13
.endif
    v_add_f32          v$(10 + _c), v$(10 + _c), v26
.if $(\has_row1)
    v_add_f32          v$(18 + _c), v$(18 + _c), v27
.endif
.endr

store_out:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    s_lshl_b32         s15, s36, 2         ; row0 * 4
    v_mov_b32          v28, 0
.for _c, 0, 8
.if _c > 0
    s_cmp_ge_u32       s39, $(_c + 1)
    s_cbranch_scc0     store_wait
.endif
    s_lshr_b32         s6, s$(52 + _c), 16
    s_and_b32          s7, s$(52 + _c), 0xffff
    s_add_co_u32       s8, s22, s15        ; ptr_c + row0 * 4
    s_add_co_ci_u32    s9, s23, 0
    v_mov_b32          v3, s7
    v_mul_lo_u32       v4, v3, s30         ; slot * nb1
    v_mul_hi_u32       v5, v3, s30
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s8, s8, s4
    s_add_co_ci_u32    s9, s9, s5
    v_mov_b32          v3, s6
    v_mul_lo_u32       v4, v3, s31         ; tok * nb2
    v_mul_hi_u32       v5, v3, s31
    v_readfirstlane_b32 s4, v4
    v_readfirstlane_b32 s5, v5
    s_add_co_u32       s8, s8, s4
    s_add_co_ci_u32    s9, s9, s5
    global_store_b32   v28, v$(10 + _c), s[8:9] offset:0 scope:SCOPE_CU
.if $(\has_row1)
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     st_skip_r1_$(_c)
    global_store_b32   v28, v$(18 + _c), s[8:9] offset:4 scope:SCOPE_CU
st_skip_r1_$(_c):
.endif
.endr
store_wait:
    s_wait_storecnt    0
done:
    s_endpgm

zero_out:
    MMI_GRP8_ZERO_ACCS $(\has_row1)
    s_branch           store_out
.endm
