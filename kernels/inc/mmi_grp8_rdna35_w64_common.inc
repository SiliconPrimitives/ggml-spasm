; Shared RDNA 3.5 (gfx1150) Wave64 Expert-Grouped (grp8) MUL_MAT_ID Q4_K / Q5_K helpers

.macro GRP8_SETUP_COL_PTRS done_lbl
    .for _c, 0, 4
    .if _c > 0
    s_cmp_ge_u32       s50, $(_c + 1)
    s_cbranch_scc0     \done_lbl
    .endif
    s_lshr_b32         s6,  s$(68 + _c), 16
    s_and_b32          s7,  s$(68 + _c), 0xffff
    s_mul_i32          s8,  s6,  s32
    s_cmp_eq_u32       s33, 0
    s_cselect_b32      s9,  0,   s7
    s_add_u32          s8,  s8,  s9
    s_mul_i32          s14, s8,  s26
    s_mul_hi_u32       s15, s8,  s26
    s_add_u32          s$(52 + _c * 2), s18, s14
    s_addc_u32         s$(53 + _c * 2), s19, s15
    s_mul_i32          s14, s8,  s10
    s_mul_hi_u32       s15, s8,  s10
    s_add_u32          s$(60 + _c * 2), s20, s14
    s_addc_u32         s$(61 + _c * 2), s21, s15
    .endfor
\done_lbl:
.endm

.macro GRP8_LOAD_X_BANK bank0, v_qs, v_ds, s_qs_lo, s_qs_hi, s_ds_lo, s_ds_hi
    s_clause           0x2
    global_load_b128   v[\bank0:$(\bank0 + 3)], \v_qs, s[\s_qs_lo:\s_qs_hi] offset:0
    global_load_b128   v[$(\bank0 + 4):$(\bank0 + 7)], \v_qs, s[\s_qs_lo:\s_qs_hi] offset:32
    global_load_b128   v[$(\bank0 + 8):$(\bank0 + 11)], \v_ds, s[\s_ds_lo:\s_ds_hi] offset:0
.endm

.macro GRP8_DOT_COL x0, qlo0, t0, acc
    v_ashrrev_i32      v$(\t0 + 0), 16, v$(\x0 + 9)
    v_bfe_i32          v$(\t0 + 1), v$(\x0 + 9), 0, 16
    v_cndmask_b32_e64  v$(\x0 + 9), v$(\t0 + 1), v$(\t0 + 0), s[46:47]
    v_cvt_f32_i32      v$(\x0 + 9), v$(\x0 + 9)
    v_mul_f32          v$(\x0 + 9), v$(\x0 + 9), v$(\x0 + 8)
    v_ashrrev_i32      v$(\t0 + 0), 16, v$(\x0 + 11)
    v_bfe_i32          v$(\t0 + 1), v$(\x0 + 11), 0, 16
    v_cndmask_b32_e64  v$(\x0 + 11), v$(\t0 + 1), v$(\t0 + 0), s[46:47]
    v_cvt_f32_i32      v$(\x0 + 11), v$(\x0 + 11)
    v_mul_f32          v$(\x0 + 11), v$(\x0 + 11), v$(\x0 + 10)

    v_dot4_i32_i8      v$(\t0 + 0), v$(\qlo0 + 0), v$(\x0 + 0), 0
    v_dot4_i32_i8      v$(\t0 + 0), v$(\qlo0 + 1), v$(\x0 + 1), v$(\t0 + 0)
    v_dot4_i32_i8      v$(\t0 + 0), v$(\qlo0 + 2), v$(\x0 + 2), v$(\t0 + 0)
    v_dot4_i32_i8      v$(\t0 + 0), v$(\qlo0 + 3), v$(\x0 + 3), v$(\t0 + 0)
    v_dot4_i32_i8      v$(\t0 + 1), v32, v$(\x0 + 4), 0
    v_dot4_i32_i8      v$(\t0 + 1), v33, v$(\x0 + 5), v$(\t0 + 1)
    v_dot4_i32_i8      v$(\t0 + 1), v34, v$(\x0 + 6), v$(\t0 + 1)
    v_dot4_i32_i8      v$(\t0 + 1), v35, v$(\x0 + 7), v$(\t0 + 1)

    v_cvt_f32_i32      v$(\t0 + 0), v$(\t0 + 0)
    v_cvt_f32_i32      v$(\t0 + 1), v$(\t0 + 1)
    v_mul_f32          v$(\t0 + 2), v36, v$(\x0 + 8)
    v_mul_f32          v$(\t0 + 3), v37, v$(\x0 + 10)
    v_mul_f32          v$(\t0 + 0), v$(\t0 + 0), v$(\t0 + 2)
    v_fma_f32          v$(\t0 + 0), v$(\t0 + 1), v$(\t0 + 3), v$(\t0 + 0)
    v_mul_f32          v$(\t0 + 2), v38, v$(\x0 + 9)
    v_fma_f32          v$(\t0 + 2), v39, v$(\x0 + 11), v$(\t0 + 2)
    v_fma_mix_f32      \acc, v8,  v$(\t0 + 0), \acc op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_fma_mix_f32      \acc, v8, -v$(\t0 + 2), \acc op_sel:[1,0,0] op_sel_hi:[1,0,0]
.endm

.macro GRP8_DST_PTR s_packed
    s_lshr_b32         s6,  \s_packed, 16
    s_and_b32          s7,  \s_packed, 0xffff
    s_mul_i32          s14, s7,  s30
    s_mul_hi_u32       s15, s7,  s30
    s_add_u32          s8,  s22, s14
    s_addc_u32         s9,  s23, s15
    s_mul_i32          s14, s6,  s31
    s_mul_hi_u32       s15, s6,  s31
    s_add_u32          s8,  s8,  s14
    s_addc_u32         s9,  s9,  s15
.endm

.macro GRP8_REDUCE_STORE_64 v_tmp
reduce_store:
    .for _c, 0, 4
    .if _c > 0
    s_cmp_lt_u32       s50, $(_c + 1)
    s_cbranch_scc1     chunk_done
    .endif
    s_mov_b64          exec, -1
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v$(_c), v$(_c), v$(_c) row_mirror row_mask:0xf bank_mask:0xf
    v_permlanex16_b32  \v_tmp, v$(_c), 0, 0
    v_add_f32          v$(_c), v$(_c), \v_tmp
    v_readlane_b32     s12, v$(_c), 0
    v_readlane_b32     s8,  v$(_c), 32
    s_add_f32          s12, s12, s8
    GRP8_DST_PTR       s$(68 + _c)
    s_mov_b64          exec, 1
    v_mov_b32          \v_tmp, 0
    v_mov_b32          v$(_c), s12
    global_store_b32   \v_tmp, v$(_c), s[8:9] offset:0
    .endfor

chunk_done:
    s_mov_b64          exec, -1
    s_cmp_eq_u32       s85, 0
    s_cbranch_scc0     done
    s_cmp_gt_u32       s39, 4
    s_cbranch_scc0     done
    s_mov_b32          s85, 1
    s_sub_u32          s50, s39, 4
    s_mov_b32          s68, s76
    s_mov_b32          s69, s77
    s_mov_b32          s70, s78
    s_mov_b32          s71, s79
    s_branch           run_chunk
.endm

.macro GRP8_ZERO_OUT_8 v_off, v_zero
    .for _c, 0, 8
    .if _c > 0
    s_cmp_lt_u32       s39, $(_c + 1)
    s_cbranch_scc1     done
    .endif
    GRP8_DST_PTR       s$(72 + _c)
    global_store_b32   \v_off, \v_zero, s[8:9] offset:0
    .endfor
done:
    s_endpgm
.endm

.macro GRP8_UNPACK_SCALES_MINS t0, t1
    v_and_b32          \t0, s41, v9
    v_and_b32          \t1, s40, v11
    v_lshrrev_b32      v9,  2,   v9
    v_and_or_b32       \t1, v9,  s44, \t1
    v_cndmask_b32_e64  v9,  \t0, \t1, s[34:35]
    v_lshrrev_b32      \t0, 16,  v9
    v_cndmask_b32_e64  v9,  v9,  \t0, s[48:49]

    v_and_b32          \t0, s41, v10
    v_lshrrev_b32      \t1, 4,   v11
    v_and_b32          \t1, s40, \t1
    v_lshrrev_b32      v10, 2,   v10
    v_and_or_b32       \t1, v10, s44, \t1
    v_cndmask_b32_e64  v10, \t0, \t1, s[34:35]
    v_lshrrev_b32      \t0, 16,  v10
    v_cndmask_b32_e64  v10, v10, \t0, s[48:49]

    v_cvt_f32_ubyte0   v36, v9
    v_cvt_f32_ubyte1   v37, v9
    v_cvt_f32_ubyte0   v38, v10
    v_cvt_f32_ubyte1   v39, v10
.endm

.macro GRP8_UNPACK_Q5K v_sh, v_tmp
    .for _i, 0, 4
    v_lshrrev_b32      v$(12 + _i), \v_sh, v$(12 + _i)
    .endfor
    .for _i, 0, 4
    v_lshrrev_b32      v$(32 + _i), 4, v$(28 + _i)
    v_lshlrev_b32      \v_tmp, 3, v$(12 + _i)
    v_and_b32          \v_tmp, s45, \v_tmp
    v_and_or_b32       v$(32 + _i), v$(32 + _i), s40, \v_tmp
    .endfor
    .for _i, 0, 4
    v_lshlrev_b32      \v_tmp, 4, v$(12 + _i)
    v_and_b32          \v_tmp, s45, \v_tmp
    v_and_or_b32       v$(28 + _i), v$(28 + _i), s40, \v_tmp
    .endfor
.endm

.macro GRP8_DOT_COLS nc, v_qs, v_ds, qlo0, t0
.if \nc == 1
    s_waitcnt          vmcnt(0)
    GRP8_DOT_COL       16, \qlo0, \t0, v0
.elif \nc == 2
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       16, \qlo0, \t0, v0
    s_waitcnt          vmcnt(0)
    GRP8_DOT_COL       40, \qlo0, \t0, v1
.elif \nc == 3
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       16, \qlo0, \t0, v0
    GRP8_LOAD_X_BANK   16, \v_qs, \v_ds, 56, 57, 64, 65
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       40, \qlo0, \t0, v1
    s_waitcnt          vmcnt(0)
    GRP8_DOT_COL       16, \qlo0, \t0, v2
.elif \nc == 4
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       16, \qlo0, \t0, v0
    GRP8_LOAD_X_BANK   16, \v_qs, \v_ds, 56, 57, 64, 65
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       40, \qlo0, \t0, v1
    GRP8_LOAD_X_BANK   40, \v_qs, \v_ds, 58, 59, 66, 67
    s_waitcnt          vmcnt(3)
    GRP8_DOT_COL       16, \qlo0, \t0, v2
    s_waitcnt          vmcnt(0)
    GRP8_DOT_COL       40, \qlo0, \t0, v3
.endif
.endm
