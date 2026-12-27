; Template for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT Q6_K[_T16] x F32 -> F32
; Caller defines:
;   .set MM4_TILE, 0 (128x128 lg) | 1 (128x64) | 2 (64x128)
;   .set MM4_T16,  0 (plain)      | 1 (T16 repacked)

.include "mm_rdna4_wmma_common.inc"

.set Q6K_OFF_MUL, (MM4_T16 ? 16 : 1)
.set Q6K_SB_BYTES, (210 * Q6K_OFF_MUL)
.set Q6K_D,       (124 + MM4_R)
.set Q6K_SC,      (125 + MM4_R)
.set Q6K_QL0,     (129 + MM4_R)
.set Q6K_QL1,     (133 + MM4_R)
.set Q6K_QH,      (137 + MM4_R)
.set Q6K_M32,     (141 + MM4_R)
.set Q6K_H8,      (142 + MM4_R)
.set Q6K_DOFF,    (143 + MM4_R)

    MM4_HEADER
    MM4_PROLOGUE_PTRS has_magic=1, magic_sub=0xe420e420

    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_sb * 3360
    v_lshrrev_b32      v4, 4, v3
    v_and_b32          v5, 15, v3
    v_mul_lo_u32       v10, v4, s8
    v_lshlrev_b32      v6, 1, v5           ; r * 2
    v_add_nc_u32       v$(Q6K_DOFF), v10, v6
    v_lshlrev_b32      v5, 4, v5           ; r * 16
    v_add_nc_u32       v10, v10, v5        ; a_sc_off (Q6_K_T16)
    v_lshlrev_b32      v4, 8, v2           ; half * 256
    v_add_nc_u32       v11, v10, v4        ; a_qs_base (Q6_K_T16)
    .else
    v_mul_lo_u32       v10, v3, s23        ; a_row_off
    v_lshlrev_b32      v4, 4, v2           ; h * 16
    v_add_nc_u32       v11, v10, v4        ; a_qs_base = a_row_off + h * 16
    .endif
    v_lshlrev_b32      v$(Q6K_H8), 3, v2   ; h * 8 (scale byte bit offset)
    v_mov_b32          v$(Q6K_M32), 0xc2000000 ; -32.0f
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0x03030303
    s_mov_b32          s43, 0x0c0c0c0c
    s_mov_b32          s44, 0x30303030

    MM4_PROLOGUE_B_SWIZ_ZERO

    s_lshr_b32         s12, s22, 3         ; n_superblocks = K / 256

.macro Q6K_LOAD_SB_HDR_AND_H0 lbl_skip
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     \lbl_skip
    .endif
    .if MM4_T16
    global_load_u16    v$(Q6K_D), v$(Q6K_DOFF), s[16:17] offset:3328 scope:SCOPE_CU
    .else
    global_load_u16    v$(Q6K_D), v10, s[16:17] offset:208 scope:SCOPE_CU
    .endif
    global_load_b128   v[$(Q6K_SC):$(Q6K_SC+3)], v10, s[16:17] offset:$(192*Q6K_OFF_MUL) scope:SCOPE_CU
    global_load_b128   v[$(Q6K_QL0):$(Q6K_QL0+3)], v11, s[16:17] offset:0 scope:SCOPE_CU
    global_load_b128   v[$(Q6K_QL1):$(Q6K_QL1+3)], v11, s[16:17] offset:$(32*Q6K_OFF_MUL) scope:SCOPE_CU
    global_load_b128   v[$(Q6K_QH):$(Q6K_QH+3)], v11, s[16:17] offset:$(128*Q6K_OFF_MUL) scope:SCOPE_CU
    .if MM4_A_GUARD
\lbl_skip:
    .endif
.endm

.macro Q6K_DEQ_SB sb, buf, do_cvt_d, need_wait, lbl_skip
    .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     \lbl_skip
    .endif
    .if \need_wait
    s_wait_loadcnt     $(MM4_B_LOADS)
    .endif
    .if \do_cvt_d
    v_cvt_f32_f16      v$(Q6K_D), v$(Q6K_D)
    .endif
    .set _sc_r, (Q6K_SC + (\sb / 2))
    .set _sub,  (\sb & 3)
    .set _ql,   ((_sub & 1) == 0 ? Q6K_QL0 : Q6K_QL1)
    .set _off,  (\buf * MM4_BUF_STRIDE)
    .if (\sb & 1) == 0
    v_bfe_i32          v2, v$(_sc_r), v$(Q6K_H8), 8
    .else
    v_add_nc_u32       v3, 16, v$(Q6K_H8)
    v_bfe_i32          v2, v$(_sc_r), v3, 8
    .endif
    v_cvt_f32_i32      v2, v2
    v_mul_f32          v1, v$(Q6K_D), v2
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
        .if _sub < 2
    v_and_b32          v3, s41, v$(_ql+_w)
            .if _sub == 0
    v_and_b32          v4, s42, v$(Q6K_QH+_w)
    v_lshl_or_b32      v3, v4, 4, v3
            .else
    v_and_b32          v4, s43, v$(Q6K_QH+_w)
    v_lshl_or_b32      v3, v4, 2, v3
            .endif
        .else
    v_lshrrev_b32      v3, 4, v$(_ql+_w)
    v_and_b32          v3, s41, v3
            .if _sub == 2
    v_and_or_b32       v3, v$(Q6K_QH+_w), s44, v3
            .else
    v_lshrrev_b32      v4, 2, v$(Q6K_QH+_w)
    v_and_or_b32       v3, v4, s44, v3
            .endif
        .endif
    v_perm_b32         v$(_d0),   s50, v3, s51
    v_perm_b32         v$(_d0+1), s50, v3, s52
    v_pk_add_f16       v$(_d0),   v$(_d0),   s53
    v_pk_add_f16       v$(_d0+1), v$(_d0+1), s53
    v_pk_mul_f16       v$(_d0),   v$(_d0),   v1
    v_pk_mul_f16       v$(_d0+1), v$(_d0+1), v1
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:$(_off)
        .endif
        .if _w == 3
    ds_store_b128      v14, v[6:9] offset:$(_off)
        .endif
    .endr
    .if MM4_A_GUARD
\lbl_skip:
    .endif
.endm

    Q6K_LOAD_SB_HDR_AND_H0 skip_aload_0
    MM4_LOAD_B
    Q6K_DEQ_SB 0, 0, 1, 1, skip_adeq_1
    MM4_STORE_B_AND_SYNC 0

sb_loop:
    .for _sb, 0, 7
        .set _cur_buf, (_sb & 1)
        .set _nxt_buf, (1 - _cur_buf)
        .set _nxt_sb,  (_sb + 1)
        .set _load_h1, (_sb == 3 ? 1 : 0)
        .if _load_h1
            .if MM4_A_GUARD
    s_cmp_lt_u32       s10, 4
    s_cbranch_scc0     skip_aload_h1
            .endif
    global_load_b128   v[$(Q6K_QL0):$(Q6K_QL0+3)], v11, s[16:17] offset:$(64*Q6K_OFF_MUL)  scope:SCOPE_CU
    global_load_b128   v[$(Q6K_QL1):$(Q6K_QL1+3)], v11, s[16:17] offset:$(96*Q6K_OFF_MUL)  scope:SCOPE_CU
    global_load_b128   v[$(Q6K_QH):$(Q6K_QH+3)],   v11, s[16:17] offset:$(160*Q6K_OFF_MUL) scope:SCOPE_CU
            .if MM4_A_GUARD
skip_aload_h1:
            .endif
        .endif
    MM4_LOAD_B
    MM4_WMMA_STEP _cur_buf
    Q6K_DEQ_SB _nxt_sb, _nxt_buf, 0, _load_h1, skip_adeq_$(_sb+10)
    MM4_STORE_B_AND_SYNC _nxt_buf
    .endr

    s_sub_co_u32       s12, s12, 1
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     tail_buf1
    s_add_co_u32       s16, s16, $(Q6K_SB_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    Q6K_LOAD_SB_HDR_AND_H0 skip_aload_next
    MM4_LOAD_B
    MM4_WMMA_STEP 1
    Q6K_DEQ_SB 0, 0, 1, 1, skip_adeq_next
    MM4_STORE_B_AND_SYNC 0
    s_branch           sb_loop

tail_buf1:
    MM4_WMMA_STEP 1
    MM4_EPILOGUE
