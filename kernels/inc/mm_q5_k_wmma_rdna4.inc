; Template for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT Q5_K[_T16] x F32 -> F32
; Caller defines:
;   .set MM4_TILE, 0 (128x128 lg)
;   .set MM4_T16,  0 (plain) | 1 (T16 repacked)

.include "mm_rdna4_wmma_common.inc"

.set Q5K_OFF_MUL, (MM4_T16 ? 16 : 1)
.set Q5K_SB_BYTES, (176 * Q5K_OFF_MUL)
.set Q5K_HDR,     (124 + MM4_R)
.set Q5K_D,       (128 + MM4_R)
.set Q5K_DMIN,    (129 + MM4_R)
.set Q5K_SC0,     (130 + MM4_R)
.set Q5K_M0,      (131 + MM4_R)
.set Q5K_SC4,     (132 + MM4_R)
.set Q5K_M4,      (133 + MM4_R)
.set Q5K_QS,      (134 + MM4_R)
.set Q5K_QH,      (138 + MM4_R)

    MM4_HEADER
    MM4_PROLOGUE_PTRS has_magic=1, magic_sub=0xe400e400

    .if MM4_T16
    s_lshl_b32         s8, s23, 4          ; 16 * nb01 = n_sb * 2816
    v_lshrrev_b32      v4, 4, v3
    v_and_b32          v5, 15, v3
    v_mul_lo_u32       v10, v4, s8
    v_lshlrev_b32      v5, 4, v5
    v_add_nc_u32       v10, v10, v5        ; a_hdr_off (Q5_K_T16)
    v_lshlrev_b32      v4, 8, v2           ; half * 256
    v_add_nc_u32       v11, v10, v4        ; a_qs_base (Q5_K_T16)
    .else
    v_mul_lo_u32       v10, v3, s23
    v_lshlrev_b32      v4, 4, v2
    v_add_nc_u32       v11, v10, v4
    .endif

    MM4_PROLOGUE_B_SWIZ
    s_mov_b32          s40, 0x3f3f3f3f
    s_mov_b32          s41, 0x0f0f0f0f
    s_mov_b32          s42, 0x30303030
    s_mov_b32          s43, 0x000000ff
    s_mov_b32          s44, 0x10101010
    MM4_ZERO_ACC

    s_lshr_b32         s12, s22, 3

.macro Q5K_UNPACK_STORE sb, buf
    .set _off, (\buf * MM4_BUF_STRIDE)
    .set _is_hi, (\sb & 1)
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
        .if _is_hi
    v_lshrrev_b32      v5, 4, v$(Q5K_QS+_w)
    v_and_b32          v5, s41, v5
        .else
    v_and_b32          v5, s41, v$(Q5K_QS+_w)
        .endif
        .if \sb < 4
    v_lshlrev_b32      v16, $(4-\sb), v$(Q5K_QH+_w)
    v_and_or_b32       v5, v16, s44, v5
        .else
            .if \sb == 4
    v_and_or_b32       v5, v$(Q5K_QH+_w), s44, v5
            .else
    v_lshrrev_b32      v16, $(\sb-4), v$(Q5K_QH+_w)
    v_and_or_b32       v5, v16, s44, v5
            .endif
        .endif
    v_perm_b32         v$(_d0),   s50, v5, s51
    v_perm_b32         v$(_d0+1), s50, v5, s52
    v_pk_add_f16       v$(_d0),   v$(_d0),   s53
    v_pk_add_f16       v$(_d0+1), v$(_d0+1), s53
    v_pk_fma_f16       v$(_d0),   v$(_d0),   v1, v2
    v_pk_fma_f16       v$(_d0+1), v$(_d0+1), v1, v2
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:$(_off)
        .endif
        .if _w == 3
    ds_store_b128      v14, v[6:9] offset:$(_off)
        .endif
    .endr
.endm

.macro Q5K_DEQ_HEADER_AND_SB0
    s_wait_loadcnt     $(MM4_B_LOADS)
    v_lshrrev_b32      v2, 16, v$(Q5K_HDR)
    v_cvt_f32_f16      v$(Q5K_D), v$(Q5K_HDR)
    v_cvt_f32_f16      v$(Q5K_DMIN), v2
    v_xor_b32          v$(Q5K_DMIN), 0x80000000, v$(Q5K_DMIN)
    v_and_b32          v$(Q5K_SC0), s40, v$(Q5K_HDR+1)
    v_and_b32          v$(Q5K_M0),  s40, v$(Q5K_HDR+2)
    v_and_b32          v$(Q5K_SC4), s41, v$(Q5K_HDR+3)
    v_lshrrev_b32      v5, 2, v$(Q5K_HDR+1)
    v_and_b32          v5, s42, v5
    v_or_b32           v$(Q5K_SC4), v$(Q5K_SC4), v5
    v_lshrrev_b32      v$(Q5K_M4), 4, v$(Q5K_HDR+3)
    v_and_b32          v$(Q5K_M4), s41, v$(Q5K_M4)
    v_lshrrev_b32      v5, 2, v$(Q5K_HDR+2)
    v_and_b32          v5, s42, v5
    v_or_b32           v$(Q5K_M4), v$(Q5K_M4), v5
    v_and_b32          v3, s43, v$(Q5K_SC0)
    v_and_b32          v4, s43, v$(Q5K_M0)
    v_cvt_f32_u32      v3, v3
    v_cvt_f32_u32      v4, v4
    v_mul_f32          v1, v$(Q5K_D), v3
    v_mul_f32          v2, v$(Q5K_DMIN), v4
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    v_cvt_pk_rtz_f16_f32 v2, v2, v2
    Q5K_UNPACK_STORE 0, 0
.endm

.macro Q5K_DEQ_SB sb, buf, need_wait
    .if \need_wait
    s_wait_loadcnt     $(MM4_B_LOADS)
    .endif
    .set _sc_r, (\sb < 4 ? Q5K_SC0 : Q5K_SC4)
    .set _m_r,  (\sb < 4 ? Q5K_M0  : Q5K_M4)
    .set _sh,   ((\sb & 3) * 8)
    .if _sh == 0
    v_and_b32          v3, s43, v$(_sc_r)
    v_and_b32          v4, s43, v$(_m_r)
    .else
    v_lshrrev_b32      v3, $(_sh), v$(_sc_r)
    v_lshrrev_b32      v4, $(_sh), v$(_m_r)
    v_and_b32          v3, s43, v3
    v_and_b32          v4, s43, v4
    .endif
    v_cvt_f32_u32      v3, v3
    v_cvt_f32_u32      v4, v4
    v_mul_f32          v1, v$(Q5K_D), v3
    v_mul_f32          v2, v$(Q5K_DMIN), v4
    v_cvt_pk_rtz_f16_f32 v1, v1, v1
    v_cvt_pk_rtz_f16_f32 v2, v2, v2
    Q5K_UNPACK_STORE \sb, \buf
.endm

    global_load_b128   v[$(Q5K_HDR):$(Q5K_HDR+3)], v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[$(Q5K_QH):$(Q5K_QH+3)],   v11, s[16:17] offset:$(16*Q5K_OFF_MUL) scope:SCOPE_CU
    global_load_b128   v[$(Q5K_QS):$(Q5K_QS+3)],   v11, s[16:17] offset:$(48*Q5K_OFF_MUL) scope:SCOPE_CU
    MM4_LOAD_B
    Q5K_DEQ_HEADER_AND_SB0
    MM4_STORE_B_AND_SYNC 0

sb_loop:
    .for _sb, 0, 7
        .set _cur_buf, (_sb & 1)
        .set _nxt_buf, (1 - _cur_buf)
        .set _nxt_sb,  (_sb + 1)
        .set _load_a,  ((_nxt_sb & 1) == 0 ? 1 : 0)
        .if _load_a
    global_load_b128   v[$(Q5K_QS):$(Q5K_QS+3)], v11, s[16:17] offset:$((48 + (_nxt_sb/2)*32)*Q5K_OFF_MUL) scope:SCOPE_CU
        .endif
    MM4_LOAD_B
    MM4_WMMA_STEP _cur_buf
    Q5K_DEQ_SB _nxt_sb, _nxt_buf, _load_a
        .if _sb < 6
    MM4_STORE_B_AND_SYNC _nxt_buf
        .else
    MM4_STORE_B_NO_ADV _nxt_buf
        .endif
    .endr

    s_sub_co_u32       s12, s12, 1
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     tail_buf1
    s_add_co_u32       s16, s16, $(Q5K_SB_BYTES)
    s_add_co_ci_u32    s17, s17, 0
    s_add_co_u32       s18, s18, 128
    s_add_co_ci_u32    s19, s19, 0
    global_load_b128   v[$(Q5K_HDR):$(Q5K_HDR+3)], v10, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[$(Q5K_QH):$(Q5K_QH+3)],   v11, s[16:17] offset:$(16*Q5K_OFF_MUL) scope:SCOPE_CU
    global_load_b128   v[$(Q5K_QS):$(Q5K_QS+3)],   v11, s[16:17] offset:$(48*Q5K_OFF_MUL) scope:SCOPE_CU
    MM4_LOAD_B
    MM4_WMMA_STEP 1
    Q5K_DEQ_HEADER_AND_SB0
    MM4_STORE_B_AND_SYNC 0
    s_branch           sb_loop

tail_buf1:
    MM4_WMMA_STEP 1
    MM4_EPILOGUE
