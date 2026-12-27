; Shared RDNA 4 (gfx1201) 4-row/wave MUL_MAT (is_mmi=0) & MUL_MAT_ID (is_mmi=1) Q8_1 bodies
.once
.include "mmi_q8_1_common.inc"

.macro Q8_1_KERNEL_Q1_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v1, 2, v0           ; blk = lane >> 2 (0..7)
    v_mul_lo_u32       v1, v1, 18          ; d_off = blk * 18
    v_and_b32          v2, 3, v0           ; sub = lane & 3
    v_lshlrev_b32      v2, 2, v2           ; sub * 4
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2          ; qs_off = blk * 18 + 2 + sub * 4
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x00204081     ; 4-bit -> 4-byte bit0 scatter
    s_mov_b32          s38, 0x01010101     ; bit0 mask
    s_lshr_b32         s32, s24, 5         ; n_q8_blks = K / 32
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0
    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r), v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v$(24+_r), v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42       ; sum_x_i
        .endif
        .for _w, 0, 8
    v_bfe_u32          v41, v$(24+_r), $(_w*4), 4
    v_mul_lo_u32       v41, v41, s37
    v_and_b32          v41, s38, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
        .endr
    v_lshlrev_b32      v40, 1, v40
    v_sub_nc_u32       v40, v40, v19       ; 2*dot(bit, x_q) - sum_x
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, v$(20+_r)
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 144
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q2_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v1, 1, v0           ; blk = lane >> 1 (0..15)
    v_mul_lo_u32       v1, v1, 18          ; d_off = blk * 18
    v_and_b32          v2, 1, v0           ; sub = lane & 1
    v_lshlrev_b32      v2, 3, v2           ; sub * 8
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2          ; qs_off = blk * 18 + 2 + sub * 8
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x41           ; 2x2-bit -> 2-byte scatter
    s_mov_b32          s38, 0x03030303     ; 2-bit mask
    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0
    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r),     v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v$(24+_r*2),   v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v$(25+_r*2),   v2, s[$(_sr):$(_sr+1)] offset:4 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(9 - _r*3)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42       ; sum_x_i
        .endif
        .for _w, 0, 8
            .set _q, 24 + _r*2 + (_w >> 2)
            .set _b, (_w & 3) * 8
    v_bfe_u32          v41, v$(_q), $(_b), 4
    v_bfe_u32          v42, v$(_q), $(_b+4), 4
    v_lshl_or_b32      v41, v42, 16, v41
    v_mul_lo_u32       v41, v41, s37
    v_and_b32          v41, s38, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
        .endr
    v_sub_nc_u32       v40, v40, v19       ; dot(q - 1, x_q)
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, v$(20+_r)
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 288
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q4_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_mul_lo_u32       v1, v0, 18
    v_add_nc_u32       v2, 2, v1
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x0f0f0f0f
    s_lshr_b32         s33, s24, 10

    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r),             v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .if _r == 0
    v_bfe_i32          v40, v19, 0, 16
    v_ashrrev_i32      v41, 16, v19
    v_add_nc_u32       v40, v40, v41
    v_lshlrev_b32      v19, 3, v40
        .endif
        .for _w, 0, 4
    v_and_b32          v42, s37, v$(24+_r*4+_w)
            .if _w == 0
    v_dot4_i32_i8      v40, v42, v10, 0
            .else
    v_dot4_i32_i8      v40, v42, v$(10+_w), v40
            .endif
        .endr
        .for _w, 0, 4
    v_lshrrev_b32      v$(24+_r*4+_w), 4, v$(24+_r*4+_w)
    v_and_b32          v$(24+_r*4+_w), s37, v$(24+_r*4+_w)
    v_dot4_i32_i8      v40, v$(24+_r*4+_w), v$(14+_w), v40
        .endr
    v_sub_nc_u32       v40, v40, v19
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16_e32  v41, v$(20+_r)
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 576
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi, use_dual=1, emit_reduce_label=0
.endm

.macro Q8_1_KERNEL_Q4_1 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_mul_lo_u32       v1, v0, 20
    v_add_nc_u32       v2, 4, v1
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x0f0f0f0f

    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0

    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_b32    v$(20+_r),             v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42
    v_cvt_f32_i32      v19, v19
    v_mul_f32          v19, v19, v18
        .endif
        .for _w, 0, 4
            .set _qr, (24 + _r*4 + _w)
    v_and_b32          v41, s37, v$(_qr)
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
    v_lshrrev_b32      v42, 4, v$(_qr)
    v_and_b32          v42, s37, v42
    v_dot4_i32_i8      v40, v42, v$(14+_w), v40
        .endr
    v_cvt_f32_i32      v40, v40
    v_lshrrev_b32      v42, 16, v$(20+_r)
    v_cvt_f32_f16      v41, v$(20+_r)
    v_cvt_f32_f16      v42, v42
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v42, v19, v$(6+_r)
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 640
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q5_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_mul_lo_u32       v1, v0, 22
    v_add_nc_u32       v2, 6, v1
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x0f0f0f0f
    s_mov_b32          s38, 0x02040810
    s_mov_b32          s39, 0x10101010

    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0

    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r),             v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v$(45+_r),             v1, s[$(_sr):$(_sr+1)] offset:2 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(9 - _r*3)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42
    v_lshlrev_b32      v19, 4, v19
        .endif
        .for _w, 0, 4
            .set _qr, (24 + _r*4 + _w)
    v_bfe_u32          v43, v$(45+_r), $(_w*4), 4
    v_mul_lo_u32       v43, v43, s38
    v_and_b32          v41, s37, v$(_qr)
    v_and_or_b32       v41, v43, s39, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
    v_bfe_u32          v44, v$(45+_r), $(16 + _w*4), 4
    v_mul_lo_u32       v44, v44, s38
    v_lshrrev_b32      v42, 4, v$(_qr)
    v_and_b32          v42, s37, v42
    v_and_or_b32       v42, v44, s39, v42
    v_dot4_i32_i8      v40, v42, v$(14+_w), v40
        .endr
    v_sub_nc_u32       v40, v40, v19
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, v$(20+_r)
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 704
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q5_1 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_mul_lo_u32       v1, v0, 24
    v_add_nc_u32       v2, 8, v1
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x0f0f0f0f
    s_mov_b32          s38, 0x02040810
    s_mov_b32          s39, 0x10101010

    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0

    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
        .set _h0, (_r < 2 ? 20 + _r*2 : 45 + (_r-2)*2)
    global_load_b64    v[$(_h0):$(_h0+1)],    v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
        .set _h0, (_r < 2 ? 20 + _r*2 : 45 + (_r-2)*2)
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42
    v_cvt_f32_i32      v19, v19
    v_mul_f32          v19, v19, v18
        .endif
        .for _w, 0, 4
            .set _qr, (24 + _r*4 + _w)
    v_bfe_u32          v43, v$(_h0+1), $(_w*4), 4
    v_mul_lo_u32       v43, v43, s38
    v_and_b32          v41, s37, v$(_qr)
    v_and_or_b32       v41, v43, s39, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
    v_bfe_u32          v44, v$(_h0+1), $(16 + _w*4), 4
    v_mul_lo_u32       v44, v44, s38
    v_lshrrev_b32      v42, 4, v$(_qr)
    v_and_b32          v42, s37, v42
    v_and_or_b32       v42, v44, s39, v42
    v_dot4_i32_i8      v40, v42, v$(14+_w), v40
        .endr
    v_cvt_f32_i32      v40, v40
    v_lshrrev_b32      v42, 16, v$(_h0)
    v_cvt_f32_f16      v41, v$(_h0)
    v_cvt_f32_f16      v42, v42
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v42, v19, v$(6+_r)
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 768
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_TQ1_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v1, 3, v0           ; sb = lane >> 3 (0..3)
    v_mul_lo_u32       v1, v1, 54          ; sb_off = sb * 54
    v_and_b32          v5, 7, v0           ; ib = lane & 7
    v_mov_b32          v44, 0
    v_cmp_gt_u32       vcc_lo, 5, v5
    v_cndmask_b32      v2, 32, v44, vcc_lo
    v_add_nc_u32       v2, v1, v2
    v_mov_b32          v44, 16
    v_cndmask_b32      v45, 32, v44, vcc_lo
    v_mov_b32          v44, 48
    v_cmp_eq_u32       vcc_lo, 7, v5
    v_cndmask_b32      v45, v45, v44, vcc_lo
    v_add_nc_u32       v45, v1, v45
    v_mov_b32          v44, 0
    v_cndmask_b32      v51, 4, v44, vcc_lo
    v_add_nc_u32       v51, v45, v51       ; hi word 5 off
    v_cndmask_b32      v52, 8, v44, vcc_lo
    v_add_nc_u32       v52, v45, v52       ; hi word 6 off
    v_cndmask_b32      v53, 12, v44, vcc_lo
    v_add_nc_u32       v53, v45, v53       ; hi word 7 off
    v_mov_b32          v46, 1
    v_mov_b32          v44, 3
    v_cmp_eq_u32       vcc_lo, 1, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v44, 9
    v_cmp_eq_u32       vcc_lo, 2, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v44, 27
    v_cmp_eq_u32       vcc_lo, 3, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v44, 81
    v_cmp_eq_u32       vcc_lo, 4, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v44, 9
    v_cmp_eq_u32       vcc_lo, 6, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v44, 81
    v_cmp_eq_u32       vcc_lo, 7, v5
    v_cndmask_b32      v46, v46, v44, vcc_lo
    v_mov_b32          v47, v46
    v_mov_b32          v44, 3
    v_cmp_eq_u32       vcc_lo, 5, v5
    v_cndmask_b32      v47, v47, v44, vcc_lo
    v_mov_b32          v44, 27
    v_cmp_eq_u32       vcc_lo, 6, v5
    v_cndmask_b32      v47, v47, v44, vcc_lo
    v_mov_b32          v48, v47
    v_mov_b32          v49, v47
    v_mov_b32          v50, v47
    v_cmp_eq_u32       vcc_lo, 7, v5
    v_mov_b32          v44, 1
    v_cndmask_b32      v47, v47, v44, vcc_lo
    v_mov_b32          v44, 3
    v_cndmask_b32      v48, v48, v44, vcc_lo
    v_mov_b32          v44, 9
    v_cndmask_b32      v49, v49, v44, vcc_lo
    v_mov_b32          v44, 27
    v_cndmask_b32      v50, v50, v44, vcc_lo

    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x00ff00ff
    s_mov_b32          s38, 0x00030003
    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0
    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v28,      v1,  s[$(_sr):$(_sr+1)] offset:52 $(ARCH_SCOPE_CU)
    global_load_b128   v[20:23], v2,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v24,      v45, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v25,      v51, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v26,      v52, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v27,      v53, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42       ; sum_x_i
        .endif
        .for _w, 0, 8
            .set _p, (_w < 4 ? 46 : 47 + (_w - 4))
    v_and_b32          v41, s37, v$(20+_w)
    v_mul_lo_u32       v41, v41, v$(_p)
    v_and_b32          v41, s37, v41
    v_mul_lo_u32       v41, v41, 3
    v_lshrrev_b32      v41, 8, v41
    v_and_b32          v41, s38, v41
    v_lshrrev_b32      v42, 8, v$(20+_w)
    v_and_b32          v42, s37, v42
    v_mul_lo_u32       v42, v42, v$(_p)
    v_and_b32          v42, s37, v42
    v_mul_lo_u32       v42, v42, 3
    v_lshrrev_b32      v42, 8, v42
    v_and_b32          v42, s38, v42
    v_lshl_or_b32      v41, v42, 8, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
        .endr
    v_sub_nc_u32       v40, v40, v19
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, v28
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 216
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_TQ2_0 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v1, 3, v0           ; sb = lane >> 3 (0..3)
    v_mul_lo_u32       v1, 66, v1          ; sb_off = sb * 66
    v_and_b32          v5, 7, v0           ; ib = lane & 7
    v_lshrrev_b32      v2, 2, v5           ; half = ib >> 2 (0 or 1)
    v_lshlrev_b32      v2, 5, v2           ; half * 32
    v_add_nc_u32       v2, v1, v2          ; qs_off = sb * 66 + half * 32
    v_and_b32          v5, 3, v5
    v_lshlrev_b32      v5, 1, v5           ; shift = (ib & 3) * 2 (0,2,4,6)
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x03030303
    s_lshr_b32         s32, s24, 5
    s_lshr_b32         s33, s32, 5
    s_and_b32          s34, s32, 31
    s_mov_b32          s35, 0
    v_mov_b32          v6, 0
    v_mov_b32          v7, 0
    v_mov_b32          v8, 0
    v_mov_b32          v9, 0
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[14:17], v3, s[18:19] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[18:19], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    .for _r, 0, 2
        .set _sr, (_r == 0 ? 16 : 6)
        .set _q,  (_r == 0 ? 20 : 29)
    global_load_u16    v$(_q+8),           v1, s[$(_sr):$(_sr+1)] offset:64 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q):$(_q+3)],   v2, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q+4):$(_q+7)], v2, s[$(_sr):$(_sr+1)] offset:16 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
        .set _q, (((_r & 1) == 0) ? 20 : 29)
    ARCH_WAIT_LOAD     $(_r < 3 ? 3 : 0)
        .if _r == 0
    v_bfe_i32          v41, v19, 0, 16
    v_bfe_i32          v42, v19, 16, 16
    v_add_nc_u32       v19, v41, v42       ; sum_x_i
        .endif
        .for _w, 0, 8
    v_lshrrev_b32      v41, v5, v$(_q+_w)
    v_and_b32          v41, s37, v41
            .if _w == 0
    v_dot4_i32_i8      v40, v41, v10, 0
            .else
    v_dot4_i32_i8      v40, v41, v$(10+_w), v40
            .endif
        .endr
    v_sub_nc_u32       v40, v40, v19
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_f16      v41, v$(_q+8)
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
        .if _r < 2
            .set _sr, (_r == 0 ? 44 : 46)
    global_load_u16    v$(_q+8),           v1, s[$(_sr):$(_sr+1)] offset:64 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q):$(_q+3)],   v2, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q+4):$(_q+7)], v2, s[$(_sr):$(_sr+1)] offset:16 $(ARCH_SCOPE_CU)
        .endif
    .endr

    MMI_Q8_1_LOOP_ADV 264
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm
