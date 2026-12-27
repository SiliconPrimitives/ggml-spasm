; Shared RDNA 4 (gfx1201) 4-row/wave MUL_MAT (is_mmi=0) & MUL_MAT_ID (is_mmi=1) Q8_1 bodies
.once
.include "mmi_q8_1_common.inc"

.macro Q8_1_KERNEL_Q2_K is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    ; Per-lane offsets for Q2_K (84 B/superblock, 8 lanes/superblock)
    v_lshrrev_b32      v1, 3, v0           ; sb_idx (0..3)
    v_and_b32          v2, 7, v0           ; ib (0..7)
    v_mul_lo_u32       v1, v1, 84          ; sb_off = sb_idx * 84
    v_lshlrev_b32      v50, 1, v2          ; 2 * ib
    v_add_nc_u32       v50, v1, v50        ; sc_off = sb_off + 2 * ib
    v_lshrrev_b32      v5, 2, v2           ; g = ib >> 2 (0 or 1)
    v_lshlrev_b32      v5, 5, v5           ; g * 32
    v_add_nc_u32       v5, 16, v5          ; 16 + g * 32
    v_add_nc_u32       v5, v1, v5          ; qs_off = sb_off + 16 + g * 32
    v_and_b32          v51, 3, v2
    v_lshlrev_b32      v51, 1, v51         ; q_sh = (ib & 3) * 2 (0, 2, 4, 6)
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x03030303
    s_lshr_b32         s32, s24, 8         ; n_sb = K / 256
    s_lshr_b32         s33, s32, 2         ; n_full = n_sb / 4
    s_and_b32          s34, s32, 3         ; rem_sb
    s_lshl_b32         s34, s34, 3         ; rem_lanes
    s_mov_b32          s35, 0              ; tail_done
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
    ; Row 0 -> dm=v20, sc=v21, qs=v[24:31]; Row 1 -> dm=v22, sc=v23, qs=v[32:39]
    .for _r, 0, 2
        .set _sr, (_r == 0 ? 16 : 6)
        .set _dm, 20 + _r*2
        .set _q,  24 + _r*8
    global_load_b32    v$(_dm),           v1,  s[$(_sr):$(_sr+1)] offset:80 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_dm+1),         v50, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q):$(_q+3)],  v5,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q+4):$(_q+7)],v5,  s[$(_sr):$(_sr+1)] offset:16 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
        .set _sl, _r & 1
        .set _dm, 20 + _sl*2
        .set _sc, 21 + _sl*2
        .set _q,  24 + _sl*8
    ARCH_WAIT_LOAD     $(_r < 3 ? 4 : 0)
        .if _r == 0
    v_bfe_i32          v52, v19, 0, 16
    v_ashrrev_i32      v53, 16, v19
        .endif
        .for _w, 0, 4
    v_lshrrev_b32      v40, v51, v$(_q+_w)
    v_and_b32          v40, s37, v40
            .if _w == 0
    v_dot4_i32_i8      v41, v40, v10, 0
            .else
    v_dot4_i32_i8      v41, v40, v$(10+_w), v41
            .endif
        .endr
        .for _w, 0, 4
    v_lshrrev_b32      v40, v51, v$(_q+4+_w)
    v_and_b32          v40, s37, v40
            .if _w == 0
    v_dot4_i32_i8      v42, v40, v14, 0
            .else
    v_dot4_i32_i8      v42, v40, v$(14+_w), v42
            .endif
        .endr
    v_and_b32          v43, 15, v$(_sc)
    v_bfe_u32          v44, v$(_sc), 8, 4
    v_mul_lo_u32       v41, v41, v43
    v_mul_lo_u32       v42, v42, v44
    v_add_nc_u32       v41, v41, v42
    v_cvt_f32_i32      v41, v41
    v_bfe_u32          v43, v$(_sc), 4, 4
    v_lshrrev_b32      v44, 12, v$(_sc)
    v_mul_lo_u32       v43, v43, v52
    v_mul_lo_u32       v44, v44, v53
    v_add_nc_u32       v43, v43, v44
    v_cvt_f32_i32      v43, v43
    v_cvt_f32_f16      v45, v$(_dm)
    v_lshrrev_b32      v46, 16, v$(_dm)
    v_cvt_f32_f16      v46, v46
    v_mul_f32          v45, v45, v18
    v_mul_f32          v46, v46, v18
    v_fma_f32          v$(6+_r), v41, v45, v$(6+_r)
    v_fma_f32          v$(6+_r), -v43, v46, v$(6+_r)
        .if _r < 2
            .set _sr, (_r == 0 ? 44 : 46)
    global_load_b32    v$(_dm),           v1,  s[$(_sr):$(_sr+1)] offset:80 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_sc),           v50, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q):$(_q+3)],  v5,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q+4):$(_q+7)],v5,  s[$(_sr):$(_sr+1)] offset:16 $(ARCH_SCOPE_CU)
        .endif
    .endr

    s_cmp_lg_u32       s35, 0
    s_cbranch_scc1     tail_finished
    MMI_Q8_1_LOOP_ADV 336
    MMI_Q8_1_TAIL short_form=1
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q3_K is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    ; Per-lane offsets for Q3_K (110 B/superblock, 8 lanes/superblock)
    v_lshrrev_b32      v1, 3, v0           ; sb_idx (0..3)
    v_and_b32          v2, 7, v0           ; ib (0..7) == hm_bit
    v_mul_lo_u32       v1, v1, 110         ; sb_off = sb_idx * 110 (also hmask off!)
    v_lshrrev_b32      v5, 2, v2           ; g = ib >> 2 (0 or 1)
    v_lshlrev_b32      v5, 5, v5           ; g * 32
    v_add_nc_u32       v5, 32, v5          ; 32 + g * 32
    v_add_nc_u32       v5, v1, v5          ; qs_off = sb_off + 32 + g * 32
    v_and_b32          v50, 3, v2
    v_lshlrev_b32      v50, 1, v50         ; (ib & 3) * 2 (0, 2, 4, 6)
    v_mov_b32          v51, v50            ; q_sh = (ib & 3) * 2
    v_add_nc_u32       v50, 96, v50
    v_add_nc_u32       v50, v1, v50        ; sc_lo_off = sb_off + 96 + (ib & 3) * 2
    v_and_b32          v54, 1, v2
    v_lshlrev_b32      v54, 1, v54         ; (ib & 1) * 2 (0 or 2)
    v_add_nc_u32       v54, 104, v54
    v_add_nc_u32       v54, v1, v54        ; sc_hi_off = sb_off + 104 + (ib & 1) * 2
    v_lshrrev_b32      v55, 2, v2
    v_lshlrev_b32      v55, 2, v55         ; lo_sh = (ib >> 2) * 4 (0 or 4)
    v_lshrrev_b32      v56, 1, v2
    v_lshlrev_b32      v56, 1, v56         ; hi_sh = (ib >> 1) * 2 (0, 2, 4, 6)
    v_add_nc_u32       v57, 8, v55         ; lo_sh + 8
    v_add_nc_u32       v58, 8, v56         ; hi_sh + 8
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    s_mov_b32          s37, 0x03030303
    s_mov_b32          s38, 0x01010101
    s_lshr_b32         s32, s24, 8         ; n_sb = K / 256
    s_lshr_b32         s33, s32, 2         ; n_full = n_sb / 4
    s_and_b32          s34, s32, 3         ; rem_sb
    s_lshl_b32         s34, s34, 3         ; rem_lanes
    s_mov_b32          s35, 0              ; tail_done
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
        .set _b,  (_r == 0 ? 20 : 60)
    global_load_u16    v$(_b),              v1,  s[$(_sr):$(_sr+1)] offset:108 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+1),            v50, s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+2),            v54, s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+4):$(_b+7)],  v1,  s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+8):$(_b+11)], v1,  s[$(_sr):$(_sr+1)] offset:16  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+12):$(_b+15)],v5,  s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+16):$(_b+19)],v5,  s[$(_sr):$(_sr+1)] offset:16  $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
        .set _b, (((_r & 1) == 0) ? 20 : 60)
    ARCH_WAIT_LOAD     $(_r < 3 ? 7 : 0)
        .if _r == 0
    v_bfe_i32          v52, v19, 0, 16
    v_lshlrev_b32      v52, 2, v52
    v_ashrrev_i32      v53, 16, v19
    v_lshlrev_b32      v53, 2, v53
        .endif
        .for _w, 0, 4
    v_lshrrev_b32      v40, v51, v$(_b+12+_w)
    v_and_b32          v40, s37, v40
    v_lshrrev_b32      v41, v2,  v$(_b+4+_w)
    v_and_b32          v41, s38, v41
    v_lshl_or_b32      v40, v41, 2, v40
            .if _w == 0
    v_dot4_i32_i8      v42, v40, v10, 0
            .else
    v_dot4_i32_i8      v42, v40, v$(10+_w), v42
            .endif
        .endr
        .for _w, 0, 4
    v_lshrrev_b32      v40, v51, v$(_b+16+_w)
    v_and_b32          v40, s37, v40
    v_lshrrev_b32      v41, v2,  v$(_b+8+_w)
    v_and_b32          v41, s38, v41
    v_lshl_or_b32      v40, v41, 2, v40
            .if _w == 0
    v_dot4_i32_i8      v43, v40, v14, 0
            .else
    v_dot4_i32_i8      v43, v40, v$(14+_w), v43
            .endif
        .endr
    v_sub_nc_u32       v42, v42, v52
    v_sub_nc_u32       v43, v43, v53
    v_lshrrev_b32      v44, v55, v$(_b+1)
    v_and_b32          v44, 15, v44
    v_lshrrev_b32      v45, v56, v$(_b+2)
    v_and_b32          v45, 3, v45
    v_lshl_or_b32      v44, v45, 4, v44
    v_add_nc_u32       v44, 0xffffffe0, v44
    v_lshrrev_b32      v45, v57, v$(_b+1)
    v_and_b32          v45, 15, v45
    v_lshrrev_b32      v46, v58, v$(_b+2)
    v_and_b32          v46, 3, v46
    v_lshl_or_b32      v45, v46, 4, v45
    v_add_nc_u32       v45, 0xffffffe0, v45
    v_mul_lo_u32       v42, v42, v44
    v_mul_lo_u32       v43, v43, v45
    v_add_nc_u32       v42, v42, v43
    v_cvt_f32_i32      v42, v42
    v_cvt_f32_f16      v44, v$(_b)
    v_mul_f32          v44, v44, v18
    v_fma_f32          v$(6+_r), v42, v44, v$(6+_r)
        .if _r < 2
            .set _sr, (_r == 0 ? 44 : 46)
    global_load_u16    v$(_b),              v1,  s[$(_sr):$(_sr+1)] offset:108 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+1),            v50, s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+2),            v54, s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+4):$(_b+7)],  v1,  s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+8):$(_b+11)], v1,  s[$(_sr):$(_sr+1)] offset:16  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+12):$(_b+15)],v5,  s[$(_sr):$(_sr+1)] offset:0   $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+16):$(_b+19)],v5,  s[$(_sr):$(_sr+1)] offset:16  $(ARCH_SCOPE_CU)
        .endif
    .endr

    s_cmp_lg_u32       s35, 0
    s_cbranch_scc1     tail_finished
    MMI_Q8_1_LOOP_ADV 440
    MMI_Q8_1_TAIL short_form=1
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_Q4_K is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v2, 7, v0
    v_lshrrev_b32      v3, 1, v2
    v_and_b32          v4, 1, v2
    v_mul_lo_u32       v6, v1, 144
    v_lshlrev_b32      v7, 4, v2
    v_add_nc_u32       v7, 16, v7
    v_add_nc_u32       v2, v6, v7
    v_lshlrev_b32      v7, 8, v1
    v_lshlrev_b32      v5, 6, v3
    v_add_nc_u32       v7, v7, v5
    v_lshlrev_b32      v5, 4, v4
    v_add_nc_u32       v7, v7, v5
    v_lshlrev_b32      v4, 6, v1
    v_lshlrev_b32      v5, 4, v3
    v_add_nc_u32       v4, v4, v5
    v_and_b32          v5, 1, v3
    v_lshlrev_b32      v5, 4, v5
    v_mov_b32          v1, v6
    v_mov_b32          v3, v7

    s_mov_b32          s36, 0xf0f0f0f0
    s_mov_b32          s37, 0x0f0f0f0f
    s_mov_b32          s39, 0x00003f3f
    s_mov_b32          s40, 0x00003030
    s_mov_b32          s41, 0x00000f0f
    s_mov_b32          s42, 0x000000ff
    s_lshr_b32         s50, s24, 8         ; n_sb = K / 256
    s_lshr_b32         s33, s50, 2         ; n_full = n_sb / 4
    s_and_b32          s51, s50, 3         ; rem_sb = n_sb % 4
    s_lshl_b32         s51, s51, 3         ; rem_lanes = rem_sb * 8
    s_mov_b32          s52, 0              ; tail_done = 0

    v_mov_b32          v6,  0
    v_mov_b32          v7,  0
    v_mov_b32          v40, 0
    v_mov_b32          v41, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[24:27], v3, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[28:31], v3, s[18:19] offset:32 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[32:35], v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[8:11],  v1, s[16:17] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[12:15], v2, s[16:17] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[16:19], v1, s[6:7]   offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[20:23], v2, s[6:7]   offset:0  $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _h,   (((_r & 1) == 0) ? 8 : 16)
        .set _q,   _h + 4
        .set _acc, (_r < 2 ? 6 + _r : 38 + _r)
    ARCH_WAIT_LOAD     $(_r < 3 ? 2 : 0)
        .if _r == 0
    s_mov_b32          vcc_lo, s36
    v_bfe_i32          v36, v33, 0, 16
    v_ashrrev_i32      v37, 16, v33
    v_add_nc_u32       v36, v36, v37
    v_cvt_f32_i32      v36, v36
    v_mul_f32          v33, v36, v32
    v_bfe_i32          v36, v35, 0, 16
    v_ashrrev_i32      v37, 16, v35
    v_add_nc_u32       v36, v36, v37
    v_cvt_f32_i32      v36, v36
    v_mul_f32          v35, v36, v34
        .endif
        .for _w, 0, 4
    v_and_b32          v38, s37, v$(_q+_w)
            .if _w == 0
    v_dot4_i32_i8      v36, v38, v24, 0
            .else
    v_dot4_i32_i8      v36, v38, v$(24+_w), v36
            .endif
        .endr
        .for _w, 0, 4
    v_lshrrev_b32      v$(_q+_w), 4, v$(_q+_w)
    v_and_b32          v$(_q+_w), s37, v$(_q+_w)
            .if _w == 0
    v_dot4_i32_i8      v37, v$(_q), v28, 0
            .else
    v_dot4_i32_i8      v37, v$(_q+_w), v$(28+_w), v37
            .endif
        .endr
    v_lshrrev_b32      v$(_h+1), v5, v$(_h+1)
    v_lshrrev_b32      v$(_h+2), v5, v$(_h+2)
    v_lshrrev_b32      v$(_h+3), v5, v$(_h+3)
    v_and_b32          v38, s39, v$(_h+1)
    v_and_b32          v39, s41, v$(_h+3)
    v_lshrrev_b32      v$(_q), 2, v$(_h+1)
    v_and_or_b32       v39, s40, v$(_q), v39
    v_cndmask_b32      v38, v38, v39, vcc_lo
    v_and_b32          v39, s39, v$(_h+2)
    v_lshrrev_b32      v$(_q), 4, v$(_h+3)
    v_and_b32          v$(_q), s41, v$(_q)
    v_lshrrev_b32      v$(_q+1), 2, v$(_h+2)
    v_and_or_b32       v$(_q), s40, v$(_q+1), v$(_q)
    v_cndmask_b32      v39, v39, v$(_q), vcc_lo
    v_cvt_f32_i32      v36, v36
    v_cvt_f32_i32      v37, v37
    v_and_b32          v$(_q), s42, v38
    v_lshrrev_b32      v$(_q+1), 8, v38
    v_cvt_f32_u32      v$(_q), v$(_q)
    v_cvt_f32_u32      v$(_q+1), v$(_q+1)
    v_mul_f32          v36, v36, v$(_q)
    v_mul_f32          v37, v37, v$(_q+1)
    v_mul_f32          v36, v36, v32
    v_fma_f32          v36, v37, v34, v36
    v_cvt_f32_f16_e32  v$(_q+2), v$(_h)
    v_fma_f32          v$(_acc), v36, v$(_q+2), v$(_acc)
    v_and_b32          v$(_q), s42, v39
    v_lshrrev_b32      v$(_q+1), 8, v39
    v_cvt_f32_u32      v$(_q), v$(_q)
    v_cvt_f32_u32      v$(_q+1), v$(_q+1)
    v_mul_f32          v$(_q), v$(_q), v33
    v_fma_f32          v$(_q), v$(_q+1), v35, v$(_q)
    v_lshrrev_b32      v$(_q+2), 16, v$(_h)
    v_cvt_f32_f16_e32  v$(_q+2), v$(_q+2)
    v_mul_f32          v$(_q+2), 0.5, v$(_q+2)
    v_fma_f32          v$(_acc), -v$(_q), v$(_q+2), v$(_acc)
        .if _r < 2
            .set _sr, (_r == 0 ? 44 : 46)
    global_load_b128   v[$(_h):$(_h+3)], v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_q):$(_q+3)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
        .endif
    .endr

    MMI_Q8_1_LOOP_ADV 576
    MMI_Q8_1_TAIL rem_s=51, flag_s=52, save_s=53
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi, a0=6, a1=7, a2=40, a3=41, tmp0=36, use_dual=1
.endm

.macro Q8_1_KERNEL_Q6_K is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi

    v_lshrrev_b32      v10, 3, v0          ; sb
    v_and_b32          v11, 7, v0          ; l8
    v_lshrrev_b32      v12, 2, v11         ; half
    v_lshrrev_b32      v13, 1, v11
    v_and_b32          v13, 1, v13         ; q
    v_and_b32          v14, 1, v11         ; h
    v_mul_lo_u32       v15, v10, 210       ; sb * 210
    v_lshlrev_b32      v1, 4, v11
    v_add_nc_u32       v1, v15, v1         ; v1 = ql_off
    v_lshlrev_b32      v2, 5, v12          ; half * 32
    v_lshlrev_b32      v16, 4, v14         ; h * 16
    v_add_nc_u32       v2, v2, v16
    v_add_nc_u32       v2, 128, v2
    v_add_nc_u32       v2, v15, v2         ; v2 = qh_off
    v_lshlrev_b32      v3, 3, v12          ; half * 8
    v_lshlrev_b32      v16, 1, v13         ; q * 2
    v_add_nc_u32       v3, v3, v16
    v_add_nc_u32       v3, v3, v14         ; + h
    v_add_nc_u32       v3, 192, v3
    v_add_nc_u32       v3, v15, v3         ; v3 = sc_off
    v_add_nc_u32       v4, 208, v15        ; v4 = d_off
    v_lshlrev_b32      v5, 8, v10          ; sb * 256
    v_lshlrev_b32      v16, 7, v12         ; half * 128
    v_add_nc_u32       v5, v5, v16
    v_lshlrev_b32      v16, 5, v13         ; q * 32
    v_add_nc_u32       v5, v5, v16
    v_lshlrev_b32      v16, 4, v14         ; h * 16
    v_add_nc_u32       v5, v5, v16         ; v5 = qs_x_off
    v_lshlrev_b32      v6, 6, v10          ; sb * 64
    v_lshlrev_b32      v16, 5, v12         ; half * 32
    v_add_nc_u32       v6, v6, v16
    v_lshlrev_b32      v16, 3, v13         ; q * 8
    v_add_nc_u32       v6, v6, v16         ; v6 = ds_x_off
    v_lshlrev_b32      v8, 1, v13          ; v8 = q * 2
    v_sub_nc_u32       v7, 4, v8           ; v7 = 4 - q * 2
    v_lshlrev_b32      v9, 4, v14          ; v9 = h * 16

    s_mov_b32          s37, 0x0f0f0f0f
    s_mov_b32          s38, 0x30303030
    s_lshr_b32         s50, s24, 8         ; n_sb = K / 256
    s_lshr_b32         s33, s50, 2         ; n_full = n_sb / 4
    s_and_b32          s51, s50, 3         ; rem_sb = n_sb % 4
    s_lshl_b32         s51, s51, 3         ; rem_lanes = rem_sb * 8
    s_mov_b32          s52, 0              ; tail_done = 0

    v_mov_b32          v10, 0
    v_mov_b32          v11, 0
    v_mov_b32          v12, 0
    v_mov_b32          v13, 0

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[14:17], v5, s[18:19] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b128   v[18:21], v5, s[18:19] offset:64 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[22:23], v6, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    global_load_b64    v[24:25], v6, s[20:21] offset:16 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 2
        .set _sr, (_r == 0 ? 16 : 6)
        .set _b,  (_r == 0 ? 26 : 37)
    global_load_b128   v[$(_b):$(_b+3)],   v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+4):$(_b+7)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_i8     v$(_b+8),           v3, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_i8     v$(_b+9),           v3, s[$(_sr):$(_sr+1)] offset:4 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+10),          v4, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
        .set _b, (((_r & 1) == 0) ? 26 : 37)
    ARCH_WAIT_LOAD     $(_r < 3 ? 5 : 0)
        .if _r == 0
    v_bfe_i32          v23, v23, v9, 16
    v_lshlrev_b32      v23, 5, v23
    v_bfe_i32          v25, v25, v9, 16
    v_lshlrev_b32      v25, 5, v25
        .endif
        .for _w, 0, 4
    v_and_b32          v50, s37, v$(_b+_w)
    v_lshlrev_b32      v51, v7, v$(_b+4+_w)
    v_and_or_b32       v50, v51, s38, v50
            .if _w == 0
    v_dot4_i32_i8      v48, v50, v14, 0
            .else
    v_dot4_i32_i8      v48, v50, v$(14+_w), v48
            .endif
        .endr
        .for _w, 0, 4
    v_lshrrev_b32      v50, 4, v$(_b+_w)
    v_and_b32          v50, s37, v50
    v_lshrrev_b32      v51, v8, v$(_b+4+_w)
    v_and_or_b32       v50, v51, s38, v50
            .if _w == 0
    v_dot4_i32_i8      v49, v50, v18, 0
            .else
    v_dot4_i32_i8      v49, v50, v$(18+_w), v49
            .endif
        .endr
    v_sub_nc_u32       v48, v48, v23
    v_sub_nc_u32       v49, v49, v25
    v_mul_i32_i24      v48, v48, v$(_b+8)
    v_mul_i32_i24      v49, v49, v$(_b+9)
    v_cvt_f32_i32      v48, v48
    v_cvt_f32_i32      v49, v49
    v_mul_f32          v48, v48, v22
    v_fma_f32          v48, v49, v24, v48
    v_cvt_f32_f16_e32  v50, v$(_b+10)
    v_fma_f32          v$(10+_r), v48, v50, v$(10+_r)
        .if _r < 2
            .set _sr, (_r == 0 ? 44 : 46)
    global_load_b128   v[$(_b):$(_b+3)],   v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(_b+4):$(_b+7)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_i8     v$(_b+8),           v3, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_i8     v$(_b+9),           v3, s[$(_sr):$(_sr+1)] offset:4 $(ARCH_SCOPE_CU)
    global_load_u16    v$(_b+10),          v4, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
        .endif
    .endr

    MMI_Q8_1_LOOP_ADV 840
    MMI_Q8_1_TAIL rem_s=51, flag_s=52, save_s=53
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi, a0=10, a1=11, a2=12, a3=13, tmp0=48, use_dual=1
.endm
