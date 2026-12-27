; Shared RDNA 4 (gfx1201) 4-row/wave MUL_MAT (is_mmi=0) & MUL_MAT_ID (is_mmi=1) Q8_1 bodies
.once
.include "mmi_q8_1_common.inc"
.include "iq_sign_macros.inc"

.macro Q8_1_KERNEL_IQ1_S is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0           ; sb = lane >> 3 (0..3)
    v_and_b32          v5, 7, v0           ; ib = lane & 7 (0..7)
    v_lshlrev_b32      v3, 5, v0           ; qs_x_off = lane * 32
    v_lshlrev_b32      v4, 3, v0           ; ds_x_off = lane * 8
    v_mul_lo_u32       v1, 50, v1          ; sb * 50
    v_lshlrev_b32      v2, 2, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2          ; sb*50 + 2 + ib*4 (qs4)
    v_lshlrev_b32      v44, 1, v5
    v_add_nc_u32       v44, 34, v44
    v_add_nc_u32       v44, v1, v44        ; sb*50 + 34 + ib*2 (qh16)
    s_mov_b32          s48, 0x3e000000     ; 0.125f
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
    global_load_u16    v20, v1,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v21, v2,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_u16    v22, v44, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .if _r == 0
    v_bfe_i32          v36, v19, 0, 16
    v_bfe_i32          v37, v19, 16, 16
    v_add_nc_u32       v19, v36, v37
        .endif
        .for _j, 0, 4
    v_bfe_u32          v36, v21, $(_j*8), 8
    v_bfe_u32          v37, v22, $(_j*3), 3
    v_lshl_or_b32      v36, v37, 8, v36
    v_lshlrev_b32      v36, 3, v36
    global_load_b64    v[$(24+_j*2):$(25+_j*2)], v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _k, 0, 8
            .if _k == 0
    v_dot4_i32_i8      v41, v24, v10, 0
            .else
    v_dot4_i32_i8      v41, v$(24+_k), v$(10+_k), v41
            .endif
        .endr
    v_lshlrev_b32      v41, 3, v41
    v_add_nc_u32       v36, v41, v19
    v_sub_nc_u32       v37, v41, v19
    v_and_b32          v38, 0x8000, v22
    v_cmp_ne_u32       vcc_lo, 0, v38
    v_cndmask_b32      v41, v36, v37, vcc_lo
    v_bfe_u32          v36, v22, 12, 3
    v_lshl_or_b32      v36, v36, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 200
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ1_M is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 56, v1
    v_lshlrev_b32      v2, 2, v5
    v_add_nc_u32       v2, v1, v2
    v_lshlrev_b32      v44, 1, v5
    v_add_nc_u32       v44, 32, v44
    v_add_nc_u32       v44, v1, v44
    v_and_b32          v45, 6, v5
    v_add_nc_u32       v45, 48, v45
    v_add_nc_u32       v45, v1, v45
    v_and_b32          v46, 1, v5
    v_mul_lo_u32       v46, v46, 6
    v_add_nc_u32       v47, 3, v46
    s_mov_b32          s48, 0x3e000000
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
    global_load_b64    v[32:33], v1,  s[$(_sr):$(_sr+1)] offset:48 $(ARCH_SCOPE_CU)
    global_load_b32    v21,      v2,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_u16    v22,      v44, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_u16    v23,      v45, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .if _r == 0
            .for _j, 0, 4
    v_dot4_i32_i8      v$(48+_j), s38, v$(10+_j*2), 0
    v_dot4_i32_i8      v$(48+_j), s38, v$(11+_j*2), v$(48+_j)
            .endr
        .endif
        .for _j, 0, 4
    v_bfe_u32          v36, v21, $(_j*8), 8
    v_bfe_u32          v37, v22, $(_j*4), 3
    v_lshl_or_b32      v36, v37, 8, v36
    v_lshlrev_b32      v36, 3, v36
    global_load_b64    v[$(24+_j*2):$(25+_j*2)], v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    v_bfe_u32          v20, v32, 12, 4
    v_lshrrev_b32      v36, 24, v32
    v_and_b32          v36, 0x00f0, v36
    v_or_b32           v20, v20, v36
    v_lshrrev_b32      v36, 4, v33
    v_and_b32          v36, 0x0f00, v36
    v_or_b32           v20, v20, v36
    v_lshrrev_b32      v36, 16, v33
    v_and_b32          v36, 0xf000, v36
    v_or_b32           v20, v20, v36
    v_cvt_f32_f16      v20, v20
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
            .set _acc, (_j < 2 ? 41 : 42)
    v_dot4_i32_i8      v36, v$(24+_j*2), v$(10+_j*2), 0
    v_dot4_i32_i8      v36, v$(25+_j*2), v$(11+_j*2), v36
    v_lshlrev_b32      v36, 3, v36
    v_add_nc_u32       v37, v36, v$(48+_j)
    v_sub_nc_u32       v38, v36, v$(48+_j)
    v_bfe_u32          v39, v22, $(_j*4 + 3), 1
    v_cmp_ne_u32       vcc_lo, 0, v39
    v_cndmask_b32      v36, v37, v38, vcc_lo
            .if (_j & 1) == 0
    v_mov_b32          v$(_acc), v36
            .else
    v_add_nc_u32       v$(_acc), v$(_acc), v36
            .endif
        .endr
    v_bfe_u32          v36, v23, v46, 3
    v_lshl_or_b32      v36, v36, 1, 1
    v_bfe_u32          v37, v23, v47, 3
    v_lshl_or_b32      v37, v37, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_mul_lo_u32       v42, v42, v37
    v_add_nc_u32       v41, v41, v42
    v_cvt_f32_i32      v41, v41
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 224
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ2_XXS is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 66, v1
    v_lshlrev_b32      v2, 3, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2
    s_mov_b32          s48, 0x3e000000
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
    global_load_u16    v20,      v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b64    v[21:22], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
    v_bfe_u32          v36, v21, $(_j*8), 8
    v_lshlrev_b32      v36, 3, v36
    global_load_b64    v[$(24+_j*2):$(25+_j*2)], v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
    iq_sign7_pair_apply v$(24+_j*2), v$(25+_j*2), v22, $(_j*7), v36, v37, v38, v39, v40, s37, s38, s39
            .if _j == 0
    v_dot4_i32_i8      v41, v24, v10, 0
            .else
    v_dot4_i32_i8      v41, v$(24+_j*2), v$(10+_j*2), v41
            .endif
    v_dot4_i32_i8      v41, v$(25+_j*2), v$(11+_j*2), v41
        .endr
    v_lshrrev_b32      v36, 28, v22
    v_lshl_or_b32      v36, v36, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 264
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ2_XS is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 74, v1
    v_lshlrev_b32      v2, 3, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2
    v_add_nc_u32       v44, 66, v5
    v_add_nc_u32       v44, v1, v44
    s_mov_b32          s48, 0x3e000000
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
    global_load_u16    v20,      v1,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b64    v[21:22], v2,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v23,      v44, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
    v_bfe_u32          v36, v$(21+_j/2), $((_j&1)*16), 9
    v_lshlrev_b32      v36, 3, v36
    global_load_b64    v[$(24+_j*2):$(25+_j*2)], v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
            .set _acc, (_j < 2 ? 41 : 42)
    iq_sign7_pair_apply v$(24+_j*2), v$(25+_j*2), v$(21+_j/2), $((_j&1)*16 + 9), v36, v37, v38, v39, v40, s37, s38, s39
            .if (_j & 1) == 0
    v_dot4_i32_i8      v$(_acc), v$(24+_j*2), v$(10+_j*2), 0
            .else
    v_dot4_i32_i8      v$(_acc), v$(24+_j*2), v$(10+_j*2), v$(_acc)
            .endif
    v_dot4_i32_i8      v$(_acc), v$(25+_j*2), v$(11+_j*2), v$(_acc)
        .endr
    v_and_b32          v36, 15, v23
    v_lshl_or_b32      v36, v36, 1, 1
    v_lshrrev_b32      v37, 4, v23
    v_lshl_or_b32      v37, v37, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_mul_lo_u32       v42, v42, v37
    v_add_nc_u32       v41, v41, v42
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 296
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ2_S is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 82, v1
    v_lshlrev_b32      v2, 2, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2
    v_add_nc_u32       v44, 66, v5
    v_add_nc_u32       v44, v1, v44
    s_mov_b32          s48, 0x3e000000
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
    global_load_u16    v20, v1,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v21, v2,  s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_b32    v22, v2,  s[$(_sr):$(_sr+1)] offset:32 $(ARCH_SCOPE_CU)
    global_load_u8     v23, v44, s[$(_sr):$(_sr+1)] offset:0  $(ARCH_SCOPE_CU)
    global_load_u8     v35, v44, s[$(_sr):$(_sr+1)] offset:8  $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
    v_bfe_u32          v36, v21, $(_j*8), 8
    v_bfe_u32          v37, v23, $(_j*2), 2
    v_lshl_or_b32      v36, v37, 8, v36
    v_lshlrev_b32      v36, 3, v36
    global_load_b64    v[$(24+_j*2):$(25+_j*2)], v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
            .set _acc, (_j < 2 ? 41 : 42)
    v_bfe_u32          v38, v22, $(_j*8), 4
    v_bfe_u32          v39, v22, $(_j*8 + 4), 4
    v_mul_lo_u32       v37, v38, s37
    v_and_b32          v37, s38, v37
    v_mul_lo_u32       v40, s39, v37
    v_xor_b32          v$(24+_j*2), v$(24+_j*2), v40
    v_add_nc_u32       v$(24+_j*2), v$(24+_j*2), v37
    v_mul_lo_u32       v37, v39, s37
    v_and_b32          v37, s38, v37
    v_mul_lo_u32       v40, s39, v37
    v_xor_b32          v$(25+_j*2), v$(25+_j*2), v40
    v_add_nc_u32       v$(25+_j*2), v$(25+_j*2), v37
            .if (_j & 1) == 0
    v_dot4_i32_i8      v$(_acc), v$(24+_j*2), v$(10+_j*2), 0
            .else
    v_dot4_i32_i8      v$(_acc), v$(24+_j*2), v$(10+_j*2), v$(_acc)
            .endif
    v_dot4_i32_i8      v$(_acc), v$(25+_j*2), v$(11+_j*2), v$(_acc)
        .endr
    v_and_b32          v36, 15, v35
    v_lshl_or_b32      v36, v36, 1, 1
    v_lshrrev_b32      v37, 4, v35
    v_lshl_or_b32      v37, v37, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_mul_lo_u32       v42, v42, v37
    v_add_nc_u32       v41, v41, v42
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 328
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ3_XXS is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 98, v1
    v_lshlrev_b32      v2, 3, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2
    v_lshlrev_b32      v44, 2, v5
    v_add_nc_u32       v44, 66, v44
    v_add_nc_u32       v44, v1, v44
    s_mov_b32          s48, 0x3e800000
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
    global_load_u16    v20,      v1,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b64    v[21:22], v2,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v23,      v44, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .for _k, 0, 8
    v_bfe_u32          v36, v$(21+_k/4), $((_k&3)*8), 8
    v_lshlrev_b32      v36, 2, v36
    global_load_b32    v$(24+_k), v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _j, 0, 4
    iq_sign7_pair_apply v$(24+_j*2), v$(25+_j*2), v23, $(_j*7), v36, v37, v38, v39, v40, s37, s38, s39
            .if _j == 0
    v_dot4_i32_i8      v41, v24, v10, 0
            .else
    v_dot4_i32_i8      v41, v$(24+_j*2), v$(10+_j*2), v41
            .endif
    v_dot4_i32_i8      v41, v$(25+_j*2), v$(11+_j*2), v41
        .endr
    v_lshrrev_b32      v36, 28, v23
    v_lshl_or_b32      v36, v36, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, s48, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 392
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ3_S is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, has_lut=1

    s_mov_b32          s37, 0x00204081
    s_mov_b32          s38, 0x01010101
    s_mov_b32          s39, 0xff
    v_lshrrev_b32      v1, 3, v0
    v_and_b32          v5, 7, v0
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0
    v_mul_lo_u32       v1, 110, v1
    v_lshlrev_b32      v2, 3, v5
    v_add_nc_u32       v2, 2, v2
    v_add_nc_u32       v2, v1, v2
    v_add_nc_u32       v44, 66, v5
    v_add_nc_u32       v44, v1, v44
    v_lshlrev_b32      v45, 2, v5
    v_add_nc_u32       v45, 74, v45
    v_add_nc_u32       v45, v1, v45
    v_lshrrev_b32      v46, 1, v5
    v_add_nc_u32       v46, 106, v46
    v_add_nc_u32       v46, v1, v46
    v_and_b32          v47, 1, v5
    v_lshlrev_b32      v47, 2, v47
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
    global_load_u16    v20,      v1,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b64    v[21:22], v2,  s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v23,      v44, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v34,      v45, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v35,      v46, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
        .for _k, 0, 8
    v_bfe_u32          v36, v$(21+_k/4), $((_k&3)*8), 8
    v_bfe_u32          v37, v23, _k, 1
    v_lshl_or_b32      v36, v37, 8, v36
    v_lshlrev_b32      v36, 2, v36
    global_load_b32    v$(24+_k), v36, s[50:51] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
        .endr
    ARCH_WAIT_LOAD     0
        .for _k, 0, 8
    iq_sign4_apply     v$(24+_k), v34, $(_k*4), v38, v37, v40, s37, s38, s39
            .if _k == 0
    v_dot4_i32_i8      v41, v24, v10, 0
            .else
    v_dot4_i32_i8      v41, v$(24+_k), v$(10+_k), v41
            .endif
        .endr
    v_bfe_u32          v36, v35, v47, 4
    v_lshl_or_b32      v36, v36, 1, 1
    v_mul_lo_u32       v41, v41, v36
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_f16      v20, v20
    v_mul_f32          v20, v20, v18
    v_fma_f32          v$(6+_r), v41, v20, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 440
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_IQ4_NL is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, lds_bytes=528
    MMI_Q8_1_LDS_LUT_BUILD 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535

    v_mul_lo_u32       v1, v0, 18
    v_add_nc_u32       v2, 2, v1
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x000001fe
    s_mov_b32          s38, 0x05010400
    s_mov_b32          s39, 0x05040100
    s_mov_b32          s48, 0x07060302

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
    global_load_b32    v18,      v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r),             v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .for _w, 0, 4
    MMI_Q8_1_LDS_LUT_DOT v$(24+_r*4+_w), v$(10+_w), v$(14+_w), is_first=$(_w == 0 ? 1 : 0)
        .endr
    v_cvt_f32_f16      v41, v$(20+_r)
    v_cvt_f32_i32      v40, v40
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
    .endr

    MMI_Q8_1_LOOP_ADV 576
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm

.macro Q8_1_KERNEL_NVFP4 is_mmi=0
    MMI_Q8_1_PROLOGUE is_mmi=\is_mmi, lds_bytes=528
    MMI_Q8_1_LDS_LUT_BUILD 0x03020100, 0x0c080604, 0xfdfeff00, 0xf4f8fafc

    v_lshrrev_b32      v1, 1, v0
    v_and_b32          v5, 1, v0
    v_mul_lo_u32       v1, v1, 36
    v_lshlrev_b32      v2, 1, v5
    v_add_nc_u32       v1, v1, v2
    v_lshlrev_b32      v2, 4, v5
    v_lshrrev_b32      v5, 1, v0
    v_mul_lo_u32       v5, v5, 36
    v_add_nc_u32       v2, v5, v2
    v_add_nc_u32       v2, 4, v2
    v_lshlrev_b32      v3, 5, v0
    v_lshlrev_b32      v4, 3, v0

    s_mov_b32          s37, 0x000001fe
    s_mov_b32          s38, 0x05010400
    s_mov_b32          s39, 0x05040100
    s_mov_b32          s48, 0x07060302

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
    global_load_b32    v18,      v4, s[20:21] offset:0  $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)

    .for _r, 0, 4
        .set _sr, (_r == 0 ? 16 : (_r == 1 ? 6 : (_r == 2 ? 44 : 46)))
    global_load_u16    v$(20+_r),             v1, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(24+_r*4):$(27+_r*4)], v2, s[$(_sr):$(_sr+1)] offset:0 $(ARCH_SCOPE_CU)
    .endr

    .for _r, 0, 4
    ARCH_WAIT_LOAD     $(6 - _r*2)
        .for _h, 0, 2
            .set _xb, (10 + _h*4)
    MMI_Q8_1_LDS_LUT_DOT v$(24+_r*4+_h*2),   v$(_xb),   v$(_xb+2), is_first=1
    MMI_Q8_1_LDS_LUT_DOT v$(24+_r*4+_h*2+1), v$(_xb+1), v$(_xb+3), is_first=0
            .if _h == 0
    v_and_b32          v49, 0xff, v$(20+_r)
            .else
    v_lshrrev_b32      v49, 8, v$(20+_r)
            .endif
    v_and_b32          v42, 0x7f, v49
    v_lshlrev_b32      v41, 20, v42
    v_add_nc_u32       v41, 0x3b800000, v41
    v_and_b32          v43, 7, v49
    v_cvt_f32_u32      v43, v43
    v_mul_f32          v43, 0x3a800000, v43
    v_and_b32          v44, 0x78, v49
    v_cmp_eq_u32       vcc_lo, 0, v44
    v_cndmask_b32      v41, v41, v43, vcc_lo
    v_cmp_eq_u32       vcc_lo, 0x7f, v49
    v_mov_b32          v43, 0
    v_cndmask_b32      v41, v41, v43, vcc_lo
    v_cvt_f32_i32      v40, v40
    v_mul_f32          v41, v41, v18
    v_fma_f32          v$(6+_r), v40, v41, v$(6+_r)
        .endr
    .endr

    MMI_Q8_1_LOOP_ADV 576
    MMI_Q8_1_TAIL
    MMI_Q8_1_EPILOGUE is_mmi=\is_mmi
.endm
