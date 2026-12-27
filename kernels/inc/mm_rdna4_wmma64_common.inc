; Shared macros for RDNA 4 (gfx1201) 64x64x32 WMMA MUL_MAT kernels (4 waves/WG).
.once

.macro MM4_64_PROLOGUE_PTRS has_magic=0, magic_sub=0
.include "arch/ops.inc"
.wg_dims 3
.lds 10240

    ARCH_WGID_YZ       s5, s6
    s_load_b512        s[16:31], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    .if $(\has_magic)
    s_mov_b32          s50, 0x64646464
    s_mov_b32          s51, 0x04010400
    s_mov_b32          s52, 0x04030402
    s_mov_b32          s53, $(\magic_sub)
    .endif

    s_lshl_b32         s4, $(ARCH_WGID_X), 6
    s_lshl_b32         s5, s5, 6
    s_mov_b32          s7, s6
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v1, s6
    v_mul_hi_u32       v2, v1, s29
    v_readfirstlane_b32 s7, v2
head_a_done:

    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s23
    v_mul_hi_u32       v3, v1, s23
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v1, s7
    v_mul_lo_u32       v2, v1, s24
    v_mul_hi_u32       v3, v1, s24
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s25
    v_mul_hi_u32       v3, v1, s25
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s18, s18, s8
    ARCH_S_ADDC_U32    s19, s19, s9
    v_mov_b32          v1, s6
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s18, s18, s8
    ARCH_S_ADDC_U32    s19, s19, s9
    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9
    v_mov_b32          v1, s6
    v_mul_lo_u32       v2, v1, s28
    v_mul_hi_u32       v3, v1, s28
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9
    s_lshl_b32         s8, s4, 2
    s_lshr_b32         s9, s4, 30
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9

    v_and_b32          v1, 31, v0
    v_and_b32          v2, 15, v1
    v_lshrrev_b32      v3, 4, v1
    v_lshrrev_b32      v4, 5, v0
    v_readfirstlane_b32 s10, v4
    s_and_b32          s11, s10, 1
    s_lshl_b32         s11, s11, 5
    s_lshr_b32         s12, s10, 1
    s_lshl_b32         s12, s12, 5

    v_add_nc_u32       v4, s11, v2
    v_mul_lo_u32       v14, v4, 80
    .if !ARCH_IS_RDNA35
    v_lshlrev_b32      v5, 4, v3
    v_add_nc_u32       v14, v14, v5
    .endif
    v_add_nc_u32       v4, s12, v2
    v_mul_lo_u32       v15, v4, 80
    .if !ARCH_IS_RDNA35
    v_add_nc_u32       v15, v15, v5
    .endif
    v_add_nc_u32       v15, 5120, v15

    v_lshrrev_b32      v4, 1, v0
    v_and_b32          v5, 1, v0
    v_mul_lo_u32       v13, v4, 80
    v_lshlrev_b32      v6, 5, v5
    v_add_nc_u32       v13, v13, v6

    ARCH_S_SUB_U32       s8, s30, 1
    ARCH_S_SUB_U32       s8, s8, s4
    v_cmp_gt_u32       vcc_lo, s8, v4
    v_cndmask_b32      v6, s8, v4
.endm

; Alternative 64x64x32 prologue (used by q4_k / q6_k): advances only head offsets on ptr_a/b/c
; and clamps global row/col indices directly against M / N.
.macro MM4_64_PROLOGUE_HEADONLY magic_sub=0, has_magic=1
.include "arch/ops.inc"
.wg_dims 3
.lds 10240

    ARCH_WGID_YZ       s5, s6
    s_load_b512        s[16:31], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    .if \has_magic
    s_mov_b32          s50, 0x64646464
    s_mov_b32          s51, 0x04010400
    s_mov_b32          s52, 0x04030402
    s_mov_b32          s53, $(\magic_sub)
    .endif

    s_lshl_b32         s4, $(ARCH_WGID_X), 6        ; row0 = wgid_x * 64
    s_lshl_b32         s5, s5, 6           ; col0 = wgid_y * 64
    s_mov_b32          s7, s6              ; head_a
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v1, s6
    v_mul_hi_u32       v2, v1, s29
    v_readfirstlane_b32 s7, v2
head_a_done:

    v_mov_b32          v1, s7
    v_mul_lo_u32       v2, v1, s24
    v_mul_hi_u32       v3, v1, s24
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v1, s6
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s18, s18, s8
    ARCH_S_ADDC_U32    s19, s19, s9
    v_mov_b32          v1, s6
    v_mul_lo_u32       v2, v1, s28
    v_mul_hi_u32       v3, v1, s28
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9

    v_and_b32          v1, 31, v0          ; lane (0..31)
    v_and_b32          v2, 15, v1          ; lane_m (0..15)
    v_lshrrev_b32      v3, 4, v1           ; half_w (0..1)
    v_lshrrev_b32      v4, 5, v0
    v_readfirstlane_b32 s10, v4            ; wid (0..3)
    s_and_b32          s11, s10, 1
    s_lshl_b32         s11, s11, 5         ; w_m = (wid & 1) * 32
    s_lshr_b32         s12, s10, 1
    s_lshl_b32         s12, s12, 5         ; w_n = (wid >> 1) * 32

    v_add_nc_u32       v4, s11, v2
    v_mul_lo_u32       v14, v4, 80
    .if !ARCH_IS_RDNA35
    v_lshlrev_b32      v5, 4, v3
    v_add_nc_u32       v14, v14, v5        ; a_lds_rd
    .endif
    v_add_nc_u32       v4, s12, v2
    v_mul_lo_u32       v15, v4, 80
    .if !ARCH_IS_RDNA35
    v_add_nc_u32       v15, v15, v5
    .endif
    v_add_nc_u32       v15, 5120, v15      ; b_lds_rd

    v_lshrrev_b32      v4, 1, v0
    v_and_b32          v5, 1, v0
    v_mul_lo_u32       v13, v4, 80
    v_lshlrev_b32      v6, 5, v5
    v_add_nc_u32       v13, v13, v6        ; lds_wr_addr

    ARCH_S_SUB_U32       s8, s30, 1
    v_add_nc_u32       v6, s4, v4
    v_mov_b32          v7, s8
    v_cmp_gt_u32       vcc_lo, s30, v6
    v_cndmask_b32      v6, v7, v6, vcc_lo
.endm

.macro MM4_64_PROLOGUE_B_HEADONLY
    ARCH_S_SUB_U32       s9, s31, 1
    v_add_nc_u32       v6, s5, v4
    v_mov_b32          v7, s9
    v_cmp_gt_u32       vcc_lo, s31, v6
    v_cndmask_b32      v6, v7, v6, vcc_lo
    v_mul_lo_u32       v11, v6, s25
    v_lshlrev_b32      v6, 6, v5
    v_add_nc_u32       v11, v11, v6        ; b_gmem_off

    v_mov_b32          v12, v5             ; h (0..1)
    v_mov_b32          v79, v2             ; lane_m
    v_mov_b32          v78, v3             ; half_w
.endm

.macro MM4_64_PROLOGUE_B
    ARCH_S_SUB_U32       s8, s31, 1
    ARCH_S_SUB_U32       s8, s8, s5
    v_cmp_gt_u32       vcc_lo, s8, v4
    v_cndmask_b32      v6, s8, v4
    v_mul_lo_u32       v11, v6, s25
    v_lshlrev_b32      v6, 6, v5
    v_add_nc_u32       v11, v11, v6

    v_mov_b32          v79, v2
    v_mov_b32          v78, v3
.endm

.macro MM4_64_ZERO_ACC
    .for _z, 0, 32
    v_mov_b32          v$(32+_z), 0
    .endr
.endm

.macro MM4_64_PACK_STORE_B src_base=80, lds_off=5120
    v_cvt_pk_rtz_f16_f32 v6, v$(\src_base),     v$(\src_base + 1)
    v_cvt_pk_rtz_f16_f32 v7, v$(\src_base + 2), v$(\src_base + 3)
    v_cvt_pk_rtz_f16_f32 v8, v$(\src_base + 4), v$(\src_base + 5)
    v_cvt_pk_rtz_f16_f32 v9, v$(\src_base + 6), v$(\src_base + 7)
    ds_store_b128      v13, v[6:9] offset:$(\lds_off)
    v_cvt_pk_rtz_f16_f32 v6, v$(\src_base + 8),  v$(\src_base + 9)
    v_cvt_pk_rtz_f16_f32 v7, v$(\src_base + 10), v$(\src_base + 11)
    v_cvt_pk_rtz_f16_f32 v8, v$(\src_base + 12), v$(\src_base + 13)
    v_cvt_pk_rtz_f16_f32 v9, v$(\src_base + 14), v$(\src_base + 15)
    ds_store_b128      v13, v[6:9] offset:$(\lds_off + 16)
.endm

.macro MM4_64_LOAD_STORE_B
    global_load_b128   v[80:83], v11, s[18:19] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[84:87], v11, s[18:19] offset:16 $(ARCH_SCOPE_CU)
    global_load_b128   v[88:91], v11, s[18:19] offset:32 $(ARCH_SCOPE_CU)
    global_load_b128   v[92:95], v11, s[18:19] offset:48 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    MM4_64_PACK_STORE_B src_base=80, lds_off=5120
.endm

.macro MM4_64_WMMA_BODY lds_off=0, is_bf16=0
    .for _kh, 0, 2
        .set _ko, ($(\lds_off) + _kh * 32)
    .if ARCH_IS_RDNA35
    ds_load_b128       v[16:19],   v14 offset:$(_ko)
    ds_load_b128       v[20:23],   v14 offset:$(_ko+16)
    ds_load_b128       v[116:119], v14 offset:$(1280+_ko)
    ds_load_b128       v[120:123], v14 offset:$(1280+_ko+16)
    ds_load_b128       v[24:27],   v15 offset:$(_ko)
    ds_load_b128       v[28:31],   v15 offset:$(_ko+16)
    ds_load_b128       v[124:127], v15 offset:$(1280+_ko)
    ds_load_b128       v[128:131], v15 offset:$(1280+_ko+16)
    ARCH_WAIT_DS       0
        .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:23],   v[124:131], v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[116:123], v[24:31],   v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[116:123], v[124:131], v[56:63]
        .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:23],   v[124:131], v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[116:123], v[24:31],   v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[116:123], v[124:131], v[56:63]
        .endif
    .else
    ds_load_b128       v[16:19], v14 offset:$(_ko)
    ds_load_b128       v[20:23], v14 offset:$(1280+_ko)
    ds_load_b128       v[24:27], v15 offset:$(_ko)
    ds_load_b128       v[28:31], v15 offset:$(1280+_ko)
    ARCH_WAIT_DS       0
        .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:19], v[28:31], v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[20:23], v[24:27], v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[20:23], v[28:31], v[56:63]
        .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:19], v[24:27], v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:19], v[28:31], v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[20:23], v[24:27], v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[20:23], v[28:31], v[56:63]
        .endif
    .endif
    .endr
.endm

.macro MM4_64_WMMA_STEP
    ARCH_WAIT_DS       0
    ARCH_BARRIER
    MM4_64_WMMA_BODY lds_off=0
    ARCH_BARRIER
    ARCH_S_ADD_U32       s18, s18, 128
    ARCH_S_ADDC_U32    s19, s19, 0
.endm

.macro MM4_64_EPILOGUE
    ARCH_WMMA_ACC_SHUFFLE 32, 4
    v_lshlrev_b32      v2, 3, v78
    v_add_nc_u32       v3, s11, v2
    v_add_nc_u32       v4, s12, v79
    v_add_nc_u32       v5, s4, v3
    v_add_nc_u32       v6, s5, v4
    v_lshlrev_b32      v8, 2, v3
    ARCH_S_ADD_U32       s8, s4, s11
    ARCH_S_ADD_U32       s8, s8, 32
    s_cmp_ge_u32       s30, s8
    s_cbranch_scc0     epilogue_edge
    ARCH_S_ADD_U32       s8, s5, s12
    ARCH_S_ADD_U32       s8, s8, 32
    s_cmp_ge_u32       s31, s8
    s_cbranch_scc0     epilogue_edge
    v_mul_lo_u32       v7, v4, s27
    v_add_nc_u32       v7, v7, v8
    global_store_b128  v7, v[32:35], s[20:21] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[36:39], s[20:21] offset:16 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[48:51], s[20:21] offset:64 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[52:55], s[20:21] offset:80 $(ARCH_SCOPE_CU)
    v_add_nc_u32       v4, 16, v4
    v_mul_lo_u32       v7, v4, s27
    v_add_nc_u32       v7, v7, v8
    global_store_b128  v7, v[40:43], s[20:21] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[44:47], s[20:21] offset:16 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[56:59], s[20:21] offset:64 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[60:63], s[20:21] offset:80 $(ARCH_SCOPE_CU)
    ARCH_WAIT_STORE    0
    s_endpgm

epilogue_edge:
    .for _c, 0, 2
        .if _c == 1
    s_mov_b32          exec_lo, s10
    v_add_nc_u32       v4, 16, v4
    v_add_nc_u32       v6, 16, v6
        .endif
    v_cmp_gt_u32       vcc_lo, s31, v6
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz    edge_c$(_c)_done
    v_mul_lo_u32       v7, v4, s27
    v_add_nc_u32       v7, v7, v8
        .for _i, 0, 8
            .if _i == 0
    v_cmp_gt_u32       vcc_lo, s30, v5
            .else
    v_add_nc_u32       v9, $(_i), v5
    v_cmp_gt_u32       vcc_lo, s30, v9
            .endif
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(32+_c*8+_i), s[20:21] offset:$(_i*4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
        .endr
        .for _i, 0, 8
    v_add_nc_u32       v9, $(16+_i), v5
    v_cmp_gt_u32       vcc_lo, s30, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(48+_c*8+_i), s[20:21] offset:$(64+_i*4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
        .endr
edge_c$(_c)_done:
    .endr
    s_mov_b32          exec_lo, s10
    ARCH_WAIT_STORE    0
    s_endpgm
.endm

; Predicated 2x2 WMMA tile store epilogue (used by q4_k / q6_k 64x64x32 kernels).
.macro MM4_64_EPILOGUE_HEADONLY
    ARCH_WMMA_ACC_SHUFFLE 32, 4
    v_lshlrev_b32      v3, 3, v78
    ARCH_S_ADD_U32       s8, s4, s11
    v_add_nc_u32       v3, s8, v3
    ARCH_S_ADD_U32       s9, s5, s12
    v_add_nc_u32       v4, s9, v79
    v_lshlrev_b32      v5, 2, v3

    .for _c, 0, 2
        .if _c == 1
    v_add_nc_u32       v4, 16, v4
        .endif
    v_cmp_gt_u32       vcc_lo, s31, v4
    s_and_saveexec_b32 s10, vcc_lo
    v_mul_lo_u32       v1, v4, s27
    v_add_nc_u32       v1, v1, v5
        .for _h, 0, 2
            .for _i, 0, 8
                .if _i == 0
                    .if _h == 0
    v_mov_b32          v6, v3
                    .else
    v_add_nc_u32       v6, 16, v3
                    .endif
                .else
    v_add_nc_u32       v6, 1, v6
                .endif
    v_cmp_gt_u32       vcc_lo, s30, v6
    s_and_saveexec_b32 s11, vcc_lo
    global_store_b32   v1, v$(32 + _h*16 + _c*8 + _i), s[20:21] offset:$(_h*64 + _i*4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s11
            .endr
        .endr
    s_mov_b32          exec_lo, s10
    .endr

    ARCH_WAIT_STORE    0
    s_endpgm
.endm
