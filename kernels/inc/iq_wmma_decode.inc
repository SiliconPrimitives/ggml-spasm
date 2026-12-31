; Shared on-the-fly IQ1_M / IQ2_S / IQ2_XS / IQ2_XXS / IQ3_S / IQ3_XXS decode macros
; for dense MUL_MAT BF16 WMMA kernels (mm_iq_wmma64.spasm & mm_iq_wmma.spasm).
;
; Caller must define IQ_FMT before including:
;   0 = IQ1_M   (56 B/sb,  half_mul=3,  scale=0.125)
;   1 = IQ2_S   (82 B/sb,  half_mul=2,  scale=0.125)
;   2 = IQ2_XS  (74 B/sb,  half_mul=2,  scale=0.125)
;   3 = IQ2_XXS (66 B/sb,  half_mul=14, scale=0.125)
;   4 = IQ3_S   (110 B/sb, half_mul=2,  scale=1.0)
;   5 = IQ3_XXS (98 B/sb,  half_mul=14, scale=0.25)
.once

.ifndef IQ_FMT
    .error "iq_wmma_decode.inc: caller must define IQ_FMT (0..5)"
.endif
.if IQ_FMT < 0 || IQ_FMT > 5
    .error "iq_wmma_decode.inc: unsupported IQ_FMT=$(IQ_FMT) (expected 0..5)"
.endif

.include "inc/iq_sign_macros.inc"

.if IQ_FMT == 0
.set IQ_BLK_BYTES, 56
.set IQ_HALF_MUL,  3
.set IQ_IS_IQ1_M,  1
.set IQ_HAS_SCALE, 1
.set IQ_SCALE_HEX, 0x3e000000
.elseif IQ_FMT == 1
.set IQ_BLK_BYTES, 82
.set IQ_HALF_MUL,  2
.set IQ_IS_IQ1_M,  0
.set IQ_HAS_SCALE, 1
.set IQ_SCALE_HEX, 0x3e000000
.elseif IQ_FMT == 2
.set IQ_BLK_BYTES, 74
.set IQ_HALF_MUL,  2
.set IQ_IS_IQ1_M,  0
.set IQ_HAS_SCALE, 1
.set IQ_SCALE_HEX, 0x3e000000
.elseif IQ_FMT == 3
.set IQ_BLK_BYTES, 66
.set IQ_HALF_MUL,  14
.set IQ_IS_IQ1_M,  0
.set IQ_HAS_SCALE, 1
.set IQ_SCALE_HEX, 0x3e000000
.elseif IQ_FMT == 4
.set IQ_BLK_BYTES, 110
.set IQ_HALF_MUL,  2
.set IQ_IS_IQ1_M,  0
.set IQ_HAS_SCALE, 0
.set IQ_SCALE_HEX, 0x3f800000
.else
.set IQ_BLK_BYTES, 98
.set IQ_HALF_MUL,  14
.set IQ_IS_IQ1_M,  0
.set IQ_HAS_SCALE, 1
.set IQ_SCALE_HEX, 0x3e800000
.endif

.macro IQ_INIT_CONSTS c0_s, c1_s, c2_s, scale_s, a_half_v, ah4_v, ahm_v
.if IQ_IS_IQ1_M
    s_mov_b32          \c0_s, 0xf8f8f8f8
    s_mov_b32          \c1_s, 0x01010101
    s_mov_b32          \c2_s, 0x80808080
.else
    s_mov_b32          \c0_s, 0x00204081
    s_mov_b32          \c1_s, 0x01010101
    s_mov_b32          \c2_s, 0xff
.endif
.if IQ_HAS_SCALE
    s_mov_b32          \scale_s, $(IQ_SCALE_HEX)
.endif
    v_lshlrev_b32      \ah4_v, 2, \a_half_v
.if IQ_HALF_MUL == 2
    v_lshlrev_b32      \ahm_v, 1, \a_half_v
.else
    v_mul_lo_u32       \ahm_v, $(IQ_HALF_MUL), \a_half_v
.endif
.endm

; Issue superblock scale load (IQ1_M loads b64 into v[m0:m1]; others load u16 into d_dst).
.macro IQ_SB_D_ISSUE d_dst, a_off, m0, m1
.if IQ_IS_IQ1_M
    global_load_b64    v[\m0:\m1], \a_off, s[16:17] offset:48 $(ARCH_SCOPE_CU)
.else
    global_load_u16    \d_dst, \a_off, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.endif
.endm

; Wait for superblock scale load and unpack F32 scale into d_dst.
.macro IQ_SB_D_FINISH d_dst, scale_s, m0, m1
    ARCH_WAIT_LOAD     0
.if IQ_IS_IQ1_M
    v_bfe_u32          \d_dst, v\m0, 12, 4
    v_lshrrev_b32      v2, 24, v\m0
    v_and_b32          v2, 0x00f0, v2
    v_or_b32           \d_dst, \d_dst, v2
    v_lshrrev_b32      v2, 4, v\m1
    v_and_b32          v2, 0x0f00, v2
    v_or_b32           \d_dst, \d_dst, v2
    v_lshrrev_b32      v2, 16, v\m1
    v_and_b32          v2, 0xf000, v2
    v_or_b32           \d_dst, \d_dst, v2
    v_cvt_f32_f16      \d_dst, \d_dst
    v_mul_f32          \d_dst, \scale_s, \d_dst
.else
    v_cvt_f32_f16      \d_dst, \d_dst
  .if IQ_HAS_SCALE
    v_mul_f32          \d_dst, \scale_s, \d_dst
  .endif
.endif
.endm

; Issue subblock metadata loads into v[m0..m3] (uses s46..s49, v1..v4).
.macro IQ_META_LOAD ib_s, a_off, a_half, ah4, ahm, m0, m1, m2, m3
.if IQ_FMT == 0
    ; IQ1_M
    s_lshl_b32         s46, \ib_s, 2
    s_lshl_b32         s47, \ib_s, 1
    ARCH_S_ADD_U32     s47, s47, 32
    s_and_b32          s48, \ib_s, 6
    ARCH_S_ADD_U32     s48, s48, 48
    v_add_nc_u32       v1, s46, \a_off
    v_lshlrev_b32      v2, 1, \a_half
    v_add_nc_u32       v1, v1, v2
    v_add_nc_u32       v2, s47, \a_off
    v_add_nc_u32       v2, v2, \a_half
    v_add_nc_u32       v3, s48, \a_off
    global_load_u16    v\m0, v1, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v\m1, v2, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u16    v\m3, v3, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 1
    ; IQ2_S
    s_lshl_b32         s46, \ib_s, 2
    ARCH_S_ADD_U32     s46, s46, 2
    ARCH_S_ADD_U32     s47, \ib_s, 66
    v_add_nc_u32       v1, s46, \a_off
    v_add_nc_u32       v1, v1, \ahm
    v_add_nc_u32       v2, s47, \a_off
    global_load_u16    v\m0, v1, s[16:17] offset:0  $(ARCH_SCOPE_CU)
    global_load_u16    v\m2, v1, s[16:17] offset:32 $(ARCH_SCOPE_CU)
    global_load_u8     v\m1, v2, s[16:17] offset:0  $(ARCH_SCOPE_CU)
    global_load_u8     v\m3, v2, s[16:17] offset:8  $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 2
    ; IQ2_XS
    s_lshl_b32         s46, \ib_s, 3
    ARCH_S_ADD_U32     s46, s46, 2
    ARCH_S_ADD_U32     s47, \ib_s, 66
    v_add_nc_u32       v1, s46, \a_off
    v_add_nc_u32       v1, v1, \ah4
    v_add_nc_u32       v2, s47, \a_off
    global_load_b32    v\m0, v1, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v\m3, v2, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 3
    ; IQ2_XXS
    s_lshl_b32         s46, \ib_s, 3
    ARCH_S_ADD_U32     s46, s46, 2
    ARCH_S_ADD_U32     s47, s46, 4
    v_add_nc_u32       v1, s46, \a_off
    v_lshlrev_b32      v2, 1, \a_half
    v_add_nc_u32       v1, v1, v2
    v_add_nc_u32       v2, s47, \a_off
    global_load_u16    v\m0, v1, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v\m1, v2, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 4
    ; IQ3_S
    s_lshl_b32         s46, \ib_s, 3
    ARCH_S_ADD_U32     s46, s46, 2
    ARCH_S_ADD_U32     s47, \ib_s, 66
    s_lshl_b32         s48, \ib_s, 2
    ARCH_S_ADD_U32     s48, s48, 74
    s_lshr_b32         s49, \ib_s, 1
    ARCH_S_ADD_U32     s49, s49, 106
    v_add_nc_u32       v1, s46, \a_off
    v_add_nc_u32       v1, v1, \ah4
    v_add_nc_u32       v2, s47, \a_off
    v_add_nc_u32       v3, s48, \a_off
    v_add_nc_u32       v3, v3, \ahm
    v_add_nc_u32       v4, s49, \a_off
    global_load_b32    v\m0, v1, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v\m1, v2, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u16    v\m2, v3, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_u8     v\m3, v4, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.else
    ; IQ3_XXS
    s_lshl_b32         s46, \ib_s, 3
    ARCH_S_ADD_U32     s46, s46, 2
    s_lshl_b32         s47, \ib_s, 2
    ARCH_S_ADD_U32     s47, s47, 66
    v_add_nc_u32       v1, s46, \a_off
    v_add_nc_u32       v1, v1, \ah4
    v_add_nc_u32       v2, s47, \a_off
    global_load_b32    v\m0, v1, s[16:17] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v\m1, v2, s[16:17] offset:0 $(ARCH_SCOPE_CU)
.endif
.endm

; Wait for metadata loads and issue LUT loads into v[w0..w3] from s[44:45].
.macro IQ_LUT_LOAD ah4, m0, m1, w0
    ARCH_WAIT_LOAD     0
.if IQ_FMT == 0
    v_bfe_u32          v2, v\m0, 0, 8
    v_bfe_u32          v3, v\m1, 0, 3
    v_lshl_or_b32      v2, v3, 8, v2
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[\w0:$(\w0+1)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    v_bfe_u32          v2, v\m0, 8, 8
    v_bfe_u32          v3, v\m1, 4, 3
    v_lshl_or_b32      v2, v3, 8, v2
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[$(\w0+2):$(\w0+3)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 1
    v_lshrrev_b32      v\m1, \ah4, v\m1
.for _p, 0, 2
    v_bfe_u32          v2, v\m0, $(_p * 8), 8
    v_bfe_u32          v3, v\m1, $(_p * 2), 2
    v_lshl_or_b32      v2, v3, 8, v2
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[$(\w0+_p*2):$(\w0+_p*2+1)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.endr
.elseif IQ_FMT == 2
    v_bfe_u32          v2, v\m0, 0, 9
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[\w0:$(\w0+1)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    v_bfe_u32          v2, v\m0, 16, 9
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[$(\w0+2):$(\w0+3)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 3
    v_bfe_u32          v2, v\m0, 0, 8
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[\w0:$(\w0+1)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
    v_bfe_u32          v2, v\m0, 8, 8
    v_lshlrev_b32      v2, 3, v2
    global_load_b64    v[$(\w0+2):$(\w0+3)], v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.elseif IQ_FMT == 4
    v_lshrrev_b32      v\m1, \ah4, v\m1
.for _j, 0, 4
    v_bfe_u32          v2, v\m0, $(_j * 8), 8
    v_bfe_u32          v3, v\m1, $(_j), 1
    v_lshl_or_b32      v2, v3, 8, v2
    v_lshlrev_b32      v2, 2, v2
    global_load_b32    v$(\w0+_j), v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.endr
.else
.for _j, 0, 4
    v_bfe_u32          v2, v\m0, $(_j * 8), 8
    v_lshlrev_b32      v2, 2, v2
    global_load_b32    v$(\w0+_j), v2, s[44:45] offset:0 $(ARCH_TH_LOAD_HT) $(ARCH_SCOPE_CU)
.endr
.endif
.endm

; Compute dl -> v1, wait for LUT loads (leaving b_in_flight B loads pending), apply signs to v[w0..w3].
.macro IQ_SCALE_AND_SIGN ib_s, ah4, ahm, d_sb, m0, m1, m2, m3, w0, c0_s, c1_s, c2_s, b_in_flight=4
.if IQ_FMT == 0
    s_and_b32          s49, \ib_s, 1
    s_mul_i32          s49, s49, 6
    v_add_nc_u32       v2, s49, \ahm
    v_bfe_u32          v\m3, v\m3, v2, 3
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    ARCH_WAIT_LOAD     \b_in_flight
.for _p, 0, 2
    v_bfe_u32          v2, v\m1, $(_p == 0 ? 3 : 7), 1
    v_cmp_ne_u32       vcc_lo, 0, v2
    .for _r, 0, 2
        v_lshlrev_b32   v$(\w0+_p*2+_r), 3, v$(\w0+_p*2+_r)
        v_and_b32       v$(\w0+_p*2+_r), \c0_s, v$(\w0+_p*2+_r)
        v_xor_b32       v3, \c2_s, v$(\w0+_p*2+_r)
        v_add_nc_u32    v4, \c1_s, v3
        v_subrev_nc_u32 v5, \c1_s, v3
        v_cndmask_b32   v3, v4, v5, vcc_lo
        v_xor_b32       v$(\w0+_p*2+_r), \c2_s, v3
    .endr
.endr
.elseif IQ_FMT == 1
    v_bfe_u32          v\m3, v\m3, \ah4, 4
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    ARCH_WAIT_LOAD     \b_in_flight
.for _j, 0, 4
    iq_sign4_apply     v$(\w0+_j), v\m2, $(_j * 4), v2, v3, v4, \c0_s, \c1_s, \c2_s
.endr
.elseif IQ_FMT == 2
    v_bfe_u32          v\m3, v\m3, \ah4, 4
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    ARCH_WAIT_LOAD     \b_in_flight
    iq_sign7_pair_apply v\w0, v$(\w0+1), v\m0, 9,  v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
    iq_sign7_pair_apply v$(\w0+2), v$(\w0+3), v\m0, 25, v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
.elseif IQ_FMT == 3
    v_lshrrev_b32      v\m3, 28, v\m1
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    v_lshrrev_b32      v\m1, \ahm, v\m1
    ARCH_WAIT_LOAD     \b_in_flight
    iq_sign7_pair_apply v\w0, v$(\w0+1), v\m1, 0, v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
    iq_sign7_pair_apply v$(\w0+2), v$(\w0+3), v\m1, 7, v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
.elseif IQ_FMT == 4
    s_and_b32          s49, \ib_s, 1
    s_lshl_b32         s49, s49, 2
    v_bfe_u32          v\m3, v\m3, s49, 4
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    ARCH_WAIT_LOAD     \b_in_flight
.for _j, 0, 4
    iq_sign4_apply     v$(\w0+_j), v\m2, $(_j * 4), v2, v3, v4, \c0_s, \c1_s, \c2_s
.endr
.else
    v_lshrrev_b32      v\m3, 28, v\m1
    v_lshl_or_b32      v\m3, v\m3, 1, 1
    v_cvt_f32_u32      v\m3, v\m3
    v_mul_f32          v1, \d_sb, v\m3
    v_lshrrev_b32      v\m1, \ahm, v\m1
    ARCH_WAIT_LOAD     \b_in_flight
    iq_sign7_pair_apply v\w0, v$(\w0+1), v\m1, 0, v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
    iq_sign7_pair_apply v$(\w0+2), v$(\w0+3), v\m1, 7, v2, v3, v4, v5, v2, \c0_s, \c1_s, \c2_s
.endif
.endm

; Convert 4x signed i8 in src_reg * v1 (dl) -> 2x packed BF16 in (dst_lo, dst_hi) using perm_s = 0x07060302.
.macro IQ_I8X4_TO_BF16X2 src_reg, dst_lo, dst_hi, perm_s
.for _p, 0, 2
    v_bfe_i32          v4, \src_reg, $(_p * 16), 8
    v_cvt_f32_i32      v4, v4
    v_mul_f32          v4, v4, v1
    v_add_nc_u32       v4, 0x7fff, v4
    v_bfe_i32          v5, \src_reg, $(_p * 16 + 8), 8
    v_cvt_f32_i32      v5, v5
    v_mul_f32          v5, v5, v1
    v_add_nc_u32       v5, 0x7fff, v5
.if _p == 0
    v_perm_b32         \dst_lo, v5, v4, \perm_s
.else
    v_perm_b32         \dst_hi, v5, v4, \perm_s
.endif
.endr
.endm

; Convert 16x signed i8 in v[w0..w0+3] * v1 -> 16x BF16 -> 2x ds_store_b128.
.macro IQ_STORE_A_BF16 w0, perm_s, st0_v, st1_v, off0, off1
    IQ_I8X4_TO_BF16X2  v\w0,       v6, v7, \perm_s
    IQ_I8X4_TO_BF16X2  v$(\w0+1),  v8, v9, \perm_s
    ds_store_b128      \st0_v, v[6:9] offset:$(\off0)
    IQ_I8X4_TO_BF16X2  v$(\w0+2),  v6, v7, \perm_s
    IQ_I8X4_TO_BF16X2  v$(\w0+3),  v8, v9, \perm_s
    ds_store_b128      \st1_v, v[6:9] offset:$(\off1)
.endm
