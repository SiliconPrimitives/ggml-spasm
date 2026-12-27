; Template for RDNA 4 (gfx1201) 64x64x32 WMMA MUL_MAT Q4_0 & Q4_1 x F32 -> F32
; Caller defines:
;   .set MM4_IS_Q4_1, 0 (Q4_0) | 1 (Q4_1)

.ifndef MM4_IS_Q4_1
    .error "mm_q4_0_1_wmma64_rdna4.inc: caller must define MM4_IS_Q4_1 (0 or 1)"
.endif
.include "mm_rdna4_wmma64_common.inc"

.set Q4_BLK_BYTES, (MM4_IS_Q4_1 ? 20 : 18)
.set Q4_QS_OFF,    (MM4_IS_Q4_1 ? 4  : 2)

    MM4_64_PROLOGUE_HEADONLY has_magic=0
    v_mul_lo_u32       v10, v6, s23        ; a_row_byte_off
    MM4_64_PROLOGUE_B_HEADONLY
    MM4_64_ZERO_ACC

    s_mov_b32          s13, 0
    s_mov_b32          s41, 0x0f0f0f0f
    v_lshlrev_b32      v77, 2, v12         ; nib_sh = h * 4 (0 or 4)
    .if !MM4_IS_Q4_1
    v_mov_b32          v75, 0xc1000000     ; -8.0f
    .endif

k_loop:
    global_load_b128   v[80:83], v11, s[18:19] offset:0  scope:SCOPE_CU
    global_load_b128   v[84:87], v11, s[18:19] offset:16 scope:SCOPE_CU
    global_load_b128   v[88:91], v11, s[18:19] offset:32 scope:SCOPE_CU
    global_load_b128   v[92:95], v11, s[18:19] offset:48 scope:SCOPE_CU
    .if MM4_IS_Q4_1
    global_load_b32    v1,       v10, s[16:17] offset:0  scope:SCOPE_CU
    .else
    global_load_u16    v1,       v10, s[16:17] offset:0  scope:SCOPE_CU
    .endif
    global_load_b128   v[68:71], v10, s[16:17] offset:Q4_QS_OFF scope:SCOPE_CU
    s_wait_loadcnt     0

    MM4_64_PACK_STORE_B

    .if MM4_IS_Q4_1
    v_lshrrev_b32      v76, 16, v1
    v_cvt_f32_f16      v76, v76
    v_cvt_f32_f16      v1, v1
    .else
    v_cvt_f32_f16      v1, v1
    v_mul_f32          v76, v75, v1
    .endif
    .for _w, 0, 4
        .set _d0, ((_w & 1) == 0 ? 6 : 8)
    v_lshrrev_b32      v5, v77, v$(68 + _w)
    v_and_b32          v5, s41, v5
    v_cvt_f32_ubyte0   v2, v5
    v_cvt_f32_ubyte1   v3, v5
    v_fma_f32          v2, v2, v1, v76
    v_fma_f32          v3, v3, v1, v76
    v_cvt_pk_rtz_f16_f32 v$(_d0), v2, v3
    v_cvt_f32_ubyte2   v2, v5
    v_cvt_f32_ubyte3   v3, v5
    v_fma_f32          v2, v2, v1, v76
    v_fma_f32          v3, v3, v1, v76
    v_cvt_pk_rtz_f16_f32 v$(_d0+1), v2, v3
        .if _w == 1
    ds_store_b128      v13, v[6:9] offset:0
        .elseif _w == 3
    ds_store_b128      v13, v[6:9] offset:16
        .endif
    .endr
    s_add_co_u32       s16, s16, Q4_BLK_BYTES
    s_add_co_ci_u32    s17, s17, 0

    MM4_64_WMMA_STEP

    s_add_co_u32       s13, s13, 1
    s_cmp_lt_u32       s13, s22
    s_cbranch_scc1     k_loop

    MM4_64_EPILOGUE_HEADONLY
