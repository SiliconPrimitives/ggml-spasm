; AUTO-DERIVED MUL_MAT_ID F16 / BF16 x F32 -> F32 Vectorized Software-Pipelined Kernel
; Requires IS_BF16 (0 = F16, 1 = BF16) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.macro MMI_H16_ADD64 ptr_lo, ptr_hi, idx, stride, vt0, vt1, vt2
    v_mov_b32          \vt0, \idx
    v_mul_lo_u32       \vt1, \vt0, \stride
    v_mul_hi_u32       \vt2, \vt0, \stride
    v_readfirstlane_b32 s21, \vt1
    v_readfirstlane_b32 s22, \vt2
    s_add_co_u32       \ptr_lo, \ptr_lo, s21
    s_add_co_ci_u32    \ptr_hi, \ptr_hi, s22
.endm

.macro MMI_H16_DOT4 a0, a1, x0, x1, x2, x3
.if IS_BF16 == 0
    v_lshrrev_b32      v6, 16, \a0
    v_lshrrev_b32      v8, 16, \a1
    v_cvt_f32_f16      v5, \a0
    v_cvt_f32_f16      v6, v6
    v_cvt_f32_f16      v7, \a1
    v_cvt_f32_f16      v8, v8
.else
    v_lshlrev_b32      v5, 16, \a0
    v_and_b32          v6, 0xffff0000, \a0
    v_lshlrev_b32      v7, 16, \a1
    v_and_b32          v8, 0xffff0000, \a1
.endif
    v_fma_f32          v1, v5, \x0, v1
    v_fma_f32          v1, v6, \x1, v1
    v_fma_f32          v1, v7, \x2, v1
    v_fma_f32          v1, v8, \x3, v1
.endm

.arch gfx1201
.wg_dims 3

    s_load_b128        s[4:7], s[0:1], 0x0 scope:SCOPE_CU
    s_load_b128        s[8:11], s[0:1], 0x10 scope:SCOPE_CU
    s_load_b128        s[12:15], s[0:1], 0x20 scope:SCOPE_CU
    s_load_b64         s[16:17], s[0:1], 0x30 scope:SCOPE_CU
    s_load_b32         s27, s[0:1], 0x3c scope:SCOPE_CU
    s_load_b64         s[28:29], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0

    s_and_b32          s18, ttmp7, 0xffff  ; e (expert slot)
    s_lshr_b32         s19, ttmp7, 16      ; t (token)

    MMI_H16_ADD64      s28, s29, s18, s17, v8, v9, v10
    MMI_H16_ADD64      s28, s29, s19, s27, v8, v9, v10
    s_load_b32         s20, s[28:29], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0
    s_cmp_lt_i32       s20, 0
    s_cbranch_scc1     zero_out

    MMI_H16_ADD64      s4, s5, ttmp9, s11, v2, v3, v4
    MMI_H16_ADD64      s4, s5, s20,   s12, v2, v3, v4
    MMI_H16_ADD64      s6, s7, s18,   s13, v2, v3, v4
    MMI_H16_ADD64      s6, s7, s19,   s14, v2, v3, v4
    MMI_H16_ADD64      s8, s9, s18,   s15, v2, v3, v4
    MMI_H16_ADD64      s8, s9, s19,   s16, v2, v3, v4

    v_lshlrev_b32      v16, 3, v0          ; a_lane_off = lane * 8
    v_lshlrev_b32      v17, 4, v0          ; b_lane_off = lane * 16

    v_mov_b32          v1, 0
    s_mov_b32          s23, 0
    s_mov_b32          s24, 0
    s_mov_b32          s25, 1

    global_load_b64    v[28:29], v16, s[4:5] scope:SCOPE_CU
    global_load_b128   v[20:23], v17, s[6:7] scope:SCOPE_CU

    s_cmp_lt_u32       s25, s10
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s23, s23, 256
    s_add_co_u32       s24, s24, 512

pipe_loop:
    v_add_nc_u32       v2, s23, v16
    v_add_nc_u32       v3, s24, v17
    global_load_b64    v[30:31], v2, s[4:5] scope:SCOPE_CU
    global_load_b128   v[24:27], v3, s[6:7] scope:SCOPE_CU

    s_wait_loadcnt     2
    MMI_H16_DOT4       v28, v29, v20, v21, v22, v23

    s_add_co_u32       s25, s25, 1
    s_cmp_lt_u32       s25, s10
    s_cbranch_scc0     tail_buf1

    s_add_co_u32       s23, s23, 256
    s_add_co_u32       s24, s24, 512

    v_add_nc_u32       v2, s23, v16
    v_add_nc_u32       v3, s24, v17
    global_load_b64    v[28:29], v2, s[4:5] scope:SCOPE_CU
    global_load_b128   v[20:23], v3, s[6:7] scope:SCOPE_CU

    s_wait_loadcnt     2
    MMI_H16_DOT4       v30, v31, v24, v25, v26, v27

    s_add_co_u32       s25, s25, 1
    s_cmp_lt_u32       s25, s10
    s_cbranch_scc0     tail_buf0

    s_add_co_u32       s23, s23, 256
    s_add_co_u32       s24, s24, 512
    s_branch           pipe_loop

tail_buf0:
    s_wait_loadcnt     0
    MMI_H16_DOT4       v28, v29, v20, v21, v22, v23
    s_branch           reduce

tail_buf1:
    s_wait_loadcnt     0
    MMI_H16_DOT4       v30, v31, v24, v25, v26, v27

reduce:
    MM_VEC_REDUCE_SWIZZLE v1, v6

store_out:
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_lshl_b32         s21, ttmp9, 2
    v_mov_b32          v7, s21
    global_store_b32   v7, v1, s[8:9] scope:SCOPE_CU
    s_wait_storecnt    0
    s_endpgm

zero_out:
    MMI_H16_ADD64      s8, s9, s18, s15, v8, v9, v10
    MMI_H16_ADD64      s8, s9, s19, s16, v8, v9, v10
    v_mov_b32          v1, 0
    s_branch           store_out
