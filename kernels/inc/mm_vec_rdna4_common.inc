; Shared RDNA4 (gfx1201) MUL_MAT / MUL_MAT_ID vec-kernel helpers.

.macro MM_VEC_ADD64_MUL ptr_lo, ptr_hi, idx, stride, s_lo, s_hi
    v_mov_b32          v3, \idx
    v_mul_lo_u32       v4, v3, \stride
    v_mul_hi_u32       v5, v3, \stride
    v_readfirstlane_b32 \s_lo, v4
    v_readfirstlane_b32 \s_hi, v5
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, \s_lo
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, \s_hi
.endm

; Common prologue for 4-row (row_shift=2) or 8-row (row_shift=3) vec kernels.
; Handles both MUL_MAT (is_id=0) and AUTO-DERIVED MUL_MAT_ID (is_id=1).
.macro MM_VEC_PROLOGUE row_shift, save_s48_49, is_id
    ARCH_WGID_YZ       s11, s12
    s_load_b512        s[16:31], s[0:1], 0x0 $(ARCH_SCOPE_CU)
.if \is_id
    s_load_b64         s[6:7], s[0:1], 0x40 $(ARCH_SCOPE_CU)
.endif
    ARCH_WAIT_KM       0

    s_lshl_b32         s4, $(ARCH_WGID_X), \row_shift
    s_cmp_ge_u32       s4, s30
    s_cbranch_scc1     done
    ARCH_S_SUB_U32       s5, s30, s4
.if \save_s48_49
    s_mov_b32          s48, s4
    s_mov_b32          s49, s5
.endif

.if \is_id
    MM_VEC_ADD64_MUL   s6, s7, s11, s29, s14, s15
    MM_VEC_ADD64_MUL   s6, s7, s12, s31, s14, s15
    s_load_b32         s13, s[6:7], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    s_cmp_lt_i32       s13, 0
    s_cbranch_scc1     zero_out
.else
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s12
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s13, v4
head_a_done:
.endif

    MM_VEC_ADD64_MUL   s16, s17, s4,  s23, s14, s15
    MM_VEC_ADD64_MUL   s16, s17, s13, s24, s14, s15
    MM_VEC_ADD64_MUL   s18, s19, s11, s25, s14, s15
    MM_VEC_ADD64_MUL   s18, s19, s12, s26, s14, s15
    MM_VEC_ADD64_MUL   s20, s21, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s20, s21, s12, s28, s14, s15
.endm

.macro MM_VEC_CLAMP_ROW dst_lo, dst_hi, src_lo, src_hi, thresh
    s_cmp_ge_u32       s5, \thresh
    s_cselect_b32      s14, s23, 0
    ARCH_S_ADD_U32       \dst_lo, \src_lo, s14
    ARCH_S_ADDC_U32    \dst_hi, \src_hi, 0
.endm

.macro MM_VEC_CLAMP_ROW_PTRS n_rows
    MM_VEC_CLAMP_ROW   s6,  s7,  s16, s17, 2
    MM_VEC_CLAMP_ROW   s8,  s9,  s6,  s7,  3
    MM_VEC_CLAMP_ROW   s10, s11, s8,  s9,  4
.if \n_rows == 8
    MM_VEC_CLAMP_ROW   s32, s33, s10, s11, 5
    MM_VEC_CLAMP_ROW   s34, s35, s32, s33, 6
    MM_VEC_CLAMP_ROW   s36, s37, s34, s35, 7
    MM_VEC_CLAMP_ROW   s38, s39, s36, s37, 8
.endif
.endm

.macro MM_VEC_STEP64 lo, hi, imm
    ARCH_S_ADD_U32       \lo, \lo, \imm
    ARCH_S_ADDC_U32    \hi, \hi, 0
.endm

.macro MM_VEC_STEP_ROW_PTRS n_rows, a_step, b_step
    MM_VEC_STEP64      s16, s17, \a_step
    MM_VEC_STEP64      s6,  s7,  \a_step
    MM_VEC_STEP64      s8,  s9,  \a_step
    MM_VEC_STEP64      s10, s11, \a_step
.if \n_rows == 8
    MM_VEC_STEP64      s32, s33, \a_step
    MM_VEC_STEP64      s34, s35, \a_step
    MM_VEC_STEP64      s36, s37, \a_step
    MM_VEC_STEP64      s38, s39, \a_step
.endif
    MM_VEC_STEP64      s18, s19, \b_step
.endm

; Quantize 4 FP32 values into 1 packed int8x4 VGPR (optional clamp via clamp_s != 0).
.macro MM_VEC_QUANT4_PACK v0, v1, v2, v3, inv0, inv1, t0, t1, dst, sp0, sp1, clamp_s=0
    v_dual_mul_f32     \v0, \v0, \inv0 :: v_dual_mul_f32 \v1, \v1, \inv1
    v_dual_mul_f32     \v2, \v2, \inv0 :: v_dual_mul_f32 \v3, \v3, \inv1
.if \clamp_s
    ARCH_V_MED3_F32     \v0, \v0, -s\clamp_s, s\clamp_s
    ARCH_V_MED3_F32     \v1, \v1, -s\clamp_s, s\clamp_s
    ARCH_V_MED3_F32     \v2, \v2, -s\clamp_s, s\clamp_s
    ARCH_V_MED3_F32     \v3, \v3, -s\clamp_s, s\clamp_s
.endif
    v_rndne_f32        \v0, \v0
    v_rndne_f32        \v1, \v1
    v_rndne_f32        \v2, \v2
    v_rndne_f32        \v3, \v3
    v_cvt_i32_f32      \v0, \v0
    v_cvt_i32_f32      \v1, \v1
    v_cvt_i32_f32      \v2, \v2
    v_cvt_i32_f32      \v3, \v3
    v_perm_b32         \t0, \v1, \v0, \sp0
    v_perm_b32         \t1, \v3, \v2, \sp0
    v_perm_b32         \dst, \t1, \t0, \sp1
.endm

; Wave32 butterfly reduction via ds_swizzle_b32 for a single accumulator.
.macro MM_VEC_REDUCE_SWIZZLE acc, tmp
    ds_swizzle_b32     \tmp, \acc offset:0x401f
    ARCH_WAIT_DS       0
    v_add_f32          \acc, \acc, \tmp
    ds_swizzle_b32     \tmp, \acc offset:0x201f
    ARCH_WAIT_DS       0
    v_add_f32          \acc, \acc, \tmp
    ds_swizzle_b32     \tmp, \acc offset:0x101f
    ARCH_WAIT_DS       0
    v_add_f32          \acc, \acc, \tmp
    ds_swizzle_b32     \tmp, \acc offset:0x081f
    ARCH_WAIT_DS       0
    v_add_f32          \acc, \acc, \tmp
    ds_swizzle_b32     \tmp, \acc offset:0x041f
    ARCH_WAIT_DS       0
    v_add_f32          \acc, \acc, \tmp
.endm

; Wave32 pure-VALU DPP16 + permlanex16 reduction for 4 accumulators.
.macro MM_VEC_REDUCE_DPP4 a0, a1, a2, a3, t0, t1, t2, t3, sm0, sm1
    s_mov_b32          \sm0, 0x76543210
    s_mov_b32          \sm1, 0xfedcba98
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a0, \a0, \a0 row_xmask:4
    v_add_f32_dpp      \a1, \a1, \a1 row_xmask:4
    v_add_f32_dpp      \a2, \a2, \a2 row_xmask:4
    v_add_f32_dpp      \a3, \a3, \a3 row_xmask:4
    v_add_f32_dpp      \a0, \a0, \a0 row_xmask:8
    v_add_f32_dpp      \a1, \a1, \a1 row_xmask:8
    v_add_f32_dpp      \a2, \a2, \a2 row_xmask:8
    v_add_f32_dpp      \a3, \a3, \a3 row_xmask:8
    v_permlanex16_b32  \t0, \a0, \sm0, \sm1
    v_permlanex16_b32  \t1, \a1, \sm0, \sm1
    v_permlanex16_b32  \t2, \a2, \sm0, \sm1
    v_permlanex16_b32  \t3, \a3, \sm0, \sm1
    v_dual_add_f32     \a0, \a0, \t0 :: v_dual_add_f32 \a1, \a1, \t1
    v_dual_add_f32     \a2, \a2, \t2 :: v_dual_add_f32 \a3, \a3, \t3
.endm

; Wave32 pure-VALU DPP16 + permlanex16 reduction for 8 accumulators.
.macro MM_VEC_REDUCE_DPP8 a0, a1, a2, a3, a4, a5, a6, a7, t0, t1, t2, t3, t4, t5, t6, t7, sm0, sm1
    s_mov_b32          \sm0, 0x76543210
    s_mov_b32          \sm1, 0xfedcba98
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a4, \a4, \a4 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a5, \a5, \a5 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a6, \a6, \a6 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a7, \a7, \a7 quad_perm:[1,0,3,2]
    v_add_f32_dpp      \a0, \a0, \a0 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a1, \a1, \a1 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a2, \a2, \a2 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a3, \a3, \a3 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a4, \a4, \a4 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a5, \a5, \a5 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a6, \a6, \a6 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a7, \a7, \a7 quad_perm:[2,3,0,1]
    v_add_f32_dpp      \a0, \a0, \a0 row_xmask:4
    v_add_f32_dpp      \a1, \a1, \a1 row_xmask:4
    v_add_f32_dpp      \a2, \a2, \a2 row_xmask:4
    v_add_f32_dpp      \a3, \a3, \a3 row_xmask:4
    v_add_f32_dpp      \a4, \a4, \a4 row_xmask:4
    v_add_f32_dpp      \a5, \a5, \a5 row_xmask:4
    v_add_f32_dpp      \a6, \a6, \a6 row_xmask:4
    v_add_f32_dpp      \a7, \a7, \a7 row_xmask:4
    v_add_f32_dpp      \a0, \a0, \a0 row_xmask:8
    v_add_f32_dpp      \a1, \a1, \a1 row_xmask:8
    v_add_f32_dpp      \a2, \a2, \a2 row_xmask:8
    v_add_f32_dpp      \a3, \a3, \a3 row_xmask:8
    v_add_f32_dpp      \a4, \a4, \a4 row_xmask:8
    v_add_f32_dpp      \a5, \a5, \a5 row_xmask:8
    v_add_f32_dpp      \a6, \a6, \a6 row_xmask:8
    v_add_f32_dpp      \a7, \a7, \a7 row_xmask:8
    v_permlanex16_b32  \t0, \a0, \sm0, \sm1
    v_permlanex16_b32  \t1, \a1, \sm0, \sm1
    v_permlanex16_b32  \t2, \a2, \sm0, \sm1
    v_permlanex16_b32  \t3, \a3, \sm0, \sm1
    v_permlanex16_b32  \t4, \a4, \sm0, \sm1
    v_permlanex16_b32  \t5, \a5, \sm0, \sm1
    v_permlanex16_b32  \t6, \a6, \sm0, \sm1
    v_permlanex16_b32  \t7, \a7, \sm0, \sm1
    v_dual_add_f32     \a0, \a0, \t0 :: v_dual_add_f32 \a1, \a1, \t1
    v_dual_add_f32     \a2, \a2, \t2 :: v_dual_add_f32 \a3, \a3, \t3
    v_dual_add_f32     \a4, \a4, \t4 :: v_dual_add_f32 \a5, \a5, \t5
    v_dual_add_f32     \a6, \a6, \t6 :: v_dual_add_f32 \a7, \a7, \t7
.endm

; Scalar guarded store for 4 or 8 rows (with wait_store=1 -> epilogue_wait + s_wait_storecnt 0; 0 -> done).
.macro MM_VEC_EPILOGUE_SCALAR n_rows, lane_v, exec_s, row0_s, nvalid_s, off_s, off_v, wait_store, is_id, r0, r1, r2, r3, r4=v0, r5=v0, r6=v0, r7=v0
.if \is_id
store_out:
.endif
    v_cmp_eq_u32       vcc_lo, 0, \lane_v
    s_and_saveexec_b32 \exec_s, vcc_lo
    s_cbranch_execz    done
    s_lshl_b32         \off_s, \row0_s, 2
    v_mov_b32          \off_v, \off_s
    global_store_b32   \off_v, \r0, s[20:21] offset:0 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 2
.if \wait_store
    s_cbranch_scc0     epilogue_wait
.else
    s_cbranch_scc0     done
.endif
    global_store_b32   \off_v, \r1, s[20:21] offset:4 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 3
.if \wait_store
    s_cbranch_scc0     epilogue_wait
.else
    s_cbranch_scc0     done
.endif
    global_store_b32   \off_v, \r2, s[20:21] offset:8 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 4
.if \wait_store
    s_cbranch_scc0     epilogue_wait
.else
    s_cbranch_scc0     done
.endif
    global_store_b32   \off_v, \r3, s[20:21] offset:12 $(ARCH_SCOPE_CU)
.if \n_rows == 8
    s_cmp_ge_u32       \nvalid_s, 5
    s_cbranch_scc0     epilogue_wait
    global_store_b32   \off_v, \r4, s[20:21] offset:16 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 6
    s_cbranch_scc0     epilogue_wait
    global_store_b32   \off_v, \r5, s[20:21] offset:20 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 7
    s_cbranch_scc0     epilogue_wait
    global_store_b32   \off_v, \r6, s[20:21] offset:24 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       \nvalid_s, 8
    s_cbranch_scc0     epilogue_wait
    global_store_b32   \off_v, \r7, s[20:21] offset:28 $(ARCH_SCOPE_CU)
.endif
.if \wait_store
epilogue_wait:
    ARCH_WAIT_STORE    0
.endif
done:
    s_endpgm
.endm

; Fast b128 + scalar tail epilogue for 8-row kernels (q4_0_vec8, q8_0_vec4).
.macro MM_VEC_EPILOGUE_B128_8 exec_s, off_v, is_id, grp0, grp1, r0, r1, r2, r3, r4, r5, r6
.if \is_id
store_out:
.endif
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 \exec_s, vcc_lo
    s_cbranch_execz    done
    s_lshl_b32         s14, s4, 2
    v_mov_b32          \off_v, s14
    s_cmp_ge_u32       s5, 8
    s_cbranch_scc0     store_tail
    global_store_b128  \off_v, \grp0, s[20:21] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  \off_v, \grp1, s[20:21] offset:16 $(ARCH_SCOPE_CU)
    ARCH_WAIT_STORE    0
    s_branch           done

store_tail:
    global_store_b32   \off_v, \r0, s[20:21] offset:0  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 2
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r1, s[20:21] offset:4  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 3
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r2, s[20:21] offset:8  $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 4
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r3, s[20:21] offset:12 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 5
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r4, s[20:21] offset:16 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 6
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r5, s[20:21] offset:20 $(ARCH_SCOPE_CU)
    s_cmp_ge_u32       s5, 7
    s_cbranch_scc0     store_wait
    global_store_b32   \off_v, \r6, s[20:21] offset:24 $(ARCH_SCOPE_CU)
store_wait:
    ARCH_WAIT_STORE    0

done:
    s_endpgm
.endm

; MUL_MAT_ID negative expert_id zero_out handler (4 or 8 accumulators).
.macro MM_VEC_ZERO_OUT n_rows, r0, r1, r2, r3, r4=v0, r5=v0, r6=v0, r7=v0
zero_out:
    MM_VEC_ADD64_MUL   s20, s21, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s20, s21, s12, s28, s14, s15
    v_mov_b32          \r0, 0
    v_mov_b32          \r1, 0
    v_mov_b32          \r2, 0
    v_mov_b32          \r3, 0
.if \n_rows == 8
    v_mov_b32          \r4, 0
    v_mov_b32          \r5, 0
    v_mov_b32          \r6, 0
    v_mov_b32          \r7, 0
.endif
    s_branch           store_out
.endm
