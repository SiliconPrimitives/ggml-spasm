; Shared RDNA 3.5 / RDNA 4 INT8 WMMA Q8_0_T16 x Q8_1 multi-column helpers (mc / mc32).

.macro Q8_T16_ADD64_MUL ptr_lo, ptr_hi, idx, stride
    s_mul_i32          s4, \idx, \stride
    s_mul_hi_u32       s5, \idx, \stride
    ARCH_S_ADD_U32     \ptr_lo, \ptr_lo, s4
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, s5
.endm

; Advance ptr_a (s[16:17]), ptr_c (s[22:23]), ptr_qs (s[18:19]), ptr_ds (s[20:21]).
.macro Q8_T16_SETUP_PTRS
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s13, s12, s29
head_a_done:
    Q8_T16_ADD64_MUL   s16, s17, s36, s25
    Q8_T16_ADD64_MUL   s16, s17, s13, s26
    Q8_T16_ADD64_MUL   s22, s23, s11, s27
    Q8_T16_ADD64_MUL   s22, s23, s12, s28
    s_lshl_b32         s4,  s36, 2
    ARCH_S_ADD_U32     s22, s22, s4
    ARCH_S_ADDC_U32    s23, s23, 0
    s_mul_i32          s8,  s12, s31
    ARCH_S_ADD_U32     s8,  s8,  s11
    s_lshr_b32         s10, s24, 2
    Q8_T16_ADD64_MUL   s18, s19, s8,  s24
    Q8_T16_ADD64_MUL   s20, s21, s8,  s10
.endm

; Scale 8 i32 WMMA outputs at acc_i (acc_i..acc_i+7) by d_a (d0/d1) and permlane d_b (db_v) into c_base..c_base+7.
.macro Q8_T16_SCALE_FMA acc_i, d0, d1, db_v, c_base, t0, t1
.for i, 0, 8
    v_cvt_f32_i32      v$(\acc_i+i), v$(\acc_i+i)
.endfor
.for i, 0, 4
    v_dual_mul_f32     v$(\acc_i+i*2), \d0, v$(\acc_i+i*2) :: v_dual_mul_f32 v$(\acc_i+i*2+1), \d1, v$(\acc_i+i*2+1)
.endfor
.for i, 0, 4
    v_permlane16_b32   \t0, \db_v, s$(48+i*2), s$(48+i*2)
    v_permlane16_b32   \t1, \db_v, s$(49+i*2), s$(49+i*2)
    v_dual_fmac_f32    v$(\c_base+i*2), \t0, v$(\acc_i+i*2) :: v_dual_fmac_f32 v$(\c_base+i*2+1), \t1, v$(\acc_i+i*2+1)
.endfor
.endm

; Guarded column store for n_pairs (8 or 16) accumulators v0..v(n_pairs-1).
; RDNA 3.5: col = 2*j + half (stride s6 = 2*nb1, s39 = (n_cols+1)>>1).
; RDNA 4:   j=0..7 -> col = 8*half + j; j=8..15 -> col = 16 + 8*half + (j-8) (stride s27 = nb1).
.macro Q8_T16_STORE_COLS n_pairs, dst_off_v, tmp_v, half_v
.if ARCH_IS_RDNA35
.for j, 0, \n_pairs
    v_add_nc_u32       \tmp_v, $(j*2), \half_v
    v_cmp_gt_u32       vcc_lo, s37, \tmp_v
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   \dst_off_v, v$(j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
.if j < \n_pairs - 1
    s_cmp_ge_u32       $(j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s6
    ARCH_S_ADDC_U32    s23, s23, 0
.endif
.endfor
.else
    s_min_u32          s39, s37, 8
.for j, 0, 8
    v_lshl_or_b32      \tmp_v, \half_v, 3, $(j)
    v_cmp_gt_u32       vcc_lo, s37, \tmp_v
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   \dst_off_v, v$(j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
.if j < 7
    s_cmp_ge_u32       $(j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s27
    ARCH_S_ADDC_U32    s23, s23, 0
.endif
.endfor
.if \n_pairs == 16
    s_cmp_le_u32       s37, 16
    s_cbranch_scc1     store_done
    s_lshl_b32         s6, s27, 3
    ARCH_S_ADD_U32     s6, s6, s27
    ARCH_S_ADD_U32     s22, s22, s6
    ARCH_S_ADDC_U32    s23, s23, 0
    ARCH_S_SUB_U32     s39, s37, 16
    s_min_u32          s39, s39, 8
.for j, 0, 8
    v_lshl_or_b32      \tmp_v, \half_v, 3, $(j)
    v_add_nc_u32       \tmp_v, 16, \tmp_v
    v_cmp_gt_u32       vcc_lo, s37, \tmp_v
    s_and_b32          s4, vcc_lo, s38
    s_and_saveexec_b32 s5, s4
    global_store_b32   \dst_off_v, v$(8+j), s[22:23], offset:0
    s_mov_b32          exec_lo, s5
.if j < 7
    s_cmp_ge_u32       $(j+1), s39
    s_cbranch_scc1     store_done
    ARCH_S_ADD_U32     s22, s22, s27
    ARCH_S_ADDC_U32    s23, s23, 0
.endif
.endfor
.endif
.endif
store_done:
    ARCH_WAIT_STORE    0
done:
    s_endpgm
.endm
