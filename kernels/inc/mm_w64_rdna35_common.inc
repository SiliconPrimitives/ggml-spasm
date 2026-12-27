; Shared macros for RDNA 3.5 (gfx1150) Wave64 MUL_MAT kernels

; 1-column ka_mul_mat_q8_1 prologue using SALU 64-bit multiplies (q4_k, q5_k, q6_k, iq4_xs)
.macro MM_W64_Q8_1_PROLOGUE_SALU wgid_rev=0, align_a=0
  .if \wgid_rev
    s_mov_b32          s38, s4
    s_mov_b32          s37, s3
    s_mov_b32          s36, s2
  .else
    s_mov_b32          s36, s2
    s_mov_b32          s37, s3
    s_mov_b32          s38, s4
  .endif
    s_load_b512        s[16:31], s[0:1], 0x0
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done

    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s39, s38, s29
head_a_done:

    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15

  .if \align_a
    s_and_b32          s32, s16, 2
    s_and_b32          s16, s16, -4
  .endif

    s_mul_i32          s8,  s38, s31
    s_add_u32          s8,  s8,  s37

    s_mul_i32          s14, s8,  s24
    s_mul_hi_u32       s15, s8,  s24
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15

    s_lshr_b32         s9,  s24, 2
    s_mul_i32          s14, s8,  s9
    s_mul_hi_u32       s15, s8,  s9
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15

    s_mul_i32          s14, s37, s27
    s_mul_hi_u32       s15, s37, s27
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_mul_i32          s14, s38, s28
    s_mul_hi_u32       s15, s38, s28
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_lshl_b32         s14, s36, 2
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, 0
.endm

; Helper: 64-bit VALU mul + readfirstlane + s_add/s_addc into s[dst_lo:dst_hi]
.macro MM_W64_VADD_MUL64 dst_lo, dst_hi, a_s, b_s
    v_mov_b32          v3, \a_s
    v_mul_lo_u32       v4, v3, \b_s
    v_mul_hi_u32       v5, v3, \b_s
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_u32          \dst_lo, \dst_lo, s14
    s_addc_u32         \dst_hi, \dst_hi, s15
.endm

; 1-column ka_mul_mat_q8_1 prologue using VALU multiplies (iq4_nl, q5_0, q3_k, q2_k)
.macro MM_W64_Q8_1_PROLOGUE_VALU
    s_mov_b32          s36, s2
    s_mov_b32          s37, s3
    s_mov_b32          s38, s4
    s_load_b512        s[16:31], s[0:1], 0x0
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done

    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s38
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s39, v4
head_a_done:

    MM_W64_VADD_MUL64  s16, s17, s36, s25
    MM_W64_VADD_MUL64  s16, s17, s39, s26

    v_mov_b32          v3, s38
    v_mul_lo_u32       v4, v3, s31
    v_readfirstlane_b32 s8, v4
    s_add_u32          s8, s8, s37

    MM_W64_VADD_MUL64  s18, s19, s8, s24
    s_lshr_b32         s9, s24, 2
    v_mul_lo_u32       v4, v3, s9
    v_mul_hi_u32       v5, v3, s9
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15

    MM_W64_VADD_MUL64  s22, s23, s37, s27
    MM_W64_VADD_MUL64  s22, s23, s38, s28
    s_lshl_b32         s14, s36, 2
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, 0
.endm

; 1-column ka_mul_mat (80 bytes, optional bias in s[48:49]) prologue (f16, bf16, f32)
.macro MM_W64_F32_BIAS_PROLOGUE
    s_mov_b32          s36, s2
    s_mov_b32          s37, s3
    s_mov_b32          s38, s4
    s_load_b512        s[16:31], s[0:1], 0x0
    s_load_b64         s[48:49], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done

    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s38
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s39, v4
head_a_done:

    MM_W64_VADD_MUL64  s16, s17, s36, s23
    MM_W64_VADD_MUL64  s16, s17, s39, s24
    MM_W64_VADD_MUL64  s18, s19, s37, s25
    MM_W64_VADD_MUL64  s18, s19, s38, s26
    MM_W64_VADD_MUL64  s20, s21, s37, s27
    MM_W64_VADD_MUL64  s20, s21, s38, s28
    s_lshl_b32         s14, s36, 2
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, 0
.endm

; 64-lane DPP (row_shr) + 4-lane readlane reduction + optional bias + store
.macro MM_W64_REDUCE_DPP_4LANE_BODY acc=v0, c_lo=22, c_hi=23, with_bias=0
    v_add_f32_dpp      \acc, \acc, \acc quad_perm:[1,0,3,2]
    v_add_f32_dpp      \acc, \acc, \acc quad_perm:[2,3,0,1]
    v_add_f32_dpp      \acc, \acc, \acc row_shr:4
    v_add_f32_dpp      \acc, \acc, \acc row_shr:8
    v_readlane_b32     s4, \acc, 15
    v_readlane_b32     s5, \acc, 31
    v_readlane_b32     s6, \acc, 47
    v_readlane_b32     s7, \acc, 63
    s_mov_b64          exec, 1
    v_mov_b32          v1, s4
    v_add_f32          v1, s5, v1
    v_mov_b32          v2, s6
    v_add_f32          v2, s7, v2
    v_add_f32          \acc, v1, v2
  .if \with_bias
    s_or_b32           s14, s48, s49
    s_cmp_eq_u32       s14, 0
    s_cbranch_scc1     store_val
    s_lshl_b32         s14, s36, 2
    s_add_u32          s48, s48, s14
    s_addc_u32         s49, s49, 0
    s_load_b32         s14, s[48:49], 0x0
    s_waitcnt          lgkmcnt(0)
    v_add_f32          \acc, s14, \acc
store_val:
  .endif
    v_mov_b32          v3, 0
    global_store_b32   v3, \acc, s[\c_lo:\c_hi] offset:0
.endm

; 64-lane DPP (mirror) + permlanex16 + readlane 0/32 reduction + store
.macro MM_W64_REDUCE_MIRROR_1COL acc=v0, tmp_v=v2, s_a=s14, s_b=s12
    s_mov_b64          exec, -1
    v_add_f32_dpp      \acc, \acc, \acc quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      \acc, \acc, \acc quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      \acc, \acc, \acc row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      \acc, \acc, \acc row_mirror row_mask:0xf bank_mask:0xf
    v_permlanex16_b32  \tmp_v, \acc, 0, 0
    v_add_f32          \acc, \acc, \tmp_v
    v_readlane_b32     \s_a, \acc, 0
    v_readlane_b32     \s_b, \acc, 32
    s_add_f32          \s_a, \s_a, \s_b
    s_mov_b64          exec, 1
    v_mov_b32          \tmp_v, 0
    v_mov_b32          \acc, \s_a
    global_store_b32   \tmp_v, \acc, s[22:23] offset:0
.endm

; Shared Q8_0 x Q8_1 4-col pointer setup (after row/row_base in s36, col0 in s37, head in s38)
.macro MM_W64_Q8_0_4COL_PTR_SETUP
    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s38
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s39, v4
head_a_done:
    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_and_b32          s32, s16, 2
    s_and_b32          s16, s16, -4

    s_mul_i32          s12, s38, s31
    s_add_u32          s12, s12, s37
    s_mul_i32          s14, s12, s24
    s_mul_hi_u32       s15, s12, s24
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_lshr_b32         s13, s24, 2
    s_mul_i32          s14, s12, s13
    s_mul_hi_u32       s15, s12, s13
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15

    s_add_u32          s40, s18, s24
    s_addc_u32         s41, s19, 0
    s_add_u32          s42, s40, s24
    s_addc_u32         s43, s41, 0
    s_add_u32          s44, s42, s24
    s_addc_u32         s45, s43, 0
    s_add_u32          s46, s20, s13
    s_addc_u32         s47, s21, 0
    s_add_u32          s48, s46, s13
    s_addc_u32         s49, s47, 0
    s_add_u32          s50, s48, s13
    s_addc_u32         s51, s49, 0

    s_mul_i32          s14, s37, s27
    s_mul_hi_u32       s15, s37, s27
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_mul_i32          s14, s38, s28
    s_mul_hi_u32       s15, s38, s28
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_lshl_b32         s14, s36, 2
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, 0
.endm

; Shared Q8_0 x Q8_1 load X for 1..4 columns into v[24:43]
.macro MM_W64_Q8_0_LOAD_X nc
    s_clause           $(2 * \nc - 1)
    global_load_b128   v[24:27], v4, s[18:19] offset:0
    global_load_b32    v28,      v6, s[20:21] offset:0
  .if \nc >= 2
    global_load_b128   v[29:32], v4, s[40:41] offset:0
    global_load_b32    v33,      v6, s[46:47] offset:0
  .endif
  .if \nc >= 3
    global_load_b128   v[34:37], v4, s[42:43] offset:0
    global_load_b32    v38,      v6, s[48:49] offset:0
  .endif
  .if \nc >= 4
    global_load_b128   v[39:42], v4, s[44:45] offset:0
    global_load_b32    v43,      v6, s[50:51] offset:0
  .endif
.endm

; Shared 2x software-pipelined K-loop + epilogue + masked tail
; Caller defines macros: PIPE_LOAD_W_A, PIPE_LOAD_W_B, PIPE_LOAD_X_STEP, PIPE_LOAD_X_TAIL, PIPE_COMPUTE_A, PIPE_COMPUTE_B
.macro MM_W64_2X_PIPE_LOOP wait_n, tail_s, tail_v, save_lo, save_hi
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

    PIPE_LOAD_W_A
    PIPE_LOAD_X_STEP
    s_sub_u32          s33, s33, 1
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     k_epilogue

k_loop:
    PIPE_LOAD_W_B
    s_waitcnt          vmcnt(\wait_n)
    PIPE_COMPUTE_A
    PIPE_LOAD_X_STEP
    s_sub_u32          s33, s33, 1
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     k_epilogue_b

    PIPE_LOAD_W_A
    s_waitcnt          vmcnt(\wait_n)
    PIPE_COMPUTE_B
    PIPE_LOAD_X_STEP
    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

k_epilogue:
    s_waitcnt          vmcnt(0)
    PIPE_COMPUTE_A
    s_branch           do_tail

k_epilogue_b:
    s_waitcnt          vmcnt(0)
    PIPE_COMPUTE_B

do_tail:
    s_cmp_eq_u32       \tail_s, 0
    s_cbranch_scc1     reduce
    v_cmp_gt_u32       vcc, \tail_s, \tail_v
    s_and_saveexec_b64 s[\save_lo:\save_hi], vcc
    s_cbranch_execz    tail_restore

    PIPE_LOAD_W_A
    PIPE_LOAD_X_TAIL
    s_waitcnt          vmcnt(0)
    PIPE_COMPUTE_A

tail_restore:
    s_mov_b64          exec, s[\save_lo:\save_hi]
.endm
