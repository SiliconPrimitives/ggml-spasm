; RDNA4 (gfx1201) 4-Row/Wave Vectorized MUL_MAT F16 / BF16 x F32 -> F32 (ANY K % 8 == 0)
; Requires IS_BF16 (0 = F16 + optional bias, 1 = BF16) defined before including.

.include "inc/mm_vec_rdna4_common.inc"

.arch gfx1201
.wg_dims 3

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

    s_lshl_b32         s4, ttmp9, 2        ; row0 = wgid_x * 4
    s_cmp_ge_u32       s4, s30
    s_cbranch_scc1     done
    s_sub_co_u32       s5, s30, s4
    s_mov_b32          s49, s5             ; n_valid = M - row0

    s_and_b32          s11, ttmp7, 0xffff  ; col
    s_lshr_b32         s12, ttmp7, 16      ; head
    s_mov_b32          s13, s12
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v3, s12
    v_mul_hi_u32       v4, v3, s29
    v_readfirstlane_b32 s13, v4
head_a_done:

    MM_VEC_ADD64_MUL   s16, s17, s4,  s23, s14, s15
    MM_VEC_ADD64_MUL   s16, s17, s13, s24, s14, s15

    MM_VEC_CLAMP_ROW   s6,  s7,  s16, s17, 2
    MM_VEC_CLAMP_ROW   s44, s45, s6,  s7,  3
    MM_VEC_CLAMP_ROW   s46, s47, s44, s45, 4

    MM_VEC_ADD64_MUL   s18, s19, s11, s25, s14, s15
    MM_VEC_ADD64_MUL   s18, s19, s12, s26, s14, s15

    MM_VEC_ADD64_MUL   s20, s21, s11, s27, s14, s15
    MM_VEC_ADD64_MUL   s20, s21, s12, s28, s14, s15
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s20, s20, s14
    s_add_co_ci_u32    s21, s21, 0

    v_lshlrev_b32      v1, 4, v0           ; lane * 16 (8 x b16)
    v_lshlrev_b32      v2, 5, v0           ; lane * 32 (8 x f32)

    s_lshr_b32         s32, s22, 3         ; n_chunks = K / 8
    s_lshr_b32         s33, s32, 5         ; n_full = n_chunks / 32
    s_and_b32          s34, s32, 31        ; rem_lanes
    s_mov_b32          s35, 0              ; tail_done

.for r, 6, 10
    v_mov_b32          v$(r), 0
.endfor

    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    global_load_b128   v[10:13], v2, s[18:19] offset:0  th:TH_LOAD_HT scope:SCOPE_CU
    global_load_b128   v[14:17], v2, s[18:19] offset:16 th:TH_LOAD_HT scope:SCOPE_CU
    global_load_b128   v[20:23], v1, s[16:17] offset:0  scope:SCOPE_CU
    global_load_b128   v[24:27], v1, s[6:7]   offset:0  scope:SCOPE_CU
    global_load_b128   v[28:31], v1, s[44:45] offset:0  scope:SCOPE_CU
    global_load_b128   v[32:35], v1, s[46:47] offset:0  scope:SCOPE_CU
.if IS_BF16 == 0
    s_wait_loadcnt     3
.for i, 0, 4
    v_cvt_pk_rtz_f16_f32 v$(10+i), v$(10+i*2), v$(11+i*2)
.endfor
.for r, 0, 4
.if r > 0
    s_wait_loadcnt     $(3-r)
.endif
.for i, 0, 4
    v_dot2_f32_f16     v$(6+r), v$(20+r*4+i), v$(10+i), v$(6+r)
.endfor
.endfor
.else
.for r, 0, 4
    s_wait_loadcnt     $(3-r)
.for i, 0, 4
    v_lshlrev_b32      v36, 16, v$(20+r*4+i)
    v_and_b32          v37, 0xffff0000, v$(20+r*4+i)
    v_fma_f32          v$(6+r), v36, v$(10+i*2), v$(6+r)
    v_fma_f32          v$(6+r), v37, v$(11+i*2), v$(6+r)
.endfor
.endfor
.endif

    MM_VEC_STEP64      s16, s17, 512
    MM_VEC_STEP64      s6,  s7,  512
    MM_VEC_STEP64      s44, s45, 512
    MM_VEC_STEP64      s46, s47, 512
    MM_VEC_STEP64      s18, s19, 1024
    s_sub_co_u32       s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_lg_u32       s35, 0
    s_cbranch_scc1     tail_finished
    s_cmp_eq_u32       s34, 0
    s_cbranch_scc1     tail_finished
    s_mov_b32          s35, 1
    s_mov_b32          s33, 1
    v_cmp_gt_u32       vcc_lo, s34, v0
    s_and_saveexec_b32 s36, vcc_lo
    s_branch           k_loop

tail_finished:
    s_cmp_eq_u32       s35, 0
    s_cbranch_scc1     reduce
    s_mov_b32          exec_lo, s36

reduce:
    s_mov_b32          s40, 0x76543210
    s_mov_b32          s41, 0xfedcba98
.for r, 6, 10
    v_add_f32_dpp      v$(r), v$(r), v$(r) quad_perm:[1,0,3,2]
.endfor
.for r, 6, 10
    v_add_f32_dpp      v$(r), v$(r), v$(r) quad_perm:[2,3,0,1]
.endfor
.for r, 6, 10
    v_add_f32_dpp      v$(r), v$(r), v$(r) row_xmask:4
.endfor
.for r, 6, 10
    v_add_f32_dpp      v$(r), v$(r), v$(r) row_xmask:8
.endfor
.for i, 0, 4
    v_permlanex16_b32  v$(36+i), v$(6+i), s40, s41
.endfor
.for i, 0, 4
    v_add_f32          v$(6+i), v$(6+i), v$(36+i)
.endfor

    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz    done
    v_mov_b32          v36, 0
.if IS_BF16 == 0
    s_load_b64         s[50:51], s[0:1], 0x40 scope:SCOPE_CU
    s_wait_kmcnt       0
    s_or_b32           s52, s50, s51
    s_cmp_eq_u32       s52, 0
    s_cbranch_scc1     store_vals
    s_lshl_b32         s14, s4, 2
    s_add_co_u32       s50, s50, s14
    s_add_co_ci_u32    s51, s51, 0
    v_mov_b32          v38, 0
    v_mov_b32          v39, 0
    v_mov_b32          v40, 0
    global_load_b32    v37, v36, s[50:51] offset:0  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     bias_wait
    global_load_b32    v38, v36, s[50:51] offset:4  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     bias_wait
    global_load_b32    v39, v36, s[50:51] offset:8  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     bias_wait
    global_load_b32    v40, v36, s[50:51] offset:12 scope:SCOPE_CU
bias_wait:
    s_wait_loadcnt     0
.for i, 0, 4
    v_add_f32          v$(6+i), v$(6+i), v$(37+i)
.endfor
store_vals:
.endif
    global_store_b32   v36, v6, s[20:21] offset:0  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 2
    s_cbranch_scc0     store_wait
    global_store_b32   v36, v7, s[20:21] offset:4  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 3
    s_cbranch_scc0     store_wait
    global_store_b32   v36, v8, s[20:21] offset:8  scope:SCOPE_CU
    s_cmp_ge_u32       s49, 4
    s_cbranch_scc0     store_wait
    global_store_b32   v36, v9, s[20:21] offset:12 scope:SCOPE_CU
store_wait:
    s_wait_storecnt    0
done:
    s_endpgm
