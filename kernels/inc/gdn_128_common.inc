; Shared RDNA 4 (gfx1201) 4-row/wave GATED_DELTA_NET (S_v = 128) macros
; Used by gated_delta_net_128_f32, gated_delta_net_128_ext_f32, and gated_delta_net_128_prefill_f32

.macro GDN128_LOAD_STATE4 ptr_lo, ptr_hi
.for _r, 0, 4
    global_load_b128   v[$(16 + _r * 4):$(19 + _r * 4)], v1, s[\ptr_lo:\ptr_hi] offset:$(_r * 512) $(ARCH_SCOPE_CU)
.endfor
.endm

.macro GDN128_STORE_STATE4 ptr_lo, ptr_hi
.for _r, 0, 4
    global_store_b128  v1, v[$(16 + _r * 4):$(19 + _r * 4)], s[\ptr_lo:\ptr_hi] offset:$(_r * 512) $(ARCH_SCOPE_CU)
.endfor
.endm

; Scalar GDN decay: all 4 rows (v[16:31]) *= exp(g[0]) via VOPD dual-issue
.macro GDN128_DECAY_SCALAR g_lo, g_hi
    s_load_b32         s13, s[\g_lo:\g_hi], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    v_mov_b32          v2, s13
    v_mul_f32          v2, 0x3fb8aa3b, v2
    v_exp_f32          v2, v2
    v_mov_b32          v3, v2
.for _p, 0, 8
    v_dual_mul_f32     v$(16 + _p * 2), v2, v$(16 + _p * 2) :: v_dual_mul_f32 v$(17 + _p * 2), v3, v$(17 + _p * 2)
.endfor
.endm

; KDA per-element decay: all 4 rows (v[16:31]) *= exp(g[0..127])
.macro GDN128_DECAY_KDA g_lo, g_hi
    global_load_b128   v[40:43], v1, s[\g_lo:\g_hi] $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    ARCH_WAIT_KM       0
.for _i, 0, 4
    v_mul_f32          v$(40 + _i), 0x3fb8aa3b, v$(40 + _i)
.endfor
.for _i, 0, 4
    v_exp_f32          v$(40 + _i), v$(40 + _i)
.endfor
.for _r, 0, 4
    v_dual_mul_f32     v$(16 + _r * 4), v40, v$(16 + _r * 4) :: v_dual_mul_f32 v$(17 + _r * 4), v41, v$(17 + _r * 4)
    v_dual_mul_f32     v$(18 + _r * 4), v42, v$(18 + _r * 4) :: v_dual_mul_f32 v$(19 + _r * 4), v43, v$(19 + _r * 4)
.endfor
.endm

; Bank-conflict-free VOPD dot of 4 state rows v[16:31] with vector v[vb:vb+3] -> v[4:7]
.macro GDN128_DOT4 vb
    v_dual_mul_f32     v4, v16, v$(\vb)     :: v_dual_mul_f32  v5, v21, v$(\vb + 1)
    v_dual_mul_f32     v6, v26, v$(\vb + 2) :: v_dual_mul_f32  v7, v31, v$(\vb + 3)
    v_dual_fmac_f32    v4, v17, v$(\vb + 1) :: v_dual_fmac_f32 v5, v22, v$(\vb + 2)
    v_dual_fmac_f32    v6, v27, v$(\vb + 3) :: v_dual_fmac_f32 v7, v28, v$(\vb)
    v_dual_fmac_f32    v4, v18, v$(\vb + 2) :: v_dual_fmac_f32 v5, v23, v$(\vb + 3)
    v_dual_fmac_f32    v6, v24, v$(\vb)     :: v_dual_fmac_f32 v7, v29, v$(\vb + 1)
    v_dual_fmac_f32    v4, v19, v$(\vb + 3) :: v_dual_fmac_f32 v5, v20, v$(\vb)
    v_dual_fmac_f32    v6, v25, v$(\vb + 1) :: v_dual_fmac_f32 v7, v30, v$(\vb + 2)
.endm

; 16-lane DPP butterfly reduction for 4 rows v4..v7
.macro GDN128_DPP16_SUM4
.for _r, 4, 8
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) quad_perm:[1,0,3,2]
.endfor
.for _r, 4, 8
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) quad_perm:[2,3,0,1]
.endfor
.for _r, 4, 8
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) row_xmask:4
.endfor
.for _r, 4, 8
    v_add_f32_dpp      v$(_r), v$(_r), v$(_r) row_xmask:8
.endfor
.endm

; Full Wave32 butterfly sum reduction for 4 rows v4..v7 (DPP16 + permlanex16)
.macro GDN128_W32_SUM4 perm_lo, perm_hi
    GDN128_DPP16_SUM4
.for _r, 0, 4
    v_permlanex16_b32  v$(8 + _r), v$(4 + _r), \perm_lo, \perm_hi
.endfor
    v_dual_add_f32     v4, v4, v8  :: v_dual_add_f32 v5, v5, v9
    v_dual_add_f32     v6, v6, v10 :: v_dual_add_f32 v7, v7, v11
.endm

; delta_r = (v_r - sum_k_r) * beta (s12); s_row_r += k_vec (v[32:35]) * delta_r
.macro GDN128_RANK1_UPDATE
.for _r, 0, 4
    v_sub_f32          v$(4 + _r), s$(8 + _r), v$(4 + _r)
.endfor
    v_mov_b32          v2, s12
    v_mov_b32          v3, s12
    v_dual_mul_f32     v4, v2, v4 :: v_dual_mul_f32 v5, v3, v5
    v_dual_mul_f32     v6, v2, v6 :: v_dual_mul_f32 v7, v3, v7
    v_dual_fmac_f32    v16, v32, v4 :: v_dual_fmac_f32 v21, v33, v5
    v_dual_fmac_f32    v17, v33, v4 :: v_dual_fmac_f32 v20, v32, v5
    v_dual_fmac_f32    v18, v34, v4 :: v_dual_fmac_f32 v23, v35, v5
    v_dual_fmac_f32    v19, v35, v4 :: v_dual_fmac_f32 v22, v34, v5
    v_dual_fmac_f32    v24, v32, v6 :: v_dual_fmac_f32 v29, v33, v7
    v_dual_fmac_f32    v25, v33, v6 :: v_dual_fmac_f32 v28, v32, v7
    v_dual_fmac_f32    v26, v34, v6 :: v_dual_fmac_f32 v31, v35, v7
    v_dual_fmac_f32    v27, v35, v6 :: v_dual_fmac_f32 v30, v34, v7
.endm

; Scale v4..v7 by scale (s47) and store 4 consecutive floats from lane 0
.macro GDN128_SCALE_STORE_OUT
    v_mov_b32          v2, s47
    v_mov_b32          v3, s47
    v_dual_mul_f32     v4, v2, v4 :: v_dual_mul_f32 v5, v3, v5
    v_dual_mul_f32     v6, v2, v6 :: v_dual_mul_f32 v7, v3, v7
    v_cmp_eq_u32       vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    global_store_b128  v15, v[4:7], s[28:29] $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s14
.endm

; Advance main token pointers (q, k, v, g, beta, attn_out)
.macro GDN128_ADVANCE_TOK_PTRS
    PTR64_ADD_U32      s16, s17, s37
    PTR64_ADD_U32      s18, s19, s39
    PTR64_ADD_U32      s20, s21, s41
    PTR64_ADD_U32      s22, s23, s43
    PTR64_ADD_U32      s24, s25, s45
    PTR64_ADD_U32      s28, s29, s7
.endm
