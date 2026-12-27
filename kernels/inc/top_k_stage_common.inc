; Shared RDNA 4 (gfx1201) 3D-Batched Fast TOP_K Stage 1 / Stage 2 (2048 elems/WG, k <= 32)
; Caller defines IS_STAGE2 (0 = Stage 1 f32->u32, 1 = Stage 2 (key,idx) pairs)
; Launch: grid = (n_chunks * 256, ne1, ne2), wg = (256, 1, 1)

.arch gfx1201
.wg_dims 3
.lds 64
.include "inc/recurrent_rdna4_common.inc"

.macro TOPK_PAIR_MAX k_in, i_in
    v_cmp_gt_u32       vcc_lo, \k_in, v2
    s_mov_b32          s6, vcc_lo
    v_cmp_eq_u32       vcc_lo, \k_in, v2
    s_mov_b32          s7, vcc_lo
    v_cmp_lt_u32       vcc_lo, \i_in, v3
    s_and_b32          vcc_lo, s7, vcc_lo
    s_or_b32           vcc_lo, s6, vcc_lo
    v_cndmask_b32      v2, v2, \k_in, vcc_lo
    v_cndmask_b32      v3, v3, \i_in, vcc_lo
.endm

    s_load_b512        s[16:31], s[0:1], 0x0 scope:SCOPE_CU
    s_wait_kmcnt       0

    s_and_b32          s4, ttmp7, 0xffff   ; i1
    s_lshr_b32         s5, ttmp7, 16       ; i2

    PTR64_ADD_MUL      s16, s17, s4, s23, v1, v2, v3, s6, s7
    PTR64_ADD_MUL      s16, s17, s5, s24, v1, v2, v3, s6, s7
    PTR64_ADD_MUL      s18, s19, s4, s25, v1, v2, v3, s6, s7
    PTR64_ADD_MUL      s18, s19, s5, s26, v1, v2, v3, s6, s7

.if IS_STAGE2 == 0
    ; If n_chunks (s22) > 1, ptr_dst += chunk_id (ttmp9) * k (s21) * 8
    s_cmp_gt_u32       s22, 1
    s_cbranch_scc0     dst_off_done
    s_lshl_b32         s8, s21, 3
    PTR64_ADD_MUL      s18, s19, ttmp9, s8, v1, v2, v3, s6, s7
dst_off_done:
    s_lshl_b32         s8, ttmp9, 11       ; chunk_base = chunk_id * 2048
.else
    s_mov_b32          s8, 0               ; base = 0
.endif

    v_mov_b32          v14, 0              ; invalid key
    v_mov_b32          v15, 0xffffffff     ; invalid idx
    v_lshrrev_b32      v10, 5, v0          ; wave_id (0..7)
    v_and_b32          v11, 31, v0         ; lane (0..31)
    v_lshlrev_b32      v12, 3, v10         ; wave_id * 8 (LDS store off)
    s_mov_b32          s28, 0x76543210     ; permlanex16 lo
    s_mov_b32          s29, 0xfedcba98     ; permlanex16 hi

.for _c, 0, 8
    v_add_nc_u32       v1, s8, v0
.if _c > 0
    v_add_nc_u32       v1, $(_c * 256), v1
.endif
    v_mov_b32          v$(16 + _c), 0
    v_mov_b32          v$(24 + _c), 0xffffffff
    v_cmp_gt_u32       vcc_lo, s20, v1
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz    ld_skip_$(_c)
.if IS_STAGE2 == 0
    v_lshlrev_b32      v2, 2, v1
    global_load_b32    v3, v2, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_add_f32          v3, 0, v3           ; normalize -0.0f -> +0.0f
    v_ashrrev_i32      v4, 31, v3
    v_or_b32           v4, 0x80000000, v4
    v_xor_b32          v$(16 + _c), v3, v4
    v_mov_b32          v$(24 + _c), v1
.else
    v_lshlrev_b32      v2, 3, v1
    global_load_b64    v[4:5], v2, s[16:17] scope:SCOPE_CU
    s_wait_loadcnt     0
    v_mov_b32          v$(16 + _c), v4
    v_mov_b32          v$(24 + _c), v5
.endif
ld_skip_$(_c):
    s_mov_b32          exec_lo, s9
.endfor

    s_mov_b32          s10, 0              ; t = 0..k-1
topk_loop:
    v_mov_b32          v2, v16
    v_mov_b32          v3, v24
.for _c, 1, 8
    TOPK_PAIR_MAX      v$(16 + _c), v$(24 + _c)
.endfor

    v_mov_b32_dpp      v4, v2 quad_perm:[1,0,3,2]
    v_mov_b32_dpp      v5, v3 quad_perm:[1,0,3,2]
    TOPK_PAIR_MAX      v4, v5
    v_mov_b32_dpp      v4, v2 quad_perm:[2,3,0,1]
    v_mov_b32_dpp      v5, v3 quad_perm:[2,3,0,1]
    TOPK_PAIR_MAX      v4, v5
    v_mov_b32_dpp      v4, v2 row_xmask:4
    v_mov_b32_dpp      v5, v3 row_xmask:4
    TOPK_PAIR_MAX      v4, v5
    v_mov_b32_dpp      v4, v2 row_xmask:8
    v_mov_b32_dpp      v5, v3 row_xmask:8
    TOPK_PAIR_MAX      v4, v5
    v_permlanex16_b32  v4, v2, s28, s29
    v_permlanex16_b32  v5, v3, s28, s29
    TOPK_PAIR_MAX      v4, v5

    v_cmp_eq_u32       vcc_lo, 0, v11      ; lane == 0
    s_and_saveexec_b32 s9, vcc_lo
    ds_store_b64       v12, v[2:3]
    s_mov_b32          exec_lo, s9
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    v_mov_b32          v1, 0
.for _w, 0, 4
    ds_load_b128       v[$(32 + _w * 4):$(35 + _w * 4)], v1 offset:$(_w * 16)
.endfor
    s_wait_dscnt       0
    s_barrier_signal   -1
    s_barrier_wait     -1

    v_mov_b32          v2, v32
    v_mov_b32          v3, v33
.for _w, 1, 8
    TOPK_PAIR_MAX      v$(32 + _w * 2), v$(33 + _w * 2)
.endfor

    v_readfirstlane_b32 s11, v3            ; win_i
    v_cmp_eq_u32       vcc_lo, 0, v0       ; tid == 0
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz    st_skip
.if IS_STAGE2 == 0
    s_cmp_gt_u32       s22, 1
    s_cbranch_scc1     st_partial
    s_lshl_b32         s12, s10, 2
    v_mov_b32          v1, s12
    global_store_b32   v1, v3, s[18:19] scope:SCOPE_CU
    s_branch           st_skip
st_partial:
    s_lshl_b32         s12, s10, 3
    v_mov_b32          v1, s12
    global_store_b64   v1, v[2:3], s[18:19] scope:SCOPE_CU
.else
    v_mov_b32          v1, s10
    v_cmp_eq_u32       vcc_lo, 0xffffffff, v3
    v_cndmask_b32      v3, v3, v1, vcc_lo
    s_lshl_b32         s12, s10, 2
    v_mov_b32          v1, s12
    global_store_b32   v1, v3, s[18:19] scope:SCOPE_CU
.endif
st_skip:
    s_mov_b32          exec_lo, s9
.for _c, 0, 8
    v_cmp_eq_u32       vcc_lo, s11, v$(24 + _c)
    v_cndmask_b32      v$(16 + _c), v$(16 + _c), v14, vcc_lo
    v_cndmask_b32      v$(24 + _c), v$(24 + _c), v15, vcc_lo
.endfor
    s_add_co_u32       s10, s10, 1
    s_cmp_lt_u32       s10, s21
    s_cbranch_scc1     topk_loop
    s_wait_storecnt    0
    s_endpgm
