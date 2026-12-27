; Shared macros for tiled FP16 WMMA GGML_OP_LIGHTNING_INDEXER (RDNA 3.5 & RDNA 4)
; Requires caller to `.set IS_RDNA4, 0` (gfx1150) or `1` (gfx1201).

.macro LIW_SADD dst, a, b
    .if IS_RDNA4
        s_add_co_u32   \dst, \a, \b
    .else
        s_add_u32      \dst, \a, \b
    .endif
.endm

.macro LIW_SADDC dst, a, b
    .if IS_RDNA4
        s_add_co_ci_u32 \dst, \a, \b
    .else
        s_addc_u32     \dst, \a, \b
    .endif
.endm

.macro LIW_WAIT_VM
    .if IS_RDNA4
        s_wait_loadcnt 0
    .else
        s_waitcnt      vmcnt(0)
    .endif
.endm

.macro LIW_WAIT_DS
    .if IS_RDNA4
        s_wait_dscnt   0
    .else
        s_waitcnt      lgkmcnt(0)
    .endif
.endm

.macro LIW_BARRIER
    LIW_WAIT_DS
    .if IS_RDNA4
        s_barrier_signal -1
        s_barrier_wait   -1
    .else
        s_barrier
    .endif
.endm

.macro LIW_GLOAD_B128 dst, addr, off=0
    .if IS_RDNA4
        global_load_b128 \dst, \addr, off offset:\off scope:SCOPE_CU
    .else
        global_load_b128 \dst, \addr, off offset:\off
    .endif
.endm

.macro LIW_GLOAD_B64 dst, addr
    .if IS_RDNA4
        global_load_b64 \dst, \addr, off scope:SCOPE_CU
    .else
        global_load_b64 \dst, \addr, off
    .endif
.endm

.macro LIW_GLOAD_B32 dst, addr
    .if IS_RDNA4
        global_load_b32 \dst, \addr, off scope:SCOPE_CU
    .else
        global_load_b32 \dst, \addr, off
    .endif
.endm

.macro LIW_GLOAD_U16 dst, addr, off=0
    .if IS_RDNA4
        global_load_u16 \dst, \addr, off offset:\off scope:SCOPE_CU
    .else
        global_load_u16 \dst, \addr, off offset:\off
    .endif
.endm

.macro LIW_GSTORE_B128 addr, src, off=0
    .if IS_RDNA4
        global_store_b128 \addr, \src, off offset:\off scope:SCOPE_CU
    .else
        global_store_b128 \addr, \src, off offset:\off
    .endif
.endm

.macro LIW_GSTORE_B32 addr, src, off=0
    .if IS_RDNA4
        global_store_b32 \addr, \src, off offset:\off scope:SCOPE_CU
    .else
        global_store_b32 \addr, \src, off offset:\off
    .endif
.endm

.macro LIW_ADD_STREAM_OFF p_lo, p_hi, stride_s
    v_mul_lo_u32       v61, v60, \stride_s
    v_mul_hi_u32       v62, v60, \stride_s
    v_readfirstlane_b32 s38, v61
    v_readfirstlane_b32 s39, v62
    LIW_SADD           \p_lo, \p_lo, s38
    LIW_SADDC          \p_hi, \p_hi, s39
.endm

.macro LIW_STREAM_OFFSETS
    s_cmp_eq_u32       s36, 0
    s_cbranch_scc1     stream_off_done
    v_mov_b32          v60, s36
    LIW_ADD_STREAM_OFF s4,  s5,  s20
    LIW_ADD_STREAM_OFF s6,  s7,  s22
    LIW_ADD_STREAM_OFF s8,  s9,  s24
    LIW_ADD_STREAM_OFF s12, s13, s28
    s_cmp_lg_u32       s17, 0
    s_cbranch_scc1     stream_off_done
    LIW_ADD_STREAM_OFF s10, s11, s26
stream_off_done:
.endm

.macro LIW_MASK_LOAD_AND_CHECK
    v_add_nc_u32       v68, s35, v2             ; t_row = t_wave + lane_m
    v_cmp_gt_u32       s37, s30, v68            ; t_valid: t_row < n_tokens

    ; Step 1: Load mask m[kv_base + {0,16} + half*8 + 0..7, t_row] into v[4:11]
    .for _v, 4, 12
        v_mov_b32      v$(_v), s69
    .endfor
    v_mul_lo_u32       v12, v68, s25
    v_mul_hi_u32       v13, v68, s25
    v_lshlrev_b32      v60, 4, v3               ; half * 16 bytes
    s_lshl_b32         s38, s33, 1              ; kv_base * 2 bytes
    v_add_nc_u32       v60, s38, v60
    v_add_co_u32       v12, vcc_lo, v12, v60
    v_add_co_ci_u32    v13, vcc_lo, 0, v13, vcc_lo
    v_add_co_u32       v12, vcc_lo, s10, v12
    v_add_co_ci_u32    v13, vcc_lo, s11, v13, vcc_lo

    LIW_SADD           s38, s33, 32
    s_cmp_le_u32       s38, s29
    s_cbranch_scc0     mask_load_tail
    s_and_b32          s38, s25, 3
    s_cmp_eq_u32       s38, 0
    s_cbranch_scc0     mask_load_tail

    s_and_saveexec_b32 s39, s37
    s_cbranch_execz    mask_fast_skip
    LIW_GLOAD_B128     v[4:7],  v[12:13], 0
    LIW_GLOAD_B128     v[8:11], v[12:13], 32
    LIW_WAIT_VM
mask_fast_skip:
    s_mov_b32          exec_lo, s39
    s_branch           mask_check_active

mask_load_tail:
    v_lshlrev_b32      v60, 3, v3
    v_add_nc_u32       v60, s33, v60            ; ik0 = kv_base + half * 8
    s_and_saveexec_b32 s39, s37
    s_cbranch_execz    mask_tail_done
    .if IS_RDNA4
        s_mov_b32      s40, 0
    .endif
    .for _p, 0, 8
        .set _ik, $(_p * 2 + (_p / 4) * 8)
        v_mov_b32      v61, 0xfc00
        v_mov_b32      v62, 0xfc00
        .if IS_RDNA4 && _p == 0
            v_cmp_gt_u32 s41, s29, v60
        .else
            v_add_nc_u32 v63, $(_ik), v60
            v_cmp_gt_u32 s41, s29, v63
        .endif
        s_and_saveexec_b32 s42, s41
        LIW_GLOAD_U16  v61, v[12:13], $(_ik * 2)
        s_mov_b32      exec_lo, s42
        v_add_nc_u32   v63, $(_ik + 1), v60
        v_cmp_gt_u32   s41, s29, v63
        s_and_saveexec_b32 s42, s41
        LIW_GLOAD_U16  v62, v[12:13], $((_ik + 1) * 2)
        s_mov_b32      exec_lo, s42
        LIW_WAIT_VM
        v_perm_b32     v$(4 + _p), v62, v61, s67
    .endfor
mask_tail_done:
    s_mov_b32          exec_lo, s39

mask_check_active:
    v_mov_b32          v60, 0
    v_cmp_eq_u32       s38, 0, v0
    s_and_saveexec_b32 s39, s38
    s_cbranch_execz    skip_flag_clr
    ds_store_b32       v60, v60 offset:8704
skip_flag_clr:
    s_mov_b32          exec_lo, s39
    LIW_BARRIER
    v_cmp_ne_u32       s40, s69, v4
    .for _v, 5, 12
        v_cmp_ne_u32   s41, s69, v$(_v)
        s_or_b32       s40, s40, s41
    .endfor
    s_and_b32          s40, s40, s37
    s_cmp_eq_u32       s40, 0
    s_cbranch_scc1     wave_all_neg_inf
    v_cmp_eq_u32       s38, 0, v1
    s_and_saveexec_b32 s39, s38
    s_cbranch_execz    wave_flag_done
    v_mov_b32          v61, 1
    ds_store_b32       v60, v61 offset:8704
wave_flag_done:
    s_mov_b32          exec_lo, s39
wave_all_neg_inf:
    LIW_BARRIER
    ds_load_b32        v61, v60 offset:8704
    LIW_WAIT_DS
    v_readfirstlane_b32 s41, v61
    s_cmp_lg_u32       s41, 0
    s_cbranch_scc1     tile_is_active

    s_mov_b32          s42, 0xff800000
    .for _v, 16, 32
        v_mov_b32      v$(_v), s42
    .endfor
    s_branch           store_dst
.endm

.macro LIW_K_ROW_ADDR col_v
    v_mul_lo_u32       v12, v64, s21
    v_mul_hi_u32       v13, v64, s21
    v_add_co_u32       v12, vcc_lo, v12, \col_v
    v_add_co_ci_u32    v13, vcc_lo, 0, v13, vcc_lo
    v_add_co_u32       v12, vcc_lo, s6, v12
    v_add_co_ci_u32    v13, vcc_lo, s7, v13, vcc_lo
.endm

.macro LIW_K_LOAD_COOP
tile_is_active:
    ; Step 2: Cooperative load of K (32 rows x 128 F16/F32/Q8_0/Q4_0) into LDS [0..8703], stride 272B
    v_and_b32          v60, 15, v0
    v_lshrrev_b32      v61, 4, v0
    v_lshlrev_b32      v62, 4, v60
    s_mov_b32          s38, 272
    v_mul_lo_u32       v63, v61, s38
    v_add_nc_u32       v63, v63, v62

    s_cmp_eq_u32       s16, 0
    s_cbranch_scc1     load_k_f32
    s_cmp_eq_u32       s16, 3
    s_cbranch_scc1     load_k_q8_0
    s_cmp_eq_u32       s16, 4
    s_cbranch_scc1     load_k_q4_0

    ; F16 K (4 passes x 8 rows)
    .for _p, 0, 4
        .if _p == 0
            v_add_nc_u32 v64, s33, v61
        .else
            v_add_nc_u32 v64, 8, v64
        .endif
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_cmp_gt_u32   s40, s29, v64
        s_and_saveexec_b32 s39, s40
        s_cbranch_execz k_p$(_p)_skip
        LIW_K_ROW_ADDR v62
        LIW_GLOAD_B128 v[40:43], v[12:13], 0
        LIW_WAIT_VM
k_p$(_p)_skip:
        s_mov_b32      exec_lo, s39
        ds_store_b128  v63, v[40:43] offset:$(_p * 2176)
    .endfor
    s_branch           k_load_done

load_k_f32:
    v_lshlrev_b32      v65, 5, v60
    .for _p, 0, 4
        .if _p == 0
            v_add_nc_u32 v64, s33, v61
        .else
            v_add_nc_u32 v64, 8, v64
        .endif
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_cmp_gt_u32   s40, s29, v64
        s_and_saveexec_b32 s39, s40
        s_cbranch_execz kf32_p$(_p)_skip
        LIW_K_ROW_ADDR v65
        LIW_GLOAD_B128 v[44:47], v[12:13], 0
        LIW_GLOAD_B128 v[48:51], v[12:13], 16
        LIW_WAIT_VM
        .for _j, 0, 4
            v_cvt_pk_rtz_f16_f32 v$(40 + _j), v$(44 + _j * 2), v$(45 + _j * 2)
        .endfor
kf32_p$(_p)_skip:
        s_mov_b32      exec_lo, s39
        ds_store_b128  v63, v[40:43] offset:$(_p * 2176)
    .endfor
    s_branch           k_load_done

load_k_q8_0:
    v_lshrrev_b32      v65, 2, v60
    v_mul_lo_u32       v65, v65, 34
    v_and_b32          v66, 3, v60
    v_lshlrev_b32      v66, 3, v66
    v_add_nc_u32       v66, 2, v66
    s_mov_b32          s43, 0x64646464
    s_mov_b32          s44, 0x04010400
    s_mov_b32          s45, 0x04030402
    s_mov_b32          s46, 0xe480e480
    s_mov_b32          s47, 0x80808080

    .for _p, 0, 4
        .if _p == 0
            v_add_nc_u32 v64, s33, v61
        .else
            v_add_nc_u32 v64, 8, v64
        .endif
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_cmp_gt_u32   s40, s29, v64
        s_and_saveexec_b32 s39, s40
        s_cbranch_execz kq8_p$(_p)_skip
        LIW_K_ROW_ADDR v65
        v_add_co_u32   v48, vcc_lo, v12, v66
        v_add_co_ci_u32 v49, vcc_lo, 0, v13, vcc_lo
        LIW_GLOAD_U16  v50, v[12:13], 0
        LIW_GLOAD_B64  v[44:45], v[48:49]
        LIW_WAIT_VM
        v_pack_b32_f16 v50, v50, v50
        v_xor_b32      v44, s47, v44
        v_xor_b32      v45, s47, v45
        v_perm_b32     v40, s43, v44, s44
        v_perm_b32     v41, s43, v44, s45
        v_perm_b32     v42, s43, v45, s44
        v_perm_b32     v43, s43, v45, s45
        .for _j, 0, 4
            v_pk_add_f16 v$(40 + _j), v$(40 + _j), s46
        .endfor
        .for _j, 0, 4
            v_pk_mul_f16 v$(40 + _j), v$(40 + _j), v50
        .endfor
kq8_p$(_p)_skip:
        s_mov_b32      exec_lo, s39
        ds_store_b128  v63, v[40:43] offset:$(_p * 2176)
    .endfor
    s_branch           k_load_done

load_k_q4_0:
    v_lshrrev_b32      v65, 2, v60
    v_mul_lo_u32       v65, v65, 18
    v_and_b32          v66, 1, v60
    v_lshlrev_b32      v66, 3, v66
    v_add_nc_u32       v66, 2, v66
    v_and_b32          v67, 2, v60
    v_lshlrev_b32      v67, 1, v67
    s_mov_b32          s43, 0x64646464
    s_mov_b32          s44, 0x04010400
    s_mov_b32          s45, 0x04030402
    s_mov_b32          s46, 0xe408e408
    s_mov_b32          s47, 0x0f0f0f0f

    .for _p, 0, 4
        .if _p == 0
            v_add_nc_u32 v64, s33, v61
        .else
            v_add_nc_u32 v64, 8, v64
        .endif
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_cmp_gt_u32   s40, s29, v64
        s_and_saveexec_b32 s39, s40
        s_cbranch_execz kq4_p$(_p)_skip
        LIW_K_ROW_ADDR v65
        v_add_co_u32   v48, vcc_lo, v12, v66
        v_add_co_ci_u32 v49, vcc_lo, 0, v13, vcc_lo
        LIW_GLOAD_U16  v50, v[12:13], 0
        LIW_GLOAD_B64  v[44:45], v[48:49]
        LIW_WAIT_VM
        v_lshrrev_b32  v44, v67, v44
        v_lshrrev_b32  v45, v67, v45
        v_and_b32      v44, s47, v44
        v_and_b32      v45, s47, v45
        v_pack_b32_f16 v50, v50, v50
        v_perm_b32     v40, s43, v44, s44
        v_perm_b32     v41, s43, v44, s45
        v_perm_b32     v42, s43, v45, s44
        v_perm_b32     v43, s43, v45, s45
        .for _j, 0, 4
            v_pk_add_f16 v$(40 + _j), v$(40 + _j), s46
        .endfor
        .for _j, 0, 4
            v_pk_mul_f16 v$(40 + _j), v$(40 + _j), v50
        .endfor
kq4_p$(_p)_skip:
        s_mov_b32      exec_lo, s39
        ds_store_b128  v63, v[40:43] offset:$(_p * 2176)
    .endfor

k_load_done:
    LIW_BARRIER
.endm

.macro LIW_ADD_MASK_AND_STORE
    ; Step 5: Add F16 mask v[4:11] to acc0/acc1
    .for _i, 0, 8
        v_cvt_f32_f16  v60, v$(4 + _i)
        v_lshrrev_b32  v61, 16, v$(4 + _i)
        v_cvt_f32_f16  v61, v61
        v_add_f32      v$(16 + _i * 2), v$(16 + _i * 2), v60
        v_add_f32      v$(17 + _i * 2), v$(17 + _i * 2), v61
    .endfor

store_dst:
    v_mul_lo_u32       v12, v68, s27
    v_mul_hi_u32       v13, v68, s27
    v_lshlrev_b32      v60, 5, v3               ; half * 32 bytes
    s_lshl_b32         s38, s33, 2              ; kv_base * 4 bytes
    v_add_nc_u32       v60, s38, v60
    v_add_co_u32       v12, vcc_lo, v12, v60
    v_add_co_ci_u32    v13, vcc_lo, 0, v13, vcc_lo
    v_add_co_u32       v12, vcc_lo, s12, v12
    v_add_co_ci_u32    v13, vcc_lo, s13, v13, vcc_lo

    s_and_saveexec_b32 s39, s37
    s_cbranch_execz    done
    LIW_SADD           s38, s33, 32
    s_cmp_le_u32       s38, s29
    s_cbranch_scc0     store_tail
    LIW_GSTORE_B128    v[12:13], v[16:19], 0
    LIW_GSTORE_B128    v[12:13], v[20:23], 16
    LIW_GSTORE_B128    v[12:13], v[24:27], 64
    LIW_GSTORE_B128    v[12:13], v[28:31], 80
    s_branch           done

store_tail:
    v_lshlrev_b32      v60, 3, v3
    v_add_nc_u32       v60, s33, v60
    .for _i, 0, 16
        .set _ik, $(_i + (_i / 8) * 8)
        .if IS_RDNA4 && _i == 0
            v_cmp_gt_u32 s41, s29, v60
        .else
            v_add_nc_u32 v61, $(_ik), v60
            v_cmp_gt_u32 s41, s29, v61
        .endif
        s_and_saveexec_b32 s42, s41
        LIW_GSTORE_B32 v[12:13], v$(16 + _i), $(_ik * 4)
        s_mov_b32      exec_lo, s42
    .endfor
done:
    .if !IS_RDNA4
        s_waitcnt_vscnt null, 0
    .endif
    s_endpgm
.endm
