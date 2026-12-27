; Shared RDNA 3.5 (gfx1150) Wave64 1-Row/Wave Direct-F32 2-Load 2x-Pipelined MUL_MAT / MUL_MAT_ID Q8_0 x F32 -> F32
; Required define: IS_MMI = 0 (MUL_MAT) or 1 (MUL_MAT_ID)
.arch gfx1150
.wave64
.wg_dims 3

.macro ADD64_VMUL ptr_lo, ptr_hi, idx_s, stride_s
    v_mov_b32          v3, \idx_s
    v_mul_lo_u32       v4, v3, \stride_s
    v_mul_hi_u32       v5, v3, \stride_s
    v_readfirstlane_b32 s14, v4
    v_readfirstlane_b32 s15, v5
    s_add_u32          \ptr_lo, \ptr_lo, s14
    s_addc_u32         \ptr_hi, \ptr_hi, s15
.endm

.macro Q8_0_LOAD_X
    s_clause           0x3
    global_load_b128   v[18:21], v4, s[18:19] offset:0
    global_load_b128   v[22:25], v4, s[18:19] offset:16
    global_load_b128   v[26:29], v4, s[18:19] offset:32
    global_load_b128   v[30:33], v4, s[18:19] offset:48
.endm

.macro Q8_0_COMPUTE_BANK b0
    v_cndmask_b32      v34, v\b0, v$(\b0 + 4), s[44:45]
    v_mov_b32_dpp      v34, v34 quad_perm:[0,0,2,2]
    v_cvt_f32_f16      v34, v34

    v_alignbyte_b32    v35, v$(\b0 + 1), v$(\b0 + 0), v3
    v_alignbyte_b32    v36, v$(\b0 + 2), v$(\b0 + 1), v3
    v_alignbyte_b32    v37, v$(\b0 + 3), v$(\b0 + 2), v3
    v_alignbyte_b32    v38, v$(\b0 + 4), v$(\b0 + 3), v3

    .for _i, 0, 4
    v_bfe_i32          v39, v$(35 + _i), 0,  8
    v_bfe_i32          v40, v$(35 + _i), 8,  8
    v_bfe_i32          v41, v$(35 + _i), 16, 8
    v_ashrrev_i32      v$(35 + _i), 24, v$(35 + _i)
    v_cvt_f32_i32      v39, v39
    v_cvt_f32_i32      v40, v40
    v_cvt_f32_i32      v41, v41
    v_cvt_f32_i32      v$(35 + _i), v$(35 + _i)
    .if _i == 0
    v_mul_f32          v6,  v39, v18
    .else
    v_fma_f32          v6,  v39, v$(18 + _i * 4), v6
    .endif
    v_fma_f32          v6,  v40, v$(19 + _i * 4), v6
    v_fma_f32          v6,  v41, v$(20 + _i * 4), v6
    v_fma_f32          v6,  v$(35 + _i), v$(21 + _i * 4), v6
    .endfor
    v_fma_f32          v0,  v6,  v34, v0
.endm

    s_mov_b32          s36, s2             ; row = wgid_x
    s_mov_b32          s37, s3             ; col / e = wgid_y
    s_mov_b32          s38, s4             ; head / t = wgid_z

    s_load_b512        s[16:31], s[0:1], 0x00
.if IS_MMI == 0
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
    ADD64_VMUL         s16, s17, s36, s23
    ADD64_VMUL         s16, s17, s39, s24
    s_and_b32          s32, s16, 2
    s_and_b32          s16, s16, -4
    ADD64_VMUL         s18, s19, s37, s25
    ADD64_VMUL         s18, s19, s38, s26
    ADD64_VMUL         s20, s21, s37, s27
    ADD64_VMUL         s20, s21, s38, s28
    s_lshl_b32         s14, s36, 2
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, 0
.else
    s_load_b128        s[48:51], s[0:1], 0x40
    s_load_b64         s[52:53], s[0:1], 0x50
    s_waitcnt          lgkmcnt(0)
    s_cmp_ge_u32       s36, s31
    s_cbranch_scc1     done
    ADD64_VMUL         s20, s21, s37, s29
    ADD64_VMUL         s20, s21, s38, s30
    s_lshl_b32         s14, s36, 2
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, 0
    ADD64_VMUL         s22, s23, s37, s48
    ADD64_VMUL         s22, s23, s38, s49
    s_load_b32         s39, s[22:23], 0x0
    s_waitcnt          lgkmcnt(0)
    s_cmp_lt_i32       s39, 0
    s_cbranch_scc1     zero_out
    ADD64_VMUL         s16, s17, s36, s25
    ADD64_VMUL         s16, s17, s39, s26
    s_and_b32          s32, s16, 2
    s_and_b32          s16, s16, -4
    ADD64_VMUL         s18, s19, s37, s27
    ADD64_VMUL         s18, s19, s38, s28
.endif

    ; Lane mapping: blk = lane >> 1 (0..31), sub = lane & 1 (0..1)
    v_lshrrev_b32      v5,  1, v0
    v_and_b32          v6,  1, v0
    v_mul_lo_u32       v7,  v5, 34
    v_add_nc_u32       v7,  s32, v7
    v_lshlrev_b32      v8,  4, v6
    v_add_nc_u32       v8,  2, v8
    v_add_nc_u32       v8,  v7, v8
    v_and_b32          v1,  -4, v8
    v_and_b32          v3,  3, v8
    v_cmp_eq_u32       vcc, 0, v3
    s_mov_b64          s[44:45], vcc
    v_add_nc_u32       v9,  16, v7
    v_cndmask_b32      v2,  v9, v7, s[44:45]
    v_cmp_eq_u32       vcc, 1, v6
    v_add_nc_u32       v9,  32, v7
    v_cndmask_b32      v2,  v2, v9, vcc
    v_lshlrev_b32      v4,  6, v0

.if IS_MMI == 0
    s_lshr_b32         s40, s22, 5
.else
    s_lshr_b32         s40, s24, 5
.endif
    s_lshr_b32         s33, s40, 5
    s_and_b32          s41, s40, 31

    v_mov_b32          v0, 0
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

    s_clause           0x1
    global_load_b128   v[8:11],  v1, s[16:17] offset:0
    global_load_u16    v12,      v2, s[16:17] offset:0
    Q8_0_LOAD_X
    s_add_u32          s16, s16, 1088
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 4096
    s_addc_u32         s19, s19, 0
    s_sub_u32          s33, s33, 1
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     k_epilogue

k_loop:
    s_clause           0x1
    global_load_b128   v[13:16], v1, s[16:17] offset:0
    global_load_u16    v17,      v2, s[16:17] offset:0
    s_waitcnt          vmcnt(2)
    Q8_0_COMPUTE_BANK  8
    Q8_0_LOAD_X
    s_add_u32          s16, s16, 1088
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 4096
    s_addc_u32         s19, s19, 0
    s_sub_u32          s33, s33, 1
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     k_epilogue_b

    s_clause           0x1
    global_load_b128   v[8:11],  v1, s[16:17] offset:0
    global_load_u16    v12,      v2, s[16:17] offset:0
    s_waitcnt          vmcnt(2)
    Q8_0_COMPUTE_BANK  13
    Q8_0_LOAD_X
    s_add_u32          s16, s16, 1088
    s_addc_u32         s17, s17, 0
    s_add_u32          s18, s18, 4096
    s_addc_u32         s19, s19, 0
    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

k_epilogue:
    s_waitcnt          vmcnt(0)
    Q8_0_COMPUTE_BANK  8
    s_branch           do_tail

k_epilogue_b:
    s_waitcnt          vmcnt(0)
    Q8_0_COMPUTE_BANK  13

do_tail:
    s_cmp_eq_u32       s41, 0
    s_cbranch_scc1     reduce
    v_cmp_gt_u32       vcc, s41, v5
    s_and_saveexec_b64 s[42:43], vcc
    s_cbranch_execz    tail_restore
    s_clause           0x1
    global_load_b128   v[8:11],  v1, s[16:17] offset:0
    global_load_u16    v12,      v2, s[16:17] offset:0
    Q8_0_LOAD_X
    s_waitcnt          vmcnt(0)
    Q8_0_COMPUTE_BANK  8

tail_restore:
    s_mov_b64          exec, s[42:43]

reduce:
    v_add_f32_dpp      v0, v0, v0 quad_perm:[1,0,3,2]
    v_add_f32_dpp      v0, v0, v0 quad_perm:[2,3,0,1]
    v_add_f32_dpp      v0, v0, v0 row_shr:4
    v_add_f32_dpp      v0, v0, v0 row_shr:8
    v_readlane_b32     s4, v0, 15
    v_readlane_b32     s5, v0, 31
    v_readlane_b32     s6, v0, 47
    v_readlane_b32     s7, v0, 63
    s_mov_b64          exec, 1
    v_mov_b32          v1, s4
    v_add_f32          v1, s5, v1
    v_mov_b32          v2, s6
    v_add_f32          v2, s7, v2
    v_add_f32          v0, v1, v2

.if IS_MMI == 0
    s_or_b32           s14, s48, s49
    s_cmp_eq_u32       s14, 0
    s_cbranch_scc1     store_val
    s_lshl_b32         s14, s36, 2
    s_add_u32          s48, s48, s14
    s_addc_u32         s49, s49, 0
    s_load_b32         s14, s[48:49], 0x0
    s_waitcnt          lgkmcnt(0)
    v_add_f32          v0, s14, v0
store_val:
    v_mov_b32          v3, 0
    global_store_b32   v3, v0, s[20:21] offset:0
.else
    s_or_b32           s14, s50, s51
    s_cmp_eq_u32       s14, 0
    s_cbranch_scc1     store_val
    ADD64_VMUL         s50, s51, s37, s52
    ADD64_VMUL         s50, s51, s38, s53
    s_load_b32         s14, s[50:51], 0x0
    s_waitcnt          lgkmcnt(0)
    v_mul_f32          v0, s14, v0
store_val:
    v_mov_b32          v3, 0
    global_store_b32   v3, v0, s[20:21] offset:0
    s_endpgm
zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v0, 0
    v_mov_b32          v3, 0
    global_store_b32   v3, v0, s[20:21] offset:0
.endif

done:
    s_endpgm
