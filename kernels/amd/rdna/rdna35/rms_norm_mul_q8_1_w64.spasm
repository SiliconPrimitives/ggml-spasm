; Shared RDNA 3.5 (gfx1150) Wave64 Fused [ADD +] RMS_NORM + MUL + Q8_1 Quantizer
; Caller defines IS_ADD (0 = rms_norm_mul_q8_1_rdna35_w64, 1 = add_rms_norm_mul_q8_1_rdna35_w64)

.arch gfx1150
.wave64
.if IS_ADD == 0
.wg_dims 3
.else
.wg_dims 2
.endif
.lds 16

.macro GFX11_PTR_ADD_MUL ptr_lo, ptr_hi, idx_s, stride_s
    s_mul_i32          s6, \idx_s, \stride_s
    s_mul_hi_u32       s7, \idx_s, \stride_s
    s_add_u32          \ptr_lo, \ptr_lo, s6
    s_addc_u32         \ptr_hi, \ptr_hi, s7
.endm

.if IS_ADD == 0
    s_mov_b32          s12, s3             ; i1 = wgid_y
    s_mov_b32          s13, s4             ; i2 = wgid_z
    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b128        s[32:35], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)

    GFX11_PTR_ADD_MUL  s16, s17, s12, s30
    GFX11_PTR_ADD_MUL  s16, s17, s13, s32
    GFX11_PTR_ADD_MUL  s18, s19, s12, s34
    GFX11_PTR_ADD_MUL  s20, s21, s12, s31
    GFX11_PTR_ADD_MUL  s20, s21, s13, s33

    s_mul_i32          s11, s13, s35
    s_add_u32          s11, s11, s12
    GFX11_PTR_ADD_MUL  s22, s23, s11, s26
    s_lshr_b32         s10, s26, 2
    GFX11_PTR_ADD_MUL  s24, s25, s11, s10
.else
    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b256        s[32:39], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)

    s_mul_i32          s6, s3, s29
    s_mul_hi_u32       s7, s3, s29
    s_add_u32          s16, s16, s6
    s_addc_u32         s17, s17, s7
    s_add_u32          s18, s18, s6
    s_addc_u32         s19, s19, s7
    s_add_u32          s20, s20, s6
    s_addc_u32         s21, s21, s7
    s_add_u32          s24, s24, s6
    s_addc_u32         s25, s25, s7

    GFX11_PTR_ADD_MUL  s34, s35, s3, s26
    s_lshr_b32         s10, s26, 2
    GFX11_PTR_ADD_MUL  s36, s37, s3, s10

    s_mov_b32          s38, 0x3f800000
    s_or_b32           s39, s32, s33
    s_cmp_eq_u32       s39, 0
    s_cbranch_scc1     no_scale
    s_load_b32         s38, s[32:33], 0x0
    s_waitcnt          lgkmcnt(0)
no_scale:
.endif

    v_mov_b32          v1, 0

    ; === Pass 1: accumulate sum_sq (and add_out for IS_ADD=1) ===
    s_mov_b32          s8, 0
sum_loop:
    v_add_nc_u32       v2, s8, v0
    v_cmp_gt_u32       vcc, s10, v2
    s_and_saveexec_b64 s[48:49], vcc
    s_cbranch_execz    sum_skip
    v_lshlrev_b32      v3, 4, v2
.if IS_ADD == 0
    global_load_b128   v[4:7], v3, s[16:17] offset:0
    s_waitcnt          vmcnt(0)
.else
    s_clause           0x1
    global_load_b128   v[4:7],  v3, s[16:17] offset:0
    global_load_b128   v[8:11], v3, s[18:19] offset:0
    s_waitcnt          vmcnt(0)
.for _i, 0, 4
    v_add_f32          v$(4 + _i), v$(4 + _i), v$(8 + _i)
.endfor
.for _i, 0, 4
    v_mul_f32          v$(4 + _i), s38, v$(4 + _i)
.endfor
    global_store_b128  v3, v[4:7], s[20:21] offset:0
.endif
.for _i, 0, 4
    v_fma_f32          v1, v$(4 + _i), v$(4 + _i), v1
.endfor
sum_skip:
    s_mov_b64          exec, s[48:49]
    s_add_u32          s8, s8, 256
    s_cmp_lt_u32       s8, s10
    s_cbranch_scc1     sum_loop

    ; === Reduce sum_sq across 4 Wave64s (16 B LDS) ===
    v_add_f32_dpp      v1, v1, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v1, v1, v1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v1, v1, v1 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v1, v1, v1 row_mirror row_mask:0xf bank_mask:0xf
    v_permlanex16_b32  v4, v1, 0, 0
    v_add_f32          v1, v1, v4
    v_readlane_b32     s4, v1, 0
    v_readlane_b32     s5, v1, 32
    s_add_f32          s4, s4, s5

    v_lshrrev_b32      v2, 6, v0
    v_and_b32          v3, 63, v0
    v_cmp_eq_u32       vcc, 0, v3
    s_and_saveexec_b64 s[48:49], vcc
    v_lshlrev_b32      v4, 2, v2
    v_mov_b32          v5, s4
    ds_store_b32       v4, v5
    s_mov_b64          exec, s[48:49]
.if IS_ADD == 0
    s_waitcnt          lgkmcnt(0)
.else
    s_waitcnt          lgkmcnt(0) vmcnt(0)
.endif
    s_barrier

    v_mov_b32          v2, 0
    ds_load_b128       v[4:7], v2 offset:0
    s_waitcnt          lgkmcnt(0)
    v_add_f32          v4, v4, v5
    v_add_f32          v6, v6, v7
    v_add_f32          v1, v4, v6
    v_mov_b32          v6, s27
    v_fma_f32          v1, v1, s28, v6
    v_rsq_f32          v1, v1
.if IS_ADD == 0
    v_mul_f32          v1, s29, v1
.endif

    ; Constants for in-register Q8_1 quantization
    s_mov_b32          s40, 0x3c010204
    s_mov_b32          s41, 0x42fe0000
    s_mov_b32          s43, 0x00000400
    s_mov_b32          s44, 0x05040100
    s_mov_b32          s45, 0x01010101
    s_mov_b32          s46, 0x01010101
    s_mov_b32          s47, 0x01010101
    v_mov_b32          v16, 0xc2fe0000

    ; === Pass 2: norm_out = in * rsqrt * w + fused Q8_1 quantize ===
    s_mov_b32          s8, 0
out_loop:
    v_add_nc_u32       v2, s8, v0
    v_cmp_gt_u32       vcc, s10, v2
    s_and_saveexec_b64 s[48:49], vcc
    s_cbranch_execz    out_skip
    v_lshlrev_b32      v3, 4, v2
    s_clause           0x1
.if IS_ADD == 0
    global_load_b128   v[4:7],  v3, s[16:17] offset:0
    global_load_b128   v[8:11], v3, s[18:19] offset:0
.else
    global_load_b128   v[4:7],  v3, s[20:21] offset:0
    global_load_b128   v[8:11], v3, s[22:23] offset:0
.endif
    s_waitcnt          vmcnt(0)

.for _i, 0, 4
    v_mul_f32          v$(4 + _i), v$(4 + _i), v1
.endfor
.for _i, 0, 4
    v_mul_f32          v$(4 + _i), v$(4 + _i), v$(8 + _i)
.endfor
.if IS_ADD == 0
    global_store_b128  v3, v[4:7], s[20:21] offset:0
.else
    global_store_b128  v3, v[4:7], s[24:25] offset:0
.endif

    ; In-register Q8_1 quantization (8 lanes x 4 floats = 32-elem block)
    v_max3_f32         v12, |v4|, |v5|, |v6|
    v_max_f32          v12, v12,  |v7|
    v_max_f32_dpp      v12, v12, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp      v12, v12, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp      v12, v12, v12 row_half_mirror row_mask:0xf bank_mask:0xf

    v_mul_f32          v13, s40, v12
    v_rcp_f32          v14, v12
    v_mul_f32          v14, s41, v14
    v_cmp_lt_f32       vcc, 0, v12
    v_cndmask_b32      v14, 0, v14, vcc

.for _i, 0, 4
    v_mul_f32          v$(4 + _i), v$(4 + _i), v14
.endfor
.for _i, 0, 4
    v_med3_f32         v$(4 + _i), v$(4 + _i), v16, s41
.endfor
.for _i, 0, 4
    v_rndne_f32        v$(4 + _i), v$(4 + _i)
.endfor
.for _i, 0, 4
    v_cvt_i32_f32      v$(4 + _i), v$(4 + _i)
.endfor

    v_perm_b32         v15, v5,  v4,  s43
    v_perm_b32         v14, v7,  v6,  s43
    v_perm_b32         v12, v14, v15, s44

    v_lshlrev_b32      v3, 2, v2
.if IS_ADD == 0
    global_store_b32   v3, v12, s[22:23] offset:0
.else
    global_store_b32   v3, v12, s[34:35] offset:0
.endif

    v_dot4_i32_i8      v15, v12, s45, 0
    v_add_nc_u32_dpp   v15, v15, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_nc_u32_dpp   v15, v15, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp      v14, v15 row_half_mirror row_mask:0xf bank_mask:0xf
    v_perm_b32         v14, v14, v15, s44

    s_and_saveexec_b64 s[50:51], s[46:47]
.if IS_ADD == 0
    global_store_b64   v2, v[13:14], s[24:25] offset:0
.else
    global_store_b64   v2, v[13:14], s[36:37] offset:0
.endif
    s_mov_b64          exec, s[50:51]
out_skip:
    s_mov_b64          exec, s[48:49]
    s_add_u32          s8, s8, 256
    s_cmp_lt_u32       s8, s10
    s_cbranch_scc1     out_loop

    s_endpgm
