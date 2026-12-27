; Shared RDNA 3.5 (gfx1150) Wave64 2-Row x 4-Col Multi-Column LDS-LUT MUL_MAT IQ2/IQ3 x Q8_1 -> F32
; 16 lanes/superblock, 4 superblocks = 1024 elems/iter, LDS LUT (0 barriers!)
; Launch: grid = (((M + 1) / 2) * 64, (N + 3) / 4, ne12), wg = (64, 1, 1)
;
; Expects caller to define:
;   .equ IQ_BLK_BYTES, <bytes per 256-elem superblock>
;   .equ IQ_LUT_BYTES, <1024 | 2048 | 4096 | 8192>
;   .equ IQ_RAW_LOADS, <3 | 5>
;   .equ IQ_SCALE_HEX, <f32 hex bits>        (optional: omit when scale factor is 1.0)
;   .macro iq_mc_lane_offsets
;   .macro iq_mc_raw_loads ptr_s, b
;   .macro iq_mc_lds_lut_extract b
;   .macro iq_mc_apply_signs

.ifndef IQ_BLK_BYTES
    .error "mul_mat_iq_mc_rdna35_w64.inc: caller must define IQ_BLK_BYTES"
.endif
.ifndef IQ_LUT_BYTES
    .error "mul_mat_iq_mc_rdna35_w64.inc: caller must define IQ_LUT_BYTES"
.endif
.ifndef IQ_RAW_LOADS
    .error "mul_mat_iq_mc_rdna35_w64.inc: caller must define IQ_RAW_LOADS"
.endif

.arch gfx1150
.wave64
.wg_dims 3
.lds $(IQ_LUT_BYTES)

.macro iq_mc_dot_4cols a0, a1, a2, a3
    iq_mc_apply_signs
    v_dot4_i32_i8      v42, v24, v10, 0
    v_dot4_i32_i8      v42, v25, v11, v42
    v_dot4_i32_i8      v42, v26, v12, v42
    v_dot4_i32_i8      v42, v27, v13, v42
    v_mul_f32          v43, v23, v14
    v_cvt_f32_i32      v42, v42
    v_fma_f32          \a0, v42, v43, \a0
    v_dot4_i32_i8      v42, v24, v44, 0
    v_dot4_i32_i8      v42, v25, v45, v42
    v_dot4_i32_i8      v42, v26, v46, v42
    v_dot4_i32_i8      v42, v27, v47, v42
    v_mul_f32          v43, v23, v48
    v_cvt_f32_i32      v42, v42
    v_fma_f32          \a1, v42, v43, \a1
    v_dot4_i32_i8      v42, v24, v49, 0
    v_dot4_i32_i8      v42, v25, v50, v42
    v_dot4_i32_i8      v42, v26, v51, v42
    v_dot4_i32_i8      v42, v27, v52, v42
    v_mul_f32          v43, v23, v53
    v_cvt_f32_i32      v42, v42
    v_fma_f32          \a2, v42, v43, \a2
    v_dot4_i32_i8      v42, v24, v54, 0
    v_dot4_i32_i8      v42, v25, v55, v42
    v_dot4_i32_i8      v42, v26, v56, v42
    v_dot4_i32_i8      v42, v27, v57, v42
    v_mul_f32          v43, v23, v58
    v_cvt_f32_i32      v42, v42
    v_fma_f32          \a3, v42, v43, \a3
.endm

.macro iq_mc_body_2row_4col
    iq_mc_raw_loads    s[16:17], 18
    s_clause           0x7
    global_load_b128   v[10:13], v3, s[18:19] offset:0
    global_load_b32    v14,      v4, s[20:21] offset:0
    global_load_b128   v[44:47], v3, s[56:57] offset:0
    global_load_b32    v48,      v4, s[58:59] offset:0
    global_load_b128   v[49:52], v3, s[60:61] offset:0
    global_load_b32    v53,      v4, s[62:63] offset:0
    global_load_b128   v[54:57], v3, s[64:65] offset:0
    global_load_b32    v58,      v4, s[66:67] offset:0
    iq_mc_raw_loads    s[6:7], 32

    s_waitcnt          vmcnt($(IQ_RAW_LOADS))
    iq_mc_lds_lut_extract 18
    s_waitcnt          lgkmcnt(0)
    iq_mc_dot_4cols    v28, v29, v30, v31

    s_waitcnt          vmcnt(0)
    iq_mc_lds_lut_extract 32
    s_waitcnt          lgkmcnt(0)
    iq_mc_dot_4cols    v59, v60, v61, v62
.endm

    s_mov_b32          s38, s4             ; z = wgid_z
    s_lshl_b32         s37, s3, 2          ; col0 = wgid_y * 4
    s_lshl_b32         s36, s2, 1          ; row0 = wgid_x * 2

    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b64         s[54:55], s[0:1], 0x40 ; ptr_lut
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s30
    s_cbranch_scc1     done
    s_cmp_ge_u32       s37, s31
    s_cbranch_scc1     done
    s_sub_u32          s48, s30, s36       ; rem_rows = M - row0
    s_sub_u32          s49, s31, s37       ; rem_cols = N - col0
    s_mov_b32          s39, s38
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    s_mul_hi_u32       s39, s38, s29
head_a_done:
    ; ptr_c += col0 * nb1 + z * nb2 + row0 * 4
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

    ; Populate LDS LUT (single Wave64 = 0 barriers!)
    v_lshlrev_b32      v37, 4, v0          ; lane * 16
.equ _LUT_CHUNKS, IQ_LUT_BYTES / 1024
.if _LUT_CHUNKS == 1
    global_load_b128   v[10:13], v37, s[54:55] offset:0
    s_waitcnt          vmcnt(0)
    ds_store_b128      v37, v[10:13] offset:0
.else
    .for c, 0, _LUT_CHUNKS, 2
        .if c > 0 && (c % 4) == 0
            s_add_u32          s54, s54, 4096
            s_addc_u32         s55, s55, 0
        .endif
        s_clause           0x1
        global_load_b128   v[10:13], v37, s[54:55] offset:$((c % 4) * 1024)
        global_load_b128   v[18:21], v37, s[54:55] offset:$(((c % 4) + 1) * 1024)
        s_waitcnt          vmcnt(1)
        ds_store_b128      v37, v[10:13] offset:$(c * 1024)
        s_waitcnt          vmcnt(0)
        ds_store_b128      v37, v[18:21] offset:$((c + 1) * 1024)
    .endr
.endif

    ; Q8_1 column pointers (4 columns, clamped to col0 for OOB cols)
    s_mul_i32          s8, s38, s31
    s_add_u32          s8, s8, s37         ; col_idx0 = z * N + col0
    s_mul_i32          s14, s8, s24
    s_mul_hi_u32       s15, s8, s24
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_lshr_b32         s9, s24, 2          ; ds_col_stride = K / 4
    s_mul_i32          s14, s8, s9
    s_mul_hi_u32       s15, s8, s9
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15
    s_cmp_ge_u32       s49, 2
    s_cselect_b32      s14, s24, 0
    s_cselect_b32      s15, s9,  0
    s_add_u32          s56, s18, s14
    s_addc_u32         s57, s19, 0
    s_add_u32          s58, s20, s15
    s_addc_u32         s59, s21, 0
    s_cmp_ge_u32       s49, 3
    s_cselect_b32      s14, s24, 0
    s_cselect_b32      s15, s9,  0
    s_add_u32          s60, s56, s14
    s_addc_u32         s61, s57, 0
    s_add_u32          s62, s58, s15
    s_addc_u32         s63, s59, 0
    s_cmp_ge_u32       s49, 4
    s_cselect_b32      s14, s24, 0
    s_cselect_b32      s15, s9,  0
    s_add_u32          s64, s60, s14
    s_addc_u32         s65, s61, 0
    s_add_u32          s66, s62, s15
    s_addc_u32         s67, s63, 0

    ; ptr_a0, ptr_a1
    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_cmp_ge_u32       s48, 2
    s_cselect_b32      s14, s25, 0
    s_add_u32          s6,  s16, s14
    s_addc_u32         s7,  s17, 0

    ; Lane mapping (v0 = 0..63): sb = lane>>4 (0..3), ib = (lane>>1)&7 (0..7), half = lane&1
    v_lshrrev_b32      v8,  4, v0
    v_lshrrev_b32      v37, 1, v0
    v_and_b32          v38, 7, v37
    v_and_b32          v39, 1, v0
    v_lshlrev_b32      v3,  4, v0          ; x_qs_off = lane * 16
    v_lshlrev_b32      v4,  3, v37         ; x_ds_off = (lane >> 1) * 8
    v_mul_lo_u32       v1,  $(IQ_BLK_BYTES), v8
    iq_mc_lane_offsets

    s_mov_b32          s44, 0x00204081
    s_mov_b32          s45, 0x01010101
    s_mov_b32          s46, 0xff
.ifdef IQ_SCALE_HEX
    s_mov_b32          s47, 0x$(IQ_SCALE_HEX:x)
.endif

    s_lshr_b32         s50, s24, 8
    s_lshr_b32         s33, s50, 2
    s_and_b32          s51, s50, 3
.irp r, v28, v29, v30, v31, v59, v60, v61, v62
    v_mov_b32          \r, 0
.endr
    s_waitcnt          lgkmcnt(0)          ; ensure LDS LUT init complete
    s_cmp_eq_u32       s33, 0
    s_cbranch_scc1     do_tail

k_loop:
    iq_mc_body_2row_4col
    s_add_u32          s16, s16, $(IQ_BLK_BYTES * 4)
    s_addc_u32         s17, s17, 0
    s_add_u32          s6,  s6,  $(IQ_BLK_BYTES * 4)
    s_addc_u32         s7,  s7,  0
.for c, 0, 4
    .equ SQ, (c == 0) ? 18 : (56 + (c - 1) * 4)
    .equ SD, (c == 0) ? 20 : (58 + (c - 1) * 4)
    s_add_u32          s$(SQ), s$(SQ), 1024
    s_addc_u32         s$(SQ + 1), s$(SQ + 1), 0
    s_add_u32          s$(SD), s$(SD), 256
    s_addc_u32         s$(SD + 1), s$(SD + 1), 0
.endr
    s_sub_u32          s33, s33, 1
    s_cmp_lg_u32       s33, 0
    s_cbranch_scc1     k_loop

do_tail:
    s_cmp_eq_u32       s51, 0
    s_cbranch_scc1     reduce
    v_cmp_gt_u32       vcc, s51, v8
    s_and_saveexec_b64 s[52:53], vcc
    s_cbranch_execz    tail_restore
    iq_mc_body_2row_4col
tail_restore:
    s_mov_b64          exec, s[52:53]

reduce:
.irp r, v28, v29, v30, v31, v59, v60, v61, v62
    v_add_f32_dpp      \r, \r, \r quad_perm:[1,0,3,2]
.endr
.irp r, v28, v29, v30, v31, v59, v60, v61, v62
    v_add_f32_dpp      \r, \r, \r quad_perm:[2,3,0,1]
.endr
.irp r, v28, v29, v30, v31, v59, v60, v61, v62
    v_add_f32_dpp      \r, \r, \r row_shr:4
.endr
.irp r, v28, v29, v30, v31, v59, v60, v61, v62
    v_add_f32_dpp      \r, \r, \r row_shr:8
.endr

.for g, 0, 2
    .equ VBASE, (g == 0) ? 28 : 59
    .for gi, 0, 4
        v_readlane_b32 s$(4 + gi*4),     v$(VBASE + gi), 15
        v_readlane_b32 s$(4 + gi*4 + 1), v$(VBASE + gi), 31
        v_readlane_b32 s$(4 + gi*4 + 2), v$(VBASE + gi), 47
        v_readlane_b32 s$(4 + gi*4 + 3), v$(VBASE + gi), 63
    .endr
    .if g == 0
        s_mov_b64      exec, 1
    .endif
    .for gi, 0, 4
        v_mov_b32      v1, s$(4 + gi*4)
        v_add_f32      v1, s$(4 + gi*4 + 1), v1
        v_mov_b32      v2, s$(4 + gi*4 + 2)
        v_add_f32      v2, s$(4 + gi*4 + 3), v2
        v_add_f32      v$(VBASE + gi), v1, v2
    .endr
.endr

store_out:
    v_mov_b32          v3, 0
.for c, 0, 4
    .if c > 0
        s_cmp_ge_u32   s49, $(c + 1)
        s_cbranch_scc0 done
        s_add_u32      s22, s22, s27
        s_addc_u32     s23, s23, 0
    .endif
    global_store_b32   v3, v$(28 + c), s[22:23] offset:0
    s_cmp_ge_u32       s48, 2
    s_cbranch_scc0     skip_r1_c$(c)
    global_store_b32   v3, v$(59 + c), s[22:23] offset:4
skip_r1_c$(c):
.endr
done:
    s_endpgm
