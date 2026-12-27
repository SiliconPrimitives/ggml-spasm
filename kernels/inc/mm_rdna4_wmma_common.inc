; Shared macros for RDNA 4 (gfx1201) Double-Buffered XOR-Swizzled WMMA MUL_MAT kernels.
; Supports all 3 large/rectangular tile geometries via MM4_TILE:
;   MM4_TILE == 0 : 128x128x32 (wmma_lg,     32 KiB LDS, 8 waves 4x2, 32x64/wave)
;   MM4_TILE == 1 : 128x64x32  (wmma_128x64, 24 KiB LDS, 8 waves 4x2, 32x32/wave)
;   MM4_TILE == 2 : 64x128x32  (wmma_64x128, 24 KiB LDS, 8 waves 2x4, 32x32/wave)
.once

.ifndef MM4_TILE
    .error "mm_rdna4_wmma_common.inc: caller must define MM4_TILE (0=128x128, 1=128x64, 2=64x128)"
.endif
.if MM4_TILE < 0 || MM4_TILE > 2
    .error "mm_rdna4_wmma_common.inc: unsupported MM4_TILE=$(MM4_TILE) (expected 0, 1, or 2)"
.endif
.ifndef MM4_T16
    .error "mm_rdna4_wmma_common.inc: caller must define MM4_T16 (0 or 1)"
.endif

.set MM4_BUF_STRIDE, (MM4_TILE == 0 ? 16384 : 12288)
.set MM4_B_LDS_OFF,  (MM4_TILE == 2 ? 4096  : 8192)
.set MM4_N_ACC,      (MM4_TILE == 0 ? 64    : 32)
.set MM4_R,          (MM4_TILE == 0 ? 0     : -32)
.set MM4_B_LOADS,    (MM4_TILE == 1 ? 2     : 4)
.set MM4_A_GUARD,    (MM4_TILE == 2 ? 1     : 0)
.set MM4_B_BASE,     (108 + MM4_R)
.set MM4_LDS_A_HI,   (96 + MM4_R)
.set MM4_LDS_B_LO,   (97 + MM4_R)
.set MM4_LDS_B_HI,   (98 + MM4_R)

.macro MM4_HEADER
.include "arch/ops.inc"
.wg_dims 3
.lds $(MM4_TILE == 0 ? 32768 : 24576)
.endm

; Load kernargs, optional magic f16 unpack constants (if has_magic != 0),
; compute tile_m/tile_n/head/head_a, wave_id/wave_m/wave_n, and advance ptr_a/ptr_b/ptr_c.
; Ends with v1 = row (0..127), v2 = half (0..1), v3 = clamped row for A.
.macro MM4_PROLOGUE_PTRS has_magic=0, magic_sub=0, is_bf16=0
    ARCH_WGID_YZ       s5, s13
    s_load_b512        s[16:31], s[0:1], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0
    .if \is_bf16
    s_mov_b32          s41, 0x07060302
    .endif

    .if \has_magic
    s_mov_b32          s50, 0x64646464
    s_mov_b32          s51, 0x04010400
    s_mov_b32          s52, 0x04030402
    s_mov_b32          s53, $(\magic_sub)
    .endif

    .if MM4_TILE == 2
    s_lshl_b32         s4, $(ARCH_WGID_X), 6        ; tile_m = wg_x * 64
    .else
    s_lshl_b32         s4, $(ARCH_WGID_X), 7        ; tile_m = wg_x * 128
    .endif
    .if MM4_TILE == 1
    s_lshl_b32         s5, s5, 6           ; tile_n = wg_y * 64
    .else
    s_lshl_b32         s5, s5, 7           ; tile_n = wg_y * 128
    .endif

    s_mov_b32          s14, s13
    s_cmp_eq_u32       s29, 0
    s_cbranch_scc1     head_a_done
    v_mov_b32          v1, s13
    v_mul_hi_u32       v2, v1, s29
    v_readfirstlane_b32 s14, v2
head_a_done:

    v_lshrrev_b32      v1, 5, v0
    v_readfirstlane_b32 s10, v1            ; wave_id (0..7)
    .if MM4_TILE == 2
    s_and_b32          s6, s10, 1
    s_lshl_b32         s6, s6, 5           ; wave_m (0, 32)
    s_lshr_b32         s7, s10, 1
    s_lshl_b32         s7, s7, 5           ; wave_n (0, 32, 64, 96)
    .else
    s_and_b32          s6, s10, 3
    s_lshl_b32         s6, s6, 5           ; wave_m (0, 32, 64, 96)
    s_lshr_b32         s7, s10, 2
        .if MM4_TILE == 1
    s_lshl_b32         s7, s7, 5           ; wave_n (0, 32)
        .else
    s_lshl_b32         s7, s7, 6           ; wave_n (0, 64)
        .endif
    .endif

    ; ptr_a += tile_m * nb01 + head_a * nb02
    v_mov_b32          v1, s4
    v_mul_lo_u32       v2, v1, s23
    v_mul_hi_u32       v3, v1, s23
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v1, s14
    v_mul_lo_u32       v2, v1, s24
    v_mul_hi_u32       v3, v1, s24
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    ; ptr_b += tile_n * nb11 + head * nb12
    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s25
    v_mul_hi_u32       v3, v1, s25
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s18, s18, s8
    ARCH_S_ADDC_U32    s19, s19, s9
    v_mov_b32          v1, s13
    v_mul_lo_u32       v2, v1, s26
    v_mul_hi_u32       v3, v1, s26
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s18, s18, s8
    ARCH_S_ADDC_U32    s19, s19, s9
    ; ptr_c += tile_n * nb1 + head * nb2 + tile_m * 4
    v_mov_b32          v1, s5
    v_mul_lo_u32       v2, v1, s27
    v_mul_hi_u32       v3, v1, s27
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9
    v_mov_b32          v1, s13
    v_mul_lo_u32       v2, v1, s28
    v_mul_hi_u32       v3, v1, s28
    v_readfirstlane_b32 s8, v2
    v_readfirstlane_b32 s9, v3
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9
    s_lshl_b32         s8, s4, 2
    s_lshr_b32         s9, s4, 30
    ARCH_S_ADD_U32       s20, s20, s8
    ARCH_S_ADDC_U32    s21, s21, s9

    v_lshrrev_b32      v1, 1, v0           ; row (0..127)
    v_and_b32          v2, 1, v0           ; half (0..1)

    ARCH_S_SUB_U32       s8, s30, 1
    ARCH_S_SUB_U32       s8, s8, s4
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1
.endm

; B loader offset (v12, plus v68 for 128x64), XOR-swizzle LDS store/load addresses,
; and zero accumulator VGPRs v[32 .. 32 + MM4_N_ACC - 1].
.macro MM4_PROLOGUE_B_SWIZ
    .if MM4_TILE == 1
    v_lshrrev_b32      v3, 2, v0
    v_and_b32          v4, 3, v0
    ARCH_S_SUB_U32       s8, s31, 1
    ARCH_S_SUB_U32       s8, s8, s5
    v_cmp_gt_u32       vcc_lo, s8, v3
    v_cndmask_b32      v5, s8, v3, vcc_lo
    v_mul_lo_u32       v12, v5, s25
    v_lshl_add_u32     v12, v4, 5, v12
    v_lshrrev_b32      v5, 1, v3
    v_and_b32          v5, 3, v5
    v_xor_b32          v5, v4, v5
    v_lshlrev_b32      v6, 6, v3
    v_add_nc_u32       v6, 8192, v6
    v_lshl_add_u32     v68, v5, 4, v6
    .else
    ARCH_S_SUB_U32       s8, s31, 1
    ARCH_S_SUB_U32       s8, s8, s5
    v_cmp_gt_u32       vcc_lo, s8, v1
    v_cndmask_b32      v3, s8, v1
    v_mul_lo_u32       v12, v3, s25
    v_lshlrev_b32      v4, 6, v2
    v_add_nc_u32       v12, v12, v4        ; b_off
    .endif

    v_lshrrev_b32      v3, 1, v1
    v_and_b32          v3, 3, v3           ; swiz
    v_lshlrev_b32      v4, 1, v2           ; c0_raw = half * 2
    v_xor_b32          v5, v4, v3
    v_add_nc_u32       v4, 1, v4
    v_xor_b32          v6, v4, v3
    v_lshlrev_b32      v7, 6, v1           ; row * 64
    v_lshlrev_b32      v5, 4, v5
    v_add_nc_u32       v13, v7, v5         ; lds_st_c0
    v_lshlrev_b32      v6, 4, v6
    v_add_nc_u32       v14, v7, v6         ; lds_st_c1

    v_and_b32          v1, 15, v0          ; idx
    v_lshrrev_b32      v3, 1, v1
    v_and_b32          v3, 3, v3           ; swiz
    .if ARCH_IS_RDNA35
    ; RDNA 3.5 needs all 4 swizzled k-chunk addresses per lane: (0..3 ^ swiz) * 16
    v_lshlrev_b32      v4, 4, v3           ; (0 ^ swiz) * 16
    v_xor_b32          v5, 1, v3
    v_lshlrev_b32      v5, 4, v5           ; (1 ^ swiz) * 16
    v_xor_b32          v8, 2, v3
    v_lshlrev_b32      v8, 4, v8           ; (2 ^ swiz) * 16
    v_xor_b32          v9, 3, v3
    v_lshlrev_b32      v9, 4, v9           ; (3 ^ swiz) * 16
    v_add_nc_u32       v6, s6, v1
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v15, v6, v4         ; lds_a_k0
    v_add_nc_u32       v144, v6, v5        ; lds_a_k1
    v_add_nc_u32       v$(MM4_LDS_A_HI), v6, v8 ; lds_a_k2
    v_add_nc_u32       v145, v6, v9        ; lds_a_k3
    v_add_nc_u32       v6, s7, v1
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v6, $(MM4_B_LDS_OFF), v6
    v_add_nc_u32       v$(MM4_LDS_B_LO), v6, v4 ; lds_b_k0
    v_add_nc_u32       v146, v6, v5        ; lds_b_k1
    v_add_nc_u32       v$(MM4_LDS_B_HI), v6, v8 ; lds_b_k2
    v_add_nc_u32       v147, v6, v9        ; lds_b_k3
    .else
    v_lshrrev_b32      v2, 4, v0
    v_and_b32          v2, 1, v2           ; kh
    v_xor_b32          v4, v2, v3
    v_lshlrev_b32      v4, 4, v4
    v_add_nc_u32       v5, 2, v2
    v_xor_b32          v5, v5, v3
    v_lshlrev_b32      v5, 4, v5
    v_add_nc_u32       v6, s6, v1
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v15, v6, v4         ; lds_a_lo
    v_add_nc_u32       v$(MM4_LDS_A_HI), v6, v5
    v_add_nc_u32       v6, s7, v1
    v_lshlrev_b32      v6, 6, v6
    v_add_nc_u32       v6, $(MM4_B_LDS_OFF), v6
    v_add_nc_u32       v$(MM4_LDS_B_LO), v6, v4
    v_add_nc_u32       v$(MM4_LDS_B_HI), v6, v5
    .endif
.endm

.macro MM4_ZERO_ACC
    .for _z, 0, MM4_N_ACC
    v_mov_b32          v$(32+_z), 0
    .endr
.endm

.macro MM4_PROLOGUE_B_SWIZ_ZERO
    MM4_PROLOGUE_B_SWIZ
    MM4_ZERO_ACC
.endm

; Issue B F32 loads (2 x b128 for 128x64, 4 x b128 for 128x128 / 64x128).
.macro MM4_LOAD_B
    global_load_b128   v[$(MM4_B_BASE):$(MM4_B_BASE+3)], v12, s[18:19] offset:0  $(ARCH_SCOPE_CU)
    global_load_b128   v[$(MM4_B_BASE+4):$(MM4_B_BASE+7)], v12, s[18:19] offset:16 $(ARCH_SCOPE_CU)
    .if MM4_TILE != 1
    global_load_b128   v[$(MM4_B_BASE+8):$(MM4_B_BASE+11)], v12, s[18:19] offset:32 $(ARCH_SCOPE_CU)
    global_load_b128   v[$(MM4_B_BASE+12):$(MM4_B_BASE+15)], v12, s[18:19] offset:48 $(ARCH_SCOPE_CU)
    .endif
.endm

; Wait for B loads, convert F32 -> packed F16, store to LDS buffer (buf=0|1),
; barrier, and advance B pointer by 128 bytes (32 floats).
.macro MM4_STORE_B_NO_ADV buf, is_bf16=0
    ARCH_WAIT_LOAD     0
    .if \is_bf16
        .for _p, 0, 4
    v_add_nc_u32       v$(MM4_B_BASE+_p*2), 0x7fff, v$(MM4_B_BASE+_p*2)
    v_add_nc_u32       v$(MM4_B_BASE+_p*2+1), 0x7fff, v$(MM4_B_BASE+_p*2+1)
    v_perm_b32         v$(6+_p), v$(MM4_B_BASE+_p*2+1), v$(MM4_B_BASE+_p*2), s41
        .endr
    .else
    v_cvt_pk_rtz_f16_f32 v6, v$(MM4_B_BASE),   v$(MM4_B_BASE+1)
    v_cvt_pk_rtz_f16_f32 v7, v$(MM4_B_BASE+2), v$(MM4_B_BASE+3)
    v_cvt_pk_rtz_f16_f32 v8, v$(MM4_B_BASE+4), v$(MM4_B_BASE+5)
    v_cvt_pk_rtz_f16_f32 v9, v$(MM4_B_BASE+6), v$(MM4_B_BASE+7)
    .endif
    .if MM4_TILE == 1
    ds_store_b128      v68, v[6:9] offset:$(\buf * MM4_BUF_STRIDE)
    .else
    ds_store_b128      v13, v[6:9] offset:$(\buf * MM4_BUF_STRIDE + MM4_B_LDS_OFF)
        .if \is_bf16
            .for _p, 0, 4
    v_add_nc_u32       v$(MM4_B_BASE+8+_p*2), 0x7fff, v$(MM4_B_BASE+8+_p*2)
    v_add_nc_u32       v$(MM4_B_BASE+8+_p*2+1), 0x7fff, v$(MM4_B_BASE+8+_p*2+1)
    v_perm_b32         v$(6+_p), v$(MM4_B_BASE+8+_p*2+1), v$(MM4_B_BASE+8+_p*2), s41
            .endr
        .else
    v_cvt_pk_rtz_f16_f32 v6, v$(MM4_B_BASE+8),  v$(MM4_B_BASE+9)
    v_cvt_pk_rtz_f16_f32 v7, v$(MM4_B_BASE+10), v$(MM4_B_BASE+11)
    v_cvt_pk_rtz_f16_f32 v8, v$(MM4_B_BASE+12), v$(MM4_B_BASE+13)
    v_cvt_pk_rtz_f16_f32 v9, v$(MM4_B_BASE+14), v$(MM4_B_BASE+15)
        .endif
    ds_store_b128      v14, v[6:9] offset:$(\buf * MM4_BUF_STRIDE + MM4_B_LDS_OFF)
    .endif
    ARCH_WAIT_DS       0
    ARCH_BARRIER
.endm

.macro MM4_STORE_B_AND_SYNC buf, is_bf16=0
    MM4_STORE_B_NO_ADV \buf, is_bf16=\is_bf16
    ARCH_S_ADD_U32       s18, s18, 128
    ARCH_S_ADDC_U32    s19, s19, 0
.endm

; Compute one BK=32 K-block from LDS buffer (buf=0|1): 2 x K16 halves.
.macro MM4_WMMA_STEP buf, is_bf16=0
    .set _boff, (\buf * MM4_BUF_STRIDE)
    .for _kh, 0, 2
        .set _la, (_kh == 0 ? 15 : MM4_LDS_A_HI)
        .set _lb, (_kh == 0 ? MM4_LDS_B_LO : MM4_LDS_B_HI)
    .if ARCH_IS_RDNA35
        .set _la1, (_kh == 0 ? 144 : 145)
        .set _lb1, (_kh == 0 ? 146 : 147)
    ds_load_b128       v[16:19],   v$(_la)  offset:$(_boff)
    ds_load_b128       v[20:23],   v$(_la1) offset:$(_boff)
    ds_load_b128       v[148:151], v$(_la)  offset:$(_boff+1024)
    ds_load_b128       v[152:155], v$(_la1) offset:$(_boff+1024)
    ds_load_b128       v[24:27],   v$(_lb)  offset:$(_boff)
    ds_load_b128       v[28:31],   v$(_lb1) offset:$(_boff)
    ds_load_b128       v[156:159], v$(_lb)  offset:$(_boff+1024)
    ds_load_b128       v[160:163], v$(_lb1) offset:$(_boff+1024)
        .if MM4_TILE == 0
    ds_load_b128       v[164:167], v$(_lb)  offset:$(_boff+2048)
    ds_load_b128       v[168:171], v$(_lb1) offset:$(_boff+2048)
    ds_load_b128       v[172:175], v$(_lb)  offset:$(_boff+3072)
    ds_load_b128       v[176:179], v$(_lb1) offset:$(_boff+3072)
        .endif
    ARCH_WAIT_DS       0
        .if MM4_TILE == 0
            .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:23],   v[156:163], v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[16:23],   v[164:171], v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[16:23],   v[172:179], v[56:63]
    v_wmma_f32_16x16x16_bf16 v[64:71], v[148:155], v[24:31],   v[64:71]
    v_wmma_f32_16x16x16_bf16 v[72:79], v[148:155], v[156:163], v[72:79]
    v_wmma_f32_16x16x16_bf16 v[80:87], v[148:155], v[164:171], v[80:87]
    v_wmma_f32_16x16x16_bf16 v[88:95], v[148:155], v[172:179], v[88:95]
            .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:23],   v[156:163], v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[16:23],   v[164:171], v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[16:23],   v[172:179], v[56:63]
    v_wmma_f32_16x16x16_f16  v[64:71], v[148:155], v[24:31],   v[64:71]
    v_wmma_f32_16x16x16_f16  v[72:79], v[148:155], v[156:163], v[72:79]
    v_wmma_f32_16x16x16_f16  v[80:87], v[148:155], v[164:171], v[80:87]
    v_wmma_f32_16x16x16_f16  v[88:95], v[148:155], v[172:179], v[88:95]
            .endif
        .else
            .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:23],   v[156:163], v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[148:155], v[24:31],   v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[148:155], v[156:163], v[56:63]
            .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:23],   v[24:31],   v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:23],   v[156:163], v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[148:155], v[24:31],   v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[148:155], v[156:163], v[56:63]
            .endif
        .endif
    .else
    ds_load_b128       v[16:19],   v$(_la) offset:$(_boff)
    ds_load_b128       v[20:23],   v$(_la) offset:$(_boff+1024)
    ds_load_b128       v[24:27],   v$(_lb) offset:$(_boff)
    ds_load_b128       v[28:31],   v$(_lb) offset:$(_boff+1024)
        .if MM4_TILE == 0
    ds_load_b128       v[100:103], v$(_lb) offset:$(_boff+2048)
    ds_load_b128       v[104:107], v$(_lb) offset:$(_boff+3072)
        .endif
    ARCH_WAIT_DS       0
        .if MM4_TILE == 0
            .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:19], v[24:27],   v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:19], v[28:31],   v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[16:19], v[100:103], v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[16:19], v[104:107], v[56:63]
    v_wmma_f32_16x16x16_bf16 v[64:71], v[20:23], v[24:27],   v[64:71]
    v_wmma_f32_16x16x16_bf16 v[72:79], v[20:23], v[28:31],   v[72:79]
    v_wmma_f32_16x16x16_bf16 v[80:87], v[20:23], v[100:103], v[80:87]
    v_wmma_f32_16x16x16_bf16 v[88:95], v[20:23], v[104:107], v[88:95]
            .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:19], v[24:27],   v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:19], v[28:31],   v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[16:19], v[100:103], v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[16:19], v[104:107], v[56:63]
    v_wmma_f32_16x16x16_f16  v[64:71], v[20:23], v[24:27],   v[64:71]
    v_wmma_f32_16x16x16_f16  v[72:79], v[20:23], v[28:31],   v[72:79]
    v_wmma_f32_16x16x16_f16  v[80:87], v[20:23], v[100:103], v[80:87]
    v_wmma_f32_16x16x16_f16  v[88:95], v[20:23], v[104:107], v[88:95]
            .endif
        .else
            .if \is_bf16
    v_wmma_f32_16x16x16_bf16 v[32:39], v[16:19], v[24:27],   v[32:39]
    v_wmma_f32_16x16x16_bf16 v[40:47], v[16:19], v[28:31],   v[40:47]
    v_wmma_f32_16x16x16_bf16 v[48:55], v[20:23], v[24:27],   v[48:55]
    v_wmma_f32_16x16x16_bf16 v[56:63], v[20:23], v[28:31],   v[56:63]
            .else
    v_wmma_f32_16x16x16_f16  v[32:39], v[16:19], v[24:27],   v[32:39]
    v_wmma_f32_16x16x16_f16  v[40:47], v[16:19], v[28:31],   v[40:47]
    v_wmma_f32_16x16x16_f16  v[48:55], v[20:23], v[24:27],   v[48:55]
    v_wmma_f32_16x16x16_f16  v[56:63], v[20:23], v[28:31],   v[56:63]
            .endif
        .endif
    .endif
    .endr
.endm

; Epilogue shared by all 3 tile geometries (lg: 4 col groups, 128x64 & 64x128: 2 col groups).
.macro MM4_EPILOGUE
epilogue:
    ARCH_WMMA_ACC_SHUFFLE 32, $(MM4_TILE == 0 ? 8 : 4)
    v_and_b32          v1, 15, v0          ; lane_n (0..15)
    v_lshrrev_b32      v2, 4, v0
    v_and_b32          v2, 1, v2
    v_lshlrev_b32      v2, 3, v2           ; lane_m0 (0 or 8)

    v_add_nc_u32       v3, s7, v1          ; local_n0
    v_add_nc_u32       v4, s6, v2          ; local_m0
    v_add_nc_u32       v5, s5, v3          ; global_n0
    v_add_nc_u32       v6, s4, v4          ; global_m0
    v_lshlrev_b32      v8, 2, v4           ; local_m0 * 4

    ARCH_S_ADD_U32       s8, s4, s6
    ARCH_S_ADD_U32       s8, s8, 32
    s_cmp_ge_u32       s30, s8
    s_cbranch_scc0     epilogue_edge

    ARCH_S_ADD_U32       s8, s5, s7
    .if MM4_TILE == 0
    ARCH_S_ADD_U32       s8, s8, 64
    .else
    ARCH_S_ADD_U32       s8, s8, 32
    .endif
    s_cmp_ge_u32       s31, s8
    s_cbranch_scc0     epilogue_edge

    .set _nc, (MM4_TILE == 0 ? 4 : 2)
    .set _m1, (MM4_TILE == 0 ? 64 : 48)
    .for _c, 0, _nc
        .if _c > 0
    v_add_nc_u32       v3, 16, v3
        .endif
    v_mul_lo_u32       v7, v3, s27
    v_add_nc_u32       v7, v7, v8
    global_store_b128  v7, v[$(32+_c*8):$(35+_c*8)], s[20:21] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(36+_c*8):$(39+_c*8)], s[20:21] offset:16 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(_m1+_c*8):$(_m1+3+_c*8)], s[20:21] offset:64 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(_m1+4+_c*8):$(_m1+7+_c*8)], s[20:21] offset:80 $(ARCH_SCOPE_CU)
    .endr
    ARCH_WAIT_STORE    0
    s_endpgm

epilogue_edge:
    s_mov_b32          s12, 0
edge_col_loop:
    v_cmp_gt_u32       vcc_lo, s31, v5
    s_and_saveexec_b32 s8, vcc_lo
    s_cbranch_execz    edge_col_next

    v_mul_lo_u32       v7, v3, s27
    v_add_nc_u32       v7, v7, v8

    .if MM4_TILE == 0
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     sel_c0
    s_cmp_eq_u32       s12, 1
    s_cbranch_scc1     sel_c1
    s_cmp_eq_u32       s12, 2
    s_cbranch_scc1     sel_c2
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(56+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(88+_r)
        .endr
    s_branch           edge_do_store
sel_c0:
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(32+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(64+_r)
        .endr
    s_branch           edge_do_store
sel_c1:
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(40+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(72+_r)
        .endr
    s_branch           edge_do_store
sel_c2:
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(48+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(80+_r)
        .endr
    .else
    s_cmp_eq_u32       s12, 0
    s_cbranch_scc1     sel_c0
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(40+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(56+_r)
        .endr
    s_branch           edge_do_store
sel_c0:
        .for _r, 0, 8
    v_mov_b32          v$(16+_r), v$(32+_r)
        .endr
        .for _r, 0, 8
    v_mov_b32          v$(24+_r), v$(48+_r)
        .endr
    .endif

edge_do_store:
    .for _i, 0, 8
        .if _i == 0
    v_cmp_gt_u32       vcc_lo, s30, v6
        .else
    v_add_nc_u32       v9, $(_i), v6
    v_cmp_gt_u32       vcc_lo, s30, v9
        .endif
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(16+_i), s[20:21] offset:$(_i*4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
    .endr
    .for _i, 0, 8
    v_add_nc_u32       v9, $(16+_i), v6
    v_cmp_gt_u32       vcc_lo, s30, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(24+_i), s[20:21] offset:$(64+_i*4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
    .endr

edge_col_next:
    s_mov_b32          exec_lo, s8
    v_add_nc_u32       v3, 16, v3
    v_add_nc_u32       v5, 16, v5
    ARCH_S_ADD_U32       s12, s12, 1
    s_cmp_lt_u32       s12, $(_nc)
    s_cbranch_scc1     edge_col_loop

    ARCH_WAIT_STORE    0
    s_endpgm
.endm
