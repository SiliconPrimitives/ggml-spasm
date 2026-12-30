; Shared RDNA 4 (gfx1201) & RDNA 3.5 (gfx1150) Expert-Grouped 64x64x32 INT8 WMMA
; MUL_MAT_ID IQ* x Q8_1 -> F32 with:
;   - Coalesced 8-lanes/row K=256 superblock staging in LDS (4 rows/Wave32, 1 WAIT_LOAD/superblock)
;   - Global GL2-cached IQ LUTs (ARCH_TH_LOAD_HT)
;   - Dynamic n_cols wave-skip & N-half-skip (zero wasted B loads or WMMA on sparse MoE tiles)
;   - Zero i8->bf16 dequant overhead (native v_wmma_i32_16x16x16_i8)
; 4 Wave32s/WG (wg_x = 128), 2x2 waves (each 32x32 = 4 accumulators).
; Launch: grid = (((M + 63) / 64) * 128, max_tiles, 1), wg = (128, 1, 1)

.ifndef IQ_BLK_BYTES
    .error "mul_mat_id_iq_q8_1_wmma64.inc: caller must define IQ_BLK_BYTES"
.endif
.ifndef IQ_SCALE_K16
    .error "mul_mat_id_iq_q8_1_wmma64.inc: caller must define IQ_SCALE_K16"
.endif
.ifndef IQ_IS_IQ1_M
.equ IQ_IS_IQ1_M, 0
.endif

; LDS map:
;   A[0..2560), B[2560..5120), A_scale[5120..5632), B_scale[5632..5888),
;   SB_stage[5888 .. 5888 + 64 * IQ_SB_STRIDE)
.equ IQ_LDS_B,      2560
.equ IQ_LDS_AS,     5120
.equ IQ_LDS_BS,     5632
.equ IQ_LDS_SB,     5888
.equ IQ_SB_STRIDE,  (((IQ_BLK_BYTES + 7) / 8) * 8)
.equ IQ_LDS_TOTAL,  (IQ_LDS_SB + 64 * IQ_SB_STRIDE)

; Persistent VGPRs above 32 accumulators (v[32:63])
.equ V_BASE,        64
.equ V_AHALF,       (V_BASE + 0)
.equ V_LDS_A_WR,    (V_BASE + 1)
.equ V_LDS_AS_WR,   (V_BASE + 2)
.equ V_B_QS_OFF,    (V_BASE + 3)
.equ V_B_DS_OFF,    (V_BASE + 4)
.equ V_LDS_B_WR,    (V_BASE + 5)
.equ V_LDS_BS_WR,   (V_BASE + 6)
.equ V_LDS_A_RD,    (V_BASE + 7)
.equ V_LDS_B_RD,    (V_BASE + 8)
.equ V_LDS_AS_RD,   (V_BASE + 9)
.equ V_LDS_BS_RD,   (V_BASE + 10)
.equ V_A_D,         (V_BASE + 11)
.equ V_LANE,        (V_BASE + 12)
.equ V_SB_ROW0,     (V_BASE + 13)
.equ V_SB_ROW1,     (V_BASE + 14)
.equ V_SB_ROW2,     (V_BASE + 15)
.equ V_SB_ROW3,     (V_BASE + 16)
.equ V_SB_SUB,      (V_BASE + 17)
.equ V_LDS_SB_WR,   (V_BASE + 18)
.equ V_LDS_SB_RD,   (V_BASE + 19)
.equ V_R35_DB,      (V_BASE + 20)
.equ V_R35_TMP,     (V_BASE + 21)

.include "arch/ops.inc"
.wg_dims 2
.lds $(IQ_LDS_TOTAL)

.macro IQ_ISSUE_B_LOADS
    s_cmp_gt_u32       s37, s51
    s_cbranch_scc0     skip_b_load
    global_load_b128   v[4:7], v$(V_B_QS_OFF), s[18:19] offset:0 $(ARCH_SCOPE_CU)
    global_load_b32    v8,     v$(V_B_DS_OFF), s[20:21] offset:0 $(ARCH_SCOPE_CU)
skip_b_load:
.endm

.macro IQ_SCALE_FMA acc_base, db_reg, tmp_reg=v14
.for _k, 0, 8
    v_cvt_f32_i32      v$(24 + _k), v$(24 + _k)
    v_mul_f32          \tmp_reg, v$(16 + _k), \db_reg
    v_fma_f32          v$(\acc_base + _k), v$(24 + _k), \tmp_reg, v$(\acc_base + _k)
.endr
.endm

    ; Load 80-byte kernarg (s[16:35])
    s_load_b512        s[16:31], s[0:1], 0x0  $(ARCH_SCOPE_CU)
    s_load_b128        s[32:35], s[0:1], 0x40 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    ; Tile metadata at ptr_tiles + (wgid_y << 9) (512 bytes/tile)
    ARCH_WGID_Y        s8
    s_lshl_b32         s8, s8, 9
    ARCH_S_ADD_U32     s24, s24, s8
    ARCH_S_ADDC_U32    s25, s25, 0
    s_load_b64         s[36:37], s[24:25], 0x0 $(ARCH_SCOPE_CU)
    ARCH_WAIT_KM       0

    s_cmp_eq_i32       s36, -1
    s_cbranch_scc1     done
    s_cmp_eq_u32       s37, 0
    s_cbranch_scc1     done

    ; Wave & lane geometry
    s_lshl_b32         s38, $(ARCH_WGID_X), 6       ; row0 = wgid_x * 64
    v_and_b32          v$(V_LANE), 31, v0           ; lane (0..31)
    v_and_b32          v1, 15, v$(V_LANE)           ; r16 (0..15)
    v_lshrrev_b32      v2, 4, v$(V_LANE)            ; k_half (0..1)
    v_lshrrev_b32      v3, 5, v0
    v_readfirstlane_b32 s10, v3                     ; wid (0..3)
    s_and_b32          s39, s10, 1
    s_lshl_b32         s39, s39, 5                  ; wx_m = (wid & 1) * 32
    s_lshr_b32         s40, s10, 1
    s_lshl_b32         s40, s40, 5                  ; wy_n = (wid >> 1) * 32
    s_lshl_b32         s51, s10, 4                  ; b_col0 = wid * 16 (0, 16, 32, 48)
    ARCH_S_ADD_U32     s52, s40, 16                 ; wy_n + 16 (16 or 48)
.for _r, 32, 64
    v_mov_b32          v$(_r), 0
.endr

    s_cmp_eq_i32       s36, -2
    s_cbranch_scc1     epilogue

    ; Advance ptr_a by expert_id * nb02 + row0 * nb01 (64-bit)
    v_mov_b32          v3, s36
    v_mul_lo_u32       v4, v3, s31
    v_mul_hi_u32       v5, v3, s31
    v_readfirstlane_b32 s8, v4
    v_readfirstlane_b32 s9, v5
    ARCH_S_ADD_U32     s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9
    v_mov_b32          v3, s38
    v_mul_lo_u32       v4, v3, s30
    v_mul_hi_u32       v5, v3, s30
    v_readfirstlane_b32 s8, v4
    v_readfirstlane_b32 s9, v5
    ARCH_S_ADD_U32     s16, s16, s8
    ARCH_S_ADDC_U32    s17, s17, s9

    ; WMMA LDS read addresses
    v_add_nc_u32       v3, s39, v1                  ; wx_m + r16
    v_mul_lo_u32       v$(V_LDS_A_RD), v3, 40
.if !ARCH_IS_RDNA35
    v_lshlrev_b32      v4, 3, v2                    ; k_half * 8
    v_add_nc_u32       v$(V_LDS_A_RD), v$(V_LDS_A_RD), v4
.endif
    v_add_nc_u32       v3, s40, v1                  ; wy_n + r16
    v_mul_lo_u32       v$(V_LDS_B_RD), v3, 40
.if !ARCH_IS_RDNA35
    v_add_nc_u32       v$(V_LDS_B_RD), v$(V_LDS_B_RD), v4
.endif
    v_add_nc_u32       v$(V_LDS_B_RD), $(IQ_LDS_B), v$(V_LDS_B_RD)
    v_lshlrev_b32      v$(V_LDS_BS_RD), 2, v3
    v_add_nc_u32       v$(V_LDS_BS_RD), $(IQ_LDS_BS), v$(V_LDS_BS_RD)
.if ARCH_IS_RDNA35
    v_add_nc_u32       v3, s39, v2                  ; wx_m + k_half
.else
    v_lshlrev_b32      v3, 3, v2
    v_add_nc_u32       v3, s39, v3                  ; wx_m + k_half * 8
.endif
    v_lshlrev_b32      v$(V_LDS_AS_RD), 2, v3
    v_add_nc_u32       v$(V_LDS_AS_RD), $(IQ_LDS_AS), v$(V_LDS_AS_RD)

    ; A & B cooperative tile loader addresses (2 threads/row for decode & B load)
    v_lshrrev_b32      v3, 1, v0                    ; row_or_col (0..63)
    v_and_b32          v$(V_AHALF), 1, v0           ; half (0..1)
    v_mul_lo_u32       v$(V_LDS_A_WR), v3, 40
    v_lshlrev_b32      v4, 4, v$(V_AHALF)           ; half * 16
    v_add_nc_u32       v$(V_LDS_A_WR), v$(V_LDS_A_WR), v4
    v_add_nc_u32       v$(V_LDS_B_WR), $(IQ_LDS_B), v$(V_LDS_A_WR)
    v_lshlrev_b32      v$(V_LDS_AS_WR), 2, v3
    v_add_nc_u32       v$(V_LDS_BS_WR), $(IQ_LDS_BS), v$(V_LDS_AS_WR)
.if IQ_SCALE_K16
    v_lshlrev_b32      v5, 8, v$(V_AHALF)           ; half * 256
    v_add_nc_u32       v$(V_LDS_AS_WR), v$(V_LDS_AS_WR), v5
.endif
    v_add_nc_u32       v$(V_LDS_AS_WR), $(IQ_LDS_AS), v$(V_LDS_AS_WR)

    ; LDS superblock staging addresses:
    ;   Read  (2 lanes/row): IQ_LDS_SB + (tid >> 1) * IQ_SB_STRIDE
    ;   Write (8 lanes/row, 16 rows/step x 4 steps): IQ_LDS_SB + (tid >> 3) * IQ_SB_STRIDE + (tid & 7) * 8
    v_mul_lo_u32       v$(V_LDS_SB_RD), v3, $(IQ_SB_STRIDE)
    v_add_nc_u32       v$(V_LDS_SB_RD), $(IQ_LDS_SB), v$(V_LDS_SB_RD)
    v_and_b32          v$(V_SB_SUB), 7, v0          ; sub (0..7)
    v_lshrrev_b32      v6, 3, v0                    ; row_in_step (0..15)
    v_mul_lo_u32       v$(V_LDS_SB_WR), v6, $(IQ_SB_STRIDE)
    v_lshlrev_b32      v7, 3, v$(V_SB_SUB)          ; sub * 8
    v_add_nc_u32       v$(V_LDS_SB_WR), v$(V_LDS_SB_WR), v7
    v_add_nc_u32       v$(V_LDS_SB_WR), $(IQ_LDS_SB), v$(V_LDS_SB_WR)

    ; Precompute 4 clamped A row byte offsets for coalesced superblock loads (steps 0..3)
    ARCH_S_SUB_U32     s8, s29, 1
    ARCH_S_SUB_U32     s8, s8, s38                  ; max_local_row = M - 1 - row0
.for _st, 0, 4
    .if _st == 0
        v_mov_b32      v7, v6
    .else
        v_add_nc_u32   v7, $(_st * 16), v6
    .endif
    v_cmp_gt_u32       vcc_lo, s8, v7
    v_cndmask_b32      v7, s8, v7, vcc_lo
    v_mul_lo_u32       v$(V_SB_ROW0 + _st), v7, s30
.endr

    ; B Q8_1 offsets (skip completely for waves with b_col0 >= n_cols!)
    s_cmp_gt_u32       s37, s51
    s_cbranch_scc0     b_init_done
    ARCH_S_SUB_U32     s8, s37, 1                   ; n_cols - 1
    v_min_u32          v5, s8, v3                   ; clamped_b_col
    v_lshlrev_b32      v5, 2, v5
    global_load_b32    v6, v5, s[24:25] offset:8 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_lshrrev_b32      v7, 16, v6                   ; tok
    v_and_b32          v6, 0xffff, v6               ; slot
    v_mul_lo_u32       v7, v7, s34                  ; tok * b_ne1
    s_cmp_gt_u32       s34, 1
    s_cbranch_scc0     b_no_slot
    v_add_nc_u32       v7, v7, v6                   ; col_idx = tok * b_ne1 + slot
b_no_slot:
    s_lshl_b32         s35, s28, 5                  ; k_bytes = k_blks * 32
    v_mul_lo_u32       v$(V_B_QS_OFF), v7, s35
    v_add_nc_u32       v$(V_B_QS_OFF), v$(V_B_QS_OFF), v4
    s_lshl_b32         s8, s28, 3                   ; ds_stride = k_blks * 8
    v_mul_lo_u32       v$(V_B_DS_OFF), v7, s8
b_init_done:

.if IQ_IS_IQ1_M
    s_mov_b32          s41, 0xf8f8f8f8
    s_mov_b32          s42, 0x01010101
    s_mov_b32          s43, 0x80808080
.else
    s_mov_b32          s41, 0x00204081
    s_mov_b32          s42, 0x01010101
    s_mov_b32          s43, 0xff
.endif
.ifdef IQ_SCALE_HEX
    s_mov_b32          s44, 0x$(IQ_SCALE_HEX:x)
.endif

    s_lshr_b32         s45, s28, 3                  ; n_sb = K / 256
sb_loop:
    ; Coalesced 8-lanes/row K=256 superblock load into LDS_SB (all 64 rows, 1 WAIT_LOAD!)
    v_lshlrev_b32      v28, 3, v$(V_SB_SUB)         ; sub * 8
.for _st, 0, 4
    v_add_nc_u32       v$(24 + _st), v$(V_SB_ROW0 + _st), v28
.endr

.if IQ_IS_IQ1_M
    ; IQ1_M (56 B): 7 x b64 at offset 0 -> LDS 0..55
    v_cmp_gt_u32       vcc_lo, 7, v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    global_load_b64    v[$(_st * 2):$(_st * 2 + 1)], v$(24 + _st), s[16:17] offset:0 $(ARCH_SCOPE_CU)
.endr
    ARCH_WAIT_LOAD     0
.for _st, 0, 4
    ds_store_b64       v$(V_LDS_SB_WR), v[$(_st * 2):$(_st * 2 + 1)] offset:$(_st * 16 * IQ_SB_STRIDE)
.endr
    s_mov_b32          exec_lo, s8
.else
    ; Non-IQ1_M (66/74/82/98/110 B): payload [2..IQ_BLK_BYTES-1] -> LDS [0..], d [0..1] -> LDS [IQ_BLK_BYTES-2]
    .equ _N_TAIL_B64,  ((IQ_BLK_BYTES - 66) / 8)
    .equ _HAS_TAIL32,  (((IQ_BLK_BYTES - 66) % 8) >= 4)
    .equ _D_LANE,      (_N_TAIL_B64 + _HAS_TAIL32)
    .equ _D_LDS_ADD,   (_HAS_TAIL32 ? 60 : 64)

    ; Pass 1: bytes [2..65] (all 8 lanes)
.for _st, 0, 4
    global_load_b64    v[$(_st * 2):$(_st * 2 + 1)], v$(24 + _st), s[16:17] offset:2 $(ARCH_SCOPE_CU)
.endr
    ; Pass 2: tail b64s at [66 .. 66 + _N_TAIL_B64*8 - 1]
.if _N_TAIL_B64 > 0
    v_cmp_gt_u32       vcc_lo, $(_N_TAIL_B64), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    global_load_b64    v[$(8 + _st * 2):$(9 + _st * 2)], v$(24 + _st), s[16:17] offset:66 $(ARCH_SCOPE_CU)
.endr
    s_mov_b32          exec_lo, s8
.endif
    ; Pass 2b: tail b32 (IQ3_S scales[4] at offset 106 -> LDS 104, lane sub == _N_TAIL_B64)
.if _HAS_TAIL32
    v_cmp_eq_u32       vcc_lo, $(_N_TAIL_B64), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    global_load_b32    v$(20 + _st), v$(V_SB_ROW0 + _st), s[16:17] offset:$(66 + _N_TAIL_B64 * 8) $(ARCH_SCOPE_CU)
.endr
    s_mov_b32          exec_lo, s8
.endif
    ; Pass 3: fp16 d at offset 0 -> LDS [IQ_BLK_BYTES - 2], lane sub == _D_LANE
    v_cmp_eq_u32       vcc_lo, $(_D_LANE), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    global_load_u16    v$(16 + _st), v$(V_SB_ROW0 + _st), s[16:17] offset:0 $(ARCH_SCOPE_CU)
.endr
    s_mov_b32          exec_lo, s8

    ; Single wait for all 64 rows of this K=256 superblock
    ARCH_WAIT_LOAD     0

    ; Store Pass 1 into LDS_SB
.for _st, 0, 4
    ds_store_b64       v$(V_LDS_SB_WR), v[$(_st * 2):$(_st * 2 + 1)] offset:$(_st * 16 * IQ_SB_STRIDE)
.endr
.if _N_TAIL_B64 > 0
    v_cmp_gt_u32       vcc_lo, $(_N_TAIL_B64), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    ds_store_b64       v$(V_LDS_SB_WR), v[$(8 + _st * 2):$(9 + _st * 2)] offset:$(_st * 16 * IQ_SB_STRIDE + 64)
.endr
    s_mov_b32          exec_lo, s8
.endif
.if _HAS_TAIL32
    v_cmp_eq_u32       vcc_lo, $(_N_TAIL_B64), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    ds_store_b32       v$(V_LDS_SB_WR), v$(20 + _st) offset:$(_st * 16 * IQ_SB_STRIDE + 64)
.endr
    s_mov_b32          exec_lo, s8
.endif
    v_cmp_eq_u32       vcc_lo, $(_D_LANE), v$(V_SB_SUB)
    s_and_saveexec_b32 s8, vcc_lo
.for _st, 0, 4
    ds_store_b16       v$(V_LDS_SB_WR), v$(16 + _st) offset:$(_st * 16 * IQ_SB_STRIDE + _D_LDS_ADD)
.endr
    s_mov_b32          exec_lo, s8
.endif

    ARCH_WAIT_DS       0
    ARCH_BARRIER

    ; Load per-row fp16 superblock scale d from LDS_SB
.if IQ_IS_IQ1_M
    ds_load_b64        v[16:17], v$(V_LDS_SB_RD) offset:48
    ARCH_WAIT_DS       0
    v_bfe_u32          v$(V_A_D), v16, 12, 4
    v_lshrrev_b32      v2, 24, v16
    v_and_b32          v2, 0x00f0, v2
    v_or_b32           v$(V_A_D), v$(V_A_D), v2
    v_lshrrev_b32      v2, 4, v17
    v_and_b32          v2, 0x0f00, v2
    v_or_b32           v$(V_A_D), v$(V_A_D), v2
    v_lshrrev_b32      v2, 16, v17
    v_and_b32          v2, 0xf000, v2
    v_or_b32           v$(V_A_D), v$(V_A_D), v2
    v_cvt_f32_f16      v$(V_A_D), v$(V_A_D)
    v_mul_f32          v$(V_A_D), s44, v$(V_A_D)
.else
    ds_load_u16        v$(V_A_D), v$(V_LDS_SB_RD) offset:$(IQ_BLK_BYTES - 2)
    ARCH_WAIT_DS       0
    v_cvt_f32_f16      v$(V_A_D), v$(V_A_D)
.ifdef IQ_SCALE_HEX
    v_mul_f32          v$(V_A_D), s44, v$(V_A_D)
.endif
.endif

    s_mov_b32          s46, 0                       ; ib = 0..7
ib_loop:
    iq64_subblock

    ds_store_b128      v$(V_LDS_A_WR), v[20:23] offset:0
    ds_store_b32       v$(V_LDS_AS_WR), v9      offset:0
    s_cmp_gt_u32       s37, s51
    s_cbranch_scc0     skip_b_store
    ds_store_b128      v$(V_LDS_B_WR), v[4:7] offset:0
    ds_store_b32       v$(V_LDS_BS_WR), v8    offset:0
skip_b_store:
    ARCH_WAIT_DS       0
    ARCH_BARRIER

    ; Dynamic wave-skip: skip WMMA completely if wy_n >= n_cols (Waves 2 & 3 when n_cols <= 32)
    s_cmp_gt_u32       s37, s40
    s_cbranch_scc0     wmma_done

    ; 2x{1|2} INT8 WMMA step (32M x {16|32}N x 32K per active wave)
.if ARCH_IS_RDNA35
    .for _mi, 0, 2
        ds_load_b128   v[0:3], v$(V_LDS_A_RD) offset:$(_mi * 640)
        ds_load_b128   v[4:7], v$(V_LDS_A_RD) offset:$(_mi * 640 + 16)
        ; ni = 0 (cols wy_n + 0..15)
        ds_load_b128   v[8:11],  v$(V_LDS_B_RD) offset:0
        ds_load_b128   v[12:15], v$(V_LDS_B_RD) offset:16
        ds_load_b32    v$(V_R35_DB), v$(V_LDS_BS_RD) offset:0
        .for _k, 0, 8
            ds_load_b32 v$(16 + _k), v$(V_LDS_AS_RD) offset:$(_mi * 64 + _k * 8)
        .endr
        ARCH_WAIT_DS   0
        .if IQ_SCALE_K16
            v_wmma_i32_16x16x16_i8 v[24:31], v[0:3], v[8:11], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
            .for _k, 0, 8
                ds_load_b32 v$(16 + _k), v$(V_LDS_AS_RD) offset:$(256 + _mi * 64 + _k * 8)
            .endr
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[4:7], v[12:15], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
        .else
            v_wmma_i32_16x16x16_i8 v[24:31], v[0:3], v[8:11], 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[4:7], v[12:15], v[24:31]
            IQ_SCALE_FMA $(32 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
        .endif
        ; ni = 1 (cols wy_n + 16..31) — skip if n_cols <= wy_n + 16
        s_cmp_gt_u32   s37, s52
        s_cbranch_scc0 r35_skip_ni1_$(_mi)
        ds_load_b128   v[8:11],  v$(V_LDS_B_RD) offset:640
        ds_load_b128   v[12:15], v$(V_LDS_B_RD) offset:656
        ds_load_b32    v$(V_R35_DB), v$(V_LDS_BS_RD) offset:64
        .if IQ_SCALE_K16
            .for _k, 0, 8
                ds_load_b32 v$(16 + _k), v$(V_LDS_AS_RD) offset:$(_mi * 64 + _k * 8)
            .endr
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[0:3], v[8:11], 0
            IQ_SCALE_FMA $(48 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
            .for _k, 0, 8
                ds_load_b32 v$(16 + _k), v$(V_LDS_AS_RD) offset:$(256 + _mi * 64 + _k * 8)
            .endr
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[4:7], v[12:15], 0
            IQ_SCALE_FMA $(48 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
        .else
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[0:3], v[8:11], 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[4:7], v[12:15], v[24:31]
            IQ_SCALE_FMA $(48 + _mi * 8), v$(V_R35_DB), v$(V_R35_TMP)
        .endif
r35_skip_ni1_$(_mi):
    .endr
.else
    ; RDNA 4 (gfx1201): fast split between n_cols <= wy_n + 16 (1 N-half) vs full 2 N-halves
    ds_load_b64        v[0:1], v$(V_LDS_B_RD) offset:0
    ds_load_b64        v[2:3], v$(V_LDS_B_RD) offset:16
    ds_load_b32        v8,     v$(V_LDS_BS_RD) offset:0
    s_cmp_gt_u32       s37, s52
    s_cbranch_scc0     r4_wmma_half

    ; Full 2x2 WMMA (ni=0 and ni=1)
    ds_load_b64        v[4:5], v$(V_LDS_B_RD) offset:640
    ds_load_b64        v[6:7], v$(V_LDS_B_RD) offset:656
    ds_load_b32        v9,     v$(V_LDS_BS_RD) offset:64
    .for _mi, 0, 2
        ds_load_b64    v[10:11], v$(V_LDS_A_RD) offset:$(_mi * 640)
        ds_load_b64    v[12:13], v$(V_LDS_A_RD) offset:$(_mi * 640 + 16)
        ds_load_b128   v[16:19], v$(V_LDS_AS_RD) offset:$(_mi * 64)
        ds_load_b128   v[20:23], v$(V_LDS_AS_RD) offset:$(_mi * 64 + 16)
        ARCH_WAIT_DS   0
        .if IQ_SCALE_K16
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[0:1], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v8
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[4:5], 0
            IQ_SCALE_FMA $(48 + _mi * 8), v9
            ds_load_b128 v[16:19], v$(V_LDS_AS_RD) offset:$(256 + _mi * 64)
            ds_load_b128 v[20:23], v$(V_LDS_AS_RD) offset:$(256 + _mi * 64 + 16)
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[2:3], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v8
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[6:7], 0
            IQ_SCALE_FMA $(48 + _mi * 8), v9
        .else
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[0:1], 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[2:3], v[24:31]
            IQ_SCALE_FMA $(32 + _mi * 8), v8
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[4:5], 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[6:7], v[24:31]
            IQ_SCALE_FMA $(48 + _mi * 8), v9
        .endif
    .endr
    s_branch           wmma_done

r4_wmma_half:
    ; Sparse 2x1 WMMA (ni=0 only: <=16 active columns in this wave!)
    .for _mi, 0, 2
        ds_load_b64    v[10:11], v$(V_LDS_A_RD) offset:$(_mi * 640)
        ds_load_b64    v[12:13], v$(V_LDS_A_RD) offset:$(_mi * 640 + 16)
        ds_load_b128   v[16:19], v$(V_LDS_AS_RD) offset:$(_mi * 64)
        ds_load_b128   v[20:23], v$(V_LDS_AS_RD) offset:$(_mi * 64 + 16)
        ARCH_WAIT_DS   0
        .if IQ_SCALE_K16
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[0:1], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v8
            ds_load_b128 v[16:19], v$(V_LDS_AS_RD) offset:$(256 + _mi * 64)
            ds_load_b128 v[20:23], v$(V_LDS_AS_RD) offset:$(256 + _mi * 64 + 16)
            ARCH_WAIT_DS 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[2:3], 0
            IQ_SCALE_FMA $(32 + _mi * 8), v8
        .else
            v_wmma_i32_16x16x16_i8 v[24:31], v[10:11], v[0:1], 0
            v_wmma_i32_16x16x16_i8 v[24:31], v[12:13], v[2:3], v[24:31]
            IQ_SCALE_FMA $(32 + _mi * 8), v8
        .endif
    .endr
.endif

wmma_done:
    ARCH_BARRIER
    ARCH_S_ADD_U32     s18, s18, 32                 ; ptr_qs += 32
    ARCH_S_ADDC_U32    s19, s19, 0
    ARCH_S_ADD_U32     s20, s20, 8                  ; ptr_ds += 8
    ARCH_S_ADDC_U32    s21, s21, 0
    ARCH_S_ADD_U32     s46, s46, 1
    s_cmp_lt_u32       s46, 8
    s_cbranch_scc1     ib_loop

    ARCH_S_ADD_U32     s16, s16, IQ_BLK_BYTES
    ARCH_S_ADDC_U32    s17, s17, 0
    ARCH_S_SUB_U32     s45, s45, 1
    s_cmp_gt_u32       s45, 0
    s_cbranch_scc1     sb_loop

epilogue:
    s_cmp_gt_u32       s37, s40
    s_cbranch_scc0     done

    v_mov_b32          v0, v$(V_LANE)
    ARCH_WMMA_ACC_SHUFFLE 32, 4

    v_and_b32          v1, 15, v$(V_LANE)           ; r16 (0..15)
    v_lshrrev_b32      v2, 4, v$(V_LANE)            ; k_half (0..1)
    v_lshlrev_b32      v3, 3, v2                    ; lane_m0 (0 or 8)
    v_add_nc_u32       v3, s39, v3                  ; local_m0 = wx_m + lane_m0
    v_add_nc_u32       v5, s38, v3                  ; global_m0 = row0 + local_m0
    v_lshlrev_b32      v8, 2, v5                    ; global_m0 * 4

    ARCH_S_ADD_U32     s8, s38, s39
    ARCH_S_ADD_U32     s8, s8, 32
    s_cmp_ge_u32       s29, s8
    s_cbranch_scc0     epilogue_edge

.for _ni, 0, 2
    v_add_nc_u32       v4, s40, v1
.if _ni == 1
    v_add_nc_u32       v4, 16, v4
.endif
    v_cmp_gt_u32       vcc_lo, s37, v4
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz    epi_ni_skip_$(_ni)
    v_lshlrev_b32      v6, 2, v4
    global_load_b32    v6, v6, s[24:25] offset:8 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_lshrrev_b32      v7, 16, v6
    v_and_b32          v6, 0xffff, v6
    v_mul_lo_u32       v7, v7, s33
    v_mul_lo_u32       v6, v6, s32
    v_add_nc_u32       v7, v7, v6
    v_add_nc_u32       v7, v7, v8
.set _ab, (32 + _ni * 16)
    global_store_b128  v7, v[$(_ab):$(_ab+3)],     s[22:23] offset:0  $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(_ab+4):$(_ab+7)],   s[22:23] offset:16 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(_ab+8):$(_ab+11)],  s[22:23] offset:64 $(ARCH_SCOPE_CU)
    global_store_b128  v7, v[$(_ab+12):$(_ab+15)], s[22:23] offset:80 $(ARCH_SCOPE_CU)
epi_ni_skip_$(_ni):
    s_mov_b32          exec_lo, s10
.endr
    ARCH_WAIT_STORE    0
    s_endpgm

epilogue_edge:
.for _ni, 0, 2
    v_add_nc_u32       v4, s40, v1
.if _ni == 1
    v_add_nc_u32       v4, 16, v4
.endif
    v_cmp_gt_u32       vcc_lo, s37, v4
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz    epi_edge_skip_$(_ni)
    v_lshlrev_b32      v6, 2, v4
    global_load_b32    v6, v6, s[24:25] offset:8 $(ARCH_SCOPE_CU)
    ARCH_WAIT_LOAD     0
    v_lshrrev_b32      v7, 16, v6
    v_and_b32          v6, 0xffff, v6
    v_mul_lo_u32       v7, v7, s33
    v_mul_lo_u32       v6, v6, s32
    v_add_nc_u32       v7, v7, v6
    v_add_nc_u32       v7, v7, v8
.set _ab, (32 + _ni * 16)
.for _i, 0, 16
.set _off, ((_i / 8) * 16 + (_i % 8))
    v_add_nc_u32       v9, _off, v5
    v_cmp_gt_u32       vcc_lo, s29, v9
    s_and_saveexec_b32 s9, vcc_lo
    global_store_b32   v7, v$(_ab + _i), s[22:23] offset:$(_off * 4) $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, s9
.endr
epi_edge_skip_$(_ni):
    s_mov_b32          exec_lo, s10
.endr
    ARCH_WAIT_STORE    0
done:
    s_endpgm
