; Shared RDNA 4 (gfx1201) helpers for recurrent / sequence kernels
; (Gated Delta Net, SSM Scan, RWKV WKV6/WKV7, Inkling Mix, Upscale)

; ptr[lo:hi] += idx_s * stride_s (loads v_idx = idx_s)
.macro PTR64_ADD_MUL ptr_lo, ptr_hi, idx_s, stride_s, vt0, vt1, vt2, st0, st1
    v_mov_b32          \vt0, \idx_s
    v_mul_lo_u32       \vt1, \vt0, \stride_s
    v_mul_hi_u32       \vt2, \vt0, \stride_s
    v_readfirstlane_b32 \st0, \vt1
    v_readfirstlane_b32 \st1, \vt2
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, \st0
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, \st1
.endm

; ptr[lo:hi] += v_idx * stride_s (when v_idx already holds idx_s)
.macro PTR64_ADD_MUL_V ptr_lo, ptr_hi, v_idx, stride_s, vt1, vt2, st0, st1
    v_mul_lo_u32       \vt1, \v_idx, \stride_s
    v_mul_hi_u32       \vt2, \v_idx, \stride_s
    v_readfirstlane_b32 \st0, \vt1
    v_readfirstlane_b32 \st1, \vt2
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, \st0
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, \st1
.endm

; dst[lo:hi] = base[lo:hi] + idx_s * stride_s (32-bit stride)
.macro PTR64_SET_ADD_MUL dst_lo, dst_hi, base_lo, base_hi, idx_s, stride_s, vt0, vt1, vt2
    v_mov_b32          \vt0, \idx_s
    v_mul_lo_u32       \vt1, \vt0, \stride_s
    v_mul_hi_u32       \vt2, \vt0, \stride_s
    v_readfirstlane_b32 \dst_lo, \vt1
    v_readfirstlane_b32 \dst_hi, \vt2
    ARCH_S_ADD_U32       \dst_lo, \base_lo, \dst_lo
    ARCH_S_ADDC_U32    \dst_hi, \base_hi, \dst_hi
.endm

; dst[lo:hi] = base[lo:hi] + idx_s * stride64[lo:hi]
.macro PTR64_SET_ADD_MUL64 dst_lo, dst_hi, base_lo, base_hi, idx_s, str_lo, str_hi, vt0, vt1, vt2, vt3
    v_mov_b32          \vt0, \idx_s
    v_mul_lo_u32       \vt1, \vt0, \str_lo
    v_mul_hi_u32       \vt2, \vt0, \str_lo
    v_mul_lo_u32       \vt3, \vt0, \str_hi
    v_add_nc_u32       \vt2, \vt2, \vt3
    v_readfirstlane_b32 \dst_lo, \vt1
    v_readfirstlane_b32 \dst_hi, \vt2
    ARCH_S_ADD_U32       \dst_lo, \base_lo, \dst_lo
    ARCH_S_ADDC_U32    \dst_hi, \base_hi, \dst_hi
.endm

; ptr[lo:hi] += inc_s (32-bit unsigned increment)
.macro PTR64_ADD_U32 ptr_lo, ptr_hi, inc_s
    ARCH_S_ADD_U32       \ptr_lo, \ptr_lo, \inc_s
    ARCH_S_ADDC_U32    \ptr_hi, \ptr_hi, 0
.endm

; dst_s = src_s % mod_s (branch-on-lt variant)
.macro MOD_LOOP_LT dst_s, src_s, mod_s, lbl_loop, lbl_done
    s_mov_b32          \dst_s, \src_s
\lbl_loop:
    s_cmp_lt_u32       \dst_s, \mod_s
    s_cbranch_scc1     \lbl_done
    ARCH_S_SUB_U32       \dst_s, \dst_s, \mod_s
    s_branch           \lbl_loop
\lbl_done:
.endm

; dst_s = src_s % mod_s (branch-on-ge variant)
.macro MOD_LOOP_GE dst_s, src_s, mod_s, lbl_loop, lbl_done
    s_mov_b32          \dst_s, \src_s
\lbl_loop:
    s_cmp_ge_u32       \dst_s, \mod_s
    s_cbranch_scc0     \lbl_done
    ARCH_S_SUB_U32       \dst_s, \dst_s, \mod_s
    s_branch           \lbl_loop
\lbl_done:
.endm

; Zero `count` consecutive VGPRs starting at v_base (numeric index)
.macro ZERO_VREGS v_base, count
.for _zv_i, 0, \count
    v_mov_b32          v$(\v_base + _zv_i), 0
.endfor
.endm

; Wave32 butterfly sum reduction via DPP16 (row_xmask) + permlanex16
.macro W32_DPP_SUM_PERMLANE v_acc, v_tmp, perm_lo, perm_hi
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc quad_perm:[1,0,3,2]
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc quad_perm:[2,3,0,1]
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc row_xmask:4
    v_add_f32_dpp      \v_acc, \v_acc, \v_acc row_xmask:8
    v_permlanex16_b32  \v_tmp, \v_acc, \perm_lo, \perm_hi
    v_add_f32          \v_acc, \v_acc, \v_tmp
.endm

; Wave32 butterfly sum reduction via ds_swizzle_b32 (5 steps)
.macro W32_SWIZZLE_SUM v_acc, v_tmp
    ds_swizzle_b32     \v_tmp, \v_acc offset:0x401f
    ARCH_WAIT_DS       0
    v_add_f32          \v_acc, \v_acc, \v_tmp
    ds_swizzle_b32     \v_tmp, \v_acc offset:0x201f
    ARCH_WAIT_DS       0
    v_add_f32          \v_acc, \v_acc, \v_tmp
    ds_swizzle_b32     \v_tmp, \v_acc offset:0x101f
    ARCH_WAIT_DS       0
    v_add_f32          \v_acc, \v_acc, \v_tmp
    ds_swizzle_b32     \v_tmp, \v_acc offset:0x081f
    ARCH_WAIT_DS       0
    v_add_f32          \v_acc, \v_acc, \v_tmp
    ds_swizzle_b32     \v_tmp, \v_acc offset:0x041f
    ARCH_WAIT_DS       0
    v_add_f32          \v_acc, \v_acc, \v_tmp
.endm

; Load up to 8 strided Wave32 chunks (max 256 floats) into v[v_base..v_base+7]
.macro CHUNK8_LOAD_B32 v_base, len_s, ptr_lo, ptr_hi, exec_s, v_idx, v_off, lbl_done
    v_cmp_gt_u32       vcc_lo, \len_s, v0
    s_and_saveexec_b32 \exec_s, vcc_lo
    v_lshlrev_b32      \v_off, 2, v0
    global_load_b32    v$(\v_base), \v_off, s[\ptr_lo:\ptr_hi] $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, \exec_s
.for _c, 1, 8
    s_cmp_gt_u32       \len_s, $(_c * 32)
    s_cbranch_scc0     \lbl_done
    v_add_nc_u32       \v_idx, $(_c * 32), v0
    v_cmp_gt_u32       vcc_lo, \len_s, \v_idx
    s_and_saveexec_b32 \exec_s, vcc_lo
    v_lshlrev_b32      \v_off, 2, \v_idx
    global_load_b32    v$(\v_base + _c), \v_off, s[\ptr_lo:\ptr_hi] $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, \exec_s
.endfor
.endm

; Store up to 8 strided Wave32 chunks (max 256 floats) from v[v_base..v_base+7]
.macro CHUNK8_STORE_B32 v_base, len_s, ptr_lo, ptr_hi, exec_s, v_idx, v_off, lbl_done
    v_cmp_gt_u32       vcc_lo, \len_s, v0
    s_and_saveexec_b32 \exec_s, vcc_lo
    v_lshlrev_b32      \v_off, 2, v0
    global_store_b32   \v_off, v$(\v_base), s[\ptr_lo:\ptr_hi] $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, \exec_s
.for _c, 1, 8
    s_cmp_gt_u32       \len_s, $(_c * 32)
    s_cbranch_scc0     \lbl_done
    v_add_nc_u32       \v_idx, $(_c * 32), v0
    v_cmp_gt_u32       vcc_lo, \len_s, \v_idx
    s_and_saveexec_b32 \exec_s, vcc_lo
    v_lshlrev_b32      \v_off, 2, \v_idx
    global_store_b32   \v_off, v$(\v_base + _c), s[\ptr_lo:\ptr_hi] $(ARCH_SCOPE_CU)
    s_mov_b32          exec_lo, \exec_s
.endfor
.endm
