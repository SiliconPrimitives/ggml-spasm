; RDNA 3.5 (gfx1150..gfx1153) architecture primitive macros (`arch/ops.inc`)
; Included via `.include "arch/ops.inc"` — resolved automatically by SPPACK's target overlay chain.
.once

.arch gfx1150
.set ARCH_IS_RDNA35, 1

; On GFX11.5 (RDNA 3.5), hardware delivers wgid_x/y/z in s2/s3/s4 (after s[0:1] kernarg).
.setstr ARCH_WGID_X, "s2"
.setstr ARCH_WGID_Y_RAW, "s3"
.setstr ARCH_SCOPE_CU, ""
.setstr ARCH_TH_LOAD_HT, ""
.setstr ARCH_TH_LOAD_NT, "slc"

.macro ARCH_WGID_Y dst_y
    s_mov_b32          \dst_y, s3
.endm

.macro ARCH_WGID_Z dst_z
    s_mov_b32          \dst_z, s4
.endm

.macro ARCH_WGID_YZ dst_y, dst_z
    s_mov_b32          \dst_z, s4
    s_mov_b32          \dst_y, s3
.endm

.macro ARCH_V_MAX_F32 dst, src0, src1
    v_max_f32          \dst, \src0, \src1
.endm

.macro ARCH_V_MIN_F32 dst, src0, src1
    v_min_f32          \dst, \src0, \src1
.endm

.macro ARCH_V_MAX3_F32 dst, src0, src1, src2
    v_max3_f32         \dst, \src0, \src1, \src2
.endm

.macro ARCH_V_MED3_F32 dst, src0, src1, src2
    v_med3_f32         \dst, \src0, \src1, \src2
.endm

.macro ARCH_V_MAX_F32_DPP dst, src0, src1, ctrl
    v_max_f32_dpp      \dst, \src0, \src1 \ctrl
.endm

.macro ARCH_V_MIN_F32_DPP dst, src0, src1, ctrl
    v_min_f32_dpp      \dst, \src0, \src1 \ctrl
.endm

.macro ARCH_WAIT_KM n=0
    s_waitcnt          lgkmcnt($(\n))
.endm

.macro ARCH_WAIT_LOAD n=0
    s_waitcnt          vmcnt($(\n))
.endm

.macro ARCH_WAIT_DS n=0
    s_waitcnt          lgkmcnt($(\n))
.endm

.macro ARCH_WAIT_STORE n=0
    s_waitcnt_vscnt    null, $(\n)
.endm

.macro ARCH_BARRIER
    s_barrier
.endm

.macro ARCH_S_ADD_U32 dst, src0, src1
    s_add_u32          \dst, \src0, \src1
.endm

.macro ARCH_S_ADDC_U32 dst, src0, src1
    s_addc_u32         \dst, \src0, \src1
.endm

.macro ARCH_S_SUB_U32 dst, src0, src1
    s_sub_u32          \dst, \src0, \src1
.endm

.macro ARCH_S_SUBB_U32 dst, src0, src1
    s_subb_u32         \dst, \src0, \src1
.endm

.macro ARCH_S_ADD_I32 dst, src0, src1
    s_add_i32          \dst, \src0, \src1
.endm

.macro ARCH_S_SUB_I32 dst, src0, src1
    s_sub_i32          \dst, \src0, \src1
.endm

.macro ARCH_S_LOAD_B32 dst, base, off=0x0
    s_load_b32         \dst, \base, \off
.endm

.macro ARCH_S_LOAD_B64 dst, base, off=0x0
    s_load_b64         \dst, \base, \off
.endm

.macro ARCH_S_LOAD_B128 dst, base, off=0x0
    s_load_b128        \dst, \base, \off
.endm

.macro ARCH_S_LOAD_B256 dst, base, off=0x0
    s_load_b256        \dst, \base, \off
.endm

.macro ARCH_S_LOAD_B512 dst, base, off=0x0
    s_load_b512        \dst, \base, \off
.endm

.macro ARCH_GLOBAL_LOAD_U8 dst, vaddr, saddr
    global_load_u8     \dst, \vaddr, \saddr
.endm

.macro ARCH_GLOBAL_LOAD_U16 dst, vaddr, saddr
    global_load_u16    \dst, \vaddr, \saddr
.endm

.macro ARCH_GLOBAL_LOAD_B32 dst, vaddr, saddr
    global_load_b32    \dst, \vaddr, \saddr
.endm

.macro ARCH_GLOBAL_LOAD_B64 dst, vaddr, saddr
    global_load_b64    \dst, \vaddr, \saddr
.endm

.macro ARCH_GLOBAL_LOAD_B128 dst, vaddr, saddr
    global_load_b128   \dst, \vaddr, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B8 vaddr, data, saddr
    global_store_b8    \vaddr, \data, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B16 vaddr, data, saddr
    global_store_b16   \vaddr, \data, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B32 vaddr, data, saddr
    global_store_b32   \vaddr, \data, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B64 vaddr, data, saddr
    global_store_b64   \vaddr, \data, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B128 vaddr, data, saddr
    global_store_b128  \vaddr, \data, \saddr
.endm

.macro ARCH_GLOBAL_STORE_B32_SYS vaddr, data, saddr
    global_store_b32   \vaddr, \data, \saddr glc
.endm

.macro ARCH_GLOBAL_STORE_B128_SYS vaddr, data, saddr
    global_store_b128  \vaddr, \data, \saddr glc
.endm

; Convert RDNA 3.5 Wave32 WMMA D[0..7] (half=0: even rows, half=1: odd rows)
; into RDNA 4 layout (half=0: rows 0..7, half=1: rows 8..15) so epilogues stay identical.
; Clobbers v[16:27], vcc_lo, and s[54:55].
.macro ARCH_WMMA_ACC_SHUFFLE base, n_tiles
    s_mov_b32          s54, 0x76543210
    s_mov_b32          s55, 0xfedcba98
    v_and_b32          v16, 16, v0
    v_cmp_ne_u32       vcc_lo, 0, v16
    .for _wt, 0, \n_tiles
        .set _wa, (\base + _wt * 8)
    v_cndmask_b32      v16, v$(_wa+4), v$(_wa+0), vcc_lo
    v_cndmask_b32      v17, v$(_wa+5), v$(_wa+1), vcc_lo
    v_cndmask_b32      v18, v$(_wa+6), v$(_wa+2), vcc_lo
    v_cndmask_b32      v19, v$(_wa+7), v$(_wa+3), vcc_lo
    v_permlanex16_b32  v16, v16, s54, s55
    v_permlanex16_b32  v17, v17, s54, s55
    v_permlanex16_b32  v18, v18, s54, s55
    v_permlanex16_b32  v19, v19, s54, s55
    v_cndmask_b32      v20, v$(_wa+0), v16, vcc_lo
    v_cndmask_b32      v21, v16, v$(_wa+4), vcc_lo
    v_cndmask_b32      v22, v$(_wa+1), v17, vcc_lo
    v_cndmask_b32      v23, v17, v$(_wa+5), vcc_lo
    v_cndmask_b32      v24, v$(_wa+2), v18, vcc_lo
    v_cndmask_b32      v25, v18, v$(_wa+6), vcc_lo
    v_cndmask_b32      v26, v$(_wa+3), v19, vcc_lo
    v_cndmask_b32      v27, v19, v$(_wa+7), vcc_lo
        .for _wk, 0, 8
    v_mov_b32          v$(_wa+_wk), v$(20+_wk)
        .endr
    .endr
.endm
