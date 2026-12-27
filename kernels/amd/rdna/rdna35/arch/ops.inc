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
    s_waitcnt          lgkmcnt(\n)
.endm

.macro ARCH_WAIT_LOAD n=0
    s_waitcnt          vmcnt(\n)
.endm

.macro ARCH_WAIT_DS n=0
    s_waitcnt          lgkmcnt(\n)
.endm

.macro ARCH_WAIT_STORE n=0
    s_waitcnt_vscnt    null, \n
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
