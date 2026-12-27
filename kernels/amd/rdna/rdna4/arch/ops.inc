; RDNA 4 (gfx1200 / gfx1201) architecture primitive macros (`arch/ops.inc`)
; Included via `.include "arch/ops.inc"` — resolved automatically by SPPACK's target overlay chain.

.arch gfx1201

; On GFX12 (RDNA 4), hardware delivers wgid_x in ttmp9 and (wgid_y | (wgid_z << 16)) in ttmp7.
.setstr ARCH_WGID_X, "ttmp9"

.macro ARCH_WGID_Y dst_y
    s_and_b32          \dst_y, ttmp7, 0xffff
.endm

.macro ARCH_WGID_YZ dst_y, dst_z
    s_and_b32          \dst_y, ttmp7, 0xffff
    s_lshr_b32         \dst_z, ttmp7, 16
.endm

.macro ARCH_WAIT_KM n=0
    s_wait_kmcnt       \n
.endm

.macro ARCH_WAIT_LOAD n=0
    s_wait_loadcnt     \n
.endm

.macro ARCH_WAIT_DS n=0
    s_wait_dscnt       \n
.endm

.macro ARCH_WAIT_STORE n=0
    s_wait_storecnt    \n
.endm

.macro ARCH_BARRIER
    s_barrier_signal   -1
    s_barrier_wait     -1
.endm

.macro ARCH_S_ADD_U32 dst, src0, src1
    s_add_co_u32       \dst, \src0, \src1
.endm

.macro ARCH_S_ADDC_U32 dst, src0, src1
    s_add_co_ci_u32    \dst, \src0, \src1
.endm

.macro ARCH_S_SUB_U32 dst, src0, src1
    s_sub_co_u32       \dst, \src0, \src1
.endm

.macro ARCH_S_SUBB_U32 dst, src0, src1
    s_sub_co_ci_u32    \dst, \src0, \src1
.endm

.macro ARCH_S_LOAD_B32 dst, base, off=0x0
    s_load_b32         \dst, \base, \off scope:SCOPE_CU
.endm

.macro ARCH_S_LOAD_B64 dst, base, off=0x0
    s_load_b64         \dst, \base, \off scope:SCOPE_CU
.endm

.macro ARCH_S_LOAD_B128 dst, base, off=0x0
    s_load_b128        \dst, \base, \off scope:SCOPE_CU
.endm

.macro ARCH_S_LOAD_B256 dst, base, off=0x0
    s_load_b256        \dst, \base, \off scope:SCOPE_CU
.endm

.macro ARCH_S_LOAD_B512 dst, base, off=0x0
    s_load_b512        \dst, \base, \off scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_LOAD_U8 dst, vaddr, saddr
    global_load_u8     \dst, \vaddr, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_LOAD_U16 dst, vaddr, saddr
    global_load_u16    \dst, \vaddr, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_LOAD_B32 dst, vaddr, saddr
    global_load_b32    \dst, \vaddr, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_LOAD_B64 dst, vaddr, saddr
    global_load_b64    \dst, \vaddr, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_LOAD_B128 dst, vaddr, saddr
    global_load_b128   \dst, \vaddr, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B8 vaddr, data, saddr
    global_store_b8    \vaddr, \data, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B16 vaddr, data, saddr
    global_store_b16   \vaddr, \data, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B32 vaddr, data, saddr
    global_store_b32   \vaddr, \data, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B64 vaddr, data, saddr
    global_store_b64   \vaddr, \data, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B128 vaddr, data, saddr
    global_store_b128  \vaddr, \data, \saddr scope:SCOPE_CU
.endm

.macro ARCH_GLOBAL_STORE_B32_SYS vaddr, data, saddr
    global_store_b32   \vaddr, \data, \saddr scope:SCOPE_SYS
.endm

.macro ARCH_GLOBAL_STORE_B128_SYS vaddr, data, saddr
    global_store_b128  \vaddr, \data, \saddr scope:SCOPE_SYS
.endm
