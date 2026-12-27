; RDNA 4 (gfx1200 / gfx1201) architecture primitive macros (`arch/ops.inc`)
; Included via `.include "arch/ops.inc"` — resolved automatically by SPPACK's target overlay chain.
.once

.arch gfx1201
.set ARCH_IS_RDNA35, 0

; On GFX12 (RDNA 4), hardware delivers wgid_x in ttmp9 and (wgid_y | (wgid_z << 16)) in ttmp7.
.setstr ARCH_WGID_X, "ttmp9"
.setstr ARCH_WGID_Y_RAW, "ttmp7"
.setstr ARCH_SCOPE_CU, "scope:SCOPE_CU"
.setstr ARCH_TH_LOAD_HT, "th:TH_LOAD_HT"
.setstr ARCH_TH_LOAD_NT, "th:TH_LOAD_NT"

.macro ARCH_WGID_Y dst_y
    s_and_b32          \dst_y, ttmp7, 0xffff
.endm

.macro ARCH_WGID_Z dst_z
    s_lshr_b32         \dst_z, ttmp7, 16
.endm

.macro ARCH_WGID_YZ dst_y, dst_z
    s_and_b32          \dst_y, ttmp7, 0xffff
    s_lshr_b32         \dst_z, ttmp7, 16
.endm

.macro ARCH_V_MAX_F32 dst, src0, src1
    v_max_num_f32      \dst, \src0, \src1
.endm

.macro ARCH_V_MIN_F32 dst, src0, src1
    v_min_num_f32      \dst, \src0, \src1
.endm

.macro ARCH_V_MAX3_F32 dst, src0, src1, src2
    v_max3_num_f32     \dst, \src0, \src1, \src2
.endm

.macro ARCH_V_MED3_F32 dst, src0, src1, src2
    v_med3_num_f32     \dst, \src0, \src1, \src2
.endm

.macro ARCH_V_MAX_F32_DPP dst, src0, src1, ctrl
    v_max_num_f32_dpp  \dst, \src0, \src1 \ctrl
.endm

.macro ARCH_V_MIN_F32_DPP dst, src0, src1, ctrl
    v_min_num_f32_dpp  \dst, \src0, \src1 \ctrl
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

.macro ARCH_S_ADD_I32 dst, src0, src1
    s_add_co_i32       \dst, \src0, \src1
.endm

.macro ARCH_S_SUB_I32 dst, src0, src1
    s_sub_co_i32       \dst, \src0, \src1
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

; No-op on RDNA 4: Wave32 WMMA accumulators are already in linear (0..7 / 8..15) row order.
.macro ARCH_WMMA_ACC_SHUFFLE base, n_tiles
.endm
