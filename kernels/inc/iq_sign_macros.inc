; Shared IQ2/IQ3 sign-bit unpacking macros (RDNA 4 & RDNA 3.5)
.once

; Apply 4 sign bits from `src_sg` starting at `bit_off` to 4 packed i8 bytes in `dst_reg`.
; Constants: `s_mul` = 0x00204081, `s_one` = 0x01010101, `s_ff` = 0xff.
.macro iq_sign4_apply dst_reg, src_sg, bit_off, t0, t1, t2, s_mul, s_one, s_ff
    v_bfe_u32          \t0, \src_sg, \bit_off, 4
    v_mul_lo_u32       \t1, \t0, \s_mul
    v_and_b32          \t1, \s_one, \t1
    v_mul_lo_u32       \t2, \s_ff, \t1
    v_xor_b32          \dst_reg, \dst_reg, \t2
    v_add_nc_u32       \dst_reg, \dst_reg, \t1
.endm

; Apply 7-bit even-parity sign field from `src_reg` at `bit_off` to two i8x4 regs (`r0`, `r1`).
.macro iq_sign7_pair_apply r0, r1, src_reg, bit_off, t0, t1, t2, t3, t4, s_mul, s_one, s_ff
    v_bfe_u32          \t0, \src_reg, \bit_off, 7
    v_bcnt_u32_b32     \t1, \t0, 0
    v_and_b32          \t1, 1, \t1
    v_lshl_or_b32      \t0, \t1, 7, \t0
    v_and_b32          \t2, 15, \t0
    v_lshrrev_b32      \t3, 4, \t0
    v_mul_lo_u32       \t1, \t2, \s_mul
    v_and_b32          \t1, \s_one, \t1
    v_mul_lo_u32       \t4, \s_ff, \t1
    v_xor_b32          \r0, \r0, \t4
    v_add_nc_u32       \r0, \r0, \t1
    v_mul_lo_u32       \t1, \t3, \s_mul
    v_and_b32          \t1, \s_one, \t1
    v_mul_lo_u32       \t4, \s_ff, \t1
    v_xor_b32          \r1, \r1, \t4
    v_add_nc_u32       \r1, \r1, \t1
.endm
