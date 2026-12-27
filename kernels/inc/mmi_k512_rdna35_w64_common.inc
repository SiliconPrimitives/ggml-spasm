; Shared RDNA 3.5 (gfx1150) Wave64 Direct-F32 2-Row/Wave K%512==0 MUL_MAT_ID prologue & epilogue helpers
; Kernarg: ka_mul_mat_id_f32 (96 bytes)

.macro K512_PROLOGUE
    s_mov_b32          s38, s4             ; t = wgid_z
    s_mov_b32          s37, s3             ; e = wgid_y
    s_lshl_b32         s36, s2, 1          ; row0 = wgid_x * 2

    s_load_b512        s[16:31], s[0:1], 0x00
    s_load_b256        s[40:47], s[0:1], 0x40
    s_waitcnt          lgkmcnt(0)

    s_cmp_ge_u32       s36, s31
    s_cbranch_scc1     done

    ; Issue expert_id load early
    s_mul_i32          s14, s37, s40
    s_mul_hi_u32       s15, s37, s40
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_mul_i32          s14, s38, s41
    s_mul_hi_u32       s15, s38, s41
    s_add_u32          s22, s22, s14
    s_addc_u32         s23, s23, s15
    s_load_b32         s39, s[22:23], 0x0

    ; Optional fused routing scale load
    s_mov_b32          s50, 0x3f800000
    s_or_b32           s14, s42, s43
    s_cmp_eq_u32       s14, 0
    s_cbranch_scc1     scale_load_done
    s_mul_i32          s14, s37, s44
    s_mul_hi_u32       s15, s37, s44
    s_add_u32          s42, s42, s14
    s_addc_u32         s43, s43, s15
    s_mul_i32          s14, s38, s45
    s_mul_hi_u32       s15, s38, s45
    s_add_u32          s42, s42, s14
    s_addc_u32         s43, s43, s15
    s_load_b32         s50, s[42:43], 0x0
scale_load_done:

    ; ptr_c += e * nb1 + t * nb2 + row0 * 4
    s_mul_i32          s14, s37, s29
    s_mul_hi_u32       s15, s37, s29
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15
    s_mul_i32          s14, s38, s30
    s_mul_hi_u32       s15, s38, s30
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, s15
    s_lshl_b32         s14, s36, 2
    s_add_u32          s20, s20, s14
    s_addc_u32         s21, s21, 0

    ; ptr_b += e * nb11 + t * nb12
    s_mul_i32          s14, s37, s27
    s_mul_hi_u32       s15, s37, s27
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15
    s_mul_i32          s14, s38, s28
    s_mul_hi_u32       s15, s38, s28
    s_add_u32          s18, s18, s14
    s_addc_u32         s19, s19, s15

    ; row1 stride (0 if odd tail)
    s_add_u32          s14, s36, 1
    s_cmp_lt_u32       s14, s31
    s_cselect_b32      s53, s25, 0
.endm

.macro K512_WAIT_AND_PTR_A
    s_waitcnt          lgkmcnt(0)
    s_cmp_lt_i32       s39, 0
    s_cbranch_scc1     zero_out

    ; ptr_a += row0 * nb01 + expert_id * nb02
    s_mul_i32          s14, s36, s25
    s_mul_hi_u32       s15, s36, s25
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
    s_mul_i32          s14, s39, s26
    s_mul_hi_u32       s15, s39, s26
    s_add_u32          s16, s16, s14
    s_addc_u32         s17, s17, s15
.endm

.macro K512_EPILOGUE
reduce:
    v_add_f32_dpp      v0, v0, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v0, v0, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v0, v0, v0 row_half_mirror row_mask:0xf bank_mask:0xf
    v_add_f32_dpp      v0, v0, v0 row_mirror row_mask:0xf bank_mask:0xf
    v_permlanex16_b32  v1, v0, 0, 0
    v_add_f32          v0, v0, v1

    v_readlane_b32     s14, v0, 0
    v_readlane_b32     s15, v0, 32
    s_mul_f32          s14, s14, s50
    s_mul_f32          s15, s15, s50

    s_mov_b64          exec, 1
    v_mov_b32          v2, 0
    v_mov_b32          v0, s14
    v_mov_b32          v1, s15
    s_cmp_eq_u32       s53, 0
    s_cbranch_scc1     store_1
    global_store_b64   v2, v[0:1], s[20:21] offset:0
    s_endpgm

store_1:
    global_store_b32   v2, v0, s[20:21] offset:0
    s_endpgm

zero_out:
    s_mov_b64          exec, 1
    v_mov_b32          v2, 0
    v_mov_b32          v0, 0
    v_mov_b32          v1, 0
    s_cmp_eq_u32       s53, 0
    s_cbranch_scc1     store_1
    global_store_b64   v2, v[0:1], s[20:21] offset:0
done:
    s_endpgm
.endm
