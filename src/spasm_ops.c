#include "spasm_internal.h"

static uint32_t u32_div_magic(uint32_t d) {
    return (d <= 1u) ? 0u : (uint32_t)((0x100000000ULL + (uint64_t)d - 1ULL) / (uint64_t)d);
}

enum ggml_status op_binary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        (src1->ne[0] != dst->ne[0] && src1->ne[0] != 1)) {
        const uint32_t op_id = (dst->op == GGML_OP_ADD) ? 0u
                             : (dst->op == GGML_OP_SUB) ? 1u
                             : (dst->op == GGML_OP_MUL) ? 2u : 3u;
        const uint32_t t0 = (uint32_t)binop_type_id(src0->type);
        const uint32_t t1 = (uint32_t)binop_type_id(src1->type);
        const uint32_t td = (uint32_t)binop_type_id(dst->type);
        struct ka_binop_4d ka = {
            .ptr_a    = tensor_va(src0),
            .ptr_b    = tensor_va(src1),
            .ptr_c    = tensor_va(dst),
            .n_elem   = (uint32_t)n_elem,
            .flags    = op_id | (t0 << 2) | (t1 << 4) | (td << 6),
            .ne0      = (uint32_t)dst->ne[0],
            .ne1      = (uint32_t)dst->ne[1],
            .ne2      = (uint32_t)dst->ne[2],
            .mul_ne0  = u32_div_magic((uint32_t)dst->ne[0]),
            .mul_ne1  = u32_div_magic((uint32_t)dst->ne[1]),
            .mul_ne2  = u32_div_magic((uint32_t)dst->ne[2]),
            .ne10     = (uint32_t)src1->ne[0],
            .mul_ne10 = u32_div_magic((uint32_t)src1->ne[0]),
            .ne11     = (uint32_t)src1->ne[1],
            .mul_ne11 = u32_div_magic((uint32_t)src1->ne[1]),
            .ne12     = (uint32_t)src1->ne[2],
            .mul_ne12 = u32_div_magic((uint32_t)src1->ne[2]),
            .ne13     = (uint32_t)src1->ne[3],
            .mul_ne13 = u32_div_magic((uint32_t)src1->ne[3]),
            .pad0     = 0u,
            .pad1     = 0u,
            .a_nb0    = (uint32_t)src0->nb[0],
            .a_nb1    = (uint32_t)src0->nb[1],
            .a_nb2    = (uint32_t)src0->nb[2],
            .a_nb3    = (uint32_t)src0->nb[3],
            .b_nb0    = (uint32_t)src1->nb[0],
            .b_nb1    = (uint32_t)src1->nb[1],
            .b_nb2    = (uint32_t)src1->nb[2],
            .b_nb3    = (uint32_t)src1->nb[3],
            .c_nb0    = (uint32_t)dst->nb[0],
            .c_nb1    = (uint32_t)dst->nb[1],
            .c_nb2    = (uint32_t)dst->nb[2],
            .c_nb3    = (uint32_t)dst->nb[3],
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "binop_4d"),
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* Fast path: identical shape and all contiguous */
    if (ggml_are_same_shape(src0, src1) &&
        ggml_is_contiguous(src0) &&
        ggml_is_contiguous(src1) &&
        ggml_is_contiguous(dst) &&
        n_elem <= (int64_t)UINT32_MAX) {
        if (n_elem >= 32768 && (n_elem & 3) == 0 &&
            (dst->op == GGML_OP_ADD || dst->op == GGML_OP_SUB || dst->op == GGML_OP_MUL)) {
            const uint32_t n_vec4 = (uint32_t)(n_elem >> 2);
            const uint32_t op_id  = (dst->op == GGML_OP_ADD) ? 0u
                                  : (dst->op == GGML_OP_SUB) ? 1u : 2u;
            struct ka_vec_binop ka = {
                .ptr_a  = tensor_va(src0),
                .ptr_b  = tensor_va(src1),
                .ptr_c  = tensor_va(dst),
                .n_vec4 = n_vec4,
                .op_id  = op_id,
            };
            const uint32_t n_wg = (n_vec4 + 1023u) / 1024u;
            return dispatch_async(
                bctx, SPASM_K(bctx, "binop_vec_f32"),
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
        struct ka_binary ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_c = tensor_va(dst),
            .n     = (uint32_t)n_elem,
            .nb_a  = (uint32_t)sizeof(float),
            .nb_b  = (uint32_t)sizeof(float),
            .nb_c  = (uint32_t)sizeof(float),
            .nb_a1 = 0u,
            .nb_b1 = 0u,
            .nb_c1 = 0u,
            .nb_a2 = 0u,
            .nb_b2 = 0u,
            .nb_c2 = 0u,
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* General row-wise path with 3D grid batching across ne[1] and ne[2] */
    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t nb_b0  = (src1->ne[0] == 1) ? 0u : (uint32_t)src1->nb[0];
    const uint32_t grid_x = align_up_u32(ne0, 64u);
    const bool can_2d_y =
        (src1->ne[1] == 1 || src1->ne[1] == dst->ne[1]) &&
        src0->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX;
    const bool can_3d_yz =
        can_2d_y &&
        (src1->ne[2] == 1 || src1->ne[2] == dst->ne[2]) &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i13 = i3 % src1->ne[3];
        if (can_3d_yz && src1->ne[0] == 1 &&
            src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
            (ne0 & 3u) == 0u && n_elem >= 4096 &&
            (dst->op == GGML_OP_ADD || dst->op == GGML_OP_SUB || dst->op == GGML_OP_MUL)) {
            const uint32_t op_id = (dst->op == GGML_OP_ADD) ? 0u
                                 : (dst->op == GGML_OP_SUB) ? 1u : 2u;
            const bool flat_01 =
                src1->ne[1] == 1 &&
                src0->nb[1] == (size_t)ne0 * sizeof(float) &&
                dst->nb[1]  == (size_t)ne0 * sizeof(float) &&
                (int64_t)ne0 * dst->ne[1] <= (int64_t)UINT32_MAX;
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2));
                const int64_t i12 = (src1->ne[2] == 1) ? 0 : i2;
                if (flat_01) {
                    const uint32_t n_vec4 = (uint32_t)(((int64_t)ne0 * dst->ne[1]) >> 2);
                    const uint32_t n_wg_x = (n_vec4 + 255u) / 256u;
                    struct ka_binop_bcast0 ka = {
                        .ptr_a  = base_a + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                        .ptr_b  = base_b + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                        .ptr_c  = base_c + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                        .n_vec4 = n_vec4,
                        .op_id  = op_id,
                        .nb_a1  = 0u,
                        .nb_b1  = 0u,
                        .nb_c1  = 0u,
                        .nb_a2  = (uint32_t)src0->nb[2],
                        .nb_b2  = (src1->ne[2] == 1) ? 0u : (uint32_t)src1->nb[2],
                        .nb_c2  = (uint32_t)dst->nb[2],
                        .pad    = {0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "binop_bcast0_vec_f32"),
                        n_wg_x * 64u, 1u, c2,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                } else {
                    const uint32_t n_vec4 = ne0 >> 2;
                    const uint32_t n_wg_x = (n_vec4 + 255u) / 256u;
                    for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                        const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                        const int64_t i11 = (src1->ne[1] == 1) ? 0 : i1;
                        struct ka_binop_bcast0 ka = {
                            .ptr_a  = base_a + (uint64_t)i1  * src0->nb[1] + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                            .ptr_b  = base_b + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                            .ptr_c  = base_c + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                            .n_vec4 = n_vec4,
                            .op_id  = op_id,
                            .nb_a1  = (uint32_t)src0->nb[1],
                            .nb_b1  = (src1->ne[1] == 1) ? 0u : (uint32_t)src1->nb[1],
                            .nb_c1  = (uint32_t)dst->nb[1],
                            .nb_a2  = (uint32_t)src0->nb[2],
                            .nb_b2  = (src1->ne[2] == 1) ? 0u : (uint32_t)src1->nb[2],
                            .nb_c2  = (uint32_t)dst->nb[2],
                            .pad    = {0u, 0u},
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_K(bctx, "binop_bcast0_vec_f32"),
                            n_wg_x * 64u, c1, c2,
                            64u, 1u, 1u,
                            0u, &ka, sizeof(ka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                    }
                }
            }
            continue;
        }
        if (can_3d_yz) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2));
                const int64_t i12 = (src1->ne[2] == 1) ? 0 : i2;
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                    const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                    const int64_t i11 = (src1->ne[1] == 1) ? 0 : i1;
                    struct ka_binary ka = {
                        .ptr_a = base_a + (uint64_t)i1  * src0->nb[1] + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                        .ptr_b = base_b + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                        .ptr_c = base_c + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                        .n     = ne0,
                        .nb_a  = (uint32_t)src0->nb[0],
                        .nb_b  = nb_b0,
                        .nb_c  = (uint32_t)dst->nb[0],
                        .nb_a1 = (uint32_t)src0->nb[1],
                        .nb_b1 = (src1->ne[1] == 1) ? 0u : (uint32_t)src1->nb[1],
                        .nb_c1 = (uint32_t)dst->nb[1],
                        .nb_a2 = (uint32_t)src0->nb[2],
                        .nb_b2 = (src1->ne[2] == 1) ? 0u : (uint32_t)src1->nb[2],
                        .nb_c2 = (uint32_t)dst->nb[2],
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        grid_x, c1, c2,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t i12 = i2 % src1->ne[2];
            if (can_2d_y) {
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                    const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                    const int64_t i11 = (src1->ne[1] == 1) ? 0 : i1;
                    struct ka_binary ka = {
                        .ptr_a = base_a + (uint64_t)i1  * src0->nb[1] + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                        .ptr_b = base_b + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                        .ptr_c = base_c + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                        .n     = ne0,
                        .nb_a  = (uint32_t)src0->nb[0],
                        .nb_b  = nb_b0,
                        .nb_c  = (uint32_t)dst->nb[0],
                        .nb_a1 = (uint32_t)src0->nb[1],
                        .nb_b1 = (src1->ne[1] == 1) ? 0u : (uint32_t)src1->nb[1],
                        .nb_c1 = (uint32_t)dst->nb[1],
                        .nb_a2 = 0u,
                        .nb_b2 = 0u,
                        .nb_c2 = 0u,
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        grid_x, c1, 1u,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                continue;
            }
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const int64_t i11 = i1 % src1->ne[1];
                struct ka_binary ka = {
                    .ptr_a = base_a + (uint64_t)i1  * src0->nb[1] + (uint64_t)i2  * src0->nb[2] + (uint64_t)i3  * src0->nb[3],
                    .ptr_b = base_b + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2] + (uint64_t)i13 * src1->nb[3],
                    .ptr_c = base_c + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .n     = ne0,
                    .nb_a  = (uint32_t)src0->nb[0],
                    .nb_b  = nb_b0,
                    .nb_c  = (uint32_t)dst->nb[0],
                    .nb_a1 = 0u,
                    .nb_b1 = 0u,
                    .nb_c1 = 0u,
                    .nb_a2 = 0u,
                    .nb_b2 = 0u,
                    .nb_c2 = 0u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_unary_2p_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float p0 = 0.0f;
    float p1 = 0.0f;
    memcpy(&p0, (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&p1, (const char *)dst->op_params + 4, sizeof(float));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        if (kern == SPASM_KD(bctx, "unary_f32", "OP=scale") && n_elem >= 16384 && (n_elem & 3) == 0) {
            const uint32_t n_vec4 = (uint32_t)(n_elem >> 2);
            struct ka_vec_binop ka = {
                .ptr_a  = tensor_va(src0),
                .ptr_b  = 0u,
                .ptr_c  = tensor_va(dst),
                .n_vec4 = n_vec4,
                .op_id  = 3u,
                .scale  = p0,
                .bias   = p1,
            };
            const uint32_t n_wg = (n_vec4 + 1023u) / 1024u;
            return dispatch_async(
                bctx, SPASM_K(bctx, "binop_vec_f32"),
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
        struct ka_clamp ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .min_val = p0,
            .max_val = p1,
            .pad     = {0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t gx     = align_up_u32(ne0, 64u);
    const bool can_3d =
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_3d) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2));
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                    const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                    struct ka_clamp ka = {
                        .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .n       = ne0,
                        .src_nb0 = (uint32_t)src0->nb[0],
                        .dst_nb0 = (uint32_t)dst->nb[0],
                        .src_nb1 = (uint32_t)src0->nb[1],
                        .dst_nb1 = (uint32_t)dst->nb[1],
                        .src_nb2 = (uint32_t)src0->nb[2],
                        .dst_nb2 = (uint32_t)dst->nb[2],
                        .min_val = p0,
                        .max_val = p1,
                        .pad     = {0, 0, 0},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        gx, c1, c2,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_clamp ka = {
                    .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .src_nb0 = (uint32_t)src0->nb[0],
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .min_val = p0,
                    .max_val = p1,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_scale_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_unary_2p_f32(bctx, dst, SPASM_KD(bctx, "unary_f32", "OP=scale"));
}

enum ggml_status dispatch_cpy_like_3d(
    struct spasm_ggml_backend_ctx * bctx,
    struct spasm_kslot * kern,
    uint64_t base_s,
    uint64_t base_d,
    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
    uint64_t s_nb0, uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3,
    uint64_t d_nb0, uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3
) {
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const bool is_q8_blk =
        (kern == SPASM_K(bctx, "cpy_f32_q8_0")) ||
        (kern == SPASM_K(bctx, "cpy_q8_0_f32")) ||
        (kern == SPASM_K(bctx, "cpy_q8_0_q8_0"));
    const bool is_q16_blk =
        (kern == SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q4_0")) || (kern == SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q4_1")) ||
        (kern == SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q5_0")) || (kern == SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q5_1")) ||
        (kern == SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q4_0")) || (kern == SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q4_1")) ||
        (kern == SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q5_0")) || (kern == SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q5_1"));
    const bool is_blk = is_q8_blk || is_q16_blk;

    /* Collapse leading size-1 dimensions so WG lanes cover the first non-trivial axis */
    while (!is_blk && ne0 == 1 && (ne1 > 1 || ne2 > 1 || ne3 > 1)) {
        ne0 = ne1; s_nb0 = s_nb1; d_nb0 = d_nb1;
        ne1 = ne2; s_nb1 = s_nb2; d_nb1 = d_nb2;
        ne2 = ne3; s_nb2 = s_nb3; d_nb2 = d_nb3;
        ne3 = 1;
    }
    /* Collapse interior size-1 or contiguous dim1*dim2 axes so large ne3 uses 3D chunked grid */
    if (ne3 > 1 && ne1 == 1) {
        ne1 = ne2; s_nb1 = s_nb2; d_nb1 = d_nb2;
        ne2 = ne3; s_nb2 = s_nb3; d_nb2 = d_nb3;
        ne3 = 1;
    }
    if (ne3 > 1 && ne2 == 1) {
        ne2 = ne3; s_nb2 = s_nb3; d_nb2 = d_nb3;
        ne3 = 1;
    }
    if (ne3 > 1 && ne1 > 1 && ne2 > 1 &&
        s_nb2 == (uint64_t)ne1 * s_nb1 && d_nb2 == (uint64_t)ne1 * d_nb1) {
        ne1 = ne1 * ne2;
        ne2 = ne3; s_nb2 = s_nb3; d_nb2 = d_nb3;
        ne3 = 1;
    }

    if (kern == SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32") &&
        s_nb1 == sizeof(float) && s_nb0 > sizeof(float) &&
        d_nb0 == sizeof(float) &&
        ne0 >= 16 && ne1 >= 16 &&
        ne0 <= (int64_t)UINT32_MAX && ne1 <= (int64_t)UINT32_MAX &&
        ne2 <= 65535 &&
        ((uint64_t)(ne0 + 31) / 32u) * 256u <= (uint64_t)UINT32_MAX &&
        (ne1 + 31) / 32 <= 65535 &&
        s_nb0 <= (uint64_t)UINT32_MAX && s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX && d_nb2 <= (uint64_t)UINT32_MAX) {
        const bool use_r35_w64 = (
            SPASM_K(bctx, "cpy_f32_transpose2d_w64") != NULL &&
            (ne0 % 4) == 0 && (ne1 % 4) == 0 &&
            (s_nb0 % 4) == 0 && (d_nb1 % 4) == 0
        );
        struct spasm_kslot * tr_kern = use_r35_w64
            ? SPASM_K(bctx, "cpy_f32_transpose2d_w64")
            : SPASM_K(bctx, "cpy_f32_transpose2d");
        const uint32_t wg_x = use_r35_w64 ? 64u : 256u;
        const uint32_t gx = (uint32_t)(((ne0 + 31) / 32) * (int64_t)wg_x);
        const uint32_t gy = (uint32_t)((ne1 + 31) / 32);
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            struct ka_cpy_transpose2d ka = {
                .ptr_src = base_s + (uint64_t)i3 * s_nb3,
                .ptr_dst = base_d + (uint64_t)i3 * d_nb3,
                .ne0     = (uint32_t)ne0,
                .ne1     = (uint32_t)ne1,
                .s_nb0   = (uint32_t)s_nb0,
                .s_nb2   = (uint32_t)s_nb2,
                .d_nb1   = (uint32_t)d_nb1,
                .d_nb2   = (uint32_t)d_nb2,
                .pad     = {0u, 0u},
            };
            enum ggml_status st = dispatch_async(bctx, tr_kern, gx, gy, (uint32_t)ne2, wg_x, 1u, 1u, 4224u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Coalesced 32x32 LDS-tiled transpose fast-path (e.g. CONCAT/CONT of transposed F32/I32 views) */
    if (kern == SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32") &&
        s_nb0 != 4u && s_nb1 == 4u && d_nb0 == 4u &&
        ne0 >= 2 && ne1 >= 8 &&
        ((ne1 + 31) / 32) <= 65535 &&
        s_nb0 <= (uint64_t)UINT32_MAX &&
        s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX &&
        d_nb2 <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (((uint32_t)ne0 + 31u) / 32u) * 128u;
        const uint32_t gy = ((uint32_t)ne1 + 31u) / 32u;
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            for (int64_t i2 = 0; i2 < ne2; i2 += 65535) {
                const uint32_t chunk_z = (uint32_t)((ne2 - i2 > 65535) ? 65535 : (ne2 - i2));
                struct ka_transpose ka = {
                    .ptr_src = base_s + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                    .ne0     = (uint32_t)ne0,
                    .ne1     = (uint32_t)ne1,
                    .src_nb0 = (uint32_t)s_nb0,
                    .src_nb2 = (uint32_t)s_nb2,
                    .dst_nb1 = (uint32_t)d_nb1,
                    .dst_nb2 = (uint32_t)d_nb2,
                    .pad     = {0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "transpose_f32"),
                    gx, gy, chunk_z,
                    128u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t grid_x = is_q8_blk
        ? ((((uint32_t)ne0 + 15u) / 16u) * 64u)
        : (is_q16_blk
            ? ((((uint32_t)ne0 + 3u) / 4u) * 64u)
            : align_up_u32((uint32_t)ne0, 64u));
    const bool can_3d_chunk =
        s_nb1 <= (uint64_t)UINT32_MAX &&
        s_nb2 <= (uint64_t)UINT32_MAX &&
        d_nb1 <= (uint64_t)UINT32_MAX &&
        d_nb2 <= (uint64_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        if (can_3d_chunk) {
            for (int64_t i2 = 0; i2 < ne2; i2 += 65535) {
                const uint32_t chunk_z = (uint32_t)((ne2 - i2 > 65535) ? 65535 : (ne2 - i2));
                for (int64_t i1 = 0; i1 < ne1; i1 += 65535) {
                    const uint32_t chunk_y = (uint32_t)((ne1 - i1 > 65535) ? 65535 : (ne1 - i1));
                    struct ka_cpy ka = {
                        .ptr_src = base_s + (uint64_t)i1 * s_nb1 + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                        .ptr_dst = base_d + (uint64_t)i1 * d_nb1 + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                        .n       = (uint32_t)ne0,
                        .src_nb0 = (uint32_t)s_nb0,
                        .dst_nb0 = (uint32_t)d_nb0,
                        .src_nb1 = (uint32_t)s_nb1,
                        .dst_nb1 = (uint32_t)d_nb1,
                        .src_nb2 = (uint32_t)s_nb2,
                        .dst_nb2 = (uint32_t)d_nb2,
                        .pad     = {0, 0, 0, 0, 0},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        grid_x, chunk_y, chunk_z,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = 0; i1 < ne1; i1++) {
                struct ka_cpy ka = {
                    .ptr_src = base_s + (uint64_t)i1 * s_nb1 + (uint64_t)i2 * s_nb2 + (uint64_t)i3 * s_nb3,
                    .ptr_dst = base_d + (uint64_t)i1 * d_nb1 + (uint64_t)i2 * d_nb2 + (uint64_t)i3 * d_nb3,
                    .n       = (uint32_t)ne0,
                    .src_nb0 = (uint32_t)s_nb0,
                    .dst_nb0 = (uint32_t)d_nb0,
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .pad     = {0, 0, 0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_unary_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_cpy ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        return dispatch_async(
            bctx, kern,
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    return dispatch_cpy_like_3d(
        bctx, kern,
        tensor_va(src0), tensor_va(dst),
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
}

int unary_dtype_code(enum ggml_type t) {
    if (t == GGML_TYPE_F32)  return 0;
    if (t == GGML_TYPE_F16)  return 1;
    if (t == GGML_TYPE_BF16) return 2;
    return -1;
}

int unary_op_to_ext_id(enum ggml_unary_op uop) {
    switch (uop) {
        case GGML_UNARY_OP_ABS:         return 0;
        case GGML_UNARY_OP_SGN:         return 1;
        case GGML_UNARY_OP_NEG:         return 2;
        case GGML_UNARY_OP_STEP:        return 3;
        case GGML_UNARY_OP_TANH:        return 4;
        case GGML_UNARY_OP_ELU:         return 5;
        case GGML_UNARY_OP_RELU:        return 6;
        case GGML_UNARY_OP_SIGMOID:     return 7;
        case GGML_UNARY_OP_GELU:        return 8;
        case GGML_UNARY_OP_GELU_QUICK:  return 9;
        case GGML_UNARY_OP_SILU:        return 10;
        case GGML_UNARY_OP_HARDSWISH:   return 11;
        case GGML_UNARY_OP_HARDSIGMOID: return 12;
        case GGML_UNARY_OP_EXP:         return 13;
        case GGML_UNARY_OP_GELU_ERF:    return 14;
        case GGML_UNARY_OP_XIELU:       return 15;
        case GGML_UNARY_OP_FLOOR:       return 16;
        case GGML_UNARY_OP_CEIL:        return 17;
        case GGML_UNARY_OP_ROUND:       return 18;
        case GGML_UNARY_OP_TRUNC:       return 19;
        case GGML_UNARY_OP_EXPM1:       return 20;
        case GGML_UNARY_OP_SOFTPLUS:    return 21;
        default:                        return -1;
    }
}

enum ggml_status op_unary_ext(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    uint32_t op_id,
    float p0, float p1, float p2, float p3
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int sdt = unary_dtype_code(src0->type);
    const int ddt = unary_dtype_code(dst->type);
    const uint32_t flags = (uint32_t)sdt | ((uint32_t)ddt << 2);
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);

    /* RDNA 3.5 decode/speculative fast path: vectorized b128 SILU + fused Q8_1
     * (handles both contiguous and 2D-strided views like Qwen4 hc_lo -> w_up!). */
    if (SPASM_K(bctx, "glu_q8_1_w64") != NULL &&
        op_id == 10u && flags == 0u &&
        src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        dst->ne[0] >= 32 && (dst->ne[0] % 32) == 0 &&
        dst->ne[1] >= 1 && dst->ne[1] <= 16 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        ggml_is_contiguous(dst) &&
        (src0->nb[1] % 16u) == 0u && src0->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[1] <= (size_t)UINT32_MAX) {
        const uint32_t nc    = (uint32_t)dst->ne[0];
        const uint32_t nrows = (uint32_t)dst->ne[1];
        const size_t qs_bytes   = (size_t)nrows * (size_t)nc;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = (size_t)nrows * (size_t)(nc / 32u) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
                bctx->next_no_barrier = false;
            }
            bctx->moe_tiles_valid = false;
            struct ka_glu_q8_1 ka = {
                .ptr_a  = base_s,
                .ptr_b  = base_s,
                .ptr_c  = base_d,
                .ptr_qs = bctx->q8_1_scratch_va,
                .ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off,
                .nc     = nc,
                .op_id  = 4u,
                .nb1_a  = (uint32_t)src0->nb[1],
                .nb1_b  = 0u,
                .nb1_c  = (uint32_t)dst->nb[1],
                .pad    = 0u,
            };
            const uint32_t n_vec4 = nc / 4u;
            const uint32_t grid_x = ((n_vec4 + 63u) / 64u) * 64u;
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "glu_q8_1_w64"),
                grid_x, nrows, 1u,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                bctx->q8_1_valid = false;
                return st;
            }
            bctx->q8_1_valid  = true;
            bctx->q8_1_src_lo = base_d;
            bctx->q8_1_src_hi = base_d + q8_1_tensor_va_span(dst);
            bctx->q8_1_k      = nc;
            bctx->q8_1_n      = nrows;
            bctx->q8_1_ne12   = 1u;
            bctx->q8_1_nb11   = (uint32_t)dst->nb[1];
            bctx->q8_1_nb12   = (uint32_t)dst->nb[2];
            return GGML_STATUS_SUCCESS;
        }
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_unary_ext ka = {
            .ptr_src = base_s,
            .ptr_dst = base_d,
            .n       = (uint32_t)n_elem,
            .op_id   = op_id,
            .flags   = flags,
            .src_nb0 = (uint32_t)ggml_type_size(src0->type),
            .dst_nb0 = (uint32_t)ggml_type_size(dst->type),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .p0      = p0,
            .p1      = p1,
            .p2      = p2,
            .p3      = p3,
            .pad     = {0u, 0u, 0u},
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "unary_ext"),
            align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint32_t gx = align_up_u32((uint32_t)dst->ne[0], 64u);
    const bool can_batch_12 =
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_batch_12) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2));
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                    const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                    struct ka_unary_ext ka = {
                        .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .n       = (uint32_t)dst->ne[0],
                        .op_id   = op_id,
                        .flags   = flags,
                        .src_nb0 = (uint32_t)src0->nb[0],
                        .dst_nb0 = (uint32_t)dst->nb[0],
                        .src_nb1 = (uint32_t)src0->nb[1],
                        .dst_nb1 = (uint32_t)dst->nb[1],
                        .src_nb2 = (uint32_t)src0->nb[2],
                        .dst_nb2 = (uint32_t)dst->nb[2],
                        .p0      = p0,
                        .p1      = p1,
                        .p2      = p2,
                        .p3      = p3,
                        .pad     = {0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "unary_ext"),
                        gx, c1, c2,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
        } else {
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                    struct ka_unary_ext ka = {
                        .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .n       = (uint32_t)dst->ne[0],
                        .op_id   = op_id,
                        .flags   = flags,
                        .src_nb0 = (uint32_t)src0->nb[0],
                        .dst_nb0 = (uint32_t)dst->nb[0],
                        .src_nb1 = 0u,
                        .dst_nb1 = 0u,
                        .src_nb2 = 0u,
                        .dst_nb2 = 0u,
                        .p0      = p0,
                        .p1      = p1,
                        .p2      = p2,
                        .p3      = p3,
                        .pad     = {0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "unary_ext"),
                        gx, 1u, 1u,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_concat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t dim = ((const int32_t *)dst->op_params)[0];
    if (dim < 0 || dim > 3) {
        return GGML_STATUS_FAILED;
    }

    const uint64_t base_d = tensor_va(dst);
    const bool src_is_tr2d =
        dst->nb[0] == sizeof(float) &&
        ((src1->nb[1] == sizeof(float) && src1->nb[0] > sizeof(float) && src1->ne[0] >= 16 && src1->ne[1] >= 16) ||
         (src0->nb[1] == sizeof(float) && src0->nb[0] > sizeof(float) && src0->ne[0] >= 16 && src0->ne[1] >= 16));

    if (!src_is_tr2d && dim <= 2 &&
        dst->ne[3] == 1 &&
        dst->ne[0] > 0 && dst->ne[0] < 32 &&
        dst->ne[1] > 0 && dst->ne[2] > 0 &&
        src0->nb[0] <= (size_t)UINT32_MAX && src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[0] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX && src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[0]  <= (size_t)UINT32_MAX && dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX) {
        const int64_t ne0 = dst->ne[0];
        const int64_t ne1 = dst->ne[1];
        const int64_t ne2 = dst->ne[2];
        uint32_t swap_12 = (ne2 > ne1) ? 1u : 0u;
        int64_t fast = swap_12 ? ne2 : ne1;
        int64_t slow = swap_12 ? ne1 : ne2;
        if (fast * ne0 >= (1LL << 23) || slow > 65535) {
            swap_12 ^= 1u;
            fast = swap_12 ? ne2 : ne1;
            slow = swap_12 ? ne1 : ne2;
        }
        if (fast * ne0 < (1LL << 23) && slow <= 65535) {
            const uint32_t total_x = (uint32_t)(fast * ne0);
            struct ka_concat_flat ka = {
                .ptr_a   = tensor_va(src0),
                .ptr_b   = tensor_va(src1),
                .ptr_d   = base_d,
                .total_x = total_x,
                .ne0     = (uint32_t)ne0,
                .inv_ne0 = (float)(1.0 / (double)ne0),
                .split   = (uint32_t)src0->ne[dim],
                .dim     = (uint32_t)dim | (swap_12 << 4),
                .a_nb0   = (uint32_t)src0->nb[0],
                .a_nb1   = (uint32_t)src0->nb[1],
                .a_nb2   = (uint32_t)src0->nb[2],
                .b_nb0   = (uint32_t)src1->nb[0],
                .b_nb1   = (uint32_t)src1->nb[1],
                .b_nb2   = (uint32_t)src1->nb[2],
                .d_nb0   = (uint32_t)dst->nb[0],
                .d_nb1   = (uint32_t)dst->nb[1],
                .d_nb2   = (uint32_t)dst->nb[2],
            };
            return dispatch_async(
                bctx, SPASM_K(bctx, "concat_f32_flat"),
                align_up_u32(total_x, 64u), (uint32_t)slow, 1u,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
    }

    if (!src_is_tr2d && dim <= 2 &&
        dst->ne[3] == 1 &&
        dst->ne[0] > 0 && dst->ne[0] <= (int64_t)UINT32_MAX &&
        dst->ne[1] > 0 && dst->ne[1] <= 65535 &&
        dst->ne[2] > 0 && dst->ne[2] <= 65535 &&
        src0->nb[0] <= (size_t)UINT32_MAX && src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[0] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX && src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[0]  <= (size_t)UINT32_MAX && dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX) {
        struct ka_concat ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_d = base_d,
            .ne0   = (uint32_t)dst->ne[0],
            .split = (uint32_t)src0->ne[dim],
            .dim   = (uint32_t)dim,
            .a_nb0 = (uint32_t)src0->nb[0],
            .a_nb1 = (uint32_t)src0->nb[1],
            .a_nb2 = (uint32_t)src0->nb[2],
            .b_nb0 = (uint32_t)src1->nb[0],
            .b_nb1 = (uint32_t)src1->nb[1],
            .b_nb2 = (uint32_t)src1->nb[2],
            .d_nb0 = (uint32_t)dst->nb[0],
            .d_nb1 = (uint32_t)dst->nb[1],
            .d_nb2 = (uint32_t)dst->nb[2],
            .pad   = {0u, 0u},
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "concat_f32"),
            align_up_u32((uint32_t)dst->ne[0], 64u), (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    enum ggml_status st = dispatch_cpy_like_3d(
        bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
        tensor_va(src0), base_d,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
    if (st != GGML_STATUS_SUCCESS) {
        return st;
    }

    const uint64_t base_d1 = base_d + (uint64_t)src0->ne[dim] * dst->nb[dim];
    return dispatch_cpy_like_3d(
        bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
        tensor_va(src1), base_d1,
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
        dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
    );
}

static bool cpy_map_reshaped_dst_strides(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    uint64_t d_nb[4]
) {
    if (ggml_nelements(src0) != ggml_nelements(dst)) {
        return false;
    }
    const uint64_t esz = (uint64_t)ggml_type_size(dst->type);
    if (dst->ne[0] > 1 && dst->nb[0] != esz) {
        return false;
    }

    int64_t  blk_ne[4];
    uint64_t blk_nb[4];
    int n_blk = 0;
    for (int i = 0; i < 4; i++) {
        if (dst->ne[i] <= 1) {
            continue;
        }
        const uint64_t cur_nb = (i == 0) ? esz : (uint64_t)dst->nb[i];
        if (n_blk > 0 && cur_nb == blk_nb[n_blk - 1] * (uint64_t)blk_ne[n_blk - 1]) {
            blk_ne[n_blk - 1] *= dst->ne[i];
        } else {
            blk_ne[n_blk] = dst->ne[i];
            blk_nb[n_blk] = cur_nb;
            n_blk++;
        }
    }

    int bi = 0;
    int64_t  rem = (n_blk > 0) ? blk_ne[0] : 1;
    uint64_t cur = (n_blk > 0) ? blk_nb[0] : esz;
    for (int i = 0; i < 4; i++) {
        const int64_t n = src0->ne[i];
        if (n <= 1) {
            d_nb[i] = (i == 0) ? esz : 0u;
            continue;
        }
        if (bi >= n_blk || rem < n || (rem % n) != 0) {
            return false;
        }
        d_nb[i] = cur;
        cur *= (uint64_t)n;
        rem /= n;
        if (rem == 1) {
            bi++;
            if (bi < n_blk) {
                rem = blk_ne[bi];
                cur = blk_nb[bi];
            }
        }
    }
    return bi == n_blk;
}

bool cpy_is_kv_quant(enum ggml_type t) {
    return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1 ||
           t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q5_1;
}

bool cpy_is_scalar_float(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

static struct spasm_kslot * cpy_select_direct_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type st,
    enum ggml_type dt,
    bool * out_is_qblk
) {
    *out_is_qblk = false;
    if ((st == GGML_TYPE_F32 && dt == GGML_TYPE_F32) ||
        (st == GGML_TYPE_I32 && dt == GGML_TYPE_I32)) {
        return SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32");
    }
    if ((st == GGML_TYPE_F16  && dt == GGML_TYPE_F16)  ||
        (st == GGML_TYPE_BF16 && dt == GGML_TYPE_BF16) ||
        (st == GGML_TYPE_I16  && dt == GGML_TYPE_I16)) {
        return SPASM_KD(bctx, "cpy_scalar", "OP=b16_b16");
    }
    if (st == GGML_TYPE_I8 && dt == GGML_TYPE_I8) {
        return SPASM_KD(bctx, "cpy_scalar", "OP=b8_b8");
    }
    if (st == GGML_TYPE_I32  && dt == GGML_TYPE_F32)  return SPASM_KD(bctx, "cpy_scalar", "OP=i32_f32");
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_I32)  return SPASM_KD(bctx, "cpy_scalar", "OP=f32_i32");
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_F16)  return SPASM_KD(bctx, "cpy_scalar", "OP=f32_f16");
    if (st == GGML_TYPE_F16  && dt == GGML_TYPE_F32)  return SPASM_KD(bctx, "cpy_scalar", "OP=f16_f32");
    if (st == GGML_TYPE_F32  && dt == GGML_TYPE_BF16) return SPASM_KD(bctx, "cpy_scalar", "OP=f32_bf16");
    if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F32)  return SPASM_KD(bctx, "cpy_scalar", "OP=bf16_f32");
    if (st == GGML_TYPE_F16  && dt == GGML_TYPE_BF16) return SPASM_KD(bctx, "cpy_scalar", "OP=f16_bf16");
    if (st == GGML_TYPE_BF16 && dt == GGML_TYPE_F16)  return SPASM_KD(bctx, "cpy_scalar", "OP=bf16_f16");
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q8_0) { *out_is_qblk = true; return SPASM_K(bctx, "cpy_f32_q8_0"); }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q4_0) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q4_0"); }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q4_1) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q4_1"); }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q5_0) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q5_0"); }
    if (st == GGML_TYPE_F32 && dt == GGML_TYPE_Q5_1) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_f32_q45", "QUANT=q5_1"); }
    if (st == GGML_TYPE_Q8_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return SPASM_K(bctx, "cpy_q8_0_f32"); }
    if (st == GGML_TYPE_Q4_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q4_0"); }
    if (st == GGML_TYPE_Q4_1 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q4_1"); }
    if (st == GGML_TYPE_Q5_0 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q5_0"); }
    if (st == GGML_TYPE_Q5_1 && dt == GGML_TYPE_F32) { *out_is_qblk = true; return SPASM_KD(bctx, "cpy_q45_f32", "QUANT=q5_1"); }
    return NULL;
}

static enum ggml_status op_cpy_raw_bytes_3d(
    struct spasm_ggml_backend_ctx * bctx,
    uint64_t base_s,
    uint64_t base_d,
    size_t row_bytes,
    int64_t ne1, int64_t ne2, int64_t ne3,
    uint64_t s_nb1, uint64_t s_nb2, uint64_t s_nb3,
    uint64_t d_nb1, uint64_t d_nb2, uint64_t d_nb3
) {
    if ((row_bytes % 2u) == 0u) {
        return dispatch_cpy_like_3d(
            bctx, SPASM_KD(bctx, "cpy_scalar", "OP=b16_b16"),
            base_s, base_d,
            (int64_t)(row_bytes / 2u), ne1, ne2, ne3,
            2u, s_nb1, s_nb2, s_nb3,
            2u, d_nb1, d_nb2, d_nb3
        );
    }
    return dispatch_cpy_like_3d(
        bctx, SPASM_KD(bctx, "cpy_scalar", "OP=b8_b8"),
        base_s, base_d,
        (int64_t)row_bytes, ne1, ne2, ne3,
        1u, s_nb1, s_nb2, s_nb3,
        1u, d_nb1, d_nb2, d_nb3
    );
}

enum ggml_status op_cpy(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);

    /* Same-type quantized raw block copy (handles all quantized formats) */
    if (src0->type == dst->type && ggml_is_quantized(src0->type)) {
        const size_t total_bytes = ggml_nbytes(dst);
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
            if (src0->type == GGML_TYPE_Q8_0) {
                const uint32_t n_blks = (uint32_t)(n_elem / 32);
                struct ka_cpy ka = {
                    .ptr_src = base_s, .ptr_dst = base_d, .n = n_blks,
                    .src_nb0 = 34u, .dst_nb0 = 34u,
                };
                return dispatch_async(bctx, SPASM_K(bctx, "cpy_q8_0_q8_0"),
                                      (((n_blks + 15u) / 16u) * 64u), 1u, 1u, 64u, 1u, 1u,
                                      0u, &ka, sizeof(ka));
            }
            return op_cpy_raw_bytes_3d(bctx, base_s, base_d, total_bytes, 1, 1, 1, 0, 0, 0, 0, 0, 0);
        }
        if (ggml_is_contiguous(dst)) {
            const size_t rb = ggml_row_size(src0->type, src0->ne[0]);
            const uint64_t d_nb1 = (uint64_t)rb;
            const uint64_t d_nb2 = d_nb1 * (uint64_t)src0->ne[1];
            const uint64_t d_nb3 = d_nb2 * (uint64_t)src0->ne[2];
            return op_cpy_raw_bytes_3d(
                bctx, base_s, base_d, rb, src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[1], src0->nb[2], src0->nb[3], d_nb1, d_nb2, d_nb3);
        }
        if (ggml_are_same_shape(src0, dst)) {
            const size_t rb = ggml_row_size(src0->type, src0->ne[0]);
            return op_cpy_raw_bytes_3d(
                bctx, base_s, base_d, rb, src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[1], src0->nb[2], src0->nb[3], dst->nb[1], dst->nb[2], dst->nb[3]);
        }
        if (ggml_is_contiguous(src0)) {
            const size_t rb = ggml_row_size(dst->type, dst->ne[0]);
            const uint64_t s_nb1 = (uint64_t)rb;
            const uint64_t s_nb2 = s_nb1 * (uint64_t)dst->ne[1];
            const uint64_t s_nb3 = s_nb2 * (uint64_t)dst->ne[2];
            return op_cpy_raw_bytes_3d(
                bctx, base_s, base_d, rb, dst->ne[1], dst->ne[2], dst->ne[3],
                s_nb1, s_nb2, s_nb3, dst->nb[1], dst->nb[2], dst->nb[3]);
        }
        /* Both non-contiguous and different shape: 2-step via contiguous scratch */
        if (!claim_q8_1_scratch(bctx, total_bytes)) {
            return GGML_STATUS_FAILED;
        }
        bctx->q8_1_valid = false;
        const uint64_t tmp_va = bctx->q8_1_scratch_va;
        const size_t rb_s = ggml_row_size(src0->type, src0->ne[0]);
        const uint64_t t_nb1_s = (uint64_t)rb_s;
        const uint64_t t_nb2_s = t_nb1_s * (uint64_t)src0->ne[1];
        const uint64_t t_nb3_s = t_nb2_s * (uint64_t)src0->ne[2];
        enum ggml_status st = op_cpy_raw_bytes_3d(
            bctx, base_s, tmp_va, rb_s, src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[1], src0->nb[2], src0->nb[3], t_nb1_s, t_nb2_s, t_nb3_s);
        if (st != GGML_STATUS_SUCCESS) return st;
        bctx->next_no_barrier = false;
        const size_t rb_d = ggml_row_size(dst->type, dst->ne[0]);
        const uint64_t t_nb1_d = (uint64_t)rb_d;
        const uint64_t t_nb2_d = t_nb1_d * (uint64_t)dst->ne[1];
        const uint64_t t_nb3_d = t_nb2_d * (uint64_t)dst->ne[2];
        return op_cpy_raw_bytes_3d(
            bctx, tmp_va, base_d, rb_d, dst->ne[1], dst->ne[2], dst->ne[3],
            t_nb1_d, t_nb2_d, t_nb3_d, dst->nb[1], dst->nb[2], dst->nb[3]);
    }

    /* Two-step bridge for F16/BF16 <-> KV quant (Q8_0/Q4_0/Q4_1/Q5_0/Q5_1) via F32 scratch */
    if ((cpy_is_scalar_float(src0->type) && src0->type != GGML_TYPE_F32 && cpy_is_kv_quant(dst->type)) ||
        (cpy_is_kv_quant(src0->type) && cpy_is_scalar_float(dst->type) && dst->type != GGML_TYPE_F32)) {
        const size_t f32_bytes = (size_t)n_elem * sizeof(float);
        if (!claim_q8_1_scratch(bctx, f32_bytes)) {
            return GGML_STATUS_FAILED;
        }
        bctx->q8_1_valid = false;
        const uint64_t tmp_va = bctx->q8_1_scratch_va;
        bool is_q1 = false, is_q2 = false;
        struct spasm_kslot * k1 = cpy_select_direct_kernel(bctx, src0->type, GGML_TYPE_F32, &is_q1);
        struct spasm_kslot * k2 = cpy_select_direct_kernel(bctx, GGML_TYPE_F32, dst->type, &is_q2);
        if (!k1 || !k2) return GGML_STATUS_FAILED;
        const uint64_t t1_nb1 = (uint64_t)src0->ne[0] * 4u;
        const uint64_t t1_nb2 = t1_nb1 * (uint64_t)src0->ne[1];
        const uint64_t t1_nb3 = t1_nb2 * (uint64_t)src0->ne[2];
        enum ggml_status st = dispatch_cpy_like_3d(
            bctx, k1, base_s, tmp_va,
            is_q1 ? (src0->ne[0] / 32) : src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            4u, t1_nb1, t1_nb2, t1_nb3);
        if (st != GGML_STATUS_SUCCESS) return st;
        bctx->next_no_barrier = false;
        const uint64_t t2_nb1 = (uint64_t)dst->ne[0] * 4u;
        const uint64_t t2_nb2 = t2_nb1 * (uint64_t)dst->ne[1];
        const uint64_t t2_nb3 = t2_nb2 * (uint64_t)dst->ne[2];
        return dispatch_cpy_like_3d(
            bctx, k2, tmp_va, base_d,
            is_q2 ? (dst->ne[0] / 32) : dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
            4u, t2_nb1, t2_nb2, t2_nb3,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    }

    bool is_qblk = false;
    struct spasm_kslot * kern = cpy_select_direct_kernel(bctx, src0->type, dst->type, &is_qblk);
    if (!kern) {
        return GGML_STATUS_FAILED;
    }

    /* Fast path: both contiguous */
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const bool vec_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) ||
            (((base_s | base_d) & 15u) == 0u);
        if (kern == SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32") && vec_aligned && n_elem >= 4096 && (n_elem % 4096) == 0) {
            struct ka_cpy ka = {
                .ptr_src = base_s,
                .ptr_dst = base_d,
                .n       = (uint32_t)n_elem,
            };
            return dispatch_async(
                bctx, SPASM_K(bctx, "cpy_f32_vec"),
                (uint32_t)(n_elem / 4096) * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
        const uint32_t n_units = is_qblk ? (uint32_t)(n_elem / 32) : (uint32_t)n_elem;
        const bool is_q8_4l = (kern == SPASM_K(bctx, "cpy_f32_q8_0") || kern == SPASM_K(bctx, "cpy_q8_0_f32"));
        const uint32_t gx = is_qblk
            ? (is_q8_4l ? (((n_units + 15u) / 16u) * 64u) : (((n_units + 3u) / 4u) * 64u))
            : align_up_u32(n_units, 64u);
        struct ka_cpy ka = {
            .ptr_src = base_s,
            .ptr_dst = base_d,
            .n       = n_units,
            .src_nb0 = (uint32_t)ggml_type_size(src0->type),
            .dst_nb0 = (uint32_t)ggml_type_size(dst->type),
            .src_nb1 = 0u, .dst_nb1 = 0u, .src_nb2 = 0u, .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        return dispatch_async(bctx, kern, gx, 1u, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
    }

    const bool qblk_dim0_ok = !is_qblk || (
        src0->nb[0] == ggml_type_size(src0->type) &&
        dst->nb[0]  == ggml_type_size(dst->type) &&
        (src0->ne[0] % 32) == 0 && (dst->ne[0] % 32) == 0);

    if (qblk_dim0_ok && ggml_is_contiguous(dst)) {
        const int64_t  ne0   = src0->ne[0];
        const int64_t  ne1   = src0->ne[1];
        const int64_t  ne2   = src0->ne[2];
        const int64_t  ne3   = src0->ne[3];
        const uint64_t d_nb0 = (uint64_t)ggml_type_size(dst->type);
        const uint64_t d_nb1 = (uint64_t)ggml_row_size(dst->type, ne0);
        const uint64_t d_nb2 = d_nb1 * (uint64_t)ne1;
        const uint64_t d_nb3 = d_nb2 * (uint64_t)ne2;
        return dispatch_cpy_like_3d(
            bctx, kern,
            base_s, base_d,
            is_qblk ? (ne0 / 32) : ne0, ne1, ne2, ne3,
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            d_nb0, d_nb1, d_nb2, d_nb3
        );
    }

    if (qblk_dim0_ok && ggml_are_same_shape(src0, dst)) {
        const int64_t ne0 = src0->ne[0];
        return dispatch_cpy_like_3d(
            bctx, kern,
            base_s, base_d,
            is_qblk ? (ne0 / 32) : ne0, src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3]
        );
    }

    if (qblk_dim0_ok && ggml_is_contiguous(src0)) {
        const int64_t  ne0   = dst->ne[0];
        const int64_t  ne1   = dst->ne[1];
        const int64_t  ne2   = dst->ne[2];
        const int64_t  ne3   = dst->ne[3];
        const uint64_t s_nb0 = (uint64_t)ggml_type_size(src0->type);
        const uint64_t s_nb1 = (uint64_t)ggml_row_size(src0->type, ne0);
        const uint64_t s_nb2 = s_nb1 * (uint64_t)ne1;
        const uint64_t s_nb3 = s_nb2 * (uint64_t)ne2;
        return dispatch_cpy_like_3d(
            bctx, kern,
            base_s, base_d,
            is_qblk ? (ne0 / 32) : ne0, ne1, ne2, ne3,
            s_nb0, s_nb1, s_nb2, s_nb3,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]
        );
    }

    uint64_t d_nb[4];
    if (!is_qblk && cpy_map_reshaped_dst_strides(src0, dst, d_nb)) {
        return dispatch_cpy_like_3d(
            bctx, kern,
            base_s, base_d,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            d_nb[0], d_nb[1], d_nb[2], d_nb[3]
        );
    }

    /* General 4D non-contiguous src + non-contiguous dst (different shapes or strided dim0): 2-step via contiguous scratch */
    const enum ggml_type mid_t = is_qblk ? GGML_TYPE_F32 : dst->type;
    const size_t mid_bytes = (size_t)n_elem * ggml_type_size(mid_t);
    if (!claim_q8_1_scratch(bctx, mid_bytes)) {
        return GGML_STATUS_FAILED;
    }
    bctx->q8_1_valid = false;
    const uint64_t tmp_va = bctx->q8_1_scratch_va;
    bool is_q1 = false, is_q2 = false;
    struct spasm_kslot * k1 = cpy_select_direct_kernel(bctx, src0->type, mid_t, &is_q1);
    struct spasm_kslot * k2 = cpy_select_direct_kernel(bctx, mid_t, dst->type, &is_q2);
    if (!k1 || !k2) {
        return GGML_STATUS_FAILED;
    }
    const uint64_t m_sz   = (uint64_t)ggml_type_size(mid_t);
    const uint64_t m1_nb1 = (uint64_t)src0->ne[0] * m_sz;
    const uint64_t m1_nb2 = m1_nb1 * (uint64_t)src0->ne[1];
    const uint64_t m1_nb3 = m1_nb2 * (uint64_t)src0->ne[2];
    enum ggml_status st = dispatch_cpy_like_3d(
        bctx, k1, base_s, tmp_va,
        is_q1 ? (src0->ne[0] / 32) : src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        m_sz, m1_nb1, m1_nb2, m1_nb3);
    if (st != GGML_STATUS_SUCCESS) {
        return st;
    }
    bctx->next_no_barrier = false;
    const uint64_t m2_nb1 = (uint64_t)dst->ne[0] * m_sz;
    const uint64_t m2_nb2 = m2_nb1 * (uint64_t)dst->ne[1];
    const uint64_t m2_nb3 = m2_nb2 * (uint64_t)dst->ne[2];
    return dispatch_cpy_like_3d(
        bctx, k2, tmp_va, base_d,
        is_q2 ? (dst->ne[0] / 32) : dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        m_sz, m2_nb1, m2_nb2, m2_nb3,
        dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
}

enum ggml_status op_norm_f32_ex(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * norm_node,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern,
    float post_scale
) {
    const struct ggml_tensor * src0 = norm_node->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)src0->ne[0];
    const uint32_t nrows    = (uint32_t)src0->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_s   = tensor_va(src0);
    const uint64_t base_d   = tensor_va(dst);

    uint32_t eff_nrows   = nrows;
    int64_t  eff_ne2     = src0->ne[2];
    int64_t  eff_ne3     = src0->ne[3];
    size_t   eff_src_nb1 = src0->nb[1];
    size_t   eff_dst_nb1 = dst->nb[1];
    size_t   eff_src_nb2 = src0->nb[2];
    size_t   eff_dst_nb2 = dst->nb[2];

    /* Collapse [ne0, 1, ne2, ne3] or contiguous-dim12 when ne2 > 65535 into grid.x (single dispatch) */
    if (eff_ne2 > 65535 &&
        eff_src_nb2 <= (size_t)UINT32_MAX && eff_dst_nb2 <= (size_t)UINT32_MAX) {
        if (eff_nrows == 1u && (uint64_t)eff_ne2 <= (uint64_t)UINT32_MAX / 256u) {
            eff_nrows   = (uint32_t)eff_ne2;
            eff_src_nb1 = eff_src_nb2;
            eff_dst_nb1 = eff_dst_nb2;
            eff_ne2     = 1;
            eff_src_nb2 = 0;
            eff_dst_nb2 = 0;
        } else if (src0->nb[2] == (size_t)src0->ne[1] * src0->nb[1] &&
                   dst->nb[2]  == (size_t)dst->ne[1]  * dst->nb[1] &&
                   (uint64_t)src0->ne[1] * (uint64_t)src0->ne[2] <= (uint64_t)UINT32_MAX / 256u) {
            eff_nrows   = (uint32_t)(src0->ne[1] * src0->ne[2]);
            eff_ne2     = 1;
            eff_src_nb2 = 0;
            eff_dst_nb2 = 0;
        }
    }

    /* Collapse [ne0, 1, 1, ne3] or contiguous-dim123 when ne3 > 65535 into grid.x (single dispatch) */
    if (eff_ne3 > 65535 &&
        src0->nb[3] <= (size_t)UINT32_MAX && dst->nb[3] <= (size_t)UINT32_MAX) {
        if (eff_nrows == 1u && eff_ne2 == 1 && (uint64_t)eff_ne3 <= (uint64_t)UINT32_MAX / 256u) {
            eff_nrows   = (uint32_t)eff_ne3;
            eff_src_nb1 = src0->nb[3];
            eff_dst_nb1 = dst->nb[3];
            eff_ne3     = 1;
        }
    }

    /* Collapse 4D [ne0, ne1, 1, ne3] or contiguous-dim12 [ne0, ne1, ne2, ne3] into a single 2D dispatch */
    if (eff_ne3 > 1 && eff_ne3 <= 65535 &&
        src0->nb[3] <= (size_t)UINT32_MAX && dst->nb[3] <= (size_t)UINT32_MAX) {
        if (eff_ne2 == 1) {
            eff_ne2     = eff_ne3;
            eff_ne3     = 1;
            eff_src_nb2 = src0->nb[3];
            eff_dst_nb2 = dst->nb[3];
        } else if (src0->nb[2] == (size_t)src0->ne[1] * src0->nb[1] &&
                   dst->nb[2]  == (size_t)dst->ne[1]  * dst->nb[1] &&
                   (uint64_t)src0->ne[1] * (uint64_t)src0->ne[2] <= (uint64_t)UINT32_MAX / 256u) {
            eff_nrows   = (uint32_t)(src0->ne[1] * src0->ne[2]);
            eff_ne2     = eff_ne3;
            eff_ne3     = 1;
            eff_src_nb2 = src0->nb[3];
            eff_dst_nb2 = dst->nb[3];
        }
    }

    const bool can_2d =
        eff_ne2 <= 65535 &&
        eff_src_nb2 <= (size_t)UINT32_MAX &&
        eff_dst_nb2 <= (size_t)UINT32_MAX;

    const bool norm_vec4_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) || (
        ((base_s | base_d) & 15u) == 0u &&
        (eff_nrows <= 1u || ((eff_src_nb1 | eff_dst_nb1) & 15u) == 0u) &&
        (eff_ne2 <= 1 || ((eff_src_nb2 | eff_dst_nb2) & 15u) == 0u) &&
        (eff_ne3 <= 1 || ((src0->nb[3] | dst->nb[3]) & 15u) == 0u)
    );
    const uint32_t force_scalar = norm_vec4_aligned ? 0u : 1u;

    const bool use_rms_w32 = (kern == SPASM_K(bctx, "rms_norm_f32") && (!norm_vec4_aligned || ne00 <= 512u || (eff_nrows <= 4u && ne00 <= 4096u)));
    struct spasm_kslot * dispatch_kern = use_rms_w32 ? SPASM_K(bctx, "rms_norm_f32_w32") : kern;
    const uint32_t wg_x = use_rms_w32 ? 128u : ((kern == SPASM_K(bctx, "rms_norm_f32")) ? 256u : 32u);
    const uint32_t gx   = use_rms_w32 ? (((eff_nrows + 3u) / 4u) * 128u) : (eff_nrows * wg_x);

    for (int64_t i3 = 0; i3 < eff_ne3; i3++) {
        if (can_2d) {
            struct ka_rms_norm ka = {
                .ptr_src    = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst    = base_d + (uint64_t)i3 * dst->nb[3],
                .ne00       = ne00,
                .eps        = eps,
                .src_nb1    = (uint32_t)eff_src_nb1,
                .dst_nb1    = (uint32_t)eff_dst_nb1,
                .inv_ne00   = inv_ne00,
                .src_nb2    = (uint32_t)eff_src_nb2,
                .dst_nb2    = (uint32_t)eff_dst_nb2,
                .pad        = eff_nrows,
                .post_scale = post_scale,
                .pad2       = {force_scalar, 0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, (uint32_t)eff_ne2, 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < eff_ne2; i2++) {
            struct ka_rms_norm ka = {
                .ptr_src    = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst    = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00       = ne00,
                .eps        = eps,
                .src_nb1    = (uint32_t)src0->nb[1],
                .dst_nb1    = (uint32_t)dst->nb[1],
                .inv_ne00   = inv_ne00,
                .src_nb2    = 0u,
                .dst_nb2    = 0u,
                .pad        = nrows,
                .post_scale = post_scale,
                .pad2       = {force_scalar, 0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, 1u, 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_norm_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern
) {
    return op_norm_f32_ex(bctx, dst, dst, kern, 1.0f);
}

enum ggml_status op_l2_norm_clip_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst,
    float eps,
    float out_scale
) {
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_l2_norm_clip ka = {
        .ptr_src   = tensor_va(src),
        .ptr_w     = w ? tensor_va(w) : 0u,
        .ptr_dst   = tensor_va(dst),
        .ne00      = (uint32_t)src->ne[0],
        .eps       = eps,
        .out_scale = out_scale,
        .src_nb1   = (uint32_t)src->nb[1],
        .src_nb2   = (uint32_t)src->nb[2],
        .w_nb1     = (w && w->ne[1] > 1) ? (uint32_t)w->nb[1] : 0u,
        .w_nb2     = (w && w->ne[2] > 1) ? (uint32_t)w->nb[2] : 0u,
        .dst_nb1   = (uint32_t)dst->nb[1],
        .dst_nb2   = (uint32_t)dst->nb[2],
        .pad       = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "l2_norm_clip_f32"),
        (uint32_t)dst->ne[1] * 32u, (uint32_t)dst->ne[2], 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_inkling_conv_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * past,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * cell,
    const struct ggml_tensor * w,
    const struct ggml_tensor * dyn,
    const struct ggml_tensor * res,
    struct ggml_tensor * dst,
    float inv_sqrt,
    uint32_t head_shift
) {
    const uint32_t n_ch = (uint32_t)past->ne[1];
    if (n_ch == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_inkling_conv ka = {
        .ptr_past   = tensor_va(past),
        .ptr_cur    = tensor_va(cur),
        .ptr_cell   = tensor_va(cell),
        .ptr_w      = tensor_va(w),
        .ptr_dyn    = dyn ? tensor_va(dyn) : 0u,
        .ptr_res    = res ? tensor_va(res) : 0u,
        .ptr_dst    = tensor_va(dst),
        .n_ch       = n_ch,
        .inv_sqrt   = inv_sqrt,
        .head_shift = head_shift,
        .past_nb1   = (uint32_t)past->nb[1],
        .w_nb1      = (uint32_t)w->nb[1],
        .pad        = 0u,
    };
    const uint32_t gx = ((n_ch + 63u) / 64u) * 64u;
    return dispatch_async(
        bctx, SPASM_K(bctx, "inkling_conv_f32"),
        gx, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status spasm_copy_f32_va(
    struct spasm_ggml_backend_ctx * bctx,
    uint64_t src_va,
    uint64_t dst_va,
    size_t n_elem
) {
    if (n_elem == 0u || src_va == dst_va) {
        return GGML_STATUS_SUCCESS;
    }
    const bool vec_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) ||
        (((src_va | dst_va) & 15u) == 0u);
    if (vec_aligned && n_elem >= 4096u && (n_elem % 4096u) == 0u && SPASM_K(bctx, "cpy_f32_vec")) {
        struct ka_cpy cka = {
            .ptr_src = src_va,
            .ptr_dst = dst_va,
            .n       = (uint32_t)n_elem,
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "cpy_f32_vec"),
            (uint32_t)(n_elem / 4096u) * 256u, 1u, 1u,
            256u, 1u, 1u,
            0u, &cka, sizeof(cka)
        );
    }
    struct ka_cpy cka = {
        .ptr_src = src_va,
        .ptr_dst = dst_va,
        .n       = (uint32_t)n_elem,
        .src_nb0 = (uint32_t)sizeof(float),
        .dst_nb0 = (uint32_t)sizeof(float),
        .src_nb1 = 0u, .dst_nb1 = 0u, .src_nb2 = 0u, .dst_nb2 = 0u,
        .pad     = {0, 0, 0, 0, 0},
    };
    return dispatch_async(
        bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
        align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &cka, sizeof(cka)
    );
}

enum ggml_status op_inkling_ctrl_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * msg,
    const struct ggml_tensor * f_raw,
    const struct ggml_tensor * g_raw,
    struct ggml_tensor * dst,
    bool use_tmp
) {
    const uint64_t n = (uint64_t)ggml_nelements(dst);
    if (n == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t dst_va = tensor_va(dst);
    if (use_tmp) {
        if (!ensure_src1_f32_scratch(bctx, (size_t)n * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    const uint32_t d      = (uint32_t)dst->ne[0];
    const uint32_t n_rows = (uint32_t)dst->ne[1];
    struct ka_inkling_ctrl ka = {
        .ptr_cur = tensor_va(cur),
        .ptr_msg = tensor_va(msg),
        .ptr_f   = tensor_va(f_raw),
        .ptr_g   = tensor_va(g_raw),
        .ptr_dst = dst_va,
        .d       = d,
        .cur_nb1 = (uint32_t)cur->nb[1],
        .msg_nb1 = (uint32_t)msg->nb[1],
        .dst_nb1 = (uint32_t)dst->nb[1],
        .pad     = {0u, 0u},
    };
    const uint32_t gx = ((d + 63u) / 64u) * 64u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "inkling_ctrl_f32"),
        gx, n_rows, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp) {
        return st;
    }
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), (size_t)n);
}

enum ggml_status op_inkling_ctrl_down_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * msg,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst,
    float eps
) {
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const bool cur_strided = (cur->op == GGML_OP_VIEW && cur->ne[0] == 1 && cur->ne[1] > 1);
    const bool msg_strided = (msg->op == GGML_OP_VIEW && msg->ne[0] == 1 && msg->ne[1] > 1);
    const uint32_t d       = (uint32_t)(cur_strided ? cur->ne[1] : cur->ne[0]);
    const uint32_t r       = (uint32_t)dst->ne[0];
    const uint32_t n       = (uint32_t)dst->ne[1];
    const uint32_t cur_nb0 = cur_strided ? (uint32_t)cur->nb[1] : 4u;
    const uint32_t msg_nb0 = msg_strided ? (uint32_t)msg->nb[1] : 4u;
    struct ka_inkling_ctrl_down ka = {
        .ptr_cur = tensor_va(cur),
        .ptr_msg = tensor_va(msg),
        .ptr_w   = tensor_va(w),
        .ptr_dst = tensor_va(dst),
        .d       = d,
        .eps     = eps,
        .inv_d   = 1.0f / (float)d,
        .w_nb1   = (uint32_t)w->nb[1],
        .cur_nb1 = (uint32_t)cur->nb[2],
        .msg_nb1 = (uint32_t)msg->nb[2],
        .dst_nb1 = (uint32_t)dst->nb[1],
        .pad     = (cur_nb0 & 0xffffu) | ((msg_nb0 & 0xffffu) << 16),
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "inkling_ctrl_down_f32"),
        r * 64u, n, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_inkling_ctrl_apply_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * msg,
    const struct ggml_tensor * gate,
    const struct ggml_tensor * w_gain,
    const struct ggml_tensor * w_forget,
    struct ggml_tensor * dst,
    bool use_tmp
) {
    const size_t n_elem = (size_t)ggml_nelements(dst);
    if (n_elem == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t dst_va = tensor_va(dst);
    if (use_tmp) {
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    const bool cur_strided = (cur->op == GGML_OP_VIEW && cur->ne[0] == 1 && cur->ne[1] > 1);
    const bool msg_strided = (msg->op == GGML_OP_VIEW && msg->ne[0] == 1 && msg->ne[1] > 1);
    const uint32_t d = (uint32_t)dst->ne[0];
    const uint32_t n = (uint32_t)dst->ne[1];
    struct ka_inkling_ctrl_apply ka = {
        .ptr_cur  = tensor_va(cur),
        .ptr_msg  = tensor_va(msg),
        .ptr_gate = tensor_va(gate),
        .ptr_wg   = tensor_va(w_gain),
        .ptr_wf   = tensor_va(w_forget),
        .ptr_dst  = dst_va,
        .d        = d,
        .cur_nb1  = (uint32_t)(cur_strided ? cur->nb[2] : cur->nb[1]),
        .msg_nb1  = (uint32_t)(msg_strided ? msg->nb[2] : msg->nb[1]),
        .dst_nb1  = (uint32_t)dst->nb[1],
        .cur_nb0  = cur_strided ? (uint32_t)cur->nb[1] : 4u,
        .msg_nb0  = msg_strided ? (uint32_t)msg->nb[1] : 4u,
        .pad      = { 0u, 0u },
    };
    const uint32_t gx = ((d + 15u) / 16u) * 128u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "inkling_ctrl_apply_f32"),
        gx, n, 1u,
        128u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp) {
        return st;
    }
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), n_elem);
}

enum ggml_status op_inkling_rel_bias_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * w,
    const struct ggml_tensor * r,
    const struct ggml_tensor * sink,
    struct ggml_tensor * dst
) {
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t m_src = (uint32_t)w->ne[1];
    const uint32_t h     = (uint32_t)dst->ne[1];
    const uint32_t n     = (uint32_t)dst->ne[2];
    struct ka_inkling_rel_bias ka = {
        .ptr_w    = tensor_va(w),
        .ptr_r    = tensor_va(r),
        .ptr_sink = sink ? tensor_va(sink) : 0u,
        .ptr_dst  = tensor_va(dst),
        .m_src    = m_src,
        .r_nb1    = (uint32_t)r->nb[1],
        .r_nb2    = (uint32_t)r->nb[2],
        .s_nb1    = sink ? (uint32_t)sink->nb[1] : 0u,
        .s_nb2    = sink ? (uint32_t)sink->nb[2] : 0u,
        .d_nb1    = (uint32_t)dst->nb[1],
        .d_nb2    = (uint32_t)dst->nb[2],
        .pad      = sink ? 1u : 0u,
    };
    const uint32_t gx = ((m_src + 1u + 15u) / 16u) * 64u;
    return dispatch_async(
        bctx, SPASM_K(bctx, "inkling_rel_bias_f32"),
        gx, h, n,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_ssm_conv_state_silu_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * past,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * w,
    struct ggml_tensor * state_dst,
    struct ggml_tensor * dst,
    uint32_t do_silu
) {
    const uint32_t d = (uint32_t)w->ne[1];
    if (d == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t n_vec4 = d / 4u;
    struct ka_ssm_conv_state ka = {
        .ptr_past  = tensor_va(past),
        .ptr_cur   = tensor_va(cur),
        .ptr_w     = tensor_va(w),
        .ptr_state = tensor_va(state_dst),
        .ptr_dst   = tensor_va(dst),
        .n_vec4    = n_vec4,
        .do_silu   = do_silu,
        .pad       = { 0u, 0u, 0u, 0u },
    };
    const uint32_t gx = ((n_vec4 + 63u) / 64u) * 64u;
    return dispatch_async(
        bctx, SPASM_K(bctx, "ssm_conv_state_silu_f32"),
        gx, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_ssm_conv_prefill_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * past,
    const struct ggml_tensor * src_q,
    const struct ggml_tensor * src_k,
    const struct ggml_tensor * src_v,
    const struct ggml_tensor * w,
    struct ggml_tensor * state_dst,
    struct ggml_tensor * dst,
    uint32_t do_silu
) {
    const uint32_t D     = (uint32_t)dst->ne[0];
    const uint32_t n_tok = (uint32_t)dst->ne[1];
    if (D == 0u || n_tok == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t d_q  = (uint32_t)src_q->ne[0];
    const uint32_t d_qk = src_k ? (d_q + (uint32_t)src_k->ne[0]) : D;
    struct ka_ssm_conv_prefill ka = {
        .ptr_past  = tensor_va(past),
        .ptr_q     = tensor_va(src_q),
        .ptr_k     = src_k ? tensor_va(src_k) : 0u,
        .ptr_v     = src_v ? tensor_va(src_v) : 0u,
        .ptr_w     = tensor_va(w),
        .ptr_state = tensor_va(state_dst),
        .ptr_dst   = tensor_va(dst),
        .D         = D,
        .d_q       = d_q,
        .d_qk      = d_qk,
        .n_tok     = n_tok,
        .do_silu   = do_silu,
        .pad       = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "ssm_conv_prefill_f32"),
        align_up_u32(D, 32u), 1u, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_dflash2_conv_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * hidden,
    const struct ggml_tensor * dynamic,
    const struct ggml_tensor * base_side,
    struct ggml_tensor * dst,
    uint32_t u0,
    uint32_t u1
) {
    const uint32_t block_size       = u0 & 0xffffu;
    const uint32_t n_blocks         = u0 >> 16;
    const uint32_t n_taps           = u1 & 0xffu;
    const uint32_t k_size           = (u1 >> 8) & 0xffu;
    const uint32_t group_shift_vec4 = (u1 >> 16) & 0xffu;
    const uint32_t side             = (u1 >> 24) & 0x3fu;
    const bool     use_tmp          = (u1 & 0x40000000u) != 0u;
    const bool     use_scratch      = (u1 & 0x80000000u) != 0u;
    const uint32_t h                = (uint32_t)dst->ne[0];
    if (h == 0u || block_size == 0u || n_blocks == 0u || n_taps == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    const size_t n_elem = (size_t)ggml_nelements(dst);
    uint64_t dst_va = tensor_va(dst);
    if (use_tmp) {
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    const uint32_t group_size = 1u << (group_shift_vec4 + 2u);
    const uint32_t n_groups   = h / group_size;
    const uint32_t dyn_nb_tap = n_groups * (uint32_t)sizeof(float);
    const uint32_t dyn_nb_tok = use_scratch
        ? (n_groups * k_size * (uint32_t)sizeof(float))
        : (n_groups * k_size * 2u * (uint32_t)sizeof(float));
    const uint32_t h_bytes    = h * (uint32_t)sizeof(float);
    const uint64_t dyn_va     = use_scratch
        ? bctx->dflash2_dyn_scratch_va
        : (tensor_va(dynamic) + (uint64_t)side * (uint64_t)n_groups * (uint64_t)k_size * (uint64_t)sizeof(float));

    struct ka_dflash2_conv ka = {
        .ptr_hidden       = tensor_va(hidden),
        .ptr_dyn          = dyn_va,
        .ptr_base         = tensor_va(base_side),
        .ptr_dst          = dst_va,
        .h                = h,
        .n_taps           = n_taps,
        .block_size       = block_size,
        .n_blocks         = n_blocks,
        .group_shift_vec4 = group_shift_vec4,
        .dyn_nb_tap       = dyn_nb_tap,
        .dyn_nb_tok       = dyn_nb_tok,
        .h_bytes          = h_bytes,
    };
    const uint32_t n_vec4 = h / 4u;
    const uint32_t gx = ((n_vec4 + 63u) / 64u) * 64u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "dflash2_conv_f32"),
        gx, block_size, n_blocks,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp) {
        return st;
    }
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), n_elem);
}

enum ggml_status op_shared_expert_gate_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cur,
    const struct ggml_tensor * w,
    const struct ggml_tensor * shexp,
    const struct ggml_tensor * moe,
    struct ggml_tensor * dst,
    bool use_tmp
) {
    const size_t n_elem = (size_t)ggml_nelements(dst);
    if (n_elem == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t dst_va = tensor_va(dst);
    if (use_tmp) {
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    const uint32_t n_vec4 = (uint32_t)(dst->ne[0] / 4);
    const uint32_t n_tok  = (uint32_t)dst->ne[1];
    struct ka_shared_expert_gate ka = {
        .ptr_cur   = tensor_va(cur),
        .ptr_w     = tensor_va(w),
        .ptr_shexp = tensor_va(shexp),
        .ptr_moe   = tensor_va(moe),
        .ptr_dst   = dst_va,
        .n_vec4    = n_vec4,
        .cur_nb1   = (uint32_t)cur->nb[1],
        .shexp_nb1 = (uint32_t)shexp->nb[1],
        .moe_nb1   = (uint32_t)moe->nb[1],
        .dst_nb1   = (uint32_t)dst->nb[1],
        .pad       = 0u,
    };
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "shared_expert_gate_f32"),
        64u, n_tok, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp) {
        return st;
    }
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), n_elem);
}

enum ggml_status op_situ_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * gate,
    const struct ggml_tensor * up,
    struct ggml_tensor * dst,
    float inv_beta,
    float beta,
    float inv_lb,
    float lb
) {
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t ptr_qs = 0u;
    uint64_t ptr_ds = 0u;
    const bool want_q8 = (arch_is_rdna(bctx->dev_ctx->arch) || arch_has_gpu_dot4(bctx->dev_ctx->arch)) &&
                         (dst->ne[0] >= 32 && (dst->ne[0] % 32) == 0 &&
                          dst->ne[1] >= 1 && dst->ne[2] >= 1 && dst->ne[2] <= 16 &&
                          dst->ne[3] == 1 && ggml_is_contiguous(dst));
    if (want_q8) {
        const size_t total_cols = (size_t)dst->ne[1] * (size_t)dst->ne[2];
        const size_t qs_bytes   = total_cols * (size_t)dst->ne[0];
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = total_cols * (size_t)(dst->ne[0] / 32) * 8u;
        if (ensure_q8_1_glu_scratch(bctx, ds_off + ds_bytes)) {
            if (bctx->q8_1_glu_valid) {
                bctx->next_no_barrier = false;
            }
            ptr_qs = bctx->q8_1_glu_scratch_va;
            ptr_ds = bctx->q8_1_glu_scratch_va + (uint64_t)ds_off;
        }
    }
    struct ka_situ ka = {
        .ptr_gate = tensor_va(gate),
        .ptr_up   = tensor_va(up),
        .ptr_dst  = tensor_va(dst),
        .ne0      = (uint32_t)dst->ne[0],
        .inv_beta = inv_beta,
        .beta     = beta,
        .inv_lb   = inv_lb,
        .lb       = lb,
        .g_nb1    = (uint32_t)gate->nb[1],
        .g_nb2    = (uint32_t)gate->nb[2],
        .u_nb1    = (uint32_t)up->nb[1],
        .u_nb2    = (uint32_t)up->nb[2],
        .d_nb1    = (uint32_t)dst->nb[1],
        .d_nb2    = (uint32_t)dst->nb[2],
        .ne1      = (uint32_t)dst->ne[1],
        .ptr_qs   = ptr_qs,
        .ptr_ds   = ptr_ds,
        .pad      = {0u, 0u},
    };
    const uint32_t gx = (((uint32_t)dst->ne[0] + 63u) / 64u) * 64u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "situ_f32"),
        gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        if (ptr_qs != 0u) {
            bctx->q8_1_glu_valid = false;
        }
        return st;
    }
    if (ptr_qs != 0u) {
        const uint64_t base_d = tensor_va(dst);
        bctx->q8_1_glu_valid  = true;
        bctx->q8_1_glu_src_lo = base_d;
        bctx->q8_1_glu_src_hi = base_d + q8_1_tensor_va_span(dst);
        bctx->q8_1_glu_k      = (uint32_t)dst->ne[0];
        bctx->q8_1_glu_n      = (uint32_t)dst->ne[1];
        bctx->q8_1_glu_ne12   = (uint32_t)dst->ne[2];
        bctx->q8_1_glu_nb11   = (uint32_t)dst->nb[1];
        bctx->q8_1_glu_nb12   = (uint32_t)dst->nb[2];
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_inkling_mix_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * states,
    const struct ggml_tensor * queries,
    struct ggml_tensor * dst,
    float scale,
    bool use_tmp,
    bool layout_dqn
) {
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t D = (uint32_t)states->ne[0];
    const uint32_t K = (uint32_t)states->ne[1];
    const uint32_t Q = (uint32_t)queries->ne[1];
    const uint32_t N = (uint32_t)dst->ne[2];
    uint64_t dst_va = tensor_va(dst);
    const size_t n_elem = (size_t)ggml_nelements(dst);
    if (use_tmp) {
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    struct ka_inkling_mix ka = {
        .ptr_states  = tensor_va(states),
        .ptr_queries = tensor_va(queries),
        .ptr_dst     = dst_va,
        .D           = D,
        .K           = K,
        .Q           = Q | (layout_dqn ? 0x80000000u : 0u),
        .scale       = scale,
        .s_nb1       = (uint32_t)states->nb[1],
        .s_nb2       = (uint32_t)states->nb[2],
        .q_nb1       = (uint32_t)queries->nb[1],
        .q_nb2       = (queries->ne[2] == 1) ? 0u : (uint32_t)queries->nb[2],
        .o_nb1       = (uint32_t)dst->nb[1],
        .o_nb2       = (uint32_t)dst->nb[2],
    };
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "inkling_mix_f32"),
        256u, N, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp) {
        return st;
    }
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), n_elem);
}

enum ggml_status op_layernorm_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)src0->ne[0];
    const uint32_t nrows    = (uint32_t)src0->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_s   = tensor_va(src0);
    const uint64_t base_d   = tensor_va(dst);
    const uint32_t wg_x     = 256u;
    const uint32_t gx       = nrows * wg_x;

    const bool can_2d_stride =
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d_stride) {
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2 += 65535) {
                const uint32_t chunk2 = (uint32_t)((src0->ne[2] - i2 > 65535) ? 65535 : (src0->ne[2] - i2));
                struct ka_layernorm ka = {
                    .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ne00     = ne00,
                    .eps      = eps,
                    .src_nb0  = (uint32_t)src0->nb[0],
                    .dst_nb0  = (uint32_t)dst->nb[0],
                    .inv_ne00 = inv_ne00,
                    .src_nb1  = (uint32_t)src0->nb[1],
                    .dst_nb1  = (uint32_t)dst->nb[1],
                    .src_nb2  = (uint32_t)src0->nb[2],
                    .dst_nb2  = (uint32_t)dst->nb[2],
                    .pad      = {0u, 0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "norm_f32"),
                    gx, chunk2, 1u,
                    (uint16_t)wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        } else {
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
                struct ka_layernorm ka = {
                    .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ne00     = ne00,
                    .eps      = eps,
                    .src_nb0  = (uint32_t)src0->nb[0],
                    .dst_nb0  = (uint32_t)dst->nb[0],
                    .inv_ne00 = inv_ne00,
                    .src_nb1  = (uint32_t)src0->nb[1],
                    .dst_nb1  = (uint32_t)dst->nb[1],
                    .src_nb2  = 0u,
                    .dst_nb2  = 0u,
                    .pad      = {0u, 0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "norm_f32"),
                    gx, 1u, 1u,
                    (uint16_t)wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_rms_norm_mul(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst,
    float scale
) {
    const struct ggml_tensor * src0 = norm_node->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)src0->ne[0];
    const uint32_t nrows    = (uint32_t)src0->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_s   = tensor_va(src0);
    const uint64_t base_w   = tensor_va(w);
    const uint64_t base_d   = tensor_va(dst);

    const bool can_2d =
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    const uint32_t w_nb1 = (w->ne[1] > 1) ? (uint32_t)w->nb[1] : 0u;

    /* RDNA 3.5 decode/speculative fast path: emit SoA Q8_1 directly into q8_1_scratch
     * (handles both 2D [K, N] and 3D grouped RMSNorm [K, hc, nt] like Qwen4 hc_norm!). */
    const int64_t total_rows_r35 = src0->ne[1] * src0->ne[2];
    if (SPASM_KD(bctx, "rms_norm_mul_q8_1_w64", "IS_ADD=0") != NULL &&
        can_2d &&
        total_rows_r35 >= 1 && total_rows_r35 <= 64 && src0->ne[3] == 1 &&
        ne00 >= 256u && (ne00 % 32u) == 0u &&
        src0->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX) {
        const uint64_t s_end = base_s + (uint64_t)(src0->ne[2] - 1) * (uint64_t)src0->nb[2] + (uint64_t)(nrows - 1u) * (uint64_t)src0->nb[1] + (uint64_t)ne00 * sizeof(float);
        const uint64_t d_end = base_d + (uint64_t)(dst->ne[2] - 1)  * (uint64_t)dst->nb[2]  + (uint64_t)(nrows - 1u) * (uint64_t)dst->nb[1]  + (uint64_t)ne00 * sizeof(float);
        const bool alias_ok = (base_d == base_s && src0->nb[1] == dst->nb[1] && src0->nb[2] == dst->nb[2]) || (d_end <= base_s) || (s_end <= base_d);
        if (alias_ok) {
            const size_t qs_bytes   = (size_t)total_rows_r35 * (size_t)ne00;
            const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
            const size_t ds_bytes   = (size_t)total_rows_r35 * (size_t)(ne00 / 32u) * 8u;
            const size_t need_bytes = ds_off + ds_bytes;
            if (ensure_q8_1_scratch(bctx, need_bytes)) {
                if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
                    bctx->next_no_barrier = false;
                }
                bctx->moe_tiles_valid = false;
                struct ka_rms_norm_mul_q8_1 ka = {
                    .ptr_src  = base_s,
                    .ptr_w    = base_w,
                    .ptr_dst  = base_d,
                    .ptr_qs   = bctx->q8_1_scratch_va,
                    .ptr_ds   = bctx->q8_1_scratch_va + (uint64_t)ds_off,
                    .ne00     = ne00,
                    .eps      = eps,
                    .inv_ne00 = inv_ne00,
                    .scale    = scale,
                    .src_nb1  = (uint32_t)src0->nb[1],
                    .dst_nb1  = (uint32_t)dst->nb[1],
                    .src_nb2  = (uint32_t)src0->nb[2],
                    .dst_nb2  = (uint32_t)dst->nb[2],
                    .w_nb1    = w_nb1,
                    .nrows    = nrows,
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_KD(bctx, "rms_norm_mul_q8_1_w64", "IS_ADD=0"),
                    256u, nrows, (uint32_t)src0->ne[2],
                    256u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    bctx->q8_1_valid = false;
                    return st;
                }
                bctx->q8_1_valid  = true;
                bctx->q8_1_src_lo = base_d;
                bctx->q8_1_src_hi = base_d + q8_1_tensor_va_span(dst);
                bctx->q8_1_k      = ne00;
                bctx->q8_1_n      = nrows;
                bctx->q8_1_ne12   = (uint32_t)src0->ne[2];
                bctx->q8_1_nb11   = (uint32_t)dst->nb[1];
                bctx->q8_1_nb12   = (uint32_t)dst->nb[2];
                return GGML_STATUS_SUCCESS;
            }
        }
    }
    const bool use_rms_mul_w32 = (ne00 <= 512u);
    struct spasm_kslot * dispatch_kern = use_rms_mul_w32 ? SPASM_K(bctx, "rms_norm_mul_f32_w32") : SPASM_K(bctx, "rms_norm_mul_f32");
    const uint32_t wg_x = use_rms_mul_w32 ? 128u : 256u;
    const uint32_t gx   = use_rms_mul_w32 ? (((nrows + 3u) / 4u) * 128u) : (nrows * 256u);

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            struct ka_rms_norm_mul ka = {
                .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_w    = base_w,
                .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = (uint32_t)src0->nb[2],
                .dst_nb2  = (uint32_t)dst->nb[2],
                .scale    = scale,
                .w_nb1    = w_nb1,
                .pad0     = nrows,
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, (uint32_t)src0->ne[2], 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            struct ka_rms_norm_mul ka = {
                .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_w    = base_w,
                .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00     = ne00,
                .eps      = eps,
                .src_nb1  = (uint32_t)src0->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .inv_ne00 = inv_ne00,
                .src_nb2  = 0u,
                .dst_nb2  = 0u,
                .scale    = scale,
                .w_nb1    = w_nb1,
                .pad0     = nrows,
            };
            enum ggml_status st = dispatch_async(
                bctx, dispatch_kern,
                gx, 1u, 1u,
                (uint16_t)wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_add_rms_norm_mul(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * add_node,
    struct ggml_tensor * add_out_node,
    const struct ggml_tensor * scale_tensor,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor * w,
    struct ggml_tensor * norm_dst
) {
    const struct ggml_tensor * src_a = add_node->src[0];
    const struct ggml_tensor * src_b = add_node->src[1];
    if (ggml_nelements(norm_dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float eps = 0.0f;
    memcpy(&eps, norm_node->op_params, sizeof(float));

    const uint32_t ne00     = (uint32_t)add_node->ne[0];
    const uint32_t nrows    = (uint32_t)add_node->ne[1];
    const float    inv_ne00 = 1.0f / (float)ne00;
    const uint64_t base_a   = tensor_va(src_a);
    const uint64_t base_b   = tensor_va(src_b);
    const uint64_t base_ao  = tensor_va(add_out_node);
    const uint64_t base_w   = tensor_va(w);
    const uint64_t base_no  = tensor_va(norm_dst);
    const uint64_t base_sc  = scale_tensor ? tensor_va(scale_tensor) : 0u;

    const bool can_2d =
        add_node->ne[2] <= 65535 &&
        add_node->nb[2] <= (size_t)UINT32_MAX;

    /* RDNA 3.5 decode/speculative fast path: emit SoA Q8_1 directly into q8_1_scratch so
     * subsequent MUL_MAT / MUL_MAT_ID skips the separate quantize_q8_1 dispatch + GPU barrier. */
    if (SPASM_KD(bctx, "rms_norm_mul_q8_1_w64", "IS_ADD=1") != NULL &&
        !bctx->next_no_barrier &&
        nrows >= 1u && nrows <= 16u && add_node->ne[2] == 1 && add_node->ne[3] == 1 &&
        ne00 >= 256u && (ne00 % 32u) == 0u) {
        const size_t qs_bytes   = (size_t)nrows * (size_t)ne00;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = (size_t)nrows * (size_t)(ne00 / 32u) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            bctx->next_no_barrier = false;
            bctx->moe_tiles_valid = false;
            struct ka_add_rms_norm_mul_q8_1 ka = {
                .ptr_a        = base_a,
                .ptr_b        = base_b,
                .ptr_add_out  = base_ao,
                .ptr_w        = base_w,
                .ptr_norm_out = base_no,
                .ne00         = ne00,
                .eps          = eps,
                .inv_ne00     = inv_ne00,
                .nb1          = (uint32_t)add_node->nb[1],
                .nb2          = (uint32_t)add_node->nb[2],
                .pad          = 0u,
                .ptr_scale    = base_sc,
                .ptr_qs       = bctx->q8_1_scratch_va,
                .ptr_ds       = bctx->q8_1_scratch_va + (uint64_t)ds_off,
                .pad2         = {0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_KD(bctx, "rms_norm_mul_q8_1_w64", "IS_ADD=1"),
                256u, nrows, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                bctx->q8_1_valid = false;
                return st;
            }
            bctx->q8_1_valid  = true;
            bctx->q8_1_src_lo = base_no;
            bctx->q8_1_src_hi = base_no + q8_1_tensor_va_span(norm_dst);
            bctx->q8_1_k      = ne00;
            bctx->q8_1_n      = nrows;
            bctx->q8_1_ne12   = 1u;
            bctx->q8_1_nb11   = (uint32_t)norm_dst->nb[1];
            bctx->q8_1_nb12   = (uint32_t)norm_dst->nb[2];
            return GGML_STATUS_SUCCESS;
        }
    }

    for (int64_t i3 = 0; i3 < add_node->ne[3]; i3++) {
        const uint64_t off3 = (uint64_t)i3 * add_node->nb[3];
        if (can_2d) {
            struct ka_add_rms_norm_mul ka = {
                .ptr_a        = base_a  + off3,
                .ptr_b        = base_b  + off3,
                .ptr_add_out  = base_ao + off3,
                .ptr_w        = base_w,
                .ptr_norm_out = base_no + off3,
                .ne00         = ne00,
                .eps          = eps,
                .inv_ne00     = inv_ne00,
                .nb1          = (uint32_t)add_node->nb[1],
                .nb2          = (uint32_t)add_node->nb[2],
                .pad          = 0u,
                .ptr_scale    = base_sc,
                .pad2         = {0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "add_rms_norm_mul_f32"),
                nrows * 256u, (uint32_t)add_node->ne[2], 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < add_node->ne[2]; i2++) {
            const uint64_t off23 = off3 + (uint64_t)i2 * add_node->nb[2];
            struct ka_add_rms_norm_mul ka = {
                .ptr_a        = base_a  + off23,
                .ptr_b        = base_b  + off23,
                .ptr_add_out  = base_ao + off23,
                .ptr_w        = base_w,
                .ptr_norm_out = base_no + off23,
                .ne00         = ne00,
                .eps          = eps,
                .inv_ne00     = inv_ne00,
                .nb1          = (uint32_t)add_node->nb[1],
                .nb2          = 0u,
                .pad          = 0u,
                .ptr_scale    = base_sc,
                .pad2         = {0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "add_rms_norm_mul_f32"),
                nrows * 256u, 1u, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_soft_max(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float scale    = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const char *)dst->op_params + 4, sizeof(float));

    const uint32_t n_head      = (uint32_t)src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)n_head));
    const float m0 = powf(2.0f, -(max_bias)        / (float)n_head_log2);
    const float m1 = powf(2.0f, -(max_bias * 0.5f) / (float)n_head_log2);

    uint32_t flags = 0u;
    if (src1 != NULL) {
        flags |= 1u;
        if (src1->type == GGML_TYPE_F16) {
            flags |= 2u;
        }
    }
    if (src2 != NULL) {
        flags |= 4u;
    }

    const uint32_t ne00   = (uint32_t)src0->ne[0];
    const uint32_t nrows  = (uint32_t)src0->ne[1];
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_m = src1 ? tensor_va(src1) : 0u;
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_k = src2 ? tensor_va(src2) : 0u;
    const int64_t  ne12   = src1 ? src1->ne[2] : 1;
    const int64_t  ne13   = src1 ? src1->ne[3] : 1;

    const bool can_2d =
        max_bias == 0.0f &&
        src0->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        (!src1 || ((src1->ne[2] == 1 || src1->ne[2] == src0->ne[2]) && src1->nb[2] <= (size_t)UINT32_MAX));

    const bool wg256_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) || (
        ((base_s | base_d) & 15u) == 0u &&
        ((src0->nb[1] | dst->nb[1]) & 15u) == 0u &&
        (src0->ne[2] <= 1 || ((src0->nb[2] | dst->nb[2]) & 15u) == 0u) &&
        (src0->ne[3] <= 1 || ((src0->nb[3] | dst->nb[3]) & 15u) == 0u) &&
        (!src1 || src1->type == GGML_TYPE_F16 || (
            (base_m & 15u) == 0u &&
            (src1->nb[1] & 15u) == 0u &&
            (ne12 <= 1 || (src1->nb[2] & 15u) == 0u) &&
            (ne13 <= 1 || (src1->nb[3] & 15u) == 0u)
        ))
    );
    const bool use_wg256 = (wg256_aligned && ne00 >= 256u && (uint64_t)nrows * 256u <= (uint64_t)UINT32_MAX);
    struct spasm_kslot * sm_kern = use_wg256 ? SPASM_K(bctx, "soft_max_f32_wg256") : SPASM_K(bctx, "soft_max_f32");
    const uint32_t sm_wg   = use_wg256 ? 256u : 32u;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            uint64_t ptr_mask = src1 ? (base_m + (uint64_t)(i3 % ne13) * src1->nb[3]) : 0u;
            struct ka_soft_max ka = {
                .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_mask = ptr_mask,
                .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                .ptr_sink = base_k,
                .ne00     = ne00,
                .scale    = scale,
                .slope    = 1.0f,
                .flags    = flags,
                .src_nb1  = (uint32_t)src0->nb[1],
                .mask_nb1 = src1 ? (uint32_t)src1->nb[1] : 0u,
                .dst_nb1  = (uint32_t)dst->nb[1],
                .src_nb2  = (uint32_t)src0->nb[2],
                .mask_nb2 = (src1 && src1->ne[2] > 1) ? (uint32_t)src1->nb[2] : 0u,
                .dst_nb2  = (uint32_t)dst->nb[2],
                .sink_nb0 = src2 ? (uint32_t)sizeof(float) : 0u,
                .pad      = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, sm_kern,
                nrows * sm_wg, (uint32_t)src0->ne[2], 1u,
                sm_wg, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            float slope = 1.0f;
            if (max_bias > 0.0f) {
                uint32_t h = (uint32_t)i2;
                slope = (h < n_head_log2)
                    ? powf(m0, (float)(h + 1u))
                    : powf(m1, (float)(2u * (h - n_head_log2) + 1u));
            }

            uint64_t ptr_mask = 0u;
            if (src1 != NULL) {
                ptr_mask = base_m
                    + (uint64_t)(i2 % ne12) * src1->nb[2]
                    + (uint64_t)(i3 % ne13) * src1->nb[3];
            }

            struct ka_soft_max ka = {
                .ptr_src  = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_mask = ptr_mask,
                .ptr_dst  = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ptr_sink = src2 ? (base_k + (uint64_t)i2 * sizeof(float)) : 0u,
                .ne00     = ne00,
                .scale    = scale,
                .slope    = slope,
                .flags    = flags,
                .src_nb1  = (uint32_t)src0->nb[1],
                .mask_nb1 = src1 ? (uint32_t)src1->nb[1] : 0u,
                .dst_nb1  = (uint32_t)dst->nb[1],
                .src_nb2  = 0u,
                .mask_nb2 = 0u,
                .dst_nb2  = 0u,
                .sink_nb0 = 0u,
                .pad      = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, sm_kern,
                nrows * sm_wg, 1u, 1u,
                sm_wg, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_get_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * kern = NULL;
    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:    kern = SPASM_K(bctx, "get_rows_f32");    break;
        case GGML_TYPE_F16:    kern = SPASM_KD(bctx, "get_rows_b16", "IS_BF16=0");    break;
        case GGML_TYPE_BF16:   kern = SPASM_KD(bctx, "get_rows_b16", "IS_BF16=1");   break;
        case GGML_TYPE_Q8_0:   kern = SPASM_K(bctx, "get_rows_q8_0");   break;
        case GGML_TYPE_Q4_0:   kern = SPASM_K(bctx, "get_rows_q4_0");   break;
        case GGML_TYPE_Q4_1:   kern = SPASM_K(bctx, "get_rows_q4_1");   break;
        case GGML_TYPE_Q5_0:   kern = SPASM_K(bctx, "get_rows_q5_0");   break;
        case GGML_TYPE_Q5_1:   kern = SPASM_K(bctx, "get_rows_q5_1");   break;
        case GGML_TYPE_Q4_K:   kern = SPASM_K(bctx, "get_rows_q4_k");   break;
        case GGML_TYPE_Q5_K:   kern = SPASM_K(bctx, "get_rows_q5_k");   break;
        case GGML_TYPE_Q3_K:   kern = SPASM_K(bctx, "get_rows_q3_k");   break;
        case GGML_TYPE_Q2_K:   kern = SPASM_K(bctx, "get_rows_q2_k");   break;
        case GGML_TYPE_Q6_K:   kern = SPASM_K(bctx, "get_rows_q6_k");   break;
        case GGML_TYPE_IQ4_NL: kern = SPASM_K(bctx, "get_rows_iq4_nl"); break;
        case GGML_TYPE_IQ4_XS: kern = SPASM_K(bctx, "get_rows_iq4_xs"); break;
        case GGML_TYPE_MXFP4:  kern = SPASM_K(bctx, "get_rows_mxfp4");  break;
        case GGML_TYPE_NVFP4:  kern = SPASM_K(bctx, "get_rows_nvfp4");  break;
        case GGML_TYPE_Q1_0:    kern = SPASM_K(bctx, "get_rows_q1_0");    break;
        case GGML_TYPE_Q2_0:    kern = SPASM_K(bctx, "get_rows_q2_0");    break;
        case GGML_TYPE_TQ1_0:   kern = SPASM_K(bctx, "get_rows_tq1_0");   break;
        case GGML_TYPE_TQ2_0:   kern = SPASM_K(bctx, "get_rows_tq2_0");   break;
        case GGML_TYPE_IQ2_XXS: kern = SPASM_K(bctx, "get_rows_iq2_xxs"); break;
        case GGML_TYPE_IQ2_XS:  kern = SPASM_K(bctx, "get_rows_iq2_xs");  break;
        case GGML_TYPE_IQ2_S:   kern = SPASM_K(bctx, "get_rows_iq2_s");   break;
        case GGML_TYPE_IQ3_XXS: kern = SPASM_K(bctx, "get_rows_iq3_xxs"); break;
        case GGML_TYPE_IQ3_S:   kern = SPASM_K(bctx, "get_rows_iq3_s");   break;
        case GGML_TYPE_IQ1_S:   kern = SPASM_K(bctx, "get_rows_iq1_s");   break;
        case GGML_TYPE_IQ1_M:   kern = SPASM_K(bctx, "get_rows_iq1_m");   break;
        default: return GGML_STATUS_FAILED;
    }

    const uint32_t ne00       = (uint32_t)src0->ne[0];
    const uint32_t n_rows_out = (uint32_t)src1->ne[0];
    const uint64_t base_s     = tensor_va(src0);
    const uint64_t base_i     = tensor_va(src1);
    const uint64_t base_d     = tensor_va(dst);

    const bool is_f32_i32 = (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32);
    const bool is_2d_col = (is_f32_i32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    const uint32_t col_gx = align_up_u32(ne00, 64u);
    const bool can_3d_i2 = is_f32_i32 &&
        src1->ne[1] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src1->ne[2]; i3++) {
        if (can_3d_i2) {
            const bool vec_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) || (
                ((base_s | base_d) & 15u) == 0u &&
                ((src0->nb[1] | dst->nb[1]) & 15u) == 0u &&
                (src1->ne[1] <= 1 || ((src0->nb[2] | dst->nb[2]) & 15u) == 0u) &&
                (src1->ne[2] <= 1 || ((src0->nb[3] | dst->nb[3]) & 15u) == 0u)
            );
            const bool use_vec = (vec_aligned && ne00 >= 4096u && (ne00 % 4096u) == 0u);
            struct spasm_kslot * dk  = use_vec ? SPASM_K(bctx, "get_rows_f32_vec") : kern;
            const uint32_t dgx = use_vec ? ((ne00 / 4096u) * 256u) : col_gx;
            const uint16_t dwg = use_vec ? 256u : 64u;
            for (int64_t r0 = 0; r0 < (int64_t)n_rows_out; r0 += 65535) {
                const uint32_t chunk_r = (uint32_t)(((int64_t)n_rows_out - r0 > 65535) ? 65535 : ((int64_t)n_rows_out - r0));
                struct ka_get_rows ka = {
                    .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_idx = base_i + (uint64_t)r0 * src1->nb[0] + (uint64_t)i3 * src1->nb[2],
                    .ptr_dst = base_d + (uint64_t)r0 * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .ne00    = ne00,
                    .src_nb1 = (uint32_t)src0->nb[1],
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .idx_nb0 = (uint32_t)src1->nb[0],
                    .src_nb2 = (uint32_t)src0->nb[2],
                    .dst_nb2 = (uint32_t)dst->nb[2],
                    .idx_nb1 = (uint32_t)src1->nb[1],
                    .pad     = 0u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, dk,
                    dgx, chunk_r, (uint32_t)src1->ne[1],
                    dwg, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src1->ne[1]; i2++) {
            if (is_2d_col) {
                for (int64_t r0 = 0; r0 < (int64_t)n_rows_out; r0 += 65535) {
                    const uint32_t chunk_r = (uint32_t)(((int64_t)n_rows_out - r0 > 65535) ? 65535 : ((int64_t)n_rows_out - r0));
                    struct ka_get_rows ka = {
                        .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_idx = base_i + (uint64_t)r0 * src1->nb[0] + (uint64_t)i2 * src1->nb[1] + (uint64_t)i3 * src1->nb[2],
                        .ptr_dst = base_d + (uint64_t)r0 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .ne00    = ne00,
                        .src_nb1 = (uint32_t)src0->nb[1],
                        .dst_nb1 = (uint32_t)dst->nb[1],
                        .idx_nb0 = (uint32_t)src1->nb[0],
                        .src_nb2 = 0u,
                        .dst_nb2 = 0u,
                        .idx_nb1 = 0u,
                        .pad     = 0u,
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, kern,
                        col_gx, chunk_r, 1u,
                        64u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                continue;
            }
            struct ka_get_rows ka = {
                .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_idx = base_i + (uint64_t)i2 * src1->nb[1] + (uint64_t)i3 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne00    = ne00,
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .idx_nb0 = (uint32_t)src1->nb[0],
                .pad     = 0u,
                .ptr_lut = iq_lut_va_for_type(bctx->dev_ctx, src0->type),
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                n_rows_out * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_set_rows(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    spasm_kpool_note_set_rows(bctx, dst, src1);
    if (ggml_nelements(src0) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * kern = (dst->type == GGML_TYPE_F16)  ? SPASM_KD(bctx, "set_rows_f32_scalar", "DST=f16")
                        : (dst->type == GGML_TYPE_BF16) ? SPASM_KD(bctx, "set_rows_f32_scalar", "DST=bf16")
                        : (dst->type == GGML_TYPE_Q8_0) ? SPASM_K(bctx, "set_rows_f32_q8_0")
                        : (dst->type == GGML_TYPE_Q4_0) ? SPASM_KD(bctx, "set_rows_f32_q45", "QUANT=q4_0")
                        : (dst->type == GGML_TYPE_Q4_1) ? SPASM_KD(bctx, "set_rows_f32_q45", "QUANT=q4_1")
                        : (dst->type == GGML_TYPE_Q5_0) ? SPASM_KD(bctx, "set_rows_f32_q45", "QUANT=q5_0")
                        : (dst->type == GGML_TYPE_Q5_1) ? SPASM_KD(bctx, "set_rows_f32_q45", "QUANT=q5_1")
                                                        : SPASM_KD(bctx, "set_rows_f32_scalar", "DST=f32");

    const uint32_t ne00   = (uint32_t)src0->ne[0];
    const uint32_t nrows  = (uint32_t)src0->ne[1];
    uint64_t base_s       = tensor_va(src0);
    size_t   s_nb1        = src0->nb[1];
    size_t   s_nb2        = src0->nb[2];
    size_t   s_nb3        = src0->nb[3];
    const uint64_t base_i = tensor_va(src1);
    const uint64_t base_d = tensor_va(dst);

    if (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) {
        const size_t n_elem = (size_t)ggml_nelements(src0);
        const size_t f32_bytes = n_elem * sizeof(float);
        if (!claim_q8_1_scratch(bctx, f32_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        bctx->q8_1_valid = false;
        bctx->moe_tiles_valid = false;
        struct spasm_kslot * cvt_k = (src0->type == GGML_TYPE_F16) ? SPASM_KD(bctx, "cpy_scalar", "OP=f16_f32") : SPASM_KD(bctx, "cpy_scalar", "OP=bf16_f32");
        const size_t tmp_nb1 = (size_t)ne00 * sizeof(float);
        const size_t tmp_nb2 = tmp_nb1 * (size_t)src0->ne[1];
        const size_t tmp_nb3 = tmp_nb2 * (size_t)src0->ne[2];
        enum ggml_status st = dispatch_cpy_like_3d(
            bctx, cvt_k,
            base_s, bctx->q8_1_scratch_va,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
            sizeof(float), tmp_nb1, tmp_nb2, tmp_nb3
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        base_s = bctx->q8_1_scratch_va;
        s_nb1  = tmp_nb1;
        s_nb2  = tmp_nb2;
        s_nb3  = tmp_nb3;
    }

    const bool can_2d =
        (src1->ne[1] == 1 || src1->ne[1] == src0->ne[2]) &&
        s_nb2 <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        const int64_t i12 = i3 % src1->ne[2];
        if (can_2d) {
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((src0->ne[2] - i2 > 65535) ? 65535 : (src0->ne[2] - i2));
                const int64_t i11 = (src1->ne[1] == 1) ? 0 : i2;
                struct ka_set_rows ka = {
                    .ptr_src = base_s + (uint64_t)i2  * s_nb2     + (uint64_t)i3  * s_nb3,
                    .ptr_idx = base_i + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2],
                    .ptr_dst = base_d + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .ne00    = ne00,
                    .src_nb1 = (uint32_t)s_nb1,
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .idx_nb0 = (uint32_t)src1->nb[0],
                    .src_nb2 = (uint32_t)s_nb2,
                    .dst_nb2 = (uint32_t)dst->nb[2],
                    .idx_nb1 = (src1->ne[1] > 1) ? (uint32_t)src1->nb[1] : 0u,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    nrows * 32u, c2, 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            const int64_t i11 = i2 % src1->ne[1];
            struct ka_set_rows ka = {
                .ptr_src = base_s + (uint64_t)i2  * s_nb2 + (uint64_t)i3  * s_nb3,
                .ptr_idx = base_i + (uint64_t)i11 * src1->nb[1] + (uint64_t)i12 * src1->nb[2],
                .ptr_dst = base_d + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                .ne00    = ne00,
                .src_nb1 = (uint32_t)s_nb1,
                .dst_nb1 = (uint32_t)dst->nb[1],
                .idx_nb0 = (uint32_t)src1->nb[0],
                .src_nb2 = 0u,
                .dst_nb2 = 0u,
                .idx_nb1 = 0u,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                nrows * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_swiglu(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (src1 != NULL && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        struct ka_swiglu ka = {
            .ptr_a = tensor_va(src0),
            .ptr_b = tensor_va(src1),
            .ptr_c = tensor_va(dst),
            .n     = (uint32_t)n_elem,
            .pad   = 0u,
        };
        return dispatch_spcl_tile(
            bctx, SPASM_K(bctx, "swiglu_f32"),
            (uint32_t)n_elem, 64u, 1u, 1u,
            &ka, sizeof(ka)
        );
    }

    const int64_t nc      = dst->ne[0];
    const int64_t nr      = ggml_nrows(dst);
    const int32_t swapped = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c = tensor_va(dst);
    const size_t   nb_a1  = src0->nb[1];
    const size_t   nb_b1  = src1 ? src1->nb[1] : src0->nb[1];
    const size_t   nb_c1  = dst->nb[1];
    const uint64_t off_a  = (!src1 && swapped)  ? (uint64_t)nc * sizeof(float) : 0u;
    const uint64_t off_b  = (!src1 && !swapped) ? (uint64_t)nc * sizeof(float) : 0u;

    for (int64_t r = 0; r < nr; r++) {
        struct ka_swiglu ka = {
            .ptr_a = base_a + (uint64_t)r * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r * nb_c1,
            .n     = (uint32_t)nc,
            .pad   = 0u,
        };
        enum ggml_status st = dispatch_spcl_tile(
            bctx, SPASM_K(bctx, "swiglu_f32"),
            (uint32_t)nc, 64u, 1u, 1u,
            &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_glu_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    struct spasm_kslot * kern,
    float alpha_arg,
    float limit_arg
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int64_t  nc      = dst->ne[0];
    const int64_t  nr      = ggml_nrows(dst);
    const int32_t  swapped = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a  = tensor_va(src0);
    const uint64_t base_b  = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c  = tensor_va(dst);
    const size_t   nb_a1   = src0->nb[1];
    const size_t   nb_b1   = src1 ? src1->nb[1] : src0->nb[1];
    const size_t   nb_c1   = dst->nb[1];
    const uint64_t off_a   = (!src1 && swapped)  ? (uint64_t)nc * sizeof(float) : 0u;
    const uint64_t off_b   = (!src1 && !swapped) ? (uint64_t)nc * sizeof(float) : 0u;

    for (int64_t r0 = 0; r0 < nr; r0 += 65535) {
        const uint32_t chunk_r = (uint32_t)((nr - r0 > 65535) ? 65535 : (nr - r0));
        struct ka_glu ka = {
            .ptr_a = base_a + (uint64_t)r0 * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r0 * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r0 * nb_c1,
            .nc    = (uint32_t)nc,
            .nb_a1 = (uint32_t)nb_a1,
            .nb_b1 = (uint32_t)nb_b1,
            .nb_c1 = (uint32_t)nb_c1,
            .alpha = alpha_arg,
            .limit = limit_arg,
        };
        enum ggml_status st = dispatch_spcl_tile(
            bctx, kern,
            (uint32_t)nc, 64u, chunk_r, 1u,
            &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_glu_q8_1_r35(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    uint32_t op_id
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const uint32_t nc         = (uint32_t)dst->ne[0];
    const uint32_t total_rows = (uint32_t)(dst->ne[1] * dst->ne[2]);
    const int32_t  swapped    = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a     = tensor_va(src0);
    const uint64_t base_b     = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c     = tensor_va(dst);
    const uint64_t off_a      = (!src1 && swapped)  ? (uint64_t)nc * sizeof(float) : 0u;
    const uint64_t off_b      = (!src1 && !swapped) ? (uint64_t)nc * sizeof(float) : 0u;
    const uint32_t nb1_a      = (uint32_t)src0->nb[1];
    const uint32_t nb1_b      = src1 ? (uint32_t)src1->nb[1] : nb1_a;
    const uint32_t nb1_c      = (uint32_t)dst->nb[1];

    const size_t qs_bytes   = (size_t)total_rows * (size_t)nc;
    const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
    const size_t ds_bytes   = (size_t)total_rows * (size_t)(nc / 32u) * 8u;
    const size_t need_bytes = ds_off + ds_bytes;
    if (!ensure_q8_1_glu_scratch(bctx, need_bytes)) {
        return GGML_STATUS_FAILED;
    }
    struct ka_glu_q8_1 ka = {
        .ptr_a  = base_a + off_a,
        .ptr_b  = base_b + off_b,
        .ptr_c  = base_c,
        .ptr_qs = bctx->q8_1_glu_scratch_va,
        .ptr_ds = bctx->q8_1_glu_scratch_va + (uint64_t)ds_off,
        .nc     = nc,
        .op_id  = op_id,
        .nb1_a  = nb1_a,
        .nb1_b  = nb1_b,
        .nb1_c  = nb1_c,
        .pad    = 0u,
    };
    const uint32_t n_vec4 = nc / 4u;
    const uint32_t grid_x = ((n_vec4 + 63u) / 64u) * 64u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "glu_q8_1_w64"),
        grid_x, total_rows, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        bctx->q8_1_glu_valid = false;
        return st;
    }
    bctx->q8_1_glu_valid  = true;
    bctx->q8_1_glu_src_lo = base_c;
    bctx->q8_1_glu_src_hi = base_c + q8_1_tensor_va_span(dst);
    bctx->q8_1_glu_k      = nc;
    bctx->q8_1_glu_n      = (uint32_t)dst->ne[1];
    bctx->q8_1_glu_ne12   = (uint32_t)dst->ne[2];
    bctx->q8_1_glu_nb11   = (uint32_t)dst->nb[1];
    bctx->q8_1_glu_nb12   = (uint32_t)dst->nb[2];
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_glu_ext(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    uint32_t op_id,
    float alpha_arg,
    float limit_arg
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int      dt      = unary_dtype_code(src0->type);
    const size_t   elem_sz = ggml_type_size(src0->type);
    const int64_t  nc      = dst->ne[0];
    const int64_t  nr      = ggml_nrows(dst);
    const int64_t  n_elem  = nc * nr;
    if (dt == 0 && (op_id == 1u || op_id == 2u) && src1 != NULL &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        n_elem >= 32768 && (n_elem & 3) == 0 && n_elem <= (int64_t)UINT32_MAX) {
        const uint32_t n_vec4 = (uint32_t)(n_elem >> 2);
        struct ka_vec_binop ka = {
            .ptr_a  = tensor_va(src0),
            .ptr_b  = tensor_va(src1),
            .ptr_c  = tensor_va(dst),
            .n_vec4 = n_vec4,
            .op_id  = op_id,
        };
        const uint32_t n_wg = (n_vec4 + 511u) / 512u;
        return dispatch_async(
            bctx, SPASM_K(bctx, "glu_vec_f32"),
            n_wg * 256u, 1u, 1u,
            256u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }
    const int32_t  swapped = ((const int32_t *)dst->op_params)[1];
    const uint64_t base_a  = tensor_va(src0);
    const uint64_t base_b  = src1 ? tensor_va(src1) : base_a;
    const uint64_t base_c  = tensor_va(dst);
    const size_t   nb_a1   = src0->nb[1];
    const size_t   nb_b1   = src1 ? src1->nb[1] : src0->nb[1];
    const size_t   nb_c1   = dst->nb[1];
    const uint64_t off_a   = (!src1 && swapped)  ? (uint64_t)nc * elem_sz : 0u;
    const uint64_t off_b   = (!src1 && !swapped) ? (uint64_t)nc * elem_sz : 0u;
    const uint32_t grid_x  = align_up_u32((uint32_t)nc, 64u);

    for (int64_t r0 = 0; r0 < nr; r0 += 65535) {
        const uint32_t chunk_r = (uint32_t)((nr - r0 > 65535) ? 65535 : (nr - r0));
        struct ka_glu_ext ka = {
            .ptr_a = base_a + (uint64_t)r0 * nb_a1 + off_a,
            .ptr_b = base_b + (uint64_t)r0 * nb_b1 + off_b,
            .ptr_c = base_c + (uint64_t)r0 * nb_c1,
            .nc    = (uint32_t)nc,
            .nb_a1 = (uint32_t)nb_a1,
            .nb_b1 = (uint32_t)nb_b1,
            .nb_c1 = (uint32_t)nb_c1,
            .op_id = op_id,
            .dtype = (uint32_t)dt,
            .alpha = alpha_arg,
            .limit = limit_arg,
            .pad   = {0u, 0u},
        };
        enum ggml_status st = dispatch_async(
            bctx, SPASM_K(bctx, "glu_ext"),
            grid_x, chunk_r, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_pad_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t * ip = (const int32_t *)dst->op_params;
    const int32_t lp0 = ip[0];
    const int32_t lp1 = ip[2];
    const int32_t lp2 = ip[4];
    const int32_t lp3 = ip[6];

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);

    /* Fast 4D->3D collapses so 4D GDP/conv pads execute in 1 dispatch instead of dst->ne[3] dispatches */
    if (dst->ne[3] > 1 && dst->ne[3] <= 65535 && lp3 == 0 && dst->ne[3] == src0->ne[3] &&
        src0->nb[3] <= (size_t)UINT32_MAX && dst->nb[3] <= (size_t)UINT32_MAX) {
        /* Case 1: zero pad on dims 0 & 1 (contiguous dim01) -> flatten (0,1)->0, 2->1, 3->2 */
        if (lp0 == 0 && lp1 == 0 && dst->ne[0] == src0->ne[0] && dst->ne[1] == src0->ne[1] &&
            src0->nb[1] == (size_t)src0->ne[0] * sizeof(float) &&
            dst->nb[1]  == (size_t)dst->ne[0]  * sizeof(float) &&
            dst->ne[2] <= 65535 &&
            (uint64_t)dst->ne[0] * (uint64_t)dst->ne[1] <= (uint64_t)UINT32_MAX - 64u) {
            const uint32_t ne01 = (uint32_t)(dst->ne[0] * dst->ne[1]);
            struct ka_pad ka = {
                .ptr_src    = base_s,
                .ptr_dst    = base_d,
                .d_ne0      = ne01,
                .s_ne0      = ne01,
                .lp0        = 0u,
                .s_ne1      = (uint32_t)src0->ne[2],
                .lp1        = (uint32_t)lp2,
                .s_ne2      = (uint32_t)src0->ne[3],
                .lp2        = 0u,
                .src_nb1    = (uint32_t)src0->nb[2],
                .src_nb2    = (uint32_t)src0->nb[3],
                .dst_nb1    = (uint32_t)dst->nb[2],
                .dst_nb2    = (uint32_t)dst->nb[3],
                .zero_plane = 0u,
            };
            return dispatch_async(
                bctx, SPASM_K(bctx, "pad_f32"),
                ((ne01 + 255u) / 256u) * 64u, (uint32_t)dst->ne[2], (uint32_t)dst->ne[3],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
        /* Case 2: zero pad on dims 1 & 2 (contiguous dim12) -> keep 0, flatten (1,2)->1, 3->2 */
        if (lp1 == 0 && lp2 == 0 && dst->ne[1] == src0->ne[1] && dst->ne[2] == src0->ne[2] &&
            src0->nb[2] == (size_t)src0->ne[1] * src0->nb[1] &&
            dst->nb[2]  == (size_t)dst->ne[1]  * dst->nb[1] &&
            dst->ne[1] * dst->ne[2] <= 65535) {
            const uint32_t ne12 = (uint32_t)(dst->ne[1] * dst->ne[2]);
            struct ka_pad ka = {
                .ptr_src    = base_s,
                .ptr_dst    = base_d,
                .d_ne0      = (uint32_t)dst->ne[0],
                .s_ne0      = (uint32_t)src0->ne[0],
                .lp0        = (uint32_t)lp0,
                .s_ne1      = ne12,
                .lp1        = 0u,
                .s_ne2      = (uint32_t)src0->ne[3],
                .lp2        = 0u,
                .src_nb1    = (uint32_t)src0->nb[1],
                .src_nb2    = (uint32_t)src0->nb[3],
                .dst_nb1    = (uint32_t)dst->nb[1],
                .dst_nb2    = (uint32_t)dst->nb[3],
                .zero_plane = 0u,
            };
            return dispatch_async(
                bctx, SPASM_K(bctx, "pad_f32"),
                (((uint32_t)dst->ne[0] + 255u) / 256u) * 64u, ne12, (uint32_t)dst->ne[3],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
    }

    const uint32_t grid_x = (((uint32_t)dst->ne[0] + 255u) / 256u) * 64u;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const bool zero_plane = (i3 < (int64_t)lp3) || (i3 >= (int64_t)lp3 + src0->ne[3]);
        struct ka_pad ka = {
            .ptr_src    = zero_plane ? base_s : (base_s + (uint64_t)(i3 - (int64_t)lp3) * src0->nb[3]),
            .ptr_dst    = base_d + (uint64_t)i3 * dst->nb[3],
            .d_ne0      = (uint32_t)dst->ne[0],
            .s_ne0      = (uint32_t)src0->ne[0],
            .lp0        = (uint32_t)lp0,
            .s_ne1      = (uint32_t)src0->ne[1],
            .lp1        = (uint32_t)lp1,
            .s_ne2      = (uint32_t)src0->ne[2],
            .lp2        = (uint32_t)lp2,
            .src_nb1    = (uint32_t)src0->nb[1],
            .src_nb2    = (uint32_t)src0->nb[2],
            .dst_nb1    = (uint32_t)dst->nb[1],
            .dst_nb2    = (uint32_t)dst->nb[2],
            .zero_plane = zero_plane ? 1u : 0u,
        };
        enum ggml_status st = dispatch_async(
            bctx, SPASM_K(bctx, "pad_f32"),
            grid_x, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_fill(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float val = 0.0f;
    memcpy(&val, dst->op_params, sizeof(float));

    struct spasm_kslot * kern = (dst->type == GGML_TYPE_F16) ? SPASM_K(bctx, "fill_f16") : SPASM_K(bctx, "fill_f32");

    if (ggml_is_contiguous(dst)) {
        struct ka_fill ka = {
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .val     = val,
            .pad     = {0, 0, 0, 0},
        };
        return dispatch_spcl_tile(bctx, kern, (uint32_t)n_elem, 64u, 1u, 1u, &ka, sizeof(ka));
    }

    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_fill ka = {
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .val     = val,
                    .pad     = {0, 0, 0, 0},
                };
                enum ggml_status st = dispatch_spcl_tile(bctx, kern, ne0, 64u, 1u, 1u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_gated_delta_net_ex(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    uint64_t state_out_override
) {
    const struct ggml_tensor * src_q     = dst->src[0];
    const struct ggml_tensor * src_k     = dst->src[1];
    const struct ggml_tensor * src_v     = dst->src[2];
    const struct ggml_tensor * src_g     = dst->src[3];
    const struct ggml_tensor * src_beta  = dst->src[4];
    const struct ggml_tensor * src_state = dst->src[5];
    const struct ggml_tensor * src_pk    = dst->src[6];
    const struct ggml_tensor * src_pv    = dst->src[7];
    const struct ggml_tensor * src_pgb   = dst->src[8];
    const struct ggml_tensor * src_n_rep = dst->src[9];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (S_v == 0 || H == 0 || n_tokens == 0 || n_seqs == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t K      = ((const int32_t *)dst->op_params)[0];
    const int32_t n_pend = src_pk ? ((const int32_t *)dst->op_params)[1] : 0;
    const int32_t keep   = (src_pk && ((const int32_t *)dst->op_params)[2] != 0) ? 1 : 0;

    const int64_t rq3 = n_seqs / src_q->ne[3];
    const int64_t rk3 = n_seqs / src_k->ne[3];
    const bool    kda = (src_g->ne[0] == S_v);
    const float   scale = 1.0f / sqrtf((float)S_v);

    const uint64_t base_q = tensor_va(src_q);
    const uint64_t base_k = tensor_va(src_k);
    const uint64_t base_v = tensor_va(src_v);
    const uint64_t base_g = tensor_va(src_g);
    const uint64_t base_b = tensor_va(src_beta);
    const uint64_t base_s = tensor_va(src_state);
    const uint64_t base_d = tensor_va(dst);
    const uint64_t state_out_base = state_out_override
        ? state_out_override
        : (base_d + (uint64_t)(S_v * H * n_tokens * n_seqs) * sizeof(float));

    const bool gdn_vec4_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) || (
        ((base_q | base_k | base_s | base_d | state_out_base) & 15u) == 0u &&
        ((src_q->nb[1] | src_q->nb[2] | src_q->nb[3] |
          src_k->nb[1] | src_k->nb[2] | src_k->nb[3] |
          src_state->nb[3]) & 15u) == 0u &&
        (!kda || (((base_g | src_g->nb[1] | src_g->nb[2] | src_g->nb[3]) & 15u) == 0u))
    );

    const bool use_prefill = arch_is_rdna(bctx->dev_ctx->arch) &&
        (K == 1 && S_v == 128 && !kda && keep == 0 && n_tokens >= 16);

    if (K > 1 || S_v > 128 || src_pk != NULL) {
        const uint64_t snap_stride = (uint64_t)(S_v * S_v * H * n_seqs) * sizeof(float);
        const uint64_t base_pk   = src_pk    ? tensor_va(src_pk)    : 0u;
        const uint64_t base_pv   = src_pv    ? tensor_va(src_pv)    : 0u;
        const uint64_t base_pgb  = src_pgb   ? tensor_va(src_pgb)   : 0u;
        const uint64_t base_nrep = src_n_rep ? tensor_va(src_n_rep) : 0u;
        for (int64_t seq = 0; seq < n_seqs; seq++) {
            const int64_t iq3 = seq / rq3;
            const int64_t ik3 = seq / rk3;
            struct ka_gdn_ext ka = {
                .ptr_q         = base_q + (uint64_t)iq3 * src_q->nb[3],
                .ptr_k         = base_k + (uint64_t)ik3 * src_k->nb[3],
                .ptr_v         = base_v + (uint64_t)seq * src_v->nb[3],
                .ptr_g         = base_g + (uint64_t)seq * src_g->nb[3],
                .ptr_beta      = base_b + (uint64_t)seq * src_beta->nb[3],
                .ptr_state_in  = base_s + (uint64_t)seq * src_state->nb[3],
                .ptr_attn_out  = base_d + (uint64_t)(seq * n_tokens * H * S_v) * sizeof(float),
                .ptr_state_out = state_out_base + (uint64_t)(seq * H * S_v * S_v) * sizeof(float),
                .ptr_pk        = src_pk    ? (base_pk   + (uint64_t)seq * src_pk->nb[3])    : 0u,
                .ptr_pv        = src_pv    ? (base_pv   + (uint64_t)seq * src_pv->nb[3])    : 0u,
                .ptr_pgb       = src_pgb   ? (base_pgb  + (uint64_t)seq * src_pgb->nb[3])   : 0u,
                .ptr_n_rep     = src_n_rep ? (base_nrep + (uint64_t)seq * src_n_rep->nb[0]) : 0u,
                .snap_stride   = snap_stride,
                .n_tokens      = use_prefill ? 0u : (uint32_t)n_tokens,
                .H             = (uint32_t)H,
                .H_q           = (uint32_t)src_q->ne[1],
                .H_k           = (uint32_t)src_k->ne[1],
                .nbq1          = (uint32_t)src_q->nb[1],
                .nbq2          = (uint32_t)src_q->nb[2],
                .nbk1          = (uint32_t)src_k->nb[1],
                .nbk2          = (uint32_t)src_k->nb[2],
                .nbv1          = (uint32_t)src_v->nb[1],
                .nbv2          = (uint32_t)src_v->nb[2],
                .nbg1          = (uint32_t)src_g->nb[1],
                .nbg2          = (uint32_t)src_g->nb[2],
                .nbb1          = (uint32_t)src_beta->nb[1],
                .nbb2          = (uint32_t)src_beta->nb[2],
                .flags_sv      = ((uint32_t)S_v << 16) | (kda ? 1u : 0u),
                .scale         = scale,
                .K             = (uint32_t)K,
                .n_pend        = (uint32_t)n_pend,
                .keep          = (uint32_t)keep,
                .pk_nb1        = src_pk  ? (uint32_t)src_pk->nb[1]  : 0u,
                .pk_nb2        = src_pk  ? (uint32_t)src_pk->nb[2]  : 0u,
                .pv_nb1        = src_pv  ? (uint32_t)src_pv->nb[1]  : 0u,
                .pv_nb2        = src_pv  ? (uint32_t)src_pv->nb[2]  : 0u,
                .pgb_nb1       = src_pgb ? (uint32_t)src_pgb->nb[1] : 0u,
                .pgb_nb2       = src_pgb ? (uint32_t)src_pgb->nb[2] : 0u,
                .pad           = 0u,
            };
            const bool use_128_ext = (S_v == 128 && gdn_vec4_aligned && SPASM_K(bctx, "gated_delta_net_128_ext_f32") != NULL);
            enum ggml_status st = dispatch_async(
                bctx, use_128_ext ? SPASM_K(bctx, "gated_delta_net_128_ext_f32") : SPASM_K(bctx, "gated_delta_net_ext_f32"),
                use_128_ext ? 1024u : ((uint32_t)S_v * 32u), (uint32_t)H, 1u,
                use_128_ext ? 128u : 32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        if (!use_prefill) {
            return GGML_STATUS_SUCCESS;
        }
    }

    const bool use_128 = (S_v == 128 && gdn_vec4_aligned);
    struct spasm_kslot * kern = use_prefill ? SPASM_K(bctx, "gated_delta_net_128_prefill_f32")
                        : use_128 ? SPASM_K(bctx, "gated_delta_net_128_f32") : SPASM_K(bctx, "gated_delta_net_gen_f32");
    const uint32_t grid_x = use_prefill ? 512u : (use_128 ? 1024u : ((uint32_t)S_v * 32u));
    const uint16_t wg_x   = (use_prefill || use_128) ? 128u : 32u;

    for (int64_t seq = 0; seq < n_seqs; seq++) {
        const int64_t iq3 = seq / rq3;
        const int64_t ik3 = seq / rk3;
        const uint64_t state_out_seq = state_out_base + (uint64_t)(seq * H * S_v * S_v) * sizeof(float);
        struct ka_gdn ka = {
            .ptr_q         = base_q + (uint64_t)iq3 * src_q->nb[3],
            .ptr_k         = base_k + (uint64_t)ik3 * src_k->nb[3],
            .ptr_v         = base_v + (uint64_t)seq * src_v->nb[3],
            .ptr_g         = base_g + (uint64_t)seq * src_g->nb[3],
            .ptr_beta      = base_b + (uint64_t)seq * src_beta->nb[3],
            .ptr_state_in  = (src_pk != NULL) ? state_out_seq : (base_s + (uint64_t)seq * src_state->nb[3]),
            .ptr_attn_out  = base_d + (uint64_t)(seq * n_tokens * H * S_v) * sizeof(float),
            .ptr_state_out = state_out_seq,
            .n_tokens      = (uint32_t)n_tokens,
            .H             = (uint32_t)H,
            .H_q           = (uint32_t)src_q->ne[1],
            .H_k           = (uint32_t)src_k->ne[1],
            .nbq1          = (uint32_t)src_q->nb[1],
            .nbq2          = (uint32_t)src_q->nb[2],
            .nbk1          = (uint32_t)src_k->nb[1],
            .nbk2          = (uint32_t)src_k->nb[2],
            .nbv1          = (uint32_t)src_v->nb[1],
            .nbv2          = (uint32_t)src_v->nb[2],
            .nbg1          = (uint32_t)src_g->nb[1],
            .nbg2          = (uint32_t)src_g->nb[2],
            .nbb1          = (uint32_t)src_beta->nb[1],
            .nbb2          = (uint32_t)src_beta->nb[2],
            .flags_sv      = ((uint32_t)S_v << 16) | (kda ? 1u : 0u),
            .scale         = scale,
        };
        enum ggml_status st = dispatch_async(
            bctx, kern,
            grid_x, (uint32_t)H, 1u,
            wg_x, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

int fa_kv_type_id(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F16:    return 0;
        case GGML_TYPE_BF16:   return 1;
        case GGML_TYPE_F32:    return 2;
        case GGML_TYPE_Q8_0:   return 3;
        case GGML_TYPE_Q4_0:   return 4;
        case GGML_TYPE_Q4_1:   return 5;
        case GGML_TYPE_Q5_0:   return 6;
        case GGML_TYPE_Q5_1:   return 7;
        case GGML_TYPE_IQ4_NL: return 8;
        case GGML_TYPE_Q1_0:   return 9;
        case GGML_TYPE_Q2_0:   return 10;
        default:               return -1;
    }
}

enum ggml_status dispatch_fa_split_reduce(
    struct spasm_ggml_backend_ctx * bctx,
    uint64_t ptr_partials,
    const struct ggml_tensor * sinks,
    struct ggml_tensor * dst,
    uint32_t dv,
    uint32_t nq,
    uint32_t hq,
    uint32_t b,
    uint32_t n_splits,
    uint32_t partial_bytes,
    uint32_t flags,
    uint32_t qi_off,
    const struct ggml_tensor * fused_gate,
    struct ggml_tensor * final_dst,
    bool * used_fused_gate
) {
    struct ggml_tensor * out_t = (fused_gate && final_dst) ? final_dst : dst;
    uint64_t gate_va = 0u;
    uint32_t gate_nb1 = 0u, gate_nb2 = 0u, gate_nb3 = 0u;
    if (fused_gate && final_dst) {
        gate_va  = tensor_va(fused_gate) + (uint64_t)qi_off * (uint64_t)fused_gate->nb[2];
        gate_nb1 = (uint32_t)fused_gate->nb[1];
        gate_nb2 = (uint32_t)fused_gate->nb[2];
        gate_nb3 = (uint32_t)fused_gate->nb[3];
        if (used_fused_gate) {
            *used_fused_gate = true;
        }
    }
    struct ka_flash_attn_reduce ka_red = {
        .ptr_partials  = ptr_partials,
        .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
        .ptr_dst       = tensor_va(out_t) + (uint64_t)qi_off * (uint64_t)out_t->nb[2],
        .dv            = dv,
        .nq            = nq,
        .hq            = hq,
        .n_splits      = n_splits,
        .partial_bytes = partial_bytes,
        .flags         = flags,
        .dst_nb1       = (uint32_t)out_t->nb[1],
        .dst_nb2       = (uint32_t)out_t->nb[2],
        .dst_nb3       = (uint32_t)out_t->nb[3],
        .pad           = 0u,
        .ptr_gate      = gate_va,
        .gate_nb1      = gate_nb1,
        .gate_nb2      = gate_nb2,
        .gate_nb3      = gate_nb3,
        .pad2          = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "flash_attn_split_reduce"),
        nq * 32u, hq, b,
        32u, 1u, 1u,
        0u, &ka_red, sizeof(ka_red)
    );
}

enum ggml_status op_ssm_conv_ex(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * conv_node,
    struct ggml_tensor * dst,
    bool do_silu
) {
    const struct ggml_tensor * src0 = conv_node->src[0];
    const struct ggml_tensor * src1 = conv_node->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t d_conv  = (uint32_t)src1->ne[0];
    const uint32_t d_inner = (uint32_t)src0->ne[1];
    const int64_t  n_t     = conv_node->ne[1];
    const int64_t  n_s     = conv_node->ne[2];
    const uint64_t base_s  = tensor_va(src0);
    const uint64_t base_w  = tensor_va(src1);
    const uint64_t base_d  = tensor_va(dst);
    const uint32_t grid_x  = align_up_u32(d_inner, 64u);

    const bool can_tiled =
        n_t >= 8 &&
        ((n_t + 31) / 32) <= 65535 &&
        n_s <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    if (can_tiled) {
        struct ka_ssm_conv ka = {
            .ptr_src = base_s,
            .ptr_w   = base_w,
            .ptr_dst = base_d,
            .d_conv  = d_conv,
            .d_inner = d_inner,
            .src_nb1 = (uint32_t)src0->nb[1],
            .src_nb2 = (uint32_t)src0->nb[2],
            .w_nb1   = (uint32_t)src1->nb[1],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
            .n_t     = (uint32_t)n_t,
            .pad     = {do_silu ? 1u : 0u, 0u},
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "ssm_conv_f32_tiled"),
            (((uint32_t)d_inner + 31u) / 32u) * 128u, ((uint32_t)n_t + 31u) / 32u, (uint32_t)n_s,
            128u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const bool can_3d =
        n_t <= 65535 &&
        n_s <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;

    if (can_3d) {
        struct ka_ssm_conv ka = {
            .ptr_src = base_s,
            .ptr_w   = base_w,
            .ptr_dst = base_d,
            .d_conv  = d_conv,
            .d_inner = d_inner,
            .src_nb1 = (uint32_t)src0->nb[1],
            .src_nb2 = (uint32_t)src0->nb[2],
            .w_nb1   = (uint32_t)src1->nb[1],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
            .n_t     = (uint32_t)n_t,
            .pad     = {do_silu ? 1u : 0u, 0u},
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "ssm_conv_f32"),
            grid_x, (uint32_t)n_t, (uint32_t)n_s,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    for (int64_t s = 0; s < n_s; s++) {
        for (int64_t t = 0; t < n_t; t++) {
            struct ka_ssm_conv ka = {
                .ptr_src = base_s + (uint64_t)t * sizeof(float) + (uint64_t)s * src0->nb[2],
                .ptr_w   = base_w,
                .ptr_dst = base_d + (uint64_t)t * dst->nb[1]    + (uint64_t)s * dst->nb[2],
                .d_conv  = d_conv,
                .d_inner = d_inner,
                .src_nb1 = (uint32_t)src0->nb[1],
                .src_nb2 = 0u,
                .w_nb1   = (uint32_t)src1->nb[1],
                .dst_nb1 = 0u,
                .dst_nb2 = 0u,
                .n_t     = 1u,
                .pad     = {do_silu ? 1u : 0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "ssm_conv_f32"),
                grid_x, 1u, 1u,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_ssm_conv(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_ssm_conv_ex(bctx, dst, dst, false);
}

enum ggml_status op_rope_ext(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    bool is_back
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t * ip = (const int32_t *)dst->op_params;
    const int32_t n_dims     = ip[1];
    const int32_t mode       = ip[2];
    const bool    truncate   = (ip[3] == 0);
    const int32_t n_ctx_orig = ip[4];
    const int32_t n_offs     = ip[15];

    float freq_base   = 10000.0f;
    float freq_scale  = 1.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast   = 32.0f;
    float beta_slow   = 1.0f;
    memcpy(&freq_base,   ip + 5,  sizeof(float));
    memcpy(&freq_scale,  ip + 6,  sizeof(float));
    memcpy(&ext_factor,  ip + 7,  sizeof(float));
    memcpy(&attn_factor, ip + 8,  sizeof(float));
    memcpy(&beta_fast,   ip + 9,  sizeof(float));
    memcpy(&beta_slow,   ip + 10, sizeof(float));

    uint32_t mode_id = 0u;
    if (mode == GGML_ROPE_TYPE_NEOX)        mode_id = 1u;
    else if (mode == GGML_ROPE_TYPE_MROPE)  mode_id = 2u;
    else if (mode == GGML_ROPE_TYPE_IMROPE) mode_id = 3u;
    else if (mode == GGML_ROPE_TYPE_VISION) mode_id = 4u;

    uint32_t elem_type = 0u;
    if (src0->type == GGML_TYPE_F16)  elem_type = 1u;
    if (src0->type == GGML_TYPE_BF16) elem_type = 2u;

    uint32_t flags = 0u;
    if (src2 != NULL) flags |= 1u;
    if (is_back)      flags |= 4u;

    float corr_low      = 0.0f;
    float inv_corr_span = 1.0f;
    float mscale_eff    = attn_factor;
    if (ext_factor != 0.0f) {
        flags |= 2u;
        const float inv_denom = 1.0f / (2.0f * logf(freq_base));
        const float two_pi    = 6.28318530717958647692f;
        float c_start = (float)n_dims * logf((float)n_ctx_orig / (beta_fast * two_pi)) * inv_denom;
        float c_end   = (float)n_dims * logf((float)n_ctx_orig / (beta_slow * two_pi)) * inv_denom;
        if (truncate) {
            c_start = floorf(c_start);
            c_end   = ceilf(c_end);
        }
        corr_low = fmaxf(0.0f, c_start);
        const float corr_high = fminf((float)(n_dims - 1), c_end);
        inv_corr_span = 1.0f / fmaxf(0.001f, corr_high - corr_low);
        mscale_eff *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const float log2_th_scale = (n_dims > 0 && freq_base > 0.0f)
        ? (float)((-2.0 / (double)n_dims) * log2((double)freq_base))
        : 0.0f;
    const uint32_t sec0 = (uint32_t)ip[11];
    const uint32_t sec1 = (uint32_t)ip[12];
    const uint32_t sec2 = (uint32_t)ip[13];
    const uint32_t sec3 = (uint32_t)ip[14];
    const uint32_t sect_dims = sec0 + sec1 + sec2 + sec3;
    const uint32_t pos_plane_bytes = (uint32_t)((uint64_t)src0->ne[2] * src1->nb[0]);

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_p = tensor_va(src1);
    const uint64_t base_f = src2 ? tensor_va(src2) : 0u;
    const uint32_t n_head = (uint32_t)src0->ne[1];

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        for (int64_t i20 = 0; i20 < src0->ne[2]; i20 += 65535) {
            int64_t chunk = src0->ne[2] - i20;
            if (chunk > 65535) chunk = 65535;
            struct ka_rope_ext ka = {
                .ptr_src         = base_s + (uint64_t)i3 * src0->nb[3] + (uint64_t)i20 * src0->nb[2],
                .ptr_dst         = base_d + (uint64_t)i3 * dst->nb[3]  + (uint64_t)i20 * dst->nb[2],
                .ptr_pos         = base_p + (uint64_t)i20 * src1->nb[0],
                .ptr_ff          = base_f,
                .ne0             = (uint32_t)src0->ne[0],
                .n_dims          = (uint32_t)n_dims,
                .n_offs          = (uint32_t)n_offs,
                .mode_id         = mode_id,
                .elem_type       = elem_type,
                .flags           = flags,
                .src_nb1         = (uint32_t)src0->nb[1],
                .dst_nb1         = (uint32_t)dst->nb[1],
                .src_nb2         = (uint32_t)src0->nb[2],
                .dst_nb2         = (uint32_t)dst->nb[2],
                .pos_nb0         = (uint32_t)src1->nb[0],
                .pos_plane_bytes = pos_plane_bytes,
                .sec0            = sec0,
                .sec1            = sec1,
                .sec2            = sec2,
                .sect_dims       = sect_dims,
                .freq_scale      = freq_scale,
                .log2_th_scale   = log2_th_scale,
                .ext_factor      = ext_factor,
                .corr_low        = corr_low,
                .inv_corr_span   = inv_corr_span,
                .mscale_eff      = mscale_eff,
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "rope_ext"), n_head * 32u, (uint32_t)chunk, 1u, 32u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_rope(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * src2 = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int32_t * ip = (const int32_t *)dst->op_params;
    const int32_t n_dims = ip[1];
    const int32_t mode   = ip[2];
    const int32_t n_offs = ip[15];

    float ext_chk  = 0.0f;
    float attn_chk = 1.0f;
    memcpy(&ext_chk,  ip + 7, sizeof(float));
    memcpy(&attn_chk, ip + 8, sizeof(float));
    if (src0->type != GGML_TYPE_F32 ||
        mode == GGML_ROPE_TYPE_VISION ||
        ((mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) &&
         (ext_chk != 0.0f || attn_chk != 1.0f))) {
        return op_rope_ext(bctx, dst, false);
    }

    float freq_base  = 10000.0f;
    float freq_scale = 1.0f;
    memcpy(&freq_base,  ip + 5, sizeof(float));
    memcpy(&freq_scale, ip + 6, sizeof(float));

    const float log2_th_scale = (n_dims > 0 && freq_base > 0.0f) ? ((-2.0f / (float)n_dims) * log2f(freq_base)) : 0.0f;
    const bool is_mrope = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);

    const uint32_t ne0    = (uint32_t)src0->ne[0];
    const uint32_t n_head = (uint32_t)src0->ne[1];
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_p = tensor_va(src1);
    const uint64_t base_f = src2 ? tensor_va(src2) : 0u;

    const bool can_2d =
        src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX &&
        src1->nb[0] <= (size_t)UINT32_MAX;

    if (is_mrope) {
        const uint32_t sec0 = (uint32_t)ip[11];
        const uint32_t sec1 = (uint32_t)ip[12];
        const uint32_t sec2 = (uint32_t)ip[13];
        const uint32_t sec3 = (uint32_t)ip[14];
        const uint32_t sect_dims = sec0 + sec1 + sec2 + sec3;
        const uint32_t pos_plane_bytes = (uint32_t)((uint64_t)src0->ne[2] * src1->nb[0]);
        uint32_t mflags = 0u;
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            mflags |= 1u;
        }
        if (src2 != NULL) {
            mflags |= 2u;
        }
        for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
            if (can_2d) {
                for (int64_t i2 = 0; i2 < src0->ne[2]; i2 += 65535) {
                    const uint32_t c2 = (uint32_t)((src0->ne[2] - i2 > 65535) ? 65535 : (src0->ne[2] - i2));
                    struct ka_mrope ka = {
                        .ptr_src         = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst         = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .ptr_pos         = base_p + (uint64_t)i2 * src1->nb[0],
                        .ptr_ff          = base_f,
                        .ne0             = ne0,
                        .n_dims          = (uint32_t)n_dims,
                        .n_offs          = (uint32_t)n_offs,
                        .flags           = mflags,
                        .src_nb1         = (uint32_t)src0->nb[1],
                        .dst_nb1         = (uint32_t)dst->nb[1],
                        .freq_scale      = freq_scale,
                        .log2_th_scale   = log2_th_scale,
                        .src_nb2         = (uint32_t)src0->nb[2],
                        .dst_nb2         = (uint32_t)dst->nb[2],
                        .pos_nb0         = (uint32_t)src1->nb[0],
                        .pos_plane_bytes = pos_plane_bytes,
                        .sec0            = sec0,
                        .sec1            = sec1,
                        .sec2            = sec2,
                        .sect_dims       = sect_dims,
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "mrope_f32"),
                        n_head * 32u, c2, 1u,
                        32u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                continue;
            }
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
                struct ka_mrope ka = {
                    .ptr_src         = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst         = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ptr_pos         = base_p + (uint64_t)i2 * src1->nb[0],
                    .ptr_ff          = base_f,
                    .ne0             = ne0,
                    .n_dims          = (uint32_t)n_dims,
                    .n_offs          = (uint32_t)n_offs,
                    .flags           = mflags,
                    .src_nb1         = (uint32_t)src0->nb[1],
                    .dst_nb1         = (uint32_t)dst->nb[1],
                    .freq_scale      = freq_scale,
                    .log2_th_scale   = log2_th_scale,
                    .src_nb2         = 0u,
                    .dst_nb2         = 0u,
                    .pos_nb0         = 0u,
                    .pos_plane_bytes = pos_plane_bytes,
                    .sec0            = sec0,
                    .sec1            = sec1,
                    .sec2            = sec2,
                    .sect_dims       = sect_dims,
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "mrope_f32"),
                    n_head * 32u, 1u, 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    uint32_t flags = 0u;
    if (mode == GGML_ROPE_TYPE_NEOX) {
        flags |= 1u;
    }
    if (src2 != NULL) {
        flags |= 2u;
    }

    const int32_t n_ctx_orig = ip[4];
    const bool    truncate   = (ip[3] == 0);
    float ext_factor  = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast   = 32.0f;
    float beta_slow   = 1.0f;
    memcpy(&ext_factor,  ip + 7,  sizeof(float));
    memcpy(&attn_factor, ip + 8,  sizeof(float));
    memcpy(&beta_fast,   ip + 9,  sizeof(float));
    memcpy(&beta_slow,   ip + 10, sizeof(float));

    float corr_low      = 0.0f;
    float inv_corr_span = 1.0f;
    float mscale_eff    = attn_factor;
    if (ext_factor != 0.0f) {
        flags |= 4u;
        const float inv_denom = 1.0f / (2.0f * logf(freq_base));
        const float two_pi    = 6.28318530717958647692f;
        float c_start = (float)n_dims * logf((float)n_ctx_orig / (beta_fast * two_pi)) * inv_denom;
        float c_end   = (float)n_dims * logf((float)n_ctx_orig / (beta_slow * two_pi)) * inv_denom;
        if (truncate) {
            c_start = floorf(c_start);
            c_end   = ceilf(c_end);
        }
        corr_low = fmaxf(0.0f, c_start);
        const float corr_high = fminf((float)(n_dims - 1), c_end);
        inv_corr_span = 1.0f / fmaxf(0.001f, corr_high - corr_low);
        mscale_eff *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    for (int64_t i3 = 0; i3 < src0->ne[3]; i3++) {
        if (can_2d) {
            for (int64_t i2 = 0; i2 < src0->ne[2]; i2 += 65535) {
                const uint32_t c2 = (uint32_t)((src0->ne[2] - i2 > 65535) ? 65535 : (src0->ne[2] - i2));
                struct ka_rope ka = {
                    .ptr_src       = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst       = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ptr_pos       = base_p + (uint64_t)i2 * src1->nb[0],
                    .ptr_ff        = base_f,
                    .ne0           = ne0,
                    .n_dims        = (uint32_t)n_dims,
                    .n_offs        = (uint32_t)n_offs,
                    .flags         = flags,
                    .src_nb1       = (uint32_t)src0->nb[1],
                    .dst_nb1       = (uint32_t)dst->nb[1],
                    .freq_scale    = freq_scale,
                    .log2_th_scale = log2_th_scale,
                    .src_nb2       = (uint32_t)src0->nb[2],
                    .dst_nb2       = (uint32_t)dst->nb[2],
                    .pos_nb0       = (uint32_t)src1->nb[0],
                    .pad           = 0u,
                    .ext_factor    = ext_factor,
                    .mscale_eff    = mscale_eff,
                    .corr_low      = corr_low,
                    .inv_corr_span = inv_corr_span,
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "rope_f32"),
                    n_head * 32u, c2, 1u,
                    32u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < src0->ne[2]; i2++) {
            struct ka_rope ka = {
                .ptr_src       = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst       = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ptr_pos       = base_p + (uint64_t)i2 * src1->nb[0],
                .ptr_ff        = base_f,
                .ne0           = ne0,
                .n_dims        = (uint32_t)n_dims,
                .n_offs        = (uint32_t)n_offs,
                .flags         = flags,
                .src_nb1       = (uint32_t)src0->nb[1],
                .dst_nb1       = (uint32_t)dst->nb[1],
                .freq_scale    = freq_scale,
                .log2_th_scale = log2_th_scale,
                .src_nb2       = 0u,
                .dst_nb2       = 0u,
                .pos_nb0       = 0u,
                .pad           = 0u,
                .ext_factor    = ext_factor,
                .mscale_eff    = mscale_eff,
                .corr_low      = corr_low,
                .inv_corr_span = inv_corr_span,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "rope_f32"),
                n_head * 32u, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_rope_fused(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor * w,
    const struct ggml_tensor * rope_node,
    struct ggml_tensor * dst,
    const struct ggml_tensor * idx
) {
    if (ggml_nelements(src0) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t ne0    = (uint32_t)src0->ne[0];
    const uint32_t n_head = (uint32_t)src0->ne[1];
    const uint32_t n_tok  = (uint32_t)src0->ne[2];
    const bool is_set_rows = (idx != NULL);
    if (is_set_rows) {
        spasm_kpool_note_set_rows(bctx, dst, idx);
    } else {
        spasm_kpool_note_write(bctx, dst);
        bctx->kpool_handled_this_node = true;
    }

    float eps = 0.0f;
    if (norm_node != NULL) {
        memcpy(&eps, norm_node->op_params, sizeof(float));
    }

    bool     is_mrope      = false;
    int32_t  n_dims        = 0;
    int32_t  n_offs        = 0;
    uint32_t flags         = 0u;
    float    freq_scale    = 1.0f;
    float    log2_th_scale = 0.0f;
    uint64_t ptr_pos       = 0u;
    uint64_t ptr_ff        = 0u;
    uint32_t pos_nb0       = 0u;
    uint32_t idx_or_plane  = 0u;
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    uint32_t mrope_idx_nb0 = is_set_rows ? (uint32_t)idx->nb[0] : 0u;

    if (norm_node != NULL) {
        flags |= 8u;
    }
    if (w != NULL) {
        flags |= 16u;
    }

    if (rope_node != NULL) {
        const struct ggml_tensor * pos = rope_node->src[1];
        const struct ggml_tensor * ff  = rope_node->src[2];
        const int32_t * ip = (const int32_t *)rope_node->op_params;
        n_dims = ip[1];
        const int32_t mode = ip[2];
        n_offs = ip[15];

        float freq_base = 10000.0f;
        memcpy(&freq_base,  ip + 5, sizeof(float));
        memcpy(&freq_scale, ip + 6, sizeof(float));
        log2_th_scale = (n_dims > 0 && freq_base > 0.0f) ? ((-2.0f / (float)n_dims) * log2f(freq_base)) : 0.0f;
        is_mrope = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);

        ptr_pos = tensor_va(pos);
        ptr_ff  = ff ? tensor_va(ff) : 0u;
        pos_nb0 = (uint32_t)pos->nb[0];
        if (ff != NULL) {
            flags |= 2u;
        }

        if (is_mrope) {
            if (mode == GGML_ROPE_TYPE_IMROPE) {
                flags |= 1u;
            }
            const uint32_t sec0 = (uint32_t)ip[11];
            const uint32_t sec1 = (uint32_t)ip[12];
            const uint32_t sec2 = (uint32_t)ip[13];
            const uint32_t sec3 = (uint32_t)ip[14];
            idx_or_plane = (uint32_t)((uint64_t)n_tok * pos->nb[0]);
            p0 = sec0;
            p1 = sec1;
            p2 = sec2;
            p3 = sec0 + sec1 + sec2 + sec3;
        } else {
            if (mode == GGML_ROPE_TYPE_NEOX) {
                flags |= 1u;
            }
            idx_or_plane = is_set_rows ? (uint32_t)idx->nb[0] : 0u;

            const int32_t n_ctx_orig = ip[4];
            const bool    truncate   = (ip[3] == 0);
            float ext_factor  = 0.0f;
            float attn_factor = 1.0f;
            float beta_fast   = 32.0f;
            float beta_slow   = 1.0f;
            memcpy(&ext_factor,  ip + 7,  sizeof(float));
            memcpy(&attn_factor, ip + 8,  sizeof(float));
            memcpy(&beta_fast,   ip + 9,  sizeof(float));
            memcpy(&beta_slow,   ip + 10, sizeof(float));

            float corr_low      = 0.0f;
            float inv_corr_span = 1.0f;
            float mscale_eff    = attn_factor;
            if (ext_factor != 0.0f) {
                flags |= 4u;
                const float inv_denom = 1.0f / (2.0f * logf(freq_base));
                const float two_pi    = 6.28318530717958647692f;
                float c_start = (float)n_dims * logf((float)n_ctx_orig / (beta_fast * two_pi)) * inv_denom;
                float c_end   = (float)n_dims * logf((float)n_ctx_orig / (beta_slow * two_pi)) * inv_denom;
                if (truncate) {
                    c_start = floorf(c_start);
                    c_end   = ceilf(c_end);
                }
                corr_low = fmaxf(0.0f, c_start);
                const float corr_high = fminf((float)(n_dims - 1), c_end);
                inv_corr_span = 1.0f / fmaxf(0.001f, corr_high - corr_low);
                mscale_eff *= 1.0f + 0.1f * logf(1.0f / freq_scale);
            }
            memcpy(&p0, &ext_factor,    sizeof(uint32_t));
            memcpy(&p1, &mscale_eff,    sizeof(uint32_t));
            memcpy(&p2, &corr_low,      sizeof(uint32_t));
            memcpy(&p3, &inv_corr_span, sizeof(uint32_t));
        }
    } else {
        /* Pure RMS_NORM + [MUL] + SET_ROWS (no RoPE) */
        idx_or_plane = (uint32_t)idx->nb[0];
    }

    struct spasm_kslot * kern = NULL;
    uint32_t dst_nb1 = 0u;
    uint32_t dst_nb2 = 0u;
    uint32_t lds_bytes = 0u;
    if (!is_set_rows) {
        kern = is_mrope ? SPASM_KD(bctx, "rope_fused", "IS_MROPE=1,DST_FMT=0") : SPASM_KD(bctx, "rope_fused", "IS_MROPE=0,DST_FMT=0");
        dst_nb1 = (uint32_t)dst->nb[1];
        dst_nb2 = (uint32_t)dst->nb[2];
    } else if (dst->type == GGML_TYPE_F16) {
        kern = is_mrope ? SPASM_KD(bctx, "rope_fused", "IS_MROPE=1,DST_FMT=1") : SPASM_KD(bctx, "rope_fused", "IS_MROPE=0,DST_FMT=1");
        dst_nb1 = (uint32_t)dst->nb[1];
        dst_nb2 = ne0 * 2u;
    } else {
        kern = is_mrope ? SPASM_KD(bctx, "rope_fused", "IS_MROPE=1,DST_FMT=2") : SPASM_KD(bctx, "rope_fused", "IS_MROPE=0,DST_FMT=2");
        dst_nb1 = (uint32_t)dst->nb[1];
        dst_nb2 = (ne0 >> 5) * 34u;
        lds_bytes = 4096u;
    }

    struct ka_rope_fused ka = {
        .ptr_src       = tensor_va(src0),
        .ptr_dst       = tensor_va(dst),
        .ptr_pos       = ptr_pos,
        .ptr_ff        = ptr_ff,
        .ptr_w         = w ? tensor_va(w) : 0u,
        .ptr_idx       = is_set_rows ? tensor_va(idx) : 0u,
        .ne0           = ne0,
        .n_dims        = (uint32_t)n_dims,
        .n_offs        = (uint32_t)n_offs,
        .flags         = flags,
        .src_nb1       = (uint32_t)src0->nb[1],
        .src_nb2       = (uint32_t)src0->nb[2],
        .dst_nb1       = dst_nb1,
        .dst_nb2       = dst_nb2,
        .pos_nb0       = pos_nb0,
        .idx_or_plane  = idx_or_plane,
        .freq_scale    = freq_scale,
        .log2_th_scale = log2_th_scale,
        .eps           = eps,
        .inv_ne0       = 1.0f / (float)ne0,
        .p0            = p0,
        .p1            = p1,
        .p2            = p2,
        .p3            = p3,
        .mrope_idx_nb0 = mrope_idx_nb0,
        .pad           = 0u,
    };
    return dispatch_async(
        bctx, kern,
        n_head * 32u, n_tok, 1u,
        32u, 1u, 1u,
        lds_bytes, &ka, sizeof(ka)
    );
}

enum ggml_status op_clamp_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }

    float min_val = 0.0f;
    float max_val = 0.0f;
    memcpy(&min_val, (const char *)dst->op_params + 0, sizeof(float));
    memcpy(&max_val, (const char *)dst->op_params + 4, sizeof(float));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && n_elem <= (int64_t)UINT32_MAX) {
        struct ka_clamp ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = (uint32_t)n_elem,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .min_val = min_val,
            .max_val = max_val,
            .pad     = {0, 0, 0},
        };
        return dispatch_spcl_tile(
            bctx, SPASM_K(bctx, "clamp_f32"),
            (uint32_t)n_elem, 64u, 1u, 1u,
            &ka, sizeof(ka)
        );
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_3d) {
            struct ka_clamp ka = {
                .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
                .n       = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .dst_nb0 = (uint32_t)dst->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .min_val = min_val,
                .max_val = max_val,
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_spcl_tile(
                bctx, SPASM_K(bctx, "clamp_f32"),
                ne0, 64u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                struct ka_clamp ka = {
                    .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .n       = ne0,
                    .src_nb0 = (uint32_t)src0->nb[0],
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .src_nb1 = 0u,
                    .dst_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb2 = 0u,
                    .min_val = min_val,
                    .max_val = max_val,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_spcl_tile(
                    bctx, SPASM_K(bctx, "clamp_f32"),
                    ne0, 64u, 1u, 1u,
                    &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_repeat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * kern = NULL;
    if (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_I32) {
        kern = SPASM_K(bctx, "repeat_f32");
    } else if (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_I16) {
        kern = SPASM_K(bctx, "repeat_b16");
    } else {
        return GGML_STATUS_FAILED;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t dst_ne0 = (uint32_t)dst->ne[0];

    /* Flat 1D coalesced fast path for contiguous dim-0 broadcast with small dst->ne[0]
     * (e.g. HyperConnections [1, 1572864] -> [3, 1572864], avoiding 1.5M 3-lane WGs). */
    if ((dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_I32) &&
        src0->ne[0] == 1 && dst->ne[0] >= 2 && dst->ne[0] < 64 &&
        src0->ne[1] == dst->ne[1] && src0->ne[2] == dst->ne[2] && src0->ne[3] == dst->ne[3] &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        const uint64_t n_rows = (uint64_t)dst->ne[1] * (uint64_t)dst->ne[2] * (uint64_t)dst->ne[3];
        const uint64_t n_out  = (uint64_t)dst_ne0 * n_rows;
        if (n_rows <= 0x3FFFFFFFULL && n_out > 0 && n_out <= 0x3FFFFFFFULL) {
            struct spasm_kslot * fkern = SPASM_K(bctx, "repeat_f32_flat");
            if (fkern != NULL) {
                struct ka_repeat_flat ka = {
                    .ptr_src   = base_s,
                    .ptr_dst   = base_d,
                    .n_out     = (uint32_t)n_out,
                    .dst_ne0   = dst_ne0,
                    .recip_ne0 = (uint32_t)(0x100000000ULL / (uint64_t)dst_ne0),
                    .pad       = {0, 0, 0},
                };
                const uint32_t n_wg = (uint32_t)((n_out + 255u) / 256u);
                return dispatch_async(
                    bctx, fkern,
                    n_wg * 64u, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
            }
        }
    }

    const uint32_t gx      = align_up_u32(dst_ne0, 64u);

    const uint32_t s_ne0   = (src0->ne[0] <= 1) ? 2u : (uint32_t)src0->ne[0];
    const uint32_t recip0  = (src0->ne[0] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[0]);
    const uint32_t src_nb0 = (src0->ne[0] <= 1) ? 0u : (uint32_t)src0->nb[0];

    const uint32_t s_ne1   = (src0->ne[1] <= 1) ? 2u : (uint32_t)src0->ne[1];
    const uint32_t recip1  = (src0->ne[1] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[1]);
    const uint32_t src_nb1 = (src0->ne[1] <= 1) ? 0u : (uint32_t)src0->nb[1];

    const uint32_t s_ne2   = (src0->ne[2] <= 1) ? 2u : (uint32_t)src0->ne[2];
    const uint32_t recip2  = (src0->ne[2] <= 1) ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)src0->ne[2]);
    const uint32_t src_nb2 = (src0->ne[2] <= 1) ? 0u : (uint32_t)src0->nb[2];

    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX;

    /* Large-ne1 fast path (e.g. HyperConnections [1, 3072*N] -> [3, 3072*N] with ne[1] > 65535):
     * factor ne[1] across (grid_y=4096, grid_z=ne[1]/4096) + 1 tail dispatch -> <= 2 dispatches! */
    const bool can_2d_tiled =
        !can_3d && dst->ne[1] > 65535 && dst->ne[2] == 1 && src0->ne[2] == 1 &&
        (src0->ne[1] == dst->ne[1] || src0->ne[1] == 1) &&
        dst->ne[1] / 4096 <= 65535 &&
        (uint64_t)4096u * src0->nb[1] <= (uint64_t)UINT32_MAX &&
        (uint64_t)4096u * dst->nb[1]  <= (uint64_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i03 = i3 % src0->ne[3];
        if (can_2d_tiled) {
            const uint32_t tile_y  = 4096u;
            const uint32_t full_z  = (uint32_t)(dst->ne[1] / tile_y);
            const uint32_t rem_y   = (uint32_t)(dst->ne[1] % tile_y);
            const bool     bcast1  = (src0->ne[1] == 1);
            if (full_z > 0u) {
                struct ka_repeat ka = {
                    .ptr_src = base_s + (uint64_t)i03 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
                    .dst_ne0 = dst_ne0,
                    .s_ne0   = s_ne0,
                    .recip0  = recip0,
                    .s_ne1   = bcast1 ? 2u : tile_y,
                    .recip1  = bcast1 ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)tile_y),
                    .s_ne2   = bcast1 ? 2u : (full_z + 1u),
                    .recip2  = bcast1 ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)(full_z + 1u)),
                    .src_nb0 = src_nb0,
                    .src_nb1 = bcast1 ? 0u : (uint32_t)src0->nb[1],
                    .src_nb2 = bcast1 ? 0u : (uint32_t)(tile_y * src0->nb[1]),
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .dst_nb2 = (uint32_t)(tile_y * dst->nb[1]),
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, tile_y, full_z,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            if (rem_y > 0u) {
                const uint64_t off_rows = (uint64_t)full_z * (uint64_t)tile_y;
                struct ka_repeat ka = {
                    .ptr_src = base_s + (uint64_t)i03 * src0->nb[3] + (bcast1 ? 0u : off_rows * src0->nb[1]),
                    .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3]  + off_rows * dst->nb[1],
                    .dst_ne0 = dst_ne0,
                    .s_ne0   = s_ne0,
                    .recip0  = recip0,
                    .s_ne1   = bcast1 ? 2u : (rem_y + 1u),
                    .recip1  = bcast1 ? 0u : (uint32_t)(0x100000000ULL / (uint64_t)(rem_y + 1u)),
                    .s_ne2   = 2u,
                    .recip2  = 0u,
                    .src_nb0 = src_nb0,
                    .src_nb1 = bcast1 ? 0u : (uint32_t)src0->nb[1],
                    .src_nb2 = 0u,
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .dst_nb2 = 0u,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, rem_y, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            continue;
        }
        if (can_3d) {
            struct ka_repeat ka = {
                .ptr_src = base_s + (uint64_t)i03 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
                .dst_ne0 = dst_ne0,
                .s_ne0   = s_ne0,
                .recip0  = recip0,
                .s_ne1   = s_ne1,
                .recip1  = recip1,
                .s_ne2   = s_ne2,
                .recip2  = recip2,
                .src_nb0 = src_nb0,
                .src_nb1 = src_nb1,
                .src_nb2 = src_nb2,
                .dst_nb0 = (uint32_t)dst->nb[0],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .pad     = {0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, kern,
                gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t i02 = i2 % src0->ne[2];
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const int64_t i01 = i1 % src0->ne[1];
                struct ka_repeat ka = {
                    .ptr_src = base_s + (uint64_t)i01 * src0->nb[1] + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3  * dst->nb[3],
                    .dst_ne0 = dst_ne0,
                    .s_ne0   = s_ne0,
                    .recip0  = recip0,
                    .s_ne1   = 2u,
                    .recip1  = 0u,
                    .s_ne2   = 2u,
                    .recip2  = 0u,
                    .src_nb0 = src_nb0,
                    .src_nb1 = 0u,
                    .src_nb2 = 0u,
                    .dst_nb0 = (uint32_t)dst->nb[0],
                    .dst_nb1 = 0u,
                    .dst_nb2 = 0u,
                    .pad     = {0, 0, 0},
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    gx, 1u, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status op_sum_rows_f32_scaled(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    float scale
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t ne0    = (uint32_t)src0->ne[0];
    const uint32_t gx     = (uint32_t)dst->ne[1] * 32u;
    const bool can_2d =
        dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_2d) {
            struct ka_sum_rows ka = {
                .ptr_src = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
                .ne0     = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = (uint32_t)src0->nb[2],
                .dst_nb2 = (uint32_t)dst->nb[2],
                .scale   = scale,
                .pad     = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "sum_rows_f32"),
                gx, (uint32_t)dst->ne[2], 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            struct ka_sum_rows ka = {
                .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0     = ne0,
                .src_nb0 = (uint32_t)src0->nb[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = 0u,
                .dst_nb2 = 0u,
                .scale   = scale,
                .pad     = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "sum_rows_f32"),
                gx, 1u, 1u,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_sum_rows_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_sum_rows_f32_scaled(bctx, dst, 1.0f);
}

enum ggml_status op_mean_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    return op_sum_rows_f32_scaled(bctx, dst, 1.0f / (float)src0->ne[0]);
}

enum ggml_status op_sum_all(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    uint32_t ne[4] = { (uint32_t)src0->ne[0], (uint32_t)src0->ne[1], (uint32_t)src0->ne[2], (uint32_t)src0->ne[3] };
    uint32_t nb[4] = { (uint32_t)src0->nb[0], (uint32_t)src0->nb[1], (uint32_t)src0->nb[2], (uint32_t)src0->nb[3] };
    if (ggml_is_contiguous(src0)) {
        ne[0] = (uint32_t)ggml_nelements(src0);
        ne[1] = ne[2] = ne[3] = 1u;
        nb[0] = (uint32_t)ggml_type_size(src0->type);
        nb[1] = nb[2] = nb[3] = 0u;
    } else {
        /* Place the largest dimension in dim 0 so all 256 threads parallelize across it. */
        int best = 0;
        for (int d = 1; d < 4; d++) {
            if (ne[d] > ne[best]) {
                best = d;
            }
        }
        if (best != 0) {
            uint32_t te = ne[0]; ne[0] = ne[best]; ne[best] = te;
            uint32_t tb = nb[0]; nb[0] = nb[best]; nb[best] = tb;
        }
    }
    struct ka_sum_all ka = {
        .ptr_src = tensor_va(src0),
        .ptr_dst = tensor_va(dst),
        .ne0     = ne[0],
        .ne1     = ne[1],
        .ne2     = ne[2],
        .ne3     = ne[3],
        .nb0     = nb[0],
        .nb1     = nb[1],
        .nb2     = nb[2],
        .nb3     = nb[3],
        .dtype   = (uint32_t)unary_dtype_code(src0->type),
        .pad     = {0u, 0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "sum_all"),
        256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_argmax_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_argmax ka = {
        .ptr_src = tensor_va(src0),
        .ptr_dst = tensor_va(dst),
        .ne00    = (uint32_t)src0->ne[0],
        .src_nb1 = (uint32_t)src0->nb[1],
        .dst_nb0 = (uint32_t)dst->nb[0],
        .pad     = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "argmax_f32"),
        (uint32_t)src0->ne[1] * 256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_count_equal_i32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    uint32_t ne[4]  = { (uint32_t)src0->ne[0], (uint32_t)src0->ne[1], (uint32_t)src0->ne[2], (uint32_t)src0->ne[3] };
    uint32_t anb[4] = { (uint32_t)src0->nb[0], (uint32_t)src0->nb[1], (uint32_t)src0->nb[2], (uint32_t)src0->nb[3] };
    uint32_t bnb[4] = { (uint32_t)src1->nb[0], (uint32_t)src1->nb[1], (uint32_t)src1->nb[2], (uint32_t)src1->nb[3] };
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        ne[0] = (uint32_t)ggml_nelements(src0);
        ne[1] = ne[2] = ne[3] = 1u;
        anb[0] = bnb[0] = (uint32_t)sizeof(int32_t);
        anb[1] = anb[2] = anb[3] = 0u;
        bnb[1] = bnb[2] = bnb[3] = 0u;
    }
    struct ka_count_equal ka = {
        .ptr_a = tensor_va(src0),
        .ptr_b = tensor_va(src1),
        .ptr_c = tensor_va(dst),
        .ne0   = ne[0], .ne1 = ne[1], .ne2 = ne[2], .ne3 = ne[3],
        .a_nb0 = anb[0], .a_nb1 = anb[1], .a_nb2 = anb[2], .a_nb3 = anb[3],
        .b_nb0 = bnb[0], .b_nb1 = bnb[1], .b_nb2 = bnb[2], .b_nb3 = bnb[3],
        .pad   = {0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "count_equal_i32"),
        256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_top_k_mask(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * mask   = dst->src[0];
    const struct ggml_tensor * top_k  = dst->src[1];
    const struct ggml_tensor * score  = dst->src[2];
    const struct ggml_tensor * blocks = dst->src[3];
    const struct ggml_tensor * extra  = dst->src[4];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int64_t n_kv    = mask->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    struct ka_top_k_mask ka = {
        .ptr_mask   = tensor_va(mask),
        .ptr_topk   = tensor_va(top_k),
        .ptr_score  = score  ? tensor_va(score)  : 0u,
        .ptr_blocks = blocks ? tensor_va(blocks) : 0u,
        .ptr_extra  = extra  ? tensor_va(extra)  : 0u,
        .ptr_dst    = tensor_va(dst),
        .n_kv       = (uint32_t)n_kv,
        .n_top      = (uint32_t)n_top,
        .n_blk      = (uint32_t)n_blk,
        .n_pick     = (uint32_t)n_pick,
        .n_extra    = (uint32_t)n_extra,
        .is_f16     = (dst->type == GGML_TYPE_F16) ? 1u : 0u,
        .mask_nb1   = (mask->ne[1] == 1) ? 0u : (uint32_t)mask->nb[1],
        .mask_nb2   = (mask->ne[2] == 1) ? 0u : (uint32_t)mask->nb[2],
        .mask_nb3   = (mask->ne[3] == 1) ? 0u : (uint32_t)mask->nb[3],
        .dst_nb1    = (uint32_t)dst->nb[1],
        .dst_nb2    = (uint32_t)dst->nb[2],
        .dst_nb3    = (uint32_t)dst->nb[3],
        .topk_nb0   = (uint32_t)top_k->nb[0],
        .topk_nb1   = (uint32_t)top_k->nb[1],
        .topk_nb2   = (uint32_t)top_k->nb[2],
        .topk_nb3   = (uint32_t)top_k->nb[3],
        .score_nb0  = score  ? (uint32_t)score->nb[0]  : 0u,
        .score_nb1  = score  ? (uint32_t)score->nb[1]  : 0u,
        .score_nb2  = score  ? (uint32_t)score->nb[2]  : 0u,
        .score_nb3  = score  ? (uint32_t)score->nb[3]  : 0u,
        .blk_nb0    = blocks ? (uint32_t)blocks->nb[0] : 0u,
        .blk_nb1    = blocks ? (uint32_t)blocks->nb[1] : 0u,
        .extra_nb0  = extra  ? (uint32_t)extra->nb[0]  : 0u,
        .extra_nb1  = extra  ? (uint32_t)extra->nb[1]  : 0u,
        .extra_nb2  = extra  ? (uint32_t)extra->nb[2]  : 0u,
        .extra_nb3  = extra  ? (uint32_t)extra->nb[3]  : 0u,
        .pad        = {0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "top_k_mask"),
        (uint32_t)dst->ne[1] * 256u, (uint32_t)dst->ne[2], (uint32_t)dst->ne[3],
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_diag(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t N       = (uint32_t)dst->ne[0];
    const uint32_t is_b16  = (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) ? 1u : 0u;
    const uint64_t base_s  = tensor_va(src0);
    const uint64_t base_d  = tensor_va(dst);
    const uint32_t gx      = align_up_u32(N, 64u);
    const bool can_batch_2 =
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += can_batch_2 ? 65535 : 1) {
            const uint32_t c2 = can_batch_2 ? (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2)) : 1u;
            for (uint32_t i1 = 0; i1 < N; i1 += 65535u) {
                const uint32_t c1 = (N - i1 > 65535u) ? 65535u : (N - i1);
                struct ka_diag ka = {
                    .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .N       = N,
                    .i1_base = i1,
                    .is_b16  = is_b16,
                    .src_nb2 = can_batch_2 ? (uint32_t)src0->nb[2] : 0u,
                    .dst_nb1 = (uint32_t)dst->nb[1],
                    .dst_nb2 = can_batch_2 ? (uint32_t)dst->nb[2]  : 0u,
                    .pad     = {0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "diag"),
                    gx, c1, c2,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static uint32_t roll_norm_shift(int32_t shift, int64_t ne) {
    if (ne <= 0) return 0u;
    int64_t s = ((int64_t)shift) % ne;
    if (s < 0) s += ne;
    return (uint32_t)((ne - s) % ne);
}

enum ggml_status op_roll_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int32_t * ip = (const int32_t *)dst->op_params;
    const uint32_t r0 = roll_norm_shift(ip[0], dst->ne[0]);
    const uint32_t r1 = roll_norm_shift(ip[1], dst->ne[1]);
    const uint32_t r2 = roll_norm_shift(ip[2], dst->ne[2]);
    const uint32_t r3 = roll_norm_shift(ip[3], dst->ne[3]);
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = align_up_u32((uint32_t)dst->ne[0], 64u);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i03 = (i3 + (int64_t)r3) % dst->ne[3];
        struct ka_roll ka = {
            .ptr_src = base_s + (uint64_t)i03 * src0->nb[3],
            .ptr_dst = base_d + (uint64_t)i3  * dst->nb[3],
            .ne0     = (uint32_t)dst->ne[0],
            .ne1     = (uint32_t)dst->ne[1],
            .ne2     = (uint32_t)dst->ne[2],
            .r0      = r0,
            .r1      = r1,
            .r2      = r2,
            .src_nb1 = (uint32_t)src0->nb[1],
            .src_nb2 = (uint32_t)src0->nb[2],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
            .pad     = {0u, 0u},
        };
        enum ggml_status st = dispatch_async(
            bctx, SPASM_K(bctx, "roll_f32"),
            gx, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_set(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t * ip = (const int32_t *)dst->op_params;
    const size_t nb1     = (size_t)ip[0];
    const size_t nb2     = (size_t)ip[1];
    const size_t nb3     = (size_t)ip[2];
    const size_t offset  = (size_t)ip[3];
    const bool   inplace = (ip[4] != 0);
    const size_t elem_sz = ggml_type_size(dst->type);
    struct spasm_kslot * cpy_k = (elem_sz == 2u) ? SPASM_KD(bctx, "cpy_scalar", "OP=b16_b16") : SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32");

    if (!inplace && ggml_nelements(dst) > 0) {
        const uint32_t n_all = (uint32_t)ggml_nelements(dst);
        struct ka_cpy ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = n_all,
            .src_nb0 = (uint32_t)elem_sz,
            .dst_nb0 = (uint32_t)elem_sz,
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        enum ggml_status st = dispatch_async(
            bctx, cpy_k,
            align_up_u32(n_all, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        bctx->next_no_barrier = false;
    }

    if (ggml_nelements(src1) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    return dispatch_cpy_like_3d(
        bctx, cpy_k,
        tensor_va(src1), tensor_va(dst) + offset,
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
        elem_sz, nb1, nb2, nb3
    );
}

enum ggml_status op_acc_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t * ip = (const int32_t *)dst->op_params;
    const size_t nb1     = (size_t)ip[0];
    const size_t nb2     = (size_t)ip[1];
    const size_t nb3     = (size_t)ip[2];
    const size_t offset  = (size_t)ip[3];
    const bool   inplace = (ip[4] != 0);

    if (!inplace && ggml_nelements(dst) > 0) {
        const uint32_t n_all = (uint32_t)ggml_nelements(dst);
        struct ka_cpy ka = {
            .ptr_src = tensor_va(src0),
            .ptr_dst = tensor_va(dst),
            .n       = n_all,
            .src_nb0 = (uint32_t)sizeof(float),
            .dst_nb0 = (uint32_t)sizeof(float),
            .src_nb1 = 0u,
            .dst_nb1 = 0u,
            .src_nb2 = 0u,
            .dst_nb2 = 0u,
            .pad     = {0, 0, 0, 0, 0},
        };
        enum ggml_status st = dispatch_async(
            bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
            align_up_u32(n_all, 64u), 1u, 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        bctx->next_no_barrier = false;
    }

    const int64_t n_elem = ggml_nelements(src1);
    if (n_elem == 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_binop_4d ka = {
        .ptr_a    = tensor_va(src0) + offset,
        .ptr_b    = tensor_va(src1),
        .ptr_c    = tensor_va(dst) + offset,
        .n_elem   = (uint32_t)n_elem,
        .flags    = 0u, /* ADD, F32+F32->F32 */
        .ne0      = (uint32_t)src1->ne[0],
        .ne1      = (uint32_t)src1->ne[1],
        .ne2      = (uint32_t)src1->ne[2],
        .mul_ne0  = u32_div_magic((uint32_t)src1->ne[0]),
        .mul_ne1  = u32_div_magic((uint32_t)src1->ne[1]),
        .mul_ne2  = u32_div_magic((uint32_t)src1->ne[2]),
        .ne10     = (uint32_t)src1->ne[0],
        .mul_ne10 = u32_div_magic((uint32_t)src1->ne[0]),
        .ne11     = (uint32_t)src1->ne[1],
        .mul_ne11 = u32_div_magic((uint32_t)src1->ne[1]),
        .ne12     = (uint32_t)src1->ne[2],
        .mul_ne12 = u32_div_magic((uint32_t)src1->ne[2]),
        .ne13     = (uint32_t)src1->ne[3],
        .mul_ne13 = u32_div_magic((uint32_t)src1->ne[3]),
        .pad0     = 0u,
        .pad1     = 0u,
        .a_nb0    = (uint32_t)sizeof(float),
        .a_nb1    = (uint32_t)nb1,
        .a_nb2    = (uint32_t)nb2,
        .a_nb3    = (uint32_t)nb3,
        .b_nb0    = (uint32_t)src1->nb[0],
        .b_nb1    = (uint32_t)src1->nb[1],
        .b_nb2    = (uint32_t)src1->nb[2],
        .b_nb3    = (uint32_t)src1->nb[3],
        .c_nb0    = (uint32_t)sizeof(float),
        .c_nb1    = (uint32_t)nb1,
        .c_nb2    = (uint32_t)nb2,
        .c_nb3    = (uint32_t)nb3,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "binop_4d"),
        align_up_u32((uint32_t)n_elem, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_out_prod(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t M     = (uint32_t)dst->ne[0];
    const uint32_t N     = (uint32_t)dst->ne[1];
    const uint32_t K     = (uint32_t)src0->ne[1];
    const int64_t  dps2  = dst->ne[2] / src0->ne[2];
    const int64_t  dps3  = dst->ne[3] / src0->ne[3];
    const uint32_t flags = ((src0->type == GGML_TYPE_F16) ? 1u : 0u) |
                           ((src1->type == GGML_TYPE_F16) ? 2u : 0u);
    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);
    const uint32_t gx     = align_up_u32(M, 64u);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t i03 = i3 / dps3;
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t i02 = i2 / dps2;
            for (uint32_t n0 = 0; n0 < N; n0 += 65535u) {
                const uint32_t cn = (N - n0 > 65535u) ? 65535u : (N - n0);
                struct ka_out_prod ka = {
                    .ptr_a = base_a + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3],
                    .ptr_b = base_b + (uint64_t)n0  * src1->nb[0] + (uint64_t)i2  * src1->nb[2] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i2  * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .M     = M,
                    .K     = K,
                    .a_nb1 = (uint32_t)src0->nb[1],
                    .b_nb0 = (uint32_t)src1->nb[0],
                    .b_nb1 = (uint32_t)src1->nb[1],
                    .c_nb1 = (uint32_t)dst->nb[1],
                    .flags = flags,
                    .pad   = {0u, 0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "out_prod"),
                    gx, cn, 1u,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_ssm_scan_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0]; /* s   {d_state, dim, nh, ns+} */
    const struct ggml_tensor * src1 = dst->src[1]; /* x   {dim, nh, nt, ns} */
    const struct ggml_tensor * src2 = dst->src[2]; /* dt  {nh, nt, ns} */
    const struct ggml_tensor * src3 = dst->src[3]; /* A   {d_state|1, nh} */
    const struct ggml_tensor * src4 = dst->src[4]; /* B   {d_state, ng, nt, ns} */
    const struct ggml_tensor * src5 = dst->src[5]; /* C   {d_state, ng, nt, ns} */
    const struct ggml_tensor * src6 = dst->src[6]; /* ids {ns} */
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const int64_t  nc   = src0->ne[0];
    const int64_t  nr   = src0->ne[1];
    const int64_t  nh   = src1->ne[1];
    const int64_t  ng   = src4->ne[1];
    const int64_t  nt   = src1->ne[2];
    const int64_t  ns   = src1->ne[3];
    const int32_t  K    = ((const int32_t *)dst->op_params)[0];
    const uint64_t s_off = (uint64_t)ggml_nelements(src1) * sizeof(float);
    const uint32_t nh_per_ng = (uint32_t)(nh / ng);

    struct ka_ssm_scan ka = {
        .ptr_s0    = tensor_va(src0),
        .ptr_x     = tensor_va(src1),
        .ptr_dt    = tensor_va(src2),
        .ptr_A     = tensor_va(src3),
        .ptr_B     = tensor_va(src4),
        .ptr_C     = tensor_va(src5),
        .ptr_ids   = tensor_va(src6),
        .ptr_y     = tensor_va(dst),
        .ptr_s_dst = tensor_va(dst) + s_off,
        .d_state   = (uint32_t)nc,
        .dim       = (uint32_t)nr,
        .nh        = (uint32_t)nh,
        .nt        = (uint32_t)nt,
        .ns        = (uint32_t)ns,
        .K         = (uint32_t)K,
        .is_mamba2 = (src3->ne[0] == 1) ? 1u : 0u,
        .nh_per_ng = nh_per_ng,
        .mul_hpg   = u32_div_magic(nh_per_ng),
        .s_nb1     = (uint32_t)src0->nb[1],
        .s_nb2     = (uint32_t)src0->nb[2],
        .s_nb3     = (uint32_t)src0->nb[3],
        .x_nb1     = (uint32_t)src1->nb[1],
        .x_nb2     = (uint32_t)src1->nb[2],
        .x_nb3     = (uint32_t)src1->nb[3],
        .dt_nb1    = (uint32_t)src2->nb[1],
        .dt_nb2    = (uint32_t)src2->nb[2],
        .A_nb1     = (uint32_t)src3->nb[1],
        .B_nb1     = (uint32_t)src4->nb[1],
        .B_nb2     = (uint32_t)src4->nb[2],
        .B_nb3     = (uint32_t)src4->nb[3],
        .C_nb1     = (uint32_t)src5->nb[1],
        .C_nb2     = (uint32_t)src5->nb[2],
        .C_nb3     = (uint32_t)src5->nb[3],
        .ids_nb0   = (uint32_t)src6->nb[0],
        .y_nb2     = (uint32_t)(nr * nh * (int64_t)sizeof(float)),
        .y_nb3     = (uint32_t)(nr * nh * nt * (int64_t)sizeof(float)),
        .pad       = {0u, 0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "ssm_scan_f32"),
        (uint32_t)nr * 32u, (uint32_t)nh, (uint32_t)ns,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_tri(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t ttype   = (uint32_t)((const int32_t *)dst->op_params)[0];
    const uint32_t is_b16  = (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) ? 1u : 0u;
    const uint64_t base_s  = tensor_va(src0);
    const uint64_t base_d  = tensor_va(dst);
    const uint32_t gx      = align_up_u32((uint32_t)dst->ne[0], 64u);
    const bool can_batch_2 = dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += can_batch_2 ? 65535 : 1) {
            const uint32_t c2 = can_batch_2 ? (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2)) : 1u;
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1 += 65535) {
                const uint32_t c1 = (uint32_t)((dst->ne[1] - i1 > 65535) ? 65535 : (dst->ne[1] - i1));
                struct ka_tri ka = {
                    .ptr_src = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .ne0     = (uint32_t)dst->ne[0],
                    .ttype   = ttype,
                    .is_b16  = is_b16,
                    .nb1     = (uint32_t)dst->nb[1],
                    .nb2     = can_batch_2 ? (uint32_t)dst->nb[2] : 0u,
                    .i1_base = (uint32_t)i1,
                    .pad     = {0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "tri"),
                    gx, c1, c2,
                    64u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_cumsum_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx     = (uint32_t)dst->ne[1] * 256u;
    const bool can_2d =
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2 += can_2d ? 65535 : 1) {
            const uint32_t c2 = can_2d ? (uint32_t)((dst->ne[2] - i2 > 65535) ? 65535 : (dst->ne[2] - i2)) : 1u;
            struct ka_cumsum ka = {
                .ptr_src = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0     = (uint32_t)dst->ne[0],
                .src_nb1 = (uint32_t)src0->nb[1],
                .dst_nb1 = (uint32_t)dst->nb[1],
                .src_nb2 = can_2d ? (uint32_t)src0->nb[2] : 0u,
                .dst_nb2 = can_2d ? (uint32_t)dst->nb[2]  : 0u,
                .pad     = {0u, 0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "cumsum_f32"),
                gx, c2, 1u,
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_solve_tri_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0]; /* A [n, n, B1, B2] */
    const struct ggml_tensor * src1 = dst->src[1]; /* B [k, n, B1, B2] */
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_solve_tri ka = {
        .ptr_A = tensor_va(src0),
        .ptr_B = tensor_va(src1),
        .ptr_X = tensor_va(dst),
        .n     = (uint32_t)src0->ne[0],
        .k     = (uint32_t)src1->ne[0],
        .A_nb1 = (uint32_t)src0->nb[1],
        .A_nb2 = (uint32_t)src0->nb[2],
        .A_nb3 = (uint32_t)src0->nb[3],
        .B_nb1 = (uint32_t)src1->nb[1],
        .B_nb2 = (uint32_t)src1->nb[2],
        .B_nb3 = (uint32_t)src1->nb[3],
        .X_nb1 = (uint32_t)dst->nb[1],
        .X_nb2 = (uint32_t)dst->nb[2],
        .X_nb3 = (uint32_t)dst->nb[3],
        .pad   = {0u, 0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "solve_tri_f32"),
        align_up_u32((uint32_t)src1->ne[0], 64u), (uint32_t)dst->ne[2], (uint32_t)dst->ne[3],
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_rwkv_wkv6_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t T      = dst->src[1]->ne[2];
    const int64_t C      = dst->ne[0];
    const int64_t HEADS  = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    if (T == 0 || C == 0 || HEADS == 0 || n_seqs == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int64_t S      = C / HEADS;
    const int64_t T_seq  = T / n_seqs;
    const uint64_t base_d = tensor_va(dst);
    struct ka_rwkv_wkv6 ka = {
        .ptr_k         = tensor_va(dst->src[0]),
        .ptr_v         = tensor_va(dst->src[1]),
        .ptr_r         = tensor_va(dst->src[2]),
        .ptr_tf        = tensor_va(dst->src[3]),
        .ptr_td        = tensor_va(dst->src[4]),
        .ptr_state_in  = tensor_va(dst->src[5]),
        .ptr_dst       = base_d,
        .ptr_state_out = base_d + (uint64_t)(C * T) * sizeof(float),
        .S             = (uint32_t)S,
        .C_bytes       = (uint32_t)(C * (int64_t)sizeof(float)),
        .T_seq         = (uint32_t)T_seq,
        .seq_tok_bytes = (uint32_t)(T_seq * C * (int64_t)sizeof(float)),
        .seq_st_bytes  = (uint32_t)(S * C * (int64_t)sizeof(float)),
        .pad           = {0u, 0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "rwkv_wkv6_f32"),
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_gla_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t T      = dst->src[1]->ne[2];
    const int64_t C      = dst->ne[0];
    const int64_t HEADS  = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    if (T == 0 || C == 0 || HEADS == 0 || n_seqs == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int64_t S      = C / HEADS;
    const int64_t T_seq  = T / n_seqs;
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(float));
    const uint64_t base_d = tensor_va(dst);
    struct ka_gla ka = {
        .ptr_k         = tensor_va(dst->src[0]),
        .ptr_v         = tensor_va(dst->src[1]),
        .ptr_q         = tensor_va(dst->src[2]),
        .ptr_g         = tensor_va(dst->src[3]),
        .ptr_state_in  = tensor_va(dst->src[4]),
        .ptr_dst       = base_d,
        .ptr_state_out = base_d + (uint64_t)(C * T) * sizeof(float),
        .S             = (uint32_t)S,
        .C_bytes       = (uint32_t)(C * (int64_t)sizeof(float)),
        .T_seq         = (uint32_t)T_seq,
        .seq_tok_bytes = (uint32_t)(T_seq * C * (int64_t)sizeof(float)),
        .seq_st_bytes  = (uint32_t)(S * C * (int64_t)sizeof(float)),
        .scale         = scale,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "gla_f32"),
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_rwkv_wkv7_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t T      = dst->src[1]->ne[2];
    const int64_t C      = dst->ne[0];
    const int64_t HEADS  = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    if (T == 0 || C == 0 || HEADS == 0 || n_seqs == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int64_t S      = C / HEADS;
    const int64_t T_seq  = T / n_seqs;
    const uint64_t base_d = tensor_va(dst);
    struct ka_rwkv_wkv7 ka = {
        .ptr_r         = tensor_va(dst->src[0]),
        .ptr_w         = tensor_va(dst->src[1]),
        .ptr_k         = tensor_va(dst->src[2]),
        .ptr_v         = tensor_va(dst->src[3]),
        .ptr_a         = tensor_va(dst->src[4]),
        .ptr_b         = tensor_va(dst->src[5]),
        .ptr_state_in  = tensor_va(dst->src[6]),
        .ptr_dst       = base_d,
        .ptr_state_out = base_d + (uint64_t)(C * T) * sizeof(float),
        .S             = (uint32_t)S,
        .C_bytes       = (uint32_t)(C * (int64_t)sizeof(float)),
        .T_seq         = (uint32_t)T_seq,
        .seq_tok_bytes = (uint32_t)(T_seq * C * (int64_t)sizeof(float)),
        .seq_st_bytes  = (uint32_t)(S * C * (int64_t)sizeof(float)),
        .pad           = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "rwkv_wkv7_f32"),
        (uint32_t)S * 32u, (uint32_t)HEADS, (uint32_t)n_seqs,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_dsv4_hc_comb_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * mixes = dst->src[0];
    const struct ggml_tensor * scale = dst->src[1];
    const struct ggml_tensor * base  = dst->src[2];
    const int64_t n_tokens = mixes->ne[1];
    if (n_tokens == 0) {
        return GGML_STATUS_SUCCESS;
    }
    float eps = 0.0f;
    memcpy(&eps, &dst->op_params[0], sizeof(eps));
    const int32_t n_iter = dst->op_params[1];
    struct ka_dsv4_hc_comb ka = {
        .ptr_mixes = tensor_va(mixes),
        .ptr_scale = tensor_va(scale),
        .ptr_base  = tensor_va(base),
        .ptr_dst   = tensor_va(dst),
        .n_tokens  = (uint32_t)n_tokens,
        .n_iter    = (uint32_t)n_iter,
        .eps       = eps,
        .nbm0      = (uint32_t)mixes->nb[0],
        .nbm1      = (uint32_t)mixes->nb[1],
        .nbs0      = (uint32_t)scale->nb[0],
        .nbb0      = (uint32_t)base->nb[0],
        .nbd0      = (uint32_t)dst->nb[0],
        .nbd1      = (uint32_t)dst->nb[1],
        .nbd2      = (uint32_t)dst->nb[2],
    };
    uint32_t gx = (uint32_t)(((n_tokens + 63) / 64) * 64);
    return dispatch_async(bctx, SPASM_K(bctx, "dsv4_hc_comb_f32"), gx, 1u, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
}

enum ggml_status op_dsv4_hc_pre_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * x = dst->src[0];
    const struct ggml_tensor * w = dst->src[1];
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    if (n_embd == 0 || hc == 0 || n_tokens == 0) {
        return GGML_STATUS_SUCCESS;
    }
    float scale = 0.0f;
    memcpy(&scale, &dst->op_params[0], sizeof(scale));
    const uint32_t gated = dst->op_params[1] != 0 ? 1u : 0u;
    const uint32_t gx = (uint32_t)(((n_embd + 63) / 64) * 64);
    const uint64_t base_x = tensor_va(x);
    const uint64_t base_w = tensor_va(w);
    const uint64_t base_d = tensor_va(dst);
    const size_t w_tok_stride = gated ? w->nb[2] : w->nb[1];

    /* RDNA 3.5 decode/speculative fast path: vectorized b128 DSV4_HC_PRE + fused Q8_1!
     * Eliminates 80 quantize_q8_1 dispatches + 80 full GPU barriers per step on Qwen4-35B-A3B. */
    if (SPASM_K(bctx, "dsv4_hc_pre_q8_1_w64") != NULL &&
        n_embd >= 256 && (n_embd % 32) == 0 &&
        n_tokens >= 1 && n_tokens <= 16 &&
        x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        x->nb[1] <= (size_t)UINT32_MAX && x->nb[2] <= (size_t)UINT32_MAX &&
        w->nb[1] <= (size_t)UINT32_MAX && w->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1] <= (size_t)UINT32_MAX) {
        const size_t qs_bytes   = (size_t)n_tokens * (size_t)n_embd;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = (size_t)n_tokens * (size_t)(n_embd / 32) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
                bctx->next_no_barrier = false;
            }
            bctx->moe_tiles_valid = false;
            struct ka_dsv4_hc_pre_q8_1 ka = {
                .ptr_x   = base_x,
                .ptr_w   = base_w,
                .ptr_dst = base_d,
                .ptr_qs  = bctx->q8_1_scratch_va,
                .ptr_ds  = bctx->q8_1_scratch_va + (uint64_t)ds_off,
                .n_embd  = (uint32_t)n_embd,
                .hc      = (uint32_t)hc,
                .scale   = scale,
                .gated   = gated,
                .nbx1    = (uint32_t)x->nb[1],
                .nbx2    = (uint32_t)x->nb[2],
                .nbw1    = (uint32_t)w->nb[1],
                .nbw2    = (uint32_t)w->nb[2],
                .nbd1    = (uint32_t)dst->nb[1],
                .pad     = 0u,
            };
            const uint32_t n_vec4 = (uint32_t)(n_embd / 4);
            const uint32_t grid_x = ((n_vec4 + 63u) / 64u) * 64u;
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "dsv4_hc_pre_q8_1_w64"),
                grid_x, (uint32_t)n_tokens, 1u,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                bctx->q8_1_valid = false;
                return st;
            }
            bctx->q8_1_valid  = true;
            bctx->q8_1_src_lo = base_d;
            bctx->q8_1_src_hi = base_d + q8_1_tensor_va_span(dst);
            bctx->q8_1_k      = (uint32_t)n_embd;
            bctx->q8_1_n      = (uint32_t)n_tokens;
            bctx->q8_1_ne12   = 1u;
            bctx->q8_1_nb11   = (uint32_t)dst->nb[1];
            bctx->q8_1_nb12   = (uint32_t)dst->nb[2];
            return GGML_STATUS_SUCCESS;
        }
    }
    for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
        int64_t chunk = n_tokens - t0;
        if (chunk > 65535) chunk = 65535;
        struct ka_dsv4_hc_pre ka = {
            .ptr_x   = base_x + (uint64_t)t0 * x->nb[2],
            .ptr_w   = base_w + (uint64_t)t0 * w_tok_stride,
            .ptr_dst = base_d + (uint64_t)t0 * dst->nb[1],
            .n_embd  = (uint32_t)n_embd,
            .hc      = (uint32_t)hc,
            .scale   = scale,
            .gated   = gated,
            .nbx0    = (uint32_t)x->nb[0],
            .nbx1    = (uint32_t)x->nb[1],
            .nbx2    = (uint32_t)x->nb[2],
            .nbw0    = (uint32_t)w->nb[0],
            .nbw1    = (uint32_t)w->nb[1],
            .nbw2    = (uint32_t)w->nb[2],
            .nbd0    = (uint32_t)dst->nb[0],
            .nbd1    = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "dsv4_hc_pre_f32"), gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_dsv4_hc_post_f32_ex(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * post_override,
    float post_scale,
    bool do_sigmoid
) {
    const struct ggml_tensor * x    = dst->src[0];
    const struct ggml_tensor * res  = dst->src[1];
    const struct ggml_tensor * post = post_override ? post_override : dst->src[2];
    const struct ggml_tensor * comb = dst->src[3];
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = res->ne[1];
    const int64_t n_tokens = x->ne[1];
    if (n_embd == 0 || hc == 0 || n_tokens == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t gx = (uint32_t)(((n_embd + 63) / 64) * 64);
    const uint64_t base_x = tensor_va(x);
    const uint64_t base_r = tensor_va(res);
    const uint64_t base_p = tensor_va(post);
    const uint64_t base_c = comb ? tensor_va(comb) : 0u;
    const uint64_t base_d = tensor_va(dst);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
        int64_t chunk = n_tokens - t0;
        if (chunk > 65535) chunk = 65535;
        struct ka_dsv4_hc_post ka = {
            .ptr_x    = base_x + (uint64_t)t0 * x->nb[1],
            .ptr_res  = base_r + (uint64_t)t0 * res->nb[2],
            .ptr_post = base_p + (uint64_t)t0 * post->nb[1],
            .ptr_comb = comb ? (base_c + (uint64_t)t0 * comb->nb[2]) : 0u,
            .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[2],
            .n_embd   = (uint32_t)n_embd,
            .hc       = (uint32_t)hc,
            .nbx0     = (uint32_t)x->nb[0],
            .nbx1     = (uint32_t)x->nb[1],
            .nbr0     = (uint32_t)res->nb[0],
            .nbr1     = (uint32_t)res->nb[1],
            .nbr2     = (uint32_t)res->nb[2],
            .nbp0     = (uint32_t)post->nb[0],
            .nbp1     = (uint32_t)post->nb[1],
            .nbc0     = comb ? (uint32_t)comb->nb[0] : 0u,
            .nbc1     = comb ? (uint32_t)comb->nb[1] : 0u,
            .nbc2     = comb ? (uint32_t)comb->nb[2] : 0u,
            .nbd0     = (uint32_t)dst->nb[0],
            .nbd1     = (uint32_t)dst->nb[1],
            .nbd2     = (uint32_t)dst->nb[2],
            .post_sc  = post_scale,
            .flags    = do_sigmoid ? 1u : 0u,
            .pad0     = 0u,
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "dsv4_hc_post_f32"), gx, (uint32_t)hc, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_dsv4_hc_post_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    return op_dsv4_hc_post_f32_ex(bctx, dst, NULL, 1.0f, false);
}

int lightning_indexer_k_type(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:    return 0;
        case GGML_TYPE_F16:    return 1;
        case GGML_TYPE_BF16:   return 2;
        case GGML_TYPE_Q8_0:   return 3;
        case GGML_TYPE_Q4_0:   return 4;
        case GGML_TYPE_Q4_1:   return 5;
        case GGML_TYPE_Q5_0:   return 6;
        case GGML_TYPE_Q5_1:   return 7;
        case GGML_TYPE_IQ4_NL: return 8;
        default:               return -1;
    }
}

enum ggml_status op_im2col(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t s0    = dst->op_params[0];
    const int32_t s1    = dst->op_params[1];
    const int32_t p0    = dst->op_params[2];
    const int32_t p1    = dst->op_params[3];
    const int32_t d0    = dst->op_params[4];
    const int32_t d1    = dst->op_params[5];
    const bool    is_2D = dst->op_params[6] == 1;

    const int64_t N  = is_2D ? src1->ne[3] : src1->ne[2];
    const int64_t IC = is_2D ? src1->ne[2] : src1->ne[1];
    const int64_t IH = is_2D ? src1->ne[1] : 1;
    const int64_t IW = src1->ne[0];
    const int64_t KH = is_2D ? src0->ne[1] : 1;
    const int64_t KW = src0->ne[0];
    const int64_t OH = is_2D ? dst->ne[2]  : 1;
    const int64_t OW = dst->ne[1];
    const int64_t col_size = IC * KH * KW;
    if (N == 0 || OH == 0 || OW == 0 || col_size == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const size_t nb_n  = is_2D ? src1->nb[3] : src1->nb[2];
    const size_t nb_ic = is_2D ? src1->nb[2] : src1->nb[1];
    const size_t nb_w  = src1->nb[0];
    const size_t nb_h  = is_2D ? (size_t)IW * nb_w : 0;
    const uint32_t src_f16 = (src1->type == GGML_TYPE_F16) ? 1u : 0u;
    const uint32_t dst_f16 = (dst->type  == GGML_TYPE_F16) ? 1u : 0u;
    const size_t dst_eb = dst_f16 ? 2u : 4u;
    const uint64_t base_s = tensor_va(src1);
    const uint64_t base_d = tensor_va(dst);

    if (!is_2D && IC == 1 && KW > 0 &&
        nb_w <= (size_t)UINT32_MAX && nb_n <= (size_t)UINT32_MAX &&
        (uint64_t)N * (uint64_t)OW * (uint64_t)KW <= (uint64_t)UINT32_MAX) {
        uint32_t swap = (OW < 64 && N >= OW) ? 1u : 0u;
        int64_t fast = swap ? N : OW;
        int64_t slow = swap ? OW : N;
        if (fast * KW >= (1LL << 23) || slow > 65535) {
            swap ^= 1u;
            fast = swap ? N : OW;
            slow = swap ? OW : N;
        }
        if (fast * KW < (1LL << 23) && slow <= 65535) {
            const uint32_t total_x = (uint32_t)(fast * KW);
            struct ka_im2col_1d_flat ka = {
                .ptr_src = base_s,
                .ptr_dst = base_d,
                .total_x = total_x,
                .KW      = (uint32_t)KW,
                .inv_KW  = (float)(1.0 / (double)KW),
                .IW      = (uint32_t)IW,
                .s0      = s0,
                .p0      = p0,
                .d0      = d0,
                .OW      = (uint32_t)OW,
                .nb_w    = (uint32_t)nb_w,
                .nb_n    = (uint32_t)nb_n,
                .flags   = src_f16 | (dst_f16 << 1) | (swap << 2),
                .pad0    = 0u,
            };
            return dispatch_async(bctx, SPASM_K(bctx, "im2col_1d_flat"), align_up_u32(total_x, 64u), (uint32_t)slow, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        }
    }

    const uint32_t gx = (uint32_t)(((col_size + 63) / 64) * 64);

    for (int64_t in = 0; in < N; in++) {
        const uint64_t p_src = base_s + (uint64_t)in * nb_n;
        const uint64_t p_dst = base_d + (uint64_t)(in * OH * OW * col_size) * dst_eb;
        for (int64_t ow0 = 0; ow0 < OW; ow0 += 65535) {
            int64_t ow_chunk = OW - ow0;
            if (ow_chunk > 65535) ow_chunk = 65535;
            struct ka_im2col ka = {
                .ptr_src     = p_src,
                .ptr_dst     = p_dst,
                .col_size    = (uint32_t)col_size,
                .OW          = (uint32_t)OW,
                .iow_base    = (uint32_t)ow0,
                .flags       = src_f16 | (dst_f16 << 1),
                .KW          = (uint32_t)KW,
                .KH          = (uint32_t)KH,
                .KD          = 1u,
                .IW          = (uint32_t)IW,
                .IH          = (uint32_t)IH,
                .ID          = 1u,
                .inv_KW      = (float)(1.0 / (double)KW),
                .inv_KH      = (float)(1.0 / (double)KH),
                .inv_KD      = 1.0f,
                .s0          = s0,
                .s1          = s1,
                .p0          = p0,
                .p1          = p1,
                .d0          = d0,
                .d1          = d1,
                .d2          = 1,
                .iod_s2_m_p2 = 0,
                .nb_w        = (uint32_t)nb_w,
                .nb_h        = (uint32_t)nb_h,
                .nb_d        = 0u,
                .nb_ic       = (uint32_t)nb_ic,
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "im2col"), gx, (uint32_t)ow_chunk, (uint32_t)OH, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_im2col_3d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int64_t IC = dst->op_params[9];

    const int64_t N  = src1->ne[3] / IC;
    const int64_t ID = src1->ne[2];
    const int64_t IH = src1->ne[1];
    const int64_t IW = src1->ne[0];
    const int64_t KD = src0->ne[2];
    const int64_t KH = src0->ne[1];
    const int64_t KW = src0->ne[0];
    const int64_t OD = dst->ne[3] / N;
    const int64_t OH = dst->ne[2];
    const int64_t OW = dst->ne[1];
    const int64_t col_size = IC * KD * KH * KW;
    if (N == 0 || OD == 0 || OH == 0 || OW == 0 || col_size == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t src_f16 = (src1->type == GGML_TYPE_F16) ? 1u : 0u;
    const uint32_t dst_f16 = (dst->type  == GGML_TYPE_F16) ? 1u : 0u;
    const size_t dst_eb = dst_f16 ? 2u : 4u;
    const uint64_t base_s = tensor_va(src1);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((col_size + 63) / 64) * 64);

    for (int64_t in = 0; in < N; in++) {
        const uint64_t p_src = base_s + (uint64_t)(in * IC) * src1->nb[3];
        for (int64_t iod = 0; iod < OD; iod++) {
            const uint64_t p_dst = base_d + (uint64_t)((in * OD + iod) * OH * OW * col_size) * dst_eb;
            for (int64_t ow0 = 0; ow0 < OW; ow0 += 65535) {
                int64_t ow_chunk = OW - ow0;
                if (ow_chunk > 65535) ow_chunk = 65535;
                struct ka_im2col ka = {
                    .ptr_src     = p_src,
                    .ptr_dst     = p_dst,
                    .col_size    = (uint32_t)col_size,
                    .OW          = (uint32_t)OW,
                    .iow_base    = (uint32_t)ow0,
                    .flags       = src_f16 | (dst_f16 << 1),
                    .KW          = (uint32_t)KW,
                    .KH          = (uint32_t)KH,
                    .KD          = (uint32_t)KD,
                    .IW          = (uint32_t)IW,
                    .IH          = (uint32_t)IH,
                    .ID          = (uint32_t)ID,
                    .inv_KW      = (float)(1.0 / (double)KW),
                    .inv_KH      = (float)(1.0 / (double)KH),
                    .inv_KD      = (float)(1.0 / (double)KD),
                    .s0          = s0,
                    .s1          = s1,
                    .p0          = p0,
                    .p1          = p1,
                    .d0          = d0,
                    .d1          = d1,
                    .d2          = d2,
                    .iod_s2_m_p2 = (int32_t)(iod * s2 - p2),
                    .nb_w        = (uint32_t)src1->nb[0],
                    .nb_h        = (uint32_t)src1->nb[1],
                    .nb_d        = (uint32_t)src1->nb[2],
                    .nb_ic       = (uint32_t)src1->nb[3],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "im2col"), gx, (uint32_t)ow_chunk, (uint32_t)OH, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_col2im_1d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int32_t s0 = dst->op_params[0];
    const int64_t OC = dst->op_params[1];
    const int32_t p0 = dst->op_params[2];
    const int64_t K_OC  = src->ne[0];
    const int64_t T_in  = src->ne[1];
    const int64_t K     = K_OC / OC;
    const int64_t T_out = dst->ne[0];
    if (OC == 0 || T_out == 0) {
        return GGML_STATUS_SUCCESS;
    }
    uint32_t elem_type = 0u;
    if (src->type == GGML_TYPE_F16)  elem_type = 1u;
    if (src->type == GGML_TYPE_BF16) elem_type = 2u;
    const uint32_t gx = (uint32_t)(((T_out + 63) / 64) * 64);
    for (int64_t oc0 = 0; oc0 < OC; oc0 += 65535) {
        int64_t oc_chunk = OC - oc0;
        if (oc_chunk > 65535) oc_chunk = 65535;
        struct ka_col2im_1d ka = {
            .ptr_src   = tensor_va(src),
            .ptr_dst   = tensor_va(dst),
            .T_out     = (uint32_t)T_out,
            .T_in      = (uint32_t)T_in,
            .K         = (uint32_t)K,
            .K_OC      = (uint32_t)K_OC,
            .s0        = (uint32_t)s0,
            .p0        = p0,
            .inv_s0    = (float)(1.0 / (double)s0),
            .elem_type = elem_type,
            .oc_base   = (uint32_t)oc0,
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "col2im_1d"), gx, (uint32_t)oc_chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_conv_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * knl = dst->src[0];
    const struct ggml_tensor * src = dst->src[1];
    const int64_t N     = dst->ne[3];
    const int64_t OC    = knl->ne[3];
    const int64_t IC    = src->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    if (N == 0 || OC == 0 || dst_w == 0 || dst_h == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_k = tensor_va(knl);
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((dst_w + 63) / 64) * 64);
    const uint32_t knl_f16 = (knl->type == GGML_TYPE_F16) ? 1u : 0u;

    for (int64_t b = 0; b < N; b++) {
        for (int64_t oc0 = 0; oc0 < OC; oc0 += 65535) {
            int64_t oc_chunk = OC - oc0;
            if (oc_chunk > 65535) oc_chunk = 65535;
            struct ka_conv_nd ka = {
                .ptr_knl    = base_k,
                .ptr_src    = base_s + (uint64_t)b * src->nb[3],
                .ptr_dst    = base_d + (uint64_t)b * dst->nb[3],
                .dst_w      = (uint32_t)dst_w,
                .oc_base    = (uint32_t)oc0,
                .IC         = (uint32_t)IC,
                .KW         = (uint32_t)knl->ne[0],
                .KH         = (uint32_t)knl->ne[1],
                .KD         = 1u,
                .IW         = (uint32_t)src->ne[0],
                .IH         = (uint32_t)src->ne[1],
                .ID         = 1u,
                .knl_f16    = knl_f16,
                .s0         = dst->op_params[0],
                .s1         = dst->op_params[1],
                .p0         = dst->op_params[2],
                .p1         = dst->op_params[3],
                .d0         = dst->op_params[4],
                .d1         = dst->op_params[5],
                .d2         = 1,
                .dz_s2_m_p2 = 0,
                .nbs_w      = (uint32_t)src->nb[0],
                .nbs_h      = (uint32_t)src->nb[1],
                .nbs_d      = 0u,
                .nbs_ic     = (uint32_t)src->nb[2],
                .nbk_w      = (uint32_t)knl->nb[0],
                .nbk_h      = (uint32_t)knl->nb[1],
                .nbk_d      = 0u,
                .nbk_ic     = (uint32_t)knl->nb[2],
                .nbk_oc     = (uint32_t)knl->nb[3],
                .nbd_w      = (uint32_t)dst->nb[0],
                .nbd_h      = (uint32_t)dst->nb[1],
                .nbd_oc     = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "conv_nd"), gx, (uint32_t)dst_h, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_conv_3d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * knl = dst->src[0];
    const struct ggml_tensor * src = dst->src[1];
    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int64_t IC = dst->op_params[9];
    const int64_t N  = dst->op_params[10];
    const int64_t OC = dst->op_params[11];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];
    if (N == 0 || OC == 0 || dst_w == 0 || dst_h == 0 || dst_d == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_k = tensor_va(knl);
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((dst_w + 63) / 64) * 64);
    const uint32_t knl_f16 = (knl->type == GGML_TYPE_F16) ? 1u : 0u;

    for (int64_t b = 0; b < N; b++) {
        const uint64_t p_src = base_s + (uint64_t)(b * IC) * src->nb[3];
        for (int64_t dz = 0; dz < dst_d; dz++) {
            const uint64_t p_dst = base_d + (uint64_t)(b * OC) * dst->nb[3] + (uint64_t)dz * dst->nb[2];
            for (int64_t oc0 = 0; oc0 < OC; oc0 += 65535) {
                int64_t oc_chunk = OC - oc0;
                if (oc_chunk > 65535) oc_chunk = 65535;
                struct ka_conv_nd ka = {
                    .ptr_knl    = base_k,
                    .ptr_src    = p_src,
                    .ptr_dst    = p_dst,
                    .dst_w      = (uint32_t)dst_w,
                    .oc_base    = (uint32_t)oc0,
                    .IC         = (uint32_t)IC,
                    .KW         = (uint32_t)knl->ne[0],
                    .KH         = (uint32_t)knl->ne[1],
                    .KD         = (uint32_t)knl->ne[2],
                    .IW         = (uint32_t)src->ne[0],
                    .IH         = (uint32_t)src->ne[1],
                    .ID         = (uint32_t)src->ne[2],
                    .knl_f16    = knl_f16,
                    .s0         = s0,
                    .s1         = s1,
                    .p0         = p0,
                    .p1         = p1,
                    .d0         = d0,
                    .d1         = d1,
                    .d2         = d2,
                    .dz_s2_m_p2 = (int32_t)(dz * s2 - p2),
                    .nbs_w      = (uint32_t)src->nb[0],
                    .nbs_h      = (uint32_t)src->nb[1],
                    .nbs_d      = (uint32_t)src->nb[2],
                    .nbs_ic     = (uint32_t)src->nb[3],
                    .nbk_w      = (uint32_t)knl->nb[0],
                    .nbk_h      = (uint32_t)knl->nb[1],
                    .nbk_d      = (uint32_t)knl->nb[2],
                    .nbk_ic     = (uint32_t)knl->nb[3],
                    .nbk_oc     = (uint32_t)((uint64_t)IC * knl->nb[3]),
                    .nbd_w      = (uint32_t)dst->nb[0],
                    .nbd_h      = (uint32_t)dst->nb[1],
                    .nbd_oc     = (uint32_t)dst->nb[3],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "conv_nd"), gx, (uint32_t)dst_h, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_conv_2d_dw(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * knl = dst->src[0];
    const struct ggml_tensor * src = dst->src[1];
    const int64_t C     = src->ne[2];
    const int64_t N     = src->ne[3];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    if (C == 0 || N == 0 || dst_w == 0 || dst_h == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_k = tensor_va(knl);
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((dst_w + 63) / 64) * 64);
    const uint32_t knl_f16 = (knl->type == GGML_TYPE_F16) ? 1u : 0u;

    for (int64_t b = 0; b < N; b++) {
        for (int64_t c0 = 0; c0 < C; c0 += 65535) {
            int64_t c_chunk = C - c0;
            if (c_chunk > 65535) c_chunk = 65535;
            struct ka_conv_2d_dw ka = {
                .ptr_knl = base_k,
                .ptr_src = base_s + (uint64_t)b * src->nb[3],
                .ptr_dst = base_d + (uint64_t)b * dst->nb[3],
                .dst_w   = (uint32_t)dst_w,
                .c_base  = (uint32_t)c0,
                .KW      = (uint32_t)knl->ne[0],
                .KH      = (uint32_t)knl->ne[1],
                .IW      = (uint32_t)src->ne[0],
                .IH      = (uint32_t)src->ne[1],
                .knl_f16 = knl_f16,
                .s0      = dst->op_params[0],
                .s1      = dst->op_params[1],
                .p0      = dst->op_params[2],
                .p1      = dst->op_params[3],
                .d0      = dst->op_params[4],
                .d1      = dst->op_params[5],
                .nbs0    = (uint32_t)src->nb[0],
                .nbs1    = (uint32_t)src->nb[1],
                .nbs2    = (uint32_t)src->nb[2],
                .nbk0    = (uint32_t)knl->nb[0],
                .nbk1    = (uint32_t)knl->nb[1],
                .nbk3    = (uint32_t)knl->nb[3],
                .nbd0    = (uint32_t)dst->nb[0],
                .nbd1    = (uint32_t)dst->nb[1],
                .nbd2    = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "conv_2d_dw"), gx, (uint32_t)dst_h, (uint32_t)c_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_conv_transpose_1d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * knl = dst->src[0];
    const struct ggml_tensor * src = dst->src[1];
    const int32_t stride = dst->op_params[0];
    const int64_t Dw   = dst->ne[0];
    const int64_t Cout = dst->ne[1];
    const int64_t Cin  = knl->ne[2];
    if (Dw == 0 || Cout == 0 || Cin == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t gx = (uint32_t)(((Dw + 63) / 64) * 64);
    const uint32_t knl_f16 = (knl->type == GGML_TYPE_F16) ? 1u : 0u;
    for (int64_t oc0 = 0; oc0 < Cout; oc0 += 65535) {
        int64_t oc_chunk = Cout - oc0;
        if (oc_chunk > 65535) oc_chunk = 65535;
        struct ka_conv_transpose_nd ka = {
            .ptr_knl = tensor_va(knl),
            .ptr_src = tensor_va(src),
            .ptr_dst = tensor_va(dst),
            .Dw      = (uint32_t)Dw,
            .oc_base = (uint32_t)oc0,
            .Sw      = (uint32_t)src->ne[0],
            .Sh      = 1u,
            .Kw      = (uint32_t)knl->ne[0],
            .Kh      = 1u,
            .Cin     = (uint32_t)Cin,
            .stride  = (uint32_t)stride,
            .inv_str = (float)(1.0 / (double)stride),
            .knl_f16 = knl_f16,
            .nb00    = (uint32_t)knl->nb[0],
            .nb01    = 0u,
            .nb02    = (uint32_t)knl->nb[1],
            .nb03    = (uint32_t)knl->nb[2],
            .nb11    = 0u,
            .nb12    = (uint32_t)src->nb[1],
            .nbd1    = 0u,
            .nbd2    = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "conv_transpose_nd"), gx, 1u, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_conv_transpose_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * knl = dst->src[0];
    const struct ggml_tensor * src = dst->src[1];
    const int32_t stride = dst->op_params[0];
    const int64_t Dw   = dst->ne[0];
    const int64_t Dh   = dst->ne[1];
    const int64_t Cout = dst->ne[2];
    const int64_t N    = dst->ne[3];
    const int64_t Cin  = knl->ne[3];
    if (Dw == 0 || Dh == 0 || Cout == 0 || N == 0 || Cin == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_k = tensor_va(knl);
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((Dw + 63) / 64) * 64);
    const uint32_t knl_f16 = (knl->type == GGML_TYPE_F16) ? 1u : 0u;
    for (int64_t b = 0; b < N; b++) {
        for (int64_t oc0 = 0; oc0 < Cout; oc0 += 65535) {
            int64_t oc_chunk = Cout - oc0;
            if (oc_chunk > 65535) oc_chunk = 65535;
            struct ka_conv_transpose_nd ka = {
                .ptr_knl = base_k,
                .ptr_src = base_s + (uint64_t)b * src->nb[3],
                .ptr_dst = base_d + (uint64_t)b * dst->nb[3],
                .Dw      = (uint32_t)Dw,
                .oc_base = (uint32_t)oc0,
                .Sw      = (uint32_t)src->ne[0],
                .Sh      = (uint32_t)src->ne[1],
                .Kw      = (uint32_t)knl->ne[0],
                .Kh      = (uint32_t)knl->ne[1],
                .Cin     = (uint32_t)Cin,
                .stride  = (uint32_t)stride,
                .inv_str = (float)(1.0 / (double)stride),
                .knl_f16 = knl_f16,
                .nb00    = (uint32_t)knl->nb[0],
                .nb01    = (uint32_t)knl->nb[1],
                .nb02    = (uint32_t)knl->nb[2],
                .nb03    = (uint32_t)knl->nb[3],
                .nb11    = (uint32_t)src->nb[1],
                .nb12    = (uint32_t)src->nb[2],
                .nbd1    = (uint32_t)dst->nb[1],
                .nbd2    = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "conv_transpose_nd"), gx, (uint32_t)Dh, (uint32_t)oc_chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_pool_1d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int32_t op_mode = dst->op_params[0];
    const int32_t k0 = dst->op_params[1];
    const int32_t s0 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];
    const int64_t nr = ggml_nrows(src);
    if (OW == 0 || nr == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((OW + 63) / 64) * 64);
    const uint32_t src_f16 = (src->type == GGML_TYPE_F16) ? 1u : 0u;
    for (int64_t r0 = 0; r0 < nr; r0 += 65535) {
        int64_t chunk = nr - r0;
        if (chunk > 65535) chunk = 65535;
        struct ka_pool_nd ka = {
            .ptr_src      = base_s + (uint64_t)r0 * src->nb[1],
            .ptr_dst      = base_d + (uint64_t)r0 * dst->nb[1],
            .OW           = (uint32_t)OW,
            .IW           = (uint32_t)IW,
            .IH           = 1u,
            .k0           = (uint32_t)k0,
            .k1           = 1u,
            .s0           = s0,
            .s1           = 1,
            .p0           = p0,
            .p1           = 0,
            .op_mode      = (uint32_t)op_mode,
            .src_f16      = src_f16,
            .div_by_count = 1u,
            .inv_ka       = 1.0f,
            .nbs1         = 0u,
            .nbs_plane    = (uint32_t)src->nb[1],
            .nbd1         = 0u,
            .nbd_plane    = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "pool_nd"), gx, 1u, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_pool_2d(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int32_t op_mode = dst->op_params[0];
    const int32_t k0 = dst->op_params[1];
    const int32_t k1 = dst->op_params[2];
    const int32_t s0 = dst->op_params[3];
    const int32_t s1 = dst->op_params[4];
    const int32_t p0 = dst->op_params[5];
    const int32_t p1 = dst->op_params[6];
    const int64_t IW = src->ne[0];
    const int64_t IH = src->ne[1];
    const int64_t OW = dst->ne[0];
    const int64_t OH = dst->ne[1];
    const int64_t nplanes = src->ne[2] * src->ne[3];
    if (OW == 0 || OH == 0 || nplanes == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((OW + 63) / 64) * 64);
    const uint32_t src_f16 = (src->type == GGML_TYPE_F16) ? 1u : 0u;
    const size_t d_plane_bytes = (size_t)(OW * OH) * sizeof(float);
    for (int64_t p = 0; p < nplanes; p += 65535) {
        int64_t chunk = nplanes - p;
        if (chunk > 65535) chunk = 65535;
        struct ka_pool_nd ka = {
            .ptr_src      = base_s + (uint64_t)p * src->nb[2],
            .ptr_dst      = base_d + (uint64_t)p * d_plane_bytes,
            .OW           = (uint32_t)OW,
            .IW           = (uint32_t)IW,
            .IH           = (uint32_t)IH,
            .k0           = (uint32_t)k0,
            .k1           = (uint32_t)k1,
            .s0           = s0,
            .s1           = s1,
            .p0           = p0,
            .p1           = p1,
            .op_mode      = (uint32_t)op_mode,
            .src_f16      = src_f16,
            .div_by_count = 0u,
            .inv_ka       = (float)(1.0 / (double)((int64_t)k0 * (int64_t)k1)),
            .nbs1         = (uint32_t)src->nb[1],
            .nbs_plane    = (uint32_t)src->nb[2],
            .nbd1         = (uint32_t)(OW * (int64_t)sizeof(float)),
            .nbd_plane    = (uint32_t)d_plane_bytes,
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "pool_nd"), gx, (uint32_t)OH, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_group_norm_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int64_t ne0 = src->ne[0];
    const int64_t ne1 = src->ne[1];
    const int64_t ne2 = src->ne[2];
    const int64_t ne3 = src->ne[3];
    const int32_t n_groups = dst->op_params[0];
    float eps = 0.0f;
    memcpy(&eps, &dst->op_params[1], sizeof(eps));
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0 || n_groups <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int64_t c_per_g = (ne2 + n_groups - 1) / n_groups;
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    for (int64_t i3 = 0; i3 < ne3; i3 += 65535) {
        int64_t chunk = ne3 - i3;
        if (chunk > 65535) chunk = 65535;
        struct ka_group_norm ka = {
            .ptr_src = base_s + (uint64_t)i3 * src->nb[3],
            .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3],
            .ne0     = (uint32_t)ne0,
            .ne1     = (uint32_t)ne1,
            .ne2     = (uint32_t)ne2,
            .c_per_g = (uint32_t)c_per_g,
            .eps     = eps,
            .inv_ne0 = (float)(1.0 / (double)ne0),
            .inv_ne1 = (float)(1.0 / (double)ne1),
            .nbs1    = (uint32_t)src->nb[1],
            .nbs2    = (uint32_t)src->nb[2],
            .nbs3    = (uint32_t)src->nb[3],
            .nbd1    = (uint32_t)dst->nb[1],
            .nbd2    = (uint32_t)dst->nb[2],
            .nbd3    = (uint32_t)dst->nb[3],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "group_norm_f32"), (uint32_t)n_groups * 256u, (uint32_t)chunk, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_upscale_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t ne00 = src->ne[0], ne01 = src->ne[1], ne02 = src->ne[2], ne03 = src->ne[3];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const int32_t mode_flags = dst->op_params[0];
    const int32_t mode = mode_flags & 0xFF;
    float sf0 = (float)ne0 / (float)ne00;
    float sf1 = (float)ne1 / (float)ne01;
    float sf2 = (float)ne2 / (float)ne02;
    float sf3 = (float)ne3 / (float)ne03;
    float pixel_offset = 0.5f;
    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        if (ne0 > 1 && ne00 > 1) sf0 = (float)(ne0 - 1) / (float)(ne00 - 1);
        if (ne1 > 1 && ne01 > 1) sf1 = (float)(ne1 - 1) / (float)(ne01 - 1);
    }
    uint32_t mode_id = (uint32_t)mode;
    if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        mode_id = 3u;
    }
    const float support0  = (1.0f / sf0) > 1.0f ? (1.0f / sf0) : 1.0f;
    const float support1  = (1.0f / sf1) > 1.0f ? (1.0f / sf1) : 1.0f;
    const float invscale0 = 1.0f / support0;
    const float invscale1 = 1.0f / support1;

    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((ne0 + 63) / 64) * 64);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        int64_t i03 = (int64_t)((float)i3 / sf3);
        if (i03 < 0) i03 = 0;
        if (i03 >= ne03) i03 = ne03 - 1;
        for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
            int64_t chunk = ne2 - i20;
            if (chunk > 65535) chunk = 65535;
            struct ka_upscale ka = {
                .ptr_src      = base_s + (uint64_t)i03 * src->nb[3],
                .ptr_dst      = base_d + (uint64_t)i3  * dst->nb[3],
                .ne0          = (uint32_t)ne0,
                .ne00         = (uint32_t)ne00,
                .ne01         = (uint32_t)ne01,
                .ne02         = (uint32_t)ne02,
                .i2_base      = (uint32_t)i20,
                .mode_id      = mode_id,
                .sf0          = sf0,
                .sf1          = sf1,
                .sf2          = sf2,
                .pixel_offset = pixel_offset,
                .support0     = support0,
                .support1     = support1,
                .invscale0    = invscale0,
                .invscale1    = invscale1,
                .nb00         = (uint32_t)src->nb[0],
                .nb01         = (uint32_t)src->nb[1],
                .nb02         = (uint32_t)src->nb[2],
                .nbd0         = (uint32_t)dst->nb[0],
                .nbd1         = (uint32_t)dst->nb[1],
                .nbd2         = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "upscale_f32"), gx, (uint32_t)ne1, (uint32_t)chunk, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_pad_reflect_1d_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int32_t p0 = dst->op_params[0];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((ne0 + 63) / 64) * 64);
    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
            int64_t c2 = ne2 - i20;
            if (c2 > 65535) c2 = 65535;
            for (int64_t i10 = 0; i10 < ne1; i10 += 65535) {
                int64_t c1 = ne1 - i10;
                if (c1 > 65535) c1 = 65535;
                struct ka_pad_reflect_1d ka = {
                    .ptr_src = base_s + (uint64_t)i3 * src->nb[3] + (uint64_t)i20 * src->nb[2] + (uint64_t)i10 * src->nb[1],
                    .ptr_dst = base_d + (uint64_t)i3 * dst->nb[3] + (uint64_t)i20 * dst->nb[2] + (uint64_t)i10 * dst->nb[1],
                    .ne0     = (uint32_t)ne0,
                    .ne00    = (uint32_t)src->ne[0],
                    .p0      = (uint32_t)p0,
                    .nb01    = (uint32_t)src->nb[1],
                    .nb02    = (uint32_t)src->nb[2],
                    .nbd1    = (uint32_t)dst->nb[1],
                    .nbd2    = (uint32_t)dst->nb[2],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "pad_reflect_1d_f32"), gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_timestep_embedding_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int64_t ne00 = src->ne[0];
    const int32_t dim = dst->op_params[0];
    const int32_t max_period = dst->op_params[1];
    const int32_t half = dim / 2;
    if (ne00 == 0 || dim <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)((((half > 0 ? half : 1) + 63) / 64) * 64);
    const float neg_log_s = (half > 0)
        ? (float)((-log((double)max_period) / (double)half) * 1.44269504088896340736)
        : 0.0f;
    for (int64_t i0 = 0; i0 < ne00; i0 += 65535) {
        int64_t chunk = ne00 - i0;
        if (chunk > 65535) chunk = 65535;
        struct ka_timestep_embedding ka = {
            .ptr_src   = base_s + (uint64_t)i0 * src->nb[0],
            .ptr_dst   = base_d + (uint64_t)i0 * dst->nb[1],
            .half      = (uint32_t)half,
            .is_odd    = (uint32_t)(dim & 1),
            .neg_log_s = neg_log_s,
            .nbd1      = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "timestep_embedding_f32"), gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_get_rows_back(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nelements(src1);
    const int64_t dst_rows = dst->ne[1];
    if (nc == 0 || dst_rows == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_s0  = tensor_va(src0);
    const uint64_t base_ids = tensor_va(src1);
    const uint64_t base_d   = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((nc + 63) / 64) * 64);
    const uint32_t src_f16 = (src0->type == GGML_TYPE_F16) ? 1u : 0u;
    for (int64_t r0 = 0; r0 < dst_rows; r0 += 65535) {
        int64_t chunk = dst_rows - r0;
        if (chunk > 65535) chunk = 65535;
        struct ka_get_rows_back ka = {
            .ptr_src0 = base_s0,
            .ptr_ids  = base_ids,
            .ptr_dst  = base_d + (uint64_t)r0 * dst->nb[1],
            .nc       = (uint32_t)nc,
            .nr       = (uint32_t)nr,
            .r_base   = (uint32_t)r0,
            .src_f16  = src_f16,
            .nbs1     = (uint32_t)src0->nb[1],
            .nbd1     = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "get_rows_back"), gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_repeat_back_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src = dst->src[0];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t nr0 = (uint32_t)(src->ne[0] / ne0);
    const uint32_t nr1 = (uint32_t)(src->ne[1] / ne1);
    const uint32_t nr2 = (uint32_t)(src->ne[2] / ne2);
    const uint32_t nr3 = (uint32_t)(src->ne[3] / ne3);
    const uint64_t base_s = tensor_va(src);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = (uint32_t)(((ne0 + 63) / 64) * 64);

    for (int64_t k3 = 0; k3 < ne3; k3++) {
        for (int64_t k20 = 0; k20 < ne2; k20 += 65535) {
            int64_t c2 = ne2 - k20;
            if (c2 > 65535) c2 = 65535;
            for (int64_t k10 = 0; k10 < ne1; k10 += 65535) {
                int64_t c1 = ne1 - k10;
                if (c1 > 65535) c1 = 65535;
                struct ka_repeat_back ka = {
                    .ptr_src = base_s + (uint64_t)k3 * src->nb[3] + (uint64_t)k20 * src->nb[2] + (uint64_t)k10 * src->nb[1],
                    .ptr_dst = base_d + (uint64_t)k3 * dst->nb[3] + (uint64_t)k20 * dst->nb[2] + (uint64_t)k10 * dst->nb[1],
                    .ne0     = (uint32_t)ne0,
                    .nr0     = nr0,
                    .nr1     = nr1,
                    .nr2     = nr2,
                    .nr3     = nr3,
                    .step0   = (uint32_t)(ne0 * (int64_t)sizeof(float)),
                    .step1   = (uint32_t)((uint64_t)ne1 * src->nb[1]),
                    .step2   = (uint32_t)((uint64_t)ne2 * src->nb[2]),
                    .step3   = (uint32_t)((uint64_t)ne3 * src->nb[3]),
                    .nb01    = (uint32_t)src->nb[1],
                    .nb02    = (uint32_t)src->nb[2],
                    .nbd1    = (uint32_t)dst->nb[1],
                    .nbd2    = (uint32_t)dst->nb[2],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "repeat_back_f32"), gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_silu_back(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * grad = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t nc = src1->ne[0];
    const int64_t nr = ggml_nrows(src1);
    if (nc == 0 || nr == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_g = tensor_va(grad);
    const uint64_t base_x = tensor_va(src1);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t is_f16 = (grad->type == GGML_TYPE_F16) ? 1u : 0u;
    for (int64_t r0 = 0; r0 < nr; r0 += 65535) {
        int64_t chunk = nr - r0;
        if (chunk > 65535) chunk = 65535;
        struct ka_silu_back ka = {
            .ptr_grad = base_g + (uint64_t)r0 * grad->nb[1],
            .ptr_x    = base_x + (uint64_t)r0 * src1->nb[1],
            .ptr_dst  = base_d + (uint64_t)r0 * dst->nb[1],
            .nc       = (uint32_t)nc,
            .is_f16   = is_f16,
            .nb_grad1 = (uint32_t)grad->nb[1],
            .nb_x1    = (uint32_t)src1->nb[1],
            .nb_dst1  = (uint32_t)dst->nb[1],
        };
        enum ggml_status st = dispatch_spcl_tile(bctx, SPASM_K(bctx, "silu_back"), (uint32_t)nc, 64u, (uint32_t)chunk, 1u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_rms_norm_back_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * dz = dst->src[0];
    const struct ggml_tensor * x  = dst->src[1];
    const int64_t ne0 = dz->ne[0], ne1 = dz->ne[1], ne2 = dz->ne[2], ne3 = dz->ne[3];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(eps));
    const uint64_t base_dz = tensor_va(dz);
    const uint64_t base_x  = tensor_va(x);
    const uint64_t base_dx = tensor_va(dst);
    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
            int64_t chunk = ne2 - i20;
            if (chunk > 65535) chunk = 65535;
            struct ka_rms_norm_back ka = {
                .ptr_dz = base_dz + (uint64_t)i3 * dz->nb[3]  + (uint64_t)i20 * dz->nb[2],
                .ptr_x  = base_x  + (uint64_t)i3 * x->nb[3]   + (uint64_t)i20 * x->nb[2],
                .ptr_dx = base_dx + (uint64_t)i3 * dst->nb[3] + (uint64_t)i20 * dst->nb[2],
                .ne0    = (uint32_t)ne0,
                .eps    = eps,
                .nb01   = (uint32_t)dz->nb[1],
                .nb02   = (uint32_t)dz->nb[2],
                .nb11   = (uint32_t)x->nb[1],
                .nb12   = (uint32_t)x->nb[2],
                .nbd1   = (uint32_t)dst->nb[1],
                .nbd2   = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "rms_norm_back_f32"), (uint32_t)ne1 * 256u, (uint32_t)chunk, 1u, 256u, 1u, 1u, 64u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_soft_max_back_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * dy = dst->src[0];
    const struct ggml_tensor * y  = dst->src[1];
    const int64_t nc = dy->ne[0];
    const int64_t nr = ggml_nrows(dy);
    if (nc == 0 || nr == 0) {
        return GGML_STATUS_SUCCESS;
    }
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(scale));
    const size_t nb_row = (size_t)nc * sizeof(float);
    const uint64_t base_dy = tensor_va(dy);
    const uint64_t base_y  = tensor_va(y);
    const uint64_t base_dx = tensor_va(dst);
    const int64_t max_rows = 16777215;
    for (int64_t r0 = 0; r0 < nr; r0 += max_rows) {
        int64_t chunk = nr - r0;
        if (chunk > max_rows) chunk = max_rows;
        struct ka_soft_max_back ka = {
            .ptr_dy = base_dy + (uint64_t)r0 * nb_row,
            .ptr_y  = base_y  + (uint64_t)r0 * nb_row,
            .ptr_dx = base_dx + (uint64_t)r0 * nb_row,
            .nc     = (uint32_t)nc,
            .scale  = scale,
            .nb_row = (uint32_t)nb_row,
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "soft_max_back_f32"), (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_cross_entropy_loss_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * s0 = dst->src[0];
    const struct ggml_tensor * s1 = dst->src[1];
    const int64_t nc = s0->ne[0];
    const int64_t nr = ggml_nrows(s0);
    if (nc == 0 || nr == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const float neg_inv_nr = (float)(-1.0 / (double)nr);
    const uint64_t base_s0 = tensor_va(s0);
    const uint64_t base_s1 = tensor_va(s1);
    const uint64_t base_d  = tensor_va(dst);

    if (nr == 1) {
        struct ka_ce_loss_row ka = {
            .ptr_s0     = base_s0,
            .ptr_s1     = base_s1,
            .ptr_out    = base_d,
            .nc         = (uint32_t)nc,
            .neg_inv_nr = neg_inv_nr,
            .nbs0_1     = (uint32_t)s0->nb[1],
            .nbs1_1     = (uint32_t)s1->nb[1],
        };
        return dispatch_async(bctx, SPASM_K(bctx, "cross_entropy_loss_row_f32"), 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
    }

    if (!claim_q8_1_scratch(bctx, (size_t)nr * sizeof(float))) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    bctx->q8_1_valid = false;
    bctx->q8_1_glu_valid = false;
    bctx->moe_tiles_valid = false;
    const uint64_t tmp_va = bctx->q8_1_scratch_va;

    const int64_t max_rows = 16777215;
    for (int64_t r0 = 0; r0 < nr; r0 += max_rows) {
        int64_t chunk = nr - r0;
        if (chunk > max_rows) chunk = max_rows;
        struct ka_ce_loss_row ka = {
            .ptr_s0     = base_s0 + (uint64_t)r0 * s0->nb[1],
            .ptr_s1     = base_s1 + (uint64_t)r0 * s1->nb[1],
            .ptr_out    = tmp_va  + (uint64_t)r0 * sizeof(float),
            .nc         = (uint32_t)nc,
            .neg_inv_nr = neg_inv_nr,
            .nbs0_1     = (uint32_t)s0->nb[1],
            .nbs1_1     = (uint32_t)s1->nb[1],
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "cross_entropy_loss_row_f32"), (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }

    struct ka_sum_all ka2 = {
        .ptr_src = tmp_va,
        .ptr_dst = base_d,
        .ne0     = (uint32_t)nr,
        .ne1     = 1u,
        .ne2     = 1u,
        .ne3     = 1u,
        .nb0     = (uint32_t)sizeof(float),
        .nb1     = 0u,
        .nb2     = 0u,
        .nb3     = 0u,
        .dtype   = 0u,
        .pad     = {0u, 0u, 0u},
    };
    return dispatch_async(bctx, SPASM_K(bctx, "sum_all"), 256u, 1u, 1u, 256u, 1u, 1u, 0u, &ka2, sizeof(ka2));
}

enum ggml_status op_cross_entropy_loss_back_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * grad = dst->src[0];
    const struct ggml_tensor * s0   = dst->src[1];
    const struct ggml_tensor * s1   = dst->src[2];
    const int64_t nc = s0->ne[0];
    const int64_t nr = ggml_nrows(s0);
    if (nc == 0 || nr == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const float inv_nr = (float)(1.0 / (double)nr);
    const size_t nb_row = (size_t)nc * sizeof(float);
    const uint64_t base_g  = tensor_va(grad);
    const uint64_t base_s0 = tensor_va(s0);
    const uint64_t base_s1 = tensor_va(s1);
    const uint64_t base_d  = tensor_va(dst);
    const int64_t max_rows = 16777215;
    for (int64_t r0 = 0; r0 < nr; r0 += max_rows) {
        int64_t chunk = nr - r0;
        if (chunk > max_rows) chunk = max_rows;
        struct ka_ce_loss_back ka = {
            .ptr_grad = base_g,
            .ptr_s0   = base_s0 + (uint64_t)r0 * nb_row,
            .ptr_s1   = base_s1 + (uint64_t)r0 * nb_row,
            .ptr_ds0  = base_d  + (uint64_t)r0 * nb_row,
            .nc       = (uint32_t)nc,
            .inv_nr   = inv_nr,
            .nb_row   = (uint32_t)nb_row,
        };
        enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "cross_entropy_loss_back_f32"), (uint32_t)chunk * 256u, 1u, 1u, 256u, 1u, 1u, 32u, &ka, sizeof(ka));
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_opt_step_adamw_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * g = dst->src[1];
    const struct ggml_tensor * m = dst->src[2];
    const struct ggml_tensor * v = dst->src[3];
    const struct ggml_tensor * p = dst->src[4];
    const int64_t ne0 = w->ne[0], ne1 = w->ne[1], ne2 = w->ne[2], ne3 = w->ne[3];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_w = tensor_va(w);
    const uint64_t base_g = tensor_va(g);
    const uint64_t base_m = tensor_va(m);
    const uint64_t base_v = tensor_va(v);
    const uint64_t base_p = tensor_va(p);
    const uint32_t gx = (uint32_t)(((ne0 + 63) / 64) * 64);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
            int64_t c2 = ne2 - i20;
            if (c2 > 65535) c2 = 65535;
            for (int64_t i10 = 0; i10 < ne1; i10 += 65535) {
                int64_t c1 = ne1 - i10;
                if (c1 > 65535) c1 = 65535;
                const uint64_t off = (uint64_t)i3 * w->nb[3] + (uint64_t)i20 * w->nb[2] + (uint64_t)i10 * w->nb[1];
                struct ka_opt_adamw ka = {
                    .ptr_w      = base_w + off,
                    .ptr_g      = base_g + off,
                    .ptr_m      = base_m + off,
                    .ptr_v      = base_v + off,
                    .ptr_params = base_p,
                    .ne0        = (uint32_t)ne0,
                    .nb01       = (uint32_t)w->nb[1],
                    .nb02       = (uint32_t)w->nb[2],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "opt_step_adamw_f32"), gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_opt_step_sgd_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * g = dst->src[1];
    const struct ggml_tensor * p = dst->src[2];
    const int64_t ne0 = w->ne[0], ne1 = w->ne[1], ne2 = w->ne[2], ne3 = w->ne[3];
    if (ne0 == 0 || ne1 == 0 || ne2 == 0 || ne3 == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_w = tensor_va(w);
    const uint64_t base_g = tensor_va(g);
    const uint64_t base_p = tensor_va(p);
    const uint32_t gx = (uint32_t)(((ne0 + 63) / 64) * 64);

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
            int64_t c2 = ne2 - i20;
            if (c2 > 65535) c2 = 65535;
            for (int64_t i10 = 0; i10 < ne1; i10 += 65535) {
                int64_t c1 = ne1 - i10;
                if (c1 > 65535) c1 = 65535;
                const uint64_t off = (uint64_t)i3 * w->nb[3] + (uint64_t)i20 * w->nb[2] + (uint64_t)i10 * w->nb[1];
                struct ka_opt_sgd ka = {
                    .ptr_w      = base_w + off,
                    .ptr_g      = base_g + off,
                    .ptr_params = base_p,
                    .ne0        = (uint32_t)ne0,
                    .nb01       = (uint32_t)w->nb[1],
                    .nb02       = (uint32_t)w->nb[2],
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "opt_step_sgd_f32"), gx, (uint32_t)c1, (uint32_t)c2, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_add_id_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint64_t base_s0  = tensor_va(src0);
    const uint64_t base_s1  = tensor_va(src1);
    const uint64_t base_ids = tensor_va(ids);
    const uint64_t base_d   = tensor_va(dst);
    const uint32_t ne0      = (uint32_t)dst->ne[0];
    const uint32_t n_used   = (uint32_t)dst->ne[1];
    const int64_t  n_tok    = dst->ne[2];
    const uint32_t gx       = align_up_u32(ne0, 64u);

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
            const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
            struct ka_add_id ka = {
                .ptr_src0 = base_s0  + (uint64_t)t0 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_src1 = base_s1,
                .ptr_ids  = base_ids + (uint64_t)t0 * ids->nb[1],
                .ptr_dst  = base_d   + (uint64_t)t0 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0      = ne0,
                .s0_nb1   = (uint32_t)src0->nb[1],
                .s0_nb2   = (uint32_t)src0->nb[2],
                .s1_nb1   = (uint32_t)src1->nb[1],
                .ids_nb0  = (uint32_t)ids->nb[0],
                .ids_nb1  = (uint32_t)ids->nb[1],
                .dst_nb1  = (uint32_t)dst->nb[1],
                .dst_nb2  = (uint32_t)dst->nb[2],
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "add_id_f32"),
                gx, n_used, t_chunk,
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_argsort_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t ne0 = (uint32_t)src0->ne[0];
    uint32_t n_pad = 2u;
    while (n_pad < ne0) {
        n_pad <<= 1;
    }
    const enum ggml_sort_order order = (enum ggml_sort_order)((const int32_t *)dst->op_params)[0];
    const uint32_t order_xor = (order == GGML_SORT_ORDER_DESC) ? 0xffffffffu : 0u;
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);

    if (ne0 > 4096u) {
        const size_t scratch_bytes = (size_t)n_pad * 8u;
        if (!claim_q8_1_scratch(bctx, scratch_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        bctx->q8_1_valid = false;
        bctx->moe_tiles_valid = false;
        const uint64_t ptr_keys = bctx->q8_1_scratch_va;
        const uint64_t ptr_idxs = bctx->q8_1_scratch_va + (uint64_t)n_pad * 4u;
        const uint32_t n_blks   = n_pad / 4096u;
        const uint32_t half_n   = n_pad / 2u;

        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                    const uint64_t row_s = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3];
                    const uint64_t row_d = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3];

                    /* Stage 0: local 4096-element bitonic sort (k = 2..4096) */
                    struct ka_argsort_local4096 ka_init = {
                        .ptr_src   = row_s,
                        .ptr_keys  = ptr_keys,
                        .ptr_idxs  = ptr_idxs,
                        .ptr_dst   = row_d,
                        .ne0       = ne0,
                        .order_xor = order_xor,
                        .k_global  = 4096u,
                        .flags     = 0u,
                        .pad       = {0, 0, 0, 0},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "argsort_bitonic_local4096"),
                        n_blks * 256u, 1u, 1u,
                        256u, 1u, 1u,
                        0u, &ka_init, sizeof(ka_init)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }

                    /* Global stages k = 8192, 16384, ..., n_pad */
                    for (uint32_t k = 8192u; k <= n_pad; k <<= 1) {
                        for (uint32_t j = k >> 1; j >= 4096u; j >>= 1) {
                            struct ka_argsort_step ka_st = {
                                .ptr_keys = ptr_keys,
                                .ptr_idxs = ptr_idxs,
                                .half_n   = half_n,
                                .k_global = k,
                                .j_step   = j,
                                .pad      = 0u,
                            };
                            st = dispatch_async(
                                bctx, SPASM_K(bctx, "argsort_bitonic_step"),
                                align_up_u32(half_n, 256u), 1u, 1u,
                                256u, 1u, 1u,
                                0u, &ka_st, sizeof(ka_st)
                            );
                            if (st != GGML_STATUS_SUCCESS) {
                                return st;
                            }
                        }
                        struct ka_argsort_local4096 ka_m = {
                            .ptr_src   = row_s,
                            .ptr_keys  = ptr_keys,
                            .ptr_idxs  = ptr_idxs,
                            .ptr_dst   = row_d,
                            .ne0       = ne0,
                            .order_xor = order_xor,
                            .k_global  = k,
                            .flags     = 1u | ((k == n_pad) ? 2u : 0u),
                            .pad       = {0, 0, 0, 0},
                        };
                        st = dispatch_async(
                            bctx, SPASM_K(bctx, "argsort_bitonic_local4096"),
                            n_blks * 256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &ka_m, sizeof(ka_m)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t lds_bytes = 0u; /* static shared memory declared in argsort_f32.spcl */
    const uint32_t gx     = (uint32_t)dst->ne[1] * 256u;
    const bool can_2d =
        dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        src0->nb[2] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        if (can_2d) {
            struct ka_argsort ka = {
                .ptr_src   = base_s + (uint64_t)i3 * src0->nb[3],
                .ptr_dst   = base_d + (uint64_t)i3 * dst->nb[3],
                .ne0       = ne0,
                .n_pad     = n_pad,
                .order_xor = order_xor,
                .src_nb1   = (uint32_t)src0->nb[1],
                .dst_nb1   = (uint32_t)dst->nb[1],
                .src_nb2   = (uint32_t)src0->nb[2],
                .dst_nb2   = (uint32_t)dst->nb[2],
                .pad       = {0, 0, 0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "argsort_f32"),
                gx, (uint32_t)dst->ne[2], 1u,
                256u, 1u, 1u,
                lds_bytes, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            struct ka_argsort ka = {
                .ptr_src   = base_s + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                .ptr_dst   = base_d + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                .ne0       = ne0,
                .n_pad     = n_pad,
                .order_xor = order_xor,
                .src_nb1   = (uint32_t)src0->nb[1],
                .dst_nb1   = (uint32_t)dst->nb[1],
                .src_nb2   = 0u,
                .dst_nb2   = 0u,
                .pad       = {0, 0, 0, 0, 0},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "argsort_f32"),
                gx, 1u, 1u,
                256u, 1u, 1u,
                lds_bytes, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_arange_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    const float * fp = (const float *)dst->op_params;
    const float start = fp[0];
    const float step  = fp[2];
    struct ka_arange ka = {
        .ptr_dst = tensor_va(dst),
        .n       = (uint32_t)n,
        .start   = start,
        .step    = step,
        .pad     = {0u, 0u, 0u},
    };
    return dispatch_spcl_tile_w(
        bctx, SPASM_K(bctx, "arange_f32"),
        (uint32_t)n, 64u, 2u, 1u, 1u,
        &ka, sizeof(ka)
    );
}

enum ggml_status op_top_k_f32(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    const struct ggml_tensor * src0 = dst->src[0];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t ne0 = (uint32_t)src0->ne[0];
    const uint32_t k   = (uint32_t)dst->ne[0];
    const uint32_t n_chunks = (ne0 + 2047u) / 2048u;
    const uint64_t base_s = tensor_va(src0);
    const uint64_t base_d = tensor_va(dst);

    /* Fast streaming b128 register-resident Wave32 TOP_K for k <= 32 and large rows (ne0 >= 2048) */
    const bool smallk_aligned = arch_has_unaligned_vec4(bctx->dev_ctx->arch) || (
        (base_s & 15u) == 0u &&
        (dst->ne[1] <= 1 || (src0->nb[1] & 15u) == 0u) &&
        (dst->ne[2] <= 1 || (src0->nb[2] & 15u) == 0u) &&
        (dst->ne[3] <= 1 || (src0->nb[3] & 15u) == 0u)
    );
    if (SPASM_K(bctx, "top_k_smallk_f32") != NULL &&
        smallk_aligned &&
        k >= 1u && k <= 32u && ne0 >= 2048u && k <= ne0 &&
        (uint64_t)ne0 * sizeof(float) <= (uint64_t)UINT32_MAX &&
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX) {
        const uint64_t total_rows = (uint64_t)dst->ne[1] * (uint64_t)dst->ne[2];
        const uint32_t target_wgs = (bctx->dev_ctx->cu_count >= 32u) ? 64u : 16u;
        uint32_t sk_chunks = 1u;
        if (total_rows < (uint64_t)target_wgs && ne0 >= 8192u) {
            sk_chunks = (uint32_t)(((uint64_t)target_wgs + total_rows - 1u) / total_rows);
            uint32_t max_by_ne0 = ne0 / 4096u;
            uint32_t max_by_s2  = 2048u / k;
            if (max_by_ne0 < 1u) max_by_ne0 = 1u;
            if (sk_chunks > max_by_ne0) sk_chunks = max_by_ne0;
            if (sk_chunks > max_by_s2)  sk_chunks = max_by_s2;
            if (sk_chunks > 32u)        sk_chunks = 32u;
        }
        if (sk_chunks == 1u) {
            for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
                struct ka_top_k ka = {
                    .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                    .ne0      = ne0,
                    .k        = k,
                    .n_chunks = 1u,
                    .src_nb1  = (uint32_t)src0->nb[1],
                    .src_nb2  = (uint32_t)src0->nb[2],
                    .dst_nb1  = (uint32_t)dst->nb[1],
                    .dst_nb2  = (uint32_t)dst->nb[2],
                    .pad      = {ne0, 0u, 0u, 0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "top_k_smallk_f32"),
                    256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                    256u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        } else {
            const uint32_t chunk_size = (((ne0 + sk_chunks - 1u) / sk_chunks) + 3u) & ~3u;
            sk_chunks = (ne0 + chunk_size - 1u) / chunk_size;
            const uint32_t n_cand = sk_chunks * k;
            const uint32_t part_row_bytes = n_cand * 8u;
            const size_t full_slice_bytes = (size_t)dst->ne[1] * (size_t)dst->ne[2] * (size_t)part_row_bytes;
            if ((uint64_t)dst->ne[1] * (uint64_t)part_row_bytes <= (uint64_t)UINT32_MAX &&
                full_slice_bytes <= (64u << 20) &&
                claim_q8_1_scratch(bctx, full_slice_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                const uint64_t ptr_part = bctx->q8_1_scratch_va;
                const uint32_t part_nb2 = (uint32_t)dst->ne[1] * part_row_bytes;
                for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
                    struct ka_top_k ka1 = {
                        .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst  = ptr_part,
                        .ne0      = ne0,
                        .k        = k,
                        .n_chunks = sk_chunks,
                        .src_nb1  = (uint32_t)src0->nb[1],
                        .src_nb2  = (uint32_t)src0->nb[2],
                        .dst_nb1  = part_row_bytes,
                        .dst_nb2  = part_nb2,
                        .pad      = {chunk_size, 0u, 0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "top_k_smallk_f32"),
                        sk_chunks * 256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                        256u, 1u, 1u,
                        0u, &ka1, sizeof(ka1)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    bctx->next_no_barrier = false;
                    struct ka_top_k ka2 = {
                        .ptr_src  = ptr_part,
                        .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                        .ne0      = n_cand,
                        .k        = k,
                        .n_chunks = 1u,
                        .src_nb1  = part_row_bytes,
                        .src_nb2  = part_nb2,
                        .dst_nb1  = (uint32_t)dst->nb[1],
                        .dst_nb2  = (uint32_t)dst->nb[2],
                        .pad      = {0u, 0u, 0u, 0u, 0u},
                    };
                    st = dispatch_async(
                        bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=1"),
                        256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                        256u, 1u, 1u,
                        0u, &ka2, sizeof(ka2)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    bctx->next_no_barrier = false;
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

    /* Fast 1- or 2-stage register/LDS GPU top-k for k <= 32 and <= 2048 stage-2 candidates */
    if (k <= 32u && (uint64_t)n_chunks * (uint64_t)k <= 2048u &&
        (uint64_t)n_chunks * 256u <= (uint64_t)UINT32_MAX) {
        if (n_chunks == 1u) {
            const bool can_3d =
                dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
                src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
                dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX;
            for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
                if (can_3d) {
                    struct ka_top_k ka = {
                        .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                        .ne0      = ne0,
                        .k        = k,
                        .n_chunks = 1u,
                        .src_nb1  = (uint32_t)src0->nb[1],
                        .src_nb2  = (uint32_t)src0->nb[2],
                        .dst_nb1  = (uint32_t)dst->nb[1],
                        .dst_nb2  = (uint32_t)dst->nb[2],
                        .pad      = {0u, 0u, 0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=0"),
                        256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                        256u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    continue;
                }
                for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
                    for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                        struct ka_top_k ka = {
                            .ptr_src  = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                            .ptr_dst  = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                            .ne0      = ne0,
                            .k        = k,
                            .n_chunks = 1u,
                            .src_nb1  = 0u, .src_nb2 = 0u,
                            .dst_nb1  = 0u, .dst_nb2 = 0u,
                            .pad      = {0u, 0u, 0u, 0u, 0u},
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=0"),
                            256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &ka, sizeof(ka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        const uint32_t n_cand = n_chunks * k;
        const uint32_t part_row_bytes = n_cand * 8u;
        const size_t full_slice_bytes = (size_t)dst->ne[1] * (size_t)dst->ne[2] * (size_t)part_row_bytes;
        const bool can_3d_part =
            dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
            src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
            dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX &&
            (uint64_t)dst->ne[1] * (uint64_t)part_row_bytes <= (uint64_t)UINT32_MAX &&
            full_slice_bytes <= (64u << 20);
        const size_t need_bytes = can_3d_part ? full_slice_bytes : (size_t)part_row_bytes;
        if (claim_q8_1_scratch(bctx, need_bytes)) {
            bctx->q8_1_valid = false;
            bctx->moe_tiles_valid = false;
            const uint64_t ptr_part = bctx->q8_1_scratch_va;
            for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
                if (can_3d_part) {
                    const uint32_t part_nb2 = (uint32_t)dst->ne[1] * part_row_bytes;
                    struct ka_top_k ka1 = {
                        .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst  = ptr_part,
                        .ne0      = ne0,
                        .k        = k,
                        .n_chunks = n_chunks,
                        .src_nb1  = (uint32_t)src0->nb[1],
                        .src_nb2  = (uint32_t)src0->nb[2],
                        .dst_nb1  = part_row_bytes,
                        .dst_nb2  = part_nb2,
                        .pad      = {0u, 0u, 0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=0"),
                        n_chunks * 256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                        256u, 1u, 1u,
                        0u, &ka1, sizeof(ka1)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    bctx->next_no_barrier = false;
                    struct ka_top_k ka2 = {
                        .ptr_src  = ptr_part,
                        .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                        .ne0      = n_cand,
                        .k        = k,
                        .n_chunks = 1u,
                        .src_nb1  = part_row_bytes,
                        .src_nb2  = part_nb2,
                        .dst_nb1  = (uint32_t)dst->nb[1],
                        .dst_nb2  = (uint32_t)dst->nb[2],
                        .pad      = {0u, 0u, 0u, 0u, 0u},
                    };
                    st = dispatch_async(
                        bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=1"),
                        256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                        256u, 1u, 1u,
                        0u, &ka2, sizeof(ka2)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    bctx->next_no_barrier = false;
                    continue;
                }
                for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
                    for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                        struct ka_top_k ka1 = {
                            .ptr_src  = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                            .ptr_dst  = ptr_part,
                            .ne0      = ne0,
                            .k        = k,
                            .n_chunks = n_chunks,
                            .src_nb1  = 0u, .src_nb2 = 0u,
                            .dst_nb1  = 0u, .dst_nb2 = 0u,
                            .pad      = {0u, 0u, 0u, 0u, 0u},
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=0"),
                            n_chunks * 256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &ka1, sizeof(ka1)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        bctx->next_no_barrier = false;
                        struct ka_top_k ka2 = {
                            .ptr_src  = ptr_part,
                            .ptr_dst  = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                            .ne0      = n_cand,
                            .k        = k,
                            .n_chunks = 1u,
                            .src_nb1  = 0u, .src_nb2 = 0u,
                            .dst_nb1  = 0u, .dst_nb2 = 0u,
                            .pad      = {0u, 0u, 0u, 0u, 0u},
                        };
                        st = dispatch_async(
                            bctx, SPASM_KD(bctx, "top_k_stage", "IS_STAGE2=1"),
                            256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &ka2, sizeof(ka2)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        bctx->next_no_barrier = false;
                    }
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    /* Multi-WG parallel radix-select TOP_K for single-row large ne0 & k > 32 (e.g. QSA decode) */
    if (SPASM_K(bctx, "top_k_mwg_hist") && SPASM_K(bctx, "top_k_mwg_scan") &&
        SPASM_K(bctx, "top_k_mwg_filter") && SPASM_K(bctx, "top_k_mwg_finish") &&
        dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ne0 >= 4096u && k > 32u && k <= ne0 &&
        (base_s & 15u) == 0u &&
        (uint64_t)ne0 * 8u <= (uint64_t)UINT32_MAX) {
        const uint32_t n_wg = (bctx->dev_ctx->cu_count >= 32u) ? 32u : 16u;
        const uint32_t chunk = (((ne0 + n_wg - 1u) / n_wg) + 3u) & ~3u;
        const size_t hist_bytes = (size_t)n_wg * 8192u;
        const size_t meta_bytes = 512u;
        const size_t cand_bytes = (size_t)ne0 * 8u;
        if (ensure_src1_f32_scratch(bctx, hist_bytes + meta_bytes + cand_bytes)) {
            const uint64_t ptr_hist = bctx->src1_f32_scratch_va;
            const uint64_t ptr_meta = ptr_hist + hist_bytes;
            const uint64_t ptr_cand = ptr_meta + meta_bytes;
            struct ka_top_k_mwg ka = {
                .ptr_src  = base_s,
                .ptr_dst  = base_d,
                .ptr_hist = ptr_hist,
                .ptr_meta = ptr_meta,
                .ptr_cand = ptr_cand,
                .ne0      = ne0,
                .k        = k,
                .n_wg     = n_wg,
                .chunk    = chunk,
                .pad      = {0u, 0u},
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "top_k_mwg_hist"),
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                8192u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            st = dispatch_async(
                bctx, SPASM_K(bctx, "top_k_mwg_scan"),
                256u, 1u, 1u,
                256u, 1u, 1u,
                320u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            st = dispatch_async(
                bctx, SPASM_K(bctx, "top_k_mwg_filter"),
                n_wg * 256u, 1u, 1u,
                256u, 1u, 1u,
                32u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            return dispatch_async(
                bctx, SPASM_K(bctx, "top_k_mwg_finish"),
                256u, 1u, 1u,
                256u, 1u, 1u,
                1088u, &ka, sizeof(ka)
            );
        }
    }

    /* Single-dispatch per-row radix-select TOP_K for arbitrary ne0 and k (O(ne0), deterministic ties) */
    if (ne0 > 0u && k > 0u && k <= ne0 && (uint64_t)ne0 * sizeof(float) <= (uint64_t)UINT32_MAX) {
        const bool can_3d =
            dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
            src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
            dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX;
        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            if (can_3d) {
                struct ka_top_k ka = {
                    .ptr_src  = base_s + (uint64_t)i3 * src0->nb[3],
                    .ptr_dst  = base_d + (uint64_t)i3 * dst->nb[3],
                    .ne0      = ne0,
                    .k        = k,
                    .n_chunks = 1u,
                    .src_nb1  = (uint32_t)src0->nb[1],
                    .src_nb2  = (uint32_t)src0->nb[2],
                    .dst_nb1  = (uint32_t)dst->nb[1],
                    .dst_nb2  = (uint32_t)dst->nb[2],
                    .pad      = {0u, 0u, 0u, 0u, 0u},
                };
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "top_k_radix_f32"),
                    256u, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                    256u, 1u, 1u,
                    2112u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                continue;
            }
            for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
                for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                    struct ka_top_k ka = {
                        .ptr_src  = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3],
                        .ptr_dst  = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .ne0      = ne0,
                        .k        = k,
                        .n_chunks = 1u,
                        .src_nb1  = 0u, .src_nb2 = 0u,
                        .dst_nb1  = 0u, .dst_nb2 = 0u,
                        .pad      = {0u, 0u, 0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "top_k_radix_f32"),
                        256u, 1u, 1u,
                        256u, 1u, 1u,
                        2112u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* General fallback for k > 32 or huge ne0: descending argsort into src1_f32_scratch + slice k */
    const size_t full_sort_bytes = (size_t)ne0 * (size_t)dst->ne[1] * (size_t)dst->ne[2] * sizeof(int32_t);
    const bool batch_rows = (ne0 <= 4096u) && (full_sort_bytes <= (64u << 20));
    const size_t need_sort_bytes = batch_rows ? full_sort_bytes : ((size_t)ne0 * sizeof(int32_t));
    if (!ensure_src1_f32_scratch(bctx, need_sort_bytes)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    const uint64_t tmp_va = bctx->src1_f32_scratch_va;

    if (batch_rows) {
        const size_t t_nb1 = (size_t)ne0 * sizeof(int32_t);
        const size_t t_nb2 = t_nb1 * (size_t)dst->ne[1];
        for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
            struct ggml_tensor tmp_s = *src0;
            tmp_s.data  = (void *)(uintptr_t)(base_s + (uint64_t)i3 * src0->nb[3]);
            tmp_s.ne[3] = 1;
            struct ggml_tensor tmp_d = *dst;
            tmp_d.type  = GGML_TYPE_I32;
            tmp_d.data  = (void *)(uintptr_t)tmp_va;
            tmp_d.ne[0] = ne0;
            tmp_d.ne[3] = 1;
            tmp_d.nb[0] = sizeof(int32_t);
            tmp_d.nb[1] = t_nb1;
            tmp_d.nb[2] = t_nb2;
            tmp_d.nb[3] = t_nb2 * (size_t)dst->ne[2];
            tmp_d.src[0] = &tmp_s;
            ((int32_t *)tmp_d.op_params)[0] = (int32_t)GGML_SORT_ORDER_DESC;
            enum ggml_status st = op_argsort_f32(bctx, &tmp_d);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            bctx->next_no_barrier = false;
            st = dispatch_cpy_like_3d(
                bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
                tmp_va, base_d + (uint64_t)i3 * dst->nb[3],
                k, dst->ne[1], dst->ne[2], 1,
                sizeof(int32_t), t_nb1, t_nb2, tmp_d.nb[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            bctx->next_no_barrier = false;
        }
        return GGML_STATUS_SUCCESS;
    }

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const uint64_t row_s = base_s + (uint64_t)i1 * src0->nb[1] + (uint64_t)i2 * src0->nb[2] + (uint64_t)i3 * src0->nb[3];
                const uint64_t row_d = base_d + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3];
                struct ggml_tensor tmp_s = *src0;
                tmp_s.data  = (void *)(uintptr_t)row_s;
                tmp_s.ne[1] = 1; tmp_s.ne[2] = 1; tmp_s.ne[3] = 1;
                tmp_s.nb[1] = (size_t)ne0 * sizeof(float);
                tmp_s.nb[2] = tmp_s.nb[1]; tmp_s.nb[3] = tmp_s.nb[1];
                struct ggml_tensor tmp_d = *dst;
                tmp_d.type  = GGML_TYPE_I32;
                tmp_d.data  = (void *)(uintptr_t)tmp_va;
                tmp_d.ne[0] = ne0; tmp_d.ne[1] = 1; tmp_d.ne[2] = 1; tmp_d.ne[3] = 1;
                tmp_d.nb[0] = sizeof(int32_t);
                tmp_d.nb[1] = (size_t)ne0 * sizeof(int32_t);
                tmp_d.nb[2] = tmp_d.nb[1]; tmp_d.nb[3] = tmp_d.nb[1];
                tmp_d.src[0] = &tmp_s;
                ((int32_t *)tmp_d.op_params)[0] = (int32_t)GGML_SORT_ORDER_DESC;
                enum ggml_status st = op_argsort_f32(bctx, &tmp_d);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                bctx->next_no_barrier = false;
                st = dispatch_cpy_like_3d(
                    bctx, SPASM_KD(bctx, "cpy_scalar", "OP=f32_f32"),
                    tmp_va, row_d,
                    k, 1, 1, 1,
                    sizeof(int32_t), (size_t)k * sizeof(int32_t), (size_t)k * sizeof(int32_t), (size_t)k * sizeof(int32_t),
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                bctx->next_no_barrier = false;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_logit_softcap_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst,
    float in_scale,
    float out_scale,
    uint32_t flags
) {
    const int64_t n_elem = ggml_nelements(dst);
    if (n_elem <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_logit_softcap ka = {
        .ptr_src   = tensor_va(src),
        .ptr_dst   = tensor_va(dst),
        .n         = (uint32_t)n_elem,
        .in_scale  = in_scale,
        .out_scale = out_scale,
        .flags     = flags,
    };
    const uint32_t n_vec4 = (uint32_t)(((uint64_t)n_elem + 3u) >> 2);
    const uint32_t grid_x = align_up_u32(n_vec4, 64u);
    return dispatch_async(
        bctx, SPASM_K(bctx, "logit_softcap_f32"),
        grid_x, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_hc_write_mix_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * streams,
    const struct ggml_tensor * update,
    const struct ggml_tensor * mix,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst,
    bool use_tmp_dst,
    uint32_t mode
) {
    const int64_t L = dst->ne[1];
    if (L <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t dst_va = tensor_va(dst);
    const size_t dst_bytes = (size_t)L * 3u * sizeof(float);
    if (use_tmp_dst) {
        if (!ensure_src1_f32_scratch(bctx, dst_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    struct ka_hc_write_mix ka = {
        .ptr_streams = tensor_va(streams),
        .ptr_update  = update ? tensor_va(update) : 0u,
        .ptr_mix     = mix    ? tensor_va(mix)    : 0u,
        .ptr_w       = w      ? tensor_va(w)      : 0u,
        .ptr_dst     = dst_va,
        .L           = (uint32_t)L,
        .mode        = mode,
    };
    const uint32_t n_vec4 = (uint32_t)(((uint64_t)L + 3u) >> 2);
    const uint32_t grid_x = align_up_u32(n_vec4, 64u);
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "hc_write_mix_f32"),
        grid_x, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp_dst) {
        return st;
    }
    bctx->next_no_barrier = false;
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), (uint64_t)L * 3u);
}

enum ggml_status op_hc_read_rms_norm_mul_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * streams,
    const struct ggml_tensor * hc_w,
    const struct ggml_tensor * norm_w,
    struct ggml_tensor * dst,
    float eps,
    bool use_tmp_dst
) {
    const int64_t D = dst->ne[0];
    const int64_t N = dst->ne[1];
    if (D <= 0 || N <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    uint64_t dst_va = tensor_va(dst);
    const size_t dst_bytes = (size_t)D * (size_t)N * sizeof(float);
    if (use_tmp_dst) {
        if (!ensure_src1_f32_scratch(bctx, dst_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        dst_va = bctx->src1_f32_scratch_va;
    }
    struct ka_hc_read_rms_mul ka = {
        .ptr_streams = tensor_va(streams),
        .ptr_hc_w    = tensor_va(hc_w),
        .ptr_norm_w  = tensor_va(norm_w),
        .ptr_dst     = dst_va,
        .D           = (uint32_t)D,
        .eps         = eps,
        .N           = (uint32_t)N,
        .inv_D       = 1.0f / (float)D,
    };
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "hc_read_rms_norm_mul_f32"),
        (uint32_t)N * 256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS || !use_tmp_dst) {
        return st;
    }
    bctx->next_no_barrier = false;
    return spasm_copy_f32_va(bctx, dst_va, tensor_va(dst), (uint64_t)D * (uint64_t)N);
}


bool spasm_cpy_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const enum ggml_type st = src0->type;
    const enum ggml_type dt = op->type;
    if (st == dt && ggml_is_quantized(st)) {
        const int64_t blck = ggml_blck_size(st);
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
            const int64_t ne = ggml_nelements(op);
            return (ne % blck) == 0 && ggml_nbytes(op) <= (size_t)UINT32_MAX;
        }
        if (src0->nb[0] != ggml_type_size(st) ||
            op->nb[0]   != ggml_type_size(dt) ||
            src0->ne[0] <= 0 || (src0->ne[0] % blck) != 0 ||
            op->ne[0]   <= 0 || (op->ne[0]   % blck) != 0) {
            return false;
        }
        return ggml_row_size(st, src0->ne[0]) <= (size_t)UINT32_MAX &&
               ggml_row_size(dt, op->ne[0])   <= (size_t)UINT32_MAX;
    }
    const bool is_kv_q_conv =
        (cpy_is_scalar_float(st) && cpy_is_kv_quant(dt)) ||
        (cpy_is_kv_quant(st) && cpy_is_scalar_float(dt));
    const bool is_scalar_ok =
        (cpy_is_scalar_float(st) && cpy_is_scalar_float(dt)) ||
        (st == GGML_TYPE_I32 && (dt == GGML_TYPE_I32 || dt == GGML_TYPE_F32)) ||
        (st == GGML_TYPE_F32 && dt == GGML_TYPE_I32) ||
        (st == GGML_TYPE_I16 && dt == GGML_TYPE_I16) ||
        (st == GGML_TYPE_I8  && dt == GGML_TYPE_I8);
    if (!is_kv_q_conv && !is_scalar_ok) {
        return false;
    }
    if (is_kv_q_conv) {
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
            const int64_t ne = ggml_nelements(op);
            return (ne % 32) == 0 && (ne / 32) <= (int64_t)UINT32_MAX;
        }
        if (cpy_is_kv_quant(st) &&
            (src0->nb[0] != ggml_type_size(st) || src0->ne[0] <= 0 || (src0->ne[0] % 32) != 0)) {
            return false;
        }
        if (cpy_is_kv_quant(dt) &&
            (op->nb[0] != ggml_type_size(dt) || op->ne[0] <= 0 || (op->ne[0] % 32) != 0)) {
            return false;
        }
        return src0->ne[0] <= (int64_t)UINT32_MAX && op->ne[0] <= (int64_t)UINT32_MAX &&
               src0->nb[0] <= (size_t)UINT32_MAX  && op->nb[0] <= (size_t)UINT32_MAX;
    }
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
        return ggml_nelements(op) <= (int64_t)UINT32_MAX;
    }
    return src0->ne[0] <= (int64_t)UINT32_MAX && op->ne[0] <= (int64_t)UINT32_MAX &&
           src0->nb[0] <= (size_t)UINT32_MAX  && op->nb[0] <= (size_t)UINT32_MAX;
}

bool spasm_soft_max_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(src0, op) ||
        src0->nb[0] != sizeof(float) ||
        op->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[0] > (int64_t)UINT32_MAX ||
        src0->nb[1] > (size_t)UINT32_MAX || op->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    if (src1 != NULL) {
        if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
            return false;
        }
        if (src1->nb[0] != ggml_type_size(src1->type) ||
            src1->ne[0] != src0->ne[0] ||
            src1->ne[1] < src0->ne[1] ||
            src1->ne[2] <= 0 || src1->ne[3] <= 0 ||
            (src0->ne[2] % src1->ne[2]) != 0 ||
            (src0->ne[3] % src1->ne[3]) != 0 ||
            src1->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
    }
    if (src2 != NULL) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
            return false;
        }
    }
    return true;
}

bool spasm_get_rows_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const bool is_i32_rows = (src0->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32);
    const bool is_f32_rows = spasm_is_supported_weight_type(src0->type) && op->type == GGML_TYPE_F32;
    if ((!is_i32_rows && !is_f32_rows) || src1->type != GGML_TYPE_I32) {
        return false;
    }
    if (!spasm_weight_k_align_ok(src0->type, src0->ne[0])) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        op->nb[0] != ggml_type_size(op->type) ||
        src0->ne[0] != op->ne[0] ||
        src0->ne[2] != src1->ne[1] ||
        src0->ne[3] != src1->ne[2]) {
        return false;
    }
    return src0->ne[0] <= (int64_t)UINT32_MAX &&
           src0->nb[1] <= (size_t)UINT32_MAX &&
           op->nb[1] <= (size_t)UINT32_MAX &&
           src1->nb[0] <= (size_t)UINT32_MAX;
}

bool spasm_set_rows_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) ||
        (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) ||
        (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16 && op->type != GGML_TYPE_F32 &&
         op->type != GGML_TYPE_Q8_0 && op->type != GGML_TYPE_Q4_0 &&
         op->type != GGML_TYPE_Q4_1 && op->type != GGML_TYPE_Q5_0 && op->type != GGML_TYPE_Q5_1)) {
        return false;
    }
    if ((op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_Q4_0 ||
         op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 || op->type == GGML_TYPE_Q5_1) &&
        (src0->ne[0] <= 0 || (src0->ne[0] % 32) != 0)) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        op->nb[0] != ggml_type_size(op->type) ||
        src0->ne[0] != op->ne[0] ||
        src0->ne[2] != op->ne[2] ||
        src0->ne[3] != op->ne[3] ||
        src1->ne[1] <= 0 || src1->ne[2] <= 0 ||
        (src0->ne[2] % src1->ne[1]) != 0 ||
        (src0->ne[3] % src1->ne[2]) != 0) {
        return false;
    }
    return src0->ne[0] <= (int64_t)UINT32_MAX &&
           src0->nb[1] <= (size_t)UINT32_MAX &&
           op->nb[1] <= (size_t)UINT32_MAX &&
           src1->nb[0] <= (size_t)UINT32_MAX;
}

bool spasm_rope_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) ||
        op->type != src0->type ||
        src1->type != GGML_TYPE_I32) {
        return false;
    }
    const size_t elem_sz = ggml_type_size(src0->type);
    if (!ggml_are_same_shape(src0, op) ||
        src0->nb[0] != elem_sz ||
        op->nb[0] != elem_sz) {
        return false;
    }
    const int32_t * ip = (const int32_t *)op->op_params;
    const int32_t n_dims = ip[1];
    const int32_t mode   = ip[2];
    const int32_t n_offs = ip[15];
    float ext_factor = 0.0f;
    memcpy(&ext_factor,  ip + 7, sizeof(float));
    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_IMROPE &&
        mode != GGML_ROPE_TYPE_VISION) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE || mode == GGML_ROPE_TYPE_VISION) {
        const int64_t sect_dims = (int64_t)ip[11] + ip[12] + ip[13] + ip[14];
        if (ip[11] < 0 || ip[12] < 0 || ip[13] < 0 || ip[14] < 0 ||
            sect_dims <= 0 || sect_dims > src0->ne[0] ||
            (uint64_t)src0->ne[2] * src1->nb[0] > (uint64_t)UINT32_MAX) {
            return false;
        }
    }
    if (ext_factor != 0.0f) {
        float freq_scale = 1.0f;
        memcpy(&freq_scale, ip + 6, sizeof(float));
        if (ip[4] < 0 || freq_scale <= 0.0f) {
            return false;
        }
    }
    if (mode == GGML_ROPE_TYPE_VISION) {
        if (n_dims != src0->ne[0] / 2 || n_offs != 0 || (src0->ne[0] % 2) != 0) {
            return false;
        }
    } else {
        if (n_dims < 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 ||
            n_offs + n_dims > src0->ne[0]) {
            return false;
        }
        if (n_dims == 0 && (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE)) {
            return false;
        }
    }
    if (src2 != NULL) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
            return false;
        }
    }
    return src0->ne[0] <= (int64_t)UINT32_MAX &&
           src0->nb[1] <= (size_t)UINT32_MAX &&
           op->nb[1] <= (size_t)UINT32_MAX;
}

bool spasm_gdn_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src_q     = op->src[0];
    const struct ggml_tensor * src_k     = op->src[1];
    const struct ggml_tensor * src_v     = op->src[2];
    const struct ggml_tensor * src_g     = op->src[3];
    const struct ggml_tensor * src_beta  = op->src[4];
    const struct ggml_tensor * src_state = op->src[5];
    const struct ggml_tensor * src_pk    = op->src[6];
    const struct ggml_tensor * src_pv    = op->src[7];
    const struct ggml_tensor * src_pgb   = op->src[8];
    const struct ggml_tensor * src_n_rep = op->src[9];
    const int32_t K = ((const int32_t *)op->op_params)[0];
    if (K < 1) {
        return false;
    }
    if (!src_q || !src_k || !src_v || !src_g || !src_beta || !src_state) {
        return false;
    }
    if (src_pk != NULL) {
        if (!src_pv || !src_pgb || !src_n_rep ||
            src_pk->type != GGML_TYPE_F32 || src_pv->type != GGML_TYPE_F32 ||
            src_pgb->type != GGML_TYPE_F32 || src_n_rep->type != GGML_TYPE_I32) {
            return false;
        }
    }
    if (src_q->type != GGML_TYPE_F32 || src_k->type != GGML_TYPE_F32 ||
        src_v->type != GGML_TYPE_F32 || src_g->type != GGML_TYPE_F32 ||
        src_beta->type != GGML_TYPE_F32 || src_state->type != GGML_TYPE_F32 ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t S_v = src_v->ne[0];
    if (S_v <= 0 || S_v > 256 || src_q->ne[0] != S_v || src_k->ne[0] != S_v) {
        return false;
    }
    if ((src_g->ne[0] != 1 && src_g->ne[0] != S_v) || src_beta->ne[0] != 1) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src_q) || !ggml_is_contiguous_rows(src_k) ||
        !ggml_is_contiguous_rows(src_v) || !ggml_is_contiguous(src_g) ||
        !ggml_is_contiguous(src_beta) || !ggml_is_contiguous(src_state)) {
        return false;
    }
    if (src_v->ne[1] <= 0 || src_v->ne[1] > 65535 ||
        src_q->ne[1] <= 0 || src_k->ne[1] <= 0 ||
        src_v->ne[2] > (int64_t)UINT32_MAX) {
        return false;
    }
    return src_q->nb[1] <= (size_t)UINT32_MAX && src_q->nb[2] <= (size_t)UINT32_MAX &&
           src_k->nb[1] <= (size_t)UINT32_MAX && src_k->nb[2] <= (size_t)UINT32_MAX &&
           src_v->nb[1] <= (size_t)UINT32_MAX && src_v->nb[2] <= (size_t)UINT32_MAX &&
           src_g->nb[1] <= (size_t)UINT32_MAX && src_g->nb[2] <= (size_t)UINT32_MAX &&
           src_beta->nb[1] <= (size_t)UINT32_MAX && src_beta->nb[2] <= (size_t)UINT32_MAX;
}
