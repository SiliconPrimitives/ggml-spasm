#include "spasm_internal.h"

bool can_use_fwht(
    const struct ggml_tensor * mm_node,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst
) {
    if (mm_node->op_params[1] != GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    const struct ggml_tensor * src0 = mm_node->src[0];
    const int64_t K = src0->ne[0];
    if (K != src0->ne[1] ||
        (K != 32 && K != 64 && K != 128 && K != 256 && K != 512)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_rows = ggml_nrows(src1);
    if (n_rows <= 0 || (uint64_t)n_rows * 32u > (uint64_t)UINT32_MAX) {
        return false;
    }
    return true;
}

static enum ggml_status op_fwht_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src1,
    struct ggml_tensor * dst
) {
    const uint32_t n_el   = (uint32_t)src1->ne[0];
    const uint32_t n_rows = (uint32_t)ggml_nrows(src1);
    struct ka_fwht ka = {
        .ptr_src = tensor_va(src1),
        .ptr_dst = tensor_va(dst),
        .n_el    = n_el,
        .scale   = 1.0f / sqrtf((float)n_el),
        .n_rows  = n_rows,
        .pad     = 0u,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "fwht_f32"),
        n_rows * 32u, 1u, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_fwht_set_rows_q8_0(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * idx,
    struct ggml_tensor * dst,
    uint32_t n_el,
    uint32_t n_tok
) {
    const uint32_t ne0 = (uint32_t)dst->ne[0];
    const uint32_t n_blks_tok = ne0 / n_el;
    struct ka_fwht_set_rows ka = {
        .ptr_src = tensor_va(src1),
        .ptr_idx = tensor_va(idx),
        .ptr_dst = tensor_va(dst),
        .n_el    = n_el,
        .scale   = 1.0f / sqrtf((float)n_el),
        .src_nb1 = ne0 * (uint32_t)sizeof(float),
        .dst_nb1 = (uint32_t)dst->nb[1],
        .idx_nb0 = (uint32_t)idx->nb[0],
        .pad     = 0u,
    };
    struct spasm_kslot * kern = (dst->type == GGML_TYPE_Q4_0)
        ? SPASM_K(bctx, "fwht_set_rows_q4_0")
        : SPASM_K(bctx, "fwht_set_rows_q8_0");
    return dispatch_async(
        bctx, kern,
        n_blks_tok * 32u, n_tok, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static struct spasm_kslot * select_portable_q8_1_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type t
) {
    switch (t) {
        case GGML_TYPE_Q4_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_0,IS_MMI=0");
        case GGML_TYPE_Q4_1:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_1,IS_MMI=0");
        case GGML_TYPE_Q5_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_0,IS_MMI=0");
        case GGML_TYPE_Q5_1:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_1,IS_MMI=0");
        case GGML_TYPE_Q1_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q1_0,IS_MMI=0");
        case GGML_TYPE_Q2_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q2_0,IS_MMI=0");
        case GGML_TYPE_TQ1_0:   return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq1_0,IS_MMI=0");
        case GGML_TYPE_TQ2_0:   return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq2_0,IS_MMI=0");
        case GGML_TYPE_Q2_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q2_k,IS_MMI=0");
        case GGML_TYPE_Q3_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q3_k,IS_MMI=0");
        case GGML_TYPE_Q4_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q4_k,IS_MMI=0");
        case GGML_TYPE_Q5_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q5_k,IS_MMI=0");
        case GGML_TYPE_Q6_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q6_k,IS_MMI=0");
        case GGML_TYPE_IQ4_NL:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq4_nl,IS_MMI=0");
        case GGML_TYPE_IQ4_XS:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq4_xs,IS_MMI=0");
        case GGML_TYPE_MXFP4:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=mxfp4,IS_MMI=0");
        case GGML_TYPE_NVFP4:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=nvfp4,IS_MMI=0");
        case GGML_TYPE_IQ1_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq1_s,IS_MMI=0");
        case GGML_TYPE_IQ1_M:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq1_m,IS_MMI=0");
        case GGML_TYPE_IQ2_XXS: return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_xxs,IS_MMI=0");
        case GGML_TYPE_IQ2_XS:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_xs,IS_MMI=0");
        case GGML_TYPE_IQ2_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_s,IS_MMI=0");
        case GGML_TYPE_IQ3_XXS: return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq3_xxs,IS_MMI=0");
        case GGML_TYPE_IQ3_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq3_s,IS_MMI=0");
        default:                return NULL;
    }
}

static enum ggml_status op_mul_mat_portable(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    struct ggml_tensor * dst
) {
    const int64_t K  = src0->ne[0];
    const int64_t M  = src0->ne[1];
    const int64_t N  = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];

    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);

    const bool can_3d_base =
        r2 >= 1 && r2 <= 65535 &&
        src1->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;
    const uint32_t r2_recip = (r2 <= 1) ? 0u : (uint32_t)((0x100000000ULL + (uint64_t)r2 - 1ULL) / (uint64_t)r2);

    // Wave64 Packed-FP16x2 GPU path (e.g. AMD GCN 5 / Vega 7 `gfx90c`: HAS_FP16_2X && !HAS_DOT4):
    // - N >= 8 (prefill): 64x64 2D-tiled `hfma2` (`v_pk_fma_f16`) GEMM directly on F32 activations.
    // - N <  8 (decode):  4-row/Wave64 register-resident direct-F32 GEMV (0 LDS, K-cache headers).
    if (arch_has_fp16_2x(bctx->dev_ctx->arch) &&
        !arch_has_gpu_dot4(bctx->dev_ctx->arch) &&
        arch_native_wave_size(bctx->dev_ctx->arch) == 64u &&
        can_3d_base) {
        const bool can_w64_gemm =
            N >= 8 &&
            src0->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
            src1->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
            (uint64_t)M * 4u <= (uint64_t)UINT32_MAX &&
            (uint64_t)N * (uint64_t)dst->nb[1] <= (uint64_t)UINT32_MAX;
        const bool use_w64_128x64 =
            can_w64_gemm &&
            M >= 128 &&
            src0->nb[1] <= (size_t)(UINT32_MAX / 128u);
        struct spasm_kslot * w64_kern = NULL;
        uint32_t gemm_bm = 0u;
        if (can_w64_gemm) {
            const char * kname = use_w64_128x64 ? "mm_fp16x2_w64_128x64" : "mm_fp16x2_w64_64x64";
            const uint32_t cand_bm = use_w64_128x64 ? 128u : 64u;
            switch (src0->type) {
                case GGML_TYPE_Q4_K: if ((K & 255) == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=q4_k"); gemm_bm = cand_bm; } break;
                case GGML_TYPE_Q5_K: if ((K & 255) == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=q5_k"); gemm_bm = cand_bm; } break;
                case GGML_TYPE_Q6_K: if ((K & 255) == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=q6_k"); gemm_bm = cand_bm; } break;
                case GGML_TYPE_Q8_0: if ((K & 63)  == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=q8_0"); gemm_bm = cand_bm; } break;
                case GGML_TYPE_Q4_0: if ((K & 63)  == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=q4_0"); gemm_bm = cand_bm; } break;
                case GGML_TYPE_F16:  if ((K & 63)  == 0) { w64_kern = SPASM_KD(bctx, kname, "QUANT=f16");  gemm_bm = cand_bm; } break;
                default: break;
            }
        }
        if (w64_kern == NULL) {
            const bool a_align4 = (((base_a | src0->nb[1] | src0->nb[2] | src0->nb[3]) & 3u) == 0u);
            switch (src0->type) {
                case GGML_TYPE_Q4_K: if ((K & 255) == 0 && a_align4) w64_kern = SPASM_KD(bctx, "mm_f32_w64_gemv", "QUANT=q4_k"); break;
                case GGML_TYPE_Q5_K: if ((K & 255) == 0 && a_align4) w64_kern = SPASM_KD(bctx, "mm_f32_w64_gemv", "QUANT=q5_k"); break;
                case GGML_TYPE_Q6_K: if ((K & 255) == 0)             w64_kern = SPASM_KD(bctx, "mm_f32_w64_gemv", "QUANT=q6_k"); break;
                case GGML_TYPE_Q8_0: if ((K & 31)  == 0)             w64_kern = SPASM_KD(bctx, "mm_f32_w64_gemv", "QUANT=q8_0"); break;
                case GGML_TYPE_Q4_0: if ((K & 31)  == 0)             w64_kern = SPASM_KD(bctx, "mm_f32_w64_gemv", "QUANT=q4_0"); break;
                default: break;
            }
        }
        if (w64_kern != NULL) {
            const bool is_gemm = (gemm_bm != 0u);
            const uint32_t wg_x = is_gemm ? 256u : 128u;
            const uint32_t bm   = is_gemm ? gemm_bm : 8u;
            const uint32_t gx   = (((uint32_t)M + bm - 1u) / bm) * wg_x;
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                    const int64_t chunk_n = (N - n0 > 65535) ? 65535 : (N - n0);
                    struct ka_mul_mat ka = {
                        .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                        .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                        .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                        .k        = (uint32_t)K,
                        .nb01     = (uint32_t)src0->nb[1],
                        .nb02     = (uint32_t)src0->nb[2],
                        .nb11     = (uint32_t)src1->nb[1],
                        .nb12     = (uint32_t)src1->nb[2],
                        .nb1      = (uint32_t)dst->nb[1],
                        .nb2      = (uint32_t)dst->nb[2],
                        .r2_shift = r2_recip,
                        .m        = (uint32_t)M,
                        .n        = (uint32_t)chunk_n,
                        .ptr_bias = 0u,
                    };
                    const uint32_t gy = is_gemm ? (((uint32_t)chunk_n + 63u) / 64u) : (uint32_t)chunk_n;
                    enum ggml_status st = dispatch_async(
                        bctx, w64_kern,
                        gx, gy, (uint32_t)src1->ne[2],
                        wg_x, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // NVIDIA Warp32 IDP4A path: 256-elem K-quants via flat SoA Q8_K (`mm_q8_k_w32`)
    // and 32-elem legacy quants via flat SoA Q8_1 (`mm_q8_1_w32`).
    if (arch_is_nv(bctx->dev_ctx->arch) && can_3d_base) {
        const bool is_tiled = (N >= 8);
        if ((K & 255) == 0) {
            const bool can_s8_q4k =
                src0->type == GGML_TYPE_Q4_K &&
                (base_a & 15u) == 0u &&
                (src0->nb[1] & 15u) == 0u &&
                (src0->nb[2] & 15u) == 0u &&
                (src0->nb[3] & 15u) == 0u &&
                src0->nb[1] <= (size_t)(UINT32_MAX / 4u);
            const bool can_s8_q6k =
                src0->type == GGML_TYPE_Q6_K &&
                (base_a & 3u) == 0u &&
                (src0->nb[2] & 3u) == 0u &&
                (src0->nb[3] & 3u) == 0u &&
                src0->nb[1] == (size_t)(K / 256) * 210u &&
                src0->nb[1] <= (size_t)(UINT32_MAX / 4u);
            const bool use_64x64_q4k = can_s8_q4k && (N >= 48);
            const bool use_64x64_q6k = can_s8_q6k && (N >= 48);
            const bool use_64x64 = use_64x64_q4k || use_64x64_q6k;
            const bool use_s4_q4k = can_s8_q4k && (N >= 17) && !use_64x64_q4k;
            const bool use_s4_q6k = can_s8_q6k && (N >= 17) && !use_64x64_q6k;
            const bool use_s4 = use_s4_q4k || use_s4_q6k;
            const bool use_s8 = can_s8_q4k || can_s8_q6k;
            struct spasm_kslot * q8k_w32 = NULL;
            if (use_64x64_q4k) {
                q8k_w32 = SPASM_K(bctx, "mm_q4k_w32_64x64");
            } else if (use_64x64_q6k) {
                q8k_w32 = SPASM_K(bctx, "mm_q6k_w32_64x64");
            } else if (use_s4_q4k) {
                q8k_w32 = SPASM_K(bctx, "mm_q4k_w32_s4");
            } else if (use_s4_q6k) {
                q8k_w32 = SPASM_K(bctx, "mm_q6k_w32_s4");
            } else if (can_s8_q4k) {
                q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32_s8", is_tiled ? "QUANT=q4_k,IS_TILED=1" : "QUANT=q4_k,IS_TILED=0");
            } else if (can_s8_q6k) {
                q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32_s8", is_tiled ? "QUANT=q6_k,IS_TILED=1" : "QUANT=q6_k,IS_TILED=0");
            } else {
                switch (src0->type) {
                    case GGML_TYPE_Q2_K:   q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=q2_k,IS_TILED=1"   : "QUANT=q2_k,IS_TILED=0"); break;
                    case GGML_TYPE_Q3_K:   q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=q3_k,IS_TILED=1"   : "QUANT=q3_k,IS_TILED=0"); break;
                    case GGML_TYPE_Q4_K:   q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=q4_k,IS_TILED=1"   : "QUANT=q4_k,IS_TILED=0"); break;
                    case GGML_TYPE_Q5_K:   q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=q5_k,IS_TILED=1"   : "QUANT=q5_k,IS_TILED=0"); break;
                    case GGML_TYPE_Q6_K:   q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=q6_k,IS_TILED=1"   : "QUANT=q6_k,IS_TILED=0"); break;
                    case GGML_TYPE_IQ4_XS: q8k_w32 = SPASM_KD(bctx, "mm_q8_k_w32", is_tiled ? "QUANT=iq4_xs,IS_TILED=1" : "QUANT=iq4_xs,IS_TILED=0"); break;
                    default: break;
                }
            }
            if (q8k_w32 != NULL) {
                const uint32_t n_sbs = (uint32_t)(K / 256);
                const uint32_t q_gx  = n_sbs * 32u;
                const uint32_t mm_wg = is_tiled ? 256u : 128u;
                const uint32_t bm_cta = (use_s8 && is_tiled) ? 64u : 16u;
                const uint32_t mm_gx = (((uint32_t)M + bm_cta - 1u) / bm_cta) * mm_wg;
                const bool can_cache = (src1->ne[3] == 1 && N <= 65535);
                for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                    const int64_t i03 = i3 / r3;
                    for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                        const int64_t chunk_n   = (N - n0 > 65535) ? 65535 : (N - n0);
                        const size_t total_cols = (size_t)src1->ne[2] * (size_t)chunk_n;
                        const size_t qs_bytes   = total_cols * (size_t)K;
                        const size_t d_off      = (qs_bytes + 255u) & ~(size_t)255u;
                        const size_t d_bytes    = total_cols * (size_t)n_sbs * 4u;
                        const size_t bs_off     = (d_off + d_bytes + 255u) & ~(size_t)255u;
                        const size_t bs_bytes   = total_cols * (size_t)n_sbs * 64u;
                        if (!ensure_q8_1_scratch(bctx, bs_off + bs_bytes)) {
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                        const uint64_t ptr_d  = bctx->q8_1_scratch_va + (uint64_t)d_off;
                        const uint64_t ptr_bs = bctx->q8_1_scratch_va + (uint64_t)bs_off;
                        const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 1u &&
                            bctx->q8_1_src_lo == base_b &&
                            bctx->q8_1_k      == (uint32_t)K &&
                            bctx->q8_1_n      == (uint32_t)N &&
                            bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                            bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                            bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
                        if (!cache_hit) {
                            bctx->q8_1_valid = false;
                            bctx->q8_1_mode  = 0u;
                            bctx->moe_tiles_valid = false;
                            struct ka_quantize_q8_k qka = {
                                .ptr_src   = base_b + (uint64_t)n0 * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                                .ptr_qs    = ptr_qs,
                                .ptr_d     = ptr_d,
                                .ptr_bsums = ptr_bs,
                                .n_sbs     = n_sbs,
                                .nb11      = (uint32_t)src1->nb[1],
                                .nb12      = (uint32_t)src1->nb[2],
                                .n_cols    = (uint32_t)chunk_n,
                                .k_bytes   = (uint32_t)K,
                                .pad       = 0u,
                            };
                            bctx->next_no_barrier = false;
                            enum ggml_status st = dispatch_async(
                                bctx, SPASM_K(bctx, "quantize_q8_k"),
                                q_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                                32u, 1u, 1u,
                                0u, &qka, sizeof(qka)
                            );
                            if (st != GGML_STATUS_SUCCESS) return st;
                            if (can_cache) {
                                uint64_t span = (uint64_t)ggml_nbytes(src1);
                                if (src1->ne[1] > 1) {
                                    uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                                    if (s1 > span) span = s1;
                                }
                                if (src1->ne[2] > 1) {
                                    uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                                    if (s2 > span) span = s2;
                                }
                                bctx->q8_1_valid  = true;
                                bctx->q8_1_mode   = 1u;
                                bctx->q8_1_src_lo = base_b;
                                bctx->q8_1_src_hi = base_b + span;
                                bctx->q8_1_k      = (uint32_t)K;
                                bctx->q8_1_n      = (uint32_t)N;
                                bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                                bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                                bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                            }
                        }

                        struct ka_mul_mat_q8_k mka = {
                            .ptr_a     = base_a + (uint64_t)i03 * src0->nb[3],
                            .ptr_qs    = ptr_qs,
                            .ptr_d     = ptr_d,
                            .ptr_bsums = ptr_bs,
                            .ptr_c     = base_c + (uint64_t)n0 * dst->nb[1] + (uint64_t)i3 * dst->nb[3],
                            .k         = (uint32_t)K,
                            .nb01      = (uint32_t)src0->nb[1],
                            .nb02      = (uint32_t)src0->nb[2],
                            .nb1       = (uint32_t)dst->nb[1],
                            .nb2       = (uint32_t)dst->nb[2],
                            .r2_shift  = r2_recip,
                            .m         = (uint32_t)M,
                            .n         = (uint32_t)chunk_n,
                            .ptr_a_up  = 0u,
                        };
                        const uint32_t bn_cta = use_64x64 ? 64u : (use_s4 ? 32u : (is_tiled ? 16u : 1u));
                        const uint32_t mm_gy = (bn_cta > 1u) ? (((uint32_t)chunk_n + bn_cta - 1u) / bn_cta) : (uint32_t)chunk_n;
                        enum ggml_status st = dispatch_async(
                            bctx, q8k_w32,
                            mm_gx, mm_gy, (uint32_t)src1->ne[2],
                            mm_wg, 1u, 1u,
                            0u, &mka, sizeof(mka)
                        );
                        if (st != GGML_STATUS_SUCCESS) return st;
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }

        if ((K & 31) == 0) {
            const bool can_s8_q8_0 =
                src0->type == GGML_TYPE_Q8_0 &&
                (K & 63) == 0 &&
                (base_a & 3u) == 0u &&
                (src0->nb[1] & 3u) == 0u &&
                (src0->nb[2] & 3u) == 0u &&
                (src0->nb[3] & 3u) == 0u &&
                src0->nb[1] <= (size_t)(UINT32_MAX / 4u);
            const bool use_64x64_q8_0 = can_s8_q8_0 && (N >= 24);
            const bool use_s8_q8_0 = can_s8_q8_0 && !use_64x64_q8_0;
            struct spasm_kslot * q81_w32 = NULL;
            if (use_64x64_q8_0) {
                q81_w32 = SPASM_K(bctx, "mm_q8_0_w32_64x64");
            } else if (use_s8_q8_0) {
                q81_w32 = SPASM_KD(bctx, "mm_q8_0_w32_s8", is_tiled ? "IS_TILED=1" : "IS_TILED=0");
            } else {
                switch (src0->type) {
                    case GGML_TYPE_Q8_0:   q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=q8_0,IS_TILED=1"   : "QUANT=q8_0,IS_TILED=0"); break;
                    case GGML_TYPE_Q4_0:   q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=q4_0,IS_TILED=1"   : "QUANT=q4_0,IS_TILED=0"); break;
                    case GGML_TYPE_Q4_1:   q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=q4_1,IS_TILED=1"   : "QUANT=q4_1,IS_TILED=0"); break;
                    case GGML_TYPE_Q5_0:   q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=q5_0,IS_TILED=1"   : "QUANT=q5_0,IS_TILED=0"); break;
                    case GGML_TYPE_Q5_1:   q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=q5_1,IS_TILED=1"   : "QUANT=q5_1,IS_TILED=0"); break;
                    case GGML_TYPE_IQ4_NL: q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=iq4_nl,IS_TILED=1" : "QUANT=iq4_nl,IS_TILED=0"); break;
                    case GGML_TYPE_MXFP4:  q81_w32 = SPASM_KD(bctx, "mm_q8_1_w32", is_tiled ? "QUANT=mxfp4,IS_TILED=1"  : "QUANT=mxfp4,IS_TILED=0"); break;
                    default: break;
                }
            }
            if (q81_w32 != NULL) {
                const uint32_t n_blks = (uint32_t)(K / 32);
                const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
                const uint32_t mm_wg  = is_tiled ? 256u : 128u;
                const uint32_t bm_cta = use_64x64_q8_0 ? 64u : (use_s8_q8_0 ? (is_tiled ? 32u : 16u) : 8u);
                const uint32_t mm_gx  = (((uint32_t)M + bm_cta - 1u) / bm_cta) * mm_wg;
                const bool can_cache  = (src1->ne[3] == 1 && N <= 65535);
                for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                    const int64_t i03 = i3 / r3;
                    for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                        const int64_t chunk_n   = (N - n0 > 65535) ? 65535 : (N - n0);
                        const size_t total_cols = (size_t)src1->ne[2] * (size_t)chunk_n;
                        const size_t qs_bytes   = total_cols * (size_t)K;
                        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
                        const size_t ds_bytes   = total_cols * (size_t)n_blks * 8u;
                        if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                        const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                        const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 0u &&
                            bctx->q8_1_src_lo == base_b &&
                            bctx->q8_1_k      == (uint32_t)K &&
                            bctx->q8_1_n      == (uint32_t)N &&
                            bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                            bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                            bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
                        if (!cache_hit) {
                            bctx->q8_1_valid = false;
                            bctx->moe_tiles_valid = false;
                            struct ka_quantize_q8_1 qka = {
                                .ptr_src = base_b + (uint64_t)n0 * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                                .ptr_qs  = ptr_qs,
                                .ptr_ds  = ptr_ds,
                                .n_blks  = n_blks,
                                .nb11    = (uint32_t)src1->nb[1],
                                .nb12    = (uint32_t)src1->nb[2],
                                .n_cols  = (uint32_t)chunk_n,
                                .k_bytes = (uint32_t)K,
                                .pad     = 0u,
                            };
                            bctx->next_no_barrier = false;
                            enum ggml_status st = dispatch_async(
                                bctx, SPASM_K(bctx, "quantize_q8_1"),
                                q_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                                128u, 1u, 1u,
                                0u, &qka, sizeof(qka)
                            );
                            if (st != GGML_STATUS_SUCCESS) return st;
                            if (can_cache) {
                                uint64_t span = (uint64_t)ggml_nbytes(src1);
                                if (src1->ne[1] > 1) {
                                    uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                                    if (s1 > span) span = s1;
                                }
                                if (src1->ne[2] > 1) {
                                    uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                                    if (s2 > span) span = s2;
                                }
                                bctx->q8_1_valid  = true;
                                bctx->q8_1_mode   = 0u;
                                bctx->q8_1_src_lo = base_b;
                                bctx->q8_1_src_hi = base_b + span;
                                bctx->q8_1_k      = (uint32_t)K;
                                bctx->q8_1_n      = (uint32_t)N;
                                bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                                bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                                bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                            }
                        }

                        struct ka_mul_mat_q8_1 mka = {
                            .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                            .ptr_qs   = ptr_qs,
                            .ptr_ds   = ptr_ds,
                            .ptr_c    = base_c + (uint64_t)n0 * dst->nb[1] + (uint64_t)i3 * dst->nb[3],
                            .k        = (uint32_t)K,
                            .nb01     = (uint32_t)src0->nb[1],
                            .nb02     = (uint32_t)src0->nb[2],
                            .nb1      = (uint32_t)dst->nb[1],
                            .nb2      = (uint32_t)dst->nb[2],
                            .r2_shift = r2_recip,
                            .m        = (uint32_t)M,
                            .n        = (uint32_t)chunk_n,
                            .ptr_lut  = 0u,
                        };
                        const uint32_t bn_cta = use_64x64_q8_0 ? 64u : (is_tiled ? 16u : 1u);
                        const uint32_t mm_gy = (bn_cta > 1u) ? (((uint32_t)chunk_n + bn_cta - 1u) / bn_cta) : (uint32_t)chunk_n;
                        enum ggml_status st = dispatch_async(
                            bctx, q81_w32,
                            mm_gx, mm_gy, (uint32_t)src1->ne[2],
                            mm_wg, 1u, 1u,
                            0u, &mka, sizeof(mka)
                        );
                        if (st != GGML_STATUS_SUCCESS) return st;
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

    // 256-element superblock quants (Q3_K / Q4_K / Q5_K / Q6_K / IQ4_XS): use SoA Q8_K
    // (1 f32 scale + 16x i32 bsums per 256 elems) so the entire 256-elem inner loop stays
    // in pure integer vpdpbusd + vpmulld + vpaddd with 1 FP32 convert per 256 elements!
    if (arch_is_portable(bctx->dev_ctx->arch) && can_3d_base && (K & 255) == 0) {
        const bool is_tiled = (N >= 8);
        const bool use_cpu_repack =
            !arch_is_rdna(bctx->dev_ctx->arch) &&
            src0->ne[2] == 1 && src0->ne[3] == 1 &&
            spasm_repack_lookup_cpu(bctx->dev_ctx, base_a, src0->type, K, M, src0->nb[1]);
        struct spasm_kslot * q8k_kern = NULL;
        if (use_cpu_repack) {
            switch (src0->type) {
                case GGML_TYPE_Q4_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", is_tiled ? "QUANT=q4_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q5_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", is_tiled ? "QUANT=q5_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q6_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", is_tiled ? "QUANT=q6_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_IQ4_XS: q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", is_tiled ? "QUANT=iq4_xs,IS_TILED=1,IS_SWIGLU=0" : "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=0"); break;
                default: break;
            }
        } else {
            switch (src0->type) {
                case GGML_TYPE_Q2_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=q2_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q2_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q3_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=q3_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q3_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q4_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=q4_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q5_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=q5_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_Q6_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=q6_k,IS_TILED=1,IS_SWIGLU=0"   : "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=0"); break;
                case GGML_TYPE_IQ4_XS: q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", is_tiled ? "QUANT=iq4_xs,IS_TILED=1,IS_SWIGLU=0" : "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=0"); break;
                default: break;
            }
        }
        if (q8k_kern != NULL) {
            const uint32_t n_sbs = (uint32_t)(K / 256);
            const uint32_t q_gx  = n_sbs * 32u;
            const uint32_t mm_gx = use_cpu_repack
                ? (((uint32_t)M / 16u) * 32u)
                : ((((uint32_t)M + 3u) / 4u) * 32u);
            const bool can_cache = (src1->ne[3] == 1 && N <= 65535);
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                    const int64_t chunk_n   = (N - n0 > 65535) ? 65535 : (N - n0);
                    const size_t total_cols = (size_t)src1->ne[2] * (size_t)chunk_n;
                    const size_t qs_bytes   = total_cols * (size_t)K;
                    const size_t d_off      = (qs_bytes + 255u) & ~(size_t)255u;
                    const size_t d_bytes    = total_cols * (size_t)n_sbs * 4u;
                    const size_t bs_off     = (d_off + d_bytes + 255u) & ~(size_t)255u;
                    const size_t bs_bytes   = total_cols * (size_t)n_sbs * 64u;
                    if (!ensure_q8_1_scratch(bctx, bs_off + bs_bytes)) {
                        return GGML_STATUS_ALLOC_FAILED;
                    }
                    const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                    const uint64_t ptr_d  = bctx->q8_1_scratch_va + (uint64_t)d_off;
                    const uint64_t ptr_bs = bctx->q8_1_scratch_va + (uint64_t)bs_off;
                    const uint8_t want_mode = is_tiled ? 2u : 1u;
                    const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == want_mode &&
                        bctx->q8_1_src_lo == base_b &&
                        bctx->q8_1_k      == (uint32_t)K &&
                        bctx->q8_1_n      == (uint32_t)N &&
                        bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                        bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                        bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
                    if (!cache_hit) {
                        bctx->q8_1_valid = false;
                        bctx->q8_1_mode  = 0u;
                        bctx->moe_tiles_valid = false;
                        struct ka_quantize_q8_k qka = {
                            .ptr_src   = base_b + (uint64_t)n0 * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                            .ptr_qs    = ptr_qs,
                            .ptr_d     = ptr_d,
                            .ptr_bsums = ptr_bs,
                            .n_sbs     = n_sbs,
                            .nb11      = (uint32_t)src1->nb[1],
                            .nb12      = (uint32_t)src1->nb[2],
                            .n_cols    = (uint32_t)chunk_n,
                            .k_bytes   = (uint32_t)K,
                            .pad       = is_tiled ? 1u : 0u,
                        };
                        bctx->next_no_barrier = false;
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_K(bctx, "quantize_q8_k"),
                            q_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                            32u, 1u, 1u,
                            0u, &qka, sizeof(qka)
                        );
                        if (st != GGML_STATUS_SUCCESS) return st;
                        if (can_cache) {
                            uint64_t span = (uint64_t)ggml_nbytes(src1);
                            if (src1->ne[1] > 1) {
                                uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                                if (s1 > span) span = s1;
                            }
                            if (src1->ne[2] > 1) {
                                uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                                if (s2 > span) span = s2;
                            }
                            bctx->q8_1_valid  = true;
                            bctx->q8_1_mode   = want_mode;
                            bctx->q8_1_src_lo = base_b;
                            bctx->q8_1_src_hi = base_b + span;
                            bctx->q8_1_k      = (uint32_t)K;
                            bctx->q8_1_n      = (uint32_t)N;
                            bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                            bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                            bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                        }
                    }

                    struct ka_mul_mat_q8_k mka = {
                        .ptr_a     = base_a + (uint64_t)i03 * src0->nb[3],
                        .ptr_qs    = ptr_qs,
                        .ptr_d     = ptr_d,
                        .ptr_bsums = ptr_bs,
                        .ptr_c     = base_c + (uint64_t)n0 * dst->nb[1] + (uint64_t)i3 * dst->nb[3],
                        .k         = (uint32_t)K,
                        .nb01      = (uint32_t)src0->nb[1],
                        .nb02      = (uint32_t)src0->nb[2],
                        .nb1       = (uint32_t)dst->nb[1],
                        .nb2       = (uint32_t)dst->nb[2],
                        .r2_shift  = r2_recip,
                        .m         = (uint32_t)M,
                        .n         = (uint32_t)chunk_n,
                        .ptr_a_up  = 0u,
                    };
                    const uint32_t mm_gy = is_tiled ? (((uint32_t)chunk_n + 63u) / 64u) : (uint32_t)chunk_n;
                    enum ggml_status st = dispatch_async(
                        bctx, q8k_kern,
                        mm_gx, mm_gy, (uint32_t)src1->ne[2],
                        32u, 1u, 1u,
                        0u, &mka, sizeof(mka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // Quantized Q8_1 VNNI:
    // - Q8_0: all N >= 1 (IS_TILED=1 BM=2xBN=8 tile8-packed for N >= 8, IS_TILED=0 2-row VNNI decode for N < 8).
    // - Other 32/64-elem quants: N >= 8 tiled VNNI (`mm_q8_1_tiled_vnni`, BN=16/8).
    if (arch_is_portable(bctx->dev_ctx->arch) && can_3d_base && (N >= 8 || src0->type == GGML_TYPE_Q8_0)) {
        struct spasm_kslot * vnni_kern = NULL;
        bool vnni_bm2 = false;
        const bool is_q8_0_decode = (src0->type == GGML_TYPE_Q8_0 && N < 8);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                if ((K & 31) == 0) {
                    vnni_kern = SPASM_KD(bctx, "mm_q8_1_vnni", is_q8_0_decode ? "IS_TILED=0,IS_SWIGLU=0" : "IS_TILED=1,IS_SWIGLU=0");
                    vnni_bm2  = !is_q8_0_decode;
                }
                break;
            case GGML_TYPE_Q3_K:   if (N >= 8 && (K & 255) == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q3_k"); break;
            case GGML_TYPE_Q4_K:   if (N >= 8 && (K & 255) == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q4_k"); break;
            case GGML_TYPE_Q5_K:   if (N >= 8 && (K & 255) == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q5_k"); break;
            case GGML_TYPE_Q6_K:   if (N >= 8 && (K & 255) == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q6_k"); break;
            case GGML_TYPE_IQ4_XS: if (N >= 8 && (K & 255) == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=iq4_xs"); break;
            case GGML_TYPE_IQ4_NL: if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=iq4_nl"); break;
            case GGML_TYPE_NVFP4:  if (N >= 8 && (K & 63)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=nvfp4"); break;
            case GGML_TYPE_Q4_0:   if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q4_0"); break;
            case GGML_TYPE_Q4_1:   if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q4_1"); break;
            case GGML_TYPE_Q5_0:   if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q5_0"); break;
            case GGML_TYPE_Q5_1:   if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=q5_1"); break;
            case GGML_TYPE_MXFP4:  if (N >= 8 && (K & 31)  == 0) vnni_kern = SPASM_KD(bctx, "mm_q8_1_tiled_vnni", "QUANT=mxfp4"); break;
            default: break;
        }
        if (vnni_kern != NULL) {
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            const uint32_t mm_gx  = is_q8_0_decode
                ? ((((uint32_t)M + 3u) / 4u) * 32u)
                : (vnni_bm2 ? ((((uint32_t)M + 1u) / 2u) * 32u) : ((uint32_t)M * 32u));
            const bool can_cache  = (src1->ne[3] == 1 && N <= 65535);
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                    const int64_t chunk_n   = (N - n0 > 65535) ? 65535 : (N - n0);
                    const size_t total_cols = (size_t)src1->ne[2] * (size_t)chunk_n;
                    const size_t qs_bytes   = total_cols * (size_t)K;
                    const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
                    const size_t ds_bytes   = total_cols * (size_t)n_blks * 8u;
                    if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
                        return GGML_STATUS_ALLOC_FAILED;
                    }
                    const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                    const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                    const bool pack_q8_1  = vnni_bm2 && ((K & 63) == 0);
                    const uint8_t want_m  = pack_q8_1 ? 3u : 0u;
                    const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == want_m &&
                        bctx->q8_1_src_lo == base_b &&
                        bctx->q8_1_k      == (uint32_t)K &&
                        bctx->q8_1_n      == (uint32_t)N &&
                        bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                        bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                        bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
                    if (!cache_hit) {
                        bctx->q8_1_valid = false;
                        bctx->moe_tiles_valid = false;
                        struct ka_quantize_q8_1 qka = {
                            .ptr_src = base_b + (uint64_t)n0 * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                            .ptr_qs  = ptr_qs,
                            .ptr_ds  = ptr_ds,
                            .n_blks  = n_blks,
                            .nb11    = (uint32_t)src1->nb[1],
                            .nb12    = (uint32_t)src1->nb[2],
                            .n_cols  = (uint32_t)chunk_n,
                            .k_bytes = (uint32_t)K,
                            .pad     = pack_q8_1 ? 1u : 0u,
                        };
                        bctx->next_no_barrier = false;
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_K(bctx, "quantize_q8_1"),
                            q_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                            128u, 1u, 1u,
                            0u, &qka, sizeof(qka)
                        );
                        if (st != GGML_STATUS_SUCCESS) return st;
                        if (can_cache) {
                            uint64_t span = (uint64_t)ggml_nbytes(src1);
                            if (src1->ne[1] > 1) {
                                uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                                if (s1 > span) span = s1;
                            }
                            if (src1->ne[2] > 1) {
                                uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                                if (s2 > span) span = s2;
                            }
                            bctx->q8_1_valid  = true;
                            bctx->q8_1_mode   = want_m;
                            bctx->q8_1_src_lo = base_b;
                            bctx->q8_1_src_hi = base_b + span;
                            bctx->q8_1_k      = (uint32_t)K;
                            bctx->q8_1_n      = (uint32_t)N;
                            bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                            bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                            bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                        }
                    }

                    struct ka_mul_mat_q8_1 mka = {
                        .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                        .ptr_qs   = ptr_qs,
                        .ptr_ds   = ptr_ds,
                        .ptr_c    = base_c + (uint64_t)n0 * dst->nb[1] + (uint64_t)i3 * dst->nb[3],
                        .k        = (uint32_t)K,
                        .nb01     = (uint32_t)src0->nb[1],
                        .nb02     = (uint32_t)src0->nb[2],
                        .nb1      = (uint32_t)dst->nb[1],
                        .nb2      = (uint32_t)dst->nb[2],
                        .r2_shift = r2_recip,
                        .m        = (uint32_t)M,
                        .n        = (uint32_t)chunk_n,
                        .ptr_lut  = 0u,
                    };
                    const uint32_t mm_gy = is_q8_0_decode ? (uint32_t)chunk_n : (((uint32_t)chunk_n + 63u) / 64u);
                    enum ggml_status st = dispatch_async(
                        bctx, vnni_kern,
                        mm_gx, mm_gy, (uint32_t)src1->ne[2],
                        32u, 1u, 1u,
                        0u, &mka, sizeof(mka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    const bool use_ntile = can_3d_base && N >= 8;
    struct spasm_kslot * basic_kern = NULL;
    switch (src0->type) {
        case GGML_TYPE_F32:  basic_kern = SPASM_KD(bctx, "mm_basic_tiled", use_ntile ? "MM_FMT=0,TILE_MODE=1" : "MM_FMT=0,TILE_MODE=0"); break;
        case GGML_TYPE_F16:  basic_kern = SPASM_KD(bctx, "mm_basic_tiled", use_ntile ? "MM_FMT=1,TILE_MODE=1" : "MM_FMT=1,TILE_MODE=0"); break;
        case GGML_TYPE_BF16: basic_kern = SPASM_KD(bctx, "mm_basic_tiled", use_ntile ? "MM_FMT=2,TILE_MODE=1" : "MM_FMT=2,TILE_MODE=0"); break;
        case GGML_TYPE_Q4_0: if (!can_3d_base || (K & 31) != 0) basic_kern = SPASM_KD(bctx, "mm_basic_tiled", use_ntile ? "MM_FMT=3,TILE_MODE=1" : "MM_FMT=3,TILE_MODE=0"); break;
        case GGML_TYPE_Q8_0: basic_kern = SPASM_KD(bctx, "mm_basic_tiled", use_ntile ? "MM_FMT=4,TILE_MODE=1" : "MM_FMT=4,TILE_MODE=0"); break;
        default: break;
    }
    if (basic_kern != NULL) {
        const uint32_t gx = use_ntile ? ((uint32_t)M * 32u) : ((((uint32_t)M + 3u) / 4u) * 32u);
        if (can_3d_base) {
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                    const int64_t chunk_n = (N - n0 > 65535) ? 65535 : (N - n0);
                    struct ka_mul_mat ka = {
                        .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                        .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                        .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                        .k        = (uint32_t)K,
                        .nb01     = (uint32_t)src0->nb[1],
                        .nb02     = (uint32_t)src0->nb[2],
                        .nb11     = (uint32_t)src1->nb[1],
                        .nb12     = (uint32_t)src1->nb[2],
                        .nb1      = (uint32_t)dst->nb[1],
                        .nb2      = (uint32_t)dst->nb[2],
                        .r2_shift = r2_recip,
                        .m        = (uint32_t)M,
                        .n        = (uint32_t)chunk_n,
                    };
                    const uint32_t gy = use_ntile ? (((uint32_t)chunk_n + 7u) / 8u) : (uint32_t)chunk_n;
                    enum ggml_status st = dispatch_async(
                        bctx, basic_kern,
                        gx, gy, (uint32_t)src1->ne[2],
                        32u, 1u, 1u,
                        0u, &ka, sizeof(ka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
                const int64_t i02 = i2 / r2;
                const uint64_t slice_a = base_a + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3];
                for (int64_t i1 = 0; i1 < N; i1++) {
                    struct ka_mul_mat ka = {
                        .ptr_a    = slice_a,
                        .ptr_b    = base_b + (uint64_t)i1 * src1->nb[1] + (uint64_t)i2 * src1->nb[2] + (uint64_t)i3 * src1->nb[3],
                        .ptr_c    = base_c + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                        .k        = (uint32_t)K,
                        .nb01     = (uint32_t)src0->nb[1],
                        .m        = (uint32_t)M,
                        .n        = 1u,
                    };
                    enum ggml_status st = dispatch_async(bctx, basic_kern, gx, 1u, 1u, 32u, 1u, 1u, 0u, &ka, sizeof(ka));
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * q8_1_kern = select_portable_q8_1_kernel(bctx, src0->type);
    if (q8_1_kern == NULL) {
        return GGML_STATUS_FAILED;
    }

    const uint32_t n_blks = (uint32_t)(K / 32);
    const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
    const uint32_t mm_gx  = (((uint32_t)M + 3u) / 4u) * 32u;
    const uint64_t lut_va = iq_lut_va_for_type(bctx->dev_ctx, src0->type);
    const bool can_cache  = (src1->ne[3] == 1 && N <= 65535);

    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        const int64_t i03 = i3 / r3;
        for (int64_t n0 = 0; n0 < N; n0 += 65535) {
            const int64_t chunk_n   = (N - n0 > 65535) ? 65535 : (N - n0);
            const size_t total_cols = (size_t)src1->ne[2] * (size_t)chunk_n;
            const size_t qs_bytes   = total_cols * (size_t)K;
            const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
            const size_t ds_bytes   = total_cols * (size_t)n_blks * 8u;
            if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
                return GGML_STATUS_ALLOC_FAILED;
            }
            const uint64_t ptr_qs = bctx->q8_1_scratch_va;
            const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
            const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 0u &&
                bctx->q8_1_src_lo == base_b &&
                bctx->q8_1_k      == (uint32_t)K &&
                bctx->q8_1_n      == (uint32_t)N &&
                bctx->q8_1_ne12   == (uint32_t)src1->ne[2] &&
                bctx->q8_1_nb11   == (uint32_t)src1->nb[1] &&
                bctx->q8_1_nb12   == (uint32_t)src1->nb[2];
            if (!cache_hit) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                struct ka_quantize_q8_1 qka = {
                    .ptr_src = base_b + (uint64_t)n0 * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                    .ptr_qs  = ptr_qs,
                    .ptr_ds  = ptr_ds,
                    .n_blks  = n_blks,
                    .nb11    = (uint32_t)src1->nb[1],
                    .nb12    = (uint32_t)src1->nb[2],
                    .n_cols  = (uint32_t)chunk_n,
                    .k_bytes = (uint32_t)K,
                    .pad     = 0u,
                };
                bctx->next_no_barrier = false;
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "quantize_q8_1"),
                    q_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                    128u, 1u, 1u,
                    0u, &qka, sizeof(qka)
                );
                if (st != GGML_STATUS_SUCCESS) return st;
                if (can_cache) {
                    uint64_t span = (uint64_t)ggml_nbytes(src1);
                    if (src1->ne[1] > 1) {
                        uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                        if (s1 > span) span = s1;
                    }
                    if (src1->ne[2] > 1) {
                        uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                        if (s2 > span) span = s2;
                    }
                    bctx->q8_1_valid  = true;
                    bctx->q8_1_mode   = 0u;
                    bctx->q8_1_src_lo = base_b;
                    bctx->q8_1_src_hi = base_b + span;
                    bctx->q8_1_k      = (uint32_t)K;
                    bctx->q8_1_n      = (uint32_t)N;
                    bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                    bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                    bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                }
            }

            struct ka_mul_mat_q8_1 mka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_qs   = ptr_qs,
                .ptr_ds   = ptr_ds,
                .ptr_c    = base_c + (uint64_t)n0 * dst->nb[1] + (uint64_t)i3 * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)chunk_n,
                .ptr_lut  = lut_va,
            };
            enum ggml_status st = dispatch_async(
                bctx, q8_1_kern,
                mm_gx, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                32u, 1u, 1u,
                0u, &mka, sizeof(mka)
            );
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_mul_mat_ex(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * mm_node,
    struct ggml_tensor * dst,
    const struct ggml_tensor * bias
) {
    const struct ggml_tensor * src0 = mm_node->src[0];
    const struct ggml_tensor * src1 = mm_node->src[1];

    const int64_t K  = src0->ne[0];
    const int64_t M  = src0->ne[1];
    const int64_t N  = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];

    if (M == 0 || N == 0 || src1->ne[2] == 0 || src1->ne[3] == 0) {
        return GGML_STATUS_SUCCESS;
    }

    struct ggml_tensor src1_tmp;
    if (src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16) {
        const size_t n_elem = (size_t)ggml_nelements(src1);
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        bctx->next_no_barrier = false;
        bctx->q8_1_valid = false;
        struct spasm_kslot * cvt_k = (src1->type == GGML_TYPE_F16) ? SPASM_KD(bctx, "cpy_scalar", "OP=f16_f32") : SPASM_KD(bctx, "cpy_scalar", "OP=bf16_f32");
        src1_tmp       = *src1;
        src1_tmp.type  = GGML_TYPE_F32;
        src1_tmp.data  = (void *)(uintptr_t)bctx->src1_f32_scratch_va;
        src1_tmp.nb[0] = sizeof(float);
        src1_tmp.nb[1] = src1_tmp.nb[0] * (size_t)src1->ne[0];
        src1_tmp.nb[2] = src1_tmp.nb[1] * (size_t)src1->ne[1];
        src1_tmp.nb[3] = src1_tmp.nb[2] * (size_t)src1->ne[2];
        enum ggml_status st = dispatch_cpy_like_3d(
            bctx, cvt_k,
            tensor_va(src1), bctx->src1_f32_scratch_va,
            src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
            src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
            src1_tmp.nb[0], src1_tmp.nb[1], src1_tmp.nb[2], src1_tmp.nb[3]
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        src1 = &src1_tmp;
    }

    if (bias == NULL && can_use_fwht(mm_node, src1, dst)) {
        return op_fwht_f32(bctx, src1, dst);
    }

    if (!arch_is_rdna(bctx->dev_ctx->arch)) {
        return op_mul_mat_portable(bctx, src0, src1, dst);
    }

    struct spasm_kslot * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    switch (src0->type) {
        case GGML_TYPE_F32:
            if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_K(bctx, "mul_mat_f32_vec4");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=0,IS_ID=0");
            }
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_K(bctx, "mul_mat_f16_vec");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=1,IS_ID=0");
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_K(bctx, "mul_mat_bf16_vec");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=2,IS_ID=0");
            }
            break;
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            /* Handled via Q8_1 path below */
            break;
        case GGML_TYPE_Q8_0:
            if (K >= 512 && (K % 512) == 0) {
                kern  = SPASM_KD(bctx, "mm_q8_0_vec4", "IS_ID=0");
                k_arg = (uint32_t)(K / 512);
            } else if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_K(bctx, "mul_mat_q8_0_vec");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=4,IS_ID=0");
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern  = SPASM_KD(bctx, "mm_q4_0_vec8", "IS_ID=0");
                k_arg = (uint32_t)K;
            } else if (K >= 256 && (K % 256) == 0) {
                kern  = SPASM_K(bctx, "mul_mat_q4_0_vec4");
                k_arg = (uint32_t)K;
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=3,IS_ID=0");
            }
            break;
        case GGML_TYPE_Q4_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = SPASM_K(bctx, "mul_mat_q4_k_vec2");
            } else {
                kern = SPASM_KD(bctx, "mm_q4_k_vec", "IS_ID=0");
            }
            k_arg = (uint32_t)K;
            break;
        case GGML_TYPE_Q6_K:
            if (K >= 1024 && (K % 1024) == 0) {
                kern = SPASM_K(bctx, "mul_mat_q6_k_vec2");
            } else {
                kern = SPASM_KD(bctx, "mm_q6_k_vec", "IS_ID=0");
            }
            k_arg = (uint32_t)K;
            break;
        default:
            return GGML_STATUS_FAILED;
    }

    const uint64_t base_a = tensor_va(src0);
    const uint64_t base_b = tensor_va(src1);
    const uint64_t base_c = tensor_va(dst);

    if (bias == NULL && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 &&
        dst->type == GGML_TYPE_F32 && K == 4 && M == 1 &&
        r2 == 1 && src0->ne[3] == 1 && src1->ne[3] == 1 &&
        src1->ne[2] > 0 && src1->ne[2] <= 65535 &&
        N > 0 && N <= (int64_t)UINT32_MAX &&
        src0->nb[0] == sizeof(uint16_t) && src1->nb[0] == sizeof(float) &&
        (src1->nb[1] & 3u) == 0u && dst->nb[0] == sizeof(float) &&
        src0->nb[2] <= (size_t)UINT32_MAX && src1->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX && dst->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[2] <= (size_t)UINT32_MAX) {
        struct ka_mm_f16_k4_m1 ka = {
            .ptr_a   = base_a,
            .ptr_b   = base_b,
            .ptr_d   = base_c,
            .N       = (uint32_t)N,
            .nb02    = (uint32_t)src0->nb[2],
            .nb11    = (uint32_t)src1->nb[1],
            .nb12    = (uint32_t)src1->nb[2],
            .dst_nb1 = (uint32_t)dst->nb[1],
            .dst_nb2 = (uint32_t)dst->nb[2],
        };
        return dispatch_async(
            bctx, SPASM_K(bctx, "mul_mat_f16_k4_m1"),
            align_up_u32((uint32_t)N, 64u), (uint32_t)src1->ne[2], 1u,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const bool can_3d_base =
        r2 >= 1 && r2 <= 65535 &&
        src1->ne[2] <= 65535 &&
        src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX &&
        src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX &&
        dst->nb[2]  <= (size_t)UINT32_MAX;
    const bool can_3d = can_3d_base && N <= 65535;

    const uint32_t r2_recip = (r2 <= 1) ? 0u : (uint32_t)((0x100000000ULL + (uint64_t)r2 - 1ULL) / (uint64_t)r2);

    const bool is_64b_quant_wmma =
        (src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_IQ4_NL ||
         src0->type == GGML_TYPE_MXFP4 ||
         (src0->type == GGML_TYPE_NVFP4 && (K % 64) == 0) ||
         ((src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q2_K ||
           src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_IQ4_XS) && (K % 256) == 0));
    const bool has_wmma_rect =
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 ||
         src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K ||
         (src0->type == GGML_TYPE_IQ4_XS && (K % 256) == 0));
    const int64_t lg_wgs = ((M + 127) / 128) * ((N + 127) / 128) * src1->ne[2];
    const int64_t r128x64_wgs = ((M + 127) / 128) * ((N + 63) / 64) * src1->ne[2];
    const int64_t r64x128_wgs = ((M + 63) / 64) * ((N + 127) / 128) * src1->ne[2];
    const int64_t min_lg_wgs = (bctx->dev_ctx->cu_count > 0u && bctx->dev_ctx->cu_count < 32u)
        ? (int64_t)bctx->dev_ctx->cu_count : 32;
    const int64_t max_rect_lg_wgs = (bctx->dev_ctx->cu_count > 0u && bctx->dev_ctx->cu_count < 32u)
        ? (int64_t)(bctx->dev_ctx->cu_count * 2u) : 64;
    const bool can_wmma_lg =
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || is_64b_quant_wmma) &&
        N >= 128 &&
        lg_wgs >= min_lg_wgs &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 128u);
    const bool can_wmma_64x128 =
        has_wmma_rect &&
        N >= 96 &&
        r64x128_wgs >= 16 &&
        (!can_wmma_lg || lg_wgs < max_rect_lg_wgs) &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 128u);
    const bool can_wmma_128x64 =
        has_wmma_rect &&
        !can_wmma_lg && !can_wmma_64x128 &&
        N >= 48 && N < 96 &&
        r128x64_wgs >= 16 &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 128u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 64u);
    const bool is_new_quant_wmma =
        is_64b_quant_wmma ||
        ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) &&
         (can_wmma_lg || can_wmma_64x128 || can_wmma_128x64 || (
             ((uint64_t)M * src0->nb[1] <= (uint64_t)UINT32_MAX) &&
             ((uint64_t)N * src1->nb[1] <= (uint64_t)UINT32_MAX) &&
             ((uint64_t)N * dst->nb[1]  <= (uint64_t)UINT32_MAX))));
    const bool wmma_can_chunk_n =
        (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    const bool has_multi_col_q8_1 =
        (src0->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) ||
        (src0->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) ||
        (src0->type == GGML_TYPE_Q5_K && K >= 256 && (K % 256) == 0) ||
        (src0->type == GGML_TYPE_IQ4_XS && K >= 256 && (K % 256) == 0) ||
        (src0->type == GGML_TYPE_Q4_0 && K >= 1024 && (K % 1024) == 0) ||
        (src0->type == GGML_TYPE_Q8_0 && K >= 64 && (K % 64) == 0);
    const enum ggml_prec src1_prec = ggml_prec_get_src(mm_node, 1);
    const bool no_f16_src1 = (src1_prec == GGML_PREC_F32) ||
        (src1_prec == GGML_PREC_BF16 && src0->type != GGML_TYPE_BF16);

    /* Zero-LDS 32x16 BF16 WMMA for medium N (5..12) or large-M small-N where Wave64 1..4-col is slower */
    if (bctx->has_wmma_mm && bias == NULL && !no_f16_src1 && src0->type == GGML_TYPE_BF16 &&
        SPASM_K(bctx, "mul_mat_bf16_wmma_16x16") != NULL &&
        !(SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=1") != NULL && (N <= 4 || (N <= 8 && M <= 512))) &&
        ((N >= 2 && N <= 12) ||
         (M <= 256 && N >= 2 &&
          ((M + 63) / 64) * ((N + 63) / 64) * src1->ne[2] < (int64_t)(bctx->dev_ctx->cu_count > 0u ? bctx->dev_ctx->cu_count : 16u))) &&
        K >= 1024 && (K % 16) == 0 && can_3d &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 16u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 16u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 16u)) {
        const uint32_t gx = (((uint32_t)M + 31u) / 32u) * 64u;
        const uint32_t gy = ((uint32_t)N + 15u) / 16u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)(K / 16),
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "mul_mat_bf16_wmma_16x16"),
                gx, gy, (uint32_t)src1->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    const bool is_t16 = (
        bias == NULL && can_3d &&
        SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q4_k") != NULL &&
        spasm_repack_lookup_t16(bctx->dev_ctx, base_a, src0->type, K, M, src0->nb[1])
    );

    const bool prefer_mc_r35_n16 = (N == 16) && (
        (K >= 256 && (K % 256) == 0 && (
            (src0->type == GGML_TYPE_Q4_K   && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=0") != NULL) ||
            (src0->type == GGML_TYPE_Q5_K   && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=0") != NULL) ||
            (src0->type == GGML_TYPE_IQ4_XS && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=0") != NULL) ||
            (src0->type == GGML_TYPE_Q6_K   && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=0") != NULL) ||
            (src0->type == GGML_TYPE_Q4_K   && bctx->has_wmma_rdna4))) ||
        (is_t16 && src0->type == GGML_TYPE_Q8_0 && K >= 64 && (K % 64) == 0 && SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc") != NULL)
    );
    const bool prefer_mc_r35_n32 = is_t16 && (N >= 17 && N <= 32) && (
        (K >= 256 && (K % 256) == 0 && (
            (src0->type == GGML_TYPE_Q4_K   && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q4_k") != NULL) ||
            (src0->type == GGML_TYPE_Q5_K   && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q5_k") != NULL) ||
            (src0->type == GGML_TYPE_IQ4_XS && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=iq4_xs") != NULL) ||
            (src0->type == GGML_TYPE_Q6_K   && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q6_k") != NULL))) ||
        (src0->type == GGML_TYPE_Q8_0 && K >= 64 && (K % 64) == 0 && SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc32") != NULL)
    );
    const bool has_r35_b16_w64 = (
        (src0->type == GGML_TYPE_F16  && SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=0") != NULL) ||
        (src0->type == GGML_TYPE_BF16 && SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=1") != NULL)
    ) && K >= 512 && (K % 8) == 0 && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX;
    const bool use_wmma_small_n = (N >= 2 && !has_multi_col_q8_1 && M >= 64 &&
                                   !(has_r35_b16_w64 && (N <= 4 || (N <= 8 && M <= 512))));
    const bool wmma_k_ok = (K >= 32) && (
        (K % 32) == 0 ||
        ((src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) && (K % 16) == 0)
    );
    if (bctx->has_wmma_mm && bias == NULL && !no_f16_src1 &&
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || is_new_quant_wmma) &&
        ((N >= 16 && !prefer_mc_r35_n16 && !prefer_mc_r35_n32) || use_wmma_small_n) &&
        wmma_k_ok &&
        (wmma_can_chunk_n ? can_3d_base : can_3d) &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 64u)) {
        struct spasm_kslot * wmma_kern = NULL;
        uint32_t wmma_bm = 64u;
        uint32_t wmma_bn = 64u;
        uint32_t wmma_wg = 128u;
        if (can_wmma_64x128) {
            wmma_bm = 64u;
            wmma_bn = 128u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=2,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=2,MM4_T16=0"); break;
                case GGML_TYPE_Q4_0:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=2,MM4_IS_Q4_1=0");   break;
                case GGML_TYPE_Q4_1:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=2,MM4_IS_Q4_1=1");   break;
                case GGML_TYPE_Q4_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=2,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=2,MM4_T16=0"); break;
                case GGML_TYPE_Q6_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=2,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=2,MM4_T16=0"); break;
                default:               wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=2,MM4_T16=1") : SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=2,MM4_T16=0"); break;
            }
        } else if (can_wmma_128x64) {
            wmma_bm = 128u;
            wmma_bn = 64u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=1,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=1,MM4_T16=0"); break;
                case GGML_TYPE_Q4_0:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=1,MM4_IS_Q4_1=0");   break;
                case GGML_TYPE_Q4_1:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=1,MM4_IS_Q4_1=1");   break;
                case GGML_TYPE_Q4_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=1,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=1,MM4_T16=0"); break;
                case GGML_TYPE_Q6_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=1,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=1,MM4_T16=0"); break;
                default:               wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=1,MM4_T16=1") : SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=1,MM4_T16=0"); break;
            }
        } else if (can_wmma_lg) {
            wmma_bm = 128u;
            wmma_bn = 128u;
            wmma_wg = 256u;
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=0,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q8_0_wmma", "MM4_TILE=0,MM4_T16=0"); break;
                case GGML_TYPE_F16:    wmma_kern = SPASM_KMMD(bctx, "mm_f16_bf16_wmma", "MM4_IS_BF16=0");    break;
                case GGML_TYPE_BF16:   wmma_kern = SPASM_KMMD(bctx, "mm_f16_bf16_wmma", "MM4_IS_BF16=1");   break;
                case GGML_TYPE_Q4_0:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=0,MM4_IS_Q4_1=0");   break;
                case GGML_TYPE_Q4_1:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma", "MM4_TILE=0,MM4_IS_Q4_1=1");   break;
                case GGML_TYPE_Q4_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=0,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q4_k_wmma", "MM4_TILE=0,MM4_T16=0"); break;
                case GGML_TYPE_Q6_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=0,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q6_k_wmma", "MM4_TILE=0,MM4_T16=0"); break;
                case GGML_TYPE_Q5_0:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q5_0_wmma_lg");   break;
                case GGML_TYPE_IQ4_NL: wmma_kern = SPASM_KMMD(bctx, "mm_lut4_wmma", "MM4_IS_MXFP4=0"); break;
                case GGML_TYPE_MXFP4:  wmma_kern = SPASM_KMMD(bctx, "mm_lut4_wmma", "MM4_IS_MXFP4=1");  break;
                case GGML_TYPE_NVFP4:  wmma_kern = SPASM_KMM(bctx, "mul_mat_nvfp4_wmma_lg");  break;
                case GGML_TYPE_Q5_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q5_k_wmma", "MM4_TILE=0,MM4_T16=1") : SPASM_KMMD(bctx, "mm_q5_k_wmma", "MM4_TILE=0,MM4_T16=0"); break;
                case GGML_TYPE_Q2_K:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q2_k_wmma_lg");   break;
                case GGML_TYPE_Q3_K:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q3_k_wmma_lg");   break;
                default:               wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=0,MM4_T16=1") : SPASM_KMMD(bctx, "mm_iq4_xs_wmma", "MM4_TILE=0,MM4_T16=0"); break;
            }
        } else {
            switch (src0->type) {
                case GGML_TYPE_Q8_0:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q8_0_wmma64", "MM4_T16=1") : SPASM_KMMD(bctx, "mm_q8_0_wmma64", "MM4_T16=0"); break;
                case GGML_TYPE_F16:    wmma_kern = SPASM_KMMD(bctx, "mm_f16_bf16_wmma64", "MM4_IS_BF16=0");       break;
                case GGML_TYPE_BF16:   wmma_kern = SPASM_KMMD(bctx, "mm_f16_bf16_wmma64", "MM4_IS_BF16=1");      break;
                case GGML_TYPE_Q4_0:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma64", "MM4_IS_Q4_1=0");      break;
                case GGML_TYPE_Q4_1:   wmma_kern = SPASM_KMMD(bctx, "mm_q4_0_1_wmma64", "MM4_IS_Q4_1=1");      break;
                case GGML_TYPE_Q4_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q4_k_wmma64", "MM4_T16=1") : SPASM_KMMD(bctx, "mm_q4_k_wmma64", "MM4_T16=0"); break;
                case GGML_TYPE_Q6_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q6_k_wmma64", "MM4_T16=1") : SPASM_KMMD(bctx, "mm_q6_k_wmma64", "MM4_T16=0"); break;
                case GGML_TYPE_Q5_0:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q5_0_wmma");      break;
                case GGML_TYPE_IQ4_NL: wmma_kern = SPASM_KMMD(bctx, "mm_lut4_wmma64", "MM4_IS_MXFP4=0");    break;
                case GGML_TYPE_MXFP4:  wmma_kern = SPASM_KMMD(bctx, "mm_lut4_wmma64", "MM4_IS_MXFP4=1");     break;
                case GGML_TYPE_NVFP4:  wmma_kern = SPASM_KMM(bctx, "mul_mat_nvfp4_wmma");     break;
                case GGML_TYPE_Q5_K:   wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_q5_k_wmma64", "MM4_T16=1") : SPASM_KMMD(bctx, "mm_q5_k_wmma64", "MM4_T16=0"); break;
                case GGML_TYPE_Q2_K:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q2_k_wmma");      break;
                case GGML_TYPE_Q3_K:   wmma_kern = SPASM_KMM(bctx, "mul_mat_q3_k_wmma");      break;
                default:               wmma_kern = is_t16 ? SPASM_KMMD(bctx, "mm_iq4_xs_wmma64", "MM4_T16=1") : SPASM_KMMD(bctx, "mm_iq4_xs_wmma64", "MM4_T16=0"); break;
            }
        }
        const uint32_t wmma_gx  = (((uint32_t)M + wmma_bm - 1u) / wmma_bm) * wmma_wg;
        const int64_t n_step = 65408; /* 511 * 128: aligned to 64- and 128-col WMMA tiles and <= 65535 */
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            for (int64_t n0 = 0; n0 < N; n0 += n_step) {
                const int64_t chunk_n = (N - n0 > n_step) ? n_step : (N - n0);
                const uint32_t wmma_gy = ((uint32_t)chunk_n + wmma_bn - 1u) / wmma_bn;
                struct ka_mul_mat ka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .k        = (uint32_t)(K / 32) | (((K & 16) != 0) ? 0x80000000u : 0u),
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb11     = (uint32_t)src1->nb[1],
                    .nb12     = (uint32_t)src1->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)chunk_n,
                };
                enum ggml_status st = dispatch_async(
                    bctx, wmma_kern,
                    wmma_gx, wmma_gy, (uint32_t)src1->ne[2],
                    (uint16_t)wmma_wg, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* On-the-fly BF16 WMMA prefill for IQ1_M / IQ2_* / IQ3_* (N >= 16, K % 256 == 0, zero scratch) */
    if (bias == NULL && bctx->has_wmma_mm &&
        src1->type == GGML_TYPE_F32 &&
        K >= 256 && (K % 256) == 0 && M >= 1 && N >= 16 &&
        src1->ne[2] <= 65535 &&
        src0->nb[1] <= (size_t)UINT32_MAX && src0->nb[2] <= (size_t)UINT32_MAX &&
        src1->nb[1] <= (size_t)UINT32_MAX && src1->nb[2] <= (size_t)UINT32_MAX &&
        dst->nb[1]  <= (size_t)UINT32_MAX && dst->nb[2]  <= (size_t)UINT32_MAX) {
        const bool use_lg = (M >= 64 && N >= 64);
        struct spasm_kslot * iq_wmma_kern = NULL;
        if (use_lg) {
            switch (src0->type) {
                case GGML_TYPE_IQ1_M:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=0"); break;
                case GGML_TYPE_IQ2_S:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=1"); break;
                case GGML_TYPE_IQ2_XS:  iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=2"); break;
                case GGML_TYPE_IQ2_XXS: iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=3"); break;
                case GGML_TYPE_IQ3_S:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=4"); break;
                case GGML_TYPE_IQ3_XXS: iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma", "IQ_FMT=5"); break;
                default: break;
            }
        } else {
            switch (src0->type) {
                case GGML_TYPE_IQ1_M:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=0"); break;
                case GGML_TYPE_IQ2_S:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=1"); break;
                case GGML_TYPE_IQ2_XS:  iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=2"); break;
                case GGML_TYPE_IQ2_XXS: iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=3"); break;
                case GGML_TYPE_IQ3_S:   iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=4"); break;
                case GGML_TYPE_IQ3_XXS: iq_wmma_kern = SPASM_KMMD(bctx, "mm_iq_wmma64", "IQ_FMT=5"); break;
                default: break;
            }
        }
        if (iq_wmma_kern != NULL) {
            const uint64_t lut_va = iq_lut_va_for_type(bctx->dev_ctx, src0->type);
            if (lut_va != 0u) {
                const uint32_t wmma_bm = use_lg ? 128u : 64u;
                const uint32_t wmma_bn = use_lg ? 128u : 64u;
                const uint32_t wmma_wg = use_lg ? 256u : 128u;
                const uint32_t wmma_gx = (((uint32_t)M + wmma_bm - 1u) / wmma_bm) * wmma_wg;
                const uint32_t r2_recip = (r2 > 1) ? (uint32_t)((0x100000000ULL + (uint64_t)r2 - 1ULL) / (uint64_t)r2) : 0u;
                const int64_t  n_step  = 65408;
                for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                    const int64_t i03 = i3 / r3;
                    for (int64_t n0 = 0; n0 < N; n0 += n_step) {
                        const int64_t chunk_n = (N - n0 > n_step) ? n_step : (N - n0);
                        const uint32_t wmma_gy = ((uint32_t)chunk_n + wmma_bn - 1u) / wmma_bn;
                        struct ka_mul_mat ka = {
                            .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                            .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                            .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                            .k        = (uint32_t)(K / 32),
                            .nb01     = (uint32_t)src0->nb[1],
                            .nb02     = (uint32_t)src0->nb[2],
                            .nb11     = (uint32_t)src1->nb[1],
                            .nb12     = (uint32_t)src1->nb[2],
                            .nb1      = (uint32_t)dst->nb[1],
                            .nb2      = (uint32_t)dst->nb[2],
                            .r2_shift = r2_recip,
                            .m        = (uint32_t)M,
                            .n        = (uint32_t)chunk_n,
                            .ptr_bias = lut_va,
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, iq_wmma_kern,
                            wmma_gx, wmma_gy, (uint32_t)src1->ne[2],
                            (uint16_t)wmma_wg, 1u, 1u,
                            0u, &ka, sizeof(ka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

    /* Coalesced LDS-transposed 3-stream HyperConnections mix: F32 [3,3] x [3,L] -> [3,L] */
    if (bias == NULL && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        M == 3 && K == 3 && N >= 16 && (uint64_t)N <= 357913940ULL &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        SPASM_K(bctx, "hc_write_mix_f32") != NULL) {
        return op_hc_write_mix_f32(bctx, src1, NULL, src0, NULL, dst, false, 1u);
    }

    /* Fast small-M, small-K F32 GEMM (scalar-loaded A, 64 N cols/WG, N on grid_x) */
    if (bias == NULL && can_3d_base && src0->type == GGML_TYPE_F32 &&
        M <= 8 && M <= 65535 && N >= 16 && N <= (int64_t)(UINT32_MAX - 64u) && K <= 64 &&
        (uint64_t)N * src1->nb[1] <= (uint64_t)UINT32_MAX &&
        (uint64_t)N * dst->nb[1]  <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = align_up_u32((uint32_t)N, 64u);
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "mul_mat_f32_small_k"),
                gx, (uint32_t)M, (uint32_t)src1->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Fast 32x32x16 LDS register-tiled native FP32 GEMM (handles arbitrary K >= 1, M/N >= 8, N <= 2097120) */
    if (bias == NULL && can_3d_base && src0->type == GGML_TYPE_F32 &&
        M >= 8 && N >= 8 && ((N + 31) / 32) <= 65535 &&
        src0->nb[1] <= (size_t)(UINT32_MAX / 32u) &&
        src1->nb[1] <= (size_t)(UINT32_MAX / 32u) &&
        dst->nb[1]  <= (size_t)(UINT32_MAX / 32u)) {
        const uint32_t gx = (((uint32_t)M + 31u) / 32u) * 64u;
        const uint32_t gy = ((uint32_t)N + 31u) / 32u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "mul_mat_f32_tile"),
                gx, gy, (uint32_t)src1->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* RDNA 3.5 Wave64 1-row/wave 1..4-col F32 GEMV (N<=8, M>64, K>=256, K%4==0) */
    if (can_3d && src0->type == GGML_TYPE_F32 &&
        N <= 8 && M > 64 && K >= 256 && (K % 4) == 0 &&
        SPASM_K(bctx, "mul_mat_f32_w64") != NULL &&
        (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (uint32_t)M * 64u;
        const uint32_t gy = ((uint32_t)N + 3u) / 4u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
                .ptr_bias = bias ? tensor_va(bias) : 0u,
                .bias_nb1 = 0u,
                .pad_bias = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "mul_mat_f32_w64"),
                gx, gy, (uint32_t)src1->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Fast 8-wave split-K F32 GEMV for small M (<= 64) or non-128-aligned K % 4 == 0 */
    if (can_3d && src0->type == GGML_TYPE_F32 &&
        N <= 4 && K >= 128 && (K % 4) == 0 &&
        (M <= 64 || ((K % 128) != 0 && M <= 65535))) {
        const uint32_t gx = (uint32_t)M * 256u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
                .ptr_bias = (bias && src0->type == GGML_TYPE_F16) ? tensor_va(bias) : 0u,
                .bias_nb1 = 0u,
                .pad_bias = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "mul_mat_f32_sk"),
                gx, (uint32_t)N, (uint32_t)src1->ne[2],
                256u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Fast 4-row/wave (and 1-row/wave small-M / RDNA 3.5 Wave64 N=1) F16/BF16 GEMV for ANY K % 8 == 0 (chunks N > 65535) */
    if (can_3d_base && !no_f16_src1 && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        K >= 8 && (K % 8) == 0) {
        const bool use_f16_r35_w64 = (
            src0->type == GGML_TYPE_F16 && N <= 8 && K >= 512 &&
            SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=0") != NULL &&
            (uint64_t)M * 64u <= (uint64_t)UINT32_MAX
        );
        const bool use_bf16_r35_w64 = (
            src0->type == GGML_TYPE_BF16 && N <= 8 && K >= 512 &&
            SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=1") != NULL &&
            (uint64_t)M * 64u <= (uint64_t)UINT32_MAX
        );
        const bool use_b16_r35_w64 = use_f16_r35_w64 || use_bf16_r35_w64;
        const bool use_f16_vec1 = !use_b16_r35_w64 && (src0->type == GGML_TYPE_F16 && M <= 512 && N <= 4);
        struct spasm_kslot * b16_kern = use_f16_r35_w64
            ? SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=0")
            : (use_bf16_r35_w64
                ? SPASM_KD(bctx, "mm_b16_w64", "IS_BF16=1")
                : (use_f16_vec1
                    ? SPASM_K(bctx, "mul_mat_f16_vec1")
                    : (src0->type == GGML_TYPE_F16)
                        ? SPASM_KD(bctx, "mm_f16_bf16_vec4", "IS_BF16=0")
                        : SPASM_KD(bctx, "mm_f16_bf16_vec4", "IS_BF16=1")));
        const uint32_t gx = use_b16_r35_w64
            ? ((uint32_t)M * 64u)
            : (use_f16_vec1
                ? ((uint32_t)M * 32u)
                : ((((uint32_t)M + 3u) / 4u) * 32u));
        const uint32_t wg_x = use_b16_r35_w64 ? 64u : 32u;
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                const int64_t chunk_n = (N - n0 > 65535) ? 65535 : (N - n0);
                struct ka_mul_mat ka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .k        = (uint32_t)K,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb11     = (uint32_t)src1->nb[1],
                    .nb12     = (uint32_t)src1->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)chunk_n,
                    .ptr_bias = (bias && (src0->type == GGML_TYPE_F16 || use_bf16_r35_w64)) ? tensor_va(bias) : 0u,
                    .bias_nb1 = 0u,
                    .pad_bias = 0u,
                };
                const uint32_t gy = use_b16_r35_w64 ? (((uint32_t)chunk_n + 3u) / 4u) : (uint32_t)chunk_n;
                enum ggml_status st = dispatch_async(
                    bctx, b16_kern,
                    gx, gy, (uint32_t)src1->ne[2],
                    wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* RDNA 3.5 Wave64 1-row/wave direct-F32 Q8_0 GEMV (N=1, exact F32 X precision, zero quantize_q8_1) */
    if (can_3d && !is_t16 && N == 1 && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX &&
        src0->type == GGML_TYPE_Q8_0 && K >= 1024 && (K % 32) == 0 && SPASM_KD(bctx, "mm_q8_0_w64", "IS_MMI=0") != NULL) {
        struct spasm_kslot * r35_f32_kern = SPASM_KD(bctx, "mm_q8_0_w64", "IS_MMI=0");
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            struct ka_mul_mat ka = {
                .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                .ptr_b    = base_b + (uint64_t)i3  * src1->nb[3],
                .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                .k        = (uint32_t)K,
                .nb01     = (uint32_t)src0->nb[1],
                .nb02     = (uint32_t)src0->nb[2],
                .nb11     = (uint32_t)src1->nb[1],
                .nb12     = (uint32_t)src1->nb[2],
                .nb1      = (uint32_t)dst->nb[1],
                .nb2      = (uint32_t)dst->nb[2],
                .r2_shift = r2_recip,
                .m        = (uint32_t)M,
                .n        = (uint32_t)N,
                .ptr_bias = (bias && src0->type == GGML_TYPE_Q8_0) ? tensor_va(bias) : 0u,
                .bias_nb1 = 0u,
                .pad_bias = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, r35_f32_kern,
                (uint32_t)M * 64u, (uint32_t)N, (uint32_t)src1->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Pre-quantized Q8_1 multi-column GEMV/MMVQ path for small N (1..15) and general Q5_0/Q5_K/IQ4_NL/IQ4_XS/MXFP4/NVFP4 */
    struct spasm_kslot * q8_1_kern = NULL;
    const bool is_m3_q8_1 =
        (src0->type == GGML_TYPE_Q4_1 || src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_1 ||
         src0->type == GGML_TYPE_Q5_K ||
         src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K ||
         src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS ||
         src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4 ||
         src0->type == GGML_TYPE_Q1_0 || src0->type == GGML_TYPE_Q2_0 ||
         src0->type == GGML_TYPE_TQ1_0 || src0->type == GGML_TYPE_TQ2_0 ||
         src0->type == GGML_TYPE_IQ2_XXS || src0->type == GGML_TYPE_IQ2_XS ||
         src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS ||
         src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ1_S ||
         src0->type == GGML_TYPE_IQ1_M);
    if (can_3d && is_m3_q8_1) {
        if (src0->type == GGML_TYPE_Q4_1) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_1,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q5_0) {
            q8_1_kern = (N == 1 && K >= 32 && (K % 32) == 0 && SPASM_K(bctx, "mul_mat_q5_0_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_q5_0_w64")
                : SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_0,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q5_1) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_1,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q5_K) {
            if (is_t16) {
                q8_1_kern = (N == 1)
                    ? SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q5_k")
                    : ((N >= 17 && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q5_k") != NULL)
                        ? SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q5_k")
                        : SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=1"));
            } else {
                q8_1_kern = (N >= 2 && K >= 256 && (K % 256) == 0)
                    ? (((N >= 9 || bctx->has_wmma_rdna4) && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=0") != NULL)
                        ? SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=0")
                        : SPASM_K(bctx, "mul_mat_q5_k_q8_1_v8"))
                    : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q5_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                        ? SPASM_K(bctx, "mul_mat_q5_k_w64")
                        : SPASM_K(bctx, "mul_mat_q5_k_q8_1"));
            }
        } else if (src0->type == GGML_TYPE_Q3_K) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q3_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_q3_k_w64")
                : SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q3_k,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q2_K) {
            q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q2_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_q2_k_w64")
                : SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q2_k,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = (N == 1 && K >= 32 && (K % 32) == 0 && SPASM_K(bctx, "mul_mat_iq4_nl_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq4_nl_w64")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq4_nl,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_IQ4_XS) {
            if (is_t16) {
                q8_1_kern = (N == 1)
                    ? SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=iq4_xs")
                    : ((N <= 8)
                        ? SPASM_KD(bctx, "mm_iq4_xs_q8_1_v8", "MM_T16=1")
                        : ((N >= 17 && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=iq4_xs") != NULL)
                            ? SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=iq4_xs")
                            : SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=1")));
            } else {
                q8_1_kern = (N >= 2 && K >= 256 && (K % 256) == 0)
                    ? (((N >= 9 || bctx->has_wmma_rdna4) && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=0") != NULL)
                        ? SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=0")
                        : SPASM_KD(bctx, "mm_iq4_xs_q8_1_v8", "MM_T16=0"))
                    : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq4_xs_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                        ? SPASM_K(bctx, "mul_mat_iq4_xs_w64")
                        : SPASM_K(bctx, "mul_mat_iq4_xs_q8_1"));
            }
        } else if (src0->type == GGML_TYPE_NVFP4) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=nvfp4,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q1_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q1_0,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_Q2_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q2_0,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_TQ1_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq1_0,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_TQ2_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq2_0,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_IQ2_XXS) {
            q8_1_kern = (N >= 2 && N <= 15 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq2_xxs_mc_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq2_xxs_mc_w64")
                : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=2") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=2")
                    : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_xxs,IS_MMI=0"));
        } else if (src0->type == GGML_TYPE_IQ2_XS) {
            q8_1_kern = (N >= 2 && N <= 15 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq2_xs_mc_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq2_xs_mc_w64")
                : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=1") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=1")
                    : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_xs,IS_MMI=0"));
        } else if (src0->type == GGML_TYPE_IQ2_S) {
            q8_1_kern = (N >= 2 && N <= 15 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq2_s_mc_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq2_s_mc_w64")
                : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=0") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=0")
                    : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_s,IS_MMI=0"));
        } else if (src0->type == GGML_TYPE_IQ3_XXS) {
            q8_1_kern = (N >= 2 && N <= 15 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq3_xxs_mc_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq3_xxs_mc_w64")
                : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=4") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=4")
                    : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq3_xxs,IS_MMI=0"));
        } else if (src0->type == GGML_TYPE_IQ3_S) {
            q8_1_kern = (N >= 2 && N <= 15 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_iq3_s_mc_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_iq3_s_mc_w64")
                : ((N == 1 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=3") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=3")
                    : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq3_s,IS_MMI=0"));
        } else if (src0->type == GGML_TYPE_IQ1_S) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq1_s,IS_MMI=0");
        } else if (src0->type == GGML_TYPE_IQ1_M) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq1_m,IS_MMI=0");
        } else {
            q8_1_kern = SPASM_K(bctx, "mul_mat_mxfp4_q8_1");
        }
    } else if (can_3d && N >= 1 && (is_t16 || N <= 16 || !bctx->has_wmma_mm)) {
        if (src0->type == GGML_TYPE_Q4_K) {
            if (is_t16) {
                q8_1_kern = (N <= 2)
                    ? SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q4_k")
                    : ((N >= 17 && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q4_k") != NULL)
                        ? SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q4_k")
                        : SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=1"));
            } else {
                q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q4_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_K(bctx, "mul_mat_q4_k_w64")
                    : ((N >= 5 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=0") != NULL)
                        ? SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=0")
                        : ((N >= 2 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q4_k_q8_1_w64") != NULL)
                            ? SPASM_K(bctx, "mul_mat_q4_k_q8_1_w64")
                            : ((N == 1 || K < 256 || (K % 256) != 0)
                                ? SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q4_k,IS_MMI=0")
                                : SPASM_K(bctx, "mul_mat_q4_k_q8_1"))));
            }
        } else if (src0->type == GGML_TYPE_Q6_K && (is_t16 || N <= 16 || !bctx->has_wmma_mm)) {
            if (is_t16) {
                q8_1_kern = (N <= 4)
                    ? SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q6_k")
                    : ((N >= 17 && SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q6_k") != NULL)
                        ? SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q6_k")
                        : SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=1"));
            } else {
                q8_1_kern = (N == 1 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q6_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_K(bctx, "mul_mat_q6_k_w64")
                    : ((N >= 9 && K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=0") != NULL)
                        ? SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=0")
                        : ((N == 1 || K < 256 || (K % 256) != 0) ? SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q6_k,IS_MMI=0") : SPASM_K(bctx, "mul_mat_q6_k_q8_1")));
            }
        } else if (src0->type == GGML_TYPE_Q4_0 && (N <= 15 || !bctx->has_wmma_mm) && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = (N == 1) ? SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_0,IS_MMI=0") : SPASM_K(bctx, "mul_mat_q4_0_q8_1");
        } else if (src0->type == GGML_TYPE_Q8_0 && is_t16) {
            q8_1_kern = (N <= 4)
                ? ((M <= 1024 && K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_r4_w64") != NULL)
                    ? SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_r4_w64")
                    : SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_w64"))
                : ((N >= 17 && SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc32") != NULL)
                    ? SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc32")
                    : SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc"));
        } else if (src0->type == GGML_TYPE_Q8_0 && bias == NULL && SPASM_K(bctx, "mul_mat_q8_0_q8_1_smallk_w64") != NULL &&
                   (N <= 15 || !bctx->has_wmma_mm) && (K == 256 || K == 512)) {
            q8_1_kern = SPASM_K(bctx, "mul_mat_q8_0_q8_1_smallk_w64");
        } else if (src0->type == GGML_TYPE_Q8_0 && bias == NULL && SPASM_K(bctx, "mul_mat_q8_0_q8_1_w64") != NULL &&
                   (N <= 15 || !bctx->has_wmma_mm) && K >= 32 && (K % 32) == 0) {
            q8_1_kern = SPASM_K(bctx, "mul_mat_q8_0_q8_1_w64");
        } else if (src0->type == GGML_TYPE_Q8_0 && (N >= 2 || !bctx->has_wmma_rdna4) && (N <= 15 || !bctx->has_wmma_mm) && K >= 64 && (K % 64) == 0) {
            q8_1_kern = SPASM_K(bctx, "mul_mat_q8_0_q8_1");
        }
    }
    if (q8_1_kern != NULL) {
        const size_t total_cols = (size_t)src1->ne[2] * (size_t)N;
        const size_t qs_bytes   = total_cols * (size_t)K;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = total_cols * (size_t)(K / 32) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            uint64_t ptr_qs = bctx->q8_1_scratch_va;
            uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            const bool can_cache  = (src1->ne[3] == 1);
            const bool b_contig   = (src1->nb[0] == sizeof(float)) &&
                                    (N <= 1 || src1->nb[1] == (size_t)K * sizeof(float)) &&
                                    (src1->ne[2] <= 1 || src1->nb[2] == (size_t)N * src1->nb[1]);
            const bool q_contig   = (bctx->q8_1_n <= 1u || bctx->q8_1_nb11 == (uint32_t)((size_t)bctx->q8_1_k * sizeof(float))) &&
                                    (bctx->q8_1_ne12 <= 1u || bctx->q8_1_nb12 == bctx->q8_1_n * bctx->q8_1_nb11);
            const bool hit_slot0  = can_cache && bctx->q8_1_valid &&
                bctx->q8_1_src_lo == base_b &&
                ((bctx->q8_1_k    == (uint32_t)K &&
                  bctx->q8_1_n    == (uint32_t)N &&
                  bctx->q8_1_ne12 == (uint32_t)src1->ne[2] &&
                  bctx->q8_1_nb11 == (uint32_t)src1->nb[1] &&
                  bctx->q8_1_nb12 == (uint32_t)src1->nb[2]) ||
                 (b_contig && q_contig &&
                  (uint64_t)bctx->q8_1_k * (uint64_t)bctx->q8_1_n * (uint64_t)bctx->q8_1_ne12 ==
                  (uint64_t)K * (uint64_t)N * (uint64_t)src1->ne[2]));
            const bool g_contig   = (bctx->q8_1_glu_n <= 1u || bctx->q8_1_glu_nb11 == (uint32_t)((size_t)bctx->q8_1_glu_k * sizeof(float))) &&
                                    (bctx->q8_1_glu_ne12 <= 1u || bctx->q8_1_glu_nb12 == bctx->q8_1_glu_n * bctx->q8_1_glu_nb11);
            const bool hit_glu    = !hit_slot0 && can_cache && bctx->q8_1_glu_valid &&
                bctx->q8_1_glu_src_lo == base_b &&
                ((bctx->q8_1_glu_k    == (uint32_t)K &&
                  bctx->q8_1_glu_n    == (uint32_t)N &&
                  bctx->q8_1_glu_ne12 == (uint32_t)src1->ne[2] &&
                  bctx->q8_1_glu_nb11 == (uint32_t)src1->nb[1] &&
                  bctx->q8_1_glu_nb12 == (uint32_t)src1->nb[2]) ||
                 (b_contig && g_contig &&
                  (uint64_t)bctx->q8_1_glu_k * (uint64_t)bctx->q8_1_glu_n * (uint64_t)bctx->q8_1_glu_ne12 ==
                  (uint64_t)K * (uint64_t)N * (uint64_t)src1->ne[2]));
            if (hit_glu) {
                ptr_qs = bctx->q8_1_glu_scratch_va;
                ptr_ds = bctx->q8_1_glu_scratch_va + (uint64_t)ds_off;
            }
            const bool cache_hit  = hit_slot0 || hit_glu;
            for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
                const int64_t i03 = i3 / r3;
                if (!cache_hit) {
                    bctx->moe_tiles_valid = false;
                    struct ka_quantize_q8_1 qka = {
                        .ptr_src = base_b + (uint64_t)i3 * src1->nb[3],
                        .ptr_qs  = ptr_qs,
                        .ptr_ds  = ptr_ds,
                        .n_blks  = n_blks,
                        .nb11    = (uint32_t)src1->nb[1],
                        .nb12    = (uint32_t)src1->nb[2],
                        .n_cols  = (uint32_t)N,
                        .k_bytes = (uint32_t)K,
                        .pad     = 0u,
                    };
                    /* Ensure no prior concurrent matmul is still reading q8_1_scratch */
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_1"),
                        q_gx, (uint32_t)N, (uint32_t)src1->ne[2],
                        128u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        bctx->q8_1_valid = false;
                        return st;
                    }
                    if (can_cache) {
                        uint64_t span = (uint64_t)ggml_nbytes(src1);
                        if (src1->ne[1] > 1) {
                            uint64_t s1 = (uint64_t)(src1->ne[1] - 1) * (uint64_t)src1->nb[1] + (uint64_t)K * 4u;
                            if (s1 > span) span = s1;
                        }
                        if (src1->ne[2] > 1) {
                            uint64_t s2 = (uint64_t)(src1->ne[2] - 1) * (uint64_t)src1->nb[2] + (uint64_t)K * 4u;
                            if (s2 > span) span = s2;
                        }
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)N;
                        bctx->q8_1_ne12   = (uint32_t)src1->ne[2];
                        bctx->q8_1_nb11   = (uint32_t)src1->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)src1->nb[2];
                    } else {
                        bctx->q8_1_valid = false;
                    }
                }
                struct ka_mul_mat_q8_1 mka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_qs   = ptr_qs,
                    .ptr_ds   = ptr_ds,
                    .ptr_c    = base_c + (uint64_t)i3  * dst->nb[3],
                    .k        = (uint32_t)K,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)N,
                    .ptr_lut  = iq_lut_va_for_type(bctx->dev_ctx, src0->type),
                };
                const bool is_wmma_i8_16x16 = false;
                const bool is_wmma_i8_32x16_r35 = (
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q4_k,MC_T16=1") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q5_k,MC_T16=1") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=iq4_xs,MC_T16=1") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc16_k256", "MC_QUANT=q6_k,MC_T16=1") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc")
                );
                const bool is_wmma_i8_32x32_r35 = (
                    q8_1_kern == SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q4_k") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q5_k") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=iq4_xs") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_mc32_k256", "MC_QUANT=q6_k") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_mc32")
                );
                const bool is_q4k_t16_w64 = (
                    q8_1_kern == SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q4_k") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q5_k") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=iq4_xs") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_t16_w64_k256", "MC_QUANT=q6_k") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_w64")
                );
                const bool is_t16_r4_w64 = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_t16_q8_1_r4_w64")
                );
                const bool is_wg128_2row = (q8_1_kern == SPASM_K(bctx, "mul_mat_iq4_xs_q8_1"));
                const bool is_wg256_v8_m3 = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q5_k_q8_1_v8") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq4_xs_q8_1_v8", "MM_T16=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq4_xs_q8_1_v8", "MM_T16=1")
                );
                const bool is_rdna35_w64_smallk = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_q8_1_smallk_w64")
                );
                const bool is_rdna35_w64_4row_c4 = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q8_0_q8_1_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q4_k_q8_1_w64")
                );
                const bool is_rdna35_w64_4row = (
                    q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=3") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=4") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=1") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=0,IQ_TYPE=2")
                );
                const bool is_rdna35_w64_2row_c4 = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq3_s_mc_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq3_xxs_mc_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq2_s_mc_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq2_xs_mc_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq2_xxs_mc_w64")
                );
                const bool is_rdna35_w64_2row = is_rdna35_w64_2row_c4;
                const bool is_rdna35_w64_1row = (
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q4_k_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q5_k_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q6_k_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq4_xs_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q2_k_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q3_k_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_iq4_nl_w64") ||
                    q8_1_kern == SPASM_K(bctx, "mul_mat_q5_0_w64")
                );
                const bool is_rdna35_w64 = is_rdna35_w64_1row || is_rdna35_w64_2row || is_rdna35_w64_4row;
                const bool is_v1_layout = !is_wmma_i8_16x16 && !is_wmma_i8_32x16_r35 && !is_wmma_i8_32x32_r35 && !is_q4k_t16_w64 && !is_t16_r4_w64 && !is_wg256_v8_m3 && !is_rdna35_w64 && !is_rdna35_w64_4row_c4 && !is_rdna35_w64_smallk && (
                    is_m3_q8_1 ||
                    q8_1_kern == SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q4_k,IS_MMI=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q6_k,IS_MMI=0") ||
                    q8_1_kern == SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_0,IS_MMI=0")
                );
                const uint32_t mm_gx_k = is_t16_r4_w64
                    ? (((uint32_t)M / 4u) * 64u)
                    : (is_q4k_t16_w64
                    ? (((uint32_t)M / 16u) * 64u)
                    : (is_rdna35_w64_smallk
                        ? ((K == 256) ? ((((uint32_t)M + 3u) / 4u) * 64u) : ((((uint32_t)M + 1u) / 2u) * 64u))
                        : (is_rdna35_w64_4row_c4
                        ? ((uint32_t)M * 64u)
                        : (is_rdna35_w64_4row
                            ? ((((uint32_t)M + 3u) / 4u) * 64u)
                            : (is_rdna35_w64_2row
                                ? ((((uint32_t)M + 1u) / 2u) * 64u)
                                : (is_rdna35_w64_1row
                                    ? ((uint32_t)M * 64u)
                                    : ((is_wmma_i8_32x16_r35 || is_wmma_i8_32x32_r35)
                                        ? ((((uint32_t)M + 31u) / 32u) * 128u)
                                        : (is_wmma_i8_16x16
                                            ? ((((uint32_t)M + 15u) / 16u) * 128u)
                                            : (is_wg128_2row
                                                ? ((((uint32_t)M + 7u) / 8u) * 128u)
                                                : (is_v1_layout ? ((((uint32_t)M + 3u) / 4u) * 32u) : ((((uint32_t)M + 15u) / 16u) * 256u)))))))))));
                const uint32_t mm_wg_k = (is_q4k_t16_w64 || is_t16_r4_w64 || is_rdna35_w64_4row_c4 || is_rdna35_w64_smallk || is_rdna35_w64) ? 64u : ((is_wmma_i8_16x16 || is_wmma_i8_32x16_r35 || is_wmma_i8_32x32_r35 || is_wg128_2row) ? 128u : (is_v1_layout ? 32u : 256u));
                const uint32_t mm_gy   = (is_q4k_t16_w64 || is_t16_r4_w64 || is_rdna35_w64_4row_c4 || is_rdna35_w64_2row_c4 || is_rdna35_w64_smallk)
                    ? (((uint32_t)N + 3u) / 4u)
                    : (is_wmma_i8_32x32_r35
                        ? (((uint32_t)N + 31u) / 32u)
                        : ((is_wmma_i8_16x16 || is_wmma_i8_32x16_r35)
                            ? (((uint32_t)N + 15u) / 16u)
                            : ((is_v1_layout || is_rdna35_w64) ? (uint32_t)N : (((uint32_t)N + 7u) / 8u))));
                enum ggml_status st = dispatch_async(
                    bctx, q8_1_kern,
                    mm_gx_k, mm_gy, (uint32_t)src1->ne[2],
                    mm_wg_k, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    const bool is_q8_vec  = (kern == SPASM_K(bctx, "mul_mat_q8_0_vec"));
    const bool is_vec8    = (kern == SPASM_KD(bctx, "mm_q8_0_vec4", "IS_ID=0") || kern == SPASM_K(bctx, "mul_mat_q4_0_vec4") || kern == SPASM_KD(bctx, "mm_q4_0_vec8", "IS_ID=0") || kern == SPASM_KD(bctx, "mm_q4_k_vec", "IS_ID=0"));
    const bool is_vec4    = (kern == SPASM_KD(bctx, "mm_q6_k_vec", "IS_ID=0") || kern == SPASM_K(bctx, "mul_mat_q4_k_vec2") || kern == SPASM_K(bctx, "mul_mat_q6_k_vec2"));
    const bool is_f32_v4  = (kern == SPASM_K(bctx, "mul_mat_f32_vec4"));
    const uint32_t wg_x   = is_q8_vec ? 128u : (is_f32_v4 ? 64u : 32u);
    const uint32_t grid_x = is_q8_vec  ? (((uint32_t)M + 7u) / 8u) * 128u
                          : is_vec8    ? (((uint32_t)M + 7u) / 8u) * 32u
                          : is_vec4    ? (((uint32_t)M + 3u) / 4u) * 32u
                          : is_f32_v4  ? (((uint32_t)M + 7u) / 8u) * 64u
                                       : (uint32_t)M * 32u;

    if (can_3d_base) {
        for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
            const int64_t i03 = i3 / r3;
            for (int64_t n0 = 0; n0 < N; n0 += 65535) {
                const int64_t chunk_n = (N - n0 > 65535) ? 65535 : (N - n0);
                struct ka_mul_mat ka = {
                    .ptr_a    = base_a + (uint64_t)i03 * src0->nb[3],
                    .ptr_b    = base_b + (uint64_t)n0  * src1->nb[1] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)n0  * dst->nb[1]  + (uint64_t)i3 * dst->nb[3],
                    .k        = k_arg,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = (uint32_t)src0->nb[2],
                    .nb11     = (uint32_t)src1->nb[1],
                    .nb12     = (uint32_t)src1->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = r2_recip,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)chunk_n,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, (uint32_t)chunk_n, (uint32_t)src1->ne[2],
                    wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    for (int64_t i3 = 0; i3 < src1->ne[3]; i3++) {
        const int64_t i03 = i3 / r3;
        for (int64_t i2 = 0; i2 < src1->ne[2]; i2++) {
            const int64_t i02 = i2 / r2;
            const uint64_t slice_a = base_a + (uint64_t)i02 * src0->nb[2] + (uint64_t)i03 * src0->nb[3];
            for (int64_t i1 = 0; i1 < N; i1++) {
                struct ka_mul_mat ka = {
                    .ptr_a    = slice_a,
                    .ptr_b    = base_b + (uint64_t)i1 * src1->nb[1] + (uint64_t)i2 * src1->nb[2] + (uint64_t)i3 * src1->nb[3],
                    .ptr_c    = base_c + (uint64_t)i1 * dst->nb[1]  + (uint64_t)i2 * dst->nb[2]  + (uint64_t)i3 * dst->nb[3],
                    .k        = k_arg,
                    .nb01     = (uint32_t)src0->nb[1],
                    .nb02     = 0u,
                    .nb11     = 0u,
                    .nb12     = 0u,
                    .nb1      = 0u,
                    .nb2      = 0u,
                    .r2_shift = 0u,
                    .m        = (uint32_t)M,
                    .n        = 1u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, kern,
                    grid_x, 1u, 1u,
                    wg_x, 1u, 1u,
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

enum ggml_status op_mul_mat(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    enum ggml_status st = op_mul_mat_ex(bctx, dst, dst, NULL);
    if (st != GGML_STATUS_SUCCESS || dst->src[2] == NULL) {
        return st;
    }
    const struct ggml_tensor * scale = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    bctx->next_no_barrier = false;
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_s = tensor_va(scale);
    const uint32_t ne0    = (uint32_t)dst->ne[0];
    const uint32_t nb_s0  = (scale->ne[0] == 1) ? 0u : (uint32_t)scale->nb[0];
    const uint32_t grid_x = align_up_u32(ne0, 64u);
    const bool can_3d =
        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 &&
        (scale->ne[1] == 1 || scale->ne[1] == dst->ne[1]) &&
        (scale->ne[2] == 1 || scale->ne[2] == dst->ne[2]) &&
        dst->nb[1] <= (size_t)UINT32_MAX && dst->nb[2] <= (size_t)UINT32_MAX &&
        scale->nb[1] <= (size_t)UINT32_MAX && scale->nb[2] <= (size_t)UINT32_MAX;

    for (int64_t i3 = 0; i3 < dst->ne[3]; i3++) {
        const int64_t s3 = i3 % scale->ne[3];
        if (can_3d) {
            struct ka_binary ka = {
                .ptr_a = base_d + (uint64_t)i3 * dst->nb[3],
                .ptr_b = base_s + (uint64_t)s3 * scale->nb[3],
                .ptr_c = base_d + (uint64_t)i3 * dst->nb[3],
                .n     = ne0,
                .nb_a  = (uint32_t)dst->nb[0],
                .nb_b  = nb_s0,
                .nb_c  = (uint32_t)dst->nb[0],
                .nb_a1 = (uint32_t)dst->nb[1],
                .nb_b1 = (scale->ne[1] == 1) ? 0u : (uint32_t)scale->nb[1],
                .nb_c1 = (uint32_t)dst->nb[1],
                .nb_a2 = (uint32_t)dst->nb[2],
                .nb_b2 = (scale->ne[2] == 1) ? 0u : (uint32_t)scale->nb[2],
                .nb_c2 = (uint32_t)dst->nb[2],
            };
            st = dispatch_async(
                bctx, SPASM_KD(bctx, "binary_f32", "OP=mul"),
                grid_x, (uint32_t)dst->ne[1], (uint32_t)dst->ne[2],
                64u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            continue;
        }
        for (int64_t i2 = 0; i2 < dst->ne[2]; i2++) {
            const int64_t s2 = i2 % scale->ne[2];
            for (int64_t i1 = 0; i1 < dst->ne[1]; i1++) {
                const int64_t s1 = i1 % scale->ne[1];
                struct ka_binary ka = {
                    .ptr_a = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .ptr_b = base_s + (uint64_t)s1 * scale->nb[1] + (uint64_t)s2 * scale->nb[2] + (uint64_t)s3 * scale->nb[3],
                    .ptr_c = base_d + (uint64_t)i1 * dst->nb[1] + (uint64_t)i2 * dst->nb[2] + (uint64_t)i3 * dst->nb[3],
                    .n     = ne0,
                    .nb_a  = (uint32_t)dst->nb[0],
                    .nb_b  = nb_s0,
                    .nb_c  = (uint32_t)dst->nb[0],
                    .nb_a1 = 0u, .nb_b1 = 0u, .nb_c1 = 0u,
                    .nb_a2 = 0u, .nb_b2 = 0u, .nb_c2 = 0u,
                };
                st = dispatch_async(
                    bctx, SPASM_KD(bctx, "binary_f32", "OP=mul"),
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

int binop_type_id(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return 0;
        case GGML_TYPE_F16:  return 1;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32:  return 3;
        default:             return -1;
    }
}

enum ggml_status op_mul_mat_gate_up_glu_t16(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * b,
    struct ggml_tensor * dst,
    uint32_t op_id,
    bool merged_gate_up
) {
    if (arch_is_portable(bctx->dev_ctx->arch)) {
        if (op_id != 2u || dst->ne[1] >= 8) return GGML_STATUS_FAILED;
        const int64_t K = w_gate->ne[0];
        const int64_t M = dst->ne[0];
        const int64_t N = dst->ne[1];
        const uint64_t base_g = tensor_va(w_gate);
        const uint64_t base_u = merged_gate_up ? (base_g + (uint64_t)M * (uint64_t)w_gate->nb[1]) : tensor_va(w_up);
        const uint64_t base_b = tensor_va(b);
        const uint64_t base_c = tensor_va(dst);

        uint64_t b_span = (uint64_t)ggml_nbytes(b);
        if (N > 1) {
            uint64_t s1 = (uint64_t)(N - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
            if (s1 > b_span) b_span = s1;
        }
        const uint64_t c_span = (uint64_t)ggml_nbytes(dst);
        const bool dst_overlaps_b = (base_c < base_b + b_span) && (base_b < base_c + c_span);
        const bool can_cache = !dst_overlaps_b;

        if ((K & 255) == 0) {
            const bool rep_g = spasm_repack_lookup_cpu(bctx->dev_ctx, base_g, w_gate->type, K, M, w_gate->nb[1]);
            const bool rep_u = spasm_repack_lookup_cpu(bctx->dev_ctx, base_u, w_up->type,   K, M, w_up->nb[1]);
            if (rep_g != rep_u) return GGML_STATUS_FAILED;
            struct spasm_kslot * q8k_kern = NULL;
            if (rep_g) {
                switch (w_gate->type) {
                    case GGML_TYPE_Q4_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q5_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q6_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_IQ4_XS: q8k_kern = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=1"); break;
                    default: break;
                }
            } else {
                switch (w_gate->type) {
                    case GGML_TYPE_Q2_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q2_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q3_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q3_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q4_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q5_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_Q6_K:   q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=1"); break;
                    case GGML_TYPE_IQ4_XS: q8k_kern = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=1"); break;
                    default: break;
                }
            }
            if (q8k_kern != NULL) {
                const uint32_t n_sbs    = (uint32_t)(K / 256);
                const size_t qs_bytes   = (size_t)N * (size_t)K;
                const size_t d_off      = (qs_bytes + 255u) & ~(size_t)255u;
                const size_t d_bytes    = (size_t)N * (size_t)n_sbs * 4u;
                const size_t bs_off     = (d_off + d_bytes + 255u) & ~(size_t)255u;
                const size_t bs_bytes   = (size_t)N * (size_t)n_sbs * 64u;
                if (!ensure_q8_1_scratch(bctx, bs_off + bs_bytes)) return GGML_STATUS_ALLOC_FAILED;
                const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                const uint64_t ptr_d  = bctx->q8_1_scratch_va + (uint64_t)d_off;
                const uint64_t ptr_bs = bctx->q8_1_scratch_va + (uint64_t)bs_off;
                const bool cache_hit = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 1u &&
                    bctx->q8_1_src_lo == base_b &&
                    bctx->q8_1_k      == (uint32_t)K &&
                    bctx->q8_1_n      == (uint32_t)N &&
                    bctx->q8_1_ne12   == 1u &&
                    bctx->q8_1_nb11   == (uint32_t)b->nb[1];
                if (!cache_hit) {
                    bctx->q8_1_valid = false;
                    bctx->q8_1_mode  = 0u;
                    bctx->moe_tiles_valid = false;
                    struct ka_quantize_q8_k qka = {
                        .ptr_src   = base_b,
                        .ptr_qs    = ptr_qs,
                        .ptr_d     = ptr_d,
                        .ptr_bsums = ptr_bs,
                        .n_sbs     = n_sbs,
                        .nb11      = (uint32_t)b->nb[1],
                        .nb12      = (uint32_t)b->nb[2],
                        .n_cols    = (uint32_t)N,
                        .k_bytes   = (uint32_t)K,
                        .pad       = 0u,
                    };
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_k"),
                        n_sbs * 32u, (uint32_t)N, 1u,
                        32u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                    if (can_cache) {
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_mode   = 1u;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + b_span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)N;
                        bctx->q8_1_ne12   = 1u;
                        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                    }
                }
                struct ka_mul_mat_q8_k mka = {
                    .ptr_a     = base_g,
                    .ptr_qs    = ptr_qs,
                    .ptr_d     = ptr_d,
                    .ptr_bsums = ptr_bs,
                    .ptr_c     = base_c,
                    .k         = (uint32_t)K,
                    .nb01      = (uint32_t)w_gate->nb[1],
                    .nb02      = (uint32_t)w_gate->nb[2],
                    .nb1       = (uint32_t)dst->nb[1],
                    .nb2       = (uint32_t)dst->nb[2],
                    .r2_shift  = 0u,
                    .m         = (uint32_t)M,
                    .n         = (uint32_t)N,
                    .ptr_a_up  = base_u,
                };
                const uint32_t mm_gx = rep_g
                    ? (((uint32_t)M / 16u) * 32u)
                    : ((((uint32_t)M + 3u) / 4u) * 32u);
                return dispatch_async(
                    bctx, q8k_kern,
                    mm_gx, (uint32_t)N, 1u,
                    32u, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
            }
        }

        if (w_gate->type == GGML_TYPE_Q8_0 && (K & 31) == 0) {
            struct spasm_kslot * vnni_kern = SPASM_KD(bctx, "mm_q8_1_vnni", "IS_TILED=0,IS_SWIGLU=1");
            if (vnni_kern != NULL) {
                const uint32_t n_blks   = (uint32_t)(K / 32);
                const uint32_t q_gx     = ((n_blks + 31u) / 32u) * 128u;
                const size_t qs_bytes   = (size_t)N * (size_t)K;
                const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
                const size_t ds_bytes   = (size_t)N * (size_t)n_blks * 8u;
                if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) return GGML_STATUS_ALLOC_FAILED;
                const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                const bool cache_hit  = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 0u &&
                    bctx->q8_1_src_lo == base_b &&
                    bctx->q8_1_k      == (uint32_t)K &&
                    bctx->q8_1_n      == (uint32_t)N &&
                    bctx->q8_1_ne12   == 1u &&
                    bctx->q8_1_nb11   == (uint32_t)b->nb[1];
                if (!cache_hit) {
                    bctx->q8_1_valid = false;
                    bctx->moe_tiles_valid = false;
                    struct ka_quantize_q8_1 qka = {
                        .ptr_src = base_b,
                        .ptr_qs  = ptr_qs,
                        .ptr_ds  = ptr_ds,
                        .n_blks  = n_blks,
                        .nb11    = (uint32_t)b->nb[1],
                        .nb12    = (uint32_t)b->nb[2],
                        .n_cols  = (uint32_t)N,
                        .k_bytes = (uint32_t)K,
                        .pad     = 0u,
                    };
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_1"),
                        q_gx, (uint32_t)N, 1u,
                        128u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) return st;
                    if (can_cache) {
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_mode   = 0u;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + b_span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)N;
                        bctx->q8_1_ne12   = 1u;
                        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                    }
                }
                struct ka_mul_mat_q8_1 mka = {
                    .ptr_a    = base_g,
                    .ptr_qs   = ptr_qs,
                    .ptr_ds   = ptr_ds,
                    .ptr_c    = base_c,
                    .k        = (uint32_t)K,
                    .nb01     = (uint32_t)w_gate->nb[1],
                    .nb02     = (uint32_t)w_gate->nb[2],
                    .nb1      = (uint32_t)dst->nb[1],
                    .nb2      = (uint32_t)dst->nb[2],
                    .r2_shift = 0u,
                    .m        = (uint32_t)M,
                    .n        = (uint32_t)N,
                    .ptr_lut  = base_u,
                };
                const uint32_t mm_gx = (((uint32_t)M + 3u) / 4u) * 32u;
                return dispatch_async(
                    bctx, vnni_kern,
                    mm_gx, (uint32_t)N, 1u,
                    32u, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
            }
        }
        return GGML_STATUS_FAILED;
    }

    struct spasm_kslot * kern = NULL;
    if (w_gate->type == GGML_TYPE_Q4_K) {
        kern = SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=q4_k");
    } else if (w_gate->type == GGML_TYPE_Q5_K) {
        kern = SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=q5_k");
    } else if (w_gate->type == GGML_TYPE_IQ4_XS) {
        kern = SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=iq4_xs");
    }
    if (!kern) {
        return GGML_STATUS_FAILED;
    }

    const int64_t K = w_gate->ne[0];
    const int64_t M = dst->ne[0];
    const uint64_t base_g = tensor_va(w_gate);
    const uint64_t base_u = merged_gate_up ? (base_g + (uint64_t)M * (uint64_t)w_gate->nb[1]) : tensor_va(w_up);
    const uint64_t base_b = tensor_va(b);
    const uint64_t base_c = tensor_va(dst);

    const size_t in_qs_bytes = (size_t)K;
    const size_t in_ds_off   = (in_qs_bytes + 255u) & ~(size_t)255u;
    const size_t in_ds_bytes = (size_t)(K / 32) * 8u;
    const size_t in_need     = in_ds_off + in_ds_bytes;

    const size_t out_qs_bytes = (size_t)M;
    const size_t out_ds_off   = (out_qs_bytes + 255u) & ~(size_t)255u;
    const size_t out_ds_bytes = (size_t)(M / 32) * 8u;
    const size_t out_need     = out_ds_off + out_ds_bytes;

    const bool b_contig = (b->nb[0] == sizeof(float));
    const bool q_contig = (bctx->q8_1_n <= 1u || bctx->q8_1_nb11 == (uint32_t)((size_t)bctx->q8_1_k * sizeof(float))) &&
                          (bctx->q8_1_ne12 <= 1u || bctx->q8_1_nb12 == bctx->q8_1_n * bctx->q8_1_nb11);
    const bool hit_slot0 = bctx->q8_1_valid &&
        bctx->q8_1_src_lo == base_b &&
        ((bctx->q8_1_k == (uint32_t)K && bctx->q8_1_n == 1u && bctx->q8_1_ne12 == 1u) ||
         (b_contig && q_contig &&
          (uint64_t)bctx->q8_1_k * (uint64_t)bctx->q8_1_n * (uint64_t)bctx->q8_1_ne12 == (uint64_t)K));

    const bool g_contig = (bctx->q8_1_glu_n <= 1u || bctx->q8_1_glu_nb11 == (uint32_t)((size_t)bctx->q8_1_glu_k * sizeof(float))) &&
                          (bctx->q8_1_glu_ne12 <= 1u || bctx->q8_1_glu_nb12 == bctx->q8_1_glu_n * bctx->q8_1_glu_nb11);
    const bool hit_glu = !hit_slot0 && bctx->q8_1_glu_valid &&
        bctx->q8_1_glu_src_lo == base_b &&
        ((bctx->q8_1_glu_k == (uint32_t)K && bctx->q8_1_glu_n == 1u && bctx->q8_1_glu_ne12 == 1u) ||
         (b_contig && g_contig &&
          (uint64_t)bctx->q8_1_glu_k * (uint64_t)bctx->q8_1_glu_n * (uint64_t)bctx->q8_1_glu_ne12 == (uint64_t)K));

    uint64_t ptr_qs_in = 0u, ptr_ds_in = 0u;
    uint64_t ptr_qs_out = 0u, ptr_ds_out = 0u;
    bool out_to_glu_slot = true;

    if (hit_glu) {
        if (!ensure_q8_1_scratch(bctx, out_need)) {
            return GGML_STATUS_FAILED;
        }
        ptr_qs_in  = bctx->q8_1_glu_scratch_va;
        ptr_ds_in  = bctx->q8_1_glu_scratch_va + (uint64_t)in_ds_off;
        ptr_qs_out = bctx->q8_1_scratch_va;
        ptr_ds_out = bctx->q8_1_scratch_va + (uint64_t)out_ds_off;
        out_to_glu_slot = false;
        if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
            bctx->next_no_barrier = false;
        }
        bctx->moe_tiles_valid = false;
    } else {
        if (!ensure_q8_1_scratch(bctx, in_need) || !ensure_q8_1_glu_scratch(bctx, out_need)) {
            return GGML_STATUS_FAILED;
        }
        ptr_qs_in = bctx->q8_1_scratch_va;
        ptr_ds_in = bctx->q8_1_scratch_va + (uint64_t)in_ds_off;
        if (!hit_slot0) {
            bctx->moe_tiles_valid = false;
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            struct ka_quantize_q8_1 qka = {
                .ptr_src = base_b,
                .ptr_qs  = ptr_qs_in,
                .ptr_ds  = ptr_ds_in,
                .n_blks  = n_blks,
                .nb11    = (uint32_t)b->nb[1],
                .nb12    = (uint32_t)b->nb[2],
                .n_cols  = 1u,
                .k_bytes = (uint32_t)K,
                .pad     = 0u,
            };
            bctx->next_no_barrier = false;
            enum ggml_status qst = dispatch_async(
                bctx, SPASM_K(bctx, "quantize_q8_1"),
                q_gx, 1u, 1u,
                128u, 1u, 1u,
                0u, &qka, sizeof(qka)
            );
            if (qst != GGML_STATUS_SUCCESS) {
                bctx->q8_1_valid = false;
                return qst;
            }
            bctx->q8_1_valid  = true;
            bctx->q8_1_src_lo = base_b;
            bctx->q8_1_src_hi = base_b + (uint64_t)ggml_nbytes(b);
            bctx->q8_1_k      = (uint32_t)K;
            bctx->q8_1_n      = 1u;
            bctx->q8_1_ne12   = 1u;
            bctx->q8_1_nb11   = (uint32_t)b->nb[1];
            bctx->q8_1_nb12   = (uint32_t)b->nb[2];
        } else if (bctx->q8_1_glu_valid) {
            /* Prior concurrent op may still be reading q8_1_glu_scratch */
            bctx->next_no_barrier = false;
        }
        ptr_qs_out = bctx->q8_1_glu_scratch_va;
        ptr_ds_out = bctx->q8_1_glu_scratch_va + (uint64_t)out_ds_off;
        out_to_glu_slot = true;
    }

    struct ka_dense_gate_up_glu_q8_1 ka = {
        .ptr_gate   = base_g,
        .ptr_up     = base_u,
        .ptr_qs_in  = ptr_qs_in,
        .ptr_ds_in  = ptr_ds_in,
        .ptr_c      = base_c,
        .ptr_qs_out = ptr_qs_out,
        .ptr_ds_out = ptr_ds_out,
        .K          = (uint32_t)K,
        .nb01       = (uint32_t)w_gate->nb[1],
        .M          = (uint32_t)M,
        .op_id      = op_id,
        .pad        = { 0u, 0u },
    };
    const uint32_t grid_x = (uint32_t)(M / 32) * 64u;
    enum ggml_status st = dispatch_async(
        bctx, kern,
        grid_x, 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        if (out_to_glu_slot) bctx->q8_1_glu_valid = false;
        else                 bctx->q8_1_valid     = false;
        return st;
    }

    if (out_to_glu_slot) {
        bctx->q8_1_glu_valid  = true;
        bctx->q8_1_glu_src_lo = base_c;
        bctx->q8_1_glu_src_hi = base_c + (uint64_t)ggml_nbytes(dst);
        bctx->q8_1_glu_k      = (uint32_t)M;
        bctx->q8_1_glu_n      = 1u;
        bctx->q8_1_glu_ne12   = 1u;
        bctx->q8_1_glu_nb11   = (uint32_t)dst->nb[1];
        bctx->q8_1_glu_nb12   = (uint32_t)dst->nb[2];
    } else {
        bctx->q8_1_valid  = true;
        bctx->q8_1_src_lo = base_c;
        bctx->q8_1_src_hi = base_c + (uint64_t)ggml_nbytes(dst);
        bctx->q8_1_k      = (uint32_t)M;
        bctx->q8_1_n      = 1u;
        bctx->q8_1_ne12   = 1u;
        bctx->q8_1_nb11   = (uint32_t)dst->nb[1];
        bctx->q8_1_nb12   = (uint32_t)dst->nb[2];
    }
    return GGML_STATUS_SUCCESS;
}


bool spasm_mm_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_BF16) ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!spasm_is_supported_weight_type(src0->type) ||
        !spasm_weight_k_align_ok(src0->type, src0->ne[0])) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    if (src0->ne[0] > (int64_t)UINT32_MAX || src0->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    if (spasm_is_ext_quant_weight(src0->type)) {
        const int64_t r2 = src1->ne[2] / src0->ne[2];
        if (r2 < 1 || r2 > 65535 ||
            src1->ne[1] > 65535 || src1->ne[2] > 65535 ||
            src0->nb[2] > (size_t)UINT32_MAX ||
            src1->nb[1] > (size_t)UINT32_MAX || src1->nb[2] > (size_t)UINT32_MAX ||
            op->nb[1]   > (size_t)UINT32_MAX || op->nb[2]   > (size_t)UINT32_MAX) {
            return false;
        }
    }
    if (op->src[2] != NULL) {
        const struct ggml_tensor * sc = op->src[2];
        if (sc->type != GGML_TYPE_F32 ||
            (sc->ne[0] != 1 && sc->ne[0] != op->ne[0]) ||
            sc->ne[1] <= 0 || sc->ne[2] <= 0 || sc->ne[3] <= 0 ||
            (op->ne[1] % sc->ne[1]) != 0 ||
            (op->ne[2] % sc->ne[2]) != 0 ||
            (op->ne[3] % sc->ne[3]) != 0 ||
            sc->nb[0] > (size_t)UINT32_MAX ||
            sc->nb[1] > (size_t)UINT32_MAX ||
            sc->nb[2] > (size_t)UINT32_MAX ||
            (uint64_t)op->ne[0] * sc->nb[0] > (uint64_t)UINT32_MAX) {
            return false;
        }
    }
    return true;
}
