#include "spasm_internal.h"

struct spasm_kslot * select_mmid_wmma32_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * mmid_node,
    const struct ggml_tensor * as,
    const struct ggml_tensor * b,
    const struct ggml_tensor * ids,
    const struct ggml_tensor * dst,
    int64_t * out_max_tiles
) {
    if (!bctx->has_wmma_mm) {
        return NULL;
    }
    if (mmid_node && mmid_node->op == GGML_OP_MUL_MAT_ID) {
        const enum ggml_prec src1_prec = ggml_prec_get_src(mmid_node, 1);
        if (src1_prec == GGML_PREC_F32 || src1_prec == GGML_PREC_BF16) {
            return NULL;
        }
    }

    const int64_t K      = as->ne[0];
    const int64_t M      = as->ne[1];
    const int64_t n_mats = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t total_pairs = n_tok * n_used;

    if (K < 32 || (K % 32) != 0 || M <= 0 ||
        n_tok < 16 || n_tok > 65535 ||
        n_mats < 1 || n_mats > 512 ||
        n_used < 1 || n_used > 64 ||
        total_pairs <= 0 || total_pairs > 524288 ||
        total_pairs < n_mats * (bctx->has_wmma_rdna4 ? 8 : 2) ||
        b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        as->nb[1] > (size_t)(UINT32_MAX / 64u) ||
        as->nb[2] > (size_t)UINT32_MAX ||
        b->nb[1]  > (size_t)UINT32_MAX || b->nb[2] > (size_t)UINT32_MAX ||
        dst->nb[1] > (size_t)UINT32_MAX || dst->nb[2] > (size_t)UINT32_MAX) {
        return NULL;
    }

    int64_t max_tiles = (n_mats + 1) + (total_pairs / 32);
    if (max_tiles > total_pairs) {
        max_tiles = total_pairs;
    }
    if (max_tiles > 65535) {
        return NULL;
    }

    const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                              (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
    const uint64_t b_span   = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] +
                              (uint64_t)(b->ne[1] > 1 ? (b->ne[1] - 1) : 0) * (uint64_t)b->nb[1] +
                              (uint64_t)K * sizeof(float);
    const uint64_t dst_span = (uint64_t)(n_tok - 1) * (uint64_t)dst->nb[2] +
                              (uint64_t)(n_used - 1) * (uint64_t)dst->nb[1] +
                              (uint64_t)M * sizeof(float);
    if (ids_span > (uint64_t)UINT32_MAX ||
        b_span   > (uint64_t)UINT32_MAX ||
        dst_span > (uint64_t)UINT32_MAX) {
        return NULL;
    }

    struct spasm_kslot * kern = NULL;
    switch (as->type) {
        case GGML_TYPE_Q8_0:   kern = SPASM_KMM(bctx, "mul_mat_id_q8_0_wmma32");   break;
        case GGML_TYPE_Q4_0:   kern = SPASM_KMM(bctx, "mul_mat_id_q4_0_wmma32");   break;
        case GGML_TYPE_Q5_0:   kern = SPASM_KMM(bctx, "mul_mat_id_q5_0_wmma32");   break;
        case GGML_TYPE_IQ4_NL: kern = SPASM_KMM(bctx, "mul_mat_id_iq4_nl_wmma32"); break;
        case GGML_TYPE_MXFP4:  kern = SPASM_KMM(bctx, "mul_mat_id_mxfp4_wmma32");  break;
        case GGML_TYPE_NVFP4:
            if ((K % 64) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_nvfp4_wmma32");
            break;
        case GGML_TYPE_Q4_K:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_q4_k_wmma32");
            break;
        case GGML_TYPE_Q5_K:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_q5_k_wmma32");
            break;
        case GGML_TYPE_Q2_K:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_q2_k_wmma32");
            break;
        case GGML_TYPE_Q3_K:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_q3_k_wmma32");
            break;
        case GGML_TYPE_Q6_K:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_q6_k_wmma32");
            break;
        case GGML_TYPE_IQ4_XS:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq4_xs_wmma32");
            break;
        case GGML_TYPE_IQ3_S:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq3_s_wmma32");
            break;
        case GGML_TYPE_IQ3_XXS:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq3_xxs_wmma32");
            break;
        case GGML_TYPE_IQ2_S:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq2_s_wmma32");
            break;
        case GGML_TYPE_IQ2_XS:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq2_xs_wmma32");
            break;
        case GGML_TYPE_IQ2_XXS:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq2_xxs_wmma32");
            break;
        case GGML_TYPE_IQ1_M:
            if ((K % 256) == 0) kern = SPASM_KMM(bctx, "mul_mat_id_iq1_m_wmma32");
            break;
        default:
            break;
    }
    if (kern && out_max_tiles) {
        *out_max_tiles = max_tiles;
    }
    return kern;
}

struct spasm_kslot * select_mmid_f32_decode_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * as,
    const struct ggml_tensor * b,
    const struct ggml_tensor * ids,
    const struct ggml_tensor * dst
) {
    const int64_t K      = as->ne[0];
    const int64_t M      = as->ne[1];
    const int64_t n_mats = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (M <= 0 || n_used <= 0 || n_tok <= 0 || n_tok > 65535 ||
        b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        as->nb[1] > (size_t)UINT32_MAX || as->nb[2] > (size_t)UINT32_MAX ||
        b->nb[1]  > (size_t)UINT32_MAX || b->nb[2]  > (size_t)UINT32_MAX ||
        dst->nb[1] > (size_t)UINT32_MAX || dst->nb[2] > (size_t)UINT32_MAX ||
        ids->nb[0] > (size_t)UINT32_MAX || ids->nb[1] > (size_t)UINT32_MAX) {
        return NULL;
    }
    /* Prefer wmma32 / grp8 when batch is large enough for expert bucketing */
    if (select_mmid_wmma32_kernel(bctx, dst, as, b, ids, dst, NULL) != NULL) {
        return NULL;
    }
    const int64_t total_pairs = n_tok * n_used;
    const bool has_r35_k512 = (K >= 512 && (K % 512) == 0 && (
        (as->type == GGML_TYPE_Q4_K   && SPASM_K(bctx, "mul_mat_id_q4_k_k512_w64") != NULL) ||
        (as->type == GGML_TYPE_Q5_K   && SPASM_K(bctx, "mul_mat_id_q5_k_k512_w64") != NULL) ||
        (as->type == GGML_TYPE_Q6_K   && SPASM_K(bctx, "mul_mat_id_q6_k_k512_w64") != NULL) ||
        (as->type == GGML_TYPE_IQ4_XS && SPASM_K(bctx, "mul_mat_id_iq4_xs_k512_w64") != NULL)
    ));
    if (((!has_r35_k512 && n_tok >= 8) || (n_tok >= 4 && total_pairs * 2 >= n_mats)) &&
        n_mats >= 1 && n_mats <= 512 && n_used <= 64 && total_pairs <= 524288) {
        return NULL;
    }
    if (as->type == GGML_TYPE_Q4_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        !(n_tok == 1 && SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=0") != NULL) &&
        SPASM_K(bctx, "mul_mat_id_q4_k_k512_w64") != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_K(bctx, "mul_mat_id_q4_k_k512_w64");
    }
    if (as->type == GGML_TYPE_Q5_K && K >= 512 && (K % 512) == 0 &&
        !(n_tok == 1 && K >= 1024 && SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=0") != NULL) &&
        (n_tok == 1 || (K != 512 && K < 2048) || SPASM_K(bctx, "mul_mat_id_q5_k_k512_grp8_w64") == NULL) &&
        SPASM_K(bctx, "mul_mat_id_q5_k_k512_w64") != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_K(bctx, "mul_mat_id_q5_k_k512_w64");
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        SPASM_K(bctx, "mul_mat_id_q6_k_k512_w64") != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_K(bctx, "mul_mat_id_q6_k_k512_w64");
    }
    if (as->type == GGML_TYPE_IQ4_XS && K >= 512 && K < 2048 && (K % 512) == 0 && n_tok >= 2 &&
        SPASM_K(bctx, "mul_mat_id_iq4_xs_k512_w64") != NULL &&
        (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_K(bctx, "mul_mat_id_iq4_xs_k512_w64");
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 1024 && (K % 256) == 0 &&
        SPASM_K(bctx, "mul_mat_id_q6_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_K(bctx, "mul_mat_id_q6_k_w64");
    }
    if (as->type == GGML_TYPE_Q8_0 && K >= 1024 && (K % 32) == 0 &&
        SPASM_KD(bctx, "mm_q8_0_w64", "IS_MMI=1") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX) {
        return SPASM_KD(bctx, "mm_q8_0_w64", "IS_MMI=1");
    }
    if (as->type == GGML_TYPE_Q5_K && K >= 512 && K < 2048 && (K % 512) == 0 &&
        !(K == 512 && n_tok >= 2 && SPASM_K(bctx, "mul_mat_id_q5_k_k512_grp8_w64") != NULL)) {
        return SPASM_K(bctx, "mul_mat_id_q5_k_f32_k512");
    }
    if (as->type == GGML_TYPE_Q6_K && K >= 512 && K < 2048 && (K % 512) == 0) {
        return SPASM_K(bctx, "mul_mat_id_q6_k_f32_k512");
    }
    if (as->type == GGML_TYPE_Q8_0 && K >= 32 && (K % 32) == 0 && (K < 2048 || (K % 512) != 0)) {
        return SPASM_K(bctx, "mul_mat_id_q8_0_f32");
    }
    if (as->type == GGML_TYPE_Q5_0 && K >= 32 && K < 2048 && (K % 32) == 0) {
        return SPASM_K(bctx, "mul_mat_id_q5_0_f32");
    }
    return NULL;
}

static struct spasm_kslot * select_portable_mmi_q8_1_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type t
) {
    switch (t) {
        case GGML_TYPE_Q4_1:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_1,IS_MMI=1");
        case GGML_TYPE_Q5_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_0,IS_MMI=1");
        case GGML_TYPE_Q5_1:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_1,IS_MMI=1");
        case GGML_TYPE_Q1_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q1_0,IS_MMI=1");
        case GGML_TYPE_Q2_0:    return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q2_0,IS_MMI=1");
        case GGML_TYPE_TQ1_0:   return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq1_0,IS_MMI=1");
        case GGML_TYPE_TQ2_0:   return SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq2_0,IS_MMI=1");
        case GGML_TYPE_Q2_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q2_k,IS_MMI=1");
        case GGML_TYPE_Q3_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q3_k,IS_MMI=1");
        case GGML_TYPE_Q4_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q4_k,IS_MMI=1");
        case GGML_TYPE_Q5_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q5_k,IS_MMI=1");
        case GGML_TYPE_Q6_K:    return SPASM_KD(bctx, "mm_q8_1_k",      "QUANT=q6_k,IS_MMI=1");
        case GGML_TYPE_IQ4_NL:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq4_nl,IS_MMI=1");
        case GGML_TYPE_IQ4_XS:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq4_xs,IS_MMI=1");
        case GGML_TYPE_MXFP4:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=mxfp4,IS_MMI=1");
        case GGML_TYPE_NVFP4:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=nvfp4,IS_MMI=1");
        case GGML_TYPE_IQ1_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq1_s,IS_MMI=1");
        case GGML_TYPE_IQ1_M:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq1_m,IS_MMI=1");
        case GGML_TYPE_IQ2_XXS: return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_xxs,IS_MMI=1");
        case GGML_TYPE_IQ2_XS:  return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_xs,IS_MMI=1");
        case GGML_TYPE_IQ2_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq2_s,IS_MMI=1");
        case GGML_TYPE_IQ3_XXS: return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq3_xxs,IS_MMI=1");
        case GGML_TYPE_IQ3_S:   return SPASM_KD(bctx, "mm_q8_1_iq",     "QUANT=iq3_s,IS_MMI=1");
        default:                return NULL;
    }
}

static struct spasm_kslot * select_portable_mmi_q8_k_grp_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type t,
    bool is_swiglu
) {
    switch (t) {
        case GGML_TYPE_Q2_K:   return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=q2_k,IS_SWIGLU=1"   : "QUANT=q2_k,IS_SWIGLU=0");
        case GGML_TYPE_Q3_K:   return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=q3_k,IS_SWIGLU=1"   : "QUANT=q3_k,IS_SWIGLU=0");
        case GGML_TYPE_Q4_K:   return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=q4_k,IS_SWIGLU=1"   : "QUANT=q4_k,IS_SWIGLU=0");
        case GGML_TYPE_Q5_K:   return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=q5_k,IS_SWIGLU=1"   : "QUANT=q5_k,IS_SWIGLU=0");
        case GGML_TYPE_Q6_K:   return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=q6_k,IS_SWIGLU=1"   : "QUANT=q6_k,IS_SWIGLU=0");
        case GGML_TYPE_IQ4_XS: return SPASM_KD(bctx, "mm_q8_k_mmi_grp", is_swiglu ? "QUANT=iq4_xs,IS_SWIGLU=1" : "QUANT=iq4_xs,IS_SWIGLU=0");
        default:               return NULL;
    }
}

static struct spasm_kslot * select_portable_mmi_q8_1_grp_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type t,
    bool is_swiglu
) {
    switch (t) {
        case GGML_TYPE_Q8_0:   return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=q8_0,IS_SWIGLU=1"   : "QUANT=q8_0,IS_SWIGLU=0");
        case GGML_TYPE_NVFP4:  return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=nvfp4,IS_SWIGLU=1"  : "QUANT=nvfp4,IS_SWIGLU=0");
        case GGML_TYPE_IQ4_NL: return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=iq4_nl,IS_SWIGLU=1" : "QUANT=iq4_nl,IS_SWIGLU=0");
        case GGML_TYPE_Q4_0:   return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=q4_0,IS_SWIGLU=1"   : "QUANT=q4_0,IS_SWIGLU=0");
        case GGML_TYPE_Q4_1:   return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=q4_1,IS_SWIGLU=1"   : "QUANT=q4_1,IS_SWIGLU=0");
        case GGML_TYPE_Q5_0:   return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=q5_0,IS_SWIGLU=1"   : "QUANT=q5_0,IS_SWIGLU=0");
        case GGML_TYPE_Q5_1:   return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=q5_1,IS_SWIGLU=1"   : "QUANT=q5_1,IS_SWIGLU=0");
        case GGML_TYPE_MXFP4:  return SPASM_KD(bctx, "mm_q8_1_mmi_grp", is_swiglu ? "QUANT=mxfp4,IS_SWIGLU=1"  : "QUANT=mxfp4,IS_SWIGLU=0");
        default:               return NULL;
    }
}

// Host-side CPU expert grouping: buckets active (tok, slot) pairs by expert_id into tiles of
// 1..8 columns (20 u32s/tile) and zero-fills skipped slots (eid < 0 || eid >= n_experts).
// Returns tile count (0 if all skipped), or -1 on allocation/bounds failure.
static int build_cpu_mmi_expert_tiles(
    const struct ggml_tensor * ids,
    struct ggml_tensor * dst,
    int64_t M,
    int64_t n_experts,
    int64_t b_ne1,
    int64_t t0,
    int64_t t_chunk,
    uint32_t ** out_tiles_heap,
    uint32_t * stack_tiles,
    size_t stack_tiles_cap
) {
    const int64_t n_used = ids->ne[0];
    const uint8_t * ids_base = (const uint8_t *)ids->data + (size_t)t0 * ids->nb[1];
    uint8_t * dst_base       = (uint8_t *)dst->data       + (size_t)t0 * dst->nb[2];
    const size_t row_bytes   = (size_t)M * sizeof(float);

    uint32_t stack_counts[512];
    uint32_t stack_heads[512];
    uint32_t * counts = (n_experts <= 512) ? stack_counts : (uint32_t *)malloc((size_t)n_experts * sizeof(uint32_t));
    uint32_t * heads  = (n_experts <= 512) ? stack_heads  : (uint32_t *)malloc((size_t)n_experts * sizeof(uint32_t));
    if (!counts || !heads) {
        if (n_experts > 512) { free(counts); free(heads); }
        return -1;
    }
    memset(counts, 0, (size_t)n_experts * sizeof(uint32_t));

    // Pass 1: count active pairs per expert and zero skipped output slices.
    size_t n_active = 0;
    for (int64_t tok = 0; tok < t_chunk; tok++) {
        const uint8_t * ids_row = ids_base + (size_t)tok * ids->nb[1];
        for (int64_t slot = 0; slot < n_used; slot++) {
            const int32_t eid = *(const int32_t *)(ids_row + (size_t)slot * ids->nb[0]);
            if (eid < 0 || eid >= n_experts) {
                memset(dst_base + (size_t)tok * dst->nb[2] + (size_t)slot * dst->nb[1], 0, row_bytes);
            } else {
                counts[eid]++;
                n_active++;
            }
        }
    }

    if (n_active == 0) {
        if (n_experts > 512) { free(counts); free(heads); }
        *out_tiles_heap = NULL;
        return 0;
    }

    // Compute total tile count (each expert chunked into tiles of <= 8 columns).
    size_t n_tiles = 0;
    for (int64_t e = 0; e < n_experts; e++) {
        if (counts[e] > 0) {
            heads[e] = (uint32_t)n_tiles;
            n_tiles += (counts[e] + 7u) / 8u;
        }
    }
    if (n_tiles > 65535u) {
        if (n_experts > 512) { free(counts); free(heads); }
        return -1;
    }

    uint32_t * tiles = stack_tiles;
    *out_tiles_heap = NULL;
    if (n_tiles > stack_tiles_cap) {
        tiles = (uint32_t *)malloc(n_tiles * 20u * sizeof(uint32_t));
        if (!tiles) {
            if (n_experts > 512) { free(counts); free(heads); }
            return -1;
        }
        *out_tiles_heap = tiles;
    }

    // Initialize tile headers (eid, cnt=0) and reuse counts[] as per-expert fill cursor.
    for (int64_t e = 0; e < n_experts; e++) {
        const uint32_t c = counts[e];
        if (c > 0) {
            const uint32_t nt = (c + 7u) / 8u;
            for (uint32_t ti = 0; ti < nt; ti++) {
                uint32_t * td = tiles + (size_t)(heads[e] + ti) * 20u;
                td[0] = (uint32_t)e;
                td[1] = 0u;
            }
            counts[e] = 0u;
        }
    }

    // Pass 2: scatter active (q8_col, dst_f32_off) entries into their expert tiles.
    for (int64_t tok = 0; tok < t_chunk; tok++) {
        const uint8_t * ids_row = ids_base + (size_t)tok * ids->nb[1];
        for (int64_t slot = 0; slot < n_used; slot++) {
            const int32_t eid = *(const int32_t *)(ids_row + (size_t)slot * ids->nb[0]);
            if (eid < 0 || eid >= n_experts) continue;
            const uint32_t idx  = counts[eid]++;
            const uint32_t ti   = heads[eid] + (idx >> 3);
            const uint32_t lane = idx & 7u;
            uint32_t * td = tiles + (size_t)ti * 20u;
            const uint32_t q8_col = (uint32_t)(tok * b_ne1 + (b_ne1 > 1 ? slot : 0));
            const uint64_t byte_off = (uint64_t)tok * dst->nb[2] + (uint64_t)slot * dst->nb[1];
            td[1] = lane + 1u;
            td[2u + lane]  = q8_col;
            td[10u + lane] = (uint32_t)(byte_off >> 2);
        }
    }

    // Pad unused lanes j >= cnt with lane 0's q8_col so vector loads stay strictly in-bounds.
    for (size_t ti = 0; ti < n_tiles; ti++) {
        uint32_t * td = tiles + ti * 20u;
        const uint32_t cnt = td[1];
        const uint32_t pad_col = td[2];
        for (uint32_t j = cnt; j < 8u; j++) {
            td[2u + j]  = pad_col;
            td[10u + j] = td[10];
        }
    }

    if (n_experts > 512) { free(counts); free(heads); }
    return (int)n_tiles;
}

static struct spasm_kslot * select_w64_mmi_gemv_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type type,
    int64_t K
) {
    switch (type) {
        case GGML_TYPE_Q4_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=q4_k")   : NULL;
        case GGML_TYPE_Q5_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=q5_k")   : NULL;
        case GGML_TYPE_Q6_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=q6_k")   : NULL;
        case GGML_TYPE_IQ4_XS: return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=iq4_xs") : NULL;
        case GGML_TYPE_Q8_0:   return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=q8_0")   : NULL;
        case GGML_TYPE_Q4_0:   return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=q4_0")   : NULL;
        case GGML_TYPE_MXFP4:  return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=mxfp4")  : NULL;
        case GGML_TYPE_NVFP4:  return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_f32_w64_gemv", "QUANT=nvfp4")  : NULL;
        default: return NULL;
    }
}

static struct spasm_kslot * select_w64_mmi_64x32_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type type,
    int64_t K
) {
    switch (type) {
        case GGML_TYPE_Q4_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=q4_k")   : NULL;
        case GGML_TYPE_Q5_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=q5_k")   : NULL;
        case GGML_TYPE_Q6_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=q6_k")   : NULL;
        case GGML_TYPE_IQ4_XS: return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=iq4_xs") : NULL;
        case GGML_TYPE_Q8_0:   return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=q8_0")   : NULL;
        case GGML_TYPE_Q4_0:   return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=q4_0")   : NULL;
        case GGML_TYPE_MXFP4:  return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=mxfp4")  : NULL;
        case GGML_TYPE_NVFP4:  return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_fp16x2_w64_64x32", "QUANT=nvfp4")  : NULL;
        default: return NULL;
    }
}

static struct spasm_kslot * select_w32_mmi_q8_1_grp_kernel(
    struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type type,
    int64_t K
) {
    switch (type) {
        case GGML_TYPE_Q4_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=q4_k")   : NULL;
        case GGML_TYPE_Q5_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=q5_k")   : NULL;
        case GGML_TYPE_Q6_K:   return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=q6_k")   : NULL;
        case GGML_TYPE_IQ4_XS: return ((K & 255) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=iq4_xs") : NULL;
        case GGML_TYPE_Q8_0:   return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=q8_0")   : NULL;
        case GGML_TYPE_Q4_0:   return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=q4_0")   : NULL;
        case GGML_TYPE_MXFP4:  return ((K &  31) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=mxfp4")  : NULL;
        case GGML_TYPE_NVFP4:  return ((K &  63) == 0) ? SPASM_KD(bctx, "mmi_q8_1_w32_grp", "QUANT=nvfp4")  : NULL;
        default: return NULL;
    }
}

static enum ggml_status op_mul_mat_id_portable(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * as,
    const struct ggml_tensor * b,
    const struct ggml_tensor * ids,
    struct ggml_tensor * dst,
    const struct ggml_tensor * wscale,
    bool * out_wscale_folded
) {
    const int64_t K         = as->ne[0];
    const int64_t M         = as->ne[1];
    const int64_t n_experts = as->ne[2];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tok     = ids->ne[1];
    const uint64_t base_a   = tensor_va(as);
    const uint64_t base_b   = tensor_va(b);
    const uint64_t base_ids = tensor_va(ids);
    const uint64_t base_c   = tensor_va(dst);
    const bool can_fold_wscale = (wscale != NULL) &&
        (as->type == GGML_TYPE_NVFP4) &&
        (wscale->type == GGML_TYPE_F32) &&
        !(wscale->ne[0] == M && wscale->ne[1] == n_experts) &&
        (ggml_nelements(wscale) == n_experts) &&
        (wscale->nb[0] == sizeof(float));
    const uint64_t wscale_va = can_fold_wscale ? tensor_va(wscale) : 0u;

    // Wave64 (GCN 5 / Vega) native FP16x2 + Direct-F32 MoE Fast Path:
    // - Grouped prefill (`mmi_fp16x2_w64_64x32` + cached `moe_group_ids` TILE_SHIFT=5):
    //   1x weight reads per expert tile + 2x-rate packed FP16x2 FMA + dynamic n_cols skip.
    // - Decode (`mmi_f32_w64_gemv`): direct F32 register-resident GEMV, zero activation quantization.
    if (arch_has_fp16_2x(bctx->dev_ctx->arch) &&
        !arch_has_gpu_dot4(bctx->dev_ctx->arch) &&
        arch_native_wave_size(bctx->dev_ctx->arch) == 64u &&
        b->nb[0] == sizeof(float) &&
        dst->nb[0] == sizeof(float) &&
        as->nb[1] <= (size_t)UINT32_MAX &&
        as->nb[2] <= (size_t)UINT32_MAX &&
        b->nb[1]  <= (size_t)UINT32_MAX &&
        b->nb[2]  <= (size_t)UINT32_MAX &&
        dst->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[2] <= (size_t)UINT32_MAX &&
        ids->nb[0] <= (size_t)UINT32_MAX &&
        ids->nb[1] <= (size_t)UINT32_MAX) {
        const int64_t total_pairs = n_tok * n_used;
        const uint32_t nb11_eff = (b->ne[1] == 1) ? 0u : (uint32_t)b->nb[1];
        struct spasm_kslot * w64_grp = (n_tok >= 4 && total_pairs * 2 >= n_experts &&
            n_experts >= 1 && n_experts <= 512 &&
            n_tok <= 65535 && n_used <= 65535 &&
            as->nb[1] <= (size_t)(UINT32_MAX / 64u))
            ? select_w64_mmi_64x32_kernel(bctx, as->type, K)
            : NULL;
        if (w64_grp != NULL) {
            const uint64_t b_span = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] +
                                    (uint64_t)(b->ne[1] - 1) * (uint64_t)nb11_eff +
                                    (uint64_t)K * 4u;
            const uint64_t c_span = (uint64_t)(n_tok - 1) * (uint64_t)dst->nb[2] +
                                    (uint64_t)(n_used - 1) * (uint64_t)dst->nb[1] +
                                    (uint64_t)M * 4u;
            int64_t max_tiles = (n_experts + 1) + (total_pairs / 32);
            if (max_tiles > total_pairs) {
                max_tiles = total_pairs;
            }
            if (max_tiles <= 65535 &&
                b_span <= (uint64_t)UINT32_MAX &&
                c_span <= (uint64_t)UINT32_MAX) {
                const size_t tiles_bytes = (size_t)max_tiles * 256u;
                if (ensure_q8_1_scratch(bctx, tiles_bytes)) {
                    const uint64_t ptr_tiles = bctx->q8_1_scratch_va;
                    const bool tiles_hit = bctx->moe_tiles_valid &&
                        bctx->moe_tiles_ids_lo    == base_ids &&
                        bctx->moe_tiles_ids_nb0   == (uint32_t)ids->nb[0] &&
                        bctx->moe_tiles_ids_nb1   == (uint32_t)ids->nb[1] &&
                        bctx->moe_tiles_n_used    == (uint32_t)n_used &&
                        bctx->moe_tiles_n_tok     == (uint32_t)n_tok &&
                        bctx->moe_tiles_n_mats    == (uint32_t)n_experts &&
                        bctx->moe_tiles_cols      == 32u &&
                        bctx->moe_tiles_max_tiles == (uint32_t)max_tiles;
                    if (!tiles_hit) {
                        bctx->q8_1_valid = false;
                        bctx->moe_tiles_valid = false;
                        const uint32_t n_used_mul = (n_used >= 2)
                            ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                            : 0u;
                        struct ka_moe_group gka = {
                            .ptr_ids     = base_ids,
                            .ptr_tiles   = ptr_tiles,
                            .ids_nb0     = (uint32_t)ids->nb[0],
                            .ids_nb1     = (uint32_t)ids->nb[1],
                            .n_used      = (uint32_t)n_used,
                            .n_tok       = (uint32_t)n_tok,
                            .n_mats      = (uint32_t)n_experts,
                            .max_tiles   = (uint32_t)max_tiles,
                            .n_used_mul  = n_used_mul,
                            .total_pairs = (uint32_t)total_pairs,
                            .pad         = {0u, 0u, 0u, 0u},
                        };
                        bctx->next_no_barrier = false;
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=5"),
                            256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &gka, sizeof(gka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            bctx->moe_tiles_valid = false;
                            return st;
                        }
                        const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                                                  (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
                        bctx->moe_tiles_valid     = true;
                        bctx->moe_tiles_ids_lo    = base_ids;
                        bctx->moe_tiles_ids_hi    = base_ids + ids_span;
                        bctx->moe_tiles_ids_nb0   = (uint32_t)ids->nb[0];
                        bctx->moe_tiles_ids_nb1   = (uint32_t)ids->nb[1];
                        bctx->moe_tiles_n_used    = (uint32_t)n_used;
                        bctx->moe_tiles_n_tok     = (uint32_t)n_tok;
                        bctx->moe_tiles_n_mats    = (uint32_t)n_experts;
                        bctx->moe_tiles_cols      = 32u;
                        bctx->moe_tiles_max_tiles = (uint32_t)max_tiles;
                    }
                    struct ka_mmi_w64_64x32 mka = {
                        .ptr_a      = base_a,
                        .ptr_b      = base_b,
                        .ptr_c      = base_c,
                        .ptr_tiles  = ptr_tiles,
                        .k          = (uint32_t)K,
                        .nb01       = (uint32_t)as->nb[1],
                        .nb02       = (uint32_t)as->nb[2],
                        .nb11       = nb11_eff,
                        .nb12       = (uint32_t)b->nb[2],
                        .nb1        = (uint32_t)dst->nb[1],
                        .nb2        = (uint32_t)dst->nb[2],
                        .m          = (uint32_t)M,
                        .n_experts  = (uint32_t)n_experts,
                        .pad0       = 0u,
                        .ptr_wscale = wscale_va,
                    };
                    if (out_wscale_folded && can_fold_wscale) {
                        *out_wscale_folded = true;
                    }
                    if (!tiles_hit) {
                        bctx->next_no_barrier = false;
                    }
                    return dispatch_async(
                        bctx, w64_grp,
                        (uint32_t)(((M + 63) / 64) * 128), (uint32_t)max_tiles, 1u,
                        128u, 1u, 1u,
                        0u, &mka, sizeof(mka)
                    );
                }
            }
        }

        struct spasm_kslot * w64_gemv = select_w64_mmi_gemv_kernel(bctx, as->type, K);
        if (w64_gemv != NULL) {
            const uint32_t gx = (uint32_t)(((M + 7) / 8) * 128);
            for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
                const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
                struct ka_mul_mat_id ka = {
                    .ptr_a   = base_a,
                    .ptr_b   = base_b   + (uint64_t)t0 * b->nb[2],
                    .ptr_c   = base_c   + (uint64_t)t0 * dst->nb[2],
                    .k       = (uint32_t)K,
                    .nb01    = (uint32_t)as->nb[1],
                    .nb02    = (uint32_t)as->nb[2],
                    .nb11    = nb11_eff,
                    .nb12    = (uint32_t)b->nb[2],
                    .nb1     = (uint32_t)dst->nb[1],
                    .nb2     = (uint32_t)dst->nb[2],
                    .ids_nb0 = (uint32_t)ids->nb[0],
                    .m       = (uint32_t)M,
                    .ids_nb1    = (uint32_t)ids->nb[1],
                    .ptr_ids    = base_ids + (uint64_t)t0 * ids->nb[1],
                    .ptr_wscale = wscale_va,
                };
                if (out_wscale_folded && can_fold_wscale) {
                    *out_wscale_folded = true;
                }
                enum ggml_status st = dispatch_async(
                    bctx, w64_gemv,
                    gx, (uint32_t)n_used, t_chunk,
                    128u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    // Wave32 GPU DP4A (e.g. NVIDIA Turing sm75) Expert-Grouped MoE Prefill Fast Path:
    // Uses `moe_group_ids` (TILE_SHIFT=5) + `quantize_q8_1` + `mmi_q8_1_w32_grp` (64x32 DP4A),
    // caching BOTH `moe_tiles` (at scratch[0..tiles_bytes)) and `q8_1` (at scratch[qs_off..total))
    // across `ffn_gate_exps` -> `ffn_up_exps` -> `ffn_down_exps`!
    if (arch_has_gpu_dot4(bctx->dev_ctx->arch) &&
        arch_native_wave_size(bctx->dev_ctx->arch) == 32u &&
        n_tok >= 4 && (n_tok * n_used) * 2 >= n_experts &&
        n_experts >= 1 && n_experts <= 512 &&
        n_tok <= 65535 && n_used <= 65535 &&
        b->nb[0] == sizeof(float) &&
        dst->nb[0] == sizeof(float) &&
        (arch_has_unaligned_vec4(bctx->dev_ctx->arch) ||
         ((as->type != GGML_TYPE_Q4_K && as->type != GGML_TYPE_Q5_K) ||
          ((base_a | as->nb[1] | as->nb[2]) & 15u) == 0u)) &&
        as->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        as->nb[2] <= (size_t)UINT32_MAX &&
        b->nb[1]  <= (size_t)UINT32_MAX &&
        b->nb[2]  <= (size_t)UINT32_MAX &&
        dst->nb[1] <= (size_t)UINT32_MAX &&
        dst->nb[2] <= (size_t)UINT32_MAX &&
        ids->nb[0] <= (size_t)UINT32_MAX &&
        ids->nb[1] <= (size_t)UINT32_MAX) {
        struct spasm_kslot * w32_grp = select_w32_mmi_q8_1_grp_kernel(bctx, as->type, K);
        if (w32_grp != NULL) {
            const int64_t total_pairs = n_tok * n_used;
            int64_t max_tiles = (n_experts + 1) + (total_pairs / 32);
            if (max_tiles > total_pairs) {
                max_tiles = total_pairs;
            }
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint64_t total_cols = (uint64_t)n_tok * (uint64_t)b->ne[1];
            const uint64_t qs_bytes_u64 = total_cols * (uint64_t)K;
            const uint64_t ds_bytes_u64 = total_cols * (uint64_t)n_blks * 8ULL;
            const uint64_t c_span = (uint64_t)(n_tok - 1) * (uint64_t)dst->nb[2] +
                                    (uint64_t)(n_used - 1) * (uint64_t)dst->nb[1] +
                                    (uint64_t)M * 4u;
            if (max_tiles <= 65535 &&
                qs_bytes_u64 <= (uint64_t)UINT32_MAX &&
                ds_bytes_u64 <= (uint64_t)UINT32_MAX &&
                c_span <= (uint64_t)UINT32_MAX) {
                const size_t tiles_bytes = (size_t)max_tiles * 256u;
                const size_t qs_off = (tiles_bytes + 255u) & ~(size_t)255u;
                const size_t ds_off = (qs_off + (size_t)qs_bytes_u64 + 255u) & ~(size_t)255u;
                const size_t total_scratch = ds_off + (size_t)ds_bytes_u64;
                if (ensure_q8_1_scratch(bctx, total_scratch)) {
                    const uint64_t ptr_tiles = bctx->q8_1_scratch_va;
                    const uint64_t ptr_qs    = bctx->q8_1_scratch_va + (uint64_t)qs_off;
                    const uint64_t ptr_ds    = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                    const bool tiles_hit = bctx->moe_tiles_valid &&
                        bctx->moe_tiles_ids_lo    == base_ids &&
                        bctx->moe_tiles_ids_nb0   == (uint32_t)ids->nb[0] &&
                        bctx->moe_tiles_ids_nb1   == (uint32_t)ids->nb[1] &&
                        bctx->moe_tiles_n_used    == (uint32_t)n_used &&
                        bctx->moe_tiles_n_tok     == (uint32_t)n_tok &&
                        bctx->moe_tiles_n_mats    == (uint32_t)n_experts &&
                        bctx->moe_tiles_cols      == 32u &&
                        bctx->moe_tiles_max_tiles == (uint32_t)max_tiles;
                    const bool q8_hit = tiles_hit && bctx->q8_1_valid && bctx->q8_1_mode == 2u &&
                        bctx->q8_1_src_lo == base_b &&
                        bctx->q8_1_k      == (uint32_t)K &&
                        bctx->q8_1_n      == (uint32_t)b->ne[1] &&
                        bctx->q8_1_ne12   == (uint32_t)n_tok &&
                        bctx->q8_1_nb11   == (uint32_t)b->nb[1] &&
                        bctx->q8_1_nb12   == (uint32_t)b->nb[2];
                    if (!tiles_hit) {
                        bctx->moe_tiles_valid = false;
                        bctx->q8_1_valid = false;
                        const uint32_t n_used_mul = (n_used >= 2)
                            ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                            : 0u;
                        struct ka_moe_group gka = {
                            .ptr_ids     = base_ids,
                            .ptr_tiles   = ptr_tiles,
                            .ids_nb0     = (uint32_t)ids->nb[0],
                            .ids_nb1     = (uint32_t)ids->nb[1],
                            .n_used      = (uint32_t)n_used,
                            .n_tok       = (uint32_t)n_tok,
                            .n_mats      = (uint32_t)n_experts,
                            .max_tiles   = (uint32_t)max_tiles,
                            .n_used_mul  = n_used_mul,
                            .total_pairs = (uint32_t)total_pairs,
                            .pad         = {0u, 0u, 0u, 0u},
                        };
                        bctx->next_no_barrier = false;
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=5"),
                            256u, 1u, 1u,
                            256u, 1u, 1u,
                            0u, &gka, sizeof(gka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                                                  (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
                        bctx->moe_tiles_valid     = true;
                        bctx->moe_tiles_ids_lo    = base_ids;
                        bctx->moe_tiles_ids_hi    = base_ids + ids_span;
                        bctx->moe_tiles_ids_nb0   = (uint32_t)ids->nb[0];
                        bctx->moe_tiles_ids_nb1   = (uint32_t)ids->nb[1];
                        bctx->moe_tiles_n_used    = (uint32_t)n_used;
                        bctx->moe_tiles_n_tok     = (uint32_t)n_tok;
                        bctx->moe_tiles_n_mats    = (uint32_t)n_experts;
                        bctx->moe_tiles_cols      = 32u;
                        bctx->moe_tiles_max_tiles = (uint32_t)max_tiles;
                    }
                    if (!q8_hit) {
                        bctx->q8_1_valid = false;
                        struct ka_quantize_q8_1 qka = {
                            .ptr_src = base_b,
                            .ptr_qs  = ptr_qs,
                            .ptr_ds  = ptr_ds,
                            .n_blks  = n_blks,
                            .nb11    = (uint32_t)b->nb[1],
                            .nb12    = (uint32_t)b->nb[2],
                            .n_cols  = (uint32_t)b->ne[1],
                            .k_bytes = (uint32_t)K,
                            .pad     = 0u,
                        };
                        const uint32_t q_gx = ((n_blks + 31u) / 32u) * 128u;
                        /* If moe_group_ids just ran, [0..tiles_bytes) and [qs_off..total) are disjoint! */
                        bctx->next_no_barrier = !tiles_hit;
                        enum ggml_status st = dispatch_async(
                            bctx, SPASM_K(bctx, "quantize_q8_1"),
                            q_gx, (uint32_t)b->ne[1], (uint32_t)n_tok,
                            128u, 1u, 1u,
                            0u, &qka, sizeof(qka)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        uint64_t span = (uint64_t)ggml_nbytes(b);
                        if (b->ne[1] > 1) {
                            uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                            if (s1 > span) span = s1;
                        }
                        if (n_tok > 1) {
                            uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                            if (s2 > span) span = s2;
                        }
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_mode   = 2u;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)b->ne[1];
                        bctx->q8_1_ne12   = (uint32_t)n_tok;
                        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                    }
                    struct ka_mmi_q8_1_w32_grp mka = {
                        .ptr_a        = base_a,
                        .ptr_qs       = ptr_qs,
                        .ptr_ds       = ptr_ds,
                        .ptr_c        = base_c,
                        .ptr_tiles    = ptr_tiles,
                        .k            = (uint32_t)K,
                        .nb01         = (uint32_t)as->nb[1],
                        .nb02         = (uint32_t)as->nb[2],
                        .nb1          = (uint32_t)dst->nb[1],
                        .nb2          = (uint32_t)dst->nb[2],
                        .m            = (uint32_t)M,
                        .n_experts    = (uint32_t)n_experts,
                        .b_ne1        = (uint32_t)b->ne[1],
                        .b_col_stride = (b->ne[1] == 1) ? 0u : 1u,
                        .pad0         = 0u,
                        .ptr_wscale   = wscale_va,
                    };
                    if (out_wscale_folded && can_fold_wscale) {
                        *out_wscale_folded = true;
                    }
                    if (!tiles_hit || !q8_hit) {
                        bctx->next_no_barrier = false;
                    }
                    return dispatch_async(
                        bctx, w32_grp,
                        (uint32_t)(((M + 63) / 64) * 128), (uint32_t)max_tiles, 1u,
                        128u, 1u, 1u,
                        0u, &mka, sizeof(mka)
                    );
                }
            }
        }
    }

    // CPU Expert-Grouped VNNI Fast Path (both Q8_K and Q8_1):
    // Reads host `ids` directly (CpuQueue is synchronous), buckets active pairs by expert into
    // 1..8-column tiles so each expert weight row is unpacked ONCE per tile, and caches quantized B
    // across `ffn_gate_exps` -> `ffn_up_exps`!
    const bool can_cpu_grp =
        arch_is_portable(bctx->dev_ctx->arch) &&
        n_experts >= 1 && n_experts <= 4096 &&
        b->nb[0] == sizeof(float) &&
        dst->nb[0] == sizeof(float) &&
        (dst->nb[1] & 3u) == 0u &&
        (dst->nb[2] & 3u) == 0u &&
        as->nb[1] <= (size_t)UINT32_MAX &&
        as->nb[2] <= (size_t)UINT32_MAX &&
        b->nb[1]  <= (size_t)UINT32_MAX &&
        b->nb[2]  <= (size_t)UINT32_MAX;

    if (can_cpu_grp) {
        struct spasm_kslot * q8k_grp = ((K & 255) == 0) ? select_portable_mmi_q8_k_grp_kernel(bctx, as->type, false) : NULL;
        struct spasm_kslot * q81_grp = NULL;
        if (q8k_grp == NULL && ((K & 31) == 0) && (as->type != GGML_TYPE_NVFP4 || (K & 63) == 0)) {
            q81_grp = select_portable_mmi_q8_1_grp_kernel(bctx, as->type, false);
        }
        if (q8k_grp != NULL || q81_grp != NULL) {
            const uint64_t max_dst_off = ((uint64_t)(n_tok - 1) * dst->nb[2] + (uint64_t)(n_used - 1) * dst->nb[1]) / 4u + (uint64_t)M;
            if (max_dst_off <= (uint64_t)UINT32_MAX) {
                const uint32_t mm_gx = (((uint32_t)M + 3u) / 4u) * 32u;
                bctx->graph_skip_replay_capture = true;
                const bool can_cache = (n_tok <= 65535);
                const uint8_t want_mode = (q8k_grp != NULL) ? 1u : 0u;
                uint32_t stack_tiles[512 * 20];

                for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
                    const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
                    uint32_t * heap_tiles = NULL;
                    const int n_tiles = build_cpu_mmi_expert_tiles(
                        ids, dst, M, n_experts, b->ne[1], t0, t_chunk,
                        &heap_tiles, stack_tiles, 512u
                    );
                    if (n_tiles < 0) {
                        goto fallback_ungrouped;
                    }
                    if (n_tiles == 0) {
                        continue;
                    }
                    const uint32_t * tiles_ptr = heap_tiles ? heap_tiles : stack_tiles;
                    const size_t total_cols = (size_t)t_chunk * (size_t)b->ne[1];
                    const bool cache_hit = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == want_mode &&
                        bctx->q8_1_src_lo == base_b &&
                        bctx->q8_1_k      == (uint32_t)K &&
                        bctx->q8_1_n      == (uint32_t)b->ne[1] &&
                        bctx->q8_1_ne12   == (uint32_t)n_tok &&
                        bctx->q8_1_nb11   == (uint32_t)b->nb[1] &&
                        bctx->q8_1_nb12   == (uint32_t)b->nb[2];

                    if (q8k_grp != NULL) {
                        const uint32_t n_sbs  = (uint32_t)(K / 256);
                        const uint32_t q_gx   = n_sbs * 32u;
                        const size_t qs_bytes = total_cols * (size_t)K;
                        const size_t d_off    = (qs_bytes + 255u) & ~(size_t)255u;
                        const size_t d_bytes  = total_cols * (size_t)n_sbs * 4u;
                        const size_t bs_off   = (d_off + d_bytes + 255u) & ~(size_t)255u;
                        const size_t bs_bytes = total_cols * (size_t)n_sbs * 64u;
                        if (!ensure_q8_1_scratch(bctx, bs_off + bs_bytes)) {
                            free(heap_tiles);
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                        const uint64_t ptr_d  = bctx->q8_1_scratch_va + (uint64_t)d_off;
                        const uint64_t ptr_bs = bctx->q8_1_scratch_va + (uint64_t)bs_off;
                        if (!cache_hit) {
                            bctx->q8_1_valid = false;
                            bctx->q8_1_mode  = 0u;
                            bctx->moe_tiles_valid = false;
                            struct ka_quantize_q8_k qka = {
                                .ptr_src   = base_b + (uint64_t)t0 * b->nb[2],
                                .ptr_qs    = ptr_qs,
                                .ptr_d     = ptr_d,
                                .ptr_bsums = ptr_bs,
                                .n_sbs     = n_sbs,
                                .nb11      = (uint32_t)b->nb[1],
                                .nb12      = (uint32_t)b->nb[2],
                                .n_cols    = (uint32_t)b->ne[1],
                                .k_bytes   = (uint32_t)K,
                                .pad       = 0u,
                            };
                            bctx->next_no_barrier = false;
                            enum ggml_status st = dispatch_async(
                                bctx, SPASM_K(bctx, "quantize_q8_k"),
                                q_gx, (uint32_t)b->ne[1], t_chunk,
                                32u, 1u, 1u,
                                0u, &qka, sizeof(qka)
                            );
                            if (st != GGML_STATUS_SUCCESS) { free(heap_tiles); return st; }
                            if (can_cache) {
                                uint64_t span = (uint64_t)ggml_nbytes(b);
                                if (b->ne[1] > 1) {
                                    uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                                    if (s1 > span) span = s1;
                                }
                                if (n_tok > 1) {
                                    uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                                    if (s2 > span) span = s2;
                                }
                                bctx->q8_1_valid  = true;
                                bctx->q8_1_mode   = 1u;
                                bctx->q8_1_src_lo = base_b;
                                bctx->q8_1_src_hi = base_b + span;
                                bctx->q8_1_k      = (uint32_t)K;
                                bctx->q8_1_n      = (uint32_t)b->ne[1];
                                bctx->q8_1_ne12   = (uint32_t)n_tok;
                                bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                                bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                            }
                        }
                        struct ka_mm_q8_k_mmi_grp mka = {
                            .ptr_a     = base_a,
                            .ptr_qs    = ptr_qs,
                            .ptr_d     = ptr_d,
                            .ptr_bsums = ptr_bs,
                            .ptr_c     = base_c + (uint64_t)t0 * dst->nb[2],
                            .ptr_tiles = (uint64_t)(uintptr_t)tiles_ptr,
                            .k         = (uint32_t)K,
                            .nb01      = (uint32_t)as->nb[1],
                            .nb02      = (uint32_t)as->nb[2],
                            .m         = (uint32_t)M,
                            .ptr_a_up  = 0u,
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, q8k_grp,
                            mm_gx, (uint32_t)n_tiles, 1u,
                            32u, 1u, 1u,
                            0u, &mka, sizeof(mka)
                        );
                        free(heap_tiles);
                        if (st != GGML_STATUS_SUCCESS) return st;
                    } else {
                        const uint32_t n_blks = (uint32_t)(K / 32);
                        const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
                        const size_t qs_bytes = total_cols * (size_t)K;
                        const size_t ds_off   = (qs_bytes + 255u) & ~(size_t)255u;
                        const size_t ds_bytes = total_cols * (size_t)n_blks * 8u;
                        if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
                            free(heap_tiles);
                            return GGML_STATUS_ALLOC_FAILED;
                        }
                        const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                        const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                        if (!cache_hit) {
                            bctx->q8_1_valid = false;
                            bctx->q8_1_mode  = 0u;
                            bctx->moe_tiles_valid = false;
                            struct ka_quantize_q8_1 qka = {
                                .ptr_src = base_b + (uint64_t)t0 * b->nb[2],
                                .ptr_qs  = ptr_qs,
                                .ptr_ds  = ptr_ds,
                                .n_blks  = n_blks,
                                .nb11    = (uint32_t)b->nb[1],
                                .nb12    = (uint32_t)b->nb[2],
                                .n_cols  = (uint32_t)b->ne[1],
                                .k_bytes = (uint32_t)K,
                                .pad     = 0u,
                            };
                            bctx->next_no_barrier = false;
                            enum ggml_status st = dispatch_async(
                                bctx, SPASM_K(bctx, "quantize_q8_1"),
                                q_gx, (uint32_t)b->ne[1], t_chunk,
                                128u, 1u, 1u,
                                0u, &qka, sizeof(qka)
                            );
                            if (st != GGML_STATUS_SUCCESS) { free(heap_tiles); return st; }
                            if (can_cache) {
                                uint64_t span = (uint64_t)ggml_nbytes(b);
                                if (b->ne[1] > 1) {
                                    uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                                    if (s1 > span) span = s1;
                                }
                                if (n_tok > 1) {
                                    uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                                    if (s2 > span) span = s2;
                                }
                                bctx->q8_1_valid  = true;
                                bctx->q8_1_mode   = 0u;
                                bctx->q8_1_src_lo = base_b;
                                bctx->q8_1_src_hi = base_b + span;
                                bctx->q8_1_k      = (uint32_t)K;
                                bctx->q8_1_n      = (uint32_t)b->ne[1];
                                bctx->q8_1_ne12   = (uint32_t)n_tok;
                                bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                                bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                            }
                        }
                        struct ka_mm_q8_1_mmi_grp mka = {
                            .ptr_a     = base_a,
                            .ptr_qs    = ptr_qs,
                            .ptr_ds    = ptr_ds,
                            .ptr_c     = base_c + (uint64_t)t0 * dst->nb[2],
                            .ptr_tiles = (uint64_t)(uintptr_t)tiles_ptr,
                            .k         = (uint32_t)K,
                            .nb01      = (uint32_t)as->nb[1],
                            .nb02      = (uint32_t)as->nb[2],
                            .m         = (uint32_t)M,
                            .ptr_a_up  = 0u,
                        };
                        enum ggml_status st = dispatch_async(
                            bctx, q81_grp,
                            mm_gx, (uint32_t)n_tiles, 1u,
                            32u, 1u, 1u,
                            0u, &mka, sizeof(mka)
                        );
                        free(heap_tiles);
                        if (st != GGML_STATUS_SUCCESS) return st;
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

fallback_ungrouped:
    ;
    struct spasm_kslot * basic_kern = NULL;
    switch (as->type) {
        case GGML_TYPE_F32:  basic_kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=0,IS_ID=1"); break;
        case GGML_TYPE_F16:  basic_kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=1,IS_ID=1"); break;
        case GGML_TYPE_BF16: basic_kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=2,IS_ID=1"); break;
        case GGML_TYPE_Q4_0: basic_kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=3,IS_ID=1"); break;
        case GGML_TYPE_Q8_0: basic_kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=4,IS_ID=1"); break;
        default: break;
    }
    if (basic_kern != NULL) {
        const uint32_t gx = (uint32_t)M * 32u;
        const uint32_t nb11_eff = (b->ne[1] == 1) ? 0u : (uint32_t)b->nb[1];
        for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
            const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
            struct ka_mul_mat_id ka = {
                .ptr_a   = base_a,
                .ptr_b   = base_b   + (uint64_t)t0 * b->nb[2],
                .ptr_c   = base_c   + (uint64_t)t0 * dst->nb[2],
                .k       = (uint32_t)K,
                .nb01    = (uint32_t)as->nb[1],
                .nb02    = (uint32_t)as->nb[2],
                .nb11    = nb11_eff,
                .nb12    = (uint32_t)b->nb[2],
                .nb1     = (uint32_t)dst->nb[1],
                .nb2     = (uint32_t)dst->nb[2],
                .ids_nb0 = (uint32_t)ids->nb[0],
                .m       = (uint32_t)M,
                .ids_nb1    = (uint32_t)ids->nb[1],
                .ptr_ids    = base_ids + (uint64_t)t0 * ids->nb[1],
                .ptr_wscale = 0u,
            };
            enum ggml_status st = dispatch_async(
                bctx, basic_kern,
                gx, (uint32_t)n_used, t_chunk,
                32u, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * q8_1_kern = select_portable_mmi_q8_1_kernel(bctx, as->type);
    if (q8_1_kern == NULL) {
        return GGML_STATUS_FAILED;
    }

    const uint32_t n_blks = (uint32_t)(K / 32);
    const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
    const uint32_t mm_gx  = (((uint32_t)M + 3u) / 4u) * 32u;
    const uint64_t lut_va = iq_lut_va_for_type(bctx->dev_ctx, as->type);

    const bool can_cache = (n_tok <= 65535);
    for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
        const uint32_t t_chunk  = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
        const size_t total_cols = (size_t)t_chunk * (size_t)b->ne[1];
        const size_t qs_bytes   = total_cols * (size_t)K;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = total_cols * (size_t)n_blks * 8u;
        if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        const uint64_t ptr_qs = bctx->q8_1_scratch_va;
        const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
        const bool cache_hit = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == 0u &&
            bctx->q8_1_src_lo == base_b &&
            bctx->q8_1_k      == (uint32_t)K &&
            bctx->q8_1_n      == (uint32_t)b->ne[1] &&
            bctx->q8_1_ne12   == (uint32_t)n_tok &&
            bctx->q8_1_nb11   == (uint32_t)b->nb[1] &&
            bctx->q8_1_nb12   == (uint32_t)b->nb[2];
        if (!cache_hit) {
            bctx->q8_1_valid = false;
            bctx->q8_1_mode  = 0u;
            bctx->moe_tiles_valid = false;

            struct ka_quantize_q8_1 qka = {
                .ptr_src = base_b + (uint64_t)t0 * b->nb[2],
                .ptr_qs  = ptr_qs,
                .ptr_ds  = ptr_ds,
                .n_blks  = n_blks,
                .nb11    = (uint32_t)b->nb[1],
                .nb12    = (uint32_t)b->nb[2],
                .n_cols  = (uint32_t)b->ne[1],
                .k_bytes = (uint32_t)K,
                .pad     = 0u,
            };
            bctx->next_no_barrier = false;
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "quantize_q8_1"),
                q_gx, (uint32_t)b->ne[1], t_chunk,
                128u, 1u, 1u,
                0u, &qka, sizeof(qka)
            );
            if (st != GGML_STATUS_SUCCESS) return st;
            if (can_cache) {
                uint64_t span = (uint64_t)ggml_nbytes(b);
                if (b->ne[1] > 1) {
                    uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                    if (s1 > span) span = s1;
                }
                if (n_tok > 1) {
                    uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                    if (s2 > span) span = s2;
                }
                bctx->q8_1_valid  = true;
                bctx->q8_1_mode   = 0u;
                bctx->q8_1_src_lo = base_b;
                bctx->q8_1_src_hi = base_b + span;
                bctx->q8_1_k      = (uint32_t)K;
                bctx->q8_1_n      = (uint32_t)b->ne[1];
                bctx->q8_1_ne12   = (uint32_t)n_tok;
                bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                bctx->q8_1_nb12   = (uint32_t)b->nb[2];
            }
        }

        struct ka_mul_mat_id_q8_1 mka = {
            .ptr_a        = base_a,
            .ptr_qs       = ptr_qs,
            .ptr_ds       = ptr_ds,
            .ptr_c        = base_c + (uint64_t)t0 * dst->nb[2],
            .k            = (uint32_t)K,
            .nb01         = (uint32_t)as->nb[1],
            .nb02         = (uint32_t)as->nb[2],
            .nb1          = (uint32_t)dst->nb[1],
            .nb2          = (uint32_t)dst->nb[2],
            .ids_nb0      = (uint32_t)ids->nb[0],
            .m            = (uint32_t)M,
            .b_ne1        = (uint32_t)b->ne[1],
            .ptr_ids      = base_ids + (uint64_t)t0 * ids->nb[1],
            .ids_nb1      = (uint32_t)ids->nb[1],
            .b_col_stride = (b->ne[1] == 1) ? 0u : 1u,
            .ptr_bias     = 0u,
            .bias_nb1     = 0u,
            .pad_bias     = 0u,
            .ptr_lut      = lut_va,
        };
        enum ggml_status st = dispatch_async(
            bctx, q8_1_kern,
            mm_gx, (uint32_t)n_used, t_chunk,
            32u, 1u, 1u,
            0u, &mka, sizeof(mka)
        );
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_mul_mat_id_ex(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * mmid_node,
    struct ggml_tensor * dst,
    const struct ggml_tensor * bias,
    const struct ggml_tensor * scale,
    bool * out_wscale_folded
) {
    if (out_wscale_folded) {
        *out_wscale_folded = false;
    }
    const struct ggml_tensor * as  = mmid_node->src[0];
    const struct ggml_tensor * b   = mmid_node->src[1];
    const struct ggml_tensor * ids = mmid_node->src[2];

    const int64_t K      = as->ne[0];
    const int64_t M      = as->ne[1];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];

    if (M == 0 || n_used == 0 || n_tok == 0) {
        return GGML_STATUS_SUCCESS;
    }

    struct ggml_tensor b_tmp;
    if (b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16) {
        const size_t n_elem = (size_t)ggml_nelements(b);
        if (!ensure_src1_f32_scratch(bctx, n_elem * sizeof(float))) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        bctx->next_no_barrier = false;
        bctx->q8_1_valid = false;
        struct spasm_kslot * cvt_k = (b->type == GGML_TYPE_F16) ? SPASM_KD(bctx, "cpy_scalar", "OP=f16_f32") : SPASM_KD(bctx, "cpy_scalar", "OP=bf16_f32");
        b_tmp       = *b;
        b_tmp.type  = GGML_TYPE_F32;
        b_tmp.data  = (void *)(uintptr_t)bctx->src1_f32_scratch_va;
        b_tmp.nb[0] = sizeof(float);
        b_tmp.nb[1] = b_tmp.nb[0] * (size_t)b->ne[0];
        b_tmp.nb[2] = b_tmp.nb[1] * (size_t)b->ne[1];
        b_tmp.nb[3] = b_tmp.nb[2] * (size_t)b->ne[2];
        enum ggml_status st = dispatch_cpy_like_3d(
            bctx, cvt_k,
            tensor_va(b), bctx->src1_f32_scratch_va,
            b->ne[0], b->ne[1], b->ne[2], b->ne[3],
            b->nb[0], b->nb[1], b->nb[2], b->nb[3],
            b_tmp.nb[0], b_tmp.nb[1], b_tmp.nb[2], b_tmp.nb[3]
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        b = &b_tmp;
    }

    const uint64_t base_a   = tensor_va(as);
    const uint64_t base_b   = tensor_va(b);
    const uint64_t base_ids = tensor_va(ids);
    const uint64_t base_c   = tensor_va(dst);

    if (!arch_is_rdna(bctx->dev_ctx->arch)) {
        return op_mul_mat_id_portable(bctx, as, b, ids, dst, mmid_node->src[3], out_wscale_folded);
    }

    /* Expert-grouped FP16/BF16/INT8 WMMA prefill path */
    int64_t wmma_max_tiles = 0;
    struct spasm_kslot * wmma32_kern = select_mmid_wmma32_kernel(bctx, mmid_node, as, b, ids, dst, &wmma_max_tiles);
    if (wmma32_kern != NULL) {
        const int64_t n_mats = as->ne[2];
        const int64_t total_pairs = n_tok * n_used;

        /* 64x64 INT8 WMMA + Q8_1 fast path for IQ2_S/IQ2_XS/IQ2_XXS/IQ3_XXS/IQ3_S/IQ1_M.
         * Uses coalesced K=256 superblock LDS staging, global GL2-cached IQ LUTs, and
         * dynamic n_cols wave/half-skip so sparse MoEs pay 1x weight reads with <=16N WMMA cost. */
        struct spasm_kslot * iq64_kern = NULL;
        if (bias == NULL && b->ne[1] <= 64 && (K % 256) == 0) {
            switch (as->type) {
                case GGML_TYPE_IQ2_S:   iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq2_s_q8_1_wmma64");   break;
                case GGML_TYPE_IQ2_XS:  iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq2_xs_q8_1_wmma64");  break;
                case GGML_TYPE_IQ2_XXS: iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq2_xxs_q8_1_wmma64"); break;
                case GGML_TYPE_IQ3_XXS: iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq3_xxs_q8_1_wmma64"); break;
                case GGML_TYPE_IQ3_S:   iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq3_s_q8_1_wmma64");   break;
                case GGML_TYPE_IQ1_M:   iq64_kern = SPASM_KMM(bctx, "mul_mat_id_iq1_m_q8_1_wmma64");   break;
                default: break;
            }
        }
        if (iq64_kern != NULL) {
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint64_t total_cols = (uint64_t)n_tok * (uint64_t)b->ne[1];
            const uint64_t qs_bytes_u64 = total_cols * (uint64_t)K;
            const uint64_t ds_bytes_u64 = total_cols * (uint64_t)n_blks * 8ULL;
            int64_t max_tiles64 = (n_mats + 1) + (total_pairs / 64);
            if (max_tiles64 > total_pairs) {
                max_tiles64 = total_pairs;
            }
            if (max_tiles64 <= 65535 &&
                qs_bytes_u64 <= (uint64_t)UINT32_MAX &&
                ds_bytes_u64 <= (uint64_t)UINT32_MAX) {
                const size_t tiles_bytes = (size_t)max_tiles64 * 512u;
                const size_t qs_off = (tiles_bytes + 255u) & ~(size_t)255u;
                const size_t ds_off = (qs_off + (size_t)qs_bytes_u64 + 255u) & ~(size_t)255u;
                const size_t total_scratch = ds_off + (size_t)ds_bytes_u64;
                if (claim_q8_1_scratch(bctx, total_scratch)) {
                    const uint64_t ptr_tiles = bctx->q8_1_scratch_va;
                    const uint64_t ptr_qs    = bctx->q8_1_scratch_va + (uint64_t)qs_off;
                    const uint64_t ptr_ds    = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                    const uint32_t n_used_mul = (n_used >= 2)
                        ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                        : 0u;
                    struct ka_moe_group gka = {
                        .ptr_ids     = base_ids,
                        .ptr_tiles   = ptr_tiles,
                        .ids_nb0     = (uint32_t)ids->nb[0],
                        .ids_nb1     = (uint32_t)ids->nb[1],
                        .n_used      = (uint32_t)n_used,
                        .n_tok       = (uint32_t)n_tok,
                        .n_mats      = (uint32_t)n_mats,
                        .max_tiles   = (uint32_t)max_tiles64,
                        .n_used_mul  = n_used_mul,
                        .total_pairs = (uint32_t)total_pairs,
                        .pad         = {0u, 0u, 0u, 0u},
                    };
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=6"),
                        256u, 1u, 1u,
                        256u, 1u, 1u,
                        0u, &gka, sizeof(gka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    struct ka_quantize_q8_1 qka = {
                        .ptr_src = base_b,
                        .ptr_qs  = ptr_qs,
                        .ptr_ds  = ptr_ds,
                        .n_blks  = n_blks,
                        .nb11    = (uint32_t)b->nb[1],
                        .nb12    = (uint32_t)b->nb[2],
                        .n_cols  = (uint32_t)b->ne[1],
                        .k_bytes = (uint32_t)K,
                        .pad     = 0u,
                    };
                    const uint32_t q_gx = ((n_blks + 31u) / 32u) * 128u;
                    /* moe_group_ids writes [0..tiles_bytes), quantize_q8_1 writes [qs_off..total_scratch): disjoint! */
                    bctx->next_no_barrier = true;
                    st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_1"),
                        q_gx, (uint32_t)b->ne[1], (uint32_t)n_tok,
                        128u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                    struct ka_mul_mat_id_iq_q8_1_wmma64 mka = {
                        .ptr_a     = base_a,
                        .ptr_qs    = ptr_qs,
                        .ptr_ds    = ptr_ds,
                        .ptr_c     = base_c,
                        .ptr_tiles = ptr_tiles,
                        .ptr_lut   = iq_lut_va_for_type(bctx->dev_ctx, as->type),
                        .k_blks    = n_blks,
                        .m         = (uint32_t)M,
                        .nb01      = (uint32_t)as->nb[1],
                        .nb02      = (uint32_t)as->nb[2],
                        .nb1       = (uint32_t)dst->nb[1],
                        .nb2       = (uint32_t)dst->nb[2],
                        .b_ne1     = (uint32_t)b->ne[1],
                        .pad       = 0u,
                    };
                    return dispatch_async(
                        bctx, iq64_kern,
                        (uint32_t)(((M + 63) / 64) * 128), (uint32_t)max_tiles64, 1u,
                        128u, 1u, 1u,
                        0u, &mka, sizeof(mka)
                    );
                }
            }
        }

        const bool use_wmma64 =
            (as->type == GGML_TYPE_MXFP4 || (as->type == GGML_TYPE_NVFP4 && (K % 64) == 0)) &&
            (total_pairs >= n_mats * 24) &&
            (as->nb[1] <= (size_t)(UINT32_MAX / 128u));
        const uint32_t tile_cols  = use_wmma64 ? 64u : 32u;
        const size_t   tile_bytes = use_wmma64 ? 512u : 256u;
        int64_t max_tiles = use_wmma64 ? ((n_mats + 1) + (total_pairs / 64)) : wmma_max_tiles;
        if (max_tiles > total_pairs) {
            max_tiles = total_pairs;
        }
        const size_t tiles_bytes = (size_t)max_tiles * tile_bytes;
        if (claim_q8_1_scratch(bctx, tiles_bytes)) {
            bctx->q8_1_valid = false;
            const uint64_t ptr_tiles = bctx->q8_1_scratch_va;
            const bool tiles_hit = bctx->moe_tiles_valid &&
                bctx->moe_tiles_ids_lo    == base_ids &&
                bctx->moe_tiles_ids_nb0   == (uint32_t)ids->nb[0] &&
                bctx->moe_tiles_ids_nb1   == (uint32_t)ids->nb[1] &&
                bctx->moe_tiles_n_used    == (uint32_t)n_used &&
                bctx->moe_tiles_n_tok     == (uint32_t)n_tok &&
                bctx->moe_tiles_n_mats    == (uint32_t)n_mats &&
                bctx->moe_tiles_cols      == tile_cols &&
                bctx->moe_tiles_max_tiles == (uint32_t)max_tiles;
            if (!tiles_hit) {
                const uint32_t n_used_mul = (n_used >= 2)
                    ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                    : 0u;
                struct ka_moe_group gka = {
                    .ptr_ids     = base_ids,
                    .ptr_tiles   = ptr_tiles,
                    .ids_nb0     = (uint32_t)ids->nb[0],
                    .ids_nb1     = (uint32_t)ids->nb[1],
                    .n_used      = (uint32_t)n_used,
                    .n_tok       = (uint32_t)n_tok,
                    .n_mats      = (uint32_t)n_mats,
                    .max_tiles   = (uint32_t)max_tiles,
                    .n_used_mul  = n_used_mul,
                    .total_pairs = (uint32_t)total_pairs,
                    .pad         = {0u, 0u, 0u, 0u},
                };
                bctx->next_no_barrier = false;
                enum ggml_status st = dispatch_async(
                    bctx, use_wmma64 ? SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=6") : SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=5"),
                    256u, 1u, 1u,
                    256u, 1u, 1u,
                    0u, &gka, sizeof(gka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    bctx->moe_tiles_valid = false;
                    return st;
                }
                const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                                          (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
                bctx->moe_tiles_valid     = true;
                bctx->moe_tiles_ids_lo    = base_ids;
                bctx->moe_tiles_ids_hi    = base_ids + ids_span;
                bctx->moe_tiles_ids_nb0   = (uint32_t)ids->nb[0];
                bctx->moe_tiles_ids_nb1   = (uint32_t)ids->nb[1];
                bctx->moe_tiles_n_used    = (uint32_t)n_used;
                bctx->moe_tiles_n_tok     = (uint32_t)n_tok;
                bctx->moe_tiles_n_mats    = (uint32_t)n_mats;
                bctx->moe_tiles_cols      = tile_cols;
                bctx->moe_tiles_max_tiles = (uint32_t)max_tiles;
            }
            const struct ggml_tensor * wscale = mmid_node->src[3];
            const bool fold_wscale = (wscale != NULL) &&
                (as->type == GGML_TYPE_NVFP4) &&
                (wscale->type == GGML_TYPE_F32) &&
                !(wscale->ne[0] == M && wscale->ne[1] == n_mats) &&
                (ggml_nelements(wscale) == n_mats) &&
                (wscale->nb[0] <= (size_t)UINT32_MAX);
            struct ka_mul_mat_id_wmma32 wka = {
                .ptr_a      = base_a,
                .ptr_b      = base_b,
                .ptr_c      = base_c,
                .ptr_tiles  = ptr_tiles,
                .k_blks     = (uint32_t)(K / 32),
                .m          = (uint32_t)M,
                .nb01       = (uint32_t)as->nb[1],
                .nb02       = (uint32_t)as->nb[2],
                .nb11       = (uint32_t)b->nb[1],
                .nb12       = (uint32_t)b->nb[2],
                .nb1        = (uint32_t)dst->nb[1],
                .nb2        = (uint32_t)dst->nb[2],
                .b_has_slot = (b->ne[1] > 1) ? 1u : 0u,
                .bias_nb1   = bias ? (uint32_t)bias->nb[1] : 0u,
                .ptr_bias   = bias ? tensor_va(bias) : 0u,
                .ptr_scale  = fold_wscale ? tensor_va(wscale) : iq_lut_va_for_type(bctx->dev_ctx, as->type),
                .scale_nb   = fold_wscale ? (uint32_t)wscale->nb[0] : 0u,
                .pad        = 0u,
            };
            if (out_wscale_folded) {
                *out_wscale_folded = fold_wscale;
            }
            if (!tiles_hit) {
                bctx->next_no_barrier = false;
            }
            if (use_wmma64) {
                struct spasm_kslot * w64_kern = (as->type == GGML_TYPE_NVFP4)
                    ? SPASM_KMMD(bctx, "mmi_fp4_wmma64", "MMI_IS_NVFP4=1")
                    : SPASM_KMMD(bctx, "mmi_fp4_wmma64", "MMI_IS_NVFP4=0");
                return dispatch_async(
                    bctx, w64_kern,
                    (uint32_t)(((M + 127) / 128) * 256), (uint32_t)max_tiles, 1u,
                    256u, 1u, 1u,
                    0u, &wka, sizeof(wka)
                );
            }
            return dispatch_async(
                bctx, wmma32_kern,
                (uint32_t)(((M + 63) / 64) * 128), (uint32_t)max_tiles, 1u,
                128u, 1u, 1u,
                0u, &wka, sizeof(wka)
            );
        }
    }

    /* Direct-F32 small-K MMID decode path (skips quantize_q8_1 + barrier, optional fused MUL(scale)) */
    if (bias == NULL) {
        struct spasm_kslot * f32_kern = select_mmid_f32_decode_kernel(bctx, as, b, ids, dst);
        if (f32_kern != NULL) {
            struct ka_mul_mat_id_f32 fka = {
                .ptr_a     = base_a,
                .ptr_b     = base_b,
                .ptr_c     = base_c,
                .ptr_ids   = base_ids,
                .k         = (uint32_t)K,
                .nb01      = (uint32_t)as->nb[1],
                .nb02      = (uint32_t)as->nb[2],
                .nb11      = (b->ne[1] > 1) ? (uint32_t)b->nb[1] : 0u,
                .nb12      = (uint32_t)b->nb[2],
                .nb1       = (uint32_t)dst->nb[1],
                .nb2       = (uint32_t)dst->nb[2],
                .m         = (uint32_t)M,
                .ids_nb0   = (uint32_t)ids->nb[0],
                .ids_nb1   = (uint32_t)ids->nb[1],
                .ptr_scale = scale ? tensor_va(scale) : 0u,
                .scale_nb1 = (scale && scale->ne[1] > 1) ? (uint32_t)scale->nb[1] : 0u,
                .scale_nb2 = (scale && scale->ne[2] > 1) ? (uint32_t)scale->nb[2] : 0u,
                .pad       = {0u, 0u},
            };
            const bool is_w64_1row = (
                f32_kern == SPASM_KD(bctx, "mm_q8_0_w64", "IS_MMI=1") ||
                f32_kern == SPASM_K(bctx, "mul_mat_id_q6_k_w64")
            );
            const bool is_w64_2row = (
                f32_kern == SPASM_K(bctx, "mul_mat_id_q4_k_k512_w64") ||
                f32_kern == SPASM_K(bctx, "mul_mat_id_q5_k_k512_w64") ||
                f32_kern == SPASM_K(bctx, "mul_mat_id_q6_k_k512_w64") ||
                f32_kern == SPASM_K(bctx, "mul_mat_id_iq4_xs_k512_w64")
            );
            const uint32_t f32_gx = is_w64_2row
                ? ((((uint32_t)M + 1u) / 2u) * 64u)
                : is_w64_1row
                    ? ((uint32_t)M * 64u)
                    : ((((uint32_t)M + 15u) / 16u) * 128u);
            const uint32_t f32_wg = (is_w64_1row || is_w64_2row) ? 64u : 128u;
            return dispatch_async(
                bctx, f32_kern,
                f32_gx, (uint32_t)n_used, (uint32_t)n_tok,
                f32_wg, 1u, 1u,
                0u, &fka, sizeof(fka)
            );
        }
    }

    /* Fast pre-quantized Q8_1 path for Q4_K / Q6_K (K % 256 == 0), Q4_0 (K % 1024 == 0), and general Q5_0/Q5_K/IQ4_NL/IQ4_XS/MXFP4/NVFP4 */
    struct spasm_kslot * q8_1_kern = NULL;
    if (n_tok <= 65535) {
        if (as->type == GGML_TYPE_Q4_1) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_1,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q5_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_0,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q5_1) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q5_1,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q5_K) {
            if (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=0") != NULL &&
                (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX) {
                q8_1_kern = SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=0");
            } else {
                q8_1_kern = (K >= 512 && (K % 512) == 0 && (K % 1024) != 0) ? SPASM_K(bctx, "mul_mat_id_q5_k_q8_1_k512") : SPASM_K(bctx, "mul_mat_id_q5_k_q8_1");
            }
        } else if (as->type == GGML_TYPE_Q3_K) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q3_k,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q2_K) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_id_q2_k_w64") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_id_q2_k_w64")
                : SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q2_k,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ4_NL) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq4_nl,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ4_XS) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=0") != NULL && (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=0")
                : SPASM_K(bctx, "mul_mat_id_iq4_xs_q8_1");
        } else if (as->type == GGML_TYPE_MXFP4) {
            q8_1_kern = SPASM_K(bctx, "mul_mat_id_mxfp4_q8_1");
        } else if (as->type == GGML_TYPE_NVFP4) {
            q8_1_kern = (K >= 64 && (K % 64) == 0 && SPASM_K(bctx, "mul_mat_id_nvfp4_w64") != NULL &&
                         (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_id_nvfp4_w64")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=nvfp4,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q1_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q1_0,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q2_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q2_0,IS_MMI=1");
        } else if (as->type == GGML_TYPE_TQ1_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq1_0,IS_MMI=1");
        } else if (as->type == GGML_TYPE_TQ2_0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=tq2_0,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ2_XXS) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=2") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=2")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_xxs,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ2_XS) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=1") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=1")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_xs,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ2_S) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=0") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=0")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq2_s,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ3_XXS) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=4") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=4")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq3_xxs,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ3_S) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=3") != NULL && (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=3")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq3_s,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ1_S) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq1_s,IS_MMI=1");
        } else if (as->type == GGML_TYPE_IQ1_M) {
            q8_1_kern = (K >= 256 && (K % 256) == 0 && SPASM_K(bctx, "mul_mat_id_iq1_m_w64") != NULL && (uint64_t)((M + 1) / 2) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_K(bctx, "mul_mat_id_iq1_m_w64")
                : SPASM_KD(bctx, "mm_q8_1_iq", "QUANT=iq1_m,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = (SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=0") != NULL &&
                         (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                ? SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=0")
                : SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q4_k,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
            q8_1_kern = (K >= 512 && (K % 512) == 0 && (K % 1024) != 0 && (M % 8) == 0) ? SPASM_K(bctx, "mul_mat_id_q6_k_q8_1_k512") : SPASM_KD(bctx, "mm_q8_1_k", "QUANT=q6_k,IS_MMI=1");
        } else if (as->type == GGML_TYPE_Q4_0 && K >= 1024 && (K % 1024) == 0) {
            q8_1_kern = SPASM_KD(bctx, "mm_q8_1_legacy", "QUANT=q4_0,IS_MMI=1");
        }
    }
    struct spasm_kslot * grp8_kern = NULL;
    const int64_t n_mats = as->ne[2];
    const int64_t total_pairs = n_tok * n_used;
    int64_t max_tiles = (n_mats + 1) + (total_pairs / 8);
    if (max_tiles > total_pairs) {
        max_tiles = total_pairs;
    }
    if (bias == NULL && n_tok <= 65535 && max_tiles <= 65535) {
        const uint64_t ids_span = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] +
                                  (uint64_t)(n_used - 1) * (uint64_t)ids->nb[0] + 4u;
        if ((n_tok >= 2 && (n_tok >= 4 || total_pairs >= 8)) &&
            n_mats >= 1 && n_mats <= 512 &&
            n_used >= 1 && n_used <= 64 &&
            total_pairs <= 524288 &&
            ids_span <= (uint64_t)UINT32_MAX) {
            if (as->type == GGML_TYPE_MXFP4) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_mxfp4_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ4_XS &&
                       !(SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=0") != NULL && K >= 256 && (K % 256) == 0 && n_tok <= 3)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq4_xs_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q4_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = (SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=0") != NULL && K >= 1024)
                    ? SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=0")
                    : SPASM_K(bctx, "mul_mat_id_q4_k_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q6_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q6_k_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q5_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = (K == 512 && SPASM_K(bctx, "mul_mat_id_q5_k_k512_grp8_w64") != NULL &&
                             (uint64_t)((M + 3) / 4) * 64u <= (uint64_t)UINT32_MAX)
                    ? SPASM_K(bctx, "mul_mat_id_q5_k_k512_grp8_w64")
                    : ((K >= 1024 && SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=1") != NULL &&
                        (uint64_t)M * 64u <= (uint64_t)UINT32_MAX)
                        ? SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=1")
                        : SPASM_K(bctx, "mul_mat_id_q5_k_q8_1_grp8"));
            } else if (as->type == GGML_TYPE_Q2_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q2_k_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q3_K && K >= 256 && (K % 256) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q3_k_q8_1_grp8");
            } else if (as->type == GGML_TYPE_NVFP4 && K >= 64 && (K % 64) == 0 &&
                       !(SPASM_K(bctx, "mul_mat_id_nvfp4_w64") != NULL && n_tok <= 3)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_nvfp4_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q8_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q8_0_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q5_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q5_0_q8_1_grp8");
            } else if (as->type == GGML_TYPE_Q4_0 && K >= 32 && (K % 32) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_q4_0_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ4_NL && K >= 32 && (K % 32) == 0) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq4_nl_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ3_S && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=3") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq3_s_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ3_XXS && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=4") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq3_xxs_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ2_S && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=0") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq2_s_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ2_XS && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=1") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq2_xs_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ2_XXS && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=2") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq2_xxs_q8_1_grp8");
            } else if (as->type == GGML_TYPE_IQ1_M && K >= 256 && (K % 256) == 0 && (uint64_t)M * 32u <= (uint64_t)UINT32_MAX &&
                       !(SPASM_K(bctx, "mul_mat_id_iq1_m_w64") != NULL && total_pairs <= n_mats)) {
                grp8_kern = SPASM_K(bctx, "mul_mat_id_iq1_m_q8_1_grp8");
            }
        }
    }
    if (q8_1_kern != NULL || grp8_kern != NULL) {

        const size_t total_cols  = (size_t)n_tok * (size_t)b->ne[1];
        const size_t qs_bytes    = total_cols * (size_t)K;
        const size_t ds_off      = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes    = total_cols * (size_t)(K / 32) * 8u;
        const size_t tiles_off   = ((ds_off + ds_bytes) + 255u) & ~(size_t)255u;
        const size_t tiles_bytes = grp8_kern ? ((size_t)max_tiles * 64u) : 0u;
        const size_t need_bytes  = grp8_kern ? (tiles_off + tiles_bytes) : (ds_off + ds_bytes);
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            uint64_t ptr_qs = bctx->q8_1_scratch_va;
            uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
            const uint32_t n_blks = (uint32_t)(K / 32);
            const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
            const bool b_contig   = (b->nb[0] == sizeof(float)) &&
                                    (b->ne[1] <= 1 || b->nb[1] == (size_t)K * sizeof(float)) &&
                                    (n_tok <= 1 || b->nb[2] == (size_t)b->ne[1] * b->nb[1]);
            const bool q_contig   = (bctx->q8_1_n <= 1u || bctx->q8_1_nb11 == (uint32_t)((size_t)bctx->q8_1_k * sizeof(float))) &&
                                    (bctx->q8_1_ne12 <= 1u || bctx->q8_1_nb12 == bctx->q8_1_n * bctx->q8_1_nb11);
            const bool hit_slot0  = bctx->q8_1_valid &&
                bctx->q8_1_src_lo == base_b &&
                ((bctx->q8_1_k    == (uint32_t)K &&
                  bctx->q8_1_n    == (uint32_t)b->ne[1] &&
                  bctx->q8_1_ne12 == (uint32_t)n_tok &&
                  bctx->q8_1_nb11 == (uint32_t)b->nb[1] &&
                  bctx->q8_1_nb12 == (uint32_t)b->nb[2]) ||
                 (b_contig && q_contig &&
                  (uint64_t)bctx->q8_1_k * (uint64_t)bctx->q8_1_n * (uint64_t)bctx->q8_1_ne12 ==
                  (uint64_t)K * (uint64_t)b->ne[1] * (uint64_t)n_tok));
            const bool g_contig   = (bctx->q8_1_glu_n <= 1u || bctx->q8_1_glu_nb11 == (uint32_t)((size_t)bctx->q8_1_glu_k * sizeof(float))) &&
                                    (bctx->q8_1_glu_ne12 <= 1u || bctx->q8_1_glu_nb12 == bctx->q8_1_glu_n * bctx->q8_1_glu_nb11);
            const bool hit_glu    = !hit_slot0 && bctx->q8_1_glu_valid &&
                bctx->q8_1_glu_src_lo == base_b &&
                ((bctx->q8_1_glu_k    == (uint32_t)K &&
                  bctx->q8_1_glu_n    == (uint32_t)b->ne[1] &&
                  bctx->q8_1_glu_ne12 == (uint32_t)n_tok &&
                  bctx->q8_1_glu_nb11 == (uint32_t)b->nb[1] &&
                  bctx->q8_1_glu_nb12 == (uint32_t)b->nb[2]) ||
                 (b_contig && g_contig &&
                  (uint64_t)bctx->q8_1_glu_k * (uint64_t)bctx->q8_1_glu_n * (uint64_t)bctx->q8_1_glu_ne12 ==
                  (uint64_t)K * (uint64_t)b->ne[1] * (uint64_t)n_tok));
            if (hit_glu) {
                ptr_qs = bctx->q8_1_glu_scratch_va;
                ptr_ds = bctx->q8_1_glu_scratch_va + (uint64_t)ds_off;
            }
            const bool cache_hit  = hit_slot0 || hit_glu;
            if (!cache_hit) {
                bctx->moe_tiles_valid = false;
                struct ka_quantize_q8_1 qka = {
                    .ptr_src = base_b,
                    .ptr_qs  = ptr_qs,
                    .ptr_ds  = ptr_ds,
                    .n_blks  = n_blks,
                    .nb11    = (uint32_t)b->nb[1],
                    .nb12    = (uint32_t)b->nb[2],
                    .n_cols  = (uint32_t)b->ne[1],
                    .k_bytes = (uint32_t)K,
                    .pad     = 0u,
                };
                bctx->next_no_barrier = false;
                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "quantize_q8_1"),
                    q_gx, (uint32_t)b->ne[1], (uint32_t)n_tok,
                    128u, 1u, 1u,
                    0u, &qka, sizeof(qka)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    bctx->q8_1_valid = false;
                    return st;
                }
                uint64_t span = (uint64_t)ggml_nbytes(b);
                if (b->ne[1] > 1) {
                    uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                    if (s1 > span) span = s1;
                }
                if (b->ne[2] > 1) {
                    uint64_t s2 = (uint64_t)(b->ne[2] - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                    if (s2 > span) span = s2;
                }
                bctx->q8_1_valid  = true;
                bctx->q8_1_src_lo = base_b;
                bctx->q8_1_src_hi = base_b + span;
                bctx->q8_1_k      = (uint32_t)K;
                bctx->q8_1_n      = (uint32_t)b->ne[1];
                bctx->q8_1_ne12   = (uint32_t)n_tok;
                bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                bctx->q8_1_nb12   = (uint32_t)b->nb[2];
            }
            if (grp8_kern != NULL) {
                const uint64_t ptr_tiles = bctx->q8_1_scratch_va + (uint64_t)tiles_off;
                const bool tiles_hit = cache_hit && bctx->moe_tiles_valid &&
                    bctx->moe_tiles_ids_lo    == base_ids &&
                    bctx->moe_tiles_ids_nb0   == (uint32_t)ids->nb[0] &&
                    bctx->moe_tiles_ids_nb1   == (uint32_t)ids->nb[1] &&
                    bctx->moe_tiles_n_used    == (uint32_t)n_used &&
                    bctx->moe_tiles_n_tok     == (uint32_t)n_tok &&
                    bctx->moe_tiles_n_mats    == (uint32_t)n_mats &&
                    bctx->moe_tiles_cols      == 8u &&
                    bctx->moe_tiles_max_tiles == (uint32_t)max_tiles &&
                    (hit_glu || bctx->moe_tiles_ptr == ptr_tiles);
                const uint64_t use_tiles_ptr = tiles_hit ? bctx->moe_tiles_ptr : ptr_tiles;
                if (!tiles_hit) {
                    const uint32_t n_used_mul = (n_used >= 2)
                        ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
                        : 0u;
                    struct ka_moe_group gka = {
                        .ptr_ids     = base_ids,
                        .ptr_tiles   = ptr_tiles,
                        .ids_nb0     = (uint32_t)ids->nb[0],
                        .ids_nb1     = (uint32_t)ids->nb[1],
                        .n_used      = (uint32_t)n_used,
                        .n_tok       = (uint32_t)n_tok,
                        .n_mats      = (uint32_t)n_mats,
                        .max_tiles   = (uint32_t)max_tiles,
                        .n_used_mul  = n_used_mul,
                        .total_pairs = (uint32_t)total_pairs,
                        .pad         = {0u, 0u, 0u, 0u},
                    };
                    /* Run moe_group_ids concurrently with quantize_q8_1 when !cache_hit */
                    bctx->next_no_barrier = !cache_hit;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=3"),
                        256u, 1u, 1u,
                        256u, 1u, 1u,
                        0u, &gka, sizeof(gka)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        bctx->moe_tiles_valid = false;
                        return st;
                    }
                    uint64_t ids_span = (uint64_t)ggml_nbytes(ids);
                    if (n_tok > 1) {
                        uint64_t s1 = (uint64_t)(n_tok - 1) * (uint64_t)ids->nb[1] + (uint64_t)n_used * (uint64_t)ids->nb[0];
                        if (s1 > ids_span) ids_span = s1;
                    }
                    bctx->moe_tiles_valid     = true;
                    bctx->moe_tiles_ids_lo    = base_ids;
                    bctx->moe_tiles_ids_hi    = base_ids + ids_span;
                    bctx->moe_tiles_ids_nb0   = (uint32_t)ids->nb[0];
                    bctx->moe_tiles_ids_nb1   = (uint32_t)ids->nb[1];
                    bctx->moe_tiles_n_used    = (uint32_t)n_used;
                    bctx->moe_tiles_n_tok     = (uint32_t)n_tok;
                    bctx->moe_tiles_n_mats    = (uint32_t)n_mats;
                    bctx->moe_tiles_cols      = 8u;
                    bctx->moe_tiles_max_tiles = (uint32_t)max_tiles;
                    bctx->moe_tiles_ptr       = ptr_tiles;
                    bctx->next_no_barrier     = false;
                }
                struct ka_mul_mat_id_grp8 mka8 = {
                    .ptr_a      = base_a,
                    .ptr_qs     = ptr_qs,
                    .ptr_ds     = ptr_ds,
                    .ptr_c      = base_c,
                    .ptr_tiles  = use_tiles_ptr,
                    .k          = (uint32_t)K,
                    .m          = (uint32_t)M,
                    .nb01       = (uint32_t)as->nb[1],
                    .nb02       = (uint32_t)as->nb[2],
                    .nb1        = (uint32_t)dst->nb[1],
                    .nb2        = (uint32_t)dst->nb[2],
                    .b_ne1      = (uint32_t)b->ne[1],
                    .b_has_slot = (b->ne[1] > 1) ? 1u : 0u,
                    .ptr_lut    = iq_lut_va_for_type(bctx->dev_ctx, as->type),
                };
                const bool is_grp8_r35_w64      = (
                    grp8_kern == SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=0") ||
                    grp8_kern == SPASM_KD(bctx, "mmi_grp8_w64", "IS_Q5K=1")
                );
                const bool is_grp8_r35_w64_4row = (grp8_kern == SPASM_K(bctx, "mul_mat_id_q5_k_k512_grp8_w64"));
                const bool is_grp8_1row_w32     = (
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq3_s_q8_1_grp8") ||
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq3_xxs_q8_1_grp8") ||
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq2_s_q8_1_grp8") ||
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq2_xs_q8_1_grp8") ||
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq2_xxs_q8_1_grp8") ||
                    grp8_kern == SPASM_K(bctx, "mul_mat_id_iq1_m_q8_1_grp8")
                );
                const uint32_t g8_gx = is_grp8_r35_w64_4row
                    ? (uint32_t)(((M + 3) / 4) * 64)
                    : (is_grp8_r35_w64
                        ? ((uint32_t)M * 64u)
                        : (is_grp8_1row_w32
                            ? ((uint32_t)M * 32u)
                            : (uint32_t)(((M + 1) / 2) * 32)));
                const uint32_t g8_wg = (is_grp8_r35_w64 || is_grp8_r35_w64_4row) ? 64u : 32u;
                return dispatch_async(
                    bctx, grp8_kern,
                    g8_gx, (uint32_t)max_tiles, 1u,
                    g8_wg, 1u, 1u,
                    0u, &mka8, sizeof(mka8)
                );
            }
            const struct ggml_tensor * wscale = mmid_node->src[3];
            const bool fold_wscale_q8 = (wscale != NULL) &&
                (q8_1_kern == SPASM_K(bctx, "mul_mat_id_nvfp4_w64")) &&
                (wscale->type == GGML_TYPE_F32) &&
                !(wscale->ne[0] == M && wscale->ne[1] == n_mats) &&
                (ggml_nelements(wscale) == n_mats) &&
                (wscale->nb[0] <= (size_t)UINT32_MAX);
            if (out_wscale_folded && fold_wscale_q8) {
                *out_wscale_folded = true;
            }
            struct ka_mul_mat_id_q8_1 mka = {
                .ptr_a        = base_a,
                .ptr_qs       = ptr_qs,
                .ptr_ds       = ptr_ds,
                .ptr_c        = base_c,
                .k            = (uint32_t)K,
                .nb01         = (uint32_t)as->nb[1],
                .nb02         = (uint32_t)as->nb[2],
                .nb1          = (uint32_t)dst->nb[1],
                .nb2          = (uint32_t)dst->nb[2],
                .ids_nb0      = (uint32_t)ids->nb[0],
                .m            = (uint32_t)M,
                .b_ne1        = (uint32_t)b->ne[1],
                .ptr_ids      = base_ids,
                .ids_nb1      = (uint32_t)ids->nb[1],
                .b_col_stride = (b->ne[1] == 1) ? 0u : 1u,
                .ptr_bias     = (bias && q8_1_kern == SPASM_K(bctx, "mul_mat_id_mxfp4_q8_1")) ? tensor_va(bias) : 0u,
                .bias_nb1     = (bias && q8_1_kern == SPASM_K(bctx, "mul_mat_id_mxfp4_q8_1")) ? (uint32_t)bias->nb[1] : 0u,
                .pad_bias     = fold_wscale_q8 ? (uint32_t)wscale->nb[0] : 0u,
                .ptr_lut      = fold_wscale_q8 ? tensor_va(wscale) : iq_lut_va_for_type(bctx->dev_ctx, as->type),
            };
            const bool is_r35_w64_4row = (q8_1_kern == SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=0") ||
                                          q8_1_kern == SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=0") ||
                                          q8_1_kern == SPASM_K(bctx, "mul_mat_id_q2_k_w64") ||
                                          q8_1_kern == SPASM_K(bctx, "mul_mat_id_nvfp4_w64") ||
                                          q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=3") ||
                                          q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=4") ||
                                          q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=0") ||
                                          q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=1") ||
                                          q8_1_kern == SPASM_KD(bctx, "mm_iq_lds_w64", "IS_MMI=1,IQ_TYPE=2"));
            const bool is_r35_w64_2row = (q8_1_kern == SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=0") ||
                                          q8_1_kern == SPASM_K(bctx, "mul_mat_id_iq1_m_w64"));
            const bool is_wg128_r16 = (q8_1_kern == SPASM_K(bctx, "mul_mat_id_q5_k_q8_1_k512") ||
                                       q8_1_kern == SPASM_K(bctx, "mul_mat_id_mxfp4_q8_1"));
            const bool is_wg128_r32 = (q8_1_kern == SPASM_K(bctx, "mul_mat_id_q6_k_q8_1_k512"));
            const uint32_t gx = is_r35_w64_4row
                ? ((((uint32_t)M + 3u) / 4u) * 64u)
                : is_r35_w64_2row
                    ? ((((uint32_t)M + 1u) / 2u) * 64u)
                    : is_wg128_r16
                        ? ((((uint32_t)M + 15u) / 16u) * 128u)
                        : is_wg128_r32
                            ? ((((uint32_t)M + 31u) / 32u) * 128u)
                            : ((((uint32_t)M + 3u) / 4u) * 32u);
            const uint16_t wg_x = (is_r35_w64_4row || is_r35_w64_2row) ? 64u : ((is_wg128_r16 || is_wg128_r32) ? 128u : 32u);
            return dispatch_async(
                bctx, q8_1_kern,
                gx, (uint32_t)n_used, (uint32_t)n_tok,
                wg_x, 1u, 1u,
                0u, &mka, sizeof(mka)
            );
        }
    }

    struct spasm_kslot * kern = NULL;
    uint32_t k_arg = (uint32_t)K;
    uint32_t rows_per_wave = 1u;
    switch (as->type) {
        case GGML_TYPE_F32:
            kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=0,IS_ID=1");
            break;
        case GGML_TYPE_F16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_KD(bctx, "mmi_f16_bf16_vec", "IS_BF16=0");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=1,IS_ID=1");
            }
            break;
        case GGML_TYPE_BF16:
            if (K >= 128 && (K % 128) == 0) {
                kern  = SPASM_KD(bctx, "mmi_f16_bf16_vec", "IS_BF16=1");
                k_arg = (uint32_t)(K / 128);
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=2,IS_ID=1");
            }
            break;
        case GGML_TYPE_Q8_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = SPASM_KD(bctx, "mm_q8_0_vec4", "IS_ID=1");
                k_arg         = (uint32_t)(K / 512);
                rows_per_wave = 8u;
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=4,IS_ID=1");
            }
            break;
        case GGML_TYPE_Q4_0:
            if (K >= 512 && (K % 512) == 0) {
                kern          = SPASM_KD(bctx, "mm_q4_0_vec8", "IS_ID=1");
                rows_per_wave = 8u;
            } else {
                kern = SPASM_KD(bctx, "mm_basic_w32", "MM_FMT=3,IS_ID=1");
            }
            break;
        case GGML_TYPE_Q4_K:
            kern          = SPASM_KD(bctx, "mm_q4_k_vec", "IS_ID=1");
            rows_per_wave = 8u;
            break;
        case GGML_TYPE_Q6_K:
            kern          = SPASM_KD(bctx, "mm_q6_k_vec", "IS_ID=1");
            rows_per_wave = 4u;
            break;
        default:
            return GGML_STATUS_FAILED;
    }

    const uint32_t gx = (((uint32_t)M + rows_per_wave - 1u) / rows_per_wave) * 32u;
    const uint32_t nb11_eff = (b->ne[1] == 1) ? 0u : (uint32_t)b->nb[1];

    for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
        const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
        struct ka_mul_mat_id ka = {
            .ptr_a   = base_a,
            .ptr_b   = base_b   + (uint64_t)t0 * b->nb[2],
            .ptr_c   = base_c   + (uint64_t)t0 * dst->nb[2],
            .k       = k_arg,
            .nb01    = (uint32_t)as->nb[1],
            .nb02    = (uint32_t)as->nb[2],
            .nb11    = nb11_eff,
            .nb12    = (uint32_t)b->nb[2],
            .nb1     = (uint32_t)dst->nb[1],
            .nb2     = (uint32_t)dst->nb[2],
            .ids_nb0 = (uint32_t)ids->nb[0],
            .m       = (uint32_t)M,
            .ids_nb1    = (uint32_t)ids->nb[1],
            .ptr_ids    = base_ids + (uint64_t)t0 * ids->nb[1],
            .ptr_wscale = 0u,
        };
        enum ggml_status st = dispatch_async(
            bctx, kern,
            gx, (uint32_t)n_used, t_chunk,
            32u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_mul_mat_id_gate_up_swiglu(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * b,
    const struct ggml_tensor * ids,
    struct ggml_tensor * dst,
    bool merged_gate_up
) {
    if (arch_is_portable(bctx->dev_ctx->arch)) {
        const int64_t K         = w_gate->ne[0];
        const int64_t M         = dst->ne[0];
        const int64_t n_experts = w_gate->ne[2];
        const int64_t n_tok     = ids->ne[1];
        struct spasm_kslot * q8k_grp = ((K & 255) == 0) ? select_portable_mmi_q8_k_grp_kernel(bctx, w_gate->type, true) : NULL;
        struct spasm_kslot * q81_grp = NULL;
        if (q8k_grp == NULL && ((K & 31) == 0) && (w_gate->type != GGML_TYPE_NVFP4 || (K & 63) == 0)) {
            q81_grp = select_portable_mmi_q8_1_grp_kernel(bctx, w_gate->type, true);
        }
        if (q8k_grp == NULL && q81_grp == NULL) {
            return GGML_STATUS_FAILED;
        }
        const uint64_t base_g = tensor_va(w_gate);
        const uint64_t base_u = merged_gate_up ? (base_g + (uint64_t)M * (uint64_t)w_gate->nb[1]) : tensor_va(w_up);
        const uint64_t base_b = tensor_va(b);
        const uint64_t base_c = tensor_va(dst);
        const uint32_t mm_gx  = (((uint32_t)M + 3u) / 4u) * 32u;
        const bool can_cache  = (n_tok <= 65535);
        const uint8_t want_mode = (q8k_grp != NULL) ? 1u : 0u;
        uint32_t stack_tiles[512 * 20];
        bctx->graph_skip_replay_capture = true;

        for (int64_t t0 = 0; t0 < n_tok; t0 += 65535) {
            const uint32_t t_chunk = (uint32_t)((n_tok - t0 > 65535) ? 65535 : (n_tok - t0));
            uint32_t * heap_tiles = NULL;
            const int n_tiles = build_cpu_mmi_expert_tiles(
                ids, dst, M, n_experts, b->ne[1], t0, t_chunk,
                &heap_tiles, stack_tiles, 512u
            );
            if (n_tiles < 0) return GGML_STATUS_ALLOC_FAILED;
            if (n_tiles == 0) continue;
            const uint32_t * tiles_ptr = heap_tiles ? heap_tiles : stack_tiles;
            const size_t total_cols = (size_t)t_chunk * (size_t)b->ne[1];
            const bool cache_hit = can_cache && bctx->q8_1_valid && bctx->q8_1_mode == want_mode &&
                bctx->q8_1_src_lo == base_b &&
                bctx->q8_1_k      == (uint32_t)K &&
                bctx->q8_1_n      == (uint32_t)b->ne[1] &&
                bctx->q8_1_ne12   == (uint32_t)n_tok &&
                bctx->q8_1_nb11   == (uint32_t)b->nb[1] &&
                bctx->q8_1_nb12   == (uint32_t)b->nb[2];

            if (q8k_grp != NULL) {
                const uint32_t n_sbs  = (uint32_t)(K / 256);
                const uint32_t q_gx   = n_sbs * 32u;
                const size_t qs_bytes = total_cols * (size_t)K;
                const size_t d_off    = (qs_bytes + 255u) & ~(size_t)255u;
                const size_t d_bytes  = total_cols * (size_t)n_sbs * 4u;
                const size_t bs_off   = (d_off + d_bytes + 255u) & ~(size_t)255u;
                const size_t bs_bytes = total_cols * (size_t)n_sbs * 64u;
                if (!ensure_q8_1_scratch(bctx, bs_off + bs_bytes)) {
                    free(heap_tiles);
                    return GGML_STATUS_ALLOC_FAILED;
                }
                const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                const uint64_t ptr_d  = bctx->q8_1_scratch_va + (uint64_t)d_off;
                const uint64_t ptr_bs = bctx->q8_1_scratch_va + (uint64_t)bs_off;
                if (!cache_hit) {
                    bctx->q8_1_valid = false;
                    bctx->q8_1_mode  = 0u;
                    bctx->moe_tiles_valid = false;
                    struct ka_quantize_q8_k qka = {
                        .ptr_src   = base_b + (uint64_t)t0 * b->nb[2],
                        .ptr_qs    = ptr_qs,
                        .ptr_d     = ptr_d,
                        .ptr_bsums = ptr_bs,
                        .n_sbs     = n_sbs,
                        .nb11      = (uint32_t)b->nb[1],
                        .nb12      = (uint32_t)b->nb[2],
                        .n_cols    = (uint32_t)b->ne[1],
                        .k_bytes   = (uint32_t)K,
                        .pad       = 0u,
                    };
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_k"),
                        q_gx, (uint32_t)b->ne[1], t_chunk,
                        32u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) { free(heap_tiles); return st; }
                    if (can_cache) {
                        uint64_t span = (uint64_t)ggml_nbytes(b);
                        if (b->ne[1] > 1) {
                            uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                            if (s1 > span) span = s1;
                        }
                        if (n_tok > 1) {
                            uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                            if (s2 > span) span = s2;
                        }
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_mode   = 1u;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)b->ne[1];
                        bctx->q8_1_ne12   = (uint32_t)n_tok;
                        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                    }
                }
                struct ka_mm_q8_k_mmi_grp mka = {
                    .ptr_a     = base_g,
                    .ptr_qs    = ptr_qs,
                    .ptr_d     = ptr_d,
                    .ptr_bsums = ptr_bs,
                    .ptr_c     = base_c + (uint64_t)t0 * dst->nb[2],
                    .ptr_tiles = (uint64_t)(uintptr_t)tiles_ptr,
                    .k         = (uint32_t)K,
                    .nb01      = (uint32_t)w_gate->nb[1],
                    .nb02      = (uint32_t)w_gate->nb[2],
                    .m         = (uint32_t)M,
                    .ptr_a_up  = base_u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, q8k_grp,
                    mm_gx, (uint32_t)n_tiles, 1u,
                    32u, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
                free(heap_tiles);
                if (st != GGML_STATUS_SUCCESS) return st;
            } else {
                const uint32_t n_blks = (uint32_t)(K / 32);
                const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
                const size_t qs_bytes = total_cols * (size_t)K;
                const size_t ds_off   = (qs_bytes + 255u) & ~(size_t)255u;
                const size_t ds_bytes = total_cols * (size_t)n_blks * 8u;
                if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
                    free(heap_tiles);
                    return GGML_STATUS_ALLOC_FAILED;
                }
                const uint64_t ptr_qs = bctx->q8_1_scratch_va;
                const uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
                if (!cache_hit) {
                    bctx->q8_1_valid = false;
                    bctx->q8_1_mode  = 0u;
                    bctx->moe_tiles_valid = false;
                    struct ka_quantize_q8_1 qka = {
                        .ptr_src = base_b + (uint64_t)t0 * b->nb[2],
                        .ptr_qs  = ptr_qs,
                        .ptr_ds  = ptr_ds,
                        .n_blks  = n_blks,
                        .nb11    = (uint32_t)b->nb[1],
                        .nb12    = (uint32_t)b->nb[2],
                        .n_cols  = (uint32_t)b->ne[1],
                        .k_bytes = (uint32_t)K,
                        .pad     = 0u,
                    };
                    bctx->next_no_barrier = false;
                    enum ggml_status st = dispatch_async(
                        bctx, SPASM_K(bctx, "quantize_q8_1"),
                        q_gx, (uint32_t)b->ne[1], t_chunk,
                        128u, 1u, 1u,
                        0u, &qka, sizeof(qka)
                    );
                    if (st != GGML_STATUS_SUCCESS) { free(heap_tiles); return st; }
                    if (can_cache) {
                        uint64_t span = (uint64_t)ggml_nbytes(b);
                        if (b->ne[1] > 1) {
                            uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
                            if (s1 > span) span = s1;
                        }
                        if (n_tok > 1) {
                            uint64_t s2 = (uint64_t)(n_tok - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
                            if (s2 > span) span = s2;
                        }
                        bctx->q8_1_valid  = true;
                        bctx->q8_1_mode   = 0u;
                        bctx->q8_1_src_lo = base_b;
                        bctx->q8_1_src_hi = base_b + span;
                        bctx->q8_1_k      = (uint32_t)K;
                        bctx->q8_1_n      = (uint32_t)b->ne[1];
                        bctx->q8_1_ne12   = (uint32_t)n_tok;
                        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
                        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
                    }
                }
                struct ka_mm_q8_1_mmi_grp mka = {
                    .ptr_a     = base_g,
                    .ptr_qs    = ptr_qs,
                    .ptr_ds    = ptr_ds,
                    .ptr_c     = base_c + (uint64_t)t0 * dst->nb[2],
                    .ptr_tiles = (uint64_t)(uintptr_t)tiles_ptr,
                    .k         = (uint32_t)K,
                    .nb01      = (uint32_t)w_gate->nb[1],
                    .nb02      = (uint32_t)w_gate->nb[2],
                    .m         = (uint32_t)M,
                    .ptr_a_up  = base_u,
                };
                enum ggml_status st = dispatch_async(
                    bctx, q81_grp,
                    mm_gx, (uint32_t)n_tiles, 1u,
                    32u, 1u, 1u,
                    0u, &mka, sizeof(mka)
                );
                free(heap_tiles);
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    struct spasm_kslot * kern = NULL;
    if (w_gate->type == GGML_TYPE_Q4_K) {
        kern = SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=1");
    } else if (w_gate->type == GGML_TYPE_Q5_K) {
        kern = SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=1");
    } else if (w_gate->type == GGML_TYPE_IQ4_XS) {
        kern = SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=1");
    }
    if (!kern) {
        return GGML_STATUS_FAILED;
    }

    const int64_t K      = w_gate->ne[0];
    const int64_t M      = dst->ne[0];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];

    const uint64_t base_g   = tensor_va(w_gate);
    const uint64_t base_u   = merged_gate_up ? (base_g + (uint64_t)M * (uint64_t)w_gate->nb[1]) : tensor_va(w_up);
    const uint64_t base_b   = tensor_va(b);
    const uint64_t base_c   = tensor_va(dst);
    const uint64_t base_ids = tensor_va(ids);

    const size_t total_cols = (size_t)n_tok * (size_t)b->ne[1];
    const size_t qs_bytes   = total_cols * (size_t)K;
    const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
    const size_t ds_bytes   = total_cols * (size_t)(K / 32) * 8u;
    if (!ensure_q8_1_scratch(bctx, ds_off + ds_bytes)) {
        return GGML_STATUS_FAILED;
    }
    uint64_t ptr_qs = bctx->q8_1_scratch_va;
    uint64_t ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off;
    const uint32_t n_blks = (uint32_t)(K / 32);
    const uint32_t q_gx   = ((n_blks + 31u) / 32u) * 128u;
    const bool b_contig   = (b->nb[0] == sizeof(float)) &&
                            (b->ne[1] <= 1 || b->nb[1] == (size_t)K * sizeof(float)) &&
                            (n_tok <= 1 || b->nb[2] == (size_t)b->ne[1] * b->nb[1]);
    const bool q_contig   = (bctx->q8_1_n <= 1u || bctx->q8_1_nb11 == (uint32_t)((size_t)bctx->q8_1_k * sizeof(float))) &&
                            (bctx->q8_1_ne12 <= 1u || bctx->q8_1_nb12 == bctx->q8_1_n * bctx->q8_1_nb11);
    const bool hit_slot0  = bctx->q8_1_valid &&
        bctx->q8_1_src_lo == base_b &&
        ((bctx->q8_1_k    == (uint32_t)K &&
          bctx->q8_1_n    == (uint32_t)b->ne[1] &&
          bctx->q8_1_ne12 == (uint32_t)n_tok &&
          bctx->q8_1_nb11 == (uint32_t)b->nb[1] &&
          bctx->q8_1_nb12 == (uint32_t)b->nb[2]) ||
         (b_contig && q_contig &&
          (uint64_t)bctx->q8_1_k * (uint64_t)bctx->q8_1_n * (uint64_t)bctx->q8_1_ne12 ==
          (uint64_t)K * (uint64_t)b->ne[1] * (uint64_t)n_tok));
    const bool g_contig   = (bctx->q8_1_glu_n <= 1u || bctx->q8_1_glu_nb11 == (uint32_t)((size_t)bctx->q8_1_glu_k * sizeof(float))) &&
                            (bctx->q8_1_glu_ne12 <= 1u || bctx->q8_1_glu_nb12 == bctx->q8_1_glu_n * bctx->q8_1_glu_nb11);
    const bool hit_glu    = !hit_slot0 && bctx->q8_1_glu_valid &&
        bctx->q8_1_glu_src_lo == base_b &&
        ((bctx->q8_1_glu_k    == (uint32_t)K &&
          bctx->q8_1_glu_n    == (uint32_t)b->ne[1] &&
          bctx->q8_1_glu_ne12 == (uint32_t)n_tok &&
          bctx->q8_1_glu_nb11 == (uint32_t)b->nb[1] &&
          bctx->q8_1_glu_nb12 == (uint32_t)b->nb[2]) ||
         (b_contig && g_contig &&
          (uint64_t)bctx->q8_1_glu_k * (uint64_t)bctx->q8_1_glu_n * (uint64_t)bctx->q8_1_glu_ne12 ==
          (uint64_t)K * (uint64_t)b->ne[1] * (uint64_t)n_tok));
    if (hit_glu) {
        ptr_qs = bctx->q8_1_glu_scratch_va;
        ptr_ds = bctx->q8_1_glu_scratch_va + (uint64_t)ds_off;
    }
    if (!hit_slot0 && !hit_glu) {
        bctx->moe_tiles_valid = false;
        struct ka_quantize_q8_1 qka = {
            .ptr_src = base_b,
            .ptr_qs  = ptr_qs,
            .ptr_ds  = ptr_ds,
            .n_blks  = n_blks,
            .nb11    = (uint32_t)b->nb[1],
            .nb12    = (uint32_t)b->nb[2],
            .n_cols  = (uint32_t)b->ne[1],
            .k_bytes = (uint32_t)K,
            .pad     = 0u,
        };
        bctx->next_no_barrier = false;
        enum ggml_status st = dispatch_async(
            bctx, SPASM_K(bctx, "quantize_q8_1"),
            q_gx, (uint32_t)b->ne[1], (uint32_t)n_tok,
            128u, 1u, 1u,
            0u, &qka, sizeof(qka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            bctx->q8_1_valid = false;
            return st;
        }
        uint64_t span = (uint64_t)ggml_nbytes(b);
        if (b->ne[1] > 1) {
            uint64_t s1 = (uint64_t)(b->ne[1] - 1) * (uint64_t)b->nb[1] + (uint64_t)K * 4u;
            if (s1 > span) span = s1;
        }
        if (b->ne[2] > 1) {
            uint64_t s2 = (uint64_t)(b->ne[2] - 1) * (uint64_t)b->nb[2] + (uint64_t)K * 4u;
            if (s2 > span) span = s2;
        }
        bctx->q8_1_valid  = true;
        bctx->q8_1_src_lo = base_b;
        bctx->q8_1_src_hi = base_b + span;
        bctx->q8_1_k      = (uint32_t)K;
        bctx->q8_1_n      = (uint32_t)b->ne[1];
        bctx->q8_1_ne12   = (uint32_t)n_tok;
        bctx->q8_1_nb11   = (uint32_t)b->nb[1];
        bctx->q8_1_nb12   = (uint32_t)b->nb[2];
    }

    struct ka_mul_mat_id_gate_up_swiglu fka = {
        .ptr_gate     = base_g,
        .ptr_up       = base_u,
        .ptr_qs       = ptr_qs,
        .ptr_ds       = ptr_ds,
        .ptr_c        = base_c,
        .ptr_out_qs   = 0u,
        .ptr_out_ds   = 0u,
        .ptr_ids      = base_ids,
        .k            = (uint32_t)K,
        .m            = (uint32_t)M,
        .nb01_g       = (uint32_t)w_gate->nb[1],
        .nb02_g       = (uint32_t)w_gate->nb[2],
        .nb01_u       = (uint32_t)(merged_gate_up ? w_gate->nb[1] : w_up->nb[1]),
        .nb02_u       = (uint32_t)(merged_gate_up ? w_gate->nb[2] : w_up->nb[2]),
        .nb1          = (uint32_t)dst->nb[1],
        .nb2          = (uint32_t)dst->nb[2],
        .ids_nb0      = (uint32_t)ids->nb[0],
        .ids_nb1      = (uint32_t)ids->nb[1],
        .b_ne1        = (uint32_t)b->ne[1],
        .b_col_stride = (b->ne[1] == 1) ? 0u : 1u,
        .n_used       = (uint32_t)n_used,
        .pad          = {0u, 0u, 0u},
    };
    const uint32_t gx = (w_gate->type == GGML_TYPE_Q5_K)
        ? ((uint32_t)M * 64u)
        : (uint32_t)(((M + 1) / 2) * 64);
    return dispatch_async(
        bctx, kern,
        gx, (uint32_t)n_used, (uint32_t)n_tok,
        64u, 1u, 1u,
        0u, &fka, sizeof(fka)
    );
}

static struct spasm_kslot * select_mmid_iq64_kernel(
    const struct spasm_ggml_backend_ctx * bctx,
    enum ggml_type as_type
) {
    switch (as_type) {
        case GGML_TYPE_IQ2_S:   return SPASM_KMM(bctx, "mul_mat_id_iq2_s_q8_1_wmma64");
        case GGML_TYPE_IQ2_XS:  return SPASM_KMM(bctx, "mul_mat_id_iq2_xs_q8_1_wmma64");
        case GGML_TYPE_IQ2_XXS: return SPASM_KMM(bctx, "mul_mat_id_iq2_xxs_q8_1_wmma64");
        case GGML_TYPE_IQ3_XXS: return SPASM_KMM(bctx, "mul_mat_id_iq3_xxs_q8_1_wmma64");
        case GGML_TYPE_IQ3_S:   return SPASM_KMM(bctx, "mul_mat_id_iq3_s_q8_1_wmma64");
        case GGML_TYPE_IQ1_M:   return SPASM_KMM(bctx, "mul_mat_id_iq1_m_q8_1_wmma64");
        default:                return NULL;
    }
}

bool spasm_mmi_supports_softcap_act(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * mmid_node,
    const struct ggml_tensor * b_in
) {
    if (!arch_is_rdna(bctx->dev_ctx->arch) || !SPASM_K(bctx, "quantize_softcap_q8_1") ||
        !mmid_node || !b_in || !mmid_node->src[0] || !mmid_node->src[2]) {
        return false;
    }
    const struct ggml_tensor * as  = mmid_node->src[0];
    const struct ggml_tensor * ids = mmid_node->src[2];
    const int64_t K      = as->ne[0];
    const int64_t n_mats = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (b_in->type != GGML_TYPE_F32 || b_in->ne[1] > 64 || (K % 256) != 0) {
        return false;
    }
    if (select_mmid_wmma32_kernel(bctx, mmid_node, as, b_in, ids, mmid_node, NULL) == NULL) {
        return false;
    }
    if (select_mmid_iq64_kernel(bctx, as->type) == NULL) {
        return false;
    }
    const int64_t total_pairs = n_tok * n_used;
    const uint32_t n_blks = (uint32_t)(K / 32);
    const uint64_t total_cols = (uint64_t)n_tok * (uint64_t)b_in->ne[1];
    const uint64_t qs_bytes_u64 = total_cols * (uint64_t)K;
    const uint64_t ds_bytes_u64 = total_cols * (uint64_t)n_blks * 8ULL;
    int64_t max_tiles64 = (n_mats + 1) + (total_pairs / 64);
    if (max_tiles64 > total_pairs) {
        max_tiles64 = total_pairs;
    }
    return max_tiles64 <= 65535 &&
           qs_bytes_u64 <= (uint64_t)UINT32_MAX &&
           ds_bytes_u64 <= (uint64_t)UINT32_MAX;
}

enum ggml_status op_mul_mat_id_softcap(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * b_in,
    float in_scale,
    float out_scale,
    uint32_t act_flags
) {
    const struct ggml_tensor * as  = dst->src[0];
    const struct ggml_tensor * ids = dst->src[2];
    const int64_t K      = as->ne[0];
    const int64_t M      = as->ne[1];
    const int64_t n_mats = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (M == 0 || n_used == 0 || n_tok == 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct spasm_kslot * iq64_kern = select_mmid_iq64_kernel(bctx, as->type);
    if (!iq64_kern) {
        return GGML_STATUS_FAILED;
    }
    const int64_t total_pairs = n_tok * n_used;
    const uint32_t n_blks = (uint32_t)(K / 32);
    const uint64_t total_cols = (uint64_t)n_tok * (uint64_t)b_in->ne[1];
    const uint64_t qs_bytes_u64 = total_cols * (uint64_t)K;
    const uint64_t ds_bytes_u64 = total_cols * (uint64_t)n_blks * 8ULL;
    int64_t max_tiles64 = (n_mats + 1) + (total_pairs / 64);
    if (max_tiles64 > total_pairs) {
        max_tiles64 = total_pairs;
    }
    const size_t tiles_bytes = (size_t)max_tiles64 * 512u;
    const size_t qs_off = (tiles_bytes + 255u) & ~(size_t)255u;
    const size_t ds_off = (qs_off + (size_t)qs_bytes_u64 + 255u) & ~(size_t)255u;
    const size_t total_scratch = ds_off + (size_t)ds_bytes_u64;
    if (!claim_q8_1_scratch(bctx, total_scratch)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    const uint64_t ptr_tiles = bctx->q8_1_scratch_va;
    const uint64_t ptr_qs    = bctx->q8_1_scratch_va + (uint64_t)qs_off;
    const uint64_t ptr_ds    = bctx->q8_1_scratch_va + (uint64_t)ds_off;
    const uint32_t n_used_mul = (n_used >= 2)
        ? (uint32_t)((((uint64_t)1u << 32) + (uint64_t)n_used - 1u) / (uint64_t)n_used)
        : 0u;
    struct ka_moe_group gka = {
        .ptr_ids     = tensor_va(ids),
        .ptr_tiles   = ptr_tiles,
        .ids_nb0     = (uint32_t)ids->nb[0],
        .ids_nb1     = (uint32_t)ids->nb[1],
        .n_used      = (uint32_t)n_used,
        .n_tok       = (uint32_t)n_tok,
        .n_mats      = (uint32_t)n_mats,
        .max_tiles   = (uint32_t)max_tiles64,
        .n_used_mul  = n_used_mul,
        .total_pairs = (uint32_t)total_pairs,
        .pad         = {0u, 0u, 0u, 0u},
    };
    bctx->next_no_barrier = false;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_KD(bctx, "moe_group_ids", "TILE_SHIFT=6"),
        256u, 1u, 1u,
        256u, 1u, 1u,
        0u, &gka, sizeof(gka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        return st;
    }
    struct ka_quantize_softcap_q8_1 qka = {
        .ptr_src    = tensor_va(b_in),
        .ptr_qs     = ptr_qs,
        .ptr_ds     = ptr_ds,
        .n_blks     = n_blks,
        .nb11       = (uint32_t)b_in->nb[1],
        .nb12       = (uint32_t)b_in->nb[2],
        .n_cols     = (uint32_t)b_in->ne[1],
        .k_bytes    = (uint32_t)K,
        .flags      = act_flags,
        .in_scale   = in_scale,
        .out_scale  = out_scale,
        .neg_2s_l2e = -2.0f * in_scale * 1.4426950408889634f,
        .pad        = 0u,
    };
    const uint32_t q_gx = ((n_blks + 31u) / 32u) * 128u;
    bctx->next_no_barrier = true;
    st = dispatch_async(
        bctx, SPASM_K(bctx, "quantize_softcap_q8_1"),
        q_gx, (uint32_t)b_in->ne[1], (uint32_t)n_tok,
        128u, 1u, 1u,
        0u, &qka, sizeof(qka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        return st;
    }
    struct ka_mul_mat_id_iq_q8_1_wmma64 mka = {
        .ptr_a     = tensor_va(as),
        .ptr_qs    = ptr_qs,
        .ptr_ds    = ptr_ds,
        .ptr_c     = tensor_va(dst),
        .ptr_tiles = ptr_tiles,
        .ptr_lut   = iq_lut_va_for_type(bctx->dev_ctx, as->type),
        .k_blks    = n_blks,
        .m         = (uint32_t)M,
        .nb01      = (uint32_t)as->nb[1],
        .nb02      = (uint32_t)as->nb[2],
        .nb1       = (uint32_t)dst->nb[1],
        .nb2       = (uint32_t)dst->nb[2],
        .b_ne1     = (uint32_t)b_in->ne[1],
        .pad       = 0u,
    };
    return dispatch_async(
        bctx, iq64_kern,
        (uint32_t)(((M + 63) / 64) * 128), (uint32_t)max_tiles64, 1u,
        128u, 1u, 1u,
        0u, &mka, sizeof(mka)
    );
}

enum ggml_status op_mul_mat_id(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst
) {
    bool wscale_folded = false;
    enum ggml_status st = op_mul_mat_id_ex(bctx, dst, dst, NULL, NULL, &wscale_folded);
    if (st != GGML_STATUS_SUCCESS || dst->src[3] == NULL || wscale_folded) {
        return st;
    }
    const struct ggml_tensor * scale = dst->src[3];
    const struct ggml_tensor * ids   = dst->src[2];
    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    bctx->next_no_barrier = false;
    const int64_t ne0  = dst->ne[0];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const bool per_ch_exp = (scale->ne[0] == ne0 && scale->ne[1] == ne02);
    const bool per_expert = (!per_ch_exp && ggml_nelements(scale) == ne02);
    const uint32_t s_nb0    = per_ch_exp ? (uint32_t)scale->nb[0] : 0u;
    const uint32_t s_exp_nb = per_ch_exp ? (uint32_t)scale->nb[1]
                            : per_expert ? (uint32_t)scale->nb[0]
                            : 0u;
    const uint64_t base_d = tensor_va(dst);
    const uint64_t base_s = tensor_va(scale);
    const uint64_t base_i = tensor_va(ids);
    const uint32_t grid_x = align_up_u32((uint32_t)ne0, 64u);

    for (int64_t i20 = 0; i20 < ne2; i20 += 65535) {
        int64_t c2 = ne2 - i20;
        if (c2 > 65535) c2 = 65535;
        struct ka_mul_mat_id_scale ka = {
            .ptr_dst   = base_d + (uint64_t)i20 * dst->nb[2],
            .ptr_scale = base_s,
            .ptr_ids   = base_i + (uint64_t)i20 * ids->nb[1],
            .ne0       = (uint32_t)ne0,
            .dst_nb1   = (uint32_t)dst->nb[1],
            .dst_nb2   = (uint32_t)dst->nb[2],
            .ids_nb0   = (uint32_t)ids->nb[0],
            .ids_nb1   = (uint32_t)ids->nb[1],
            .s_nb0     = s_nb0,
            .s_exp_nb  = s_exp_nb,
            .pad       = {0u, 0u, 0u},
        };
        st = dispatch_async(
            bctx, SPASM_K(bctx, "mul_mat_id_scale_f32"),
            grid_x, (uint32_t)ne1, (uint32_t)c2,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}


bool spasm_mmi_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * as  = op->src[0];
    const struct ggml_tensor * b   = op->src[1];
    const struct ggml_tensor * ids = op->src[2];
    if ((b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16 && b->type != GGML_TYPE_BF16) ||
        op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (!spasm_is_supported_weight_type(as->type) ||
        !spasm_weight_k_align_ok(as->type, as->ne[0])) {
        return false;
    }
    if (spasm_is_ext_quant_weight(as->type) && ids->ne[1] > 65535) {
        return false;
    }
    if (as->nb[0] != ggml_type_size(as->type) ||
        b->nb[0] != ggml_type_size(b->type) ||
        ids->nb[0] != sizeof(int32_t) ||
        !ggml_is_contiguous(op)) {
        return false;
    }
    if (as->ne[3] != 1 || b->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (b->ne[1] != 1 && b->ne[1] != ids->ne[0]) {
        return false;
    }
    if (ids->ne[0] > 65535 ||
        as->ne[0] > (int64_t)UINT32_MAX ||
        as->ne[1] > (int64_t)(UINT32_MAX / 32u) ||
        as->nb[1] > (size_t)UINT32_MAX ||
        as->nb[2] > (size_t)UINT32_MAX ||
        b->nb[1]  > (size_t)UINT32_MAX ||
        b->nb[2]  > (size_t)UINT32_MAX ||
        ids->nb[1] > (size_t)UINT32_MAX ||
        op->nb[1] > (size_t)UINT32_MAX ||
        op->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    if (op->src[3] != NULL) {
        const struct ggml_tensor * sc = op->src[3];
        if (sc->type != GGML_TYPE_F32 ||
            sc->nb[0] > (size_t)UINT32_MAX ||
            sc->nb[1] > (size_t)UINT32_MAX ||
            (uint64_t)op->ne[0] * sc->nb[0] > (uint64_t)UINT32_MAX) {
            return false;
        }
    }
    return true;
}
