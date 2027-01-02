#include "spasm_internal.h"

#define SPASM_HAZARD_MAX 64

struct spasm_va_range {
    uint64_t lo;
    uint64_t hi;
};

struct spasm_hazard_state {
    struct spasm_va_range writes[SPASM_HAZARD_MAX];
    struct spasm_va_range reads[SPASM_HAZARD_MAX];
    uint32_t n_writes;
    uint32_t n_reads;
};

static bool tensor_va_range(const struct ggml_tensor * t, struct spasm_va_range * out) {
    if (!t || !t->data) {
        return false;
    }
    uint64_t base = (uint64_t)(uintptr_t)t->data;
    size_t blck  = (size_t)ggml_blck_size(t->type);
    size_t tsize = ggml_type_size(t->type);
    uint64_t max_off = (uint64_t)tsize;
    if (t->ne[0] > 0 && blck > 0) {
        uint64_t nb0_cnt = ((uint64_t)t->ne[0] + blck - 1u) / blck;
        if (nb0_cnt > 1u) {
            max_off += (nb0_cnt - 1u) * (uint64_t)t->nb[0];
        }
    }
    for (int d = 1; d < GGML_MAX_DIMS; d++) {
        if (t->ne[d] > 1) {
            max_off += (uint64_t)(t->ne[d] - 1) * (uint64_t)t->nb[d];
        }
    }
    uint64_t nb = (uint64_t)ggml_nbytes(t);
    if (nb > max_off) {
        max_off = nb;
    }
    out->lo = base;
    out->hi = base + max_off;
    return true;
}

static bool va_overlaps(const struct spasm_va_range * a, const struct spasm_va_range * b) {
    return a->lo < b->hi && b->lo < a->hi;
}

static bool hazard_prepare_multi(
    struct spasm_hazard_state * haz,
    const struct ggml_tensor * const * dsts,
    int n_dsts,
    const struct ggml_tensor * const * srcs,
    int n_srcs
) {
    struct spasm_va_range w_rngs[4];
    struct spasm_va_range r_rngs[16];
    int n_w = 0;
    int n_r = 0;
    for (int d = 0; d < n_dsts && d < 4; d++) {
        if (dsts[d] && tensor_va_range(dsts[d], &w_rngs[n_w])) {
            n_w++;
        }
    }
    for (int s = 0; s < n_srcs && s < 16; s++) {
        if (srcs[s] && tensor_va_range(srcs[s], &r_rngs[n_r])) {
            n_r++;
        }
    }

    bool need_barrier = (haz->n_writes == 0 && haz->n_reads == 0) ||
                        (haz->n_writes + (uint32_t)n_w > SPASM_HAZARD_MAX) ||
                        (haz->n_reads + (uint32_t)n_r > SPASM_HAZARD_MAX);

    if (!need_barrier) {
        for (int r = 0; r < n_r && !need_barrier; r++) {
            for (uint32_t w = 0; w < haz->n_writes; w++) {
                if (va_overlaps(&r_rngs[r], &haz->writes[w])) {
                    need_barrier = true;
                    break;
                }
            }
        }
    }
    if (!need_barrier) {
        for (int d = 0; d < n_w && !need_barrier; d++) {
            for (uint32_t w = 0; w < haz->n_writes && !need_barrier; w++) {
                if (va_overlaps(&w_rngs[d], &haz->writes[w])) {
                    need_barrier = true;
                }
            }
            for (uint32_t r = 0; r < haz->n_reads && !need_barrier; r++) {
                if (va_overlaps(&w_rngs[d], &haz->reads[r])) {
                    need_barrier = true;
                }
            }
        }
    }

    if (need_barrier) {
        haz->n_writes = 0;
        haz->n_reads  = 0;
    }
    for (int d = 0; d < n_w && haz->n_writes < SPASM_HAZARD_MAX; d++) {
        haz->writes[haz->n_writes++] = w_rngs[d];
    }
    for (int r = 0; r < n_r && haz->n_reads < SPASM_HAZARD_MAX; r++) {
        haz->reads[haz->n_reads++] = r_rngs[r];
    }
    return !need_barrier;
}

static bool hazard_prepare(
    struct spasm_hazard_state * haz,
    const struct ggml_tensor * dst,
    const struct ggml_tensor * const * srcs,
    int n_srcs
) {
    return hazard_prepare_multi(haz, &dst, 1, srcs, n_srcs);
}

static void ref_table_reset(struct spasm_ggml_backend_ctx * bctx, int n_nodes) {
    uint32_t need = (uint32_t)(n_nodes > 0 ? n_nodes : 1) * 4u;
    if (need < 1024u) {
        need = 1024u;
    }
    uint32_t cap = 1024u;
    while (cap < need && cap < (1u << 24)) {
        cap <<= 1;
    }
    if (cap > bctx->ref_cap) {
        struct spasm_ref_slot * nt = (struct spasm_ref_slot *)calloc(cap, sizeof(*nt));
        if (!nt) {
            return;
        }
        free(bctx->ref_table);
        bctx->ref_table = nt;
        bctx->ref_cap   = cap;
        bctx->ref_epoch = 0u;
    }
    bctx->ref_epoch++;
    if (bctx->ref_epoch == 0u) {
        memset(bctx->ref_table, 0, (size_t)bctx->ref_cap * sizeof(*bctx->ref_table));
        bctx->ref_epoch = 1u;
    }
}

static inline uint32_t ref_hash_ptr(const struct ggml_tensor * p, uint32_t mask) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x & mask;
}

static void ref_table_inc(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p) {
    if (!p || !bctx->ref_table) {
        return;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            s->ptr      = p;
            s->count    = 1u;
            s->epoch    = epoch;
            s->node_idx = -1;
            return;
        }
        if (s->ptr == p) {
            s->count++;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static void ref_table_set_node(struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p, int32_t node_idx) {
    if (!p || !bctx->ref_table) {
        return;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            s->ptr      = p;
            s->count    = 0u;
            s->epoch    = epoch;
            s->node_idx = node_idx;
            return;
        }
        if (s->ptr == p) {
            s->node_idx = node_idx;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static int32_t ref_table_node_idx(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p) {
    if (!p || !bctx->ref_table) {
        return -1;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        const struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            return -1;
        }
        if (s->ptr == p) {
            return s->node_idx;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static uint32_t ref_table_get(const struct spasm_ggml_backend_ctx * bctx, const struct ggml_tensor * p) {
    if (!p || !bctx->ref_table) {
        return UINT32_MAX;
    }
    const uint32_t mask  = bctx->ref_cap - 1u;
    const uint32_t epoch = bctx->ref_epoch;
    uint32_t idx = ref_hash_ptr(p, mask);
    for (uint32_t step = 0; step < bctx->ref_cap; step++) {
        const struct spasm_ref_slot * s = &bctx->ref_table[idx];
        if (s->epoch != epoch) {
            return 0u;
        }
        if (s->ptr == p) {
            return s->count;
        }
        idx = (idx + 1u) & mask;
    }
    return UINT32_MAX;
}

static int next_compute_node_idx(const struct ggml_cgraph * cgraph, int after_idx, int n_nodes) {
    for (int k = after_idx + 1; k < n_nodes; k++) {
        struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        return k;
    }
    return -1;
}

static bool can_fuse_rms_norm_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * node,
    struct ggml_tensor ** out_next,
    const struct ggml_tensor ** out_w,
    float * out_scale,
    int * out_last_idx
) {
    if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, node) != 1u) {
        return false;
    }
    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    const struct ggml_tensor * prev_t = node;
    float scale = 1.0f;
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op == GGML_OP_SCALE &&
        next->src[0] == node &&
        next->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(node->src[0], next) &&
        (next->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, next) == 1u) {
        float sc = 1.0f, bias = 0.0f;
        memcpy(&sc,   (const char *)next->op_params + 0, sizeof(float));
        memcpy(&bias, (const char *)next->op_params + 4, sizeof(float));
        if (bias == 0.0f) {
            int mul_idx = next_compute_node_idx(cgraph, next_idx, n_nodes);
            if (mul_idx >= 0) {
                scale    = sc;
                prev_t   = next;
                next_idx = mul_idx;
                next     = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
            }
        }
    }
    if (next->op != GGML_OP_MUL ||
        (next->src[0] != prev_t && next->src[1] != prev_t)) {
        return false;
    }
    const struct ggml_tensor * w = (next->src[0] == prev_t) ? next->src[1] : next->src[0];
    if (w == NULL ||
        w->type != GGML_TYPE_F32 ||
        w->ne[0] != node->ne[0] ||
        (w->ne[1] != 1 && w->ne[1] != node->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] != sizeof(float) ||
        w->nb[1] > (size_t)UINT32_MAX ||
        w->data == next->data ||
        !ggml_are_same_shape(node->src[0], next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    {
        struct spasm_va_range r_d, r_s;
        if (tensor_va_range(next, &r_d)) {
            if (tensor_va_range(w, &r_s) && va_overlaps(&r_d, &r_s)) {
                return false;
            }
            if (tensor_va_range(node->src[0], &r_s) && va_overlaps(&r_d, &r_s)) {
                if (next->data != node->src[0]->data ||
                    (next->ne[1] > 1 && next->nb[1] != node->src[0]->nb[1]) ||
                    (next->ne[2] > 1 && next->nb[2] != node->src[0]->nb[2])) {
                    return false;
                }
            }
        }
    }
    *out_next     = next;
    *out_w        = w;
    if (out_scale) {
        *out_scale = scale;
    }
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_add_rms_norm_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * add_node,
    struct ggml_tensor ** out_add_out,
    const struct ggml_tensor ** out_scale_t,
    struct ggml_tensor ** out_norm,
    struct ggml_tensor ** out_mul,
    const struct ggml_tensor ** out_w,
    int * out_last_idx
) {
    const struct ggml_tensor * a = add_node->src[0];
    const struct ggml_tensor * b = add_node->src[1];
    if (!a || !b ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || add_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add_node) ||
        !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add_node) ||
        add_node->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * add_out = (struct ggml_tensor *)add_node;
    const struct ggml_tensor * scale_t = NULL;
    int norm_idx = next_idx;
    struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (cand->op == GGML_OP_MUL &&
        (add_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, add_node) == 1u &&
        cand->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(cand) &&
        ggml_are_same_shape(cand, add_node)) {
        const struct ggml_tensor * sc = NULL;
        if (cand->src[0] == add_node && cand->src[1] != add_node) {
            sc = cand->src[1];
        } else if (cand->src[1] == add_node && cand->src[0] != add_node) {
            sc = cand->src[0];
        }
        if (sc && sc->type == GGML_TYPE_F32 && ggml_nelements(sc) == 1) {
            int ni = next_compute_node_idx(cgraph, next_idx, n_nodes);
            if (ni >= 0) {
                add_out  = cand;
                scale_t  = sc;
                norm_idx = ni;
            }
        }
    }
    struct ggml_tensor * norm_node = ggml_graph_node((struct ggml_cgraph *)cgraph, norm_idx);
    if (norm_node->op != GGML_OP_RMS_NORM ||
        norm_node->src[0] != add_out) {
        return false;
    }
    struct ggml_tensor * mul_node = NULL;
    const struct ggml_tensor * w = NULL;
    float rms_sc = 1.0f;
    int mul_idx = norm_idx;
    if (!can_fuse_rms_norm_mul(bctx, cgraph, norm_idx, n_nodes, norm_node, &mul_node, &w, &rms_sc, &mul_idx) ||
        rms_sc != 1.0f || w->ne[1] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) ||
        add_out->data == w->data ||
        mul_node->data == add_out->data) {
        return false;
    }
    /* Guard against cross-WG partial VA overlap: ggml_gallocr may reuse dead
     * ADD input buffers (a or b) for the downstream norm_out (mul_node) at a
     * non-zero row offset. Exact same-VA aliasing (e.g. add_out == a or
     * mul_node == b) is safe because each WG processes one row end-to-end,
     * whereas shifted overlap lets WG r+k clobber row r before WG r reads it. */
    {
        struct spasm_va_range r_ao, r_no, r_s;
        if (tensor_va_range(add_out, &r_ao)) {
            if ((tensor_va_range(a, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != a->data) ||
                (tensor_va_range(b, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != b->data) ||
                (scale_t != NULL && tensor_va_range(scale_t, &r_s) && va_overlaps(&r_ao, &r_s)) ||
                (tensor_va_range(w, &r_s) && va_overlaps(&r_ao, &r_s))) {
                return false;
            }
        }
        if (tensor_va_range(mul_node, &r_no)) {
            if ((tensor_va_range(a, &r_s) && va_overlaps(&r_no, &r_s) && mul_node->data != a->data) ||
                (tensor_va_range(b, &r_s) && va_overlaps(&r_no, &r_s) && mul_node->data != b->data) ||
                (scale_t != NULL && tensor_va_range(scale_t, &r_s) && va_overlaps(&r_no, &r_s)) ||
                (tensor_va_range(w, &r_s) && va_overlaps(&r_no, &r_s)) ||
                (tensor_va_range(add_out, &r_s) && va_overlaps(&r_no, &r_s))) {
                return false;
            }
        }
    }
    *out_add_out  = add_out;
    *out_scale_t  = scale_t;
    *out_norm     = norm_node;
    *out_mul      = mul_node;
    *out_w        = w;
    *out_last_idx = mul_idx;
    return true;
}

static bool can_fuse_rms_add_rms(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * rms1_node,
    const struct ggml_tensor ** out_w1,
    const struct ggml_tensor ** out_res,
    struct ggml_tensor ** out_add_out,
    const struct ggml_tensor ** out_scale_t,
    struct ggml_tensor ** out_norm2,
    struct ggml_tensor ** out_mul2,
    const struct ggml_tensor ** out_w2,
    int * out_last_idx
) {
    if (!SPASM_K(bctx, "rms_norm_mul_add_rms_norm_mul_q8_1_w64")) {
        return false;
    }
    const struct ggml_tensor * x = rms1_node->src[0];
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        rms1_node->ne[1] < 1 || rms1_node->ne[1] > 16 || rms1_node->ne[2] != 1 || rms1_node->ne[3] != 1 ||
        rms1_node->ne[0] < 256 || rms1_node->ne[0] > 8192 || (rms1_node->ne[0] % 32) != 0) {
        return false;
    }
    struct ggml_tensor * mul1 = NULL;
    const struct ggml_tensor * w1 = NULL;
    float sc1 = 1.0f;
    int mul1_idx = i;
    if (!can_fuse_rms_norm_mul(bctx, cgraph, i, n_nodes, rms1_node, &mul1, &w1, &sc1, &mul1_idx) ||
        sc1 != 1.0f || w1->ne[1] != 1 ||
        (mul1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, mul1) != 1u) {
        return false;
    }
    int add_idx = next_compute_node_idx(cgraph, mul1_idx, n_nodes);
    if (add_idx < 0) {
        return false;
    }
    struct ggml_tensor * add_node = ggml_graph_node((struct ggml_cgraph *)cgraph, add_idx);
    if (add_node->op != GGML_OP_ADD) {
        return false;
    }
    const struct ggml_tensor * res = NULL;
    if (add_node->src[0] == mul1 && add_node->src[1] != mul1) {
        res = add_node->src[1];
    } else if (add_node->src[1] == mul1 && add_node->src[0] != mul1) {
        res = add_node->src[0];
    } else {
        return false;
    }
    struct ggml_tensor * add_out = NULL;
    const struct ggml_tensor * scale_t = NULL;
    struct ggml_tensor * norm2 = NULL;
    struct ggml_tensor * mul2 = NULL;
    const struct ggml_tensor * w2 = NULL;
    int last_idx = add_idx;
    if (!can_fuse_add_rms_norm_mul(bctx, cgraph, add_idx, n_nodes, add_node,
                                   &add_out, &scale_t, &norm2, &mul2, &w2, &last_idx)) {
        return false;
    }
    /* Phase 1 reads x completely into registers before Phase 2 writes add_out, and
     * Phase 2 reads w1/res/scale_t completely before Phase 3 writes mul2 (norm2),
     * so add_out or mul2 aliasing x (or mul2 aliasing res) is completely safe. */
    struct spasm_va_range r_ao, r_m2, r_s;
    if (tensor_va_range(add_out, &r_ao)) {
        if ((tensor_va_range(w1, &r_s) && va_overlaps(&r_ao, &r_s)) ||
            (tensor_va_range(w2, &r_s) && va_overlaps(&r_ao, &r_s)) ||
            (scale_t && tensor_va_range(scale_t, &r_s) && va_overlaps(&r_ao, &r_s)) ||
            (tensor_va_range(x, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != x->data) ||
            (tensor_va_range(res, &r_s) && va_overlaps(&r_ao, &r_s) && add_out->data != res->data)) {
            return false;
        }
    }
    if (tensor_va_range(mul2, &r_m2)) {
        if ((tensor_va_range(w2, &r_s) && va_overlaps(&r_m2, &r_s)) ||
            (tensor_va_range(x, &r_s) && va_overlaps(&r_m2, &r_s) && mul2->data != x->data) ||
            (tensor_va_range(res, &r_s) && va_overlaps(&r_m2, &r_s) && mul2->data != res->data) ||
            (tensor_va_range(add_out, &r_s) && va_overlaps(&r_m2, &r_s))) {
            return false;
        }
    }
    *out_w1       = w1;
    *out_res      = res;
    *out_add_out  = add_out;
    *out_scale_t  = scale_t;
    *out_norm2    = norm2;
    *out_mul2     = mul2;
    *out_w2       = w2;
    *out_last_idx = last_idx;
    return true;
}

static enum ggml_status op_rms_add_rms_q8_1_r35(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * rms1_node,
    const struct ggml_tensor * w1,
    const struct ggml_tensor * res,
    struct ggml_tensor * add_out,
    const struct ggml_tensor * scale_t,
    const struct ggml_tensor * norm2_node,
    const struct ggml_tensor * w2,
    struct ggml_tensor * mul2
) {
    const uint32_t ne00  = (uint32_t)rms1_node->ne[0];
    const uint32_t nrows = (uint32_t)rms1_node->ne[1];
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, rms1_node->op_params, sizeof(float));
    memcpy(&eps2, norm2_node->op_params, sizeof(float));

    const size_t qs_bytes   = (size_t)nrows * (size_t)ne00;
    const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
    const size_t ds_bytes   = (size_t)nrows * (size_t)(ne00 / 32u) * 8u;
    const size_t need_bytes = ds_off + ds_bytes;
    if (!ensure_q8_1_scratch(bctx, need_bytes)) {
        return GGML_STATUS_FAILED;
    }
    bctx->next_no_barrier = false;
    bctx->moe_tiles_valid = false;

    const uint64_t base_m2 = tensor_va(mul2);
    struct ka_rms_add_rms_q8_1 ka = {
        .ptr_x       = tensor_va(rms1_node->src[0]),
        .ptr_w1      = tensor_va(w1),
        .ptr_res     = tensor_va(res),
        .ptr_add_out = tensor_va(add_out),
        .ptr_w2      = tensor_va(w2),
        .ptr_norm2   = base_m2,
        .ptr_scale   = scale_t ? tensor_va(scale_t) : 0u,
        .ptr_qs      = bctx->q8_1_scratch_va,
        .ptr_ds      = bctx->q8_1_scratch_va + (uint64_t)ds_off,
        .ne00        = ne00,
        .eps1        = eps1,
        .eps2        = eps2,
        .inv_ne00    = 1.0f / (float)ne00,
        .pad         = {0u, 0u},
    };
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "rms_norm_mul_add_rms_norm_mul_q8_1_w64"),
        256u, nrows, 1u,
        256u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        bctx->q8_1_valid = false;
        return st;
    }
    bctx->q8_1_valid  = true;
    bctx->q8_1_src_lo = base_m2;
    bctx->q8_1_src_hi = base_m2 + q8_1_tensor_va_span(mul2);
    bctx->q8_1_k      = ne00;
    bctx->q8_1_n      = nrows;
    bctx->q8_1_ne12   = 1u;
    bctx->q8_1_nb11   = (uint32_t)mul2->nb[1];
    bctx->q8_1_nb12   = (uint32_t)mul2->nb[2];
    return GGML_STATUS_SUCCESS;
}

static bool can_fuse_add_chain(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * first_add,
    const struct ggml_tensor * out_srcs[8],
    int * out_count,
    struct ggml_tensor ** out_last_add,
    int * out_last_idx
) {
    if (i + 1 >= n_nodes || (first_add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (first_add->type != GGML_TYPE_F32 ||
        first_add->ne[2] != 1 || first_add->ne[3] != 1 ||
        first_add->ne[0] <= 0 || first_add->ne[0] > (int64_t)UINT32_MAX ||
        first_add->ne[1] <= 0 || first_add->ne[1] > 65535 ||
        first_add->nb[0] != sizeof(float) ||
        first_add->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * s0 = first_add->src[0];
    const struct ggml_tensor * s1 = first_add->src[1];
    if (!s0 || !s1 ||
        s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(s0, first_add) || !ggml_are_same_shape(s1, first_add) ||
        s0->nb[0] != sizeof(float) || s1->nb[0] != sizeof(float) ||
        s0->nb[1] > (size_t)UINT32_MAX ||
        (first_add->ne[1] > 1 && s1->nb[1] != s0->nb[1])) {
        return false;
    }

    const struct ggml_tensor * srcs[8];
    srcs[0] = s0;
    srcs[1] = s1;
    int count = 2;

    struct ggml_tensor * prev = (struct ggml_tensor *)first_add;
    int prev_idx = i;

    while (count < 8) {
        if ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, prev) != 1u) {
            break;
        }
        int next_idx = -1;
        for (int k = prev_idx + 1; k < n_nodes; k++) {
            struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
            if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            next_idx = k;
            break;
        }
        if (next_idx < 0) {
            break;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
        if (cand->op != GGML_OP_ADD) {
            break;
        }
        /* Leave residual ADD + RMS_NORM + MUL intact for fuse_add_rms */
        struct ggml_tensor * dao = NULL;
        const struct ggml_tensor * dsc = NULL;
        struct ggml_tensor * dn = NULL;
        struct ggml_tensor * dm = NULL;
        const struct ggml_tensor * dw = NULL;
        int dlast = next_idx;
        if (can_fuse_add_rms_norm_mul(bctx, cgraph, next_idx, n_nodes, cand, &dao, &dsc, &dn, &dm, &dw, &dlast)) {
            break;
        }
        const struct ggml_tensor * other = NULL;
        if (cand->src[0] == prev && cand->src[1] != prev) {
            other = cand->src[1];
        } else if (cand->src[1] == prev && cand->src[0] != prev) {
            other = cand->src[0];
        } else {
            break;
        }
        if (!other ||
            other->type != GGML_TYPE_F32 || cand->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(other, first_add) || !ggml_are_same_shape(cand, first_add) ||
            other->nb[0] != sizeof(float) || cand->nb[0] != sizeof(float) ||
            cand->nb[1] > (size_t)UINT32_MAX ||
            (first_add->ne[1] > 1 && other->nb[1] != srcs[0]->nb[1])) {
            break;
        }

        srcs[count++] = other;
        prev = cand;
        prev_idx = next_idx;
    }

    if (count < 3) {
        return false;
    }

    /* Ensure final dst does not partially overlap any input unless exact same address & row stride */
    struct spasm_va_range d_rng;
    if (tensor_va_range(prev, &d_rng)) {
        for (int p = 0; p < count; p++) {
            struct spasm_va_range s_rng;
            if (tensor_va_range(srcs[p], &s_rng) && va_overlaps(&d_rng, &s_rng)) {
                if (prev->data != srcs[p]->data ||
                    (prev->ne[1] > 1 && prev->nb[1] != srcs[p]->nb[1])) {
                    return false;
                }
            }
        }
    }

    for (int p = 0; p < count; p++) {
        out_srcs[p] = srcs[p];
    }
    *out_count    = count;
    *out_last_add = prev;
    *out_last_idx = prev_idx;
    return true;
}

static enum ggml_status op_add_n_f32(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * const srcs[8],
    int count,
    struct ggml_tensor * dst
) {
    struct ka_add_n ka;
    memset(&ka, 0, sizeof(ka));
    for (int p = 0; p < count; p++) {
        ka.ptr_in[p] = tensor_va(srcs[p]);
    }
    ka.ptr_dst = tensor_va(dst);
    ka.ne0     = (uint32_t)dst->ne[0];
    ka.count   = (uint32_t)count;
    ka.src_nb1 = (uint32_t)srcs[0]->nb[1];
    ka.dst_nb1 = (uint32_t)dst->nb[1];
    return dispatch_spcl_tile(
        bctx, SPASM_K(bctx, "add_n_f32"),
        ka.ne0, 64u, (uint32_t)dst->ne[1], 1u,
        &ka, sizeof(ka)
    );
}

static enum ggml_status op_weighted_sum(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * x,
    const struct ggml_tensor * w,
    struct ggml_tensor * dst
) {
    const uint32_t ne0    = (uint32_t)x->ne[0];
    const uint32_t n_used = (uint32_t)x->ne[1];
    const uint32_t n_tok  = (uint32_t)x->ne[2];
    if (ne0 == 0u || n_used == 0u || n_tok == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_weighted_sum ka = {
        .ptr_x   = tensor_va(x),
        .ptr_w   = tensor_va(w),
        .ptr_dst = tensor_va(dst),
        .ne0     = ne0,
        .n_used  = n_used,
        .x_nb1   = (uint32_t)x->nb[1],
        .x_nb2   = (uint32_t)x->nb[2],
        .w_nb1   = (uint32_t)w->nb[1],
        .w_nb2   = (uint32_t)w->nb[2],
        .dst_nb1 = (uint32_t)dst->nb[1],
        .pad     = {0u, 0u, 0u},
    };
    const uint32_t n_vec = (ne0 + 3u) / 4u;
    return dispatch_async(
        bctx, SPASM_K(bctx, "weighted_sum_f32"),
        align_up_u32(n_vec > 0u ? n_vec : 1u, 64u), n_tok, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_unary_mul(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * a,
    const struct ggml_tensor * b,
    const struct ggml_tensor * add_other,
    struct ggml_tensor * dst,
    uint32_t mode
) {
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    if (mode == 3u) {
        return op_sigmoid_strided_mul(bctx, a, b, dst);
    }
    /* RDNA 3.5 decode/speculative fast path: vectorized b128 silu/sigmoid*b + fused Q8_1
     * (eliminates 40 quantize_q8_1 dispatches + barriers on Qwen4 ssm_out & attn_out!). */
    if (SPASM_K(bctx, "glu_q8_1_w64") != NULL &&
        add_other == NULL && (mode == 0u || mode == 1u) &&
        dst->ne[3] == 1 &&
        n >= 64 && (n % 32) == 0 && n <= 65536 &&
        ggml_is_contiguous(dst) && ggml_is_contiguous(a) && ggml_is_contiguous(b)) {
        const uint32_t nc = (uint32_t)n;
        const size_t qs_bytes   = (size_t)nc;
        const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
        const size_t ds_bytes   = (size_t)(nc / 32u) * 8u;
        const size_t need_bytes = ds_off + ds_bytes;
        if (ensure_q8_1_scratch(bctx, need_bytes)) {
            if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
                bctx->next_no_barrier = false;
            }
            bctx->moe_tiles_valid = false;
            const uint64_t base_d = tensor_va(dst);
            struct ka_glu_q8_1 ka = {
                .ptr_a  = tensor_va(a),
                .ptr_b  = tensor_va(b),
                .ptr_c  = base_d,
                .ptr_qs = bctx->q8_1_scratch_va,
                .ptr_ds = bctx->q8_1_scratch_va + (uint64_t)ds_off,
                .nc     = nc,
                .op_id  = (mode == 0u) ? 2u : 3u,
                .nb1_a  = 0u,
                .nb1_b  = 0u,
                .nb1_c  = 0u,
                .pad    = 0u,
            };
            const uint32_t n_vec4 = nc / 4u;
            const uint32_t grid_x = ((n_vec4 + 63u) / 64u) * 64u;
            enum ggml_status st = dispatch_async(
                bctx, SPASM_K(bctx, "glu_q8_1_w64"),
                grid_x, 1u, 1u,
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
            bctx->q8_1_n      = 1u;
            bctx->q8_1_ne12   = 1u;
            bctx->q8_1_nb11   = (uint32_t)((size_t)nc * sizeof(float));
            bctx->q8_1_nb12   = (uint32_t)((size_t)nc * sizeof(float));
            return GGML_STATUS_SUCCESS;
        }
    }
    struct ka_unary_mul ka = {
        .ptr_a   = tensor_va(a),
        .ptr_b   = tensor_va(b),
        .ptr_dst = tensor_va(dst),
        .n       = (uint32_t)n,
        .mode    = mode,
        .ptr_add = add_other ? tensor_va(add_other) : 0u,
        .pad     = {0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "unary_mul_f32"),
        align_up_u32((uint32_t)n, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static enum ggml_status op_gdn_gate(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * a,
    const struct ggml_tensor * b,
    const struct ggml_tensor * c,
    struct ggml_tensor * dst
) {
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return GGML_STATUS_SUCCESS;
    }
    struct ka_gdn_gate ka = {
        .ptr_a   = tensor_va(a),
        .ptr_b   = tensor_va(b),
        .ptr_c   = tensor_va(c),
        .ptr_dst = tensor_va(dst),
        .n       = (uint32_t)n,
        .pad     = {0u, 0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "gdn_gate_f32"),
        align_up_u32((uint32_t)n, 64u), 1u, 1u,
        64u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static bool is_flat_zero_view_of(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * t,
    const struct ggml_tensor * base
) {
    if (t == base) {
        return true;
    }
    if (!t || !base) {
        return false;
    }
    if (t->view_src == base &&
        t->view_offs == 0u &&
        t->type == base->type &&
        ggml_is_contiguous(t) &&
        ggml_nelements(t) == ggml_nelements(base) &&
        (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, t) == 1u) {
        return true;
    }
    return false;
}

static bool can_fuse_rms_norm_scale(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * node,
    struct ggml_tensor ** out_next,
    float * out_scale,
    int * out_last_idx
) {
    if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        node->ne[0] <= 0 || node->ne[0] > 4096 ||
        ref_table_get(bctx, node) != 1u) {
        return false;
    }
    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_SCALE ||
        next->src[0] != node ||
        next->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(node->src[0], next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const char *)next->op_params + 0, sizeof(float));
    memcpy(&bias,  (const char *)next->op_params + 4, sizeof(float));
    if (bias != 0.0f) {
        return false;
    }
    {
        struct spasm_va_range r_d, r_s;
        if (tensor_va_range(next, &r_d) &&
            tensor_va_range(node->src[0], &r_s) && va_overlaps(&r_d, &r_s)) {
            if (next->data != node->src[0]->data ||
                (next->ne[1] > 1 && next->nb[1] != node->src[0]->nb[1]) ||
                (next->ne[2] > 1 && next->nb[2] != node->src[0]->nb[2])) {
                return false;
            }
        }
    }
    *out_next     = next;
    *out_scale    = scale;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_ssm_conv_silu(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * node,
    struct ggml_tensor ** out_next,
    int * out_last_idx
) {
    if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, node) != 1u) {
        return false;
    }
    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_UNARY ||
        ggml_get_unary_op(next) != GGML_UNARY_OP_SILU ||
        next->src[0] != node ||
        next->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(node, next) ||
        next->nb[0] != sizeof(float)) {
        return false;
    }
    struct spasm_va_range d_rng, s0_rng, s1_rng;
    if (tensor_va_range(next, &d_rng)) {
        if ((tensor_va_range(node->src[0], &s0_rng) && va_overlaps(&d_rng, &s0_rng)) ||
            (tensor_va_range(node->src[1], &s1_rng) && va_overlaps(&d_rng, &s1_rng))) {
            return false;
        }
    }
    *out_next     = next;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_gdn_gate(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * add_node,
    const struct ggml_tensor ** out_a,
    const struct ggml_tensor ** out_b,
    const struct ggml_tensor ** out_c,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if ((add_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, add_node) != 1u) {
        return false;
    }
    const struct ggml_tensor * a = add_node->src[0];
    const struct ggml_tensor * b = add_node->src[1];
    const int64_t n = ggml_nelements(add_node);
    if (!a || !b || n <= 0 || n > (int64_t)UINT32_MAX ||
        add_node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(add_node) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        !ggml_are_same_shape(a, add_node) || !ggml_are_same_shape(b, add_node)) {
        return false;
    }
    int sp_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (sp_idx < 0) {
        return false;
    }
    struct ggml_tensor * sp_node = ggml_graph_node((struct ggml_cgraph *)cgraph, sp_idx);
    if (sp_node->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sp_node) != GGML_UNARY_OP_SOFTPLUS ||
        !is_flat_zero_view_of(bctx, sp_node->src[0], add_node) ||
        (sp_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, sp_node) != 1u ||
        sp_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sp_node)) {
        return false;
    }
    int mul_idx = next_compute_node_idx(cgraph, sp_idx, n_nodes);
    if (mul_idx < 0) {
        return false;
    }
    struct ggml_tensor * mul_node = ggml_graph_node((struct ggml_cgraph *)cgraph, mul_idx);
    if (mul_node->op != GGML_OP_MUL ||
        mul_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mul_node)) {
        return false;
    }
    const struct ggml_tensor * c = NULL;
    const struct ggml_tensor * sp_op = NULL;
    if (is_flat_zero_view_of(bctx, mul_node->src[0], sp_node)) {
        sp_op = mul_node->src[0];
        c     = mul_node->src[1];
    } else if (is_flat_zero_view_of(bctx, mul_node->src[1], sp_node)) {
        sp_op = mul_node->src[1];
        c     = mul_node->src[0];
    } else {
        return false;
    }
    if (!c || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) ||
        !ggml_are_same_shape(sp_op, c) || !ggml_are_same_shape(sp_op, mul_node)) {
        return false;
    }
    struct spasm_va_range d_rng, s_rng;
    if (tensor_va_range(mul_node, &d_rng)) {
        const struct ggml_tensor * ins[3] = { a, b, c };
        for (int k = 0; k < 3; k++) {
            if (tensor_va_range(ins[k], &s_rng) && va_overlaps(&d_rng, &s_rng) &&
                mul_node->data != ins[k]->data) {
                return false;
            }
        }
    }
    *out_a        = a;
    *out_b        = b;
    *out_c        = c;
    *out_dst      = mul_node;
    *out_last_idx = mul_idx;
    return true;
}

static bool is_sole_flat_view_chain(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * t,
    const struct ggml_tensor * base
) {
    if (!t || !base) {
        return false;
    }
    if (t == base) {
        return ref_table_get(bctx, base) == 1u;
    }
    uint32_t chain_len = 0u;
    uint32_t expected_base_refs = 1u;
    const struct ggml_tensor * cur = t;
    while (cur != base && chain_len < 4u) {
        if (!cur->src[0] ||
            (cur->view_src != cur->src[0] && cur->view_src != base) ||
            cur->view_offs != 0u ||
            cur->type != base->type ||
            !ggml_is_contiguous(cur) ||
            ggml_nelements(cur) != ggml_nelements(base) ||
            (cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, cur) != 1u ||
            (cur->op != GGML_OP_RESHAPE && cur->op != GGML_OP_VIEW)) {
            return false;
        }
        if (cur->view_src == base && cur->src[0] != base) {
            expected_base_refs++;
        }
        cur = cur->src[0];
        chain_len++;
    }
    if (cur != base || chain_len == 0u) {
        return false;
    }
    return ref_table_get(bctx, base) == expected_base_refs;
}

static bool can_fuse_fa_output_gate(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * fa_node,
    const struct ggml_tensor ** out_gate,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if (!fa_node || fa_node->op != GGML_OP_FLASH_ATTN_EXT ||
        (fa_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        fa_node->type != GGML_TYPE_F32 ||
        fa_node->nb[0] != sizeof(float) ||
        fa_node->ne[0] <= 0 || fa_node->ne[0] > 512 ||
        fa_node->ne[1] <= 0 || fa_node->ne[1] > 65535 ||
        fa_node->ne[2] <= 0 || fa_node->ne[2] > 65535 ||
        fa_node->ne[3] <= 0 || fa_node->ne[3] > 65535 ||
        !ggml_is_contiguous(fa_node)) {
        return false;
    }
    int u_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (u_idx < 0) {
        return false;
    }
    struct ggml_tensor * u_node = ggml_graph_node((struct ggml_cgraph *)cgraph, u_idx);
    if (!u_node || u_node->op != GGML_OP_UNARY ||
        ggml_get_unary_op(u_node) != GGML_UNARY_OP_SIGMOID ||
        (u_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, u_node) != 1u ||
        u_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(u_node)) {
        return false;
    }
    const struct ggml_tensor * gate = u_node->src[0];
    if (!gate || gate->type != GGML_TYPE_F32 ||
        gate->nb[0] != sizeof(float) ||
        gate->ne[0] != fa_node->ne[0] ||
        gate->ne[1] != fa_node->ne[1] ||
        gate->ne[2] != fa_node->ne[2] ||
        gate->ne[3] != fa_node->ne[3] ||
        gate->nb[1] > (size_t)UINT32_MAX ||
        gate->nb[2] > (size_t)UINT32_MAX ||
        gate->nb[3] > (size_t)UINT32_MAX) {
        return false;
    }
    int m_idx = next_compute_node_idx(cgraph, u_idx, n_nodes);
    if (m_idx < 0) {
        return false;
    }
    struct ggml_tensor * m_node = ggml_graph_node((struct ggml_cgraph *)cgraph, m_idx);
    if (!m_node || m_node->op != GGML_OP_MUL ||
        m_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(m_node) ||
        m_node->ne[0] != fa_node->ne[0] ||
        m_node->ne[1] != fa_node->ne[1] ||
        m_node->ne[2] != fa_node->ne[2] ||
        m_node->ne[3] != fa_node->ne[3] ||
        m_node->nb[0] != sizeof(float) ||
        m_node->nb[1] > (size_t)UINT32_MAX ||
        m_node->nb[2] > (size_t)UINT32_MAX ||
        m_node->nb[3] > (size_t)UINT32_MAX) {
        return false;
    }
    const bool s0_fa = is_sole_flat_view_chain(bctx, m_node->src[0], fa_node) &&
                       is_flat_zero_view_of(bctx, m_node->src[1], u_node);
    const bool s1_fa = is_sole_flat_view_chain(bctx, m_node->src[1], fa_node) &&
                       is_flat_zero_view_of(bctx, m_node->src[0], u_node);
    if (!s0_fa && !s1_fa) {
        return false;
    }
    /* Ensure m_node does not overlap gate or sinks (both read during split_reduce).
     * Note: m_node CAN safely alias q/k/v/mask (e.g. allocator reusing dead Q buffer),
     * because split_reduce and post-FA sigmoid_mul both run after a full barrier once
     * the FA kernel has finished reading q/k/v/mask! */
    struct spasm_va_range r_m, r_s;
    if (tensor_va_range(m_node, &r_m)) {
        if (tensor_va_range(gate, &r_s) && va_overlaps(&r_m, &r_s)) {
            return false;
        }
        if (fa_node->src[4] && tensor_va_range(fa_node->src[4], &r_s) && va_overlaps(&r_m, &r_s)) {
            return false;
        }
        if (tensor_va_range(fa_node, &r_s) && va_overlaps(&r_m, &r_s) && m_node->data != fa_node->data) {
            return false;
        }
    }
    /* Ensure gate does not overlap fa_node (in case non-split FA writes fa_node before reading gate). */
    struct spasm_va_range r_fa, r_g;
    if (tensor_va_range(fa_node, &r_fa) && tensor_va_range(gate, &r_g) && va_overlaps(&r_fa, &r_g)) {
        return false;
    }
    *out_gate     = gate;
    *out_dst      = m_node;
    *out_last_idx = m_idx;
    return true;
}

static bool can_fuse_unary_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * u_node,
    const struct ggml_tensor ** out_a,
    const struct ggml_tensor ** out_b,
    const struct ggml_tensor ** out_add,
    struct ggml_tensor ** out_dst,
    uint32_t * out_mode,
    int * out_last_idx
) {
    const enum ggml_unary_op uop = ggml_get_unary_op(u_node);
    if ((uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID) ||
        (u_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, u_node) != 1u ||
        u_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(u_node)) {
        return false;
    }
    const struct ggml_tensor * a = u_node->src[0];
    if (!a || a->type != GGML_TYPE_F32) {
        return false;
    }
    const bool a_contig = ggml_is_contiguous(a);
    const bool a_strided_sig = (!a_contig && uop == GGML_UNARY_OP_SIGMOID &&
        a->nb[0] == sizeof(float) &&
        a->ne[0] > 0 && a->ne[0] <= (int64_t)UINT32_MAX &&
        a->ne[1] > 0 && a->ne[1] <= 65535 &&
        a->ne[2] > 0 && a->ne[2] <= 65535 &&
        a->ne[3] > 0 && a->ne[3] <= 65535 &&
        a->nb[1] <= (size_t)UINT32_MAX &&
        a->nb[2] <= (size_t)UINT32_MAX);
    if (!a_contig && !a_strided_sig) {
        return false;
    }
    int mul_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (mul_idx < 0) {
        return false;
    }
    struct ggml_tensor * mul_node = ggml_graph_node((struct ggml_cgraph *)cgraph, mul_idx);
    const int64_t n = ggml_nelements(mul_node);
    if (mul_node->op != GGML_OP_MUL ||
        n <= 0 || n > (int64_t)UINT32_MAX ||
        mul_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mul_node)) {
        return false;
    }
    const struct ggml_tensor * u_op = NULL;
    const struct ggml_tensor * b    = NULL;
    if (is_flat_zero_view_of(bctx, mul_node->src[0], u_node)) {
        u_op = mul_node->src[0];
        b    = mul_node->src[1];
    } else if (is_flat_zero_view_of(bctx, mul_node->src[1], u_node)) {
        u_op = mul_node->src[1];
        b    = mul_node->src[0];
    } else {
        return false;
    }
    if (!b || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b)) {
        return false;
    }

    uint32_t mode = 0u;
    if (a_strided_sig) {
        if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(b, mul_node) ||
            b->nb[1] > (size_t)UINT32_MAX || b->nb[2] > (size_t)UINT32_MAX ||
            mul_node->nb[1] > (size_t)UINT32_MAX || mul_node->nb[2] > (size_t)UINT32_MAX) {
            return false;
        }
        mode = 3u;
    } else if (ggml_are_same_shape(u_op, b) && ggml_are_same_shape(b, mul_node)) {
        mode = (uop == GGML_UNARY_OP_SILU) ? 0u : 1u;
    } else if (uop == GGML_UNARY_OP_SIGMOID &&
               ggml_nelements(u_op) == 1 &&
               ggml_are_same_shape(b, mul_node)) {
        mode = 2u;
    } else {
        return false;
    }

    struct ggml_tensor * dst_node = mul_node;
    const struct ggml_tensor * add_other = NULL;
    int last_idx = mul_idx;

    /* Optionally fuse trailing ADD: dst = unary(a) * b + c (e.g. Qwen3.6 moe_out + ffn_shexp_gated) */
    if (mode != 3u &&
        (mul_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, mul_node) == 1u) {
        int add_idx = next_compute_node_idx(cgraph, mul_idx, n_nodes);
        if (add_idx >= 0) {
            struct ggml_tensor * add_node = ggml_graph_node((struct ggml_cgraph *)cgraph, add_idx);
            if (add_node->op == GGML_OP_ADD &&
                add_node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(add_node) &&
                ggml_nelements(add_node) == n) {
                struct ggml_tensor * dao = NULL, * dn = NULL, * dm = NULL;
                const struct ggml_tensor * dsc = NULL, * dw = NULL;
                int dlast = add_idx;
                if (!can_fuse_add_rms_norm_mul(bctx, cgraph, add_idx, n_nodes, add_node, &dao, &dsc, &dn, &dm, &dw, &dlast)) {
                    const struct ggml_tensor * c = NULL;
                    const struct ggml_tensor * m_op = NULL;
                    if (is_flat_zero_view_of(bctx, add_node->src[0], mul_node)) {
                        m_op = add_node->src[0];
                        c    = add_node->src[1];
                    } else if (is_flat_zero_view_of(bctx, add_node->src[1], mul_node)) {
                        m_op = add_node->src[1];
                        c    = add_node->src[0];
                    }
                    if (c && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) &&
                        ggml_are_same_shape(m_op, c) && ggml_are_same_shape(m_op, add_node)) {
                        bool alias_ok = true;
                        struct spasm_va_range rd, rs;
                        if (tensor_va_range(add_node, &rd)) {
                            if (tensor_va_range(a, &rs) && va_overlaps(&rd, &rs) && (mode == 2u || add_node->data != a->data)) {
                                alias_ok = false;
                            }
                            if (tensor_va_range(b, &rs) && va_overlaps(&rd, &rs) && add_node->data != b->data) {
                                alias_ok = false;
                            }
                            if (tensor_va_range(c, &rs) && va_overlaps(&rd, &rs) && add_node->data != c->data) {
                                alias_ok = false;
                            }
                        }
                        if (alias_ok) {
                            dst_node  = add_node;
                            add_other = c;
                            last_idx  = add_idx;
                        }
                    }
                }
            }
        }
    }

    if (add_other == NULL) {
        struct spasm_va_range d_rng, s_rng;
        if (tensor_va_range(mul_node, &d_rng)) {
            if (tensor_va_range(a, &s_rng) && va_overlaps(&d_rng, &s_rng)) {
                if (mode == 2u || mul_node->data != a->data) {
                    return false;
                }
            }
            if (tensor_va_range(b, &s_rng) && va_overlaps(&d_rng, &s_rng) &&
                mul_node->data != b->data) {
                return false;
            }
        }
    }

    *out_a        = a;
    *out_b        = b;
    *out_add      = add_other;
    *out_dst      = dst_node;
    *out_mode     = mode;
    *out_last_idx = last_idx;
    return true;
}

static enum ggml_status op_scale_silu_q8_1(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * scale_node,
    const struct ggml_tensor * silu_node,
    float scale_val,
    bool write_scale
) {
    const struct ggml_tensor * src = scale_node->src[0];
    const uint32_t n_scale = (uint32_t)scale_node->ne[0];
    const uint32_t n_silu  = (uint32_t)silu_node->ne[0];
    const uint32_t n_rows  = (uint32_t)silu_node->ne[1];
    const size_t qs_bytes   = (size_t)n_rows * (size_t)n_silu;
    const size_t ds_off     = (qs_bytes + 255u) & ~(size_t)255u;
    const size_t ds_bytes   = (size_t)n_rows * (size_t)(n_silu / 32u) * 8u;
    const size_t need_bytes = ds_off + ds_bytes;
    if (!ensure_q8_1_scratch(bctx, need_bytes)) {
        return GGML_STATUS_FAILED;
    }
    if (bctx->q8_1_valid || bctx->moe_tiles_valid) {
        bctx->next_no_barrier = false;
    }
    bctx->moe_tiles_valid = false;
    const uint64_t base_si = tensor_va(silu_node);
    struct ka_scale_silu_q8_1 ka = {
        .ptr_src   = tensor_va(src),
        .ptr_scale = write_scale ? tensor_va(scale_node) : 0u,
        .ptr_silu  = base_si,
        .ptr_qs    = bctx->q8_1_scratch_va,
        .ptr_ds    = bctx->q8_1_scratch_va + (uint64_t)ds_off,
        .scale_val = scale_val,
        .n_scale   = n_scale,
        .n_silu    = n_silu,
        .nb_src1   = (uint32_t)src->nb[1],
        .nb_sc1    = (uint32_t)scale_node->nb[1],
        .nb_si1    = (uint32_t)silu_node->nb[1],
    };
    const uint32_t n_blks = n_silu / 32u;
    const uint32_t grid_x = ((n_blks + 31u) / 32u) * 128u;
    enum ggml_status st = dispatch_async(
        bctx, SPASM_K(bctx, "scale_silu_q8_1"),
        grid_x, n_rows, 1u,
        128u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
    if (st != GGML_STATUS_SUCCESS) {
        bctx->q8_1_valid = false;
        return st;
    }
    bctx->q8_1_valid  = true;
    bctx->q8_1_src_lo = base_si;
    bctx->q8_1_src_hi = base_si + q8_1_tensor_va_span(silu_node);
    bctx->q8_1_k      = n_silu;
    bctx->q8_1_n      = n_rows;
    bctx->q8_1_ne12   = 1u;
    bctx->q8_1_nb11   = (uint32_t)silu_node->nb[1];
    bctx->q8_1_nb12   = (uint32_t)silu_node->nb[2];
    return GGML_STATUS_SUCCESS;
}

static bool can_fuse_scale_silu_q8_1(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * scale_node,
    struct ggml_tensor ** out_silu,
    float * out_scale,
    bool * out_write_scale,
    int * out_last_idx
) {
    if (!SPASM_K(bctx, "scale_silu_q8_1") ||
        scale_node->op != GGML_OP_SCALE ||
        scale_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(scale_node) ||
        scale_node->ne[2] != 1 || scale_node->ne[3] != 1) {
        return false;
    }
    const struct ggml_tensor * src = scale_node->src[0];
    if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
        !ggml_are_same_shape(src, scale_node)) {
        return false;
    }
    float sc = 1.0f, bias = 0.0f;
    memcpy(&sc,   (const char *)scale_node->op_params + 0, sizeof(float));
    memcpy(&bias, (const char *)scale_node->op_params + 4, sizeof(float));
    if (bias != 0.0f) {
        return false;
    }
    int silu_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (silu_idx < 0) {
        return false;
    }
    struct ggml_tensor * silu_node = ggml_graph_node((struct ggml_cgraph *)cgraph, silu_idx);
    if (silu_node->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu_node) != GGML_UNARY_OP_SILU ||
        silu_node->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu_node) ||
        silu_node->ne[2] != 1 || silu_node->ne[3] != 1) {
        return false;
    }
    const struct ggml_tensor * silu_in = silu_node->src[0];
    if (!silu_in || silu_in->type != GGML_TYPE_F32 || silu_in->nb[0] != sizeof(float)) {
        return false;
    }
    const bool direct_match = (silu_in == scale_node);
    const bool prefix_view = (!direct_match &&
        silu_in->view_src == scale_node &&
        silu_in->view_offs == 0 &&
        silu_in->ne[2] == 1 && silu_in->ne[3] == 1 &&
        silu_in->ne[1] == scale_node->ne[1] &&
        silu_in->nb[1] == scale_node->nb[1]);
    if (!direct_match && !prefix_view) {
        return false;
    }
    const int64_t n_scale = scale_node->ne[0];
    const int64_t n_silu  = silu_node->ne[0];
    const int64_t n_rows  = silu_node->ne[1];
    if (n_silu < 32 || (n_silu % 32) != 0 || n_silu > n_scale ||
        (n_scale - n_silu) > 128 ||
        n_rows < 1 || n_rows > 15 ||
        n_scale > (int64_t)UINT32_MAX ||
        src->nb[1] > (size_t)UINT32_MAX ||
        scale_node->nb[1] > (size_t)UINT32_MAX ||
        silu_node->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    struct spasm_va_range r_src, r_sc, r_si;
    if (tensor_va_range(silu_node, &r_si)) {
        if (tensor_va_range(src, &r_src) && va_overlaps(&r_si, &r_src)) {
            return false;
        }
        if (tensor_va_range(scale_node, &r_sc) && va_overlaps(&r_si, &r_sc)) {
            return false;
        }
    }
    if (scale_node->data != src->data &&
        tensor_va_range(scale_node, &r_sc) && tensor_va_range(src, &r_src) &&
        va_overlaps(&r_sc, &r_src)) {
        return false;
    }
    const bool write_scale = (ref_table_get(bctx, scale_node) > 1u ||
                              (scale_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                              n_scale > n_silu);
    *out_silu        = silu_node;
    *out_scale       = sc;
    *out_write_scale = write_scale;
    *out_last_idx    = silu_idx;
    return true;
}

static bool can_fuse_unary_hc_post(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * u_node,
    const struct ggml_tensor ** out_post,
    struct ggml_tensor ** out_dst,
    float * out_scale,
    int * out_last_idx
) {
    if (ggml_get_unary_op(u_node) != GGML_UNARY_OP_SIGMOID ||
        (u_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, u_node) != 1u ||
        u_node->type != GGML_TYPE_F32) {
        return false;
    }
    const struct ggml_tensor * raw_post = u_node->src[0];
    if (!raw_post || raw_post->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(raw_post, u_node) ||
        raw_post->nb[0] > (size_t)UINT32_MAX ||
        raw_post->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }

    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    const struct ggml_tensor * cur = u_node;
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    float scale = 1.0f;

    if (next->op == GGML_OP_SCALE) {
        if (next->src[0] != cur ||
            next->type != GGML_TYPE_F32 ||
            (next->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, next) != 1u ||
            !ggml_are_same_shape(next, cur)) {
            return false;
        }
        float bias = 0.0f;
        memcpy(&scale, (const char *)next->op_params + 0, sizeof(float));
        memcpy(&bias,  (const char *)next->op_params + 4, sizeof(float));
        if (bias != 0.0f) {
            return false;
        }
        cur = next;
        next_idx = next_compute_node_idx(cgraph, next_idx, n_nodes);
        if (next_idx < 0) {
            return false;
        }
        next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    }

    if (next->op != GGML_OP_DSV4_HC_POST ||
        next->type != GGML_TYPE_F32 ||
        !next->src[0] || !next->src[1] || next->src[2] != cur ||
        next->src[0]->type != GGML_TYPE_F32 ||
        next->src[1]->type != GGML_TYPE_F32 ||
        (next->src[3] && next->src[3]->type != GGML_TYPE_F32)) {
        return false;
    }

    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(next, &r_d) && tensor_va_range(raw_post, &r_s) && va_overlaps(&r_d, &r_s)) {
        return false;
    }

    *out_post     = raw_post;
    *out_dst      = next;
    *out_scale    = scale;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_mul_add_n(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * mul_node,
    const struct ggml_tensor ** out_x,
    const struct ggml_tensor ** out_w,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if ((mul_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        mul_node->type != GGML_TYPE_F32 ||
        mul_node->ne[3] != 1 ||
        mul_node->ne[0] <= 0 || mul_node->ne[0] > (int64_t)UINT32_MAX ||
        mul_node->ne[1] < 2 || mul_node->ne[1] > 64 ||
        mul_node->ne[2] <= 0 || mul_node->ne[2] > 65535 ||
        mul_node->nb[0] != sizeof(float) ||
        mul_node->nb[1] == 0u) {
        return false;
    }
    const int64_t n_used = mul_node->ne[1];
    const int64_t n_tok  = mul_node->ne[2];
    if (ref_table_get(bctx, mul_node) != (uint32_t)n_used) {
        return false;
    }

    const struct ggml_tensor * x = mul_node->src[0];
    const struct ggml_tensor * w = mul_node->src[1];
    if (!x || !w) {
        return false;
    }
    if (w->ne[0] == mul_node->ne[0] && x->ne[0] == 1) {
        const struct ggml_tensor * tmp = x;
        x = w;
        w = tmp;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(x, mul_node) ||
        x->nb[0] != sizeof(float) ||
        w->ne[0] != 1 || w->ne[1] != n_used || w->ne[2] != n_tok || w->ne[3] != 1 ||
        x->nb[1] > (size_t)UINT32_MAX || x->nb[2] > (size_t)UINT32_MAX ||
        w->nb[1] > (size_t)UINT32_MAX || w->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int cur_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (cur_idx < 0) {
        return false;
    }
    struct ggml_tensor * cur = ggml_graph_node((struct ggml_cgraph *)cgraph, cur_idx);
    if (cur->op != GGML_OP_ADD) {
        return false;
    }

    uint64_t seen_mask = 0u;
    const struct ggml_tensor * ops[2] = { cur->src[0], cur->src[1] };
    for (int p = 0; p < 2; p++) {
        const struct ggml_tensor * v = ops[p];
        if (!v || v->view_src != mul_node ||
            v->type != GGML_TYPE_F32 ||
            v->ne[0] != mul_node->ne[0] || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) ||
            (n_tok > 1 && v->nb[1] != mul_node->nb[2]) ||
            (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, v) != 1u ||
            (v->view_offs % mul_node->nb[1]) != 0u) {
            return false;
        }
        uint64_t e = (uint64_t)(v->view_offs / mul_node->nb[1]);
        if (e >= (uint64_t)n_used || (seen_mask & (1ULL << e)) != 0u) {
            return false;
        }
        seen_mask |= (1ULL << e);
    }

    struct ggml_tensor * prev = cur;
    int prev_idx = cur_idx;
    for (int64_t step = 2; step < n_used; step++) {
        if ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, prev) != 1u) {
            return false;
        }
        int next_idx = next_compute_node_idx(cgraph, prev_idx, n_nodes);
        if (next_idx < 0) {
            return false;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
        if (cand->op != GGML_OP_ADD) {
            return false;
        }
        const struct ggml_tensor * v = NULL;
        if (cand->src[0] == prev && cand->src[1] != prev) {
            v = cand->src[1];
        } else if (cand->src[1] == prev && cand->src[0] != prev) {
            v = cand->src[0];
        } else {
            return false;
        }
        if (!v || v->view_src != mul_node ||
            v->type != GGML_TYPE_F32 ||
            v->ne[0] != mul_node->ne[0] || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) ||
            (n_tok > 1 && v->nb[1] != mul_node->nb[2]) ||
            (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, v) != 1u ||
            (v->view_offs % mul_node->nb[1]) != 0u) {
            return false;
        }
        uint64_t e = (uint64_t)(v->view_offs / mul_node->nb[1]);
        if (e >= (uint64_t)n_used || (seen_mask & (1ULL << e)) != 0u) {
            return false;
        }
        seen_mask |= (1ULL << e);
        prev     = cand;
        prev_idx = next_idx;
    }

    const uint64_t full_mask = (n_used == 64) ? ~0ULL : ((1ULL << n_used) - 1ULL);
    if (seen_mask != full_mask) {
        return false;
    }
    if (prev->type != GGML_TYPE_F32 ||
        prev->ne[0] != mul_node->ne[0] || prev->ne[1] != n_tok || prev->ne[2] != 1 || prev->ne[3] != 1 ||
        prev->nb[0] != sizeof(float) ||
        prev->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    struct spasm_va_range d_rng, x_rng, w_rng;
    if (tensor_va_range(prev, &d_rng)) {
        if (tensor_va_range(w, &w_rng) && va_overlaps(&d_rng, &w_rng)) {
            return false;
        }
        if (tensor_va_range(x, &x_rng) && va_overlaps(&d_rng, &x_rng)) {
            const uintptr_t pd = (uintptr_t)prev->data;
            const uintptr_t xd = (uintptr_t)x->data;
            if (n_tok > 1 || pd < xd || ((pd - xd) % x->nb[1]) != 0u) {
                return false;
            }
        }
    }

    *out_x        = x;
    *out_w        = w;
    *out_dst      = prev;
    *out_last_idx = prev_idx;
    return true;
}

static enum ggml_status op_topk_moe(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * logits,
    const struct ggml_tensor * bias,
    struct ggml_tensor * ids_dst,
    struct ggml_tensor * weights_dst,
    uint32_t n_used,
    uint32_t flags,
    float clamp_min,
    float clamp_max
) {
    const uint32_t n_exp = (uint32_t)logits->ne[0];
    const uint32_t n_tok = (uint32_t)logits->ne[1];
    if (n_exp == 0u || n_tok == 0u || n_used == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    const uint32_t weights_nb1 = (weights_dst->ne[0] == 1 && weights_dst->ne[1] == (int64_t)n_used)
        ? (uint32_t)weights_dst->nb[2]
        : (uint32_t)weights_dst->nb[1];
    struct ka_topk_moe ka = {
        .ptr_logits  = tensor_va(logits),
        .ptr_bias    = bias ? tensor_va(bias) : 0u,
        .ptr_ids     = tensor_va(ids_dst),
        .ptr_weights = tensor_va(weights_dst),
        .n_exp       = n_exp,
        .n_used      = n_used,
        .logits_nb1  = (uint32_t)logits->nb[1],
        .ids_nb1     = (uint32_t)ids_dst->nb[1],
        .weights_nb1 = weights_nb1,
        .flags       = flags,
        .clamp_min   = clamp_min,
        .clamp_max   = clamp_max,
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "topk_moe_f32"),
        32u, n_tok, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static bool can_fuse_topk_moe_presm(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * sm,
    const struct ggml_tensor ** out_logits,
    struct ggml_tensor ** out_ids,
    struct ggml_tensor ** out_weights,
    uint32_t * out_n_used,
    float * out_cmin,
    float * out_cmax,
    int * out_last_idx
) {
    if ((sm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sm->src[1] != NULL || sm->src[2] != NULL ||
        ref_table_get(bctx, sm) != 2u) {
        return false;
    }
    float sm_scale = 1.0f, sm_bias = 0.0f;
    memcpy(&sm_scale, (const char *)sm->op_params + 0, sizeof(float));
    memcpy(&sm_bias,  (const char *)sm->op_params + 4, sizeof(float));
    if (sm_scale != 1.0f || sm_bias != 0.0f) {
        return false;
    }
    const struct ggml_tensor * logits = sm->src[0];
    if (!logits || logits->type != GGML_TYPE_F32 ||
        logits->ne[0] <= 0 || logits->ne[0] > 512 ||
        logits->ne[1] <= 0 || logits->ne[1] > 65535 ||
        logits->ne[2] != 1 || logits->ne[3] != 1 ||
        logits->nb[0] != sizeof(float) || logits->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t n_exp = logits->ne[0];
    const int64_t n_tok = logits->ne[1];

    int as_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (as_idx < 0) return false;
    struct ggml_tensor * as = ggml_graph_node((struct ggml_cgraph *)cgraph, as_idx);
    if (as->op != GGML_OP_ARGSORT || as->src[0] != sm ||
        ((const int32_t *)as->op_params)[0] != (int32_t)GGML_SORT_ORDER_DESC ||
        as->type != GGML_TYPE_I32 ||
        as->ne[0] != n_exp || as->ne[1] != n_tok || as->ne[2] != 1 || as->ne[3] != 1 ||
        as->nb[0] != sizeof(int32_t) || as->nb[1] > (size_t)UINT32_MAX ||
        (as->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, as) != 1u) {
        return false;
    }

    int gr_idx = next_compute_node_idx(cgraph, as_idx, n_nodes);
    if (gr_idx < 0) return false;
    struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *)cgraph, gr_idx);
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, gr) != 1u) {
        return false;
    }
    const struct ggml_tensor * probs_3d = gr->src[0];
    const struct ggml_tensor * ids      = gr->src[1];
    if (!probs_3d || !ids ||
        !is_flat_zero_view_of(bctx, probs_3d, sm) ||
        probs_3d->ne[0] != 1 || probs_3d->ne[1] != n_exp || probs_3d->ne[2] != n_tok || probs_3d->ne[3] != 1 ||
        ids->view_src != as || ids->view_offs != 0u ||
        ids->type != GGML_TYPE_I32 ||
        ids->ne[0] <= 0 || ids->ne[0] > 32 || ids->ne[0] > n_exp ||
        ids->ne[1] != n_tok || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) ||
        (n_tok > 1 && ids->nb[1] != as->nb[1])) {
        return false;
    }
    const int64_t n_used = ids->ne[0];

    int sr_idx = next_compute_node_idx(cgraph, gr_idx, n_nodes);
    if (sr_idx < 0) return false;
    struct ggml_tensor * sr = ggml_graph_node((struct ggml_cgraph *)cgraph, sr_idx);
    if (sr->op != GGML_OP_SUM_ROWS || sr->type != GGML_TYPE_F32 ||
        (sr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, sr) != 1u) {
        return false;
    }
    const struct ggml_tensor * w2d = sr->src[0];
    if (!w2d || w2d->view_src != gr || w2d->view_offs != 0u ||
        w2d->type != GGML_TYPE_F32 || !ggml_is_contiguous(w2d) ||
        w2d->ne[0] != n_used || w2d->ne[1] != n_tok || w2d->ne[2] != 1 || w2d->ne[3] != 1 ||
        (w2d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, w2d) != 2u) {
        return false;
    }

    int cl_idx = next_compute_node_idx(cgraph, sr_idx, n_nodes);
    if (cl_idx < 0) return false;
    struct ggml_tensor * cl = ggml_graph_node((struct ggml_cgraph *)cgraph, cl_idx);
    if (cl->op != GGML_OP_CLAMP || cl->src[0] != sr || cl->type != GGML_TYPE_F32 ||
        (cl->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, cl) != 1u) {
        return false;
    }
    float cmin = 0.0f, cmax = 0.0f;
    memcpy(&cmin, (const char *)cl->op_params + 0, sizeof(float));
    memcpy(&cmax, (const char *)cl->op_params + 4, sizeof(float));

    int dv_idx = next_compute_node_idx(cgraph, cl_idx, n_nodes);
    if (dv_idx < 0) return false;
    struct ggml_tensor * dv = ggml_graph_node((struct ggml_cgraph *)cgraph, dv_idx);
    if (dv->op != GGML_OP_DIV || dv->src[0] != w2d || dv->src[1] != cl ||
        dv->type != GGML_TYPE_F32 ||
        dv->ne[0] != n_used || dv->ne[1] != n_tok || dv->ne[2] != 1 || dv->ne[3] != 1 ||
        dv->nb[0] != sizeof(float) || dv->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }

    struct spasm_va_range r_l, r_ids, r_w;
    if (tensor_va_range(as, &r_ids) && tensor_va_range(dv, &r_w)) {
        if (va_overlaps(&r_ids, &r_w)) {
            return false;
        }
        if (n_tok > 1 && tensor_va_range(logits, &r_l) &&
            (va_overlaps(&r_ids, &r_l) || va_overlaps(&r_w, &r_l))) {
            return false;
        }
    }

    *out_logits   = logits;
    *out_ids      = as;
    *out_weights  = dv;
    *out_n_used   = (uint32_t)n_used;
    *out_cmin     = cmin;
    *out_cmax     = cmax;
    *out_last_idx = dv_idx;
    return true;
}

static bool can_fuse_topk_moe_postsm(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * node,
    const struct ggml_tensor ** out_logits,
    const struct ggml_tensor ** out_bias,
    struct ggml_tensor ** out_ids,
    struct ggml_tensor ** out_weights,
    uint32_t * out_n_used,
    int * out_last_idx
) {
    const struct ggml_tensor * logits    = NULL;
    const struct ggml_tensor * bias      = NULL;
    const struct ggml_tensor * score_src = NULL;
    int as_idx = i;

    if (node->op == GGML_OP_ADD) {
        if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, node) != 2u ||
            node->type != GGML_TYPE_F32) {
            return false;
        }
        const struct ggml_tensor * s0 = node->src[0];
        const struct ggml_tensor * s1 = node->src[1];
        if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
            return false;
        }
        if (ggml_are_same_shape(s0, node) && s1->ne[0] == node->ne[0] &&
            s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1) {
            logits = s0;
            bias   = s1;
        } else if (ggml_are_same_shape(s1, node) && s0->ne[0] == node->ne[0] &&
                   s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1) {
            logits = s1;
            bias   = s0;
        } else {
            return false;
        }
        if (bias->nb[0] != sizeof(float)) {
            return false;
        }
        score_src = node;
        as_idx = next_compute_node_idx(cgraph, i, n_nodes);
        if (as_idx < 0) return false;
    } else if (node->op == GGML_OP_ARGSORT) {
        logits    = node->src[0];
        bias      = NULL;
        score_src = logits;
        as_idx    = i;
    } else {
        return false;
    }

    if (!logits || logits->type != GGML_TYPE_F32 ||
        logits->ne[0] <= 0 || logits->ne[0] > 512 ||
        logits->ne[1] <= 0 || logits->ne[1] > 65535 ||
        logits->ne[2] != 1 || logits->ne[3] != 1 ||
        logits->nb[0] != sizeof(float) || logits->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t n_exp = logits->ne[0];
    const int64_t n_tok = logits->ne[1];

    struct ggml_tensor * as = ggml_graph_node((struct ggml_cgraph *)cgraph, as_idx);
    if (as->op != GGML_OP_ARGSORT || as->src[0] != score_src ||
        ((const int32_t *)as->op_params)[0] != (int32_t)GGML_SORT_ORDER_DESC ||
        as->type != GGML_TYPE_I32 ||
        as->ne[0] != n_exp || as->ne[1] != n_tok || as->ne[2] != 1 || as->ne[3] != 1 ||
        as->nb[0] != sizeof(int32_t) || as->nb[1] > (size_t)UINT32_MAX ||
        (as->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, as) != 1u) {
        return false;
    }

    int gr_idx = next_compute_node_idx(cgraph, as_idx, n_nodes);
    if (gr_idx < 0) return false;
    struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *)cgraph, gr_idx);
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, gr) != 1u) {
        return false;
    }
    const struct ggml_tensor * probs_3d = gr->src[0];
    const struct ggml_tensor * ids      = gr->src[1];
    if (!probs_3d || !ids ||
        !is_flat_zero_view_of(bctx, probs_3d, score_src) ||
        probs_3d->ne[0] != 1 || probs_3d->ne[1] != n_exp || probs_3d->ne[2] != n_tok || probs_3d->ne[3] != 1 ||
        ids->view_src != as || ids->view_offs != 0u ||
        ids->type != GGML_TYPE_I32 ||
        ids->ne[0] <= 0 || ids->ne[0] > 32 || ids->ne[0] > n_exp ||
        ids->ne[1] != n_tok || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) ||
        (n_tok > 1 && ids->nb[1] != as->nb[1])) {
        return false;
    }
    const int64_t n_used = ids->ne[0];

    int sm_idx = next_compute_node_idx(cgraph, gr_idx, n_nodes);
    if (sm_idx < 0) return false;
    struct ggml_tensor * sm = ggml_graph_node((struct ggml_cgraph *)cgraph, sm_idx);
    if (sm->op != GGML_OP_SOFT_MAX ||
        sm->src[1] != NULL || sm->src[2] != NULL ||
        !is_flat_zero_view_of(bctx, sm->src[0], gr) ||
        sm->type != GGML_TYPE_F32 ||
        sm->ne[0] != n_used || sm->ne[1] != n_tok || sm->ne[2] != 1 || sm->ne[3] != 1 ||
        sm->nb[0] != sizeof(float) || sm->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    float sm_scale = 1.0f, sm_bias = 0.0f;
    memcpy(&sm_scale, (const char *)sm->op_params + 0, sizeof(float));
    memcpy(&sm_bias,  (const char *)sm->op_params + 4, sizeof(float));
    if (sm_scale != 1.0f || sm_bias != 0.0f) {
        return false;
    }

    struct spasm_va_range r_l, r_ids, r_w;
    if (tensor_va_range(as, &r_ids) && tensor_va_range(sm, &r_w)) {
        if (va_overlaps(&r_ids, &r_w)) {
            return false;
        }
        if (n_tok > 1 && tensor_va_range(logits, &r_l) &&
            (va_overlaps(&r_ids, &r_l) || va_overlaps(&r_w, &r_l))) {
            return false;
        }
    }

    *out_logits   = logits;
    *out_bias     = bias;
    *out_ids      = as;
    *out_weights  = sm;
    *out_n_used   = (uint32_t)n_used;
    *out_last_idx = sm_idx;
    return true;
}

static bool can_fuse_mul_mat_add(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * mm_node,
    const struct ggml_tensor ** out_bias,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if (!arch_is_rdna(bctx->dev_ctx->arch)) {
        return false;
    }
    if ((mm_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, mm_node) != 1u ||
        mm_node->type != GGML_TYPE_F32 ||
        mm_node->src[2] != NULL) {
        return false;
    }
    const struct ggml_tensor * src0 = mm_node->src[0];
    const struct ggml_tensor * src1 = mm_node->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K  = src0->ne[0];
    const int64_t M  = src0->ne[1];
    const int64_t N  = src1->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    if (M <= 0 || N <= 0 || N >= 16 || K < 8 || (K % 8) != 0 ||
        r2 < 1 || r2 > 65535 || src1->ne[2] > 65535 ||
        src0->nb[2] > (size_t)UINT32_MAX || src1->nb[1] > (size_t)UINT32_MAX ||
        src1->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_ADD ||
        next->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mm_node, next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX ||
        next->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    /* Keep ADD + RMS_NORM + MUL fusion intact if this ADD feeds an RMS_NORM */
    struct ggml_tensor * dao = NULL;
    const struct ggml_tensor * dsc = NULL;
    struct ggml_tensor * dn = NULL;
    struct ggml_tensor * dm = NULL;
    const struct ggml_tensor * dw = NULL;
    int dlast = next_idx;
    if (can_fuse_add_rms_norm_mul(bctx, cgraph, next_idx, n_nodes, next, &dao, &dsc, &dn, &dm, &dw, &dlast)) {
        return false;
    }

    const struct ggml_tensor * bias = NULL;
    if (next->src[0] == mm_node && next->src[1] != mm_node) {
        bias = next->src[1];
    } else if (next->src[1] == mm_node && next->src[0] != mm_node) {
        bias = next->src[0];
    } else {
        return false;
    }
    if (!bias || bias->type != GGML_TYPE_F32 ||
        bias->ne[0] != M || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
        bias->nb[0] != sizeof(float)) {
        return false;
    }

    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(next, &r_d)) {
        if ((tensor_va_range(src0, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(src1, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(bias, &r_s) && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }

    *out_bias     = bias;
    *out_dst      = next;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_mul_mat_id_add_id(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * mmid_node,
    const struct ggml_tensor ** out_bias,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if (!arch_is_rdna(bctx->dev_ctx->arch)) {
        return false;
    }
    if ((mmid_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, mmid_node) != 1u ||
        mmid_node->type != GGML_TYPE_F32 ||
        mmid_node->src[3] != NULL) {
        return false;
    }
    const struct ggml_tensor * as  = mmid_node->src[0];
    const struct ggml_tensor * b   = mmid_node->src[1];
    const struct ggml_tensor * ids = mmid_node->src[2];
    if (!as || !b || !ids || b->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t M      = as->ne[1];
    const int64_t n_mats = as->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (M <= 0 || n_used <= 0 || n_tok <= 0 || n_tok > 65535) {
        return false;
    }
    const bool ok_wmma32 = (select_mmid_wmma32_kernel(bctx, mmid_node, as, b, ids, mmid_node, NULL) != NULL);
    const bool ok_mxfp4_dec = (as->type == GGML_TYPE_MXFP4 &&
                               !(n_tok >= 8 || (n_tok >= 4 && (n_tok * n_used) * 2 >= n_mats)));
    if (!ok_wmma32 && !ok_mxfp4_dec) {
        return false;
    }

    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_ADD_ID ||
        next->src[0] != mmid_node ||
        next->src[2] != ids ||
        next->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mmid_node, next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX ||
        next->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * bias = next->src[1];
    if (!bias || bias->type != GGML_TYPE_F32 ||
        bias->ne[0] != M || bias->ne[1] != n_mats ||
        bias->nb[0] != sizeof(float) || bias->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }

    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(next, &r_d)) {
        if ((tensor_va_range(as, &r_s)   && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(b, &r_s)    && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(ids, &r_s)  && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(bias, &r_s) && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }

    *out_bias     = bias;
    *out_dst      = next;
    *out_last_idx = next_idx;
    return true;
}

static bool can_fuse_mul_mat_id_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * mmid_node,
    const struct ggml_tensor ** out_scale,
    struct ggml_tensor ** out_dst,
    int * out_last_idx
) {
    if (!arch_is_rdna(bctx->dev_ctx->arch)) {
        return false;
    }
    if ((mmid_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, mmid_node) != 1u ||
        mmid_node->type != GGML_TYPE_F32 ||
        mmid_node->src[3] != NULL) {
        return false;
    }
    const struct ggml_tensor * as  = mmid_node->src[0];
    const struct ggml_tensor * b   = mmid_node->src[1];
    const struct ggml_tensor * ids = mmid_node->src[2];
    if (!as || !b || !ids || b->type != GGML_TYPE_F32 ||
        select_mmid_f32_decode_kernel(bctx, as, b, ids, mmid_node) == NULL) {
        return false;
    }

    int next_idx = next_compute_node_idx(cgraph, i, n_nodes);
    if (next_idx < 0) {
        return false;
    }
    struct ggml_tensor * next = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    if (next->op != GGML_OP_MUL ||
        next->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mmid_node, next) ||
        next->nb[0] != sizeof(float) ||
        next->nb[1] > (size_t)UINT32_MAX ||
        next->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    /* Keep MUL + ADD_N fusion intact if it would fire on next */
    const struct ggml_tensor * dummy_a = NULL, * dummy_b = NULL;
    struct ggml_tensor * dummy_dst = NULL;
    int dummy_last = next_idx;
    if (can_fuse_mul_add_n(bctx, cgraph, next_idx, n_nodes, next, &dummy_a, &dummy_b, &dummy_dst, &dummy_last)) {
        return false;
    }
    const struct ggml_tensor * sc = NULL;
    if (next->src[0] == mmid_node && next->src[1] != mmid_node) {
        sc = next->src[1];
    } else if (next->src[1] == mmid_node && next->src[0] != mmid_node) {
        sc = next->src[0];
    } else {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (!sc || sc->type != GGML_TYPE_F32 ||
        sc->ne[0] != 1 ||
        (sc->ne[1] != n_used && sc->ne[1] != 1) ||
        (sc->ne[2] != n_tok  && sc->ne[2] != 1) ||
        sc->ne[3] != 1 ||
        sc->nb[1] > (size_t)UINT32_MAX ||
        sc->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(next, &r_d)) {
        if ((tensor_va_range(as, &r_s)  && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(b, &r_s)   && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(ids, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(sc, &r_s)  && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }
    *out_scale    = sc;
    *out_dst      = next;
    *out_last_idx = next_idx;
    return true;
}

static bool is_valid_fused_rope(
    const struct ggml_tensor * rope_node,
    const struct ggml_tensor * expected_src0
) {
    if (!rope_node || rope_node->op != GGML_OP_ROPE ||
        rope_node->src[0] != expected_src0 ||
        rope_node->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(rope_node, expected_src0) ||
        rope_node->ne[2] <= 0 || rope_node->ne[2] > 65535 || rope_node->ne[3] != 1 ||
        rope_node->nb[0] != sizeof(float) ||
        rope_node->nb[1] > (size_t)UINT32_MAX ||
        rope_node->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * pos = rope_node->src[1];
    if (!pos || pos->type != GGML_TYPE_I32 || pos->nb[0] > (size_t)UINT32_MAX) {
        return false;
    }
    const int32_t * ip = (const int32_t *)rope_node->op_params;
    const int32_t n_dims = ip[1];
    const int32_t mode   = ip[2];
    const int32_t n_offs = ip[15];
    if (n_dims < 0 || (n_dims & 1) != 0 || n_offs < 0 ||
        (int64_t)n_offs + (int64_t)n_dims > expected_src0->ne[0]) {
        return false;
    }
    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
        float ext_factor = 0.0f, attn_factor = 1.0f;
        memcpy(&ext_factor,  ip + 7, sizeof(float));
        memcpy(&attn_factor, ip + 8, sizeof(float));
        const uint32_t sect_dims = (uint32_t)ip[11] + (uint32_t)ip[12] + (uint32_t)ip[13] + (uint32_t)ip[14];
        if (ext_factor != 0.0f || attn_factor != 1.0f ||
            sect_dims == 0u ||
            (uint64_t)rope_node->ne[2] * pos->nb[0] > (uint64_t)UINT32_MAX) {
            return false;
        }
    }
    return true;
}

static int next_compute_node_idx_skip(
    const struct ggml_cgraph * cgraph,
    int after_idx,
    int n_nodes,
    const uint8_t * node_done
) {
    for (int k = after_idx + 1; k < n_nodes; k++) {
        if (node_done && node_done[k]) {
            continue;
        }
        struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        return k;
    }
    return -1;
}

static struct ggml_tensor * try_match_set_rows_after(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int prev_idx,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * prev_node,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * w,
    const struct ggml_tensor * rope_node,
    const struct ggml_tensor ** out_idx,
    int * out_sr_idx
) {
    if ((prev_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, prev_node) != 1u) {
        return NULL;
    }
    const int64_t head_dim = prev_node->ne[0];
    const int64_t n_head   = prev_node->ne[1];
    const int64_t n_tok    = prev_node->ne[2];
    if (prev_node->nb[0] != sizeof(float) ||
        prev_node->nb[1] != (size_t)head_dim * sizeof(float)) {
        return NULL;
    }

    /* Scan up to 4 compute nodes ahead (ISWA graphs emit v_cur between k_cur and cpy_k) */
    int sr_idx = -1;
    int scan_idx = prev_idx;
    struct ggml_tensor * sr = NULL;
    for (int step = 0; step < 4; step++) {
        int cand_idx = next_compute_node_idx_skip(cgraph, scan_idx, n_nodes, node_done);
        if (cand_idx < 0) {
            break;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, cand_idx);
        if (cand->op == GGML_OP_SET_ROWS && cand->src[0] && cand->src[0]->view_src == prev_node) {
            sr_idx = cand_idx;
            sr = cand;
            break;
        }
        scan_idx = cand_idx;
    }
    if (sr == NULL) {
        return NULL;
    }
    if ((sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_Q8_0) ||
        sr->ne[0] != head_dim * n_head ||
        sr->ne[2] != 1 || sr->ne[3] != 1 ||
        sr->nb[1] > (size_t)UINT32_MAX) {
        return NULL;
    }
    if (sr->type == GGML_TYPE_Q8_0 && ((head_dim % 32) != 0 || head_dim > 1024)) {
        return NULL;
    }
    const struct ggml_tensor * v   = sr->src[0];
    const struct ggml_tensor * idx = sr->src[1];
    if (!v || !idx ||
        v->view_src != prev_node || v->view_offs != 0u ||
        v->type != GGML_TYPE_F32 ||
        (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, v) != 1u ||
        v->ne[0] != head_dim * n_head || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1 ||
        v->nb[0] != sizeof(float) ||
        (n_tok > 1 && v->nb[1] != prev_node->nb[2]) ||
        idx->type != GGML_TYPE_I64 ||
        idx->ne[0] != n_tok || idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1 ||
        idx->nb[0] > (size_t)UINT32_MAX) {
        return NULL;
    }
    struct spasm_va_range r_d, r_idx, r_s;
    const bool has_rd   = tensor_va_range(sr, &r_d);
    const bool has_ridx = tensor_va_range(idx, &r_idx);
    if (has_rd) {
        if ((tensor_va_range(src0, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (w && tensor_va_range(w, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (has_ridx && va_overlaps(&r_d, &r_idx))) {
            return NULL;
        }
        if (rope_node) {
            if ((rope_node->src[1] && tensor_va_range(rope_node->src[1], &r_s) && va_overlaps(&r_d, &r_s)) ||
                (rope_node->src[2] && tensor_va_range(rope_node->src[2], &r_s) && va_overlaps(&r_d, &r_s))) {
                return NULL;
            }
        }
    }
    /* Verify no intervening compute node reads/writes sr or writes idx */
    for (int m = prev_idx + 1; m < sr_idx; m++) {
        if (node_done && node_done[m]) {
            continue;
        }
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, m);
        if ((mid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mid->op == GGML_OP_NONE || mid->op == GGML_OP_RESHAPE ||
            mid->op == GGML_OP_VIEW || mid->op == GGML_OP_PERMUTE ||
            mid->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (tensor_va_range(mid, &r_s)) {
            if ((has_rd && va_overlaps(&r_d, &r_s)) ||
                (has_ridx && va_overlaps(&r_idx, &r_s))) {
                return NULL;
            }
        }
        if (has_rd) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (mid->src[s] && tensor_va_range(mid->src[s], &r_s) && va_overlaps(&r_d, &r_s)) {
                    return NULL;
                }
            }
        }
    }
    *out_idx    = idx;
    *out_sr_idx = sr_idx;
    return sr;
}

static bool can_fuse_fwht_set_rows(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * mm_node,
    const struct ggml_tensor ** out_idx,
    struct ggml_tensor ** out_dst,
    int * out_skip_idx
) {
    if (!mm_node || mm_node->src[2] != NULL ||
        (mm_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        !can_use_fwht(mm_node, mm_node->src[1], mm_node)) {
        return false;
    }
    const int64_t K = mm_node->src[0]->ne[0];

    int sr_idx = -1;
    int scan_idx = i;
    struct ggml_tensor * sr = NULL;
    for (int step = 0; step < 4; step++) {
        int cand_idx = next_compute_node_idx_skip(cgraph, scan_idx, n_nodes, node_done);
        if (cand_idx < 0) {
            break;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, cand_idx);
        if (cand->op == GGML_OP_SET_ROWS && cand->src[0] && cand->src[0]->view_src == mm_node) {
            sr_idx = cand_idx;
            sr = cand;
            break;
        }
        scan_idx = cand_idx;
    }
    if (sr == NULL || (sr->type != GGML_TYPE_Q8_0 && sr->type != GGML_TYPE_Q4_0) ||
        sr->ne[2] != 1 || sr->ne[3] != 1 ||
        sr->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * v   = sr->src[0];
    const struct ggml_tensor * idx = sr->src[1];
    if (!v || !idx ||
        v->view_src != mm_node || v->view_offs != 0u ||
        v->type != GGML_TYPE_F32 ||
        (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, v) != 1u ||
        !ggml_is_contiguous(v) ||
        v->ne[0] != sr->ne[0] ||
        (v->ne[0] % K) != 0 ||
        v->ne[1] <= 0 || v->ne[1] > 65535 ||
        v->ne[2] != 1 || v->ne[3] != 1 ||
        v->ne[0] * v->ne[1] != ggml_nelements(mm_node) ||
        v->nb[1] > (size_t)UINT32_MAX ||
        idx->type != GGML_TYPE_I64 ||
        idx->ne[0] != v->ne[1] || idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1 ||
        idx->nb[0] > (size_t)UINT32_MAX) {
        return false;
    }
    /* Verify no other node consumes mm_node or its intermediate reshape */
    if (v->src[0] == mm_node) {
        if (ref_table_get(bctx, mm_node) != 1u) {
            return false;
        }
    } else if (v->src[0] &&
               v->src[0]->op == GGML_OP_RESHAPE &&
               v->src[0]->src[0] == mm_node &&
               v->src[0]->view_src == mm_node &&
               (v->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
               ref_table_get(bctx, v->src[0]) == 1u &&
               ref_table_get(bctx, mm_node) == 2u) {
        /* mm_node -> reshape -> view -> set_rows */
    } else {
        return false;
    }

    struct spasm_va_range r_d, r_idx, r_s;
    const bool has_rd   = tensor_va_range(sr, &r_d);
    const bool has_ridx = tensor_va_range(idx, &r_idx);
    if (has_rd) {
        if ((tensor_va_range(mm_node->src[1], &r_s) && va_overlaps(&r_d, &r_s)) ||
            (has_ridx && va_overlaps(&r_d, &r_idx))) {
            return false;
        }
    }
    for (int m = i + 1; m < sr_idx; m++) {
        if (node_done && node_done[m]) {
            continue;
        }
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, m);
        if ((mid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mid->op == GGML_OP_NONE || mid->op == GGML_OP_RESHAPE ||
            mid->op == GGML_OP_VIEW || mid->op == GGML_OP_PERMUTE ||
            mid->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (tensor_va_range(mid, &r_s)) {
            if ((has_rd && va_overlaps(&r_d, &r_s)) ||
                (has_ridx && va_overlaps(&r_idx, &r_s))) {
                return false;
            }
        }
        if (has_rd) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (mid->src[s] && tensor_va_range(mid->src[s], &r_s) && va_overlaps(&r_d, &r_s)) {
                    return false;
                }
            }
        }
    }

    *out_idx      = idx;
    *out_dst      = sr;
    *out_skip_idx = sr_idx;
    return true;
}

static int qkv_find_node_back(
    const struct ggml_cgraph * cgraph,
    int before_idx,
    const struct ggml_tensor * target,
    int window
) {
    if (!target) {
        return -1;
    }
    int lo = before_idx - window;
    if (lo < 0) lo = 0;
    for (int k = before_idx - 1; k >= lo; k--) {
        if (ggml_graph_node((struct ggml_cgraph *)cgraph, k) == target) {
            return k;
        }
    }
    return -1;
}

static const struct ggml_tensor * qkv_peel_flat_views(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * t,
    bool check_sole,
    uint32_t * out_extra_refs
) {
    uint32_t extra = 0u;
    const struct ggml_tensor * cur = t;
    for (int step = 0; step < 3 && cur; step++) {
        if (cur->op != GGML_OP_RESHAPE && cur->op != GGML_OP_VIEW) {
            break;
        }
        if (!cur->src[0] || cur->view_offs != 0u || !ggml_is_contiguous(cur) ||
            ggml_nelements(cur) != ggml_nelements(cur->src[0])) {
            return NULL;
        }
        if (check_sole) {
            if ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ref_table_get(bctx, cur) != 1u) {
                return NULL;
            }
        }
        if (cur->view_src && cur->view_src != cur->src[0]) {
            extra++;
        }
        cur = cur->src[0];
    }
    if (out_extra_refs) {
        *out_extra_refs = extra;
    }
    return cur;
}

static bool qkv_valid_rope_for_prep(const struct ggml_tensor * r, uint32_t ne0) {
    if (!r || r->op != GGML_OP_ROPE || !is_valid_fused_rope(r, r->src[0])) {
        return false;
    }
    const int32_t * ip = (const int32_t *)r->op_params;
    const int32_t n_dims = ip[1];
    const int32_t mode   = ip[2];
    const int32_t n_offs = ip[15];
    if (n_offs != 0 || (uint32_t)n_dims > ne0) {
        return false;
    }
    if (n_dims != 0 && n_dims != 64 && n_dims != 128 && n_dims != 256 && n_dims != 512) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_NEOX || mode == GGML_ROPE_TYPE_NORMAL) {
        return true;
    }
    if ((mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) && n_dims <= 256) {
        return true;
    }
    return false;
}

struct qkv_branch_info {
    bool valid;
    int  nodes[5];
    int  n_nodes;
    int  min_idx;
    int  max_idx;
    uint32_t fwht_code;
    float    eps;
    const struct ggml_tensor * in_t;
    struct ggml_tensor       * out_t;
    const struct ggml_tensor * w_t;
    const struct ggml_tensor * rms_t;
    const struct ggml_tensor * rope_t;
    const struct ggml_tensor * idx_t;
    uint32_t in_nb1;
    uint32_t in_nb2;
    uint32_t out_nb1;
    uint32_t out_nb2;
};

static bool qkv_parse_branch(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int fa_idx,
    const uint8_t * node_done,
    struct ggml_tensor * tail_node,
    int tail_idx,
    bool is_q,
    bool allow_rope,
    uint32_t D,
    uint32_t H,
    uint32_t n_tok,
    struct qkv_branch_info * out
) {
    memset(out, 0, sizeof(*out));
    if (!tail_node || tail_idx < 0 || (node_done && node_done[tail_idx])) {
        return false;
    }
    const struct ggml_tensor * cur = tail_node;
    int cur_idx = tail_idx;
    if (!is_q) {
        /* tail_node is SET_ROWS */
        if (tail_node->op != GGML_OP_SET_ROWS ||
            (tail_node->type != GGML_TYPE_F16 && tail_node->type != GGML_TYPE_Q8_0 && tail_node->type != GGML_TYPE_Q4_0) ||
            tail_node->ne[0] != (int64_t)D * (int64_t)H ||
            tail_node->ne[2] != 1 || tail_node->ne[3] != 1 ||
            tail_node->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
        const struct ggml_tensor * sr_src = tail_node->src[0];
        const struct ggml_tensor * sr_idx = tail_node->src[1];
        if (!sr_src || !sr_idx ||
            sr_src->type != GGML_TYPE_F32 ||
            sr_src->ne[0] != (int64_t)D * (int64_t)H ||
            sr_src->ne[1] != (int64_t)n_tok || sr_src->ne[2] != 1 || sr_src->ne[3] != 1 ||
            sr_idx->type != GGML_TYPE_I64 ||
            sr_idx->ne[0] != (int64_t)n_tok || sr_idx->ne[1] != 1 || sr_idx->ne[2] != 1 || sr_idx->ne[3] != 1 ||
            sr_idx->nb[0] > (size_t)UINT32_MAX) {
            return false;
        }
        out->out_t = tail_node;
        out->idx_t = sr_idx;
        out->nodes[out->n_nodes++] = tail_idx;
        uint32_t ex = 0u;
        const struct ggml_tensor * prod = qkv_peel_flat_views(bctx, sr_src, true, &ex);
        if (!prod) {
            return false;
        }
        /* Check if prod is a compute node we can absorb (FWHT / ROPE / MUL / RMS_NORM) */
        const bool prod_sole = ((prod->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) &&
            (ref_table_get(bctx, prod) == 1u + ex);
        int prod_idx = prod_sole ? qkv_find_node_back(cgraph, tail_idx, prod, 48) : -1;
        if (prod_idx >= 0 && !(node_done && node_done[prod_idx]) &&
            ((prod->op == GGML_OP_MUL_MAT && can_use_fwht(prod, prod->src[1], prod)) ||
             (allow_rope && prod->op == GGML_OP_ROPE) ||
             prod->op == GGML_OP_MUL ||
             prod->op == GGML_OP_RMS_NORM)) {
            cur = prod;
            cur_idx = prod_idx;
        } else {
            /* Plain SET_ROWS with no prep op before it (e.g. raw V -> SET_ROWS) */
            if (!ggml_is_contiguous(sr_src) &&
                (sr_src->nb[0] != sizeof(float) || sr_src->nb[1] > (size_t)UINT32_MAX)) {
                return false;
            }
            out->in_t   = sr_src;
            out->in_nb1 = D * (uint32_t)sizeof(float);
            out->in_nb2 = (uint32_t)sr_src->nb[1];
            out->min_idx = tail_idx;
            out->max_idx = tail_idx;
            out->valid = true;
            return true;
        }
    } else {
        out->out_t = tail_node;
        if (tail_node->type != GGML_TYPE_F32 || tail_node->nb[0] != sizeof(float) ||
            ggml_nelements(tail_node) != (int64_t)D * (int64_t)H * (int64_t)n_tok) {
            return false;
        }
        if (tail_node->op == GGML_OP_MUL_MAT && can_use_fwht(tail_node, tail_node->src[1], tail_node)) {
            out->out_nb1 = D * (uint32_t)sizeof(float);
            out->out_nb2 = D * H * (uint32_t)sizeof(float);
        } else {
            if (tail_node->ne[0] != (int64_t)D || tail_node->ne[1] != (int64_t)H ||
                tail_node->ne[2] != (int64_t)n_tok || tail_node->ne[3] != 1 ||
                tail_node->nb[1] > (size_t)UINT32_MAX || tail_node->nb[2] > (size_t)UINT32_MAX) {
                return false;
            }
            out->out_nb1 = (uint32_t)tail_node->nb[1];
            out->out_nb2 = (uint32_t)tail_node->nb[2];
        }
    }

    /* Optional FWHT */
    if (cur && cur->op == GGML_OP_MUL_MAT && can_use_fwht(cur, cur->src[1], cur)) {
        const int64_t n_rot = cur->src[0]->ne[0];
        const uint32_t fc = qkv_fwht_code(n_rot);
        if (fc == 0u || (D % (uint32_t)n_rot) != 0u) {
            return false;
        }
        if (out->n_nodes >= 5 || (node_done && node_done[cur_idx])) {
            return false;
        }
        out->fwht_code = fc;
        out->nodes[out->n_nodes++] = cur_idx;
        uint32_t ex = 0u;
        const struct ggml_tensor * prev = qkv_peel_flat_views(bctx, cur->src[1], true, &ex);
        if (!prev) {
            return false;
        }
        const bool prev_sole = ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) &&
            (ref_table_get(bctx, prev) == 1u + ex);
        int prev_idx = prev_sole ? qkv_find_node_back(cgraph, cur_idx, prev, 48) : -1;
        if (prev_idx >= 0 && !(node_done && node_done[prev_idx]) &&
            ((allow_rope && prev->op == GGML_OP_ROPE) ||
             prev->op == GGML_OP_MUL ||
             prev->op == GGML_OP_RMS_NORM)) {
            cur = prev;
            cur_idx = prev_idx;
        } else {
            /* Input to FWHT is the branch input! */
            if (!ggml_is_contiguous(cur->src[1]) || cur->src[1]->type != GGML_TYPE_F32) {
                return false;
            }
            out->in_t   = cur->src[1];
            out->in_nb1 = D * (uint32_t)sizeof(float);
            out->in_nb2 = D * H * (uint32_t)sizeof(float);
            goto finish_branch;
        }
    }

    /* Optional RoPE */
    if (allow_rope && cur && cur->op == GGML_OP_ROPE) {
        if (!qkv_valid_rope_for_prep(cur, D) ||
            cur->ne[0] != (int64_t)D || cur->ne[1] != (int64_t)H ||
            cur->ne[2] != (int64_t)n_tok || cur->ne[3] != 1) {
            return false;
        }
        if (out->n_nodes >= 5 || (node_done && node_done[cur_idx])) {
            return false;
        }
        out->rope_t = cur;
        out->nodes[out->n_nodes++] = cur_idx;
        const struct ggml_tensor * prev = cur->src[0];
        if (!prev) {
            return false;
        }
        const bool prev_sole = ((prev->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) &&
            (ref_table_get(bctx, prev) == 1u);
        int prev_idx = prev_sole ? qkv_find_node_back(cgraph, cur_idx, prev, 48) : -1;
        if (prev_idx >= 0 && !(node_done && node_done[prev_idx]) &&
            (prev->op == GGML_OP_MUL || prev->op == GGML_OP_RMS_NORM)) {
            cur = prev;
            cur_idx = prev_idx;
        } else {
            out->in_t = prev;
            goto check_3d_in;
        }
    }

    /* Optional MUL(rms, w) */
    if (cur && cur->op == GGML_OP_MUL && allow_rope) {
        if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
            cur->ne[0] != (int64_t)D || cur->ne[1] != (int64_t)H ||
            cur->ne[2] != (int64_t)n_tok || cur->ne[3] != 1) {
            return false;
        }
        const struct ggml_tensor * s0 = cur->src[0];
        const struct ggml_tensor * s1 = cur->src[1];
        const struct ggml_tensor * rms = NULL;
        const struct ggml_tensor * w   = NULL;
        if (s0 && s1 && s0->op == GGML_OP_RMS_NORM &&
            s1->type == GGML_TYPE_F32 && ggml_is_contiguous(s1) &&
            s1->ne[0] == (int64_t)D && s1->ne[1] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1) {
            rms = s0;
            w   = s1;
        } else if (s0 && s1 && s1->op == GGML_OP_RMS_NORM &&
            s0->type == GGML_TYPE_F32 && ggml_is_contiguous(s0) &&
            s0->ne[0] == (int64_t)D && s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1) {
            rms = s1;
            w   = s0;
        } else {
            return false;
        }
        if ((rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, rms) != 1u) {
            return false;
        }
        int rms_idx = qkv_find_node_back(cgraph, cur_idx, rms, 48);
        if (rms_idx < 0 || (node_done && node_done[rms_idx]) || out->n_nodes + 2 > 5) {
            return false;
        }
        out->w_t = w;
        out->nodes[out->n_nodes++] = cur_idx;
        cur = rms;
        cur_idx = rms_idx;
    }

    /* Optional RMS_NORM */
    if (cur && cur->op == GGML_OP_RMS_NORM) {
        if (cur->type != GGML_TYPE_F32 ||
            cur->ne[0] != (int64_t)D || cur->ne[1] != (int64_t)H ||
            cur->ne[2] != (int64_t)n_tok || cur->ne[3] != 1) {
            return false;
        }
        if (out->n_nodes >= 5 || (node_done && node_done[cur_idx])) {
            return false;
        }
        memcpy(&out->eps, cur->op_params, sizeof(float));
        out->rms_t = cur;
        out->nodes[out->n_nodes++] = cur_idx;
        out->in_t = cur->src[0];
    } else if (out->in_t == NULL) {
        return false;
    }

check_3d_in:
    if (!out->in_t || out->in_t->type != GGML_TYPE_F32 ||
        out->in_t->nb[0] != sizeof(float) ||
        out->in_t->ne[0] != (int64_t)D || out->in_t->ne[1] != (int64_t)H ||
        out->in_t->ne[2] != (int64_t)n_tok || out->in_t->ne[3] != 1 ||
        out->in_t->nb[1] > (size_t)UINT32_MAX || out->in_t->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    out->in_nb1 = (uint32_t)out->in_t->nb[1];
    out->in_nb2 = (uint32_t)out->in_t->nb[2];

finish_branch:
    if (out->n_nodes <= 0) {
        return false;
    }
    int mn = out->nodes[0], mx = out->nodes[0];
    for (int k = 1; k < out->n_nodes; k++) {
        if (out->nodes[k] < mn) mn = out->nodes[k];
        if (out->nodes[k] > mx) mx = out->nodes[k];
    }
    out->min_idx = mn;
    out->max_idx = mx;
    out->valid   = (mn < fa_idx && mx < fa_idx);
    return out->valid;
}

static bool qkv_branch_va_safe(
    const struct ggml_cgraph * cgraph,
    const struct qkv_branch_info * b,
    int trigger_idx,
    const uint8_t * bundle_mask,
    bool is_q
) {
    struct spasm_va_range r_out, r_in, r_w, r_idx, r_pos, r_ff, r_mid;
    const bool has_out = tensor_va_range(b->out_t, &r_out);
    const bool has_in  = tensor_va_range(b->in_t, &r_in);
    const bool has_w   = b->w_t && tensor_va_range(b->w_t, &r_w);
    const bool has_idx = b->idx_t && tensor_va_range(b->idx_t, &r_idx);
    const bool has_pos = b->rope_t && b->rope_t->src[1] && tensor_va_range(b->rope_t->src[1], &r_pos);
    const bool has_ff  = b->rope_t && b->rope_t->src[2] && tensor_va_range(b->rope_t->src[2], &r_ff);

    if (has_out) {
        if (has_in && va_overlaps(&r_out, &r_in)) {
            if (!is_q || b->out_t->data != b->in_t->data ||
                b->out_nb1 != b->in_nb1 || b->out_nb2 != b->in_nb2) {
                return false;
            }
        }
        if ((has_w && va_overlaps(&r_out, &r_w)) ||
            (has_idx && va_overlaps(&r_out, &r_idx)) ||
            (has_pos && va_overlaps(&r_out, &r_pos)) ||
            (has_ff && va_overlaps(&r_out, &r_ff))) {
            return false;
        }
    }

    for (int k = b->min_idx; k <= trigger_idx; k++) {
        if (bundle_mask[k]) {
            continue;
        }
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
        if ((mid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mid->op == GGML_OP_NONE || mid->op == GGML_OP_RESHAPE ||
            mid->op == GGML_OP_VIEW || mid->op == GGML_OP_PERMUTE ||
            mid->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (tensor_va_range(mid, &r_mid)) {
            if ((has_in && va_overlaps(&r_mid, &r_in)) ||
                (has_out && va_overlaps(&r_mid, &r_out)) ||
                (has_w && va_overlaps(&r_mid, &r_w)) ||
                (has_idx && va_overlaps(&r_mid, &r_idx)) ||
                (has_pos && va_overlaps(&r_mid, &r_pos)) ||
                (has_ff && va_overlaps(&r_mid, &r_ff))) {
                return false;
            }
        }
        if (has_out) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (mid->src[s] && tensor_va_range(mid->src[s], &r_mid) && va_overlaps(&r_mid, &r_out)) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool qkv_pair_disjoint(const struct qkv_branch_info * a, const struct qkv_branch_info * b) {
    struct spasm_va_range ra_out, rb_out, ra_in, rb_in, r_t;
    const bool ha_out = tensor_va_range(a->out_t, &ra_out);
    const bool hb_out = tensor_va_range(b->out_t, &rb_out);
    if (ha_out && hb_out && va_overlaps(&ra_out, &rb_out)) {
        return false;
    }
    if (ha_out) {
        if (tensor_va_range(b->in_t, &rb_in) && va_overlaps(&ra_out, &rb_in)) return false;
        if (b->w_t && tensor_va_range(b->w_t, &r_t) && va_overlaps(&ra_out, &r_t)) return false;
        if (b->idx_t && tensor_va_range(b->idx_t, &r_t) && va_overlaps(&ra_out, &r_t)) return false;
    }
    if (hb_out) {
        if (tensor_va_range(a->in_t, &ra_in) && va_overlaps(&rb_out, &ra_in)) return false;
        if (a->w_t && tensor_va_range(a->w_t, &r_t) && va_overlaps(&rb_out, &r_t)) return false;
        if (a->idx_t && tensor_va_range(a->idx_t, &r_t) && va_overlaps(&rb_out, &r_t)) return false;
    }
    return true;
}

static void plan_attn_qkv_prep(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int n_nodes,
    uint8_t * node_done,
    struct spasm_qkv_prep_plan * plans,
    int * out_n_plans,
    int max_plans,
    int16_t * plan_map
) {
    *out_n_plans = 0;
    if (!node_done || !plans || !plan_map || n_nodes <= 2) {
        return;
    }
    uint8_t bmask_stack[8192];
    uint8_t * bmask = (n_nodes <= (int)sizeof(bmask_stack))
        ? bmask_stack : (uint8_t *)malloc((size_t)n_nodes);
    if (!bmask) {
        return;
    }

    for (int fa_idx = 0; fa_idx < n_nodes && *out_n_plans < max_plans; fa_idx++) {
        struct ggml_tensor * fa = ggml_graph_node((struct ggml_cgraph *)cgraph, fa_idx);
        if (fa->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        const struct ggml_tensor * q_fa = fa->src[0];
        const struct ggml_tensor * k_fa = fa->src[1];
        const struct ggml_tensor * v_fa = fa->src[2];
        if (!q_fa || !k_fa || !v_fa ||
            q_fa->type != GGML_TYPE_F32 || q_fa->ne[3] != 1) {
            continue;
        }
        const int64_t D64    = q_fa->ne[0];
        const int64_t ntok64 = q_fa->ne[1];
        const int64_t hq64   = q_fa->ne[2];
        const int64_t hkv64  = k_fa->ne[2];
        const int64_t hv64   = v_fa->ne[2];
        if ((D64 != 128 && D64 != 256 && D64 != 512) ||
            v_fa->ne[0] != D64 ||
            ntok64 <= 0 || ntok64 > 65535 ||
            hq64 <= 0 || hkv64 <= 0 || hv64 <= 0) {
            continue;
        }
        const uint32_t D     = (uint32_t)D64;
        const uint32_t n_tok = (uint32_t)ntok64;
        const uint32_t hq    = (uint32_t)hq64;
        const uint32_t hkv   = (uint32_t)hkv64;
        const uint32_t hv    = (uint32_t)hv64;

        /* 1. Locate Q tail (walk PERMUTE(0,2,1,3) then flat views from fa->src[0]) */
        struct qkv_branch_info bq, bk, bv;
        memset(&bq, 0, sizeof(bq));
        memset(&bk, 0, sizeof(bk));
        memset(&bv, 0, sizeof(bv));

        const struct ggml_tensor * q_cur = q_fa;
        if (q_cur->op == GGML_OP_PERMUTE && q_cur->src[0]) {
            q_cur = q_cur->src[0];
        }
        q_cur = qkv_peel_flat_views(bctx, q_cur, false, NULL);
        if (q_cur) {
            int q_idx = qkv_find_node_back(cgraph, fa_idx, q_cur, 48);
            if (q_idx >= 0) {
                qkv_parse_branch(bctx, cgraph, fa_idx, node_done,
                    (struct ggml_tensor *)q_cur, q_idx, true, true, D, hq, n_tok, &bq);
            }
        }

        /* 2. Locate K and V SET_ROWS right before fa_idx */
        const uint64_t k_va = tensor_va(k_fa);
        const uint64_t v_va = tensor_va(v_fa);
        int sr_k_idx = -1, sr_v_idx = -1;
        struct ggml_tensor * sr_k = NULL;
        struct ggml_tensor * sr_v = NULL;
        int scan_lo = fa_idx - 20;
        if (scan_lo < 0) scan_lo = 0;
        for (int k = fa_idx - 1; k >= scan_lo; k--) {
            if (node_done[k]) continue;
            struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, k);
            if (t->op != GGML_OP_SET_ROWS) continue;
            const uint64_t t_va = tensor_va(t);
            if (!sr_k && t_va == k_va) {
                sr_k = t;
                sr_k_idx = k;
            } else if (!sr_v && t_va == v_va && k != sr_k_idx) {
                sr_v = t;
                sr_v_idx = k;
            }
        }
        if (sr_k) {
            qkv_parse_branch(bctx, cgraph, fa_idx, node_done,
                sr_k, sr_k_idx, false, true, D, hkv, n_tok, &bk);
        }
        if (sr_v) {
            qkv_parse_branch(bctx, cgraph, fa_idx, node_done,
                sr_v, sr_v_idx, false, false, D, hv, n_tok, &bv);
        }

        /* Check RoPE & eps compatibility across matched branches */
        if (bq.valid && bk.valid && bq.rope_t && bk.rope_t) {
            if (bq.rope_t->src[1] != bk.rope_t->src[1] ||
                bq.rope_t->src[2] != bk.rope_t->src[2] ||
                memcmp(bq.rope_t->op_params, bk.rope_t->op_params, 64) != 0) {
                bq.valid = false;
            }
        }
        float eps = 0.0f;
        bool has_eps = false;
        if (bk.valid && bk.rms_t) { eps = bk.eps; has_eps = true; }
        if (bv.valid && bv.rms_t) {
            if (has_eps && bv.eps != eps) bv.valid = false;
            else { eps = bv.eps; has_eps = true; }
        }
        if (bq.valid && bq.rms_t) {
            if (has_eps && bq.eps != eps) bq.valid = false;
            else { eps = bq.eps; has_eps = true; }
        }

        /* Try subsets in priority order: {Q,K,V}, {K,V}, {Q,K}, {K}, {V}, {Q} */
        static const uint8_t subsets[6] = { 7u, 6u, 3u, 2u, 4u, 1u };
        bool picked = false;
        bool use_q = false, use_k = false, use_v = false;
        int trigger_idx = -1;
        for (int si = 0; si < 6; si++) {
            const bool sq = ((subsets[si] & 1u) != 0u) && bq.valid;
            const bool sk = ((subsets[si] & 2u) != 0u) && bk.valid;
            const bool sv = ((subsets[si] & 4u) != 0u) && bv.valid;
            const int tot_ops = (sq ? bq.n_nodes : 0) + (sk ? bk.n_nodes : 0) + (sv ? bv.n_nodes : 0);
            if (tot_ops < 2) {
                continue;
            }
            if (sq && sk && !qkv_pair_disjoint(&bq, &bk)) continue;
            if (sq && sv && !qkv_pair_disjoint(&bq, &bv)) continue;
            if (sk && sv && !qkv_pair_disjoint(&bk, &bv)) continue;

            int trig = -1;
            int min_all = n_nodes;
            if (sq) { if (bq.max_idx > trig) trig = bq.max_idx; if (bq.min_idx < min_all) min_all = bq.min_idx; }
            if (sk) { if (bk.max_idx > trig) trig = bk.max_idx; if (bk.min_idx < min_all) min_all = bk.min_idx; }
            if (sv) { if (bv.max_idx > trig) trig = bv.max_idx; if (bv.min_idx < min_all) min_all = bv.min_idx; }
            if (trig < 0 || plan_map[trig] >= 0) continue;

            memset(bmask + min_all, 0, (size_t)(trig - min_all + 1));
            bool dup = false;
            if (sq) for (int k = 0; k < bq.n_nodes; k++) { if (bmask[bq.nodes[k]]) dup = true; bmask[bq.nodes[k]] = 1u; }
            if (sk) for (int k = 0; k < bk.n_nodes; k++) { if (bmask[bk.nodes[k]]) dup = true; bmask[bk.nodes[k]] = 1u; }
            if (sv) for (int k = 0; k < bv.n_nodes; k++) { if (bmask[bv.nodes[k]]) dup = true; bmask[bv.nodes[k]] = 1u; }
            if (dup) continue;

            if (sq && !qkv_branch_va_safe(cgraph, &bq, trig, bmask, true)) continue;
            if (sk && !qkv_branch_va_safe(cgraph, &bk, trig, bmask, false)) continue;
            if (sv && !qkv_branch_va_safe(cgraph, &bv, trig, bmask, false)) continue;

            use_q = sq;
            use_k = sk;
            use_v = sv;
            trigger_idx = trig;
            picked = true;
            break;
        }
        if (!picked) {
            continue;
        }

        const int pid = (*out_n_plans)++;
        struct spasm_qkv_prep_plan * pl = &plans[pid];
        memset(pl, 0, sizeof(*pl));
        pl->trigger_idx = trigger_idx;
        pl->ne0         = D;
        pl->n_tok       = n_tok;
        pl->eps         = eps;
        if (use_q) {
            pl->hq         = hq;
            pl->q_fwht     = bq.fwht_code;
            pl->q_in       = bq.in_t;
            pl->q_out      = bq.out_t;
            pl->q_w        = bq.w_t;
            pl->q_rms      = bq.rms_t;
            pl->q_has_rope = (bq.rope_t != NULL);
            pl->q_in_nb1   = bq.in_nb1;
            pl->q_in_nb2   = bq.in_nb2;
            pl->q_out_nb1  = bq.out_nb1;
            pl->q_out_nb2  = bq.out_nb2;
            if (bq.rope_t) pl->rope_node = bq.rope_t;
            for (int k = 0; k < bq.n_nodes; k++) {
                if (bq.nodes[k] != trigger_idx) node_done[bq.nodes[k]] = 1u;
            }
        }
        if (use_k) {
            pl->hkv        = hkv;
            pl->k_fwht     = bk.fwht_code;
            pl->k_in       = bk.in_t;
            pl->k_dst      = bk.out_t;
            pl->k_w        = bk.w_t;
            pl->k_rms      = bk.rms_t;
            pl->k_idx      = bk.idx_t;
            pl->k_has_rope = (bk.rope_t != NULL);
            pl->k_in_nb1   = bk.in_nb1;
            pl->k_in_nb2   = bk.in_nb2;
            if (bk.rope_t) pl->rope_node = bk.rope_t;
            for (int k = 0; k < bk.n_nodes; k++) {
                if (bk.nodes[k] != trigger_idx) node_done[bk.nodes[k]] = 1u;
            }
        }
        if (use_v) {
            pl->hv         = hv;
            pl->v_fwht     = bv.fwht_code;
            pl->v_in       = bv.in_t;
            pl->v_dst      = bv.out_t;
            pl->v_rms      = bv.rms_t;
            pl->v_idx      = bv.idx_t;
            pl->v_in_nb1   = bv.in_nb1;
            pl->v_in_nb2   = bv.in_nb2;
            for (int k = 0; k < bv.n_nodes; k++) {
                if (bv.nodes[k] != trigger_idx) node_done[bv.nodes[k]] = 1u;
            }
        }
        plan_map[trigger_idx] = (int16_t)pid;
    }

    if (bmask != bmask_stack) {
        free(bmask);
    }
}

static bool can_fuse_rms_rope_set_rows(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * norm_node,
    const struct ggml_tensor ** out_w,
    const struct ggml_tensor ** out_rope,
    const struct ggml_tensor ** out_idx,
    struct ggml_tensor ** out_dst,
    int * out_last_idx,
    int * out_skip_idx
) {
    const struct ggml_tensor * src0 = norm_node->src[0];
    if (!src0 ||
        (norm_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, norm_node) != 1u ||
        src0->type != GGML_TYPE_F32 ||
        src0->ne[0] <= 0 || src0->ne[0] > 1024 ||
        src0->ne[1] <= 0 || src0->ne[1] > 65535 ||
        src0->ne[2] <= 0 || src0->ne[2] > 65535 ||
        src0->ne[3] != 1 ||
        src0->nb[0] != sizeof(float) ||
        src0->nb[1] > (size_t)UINT32_MAX ||
        src0->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    const struct ggml_tensor * cur_node = norm_node;
    int cur_idx = i;
    const struct ggml_tensor * w = NULL;

    /* Optional MUL(w) right after RMS_NORM */
    struct ggml_tensor * mul_node = NULL;
    const struct ggml_tensor * cand_w = NULL;
    float rms_sc = 1.0f;
    int mul_idx = i;
    if (can_fuse_rms_norm_mul(bctx, cgraph, i, n_nodes, norm_node, &mul_node, &cand_w, &rms_sc, &mul_idx) &&
        rms_sc == 1.0f && cand_w->ne[1] == 1) {
        w        = cand_w;
        cur_node = mul_node;
        cur_idx  = mul_idx;
    }

    /* Try ROPE/MROPE after cur_node */
    const struct ggml_tensor * rope_node = NULL;
    if ((cur_node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, cur_node) == 1u) {
        int r_idx = next_compute_node_idx_skip(cgraph, cur_idx, n_nodes, node_done);
        if (r_idx >= 0) {
            struct ggml_tensor * r = ggml_graph_node((struct ggml_cgraph *)cgraph, r_idx);
            if (is_valid_fused_rope(r, cur_node)) {
                rope_node = r;
                cur_node  = r;
                cur_idx   = r_idx;
            }
        }
    }

    /* Try VIEW + SET_ROWS after cur_node (works both with and without ROPE, including ISWA lookahead!) */
    const struct ggml_tensor * idx = NULL;
    int sr_idx = -1;
    struct ggml_tensor * sr = try_match_set_rows_after(
        bctx, cgraph, cur_idx, n_nodes, node_done, cur_node, src0, w, rope_node, &idx, &sr_idx);
    if (sr != NULL) {
        *out_w        = w;
        *out_rope     = rope_node;
        *out_idx      = idx;
        *out_dst      = sr;
        *out_last_idx = cur_idx;
        *out_skip_idx = sr_idx;
        return true;
    }

    /* Without SET_ROWS, require ROPE so plain RMS_NORM+MUL stays on 256-thread vectorized kernel */
    if (rope_node == NULL) {
        return false;
    }
    struct ggml_tensor * r_dst = (struct ggml_tensor *)rope_node;
    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(r_dst, &r_d)) {
        if (tensor_va_range(src0, &r_s) && va_overlaps(&r_d, &r_s)) {
            if (r_dst->data != src0->data ||
                r_dst->nb[1] != src0->nb[1] ||
                r_dst->nb[2] != src0->nb[2]) {
                return false;
            }
        }
        if ((w && tensor_va_range(w, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (rope_node->src[1] && tensor_va_range(rope_node->src[1], &r_s) && va_overlaps(&r_d, &r_s)) ||
            (rope_node->src[2] && tensor_va_range(rope_node->src[2], &r_s) && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }
    *out_w        = w;
    *out_rope     = rope_node;
    *out_idx      = NULL;
    *out_dst      = r_dst;
    *out_last_idx = cur_idx;
    *out_skip_idx = -1;
    return true;
}

static bool can_fuse_rope_set_rows(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * rope_node,
    const struct ggml_tensor ** out_idx,
    struct ggml_tensor ** out_dst,
    int * out_skip_idx
) {
    const struct ggml_tensor * src0 = rope_node->src[0];
    if (!src0 ||
        src0->type != GGML_TYPE_F32 ||
        src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[1] > 65535 ||
        src0->nb[0] != sizeof(float) ||
        src0->nb[1] > (size_t)UINT32_MAX ||
        src0->nb[2] > (size_t)UINT32_MAX ||
        !is_valid_fused_rope(rope_node, src0)) {
        return false;
    }
    const struct ggml_tensor * idx = NULL;
    int sr_idx = -1;
    struct ggml_tensor * sr = try_match_set_rows_after(
        bctx, cgraph, i, n_nodes, node_done, rope_node, src0, NULL, rope_node, &idx, &sr_idx);
    if (sr == NULL) {
        return false;
    }
    *out_idx      = idx;
    *out_dst      = sr;
    *out_skip_idx = sr_idx;
    return true;
}

/* Fuse GATED_DELTA_NET + CPY(new_state -> state_dst) by writing the final recurrent state
 * directly to state_dst, eliminating the 3.14 MB/layer temp write + CPY read/write roundtrip. */
static bool can_fuse_gdn_cpy(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * gdn_node,
    struct ggml_tensor ** out_cpy_dst,
    int * out_skip_idx
) {
    if (!gdn_node || (gdn_node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const int32_t K = ((const int32_t *)gdn_node->op_params)[0];
    if (K != 1) {
        return false;
    }
    const struct ggml_tensor * src_v = gdn_node->src[2];
    const struct ggml_tensor * src_s = gdn_node->src[5];
    if (!src_v || !src_s) {
        return false;
    }
    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    if (S_v <= 0 || H <= 0 || n_tokens <= 0 || n_seqs != 1) {
        return false;
    }
    const size_t attn_bytes  = (size_t)(S_v * H * n_tokens * n_seqs) * sizeof(float);
    const size_t state_elems = (size_t)(S_v * S_v * H * n_seqs);
    const size_t state_bytes = state_elems * sizeof(float);

    /* Find the CPY node copying new_state (view of gdn_node at attn_bytes) to state_dst */
    int cpy_idx = -1;
    int scan_idx = i;
    struct ggml_tensor * cpy = NULL;
    for (int step = 0; step < 6; step++) {
        int cand_idx = next_compute_node_idx_skip(cgraph, scan_idx, n_nodes, node_done);
        if (cand_idx < 0) {
            break;
        }
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, cand_idx);
        if (cand->op == GGML_OP_CPY && cand->src[0] && cand->src[0]->view_src == gdn_node &&
            cand->src[0]->view_offs == attn_bytes) {
            cpy_idx = cand_idx;
            cpy = cand;
            break;
        }
        scan_idx = cand_idx;
    }
    if (cpy == NULL) {
        return false;
    }
    const struct ggml_tensor * ns = cpy->src[0];
    if (ns->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(ns) ||
        (size_t)ggml_nelements(ns) != state_elems ||
        (ns->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, ns) != 1u ||
        cpy->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(cpy) ||
        (size_t)ggml_nelements(cpy) != state_elems) {
        return false;
    }
    /* Ensure gdn_node has only two consumers: attn_out (offset 0, size attn_bytes) and ns */
    if (ref_table_get(bctx, gdn_node) != 2u) {
        return false;
    }
    /* Verify the other view of gdn_node does not read into [attn_bytes, attn_bytes + state_bytes) */
    bool found_other = false;
    for (int m = i + 1; m < n_nodes; m++) {
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, m);
        if (t == ns) {
            continue;
        }
        if (t->view_src == gdn_node) {
            if (t->view_offs + ggml_nbytes(t) > attn_bytes) {
                return false;
            }
            found_other = true;
            break;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t->src[s] == gdn_node) {
                return false;
            }
        }
    }
    if (!found_other) {
        return false;
    }

    struct spasm_va_range r_d, r_s;
    if (!tensor_va_range(cpy, &r_d)) {
        return false;
    }
    /* cpy dst must not overlap attn_out or any input except possibly src_state (exact same layout) */
    struct spasm_va_range r_attn = { tensor_va(gdn_node), tensor_va(gdn_node) + (uint64_t)attn_bytes };
    if (va_overlaps(&r_d, &r_attn)) {
        return false;
    }
    for (int s = 0; s < GGML_MAX_SRC; s++) {
        if (!gdn_node->src[s]) {
            continue;
        }
        if (tensor_va_range(gdn_node->src[s], &r_s) && va_overlaps(&r_d, &r_s)) {
            if (s == 5 &&
                tensor_va(cpy) == tensor_va(src_s) &&
                src_s->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src_s) &&
                ggml_nbytes(src_s) == state_bytes) {
                continue; /* exact in-place recurrent state update */
            }
            return false;
        }
    }
    /* Ensure no intervening compute node between i and cpy_idx reads or writes cpy dst */
    for (int m = i + 1; m < cpy_idx; m++) {
        if (node_done && node_done[m]) {
            continue;
        }
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, m);
        if ((mid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mid->op == GGML_OP_NONE || mid->op == GGML_OP_RESHAPE ||
            mid->op == GGML_OP_VIEW || mid->op == GGML_OP_PERMUTE ||
            mid->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (tensor_va_range(mid, &r_s) && va_overlaps(&r_d, &r_s)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (mid->src[s] && tensor_va_range(mid->src[s], &r_s) && va_overlaps(&r_d, &r_s)) {
                return false;
            }
        }
    }
    *out_cpy_dst  = cpy;
    *out_skip_idx = cpy_idx;
    return true;
}

/* Fuse GET_ROWS(k_pool, pool_cells) -> [RESHAPE] -> LIGHTNING_INDEXER on RDNA 3.5 decode/verify,
 * reading native F16/Q8_0/BF16/F32 rows directly via pool_cells and eliminating the F32 gather write+read. */
static bool can_fuse_get_rows_lightning_indexer(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * gr,
    int * out_li_idx
) {
    if (!SPASM_K(bctx, "lightning_indexer_vec") || !gr || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    const struct ggml_tensor * k_src = gr->src[0];
    const struct ggml_tensor * ids   = gr->src[1];
    if (!k_src || !ids ||
        gr->type != GGML_TYPE_F32 ||
        gr->ne[0] != 128 || gr->ne[1] <= 0 || gr->ne[2] != 1 || gr->ne[3] != 1 ||
        k_src->ne[0] != 128 || k_src->ne[2] != 1 || k_src->ne[3] != 1 ||
        (k_src->type != GGML_TYPE_F16 && k_src->type != GGML_TYPE_Q8_0 &&
         k_src->type != GGML_TYPE_BF16 && k_src->type != GGML_TYPE_F32) ||
        ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
        ids->ne[0] != gr->ne[1] || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        k_src->nb[1] > (size_t)UINT32_MAX ||
        ((uint64_t)k_src->ne[1] * (uint64_t)k_src->nb[1]) > (uint64_t)UINT32_MAX) {
        return false;
    }
    /* gr must have exactly 1 ref (either directly to LIGHTNING_INDEXER or via 1 RESHAPE) */
    if (ref_table_get(bctx, gr) != 1) {
        return false;
    }
    const struct ggml_tensor * alias = gr;
    int li_idx = -1;
    struct spasm_va_range r_k, r_ids, r_mid;
    const bool has_rk   = tensor_va_range(k_src, &r_k);
    const bool has_rids = tensor_va_range(ids, &r_ids);

    for (int j = i + 1; j < n_nodes; j++) {
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (cand->op == GGML_OP_RESHAPE && cand->src[0] == alias) {
            if ((cand->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ref_table_get(bctx, cand) != 1 ||
                cand->ne[0] != 128 || cand->ne[1] != 1 || cand->ne[2] != gr->ne[1] || cand->ne[3] != 1) {
                return false;
            }
            alias = cand;
            continue;
        }
        if (cand->op == GGML_OP_LIGHTNING_INDEXER && cand->src[1] == alias) {
            const struct ggml_tensor * q = cand->src[0];
            if (!q || q->ne[0] != 128 || q->ne[1] < 1 || q->ne[1] > 4 ||
                q->ne[2] < 1 || q->ne[2] > 3 || q->ne[3] != 1 ||
                cand->src[1]->ne[2] != gr->ne[1] ||
                ((uint64_t)(gr->ne[1] + 31) / 32u) * 64u > (uint64_t)UINT32_MAX) {
                return false;
            }
            if (tensor_va_range(cand, &r_mid)) {
                if ((has_rk && va_overlaps(&r_mid, &r_k)) || (has_rids && va_overlaps(&r_mid, &r_ids))) {
                    return false;
                }
            }
            li_idx = j;
            break;
        }
        /* Reject if any intervening compute op reads gr/alias or mutates k_src/ids */
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (cand->src[s] == gr || cand->src[s] == alias) {
                return false;
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE &&
            cand->op != GGML_OP_VIEW && cand->op != GGML_OP_PERMUTE &&
            cand->op != GGML_OP_TRANSPOSE) {
            if (tensor_va_range(cand, &r_mid)) {
                if ((has_rk && va_overlaps(&r_mid, &r_k)) || (has_rids && va_overlaps(&r_mid, &r_ids))) {
                    return false;
                }
            }
        }
    }
    if (li_idx < 0) {
        return false;
    }
    *out_li_idx = li_idx;
    return true;
}

/* Fuse TOP_K_MASK -> FLASH_ATTN_EXT (sparse WMMA path) by compacting top_k/blocks/extra
 * directly into idx_va via fa_top_k_to_idx, skipping both the n_kv -INF mask write and scan. */
static bool can_fuse_top_k_mask_fa(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const struct ggml_tensor * tkm,
    int * out_fa_idx
) {
    const bool has_sparse_wmma =
        SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=0,FA_SPARSE=1") != NULL &&
        SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=1,FA_F16_ONLY=0,FA_SPARSE=1") != NULL;
    const bool has_sparse_w32 =
        arch_is_nv(bctx->dev_ctx->arch) &&
        SPASM_KD(bctx, "fa_gqa_sparse_f16", "D_HEAD=256,KV_Q8=1") != NULL;
    if (!SPASM_K(bctx, "fa_top_k_to_idx") ||
        (!has_sparse_wmma && !has_sparse_w32) ||
        !tkm || (tkm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        tkm->type != GGML_TYPE_F16 ||
        ref_table_get(bctx, tkm) != 1) {
        return false;
    }
    const struct ggml_tensor * keep   = tkm->src[0];
    const struct ggml_tensor * top_k  = tkm->src[1];
    const struct ggml_tensor * score  = tkm->src[2];
    const struct ggml_tensor * blocks = tkm->src[3];
    const struct ggml_tensor * extra  = tkm->src[4];
    if (!keep || !top_k || keep->type != GGML_TYPE_F16 || tkm->ne[2] != 1) {
        return false;
    }

    const struct ggml_tensor * alias = tkm;
    int fa_idx = -1;
    struct spasm_va_range r_src[5], r_mid;
    bool has_r[5] = {false, false, false, false, false};
    for (int s = 0; s < 5; s++) {
        if (tkm->src[s]) {
            has_r[s] = tensor_va_range(tkm->src[s], &r_src[s]);
        }
    }

    for (int j = i + 1; j < n_nodes; j++) {
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (cand->op == GGML_OP_RESHAPE && cand->src[0] == alias) {
            if ((cand->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ref_table_get(bctx, cand) != 1 ||
                cand->ne[0] != tkm->ne[0] || cand->ne[2] != 1 ||
                cand->ne[3] != tkm->ne[3]) {
                return false;
            }
            alias = cand;
            continue;
        }
        if (cand->op == GGML_OP_FLASH_ATTN_EXT && cand->src[3] == alias) {
            const struct ggml_tensor * q = cand->src[0];
            const struct ggml_tensor * k = cand->src[1];
            const struct ggml_tensor * v = cand->src[2];
            if (!q || !k || !v || cand->src[6] != NULL) {
                return false;
            }
            float max_bias = 0.0f, logit_softcap = 0.0f;
            int32_t n_kv_max_i32 = 0;
            memcpy(&max_bias,      (const float *)cand->op_params + 1, sizeof(float));
            memcpy(&logit_softcap, (const float *)cand->op_params + 2, sizeof(float));
            memcpy(&n_kv_max_i32,  (const int32_t *)cand->op_params + 4, sizeof(int32_t));
            const uint64_t n_blk = blocks ? (uint64_t)blocks->ne[0] : 1u;
            const uint64_t n_extra = extra ? (uint64_t)extra->ne[0] : 0u;
            const uint64_t max_emitted = (uint64_t)top_k->ne[0] * n_blk + n_extra;
            const uint32_t n_kv_max = (n_kv_max_i32 > 0)
                ? (uint32_t)n_kv_max_i32
                : ((max_emitted > 0u && max_emitted <= (uint64_t)UINT32_MAX) ? (uint32_t)max_emitted : 0u);
            if (max_bias != 0.0f || logit_softcap != 0.0f || n_kv_max == 0u) {
                return false;
            }
            const uint32_t dk  = (uint32_t)k->ne[0];
            const uint32_t dv  = (uint32_t)v->ne[0];
            const uint32_t nq  = (uint32_t)q->ne[1];
            const uint32_t nkv = (uint32_t)k->ne[1];
            const uint32_t hq  = (uint32_t)q->ne[2];
            const uint32_t b   = (uint32_t)q->ne[3];
            const uint32_t rk2 = (uint32_t)(q->ne[2] / k->ne[2]);
            const uint32_t rv2 = (uint32_t)(q->ne[2] / v->ne[2]);
            const uint32_t hkv = (rk2 > 0u) ? (hq / rk2) : 0u;
            const bool k_ok = has_sparse_wmma
                ? (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0)
                : ((k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0) && k->type == v->type);
            const bool v_ok = has_sparse_wmma
                ? (v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0)
                : (v->type == k->type);
            const bool d_ok = has_sparse_wmma
                ? (dk <= 512u && dv <= 512u && (dk % 16u) == 0u && (dv % 32u) == 0u)
                : ((dk == 64u && dv == 64u) || (dk == 128u && dv == 128u) || (dk == 256u && dv == 256u));
            const bool nq_ok = (nq == 1u) || (nq >= 1u && blocks == NULL && extra == NULL);
            const uint32_t sparse_tiles_per_kv = has_sparse_wmma ? ((rk2 + 15u) / 16u) : ((rk2 + 7u) / 8u);
            const uint64_t sparse_y_groups_64  = (uint64_t)nq * (uint64_t)hkv * (uint64_t)sparse_tiles_per_kv;
            const uint64_t idx_bytes_64 = (((uint64_t)tkm->ne[3] * (uint64_t)nq * (uint64_t)n_kv_max * 4u) + 255u) & ~(uint64_t)255u;

            if (!k_ok || !v_ok || !d_ok || q->type != GGML_TYPE_F32 ||
                !nq_ok ||
                (uint32_t)tkm->ne[0] != nkv || (uint32_t)tkm->ne[1] < nq ||
                (uint32_t)keep->ne[0] != nkv || (keep->ne[1] != 1 && (uint32_t)keep->ne[1] < nq) ||
                nkv < 4096u || (uint64_t)nkv < 2u * (uint64_t)n_kv_max ||
                max_emitted > (uint64_t)n_kv_max ||
                rk2 != rv2 || rk2 < 1u ||
                sparse_y_groups_64 == 0u || sparse_y_groups_64 > 65535u || b > 65535u ||
                ((k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) && (dk % 32u) != 0u) ||
                ((v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q4_0) && (dv % 32u) != 0u) ||
                ((uint64_t)nkv * k->nb[1] > (uint64_t)UINT32_MAX) ||
                ((uint64_t)nkv * v->nb[1] > (uint64_t)UINT32_MAX) ||
                ((uint64_t)nkv * 2u > (uint64_t)UINT32_MAX) ||
                ((uint64_t)nq * q->nb[1] + (uint64_t)hq * q->nb[2] > (uint64_t)UINT32_MAX) ||
                ((uint64_t)hq * cand->nb[1] + (uint64_t)nq * cand->nb[2] > (uint64_t)UINT32_MAX) ||
                ((uint64_t)nq * tkm->nb[1] + (uint64_t)tkm->ne[2] * tkm->nb[2] > (uint64_t)UINT32_MAX) ||
                ((uint64_t)nq * 256u > (uint64_t)UINT32_MAX) ||
                idx_bytes_64 > (64u << 20)) {
                return false;
            }
            if (tensor_va_range(cand, &r_mid)) {
                for (int s = 0; s < 5; s++) {
                    if (has_r[s] && va_overlaps(&r_mid, &r_src[s])) {
                        return false;
                    }
                }
            }
            (void)score;
            fa_idx = j;
            break;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (cand->src[s] == tkm || cand->src[s] == alias) {
                return false;
            }
        }
        if (cand->op != GGML_OP_NONE && cand->op != GGML_OP_RESHAPE &&
            cand->op != GGML_OP_VIEW && cand->op != GGML_OP_PERMUTE &&
            cand->op != GGML_OP_TRANSPOSE) {
            if (tensor_va_range(cand, &r_mid)) {
                for (int s = 0; s < 5; s++) {
                    if (has_r[s] && va_overlaps(&r_mid, &r_src[s])) {
                        return false;
                    }
                }
            }
        }
    }
    if (fa_idx < 0) {
        return false;
    }
    *out_fa_idx = fa_idx;
    return true;
}

static const struct ggml_tensor * unwrap_reshape(const struct ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

static const struct ggml_tensor * unwrap_views(const struct ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
                 t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

/* Check whether dst aliases any of ins[0..n_ins-1].
 * For inputs with index < n_elemwise_inplace, exact same VA and matching row stride
 * (nb[0]==4 && nb[1]==dst->nb[1]) is elementwise-safe in-place (zero scratch copy).
 * Any other overlap sets *out_use_tmp = true to stage through src1_f32_scratch. */
static bool spasm_check_dst_alias_ex(
    const struct ggml_tensor * dst,
    const struct ggml_tensor * const * ins,
    int n_ins,
    int n_elemwise_inplace,
    bool * out_use_tmp
) {
    *out_use_tmp = false;
    struct spasm_va_range r_d, r_s;
    if (!tensor_va_range(dst, &r_d)) {
        return true;
    }
    bool overlaps = false;
    for (int k = 0; k < n_ins; k++) {
        if (!ins[k] || !tensor_va_range(ins[k], &r_s) || !va_overlaps(&r_d, &r_s)) {
            continue;
        }
        if (k < n_elemwise_inplace &&
            tensor_va(dst) == tensor_va(ins[k]) &&
            ins[k]->nb[0] == dst->nb[0] &&
            ins[k]->nb[1] == dst->nb[1] &&
            ins[k]->nb[2] == dst->nb[2]) {
            continue;
        }
        overlaps = true;
        break;
    }
    if (!overlaps) {
        return true;
    }
    if (dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
        ggml_nbytes(dst) <= (64u * 1024u * 1024u)) {
        *out_use_tmp = true;
        return true;
    }
    return false;
}

static bool spasm_check_dst_alias(
    const struct ggml_tensor * dst,
    const struct ggml_tensor * const * ins,
    int n_ins,
    bool * out_use_tmp
) {
    return spasm_check_dst_alias_ex(dst, ins, n_ins, 0, out_use_tmp);
}

static bool is_compute_op_node(const struct ggml_tensor * t) {
    if (!t || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) return false;
    return t->op != GGML_OP_NONE && t->op != GGML_OP_RESHAPE &&
           t->op != GGML_OP_VIEW && t->op != GGML_OP_PERMUTE &&
           t->op != GGML_OP_TRANSPOSE;
}

static int find_compute_consumer(
    const struct ggml_cgraph * cgraph,
    int after_idx,
    int n_nodes,
    int max_dist,
    const struct ggml_tensor * target,
    bool allow_reshape
) {
    const int limit = (after_idx + max_dist < n_nodes) ? (after_idx + max_dist) : n_nodes;
    for (int j = after_idx + 1; j < limit; j++) {
        const struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (!is_compute_op_node(cand)) continue;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (!cand->src[s]) continue;
            if (cand->src[s] == target || (allow_reshape && unwrap_reshape(cand->src[s]) == target)) {
                return j;
            }
        }
    }
    return -1;
}

static int find_node_idx_in_range(
    const struct ggml_cgraph * cgraph,
    int start_idx,
    int end_idx,
    const struct ggml_tensor * target
) {
    for (int j = start_idx; j < end_idx; j++) {
        if (ggml_graph_node((struct ggml_cgraph *)cgraph, j) == target) {
            return j;
        }
    }
    return -1;
}

static bool idx_in_list(int idx, const int * list, int n) {
    for (int k = 0; k < n; k++) {
        if (list[k] == idx) return true;
    }
    return false;
}

/* Check that no non-skipped compute node in (start_idx, end_idx) reads any forbidden intermediate
 * or writes to any VA range overlapping inputs[] (or rw_excl[] after rw_after_idx). */
static bool deferred_range_safe(
    const struct ggml_cgraph * cgraph,
    int start_idx,
    int end_idx,
    const int * skip_idxs,
    int n_skip,
    const struct ggml_tensor * const * inputs,
    const int * input_ready_idx,
    int n_inputs,
    const struct ggml_tensor * const * forbidden,
    int n_forbidden,
    const struct ggml_tensor * extra_dst,
    int extra_dst_after_idx
) {
    struct spasm_va_range r_in[8], r_xd, r_mid;
    bool has_in[8];
    for (int k = 0; k < n_inputs; k++) {
        has_in[k] = inputs[k] && tensor_va_range(inputs[k], &r_in[k]);
    }
    const bool has_xd = extra_dst && tensor_va_range(extra_dst, &r_xd);

    for (int j = start_idx + 1; j < end_idx; j++) {
        if (idx_in_list(j, skip_idxs, n_skip)) continue;
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (!is_compute_op_node(mid)) continue;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (!mid->src[s]) continue;
            const struct ggml_tensor * u = unwrap_reshape(mid->src[s]);
            for (int f = 0; f < n_forbidden; f++) {
                if (mid->src[s] == forbidden[f] || u == forbidden[f]) {
                    return false;
                }
            }
        }
        if (tensor_va_range(mid, &r_mid)) {
            for (int k = 0; k < n_inputs; k++) {
                if (has_in[k] && j > input_ready_idx[k] && va_overlaps(&r_mid, &r_in[k])) {
                    return false;
                }
            }
            if (has_xd && j > extra_dst_after_idx && va_overlaps(&r_mid, &r_xd)) {
                return false;
            }
        }
        if (has_xd && j > extra_dst_after_idx) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (mid->src[s] && tensor_va_range(mid->src[s], &r_mid) && va_overlaps(&r_mid, &r_xd)) {
                    return false;
                }
            }
        }
    }
    return true;
}

enum spasm_deferred_inkling_kind {
    SPASM_DEF_CLIP           = 1,
    SPASM_DEF_CONV           = 2,
    SPASM_DEF_CTRL           = 3,
    SPASM_DEF_SITU           = 4,
    SPASM_DEF_MIX            = 5,
    SPASM_DEF_CTRL_DOWN      = 6,
    SPASM_DEF_CTRL_APPLY     = 7,
    SPASM_DEF_REL_BIAS       = 8,
    SPASM_DEF_SSM_CONV_STATE = 9,
    SPASM_DEF_SHEXP_GATE     = 10,
    SPASM_DEF_MMID_GU_SWIGLU = 11,
    SPASM_DEF_DFLASH2_CONV   = 12,
    SPASM_DEF_LOGIT_SOFTCAP  = 13,
    SPASM_DEF_DENSE_GU_GLU   = 14,
    SPASM_DEF_HC_WRITE_MIX     = 15,
    SPASM_DEF_HC_READ_RMS      = 16,
    SPASM_DEF_SSM_CONV_PREFILL = 17,
    SPASM_DEF_SOFTCAP_MMID     = 18,
};

struct spasm_deferred_inkling {
    int target_idx;
    enum spasm_deferred_inkling_kind kind;
    const struct ggml_tensor * t[6];
    float f[4];
    uint32_t u0;
    uint32_t u1;
};

/* Deferred Clip fusion: [MUL(src, w) ->] L2_NORM(eps) -> SCALE(out_scale), across interleaved nodes */
static bool can_fuse_l2_norm_clip_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * node,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "l2_norm_clip_f32") || !node || (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        node->type != GGML_TYPE_F32 || node->ne[3] != 1 || node->nb[0] != sizeof(float) ||
        node->ne[0] <= 0 || node->ne[1] <= 0 || node->ne[1] > 65535 ||
        node->ne[2] <= 0 || node->ne[2] > 65535 ||
        ref_table_get(bctx, node) != 1u) {
        return false;
    }

    const struct ggml_tensor * src = NULL;
    const struct ggml_tensor * w   = NULL;
    const struct ggml_tensor * l2  = NULL;
    int l2_idx = -1;
    int n_skip = 0;
    const struct ggml_tensor * forb[2];
    int n_forb = 0;

    if (node->op == GGML_OP_MUL) {
        const struct ggml_tensor * s0 = node->src[0];
        const struct ggml_tensor * s1 = node->src[1];
        if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 ||
            s0->nb[0] != sizeof(float) || s1->nb[0] != sizeof(float) ||
            s0->ne[3] != 1 || s1->ne[3] != 1) {
            return false;
        }
        if (ggml_are_same_shape(s0, node) &&
            s1->ne[0] == node->ne[0] &&
            (s1->ne[1] == 1 || s1->ne[1] == node->ne[1]) &&
            (s1->ne[2] == 1 || s1->ne[2] == node->ne[2])) {
            src = s0; w = s1;
        } else if (ggml_are_same_shape(s1, node) &&
            s0->ne[0] == node->ne[0] &&
            (s0->ne[1] == 1 || s0->ne[1] == node->ne[1]) &&
            (s0->ne[2] == 1 || s0->ne[2] == node->ne[2])) {
            src = s1; w = s0;
        } else {
            return false;
        }
        if (w->nb[1] > (size_t)UINT32_MAX || w->nb[2] > (size_t)UINT32_MAX) return false;
        l2_idx = find_compute_consumer(cgraph, i, n_nodes, 32, node, false);
        if (l2_idx < 0 || node_done[l2_idx]) return false;
        l2 = ggml_graph_node((struct ggml_cgraph *)cgraph, l2_idx);
        if (l2->op != GGML_OP_L2_NORM || l2->src[0] != node ||
            (l2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            l2->type != GGML_TYPE_F32 || !ggml_are_same_shape(l2, node) ||
            ref_table_get(bctx, l2) != 1u) {
            return false;
        }
        out_skip_idxs[n_skip++] = l2_idx;
        forb[n_forb++] = node;
        forb[n_forb++] = l2;
    } else if (node->op == GGML_OP_L2_NORM) {
        src = node->src[0];
        if (!src || src->type != GGML_TYPE_F32 || src->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(src, node)) {
            return false;
        }
        l2 = node;
        l2_idx = i;
        forb[n_forb++] = l2;
    } else {
        return false;
    }

    if (src->nb[1] > (size_t)UINT32_MAX || src->nb[2] > (size_t)UINT32_MAX) return false;

    int sc_idx = find_compute_consumer(cgraph, l2_idx, n_nodes, 32, l2, false);
    if (sc_idx < 0 || node_done[sc_idx]) return false;
    const struct ggml_tensor * sc = ggml_graph_node((struct ggml_cgraph *)cgraph, sc_idx);
    if (sc->op != GGML_OP_SCALE || sc->src[0] != l2 ||
        sc->type != GGML_TYPE_F32 || !ggml_are_same_shape(sc, l2) ||
        sc->nb[0] != sizeof(float) ||
        sc->nb[1] > (size_t)UINT32_MAX || sc->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    float eps = 0.0f, scale = 1.0f, bias = 0.0f;
    memcpy(&eps,   (const char *)l2->op_params + 0, sizeof(float));
    memcpy(&scale, (const char *)sc->op_params + 0, sizeof(float));
    memcpy(&bias,  (const char *)sc->op_params + 4, sizeof(float));
    if (bias != 0.0f) return false;

    const struct ggml_tensor * ins[2] = { src, w };
    int in_rdy[2] = { i, i };
    if (!deferred_range_safe(cgraph, i, sc_idx, out_skip_idxs, n_skip,
                             ins, in_rdy, w ? 2 : 1, forb, n_forb, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sc_idx;
    out_def->kind       = SPASM_DEF_CLIP;
    out_def->t[0]       = src;
    out_def->t[1]       = w;
    out_def->f[0]       = eps;
    out_def->f[1]       = scale;
    *out_n_skip         = n_skip;
    return true;
}

/* Deferred Inkling2 decode shortconv fusion (n_conv=4, n_tokens=1, n_seqs=1), handles interleaved nodes */
static bool can_fuse_inkling_conv_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * cat,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[20],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "inkling_conv_f32") || !cat || cat->op != GGML_OP_CONCAT ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        cat->type != GGML_TYPE_F32 ||
        cat->ne[0] != 4 || cat->ne[1] <= 0 || cat->ne[2] != 1 || cat->ne[3] != 1) {
        return false;
    }
    int32_t dim = -1;
    memcpy(&dim, cat->op_params, sizeof(int32_t));
    if (dim != 0) return false;

    const int64_t C = cat->ne[1];
    const struct ggml_tensor * past  = cat->src[0];
    const struct ggml_tensor * cur_t = cat->src[1];
    if (!past || !cur_t ||
        past->type != GGML_TYPE_F32 || past->ne[0] != 3 || past->ne[1] != C || past->ne[2] != 1 || past->ne[3] != 1 ||
        past->nb[0] != sizeof(float) || past->nb[1] > (size_t)UINT32_MAX ||
        cur_t->type != GGML_TYPE_F32 || cur_t->ne[0] != 1 || cur_t->ne[1] != C || cur_t->ne[2] != 1 || cur_t->ne[3] != 1 ||
        cur_t->nb[1] != sizeof(float)) {
        return false;
    }

    int skip_idxs[20];
    int n_skip = 0;
    const struct ggml_tensor * forb[20];
    int n_forb = 0;
    forb[n_forb++] = cat;

    /* Find CPY(VIEW(cat, off=4), cell) and SSM_CONV(cat, w) within 32 nodes */
    int cpy_idx = -1, conv_idx = -1;
    const struct ggml_tensor * cell = NULL;
    const struct ggml_tensor * conv = NULL;
    const struct ggml_tensor * w    = NULL;
    const int lim1 = (i + 32 < n_nodes) ? (i + 32) : n_nodes;
    for (int j = i + 1; j < lim1; j++) {
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (!is_compute_op_node(t) || node_done[j]) continue;
        if (cpy_idx < 0 && t->op == GGML_OP_CPY && t->src[0] && t->src[0]->view_src == cat) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, t) != 0u) return false;
            const struct ggml_tensor * last = t->src[0];
            cell = t->src[1];
            if (!cell || last->view_offs != sizeof(float) ||
                last->ne[0] != 3 || last->ne[1] != C || last->ne[2] != 1 || last->ne[3] != 1 ||
                cell->type != GGML_TYPE_F32 || !ggml_is_contiguous(cell) || ggml_nelements(cell) != 3 * C) {
                return false;
            }
            cpy_idx = j;
            skip_idxs[n_skip++] = cpy_idx;
        } else if (conv_idx < 0 && t->op == GGML_OP_SSM_CONV && t->src[0] == cat) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || t->type != GGML_TYPE_F32 ||
                ref_table_get(bctx, t) != 1u) return false;
            w = t->src[1];
            if (!w || w->type != GGML_TYPE_F32 ||
                w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 ||
                w->nb[0] != sizeof(float) || w->nb[1] > (size_t)UINT32_MAX) {
                return false;
            }
            conv_idx = j;
            conv = t;
            skip_idxs[n_skip++] = conv_idx;
            forb[n_forb++] = conv;
        }
        if (cpy_idx >= 0 && conv_idx >= 0) break;
    }
    if (cpy_idx < 0 || conv_idx < 0) return false;

    const struct ggml_tensor * cur_out = conv;
    int cur_out_idx = conv_idx;
    const struct ggml_tensor * dyn = NULL;
    int dyn_rdy_idx = i;
    uint32_t head_shift = 0u;
    int n_dyn_lags = 0;

    /* Follow consumer of cur_out: either 4 dynamic lag ADDs or directly ADD(cur, cur_out) */
    int add_cur_idx = -1;
    const struct ggml_tensor * add_cur = NULL;
    const struct ggml_tensor * cur_orig = NULL;

    for (int step = 0; step < 5; step++) {
        int ai = find_compute_consumer(cgraph, cur_out_idx, n_nodes, 48, cur_out, true);
        if (ai < 0 || node_done[ai]) return false;
        const struct ggml_tensor * an = ggml_graph_node((struct ggml_cgraph *)cgraph, ai);
        if (an->op != GGML_OP_ADD || (an->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            an->type != GGML_TYPE_F32 || ref_table_get(bctx, an) != 1u) {
            return false;
        }
        const struct ggml_tensor * other = (unwrap_reshape(an->src[0]) == cur_out) ? an->src[1] : an->src[0];
        const struct ggml_tensor * other_u = unwrap_reshape(other);

        /* Check if this ADD is ADD(cur_orig, cur_out) */
        if ((n_dyn_lags == 0 || n_dyn_lags == 4) &&
            other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
            ggml_nelements(other) == C && tensor_va(other) == tensor_va(cur_t)) {
            add_cur_idx = ai;
            add_cur = an;
            cur_orig = other;
            skip_idxs[n_skip++] = add_cur_idx;
            forb[n_forb++] = add_cur;
            break;
        }

        /* Otherwise must be dynamic tap lag (0..3): other_u is MUL(CONT(TRANSPOSE(VIEW(cat))), VIEW(dyn)) */
        if (n_dyn_lags >= 4 || !other_u || other_u->op != GGML_OP_MUL ||
            (other_u->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            other_u->type != GGML_TYPE_F32 || ref_table_get(bctx, other_u) != 1u) {
            return false;
        }
        int mi = find_node_idx_in_range(cgraph, i + 1, ai, other_u);
        if (mi < 0 || node_done[mi]) return false;

        const struct ggml_tensor * c_cont = NULL;
        const struct ggml_tensor * tap    = NULL;
        if (unwrap_reshape(other_u->src[0]) && unwrap_reshape(other_u->src[0])->op == GGML_OP_CONT) {
            c_cont = unwrap_reshape(other_u->src[0]);
            tap    = other_u->src[1];
        } else if (unwrap_reshape(other_u->src[1]) && unwrap_reshape(other_u->src[1])->op == GGML_OP_CONT) {
            c_cont = unwrap_reshape(other_u->src[1]);
            tap    = other_u->src[0];
        } else {
            return false;
        }
        int ci = find_node_idx_in_range(cgraph, i + 1, mi, c_cont);
        if (ci < 0 || node_done[ci] || (c_cont->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            c_cont->type != GGML_TYPE_F32 || ref_table_get(bctx, c_cont) != 1u ||
            !c_cont->src[0] || c_cont->src[0]->op != GGML_OP_TRANSPOSE) {
            return false;
        }
        const struct ggml_tensor * win_v = c_cont->src[0]->src[0];
        if (!win_v || win_v->view_src != cat ||
            win_v->view_offs != (size_t)(3 - n_dyn_lags) * sizeof(float) ||
            win_v->ne[0] != 1 || win_v->ne[1] != C || win_v->ne[2] != 1 || win_v->ne[3] != 1) {
            return false;
        }
        if (!tap || tap->op != GGML_OP_VIEW || !tap->src[0] ||
            tap->view_offs != (size_t)n_dyn_lags * sizeof(float) ||
            tap->ne[0] != 1 || tap->ne[2] != 1 || tap->ne[3] != 1 ||
            tap->src[0]->ne[0] != 4 || tap->src[0]->ne[1] != tap->ne[1] || tap->src[0]->ne[2] != 1 ||
            tap->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(tap->src[0])) {
            return false;
        }
        const int64_t n_heads = tap->ne[1];
        if (n_heads <= 0 || (C % n_heads) != 0) return false;
        const uint64_t hd = (uint64_t)(C / n_heads);
        if (hd == 0u || (hd & (hd - 1u)) != 0u) return false;
        uint32_t hs = 0u;
        while ((1ull << hs) < hd) hs++;
        const struct ggml_tensor * dyn_cur = unwrap_reshape(tap->src[0]);
        if (n_dyn_lags == 0) {
            dyn = dyn_cur;
            head_shift = hs;
            int di = find_node_idx_in_range(cgraph, (i > 64) ? (i - 64) : 0, mi, dyn);
            dyn_rdy_idx = (di >= 0) ? di : i;
        } else if (dyn_cur != dyn || hs != head_shift) {
            return false;
        }

        skip_idxs[n_skip++] = ci;
        skip_idxs[n_skip++] = mi;
        skip_idxs[n_skip++] = ai;
        forb[n_forb++] = c_cont;
        forb[n_forb++] = other_u;
        forb[n_forb++] = an;
        cur_out = an;
        cur_out_idx = ai;
        n_dyn_lags++;
    }
    if (add_cur_idx < 0 || (n_dyn_lags != 0 && n_dyn_lags != 4)) return false;

    /* SCALE(add_cur, inv_sqrt) */
    int sc_idx = find_compute_consumer(cgraph, add_cur_idx, n_nodes, 32, add_cur, false);
    if (sc_idx < 0 || node_done[sc_idx]) return false;
    const struct ggml_tensor * sc = ggml_graph_node((struct ggml_cgraph *)cgraph, sc_idx);
    if (sc->op != GGML_OP_SCALE || sc->src[0] != add_cur ||
        sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc) != C) {
        return false;
    }
    float inv_sqrt = 1.0f, bias = 0.0f;
    memcpy(&inv_sqrt, (const char *)sc->op_params + 0, sizeof(float));
    memcpy(&bias,     (const char *)sc->op_params + 4, sizeof(float));
    if (bias != 0.0f) return false;

    const struct ggml_tensor * res = NULL;
    int res_rdy_idx = i;
    int target_idx = sc_idx;

    /* Optional trailing residual ADD(res, sc) */
    if ((sc->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, sc) == 1u) {
        int ri = find_compute_consumer(cgraph, sc_idx, n_nodes, 16, sc, false);
        if (ri >= 0 && !node_done[ri]) {
            const struct ggml_tensor * radd = ggml_graph_node((struct ggml_cgraph *)cgraph, ri);
            if (radd->op == GGML_OP_ADD && radd->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(radd) && ggml_nelements(radd) == C) {
                const struct ggml_tensor * other = (radd->src[0] == sc) ? radd->src[1] : radd->src[0];
                if (other && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                    ggml_nelements(other) == C) {
                    int rsrc_i = find_node_idx_in_range(cgraph, (i > 64) ? (i - 64) : 0, ri, other);
                    res = other;
                    res_rdy_idx = (rsrc_i >= 0) ? rsrc_i : i;
                    skip_idxs[n_skip++] = sc_idx;
                    forb[n_forb++] = sc;
                    target_idx = ri;
                }
            }
        }
    }

    /* Verify cat is referenced ONLY by nodes within (i, target_idx] */
    uint32_t inner_cat_refs = 0u;
    for (int j = i + 1; j <= target_idx; j++) {
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        bool view_in_src = false;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t->src[s] == cat) {
                inner_cat_refs++;
                if (t->src[s] == t->view_src) view_in_src = true;
            }
        }
        if (t->view_src == cat && !view_in_src) {
            inner_cat_refs++;
        }
    }
    if (ref_table_get(bctx, cat) != inner_cat_refs) {
        return false;
    }

    const struct ggml_tensor * ins[5] = { past, cur_orig, w, dyn, res };
    int in_rdy[5] = { i, i, i, dyn_rdy_idx, res_rdy_idx };
    int n_ins = 3;
    if (dyn) { ins[n_ins] = dyn; in_rdy[n_ins] = dyn_rdy_idx; n_ins++; }
    if (res) { ins[n_ins] = res; in_rdy[n_ins] = res_rdy_idx; n_ins++; }
    if (!deferred_range_safe(cgraph, i, target_idx, skip_idxs, n_skip,
                             ins, in_rdy, n_ins, forb, n_forb, cell, cpy_idx)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = target_idx;
    out_def->kind       = SPASM_DEF_CONV;
    out_def->t[0]       = past;
    out_def->t[1]       = cur_orig;
    out_def->t[2]       = cell;
    out_def->t[3]       = w;
    out_def->t[4]       = dyn;
    out_def->t[5]       = res;
    out_def->f[0]       = inv_sqrt;
    out_def->u0         = head_shift;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip_idxs[k];
    *out_n_skip = n_skip;
    return true;
}

/* Deferred Inkling2 control() down-projection fusion (3 ops -> 1 dispatch, N <= 8):
 *   CONCAT(reshape(cur,[D,1,N]), reshape(msg,[D,1,N]), dim=1) -> RMS_NORM(eps) -> reshape([2D,N]) -> MUL_MAT(W_down[2D,R], .) */
static bool can_fuse_inkling_ctrl_down_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * cat,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[1]
) {
    if (!SPASM_K(bctx, "inkling_ctrl_down_f32") || !cat || cat->op != GGML_OP_CONCAT ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
        cat->ne[1] != 2 || cat->ne[2] <= 0 || cat->ne[2] > 8 || cat->ne[3] != 1 ||
        (cat->ne[0] & 3) != 0 || cat->ne[0] <= 0 || cat->ne[0] > 65536 ||
        ref_table_get(bctx, cat) != 1u) {
        return false;
    }
    int32_t dim = 0;
    memcpy(&dim, cat->op_params, sizeof(int32_t));
    if (dim != 1) return false;
    const struct ggml_tensor * cur = cat->src[0];
    const struct ggml_tensor * msg = cat->src[1];
    if (!cur || !msg || cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 ||
        cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) ||
        cur->ne[0] != cat->ne[0] || cur->ne[1] != 1 || cur->ne[2] != cat->ne[2] || cur->ne[3] != 1 ||
        msg->ne[0] != cat->ne[0] || msg->ne[1] != 1 || msg->ne[2] != cat->ne[2] || msg->ne[3] != 1 ||
        cur->nb[2] > (size_t)UINT32_MAX || msg->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int rms_idx = find_compute_consumer(cgraph, i, n_nodes, 24, cat, false);
    if (rms_idx < 0 || node_done[rms_idx]) return false;
    const struct ggml_tensor * rms = ggml_graph_node((struct ggml_cgraph *)cgraph, rms_idx);
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != cat ||
        (rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
        ref_table_get(bctx, rms) != 1u) {
        return false;
    }
    float eps = 1e-6f;
    memcpy(&eps, rms->op_params, sizeof(float));

    int mm_idx = find_compute_consumer(cgraph, rms_idx, n_nodes, 24, rms, true);
    if (mm_idx < 0 || node_done[mm_idx]) return false;
    const struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *)cgraph, mm_idx);
    if (mm->op != GGML_OP_MUL_MAT ||
        mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        mm->ne[2] != 1 || mm->ne[3] != 1 || mm->ne[1] != cat->ne[2] ||
        mm->ne[0] <= 0 || mm->ne[0] > 256 || mm->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * w = mm->src[0];
    const struct ggml_tensor * x = mm->src[1];
    if (!w || !x || unwrap_reshape(x) != rms ||
        (x != rms && ref_table_get(bctx, x) != 1u) ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != 2 * cat->ne[0] || w->ne[1] != mm->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[1] > (size_t)UINT32_MAX ||
        x->ne[0] != 2 * cat->ne[0] || x->ne[1] != cat->ne[2] || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }

    int skip1[1] = { rms_idx };
    const struct ggml_tensor * ins[3] = { cur, msg, w };
    int in_rdy[3] = { i, i, i };
    const struct ggml_tensor * forb[3] = { cat, rms, x };
    if (!deferred_range_safe(cgraph, i, mm_idx, skip1, 1, ins, in_rdy, 3, forb, 3, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = mm_idx;
    out_def->kind       = SPASM_DEF_CTRL_DOWN;
    out_def->t[0]       = cur;
    out_def->t[1]       = msg;
    out_def->t[2]       = w;
    out_def->f[0]       = eps;
    out_skip_idxs[0]    = rms_idx;
    return true;
}

/* Deferred Inkling2 control() up-projection + gate apply (8 ops -> 1 dispatch, R == 64, N <= 8):
 *   MM(W_forget[64,D], gate) -> TANH -> MUL(., cur) -> SUB(cur, .)
 * + MM(W_gain[64,D],   gate) -> TANH -> MUL(., msg) -> ADD(sub, .)
 * Symmetric: matches regardless of whether W_forget or W_gain appears first in graph order! */
static bool can_fuse_inkling_ctrl_apply_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * mm0,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[6]
) {
    if (!SPASM_K(bctx, "inkling_ctrl_apply_f32") || !mm0 || mm0->op != GGML_OP_MUL_MAT ||
        (mm0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        mm0->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm0) ||
        mm0->ne[2] != 1 || mm0->ne[3] != 1 || mm0->ne[1] <= 0 || mm0->ne[1] > 8 ||
        mm0->ne[0] <= 0 || mm0->ne[0] > 65536 ||
        ref_table_get(bctx, mm0) != 1u) {
        return false;
    }
    const struct ggml_tensor * w0   = mm0->src[0];
    const struct ggml_tensor * gate = mm0->src[1];
    if (!w0 || !gate ||
        w0->type != GGML_TYPE_F32 || !ggml_is_contiguous(w0) ||
        w0->ne[0] != 64 || w0->ne[1] != mm0->ne[0] || w0->ne[2] != 1 || w0->ne[3] != 1 ||
        gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) ||
        gate->ne[0] != 64 || gate->ne[1] != mm0->ne[1] || gate->ne[2] != 1 || gate->ne[3] != 1) {
        return false;
    }
    const int64_t D = mm0->ne[0];
    const int64_t N = mm0->ne[1];

    int tanh0_idx = find_compute_consumer(cgraph, i, n_nodes, 32, mm0, false);
    if (tanh0_idx < 0 || node_done[tanh0_idx]) return false;
    const struct ggml_tensor * tanh0 = ggml_graph_node((struct ggml_cgraph *)cgraph, tanh0_idx);
    if (tanh0->op != GGML_OP_UNARY || ggml_get_unary_op(tanh0) != GGML_UNARY_OP_TANH ||
        (tanh0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || tanh0->src[0] != mm0 ||
        tanh0->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh0) ||
        ref_table_get(bctx, tanh0) != 1u) {
        return false;
    }

    int mul0_idx = find_compute_consumer(cgraph, tanh0_idx, n_nodes, 32, tanh0, false);
    if (mul0_idx < 0 || node_done[mul0_idx]) return false;
    const struct ggml_tensor * mul0 = ggml_graph_node((struct ggml_cgraph *)cgraph, mul0_idx);
    if (mul0->op != GGML_OP_MUL || (mul0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        mul0->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul0) ||
        mul0->ne[0] != D || mul0->ne[1] != N || mul0->ne[2] != 1 || mul0->ne[3] != 1 ||
        ref_table_get(bctx, mul0) != 1u) {
        return false;
    }
    const struct ggml_tensor * op0 = (mul0->src[0] == tanh0) ? mul0->src[1] : mul0->src[0];
    if (!op0 || op0->type != GGML_TYPE_F32 || op0->nb[0] != sizeof(float) ||
        op0->ne[0] != D || op0->ne[1] != N || op0->ne[2] != 1 || op0->ne[3] != 1 ||
        op0->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }

    int next0_idx = find_compute_consumer(cgraph, mul0_idx, n_nodes, 48, mul0, false);
    if (next0_idx < 0 || node_done[next0_idx]) return false;
    const struct ggml_tensor * next0 = ggml_graph_node((struct ggml_cgraph *)cgraph, next0_idx);

    const struct ggml_tensor * cur = NULL, * msg = NULL;
    const struct ggml_tensor * w_gain = NULL, * w_forget = NULL;
    const struct ggml_tensor * sub_c = NULL, * add_n = NULL;
    const struct ggml_tensor * mm1 = NULL, * tanh1 = NULL, * mul1 = NULL;
    int sub_idx = -1, add_idx = -1, mm1_idx = -1, tanh1_idx = -1, mul1_idx = -1;

    if (next0->op == GGML_OP_SUB) {
        /* Case A: mm0 is forget branch */
        sub_c = next0;
        sub_idx = next0_idx;
        cur = op0;
        w_forget = w0;
        if ((sub_c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            sub_c->src[0] != cur || sub_c->src[1] != mul0 ||
            sub_c->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub_c) ||
            ref_table_get(bctx, sub_c) != 1u) {
            return false;
        }
        add_idx = find_compute_consumer(cgraph, sub_idx, n_nodes, 96, sub_c, false);
        if (add_idx < 0 || node_done[add_idx]) return false;
        add_n = ggml_graph_node((struct ggml_cgraph *)cgraph, add_idx);
        if (add_n->op != GGML_OP_ADD || add_n->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(add_n) || add_n->ne[0] != D || add_n->ne[1] != N ||
            add_n->ne[2] != 1 || add_n->ne[3] != 1 || add_n->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
        mul1 = (add_n->src[0] == sub_c) ? add_n->src[1] : add_n->src[0];
        if (!mul1 || mul1->op != GGML_OP_MUL || (mul1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            mul1->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul1) ||
            mul1->ne[0] != D || mul1->ne[1] != N || mul1->ne[2] != 1 || mul1->ne[3] != 1 ||
            ref_table_get(bctx, mul1) != 1u) {
            return false;
        }
        if (mul1->src[0] && mul1->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(mul1->src[0]) == GGML_UNARY_OP_TANH) {
            tanh1 = mul1->src[0]; msg = mul1->src[1];
        } else if (mul1->src[1] && mul1->src[1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(mul1->src[1]) == GGML_UNARY_OP_TANH) {
            tanh1 = mul1->src[1]; msg = mul1->src[0];
        } else {
            return false;
        }
        if (!tanh1 || !msg || (tanh1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, tanh1) != 1u ||
            msg->type != GGML_TYPE_F32 || msg->nb[0] != sizeof(float) ||
            msg->ne[0] != D || msg->ne[1] != N || msg->ne[2] != 1 || msg->ne[3] != 1 ||
            msg->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
        mm1 = tanh1->src[0];
        if (!mm1 || mm1->op != GGML_OP_MUL_MAT || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, mm1) != 1u || mm1->src[1] != gate) {
            return false;
        }
        w_gain = mm1->src[0];
    } else if (next0->op == GGML_OP_ADD) {
        /* Case B: mm0 is gain branch */
        add_n = next0;
        add_idx = next0_idx;
        msg = op0;
        w_gain = w0;
        if (add_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_n) ||
            add_n->ne[0] != D || add_n->ne[1] != N || add_n->ne[2] != 1 || add_n->ne[3] != 1 ||
            add_n->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
        sub_c = (add_n->src[0] == mul0) ? add_n->src[1] : add_n->src[0];
        if (!sub_c || sub_c->op != GGML_OP_SUB || (sub_c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            sub_c->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub_c) ||
            ref_table_get(bctx, sub_c) != 1u) {
            return false;
        }
        cur  = sub_c->src[0];
        mul1 = sub_c->src[1];
        if (!cur || !mul1 || mul1->op != GGML_OP_MUL || (mul1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) ||
            cur->ne[0] != D || cur->ne[1] != N || cur->ne[2] != 1 || cur->ne[3] != 1 ||
            cur->nb[1] > (size_t)UINT32_MAX ||
            ref_table_get(bctx, mul1) != 1u) {
            return false;
        }
        if (mul1->src[0] == cur) {
            tanh1 = mul1->src[1];
        } else if (mul1->src[1] == cur) {
            tanh1 = mul1->src[0];
        } else {
            return false;
        }
        if (!tanh1 || tanh1->op != GGML_OP_UNARY || ggml_get_unary_op(tanh1) != GGML_UNARY_OP_TANH ||
            (tanh1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, tanh1) != 1u) {
            return false;
        }
        mm1 = tanh1->src[0];
        if (!mm1 || mm1->op != GGML_OP_MUL_MAT || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, mm1) != 1u || mm1->src[1] != gate) {
            return false;
        }
        w_forget = mm1->src[0];
        sub_idx = find_node_idx_in_range(cgraph, i + 1, add_idx, sub_c);
        if (sub_idx < 0 || node_done[sub_idx]) return false;
    } else {
        return false;
    }

    if (!w_gain || !w_forget ||
        w_gain->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_gain) ||
        w_gain->ne[0] != 64 || w_gain->ne[1] != D || w_gain->ne[2] != 1 || w_gain->ne[3] != 1 ||
        w_forget->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_forget) ||
        w_forget->ne[0] != 64 || w_forget->ne[1] != D || w_forget->ne[2] != 1 || w_forget->ne[3] != 1) {
        return false;
    }
    mul1_idx  = find_node_idx_in_range(cgraph, i + 1, add_idx, mul1);
    tanh1_idx = find_node_idx_in_range(cgraph, i + 1, add_idx, tanh1);
    mm1_idx   = find_node_idx_in_range(cgraph, i + 1, add_idx, mm1);
    if (mul1_idx < 0 || tanh1_idx < 0 || mm1_idx < 0 ||
        node_done[mul1_idx] || node_done[tanh1_idx] || node_done[mm1_idx]) {
        return false;
    }

    int cur_i = find_node_idx_in_range(cgraph, i + 1, add_idx, cur);
    int msg_i = find_node_idx_in_range(cgraph, i + 1, add_idx, msg);
    int skip6[6] = { tanh0_idx, mul0_idx, sub_idx, mm1_idx, tanh1_idx, mul1_idx };
    const struct ggml_tensor * ins[5] = { cur, msg, gate, w_gain, w_forget };
    int in_rdy[5] = { cur_i >= 0 ? cur_i : i, msg_i >= 0 ? msg_i : i, i, i, i };
    const struct ggml_tensor * forb[7] = { mm0, tanh0, mul0, sub_c, mm1, tanh1, mul1 };
    if (!deferred_range_safe(cgraph, i, add_idx, skip6, 6, ins, in_rdy, 5, forb, 7, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = add_idx;
    out_def->kind       = SPASM_DEF_CTRL_APPLY;
    out_def->t[0]       = cur;
    out_def->t[1]       = msg;
    out_def->t[2]       = gate;
    out_def->t[3]       = w_gain;
    out_def->t[4]       = w_forget;
    for (int k = 0; k < 6; k++) out_skip_idxs[k] = skip6[k];
    return true;
}

static bool is_strided_col_cont_view(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * cont,
    const struct ggml_tensor ** out_view
) {
    if (!cont || cont->op != GGML_OP_CONT ||
        (cont->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
        ref_table_get(bctx, cont) != 2u) {
        return false;
    }
    const struct ggml_tensor * v = cont->src[0];
    if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32 ||
        v->ne[0] != 1 || v->ne[1] <= 0 || (v->ne[1] & 3) != 0 || v->ne[1] > 65536 ||
        v->ne[2] <= 0 || v->ne[2] > 8 || v->ne[3] != 1 ||
        v->nb[0] != 4 || v->nb[1] < 4 || (v->nb[1] & 3) != 0 || v->nb[1] > 65532 ||
        v->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    *out_view = v;
    return true;
}

/* Fold strided CONT(view_3d(messages/mixed, 1, D, N)) directly into inkling_ctrl_down + inkling_ctrl_apply
 * so all 96 message CONTs (+ 12 looped full-attn mixed CONTs = 108 dispatches/tok) are eliminated! */
static bool can_fuse_inkling_ctrl_cont_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * cont0,
    struct spasm_deferred_inkling * out_down,
    struct spasm_deferred_inkling * out_apply,
    int out_skip_idxs[10],
    int * out_n_skip
) {
    const struct ggml_tensor * v0 = NULL;
    if (!SPASM_K(bctx, "inkling_ctrl_down_f32") || !SPASM_K(bctx, "inkling_ctrl_apply_f32") ||
        !is_strided_col_cont_view(bctx, cont0, &v0)) {
        return false;
    }
    /* Find the CONCAT (ctrl_down root) consuming cont0 via reshape */
    int cat_idx = -1;
    const int cat_end = (i + 160 < n_nodes) ? (i + 160) : n_nodes;
    for (int j = i + 1; j < cat_end; j++) {
        if (node_done[j]) continue;
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (t->op == GGML_OP_CONCAT &&
            (unwrap_reshape(t->src[0]) == cont0 || unwrap_reshape(t->src[1]) == cont0)) {
            cat_idx = j;
            break;
        }
    }
    if (cat_idx < 0) return false;

    const struct ggml_tensor * cat = ggml_graph_node((struct ggml_cgraph *)cgraph, cat_idx);
    int sk_down[1] = { -1 };
    if (!can_fuse_inkling_ctrl_down_def(bctx, cgraph, cat_idx, n_nodes, node_done, cat, out_down, sk_down)) {
        return false;
    }
    const struct ggml_tensor * gate = ggml_graph_node((struct ggml_cgraph *)cgraph, out_down->target_idx);

    /* Find the first MUL_MAT consuming gate (ctrl_apply root) */
    int mm0_idx = -1;
    const int mm_end = (out_down->target_idx + 64 < n_nodes) ? (out_down->target_idx + 64) : n_nodes;
    for (int j = out_down->target_idx + 1; j < mm_end; j++) {
        if (node_done[j]) continue;
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (t->op == GGML_OP_MUL_MAT && t->src[1] == gate) {
            mm0_idx = j;
            break;
        }
    }
    if (mm0_idx < 0) return false;

    const struct ggml_tensor * mm0 = ggml_graph_node((struct ggml_cgraph *)cgraph, mm0_idx);
    int sk_apply[6];
    if (!can_fuse_inkling_ctrl_apply_def(bctx, cgraph, mm0_idx, n_nodes, node_done, mm0, out_apply, sk_apply)) {
        return false;
    }

    const struct ggml_tensor * cur_3d = out_down->t[0];
    const struct ggml_tensor * msg_3d = out_down->t[1];
    const struct ggml_tensor * cur_2d = out_apply->t[0];
    const struct ggml_tensor * msg_2d = out_apply->t[1];
    const struct ggml_tensor * cur_c  = unwrap_reshape(cur_3d);
    const struct ggml_tensor * msg_c  = unwrap_reshape(msg_3d);
    if (unwrap_reshape(cur_2d) != cur_c || unwrap_reshape(msg_2d) != msg_c) {
        return false;
    }

    /* Determine whether cur_c and/or msg_c are exclusively consumed by this ctrl_down + ctrl_apply pair */
    const struct ggml_tensor * cur_v = NULL;
    const struct ggml_tensor * msg_v = NULL;
    const bool fold_cur =
        is_strided_col_cont_view(bctx, cur_c, &cur_v) &&
        cur_2d->op == GGML_OP_RESHAPE && cur_2d->src[0] == cur_c &&
        cur_3d->op == GGML_OP_RESHAPE && cur_3d->src[0] == cur_2d &&
        ref_table_get(bctx, cur_2d) == 3u && ref_table_get(bctx, cur_3d) == 1u;
    const bool fold_msg =
        is_strided_col_cont_view(bctx, msg_c, &msg_v) &&
        msg_2d->op == GGML_OP_RESHAPE && msg_2d->src[0] == msg_c &&
        msg_3d->op == GGML_OP_RESHAPE && msg_3d->src[0] == msg_2d &&
        ref_table_get(bctx, msg_2d) == 2u && ref_table_get(bctx, msg_3d) == 1u;

    if (!((fold_cur && cur_c == cont0) || (fold_msg && msg_c == cont0))) {
        return false;
    }

    int other_cont_idx = -1;
    if (fold_cur && fold_msg) {
        const struct ggml_tensor * other_c = (cur_c == cont0) ? msg_c : cur_c;
        other_cont_idx = find_node_idx_in_range(cgraph, i + 1, cat_idx, other_c);
        if (other_cont_idx < 0 || node_done[other_cont_idx]) {
            return false;
        }
    }

    /* Build full skip list (all nodes in [i+1 .. add_idx-1] that will not execute) */
    int skip_all[10];
    int n_sk = 0;
    skip_all[n_sk++] = cat_idx;
    skip_all[n_sk++] = sk_down[0];
    skip_all[n_sk++] = mm0_idx;
    for (int k = 0; k < 6; k++) skip_all[n_sk++] = sk_apply[k];
    if (other_cont_idx >= 0) skip_all[n_sk++] = other_cont_idx;

    /* VA-range liveness guard: ensure no executed write in (i .. add_idx] clobbers cur_v / msg_v */
    struct spasm_va_range r_cur_v, r_msg_v;
    const bool has_rc = fold_cur && tensor_va_range(cur_v, &r_cur_v);
    const bool has_rm = fold_msg && tensor_va_range(msg_v, &r_msg_v);
    if ((fold_cur && !has_rc) || (fold_msg && !has_rm)) {
        return false;
    }
    for (int j = i + 1; j <= out_apply->target_idx; j++) {
        if (node_done[j]) continue;
        bool is_sk = false;
        for (int k = 0; k < n_sk; k++) {
            if (j == skip_all[k]) { is_sk = true; break; }
        }
        if (is_sk) continue;
        const struct ggml_tensor * t = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) {
            continue;
        }
        struct spasm_va_range r_w;
        if (!tensor_va_range(t, &r_w)) return false;
        if (has_rc && va_overlaps(&r_w, &r_cur_v)) return false;
        if (has_rm && va_overlaps(&r_w, &r_msg_v)) return false;
    }

    if (fold_cur) {
        out_down->t[0]  = cur_v;
        out_apply->t[0] = cur_v;
    }
    if (fold_msg) {
        out_down->t[1]  = msg_v;
        out_apply->t[1] = msg_v;
    }
    for (int k = 0; k < n_sk; k++) out_skip_idxs[k] = skip_all[k];
    *out_n_skip = n_sk;
    return true;
}

/* Deferred Inkling2 relative-bias fusion (3->1 or 2->1 dispatch, K == 16):
 *   PAD(attn_rel_bias[16, M_src], 0, 1, 0, 0) -> MUL_MAT(., Rcur[16, H, N]) [-> SUB(., sinks[1, H, N])] */
static bool can_fuse_inkling_rel_bias_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * pad_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[1],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "inkling_rel_bias_f32") || !pad_n || pad_n->op != GGML_OP_PAD ||
        (pad_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        pad_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(pad_n) ||
        pad_n->ne[0] != 16 || pad_n->ne[2] != 1 || pad_n->ne[3] != 1 ||
        ref_table_get(bctx, pad_n) != 1u) {
        return false;
    }
    const int32_t * ip = (const int32_t *)pad_n->op_params;
    if (ip[0] != 0 || ip[1] != 0 || ip[2] != 0 || ip[3] != 1 ||
        ip[4] != 0 || ip[5] != 0 || ip[6] != 0 || ip[7] != 0 || ip[8] != 0) {
        return false;
    }
    const struct ggml_tensor * w = pad_n->src[0];
    if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != 16 || w->ne[1] <= 0 || w->ne[1] > 65534 ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] + 1 != pad_n->ne[1]) {
        return false;
    }

    int mm_idx = find_compute_consumer(cgraph, i, n_nodes, 512, pad_n, false);
    if (mm_idx < 0 || node_done[mm_idx]) return false;
    const struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *)cgraph, mm_idx);
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0] != pad_n ||
        mm->type != GGML_TYPE_F32 || mm->nb[0] != sizeof(float) || mm->ne[3] != 1 ||
        mm->ne[0] != pad_n->ne[1] || mm->ne[1] <= 0 || mm->ne[1] > 65535 ||
        mm->ne[2] <= 0 || mm->ne[2] > 65535 ||
        mm->nb[1] > (size_t)UINT32_MAX || mm->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * r = mm->src[1];
    if (!r || r->type != GGML_TYPE_F32 || r->nb[0] != sizeof(float) ||
        r->ne[0] != 16 || r->ne[1] != mm->ne[1] || r->ne[2] != mm->ne[2] || r->ne[3] != 1 ||
        r->nb[1] > (size_t)UINT32_MAX || r->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int r_i = find_node_idx_in_range(cgraph, i + 1, mm_idx, r);

    /* Try full 3-op fusion (PAD -> MUL_MAT -> SUB) first */
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, mm) == 1u) {
        int sub_idx = find_compute_consumer(cgraph, mm_idx, n_nodes, 512, mm, false);
        if (sub_idx >= 0 && !node_done[sub_idx]) {
            const struct ggml_tensor * sub = ggml_graph_node((struct ggml_cgraph *)cgraph, sub_idx);
            const struct ggml_tensor * sink = (sub->op == GGML_OP_SUB && sub->src[0] == mm) ? sub->src[1] : NULL;
            if (sink && sub->type == GGML_TYPE_F32 && sub->nb[0] == sizeof(float) &&
                sub->ne[0] == mm->ne[0] && sub->ne[1] == mm->ne[1] && sub->ne[2] == mm->ne[2] && sub->ne[3] == 1 &&
                sub->nb[1] <= (size_t)UINT32_MAX && sub->nb[2] <= (size_t)UINT32_MAX &&
                sink->type == GGML_TYPE_F32 &&
                sink->ne[0] == 1 && sink->ne[1] == mm->ne[1] && sink->ne[2] == mm->ne[2] && sink->ne[3] == 1 &&
                sink->nb[1] <= (size_t)UINT32_MAX && sink->nb[2] <= (size_t)UINT32_MAX) {
                int sink_i = find_node_idx_in_range(cgraph, i + 1, sub_idx, sink);
                int skip1[1] = { mm_idx };
                const struct ggml_tensor * ins[3] = { w, r, sink };
                int in_rdy[3] = { i, r_i >= 0 ? r_i : i, sink_i >= 0 ? sink_i : i };
                const struct ggml_tensor * forb[2] = { pad_n, mm };
                if (deferred_range_safe(cgraph, i, sub_idx, skip1, 1, ins, in_rdy, 3, forb, 2, NULL, -1)) {
                    memset(out_def, 0, sizeof(*out_def));
                    out_def->target_idx = sub_idx;
                    out_def->kind       = SPASM_DEF_REL_BIAS;
                    out_def->t[0]       = w;
                    out_def->t[1]       = r;
                    out_def->t[2]       = sink;
                    out_skip_idxs[0]    = mm_idx;
                    *out_n_skip         = 1;
                    return true;
                }
            }
        }
    }

    /* Fallback: 2-op fusion (PAD -> MUL_MAT) at mm_idx when Rcur would be clobbered before SUB */
    const struct ggml_tensor * ins2[2] = { w, r };
    int in_rdy2[2] = { i, r_i >= 0 ? r_i : i };
    const struct ggml_tensor * forb1[1] = { pad_n };
    if (!deferred_range_safe(cgraph, i, mm_idx, NULL, 0, ins2, in_rdy2, 2, forb1, 1, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = mm_idx;
    out_def->kind       = SPASM_DEF_REL_BIAS;
    out_def->t[0]       = w;
    out_def->t[1]       = r;
    out_def->t[2]       = NULL;
    *out_n_skip         = 0;
    return true;
}

/* Deferred GDN/Mamba conv-state + 4-tap SSM_CONV [+ SiLU] fusion (N == 1, k_conv == 4, D % 4 == 0):
 *   CONCAT(past[3, D, 1], cur[1, D, 1], dim=0) -> CPY(view(cat, offset=4), state_dst)
 *   -> SSM_CONV(cat, w[4, D]) [-> SILU]
 * Replaces 3-4 dispatches (incl. non-contiguous CONCAT & scalar CPY) with 1 fully b128-coalesced dispatch! */
static bool can_fuse_ssm_conv_state_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * cat,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "ssm_conv_state_silu_f32") || !cat || cat->op != GGML_OP_CONCAT ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
        cat->ne[0] != 4 || cat->ne[1] <= 0 || (cat->ne[1] & 3) != 0 ||
        cat->ne[2] != 1 || cat->ne[3] != 1 ||
        ref_table_get(bctx, cat) != 2u) {
        return false;
    }
    int32_t dim = 0;
    memcpy(&dim, cat->op_params, sizeof(int32_t));
    if (dim != 0) return false;

    const int64_t D = cat->ne[1];
    const struct ggml_tensor * past = cat->src[0];
    const struct ggml_tensor * cur  = cat->src[1];
    if (!past || !cur || past->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(past) ||
        past->ne[0] != 3 || past->ne[1] != D || past->ne[2] != 1 || past->ne[3] != 1 ||
        cur->ne[0] != 1 || cur->ne[1] != D || cur->ne[2] != 1 || cur->ne[3] != 1 ||
        cur->nb[1] != sizeof(float)) {
        return false;
    }

    int cpy_idx = -1, conv_idx = -1;
    const struct ggml_tensor * cpy = NULL;
    const struct ggml_tensor * conv = NULL;
    const int limit = (i + 64 < n_nodes) ? (i + 64) : n_nodes;
    for (int j = i + 1; j < limit; j++) {
        if (node_done[j]) continue;
        const struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (!is_compute_op_node(cand)) continue;
        if (cpy_idx < 0 && cand->op == GGML_OP_CPY && cand->src[0] &&
            cand->src[0]->view_src == cat && cand->src[0]->view_offs == sizeof(float) &&
            cand->src[0]->ne[0] == 3 && cand->src[0]->ne[1] == D &&
            cand->src[0]->ne[2] == 1 && cand->src[0]->ne[3] == 1 &&
            cand->type == GGML_TYPE_F32 && ggml_is_contiguous(cand) &&
            ggml_nelements(cand) == 3 * D &&
            cand->src[0]->type == GGML_TYPE_F32 &&
            cand->src[0]->nb[0] == sizeof(float) && cand->src[0]->nb[1] == 4 * sizeof(float)) {
            cpy_idx = j;
            cpy = cand;
        } else if (conv_idx < 0 && cand->op == GGML_OP_SSM_CONV && cand->src[0] == cat) {
            conv_idx = j;
            conv = cand;
        }
        if (cpy_idx >= 0 && conv_idx >= 0) break;
    }
    if (cpy_idx < 0 || conv_idx < 0 || conv_idx <= cpy_idx) {
        return false;
    }
    const struct ggml_tensor * w = conv->src[1];
    if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != 4 || w->ne[1] != D || w->ne[2] != 1 || w->ne[3] != 1 ||
        conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        ggml_nelements(conv) != D) {
        return false;
    }

    int target_idx = conv_idx;
    const struct ggml_tensor * dst_n = conv;
    uint32_t do_silu = 0u;
    int skip[2] = { cpy_idx, 0 };
    int n_skip = 1;
    const struct ggml_tensor * forb[3] = { cat, cpy->src[0], NULL };
    int n_forb = 2;

    if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, conv) == 1u) {
        int silu_idx = find_compute_consumer(cgraph, conv_idx, n_nodes, 32, conv, false);
        if (silu_idx >= 0 && !node_done[silu_idx]) {
            const struct ggml_tensor * silu = ggml_graph_node((struct ggml_cgraph *)cgraph, silu_idx);
            if (silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU &&
                silu->src[0] == conv && silu->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(silu) && ggml_nelements(silu) == D) {
                target_idx      = silu_idx;
                dst_n           = silu;
                do_silu         = 1u;
                skip[n_skip++]  = conv_idx;
                forb[n_forb++]  = conv;
            }
        }
    }

    /* Check VA non-overlap: state_dst may alias past (exact same offset & size, in-place safe!),
     * but must not overlap cur, w, or dst_n. */
    struct spasm_va_range r_past, r_cur, r_w, r_st, r_dst;
    if (!tensor_va_range(past, &r_past) || !tensor_va_range(cur, &r_cur) ||
        !tensor_va_range(w, &r_w) || !tensor_va_range(cpy, &r_st) ||
        !tensor_va_range(dst_n, &r_dst)) {
        return false;
    }
    if (va_overlaps(&r_st, &r_cur) || va_overlaps(&r_st, &r_w) || va_overlaps(&r_st, &r_dst)) {
        return false;
    }
    if (va_overlaps(&r_st, &r_past) && (r_st.lo != r_past.lo || r_st.hi != r_past.hi)) {
        return false;
    }

    const struct ggml_tensor * ins[3] = { past, cur, w };
    int in_rdy[3] = { i, i, i };
    if (!deferred_range_safe(cgraph, i, target_idx, skip, n_skip, ins, in_rdy, 3, forb, n_forb, cpy, i)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = target_idx;
    out_def->kind       = SPASM_DEF_SSM_CONV_STATE;
    out_def->t[0]       = past;
    out_def->t[1]       = cur;
    out_def->t[2]       = cpy;
    out_def->t[3]       = w;
    out_def->u0         = do_silu;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip         = n_skip;
    return true;
}

/* Deferred Logit Softcap fusion: SCALE(s1) -> [SCALE(s2) ->] UNARY(TANH) -> [SCALE(s3)]
 * Collapses 2-4 full-vocab elementwise passes (Gemma-4 262K, Muse-Glimmer 202K, Inkling 201K)
 * into ONE vectorized b128 dispatch: dst = out_scale * tanh(in_scale * src). */
static bool can_fuse_logit_softcap_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * sc0,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[3],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "logit_softcap_f32") || !sc0 || sc0->op != GGML_OP_SCALE ||
        (sc0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sc0->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc0) ||
        !sc0->src[0] || sc0->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc0->src[0]) ||
        ref_table_get(bctx, sc0) != 1u) {
        return false;
    }
    const int64_t n_elem = ggml_nelements(sc0);
    if (n_elem <= 0 || n_elem > (int64_t)UINT32_MAX) {
        return false;
    }
    float s0 = 1.0f, b0 = 0.0f;
    memcpy(&s0, (const char *)sc0->op_params + 0, sizeof(float));
    memcpy(&b0, (const char *)sc0->op_params + 4, sizeof(float));
    if (b0 != 0.0f) {
        return false;
    }

    const struct ggml_tensor * src_in = sc0->src[0];
    float in_scale  = s0;
    float out_scale = 1.0f;

    int skips[3];
    int n_sk = 0;
    const struct ggml_tensor * forb[3];
    int n_forb = 0;
    forb[n_forb++] = sc0;

    int cur_idx = i;
    const struct ggml_tensor * cur = sc0;
    int next_idx = find_compute_consumer(cgraph, cur_idx, n_nodes, 16, cur, false);
    if (next_idx < 0 || node_done[next_idx]) {
        return false;
    }
    const struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);

    /* Optional second SCALE before TANH (e.g. Muse-Glimmer f_logit_scale -> 1/cap) */
    if (nxt->op == GGML_OP_SCALE && nxt->src[0] == cur &&
        (nxt->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        nxt->type == GGML_TYPE_F32 && ggml_is_contiguous(nxt) &&
        ggml_nelements(nxt) == n_elem &&
        ref_table_get(bctx, nxt) == 1u) {
        float s1 = 1.0f, b1 = 0.0f;
        memcpy(&s1, (const char *)nxt->op_params + 0, sizeof(float));
        memcpy(&b1, (const char *)nxt->op_params + 4, sizeof(float));
        if (b1 != 0.0f) {
            return false;
        }
        in_scale *= s1;
        skips[n_sk++] = next_idx;
        forb[n_forb++] = nxt;
        cur_idx = next_idx;
        cur = nxt;
        next_idx = find_compute_consumer(cgraph, cur_idx, n_nodes, 16, cur, false);
        if (next_idx < 0 || node_done[next_idx]) {
            return false;
        }
        nxt = ggml_graph_node((struct ggml_cgraph *)cgraph, next_idx);
    }

    /* Required UNARY(TANH) */
    if (nxt->op != GGML_OP_UNARY || ggml_get_unary_op(nxt) != GGML_UNARY_OP_TANH ||
        nxt->src[0] != cur || nxt->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(nxt) || ggml_nelements(nxt) != n_elem) {
        return false;
    }

    int target_idx = next_idx;
    const struct ggml_tensor * dst_t = nxt;

    /* Optional trailing SCALE(cap) after TANH */
    if ((nxt->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, nxt) == 1u) {
        int s2_idx = find_compute_consumer(cgraph, next_idx, n_nodes, 16, nxt, false);
        if (s2_idx >= 0 && !node_done[s2_idx]) {
            const struct ggml_tensor * sc2 = ggml_graph_node((struct ggml_cgraph *)cgraph, s2_idx);
            if (sc2->op == GGML_OP_SCALE && sc2->src[0] == nxt &&
                sc2->type == GGML_TYPE_F32 && ggml_is_contiguous(sc2) &&
                ggml_nelements(sc2) == n_elem) {
                float s2 = 1.0f, b2 = 0.0f;
                memcpy(&s2, (const char *)sc2->op_params + 0, sizeof(float));
                memcpy(&b2, (const char *)sc2->op_params + 4, sizeof(float));
                if (b2 == 0.0f) {
                    out_scale = s2;
                    skips[n_sk++] = next_idx;
                    forb[n_forb++] = nxt;
                    target_idx = s2_idx;
                    dst_t = sc2;
                }
            }
        }
    }

    /* VA safety: src_in must not be modified between i and target_idx, and dst_t
     * must not be touched by unrelated intervening ops (in-place src_in == dst_t is safe!). */
    const struct ggml_tensor * ins[1] = { src_in };
    int in_rdy[1] = { i };
    if (!deferred_range_safe(cgraph, i, target_idx, skips, n_sk, ins, in_rdy, 1, forb, n_forb, dst_t, -1)) {
        return false;
    }

    for (int k = 0; k < n_sk; k++) {
        out_skip_idxs[k] = skips[k];
    }
    *out_n_skip = n_sk;
    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = target_idx;
    out_def->kind       = SPASM_DEF_LOGIT_SOFTCAP;
    out_def->t[0]       = src_in;
    out_def->f[0]       = in_scale;
    out_def->f[1]       = out_scale;
    return true;
}

/* Fused Pre-Sigmoid [+ selection bias] + Top-K + Renorm [+ w_scale] MoE router (up to 8 ops -> 1 dispatch).
 * Supports BFS-interleaved graphs (e.g. Inkling2 where MUL_MAT_ID(gate_up) runs between GET_ROWS and SUM_ROWS):
 * executes eagerly at SIGMOID node i and marks downstream router nodes in out_skip_idxs[] as node_done[]. */
static bool can_fuse_topk_moe_sigmoid(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * sig,
    const struct ggml_tensor ** out_logits,
    const struct ggml_tensor ** out_bias,
    struct ggml_tensor ** out_ids,
    struct ggml_tensor ** out_weights,
    uint32_t * out_n_used,
    uint32_t * out_flags,
    float * out_cmin,
    float * out_cmax,
    int out_skip_idxs[7],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "topk_moe_f32") || !node_done || !sig || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sig->type != GGML_TYPE_F32 ||
        ref_table_get(bctx, sig) != 2u) {
        return false;
    }
    const struct ggml_tensor * logits = sig->src[0];
    if (!logits || logits->type != GGML_TYPE_F32 ||
        logits->ne[0] <= 0 || logits->ne[0] > 512 ||
        logits->ne[1] <= 0 || logits->ne[1] > 65535 ||
        logits->ne[2] != 1 || logits->ne[3] != 1 ||
        logits->nb[0] != sizeof(float) || logits->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t n_exp = logits->ne[0];
    const int64_t n_tok = logits->ne[1];

    uint32_t flags = 16u; /* pre-sigmoid */
    const struct ggml_tensor * bias = NULL;
    const struct ggml_tensor * sel_src = sig;
    int skip[7];
    int n_skip = 0;
    const struct ggml_tensor * forb[6];
    int n_forb = 0;
    forb[n_forb++] = sig;

    int cur_idx = find_compute_consumer(cgraph, i, n_nodes, 32, sig, false);
    if (cur_idx < 0 || node_done[cur_idx]) return false;
    struct ggml_tensor * cur = ggml_graph_node((struct ggml_cgraph *)cgraph, cur_idx);
    if (cur->op == GGML_OP_ADD) {
        if ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, cur) != 1u ||
            cur->type != GGML_TYPE_F32) {
            return false;
        }
        const struct ggml_tensor * b_cand = NULL;
        if (cur->src[0] == sig && cur->src[1] && cur->src[1]->type == GGML_TYPE_F32 &&
            cur->src[1]->ne[0] == n_exp && cur->src[1]->ne[1] == 1 &&
            cur->src[1]->ne[2] == 1 && cur->src[1]->ne[3] == 1 &&
            cur->src[1]->nb[0] == sizeof(float)) {
            b_cand = cur->src[1];
        } else if (cur->src[1] == sig && cur->src[0] && cur->src[0]->type == GGML_TYPE_F32 &&
                   cur->src[0]->ne[0] == n_exp && cur->src[0]->ne[1] == 1 &&
                   cur->src[0]->ne[2] == 1 && cur->src[0]->ne[3] == 1 &&
                   cur->src[0]->nb[0] == sizeof(float)) {
            b_cand = cur->src[0];
        } else {
            return false;
        }
        bias = b_cand;
        sel_src = cur;
        flags |= 1u | 32u;
        skip[n_skip++] = cur_idx;
        forb[n_forb++] = cur;
        cur_idx = find_compute_consumer(cgraph, cur_idx, n_nodes, 32, sel_src, false);
        if (cur_idx < 0 || node_done[cur_idx]) return false;
        cur = ggml_graph_node((struct ggml_cgraph *)cgraph, cur_idx);
    }

    int as_idx = cur_idx;
    struct ggml_tensor * as = cur;
    if (as->op != GGML_OP_ARGSORT || as->src[0] != sel_src ||
        ((const int32_t *)as->op_params)[0] != (int32_t)GGML_SORT_ORDER_DESC ||
        as->type != GGML_TYPE_I32 ||
        as->ne[0] != n_exp || as->ne[1] != n_tok || as->ne[2] != 1 || as->ne[3] != 1 ||
        as->nb[0] != sizeof(int32_t) || as->nb[1] > (size_t)UINT32_MAX ||
        (as->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, as) != 1u) {
        return false;
    }
    skip[n_skip++] = as_idx;

    int gr_idx = find_compute_consumer(cgraph, as_idx, n_nodes, 32, sig, true);
    if (gr_idx < 0 || node_done[gr_idx]) return false;
    struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *)cgraph, gr_idx);
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, gr) != 1u) {
        return false;
    }
    const struct ggml_tensor * probs_3d = gr->src[0];
    const struct ggml_tensor * ids      = gr->src[1];
    if (!probs_3d || !ids ||
        !is_flat_zero_view_of(bctx, probs_3d, sig) ||
        probs_3d->ne[0] != 1 || probs_3d->ne[1] != n_exp || probs_3d->ne[2] != n_tok || probs_3d->ne[3] != 1 ||
        ids->view_src != as || ids->view_offs != 0u ||
        ids->type != GGML_TYPE_I32 ||
        ids->ne[0] <= 0 || ids->ne[0] > 32 || ids->ne[0] > n_exp ||
        ids->ne[1] != n_tok || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t) ||
        (n_tok > 1 && ids->nb[1] != as->nb[1])) {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    skip[n_skip++] = gr_idx;
    forb[n_forb++] = gr;

    int sr_idx = find_compute_consumer(cgraph, gr_idx, n_nodes, 64, gr, true);
    if (sr_idx < 0 || node_done[sr_idx]) return false;
    struct ggml_tensor * sr = ggml_graph_node((struct ggml_cgraph *)cgraph, sr_idx);
    if (sr->op != GGML_OP_SUM_ROWS || sr->type != GGML_TYPE_F32 ||
        (sr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, sr) != 1u) {
        return false;
    }
    const struct ggml_tensor * w2d = sr->src[0];
    if (!w2d || w2d->view_src != gr || w2d->view_offs != 0u ||
        w2d->type != GGML_TYPE_F32 || !ggml_is_contiguous(w2d) ||
        w2d->ne[0] != n_used || w2d->ne[1] != n_tok || w2d->ne[2] != 1 || w2d->ne[3] != 1 ||
        (w2d->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, w2d) != 2u) {
        return false;
    }
    skip[n_skip++] = sr_idx;
    forb[n_forb++] = sr;

    int cl_idx = find_compute_consumer(cgraph, sr_idx, n_nodes, 64, sr, false);
    if (cl_idx < 0 || node_done[cl_idx]) return false;
    struct ggml_tensor * cl = ggml_graph_node((struct ggml_cgraph *)cgraph, cl_idx);
    float cmin = 0.0f, cmax = 0.0f;
    if (cl->op == GGML_OP_CLAMP && cl->src[0] == sr && cl->type == GGML_TYPE_F32 &&
        (cl->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, cl) == 1u) {
        memcpy(&cmin, (const char *)cl->op_params + 0, sizeof(float));
        memcpy(&cmax, (const char *)cl->op_params + 4, sizeof(float));
        flags |= 8u;
    } else if (cl->op == GGML_OP_SCALE && cl->src[0] == sr && cl->type == GGML_TYPE_F32 &&
               (cl->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, cl) == 1u) {
        float sc_s = 0.0f, sc_b = 0.0f;
        memcpy(&sc_s, (const char *)cl->op_params + 0, sizeof(float));
        memcpy(&sc_b, (const char *)cl->op_params + 4, sizeof(float));
        if (sc_s != 1.0f) return false;
        cmin = sc_b;
        cmax = 1.0f;
        flags |= 128u;
    } else {
        return false;
    }
    skip[n_skip++] = cl_idx;
    forb[n_forb++] = cl;

    int dv_idx = find_compute_consumer(cgraph, cl_idx, n_nodes, 64, cl, false);
    if (dv_idx < 0 || node_done[dv_idx]) return false;
    struct ggml_tensor * dv = ggml_graph_node((struct ggml_cgraph *)cgraph, dv_idx);
    if (dv->op != GGML_OP_DIV || dv->src[0] != w2d || dv->src[1] != cl ||
        dv->type != GGML_TYPE_F32 ||
        dv->ne[0] != n_used || dv->ne[1] != n_tok || dv->ne[2] != 1 || dv->ne[3] != 1 ||
        dv->nb[0] != sizeof(float) || dv->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    skip[n_skip++] = dv_idx;

    struct ggml_tensor * w_out = dv;
    int last_idx = dv_idx;

    /* Optional trailing SCALE(reshape_3d(dv, 1, n_used, n_tok), w_scale, 0.0) */
    if ((dv->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, dv) == 1u &&
        ((flags & 128u) != 0u || isinf(cmax))) {
        int sc_idx = find_compute_consumer(cgraph, dv_idx, n_nodes, 64, dv, true);
        if (sc_idx >= 0 && !node_done[sc_idx]) {
            struct ggml_tensor * sc = ggml_graph_node((struct ggml_cgraph *)cgraph, sc_idx);
            if (sc->op == GGML_OP_SCALE && sc->type == GGML_TYPE_F32 &&
                sc->src[0] && (sc->src[0] == dv || (is_flat_zero_view_of(bctx, sc->src[0], dv) && ref_table_get(bctx, sc->src[0]) == 1u)) &&
                sc->nb[0] == sizeof(float) && ggml_is_contiguous(sc) &&
                ((sc->ne[0] == 1 && sc->ne[1] == n_used && sc->ne[2] == n_tok && sc->ne[3] == 1 && sc->nb[2] <= (size_t)UINT32_MAX) ||
                 (sc->ne[0] == n_used && sc->ne[1] == n_tok && sc->ne[2] == 1 && sc->ne[3] == 1 && sc->nb[1] <= (size_t)UINT32_MAX))) {
                float ws = 0.0f, wb = 0.0f;
                memcpy(&ws, (const char *)sc->op_params + 0, sizeof(float));
                memcpy(&wb, (const char *)sc->op_params + 4, sizeof(float));
                if (wb == 0.0f) {
                    forb[n_forb++] = dv;
                    w_out          = sc;
                    cmax           = ws;
                    flags         |= 64u;
                    last_idx       = sc_idx;
                    skip[n_skip++] = sc_idx;
                }
            }
        }
    }

    /* VA safety: executing eagerly at i writes BOTH as (ids) and w_out (weights) at i.
     * Verify no overlap between as/w_out/inputs and no non-skipped node in (i, last_idx)
     * writes to as/w_out, reads w_out (aliasing an earlier live tensor), or reads any skipped intermediate. */
    struct spasm_va_range r_l, r_b, r_ids, r_w;
    if (!tensor_va_range(as, &r_ids) || !tensor_va_range(w_out, &r_w) || va_overlaps(&r_ids, &r_w)) {
        return false;
    }
    if (tensor_va_range(logits, &r_l) && (va_overlaps(&r_ids, &r_l) || va_overlaps(&r_w, &r_l))) {
        return false;
    }
    if (bias && tensor_va_range(bias, &r_b) && (va_overlaps(&r_ids, &r_b) || va_overlaps(&r_w, &r_b))) {
        return false;
    }
    for (int j = i + 1; j < last_idx; j++) {
        if (idx_in_list(j, skip, n_skip)) continue;
        const struct ggml_tensor * nd = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (!is_compute_op_node(nd)) continue;
        struct spasm_va_range dr;
        if (tensor_va_range(nd, &dr) && (va_overlaps(&dr, &r_ids) || va_overlaps(&dr, &r_w))) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const struct ggml_tensor * src = nd->src[s];
            if (!src) continue;
            const struct ggml_tensor * base = unwrap_reshape(src);
            for (int f = 0; f < n_forb; f++) {
                if (src == forb[f] || base == forb[f]) return false;
            }
            struct spasm_va_range sr_rng;
            if (tensor_va_range(src, &sr_rng) && va_overlaps(&sr_rng, &r_w)) {
                return false;
            }
        }
    }

    *out_logits   = logits;
    *out_bias     = bias;
    *out_ids      = as;
    *out_weights  = w_out;
    *out_n_used   = (uint32_t)n_used;
    *out_flags    = flags;
    *out_cmin     = cmin;
    *out_cmax     = cmax;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip   = n_skip;
    return true;
}

/* Deferred SITU MoE activation fusion (9 ops -> 1 dispatch):
 *   dst = (beta * tanh(gate * inv_beta) * sigmoid(gate)) * ((lb != 0) ? (lb * tanh(up * inv_lb)) : up) */
static bool can_fuse_situ_def(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int i,
    int n_nodes,
    const uint8_t * node_done,
    const struct ggml_tensor * sc_g1,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[7],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "situ_f32") || !sc_g1 || sc_g1->op != GGML_OP_SCALE ||
        (sc_g1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sc_g1->type != GGML_TYPE_F32 || sc_g1->ne[3] != 1 ||
        sc_g1->ne[0] <= 0 || sc_g1->ne[1] <= 0 || sc_g1->ne[1] > 65535 ||
        sc_g1->ne[2] <= 0 || sc_g1->ne[2] > 65535 ||
        sc_g1->nb[0] != sizeof(float) || ref_table_get(bctx, sc_g1) != 1u) {
        return false;
    }
    float inv_beta = 0.0f, b0 = 0.0f;
    memcpy(&inv_beta, (const char *)sc_g1->op_params + 0, sizeof(float));
    memcpy(&b0,       (const char *)sc_g1->op_params + 4, sizeof(float));
    if (b0 != 0.0f) return false;
    const struct ggml_tensor * gate = sc_g1->src[0];
    if (!gate || gate->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, sc_g1) ||
        gate->nb[1] > (size_t)UINT32_MAX || gate->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int tg_idx = find_compute_consumer(cgraph, i, n_nodes, 24, sc_g1, false);
    if (tg_idx < 0 || node_done[tg_idx]) return false;
    const struct ggml_tensor * tg = ggml_graph_node((struct ggml_cgraph *)cgraph, tg_idx);
    if (tg->op != GGML_OP_UNARY || ggml_get_unary_op(tg) != GGML_UNARY_OP_TANH ||
        (tg->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || tg->src[0] != sc_g1 ||
        ref_table_get(bctx, tg) != 1u) {
        return false;
    }

    int sg2_idx = find_compute_consumer(cgraph, tg_idx, n_nodes, 24, tg, false);
    if (sg2_idx < 0 || node_done[sg2_idx]) return false;
    const struct ggml_tensor * sg2 = ggml_graph_node((struct ggml_cgraph *)cgraph, sg2_idx);
    if (sg2->op != GGML_OP_SCALE || (sg2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        sg2->src[0] != tg || ref_table_get(bctx, sg2) != 1u) {
        return false;
    }
    float beta = 0.0f, b1 = 0.0f;
    memcpy(&beta, (const char *)sg2->op_params + 0, sizeof(float));
    memcpy(&b1,   (const char *)sg2->op_params + 4, sizeof(float));
    if (b1 != 0.0f) return false;

    int mg_idx = find_compute_consumer(cgraph, sg2_idx, n_nodes, 24, sg2, false);
    if (mg_idx < 0 || node_done[mg_idx]) return false;
    const struct ggml_tensor * mg = ggml_graph_node((struct ggml_cgraph *)cgraph, mg_idx);
    if (mg->op != GGML_OP_MUL || (mg->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, mg) != 1u) {
        return false;
    }
    const struct ggml_tensor * sig_g = (mg->src[0] == sg2) ? mg->src[1] : mg->src[0];
    if (!sig_g || sig_g->op != GGML_OP_UNARY || ggml_get_unary_op(sig_g) != GGML_UNARY_OP_SIGMOID ||
        (sig_g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || sig_g->src[0] != gate ||
        ref_table_get(bctx, sig_g) != 1u) {
        return false;
    }
    int sig_idx = find_node_idx_in_range(cgraph, i + 1, mg_idx, sig_g);
    if (sig_idx < 0 || node_done[sig_idx]) return false;

    int dst_idx = find_compute_consumer(cgraph, mg_idx, n_nodes, 24, mg, false);
    if (dst_idx < 0 || node_done[dst_idx]) return false;
    const struct ggml_tensor * dst = ggml_graph_node((struct ggml_cgraph *)cgraph, dst_idx);
    if (dst->op != GGML_OP_MUL || dst->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(dst, gate) || dst->nb[0] != sizeof(float) ||
        dst->nb[1] > (size_t)UINT32_MAX || dst->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * rhs = (dst->src[0] == mg) ? dst->src[1] : dst->src[0];
    if (!rhs || rhs->type != GGML_TYPE_F32 || !ggml_are_same_shape(rhs, gate) ||
        rhs->nb[0] != sizeof(float) || rhs->nb[1] > (size_t)UINT32_MAX || rhs->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    int skip[7] = { tg_idx, sg2_idx, sig_idx, mg_idx, 0, 0, 0 };
    int n_skip = 4;
    const struct ggml_tensor * forb[8] = { sc_g1, tg, sg2, sig_g, mg, NULL, NULL, NULL };
    int n_forb = 5;

    const struct ggml_tensor * up = rhs;
    float inv_lb = 0.0f, lb = 0.0f;

    /* Check if rhs is SCALE(lb) <- TANH <- SCALE(inv_lb) <- up */
    if (rhs->op == GGML_OP_SCALE && (rhs->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, rhs) == 1u && rhs->src[0] &&
        rhs->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(rhs->src[0]) == GGML_UNARY_OP_TANH &&
        (rhs->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, rhs->src[0]) == 1u &&
        rhs->src[0]->src[0] && rhs->src[0]->src[0]->op == GGML_OP_SCALE &&
        (rhs->src[0]->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, rhs->src[0]->src[0]) == 1u) {
        const struct ggml_tensor * su2 = rhs;
        const struct ggml_tensor * tu  = rhs->src[0];
        const struct ggml_tensor * su1 = tu->src[0];
        const struct ggml_tensor * u0  = su1->src[0];
        float b2 = 0.0f, b3 = 0.0f;
        memcpy(&lb,     (const char *)su2->op_params + 0, sizeof(float));
        memcpy(&b2,     (const char *)su2->op_params + 4, sizeof(float));
        memcpy(&inv_lb, (const char *)su1->op_params + 0, sizeof(float));
        memcpy(&b3,     (const char *)su1->op_params + 4, sizeof(float));
        int su1_i = find_node_idx_in_range(cgraph, i + 1, dst_idx, su1);
        int tu_i  = find_node_idx_in_range(cgraph, i + 1, dst_idx, tu);
        int su2_i = find_node_idx_in_range(cgraph, i + 1, dst_idx, su2);
        if (b2 == 0.0f && b3 == 0.0f && lb != 0.0f && u0 && u0->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(u0, gate) && u0->nb[0] == sizeof(float) &&
            u0->nb[1] <= (size_t)UINT32_MAX && u0->nb[2] <= (size_t)UINT32_MAX &&
            su1_i >= 0 && tu_i >= 0 && su2_i >= 0 &&
            !node_done[su1_i] && !node_done[tu_i] && !node_done[su2_i]) {
            up = u0;
            skip[n_skip++] = su1_i;
            skip[n_skip++] = tu_i;
            skip[n_skip++] = su2_i;
            forb[n_forb++] = su1;
            forb[n_forb++] = tu;
            forb[n_forb++] = su2;
        } else {
            inv_lb = 0.0f; lb = 0.0f;
        }
    }

    const struct ggml_tensor * ins[2] = { gate, up };
    int in_rdy[2] = { i, i };
    if (!deferred_range_safe(cgraph, i, dst_idx, skip, n_skip, ins, in_rdy, 2, forb, n_forb, NULL, -1)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = dst_idx;
    out_def->kind       = SPASM_DEF_SITU;
    out_def->t[0]       = gate;
    out_def->t[1]       = up;
    out_def->f[0]       = inv_beta;
    out_def->f[1]       = beta;
    out_def->f[2]       = inv_lb;
    out_def->f[3]       = lb;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip = n_skip;
    return true;
}

/* Verify that skipping skip_idxs[0..n_skip-1] and executing a fused op at sink_idx
 * reading ins[0..n_ins-1] is data- and memory-safe across the entire graph interval. */
static bool sink_range_safe(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const int * skip_idxs,
    int n_skip,
    const struct ggml_tensor * const * ins,
    int n_ins,
    const struct ggml_tensor * const * forb,
    int n_forb
) {
    int min_idx = sink_idx;
    for (int k = 0; k < n_skip; k++) {
        int sidx = skip_idxs[k];
        if (sidx < 0 || sidx >= sink_idx || node_done[sidx] ||
            deferred_ink_map[sidx] != -1 || (qkv_plan_map && qkv_plan_map[sidx] >= 0)) {
            return false;
        }
        if (sidx < min_idx) {
            min_idx = sidx;
        }
    }

    int in_rdy[8];
    struct spasm_va_range r_in[8];
    bool has_r[8];
    if (n_ins > 8) return false;
    for (int k = 0; k < n_ins; k++) {
        const struct ggml_tensor * base_in = ins[k] ? unwrap_views(ins[k]) : NULL;
        in_rdy[k] = base_in ? ref_table_node_idx(bctx, base_in) : -1;
        if (in_rdy[k] >= 0 && idx_in_list(in_rdy[k], skip_idxs, n_skip)) {
            return false;
        }
        has_r[k] = ins[k] ? tensor_va_range(ins[k], &r_in[k]) : false;
    }

    for (int j = min_idx; j < sink_idx; j++) {
        if (node_done[j] || idx_in_list(j, skip_idxs, n_skip)) {
            continue;
        }
        const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (deferred_ink_map[j] >= 0) {
            const struct spasm_deferred_inkling * pd = &deferred_ink[deferred_ink_map[j]];
            for (int t = 0; t < 6; t++) {
                if (!pd->t[t]) continue;
                const struct ggml_tensor * u = unwrap_views(pd->t[t]);
                for (int f = 0; f < n_forb; f++) {
                    if (pd->t[t] == forb[f] || u == forb[f]) {
                        return false;
                    }
                }
            }
        } else if (!is_compute_op_node(mid)) {
            continue;
        } else {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (!mid->src[s]) continue;
                const struct ggml_tensor * u = unwrap_views(mid->src[s]);
                for (int f = 0; f < n_forb; f++) {
                    if (mid->src[s] == forb[f] || u == forb[f] || mid->src[s]->view_src == forb[f]) {
                        return false;
                    }
                }
            }
        }
        struct spasm_va_range r_mid;
        if (tensor_va_range(mid, &r_mid)) {
            for (int k = 0; k < n_ins; k++) {
                if (has_r[k] && j > in_rdy[k] && va_overlaps(&r_mid, &r_in[k])) {
                    return false;
                }
            }
        }
    }
    return true;
}

/* Sink-driven Inkling2 depth-attention mix() matcher (zero max_dist, order-independent):
 *   OUT_PROD(states, TRANSPOSE(SOFT_MAX(MUL_MAT(states, [REPEAT] queries)))) -> [D,Q,N] (#35255)
 *   or MUL_MAT(SOFT_MAX(MUL_MAT(states, [REPEAT] queries)), CONT(TRANSPOSE(states))) -> [Q,D,N] */
static bool match_inkling_mix_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * out,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[4],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "inkling_mix_f32") || !out || out->type != GGML_TYPE_F32 ||
        out->ne[3] != 1 || out->nb[0] != sizeof(float) ||
        out->nb[1] > (size_t)UINT32_MAX || out->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }

    bool layout_dqn = false;
    const struct ggml_tensor * probs    = NULL;
    const struct ggml_tensor * tp_probs = NULL;
    const struct ggml_tensor * cont     = NULL;
    const struct ggml_tensor * states   = NULL;

    if (out->op == GGML_OP_OUT_PROD) {
        states   = out->src[0];
        tp_probs = out->src[1];
        if (!states || !tp_probs || tp_probs->op != GGML_OP_TRANSPOSE ||
            tp_probs->view_offs != 0 || !tp_probs->view_src ||
            (tp_probs->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, tp_probs) != 1u) {
            return false;
        }
        probs = tp_probs->view_src;
        layout_dqn = true;
    } else if (out->op == GGML_OP_MUL_MAT) {
        probs = out->src[0];
        cont  = out->src[1];
        if (!probs || !cont || cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 ||
            (cont->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, cont) != 1u || !cont->src[0]) {
            return false;
        }
        const struct ggml_tensor * tr = cont->src[0];
        if (tr->op != GGML_OP_TRANSPOSE || !tr->view_src || tr->view_offs != 0) {
            return false;
        }
        states = tr->view_src;
        if (tr->ne[0] != states->ne[1] || tr->ne[1] != states->ne[0] ||
            tr->ne[2] != states->ne[2] || tr->ne[3] != 1) {
            return false;
        }
    } else {
        return false;
    }

    if (!probs || probs->op != GGML_OP_SOFT_MAX || probs->type != GGML_TYPE_F32 ||
        probs->src[1] != NULL || probs->src[2] != NULL ||
        (probs->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, probs) != 1u) {
        return false;
    }
    float sm_scale = 1.0f, max_bias = 0.0f;
    memcpy(&sm_scale, (const char *)probs->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const char *)probs->op_params + 4, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }

    const struct ggml_tensor * scores = probs->src[0];
    if (!scores || scores->op != GGML_OP_MUL_MAT || scores->type != GGML_TYPE_F32 ||
        scores->src[0] != states || scores->ne[3] != 1 ||
        (scores->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, scores) != 1u) {
        return false;
    }

    const struct ggml_tensor * repeat_n = NULL;
    const struct ggml_tensor * queries  = scores->src[1];
    if (queries && queries->op == GGML_OP_REPEAT &&
        queries->type == GGML_TYPE_F32 &&
        (queries->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, queries) == 1u &&
        queries->ne[3] == 1 && queries->src[0] &&
        queries->src[0]->type == GGML_TYPE_F32 &&
        queries->src[0]->ne[0] == queries->ne[0] &&
        queries->src[0]->ne[1] == queries->ne[1] &&
        queries->src[0]->ne[2] == 1 && queries->src[0]->ne[3] == 1 &&
        queries->src[0]->nb[0] == sizeof(float)) {
        repeat_n = queries;
        queries  = queries->src[0];
    } else if (queries && queries->op == GGML_OP_REPEAT &&
               queries->src[0] && queries->src[0]->op == GGML_OP_NONE &&
               queries->src[0]->type == GGML_TYPE_F32 &&
               queries->src[0]->ne[0] == queries->ne[0] &&
               queries->src[0]->ne[1] == queries->ne[1] &&
               queries->src[0]->ne[2] == 1 && queries->src[0]->ne[3] == 1 &&
               queries->src[0]->nb[0] == sizeof(float)) {
        queries = queries->src[0];
    }

    if (!states || !queries ||
        states->type != GGML_TYPE_F32 || queries->type != GGML_TYPE_F32 ||
        states->ne[3] != 1 || queries->ne[3] != 1 ||
        states->nb[0] != sizeof(float) || queries->nb[0] != sizeof(float) ||
        states->ne[0] != queries->ne[0] ||
        states->ne[0] < 1 || states->ne[0] > (int64_t)UINT32_MAX ||
        states->ne[1] < 1 || states->ne[1] > 32 ||
        queries->ne[1] < 1 || queries->ne[1] > 4 ||
        states->ne[2] < 1 || states->ne[2] > 65535 ||
        (queries->ne[2] != states->ne[2] && queries->ne[2] != 1) ||
        states->nb[1] > (size_t)UINT32_MAX || states->nb[2] > (size_t)UINT32_MAX ||
        queries->nb[1] > (size_t)UINT32_MAX || queries->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    if (layout_dqn) {
        if (out->ne[0] != states->ne[0] || out->ne[1] != queries->ne[1] || out->ne[2] != states->ne[2]) {
            return false;
        }
    } else {
        if (out->ne[0] != queries->ne[1] || out->ne[1] != states->ne[0] || out->ne[2] != states->ne[2]) {
            return false;
        }
    }

    int skip[4];
    int n_skip = 0;
    int scores_idx = ref_table_node_idx(bctx, scores);
    int probs_idx  = ref_table_node_idx(bctx, probs);
    if (scores_idx < 0 || probs_idx < 0) return false;
    skip[n_skip++] = scores_idx;
    skip[n_skip++] = probs_idx;
    if (repeat_n) {
        int r_idx = ref_table_node_idx(bctx, repeat_n);
        if (r_idx < 0) return false;
        skip[n_skip++] = r_idx;
    }
    if (cont) {
        int c_idx = ref_table_node_idx(bctx, cont);
        if (c_idx < 0) return false;
        skip[n_skip++] = c_idx;
    }

    bool use_tmp = false;
    struct spasm_va_range r_out, r_s, r_q;
    if (tensor_va_range(out, &r_out)) {
        if (tensor_va_range(queries, &r_q) && va_overlaps(&r_out, &r_q)) {
            if (!spasm_check_dst_alias(out, &queries, 1, &use_tmp)) {
                return false;
            }
        }
        if (!use_tmp && tensor_va_range(states, &r_s) && va_overlaps(&r_out, &r_s)) {
            const bool safe_inplace_1d =
                states->ne[2] == 1 && queries->ne[1] == 1 &&
                tensor_va(out) == tensor_va(states) &&
                (layout_dqn || out->nb[1] == sizeof(float));
            if (!safe_inplace_1d) {
                if (!spasm_check_dst_alias(out, &states, 1, &use_tmp)) {
                    return false;
                }
            }
        }
    }

    const struct ggml_tensor * ins[2] = { states, queries };
    const struct ggml_tensor * forb[5];
    int n_forb = 0;
    forb[n_forb++] = scores;
    forb[n_forb++] = probs;
    if (tp_probs) forb[n_forb++] = tp_probs;
    if (cont)     forb[n_forb++] = cont;
    if (repeat_n) forb[n_forb++] = repeat_n;
    if (!sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip, n_skip, ins, 2, forb, n_forb)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_MIX;
    out_def->t[0]       = states;
    out_def->t[1]       = queries;
    out_def->f[0]       = sm_scale;
    out_def->u0         = (use_tmp ? 1u : 0u) | (layout_dqn ? 2u : 0u);
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip = n_skip;
    return true;
}

/* Sink-driven Dense Fused gate + up + SwiGLU/GeGLU matcher (RDNA T16 decode & CPU VNNI any-N). */
static bool match_dense_gate_up_glu_t16_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * glu,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    const bool is_cpu = arch_is_portable(bctx->dev_ctx->arch);
    if (is_cpu) {
        const char * e = getenv("SPASM_FUSE_DENSE_GU");
        if (e && e[0] == '0') return false;
    }
    if (!glu || glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(glu) || glu->ne[2] != 1 || glu->ne[3] != 1 ||
        glu->nb[0] != sizeof(float) || glu->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    if (is_cpu) {
        /* Fuse dense gate+up+SwiGLU on CPU for decode (N < 8): saves 64 thread-pool barriers
         * and shares B in registers/L1D. For prefill (N >= 8), intermediate gate/up fits in L3
         * and sequential single-matrix DRAM streaming with q8_1_valid caching is faster. */
        if (glu->ne[1] < 1 || glu->ne[1] >= 8) return false;
        if (ggml_get_op_params_i32(glu, 1) != 0) return false; /* reject swapped GLU */
    } else {
        if (glu->ne[1] != 1) return false;
    }
    const enum ggml_glu_op gop = ggml_get_glu_op(glu);
    const uint32_t op_id = (gop == GGML_GLU_OP_GEGLU) ? 1u :
                           (gop == GGML_GLU_OP_SWIGLU) ? 2u : 0u;
    if (op_id == 0u || (is_cpu && op_id != 2u)) return false;
    const int64_t M = glu->ne[0];
    const int64_t N = glu->ne[1];
    if (is_cpu) {
        if (M < 1 || (uint64_t)M * 2u > (uint64_t)UINT32_MAX) return false;
    } else {
        if (M < 32 || (M % 32) != 0 || (uint64_t)M * 2u > (uint64_t)UINT32_MAX) return false;
    }

    const struct ggml_tensor * w_gate = NULL;
    const struct ggml_tensor * w_up   = NULL;
    const struct ggml_tensor * b      = NULL;
    bool merged = false;
    int skip[2];
    int n_skip = 0;
    const struct ggml_tensor * forb[4];
    int n_forb = 0;

    if (glu->src[0] && glu->src[1] &&
        glu->src[0]->op == GGML_OP_MUL_MAT && glu->src[1]->op == GGML_OP_MUL_MAT &&
        glu->src[0] != glu->src[1]) {
        const struct ggml_tensor * mg = glu->src[0];
        const struct ggml_tensor * mu = glu->src[1];
        if ((mg->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, mg) != 1u || ref_table_get(bctx, mu) != 1u ||
            mg->type != GGML_TYPE_F32 || mu->type != GGML_TYPE_F32 ||
            mg->src[1] != mu->src[1] || !ggml_are_same_shape(mg, glu) || !ggml_are_same_shape(mu, glu)) {
            return false;
        }
        w_gate = mg->src[0];
        w_up   = mu->src[0];
        b      = mg->src[1];
        if (!w_gate || !w_up || !b || w_gate->type != w_up->type ||
            w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != M || w_up->ne[1] != M ||
            w_gate->ne[2] != 1 || w_gate->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            w_gate->nb[1] != w_up->nb[1]) {
            return false;
        }
        int g_idx = ref_table_node_idx(bctx, mg);
        int u_idx = ref_table_node_idx(bctx, mu);
        if (g_idx < 0 || u_idx < 0) return false;
        skip[n_skip++] = g_idx;
        skip[n_skip++] = u_idx;
        forb[n_forb++] = mg;
        forb[n_forb++] = mu;
        merged = false;
    } else {
        const struct ggml_tensor * m0 = NULL;
        if (glu->src[1] == NULL && glu->src[0] && glu->src[0]->op == GGML_OP_MUL_MAT) {
            m0 = glu->src[0];
            if (ref_table_get(bctx, m0) != 1u) return false;
        } else if (glu->src[0] && glu->src[1] &&
                   glu->src[0]->op == GGML_OP_VIEW && glu->src[1]->op == GGML_OP_VIEW &&
                   glu->src[0]->view_src && glu->src[0]->view_src == glu->src[1]->view_src &&
                   glu->src[0]->view_src->op == GGML_OP_MUL_MAT) {
            const struct ggml_tensor * gs = glu->src[0];
            const struct ggml_tensor * us = glu->src[1];
            m0 = gs->view_src;
            if (gs->view_offs != 0u || us->view_offs != (size_t)M * sizeof(float) ||
                gs->ne[0] != M || us->ne[0] != M ||
                gs->ne[1] != N || us->ne[1] != N ||
                gs->ne[2] != 1 || us->ne[2] != 1 || gs->ne[3] != 1 || us->ne[3] != 1 ||
                gs->nb[0] != sizeof(float) || us->nb[0] != sizeof(float) ||
                gs->nb[1] != m0->nb[1] || us->nb[1] != m0->nb[1] ||
                ref_table_get(bctx, m0) != 2u ||
                ref_table_get(bctx, gs) != 1u || ref_table_get(bctx, us) != 1u) {
                return false;
            }
            forb[n_forb++] = gs;
            forb[n_forb++] = us;
        } else {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || m0->type != GGML_TYPE_F32 ||
            m0->ne[0] != 2 * M || m0->ne[1] != N || m0->ne[2] != 1 || m0->ne[3] != 1 ||
            !ggml_is_contiguous(m0)) {
            return false;
        }
        int m0_idx = ref_table_node_idx(bctx, m0);
        if (m0_idx < 0) return false;
        w_gate = m0->src[0];
        w_up   = m0->src[0];
        b      = m0->src[1];
        if (!w_gate || w_gate->ne[1] != 2 * M) return false;
        skip[n_skip++] = m0_idx;
        forb[n_forb++] = m0;
        merged = true;
    }

    if (!w_gate || !b || b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float) ||
        w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
        b->ne[1] != N || b->ne[2] != 1 || b->ne[3] != 1 ||
        b->nb[1] > (size_t)UINT32_MAX || w_gate->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t K = w_gate->ne[0];
    if (is_cpu) {
        const uint64_t base_g = tensor_va(w_gate);
        const uint64_t base_u = merged ? (base_g + (uint64_t)M * (uint64_t)w_gate->nb[1]) : tensor_va(w_up);
        const bool rep_g = spasm_repack_lookup_cpu(bctx->dev_ctx, base_g, w_gate->type, K, M, w_gate->nb[1]);
        const bool rep_u = spasm_repack_lookup_cpu(bctx->dev_ctx, base_u, w_up->type,   K, M, w_up->nb[1]);
        if (rep_g != rep_u) return false;
        bool ok_type = false;
        if ((K >= 256) && (K & 255) == 0) {
            if (rep_g) {
                switch (w_gate->type) {
                    case GGML_TYPE_Q4_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q5_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q6_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_IQ4_XS: ok_type = SPASM_KD(bctx, "mm_q8_k_repack", "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    default: break;
                }
            } else {
                switch (w_gate->type) {
                    case GGML_TYPE_Q2_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q2_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q3_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q3_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q4_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q4_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q5_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q5_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_Q6_K:   ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=q6_k,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    case GGML_TYPE_IQ4_XS: ok_type = SPASM_KD(bctx, "mm_q8_k_vnni", "QUANT=iq4_xs,IS_TILED=0,IS_SWIGLU=1") != NULL; break;
                    default: break;
                }
            }
        }
        if (!ok_type && !rep_g && w_gate->type == GGML_TYPE_Q8_0 && (K >= 32) && (K & 31) == 0) {
            ok_type = SPASM_KD(bctx, "mm_q8_1_vnni", "IS_TILED=0,IS_SWIGLU=1") != NULL;
        }
        if (!ok_type) return false;
    } else {
        const bool ok_type =
            (w_gate->type == GGML_TYPE_Q4_K   && SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=q4_k") != NULL) ||
            (w_gate->type == GGML_TYPE_Q5_K   && SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=q5_k") != NULL) ||
            (w_gate->type == GGML_TYPE_IQ4_XS && SPASM_KD(bctx, "mm_gate_up_glu_t16_w64_k256", "MC_QUANT=iq4_xs") != NULL);
        if (!ok_type) return false;
        if (K < 256 || (K % 256) != 0) return false;

        if (merged) {
            if (!spasm_repack_lookup_t16(bctx->dev_ctx, tensor_va(w_gate), w_gate->type, K, 2 * M, w_gate->nb[1])) {
                return false;
            }
        } else {
            if (!spasm_repack_lookup_t16(bctx->dev_ctx, tensor_va(w_gate), w_gate->type, K, M, w_gate->nb[1]) ||
                !spasm_repack_lookup_t16(bctx->dev_ctx, tensor_va(w_up),   w_up->type,   K, M, w_up->nb[1])) {
                return false;
            }
        }
    }

    /* b is quantized into q8_1_scratch before dst is written, so glu aliasing b is safe;
     * only reject overlap with weight tensors. */
    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(glu, &r_d)) {
        if ((tensor_va_range(w_gate, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(w_up, &r_s)   && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }

    const struct ggml_tensor * ins[3] = { w_gate, w_up, b };
    if (!sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip, n_skip, ins, 3, forb, n_forb)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_DENSE_GU_GLU;
    out_def->t[0]       = w_gate;
    out_def->t[1]       = w_up;
    out_def->t[2]       = b;
    out_def->u0         = op_id;
    out_def->u1         = merged ? 1u : 0u;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip = n_skip;
    return true;
}

/* Sink-driven MoE Fused gate + up + SwiGLU matcher (zero max_dist, order-independent). */
static bool match_mmid_gate_up_swiglu_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    int n_nodes,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * glu,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    static int env_fuse_moe_gu = -1;
    if (env_fuse_moe_gu < 0) {
        const char * e = getenv("SPASM_FUSE_MOE_GU");
        env_fuse_moe_gu = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    if (!env_fuse_moe_gu || !glu || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->type != GGML_TYPE_F32 || glu->ne[3] != 1 ||
        glu->nb[0] != sizeof(float) ||
        glu->nb[1] > (size_t)UINT32_MAX || glu->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t M = glu->ne[0];
    if (M <= 0 || (uint64_t)M * 64u > (uint64_t)UINT32_MAX) return false;

    const struct ggml_tensor * w_gate = NULL;
    const struct ggml_tensor * w_up   = NULL;
    const struct ggml_tensor * b      = NULL;
    const struct ggml_tensor * ids    = NULL;
    bool merged = false;
    int skip[2];
    int n_skip = 0;
    const struct ggml_tensor * forb[4];
    int n_forb = 0;

    if (glu->src[0] && glu->src[1] &&
        glu->src[0]->op == GGML_OP_MUL_MAT_ID && glu->src[1]->op == GGML_OP_MUL_MAT_ID &&
        glu->src[0] != glu->src[1]) {
        const struct ggml_tensor * mg = glu->src[0];
        const struct ggml_tensor * mu = glu->src[1];
        if ((mg->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mu->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, mg) != 1u || ref_table_get(bctx, mu) != 1u ||
            mg->type != GGML_TYPE_F32 || mu->type != GGML_TYPE_F32 ||
            mg->src[3] != NULL || mu->src[3] != NULL ||
            mg->src[1] != mu->src[1] || mg->src[2] != mu->src[2] ||
            !ggml_are_same_shape(mg, glu) || !ggml_are_same_shape(mu, glu)) {
            return false;
        }
        w_gate = mg->src[0];
        w_up   = mu->src[0];
        b      = mg->src[1];
        ids    = mg->src[2];
        if (!w_gate || !w_up || w_gate->type != w_up->type ||
            w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1] || w_gate->ne[2] != w_up->ne[2] ||
            w_up->nb[1] > (size_t)UINT32_MAX || w_up->nb[2] > (size_t)UINT32_MAX) {
            return false;
        }
        int g_idx = ref_table_node_idx(bctx, mg);
        int u_idx = ref_table_node_idx(bctx, mu);
        if (g_idx < 0 || u_idx < 0) return false;
        skip[n_skip++] = g_idx;
        skip[n_skip++] = u_idx;
        forb[n_forb++] = mg;
        forb[n_forb++] = mu;
        merged = false;
    } else {
        const struct ggml_tensor * m0 = NULL;
        if (glu->src[1] == NULL && glu->src[0] && glu->src[0]->op == GGML_OP_MUL_MAT_ID) {
            m0 = glu->src[0];
            if (ref_table_get(bctx, m0) != 1u) return false;
        } else if (glu->src[0] && glu->src[1] &&
                   glu->src[0]->op == GGML_OP_VIEW && glu->src[1]->op == GGML_OP_VIEW &&
                   glu->src[0]->view_src && glu->src[0]->view_src == glu->src[1]->view_src &&
                   glu->src[0]->view_src->op == GGML_OP_MUL_MAT_ID) {
            const struct ggml_tensor * gs = glu->src[0];
            const struct ggml_tensor * us = glu->src[1];
            m0 = gs->view_src;
            if (gs->view_offs != 0u || us->view_offs != (size_t)M * sizeof(float) ||
                gs->ne[0] != M || us->ne[0] != M ||
                gs->ne[1] != m0->ne[1] || us->ne[1] != m0->ne[1] ||
                gs->ne[2] != m0->ne[2] || us->ne[2] != m0->ne[2] ||
                gs->nb[1] != m0->nb[1] || us->nb[1] != m0->nb[1] ||
                gs->nb[2] != m0->nb[2] || us->nb[2] != m0->nb[2] ||
                ref_table_get(bctx, m0) != 2u ||
                ref_table_get(bctx, gs) != 1u || ref_table_get(bctx, us) != 1u) {
                return false;
            }
            forb[n_forb++] = gs;
            forb[n_forb++] = us;
        } else {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || m0->type != GGML_TYPE_F32 ||
            m0->src[3] != NULL || m0->ne[0] != 2 * M ||
            glu->ne[1] != m0->ne[1] || glu->ne[2] != m0->ne[2] || !ggml_is_contiguous(m0)) {
            return false;
        }
        int m0_idx = ref_table_node_idx(bctx, m0);
        if (m0_idx < 0) return false;
        w_gate = m0->src[0];
        w_up   = m0->src[0];
        b      = m0->src[1];
        ids    = m0->src[2];
        skip[n_skip++] = m0_idx;
        forb[n_forb++] = m0;
        merged = true;
    }

    if (!w_gate || !b || !ids || b->type != GGML_TYPE_F32 || b->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t K      = w_gate->ne[0];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const bool is_cpu    = arch_is_portable(bctx->dev_ctx->arch);
    if (is_cpu) {
        const bool ok_q8k = ((K & 255) == 0) && (
            w_gate->type == GGML_TYPE_Q2_K || w_gate->type == GGML_TYPE_Q3_K ||
            w_gate->type == GGML_TYPE_Q4_K || w_gate->type == GGML_TYPE_Q5_K ||
            w_gate->type == GGML_TYPE_Q6_K || w_gate->type == GGML_TYPE_IQ4_XS);
        const bool ok_q81 = ((K & 31) == 0) && (
            w_gate->type == GGML_TYPE_Q8_0 || w_gate->type == GGML_TYPE_IQ4_NL ||
            w_gate->type == GGML_TYPE_Q4_0 || w_gate->type == GGML_TYPE_Q4_1 ||
            w_gate->type == GGML_TYPE_Q5_0 || w_gate->type == GGML_TYPE_Q5_1 ||
            w_gate->type == GGML_TYPE_MXFP4 ||
            (w_gate->type == GGML_TYPE_NVFP4 && (K & 63) == 0));
        if ((!ok_q8k && !ok_q81) ||
            w_gate->ne[2] < 1 || w_gate->ne[2] > 4096 ||
            n_used <= 0 || n_tok <= 0 || n_tok > 65535 ||
            (glu->nb[1] & 3u) != 0u || (glu->nb[2] & 3u) != 0u ||
            w_gate->nb[1] != w_up->nb[1] || w_gate->nb[2] != w_up->nb[2] ||
            w_gate->nb[1] > (size_t)UINT32_MAX || w_gate->nb[2] > (size_t)UINT32_MAX ||
            b->nb[1] > (size_t)UINT32_MAX || b->nb[2] > (size_t)UINT32_MAX ||
            ids->nb[0] > (size_t)UINT32_MAX || ids->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
    } else {
        const bool ok_type =
            (w_gate->type == GGML_TYPE_Q4_K   && SPASM_KD(bctx, "mmi_q4_k_w64", "IS_SWIGLU=1") != NULL) ||
            (w_gate->type == GGML_TYPE_Q5_K   && SPASM_KD(bctx, "mmi_q5_k_w64", "IS_SWIGLU=1") != NULL) ||
            (w_gate->type == GGML_TYPE_IQ4_XS && SPASM_KD(bctx, "mmi_iq4_xs_w64", "IS_SWIGLU=1") != NULL);
        if (!ok_type) return false;
        const int64_t max_ntok = (w_gate->type == GGML_TYPE_IQ4_XS) ? 3 : 1;
        if (K < 256 || (K % 256) != 0 || n_used <= 0 || n_tok <= 0 || n_tok > max_ntok ||
            w_gate->nb[1] > (size_t)UINT32_MAX || w_gate->nb[2] > (size_t)UINT32_MAX ||
            b->nb[1] > (size_t)UINT32_MAX || b->nb[2] > (size_t)UINT32_MAX ||
            ids->nb[0] > (size_t)UINT32_MAX || ids->nb[1] > (size_t)UINT32_MAX) {
            return false;
        }
    }

    /* b is quantized into q8_1_scratch first; reject overlap only with weights or ids. */
    struct spasm_va_range r_d, r_s;
    if (tensor_va_range(glu, &r_d)) {
        if ((tensor_va_range(w_gate, &r_s) && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(w_up, &r_s)   && va_overlaps(&r_d, &r_s)) ||
            (tensor_va_range(ids, &r_s)    && va_overlaps(&r_d, &r_s))) {
            return false;
        }
    }

    const struct ggml_tensor * ins[4] = { w_gate, w_up, b, ids };
    if (!sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip, n_skip, ins, 4, forb, n_forb)) {
        return false;
    }

    if (!is_cpu) {
        int cons_idx = find_compute_consumer(cgraph, sink_idx, n_nodes, 32, glu, true);
        if (cons_idx >= 0) {
            const struct ggml_tensor * cons = ggml_graph_node((struct ggml_cgraph *)cgraph, cons_idx);
            if (cons->op == GGML_OP_MUL_MAT_ID && cons->src[0] && cons->src[1] && cons->src[2] &&
                (cons->src[1] == glu || cons->src[1]->view_src == glu)) {
                if (select_mmid_f32_decode_kernel(bctx, cons->src[0], cons->src[1], cons->src[2], cons) == NULL) {
                    return false;
                }
            }
        }
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_MMID_GU_SWIGLU;
    out_def->t[0]       = w_gate;
    out_def->t[1]       = w_up;
    out_def->t[2]       = b;
    out_def->t[3]       = ids;
    out_def->u0         = merged ? 1u : 0u;
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip = n_skip;
    return true;
}

/* Sink-driven Inkling2 control() down-projection matcher (zero max_dist):
 *   MUL_MAT(W_down[2D, R], RESHAPE(RMS_NORM(CONCAT(cur, msg, dim=1)))) */
static bool match_inkling_ctrl_down_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * mm,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "inkling_ctrl_down_f32") || !mm || mm->op != GGML_OP_MUL_MAT ||
        mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        mm->ne[2] != 1 || mm->ne[3] != 1 || mm->ne[1] <= 0 || mm->ne[1] > 8 ||
        mm->ne[0] <= 0 || mm->ne[0] > 256 || mm->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * w = mm->src[0];
    const struct ggml_tensor * x = mm->src[1];
    if (!w || !x || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[1] != mm->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[1] > (size_t)UINT32_MAX ||
        x->ne[0] != w->ne[0] || x->ne[1] != mm->ne[1] || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const struct ggml_tensor * rms = unwrap_reshape(x);
    if (!rms || rms->op != GGML_OP_RMS_NORM ||
        (rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
        ref_table_get(bctx, rms) != 1u ||
        (x != rms && ref_table_get(bctx, x) != 1u)) {
        return false;
    }
    const struct ggml_tensor * cat = rms->src[0];
    if (!cat || cat->op != GGML_OP_CONCAT ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
        cat->ne[1] != 2 || cat->ne[2] != mm->ne[1] || cat->ne[3] != 1 ||
        (cat->ne[0] & 3) != 0 || cat->ne[0] <= 0 || cat->ne[0] > 65536 ||
        w->ne[0] != 2 * cat->ne[0] ||
        ref_table_get(bctx, cat) != 1u) {
        return false;
    }
    int32_t dim = 0;
    memcpy(&dim, cat->op_params, sizeof(int32_t));
    if (dim != 1) return false;
    const struct ggml_tensor * cur = cat->src[0];
    const struct ggml_tensor * msg = cat->src[1];
    if (!cur || !msg || cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 ||
        cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) ||
        cur->ne[0] != cat->ne[0] || cur->ne[1] != 1 || cur->ne[2] != cat->ne[2] || cur->ne[3] != 1 ||
        msg->ne[0] != cat->ne[0] || msg->ne[1] != 1 || msg->ne[2] != cat->ne[2] || msg->ne[3] != 1 ||
        cur->nb[2] > (size_t)UINT32_MAX || msg->nb[2] > (size_t)UINT32_MAX) {
        return false;
    }
    /* Leave legacy pre-#35255 strided CONT(VIEW) graphs to can_fuse_inkling_ctrl_cont_def so CONT folds too. */
    const struct ggml_tensor * dummy_v = NULL;
    if (is_strided_col_cont_view(bctx, unwrap_reshape(cur), &dummy_v) ||
        is_strided_col_cont_view(bctx, unwrap_reshape(msg), &dummy_v)) {
        return false;
    }

    int cat_idx = ref_table_node_idx(bctx, cat);
    int rms_idx = ref_table_node_idx(bctx, rms);
    if (cat_idx < 0 || rms_idx < 0) return false;
    float eps = 1e-6f;
    memcpy(&eps, rms->op_params, sizeof(float));

    int skip[2] = { cat_idx, rms_idx };
    const struct ggml_tensor * ins[3] = { cur, msg, w };
    const struct ggml_tensor * forb[3] = { cat, rms, x };
    if (!sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip, 2, ins, 3, forb, 3)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_CTRL_DOWN;
    out_def->t[0]       = cur;
    out_def->t[1]       = msg;
    out_def->t[2]       = w;
    out_def->f[0]       = eps;
    out_skip_idxs[0]    = cat_idx;
    out_skip_idxs[1]    = rms_idx;
    *out_n_skip         = 2;
    return true;
}

/* Unified sink-driven Inkling2 control() up-projection + gate tail matcher (zero max_dist, order-independent):
 *   ADD(SUB(cur, MUL(TANH(f_raw), cur)), MUL(TANH(g_raw), msg))
 * Upgrades to SPASM_DEF_CTRL_APPLY when f_raw/g_raw are R=64, N<=8 MUL_MATs sharing gate;
 * otherwise emits SPASM_DEF_CTRL (2D row-strided cur/msg, any N <= 65535). */
static bool match_inkling_ctrl_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * add_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[7],
    int * out_n_skip
) {
    if (!add_n || add_n->op != GGML_OP_ADD || add_n->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(add_n) || add_n->ne[2] != 1 || add_n->ne[3] != 1 ||
        add_n->ne[0] <= 0 || add_n->ne[0] > (int64_t)UINT32_MAX ||
        add_n->ne[1] <= 0 || add_n->ne[1] > 65535 ||
        add_n->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * sub_c = NULL, * mul_gm = NULL;
    if (add_n->src[0] && add_n->src[0]->op == GGML_OP_SUB &&
        add_n->src[1] && add_n->src[1]->op == GGML_OP_MUL) {
        sub_c = add_n->src[0]; mul_gm = add_n->src[1];
    } else if (add_n->src[1] && add_n->src[1]->op == GGML_OP_SUB &&
               add_n->src[0] && add_n->src[0]->op == GGML_OP_MUL) {
        sub_c = add_n->src[1]; mul_gm = add_n->src[0];
    } else {
        return false;
    }
    if ((sub_c->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mul_gm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, sub_c) != 1u || ref_table_get(bctx, mul_gm) != 1u ||
        sub_c->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub_c) || !ggml_are_same_shape(sub_c, add_n) ||
        mul_gm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_gm) || !ggml_are_same_shape(mul_gm, add_n)) {
        return false;
    }

    const struct ggml_tensor * cur    = sub_c->src[0];
    const struct ggml_tensor * mul_fc = sub_c->src[1];
    if (!cur || !mul_fc || mul_fc->op != GGML_OP_MUL ||
        (mul_fc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mul_fc) != 1u ||
        mul_fc->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_fc) || !ggml_are_same_shape(mul_fc, add_n) ||
        cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) ||
        cur->nb[1] > (size_t)UINT32_MAX || !ggml_are_same_shape(cur, add_n)) {
        return false;
    }
    const struct ggml_tensor * tanh_f = (mul_fc->src[0] == cur) ? mul_fc->src[1] :
                                        (mul_fc->src[1] == cur) ? mul_fc->src[0] : NULL;
    if (!tanh_f || tanh_f->op != GGML_OP_UNARY || ggml_get_unary_op(tanh_f) != GGML_UNARY_OP_TANH ||
        (tanh_f->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, tanh_f) != 1u ||
        tanh_f->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh_f) || !ggml_are_same_shape(tanh_f, add_n)) {
        return false;
    }

    const struct ggml_tensor * tanh_g = NULL, * msg = NULL;
    if (mul_gm->src[0] && mul_gm->src[0]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(mul_gm->src[0]) == GGML_UNARY_OP_TANH) {
        tanh_g = mul_gm->src[0]; msg = mul_gm->src[1];
    } else if (mul_gm->src[1] && mul_gm->src[1]->op == GGML_OP_UNARY &&
               ggml_get_unary_op(mul_gm->src[1]) == GGML_UNARY_OP_TANH) {
        tanh_g = mul_gm->src[1]; msg = mul_gm->src[0];
    } else {
        return false;
    }
    if (!tanh_g || !msg || (tanh_g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, tanh_g) != 1u ||
        tanh_g->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh_g) || !ggml_are_same_shape(tanh_g, add_n) ||
        msg->type != GGML_TYPE_F32 || msg->nb[0] != sizeof(float) ||
        msg->nb[1] > (size_t)UINT32_MAX || !ggml_are_same_shape(msg, add_n)) {
        return false;
    }

    const struct ggml_tensor * f_raw = tanh_f->src[0];
    const struct ggml_tensor * g_raw = tanh_g->src[0];
    if (!f_raw || !g_raw ||
        f_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(f_raw) || !ggml_are_same_shape(f_raw, add_n) ||
        g_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(g_raw) || !ggml_are_same_shape(g_raw, add_n)) {
        return false;
    }

    int tanh_f_idx = ref_table_node_idx(bctx, tanh_f);
    int mul_fc_idx = ref_table_node_idx(bctx, mul_fc);
    int sub_idx    = ref_table_node_idx(bctx, sub_c);
    int tanh_g_idx = ref_table_node_idx(bctx, tanh_g);
    int mul_gm_idx = ref_table_node_idx(bctx, mul_gm);
    if (tanh_f_idx < 0 || mul_fc_idx < 0 || sub_idx < 0 || tanh_g_idx < 0 || mul_gm_idx < 0) {
        return false;
    }

    const int64_t D = add_n->ne[0];
    const int64_t N = add_n->ne[1];

    /* Try fused up-projection + gate apply (SPASM_DEF_CTRL_APPLY: R=64, N<=8) first */
    if (SPASM_K(bctx, "inkling_ctrl_apply_f32") && D <= 65536 && N <= 8 &&
        f_raw->op == GGML_OP_MUL_MAT && g_raw->op == GGML_OP_MUL_MAT && f_raw != g_raw &&
        (f_raw->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (g_raw->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, f_raw) == 1u && ref_table_get(bctx, g_raw) == 1u &&
        f_raw->src[1] && f_raw->src[1] == g_raw->src[1]) {
        const struct ggml_tensor * gate     = f_raw->src[1];
        const struct ggml_tensor * w_forget = f_raw->src[0];
        const struct ggml_tensor * w_gain   = g_raw->src[0];
        const struct ggml_tensor * dummy_v  = NULL;
        const bool is_legacy_cont =
            is_strided_col_cont_view(bctx, unwrap_reshape(cur), &dummy_v) ||
            is_strided_col_cont_view(bctx, unwrap_reshape(msg), &dummy_v);
        if (is_legacy_cont) {
            return false;
        }
        if (gate && w_forget && w_gain &&
            gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) &&
            gate->ne[0] == 64 && gate->ne[1] == N && gate->ne[2] == 1 && gate->ne[3] == 1 &&
            w_forget->type == GGML_TYPE_F32 && ggml_is_contiguous(w_forget) &&
            w_forget->ne[0] == 64 && w_forget->ne[1] == D && w_forget->ne[2] == 1 && w_forget->ne[3] == 1 &&
            w_gain->type == GGML_TYPE_F32 && ggml_is_contiguous(w_gain) &&
            w_gain->ne[0] == 64 && w_gain->ne[1] == D && w_gain->ne[2] == 1 && w_gain->ne[3] == 1) {
            int mf_idx = ref_table_node_idx(bctx, f_raw);
            int mg_idx = ref_table_node_idx(bctx, g_raw);
            if (mf_idx >= 0 && mg_idx >= 0) {
                int skip7[7] = { mf_idx, mg_idx, tanh_f_idx, mul_fc_idx, sub_idx, tanh_g_idx, mul_gm_idx };
                const struct ggml_tensor * ins5[5]  = { cur, msg, gate, w_gain, w_forget };
                const struct ggml_tensor * forb7[7] = { f_raw, g_raw, tanh_f, mul_fc, sub_c, tanh_g, mul_gm };
                bool use_tmp = false;
                if (spasm_check_dst_alias_ex(add_n, ins5, 5, 2, &use_tmp) &&
                    sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                                    qkv_plan_map, skip7, 7, ins5, 5, forb7, 7)) {
                    memset(out_def, 0, sizeof(*out_def));
                    out_def->target_idx = sink_idx;
                    out_def->kind       = SPASM_DEF_CTRL_APPLY;
                    out_def->t[0]       = cur;
                    out_def->t[1]       = msg;
                    out_def->t[2]       = gate;
                    out_def->t[3]       = w_gain;
                    out_def->t[4]       = w_forget;
                    out_def->u0         = use_tmp ? 1u : 0u;
                    for (int k = 0; k < 7; k++) out_skip_idxs[k] = skip7[k];
                    *out_n_skip = 7;
                    return true;
                }
            }
        }
    }

    if (!SPASM_K(bctx, "inkling_ctrl_f32")) return false;
    int skip5[5] = { tanh_f_idx, mul_fc_idx, sub_idx, tanh_g_idx, mul_gm_idx };
    const struct ggml_tensor * ins4[4]  = { cur, msg, f_raw, g_raw };
    const struct ggml_tensor * forb5[5] = { tanh_f, mul_fc, sub_c, tanh_g, mul_gm };
    bool use_tmp = false;
    if (!spasm_check_dst_alias_ex(add_n, ins4, 4, 4, &use_tmp) ||
        !sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip5, 5, ins4, 4, forb5, 5)) {
        return false;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_CTRL;
    out_def->t[0]       = cur;
    out_def->t[1]       = msg;
    out_def->t[2]       = f_raw;
    out_def->t[3]       = g_raw;
    out_def->u0         = use_tmp ? 1u : 0u;
    for (int k = 0; k < 5; k++) out_skip_idxs[k] = skip5[k];
    *out_n_skip = 5;
    return true;
}

/* Sink-driven Shared-Expert Gate + Apply + Residual Add matcher (zero max_dist, order-independent):
 *   ADD(moe, MUL(SIGMOID(MUL_MAT(w_gate[D, 1], cur[D, N])), shexp[D, N])) */
static bool match_shared_expert_gate_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * add_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[3],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "shared_expert_gate_f32") || !add_n || add_n->op != GGML_OP_ADD ||
        add_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_n) ||
        add_n->ne[0] <= 0 || (add_n->ne[0] & 3) != 0 ||
        add_n->ne[1] <= 0 || add_n->ne[1] > 65535 ||
        add_n->ne[2] != 1 || add_n->ne[3] != 1 ||
        add_n->nb[1] > (size_t)UINT32_MAX) {
        return false;
    }
    const int64_t D = add_n->ne[0];
    const int64_t N = add_n->ne[1];

    for (int side = 0; side < 2; side++) {
        const struct ggml_tensor * mul_n = add_n->src[side];
        const struct ggml_tensor * moe   = add_n->src[1 - side];
        if (!mul_n || !moe || mul_n->op != GGML_OP_MUL ||
            (mul_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mul_n) != 1u ||
            mul_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_n) || !ggml_are_same_shape(mul_n, add_n) ||
            moe->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe) || !ggml_are_same_shape(moe, add_n) ||
            moe->nb[1] > (size_t)UINT32_MAX) {
            continue;
        }
        const struct ggml_tensor * sig = NULL, * shexp = NULL;
        if (mul_n->src[0] && mul_n->src[0]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(mul_n->src[0]) == GGML_UNARY_OP_SIGMOID) {
            sig = mul_n->src[0]; shexp = mul_n->src[1];
        } else if (mul_n->src[1] && mul_n->src[1]->op == GGML_OP_UNARY &&
                   ggml_get_unary_op(mul_n->src[1]) == GGML_UNARY_OP_SIGMOID) {
            sig = mul_n->src[1]; shexp = mul_n->src[0];
        } else {
            continue;
        }
        if (!sig || !shexp || (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ref_table_get(bctx, sig) != 1u || sig->type != GGML_TYPE_F32 ||
            shexp->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp) ||
            !ggml_are_same_shape(shexp, add_n) || shexp->nb[1] > (size_t)UINT32_MAX) {
            continue;
        }
        const struct ggml_tensor * mm = sig->src[0];
        if (!mm || mm->op != GGML_OP_MUL_MAT ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mm) != 1u ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            mm->ne[0] != 1 || mm->ne[1] != N || mm->ne[2] != 1 || mm->ne[3] != 1) {
            continue;
        }
        const struct ggml_tensor * w   = mm->src[0];
        const struct ggml_tensor * cur = mm->src[1];
        if (!w || !cur || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != D || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
            cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) ||
            !ggml_are_same_shape(cur, add_n) || cur->nb[1] > (size_t)UINT32_MAX) {
            continue;
        }
        int mm_idx  = ref_table_node_idx(bctx, mm);
        int sig_idx = ref_table_node_idx(bctx, sig);
        int mul_idx = ref_table_node_idx(bctx, mul_n);
        if (mm_idx < 0 || sig_idx < 0 || mul_idx < 0) continue;

        int skip3[3] = { mm_idx, sig_idx, mul_idx };
        const struct ggml_tensor * ins4[4]  = { shexp, moe, cur, w };
        const struct ggml_tensor * forb3[3] = { mm, sig, mul_n };
        bool use_tmp = false;
        if (!spasm_check_dst_alias_ex(add_n, ins4, 4, 2, &use_tmp) ||
            !sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                             qkv_plan_map, skip3, 3, ins4, 4, forb3, 3)) {
            continue;
        }

        memset(out_def, 0, sizeof(*out_def));
        out_def->target_idx = sink_idx;
        out_def->kind       = SPASM_DEF_SHEXP_GATE;
        out_def->t[0]       = cur;
        out_def->t[1]       = w;
        out_def->t[2]       = shexp;
        out_def->t[3]       = moe;
        out_def->u0         = use_tmp ? 1u : 0u;
        out_skip_idxs[0]    = mm_idx;
        out_skip_idxs[1]    = sig_idx;
        out_skip_idxs[2]    = mul_idx;
        *out_n_skip         = 3;
        return true;
    }
    return false;
}

/* Helper to extract (w_all, tap_offs, opt_cont, values) from a DFlash2 tap MUL node.
 * Transparently accepts both #35371 direct VIEW_2D(w_all) and legacy RESHAPE(CONT(VIEW_4D(w_all))). */
static bool parse_dflash2_tap_mul(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * mt,
    const struct ggml_tensor ** out_w_all,
    size_t * out_offs,
    const struct ggml_tensor ** out_wt_c,
    const struct ggml_tensor ** out_vt
) {
    if (!mt || mt->op != GGML_OP_MUL || mt->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mt) || mt->ne[2] != 1 || mt->ne[3] != 1) {
        return false;
    }
    const int64_t h        = mt->ne[0];
    const int64_t n_tokens = mt->ne[1];
    for (int s = 0; s < 2; s++) {
        const struct ggml_tensor * op = mt->src[s];
        const struct ggml_tensor * vt = mt->src[1 - s];
        if (!op || !vt) continue;

        /* Form A (#35371): direct VIEW_2D(w_all, h, n_tokens, w_all->nb[3], tap*w_all->nb[2]) */
        if (op->op == GGML_OP_VIEW && op->src[0] && op->src[0]->op == GGML_OP_ADD &&
            op->ne[0] == h && op->ne[1] == n_tokens && op->ne[2] == 1 && op->ne[3] == 1 &&
            op->nb[0] == sizeof(float) && op->nb[1] == op->src[0]->nb[3]) {
            *out_w_all = op->src[0];
            *out_offs  = op->view_offs;
            *out_wt_c  = NULL;
            *out_vt    = vt;
            return true;
        }
        /* Form B (legacy): RESHAPE(CONT(VIEW_4D(w_all, group_size, n_groups, 1, n_tokens, ...))) */
        const struct ggml_tensor * wc = unwrap_reshape(op);
        if (wc && wc->op == GGML_OP_CONT && wc->type == GGML_TYPE_F32 &&
            (wc->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, wc) == 1u &&
            wc->src[0] && wc->src[0]->op == GGML_OP_VIEW &&
            wc->src[0]->src[0] && wc->src[0]->src[0]->op == GGML_OP_ADD) {
            const struct ggml_tensor * wv = wc->src[0];
            const struct ggml_tensor * wa = wv->src[0];
            if (wv->ne[0] * wv->ne[1] == h && wv->ne[2] == 1 && wv->ne[3] == n_tokens &&
                wv->nb[1] == wa->nb[1] && wv->nb[3] == wa->nb[3]) {
                *out_w_all = wa;
                *out_offs  = wv->view_offs;
                *out_wt_c  = wc;
                *out_vt    = vt;
                return true;
            }
        }
    }
    return false;
}

/* Sink-driven DFlash2 grouped dynamic convolution matcher (zero max_dist, legacy + #35371 unified).
 * Walks backward from the final tap ADD (or MUL if n_taps==1), unconditionally skips PAD nodes
 * even when scheduled before entry, and supports both dynamic-scratch save and aliased-dst staging. */
static bool match_dflash2_conv_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const int * df2_save_lo,
    const int * df2_save_hi,
    int n_df2_saves,
    const struct ggml_tensor * dst,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[24],
    int * out_n_skip,
    int * out_save_idx
) {
    *out_save_idx = -1;
    if (!SPASM_K(bctx, "dflash2_conv_f32") || !dst ||
        (dst->op != GGML_OP_ADD && dst->op != GGML_OP_MUL) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t h        = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    if (h <= 0 || (h & 3) != 0 || h > (int64_t)(UINT32_MAX / 4u) ||
        n_tokens < 1 || n_tokens > 65535) {
        return false;
    }

    const struct ggml_tensor * tap_m[4]  = { NULL, NULL, NULL, NULL };
    const struct ggml_tensor * tap_wc[4] = { NULL, NULL, NULL, NULL };
    const struct ggml_tensor * tap_vt[4] = { NULL, NULL, NULL, NULL };
    size_t tap_offs[4]                   = { 0, 0, 0, 0 };
    const struct ggml_tensor * tap_add[4]= { NULL, NULL, NULL, NULL };
    const struct ggml_tensor * w_all     = NULL;
    int n_terms = 0;

    const struct ggml_tensor * cur = dst;
    while (cur->op == GGML_OP_ADD) {
        if (n_terms >= 3) return false;
        if (cur != dst && ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, cur) != 1u)) {
            return false;
        }
        const struct ggml_tensor * mt = NULL, * prev_acc = NULL;
        const struct ggml_tensor * wa = NULL, * wc = NULL, * vt = NULL;
        size_t offs = 0;
        for (int s = 0; s < 2; s++) {
            const struct ggml_tensor * cand = cur->src[s];
            if (!cand || cand->op != GGML_OP_MUL ||
                (cand->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, cand) != 1u) {
                continue;
            }
            if (parse_dflash2_tap_mul(bctx, cand, &wa, &offs, &wc, &vt) &&
                (!w_all || wa == w_all)) {
                mt = cand;
                prev_acc = cur->src[1 - s];
                break;
            }
        }
        if (!mt || !prev_acc) return false;
        if (!w_all) w_all = wa;
        tap_m[n_terms]   = mt;
        tap_wc[n_terms]  = wc;
        tap_vt[n_terms]  = vt;
        tap_offs[n_terms]= offs;
        tap_add[n_terms] = cur;
        n_terms++;
        cur = prev_acc;
    }

    /* Base term (tap 0) must be MUL */
    if (cur->op != GGML_OP_MUL) return false;
    if (cur != dst && ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, cur) != 1u)) {
        return false;
    }
    const struct ggml_tensor * wa0 = NULL, * wc0 = NULL, * vt0 = NULL;
    size_t offs0 = 0;
    if (!parse_dflash2_tap_mul(bctx, cur, &wa0, &offs0, &wc0, &vt0) ||
        (w_all && wa0 != w_all)) {
        return false;
    }
    w_all = wa0;
    tap_m[n_terms]    = cur;
    tap_wc[n_terms]   = wc0;
    tap_vt[n_terms]   = vt0;
    tap_offs[n_terms] = offs0;
    tap_add[n_terms]  = NULL;
    n_terms++;

    /* Sort collected terms by tap_offs ascending so index 0..n_terms-1 matches tap 0..n_terms-1
     * regardless of ADD operand ordering (e.g. ADD(tap0, tap1) for n_taps==2). */
    for (int a = 0; a < n_terms; a++) {
        for (int b_i = a + 1; b_i < n_terms; b_i++) {
            if (tap_offs[b_i] < tap_offs[a]) {
                const struct ggml_tensor * tmp;
                size_t to;
                tmp = tap_m[a];   tap_m[a]   = tap_m[b_i];   tap_m[b_i]   = tmp;
                tmp = tap_wc[a];  tap_wc[a]  = tap_wc[b_i];  tap_wc[b_i]  = tmp;
                tmp = tap_vt[a];  tap_vt[a]  = tap_vt[b_i];  tap_vt[b_i]  = tmp;
                to  = tap_offs[a];tap_offs[a]= tap_offs[b_i];tap_offs[b_i]= to;
                tmp = tap_add[a]; tap_add[a] = tap_add[b_i]; tap_add[b_i] = tmp;
            }
        }
    }

    /* Verify w_all = ADD(r0, base_side) */
    if (!w_all || w_all->op != GGML_OP_ADD || w_all->type != GGML_TYPE_F32 ||
        (w_all->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !ggml_is_contiguous(w_all)) {
        return false;
    }
    const int64_t group_size = w_all->ne[0];
    const int64_t n_groups   = w_all->ne[1];
    const int64_t k_size     = w_all->ne[2];
    if (group_size < 4 || group_size > 1024 || (group_size & (group_size - 1)) != 0 ||
        n_groups < 1 || group_size * n_groups != h ||
        k_size < 1 || k_size > 4 || w_all->ne[3] != n_tokens) {
        return false;
    }
    uint32_t group_shift = 0u;
    for (int64_t gs = group_size; gs > 1; gs >>= 1) group_shift++;

    const struct ggml_tensor * r0 = NULL, * base_side = NULL;
    if (w_all->src[0] && w_all->src[0]->op == GGML_OP_REPEAT) {
        r0 = w_all->src[0]; base_side = w_all->src[1];
    } else if (w_all->src[1] && w_all->src[1]->op == GGML_OP_REPEAT) {
        r0 = w_all->src[1]; base_side = w_all->src[0];
    } else {
        return false;
    }
    if (!r0 || !base_side ||
        (r0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, r0) != 1u ||
        r0->type != GGML_TYPE_F32 || !ggml_are_same_shape(r0, w_all) ||
        base_side->type != GGML_TYPE_F32 || !ggml_is_contiguous(base_side) ||
        base_side->ne[0] != group_size || base_side->ne[1] != n_groups ||
        base_side->ne[2] != k_size || base_side->ne[3] != 1) {
        return false;
    }

    /* Extract dynamic + side from r0->src[0] (either #35371 VIEW_4D or legacy RESHAPE(CONT(VIEW_3D))) */
    const struct ggml_tensor * c0      = NULL;
    const struct ggml_tensor * dynamic = NULL;
    uint32_t side = 0u;
    const size_t side_stride = (size_t)n_groups * (size_t)k_size * sizeof(float);

    if (r0->src[0] && r0->src[0]->op == GGML_OP_VIEW) {
        const struct ggml_tensor * ca = r0->src[0];
        if (!ca->src[0] || ca->type != GGML_TYPE_F32 ||
            ca->ne[0] != 1 || ca->ne[1] != n_groups || ca->ne[2] != k_size || ca->ne[3] != n_tokens ||
            ca->nb[0] != sizeof(float) || ca->nb[1] != sizeof(float) ||
            ca->nb[2] != (size_t)n_groups * sizeof(float) ||
            ca->nb[3] != (size_t)n_groups * (size_t)k_size * 2u * sizeof(float)) {
            return false;
        }
        if (ca->view_offs == 0u) side = 0u;
        else if (ca->view_offs == side_stride) side = 1u;
        else return false;
        const struct ggml_tensor * coeffs = ca->src[0];
        if (coeffs->ne[0] != n_groups || coeffs->ne[1] != k_size ||
            coeffs->ne[2] != 2 || coeffs->ne[3] != n_tokens) {
            return false;
        }
        dynamic = unwrap_reshape(coeffs);
    } else if (r0->src[0]) {
        const struct ggml_tensor * rc = unwrap_reshape(r0->src[0]);
        if (!rc || rc->op != GGML_OP_CONT || rc->type != GGML_TYPE_F32 ||
            (rc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, rc) != 1u ||
            rc->ne[0] != n_groups || rc->ne[1] != k_size || rc->ne[2] != n_tokens || rc->ne[3] != 1 ||
            !rc->src[0] || rc->src[0]->op != GGML_OP_VIEW || !rc->src[0]->src[0]) {
            return false;
        }
        const struct ggml_tensor * cs = rc->src[0];
        if (cs->type != GGML_TYPE_F32 ||
            cs->ne[0] != n_groups || cs->ne[1] != k_size || cs->ne[2] != n_tokens || cs->ne[3] != 1 ||
            cs->nb[0] != sizeof(float) ||
            cs->nb[1] != (size_t)n_groups * sizeof(float) ||
            cs->nb[2] != (size_t)n_groups * (size_t)k_size * 2u * sizeof(float)) {
            return false;
        }
        if (cs->view_offs == 0u) side = 0u;
        else if (cs->view_offs == side_stride) side = 1u;
        else return false;
        const struct ggml_tensor * coeffs = cs->src[0];
        if (coeffs->ne[0] != n_groups || coeffs->ne[1] != k_size ||
            coeffs->ne[2] != 2 || coeffs->ne[3] != n_tokens) {
            return false;
        }
        c0 = rc;
        dynamic = unwrap_reshape(coeffs);
    } else {
        return false;
    }

    if (!dynamic || dynamic->type != GGML_TYPE_F32 || !ggml_is_contiguous(dynamic) ||
        ggml_nelements(dynamic) != n_groups * k_size * 2 * n_tokens) {
        return false;
    }

    /* Verify tap 0 -> blocks -> hidden and confirm we reached the FINAL conv node (n_terms == n_taps) */
    if (!tap_vt[0] || tap_vt[0]->op != GGML_OP_RESHAPE || !tap_vt[0]->src[0]) {
        return false;
    }
    const struct ggml_tensor * blocks = tap_vt[0]->src[0];
    if (blocks->ne[0] != h || blocks->ne[1] < 1 || blocks->ne[2] < 1 || blocks->ne[3] != 1 ||
        blocks->ne[1] * blocks->ne[2] != n_tokens ||
        blocks->ne[1] > 65535 || blocks->ne[2] > 65535) {
        return false;
    }
    const int64_t block_size = blocks->ne[1];
    const int64_t n_blocks   = blocks->ne[2];
    const struct ggml_tensor * hidden = unwrap_reshape(blocks);
    if (!hidden || hidden->type != GGML_TYPE_F32 || !ggml_is_contiguous(hidden) ||
        ggml_nelements(hidden) != h * n_tokens) {
        return false;
    }

    const int64_t n_taps = (k_size < block_size) ? k_size : block_size;
    if (n_terms != (int)n_taps || ref_table_get(bctx, w_all) != (uint32_t)n_taps) {
        return false;
    }

    int skip[24];
    int n_skip = 0;
    const struct ggml_tensor * forb[24];
    int n_forb = 0;

    int r0_idx    = ref_table_node_idx(bctx, r0);
    int w_all_idx = ref_table_node_idx(bctx, w_all);
    int c0_idx    = c0 ? ref_table_node_idx(bctx, c0) : -1;
    if (r0_idx < 0 || w_all_idx < 0 || (c0 && c0_idx < 0)) return false;

    const int save_idx = c0 ? c0_idx : r0_idx;
    if (c0) {
        skip[n_skip++] = c0_idx;
        forb[n_forb++] = c0;
    }
    skip[n_skip++] = r0_idx;
    skip[n_skip++] = w_all_idx;
    forb[n_forb++] = r0;
    forb[n_forb++] = w_all;

    for (int t = 0; t < n_terms; t++) {
        if (tap_offs[t] != (size_t)t * w_all->nb[2]) {
            return false;
        }
        if (tap_wc[t]) {
            int wc_idx = ref_table_node_idx(bctx, tap_wc[t]);
            if (wc_idx < 0) return false;
            skip[n_skip++] = wc_idx;
            forb[n_forb++] = tap_wc[t];
        }
        if (t > 0) {
            const struct ggml_tensor * pt = unwrap_reshape(tap_vt[t]);
            if (!pt || pt->op != GGML_OP_PAD || pt->type != GGML_TYPE_F32 ||
                (pt->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ref_table_get(bctx, pt) != 1u || !pt->src[0]) {
                return false;
            }
            const int32_t * pip = (const int32_t *)pt->op_params;
            if (pip[0] != 0 || pip[1] != 0 || pip[2] != t || pip[3] != 0 ||
                pip[4] != 0 || pip[5] != 0 || pip[6] != 0 || pip[7] != 0 || pip[8] != 0) {
                return false;
            }
            const struct ggml_tensor * prev = pt->src[0];
            if (prev->op != GGML_OP_VIEW || prev->view_offs != 0u || !prev->src[0] ||
                prev->ne[0] != h || prev->ne[1] != block_size - t ||
                prev->ne[2] != n_blocks || prev->ne[3] != 1 ||
                prev->nb[1] != blocks->nb[1] || prev->nb[2] != blocks->nb[2] ||
                unwrap_reshape(prev->src[0]) != hidden) {
                return false;
            }
            int pt_idx = ref_table_node_idx(bctx, pt);
            if (pt_idx < 0) return false;
            skip[n_skip++] = pt_idx;
            forb[n_forb++] = pt;
        }
        if (tap_m[t] != dst) {
            int mt_idx = ref_table_node_idx(bctx, tap_m[t]);
            if (mt_idx < 0) return false;
            skip[n_skip++] = mt_idx;
            forb[n_forb++] = tap_m[t];
        }
        if (tap_add[t] && tap_add[t] != dst) {
            int at_idx = ref_table_node_idx(bctx, tap_add[t]);
            if (at_idx < 0) return false;
            skip[n_skip++] = at_idx;
            forb[n_forb++] = tap_add[t];
        }
    }

    /* Check dst vs base_side (forbidden) and dst vs hidden (auto scratch-stage) */
    struct spasm_va_range r_d, r_s;
    bool use_tmp_dst = false;
    if (tensor_va_range(dst, &r_d)) {
        if (tensor_va_range(base_side, &r_s) && va_overlaps(&r_d, &r_s)) {
            return false;
        }
        if (!spasm_check_dst_alias(dst, &hidden, 1, &use_tmp_dst)) {
            return false;
        }
    }

    /* Verify safety for hidden + base_side across [min_skip, sink_idx) */
    const struct ggml_tensor * ins2[2] = { hidden, base_side };
    if (!sink_range_safe(bctx, cgraph, sink_idx, node_done, deferred_ink_map, deferred_ink,
                         qkv_plan_map, skip, n_skip, ins2, 2, forb, n_forb)) {
        return false;
    }

    /* Check whether dynamic is clobbered between save_idx and sink_idx (e.g. side=1) */
    struct spasm_va_range r_dyn, r_mid;
    const bool has_dyn = tensor_va_range(dynamic, &r_dyn);
    int dyn_rdy = ref_table_node_idx(bctx, unwrap_views(dynamic));
    bool dyn_clobbered = (tensor_va_range(dst, &r_d) && has_dyn && va_overlaps(&r_d, &r_dyn));
    if (has_dyn && !dyn_clobbered) {
        for (int j = save_idx + 1; j < sink_idx; j++) {
            if (node_done[j] || idx_in_list(j, skip, n_skip)) continue;
            const struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
            if (!is_compute_op_node(mid) && deferred_ink_map[j] < 0) continue;
            if (j > dyn_rdy && tensor_va_range(mid, &r_mid) && va_overlaps(&r_mid, &r_dyn)) {
                dyn_clobbered = true;
                break;
            }
        }
    }
    if (dyn_clobbered) {
        for (int k = 0; k < n_df2_saves; k++) {
            if (df2_save_lo[k] <= sink_idx && save_idx <= df2_save_hi[k]) {
                return false;
            }
        }
        *out_save_idx = save_idx;
    }

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_DFLASH2_CONV;
    out_def->t[0]       = hidden;
    out_def->t[1]       = dynamic;
    out_def->t[2]       = base_side;
    out_def->u0         = ((uint32_t)block_size & 0xffffu) | ((uint32_t)n_blocks << 16);
    out_def->u1         = ((uint32_t)n_taps & 0xffu) |
                          (((uint32_t)k_size & 0xffu) << 8) |
                          (((group_shift - 2u) & 0xffu) << 16) |
                          ((side & 0x3fu) << 24) |
                          (use_tmp_dst ? 0x40000000u : 0u) |
                          (dyn_clobbered ? 0x80000000u : 0u);
    for (int k = 0; k < n_skip; k++) out_skip_idxs[k] = skip[k];
    *out_n_skip = n_skip;
    return true;
}

/* Sink-driven matcher for clamped ReLU^2:
 *   SCALE(src, in_scale) -> TANH -> SCALE(out_scale) -> RELU -> SQR (sink) */
static bool match_softcap_relu_sqr_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * sqr_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[4],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "logit_softcap_f32") || !sqr_n || sqr_n->op != GGML_OP_SQR ||
        sqr_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(sqr_n)) {
        return false;
    }
    const int64_t n_elem = ggml_nelements(sqr_n);
    if (n_elem <= 0 || (uint64_t)n_elem > (uint64_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * relu_n = sqr_n->src[0];
    if (!relu_n || relu_n->op != GGML_OP_UNARY || ggml_get_unary_op(relu_n) != GGML_UNARY_OP_RELU ||
        (relu_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, relu_n) != 1u ||
        relu_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu_n) || ggml_nelements(relu_n) != n_elem) {
        return false;
    }
    const struct ggml_tensor * sc2 = relu_n->src[0];
    if (!sc2 || sc2->op != GGML_OP_SCALE ||
        (sc2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, sc2) != 1u ||
        sc2->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc2) || ggml_nelements(sc2) != n_elem) {
        return false;
    }
    float out_scale = 1.0f, b2 = 0.0f;
    memcpy(&out_scale, (const char *)sc2->op_params + 0, sizeof(float));
    memcpy(&b2,        (const char *)sc2->op_params + 4, sizeof(float));
    if (b2 != 0.0f) {
        return false;
    }
    const struct ggml_tensor * tanh_n = sc2->src[0];
    if (!tanh_n || tanh_n->op != GGML_OP_UNARY || ggml_get_unary_op(tanh_n) != GGML_UNARY_OP_TANH ||
        (tanh_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, tanh_n) != 1u ||
        tanh_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(tanh_n) || ggml_nelements(tanh_n) != n_elem) {
        return false;
    }
    const struct ggml_tensor * sc1 = tanh_n->src[0];
    if (!sc1 || sc1->op != GGML_OP_SCALE ||
        (sc1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, sc1) != 1u ||
        sc1->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc1) || ggml_nelements(sc1) != n_elem) {
        return false;
    }
    float in_scale = 1.0f, b1 = 0.0f;
    memcpy(&in_scale, (const char *)sc1->op_params + 0, sizeof(float));
    memcpy(&b1,       (const char *)sc1->op_params + 4, sizeof(float));
    if (b1 != 0.0f) {
        return false;
    }
    const struct ggml_tensor * src_in = sc1->src[0];
    if (!src_in || src_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_in) ||
        ggml_nelements(src_in) != n_elem) {
        return false;
    }
    const int sc1_idx  = ref_table_node_idx(bctx, sc1);
    const int tanh_idx = ref_table_node_idx(bctx, tanh_n);
    const int sc2_idx  = ref_table_node_idx(bctx, sc2);
    const int relu_idx = ref_table_node_idx(bctx, relu_n);
    if (sc1_idx < 0 || tanh_idx <= sc1_idx || sc2_idx <= tanh_idx || relu_idx <= sc2_idx || relu_idx >= sink_idx) {
        return false;
    }
    const int sk[4] = { sc1_idx, tanh_idx, sc2_idx, relu_idx };
    for (int k = 0; k < 4; k++) {
        if (node_done[sk[k]] || deferred_ink_map[sk[k]] != -1 || (qkv_plan_map && qkv_plan_map[sk[k]] >= 0)) {
            return false;
        }
    }
    const struct ggml_tensor * ins[1]  = { src_in };
    const int in_rdy[1]                = { sc1_idx };
    const struct ggml_tensor * forb[4] = { sc1, tanh_n, sc2, relu_n };
    if (!deferred_range_safe(cgraph, sc1_idx, sink_idx, sk, 4, ins, in_rdy, 1, forb, 4, NULL, -1)) {
        return false;
    }
    (void)deferred_ink;
    for (int k = 0; k < 4; k++) out_skip_idxs[k] = sk[k];
    *out_n_skip = 4;
    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_LOGIT_SOFTCAP;
    out_def->t[0]       = src_in;
    out_def->f[0]       = in_scale;
    out_def->f[1]       = out_scale;
    out_def->u0         = 1u; /* relu_sqr */
    return true;
}

/* Sink-driven matcher for standalone ReLU^2:
 *   RELU(src) -> SQR (sink) */
static bool match_relu_sqr_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * sqr_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[1],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "logit_softcap_f32") || !sqr_n || sqr_n->op != GGML_OP_SQR ||
        sqr_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(sqr_n)) {
        return false;
    }
    const int64_t n_elem = ggml_nelements(sqr_n);
    if (n_elem <= 0 || (uint64_t)n_elem > (uint64_t)UINT32_MAX) {
        return false;
    }
    const struct ggml_tensor * relu_n = sqr_n->src[0];
    if (!relu_n || relu_n->op != GGML_OP_UNARY || ggml_get_unary_op(relu_n) != GGML_UNARY_OP_RELU ||
        (relu_n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, relu_n) != 1u ||
        relu_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(relu_n) || ggml_nelements(relu_n) != n_elem) {
        return false;
    }
    const struct ggml_tensor * src_in = relu_n->src[0];
    if (!src_in || src_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_in) ||
        ggml_nelements(src_in) != n_elem) {
        return false;
    }
    const int relu_idx = ref_table_node_idx(bctx, relu_n);
    if (relu_idx < 0 || relu_idx >= sink_idx) {
        return false;
    }
    if (node_done[relu_idx] || deferred_ink_map[relu_idx] != -1 || (qkv_plan_map && qkv_plan_map[relu_idx] >= 0)) {
        return false;
    }
    const int sk[1] = { relu_idx };
    const struct ggml_tensor * ins[1]  = { src_in };
    const int in_rdy[1]                = { relu_idx };
    const struct ggml_tensor * forb[1] = { relu_n };
    if (!deferred_range_safe(cgraph, relu_idx, sink_idx, sk, 1, ins, in_rdy, 1, forb, 1, NULL, -1)) {
        return false;
    }
    (void)deferred_ink;
    out_skip_idxs[0] = relu_idx;
    *out_n_skip = 1;
    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_LOGIT_SOFTCAP;
    out_def->t[0]       = src_in;
    out_def->f[0]       = 1.0f;
    out_def->f[1]       = 1.0f;
    out_def->u0         = 2u; /* plain relu_sqr */
    return true;
}

/* Sink-driven matcher for 3-stream HyperConnections write+mix:
 *   ADD(MUL_MAT(mix[3,3], streams[3,L]), MUL_MAT(w[1,3], update[1,L])) -> dst[3,L] */
static bool match_hc_write_mix_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * add_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "hc_write_mix_f32") || !add_n || add_n->op != GGML_OP_ADD ||
        add_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_n) ||
        add_n->ne[0] != 3 || add_n->ne[1] <= 0 || add_n->ne[2] != 1 || add_n->ne[3] != 1) {
        return false;
    }
    const int64_t L = add_n->ne[1];
    if ((uint64_t)L > 357913940ULL) { /* L * 12 <= UINT32_MAX */
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const struct ggml_tensor * mm_mix = add_n->src[side];
        const struct ggml_tensor * mm_upd = add_n->src[1 - side];
        if (!mm_mix || !mm_upd ||
            mm_mix->op != GGML_OP_MUL_MAT || mm_upd->op != GGML_OP_MUL_MAT ||
            (mm_mix->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mm_mix) != 1u ||
            (mm_upd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mm_upd) != 1u ||
            mm_mix->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_mix) || !ggml_are_same_shape(mm_mix, add_n) ||
            mm_upd->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_upd) || !ggml_are_same_shape(mm_upd, add_n)) {
            continue;
        }
        const struct ggml_tensor * mix     = mm_mix->src[0];
        const struct ggml_tensor * streams = mm_mix->src[1];
        const struct ggml_tensor * w       = mm_upd->src[0];
        const struct ggml_tensor * update  = mm_upd->src[1];
        if (!mix || !streams || !w || !update ||
            mix->type != GGML_TYPE_F32 || !ggml_is_contiguous(mix) ||
            mix->ne[0] != 3 || mix->ne[1] != 3 || mix->ne[2] != 1 || mix->ne[3] != 1 ||
            streams->type != GGML_TYPE_F32 || !ggml_is_contiguous(streams) ||
            streams->ne[0] != 3 || streams->ne[1] != L || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != 1 || w->ne[1] != 3 || w->ne[2] != 1 || w->ne[3] != 1 ||
            update->type != GGML_TYPE_F32 || !ggml_is_contiguous(update) ||
            update->ne[0] != 1 || update->ne[1] != L || update->ne[2] != 1 || update->ne[3] != 1) {
            continue;
        }
        const int idx0 = ref_table_node_idx(bctx, mm_mix);
        const int idx1 = ref_table_node_idx(bctx, mm_upd);
        if (idx0 < 0 || idx1 < 0 || idx0 >= sink_idx || idx1 >= sink_idx || idx0 == idx1) {
            continue;
        }
        if (node_done[idx0] || node_done[idx1] ||
            deferred_ink_map[idx0] != -1 || deferred_ink_map[idx1] != -1 ||
            (qkv_plan_map && (qkv_plan_map[idx0] >= 0 || qkv_plan_map[idx1] >= 0))) {
            continue;
        }
        const int start_idx = idx0 < idx1 ? idx0 : idx1;
        const int sk[2] = { idx0, idx1 };
        const struct ggml_tensor * ins[4]  = { streams, update, mix, w };
        const int in_rdy[4]                = { idx0, idx1, idx0, idx1 };
        const struct ggml_tensor * forb[2] = { mm_mix, mm_upd };
        if (!deferred_range_safe(cgraph, start_idx, sink_idx, sk, 2, ins, in_rdy, 4, forb, 2, NULL, -1)) {
            continue;
        }
        bool use_tmp = false;
        if (!spasm_check_dst_alias_ex(add_n, ins, 4, 1, &use_tmp)) {
            continue;
        }
        (void)deferred_ink;
        out_skip_idxs[0] = idx0;
        out_skip_idxs[1] = idx1;
        *out_n_skip = 2;
        memset(out_def, 0, sizeof(*out_def));
        out_def->target_idx = sink_idx;
        out_def->kind       = SPASM_DEF_HC_WRITE_MIX;
        out_def->t[0]       = streams;
        out_def->t[1]       = update;
        out_def->t[2]       = mix;
        out_def->t[3]       = w;
        out_def->u0         = use_tmp ? 1u : 0u;
        out_def->u1         = 0u; /* mode 0: write_mix */
        return true;
    }
    return false;
}

/* Sink-driven matcher for 3-stream HyperConnections write+add (when streams was overwritten so mix ran earlier):
 *   ADD(base[3,L], MUL_MAT(w[1,3], update[1,L])) -> dst[3,L] */
static bool match_hc_write_add_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * add_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[1],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "hc_write_mix_f32") || !add_n || add_n->op != GGML_OP_ADD ||
        add_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_n) ||
        add_n->ne[0] != 3 || add_n->ne[1] <= 0 || add_n->ne[2] != 1 || add_n->ne[3] != 1) {
        return false;
    }
    const int64_t L = add_n->ne[1];
    if ((uint64_t)L > 357913940ULL) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const struct ggml_tensor * base_s = add_n->src[side];
        const struct ggml_tensor * mm_upd = add_n->src[1 - side];
        if (!base_s || !mm_upd ||
            mm_upd->op != GGML_OP_MUL_MAT ||
            (mm_upd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, mm_upd) != 1u ||
            base_s->type != GGML_TYPE_F32 || !ggml_is_contiguous(base_s) || !ggml_are_same_shape(base_s, add_n) ||
            mm_upd->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_upd) || !ggml_are_same_shape(mm_upd, add_n)) {
            continue;
        }
        const struct ggml_tensor * w      = mm_upd->src[0];
        const struct ggml_tensor * update = mm_upd->src[1];
        if (!w || !update ||
            w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != 1 || w->ne[1] != 3 || w->ne[2] != 1 || w->ne[3] != 1 ||
            update->type != GGML_TYPE_F32 || !ggml_is_contiguous(update) ||
            update->ne[0] != 1 || update->ne[1] != L || update->ne[2] != 1 || update->ne[3] != 1) {
            continue;
        }
        const int idx1 = ref_table_node_idx(bctx, mm_upd);
        if (idx1 < 0 || idx1 >= sink_idx) {
            continue;
        }
        if (node_done[idx1] || deferred_ink_map[idx1] != -1 ||
            (qkv_plan_map && qkv_plan_map[idx1] >= 0)) {
            continue;
        }
        const int base_idx = ref_table_node_idx(bctx, base_s);
        const int sk[1] = { idx1 };
        const struct ggml_tensor * ins[3]  = { base_s, update, w };
        const int in_rdy[3]                = { (base_idx >= 0 && base_idx < sink_idx) ? base_idx : idx1, idx1, idx1 };
        const struct ggml_tensor * forb[1] = { mm_upd };
        if (!deferred_range_safe(cgraph, idx1, sink_idx, sk, 1, ins, in_rdy, 3, forb, 1, NULL, -1)) {
            continue;
        }
        bool use_tmp = false;
        if (!spasm_check_dst_alias_ex(add_n, ins, 3, 1, &use_tmp)) {
            continue;
        }
        (void)deferred_ink;
        out_skip_idxs[0] = idx1;
        *out_n_skip = 1;
        memset(out_def, 0, sizeof(*out_def));
        out_def->target_idx = sink_idx;
        out_def->kind       = SPASM_DEF_HC_WRITE_MIX;
        out_def->t[0]       = base_s;
        out_def->t[1]       = update;
        out_def->t[2]       = NULL;
        out_def->t[3]       = w;
        out_def->u0         = use_tmp ? 1u : 0u;
        out_def->u1         = 2u; /* mode 2: write_add */
        return true;
    }
    return false;
}

/* Sink-driven matcher for 3-stream HyperConnections read + RMSNorm + Mul:
 *   MUL(RMS_NORM(RESHAPE(MUL_MAT(hc_w[3], streams[3, D*N]), D, N), eps), norm_w[D]) -> dst[D, N] */
static bool match_hc_read_rms_mul_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * mul_n,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[2],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "hc_read_rms_norm_mul_f32") || !mul_n || mul_n->op != GGML_OP_MUL ||
        mul_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_n) ||
        mul_n->ne[0] <= 0 || (mul_n->ne[0] & 3) != 0 || mul_n->ne[0] > 4096 ||
        mul_n->ne[1] <= 0 || mul_n->ne[2] != 1 || mul_n->ne[3] != 1) {
        return false;
    }
    const int64_t D = mul_n->ne[0];
    const int64_t N = mul_n->ne[1];
    if ((uint64_t)N * 256ULL > (uint64_t)UINT32_MAX) {
        return false;
    }
    for (int side = 0; side < 2; side++) {
        const struct ggml_tensor * rms    = mul_n->src[side];
        const struct ggml_tensor * norm_w = mul_n->src[1 - side];
        if (!rms || !norm_w || rms->op != GGML_OP_RMS_NORM ||
            (rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, rms) != 1u ||
            rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) || !ggml_are_same_shape(rms, mul_n) ||
            norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != D || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
            continue;
        }
        const struct ggml_tensor * rms_in = rms->src[0];
        if (!rms_in || rms_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms_in) ||
            rms_in->ne[0] != D || rms_in->ne[1] != N || rms_in->ne[2] != 1 || rms_in->ne[3] != 1) {
            continue;
        }
        const struct ggml_tensor * mm = unwrap_reshape(rms_in);
        if (!mm || mm->op != GGML_OP_MUL_MAT ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            mm->ne[0] != 1 || mm->ne[1] != D * N || mm->ne[2] != 1 || mm->ne[3] != 1) {
            continue;
        }
        if (rms_in != mm) {
            if ((rms_in->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ref_table_get(bctx, rms_in) != 1u || ref_table_get(bctx, mm) != 1u) {
                continue;
            }
        } else if (ref_table_get(bctx, mm) != 1u) {
            continue;
        }
        const struct ggml_tensor * hc_w    = mm->src[0];
        const struct ggml_tensor * streams = mm->src[1];
        if (!hc_w || !streams ||
            hc_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_w) ||
            hc_w->ne[0] != 3 || hc_w->ne[1] != 1 || hc_w->ne[2] != 1 || hc_w->ne[3] != 1 ||
            streams->type != GGML_TYPE_F32 || !ggml_is_contiguous(streams) ||
            streams->ne[0] != 3 || streams->ne[1] != D * N || streams->ne[2] != 1 || streams->ne[3] != 1) {
            continue;
        }
        const int mm_idx  = ref_table_node_idx(bctx, mm);
        const int rms_idx = ref_table_node_idx(bctx, rms);
        if (mm_idx < 0 || rms_idx <= mm_idx || rms_idx >= sink_idx) {
            continue;
        }
        if (node_done[mm_idx] || node_done[rms_idx] ||
            deferred_ink_map[mm_idx] != -1 || deferred_ink_map[rms_idx] != -1 ||
            (qkv_plan_map && (qkv_plan_map[mm_idx] >= 0 || qkv_plan_map[rms_idx] >= 0))) {
            continue;
        }
        const int sk[2] = { mm_idx, rms_idx };
        const struct ggml_tensor * ins[3]  = { streams, hc_w, norm_w };
        const int in_rdy[3]                = { mm_idx, mm_idx, sink_idx };
        const struct ggml_tensor * forb[3] = { mm, rms_in, rms };
        const int n_forb = (rms_in != mm) ? 3 : 2;
        if (!deferred_range_safe(cgraph, mm_idx, sink_idx, sk, 2, ins, in_rdy, 3, forb, n_forb, NULL, -1)) {
            continue;
        }
        bool use_tmp = false;
        if (!spasm_check_dst_alias_ex(mul_n, ins, 3, 0, &use_tmp)) {
            continue;
        }
        float eps = 1e-5f;
        memcpy(&eps, rms->op_params, sizeof(float));
        (void)deferred_ink;
        out_skip_idxs[0] = mm_idx;
        out_skip_idxs[1] = rms_idx;
        *out_n_skip = 2;
        memset(out_def, 0, sizeof(*out_def));
        out_def->target_idx = sink_idx;
        out_def->kind       = SPASM_DEF_HC_READ_RMS;
        out_def->t[0]       = streams;
        out_def->t[1]       = hc_w;
        out_def->t[2]       = norm_w;
        out_def->f[0]       = eps;
        out_def->u0         = use_tmp ? 1u : 0u;
        return true;
    }
    return false;
}

/* Sink-driven matcher for prefill GDN/Mamba conv pipeline (T >= 2, k_conv == 4):
 *   [CONCAT(Q, K, dim=0) ->] [CONCAT(QK, V, dim=0) ->] RESHAPE/TRANSPOSE ->
 *   CONCAT(past[3,D,1], cur_tr[T,D,1], dim=0) -> CPY(view(cat, T*4), state_dst) ->
 *   SSM_CONV(cat, w[4,D]) [-> SILU] (sink)
 * Eliminates Q/K/V concats, [D,T]->[T,D] transpose, conv_input buffer, state CPY, and SiLU! */
static bool match_ssm_conv_prefill_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    int n_nodes,
    const uint8_t * node_done,
    const int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const int16_t * qkv_plan_map,
    const struct ggml_tensor * sink,
    struct spasm_deferred_inkling * out_def,
    int out_skip_idxs[6],
    int * out_n_skip
) {
    if (!SPASM_K(bctx, "ssm_conv_prefill_f32") || !sink ||
        sink->type != GGML_TYPE_F32 || !ggml_is_contiguous(sink)) {
        return false;
    }

    const struct ggml_tensor * conv = NULL;
    uint32_t do_silu = 0u;
    int conv_idx = sink_idx;

    if (sink->op == GGML_OP_UNARY && ggml_get_unary_op(sink) == GGML_UNARY_OP_SILU) {
        conv = sink->src[0];
        if (!conv || conv->op != GGML_OP_SSM_CONV ||
            (conv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, conv) != 1u ||
            conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
            ggml_nelements(conv) != ggml_nelements(sink)) {
            return false;
        }
        conv_idx = ref_table_node_idx(bctx, conv);
        if (conv_idx < 0 || conv_idx >= sink_idx) {
            return false;
        }
        do_silu = 1u;
    } else if (sink->op == GGML_OP_SSM_CONV) {
        /* Defer to the following SILU sink if one will fuse cleanly */
        if ((sink->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, sink) == 1u) {
            int silu_idx = find_compute_consumer(cgraph, sink_idx, n_nodes, 16, sink, false);
            if (silu_idx >= 0 && !node_done[silu_idx]) {
                const struct ggml_tensor * silu = ggml_graph_node((struct ggml_cgraph *)cgraph, silu_idx);
                if (silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU &&
                    silu->src[0] == sink && silu->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(silu) && ggml_nelements(silu) == ggml_nelements(sink)) {
                    return false;
                }
            }
        }
        conv = sink;
    } else {
        return false;
    }

    const struct ggml_tensor * cat = conv->src[0];
    const struct ggml_tensor * w   = conv->src[1];
    if (!cat || !w || cat->op != GGML_OP_CONCAT ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, cat) != 2u ||
        cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
        cat->ne[0] < 5 || cat->ne[1] <= 0 || cat->ne[2] != 1 || cat->ne[3] != 1) {
        return false;
    }
    int32_t dim = 0;
    memcpy(&dim, cat->op_params, sizeof(int32_t));
    if (dim != 0) {
        return false;
    }

    const int64_t D = cat->ne[1];
    const int64_t T = cat->ne[0] - 3;
    if ((uint64_t)D * 4ULL > (uint64_t)UINT32_MAX || (uint64_t)T > (uint64_t)UINT32_MAX ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != 4 || w->ne[1] != D || w->ne[2] != 1 || w->ne[3] != 1 ||
        conv->ne[0] != D || conv->ne[1] != T || conv->ne[2] != 1 || conv->ne[3] != 1) {
        return false;
    }

    const struct ggml_tensor * past   = cat->src[0];
    const struct ggml_tensor * cur_tr = cat->src[1];
    if (!past || !cur_tr || past->type != GGML_TYPE_F32 || cur_tr->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(past) ||
        past->ne[0] != 3 || past->ne[1] != D || past->ne[2] != 1 || past->ne[3] != 1 ||
        cur_tr->ne[0] != T || cur_tr->ne[1] != D || cur_tr->ne[2] != 1 || cur_tr->ne[3] != 1 ||
        cur_tr->nb[1] != sizeof(float) || cur_tr->nb[0] != (size_t)D * sizeof(float)) {
        return false;
    }

    const int cat_idx = ref_table_node_idx(bctx, cat);
    if (cat_idx < 0 || cat_idx >= conv_idx) {
        return false;
    }

    /* Find the matching conv-state CPY(view(cat, offset=T*4)[3, D, 1], state_dst) */
    int cpy_idx = -1;
    const struct ggml_tensor * cpy = NULL;
    for (int j = cat_idx + 1; j < conv_idx; j++) {
        if (node_done[j]) continue;
        const struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *)cgraph, j);
        if (cand->op == GGML_OP_CPY && cand->src[0] &&
            cand->src[0]->view_src == cat &&
            cand->src[0]->view_offs == (size_t)T * sizeof(float) &&
            cand->src[0]->type == GGML_TYPE_F32 &&
            cand->src[0]->ne[0] == 3 && cand->src[0]->ne[1] == D &&
            cand->src[0]->ne[2] == 1 && cand->src[0]->ne[3] == 1 &&
            cand->src[0]->nb[0] == sizeof(float) &&
            cand->src[0]->nb[1] == (size_t)(T + 3) * sizeof(float) &&
            cand->type == GGML_TYPE_F32 && ggml_is_contiguous(cand) &&
            ggml_nelements(cand) == 3 * D) {
            cpy_idx = j;
            cpy = cand;
            break;
        }
    }
    if (cpy_idx < 0 || !cpy) {
        return false;
    }

    /* Unwrap transpose/reshape views from cur_tr down to contiguous [D, T] base */
    const struct ggml_tensor * cur_base = cur_tr;
    const struct ggml_tensor * forb[12];
    int n_forb = 0;
    forb[n_forb++] = cat;
    forb[n_forb++] = cpy->src[0];
    if (do_silu) {
        forb[n_forb++] = conv;
    }
    int unwrap_steps = 0;
    const struct ggml_tensor * views[4];
    while (cur_base && (cur_base->op == GGML_OP_TRANSPOSE || cur_base->op == GGML_OP_RESHAPE ||
                        cur_base->op == GGML_OP_PERMUTE) && cur_base->src[0] && unwrap_steps < 4) {
        if ((cur_base->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ref_table_get(bctx, cur_base) != 1u) {
            return false;
        }
        views[unwrap_steps] = cur_base;
        if (n_forb < 12) forb[n_forb++] = cur_base;
        cur_base = cur_base->src[0];
        unwrap_steps++;
    }
    if (!cur_base || cur_base->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur_base) ||
        tensor_va(cur_base) != tensor_va(cur_tr) ||
        cur_base->ne[0] != D || cur_base->ne[1] != T || cur_base->ne[2] != 1 || cur_base->ne[3] != 1) {
        return false;
    }

    /* Count extra ref_table hits from intermediate views whose view_src points directly to cur_base */
    uint32_t cur_base_exp_refs = 1u;
    for (int u = 0; u < unwrap_steps; u++) {
        if (views[u]->view_src == cur_base && views[u]->src[0] != cur_base) {
            cur_base_exp_refs++;
        }
    }

    /* Build candidate input modes from most aggressive (3-way Q/K/V) down to 1-way (cur_base) */
    struct {
        const struct ggml_tensor * q;
        const struct ggml_tensor * k;
        const struct ggml_tensor * v;
        int extra_sk[2];
        int n_extra_sk;
        const struct ggml_tensor * extra_forb[2];
        int n_extra_forb;
    } cands[3];
    int n_cands = 0;

    if (cur_base->op == GGML_OP_CONCAT &&
        (cur_base->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ref_table_get(bctx, cur_base) == cur_base_exp_refs) {
        int32_t cdim1 = 0;
        memcpy(&cdim1, cur_base->op_params, sizeof(int32_t));
        const struct ggml_tensor * lhs1 = cur_base->src[0];
        const struct ggml_tensor * rhs1 = cur_base->src[1];
        const int idx_qkv = ref_table_node_idx(bctx, cur_base);
        if (cdim1 == 0 && idx_qkv >= 0 && idx_qkv < cat_idx &&
            lhs1 && rhs1 && lhs1->type == GGML_TYPE_F32 && rhs1->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(lhs1) && ggml_is_contiguous(rhs1) &&
            (lhs1->ne[0] & 31) == 0 && lhs1->ne[0] > 0 && rhs1->ne[0] > 0 &&
            lhs1->ne[1] == T && rhs1->ne[1] == T &&
            lhs1->ne[2] == 1 && lhs1->ne[3] == 1 && rhs1->ne[2] == 1 && rhs1->ne[3] == 1) {
            if (lhs1->op == GGML_OP_CONCAT &&
                (lhs1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ref_table_get(bctx, lhs1) == 1u) {
                int32_t cdim0 = 0;
                memcpy(&cdim0, lhs1->op_params, sizeof(int32_t));
                const struct ggml_tensor * q = lhs1->src[0];
                const struct ggml_tensor * k = lhs1->src[1];
                const int idx_qk = ref_table_node_idx(bctx, lhs1);
                if (cdim0 == 0 && idx_qk >= 0 && idx_qk < idx_qkv &&
                    q && k && q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(q) && ggml_is_contiguous(k) &&
                    (q->ne[0] & 31) == 0 && q->ne[0] > 0 && k->ne[0] > 0 &&
                    q->ne[1] == T && k->ne[1] == T &&
                    q->ne[2] == 1 && q->ne[3] == 1 && k->ne[2] == 1 && k->ne[3] == 1) {
                    cands[n_cands].q = q;
                    cands[n_cands].k = k;
                    cands[n_cands].v = rhs1;
                    cands[n_cands].extra_sk[0] = idx_qkv;
                    cands[n_cands].extra_sk[1] = idx_qk;
                    cands[n_cands].n_extra_sk = 2;
                    cands[n_cands].extra_forb[0] = cur_base;
                    cands[n_cands].extra_forb[1] = lhs1;
                    cands[n_cands].n_extra_forb = 2;
                    n_cands++;
                }
            }
            cands[n_cands].q = lhs1;
            cands[n_cands].k = rhs1;
            cands[n_cands].v = NULL;
            cands[n_cands].extra_sk[0] = idx_qkv;
            cands[n_cands].n_extra_sk = 1;
            cands[n_cands].extra_forb[0] = cur_base;
            cands[n_cands].n_extra_forb = 1;
            n_cands++;
        }
    }
    cands[n_cands].q = cur_base;
    cands[n_cands].k = NULL;
    cands[n_cands].v = NULL;
    cands[n_cands].n_extra_sk = 0;
    cands[n_cands].n_extra_forb = 0;
    n_cands++;

    struct spasm_va_range r_past, r_w, r_st, r_dst;
    if (!tensor_va_range(past, &r_past) || !tensor_va_range(w, &r_w) ||
        !tensor_va_range(cpy, &r_st) || !tensor_va_range(sink, &r_dst)) {
        return false;
    }
    if (va_overlaps(&r_st, &r_w) || va_overlaps(&r_st, &r_dst) ||
        va_overlaps(&r_dst, &r_past) || va_overlaps(&r_dst, &r_w)) {
        return false;
    }
    if (va_overlaps(&r_st, &r_past) && (r_st.lo != r_past.lo || r_st.hi != r_past.hi)) {
        return false;
    }

    for (int ci = 0; ci < n_cands; ci++) {
        const struct ggml_tensor * src_q = cands[ci].q;
        const struct ggml_tensor * src_k = cands[ci].k;
        const struct ggml_tensor * src_v = cands[ci].v;

        int sk[6];
        int n_sk = 0;
        sk[n_sk++] = cat_idx;
        sk[n_sk++] = cpy_idx;
        if (do_silu) sk[n_sk++] = conv_idx;
        for (int e = 0; e < cands[ci].n_extra_sk; e++) sk[n_sk++] = cands[ci].extra_sk[e];

        bool sk_ok = true;
        int start_idx = sink_idx;
        for (int k = 0; k < n_sk; k++) {
            if (sk[k] < 0 || sk[k] >= sink_idx || node_done[sk[k]] ||
                deferred_ink_map[sk[k]] != -1 || (qkv_plan_map && qkv_plan_map[sk[k]] >= 0)) {
                sk_ok = false;
                break;
            }
            if (sk[k] < start_idx) start_idx = sk[k];
        }
        if (!sk_ok) continue;

        struct spasm_va_range r_q, r_k, r_v;
        if (!tensor_va_range(src_q, &r_q) || va_overlaps(&r_st, &r_q)) {
            continue;
        }
        /* Exact in-place (dst == src_q) is safe in 1-way mode since lane c reads t before writing t */
        if (va_overlaps(&r_dst, &r_q)) {
            if (src_k != NULL || r_dst.lo != r_q.lo || r_dst.hi != r_q.hi) {
                continue;
            }
        }
        if (src_k) {
            if (!tensor_va_range(src_k, &r_k) || va_overlaps(&r_st, &r_k) || va_overlaps(&r_dst, &r_k)) {
                continue;
            }
        }
        if (src_v) {
            if (!tensor_va_range(src_v, &r_v) || va_overlaps(&r_st, &r_v) || va_overlaps(&r_dst, &r_v)) {
                continue;
            }
        }

        const struct ggml_tensor * cforb[12];
        int ncforb = n_forb;
        for (int f = 0; f < n_forb; f++) cforb[f] = forb[f];
        for (int e = 0; e < cands[ci].n_extra_forb; e++) {
            if (ncforb < 12) cforb[ncforb++] = cands[ci].extra_forb[e];
        }

        const struct ggml_tensor * ins[5] = { past, w, src_q, src_k, src_v };
        int in_rdy[5];
        int n_ins = 3;
        if (src_k) n_ins++;
        if (src_v) n_ins++;
        for (int k = 0; k < n_ins; k++) {
            const int p_idx = ref_table_node_idx(bctx, ins[k]);
            in_rdy[k] = (p_idx > start_idx && p_idx < sink_idx) ? p_idx : start_idx;
        }
        if (!deferred_range_safe(cgraph, start_idx, sink_idx, sk, n_sk, ins, in_rdy, n_ins, cforb, ncforb, cpy, cpy_idx)) {
            continue;
        }

        (void)deferred_ink;
        for (int k = 0; k < n_sk; k++) out_skip_idxs[k] = sk[k];
        *out_n_skip = n_sk;
        memset(out_def, 0, sizeof(*out_def));
        out_def->target_idx = sink_idx;
        out_def->kind       = SPASM_DEF_SSM_CONV_PREFILL;
        out_def->t[0]       = past;
        out_def->t[1]       = src_q;
        out_def->t[2]       = src_k;
        out_def->t[3]       = src_v;
        out_def->t[4]       = w;
        out_def->t[5]       = cpy;
        out_def->u0         = do_silu;
        return true;
    }
    return false;
}

/* Sink-driven matcher absorbing an already-planned SPASM_DEF_LOGIT_SOFTCAP (ReLU^2 / Softcap+ReLU^2)
 * directly into the Q8_1 quantization of its sole consumer MUL_MAT_ID (e.g. ffn_moe_relu_sqr -> ffn_moe_down). */
static bool match_softcap_relu_sqr_mmid_sink(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int sink_idx,
    uint8_t * node_done,
    int16_t * deferred_ink_map,
    const struct spasm_deferred_inkling * deferred_ink,
    const struct ggml_tensor * mmid,
    struct spasm_deferred_inkling * out_def
) {
    if (!mmid || mmid->op != GGML_OP_MUL_MAT_ID || !mmid->src[0] || !mmid->src[1] || !mmid->src[2]) {
        return false;
    }
    const struct ggml_tensor * b = mmid->src[1];
    if (b->op != GGML_OP_SQR || (b->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ref_table_get(bctx, b) != 1u || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b)) {
        return false;
    }
    const int sqr_idx = ref_table_node_idx(bctx, b);
    if (sqr_idx < 0 || sqr_idx >= sink_idx || node_done[sqr_idx]) {
        return false;
    }
    const int old_id = deferred_ink_map[sqr_idx];
    if (old_id < 0) {
        return false;
    }
    const struct spasm_deferred_inkling * old_def = &deferred_ink[old_id];
    if (old_def->kind != SPASM_DEF_LOGIT_SOFTCAP || (old_def->u0 != 1u && old_def->u0 != 2u)) {
        return false;
    }
    if (old_def->u0 == 1u && (old_def->f[0] <= 0.0f || old_def->f[1] <= 0.0f)) {
        return false;
    }
    const struct ggml_tensor * src_in = old_def->t[0];
    if (!src_in || src_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_in) ||
        src_in->ne[0] != b->ne[0] || src_in->ne[1] != b->ne[1] ||
        src_in->ne[2] != b->ne[2] || src_in->ne[3] != b->ne[3]) {
        return false;
    }
    if (!spasm_mmi_supports_softcap_act(bctx, mmid, src_in)) {
        return false;
    }
    struct spasm_va_range r_src, r_dst;
    if (!tensor_va_range(src_in, &r_src) || !tensor_va_range(mmid, &r_dst) ||
        va_overlaps(&r_dst, &r_src)) {
        return false;
    }
    const struct ggml_tensor * ins[3] = { mmid->src[0], src_in, mmid->src[2] };
    int in_rdy[3];
    for (int k = 0; k < 3; k++) {
        const int p_idx = ref_table_node_idx(bctx, ins[k]);
        in_rdy[k] = (p_idx > sqr_idx && p_idx < sink_idx) ? p_idx : sqr_idx;
    }
    const struct ggml_tensor * forb[1] = { b };
    if (!deferred_range_safe(cgraph, sqr_idx, sink_idx, NULL, 0, ins, in_rdy, 3, forb, 1, NULL, -1)) {
        return false;
    }

    /* Absorb the SQR sink into this MUL_MAT_ID */
    deferred_ink_map[sqr_idx] = -1;
    node_done[sqr_idx]        = 1u;

    memset(out_def, 0, sizeof(*out_def));
    out_def->target_idx = sink_idx;
    out_def->kind       = SPASM_DEF_SOFTCAP_MMID;
    out_def->t[0]       = src_in;
    out_def->f[0]       = old_def->f[0];
    out_def->f[1]       = old_def->f[1];
    out_def->u0         = old_def->u0;
    return true;
}

/* Pre-pass sink-driven fusion planner: matches multi-op subgraphs backward from their
 * semantic sink nodes using O(1) ref_table_node_idx lookups (zero max_dist / scheduling fragility). */
static void plan_deferred_sink_fusions(
    const struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_cgraph * cgraph,
    int n_nodes,
    uint8_t * node_done,
    struct spasm_deferred_inkling * deferred_ink,
    int * io_n_deferred_ink,
    int max_deferred_ink,
    int16_t * deferred_ink_map,
    const int16_t * qkv_plan_map
) {
    int df2_save_lo[64], df2_save_hi[64];
    int n_df2_saves = 0;

    for (int i = 0; i < n_nodes; i++) {
        if (*io_n_deferred_ink >= max_deferred_ink) break;
        if (node_done[i] || deferred_ink_map[i] != -1 || (qkv_plan_map && qkv_plan_map[i] >= 0)) {
            continue;
        }
        const struct ggml_tensor * node = ggml_graph_node((struct ggml_cgraph *)cgraph, i);
        if (!is_compute_op_node(node) || ggml_nelements(node) == 0) {
            continue;
        }

        struct spasm_deferred_inkling def_e;
        int sk[24];
        int n_sk = 0;
        int save_idx = -1;
        bool matched = false;

        if (node->op == GGML_OP_OUT_PROD) {
            matched = match_inkling_mix_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                             qkv_plan_map, node, &def_e, sk, &n_sk);
        } else if (node->op == GGML_OP_SQR) {
            matched = match_softcap_relu_sqr_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, node, &def_e, sk, &n_sk);
            if (!matched) {
                matched = match_relu_sqr_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                              qkv_plan_map, node, &def_e, sk, &n_sk);
            }
        } else if (node->op == GGML_OP_GLU) {
            matched = match_dense_gate_up_glu_t16_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                       qkv_plan_map, node, &def_e, sk, &n_sk);
            if (!matched) {
                matched = match_mmid_gate_up_swiglu_sink(bctx, cgraph, i, n_nodes, node_done, deferred_ink_map, deferred_ink,
                                                         qkv_plan_map, node, &def_e, sk, &n_sk);
            }
        } else if (node->op == GGML_OP_MUL_MAT) {
            matched = match_inkling_mix_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                             qkv_plan_map, node, &def_e, sk, &n_sk);
            if (!matched) {
                matched = match_inkling_ctrl_down_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                       qkv_plan_map, node, &def_e, sk, &n_sk);
            }
        } else if (node->op == GGML_OP_ADD) {
            matched = match_inkling_ctrl_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                              qkv_plan_map, node, &def_e, sk, &n_sk);
            if (!matched) {
                matched = match_hc_write_mix_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, node, &def_e, sk, &n_sk);
            }
            if (!matched) {
                matched = match_hc_write_add_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, node, &def_e, sk, &n_sk);
            }
            if (!matched) {
                matched = match_shared_expert_gate_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                        qkv_plan_map, node, &def_e, sk, &n_sk);
            }
            if (!matched && n_df2_saves < 64) {
                matched = match_dflash2_conv_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, df2_save_lo, df2_save_hi, n_df2_saves,
                                                  node, &def_e, sk, &n_sk, &save_idx);
            }
        } else if (node->op == GGML_OP_UNARY || node->op == GGML_OP_SSM_CONV) {
            matched = match_ssm_conv_prefill_sink(bctx, cgraph, i, n_nodes, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, node, &def_e, sk, &n_sk);
        } else if (node->op == GGML_OP_MUL) {
            matched = match_hc_read_rms_mul_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                 qkv_plan_map, node, &def_e, sk, &n_sk);
            if (!matched && n_df2_saves < 64) {
                matched = match_dflash2_conv_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                  qkv_plan_map, df2_save_lo, df2_save_hi, n_df2_saves,
                                                  node, &def_e, sk, &n_sk, &save_idx);
            }
        } else if (node->op == GGML_OP_MUL_MAT_ID) {
            matched = match_softcap_relu_sqr_mmid_sink(bctx, cgraph, i, node_done, deferred_ink_map, deferred_ink,
                                                       node, &def_e);
        }

        if (matched) {
            const int def_id = (*io_n_deferred_ink)++;
            deferred_ink[def_id] = def_e;
            deferred_ink_map[i]  = (int16_t)def_id;
            for (int k = 0; k < n_sk; k++) {
                if (sk[k] == save_idx) {
                    deferred_ink_map[save_idx] = (int16_t)-(def_id + 2);
                } else {
                    node_done[sk[k]] = 1u;
                }
            }
            if (save_idx >= 0) {
                df2_save_lo[n_df2_saves] = save_idx;
                df2_save_hi[n_df2_saves] = i;
                n_df2_saves++;
            }
        }
    }
}

static enum ggml_status spasm_dflash2_save_dyn(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * save_node,
    struct spasm_hazard_state * haz
) {
    struct ggml_tensor tmp_dst;
    size_t need_bytes = 0;
    if (save_node->op == GGML_OP_REPEAT) {
        const struct ggml_tensor * ca = save_node->src[0]; /* [1, n_groups, K, n_tokens] */
        memset(&tmp_dst, 0, sizeof(tmp_dst));
        tmp_dst.type   = GGML_TYPE_F32;
        tmp_dst.op     = GGML_OP_CONT;
        tmp_dst.src[0] = (struct ggml_tensor *)ca;
        tmp_dst.ne[0]  = 1;
        tmp_dst.ne[1]  = ca->ne[1];
        tmp_dst.ne[2]  = ca->ne[2];
        tmp_dst.ne[3]  = ca->ne[3];
        tmp_dst.nb[0]  = sizeof(float);
        tmp_dst.nb[1]  = sizeof(float);
        tmp_dst.nb[2]  = (size_t)ca->ne[1] * sizeof(float);
        tmp_dst.nb[3]  = (size_t)ca->ne[1] * (size_t)ca->ne[2] * sizeof(float);
        need_bytes     = (size_t)ca->ne[1] * (size_t)ca->ne[2] * (size_t)ca->ne[3] * sizeof(float);
    } else {
        tmp_dst    = *save_node;
        need_bytes = ggml_nbytes(save_node);
    }
    if (!ensure_dflash2_dyn_scratch(bctx, need_bytes)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    tmp_dst.data = (void *)(uintptr_t)bctx->dflash2_dyn_scratch_va;
    bctx->next_no_barrier = false;
    haz->n_writes = 0;
    haz->n_reads  = 0;
    return op_cpy(bctx, &tmp_dst);
}

static bool spasm_graph_replay_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = getenv("SPASM_GRAPH_REPLAY");
        cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }
    return cached != 0;
}

static inline uint64_t spasm_mix64(uint64_t h, uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    h ^= x ^ (x >> 31);
    return (h << 27) | (h >> 37);
}

static void spasm_hash_cgraph(
    struct ggml_cgraph * cgraph,
    uint64_t * out_lo,
    uint64_t * out_hi
) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    uint64_t h0 = 0x243f6a8885a308d3ULL ^ (uint64_t)n_nodes;
    uint64_t h1 = 0x13198a2e03707344ULL ^ ((uint64_t)n_nodes * 0x9e3779b97f4a7c15ULL);
    const bool has_uc = (cgraph->use_counts != NULL);

    for (int i = 0; i < n_nodes; i++) {
        const struct ggml_tensor * t = ggml_graph_node(cgraph, i);
        const uint64_t meta0 = ((uint64_t)(uint32_t)t->op << 32) | (uint64_t)(uint32_t)t->type;
        const uint64_t meta1 = ((uint64_t)(uint32_t)t->flags << 32) |
                               (uint64_t)(uint32_t)(has_uc ? ggml_node_get_use_count(cgraph, i) : 0);
        const uint64_t t_va  = (uint64_t)(uintptr_t)t->data;
        const uint64_t vs_va = t->view_src ? (uint64_t)(uintptr_t)t->view_src->data : 0ULL;
        const uint64_t vs_m  = t->view_src
            ? (((uint64_t)(uint32_t)t->view_src->op << 32) | (uint64_t)(uint32_t)t->view_src->type)
            : 0ULL;

        h0 = spasm_mix64(h0, meta0 ^ ((uint64_t)i * 0x517cc1b727220a95ULL));
        h1 = spasm_mix64(h1, meta1);
        h0 = spasm_mix64(h0, t_va);
        h1 = spasm_mix64(h1, vs_va ^ (uint64_t)t->view_offs);
        h0 = spasm_mix64(h0, vs_m);
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            h0 = spasm_mix64(h0, (uint64_t)t->ne[d]);
            h1 = spasm_mix64(h1, (uint64_t)t->nb[d]);
        }
        if (t->op != GGML_OP_NONE) {
            const uint32_t * op = (const uint32_t *)t->op_params;
            for (int p = 0; p < (int)(GGML_MAX_OP_PARAMS / sizeof(uint32_t)); p += 2) {
                uint64_t w = ((uint64_t)op[p + 1] << 32) | (uint64_t)op[p];
                if (w != 0ULL) {
                    h0 = spasm_mix64(h0, w ^ ((uint64_t)p << 56));
                    h1 = spasm_mix64(h1, w + (uint64_t)p);
                }
            }
        }
        uint64_t smask = 0ULL;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const struct ggml_tensor * src = t->src[s];
            if (!src) {
                continue;
            }
            smask |= (1ULL << s);
            const uint64_t sm = ((uint64_t)(uint32_t)src->op << 32) | (uint64_t)(uint32_t)src->type;
            const uint64_t sf = ((uint64_t)(uint32_t)src->flags << 32) | (uint64_t)(uint32_t)s;
            h0 = spasm_mix64(h0, (uint64_t)(uintptr_t)src->data ^ sm);
            h1 = spasm_mix64(h1, sf ^ (uint64_t)src->view_offs);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                h0 = spasm_mix64(h0, (uint64_t)src->ne[d]);
                h1 = spasm_mix64(h1, (uint64_t)src->nb[d]);
            }
            if (src->op != GGML_OP_NONE) {
                const uint32_t * sop = (const uint32_t *)src->op_params;
                for (int p = 0; p < (int)(GGML_MAX_OP_PARAMS / sizeof(uint32_t)); p += 2) {
                    uint64_t w = ((uint64_t)sop[p + 1] << 32) | (uint64_t)sop[p];
                    if (w != 0ULL) {
                        h1 = spasm_mix64(h1, w ^ ((uint64_t)s << 48) ^ ((uint64_t)p << 56));
                    }
                }
            }
        }
        h1 = spasm_mix64(h1, smask);
    }

    *out_lo = h0;
    *out_hi = h1;
}

static enum ggml_status spasm_backend_graph_compute_impl(
    ggml_backend_t backend,
    struct ggml_cgraph * cgraph
) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    const int pmode = spasm_profile_mode();
    const bool prof = (pmode == 1);
    const bool prof_fast = (pmode == 2);
    double t_graph_start = prof_fast ? now_us() : 0.0;
    static double prof_fast_prev_end = 0.0;
    uint32_t d_graph_start = bctx->pending_dispatches;
    uint32_t c_graph_start = bctx->concurrent_dispatches;
    double op_us[GGML_OP_COUNT];
    uint32_t op_cnt[GGML_OP_COUNT];
    uint32_t op_disp[GGML_OP_COUNT];
    if (prof) {
        memset(op_us, 0, sizeof(op_us));
        memset(op_cnt, 0, sizeof(op_cnt));
        memset(op_disp, 0, sizeof(op_disp));
    }

    bctx->next_no_barrier = false;
    bctx->q8_1_valid      = false;
    bctx->q8_1_glu_valid  = false;
    bctx->moe_tiles_valid = false;

    const bool use_replay = (!prof) && (n_nodes > 0) && spasm_graph_replay_enabled();
    const uint64_t cur_scratch_gen    = bctx->scratch_gen;
    const uint64_t cur_buf_free_gen   = bctx->dev_ctx->buf_free_gen;
    const uint64_t cur_kpool_inval_gen = bctx->dev_ctx->kpool_inval_gen;
    uint64_t graph_hash_lo = 0ULL;
    uint64_t graph_hash_hi = 0ULL;
    bool     have_graph_hash = false;

    if (use_replay) {
        struct spasm_graph_cache_entry * hit = NULL;
        /* O(1) fast path: unchanged non-zero cgraph->uid */
        if (cgraph->uid != 0ULL) {
            for (uint32_t ci = 0; ci < SPASM_GRAPH_CACHE_SLOTS; ci++) {
                struct spasm_graph_cache_entry * e = &bctx->graph_cache[ci];
                if (e->cmdbuf != NULL &&
                    e->uid == cgraph->uid &&
                    e->n_nodes == n_nodes &&
                    e->scratch_gen == cur_scratch_gen &&
                    e->buf_free_gen == cur_buf_free_gen &&
                    e->kpool_inval_gen == cur_kpool_inval_gen) {
                    hit = e;
                    break;
                }
            }
        }
        /* Structural + VA + op_params 128-bit hash lookup when uid is 0 or changed */
        if (hit == NULL) {
            spasm_hash_cgraph(cgraph, &graph_hash_lo, &graph_hash_hi);
            have_graph_hash = true;
            for (uint32_t ci = 0; ci < SPASM_GRAPH_CACHE_SLOTS; ci++) {
                struct spasm_graph_cache_entry * e = &bctx->graph_cache[ci];
                if (e->cmdbuf != NULL &&
                    e->n_nodes == n_nodes &&
                    e->hash_lo == graph_hash_lo &&
                    e->hash_hi == graph_hash_hi &&
                    e->scratch_gen == cur_scratch_gen &&
                    e->buf_free_gen == cur_buf_free_gen &&
                    e->kpool_inval_gen == cur_kpool_inval_gen) {
                    hit = e;
                    if (cgraph->uid != 0ULL) {
                        e->uid = cgraph->uid;
                    }
                    break;
                }
            }
        }
        if (hit != NULL) {
            hit->last_use = ++bctx->graph_cache_clock;
            if (hit->inval_kpool) {
                bctx->dev_ctx->kpool_inval_gen++;
                for (uint32_t ks = 0; ks < bctx->kpool_shadow_count; ks++) {
                    bctx->kpool_shadows[ks].valid = false;
                }
            }
            if (bctx->pending_dispatches + hit->n_dispatches >= SPASM_RING_FLUSH_THRESHOLD) {
                spasm_status sync_st = spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
                if (sync_st != SPASM_OK) {
                    fprintf(stderr, "ggml-spasm: pre-replay sync failed (%d): %s\n",
                            (int)sync_st, spasm_last_error());
                    return GGML_STATUS_FAILED;
                }
                bctx->pending_dispatches = 0;
                bctx->sync_gen++;
            }
            spasm_status rst = spasm_queue_replay(bctx->queue, hit->cmdbuf);
            if (rst == SPASM_OK) {
                hit->last_replay_sync_gen    = bctx->sync_gen;
                bctx->pending_dispatches    += hit->n_dispatches;
                bctx->concurrent_dispatches += hit->n_concurrent;
                if (prof_fast) {
                    double t_submit = now_us() - t_graph_start;
                    spasm_backend_synchronize(backend);
                    double now = now_us();
                    double t_total = now - t_graph_start;
                    double gap = prof_fast_prev_end > 0.0 ? (t_graph_start - prof_fast_prev_end) : 0.0;
                    prof_fast_prev_end = now;
                    fprintf(stderr, "SPASM_FAST graph nodes=%d dispatches=%u concurrent=%u submit=%.1f us gpu_total=%.1f us gap=%.1f us replay=1\n",
                            n_nodes, hit->n_dispatches, hit->n_concurrent, t_submit, t_total, gap);
                }
                return GGML_STATUS_SUCCESS;
            }
        }
    }

    bool capturing = false;
    if (use_replay && spasm_queue_capture_begin(bctx->queue) == SPASM_OK) {
        capturing = true;
    }

    bctx->graph_skip_replay_capture = false;
    bctx->graph_inval_kpool         = false;
    for (uint32_t ks = 0; ks < bctx->kpool_shadow_count; ks++) {
        bctx->kpool_shadows[ks].n_dirty_srcs = 0u;
    }

    struct spasm_hazard_state haz;
    haz.n_writes = 0;
    haz.n_reads  = 0;
    bctx->batch_doorbell  = !prof;

    ref_table_reset(bctx, n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        struct ggml_tensor * t = ggml_graph_node(cgraph, i);
        ref_table_set_node(bctx, t, i);
        bool view_in_src = false;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t->src[s]) {
                ref_table_inc(bctx, t->src[s]);
                if (t->src[s] == t->view_src) {
                    view_in_src = true;
                }
            }
        }
        if (t->view_src && !view_in_src) {
            ref_table_inc(bctx, t->view_src);
        }
    }

    uint8_t node_done_stack[8192];
    uint8_t * node_done = (n_nodes <= (int)sizeof(node_done_stack))
        ? node_done_stack
        : (uint8_t *)calloc((size_t)(n_nodes > 0 ? n_nodes : 1), 1);
    if (node_done == node_done_stack && n_nodes > 0) {
        memset(node_done, 0, (size_t)n_nodes);
    }

    struct {
        int target_idx;
        const struct ggml_tensor * src_node;
    } deferred_fusions[256];
    int n_deferred_fusions = 0;

    struct spasm_deferred_inkling deferred_ink[1536];
    int n_deferred_ink = 0;
    int16_t deferred_ink_map_stack[16384];
    int16_t * deferred_ink_map = (n_nodes <= (int)(sizeof(deferred_ink_map_stack) / sizeof(deferred_ink_map_stack[0])))
        ? deferred_ink_map_stack
        : (int16_t *)malloc((size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int16_t));
    if (deferred_ink_map && n_nodes > 0) {
        memset(deferred_ink_map, -1, (size_t)n_nodes * sizeof(int16_t));
    }

    struct spasm_qkv_prep_plan qkv_plans[256];
    int n_qkv_plans = 0;
    int16_t qkv_plan_map_stack[16384];
    int16_t * qkv_plan_map = (n_nodes <= (int)(sizeof(qkv_plan_map_stack) / sizeof(qkv_plan_map_stack[0])))
        ? qkv_plan_map_stack
        : (int16_t *)malloc((size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int16_t));
    if (qkv_plan_map && n_nodes > 0) {
        memset(qkv_plan_map, -1, (size_t)n_nodes * sizeof(int16_t));
        plan_attn_qkv_prep(bctx, cgraph, n_nodes, node_done, qkv_plans, &n_qkv_plans, 256, qkv_plan_map);
    }
    if (node_done && deferred_ink_map && n_nodes > 0) {
        plan_deferred_sink_fusions(bctx, cgraph, n_nodes, node_done,
                                   deferred_ink, &n_deferred_ink, 1536,
                                   deferred_ink_map, qkv_plan_map);
    }

    for (int i = 0; i < n_nodes; i++) {
        if (node_done && node_done[i]) {
            continue;
        }
        if (deferred_ink_map && deferred_ink_map[i] <= -2) {
            struct ggml_tensor * save_node = ggml_graph_node(cgraph, i);
            enum ggml_status cst = spasm_dflash2_save_dyn(bctx, save_node, &haz);
            if (cst != GGML_STATUS_SUCCESS) {
                if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
                if (node_done && node_done != node_done_stack) free(node_done);
                if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
                if (qkv_plan_map && qkv_plan_map != qkv_plan_map_stack) free(qkv_plan_map);
                return cst;
            }
            continue;
        }
        if (qkv_plan_map && qkv_plan_map[i] >= 0) {
            const struct spasm_qkv_prep_plan * qp = &qkv_plans[qkv_plan_map[i]];
            double qt0 = 0.0;
            if (prof) {
                spasm_backend_synchronize(backend);
                qt0 = now_us();
            } else {
                const struct ggml_tensor * fdsts[3];
                const struct ggml_tensor * fsrcs[10];
                int nd = 0, ns = 0;
                if (qp->q_out) fdsts[nd++] = qp->q_out;
                if (qp->k_dst) fdsts[nd++] = qp->k_dst;
                if (qp->v_dst) fdsts[nd++] = qp->v_dst;
                if (qp->q_in)  fsrcs[ns++] = qp->q_in;
                if (qp->q_w)   fsrcs[ns++] = qp->q_w;
                if (qp->k_in)  fsrcs[ns++] = qp->k_in;
                if (qp->k_w)   fsrcs[ns++] = qp->k_w;
                if (qp->v_in)  fsrcs[ns++] = qp->v_in;
                if (qp->k_idx) fsrcs[ns++] = qp->k_idx;
                if (qp->v_idx) fsrcs[ns++] = qp->v_idx;
                if (qp->rope_node) {
                    if (qp->rope_node->src[1]) fsrcs[ns++] = qp->rope_node->src[1];
                    if (qp->rope_node->src[2]) fsrcs[ns++] = qp->rope_node->src[2];
                }
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, nd, fsrcs, ns);
            }
            if (bctx->q8_1_valid || bctx->q8_1_glu_valid || bctx->moe_tiles_valid) {
                const struct ggml_tensor * qdsts[3] = { qp->q_out, qp->k_dst, qp->v_dst };
                struct spasm_va_range d_rng;
                for (int qd = 0; qd < 3; qd++) {
                    if (!qdsts[qd] || !tensor_va_range(qdsts[qd], &d_rng)) continue;
                    if (bctx->q8_1_valid) {
                        struct spasm_va_range q_rng = { bctx->q8_1_src_lo, bctx->q8_1_src_hi };
                        if (va_overlaps(&d_rng, &q_rng)) bctx->q8_1_valid = false;
                    }
                    if (bctx->q8_1_glu_valid) {
                        struct spasm_va_range g_rng = { bctx->q8_1_glu_src_lo, bctx->q8_1_glu_src_hi };
                        if (va_overlaps(&d_rng, &g_rng)) bctx->q8_1_glu_valid = false;
                    }
                    if (bctx->moe_tiles_valid) {
                        struct spasm_va_range m_rng = { bctx->moe_tiles_ids_lo, bctx->moe_tiles_ids_hi };
                        if (va_overlaps(&d_rng, &m_rng)) bctx->moe_tiles_valid = false;
                    }
                }
            }
            enum ggml_status qst = op_attn_qkv_prep(bctx, qp);
            bctx->next_no_barrier = false;
            if (qst != GGML_STATUS_SUCCESS) {
                if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
                if (node_done && node_done != node_done_stack) free(node_done);
                if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
                if (qkv_plan_map && qkv_plan_map != qkv_plan_map_stack) free(qkv_plan_map);
                return qst;
            }
            if (bctx->kpool_shadow_count > 0u) {
                if (qp->q_out) spasm_kpool_note_write(bctx, qp->q_out);
                if (qp->k_dst) spasm_kpool_note_write(bctx, qp->k_dst);
                if (qp->v_dst) spasm_kpool_note_write(bctx, qp->v_dst);
            }
            if (prof) {
                spasm_backend_synchronize(backend);
                double dt = now_us() - qt0;
                op_us[GGML_OP_ROPE]   += dt;
                op_cnt[GGML_OP_ROPE]  += 1u;
                op_disp[GGML_OP_ROPE] += 1u;
            }
            continue;
        }
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (node->op == GGML_OP_NONE ||
            node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }

        if (ggml_nelements(node) == 0) {
            continue;
        }

        /* Non-adjacent producer->consumer fusions (QSA & Inkling2 interleaved chains) */
        if (node->op == GGML_OP_GET_ROWS && n_deferred_fusions < 256) {
            int li_target = -1;
            if (can_fuse_get_rows_lightning_indexer(bctx, cgraph, i, n_nodes, node, &li_target)) {
                deferred_fusions[n_deferred_fusions].target_idx = li_target;
                deferred_fusions[n_deferred_fusions].src_node   = node;
                n_deferred_fusions++;
                continue;
            }
        }
        if (node->op == GGML_OP_TOP_K_MASK && n_deferred_fusions < 256) {
            int fa_target = -1;
            if (can_fuse_top_k_mask_fa(bctx, cgraph, i, n_nodes, node, &fa_target)) {
                deferred_fusions[n_deferred_fusions].target_idx = fa_target;
                deferred_fusions[n_deferred_fusions].src_node   = node;
                n_deferred_fusions++;
                continue;
            }
        }
        if (node_done && n_deferred_ink < 1536 && (!deferred_ink_map || deferred_ink_map[i] == -1)) {
            struct spasm_deferred_inkling def_e;
            int sk[20], n_sk = 0;
            bool matched_def = false;
            if (node->op == GGML_OP_MUL || node->op == GGML_OP_L2_NORM) {
                matched_def = can_fuse_l2_norm_clip_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
            } else if (node->op == GGML_OP_CONCAT) {
                if (can_fuse_inkling_conv_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk)) {
                    matched_def = true;
                } else {
                    matched_def = can_fuse_ssm_conv_state_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
                }
            } else if (node->op == GGML_OP_PAD) {
                matched_def = can_fuse_inkling_rel_bias_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
            } else if (node->op == GGML_OP_SCALE) {
                matched_def = can_fuse_situ_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
                if (!matched_def) {
                    matched_def = can_fuse_logit_softcap_def(bctx, cgraph, i, n_nodes, node_done, node, &def_e, sk, &n_sk);
                }
            } else if (node->op == GGML_OP_CONT && n_deferred_ink + 2 <= 1536) {
                struct spasm_deferred_inkling def_down, def_apply;
                int sk_cc[10], n_sk_cc = 0;
                if (can_fuse_inkling_ctrl_cont_def(bctx, cgraph, i, n_nodes, node_done, node, &def_down, &def_apply, sk_cc, &n_sk_cc)) {
                    for (int k = 0; k < n_sk_cc; k++) {
                        node_done[sk_cc[k]] = 1u;
                    }
                    if (deferred_ink_map) {
                        deferred_ink_map[def_down.target_idx]  = (int16_t)n_deferred_ink;
                        deferred_ink_map[def_apply.target_idx] = (int16_t)(n_deferred_ink + 1);
                    }
                    deferred_ink[n_deferred_ink++] = def_down;
                    deferred_ink[n_deferred_ink++] = def_apply;
                    continue;
                }
            }
            if (matched_def) {
                for (int k = 0; k < n_sk; k++) {
                    node_done[sk[k]] = 1u;
                }
                if (deferred_ink_map) {
                    deferred_ink_map[def_e.target_idx] = (int16_t)n_deferred_ink;
                }
                deferred_ink[n_deferred_ink++] = def_e;
                continue;
            }
        }

        const struct ggml_tensor * fused_li_gr  = NULL;
        const struct ggml_tensor * fused_fa_tkm = NULL;
        int di_idx = (deferred_ink_map && n_deferred_ink > 0) ? (int)deferred_ink_map[i] : -1;
        if (node->op == GGML_OP_LIGHTNING_INDEXER || node->op == GGML_OP_FLASH_ATTN_EXT) {
            for (int df = 0; df < n_deferred_fusions; df++) {
                if (deferred_fusions[df].target_idx == i) {
                    if (node->op == GGML_OP_LIGHTNING_INDEXER) {
                        fused_li_gr = deferred_fusions[df].src_node;
                    } else {
                        fused_fa_tkm = deferred_fusions[df].src_node;
                    }
                    break;
                }
            }
        }

        double t0 = 0.0;
        uint32_t d0 = bctx->pending_dispatches;
        if (prof) {
            spasm_backend_synchronize(backend);
            d0 = bctx->pending_dispatches;
            t0 = now_us();
        }

        struct ggml_tensor * fused_add_out = NULL;
        struct ggml_tensor * fused_norm = NULL;
        struct ggml_tensor * fused_next = NULL;
        struct ggml_tensor * fused_ids  = NULL;
        const struct ggml_tensor * fused_w = NULL;
        const struct ggml_tensor * fused_a = NULL;
        const struct ggml_tensor * fused_b = NULL;
        const struct ggml_tensor * fused_c = NULL;
        const struct ggml_tensor * fused_rope = NULL;
        const struct ggml_tensor * fused_idx  = NULL;
        float    fused_scale = 1.0f;
        float    fused_cmin  = 0.0f;
        float    fused_cmax  = 0.0f;
        uint32_t fused_mode  = 0u;
        int fused_last_idx = i;
        int fused_skip_idx = -1;
        const struct ggml_tensor * add_chain_srcs[8];
        int add_chain_count = 0;
        struct ggml_tensor * add_chain_dst = NULL;
        int add_chain_last_idx = i;

        const bool fuse_add_rms = (di_idx < 0) && (node->op == GGML_OP_ADD) &&
            can_fuse_add_rms_norm_mul(bctx, cgraph, i, n_nodes, node, &fused_add_out, &fused_c, &fused_norm, &fused_next, &fused_w, &fused_last_idx);
        const bool fuse_gdn_gate = (di_idx < 0) && (!fuse_add_rms) && (node->op == GGML_OP_ADD) &&
            can_fuse_gdn_gate(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_c, &fused_next, &fused_last_idx);
        const bool fuse_topk_postsm = (di_idx < 0) && (!fuse_add_rms) && (!fuse_gdn_gate) &&
            (node->op == GGML_OP_ADD || node->op == GGML_OP_ARGSORT) &&
            can_fuse_topk_moe_postsm(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_ids, &fused_next, &fused_mode, &fused_last_idx);
        const bool fuse_topk_presm = (node->op == GGML_OP_SOFT_MAX) &&
            can_fuse_topk_moe_presm(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_ids, &fused_next, &fused_mode, &fused_cmin, &fused_cmax, &fused_last_idx);
        uint32_t fused_topk_flags = 0u;
        int topk_sig_skips[7];
        int n_topk_sig_skips = 0;
        const bool fuse_topk_sig = (di_idx < 0) && (node->op == GGML_OP_UNARY) &&
            can_fuse_topk_moe_sigmoid(bctx, cgraph, i, n_nodes, node_done, node, &fused_a, &fused_b, &fused_ids, &fused_next, &fused_mode, &fused_topk_flags, &fused_cmin, &fused_cmax, topk_sig_skips, &n_topk_sig_skips);
        const bool fuse_add_n = (di_idx < 0) && (!fuse_add_rms) && (!fuse_gdn_gate) && (!fuse_topk_postsm) && (node->op == GGML_OP_ADD) &&
            can_fuse_add_chain(bctx, cgraph, i, n_nodes, node, add_chain_srcs, &add_chain_count, &add_chain_dst, &add_chain_last_idx);
        const bool fuse_rms_rope = (node->op == GGML_OP_RMS_NORM) &&
            can_fuse_rms_rope_set_rows(bctx, cgraph, i, n_nodes, node_done, node, &fused_w, &fused_rope, &fused_idx, &fused_next, &fused_last_idx, &fused_skip_idx);
        const bool fuse_rms_add_rms = (!fuse_rms_rope) && (node->op == GGML_OP_RMS_NORM) &&
            can_fuse_rms_add_rms(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_add_out, &fused_c, &fused_norm, &fused_next, &fused_w, &fused_last_idx);
        const bool fuse_rms = (!fuse_rms_rope) && (!fuse_rms_add_rms) && (node->op == GGML_OP_RMS_NORM) &&
            can_fuse_rms_norm_mul(bctx, cgraph, i, n_nodes, node, &fused_next, &fused_w, &fused_scale, &fused_last_idx);
        const bool fuse_rms_scale = (!fuse_rms_rope) && (!fuse_rms_add_rms) && (!fuse_rms) && (node->op == GGML_OP_RMS_NORM) &&
            can_fuse_rms_norm_scale(bctx, cgraph, i, n_nodes, node, &fused_next, &fused_scale, &fused_last_idx);
        const bool fuse_rope_sr = (node->op == GGML_OP_ROPE) &&
            can_fuse_rope_set_rows(bctx, cgraph, i, n_nodes, node_done, node, &fused_idx, &fused_next, &fused_skip_idx);
        const bool fuse_ssm_silu = (node->op == GGML_OP_SSM_CONV) &&
            can_fuse_ssm_conv_silu(bctx, cgraph, i, n_nodes, node, &fused_next, &fused_last_idx);
        bool fuse_scale_write = true;
        const bool fuse_scale_silu = (di_idx < 0) && (node->op == GGML_OP_SCALE) &&
            can_fuse_scale_silu_q8_1(bctx, cgraph, i, n_nodes, node, &fused_next, &fused_scale, &fuse_scale_write, &fused_last_idx);
        const bool fuse_unary_mul = (!fuse_topk_sig) && (node->op == GGML_OP_UNARY) &&
            can_fuse_unary_mul(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_c, &fused_next, &fused_mode, &fused_last_idx);
        const bool fuse_unary_hc_post = (!fuse_topk_sig) && (!fuse_unary_mul) && (node->op == GGML_OP_UNARY) &&
            can_fuse_unary_hc_post(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_next, &fused_scale, &fused_last_idx);
        const bool fuse_mul_add_n = (di_idx < 0) && (node->op == GGML_OP_MUL) &&
            can_fuse_mul_add_n(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_b, &fused_next, &fused_last_idx);
        const bool fuse_fwht_sr = (node->op == GGML_OP_MUL_MAT) &&
            can_fuse_fwht_set_rows(bctx, cgraph, i, n_nodes, node_done, node, &fused_idx, &fused_next, &fused_skip_idx);
        const bool fuse_mm_add = (!fuse_fwht_sr) && (node->op == GGML_OP_MUL_MAT) &&
            can_fuse_mul_mat_add(bctx, cgraph, i, n_nodes, node, &fused_b, &fused_next, &fused_last_idx);
        const bool fuse_mmid_add_id = (node->op == GGML_OP_MUL_MAT_ID) &&
            can_fuse_mul_mat_id_add_id(bctx, cgraph, i, n_nodes, node, &fused_b, &fused_next, &fused_last_idx);
        const bool fuse_mmid_mul = (!fuse_mmid_add_id) && (node->op == GGML_OP_MUL_MAT_ID) &&
            can_fuse_mul_mat_id_mul(bctx, cgraph, i, n_nodes, node, &fused_b, &fused_next, &fused_last_idx);
        const bool fuse_gdn_cpy = (node->op == GGML_OP_GATED_DELTA_NET) &&
            can_fuse_gdn_cpy(bctx, cgraph, i, n_nodes, node_done, node, &fused_next, &fused_skip_idx);
        bool fuse_fa_gate = (node->op == GGML_OP_FLASH_ATTN_EXT) &&
            can_fuse_fa_output_gate(bctx, cgraph, i, n_nodes, node, &fused_a, &fused_next, &fused_last_idx);
        if (fuse_fa_gate && fused_fa_tkm != NULL) {
            struct spasm_va_range r_fn, r_ts;
            if (tensor_va_range(fused_next, &r_fn)) {
                for (int s = 0; s < 5; s++) {
                    if (fused_fa_tkm->src[s] && tensor_va_range(fused_fa_tkm->src[s], &r_ts) &&
                        va_overlaps(&r_fn, &r_ts)) {
                        fuse_fa_gate = false;
                        break;
                    }
                }
            }
        }

        if (!prof) {
            if (fuse_add_rms) {
                const struct ggml_tensor * fdsts[2] = { fused_add_out, fused_next };
                const struct ggml_tensor * fsrcs[4] = { node->src[0], node->src[1], fused_w, fused_c };
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, fused_c ? 4 : 3);
            } else if (fuse_gdn_gate) {
                const struct ggml_tensor * fsrcs[3] = { fused_a, fused_b, fused_c };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 3);
            } else if (fuse_topk_presm || fuse_topk_postsm || fuse_topk_sig) {
                const struct ggml_tensor * fdsts[2] = { fused_ids, fused_next };
                const struct ggml_tensor * fsrcs[2] = { fused_a, fused_b };
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, fused_b ? 2 : 1);
            } else if (fuse_add_n) {
                bctx->next_no_barrier = hazard_prepare(&haz, add_chain_dst, add_chain_srcs, add_chain_count);
            } else if (fuse_rms_rope) {
                const struct ggml_tensor * fsrcs[5];
                int n_fsrcs = 0;
                fsrcs[n_fsrcs++] = node->src[0];
                if (fused_w) fsrcs[n_fsrcs++] = fused_w;
                if (fused_rope) {
                    if (fused_rope->src[1]) fsrcs[n_fsrcs++] = fused_rope->src[1];
                    if (fused_rope->src[2]) fsrcs[n_fsrcs++] = fused_rope->src[2];
                }
                if (fused_idx) fsrcs[n_fsrcs++] = fused_idx;
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, n_fsrcs);
            } else if (fuse_rope_sr) {
                const struct ggml_tensor * fsrcs[4];
                int n_fsrcs = 0;
                fsrcs[n_fsrcs++] = node->src[0];
                if (node->src[1]) fsrcs[n_fsrcs++] = node->src[1];
                if (node->src[2]) fsrcs[n_fsrcs++] = node->src[2];
                fsrcs[n_fsrcs++] = fused_idx;
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, n_fsrcs);
            } else if (fuse_rms_add_rms) {
                const struct ggml_tensor * fdsts[2] = { fused_add_out, fused_next };
                const struct ggml_tensor * fsrcs[5] = { node->src[0], fused_a, fused_b, fused_w, fused_c };
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, fused_c ? 5 : 4);
            } else if (fuse_rms) {
                const struct ggml_tensor * fsrcs[2] = { node->src[0], fused_w };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 2);
            } else if (fuse_rms_scale) {
                const struct ggml_tensor * fsrcs[1] = { node->src[0] };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 1);
            } else if (fuse_ssm_silu) {
                const struct ggml_tensor * fsrcs[2] = { node->src[0], node->src[1] };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 2);
            } else if (fuse_scale_silu) {
                const struct ggml_tensor * fsrcs[1] = { node->src[0] };
                if (fuse_scale_write) {
                    const struct ggml_tensor * fdsts[2] = { node, fused_next };
                    bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, 1);
                } else {
                    bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 1);
                }
            } else if (fuse_unary_mul) {
                const struct ggml_tensor * fsrcs[3] = { fused_a, fused_b, fused_c };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, fused_c ? 3 : 2);
            } else if (fuse_unary_hc_post) {
                const struct ggml_tensor * fsrcs[4] = { fused_next->src[0], fused_next->src[1], fused_a, fused_next->src[3] };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, fused_next->src[3] ? 4 : 3);
            } else if (fuse_mul_add_n) {
                const struct ggml_tensor * fsrcs[2] = { fused_a, fused_b };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 2);
            } else if (fuse_fwht_sr) {
                const struct ggml_tensor * fsrcs[2] = { node->src[1], fused_idx };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 2);
            } else if (fuse_mm_add) {
                const struct ggml_tensor * fsrcs[3] = { node->src[0], node->src[1], fused_b };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 3);
            } else if (fuse_mmid_add_id || fuse_mmid_mul) {
                const struct ggml_tensor * fsrcs[4] = { node->src[0], node->src[1], node->src[2], fused_b };
                bctx->next_no_barrier = hazard_prepare(&haz, fused_next, fsrcs, 4);
            } else if (fuse_gdn_cpy) {
                const struct ggml_tensor * fdsts[2] = { node, fused_next };
                const struct ggml_tensor * fsrcs[GGML_MAX_SRC];
                int n_fsrcs = 0;
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (node->src[s]) {
                        fsrcs[n_fsrcs++] = node->src[s];
                    }
                }
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, n_fsrcs);
            } else if (fuse_fa_gate) {
                const struct ggml_tensor * fdsts[2] = { node, fused_next };
                const struct ggml_tensor * fsrcs[GGML_MAX_SRC + 6];
                int n_fsrcs = 0;
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (node->src[s] && (fused_fa_tkm == NULL || s != 3)) {
                        fsrcs[n_fsrcs++] = node->src[s];
                    }
                }
                if (fused_fa_tkm) {
                    for (int s = 0; s < 5; s++) {
                        if (fused_fa_tkm->src[s]) {
                            fsrcs[n_fsrcs++] = fused_fa_tkm->src[s];
                        }
                    }
                }
                fsrcs[n_fsrcs++] = fused_a;
                bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, n_fsrcs);
            } else if (di_idx >= 0) {
                const struct spasm_deferred_inkling * d = &deferred_ink[di_idx];
                if (d->kind == SPASM_DEF_CLIP) {
                    const struct ggml_tensor * fsrcs[2] = { d->t[0], d->t[1] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, d->t[1] ? 2 : 1);
                } else if (d->kind == SPASM_DEF_CONV) {
                    const struct ggml_tensor * fdsts[2] = { d->t[2], node };
                    const struct ggml_tensor * fsrcs[5];
                    int n_fsrcs = 0;
                    fsrcs[n_fsrcs++] = d->t[0];
                    fsrcs[n_fsrcs++] = d->t[1];
                    fsrcs[n_fsrcs++] = d->t[3];
                    if (d->t[4]) fsrcs[n_fsrcs++] = d->t[4];
                    if (d->t[5]) fsrcs[n_fsrcs++] = d->t[5];
                    bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, n_fsrcs);
                } else if (d->kind == SPASM_DEF_SSM_CONV_STATE) {
                    const struct ggml_tensor * fdsts[2] = { d->t[2], node };
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[3] };
                    bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, 3);
                } else if (d->kind == SPASM_DEF_SSM_CONV_PREFILL) {
                    const struct ggml_tensor * fdsts[2] = { d->t[5], node };
                    const struct ggml_tensor * fsrcs[5];
                    int n_fsrcs = 0;
                    fsrcs[n_fsrcs++] = d->t[0];
                    fsrcs[n_fsrcs++] = d->t[1];
                    if (d->t[2]) fsrcs[n_fsrcs++] = d->t[2];
                    if (d->t[3]) fsrcs[n_fsrcs++] = d->t[3];
                    fsrcs[n_fsrcs++] = d->t[4];
                    bctx->next_no_barrier = hazard_prepare_multi(&haz, fdsts, 2, fsrcs, n_fsrcs);
                } else if (d->kind == SPASM_DEF_CTRL || d->kind == SPASM_DEF_SHEXP_GATE) {
                    const struct ggml_tensor * fsrcs[4] = { d->t[0], d->t[1], d->t[2], d->t[3] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 4) && ((d->u0 & 1u) == 0u);
                } else if (d->kind == SPASM_DEF_MMID_GU_SWIGLU) {
                    const struct ggml_tensor * fsrcs[4] = { d->t[0], d->t[1], d->t[2], d->t[3] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 4);
                } else if (d->kind == SPASM_DEF_DFLASH2_CONV) {
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[2] };
                    const bool use_sc = (d->u1 & 0xc0000000u) != 0u;
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 3) && !use_sc;
                } else if (d->kind == SPASM_DEF_LOGIT_SOFTCAP) {
                    const struct ggml_tensor * fsrcs[1] = { d->t[0] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 1);
                } else if (d->kind == SPASM_DEF_SOFTCAP_MMID) {
                    const struct ggml_tensor * fsrcs[3] = { node->src[0], d->t[0], node->src[2] };
                    (void)hazard_prepare(&haz, node, fsrcs, 3);
                    bctx->next_no_barrier = false;
                } else if (d->kind == SPASM_DEF_HC_WRITE_MIX) {
                    const struct ggml_tensor * fsrcs[4] = { d->t[0], d->t[1], d->t[2], d->t[3] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 4) && ((d->u0 & 1u) == 0u);
                } else if (d->kind == SPASM_DEF_HC_READ_RMS) {
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[2] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 3) && ((d->u0 & 1u) == 0u);
                } else if (d->kind == SPASM_DEF_DENSE_GU_GLU) {
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[2] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 3);
                } else if (d->kind == SPASM_DEF_CTRL_DOWN) {
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[2] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 3);
                } else if (d->kind == SPASM_DEF_REL_BIAS) {
                    const struct ggml_tensor * fsrcs[3] = { d->t[0], d->t[1], d->t[2] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, d->t[2] ? 3 : 2);
                } else if (d->kind == SPASM_DEF_CTRL_APPLY) {
                    const struct ggml_tensor * fsrcs[5] = { d->t[0], d->t[1], d->t[2], d->t[3], d->t[4] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 5) && ((d->u0 & 1u) == 0u);
                } else if (d->kind == SPASM_DEF_MIX) {
                    const struct ggml_tensor * fsrcs[2] = { d->t[0], d->t[1] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 2) && ((d->u0 & 1u) == 0u);
                } else { /* SPASM_DEF_SITU */
                    const struct ggml_tensor * fsrcs[2] = { d->t[0], d->t[1] };
                    bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, 2);
                }
            } else if (fused_li_gr != NULL) {
                const struct ggml_tensor * fsrcs[5];
                int n_fsrcs = 0;
                if (node->src[0])        fsrcs[n_fsrcs++] = node->src[0];
                if (fused_li_gr->src[0]) fsrcs[n_fsrcs++] = fused_li_gr->src[0];
                if (fused_li_gr->src[1]) fsrcs[n_fsrcs++] = fused_li_gr->src[1];
                if (node->src[2])        fsrcs[n_fsrcs++] = node->src[2];
                if (node->src[3])        fsrcs[n_fsrcs++] = node->src[3];
                bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, n_fsrcs);
            } else if (fused_fa_tkm != NULL) {
                const struct ggml_tensor * fsrcs[10];
                int n_fsrcs = 0;
                if (node->src[0]) fsrcs[n_fsrcs++] = node->src[0];
                if (node->src[1]) fsrcs[n_fsrcs++] = node->src[1];
                if (node->src[2]) fsrcs[n_fsrcs++] = node->src[2];
                if (node->src[4]) fsrcs[n_fsrcs++] = node->src[4];
                for (int s = 0; s < 5; s++) {
                    if (fused_fa_tkm->src[s]) {
                        fsrcs[n_fsrcs++] = fused_fa_tkm->src[s];
                    }
                }
                bctx->next_no_barrier = hazard_prepare(&haz, node, fsrcs, n_fsrcs);
            } else {
                const struct ggml_tensor * srcs[GGML_MAX_SRC];
                int n_srcs = 0;
                const int src_limit = (node->op == GGML_OP_CPY) ? 1 : GGML_MAX_SRC;
                for (int s = 0; s < src_limit; s++) {
                    if (node->src[s]) {
                        srcs[n_srcs++] = node->src[s];
                    }
                }
                if (node->op == GGML_OP_OPT_STEP_ADAMW) {
                    const struct ggml_tensor * odsts[3] = { node->src[0], node->src[2], node->src[3] };
                    bctx->next_no_barrier = hazard_prepare_multi(&haz, odsts, 3, srcs, n_srcs);
                } else if (node->op == GGML_OP_OPT_STEP_SGD) {
                    bctx->next_no_barrier = hazard_prepare(&haz, node->src[0], srcs, n_srcs);
                } else {
                    bctx->next_no_barrier = hazard_prepare(&haz, node, srcs, n_srcs);
                }
            }
        } else {
            bctx->next_no_barrier = false;
        }

        bctx->kpool_handled_this_node = false;
        if (bctx->q8_1_valid || bctx->q8_1_glu_valid || bctx->moe_tiles_valid) {
            struct spasm_va_range d_rng;
            const struct ggml_tensor * primary_dst =
                fuse_add_n ? add_chain_dst :
                (fuse_add_rms || fuse_rms_add_rms) ? fused_add_out :
                (fused_next != NULL) ? fused_next : node;
            if (bctx->q8_1_valid) {
                struct spasm_va_range q_rng = { bctx->q8_1_src_lo, bctx->q8_1_src_hi };
                if (tensor_va_range(primary_dst, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
                if ((fuse_add_rms || fuse_rms_add_rms) && tensor_va_range(fused_next, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
                if (fuse_scale_silu && fuse_scale_write && tensor_va_range(node, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
                if ((fuse_topk_presm || fuse_topk_postsm || fuse_topk_sig) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
                if (di_idx >= 0 && (deferred_ink[di_idx].kind == SPASM_DEF_CONV || deferred_ink[di_idx].kind == SPASM_DEF_SSM_CONV_STATE) &&
                    tensor_va_range(deferred_ink[di_idx].t[2], &d_rng) && va_overlaps(&d_rng, &q_rng)) {
                    bctx->q8_1_valid = false;
                }
            }
            if (bctx->q8_1_glu_valid) {
                struct spasm_va_range g_rng = { bctx->q8_1_glu_src_lo, bctx->q8_1_glu_src_hi };
                if (tensor_va_range(primary_dst, &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
                if ((fuse_add_rms || fuse_rms_add_rms) && tensor_va_range(fused_next, &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
                if (fuse_scale_silu && fuse_scale_write && tensor_va_range(node, &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
                if ((fuse_topk_presm || fuse_topk_postsm || fuse_topk_sig) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
                if (di_idx >= 0 && (deferred_ink[di_idx].kind == SPASM_DEF_CONV || deferred_ink[di_idx].kind == SPASM_DEF_SSM_CONV_STATE) &&
                    tensor_va_range(deferred_ink[di_idx].t[2], &d_rng) && va_overlaps(&d_rng, &g_rng)) {
                    bctx->q8_1_glu_valid = false;
                }
            }
            if (bctx->moe_tiles_valid) {
                struct spasm_va_range m_rng = { bctx->moe_tiles_ids_lo, bctx->moe_tiles_ids_hi };
                if (tensor_va_range(primary_dst, &d_rng) && va_overlaps(&d_rng, &m_rng)) {
                    bctx->moe_tiles_valid = false;
                }
                if ((fuse_add_rms || fuse_rms_add_rms) && tensor_va_range(fused_next, &d_rng) && va_overlaps(&d_rng, &m_rng)) {
                    bctx->moe_tiles_valid = false;
                }
                if ((fuse_topk_presm || fuse_topk_postsm || fuse_topk_sig) && tensor_va_range(fused_ids, &d_rng) && va_overlaps(&d_rng, &m_rng)) {
                    bctx->moe_tiles_valid = false;
                }
            }
        }

        enum ggml_status st = GGML_STATUS_SUCCESS;
        if (di_idx >= 0) {
            const struct spasm_deferred_inkling * d = &deferred_ink[di_idx];
            if (d->kind == SPASM_DEF_CLIP) {
                st = op_l2_norm_clip_f32(bctx, d->t[0], d->t[1], node, d->f[0], d->f[1]);
            } else if (d->kind == SPASM_DEF_CONV) {
                st = op_inkling_conv_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], d->t[4], d->t[5], node, d->f[0], d->u0);
            } else if (d->kind == SPASM_DEF_SSM_CONV_STATE) {
                st = op_ssm_conv_state_silu_f32(bctx, d->t[0], d->t[1], d->t[3], (struct ggml_tensor *)d->t[2], node, d->u0);
            } else if (d->kind == SPASM_DEF_SSM_CONV_PREFILL) {
                st = op_ssm_conv_prefill_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], d->t[4], (struct ggml_tensor *)d->t[5], node, d->u0);
            } else if (d->kind == SPASM_DEF_DFLASH2_CONV) {
                st = op_dflash2_conv_f32(bctx, d->t[0], d->t[1], d->t[2], node, d->u0, d->u1);
            } else if (d->kind == SPASM_DEF_SHEXP_GATE) {
                st = op_shared_expert_gate_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], node, (d->u0 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_MMID_GU_SWIGLU) {
                st = op_mul_mat_id_gate_up_swiglu(bctx, d->t[0], d->t[1], d->t[2], d->t[3], node, (d->u0 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_LOGIT_SOFTCAP) {
                st = op_logit_softcap_f32(bctx, d->t[0], node, d->f[0], d->f[1], d->u0);
            } else if (d->kind == SPASM_DEF_SOFTCAP_MMID) {
                st = op_mul_mat_id_softcap(bctx, node, d->t[0], d->f[0], d->f[1], d->u0);
            } else if (d->kind == SPASM_DEF_HC_WRITE_MIX) {
                st = op_hc_write_mix_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], node, (d->u0 & 1u) != 0u, d->u1);
            } else if (d->kind == SPASM_DEF_HC_READ_RMS) {
                st = op_hc_read_rms_norm_mul_f32(bctx, d->t[0], d->t[1], d->t[2], node, d->f[0], (d->u0 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_DENSE_GU_GLU) {
                st = op_mul_mat_gate_up_glu_t16(bctx, d->t[0], d->t[1], d->t[2], node, d->u0, (d->u1 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_CTRL) {
                st = op_inkling_ctrl_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], node, (d->u0 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_CTRL_DOWN) {
                st = op_inkling_ctrl_down_f32(bctx, d->t[0], d->t[1], d->t[2], node, d->f[0]);
            } else if (d->kind == SPASM_DEF_CTRL_APPLY) {
                st = op_inkling_ctrl_apply_f32(bctx, d->t[0], d->t[1], d->t[2], d->t[3], d->t[4], node, (d->u0 & 1u) != 0u);
            } else if (d->kind == SPASM_DEF_REL_BIAS) {
                st = op_inkling_rel_bias_f32(bctx, d->t[0], d->t[1], d->t[2], node);
            } else if (d->kind == SPASM_DEF_MIX) {
                st = op_inkling_mix_f32(bctx, d->t[0], d->t[1], node, d->f[0], (d->u0 & 1u) != 0u, (d->u0 & 2u) != 0u);
            } else { /* SPASM_DEF_SITU */
                st = op_situ_f32(bctx, d->t[0], d->t[1], node, d->f[0], d->f[1], d->f[2], d->f[3]);
            }
        } else switch (node->op) {
            case GGML_OP_MUL_MAT:
                if (fuse_fwht_sr) {
                    st = op_fwht_set_rows_q8_0(bctx, node->src[1], fused_idx, fused_next,
                                               (uint32_t)node->src[0]->ne[0], (uint32_t)fused_idx->ne[0]);
                    if (fused_skip_idx >= 0 && node_done) {
                        node_done[fused_skip_idx] = 1u;
                    }
                } else if (fuse_mm_add) {
                    st = op_mul_mat_ex(bctx, node, fused_next, fused_b);
                    i = fused_last_idx;
                } else {
                    st = op_mul_mat(bctx, node);
                }
                break;

            case GGML_OP_MUL_MAT_ID:
                if (fuse_mmid_add_id) {
                    st = op_mul_mat_id_ex(bctx, node, fused_next, fused_b, NULL, NULL);
                    i = fused_last_idx;
                } else if (fuse_mmid_mul) {
                    st = op_mul_mat_id_ex(bctx, node, fused_next, NULL, fused_b, NULL);
                    i = fused_last_idx;
                } else {
                    st = op_mul_mat_id(bctx, node);
                }
                break;

            case GGML_OP_ADD:
                if (fuse_add_rms) {
                    st = op_add_rms_norm_mul(bctx, node, fused_add_out, fused_c, fused_norm, fused_w, fused_next);
                    i = fused_last_idx;
                } else if (fuse_gdn_gate) {
                    st = op_gdn_gate(bctx, fused_a, fused_b, fused_c, fused_next);
                    i = fused_last_idx;
                } else if (fuse_topk_postsm) {
                    st = op_topk_moe(bctx, fused_a, fused_b, fused_ids, fused_next, fused_mode, 1u | 4u, 0.0f, 0.0f);
                    i = fused_last_idx;
                } else if (fuse_add_n) {
                    st = op_add_n_f32(bctx, add_chain_srcs, add_chain_count, add_chain_dst);
                    i = add_chain_last_idx;
                } else {
                    st = op_binary_f32(bctx, node, SPASM_KD(bctx, "binary_f32", "OP=add"));
                }
                break;

            case GGML_OP_ADD_ID:
                st = op_add_id_f32(bctx, node);
                break;

            case GGML_OP_SUB:
                st = op_binary_f32(bctx, node, SPASM_KD(bctx, "binary_f32", "OP=sub"));
                break;

            case GGML_OP_MUL:
                if (fuse_mul_add_n) {
                    st = op_weighted_sum(bctx, fused_a, fused_b, fused_next);
                    i = fused_last_idx;
                } else {
                    st = op_binary_f32(bctx, node, SPASM_KD(bctx, "binary_f32", "OP=mul"));
                }
                break;

            case GGML_OP_DIV:
                st = op_binary_f32(bctx, node, SPASM_KD(bctx, "binary_f32", "OP=div"));
                break;

            case GGML_OP_SQRT:
                st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=sqrt"));
                break;

            case GGML_OP_LOG:
                st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=log"));
                break;

            case GGML_OP_PAD:
                st = op_pad_f32(bctx, node);
                break;

            case GGML_OP_CLAMP:
                st = op_clamp_f32(bctx, node);
                break;

            case GGML_OP_REPEAT:
                st = op_repeat(bctx, node);
                break;

            case GGML_OP_SUM_ROWS:
                st = op_sum_rows_f32(bctx, node);
                break;

            case GGML_OP_MEAN:
                st = op_mean_f32(bctx, node);
                break;

            case GGML_OP_SUM:
                st = op_sum_all(bctx, node);
                break;

            case GGML_OP_ARGMAX:
                st = op_argmax_f32(bctx, node);
                break;

            case GGML_OP_COUNT_EQUAL:
                st = op_count_equal_i32(bctx, node);
                break;

            case GGML_OP_TOP_K_MASK:
                st = op_top_k_mask(bctx, node);
                break;

            case GGML_OP_DIAG:
                st = op_diag(bctx, node);
                break;

            case GGML_OP_ROLL:
                st = op_roll_f32(bctx, node);
                break;

            case GGML_OP_SET:
                st = op_set(bctx, node);
                break;

            case GGML_OP_ACC:
                st = op_acc_f32(bctx, node);
                break;

            case GGML_OP_OUT_PROD:
                st = op_out_prod(bctx, node);
                break;

            case GGML_OP_SQR:
                st = op_unary_ext(bctx, node, 22u, 0.0f, 0.0f, 0.0f, 0.0f);
                break;

            case GGML_OP_SIN:
                st = op_unary_ext(bctx, node, 23u, 0.0f, 0.0f, 0.0f, 0.0f);
                break;

            case GGML_OP_COS:
                st = op_unary_ext(bctx, node, 24u, 0.0f, 0.0f, 0.0f, 0.0f);
                break;

            case GGML_OP_LEAKY_RELU: {
                float neg_slope = 0.0f;
                memcpy(&neg_slope, node->op_params, sizeof(float));
                st = op_unary_ext(bctx, node, 25u, neg_slope, 0.0f, 0.0f, 0.0f);
                break;
            }

            case GGML_OP_ARGSORT:
                if (fuse_topk_postsm) {
                    st = op_topk_moe(bctx, fused_a, NULL, fused_ids, fused_next, fused_mode, 4u, 0.0f, 0.0f);
                    i = fused_last_idx;
                } else {
                    st = op_argsort_f32(bctx, node);
                }
                break;

            case GGML_OP_ARANGE:
                st = op_arange_f32(bctx, node);
                break;

            case GGML_OP_TOP_K:
                st = op_top_k_f32(bctx, node);
                break;

            case GGML_OP_SCALE:
                if (fuse_scale_silu) {
                    st = op_scale_silu_q8_1(bctx, node, fused_next, fused_scale, fuse_scale_write);
                    i = fused_last_idx;
                } else {
                    st = op_scale_f32(bctx, node);
                }
                break;

            case GGML_OP_UNARY: {
                if (fuse_topk_sig) {
                    st = op_topk_moe(bctx, fused_a, fused_b, fused_ids, fused_next, fused_mode, fused_topk_flags, fused_cmin, fused_cmax);
                    for (int k = 0; k < n_topk_sig_skips; k++) {
                        node_done[topk_sig_skips[k]] = 1u;
                    }
                } else if (fuse_unary_mul) {
                    st = op_unary_mul(bctx, fused_a, fused_b, fused_c, fused_next, fused_mode);
                    i = fused_last_idx;
                } else if (fuse_unary_hc_post) {
                    st = op_dsv4_hc_post_f32_ex(bctx, fused_next, fused_a, fused_scale, true);
                    i = fused_last_idx;
                } else {
                    enum ggml_unary_op uop = ggml_get_unary_op(node);
                    const bool all_f32 = (node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32);
                    if (all_f32 && uop == GGML_UNARY_OP_SILU) {
                        st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=silu"));
                    } else if (all_f32 && uop == GGML_UNARY_OP_SIGMOID) {
                        st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=sigmoid"));
                    } else if (all_f32 && uop == GGML_UNARY_OP_SOFTPLUS) {
                        st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=softplus"));
                    } else if (all_f32 && uop == GGML_UNARY_OP_TANH) {
                        st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=tanh"));
                    } else if (all_f32 && uop == GGML_UNARY_OP_GELU) {
                        st = op_unary_f32(bctx, node, SPASM_KD(bctx, "unary_f32", "OP=gelu"));
                    } else {
                        int ext_id = unary_op_to_ext_id(uop);
                        if (ext_id < 0) {
                            fprintf(stderr, "ggml-spasm: unsupported unary op %s\n", ggml_op_desc(node));
                            if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
                            if (node_done && node_done != node_done_stack) free(node_done);
                            if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
                            return GGML_STATUS_FAILED;
                        }
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        if (uop == GGML_UNARY_OP_XIELU) {
                            memcpy(&p0, (const float *)node->op_params + 1, sizeof(float));
                            memcpy(&p1, (const float *)node->op_params + 2, sizeof(float));
                            memcpy(&p2, (const float *)node->op_params + 3, sizeof(float));
                            memcpy(&p3, (const float *)node->op_params + 4, sizeof(float));
                        }
                        st = op_unary_ext(bctx, node, (uint32_t)ext_id, p0, p1, p2, p3);
                    }
                }
                break;
            }

            case GGML_OP_CONCAT:
                st = op_concat(bctx, node);
                break;

            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_DUP:
                st = op_cpy(bctx, node);
                break;

            case GGML_OP_RMS_NORM:
                if (fuse_rms_rope) {
                    st = op_rope_fused(bctx, node->src[0], node, fused_w, fused_rope, fused_next, fused_idx);
                    if (fused_skip_idx >= 0 && node_done) {
                        node_done[fused_skip_idx] = 1u;
                    }
                    i = fused_last_idx;
                } else if (fuse_rms_add_rms) {
                    st = op_rms_add_rms_q8_1_r35(bctx, node, fused_a, fused_b, fused_add_out, fused_c, fused_norm, fused_w, fused_next);
                    i = fused_last_idx;
                } else if (fuse_rms) {
                    st = op_rms_norm_mul(bctx, node, fused_w, fused_next, fused_scale);
                    i = fused_last_idx;
                } else if (fuse_rms_scale) {
                    st = op_norm_f32_ex(bctx, node, fused_next, SPASM_K(bctx, "rms_norm_f32"), fused_scale);
                    i = fused_last_idx;
                } else {
                    st = op_norm_f32(bctx, node, SPASM_K(bctx, "rms_norm_f32"));
                }
                break;

            case GGML_OP_L2_NORM:
                st = op_norm_f32(bctx, node, SPASM_K(bctx, "l2_norm_f32"));
                break;

            case GGML_OP_NORM:
                st = op_layernorm_f32(bctx, node);
                break;

            case GGML_OP_SOFT_MAX:
                if (fuse_topk_presm) {
                    st = op_topk_moe(bctx, fused_a, NULL, fused_ids, fused_next, fused_mode, 2u | 8u, fused_cmin, fused_cmax);
                    i = fused_last_idx;
                } else {
                    st = op_soft_max(bctx, node);
                }
                break;

            case GGML_OP_GET_ROWS:
                st = op_get_rows(bctx, node);
                break;

            case GGML_OP_SET_ROWS:
                st = op_set_rows(bctx, node);
                break;

            case GGML_OP_GLU: {
                enum ggml_glu_op gop = ggml_get_glu_op(node);
                const bool all_f32 = (node->src[0]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32);
                const int64_t glu_total_rows = node->ne[1] * node->ne[2];
                const bool can_glu_q8_r35 =
                    SPASM_K(bctx, "glu_q8_1_w64") != NULL &&
                    all_f32 &&
                    (gop == GGML_GLU_OP_GEGLU || gop == GGML_GLU_OP_SWIGLU) &&
                    node->ne[0] >= 256 && (node->ne[0] % 32) == 0 &&
                    glu_total_rows >= 1 && glu_total_rows <= 64 && node->ne[3] == 1 &&
                    ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
                    node->src[0]->ne[1] == node->ne[1] && node->src[0]->ne[2] == node->ne[2] && node->src[0]->ne[3] == 1 &&
                    (node->src[1] == NULL || (
                        node->src[1]->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(node->src[1]) &&
                        node->src[1]->ne[0] == node->ne[0] &&
                        node->src[1]->ne[1] == node->ne[1] &&
                        node->src[1]->ne[2] == node->ne[2] &&
                        node->src[1]->ne[3] == 1));
                if (can_glu_q8_r35) {
                    if (bctx->q8_1_glu_valid) {
                        bctx->next_no_barrier = false;
                    }
                    st = op_glu_q8_1_r35(bctx, node, (gop == GGML_GLU_OP_SWIGLU) ? 2u : 1u);
                } else if (all_f32 && gop == GGML_GLU_OP_SWIGLU) {
                    st = op_swiglu(bctx, node);
                } else if (all_f32 && gop == GGML_GLU_OP_GEGLU) {
                    st = op_glu_2d(bctx, node, SPASM_K(bctx, "geglu_f32"), 0.0f, 0.0f);
                } else if (all_f32 && gop == GGML_GLU_OP_SWIGLU_OAI) {
                    float alpha = 1.702f;
                    float limit = 7.0f;
                    memcpy(&alpha, (const float *)node->op_params + 2, sizeof(float));
                    memcpy(&limit, (const float *)node->op_params + 3, sizeof(float));
                    st = op_glu_2d(bctx, node, SPASM_K(bctx, "swiglu_oai_f32"), -alpha * 1.44269504088896340736f, limit);
                } else {
                    uint32_t gid = 0u;
                    float alpha = 0.0f;
                    float limit = 0.0f;
                    switch (gop) {
                        case GGML_GLU_OP_REGLU:       gid = 0u; break;
                        case GGML_GLU_OP_GEGLU:       gid = 1u; break;
                        case GGML_GLU_OP_SWIGLU:      gid = 2u; break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            gid = 3u;
                            memcpy(&alpha, (const float *)node->op_params + 2, sizeof(float));
                            memcpy(&limit, (const float *)node->op_params + 3, sizeof(float));
                            alpha = -alpha * 1.44269504088896340736f;
                            break;
                        case GGML_GLU_OP_GEGLU_ERF:   gid = 4u; break;
                        case GGML_GLU_OP_GEGLU_QUICK: gid = 5u; break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            gid = 6u;
                            memcpy(&limit, (const float *)node->op_params + 3, sizeof(float));
                            break;
                        default:
                            fprintf(stderr, "ggml-spasm: unsupported glu op %s\n", ggml_op_desc(node));
                            if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
                            if (node_done && node_done != node_done_stack) free(node_done);
                            if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
                            return GGML_STATUS_FAILED;
                    }
                    st = op_glu_ext(bctx, node, gid, alpha, limit);
                }
                break;
            }

            case GGML_OP_FILL:
                st = op_fill(bctx, node);
                break;

            case GGML_OP_ROPE:
                if (fuse_rope_sr) {
                    st = op_rope_fused(bctx, node->src[0], NULL, NULL, node, fused_next, fused_idx);
                    if (fused_skip_idx >= 0 && node_done) {
                        node_done[fused_skip_idx] = 1u;
                    }
                } else {
                    st = op_rope(bctx, node);
                }
                break;

            case GGML_OP_SSM_CONV:
                if (fuse_ssm_silu) {
                    st = op_ssm_conv_ex(bctx, node, fused_next, true);
                    i = fused_last_idx;
                } else {
                    st = op_ssm_conv(bctx, node);
                }
                break;

            case GGML_OP_SSM_SCAN:
                st = op_ssm_scan_f32(bctx, node);
                break;

            case GGML_OP_TRI:
                st = op_tri(bctx, node);
                break;

            case GGML_OP_CUMSUM:
                st = op_cumsum_f32(bctx, node);
                break;

            case GGML_OP_SOLVE_TRI:
                st = op_solve_tri_f32(bctx, node);
                break;

            case GGML_OP_RWKV_WKV6:
                st = op_rwkv_wkv6_f32(bctx, node);
                break;

            case GGML_OP_GATED_LINEAR_ATTN:
                st = op_gla_f32(bctx, node);
                break;

            case GGML_OP_RWKV_WKV7:
                st = op_rwkv_wkv7_f32(bctx, node);
                break;

            case GGML_OP_DSV4_HC_COMB:
                st = op_dsv4_hc_comb_f32(bctx, node);
                break;

            case GGML_OP_DSV4_HC_PRE:
                st = op_dsv4_hc_pre_f32(bctx, node);
                break;

            case GGML_OP_DSV4_HC_POST:
                st = op_dsv4_hc_post_f32(bctx, node);
                break;

            case GGML_OP_LIGHTNING_INDEXER:
                st = op_lightning_indexer_ex(
                    bctx, node,
                    fused_li_gr ? fused_li_gr->src[0] : NULL,
                    fused_li_gr ? fused_li_gr->src[1] : NULL
                );
                break;

            case GGML_OP_IM2COL:
                st = op_im2col(bctx, node);
                break;

            case GGML_OP_IM2COL_3D:
                st = op_im2col_3d(bctx, node);
                break;

            case GGML_OP_COL2IM_1D:
                st = op_col2im_1d(bctx, node);
                break;

            case GGML_OP_CONV_2D:
                st = op_conv_2d(bctx, node);
                break;

            case GGML_OP_CONV_3D:
                st = op_conv_3d(bctx, node);
                break;

            case GGML_OP_CONV_2D_DW:
                st = op_conv_2d_dw(bctx, node);
                break;

            case GGML_OP_CONV_TRANSPOSE_1D:
                st = op_conv_transpose_1d(bctx, node);
                break;

            case GGML_OP_CONV_TRANSPOSE_2D:
                st = op_conv_transpose_2d(bctx, node);
                break;

            case GGML_OP_POOL_1D:
                st = op_pool_1d(bctx, node);
                break;

            case GGML_OP_POOL_2D:
                st = op_pool_2d(bctx, node);
                break;

            case GGML_OP_GROUP_NORM:
                st = op_group_norm_f32(bctx, node);
                break;

            case GGML_OP_UPSCALE:
                st = op_upscale_f32(bctx, node);
                break;

            case GGML_OP_PAD_REFLECT_1D:
                st = op_pad_reflect_1d_f32(bctx, node);
                break;

            case GGML_OP_TIMESTEP_EMBEDDING:
                st = op_timestep_embedding_f32(bctx, node);
                break;

            case GGML_OP_GET_ROWS_BACK:
                st = op_get_rows_back(bctx, node);
                break;

            case GGML_OP_REPEAT_BACK:
                st = op_repeat_back_f32(bctx, node);
                break;

            case GGML_OP_SILU_BACK:
                st = op_silu_back(bctx, node);
                break;

            case GGML_OP_RMS_NORM_BACK:
                st = op_rms_norm_back_f32(bctx, node);
                break;

            case GGML_OP_SOFT_MAX_BACK:
                st = op_soft_max_back_f32(bctx, node);
                break;

            case GGML_OP_ROPE_BACK:
                st = op_rope_ext(bctx, node, true);
                break;

            case GGML_OP_CROSS_ENTROPY_LOSS:
                st = op_cross_entropy_loss_f32(bctx, node);
                break;

            case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
                st = op_cross_entropy_loss_back_f32(bctx, node);
                break;

            case GGML_OP_OPT_STEP_ADAMW:
                st = op_opt_step_adamw_f32(bctx, node);
                break;

            case GGML_OP_OPT_STEP_SGD:
                st = op_opt_step_sgd_f32(bctx, node);
                break;

            case GGML_OP_GATED_DELTA_NET:
                if (fuse_gdn_cpy) {
                    st = op_gated_delta_net_ex(bctx, node, tensor_va(fused_next));
                    if (node_done && fused_skip_idx >= 0) {
                        node_done[fused_skip_idx] = 1;
                    }
                } else {
                    st = op_gated_delta_net_ex(bctx, node, 0u);
                }
                break;

            case GGML_OP_FLASH_ATTN_EXT:
                if (fuse_fa_gate) {
                    st = op_flash_attn_ext_gated(bctx, node, fused_fa_tkm, fused_a, fused_next);
                    i = fused_last_idx;
                } else {
                    st = op_flash_attn_ext_ex(bctx, node, fused_fa_tkm, NULL, NULL, NULL);
                }
                break;

            default:
                fprintf(stderr, "ggml-spasm: unsupported op %s\n", ggml_op_desc(node));
                if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
                if (node_done && node_done != node_done_stack) free(node_done);
                if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
                return GGML_STATUS_FAILED;
        }

        bctx->next_no_barrier = false;

        if (bctx->kpool_shadow_count > 0u && !bctx->kpool_handled_this_node) {
            spasm_kpool_note_write(bctx, node);
            if (fused_next)    spasm_kpool_note_write(bctx, fused_next);
            if (fused_add_out) spasm_kpool_note_write(bctx, fused_add_out);
            if (fused_ids)     spasm_kpool_note_write(bctx, fused_ids);
            if (add_chain_dst) spasm_kpool_note_write(bctx, add_chain_dst);
        }

        if (st != GGML_STATUS_SUCCESS) {
            if (capturing) spasm_queue_capture_end(bctx->queue, NULL);
            if (node_done && node_done != node_done_stack) free(node_done);
            if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) free(deferred_ink_map);
            return st;
        }
        if (prof && node->op < GGML_OP_COUNT) {
            uint32_t dd = bctx->pending_dispatches - d0;
            spasm_backend_synchronize(backend);
            double dt = now_us() - t0;
            op_us[node->op] += dt;
            op_cnt[node->op] += 1;
            op_disp[node->op] += dd;
            static double slow_thresh_us = -1.0;
            if (slow_thresh_us < 0.0) {
                const char * se = getenv("SPASM_PROFILE_SLOW_US");
                slow_thresh_us = (se && se[0]) ? atof(se) : 5000.0;
            }
            if (dt > slow_thresh_us) {
                fprintf(stderr, "  SLOW op=%s name=%s type0=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] src0=[%" PRId64 ",%" PRId64 "] dispatches=%u time=%.1f us\n",
                        ggml_op_name(node->op), node->name,
                        node->src[0] ? ggml_type_name(node->src[0]->type) : "-",
                        node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                        node->src[0] ? node->src[0]->ne[0] : 0,
                        node->src[0] ? node->src[0]->ne[1] : 0,
                        dd, dt);
            }
        }
    }

    if (node_done && node_done != node_done_stack) {
        free(node_done);
    }
    if (deferred_ink_map && deferred_ink_map != deferred_ink_map_stack) {
        free(deferred_ink_map);
    }
    if (qkv_plan_map && qkv_plan_map != qkv_plan_map_stack) {
        free(qkv_plan_map);
    }

    bctx->batch_doorbell = false;
    spasm_queue_flush(bctx->queue);

    /* Any kpool slot dirtied by SET_ROWS in this graph without a subsequent kpool_sync must refresh next time */
    for (uint32_t ks = 0; ks < bctx->kpool_shadow_count; ks++) {
        if (bctx->kpool_shadows[ks].n_dirty_srcs > 0u) {
            bctx->kpool_shadows[ks].valid = false;
            bctx->kpool_shadows[ks].n_dirty_srcs = 0u;
            bctx->graph_inval_kpool = true;
            bctx->dev_ctx->kpool_inval_gen++;
        }
    }

    if (capturing) {
        spasm_cmdbuf * cb = NULL;
        if (spasm_queue_capture_end(bctx->queue, &cb) == SPASM_OK && cb != NULL) {
            if (!bctx->graph_skip_replay_capture &&
                bctx->scratch_gen == cur_scratch_gen &&
                bctx->dev_ctx->buf_free_gen == cur_buf_free_gen &&
                bctx->dev_ctx->kpool_inval_gen == cur_kpool_inval_gen) {
                if (!have_graph_hash) {
                    spasm_hash_cgraph(cgraph, &graph_hash_lo, &graph_hash_hi);
                }
                /* Pick an empty slot or LRU victim */
                uint32_t victim = 0u;
                for (uint32_t ci = 0; ci < SPASM_GRAPH_CACHE_SLOTS; ci++) {
                    if (bctx->graph_cache[ci].cmdbuf == NULL) {
                        victim = ci;
                        break;
                    }
                    if (bctx->graph_cache[ci].last_use < bctx->graph_cache[victim].last_use) {
                        victim = ci;
                    }
                }
                struct spasm_graph_cache_entry * slot = &bctx->graph_cache[victim];
                if (slot->cmdbuf != NULL) {
                    if (bctx->pending_dispatches > 0 &&
                        slot->last_replay_sync_gen != 0u &&
                        slot->last_replay_sync_gen == bctx->sync_gen) {
                        spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
                        bctx->pending_dispatches = 0;
                        bctx->sync_gen++;
                    }
                    spasm_cmdbuf_destroy(slot->cmdbuf);
                    slot->cmdbuf = NULL;
                }
                slot->uid             = cgraph->uid;
                slot->hash_lo         = graph_hash_lo;
                slot->hash_hi         = graph_hash_hi;
                slot->scratch_gen     = cur_scratch_gen;
                slot->buf_free_gen    = cur_buf_free_gen;
                slot->kpool_inval_gen = cur_kpool_inval_gen;
                slot->last_use        = ++bctx->graph_cache_clock;
                slot->last_replay_sync_gen = 0u;
                slot->n_nodes         = n_nodes;
                slot->cmdbuf          = cb;
                slot->n_dispatches    = spasm_cmdbuf_dispatch_count(cb);
                slot->n_concurrent    = bctx->concurrent_dispatches - c_graph_start;
                slot->inval_kpool     = bctx->graph_inval_kpool;
            } else {
                spasm_cmdbuf_destroy(cb);
            }
        }
    }

    if (prof_fast) {
        double t_submit = now_us() - t_graph_start;
        uint32_t n_disp = bctx->pending_dispatches - d_graph_start;
        uint32_t n_conc = bctx->concurrent_dispatches - c_graph_start;
        spasm_backend_synchronize(backend);
        double now = now_us();
        double t_total = now - t_graph_start;
        double gap = prof_fast_prev_end > 0.0 ? (t_graph_start - prof_fast_prev_end) : 0.0;
        prof_fast_prev_end = now;
        fprintf(stderr, "SPASM_FAST graph nodes=%d dispatches=%u concurrent=%u submit=%.1f us gpu_total=%.1f us gap=%.1f us replay=0\n",
                n_nodes, n_disp, n_conc, t_submit, t_total, gap);
    }

    if (prof) {
        static double prev_end = 0.0;
        double now = now_us();
        double gap = prev_end > 0.0 ? (now - prev_end) : 0.0;
        double tot = 0.0;
        for (int o = 0; o < GGML_OP_COUNT; o++) tot += op_us[o];
        fprintf(stderr, "=== SPASM_PROFILE graph (%d nodes, gpu=%.1f us, wall_since_prev=%.1f us) ===\n",
                n_nodes, tot, gap);
        prev_end = now;
        for (int o = 0; o < GGML_OP_COUNT; o++) {
            if (op_cnt[o] > 0 && op_us[o] > 50.0) {
                fprintf(stderr, "  %-12s calls=%4u dispatches=%5u total=%9.1f us (%5.1f%%)\n",
                        ggml_op_name((enum ggml_op)o), op_cnt[o], op_disp[o],
                        op_us[o], tot > 0 ? (op_us[o] * 100.0 / tot) : 0.0);
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status spasm_backend_graph_compute(
    ggml_backend_t backend,
    struct ggml_cgraph * cgraph
) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    bctx->in_graph_compute = true;
    enum ggml_status st = spasm_backend_graph_compute_impl(backend, cgraph);
    bctx->in_graph_compute = false;
    return st;
}

static inline bool opt_is_empty(const struct ggml_tensor * t) {
    return t->op == GGML_OP_NONE ||
           t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE;
}

static inline const struct ggml_tensor * opt_base(const struct ggml_tensor * t) {
    while (t->view_src != NULL) {
        t = t->view_src;
    }
    return t;
}

static bool opt_reads_base(const struct ggml_tensor * node, const struct ggml_tensor * src) {
    const struct ggml_tensor * sb = opt_base(src);
    for (int s = 0; s < GGML_MAX_SRC; s++) {
        if (node->src[s] != NULL && opt_base(node->src[s]) == sb) {
            return true;
        }
    }
    return false;
}

static int opt_next_compute(struct ggml_tensor * const * nodes, int n, int idx) {
    for (int k = idx + 1; k < n; k++) {
        if (!opt_is_empty(nodes[k])) {
            return k;
        }
    }
    return -1;
}

static bool opt_depends_on(const struct ggml_tensor * dst, const struct ggml_tensor * src) {
    if (dst->op == GGML_OP_OPT_STEP_ADAMW || dst->op == GGML_OP_OPT_STEP_SGD ||
        src->op == GGML_OP_OPT_STEP_ADAMW || src->op == GGML_OP_OPT_STEP_SGD) {
        return true;
    }
    const struct ggml_tensor * dst_base = opt_base(dst);
    const struct ggml_tensor * src_base = opt_base(src);
    if (dst_base == src_base) {
        return true;
    }
    for (int s = 0; s < GGML_MAX_SRC; s++) {
        if (dst->src[s] == src) {
            return true;
        }
        if (opt_is_empty(dst) || opt_is_empty(src)) {
            continue;
        }
        if (dst->src[s] != NULL && opt_base(dst->src[s]) == src_base) {
            return true;
        }
        if (src->src[s] != NULL && dst_base == opt_base(src->src[s])) {
            return true;
        }
    }
    return false;
}

/* Detect the inclusive end index of any local fusion chain starting at `start`
 * so graph reordering keeps fusible subgraphs intact (skipping empty views just
 * like `next_compute_node_idx` in `spasm_backend_graph_compute`). */
static int opt_detect_fusion_end(struct ggml_tensor * const * nodes, int n, int start) {
    const struct ggml_tensor * a = nodes[start];
    if (opt_is_empty(a) || start + 1 >= n) {
        return start;
    }

    int n1 = opt_next_compute(nodes, n, start);
    if (n1 < 0) {
        return start;
    }

    /* TOPK_MOE pre-softmax: SOFT_MAX -> ARGSORT -> [VIEW] -> GET_ROWS [-> SUM_ROWS [-> CLAMP] -> DIV] [-> SCALE] */
    if (a->op == GGML_OP_SOFT_MAX &&
        nodes[n1]->op == GGML_OP_ARGSORT &&
        opt_reads_base(nodes[n1], a)) {
        int n2 = opt_next_compute(nodes, n, n1);
        if (n2 >= 0 && nodes[n2]->op == GGML_OP_GET_ROWS) {
            int end = n2;
            int n3 = opt_next_compute(nodes, n, end);
            if (n3 >= 0 && nodes[n3]->op == GGML_OP_SUM_ROWS) {
                int n4 = opt_next_compute(nodes, n, n3);
                if (n4 >= 0 && nodes[n4]->op == GGML_OP_CLAMP) {
                    n4 = opt_next_compute(nodes, n, n4);
                }
                if (n4 >= 0 && nodes[n4]->op == GGML_OP_DIV) {
                    end = n4;
                }
            }
            int ns = opt_next_compute(nodes, n, end);
            if (ns >= 0 && nodes[ns]->op == GGML_OP_SCALE && opt_reads_base(nodes[ns], nodes[end])) {
                end = ns;
            }
            return end;
        }
    }

    /* TOPK_MOE post-softmax: [ADD ->] ARGSORT -> [VIEW] -> GET_ROWS -> SOFT_MAX [-> SCALE] */
    if (a->op == GGML_OP_ARGSORT || a->op == GGML_OP_ADD) {
        int base = start;
        if (a->op == GGML_OP_ADD) {
            base = (nodes[n1]->op == GGML_OP_ARGSORT && opt_reads_base(nodes[n1], a)) ? n1 : -1;
        }
        if (base >= 0) {
            int g = opt_next_compute(nodes, n, base);
            if (g >= 0 && nodes[g]->op == GGML_OP_GET_ROWS) {
                int sm = opt_next_compute(nodes, n, g);
                if (sm >= 0 && nodes[sm]->op == GGML_OP_SOFT_MAX && opt_reads_base(nodes[sm], nodes[g])) {
                    int end = sm;
                    int sc = opt_next_compute(nodes, n, end);
                    if (sc >= 0 && nodes[sc]->op == GGML_OP_SCALE && opt_reads_base(nodes[sc], nodes[end])) {
                        end = sc;
                    }
                    return end;
                }
            }
        }
    }

    /* ADD -> [MUL] -> RMS_NORM -> [SCALE] -> MUL, ADD -> SOFTPLUS -> MUL, or ADD chain */
    if (a->op == GGML_OP_ADD) {
        if (nodes[n1]->op == GGML_OP_MUL && opt_reads_base(nodes[n1], a)) {
            int n2 = opt_next_compute(nodes, n, n1);
            if (n2 >= 0 && nodes[n2]->op == GGML_OP_RMS_NORM && opt_reads_base(nodes[n2], nodes[n1])) {
                int cur = n2;
                int nx = opt_next_compute(nodes, n, cur);
                if (nx >= 0 && nodes[nx]->op == GGML_OP_SCALE && opt_reads_base(nodes[nx], nodes[cur])) {
                    cur = nx;
                    nx = opt_next_compute(nodes, n, cur);
                }
                if (nx >= 0 && nodes[nx]->op == GGML_OP_MUL && opt_reads_base(nodes[nx], nodes[cur])) {
                    cur = nx;
                }
                return cur;
            }
        }
        if (nodes[n1]->op == GGML_OP_RMS_NORM && opt_reads_base(nodes[n1], a)) {
            int cur = n1;
            int nx = opt_next_compute(nodes, n, cur);
            if (nx >= 0 && nodes[nx]->op == GGML_OP_SCALE && opt_reads_base(nodes[nx], nodes[cur])) {
                cur = nx;
                nx = opt_next_compute(nodes, n, cur);
            }
            if (nx >= 0 && nodes[nx]->op == GGML_OP_MUL && opt_reads_base(nodes[nx], nodes[cur])) {
                cur = nx;
            }
            return cur;
        }
        if (nodes[n1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(nodes[n1]) == GGML_UNARY_OP_SOFTPLUS &&
            opt_reads_base(nodes[n1], a)) {
            int n2 = opt_next_compute(nodes, n, n1);
            if (n2 >= 0 && nodes[n2]->op == GGML_OP_MUL && opt_reads_base(nodes[n2], nodes[n1])) {
                return n2;
            }
        }
        int end = start;
        int nx = n1;
        while (nx >= 0 && nodes[nx]->op == GGML_OP_ADD && opt_reads_base(nodes[nx], nodes[end])) {
            end = nx;
            nx = opt_next_compute(nodes, n, end);
        }
        if (end > start) {
            return end;
        }
        return start;
    }

    /* RMS_NORM -> [SCALE|MUL] [-> ROPE -> VIEW -> SET_ROWS] */
    if (a->op == GGML_OP_RMS_NORM) {
        int cur = start;
        int nx = n1;
        if (nx >= 0 && nodes[nx]->op == GGML_OP_SCALE && opt_reads_base(nodes[nx], nodes[cur])) {
            cur = nx;
            nx = opt_next_compute(nodes, n, cur);
        }
        if (nx >= 0 && nodes[nx]->op == GGML_OP_MUL && opt_reads_base(nodes[nx], nodes[cur])) {
            cur = nx;
            nx = opt_next_compute(nodes, n, cur);
        }
        if (nx >= 0 && nodes[nx]->op == GGML_OP_ROPE && opt_reads_base(nodes[nx], nodes[cur])) {
            cur = nx;
            nx = opt_next_compute(nodes, n, cur);
            if (nx >= 0 && nodes[nx]->op == GGML_OP_SET_ROWS && opt_reads_base(nodes[nx], nodes[cur])) {
                cur = nx;
            }
        }
        return cur;
    }

    /* ROPE -> [VIEW] -> SET_ROWS */
    if (a->op == GGML_OP_ROPE &&
        nodes[n1]->op == GGML_OP_SET_ROWS &&
        opt_reads_base(nodes[n1], a)) {
        return n1;
    }

    /* SSM_CONV -> UNARY(SILU) */
    if (a->op == GGML_OP_SSM_CONV &&
        nodes[n1]->op == GGML_OP_UNARY &&
        opt_reads_base(nodes[n1], a)) {
        return n1;
    }

    /* UNARY -> MUL [-> ADD] */
    if (a->op == GGML_OP_UNARY &&
        nodes[n1]->op == GGML_OP_MUL &&
        opt_reads_base(nodes[n1], a)) {
        int end = n1;
        int n2 = opt_next_compute(nodes, n, end);
        if (n2 >= 0 && nodes[n2]->op == GGML_OP_ADD && opt_reads_base(nodes[n2], nodes[end])) {
            end = n2;
        }
        return end;
    }

    /* UNARY(SIGMOID) -> [SCALE] -> DSV4_HC_POST */
    if (a->op == GGML_OP_UNARY) {
        if (nodes[n1]->op == GGML_OP_DSV4_HC_POST && opt_reads_base(nodes[n1], a)) {
            return n1;
        }
        if (nodes[n1]->op == GGML_OP_SCALE && opt_reads_base(nodes[n1], a)) {
            int n2 = opt_next_compute(nodes, n, n1);
            if (n2 >= 0 && nodes[n2]->op == GGML_OP_DSV4_HC_POST && opt_reads_base(nodes[n2], nodes[n1])) {
                return n2;
            }
        }
    }

    /* MUL -> [VIEW...] -> ADD -> ... chain (weighted_sum_f32) */
    if (a->op == GGML_OP_MUL &&
        nodes[n1]->op == GGML_OP_ADD &&
        opt_reads_base(nodes[n1], a)) {
        int end = n1;
        int nx = opt_next_compute(nodes, n, end);
        while (nx >= 0 && nodes[nx]->op == GGML_OP_ADD &&
               (opt_reads_base(nodes[nx], nodes[end]) || opt_reads_base(nodes[nx], a))) {
            end = nx;
            nx = opt_next_compute(nodes, n, end);
        }
        return end;
    }

    /* SCALE -> [VIEW] -> UNARY(SILU) (Qwen4 hc_mix -> Q8_1) */
    if (a->op == GGML_OP_SCALE &&
        nodes[n1]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(nodes[n1]) == GGML_UNARY_OP_SILU &&
        opt_reads_base(nodes[n1], a)) {
        return n1;
    }

    /* MUL_MAT -> ADD or MUL_MAT(HADAMARD) -> SET_ROWS */
    if (a->op == GGML_OP_MUL_MAT &&
        (nodes[n1]->op == GGML_OP_ADD || nodes[n1]->op == GGML_OP_SET_ROWS) &&
        opt_reads_base(nodes[n1], a)) {
        return n1;
    }

    /* MUL_MAT_ID -> ADD_ID or MUL (unless MUL starts a MUL -> ADD weighted_sum chain) */
    if (a->op == GGML_OP_MUL_MAT_ID &&
        (nodes[n1]->op == GGML_OP_ADD_ID || nodes[n1]->op == GGML_OP_MUL) &&
        opt_reads_base(nodes[n1], a)) {
        if (nodes[n1]->op == GGML_OP_MUL) {
            int n2 = opt_next_compute(nodes, n, n1);
            if (n2 >= 0 && nodes[n2]->op == GGML_OP_ADD && opt_reads_base(nodes[n2], nodes[n1])) {
                return start;
            }
        }
        return n1;
    }

    return start;
}

void spasm_backend_graph_optimize(
    ggml_backend_t backend,
    struct ggml_cgraph * graph,
    struct ggml_backend_graph_optimize_params * params
) {
    GGML_UNUSED(backend);
    static int disabled = -1;
    if (disabled < 0) {
        const char * e = getenv("SPASM_DISABLE_GRAPH_OPT");
        disabled = (e && e[0] != '0' && e[0] != '\0') ? 1 : 0;
    }
    if (disabled || !graph) {
        return;
    }
    const int n = ggml_graph_n_nodes(graph);
    if (n <= 2) {
        return;
    }
    struct ggml_tensor ** nodes = ggml_graph_nodes(graph);

    struct ggml_tensor ** new_order = (struct ggml_tensor **)malloc((size_t)n * sizeof(*new_order));
    uint8_t * used        = (uint8_t *)calloc((size_t)n, 1);
    int     * chain_start = (int *)malloc((size_t)n * sizeof(int));
    int     * chain_end   = (int *)malloc((size_t)n * sizeof(int));
    int     * batch       = (int *)malloc((size_t)n * sizeof(int));
    if (!new_order || !used || !chain_start || !chain_end || !batch) {
        free(new_order);
        free(used);
        free(chain_start);
        free(chain_end);
        free(batch);
        return;
    }

    for (int i = 0; i < n; i++) {
        chain_start[i] = i;
        chain_end[i]   = i;
    }
    for (int i = 0; i < n; i++) {
        if (chain_start[i] != i) {
            continue;
        }
        int end = opt_detect_fusion_end(nodes, n, i);
        if (end > i) {
            for (int k = i; k <= end; k++) {
                chain_start[k] = i;
                chain_end[k]   = end;
            }
            /* Keep external inputs alive across multi-node fusions for gallocr. */
            if (params && params->add_alloc_dep &&
                (nodes[i]->op == GGML_OP_SOFT_MAX ||
                 nodes[i]->op == GGML_OP_ARGSORT ||
                 (nodes[i]->op == GGML_OP_UNARY && nodes[end]->op == GGML_OP_DSV4_HC_POST) ||
                 (nodes[i]->op == GGML_OP_ADD && i + 1 <= end && nodes[i + 1]->op == GGML_OP_ARGSORT))) {
                for (int k = i; k <= end; k++) {
                    struct ggml_tensor * node = nodes[k];
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        struct ggml_tensor * src = node->src[s];
                        if (!src) {
                            continue;
                        }
                        bool internal = false;
                        for (int m = i; m < k; m++) {
                            if (nodes[m] == src) {
                                internal = true;
                                break;
                            }
                        }
                        if (!internal) {
                            params->add_alloc_dep(params->user_data, src, nodes[end]);
                        }
                    }
                }
            }
            i = end;
        }
    }

    /* Keep prefill SSM_CONV inputs (past, w, and 3-way Q/K/V or 2-way or 1-way cur)
     * alive until the SSM_CONV [-> SILU] sink so gallocr never overlaps dst or intervening
     * temporaries with Q/K/V before match_ssm_conv_prefill_sink runs. */
    if (params && params->add_alloc_dep) {
        for (int i = 0; i < n; i++) {
            struct ggml_tensor * conv = nodes[i];
            if (conv->op != GGML_OP_SSM_CONV || !conv->src[0] || !conv->src[1]) {
                continue;
            }
            struct ggml_tensor * cat = conv->src[0];
            struct ggml_tensor * w   = conv->src[1];
            if (cat->op != GGML_OP_CONCAT || !cat->src[0] || !cat->src[1]) {
                continue;
            }
            int32_t dim = 0;
            memcpy(&dim, cat->op_params, sizeof(int32_t));
            if (dim != 0 || cat->ne[0] <= 4) {
                continue;
            }
            struct ggml_tensor * past   = cat->src[0];
            struct ggml_tensor * cur_tr = cat->src[1];
            if (past->ne[0] != 3 || w->ne[0] != 4) {
                continue;
            }
            struct ggml_tensor * sink = conv;
            for (int j = i + 1; j < n && j <= i + 16; j++) {
                if (nodes[j]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(nodes[j]) == GGML_UNARY_OP_SILU &&
                    nodes[j]->src[0] == conv) {
                    sink = nodes[j];
                    break;
                }
            }
            struct ggml_tensor * cur_base = cur_tr;
            for (int u = 0; u < 4 && cur_base &&
                 (cur_base->op == GGML_OP_TRANSPOSE || cur_base->op == GGML_OP_RESHAPE ||
                  cur_base->op == GGML_OP_PERMUTE) && cur_base->src[0]; u++) {
                cur_base = cur_base->src[0];
            }
            if (!cur_base) continue;

            params->add_alloc_dep(params->user_data, past, sink);
            params->add_alloc_dep(params->user_data, w, sink);

            bool added_split = false;
            if (cur_base->op == GGML_OP_CONCAT && cur_base->src[0] && cur_base->src[1]) {
                int32_t cdim1 = 0;
                memcpy(&cdim1, cur_base->op_params, sizeof(int32_t));
                struct ggml_tensor * lhs1 = cur_base->src[0];
                struct ggml_tensor * rhs1 = cur_base->src[1];
                if (cdim1 == 0 && (lhs1->ne[0] & 31) == 0 && lhs1->ne[0] > 0 && rhs1->ne[0] > 0) {
                    if (lhs1->op == GGML_OP_CONCAT && lhs1->src[0] && lhs1->src[1]) {
                        int32_t cdim0 = 0;
                        memcpy(&cdim0, lhs1->op_params, sizeof(int32_t));
                        struct ggml_tensor * q = lhs1->src[0];
                        struct ggml_tensor * k = lhs1->src[1];
                        if (cdim0 == 0 && (q->ne[0] & 31) == 0 && q->ne[0] > 0 && k->ne[0] > 0) {
                            params->add_alloc_dep(params->user_data, q, sink);
                            params->add_alloc_dep(params->user_data, k, sink);
                            params->add_alloc_dep(params->user_data, rhs1, sink);
                            added_split = true;
                        }
                    }
                    if (!added_split) {
                        params->add_alloc_dep(params->user_data, lhs1, sink);
                        params->add_alloc_dep(params->user_data, rhs1, sink);
                        added_split = true;
                    }
                }
            }
            if (!added_split) {
                params->add_alloc_dep(params->user_data, cur_base, sink);
            }
        }
        /* Keep pre-activation MoE up output alive until MUL_MAT_ID(down) so gallocr
         * never overlaps MUL_MAT_ID dst with the input to fused softcap_relu_sqr_q8_1. */
        for (int i = 0; i < n; i++) {
            struct ggml_tensor * mmid = nodes[i];
            if (mmid->op != GGML_OP_MUL_MAT_ID || !mmid->src[1]) {
                continue;
            }
            struct ggml_tensor * sqr = mmid->src[1];
            if (sqr->op != GGML_OP_SQR || !sqr->src[0]) {
                continue;
            }
            struct ggml_tensor * relu = sqr->src[0];
            if (relu->op != GGML_OP_UNARY || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU || !relu->src[0]) {
                continue;
            }
            struct ggml_tensor * src_in = relu->src[0];
            if (src_in->op == GGML_OP_SCALE && src_in->src[0] &&
                src_in->src[0]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(src_in->src[0]) == GGML_UNARY_OP_TANH &&
                src_in->src[0]->src[0] &&
                src_in->src[0]->src[0]->op == GGML_OP_SCALE &&
                src_in->src[0]->src[0]->src[0]) {
                src_in = src_in->src[0]->src[0]->src[0];
            }
            params->add_alloc_dep(params->user_data, src_in, mmid);
        }
    }

    const int WINDOW = 24;
    int out_n = 0;
    int first_unused = 0;

    while (first_unused < n) {
        if (used[first_unused]) {
            first_unused++;
            continue;
        }

        /* Emit ready non-chain empty nodes within the window so independent compute chains
         * reading them can be grouped into the same concurrent wave. */
        if (opt_is_empty(nodes[first_unused]) && chain_end[first_unused] == first_unused) {
            new_order[out_n++] = nodes[first_unused];
            used[first_unused] = 1;
            first_unused++;
            continue;
        }

        const int u0 = first_unused;
        const int u1 = chain_end[u0];
        const int limit = (u0 + WINDOW < n) ? (u0 + WINDOW) : n;

        /* Pre-emit any ready non-chain empty nodes inside (u1, limit) whose inputs are already done. */
        for (int j = u1 + 1; j < limit; j++) {
            if (used[j] || !opt_is_empty(nodes[j]) || chain_start[j] != j || chain_end[j] != j) {
                continue;
            }
            bool ok = true;
            for (int c = first_unused; c < j; c++) {
                if (!used[c] && opt_depends_on(nodes[j], nodes[c])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                new_order[out_n++] = nodes[j];
                used[j] = 1;
            }
        }

        int batch_n = 0;
        for (int k = u0; k <= u1; k++) {
            batch[batch_n++] = k;
        }

        /* Pull independent compute units in (u1, limit) into this wave for concurrent dispatch. */
        for (int j = u1 + 1; j < limit; j++) {
            if (used[j] || opt_is_empty(nodes[j]) || chain_start[j] != j) {
                continue;
            }
            const int v0 = j;
            const int v1 = chain_end[j];
            /* For decode F16/BF16/F32 MUL_MAT (no q8_1 cache to share), do not jump past
             * small latency-bound ops like ROPE/SET_ROWS/RMS_NORM that hide cleanly behind K/V. */
            if (nodes[v0]->op == GGML_OP_MUL_MAT && nodes[v0]->ne[1] < 8 &&
                nodes[v0]->src[0] && !ggml_is_quantized(nodes[v0]->src[0]->type)) {
                bool jumping_compute = false;
                for (int c = u1 + 1; c < v0; c++) {
                    if (!used[c] && !opt_is_empty(nodes[c])) {
                        jumping_compute = true;
                        break;
                    }
                }
                if (jumping_compute) {
                    j = v1;
                    continue;
                }
            }
            bool ok = true;
            for (int v = v0; v <= v1 && ok; v++) {
                if (used[v]) {
                    ok = false;
                    break;
                }
                for (int c = first_unused; c < v0; c++) {
                    if (!used[c] && opt_depends_on(nodes[v], nodes[c])) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                for (int v = v0; v <= v1; v++) {
                    batch[batch_n++] = v;
                }
            }
            j = v1;
        }

        for (int b = 0; b < batch_n; b++) {
            int idx = batch[b];
            new_order[out_n++] = nodes[idx];
            used[idx] = 1;
        }
        while (first_unused < n && used[first_unused]) {
            first_unused++;
        }
    }

    if (out_n == n) {
        memcpy(nodes, new_order, (size_t)n * sizeof(*new_order));
    }

    free(new_order);
    free(used);
    free(chain_start);
    free(chain_end);
    free(batch);
}

