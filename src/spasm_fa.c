#include "spasm_internal.h"

enum ggml_status op_flash_attn_ext_ex(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * fused_tkm,
    const struct ggml_tensor * fused_gate,
    struct ggml_tensor * final_dst,
    bool * used_fused_gate
) {
    const struct ggml_tensor * q            = dst->src[0];
    const struct ggml_tensor * k            = dst->src[1];
    const struct ggml_tensor * v            = dst->src[2];
    const struct ggml_tensor * mask         = dst->src[3];
    const struct ggml_tensor * sinks        = dst->src[4];
    const struct ggml_tensor * bias_table   = dst->src[6];
    const struct ggml_tensor * bias_indices = dst->src[7];

    if (ggml_nelements(dst) == 0) {
        return GGML_STATUS_SUCCESS;
    }

    const uint32_t dk  = (uint32_t)k->ne[0];
    const uint32_t dv  = (uint32_t)v->ne[0];
    const uint32_t nq  = (uint32_t)q->ne[1];
    const uint32_t nkv = (uint32_t)k->ne[1];
    const uint32_t hq  = (uint32_t)q->ne[2];
    const uint32_t b   = (uint32_t)q->ne[3];

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *)dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *)dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head_log2 = 1u << (uint32_t)floor(log2((double)hq));
    const float alibi_k0 = (max_bias > 0.0f) ? (-max_bias / (float)n_head_log2) : 0.0f;
    const float alibi_k1 = (max_bias > 0.0f) ? (-(max_bias * 0.5f) / (float)n_head_log2) : 0.0f;

    const int k_tid     = fa_kv_type_id(k->type);
    const int v_tid     = fa_kv_type_id(v->type);
    const bool q_f16    = (q->type == GGML_TYPE_F16);
    const bool k_q8     = (k->type == GGML_TYPE_Q8_0);
    const bool v_q8     = (v->type == GGML_TYPE_Q8_0);
    const bool k_bf16   = (k->type == GGML_TYPE_BF16);
    const bool v_bf16   = (v->type == GGML_TYPE_BF16);
    const bool k_q4     = (k->type == GGML_TYPE_Q4_0);
    const bool v_q4     = (v->type == GGML_TYPE_Q4_0);
    const bool any_ext  = k_q8 || v_q8 || k_bf16 || v_bf16 || k_q4 || v_q4;
    const bool use_large_d = (dv > 512u);
    const bool use_gen_vec = !use_large_d && (
        !arch_is_rdna(bctx->dev_ctx->arch) ||
        q_f16 || dk > 576u ||
        (k_tid == 2 || k_tid >= 5) ||
        (v_tid == 2 || v_tid >= 5));
    const bool has_bias = (bias_table != NULL && bias_indices != NULL);
    const bool need_576 = (dk > 512u);
    const bool need_512 = (dk > 256u || dv > 256u);

    uint32_t flags = 0u;
    if (mask)                  flags |= 1u;
    if (logit_softcap != 0.0f) flags |= 2u;
    if (sinks)                 flags |= 4u;
    if (max_bias > 0.0f)       flags |= 8u;
    if (k_q8)                  flags |= 16u;
    if (v_q8)                  flags |= 32u;
    if (has_bias)              flags |= 128u;
    if (k_bf16)                flags |= 256u;
    if (v_bf16)                flags |= 512u;
    if (k_q4)                  flags |= 1024u;
    if (v_q4)                  flags |= 2048u;
    if (q_f16)                 flags |= 4096u;
    flags |= ((uint32_t)k_tid << 16) | ((uint32_t)v_tid << 20);

    struct ka_flash_attn ka = {
        .ptr_q         = tensor_va(q),
        .ptr_k         = tensor_va(k),
        .ptr_v         = tensor_va(v),
        .ptr_mask      = mask ? tensor_va(mask) : 0u,
        .ptr_sinks     = sinks ? tensor_va(sinks) : 0u,
        .ptr_dst       = tensor_va(dst),
        .dk            = dk,
        .dv            = dv,
        .nq            = nq,
        .nkv           = nkv,
        .hq            = hq,
        .rk2           = (uint32_t)(q->ne[2] / k->ne[2]),
        .rv2           = (uint32_t)(q->ne[2] / v->ne[2]),
        .rk3           = (uint32_t)(q->ne[3] / k->ne[3]),
        .rv3           = (uint32_t)(q->ne[3] / v->ne[3]),
        .hm            = mask ? (uint32_t)mask->ne[2] : 1u,
        .bm            = mask ? (uint32_t)mask->ne[3] : 1u,
        .flags         = flags,
        .scale         = scale,
        .logit_softcap = logit_softcap,
        .alibi_k0      = alibi_k0,
        .alibi_k1      = alibi_k1,
        .n_head_log2   = n_head_log2,
        .q_nb1         = (uint32_t)q->nb[1],
        .q_nb2         = (uint32_t)q->nb[2],
        .q_nb3         = (uint32_t)q->nb[3],
        .k_nb1         = (uint32_t)k->nb[1],
        .k_nb2         = (uint32_t)k->nb[2],
        .k_nb3         = (uint32_t)k->nb[3],
        .v_nb1         = (uint32_t)v->nb[1],
        .v_nb2         = (uint32_t)v->nb[2],
        .v_nb3         = (uint32_t)v->nb[3],
        .m_nb1         = mask ? (uint32_t)mask->nb[1] : 0u,
        .m_nb2         = mask ? (uint32_t)mask->nb[2] : 0u,
        .m_nb3         = mask ? (uint32_t)mask->nb[3] : 0u,
        .dst_nb1       = (uint32_t)dst->nb[1],
        .dst_nb2       = (uint32_t)dst->nb[2],
        .dst_nb3       = (uint32_t)dst->nb[3],
        .n_splits      = 1u,
        .split_kv      = nkv,
        .partial_bytes = need_512 ? 2064u : 1040u,
        .pad           = 0u,
        .ptr_bias_tbl  = has_bias ? tensor_va(bias_table) : 0u,
        .ptr_bias_idx  = has_bias ? tensor_va(bias_indices) : 0u,
        .bt_nb1        = has_bias ? (uint32_t)bias_table->nb[1] : 0u,
        .bt_nb2        = has_bias ? (uint32_t)bias_table->nb[2] : 0u,
        .bi_nb1        = has_bias ? (uint32_t)bias_indices->nb[1] : 0u,
        .pad2          = 0u,
    };

    if (use_large_d) {
        return dispatch_async(
            bctx, SPASM_KD(bctx, "fa_gen", "IS_LARGE_D=1"),
            nq * 32u, hq, b,
            32u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    const uint32_t rk2 = ka.rk2;
    const uint32_t rv2 = ka.rv2;
    const uint32_t hkv = (rk2 > 0u) ? (hq / rk2) : 0u;

    int32_t n_kv_max_i32 = 0;
    if (mask) {
        memcpy(&n_kv_max_i32, (const int32_t *)dst->op_params + 4, sizeof(int32_t));
    }
    uint32_t n_kv_max = (mask && n_kv_max_i32 > 0) ? (uint32_t)n_kv_max_i32 : 0u;
    if (n_kv_max == 0u) {
        const struct ggml_tensor * tkm_meta = fused_tkm;
        if (tkm_meta == NULL && mask != NULL) {
            const struct ggml_tensor * m_base = mask;
            while (m_base->op == GGML_OP_RESHAPE && m_base->src[0] != NULL) {
                m_base = m_base->src[0];
            }
            if (m_base->op == GGML_OP_TOP_K_MASK) {
                tkm_meta = m_base;
            }
        }
        if (tkm_meta != NULL && tkm_meta->src[1] != NULL) {
            const uint64_t n_blk_f = tkm_meta->src[3] ? (uint64_t)tkm_meta->src[3]->ne[0] : 1u;
            const uint64_t n_ext_f = tkm_meta->src[4] ? (uint64_t)tkm_meta->src[4]->ne[0] : 0u;
            const uint64_t em_f    = (uint64_t)tkm_meta->src[1]->ne[0] * n_blk_f + n_ext_f;
            if (em_f > 0u && em_f <= (uint64_t)UINT32_MAX) {
                n_kv_max = (uint32_t)em_f;
            }
        }
    }

    if (use_gen_vec) {
        /* Sparse-KV compacted GQA-8 path for Warp32 GPUs (NVIDIA Turing sm75, prefill & decode) */
        const uint32_t sp_w32_tiles = (rk2 + 7u) / 8u;
        const uint64_t sp_w32_y64   = (uint64_t)nq * (uint64_t)hkv * (uint64_t)sp_w32_tiles;
        const bool can_sparse_w32 =
            arch_is_nv(bctx->dev_ctx->arch) &&
            SPASM_K(bctx, "fa_sparse_compact") != NULL &&
            mask != NULL && n_kv_max > 0u &&
            max_bias == 0.0f && logit_softcap == 0.0f && !has_bias && !q_f16 &&
            mask->type == GGML_TYPE_F16 &&
            (uint32_t)mask->ne[0] == nkv && (uint32_t)mask->ne[1] >= nq && mask->ne[2] == 1 &&
            nkv >= 4096u && (uint64_t)nkv >= 2u * (uint64_t)n_kv_max &&
            ((k_tid == 0 && v_tid == 0) || (k_tid == 3 && v_tid == 3)) &&
            ((dk == 64u && dv == 64u) || (dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
            rk2 == rv2 && rk2 >= 1u &&
            sp_w32_y64 > 0u && sp_w32_y64 <= 65535u && b <= 65535u &&
            ((uint64_t)nq * 256u <= (uint64_t)UINT32_MAX);
        if (can_sparse_w32) {
            const bool is_q8_sp = (k_tid == 3);
            const char * defs_sp = is_q8_sp
                ? ((dk == 64u) ? "D_HEAD=64,KV_Q8=1" : (dk == 128u ? "D_HEAD=128,KV_Q8=1" : "D_HEAD=256,KV_Q8=1"))
                : ((dk == 64u) ? "D_HEAD=64,KV_Q8=0" : (dk == 128u ? "D_HEAD=128,KV_Q8=0" : "D_HEAD=256,KV_Q8=0"));
            struct spasm_kslot * sp_kern = SPASM_KD(bctx, "fa_gqa_sparse_f16", defs_sp);
            if (sp_kern != NULL) {
                const uint32_t sp_y_groups = (uint32_t)sp_w32_y64;
                const uint64_t base_wgs = (uint64_t)sp_y_groups * (uint64_t)b;
                const uint64_t idx_bytes_64 = (((uint64_t)ka.bm * (uint64_t)nq * (uint64_t)n_kv_max * 4u) + 255u) & ~(uint64_t)255u;

                uint32_t n_splits = 1u;
                if (n_kv_max >= 256u && base_wgs < 64u) {
                    const uint32_t target_wgs = 128u;
                    uint32_t max_by_kv = n_kv_max / 64u;
                    if (max_by_kv > 32u) max_by_kv = 32u;
                    n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
                    if (n_splits > max_by_kv) n_splits = max_by_kv;
                    if (n_splits < 2u) n_splits = 1u;
                }
                uint32_t split_kv = n_kv_max;
                const uint32_t partial_bytes = 1040u;
                uint64_t part_bytes_64 = 0u;
                if (n_splits > 1u && (uint64_t)n_splits * 128u <= (uint64_t)UINT32_MAX) {
                    split_kv = (((n_kv_max + n_splits - 1u) / n_splits) + 3u) & ~3u;
                    n_splits = (n_kv_max + split_kv - 1u) / split_kv;
                    if (n_splits > 1u) {
                        part_bytes_64 = (uint64_t)nq * (uint64_t)hq * (uint64_t)b * (uint64_t)n_splits * (uint64_t)partial_bytes;
                    } else {
                        split_kv = n_kv_max;
                    }
                } else {
                    n_splits = 1u;
                }
                if (idx_bytes_64 + part_bytes_64 > (64u << 20)) {
                    n_splits = 1u;
                    split_kv = n_kv_max;
                    part_bytes_64 = 0u;
                }
                const uint64_t total_scratch_64 = idx_bytes_64 + part_bytes_64;
                if (total_scratch_64 <= (64u << 20) && claim_q8_1_scratch(bctx, (size_t)total_scratch_64)) {
                    bctx->q8_1_valid = false;
                    bctx->moe_tiles_valid = false;
                    const uint64_t idx_va = bctx->q8_1_scratch_va;
                    enum ggml_status st;
                    struct ka_flash_attn ka_sp = ka;
                    if (fused_tkm != NULL && SPASM_K(bctx, "fa_top_k_to_idx") != NULL) {
                        const struct ggml_tensor * keep   = fused_tkm->src[0];
                        const struct ggml_tensor * top_k  = fused_tkm->src[1];
                        const struct ggml_tensor * score  = fused_tkm->src[2];
                        const struct ggml_tensor * blocks = fused_tkm->src[3];
                        const struct ggml_tensor * extra  = fused_tkm->src[4];
                        const uint32_t n_top   = (uint32_t)top_k->ne[0];
                        const uint32_t n_blk   = blocks ? (uint32_t)blocks->ne[0] : 1u;
                        const uint32_t n_pick  = blocks ? (uint32_t)blocks->ne[1] : (score ? (uint32_t)score->ne[0] : nkv);
                        const uint32_t n_extra = extra ? (uint32_t)extra->ne[0] : 0u;
                        uint32_t keep_all_finite = 0u;
                        if (keep->op == GGML_OP_FILL) {
                            float fval = 0.0f;
                            memcpy(&fval, keep->op_params, sizeof(float));
                            if (isfinite(fval)) {
                                keep_all_finite = 1u;
                            }
                        }
                        const uint32_t keep_m_nb1 = (keep->ne[1] == 1) ? 0u : (uint32_t)keep->nb[1];
                        const uint32_t keep_m_nb2 = (keep->ne[2] == 1) ? 0u : (uint32_t)keep->nb[2];
                        const uint32_t keep_m_nb3 = (keep->ne[3] == 1) ? 0u : (uint32_t)keep->nb[3];
                        struct ka_fa_top_k_to_idx ka_tki = {
                            .ptr_mask        = tensor_va(keep),
                            .ptr_topk        = tensor_va(top_k),
                            .ptr_score       = score  ? tensor_va(score)  : 0u,
                            .ptr_blocks      = blocks ? tensor_va(blocks) : 0u,
                            .ptr_extra       = extra  ? tensor_va(extra)  : 0u,
                            .ptr_idx         = idx_va,
                            .n_kv            = nkv,
                            .n_top           = n_top,
                            .n_blk           = n_blk,
                            .n_pick          = n_pick,
                            .n_extra         = n_extra,
                            .n_kv_max        = n_kv_max,
                            .nq              = nq,
                            .hm              = ka.hm,
                            .mask_nb1        = keep_m_nb1,
                            .mask_nb2        = keep_m_nb2,
                            .mask_nb3        = keep_m_nb3,
                            .keep_all_finite = keep_all_finite,
                            .topk_nb0        = (uint32_t)top_k->nb[0],
                            .topk_nb1        = (top_k->ne[1] == 1) ? 0u : (uint32_t)top_k->nb[1],
                            .topk_nb2        = (top_k->ne[2] == 1) ? 0u : (uint32_t)top_k->nb[2],
                            .topk_nb3        = (top_k->ne[3] == 1) ? 0u : (uint32_t)top_k->nb[3],
                            .score_nb0       = score  ? (uint32_t)score->nb[0]  : 0u,
                            .score_nb1       = (score && score->ne[1] > 1) ? (uint32_t)score->nb[1] : 0u,
                            .score_nb2       = (score && score->ne[2] > 1) ? (uint32_t)score->nb[2] : 0u,
                            .score_nb3       = (score && score->ne[3] > 1) ? (uint32_t)score->nb[3] : 0u,
                            .blk_nb0         = blocks ? (uint32_t)blocks->nb[0] : 0u,
                            .blk_nb1         = blocks ? (uint32_t)blocks->nb[1] : 0u,
                            .extra_nb0       = extra  ? (uint32_t)extra->nb[0]  : 0u,
                            .extra_nb1       = (extra && extra->ne[1] > 1) ? (uint32_t)extra->nb[1] : 0u,
                            .extra_nb2       = (extra && extra->ne[2] > 1) ? (uint32_t)extra->nb[2] : 0u,
                            .extra_nb3       = (extra && extra->ne[3] > 1) ? (uint32_t)extra->nb[3] : 0u,
                            .pad             = {0u, 0u},
                        };
                        st = dispatch_async(
                            bctx, SPASM_K(bctx, "fa_top_k_to_idx"),
                            nq * 256u, ka.hm, ka.bm,
                            256u, 1u, 1u,
                            0u, &ka_tki, sizeof(ka_tki)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        ka_sp.ptr_mask = tensor_va(keep);
                        ka_sp.m_nb1    = keep_m_nb1;
                        ka_sp.m_nb2    = keep_m_nb2;
                        ka_sp.m_nb3    = keep_m_nb3;
                    } else {
                        struct ka_fa_sparse_compact ka_cmp = {
                            .ptr_mask = ka.ptr_mask,
                            .ptr_idx  = idx_va,
                            .nkv      = nkv,
                            .n_kv_max = n_kv_max,
                            .nq       = nq,
                            .hm       = ka.hm,
                            .m_nb1    = ka.m_nb1,
                            .m_nb2    = ka.m_nb2,
                            .m_nb3    = ka.m_nb3,
                            .pad      = 0u,
                        };
                        st = dispatch_async(
                            bctx, SPASM_K(bctx, "fa_sparse_compact"),
                            nq * 256u, ka.hm, ka.bm,
                            256u, 1u, 1u,
                            0u, &ka_cmp, sizeof(ka_cmp)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                    }

                    ka_sp.ptr_bias_tbl = idx_va;
                    ka_sp.bt_nb1       = n_kv_max;
                    ka_sp.bt_nb2       = hkv;
                    ka_sp.bi_nb1       = sp_w32_tiles;

                    if (n_splits > 1u) {
                        const uint64_t part_va = idx_va + idx_bytes_64;
                        ka_sp.ptr_dst       = part_va;
                        ka_sp.flags        |= 64u;
                        ka_sp.n_splits      = n_splits;
                        ka_sp.split_kv      = split_kv;
                        ka_sp.partial_bytes = partial_bytes;
                        st = dispatch_async(
                            bctx, sp_kern,
                            n_splits * 128u, sp_y_groups, b,
                            128u, 1u, 1u,
                            0u, &ka_sp, sizeof(ka_sp)
                        );
                        if (st != GGML_STATUS_SUCCESS) {
                            return st;
                        }
                        return dispatch_fa_split_reduce(
                            bctx, part_va, sinks, dst,
                            dv, nq, hq, b, n_splits, partial_bytes, flags, 0u,
                            fused_gate, final_dst, used_fused_gate
                        );
                    }
                    return dispatch_async(
                        bctx, sp_kern,
                        128u, sp_y_groups, b,
                        128u, 1u, 1u,
                        0u, &ka_sp, sizeof(ka_sp)
                    );
                }
            }
        }

        /* Fast tiled packed-FP16x2 FlashAttention-2 prefill (NVIDIA Turing W==32 & AMD GCN5 W==64, D <= 256) */
        const bool bias_u32_ok = !has_bias || (
            ((uint64_t)nq * bias_indices->nb[1] + (uint64_t)nkv * 4u <= (uint64_t)UINT32_MAX) &&
            ((uint64_t)nq * bias_table->nb[2] + (uint64_t)bias_table->ne[0] * 4u <= (uint64_t)UINT32_MAX));
        const bool can_w32_prefill =
            (arch_is_nv(bctx->dev_ctx->arch) || arch_is_gcn5(bctx->dev_ctx->arch)) &&
            bias_u32_ok &&
            nq >= 8u &&
            dk > 0u && dk <= 256u &&
            dv > 0u && dv <= 256u &&
            k_tid >= 0 && k_tid <= 4 &&
            v_tid >= 0 && v_tid <= 4 &&
            ((uint64_t)nkv * k->nb[1] <= (uint64_t)UINT32_MAX) &&
            ((uint64_t)nkv * v->nb[1] <= (uint64_t)UINT32_MAX) &&
            ((uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
            (!mask || ((uint64_t)nq * mask->nb[1] + (uint64_t)nkv * 2u <= (uint64_t)UINT32_MAX));
        if (can_w32_prefill) {
            const bool is_d64  = (dk <= 64u && dv <= 64u);
            const bool is_d128 = (!is_d64 && dk <= 128u && dv <= 128u);
            const bool is_f16  = (k_tid == 0 && v_tid == 0);
            const bool is_q8   = (k_tid == 3 && v_tid == 3);
            const bool can_f16x2 = is_f16 &&
                ((dk & 1u) == 0u) && ((dv & 1u) == 0u) &&
                ((k->nb[1] & 3u) == 0u) && ((v->nb[1] & 3u) == 0u) &&
                ((ka.ptr_k & 3u) == 0u) && ((ka.ptr_v & 3u) == 0u);
            const bool can_q8_f16x2 = is_q8 &&
                ((dk & 31u) == 0u) && ((dv & 31u) == 0u) &&
                ((k->nb[1] & 1u) == 0u) && ((v->nb[1] & 1u) == 0u) &&
                ((ka.ptr_k & 1u) == 0u) && ((ka.ptr_v & 1u) == 0u);
            struct spasm_kslot * kd = NULL;
            if (can_f16x2) {
                const char * defs_h = is_d64 ? "D_HEAD=64,KV_Q8=0" : (is_d128 ? "D_HEAD=128,KV_Q8=0" : "D_HEAD=256,KV_Q8=0");
                kd = SPASM_KD(bctx, "fa_w32_prefill_f16", defs_h);
            } else if (can_q8_f16x2) {
                const char * defs_q8 = is_d64 ? "D_HEAD=64,KV_Q8=1" : (is_d128 ? "D_HEAD=128,KV_Q8=1" : "D_HEAD=256,KV_Q8=1");
                kd = SPASM_KD(bctx, "fa_w32_prefill_f16", defs_q8);
            }
            if (kd == NULL && (is_d64 || is_d128) && !has_bias && arch_is_nv(bctx->dev_ctx->arch)) {
                const char * defs = is_d64
                    ? (is_f16 ? "D_HEAD=64,KV_F16_ONLY=1"  : "D_HEAD=64,KV_F16_ONLY=0")
                    : (is_f16 ? "D_HEAD=128,KV_F16_ONLY=1" : "D_HEAD=128,KV_F16_ONLY=0");
                kd = SPASM_KD(bctx, "fa_w32_prefill", defs);
            }
            if (kd != NULL) {
                const uint32_t q_tiles = (nq + 31u) / 32u;
                return dispatch_async(
                    bctx, kd,
                    q_tiles * 256u, hq, b,
                    256u, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
            }
        }

        struct spasm_kslot * kd_dec = SPASM_KD(bctx, "fa_gen", "IS_LARGE_D=0");
        if ((arch_is_gcn5(bctx->dev_ctx->arch) || arch_is_nv(bctx->dev_ctx->arch)) &&
            ((k_tid == 0 && v_tid == 0) || (k_tid == 3 && v_tid == 3)) &&
            (flags & 4096u) == 0u &&
            ((dk == 64u && dv == 64u) || (dk == 128u && dv == 128u) || (dk == 256u && dv == 256u))) {
            const bool is_q8_dec = (k_tid == 3);
            const char * defs_d = is_q8_dec
                ? ((dk == 64u) ? "D_HEAD=64,KV_Q8=1" : (dk == 128u ? "D_HEAD=128,KV_Q8=1" : "D_HEAD=256,KV_Q8=1"))
                : ((dk == 64u) ? "D_HEAD=64,KV_Q8=0" : (dk == 128u ? "D_HEAD=128,KV_Q8=0" : "D_HEAD=256,KV_Q8=0"));
            struct spasm_kslot * kd_fast = SPASM_KD(bctx, "fa_w64_decode_f16", defs_d);
            if (kd_fast != NULL) {
                kd_dec = kd_fast;
            }
        }

        const uint64_t base_wgs = (uint64_t)nq * (uint64_t)hq * (uint64_t)b;
        uint32_t n_splits = 1u;
        const uint32_t min_split_nkv = (arch_is_gcn5(bctx->dev_ctx->arch) && base_wgs >= 28u) ? 1024u : 256u;
        if (nkv >= min_split_nkv && base_wgs < 256u) {
            const uint32_t target_wgs = (nkv >= 4096u) ? 512u : 256u;
            uint32_t max_by_kv = nkv / 64u;
            if (max_by_kv > 64u) max_by_kv = 64u;
            n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (n_splits > max_by_kv) n_splits = max_by_kv;
            if (n_splits < 2u) n_splits = 1u;
        }
        if (n_splits > 1u &&
            (uint64_t)nq * (uint64_t)n_splits * 128u <= (uint64_t)UINT32_MAX) {
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)base_wgs * (size_t)n_splits * (size_t)partial_bytes;
            if (need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                const uint32_t split_kv = (nkv + n_splits - 1u) / n_splits;
                struct ka_flash_attn ka_sp = ka;
                ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
                ka_sp.flags        |= 64u;
                ka_sp.n_splits      = n_splits;
                ka_sp.split_kv      = split_kv;
                ka_sp.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, kd_dec,
                    nq * n_splits * 128u, hq, b,
                    128u, 1u, 1u,
                    0u, &ka_sp, sizeof(ka_sp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, n_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, kd_dec,
            nq * 128u, hq, b,
            128u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
    }

    /* Sparse-KV compacted gather WMMA path (RDNA 3.5, n_kv_max > 0 or fused TOP_K_MASK, F16/Q8_0/Q4_0 KV, decode & prefill) */
    const uint32_t sparse_tiles_per_kv = (rk2 + 15u) / 16u;
    const uint64_t sparse_y_groups_64 = (uint64_t)nq * (uint64_t)hkv * (uint64_t)sparse_tiles_per_kv;
    const bool can_sparse_wmma =
        (SPASM_K(bctx, "fa_sparse_compact") != NULL &&
         SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=0,FA_SPARSE=1") != NULL &&
         SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=1,FA_F16_ONLY=0,FA_SPARSE=1") != NULL) &&
        mask != NULL && n_kv_max > 0u &&
        max_bias == 0.0f && logit_softcap == 0.0f && !has_bias &&
        mask->type == GGML_TYPE_F16 &&
        (uint32_t)mask->ne[0] == nkv && (uint32_t)mask->ne[1] >= nq && mask->ne[2] == 1 &&
        nkv >= 4096u && (uint64_t)nkv >= 2u * (uint64_t)n_kv_max &&
        !k_bf16 && !v_bf16 && !q_f16 &&
        rk2 == rv2 && rk2 >= 1u &&
        sparse_y_groups_64 > 0u && sparse_y_groups_64 <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 16u == 0u) && (dv % 32u == 0u) &&
        (!(k_q8 || k_q4) || (dk % 32u == 0u)) &&
        (!(v_q8 || v_q4) || (dv % 32u == 0u)) &&
        ((uint64_t)nkv * k->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nkv * v->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nkv * 2u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * q->nb[1] + (uint64_t)hq * q->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)hq * dst->nb[1] + (uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * mask->nb[1] + (uint64_t)mask->ne[2] * mask->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * 256u <= (uint64_t)UINT32_MAX);

    if (can_sparse_wmma) {
        struct spasm_kslot * sp_kern = need_512 ? SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=1,FA_F16_ONLY=0,FA_SPARSE=1") : SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=0,FA_SPARSE=1");
        const uint32_t wg_x = need_512 ? 64u : 128u;
        const uint32_t kv_align = need_512 ? 32u : 128u;
        const uint32_t min_kv_split = need_512 ? 32u : 128u;
        const uint32_t sparse_y_groups = (uint32_t)sparse_y_groups_64;
        const uint64_t base_wgs = (uint64_t)sparse_y_groups * (uint64_t)b;

        const uint64_t idx_bytes_64 = (((uint64_t)ka.bm * (uint64_t)nq * (uint64_t)n_kv_max * 4u) + 255u) & ~(uint64_t)255u;

        uint32_t n_splits = 1u;
        const bool is_small_cu = (bctx->dev_ctx->cu_count > 0u && bctx->dev_ctx->cu_count < 32u);
        if (n_kv_max >= min_kv_split * 2u && base_wgs < (is_small_cu ? 64u : 192u)) {
            const uint32_t target_wgs = is_small_cu ? 64u : 192u;
            uint32_t max_by_kv = n_kv_max / min_kv_split;
            const uint32_t max_splits = need_512 ? 64u : 32u;
            if (max_by_kv > max_splits) max_by_kv = max_splits;
            n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (n_splits > max_by_kv) n_splits = max_by_kv;
            if (n_splits < 2u) n_splits = 1u;
        }
        uint32_t split_kv = n_kv_max;
        const uint32_t partial_bytes = need_512 ? 2064u : 1040u;
        uint64_t part_bytes_64 = 0u;
        if (n_splits > 1u && (uint64_t)n_splits * (uint64_t)wg_x <= (uint64_t)UINT32_MAX) {
            split_kv = (((n_kv_max + n_splits - 1u) / n_splits) + (kv_align - 1u)) & ~(kv_align - 1u);
            n_splits = (n_kv_max + split_kv - 1u) / split_kv;
            if (n_splits > 1u) {
                part_bytes_64 = (uint64_t)nq * (uint64_t)hq * (uint64_t)b * (uint64_t)n_splits * (uint64_t)partial_bytes;
            } else {
                split_kv = n_kv_max;
            }
        } else {
            n_splits = 1u;
        }
        if (idx_bytes_64 + part_bytes_64 > (64u << 20)) {
            n_splits = 1u;
            split_kv = n_kv_max;
            part_bytes_64 = 0u;
        }
        const uint64_t total_scratch_64 = idx_bytes_64 + part_bytes_64;
        if (total_scratch_64 <= (64u << 20) && claim_q8_1_scratch(bctx, (size_t)total_scratch_64)) {
            bctx->q8_1_valid = false;
            bctx->moe_tiles_valid = false;

            const uint64_t idx_va = bctx->q8_1_scratch_va;
            enum ggml_status st;
            struct ka_flash_attn ka_sp = ka;
            if (fused_tkm != NULL && SPASM_K(bctx, "fa_top_k_to_idx") != NULL) {
                const struct ggml_tensor * keep   = fused_tkm->src[0];
                const struct ggml_tensor * top_k  = fused_tkm->src[1];
                const struct ggml_tensor * score  = fused_tkm->src[2];
                const struct ggml_tensor * blocks = fused_tkm->src[3];
                const struct ggml_tensor * extra  = fused_tkm->src[4];
                const uint32_t n_top   = (uint32_t)top_k->ne[0];
                const uint32_t n_blk   = blocks ? (uint32_t)blocks->ne[0] : 1u;
                const uint32_t n_pick  = blocks ? (uint32_t)blocks->ne[1] : (score ? (uint32_t)score->ne[0] : nkv);
                const uint32_t n_extra = extra ? (uint32_t)extra->ne[0] : 0u;
                uint32_t keep_all_finite = 0u;
                if (keep->op == GGML_OP_FILL) {
                    float fval = 0.0f;
                    memcpy(&fval, keep->op_params, sizeof(float));
                    if (isfinite(fval)) {
                        keep_all_finite = 1u;
                    }
                }
                const uint32_t keep_m_nb1 = (keep->ne[1] == 1) ? 0u : (uint32_t)keep->nb[1];
                const uint32_t keep_m_nb2 = (keep->ne[2] == 1) ? 0u : (uint32_t)keep->nb[2];
                const uint32_t keep_m_nb3 = (keep->ne[3] == 1) ? 0u : (uint32_t)keep->nb[3];
                struct ka_fa_top_k_to_idx ka_tki = {
                    .ptr_mask        = tensor_va(keep),
                    .ptr_topk        = tensor_va(top_k),
                    .ptr_score       = score  ? tensor_va(score)  : 0u,
                    .ptr_blocks      = blocks ? tensor_va(blocks) : 0u,
                    .ptr_extra       = extra  ? tensor_va(extra)  : 0u,
                    .ptr_idx         = idx_va,
                    .n_kv            = nkv,
                    .n_top           = n_top,
                    .n_blk           = n_blk,
                    .n_pick          = n_pick,
                    .n_extra         = n_extra,
                    .n_kv_max        = n_kv_max,
                    .nq              = nq,
                    .hm              = ka.hm,
                    .mask_nb1        = keep_m_nb1,
                    .mask_nb2        = keep_m_nb2,
                    .mask_nb3        = keep_m_nb3,
                    .keep_all_finite = keep_all_finite,
                    .topk_nb0        = (uint32_t)top_k->nb[0],
                    .topk_nb1        = (top_k->ne[1] == 1) ? 0u : (uint32_t)top_k->nb[1],
                    .topk_nb2        = (top_k->ne[2] == 1) ? 0u : (uint32_t)top_k->nb[2],
                    .topk_nb3        = (top_k->ne[3] == 1) ? 0u : (uint32_t)top_k->nb[3],
                    .score_nb0       = score  ? (uint32_t)score->nb[0]  : 0u,
                    .score_nb1       = (score && score->ne[1] > 1) ? (uint32_t)score->nb[1] : 0u,
                    .score_nb2       = (score && score->ne[2] > 1) ? (uint32_t)score->nb[2] : 0u,
                    .score_nb3       = (score && score->ne[3] > 1) ? (uint32_t)score->nb[3] : 0u,
                    .blk_nb0         = blocks ? (uint32_t)blocks->nb[0] : 0u,
                    .blk_nb1         = blocks ? (uint32_t)blocks->nb[1] : 0u,
                    .extra_nb0       = extra  ? (uint32_t)extra->nb[0]  : 0u,
                    .extra_nb1       = (extra && extra->ne[1] > 1) ? (uint32_t)extra->nb[1] : 0u,
                    .extra_nb2       = (extra && extra->ne[2] > 1) ? (uint32_t)extra->nb[2] : 0u,
                    .extra_nb3       = (extra && extra->ne[3] > 1) ? (uint32_t)extra->nb[3] : 0u,
                    .pad             = {0u, 0u},
                };
                st = dispatch_async(
                    bctx, SPASM_K(bctx, "fa_top_k_to_idx"),
                    nq * 256u, ka.hm, ka.bm,
                    256u, 1u, 1u,
                    0u, &ka_tki, sizeof(ka_tki)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                ka_sp.ptr_mask = tensor_va(keep);
                ka_sp.m_nb1    = keep_m_nb1;
                ka_sp.m_nb2    = keep_m_nb2;
                ka_sp.m_nb3    = keep_m_nb3;
            } else {
                struct ka_fa_sparse_compact ka_cmp = {
                    .ptr_mask = ka.ptr_mask,
                    .ptr_idx  = idx_va,
                    .nkv      = nkv,
                    .n_kv_max = n_kv_max,
                    .nq       = nq,
                    .hm       = ka.hm,
                    .m_nb1    = ka.m_nb1,
                    .m_nb2    = ka.m_nb2,
                    .m_nb3    = ka.m_nb3,
                    .pad      = 0u,
                };
                st = dispatch_async(
                    bctx, SPASM_K(bctx, "fa_sparse_compact"),
                    nq * 256u, ka.hm, ka.bm,
                    256u, 1u, 1u,
                    0u, &ka_cmp, sizeof(ka_cmp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
            }

            ka_sp.ptr_bias_tbl = idx_va;
            ka_sp.bt_nb1       = n_kv_max;
            ka_sp.bt_nb2       = hkv;
            ka_sp.bi_nb1       = sparse_tiles_per_kv;

            if (n_splits > 1u) {
                const uint64_t part_va = idx_va + idx_bytes_64;
                ka_sp.ptr_dst       = part_va;
                ka_sp.flags        |= 64u;
                ka_sp.n_splits      = n_splits;
                ka_sp.split_kv      = split_kv;
                ka_sp.partial_bytes = partial_bytes;

                st = dispatch_async(
                    bctx, sp_kern,
                    n_splits * wg_x, sparse_y_groups, b,
                    wg_x, 1u, 1u,
                    0u, &ka_sp, sizeof(ka_sp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, part_va, sinks, dst,
                    dv, nq, hq, b, n_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }

            return dispatch_async(
                bctx, sp_kern,
                wg_x, sparse_y_groups, b,
                wg_x, 1u, 1u,
                0u, &ka_sp, sizeof(ka_sp)
            );
        }
    }

    /* RDNA 3.5 native Wave64 GQA-2 2x-pipelined F16 split-KV decode (nq=1, D=128/256, rk2=2) */
    const bool can_fa_f16_r35_gqa2 =
        SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=2,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=1,SPLIT_SKIP_EMPTY=1,MAP_D_OFF=0") != NULL &&
        !any_ext && !has_bias && !q_f16 &&
        nq == 1u &&
        rk2 == 2u && rv2 == 2u &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        hkv > 0u && hkv <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_f16_r35_gqa2) {
        struct ka_flash_attn ka_g2 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_g2.m_nb1 = 0u;
        }
        const uint64_t base_wgs = (uint64_t)hkv * (uint64_t)b;
        const uint32_t min_kv_split = (base_wgs >= 16u) ? 256u : 64u;
        uint32_t g2_splits = 1u;
        if (nkv >= min_kv_split * 2u && base_wgs < 64u) {
            const uint32_t target_wgs = 64u;
            uint32_t max_by_kv = nkv / min_kv_split;
            if (max_by_kv > 64u) max_by_kv = 64u;
            g2_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (g2_splits > max_by_kv) g2_splits = max_by_kv;
            if (g2_splits < 2u) g2_splits = 1u;
        }
        if (g2_splits > 1u && (uint64_t)g2_splits * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + g2_splits - 1u) / g2_splits) + 3u) & ~3u;
            g2_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g2_splits * (size_t)partial_bytes;
            if (g2_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g2.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g2.flags        |= 64u;
                ka_g2.n_splits      = g2_splits;
                ka_g2.split_kv      = split_kv;
                ka_g2.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=2,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=1,SPLIT_SKIP_EMPTY=1,MAP_D_OFF=0"),
                    g2_splits * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g2, sizeof(ka_g2)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, g2_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=2,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=1,SPLIT_SKIP_EMPTY=1,MAP_D_OFF=0"),
            64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g2, sizeof(ka_g2)
        );
    }

    /* RDNA 3.5 native Wave64 GQA-8 2x-pipelined F16, Q8_0, K8V4 & K4V4 split-KV decode (D=128/256) */
    const bool gqa8_f16_kv  = !any_ext && SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=8,IS_Q8=0,O_AFTER_TMP=1,WGX_MODE=1,SKIP_LOOP=2,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0") != NULL;
    const bool gqa8_q8_kv   = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                              SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=8,IS_Q8=1,O_AFTER_TMP=1,WGX_MODE=1,SKIP_LOOP=2,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0") != NULL;
    const bool gqa8_k8v4_kv = k_q8 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=8,IS_K4V4=0,HAS_D512=1,HAS_BIAS=0") != NULL;
    const bool gqa8_k4v4_kv = k_q4 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=8,IS_K4V4=1,HAS_D512=1,HAS_BIAS=0") != NULL;
    const bool gqa8_rk_ok   = (rk2 == 8u && rv2 == 8u) ||
                              ((gqa8_k8v4_kv || gqa8_k4v4_kv) && dk > 128u &&
                               rk2 >= 8u && (rk2 % 8u) == 0u && rv2 >= 8u && (rv2 % 8u) == 0u);
    const bool can_fa_r35_gqa8 =
        (gqa8_f16_kv || gqa8_q8_kv || gqa8_k8v4_kv || gqa8_k4v4_kv) &&
        (!bctx->has_wmma_rdna4 || dk <= 128u) &&
        !has_bias && !q_f16 &&
        nq == 1u &&
        gqa8_rk_ok &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u) ||
         ((gqa8_k8v4_kv || gqa8_k4v4_kv) && dk == 512u && dv == 512u)) &&
        hq >= 8u && (hq % 8u) == 0u && (hq / 8u) <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_r35_gqa8) {
        struct spasm_kslot * g8_kern = gqa8_k4v4_kv
            ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=8,IS_K4V4=1,HAS_D512=1,HAS_BIAS=0")
            : (gqa8_k8v4_kv
                ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=8,IS_K4V4=0,HAS_D512=1,HAS_BIAS=0")
                : (gqa8_q8_kv
                    ? SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=8,IS_Q8=1,O_AFTER_TMP=1,WGX_MODE=1,SKIP_LOOP=2,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0")
                    : SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=8,IS_Q8=0,O_AFTER_TMP=1,WGX_MODE=1,SKIP_LOOP=2,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0")));
        struct ka_flash_attn ka_g8 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_g8.m_nb1 = 0u;
        }
        const uint32_t n_q_groups = hq / 8u;
        const uint64_t base_wgs = (uint64_t)n_q_groups * (uint64_t)b;
        const uint32_t min_kv_split = (base_wgs >= 16u) ? 256u : 64u;
        uint32_t g8_splits = 1u;
        if (nkv >= min_kv_split * 2u && base_wgs < 96u) {
            const uint32_t target_wgs = (nkv >= 8192u) ? 96u : 64u;
            uint32_t max_by_kv = nkv / min_kv_split;
            if (max_by_kv > 64u) max_by_kv = 64u;
            g8_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (g8_splits > max_by_kv) g8_splits = max_by_kv;
            if (g8_splits < 2u) g8_splits = 1u;
        }
        if (g8_splits > 1u && (uint64_t)g8_splits * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + g8_splits - 1u) / g8_splits) + 7u) & ~7u;
            g8_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g8_splits * (size_t)partial_bytes;
            if (g8_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g8.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g8.flags        |= 64u;
                ka_g8.n_splits      = g8_splits;
                ka_g8.split_kv      = split_kv;
                ka_g8.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, g8_kern,
                    g8_splits * 64u, n_q_groups, b,
                    64u, 1u, 1u,
                    0u, &ka_g8, sizeof(ka_g8)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, g8_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, g8_kern,
            64u, n_q_groups, b,
            64u, 1u, 1u,
            0u, &ka_g8, sizeof(ka_g8)
        );
    }

    /* RDNA 3.5 native Wave64 GQA-6 2x-pipelined Q8_0/K8V4/K4V4 (and D=128 F16) split-KV decode (1.0x K/V DRAM reads!) */
    const bool gqa6_f16_kv  = !any_ext && dk == 128u && dv == 128u && SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=6,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0") != NULL;
    const bool gqa6_q8_kv   = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                              SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=6,IS_Q8=1,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0") != NULL;
    const bool gqa6_k8v4_kv = k_q8 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=6,IS_K4V4=0,HAS_D512=0,HAS_BIAS=0") != NULL;
    const bool gqa6_k4v4_kv = k_q4 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=6,IS_K4V4=1,HAS_D512=0,HAS_BIAS=0") != NULL;
    const bool can_fa_r35_gqa6 =
        (gqa6_f16_kv || gqa6_q8_kv || gqa6_k8v4_kv || gqa6_k4v4_kv) &&
        (!bctx->has_wmma_rdna4 || dk <= 128u) &&
        !has_bias && !q_f16 &&
        nq == 1u &&
        rk2 == 6u && rv2 == 6u &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        hkv > 0u && hkv <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_r35_gqa6) {
        struct spasm_kslot * g6_kern = gqa6_k4v4_kv
            ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=6,IS_K4V4=1,HAS_D512=0,HAS_BIAS=0")
            : (gqa6_k8v4_kv
                ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=6,IS_K4V4=0,HAS_D512=0,HAS_BIAS=0")
                : (gqa6_q8_kv
                    ? SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=6,IS_Q8=1,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0")
                    : SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=6,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=0,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0")));
        struct ka_flash_attn ka_g6 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_g6.m_nb1 = 0u;
        }
        const uint64_t base_wgs = (uint64_t)hkv * (uint64_t)b;
        const uint32_t min_kv_split = (base_wgs >= 16u) ? 256u : 64u;
        uint32_t g6_splits = 1u;
        if (nkv >= min_kv_split * 2u && base_wgs < 128u) {
            const uint32_t target_wgs = (nkv >= 8192u) ? 128u : 64u;
            uint32_t max_by_kv = nkv / min_kv_split;
            if (max_by_kv > 64u) max_by_kv = 64u;
            g6_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (g6_splits > max_by_kv) g6_splits = max_by_kv;
            if (g6_splits < 2u) g6_splits = 1u;
        }
        if (g6_splits > 1u && (uint64_t)g6_splits * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + g6_splits - 1u) / g6_splits) + 3u) & ~3u;
            g6_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g6_splits * (size_t)partial_bytes;
            if (g6_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g6.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g6.flags        |= 64u;
                ka_g6.n_splits      = g6_splits;
                ka_g6.split_kv      = split_kv;
                ka_g6.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, g6_kern,
                    g6_splits * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g6, sizeof(ka_g6)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, g6_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, g6_kern,
            64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g6, sizeof(ka_g6)
        );
    }

    /* RDNA 3.5 native Wave64 GQA-3/2 2x-pipelined F16, Q8_0, K8V4 & K4V4 split-KV decode (nq=1, D=128/256, rk2=2/3/6) */
    const bool gqa3_f16_kv  = !any_ext && !has_bias && SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=3,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=3,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=2") != NULL;
    const bool gqa3_q8_kv   = k_q8 && v_q8 && !k_bf16 && !v_bf16 && !k_q4 && !v_q4 &&
                              SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=0,V_IS_Q8=1,HAS_D512=0,HAS_BIAS=1") != NULL;
    const bool gqa3_k8v4_kv = k_q8 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=0,HAS_D512=0,HAS_BIAS=1") != NULL;
    const bool gqa3_k4v4_kv = k_q4 && v_q4 && SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=1,HAS_D512=0,HAS_BIAS=1") != NULL;
    const bool gqa3_quant_kv = gqa3_q8_kv || gqa3_k8v4_kv || gqa3_k4v4_kv;
    const bool can_fa_r35_gqa3 =
        (gqa3_f16_kv || gqa3_quant_kv) &&
        (!bctx->has_wmma_rdna4 || dk <= 128u) &&
        !q_f16 &&
        nq == 1u &&
        rk2 == rv2 && (rk2 == 3u || (rk2 == 2u && gqa3_quant_kv && !has_bias) || (rk2 == 6u && (gqa3_quant_kv || dk == 128u))) &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        hkv > 0u && hkv <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_r35_gqa3) {
        struct spasm_kslot * g3_kern = gqa3_k4v4_kv
            ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=1,HAS_D512=0,HAS_BIAS=1")
            : (gqa3_k8v4_kv
                ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=0,HAS_D512=0,HAS_BIAS=1")
                : (gqa3_q8_kv
                    ? SPASM_KD(bctx, "fa_k8v4_k4v4_gqa_vec", "GQA=3,IS_K4V4=0,V_IS_Q8=1,HAS_D512=0,HAS_BIAS=1")
                    : SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=3,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=3,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=2")));
        struct ka_flash_attn ka_g3 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_g3.m_nb1 = 0u;
        }
        const uint32_t groups_per_kv = (rk2 == 6u) ? 2u : 1u;
        const uint64_t base_wgs = (uint64_t)groups_per_kv * (uint64_t)hkv * (uint64_t)b;
        const uint32_t min_kv_split = (base_wgs >= 16u) ? 256u : 64u;
        uint32_t g3_splits = 1u;
        if (nkv >= min_kv_split * 2u && base_wgs < 128u) {
            const uint32_t target_wgs = (nkv >= 8192u) ? 128u : 64u;
            uint32_t max_by_kv = nkv / min_kv_split;
            if (max_by_kv > 64u) max_by_kv = 64u;
            g3_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (g3_splits > max_by_kv) g3_splits = max_by_kv;
            if (g3_splits < 2u) g3_splits = 1u;
        }
        if (g3_splits > 1u && (uint64_t)g3_splits * (uint64_t)groups_per_kv * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + g3_splits - 1u) / g3_splits) + 3u) & ~3u;
            g3_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g3_splits * (size_t)partial_bytes;
            if (g3_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g3.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g3.flags        |= 64u;
                ka_g3.n_splits      = g3_splits;
                ka_g3.split_kv      = split_kv;
                ka_g3.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, g3_kern,
                    g3_splits * groups_per_kv * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g3, sizeof(ka_g3)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, g3_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, g3_kern,
            groups_per_kv * 64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g3, sizeof(ka_g3)
        );
    }

    /* RDNA 3.5 native Wave64 Zero-LDS GQA-4 2x-pipelined F16 split-KV decode (nq=1, D=128/256, rk2=4/8) */
    const bool can_fa_f16_r35_gqa4 =
        SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=4,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=2,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0") != NULL &&
        !any_ext && !has_bias && !q_f16 &&
        nq == 1u &&
        rk2 == rv2 && (rk2 == 4u || rk2 == 8u) &&
        ((flags & 8u) == 0u) &&
        (!mask || mask->ne[2] == 1) &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        (nkv <= 4096u || (dk == 256u && rk2 == 8u)) &&
        hkv > 0u && hkv <= 65535u && b <= 65535u &&
        ((uint64_t)k->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 4u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_f16_r35_gqa4) {
        struct ka_flash_attn ka_g4 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_g4.m_nb1 = 0u;
        }
        const uint32_t groups_per_kv = rk2 / 4u;
        const uint64_t base_wgs = (uint64_t)groups_per_kv * (uint64_t)hkv * (uint64_t)b;
        const uint32_t min_kv_split = (dk == 256u) ? 64u : 64u;
        uint32_t g4_splits = 1u;
        if (nkv >= min_kv_split * 2u && base_wgs < 64u) {
            const uint32_t target_wgs = 64u;
            uint32_t max_by_kv = nkv / min_kv_split;
            if (max_by_kv > 64u) max_by_kv = 64u;
            g4_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (g4_splits > max_by_kv) g4_splits = max_by_kv;
            if (g4_splits < 2u) g4_splits = 1u;
        }
        if (g4_splits > 1u && (uint64_t)g4_splits * (uint64_t)groups_per_kv * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + g4_splits - 1u) / g4_splits) + 3u) & ~3u;
            g4_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)g4_splits * (size_t)partial_bytes;
            if (g4_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_g4.ptr_dst       = bctx->q8_1_scratch_va;
                ka_g4.flags        |= 64u;
                ka_g4.n_splits      = g4_splits;
                ka_g4.split_kv      = split_kv;
                ka_g4.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=4,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=2,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0"),
                    g4_splits * groups_per_kv * 64u, hkv, b,
                    64u, 1u, 1u,
                    0u, &ka_g4, sizeof(ka_g4)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, g4_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, SPASM_KD(bctx, "fa_f16_q8_gqa_vec", "GQA=4,IS_Q8=0,O_AFTER_TMP=0,WGX_MODE=2,SKIP_LOOP=0,SPLIT_SKIP_EMPTY=0,MAP_D_OFF=0"),
            groups_per_kv * 64u, hkv, b,
            64u, 1u, 1u,
            0u, &ka_g4, sizeof(ka_g4)
        );
    }

    /* High-GQA + query-token-folded WMMA split-KV path (nq=1..16, F16/Q8_0/Q4_0 KV, optional has_bias) */
    const uint32_t total_gqa_rows = nq * rk2;
    const uint32_t tiles_per_kv   = (total_gqa_rows + 15u) / 16u;
    const uint32_t n_wmma_y_groups = hkv * tiles_per_kv;
    const bool can_gqa_wmma =
        (SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=0") != NULL && SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=1,FA_F16_ONLY=0") != NULL) &&
        !k_bf16 && !v_bf16 &&
        nq >= 1u && (nq <= 16u || (nq <= 32u && rk2 >= 8u)) &&
        rk2 == rv2 && rk2 >= 1u && (rk2 >= 2u || nq >= 2u) &&
        n_wmma_y_groups > 0u && n_wmma_y_groups <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 16u == 0u) && (dv % 16u == 0u) &&
        ((!k_q8 && !k_q4) || (dk % 32u == 0u)) &&
        ((!v_q8 && !v_q4) || (dv % 32u == 0u)) &&
        (k->nb[1] <= (size_t)(UINT32_MAX / 128u)) &&
        (v->nb[1] <= (size_t)(UINT32_MAX / 128u)) &&
        ((uint64_t)nq * q->nb[1] + (uint64_t)hq * q->nb[2] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)hq * dst->nb[1] + (uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
        (!mask || ((uint64_t)nq * mask->nb[1] + (uint64_t)mask->ne[2] * mask->nb[2] <= (uint64_t)UINT32_MAX)) &&
        (!has_bias || ((uint64_t)nq * bias_table->nb[2] + (uint64_t)hq * bias_table->nb[1] <= (uint64_t)UINT32_MAX &&
                       (uint64_t)nq * bias_indices->nb[1] <= (uint64_t)UINT32_MAX));

    if (can_gqa_wmma) {
        const bool use_r35_128 =
            !need_512 && dk <= 128u && dv <= 128u &&
            SPASM_K(bctx, "flash_attn_gqa_wmma_128") != NULL;
        const bool use_r35_f16_256 =
            !need_512 && !use_r35_128 && !any_ext && dk == 256u && dv == 256u &&
            SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=1") != NULL;
        struct spasm_kslot * gqa_w_kern = need_512
            ? SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=1,FA_F16_ONLY=0")
            : (use_r35_128 ? SPASM_K(bctx, "flash_attn_gqa_wmma_128")
                           : (use_r35_f16_256 ? SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=1") : SPASM_KD(bctx, "fa_gqa_wmma", "FA_IS_512=0,FA_F16_ONLY=0")));
        const uint32_t wg_x = use_r35_128 ? 32u : (need_512 ? 64u : 128u);
        const uint32_t kv_align = (use_r35_128 || need_512) ? 32u : 128u;
        const uint32_t min_kv_split = (use_r35_128 || need_512) ? 64u : 128u;
        const uint64_t base_wgs = (uint64_t)n_wmma_y_groups * (uint64_t)b;

        struct ka_flash_attn ka_gqa = ka;
        if (mask && mask->ne[1] == 1) {
            ka_gqa.m_nb1 = 0u;
        }

        uint32_t n_splits = 1u;
        const bool is_small_cu = (bctx->dev_ctx->cu_count > 0u && bctx->dev_ctx->cu_count < 32u);
        const uint32_t max_base_wgs = use_r35_128 ? 128u : (is_small_cu ? 64u : 192u);
        if (nkv >= min_kv_split * 2u && base_wgs < max_base_wgs) {
            const uint32_t target_wgs = use_r35_128
                ? ((base_wgs <= 8u)
                    ? ((nkv >= 8192u) ? 64u : (k_q8 ? 32u : 64u))
                    : ((nkv >= 8192u) ? 128u : 64u))
                : (is_small_cu
                    ? (need_512 ? ((nkv >= 2048u) ? 64u : 32u)
                                : ((use_r35_f16_256 && nkv >= 4096u && base_wgs <= 8u) ? 16u : 64u))
                    : (need_512
                        ? ((nkv >= 2048u) ? 192u : 128u)
                        : ((nkv >= 8192u && base_wgs <= 8u) ? 256u : 128u)));
            uint32_t max_by_kv = nkv / min_kv_split;
            const uint32_t max_splits = need_512
                ? ((hq * nq <= 32u) ? 192u : 64u)
                : ((hq * nq >= 64u) ? 32u : 64u);
            if (max_by_kv > max_splits) max_by_kv = max_splits;
            n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
            if (n_splits > max_by_kv) n_splits = max_by_kv;
            if (n_splits < 2u) n_splits = 1u;
        }
        if (n_splits > 1u && (uint64_t)n_splits * (uint64_t)wg_x <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + n_splits - 1u) / n_splits) + (kv_align - 1u)) & ~(kv_align - 1u);
            n_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = use_r35_128 ? 528u : (need_512 ? 2064u : 1040u);
            const size_t need_bytes = (size_t)((uint64_t)nq * (uint64_t)hq * (uint64_t)b) * (size_t)n_splits * (size_t)partial_bytes;
            if (n_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                ka_gqa.ptr_dst       = bctx->q8_1_scratch_va;
                ka_gqa.flags        |= 64u;
                ka_gqa.n_splits      = n_splits;
                ka_gqa.split_kv      = split_kv;
                ka_gqa.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, gqa_w_kern,
                    n_splits * wg_x, n_wmma_y_groups, b,
                    wg_x, 1u, 1u,
                    0u, &ka_gqa, sizeof(ka_gqa)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, n_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, gqa_w_kern,
            wg_x, n_wmma_y_groups, b,
            wg_x, 1u, 1u,
            0u, &ka_gqa, sizeof(ka_gqa)
        );
    }

    /* High-GQA multi-Q-head decode / small-verify fallback (non-16-aligned dk/dv) */
    const uint32_t g_per_kv = (rk2 + 7u) / 8u;
    const uint32_t n_q_groups = (rk2 > 0u) ? ((hq / rk2) * g_per_kv) : 0u;
    const bool can_gqa8 =
        !has_bias &&
        !k_bf16 && !v_bf16 && ((!k_q4 && !v_q4) || need_512) &&
        nq >= 1u && nq <= 15u &&
        rk2 == rv2 && rk2 >= 4u &&
        n_q_groups > 0u && n_q_groups <= 65535u && b <= 65535u &&
        dk <= 512u && dv <= 512u &&
        (dk % 2u == 0u) && (dv % 2u == 0u) &&
        ((!k_q8 && !k_q4) || (dk % 32u == 0u)) &&
        ((!v_q8 && !v_q4) || (dv % 32u == 0u));

    const bool has_fa_wmma_unified =
        SPASM_KD(bctx, "fa_wmma_bq64", "FA_D_MAX=128,FA_LDS_BYTES=10304,FA_SWAP_XY=1,FA_Q_IN_VGPR=1,FA_BIAS_FAST=1") != NULL &&
        SPASM_KD(bctx, "fa_wmma_bq64", "FA_D_MAX=256,FA_LDS_BYTES=54528,FA_SWAP_XY=0,FA_Q_IN_VGPR=0,FA_BIAS_FAST=0") != NULL &&
        SPASM_K(bctx, "flash_attn_wmma_512") != NULL &&
        dk <= 512u && dv <= 512u &&
        !k_bf16 && !v_bf16;

    const bool can_wmma =
        (has_fa_wmma_unified || (bctx->has_wmma_rdna4 && need_576 && !any_ext)) &&
        (dk <= 576u && dv <= 512u) &&
        (!need_576 || !any_ext) &&
        (nq >= 16u || (nq >= 2u && !can_gqa8 && (hq * b >= 16u || nq >= 4u))) &&
        ((dk <= 128u && dv <= 128u && !k_q8 && !v_q8 && !k_q4 && !v_q4)
            ? ((dk % 8u == 0u) && (dv % 8u == 0u))
            : ((dk % 16u == 0u) && (dv % 16u == 0u))) &&
        ((!k_q8 && !k_q4) || (dk % 32u == 0u)) &&
        ((!v_q8 && !v_q4) || (dv % 32u == 0u)) &&
        (k->nb[1] <= (size_t)(UINT32_MAX / 32u)) &&
        (v->nb[1] <= (size_t)(UINT32_MAX / 32u)) &&
        ((uint64_t)nq * q->nb[1] <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)nq * dst->nb[2] <= (uint64_t)UINT32_MAX) &&
        (!mask || ((uint64_t)nq * mask->nb[1] <= (uint64_t)UINT32_MAX)) &&
        (!has_bias || ((uint64_t)16u * bias_table->nb[2] + (uint64_t)bias_table->nb[1] <= (uint64_t)UINT32_MAX &&
                       (uint64_t)16u * bias_indices->nb[1] + (uint64_t)nkv * 4u <= (uint64_t)UINT32_MAX));

    if (can_wmma) {
        struct spasm_kslot * kern;
        if (need_576) {
            kern = bctx->has_wmma_rdna4 ? SPASM_KR4(bctx, "flash_attn_f16_wmma_576") : NULL;
        } else {
            /* Unified RDNA 3.5 / RDNA 4 WMMA FA kernels handle F16, Q8_0, Q4_0, and all mixed KV on-the-fly */
            kern = need_512
                ? ((nq >= 32u && SPASM_K(bctx, "flash_attn_wmma_512_bq32") != NULL)
                    ? SPASM_K(bctx, "flash_attn_wmma_512_bq32")
                    : SPASM_K(bctx, "flash_attn_wmma_512"))
                : ((dk <= 128u && dv <= 128u)
                    ? SPASM_KD(bctx, "fa_wmma_bq64", "FA_D_MAX=128,FA_LDS_BYTES=10304,FA_SWAP_XY=1,FA_Q_IN_VGPR=1,FA_BIAS_FAST=1")
                    : SPASM_KD(bctx, "fa_wmma_bq64", "FA_D_MAX=256,FA_LDS_BYTES=54528,FA_SWAP_XY=0,FA_Q_IN_VGPR=0,FA_BIAS_FAST=0"));
        }
        if (kern != NULL) {
            uint32_t wg_x = 128u;
            uint32_t q_tiles = need_512 ? ((nq + 31u) / 32u) : ((nq + 63u) / 64u);
            if (kern == SPASM_K(bctx, "flash_attn_wmma_512_bq32")) {
                wg_x = 256u;
                q_tiles = (nq + 31u) / 32u;
            } else if (kern == SPASM_K(bctx, "flash_attn_wmma_512")) {
                wg_x = 64u;
                q_tiles = (nq + 15u) / 16u;
            }
            if (kern == SPASM_KD(bctx, "fa_wmma_bq64", "FA_D_MAX=128,FA_LDS_BYTES=10304,FA_SWAP_XY=1,FA_Q_IN_VGPR=1,FA_BIAS_FAST=1") || kern == SPASM_K(bctx, "flash_attn_wmma_512_bq32")) {
                return dispatch_async(
                    bctx, kern,
                    hq * wg_x, q_tiles, b,
                    wg_x, 1u, 1u,
                    0u, &ka, sizeof(ka)
                );
            }
            return dispatch_async(
                bctx, kern,
                q_tiles * wg_x, hq, b,
                wg_x, 1u, 1u,
                0u, &ka, sizeof(ka)
            );
        }
    }

    if (can_gqa8) {
        struct spasm_kslot * gqa_kern;
        uint32_t gqa_bkv;
        if (need_512) {
            gqa_kern = SPASM_KD(bctx, "fa_gqa8_vec", "D_MAX=512");
            gqa_bkv = 8u;
        } else if (dk <= 64u && dv <= 64u) {
            gqa_kern = SPASM_KD(bctx, "fa_gqa8_vec", "D_MAX=64");
            gqa_bkv = 32u;
        } else if (dk <= 128u && dv <= 128u) {
            gqa_kern = SPASM_KD(bctx, "fa_gqa8_vec", "D_MAX=128");
            gqa_bkv = 16u;
        } else {
            gqa_kern = SPASM_KD(bctx, "fa_gqa8_vec", "D_MAX=256");
            gqa_bkv = 8u;
        }
        const uint64_t gqa_base_wgs = (uint64_t)n_q_groups * (uint64_t)b;
        const uint64_t gqa_tot_wgs  = gqa_base_wgs * (uint64_t)nq;
        uint32_t gqa_splits = 1u;
        if (nkv >= 128u && gqa_tot_wgs < 256u) {
            const uint32_t target_wgs = (nkv >= 2048u && gqa_tot_wgs <= 8u) ? 256u : 128u;
            uint32_t max_by_kv = nkv / gqa_bkv;
            const uint32_t max_splits = (hq >= 32u) ? 32u : 64u;
            if (max_by_kv > max_splits) max_by_kv = max_splits;
            gqa_splits = (uint32_t)((target_wgs + gqa_tot_wgs - 1u) / gqa_tot_wgs);
            if (gqa_splits > max_by_kv) gqa_splits = max_by_kv;
            if (gqa_splits < 2u) gqa_splits = 1u;
        }
        const uint64_t mask_q_step = (mask && mask->ne[1] > 1) ? (uint64_t)mask->nb[1] : 0u;
        if (gqa_splits > 1u && (uint64_t)gqa_splits * 256u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + gqa_splits - 1u) / gqa_splits) + (gqa_bkv - 1u)) & ~(gqa_bkv - 1u);
            gqa_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = need_512 ? 2064u : 1040u;
            const size_t slice_bytes = (size_t)((uint64_t)hq * (uint64_t)b) * (size_t)gqa_splits * (size_t)partial_bytes;
            const size_t need_bytes  = slice_bytes * (size_t)nq;
            if (gqa_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                const bool saved_nb = bctx->next_no_barrier;
                for (uint32_t qi = 0u; qi < nq; qi++) {
                    struct ka_flash_attn ka_sp = ka;
                    ka_sp.ptr_q         = ka.ptr_q + (uint64_t)qi * (uint64_t)q->nb[1];
                    ka_sp.ptr_mask      = mask ? (ka.ptr_mask + (uint64_t)qi * mask_q_step) : 0u;
                    ka_sp.ptr_dst       = bctx->q8_1_scratch_va + (uint64_t)qi * (uint64_t)slice_bytes;
                    ka_sp.nq            = 1u;
                    ka_sp.flags        |= 64u;
                    ka_sp.n_splits      = gqa_splits;
                    ka_sp.split_kv      = split_kv;
                    ka_sp.partial_bytes = partial_bytes;
                    bctx->next_no_barrier = (qi == 0u) ? saved_nb : true;
                    enum ggml_status st = dispatch_async(
                        bctx, gqa_kern,
                        gqa_splits * 256u, n_q_groups, b,
                        256u, 1u, 1u,
                        0u, &ka_sp, sizeof(ka_sp)
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                for (uint32_t qi = 0u; qi < nq; qi++) {
                    bctx->next_no_barrier = (qi > 0u);
                    enum ggml_status st = dispatch_fa_split_reduce(
                        bctx, bctx->q8_1_scratch_va + (uint64_t)qi * (uint64_t)slice_bytes,
                        sinks, dst, dv, 1u, hq, b, gqa_splits, partial_bytes, flags, qi,
                        fused_gate, final_dst, used_fused_gate
                    );
                    if (st != GGML_STATUS_SUCCESS) {
                        return st;
                    }
                }
                return GGML_STATUS_SUCCESS;
            }
        }
        const bool saved_nb = bctx->next_no_barrier;
        for (uint32_t qi = 0u; qi < nq; qi++) {
            struct ka_flash_attn ka_q = ka;
            ka_q.ptr_q    = ka.ptr_q + (uint64_t)qi * (uint64_t)q->nb[1];
            ka_q.ptr_mask = mask ? (ka.ptr_mask + (uint64_t)qi * mask_q_step) : 0u;
            ka_q.ptr_dst  = ka.ptr_dst + (uint64_t)qi * (uint64_t)dst->nb[2];
            ka_q.nq       = 1u;
            bctx->next_no_barrier = (qi == 0u) ? saved_nb : true;
            enum ggml_status st = dispatch_async(
                bctx, gqa_kern,
                256u, n_q_groups, b,
                256u, 1u, 1u,
                0u, &ka_q, sizeof(ka_q)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* RDNA 3.5 native Wave64 1-Wave64/WG zero-LDS sub-group b128 2x-pipelined F16 split-KV decode */
    const bool can_fa_f16_r35_vec =
        SPASM_K(bctx, "flash_attn_f16_vec_w64") != NULL &&
        !any_ext && !has_bias && !q_f16 &&
        ((dk == 128u && dv == 128u) || (dk == 256u && dv == 256u)) &&
        ((uint64_t)k->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX) &&
        ((uint64_t)v->nb[1] * 8u + 512u <= (uint64_t)UINT32_MAX);

    if (can_fa_f16_r35_vec) {
        struct ka_flash_attn ka_r35 = ka;
        if (mask && mask->ne[1] == 1) {
            ka_r35.m_nb1 = 0u;
        }
        const uint64_t r35_base_wgs = (uint64_t)nq * (uint64_t)hq * (uint64_t)b;
        uint32_t r35_splits = 1u;
        if (nkv >= 256u && r35_base_wgs < 64u) {
            const uint32_t target_wgs = 64u;
            uint32_t max_by_kv = nkv / 64u;
            if (max_by_kv > 64u) max_by_kv = 64u;
            r35_splits = (uint32_t)((target_wgs + r35_base_wgs - 1u) / r35_base_wgs);
            if (r35_splits > max_by_kv) r35_splits = max_by_kv;
            if (r35_splits < 2u) r35_splits = 1u;
        }
        if (r35_splits > 1u &&
            (uint64_t)nq * (uint64_t)r35_splits * 64u <= (uint64_t)UINT32_MAX) {
            const uint32_t split_kv = (((nkv + r35_splits - 1u) / r35_splits) + 7u) & ~7u;
            r35_splits = (nkv + split_kv - 1u) / split_kv;
            const uint32_t partial_bytes = (dv > 256u) ? 2064u : 1040u;
            const size_t need_bytes = (size_t)r35_base_wgs * (size_t)r35_splits * (size_t)partial_bytes;
            if (r35_splits > 1u && need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
                bctx->q8_1_valid = false;
                bctx->moe_tiles_valid = false;
                struct ka_flash_attn ka_sp = ka_r35;
                ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
                ka_sp.flags        |= 64u;
                ka_sp.n_splits      = r35_splits;
                ka_sp.split_kv      = split_kv;
                ka_sp.partial_bytes = partial_bytes;

                enum ggml_status st = dispatch_async(
                    bctx, SPASM_K(bctx, "flash_attn_f16_vec_w64"),
                    nq * r35_splits * 64u, hq, b,
                    64u, 1u, 1u,
                    0u, &ka_sp, sizeof(ka_sp)
                );
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }

                return dispatch_fa_split_reduce(
                    bctx, bctx->q8_1_scratch_va, sinks, dst,
                    dv, nq, hq, b, r35_splits, partial_bytes, flags, 0u,
                    fused_gate, final_dst, used_fused_gate
                );
            }
        }
        return dispatch_async(
            bctx, SPASM_K(bctx, "flash_attn_f16_vec_w64"),
            nq * 64u, hq, b,
            64u, 1u, 1u,
            0u, &ka_r35, sizeof(ka_r35)
        );
    }

    /* Split-KV decode path for Q8_0 and F16 KV when WGs < 256 and nkv >= 256 */
    const uint64_t base_wgs = (uint64_t)nq * (uint64_t)hq * (uint64_t)b;
    uint32_t n_splits = 1u;
    if (nkv >= 256u && base_wgs < 256u) {
        const uint32_t target_wgs = (nkv >= 4096u) ? 512u : 256u;
        uint32_t max_by_kv = nkv / 64u;
        if (max_by_kv > 64u) max_by_kv = 64u;
        n_splits = (uint32_t)((target_wgs + base_wgs - 1u) / base_wgs);
        if (n_splits > max_by_kv) n_splits = max_by_kv;
        if (n_splits < 2u) n_splits = 1u;
    }

    if (n_splits > 1u &&
        (uint64_t)nq * (uint64_t)n_splits * 128u <= (uint64_t)UINT32_MAX) {
        const uint32_t partial_bytes = need_512 ? 2064u : 1040u;
        const size_t need_bytes = (size_t)base_wgs * (size_t)n_splits * (size_t)partial_bytes;
        if (need_bytes <= (64u << 20) && claim_q8_1_scratch(bctx, need_bytes)) {
            bctx->q8_1_valid = false;
            bctx->moe_tiles_valid = false;
            const uint32_t split_kv = (nkv + n_splits - 1u) / n_splits;
            struct ka_flash_attn ka_sp = ka;
            ka_sp.ptr_dst       = bctx->q8_1_scratch_va;
            ka_sp.flags        |= 64u;
            ka_sp.n_splits      = n_splits;
            ka_sp.split_kv      = split_kv;
            ka_sp.partial_bytes = partial_bytes;

            struct spasm_kslot * sp_kern = need_512
                ? SPASM_KD(bctx, "fa_q8_0_vec", "D_MAX=512")
                : SPASM_KD(bctx, "fa_q8_0_vec", "D_MAX=256");
            enum ggml_status st = dispatch_async(
                bctx, sp_kern,
                nq * n_splits * 128u, hq, b,
                128u, 1u, 1u,
                0u, &ka_sp, sizeof(ka_sp)
            );
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }

            return dispatch_fa_split_reduce(
                bctx, bctx->q8_1_scratch_va, sinks, dst,
                dv, nq, hq, b, n_splits, partial_bytes, flags, 0u,
                fused_gate, final_dst, used_fused_gate
            );
        }
    }

    struct spasm_kslot * vec_kern = need_512
        ? SPASM_KD(bctx, "fa_q8_0_vec", "D_MAX=512")
        : ((any_ext || has_bias) ? SPASM_KD(bctx, "fa_q8_0_vec", "D_MAX=256") : SPASM_K(bctx, "flash_attn_f16_vec"));
    return dispatch_async(
        bctx, vec_kern,
        nq * 128u, hq, b,
        128u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

enum ggml_status op_sigmoid_strided_mul(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * a,
    const struct ggml_tensor * b,
    struct ggml_tensor * dst
) {
    const uint32_t ne0 = (uint32_t)dst->ne[0];
    const uint32_t ne1 = (uint32_t)dst->ne[1];
    const uint32_t ne2 = (uint32_t)dst->ne[2];
    const uint32_t ne3 = (uint32_t)dst->ne[3];
    if (ne0 == 0u || ne1 == 0u || ne2 == 0u || ne3 == 0u) {
        return GGML_STATUS_SUCCESS;
    }
    const uint64_t base_a = tensor_va(a);
    const uint64_t base_b = tensor_va(b);
    const uint64_t base_d = tensor_va(dst);
    const uint32_t gx = align_up_u32(ne0, 64u);
    const bool saved_nb = bctx->next_no_barrier;
    for (uint32_t i3 = 0u; i3 < ne3; i3++) {
        struct ka_sigmoid_strided_mul ka = {
            .ptr_a   = base_a + (uint64_t)i3 * (uint64_t)a->nb[3],
            .ptr_b   = base_b + (uint64_t)i3 * (uint64_t)b->nb[3],
            .ptr_dst = base_d + (uint64_t)i3 * (uint64_t)dst->nb[3],
            .ne0     = ne0,
            .a_nb1   = (uint32_t)a->nb[1],
            .a_nb2   = (uint32_t)a->nb[2],
            .b_nb1   = (uint32_t)b->nb[1],
            .b_nb2   = (uint32_t)b->nb[2],
            .d_nb1   = (uint32_t)dst->nb[1],
            .d_nb2   = (uint32_t)dst->nb[2],
            .pad     = 0u,
        };
        bctx->next_no_barrier = (i3 == 0u) ? saved_nb : true;
        enum ggml_status st = dispatch_async(
            bctx, SPASM_K(bctx, "sigmoid_strided_mul_f32"),
            gx, ne1, ne2,
            64u, 1u, 1u,
            0u, &ka, sizeof(ka)
        );
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status op_flash_attn_ext_gated(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * fused_tkm,
    const struct ggml_tensor * fused_gate,
    struct ggml_tensor * final_dst
) {
    bool used_fused_gate = false;
    enum ggml_status st = op_flash_attn_ext_ex(
        bctx, dst, fused_tkm, fused_gate, final_dst, &used_fused_gate
    );
    if (st != GGML_STATUS_SUCCESS || !fused_gate || !final_dst || used_fused_gate) {
        return st;
    }
    bctx->next_no_barrier = false;
    return op_sigmoid_strided_mul(bctx, fused_gate, dst, final_dst);
}

uint32_t qkv_fwht_code(int64_t n_rot) {
    switch (n_rot) {
        case 64:  return 1u;
        case 128: return 2u;
        case 256: return 3u;
        case 512: return 4u;
        default:  return 0u;
    }
}

static uint32_t qkv_dst_type_code(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F16:  return 0u;
        case GGML_TYPE_Q8_0: return 1u;
        case GGML_TYPE_Q4_0: return 2u;
        default:             return 3u;
    }
}

static uint32_t qkv_dst_head_stride(uint32_t ne0, enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F16:  return ne0 * 2u;
        case GGML_TYPE_Q8_0: return (ne0 >> 5) * 34u;
        case GGML_TYPE_Q4_0: return (ne0 >> 5) * 18u;
        default:             return ne0 * 4u;
    }
}

enum ggml_status op_attn_qkv_prep(
    struct spasm_ggml_backend_ctx * bctx,
    const struct spasm_qkv_prep_plan * p
) {
    const uint32_t total_heads = p->hq + p->hkv + p->hv;
    if (total_heads == 0u || p->n_tok == 0u) {
        return GGML_STATUS_SUCCESS;
    }

    uint32_t flags = 0u;
    if (p->hq > 0u) {
        if (p->q_rms)      flags |= 1u;
        if (p->q_w)        flags |= 2u;
        if (p->q_has_rope) flags |= 4u;
    }
    if (p->hkv > 0u) {
        if (p->k_rms)      flags |= 8u;
        if (p->k_w)        flags |= 16u;
        if (p->k_has_rope) flags |= 32u;
    }
    if (p->hv > 0u && p->v_rms) {
        flags |= 64u;
    }

    uint64_t ptr_pos = 0u;
    uint64_t ptr_ff  = 0u;
    uint32_t n_dims  = 0u;
    uint32_t pos_nb0 = 0u;
    uint32_t pos_plane_bytes = 0u;
    float    freq_scale      = 1.0f;
    float    log2_th_scale   = 0.0f;
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;

    if (p->rope_node && ((p->hq > 0u && p->q_has_rope) || (p->hkv > 0u && p->k_has_rope))) {
        const struct ggml_tensor * pos = p->rope_node->src[1];
        const struct ggml_tensor * ff  = p->rope_node->src[2];
        const int32_t * ip = (const int32_t *)p->rope_node->op_params;
        n_dims = (uint32_t)ip[1];
        const int32_t mode = ip[2];

        float freq_base = 10000.0f;
        memcpy(&freq_base,  ip + 5, sizeof(float));
        memcpy(&freq_scale, ip + 6, sizeof(float));
        log2_th_scale = (n_dims > 0u && freq_base > 0.0f) ? ((-2.0f / (float)n_dims) * log2f(freq_base)) : 0.0f;
        ptr_pos = tensor_va(pos);
        ptr_ff  = ff ? tensor_va(ff) : 0u;
        pos_nb0 = (uint32_t)pos->nb[0];
        if (ff != NULL) {
            flags |= 128u;
        }
        const bool is_mrope = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
        if (is_mrope) {
            flags |= 512u;
            if (mode == GGML_ROPE_TYPE_IMROPE) {
                flags |= 1024u;
            }
            const uint32_t sec0 = (uint32_t)ip[11];
            const uint32_t sec1 = (uint32_t)ip[12];
            const uint32_t sec2 = (uint32_t)ip[13];
            const uint32_t sec3 = (uint32_t)ip[14];
            pos_plane_bytes = (uint32_t)((uint64_t)p->n_tok * pos->nb[0]);
            p0 = sec0;
            p1 = sec1;
            p2 = sec2;
            p3 = sec0 + sec1 + sec2 + sec3;
        } else {
            if (mode == GGML_ROPE_TYPE_NORMAL) {
                flags |= 32768u;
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
                flags |= 256u;
                const float inv_denom = 1.0f / (2.0f * logf(freq_base));
                const float two_pi    = 6.28318530717958647692f;
                float c_start = (float)n_dims * logf((float)n_ctx_orig / (beta_fast * two_pi)) * inv_denom;
                float c_end   = (float)n_dims * logf((float)n_ctx_orig / (beta_slow * two_pi)) * inv_denom;
                if (truncate) {
                    c_start = floorf(c_start);
                    c_end   = ceilf(c_end);
                }
                corr_low = fmaxf(0.0f, c_start);
                const float corr_high = fminf((float)(n_dims - 1u), c_end);
                inv_corr_span = 1.0f / fmaxf(0.001f, corr_high - corr_low);
                mscale_eff *= 1.0f + 0.1f * logf(1.0f / freq_scale);
            }
            memcpy(&p0, &ext_factor,    sizeof(uint32_t));
            memcpy(&p1, &mscale_eff,    sizeof(uint32_t));
            memcpy(&p2, &corr_low,      sizeof(uint32_t));
            memcpy(&p3, &inv_corr_span, sizeof(uint32_t));
        }
    }

    const uint32_t k_type = p->k_dst ? qkv_dst_type_code(p->k_dst->type) : 3u;
    const uint32_t v_type = p->v_dst ? qkv_dst_type_code(p->v_dst->type) : 3u;
    flags |= (k_type << 11) | (v_type << 13);
    flags |= (p->q_fwht << 16) | (p->k_fwht << 19) | (p->v_fwht << 22);

    struct ka_attn_qkv_prep ka = {
        .ptr_q_in        = p->q_in  ? tensor_va(p->q_in)  : 0u,
        .ptr_q_out       = p->q_out ? tensor_va(p->q_out) : 0u,
        .ptr_q_w         = p->q_w   ? tensor_va(p->q_w)   : 0u,
        .ptr_k_in        = p->k_in  ? tensor_va(p->k_in)  : 0u,
        .ptr_k_dst       = p->k_dst ? tensor_va(p->k_dst) : 0u,
        .ptr_k_w         = p->k_w   ? tensor_va(p->k_w)   : 0u,
        .ptr_v_in        = p->v_in  ? tensor_va(p->v_in)  : 0u,
        .ptr_v_dst       = p->v_dst ? tensor_va(p->v_dst) : 0u,
        .ptr_pos         = ptr_pos,
        .ptr_ff          = ptr_ff,
        .ptr_k_idx       = p->k_idx ? tensor_va(p->k_idx) : 0u,
        .ptr_v_idx       = p->v_idx ? tensor_va(p->v_idx) : 0u,
        .ne0             = p->ne0,
        .hq              = p->hq,
        .hkv             = p->hkv,
        .hv              = p->hv,
        .n_dims          = n_dims,
        .flags           = flags,
        .eps             = p->eps,
        .inv_ne0         = 1.0f / (float)p->ne0,
        .q_in_nb1        = p->q_in_nb1,
        .q_in_nb2        = p->q_in_nb2,
        .q_out_nb1       = p->q_out_nb1,
        .q_out_nb2       = p->q_out_nb2,
        .k_in_nb1        = p->k_in_nb1,
        .k_in_nb2        = p->k_in_nb2,
        .k_dst_nb1       = p->k_dst ? (uint32_t)p->k_dst->nb[1] : 0u,
        .k_dst_nb2       = p->k_dst ? qkv_dst_head_stride(p->ne0, p->k_dst->type) : 0u,
        .v_in_nb1        = p->v_in_nb1,
        .v_in_nb2        = p->v_in_nb2,
        .v_dst_nb1       = p->v_dst ? (uint32_t)p->v_dst->nb[1] : 0u,
        .v_dst_nb2       = p->v_dst ? qkv_dst_head_stride(p->ne0, p->v_dst->type) : 0u,
        .pos_nb0         = pos_nb0,
        .k_idx_nb0       = p->k_idx ? (uint32_t)p->k_idx->nb[0] : 0u,
        .v_idx_nb0       = p->v_idx ? (uint32_t)p->v_idx->nb[0] : 0u,
        .pos_plane_bytes = pos_plane_bytes,
        .freq_scale      = freq_scale,
        .log2_th_scale   = log2_th_scale,
        .p0              = p0,
        .p1              = p1,
        .p2              = p2,
        .p3              = p3,
        .pad             = {0u, 0u},
    };
    return dispatch_async(
        bctx, SPASM_K(bctx, "attn_qkv_prep_f32"),
        total_heads * 32u, p->n_tok, 1u,
        32u, 1u, 1u,
        0u, &ka, sizeof(ka)
    );
}

static void spasm_kpool_sync_dev_ranges(struct spasm_ggml_backend_ctx * bctx) {
    struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
    dctx->kpool_range_count = 0u;
    for (uint32_t s = 0; s < bctx->kpool_shadow_count && dctx->kpool_range_count < 16u; s++) {
        dctx->kpool_ranges[dctx->kpool_range_count].va_lo = bctx->kpool_shadows[s].k_va;
        dctx->kpool_ranges[dctx->kpool_range_count].va_hi = bctx->kpool_shadows[s].k_va_hi;
        dctx->kpool_range_count++;
    }
}

static bool spasm_kpool_evict_lru(struct spasm_ggml_backend_ctx * bctx, uint32_t protect_idx) {
    uint32_t victim = UINT32_MAX;
    for (uint32_t s = 0; s < bctx->kpool_shadow_count; s++) {
        if (s == protect_idx) {
            continue;
        }
        if (victim == UINT32_MAX || bctx->kpool_shadows[s].last_use < bctx->kpool_shadows[victim].last_use) {
            victim = s;
        }
    }
    if (victim == UINT32_MAX) {
        return false;
    }
    if (bctx->pending_dispatches > 0) {
        spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        bctx->pending_dispatches = 0;
        bctx->sync_gen++;
    }
    struct spasm_kpool_shadow * v = &bctx->kpool_shadows[victim];
    const size_t v_bytes = v->shadow_k ? ((size_t)v->cap_n_pool * ((size_t)v->row_bytes + sizeof(int32_t))) : 0u;
    if (v->shadow_k)   spasm_buffer_free(v->shadow_k);
    if (v->shadow_ids) spasm_buffer_free(v->shadow_ids);
    if (bctx->kpool_shadow_bytes >= v_bytes) {
        bctx->kpool_shadow_bytes -= v_bytes;
    } else {
        bctx->kpool_shadow_bytes = 0u;
    }
    if (victim + 1u < bctx->kpool_shadow_count) {
        memmove(&bctx->kpool_shadows[victim], &bctx->kpool_shadows[victim + 1u],
                (bctx->kpool_shadow_count - victim - 1u) * sizeof(bctx->kpool_shadows[0]));
    }
    bctx->kpool_shadow_count--;
    bctx->scratch_gen++;
    spasm_kpool_sync_dev_ranges(bctx);
    return true;
}

static bool spasm_kpool_sync_shadow(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * k_override,
    const struct ggml_tensor * ids_override,
    uint32_t n_pool,
    uint64_t * out_shadow_va,
    uint32_t * out_row_bytes
) {
    if (!bctx || !SPASM_K(bctx, "kpool_sync") || !spasm_kpool_shadow_enabled() || !k_override || !ids_override) {
        return false;
    }
    const enum ggml_type kt = k_override->type;
    const uint32_t row_bytes = (kt == GGML_TYPE_F16) ? 256u : (kt == GGML_TYPE_Q8_0) ? 136u : 0u;
    if (row_bytes == 0u || n_pool < 4096u || k_override->ne[0] != 128) {
        return false;
    }
    /* Only shadow when source rows are strided (k_nb1 > row_bytes) or sparse gather (k_ne1 >= 2 * n_pool) */
    if (k_override->nb[1] <= (size_t)row_bytes && k_override->ne[1] < (int64_t)n_pool * 2) {
        return false;
    }

    struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
    const uint64_t k_va    = tensor_va(k_override);
    const uint32_t k_nb1   = (uint32_t)k_override->nb[1];
    const uint64_t k_va_hi = k_va + (uint64_t)(k_override->ne[1] - 1) * (uint64_t)k_nb1 + (uint64_t)row_bytes;

    uint32_t sl_idx = UINT32_MAX;
    for (uint32_t s = 0; s < bctx->kpool_shadow_count; s++) {
        if (bctx->kpool_shadows[s].k_va == k_va) {
            sl_idx = s;
            break;
        }
    }
    if (sl_idx == UINT32_MAX) {
        if (bctx->kpool_shadow_count >= SPASM_KPOOL_SHADOW_MAX_SLOTS) {
            if (!spasm_kpool_evict_lru(bctx, UINT32_MAX)) {
                return false;
            }
        }
        sl_idx = bctx->kpool_shadow_count++;
        struct spasm_kpool_shadow * sl = &bctx->kpool_shadows[sl_idx];
        memset(sl, 0, sizeof(*sl));
        sl->k_va      = k_va;
        sl->k_va_hi   = k_va_hi;
        sl->k_nb1     = k_nb1;
        sl->row_bytes = row_bytes;
        sl->k_type    = kt;
        spasm_kpool_sync_dev_ranges(bctx);
    }

    struct spasm_kpool_shadow * sl = &bctx->kpool_shadows[sl_idx];
    if (sl->k_nb1 != k_nb1 || sl->k_type != kt || sl->k_va_hi != k_va_hi || sl->buf_free_gen != dctx->buf_free_gen) {
        sl->k_nb1        = k_nb1;
        sl->k_type       = kt;
        sl->k_va_hi      = k_va_hi;
        sl->buf_free_gen = dctx->buf_free_gen;
        sl->valid        = false;
        spasm_kpool_sync_dev_ranges(bctx);
    }

    const uint32_t need_cap = align_up_u32(n_pool, 16384u);
    const size_t need_k_bytes  = (size_t)need_cap * (size_t)row_bytes;
    const size_t need_id_bytes = (size_t)need_cap * sizeof(int32_t);
    const size_t need_slot_bytes = need_k_bytes + need_id_bytes;
    if (need_slot_bytes > SPASM_KPOOL_SHADOW_MAX_BYTES) {
        return false;
    }

    if (sl->shadow_k == NULL || sl->cap_n_pool < n_pool || sl->row_bytes != row_bytes) {
        const size_t cur_slot_bytes = sl->shadow_k ? ((size_t)sl->cap_n_pool * ((size_t)sl->row_bytes + sizeof(int32_t))) : 0u;
        while ((bctx->kpool_shadow_bytes - cur_slot_bytes) + need_slot_bytes > SPASM_KPOOL_SHADOW_MAX_BYTES) {
            if (!spasm_kpool_evict_lru(bctx, sl_idx)) {
                return false;
            }
            /* Re-find sl_idx after memmove */
            sl_idx = UINT32_MAX;
            for (uint32_t s = 0; s < bctx->kpool_shadow_count; s++) {
                if (bctx->kpool_shadows[s].k_va == k_va) {
                    sl_idx = s;
                    break;
                }
            }
            if (sl_idx == UINT32_MAX) {
                return false;
            }
            sl = &bctx->kpool_shadows[sl_idx];
        }
        if (sl->shadow_k || sl->shadow_ids) {
            if (bctx->pending_dispatches > 0) {
                spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
                bctx->pending_dispatches = 0;
                bctx->sync_gen++;
            }
            if (sl->shadow_k)   { spasm_buffer_free(sl->shadow_k);   sl->shadow_k = NULL; }
            if (sl->shadow_ids) { spasm_buffer_free(sl->shadow_ids); sl->shadow_ids = NULL; }
            bctx->kpool_shadow_bytes -= cur_slot_bytes;
        }
        if (spasm_buffer_alloc(dctx->dev, need_k_bytes, SPASM_MEM_DEVICE, &sl->shadow_k) != SPASM_OK) {
            sl->shadow_k = NULL;
            return false;
        }
        if (spasm_buffer_alloc(dctx->dev, need_id_bytes, SPASM_MEM_DEVICE, &sl->shadow_ids) != SPASM_OK) {
            spasm_buffer_free(sl->shadow_k);
            sl->shadow_k = NULL;
            sl->shadow_ids = NULL;
            return false;
        }
        sl->shadow_k_va   = spasm_buffer_gpu_va(sl->shadow_k);
        sl->shadow_ids_va = spasm_buffer_gpu_va(sl->shadow_ids);
        sl->cap_n_pool    = need_cap;
        sl->row_bytes     = row_bytes;
        sl->valid         = false;
        sl->synced_n_pool = 0u;
        bctx->kpool_shadow_bytes += need_slot_bytes;
        bctx->scratch_gen++;
    }
    sl->last_use = ++bctx->kpool_shadow_clock;

    const bool force_refresh = (!sl->valid || sl->inval_gen != dctx->kpool_inval_gen);
    const uint32_t prev_n_pool = force_refresh ? 0u : sl->synced_n_pool;
    uint32_t flags = force_refresh ? 1u : 0u;
    uint64_t dirty0_va = 0u, dirty1_va = 0u;
    if (!force_refresh) {
        if (sl->n_dirty_srcs >= 1u) {
            dirty0_va = sl->dirty_va[0];
            flags |= ((sl->dirty_n[0] & 0xfu) << 8) | (sl->dirty_i64[0] ? (1u << 12) : 0u);
        }
        if (sl->n_dirty_srcs >= 2u) {
            dirty1_va = sl->dirty_va[1];
            flags |= ((sl->dirty_n[1] & 0xfu) << 16) | (sl->dirty_i64[1] ? (1u << 20) : 0u);
        }
    }

    struct ka_kpool_sync ka = {
        .ptr_k_src     = k_va,
        .ptr_ids       = tensor_va(ids_override),
        .ptr_shadow_k  = sl->shadow_k_va,
        .ptr_shadow_id = sl->shadow_ids_va,
        .ptr_dirty0    = dirty0_va,
        .ptr_dirty1    = dirty1_va,
        .n_pool        = n_pool,
        .prev_n_pool   = prev_n_pool,
        .k_nb1         = k_nb1,
        .row_bytes     = row_bytes,
        .flags         = flags,
        .pad           = {0u, 0u, 0u},
    };
    const uint32_t gx = ((n_pool + 1023u) / 1024u) * 256u;
    enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "kpool_sync"), gx, 1u, 1u, 256u, 1u, 1u, 0u, &ka, sizeof(ka));
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }

    bctx->next_no_barrier = false;
    sl->valid         = true;
    sl->inval_gen     = dctx->kpool_inval_gen;
    sl->buf_free_gen  = dctx->buf_free_gen;
    sl->synced_n_pool = n_pool;
    sl->n_dirty_srcs  = 0u;
    if (force_refresh) {
        bctx->graph_skip_replay_capture = true;
    }

    *out_shadow_va = sl->shadow_k_va;
    *out_row_bytes = row_bytes;
    return true;
}

enum ggml_status op_lightning_indexer_ex(
    struct spasm_ggml_backend_ctx * bctx,
    struct ggml_tensor * dst,
    const struct ggml_tensor * k_override,
    const struct ggml_tensor * ids_override
) {
    const struct ggml_tensor * q = dst->src[0];
    const struct ggml_tensor * k = dst->src[1];
    const struct ggml_tensor * w = dst->src[2];
    const struct ggml_tensor * m = dst->src[3];
    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = k->ne[2];
    if (n_embd == 0 || n_head == 0 || n_tokens == 0 || n_stream == 0 || n_kv == 0) {
        return GGML_STATUS_SUCCESS;
    }
    const bool is_indexed = (k_override != NULL && ids_override != NULL);
    const enum ggml_type eff_k_type = is_indexed ? k_override->type : k->type;
    const int kt = lightning_indexer_k_type(eff_k_type);
    const uint64_t base_q = tensor_va(q);
    uint64_t base_k   = is_indexed ? tensor_va(k_override) : tensor_va(k);
    uint32_t eff_nbk2 = is_indexed ? (uint32_t)k_override->nb[1] : (uint32_t)k->nb[2];
    const uint32_t eff_nbk3 = is_indexed ? 0u : (uint32_t)k->nb[3];
    uint64_t ptr_ids  = is_indexed ? tensor_va(ids_override) : 0u;
    const uint64_t base_w = tensor_va(w);
    const uint64_t base_m = tensor_va(m);
    const uint64_t base_d = tensor_va(dst);

    /* Compact contiguous shadow cache for strided/pooled indexed K (eliminates DRAM channel-0 banking collapse) */
    if (is_indexed && SPASM_K(bctx, "lightning_indexer_vec") != NULL &&
        n_embd == 128 && n_head >= 1 && n_head <= 4 && n_tokens >= 1 && n_tokens <= 3 && n_stream == 1 &&
        n_kv >= 4096 && n_kv <= (int64_t)UINT32_MAX &&
        (eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_Q8_0)) {
        uint64_t shadow_va = 0u;
        uint32_t shadow_rb = 0u;
        if (spasm_kpool_sync_shadow(bctx, k_override, ids_override, (uint32_t)n_kv, &shadow_va, &shadow_rb)) {
            base_k   = shadow_va;
            eff_nbk2 = shadow_rb;
            ptr_ids  = 0u;
        }
    }

    struct spasm_kslot * li_wmma = SPASM_K(bctx, "lightning_indexer_wmma");
    if (!is_indexed && li_wmma != NULL &&
        (eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_F32 ||
         eff_k_type == GGML_TYPE_Q8_0 || eff_k_type == GGML_TYPE_Q4_0) &&
        n_embd == 128 && n_tokens >= 4 &&
        n_kv <= (int64_t)UINT32_MAX && n_tokens <= (int64_t)UINT32_MAX &&
        ((uint64_t)(n_kv + 31) / 32u) * 128u <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (uint32_t)(((n_kv + 31) / 32) * 128);
        if (m->ne[3] == 1 || m->ne[3] >= n_stream) {
            const uint32_t m_s_mod = (m->ne[3] == 1) ? 1u : 0u;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535 * 64) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535 * 64) chunk = 65535 * 64;
                const uint32_t gy = (uint32_t)((chunk + 63) / 64);
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2],
                    .ptr_k    = base_k,
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = m_s_mod,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = (uint32_t)k->nb[2],
                    .nbk3     = (uint32_t)k->nb[3],
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, li_wmma, gx, gy, (uint32_t)n_stream, 128u, 1u, 1u, 8720u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            return GGML_STATUS_SUCCESS;
        }
        for (int64_t s = 0; s < n_stream; s++) {
            int64_t sm = s % m->ne[3];
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535 * 64) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535 * 64) chunk = 65535 * 64;
                const uint32_t gy = (uint32_t)((chunk + 63) / 64);
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2] + (uint64_t)s  * q->nb[3],
                    .ptr_k    = base_k +                           (uint64_t)s  * k->nb[3],
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1] + (uint64_t)s  * w->nb[3],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1] + (uint64_t)sm * m->nb[3],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1] + (uint64_t)s * dst->nb[3],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = 0u,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = (uint32_t)k->nb[2],
                    .nbk3     = (uint32_t)k->nb[3],
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, li_wmma, gx, gy, 1u, 128u, 1u, 1u, 8720u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* Portable 2D-tiled exact-FP32 prefill path for Turing (sm75) & GCN5 (gfx90c) */
    struct spasm_kslot * li_tiled = SPASM_K(bctx, "lightning_indexer_tiled");
    if (!is_indexed && li_tiled != NULL &&
        (arch_is_nv(bctx->dev_ctx->arch) || arch_is_gcn5(bctx->dev_ctx->arch)) &&
        (eff_k_type == GGML_TYPE_F32 || eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_BF16 ||
         eff_k_type == GGML_TYPE_Q8_0 || eff_k_type == GGML_TYPE_Q4_0) &&
        n_tokens >= 4 &&
        n_embd <= (int64_t)UINT32_MAX &&
        (!(eff_k_type == GGML_TYPE_Q8_0 || eff_k_type == GGML_TYPE_Q4_0) || (n_embd % 32) == 0) &&
        n_kv <= (int64_t)UINT32_MAX && n_tokens <= (int64_t)UINT32_MAX &&
        ((uint64_t)(n_kv + 63) / 64u) * 256u <= (uint64_t)UINT32_MAX &&
        q->nb[2] <= (size_t)(UINT32_MAX / 64u) &&
        k->nb[2] <= (size_t)(UINT32_MAX / 64u) &&
        w->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        m->nb[1] <= (size_t)(UINT32_MAX / 64u) &&
        dst->nb[1] <= (size_t)(UINT32_MAX / 64u)) {
        const uint32_t gx = (uint32_t)(((n_kv + 63) / 64) * 256);
        if (m->ne[3] == 1 || m->ne[3] >= n_stream) {
            const uint32_t m_s_mod = (m->ne[3] == 1) ? 1u : 0u;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535 * 64) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535 * 64) chunk = 65535 * 64;
                const uint32_t gy = (uint32_t)((chunk + 63) / 64);
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2],
                    .ptr_k    = base_k,
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = m_s_mod,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = (uint32_t)k->nb[2],
                    .nbk3     = (uint32_t)k->nb[3],
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, li_tiled, gx, gy, (uint32_t)n_stream, 256u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            return GGML_STATUS_SUCCESS;
        }
        for (int64_t s = 0; s < n_stream; s++) {
            int64_t sm = s % m->ne[3];
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535 * 64) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535 * 64) chunk = 65535 * 64;
                const uint32_t gy = (uint32_t)((chunk + 63) / 64);
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2] + (uint64_t)s  * q->nb[3],
                    .ptr_k    = base_k +                           (uint64_t)s  * k->nb[3],
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1] + (uint64_t)s  * w->nb[3],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1] + (uint64_t)sm * m->nb[3],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1] + (uint64_t)s * dst->nb[3],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = 0u,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = (uint32_t)k->nb[2],
                    .nbk3     = (uint32_t)k->nb[3],
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, li_tiled, gx, gy, 1u, 256u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    /* RDNA 3.5 native Wave64 Zero-LDS decode/verify path (n_embd == 128, n_head <= 4, F32/F16/BF16/Q8_0/Q4_0, contiguous or indexed) */
    if (SPASM_K(bctx, "lightning_indexer_vec") != NULL &&
        n_embd == 128 && n_head >= 1 && n_head <= 4 &&
        (eff_k_type == GGML_TYPE_F32 || eff_k_type == GGML_TYPE_F16 || eff_k_type == GGML_TYPE_BF16 ||
         eff_k_type == GGML_TYPE_Q8_0 || eff_k_type == GGML_TYPE_Q4_0) &&
        n_kv <= (int64_t)UINT32_MAX &&
        ((uint64_t)(n_kv + 31) / 32u) * 64u <= (uint64_t)UINT32_MAX) {
        const uint32_t gx = (uint32_t)(((n_kv + 31) / 32) * 64);
        if (m->ne[3] == 1 || m->ne[3] >= n_stream) {
            const uint32_t m_s_mod = (m->ne[3] == 1) ? 1u : 0u;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535) chunk = 65535;
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2],
                    .ptr_k    = base_k,
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = m_s_mod,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = eff_nbk2,
                    .nbk3     = eff_nbk3,
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                    .ptr_ids  = ptr_ids,
                    .n_k_rows = is_indexed ? (uint32_t)k_override->ne[1] : (uint32_t)n_kv,
                    .pad1     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "lightning_indexer_vec"), gx, (uint32_t)chunk, (uint32_t)n_stream, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            return GGML_STATUS_SUCCESS;
        }
        for (int64_t s = 0; s < n_stream; s++) {
            int64_t sm = s % m->ne[3];
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
                int64_t chunk = n_tokens - t0;
                if (chunk > 65535) chunk = 65535;
                struct ka_lightning_indexer ka = {
                    .ptr_q    = base_q + (uint64_t)t0 * q->nb[2] + (uint64_t)s  * q->nb[3],
                    .ptr_k    = base_k +                           (uint64_t)s  * eff_nbk3,
                    .ptr_w    = base_w + (uint64_t)t0 * w->nb[1] + (uint64_t)s  * w->nb[3],
                    .ptr_m    = base_m + (uint64_t)t0 * m->nb[1] + (uint64_t)sm * m->nb[3],
                    .ptr_dst  = base_d + (uint64_t)t0 * dst->nb[1] + (uint64_t)s * dst->nb[3],
                    .n_embd   = (uint32_t)n_embd,
                    .n_head   = (uint32_t)n_head,
                    .k_type   = (uint32_t)kt,
                    .m_s_mod  = 0u,
                    .nbq1     = (uint32_t)q->nb[1],
                    .nbq2     = (uint32_t)q->nb[2],
                    .nbq3     = (uint32_t)q->nb[3],
                    .nbk2     = eff_nbk2,
                    .nbk3     = eff_nbk3,
                    .nbw1     = (uint32_t)w->nb[1],
                    .nbw3     = (uint32_t)w->nb[3],
                    .nbm1     = (uint32_t)m->nb[1],
                    .nbm3     = (uint32_t)m->nb[3],
                    .nbd1     = (uint32_t)dst->nb[1],
                    .nbd3     = (uint32_t)dst->nb[3],
                    .n_kv     = (uint32_t)n_kv,
                    .n_tokens = (uint32_t)chunk,
                    .pad0     = 0u,
                    .ptr_ids  = ptr_ids,
                    .n_k_rows = is_indexed ? (uint32_t)k_override->ne[1] : (uint32_t)n_kv,
                    .pad1     = 0u,
                };
                enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "lightning_indexer_vec"), gx, (uint32_t)chunk, 1u, 64u, 1u, 1u, 0u, &ka, sizeof(ka));
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    if (m->ne[3] == 1 || m->ne[3] >= n_stream) {
        const uint32_t m_s_mod = (m->ne[3] == 1) ? 1u : 0u;
        for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
            int64_t chunk = n_tokens - t0;
            if (chunk > 65535) chunk = 65535;
            struct ka_lightning_indexer ka = {
                .ptr_q   = base_q + (uint64_t)t0 * q->nb[2],
                .ptr_k   = base_k,
                .ptr_w   = base_w + (uint64_t)t0 * w->nb[1],
                .ptr_m   = base_m + (uint64_t)t0 * m->nb[1],
                .ptr_dst = base_d + (uint64_t)t0 * dst->nb[1],
                .n_embd  = (uint32_t)n_embd,
                .n_head  = (uint32_t)n_head,
                .k_type  = (uint32_t)kt,
                .m_s_mod = m_s_mod,
                .nbq1    = (uint32_t)q->nb[1],
                .nbq2    = (uint32_t)q->nb[2],
                .nbq3    = (uint32_t)q->nb[3],
                .nbk2    = (uint32_t)k->nb[2],
                .nbk3    = (uint32_t)k->nb[3],
                .nbw1    = (uint32_t)w->nb[1],
                .nbw3    = (uint32_t)w->nb[3],
                .nbm1    = (uint32_t)m->nb[1],
                .nbm3    = (uint32_t)m->nb[3],
                .nbd1    = (uint32_t)dst->nb[1],
                .nbd3    = (uint32_t)dst->nb[3],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "lightning_indexer"), (uint32_t)n_kv * 32u, (uint32_t)chunk, (uint32_t)n_stream, 32u, 1u, 1u, 2064u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
        return GGML_STATUS_SUCCESS;
    }

    for (int64_t s = 0; s < n_stream; s++) {
        int64_t sm = s % m->ne[3];
        for (int64_t t0 = 0; t0 < n_tokens; t0 += 65535) {
            int64_t chunk = n_tokens - t0;
            if (chunk > 65535) chunk = 65535;
            struct ka_lightning_indexer ka = {
                .ptr_q   = base_q + (uint64_t)t0 * q->nb[2] + (uint64_t)s  * q->nb[3],
                .ptr_k   = base_k +                           (uint64_t)s  * k->nb[3],
                .ptr_w   = base_w + (uint64_t)t0 * w->nb[1] + (uint64_t)s  * w->nb[3],
                .ptr_m   = base_m + (uint64_t)t0 * m->nb[1] + (uint64_t)sm * m->nb[3],
                .ptr_dst = base_d + (uint64_t)t0 * dst->nb[1] + (uint64_t)s * dst->nb[3],
                .n_embd  = (uint32_t)n_embd,
                .n_head  = (uint32_t)n_head,
                .k_type  = (uint32_t)kt,
                .m_s_mod = 0u,
                .nbq1    = (uint32_t)q->nb[1],
                .nbq2    = (uint32_t)q->nb[2],
                .nbq3    = (uint32_t)q->nb[3],
                .nbk2    = (uint32_t)k->nb[2],
                .nbk3    = (uint32_t)k->nb[3],
                .nbw1    = (uint32_t)w->nb[1],
                .nbw3    = (uint32_t)w->nb[3],
                .nbm1    = (uint32_t)m->nb[1],
                .nbm3    = (uint32_t)m->nb[3],
                .nbd1    = (uint32_t)dst->nb[1],
                .nbd3    = (uint32_t)dst->nb[3],
            };
            enum ggml_status st = dispatch_async(bctx, SPASM_K(bctx, "lightning_indexer"), (uint32_t)n_kv * 32u, (uint32_t)chunk, 1u, 32u, 1u, 1u, 2064u, &ka, sizeof(ka));
            if (st != GGML_STATUS_SUCCESS) return st;
        }
    }
    return GGML_STATUS_SUCCESS;
}


bool spasm_fa_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * q            = op->src[0];
    const struct ggml_tensor * k            = op->src[1];
    const struct ggml_tensor * v            = op->src[2];
    const struct ggml_tensor * mask         = op->src[3];
    const struct ggml_tensor * sinks        = op->src[4];
    const struct ggml_tensor * bias_table   = op->src[6];
    const struct ggml_tensor * bias_indices = op->src[7];
    const bool has_bias = (bias_table != NULL && bias_indices != NULL);
    if (!q || !k || !v || op->src[5] != NULL) {
        return false;
    }
    if (has_bias) {
        if (!mask || !bias_table || !bias_indices) {
            return false;
        }
        if (bias_table->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias_table) ||
            bias_table->ne[0] <= 0 || bias_table->ne[1] != q->ne[2] ||
            bias_table->ne[2] != q->ne[1] * q->ne[3] || bias_table->ne[3] != 1) {
            return false;
        }
        if (bias_indices->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_indices) ||
            bias_indices->ne[0] != k->ne[1] || bias_indices->ne[1] != bias_table->ne[2]) {
            return false;
        }
        if (bias_table->nb[1] > UINT32_MAX || bias_table->nb[2] > UINT32_MAX ||
            bias_indices->nb[1] > UINT32_MAX) {
            return false;
        }
    } else if (bias_table != NULL || bias_indices != NULL) {
        return false;
    }
    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
        fa_kv_type_id(k->type) < 0 ||
        fa_kv_type_id(v->type) < 0 ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    if ((k->ne[0] % ggml_blck_size(k->type)) != 0 ||
        (v->ne[0] % ggml_blck_size(v->type)) != 0) {
        return false;
    }
    if (q->nb[0] != ggml_type_size(q->type) || k->nb[0] != ggml_type_size(k->type) ||
        v->nb[0] != ggml_type_size(v->type) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (k->ne[0] <= 0 || k->ne[0] > 65536 || v->ne[0] <= 0 || v->ne[0] > 65536 ||
        q->ne[0] != k->ne[0] || k->ne[1] <= 0 || q->ne[1] <= 0 ||
        q->ne[2] <= 0 || q->ne[2] > 65535 || q->ne[3] <= 0 || q->ne[3] > 65535) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask))) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks))) {
        return false;
    }
    if (q->nb[1] > UINT32_MAX || q->nb[2] > UINT32_MAX || q->nb[3] > UINT32_MAX ||
        k->nb[1] > (UINT32_MAX / 4u) || k->nb[2] > UINT32_MAX || k->nb[3] > UINT32_MAX ||
        v->nb[1] > (UINT32_MAX / 4u) || v->nb[2] > UINT32_MAX || v->nb[3] > UINT32_MAX ||
        op->nb[1] > UINT32_MAX || op->nb[2] > UINT32_MAX || op->nb[3] > UINT32_MAX) {
        return false;
    }
    if (mask && (mask->nb[1] > UINT32_MAX || mask->nb[2] > UINT32_MAX || mask->nb[3] > UINT32_MAX)) {
        return false;
    }
    return true;
}

bool spasm_lightning_indexer_supports_op(const struct ggml_tensor * op) {
    const struct ggml_tensor * q = op->src[0];
    const struct ggml_tensor * k = op->src[1];
    const struct ggml_tensor * w = op->src[2];
    const struct ggml_tensor * m = op->src[3];
    if (op->type != GGML_TYPE_F32 ||
        !q || q->type != GGML_TYPE_F32 ||
        !k || lightning_indexer_k_type(k->type) < 0 ||
        !w || w->type != GGML_TYPE_F32 ||
        !m || m->type != GGML_TYPE_F16) {
        return false;
    }
    if (op->nb[0] != sizeof(float) || q->nb[0] != sizeof(float) ||
        w->nb[0] != sizeof(float) || m->nb[0] != sizeof(uint16_t) ||
        k->nb[0] != ggml_type_size(k->type)) {
        return false;
    }
    const int64_t n_embd   = q->ne[0];
    const int64_t n_kv     = k->ne[2];
    const int64_t n_stream = q->ne[3];
    return n_embd > 0 && n_embd <= 512 &&
           n_kv * 32 <= (int64_t)UINT32_MAX &&
           n_stream <= 65535;
}
