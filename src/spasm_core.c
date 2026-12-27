#include "spasm_internal.h"

bool spasm_kpool_shadow_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = getenv("SPASM_KPOOL_SHADOW");
        cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }
    return cached != 0;
}

static void spasm_kpool_invalidate_dev_range(
    struct spasm_ggml_device_ctx * dctx,
    uint64_t va_lo,
    uint64_t va_hi
) {
    if (!dctx || dctx->kpool_range_count == 0u || va_hi <= va_lo) {
        return;
    }
    for (uint32_t i = 0; i < dctx->kpool_range_count; i++) {
        if (va_lo < dctx->kpool_ranges[i].va_hi && va_hi > dctx->kpool_ranges[i].va_lo) {
            dctx->kpool_inval_gen++;
            return;
        }
    }
}

static bool spasm_kpool_tensor_span(const struct ggml_tensor * t, uint64_t * out_lo, uint64_t * out_hi) {
    if (!t || !t->data) {
        return false;
    }
    uint64_t base = (uint64_t)(uintptr_t)t->data;
    size_t blck   = (size_t)ggml_blck_size(t->type);
    size_t tsize  = ggml_type_size(t->type);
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
    *out_lo = base;
    *out_hi = base + max_off;
    return true;
}

void spasm_kpool_note_write(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * dst
) {
    if (!bctx || bctx->kpool_shadow_count == 0u || !dst) {
        return;
    }
    uint64_t lo = 0u, hi = 0u;
    if (!spasm_kpool_tensor_span(dst, &lo, &hi)) {
        return;
    }
    for (uint32_t s = 0; s < bctx->kpool_shadow_count; s++) {
        struct spasm_kpool_shadow * sl = &bctx->kpool_shadows[s];
        if (lo < sl->k_va_hi && hi > sl->k_va) {
            sl->valid = false;
            sl->n_dirty_srcs = 0u;
            bctx->graph_inval_kpool = true;
            bctx->dev_ctx->kpool_inval_gen++;
        }
    }
}

void spasm_kpool_note_set_rows(
    struct spasm_ggml_backend_ctx * bctx,
    const struct ggml_tensor * dst,
    const struct ggml_tensor * idx
) {
    if (!bctx) {
        return;
    }
    bctx->kpool_handled_this_node = true;
    if (bctx->kpool_shadow_count == 0u || !dst) {
        return;
    }
    uint64_t lo = 0u, hi = 0u;
    if (!spasm_kpool_tensor_span(dst, &lo, &hi)) {
        return;
    }
    for (uint32_t s = 0; s < bctx->kpool_shadow_count; s++) {
        struct spasm_kpool_shadow * sl = &bctx->kpool_shadows[s];
        if (!(lo < sl->k_va_hi && hi > sl->k_va)) {
            continue;
        }
        const bool aligned_rows =
            (dst->nb[1] == sl->k_nb1) &&
            (lo == sl->k_va || (lo < sl->k_va && (sl->k_va - lo) < (uint64_t)sl->k_nb1));
        const bool small_idx =
            idx != NULL &&
            idx->ne[0] >= 1 && idx->ne[0] <= 4 &&
            idx->ne[1] == 1 && idx->ne[2] == 1 && idx->ne[3] == 1 &&
            (idx->type == GGML_TYPE_I32 || idx->type == GGML_TYPE_I64) &&
            ggml_is_contiguous(idx);
        if (aligned_rows && small_idx && sl->n_dirty_srcs < 2u) {
            uint32_t di = sl->n_dirty_srcs++;
            sl->dirty_va[di]  = (uint64_t)(uintptr_t)idx->data;
            sl->dirty_n[di]   = (uint32_t)idx->ne[0];
            sl->dirty_i64[di] = (idx->type == GGML_TYPE_I64);
        } else {
            sl->valid = false;
            sl->n_dirty_srcs = 0u;
            bctx->graph_inval_kpool = true;
            bctx->dev_ctx->kpool_inval_gen++;
        }
    }
}

static struct spasm_ggml_reg_ctx g_reg_ctx;
static bool g_reg_initialized = false;

static bool ensure_device_open(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->dev != NULL) {
        return true;
    }
    if (spasm_device_open(dctx->ctx, dctx->spasm_dev_idx, &dctx->dev) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: failed to open device %u: %s\n",
                dctx->spasm_dev_idx, spasm_last_error());
        dctx->dev = NULL;
        return false;
    }
    return true;
}

static bool ensure_copy_queue(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->copy_queue != NULL) {
        return true;
    }
    if (!ensure_device_open(dctx)) {
        return false;
    }
    if (spasm_queue_create(dctx->dev, SPASM_QUEUE_COPY, &dctx->copy_queue) != SPASM_OK) {
        dctx->copy_queue = NULL;
        return false;
    }
    return true;
}

static spasm_status spasm_dctx_dma_copy(
    struct spasm_ggml_device_ctx * dctx,
    uint64_t dst_va,
    uint64_t src_va,
    size_t size
) {
    if (!ensure_copy_queue(dctx)) {
        return SPASM_ERR_UNSUPPORTED;
    }
    spasm_status st = spasm_queue_copy(dctx->copy_queue, dst_va, src_va, size);
    if (st != SPASM_OK) {
        return st;
    }
    return spasm_queue_sync(dctx->copy_queue, SPASM_SYNC_TIMEOUT_MS);
}

static spasm_status spasm_dctx_dma_copy_async(
    struct spasm_ggml_device_ctx * dctx,
    uint64_t dst_va,
    uint64_t src_va,
    size_t size,
    spasm_event * wait_ev,
    spasm_event * signal_ev
) {
    if (!ensure_copy_queue(dctx)) {
        return SPASM_ERR_UNSUPPORTED;
    }
    if (wait_ev != NULL) {
        spasm_status st = spasm_queue_wait_event(dctx->copy_queue, wait_ev);
        if (st != SPASM_OK) {
            return st;
        }
    }
    spasm_status st = spasm_queue_copy(dctx->copy_queue, dst_va, src_va, size);
    if (st != SPASM_OK) {
        return st;
    }
    if (signal_ev != NULL) {
        st = spasm_queue_record_event(dctx->copy_queue, signal_ev);
    }
    return st;
}

static spasm_status spasm_dctx_dma_sync(struct spasm_ggml_device_ctx * dctx) {
    if (!dctx || !dctx->copy_queue) {
        return SPASM_OK;
    }
    return spasm_queue_sync(dctx->copy_queue, SPASM_SYNC_TIMEOUT_MS);
}

struct spasm_strbuf {
    char * data;
    size_t len;
    size_t cap;
};

static bool sb_append_n(struct spasm_strbuf * sb, const char * s, size_t n) {
    if (sb->len + n + 1u > sb->cap) {
        size_t ncap = sb->cap ? sb->cap * 2u : 4096u;
        while (ncap < sb->len + n + 1u) {
            ncap *= 2u;
        }
        char * nd = (char *)realloc(sb->data, ncap);
        if (!nd) {
            return false;
        }
        sb->data = nd;
        sb->cap  = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool sb_append(struct spasm_strbuf * sb, const char * s) {
    return sb_append_n(sb, s, strlen(s));
}

static bool is_spasm_ident(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == ':';
}

static bool tok_eq(const char * s, size_t n, const char * lit) {
    return strlen(lit) == n && memcmp(s, lit, n) == 0;
}

static bool parse_u32_tok(const char * s, size_t n, int * out) {
    if (n == 0u || n > 9u) {
        return false;
    }
    int v = 0;
    for (size_t i = 0u; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') {
            return false;
        }
        v = v * 10 + (s[i] - '0');
    }
    *out = v;
    return true;
}

static bool parse_vrange(const char * p, const char * end, int * r0, int * r1, const char ** next) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == ',')) p++;
    if (p + 4 >= end || p[0] != 'v' || p[1] != '[') {
        return false;
    }
    const char * a = p + 2;
    const char * q = a;
    while (q < end && *q >= '0' && *q <= '9') q++;
    if (q == a || q >= end || *q != ':') {
        return false;
    }
    int v0 = 0;
    if (!parse_u32_tok(a, (size_t)(q - a), &v0)) {
        return false;
    }
    const char * b = q + 1;
    q = b;
    while (q < end && *q >= '0' && *q <= '9') q++;
    if (q == b || q >= end || *q != ']') {
        return false;
    }
    int v1 = 0;
    if (!parse_u32_tok(b, (size_t)(q - b), &v1)) {
        return false;
    }
    *r0 = v0;
    *r1 = v1;
    if (next) {
        *next = q + 1;
    }
    return true;
}

static bool parse_vreg(const char * p, const char * end, int * r, const char ** next) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == ',')) p++;
    if (p + 1 >= end || p[0] != 'v') {
        return false;
    }
    const char * a = p + 1;
    const char * q = a;
    while (q < end && *q >= '0' && *q <= '9') q++;
    if (q == a) {
        return false;
    }
    int v = 0;
    if (!parse_u32_tok(a, (size_t)(q - a), &v)) {
        return false;
    }
    *r = v;
    if (next) {
        *next = q;
    }
    return true;
}

static void add_unique_sorted(int * arr, int * count, int max_n, int val) {
    for (int i = 0; i < *count; i++) {
        if (arr[i] == val) {
            return;
        }
    }
    if (*count >= max_n) {
        return;
    }
    int pos = *count;
    while (pos > 0 && arr[pos - 1] > val) {
        arr[pos] = arr[pos - 1];
        pos--;
    }
    arr[pos] = val;
    (*count)++;
}

static int find_in_arr(const int * arr, int count, int val) {
    for (int i = 0; i < count; i++) {
        if (arr[i] == val) {
            return i;
        }
    }
    return -1;
}

static bool sb_append_fmt(struct spasm_strbuf * sb, const char * fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof(tmp)) {
        return false;
    }
    return sb_append_n(sb, tmp, (size_t)n);
}

static bool emit_wmma_acc_shuffle(
    struct spasm_strbuf * sb,
    const int * acc_bases,
    int n_acc
) {
    /* Convert RDNA 3.5 Wave32 WMMA D[0..7] (half=0: even rows, half=1: odd rows)
     * into RDNA 4 layout (half=0: rows 0..7, half=1: rows 8..15) so epilogues stay identical. */
    if (!sb_append(sb, "    v_and_b32 v16, 16, v0\n") ||
        !sb_append(sb, "    v_cmp_ne_u32 vcc_lo, 0, v16\n")) {
        return false;
    }
    for (int i = 0; i < n_acc; i++) {
        int a = acc_bases[i];
        if (!sb_append_fmt(sb, "    v_cndmask_b32 v16, v%d, v%d, vcc_lo\n", a + 4, a + 0) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v17, v%d, v%d, vcc_lo\n", a + 5, a + 1) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v18, v%d, v%d, vcc_lo\n", a + 6, a + 2) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v19, v%d, v%d, vcc_lo\n", a + 7, a + 3) ||
            !sb_append(sb,     "    v_permlanex16_b32 v16, v16, s102, s103\n") ||
            !sb_append(sb,     "    v_permlanex16_b32 v17, v17, s102, s103\n") ||
            !sb_append(sb,     "    v_permlanex16_b32 v18, v18, s102, s103\n") ||
            !sb_append(sb,     "    v_permlanex16_b32 v19, v19, s102, s103\n") ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v20, v%d, v16, vcc_lo\n", a + 0) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v21, v16, v%d, vcc_lo\n", a + 4) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v22, v%d, v17, vcc_lo\n", a + 1) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v23, v17, v%d, vcc_lo\n", a + 5) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v24, v%d, v18, vcc_lo\n", a + 2) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v25, v18, v%d, vcc_lo\n", a + 6) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v26, v%d, v19, vcc_lo\n", a + 3) ||
            !sb_append_fmt(sb, "    v_cndmask_b32 v27, v19, v%d, vcc_lo\n", a + 7)) {
            return false;
        }
        for (int k = 0; k < 8; k++) {
            if (!sb_append_fmt(sb, "    v_mov_b32 v%d, v%d\n", a + k, 20 + k)) {
                return false;
            }
        }
    }
    return true;
}

/* Mechanically translate RDNA 4 (gfx1201) .spasm source (including FP16/BF16 WMMA matmul kernels) to RDNA 3.5 (gfx1150). */
static char * translate_rdna4_to_rdna35(const char * src, size_t len, size_t * out_len) {
    int wg_dims = 1;
    bool has_wmma_ops = false;
    bool has_epilogue_lbl = false;
    int max_v = 0;
    int acc_bases[16];
    int n_acc = 0;
    int frag_bases[16];
    int n_frag = 0;
    int ds_vaddrs[8];
    int ds_vaddr_def_line[8];
    int ds_vaddr_hi[8];
    int n_ds_vaddrs = 0;
    int first_wmma_ds_line = -1;
    int last_wmma_line = -1;
    int loop_branch_line = -1;

    const char * p = src;
    const char * end = src + len;
    int line_idx = 0;
    while (p < end) {
        const char * nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char * lend = nl ? nl : end;
        const char * semi = (const char *)memchr(p, ';', (size_t)(lend - p));
        const char * cend = semi ? semi : lend;
        const char * s = p;
        while (s < cend && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
        while (cend > s && (cend[-1] == ' ' || cend[-1] == '\t' || cend[-1] == '\r')) cend--;
        size_t clen = (size_t)(cend - s);

        if (clen >= 8u && memcmp(s, ".wg_dims", 8u) == 0) {
            const char * q = s + 8;
            while (q < cend && (*q == ' ' || *q == '\t')) q++;
            if (q < cend && *q >= '1' && *q <= '3') {
                wg_dims = *q - '0';
            }
        } else if (tok_eq(s, clen, "epilogue:")) {
            has_epilogue_lbl = true;
        } else if (clen > 0u && s[0] != '.' && s[clen - 1u] != ':') {
            const char * m_end = s;
            while (m_end < cend && *m_end != ' ' && *m_end != '\t') m_end++;
            size_t mlen = (size_t)(m_end - s);
            if (tok_eq(s, mlen, "v_wmma_f32_16x16x16_f16") ||
                tok_eq(s, mlen, "v_wmma_f32_16x16x16_bf16")) {
                int d0, d1, a0, a1, b0, b1, c0, c1;
                const char * cur = m_end;
                if (parse_vrange(cur, cend, &d0, &d1, &cur) &&
                    parse_vrange(cur, cend, &a0, &a1, &cur) &&
                    parse_vrange(cur, cend, &b0, &b1, &cur) &&
                    parse_vrange(cur, cend, &c0, &c1, &cur)) {
                    has_wmma_ops = true;
                    last_wmma_line = line_idx;
                    add_unique_sorted(acc_bases, &n_acc, 16, d0);
                    add_unique_sorted(frag_bases, &n_frag, 16, a0);
                    add_unique_sorted(frag_bases, &n_frag, 16, b0);
                }
            }
            /* Track max VGPR index for scratch allocation when WMMA is present */
            const char * q = m_end;
            while (q < cend) {
                if (*q == 'v' && (q == m_end || !is_spasm_ident(q[-1]))) {
                    int r0 = 0, r1 = 0;
                    const char * nq = NULL;
                    if (parse_vrange(q, cend, &r0, &r1, &nq)) {
                        if (r1 > max_v) max_v = r1;
                        q = nq;
                        continue;
                    }
                    if (parse_vreg(q, cend, &r0, &nq)) {
                        if (r0 > max_v) max_v = r0;
                        q = nq;
                        continue;
                    }
                }
                q++;
            }
        }
        p = nl ? (nl + 1) : end;
        line_idx++;
    }

    int frag_map[16];
    bool is_swizzled_lds = false;
    if (has_wmma_ops) {
        /* Second scan: collect WMMA ds_load_b128 vaddrs, their last def lines, and loop exit branch. */
        for (int i = 0; i < 8; i++) {
            ds_vaddr_def_line[i] = -1;
            ds_vaddr_hi[i] = -1;
        }
        p = src;
        line_idx = 0;
        while (p < end) {
            const char * nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            const char * lend = nl ? nl : end;
            const char * semi = (const char *)memchr(p, ';', (size_t)(lend - p));
            const char * cend = semi ? semi : lend;
            const char * s = p;
            while (s < cend && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
            while (cend > s && (cend[-1] == ' ' || cend[-1] == '\t' || cend[-1] == '\r')) cend--;
            size_t clen = (size_t)(cend - s);
            if (clen > 0u && s[0] != '.' && s[clen - 1u] != ':') {
                const char * m_end = s;
                while (m_end < cend && *m_end != ' ' && *m_end != '\t') m_end++;
                size_t mlen = (size_t)(m_end - s);
                if (tok_eq(s, mlen, "ds_load_b128")) {
                    int r0 = 0, r1 = 0, va = 0;
                    const char * cur = m_end;
                    if (parse_vrange(cur, cend, &r0, &r1, &cur) &&
                        parse_vreg(cur, cend, &va, &cur) &&
                        find_in_arr(frag_bases, n_frag, r0) >= 0) {
                        add_unique_sorted(ds_vaddrs, &n_ds_vaddrs, 8, va);
                        if (first_wmma_ds_line < 0) {
                            first_wmma_ds_line = line_idx;
                        }
                    }
                } else if (!has_epilogue_lbl && loop_branch_line < 0 &&
                           line_idx > last_wmma_line && mlen >= 10u &&
                           memcmp(s, "s_cbranch_", 10u) == 0) {
                    loop_branch_line = line_idx;
                }
            }
            p = nl ? (nl + 1) : end;
            line_idx++;
        }

        /* Find the last write to each loop-invariant ds_vaddr before the first WMMA ds_load_b128. */
        p = src;
        line_idx = 0;
        while (p < end && (first_wmma_ds_line < 0 || line_idx < first_wmma_ds_line)) {
            const char * nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            const char * lend = nl ? nl : end;
            const char * semi = (const char *)memchr(p, ';', (size_t)(lend - p));
            const char * cend = semi ? semi : lend;
            const char * s = p;
            while (s < cend && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
            while (cend > s && (cend[-1] == ' ' || cend[-1] == '\t' || cend[-1] == '\r')) cend--;
            size_t clen = (size_t)(cend - s);
            if (clen > 2u && s[0] == 'v' && s[1] == '_') {
                const char * m_end = s;
                while (m_end < cend && *m_end != ' ' && *m_end != '\t') m_end++;
                int dst_v = 0;
                if (parse_vreg(m_end, cend, &dst_v, NULL)) {
                    int di = find_in_arr(ds_vaddrs, n_ds_vaddrs, dst_v);
                    if (di >= 0) {
                        ds_vaddr_def_line[di] = line_idx;
                    }
                }
            }
            p = nl ? (nl + 1) : end;
            line_idx++;
        }

        is_swizzled_lds = (n_ds_vaddrs > 2);
        int next_v = max_v + 1;
        if (is_swizzled_lds) {
            for (int i = 0; i < n_ds_vaddrs; i++) {
                ds_vaddr_hi[i] = next_v++;
            }
        }
        for (int i = 0; i < n_frag; i++) {
            int r = frag_bases[i];
            if (r == 16 && find_in_arr(frag_bases, n_frag, 20) >= 0) {
                frag_map[i] = 16;
            } else if (r == 24 && find_in_arr(frag_bases, n_frag, 28) >= 0) {
                frag_map[i] = 24;
            } else {
                frag_map[i] = next_v;
                next_v += 8;
            }
        }
    }

    struct spasm_strbuf sb = { NULL, 0u, 0u };
    bool prologue_emitted = false;
    p = src;
    line_idx = 0;
    while (p < end) {
        const char * nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char * lend = nl ? nl : end;
        const char * semi = (const char *)memchr(p, ';', (size_t)(lend - p));
        const char * cend = semi ? semi : lend;
        const char * s = p;
        while (s < cend && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
        while (cend > s && (cend[-1] == ' ' || cend[-1] == '\t' || cend[-1] == '\r')) cend--;
        p = nl ? (nl + 1) : end;
        int cur_line = line_idx++;

        size_t clen = (size_t)(cend - s);
        if (clen == 0u) {
            continue;
        }
        if (s[0] == '.') {
            if (clen >= 5u && memcmp(s, ".arch", 5u) == 0 &&
                (clen == 5u || s[5] == ' ' || s[5] == '\t')) {
                if (!sb_append(&sb, ".arch gfx1150\n")) goto fail;
            } else {
                if (!sb_append_n(&sb, s, clen) || !sb_append_n(&sb, "\n", 1u)) goto fail;
            }
            continue;
        }
        if (!prologue_emitted) {
            /* GFX11 delivers wgid_x/y/z in s2/s3/s4 (not ttmp9/ttmp7); preserve in s104/s105. */
            if (!sb_append(&sb, "    s_mov_b32 s104, s2\n")) goto fail;
            if (wg_dims == 2) {
                if (!sb_append(&sb, "    s_mov_b32 s105, s3\n")) goto fail;
            } else if (wg_dims == 3) {
                if (!sb_append(&sb, "    s_lshl_b32 s105, s4, 16\n    s_or_b32 s105, s105, s3\n")) goto fail;
            }
            if (has_wmma_ops) {
                if (!sb_append(&sb, "    s_mov_b32 s102, 0x76543210\n") ||
                    !sb_append(&sb, "    s_mov_b32 s103, 0xfedcba98\n")) {
                    goto fail;
                }
            }
            prologue_emitted = true;
        }
        if (s[clen - 1u] == ':') {
            if (!sb_append_n(&sb, s, clen) || !sb_append_n(&sb, "\n", 1u)) goto fail;
            if (has_wmma_ops && has_epilogue_lbl && tok_eq(s, clen, "epilogue:")) {
                if (!emit_wmma_acc_shuffle(&sb, acc_bases, n_acc)) goto fail;
            }
            continue;
        }

        const char * m_end = s;
        while (m_end < cend && *m_end != ' ' && *m_end != '\t') m_end++;
        size_t mlen = (size_t)(m_end - s);
        const char * rest = m_end;
        while (rest < cend && (*rest == ' ' || *rest == '\t')) rest++;
        size_t rlen = (size_t)(cend - rest);

        if (has_wmma_ops && tok_eq(s, mlen, "ds_load_b128")) {
            int r0 = 0, r1 = 0, va = 0;
            const char * cur = rest;
            if (parse_vrange(cur, cend, &r0, &r1, &cur) &&
                parse_vreg(cur, cend, &va, &cur)) {
                int fi = find_in_arr(frag_bases, n_frag, r0);
                int di = find_in_arr(ds_vaddrs, n_ds_vaddrs, va);
                if (fi >= 0 && di >= 0) {
                    int off = 0;
                    while (cur < cend && (*cur == ' ' || *cur == '\t')) cur++;
                    if ((size_t)(cend - cur) > 7u && memcmp(cur, "offset:", 7u) == 0) {
                        parse_u32_tok(cur + 7, (size_t)(cend - (cur + 7)), &off);
                    }
                    int nr = frag_map[fi];
                    if (is_swizzled_lds) {
                        if (!sb_append_fmt(&sb, "    ds_load_b128 v[%d:%d], v%d offset:%d\n", nr, nr + 3, va, off) ||
                            !sb_append_fmt(&sb, "    ds_load_b128 v[%d:%d], v%d offset:%d\n", nr + 4, nr + 7, ds_vaddr_hi[di], off)) {
                            goto fail;
                        }
                    } else {
                        if (!sb_append_fmt(&sb, "    ds_load_b128 v[%d:%d], v%d offset:%d\n", nr, nr + 3, va, off) ||
                            !sb_append_fmt(&sb, "    ds_load_b128 v[%d:%d], v%d offset:%d\n", nr + 4, nr + 7, va, off + 16)) {
                            goto fail;
                        }
                    }
                    continue;
                }
            }
        }

        if (has_wmma_ops && (tok_eq(s, mlen, "v_wmma_f32_16x16x16_f16") ||
                             tok_eq(s, mlen, "v_wmma_f32_16x16x16_bf16"))) {
            int d0, d1, a0, a1, b0, b1, c0, c1;
            const char * cur = rest;
            if (parse_vrange(cur, cend, &d0, &d1, &cur) &&
                parse_vrange(cur, cend, &a0, &a1, &cur) &&
                parse_vrange(cur, cend, &b0, &b1, &cur) &&
                parse_vrange(cur, cend, &c0, &c1, &cur)) {
                int fa = find_in_arr(frag_bases, n_frag, a0);
                int fb = find_in_arr(frag_bases, n_frag, b0);
                if (fa >= 0 && fb >= 0) {
                    int na = frag_map[fa];
                    int nb = frag_map[fb];
                    if (!sb_append(&sb, "    ") ||
                        !sb_append_n(&sb, s, mlen) ||
                        !sb_append_fmt(&sb, " v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]\n",
                                       d0, d1, na, na + 7, nb, nb + 7, c0, c1)) {
                        goto fail;
                    }
                    continue;
                }
            }
        }

        if (tok_eq(s, mlen, "s_barrier_signal")) {
            if (!sb_append(&sb, "    s_barrier\n")) goto fail;
            continue;
        }
        if (tok_eq(s, mlen, "s_barrier_wait")) {
            continue;
        }
        if (tok_eq(s, mlen, "s_wait_loadcnt")) {
            if (!sb_append(&sb, "    s_waitcnt vmcnt(") || !sb_append_n(&sb, rest, rlen) || !sb_append(&sb, ")\n")) goto fail;
            continue;
        }
        if (tok_eq(s, mlen, "s_wait_storecnt")) {
            if (!sb_append(&sb, "    s_waitcnt_vscnt null, ") || !sb_append_n(&sb, rest, rlen) || !sb_append(&sb, "\n")) goto fail;
            continue;
        }
        if (tok_eq(s, mlen, "s_wait_kmcnt") || tok_eq(s, mlen, "s_wait_dscnt")) {
            if (!sb_append(&sb, "    s_waitcnt lgkmcnt(") || !sb_append_n(&sb, rest, rlen) || !sb_append(&sb, ")\n")) goto fail;
            continue;
        }

        const char * mapped = NULL;
        if      (tok_eq(s, mlen, "s_add_co_u32"))      mapped = "s_add_u32";
        else if (tok_eq(s, mlen, "s_sub_co_u32"))      mapped = "s_sub_u32";
        else if (tok_eq(s, mlen, "s_add_co_ci_u32"))   mapped = "s_addc_u32";
        else if (tok_eq(s, mlen, "s_sub_co_ci_u32"))   mapped = "s_subb_u32";
        else if (tok_eq(s, mlen, "s_add_co_i32"))      mapped = "s_add_i32";
        else if (tok_eq(s, mlen, "s_sub_co_i32"))      mapped = "s_sub_i32";
        else if (tok_eq(s, mlen, "v_min_num_f32"))     mapped = "v_min_f32";
        else if (tok_eq(s, mlen, "v_max_num_f32"))     mapped = "v_max_f32";
        else if (tok_eq(s, mlen, "v_min_num_f32_dpp")) mapped = "v_min_f32_dpp";
        else if (tok_eq(s, mlen, "v_max_num_f32_dpp")) mapped = "v_max_f32_dpp";
        else if (tok_eq(s, mlen, "v_max3_num_f32"))    mapped = "v_max3_f32";
        else if (tok_eq(s, mlen, "v_med3_num_f32"))    mapped = "v_med3_f32";

        if (!sb_append(&sb, "    ")) goto fail;
        if (mapped) {
            if (!sb_append(&sb, mapped)) goto fail;
        } else {
            if (!sb_append_n(&sb, s, mlen)) goto fail;
        }

        if (rlen > 0u) {
            if (!sb_append_n(&sb, " ", 1u)) goto fail;
            bool has_glc = false;
            const char * q = rest;
            while (q < cend) {
                if (is_spasm_ident(*q)) {
                    const char * t0 = q;
                    while (q < cend && is_spasm_ident(*q)) q++;
                    size_t tlen = (size_t)(q - t0);
                    if (tok_eq(t0, tlen, "ttmp9")) {
                        if (!sb_append(&sb, "s104")) goto fail;
                    } else if (tok_eq(t0, tlen, "ttmp7")) {
                        if (!sb_append(&sb, "s105")) goto fail;
                    } else if (tok_eq(t0, tlen, "scope:SCOPE_SYS") ||
                               tok_eq(t0, tlen, "scope:SCOPE_DEV") ||
                               tok_eq(t0, tlen, "th:TH_ATOMIC_RETURN") ||
                               tok_eq(t0, tlen, "th:TH_ATOMIC_NT_RETURN")) {
                        if (!has_glc) {
                            if (!sb_append(&sb, "glc")) goto fail;
                            has_glc = true;
                        }
                    } else if (tok_eq(t0, tlen, "scope:SCOPE_CU") ||
                               tok_eq(t0, tlen, "scope:SCOPE_SE")) {
                        /* default on GFX11 */
                    } else if (tok_eq(t0, tlen, "th:TH_LOAD_NT")) {
                        if (!sb_append(&sb, "slc")) goto fail;
                    } else if (tlen >= 6u && memcmp(t0, "th:TH_", 6u) == 0) {
                        /* strip RDNA4-only temporal hints */
                    } else {
                        if (!sb_append_n(&sb, t0, tlen)) goto fail;
                    }
                } else {
                    if (!sb_append_n(&sb, q, 1u)) goto fail;
                    q++;
                }
            }
        }
        if (!sb_append_n(&sb, "\n", 1u)) goto fail;

        /* Hoist loop-invariant WMMA LDS read address fixup right after each ds_vaddr definition. */
        if (has_wmma_ops) {
            for (int di = 0; di < n_ds_vaddrs; di++) {
                if (cur_line == ds_vaddr_def_line[di]) {
                    int va = ds_vaddrs[di];
                    if (is_swizzled_lds) {
                        int vhi = ds_vaddr_hi[di];
                        if (!sb_append_fmt(&sb, "    v_permlanex16_b32 v%d, v%d, s102, s103\n", vhi, va) ||
                            !sb_append(&sb,     "    v_and_b32 v16, 16, v0\n") ||
                            !sb_append(&sb,     "    v_cmp_ne_u32 vcc_lo, 0, v16\n") ||
                            !sb_append_fmt(&sb, "    v_cndmask_b32 v16, v%d, v%d, vcc_lo\n", vhi, va) ||
                            !sb_append_fmt(&sb, "    v_cndmask_b32 v%d, v%d, v%d, vcc_lo\n", va, va, vhi) ||
                            !sb_append_fmt(&sb, "    v_mov_b32 v%d, v16\n", vhi)) {
                            goto fail;
                        }
                    } else {
                        if (!sb_append(&sb,     "    v_and_b32 v16, 16, v0\n") ||
                            !sb_append_fmt(&sb, "    v_sub_nc_u32 v%d, v%d, v16\n", va, va)) {
                            goto fail;
                        }
                    }
                }
            }
            if (!has_epilogue_lbl && cur_line == loop_branch_line) {
                if (!emit_wmma_acc_shuffle(&sb, acc_bases, n_acc)) goto fail;
            }
        }
    }

    if (out_len) {
        *out_len = sb.len;
    }
    return sb.data;

fail:
    free(sb.data);
    return NULL;
}

static spasm_kernel * load_pack_kernel(
    struct spasm_ggml_device_ctx * dctx,
    const char * name,
    const char * defines
) {
    if (!dctx || !dctx->dev || !dctx->pack || !name) {
        return NULL;
    }
    char fname[256];
    size_t nlen = strlen(name);
    if (nlen >= 6 && strcmp(name + nlen - 6, ".spasm") == 0) {
        snprintf(fname, sizeof(fname), "%s", name);
    } else {
        snprintf(fname, sizeof(fname), "%s.spasm", name);
    }

    spasm_kernel * kern = NULL;
    if (!arch_is_rdna35(dctx->arch)) {
        spasm_status st = spasm_kernel_load_pack(dctx->dev, dctx->pack, fname, defines, &kern);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: load_pack %s failed (%d): %s\n",
                    name, (int)st, spasm_last_error());
            return NULL;
        }
        return kern;
    }

    /* RDNA 3.5: native .arch gfx1150 kernels go directly through spasm_kernel_load_pack;
     * legacy .arch gfx1201 kernels are preprocessed via pack and lowered via translate_rdna4_to_rdna35. */
    spasm_text * src_text = NULL;
    spasm_status st = spasm_pack_read(dctx->ctx, dctx->pack, dctx->model, fname, &src_text);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: pack_read %s failed (%d): %s\n",
                fname, (int)st, spasm_last_error());
        return NULL;
    }
    const char * src = spasm_text_cstr(src_text);
    size_t len = strlen(src);
    if (strstr(src, ".arch gfx1150") != NULL || strstr(src, "arch/ops.inc") != NULL) {
        spasm_text_destroy(src_text);
        st = spasm_kernel_load_pack(dctx->dev, dctx->pack, fname, defines, &kern);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: load_pack %s failed (%d): %s\n",
                    name, (int)st, spasm_last_error());
            return NULL;
        }
        return kern;
    }

    spasm_text * pp_text = NULL;
    const char * pp_src = src;
    size_t pp_len = len;
    if ((defines && defines[0]) ||
        strstr(src, ".include") != NULL || strstr(src, ".macro") != NULL ||
        strstr(src, ".for") != NULL || strstr(src, ".rfor") != NULL ||
        strstr(src, ".rept") != NULL || strstr(src, ".irp") != NULL ||
        strstr(src, ".equ") != NULL || strstr(src, ".set") != NULL ||
        strstr(src, ".if") != NULL || strstr(src, "$(") != NULL) {
        st = spasm_preprocess(dctx->ctx, dctx->model, src, len, defines, dctx->pack, &pp_text);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: preprocess %s failed (%d): %s\n",
                    name, (int)st, spasm_last_error());
            spasm_text_destroy(src_text);
            return NULL;
        }
        pp_src = spasm_text_cstr(pp_text);
        pp_len = strlen(pp_src);
    }

    spasm_bytecode * bc = NULL;
    if (strstr(pp_src, ".arch gfx1150") != NULL) {
        st = spasm_assemble(dctx->ctx, NULL, pp_src, pp_len, NULL, NULL, &bc);
    } else {
        size_t asm_len = pp_len;
        char * translated = translate_rdna4_to_rdna35(pp_src, pp_len, &asm_len);
        if (!translated) {
            if (pp_text) spasm_text_destroy(pp_text);
            spasm_text_destroy(src_text);
            fprintf(stderr, "ggml-spasm: translate %s for RDNA3.5 failed (OOM)\n", name);
            return NULL;
        }
        st = spasm_assemble(dctx->ctx, NULL, translated, asm_len, NULL, NULL, &bc);
        free(translated);
    }
    if (pp_text) {
        spasm_text_destroy(pp_text);
    }
    spasm_text_destroy(src_text);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: assemble %s failed (%d): %s\n",
                name, (int)st, spasm_last_error());
        return NULL;
    }

    st = spasm_kernel_load(dctx->dev, spasm_bytecode_data(bc), spasm_bytecode_size(bc), &kern);
    spasm_bytecode_destroy(bc);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: load %s failed (%d): %s\n",
                name, (int)st, spasm_last_error());
        return NULL;
    }
    return kern;
}

static uint32_t spasm_kslot_hash(const char * name, const char * defines) {
    uint32_t h = 2166136261u;
    if (name) {
        for (const unsigned char * p = (const unsigned char *)name; *p; p++) {
            h ^= *p;
            h *= 16777619u;
        }
    }
    h ^= 0xffu;
    h *= 16777619u;
    if (defines) {
        for (const unsigned char * p = (const unsigned char *)defines; *p; p++) {
            h ^= *p;
            h *= 16777619u;
        }
    }
    return h;
}

struct spasm_kslot * spasm_kslot_lookup(
    const struct spasm_ggml_backend_ctx * cbctx,
    const char * name,
    const char * defines
) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)cbctx;
    if (!bctx || !name) {
        return NULL;
    }
    uint32_t idx = spasm_kslot_hash(name, defines) & SPASM_KSLOT_HT_MASK;
    for (uint32_t probe = 0; probe < SPASM_KSLOT_HT_SIZE; probe++) {
        struct spasm_kslot * s = &bctx->kslots[(idx + probe) & SPASM_KSLOT_HT_MASK];
        if (!s->name) {
            s->name    = name;
            s->defines = defines;
            s->kern    = NULL;
            s->failed  = false;
            bctx->kslot_count++;
            return s;
        }
        bool name_eq = (s->name == name) || (strcmp(s->name, name) == 0);
        bool def_eq  = (s->defines == defines) ||
                       (s->defines && defines && strcmp(s->defines, defines) == 0);
        if (name_eq && def_eq) {
            return s;
        }
    }
    fprintf(stderr, "ggml-spasm: SPASM_KSLOT_HT_SIZE exceeded looking up %s\n", name);
    return NULL;
}

static spasm_kernel * spasm_resolve_kslot(
    struct spasm_ggml_backend_ctx * bctx,
    struct spasm_kslot * slot
) {
    if (!slot) {
        return NULL;
    }
    if (__builtin_expect(slot->kern != NULL, 1)) {
        return slot->kern;
    }
    if (slot->failed) {
        return NULL;
    }
    slot->kern = load_pack_kernel(bctx->dev_ctx, slot->name, slot->defines);
    if (!slot->kern) {
        slot->failed = true;
    }
    return slot->kern;
}

bool ensure_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->q8_1_scratch && bctx->q8_1_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            return false;
        }
        bctx->pending_dispatches = 0;
    }
    if (bctx->q8_1_scratch) {
        spasm_buffer_free(bctx->q8_1_scratch);
        bctx->q8_1_scratch = NULL;
        bctx->q8_1_scratch_va = 0;
        bctx->q8_1_scratch_size = 0;
        bctx->q8_1_valid = false;
        bctx->moe_tiles_valid = false;
    }
    size_t alloc_bytes = need_bytes < (4u << 20) ? (4u << 20) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_DEVICE_VISIBLE, &bctx->q8_1_scratch);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: q8_1 scratch alloc(%zu) failed (%d): %s\n",
                alloc_bytes, (int)st, spasm_last_error());
        return false;
    }
    bctx->q8_1_scratch_va   = spasm_buffer_gpu_va(bctx->q8_1_scratch);
    bctx->q8_1_scratch_size = alloc_bytes;
    bctx->scratch_gen++;
    return true;
}

uint64_t q8_1_tensor_va_span(const struct ggml_tensor * t) {
    uint64_t span = (uint64_t)ggml_nbytes(t);
    const uint64_t row_bytes = (uint64_t)t->ne[0] * (uint64_t)ggml_type_size(t->type);
    uint64_t max_off = row_bytes;
    if (t->ne[1] > 1) max_off += (uint64_t)(t->ne[1] - 1) * (uint64_t)t->nb[1];
    if (t->ne[2] > 1) max_off += (uint64_t)(t->ne[2] - 1) * (uint64_t)t->nb[2];
    if (t->ne[3] > 1) max_off += (uint64_t)(t->ne[3] - 1) * (uint64_t)t->nb[3];
    return max_off > span ? max_off : span;
}

/* Claim q8_1_scratch for a non-cached temporary write: force an inter-op barrier
 * so no prior concurrent op is still reading or writing q8_1_scratch_va. */
bool claim_q8_1_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (!ensure_q8_1_scratch(bctx, need_bytes)) {
        return false;
    }
    bctx->next_no_barrier = false;
    bctx->q8_1_valid      = false;
    bctx->moe_tiles_valid = false;
    return true;
}

bool ensure_q8_1_glu_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->q8_1_glu_scratch && bctx->q8_1_glu_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->q8_1_glu_scratch && bctx->pending_dispatches > 0) {
        if (spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            return false;
        }
        bctx->pending_dispatches = 0;
    }
    if (bctx->q8_1_glu_scratch) {
        spasm_buffer_free(bctx->q8_1_glu_scratch);
        bctx->q8_1_glu_scratch      = NULL;
        bctx->q8_1_glu_scratch_va   = 0;
        bctx->q8_1_glu_scratch_size = 0;
        bctx->q8_1_glu_valid        = false;
    }
    size_t alloc_bytes = need_bytes < (512u << 10) ? (512u << 10) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_DEVICE_VISIBLE, &bctx->q8_1_glu_scratch);
    if (st != SPASM_OK) {
        return false;
    }
    bctx->q8_1_glu_scratch_va   = spasm_buffer_gpu_va(bctx->q8_1_glu_scratch);
    bctx->q8_1_glu_scratch_size = alloc_bytes;
    bctx->scratch_gen++;
    return true;
}

bool ensure_src1_f32_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->src1_f32_scratch && bctx->src1_f32_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            return false;
        }
        bctx->pending_dispatches = 0;
    }
    if (bctx->src1_f32_scratch) {
        spasm_buffer_free(bctx->src1_f32_scratch);
        bctx->src1_f32_scratch = NULL;
        bctx->src1_f32_scratch_va = 0;
        bctx->src1_f32_scratch_size = 0;
    }
    size_t alloc_bytes = need_bytes < (1u << 20) ? (1u << 20) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_DEVICE_VISIBLE, &bctx->src1_f32_scratch);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: src1_f32 scratch alloc(%zu) failed (%d): %s\n",
                alloc_bytes, (int)st, spasm_last_error());
        return false;
    }
    bctx->src1_f32_scratch_va   = spasm_buffer_gpu_va(bctx->src1_f32_scratch);
    bctx->src1_f32_scratch_size = alloc_bytes;
    bctx->scratch_gen++;
    return true;
}

bool ensure_dflash2_dyn_scratch(struct spasm_ggml_backend_ctx * bctx, size_t need_bytes) {
    if (bctx->dflash2_dyn_scratch && bctx->dflash2_dyn_scratch_size >= need_bytes) {
        return true;
    }
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            return false;
        }
        bctx->pending_dispatches = 0;
    }
    if (bctx->dflash2_dyn_scratch) {
        spasm_buffer_free(bctx->dflash2_dyn_scratch);
        bctx->dflash2_dyn_scratch      = NULL;
        bctx->dflash2_dyn_scratch_va   = 0;
        bctx->dflash2_dyn_scratch_size = 0;
    }
    size_t alloc_bytes = need_bytes < (256u << 10) ? (256u << 10) : ((need_bytes + 4095u) & ~(size_t)4095u);
    spasm_status st = spasm_buffer_alloc(bctx->dev_ctx->dev, alloc_bytes, SPASM_MEM_DEVICE_VISIBLE, &bctx->dflash2_dyn_scratch);
    if (st != SPASM_OK) {
        return false;
    }
    bctx->dflash2_dyn_scratch_va   = spasm_buffer_gpu_va(bctx->dflash2_dyn_scratch);
    bctx->dflash2_dyn_scratch_size = alloc_bytes;
    bctx->scratch_gen++;
    return true;
}

enum ggml_status dispatch_async(
    struct spasm_ggml_backend_ctx * bctx,
    struct spasm_kslot * slot,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
    uint32_t lds_bytes,
    const void * kernarg,
    size_t kernarg_size
) {
    spasm_kernel * kern = spasm_resolve_kslot(bctx, slot);
    if (!kern) {
        fprintf(stderr, "ggml-spasm: lazy kernel load failed for %s\n",
                slot ? slot->name : "(null)");
        return GGML_STATUS_FAILED;
    }
    uint32_t flags = bctx->next_no_barrier ? (uint32_t)SPASM_DISPATCH_NO_BARRIER : 0u;
    bctx->next_no_barrier = false;
    if (bctx->batch_doorbell) {
        flags |= (uint32_t)SPASM_DISPATCH_DEFER_DOORBELL;
    }

    if (bctx->pending_dispatches >= SPASM_RING_FLUSH_THRESHOLD) {
        spasm_status sync_st = spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        if (sync_st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: queue flush sync failed (%d): %s\n",
                    (int)sync_st, spasm_last_error());
            return GGML_STATUS_FAILED;
        }
        bctx->pending_dispatches = 0;
        flags &= ~(uint32_t)SPASM_DISPATCH_NO_BARRIER;
    }

    const uint32_t wx = wg_x ? (uint32_t)wg_x : 1u;
    const uint32_t wy = wg_y ? (uint32_t)wg_y : 1u;
    const uint32_t wz = wg_z ? (uint32_t)wg_z : 1u;
    const uint32_t groups_x = grid_x ? ((grid_x + wx - 1u) / wx) : 1u;
    const uint32_t groups_y = grid_y ? ((grid_y + wy - 1u) / wy) : 1u;
    const uint32_t groups_z = grid_z ? ((grid_z + wz - 1u) / wz) : 1u;

    spasm_status st = spasm_queue_dispatch(
        bctx->queue, kern,
        groups_x, groups_y, groups_z,
        wg_x, wg_y, wg_z,
        lds_bytes, kernarg, kernarg_size,
        flags
    );
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: dispatch failed (%d): %s\n",
                (int)st, spasm_last_error());
        return GGML_STATUS_FAILED;
    }
    bctx->pending_dispatches++;
    if (flags & (uint32_t)SPASM_DISPATCH_NO_BARRIER) {
        bctx->concurrent_dispatches++;
    }
    if (bctx->batch_doorbell && (bctx->pending_dispatches & 31u) == 0u) {
        spasm_queue_flush(bctx->queue);
    }
    return GGML_STATUS_SUCCESS;
}

/* ========================================================================= */
/* Load-time Q4_K_T16 weight repacking (0% size overhead, bit-exact)         */
/* ========================================================================= */

static int spasm_repack_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = getenv("SPASM_REPACK");
        cached = (env && env[0]) ? atoi(env) : 1;
    }
    return cached;
}

static void spasm_repack_clear_range(struct spasm_ggml_device_ctx * dctx, uint64_t lo, uint64_t hi) {
    if (!dctx || !dctx->repack_entries || dctx->repack_count == 0) {
        return;
    }
    uint32_t w = 0;
    for (uint32_t i = 0; i < dctx->repack_count; i++) {
        uint64_t eva = dctx->repack_entries[i].va;
        if (eva >= lo && eva < hi) {
            continue;
        }
        dctx->repack_entries[w++] = dctx->repack_entries[i];
    }
    dctx->repack_count = w;
}

static void spasm_repack_insert(
    struct spasm_ggml_device_ctx * dctx,
    uint64_t va,
    size_t nbytes,
    int64_t k,
    int64_t m,
    enum ggml_type type
) {
    if (!dctx) return;
    spasm_repack_clear_range(dctx, va, va + (uint64_t)nbytes);
    if (dctx->repack_count >= dctx->repack_cap) {
        uint32_t new_cap = dctx->repack_cap ? dctx->repack_cap * 2u : 512u;
        struct spasm_repack_entry * p = (struct spasm_repack_entry *)realloc(
            dctx->repack_entries, (size_t)new_cap * sizeof(*p));
        if (!p) return;
        dctx->repack_entries = p;
        dctx->repack_cap = new_cap;
    }
    dctx->repack_entries[dctx->repack_count++] = (struct spasm_repack_entry){
        .va = va, .nbytes = nbytes, .k = k, .m = m, .type = type
    };
}

static const struct spasm_repack_entry * spasm_repack_lookup_exact(
    const struct spasm_ggml_device_ctx * dctx,
    uint64_t va
) {
    if (!dctx || !dctx->repack_entries || dctx->repack_count == 0) {
        return NULL;
    }
    for (uint32_t i = 0; i < dctx->repack_count; i++) {
        if (dctx->repack_entries[i].va == va) {
            return &dctx->repack_entries[i];
        }
    }
    return NULL;
}

bool spasm_repack_lookup_t16(
    const struct spasm_ggml_device_ctx * dctx,
    uint64_t va,
    enum ggml_type type,
    int64_t k,
    int64_t m,
    size_t nb01
) {
    if (!dctx || !dctx->repack_entries || dctx->repack_count == 0) {
        return false;
    }
    const int64_t k_align = (type == GGML_TYPE_Q8_0) ? 64 : 256;
    if (k < k_align || (k % k_align) != 0 || m < 16 || (m % 16) != 0) {
        return false;
    }
    const size_t tile_row_bytes = 16u * nb01;
    for (uint32_t i = 0; i < dctx->repack_count; i++) {
        const struct spasm_repack_entry * e = &dctx->repack_entries[i];
        if (va >= e->va && va < e->va + (uint64_t)e->nbytes) {
            if (e->type != type || e->k != k) return false;
            const uint64_t rel = va - e->va;
            if ((rel % (uint64_t)tile_row_bytes) != 0) return false;
            const size_t need = (size_t)m * nb01;
            if (rel + (uint64_t)need > (uint64_t)e->nbytes) return false;
            return true;
        }
    }
    return false;
}

static void repack_t16_block(uint8_t * dblk, const uint8_t * sblk, enum ggml_type type, int r) {
    switch (type) {
        case GGML_TYPE_Q4_K:
            for (int c = 0; c < 9; c++) {
                memcpy(dblk + (size_t)c * 256u + (size_t)r * 16u, sblk + (size_t)c * 16u, 16u);
            }
            break;
        case GGML_TYPE_Q5_K:
            for (int c = 0; c < 11; c++) {
                memcpy(dblk + (size_t)c * 256u + (size_t)r * 16u, sblk + (size_t)c * 16u, 16u);
            }
            break;
        case GGML_TYPE_IQ4_XS:
            memcpy(dblk + (size_t)r * 8u, sblk, 8u);
            for (int c = 0; c < 8; c++) {
                memcpy(dblk + 128u + (size_t)c * 256u + (size_t)r * 16u, sblk + 8u + (size_t)c * 16u, 16u);
            }
            break;
        case GGML_TYPE_Q6_K:
            for (int c = 0; c < 13; c++) {
                memcpy(dblk + (size_t)c * 256u + (size_t)r * 16u, sblk + (size_t)c * 16u, 16u);
            }
            memcpy(dblk + 3328u + (size_t)r * 2u, sblk + 208u, 2u);
            break;
        case GGML_TYPE_Q8_0:
            memcpy(dblk + (size_t)r * 2u, sblk, 2u);
            memcpy(dblk + 32u + (size_t)r * 16u, sblk + 2u, 16u);
            memcpy(dblk + 288u + (size_t)r * 16u, sblk + 18u, 16u);
            break;
        default:
            break;
    }
}

static void unrepack_t16_block(uint8_t * dblk, const uint8_t * sblk, enum ggml_type type, int r) {
    switch (type) {
        case GGML_TYPE_Q4_K:
            for (int c = 0; c < 9; c++) {
                memcpy(dblk + (size_t)c * 16u, sblk + (size_t)c * 256u + (size_t)r * 16u, 16u);
            }
            break;
        case GGML_TYPE_Q5_K:
            for (int c = 0; c < 11; c++) {
                memcpy(dblk + (size_t)c * 16u, sblk + (size_t)c * 256u + (size_t)r * 16u, 16u);
            }
            break;
        case GGML_TYPE_IQ4_XS:
            memcpy(dblk, sblk + (size_t)r * 8u, 8u);
            for (int c = 0; c < 8; c++) {
                memcpy(dblk + 8u + (size_t)c * 16u, sblk + 128u + (size_t)c * 256u + (size_t)r * 16u, 16u);
            }
            break;
        case GGML_TYPE_Q6_K:
            for (int c = 0; c < 13; c++) {
                memcpy(dblk + (size_t)c * 16u, sblk + (size_t)c * 256u + (size_t)r * 16u, 16u);
            }
            memcpy(dblk + 208u, sblk + 3328u + (size_t)r * 2u, 2u);
            break;
        case GGML_TYPE_Q8_0:
            memcpy(dblk, sblk + (size_t)r * 2u, 2u);
            memcpy(dblk + 2u, sblk + 32u + (size_t)r * 16u, 16u);
            memcpy(dblk + 18u, sblk + 288u + (size_t)r * 16u, 16u);
            break;
        default:
            break;
    }
}

static size_t t16_blk_bytes(enum ggml_type type, int64_t * out_blk_k) {
    switch (type) {
        case GGML_TYPE_Q4_K:   *out_blk_k = 256; return 144u;
        case GGML_TYPE_Q5_K:   *out_blk_k = 256; return 176u;
        case GGML_TYPE_IQ4_XS: *out_blk_k = 256; return 136u;
        case GGML_TYPE_Q6_K:   *out_blk_k = 256; return 210u;
        case GGML_TYPE_Q8_0:   *out_blk_k = 32;  return 34u;
        default:               *out_blk_k = 0;   return 0u;
    }
}

static void repack_t16_host(uint8_t * dst, const uint8_t * src, enum ggml_type type, int64_t k, int64_t m) {
    int64_t blk_k = 0;
    const size_t blk_b = t16_blk_bytes(type, &blk_k);
    if (blk_b == 0) return;
    const int64_t n_blk = k / blk_k;
    const int64_t n_tm = m / 16;
    const size_t row_bytes = (size_t)n_blk * blk_b;
    const size_t tile_blk_b = 16u * blk_b;
    const size_t tile_bytes = (size_t)n_blk * tile_blk_b;
    uint8_t stack_buf[262144];
    uint8_t * tile_buf = (tile_bytes <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(tile_bytes);
    if (!tile_buf) {
        uint8_t sb_buf[4096];
        for (int64_t tm = 0; tm < n_tm; tm++) {
            const uint8_t * src_tile = src + (size_t)(tm * 16) * row_bytes;
            uint8_t * dst_tile = dst + (size_t)tm * tile_bytes;
            for (int64_t b = 0; b < n_blk; b++) {
                for (int r = 0; r < 16; r++) {
                    repack_t16_block(sb_buf, src_tile + (size_t)r * row_bytes + (size_t)b * blk_b, type, r);
                }
                memcpy(dst_tile + (size_t)b * tile_blk_b, sb_buf, tile_blk_b);
            }
        }
        return;
    }
    for (int64_t tm = 0; tm < n_tm; tm++) {
        const uint8_t * src_tile = src + (size_t)(tm * 16) * row_bytes;
        for (int r = 0; r < 16; r++) {
            const uint8_t * srow = src_tile + (size_t)r * row_bytes;
            for (int64_t b = 0; b < n_blk; b++) {
                repack_t16_block(tile_buf + (size_t)b * tile_blk_b, srow + (size_t)b * blk_b, type, r);
            }
        }
        memcpy(dst + (size_t)tm * tile_bytes, tile_buf, tile_bytes);
    }
    if (tile_buf != stack_buf) {
        free(tile_buf);
    }
}

static void unrepack_t16_host(uint8_t * dst, const uint8_t * src, enum ggml_type type, int64_t k, int64_t m) {
    int64_t blk_k = 0;
    const size_t blk_b = t16_blk_bytes(type, &blk_k);
    if (blk_b == 0) return;
    const int64_t n_blk = k / blk_k;
    const int64_t n_tm = m / 16;
    const size_t row_bytes = (size_t)n_blk * blk_b;
    const size_t tile_blk_b = 16u * blk_b;
    const size_t tile_bytes = (size_t)n_blk * tile_blk_b;
    for (int64_t tm = 0; tm < n_tm; tm++) {
        uint8_t * dst_tile = dst + (size_t)(tm * 16) * row_bytes;
        const uint8_t * src_tile = src + (size_t)tm * tile_bytes;
        for (int64_t b = 0; b < n_blk; b++) {
            const uint8_t * sblk = src_tile + (size_t)b * tile_blk_b;
            for (int r = 0; r < 16; r++) {
                unrepack_t16_block(dst_tile + (size_t)r * row_bytes + (size_t)b * blk_b, sblk, type, r);
            }
        }
    }
}

static bool can_repack_t16(
    const struct spasm_ggml_device_ctx * dctx,
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * tensor,
    size_t offset,
    size_t size
) {
    const int mode = spasm_repack_mode();
    if (mode <= 0 || !dctx || !arch_is_rdna35(dctx->arch)) {
        return false;
    }
    if (mode == 1 && buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (!tensor || tensor->view_src != NULL || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    int64_t blk_k = 0;
    const size_t blk_b = t16_blk_bytes(tensor->type, &blk_k);
    if (blk_b == 0) {
        return false;
    }
    const int64_t k = tensor->ne[0];
    const int64_t m = tensor->ne[1];
    const int64_t k_align = (tensor->type == GGML_TYPE_Q8_0) ? 64 : 256;
    if (k < k_align || (k % k_align) != 0 || m < 16 || (m % 16) != 0) {
        return false;
    }
    const size_t row_bytes = (size_t)(k / blk_k) * blk_b;
    if (tensor->nb[1] != row_bytes) {
        return false;
    }
    if (offset != 0 || size != (size_t)m * row_bytes) {
        return false;
    }
    if (tensor->name[0] != '\0' && strstr(tensor->name, "embd") != NULL) {
        return false;
    }
    if (tensor->type == GGML_TYPE_Q8_0 && m >= 65536) {
        return false;
    }
    return true;
}

/* ========================================================================= */
/* Buffer interface                                                          */
/* ========================================================================= */

static void spasm_buf_free(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    if (bctx) {
        if (bctx->dev_ctx) {
            spasm_repack_clear_range(bctx->dev_ctx, bctx->gpu_va, bctx->gpu_va + (uint64_t)bctx->size);
            spasm_kpool_invalidate_dev_range(bctx->dev_ctx, bctx->gpu_va, bctx->gpu_va + (uint64_t)bctx->size);
            bctx->dev_ctx->buf_free_gen++;
        }
        spasm_buffer_free(bctx->buf);
        free(bctx);
    }
}

static void * spasm_buf_get_base(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    return (void *)(uintptr_t)bctx->gpu_va;
}

static void spasm_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    uint8_t value,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    spasm_repack_clear_range(bctx->dev_ctx, (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset,
                             (uint64_t)(uintptr_t)tensor->data + (uint64_t)(offset + size));
    spasm_kpool_invalidate_dev_range(bctx->dev_ctx, (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset,
                                     (uint64_t)(uintptr_t)tensor->data + (uint64_t)(offset + size));
    spasm_status st = spasm_buffer_memset(bctx->buf, buf_off, value, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: memset_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
}

static void spasm_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    const void * data,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    const uint64_t va = (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset;
    const int pmode = spasm_profile_mode();
    double pt0 = (pmode == 1) ? now_us() : 0.0;

    if (can_repack_t16(dctx, buffer, tensor, offset, size)) {
        double rt0 = now_us();
        void * host_base = spasm_buffer_host_ptr(bctx->buf);
        if (host_base != NULL && buf_off + size <= bctx->size) {
            repack_t16_host((uint8_t *)host_base + buf_off, (const uint8_t *)data,
                            tensor->type, tensor->ne[0], tensor->ne[1]);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            spasm_repack_insert(dctx, va, size, tensor->ne[0], tensor->ne[1], tensor->type);
            dctx->repack_total_bytes += size;
            dctx->repack_total_us += (now_us() - rt0);
            if (pmode >= 1) {
                fprintf(stderr, "  repack_t16(%s) %s [%lldx%lld] size=%.2f MB total=%.1f ms (%u tensors)\n",
                        ggml_type_name(tensor->type), tensor->name,
                        (long long)tensor->ne[0], (long long)tensor->ne[1],
                        (double)size / 1e6, dctx->repack_total_us / 1000.0, dctx->repack_count);
            }
            return;
        }
        uint8_t * tmp = (uint8_t *)malloc(size);
        if (tmp) {
            repack_t16_host(tmp, (const uint8_t *)data, tensor->type, tensor->ne[0], tensor->ne[1]);
            spasm_status st = spasm_buffer_upload(bctx->buf, buf_off, tmp, size);
            free(tmp);
            if (st != SPASM_OK) {
                fprintf(stderr, "ggml-spasm: set_tensor (repack) failed (%d): %s\n",
                        (int)st, spasm_last_error());
                return;
            }
            spasm_repack_insert(dctx, va, size, tensor->ne[0], tensor->ne[1], tensor->type);
            dctx->repack_total_bytes += size;
            dctx->repack_total_us += (now_us() - rt0);
            return;
        }
    }

    spasm_repack_clear_range(dctx, va, va + (uint64_t)size);
    spasm_kpool_invalidate_dev_range(dctx, va, va + (uint64_t)size);
    spasm_status st = spasm_buffer_upload(bctx->buf, buf_off, data, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: set_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
    if (pmode == 1 && (now_us() - pt0) > 100.0) {
        fprintf(stderr, "  set_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
    }
}

static bool ensure_dma_staging(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->dma_staging != NULL) {
        return true;
    }
    if (!ensure_device_open(dctx)) {
        return false;
    }
    if (spasm_buffer_alloc(dctx->dev, SPASM_DMA_STAGING_BYTES, SPASM_MEM_HOST_COHERENT, &dctx->dma_staging) != SPASM_OK) {
        return false;
    }
    return true;
}

#define SPASM_IQ_LUT_OFF_IQ2_XXS  0u
#define SPASM_IQ_LUT_OFF_IQ2_XS   2048u
#define SPASM_IQ_LUT_OFF_IQ2_S    6144u
#define SPASM_IQ_LUT_OFF_IQ3_XXS  14336u
#define SPASM_IQ_LUT_OFF_IQ3_S    15360u
#define SPASM_IQ_LUT_OFF_IQ1_S    17408u
#define SPASM_IQ_LUT_TOTAL_BYTES  33792u

static bool ensure_iq_luts(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->iq_lut_buf != NULL) {
        return true;
    }
    if (!ensure_device_open(dctx)) {
        return false;
    }
    if (spasm_buffer_alloc(dctx->dev, SPASM_IQ_LUT_TOTAL_BYTES, SPASM_MEM_DEVICE_VISIBLE, &dctx->iq_lut_buf) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: failed to alloc IQ LUT buffer: %s\n", spasm_last_error());
        dctx->iq_lut_buf = NULL;
        return false;
    }
    spasm_status st = SPASM_OK;
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ2_XXS, iq2xxs_grid, sizeof(iq2xxs_grid));
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ2_XS,  iq2xs_grid,  sizeof(iq2xs_grid));
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ2_S,   iq2s_grid,   sizeof(iq2s_grid));
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ3_XXS, iq3xxs_grid, sizeof(iq3xxs_grid));
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ3_S,   iq3s_grid,   sizeof(iq3s_grid));
    if (st == SPASM_OK) st = spasm_buffer_upload(dctx->iq_lut_buf, SPASM_IQ_LUT_OFF_IQ1_S,   iq1s_grid,   sizeof(iq1s_grid));
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: failed to upload IQ LUTs: %s\n", spasm_last_error());
        spasm_buffer_free(dctx->iq_lut_buf);
        dctx->iq_lut_buf = NULL;
        return false;
    }
    dctx->iq_lut_va = spasm_buffer_gpu_va(dctx->iq_lut_buf);
    return true;
}

uint64_t iq_lut_va_for_type(struct spasm_ggml_device_ctx * dctx, enum ggml_type type) {
    uint32_t off = 0u;
    switch (type) {
        case GGML_TYPE_IQ2_XXS: off = SPASM_IQ_LUT_OFF_IQ2_XXS; break;
        case GGML_TYPE_IQ2_XS:  off = SPASM_IQ_LUT_OFF_IQ2_XS;  break;
        case GGML_TYPE_IQ2_S:   off = SPASM_IQ_LUT_OFF_IQ2_S;   break;
        case GGML_TYPE_IQ3_XXS: off = SPASM_IQ_LUT_OFF_IQ3_XXS; break;
        case GGML_TYPE_IQ3_S:   off = SPASM_IQ_LUT_OFF_IQ3_S;   break;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   off = SPASM_IQ_LUT_OFF_IQ1_S;   break;
        default: return 0u;
    }
    if (!ensure_iq_luts(dctx)) {
        return 0u;
    }
    return dctx->iq_lut_va + (uint64_t)off;
}

static bool ensure_dma_ready(struct spasm_ggml_device_ctx * dctx) {
    if (dctx->k_dma_copy != NULL) {
        return true;
    }
    if (!ensure_dma_staging(dctx)) {
        return false;
    }
    if (spasm_queue_create(dctx->dev, SPASM_QUEUE_COMPUTE, &dctx->dma_queue) != SPASM_OK) {
        return false;
    }
    dctx->k_dma_copy = load_pack_kernel(dctx, "dma_copy_u32", NULL);
    if (!dctx->k_dma_copy) {
        spasm_queue_destroy(dctx->dma_queue);
        dctx->dma_queue = NULL;
        return false;
    }
    return true;
}

static void spasm_buf_get_tensor(
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * tensor,
    void * data,
    size_t offset,
    size_t size
) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    size_t buf_off = ((size_t)(uintptr_t)tensor->data - (size_t)bctx->gpu_va) + offset;
    const int pmode = spasm_profile_mode();
    double pt0 = (pmode == 1) ? now_us() : 0.0;

    if (offset == 0 && bctx->dev_ctx && bctx->dev_ctx->repack_count > 0) {
        const struct spasm_repack_entry * re = spasm_repack_lookup_exact(
            bctx->dev_ctx, (uint64_t)(uintptr_t)tensor->data);
        if (re && re->nbytes == size) {
            uint8_t * tmp = (uint8_t *)malloc(size);
            if (tmp) {
                spasm_status st = spasm_buffer_download(bctx->buf, buf_off, tmp, size);
                if (st == SPASM_OK) {
                    unrepack_t16_host((uint8_t *)data, tmp, re->type, re->k, re->m);
                } else {
                    fprintf(stderr, "ggml-spasm: get_tensor (unrepack) failed (%d): %s\n",
                            (int)st, spasm_last_error());
                }
                free(tmp);
                return;
            }
        }
    }

    /* Avoid slow x86 CPU reads from WC PCIe BAR VRAM by copying VRAM -> coherent GTT via hardware SDMA.
     * On RDNA 3.5 APUs, buffers live in CPU-cached GTT system RAM so direct memcpy is much faster. */
    if (!arch_is_rdna35(bctx->dev_ctx->arch) && size >= 256u && ensure_dma_staging(bctx->dev_ctx)) {
        struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
        const uint64_t staging_va = spasm_buffer_gpu_va(dctx->dma_staging);
        const void * staging_host = spasm_buffer_host_ptr(dctx->dma_staging);
        size_t done = 0;
        bool ok = true;
        while (done < size) {
            size_t chunk = size - done;
            if (chunk > SPASM_DMA_STAGING_BYTES) {
                chunk = SPASM_DMA_STAGING_BYTES;
            }
            if (spasm_dctx_dma_copy(
                    dctx, staging_va, bctx->gpu_va + (uint64_t)(buf_off + done),
                    chunk) != SPASM_OK) {
                ok = false;
                break;
            }
            memcpy((char *)data + done, staging_host, chunk);
            done += chunk;
        }
        if (ok) {
            if (pmode == 1) {
                fprintf(stderr, "  SDMA get_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
            }
            return;
        }
    }

    /* Fallback to compute-queue DMA copy if SDMA is unavailable (discrete VRAM only). */
    if (!arch_is_rdna35(bctx->dev_ctx->arch) && size >= 256u && ((buf_off & 3u) == 0u) && ensure_dma_ready(bctx->dev_ctx)) {
        struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
        const size_t aligned = size & ~(size_t)3u;
        const uint64_t staging_va = spasm_buffer_gpu_va(dctx->dma_staging);
        const void * staging_host = spasm_buffer_host_ptr(dctx->dma_staging);
        size_t done = 0;
        bool ok = true;
        while (done < aligned) {
            size_t chunk = aligned - done;
            if (chunk > SPASM_DMA_STAGING_BYTES) {
                chunk = SPASM_DMA_STAGING_BYTES;
            }
            uint32_t n_u32 = (uint32_t)(chunk >> 2);
            struct ka_dma_copy ka = {
                .ptr_src = bctx->gpu_va + (uint64_t)(buf_off + done),
                .ptr_dst = staging_va,
                .n_u32   = n_u32,
                .pad     = {0, 0, 0},
            };
            uint32_t n_groups = (((n_u32 + 3u) / 4u) + 255u) / 256u;
            if (n_groups == 0u) n_groups = 1u;
            if (spasm_queue_dispatch(
                    dctx->dma_queue, dctx->k_dma_copy,
                    n_groups, 1u, 1u,
                    256u, 1u, 1u,
                    0u, &ka, sizeof(ka), SPASM_DISPATCH_NONE) != SPASM_OK ||
                spasm_queue_sync(dctx->dma_queue, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
                ok = false;
                break;
            }
            memcpy((char *)data + done, staging_host, chunk);
            done += chunk;
        }
        if (ok) {
            if (size > aligned) {
                spasm_buffer_download(bctx->buf, buf_off + aligned, (char *)data + aligned, size - aligned);
            }
            if (pmode == 1) {
                fprintf(stderr, "  DMA get_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
            }
            return;
        }
    }

    spasm_status st = spasm_buffer_download(bctx->buf, buf_off, data, size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: get_tensor failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
    if (pmode == 1) {
        fprintf(stderr, "  BAR get_tensor %s size=%zu time=%.1f us\n", tensor->name, size, now_us() - pt0);
    }
}

static bool spasm_buf_cpy_tensor(
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst
) {
    struct spasm_ggml_buffer_ctx * dst_bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    struct spasm_ggml_device_ctx * dctx = dst_bctx->dev_ctx;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes == 0 || nbytes != ggml_nbytes(dst) || !src->buffer || !dctx->dev) {
        return false;
    }
    const uint64_t dst_va = (uint64_t)(uintptr_t)dst->data;
    spasm_kpool_invalidate_dev_range(dctx, dst_va, dst_va + (uint64_t)nbytes);
    if (src->buffer->buft == &dctx->buft) {
        const uint64_t src_va = (uint64_t)(uintptr_t)src->data;
        if (spasm_dctx_dma_copy(dctx, dst_va, src_va, nbytes) == SPASM_OK) {
            return true;
        }
        return false;
    }
    if (src->buffer->buft == &dctx->host_buft) {
        struct spasm_ggml_host_buffer_ctx * src_hctx = (struct spasm_ggml_host_buffer_ctx *)src->buffer->context;
        if (src_hctx && src_hctx->gpu_va != 0 && nbytes >= 256u) {
            const size_t src_off = (size_t)((const char *)src->data - (const char *)src_hctx->host_ptr);
            if (spasm_dctx_dma_copy(dctx, dst_va, src_hctx->gpu_va + (uint64_t)src_off, nbytes) == SPASM_OK) {
                return true;
            }
        }
        return false;
    }
    return false;
}

static void spasm_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    struct spasm_ggml_buffer_ctx * bctx = (struct spasm_ggml_buffer_ctx *)buffer->context;
    spasm_kpool_invalidate_dev_range(bctx->dev_ctx, bctx->gpu_va, bctx->gpu_va + (uint64_t)bctx->size);
    spasm_status st = spasm_buffer_memset(bctx->buf, 0, value, bctx->size);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: buffer clear failed (%d): %s\n",
                (int)st, spasm_last_error());
    }
}

static const struct ggml_backend_buffer_i spasm_buf_i = {
    /* .free_buffer   = */ spasm_buf_free,
    /* .get_base      = */ spasm_buf_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ spasm_buf_memset_tensor,
    /* .set_tensor    = */ spasm_buf_set_tensor,
    /* .get_tensor    = */ spasm_buf_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ spasm_buf_cpy_tensor,
    /* .clear         = */ spasm_buf_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

/* ========================================================================= */
/* Host (pinned GTT) buffer interface                                        */
/* ========================================================================= */

static void spasm_host_buf_free(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_host_buffer_ctx * hctx = (struct spasm_ggml_host_buffer_ctx *)buffer->context;
    if (hctx) {
        if (hctx->dev_ctx) {
            hctx->dev_ctx->buf_free_gen++;
        }
        if (hctx->buf) {
            spasm_buffer_free(hctx->buf);
        } else {
            free(hctx->host_ptr);
        }
        free(hctx);
    }
}

static void * spasm_host_buf_get_base(ggml_backend_buffer_t buffer) {
    struct spasm_ggml_host_buffer_ctx * hctx = (struct spasm_ggml_host_buffer_ctx *)buffer->context;
    return hctx->host_ptr;
}

static void spasm_host_buf_memset_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    uint8_t value,
    size_t offset,
    size_t size
) {
    GGML_UNUSED(buffer);
    memset((char *)tensor->data + offset, value, size);
}

static void spasm_host_buf_set_tensor(
    ggml_backend_buffer_t buffer,
    struct ggml_tensor * tensor,
    const void * data,
    size_t offset,
    size_t size
) {
    GGML_UNUSED(buffer);
    memcpy((char *)tensor->data + offset, data, size);
}

static void spasm_host_buf_get_tensor(
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * tensor,
    void * data,
    size_t offset,
    size_t size
) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *)tensor->data + offset, size);
}

static bool spasm_host_buf_cpy_tensor(
    ggml_backend_buffer_t buffer,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst
) {
    struct spasm_ggml_host_buffer_ctx * dst_hctx = (struct spasm_ggml_host_buffer_ctx *)buffer->context;
    struct spasm_ggml_device_ctx * dctx = dst_hctx->dev_ctx;
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes == 0 || nbytes != ggml_nbytes(dst) || !src->buffer) {
        return false;
    }
    if (src->buffer->buft == &dctx->buft && dst_hctx->gpu_va != 0 && dctx->dev && nbytes >= 256u) {
        const size_t dst_off = (size_t)((char *)dst->data - (char *)dst_hctx->host_ptr);
        const uint64_t src_va = (uint64_t)(uintptr_t)src->data;
        if (spasm_dctx_dma_copy(dctx, dst_hctx->gpu_va + (uint64_t)dst_off, src_va, nbytes) == SPASM_OK) {
            return true;
        }
    }
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, nbytes);
        return true;
    }
    return false;
}

static void spasm_host_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    struct spasm_ggml_host_buffer_ctx * hctx = (struct spasm_ggml_host_buffer_ctx *)buffer->context;
    memset(hctx->host_ptr, value, hctx->size);
}

static const struct ggml_backend_buffer_i spasm_host_buf_i = {
    /* .free_buffer   = */ spasm_host_buf_free,
    /* .get_base      = */ spasm_host_buf_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ spasm_host_buf_memset_tensor,
    /* .set_tensor    = */ spasm_host_buf_set_tensor,
    /* .get_tensor    = */ spasm_host_buf_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ spasm_host_buf_cpy_tensor,
    /* .clear         = */ spasm_host_buf_clear,
    /* .reset         = */ NULL,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

static const char * spasm_host_buft_get_name(ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    return dctx->host_name;
}

static ggml_backend_buffer_t spasm_host_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    struct spasm_ggml_host_buffer_ctx * hctx =
        (struct spasm_ggml_host_buffer_ctx *)calloc(1, sizeof(*hctx));
    if (!hctx) {
        return NULL;
    }
    hctx->dev_ctx = dctx;
    hctx->size    = size;

    const size_t alloc_size = size > 0 ? size : 4096u;
    if (alloc_size <= (256u << 20) && ensure_device_open(dctx) &&
        spasm_buffer_alloc(dctx->dev, alloc_size, SPASM_MEM_HOST_COHERENT, &hctx->buf) == SPASM_OK) {
        hctx->host_ptr = spasm_buffer_host_ptr(hctx->buf);
        hctx->gpu_va   = spasm_buffer_gpu_va(hctx->buf);
    } else {
        hctx->buf = NULL;
        hctx->gpu_va = 0;
        const size_t aligned = (alloc_size + (size_t)SPASM_BUFFER_ALIGN - 1u) & ~((size_t)SPASM_BUFFER_ALIGN - 1u);
        if (posix_memalign(&hctx->host_ptr, SPASM_BUFFER_ALIGN, aligned) != 0 || !hctx->host_ptr) {
            free(hctx);
            return NULL;
        }
    }

    return ggml_backend_buffer_init(buft, spasm_host_buf_i, hctx, size);
}

static size_t spasm_host_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return SPASM_BUFFER_ALIGN;
}

static bool spasm_host_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const struct ggml_backend_buffer_type_i spasm_host_buft_i = {
    /* .get_name         = */ spasm_host_buft_get_name,
    /* .alloc_buffer     = */ spasm_host_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ spasm_host_buft_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ spasm_host_buft_is_host,
};

/* ========================================================================= */
/* Buffer type interface                                                     */
/* ========================================================================= */

static const char * spasm_buft_get_name(ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    return dctx->name;
}

static ggml_backend_buffer_t spasm_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    if (!ensure_device_open(dctx)) {
        return NULL;
    }
    struct spasm_ggml_buffer_ctx * bctx =
        (struct spasm_ggml_buffer_ctx *)calloc(1, sizeof(*bctx));
    if (!bctx) {
        return NULL;
    }

    spasm_status st = spasm_buffer_alloc(dctx->dev, size, SPASM_MEM_DEVICE_VISIBLE, &bctx->buf);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: alloc_buffer(%zu) failed (%d): %s\n",
                size, (int)st, spasm_last_error());
        free(bctx);
        return NULL;
    }
    bctx->dev_ctx = dctx;
    bctx->gpu_va  = spasm_buffer_gpu_va(bctx->buf);
    bctx->size    = size;

    return ggml_backend_buffer_init(buft, spasm_buf_i, bctx, size);
}

static size_t spasm_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return SPASM_BUFFER_ALIGN;
}

static size_t spasm_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)buft->context;
    size_t half = (size_t)(dctx->vram_total / 2u);
    /* On APUs (unified VRAM carveout + GTT spillover), cap per-buffer size so
     * multi-GiB models pack the fast VRAM carveout first before spilling only
     * the tail into GTT, rather than spilling 100% of a >16 GiB allocation. */
    if (arch_is_rdna35(dctx->arch) && half > ((size_t)1u << 30)) {
        return (size_t)1u << 30;
    }
    return half > 0 ? half : ((size_t)1u << 30);
}

static bool spasm_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i spasm_buft_i = {
    /* .get_name         = */ spasm_buft_get_name,
    /* .alloc_buffer     = */ spasm_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ spasm_buft_get_alignment,
    /* .get_max_size     = */ spasm_buft_get_max_size,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ spasm_buft_is_host,
};

/* ========================================================================= */
/* Op dispatch helpers                                                       */
/* ========================================================================= */


/* ========================================================================= */
/* Backend (stream) interface                                                */
/* ========================================================================= */

static const char * spasm_backend_get_name(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    return bctx->dev_ctx->name;
}

static void spasm_backend_free(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    if (bctx) {
        if (bctx->queue) {
            spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        }
        for (uint32_t ki = 0; ki < SPASM_KSLOT_HT_SIZE; ki++) {
            if (bctx->kslots[ki].kern) {
                spasm_kernel_unload(bctx->kslots[ki].kern);
            }
        }
        if (bctx->q8_1_scratch) {
            spasm_buffer_free(bctx->q8_1_scratch);
        }
        if (bctx->q8_1_glu_scratch) {
            spasm_buffer_free(bctx->q8_1_glu_scratch);
        }
        if (bctx->src1_f32_scratch) {
            spasm_buffer_free(bctx->src1_f32_scratch);
        }
        if (bctx->dflash2_dyn_scratch) {
            spasm_buffer_free(bctx->dflash2_dyn_scratch);
        }
        for (uint32_t ks = 0; ks < bctx->kpool_shadow_count; ks++) {
            if (bctx->kpool_shadows[ks].shadow_k) {
                spasm_buffer_free(bctx->kpool_shadows[ks].shadow_k);
            }
            if (bctx->kpool_shadows[ks].shadow_ids) {
                spasm_buffer_free(bctx->kpool_shadows[ks].shadow_ids);
            }
        }
        bctx->kpool_shadow_count = 0u;
        bctx->kpool_shadow_bytes = 0u;
        if (bctx->dev_ctx) {
            bctx->dev_ctx->kpool_range_count = 0u;
        }
        if (bctx->pending_dispatches > 0) {
            spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
            bctx->pending_dispatches = 0;
        }
        for (uint32_t ci = 0; ci < SPASM_GRAPH_CACHE_SLOTS; ci++) {
            if (bctx->graph_cache[ci].cmdbuf) {
                spasm_cmdbuf_destroy(bctx->graph_cache[ci].cmdbuf);
                bctx->graph_cache[ci].cmdbuf = NULL;
            }
        }
        if (bctx->dma_pending || bctx->n_deferred_gets > 0) {
            spasm_dctx_dma_sync(bctx->dev_ctx);
        }
        if (bctx->async_staging) {
            spasm_buffer_free(bctx->async_staging);
        }
        if (bctx->ev_compute_done) {
            spasm_event_destroy(bctx->ev_compute_done);
        }
        if (bctx->ev_dma_done) {
            spasm_event_destroy(bctx->ev_dma_done);
        }
        free(bctx->ref_table);
        spasm_queue_destroy(bctx->queue);
        free(bctx);
    }
    free(backend);
}

static bool ensure_async_dma_resources(struct spasm_ggml_backend_ctx * bctx) {
    struct spasm_ggml_device_ctx * dctx = bctx->dev_ctx;
    if (!dctx->dev) {
        return false;
    }
    if (!bctx->ev_compute_done) {
        if (spasm_event_create(dctx->dev, &bctx->ev_compute_done) != SPASM_OK) {
            return false;
        }
    }
    if (!bctx->ev_dma_done) {
        if (spasm_event_create(dctx->dev, &bctx->ev_dma_done) != SPASM_OK) {
            return false;
        }
    }
    if (!bctx->async_staging) {
        if (spasm_buffer_alloc(dctx->dev, SPASM_ASYNC_STAGING_BYTES, SPASM_MEM_HOST_COHERENT, &bctx->async_staging) != SPASM_OK) {
            return false;
        }
        bctx->async_staging_ptr    = (uint8_t *)spasm_buffer_host_ptr(bctx->async_staging);
        bctx->async_staging_va     = spasm_buffer_gpu_va(bctx->async_staging);
        bctx->async_staging_cursor = 0;
    }
    return true;
}

static void spasm_backend_drain_dma(struct spasm_ggml_backend_ctx * bctx) {
    if (!bctx->dma_pending && bctx->n_deferred_gets == 0) {
        return;
    }
    if (bctx->dev_ctx->dev) {
        spasm_status st = spasm_dctx_dma_sync(bctx->dev_ctx);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: dma_sync failed (%d): %s\n",
                    (int)st, spasm_last_error());
        }
    }
    bctx->dma_pending = false;
    for (uint32_t i = 0; i < bctx->n_deferred_gets; i++) {
        const struct spasm_deferred_get * g = &bctx->deferred_gets[i];
        if (g->n_copies == 1u || (g->size == g->stride_dst && g->size == g->stride_src)) {
            memcpy(g->dst, g->src, g->size * g->n_copies);
        } else {
            for (size_t r = 0; r < g->n_copies; r++) {
                memcpy((char *)g->dst + r * g->stride_dst,
                       (const char *)g->src + r * g->stride_src,
                       g->size);
            }
        }
    }
    bctx->n_deferred_gets = 0;
    bctx->async_staging_cursor = 0;
}

void spasm_backend_synchronize(ggml_backend_t backend) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    if (bctx->pending_dispatches > 0) {
        spasm_status st = spasm_queue_sync(bctx->queue, SPASM_SYNC_TIMEOUT_MS);
        if (st != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: synchronize failed (%d): %s\n",
                    (int)st, spasm_last_error());
        }
        bctx->pending_dispatches = 0;
    }
    spasm_backend_drain_dma(bctx);
}

static void spasm_backend_set_tensor_2d_async(
    ggml_backend_t backend,
    struct ggml_tensor * tensor,
    const void * data,
    size_t offset,
    size_t size,
    size_t n_copies,
    size_t stride_tensor,
    size_t stride_data
) {
    if (size == 0 || n_copies == 0) {
        return;
    }
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    struct spasm_ggml_device_ctx  * dctx = bctx->dev_ctx;

    if (!tensor->buffer || tensor->buffer->buft != &dctx->buft) {
        spasm_backend_synchronize(backend);
        for (size_t r = 0; r < n_copies; r++) {
            ggml_backend_tensor_set(tensor, (const char *)data + r * stride_data,
                                    offset + r * stride_tensor, size);
        }
        return;
    }

    const size_t total = size * n_copies;
    bctx->q8_1_valid = false;
    bctx->q8_1_glu_valid = false;
    bctx->moe_tiles_valid = false;
    {
        const uint64_t inv_lo = (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset;
        const uint64_t inv_span = (n_copies > 1u) ? ((n_copies - 1u) * (uint64_t)stride_tensor + (uint64_t)size) : (uint64_t)size;
        spasm_kpool_invalidate_dev_range(dctx, inv_lo, inv_lo + inv_span);
    }

    /* Fast path: on RDNA 3.5 APUs all GPU buffers live in CPU-cached GTT system RAM,
     * so waiting for idle once and doing direct CPU memcpy avoids SDMA + event-wait
     * roundtrips and never bumps pending_dispatches on host->device input copies.
     * On discrete GPUs, use direct upload when idle for small transfers (<= 64 KB). */
    if (arch_is_rdna35(dctx->arch) ||
        (bctx->pending_dispatches == 0 && !bctx->dma_pending && total <= 65536u)) {
        if (bctx->pending_dispatches > 0 || bctx->dma_pending) {
            spasm_backend_synchronize(backend);
        }
        struct spasm_ggml_buffer_ctx * buf_ctx = (struct spasm_ggml_buffer_ctx *)tensor->buffer->context;
        const size_t base_off = ((size_t)(uintptr_t)tensor->data - (size_t)buf_ctx->gpu_va) + offset;
        if (n_copies == 1u || (size == stride_tensor && size == stride_data)) {
            spasm_buffer_upload(buf_ctx->buf, base_off, data, total);
        } else {
            for (size_t r = 0; r < n_copies; r++) {
                spasm_buffer_upload(buf_ctx->buf, base_off + r * stride_tensor,
                                    (const char *)data + r * stride_data, size);
            }
        }
        return;
    }

    if (total > SPASM_ASYNC_STAGING_BYTES || !ensure_async_dma_resources(bctx)) {
        spasm_backend_synchronize(backend);
        if (n_copies == 1u || (size == stride_tensor && size == stride_data)) {
            spasm_buf_set_tensor(tensor->buffer, tensor, data, offset, total);
        } else {
            for (size_t r = 0; r < n_copies; r++) {
                spasm_buf_set_tensor(tensor->buffer, tensor,
                                     (const char *)data + r * stride_data,
                                     offset + r * stride_tensor, size);
            }
        }
        return;
    }

    const size_t alloc = (total + 63u) & ~(size_t)63u;
    if (bctx->async_staging_cursor + alloc > SPASM_ASYNC_STAGING_BYTES) {
        spasm_backend_drain_dma(bctx);
    }
    const size_t stg_off = bctx->async_staging_cursor;
    if (n_copies == 1u || size == stride_data) {
        memcpy(bctx->async_staging_ptr + stg_off, data, total);
    } else {
        for (size_t r = 0; r < n_copies; r++) {
            memcpy(bctx->async_staging_ptr + stg_off + r * size,
                   (const char *)data + r * stride_data, size);
        }
    }

    spasm_event * wait_ev = NULL;
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_record_event(bctx->queue, bctx->ev_compute_done) == SPASM_OK) {
            wait_ev = bctx->ev_compute_done;
        } else {
            spasm_backend_synchronize(backend);
        }
    }

    const uint64_t dst_va = (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset;
    const uint64_t src_va = bctx->async_staging_va + (uint64_t)stg_off;
    spasm_status st = SPASM_OK;
    if (n_copies == 1u || size == stride_tensor) {
        st = spasm_dctx_dma_copy_async(dctx, dst_va, src_va, total, wait_ev, bctx->ev_dma_done);
    } else {
        for (size_t r = 0; r < n_copies; r++) {
            spasm_event * w = (r == 0) ? wait_ev : NULL;
            spasm_event * s = (r + 1u == n_copies) ? bctx->ev_dma_done : NULL;
            st = spasm_dctx_dma_copy_async(
                dctx, dst_va + (uint64_t)(r * stride_tensor),
                src_va + (uint64_t)(r * size), size, w, s);
            if (st != SPASM_OK) {
                break;
            }
        }
    }

    if (st != SPASM_OK) {
        spasm_backend_synchronize(backend);
        for (size_t r = 0; r < n_copies; r++) {
            spasm_buf_set_tensor(tensor->buffer, tensor,
                                 (const char *)data + r * stride_data,
                                 offset + r * stride_tensor, size);
        }
        return;
    }

    bctx->async_staging_cursor += alloc;
    bctx->dma_pending = true;
    spasm_queue_wait_event(bctx->queue, bctx->ev_dma_done);
    bctx->pending_dispatches++;
}

static void spasm_backend_set_tensor_async(
    ggml_backend_t backend,
    struct ggml_tensor * tensor,
    const void * data,
    size_t offset,
    size_t size
) {
    spasm_backend_set_tensor_2d_async(backend, tensor, data, offset, size, 1u, size, size);
}

static void spasm_backend_get_tensor_2d_async(
    ggml_backend_t backend,
    const struct ggml_tensor * tensor,
    void * data,
    size_t offset,
    size_t size,
    size_t n_copies,
    size_t stride_tensor,
    size_t stride_data
) {
    if (size == 0 || n_copies == 0) {
        return;
    }
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    struct spasm_ggml_device_ctx  * dctx = bctx->dev_ctx;

    if (!tensor->buffer || tensor->buffer->buft != &dctx->buft) {
        spasm_backend_synchronize(backend);
        for (size_t r = 0; r < n_copies; r++) {
            ggml_backend_tensor_get(tensor, (char *)data + r * stride_data,
                                    offset + r * stride_tensor, size);
        }
        return;
    }

    const size_t total = size * n_copies;
    if (arch_is_rdna35(dctx->arch) || total > SPASM_ASYNC_STAGING_BYTES || !ensure_async_dma_resources(bctx)) {
        spasm_backend_synchronize(backend);
        if (n_copies == 1u || (size == stride_tensor && size == stride_data)) {
            spasm_buf_get_tensor(tensor->buffer, tensor, data, offset, total);
        } else {
            for (size_t r = 0; r < n_copies; r++) {
                spasm_buf_get_tensor(tensor->buffer, tensor,
                                     (char *)data + r * stride_data,
                                     offset + r * stride_tensor, size);
            }
        }
        return;
    }

    const size_t alloc = (total + 63u) & ~(size_t)63u;
    if (bctx->async_staging_cursor + alloc > SPASM_ASYNC_STAGING_BYTES ||
        bctx->n_deferred_gets >= SPASM_DEFERRED_GET_MAX) {
        spasm_backend_drain_dma(bctx);
    }

    spasm_event * wait_ev = NULL;
    if (bctx->pending_dispatches > 0) {
        if (spasm_queue_record_event(bctx->queue, bctx->ev_compute_done) == SPASM_OK) {
            wait_ev = bctx->ev_compute_done;
        } else {
            spasm_backend_synchronize(backend);
        }
    }

    const size_t stg_off = bctx->async_staging_cursor;
    const uint64_t src_va = (uint64_t)(uintptr_t)tensor->data + (uint64_t)offset;
    const uint64_t dst_va = bctx->async_staging_va + (uint64_t)stg_off;
    spasm_status st = SPASM_OK;
    if (n_copies == 1u || size == stride_tensor) {
        st = spasm_dctx_dma_copy_async(dctx, dst_va, src_va, total, wait_ev, bctx->ev_dma_done);
    } else {
        for (size_t r = 0; r < n_copies; r++) {
            spasm_event * w = (r == 0) ? wait_ev : NULL;
            spasm_event * s = (r + 1u == n_copies) ? bctx->ev_dma_done : NULL;
            st = spasm_dctx_dma_copy_async(
                dctx, dst_va + (uint64_t)(r * size),
                src_va + (uint64_t)(r * stride_tensor), size, w, s);
            if (st != SPASM_OK) {
                break;
            }
        }
    }

    if (st != SPASM_OK) {
        spasm_backend_synchronize(backend);
        for (size_t r = 0; r < n_copies; r++) {
            spasm_buf_get_tensor(tensor->buffer, tensor,
                                 (char *)data + r * stride_data,
                                 offset + r * stride_tensor, size);
        }
        return;
    }

    struct spasm_deferred_get * g = &bctx->deferred_gets[bctx->n_deferred_gets++];
    g->dst        = data;
    g->src        = bctx->async_staging_ptr + stg_off;
    g->size       = size;
    g->n_copies   = n_copies;
    g->stride_dst = stride_data;
    g->stride_src = size;
    bctx->async_staging_cursor += alloc;
    bctx->dma_pending = true;
    /* Prevent subsequent compute on this queue from overwriting VRAM before SDMA read finishes. */
    spasm_queue_wait_event(bctx->queue, bctx->ev_dma_done);
    bctx->pending_dispatches++;
}

static void spasm_backend_get_tensor_async(
    ggml_backend_t backend,
    const struct ggml_tensor * tensor,
    void * data,
    size_t offset,
    size_t size
) {
    spasm_backend_get_tensor_2d_async(backend, tensor, data, offset, size, 1u, size, size);
}

static bool spasm_backend_cpy_tensor_async(
    ggml_backend_t backend_src,
    ggml_backend_t backend_dst,
    const struct ggml_tensor * src,
    struct ggml_tensor * dst
) {
    const size_t nbytes = ggml_nbytes(src);
    if (nbytes == 0) {
        return true;
    }
    if (!backend_dst || !src->buffer || !dst->buffer) {
        return false;
    }
    struct spasm_ggml_backend_ctx * dst_bctx = (struct spasm_ggml_backend_ctx *)backend_dst->context;
    struct spasm_ggml_device_ctx  * dctx     = dst_bctx->dev_ctx;

    uint64_t dst_va = 0;
    const bool dst_is_vram = (dst->buffer->buft == &dctx->buft);
    if (dst_is_vram) {
        dst_va = (uint64_t)(uintptr_t)dst->data;
        spasm_kpool_invalidate_dev_range(dctx, dst_va, dst_va + (uint64_t)nbytes);
    } else if (dst->buffer->buft == &dctx->host_buft) {
        struct spasm_ggml_host_buffer_ctx * hctx = (struct spasm_ggml_host_buffer_ctx *)dst->buffer->context;
        if (!hctx || hctx->gpu_va == 0) {
            return false;
        }
        dst_va = hctx->gpu_va + (uint64_t)((const char *)dst->data - (const char *)hctx->host_ptr);
    } else {
        return false;
    }

    uint64_t src_va = 0;
    const bool src_is_vram = (src->buffer->buft == &dctx->buft);
    if (src_is_vram) {
        src_va = (uint64_t)(uintptr_t)src->data;
    } else if (src->buffer->buft == &dctx->host_buft) {
        struct spasm_ggml_host_buffer_ctx * hctx = (struct spasm_ggml_host_buffer_ctx *)src->buffer->context;
        if (!hctx || hctx->gpu_va == 0) {
            return false;
        }
        src_va = hctx->gpu_va + (uint64_t)((const char *)src->data - (const char *)hctx->host_ptr);
    } else {
        return false;
    }

    if (!ensure_async_dma_resources(dst_bctx)) {
        return false;
    }

    /* Order against in-flight work on source and destination backends. */
    spasm_event * wait_ev = NULL;
    if (backend_src == backend_dst) {
        if (dst_bctx->pending_dispatches > 0) {
            if (spasm_queue_record_event(dst_bctx->queue, dst_bctx->ev_compute_done) != SPASM_OK) {
                return false;
            }
            wait_ev = dst_bctx->ev_compute_done;
        }
    } else {
        if (backend_src && backend_src->device == backend_dst->device) {
            struct spasm_ggml_backend_ctx * src_bctx = (struct spasm_ggml_backend_ctx *)backend_src->context;
            if (src_bctx->pending_dispatches > 0) {
                if (spasm_queue_record_event(src_bctx->queue, dst_bctx->ev_compute_done) != SPASM_OK) {
                    return false;
                }
                wait_ev = dst_bctx->ev_compute_done;
            }
        } else if (backend_src && backend_src->iface.synchronize != NULL) {
            return false;
        }
        if (dst_bctx->pending_dispatches > 0) {
            if (wait_ev != NULL) {
                spasm_queue_wait_event(dst_bctx->queue, wait_ev);
            }
            if (spasm_queue_record_event(dst_bctx->queue, dst_bctx->ev_compute_done) != SPASM_OK) {
                return false;
            }
            wait_ev = dst_bctx->ev_compute_done;
        }
    }

    if (spasm_dctx_dma_copy_async(dctx, dst_va, src_va, nbytes, wait_ev, dst_bctx->ev_dma_done) != SPASM_OK) {
        return false;
    }

    dst_bctx->dma_pending = true;
    if (dst_is_vram) {
        dst_bctx->q8_1_valid = false;
        dst_bctx->q8_1_glu_valid = false;
        dst_bctx->moe_tiles_valid = false;
    }
    spasm_queue_wait_event(dst_bctx->queue, dst_bctx->ev_dma_done);
    dst_bctx->pending_dispatches++;
    if (src_is_vram && backend_src != backend_dst && backend_src && backend_src->device == backend_dst->device) {
        struct spasm_ggml_backend_ctx * src_bctx = (struct spasm_ggml_backend_ctx *)backend_src->context;
        spasm_queue_wait_event(src_bctx->queue, dst_bctx->ev_dma_done);
        src_bctx->pending_dispatches++;
    }
    return true;
}

static void spasm_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    struct spasm_ggml_backend_ctx * bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    struct spasm_ggml_event_ctx * ectx = (struct spasm_ggml_event_ctx *)event->context;
    if (!bctx || !ectx || !ectx->ev) {
        return;
    }
    if (spasm_queue_record_event(bctx->queue, ectx->ev) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: event_record failed: %s\n", spasm_last_error());
        return;
    }
    ectx->last_bctx = bctx;
}

static void spasm_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    struct spasm_ggml_backend_ctx * wait_bctx = (struct spasm_ggml_backend_ctx *)backend->context;
    struct spasm_ggml_event_ctx * ectx = (struct spasm_ggml_event_ctx *)event->context;
    if (!wait_bctx || !ectx || !ectx->ev) {
        return;
    }
    if (ectx->last_bctx == wait_bctx) {
        return;
    }
    if (spasm_queue_wait_event(wait_bctx->queue, ectx->ev) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: event_wait failed: %s\n", spasm_last_error());
    } else {
        wait_bctx->pending_dispatches++;
    }
}

static const struct ggml_backend_i spasm_backend_i = {
    /* .get_name            = */ spasm_backend_get_name,
    /* .free                = */ spasm_backend_free,
    /* .set_tensor_async    = */ spasm_backend_set_tensor_async,
    /* .get_tensor_async    = */ spasm_backend_get_tensor_async,
    /* .set_tensor_2d_async = */ spasm_backend_set_tensor_2d_async,
    /* .get_tensor_2d_async = */ spasm_backend_get_tensor_2d_async,
    /* .cpy_tensor_async    = */ spasm_backend_cpy_tensor_async,
    /* .synchronize         = */ spasm_backend_synchronize,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ spasm_backend_graph_compute,
    /* .event_record        = */ spasm_backend_event_record,
    /* .event_wait          = */ spasm_backend_event_wait,
    /* .graph_optimize      = */ spasm_backend_graph_optimize,
};

static ggml_guid_t spasm_backend_guid(void) {
    static ggml_guid guid = {
        0x53, 0x50, 0x41, 0x53, 0x4d, 0x2d, 0x52, 0x44,
        0x4e, 0x41, 0x34, 0x2d, 0x47, 0x47, 0x4d, 0x4c,
    };
    return &guid;
}

/* ========================================================================= */
/* Device interface                                                          */
/* ========================================================================= */

static const char * spasm_dev_get_name(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return dctx->name;
}

static const char * spasm_dev_get_description(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return dctx->description;
}

static void spasm_dev_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    uint64_t avail = 0;
    if (spasm_ctx_device_get_u64(dctx->ctx, dctx->spasm_dev_idx, SPASM_PROP_AVAIL_VRAM_BYTES, &avail) != SPASM_OK) {
        avail = dctx->vram_total;
    }
    *free_mem  = (size_t)avail;
    *total_mem = (size_t)dctx->vram_total;
}

static enum ggml_backend_dev_type spasm_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void spasm_dev_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    props->name        = dctx->name;
    props->description = dctx->description;
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id   = dctx->pci_bus_id[0] ? dctx->pci_bus_id : NULL;
    spasm_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async                 = true;
    props->caps.host_buffer           = true;
    props->caps.buffer_from_host_ptr  = false;
    props->caps.events                = true;
    props->caps.mmap_support          = true;
    props->caps.fast_async_host_input = false;
}

static ggml_backend_t spasm_dev_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    if (!ensure_device_open(dctx)) {
        return NULL;
    }

    struct spasm_ggml_backend_ctx * bctx =
        (struct spasm_ggml_backend_ctx *)calloc(1, sizeof(*bctx));
    if (!bctx) {
        return NULL;
    }
    bctx->dev_ctx        = dctx;
    bctx->has_wmma_mm    = true;
    bctx->has_wmma_rdna4 = !arch_is_rdna35(dctx->arch);

    spasm_status st = spasm_queue_create(dctx->dev, SPASM_QUEUE_COMPUTE, &bctx->queue);
    if (st != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: queue_create failed (%d): %s\n",
                (int)st, spasm_last_error());
        free(bctx);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend_t)calloc(1, sizeof(*backend));
    if (!backend) {
        ggml_backend_t tmp = (ggml_backend_t)calloc(1, sizeof(*tmp));
        if (tmp) {
            tmp->context = bctx;
            spasm_backend_free(tmp);
        }
        return NULL;
    }

    backend->guid    = spasm_backend_guid();
    backend->iface   = spasm_backend_i;
    backend->device  = dev;
    backend->context = bctx;
    return backend;
}

static ggml_backend_buffer_type_t spasm_dev_get_buffer_type(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return &dctx->buft;
}

static bool spasm_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return buft == &dctx->buft;
}

static int64_t spasm_get_op_batch_size(const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool spasm_dev_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    const int min_batch = dctx->op_offload_min_batch_size;
    const int64_t batch = spasm_get_op_batch_size(op);
    return batch > 0 && batch >= (int64_t)min_batch;
}

static ggml_backend_buffer_type_t spasm_dev_get_host_buffer_type(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    return &dctx->host_buft;
}

static ggml_backend_event_t spasm_dev_event_new(ggml_backend_dev_t dev) {
    struct spasm_ggml_device_ctx * dctx = (struct spasm_ggml_device_ctx *)dev->context;
    if (!ensure_device_open(dctx)) {
        return NULL;
    }
    struct ggml_backend_event * ev = (struct ggml_backend_event *)calloc(1, sizeof(*ev));
    struct spasm_ggml_event_ctx * ectx = (struct spasm_ggml_event_ctx *)calloc(1, sizeof(*ectx));
    if (!ev || !ectx) {
        free(ev);
        free(ectx);
        return NULL;
    }
    if (spasm_event_create(dctx->dev, &ectx->ev) != SPASM_OK) {
        fprintf(stderr, "ggml-spasm: spasm_event_create failed: %s\n", spasm_last_error());
        free(ev);
        free(ectx);
        return NULL;
    }
    ev->device  = dev;
    ev->context = ectx;
    return ev;
}

static void spasm_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (!event) {
        return;
    }
    struct spasm_ggml_event_ctx * ectx = (struct spasm_ggml_event_ctx *)event->context;
    if (ectx) {
        spasm_event_destroy(ectx->ev);
        free(ectx);
    }
    free(event);
}

static void spasm_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (!event || !event->context) {
        return;
    }
    struct spasm_ggml_event_ctx * ectx = (struct spasm_ggml_event_ctx *)event->context;
    if (ectx->ev) {
        if (spasm_event_sync(ectx->ev, SPASM_SYNC_TIMEOUT_MS) != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: event_synchronize failed: %s\n", spasm_last_error());
        }
    }
}

static const struct ggml_backend_device_i spasm_dev_i = {
    /* .get_name             = */ spasm_dev_get_name,
    /* .get_description      = */ spasm_dev_get_description,
    /* .get_memory           = */ spasm_dev_get_memory,
    /* .get_type             = */ spasm_dev_get_type,
    /* .get_props            = */ spasm_dev_get_props,
    /* .init_backend         = */ spasm_dev_init_backend,
    /* .get_buffer_type      = */ spasm_dev_get_buffer_type,
    /* .get_host_buffer_type = */ spasm_dev_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ spasm_dev_supports_op,
    /* .supports_buft        = */ spasm_dev_supports_buft,
    /* .offload_op           = */ spasm_dev_offload_op,
    /* .event_new            = */ spasm_dev_event_new,
    /* .event_free           = */ spasm_dev_event_free,
    /* .event_synchronize    = */ spasm_dev_event_synchronize,
};

/* ========================================================================= */
/* Registry interface                                                        */
/* ========================================================================= */

static const char * spasm_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "SPASM";
}

static size_t spasm_reg_get_device_count(ggml_backend_reg_t reg) {
    struct spasm_ggml_reg_ctx * rctx = (struct spasm_ggml_reg_ctx *)reg->context;
    return rctx->n_devices;
}

static ggml_backend_dev_t spasm_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    struct spasm_ggml_reg_ctx * rctx = (struct spasm_ggml_reg_ctx *)reg->context;
    if (index >= rctx->n_devices) {
        return NULL;
    }
    return &rctx->devices[index];
}

static const struct ggml_backend_reg_i spasm_reg_i = {
    /* .get_name         = */ spasm_reg_get_name,
    /* .get_device_count = */ spasm_reg_get_device_count,
    /* .get_device       = */ spasm_reg_get_device,
    /* .get_proc_address = */ NULL,
};

static struct ggml_backend_reg g_spasm_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ {0},
    /* .context     = */ &g_reg_ctx,
};

ggml_backend_reg_t ggml_backend_spasm_reg(void) {
    if (!g_reg_initialized) {
        g_reg_initialized = true;
        g_spasm_reg.iface = spasm_reg_i;

        if (spasm_ctx_create(&g_reg_ctx.ctx) != SPASM_OK) {
            fprintf(stderr, "ggml-spasm: spasm_ctx_create failed: %s\n", spasm_last_error());
            return &g_spasm_reg;
        }

        const char * kdir = getenv("SPASM_KERNEL_DIR");
        if (kdir && kdir[0]) {
            if (spasm_pack_open_dir(g_reg_ctx.ctx, kdir, &g_reg_ctx.pack) != SPASM_OK) {
                fprintf(stderr, "ggml-spasm: spasm_pack_open_dir(%s) failed: %s\n",
                        kdir, spasm_last_error());
                return &g_spasm_reg;
            }
        } else {
            const size_t sppk_sz = (size_t)(spasm_kernels_sppk_end - spasm_kernels_sppk_start);
            if (spasm_pack_open_mem(g_reg_ctx.ctx, spasm_kernels_sppk_start, sppk_sz, &g_reg_ctx.pack) != SPASM_OK) {
                fprintf(stderr, "ggml-spasm: spasm_pack_open_mem failed: %s\n", spasm_last_error());
                return &g_spasm_reg;
            }
        }

        const char * offload_env = getenv("GGML_OP_OFFLOAD_MIN_BATCH");
        const int min_batch = offload_env ? atoi(offload_env) : 32;
        const uint32_t total = spasm_ctx_device_count(g_reg_ctx.ctx);
        for (uint32_t i = 0; i < total && g_reg_ctx.n_devices < SPASM_MAX_DEVICES; i++) {
            char uarch_str[32] = {0};
            if (spasm_ctx_device_get_str(g_reg_ctx.ctx, i, SPASM_PROP_UARCH, uarch_str, sizeof(uarch_str)) != SPASM_OK) {
                continue;
            }
            enum ggml_spasm_uarch arch = GGML_SPASM_UARCH_UNKNOWN;
            if (strcmp(uarch_str, "rdna35") == 0) {
                arch = GGML_SPASM_UARCH_RDNA35;
            } else if (strcmp(uarch_str, "rdna4") == 0) {
                arch = GGML_SPASM_UARCH_RDNA4;
            } else {
                continue;
            }

            size_t slot = g_reg_ctx.n_devices++;
            struct spasm_ggml_device_ctx * dctx = &g_reg_ctx.dev_ctxs[slot];
            dctx->ctx           = g_reg_ctx.ctx;
            dctx->pack          = g_reg_ctx.pack;
            dctx->dev           = NULL;
            dctx->spasm_dev_idx = i;
            dctx->arch          = arch;
            dctx->op_offload_min_batch_size = min_batch;

            uint64_t cu_u64 = 0;
            if (spasm_ctx_device_get_u64(g_reg_ctx.ctx, i, SPASM_PROP_COMPUTE_UNITS, &cu_u64) == SPASM_OK) {
                dctx->cu_count = (uint32_t)cu_u64;
            }
            spasm_ctx_device_get_u64(g_reg_ctx.ctx, i, SPASM_PROP_VRAM_BYTES, &dctx->vram_total);
            spasm_ctx_device_get_str(g_reg_ctx.ctx, i, SPASM_PROP_MODEL, dctx->model, sizeof(dctx->model));
            spasm_ctx_device_get_str(g_reg_ctx.ctx, i, SPASM_PROP_PCI_BUS_ID, dctx->pci_bus_id, sizeof(dctx->pci_bus_id));

            snprintf(dctx->name, sizeof(dctx->name), "SPASM%zu", slot);
            snprintf(dctx->host_name, sizeof(dctx->host_name), "SPASM%zu_Host", slot);
            snprintf(dctx->description, sizeof(dctx->description),
                     "SPASM %s (%s, %u CUs, %s)",
                     arch_is_rdna35(dctx->arch) ? "RDNA3.5" : "RDNA4",
                     dctx->model[0] ? dctx->model : uarch_str, dctx->cu_count,
                     dctx->pci_bus_id[0] ? dctx->pci_bus_id : "kfd");

            struct ggml_backend_device * gdev = &g_reg_ctx.devices[slot];
            gdev->iface   = spasm_dev_i;
            gdev->reg     = &g_spasm_reg;
            gdev->context = dctx;

            dctx->buft.iface   = spasm_buft_i;
            dctx->buft.device  = gdev;
            dctx->buft.context = dctx;

            dctx->host_buft.iface   = spasm_host_buft_i;
            dctx->host_buft.device  = gdev;
            dctx->host_buft.context = dctx;
        }
    }

    return &g_spasm_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_spasm_reg)
